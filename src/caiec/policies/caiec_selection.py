"""CAIEC operator-level selection for Balle CUDA models."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Sequence

import torch
from torch import nn

from ..configs.precision import PrecisionAssignment, PrecisionConfig, model_fingerprint
from ..operators.catalog import OperatorCatalog
from ..operators.candidates import CandidateKey
from ..profiling.rd import CalibrationData, FactorizedRDMeasurement, measure_factorized_warpdiv_rd
from .caiec_precision import SELECTOR_VERSION, Sensitivity, initial_assignments, recover_to_budget


@dataclass(frozen=True)
class SelectionResult:
    model: nn.Module
    config: PrecisionConfig
    rd_cost: float
    profile_cost_ms: float
    applications: tuple


def normalize_calibration(data, device: torch.device) -> list[torch.Tensor]:
    if isinstance(data, torch.Tensor):
        values = [data[index:index + 1] for index in range(data.shape[0])] if data.ndim == 4 else [data]
    else:
        values = list(data)
    if not values or any(not isinstance(value, torch.Tensor) for value in values):
        raise ValueError("calibration_data must contain Tensor samples")
    return [value.to(device) for value in values]


def select_balle_precision(
    model: nn.Module,
    catalog: OperatorCatalog,
    calibration: CalibrationData,
    *,
    epsilon: float,
    p_ch: int,
    model_name: str,
    device_capability: tuple[int, int],
    coder: str = "warp_div",
    warmup: int = 0,
    repetitions: int = 1,
) -> SelectionResult:
    started = time.perf_counter()
    inventory = catalog.inventory(model)
    eligible = [item for item in inventory if item.logical_op in {"conv2d", "conv_transpose2d", "gdn", "igdn"}]
    if not eligible:
        raise ValueError("no eligible Balle floating operator instances were found")

    # EntropyBottleneck is intentionally excluded: its discrete coder path is
    # precision-locked and is not required to have an FP16 candidate.
    all_fp16: dict[str, CandidateKey] = {}
    available: dict[str, tuple[str, ...]] = {}
    unavailable_candidates: dict[str, tuple[str, ...]] = {}
    fp8_candidates_by_id: dict[str, tuple[CandidateKey, ...]] = {}
    fp16_candidates_by_id: dict[str, tuple[CandidateKey, ...]] = {}
    for instance in eligible:
        entry = catalog.get(instance.logical_op)
        # The CAIEC mixed-precision selector retains its established FP16
        # reference/FP8 candidate pool. Generic Triton FP16 is exercised by
        # the dedicated uniform backend experiment, not selected as a mixed
        # candidate here.
        keys_by_id = {
            candidate.key.stable_id: candidate.key for candidate in entry.candidates
            if not (candidate.key.precision == "fp16" and candidate.key.backend == "triton")
        }
        keys = tuple(keys_by_id.values())
        precision_reasons: list[str] = []
        supported_keys = []
        original = dict(model.named_modules(remove_duplicate=False))[instance.module_path]
        context = {**dict(instance.config), "training": False}
        for key in keys:
            try:
                candidate = catalog.candidate_by_key(key)
                supported, reason = candidate.capability(original, context)
                if supported:
                    supported_keys.append(key)
                else:
                    precision_reasons.append(f"{key.precision}/{key.backend}: {reason or 'capability rejected'}")
            except Exception as exc:
                precision_reasons.append(f"{key.precision}/{key.backend}: {exc}")
        available[instance.instance_id] = tuple(sorted({key.precision for key in supported_keys}))
        if "fp8" not in available[instance.instance_id]:
            precision_reasons.append("fp8: no implementation registered")
        unavailable_candidates[instance.instance_id] = tuple(precision_reasons)
        supported_fp16 = [key for key in supported_keys if key.precision == "fp16"]
        supported_fp8 = [key for key in supported_keys if key.precision == "fp8"]
        if not supported_fp16:
            raise ValueError(f"FP16 reference unavailable for eligible operator {instance.module_path}")
        fp16_candidates_by_id[instance.instance_id] = tuple(sorted(supported_fp16, key=lambda item: item.stable_id))
        all_fp16[instance.instance_id] = fp16_candidates_by_id[instance.instance_id][0]
        fp8_candidates_by_id[instance.instance_id] = tuple(
            sorted(supported_fp8, key=lambda item: item.stable_id)
        )

    reference_model, _ = catalog.apply(model, all_fp16, backend=None)
    reference_raw = measure_factorized_warpdiv_rd(
        reference_model, calibration, p_ch=p_ch, model_name=model_name,
        reference_bpp=1.0, reference_psnr_db=0.0,
        warmup=warmup, repetitions=repetitions,
    )
    # Use the all-FP16 measurement as its own RD reference (zero by definition).
    reference = _with_reference_cost(reference_raw, reference_raw.bpp, reference_raw.psnr_db)
    sensitivity: list[Sensitivity] = []
    selection_records: list[dict] = []
    selected_fp8: dict[str, CandidateKey] = {}
    selected_fp16: dict[str, CandidateKey] = {}
    candidate_metrics: dict[str, dict[str, tuple[CandidateKey, FactorizedRDMeasurement, float, Sensitivity]]] = {}
    for instance in eligible:
        fp8_candidates = fp8_candidates_by_id[instance.instance_id]
        fp16_candidates = fp16_candidates_by_id[instance.instance_id]
        all_candidates = tuple(fp8_candidates) + tuple(fp16_candidates)
        if not fp8_candidates and not fp16_candidates:
            # CAIEC sensitivity coverage must not silently omit unsupported ops.
            unavailable_reason = "; ".join(unavailable_candidates[instance.instance_id])
            selection_records.append({
                "instance_id": instance.instance_id,
                "module_path": instance.module_path,
                "logical_op": instance.logical_op,
                "candidate_key": None,
                "status": "unavailable",
                "probe_rd_cost": None,
                "probe_thr_gain": None,
                "category": "unavailable",
                "unavailable_reason": unavailable_reason,
            })
            continue
        metrics = {}
        for candidate_key in all_candidates:
            probe_map = dict(all_fp16)
            probe_map[instance.instance_id] = candidate_key
            probe_model, _ = catalog.apply(model, probe_map, backend=None)
            probe = measure_factorized_warpdiv_rd(
                probe_model, calibration, p_ch=p_ch, model_name=model_name,
                reference_bpp=reference.bpp, reference_psnr_db=reference.psnr_db,
                warmup=warmup, repetitions=repetitions,
            )
            gain = 1.0 + len(eligible) * (
                reference.forward_latency_ms - probe.forward_latency_ms
            ) / max(reference.forward_latency_ms, 1e-12)
            metric = Sensitivity(
                instance_id=instance.instance_id, rd_cost=probe.rd_cost,
                thr_gain=gain, available_precisions=available[instance.instance_id],
                candidate_key=candidate_key,
            )
            metrics[candidate_key.stable_id] = (candidate_key, probe, gain, metric)
            selection_records.append({
                "instance_id": instance.instance_id,
                "module_path": instance.module_path,
                "logical_op": instance.logical_op,
                "candidate_key": candidate_key.to_dict(),
                "precision": candidate_key.precision,
                "status": "measured",
                "probe_rd_cost": probe.rd_cost,
                "probe_thr_gain": gain,
                "category": metric.category,
                "forward_latency_ms": probe.forward_latency_ms,
                "best_candidate": False,
            })
        candidate_metrics[instance.instance_id] = metrics
        fp8_valid = [v for v in metrics.values() if v[0].precision == "fp8" and v[3].category != "high_cost"]
        fp16_valid = [v for v in metrics.values() if v[0].precision == "fp16"]
        best_fp8 = max(fp8_valid, key=lambda v: (v[2], -v[1].rd_cost, v[0].stable_id), default=None)
        best_fp16 = max(fp16_valid, key=lambda v: (v[2], -v[1].rd_cost, v[0].stable_id), default=None)
        selected_fp8[instance.instance_id] = best_fp8[0] if best_fp8 else None
        selected_fp16[instance.instance_id] = best_fp16[0] if best_fp16 else all_fp16[instance.instance_id]
        fp8_qualifies = best_fp8 is not None and best_fp8[2] > 1.0
        decision_candidate = best_fp8 if fp8_qualifies else best_fp16
        if decision_candidate is None:
            decision_candidate = metrics[all_fp16[instance.instance_id].stable_id]
        decision_sensitivity = decision_candidate[3]
        decision_precisions = set(available[instance.instance_id])
        if not fp8_qualifies:
            decision_precisions.discard("fp8")
        for record in selection_records:
            if (record["instance_id"] == instance.instance_id
                    and record["candidate_key"] == decision_candidate[0].to_dict()):
                record["best_candidate"] = True
        sensitivity.append(replace(
            decision_sensitivity,
            available_precisions=tuple(sorted(decision_precisions)),
        ))

    initial = initial_assignments(sensitivity)
    for instance in eligible:
        initial.setdefault(instance.instance_id, all_fp16[instance.instance_id].precision)

    def make_map(precision_map):
        result = {}
        for item in eligible:
            precision = precision_map[item.instance_id]
            if precision == "fp8":
                result[item.instance_id] = selected_fp8[item.instance_id]
            elif precision == "fp16":
                result[item.instance_id] = selected_fp16.get(item.instance_id, all_fp16[item.instance_id])
            else:
                result[item.instance_id] = next(
                    candidate.key for candidate in catalog.get(item.logical_op).candidates
                    if candidate.key.precision == precision
                )
        return result

    cache: dict[tuple[tuple[str, str], ...], FactorizedRDMeasurement] = {}

    def validate(precision_map):
        key = tuple(sorted(precision_map.items()))
        if key not in cache:
            configured, _ = catalog.apply(model, make_map(precision_map), backend=None)
            cache[key] = measure_factorized_warpdiv_rd(
                configured, calibration, p_ch=p_ch, model_name=model_name,
                reference_bpp=reference.bpp, reference_psnr_db=reference.psnr_db,
                warmup=warmup, repetitions=repetitions,
            )
        return cache[key].rd_cost

    final_precisions, _, recovered, recovery_steps, met = recover_to_budget(initial, sensitivity, validate, epsilon)
    final_map = make_map(final_precisions)
    final_model, applications = catalog.apply(model, final_map, backend=None)
    final_rd = validate(final_precisions)
    assignments = []
    instances = {item.instance_id: item for item in eligible}
    recovered_instances = set(recovered)
    for instance_id in sorted(final_map):
        instance = instances[instance_id]
        key = final_map[instance_id]
        candidate_metric = candidate_metrics.get(instance_id, {}).get(key.stable_id)
        metric_sensitivity = candidate_metric[3] if candidate_metric else None
        assignments.append(PrecisionAssignment(
            instance_id=instance_id,
            module_path=instance.module_path,
            logical_op=instance.logical_op,
            candidate_key=key.to_dict(),
            precision=key.precision,
            backend=key.backend,
            category=metric_sensitivity.category if metric_sensitivity else "unmeasured",
            probe_rd_cost=candidate_metric[1].rd_cost if candidate_metric else 0.0,
            probe_thr_gain=candidate_metric[2] if candidate_metric else 0.0,
            fallback_reason=None if candidate_metric else "final candidate was not individually probed",
            selection_reason=(
                "recovered_to_fp16_or_fp32" if instance_id in recovered_instances
                else "selected_fp8_candidate" if key.precision == "fp8"
                else "selected_fp16_candidate" if key.precision == "fp16"
                else "selected_fp32_candidate"
            ),
        ))
    final_selection_matrix = []
    for assignment in assignments:
        final_selection_matrix.append({
            "module_path": assignment.module_path,
            "instance_id": assignment.instance_id,
            "logical_op": assignment.logical_op,
            "candidate_key": dict(assignment.candidate_key),
            "precision": assignment.precision,
            "backend": assignment.backend,
            "category": assignment.category,
            "probe_rd_cost": assignment.probe_rd_cost,
            "probe_thr_gain": assignment.probe_thr_gain,
            "selection_reason": assignment.selection_reason,
            "fallback_reason": assignment.fallback_reason,
        })
    config = PrecisionConfig(
        model_name=model_name,
        model_fingerprint=model_fingerprint(model),
        dataset_name=calibration.dataset_name,
        dataset_fingerprint=calibration.dataset_fingerprint,
        dataset_sample_count=len(calibration.samples),
        device_type="cuda",
        device_capability=device_capability,
        coder=coder,
        p_ch=p_ch,
        epsilon=epsilon,
        rd_cost_formula="log10(bpp/bpp_ref)+(psnr_ref-psnr)",
        selector_version=SELECTOR_VERSION,
        catalog_fingerprint=catalog.catalog_fingerprint(),
        assignments=tuple(assignments),
        probe_records=tuple(selection_records),
        candidate_matrix=tuple(selection_records),
        final_selection_matrix=tuple(final_selection_matrix),
        validated_rd_cost=final_rd,
        budget_met=bool(met and final_rd <= epsilon),
        recovery_order=recovered,
        recovery_steps=tuple(recovery_steps),
        records_path=None,
        recovery_path=None,
        profile_cost_ms=(time.perf_counter() - started) * 1000.0,
        created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"),
    )
    return SelectionResult(final_model, config, final_rd, config.profile_cost_ms, applications)


def _with_reference_cost(measurement: FactorizedRDMeasurement, bpp_ref: float, psnr_ref: float):
    # The reference's RD Cost against itself is exactly zero. Use dataclasses.replace
    # so the stored record has the same semantics as perturbation records.
    from dataclasses import replace
    record = replace(measurement.record, rd_cost=0.0, bpp=bpp_ref, psnr_db=psnr_ref)
    return replace(measurement, rd_cost=0.0, record=record)
