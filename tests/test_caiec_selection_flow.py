import unittest
from unittest import mock

import torch
from torch import nn

import caiec
from caiec.operators.catalog import CatalogEntry
from caiec.operators.candidates import CandidateKey, OperatorCandidate, OperatorSpec
from caiec.policies.caiec_selection import select_balle_precision
from caiec.profiling.rd import CalibrationData


class SelectorFlowTests(unittest.TestCase):
    def setUp(self):
        self.catalog = caiec.build_balle_catalog()
        self.model = nn.Conv2d(3, 4, 1)
        self.sample = torch.ones(1, 3, 4, 4)
        self.calibration = None

    def test_selector_measures_unique_candidates_and_records_candidate_metrics(self):
        # Use a Balle-like module catalog entry but mock the full RD probe; this
        # verifies selector orchestration without pretending CPU is the GPU profile.
        with mock.patch("caiec.policies.caiec_selection.measure_factorized_warpdiv_rd") as measure:
            def result(model, calibration, **kwargs):
                record = caiec.ProfileRecord(
                    kind="coder", target="FactorizedPrior", candidate="warp_div/p_ch=1",
                    context={"dataset": calibration.dataset_name}, latency_ms=1.0,
                    bpp=0.1, psnr_db=30.0, rd_cost=0.0, measurement_scope="compress",
                )
                return caiec.FactorizedRDMeasurement(
                    bpp=0.1, psnr_db=30.0, rd_cost=0.0,
                    forward_latency_ms=1.0, compress_latency_ms=0.5,
                    decompress_latency_ms=0.5, sample_count=1, record=record,
                )
            measure.side_effect = result
            # The tiny catalog contains no Balle operators; use a real mini Balle
            # model here only for inventory, and use mocked measurements.
            from compressai.models import FactorizedPrior
            balle = FactorizedPrior(4, 8).cuda().eval()
            balle.update(force=True)
            calibration = CalibrationData(
                samples=(torch.rand(1,3,64,64,device="cuda"),),
                raw_targets=(torch.rand(1,3,64,64,device="cuda")*255,),
                dataset_name="mock-kodak", dataset_fingerprint="b"*64,
                normalization="divide_by_255", denormalization="multiply_by_255", data_range=255.0,
            )
            selection = select_balle_precision(
                balle, self.catalog, calibration, epsilon=1.0, p_ch=1,
                model_name="FactorizedPrior", device_capability=(9,0),
            )
        self.assertEqual(len(selection.config.assignments), 14)
        records = selection.config.probe_records
        self.assertTrue(records)
        self.assertTrue(all(record.get("status") == "measured" for record in records))
        for instance_id in {record["instance_id"] for record in records}:
            instance_records = [record for record in records if record["instance_id"] == instance_id]
            candidate_ids = [CandidateKey.from_dict(record["candidate_key"]).stable_id for record in instance_records]
            self.assertEqual(len(candidate_ids), len(set(candidate_ids)))
        metrics = {
            (record["instance_id"], CandidateKey.from_dict(record["candidate_key"]).stable_id): record
            for record in records
        }
        for assignment in selection.config.assignments:
            record = metrics[(assignment.instance_id, CandidateKey.from_dict(assignment.candidate_key).stable_id)]
            self.assertEqual(assignment.probe_rd_cost, record["probe_rd_cost"])
            self.assertEqual(assignment.probe_thr_gain, record["probe_thr_gain"])
            self.assertEqual(assignment.category, record["category"])
        self.assertTrue(selection.config.recovery_steps)
        self.assertTrue(selection.config.budget_met)

    def _select_one_conv(self, candidate_specs, measurements, epsilon=1.0):
        model = nn.Sequential(nn.Conv2d(1, 1, 1)).cuda().eval()
        op_type = nn.Conv2d
        candidates = []
        for precision, backend, implementation in candidate_specs:
            key = CandidateKey("conv2d", precision, backend, implementation)
            candidates.append(OperatorCandidate(
                key=key,
                factory=lambda module, context: nn.Conv2d(1, 1, 1, device=module.weight.device),
                capability=lambda module, context: (True, None),
            ))
        catalog = caiec.OperatorCatalog()
        catalog.register(CatalogEntry(OperatorSpec("conv2d", op_type), tuple(candidates)))
        calibration = CalibrationData(
            samples=(torch.ones(1, 1, 2, 2, device="cuda"),),
            raw_targets=(torch.ones(1, 1, 2, 2, device="cuda"),),
            dataset_name="mock", dataset_fingerprint="c" * 64,
            normalization="divide_by_255", denormalization="multiply_by_255", data_range=255.0,
        )
        calls = []

        def result(probe_model, calibration, **kwargs):
            calls.append(probe_model)
            index = len(calls) - 1
            latency, rd_cost = measurements[index]
            record = caiec.ProfileRecord(
                kind="coder", target="mock", candidate="mock", context={}, latency_ms=latency,
                bpp=0.1, psnr_db=30.0, rd_cost=rd_cost, measurement_scope="compress",
            )
            return caiec.FactorizedRDMeasurement(
                bpp=0.1, psnr_db=30.0, rd_cost=rd_cost,
                forward_latency_ms=latency, compress_latency_ms=0.5,
                decompress_latency_ms=0.5, sample_count=1, record=record,
            )

        with mock.patch("caiec.policies.caiec_selection.measure_factorized_warpdiv_rd", side_effect=result):
            selection = select_balle_precision(
                model, catalog, calibration, epsilon=epsilon, p_ch=1,
                model_name="mock", device_capability=(9, 0),
            )
        return selection, calls

    def test_fp16_gain_does_not_trigger_fp8_assignment(self):
        specs = (("fp16", "ref", "fp16-ref"), ("fp8", "fast", "fp8-slow"))
        # Reference latency=10; FP8 latency=11 gives gain <1, while FP16=9 is positive.
        selection, _ = self._select_one_conv(specs, [(10.0, 0.0), (11.0, 0.0), (9.0, 0.0), (9.0, 0.0)])
        assignment = selection.config.assignments[0]
        self.assertEqual(assignment.precision, "fp16")
        self.assertEqual(assignment.backend, "ref")
        self.assertAlmostEqual(assignment.probe_thr_gain, 1.1)

    def test_fp8_assignment_uses_fp8_candidate_metrics(self):
        specs = (("fp16", "ref", "fp16-ref"), ("fp8", "fast", "fp8-good"))
        # The fp8 candidate is faster than the reference and qualifies independently.
        selection, _ = self._select_one_conv(specs, [(10.0, 0.0), (8.0, 0.2), (9.0, 0.0), (9.0, 0.0)])
        assignment = selection.config.assignments[0]
        self.assertEqual(assignment.precision, "fp8")
        self.assertEqual(assignment.backend, "fast")
        self.assertAlmostEqual(assignment.probe_thr_gain, 1.2)
        self.assertAlmostEqual(assignment.probe_rd_cost, 0.2)

    def test_recovery_reports_final_fp16_candidate_metrics(self):
        specs = (("fp16", "ref", "fp16-ref"), ("fp8", "fast", "fp8-borderline"))
        # The FP8 probe qualifies, but the full configuration exceeds epsilon; recovery to FP16 passes.
        selection, _ = self._select_one_conv(
            specs, [(10.0, 0.0), (9.0, 0.05), (9.5, 0.02), (10.0, 0.3), (10.0, 0.04)], epsilon=0.1,
        )
        assignment = selection.config.assignments[0]
        self.assertEqual(assignment.precision, "fp16")
        self.assertEqual(assignment.backend, "ref")
        self.assertEqual(assignment.probe_rd_cost, 0.02)
        self.assertAlmostEqual(assignment.probe_thr_gain, 1.05)
        self.assertEqual(assignment.selection_reason, "recovered_to_fp16_or_fp32")
        self.assertTrue(selection.config.recovery_order)


if __name__ == "__main__":
    unittest.main()
