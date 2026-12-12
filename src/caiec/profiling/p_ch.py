"""GA-ANS P_ch sweep measurements for final mixed-precision models."""

from __future__ import annotations

import math
import statistics
import time
from typing import Sequence

import torch

from .rd import CalibrationData
from ..coders.factory import build_warp_div_codec
from ..policies.p_ch import choose_p_ch, legal_p_candidates


def default_p_candidates(channel_count: int) -> tuple[int, ...]:
    values = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
    return legal_p_candidates(channel_count, values)


def _packed_numel(payload) -> int:
    if isinstance(payload, (tuple, list)):
        return sum(item.packed.numel() for item in payload)
    return int(payload.packed.numel())


def sweep_p_ch(
    model,
    calibration: CalibrationData,
    *,
    model_name: str,
    candidates: Sequence[int] | None = None,
    warmup: int = 3,
    repetitions: int = 5,
    relative_tolerance: float = 0.10,
    plateau_delta: float = 0.05,
    plateau_patience: int = 2,
):
    """Measure P values on one fixed transform model.

    Inference time ``T_inf`` is measured by timing ``model.forward()`` directly
    (no entropy coding happens in forward).  Then ``analyze()`` collects the
    symbols/indexes for every latent once, and each ``p_ch`` only re-measures
    the pure GA-ANS ``encode_latent``/``decode_latent`` calls ``T_ec``, summed
    across all latents (z and y for hyperprior models).  This works uniformly
    for factorized and hyperprior codecs.
    """
    codec = build_warp_div_codec(model, 1)
    p_values = legal_p_candidates(codec.max_p_ch, candidates or default_p_candidates(codec.max_p_ch))
    samples = calibration.samples
    raw_targets = calibration.raw_targets
    device = next(model.parameters()).device

    latents = []
    forward_times: list[float] = []
    total_pixels = 0
    squared_error = 0.0
    value_count = 0

    with torch.inference_mode():
        for sample, raw_target in zip(samples, raw_targets):
            if sample.device != device or raw_target.device != device:
                raise ValueError("calibration samples/targets must be on the target CUDA device")
            for _ in range(warmup):
                model(sample)
                codec.analyze(sample)
            latent = codec.analyze(sample)
            latents.append(latent)
            x_hat = None
            for _ in range(repetitions):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                out = model(sample)
                torch.cuda.synchronize(device)
                forward_times.append((time.perf_counter() - start) * 1000.0)
                x_hat = out["x_hat"]
            decoded_raw = x_hat.float() * 255.0
            if decoded_raw.shape != raw_target.shape:
                raise ValueError("decoded output shape differs from raw calibration target")
            squared_error += float((decoded_raw - raw_target.float()).square().sum().item())
            value_count += x_hat.numel()
            total_pixels += sample.numel()

    mse = squared_error / value_count
    psnr_db = 0.0 if mse == 0 else 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)
    if not math.isfinite(psnr_db):
        psnr_db = 0.0
    forward_ms = statistics.median(forward_times)
    inference_total_ms = forward_ms

    measurements = []
    for p_ch in p_values:
        compress_codec_times: list[float] = []
        decompress_codec_times: list[float] = []
        total_bits = 0
        for latent in latents:
            for _ in range(repetitions):
                timing = {}
                payload = codec.encode_latent(latent, p_ch, timing=timing)
                compress_codec_times.append(timing["compress_codec_ms"])
                timing = {}
                codec.decode_latent(payload, latent, p_ch, timing=timing)
                decompress_codec_times.append(timing["decompress_codec_ms"])
                total_bits += _packed_numel(payload) * 8
        bpp = total_bits / total_pixels
        compress_codec_ms = statistics.median(compress_codec_times)
        decompress_codec_ms = statistics.median(decompress_codec_times)
        codec_total_ms = compress_codec_ms + decompress_codec_ms
        measurements.append({
            "p_ch": p_ch,
            "bpp": bpp,
            "psnr_db": psnr_db,
            "forward_latency_ms": forward_ms,
            "inference_total_ms": inference_total_ms,
            "codec_total_ms": codec_total_ms,
            "compress_codec_ms": compress_codec_ms,
            "decompress_codec_ms": decompress_codec_ms,
            "codec_to_inference_ratio": codec_total_ms / max(inference_total_ms, 1e-12),
            "rd_cost": math.log10(bpp) - psnr_db,
            "sample_count": len(samples),
            "warmup": warmup,
            "repetitions_per_sample": repetitions,
            "payload_semantics": "device_local_warp_div_packed_payload",
        })
    selection = choose_p_ch(
        measurements,
        relative_tolerance=relative_tolerance,
        plateau_delta=plateau_delta,
        plateau_patience=plateau_patience,
    )
    for item in measurements:
        ratio = item["codec_to_inference_ratio"]
        item["relative_time_error"] = abs(ratio - 1.0)
        item["passed_balance"] = item["relative_time_error"] <= relative_tolerance
        item["selected"] = item["p_ch"] == selection.selected_p_ch
    return selection, tuple(measurements)
