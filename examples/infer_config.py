"""Load a saved CAIEC config and run pure inference + benchmark on a dataset.

This is the deployment/replay counterpart to ``search_config.py``: it does
*not* run precision selection or a P_ch sweep. It loads a previously saved
precision config (produced by ``search_config.py --kodak ... --precision-budget
...``), applies it through ``accelerate(precision_config_path=...)``, and
benchmarks compress/decompress throughput and quality against the FP32
reference on the whole dataset.

Supported models (``--model``): ``factorized`` (bmshj2018-factorized),
``hyperprior`` (bmshj2018-hyperprior), ``mbt2018-mean`` (MeanScaleHyperprior).

Example (all parameters explicit; omit ``--p-ch`` to read P_ch from the config):
    python examples/infer_config.py \\
        --model hyperprior \\
        --kodak /path/to/Kodak_24x3x512x768.f32 \\
        --weights /path/to/bmshj2018-hyperprior-1.pth \\
        --precision-config examples/precision_configs/ScaleHyperprior/kodak-....json \\
        --quality 1 \\
        --batch-size 24 \\
        --repeats 10

Optional flags: ``--profile`` writes a Perfetto trace; ``--p-ch N`` forces a
specific P_ch (must match the config's P_ch).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
from compressai.zoo import bmshj2018_factorized, bmshj2018_hyperprior
from compressai.models import MeanScaleHyperprior

import caiec


MODEL_NAMES = ("factorized", "hyperprior", "mbt2018-mean")
_MEAN_SCALE_CFG = {
    1: (128, 192), 2: (128, 192), 3: (128, 192), 4: (128, 192),
    5: (192, 320), 6: (192, 320), 7: (192, 320), 8: (192, 320),
}
_WEIGHT_DIRS = {
    "factorized": "bmshj2018-factorized",
    "hyperprior": "bmshj2018-hyperprior",
    "mbt2018-mean": "mbt2018-mean",
}


def build_model(name: str, quality: int):
    if name == "factorized":
        return bmshj2018_factorized(quality, pretrained=False)
    if name == "hyperprior":
        return bmshj2018_hyperprior(quality, pretrained=False)
    if name == "mbt2018-mean":
        n, m = _MEAN_SCALE_CFG[quality]
        return MeanScaleHyperprior(n, m)
    raise ValueError(f"unknown model {name!r}")


def default_weights(name: str, quality: int, data_root: str = "data") -> Path:
    directory = _WEIGHT_DIRS[name]
    return Path(data_root) / directory / f"{directory}-{quality}.pth"


def _psnr_db(reconstruction: torch.Tensor, target: torch.Tensor, data_range: float) -> float:
    mse = float((reconstruction.float() - target.float()).square().mean().item())
    if mse == 0.0:
        return 0.0
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def _payload_elements(payload: Any) -> int:
    if hasattr(payload, "packed"):
        return int(payload.packed.numel())
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return len(payload)
    if isinstance(payload, torch.Tensor):
        return int(payload.numel() * payload.element_size())
    if isinstance(payload, (list, tuple)):
        return sum(_payload_elements(item) for item in payload)
    raise TypeError(f"unsupported payload type: {type(payload).__name__}")


def _bpp(payload: Any, sample: torch.Tensor) -> float:
    return float(_payload_elements(payload) * 8 / sample.numel())


def _measure(
    label: str,
    operation: Callable[[], Any],
    repeats: int,
    throughput_bytes: int,
) -> dict[str, float | str]:
    samples: list[float] = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        operation()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    median_ms = statistics.median(samples)
    throughput_gb_s = (
        throughput_bytes / (median_ms / 1000.0) / 1e9
        if median_ms else float("inf")
    )
    return {
        "operation": label,
        "median_ms": median_ms,
        "min_ms": min(samples),
        "throughput_gb_s": throughput_gb_s,
        "throughput_bytes_per_call": throughput_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="factorized",
                        help="CompressAI model to accelerate")
    parser.add_argument("--kodak", type=Path, required=True,
                        help="external Kodak .f32 calibration dataset")
    parser.add_argument("--weights", type=Path, default=None,
                        help="local CompressAI checkpoint; defaults to data/<model>/<model>-<quality>.pth")
    parser.add_argument("--precision-config", type=Path, required=True,
                        help="saved CAIEC precision config produced by search_config.py")
    parser.add_argument("--quality", type=int, default=1, help="CompressAI Balle model quality")
    parser.add_argument("--p-ch", type=int, default=None,
                        help="must match the config's p_ch; omit to use the config's p_ch")
    parser.add_argument("--repeats", type=int, default=10, help="timed repetitions after warmup")
    parser.add_argument("--batch-size", type=int, default=24, help="dataset batch size")
    parser.add_argument("--profile", action="store_true", help="write a Perfetto-compatible trace")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("warp_div requires CUDA; install/build the optional CUDA extension first")
    if args.weights is None:
        args.weights = default_weights(args.model, args.quality)
    if not args.weights.is_file():
        raise SystemExit(f"local checkpoint does not exist: {args.weights}")
    if not args.precision_config.is_file():
        raise SystemExit(f"precision config does not exist: {args.precision_config}")

    device = torch.device("cuda")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model = build_model(args.model, args.quality)
    model.load_state_dict(checkpoint, strict=True)
    model = model.to(device).eval()
    model.update(force=True)

    calibration = caiec.load_kodak_f32(args.kodak, device, dataset_name="kodak")

    fast_model = caiec.accelerate(
        model,
        P=args.p_ch,
        device=str(device),
        calibration_data=calibration,
        dataset_name=calibration.dataset_name,
        precision_config_path=str(args.precision_config),
    )

    x = torch.cat(calibration.samples, dim=0)
    target = torch.cat(calibration.raw_targets, dim=0)
    if x.shape[0] != args.batch_size:
        raise SystemExit(f"dataset has {x.shape[0]} samples but --batch-size={args.batch_size}")

    with torch.inference_mode():
        reference_encoded = model.compress(x)
        reference_decoded = model.decompress(
            reference_encoded["strings"], reference_encoded["shape"]
        )["x_hat"]
        encoded = fast_model.compress(x)
        decoded = fast_model.decompress(encoded["strings"], encoded["shape"])["x_hat"]

    reference_psnr = _psnr_db(reference_decoded * 255.0, target, 255.0)
    accelerated_psnr = _psnr_db(decoded * 255.0, target, 255.0)
    max_abs_error = float((decoded - reference_decoded).abs().max().item())
    mean_abs_error = float((decoded - reference_decoded).abs().mean().item())
    reference_payload = reference_encoded["strings"][0]
    payload = encoded["strings"][0]

    warmup = 2
    with torch.inference_mode():
        for _ in range(warmup):
            model.compress(x)
            model.decompress(reference_encoded["strings"], reference_encoded["shape"])
            fast_model.compress(x)
            fast_model.decompress(encoded["strings"], encoded["shape"])
        timings = [
            _measure(
                "reference_compress", lambda: model.compress(x), args.repeats,
                x.numel() * x.element_size(),
            ),
            _measure(
                "reference_decompress",
                lambda: model.decompress(reference_encoded["strings"], reference_encoded["shape"]),
                args.repeats, x.numel() * x.element_size(),
            ),
            _measure(
                "warp_div_compress", lambda: fast_model.compress(x), args.repeats,
                x.numel() * x.element_size(),
            ),
            _measure(
                "warp_div_decompress",
                lambda: fast_model.decompress(encoded["strings"], encoded["shape"]),
                args.repeats, x.numel() * x.element_size(),
            ),
        ]

    by_name = {item["operation"]: item for item in timings}
    for operation in ("compress", "decompress"):
        reference_ms = float(by_name[f"reference_{operation}"]["median_ms"])
        warp_div_ms = float(by_name[f"warp_div_{operation}"]["median_ms"])
        by_name[f"warp_div_{operation}"]["speedup_vs_reference"] = (
            reference_ms / warp_div_ms if warp_div_ms else float("inf")
        )

    summary = {
        "reference": {
            "compress_throughput_gb_s": by_name["reference_compress"]["throughput_gb_s"],
            "decompress_throughput_gb_s": by_name["reference_decompress"]["throughput_gb_s"],
            "psnr_db": reference_psnr,
            "bpp": _bpp(reference_payload, x),
        },
        "accelerated": {
            "compress_throughput_gb_s": by_name["warp_div_compress"]["throughput_gb_s"],
            "decompress_throughput_gb_s": by_name["warp_div_decompress"]["throughput_gb_s"],
            "psnr_db": accelerated_psnr,
            "bpp": _bpp(payload, x),
        },
        "compress_speedup": by_name["warp_div_compress"]["speedup_vs_reference"],
        "decompress_speedup": by_name["warp_div_decompress"]["speedup_vs_reference"],
    }

    sample_count = len(calibration.samples)
    report = {
        "summary": summary,
        "input": {
            "model": type(model).__name__, "quality": args.quality,
            "device": str(device), "shape": list(x.shape), "repeats": args.repeats,
            "warmup": warmup, "data_range": 255.0,
            "batch_size": int(x.shape[0]), "sample_count": sample_count,
            "input_bytes": x.numel() * x.element_size(),
            "precision_config_path": str(args.precision_config),
            "p_ch": fast_model.acceleration_report.p_ch,
        },
        "timings": timings,
        "benchmark": {
            "batch_size": int(x.shape[0]),
            "sample_count": sample_count,
            "per_image_latency_ms": {
                item["operation"]: item["median_ms"] / sample_count for item in timings
            },
            "images_per_second": {
                item["operation"]: sample_count / (item["median_ms"] / 1000.0)
                for item in timings
            },
        },
        "quality": {
            "reference_psnr_db": reference_psnr,
            "accelerated_psnr_db": accelerated_psnr,
            "psnr_delta_db": accelerated_psnr - reference_psnr,
            "max_abs_error_between_outputs": max_abs_error,
            "mean_abs_error_between_outputs": mean_abs_error,
        },
        "acceleration_report": fast_model.acceleration_report.to_dict(),
    }
    report_root = Path(__file__).resolve().parent / "reports"
    report_path = report_root / f"infer-{type(model).__name__}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')}.json"
    report_root.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Applied config: {args.precision_config}")
    print(f"P_ch: {fast_model.acceleration_report.p_ch} "
          f"(status={fast_model.acceleration_report.p_ch_selection_status})")
    print(f"Detailed report: {report_path}")
    print("Note: accelerated bpp is the device-local warp_div packed buffer size, "
          "not a persistent bytes bitstream; reference bpp is RANS bytes.")


if __name__ == "__main__":
    main()
