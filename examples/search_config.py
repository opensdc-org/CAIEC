"""Search/select the optimal CAIEC config for a CompressAI model and save it.

This is the exploration counterpart to ``infer_config.py``: given a dataset and
a CompressAI model, it runs CAIEC precision selection and the GA-ANS P_ch sweep
through ``accelerate()``, saves the per-operator precision config, and
benchmarks compress/decompress against the FP32 reference.

Supported models (``--model``): ``factorized`` (bmshj2018-factorized),
``hyperprior`` (bmshj2018-hyperprior), ``mbt2018-mean`` (MeanScaleHyperprior).

Prerequisites:
    - install CompressAI and CAIEC
    - build CAIEC's optional CUDA extension
    - run on a CUDA device supported by that extension

Examples (all parameters explicit):
    # Single image, fixed P_ch.
    python examples/search_config.py \\
        --model hyperprior \\
        --image /path/to/image.png \\
        --weights /path/to/bmshj2018-hyperprior-1.pth \\
        --quality 1 \\
        --p-ch 4 \\
        --repeats 10

    # Kodak dataset: search precision config and auto-select P_ch (omit --p-ch).
    python examples/search_config.py \\
        --model hyperprior \\
        --kodak /path/to/Kodak_24x3x512x768.f32 \\
        --weights /path/to/bmshj2018-hyperprior-1.pth \\
        --quality 1 \\
        --precision-budget 1.0 \\
        --batch-size 24 \\
        --benchmark-mode dataset \\
        --repeats 10

Optional flags: ``--profile`` writes a Perfetto trace; ``--precision-config``
reuses a saved per-operator config instead of searching.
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
from PIL import Image
from torchvision.transforms import functional as TF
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


def load_kodak(path: Path, device: torch.device) -> caiec.CalibrationData:
    return caiec.load_kodak_f32(path, device, dataset_name="kodak")


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        tensor = TF.to_tensor(image).unsqueeze(0)
    height, width = tensor.shape[-2:]
    # 64 is the LCM of the factorized (16x) and hyperprior (64x) downsampling.
    height_pad = (-height) % 64
    width_pad = (-width) % 64
    if height_pad or width_pad:
        tensor = torch.nn.functional.pad(tensor, (0, width_pad, 0, height_pad), mode="replicate")
    return tensor.to(device)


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
    parser.add_argument("--image", type=Path)
    parser.add_argument("--kodak", type=Path, help="external Kodak .f32 calibration dataset")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="local CompressAI checkpoint; defaults to data/<model>/<model>-<quality>.pth",
    )
    parser.add_argument("--quality", type=int, default=1, help="CompressAI Balle model quality")
    parser.add_argument(
        "--p-ch", type=int, default=None,
        help="latent channels per GA-ANS chunk; omit with --kodak to auto-select P",
    )
    parser.add_argument("--repeats", type=int, default=10, help="timed repetitions after warmup")
    parser.add_argument("--batch-size", type=int, default=24, help="Kodak benchmark batch size")
    parser.add_argument("--benchmark-mode", choices=("single", "dataset"), default="dataset",
                        help="benchmark one sample or the complete Kodak dataset")
    parser.add_argument("--precision-budget", type=float, default=None, help="CAIEC RD Cost epsilon for Kodak selection")
    parser.add_argument("--precision-config", type=Path, help="reuse a saved per-operator precision config")
    parser.add_argument("--profile", action="store_true", help="write a Perfetto-compatible fast_model trace")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if bool(args.image) == bool(args.kodak):
        parser.error("provide exactly one of --image or --kodak")
    if args.precision_config and args.kodak:
        parser.error("--precision-config and --kodak are mutually exclusive")
    if args.kodak and args.precision_budget is None:
        parser.error("--kodak requires --precision-budget unless --precision-config is used")

    if not torch.cuda.is_available():
        raise SystemExit("warp_div requires CUDA; install/build the optional CUDA extension first")
    if args.weights is None:
        args.weights = default_weights(args.model, args.quality)
    if not args.weights.is_file():
        raise SystemExit(f"local checkpoint does not exist: {args.weights}")
    device = torch.device("cuda")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model = build_model(args.model, args.quality)
    model.load_state_dict(checkpoint, strict=True)
    model = model.to(device).eval()
    model.update(force=True)
    calibration = load_kodak(args.kodak, device) if args.kodak else None
    if args.image:
        x = load_image(args.image, device)
        target = x
        benchmark_mode = "single"
        sample_count = 1
    elif args.benchmark_mode == "dataset":
        x = torch.cat(calibration.samples, dim=0)
        target = torch.cat(calibration.raw_targets, dim=0)
        benchmark_mode = "dataset_batch"
        sample_count = len(calibration.samples)
    else:
        x = calibration.samples[0]
        target = calibration.raw_targets[0]
        benchmark_mode = "single"
        sample_count = 1
    if x.shape[0] > args.batch_size and benchmark_mode == "dataset_batch":
        raise SystemExit("--batch-size must cover the complete Kodak dataset in dataset mode")
    if benchmark_mode == "dataset_batch" and x.shape[0] != args.batch_size:
        raise SystemExit(f"dataset mode requires --batch-size={x.shape[0]}")
    precision_config_path = args.precision_config
    precision_config_output_dir = (
        Path(__file__).resolve().parent / "precision_configs"
        if calibration is not None and precision_config_path is None
        else None
    )

    fast_model = caiec.accelerate(
        model,
        P=args.p_ch,
        budget=args.precision_budget,
        device=str(device),
        sample=x if args.image else None,
        calibration_data=calibration,
        dataset_name="kodak" if calibration is not None else None,
        precision_config_path=str(precision_config_path) if precision_config_path else None,
        precision_config_output_dir=(
            str(precision_config_output_dir) if precision_config_output_dir else None
        ),
    )

    def run_fast_profile():
        try:
            from torch.profiler import ProfilerActivity, profile, record_function
        except ImportError as exc:
            raise SystemExit(f"torch.profiler is unavailable: {exc}") from exc
        profile_root = Path(__file__).resolve().parent / "profiles"
        profile_path = profile_root / f"fast_model-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')}.json"
        profile_root.mkdir(parents=True, exist_ok=True)
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            # Keep the trace focused on CPU/GPU timing and kernel hotspots.
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as profiler:
            with torch.inference_mode(), record_function("fast_model_compress"):
                profiled_encoded = fast_model.compress(x)
            profiler.step()
            with torch.inference_mode(), record_function("fast_model_decompress"):
                fast_model.decompress(profiled_encoded["strings"], profiled_encoded["shape"])
            profiler.step()
        profiler.export_chrome_trace(str(profile_path))
        print(f"Perfetto trace: {profile_path}")
        return profiled_encoded

    if args.profile:
        encoded = run_fast_profile()
        decoded = fast_model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
        with torch.inference_mode():
            reference_encoded = model.compress(x)
            reference_decoded = model.decompress(
                reference_encoded["strings"], reference_encoded["shape"]
            )["x_hat"]
    else:
        with torch.inference_mode():
            reference_encoded = model.compress(x)
            reference_decoded = model.decompress(
                reference_encoded["strings"], reference_encoded["shape"]
            )["x_hat"]
            encoded = fast_model.compress(x)
            decoded = fast_model.decompress(encoded["strings"], encoded["shape"])["x_hat"]

    max_abs_error = float((decoded - reference_decoded).abs().max().item())
    mean_abs_error = float((decoded - reference_decoded).abs().mean().item())
    reference_payload = reference_encoded["strings"][0]
    payload = encoded["strings"][0]
    reference_psnr_input = reference_decoded * 255.0 if calibration is not None else reference_decoded
    accelerated_psnr_input = decoded * 255.0 if calibration is not None else decoded
    data_range = 255.0 if calibration is not None else 1.0
    reference_psnr = _psnr_db(reference_psnr_input, target, data_range)
    accelerated_psnr = _psnr_db(accelerated_psnr_input, target, data_range)
    reference_bpp = _bpp(reference_payload, x)
    accelerated_bpp = _bpp(payload, x)
    warmup = 2
    with torch.inference_mode():
        for _ in range(warmup):
            if not args.profile:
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
    reference_compress = by_name["reference_compress"]
    reference_decompress = by_name["reference_decompress"]
    accelerated_compress = by_name["warp_div_compress"]
    accelerated_decompress = by_name["warp_div_decompress"]
    summary = {
        "reference": {
            "compress_throughput_gb_s": reference_compress["throughput_gb_s"],
            "decompress_throughput_gb_s": reference_decompress["throughput_gb_s"],
            "bpp": reference_bpp,
            "psnr_db": reference_psnr,
        },
        "accelerated": {
            "compress_throughput_gb_s": accelerated_compress["throughput_gb_s"],
            "decompress_throughput_gb_s": accelerated_decompress["throughput_gb_s"],
            "bpp": accelerated_bpp,
            "psnr_db": accelerated_psnr,
        },
        "compress_speedup": accelerated_compress["speedup_vs_reference"],
        "decompress_speedup": accelerated_decompress["speedup_vs_reference"],
    }
    report_root = Path(__file__).resolve().parent / "reports"
    report_path = report_root / f"{type(model).__name__}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')}.json"
    report = {
        "summary": summary,
        "input": {
            "model": type(model).__name__, "quality": args.quality, "p_ch": args.p_ch,
            "device": str(device), "shape": list(x.shape), "repeats": args.repeats,
            "warmup": warmup, "data_range": data_range,
            "benchmark_mode": benchmark_mode, "batch_size": int(x.shape[0]),
            "sample_count": sample_count, "num_batches": 1,
            "throughput_basis": "complete_input_batch_bytes", "input_bytes": x.numel() * x.element_size(),
        },
        "timings": timings,
        "benchmark": {
            "mode": benchmark_mode,
            "batch_size": int(x.shape[0]),
            "sample_count": sample_count,
            "num_batches": 1,
            "batch_latency_ms": {
                item["operation"]: item["median_ms"] for item in timings
            },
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
        "payload": {
            "type": type(payload).__name__,
            "reference_bytes_device_local": _payload_elements(reference_payload),
            "accelerated_bytes_device_local": _payload_elements(payload),
            "reference_bytes_per_image": _payload_elements(reference_payload) / sample_count,
            "accelerated_bytes_per_image": _payload_elements(payload) / sample_count,
            "reference_bpp": reference_bpp,
            "accelerated_bpp": accelerated_bpp,
            "batch_size": int(x.shape[0]),
            "sample_count": sample_count,
            "payload_semantics": "device_local_warp_div_packed_payload",
        },
        "dataset": ({
            "name": calibration.dataset_name,
            "fingerprint": calibration.dataset_fingerprint,
            "samples": len(calibration.samples),
            "normalization": calibration.normalization,
            "denormalization": calibration.denormalization,
        } if calibration is not None else None),
        "precision_config_path": fast_model.acceleration_report.precision_config_path,
        "acceleration_report": fast_model.acceleration_report.to_dict(),
        "p_ch_selection": {
            "status": fast_model.acceleration_report.p_ch_selection_status,
            "reason": fast_model.acceleration_report.p_ch_selection_reason,
            "sweep": list(fast_model.acceleration_report.p_ch_sweep),
        },
        "candidate_pool": {
            "source": "specific_and_generic_catalog",
            "specific_backend": "specific-triton",
        },
    }
    report_root.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Detailed report: {report_path}")
    print("Note: WarpDivPayload is device-local and is not a persistent bytes bitstream.")


if __name__ == "__main__":
    main()
