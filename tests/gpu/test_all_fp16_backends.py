"""End-to-end Balle all-FP16 backend comparison.

The compression and decompression calls are intentionally kept in this test
file. This makes the measured path explicit:

    model.compress -> model.decompress

Both variants use CompressAI's original entropy coder. Only floating-point
transform operators are replaced; EntropyBottleneck remains FP32 and locked.
"""

from __future__ import annotations

import os
import statistics
import time
import unittest
from pathlib import Path

import torch

try:
    import triton
    from compressai.models import FactorizedPrior
    from compressai.zoo import bmshj2018_factorized
except ImportError:
    triton = None
    FactorizedPrior = None
    bmshj2018_factorized = None

import caiec


@unittest.skipUnless(
    torch.cuda.is_available() and triton is not None and FactorizedPrior is not None,
    "CUDA, Triton and CompressAI are required",
)
class AllFP16BackendComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability() < (7, 0):
            raise unittest.SkipTest("the selected CUDA device has no validated FP16 support")

    def setUp(self):
        torch.manual_seed(20261031)
        self.device = torch.device("cuda")
        kodak_path = os.getenv("CAIEC_KODAK_F32")
        weights_path = os.getenv("CAIEC_WEIGHTS")
        quality = int(os.getenv("CAIEC_QUALITY", "1"))
        if bool(kodak_path) != bool(weights_path):
            raise unittest.SkipTest(
                "set both CAIEC_KODAK_F32 and CAIEC_WEIGHTS for Kodak"
            )
        if kodak_path and weights_path:
            if not Path(kodak_path).is_file() or not Path(weights_path).is_file():
                raise unittest.SkipTest("Kodak data or checkpoint path does not exist")
            self.dataset = "kodak"
            calibration = caiec.load_kodak_f32(
                kodak_path, self.device, dataset_name="kodak"
            )
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            self.source = bmshj2018_factorized(quality=quality, pretrained=False)
            self.source.load_state_dict(checkpoint, strict=True)
            self.source = self.source.to(self.device).eval()
            self.source.update(force=True)
            self.sample = torch.cat(calibration.samples, dim=0)
            self.target = torch.cat(calibration.raw_targets, dim=0)
            self.data_range = 255.0
            self.dataset_fingerprint = calibration.dataset_fingerprint
        else:
            self.dataset = "random_smoke"
            self.source = FactorizedPrior(N=8, M=12).to(self.device).eval()
            self.source.update(force=True)
            self.sample = torch.rand(2, 3, 64, 64, device=self.device)
            self.target = self.sample
            self.data_range = 1.0
            self.dataset_fingerprint = None
        self.catalog = caiec.build_balle_catalog()

    def _build_all_fp16(self, backend: str):
        assignments = {}
        modules = dict(self.source.named_modules(remove_duplicate=False))
        for instance in self.catalog.inventory(self.source):
            if instance.logical_op not in {"conv2d", "conv_transpose2d", "gdn", "igdn"}:
                continue
            candidate = self.catalog.candidate(instance.logical_op, "fp16", backend)
            supported, reason = candidate.capability(modules[instance.module_path], {"training": False})
            self.assertTrue(supported, f"{instance.module_path}: {reason}")
            assignments[instance.instance_id] = candidate.key

        converted, applications = self.catalog.apply(
            self.source, assignments, backend=None,
        )
        self.assertEqual(len(applications), len(assignments))
        self.assertTrue(all(item.applied for item in applications))
        self.assertEqual(
            {(item.precision, item.backend) for item in applications},
            {("fp16", backend)},
        )
        self.assertEqual(
            converted.entropy_bottleneck._quantized_cdf.dtype,
            torch.int32,
        )
        self.assertTrue(torch.equal(
            converted.entropy_bottleneck._quantized_cdf,
            self.source.entropy_bottleneck._quantized_cdf,
        ))
        return converted

    @staticmethod
    def _stream_bytes(strings) -> list[bytes]:
        result = []
        for group in strings:
            if isinstance(group, (bytes, bytearray, memoryview)):
                result.append(bytes(group))
            else:
                result.extend(bytes(item) for item in group)
        return result

    def _measure_variant(self, model):
        # Explicit reference path: this is the path whose bpp and PSNR are
        # being compared, not an operator-only proxy.
        with torch.inference_mode():
            encoded = model.compress(self.sample)
            decoded = model.decompress(
                encoded["strings"], encoded["shape"],
            )["x_hat"]

        compress_times = []
        decompress_times = []
        for _ in range(2):
            with torch.inference_mode():
                model.compress(self.sample)
                model.decompress(encoded["strings"], encoded["shape"])
        for _ in range(5):
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            with torch.inference_mode():
                model.compress(self.sample)
            torch.cuda.synchronize(self.device)
            compress_times.append((time.perf_counter() - start) * 1000.0)

            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            with torch.inference_mode():
                model.decompress(encoded["strings"], encoded["shape"])
            torch.cuda.synchronize(self.device)
            decompress_times.append((time.perf_counter() - start) * 1000.0)

        compress_ms = statistics.median(compress_times)
        decompress_ms = statistics.median(decompress_times)
        pixels = self.sample.shape[0] * self.sample.shape[-2] * self.sample.shape[-1]
        bpp = sum(len(item) for item in self._stream_bytes(encoded["strings"])) * 8 / pixels
        reconstruction = decoded.float() * self.data_range
        target = self.target.float()
        mse = float((reconstruction - target).square().mean().item())
        psnr = (
            float("inf") if mse == 0 else
            20.0 * torch.log10(torch.tensor(self.data_range)).item()
            - 10.0 * torch.log10(torch.tensor(mse)).item()
        )
        aggregate_ms = compress_ms + decompress_ms
        return {
            "bpp": bpp,
            "psnr_db": psnr,
            "compress_ms": compress_ms,
            "decompress_ms": decompress_ms,
            "aggregate_ms": aggregate_ms,
            "compress_images_per_second": self.sample.shape[0] / (compress_ms / 1000),
            "decompress_images_per_second": self.sample.shape[0] / (decompress_ms / 1000),
            "aggregate_images_per_second": self.sample.shape[0] / (aggregate_ms / 1000),
            "strings": encoded["strings"],
            "shape": encoded["shape"],
            "reconstruction": decoded,
        }

    def test_pytorch_and_triton_full_fp16_compress_decompress_metrics(self):
        pytorch_model = self._build_all_fp16("pytorch-cudnn")
        triton_model = self._build_all_fp16("triton")
        pytorch = self._measure_variant(pytorch_model)
        triton_result = self._measure_variant(triton_model)

        self.assertEqual(pytorch["shape"], triton_result["shape"])
        pytorch_streams = self._stream_bytes(pytorch["strings"])
        triton_streams = self._stream_bytes(triton_result["strings"])
        self.assertEqual(len(pytorch_streams), len(triton_streams))
        self.assertTrue(all(torch.isfinite(value).all() for value in (
            pytorch["reconstruction"], triton_result["reconstruction"],
        )))
        self.assertGreater(pytorch["bpp"], 0.0)
        self.assertGreater(triton_result["bpp"], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor([pytorch["psnr_db"], triton_result["psnr_db"]])).all())

        print({
            "dataset": self.dataset,
            "dataset_fingerprint": self.dataset_fingerprint,
            "sample_shape": list(self.sample.shape),
            "data_range": self.data_range,
            "pytorch_fp16": {key: value for key, value in pytorch.items() if key not in {"strings", "reconstruction"}},
            "triton_fp16": {key: value for key, value in triton_result.items() if key not in {"strings", "reconstruction"}},
            "bpp_delta_triton_minus_pytorch": triton_result["bpp"] - pytorch["bpp"],
            "psnr_delta_db_triton_minus_pytorch": triton_result["psnr_db"] - pytorch["psnr_db"],
            "aggregate_speedup_triton_vs_pytorch": pytorch["aggregate_ms"] / triton_result["aggregate_ms"],
            "bitstream_equal": pytorch_streams == triton_streams,
        })


if __name__ == "__main__":
    unittest.main()
