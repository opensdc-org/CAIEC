import unittest

import torch
from torch import nn

try:
    import triton
except ImportError:
    triton = None

from caiec.backends.pytorch.fp8_operators import FP8_MAX as PYTORCH_FP8_MAX, _quantize_fp8
from caiec.backends.triton.fp8_conv2d import (
    FP8TritonConv2d,
    FP8_MAX as TRITON_FP8_MAX,
    _triton_quantize,
    fp8_triton_conv2d_capability,
)


@unittest.skipUnless(torch.cuda.is_available() and triton is not None, "CUDA and Triton are required")
class TritonFP8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability() < (9, 0):
            raise unittest.SkipTest("Triton FP8 candidate requires sm90+")

    def test_non_aligned_conv2d(self):
        torch.manual_seed(11)
        source = nn.Conv2d(3, 5, 3, padding=1).cuda().eval()
        candidate = FP8TritonConv2d(3, 5, 3, padding=1, device="cuda").eval()
        candidate.load_state_dict(source.state_dict())
        supported, reason = fp8_triton_conv2d_capability(source, {})
        self.assertTrue(supported, reason)
        x = torch.randn(2, 3, 16, 16, device="cuda")
        with torch.inference_mode():
            reference = source(x)
            output = candidate(x)
        self.assertEqual(output.shape, reference.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertLess(float((output - reference).abs().mean()), 0.2)

    def test_quantizer_matches_pytorch_for_large_tensor(self):
        torch.manual_seed(17)
        tensor = torch.randn(8192, 144, device="cuda")
        scale = tensor.float().abs().amax() / PYTORCH_FP8_MAX
        reference = _quantize_fp8(tensor, scale)
        output = _triton_quantize(tensor.float(), scale)
        self.assertTrue(torch.isfinite(output.float()).all())
        self.assertLess(float((output.float() - reference.float()).abs().mean()), 1e-3)
        self.assertEqual(int((output.view(torch.uint8) != reference.view(torch.uint8)).sum()), 0)

    def test_cpu_is_unavailable(self):
        supported, reason = fp8_triton_conv2d_capability(nn.Conv2d(3, 5, 3), {})
        self.assertFalse(supported)
        self.assertIn("CUDA", reason)

    def test_quantizer_matches_pytorch_for_non_contiguous_tensor(self):
        # The Triton kernel flattens input, so a non-contiguous view must still
        # be quantized elementwise-identically to PyTorch's stride-aware cast.
        torch.manual_seed(23)
        tensor = torch.randn(128, 128, device="cuda").transpose(0, 1)
        self.assertFalse(tensor.is_contiguous())
        scale = tensor.float().abs().amax() / PYTORCH_FP8_MAX
        reference = _quantize_fp8(tensor, scale)
        output = _triton_quantize(tensor.float(), scale)
        self.assertTrue(torch.isfinite(output.float()).all())
        self.assertEqual(int((output.view(torch.uint8) != reference.view(torch.uint8)).sum()), 0)


if __name__ == "__main__":
    unittest.main()
