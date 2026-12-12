"""Public API: replace Ballé g_a/g_s while retaining the original model and entropy coder."""
from __future__ import annotations

from copy import deepcopy

import torch

from .calibration import scale_tensors
from .checks import FrozenInference, check_transform, compute_dtype
from .transforms import AnalysisTransform, SynthesisTransform, MixedAnalysis, MixedSynthesis


class BalleTransform(FrozenInference):
    """Public transform boundary: NCHW input and FP32 NCHW output."""

    def __init__(self, implementation, in_channels):
        super().__init__()
        self.implementation = implementation
        self.in_channels = in_channels
        self.eval()

    def forward(self, x):
        self.check_input(x, self.in_channels)
        return self.implementation(x).float().contiguous()


@torch.inference_mode()
def convert_transform(reference, region, precision="fp32", *, calibration=None):
    """Convert one g_a or g_s; reference is the original FP32 Sequential module."""
    if precision not in ("fp32", "fp16", "mixed"):
        raise ValueError("Choose fp32, fp16 or mixed.")
    check_transform(reference, region)
    source = deepcopy(reference)  # Prepared buffers do not share storage with the caller's model.
    if precision == "mixed":
        device = next(source.parameters()).device
        if torch.cuda.get_device_capability(device) < (8, 9):
            raise RuntimeError("FP8 Mix requires NVIDIA SM 8.9 or newer.")
        scales = scale_tensors(calibration, region, device)
        implementation = MixedAnalysis(source, scales) if region == "g_a" else MixedSynthesis(source, scales)
    else:
        dtype = compute_dtype(precision)
        implementation = AnalysisTransform(source, dtype) if region == "g_a" else SynthesisTransform(source, dtype)
    return BalleTransform(implementation, source[0].in_channels)


@torch.inference_mode()
def convert_balle(reference, precision="fp32", *, calibration=None):
    """Return an independent model copy, replacing only g_a/g_s without calling update() or rebuilding CDFs."""
    if not hasattr(reference, "entropy_bottleneck") or hasattr(reference, "h_a") or hasattr(reference, "h_s"):
        raise TypeError("Only Ballé FactorizedPrior is supported.")
    if reference.training or reference.entropy_bottleneck.training:
        raise ValueError("Load the FP32 reference on CUDA and call eval() first.")
    check_transform(reference.g_a, "g_a")
    check_transform(reference.g_s, "g_s")
    device = next(reference.g_a.parameters()).device
    if next(reference.g_s.parameters()).device != device:
        raise ValueError("g_a and g_s must be on the same CUDA device.")
    if any(p.device != device or p.dtype != torch.float32 for p in reference.entropy_bottleneck.parameters()):
        raise ValueError("Keep the entropy model on the same CUDA device in FP32.")
    if reference.g_a[6].out_channels != reference.g_s[0].in_channels:
        raise ValueError("Analysis and synthesis latent channels do not match.")

    model = deepcopy(reference)
    model.g_a = convert_transform(reference.g_a, "g_a", precision, calibration=calibration)
    model.g_s = convert_transform(reference.g_s, "g_s", precision, calibration=calibration)
    model.requires_grad_(False)
    model.balle_optimization = {"precision": precision, "internal_layout": "NHWC", "boundary_dtype": "float32"}
    return model.eval()
