"""Explicit contracts for frozen inference weights and Ballé geometry."""
from __future__ import annotations

import torch
from torch import nn

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "fp8": torch.float8_e4m3fn}


def compute_dtype(precision: str) -> torch.dtype:
    if precision not in DTYPES:
        raise ValueError("Single operators support precision='fp32', 'fp16' or 'fp8'; mixed is a transform policy.")
    return DTYPES[precision]


def check_conv(layer: nn.Module, *, transpose: bool = False) -> None:
    expected = nn.ConvTranspose2d if transpose else nn.Conv2d
    if not isinstance(layer, expected):
        raise TypeError(f"Expected {expected.__name__}, got {type(layer).__name__}")
    geometry = (
        layer.kernel_size == (5, 5) and layer.stride == (2, 2)
        and layer.padding == (2, 2) and layer.dilation == (1, 1)
        and layer.groups == 1 and layer.bias is not None
        and layer.padding_mode == "zeros"
    )
    if transpose:
        geometry = geometry and layer.output_padding == (1, 1)
    if not geometry:
        raise ValueError("Only Ballé 5x5, stride=2, padding=2, dilation=1, groups=1, bias=True "
                         "is supported; deconv additionally requires output_padding=1.")


def check_gdn(layer: nn.Module, channels: int, inverse: bool) -> None:
    required = ("beta", "gamma", "beta_reparam", "gamma_reparam", "inverse")
    if not all(hasattr(layer, name) for name in required):
        raise TypeError("Expected a CompressAI-compatible GDN module with beta/gamma reparameterizers.")
    if bool(layer.inverse) != inverse:
        raise ValueError("GDN/IGDN inverse flag does not match the transform position.")
    if layer.beta.numel() != channels or layer.gamma.numel() != channels * channels:
        raise ValueError("Expected full channel-by-channel gamma and one beta per channel.")


def check_transform(reference: nn.Module, region: str) -> None:
    if region not in ("g_a", "g_s"):
        raise ValueError("region must be 'g_a' or 'g_s'")
    if reference.training:
        raise ValueError("Call reference.eval() before conversion; this library is inference-only.")
    if not isinstance(reference, nn.Sequential) or len(reference) != 7:
        raise ValueError("Expected the seven-module Ballé FactorizedPrior g_a/g_s sequence.")
    for index in (0, 2, 4, 6):
        conv = reference[index]
        check_conv(conv, transpose=region == "g_s")
        if index:
            if conv.in_channels != reference[index - 2].out_channels:
                raise ValueError("Transform channel dimensions are inconsistent.")
        if index < 6:
            check_gdn(reference[index + 1], conv.out_channels, inverse=region == "g_s")
    tensors = list(reference.parameters()) + list(reference.buffers())
    if not tensors or any(not t.is_cuda for t in tensors):
        raise ValueError("Move the loaded reference transform to a CUDA device before conversion.")
    if any(t.device != tensors[0].device for t in tensors):
        raise ValueError("All transform tensors must be on the same CUDA device.")
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in tensors):
        raise ValueError("Convert from FP32 reference weights, then choose compute precision explicitly.")


class FrozenInference(nn.Module):
    """Prepared buffers may move between CUDA devices, but may not change dtype."""

    def train(self, mode: bool = True):
        if mode:
            raise RuntimeError("Prepared manual kernels are inference-only; use the reference model for training.")
        return super().train(False)

    def _apply(self, fn, recurse=True):
        buffer = next(self.buffers(), None)
        if buffer is not None:
            dtypes = {b.dtype for b in self.buffers() if b.is_floating_point()}
            for dtype in dtypes:
                probe = fn(torch.empty(0, dtype=dtype, device=buffer.device))
                if probe.dtype != dtype or probe.device.type != "cuda":
                    raise RuntimeError("Move/change precision on the FP32 reference and reconvert. "
                                       "Prepared weights cannot change dtype or move to CPU.")
        return super()._apply(fn, recurse=recurse)

    def check_input(self, x: torch.Tensor, channels: int) -> None:
        if self.training or x.requires_grad:
            raise RuntimeError("Inference only: call eval() and supply an input without requires_grad.")
        if x.ndim != 4 or x.shape[1] != channels or min(x.shape) < 1:
            raise ValueError(f"Expected a non-empty NCHW tensor with {channels} channels.")
        if not x.is_cuda or x.dtype not in (torch.float16, torch.float32):
            raise ValueError("Expected CUDA FP32 or FP16 NCHW input.")
        if x.device != next(self.buffers()).device:
            raise ValueError("Input and prepared weights must be on the same CUDA device.")
