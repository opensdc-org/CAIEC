"""Standalone Conv, Deconv, and GDN/IGDN interfaces with NCHW inputs and outputs.

Load source checkpoints first. These classes hold prepared buffers, not trainable
parameters. Boundary layout conversion is included in forward and its timing.
"""
from __future__ import annotations

import torch
from torch import nn

from .checks import FrozenInference, check_conv, check_gdn, compute_dtype
from .kernels.conv_gdn import nhwc_conv2d, nhwc_gdn
from .kernels.deconv import parity_fp16_deconv2d
from .kernels.deconv import nhwc_subpixel_to_nchw
from .kernels.weights import make_nhwc_subpixel_weight, pack_fp16_deconv_weight, pack_weight_per_output, pack_parity_weight
from .kernels.fp8 import fp8_nhwc_conv2d, static_quantize_fp8
from .kernels.deconv import parity_static_fp8_deconv2d
from .kernels.fp8 import nhwc_gdn_with_output_policy


def _check_source(layer: nn.Module) -> None:
    tensors = list(layer.parameters()) + list(layer.buffers())
    if layer.training or not tensors:
        raise ValueError("Load weights, move the FP32 reference to CUDA and call eval() first.")
    if any(not t.is_cuda or t.device != tensors[0].device for t in tensors):
        raise ValueError("Source tensors must share a CUDA device.")
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in tensors):
        raise ValueError("Prepare from FP32 source weights; choose compute precision via the precision argument.")


class BalleConv2d(FrozenInference):
    """Ballé 5x5 stride-2 convolution. Input/output NCHW."""

    def __init__(self, reference: nn.Conv2d, precision: str = "fp32"):
        super().__init__()
        check_conv(reference)
        _check_source(reference)
        self.dtype = compute_dtype(precision)
        self.in_channels, self.out_channels = reference.in_channels, reference.out_channels
        weight_hwio = reference.weight.detach().to(self.dtype).permute(2, 3, 1, 0).contiguous()
        if precision == "fp8":
            weight_hwio, weight_scale = pack_weight_per_output(weight_hwio.float())
            self.register_buffer("weight_scale", weight_scale)
            self.register_buffer("input_scale", torch.ones((), device=reference.weight.device, dtype=torch.float32))
        self.register_buffer("weight_hwio", weight_hwio)
        self.register_buffer("bias", reference.bias.detach().to(torch.float16 if precision == "fp8" else self.dtype).clone().contiguous())
        self.eval()

    @classmethod
    def from_module(cls, reference, precision="fp32"):
        return cls(reference, precision)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x, self.in_channels)
        value = x.to(torch.float16 if self.dtype == torch.float8_e4m3fn else self.dtype).permute(0, 2, 3, 1).contiguous()
        if self.dtype == torch.float8_e4m3fn:
            value = static_quantize_fp8(value, self.input_scale)
            value = fp8_nhwc_conv2d(
                value, self.weight_hwio, self.bias, self.input_scale, self.weight_scale,
                stride=2, padding=2,
            )
        else:
            value = nhwc_conv2d(value, self.weight_hwio, self.bias, stride=2, padding=2)
        return value.permute(0, 3, 1, 2).contiguous()


class BalleConvTranspose2d(FrozenInference):
    """Ballé 5x5 stride-2 deconv; FP32 subpixel or FP16 parity-direct."""

    def __init__(self, reference: nn.ConvTranspose2d, precision: str = "fp32", *, last_layer: bool = False):
        super().__init__()
        check_conv(reference, transpose=True)
        _check_source(reference)
        self.dtype = compute_dtype(precision)
        self.in_channels, self.out_channels = reference.in_channels, reference.out_channels
        # The full manual synthesis uses subpixel also for the final FP16 RGB layer.
        self.parity = precision == "fp16" and not last_layer
        self.fp8 = precision == "fp8"
        if self.fp8:
            weight, weight_scale = pack_parity_weight(reference.weight)
            self.register_buffer("weight_scale", weight_scale)
            self.register_buffer("input_scale", torch.ones((), device=reference.weight.device, dtype=torch.float32))
            bias = reference.bias.detach().half().clone().contiguous()
        elif self.parity:
            weight = pack_fp16_deconv_weight(reference.weight)
            bias = reference.bias.detach().half().clone().contiguous()
        else:
            weight, bias = make_nhwc_subpixel_weight(reference.weight.detach().to(self.dtype), reference.bias.detach().to(self.dtype))
        self.register_buffer("prepared_weight", weight)
        self.register_buffer("bias", bias)
        self.eval()

    @classmethod
    def from_module(cls, reference, precision="fp32", *, last_layer=False):
        return cls(reference, precision, last_layer=last_layer)

    def forward(self, x: torch.Tensor, output_size=None) -> torch.Tensor:
        if output_size is not None:
            raise ValueError("Dynamic output_size is unsupported; Ballé output height/width equal 2x input.")
        self.check_input(x, self.in_channels)
        value = x.to(self.dtype).permute(0, 2, 3, 1).contiguous()
        if self.fp8:
            value = static_quantize_fp8(value, self.input_scale)
            return parity_static_fp8_deconv2d(
                value, self.input_scale, self.prepared_weight, self.weight_scale, self.bias,
            ).permute(0, 3, 1, 2).contiguous()
        if self.parity:
            return parity_fp16_deconv2d(value, self.prepared_weight, self.bias, nchw_output=True)
        return nhwc_subpixel_to_nchw(value, self.prepared_weight, self.bias)


class BalleGDN(FrozenInference):
    """Full-matrix GDN or IGDN; inverse is taken from the source module."""

    def __init__(self, reference: nn.Module, precision: str = "fp32"):
        super().__init__()
        channels = reference.beta.numel() if hasattr(reference, "beta") else 0
        check_gdn(reference, channels, inverse=bool(getattr(reference, "inverse", False)))
        _check_source(reference)
        self.dtype = compute_dtype(precision)
        self.fp8 = precision == "fp8"
        self.in_channels = channels
        self.inverse = bool(reference.inverse)
        self.register_buffer("beta", reference.beta_reparam(reference.beta).detach().float().clone().contiguous())
        self.register_buffer("gamma", reference.gamma_reparam(reference.gamma).detach().float().clone().contiguous())
        self.eval()

    @classmethod
    def from_module(cls, reference, precision="fp32"):
        return cls(reference, precision)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x, self.in_channels)
        value = x.to(torch.float16 if self.fp8 else self.dtype).permute(0, 2, 3, 1).contiguous()
        if self.fp8:
            value = nhwc_gdn_with_output_policy(
                value, self.beta, self.gamma, inverse=self.inverse,
                output_scale=torch.ones((), device=x.device, dtype=torch.float32),
            ).float()
        else:
            value = nhwc_gdn(value, self.beta, self.gamma, inverse=self.inverse)
        return value.permute(0, 3, 1, 2).contiguous().to(x.dtype)
