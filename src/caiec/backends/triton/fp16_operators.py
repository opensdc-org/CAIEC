"""Generic Triton FP16 candidates for Balle operators."""

from __future__ import annotations

import copy
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .fp16_conv2d import fp16_triton_conv2d_capability
from .fp16_matmul import fp16_matmul, fp16_matmul_capability


def fp16_triton_conv_transpose2d_capability(module: nn.Module, context: Mapping[str, Any]) -> tuple[bool, str | None]:
    if not isinstance(module, nn.ConvTranspose2d):
        return False, "Triton FP16 candidate requires nn.ConvTranspose2d"
    supported, reason = fp16_matmul_capability(module.weight.device)
    if not supported:
        return supported, reason
    if module.training or context.get("training", module.training):
        return False, "Triton FP16 candidate is inference-only"
    if module.groups != 1 or module.padding_mode != "zeros" or tuple(module.dilation) != (1, 1):
        return False, "Triton FP16 ConvTranspose2d supports groups=1, zero padding and dilation=1 only"
    if tuple(module.stride) not in {(1, 1), (2, 2)}:
        return False, "Triton FP16 ConvTranspose2d supports stride 1 or 2"
    if any(op >= stride for op, stride in zip(module.output_padding, module.stride)):
        return False, "Triton FP16 ConvTranspose2d output_padding must be smaller than stride"
    return True, None


class FP16TritonConvTranspose2d(nn.ConvTranspose2d):
    backend = "triton"
    precision = "fp16"

    def forward(self, input: torch.Tensor, output_size=None) -> torch.Tensor:
        if input.device.type != "cuda":
            raise RuntimeError("FP16TritonConvTranspose2d requires CUDA")
        n, _, height, width = input.shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        out_h = (height - 1) * stride_h - 2 * self.padding[0] + kernel_h + self.output_padding[0]
        out_w = (width - 1) * stride_w - 2 * self.padding[1] + kernel_w + self.output_padding[1]
        if output_size is not None and tuple(output_size[-2:]) != (out_h, out_w):
            raise RuntimeError("Triton FP16 ConvTranspose2d custom output_size is unsupported")
        positions = height * width
        rows = input.reshape(n, self.in_channels, positions).transpose(1, 2).reshape(-1, self.in_channels)
        weight = self.weight.permute(0, 2, 3, 1).reshape(self.in_channels, -1)
        products = fp16_matmul(rows, weight).reshape(n, positions, kernel_h, kernel_w, self.out_channels)
        result = torch.zeros((n, self.out_channels, out_h, out_w), device=input.device, dtype=torch.float32)
        for ky in range(kernel_h):
            for kx in range(kernel_w):
                oy = torch.arange(height, device=input.device) * stride_h - self.padding[0] + ky
                ox = torch.arange(width, device=input.device) * stride_w - self.padding[1] + kx
                valid_y, valid_x = (oy >= 0) & (oy < out_h), (ox >= 0) & (ox < out_w)
                values = products[:, :, ky, kx, :].reshape(n, height, width, self.out_channels)
                values = values[:, valid_y][:, :, valid_x].permute(0, 3, 1, 2)
                result[:, :, oy[valid_y, None], ox[None, valid_x]] += values
        if self.bias is not None:
            result += self.bias.float().reshape(1, -1, 1, 1)
        return result.to(input.dtype)


def fp16_triton_conv_transpose2d_factory(module: nn.Module, context: Mapping[str, Any]) -> nn.Module:
    supported, reason = fp16_triton_conv_transpose2d_capability(module, context)
    if not supported:
        raise RuntimeError(reason or "Triton FP16 ConvTranspose2d unavailable")
    return FP16TritonConvTranspose2d(
        module.in_channels, module.out_channels, module.kernel_size, module.stride,
        module.padding, module.output_padding, module.groups, module.bias is not None,
        module.dilation, module.padding_mode, device=module.weight.device, dtype=module.weight.dtype,
    )


def fp16_triton_gdn_capability(module: nn.Module, context: Mapping[str, Any]) -> tuple[bool, str | None]:
    if not hasattr(module, "beta") or not hasattr(module, "gamma"):
        return False, "Triton FP16 GDN requires beta/gamma parameters"
    supported, reason = fp16_matmul_capability(module.beta.device)
    if not supported:
        return supported, reason
    if module.training or context.get("training", module.training):
        return False, "Triton FP16 GDN is inference-only"
    return True, None


class FP16TritonGDN(nn.Module):
    backend = "triton"
    precision = "fp16"

    def __init__(self, original: nn.Module) -> None:
        super().__init__()
        self.channels = int(original.beta.numel())
        self.inverse = bool(original.inverse)
        self.gdn1 = type(original).__name__ == "GDN1"
        self.beta_reparam = copy.deepcopy(original.beta_reparam)
        self.gamma_reparam = copy.deepcopy(original.gamma_reparam)
        self.register_parameter("beta", nn.Parameter(original.beta.detach().clone(), requires_grad=original.beta.requires_grad))
        self.register_parameter("gamma", nn.Parameter(original.gamma.detach().clone(), requires_grad=original.gamma.requires_grad))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x.float()
        norm_input = values.abs() if self.gdn1 else values.square()
        rows = norm_input.permute(0, 2, 3, 1).reshape(-1, self.channels)
        activation = values.permute(0, 2, 3, 1).reshape(-1, self.channels)
        # CompressAI's conv2d uses gamma[out_channel, in_channel].
        # Rows are laid out as [pixels, in_channel], so the matrix operand
        # must be transposed before the Triton matmul.
        gamma = self.gamma_reparam(self.gamma).reshape(self.channels, self.channels).float().transpose(0, 1)
        beta = self.beta_reparam(self.beta).reshape(self.channels).float()
        norm = fp16_matmul(rows, gamma).float() + beta
        if self.gdn1:
            if not self.inverse:
                norm = norm.reciprocal()
        elif self.inverse:
            norm = torch.sqrt(norm)
        else:
            norm = torch.rsqrt(norm)
        return (activation * norm).reshape(x.shape[0], x.shape[2], x.shape[3], self.channels).permute(0, 3, 1, 2).to(x.dtype)


def fp16_triton_gdn_factory(module: nn.Module, context: Mapping[str, Any]) -> nn.Module:
    supported, reason = fp16_triton_gdn_capability(module, context)
    if not supported:
        raise RuntimeError(reason or "Triton FP16 GDN unavailable")
    return FP16TritonGDN(module)


fp16_triton_igdn_factory = fp16_triton_gdn_factory
