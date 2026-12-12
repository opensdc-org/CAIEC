"""Generic Triton FP16 Conv2d candidate."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .fp16_matmul import fp16_matmul, fp16_matmul_capability


def fp16_triton_conv2d_capability(module: nn.Module, context: Mapping[str, Any]) -> tuple[bool, str | None]:
    if not isinstance(module, nn.Conv2d):
        return False, "Triton FP16 candidate requires nn.Conv2d"
    supported, reason = fp16_matmul_capability(module.weight.device)
    if not supported:
        return supported, reason
    if module.training or context.get("training", module.training):
        return False, "Triton FP16 candidate is inference-only"
    if module.groups != 1 or module.padding_mode != "zeros":
        return False, "Triton FP16 candidate supports groups=1 and zero padding only"
    if tuple(module.dilation) != (1, 1) or tuple(module.stride) not in {(1, 1), (2, 2)}:
        return False, "Triton FP16 candidate supports dilation=1 and stride 1/2"
    return True, None


class FP16TritonConv2d(nn.Conv2d):
    backend = "triton"
    precision = "fp16"

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.device.type != "cuda":
            raise RuntimeError("FP16TritonConv2d requires CUDA")
        n, _, height, width = input.shape
        patches = F.unfold(input, self.kernel_size, self.dilation, self.padding, self.stride)
        patches = patches.transpose(1, 2).reshape(-1, patches.shape[1]).contiguous()
        weight = self.weight.reshape(self.out_channels, -1).transpose(0, 1).contiguous()
        output = fp16_matmul(patches, weight)
        if self.bias is not None:
            output = output + self.bias.float()
        output_height = (height + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        output_width = (width + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        output = output.reshape(n, output_height * output_width, self.out_channels)
        return output.transpose(1, 2).reshape(n, self.out_channels, output_height, output_width).to(input.dtype)


def fp16_triton_conv2d_factory(module: nn.Module, context: Mapping[str, Any]) -> nn.Module:
    supported, reason = fp16_triton_conv2d_capability(module, context)
    if not supported:
        raise RuntimeError(reason or "Triton FP16 Conv2d unavailable")
    return FP16TritonConv2d(
        module.in_channels, module.out_channels, module.kernel_size, module.stride,
        module.padding, module.dilation, module.groups, module.bias is not None,
        module.padding_mode, device=module.weight.device, dtype=module.weight.dtype,
    )
