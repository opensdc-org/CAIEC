"""Complete neural transforms: keep NHWC internally and convert layout only at the boundaries.

AnalysisTransform / SynthesisTransform: FP32 or FP16.
MixedAnalysis / MixedSynthesis: a fixed FP16 + FP8 policy.
"""
from __future__ import annotations

import torch
from torch import nn

from .kernels.conv_gdn import nhwc_conv2d, nhwc_gdn
from .kernels.deconv import (
    nhwc_subpixel_core, nhwc_subpixel_to_nchw,
    parity_fp16_deconv2d, parity_static_fp8_deconv2d,
)
from .kernels.fp8 import (
    fp8_nhwc_conv2d, nhwc_gdn_with_output_policy, static_quantize_fp8,
)
from .kernels.weights import (
    make_nhwc_subpixel_weight, pack_fp16_deconv_weight,
    pack_parity_weight, pack_weight_per_output,
)


def _register_norm(target, reference, position, module_index):
    """Store the effective beta/gamma values after CompressAI reparameterization."""
    gdn = reference[module_index]
    target.register_buffer(f"beta_{position}", gdn.beta_reparam(gdn.beta).detach().float().contiguous())
    target.register_buffer(f"gamma_{position}", gdn.gamma_reparam(gdn.gamma).detach().float().contiguous())


class AnalysisTransform(nn.Module):
    """g_a: four convolutions with three GDN layers between them."""

    def __init__(self, reference, dtype):
        super().__init__()
        self.dtype = dtype
        for position, index in enumerate((0, 2, 4, 6)):
            conv = reference[index]
            self.register_buffer(f"weight_{position}", conv.weight.detach().to(dtype).permute(2, 3, 1, 0).contiguous())
            self.register_buffer(f"bias_{position}", conv.bias.detach().to(dtype).contiguous())
            if position < 3:
                _register_norm(self, reference, position, index + 1)

    def forward(self, x):
        value = x.to(self.dtype).permute(0, 2, 3, 1).contiguous()
        for index in range(4):
            value = nhwc_conv2d(
                value, getattr(self, f"weight_{index}"), getattr(self, f"bias_{index}"),
                stride=2, padding=2,
            )
            if index < 3:
                value = nhwc_gdn(
                    value, getattr(self, f"beta_{index}"), getattr(self, f"gamma_{index}"),
                    inverse=False,
                )
        return value.permute(0, 3, 1, 2).contiguous()


class SynthesisTransform(nn.Module):
    """g_s: use parity for internal FP16 deconvolutions, and subpixel for FP32 and the final layer."""

    def __init__(self, reference, dtype):
        super().__init__()
        self.dtype = dtype
        self.direct_parity = dtype == torch.float16
        for position, index in enumerate((0, 2, 4, 6)):
            deconv = reference[index]
            if self.direct_parity and position < 3:
                weight = pack_fp16_deconv_weight(deconv.weight)
                bias = deconv.bias.detach().half().contiguous()
            else:
                weight, bias = make_nhwc_subpixel_weight(
                    deconv.weight.detach().to(dtype), deconv.bias.detach().to(dtype),
                )
            self.register_buffer(f"weight_{position}", weight)
            self.register_buffer(f"bias_{position}", bias)
            if position < 3:
                _register_norm(self, reference, position, index + 1)

    def forward(self, x):
        value = x.to(self.dtype).permute(0, 2, 3, 1).contiguous()
        for index in range(3):
            if self.direct_parity:
                value = parity_fp16_deconv2d(value, getattr(self, f"weight_{index}"), getattr(self, f"bias_{index}"))
            else:
                value = nhwc_subpixel_core(value, getattr(self, f"weight_{index}"), getattr(self, f"bias_{index}"))
            value = nhwc_gdn(
                value, getattr(self, f"beta_{index}"), getattr(self, f"gamma_{index}"),
                inverse=True,
            )
        return nhwc_subpixel_to_nchw(value, self.weight_3, self.bias_3)


class MixedAnalysis(nn.Module):
    """Use FP16 for g_a.0 and FP8 for g_a.2/.4/.6, quantizing GDN outputs directly."""

    def __init__(self, reference, scales):
        super().__init__()
        self.fp16 = AnalysisTransform(reference, torch.float16)
        for position, index in enumerate((2, 4, 6), start=1):
            conv = reference[index]
            weight_hwio = conv.weight.detach().half().permute(2, 3, 1, 0).contiguous()
            weight, weight_scale = pack_weight_per_output(weight_hwio)
            self.register_buffer(f"weight_{position}", weight)
            self.register_buffer(f"weight_scale_{position}", weight_scale)
            self.register_buffer(f"bias_{position}", conv.bias.detach().half().contiguous())
            self.register_buffer(f"input_scale_{position}", scales[position].float())

    def forward(self, x):
        value = x.half().permute(0, 2, 3, 1).contiguous()
        for index in range(4):
            if index == 0:
                value = nhwc_conv2d(value, self.fp16.weight_0, self.fp16.bias_0, stride=2, padding=2)
            else:
                value = fp8_nhwc_conv2d(
                    value, getattr(self, f"weight_{index}"), getattr(self, f"bias_{index}"),
                    getattr(self, f"input_scale_{index}"), getattr(self, f"weight_scale_{index}"),
                    stride=2, padding=2,
                )
            if index < 3:
                value = nhwc_gdn_with_output_policy(
                    value, getattr(self.fp16, f"beta_{index}"), getattr(self.fp16, f"gamma_{index}"),
                    inverse=False, output_scale=getattr(self, f"input_scale_{index + 1}"),
                )
        return value.permute(0, 3, 1, 2).contiguous()


class MixedSynthesis(nn.Module):
    """Use FP8 for g_s.0/.2/.4 and FP16 for g_s.6."""

    def __init__(self, reference, scales):
        super().__init__()
        self.fp16 = SynthesisTransform(reference, torch.float16)
        for position, index in enumerate((0, 2, 4)):
            deconv = reference[index]
            weight, weight_scale = pack_parity_weight(deconv.weight)
            self.register_buffer(f"weight_{position}", weight)
            self.register_buffer(f"weight_scale_{position}", weight_scale)
            self.register_buffer(f"bias_{position}", deconv.bias.detach().half().contiguous())
            self.register_buffer(f"input_scale_{position}", scales[position].float())

    def forward(self, x):
        value = x.half().permute(0, 2, 3, 1).contiguous()
        value = static_quantize_fp8(value, self.input_scale_0)
        for index in range(3):
            value = parity_static_fp8_deconv2d(
                value, getattr(self, f"input_scale_{index}"), getattr(self, f"weight_{index}"),
                getattr(self, f"weight_scale_{index}"), getattr(self, f"bias_{index}"),
            )
            if index < 2:
                value = nhwc_gdn_with_output_policy(
                    value, getattr(self.fp16, f"beta_{index}"), getattr(self.fp16, f"gamma_{index}"),
                    inverse=True, output_scale=getattr(self, f"input_scale_{index + 1}"),
                )
            else:
                value = nhwc_gdn(value, self.fp16.beta_2, self.fp16.gamma_2, inverse=True)
        return nhwc_subpixel_to_nchw(value, self.fp16.weight_3, self.fp16.bias_3)
