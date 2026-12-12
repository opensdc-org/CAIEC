"""Weight preparation for inference: convolution layouts, deconvolution parity splitting, and FP8 quantization."""
from __future__ import annotations

import torch

from .fp8 import FP8_MAX

def make_subpixel_weight(
    weight: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [Cin,Cout,5,5] deconv weights to [4*Cout,Cin,3,3]."""
    c_in, c_out, _, _ = weight.shape
    converted = torch.zeros(
        (4 * c_out, c_in, 3, 3), device=weight.device, dtype=weight.dtype
    )
    for phase_h in range(2):
        for phase_w in range(2):
            phase = phase_h * 2 + phase_w
            for target_h in range(3 - phase_h):
                for target_w in range(3 - phase_w):
                    source_h = phase_h + 2 * target_h
                    source_w = phase_w + 2 * target_w
                    converted[
                        phase * c_out : (phase + 1) * c_out,
                        :,
                        2 - target_h,
                        2 - target_w,
                    ] = weight[:, :, source_h, source_w].transpose(0, 1)
    return converted.contiguous(), bias.repeat(4).contiguous()


def make_nhwc_subpixel_weight(weight: torch.Tensor, bias: torch.Tensor):
    converted, converted_bias = make_subpixel_weight(weight, bias)
    return converted.permute(2, 3, 1, 0).contiguous(), converted_bias


def pack_parity_weight(weight: torch.Tensor):
    """Pack [Cin,Cout,5,5] as E4M3 [5,5,Cin,Cout] with phase/output scales."""
    work = weight.detach().float().permute(2, 3, 0, 1).contiguous()
    quant = torch.zeros_like(work, dtype=torch.float8_e4m3fn)
    scales = torch.empty((4, work.shape[-1]), device=work.device, dtype=torch.float32)
    for phase_h in range(2):
        for phase_w in range(2):
            phase = phase_h * 2 + phase_w
            taps = work[phase_h::2, phase_w::2]
            scale = (taps.abs().amax(dim=(0, 1, 2)) / 448.0).clamp_min(1e-12)
            scales[phase] = scale
            quant[phase_h::2, phase_w::2] = torch.clamp(
                taps / scale[None, None, None, :], -448.0, 448.0,
            ).to(torch.float8_e4m3fn)
    return quant.contiguous(), scales.contiguous()


def pack_fp16_deconv_weight(weight):
    return weight.detach().half().permute(2, 3, 0, 1).contiguous()


def pack_weight_per_output(weight_hwio: torch.Tensor):
    work = weight_hwio.float()
    maximum = work.abs().amax(dim=(0, 1, 2)).clamp_min(1e-12)
    scale = (maximum / FP8_MAX).float().contiguous()
    quantized = torch.clamp(
        work / scale.reshape(1, 1, 1, -1), -FP8_MAX, FP8_MAX,
    ).to(torch.float8_e4m3fn).contiguous()
    return quantized, scale
