"""Ballé deconvolution: FP16/FP8 parity-direct kernels and subpixel output rearrangement."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .conv_gdn import nhwc_conv2d

_CONFIGS = [
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=4),
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
]


@triton.autotune(configs=_CONFIGS, key=["M_TOTAL", "C_IN", "C_OUT", "PH_H", "PH_W", "NCHW"])
@triton.jit
def _parity_fp16_deconv_kernel(
    x, weight, bias, output, height, width,
    M_TOTAL: tl.constexpr, C_IN: tl.constexpr, C_OUT: tl.constexpr,
    PH_H: tl.constexpr, PH_W: tl.constexpr, NCHW: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    outs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    batch = rows // (height * width)
    pos = rows % (height * width)
    low_h = pos // width
    low_w = pos % width
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kh in range(5):
     if kh % 2 == PH_H:
      input_h = low_h + (PH_H + 2 - kh) // 2
      for kw in range(5):
       if kw % 2 == PH_W:
        input_w = low_w + (PH_W + 2 - kw) // 2
        for start in range(0, C_IN, BLOCK_K):
            channels = start + tl.arange(0, BLOCK_K)
            x_offset = (((batch[:, None] * height + input_h[:, None]) * width + input_w[:, None]) * C_IN + channels[None, :])
            w_offset = (((kh * 5 + kw) * C_IN + channels[:, None]) * C_OUT + outs[None, :])
            valid = (
                (rows[:, None] < M_TOTAL)
                & (input_h[:, None] >= 0) & (input_h[:, None] < height)
                & (input_w[:, None] >= 0) & (input_w[:, None] < width)
                & (channels[None, :] < C_IN)
            )
            accumulator = tl.dot(
                tl.load(x + x_offset, mask=valid, other=0.0),
                tl.load(weight + w_offset, mask=(channels[:, None] < C_IN) & (outs[None, :] < C_OUT), other=0.0),
                accumulator,
            )
    accumulator += tl.load(bias + outs, mask=outs < C_OUT, other=0.0)[None, :]
    out_h = low_h * 2 + PH_H
    out_w = low_w * 2 + PH_W
    if NCHW:
        out_offset = ((batch[:, None] * C_OUT + outs[None, :]) * (height * 2) + out_h[:, None]) * (width * 2) + out_w[:, None]
    else:
        out_offset = (((batch[:, None] * (height * 2) + out_h[:, None]) * (width * 2) + out_w[:, None]) * C_OUT + outs[None, :])
    tl.store(output + out_offset, accumulator, mask=(rows[:, None] < M_TOTAL) & (outs[None, :] < C_OUT))


def parity_fp16_deconv2d(x, weight, bias, *, nchw_output=False):
    n, height, width, c_in = x.shape
    c_out = weight.shape[-1]
    shape = (n, c_out, height * 2, width * 2) if nchw_output else (n, height * 2, width * 2, c_out)
    output = torch.empty(shape, device=x.device, dtype=torch.float16)
    m_total = n * height * width
    for phase in range(4):
        grid = lambda meta: (triton.cdiv(m_total, meta["BLOCK_M"]), triton.cdiv(c_out, meta["BLOCK_N"]))
        _parity_fp16_deconv_kernel[grid](
            x, weight, bias, output, height, width,
            M_TOTAL=m_total, C_IN=c_in, C_OUT=c_out,
            PH_H=phase // 2, PH_W=phase % 2, NCHW=nchw_output,
        )
    return output


@triton.autotune(
    configs=_CONFIGS,
    key=["M_TOTAL", "C_IN", "C_OUT", "PH_H", "PH_W"],
)
@triton.jit
def _parity_static_fp8_deconv_kernel(
    x,
    weight,
    bias,
    x_scale,
    weight_scale,
    output,
    height,
    width,
    M_TOTAL: tl.constexpr,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
    PH_H: tl.constexpr,
    PH_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    outputs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    batch = rows // (height * width)
    position = rows % (height * width)
    low_h = position // width
    low_w = position % width
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kh in range(5):
        if kh % 2 == PH_H:
            input_h = low_h + (PH_H + 2 - kh) // 2
            for kw in range(5):
                if kw % 2 == PH_W:
                    input_w = low_w + (PH_W + 2 - kw) // 2
                    for start in range(0, C_IN, BLOCK_K):
                        channels = start + tl.arange(0, BLOCK_K)
                        x_offset = (
                            ((batch[:, None] * height + input_h[:, None]) * width
                             + input_w[:, None]) * C_IN
                            + channels[None, :]
                        )
                        weight_offset = (
                            ((kh * 5 + kw) * C_IN + channels[:, None]) * C_OUT
                            + outputs[None, :]
                        )
                        valid = (
                            (rows[:, None] < M_TOTAL)
                            & (input_h[:, None] >= 0)
                            & (input_h[:, None] < height)
                            & (input_w[:, None] >= 0)
                            & (input_w[:, None] < width)
                            & (channels[None, :] < C_IN)
                        )
                        accumulator = tl.dot(
                            tl.load(x + x_offset, mask=valid, other=0.0),
                            tl.load(
                                weight + weight_offset,
                                mask=(channels[:, None] < C_IN)
                                & (outputs[None, :] < C_OUT),
                                other=0.0,
                            ),
                            accumulator,
                        )
    phase = PH_H * 2 + PH_W
    activation_scale = tl.load(x_scale)
    weights_scale = tl.load(
        weight_scale + phase * C_OUT + outputs,
        mask=outputs < C_OUT,
        other=0.0,
    )
    accumulator *= activation_scale * weights_scale[None, :]
    accumulator += tl.load(bias + outputs, mask=outputs < C_OUT, other=0.0)[None, :]
    out_h = low_h * 2 + PH_H
    out_w = low_w * 2 + PH_W
    output_offset = (
        ((batch[:, None] * (height * 2) + out_h[:, None]) * (width * 2)
         + out_w[:, None]) * C_OUT
        + outputs[None, :]
    )
    tl.store(
        output + output_offset,
        accumulator,
        mask=(rows[:, None] < M_TOTAL) & (outputs[None, :] < C_OUT),
    )


def parity_static_fp8_deconv2d(x, x_scale, weight, weight_scale, bias):
    n, height, width, c_in = x.shape
    c_out = weight.shape[-1]
    output = torch.empty(
        (n, height * 2, width * 2, c_out), device=x.device, dtype=torch.float16
    )
    m_total = n * height * width
    for phase in range(4):
        grid = lambda meta: (
            triton.cdiv(m_total, meta["BLOCK_M"]),
            triton.cdiv(c_out, meta["BLOCK_N"]),
        )
        _parity_static_fp8_deconv_kernel[grid](
            x,
            weight,
            bias,
            x_scale,
            weight_scale,
            output,
            height,
            width,
            M_TOTAL=m_total,
            C_IN=c_in,
            C_OUT=c_out,
            PH_H=phase // 2,
            PH_W=phase % 2,
        )
    return output


@triton.jit
def _nhwc_phase_shuffle_kernel(
    source_ptr, output_ptr, total, channels: tl.constexpr,
    input_height, input_width, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < total
    out_w = offsets % (input_width * 2)
    temp = offsets // (input_width * 2)
    out_h = temp % (input_height * 2)
    temp //= input_height * 2
    channel = temp % channels
    batch = temp // channels
    phase = (out_h % 2) * 2 + (out_w % 2)
    in_h = out_h // 2
    in_w = out_w // 2
    source_channel = phase * channels + channel
    source_offset = (
        ((batch * input_height + in_h) * input_width + in_w)
        * (4 * channels) + source_channel
    )
    value = tl.load(source_ptr + source_offset, mask=valid)
    tl.store(output_ptr + offsets, value, mask=valid)


def nhwc_subpixel_to_nchw(x_nhwc, converted_weight, converted_bias):
    """Run an NHWC subpixel core and write the public output directly as NCHW."""
    source = nhwc_conv2d(
        x_nhwc, converted_weight, converted_bias, stride=1, padding=1,
    )
    n, height, width, phase_channels = source.shape
    channels = phase_channels // 4
    output = torch.empty(
        (n, channels, height * 2, width * 2),
        device=x_nhwc.device, dtype=x_nhwc.dtype,
    )
    total = output.numel()
    _nhwc_phase_shuffle_kernel[(triton.cdiv(total, 256),)](
        source, output, total, channels=channels,
        input_height=height, input_width=width, BLOCK=256, num_warps=4,
    )
    return output


@triton.jit
def _nhwc_to_nhwc_phase_shuffle_kernel(
    source_ptr, output_ptr, total, channels: tl.constexpr,
    input_height, input_width, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < total
    channel = offsets % channels
    temp = offsets // channels
    out_w = temp % (input_width * 2)
    temp //= input_width * 2
    out_h = temp % (input_height * 2)
    batch = temp // (input_height * 2)
    phase = (out_h % 2) * 2 + (out_w % 2)
    source_channel = phase * channels + channel
    source_offset = (
        ((batch * input_height + out_h // 2) * input_width + out_w // 2)
        * (4 * channels) + source_channel
    )
    tl.store(output_ptr + offsets, tl.load(source_ptr + source_offset, mask=valid), mask=valid)


def nhwc_subpixel_core(x, converted_weight, converted_bias):
    """Apply subpixel deconvolution while preserving NHWC between stages."""
    source = nhwc_conv2d(
        x, converted_weight, converted_bias, stride=1, padding=1,
    )
    n, height, width, phase_channels = source.shape
    channels = phase_channels // 4
    output = torch.empty(
        (n, height * 2, width * 2, channels), device=x.device, dtype=x.dtype,
    )
    total = output.numel()
    _nhwc_to_nhwc_phase_shuffle_kernel[(triton.cdiv(total, 256),)](
        source, output, total, channels=channels,
        input_height=height, input_width=width, BLOCK=256, num_warps=4,
    )
    return output
