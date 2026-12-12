"""Ballé FP32/FP16 convolution and GDN/IGDN kernels using NHWC tensors internally."""

from __future__ import annotations

import importlib.util
import os

import torch

if not os.environ.get("TRITON_PTXAS_BLACKWELL_PATH"):
    spec = importlib.util.find_spec("triton")
    if spec is not None and spec.origin is not None:
        ptxas = os.path.join(
            os.path.dirname(spec.origin), "backends", "nvidia", "bin", "ptxas"
        )
        if os.path.isfile(ptxas):
            os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = ptxas

import triton
import triton.language as tl


_CONV_CONFIGS = [
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 16}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 16}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 16}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=4),
]


@triton.autotune(
    configs=_CONV_CONFIGS,
    key=["M_TOTAL", "C_IN", "C_OUT", "KERNEL", "STRIDE", "DTYPE_KEY"],
)
@triton.jit
def _nhwc_conv_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    input_height,
    input_width,
    output_height,
    output_width,
    M_TOTAL: tl.constexpr,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
    KERNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDING: tl.constexpr,
    DTYPE_KEY: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    out_channels = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    spatial = output_height * output_width
    batch = rows // spatial
    position = rows % spatial
    out_h = position // output_width
    out_w = position % output_width
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for kh in range(KERNEL):
        input_h = out_h * STRIDE + kh - PADDING
        for kw in range(KERNEL):
            input_w = out_w * STRIDE + kw - PADDING
            for channel_start in range(0, C_IN, BLOCK_K):
                channels = channel_start + tl.arange(0, BLOCK_K)
                x_offsets = (
                    ((batch[:, None] * input_height + input_h[:, None]) * input_width
                     + input_w[:, None])
                    * C_IN
                    + channels[None, :]
                )
                # Weight is physically [KH, KW, C_IN, C_OUT].
                weight_offsets = (
                    ((kh * KERNEL + kw) * C_IN + channels[:, None]) * C_OUT
                    + out_channels[None, :]
                )
                input_mask = (
                    (rows[:, None] < M_TOTAL)
                    & (input_h[:, None] >= 0)
                    & (input_h[:, None] < input_height)
                    & (input_w[:, None] >= 0)
                    & (input_w[:, None] < input_width)
                    & (channels[None, :] < C_IN)
                )
                weight_mask = (
                    (channels[:, None] < C_IN)
                    & (out_channels[None, :] < C_OUT)
                )
                a = tl.load(x_ptr + x_offsets, mask=input_mask, other=0.0)
                b = tl.load(weight_ptr + weight_offsets, mask=weight_mask, other=0.0)
                if DTYPE_KEY == 0:
                    accumulator = tl.dot(a, b, accumulator, input_precision="ieee")
                else:
                    accumulator = tl.dot(a, b, accumulator)

    accumulator += tl.load(
        bias_ptr + out_channels, mask=out_channels < C_OUT, other=0.0
    )[None, :]
    output_offsets = rows[:, None] * C_OUT + out_channels[None, :]
    tl.store(
        output_ptr + output_offsets,
        accumulator,
        mask=(rows[:, None] < M_TOTAL) & (out_channels[None, :] < C_OUT),
    )


def nhwc_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    stride: int,
    padding: int,
) -> torch.Tensor:
    n, height, width, c_in = x.shape
    kernel, _, weight_c_in, c_out = weight.shape
    if weight_c_in != c_in:
        raise ValueError("input and weight channels differ")
    output_height = (height + 2 * padding - kernel) // stride + 1
    output_width = (width + 2 * padding - kernel) // stride + 1
    output = torch.empty(
        (n, output_height, output_width, c_out), device=x.device, dtype=x.dtype
    )
    m_total = n * output_height * output_width
    grid = lambda meta: (
        triton.cdiv(m_total, meta["BLOCK_M"]),
        triton.cdiv(c_out, meta["BLOCK_N"]),
    )
    _nhwc_conv_kernel[grid](
        x,
        weight,
        bias,
        output,
        height,
        width,
        output_height,
        output_width,
        M_TOTAL=m_total,
        C_IN=c_in,
        C_OUT=c_out,
        KERNEL=kernel,
        STRIDE=stride,
        PADDING=padding,
        DTYPE_KEY=0 if x.dtype == torch.float32 else 1,
    )
    return output


_GDN_CONFIGS = [
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=8, num_stages=3),
]


@triton.autotune(
    configs=_GDN_CONFIGS,
    key=["M_TOTAL", "CHANNELS", "DTYPE_KEY"],
)
@triton.jit
def _nhwc_gdn_kernel(
    x_ptr,
    gamma_ptr,
    beta_ptr,
    output_ptr,
    M_TOTAL: tl.constexpr,
    CHANNELS: tl.constexpr,
    DTYPE_KEY: tl.constexpr,
    INVERSE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    outputs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for channel_start in range(0, CHANNELS, BLOCK_K):
        channels = channel_start + tl.arange(0, BLOCK_K)
        values = tl.load(
            x_ptr + rows[:, None] * CHANNELS + channels[None, :],
            mask=(rows[:, None] < M_TOTAL) & (channels[None, :] < CHANNELS),
            other=0.0,
        )
        gamma = tl.load(
            gamma_ptr + channels[:, None] * CHANNELS + outputs[None, :],
            mask=(channels[:, None] < CHANNELS) & (outputs[None, :] < CHANNELS),
            other=0.0,
        )
        squared = values * values
        if DTYPE_KEY == 0:
            accumulator = tl.dot(squared, gamma, accumulator, input_precision="ieee")
        else:
            accumulator = tl.dot(squared, gamma, accumulator)
    norm = accumulator + tl.load(
        beta_ptr + outputs, mask=outputs < CHANNELS, other=0.0
    )[None, :]
    original = tl.load(
        x_ptr + rows[:, None] * CHANNELS + outputs[None, :],
        mask=(rows[:, None] < M_TOTAL) & (outputs[None, :] < CHANNELS),
        other=0.0,
    )
    safe_norm = tl.maximum(norm, 1.0e-12)
    factor = tl.sqrt(safe_norm) if INVERSE else 1.0 / tl.sqrt(safe_norm)
    result = original.to(tl.float32) * factor
    tl.store(
        output_ptr + rows[:, None] * CHANNELS + outputs[None, :],
        result,
        mask=(rows[:, None] < M_TOTAL) & (outputs[None, :] < CHANNELS),
    )


def nhwc_gdn(
    x: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    channels = x.shape[-1]
    output = torch.empty_like(x)
    # Original gamma is [output, input], kernel consumes [input, output].
    gamma_io = gamma.reshape(channels, channels).transpose(0, 1).to(x.dtype).contiguous()
    beta_work = beta.to(device=x.device, dtype=torch.float32).contiguous()
    m_total = x.numel() // channels
    grid = lambda meta: (
        triton.cdiv(m_total, meta["BLOCK_M"]),
        triton.cdiv(channels, meta["BLOCK_N"]),
    )
    _nhwc_gdn_kernel[grid](
        x,
        gamma_io,
        beta_work,
        output,
        M_TOTAL=m_total,
        CHANNELS=channels,
        DTYPE_KEY=0 if x.dtype == torch.float32 else 1,
        INVERSE=inverse,
    )
    return output
