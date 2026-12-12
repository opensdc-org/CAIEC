"""Ballé FP8 convolution, static quantization, and fused GDN/IGDN output quantization."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

FP8_MAX = 448.0


_FP8_CONV_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=8, num_stages=4),
    # Exhaustive GB202 search winners for batch-34 Balle Conv1 and Conv2.
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3),
]


def _prune_fp8_conv_configs(configs, named_args, **kwargs):
    arguments = {**named_args, **kwargs}
    keys = ("M_TOTAL", "C_IN", "C_OUT", "KERNEL", "STRIDE")
    if not all(key in arguments for key in keys):
        # Triton <= 2.3 passes only the non-constexpr arguments to
        # early_config_prune, so the constexpr shape keys are unavailable here.
        return configs[:5]
    shape = (
        arguments["M_TOTAL"], arguments["C_IN"], arguments["C_OUT"],
        arguments["KERNEL"], arguments["STRIDE"],
    )
    if shape == (34 * 128 * 128, 128, 128, 5, 2):
        target = (128, 128, 64, 4, 3)
    elif shape == (34 * 64 * 64, 128, 128, 5, 2):
        target = (64, 128, 32, 4, 3)
    else:
        return configs[:5]
    return [
        config for config in configs
        if (
            config.kwargs["BLOCK_M"], config.kwargs["BLOCK_N"],
            config.kwargs["BLOCK_K"], config.num_warps, config.num_stages,
        ) == target
    ]


@triton.autotune(
    configs=_FP8_CONV_CONFIGS,
    key=["M_TOTAL", "C_IN", "C_OUT", "KERNEL", "STRIDE"],
    prune_configs_by={"early_config_prune": _prune_fp8_conv_configs},
)
@triton.jit
def _fp8_nhwc_conv_kernel(
    x_ptr, weight_ptr, bias_ptr, x_scale_ptr, weight_scale_ptr, output_ptr,
    input_height, input_width, output_height, output_width,
    M_TOTAL: tl.constexpr, C_IN: tl.constexpr, C_OUT: tl.constexpr,
    KERNEL: tl.constexpr, STRIDE: tl.constexpr, PADDING: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    outputs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    spatial = output_height * output_width
    batch = rows // spatial
    position = rows % spatial
    out_h = position // output_width
    out_w = position % output_width
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kh in range(KERNEL):
        in_h = out_h * STRIDE + kh - PADDING
        for kw in range(KERNEL):
            in_w = out_w * STRIDE + kw - PADDING
            for start in range(0, C_IN, BLOCK_K):
                channels = start + tl.arange(0, BLOCK_K)
                x_offsets = (
                    ((batch[:, None] * input_height + in_h[:, None]) * input_width
                     + in_w[:, None]) * C_IN + channels[None, :]
                )
                w_offsets = (
                    ((kh * KERNEL + kw) * C_IN + channels[:, None]) * C_OUT
                    + outputs[None, :]
                )
                x_mask = (
                    (rows[:, None] < M_TOTAL) & (channels[None, :] < C_IN)
                    & (in_h[:, None] >= 0) & (in_h[:, None] < input_height)
                    & (in_w[:, None] >= 0) & (in_w[:, None] < input_width)
                )
                w_mask = (channels[:, None] < C_IN) & (outputs[None, :] < C_OUT)
                a = tl.load(x_ptr + x_offsets, mask=x_mask, other=0.0)
                b = tl.load(weight_ptr + w_offsets, mask=w_mask, other=0.0)
                acc = tl.dot(a, b, acc)
    scale = tl.load(x_scale_ptr) * tl.load(
        weight_scale_ptr + outputs, mask=outputs < C_OUT, other=0.0,
    )
    acc = acc * scale[None, :] + tl.load(
        bias_ptr + outputs, mask=outputs < C_OUT, other=0.0,
    )[None, :]
    tl.store(
        output_ptr + rows[:, None] * C_OUT + outputs[None, :], acc,
        mask=(rows[:, None] < M_TOTAL) & (outputs[None, :] < C_OUT),
    )


@triton.jit
def _static_quant_kernel(x_ptr, output_ptr, scale_ptr, total, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    inv_scale = 1.0 / tl.load(scale_ptr)
    value = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * inv_scale
    value = tl.maximum(tl.minimum(value, 448.0), -448.0)
    tl.store(output_ptr + offsets, value.to(tl.float8e4nv), mask=mask)


def static_quantize_fp8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    output = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    total = x.numel()
    _static_quant_kernel[(triton.cdiv(total, 256),)](
        x, output, scale, total, BLOCK=256, num_warps=4,
    )
    return output


def fp8_nhwc_conv2d(x_fp8, weight_fp8, bias, x_scale, weight_scale, *, stride, padding):
    n, input_height, input_width, c_in = x_fp8.shape
    kernel, _, weight_c_in, c_out = weight_fp8.shape
    if weight_c_in != c_in:
        raise ValueError("FP8 NHWC convolution channel mismatch")
    output_height = (input_height + 2 * padding - kernel) // stride + 1
    output_width = (input_width + 2 * padding - kernel) // stride + 1
    output = torch.empty(
        (n, output_height, output_width, c_out),
        device=x_fp8.device, dtype=torch.float16,
    )
    m_total = n * output_height * output_width
    grid = lambda meta: (
        triton.cdiv(m_total, meta["BLOCK_M"]), triton.cdiv(c_out, meta["BLOCK_N"]),
    )
    _fp8_nhwc_conv_kernel[grid](
        x_fp8, weight_fp8, bias.half().contiguous(), x_scale, weight_scale, output,
        input_height, input_width, output_height, output_width,
        M_TOTAL=m_total, C_IN=c_in, C_OUT=c_out, KERNEL=kernel,
        STRIDE=stride, PADDING=padding,
    )
    return output


_GDN_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=3),
]


@triton.autotune(configs=_GDN_CONFIGS, key=["M_TOTAL", "CHANNELS", "INVERSE"])
@triton.jit
def _nhwc_gdn_quant_kernel(
    x_ptr, gamma_ptr, beta_ptr, output_ptr, output_scale_ptr, output_smooth_ptr,
    M_TOTAL: tl.constexpr, CHANNELS: tl.constexpr, INVERSE: tl.constexpr,
    OUTPUT_FP8: tl.constexpr, APPLY_SMOOTH: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    outputs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(0, CHANNELS, BLOCK_K):
        channels = start + tl.arange(0, BLOCK_K)
        values = tl.load(
            x_ptr + rows[:, None] * CHANNELS + channels[None, :],
            mask=(rows[:, None] < M_TOTAL) & (channels[None, :] < CHANNELS), other=0.0,
        )
        gamma = tl.load(
            gamma_ptr + channels[:, None] * CHANNELS + outputs[None, :],
            mask=(channels[:, None] < CHANNELS) & (outputs[None, :] < CHANNELS), other=0.0,
        )
        acc = tl.dot(values * values, gamma, acc)
    norm = acc + tl.load(beta_ptr + outputs, mask=outputs < CHANNELS, other=0.0)[None, :]
    original = tl.load(
        x_ptr + rows[:, None] * CHANNELS + outputs[None, :],
        mask=(rows[:, None] < M_TOTAL) & (outputs[None, :] < CHANNELS), other=0.0,
    ).to(tl.float32)
    norm = tl.maximum(norm, 1e-12)
    result = original * (tl.sqrt(norm) if INVERSE else 1.0 / tl.sqrt(norm))
    if OUTPUT_FP8:
        output_inv_scale = 1.0 / tl.load(output_scale_ptr)
        if APPLY_SMOOTH:
            output_inv_scale /= tl.load(
                output_smooth_ptr + outputs, mask=outputs < CHANNELS, other=1.0,
            )[None, :]
        result = tl.maximum(tl.minimum(result * output_inv_scale, 448.0), -448.0)
        result = result.to(tl.float8e4nv)
    tl.store(
        output_ptr + rows[:, None] * CHANNELS + outputs[None, :], result,
        mask=(rows[:, None] < M_TOTAL) & (outputs[None, :] < CHANNELS),
    )


def nhwc_gdn_with_output_policy(
    x, beta, gamma, *, inverse, output_scale=None, output_smooth=None,
):
    channels = x.shape[-1]
    output_fp8 = output_scale is not None
    output = torch.empty(
        x.shape, device=x.device,
        dtype=torch.float8_e4m3fn if output_fp8 else x.dtype,
    )
    gamma_io = gamma.reshape(channels, channels).transpose(0, 1).half().contiguous()
    beta_work = beta.float().contiguous()
    m_total = x.numel() // channels
    grid = lambda meta: (
        triton.cdiv(m_total, meta["BLOCK_M"]), triton.cdiv(channels, meta["BLOCK_N"]),
    )
    scale_work = (
        torch.ones((), device=x.device, dtype=torch.float32)
        if output_scale is None else output_scale
    )
    smooth_work = (
        torch.ones((channels,), device=x.device, dtype=torch.float32)
        if output_smooth is None else output_smooth
    )
    _nhwc_gdn_quant_kernel[grid](
        x, gamma_io, beta_work, output, scale_work, smooth_work,
        M_TOTAL=m_total, CHANNELS=channels, INVERSE=inverse,
        OUTPUT_FP8=output_fp8, APPLY_SMOOTH=output_smooth is not None,
    )
    return output
