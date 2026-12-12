"""Small FP16-input/FP32-accumulate Triton matrix multiply helper."""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - capability reports the reason
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _fp16_matmul_kernel(
        a_ptr, b_ptr, c_ptr,
        m, n,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        grid_n = tl.cdiv(n, BLOCK_N)
        pid_m = pid // grid_n
        pid_n = pid % grid_n
        offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets_k = tl.arange(0, BLOCK_K)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_block in range(0, tl.cdiv(K, BLOCK_K)):
            k_offsets = k_block * BLOCK_K + offsets_k
            a = tl.load(
                a_ptr + offsets_m[:, None] * stride_am + k_offsets[None, :] * stride_ak,
                mask=(offsets_m[:, None] < m) & (k_offsets[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                b_ptr + k_offsets[:, None] * stride_bk + offsets_n[None, :] * stride_bn,
                mask=(k_offsets[:, None] < K) & (offsets_n[None, :] < n),
                other=0.0,
            )
            accumulator += tl.dot(a, b, out_dtype=tl.float32)
        tl.store(
            c_ptr + offsets_m[:, None] * stride_cm + offsets_n[None, :] * stride_cn,
            accumulator,
            mask=(offsets_m[:, None] < m) & (offsets_n[None, :] < n),
        )
else:
    _fp16_matmul_kernel = None


def fp16_matmul_capability(device: torch.device | str) -> tuple[bool, str | None]:
    if triton is None:
        return False, "Triton is not installed"
    device = torch.device(device)
    if device.type != "cuda":
        return False, "Triton FP16 candidate requires CUDA"
    if torch.cuda.get_device_capability(device) < (7, 0):
        return False, "Triton FP16 candidate requires a CUDA device with FP16 support"
    return True, None


def fp16_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply two rank-2 tensors with FP16 inputs and FP32 accumulation."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("FP16 Triton matmul expects [M,K] and [K,N] tensors")
    if left.device != right.device or left.device.type != "cuda":
        raise ValueError("FP16 Triton matmul expects matching CUDA tensors")
    supported, reason = fp16_matmul_capability(left.device)
    if not supported:
        raise RuntimeError(reason or "Triton FP16 matmul is unavailable")
    left = left.to(torch.float16).contiguous()
    right = right.to(torch.float16).contiguous()
    m, k = left.shape
    _, n = right.shape
    output = torch.empty((m, n), device=left.device, dtype=torch.float32)
    grid = (triton.cdiv(m, 32) * triton.cdiv(n, 32),)
    _fp16_matmul_kernel[grid](
        left, right, output,
        m, n,
        left.stride(0), left.stride(1), right.stride(0), right.stride(1),
        output.stride(0), output.stride(1),
        K=k, BLOCK_M=32, BLOCK_N=32, BLOCK_K=32,
        num_warps=4,
    )
    return output
