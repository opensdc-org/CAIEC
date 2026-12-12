"""Generic direct (implicit-GEMM) Triton FP8 Conv2d candidate.

The primary path quantizes activations in-register (per-tensor symmetric) inside
a direct (implicit-GEMM) Triton convolution. The input is transposed to NHWC so
the GEMM reduction dimension (channels) is contiguous, the GEMM is a Triton
``tl.dot`` over the kernel taps, and there is no im2col materialization. This
makes the candidate generic over kernel size, stride and padding
(``groups == 1`` and ``dilation == 1``), and it is far cheaper than the previous
im2col + ``torch._scaled_mm`` path for large-channel layers.

The im2col + ``torch._scaled_mm`` path is retained as a fallback for shapes the
fused kernel does not cover (``groups != 1`` or ``dilation != 1``).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - capability reports the reason
    triton = None
    tl = None

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)
# Values are clamped before the final PyTorch FP8 cast. The cast is kept
# outside Triton because this toolchain can produce NaNs for direct FP8 stores.
FP8_CLAMP = FP8_MAX


if triton is not None:
    @triton.jit
    def _quantize_fp8_kernel(
        x_ptr, out_ptr, scale_ptr, n_elements,
        FP8_LIMIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr)
        q = tl.maximum(tl.minimum(x / scale, FP8_LIMIT), -FP8_LIMIT)
        q = tl.where(x == 0.0, 0.0, q)
        tl.store(out_ptr + offsets, q, mask=mask)

    @triton.jit
    def _quantize_nchw_to_nhwc_kernel(
        x_ptr, out_ptr, scale,
        C: tl.constexpr, H, W, N, n_elements,
        FP8_LIMIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # out is NHWC contiguous: iterate its flat index and gather from NCHW.
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = off < n_elements
        c = off % C
        hw = off // C
        w = hw % W
        h = (hw // W) % H
        n = hw // (H * W)
        x_off = n * (C * H * W) + c * (H * W) + h * W + w
        v = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        q = tl.maximum(tl.minimum(v / scale, FP8_LIMIT), -FP8_LIMIT)
        tl.store(out_ptr + off, q.to(tl.float8e4nv), mask=mask)

    _FP8_CONV_CONFIGS = [
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=8, num_stages=4),
    ]

    @triton.autotune(
        configs=_FP8_CONV_CONFIGS,
        key=["M_TOTAL", "C_IN", "C_OUT", "KH", "KW", "STRIDE_H", "STRIDE_W"],
    )
    @triton.jit
    def _fp8_conv2d_direct_kernel(
        x_ptr, w_ptr, bias_ptr, out_ptr,
        x_scale, w_scale,
        M_TOTAL: tl.constexpr, H, W, OH, OW,
        C_IN: tl.constexpr, C_OUT: tl.constexpr,
        KH: tl.constexpr, KW: tl.constexpr,
        STRIDE_H: tl.constexpr, STRIDE_W: tl.constexpr,
        PAD_H: tl.constexpr, PAD_W: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        spatial = OH * OW
        n = off_m // spatial
        position = off_m % spatial
        oh = position // OW
        ow = position % OW

        m_valid = off_m < M_TOTAL
        n_valid = off_n < C_OUT

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kh in range(KH):
            for kw in range(KW):
                ih = oh * STRIDE_H + kh - PAD_H
                iw = ow * STRIDE_W + kw - PAD_W
                in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                for k0 in range(0, C_IN, BLOCK_K):
                    k = k0 + tl.arange(0, BLOCK_K)
                    # NHWC contiguous offset: n*H*W*C + h*W*C + w*C + c, so the
                    # channel (K) dimension is contiguous for coalesced loads.
                    x_off = (n[:, None] * (H * W * C_IN)
                             + ih[:, None] * (W * C_IN)
                             + iw[:, None] * C_IN
                             + k[None, :])
                    x_mask = m_valid[:, None] & in_bounds[:, None] & (k[None, :] < C_IN)
                    xv = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
                    w_off = ((kh * KW + kw) * C_IN + k)[:, None] * C_OUT + off_n[None, :]
                    w_mask = (k[:, None] < C_IN) & n_valid[None, :]
                    wv = tl.load(w_ptr + w_off, mask=w_mask, other=0.0)
                    acc = tl.dot(xv, wv, acc)
        scale = x_scale * w_scale
        bias = tl.load(bias_ptr + off_n, mask=n_valid, other=0.0)
        out = acc * scale + bias[None, :]
        # NCHW contiguous output: n*C*OH*OW + c*OH*OW + oh*OW + ow.
        out_off = (n[:, None] * (C_OUT * spatial)
                   + off_n[None, :] * spatial
                   + oh[:, None] * OW
                   + ow[:, None])
        out_mask = m_valid[:, None] & n_valid[None, :]
        tl.store(out_ptr + out_off, out, mask=out_mask)
else:
    _quantize_fp8_kernel = None
    _fp8_conv2d_direct_kernel = None


def fp8_triton_conv2d_capability(module: nn.Module, context: Mapping[str, Any]) -> tuple[bool, str | None]:
    if not isinstance(module, nn.Conv2d):
        return False, "Triton FP8 candidate requires nn.Conv2d"
    if triton is None:
        return False, "Triton is not installed"
    if module.weight.device.type != "cuda":
        return False, "Triton FP8 candidate requires CUDA"
    if torch.cuda.get_device_capability(module.weight.device) < (9, 0):
        return False, "Triton FP8 candidate is validated only on sm90+"
    if module.training or context.get("training", module.training):
        return False, "Triton FP8 candidate is inference-only"
    if module.groups != 1 or module.padding_mode != "zeros":
        return False, "Triton FP8 candidate supports groups=1 and zero padding only"
    if tuple(module.dilation) != (1, 1):
        return False, "Triton FP8 candidate supports dilation=1 only"
    if not hasattr(torch, "_scaled_mm"):
        return False, "PyTorch FP8 scaled-mm primitive is unavailable"
    return True, None


def _triton_quantize(tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Triton produces scaled/clamped FP32 values; Torch performs the final
    # E4M3FN cast because Triton 3.4's direct FP8 store can encode saturation
    # edge values as NaNs on this toolchain.
    n_elements = tensor.numel()
    flat = tensor.reshape(-1).contiguous()
    output = torch.empty(n_elements, device=tensor.device, dtype=torch.float32)
    block = 1 << min(12, max(5, (n_elements - 1).bit_length()))
    _quantize_fp8_kernel[(triton.cdiv(n_elements, block),)](
        flat, output, scale, n_elements,
        FP8_LIMIT=FP8_CLAMP, BLOCK=block,
    )
    # Re-clamp after the Triton FP32 kernel. Some toolchains produce a tiny
    # overshoot at the E4M3FN endpoint, which can become NaN on FP8 cast.
    output = output.clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return output.reshape(tensor.shape)


class FP8TritonConv2d(nn.Conv2d):
    backend = "triton"
    precision = "fp8"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._w_fp8: torch.Tensor | None = None
        self._w_scale: float | None = None
        self._w_version: int = -1

    def _packed_weight(self) -> tuple[torch.Tensor, float]:
        version = self.weight._version
        cached = self._w_fp8
        if cached is not None and self._w_version == version and cached.device == self.weight.device:
            return cached, self._w_scale
        w = self.weight.detach()  # [C_out, C_in, KH, KW]
        w_scale = float(torch.clamp(w.float().abs().amax() / FP8_MAX, min=torch.finfo(torch.float32).tiny).item())
        kh, kw = self.kernel_size
        packed = w.permute(2, 3, 1, 0).contiguous().float()  # [KH, KW, C_in, C_out]
        packed = (packed / w_scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
        packed = packed.reshape(kh * kw * self.in_channels, self.out_channels).contiguous()
        self._w_fp8 = packed
        self._w_scale = w_scale
        self._w_version = version
        return packed, w_scale

    def _forward_direct(self, input: torch.Tensor) -> torch.Tensor:
        x = input.contiguous()
        n, c_in, h, w = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        oh = (h + 2 * ph - kh) // sh + 1
        ow = (w + 2 * pw - kw) // sw + 1
        w_fp8, w_scale = self._packed_weight()
        bias = self.bias if self.bias is not None else torch.zeros(self.out_channels, device=x.device, dtype=torch.float32)
        # Compute the activation scale in the input's own dtype to avoid an
        # fp16->fp32 materialization; quantization happens in-register inside
        # the conv kernel.
        amax = float(x.detach().abs().amax().item())
        x_scale = max(amax / FP8_MAX, 1e-12)
        # Fuse the NCHW->NHWC transpose with per-tensor quantization into one
        # pass that writes fp8 NHWC, so the conv's K-dimension loads are both
        # coalesced and already fp8 (no in-register quantize).
        x_fp8_nhwc = torch.empty((n, h, w, c_in), device=x.device, dtype=FP8_DTYPE)
        n_elements = n * h * w * c_in
        block = 1 << min(12, max(5, (n_elements - 1).bit_length()))
        _quantize_nchw_to_nhwc_kernel[(triton.cdiv(n_elements, block),)](
            x, x_fp8_nhwc, x_scale,
            c_in, h, w, n, n_elements,
            FP8_LIMIT=FP8_CLAMP, BLOCK=block, num_warps=4,
        )
        out = torch.empty((n, self.out_channels, oh, ow), device=x.device, dtype=torch.float32)
        m_total = n * oh * ow
        grid = lambda meta: (
            triton.cdiv(m_total, meta["BLOCK_M"]),
            triton.cdiv(self.out_channels, meta["BLOCK_N"]),
        )
        _fp8_conv2d_direct_kernel[grid](
            x_fp8_nhwc, w_fp8, bias, out,
            x_scale, w_scale,
            m_total, h, w, oh, ow,
            C_IN=c_in, C_OUT=self.out_channels,
            KH=kh, KW=kw,
            STRIDE_H=sh, STRIDE_W=sw,
            PAD_H=ph, PAD_W=pw,
        )
        return out.to(input.dtype)

    def _forward_im2col(self, input: torch.Tensor) -> torch.Tensor:
        n, _, height, width = input.shape
        kernel_h, kernel_w = self.kernel_size
        output_height = (height + 2 * self.padding[0] - kernel_h) // self.stride[0] + 1
        output_width = (width + 2 * self.padding[1] - kernel_w) // self.stride[1] + 1
        patches = F.unfold(input, self.kernel_size, self.dilation, self.padding, self.stride)
        patches = patches.transpose(1, 2).reshape(-1, patches.shape[1]).contiguous()
        weight = self.weight.reshape(self.out_channels, -1).transpose(0, 1).contiguous()
        k_original, out_original = patches.shape[1], weight.shape[1]
        k_padded = ((k_original + 15) // 16) * 16
        out_padded = ((out_original + 15) // 16) * 16
        patches = F.pad(patches, (0, k_padded - k_original))
        weight = F.pad(weight, (0, out_padded - out_original, 0, k_padded - k_original))
        input_scale = torch.clamp(patches.float().abs().amax() / FP8_MAX, min=torch.finfo(torch.float32).tiny)
        weight_scale = torch.clamp(weight.float().abs().amax() / FP8_MAX, min=torch.finfo(torch.float32).tiny)
        a = _triton_quantize(patches.float(), input_scale).contiguous()
        b = _triton_quantize(weight.float(), weight_scale).t().contiguous().t()
        output, _ = torch._scaled_mm(a, b, scale_a=input_scale, scale_b=weight_scale, out_dtype=torch.bfloat16)
        output = output[:, :out_original]
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        output = output.reshape(n, output_height * output_width, out_original)
        output = output.transpose(1, 2).reshape(n, out_original, output_height, output_width)
        return output.to(input.dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.device.type != "cuda":
            raise RuntimeError("FP8TritonConv2d requires CUDA")
        if self.groups == 1 and tuple(self.dilation) == (1, 1):
            return self._forward_direct(input)
        return self._forward_im2col(input)


def fp8_triton_conv2d_factory(module: nn.Module, context: Mapping[str, Any]) -> nn.Module:
    supported, reason = fp8_triton_conv2d_capability(module, context)
    if not supported:
        raise RuntimeError(reason or "Triton FP8 Conv2d unavailable")
    return FP8TritonConv2d(
        module.in_channels, module.out_channels, module.kernel_size, module.stride,
        module.padding, module.dilation, module.groups, module.bias is not None,
        module.padding_mode, device=module.weight.device, dtype=module.weight.dtype,
    )
