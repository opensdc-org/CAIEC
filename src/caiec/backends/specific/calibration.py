"""Offline activation scale calibration for FP8 Mix using the original CompressAI latent quantization."""
from __future__ import annotations

import torch

from .checks import check_transform
from .kernels.fp8 import FP8_MAX


@torch.inference_mode()
def calibrate_mixed(reference, images):
    """images contains separate calibration images: CUDA NCHW FP32, typically RGB in [0, 1]."""
    check_transform(reference.g_a, "g_a")
    check_transform(reference.g_s, "g_s")
    device = next(reference.parameters()).device
    if reference.entropy_bottleneck.training:
        raise ValueError("Call reference.eval() before calibration.")
    if images.ndim != 4 or images.shape[1] != 3 or min(images.shape) < 1 or images.device != device:
        raise ValueError("Calibration images must be non-empty CUDA NCHW RGB on the model device.")
    if not torch.isfinite(images).all():
        raise ValueError("Calibration images contain NaN or Inf.")

    def scale(value):
        return float((value.detach().float().abs().amax() / FP8_MAX).clamp_min(1e-12))

    value = images.detach().float()
    ga = [scale(value)]
    for index, layer in enumerate(reference.g_a):
        value = layer(value)
        if index in (1, 3, 5):
            ga.append(scale(value))

    # The original codec uses round(y - median) + median, not plain round(y).
    value = reference.entropy_bottleneck(value.float())[0]
    gs = [scale(value)]
    for index, layer in enumerate(reference.g_s):
        value = layer(value)
        if index in (1, 3, 5):
            gs.append(scale(value))
    return {"g_a": ga, "g_s": gs, "input_shape": list(images.shape), "latent_quantizer": "compressai"}


def scale_tensors(calibration, region, device):
    if calibration is None or region not in calibration or len(calibration[region]) != 4:
        raise ValueError(f"Mix requires four saved calibration scales for {region}.")
    values = torch.as_tensor(calibration[region], device=device, dtype=torch.float32)
    if values.shape != (4,) or not torch.isfinite(values).all() or not (values > 0).all():
        raise ValueError("Calibration scales must be finite and positive.")
    return list(values.unbind())
