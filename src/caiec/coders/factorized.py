"""FactorizedPrior entropy path using the local warp_div backend."""

from __future__ import annotations

import torch

from .errors import CoderInputError
from .warp_div import WarpDivBackend, WarpDivPayload, _coding_fingerprint


def channel_indexes_flat(batch: int, channels: int, spatial: int, device) -> torch.Tensor:
    """Build ``[batch, channels*spatial]`` int32 channel indexes on ``device``.

    For an EntropyBottleneck latent the CDF index is just the channel, so the
    flat index is ``i // spatial``.  Building it directly on the device avoids
    the CPU allocation + host->device copy CompressAI's ``_build_indexes``
    performs (tens of MB for a full Kodak batch).
    """
    flat = torch.arange(channels * spatial, dtype=torch.int32, device=device) // spatial
    return flat.unsqueeze(0).expand(batch, channels * spatial).contiguous()


class FactorizedWarpDivCodec:
    """Keep Balle's transforms/quantizer while replacing its entropy coder."""

    def __init__(self, model, p_ch: int) -> None:
        self.model = model
        self.p_ch = p_ch
        self.backend = WarpDivBackend()
        entropy = model.entropy_bottleneck
        if not 1 <= p_ch <= entropy.channels:
            raise CoderInputError(f"P must be between 1 and {entropy.channels} for this model")
        self._entropy = entropy
        self.max_p_ch = int(entropy.channels)
        self._cdfs, self._lengths, self._offsets = self._tables(entropy)
        self._coding_fingerprint = _coding_fingerprint(self._cdfs, self._lengths, self._offsets)

    @staticmethod
    def _tables(entropy):
        cdfs = entropy._quantized_cdf
        lengths = entropy._cdf_length
        offsets = entropy._offset
        if (cdfs.ndim != 2 or cdfs.numel() == 0 or lengths.numel() != cdfs.size(0)
                or offsets.numel() != cdfs.size(0)):
            raise CoderInputError("entropy tables are not initialized; call model.update() before accelerate()")
        return cdfs.contiguous(), lengths.contiguous(), offsets.contiguous()

    def compress(self, x: torch.Tensor, timing: dict[str, float] | None = None):
        if not isinstance(x, torch.Tensor) or x.device.type != "cuda" or x.ndim != 4:
            raise CoderInputError("warp_div FactorizedPrior.compress expects a CUDA NCHW tensor")
        with torch.no_grad():
            start = torch.cuda.Event(enable_timing=True) if timing is not None else None
            end = torch.cuda.Event(enable_timing=True) if timing is not None else None
            if timing is not None:
                start.record()
            y = self.model.g_a(x)
            entropy = self.model.entropy_bottleneck
            if y.size(1) != entropy.channels:
                raise CoderInputError("latent channel count does not match entropy bottleneck")
            cdfs, lengths, offsets = self._tables(entropy)
            indexes_flat = channel_indexes_flat(y.size(0), y.size(1), y.shape[2] * y.shape[3], y.device)
            medians = entropy._extend_ndims(entropy._get_medians().detach(), y.ndim - 2)
            medians = medians.expand(y.size(0), *([-1] * (y.ndim - 1)))
            symbols = entropy.quantize(y, "symbols", medians)
            if timing is not None:
                end.record()
                end.synchronize()
                timing["compress_inference_ms"] = float(start.elapsed_time(end))
                start.record()
            payload = self.backend.encode(
                symbols.reshape(y.size(0), -1).to(torch.int32).contiguous(),
                indexes_flat,
                cdfs, lengths, offsets, p_ch=self.p_ch,
                coding_fingerprint=self._coding_fingerprint,
            )
            if timing is not None:
                end.record()
                end.synchronize()
                timing["compress_codec_ms"] = float(start.elapsed_time(end))
            return {"strings": [payload], "shape": tuple(y.shape[-2:])}

    def decompress(self, strings, shape, timing: dict[str, float] | None = None):
        if (not isinstance(strings, (list, tuple)) or len(strings) != 1
                or not isinstance(strings[0], WarpDivPayload)):
            raise CoderInputError("warp_div decompress expects strings=[WarpDivPayload]")
        if (not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2
                or any(type(dimension) is not int or dimension <= 0 for dimension in shape)):
            raise CoderInputError("warp_div decompress expects a positive (height, width) shape")
        payload = strings[0]
        if payload.p_ch != self.p_ch:
            raise CoderInputError("payload P_ch does not match the configured coder")
        entropy = self.model.entropy_bottleneck
        channels = entropy.channels
        if payload.symbols_per_batch != channels * shape[0] * shape[1]:
            raise CoderInputError("payload symbol count does not match the latent shape")
        cdfs, lengths, offsets = self._tables(entropy)
        if payload.packed.device != cdfs.device:
            raise CoderInputError("payload and entropy model must be on the same CUDA device")
        with torch.no_grad():
            output_shape = (payload.batch, channels, *shape)
            spatial = shape[0] * shape[1]
            indexes_flat = channel_indexes_flat(payload.batch, channels, spatial, cdfs.device)
            start = torch.cuda.Event(enable_timing=True) if timing is not None else None
            end = torch.cuda.Event(enable_timing=True) if timing is not None else None
            if timing is not None:
                start.record()
            symbols = self.backend.decode(
                payload, indexes_flat,
                cdfs, lengths, offsets,
                coding_fingerprint=self._coding_fingerprint,
            ).reshape(output_shape)
            if timing is not None:
                end.record()
                end.synchronize()
                timing["decompress_codec_ms"] = float(start.elapsed_time(end))
                start.record()
            medians = entropy._extend_ndims(entropy._get_medians().detach(), len(shape))
            medians = medians.expand(payload.batch, *([-1] * (len(shape) + 1)))
            y_hat = entropy.dequantize(symbols, medians, medians.dtype)
            result = {"x_hat": self.model.g_s(y_hat).clamp_(0, 1)}
            if timing is not None:
                end.record()
                end.synchronize()
                timing["decompress_inference_ms"] = float(start.elapsed_time(end))
            return result

    def analyze(self, x: torch.Tensor, timing: dict[str, float] | None = None) -> dict:
        """Run the analysis transform + quantization once and return the latent.

        The returned ``symbols`` and ``indexes`` are flat int32 tensors ready for
        ``encode_latent``. ``timing`` is populated with ``compress_inference_ms``.
        """
        if not isinstance(x, torch.Tensor) or x.device.type != "cuda" or x.ndim != 4:
            raise CoderInputError("analyze expects a CUDA NCHW tensor")
        with torch.no_grad():
            start = torch.cuda.Event(enable_timing=True) if timing is not None else None
            end = torch.cuda.Event(enable_timing=True) if timing is not None else None
            if timing is not None:
                start.record()
            y = self.model.g_a(x)
            entropy = self._entropy
            if y.size(1) != entropy.channels:
                raise CoderInputError("latent channel count does not match entropy bottleneck")
            medians = entropy._extend_ndims(entropy._get_medians().detach(), y.ndim - 2)
            medians = medians.expand(y.size(0), *([-1] * (y.ndim - 1)))
            symbols = entropy.quantize(y, "symbols", medians)
            if timing is not None:
                end.record()
                end.synchronize()
                timing["compress_inference_ms"] = float(start.elapsed_time(end))
            symbols_flat = symbols.reshape(y.size(0), -1).to(torch.int32).contiguous()
            indexes_flat = channel_indexes_flat(y.size(0), y.size(1), y.shape[2] * y.shape[3], y.device)
            return {"symbols": symbols_flat, "indexes": indexes_flat, "shape": tuple(y.shape[-2:])}

    def encode_latent(self, latent, p_ch: int, timing: dict[str, float] | None = None):
        """Encode a prepared latent (from ``analyze``) with warp_div at ``p_ch``."""
        start = torch.cuda.Event(enable_timing=True) if timing is not None else None
        end = torch.cuda.Event(enable_timing=True) if timing is not None else None
        if timing is not None:
            start.record()
        payload = self.backend.encode(
            latent["symbols"], latent["indexes"],
            self._cdfs, self._lengths, self._offsets, p_ch=p_ch,
            coding_fingerprint=self._coding_fingerprint,
        )
        if timing is not None:
            end.record()
            end.synchronize()
            timing["compress_codec_ms"] = float(start.elapsed_time(end))
        return payload

    def decode_latent(self, payload, latent, p_ch: int, timing: dict[str, float] | None = None):
        """Decode a payload back to flat symbols with the warp_div backend."""
        del p_ch  # payload carries its own chunk granularity
        start = torch.cuda.Event(enable_timing=True) if timing is not None else None
        end = torch.cuda.Event(enable_timing=True) if timing is not None else None
        if timing is not None:
            start.record()
        symbols = self.backend.decode(payload, latent["indexes"], self._cdfs, self._lengths, self._offsets, coding_fingerprint=self._coding_fingerprint)
        if timing is not None:
            end.record()
            end.synchronize()
            timing["decompress_codec_ms"] = float(start.elapsed_time(end))
        return symbols

    def synthesize(self, symbols_flat, shape, timing: dict[str, float] | None = None) -> dict:
        """Dequantize + synthesis transform; returns ``{"x_hat": ...}``."""
        with torch.no_grad():
            start = torch.cuda.Event(enable_timing=True) if timing is not None else None
            end = torch.cuda.Event(enable_timing=True) if timing is not None else None
            if timing is not None:
                start.record()
            entropy = self._entropy
            output_shape = (symbols_flat.size(0), entropy.channels, *shape)
            symbols = symbols_flat.reshape(output_shape)
            medians = entropy._extend_ndims(entropy._get_medians().detach(), len(shape))
            medians = medians.expand(symbols_flat.size(0), *([-1] * (len(shape) + 1)))
            y_hat = entropy.dequantize(symbols, medians, medians.dtype)
            result = {"x_hat": self.model.g_s(y_hat).clamp_(0, 1)}
            if timing is not None:
                end.record()
                end.synchronize()
                timing["decompress_inference_ms"] = float(start.elapsed_time(end))
            return result
