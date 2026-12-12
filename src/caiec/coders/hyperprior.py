"""ScaleHyperprior / MeanScaleHyperprior entropy path using warp_div GA-ANS.

Both entropy models reduce to the same fixed-CDF-table interface the
warp_div backend already codes: the hyperprior ``z`` is coded through
``entropy_bottleneck`` (channel indexes) and the main latent ``y`` through
``gaussian_conditional`` (per-symbol scale indexes).  The GA-ANS backend is
therefore reused unchanged for both latents.
"""

from __future__ import annotations

import torch

from .errors import CoderInputError
from .factorized import channel_indexes_flat
from .warp_div import WarpDivBackend, WarpDivPayload, _coding_fingerprint


class HyperpriorWarpDivCodec:
    """Replace both entropy coders of a hyperprior model with warp_div GA-ANS."""

    def __init__(self, model, p_ch: int, *, uses_means: bool, abs_input: bool) -> None:
        self.model = model
        self.p_ch = p_ch
        self.uses_means = uses_means
        self.abs_input = abs_input
        self.backend = WarpDivBackend()
        self._entropy_bottleneck = model.entropy_bottleneck
        self._gaussian_conditional = model.gaussian_conditional
        z_channels = self._entropy_bottleneck.channels
        y_rows = self._gaussian_conditional._quantized_cdf.shape[0]
        if not 1 <= p_ch <= min(z_channels, y_rows):
            raise CoderInputError(f"P must be between 1 and {min(z_channels, y_rows)} for this model")
        self.max_p_ch = int(min(z_channels, y_rows))
        self._z_tables = self._tables(self._entropy_bottleneck)
        self._y_tables = self._tables(self._gaussian_conditional)
        self._z_fingerprint = _coding_fingerprint(*self._z_tables)
        self._y_fingerprint = _coding_fingerprint(*self._y_tables)

    @staticmethod
    def _tables(entropy):
        cdfs = entropy._quantized_cdf
        lengths = entropy._cdf_length
        offsets = entropy._offset
        if (cdfs.ndim != 2 or cdfs.numel() == 0
                or lengths.numel() != cdfs.size(0) or offsets.numel() != cdfs.size(0)):
            raise CoderInputError("entropy tables are not initialized; call model.update() before accelerate()")
        return cdfs.contiguous(), lengths.contiguous(), offsets.contiguous()

    def _entropy_medians(self, reference: torch.Tensor):
        entropy = self._entropy_bottleneck
        medians = entropy._extend_ndims(entropy._get_medians().detach(), reference.ndim - 2)
        return medians.expand(reference.size(0), *([-1] * (reference.ndim - 1)))

    def _entropy_quantize(self, z: torch.Tensor):
        entropy = self._entropy_bottleneck
        indexes = channel_indexes_flat(z.size(0), z.size(1), z.shape[2] * z.shape[3], z.device)
        medians = self._entropy_medians(z)
        symbols = entropy.quantize(z, "symbols", medians)
        return symbols, indexes, medians

    def _gaussian_symbols(self, y: torch.Tensor, z_hat: torch.Tensor):
        params = self.model.h_s(z_hat)
        if self.uses_means:
            scales_hat, means = params.chunk(2, 1)
        else:
            scales_hat, means = params, None
        indexes = self._gaussian_conditional.build_indexes(scales_hat)
        symbols = self._gaussian_conditional.quantize(y, "symbols", means)
        return symbols, indexes, scales_hat, means

    def analyze(self, x: torch.Tensor, timing: dict[str, float] | None = None):
        """Run the transforms + quantization and return everything GA-ANS needs.

        ``timing`` is accepted for interface parity but the P sweep measures
        inference through ``model.forward()`` instead, so it is not populated.
        """
        if not isinstance(x, torch.Tensor) or x.device.type != "cuda" or x.ndim != 4:
            raise CoderInputError("warp_div Hyperprior.analyze expects a CUDA NCHW tensor")
        with torch.no_grad():
            y = self.model.g_a(x)
            z = self.model.h_a(torch.abs(y) if self.abs_input else y)
            z_symbols, z_indexes, z_medians = self._entropy_quantize(z)
            z_hat = self._entropy_bottleneck.dequantize(z_symbols, z_medians, z_medians.dtype)
            params = self.model.h_s(z_hat)
            if self.uses_means:
                scales_hat, means = params.chunk(2, 1)
            else:
                scales_hat, means = params, None
            y_indexes = self._gaussian_conditional.build_indexes(scales_hat)
            y_symbols = self._gaussian_conditional.quantize(y, "symbols", means)
        return {
            "z_symbols": z_symbols.reshape(z.size(0), -1).to(torch.int32).contiguous(),
            "z_indexes": z_indexes.reshape(z.size(0), -1).to(torch.int32).contiguous(),
            "y_symbols": y_symbols.reshape(y.size(0), -1).to(torch.int32).contiguous(),
            "y_indexes": y_indexes.reshape(y.size(0), -1).to(torch.int32).contiguous(),
        }

    def encode_latent(self, latent, p_ch: int, timing: dict[str, float] | None = None):
        """Pure GA-ANS encode of both latents; total codec time is summed."""
        start = torch.cuda.Event(enable_timing=True) if timing is not None else None
        end = torch.cuda.Event(enable_timing=True) if timing is not None else None
        if timing is not None:
            start.record()
        z_payload = self.backend.encode(
            latent["z_symbols"], latent["z_indexes"], *self._z_tables, p_ch=p_ch,
            coding_fingerprint=self._z_fingerprint,
        )
        y_payload = self.backend.encode(
            latent["y_symbols"], latent["y_indexes"], *self._y_tables, p_ch=p_ch,
            coding_fingerprint=self._y_fingerprint,
        )
        if timing is not None:
            end.record(); end.synchronize()
            timing["compress_codec_ms"] = float(start.elapsed_time(end))
        return (y_payload, z_payload)

    def decode_latent(self, payload, latent, p_ch: int, timing: dict[str, float] | None = None):
        """Pure GA-ANS decode of both latents using the pre-computed indexes."""
        del p_ch
        y_payload, z_payload = payload
        start = torch.cuda.Event(enable_timing=True) if timing is not None else None
        end = torch.cuda.Event(enable_timing=True) if timing is not None else None
        if timing is not None:
            start.record()
        z_symbols = self.backend.decode(z_payload, latent["z_indexes"], *self._z_tables, coding_fingerprint=self._z_fingerprint)
        y_symbols = self.backend.decode(y_payload, latent["y_indexes"], *self._y_tables, coding_fingerprint=self._y_fingerprint)
        if timing is not None:
            end.record(); end.synchronize()
            timing["decompress_codec_ms"] = float(start.elapsed_time(end))
        return y_symbols

    def compress(self, x: torch.Tensor, timing: dict[str, float] | None = None):
        if not isinstance(x, torch.Tensor) or x.device.type != "cuda" or x.ndim != 4:
            raise CoderInputError("warp_div Hyperprior.compress expects a CUDA NCHW tensor")
        with torch.no_grad():
            start = torch.cuda.Event(enable_timing=True) if timing is not None else None
            end = torch.cuda.Event(enable_timing=True) if timing is not None else None
            if timing is not None:
                start.record()
            y = self.model.g_a(x)
            z = self.model.h_a(torch.abs(y) if self.abs_input else y)
            z_symbols, z_indexes, z_medians = self._entropy_quantize(z)
            z_hat = self._entropy_bottleneck.dequantize(z_symbols, z_medians, z_medians.dtype)
            y_symbols, y_indexes, _, _ = self._gaussian_symbols(y, z_hat)
            if timing is not None:
                end.record(); end.synchronize()
                timing["compress_inference_ms"] = float(start.elapsed_time(end))
                start.record()
            z_payload = self.backend.encode(
                z_symbols.reshape(z.size(0), -1).to(torch.int32).contiguous(),
                z_indexes.reshape(z.size(0), -1).to(torch.int32).contiguous(),
                *self._z_tables, p_ch=self.p_ch,
                coding_fingerprint=self._z_fingerprint,
            )
            y_payload = self.backend.encode(
                y_symbols.reshape(y.size(0), -1).to(torch.int32).contiguous(),
                y_indexes.reshape(y.size(0), -1).to(torch.int32).contiguous(),
                *self._y_tables, p_ch=self.p_ch,
                coding_fingerprint=self._y_fingerprint,
            )
            if timing is not None:
                end.record(); end.synchronize()
                timing["compress_codec_ms"] = float(start.elapsed_time(end))
            return {"strings": [y_payload, z_payload], "shape": tuple(z.shape[-2:])}

    def decompress(self, strings, shape, timing: dict[str, float] | None = None):
        if (not isinstance(strings, (list, tuple)) or len(strings) != 2
                or not all(isinstance(s, WarpDivPayload) for s in strings)):
            raise CoderInputError("warp_div hyperprior decompress expects strings=[y_payload, z_payload]")
        if (not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2
                or any(type(d) is not int or d <= 0 for d in shape)):
            raise CoderInputError("warp_div decompress expects a positive (height, width) shape")
        y_payload, z_payload = strings
        with torch.no_grad():
            start = torch.cuda.Event(enable_timing=True) if timing is not None else None
            end = torch.cuda.Event(enable_timing=True) if timing is not None else None
            if timing is not None:
                start.record()
            z_channels = self._entropy_bottleneck.channels
            z_shape = (z_payload.batch, z_channels, *shape)
            z_indexes = channel_indexes_flat(z_payload.batch, z_channels, shape[0] * shape[1], z_payload.packed.device)
            z_symbols = self.backend.decode(
                z_payload, z_indexes,
                *self._z_tables,
                coding_fingerprint=self._z_fingerprint,
            ).reshape(z_shape)
            if timing is not None:
                end.record(); end.synchronize()
                timing["decompress_codec_ms"] = float(start.elapsed_time(end))
                start.record()
            z_medians = self._entropy_medians(z_symbols)
            z_hat = self._entropy_bottleneck.dequantize(z_symbols, z_medians, z_medians.dtype)
            params = self.model.h_s(z_hat)
            if self.uses_means:
                scales_hat, means = params.chunk(2, 1)
            else:
                scales_hat, means = params, None
            y_indexes = self._gaussian_conditional.build_indexes(scales_hat)
            y_shape = (y_payload.batch, scales_hat.shape[1], *scales_hat.shape[-2:])
            y_symbols = self.backend.decode(
                y_payload, y_indexes.reshape(y_payload.batch, -1).contiguous(),
                *self._y_tables,
                coding_fingerprint=self._y_fingerprint,
            ).reshape(y_shape)
            y_hat = self._gaussian_conditional.dequantize(y_symbols, means, scales_hat.dtype)
            result = {"x_hat": self.model.g_s(y_hat).clamp_(0, 1)}
            if timing is not None:
                end.record(); end.synchronize()
                timing["decompress_inference_ms"] = float(start.elapsed_time(end))
            return result
