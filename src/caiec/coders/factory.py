"""Construct the warp_div codec matching a supported CompressAI model type."""

from __future__ import annotations

from .factorized import FactorizedWarpDivCodec
from .hyperprior import HyperpriorWarpDivCodec


def supported_model_types() -> tuple[type, ...]:
    from compressai.models import FactorizedPrior, MeanScaleHyperprior, ScaleHyperprior
    return (FactorizedPrior, ScaleHyperprior, MeanScaleHyperprior)


def build_warp_div_codec(model, p_ch: int):
    """Return the warp_div codec for a supported CompressAI model.

    Exact ``type`` checks keep ``MeanScaleHyperprior`` distinct from its
    ``ScaleHyperprior`` base class (means vs no means).
    """
    from compressai.models import FactorizedPrior, MeanScaleHyperprior, ScaleHyperprior
    if type(model) is FactorizedPrior:
        return FactorizedWarpDivCodec(model, p_ch)
    if type(model) is MeanScaleHyperprior:
        return HyperpriorWarpDivCodec(model, p_ch, uses_means=True, abs_input=False)
    if type(model) is ScaleHyperprior:
        return HyperpriorWarpDivCodec(model, p_ch, uses_means=False, abs_input=True)
    raise TypeError(f"unsupported CompressAI model type: {type(model).__name__}")
