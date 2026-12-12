"""Connect prepared Ballé kernels to the existing CAIEC catalog.

Original candidates still use strict state_dict loading. Only our prepared
candidates use their factory directly: their weights are already packed.
"""
from __future__ import annotations

from functools import partial

import torch
from torch import nn

from ...operators.candidates import CandidateKey, OperatorCandidate, OperatorInstance
from ...operators.catalog import CatalogEntry, OperatorCatalog
from ...operators.catalog import build_balle_catalog as build_original_catalog
from ...operators.errors import RegistryError
from .checks import FrozenInference, check_conv, check_gdn, check_transform
from .operators import BalleConv2d, BalleConvTranspose2d, BalleGDN, _check_source


IMPLEMENTATIONS = {
    "conv2d": "prepared-nhwc-conv2d-v1",
    "conv_transpose2d": "prepared-parity-deconv-v1",
    "gdn": "prepared-nhwc-gdn-v1",
    "igdn": "prepared-nhwc-gdn-v1",
}
FP8_IMPLEMENTATIONS = {
    "conv2d": "prepared-fp8-nhwc-conv2d-v1",
    "conv_transpose2d": "prepared-fp8-parity-deconv-v1",
    "gdn": "prepared-fp8-nhwc-gdn-v1",
    "igdn": "prepared-fp8-nhwc-gdn-v1",
}
BACKEND = "specific-triton"
FLOATING_OPS = set(IMPLEMENTATIONS)


class _CatalogOperator(FrozenInference):
    """Keep logical identity and the framework's input/output dtype contract."""

    backend = BACKEND

    def __init__(self, operator, original, logical_op, precision):
        super().__init__()
        self.operator = operator
        self.logical_op = logical_op
        self.precision = precision
        self.backend = BACKEND
        self.source_type = f"{type(original).__module__}.{type(original).__qualname__}"
        if isinstance(original, (nn.Conv2d, nn.ConvTranspose2d)):
            self.source_config = {}
            for name in ("in_channels", "out_channels", "kernel_size", "stride",
                         "padding", "dilation", "groups"):
                value = getattr(original, name)
                self.source_config[name] = list(value) if isinstance(value, tuple) else value
            self.source_config["bias"] = original.bias is not None
        else:
            self.source_config = {"channels": original.beta.numel(), "inverse": bool(original.inverse)}
        self.eval()

    def forward(self, x, output_size=None):
        if output_size is not None:
            if self.logical_op != "conv_transpose2d":
                raise ValueError("output_size is only valid for ConvTranspose2d.")
            value = self.operator(x, output_size=output_size)
        else:
            value = self.operator(x)
        return value.to(x.dtype)


class _PreparedCandidate(OperatorCandidate):
    """Build packed weights from the original module, without reloading raw keys."""

    @torch.inference_mode()
    def build(self, original, context=None):
        context = {} if context is None else dict(context)
        supported, reason = self.capability(original, context)
        if not supported:
            raise RegistryError(reason or "The prepared Ballé candidate is not applicable.")
        replacement = self.factory(original, context)
        if not isinstance(replacement, _CatalogOperator):
            raise RegistryError("A prepared Ballé factory must return a catalog operator.")
        return replacement.eval()


def _capability(original, context, *, logical_op):
    try:
        if context.get("training", False):
            raise ValueError("Prepared Ballé candidates are inference-only.")
        _check_source(original)
        if logical_op in ("conv2d", "conv_transpose2d"):
            check_conv(original, transpose=logical_op == "conv_transpose2d")
        else:
            from compressai.layers import GDN
            if not isinstance(original, GDN) or type(original).__name__ == "GDN1":
                raise TypeError("Only standard CompressAI GDN/IGDN is supported.")
            check_gdn(original, original.beta.numel(), inverse=logical_op == "igdn")
    except (TypeError, ValueError, RuntimeError) as error:
        return False, str(error)
    return True, None


def _factory(original, context, *, logical_op, precision):
    del context
    if logical_op == "conv2d":
        operator = BalleConv2d(original, precision)
    elif logical_op == "conv_transpose2d":
        operator = BalleConvTranspose2d(original, precision, last_layer=original.out_channels == 3)
    else:
        operator = BalleGDN(original, precision)
    return _CatalogOperator(operator, original, logical_op, precision)


class _BalleCatalog(OperatorCatalog):
    """Also recognize prepared modules when the converted model is inspected."""

    def inventory(self, model):
        instances = {item.module_path: item for item in super().inventory(model)}
        modules = tuple(model.named_modules(remove_duplicate=False))
        for path, module in modules:
            if isinstance(module, _CatalogOperator):
                config = dict(module.source_config)
                buffer = next(module.buffers())
                config.update(device=str(buffer.device), dtype=str(buffer.dtype),
                              source_module_type=module.source_type, precision=module.precision,
                              weight_storage="prepared-buffers")
                instances[path] = OperatorInstance(
                    instance_id=f"{type(model).__module__}.{type(model).__qualname__}:{path}",
                    module_path=path, logical_op=module.logical_op,
                    module_type=f"{type(module).__module__}.{type(module).__qualname__}", config=config,
                )
        return tuple(instances[path] for path, _ in modules if path in instances)


def build_specific_catalog():
    """Build generic candidates plus structure-filterable specific candidates."""
    catalog = _BalleCatalog()
    for entry in build_original_catalog().entries():
        candidates = list(entry.candidates)
        logical_op = entry.spec.logical_op
        if logical_op in FLOATING_OPS:
            specific = []
            for precision in ("fp32", "fp16", "fp8"):
                specific.append(_PreparedCandidate(
                    CandidateKey(logical_op, precision, BACKEND, FP8_IMPLEMENTATIONS[logical_op] if precision == "fp8" else IMPLEMENTATIONS[logical_op], {
                        "weight_storage": "prepared-buffers", "output_dtype": "input",
                        "boundary_layout": "NCHW", "internal_layout": "NHWC",
                        "state_transfer": "prepared_from_canonical",
                    }),
                    partial(_factory, logical_op=logical_op, precision=precision),
                    partial(_capability, logical_op=logical_op),
                ))
            candidates = specific + candidates
        catalog.register(CatalogEntry(entry.spec, tuple(candidates), entry.precision_locked, entry.notes))
    return catalog


build_balle_catalog = build_specific_catalog


def apply_operators(reference, precision="fp16", *, overrides=None):
    """Clone the original FP32 model and apply one manual candidate per position.

    overrides maps paths such as 'g_a.0' to 'fp32' or 'fp16'. Always rebuild
    from the original reference after changing the choices or model weights.
    """
    if reference.training:
        raise ValueError("Call reference.eval() before applying candidates.")
    check_transform(reference.g_a, "g_a")
    check_transform(reference.g_s, "g_s")
    if precision not in ("fp32", "fp16"):
        raise ValueError("Operator candidates support fp32/fp16; mixed is a full-transform policy.")
    overrides = {} if overrides is None else dict(overrides)
    catalog = build_balle_catalog()
    eligible = [item for item in catalog.inventory(reference)
                if item.logical_op in FLOATING_OPS and item.module_path.startswith(("g_a.", "g_s."))]
    unknown = set(overrides) - {item.module_path for item in eligible}
    if unknown:
        raise ValueError(f"Unknown Ballé operator paths: {sorted(unknown)}")
    assignments = {}
    for item in eligible:
        choice = overrides.get(item.module_path, precision)
        assignments[item.instance_id] = catalog.candidate(
            item.logical_op, choice, backend=BACKEND, implementation=IMPLEMENTATIONS[item.logical_op],
        ).key
    return catalog.apply(reference, assignments, backend=None)
