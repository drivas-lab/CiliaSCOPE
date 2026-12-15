"""CiliaSCOPE array and geometry primitives.

Label images, their dtypes and geometry, mask validation and resampling, image
normalization, per-object projections and connected-component policies for
cilium and nucleus masks, bounding-box masks, and polyline geometry and
rasterization. Nothing here reads or writes
files; the io layer builds on these.

Every name is imported on first use. The contract layer reads label-image
primitives from :mod:`ciliascope.data.labels`, so importing one submodule must
not load the resampler (scipy) or any other heavy dependency in turn.
"""

from importlib import import_module

_EXPORT_MODULES = {
    "resample_to_spacing": ".validation",
    "validate_mask": ".validation",
}

__all__ = sorted(_EXPORT_MODULES)


def __getattr__(name):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_name, __name__), name)
