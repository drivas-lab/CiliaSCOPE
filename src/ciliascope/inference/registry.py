"""The inference runners that come with CiliaSCOPE.

Each runner registers itself with a registry when its module is imported.
The two registries (the general inference registry in
:mod:`ciliascope.runtime.runner_contract` and the nucleus registry in
:mod:`ciliascope.inference.runners.nucleus_runner`) import the modules named
here the first time a caller looks a runner up, so a built-in runner is
available without the caller importing its module first.

A module name and the runner id it registers are listed together: a registry
treats itself as complete, and skips the import scan, once every id below is
present. The runner ids are stable keys recorded in run records and model
profiles and must not change.

This module imports nothing, so the runtime layer can consult it without
loading numpy or any runner implementation.
"""

# Modules whose import registers a runner with the general inference registry.
BUILTIN_RUNNER_MODULES: tuple[str, ...] = (
    "ciliascope.inference.runners.cellpose_sam_runner",
    "ciliascope.inference.runners.watershed_runner",
    "ciliascope.inference.legacy_runners.conditioned_cilium_spec",
    "ciliascope.inference.runners.nnunet_cilium_spec",
)
BUILTIN_RUNNER_IDS: frozenset[str] = frozenset(
    {
        "cellpose-sam-cpsam",
        "watershed-otsu-distance",
        "conditioned-cilium-twohead",
        "nnunet-cilium",
    }
)

# Modules whose import registers a runner with the nucleus registry. Both are
# also general inference runners; the nucleus registry adds the nucleus
# post-processing and availability contract on top.
BUILTIN_NUCLEUS_RUNNER_MODULES: tuple[str, ...] = (
    "ciliascope.inference.runners.cellpose_sam_runner",
    "ciliascope.inference.runners.watershed_runner",
)
BUILTIN_NUCLEUS_RUNNER_IDS: frozenset[str] = frozenset(
    {
        "cellpose-sam-cpsam",
        "watershed-otsu-distance",
    }
)


__all__ = [
    "BUILTIN_NUCLEUS_RUNNER_IDS",
    "BUILTIN_NUCLEUS_RUNNER_MODULES",
    "BUILTIN_RUNNER_IDS",
    "BUILTIN_RUNNER_MODULES",
]
