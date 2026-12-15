"""Cohort-level analysis: from measured samples to a statistical comparison.

A cohort's per-object measurement tables are reduced to one value per
randomized unit (usually a biological replicate), and those unit values are
compared between conditions with a declared estimand, test and multiplicity
family.

Notes
-----
The public entry points are resolved lazily on attribute access, so that
importing a lightweight submodule (a dataclass, an availability type, a
unit-noun table) does not import the runner, the service and the statistics
stack, statsmodels included. Keep new top-level exports lazy for the same
reason: the napari shell imports analysis types long before an analysis runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS = {
    "MultiGroupAnalysisSpecification": "ciliascope.analysis.multigroup",
    "CanonicalResult": "ciliascope.analysis.result",
    "AnalysisRunResult": "ciliascope.analysis.manifest_run.runner",
    "run": "ciliascope.analysis.manifest_run.runner",
    "CanonicalAnalysisRun": "ciliascope.analysis.service",
    "MultiGroupAnalysisRun": "ciliascope.analysis.service",
    "run_canonical_analysis": "ciliascope.analysis.service",
    "run_multigroup_analysis": "ciliascope.analysis.service",
    "CanonicalAnalysisSpecification": "ciliascope.analysis.specification",
}

if TYPE_CHECKING:
    from ciliascope.analysis.multigroup import MultiGroupAnalysisSpecification
    from ciliascope.analysis.result import CanonicalResult
    from ciliascope.analysis.manifest_run.runner import AnalysisRunResult, run
    from ciliascope.analysis.service import (
        CanonicalAnalysisRun,
        MultiGroupAnalysisRun,
        run_canonical_analysis,
        run_multigroup_analysis,
    )
    from ciliascope.analysis.specification import CanonicalAnalysisSpecification

__all__ = [
    "AnalysisRunResult",
    "CanonicalAnalysisRun",
    "CanonicalAnalysisSpecification",
    "CanonicalResult",
    "MultiGroupAnalysisRun",
    "MultiGroupAnalysisSpecification",
    "run",
    "run_canonical_analysis",
    "run_multigroup_analysis",
]


def __getattr__(name: str) -> Any:
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(__all__)
