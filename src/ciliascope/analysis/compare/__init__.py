"""Headless services for comparing completed measurement runs."""

from typing import TYPE_CHECKING

from .cohort_bridge import (
    derive_cohort_manifest,
    endpoint_request_for,
    replicate_unit_id,
)
from .engine import (
    CompareRun,
    ContrastOutcome,
    GroupSummary,
    MeasurementOutcome,
    ObjectValue,
    OmnibusOutcome,
    UnitValue,
    load_runs,
    run_project,
)
from .families import MeasurementFamily, available_families, family, measurement_families
from .project import (
    PROJECT_FILENAME_SUFFIX,
    PROJECT_SCHEMA_VERSION,
    AnalysisProject,
    ImageKey,
    ProjectImage,
    ProjectRun,
    ProjectSettings,
    add_metadata_column,
    add_run,
    assign,
    new_project,
    read_project,
    relocate_run,
    remove_run,
    write_project,
)
from .pairing import ReplicatePairing, pairing_summary, replicate_pairing
from .readout import method_label, n_line, result_sentence
from .run_folder import RunFolder, RunFolderError, RunFolderImage, read_run_folder
from .suggestions import FactorSuggestion, PrefillSuggestions, prefill_suggestions
from .validation import Severity, ValidationMessage, ValidationReport, validate_project

if TYPE_CHECKING:
    from .export import ExportReceipt, export_all
    from .figures import comparison_panel, superplot_for_outcome

_PLOTTING_EXPORTS = {
    "ExportReceipt": ".export",
    "export_all": ".export",
    "comparison_panel": ".figures",
    "superplot_for_outcome": ".figures",
}


def __getattr__(name: str):
    """Load plotting dependencies only when a plotting export is requested."""
    from importlib import import_module

    module = _PLOTTING_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module, __name__), name)


__all__ = [
    "MeasurementFamily",
    "ExportReceipt",
    "MeasurementOutcome",
    "CompareRun",
    "ContrastOutcome",
    "GroupSummary",
    "ObjectValue",
    "OmnibusOutcome",
    "UnitValue",
    "PROJECT_FILENAME_SUFFIX",
    "PROJECT_SCHEMA_VERSION",
    "AnalysisProject",
    "FactorSuggestion",
    "ImageKey",
    "PrefillSuggestions",
    "ProjectImage",
    "ProjectRun",
    "ProjectSettings",
    "ReplicatePairing",
    "RunFolder",
    "RunFolderError",
    "RunFolderImage",
    "Severity",
    "ValidationMessage",
    "ValidationReport",
    "available_families",
    "comparison_panel",
    "export_all",
    "add_metadata_column",
    "add_run",
    "assign",
    "derive_cohort_manifest",
    "endpoint_request_for",
    "family",
    "measurement_families",
    "method_label",
    "new_project",
    "pairing_summary",
    "prefill_suggestions",
    "read_project",
    "read_run_folder",
    "load_runs",
    "n_line",
    "replicate_pairing",
    "replicate_unit_id",
    "relocate_run",
    "remove_run",
    "result_sentence",
    "run_project",
    "superplot_for_outcome",
    "validate_project",
    "write_project",
]
