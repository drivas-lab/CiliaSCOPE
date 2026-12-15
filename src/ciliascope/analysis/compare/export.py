"""Portable comparison figures, tables, and readouts.

An export is a folder of PNG figures, CSV tables, the comparison it was
computed from (YAML) and ``readout.yaml``, which states each measurement's
method, estimand, caveats, result sentences and denominators. The files and
their columns are described in :func:`export_all`. A cilium is *censored*
when clipping leaves its true value open above (right) or below (left) its
record, or when its clipping could not be judged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ciliascope.errors import InputRefusal
from ciliascope.io.csv_tables import write_csv_rows
from ciliascope.io.yaml_files import write_yaml

from .engine import CompareRun
from .figures import (
    binned_profile_figure_for_outcome,
    comparison_panel,
    profile_figure_for_outcome,
)
from .project import PROJECT_FILENAME_SUFFIX, AnalysisProject, read_project, write_project
from .readout import (
    BLOCK_F_ASSUMPTION,
    DESCRIPTIVE_METHOD_LABEL,
    assumed_replicate_note,
    binned_n_line,
    descriptive_method_label,
    clipping_bounds_sentence,
    n_line,
    profile_n_line,
    result_sentence,
)


# Named with the saved-comparison suffix so a file chooser that filters on
# that suffix offers it.
EXPORTED_PROJECT_FILENAME = f"project{PROJECT_FILENAME_SUFFIX}"
EXPORTED_READOUT_FILENAME = "readout.yaml"


def is_exported_project(path: str | Path) -> bool:
    """Recognize a comparison named and located like an exported design.

    Parameters
    ----------
    path : str | Path
        Path to check.

    Returns
    -------
    bool
        True for the export's fixed project filename beside a readout file.
        The project itself is not opened or checked for existence. Editing
        the design should leave the version describing the export intact.
    """

    path = Path(path)
    return (
        path.name == EXPORTED_PROJECT_FILENAME
        and (path.parent / EXPORTED_READOUT_FILENAME).is_file()
    )


@dataclass(frozen=True)
class ExportReceipt:
    """The files one export wrote.

    Attributes
    ----------
    directory : Path
        The export folder.
    project_yaml : Path
        The comparison the export was computed from.
    readout_yaml : Path
        ``readout.yaml``.
    tables : tuple of Path
        Every CSV table written.

    ``panel_png`` and ``figures`` are described where they are declared.
    """

    directory: Path
    panel_png: Path | None
    """The scalar comparison panel; absent when only profile families were run."""
    project_yaml: Path
    readout_yaml: Path
    tables: tuple[Path, ...]
    figures: tuple[Path, ...] = ()
    """One figure per profile family, beside the panel."""


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return repr(value)
    return str(value)


def _finite(value: float) -> float | None:
    """A number as a cell, blank where it is not finite (a band one well cannot give)."""

    return float(value) if np.isfinite(value) else None


def _write_csv(path: Path, header: tuple[str, ...], rows) -> None:
    write_csv_rows(
        path,
        header,
        ({column: _cell(value) for column, value in zip(header, row, strict=True)} for row in rows),
    )


def _unmatched_cell(unmatched: tuple[tuple[str, str], ...]) -> str:
    """Each unpaired label with the group that holds it: ``4 (KO); 5 (Control)``."""

    return "; ".join(f"{label} ({group})" for label, group in unmatched)


_DEFAULT_FOLDER_NAME = "comparison"
_LONGEST_FOLDER_NAME = 80
# Names Windows reserves for devices, with or without an extension.
_WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{digit}" for digit in range(1, 10)}
    | {f"lpt{digit}" for digit in range(1, 10)}
)


def export_folder_name(comparison_name: str) -> str:
    """Derive a single folder name for a comparison export.

    Parameters
    ----------
    comparison_name : str
        Display name of the comparison.

    Returns
    -------
    str
        Case-folded name with runs outside ASCII letters, digits, dots,
        underscores and hyphens replaced by hyphens. Repeated hyphens
        collapse and surrounding punctuation is stripped before and after
        truncation to 80 characters. Empty names become ``comparison``.
        Windows device names such as ``CON`` and ``NUL.txt`` receive a
        ``comparison-`` prefix.
    """

    slug = re.sub(r"[^\w.-]+", "-", comparison_name.casefold(), flags=re.ASCII)
    slug = re.sub(r"-{2,}", "-", slug).strip(" .-_")[:_LONGEST_FOLDER_NAME].strip(" .-_")
    if not slug:
        return _DEFAULT_FOLDER_NAME
    if slug.split(".")[0] in _WINDOWS_DEVICE_NAMES:
        return f"{_DEFAULT_FOLDER_NAME}-{slug}"
    return slug


def saved_comparison_path(folder: str | Path, comparison_name: str) -> Path:
    """Choose the filename for a saved comparison.

    Parameters
    ----------
    folder : str | Path
        Directory for the saved comparison.
    comparison_name : str
        Display name of the comparison.

    Returns
    -------
    Path
        Path under the folder using :func:`export_folder_name` and the
        comparison file suffix.
    """

    return Path(folder) / f"{export_folder_name(comparison_name)}{PROJECT_FILENAME_SUFFIX}"


def free_saved_comparison_path(folder: str | Path, project: AnalysisProject) -> Path:
    """Find a save path that preserves other comparisons.

    Parameters
    ----------
    folder : str | Path
        Directory for the saved comparison.
    project : AnalysisProject
        Comparison to save.

    Returns
    -------
    Path
        The :func:`saved_comparison_path` if free or already holding an
        equal comparison. Otherwise the first such candidate with a
        numbered suffix starting at ``-2``. Unreadable files count as
        occupied. Nothing is written.
    """

    named = saved_comparison_path(folder, project.name)
    stem = named.name.removesuffix(PROJECT_FILENAME_SUFFIX)
    candidate = named
    number = 1
    while candidate.exists():
        try:
            if read_project(candidate) == project:
                return candidate
        except (InputRefusal, OSError):
            pass
        number += 1
        candidate = named.with_name(f"{stem}-{number}{PROJECT_FILENAME_SUFFIX}")
    return candidate


def export_comparison(run: CompareRun, parent: Path) -> ExportReceipt:
    """Write the export into a new folder of ``parent`` named for the comparison.

    Parameters
    ----------
    run : CompareRun
        The completed comparison.
    parent : Path
        Where the export folder is created; created itself when missing.

    Returns
    -------
    ExportReceipt
        Its ``directory`` is the folder written: :func:`export_folder_name`
        of the comparison's name, or, when a file or folder of that name is
        already there, the first free ``<name>-2``, ``<name>-3``, so an
        earlier export is never written over. The contents are those of
        :func:`export_all`.
    """

    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    stem = export_folder_name(run.project.name)
    folder = parent / stem
    number = 1
    while True:
        try:
            # Created here and only here, so two exports never share a folder.
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
            folder = parent / f"{stem}-{number}"
    return export_all(run, folder)


def export_all(run: CompareRun, directory: Path) -> ExportReceipt:
    """Write tables, figures and comparison records, replacing files with the same
    names. Use run and sample IDs together to identify objects. Group means include
    all counted replicates, while matched contrasts use pairs only.

    Keep test and display scales distinct. Clipping bounds can be infinite and
    describe censoring separately from confidence intervals. Binned profiles give
    spans in µm and leave single-well intervals blank.
    """

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    panel_path = target / "comparisons.png"
    project_path = target / EXPORTED_PROJECT_FILENAME
    readout_path = target / EXPORTED_READOUT_FILENAME
    if any(outcome.status in {"inferential", "descriptive_only"} for outcome in run.outcomes):
        figure = comparison_panel(run)
        figure.savefig(panel_path)
    else:
        panel_path = None
    write_project(run.project, project_path)

    readout = {}
    tables = []
    figures = []
    for outcome in run.outcomes:
        endpoint = outcome.family.endpoint_id
        readout[endpoint] = {
            "status": outcome.status,
            "method": outcome.method,
            # What one replicate's value is, the assumption the comparison
            # rests on, and why no test ran, as they are stated beside the
            # result.
            "estimand": outcome.family.estimand,
            "caveat": outcome.family.caveat,
            "reason": outcome.reason,
            "warnings": list(outcome.warnings),
            "not_tested": outcome.not_tested_sentence,
            "result_sentences": [
                result_sentence(outcome, contrast) for contrast in outcome.contrasts
            ],
            "clipping": [
                sentence
                for sentence in (
                    clipping_bounds_sentence(outcome, contrast) for contrast in outcome.contrasts
                )
                if sentence is not None
            ],
            "n_per_group": {
                group.group: n_line(group, outcome.object_noun) for group in outcome.groups
            },
            # The design the statistics assumed, so the readout alone says
            # whether replicates were paired across groups.
            "replicates_matched": outcome.design == "matched_replicates",
        }
        if outcome.omnibus is not None:
            omnibus = outcome.omnibus
            readout[endpoint]["omnibus"] = {
                "status": omnibus.status,
                "statistic": omnibus.statistic,
                "df_num": omnibus.df_num,
                "df_den": omnibus.df_den,
                "p_value": omnibus.p_value,
                "reason": omnibus.detail,
            }
            if omnibus.design == "matched_replicates":
                readout[endpoint]["omnibus"]["replicates_used"] = list(omnibus.replicates_used)
                readout[endpoint]["omnibus"]["groups_left_out"] = list(omnibus.groups_left_out)
                readout[endpoint]["omnibus"]["assumption"] = BLOCK_F_ASSUMPTION
        if endpoint == "percent_ciliated":
            readout[endpoint]["ciliation_edge_policy"] = run.project.settings.ciliation_edge_policy
        definitions = (
            (
                "groups",
                (
                    "group",
                    "mean",
                    "replicate_count",
                    "image_count",
                    "object_count",
                    "assumed_replicate",
                    "mean_over",
                    "clipping_bound_low",
                    "clipping_bound_high",
                    "censored_cilia",
                ),
                # A group's mean is over all its counted replicates; a matched
                # contrast's means over the replicates it pairs are in the
                # contrasts table.
                (
                    (
                        g.group,
                        g.mean,
                        g.replicate_count,
                        g.image_count,
                        g.object_count,
                        assumed_replicate_note(g),
                        "all replicates",
                        g.clipping_bound_low,
                        g.clipping_bound_high,
                        g.censored_cilia,
                    )
                    for g in outcome.groups
                ),
            ),
            (
                "replicates",
                (
                    "group",
                    "replicate",
                    "value",
                    "object_count",
                    "image_count",
                    "numerator",
                    "denominator",
                    "replicate_assumed",
                    "matched",
                    "clipping_bound_low",
                    "clipping_bound_high",
                    "right_censored_cilia",
                    "left_censored_cilia",
                    "censored_cilia",
                ),
                (
                    (
                        u.group,
                        u.replicate,
                        u.value,
                        u.object_count,
                        u.image_count,
                        u.numerator,
                        u.denominator,
                        u.assumed,
                        # Paired in a contrast or entering the block F; an
                        # assumed replicate is never declared and never pairs.
                        not u.assumed and u.replicate in outcome.paired_replicates,
                        u.clipping_bound_low,
                        u.clipping_bound_high,
                        u.right_censored_cilia,
                        u.left_censored_cilia,
                        u.censored_cilia,
                    )
                    for u in outcome.units
                ),
            ),
            (
                "objects",
                # Two runs may each hold an image of the same name; the run
                # beside the name says which image an object was measured in.
                (
                    "group",
                    "replicate",
                    "run",
                    "run_id",
                    "sample_id",
                    "object_id",
                    "value",
                    "clipped_above",
                    "clipped_below",
                ),
                (
                    (
                        o.group,
                        o.replicate,
                        run.run_names.get(o.run_id, o.run_id),
                        o.run_id,
                        o.sample_id,
                        o.object_id,
                        o.value,
                        None if o.clipping is None else o.clipping.right,
                        None if o.clipping is None else o.clipping.left,
                    )
                    for o in outcome.objects
                ),
            ),
            (
                "contrasts",
                (
                    "contrast_id",
                    "reference",
                    "condition",
                    "status",
                    "estimate",
                    "interval_low",
                    "interval_high",
                    "statistic",
                    "degrees_of_freedom",
                    "p_value",
                    "adjusted_p_value",
                    "hedges_g",
                    "reason_code",
                    "estimate_scale",
                    "test_scale",
                    "design",
                    "matched_pairs",
                    "unmatched_replicates",
                    "condition_matched_mean",
                    "reference_matched_mean",
                    "clipping_bound_low",
                    "clipping_bound_high",
                    "detail",
                ),
                # The estimate and its interval are on the display scale; the
                # statistic, p-values, and Hedges' g are on the scale the test
                # ran on, which for a fold-change family is the log ratio.
                (
                    (
                        c.contrast_id,
                        c.reference,
                        c.condition,
                        c.status,
                        c.estimate,
                        None if c.interval is None else c.interval[0],
                        None if c.interval is None else c.interval[1],
                        c.statistic,
                        c.degrees_of_freedom,
                        c.p_value,
                        c.adjusted_p_value,
                        c.hedges_g,
                        c.reason_code,
                        outcome.contrast_scale_label,
                        "log ratio"
                        if outcome.contrast_scale_label == "fold change"
                        else outcome.contrast_scale_label,
                        c.design,
                        len(c.matched_replicates) if c.design == "matched_replicates" else None,
                        _unmatched_cell(c.unmatched_replicates),
                        c.condition_mean,
                        c.reference_mean,
                        c.clipping_bound_low,
                        c.clipping_bound_high,
                        c.detail,
                    )
                    for c in outcome.contrasts
                ),
            ),
        )
        if outcome.omnibus is not None:
            omnibus = outcome.omnibus
            definitions += (
                (
                    "omnibus",
                    (
                        "status",
                        "statistic",
                        "df_num",
                        "df_den",
                        "p_value",
                        "reason_code",
                        "design",
                        "replicates_used",
                        "groups_left_out",
                    ),
                    (
                        (
                            omnibus.status,
                            omnibus.statistic,
                            omnibus.df_num,
                            omnibus.df_den,
                            omnibus.p_value,
                            omnibus.reason_code,
                            omnibus.design,
                            "; ".join(omnibus.replicates_used),
                            "; ".join(omnibus.groups_left_out),
                        ),
                    ),
                ),
            )
        for suffix, header, rows in definitions:
            path = target / f"{endpoint}_{suffix}.csv"
            _write_csv(path, header, rows)
            tables.append(path)
    for profile in run.profiles:
        endpoint = profile.family.endpoint_id
        reduction = profile.reduction
        if profile.unavailable_reason is not None:
            readout[endpoint] = {
                "status": "unavailable",
                "method": "Not run",
                "why_no_result": profile.unavailable_reason,
            }
            continue
        figure_path = target / f"{endpoint}.png"
        profile_figure_for_outcome(profile).savefig(figure_path)
        figures.append(figure_path)
        wells_path = target / f"{endpoint}_wells.csv"
        _write_csv(
            wells_path,
            (
                "group",
                "replicate",
                "fraction",
                "mean",
                "cilium_count",
                "image_count",
                "counted_in_condition",
                "replicate_assumed",
            ),
            (
                (
                    well.group,
                    well.replicate,
                    fraction,
                    mean,
                    well.cilium_count,
                    well.image_count,
                    well.counted,
                    well.assumed,
                )
                for well in reduction.wells.values()
                for fraction, mean in zip(reduction.grid, well.mean, strict=True)
            ),
        )
        conditions_path = target / f"{endpoint}_conditions.csv"
        _write_csv(
            conditions_path,
            ("group", "fraction", "mean", "ci_low", "ci_high", "well_count", "cilium_count"),
            (
                (
                    condition.group,
                    fraction,
                    mean,
                    None if condition.ci_low is None else condition.ci_low[index],
                    None if condition.ci_high is None else condition.ci_high[index],
                    condition.well_count,
                    condition.cilium_count,
                )
                for condition in reduction.conditions.values()
                for index, (fraction, mean) in enumerate(
                    zip(reduction.grid, condition.mean, strict=True)
                )
            ),
        )
        tables.extend((wells_path, conditions_path))
        readout[endpoint] = {
            "status": "descriptive_only",
            "method": DESCRIPTIVE_METHOD_LABEL,
            "why_no_test": profile.family.reason,
            "warnings": list(profile.warnings),
            "not_tested": profile.not_tested_sentence,
            "excluded_short_cilia": reduction.excluded_short_cilia,
            "excluded_unoriented_cilia": reduction.excluded_unoriented_cilia,
            "excluded_malformed_cilia": reduction.excluded_malformed_cilia,
            "excluded_by_measurement_cilia": reduction.excluded_by_measurement_cilia,
            "n_per_group": {group.group: profile_n_line(group) for group in profile.groups},
        }
    for binned in run.binned_profiles:
        endpoint = binned.family.endpoint_id
        reduction = binned.reduction
        if binned.unavailable_reason is not None:
            readout[endpoint] = {
                "status": "unavailable",
                "method": "Not run",
                "why_no_result": binned.unavailable_reason,
            }
            continue
        # A bin profile is drawn only when some condition has one; with
        # every cilium left out there is no figure to write.
        if reduction.conditions:
            figure_path = target / f"{endpoint}.png"
            binned_profile_figure_for_outcome(binned).savefig(figure_path)
            figures.append(figure_path)
        start = reduction.start_um
        wells_path = target / f"{endpoint}_wells.csv"
        _write_csv(
            wells_path,
            (
                "group",
                "replicate",
                "bin_start_um",
                "bin_span_um",
                "value",
                "cilium_count",
                "clipped_cilium_count",
                "image_count",
                "counted_in_condition",
                "replicate_assumed",
            ),
            (
                (
                    well.group,
                    well.replicate,
                    float(start[index]),
                    float(well.span_um[index]),
                    float(well.value[index]),
                    int(well.cilium_count[index]),
                    int(well.clipped_cilium_count[index]),
                    well.image_count,
                    well.counted,
                    well.assumed,
                )
                for well in reduction.wells.values()
                for index in range(start.size)
                if well.cilium_count[index] > 0
            ),
        )
        conditions_path = target / f"{endpoint}_conditions.csv"
        _write_csv(
            conditions_path,
            (
                "group",
                "bin_start_um",
                "bin_span_um",
                "mean",
                "ci_low",
                "ci_high",
                "well_count",
                "cilium_count",
                "clipped_cilium_count",
            ),
            (
                (
                    condition.group,
                    float(start[index]),
                    float(condition.span_um[index]),
                    float(condition.mean[index]),
                    _finite(condition.ci_low[index]),
                    _finite(condition.ci_high[index]),
                    int(condition.well_count[index]),
                    int(condition.cilium_count[index]),
                    int(condition.clipped_cilium_count[index]),
                )
                for condition in reduction.conditions.values()
                for index in range(start.size)
                if condition.well_count[index] > 0
            ),
        )
        tables.extend((wells_path, conditions_path))
        readout[endpoint] = {
            "status": "descriptive_only",
            "method": descriptive_method_label("medians"),
            "estimand": binned.family.estimand,
            "caveat": binned.family.caveat,
            "why_no_test": binned.family.reason,
            "warnings": list(binned.warnings),
            "not_tested": binned.not_tested_sentence,
            "excluded_unoriented_cilia": reduction.excluded_unoriented_cilia,
            "excluded_malformed_cilia": reduction.excluded_malformed_cilia,
            "excluded_by_measurement_cilia": reduction.excluded_by_measurement_cilia,
            "cilia_without_bins": reduction.cilia_without_bins,
            "n_per_group": {group.group: binned_n_line(group) for group in binned.groups},
        }
    write_yaml(readout_path, readout)
    return ExportReceipt(
        target, panel_path, project_path, readout_path, tuple(tables), tuple(figures)
    )


__all__ = [
    "EXPORTED_PROJECT_FILENAME",
    "EXPORTED_READOUT_FILENAME",
    "ExportReceipt",
    "export_all",
    "export_comparison",
    "export_folder_name",
    "free_saved_comparison_path",
    "is_exported_project",
    "saved_comparison_path",
]
