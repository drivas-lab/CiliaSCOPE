"""Length errors for matched cilia within and across fields.

A failed centreline trace or refused length estimate excludes a pair.
Field status records whether the remaining pairs support an estimate.
The benchmark writer and replay comparison use these same reductions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

# Version 2 records ``measurement_failed_pairs`` per field. An evaluation
# identity without ``length_ledger_version`` uses the whole-field rule.
LENGTH_LEDGER_VERSION = 2


def fov_estimand_status(
    *,
    reference_instances: int,
    matched_pairs: int,
    measurable_pairs: int,
    ledger_version: int = LENGTH_LEDGER_VERSION,
) -> str:
    """Why a field of view does or does not carry a length estimate.

    Parameters
    ----------
    reference_instances : int
        Number of annotated cilia.
    matched_pairs : int
        Number of matches.
    measurable_pairs : int
        Matches with both lengths measured.
    ledger_version : int
        Version 2 keeps all measurable pairs. Version 1 requires valid lengths
        for every matched pair.

    Returns
    -------
    str
        Status distinguishing absent annotations, zero matches, failed measurements
        and estimable fields.

    Raises
    ------
    ValueError
        A field with annotations and matches has an unknown version.

    Notes
    -----
    A field without annotations is ``not_applicable_no_annotations``. An
    annotated field with no matches is ``not_estimable_zero_matches``.
    With matches, the field is ``estimable`` when its measurable pairs meet
    the version's requirement, otherwise ``not_estimable_measurement_failure``.
    The version 1 rule is used only to verify records written under that rule.
    """

    if reference_instances == 0:
        return "not_applicable_no_annotations"
    if matched_pairs == 0:
        return "not_estimable_zero_matches"
    if ledger_version == 1:
        failed = measurable_pairs != matched_pairs
    elif ledger_version == LENGTH_LEDGER_VERSION:
        failed = measurable_pairs == 0
    else:
        raise ValueError(f"unknown length ledger version {ledger_version!r}")
    return "not_estimable_measurement_failure" if failed else "estimable"


def fov_length_error_metrics(
    signed_errors: Sequence[float], *, status: str
) -> dict[str, float | None]:
    """MAE, RMSE, and signed mean of a field's signed length errors.

    Parameters
    ----------
    signed_errors : Sequence[float]
        Signed errors in micrometres for the measurable pairs in one field.
    status : str
        Field status from :func:`fov_estimand_status`.

    Returns
    -------
    dict[str, float | None]
        Mean absolute error, root mean squared error and signed mean in micrometres.
        All three are ``None`` unless the status is ``estimable``.

    Notes
    -----
    For estimable fields use a nonempty float64 array and compute mean(abs(errors)),
    sqrt(mean(square(errors))) and mean(errors).
    """

    if status != "estimable":
        return {
            "fov_mean_absolute_error_um": None,
            "fov_root_mean_squared_error_um": None,
            "fov_signed_mean_error_um": None,
        }
    errors = np.asarray([float(error) for error in signed_errors], dtype=np.float64)
    return {
        "fov_mean_absolute_error_um": float(np.mean(np.abs(errors))),
        "fov_root_mean_squared_error_um": float(np.sqrt(np.mean(np.square(errors)))),
        "fov_signed_mean_error_um": float(np.mean(errors)),
    }


def summarize_length_threshold(
    *,
    threshold: float,
    fov_rows: Sequence[Mapping[str, object]],
    pair_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Across-field length-error summary for one overlap threshold.

    Parameters
    ----------
    threshold : float
        IoU threshold, matched by exact float equality.
    fov_rows : Sequence[Mapping[str, object]]
        Per-field rows carrying ``iou_threshold`` and ``estimand_status``.
    pair_rows : Sequence[Mapping[str, object]]
        Matched pairs carrying ``iou_threshold`` and ``measurement_status``.

    Returns
    -------
    dict[str, object]
        Field counts, coverage statuses and three error summaries, excluding the
        threshold key.

    Notes
    -----
    Average MAE over estimable fields with equal field weights. Compute
    sqrt(mean(squared_error_um)) and mean(signed_error_um) over estimable pairs,
    weighting each pair equally. Each empty set gives ``None``. Coverage refers to
    reference-positive fields and all matched pairs respectively.
    """

    selected_fovs = [
        row for row in fov_rows if float(row["iou_threshold"]) == float(threshold)
    ]
    all_threshold_pairs = [
        row for row in pair_rows if float(row["iou_threshold"]) == float(threshold)
    ]
    selected_pairs = [
        row for row in all_threshold_pairs if row["measurement_status"] == "estimable"
    ]
    estimable = [row for row in selected_fovs if row["estimand_status"] == "estimable"]
    reference_positive_fovs = sum(
        int(row["reference_instances"]) > 0 for row in selected_fovs
    )
    zero_match_fovs = sum(
        row["estimand_status"] == "not_estimable_zero_matches" for row in selected_fovs
    )
    measurement_failure_fovs = sum(
        row["estimand_status"] == "not_estimable_measurement_failure"
        for row in selected_fovs
    )
    fov_maes = [float(row["fov_mean_absolute_error_um"]) for row in estimable]
    squared = [float(row["squared_error_um"]) for row in selected_pairs]
    signed = [float(row["signed_error_um"]) for row in selected_pairs]
    if not fov_maes:
        estimand_status = "not_estimable_no_estimable_fovs"
    elif len(estimable) == reference_positive_fovs:
        estimand_status = "estimable_complete_fov_coverage"
    else:
        estimand_status = "estimable_incomplete_fov_coverage"
    if not selected_pairs:
        pair_summary_status = "not_estimable_no_measurable_pairs"
    elif len(selected_pairs) == len(all_threshold_pairs):
        pair_summary_status = "estimable_complete_pair_coverage"
    else:
        pair_summary_status = "estimable_incomplete_pair_coverage"
    return {
        "total_fovs": len(selected_fovs),
        "reference_positive_fovs": reference_positive_fovs,
        "estimable_fovs": len(estimable),
        "zero_match_fovs": zero_match_fovs,
        "measurement_failure_fovs": measurement_failure_fovs,
        "estimand_status": estimand_status,
        "matched_pair_summary_status": pair_summary_status,
        "fov_aggregated_mean_absolute_error_um": (
            float(np.mean(fov_maes)) if fov_maes else None
        ),
        "matched_pair_root_mean_squared_error_um": (
            float(np.sqrt(np.mean(squared))) if squared else None
        ),
        "matched_pair_signed_mean_error_um": (
            float(np.mean(signed)) if signed else None
        ),
    }
