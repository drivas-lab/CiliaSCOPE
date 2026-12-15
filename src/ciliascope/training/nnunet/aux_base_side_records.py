"""Per-cilium record of the base-side decisions the auxiliary panel reduces.

The auxiliary panel reports one base-endpoint-side accuracy per trained model:
the fraction of scored cilia whose higher-logit centreline endpoint is the end
a person marked as the base. A single mean cannot be paired cilium by cilium
between two models, or re-split by image, cohort or annotator. This module
turns the same per-cilium decisions the panel counts into rows: one row per
cilium the base-side target considered, eligible or not, carrying the decision,
the logits it was made from, and how far the chosen end lies from the person's
basal-body point. A scored cilium whose two end scores are not both finite has
no decision: its row is eligible, not correct, and names the reason in
``no_prediction_reason``. The panel's base-side metrics are a reduction of these rows
(:func:`panel_base_side_metrics`). Rows written by a second pass over the
checkpoint carry the same scored cilia as the panel, and the same correct count
up to cilia whose two endpoint logits are within half-precision rounding of each
other; the records YAML (:data:`BASE_SIDE_RECORDS_SIDECAR_FILE`) states both
counts.

Every coordinate is on the grid the base head was read on: nnU-Net's
preprocessed case grid (transposed, cropped and resampled to the
configuration's target spacing), in model-grid pixels. Micrometre distances are
described in :func:`base_side_records_for_item`.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ciliascope.data.model_grid_geometry import model_grid_pixel_size_um

from ciliascope.benchmarking.metrics.cilium_instance_metrics import (
    NON_FINITE_END_SCORE,
    base_endpoint_side_decisions,
)
from ciliascope.numerics.geometry import euclidean

#: The per-cilium file written beside the held-out panel.
HELD_OUT_BASE_SIDE_RECORDS_FILE = "auxiliary_head_base_side_per_cilium.csv"
#: The per-cilium file written beside the checkpoint-selection panel.
SELECTION_BASE_SIDE_RECORDS_FILE = "auxiliary_head_base_side_per_cilium_selection.csv"
#: The YAML beside both files naming their columns, units and provenance.
BASE_SIDE_RECORDS_SIDECAR_FILE = "auxiliary_head_base_side_per_cilium.yaml"

#: The sidecar schema; it names the column set of both files.
BASE_SIDE_RECORDS_SCHEMA = "ciliascope-auxiliary-base-side-per-cilium-v2"

#: A cilium in the mask with no base coordinate reaching its target.
NO_BASE_COORDINATE = "no_base_coordinate"

#: Column name -> definition, in file order.
BASE_SIDE_RECORD_COLUMNS: dict[str, str] = {
    "case_id": "sample id of the image (the nnU-Net case id)",
    "cilium_id": "the cilium's instance id in the sample package",
    "eligible": "true when the cilium carries an endpoint-side base target and is scored",
    "ineligible_reason": (
        "why an ineligible cilium is not scored: no_base_coordinate (no base "
        "coordinate reached the target), or the target builder's reason "
        "(crop_border_truncated: the cilium touches the crop border, so its "
        "visible end may not be its end; missing_cilium, invalid_evidence, "
        "centerline_extraction_failed, invalid_endpoint, collapsed_endpoints, "
        "endpoint_off_label, ambiguous_equal_distance)"
    ),
    "no_prediction_reason": (
        f"why a scored cilium has no predicted base end: {NON_FINITE_END_SCORE} "
        "(the base head's pooled score at one or both ends is NaN or infinite); "
        "such a cilium counts as scored and not correct, and its prediction, "
        "logit, margin and distance columns are empty; empty for every other row"
    ),
    "predicted_base_end_row": "row of the endpoint with the higher base-head logit, model-grid px",
    "predicted_base_end_col": "column of that endpoint, model-grid px",
    "true_base_end_row": "row of the endpoint nearer the person's basal-body point, model-grid px",
    "true_base_end_col": "column of that endpoint, model-grid px",
    "correct": "true when the predicted base end is the true base end",
    "base_logit_at_predicted_end": "base-head logit at the predicted end",
    "base_logit_at_other_end": "base-head logit at the other endpoint",
    "decision_margin_logit": (
        "base_logit_at_predicted_end minus base_logit_at_other_end, in base-head "
        "logit units; zero is a tie, broken toward the endpoint first in row-major order"
    ),
    "basal_body_row": "row of the base coordinate the target was decided from, model-grid px",
    "basal_body_col": "column of that coordinate, model-grid px",
    "predicted_end_to_basal_body_px": (
        "Euclidean distance from the predicted base end to the basal-body point, model-grid px"
    ),
    "predicted_end_to_basal_body_um": (
        "the same distance in micrometres from the model grid's spacing; empty "
        "when the spacing is not known"
    ),
}


def base_side_records_for_item(
    case_id: str,
    base_pred: np.ndarray,
    targets: Mapping[str, object],
    *,
    model_spacing_um: Sequence[float] | None,
) -> list[dict[str, object]]:
    """One row per cilium the base-side target considered in one image.

    Parameters
    ----------
    case_id : str
        The image's nnU-Net case id, written to every row.
    base_pred : np.ndarray
        ``(H, W)`` base-head logit plane.
    targets : Mapping[str, object]
        The item's re-derived targets
        (:func:`~ciliascope.training.objectives.aux_target_derivation.rederive_aux_targets`)
        on the same grid; ``cilium_instances``, ``base_endpoint_candidates``,
        ``base_endpoint_target``, ``base_endpoint_valid``,
        ``base_endpoint_evidence`` and ``base_endpoint_skipped`` are read.
    model_spacing_um : Sequence[float] | None
        The grid's spacing, the last two entries being ``(row, column)``
        micrometres per pixel. ``None`` leaves the micrometre column empty.

    Returns
    -------
    list[dict[str, object]]
        One row per cilium id present in the mask, skipped by the target
        builder, or decided, in ascending cilium id, keyed by
        :data:`BASE_SIDE_RECORD_COLUMNS`. A cilium the target does not score
        is ineligible with the builder's skip reason, or
        :data:`NO_BASE_COORDINATE` when it has none. A scored cilium with no
        base call is eligible, not correct, with its ``no_prediction_reason``
        and no prediction, logit, margin or distance. Absent values are
        ``None``.

    Raises
    ------
    ValueError
        If the decided cilia are not exactly those with base evidence, if a
        base coordinate or a pixel or micrometre distance is not finite, or
        (from :func:`~ciliascope.data.model_grid_geometry.model_grid_pixel_size_um`)
        if the spacing does not end in two positive values or its row and
        column spacings differ.

    Notes
    -----
    The decision is the one the panel scores
    (:func:`~ciliascope.benchmarking.metrics.cilium_instance_metrics.base_endpoint_side_decisions`).
    The distance is Euclidean from the predicted base end to the basal-body
    point, in model-grid pixels, and in micrometres from the grid's pixel size
    (:func:`~ciliascope.data.model_grid_geometry.model_grid_pixel_size_um`),
    taken from the spacing the export writes in micrometres. A grid whose rows
    and columns are spaced differently is refused, as it is where the
    base-side targets these rows record are derived: their centre-line
    endpoints are traced across the holes the optics cannot resolve, which
    needs one pixel size.
    """
    instances = np.asarray(targets["cilium_instances"])
    decisions = {
        decision.cilium_id: decision
        for decision in base_endpoint_side_decisions(
            base_pred,
            np.asarray(targets["base_endpoint_candidates"]),
            np.asarray(targets["base_endpoint_target"]),
            np.asarray(targets["base_endpoint_valid"]),
            instances,
        )
    }
    evidence: Mapping[int, tuple[float, float]] = targets["base_endpoint_evidence"]  # type: ignore[assignment]
    skipped: Mapping[int, str] = targets["base_endpoint_skipped"]  # type: ignore[assignment]
    if set(decisions) != set(evidence):
        raise ValueError(
            f"case {case_id!r}: the scored cilia {sorted(decisions)} are not the cilia "
            f"whose base point decided a target {sorted(evidence)}"
        )
    pixel_size_um = None
    if model_spacing_um is not None:
        pixel_size_um = model_grid_pixel_size_um(model_spacing_um)

    present = {int(value) for value in np.unique(instances) if value != 0}
    rows: list[dict[str, object]] = []
    for cilium_id in sorted(present | set(skipped) | set(decisions)):
        row: dict[str, object] = {column: None for column in BASE_SIDE_RECORD_COLUMNS}
        row["case_id"] = str(case_id)
        row["cilium_id"] = cilium_id
        decision = decisions.get(cilium_id)
        if decision is None:
            row["eligible"] = False
            row["ineligible_reason"] = skipped.get(cilium_id, NO_BASE_COORDINATE)
            rows.append(row)
            continue
        bb_row, bb_col = map(float, evidence[cilium_id])
        if not math.isfinite(bb_row) or not math.isfinite(bb_col):
            raise ValueError("base_endpoint_evidence must contain finite coordinates")
        if decision.predicted_base_end is None:
            row.update(
                eligible=True,
                no_prediction_reason=decision.no_prediction_reason,
                true_base_end_row=decision.true_base_end[0],
                true_base_end_col=decision.true_base_end[1],
                correct=False,
                basal_body_row=float(bb_row),
                basal_body_col=float(bb_col),
            )
            rows.append(row)
            continue
        d_row = decision.predicted_base_end[0] - bb_row
        d_col = decision.predicted_base_end[1] - bb_col
        distance_px = euclidean(d_row, d_col)
        if not math.isfinite(distance_px):
            raise ValueError("base_endpoint_evidence must produce a finite pixel distance")
        row.update(
            eligible=True,
            predicted_base_end_row=decision.predicted_base_end[0],
            predicted_base_end_col=decision.predicted_base_end[1],
            true_base_end_row=decision.true_base_end[0],
            true_base_end_col=decision.true_base_end[1],
            correct=decision.correct,
            base_logit_at_predicted_end=decision.logit_at_predicted_end,
            base_logit_at_other_end=decision.logit_at_other_end,
            decision_margin_logit=decision.decision_margin_logit,
            basal_body_row=float(bb_row),
            basal_body_col=float(bb_col),
            predicted_end_to_basal_body_px=distance_px,
        )
        if pixel_size_um is not None:
            distance_um = euclidean(d_row * pixel_size_um, d_col * pixel_size_um)
            if not math.isfinite(distance_um):
                raise ValueError("model_spacing_um must produce a finite physical distance")
            row["predicted_end_to_basal_body_um"] = distance_um
        rows.append(row)
    return rows


def panel_base_side_metrics(rows: Iterable[Mapping[str, object]]) -> dict[str, float]:
    """The panel's base-side metrics recomputed from per-cilium rows.

    Parameters
    ----------
    rows : Iterable[Mapping[str, object]]
        Rows as built or as read back; ``eligible`` and, for eligible rows,
        ``correct`` are read as a bool or the cell text ``"true"`` /
        ``"false"``.

    Returns
    -------
    dict[str, float]
        ``val_base_endpoint_side_accuracy``: correct eligible rows over
        eligible rows, ``0.0`` when no row is eligible;
        ``val_base_endpoint_side_count``: the number of eligible rows;
        ``val_base_endpoint_side_no_prediction_count``: eligible rows with a
        ``no_prediction_reason``. The same reduction the whole-image scorer
        applies.

    Raises
    ------
    ValueError
        If a read cell is neither a bool nor ``"true"`` / ``"false"``.
    """
    eligible = [row for row in rows if _as_bool(row["eligible"])]
    correct = sum(1 for row in eligible if _as_bool(row["correct"]))
    count = len(eligible)
    undecided = sum(1 for row in eligible if row["no_prediction_reason"] not in (None, ""))
    return {
        "val_base_endpoint_side_accuracy": float(correct / count) if count else 0.0,
        "val_base_endpoint_side_count": float(count),
        "val_base_endpoint_side_no_prediction_count": float(undecided),
    }


def write_base_side_records(path: str | Path, rows: Iterable[Mapping[str, object]]) -> Path:
    """Write rows as CSV with the fixed column order, replacing any file at ``path``.

    Parameters
    ----------
    path : str | Path
        Destination file; parent directories are created.
    rows : Iterable[Mapping[str, object]]
        Rows keyed by every column of :data:`BASE_SIDE_RECORD_COLUMNS`.

    Returns
    -------
    Path
        The written file.

    Raises
    ------
    KeyError
        If a row lacks a column.

    Notes
    -----
    Cells are written as: ``None`` empty, bools ``true`` / ``false``, floats by
    ``repr`` (which reads back to the same double), anything else by ``str``.
    Lines end in LF.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(BASE_SIDE_RECORD_COLUMNS)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row[column]) for column in columns])
    return path


def read_base_side_records(path: str | Path) -> list[dict[str, str]]:
    """Read a per-cilium file back as strings keyed by column.

    Parameters
    ----------
    path : str | Path
        A file written by :func:`write_base_side_records`.

    Returns
    -------
    list[dict[str, str]]
        One mapping per row; empty cells are empty strings.

    Raises
    ------
    ValueError
        If the header is not exactly :data:`BASE_SIDE_RECORD_COLUMNS` in order.
    """
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(BASE_SIDE_RECORD_COLUMNS):
            raise ValueError(
                f"{path} has columns {reader.fieldnames}, expected "
                f"{list(BASE_SIDE_RECORD_COLUMNS)}"
            )
        return list(reader)


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"expected a boolean cell, got {value!r}")
