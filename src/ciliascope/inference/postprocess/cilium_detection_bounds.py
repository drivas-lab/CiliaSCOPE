"""Apply the cilium detection bounds to a run's detections before parentage.

The bounds themselves, and why they must run before the one-cilium-per-nucleus
rule, are documented in :mod:`ciliascope.inference.postprocess.cilium_length_bounds`.
This module is the one place they are applied:
:func:`apply_cilium_length_bounds` for a conditioned cascade, whose parentage
must be renumbered with the mask, and :func:`bound_cilium_labels` (or
:func:`bound_cilium_labels_with_id_map`, which also returns the renumbering)
for a single-stage cilium model, which produces a labelling and nothing else.

Notes
-----
The length compared against the bound is the raw skeleton chord length in µm
(:func:`raw_chord_lengths_um`). It is a detection rule, not the reported
measurement: the measurement profile's own length estimator still reports
each surviving cilium's length, and the report names ``raw_chord`` so a
reader knows which quantity the bound compared against. Raw chord is what
inference can use, because no measurement profile has been chosen at the time
a prediction is produced.

A raw chord never reads under the true length of the line it traces and can
read up to :data:`~ciliascope.contracts.cilium_detection_bounds.RAW_CHORD_MAXIMUM_OVERESTIMATE`
(about 1.08) times over it, so the floor is compared to the chord as it is
and the ceiling is widened by that factor; the derivation is with the
constant.

An object whose skeleton cannot be traced has no length here and is kept. The
measurement pass records that failure in its own length status, so the object
stays visible as unmeasured rather than disappearing from the run without a
trace.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import (
    LENGTH_ESTIMATOR_RAW_CHORD,
    RAW_CHORD_MAXIMUM_OVERESTIMATE,
    CiliumLengthBounds,
    CiliumLengthBoundsReport,
)
from ciliascope.inference.conditioned_cascade_result import ConditionedCascadeResult
from ciliascope.inference.postprocess.cilium_length_bounds import drop_cilia_outside_length_bounds


@dataclass(frozen=True)
class BoundedCascade:
    """One cascade after the detection bounds, with what they removed.

    Attributes
    ----------
    cascade : ConditionedCascadeResult
        The cascade, renumbered with the mask when something was dropped,
        carrying the report in its provenance so a consumer holding only
        the cascade can still say what the bound did.
    cilium_labels : np.ndarray
        The same array the caller passed when nothing was dropped, and a
        renumbered copy when something was.
    report : CiliumLengthBoundsReport
        The span, the estimator, the dropped labels and the renumbering.
    """

    cascade: ConditionedCascadeResult
    cilium_labels: np.ndarray
    report: CiliumLengthBoundsReport


def raw_chord_lengths_um(
    cilium_labels: np.ndarray, pixel_size_um: float
) -> dict[int, float | None]:
    """Raw skeleton chord length per cilium label, in µm.

    The length is :func:`ciliascope.numerics.length.raw.length_raw_chord`
    over the path
    :func:`ciliascope.measurement.estimators.centerline.trace_skeletonize_path`
    traces through the object.

    Parameters
    ----------
    cilium_labels : np.ndarray
        2-D label image, 0 is background.
    pixel_size_um : float
        Pixel size in micrometres; finite and positive.

    Returns
    -------
    dict[int, float | None]
        Length in µm per label present. A label whose skeleton the tracer
        refuses with
        :class:`~ciliascope.measurement.estimators.centerline.CenterlineExtractionError`
        (an empty or single-pixel skeleton, a closed loop, a mask that
        thinned into several components) maps to ``None``. That is an
        unmeasurable object, not a short one, and the filter keeps it.

    Raises
    ------
    ValueError
        If ``pixel_size_um`` is not positive and finite, or
        ``cilium_labels`` is not 2-D.

    Any other exception raised while tracing or measuring a label
    propagates: taken for an unknown length, it would keep the object and
    so silently stop the ceiling from removing debris.
    """

    from scipy import ndimage

    from ciliascope.measurement.estimators import centerline
    from ciliascope.numerics.length.raw import length_raw_chord

    if not np.isfinite(pixel_size_um) or pixel_size_um <= 0:
        raise ValueError(
            f"pixel_size_um must be a positive finite value, got {pixel_size_um!r}"
        )

    instances = np.asarray(cilium_labels)
    if instances.ndim != 2:
        raise ValueError(
            f"cilium_labels must be a 2-D label image, got shape {instances.shape}"
        )
    lengths: dict[int, float | None] = {}
    # Each label is traced inside its own bounding box, padded by one
    # background pixel so the thinning sees the neighbourhood it would in
    # the full frame. Skeletonization and chord length are
    # translation-invariant, so this gives the whole-frame result at a
    # cost that scales with the object rather than with the field.
    boxes = ndimage.find_objects(instances)
    for label, box in enumerate(boxes, start=1):
        if box is None:
            continue
        window = np.pad(instances[box] == label, 1)
        try:
            traced = centerline.trace_skeletonize_path(
                window, pixel_size_um=float(pixel_size_um)
            )
        except centerline.CenterlineExtractionError:
            lengths[label] = None
            continue
        path = np.asarray(traced, dtype=np.float64)
        lengths[label] = float(length_raw_chord(path, float(pixel_size_um))["length_um"])
    return lengths


def bound_cilium_labels(
    cilium_labels: np.ndarray,
    *,
    pixel_size_um: float,
    bounds: CiliumLengthBounds,
) -> tuple[np.ndarray, CiliumLengthBoundsReport]:
    """Drop out-of-range detections from a cilium labelling with no cascade.

    See :func:`bound_cilium_labels_with_id_map`, which this calls; the
    renumbering is left out for callers with nothing keyed by cilium id.
    """

    filtered, report, _id_map = bound_cilium_labels_with_id_map(
        cilium_labels, pixel_size_um=pixel_size_um, bounds=bounds
    )
    return filtered, report


def bound_cilium_labels_with_id_map(
    cilium_labels: np.ndarray,
    *,
    pixel_size_um: float,
    bounds: CiliumLengthBounds,
) -> tuple[np.ndarray, CiliumLengthBoundsReport, dict[int, int]]:
    """Drop out-of-range detections from a cilium labelling with no cascade.

    The single-stage cilium models produce a labelling and nothing else:
    there is no parentage to renumber and no contest for the bound to run
    ahead of, because parentage for those families is decided later by
    proximity against whatever labels survive. The same rule and the same
    raw chord length still apply, so a speckle or a merged debris fibre
    never reaches a package or a measurement CSV from those families
    either.

    Parameters
    ----------
    cilium_labels : np.ndarray
        2-D cilium label image, 0 is background.
    pixel_size_um : float
        Pixel size in micrometres.
    bounds : CiliumLengthBounds
        The span to keep.

    Returns
    -------
    filtered : np.ndarray
        The filtered labelling; the array the caller passed when nothing
        was dropped.
    report : CiliumLengthBoundsReport
        The span, the estimator and the dropped labels; its ``id_map`` is
        left at the report's default.
    id_map : dict[int, int]
        Each surviving original label to its label in ``filtered``, so
        anything a run keyed by cilium id (a predicted base point) follows
        the renumbering; the identity when nothing was dropped.

    Raises
    ------
    ValueError
        From :func:`raw_chord_lengths_um` or
        :func:`~ciliascope.inference.postprocess.cilium_length_bounds.drop_cilia_outside_length_bounds`
        for an invalid pixel size, labelling or span.
    """

    lengths = raw_chord_lengths_um(cilium_labels, pixel_size_um)
    filtered, id_map, dropped_short, dropped_long = drop_cilia_outside_length_bounds(
        np.asarray(cilium_labels),
        lengths,
        minimum_length_um=bounds.minimum_length_um,
        maximum_length_um=bounds.maximum_length_um,
        length_overestimate=RAW_CHORD_MAXIMUM_OVERESTIMATE,
    )
    report = CiliumLengthBoundsReport(
        minimum_length_um=float(bounds.minimum_length_um),
        maximum_length_um=float(bounds.maximum_length_um),
        length_estimator=LENGTH_ESTIMATOR_RAW_CHORD,
        dropped_below_floor_ids=tuple(dropped_short),
        dropped_above_ceiling_ids=tuple(dropped_long),
    )
    if not dropped_short and not dropped_long:
        # The caller's array is returned as it is, so its labels stand.
        identity = {int(label): int(label) for label in id_map}
        return np.asarray(cilium_labels), report, identity
    return filtered, report, {int(original): int(new) for original, new in id_map.items()}


def apply_cilium_length_bounds(
    cascade: ConditionedCascadeResult,
    cilium_labels: np.ndarray,
    *,
    pixel_size_um: float,
    bounds: CiliumLengthBounds,
) -> BoundedCascade:
    """Drop out-of-range detections from a cascade and its label array.

    The cascade's parentage, base points, per-cilium evidence, and instance
    count are renumbered with the mask, so nothing keyed by a dropped cilium id
    survives into a package. The parent contest is *not* resolved here: it is
    resolved later by
    :meth:`~ciliascope.inference.conditioned_cascade_result.ConditionedCascadeResult.parent_links`,
    which is exactly the ordering this rule requires.

    Parameters
    ----------
    cascade : ConditionedCascadeResult
        The cascade the labels belong to.
    cilium_labels : np.ndarray
        2-D cilium label image, 0 is background.
    pixel_size_um : float
        Pixel size in micrometres.
    bounds : CiliumLengthBounds
        The span to keep.

    Returns
    -------
    BoundedCascade
        The cascade with the report stamped into its provenance, the
        labels, and the report, whose ``id_map`` holds only the labels
        whose number changed.

    Raises
    ------
    ValueError
        From :func:`raw_chord_lengths_um` or
        :func:`~ciliascope.inference.postprocess.cilium_length_bounds.drop_cilia_outside_length_bounds`
        for an invalid pixel size, labelling or span.
    """

    lengths = raw_chord_lengths_um(cilium_labels, pixel_size_um)
    filtered, id_map, dropped_short, dropped_long = drop_cilia_outside_length_bounds(
        np.asarray(cilium_labels),
        lengths,
        minimum_length_um=bounds.minimum_length_um,
        maximum_length_um=bounds.maximum_length_um,
        length_overestimate=RAW_CHORD_MAXIMUM_OVERESTIMATE,
    )
    report = CiliumLengthBoundsReport(
        minimum_length_um=float(bounds.minimum_length_um),
        maximum_length_um=float(bounds.maximum_length_um),
        length_estimator=LENGTH_ESTIMATOR_RAW_CHORD,
        dropped_below_floor_ids=tuple(dropped_short),
        dropped_above_ceiling_ids=tuple(dropped_long),
        id_map={
            int(original): int(new)
            for original, new in id_map.items()
            if int(original) != int(new)
        },
    )
    if not dropped_short and not dropped_long:
        stamped = replace(
            cascade,
            provenance=replace(cascade.provenance, cilium_length_bounds=report),
        )
        return BoundedCascade(stamped, np.asarray(cilium_labels), report)

    remapped = cascade.with_cilium_ids_remapped(id_map)
    stamped = replace(
        remapped,
        provenance=replace(remapped.provenance, cilium_length_bounds=report),
    )
    return BoundedCascade(stamped, filtered, report)


def rewrite_cascade_sidecar_under_bounds(bounded: BoundedCascade) -> None:
    """Bring the run's own sidecar into line with the bounded cascade.

    The child writes the sidecar from what its model produced, and the bound
    is applied afterwards in the parent. Left alone, the sidecar's cilium ids
    would index into a label array that does not contain them. Rewriting it
    keeps the run directory internally consistent, and nothing is lost: the
    report written into ``provenance.cilium_length_bounds`` names the original
    labels that were removed.

    The keys rewritten are ``cilium_ids``, ``parent_assignments``,
    ``base_coordinates``, ``parent_head_evidence``, ``object_counts`` and
    ``provenance.cilium_length_bounds``. The nucleus labelling, the phase
    timings, and the rest of the provenance are the child's and are left
    exactly as written. Nothing is written when the cascade has no sidecar
    file.

    Parameters
    ----------
    bounded : BoundedCascade
        The cascade after :func:`apply_cilium_length_bounds`.
    """

    from ciliascope.io.yaml_files import read_yaml, write_yaml

    path = bounded.cascade.sidecar_path
    if not path.is_file():
        return
    payload = read_yaml(path)
    cascade = bounded.cascade
    payload["cilium_ids"] = [int(value) for value in cascade.cilium_ids]
    payload["parent_assignments"] = {
        int(cilium_id): (None if parent_id is None else int(parent_id))
        for cilium_id, parent_id in cascade.parent_assignments.items()
    }
    payload["base_coordinates"] = {
        int(cilium_id): [float(coord[0]), float(coord[1])]
        for cilium_id, coord in cascade.base_coordinates.items()
    }
    payload["parent_head_evidence"] = {
        int(cilium_id): {
            "voted_row": float(evidence.voted_row),
            "voted_col": float(evidence.voted_col),
            "centroid_distance_px": (
                None
                if evidence.centroid_distance_px is None
                else float(evidence.centroid_distance_px)
            ),
            "mean_orphan_probability": float(evidence.mean_orphan_probability),
        }
        for cilium_id, evidence in cascade.parent_head_evidence.items()
    }
    payload["object_counts"] = {
        str(name): int(count) for name, count in cascade.object_counts.items()
    }
    provenance = dict(payload.get("provenance") or {})
    provenance["cilium_length_bounds"] = bounded.report.to_dict()
    payload["provenance"] = provenance
    write_yaml(path, payload)


__all__ = [
    "BoundedCascade",
    "CiliumLengthBounds",
    "CiliumLengthBoundsReport",
    "apply_cilium_length_bounds",
    "bound_cilium_labels_with_id_map",
    "bound_cilium_labels",
    "raw_chord_lengths_um",
    "rewrite_cascade_sidecar_under_bounds",
]
