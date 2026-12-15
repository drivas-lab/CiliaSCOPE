"""Re-derive multi-head auxiliary targets from transformed masks and base points.

The auxiliary heads learn geometric quantities: an endpoint-side base label and
a nucleus signed-distance field. Those targets are instance fields (which
centreline endpoint is a cilium's base depends on the cilium's own mask and its
base evidence point), so transforming a precomputed target as if it were an
image could pair an endpoint with the wrong evidence. The masks and the base
evidence are transformed instead, and every target is re-derived from the
transformed masks.

The ``transform`` argument accepts only dihedral transforms. When the nnU-Net
loader also rotates or scales a patch continuously, it resamples labels by
nearest neighbour, transforms the base points and divides the pixel size by
the scale factor. It passes those inputs with ``transform="identity"`` so the
geometry is applied only once.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

import numpy as np

from ciliascope.training.objectives.base_orientation_target import (
    BaseEvidencePoint,
    build_endpoint_side_target,
)
from ciliascope.training.objectives.dihedral import (
    DIHEDRAL_TRANSFORMS,
    apply_dihedral_2d,
    transform_point,
)
from ciliascope.training.objectives.head_targets import nucleus_signed_distance


def apply_dihedral_mask(mask_hw: np.ndarray, transform: str) -> np.ndarray:
    """Apply a dihedral transform to an ``(H, W)`` integer label map.

    Parameters
    ----------
    mask_hw : np.ndarray
        Integer labels indexed by row and column.
    transform : str
        Transform name accepted by
        :func:`ciliascope.training.objectives.dihedral.apply_dihedral_2d`.

    Returns
    -------
    np.ndarray
        C-contiguous labels with the spatial axes exchanged for transforms
        that swap rows and columns.
    """
    return apply_dihedral_2d(np.asarray(mask_hw), transform)


def transform_base_points(
    base_points: Iterable[BaseEvidencePoint],
    transform: str,
    height: int,
    width: int,
) -> list[BaseEvidencePoint]:
    """Map each base evidence point into the transformed frame.

    Parameters
    ----------
    base_points : Iterable[BaseEvidencePoint]
        Evidence points in the untransformed frame.
    transform : str
        One of :data:`ciliascope.training.objectives.dihedral.DIHEDRAL_TRANSFORMS`.
    height, width : int
        Mask dimensions before the transform.

    Returns
    -------
    list[BaseEvidencePoint]
        New points in input order. Only ``row_px``/``col_px`` move, by
        :func:`ciliascope.training.objectives.dihedral.transform_point` (the
        same flip or rotation that moves the masks); ``cilium_id`` and
        ``source`` pass through unchanged.

    Raises
    ------
    ValueError
        If ``transform`` is unknown.
    """
    moved: list[BaseEvidencePoint] = []
    for point in base_points:
        row, col = transform_point(point.row_px, point.col_px, transform, height, width)
        moved.append(
            BaseEvidencePoint(
                cilium_id=point.cilium_id,
                row_px=row,
                col_px=col,
                source=point.source,
            )
        )
    return moved


def _one_base_point_per_cilium(
    base_points: Sequence[BaseEvidencePoint],
) -> list[BaseEvidencePoint]:
    """Collapse base evidence to at most one point per cilium, keeping the first.

    The reason is in the Notes of :func:`rederive_aux_targets`.
    """
    seen: set[int] = set()
    kept: list[BaseEvidencePoint] = []
    for point in base_points:
        if point.cilium_id in seen:
            continue
        seen.add(point.cilium_id)
        kept.append(point)
    return kept


def rederive_aux_targets(
    *,
    cilium_instances: np.ndarray,
    nucleus_instances: np.ndarray | None,
    base_points: Sequence[BaseEvidencePoint],
    transform: str,
    pixel_size_um: float,
    excluded_cilium_ids: Collection[int] = (),
    compute_nucleus_distance: bool = True,
) -> dict[str, object]:
    """Transform the masks and base evidence, then re-derive every auxiliary target.

    Parameters
    ----------
    cilium_instances : np.ndarray
        2-D ``(H, W)`` cilium label map.
    nucleus_instances : np.ndarray | None
        Nucleus label map on the same grid; may be ``None`` only when
        ``compute_nucleus_distance`` is false.
    base_points : Sequence[BaseEvidencePoint]
        Base evidence in the untransformed frame. Only the first point per
        cilium id is used (see Notes).
    transform : str
        One of :data:`ciliascope.training.objectives.dihedral.DIHEDRAL_TRANSFORMS`.
    pixel_size_um : float
        Pixel size of the grid the masks lie on, in micrometres; the
        endpoint-side target traces each cilium's centre line at it. A
        dihedral transform permutes or flips the axes of a grid whose rows
        and columns are equally spaced, so it leaves this pixel size
        unchanged.
    excluded_cilium_ids : Collection[int]
        Cilia truncated by a crop boundary; they are left unsupervised so an
        artificial crop-edge endpoint is never trained on.
    compute_nucleus_distance : bool
        When false, the distance transform is skipped and the nucleus
        distance is an all-zero map with ``nucleus_distance_valid=False``.

    Returns
    -------
    dict[str, object]
        All arrays in the transformed frame:

        - ``"seg"``: ``int64`` binary cilium mask (``cilium_instances > 0``);
        - ``"base_endpoint_candidates"``, ``"base_endpoint_target"``,
          ``"base_endpoint_valid"``: boolean maps from
          :func:`~ciliascope.training.objectives.base_orientation_target.build_endpoint_side_target`;
        - ``"nucleus_distance"``: ``float32`` signed distance in pixels from
          :func:`~ciliascope.training.objectives.head_targets.nucleus_signed_distance`;
        - ``"nucleus_distance_valid"``: ``bool``, true when the transformed
          nucleus map has any foreground and the distance was computed;
        - ``"cilium_instances"``, ``"nucleus_instances"``: C-contiguous
          ``int32`` label maps (nucleus all zero when none was given);
        - ``"base_endpoint_evidence"``: evidence ``(row, col)`` per
          supervised cilium id;
        - ``"base_endpoint_skipped"``: skip reason per cilium id.

    Raises
    ------
    ValueError
        If ``transform`` is unknown, ``cilium_instances`` is not 2-D, or
        ``nucleus_instances`` is ``None`` while ``compute_nucleus_distance``
        is true.

    Notes
    -----
    Base evidence collapses to the first point per cilium in input order
    before the transform. A cilium has a single base by biology; two
    redundant points that resolved to opposite endpoints would otherwise mark
    both as the base and halt the run. A conflicting annotation therefore
    yields one deterministic base instead of a mid-run failure; resolving the
    conflict belongs to annotation review.
    """
    if transform not in DIHEDRAL_TRANSFORMS:
        raise ValueError(
            f"unknown transform {transform!r}; expected one of {DIHEDRAL_TRANSFORMS}"
        )
    cilium = np.asarray(cilium_instances)
    if cilium.ndim != 2:
        raise ValueError(f"cilium_instances must be 2-D, got shape {cilium.shape}")
    height, width = cilium.shape

    cilium_t = apply_dihedral_mask(cilium, transform)
    base_points_t = transform_base_points(
        _one_base_point_per_cilium(base_points), transform, height, width
    )

    endpoint = build_endpoint_side_target(
        cilium_t,
        tuple(base_points_t),
        pixel_size_um=pixel_size_um,
        excluded_cilium_ids=excluded_cilium_ids,
    )
    if compute_nucleus_distance:
        if nucleus_instances is None:
            raise ValueError("nucleus_instances is required when compute_nucleus_distance=True")
        nucleus_t = apply_dihedral_mask(nucleus_instances, transform)
        nucleus_distance = nucleus_signed_distance(nucleus_t)
        nucleus_distance_valid = bool(np.any(nucleus_t > 0))
    else:
        nucleus_t = (
            apply_dihedral_mask(nucleus_instances, transform)
            if nucleus_instances is not None
            else np.zeros(cilium_t.shape, dtype=np.int32)
        )
        nucleus_distance = np.zeros(cilium_t.shape, dtype=np.float32)
        nucleus_distance_valid = False

    return {
        "seg": (cilium_t > 0).astype(np.int64),
        "base_endpoint_candidates": endpoint.candidates,
        "base_endpoint_target": endpoint.target,
        "base_endpoint_valid": endpoint.valid,
        "nucleus_distance": nucleus_distance,
        "nucleus_distance_valid": nucleus_distance_valid,
        "cilium_instances": np.ascontiguousarray(cilium_t.astype(np.int32)),
        "nucleus_instances": np.ascontiguousarray(nucleus_t.astype(np.int32)),
        "base_endpoint_evidence": dict(endpoint.evidence_by_cilium),
        "base_endpoint_skipped": dict(endpoint.skipped_by_cilium),
    }
