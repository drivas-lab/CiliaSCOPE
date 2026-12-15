"""Shared nucleus post-processing: one 8-connected piece per label, physical
diameter-to-area filtering, and border-arc circle recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from ciliascope.contracts.validators import require_positive_float
from ciliascope.data.label_dtype import ensure_uint16_label_range
from ciliascope.data.labels import EIGHT_CONNECTIVITY
from ciliascope.numerics.curvature.circle.amle import fit_amle_circle_arc


# The typical mammalian-nucleus diameter band. Runners that need a size
# range of their own (the watershed baseline, the nucleus scheduling density
# estimate) bracket it; it is not the editable size filter below.
TYPICAL_MIN_NUCLEUS_DIAMETER_UM = 10.0
TYPICAL_MAX_NUCLEUS_DIAMETER_UM = 30.0
# Smallest nucleus kept when predictions are filtered for editing. Set below
# the typical band because real nuclei of 5.4 to 5.8 um occur in the lab
# corpus, which a 6.0 um floor excludes; 5.0 um keeps those while still
# removing debris and stray specks.
DEFAULT_MIN_NUCLEUS_DIAMETER_UM = 5.0
# A nucleus cut by the image border is recovered by fitting a circle to its
# visible boundary arc when the arc spans at least this angle. Recovery is on
# by default so a nucleus cut by the border is kept rather than dropped by the
# size floor. The 30 degree arc is the lab's working setting; no derivation
# of it is on record, so it is a default to adjust, not a calibrated value.
DEFAULT_RECOVER_EDGE_TRUNCATED = True
DEFAULT_MIN_VISIBLE_ARC_ANGLE_DEG = 30.0
# Whether the nucleus runner segments the image at its native resolution
# rather than rescaling it by the seed diameter below. Cellpose 4 has no
# diameter estimator for Cellpose-SAM: with no diameter it applies no
# rescaling at all. On by default. Native resolution is the scale nucleus
# models fine-tuned in CiliaSCOPE are trained at; the cost is speed, since
# the network sees every pixel.
DEFAULT_NUCLEUS_AUTO_DIAMETER = True
# Mid-range of the typical mammalian-nucleus diameter band
# (10-30 um), used as the seed value for runners that take a
# diameter, such as cellpose's ``diameter`` parameter, which rescales
# the input image by 30 px / diameter before the network runs. On
# one 4.94 MP confocal field with 32 nuclei, the stock cpsam weights
# on Apple Silicon MPS took 39 s at native resolution and 4.6 s at a
# 165 px diameter, with median IoU 0.98 measured against the native-
# resolution output, not against reviewed masks; no such measurement
# exists for a fine-tuned checkpoint or a dense field.
DEFAULT_NUCLEUS_DIAMETER_UM = 20.0


@dataclass(frozen=True)
class NucleusAreaFilterConfig:
    """Inclusive pixel-area bounds for nucleus filtering: positive
    ``min_nucleus_area_px`` and optional ``max_nucleus_area_px >=
    min_nucleus_area_px``.
    """

    min_nucleus_area_px: int
    max_nucleus_area_px: int | None = None

    def __post_init__(self) -> None:
        if self.min_nucleus_area_px <= 0:
            raise ValueError(
                "min_nucleus_area_px must be positive, got "
                f"{self.min_nucleus_area_px!r}"
            )
        if (
            self.max_nucleus_area_px is not None
            and self.max_nucleus_area_px < self.min_nucleus_area_px
        ):
            raise ValueError(
                "max_nucleus_area_px must be >= min_nucleus_area_px, got "
                f"{self.max_nucleus_area_px!r} < {self.min_nucleus_area_px!r}"
            )


@dataclass(frozen=True)
class NucleusRecoveryRecord:
    """Edge-truncated nucleus recovery record: ``source_label``, ``output_label``,
    ``diameter_estimated_from_arc``, ``visible_arc_angle_deg`` (deg), and
    ``fitted_diameter_um`` (µm).
    """

    source_label: int
    output_label: int
    diameter_estimated_from_arc: bool
    visible_arc_angle_deg: float
    fitted_diameter_um: float


@dataclass(frozen=True)
class NucleusPostprocessResult:
    """Filtered nucleus labels plus ``recovery_records``, ``stray_pieces_dropped``,
    ``size_filter_applied``, and ``nuclei_removed``.
    """

    labels: np.ndarray
    recovery_records: tuple[NucleusRecoveryRecord, ...] = ()
    stray_pieces_dropped: int = 0
    size_filter_applied: bool = False
    nuclei_removed: int = 0


@dataclass(frozen=True)
class OnePieceNuclei:
    """One-piece nucleus ``labels`` paired with the count ``stray_pieces_dropped``
    removed as background.
    """

    labels: np.ndarray
    stray_pieces_dropped: int = 0


def stray_pieces_dropped_sentence(count: int) -> str:
    """Format a sentence reporting ``count`` dropped stray nucleus pieces and the
    fragment percentage, or ``""`` when ``count <= 0``.
    """

    if count <= 0:
        return ""
    # Imported here for the reason given in ``nucleus_labels_one_piece_each``.
    from ciliascope.data.nucleus_component_policy import FRAGMENT_FRACTION_OF_LARGEST

    share = f"{FRAGMENT_FRACTION_OF_LARGEST:.0%}"
    if count == 1:
        return f"1 stray piece under {share} of its nucleus dropped"
    return f"{int(count)} stray pieces under {share} of their nucleus dropped"


def resolve_nucleus_area_filter_from_pixel_size(
    *,
    pixel_size_um: float,
    min_nucleus_diameter_um: float = DEFAULT_MIN_NUCLEUS_DIAMETER_UM,
    max_nucleus_diameter_um: float | None = None,
) -> NucleusAreaFilterConfig:
    """Convert diameter bounds in µm at ``pixel_size_um`` (µm/px) to pixel disk-area
    bounds ``pi * (d / (2 * pixel_size_um))**2`` (floored for min, ceiled for max,
    both >= 1 px).

    Raises ``ValueError`` or ``TypeError`` on invalid ``pixel_size_um`` or diameter
    range.
    """

    require_positive_float(pixel_size_um, "pixel_size_um")
    pixel_size = float(pixel_size_um)
    require_positive_float(min_nucleus_diameter_um, "min_nucleus_diameter_um")
    min_diameter = float(min_nucleus_diameter_um)
    min_area_px = _disk_area_px_from_diameter_um(
        diameter_um=min_diameter,
        pixel_size_um=pixel_size,
        round_kind="floor",
    )
    max_area_px = None
    if max_nucleus_diameter_um is not None:
        max_diameter = float(max_nucleus_diameter_um)
        if not np.isfinite(max_diameter) or max_diameter < min_diameter:
            raise ValueError(
                "nucleus diameter range must satisfy 0 < min <= max, got "
                f"min={min_diameter} max={max_nucleus_diameter_um!r}"
            )
        max_area_px = _disk_area_px_from_diameter_um(
            diameter_um=max_diameter,
            pixel_size_um=pixel_size,
            round_kind="ceil",
        )
    return NucleusAreaFilterConfig(
        min_nucleus_area_px=min_area_px,
        max_nucleus_area_px=max_area_px,
    )


def filter_nucleus_instances_by_area(
    labels: np.ndarray,
    *,
    config: NucleusAreaFilterConfig,
) -> np.ndarray:
    """Drop 2-D integer nucleus labels outside inclusive ``config`` pixel-area bounds
    and relabel survivors ``1..n`` in ascending order preserving dtype.

    Raises ``ValueError`` on non-2D or negative labels, or ``TypeError`` on
    non-integer dtype.
    """

    array = np.asarray(labels)
    if array.ndim != 2:
        raise ValueError(f"nucleus labels must be 2D, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"nucleus labels must be an integer array, got {array.dtype}")
    if array.size == 0:
        return np.zeros_like(array)
    if np.any(array < 0):
        raise ValueError("nucleus labels must not contain negative ids")
    positive = array[array > 0]
    if positive.size == 0:
        return np.zeros_like(array)
    label_ids, counts = np.unique(positive, return_counts=True)
    max_area = config.max_nucleus_area_px
    keep = label_ids[counts >= config.min_nucleus_area_px]
    if max_area is not None:
        kept_counts = counts[counts >= config.min_nucleus_area_px]
        keep = keep[kept_counts <= max_area]
    if keep.size == 0:
        return np.zeros_like(array)
    mapping = np.zeros(int(label_ids.max()) + 1, dtype=np.int64)
    mapping[keep] = np.arange(1, keep.size + 1, dtype=np.int64)
    return mapping[array].astype(array.dtype, copy=False)


def nucleus_labels_one_piece_each(labels: np.ndarray) -> OnePieceNuclei:
    """Split disconnected 8-connected pieces of predicted nucleus labels into separate
    labels, dropping fragments under ``FRAGMENT_FRACTION_OF_LARGEST`` (1%).

    Returns the input array unchanged if every label is already one piece, else a
    ``uint16`` copy (raising ``ValueError`` on ``uint16`` overflow) with
    ``stray_pieces_dropped``.
    """

    # Imported here because the policy module brings in the instance-edit
    # package and scikit-image with it, and the annotation state imports
    # this module for its nucleus size defaults alone.
    from ciliascope.data.nucleus_component_policy import apply_nucleus_component_policy

    array = np.asarray(labels)
    policy = apply_nucleus_component_policy(array)
    if not policy.splits and not policy.dropped:
        return OnePieceNuclei(labels=array)
    return OnePieceNuclei(
        labels=ensure_uint16_label_range(
            policy.mask, source="nucleus pieces given separate labels"
        ),
        stray_pieces_dropped=len(policy.dropped),
    )


def postprocess_nucleus_prediction_for_editing(
    labels: np.ndarray,
    *,
    pixel_size_um: float | None,
    min_nucleus_diameter_um: float = DEFAULT_MIN_NUCLEUS_DIAMETER_UM,
    max_nucleus_diameter_um: float | None = None,
    recover_edge_truncated: bool = DEFAULT_RECOVER_EDGE_TRUNCATED,
    min_visible_arc_angle_deg: float = DEFAULT_MIN_VISIBLE_ARC_ANGLE_DEG,
) -> NucleusPostprocessResult:
    """Split disconnected nuclei before diameter filtering (µm). Skip size filtering
    without calibration or when the minimum area exceeds the image.

    With edge recovery enabled, a border nucleus must pass the fitted area and
    diameter checks regardless of visible area. The AMLE circle fit requires five or
    more non-edge boundary pixels spanning the minimum visible angle.
    """

    pieces = nucleus_labels_one_piece_each(np.asarray(labels))
    result = _size_filtered_nuclei(
        pieces.labels,
        pixel_size_um=pixel_size_um,
        min_nucleus_diameter_um=min_nucleus_diameter_um,
        max_nucleus_diameter_um=max_nucleus_diameter_um,
        recover_edge_truncated=recover_edge_truncated,
        min_visible_arc_angle_deg=min_visible_arc_angle_deg,
    )
    if not pieces.stray_pieces_dropped:
        return result
    return replace(result, stray_pieces_dropped=pieces.stray_pieces_dropped)


def _size_filtered_nuclei(
    array: np.ndarray,
    *,
    pixel_size_um: float | None,
    min_nucleus_diameter_um: float,
    max_nucleus_diameter_um: float | None,
    recover_edge_truncated: bool,
    min_visible_arc_angle_deg: float,
) -> NucleusPostprocessResult:
    """Apply the nucleus size bounds, and edge recovery when asked, to one-piece labels."""

    if pixel_size_um is None:
        return NucleusPostprocessResult(labels=array.copy())
    config = resolve_nucleus_area_filter_from_pixel_size(
        pixel_size_um=float(pixel_size_um),
        min_nucleus_diameter_um=min_nucleus_diameter_um,
        max_nucleus_diameter_um=max_nucleus_diameter_um,
    )
    if config.min_nucleus_area_px > array.size:
        # A tiny crop cannot contain a whole documented-minimum nucleus
        # at this calibration; leave it unchanged instead of declaring
        # every border-truncated object false positive.
        return NucleusPostprocessResult(labels=array.copy())
    if not recover_edge_truncated:
        filtered = filter_nucleus_instances_by_area(array, config=config)
        return NucleusPostprocessResult(
            labels=filtered,
            size_filter_applied=True,
            nuclei_removed=_label_count(array) - _label_count(filtered),
        )

    min_arc = float(min_visible_arc_angle_deg)
    if not np.isfinite(min_arc) or min_arc <= 0.0 or min_arc > 360.0:
        raise ValueError(
            "min_visible_arc_angle_deg must be finite and in (0, 360], got "
            f"{min_visible_arc_angle_deg!r}"
        )

    label_ids, counts = _validated_positive_labels(array)
    if label_ids.size == 0:
        return NucleusPostprocessResult(labels=np.zeros_like(array), size_filter_applied=True)

    keep_labels: list[int] = []
    recovery_by_source: dict[int, tuple[float, float]] = {}
    for label_id, visible_area_px in zip(label_ids, counts, strict=True):
        source_label = int(label_id)
        source_mask = array == source_label
        if _touches_image_edge(source_mask):
            recovery = _recover_edge_truncated_label(
                array,
                source_label=source_label,
                pixel_size_um=float(pixel_size_um),
                config=config,
                min_nucleus_diameter_um=float(min_nucleus_diameter_um),
                max_nucleus_diameter_um=(
                    None
                    if max_nucleus_diameter_um is None
                    else float(max_nucleus_diameter_um)
                ),
                min_visible_arc_angle_deg=min_arc,
            )
            if recovery is None:
                continue
            keep_labels.append(source_label)
            recovery_by_source[source_label] = recovery
            continue
        if _visible_area_passes_filter(int(visible_area_px), config):
            keep_labels.append(source_label)
            continue

    nuclei_removed = int(label_ids.size) - len(keep_labels)
    if not keep_labels:
        return NucleusPostprocessResult(
            labels=np.zeros_like(array),
            size_filter_applied=True,
            nuclei_removed=nuclei_removed,
        )
    mapping = np.zeros(int(label_ids.max()) + 1, dtype=np.int64)
    records: list[NucleusRecoveryRecord] = []
    for output_label, source_label in enumerate(keep_labels, start=1):
        mapping[source_label] = output_label
        if source_label in recovery_by_source:
            visible_arc_angle_deg, fitted_diameter_um = recovery_by_source[source_label]
            records.append(
                NucleusRecoveryRecord(
                    source_label=source_label,
                    output_label=output_label,
                    diameter_estimated_from_arc=True,
                    visible_arc_angle_deg=visible_arc_angle_deg,
                    fitted_diameter_um=fitted_diameter_um,
                )
            )
    return NucleusPostprocessResult(
        labels=mapping[array].astype(array.dtype, copy=False),
        recovery_records=tuple(records),
        size_filter_applied=True,
        nuclei_removed=nuclei_removed,
    )


def _label_count(array: np.ndarray) -> int:
    return int(np.unique(array[array > 0]).size)


def _validated_positive_labels(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if array.ndim != 2:
        raise ValueError(f"nucleus labels must be 2D, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"nucleus labels must be an integer array, got {array.dtype}")
    if array.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    if np.any(array < 0):
        raise ValueError("nucleus labels must not contain negative ids")
    positive = array[array > 0]
    if positive.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.unique(positive, return_counts=True)


def _visible_area_passes_filter(
    visible_area_px: int,
    config: NucleusAreaFilterConfig,
) -> bool:
    if visible_area_px < config.min_nucleus_area_px:
        return False
    return not (
        config.max_nucleus_area_px is not None
        and visible_area_px > config.max_nucleus_area_px
    )


def _recover_edge_truncated_label(
    labels: np.ndarray,
    *,
    source_label: int,
    pixel_size_um: float,
    config: NucleusAreaFilterConfig,
    min_nucleus_diameter_um: float,
    max_nucleus_diameter_um: float | None,
    min_visible_arc_angle_deg: float,
) -> tuple[float, float] | None:
    mask = labels == source_label
    if not _touches_image_edge(mask):
        return None
    points = _visible_non_edge_boundary_points(mask)
    if points.shape[0] < 5:
        return None
    try:
        fit = fit_amle_circle_arc(
            points,
            min_visible_arc_angle_deg=min_visible_arc_angle_deg,
        )
    except ValueError:
        return None
    radius_px = float(fit["radius_px"])
    fitted_area_px = float(np.pi * radius_px**2)
    if fitted_area_px < float(config.min_nucleus_area_px):
        return None
    if (
        config.max_nucleus_area_px is not None
        and fitted_area_px > float(config.max_nucleus_area_px)
    ):
        return None
    fitted_diameter_um = 2.0 * radius_px * pixel_size_um
    if fitted_diameter_um < min_nucleus_diameter_um:
        return None
    if max_nucleus_diameter_um is not None and fitted_diameter_um > max_nucleus_diameter_um:
        return None
    return float(fit["visible_arc_angle_deg"]), fitted_diameter_um


def _touches_image_edge(mask: np.ndarray) -> bool:
    return bool(
        np.any(mask[0, :])
        or np.any(mask[-1, :])
        or np.any(mask[:, 0])
        or np.any(mask[:, -1])
    )


def _visible_non_edge_boundary_points(mask: np.ndarray) -> np.ndarray:
    eroded = ndimage.binary_erosion(
        mask,
        structure=EIGHT_CONNECTIVITY,
        border_value=0,
    )
    boundary = mask & ~eroded
    boundary[0, :] = False
    boundary[-1, :] = False
    boundary[:, 0] = False
    boundary[:, -1] = False
    rows, cols = np.nonzero(boundary)
    return np.column_stack((cols.astype(float), rows.astype(float)))


def _disk_area_px_from_diameter_um(
    *,
    diameter_um: float,
    pixel_size_um: float,
    round_kind: str,
) -> int:
    radius_px = diameter_um / (2.0 * pixel_size_um)
    area = np.pi * radius_px ** 2
    if round_kind == "floor":
        return max(1, int(np.floor(area)))
    if round_kind == "ceil":
        return max(1, int(np.ceil(area)))
    raise ValueError(f"unknown round_kind {round_kind!r}")


__all__ = [
    "DEFAULT_MIN_NUCLEUS_DIAMETER_UM",
    "DEFAULT_MIN_VISIBLE_ARC_ANGLE_DEG",
    "DEFAULT_NUCLEUS_AUTO_DIAMETER",
    "DEFAULT_NUCLEUS_DIAMETER_UM",
    "DEFAULT_RECOVER_EDGE_TRUNCATED",
    "TYPICAL_MAX_NUCLEUS_DIAMETER_UM",
    "TYPICAL_MIN_NUCLEUS_DIAMETER_UM",
    "NucleusAreaFilterConfig",
    "NucleusPostprocessResult",
    "NucleusRecoveryRecord",
    "filter_nucleus_instances_by_area",
    "OnePieceNuclei",
    "nucleus_labels_one_piece_each",
    "stray_pieces_dropped_sentence",
    "postprocess_nucleus_prediction_for_editing",
    "resolve_nucleus_area_filter_from_pixel_size",
]
