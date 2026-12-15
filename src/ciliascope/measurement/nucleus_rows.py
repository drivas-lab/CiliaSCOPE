"""Per-nucleus CSV row assembly and field-level nucleus counts.

Flattens per-nucleus geometry, local neighbour counts, edge-arc fits, DAPI scalars,
and ciliation into rows, and applies ``minimum_nucleus_diameter_um`` and
``excluded_edges`` to compute field-level counts and confluence numerators.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np

import ciliascope
from ciliascope.contracts.measurement_output import (
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    NucleusDapiSource,
    NucleusRuntimeInput,
    ObjectEdgeContact,
)
from ciliascope.contracts.measurement_profile import (
    BELOW_MINIMUM_NUCLEUS_DIAMETER_REASON,
    EXCLUDED_BY_COLUMN,
    FieldAggregatorSettings,
    LocalNucleusDensitySettings,
    edge_exclusion_reasons,
)
from ciliascope.contracts.sample_package import (
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    arc_fit_records_still_describing,
)
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import EIGHT_CONNECTIVITY, label_ids
from ciliascope.data.label_geometry import bbox_mask_centroids
from ciliascope.measurement._row_helpers import python_scalar
from ciliascope.measurement.ciliation_rule import NucleusCiliation
from ciliascope.measurement.payload_validation import (
    _validate_nucleus_mask,
    _validate_parent_link_source_parent_pair,
    _validate_timestamp_utc,
)
from ciliascope.numerics.nucleus.dapi import compute_nucleus_dapi_scalars
from ciliascope.numerics.nucleus.edge_arc import measure_nucleus_edge_arc
from ciliascope.numerics.nucleus.geometry import (
    local_nucleus_counts,
    local_nucleus_counts_from_masks,
    mean_nearest_neighbour_nucleus_distance,
    mean_nearest_neighbour_nucleus_distance_from_object_crops,
    nuclei_density,
    nucleus_object_features,
    nucleus_object_features_from_masks,
)
from ciliascope.numerics.nucleus.spatial_edge import local_count_border_verdicts


def _validate_parent_links_against_measured_objects(
    payload: SamplePayload,
    *,
    cilium_ids: tuple[int, ...],
    nucleus_labels: tuple[int, ...],
) -> None:
    """Refuse a parent link naming a cilium or nucleus the run does not measure."""

    cilium_id_set = set(cilium_ids)
    nucleus_label_set = set(nucleus_labels)
    linked_cilia = {link.cilium_id for link in payload.package.parent_links}
    stale_cilia = sorted(linked_cilia - cilium_id_set)
    if stale_cilia:
        raise ValueError(
            f"parent link references cilium_id {stale_cilia[0]}, "
            "but that id is absent from the measured cilium records"
        )
    for link in payload.package.parent_links:
        _validate_parent_link_source_parent_pair(link)
        if link.parent_nucleus_id is None:
            continue
        if int(link.parent_nucleus_id) not in nucleus_label_set:
            raise ValueError(
                f"parent link for cilium_id {link.cilium_id} references parent "
                f"nucleus label {link.parent_nucleus_id}, but that label is "
                "absent from the measured nucleus instance mask"
            )


def _nucleus_ciliation_fields(
    ciliation: NucleusCiliation | None,
    nucleus_id: int,
) -> dict[str, object]:
    if ciliation is None:
        return {
            "linked_cilium_count": None,
            "has_linked_cilium": None,
            "parent_links_complete": None,
            "ciliation_state": None,
        }
    linked_count = ciliation.linked_cilium_count(nucleus_id)
    return {
        "linked_cilium_count": linked_count,
        "has_linked_cilium": linked_count > 0,
        "parent_links_complete": ciliation.parent_links_complete,
        "ciliation_state": ciliation.state(nucleus_id),
    }


def _parent_integrated_dapi_by_nucleus(
    per_nucleus_rows: Iterable[Mapping[str, object]],
) -> dict[int, float]:
    values: dict[int, float] = {}
    for row in per_nucleus_rows:
        raw_value = row.get("integrated_dapi_au")
        if raw_value is None:
            continue
        values[int(row["nucleus_id"])] = float(raw_value)
    return values


def row_from_nucleus_runtime_input(
    *,
    payload: SamplePayload,
    runtime_input: NucleusRuntimeInput,
    feature: Mapping[str, object],
    nucleus_label_mask_sha256: str,
    nucleus_label_mask_source: str,
    local_density_count: int | None,
    local_density_border_eligible: bool | None,
    local_nucleus_density: LocalNucleusDensitySettings,
    nucleus_dapi_source: NucleusDapiSource,
    edge_arc: Mapping[str, object] | None,
    timestamp_utc: str,
    ciliation: NucleusCiliation | None,
    field_aggregator: FieldAggregatorSettings = FieldAggregatorSettings(),
) -> dict[str, object]:
    """Build one ``per_nucleus.csv`` row from geometry, edge-arc, DAPI, and ciliation
    inputs.

    Marks ``excluded_by`` for excluded image edges unless rescued by
    :func:`nucleus_rescued_at_edge`. Leaves ciliation columns ``None`` when
    ``ciliation`` is ``None`` (nucleus-only runs).
    """

    dapi_values = _nucleus_dapi_values(
        nucleus_dapi_source,
        runtime_input.nucleus_mask,
    )
    return {
        "sample_id": payload.package.sample_id,
        "nucleus_id": runtime_input.nucleus_id,
        "annotator": payload.package.annotator,
        "slide_id": payload.package.slide_id,
        "pixel_size_um": payload.package.pixel_size_um,
        "pixel_size_um_source": payload.package.pixel_size_um_source,
        "image_sha256": payload.package.image_sha256,
        "mask_sha256": payload.package.mask_sha256,
        "primary_mask_schema": payload.package.mask_schema,
        "primary_mask_sha256": payload.package.mask_sha256,
        "nucleus_label_mask_sha256": nucleus_label_mask_sha256,
        "nucleus_label_mask_source": nucleus_label_mask_source,
        "nucleus_geometry_mask_sha256": runtime_input.nucleus_geometry_mask_sha256,
        "nucleus_geometry_mask_source": runtime_input.nucleus_geometry_mask_source,
        "nucleus_measurement_contract_id": NUCLEUS_MEASUREMENT_CONTRACT_ID,
        "nucleus_measurement_contract_version": (NUCLEUS_MEASUREMENT_CONTRACT_VERSION),
        "tool_version": ciliascope.provenance_version,
        "timestamp_utc": _validate_timestamp_utc(
            timestamp_utc,
            field_name="timestamp_utc",
        ),
        "nucleus_visible_area_px": feature["visible_area_px"],
        "nucleus_visible_area_um2": feature["visible_area_um2"],
        "nucleus_axis_major_length_um": feature["axis_major_length_um"],
        "nucleus_axis_minor_length_um": feature["axis_minor_length_um"],
        "nucleus_eccentricity": feature["eccentricity"],
        "nucleus_solidity": feature["solidity"],
        "nucleus_centroid_row_px": feature["centroid_row_px"],
        "nucleus_centroid_col_px": feature["centroid_col_px"],
        "nucleus_centroid_boundary_distance_um": (
            feature["centroid_boundary_distance_um"]
        ),
        # Reported as measured on the imaged field.  Neighbours outside the
        # frame are unobserved, so this reads high near the boundary; the
        # edge-corrected field estimate lives in the per-field summary, which
        # consumes this column together with the centroid boundary distance.
        "nucleus_nearest_neighbour_distance_um": (
            feature["nearest_neighbour_distance_um"]
        ),
        "local_nucleus_count_within_radius": local_density_count,
        "local_nucleus_count_radius_um": (
            local_nucleus_density.radius_um if local_nucleus_density.enabled else None
        ),
        "local_nucleus_count_distance_mode": (
            local_nucleus_density.distance_mode
            if local_nucleus_density.enabled
            else None
        ),
        "local_nucleus_count_include_self": (
            local_nucleus_density.include_self
            if local_nucleus_density.enabled
            else None
        ),
        "local_nucleus_count_border_eligible": local_density_border_eligible,
        "nucleus_touches_image_edge": feature["touches_image_edge"],
        "nucleus_touches_top_edge": feature["touches_top_edge"],
        "nucleus_touches_bottom_edge": feature["touches_bottom_edge"],
        "nucleus_touches_left_edge": feature["touches_left_edge"],
        "nucleus_touches_right_edge": feature["touches_right_edge"],
        EXCLUDED_BY_COLUMN: (
            None
            if nucleus_rescued_at_edge(field_aggregator, edge_arc)
            else edge_exclusion_reasons(
                {
                    "top": feature["touches_top_edge"],
                    "bottom": feature["touches_bottom_edge"],
                    "left": feature["touches_left_edge"],
                    "right": feature["touches_right_edge"],
                },
                field_aggregator.excluded_edges,
            )
        ),
        **_edge_arc_row_fields(edge_arc),
        "nucleus_dapi_status": dapi_values["nucleus_dapi_status"],
        "nucleus_dapi_error": dapi_values["nucleus_dapi_error"],
        "nucleus_dapi_channel_index": dapi_values["nucleus_dapi_channel_index"],
        "nucleus_dapi_channel_marker_id": dapi_values["nucleus_dapi_channel_marker_id"],
        "integrated_dapi_au": dapi_values["integrated_dapi_au"],
        "nucleus_mean_dapi_au": dapi_values["nucleus_mean_dapi_au"],
        "dapi_cv_within_nucleus": dapi_values["dapi_cv_within_nucleus"],
        **_nucleus_ciliation_fields(ciliation, runtime_input.nucleus_id),
    }


def _mark_nuclei_the_field_does_not_count(
    per_nucleus_rows: Iterable[dict[str, object]],
    counted_nucleus_ids: Iterable[int] | None,
) -> tuple[dict[str, object], ...]:
    """Stamp ``BELOW_MINIMUM_NUCLEUS_DIAMETER_REASON`` on uncounted rows lacking an edge
    exclusion.

    Reconciles per-nucleus ``excluded_by`` with the field denominator
    ``counted_nucleus_ids``. Returns rows unchanged when ``counted_nucleus_ids`` is
    ``None``. Raises ``ValueError`` if a counted nucleus carries an exclusion.
    """

    rows = tuple(per_nucleus_rows)
    if counted_nucleus_ids is None:
        return rows
    counted = {int(nucleus_id) for nucleus_id in counted_nucleus_ids}
    for row in rows:
        nucleus_id = int(row["nucleus_id"])
        excluded_by = row.get(EXCLUDED_BY_COLUMN)
        if nucleus_id in counted:
            if excluded_by:
                raise ValueError(
                    f"nucleus {nucleus_id} is counted by the field but its row is "
                    f"excluded by {excluded_by!r}"
                )
            continue
        if not excluded_by:
            row[EXCLUDED_BY_COLUMN] = BELOW_MINIMUM_NUCLEUS_DIAMETER_REASON
    return rows


def _nucleus_rows_for_payload(
    payload: SamplePayload,
    *,
    runtime_inputs: Iterable[NucleusRuntimeInput],
    include_primary_nucleus: bool,
    local_nucleus_density: LocalNucleusDensitySettings,
    nucleus_dapi_source: NucleusDapiSource,
    timestamp_utc: str,
    ciliation: NucleusCiliation | None,
    field_aggregator: FieldAggregatorSettings = FieldAggregatorSettings(),
) -> Iterable[dict[str, object]]:
    feature_by_label = _nucleus_feature_map(
        payload,
        include_primary_nucleus=include_primary_nucleus,
    )
    if not feature_by_label:
        return
    mask_sha256, mask_source = _nucleus_measurement_mask_metadata(
        payload,
        include_primary_nucleus=include_primary_nucleus,
    )
    local_density_counts = _local_nucleus_density_counts_for_payload(
        payload,
        include_primary_nucleus=include_primary_nucleus,
        settings=local_nucleus_density,
    )
    local_density_border_eligibility = _local_nucleus_count_border_eligibility(
        feature_by_label,
        counts=local_density_counts,
        settings=local_nucleus_density,
    )
    edge_arc_by_label = _nucleus_edge_arc_map(
        payload,
        include_primary_nucleus=include_primary_nucleus,
    )
    for runtime_input in runtime_inputs:
        feature = feature_by_label.get(runtime_input.nucleus_id)
        if feature is None:
            raise ValueError(
                f"nucleus feature output omitted nucleus label {runtime_input.nucleus_id}"
            )
        yield row_from_nucleus_runtime_input(
            payload=payload,
            runtime_input=runtime_input,
            feature=feature,
            nucleus_label_mask_sha256=mask_sha256,
            nucleus_label_mask_source=mask_source,
            local_density_count=local_density_counts.get(runtime_input.nucleus_id),
            local_density_border_eligible=local_density_border_eligibility.get(
                runtime_input.nucleus_id
            ),
            local_nucleus_density=local_nucleus_density,
            nucleus_dapi_source=nucleus_dapi_source,
            edge_arc=edge_arc_by_label.get(runtime_input.nucleus_id),
            timestamp_utc=timestamp_utc,
            ciliation=ciliation,
            field_aggregator=field_aggregator,
        )


def _local_nucleus_count_border_eligibility(
    feature_by_label: Mapping[int, Mapping[str, object]],
    *,
    counts: Mapping[int, int],
    settings: LocalNucleusDensitySettings,
) -> dict[int, bool]:
    """Return per-nucleus border eligibility for fixed-radius local neighbour counts.

    A nucleus is eligible when its centroid lies at least ``settings.radius_um`` µm
    from the image border, avoiding truncated counting discs. Returns ``{}`` when
    disabled or ``counts`` is empty. Raises ``ValueError`` if any label lacks
    geometry.
    """

    if not settings.enabled or not counts:
        return {}
    labels = sorted(counts)
    missing = [label for label in labels if label not in feature_by_label]
    if missing:
        raise ValueError(
            "nucleus geometry is unavailable for local-count labels "
            f"{missing}, so their distance to the image border is unknown"
        )
    verdicts = local_count_border_verdicts(
        np.asarray(labels, dtype=np.int64),
        np.asarray([counts[label] for label in labels], dtype=np.int64),
        np.asarray(
            [
                feature_by_label[label]["centroid_boundary_distance_um"]
                for label in labels
            ],
            dtype=np.float64,
        ),
        settings.radius_um,
    )
    return {
        int(verdict["label"]): bool(verdict["border_eligible"]) for verdict in verdicts
    }


def _local_nucleus_density_counts_for_payload(
    payload: SamplePayload,
    *,
    include_primary_nucleus: bool,
    settings: LocalNucleusDensitySettings,
) -> dict[int, int]:
    if not settings.enabled:
        return {}
    object_masks = _nucleus_object_masks_for_measurement(payload)
    if object_masks is not None:
        nucleus_ids = np.asarray(sorted(object_masks), dtype=np.int64)
        # local_nucleus_counts_from_masks consumes a stack of
        # canvas-shape bool masks. Inflate one mask at a time on the way
        # into the stack so only the inflated stack lives at peak; the
        # stored BBoxMask values remain bbox-local.
        mask_stack = np.stack(
            [
                object_masks[int(nucleus_id)].to_full_canvas()
                for nucleus_id in nucleus_ids
            ],
            axis=0,
        )
        counts = local_nucleus_counts_from_masks(
            nucleus_ids,
            np.ascontiguousarray(mask_stack, dtype=np.bool_),
            payload.package.pixel_size_um,
            settings.radius_um,
            settings.distance_mode,
            settings.include_self,
        )
    else:
        nucleus_label_mask = _nucleus_measurement_mask(
            payload,
            include_primary_nucleus=include_primary_nucleus,
        )
        if nucleus_label_mask is None:
            return {}
        counts = local_nucleus_counts(
            np.asarray(nucleus_label_mask, dtype=np.int64),
            payload.package.pixel_size_um,
            settings.radius_um,
            settings.distance_mode,
            settings.include_self,
        )
    return {int(label): int(count) for label, count in counts.items()}


def _nucleus_dapi_values(
    source: NucleusDapiSource,
    nucleus_mask: np.ndarray,
) -> dict[str, object]:
    base: dict[str, object] = {
        "nucleus_dapi_status": source.status,
        "nucleus_dapi_error": source.error,
        "nucleus_dapi_channel_index": source.channel_index,
        "nucleus_dapi_channel_marker_id": source.channel_marker_id,
        "integrated_dapi_au": None,
        "nucleus_mean_dapi_au": None,
        "dapi_cv_within_nucleus": None,
    }
    if source.status != "ok":
        return base
    if source.image is None:
        return {
            **base,
            "nucleus_dapi_status": "failed_input",
            "nucleus_dapi_error": "DAPI source image is absent despite ok source status",
        }
    try:
        scalars = compute_nucleus_dapi_scalars(
            np.asarray(source.image, dtype=np.float64),
            np.asarray(nucleus_mask, dtype=np.bool_),
        )
    except ValueError as exc:
        return {
            **base,
            "nucleus_dapi_status": "failed_computation",
            "nucleus_dapi_error": str(exc),
        }
    return {
        **base,
        "integrated_dapi_au": python_scalar(scalars["integrated_dapi_au"]),
        "nucleus_mean_dapi_au": python_scalar(scalars["nucleus_mean_dapi_au"]),
        "dapi_cv_within_nucleus": python_scalar(scalars["dapi_cv_within_nucleus"]),
    }


def _nucleus_feature_map(
    payload: SamplePayload,
    *,
    include_primary_nucleus: bool,
) -> dict[int, Mapping[str, object]]:
    object_masks = _nucleus_object_masks_for_measurement(payload)
    if object_masks is not None:
        nucleus_ids = np.asarray(sorted(object_masks), dtype=np.int64)
        # nucleus_object_features_from_masks consumes a stack of
        # canvas-shape bool masks. Inflate one mask at a time on the way
        # into the stack so only the inflated stack lives at peak; the
        # stored BBoxMask values remain bbox-local.
        mask_stack = np.stack(
            [
                object_masks[int(nucleus_id)].to_full_canvas()
                for nucleus_id in nucleus_ids
            ],
            axis=0,
        )
        features = nucleus_object_features_from_masks(
            nucleus_ids,
            np.ascontiguousarray(mask_stack, dtype=np.bool_),
            payload.package.pixel_size_um,
        )
        return {int(feature["label"]): feature for feature in features}
    nucleus_label_mask = _nucleus_measurement_mask(
        payload,
        include_primary_nucleus=include_primary_nucleus,
    )
    if nucleus_label_mask is None:
        return {}
    features = nucleus_object_features(
        np.asarray(nucleus_label_mask, dtype=np.int64),
        payload.package.pixel_size_um,
    )
    return {int(feature["label"]): feature for feature in features}


# Per-nucleus CSV column -> the ``measure_nucleus_edge_arc`` dict key it carries.
_EDGE_ARC_ROW_FIELDS = {
    "nucleus_edge_arc_status": "status",
    "nucleus_visible_arc_angle_deg": "visible_arc_angle_deg",
    "nucleus_visible_arc_fraction": "visible_arc_fraction",
    "nucleus_fitted_radius_px": "fitted_radius_px",
    "nucleus_fitted_diameter_um": "fitted_diameter_um",
}


def _nucleus_edge_arc(mask: np.ndarray, pixel_size_um: float) -> Mapping[str, object]:
    """Fit the visible circular arc of one full-canvas boolean nucleus mask at
    ``pixel_size_um`` µm/px.

    Requires full-canvas coordinates (not a tight crop) so image-border contact is
    detected accurately.
    """

    return measure_nucleus_edge_arc(
        np.ascontiguousarray(mask, dtype=np.bool_),
        pixel_size_um,
    )


def _nucleus_edge_arc_map(
    payload: SamplePayload,
    *,
    include_primary_nucleus: bool,
) -> dict[int, Mapping[str, object]]:
    """Visible-boundary arc fit per nucleus label, keyed like the feature map.

    Follows the same object-mask / instance-raster branching as
    ``_nucleus_feature_map`` so the emitted per-nucleus arc row aligns
    label-for-label with the other nucleus geometry columns.
    """

    pixel_size_um = payload.package.pixel_size_um
    object_masks = _nucleus_object_masks_for_measurement(payload)
    if object_masks is not None:
        return {
            int(nucleus_id): _nucleus_edge_arc(bbox.to_full_canvas(), pixel_size_um)
            for nucleus_id, bbox in object_masks.items()
        }
    nucleus_label_mask = _nucleus_measurement_mask(
        payload,
        include_primary_nucleus=include_primary_nucleus,
    )
    if nucleus_label_mask is None:
        return {}
    array = np.asarray(nucleus_label_mask)
    return {
        int(label): _nucleus_edge_arc(array == label, pixel_size_um)
        for label in label_ids(array)
    }


def _edge_arc_row_fields(edge_arc: Mapping[str, object] | None) -> dict[str, object]:
    """Map one nucleus's arc fit onto its CSV columns, or empty columns."""

    if edge_arc is None:
        return {column: None for column in _EDGE_ARC_ROW_FIELDS}
    return {
        column: edge_arc.get(source_key)
        for column, source_key in _EDGE_ARC_ROW_FIELDS.items()
    }


def _visible_arc_fraction(edge_arc: Mapping[str, object] | None) -> float | None:
    """The measured visible-arc fraction, or ``None`` when it was not fit."""

    if edge_arc is None:
        return None
    fraction = edge_arc.get("visible_arc_fraction")
    return None if fraction is None else float(fraction)


def nucleus_rescued_at_edge(
    field_aggregator: FieldAggregatorSettings,
    edge_arc: Mapping[str, object] | None,
) -> bool:
    """Return True if a border nucleus's fitted visible arc meets
    ``minimum_visible_arc_fraction``.

    Returns False when no threshold is configured or the arc fit failed.
    """

    threshold = field_aggregator.minimum_visible_arc_fraction
    if threshold is None:
        return False
    fraction = _visible_arc_fraction(edge_arc)
    return fraction is not None and fraction >= threshold


def _left_out_at_excluded_edges(
    field_aggregator: FieldAggregatorSettings,
    touching: Iterable[int],
    edge_arc_for_label,
) -> set[int]:
    """The labels among ``touching`` (each on an excluded edge) left out of counts."""

    return {
        label
        for label in touching
        if not nucleus_rescued_at_edge(field_aggregator, edge_arc_for_label(label))
    }


def _nucleus_object_masks_for_measurement(
    payload: SamplePayload,
) -> dict[int, BBoxMask] | None:
    nucleus_objects = payload.package.nucleus_objects
    if not nucleus_objects:
        return None
    nonaccepted = [
        nucleus_object
        for nucleus_object in nucleus_objects
        if nucleus_object.review_status != ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS
    ]
    if nonaccepted:
        detail = ", ".join(
            f"{nucleus_object.nucleus_id}:{nucleus_object.review_status}"
            for nucleus_object in nonaccepted
        )
        raise ValueError(
            "normal measurement export requires accepted nucleus objects; "
            f"non-accepted objects: {detail}"
        )

    object_masks: dict[int, BBoxMask] = {}
    image_shape_hw = tuple(int(d) for d in np.asarray(payload.mask).shape)
    for nucleus_object in sorted(nucleus_objects, key=lambda item: item.nucleus_id):
        nucleus_id = int(nucleus_object.nucleus_id)
        if nucleus_id not in payload.nucleus_object_masks:
            raise ValueError(
                "normal measurement export requires nucleus_object_masks for "
                f"nucleus_id {nucleus_id}"
            )
        bbox = payload.nucleus_object_masks[nucleus_id]
        if bbox.canvas_shape != image_shape_hw:
            raise ValueError(
                "nucleus object "
                f"{nucleus_id} measurement mask canvas {bbox.canvas_shape} does not "
                f"match primary mask shape {image_shape_hw}"
            )
        # BBoxMask.from_full_canvas rejects empty masks at construction time and
        # BBoxMask.__post_init__ enforces bool dtype and 2-D dense, so no
        # further dtype / ndim / non-empty checks are needed against the
        # stored payload value.
        object_masks[nucleus_id] = bbox
    return object_masks


def _nucleus_geometry_mask_metadata(
    payload: SamplePayload,
    *,
    nucleus_id: int,
    label_mask_sha256: str | None,
    label_mask_source: str | None,
) -> tuple[str | None, str]:
    if not payload.package.nucleus_objects:
        return label_mask_sha256, str(label_mask_source)
    by_id = {
        int(nucleus_object.nucleus_id): nucleus_object
        for nucleus_object in payload.package.nucleus_objects
    }
    nucleus_object = by_id.get(int(nucleus_id))
    if nucleus_object is None:
        raise ValueError(
            f"nucleus_id {nucleus_id} is absent from package nucleus_objects"
        )
    return nucleus_object.mask_sha256, "nucleus_object_mask"


def _nucleus_object_centroid_map(
    object_masks: Mapping[int, BBoxMask],
) -> dict[int, np.ndarray]:
    # An empty measurement mask is a hard error here, while bbox_mask_centroids
    # silently omits empty masks; check explicitly so an empty nucleus raises
    # instead of vanishing, then delegate the arithmetic to the shared helper.
    for nucleus_id, bbox in object_masks.items():
        if not np.asarray(bbox.dense, dtype=bool).any():
            raise ValueError(f"nucleus object {nucleus_id} measurement mask is empty")
    return {
        int(nucleus_id): centroid
        for nucleus_id, centroid in bbox_mask_centroids(object_masks).items()
    }


def _edge_contact_from_mask(mask: np.ndarray) -> ObjectEdgeContact:
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2:
        raise ValueError(f"object mask must be 2-D, got {array.ndim}D")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("object mask must have non-zero row and column extent")
    touches_top = bool(np.any(array[0, :]))
    touches_bottom = bool(np.any(array[-1, :]))
    touches_left = bool(np.any(array[:, 0]))
    touches_right = bool(np.any(array[:, -1]))
    return ObjectEdgeContact(
        touches_image_edge=(touches_top or touches_bottom or touches_left or touches_right),
        touches_top_edge=touches_top,
        touches_bottom_edge=touches_bottom,
        touches_left_edge=touches_left,
        touches_right_edge=touches_right,
    )


def _edge_contact_from_feature(feature: Mapping[str, object]) -> ObjectEdgeContact:
    return ObjectEdgeContact(
        touches_image_edge=bool(feature["touches_image_edge"]),
        touches_top_edge=bool(feature["touches_top_edge"]),
        touches_bottom_edge=bool(feature["touches_bottom_edge"]),
        touches_left_edge=bool(feature["touches_left_edge"]),
        touches_right_edge=bool(feature["touches_right_edge"]),
    )


def _nucleus_measurement_mask_metadata(
    payload: SamplePayload,
    *,
    include_primary_nucleus: bool,
) -> tuple[str, str]:
    if payload.package.mask_schema == "nucleus-instance" and include_primary_nucleus:
        return payload.package.mask_sha256, "primary"
    entry = payload.package.companion_masks.get("nucleus")
    if entry is not None and entry.schema_id == "nucleus-instance":
        if payload.package.nucleus_objects:
            return entry.sha256, "companion:nucleus-object-projection"
        return entry.sha256, "companion:nucleus"
    raise ValueError("per-nucleus measurements require a nucleus-instance mask")


def nucleus_area_floor_px(
    pixel_size_um: float,
    minimum_nucleus_diameter_um: float,
) -> float:
    """Convert the minimum equivalent-circle diameter (µm) to area in px² using the
    image calibration. Both inputs must be positive.
    """

    if not (pixel_size_um > 0.0):
        raise ValueError(
            f"pixel_size_um must be > 0, got {pixel_size_um!r}"
        )
    if not (minimum_nucleus_diameter_um > 0.0):
        raise ValueError(
            "minimum_nucleus_diameter_um must be > 0, got "
            f"{minimum_nucleus_diameter_um!r}"
        )
    floor_um2 = math.pi * ((float(minimum_nucleus_diameter_um) / 2.0) ** 2)
    return floor_um2 / (float(pixel_size_um) ** 2)


def _fitted_diameters_um(payload: SamplePayload) -> dict[int, float]:
    """Return stored arc-fit diameters (µm) for border nuclei whose pixels are unchanged
    since fitting.

    Returns ``{}`` when no nucleus companion mask is present.
    """

    nucleus_mask, _schema = _any_nucleus_companion_mask(payload)
    if nucleus_mask is None:
        return {}
    return {
        int(record.nucleus_id): float(record.fitted_diameter_um)
        for record in arc_fit_records_still_describing(
            payload.package.nucleus_instance_provenance, nucleus_mask
        )
    }


def _below_floor(
    nucleus_id: int,
    visible_area_px: float,
    *,
    touches_border: bool,
    floor_px: float,
    minimum_nucleus_diameter_um: float,
    fitted_diameters_um: Mapping[int, float],
) -> bool:
    """Return True iff a nucleus falls strictly below the size floor (exact boundary is
    kept).

    Uses stored ``fitted_diameters_um`` for border-touching nuclei when available,
    else compares ``visible_area_px`` against ``floor_px``.
    """

    fitted = fitted_diameters_um.get(int(nucleus_id)) if touches_border else None
    if fitted is not None:
        return fitted < float(minimum_nucleus_diameter_um)
    return float(visible_area_px) < floor_px


def _instance_labels_below_area_floor(
    label_array: np.ndarray,
    labels: Iterable[int],
    *,
    pixel_size_um: float,
    minimum_nucleus_diameter_um: float,
    fitted_diameters_um: Mapping[int, float] | None = None,
) -> set[int]:
    """Return the labels under the floor (see :func:`_below_floor`)."""

    floor_px = nucleus_area_floor_px(pixel_size_um, minimum_nucleus_diameter_um)
    array = np.asarray(label_array)
    label_list = [int(label) for label in labels]
    if not label_list:
        return set()
    counts = np.bincount(
        array.ravel().astype(np.int64, copy=False),
        minlength=max(label_list) + 1,
    )
    on_border = {
        int(label)
        for edge in (array[0, :], array[-1, :], array[:, 0], array[:, -1])
        for label in np.unique(edge)
    }
    return {
        label
        for label in label_list
        if _below_floor(
            label,
            float(counts[label]),
            touches_border=label in on_border,
            floor_px=floor_px,
            minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
            fitted_diameters_um=fitted_diameters_um or {},
        )
    }


def _object_masks_below_area_floor(
    object_masks: Mapping[int, BBoxMask],
    *,
    pixel_size_um: float,
    minimum_nucleus_diameter_um: float,
    fitted_diameters_um: Mapping[int, float] | None = None,
) -> set[int]:
    """Return the stored nucleus objects under the floor (see :func:`_below_floor`)."""

    floor_px = nucleus_area_floor_px(pixel_size_um, minimum_nucleus_diameter_um)
    return {
        int(nucleus_id)
        for nucleus_id, bbox in object_masks.items()
        if _below_floor(
            int(nucleus_id),
            float(np.count_nonzero(bbox.dense)),
            touches_border=_bbox_mask_touches_image_edge(bbox),
            floor_px=floor_px,
            minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
            fitted_diameters_um=fitted_diameters_um or {},
        )
    }


def _binary_foreground_meeting_area_floor(
    nucleus_mask: np.ndarray,
    *,
    pixel_size_um: float,
    minimum_nucleus_diameter_um: float,
) -> int:
    """Count foreground pixels of 8-connected components meeting
    ``minimum_nucleus_diameter_um``. Used for semantic-binary nucleus masks lacking
    instance IDs. Touching nuclei merge into one component and are judged jointly.
    """

    from scipy import ndimage

    floor_px = nucleus_area_floor_px(pixel_size_um, minimum_nucleus_diameter_um)
    components, count = ndimage.label(
        np.asarray(nucleus_mask) > 0, structure=EIGHT_CONNECTIVITY
    )
    if int(count) == 0:
        return 0
    areas = np.bincount(components.ravel(), minlength=int(count) + 1)[1:]
    return int(sum(int(area) for area in areas if float(area) >= floor_px))


def _field_nucleus_context(
    payload: SamplePayload | None,
    *,
    field_aggregator: FieldAggregatorSettings = FieldAggregatorSettings(),
) -> dict[str, object]:
    """Compute nucleus counts, density, neighbour distance and confluence. Instance
    counts require a diameter floor and remain undefined for binary masks. Report
    counts with and without edge exclusions. Confluence ignores excluded edges and
    needs a diameter floor only for size-filtered foreground.
    """

    context = {
        "total_nuclei": None,
        "nucleus_mask_pixel_count": None,
        "image_pixel_count": None,
        "nuclei_density_per_um2": None,
        "mean_nearest_neighbour_nucleus_distance_um": None,
        "ciliation_denominator_nucleus_ids": None,
        "total_nuclei_edge_included": None,
        "ciliation_denominator_nucleus_ids_edge_included": None,
        "total_nuclei_edge_excluded": None,
        "ciliation_denominator_nucleus_ids_edge_excluded": None,
        "nuclei_rejected_below_area_floor": None,
        "nuclei_left_out_at_excluded_edges": None,
    }
    if payload is None:
        return context
    context["image_pixel_count"] = int(np.asarray(payload.mask).size)
    object_masks = _nucleus_object_masks_for_measurement(payload)
    if object_masks is not None:
        return _field_nucleus_context_from_object_masks(
            context,
            payload=payload,
            object_masks=object_masks,
            field_aggregator=field_aggregator,
        )
    nucleus_mask, schema_id = _any_nucleus_companion_mask(payload)
    if nucleus_mask is None:
        return context
    floor_confluence = field_aggregator.confluence_area == "nuclei_meeting_minimum_diameter"
    context["nucleus_mask_pixel_count"] = int(np.count_nonzero(nucleus_mask))
    if schema_id != "nucleus-instance":
        # A semantic-binary nucleus mask has no instance ids: the
        # area-fraction (computed downstream from the pixel count and
        # the image size) is the only nucleus column that is well
        # defined for it. total_nuclei, density, and the mean
        # nearest-neighbour distance need positive labels and stay
        # None.
        if floor_confluence:
            context["nucleus_mask_pixel_count"] = _binary_foreground_meeting_area_floor(
                nucleus_mask,
                pixel_size_um=payload.package.pixel_size_um,
                minimum_nucleus_diameter_um=(
                    field_aggregator.require_minimum_nucleus_diameter_um()
                ),
            )
        return context
    from skimage.segmentation import clear_border

    # Count the nuclei with and without every edge-touching instance side by
    # side, so a downstream proportion analysis can choose without
    # re-measuring. The edge-included set keeps every label the floor keeps;
    # the edge-excluded set also drops every instance touching the
    # field-of-view boundary via clear_border, so a partially imaged nucleus
    # does not count as a full one. The pixel count is left untouched by the
    # edges: confluence reflects the visible nucleus area regardless of
    # whether each contributor is wholly in frame.
    array = np.asarray(nucleus_mask)
    # Validates the label set before it is measured, so an ill-formed mask is
    # reported as such rather than as an arithmetic failure inside the floor.
    labelled = label_ids(array)
    rejected_labels = _instance_labels_below_area_floor(
        array,
        labelled,
        pixel_size_um=payload.package.pixel_size_um,
        minimum_nucleus_diameter_um=(
            field_aggregator.require_minimum_nucleus_diameter_um()
        ),
        fitted_diameters_um=_fitted_diameters_um(payload),
    )
    context["nuclei_rejected_below_area_floor"] = len(rejected_labels)
    if rejected_labels:
        # Removed from the label array rather than only from the id lists, so
        # the density and nearest-neighbour routines, which read the array,
        # see the same set of nuclei the counts do.
        array = np.where(np.isin(array, sorted(rejected_labels)), 0, array)
    if floor_confluence:
        context["nucleus_mask_pixel_count"] = int(np.count_nonzero(array))
    # The two edge policies a cohort analysis can choose between are taken
    # over every nucleus above the floor, whatever edges the profile excludes:
    # the edge-included set keeps nuclei on every edge, as its name says, and
    # the edge-excluded set drops every nucleus touching any edge.
    included_labels = label_ids(array)
    excluded_labels = label_ids(clear_border(array))
    context["total_nuclei_edge_included"] = len(included_labels)
    context["ciliation_denominator_nucleus_ids_edge_included"] = included_labels
    context["total_nuclei_edge_excluded"] = len(excluded_labels)
    context["ciliation_denominator_nucleus_ids_edge_excluded"] = excluded_labels

    # Nuclei touching an edge the profile excludes leave the profile's own
    # counts, as their rows say, unless their visible arc rescues them;
    # confluence, taken above, still counts their pixels. Removed from the
    # array for the same reason as the floor's rejects.
    pixel_size_um = payload.package.pixel_size_um
    left_out = _left_out_at_excluded_edges(
        field_aggregator,
        _labels_touching_sides(array, field_aggregator.excluded_edges),
        lambda label: _nucleus_edge_arc(array == label, pixel_size_um),
    )
    context["nuclei_left_out_at_excluded_edges"] = len(left_out)
    if left_out:
        array = np.where(np.isin(array, sorted(left_out)), 0, array)

    # What remains after the floor and the excluded edges drives
    # total_nuclei, density, and the mean nearest-neighbour distance.
    labels = label_ids(array)
    instance_mask = array
    context["total_nuclei"] = len(labels)
    context["ciliation_denominator_nucleus_ids"] = tuple(labels)
    context["nuclei_density_per_um2"] = float(
        nuclei_density(
            len(labels),
            int(instance_mask.shape[0]),
            int(instance_mask.shape[1]),
            payload.package.pixel_size_um,
        )
    )
    mean_nn = mean_nearest_neighbour_nucleus_distance(
        np.asarray(instance_mask, dtype=np.int64),
        payload.package.pixel_size_um,
    )
    context["mean_nearest_neighbour_nucleus_distance_um"] = (
        None if mean_nn is None else float(mean_nn)
    )
    return context


def _field_nucleus_context_from_object_masks(
    context: dict[str, object],
    *,
    payload: SamplePayload,
    object_masks: Mapping[int, BBoxMask],
    field_aggregator: FieldAggregatorSettings,
) -> dict[str, object]:
    stored = {int(nucleus_id): bbox for nucleus_id, bbox in object_masks.items()}
    rejected_ids = _object_masks_below_area_floor(
        stored,
        pixel_size_um=payload.package.pixel_size_um,
        minimum_nucleus_diameter_um=(
            field_aggregator.require_minimum_nucleus_diameter_um()
        ),
        fitted_diameters_um=_fitted_diameters_um(payload),
    )
    context["nuclei_rejected_below_area_floor"] = len(rejected_ids)
    # ``stored`` keeps every object the package holds; ``normalized`` is the
    # counted set. Under the default confluence area the area column reads
    # ``stored``: an object below the floor is not counted as a cell, but the
    # pixels it contributed to the nucleus channel were still imaged. Under
    # ``nuclei_meeting_minimum_diameter`` it reads ``normalized``.
    normalized = {
        nucleus_id: bbox
        for nucleus_id, bbox in stored.items()
        if nucleus_id not in rejected_ids
    }
    if not stored:
        context["nucleus_mask_pixel_count"] = 0
        context["nuclei_left_out_at_excluded_edges"] = 0
        context["total_nuclei"] = 0
        context["ciliation_denominator_nucleus_ids"] = ()
        context["total_nuclei_edge_included"] = 0
        context["ciliation_denominator_nucleus_ids_edge_included"] = ()
        context["total_nuclei_edge_excluded"] = 0
        context["ciliation_denominator_nucleus_ids_edge_excluded"] = ()
        context["nuclei_density_per_um2"] = 0.0
        context["mean_nearest_neighbour_nucleus_distance_um"] = None
        return context

    canvas_shape = next(iter(stored.values())).canvas_shape
    # The union is needed as a canvas because nucleus_mask_pixel_count
    # counts overlapping pixels once. Painting each bbox crop into a
    # single zero canvas is equivalent to OR-ing canvas-shape arrays but
    # touches only the bbox windows.
    area_objects = (
        normalized
        if field_aggregator.confluence_area == "nuclei_meeting_minimum_diameter"
        else stored
    )
    union = np.zeros(canvas_shape, dtype=bool)
    for bbox in area_objects.values():
        y0, x0 = bbox.origin_yx
        h, w = bbox.dense.shape
        union[y0 : y0 + h, x0 : x0 + w] |= bbox.dense
    context["nucleus_mask_pixel_count"] = int(np.count_nonzero(union))

    # The two cohort edge policies are taken over every object above the
    # floor, whatever edges the profile excludes (see _field_nucleus_context):
    # the edge-excluded set drops objects whose stored bbox mask reaches the
    # canvas boundary.
    included_labels = tuple(sorted(normalized))
    excluded_labels = tuple(
        sorted(
            nucleus_id
            for nucleus_id, bbox in normalized.items()
            if not _bbox_mask_touches_image_edge(bbox)
        )
    )
    context["total_nuclei_edge_included"] = len(included_labels)
    context["ciliation_denominator_nucleus_ids_edge_included"] = included_labels
    context["total_nuclei_edge_excluded"] = len(excluded_labels)
    context["ciliation_denominator_nucleus_ids_edge_excluded"] = excluded_labels

    # Nuclei touching an edge the profile excludes leave the profile's own
    # counts, as their rows say, unless their visible arc rescues them; the
    # confluence area above still counts their pixels.
    pixel_size_um = payload.package.pixel_size_um
    excluded_edges = set(field_aggregator.excluded_edges)
    left_out = _left_out_at_excluded_edges(
        field_aggregator,
        (
            nucleus_id
            for nucleus_id, bbox in normalized.items()
            if _bbox_mask_touched_sides(bbox) & excluded_edges
        ),
        lambda label: _nucleus_edge_arc(normalized[label].to_full_canvas(), pixel_size_um),
    )
    context["nuclei_left_out_at_excluded_edges"] = len(left_out)
    normalized = {
        nucleus_id: bbox
        for nucleus_id, bbox in normalized.items()
        if nucleus_id not in left_out
    }

    labels = tuple(sorted(normalized))
    measured_masks = {label: normalized[label] for label in labels}
    labels = tuple(sorted(measured_masks))
    context["total_nuclei"] = len(labels)
    context["ciliation_denominator_nucleus_ids"] = labels
    context["nuclei_density_per_um2"] = float(
        nuclei_density(
            len(labels),
            int(canvas_shape[0]),
            int(canvas_shape[1]),
            payload.package.pixel_size_um,
        )
    )
    nucleus_ids = np.asarray(sorted(measured_masks), dtype=np.int64)
    if nucleus_ids.size < 2:
        context["mean_nearest_neighbour_nucleus_distance_um"] = None
    else:
        # The centroid computation lifts each crop's pixel coordinates by its bbox
        # origin, so the field nearest-neighbour distance is measured
        # directly from the stored bbox crops. The union painted above is
        # the only canvas-shape allocation on this path; no object is
        # inflated to canvas size here.
        object_crops = [
            (
                int(nucleus_id),
                int(measured_masks[int(nucleus_id)].origin_yx[0]),
                int(measured_masks[int(nucleus_id)].origin_yx[1]),
                measured_masks[int(nucleus_id)].dense,
            )
            for nucleus_id in nucleus_ids
        ]
        mean_nn = mean_nearest_neighbour_nucleus_distance_from_object_crops(
            object_crops,
            payload.package.pixel_size_um,
        )
        context["mean_nearest_neighbour_nucleus_distance_um"] = (
            None if mean_nn is None else float(mean_nn)
        )
    return context


def _bbox_mask_touches_image_edge(bbox: BBoxMask) -> bool:
    """Return True iff any True pixel of the mask lies on the canvas edge."""

    return bool(_bbox_mask_touched_sides(bbox))


def _bbox_mask_touched_sides(bbox: BBoxMask) -> set[str]:
    """Return image sides (``top``, ``bottom``, ``left``, ``right``) touched by True
    pixels of ``bbox``.

    Checks actual dense-mask border pixels, not just bounding-box extent.
    """

    sides: set[str] = set()
    if bbox.dense.size == 0:
        return sides
    y0, x0 = bbox.origin_yx
    h, w = bbox.dense.shape
    cy, cx = bbox.canvas_shape
    if y0 == 0 and bool(np.any(bbox.dense[0, :])):
        sides.add("top")
    if y0 + h == cy and bool(np.any(bbox.dense[-1, :])):
        sides.add("bottom")
    if x0 == 0 and bool(np.any(bbox.dense[:, 0])):
        sides.add("left")
    if x0 + w == cx and bool(np.any(bbox.dense[:, -1])):
        sides.add("right")
    return sides


def _labels_touching_sides(array: np.ndarray, sides: tuple[str, ...]) -> set[int]:
    """The positive labels of ``array`` with a pixel on any of ``sides``."""

    borders = {
        "top": array[0, :],
        "bottom": array[-1, :],
        "left": array[:, 0],
        "right": array[:, -1],
    }
    labels: set[int] = set()
    for side in sides:
        labels.update(int(label) for label in np.unique(borders[side]) if label > 0)
    return labels


def _any_nucleus_companion_mask(
    payload: SamplePayload,
) -> tuple[np.ndarray | None, str | None]:
    """Return ``(mask, schema_id)`` for any validated nucleus companion mask, or
    ``(None, None)`` if absent.

    Validates 2-D shape, integer dtype, and non-negative labels for both instance and
    semantic-binary schemas.
    """
    entry = payload.package.companion_masks.get("nucleus")
    nucleus_mask = payload.companion_masks.get("nucleus")
    if entry is None or nucleus_mask is None:
        return None, None
    array = np.asarray(nucleus_mask)
    _validate_nucleus_mask(
        array,
        image_shape_hw=np.asarray(payload.mask).shape,
    )
    return array, entry.schema_id


def _nucleus_exclusion_mask(payload: SamplePayload) -> np.ndarray | None:
    object_masks = _nucleus_object_masks_for_measurement(payload)
    if object_masks is not None:
        union = np.zeros(np.asarray(payload.mask).shape, dtype=bool)
        # Paint each bbox crop into the canvas at its origin: cheaper
        # than inflating each object to canvas and OR-ing canvas arrays.
        for bbox in object_masks.values():
            y0, x0 = bbox.origin_yx
            h, w = bbox.dense.shape
            union[y0 : y0 + h, x0 : x0 + w] |= bbox.dense
        return union
    nucleus_mask = payload.companion_masks.get("nucleus")
    if nucleus_mask is None:
        return None
    return np.asarray(nucleus_mask) > 0


def _nucleus_instance_mask(
    payload: SamplePayload,
    *,
    required_for: str | None,
) -> np.ndarray | None:
    entry = payload.package.companion_masks.get("nucleus")
    nucleus_mask = payload.companion_masks.get("nucleus")
    if entry is None or nucleus_mask is None:
        if required_for is not None:
            raise ValueError(
                f"{required_for} requires a nucleus companion mask to derive "
                "the paired parent distance"
            )
        return None
    if entry.schema_id != "nucleus-instance":
        if required_for is not None:
            raise ValueError(
                f"{required_for} requires a nucleus companion mask with "
                "schema_id 'nucleus-instance'"
            )
        return None
    array = np.asarray(nucleus_mask)
    _validate_nucleus_mask(
        array,
        image_shape_hw=np.asarray(payload.mask).shape,
    )
    return array


def _nucleus_measurement_mask(
    payload: SamplePayload,
    *,
    include_primary_nucleus: bool = False,
) -> np.ndarray | None:
    if payload.package.mask_schema == "nucleus-instance":
        if not include_primary_nucleus:
            return None
        array = np.asarray(payload.mask)
        _validate_nucleus_mask(
            array,
            image_shape_hw=np.asarray(payload.mask).shape,
        )
        return array
    return _nucleus_instance_mask(payload, required_for=None)
