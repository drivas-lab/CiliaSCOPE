"""Output-record schema for per-cilium and per-nucleus measurement runs.

The column orders and contract-version strings are stable serialization
keys: the CSV column names a downstream analysis reads and the contract
version stamped into each row. The runtime-input and output dataclasses the
measurement orchestration produces live here too, so callers can depend on
the schema without importing the orchestration runtime.

Each table contract has one version, the one this build writes, and it is
the only version this build reads: a run record or table stating any other
is refused (:mod:`ciliascope.contracts.measurement_run`), and the tables are
measured again.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.contracts.measurement_run import SampleModelProvenance
from ciliascope.contracts.measurement_status import (
    MEASUREMENT_STATUS_VALUES as MEASUREMENT_STATUS_VALUES,
)
from ciliascope.contracts.measurement_status import (
    MeasurementPropertySummary,
)
from ciliascope.contracts.measurement_status import (
    MeasurementQuantityStatus as MeasurementQuantityStatus,
)
from ciliascope.contracts.sample_package import CiliumPolyline
from ciliascope.contracts.signal_scalars import END_ENRICHMENT_REASON_COLUMN

CORE_PER_CILIUM_COLUMNS = (
    "sample_id",
    "cilium_id",
    "cilium_label_id",
    "annotator",
    "slide_id",
    "pixel_size_um",
    "pixel_size_um_source",
    "image_sha256",
    "mask_sha256",
    "cilium_object_mask_sha256",
    "sample_package_fingerprint",
    "sample_payload_fingerprint",
    "nucleus_mask_sha256",
    "cilium_touches_top_edge",
    "cilium_touches_bottom_edge",
    "cilium_touches_left_edge",
    "cilium_touches_right_edge",
    "excluded_by",
    "parent_nucleus_touches_top_edge",
    "parent_nucleus_touches_bottom_edge",
    "parent_nucleus_touches_left_edge",
    "parent_nucleus_touches_right_edge",
    "image_channel_index",
    "image_channel_marker_id",
    "measurement_profile_fingerprint",
    "per_cilium_measurement_contract_version",
    "tool_version",
    "timestamp_utc",
    "parent_nucleus_id",
    "parent_nucleus_integrated_dapi_au",
    "is_orphan",
    "parent_assignment_source",
    "parent_assignment_recipe_id",
    "cilium_mask_producing_model_id",
    "nucleus_mask_producing_model_id",
    "distance_to_parent_nucleus_um",
    "distance_to_parent_nucleus_boundary_um",
    "parent_nucleus_id_correction_scope",
    "parent_link_base_inference_hash",
    "parent_link_predicted_confidence",
    "skeleton_status",
    "skeleton_path_sha256",
    "skeleton_path_source",
    "skeleton_path_source_sha256",
)

# Identity columns carried by every measurement table, so one file alone names
# the sample, the calibration, the code version, and the exact pixel content it
# summarizes. per_cilium.csv is the reference; sibling tables align to it.
SHARED_RUN_IDENTITY_COLUMNS = (
    "sample_id",
    "tool_version",
    "timestamp_utc",
    "pixel_size_um",
    "pixel_size_um_source",
    "image_sha256",
    "mask_sha256",
)

PER_CILIUM_PROFILE_CONTRACT_ID = "ciliascope-per-cilium-profile"
# A profile row names the channel it was sampled from (marker_id), so a
# declared channel profiled along the same centerline as the cilium's own
# channel does not collide on measurement_id.
#
# The version of the per-cilium profile table this build writes and reads.
PER_CILIUM_PROFILE_CONTRACT_VERSION = "0.2.0"

PER_FIELD_SUMMARY_CONTRACT_ID = "ciliascope-per-field-summary"
# Per-field summary columns whose meaning the name alone does not give:
#
# cilia_per_100_nuclei is the field's cilium count over its nucleus count. It
# consults no parentage, so it is populated where percent_ciliated (which needs
# every cilium's parentage resolved) is blank. Its numerator counts cilia, not
# the nuclei carrying them, so it exceeds 100 where a field holds more cilia
# than nuclei; hence it is not called a ciliation percentage.
#
# field_base_designation_biological_fraction is the share of cilia behind the
# directed orientation columns whose base was determined from the specimen
# rather than by the coordinate-order tie-break. At 0.0 those columns are
# uninterpretable.
#
# The directed triple (field_base_to_tip_resultant_length,
# field_mean_base_to_tip_direction_deg, field_base_to_tip_dispersion_deg) is
# named for the base-to-tip vector it reduces rather than for a heading,
# because which endpoint is the base is estimated, not observed;
# field_orientation_axis_dispersion_deg is the axial counterpart.
#
# The nearest-neighbour nucleus distance is reported uncorrected and corrected
# for the imaged frame, with the distance the estimate was integrated to and
# the complete and censored nucleus counts behind it. The uncorrected mean
# reads high because a nucleus whose true nearest neighbour lies outside the
# field is recorded against the nearest visible one.
#
# Ciliation numerator and denominator counts appear under both
# edge-touching-nuclei policies (total_nuclei_edge_{included,excluded},
# ciliated_nucleus_count_edge_{included,excluded}), so a proportion analysis
# can pool counts either way without re-measuring.
#
# withdrawn_parent_cilium_fraction is the share of cilia whose cascade-assigned
# parent was withdrawn because that nucleus already had a nearer claimant. It
# stays apart from orphan_cilium_fraction, a model claim that no parent exists
# in the field: pooling them would report the resolver's own uncertainty as a
# biological finding, and on a confluent culture the withdrawn share dominates.
#
# nuclei_rejected_below_area_floor counts the nucleus instances the measurement
# profile's stated minimum diameter excluded from this field, so a field
# measuring zero nuclei is distinguishable from one whose nuclei were all
# excluded. It counts instances, not connected components, because one
# excluded instance is one cell missing from the ciliation denominator; the
# speck trim, which removes stray pixels beside a surviving nucleus, changes no
# count. Null where the nucleus mask is semantic-binary and carries no
# instances to judge.
#
# cilia_rejected_below_length_floor and cilia_rejected_above_length_ceiling are
# the detections the cilium length bounds removed at each end before parentage
# was resolved, separating a field that holds no cilia from one whose
# detections were all speckle. Both are empty, not zero, for a package produced
# by no bound pass, which records no such counts.
#
# cilia_edited_by_hand_after_length_bound says whether the field's cilia were
# edited by hand after the prediction those two counts describe. The counts
# stay true of the prediction either way; the column tells a reader whether
# they still describe every cilium in the field. Empty where the package
# records no length bound.
#
# The version of the per-field summary this build writes and reads.
PER_FIELD_SUMMARY_CONTRACT_VERSION = "0.13.0"

# Long-form profile rows lead with the shared identity stamp, the producing
# profile fingerprint, and the per-table contract version, then carry the
# per-coordinate measurement payload.
PER_CILIUM_PROFILE_COLUMNS = (
    *SHARED_RUN_IDENTITY_COLUMNS,
    "measurement_profile_fingerprint",
    "per_cilium_profile_contract_version",
    "cilium_id",
    "marker_id",
    "measurement_id",
    "arclength_um",
    "value",
)

# The leading identity columns of the per-field summary table, in CSV order.
# The dynamic per-field statistic body follows ``total_cilia``.
PER_FIELD_SUMMARY_IDENTITY_COLUMNS = (
    *SHARED_RUN_IDENTITY_COLUMNS,
    "measurement_profile_fingerprint",
    "per_field_summary_contract_version",
)

NUCLEUS_MEASUREMENT_CONTRACT_ID = "ciliascope-nucleus-visible-geometry"
# Per-nucleus columns beyond plain geometry. Each edge-touching nucleus carries
# a visible circular-boundary fit (nucleus_edge_arc_status plus the fitted arc
# angle, arc fraction, radius, and diameter), which the field aggregator's
# minimum-visible-arc counting policy enforces against. The centroid-to-frame
# distance and its border-eligibility verdict mark which fixed-radius neighbour
# counts are whole, since a count taken nearer the frame than its own radius is
# measured over a truncated disc. The two second-moment ellipse axis lengths
# give a round nucleus a measured diameter rather than one inferred from area.
#
# The version of the per-nucleus table this build writes and reads.
NUCLEUS_MEASUREMENT_CONTRACT_VERSION = "0.9.0"

PER_CILIUM_MEASUREMENT_CONTRACT_ID = "ciliascope-per-cilium-measurement"
# Per-cilium columns beyond the measured quantities. Every quantity status is
# accompanied by a typed reason code, so a failure is machine-readable rather
# than an error string. parent_assignment_recipe_id and the two producing-model
# id columns (cilium_mask_producing_model_id, nucleus_mask_producing_model_id)
# sit on the row and not only in sample.yaml, so a reader holding
# per_cilium.csv alone can tell an unannotated machine measurement from a
# provenance gap, and can see which rule assigned the parent it names. Edge
# contact is recorded per side (top, bottom, left, right) with no roll-up
# column, since a roll-up is the boolean OR of the four and names no edge.
# excluded_by names why a row is left out of every statistic over the table
# (an excluded image edge the cilium touches); a reader that ignored it would
# count those cilia.
#
# The version of the per-cilium table this build writes and reads.
PER_CILIUM_MEASUREMENT_CONTRACT_VERSION = "0.23.0"

CORE_PER_NUCLEUS_COLUMNS = (
    "sample_id",
    "nucleus_id",
    "annotator",
    "slide_id",
    "pixel_size_um",
    "pixel_size_um_source",
    "image_sha256",
    "mask_sha256",
    "primary_mask_schema",
    "primary_mask_sha256",
    "nucleus_label_mask_sha256",
    "nucleus_label_mask_source",
    "nucleus_geometry_mask_sha256",
    "nucleus_geometry_mask_source",
    "nucleus_measurement_contract_id",
    "nucleus_measurement_contract_version",
    "tool_version",
    "timestamp_utc",
    "nucleus_visible_area_px",
    "nucleus_visible_area_um2",
    "nucleus_axis_major_length_um",
    "nucleus_axis_minor_length_um",
    "nucleus_eccentricity",
    "nucleus_solidity",
    "nucleus_centroid_row_px",
    "nucleus_centroid_col_px",
    "nucleus_centroid_boundary_distance_um",
    "nucleus_nearest_neighbour_distance_um",
    "local_nucleus_count_within_radius",
    "local_nucleus_count_radius_um",
    "local_nucleus_count_distance_mode",
    "local_nucleus_count_include_self",
    "local_nucleus_count_border_eligible",
    "nucleus_touches_image_edge",
    "nucleus_touches_top_edge",
    "nucleus_touches_bottom_edge",
    "nucleus_touches_left_edge",
    "nucleus_touches_right_edge",
    "excluded_by",
    "nucleus_edge_arc_status",
    "nucleus_visible_arc_angle_deg",
    "nucleus_visible_arc_fraction",
    "nucleus_fitted_radius_px",
    "nucleus_fitted_diameter_um",
    "nucleus_dapi_status",
    "nucleus_dapi_error",
    "nucleus_dapi_channel_index",
    "nucleus_dapi_channel_marker_id",
    "integrated_dapi_au",
    "nucleus_mean_dapi_au",
    "dapi_cv_within_nucleus",
    "linked_cilium_count",
    "has_linked_cilium",
    "parent_links_complete",
    "ciliation_state",
)

_EXECUTABLE_QUANTITIES = frozenset(
    {
        "length",
        "curvature",
        "tangent",
        "width",
        "intensity_profile",
        "tip_base",
        "orientation",
        "distribution_shape",
        "area_um2",
        "perimeter_um",
        "form_factor",
        "eccentricity",
        "axis_major_length_um",
        "axis_minor_length_um",
        "intensity_within_mask",
        "background_subtracted_intensity",
    }
)

# The per-cilium column recording how the tip/base estimator designated the
# base. Named once here because it is not only a per-cilium output: the
# per-field directed orientation columns reduce the base-to-tip vector, so the
# aggregator reads this column to report how much of that direction was
# determined rather than tie-broken.
BASE_DESIGNATION_SOURCE_COLUMN = "base_designation_source"

_NON_NUMERIC_SCALAR_COLUMNS = frozenset(
    {
        BASE_DESIGNATION_SOURCE_COLUMN,
        "curvature_interior_refused_reason",
        "local_background_status",
        END_ENRICHMENT_REASON_COLUMN,
    }
)


def is_non_numeric_scalar_column(column: str) -> bool:
    """Whether a per-cilium scalar column holds text, in any channel's copy of it.

    A declared marker's copy of a column is named ``<column>__<marker_id>``.
    """

    return column.split("__", 1)[0] in _NON_NUMERIC_SCALAR_COLUMNS


@dataclass(frozen=True)
class CiliumRuntimeInput:
    cilium_id: int
    label_id: int
    path: np.ndarray | None
    cilium_mask: np.ndarray
    # The cilium mask with the interior holes filled that the optics cannot
    # resolve: the mask the centre line was traced from, and the one every
    # quantity read along it (the widths, the stored centre line's tube)
    # reads. Equal to ``cilium_mask`` for a mask without such a hole.
    centerline_mask: np.ndarray
    cilium_label_mask: np.ndarray
    nucleus_mask: np.ndarray | None
    nucleus_centroid: np.ndarray | None
    cilium_edge_contact: ObjectEdgeContact
    parent_nucleus_edge_contact: ObjectEdgeContact | None
    parent_nucleus_id: int | None
    is_orphan: bool | None
    parent_assignment_source: str | None
    distance_to_parent_nucleus_um: float | None
    distance_to_parent_nucleus_boundary_um: float | None
    parent_boundary_distance_unavailable: bool
    parent_nucleus_id_correction_scope: str | None
    parent_link_base_inference_hash: str | None
    parent_link_predicted_confidence: str | None
    basal_body_base_endpoint_px: np.ndarray | None
    basal_body_annotation_status: str | None
    skeleton_status: str
    skeleton_error: str | None = None
    path_source: str | None = None
    path_source_sha256: str | None = None
    # Absent by default: a cilium with no parent link has no rule behind it,
    # and only the assignment sources required to name their rule set it.
    parent_assignment_recipe_id: str | None = None
    # The base point a trained base head predicted for this cilium, as
    # ``(row, col)``; absent when no model point stands on it. A point an
    # accepted record carries is ``basal_body_base_endpoint_px`` instead, and
    # a centrosome-channel suggestion is neither.
    model_base_point_px: np.ndarray | None = None


@dataclass(frozen=True)
class NucleusRuntimeInput:
    nucleus_id: int
    nucleus_mask: np.ndarray
    nucleus_label_mask: np.ndarray
    nucleus_geometry_mask_sha256: str | None
    nucleus_geometry_mask_source: str


@dataclass(frozen=True)
class ObjectEdgeContact:
    touches_image_edge: bool
    touches_top_edge: bool
    touches_bottom_edge: bool
    touches_left_edge: bool
    touches_right_edge: bool


@dataclass(frozen=True)
class MeasurementRunOutput:
    measurement_run_id: str
    tool_version: str | None
    timestamp_utc: str
    sample_id: str
    sample_package_fingerprint: str
    sample_payload_fingerprint: str
    pixel_size_um: float
    pixel_size_um_source: str
    image_sha256: str
    mask_sha256: str
    measurement_profile_id: str
    measurement_profile_fingerprint: str
    property_summaries: tuple[MeasurementPropertySummary, ...]
    output_dir: Path
    per_cilium_csv: Path
    per_cilium_profiles_csv: Path
    per_field_summary_csv: Path
    per_cilium_rows: tuple[dict[str, object], ...]
    profile_rows: tuple[dict[str, object], ...]
    per_field_summary_row: dict[str, object]
    per_nucleus_csv: Path | None = None
    objects_csv: Path | None = None
    relationships_csv: Path | None = None
    measurement_runs_csv: Path | None = None
    measurements_long_csv: Path | None = None
    quality_control_csv: Path | None = None
    per_nucleus_rows: tuple[dict[str, object], ...] = ()
    derived_cilium_polylines: tuple[CiliumPolyline, ...] = ()
    # Markers of the profile's channel-role bindings that resolved to a
    # channel in this sample; a bound marker absent from the sample is not
    # here, its marker-suffixed columns are blank for every cilium, and its
    # status columns record missing_channel.
    bound_signal_markers: tuple[str, ...] = ()
    cilium_mask_model: SampleModelProvenance | None = None
    nucleus_mask_model: SampleModelProvenance | None = None
    annotator: str | None = None
    # The cross-check fields of the measured package's pixel size, under
    # sample.yaml's key names and copied from it (empty when the package
    # records none), so the run's record of the image says what the
    # package says.
    pixel_size_cross_check: Mapping[str, object] = field(default_factory=dict)
    # The cilium length span the package's cilia were found under, from the
    # package's record of the bound; ``None`` when it records none.
    cilium_length_bounds: CiliumLengthBounds | None = None
    # Whether those cilia were edited by hand after that prediction, as the
    # package records it; ``None`` exactly when ``cilium_length_bounds`` is.
    cilium_length_bounds_objects_edited_by_hand: bool | None = None


@dataclass(frozen=True)
class NucleusMeasurementRunOutput:
    measurement_run_id: str
    tool_version: str | None
    timestamp_utc: str
    sample_id: str
    sample_package_fingerprint: str
    sample_payload_fingerprint: str
    pixel_size_um: float
    pixel_size_um_source: str
    image_sha256: str
    mask_sha256: str
    property_summaries: tuple[MeasurementPropertySummary, ...]
    output_dir: Path
    per_nucleus_csv: Path
    per_nucleus_rows: tuple[dict[str, object], ...]
    nucleus_mask_model: SampleModelProvenance | None = None
    annotator: str | None = None
    # The cross-check fields of the measured package's pixel size, under
    # sample.yaml's key names and copied from it (empty when the package
    # records none), so the run's record of the image says what the
    # package says.
    pixel_size_cross_check: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class NucleusDapiSource:
    status: str
    error: str | None
    channel_index: int | None
    channel_marker_id: str | None
    image: np.ndarray | None
