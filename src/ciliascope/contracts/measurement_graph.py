"""CSV contracts for the export-first measurement graph."""

from __future__ import annotations

from dataclasses import dataclass

GRAPH_CONTRACT_ID = "ciliascope-measurement-graph"
# The graph tables are written only when a run opts in: cilia and nuclei are
# the only object types that flow through them. In relationships.csv,
# source_model_profile_id is the profile of the trained model that placed a
# basal-body point; it is empty for any other point and for a model-placed
# point whose record names no model.
GRAPH_CONTRACT_VERSION = "0.3.0"

OBJECTS_FILENAME = "objects.csv"
RELATIONSHIPS_FILENAME = "relationships.csv"
MEASUREMENT_RUNS_FILENAME = "measurement_runs.csv"
MEASUREMENTS_LONG_FILENAME = "measurements_long.csv"
QUALITY_CONTROL_FILENAME = "quality_control.csv"

GRAPH_OUTPUT_FILENAMES = (
    OBJECTS_FILENAME,
    RELATIONSHIPS_FILENAME,
    MEASUREMENT_RUNS_FILENAME,
    MEASUREMENTS_LONG_FILENAME,
    QUALITY_CONTROL_FILENAME,
)

OBJECTS_COLUMNS = (
    "measurement_run_id",
    "sample_id",
    "object_type",
    "object_id",
    "object_id_namespace",
    "geometry_source",
    "projection_label_id",
    "overlap_preserving",
    "review_status",
    "mask_sha256",
    "label_mask_sha256",
    "projection_lift_policy",
    "sample_package_fingerprint",
    "sample_payload_fingerprint",
)

RELATIONSHIPS_COLUMNS = (
    "measurement_run_id",
    "sample_id",
    "edge_kind",
    "source_role",
    "source_object_type",
    "source_object_id",
    "source_object_id_namespace",
    "target_role",
    "target_object_type",
    "target_object_id",
    "target_object_id_namespace",
    "directed",
    "relationship_state",
    "assignment_source",
    "review_status",
    "scope",
    "distance_um",
    "score",
    "confidence",
    "point_row_px",
    "point_col_px",
    "point_status",
    "source_recipe_id",
    "source_model_profile_id",
    "sample_annotator",
    "source_package_fingerprint",
    "source_payload_fingerprint",
)

MEASUREMENT_RUNS_COLUMNS = (
    "measurement_run_id",
    "sample_id",
    "graph_contract_id",
    "graph_contract_version",
    "tool_version",
    "timestamp_utc",
    "measurement_profile_id",
    "measurement_profile_fingerprint",
    "nucleus_measurement_contract_id",
    "nucleus_measurement_contract_version",
    "per_cilium_measurement_contract_version",
    "pixel_size_um",
    "pixel_size_um_source",
    "image_sha256",
    "mask_sha256",
    "sample_package_fingerprint",
    "sample_payload_fingerprint",
)

MEASUREMENTS_LONG_COLUMNS = (
    "measurement_run_id",
    "sample_id",
    "object_type",
    "object_id",
    "object_id_namespace",
    "compartment_id",
    "channel_index",
    "channel_marker_id",
    "measurement_id",
    "axis_name",
    "axis_value",
    "axis_unit",
    "bin_index",
    "coordinate_frame",
    "value",
    "unit",
    "status",
    "status_reason",
    "source_table",
    "source_column",
)

QUALITY_CONTROL_COLUMNS = (
    "measurement_run_id",
    "sample_id",
    "object_type",
    "object_id",
    "object_id_namespace",
    "measurement_id",
    "status",
    "reason",
    "source_table",
    "source_column",
)


@dataclass(frozen=True)
class ScalarMigration:
    """Mapping from a wide scalar column to a long measurement row."""

    measurement_id: str
    quantity: str
    unit: str
    status_column: str
    reason_column: str
    value_kind: str = "scalar"
    channel_marker_id_source: str | None = None
