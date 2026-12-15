"""The per-cilium row and long-form profile rows a measurement profile implies.

The column set of ``per_cilium.csv`` and ``per_cilium_profiles.csv`` follows
from the profile (:func:`measurement_columns_for_profile`,
:func:`profile_columns_for_profile`); :func:`validate_measurement_profile_config`
refuses a profile before any row is written; :func:`row_from_execution_result`
flattens one cilium's executed estimators into its row.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import numpy as np

import ciliascope
from ciliascope.contracts.measurement_output import (
    _EXECUTABLE_QUANTITIES,
    is_non_numeric_scalar_column,
    CORE_PER_CILIUM_COLUMNS,
    PER_CILIUM_MEASUREMENT_CONTRACT_VERSION,
    PER_CILIUM_PROFILE_COLUMNS,
    MeasurementQuantityStatus,
    ObjectEdgeContact,
)
from ciliascope.contracts.measurement_profile import (
    ALL_QUANTITIES,
    EXCLUDED_BY_COLUMN,
    FALLBACK_BASE_DESIGNATION_SOURCE,
    NOT_MEASURED_ESTIMATOR_ID,
    MeasurementProfile,
    cilium_length_exclusion_reason,
    edge_exclusion_reasons,
    joined_exclusion_reasons,
)
from ciliascope.contracts.measurement_roles import MeasurementRoleBinding
from ciliascope.contracts.signal_scalars import (
    BACKGROUND_SUBTRACTED_RATIO_IDS,
    END_ENRICHMENT_REASON_COLUMN,
    END_ENRICHMENT_REGION_IDS,
    NO_SAMPLED_PATH_REASON,
    SIGNAL_SCALAR_IDS,
    end_enrichment_column,
    signal_outcome_columns,
    signal_scalar_column,
)
from ciliascope.contracts.within_mask_scalars import (
    WITHIN_MASK_ROLE_KIND,
    WITHIN_MASK_SCALAR_IDS,
    within_mask_outcome_columns,
    within_mask_scalar_column,
)
from ciliascope.contracts.background_subtracted_scalars import (
    BACKGROUND_PARAMETER_KEYS,
    BACKGROUND_SUBTRACTED_QUANTITY,
    BACKGROUND_SUBTRACTED_ROLE_KIND,
    BACKGROUND_SUBTRACTED_SCALAR_IDS,
    PER_UM_ID,
    SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS,
    SUBTRACTED_TOTAL_ID,
    background_outcome_columns,
    background_subtracted_column,
    binned_profile_outcome_columns,
    ratio_column,
)
from ciliascope.measurement.end_scalars import (
    BASE_WINDOW_MEAN_KEY,
    TIP_WINDOW_MEAN_KEY,
    background_median_au,
    centerline_end_scalars,
)
from ciliascope.measurement.local_background_payload import LocalBackgroundEstimate
from ciliascope.errors import InputRefusal
from ciliascope.measurement._row_helpers import (
    assign_if_present,
    copy_declared_scalars,
    python_scalar,
)
from ciliascope.measurement.estimators.builtins import ensure_builtin_estimators_registered
from ciliascope.measurement.path_provider import skeleton_path_sha256
from ciliascope.measurement.payload_validation import (
    _timestamp_now_utc,
    _validate_parent_assignment_state,
    _validate_timestamp_utc,
)
from ciliascope.measurement.registry import (
    UnregisteredEstimator,
    build_estimator,
    describe_estimator,
)
from ciliascope.measurement.estimator_execution import MeasurementExecutionResult
from ciliascope.numerics.curvature.aggregates import compute_curvature_aggregate_scalars
from ciliascope.numerics.geometry.path import cumulative_chord_length_um, resample_uniform
from ciliascope.numerics.intensity.end_enrichment import validate_end_window_um
from ciliascope.numerics.intensity.profile_stats import compute_intensity_profile_descriptors
from ciliascope.numerics.length.tortuosity import compute_tortuosity
from ciliascope.numerics.width import compute_width_summary
from ciliascope.numerics.width.aggregates import compute_width_aggregate_scalars


def measurement_columns_for_profile(profile: MeasurementProfile) -> tuple[str, ...]:
    """Return per-cilium CSV columns implied by a measurement profile."""

    ensure_builtin_estimators_registered()
    columns = list(CORE_PER_CILIUM_COLUMNS)
    for quantity in ALL_QUANTITIES:
        columns.append(f"{quantity}_status")
        columns.append(f"{quantity}_reason_code")
        columns.append(f"{quantity}_error")

    seen = set(columns)
    for quantity in ALL_QUANTITIES:
        schema = _schema_for_profile_quantity(profile, quantity)
        if schema is None:
            continue
        for column in schema.scalar_columns:
            if column not in seen:
                columns.append(column)
                seen.add(column)
    for column in _segmentation_binned_profile_columns(profile):
        columns.append(column)
        seen.add(column)
    for binding in profile.role_bindings:
        marker_columns = [*role_binding_value_columns(binding)]
        marker_columns.extend(role_binding_status_columns(binding))
        for column in marker_columns:
            if column not in seen:
                columns.append(column)
                seen.add(column)
    return tuple(columns)


def _segmentation_binned_profile_columns(profile: MeasurementProfile) -> tuple[str, ...]:
    """The outcome columns of the segmentation channel's binned profile, if measured.

    The binned profile needs a centerline and a base the specimen determined,
    which the background scalars do not, so it records its own outcome beside
    the quantity's status columns.
    """

    if not measures_background_subtracted_intensity(profile):
        return ()
    return SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS


def measures_background_subtracted_intensity(profile: MeasurementProfile) -> bool:
    """Whether the profile measures the segmentation channel's local background."""

    estimator = profile.estimators[BACKGROUND_SUBTRACTED_QUANTITY]
    return estimator.estimator_id != NOT_MEASURED_ESTIMATOR_ID


def role_binding_value_columns(binding: MeasurementRoleBinding) -> tuple[str, ...]:
    """The marker-suffixed per-cilium value columns one role binding fills."""

    if binding.role_kind == BACKGROUND_SUBTRACTED_ROLE_KIND:
        return (
            *(
                background_subtracted_column(scalar_id, binding.marker_id)
                for scalar_id in BACKGROUND_SUBTRACTED_SCALAR_IDS
            ),
            ratio_column(binding.marker_id),
        )
    if binding.role_kind == WITHIN_MASK_ROLE_KIND:
        return tuple(
            within_mask_scalar_column(scalar_id, binding.marker_id)
            for scalar_id in WITHIN_MASK_SCALAR_IDS
        )
    return (
        *(signal_scalar_column(scalar_id, binding.marker_id) for scalar_id in SIGNAL_SCALAR_IDS),
        *(
            end_enrichment_column(column_id, binding.marker_id)
            for column_id in (*END_ENRICHMENT_REGION_IDS, END_ENRICHMENT_REASON_COLUMN)
        ),
    )


def role_binding_outcome_columns(binding: MeasurementRoleBinding) -> tuple[str, str]:
    """The ``(status, reason)`` columns one role binding records its outcome in.

    A marker reduced over the mask and the same marker profiled along the
    centerline fail for different reasons (the mask reduction needs no
    centerline), so each role kind has its own pair.
    """

    if binding.role_kind == BACKGROUND_SUBTRACTED_ROLE_KIND:
        return background_outcome_columns(binding.marker_id)
    if binding.role_kind == WITHIN_MASK_ROLE_KIND:
        return within_mask_outcome_columns(binding.marker_id)
    return signal_outcome_columns(binding.marker_id)


def role_binding_status_columns(binding: MeasurementRoleBinding) -> tuple[str, ...]:
    """Every outcome column one role binding writes.

    A marker's local background records one outcome for its scalars and a
    second for its binned profile, which also needs a centerline and a
    determined base; every other role kind records one.
    """

    columns = role_binding_outcome_columns(binding)
    if binding.role_kind == BACKGROUND_SUBTRACTED_ROLE_KIND:
        return (*columns, *binned_profile_outcome_columns(binding.marker_id))
    return columns


def _signal_outcome_columns_for_profile(profile: MeasurementProfile) -> frozenset[str]:
    """The per-marker outcome columns, which are statuses and not measurements."""

    return frozenset(
        column
        for binding in profile.role_bindings
        for column in role_binding_status_columns(binding)
    ) | frozenset(_segmentation_binned_profile_columns(profile))


def profile_columns_for_profile(profile: MeasurementProfile) -> tuple[str, ...]:
    """Return long-form profile columns when any estimator emits a profile."""

    ensure_builtin_estimators_registered()
    for quantity in ALL_QUANTITIES:
        schema = _schema_for_profile_quantity(profile, quantity)
        if schema is None:
            continue
        if schema.profile_columns:
            return PER_CILIUM_PROFILE_COLUMNS
    if measures_background_subtracted_intensity(profile):
        # Each channel's grown region binned base to tip.
        return PER_CILIUM_PROFILE_COLUMNS
    return ()


def validate_measurement_profile_config(profile: MeasurementProfile) -> list[str]:
    """Validate estimator ids and parameter blocks for a cilium profile.

    Returns the executable quantities requested by the profile. This is
    the same profile preflight used by the measurement writer before it
    starts emitting CSV rows.
    """

    requested_quantities = _requested_quantities_for_profile(profile)
    _validate_profile_estimator_configs(profile, requested_quantities)
    _validate_role_binding_dependencies(profile, requested_quantities)
    return requested_quantities


def _validate_role_binding_dependencies(
    profile: MeasurementProfile,
    requested_quantities: list[str],
) -> None:
    """Refuse role bindings whose required quantities the profile does not measure.

    The sampled centerline a cilium-centerline binding profiles its channel
    along is oriented base->tip from the tip_base designation; without a
    measured tip_base there is no oriented arclength axis to sample against.
    The cilium's own intensity_profile is not required: the centerline is
    derived from the mask geometry and the base/tip designation alone. A
    background-subtracted binding needs ``background_subtracted_intensity``,
    ``length`` and ``tip_base`` measured, and the same four background
    lengths as the profile's own estimator. Each unmet dependency is a
    ``ValueError`` before any row is written, rather than a silent empty
    result.
    """

    needs_centerline = any(
        binding.geometry == "cilium-centerline" for binding in profile.role_bindings
    )
    if needs_centerline and "tip_base" not in requested_quantities:
        raise ValueError(
            "a cilium-centerline measurement-role binding requires the tip_base "
            "quantity to be measured: it designates the base->tip orientation of "
            "the sampled centerline the declared channel is profiled along"
        )
    # A marker's local background is divided by the cilium's length, binned
    # along its oriented centerline, and set against the segmentation
    # channel's background-subtracted total, so all three must be measured.
    if any(
        binding.role_kind == BACKGROUND_SUBTRACTED_ROLE_KIND for binding in profile.role_bindings
    ):
        missing = [
            quantity
            for quantity in (BACKGROUND_SUBTRACTED_QUANTITY, "length", "tip_base")
            if quantity not in requested_quantities
        ]
        if missing:
            raise ValueError(
                "a background_subtracted_intensity measurement-role binding requires "
                f"the quantities {missing} to be measured: the marker's subtracted "
                "total is divided by the cilium's length, binned along its oriented "
                "centerline, and divided by the segmentation channel's subtracted total"
            )
        # The ratio sets two channels' totals over one grown region against
        # each other, so every channel's region and ring are built at the same
        # four lengths.
        own = profile.estimators[BACKGROUND_SUBTRACTED_QUANTITY].parameters
        for binding in profile.role_bindings:
            if binding.role_kind != BACKGROUND_SUBTRACTED_ROLE_KIND:
                continue
            differing = [
                key
                for key in BACKGROUND_PARAMETER_KEYS
                if binding.parameters.get(key) != own.get(key)
            ]
            if differing:
                raise ValueError(
                    "a background_subtracted_intensity binding for "
                    f"{binding.marker_id!r} sets {differing} apart from the "
                    "profile's background_subtracted_intensity estimator; every "
                    "channel of a cilium is measured over the same grown region "
                    "and ring, so the lengths must match"
                )


def _cilium_exclusion(
    profile: MeasurementProfile, contact: ObjectEdgeContact | None
) -> str | None:
    """The cilium's ``excluded_by`` value under the profile's excluded edges."""

    excluded_edges = profile.field_aggregator.excluded_edges
    if not excluded_edges:
        return None
    if contact is None:
        raise ValueError(
            "the measurement profile leaves out cilia touching the "
            f"{', '.join(excluded_edges)} image edge(s), but this cilium's edge "
            "contact was not determined"
        )
    return edge_exclusion_reasons(object_edge_sides(contact), excluded_edges)


def object_edge_sides(contact: ObjectEdgeContact) -> dict[str, bool]:
    """``contact`` as a mapping from each image side to whether it is touched."""

    return {
        "top": contact.touches_top_edge,
        "bottom": contact.touches_bottom_edge,
        "left": contact.touches_left_edge,
        "right": contact.touches_right_edge,
    }


def row_from_execution_result(
    *,
    profile: MeasurementProfile,
    result: MeasurementExecutionResult,
    sample_id: str,
    cilium_id: int,
    annotator: str | None,
    pixel_size_um: float,
    image_sha256: str,
    mask_sha256: str,
    parent_nucleus_id: int | None,
    distance_to_parent_nucleus_um: float | None,
    parent_nucleus_id_correction_scope: str | None,
    skeleton_status: str,
    cilium_label_id: int | None = None,
    distance_to_parent_nucleus_boundary_um: float | None = None,
    allow_missing_parent_boundary_distance: bool = False,
    is_orphan: bool | None = None,
    parent_assignment_source: str | None = None,
    slide_id: str | None = None,
    pixel_size_um_source: str | None = None,
    sample_package_fingerprint: str | None = None,
    sample_payload_fingerprint: str | None = None,
    nucleus_mask_sha256: str | None = None,
    cilium_object_mask_sha256: str | None = None,
    cilium_edge_contact: ObjectEdgeContact | None = None,
    parent_nucleus_edge_contact: ObjectEdgeContact | None = None,
    parent_link_base_inference_hash: str | None = None,
    parent_link_predicted_confidence: str | None = None,
    parent_assignment_recipe_id: str | None = None,
    cilium_mask_producing_model_id: str | None = None,
    nucleus_mask_producing_model_id: str | None = None,
    skeleton_error: str | None = None,
    image_channel_index: int | None = None,
    image_channel_marker_id: str | None = None,
    path_source: str | None = None,
    path_source_sha256: str | None = None,
    timestamp_utc: str | None = None,
    quantity_statuses: Mapping[str, MeasurementQuantityStatus] | None = None,
    path: np.ndarray | None = None,
) -> dict[str, object]:
    """Flatten one runtime result into a per-cilium CSV row."""

    parent_assignment_source = _validate_parent_assignment_state(
        parent_nucleus_id=parent_nucleus_id,
        is_orphan=is_orphan,
        parent_assignment_source=parent_assignment_source,
        distance_to_parent_nucleus_um=distance_to_parent_nucleus_um,
        distance_to_parent_nucleus_boundary_um=(distance_to_parent_nucleus_boundary_um),
        allow_missing_parent_boundary_distance=allow_missing_parent_boundary_distance,
        parent_nucleus_id_correction_scope=parent_nucleus_id_correction_scope,
        annotator=annotator,
        parent_link_base_inference_hash=parent_link_base_inference_hash,
        parent_link_predicted_confidence=parent_link_predicted_confidence,
    )
    columns = measurement_columns_for_profile(profile)
    row: dict[str, object] = {column: None for column in columns}
    row.update(
        {
            "sample_id": sample_id,
            "cilium_id": int(cilium_id),
            "cilium_label_id": int(cilium_id if cilium_label_id is None else cilium_label_id),
            "annotator": annotator,
            "slide_id": slide_id,
            "pixel_size_um": float(pixel_size_um),
            "pixel_size_um_source": pixel_size_um_source,
            "image_sha256": image_sha256,
            "mask_sha256": mask_sha256,
            "cilium_object_mask_sha256": cilium_object_mask_sha256,
            "sample_package_fingerprint": sample_package_fingerprint,
            "sample_payload_fingerprint": sample_payload_fingerprint,
            "nucleus_mask_sha256": nucleus_mask_sha256,
            "cilium_touches_top_edge": (
                None if cilium_edge_contact is None else cilium_edge_contact.touches_top_edge
            ),
            "cilium_touches_bottom_edge": (
                None if cilium_edge_contact is None else cilium_edge_contact.touches_bottom_edge
            ),
            "cilium_touches_left_edge": (
                None if cilium_edge_contact is None else cilium_edge_contact.touches_left_edge
            ),
            "cilium_touches_right_edge": (
                None if cilium_edge_contact is None else cilium_edge_contact.touches_right_edge
            ),
            EXCLUDED_BY_COLUMN: _cilium_exclusion(profile, cilium_edge_contact),
            "parent_nucleus_touches_top_edge": (
                None
                if parent_nucleus_edge_contact is None
                else parent_nucleus_edge_contact.touches_top_edge
            ),
            "parent_nucleus_touches_bottom_edge": (
                None
                if parent_nucleus_edge_contact is None
                else parent_nucleus_edge_contact.touches_bottom_edge
            ),
            "parent_nucleus_touches_left_edge": (
                None
                if parent_nucleus_edge_contact is None
                else parent_nucleus_edge_contact.touches_left_edge
            ),
            "parent_nucleus_touches_right_edge": (
                None
                if parent_nucleus_edge_contact is None
                else parent_nucleus_edge_contact.touches_right_edge
            ),
            "image_channel_index": (
                None if image_channel_index is None else int(image_channel_index)
            ),
            "image_channel_marker_id": image_channel_marker_id,
            "measurement_profile_fingerprint": result.measurement_profile_fingerprint,
            "per_cilium_measurement_contract_version": (
                PER_CILIUM_MEASUREMENT_CONTRACT_VERSION
            ),
            "tool_version": ciliascope.provenance_version,
            "timestamp_utc": _validate_timestamp_utc(
                timestamp_utc or _timestamp_now_utc(),
                field_name="timestamp_utc",
            ),
            "parent_nucleus_id": parent_nucleus_id,
            "is_orphan": is_orphan,
            "parent_assignment_source": parent_assignment_source,
            "parent_assignment_recipe_id": parent_assignment_recipe_id,
            "cilium_mask_producing_model_id": cilium_mask_producing_model_id,
            "nucleus_mask_producing_model_id": nucleus_mask_producing_model_id,
            "distance_to_parent_nucleus_um": distance_to_parent_nucleus_um,
            "distance_to_parent_nucleus_boundary_um": (distance_to_parent_nucleus_boundary_um),
            "parent_nucleus_id_correction_scope": parent_nucleus_id_correction_scope,
            "parent_link_base_inference_hash": parent_link_base_inference_hash,
            "parent_link_predicted_confidence": parent_link_predicted_confidence,
            "skeleton_status": skeleton_status,
            "skeleton_path_sha256": skeleton_path_sha256(path) if path is not None else None,
            "skeleton_path_source": path_source,
            "skeleton_path_source_sha256": path_source_sha256,
        }
    )

    statuses = _initial_quantity_statuses(result)
    for quantity, status in dict(quantity_statuses or {}).items():
        statuses[quantity] = status
    if skeleton_status == "provided":
        statuses["skeleton_path"] = MeasurementQuantityStatus(status="ok")
    elif skeleton_status == "failed_input":
        statuses["skeleton_path"] = MeasurementQuantityStatus(
            status="failed_input",
            reason_code="missing_path",
            error=skeleton_error or "path provider did not supply a valid cilium path",
        )
    for quantity in ALL_QUANTITIES:
        status = statuses[quantity]
        row[f"{quantity}_status"] = status.status
        row[f"{quantity}_reason_code"] = status.reason_code
        row[f"{quantity}_error"] = status.error

    row.update(
        scalar_measurements_from_execution_result(
            profile=profile,
            result=result,
            path=path,
            pixel_size_um=pixel_size_um,
        )
    )
    # The minimum cilium length is judged on the length_um this row reports,
    # once the measurements are in it; its reason follows any edge reason.
    row[EXCLUDED_BY_COLUMN] = joined_exclusion_reasons(
        row[EXCLUDED_BY_COLUMN],
        cilium_length_exclusion_reason(
            row.get("length_um") if row.get("length_status") == "ok" else None,
            profile.field_aggregator.minimum_cilium_length_um,
        ),
    )
    return row


def scalar_measurements_from_execution_result(
    *,
    profile: MeasurementProfile,
    result: MeasurementExecutionResult,
    path: np.ndarray | None,
    pixel_size_um: float,
) -> dict[str, object]:
    """Return one object's measured scalar columns, without row provenance.

    This is the measured content of a per-cilium row (`length_um`, the
    curvature aggregates, the width aggregates, `orientation_deg`, and the
    rest), separated from the identity, provenance, and status columns that
    surround it in the CSV. :func:`row_from_execution_result` builds a row by
    adding those columns around this dictionary.

    A caller that needs to compare two masks' measurements rather than record
    one mask's measurements uses this directly, so the compared quantity is
    produced by the same flattening the analysis reports and not by a second
    derivation that could drift from it.
    """

    # The flattening writes only into columns the profile declares, so the
    # target starts as the profile's full column set. The identity and status
    # columns are stripped again before returning, both because they are not
    # measurements and because returning them as ``None`` would let a caller
    # merging this dictionary overwrite the real values it already holds.
    scalars: dict[str, object] = {
        column: None for column in measurement_columns_for_profile(profile)
    }
    # The segmentation channel's local background, which its tip, base and
    # shaft ratios are taken above. The background quantity is flattened after
    # the intensity profile, so it is read off the result here.
    background = result.results.get(BACKGROUND_SUBTRACTED_QUANTITY)
    segmentation_background_au = background_median_au(
        background.payload
        if background is not None and isinstance(background.payload, Mapping)
        else None
    )
    for quantity in ALL_QUANTITIES:
        if quantity not in result.results:
            continue
        _flatten_quantity_payload(
            scalars,
            profile=profile,
            quantity=quantity,
            estimator_id=result.results[quantity].estimator_id,
            payload=result.results[quantity].payload,
            path=path,
            pixel_size_um=pixel_size_um,
            segmentation_background_au=segmentation_background_au,
        )
    _flatten_path_only_scalars(scalars, profile=profile, path=path)
    status_columns = {
        column
        for quantity in ALL_QUANTITIES
        for column in (
            f"{quantity}_status",
            f"{quantity}_reason_code",
            f"{quantity}_error",
        )
    }
    status_columns |= _signal_outcome_columns_for_profile(profile)
    return {
        column: value
        for column, value in scalars.items()
        if column not in CORE_PER_CILIUM_COLUMNS and column not in status_columns
    }


def _requested_quantities_for_profile(profile: MeasurementProfile) -> list[str]:
    ensure_builtin_estimators_registered()
    requested: list[str] = []
    for quantity in ALL_QUANTITIES:
        if quantity not in _EXECUTABLE_QUANTITIES:
            continue
        schema = _schema_for_profile_quantity(profile, quantity)
        if schema is None:
            continue
        if schema.scalar_columns or schema.profile_columns:
            requested.append(quantity)
    return requested


def _validate_profile_estimator_configs(
    profile: MeasurementProfile,
    quantities: list[str],
) -> None:
    dependencies = runtime_dependencies_for_quantities(profile, quantities)
    validation_quantities = list(dict.fromkeys([*quantities, *dependencies]))
    for quantity in validation_quantities:
        estimator = profile.estimators[quantity]
        if quantity in dependencies:
            schema = _schema_for_profile_quantity(profile, quantity)
            if not schema.scalar_columns and not schema.profile_columns:
                required_by = ", ".join(sorted(dependencies[quantity]))
                raise ValueError(
                    "measurement profile has invalid estimator dependency "
                    f"{required_by} requires {quantity}"
                )
        try:
            build_estimator(estimator)
        except InputRefusal:
            # Already a sentence naming the estimator and what the profile
            # states wrongly.
            raise
        except Exception as exc:
            raise ValueError(
                "measurement profile has invalid estimator configuration "
                f"{quantity}/{estimator.estimator_id}: {exc}"
            ) from exc


def runtime_dependencies_for_quantities(
    profile: MeasurementProfile,
    quantities: list[str],
) -> dict[str, set[str]]:
    """Map each quantity some of ``quantities`` cannot run without to those that need it.

    ``intensity_profile`` and ``orientation`` are read base to tip and need
    ``tip_base``; ``background_subtracted_intensity`` needs ``length`` and
    ``tip_base``; ``distribution_shape`` under any estimator but
    ``generic_minimal`` needs ``intensity_profile`` and ``tip_base``.
    """
    dependencies: dict[str, set[str]] = {}
    if "intensity_profile" in quantities:
        dependencies.setdefault("tip_base", set()).add("intensity_profile")
    if "orientation" in quantities:
        dependencies.setdefault("tip_base", set()).add("orientation")
    if BACKGROUND_SUBTRACTED_QUANTITY in quantities:
        # The total per micrometre divides by the measured length, and the
        # binned profile runs along the centerline oriented base to tip.
        dependencies.setdefault("length", set()).add(BACKGROUND_SUBTRACTED_QUANTITY)
        dependencies.setdefault("tip_base", set()).add(BACKGROUND_SUBTRACTED_QUANTITY)
    if "distribution_shape" in quantities:
        estimator_id = profile.estimators["distribution_shape"].estimator_id
        if estimator_id != "generic_minimal":
            dependencies.setdefault("intensity_profile", set()).add("distribution_shape")
            dependencies.setdefault("tip_base", set()).add("distribution_shape")
    return dependencies


def _schema_for_profile_quantity(
    profile: MeasurementProfile,
    quantity: str,
):
    estimator = profile.estimators[quantity]
    try:
        return describe_estimator(quantity, estimator.estimator_id)
    except UnregisteredEstimator as exc:
        raise ValueError(str(exc)) from exc


def _profile_rows_from_execution_result(
    profile: MeasurementProfile,
    result: MeasurementExecutionResult,
    *,
    sample_id: str,
    cilium_id: int,
    path: np.ndarray,
    pixel_size_um: float,
    marker_id: str | None,
) -> list[dict[str, object]]:
    # ``marker_id`` names the channel these profile rows were sampled from:
    # the cilium image channel's marker for the estimator-driven profiles here.
    # It threads onto every long-form row so a second channel profiled along
    # the same centerline (a declared role binding) does not collide with these
    # on ``measurement_id``.
    rows: list[dict[str, object]] = []
    for quantity, executed in result.results.items():
        try:
            schema = describe_estimator(quantity, executed.estimator_id)
        except KeyError:
            continue
        if not schema.profile_columns:
            continue
        estimator = profile.estimators[quantity]
        rows.extend(
            _profile_rows_for_payload(
                quantity=quantity,
                estimator_id=executed.estimator_id,
                estimator_parameters=estimator.parameters,
                profile_columns=schema.profile_columns,
                payload=executed.payload,
                sample_id=sample_id,
                cilium_id=cilium_id,
                path=path,
                pixel_size_um=pixel_size_um,
                marker_id=marker_id,
            )
        )
    return rows


def _profile_rows_for_payload(
    *,
    quantity: str,
    estimator_id: str,
    estimator_parameters: Mapping[str, object],
    profile_columns: tuple[str, ...],
    payload: object,
    sample_id: str,
    cilium_id: int,
    path: np.ndarray,
    pixel_size_um: float,
    marker_id: str | None,
) -> list[dict[str, object]]:
    if quantity == "intensity_profile" and isinstance(payload, Mapping):
        values = payload.get("profile_au")
        profile_path = payload.get("path_px")
        if values is None or profile_path is None:
            raise ValueError(
                f"{quantity}/{estimator_id} profile payload must include profile_au and path_px"
            )
        return _long_profile_rows(
            sample_id=sample_id,
            cilium_id=cilium_id,
            measurement_id=profile_columns[0],
            values=np.asarray(values, dtype=np.float64),
            path=np.asarray(profile_path, dtype=np.float64),
            pixel_size_um=pixel_size_um,
            marker_id=marker_id,
        )
    if quantity in {"width", "curvature"}:
        values = np.asarray(payload, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"{quantity}/{estimator_id} profile payload must be a 1-D array")
        aligned = _aligned_profile_path_and_offset_um(
            path=path,
            value_count=values.shape[0],
            pixel_size_um=pixel_size_um,
            quantity=quantity,
            estimator_id=estimator_id,
            estimator_parameters=estimator_parameters,
        )
        if aligned is None:
            raise ValueError(f"{quantity}/{estimator_id} profile length does not align with path")
        aligned_path, offset_um = aligned
        return _long_profile_rows(
            sample_id=sample_id,
            cilium_id=cilium_id,
            measurement_id=profile_columns[0],
            values=values,
            path=aligned_path,
            pixel_size_um=pixel_size_um,
            marker_id=marker_id,
            arclength_offset_um=offset_um,
        )
    if quantity == "tangent":
        values = np.asarray(payload, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError(
                f"{quantity}/{estimator_id} profile payload must be (N, 2), "
                f"got shape {values.shape}"
            )
        aligned = _aligned_profile_path_and_offset_um(
            path=path,
            value_count=values.shape[0],
            pixel_size_um=pixel_size_um,
            quantity=quantity,
            estimator_id=estimator_id,
            estimator_parameters=estimator_parameters,
        )
        if aligned is None:
            raise ValueError(f"{quantity}/{estimator_id} profile length does not align with path")
        aligned_path, offset_um = aligned
        rows: list[dict[str, object]] = []
        rows.extend(
            _long_profile_rows(
                sample_id=sample_id,
                cilium_id=cilium_id,
                measurement_id="tangent_row",
                values=values[:, 0],
                path=aligned_path,
                pixel_size_um=pixel_size_um,
                marker_id=marker_id,
                arclength_offset_um=offset_um,
            )
        )
        rows.extend(
            _long_profile_rows(
                sample_id=sample_id,
                cilium_id=cilium_id,
                measurement_id="tangent_col",
                values=values[:, 1],
                path=aligned_path,
                pixel_size_um=pixel_size_um,
                marker_id=marker_id,
                arclength_offset_um=offset_um,
            )
        )
        return rows
    if profile_columns:
        raise ValueError(
            f"{quantity}/{estimator_id} declares profile output but has no "
            "per-cilium profile serializer"
        )
    return []


def _long_profile_rows(
    *,
    sample_id: str,
    cilium_id: int,
    measurement_id: str,
    values: np.ndarray,
    path: np.ndarray,
    pixel_size_um: float,
    marker_id: str | None,
    arclength_offset_um: float = 0.0,
) -> list[dict[str, object]]:
    if values.ndim != 1 or path.ndim != 2 or path.shape[0] != values.shape[0]:
        raise ValueError("profile rows require one 2-D path point per 1-D measurement value")
    arclength_um = cumulative_chord_length_um(path, float(pixel_size_um)) + float(
        arclength_offset_um
    )
    return [
        {
            "sample_id": sample_id,
            "cilium_id": int(cilium_id),
            "marker_id": marker_id,
            "measurement_id": measurement_id,
            "arclength_um": float(arclength),
            "value": python_scalar(value),
        }
        for arclength, value in zip(arclength_um, values, strict=True)
    ]


def _aligned_profile_path_and_offset_um(
    *,
    path: np.ndarray,
    value_count: int,
    pixel_size_um: float,
    quantity: str,
    estimator_id: str,
    estimator_parameters: Mapping[str, object],
) -> tuple[np.ndarray, float] | None:
    path_array = np.asarray(path, dtype=np.float64)
    if path_array.ndim != 2 or path_array.shape[1] != 2:
        return None
    if value_count <= 0:
        return None
    if (
        quantity == "curvature" and estimator_id == "whittaker"
    ) or (quantity == "tangent" and estimator_id == "whittaker"):
        path_array = np.asarray(
            resample_uniform(path_array, path_array.shape[0]),
            dtype=np.float64,
        )
    missing_points = path_array.shape[0] - int(value_count)
    if missing_points < 0:
        return None
    trim_start = _profile_trim_start(
        quantity=quantity,
        estimator_id=estimator_id,
        estimator_parameters=estimator_parameters,
        path_length=path_array.shape[0],
        value_count=int(value_count),
        missing_points=missing_points,
    )
    trim_end = missing_points - trim_start
    aligned_path = path_array[trim_start:] if trim_end == 0 else path_array[trim_start:-trim_end]
    if aligned_path.shape[0] != int(value_count):
        return None
    cumulative_um = cumulative_chord_length_um(path_array, float(pixel_size_um))
    return aligned_path, float(cumulative_um[trim_start])


def _profile_trim_start(
    *,
    quantity: str,
    estimator_id: str,
    estimator_parameters: Mapping[str, object],
    path_length: int,
    value_count: int,
    missing_points: int,
) -> int:
    if quantity == "curvature" and estimator_id == "amle_circle":
        window_size = estimator_parameters.get("window_size")
        if (
            isinstance(window_size, int)
            and not isinstance(window_size, bool)
            and value_count == path_length - window_size + 1
        ):
            return window_size // 2
    if quantity == "curvature" and estimator_id == "bspline":
        trim_k = estimator_parameters.get("trim_k")
        if (
            isinstance(trim_k, int)
            and not isinstance(trim_k, bool)
            and value_count == path_length - 2 * trim_k
        ):
            return trim_k
    if quantity == "tangent" and estimator_id == "bspline":
        trim_k = estimator_parameters.get("trim_k")
        if (
            isinstance(trim_k, int)
            and not isinstance(trim_k, bool)
            and value_count == path_length - 2 * trim_k
        ):
            return trim_k
    return missing_points // 2


def _scalar_measurement_columns(profile: MeasurementProfile) -> tuple[str, ...]:
    columns = measurement_columns_for_profile(profile)
    status_columns = {
        column
        for quantity in ALL_QUANTITIES
        for column in (
            f"{quantity}_status",
            f"{quantity}_reason_code",
            f"{quantity}_error",
        )
    }
    status_columns |= _signal_outcome_columns_for_profile(profile)
    return tuple(
        column
        for column in columns
        if column not in CORE_PER_CILIUM_COLUMNS
        and column not in status_columns
        and not is_non_numeric_scalar_column(column)
    )


def _profile_declares_scalar(
    profile: MeasurementProfile,
    quantity: str,
    column: str,
) -> bool:
    schema = _schema_for_profile_quantity(profile, quantity)
    return schema is not None and column in schema.scalar_columns


def _flatten_path_only_scalars(
    row: dict[str, object],
    *,
    profile: MeasurementProfile,
    path: np.ndarray | None,
) -> None:
    """Fill scalars derived from the supplied path alone.

    ``tortuosity`` here is arclength over endpoint chord, both taken
    from the raw path the runtime supplied. None of the built-in length
    estimators declares this column; it exists for an externally
    registered estimator that wants the raw-path ratio.

    It is *not* the reciprocal of the ``straightness_dimensionless``
    that the built-in length estimators report. Those take both terms
    from the curve each estimator actually measured (the smoothed
    polyline or the fitted spline), so the two agree only for an
    estimator that does no smoothing.
    """

    if path is None:
        return
    if _profile_declares_scalar(profile, "length", "tortuosity"):
        assign_if_present(
            row,
            "tortuosity",
            compute_tortuosity(np.asarray(path, dtype=np.float64)),
            overwrite=True,
        )


def _endpoint_fraction_for_intensity_summaries(profile: MeasurementProfile) -> float:
    estimator = profile.estimators["intensity_profile"]
    raw = estimator.parameters.get("endpoint_fraction")
    if raw is None:
        raise ValueError(
            "intensity_profile estimator parameters must include "
            "endpoint_fraction to compute base/tip intensity summaries"
        )
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise TypeError(f"endpoint_fraction must be a real number, got {type(raw).__name__}")
    endpoint_fraction = float(raw)
    if not np.isfinite(endpoint_fraction) or not 0.0 < endpoint_fraction <= 0.5:
        raise ValueError(f"endpoint_fraction must lie in (0, 0.5], got {endpoint_fraction!r}")
    return endpoint_fraction


def _end_window_um_for_intensity_summaries(profile: MeasurementProfile) -> float:
    estimator = profile.estimators["intensity_profile"]
    raw = estimator.parameters.get("end_window_um")
    if raw is None:
        raise ValueError(
            "intensity_profile estimator parameters must include "
            "end_window_um to compute the tip, base and shaft ratios"
        )
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise TypeError(f"end_window_um must be a real number, got {type(raw).__name__}")
    return validate_end_window_um(raw)


def _curvature_noise_sigma_floor_um(profile: MeasurementProfile) -> float:
    estimator = profile.estimators["curvature"]
    raw = estimator.parameters.get("noise_sigma_floor_um")
    if raw is None:
        raise ValueError(
            "curvature estimator parameters must include "
            "noise_sigma_floor_um to compute aggregate scalars"
        )
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise TypeError(
            "noise_sigma_floor_um must be a real number, "
            f"got {type(raw).__name__}"
        )
    value = float(raw)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(
            "noise_sigma_floor_um must be a non-negative finite value, "
            f"got {raw!r}"
        )
    return value


def _initial_quantity_statuses(
    result: MeasurementExecutionResult,
) -> dict[str, MeasurementQuantityStatus]:
    statuses = {
        quantity: MeasurementQuantityStatus(
            status="skipped",
            reason_code="not_requested",
        )
        for quantity in ALL_QUANTITIES
    }
    for quantity, executed in result.results.items():
        statuses[quantity] = MeasurementQuantityStatus(status="ok")
        if isinstance(executed.payload, LocalBackgroundEstimate) and executed.payload.ring_empty:
            # No pixel lies in the ring clear of every cilium's grown region,
            # so the cilium has no local background: the subtracted values are
            # blank and the status says why, while the raw grown-region total,
            # the pixel counts and the edge fractions are still reported.
            statuses[quantity] = MeasurementQuantityStatus(
                status="failed_computation",
                reason_code="ring_empty",
                error="no pixel of the background ring lies clear of every cilium",
            )
    return statuses


def _flatten_quantity_payload(
    row: dict[str, object],
    *,
    profile: MeasurementProfile,
    quantity: str,
    estimator_id: str,
    payload: object,
    path: np.ndarray | None,
    pixel_size_um: float,
    segmentation_background_au: float | None,
) -> None:
    schema = describe_estimator(quantity, estimator_id)
    copied_declared_scalars = False
    if isinstance(payload, Mapping):
        copied_declared_scalars = copy_declared_scalars(
            row,
            payload,
            allowed_columns=schema.scalar_columns,
        )
    if quantity == "length":
        if isinstance(payload, Mapping) and not copied_declared_scalars:
            raise ValueError(f"{quantity}/{estimator_id} did not emit a declared scalar column")
        if not copied_declared_scalars:
            assign_if_present(row, "length_um", python_scalar(payload))
        return
    if quantity == "curvature":
        if copied_declared_scalars:
            return
        values = np.asarray(payload, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"{quantity}/{estimator_id} payload must be a 1-D array")
        estimator = profile.estimators[quantity]
        aligned = _aligned_profile_path_and_offset_um(
            path=path,
            value_count=values.shape[0],
            pixel_size_um=pixel_size_um,
            quantity=quantity,
            estimator_id=estimator_id,
            estimator_parameters=estimator.parameters,
        )
        if aligned is None:
            raise ValueError(f"{quantity}/{estimator_id} profile length does not align with path")
        aligned_path, offset_um = aligned
        arclength_um = cumulative_chord_length_um(
            aligned_path,
            float(pixel_size_um),
        ) + float(offset_um)
        scalars = compute_curvature_aggregate_scalars(
            values,
            arclength_um,
            pixel_size_um=float(pixel_size_um),
            noise_sigma_floor_um=_curvature_noise_sigma_floor_um(profile),
        )
        scalars = {
            key: (
                np.nan
                if key != "curvature_interior_refused_reason" and value is None
                else value
            )
            for key, value in scalars.items()
        }
        copy_declared_scalars(
            row,
            scalars,
            allowed_columns=schema.scalar_columns,
        )
        return
    if quantity == "width":
        if copied_declared_scalars:
            return
        values = np.asarray(payload, dtype=np.float64)
        if path is not None and values.size:
            ws = compute_width_summary(values, path)
            assign_if_present(row, "mean_width_um", ws["mean"])
            assign_if_present(row, "max_width_um", ws["max"])
            assign_if_present(row, "min_width_um", ws["min"])
            _assign_width_positional_aggregates(
                row,
                width_profile_um=values,
                path=path,
                pixel_size_um=pixel_size_um,
                endpoint_fraction=profile.estimators["width"].parameters["endpoint_fraction"],
                allowed_columns=schema.scalar_columns,
            )
        return
    if quantity == "intensity_profile" and isinstance(payload, Mapping):
        _flatten_intensity_payload(
            row,
            payload,
            measurement_profile=profile,
            allowed_columns=schema.scalar_columns,
            pixel_size_um=pixel_size_um,
            background_au=segmentation_background_au,
        )
        return
    if quantity == "tip_base" and isinstance(payload, Mapping):
        _flatten_tip_base_payload(row, payload)
        return
    if quantity == BACKGROUND_SUBTRACTED_QUANTITY:
        row[PER_UM_ID] = subtracted_total_per_um(
            payload.get(SUBTRACTED_TOTAL_ID) if isinstance(payload, Mapping) else None,
            row.get("length_um"),
        )
        return
    if quantity == "orientation":
        if copied_declared_scalars:
            return
        assign_if_present(row, "orientation_deg", python_scalar(payload))
        return
    if quantity == "distribution_shape" and isinstance(payload, Mapping):
        columns = payload.get("columns")
        if isinstance(columns, Mapping):
            copy_declared_scalars(
                row,
                columns,
                allowed_columns=schema.scalar_columns,
                overwrite=True,
            )
        return


def _assign_width_positional_aggregates(
    row: dict[str, object],
    *,
    width_profile_um: np.ndarray,
    path: np.ndarray,
    pixel_size_um: float,
    endpoint_fraction: float,
    allowed_columns: tuple[str, ...],
) -> None:
    """Reduce the per-point width profile to positional aggregate scalars.

    ``endpoint_fraction`` is the width estimator's declared share of
    arclength in the base and tip windows.

    The width estimator emits one width sample per centerline point, so the
    cumulative chord length of the same path supplies the arclength axis the
    width aggregate reducer integrates the base/middle/tip windows against. A profile
    too short or too coarsely sampled to resolve those windows leaves the
    aggregate columns absent for this row rather than fabricating a value;
    the per-point mean/max/min already written are unaffected.
    """
    path_array = np.asarray(path, dtype=np.float64)
    arclength_um = cumulative_chord_length_um(path_array, float(pixel_size_um))
    if arclength_um.shape[0] != width_profile_um.shape[0]:
        return
    try:
        scalars = compute_width_aggregate_scalars(
            width_profile_um, arclength_um, endpoint_fraction=endpoint_fraction
        )
    except ValueError:
        return
    scalars = {
        key: (np.nan if value is None else value)
        for key, value in scalars.items()
    }
    copy_declared_scalars(row, scalars, allowed_columns=allowed_columns)


def _assign_centerline_intensity_reductions(
    row: dict[str, object],
    descriptors: Mapping,
) -> None:
    """Fill the mean and the arclength integral of the centerline intensity.

    Both come from the same descriptor call that produces the
    coefficient of variation, so all three describe one sampled
    profile. The mean carries detector units; the integral carries
    detector units times micrometres, which its column name states.
    """

    assign_if_present(
        row,
        "mean_intensity_on_centerline_au",
        descriptors["centerline_mean_au"],
    )
    assign_if_present(
        row,
        "integrated_intensity_on_centerline_au_um",
        descriptors["centerline_integrated_au_um"],
    )


def _flatten_intensity_payload(
    row: dict[str, object],
    payload: Mapping,
    *,
    measurement_profile: MeasurementProfile,
    allowed_columns: tuple[str, ...],
    pixel_size_um: float,
    background_au: float | None,
) -> None:
    # intensity_cv is always written here from the intensity profile even when a
    # distribution_shape estimator also declares it. The quantities are applied
    # in ALL_QUANTITIES order, so this runs before distribution_shape, whose flattener
    # overwrites the value when it succeeds; when that estimator fails for a
    # cilium it writes nothing, and this value remains so the column and its
    # long-form row still carry the intensity profile's own coefficient of
    # variation instead of going blank.
    profile = payload.get("profile_au")
    path_px = payload.get("path_px")
    if profile is None:
        copy_declared_scalars(row, payload, allowed_columns=allowed_columns)
        return

    profile_array = np.asarray(profile, dtype=np.float64)
    if path_px is not None:
        path_array = np.asarray(path_px, dtype=np.float64)
        endpoint_fraction = _endpoint_fraction_for_intensity_summaries(measurement_profile)
        d = compute_intensity_profile_descriptors(
            profile_array,
            path_array,
            pixel_size_um,
            None,
            endpoint_fraction,
        )
        _assign_centerline_intensity_reductions(row, d)
        assign_if_present(row, "intensity_cv", d["cv"])
        assign_if_present(row, "n_peaks", d["peak_count"])
        # A payload that recorded no designation is not evidence of a
        # discriminated one. Defaulting to the tie-break leaves the ratios
        # that need a base blank rather than reporting them as though the
        # base had been determined from the specimen; the registered tip/base
        # estimator always records a source, so this is the floor for a payload
        # assembled some other way, not the ordinary path. A cell stays blank
        # rather than NaN because a blank is what the manifest's cell rule
        # reads as a cilium outside the ratio's scope; a NaN would be refused
        # as a malformed number.
        base_source = payload.get("base_source", FALLBACK_BASE_DESIGNATION_SOURCE)
        ends = centerline_end_scalars(
            profile_array,
            path_array,
            pixel_size_um,
            endpoint_fraction=endpoint_fraction,
            end_window_um=_end_window_um_for_intensity_summaries(measurement_profile),
            base_source=base_source,
            background_au=background_au,
        )
        assign_if_present(row, "base_intensity_au", ends[BASE_WINDOW_MEAN_KEY])
        assign_if_present(row, "tip_intensity_au", ends[TIP_WINDOW_MEAN_KEY])
        for column in (
            *BACKGROUND_SUBTRACTED_RATIO_IDS,
            *END_ENRICHMENT_REGION_IDS,
            END_ENRICHMENT_REASON_COLUMN,
        ):
            assign_if_present(row, column, ends[column])
    else:
        path_synth = np.column_stack(
            [
                np.zeros(profile_array.size, dtype=np.float64),
                np.arange(profile_array.size, dtype=np.float64),
            ]
        )
        # No sampled path came with the profile, so the samples are placed
        # one pixel apart along a straight line. That spacing is what the
        # sampler produces for a real centerline, and the coordinates are
        # in the same pixel space, so the pixel size converts the integral
        # to micrometres here exactly as it does above.
        d = compute_intensity_profile_descriptors(
            profile_array,
            path_synth,
            pixel_size_um,
            None,
            None,
        )
        _assign_centerline_intensity_reductions(row, d)
        assign_if_present(row, "intensity_cv", d["cv"])
        assign_if_present(row, "n_peaks", d["peak_count"])
        # The samples have no positions, so no window can be placed on them:
        # every ratio between regions of the cilium is blank for that reason.
        assign_if_present(row, END_ENRICHMENT_REASON_COLUMN, NO_SAMPLED_PATH_REASON)
    if "n_peaks" in payload:
        assign_if_present(row, "n_peaks", python_scalar(payload["n_peaks"]))


def _flatten_tip_base_payload(row: dict[str, object], payload: Mapping) -> None:
    base_endpoint = payload.get("base_endpoint")
    tip_endpoint = payload.get("tip_endpoint")
    if base_endpoint is not None:
        base = np.asarray(base_endpoint, dtype=np.float64)
        if base.shape == (2,):
            assign_if_present(row, "base_row_px", float(base[0]))
            assign_if_present(row, "base_col_px", float(base[1]))
    if tip_endpoint is not None:
        tip = np.asarray(tip_endpoint, dtype=np.float64)
        if tip.shape == (2,):
            assign_if_present(row, "tip_row_px", float(tip[0]))
            assign_if_present(row, "tip_col_px", float(tip[1]))
    if "base_source" in payload:
        assign_if_present(
            row,
            "base_designation_source",
            python_scalar(payload["base_source"]),
        )


def subtracted_total_per_um(subtracted_total_au: object, length_um: object) -> float | None:
    """A background-subtracted total divided by the cilium's length, or ``None``.

    Blank when either is missing or the length is not a positive finite
    number: a total per micrometre of a cilium with no measured length is
    undefined, not zero. The total keeps its sign.
    """

    if subtracted_total_au is None or length_um is None:
        return None
    length = float(length_um)
    if not math.isfinite(length) or length <= 0.0:
        return None
    return float(subtracted_total_au) / length
