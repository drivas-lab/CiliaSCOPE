"""Measure one sample: run the estimators and write the measurement bundle.

The per-sample drivers take a sample package (or an already loaded payload),
build the per-object runtime inputs from
:mod:`ciliascope.measurement.runtime_inputs`, execute the measurement
profile's estimators for every cilium and nucleus, and write the per-cilium,
per-nucleus, profile and per-field summary tables together, replacing any
earlier bundle in one step. Property summaries for the per-field table come
from :mod:`ciliascope.measurement.property_summaries`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

import ciliascope
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.contracts.measurement_graph import (
    GRAPH_OUTPUT_FILENAMES,
    MEASUREMENT_RUNS_FILENAME,
    MEASUREMENTS_LONG_FILENAME,
    OBJECTS_FILENAME,
    QUALITY_CONTROL_FILENAME,
    RELATIONSHIPS_FILENAME,
)
from ciliascope.contracts.measurement_output import (
    BASE_DESIGNATION_SOURCE_COLUMN,
    CORE_PER_NUCLEUS_COLUMNS,
    NUCLEUS_MEASUREMENT_CONTRACT_ID,
    NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
    PER_CILIUM_PROFILE_COLUMNS,
    PER_CILIUM_PROFILE_CONTRACT_VERSION,
    PER_FIELD_SUMMARY_CONTRACT_VERSION,
    PER_FIELD_SUMMARY_IDENTITY_COLUMNS,
    CiliumRuntimeInput,
    MeasurementQuantityStatus,
    MeasurementRunOutput,
    NucleusMeasurementRunOutput,
)
from ciliascope.contracts.measurement_profile import (
    FALLBACK_BASE_DESIGNATION_SOURCE,
    FieldAggregatorSettings,
    LocalNucleusDensitySettings,
    MeasurementProfile,
    row_is_excluded,
)
from ciliascope.contracts.measurement_roles import (
    MeasurementRoleBinding,
    validate_role_binding,
)
from ciliascope.knowledge.declared_markers import package_marker_library
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.contracts.measurement_run import SampleModelProvenance
from ciliascope.contracts.measurement_status import MeasurementPropertySummary
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.contracts.sample_package import (
    CiliumPolyline,
    ProducingModelIdentity,
    SamplePackage,
)
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.contracts.signal_scalars import end_enrichment_column, signal_scalar_column
from ciliascope.contracts.within_mask_scalars import (
    WITHIN_MASK_ROLE_KIND,
    within_mask_scalar_column,
)
from ciliascope.contracts.background_subtracted_scalars import (
    BACKGROUND_SUBTRACTED_QUANTITY,
    BACKGROUND_SUBTRACTED_ROLE_KIND,
    PER_UM_ID,
    SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS,
    SUBTRACTED_TOTAL_ID,
    background_subtracted_column,
    binned_profile_outcome_columns,
    ratio_column,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.atomic import promote_files_atomically, temporary_sibling
from ciliascope.io.csv_tables import write_measurement_rows_csv
from ciliascope.contracts.sample_package_refusal import (
    SAMPLE_PACKAGE_LOAD_ERRORS,
    sample_package_error,
)
from ciliascope.io.package.reader import load_sample_payload
from ciliascope.io.workspace.ciliaml_workspace import is_ciliaml_package
from ciliascope.io.package.cilium_polyline_store import (
    replace_cilium_polylines_in_place,
)
from ciliascope.measurement.cilium_geometry_sources import PathProvider
from ciliascope.measurement.cilium_geometry_sources import (
    other_cilium_masks_for_label as other_cilium_masks_for_label,
)
from ciliascope.measurement.cilium_geometry_sources import (
    validate_path_against_cilium_mask as validate_path_against_cilium_mask,
)
from ciliascope.measurement.ciliation_rule import nucleus_ciliation
from ciliascope.measurement.derived_polylines import measurement_derived_polyline
from ciliascope.measurement.path_provider import (
    PATH_SOURCES_TRACED_FROM_MASK,
    resolve_path_source,
)
from ciliascope.measurement.graph_export import (
    graph_csv_entries,
    measurement_graph_rows,
    measurement_run_id_for,
)
from ciliascope.measurement.nucleus_rows import (
    _field_nucleus_context,
    _mark_nuclei_the_field_does_not_count,
    _nucleus_rows_for_payload,
    _parent_integrated_dapi_by_nucleus,
)
from ciliascope.measurement.nucleus_rows import (
    _field_nucleus_context_from_object_masks as _field_nucleus_context_from_object_masks,
)
from ciliascope.measurement.payload_validation import (
    _cilium_object_mask_sha256_map,
    _companion_mask_sha256,
    _producing_model_id,
    _producing_model_identity,
    _timestamp_now_utc,
    _validate_no_load_time_splits_for_measurement,
    _validate_path_source,
    _validate_timestamp_utc,
    require_measurable_pixel_size,
    validate_measurement_sample_payload,
)
from ciliascope.measurement.output_files import (
    PER_CILIUM_CSV,
    PER_CILIUM_PROFILES_CSV,
    PER_FIELD_SUMMARY_CSV,
    PER_NUCLEUS_CSV,
)
from ciliascope.measurement.per_field_summary import aggregate_per_field
from ciliascope.measurement.profile_rows import (
    _profile_rows_from_execution_result,
    _scalar_measurement_columns,
    measurement_columns_for_profile,
    measures_background_subtracted_intensity,
    profile_columns_for_profile,
    role_binding_outcome_columns,
    row_from_execution_result,
    subtracted_total_per_um,
    validate_measurement_profile_config,
)
from ciliascope.measurement.property_summaries import _cilium_property_summaries
from ciliascope.measurement.runtime_inputs import (
    _resolve_role_binding_channel,
    _select_image_channel,
    image_channel_marker_id_for_index,
    iter_cilium_runtime_inputs,
    iter_nucleus_runtime_inputs,
    resolve_image_channel_index,
    resolve_nucleus_dapi_source,
)
from ciliascope.measurement.end_scalars import background_median_au
from ciliascope.measurement.local_background_payload import (
    LocalBackgroundEstimate,
    LocalBackgroundGeometry,
)
from ciliascope.measurement.role_execution import (
    binned_profile_rows,
    execute_background_subtracted_intensity,
    execute_intensity_along_centerline,
    execute_intensity_within_mask,
)
from ciliascope.measurement.run_manifest import shared_run_identity_stamp
from ciliascope.measurement.estimator_execution import (
    CENTERLINE_FREE_QUANTITIES,
    MeasurementEstimatorConfigError,
    MeasurementExecutionResult,
    MeasurementRuntimeError,
    MissingMeasurementInputError,
    derive_sampling_centerline,
    execute_measurements,
)
from ciliascope.numerics.intensity.local_background import LocalBackgroundRegions
from ciliascope.numerics.intensity.saturation import ChannelClipping, detect_channel_clipping

# Role kinds measured over a cilium's mask, before and whatever the outcome of
# deriving its centerline.
_MASK_ROLE_KINDS = frozenset({WITHIN_MASK_ROLE_KIND, BACKGROUND_SUBTRACTED_ROLE_KIND})

# A cilium whose path could not be derived is still measured for every
# quantity that needs no centerline (its mask's shape, the reductions of the
# segmentation channel over its mask, grown region and ring), as each
# declared marker's mask reductions are. Every other quantity of such a
# cilium is recorded as a missing-path input failure.
_QUANTITIES_MEASURED_WITHOUT_A_CENTERLINE = CENTERLINE_FREE_QUANTITIES


class ResolvedRoleBinding(NamedTuple):
    """One channel-role binding with the channel the sample gives its marker.

    ``channel_clipping`` is whether that channel clipped in this field, read
    from the pile-up at the top of its stored values. It is ``None`` when
    the channel could not be judged, and for a binding that does not count
    saturated pixels.
    """

    binding: MeasurementRoleBinding
    channel_index: int
    channel_image: np.ndarray
    channel_clipping: ChannelClipping | None


def _sample_model_provenance(
    identity: ProducingModelIdentity | None,
) -> SampleModelProvenance | None:
    """The mask-producing model's identity as a run-record provenance entry.

    A hand-annotated mask has no producing identity and therefore no provenance
    record; the exact weights are carried when the identity pinned them.
    """

    if identity is None:
        return None
    return SampleModelProvenance(
        profile_id=identity.profile_id,
        content_sha256=identity.content_sha256,
    )


def load_payload_or_refuse(sample_path: str | Path):
    """Load a sample package's payload, refusing a damaged package as the loader's own error.

    Parameters
    ----------
    sample_path : str or Path
        The sample package directory.

    Returns
    -------
    SamplePayload
        The loaded payload.

    Raises
    ------
    CiliaScopeError
        Under the package-integrity code, the same answer
        ``ciliascope sample validate`` gives, when the package's manifest or
        stored arrays cannot be read.

    Notes
    -----
    Only the load is wrapped, so nothing raised afterwards (a profile, a
    fixture, a measurement) is taken for a damaged package.
    """

    try:
        return load_sample_payload(sample_path)
    except (*SAMPLE_PACKAGE_LOAD_ERRORS, yaml.YAMLError) as exc:
        raise sample_package_error(exc, context={"sample": str(sample_path)}) from exc


def run_measurements_for_sample(
    sample_path: str | Path,
    profile: MeasurementProfile,
    *,
    output_dir: str | Path,
    path_provider: PathProvider,
    image_channel_index: int | None = None,
    path_source: str | None = None,
    path_source_sha256: str | None = None,
    timestamp_utc: str | None = None,
    measurement_run_id: str | None = None,
    emit_measurement_graph: bool = False,
) -> MeasurementRunOutput:
    """Run per-cilium measurements for one verified sample package.

    Loads the package with :func:`load_payload_or_refuse` and measures it
    with :func:`run_measurements_for_payload`, which stores the measured
    centerlines on the package where its conditions for doing so hold and
    reads the markers from the package.

    Parameters
    ----------
    sample_path : str or Path
        The sample package directory.
    profile, output_dir, path_provider, image_channel_index, path_source, path_source_sha256, timestamp_utc, measurement_run_id, emit_measurement_graph
        As for :func:`run_measurements_for_payload`.

    Returns
    -------
    MeasurementRunOutput
        The run's identity, provenance, tables and the paths written.
    """

    payload = load_payload_or_refuse(sample_path)
    return run_measurements_for_payload(
        payload,
        profile,
        output_dir=output_dir,
        path_provider=path_provider,
        image_channel_index=image_channel_index,
        path_source=path_source,
        path_source_sha256=path_source_sha256,
        timestamp_utc=timestamp_utc,
        measurement_run_id=measurement_run_id,
        emit_measurement_graph=emit_measurement_graph,
    )


def run_measurements_for_payload(
    payload: SamplePayload,
    profile: MeasurementProfile,
    *,
    output_dir: str | Path,
    path_provider: PathProvider,
    image_channel_index: int | None = None,
    path_source: str | None = None,
    path_source_sha256: str | None = None,
    timestamp_utc: str | None = None,
    measurement_run_id: str | None = None,
    emit_measurement_graph: bool = False,
    write_back_centerlines: bool = True,
    marker_library: MarkerLibrary | None = None,
) -> MeasurementRunOutput:
    """Run per-cilium measurements for one already-assembled sample payload.

    Measures whatever the payload holds (a package read from disk or masks
    assembled in memory) without touching the filesystem to find the sample,
    and writes the per-cilium, per-cilium profile, per-field summary and
    (when the field has nuclei) per-nucleus tables to ``output_dir``
    together, replacing any earlier bundle in one step.

    Parameters
    ----------
    payload : SamplePayload
        The sample's package, image and masks.
    profile : MeasurementProfile
        The estimators, channel-role bindings and field policies to apply.
        Its ciliation eligibility must be compatible with the package's
        object cardinality.
    output_dir : str or Path
        Directory the CSV bundle is written to.
    path_provider : PathProvider
        Gives each cilium's centerline from its centre-line mask
        (:mod:`ciliascope.measurement.path_provider`).
    image_channel_index : int or None
        The channel the cilium measurements read; ``None`` selects the
        channel the cilium model reads.
    path_source : str or None
        The per-cilium ``skeleton_path_source`` value; non-empty when given.
    path_source_sha256 : str or None
        The per-cilium ``skeleton_path_source_sha256`` value; a SHA256 when
        given.
    timestamp_utc : str or None
        The run's UTC timestamp; ``None`` uses the current time.
    measurement_run_id : str or None
        The run id; ``None`` derives it from the timestamp, the profile
        fingerprint and the package fingerprints.
    emit_measurement_graph : bool
        Also write the general export-first measurement graph (objects,
        relationships, long-form rows, run record, quality control). Only
        cilia and nuclei flow through that graph, so a default run writes
        the fully populated per-object tables and removes any graph tables
        an earlier run left in ``output_dir``; cross-channel work requests
        the graph explicitly.
    write_back_centerlines : bool
        Store the measured centerlines on the package. False leaves the
        stored package as it is: the centerlines are measured with and
        reported in the tables but not stored, and every row names the
        package exactly as it was read. A caller that measures a copy of a
        package, and must not change the package the copy was taken from,
        measures this way.
    marker_library : MarkerLibrary or None
        The library the sample is read with: the stains that settle the
        channel the cilium model reads (when ``image_channel_index`` is
        ``None``) are read with it, and the marker of every channel-role
        binding is checked against it. ``None`` reads it from this machine's
        markers and the definitions the package carries
        (:func:`ciliascope.knowledge.declared_markers.package_marker_library`).

    Returns
    -------
    MeasurementRunOutput
        The run's identity, provenance, rows, property summaries and the
        paths written.

    Notes
    -----
    The run proceeds in phases: resolve the image channel and the declared
    channel-role bindings; measure each cilium, including its bound channels;
    measure nuclei and join each parent's DAPI onto its cilia; summarize the
    field; write the measured centerlines back onto a stored package; and
    write the CSV bundle, rolling the write-back back if that write fails.
    """

    validate_measurement_sample_payload(payload)
    # The package declares what the material is; the profile declares how
    # to summarize it. Check them against each other before measuring
    # anything, so a mismatch refuses instead of writing a CSV whose
    # ciliation column silently means something other than its name.
    profile.ciliation_eligibility.require_compatible_with(
        payload.package.object_cardinality
    )
    if marker_library is None:
        marker_library = package_marker_library(payload.package)
    image_channel_index = resolve_image_channel_index(
        payload.package,
        payload.image,
        image_channel_index,
        marker_library=marker_library,
    )
    image_channel_marker_id = image_channel_marker_id_for_index(
        payload.package,
        image_channel_index,
    )
    image = _select_image_channel(payload.image, image_channel_index)
    nucleus_dapi_source = resolve_nucleus_dapi_source(payload.package, payload.image)
    run_timestamp_utc = _validate_timestamp_utc(
        timestamp_utc or _timestamp_now_utc(),
        field_name="timestamp_utc",
    )
    profile_fingerprint = profile.fingerprint()
    _validate_path_source(path_source, path_source_sha256)
    requested_quantities = validate_measurement_profile_config(profile)
    # Clipping is read only for a profile that counts saturated pixels (over
    # the mask or the grown region), so a profile that does not is
    # indifferent to how the channel is stored.
    channel_clipping = (
        _stored_channel_clipping(payload.image, image_channel_index)
        if {"intensity_within_mask", BACKGROUND_SUBTRACTED_QUANTITY} & set(requested_quantities)
        else None
    )
    per_cilium_rows: list[dict[str, object]] = []
    profile_rows: list[dict[str, object]] = []
    derived_cilium_polylines: list[CiliumPolyline] = []
    cilium_object_mask_sha256_by_id = _cilium_object_mask_sha256_map(payload)
    resolved_role_bindings = _resolve_role_bindings(profile, payload, marker_library)
    bound_signal_markers = tuple(
        sorted({resolved.binding.marker_id for resolved in resolved_role_bindings})
    )
    for runtime_input in iter_cilium_runtime_inputs(
        payload,
        path_provider=path_provider,
    ):
        result, statuses = _execute_cilium_quantities(
            profile,
            requested_quantities,
            runtime_input=runtime_input,
            image=image,
            pixel_size_um=payload.package.pixel_size_um,
            profile_fingerprint=profile_fingerprint,
            channel_clipping=channel_clipping,
        )
        row = _per_cilium_row(
            payload,
            profile,
            runtime_input=runtime_input,
            result=result,
            statuses=statuses,
            cilium_object_mask_sha256_by_id=cilium_object_mask_sha256_by_id,
            image_channel_index=image_channel_index,
            image_channel_marker_id=image_channel_marker_id,
            path_source=path_source,
            path_source_sha256=path_source_sha256,
            timestamp_utc=run_timestamp_utc,
        )
        per_cilium_rows.append(row)
        derived_polyline = measurement_derived_polyline(
            runtime_input,
            row,
            pixel_size_um=payload.package.pixel_size_um,
        )
        if derived_polyline is not None:
            derived_cilium_polylines.append(derived_polyline)
        profile_rows.extend(
            _profile_rows_from_execution_result(
                profile,
                result,
                sample_id=payload.package.sample_id,
                cilium_id=runtime_input.cilium_id,
                path=runtime_input.path,
                pixel_size_um=payload.package.pixel_size_um,
                marker_id=image_channel_marker_id,
            )
        )
        _measure_channel_roles_for_cilium(
            row,
            profile_rows,
            runtime_input=runtime_input,
            profile=profile,
            resolved_role_bindings=resolved_role_bindings,
            pixel_size_um=payload.package.pixel_size_um,
            sample_id=payload.package.sample_id,
            marker_library=marker_library,
            segmentation_channel=_SegmentationChannelBackground(
                measured=measures_background_subtracted_intensity(profile),
                estimate=_executed_background(result),
                image=image,
                marker_id=image_channel_marker_id,
            ),
        )

    # Stamp every long-form profile row with the shared identity-and-lineage
    # set so a per_cilium_profiles.csv row traces to its sample, calibration,
    # producing profile, and code version on its own.
    profile_identity = shared_run_identity_stamp(
        payload.package,
        timestamp_utc=run_timestamp_utc,
        measurement_profile_fingerprint=profile_fingerprint,
        contract_version_column="per_cilium_profile_contract_version",
        contract_version=PER_CILIUM_PROFILE_CONTRACT_VERSION,
    )
    for profile_row in profile_rows:
        profile_row.update(profile_identity)

    output_path = Path(output_dir)
    per_cilium_csv = output_path / PER_CILIUM_CSV
    per_cilium_profiles_csv = output_path / PER_CILIUM_PROFILES_CSV
    per_field_summary_csv = output_path / PER_FIELD_SUMMARY_CSV
    per_nucleus_csv = output_path / PER_NUCLEUS_CSV

    per_cilium_columns = measurement_columns_for_profile(profile)
    profile_columns = profile_columns_for_profile(profile) or PER_CILIUM_PROFILE_COLUMNS
    # One counted-nucleus set for both levels: the per-field denominator and
    # the per-nucleus rows' excluded_by are read from the same context.
    nucleus_context = _field_nucleus_context(
        payload,
        field_aggregator=profile.field_aggregator,
    )
    per_nucleus_rows = _mark_nuclei_the_field_does_not_count(
        _nucleus_rows_for_payload(
            payload,
            runtime_inputs=iter_nucleus_runtime_inputs(
                payload,
                include_primary_nucleus=False,
            ),
            include_primary_nucleus=False,
            local_nucleus_density=profile.local_nucleus_density,
            nucleus_dapi_source=nucleus_dapi_source,
            timestamp_utc=run_timestamp_utc,
            # Reduced from the same per-cilium rows, under the same policy,
            # that the per-field summary below counts percent_ciliated from.
            ciliation=nucleus_ciliation(per_cilium_rows, profile.ciliation_eligibility),
            field_aggregator=profile.field_aggregator,
        ),
        nucleus_context["ciliation_denominator_nucleus_ids"],
    )
    _attach_parent_nucleus_dapi(per_cilium_rows, per_nucleus_rows)
    summary_row = _per_field_summary_from_rows(
        profile,
        per_cilium_rows,
        payload=payload,
        per_nucleus_rows=per_nucleus_rows or None,
        field_aggregator=profile.field_aggregator,
        nucleus_context=nucleus_context,
    )
    # Lead the per-field summary with the shared identity-and-lineage stamp so a
    # field-level phenotype row carries its own origin: the field/nucleus
    # phenotypes here are primary readouts, and a summary row outside its folder
    # would otherwise be an orphan number with no traceable provenance.
    summary_row = {
        **shared_run_identity_stamp(
            payload.package,
            timestamp_utc=run_timestamp_utc,
            measurement_profile_fingerprint=profile_fingerprint,
            contract_version_column="per_field_summary_contract_version",
            contract_version=PER_FIELD_SUMMARY_CONTRACT_VERSION,
        ),
        **summary_row,
    }
    summary_columns = _summary_columns(summary_row)

    graph_package, writeback_rollback, write_back_polylines = (
        _write_back_measured_centerlines(
            payload,
            profile,
            per_cilium_rows,
            derived_cilium_polylines,
            allowed=write_back_centerlines,
        )
    )
    resolved_measurement_run_id = measurement_run_id or measurement_run_id_for(
        timestamp_utc=run_timestamp_utc,
        measurement_profile_fingerprint=profile_fingerprint,
        sample_ids=(graph_package.sample_id,),
        sample_package_fingerprint=graph_package.fingerprint(),
        sample_payload_fingerprint=graph_package.payload_fingerprint,
    )
    # Build and write the general graph tables only when the run opts in.
    # When it does not, any stale graph CSVs left by an earlier graph-enabled
    # run over the same output directory are removed so the bundle never mixes
    # a fresh per-object table with an out-of-date graph.
    graph_csv_entries_to_write: tuple = ()
    graph_absent_paths: tuple[Path, ...] = tuple(
        output_path / filename for filename in GRAPH_OUTPUT_FILENAMES
    )
    if emit_measurement_graph:
        graph_rows = measurement_graph_rows(
            package=graph_package,
            measurement_run_id=resolved_measurement_run_id,
            timestamp_utc=run_timestamp_utc,
            measurement_profile_id=profile.profile_id,
            measurement_profile_fingerprint=profile_fingerprint,
            measurement_profile=profile,
            per_cilium_rows=per_cilium_rows,
            profile_rows=profile_rows,
            per_field_summary_row=summary_row,
            per_nucleus_rows=per_nucleus_rows,
        )
        graph_csv_entries_to_write = tuple(graph_csv_entries(output_path, graph_rows))
        graph_absent_paths = ()

    try:
        _write_csv_bundle_atomically(
            (
                *(
                    entry
                    for entry in (
                        (
                            per_nucleus_csv,
                            per_nucleus_rows,
                            CORE_PER_NUCLEUS_COLUMNS,
                        )
                        if per_nucleus_rows
                        else None,
                        (per_cilium_csv, per_cilium_rows, per_cilium_columns),
                        (per_cilium_profiles_csv, profile_rows, profile_columns),
                        (per_field_summary_csv, (summary_row,), summary_columns),
                    )
                    if entry is not None
                ),
                *graph_csv_entries_to_write,
            ),
            absent_paths=(
                (() if per_nucleus_rows else (per_nucleus_csv,)) + graph_absent_paths
            ),
            package_annotator=payload.package.annotator,
        )
    except Exception:
        # A CSV write failure must not leave a mutated package behind.
        if writeback_rollback is not None:
            with suppress(Exception):
                writeback_rollback()
        raise

    return MeasurementRunOutput(
        measurement_run_id=resolved_measurement_run_id,
        tool_version=ciliascope.provenance_version,
        timestamp_utc=run_timestamp_utc,
        sample_id=graph_package.sample_id,
        sample_package_fingerprint=graph_package.fingerprint(),
        sample_payload_fingerprint=graph_package.payload_fingerprint,
        pixel_size_um=float(graph_package.pixel_size_um),
        pixel_size_um_source=graph_package.pixel_size_um_source,
        pixel_size_cross_check=graph_package.pixel_size_cross_check_record(),
        image_sha256=graph_package.image_sha256,
        mask_sha256=graph_package.mask_sha256,
        measurement_profile_id=profile.profile_id,
        measurement_profile_fingerprint=profile_fingerprint,
        property_summaries=_cilium_property_summaries(
            profile,
            per_cilium_rows=per_cilium_rows,
            per_field_summary_row=summary_row,
            per_nucleus_rows=per_nucleus_rows,
            bound_signal_markers=bound_signal_markers,
        ),
        output_dir=output_path,
        per_cilium_csv=per_cilium_csv,
        per_cilium_profiles_csv=per_cilium_profiles_csv,
        per_field_summary_csv=per_field_summary_csv,
        per_cilium_rows=tuple(per_cilium_rows),
        profile_rows=tuple(profile_rows),
        per_field_summary_row=summary_row,
        per_nucleus_csv=per_nucleus_csv if per_nucleus_rows else None,
        objects_csv=(output_path / OBJECTS_FILENAME) if emit_measurement_graph else None,
        relationships_csv=(
            (output_path / RELATIONSHIPS_FILENAME) if emit_measurement_graph else None
        ),
        measurement_runs_csv=(
            (output_path / MEASUREMENT_RUNS_FILENAME) if emit_measurement_graph else None
        ),
        measurements_long_csv=(
            (output_path / MEASUREMENTS_LONG_FILENAME) if emit_measurement_graph else None
        ),
        quality_control_csv=(
            (output_path / QUALITY_CONTROL_FILENAME) if emit_measurement_graph else None
        ),
        per_nucleus_rows=per_nucleus_rows,
        derived_cilium_polylines=(tuple(derived_cilium_polylines) if write_back_polylines else ()),
        bound_signal_markers=bound_signal_markers,
        cilium_mask_model=_sample_model_provenance(
            _producing_model_identity(payload, "cilium")
        ),
        nucleus_mask_model=_sample_model_provenance(
            _producing_model_identity(payload, "nucleus")
        ),
        annotator=payload.package.annotator,
        cilium_length_bounds=_recorded_cilium_length_bounds(payload),
        cilium_length_bounds_objects_edited_by_hand=(
            payload.package.cilium_length_bounds_objects_edited_by_hand
        ),
    )


def _recorded_cilium_length_bounds(payload: SamplePayload) -> CiliumLengthBounds | None:
    """The cilium length span the package says its cilia were found under, if any."""

    report = payload.package.cilium_length_bounds
    if report is None:
        return None
    return CiliumLengthBounds(
        minimum_length_um=report.minimum_length_um,
        maximum_length_um=report.maximum_length_um,
    )


def _stored_channel_clipping(image: np.ndarray, channel_index: int) -> ChannelClipping | None:
    """Whether one stored channel of a sample image clipped in this field.

    Read over the whole channel as the package stores it, not over one
    cilium's mask: a clip is a property of the acquisition, and a mask holds
    too few pixels to show the pile-up a clip leaves at the top of the
    channel's values.
    """

    return detect_channel_clipping(np.asarray(image)[int(channel_index)])


def _resolve_role_bindings(
    profile: MeasurementProfile,
    payload: SamplePayload,
    marker_library: MarkerLibrary,
) -> list[ResolvedRoleBinding]:
    """Resolve each declared channel-role binding's channel once for the sample.

    Channel resolution is per sample and geometry is per cilium. A binding
    whose channel is absent from the sample contributes no rows at all.
    Every binding's marker is first checked against ``marker_library``, the
    library the sample is read with; a marker it does not hold, or holds as
    one a channel cannot be bound to or of a category the role does not
    take, refuses the profile for this sample.
    """

    for binding in profile.role_bindings:
        validate_role_binding(binding, library=marker_library)
    resolved_role_bindings: list[ResolvedRoleBinding] = []
    # A marker bound both along the centerline and over the mask names one
    # channel more than once; its clipping is read once, and only for the
    # bindings that count saturated pixels.
    clipping_by_channel: dict[int, ChannelClipping | None] = {}
    for binding in profile.role_bindings:
        resolved = _resolve_role_binding_channel(
            payload.package, payload.image, binding.marker_id
        )
        if resolved is not None:
            channel_index, channel_image = resolved
            channel_clipping = None
            if binding.role_kind in _MASK_ROLE_KINDS:
                if channel_index not in clipping_by_channel:
                    clipping_by_channel[channel_index] = _stored_channel_clipping(
                        payload.image, channel_index
                    )
                channel_clipping = clipping_by_channel[channel_index]
            resolved_role_bindings.append(
                ResolvedRoleBinding(binding, channel_index, channel_image, channel_clipping)
            )
    return resolved_role_bindings


def _execute_cilium_quantities(
    profile: MeasurementProfile,
    requested_quantities: list[str],
    *,
    runtime_input: CiliumRuntimeInput,
    image: np.ndarray,
    pixel_size_um: float,
    profile_fingerprint: str,
    channel_clipping: ChannelClipping | None = None,
) -> tuple[MeasurementExecutionResult, dict[str, MeasurementQuantityStatus]]:
    """Execute every requested quantity for one cilium, with per-quantity status.

    A cilium the path provider supplied no path for still has the quantities
    in ``_QUANTITIES_MEASURED_WITHOUT_A_CENTERLINE`` measured, each with its
    usual per-quantity status; every other requested quantity is recorded as
    a ``missing_path`` input failure instead of being measured.
    """

    if runtime_input.path is None:
        without_centerline = [
            quantity
            for quantity in requested_quantities
            if quantity in _QUANTITIES_MEASURED_WITHOUT_A_CENTERLINE
        ]
        result, measured_statuses = _execute_quantities_with_status(
            profile,
            without_centerline,
            runtime_input=runtime_input,
            image=image,
            pixel_size_um=pixel_size_um,
            channel_clipping=channel_clipping,
        )
        error = runtime_input.skeleton_error or (
            f"path provider did not supply cilium_id {runtime_input.cilium_id}"
        )
        statuses = {
            quantity: MeasurementQuantityStatus(
                status="failed_input",
                reason_code="missing_path",
                error=error,
            )
            for quantity in requested_quantities
            if quantity not in _QUANTITIES_MEASURED_WITHOUT_A_CENTERLINE
        }
        statuses.update(measured_statuses)
        return result, statuses
    return _execute_quantities_with_status(
        profile,
        requested_quantities,
        runtime_input=runtime_input,
        image=image,
        pixel_size_um=pixel_size_um,
        channel_clipping=channel_clipping,
    )


def _per_cilium_row(
    payload: SamplePayload,
    profile: MeasurementProfile,
    *,
    runtime_input: CiliumRuntimeInput,
    result: MeasurementExecutionResult,
    statuses: Mapping[str, MeasurementQuantityStatus],
    cilium_object_mask_sha256_by_id: Mapping[int, str],
    image_channel_index: int,
    image_channel_marker_id: str | None,
    path_source: str | None,
    path_source_sha256: str | None,
    timestamp_utc: str,
) -> dict[str, object]:
    """One cilium's per-cilium row: its measurements, identity, and lineage."""

    return row_from_execution_result(
        profile=profile,
        result=result,
        sample_id=payload.package.sample_id,
        cilium_id=runtime_input.cilium_id,
        cilium_label_id=runtime_input.label_id,
        annotator=payload.package.annotator,
        slide_id=payload.package.slide_id,
        pixel_size_um=payload.package.pixel_size_um,
        pixel_size_um_source=payload.package.pixel_size_um_source,
        image_sha256=payload.package.image_sha256,
        mask_sha256=payload.package.mask_sha256,
        cilium_object_mask_sha256=cilium_object_mask_sha256_by_id.get(
            int(runtime_input.cilium_id)
        ),
        sample_package_fingerprint=payload.package.fingerprint(),
        sample_payload_fingerprint=payload.package.payload_fingerprint,
        nucleus_mask_sha256=_companion_mask_sha256(payload, "nucleus"),
        cilium_edge_contact=runtime_input.cilium_edge_contact,
        parent_nucleus_edge_contact=runtime_input.parent_nucleus_edge_contact,
        image_channel_index=image_channel_index,
        image_channel_marker_id=image_channel_marker_id,
        parent_nucleus_id=runtime_input.parent_nucleus_id,
        is_orphan=runtime_input.is_orphan,
        parent_assignment_source=runtime_input.parent_assignment_source,
        parent_assignment_recipe_id=runtime_input.parent_assignment_recipe_id,
        # Which model produced each mask, read off the package's declared
        # producing identities. A machine-measured row otherwise carries an
        # empty annotator with nothing on the row to explain why it is
        # empty, which reads as missing provenance rather than as the
        # absence of a human.
        cilium_mask_producing_model_id=_producing_model_id(payload, "cilium"),
        nucleus_mask_producing_model_id=_producing_model_id(payload, "nucleus"),
        distance_to_parent_nucleus_um=(runtime_input.distance_to_parent_nucleus_um),
        distance_to_parent_nucleus_boundary_um=(
            runtime_input.distance_to_parent_nucleus_boundary_um
        ),
        allow_missing_parent_boundary_distance=(
            runtime_input.parent_boundary_distance_unavailable
        ),
        parent_nucleus_id_correction_scope=(runtime_input.parent_nucleus_id_correction_scope),
        parent_link_base_inference_hash=(runtime_input.parent_link_base_inference_hash),
        parent_link_predicted_confidence=(runtime_input.parent_link_predicted_confidence),
        skeleton_status=runtime_input.skeleton_status,
        skeleton_error=runtime_input.skeleton_error,
        path_source=runtime_input.path_source or path_source,
        path_source_sha256=(runtime_input.path_source_sha256 or path_source_sha256),
        timestamp_utc=timestamp_utc,
        quantity_statuses=statuses,
        path=runtime_input.path,
    )


def _measure_channel_roles_for_cilium(
    row: dict[str, object],
    profile_rows: list[dict[str, object]],
    *,
    runtime_input: CiliumRuntimeInput,
    profile: MeasurementProfile,
    resolved_role_bindings: list[ResolvedRoleBinding],
    pixel_size_um: float,
    sample_id: str,
    marker_library: MarkerLibrary,
    segmentation_channel: _SegmentationChannelBackground | None = None,
) -> None:
    """Measure each bound channel in one cilium: over its mask, along its centerline.

    A binding that reduces its channel over the cilium's mask needs only the
    mask, so it is measured first and for every cilium, including one with no
    centerline. Its marker-suffixed scalars are written onto ``row`` with its
    own outcome columns. A binding that takes its channel's local background
    is measured then too, over the grown region and ring the segmentation
    channel's background used, and adds the ratio of its subtracted total to
    the segmentation channel's; its binned profile, and the segmentation
    channel's, wait for the centerline.

    The other declared channel-role bindings profile their channel along the same
    oriented, resampled centerline the cilium's own intensity profile
    samples. That centerline is derived from the cilium mask geometry and the
    base-to-tip designation alone, so it is available whether or not the
    cilium's own intensity profile is in the measurement set. The long-form
    rows are appended to ``profile_rows`` and the marker-suffixed scalars are
    written onto ``row``.

    Every declared binding also writes its outcome for this cilium into the
    marker's status and reason columns: ``ok`` when the channel was profiled,
    ``missing_channel`` when the sample has no channel for the marker,
    ``missing_path`` when the cilium has no centerline, and otherwise the
    status and reason of the step that failed.

    A per-cilium failure, in deriving the centerline or in reducing one
    channel along it, leaves only that cilium's cells for that channel blank
    and records why, so one malformed cilium or one bad pixel under the disk
    does not abort the whole sample export, mirroring the per-quantity
    failure tolerance the measurement pipeline already applies. A
    misconfigured tip_base estimator is a whole-profile error and propagates,
    exactly as it does for the cilium's own intensity profile.
    """

    resolved_markers = {resolved.binding.marker_id for resolved in resolved_role_bindings}
    for binding in profile.role_bindings:
        if binding.marker_id not in resolved_markers:
            _record_binding_outcome(row, binding, "failed_input", "missing_channel")
            if binding.role_kind == BACKGROUND_SUBTRACTED_ROLE_KIND:
                _record_bin_outcome(
                    row,
                    binned_profile_outcome_columns(binding.marker_id),
                    "failed_input",
                    "missing_channel",
                )
    for resolved in resolved_role_bindings:
        if resolved.binding.role_kind == WITHIN_MASK_ROLE_KIND:
            _measure_marker_within_mask(
                row, resolved, runtime_input=runtime_input, marker_library=marker_library
            )
    bin_targets = _measure_backgrounds(
        row,
        [
            resolved
            for resolved in resolved_role_bindings
            if resolved.binding.role_kind == BACKGROUND_SUBTRACTED_ROLE_KIND
        ],
        runtime_input=runtime_input,
        pixel_size_um=pixel_size_um,
        marker_library=marker_library,
        segmentation_channel=segmentation_channel,
    )
    resolved_role_bindings = [
        resolved
        for resolved in resolved_role_bindings
        if resolved.binding.role_kind not in _MASK_ROLE_KINDS
    ]
    if not resolved_role_bindings and not bin_targets:
        return
    if runtime_input.path is None:
        _record_outcome_for_bindings(
            row, resolved_role_bindings, "failed_input", "missing_path"
        )
        _record_outcome_for_bins(row, bin_targets, "failed_input", "missing_path")
        return
    try:
        centerline_path, base_source = derive_sampling_centerline(
            runtime_input.path,
            profile=profile,
            nucleus_centroid=runtime_input.nucleus_centroid,
            accepted_base_point_px=runtime_input.basal_body_base_endpoint_px,
            model_base_point_px=runtime_input.model_base_point_px,
        )
    except MeasurementEstimatorConfigError:
        raise
    except (MeasurementRuntimeError, ValueError, TypeError) as exc:
        _record_outcome_for_bindings(
            row, resolved_role_bindings, *_role_failure_outcome(exc)
        )
        _record_outcome_for_bins(row, bin_targets, *_role_failure_outcome(exc))
        return
    if centerline_path is None or base_source is None:
        _record_outcome_for_bindings(
            row, resolved_role_bindings, "failed_input", "missing_required_input"
        )
        _record_outcome_for_bins(row, bin_targets, "failed_input", "missing_required_input")
        return
    _bin_along_centerline(
        row,
        profile_rows,
        bin_targets,
        centerline_path=centerline_path,
        base_source=base_source,
        pixel_size_um=pixel_size_um,
        sample_id=sample_id,
        cilium_id=runtime_input.cilium_id,
    )
    # Each marker's ratios are taken above its own local background around
    # this cilium; a marker whose background was not taken has none.
    marker_backgrounds = {
        target.marker_id: target.estimate
        for target in bin_targets
        if target.channel_index is not None
    }
    for resolved in resolved_role_bindings:
        binding, channel_index = resolved.binding, resolved.channel_index
        try:
            role_result = execute_intensity_along_centerline(
                binding,
                channel_image=resolved.channel_image,
                path_px=centerline_path,
                pixel_size_um=pixel_size_um,
                sample_id=sample_id,
                cilium_id=runtime_input.cilium_id,
                base_source=base_source,
                background_au=background_median_au(marker_backgrounds.get(binding.marker_id)),
                marker_library=marker_library,
            )
        except (MeasurementRuntimeError, ValueError, TypeError) as exc:
            # The channel's values under this cilium refused the reducer; its
            # cells for this marker stay blank, the marker's status says why,
            # and the rest of the row stands.
            _record_binding_outcome(row, binding, *_role_failure_outcome(exc))
            continue
        for role_row in role_result.rows:
            role_row["channel_index"] = channel_index
        profile_rows.extend(role_result.rows)
        for scalar_id, value in role_result.scalars.items():
            row[signal_scalar_column(scalar_id, binding.marker_id)] = value
        for column_id, value in role_result.end_enrichment.items():
            row[end_enrichment_column(column_id, binding.marker_id)] = value
        _record_binding_outcome(row, binding, "ok", None)


def _measure_marker_within_mask(
    row: dict[str, object],
    resolved: ResolvedRoleBinding,
    *,
    runtime_input: CiliumRuntimeInput,
    marker_library: MarkerLibrary,
) -> None:
    """Reduce one bound channel over one cilium's mask onto its row.

    A reduction that refuses this mask or the channel's values inside it
    leaves the marker's cells for this cilium blank and records why; the
    rest of the row stands.
    """

    binding = resolved.binding
    try:
        scalars = execute_intensity_within_mask(
            binding,
            channel_image=resolved.channel_image,
            cilium_mask=runtime_input.cilium_mask,
            channel_clipping=resolved.channel_clipping,
            marker_library=marker_library,
        )
    except (MeasurementRuntimeError, ValueError, TypeError) as exc:
        _record_binding_outcome(row, binding, *_role_failure_outcome(exc))
        return
    for scalar_id, value in scalars.items():
        row[within_mask_scalar_column(scalar_id, binding.marker_id)] = value
    _record_binding_outcome(row, binding, "ok", None)



class _SegmentationChannelBackground(NamedTuple):
    """The segmentation channel's local background for one cilium, if measured.

    ``measured`` is whether the profile measures it at all; ``estimate`` is
    the executed result, ``None`` when the quantity failed for this cilium
    (its status columns say why). ``image`` is the channel's pixels and
    ``marker_id`` its declared marker, for its binned profile rows.
    """

    measured: bool
    estimate: LocalBackgroundEstimate | None
    image: np.ndarray
    marker_id: str | None


class _BinTarget(NamedTuple):
    """One channel whose grown region is to be binned along the cilium's centerline.

    ``estimate`` is ``None`` when the channel's background could not be taken;
    the bins then record ``failure`` (status and reason) and write no rows.
    ``channel_index`` is stamped on a declared channel's rows and is ``None``
    for the segmentation channel, whose rows resolve to the row's own image
    channel.
    """

    estimate: LocalBackgroundEstimate | None
    failure: tuple[str, str | None] | None
    channel_image: np.ndarray
    marker_id: str | None
    channel_index: int | None
    outcome_columns: tuple[str, str]


def _executed_background(result: MeasurementExecutionResult) -> LocalBackgroundEstimate | None:
    executed = result.results.get(BACKGROUND_SUBTRACTED_QUANTITY)
    if executed is None or not isinstance(executed.payload, LocalBackgroundEstimate):
        return None
    return executed.payload


def _measure_backgrounds(
    row: dict[str, object],
    resolved_bindings: list[ResolvedRoleBinding],
    *,
    runtime_input: CiliumRuntimeInput,
    pixel_size_um: float,
    marker_library: MarkerLibrary,
    segmentation_channel: _SegmentationChannelBackground | None,
) -> list[_BinTarget]:
    """Take each bound channel's local background in one cilium; return what to bin.

    Every channel of a cilium is reduced over one grown region and ring: the
    segmentation channel's when its background was taken, otherwise built
    here from the cilium masks at the binding's lengths, which the profile
    holds equal to the segmentation channel's. A marker's subtracted total
    per micrometre divides by the row's length when the length was measured,
    and its ratio divides by the segmentation channel's subtracted total
    when that is positive; either is blank otherwise, and the cell
    classification reads why from the row.
    """

    targets: list[_BinTarget] = []
    segmentation_estimate = None
    if segmentation_channel is not None and segmentation_channel.measured:
        segmentation_estimate = segmentation_channel.estimate
        failure = None
        if segmentation_estimate is None:
            failure = (
                str(row.get(f"{BACKGROUND_SUBTRACTED_QUANTITY}_status")),
                row.get(f"{BACKGROUND_SUBTRACTED_QUANTITY}_reason_code"),
            )
        targets.append(
            _BinTarget(
                estimate=segmentation_estimate,
                failure=failure,
                channel_image=segmentation_channel.image,
                marker_id=segmentation_channel.marker_id,
                channel_index=None,
                outcome_columns=SEGMENTATION_BINNED_PROFILE_OUTCOME_COLUMNS,
            )
        )
    if not resolved_bindings:
        return targets
    regions = None if segmentation_estimate is None else segmentation_estimate.regions
    length_um = row.get("length_um") if row.get("length_status") == "ok" else None
    segmentation_total = (
        row.get(SUBTRACTED_TOTAL_ID)
        if row.get(f"{BACKGROUND_SUBTRACTED_QUANTITY}_status") == "ok"
        else None
    )
    for resolved in resolved_bindings:
        binding = resolved.binding
        outcome_columns = binned_profile_outcome_columns(binding.marker_id)
        try:
            if regions is None:
                regions = _background_regions(binding, runtime_input, pixel_size_um)
            estimate = execute_background_subtracted_intensity(
                binding,
                channel_image=resolved.channel_image,
                regions=regions,
                channel_clipping=resolved.channel_clipping,
                marker_library=marker_library,
            )
        except (MeasurementRuntimeError, ValueError, TypeError) as exc:
            failure = _role_failure_outcome(exc)
            _record_binding_outcome(row, binding, *failure)
            targets.append(
                _BinTarget(
                    None, failure, resolved.channel_image, binding.marker_id,
                    resolved.channel_index, outcome_columns,
                )
            )
            continue
        for scalar_id, value in estimate.items():
            row[background_subtracted_column(scalar_id, binding.marker_id)] = value
        marker_total = estimate[SUBTRACTED_TOTAL_ID]
        row[background_subtracted_column(PER_UM_ID, binding.marker_id)] = (
            subtracted_total_per_um(marker_total, length_um)
        )
        row[ratio_column(binding.marker_id)] = _subtracted_ratio(
            marker_total, segmentation_total
        )
        if estimate.ring_empty:
            _record_binding_outcome(row, binding, "failed_computation", "ring_empty")
        else:
            _record_binding_outcome(row, binding, "ok", None)
        targets.append(
            _BinTarget(
                estimate, None, resolved.channel_image, binding.marker_id,
                resolved.channel_index, outcome_columns,
            )
        )
    return targets


def _background_regions(
    binding: MeasurementRoleBinding,
    runtime_input: CiliumRuntimeInput,
    pixel_size_um: float,
) -> LocalBackgroundRegions:
    geometry = LocalBackgroundGeometry.from_parameters(binding.parameters)
    return geometry.regions(
        runtime_input.cilium_label_mask, runtime_input.label_id, pixel_size_um
    )


def _subtracted_ratio(marker_total: object, segmentation_total: object) -> float | None:
    """A marker's subtracted total over the segmentation channel's, both over one region.

    Blank when either total is missing or the segmentation channel's is not
    positive: a ratio to a cilium channel at or below its own background has
    no meaning. The numerator keeps its sign.
    """

    if marker_total is None or segmentation_total is None:
        return None
    denominator = float(segmentation_total)
    if not denominator > 0.0:
        return None
    return float(marker_total) / denominator


def _bin_along_centerline(
    row: dict[str, object],
    profile_rows: list[dict[str, object]],
    bin_targets: list[_BinTarget],
    *,
    centerline_path: np.ndarray,
    base_source: str,
    pixel_size_um: float,
    sample_id: str,
    cilium_id: int,
) -> None:
    """Bin each channel's grown region base to tip along the oriented centerline.

    A base the specimen did not determine leaves no direction to bin in, so
    no bins are written and the outcome is ``base_not_determined``. Under an
    empty ring the raw bins are written, the subtracted ones are blank, and
    the outcome records ``ring_empty``, as the channel's scalars do.
    """

    for target in bin_targets:
        if target.estimate is None:
            status, reason = target.failure or ("failed_input", "missing_required_input")
            _record_bin_outcome(row, target.outcome_columns, status, reason)
            continue
        if base_source == FALLBACK_BASE_DESIGNATION_SOURCE:
            _record_bin_outcome(
                row, target.outcome_columns, "failed_input", "base_not_determined"
            )
            continue
        try:
            rows = binned_profile_rows(
                target.estimate,
                channel_image=target.channel_image,
                path_px=centerline_path,
                pixel_size_um=pixel_size_um,
                sample_id=sample_id,
                cilium_id=cilium_id,
                marker_id=target.marker_id,
            )
        except (MeasurementRuntimeError, ValueError, TypeError) as exc:
            _record_bin_outcome(row, target.outcome_columns, *_role_failure_outcome(exc))
            continue
        if target.channel_index is not None:
            for bin_row in rows:
                bin_row["channel_index"] = target.channel_index
        profile_rows.extend(rows)
        if target.estimate.ring_empty:
            _record_bin_outcome(row, target.outcome_columns, "failed_computation", "ring_empty")
        else:
            _record_bin_outcome(row, target.outcome_columns, "ok", None)


def _record_bin_outcome(
    row: dict[str, object],
    outcome_columns: tuple[str, str],
    status: str,
    reason_code: str | None,
) -> None:
    status_column, reason_column = outcome_columns
    row[status_column] = status
    row[reason_column] = reason_code


def _record_outcome_for_bins(
    row: dict[str, object],
    bin_targets: list[_BinTarget],
    status: str,
    reason_code: str | None,
) -> None:
    for target in bin_targets:
        if target.estimate is None and target.failure is not None:
            # The background itself failed; that is the bins' outcome too.
            _record_bin_outcome(row, target.outcome_columns, *target.failure)
        else:
            _record_bin_outcome(row, target.outcome_columns, status, reason_code)


def _role_failure_outcome(exc: Exception) -> tuple[str, str]:
    """Status and reason for a failed channel-role step, as for a failed quantity.

    A missing runtime input is an input failure carrying its own reason; any
    other declared measurement failure, or a value or type the reducer
    refused, is a failed computation.
    """

    if isinstance(exc, MissingMeasurementInputError):
        return "failed_input", exc.reason_code
    if isinstance(exc, MeasurementRuntimeError):
        return "failed_computation", exc.reason_code
    return "failed_computation", "estimator_failure"


def _record_binding_outcome(
    row: dict[str, object],
    binding: MeasurementRoleBinding,
    status: str,
    reason_code: str | None,
) -> None:
    status_column, reason_column = role_binding_outcome_columns(binding)
    row[status_column] = status
    row[reason_column] = reason_code


def _record_outcome_for_bindings(
    row: dict[str, object],
    resolved_role_bindings: list[ResolvedRoleBinding],
    status: str,
    reason_code: str | None,
) -> None:
    for resolved in resolved_role_bindings:
        _record_binding_outcome(row, resolved.binding, status, reason_code)


def _attach_parent_nucleus_dapi(
    per_cilium_rows: list[dict[str, object]],
    per_nucleus_rows: tuple[dict[str, object], ...],
) -> None:
    """Copy each parent nucleus's integrated DAPI onto the cilia it parents."""

    parent_integrated_dapi_by_nucleus = _parent_integrated_dapi_by_nucleus(per_nucleus_rows)
    for row in per_cilium_rows:
        parent_nucleus_id = row.get("parent_nucleus_id")
        if parent_nucleus_id is not None:
            row["parent_nucleus_integrated_dapi_au"] = parent_integrated_dapi_by_nucleus.get(
                int(parent_nucleus_id)
            )


def _write_back_measured_centerlines(
    payload: SamplePayload,
    profile: MeasurementProfile,
    per_cilium_rows: list[dict[str, object]],
    derived_cilium_polylines: list[CiliumPolyline],
    *,
    allowed: bool = True,
) -> tuple[SamplePackage, Callable[[], None] | None, bool]:
    """Store the measured centerlines on the package when the rule allows it.

    ``allowed`` false is the caller's statement that the package must not be
    changed; nothing is written then. Returns the package the run's outputs
    describe, a rollback that restores the package if a later write fails
    (``None`` when nothing was written), and whether the centerlines were
    written back.
    """

    # The centerlines are stored only when every cilium in the mask produced
    # one: all-or-nothing coverage keeps the stored cilium_id set equal to the
    # mask label set, so the package's annotation status is unchanged and the
    # reload cross-check holds. A package with cilium objects is excluded:
    # there the per-cilium path is validated against the projected mask,
    # which can diverge from the raw stored label mask the polyline writer
    # validates against, so a measured centerline is not guaranteed storable.
    #
    # A stored centerline carries no field saying where its path came from,
    # and every reader takes it to have been traced from the cilium mask, so
    # only paths traced from the mask are stored; fixture paths are measured
    # with and reported in the tables only. The source of a path is the one
    # its row names; a run that names none is judged by the profile's path
    # estimator, which is what selects between tracing and a fixture.
    #
    # A package carrying CiliaML's identity outside a converted working
    # folder (`is_ciliaml_package`) is read-only, so it is never rewritten.
    source_by_profile = resolve_path_source(profile)
    write_back_polylines = (
        allowed
        # An in-memory payload has no persisted package to rewrite; measuring
        # live masks derives centerlines but never writes them to a store.
        and payload.stored_package is not None
        and payload.package.root_dir is not None
        and not is_ciliaml_package(payload.package.root_dir)
        and bool(derived_cilium_polylines)
        and len(derived_cilium_polylines) == len(per_cilium_rows)
        and not payload.package.cilium_objects
        and all(
            (row.get("skeleton_path_source") or source_by_profile)
            in PATH_SOURCES_TRACED_FROM_MASK
            for row in per_cilium_rows
        )
    )
    writeback_rollback: Callable[[], None] | None = None
    if write_back_polylines:
        updated_payload, writeback_rollback = replace_cilium_polylines_in_place(
            payload,
            tuple(derived_cilium_polylines),
        )
        # Stamp the per-cilium rows with the post-writeback fingerprints so
        # the CSV and the package on disk agree about the payload that was
        # measured.
        post_writeback_package_fingerprint = updated_payload.package.fingerprint()
        post_writeback_payload_fingerprint = updated_payload.package.payload_fingerprint
        for row in per_cilium_rows:
            row["sample_package_fingerprint"] = post_writeback_package_fingerprint
            row["sample_payload_fingerprint"] = post_writeback_payload_fingerprint
    graph_package = updated_payload.package if write_back_polylines else payload.package
    return graph_package, writeback_rollback, write_back_polylines


def run_nucleus_measurements_for_sample(
    sample_path: str | Path,
    *,
    output_dir: str | Path,
    timestamp_utc: str | None = None,
    measurement_run_id: str | None = None,
) -> NucleusMeasurementRunOutput:
    """Run nucleus-only measurements for one nucleus-instance package.

    Writes the per-nucleus table to ``output_dir`` and removes any
    per-cilium, profile, per-field summary or graph tables an earlier run
    left there.

    Parameters
    ----------
    sample_path : str or Path
        The sample package directory; its primary mask schema must be
        ``nucleus-instance``.
    output_dir : str or Path
        Directory the per-nucleus CSV is written to.
    timestamp_utc : str or None
        The run's UTC timestamp; ``None`` uses the current time.
    measurement_run_id : str or None
        The run id; ``None`` derives it from the timestamp and the package
        fingerprints.

    Returns
    -------
    NucleusMeasurementRunOutput
        The run's identity, provenance, per-nucleus rows and the path
        written.

    Raises
    ------
    ValueError
        If the primary mask schema is not ``nucleus-instance``.
    """

    payload = load_payload_or_refuse(sample_path)
    require_measurable_pixel_size(payload.package)
    if payload.package.mask_schema != "nucleus-instance":
        raise ValueError(
            "nucleus-only measurements require primary mask_schema "
            f"'nucleus-instance', got {payload.package.mask_schema!r}"
        )
    _validate_no_load_time_splits_for_measurement(payload)
    run_timestamp_utc = _validate_timestamp_utc(
        timestamp_utc or _timestamp_now_utc(),
        field_name="timestamp_utc",
    )
    output_path = Path(output_dir)
    per_nucleus_csv = output_path / PER_NUCLEUS_CSV
    per_nucleus_rows = tuple(
        _nucleus_rows_for_payload(
            payload,
            runtime_inputs=iter_nucleus_runtime_inputs(
                payload,
                include_primary_nucleus=True,
            ),
            include_primary_nucleus=True,
            local_nucleus_density=LocalNucleusDensitySettings(),
            nucleus_dapi_source=resolve_nucleus_dapi_source(payload.package, payload.image),
            timestamp_utc=run_timestamp_utc,
            ciliation=None,
        )
    )
    _write_csv_bundle_atomically(
        ((per_nucleus_csv, per_nucleus_rows, CORE_PER_NUCLEUS_COLUMNS),),
        absent_paths=(
            output_path / PER_CILIUM_CSV,
            output_path / PER_CILIUM_PROFILES_CSV,
            output_path / PER_FIELD_SUMMARY_CSV,
            *(output_path / filename for filename in GRAPH_OUTPUT_FILENAMES),
        ),
        package_annotator=payload.package.annotator,
    )
    resolved_measurement_run_id = measurement_run_id or measurement_run_id_for(
        timestamp_utc=run_timestamp_utc,
        measurement_profile_fingerprint=None,
        sample_ids=(payload.package.sample_id,),
        sample_package_fingerprint=payload.package.fingerprint(),
        sample_payload_fingerprint=payload.package.payload_fingerprint,
    )
    return NucleusMeasurementRunOutput(
        measurement_run_id=resolved_measurement_run_id,
        tool_version=ciliascope.provenance_version,
        timestamp_utc=run_timestamp_utc,
        sample_id=payload.package.sample_id,
        sample_package_fingerprint=payload.package.fingerprint(),
        sample_payload_fingerprint=payload.package.payload_fingerprint,
        pixel_size_um=float(payload.package.pixel_size_um),
        pixel_size_um_source=payload.package.pixel_size_um_source,
        pixel_size_cross_check=payload.package.pixel_size_cross_check_record(),
        image_sha256=payload.package.image_sha256,
        mask_sha256=payload.package.mask_sha256,
        property_summaries=(
            MeasurementPropertySummary(
                property_id="nucleus_count",
                capability_variant="default",
                requested=True,
                producer_quantity_id=None,
                producer_id=NUCLEUS_MEASUREMENT_CONTRACT_ID,
                producer_version=NUCLEUS_MEASUREMENT_CONTRACT_VERSION,
                source_table_role="per_nucleus",
                expected_observation_count=len(per_nucleus_rows),
                emitted_row_count=len(per_nucleus_rows),
                successful_observation_count=len(per_nucleus_rows),
                skipped_observation_count=0,
                failed_input_count=0,
                failed_computation_count=0,
                reason_counts={},
            ),
        ),
        output_dir=output_path,
        per_nucleus_csv=per_nucleus_csv,
        per_nucleus_rows=per_nucleus_rows,
        nucleus_mask_model=_sample_model_provenance(
            _producing_model_identity(payload, "nucleus")
        ),
        annotator=payload.package.annotator,
    )


def _execute_quantities_with_status(
    profile: MeasurementProfile,
    quantities: list[str],
    *,
    runtime_input: CiliumRuntimeInput,
    image: np.ndarray,
    pixel_size_um: float,
    channel_clipping: ChannelClipping | None = None,
) -> tuple[MeasurementExecutionResult, dict[str, MeasurementQuantityStatus]]:
    if not quantities:
        return (
            MeasurementExecutionResult(
                measurement_profile_fingerprint=profile.fingerprint(),
                executed_quantities=[],
                results={},
            ),
            {},
        )
    kwargs = _runtime_kwargs(
        runtime_input=runtime_input,
        image=image,
        pixel_size_um=pixel_size_um,
        channel_clipping=channel_clipping,
    )
    try:
        return execute_measurements(profile, quantities=quantities, **kwargs), {}
    except MeasurementEstimatorConfigError:
        raise
    except (MissingMeasurementInputError, MeasurementRuntimeError):
        # Only declared measurement failures trigger per-quantity fallback.
        # MemoryError and programming errors must propagate; KeyboardInterrupt is
        # intentionally outside the caught Exception hierarchy.
        pass

    results = {}
    statuses: dict[str, MeasurementQuantityStatus] = {}
    executed: list[str] = []
    for quantity in quantities:
        try:
            result = execute_measurements(
                profile,
                quantities=[quantity],
                cached_results=results,
                **kwargs,
            )
        except MeasurementEstimatorConfigError:
            raise
        except MissingMeasurementInputError as exc:
            statuses[quantity] = MeasurementQuantityStatus(
                status="failed_input",
                reason_code=exc.reason_code,
                error=str(exc),
            )
            continue
        except MeasurementRuntimeError as exc:
            statuses[quantity] = MeasurementQuantityStatus(
                status="failed_computation",
                reason_code=exc.reason_code,
                error=str(exc),
            )
            continue
        results.update(result.results)
        executed.extend(result.executed_quantities)
    return (
        MeasurementExecutionResult(
            measurement_profile_fingerprint=profile.fingerprint(),
            executed_quantities=executed,
            results=results,
        ),
        statuses,
    )


def _runtime_kwargs(
    *,
    runtime_input: CiliumRuntimeInput,
    image: np.ndarray,
    pixel_size_um: float,
    channel_clipping: ChannelClipping | None = None,
) -> dict[str, object]:
    return {
        "channel_clipping": channel_clipping,
        "path": runtime_input.path,
        "mask": runtime_input.cilium_mask,
        "centerline_mask": runtime_input.centerline_mask,
        "image": image,
        "pixel_size_um": pixel_size_um,
        "nucleus_centroid": runtime_input.nucleus_centroid,
        "cilium_label_mask": runtime_input.cilium_label_mask,
        "current_label": runtime_input.label_id,
        "nucleus_mask": runtime_input.nucleus_mask,
        "nucleus_base_endpoint_px": None,
        "basal_body_base_endpoint_px": runtime_input.basal_body_base_endpoint_px,
        "model_base_point_px": runtime_input.model_base_point_px,
    }


def _per_field_summary_from_rows(
    profile: MeasurementProfile,
    rows: list[dict[str, object]],
    *,
    payload: SamplePayload | None = None,
    per_nucleus_rows: Iterable[Mapping[str, object]] | None = None,
    field_aggregator: FieldAggregatorSettings = FieldAggregatorSettings(),
    nucleus_context: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Reduce one field's rows to its summary row.

    ``nucleus_context`` is the field's nucleus counts from
    ``_field_nucleus_context``; a caller that already marked its per-nucleus
    rows against those counts passes them so both levels read one set.
    """

    if nucleus_context is None:
        nucleus_context = _field_nucleus_context(
            payload,
            field_aggregator=field_aggregator,
        )
    scalar_columns = _scalar_measurement_columns(profile)
    # The base designation is not a scalar and is filtered out of the numeric
    # set, but the per-field directed orientation columns are a reduction of
    # the base-to-tip vector and are uninterpretable without it. Carry it
    # alongside so the aggregator can report how much of the direction the
    # tip/base estimator actually determined; without this the provenance
    # column is blank on every run, which cannot be told apart from a run that
    # genuinely records no designation.
    summary_columns = (*scalar_columns, BASE_DESIGNATION_SOURCE_COLUMN)
    # Rows the profile leaves out (an excluded image edge, a length under the
    # minimum cilium length) are counted, not summarized. Parentage still
    # reads every cilium the field counts: a nucleus the field counts is
    # ciliated by a linked cilium the frame cuts, but not by one under the
    # minimum length, which the ciliation reduction skips.
    included_rows = [row for row in rows if not row_is_excluded(row)]
    summary_records = [
        {column: row.get(column) for column in summary_columns} for row in included_rows
    ]
    included_nucleus_rows = (
        None
        if per_nucleus_rows is None
        else [row for row in per_nucleus_rows if not row_is_excluded(row)]
    )
    return aggregate_per_field(
        summary_records,
        cilia_excluded=len(rows) - len(included_rows),
        ciliation_records=rows,
        ciliation_eligibility=profile.ciliation_eligibility,
        nucleus_records=included_nucleus_rows,
        # The detection bounds ran at inference time and the package
        # recorded what they removed; the summary reports those counts
        # rather than re-deriving anything from the mask it was handed.
        cilium_length_bounds=(
            None if payload is None else payload.package.cilium_length_bounds
        ),
        cilium_length_bounds_objects_edited_by_hand=(
            None if payload is None else payload.package.cilium_length_bounds_objects_edited_by_hand
        ),
        **nucleus_context,
    )


def _summary_columns(row: Mapping[str, object]) -> tuple[str, ...]:
    identity = tuple(
        column for column in PER_FIELD_SUMMARY_IDENTITY_COLUMNS if column in row
    )
    identity_set = set(identity)
    body = sorted(
        key for key in row if key not in identity_set and key != "total_cilia"
    )
    return (*identity, "total_cilia", *body)


def _write_csv_bundle_atomically(
    entries: tuple[tuple[Path, object, tuple[str, ...]], ...],
    *,
    absent_paths: tuple[Path, ...] = (),
    package_annotator: str | None,
) -> None:
    """Write a measurement-CSV bundle atomically after annotator gating.

    ``package_annotator`` carries the sample package's recorded annotator
    identity. Rows are refused when it fails the
    :func:`is_unacceptable_annotator_identity` gate (a placeholder token like
    ``"unknown"``, or any 1-character or whitespace-only string).

    ``None`` passes, and is narrower than it looks: a loaded ``SamplePackage``
    admits an absent annotator only when no human touched it (every mask
    model-produced with its producing model named and no human-placed basal body). An absence therefore asserts no human at all,
    while a placeholder asserts a human who does not exist, and keeping those
    apart is what this gate is for. Rows written under an absent annotator
    carry an empty ``annotator`` column, which a reader grouping by annotator
    must treat as outside the annotated corpus rather than as a group of its
    own.
    """

    if package_annotator is not None and is_unacceptable_annotator_identity(
        package_annotator
    ):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED,
            message=(
                "measurement CSV export requires a real annotator identity; "
                f"got annotator={package_annotator!r}"
            ),
            context={"package_annotator": package_annotator},
        )
    entry_paths = {path for path, _rows, _columns in entries}
    absent = tuple(path for path in absent_paths if path not in entry_paths)

    # Stage every new CSV into a sibling temp file first, so the whole
    # bundle's contents are fully written before any destination is
    # touched. The promotion is then a set of single atomic renames that
    # never leave a destination partial or absent.
    tmp_paths: list[tuple[Path, Path]] = []
    try:
        for path, rows, columns in entries:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = temporary_sibling(path)
            tmp_paths.append((tmp_path, path))
            write_measurement_rows_csv(tmp_path, rows, columns)
        promote_files_atomically(tmp_paths, remove_paths=absent)
    finally:
        for tmp_path, _path in tmp_paths:
            tmp_path.unlink(missing_ok=True)
