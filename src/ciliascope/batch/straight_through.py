"""Predict and measure fields in one pass. Reuse matching results, preserve hand edits
and keep prior outputs if a retry fails. Refuse a two-pass folder awaiting review.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_measurement
from ciliascope.io.calibration.pixel_size_probes import PixelSizeDecisions
from ciliascope.batch.field_plan import (
    FieldJob,
    FolderPlan,
    channel_convention_record,
    plan_folders,
    signal_marker_declaration,
    signal_markers_of_run,
)
from ciliascope.io.source.stain_corrections import StainCorrections
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.batch.measure import (
    _publish_folder_run_manifest,
    _recover_orphaned_measure_output,
    collect_folder_notices,
    confluence_folder_notices,
    measure_field_package,
    record_field_notices,
    resolve_measurement_profile,
)
from ciliascope.batch.model_pairing import ModelPairing
from ciliascope.batch.predict import (
    _recover_orphaned_package,
    cilium_length_bounds_fingerprint,
    field_package_channels,
    field_package_spec_overrides,
    field_record_named_for_the_image,
    nucleus_settings_fingerprint,
    predict_field,
)
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.state.registries.filter_params import (
    NucleusFilterParams,
    NucleusInferenceParams,
)
from ciliascope.inference.postprocess.nucleus_postprocess import (
    stray_pieces_dropped_sentence,
)
from ciliascope.batch.progress import (
    FieldProgress,
    ProgressSink,
    run_message,
    select_progress_sink,
)
from ciliascope.batch.run_stop import stop_run
from ciliascope.batch.records import (
    EDITED_FIELDS_REVIEW_STATUS,
    _field_record_entry,
    MEASURED_PACKAGE_KEY,
    STRAIGHT_THROUGH_REVIEW_STATUS,
    BatchRunSummary,
    FieldOutcome,
    _bump_field_generation,
    _completed_field_record,
    _field_generation,
    _field_input_settings,
    concatenate_tables,
    field_failure_detail,
    field_record_stains,
    install_package_with_record,
    record_image_on_another_cilium_stain,
    package_manifest_sha256,
    prediction_run_phase,
    record_planned_stain_sources,
)
from ciliascope.io.folder_run_layout import (
    with_package_pixel_size_record,
    FIELD_RECORD_NAME,
    FIELDS_DIRNAME,
    INCOMING_RECORD_NAME,
    MEASURE_DIRNAME,
    MEASURE_INCOMING_DIRNAME,
    MEASURE_SUPERSEDED_DIRNAME,
    PACKAGE_DIRNAME,
    RUN_RECORD_NAME,
    field_record_is_edited,
    is_written_package,
    read_field_record,
    remove_tree,
    write_incoming_record,
)
from ciliascope.io.package.object_counts import package_object_counts
from ciliascope.io.workspace.durable_fs import move_tree_durably
from ciliascope.io.workspace.field_lock import field_dir_lock
from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.contracts.measurement_run import (
    MEASUREMENT_RUN_SCHEMA_VERSION,
    current_table_contract_versions,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.yaml_files import write_yaml

# What a person reads for an image the plugin saved while the folder ran: the
# saved work is kept, and this run's prediction and tables for it are not.
FIELD_CHANGED_DURING_RUN = (
    "The image was saved again while objects were found and measured in the run, "
    "so the prediction and tables made for it then were not kept; measure the run "
    "again to measure what was saved."
)


@dataclass(frozen=True)
class FieldRunResult:
    """Per-field output paths, object counts, timing, and measurement notices from a
    single-pass run.

    inference_seconds, source model ids, and worker_cold_start are None when a
    hand-edited package is measured without running inference.
    """

    sample_id: str
    package_dir: Path
    measure_dir: Path
    cilium_count: int
    nucleus_count: int
    inference_seconds: float | None
    cilium_source_model_id: str | None
    nucleus_source_model_id: str | None
    parent_link_count: int
    phase_seconds: Mapping[str, float] | None = None
    worker_cold_start: bool | None = None
    unresolved_parent_count: int = 0
    stray_nucleus_pieces_dropped: int = 0
    notices: tuple[str, ...] = ()


def run_field(
    job: FieldJob,
    *,
    pairing: ModelPairing,
    profile_path: Path,
    annotator: str,
    field_dir: Path,
    plugin_version: str | None,
    log_root: Path | None = None,
    allow_multiple_cilia_per_nucleus: bool = False,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> FieldRunResult:
    """Predict, package (``field_dir/package/``), and immediately measure
    (``field_dir/measure/``) one field, returning :class:`FieldRunResult`.

    Defaults ``log_root`` to ``field_dir/logs`` (pass a shared root for multi-field
    runs to avoid per-field worker log directories), forwards prediction options to
    :func:`ciliascope.batch.predict.predict_field`, and propagates
    ``CiliaScopeError`` from prediction or
    :func:`ciliascope.batch.measure.measure_field_package`.
    """

    predicted = predict_field(
        job,
        pairing=pairing,
        annotator=annotator,
        field_dir=field_dir,
        plugin_version=plugin_version,
        log_root=log_root,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
        cilium_runner_kwargs=cilium_runner_kwargs,
        nucleus_filter=nucleus_filter,
        nucleus_inference=nucleus_inference,
        cilium_length_bounds=cilium_length_bounds,
    )
    measure_dir = field_dir / "measure"
    notices = measure_field_package(
        package_dir=predicted.package_dir,
        measure_dir=measure_dir,
        profile_path=profile_path,
        sample_id=job.sample_id,
    )
    return FieldRunResult(
        sample_id=predicted.sample_id,
        package_dir=predicted.package_dir,
        measure_dir=measure_dir,
        cilium_count=predicted.cilium_count,
        nucleus_count=predicted.nucleus_count,
        inference_seconds=predicted.inference_seconds,
        cilium_source_model_id=predicted.cilium_source_model_id,
        nucleus_source_model_id=predicted.nucleus_source_model_id,
        parent_link_count=predicted.parent_link_count,
        phase_seconds=predicted.phase_seconds,
        worker_cold_start=predicted.worker_cold_start,
        unresolved_parent_count=predicted.unresolved_parent_count,
        stray_nucleus_pieces_dropped=predicted.stray_nucleus_pieces_dropped,
        notices=tuple(notices or ()),
    )


def _run_settings_fingerprint(
    *,
    pairing: ModelPairing,
    profile_fingerprint: str,
    annotator: str,
    job: FieldJob,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> dict[str, object]:
    """Build the straight-through reuse key covering ``MEASUREMENT_RUN_SCHEMA_VERSION``,
    table contract versions, ``profile_fingerprint``, model hashes/ids,
    ``annotator``, nucleus/cilium detection parameters, sorted
    ``cilium_runner_kwargs``, and
    :func:`~ciliascope.batch.records._field_input_settings`.
    """

    settings: dict[str, object] = {
        "measurement_run_schema_version": MEASUREMENT_RUN_SCHEMA_VERSION,
        **current_table_contract_versions(),
        "profile_fingerprint": profile_fingerprint,
        "cilium_model_content_sha256": (
            pairing.cilium_model_identity.content_sha256 or ""
        ),
        "nucleus_model_content_sha256": (
            pairing.nucleus_model_identity.content_sha256 or ""
        ),
        "cilium_profile_id": pairing.cilium_profile_id,
        "nucleus_profile_id": pairing.nucleus_profile_id,
        "annotator": annotator,
        **nucleus_settings_fingerprint(nucleus_filter, nucleus_inference),
        **cilium_length_bounds_fingerprint(cilium_length_bounds),
        **_field_input_settings(job),
    }
    if cilium_runner_kwargs is not None:
        settings["cilium_runner_kwargs"] = {
            key: cilium_runner_kwargs[key] for key in sorted(cilium_runner_kwargs)
        }
    return settings


def _job_record(field_dir: Path, job: FieldJob) -> dict[str, object]:
    """What a field's record says of the images, channels and pixel size it was predicted from.

    It carries the generation the field's record has now; putting a package
    in place moves it on
    (:func:`~ciliascope.batch.records.install_package_with_record`).
    """

    prior = read_field_record(field_dir)
    record: dict[str, object] = {
        "sample_id": job.sample_id,
        "source_folder": str(job.source_folder),
        "field_prefix": job.field_prefix,
        "nucleus_image": str(job.nucleus_image_path),
        "cilium_image": str(job.cilium_image_path),
        **field_record_stains(job),
        "pixel_size_um": job.pixel_size_um,
        "pixel_size_um_source": job.pixel_size_source,
    }
    if job.nucleus_image_source.plane_index is not None:
        record["nucleus_image_plane"] = job.nucleus_image_source.plane_index
    if job.cilium_image_source.plane_index is not None:
        record["cilium_image_plane"] = job.cilium_image_source.plane_index
    record.update(field_record_named_for_the_image(job))
    if prior is not None:
        record["generation"] = _field_generation(prior)
    return record


def _field_record(
    field_dir: Path,
    *,
    job: FieldJob,
    result: FieldRunResult,
    settings: dict[str, str],
    attempt_dir: Path,
) -> dict[str, object]:
    """The record a field has once the package and tables of ``attempt_dir`` are in place."""

    record = _job_record(field_dir, job)
    record.update(
        status="measured",
        cilium_count=result.cilium_count,
        nucleus_count=result.nucleus_count,
        parent_link_count=result.parent_link_count,
        unresolved_parent_count=result.unresolved_parent_count,
        inference_seconds=result.inference_seconds,
        settings=settings,
    )
    # The package just measured (and any centerlines measurement wrote back
    # into it), so a later run reuses the tables only while it is in place.
    # Its manifest is moved into place unchanged.
    measured_package = package_manifest_sha256(attempt_dir)
    if measured_package is not None:
        record[MEASURED_PACKAGE_KEY] = measured_package
    if result.phase_seconds:
        # Present only where inference accounted for its phases; a field
        # without the accounting omits the block rather than writing
        # zeros that would read as measured timings.
        record["phase_seconds"] = dict(result.phase_seconds)
    if result.worker_cold_start is not None:
        record["worker_cold_start"] = bool(result.worker_cold_start)
    # Of the pixel size, the record says what the field's package says.
    return with_package_pixel_size_record(record, attempt_dir / PACKAGE_DIRNAME)


def _unmeasured_record(field_dir: Path, *, job: FieldJob, attempt_dir: Path) -> dict[str, object]:
    """The record of a field whose new package was written and not measured.

    Counted from the package as the editor counts a package it writes. It
    names no settings and no measured package, so no later run reuses the
    field: the next run predicts and measures it again.
    """

    counts = package_object_counts(attempt_dir / PACKAGE_DIRNAME)
    record = _job_record(field_dir, job)
    record.update(
        status="predicted",
        cilium_count=counts.cilium_count,
        nucleus_count=counts.nucleus_count,
        parent_link_count=counts.parent_link_count,
        unresolved_parent_count=counts.unresolved_parent_count,
    )
    return with_package_pixel_size_record(record, attempt_dir / PACKAGE_DIRNAME)


_ATTEMPT_DIRNAME = ".run.attempt"
"""Where a one-pass run predicts and measures a field before putting the
result in place; the field's own package and tables are not touched until
then."""


def _install_attempt(field_dir: Path, attempt_dir: Path, *, record: dict[str, object]) -> None:
    """Install an attempt's package, tables, and record together under the caller's
    field lock.

    Stages new tables in ``.measure.incoming`` (setting old ones aside in
    ``.measure.superseded``) across
    :func:`~ciliascope.batch.records.install_package_with_record` so any interrupted
    step recovers consistently via
    :func:`~ciliascope.batch.measure._recover_orphaned_measure_output`.
    """

    _set_stale_tables_aside(field_dir)
    incoming_tables = field_dir / MEASURE_INCOMING_DIRNAME
    remove_tree(incoming_tables)
    move_tree_durably(attempt_dir / MEASURE_DIRNAME, incoming_tables)
    install_package_with_record(field_dir, attempt_dir / PACKAGE_DIRNAME, record)
    move_tree_durably(incoming_tables, field_dir / MEASURE_DIRNAME)
    remove_tree(field_dir / MEASURE_SUPERSEDED_DIRNAME)


def _write_run_record(
    summary: BatchRunSummary,
    *,
    plans: tuple[FolderPlan, ...],
    table_row_counts: dict[str, int],
    measurement_run_manifest: str | None = None,
    fields_without_manifest: list[str] | None = None,
) -> None:
    pairing = summary.pairing
    measurement_profile = (
        None
        if summary.profile_path is None or summary.profile_fingerprint is None
        else {
            "path": summary.profile_path.relative_to(summary.output_dir).as_posix(),
            "fingerprint": summary.profile_fingerprint,
        }
    )
    write_yaml(
        summary.output_dir / RUN_RECORD_NAME,
        {
            "kind": "batch_measurement_run",
            "cohort_name": summary.cohort_name,
            "cancelled": summary.cancelled,
            "terminal_status": summary.terminal_status,
            "run_error": summary.run_error,
            "run_error_detail": summary.run_error_detail,
            "annotator": summary.annotator,
            "measurement_profile": measurement_profile,
            "models": {
                "model_root": (
                    None if pairing.model_root is None else str(pairing.model_root)
                ),
                "cilium": pairing.cilium_model_identity.to_dict(),
                "nucleus": pairing.nucleus_model_identity.to_dict(),
            },
            "sources": [
                {
                    "folder": str(plan.folder),
                    **channel_convention_record(plan.convention),
                    "field_count": len(plan.jobs),
                    "unclassified_files": [str(p) for p in plan.skipped],
                    "fields_missing_a_channel": list(plan.incomplete),
                    "fields_missing_a_channel_reasons": [
                        {"field": prefix, "reason": reason}
                        for prefix, reason in plan.incomplete_reasons
                    ],
                    "fields_unreadable": [prefix for prefix, _ in plan.unreadable],
                    "fields_unreadable_reasons": [
                        {"field": prefix, "reason": reason}
                        for prefix, reason in plan.unreadable
                    ],
                    "fields_uncalibrated": list(plan.uncalibrated),
                    "pixel_size_reports": list(plan.pixel_size_reports),
                    "fields_calibration_conflict": [
                        conflict.field_prefix
                        for conflict in plan.calibration_conflicts
                    ],
                    "calibration_conflicts": [
                        conflict.as_record()
                        for conflict in plan.calibration_conflicts
                    ],
                    "fields_on_another_cilium_stain": [
                        image.as_record() for image in plan.on_another_cilium_stain
                    ],
                }
                for plan in plans
            ],
            "field_counts": {
                "measured": len(summary.measured),
                "reused": len(summary.reused),
                "failed": len(summary.failed),
            },
            "table_row_counts": dict(table_row_counts),
            "measurement_run_manifest": measurement_run_manifest,
            "fields_without_manifest": list(fields_without_manifest or []),
            "notices": [notice.to_record() for notice in summary.notices],
            "edited_fields": list(summary.edited_fields),
            # One entry per image in the form every run record uses, with the
            # digest of the package each measured or reused image's tables
            # were made from.
            "fields": [_field_record_entry(outcome) for outcome in summary.outcomes],
            "review_status": (
                EDITED_FIELDS_REVIEW_STATUS
                if summary.edited_fields
                else STRAIGHT_THROUGH_REVIEW_STATUS
            ),
        },
    )


def refuse_a_folder_batch_predict_wrote(output_dir: str | Path) -> None:
    """Raise ``CiliaScopeError`` (``MEASUREMENT_INPUT_VIOLATION``) naming ``batch
    measure`` if ``output_dir`` already holds a two-pass prediction/measure run
    record, before reading or writing anything.
    """

    output_root = Path(output_dir)
    phase = prediction_run_phase(output_root)
    if phase is None:
        return
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
        message=(
            f"The folder at {output_root} was predicted with 'batch predict' "
            f"(its run record at {output_root / RUN_RECORD_NAME} is a "
            "prediction pass); its packages are measured by 'batch measure', "
            "not by 'batch run', which predicts and measures in one pass. "
            f"Run 'ciliascope batch measure --output {output_root}' with a "
            "measurement profile, or give 'batch run' a folder of its own."
        ),
        context={
            "kind": "folder_holds_a_prediction_pass",
            "output_dir": str(output_root),
            "phase": phase,
        },
    )


def _set_stale_tables_aside(field_dir: Path) -> None:
    """Move a field's existing tables out of the way of a new measurement.

    The tables are kept until the new ones are complete, so a failed
    attempt can put them back.
    """

    measure_dir = field_dir / MEASURE_DIRNAME
    superseded = field_dir / MEASURE_SUPERSEDED_DIRNAME
    remove_tree(superseded)
    if measure_dir.exists():
        measure_dir.rename(superseded)


def _restore_tables_after_failed_measurement(field_dir: Path) -> None:
    """Drop the tables an unfinished measurement left and put the earlier ones back."""

    remove_tree(field_dir / MEASURE_DIRNAME)
    _recover_orphaned_measure_output(field_dir)


def _measure_kept_edit(
    job: FieldJob,
    *,
    field_dir: Path,
    profile_path: Path,
) -> FieldRunResult:
    """Measure the package a person edited, as it is, without predicting.

    The counts are those of the package measured, counted as the editor
    counts them when it writes a package, not the ones the field record
    holds, which can be an earlier prediction's. No model ran for the field
    in this run, so it reports no model time and names no model.
    """

    package_dir = field_dir / PACKAGE_DIRNAME
    measure_dir = field_dir / MEASURE_DIRNAME
    notices = measure_field_package(
        package_dir=package_dir,
        measure_dir=measure_dir,
        profile_path=profile_path,
        sample_id=job.sample_id,
    )
    counts = package_object_counts(package_dir)
    return FieldRunResult(
        sample_id=job.sample_id,
        package_dir=package_dir,
        measure_dir=measure_dir,
        cilium_count=counts.cilium_count,
        nucleus_count=counts.nucleus_count,
        inference_seconds=None,
        # No model ran over a kept edit in this run, so no model is named.
        cilium_source_model_id=None,
        nucleus_source_model_id=None,
        parent_link_count=counts.parent_link_count,
        unresolved_parent_count=counts.unresolved_parent_count,
        notices=tuple(notices or ()),
    )


def _write_kept_edit_record(
    field_dir: Path,
    *,
    settings: dict[str, str],
) -> None:
    """Mark a kept, edited field measured without losing that it was edited."""

    record = read_field_record(field_dir) or {}
    record["status"] = "measured"
    record["settings"] = settings
    measured_package = package_manifest_sha256(field_dir)
    if measured_package is None:
        record.pop(MEASURED_PACKAGE_KEY, None)
    else:
        record[MEASURED_PACKAGE_KEY] = measured_package
    _bump_field_generation(record)
    # Of the pixel size, the record says what the measured package says: a
    # person who edited the field may have stated the pixel size again.
    record = with_package_pixel_size_record(record, field_dir / PACKAGE_DIRNAME)
    write_yaml(field_dir / FIELD_RECORD_NAME, record)


def _measure_kept_edit_in_place(
    job: FieldJob,
    *,
    field_dir: Path,
    profile_path: Path,
    settings: dict[str, str],
    profile_contract: MeasurementProfile,
) -> FieldRunResult:
    """Measure a hand-edited package in place under ``field_dir_lock`` with
    ``INCOMING_RECORD_NAME`` active so readers do not pair centerline-updated
    manifests with the prior record. Restores earlier tables on failure. On success
    writes field notices, updates the field record preserving ``edited``, and removes
    superseded tables.
    """

    with field_dir_lock(field_dir):
        write_incoming_record(field_dir, set_keys={}, unset_keys=())
        try:
            _set_stale_tables_aside(field_dir)
            try:
                result = _measure_kept_edit(
                    job, field_dir=field_dir, profile_path=profile_path
                )
            except BaseException:
                _restore_tables_after_failed_measurement(field_dir)
                raise
            # Before the field record, which marks the field complete and
            # reusable: a field a later run reuses always has its notices.
            record_field_notices(field_dir / MEASURE_DIRNAME, result.notices, profile_contract)
            _write_kept_edit_record(field_dir, settings=settings)
            remove_tree(field_dir / MEASURE_SUPERSEDED_DIRNAME)
        finally:
            (field_dir / INCOMING_RECORD_NAME).unlink(missing_ok=True)
    return result


def _run_batch_unchecked(
    folders: list[str | Path],
    *,
    output_dir: str | Path,
    pairing: ModelPairing,
    profile_path: str | Path,
    annotator: str,
    plugin_version: str | None,
    cohort_name: str,
    convention_name: str | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    packed_cilium_model_channel: int | None = None,
    stain_corrections: StainCorrections | None = None,
    progress: Callable[[str], None] | None = None,
    progress_events: ProgressSink | None = None,
    should_cancel: Callable[[], bool] | None = None,
    allow_multiple_cilia_per_nucleus: bool = False,
    minimum_nucleus_diameter_um: float | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    when_planned: Callable[[tuple[FolderPlan, ...]], None] | None = None,
    _attempt_state: dict[str, object],
) -> BatchRunSummary:
    """Predict and measure every field in ``folders``; :func:`run_batch` without the stop record.

    It fills ``_attempt_state`` with the summary and plans as they exist,
    so :func:`run_batch` can write the record of a run that stops.
    """

    output_root = Path(output_dir)
    refuse_a_folder_batch_predict_wrote(output_root)
    summary = BatchRunSummary(
        output_dir=output_root,
        annotator=annotator,
        pairing=pairing,
        cohort_name=cohort_name,
    )
    # A planning refusal (an unreadable folder, an ambiguous convention) is
    # recorded as a run that stopped having planned nothing.
    _attempt_state.update(summary=summary, plans=())
    plans = plan_folders(
        folders,
        convention_name=convention_name,
        packed_channel_bindings=packed_channel_bindings,
        packed_cilium_model_channel=packed_cilium_model_channel,
        pixel_size_decisions=pixel_size_decisions,
        run_folder=output_root,
        stain_corrections=stain_corrections,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    _attempt_state["plans"] = plans
    if when_planned is not None:
        when_planned(plans)
    run_signals = _signal_declaration_across(plans)
    first_job = run_signals.first_job
    profile = resolve_measurement_profile(
        output_root,
        profile_path,
        minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
        channels=None if first_job is None else field_package_channels(first_job),
        named_channel_index=_named_package_channel(first_job),
        signal_markers=None if first_job is None else run_signals.signal_markers,
        confluence_area=confluence_area,
        excluded_edges=excluded_edges,
        minimum_cilium_length_um=minimum_cilium_length_um,
        # The plan read every job's channels with this machine's markers and
        # the definitions the run folder's records carry; the profile binds
        # them the same way.
        marker_library=(
            None
            if first_job is None
            else local_declared_markers()
            .with_carried_entries(first_job.marker_entries, scope=f"the plan of {first_job.sample_id}")
            .library
        ),
    )
    profile_contract = MeasurementProfile.read_yaml(profile)
    profile_fingerprint = profile_contract.fingerprint()
    summary.profile_path = profile
    summary.profile_fingerprint = profile_fingerprint
    for plan in plans:
        summary.skipped_files.extend(str(path) for path in plan.skipped)
        summary.incomplete_fields.extend(
            f"{plan.folder.name}: {prefix}" for prefix in plan.incomplete
        )
        summary.unreadable_fields.extend(
            f"{plan.folder.name}: {prefix}" for prefix, _ in plan.unreadable
        )
        summary.uncalibrated_fields.extend(
            f"{plan.folder.name}: {prefix}" for prefix in plan.uncalibrated
        )
        summary.calibration_conflict_fields.extend(
            f"{plan.folder.name}: {conflict.field_prefix}"
            for conflict in plan.calibration_conflicts
        )

    emit = select_progress_sink(progress, progress_events)

    field_dirs: list[tuple[str, Path]] = []
    field_notices: dict[str, tuple[str, ...]] = {}
    jobs = [(plan, job) for plan in plans for job in plan.jobs]
    for plan in plans:
        for image in plan.on_another_cilium_stain:
            record_image_on_another_cilium_stain(
                image, source_folder=str(plan.folder), index=0, total=len(jobs),
                summary=summary, emit=emit,
            )
    def record_field_failure(
        plan, job: FieldJob, index: int, err: CiliaScopeError, *, elapsed_seconds: float | None = None,
    ) -> None:
        emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                           phase="failed", outcome="failed", detail=err.code.value,
                           message=err.message, elapsed_seconds=elapsed_seconds))
        summary.outcomes.append(
            FieldOutcome(
                sample_id=job.sample_id,
                source_folder=str(plan.folder),
                status="failed",
                error_code=err.code.value,
                error_message=err.message,
                error_detail=field_failure_detail(err),
            )
        )

    for index, (plan, job) in enumerate(jobs, start=1):
        if should_cancel is not None and should_cancel():
            # Stop before starting this field. Every field already
            # completed wrote its own record last, so a field is
            # measured-and-recorded or absent, never partial; the
            # concatenation below and a later resumed run pick up exactly
            # where this one stopped. The marker is informational: a
            # resume keys on each field's settings record, not on it.
            summary.cancelled = True
            emit(run_message("cancelled by request", phase="cancelled"))
            break
        started = monotonic()
        field_dir = output_root / FIELDS_DIRNAME / job.sample_id
        try:
            settings = _run_settings_fingerprint(
                pairing=pairing,
                profile_fingerprint=profile_fingerprint,
                annotator=annotator,
                job=job,
                cilium_runner_kwargs=cilium_runner_kwargs,
                nucleus_filter=nucleus_filter,
                nucleus_inference=nucleus_inference,
                cilium_length_bounds=cilium_length_bounds,
            )
        except CiliaScopeError as err:
            record_field_failure(plan, job, index, err)
            continue

        reusable = _completed_field_record(field_dir, settings=settings)
        if reusable is not None:
            # The measurement stands; the record names the sources this run
            # plans for the same stains.
            record_planned_stain_sources(field_dir, job)
            if field_record_is_edited(reusable):
                summary.edited_fields.append(job.sample_id)
            emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                               phase="reused", outcome="reused",
                               detail=(
                                   "edited by hand, kept; already measured, reusing"
                                   if field_record_is_edited(reusable)
                                   else "already measured, reusing"
                               ),
                               nucleus_count=reusable.get("nucleus_count"),
                               cilium_count=reusable.get("cilium_count")))
            summary.outcomes.append(
                FieldOutcome(
                    sample_id=job.sample_id,
                    source_folder=str(plan.folder),
                    status="reused",
                    cilium_count=reusable.get("cilium_count"),
                    nucleus_count=reusable.get("nucleus_count"),
                    inference_seconds=reusable.get("inference_seconds"),
                    measured_package_manifest_sha256=reusable.get(MEASURED_PACKAGE_KEY),
                    signal_markers_measured=run_signals.signal_markers_by_field.get(
                        job.sample_id
                    ),
                )
            )
            field_dirs.append((str(plan.folder), field_dir))
            continue

        emit(
            FieldProgress(
                sample_id=job.sample_id,
                index=index,
                total=len(jobs),
                phase="measuring",
            )
        )
        field_kwargs: dict[str, object] = {}
        if cilium_runner_kwargs is not None:
            field_kwargs["cilium_runner_kwargs"] = dict(cilium_runner_kwargs)
        # The field is not reusable as it stands. What an earlier attempt
        # left is put right first. A package a person edited is kept and
        # measured as it is (_measure_kept_edit_in_place). Any other field is
        # predicted and measured in a directory of its own, without the field
        # lock, while the package in place and its record stay as they are;
        # the new package, its tables and its record are then put in place
        # together under the lock, so a reader of the folder never pairs the
        # new package with the old record.
        attempt_dir = field_dir / _ATTEMPT_DIRNAME
        with field_dir_lock(field_dir):
            _recover_orphaned_package(field_dir)
            _recover_orphaned_measure_output(field_dir)
            remove_tree(attempt_dir)
            prior_record = read_field_record(field_dir)
            starting_generation = _field_generation(prior_record)
            kept_edit = field_record_is_edited(prior_record) and (
                field_dir / PACKAGE_DIRNAME
            ).is_dir()
        try:
            if kept_edit:
                result = _measure_kept_edit_in_place(
                    job,
                    field_dir=field_dir,
                    profile_path=profile,
                    settings=settings,
                    profile_contract=profile_contract,
                )
            else:
                result = run_field(
                    job,
                    pairing=pairing,
                    profile_path=profile,
                    annotator=annotator,
                    field_dir=attempt_dir,
                    plugin_version=plugin_version,
                    log_root=output_root / "inference_logs",
                    allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
                    nucleus_filter=nucleus_filter,
                    nucleus_inference=nucleus_inference,
                    cilium_length_bounds=cilium_length_bounds,
                    **field_kwargs,
                )
        except CiliaScopeError as err:
            with field_dir_lock(field_dir):
                # A package predicted and then not measured is kept, so the
                # masks the model found can be looked at, with a record that
                # says it was not measured; the next run does the field again.
                if (
                    not kept_edit
                    and is_written_package(attempt_dir / PACKAGE_DIRNAME)
                    and _field_generation(read_field_record(field_dir)) == starting_generation
                ):
                    install_package_with_record(
                        field_dir,
                        attempt_dir / PACKAGE_DIRNAME,
                        _unmeasured_record(field_dir, job=job, attempt_dir=attempt_dir),
                    )
                remove_tree(attempt_dir)
            # One field's failure is recorded and the run goes on. The
            # record is what stops a short output from reading as a
            # complete one: whoever reads the run record can see that
            # the field was attempted and why it produced no rows,
            # rather than having to notice the absence.
            record_field_failure(plan, job, index, err, elapsed_seconds=monotonic() - started)
            continue

        except BaseException:
            # The run is ending here (an interruption, or a fault that is
            # not this field's to report). The field is left as it was, so
            # the next run can do it again.
            with field_dir_lock(field_dir):
                remove_tree(attempt_dir)
            raise

        if kept_edit:
            summary.edited_fields.append(job.sample_id)
        else:
            # Before the field record, which marks the field complete and
            # reusable: a field a later run reuses always has its notices.
            record_field_notices(
                attempt_dir / MEASURE_DIRNAME, result.notices, profile_contract
            )
            with field_dir_lock(field_dir):
                # A field the plugin wrote while this one was predicted (its
                # generation moved on) keeps what the person wrote.
                changed = (
                    _field_generation(read_field_record(field_dir)) != starting_generation
                )
                if not changed:
                    _install_attempt(
                        field_dir,
                        attempt_dir,
                        record=_field_record(
                            field_dir,
                            job=job,
                            result=result,
                            settings=settings,
                            attempt_dir=attempt_dir,
                        ),
                    )
                remove_tree(attempt_dir)
            if changed:
                emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                                   phase="failed", outcome="failed",
                                   detail=FIELD_CHANGED_DURING_RUN,
                                   elapsed_seconds=monotonic() - started))
                summary.outcomes.append(
                    FieldOutcome(
                        sample_id=job.sample_id,
                        source_folder=str(plan.folder),
                        status="failed",
                        error_code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION.value,
                        error_message=FIELD_CHANGED_DURING_RUN,
                    )
                )
                continue
        unresolved = (
            f"{result.unresolved_parent_count} "
            f"{'cilium' if result.unresolved_parent_count == 1 else 'cilia'} "
            "found no parent nucleus in reach; ciliation rate waits on review"
            if result.unresolved_parent_count
            else None
        )
        if kept_edit:
            unresolved = "edited by hand, kept; measured as edited"
        else:
            # The pixels of a dropped piece are not in the stored nucleus
            # mask, so the line that reports the image says so.
            dropped = stray_pieces_dropped_sentence(result.stray_nucleus_pieces_dropped)
            unresolved = "; ".join(part for part in (unresolved, dropped) if part) or None
        emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                           phase="done", outcome="measured", detail=unresolved,
                           nucleus_count=result.nucleus_count,
                           cilium_count=result.cilium_count,
                           elapsed_seconds=monotonic() - started,
                           worker_cold_start=result.worker_cold_start))
        summary.outcomes.append(
            FieldOutcome(
                sample_id=job.sample_id,
                source_folder=str(plan.folder),
                status="measured",
                cilium_count=result.cilium_count,
                nucleus_count=result.nucleus_count,
                inference_seconds=result.inference_seconds,
                unresolved_parent_count=result.unresolved_parent_count,
                measured_package_manifest_sha256=(
                    read_field_record(field_dir) or {}
                ).get(MEASURED_PACKAGE_KEY),
                signal_markers_measured=run_signals.signal_markers_by_field.get(job.sample_id),
            )
        )
        field_dirs.append((str(plan.folder), field_dir))
        field_notices[job.sample_id] = result.notices

    summary.notices = [
        *confluence_folder_notices(profile, field_total=len(field_dirs)),
        *collect_folder_notices(field_dirs, field_notices, profile_contract),
    ]
    table_row_counts = concatenate_tables(output_root, field_dirs)
    _attempt_state["table_row_counts"] = table_row_counts
    manifest_name, fields_without_manifest = _publish_folder_run_manifest(
        output_root,
        field_dirs,
        summary=summary,
        profile_fingerprint=profile_fingerprint,
    )
    _write_run_record(
        summary,
        plans=plans,
        table_row_counts=table_row_counts,
        measurement_run_manifest=manifest_name,
        fields_without_manifest=fields_without_manifest,
    )
    emit(run_message(
        f"measured {len(summary.measured)}, reused {len(summary.reused)}, "
        f"failed {len(summary.failed)}",
        phase="summary",
    ))
    return summary


def run_batch(
    folders: list[str | Path],
    *,
    output_dir: str | Path,
    pairing: ModelPairing,
    profile_path: str | Path,
    annotator: str,
    plugin_version: str | None,
    cohort_name: str,
    convention_name: str | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    packed_cilium_model_channel: int | None = None,
    stain_corrections: StainCorrections | None = None,
    progress: Callable[[str], None] | None = None,
    progress_events: ProgressSink | None = None,
    should_cancel: Callable[[], bool] | None = None,
    allow_multiple_cilia_per_nucleus: bool = False,
    minimum_nucleus_diameter_um: float | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    when_planned: Callable[[tuple[FolderPlan, ...]], None] | None = None,
) -> BatchRunSummary:
    """Plan all folders, then predict and measure each field. Reuse matching results and
    measure edited packages without predicting again. A concurrent edit supersedes
    new results.

    Keep successful predictions even when measurement fails. Record individual field
    failures and continue. Refuse two-pass output before writing. Other run-level
    failures raise RunStopped with a recorded reason.
    """

    refuse_writing_into_ciliaml_measurement(output_dir)
    refuse_a_folder_batch_predict_wrote(output_dir)
    attempt_state: dict[str, object] = {}
    try:
        return _run_batch_unchecked(
            folders,
            output_dir=output_dir,
            pairing=pairing,
            profile_path=profile_path,
            annotator=annotator,
            plugin_version=plugin_version,
            cohort_name=cohort_name,
            convention_name=convention_name,
            packed_channel_bindings=packed_channel_bindings,
            packed_cilium_model_channel=packed_cilium_model_channel,
            stain_corrections=stain_corrections,
            progress=progress,
            progress_events=progress_events,
            should_cancel=should_cancel,
            allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
            minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
            confluence_area=confluence_area,
            excluded_edges=excluded_edges,
            minimum_cilium_length_um=minimum_cilium_length_um,
            cilium_runner_kwargs=cilium_runner_kwargs,
            pixel_size_decisions=pixel_size_decisions,
            nucleus_filter=nucleus_filter,
            nucleus_inference=nucleus_inference,
            cilium_length_bounds=cilium_length_bounds,
            when_planned=when_planned,
            _attempt_state=attempt_state,
        )
    except Exception as error:
        summary = attempt_state.get("summary")
        plans = attempt_state.get("plans")
        row_counts = attempt_state.get("table_row_counts")
        if isinstance(summary, BatchRunSummary) and isinstance(plans, tuple):
            stopped = stop_run(
                summary,
                error,
                participle="measuring",
                planned_count=sum(len(plan.jobs) for plan in plans),
                failure_code=CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE,
            )
            try:
                # A refusal while planning comes before the folder is made.
                summary.output_dir.mkdir(parents=True, exist_ok=True)
                _write_run_record(
                    summary,
                    plans=plans,
                    table_row_counts=row_counts if isinstance(row_counts, dict) else {},
                )
            except OSError as record_error:
                # The record is the write that failed, or it fails for the
                # same cause; the stop is still reported to the caller.
                stopped.record_not_written(record_error)
            raise stopped from error
        raise


def _named_package_channel(job: FieldJob | None) -> int | None:
    """The package channel named as the one the cilium model reads for ``job``, if any."""

    overrides = None if job is None else field_package_spec_overrides(job)
    return None if overrides is None else overrides.cilium_bootstrap_channel_index


@dataclass(frozen=True)
class _RunSignalDeclaration:
    """The job whose channels stand for the run, and the signal markers it measures.

    ``signal_markers`` are every marker any job carries
    (:func:`~ciliascope.batch.field_plan.signal_markers_of_run`), and
    ``signal_markers_by_field`` the ones each job carries, by sample id.
    """

    first_job: FieldJob | None
    signal_markers: tuple[str, ...] = ()
    signal_markers_by_field: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _signal_declaration_across(plans: Sequence[FolderPlan]) -> _RunSignalDeclaration:
    """Return the run's representative first job and validated signal markers across
    ``plans`` via :func:`~ciliascope.batch.field_plan.signal_markers_of_run`. Refuses
    signal-marker disagreement among folder-following images before inference starts.
    Images with own decisions carrying fewer markers receive empty cells for absent
    markers.
    """

    jobs = [job for plan in plans for job in plan.jobs]
    by_field = {job.sample_id: signal_marker_declaration(job) for job in jobs}
    markers = signal_markers_of_run(
        (job.sample_id, by_field[job.sample_id], not job.named_for_the_image.is_empty())
        for job in jobs
    )
    return _RunSignalDeclaration(
        first_job=jobs[0] if jobs else None,
        signal_markers=markers,
        signal_markers_by_field=by_field,
    )


__all__ = [
    "FieldRunResult",
    "run_batch",
    "run_field",
]
