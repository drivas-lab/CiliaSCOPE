"""Measure sample packages, one field or a whole folder run.

Measurement runs through the same entry point a user calls by hand, so
a batch-measured field and a hand-measured field are measured by one
implementation rather than two that can drift.

:func:`measure_batch` is the second pass of a reviewed folder run. It
measures whatever package each field holds at the time, whichever path
wrote it, and concatenates the per-field tables into folder tables.

Notes
-----
Every run materializes its effective profile beside the run record. The
packaged presets state no minimum nucleus diameter, and the measurement
layer refuses to count nucleus instances until one is stated, so a batch
measured with a preset needs the statement supplied at the point of use.
Keeping the effective profile beside the record, whether or not it needed
that added statement, means the record never depends on an external preset
or custom source file.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from ciliascope.batch.progress import (
    FieldProgress,
    ProgressSink,
    run_message,
    select_progress_sink,
)
from ciliascope.batch.field_plan import (
    ChannelDeclaration,
    ImageOnAnotherCiliumStain,
    images_on_another_cilium_stain,
    require_one_cilium_stain,
    signal_markers_of_run,
)
from ciliascope.batch.run_stop import stop_run
from ciliascope.batch.records import (
    _CONCATENATED_TABLES,
    FIELD_BY_FIELD_REVIEW_STATUS,
    PER_CILIUM_TABLE,
    BatchRunSummary,
    FieldOutcome,
    FolderNotice,
    _bump_field_generation,
    MEASURED_PACKAGE_KEY,
    NO_PACKAGE_TO_MEASURE,
    CILIUM_CHANNEL_MOVED_SINCE_FOUND,
    FOLDER_STAINS_NOT_IN_PACKAGE,
    _completed_field_record,
    _field_generation,
    _field_record_entry,
    concatenate_tables,
    field_failure_detail,
    measured_review_status,
    package_manifest_sha256,
    read_field_notices,
    record_image_on_another_cilium_stain,
    write_field_notices,
)
from ciliascope.io.folder_run_layout import (
    with_package_pixel_size_record,
    FIELD_RECORD_NAME,
    FIELDS_DIRNAME,
    MEASURE_DIRNAME,
    MEASURE_INCOMING_DIRNAME,
    MEASURE_PACKAGE_SNAPSHOT_DIRNAME,
    MEASURE_SUPERSEDED_DIRNAME,
    PACKAGE_DIRNAME,
    RUN_RECORD_NAME,
    CILIUM_CHANNEL_MOVED_KEY,
    NamedForTheImage,
    field_record_is_edited,
    field_record_masks_to_find_again,
    read_field_record,
    remove_tree,
    restore_interrupted_package_swap,
)
from ciliascope.contracts.channels import SampleChannels
from ciliascope.contracts.measurement_profile import MeasurementProfile
from ciliascope.contracts.measurement_run import (
    MEASUREMENT_RUN_SCHEMA_VERSION,
    current_table_contract_versions,
)
from ciliascope.contracts.sample_package_errors import (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode, code_for_exception
from ciliascope.measurement.estimator_execution import MeasurementRuntimeError
from ciliascope.io.workspace.ciliaml_workspace import (
    CILIAML_PACKAGE_REFUSAL,
    refuse_writing_into_ciliaml_measurement,
)
from ciliascope.io.workspace.field_lock import field_dir_lock
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.io.package.reader import (
    PackageChannelDeclaration,
    read_package_channel_declaration,
)
from ciliascope.knowledge.declared_markers import (
    CarriedMarkerDefinitionRefused,
    local_declared_markers,
)
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.measurement.ciliation_exclusions import ciliation_exclusion_notice
from ciliascope.measurement.effective_profile import (
    CONFLUENCE_FLOOR_NOT_APPLIED,
    confluence_floor_was_not_applied,
    materialize_effective_profile,
)
from ciliascope.measurement.profile_reading import (
    MeasurementProfileUnusable,
    plain_problem,
    profile_label,
)
from ciliascope.measurement.payload_validation import _timestamp_now_utc
from ciliascope.measurement.run import MeasurementRunRequest, run_measurement
from ciliascope.measurement.signal_roles import segmentation_marker_id, signal_marker_ids
from ciliascope.measurement.run_manifest import (
    FOLDER_RUN_SAMPLES_DIRNAME,
    MEASUREMENT_RUN_MANIFEST_FILENAME,
    publish_folder_run_manifest,
)


def measure_field_package(
    *,
    package_dir: Path,
    measure_dir: Path,
    profile_path: Path,
    sample_id: str,
) -> tuple[str, ...]:
    """Measure one field and return its notices. Skip centerline write-back for snapshot
    copies. Preserve package and measurement error codes with field context.
    """

    def field_failure(
        code: CiliaScopeErrorCode, message: str, cause: BaseException
    ) -> CiliaScopeError:
        context = dict(cause.context) if isinstance(cause, CiliaScopeError) else {}
        context.update(
            sample_id=sample_id,
            package_dir=str(package_dir),
            detail=f"{type(cause).__name__}: {cause}",
        )
        return CiliaScopeError(code=code, message=message, context=context)

    try:
        result = run_measurement(
            MeasurementRunRequest(
                sample_dirs=(Path(package_dir),),
                output=Path(measure_dir),
                profile_path=Path(profile_path),
                write_back_centerlines=(
                    Path(package_dir).name != MEASURE_PACKAGE_SNAPSHOT_DIRNAME
                ),
            )
        )
        return tuple(result.notices)
    except CiliaScopeError as err:
        if CILIAML_PACKAGE_REFUSAL in err.message:
            raise field_failure(err.code, _CILIAML_PACKAGE_SENTENCE, err) from err
        unreadable = _UNREADABLE_PACKAGE_SENTENCES.get(err.code)
        if unreadable is not None:
            raise field_failure(err.code, unreadable, err) from err
        err.context.setdefault("sample_id", sample_id)
        err.context.setdefault("package_dir", str(package_dir))
        raise
    except (SamplePackageIntegrityError, SamplePackageSemanticError) as err:
        code = CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY
        sentence = (
            _CILIAML_PACKAGE_SENTENCE
            if str(err).endswith(CILIAML_PACKAGE_REFUSAL)
            else _UNREADABLE_PACKAGE_SENTENCES[code]
        )
        raise field_failure(code, sentence, err) from err
    except MeasurementRuntimeError as err:
        raise field_failure(
            code_for_exception(err) or CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE,
            FIELD_MEASUREMENT_FAILED,
            err,
        ) from err
    except Exception as err:
        err.add_note(f"while measuring {sample_id} from {package_dir}")
        raise


# What a folder run records for a field whose package cannot be read as
# written, by the code the package refusal carries.
_UNREADABLE_PACKAGE_SENTENCES: dict[CiliaScopeErrorCode, str] = {
    CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY: (
        "Its sample package no longer matches what its manifest records, so it "
        "was not measured; restore the package from a copy or predict the image again."
    ),
    CiliaScopeErrorCode.PACKAGE_SCHEMA_PREDATES_VERSIONING: (
        "Its sample package is written in a form this version of CiliaSCOPE does "
        "not read, so it was not measured."
    ),
}

# A package CiliaML wrote is refused by its reader as a semantic fault and
# carries the integrity code, but nothing in it changed and restoring it from a
# copy would not help, so the reader's own reason is given instead.
_CILIAML_PACKAGE_SENTENCE = (
    f"It was not measured: its sample package {CILIAML_PACKAGE_REFUSAL.removeprefix('it ')}."
)

FIELD_MEASUREMENT_FAILED = (
    "Measuring it failed, so the tables hold no row of it; the run record gives the cause."
)
"""What a folder run records for a field whose measurement failed part way."""


def _own_exclusion_notice(measure_dir: Path, profile: MeasurementProfile) -> str | None:
    """The linked-cilia sentence one field's own per-cilium table gives, if any."""

    table = measure_dir / PER_CILIUM_TABLE
    return ciliation_exclusion_notice([table], profile) if table.is_file() else None


def record_field_notices(
    measure_dir: Path,
    notices: Iterable[str],
    profile: MeasurementProfile,
) -> None:
    """Keep what one field's measurement reported beside the tables it wrote.

    When a later run reuses these tables it also needs the field's warnings.
    Only the linked cilia excluded from percent_ciliated are counted afresh
    from the per-cilium tables when the folder is joined.
    """

    kept = list(dict.fromkeys(notices))
    if kept:
        rebuilt = _own_exclusion_notice(Path(measure_dir), profile)
        kept = [text for text in kept if text != rebuilt]
    write_field_notices(measure_dir, kept)


def collect_folder_notices(
    field_dirs: Iterable[tuple[str, Path]],
    field_notices: Mapping[str, Iterable[str]],
    profile: MeasurementProfile,
) -> list[FolderNotice]:
    """Recount profile-excluded cilia across all joined tables. Group other notices in
    first-seen order, including saved notices from reused fields and omitting
    curvature verification.
    """

    joined = list(field_dirs)
    tables = {
        field_dir.name: field_dir / MEASURE_DIRNAME / PER_CILIUM_TABLE
        for _source_folder, field_dir in joined
    }
    present = {sample_id: path for sample_id, path in tables.items() if path.is_file()}
    own_exclusion_text: dict[str, str | None] = {
        sample_id: _own_exclusion_notice(path.parent, profile)
        for sample_id, path in present.items()
    }
    notices: list[FolderNotice] = []
    folder_exclusion = ciliation_exclusion_notice(list(present.values()), profile)
    if folder_exclusion is not None:
        notices.append(
            FolderNotice(
                text=folder_exclusion,
                field_count=sum(text is not None for text in own_exclusion_text.values()),
                field_total=len(joined),
            )
        )
    grouped: dict[str, int] = {}
    for _source_folder, field_dir in joined:
        sample_id = field_dir.name
        own = own_exclusion_text.get(sample_id)
        returned = (
            field_notices[sample_id]
            if sample_id in field_notices
            else read_field_notices(field_dir / MEASURE_DIRNAME)
        )
        for text in dict.fromkeys(returned):
            if text.startswith(
                ("Curvature verification is absent:", "Curvature verification is failed:")
            ):
                continue
            if text != own:
                grouped[text] = grouped.get(text, 0) + 1
    notices.extend(
        FolderNotice(text=text, field_count=count, field_total=len(joined))
        for text, count in grouped.items()
    )
    return notices


MEASUREMENT_CHANGED_DURING_RUN = (
    "The image was saved again while the run was measured, so its tables were "
    "not kept; measure the run again."
)


def resolve_measurement_profile(
    output_dir: str | Path,
    profile_path: str | Path,
    *,
    minimum_nucleus_diameter_um: float | None,
    channels: SampleChannels | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
    signal_markers: tuple[str, ...] | None = None,
) -> Path:
    """Write one effective profile with the run’s thresholds, edge and confluence rules
    and signal bindings. Every field uses and hashes that copy.
    """

    profile = Path(profile_path)
    try:
        return materialize_effective_profile(
            output_dir,
            profile,
            minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
            channels=channels,
            confluence_area=confluence_area,
            excluded_edges=excluded_edges,
            minimum_cilium_length_um=minimum_cilium_length_um,
            marker_library=marker_library,
            named_channel_index=named_channel_index,
            signal_markers=signal_markers,
        )
    except (TypeError, ValueError) as err:
        # One sentence naming the profile and what is wrong with it; the
        # contract's own wording stays on the chained cause.
        message = (
            err.sentence
            if isinstance(err, MeasurementProfileUnusable)
            else MeasurementProfileUnusable(
                profile_label(profile), plain_problem(err)
            ).sentence
        )
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=message,
            context={
                "profile_path": str(profile),
                "minimum_nucleus_diameter_um": minimum_nucleus_diameter_um,
                "confluence_area": confluence_area,
                "excluded_edges": excluded_edges,
                "minimum_cilium_length_um": minimum_cilium_length_um,
            },
        ) from err


def confluence_folder_notices(written_profile: Path, *, field_total: int) -> list[FolderNotice]:
    """The folder notice for a confluence floor the run could not apply.

    Every field of a folder run is measured with the written effective
    profile, which records the confluence that was measured. When the run or
    the profile asked for ``nuclei_meeting_minimum_diameter`` with no minimum
    stated, the record beside that copy says so, and the folder says it once,
    for all its fields.
    """

    if not confluence_floor_was_not_applied(written_profile):
        return []
    return [
        FolderNotice(
            text=CONFLUENCE_FLOOR_NOT_APPLIED,
            field_count=field_total,
            field_total=field_total,
        )
    ]


@dataclass(frozen=True)
class FieldChannelDeclaration:
    """The channels a run's packages declare, and the signal markers it measures.

    Attributes
    ----------
    channels : SampleChannels
        One field's package channel declaration.
    named_channel_index : int | None
        The channel of it a person named as the one the cilium model reads;
        ``None`` when the field's stains settled it.
    signal_markers : tuple[str, ...]
        The markers the run profiles in each cilium, every one any measured
        field carries (:func:`~ciliascope.batch.field_plan.signal_markers_of_run`).
    signal_markers_by_field : Mapping[str, tuple[str, ...]]
        The markers each field carries, by sample id: a field is measured
        for those, and its cells for the others are empty.
    """

    channels: SampleChannels
    named_channel_index: int | None
    signal_markers: tuple[str, ...] = ()
    signal_markers_by_field: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _named_for_the_image_alone(field_record: Mapping[str, object] | None) -> bool:
    """Whether a field record holds channel decisions made for its image alone.

    A record whose entries cannot be read holds no usable decision, as the
    folder planner reads it (:func:`ciliascope.batch.field_plan.plan_folder`).
    """

    try:
        return not NamedForTheImage.from_record(field_record).is_empty()
    except ValueError:
        return False


def _declared_field_channels(
    record: Mapping[str, object], output_root: Path
) -> tuple[
    MarkerLibrary, FieldChannelDeclaration | None, tuple[ImageOnAnotherCiliumStain, ...]
]:
    """Merge package and local markers, rejecting conflicting definitions. Set aside
    per-image segmentation-stain exceptions. Return the first usable declaration with
    run-wide signal markers, or None if no usable field remains.
    """

    declared = local_declared_markers()
    packages: dict[str, PackageChannelDeclaration] = {}
    named_alone: set[str] = set()
    for entry in record.get("fields", ()):  # type: ignore[union-attr]
        if not isinstance(entry, dict) or not entry.get("sample_id"):
            continue
        sample_id = str(entry["sample_id"])
        field_dir = output_root / FIELDS_DIRNAME / sample_id
        field_record = read_field_record(field_dir)
        if field_record_masks_to_find_again(field_record):
            continue
        package_dir = field_dir / PACKAGE_DIRNAME
        try:
            package = read_package_channel_declaration(package_dir)
        except ValueError:
            package = None
        if package is None:
            continue
        try:
            declared = declared.with_package_entries(
                package.marker_entries,
                package=f"sample {sample_id} ({package_dir})",
            )
        except CarriedMarkerDefinitionRefused as err:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
                message=str(err),
                context={"sample_id": sample_id},
            ) from err
        packages[sample_id] = package
        if _named_for_the_image_alone(field_record):
            named_alone.add(sample_id)
    library = declared.library

    declared_by: dict[str, tuple[ChannelDeclaration, PackageChannelDeclaration]] = {}
    for sample_id, package in packages.items():
        named = package.named_cilium_channel_index
        try:
            cilium = segmentation_marker_id(
                package.channels, marker_library=library, named_channel_index=named
            )
            signals = signal_marker_ids(
                package.channels, marker_library=library, named_channel_index=named
            )
        except ValueError:
            # The named channel carries no cilium stain; measuring this
            # package refuses it on its own, as one field's failure.
            continue
        if cilium is None:
            continue
        declared_by[sample_id] = ((cilium, signals), package)
    left_out = images_on_another_cilium_stain(
        (sample_id, cilium, sample_id in named_alone)
        for sample_id, ((cilium, _signals), _package) in declared_by.items()
    )
    left_out_ids = {image.name for image in left_out}

    measured = {
        sample_id: (declaration, package)
        for sample_id, (declaration, package) in declared_by.items()
        if sample_id not in left_out_ids
    }
    require_one_cilium_stain(
        (sample_id, cilium) for sample_id, ((cilium, _signals), _package) in measured.items()
    )
    signal_markers = signal_markers_of_run(
        (sample_id, signals, sample_id in named_alone)
        for sample_id, ((_cilium, signals), _package) in measured.items()
    )
    first = next(iter(measured.values()), None)
    if first is None:
        return library, None, left_out
    _declaration, package = first
    return (
        library,
        FieldChannelDeclaration(
            channels=package.channels,
            named_channel_index=package.named_cilium_channel_index,
            signal_markers=signal_markers,
            signal_markers_by_field={
                sample_id: signals
                for sample_id, ((_cilium, signals), _package) in measured.items()
            },
        ),
        left_out,
    )


def measure_output_complete(path: Path) -> bool:
    """Whether ``path`` holds all three of a field's measurement tables."""

    return all((path / name).is_file() for name in _CONCATENATED_TABLES)


def _recover_orphaned_measure_output(field_dir: Path) -> None:
    """Recover the newest complete measure directory after an interrupted swap."""

    measure_dir = field_dir / MEASURE_DIRNAME
    incoming = field_dir / MEASURE_INCOMING_DIRNAME
    superseded = field_dir / MEASURE_SUPERSEDED_DIRNAME
    if not measure_dir.exists():
        if measure_output_complete(incoming):
            incoming.rename(measure_dir)
        elif measure_output_complete(superseded):
            superseded.rename(measure_dir)
    if measure_dir.exists():
        remove_tree(incoming)
        remove_tree(superseded)


def _install_measure_output(field_dir: Path) -> Path | None:
    """Atomically expose a completed staged measurement under the field lock."""

    measure_dir = field_dir / MEASURE_DIRNAME
    incoming = field_dir / MEASURE_INCOMING_DIRNAME
    superseded = field_dir / MEASURE_SUPERSEDED_DIRNAME
    remove_tree(superseded)
    staged_old = None
    if measure_dir.exists():
        measure_dir.rename(superseded)
        staged_old = superseded
    incoming.rename(measure_dir)
    return staged_old


def _measure_settings_from_record(
    record: dict[str, object],
    *,
    profile_fingerprint: str,
) -> dict[str, str]:
    """Build the measure-pass reuse key from ``record["pairing_identity"]``,
    ``annotator``, ``profile_fingerprint``, ``MEASUREMENT_RUN_SCHEMA_VERSION``, and
    table contract versions.

    Package content changes are checked separately by manifest SHA-256 in
    :func:`~ciliascope.batch.records._completed_field_record`.
    """

    identity = record.get("pairing_identity")
    if not isinstance(identity, dict):
        identity = {}
    return {
        "measurement_run_schema_version": MEASUREMENT_RUN_SCHEMA_VERSION,
        **current_table_contract_versions(),
        "profile_fingerprint": profile_fingerprint,
        "cilium_model_content_sha256": str(
            identity.get("cilium_model_content_sha256", "")
        ),
        "nucleus_model_content_sha256": str(
            identity.get("nucleus_model_content_sha256", "")
        ),
        "cilium_profile_id": str(identity.get("cilium_profile_id", "")),
        "nucleus_profile_id": str(identity.get("nucleus_profile_id", "")),
        "annotator": str(record.get("annotator", "")),
    }


def _write_measure_field_record(
    field_dir: Path,
    *,
    predicted: dict[str, object],
    settings: dict[str, str],
    measured_package: str | None,
) -> dict[str, object]:
    # Measurement adds a completion state to the package record; it does not
    # replace the package's provenance. In particular ``edited`` protects a
    # hand-corrected package from a later Find all, and the live record's counts
    # describe the package actually measured more accurately than the
    # prediction run's roster entry can.
    record = read_field_record(field_dir) or {}
    for key in (
        "sample_id",
        "source_folder",
        "cilium_count",
        "nucleus_count",
        "inference_seconds",
    ):
        if key not in record:
            record[key] = predicted.get(key)
    record["status"] = "measured"
    record["settings"] = settings
    # The package the tables were measured from, so a later run reuses them
    # only while that package is still the one in place.
    if measured_package is None:
        record.pop(MEASURED_PACKAGE_KEY, None)
    else:
        record[MEASURED_PACKAGE_KEY] = measured_package
    _bump_field_generation(record)
    # Of the pixel size, the record says what the measured package says.
    record = with_package_pixel_size_record(record, field_dir / PACKAGE_DIRNAME)
    write_yaml(field_dir / FIELD_RECORD_NAME, record)
    return record


def _drop_measurements_superseded_during_run(
    summary: BatchRunSummary,
    field_dirs: list[tuple[str, Path]],
    *,
    settings: dict[str, str],
    emit: ProgressSink,
) -> list[tuple[str, Path]]:
    """Exclude tables whose package changed after that field was measured."""

    current: list[tuple[str, Path]] = []
    for index, (source_folder, field_dir) in enumerate(field_dirs, start=1):
        with field_dir_lock(field_dir):
            if _completed_field_record(field_dir, settings=settings) is not None:
                current.append((source_folder, field_dir))
                continue

        sample_id = field_dir.name
        prior = next(
            (outcome for outcome in summary.outcomes if outcome.sample_id == sample_id),
            None,
        )
        if prior is None:
            continue
        changed = FieldOutcome(
            sample_id=prior.sample_id,
            source_folder=prior.source_folder,
            status="failed",
            cilium_count=prior.cilium_count,
            nucleus_count=prior.nucleus_count,
            inference_seconds=prior.inference_seconds,
            error_code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION.value,
            error_message=MEASUREMENT_CHANGED_DURING_RUN,
        )
        summary.outcomes[summary.outcomes.index(prior)] = changed
        # Its rows are out of the joined tables, so it is not among the
        # edited fields those tables hold either.
        if sample_id in summary.edited_fields:
            summary.edited_fields.remove(sample_id)
        emit(
            FieldProgress(
                sample_id=sample_id,
                index=index,
                total=len(field_dirs),
                phase="failed",
                outcome="failed",
                detail=MEASUREMENT_CHANGED_DURING_RUN,
            )
        )
    return current


def _publish_folder_run_manifest(
    tables_root: Path,
    field_dirs: list[tuple[str, Path]],
    *,
    summary: BatchRunSummary,
    profile_fingerprint: str | None,
) -> tuple[str | None, list[str]]:
    """Clear any prior run manifest and ``samples/`` directory under ``tables_root``,
    then publish a new folder manifest if ``summary.terminal_status`` is ``complete``
    or ``partial`` and every joined field has its own manifest. Returns
    ``(manifest_filename_or_None, missing_sample_ids)``. Failed or cancelled runs
    publish no manifest.
    """

    stale_manifest = tables_root / MEASUREMENT_RUN_MANIFEST_FILENAME
    if stale_manifest.exists():
        stale_manifest.unlink()
    remove_tree(tables_root / FOLDER_RUN_SAMPLES_DIRNAME)
    missing = [
        field_dir.name
        for _source_folder, field_dir in field_dirs
        if not (field_dir / MEASURE_DIRNAME / MEASUREMENT_RUN_MANIFEST_FILENAME).is_file()
    ]
    if missing or not field_dirs or summary.terminal_status not in {"complete", "partial"}:
        return None, missing
    path = publish_folder_run_manifest(
        run_root=tables_root,
        field_measure_dirs=[
            (field_dir.name, field_dir / MEASURE_DIRNAME)
            for _source_folder, field_dir in field_dirs
        ],
        measurement_profile_fingerprint=profile_fingerprint,
        timestamp_utc=_timestamp_now_utc(),
    )
    return path.name, []


def _write_measure_run_record(
    record: dict[str, object],
    *,
    summary: BatchRunSummary,
    profile: Path | None,
    profile_fingerprint: str | None,
    table_row_counts: dict[str, int],
    record_dirs: tuple[Path, ...] | None = None,
    measurement_run_manifest: str | None = None,
    fields_without_manifest: list[str] | None = None,
) -> None:
    outcome_by_id = {o.sample_id: o for o in summary.outcomes}
    fields: list[dict[str, object]] = []
    for entry in record.get("fields", []):  # type: ignore[assignment]
        if not isinstance(entry, dict):
            continue
        sample_id = entry.get("sample_id")
        outcome = outcome_by_id.get(sample_id)  # type: ignore[arg-type]
        # A field the measure pass touched is reported from its outcome;
        # a field it did not reach (a prediction failure with no package,
        # or a field past a cancel) keeps its prediction-pass entry, so
        # the record never drops a field it once named.
        fields.append(_field_record_entry(outcome) if outcome else entry)

    updated = dict(record)
    updated["phase"] = "measured"
    updated["cancelled"] = summary.cancelled
    updated["terminal_status"] = summary.terminal_status
    updated["run_error"] = summary.run_error
    updated["run_error_detail"] = summary.run_error_detail
    updated["field_counts"] = {
        "measured": len(summary.measured),
        "reused": len(summary.reused),
        "skipped": len(summary.skipped),
        "failed": len(summary.failed),
    }
    updated["table_row_counts"] = dict(table_row_counts)
    updated["measurement_run_manifest"] = measurement_run_manifest
    updated["fields_without_manifest"] = list(fields_without_manifest or [])
    updated["fields"] = fields
    # The fields in this run's tables whose package a person edited by hand,
    # named as a one-pass run's record names them, and the review statement
    # that goes with them.
    updated["edited_fields"] = list(summary.edited_fields)
    updated["notices"] = [notice.to_record() for notice in summary.notices]
    updated["review_status"] = measured_review_status(
        record.get("review_status"), edited=bool(summary.edited_fields)
    )
    for directory in dict.fromkeys(record_dirs or (summary.output_dir,)):
        directory = Path(directory)
        record_value = dict(updated)
        record_value["measurement_profile"] = (
            None
            if profile is None or profile_fingerprint is None
            else {
                "path": profile.relative_to(directory).as_posix(),
                "fingerprint": profile_fingerprint,
            }
        )
        write_yaml(directory / RUN_RECORD_NAME, record_value)


def fields_ready_to_measure(store, statuses=None) -> tuple:
    """Fields whose package exists, whichever path wrote it.

    A folder predicted one image at a time from the live surface has no
    batch run record; its fields are still measurable. The gate therefore
    reads the per-field state the working store already tracks. ``store``
    is a :class:`ciliascope.cohort.working_store.CohortWorkingStore`; the
    statuses it returns carry ``sample_id`` and ``source_folder``.
    """

    if statuses is None:
        statuses = store.statuses()
    return tuple(s for s in statuses if s.has_package)


def fields_require_minimum_nucleus_diameter(store, statuses=None) -> bool:
    """Whether any prepared field may contribute nucleus measurements.

    The working store records per-package nucleus counts at materialization.
    A package whose count is absent is treated conservatively as
    nucleus-bearing: requiring an explicit size floor is safe, while assuming
    zero could let a folder run fail only after reaching that field.
    """

    return any(
        status.nucleus_count is None or int(status.nucleus_count) > 0
        for status in fields_ready_to_measure(store, statuses=statuses)
    )


def _record_for_fields(
    fields: Iterable[tuple[str, str]],
    *,
    annotator: str | None,
    cohort_name: str | None,
    fields_root: Path | None = None,
) -> dict[str, object]:
    """Build a synthetic ``phase="predicted"`` run record (``models=None``,
    ``review_status=FIELD_BY_FIELD_REVIEW_STATUS``) for ``(sample_id,
    source_folder)`` pairs written outside a batch prediction pass.

    Populates per-field object counts and ``inference_seconds`` from
    ``fields_root/<sample_id>/`` records when present. Raises ``CiliaScopeError``
    (``MISSING_MEASUREMENT_INPUT``) if ``annotator`` or ``cohort_name`` is blank.
    """

    def counts_for(sample_id: str) -> dict[str, object]:
        blank = {"cilium_count": None, "nucleus_count": None, "inference_seconds": None}
        if fields_root is None:
            return blank
        record = read_field_record(Path(fields_root) / sample_id)
        if record is None:
            return blank
        return {key: record.get(key) for key in blank}

    if not (annotator or "").strip() or not (cohort_name or "").strip():
        # A record is provenance; a blank annotator or folder name would
        # imply a traceability that does not exist.
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            message=(
                "measuring fields without a run record needs the annotator "
                "and the folder name that record will carry"
            ),
            context={"annotator": annotator or "", "cohort_name": cohort_name or ""},
        )
    return {
        "kind": "batch_measurement_run",
        "phase": "predicted",
        "cohort_name": cohort_name,
        "cancelled": False,
        "annotator": annotator,
        "models": None,
        "review_status": FIELD_BY_FIELD_REVIEW_STATUS,
        "pairing_identity": {},
        "sources": [],
        "fields": [
            {
                "sample_id": sample_id,
                "source_folder": source_folder,
                "status": "predicted",
                **counts_for(sample_id),
                "error_code": None,
                "error_message": None,
            }
            for sample_id, source_folder in fields
        ],
    }


def _no_prediction_record(output_root: Path) -> CiliaScopeError:
    return CiliaScopeError(
        code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
        message=(
            f"no prediction run record at {output_root / RUN_RECORD_NAME}; run the "
            "prediction pass before measuring"
        ),
        context={"output_dir": str(output_root)},
    )


def _measurable_prediction_record(output_root: Path) -> dict:
    """The run record in ``output_root``, refused unless a measure pass can complete it."""

    record_path = output_root / RUN_RECORD_NAME
    record = read_yaml(record_path)
    if not isinstance(record, dict):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            message=f"prediction run record at {record_path} is unreadable",
            context={"output_dir": str(output_root)},
        )
    if record.get("phase") not in {"predicted", "measured"}:
        # A straight-through record carries no phase. Measuring over it
        # would rewrite it with the two-pass review status and claim an
        # editing opportunity that run never had.
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            message=(
                f"the run record at {record_path} was not a prediction "
                "pass; its fields were measured as they were predicted"
            ),
            context={"output_dir": str(output_root)},
        )
    return record


def refuse_a_folder_without_a_prediction_pass(output_dir: str | Path) -> None:
    """Raise ``CiliaScopeError`` (``MISSING_MEASUREMENT_INPUT``) unless ``output_dir``
    holds a readable two-pass run record (``phase`` ``"predicted"`` or
    ``"measured"``).
    """

    output_root = Path(output_dir)
    if not (output_root / RUN_RECORD_NAME).is_file():
        raise _no_prediction_record(output_root)
    _measurable_prediction_record(output_root)


def _measure_batch_unchecked(
    output_dir: str | Path,
    *,
    profile_path: str | Path,
    progress: Callable[[str], None] | None = None,
    progress_events: ProgressSink | None = None,
    should_cancel: Callable[[], bool] | None = None,
    minimum_nucleus_diameter_um: float | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
    fields: Iterable[tuple[str, str]] | None = None,
    annotator: str | None = None,
    cohort_name: str | None = None,
    tables_dir: str | Path | None = None,
    _attempt_state: dict[str, object],
) -> BatchRunSummary:
    """The measure pass; :func:`measure_batch` records a stop part way."""

    output_root = Path(output_dir)
    record_path = output_root / RUN_RECORD_NAME
    supplied = list(fields) if fields is not None else None
    if record_path.is_file():
        record = _measurable_prediction_record(output_root)
        if supplied:
            known = {
                str(entry.get("sample_id"))
                for entry in record.get("fields", [])
                if isinstance(entry, dict)
            }
            extra = [(sid, folder) for sid, folder in supplied if sid not in known]
            if extra:
                record["fields"] = [
                    *record.get("fields", []),
                    *_record_for_fields(
                        extra,
                        annotator=str(record.get("annotator") or "") or annotator,
                        cohort_name=str(record.get("cohort_name") or "") or cohort_name,
                        fields_root=output_root / FIELDS_DIRNAME,
                    )["fields"],
                ]
    elif supplied:
        record = _record_for_fields(
            supplied,
            annotator=annotator,
            cohort_name=cohort_name,
            fields_root=output_root / FIELDS_DIRNAME,
        )
    else:
        raise _no_prediction_record(output_root)

    if (cohort_name or "").strip():
        record["cohort_name"] = cohort_name
    summary = BatchRunSummary(
        output_dir=output_root,
        annotator=str(record.get("annotator", "")),
        cohort_name=str(record.get("cohort_name", "")),
    )
    tables_root = Path(tables_dir) if tables_dir is not None else output_root
    _attempt_state.update(
        record=record,
        summary=summary,
        tables_root=tables_root,
    )
    tables_root.mkdir(parents=True, exist_ok=True)
    marker_library, declaration, on_another_stain = _declared_field_channels(record, output_root)
    on_another_stain_by_id = {image.name: image for image in on_another_stain}

    def signal_markers_measured(sample_id: str) -> tuple[str, ...] | None:
        # A field whose package declared nothing the run could compare is
        # measured as its package stands; what it carries is not known here.
        if declaration is None:
            return None
        return declaration.signal_markers_by_field.get(sample_id)

    profile = resolve_measurement_profile(
        tables_root,
        profile_path,
        minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
        channels=None if declaration is None else declaration.channels,
        named_channel_index=None if declaration is None else declaration.named_channel_index,
        signal_markers=None if declaration is None else declaration.signal_markers,
        confluence_area=confluence_area,
        excluded_edges=excluded_edges,
        minimum_cilium_length_um=minimum_cilium_length_um,
        marker_library=marker_library,
    )
    profile_contract = MeasurementProfile.read_yaml(profile)
    profile_fingerprint = profile_contract.fingerprint()
    summary.profile_path = profile
    summary.profile_fingerprint = profile_fingerprint
    _attempt_state.update(
        profile=profile,
        profile_fingerprint=profile_fingerprint,
    )
    settings = _measure_settings_from_record(
        record, profile_fingerprint=profile_fingerprint
    )

    emit = select_progress_sink(progress, progress_events)

    # Every field the record names, in plan order. A field with no
    # package (a prediction failure) is skipped by the package guard
    # below; a field already measured under this profile is reused. The
    # status is not filtered here because a measure pass re-run reads a
    # record whose fields the previous measure pass already marked
    # measured, and those must still be found to be reused.
    entries = [
        entry
        for entry in record.get("fields", [])
        if isinstance(entry, dict) and entry.get("sample_id")
    ]
    field_dirs: list[tuple[str, Path]] = []
    field_notices: dict[str, tuple[str, ...]] = {}
    for index, entry in enumerate(entries, start=1):
        if should_cancel is not None and should_cancel():
            summary.cancelled = True
            emit(run_message("cancelled by request", phase="cancelled"))
            break
        started = monotonic()
        sample_id = str(entry.get("sample_id"))
        source_folder = str(entry.get("source_folder", ""))
        if sample_id in on_another_stain_by_id:
            # Refused before any reuse: tables measured earlier from masks
            # found on another stain than the rest must not join theirs.
            record_image_on_another_cilium_stain(
                on_another_stain_by_id[sample_id],
                source_folder=source_folder,
                index=index,
                total=len(entries),
                summary=summary,
                emit=emit,
            )
            continue
        field_dir = output_root / FIELDS_DIRNAME / sample_id
        package_dir = field_dir / PACKAGE_DIRNAME
        package_snapshot_dir = field_dir / MEASURE_PACKAGE_SNAPSHOT_DIRNAME
        incoming_measure_dir = field_dir / MEASURE_INCOMING_DIRNAME

        # Resolve reuse and take an immutable package snapshot under the field
        # lock, then release it before the expensive numerical pass. The live
        # editor must be able to mark/materialize this field on the GUI thread
        # while measurement runs. A monotonic field generation below decides
        # whether the staged result still describes the current package before
        # it is installed.
        with field_dir_lock(field_dir):
            # A package the editor or the predict pass left set aside is put
            # back first; read as it stands the field would be skipped as one
            # with no package.
            if field_dir.is_dir():
                restore_interrupted_package_swap(field_dir)
            _recover_orphaned_measure_output(field_dir)
            reusable = _completed_field_record(field_dir, settings=settings)
            if reusable is not None:
                if field_record_is_edited(reusable):
                    summary.edited_fields.append(str(sample_id))
                emit(FieldProgress(sample_id=sample_id, index=index, total=len(entries),
                                   phase="reused", outcome="reused",
                                   # The words a one-pass run uses for
                                   # the same field.
                                   detail=(
                                       "edited by hand, kept; already measured, reusing"
                                       if field_record_is_edited(reusable)
                                       else "already measured, reusing"
                                   ),
                                   nucleus_count=reusable.get("nucleus_count"),
                                   cilium_count=reusable.get("cilium_count")))
                summary.outcomes.append(
                    FieldOutcome(
                        sample_id=sample_id,
                        source_folder=source_folder,
                        status="reused",
                        cilium_count=reusable.get("cilium_count"),
                        nucleus_count=reusable.get("nucleus_count"),
                        inference_seconds=reusable.get("inference_seconds"),
                        measured_package_manifest_sha256=reusable.get(MEASURED_PACKAGE_KEY),
                        signal_markers_measured=signal_markers_measured(sample_id),
                    )
                )
                field_dirs.append((source_folder, field_dir))
                continue

            if not package_dir.is_dir():
                if entry.get("status") == "failed":
                    error_code = entry.get("error_code")
                    error_message = entry.get("error_message")
                    emit(
                        FieldProgress(
                            sample_id=sample_id,
                            index=index,
                            total=len(entries),
                            phase="failed",
                            outcome="failed",
                            # The code names the failure to a program; the
                            # recorded sentence, when there is one, is what a
                            # person reads.
                            detail=str(error_code) if error_code else None,
                            message=(
                                str(error_message)
                                if error_message
                                else "its prediction failed, so it was not measured"
                            ),
                        )
                    )
                    summary.outcomes.append(
                        FieldOutcome(
                            sample_id=sample_id,
                            source_folder=source_folder,
                            status="failed",
                            error_code=(str(error_code) if error_code else None),
                            error_message=(str(error_message) if error_message else None),
                            error_detail=entry.get("error_detail"),
                        )
                    )
                else:
                    emit(
                        FieldProgress(
                            sample_id=sample_id,
                            index=index,
                            total=len(entries),
                            phase="skipped",
                            outcome="skipped",
                            detail=NO_PACKAGE_TO_MEASURE,
                        )
                    )
                    summary.outcomes.append(
                        FieldOutcome(
                            sample_id=sample_id,
                            source_folder=source_folder,
                            status="skipped",
                            error_message=NO_PACKAGE_TO_MEASURE,
                        )
                    )
                continue

            # Masks found on another channel than the one the cilium model
            # now reads would be measured against the wrong channel, and a
            # package that could not take the folder's stains would be
            # measured under the stains it held; the field record says so.
            to_find_again = read_field_record(field_dir)
            if field_record_masks_to_find_again(to_find_again):
                refusal = (
                    CILIUM_CHANNEL_MOVED_SINCE_FOUND
                    if to_find_again.get(CILIUM_CHANNEL_MOVED_KEY) is True
                    else FOLDER_STAINS_NOT_IN_PACKAGE
                )
                emit(
                    FieldProgress(
                        sample_id=sample_id,
                        index=index,
                        total=len(entries),
                        phase="failed",
                        outcome="failed",
                        message=refusal,
                    )
                )
                summary.outcomes.append(
                    FieldOutcome(
                        sample_id=sample_id,
                        source_folder=source_folder,
                        status="failed",
                        error_code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION.value,
                        error_message=refusal,
                    )
                )
                continue

            remove_tree(package_snapshot_dir)
            remove_tree(incoming_measure_dir)
            starting_generation = _field_generation(read_field_record(field_dir))
            measured_package = package_manifest_sha256(field_dir)
            shutil.copytree(package_dir, package_snapshot_dir)

        emit(
            FieldProgress(
                sample_id=sample_id,
                index=index,
                total=len(entries),
                phase="measuring",
            )
        )
        try:
            # Measured as it is, with no centerlines written into the copy
            # (see measure_field_package).
            returned_notices = measure_field_package(
                package_dir=package_snapshot_dir,
                measure_dir=incoming_measure_dir,
                profile_path=profile,
                sample_id=sample_id,
            )
        except CiliaScopeError as err:
            remove_tree(package_snapshot_dir)
            remove_tree(incoming_measure_dir)
            emit(
                FieldProgress(
                    sample_id=sample_id,
                    index=index,
                    total=len(entries),
                    phase="failed",
                    outcome="failed",
                    detail=err.code.value,
                    message=err.message,
                    elapsed_seconds=monotonic() - started,
                )
            )
            summary.outcomes.append(
                FieldOutcome(
                    sample_id=sample_id,
                    source_folder=source_folder,
                    status="failed",
                    error_code=err.code.value,
                    error_message=err.message,
                    error_detail=field_failure_detail(err),
                )
            )
            continue
        except Exception:
            # Not this field's to report (an interruption, a fault in the
            # program): the run stops, and stop_run says how far it got.
            remove_tree(package_snapshot_dir)
            remove_tree(incoming_measure_dir)
            raise
        # Written into the staged directory, so the notices are installed and
        # later replaced together with the tables they describe.
        record_field_notices(incoming_measure_dir, returned_notices or (), profile_contract)

        changed_record: dict | None = None
        superseded_measure_dir: Path | None = None
        with field_dir_lock(field_dir):
            current_record = read_field_record(field_dir)
            # A package changed while it was measured, by the plugin (which
            # moves the generation on) or by any other writer (which changes
            # the manifest), makes these tables describe a package no longer
            # in place.
            if (
                _field_generation(current_record) != starting_generation
                or package_manifest_sha256(field_dir) != measured_package
            ):
                changed_record = current_record or {}
            else:
                superseded_measure_dir = _install_measure_output(field_dir)
                measured_record = _write_measure_field_record(
                    field_dir,
                    predicted=entry,
                    settings=settings,
                    measured_package=measured_package,
                )

        remove_tree(package_snapshot_dir)
        if changed_record is not None:
            remove_tree(incoming_measure_dir)
            emit(
                FieldProgress(
                    sample_id=sample_id,
                    index=index,
                    total=len(entries),
                    phase="failed",
                    outcome="failed",
                    detail=MEASUREMENT_CHANGED_DURING_RUN,
                    elapsed_seconds=monotonic() - started,
                )
            )
            summary.outcomes.append(
                FieldOutcome(
                    sample_id=sample_id,
                    source_folder=source_folder,
                    status="failed",
                    cilium_count=changed_record.get("cilium_count"),
                    nucleus_count=changed_record.get("nucleus_count"),
                    inference_seconds=changed_record.get("inference_seconds"),
                    error_code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION.value,
                    error_message=MEASUREMENT_CHANGED_DURING_RUN,
                )
            )
            continue

        if superseded_measure_dir is not None:
            remove_tree(superseded_measure_dir)
        if field_record_is_edited(measured_record):
            summary.edited_fields.append(str(sample_id))
        emit(FieldProgress(sample_id=sample_id, index=index, total=len(entries),
                           phase="done", outcome="measured",
                           detail=(
                               "edited by hand, kept; measured as edited"
                               if field_record_is_edited(measured_record)
                               else None
                           ),
                           nucleus_count=measured_record.get("nucleus_count"),
                           cilium_count=measured_record.get("cilium_count"),
                           elapsed_seconds=monotonic() - started))
        summary.outcomes.append(
            FieldOutcome(
                sample_id=sample_id,
                source_folder=source_folder,
                status="measured",
                cilium_count=measured_record.get("cilium_count"),
                nucleus_count=measured_record.get("nucleus_count"),
                inference_seconds=measured_record.get("inference_seconds"),
                measured_package_manifest_sha256=measured_record.get(MEASURED_PACKAGE_KEY),
                signal_markers_measured=signal_markers_measured(sample_id),
            )
        )
        field_dirs.append((source_folder, field_dir))
        field_notices[sample_id] = tuple(returned_notices or ())

    # A live editor can change a field after this pass measured it but while a
    # later field was still running. Its field record is changed under the same
    # lock, so revalidate every completion before joining tables. A superseded
    # field becomes an explicit failure and its old table is excluded rather
    # than letting a mixed-time cohort masquerade as one complete measurement.
    field_dirs = _drop_measurements_superseded_during_run(
        summary,
        field_dirs,
        settings=settings,
        emit=emit,
    )

    summary.notices = [
        *confluence_folder_notices(profile, field_total=len(field_dirs)),
        *collect_folder_notices(field_dirs, field_notices, profile_contract),
    ]
    table_row_counts = concatenate_tables(tables_root, field_dirs)
    _attempt_state["table_row_counts"] = table_row_counts
    manifest_name, fields_without_manifest = _publish_folder_run_manifest(
        tables_root,
        field_dirs,
        summary=summary,
        profile_fingerprint=profile_fingerprint,
    )
    _write_measure_run_record(
        record,
        summary=summary,
        profile=profile,
        profile_fingerprint=profile_fingerprint,
        table_row_counts=table_row_counts,
        record_dirs=(tables_root,),
        measurement_run_manifest=manifest_name,
        fields_without_manifest=fields_without_manifest,
    )
    emit(run_message(
        f"measured {len(summary.measured)}, reused {len(summary.reused)}, "
        f"skipped {len(summary.skipped)}, failed {len(summary.failed)}",
        phase="summary",
    ))
    return summary


def measure_batch(
    output_dir: str | Path,
    *,
    profile_path: str | Path,
    progress: Callable[[str], None] | None = None,
    progress_events: ProgressSink | None = None,
    should_cancel: Callable[[], bool] | None = None,
    minimum_nucleus_diameter_um: float | None = None,
    confluence_area: str | None = None,
    excluded_edges: tuple[str, ...] | None = None,
    minimum_cilium_length_um: float | None = None,
    fields: Iterable[tuple[str, str]] | None = None,
    annotator: str | None = None,
    cohort_name: str | None = None,
    tables_dir: str | Path | None = None,
) -> BatchRunSummary:
    """Measure reviewed packages from a two-pass run or an explicit field list. A
    separate tables_dir leaves the source run record intact.

    Reuse matching tables or measure a locked snapshot without writing back
    centerlines. Exclude failed fields, including any whose package digest or
    generation changes before installation or joining. A mid-run stop records the
    error with the tables.
    """

    refuse_writing_into_ciliaml_measurement(output_dir)
    if tables_dir is not None:
        refuse_writing_into_ciliaml_measurement(tables_dir)
    supplied_fields = tuple(fields) if fields is not None else None
    attempt_state: dict[str, object] = {}
    try:
        return _measure_batch_unchecked(
            output_dir,
            profile_path=profile_path,
            progress=progress,
            progress_events=progress_events,
            should_cancel=should_cancel,
            minimum_nucleus_diameter_um=minimum_nucleus_diameter_um,
            confluence_area=confluence_area,
            excluded_edges=excluded_edges,
            minimum_cilium_length_um=minimum_cilium_length_um,
            fields=supplied_fields,
            annotator=annotator,
            cohort_name=cohort_name,
            tables_dir=tables_dir,
            _attempt_state=attempt_state,
        )
    except Exception as error:
        record = attempt_state.get("record")
        summary = attempt_state.get("summary")
        tables_root = attempt_state.get("tables_root")
        if (
            not isinstance(record, dict)
            and supplied_fields is not None
            and supplied_fields
        ):
            try:
                tables_root = (
                    Path(tables_dir) if tables_dir is not None else Path(output_dir)
                )
                tables_root.mkdir(parents=True, exist_ok=True)
                record = _record_for_fields(
                    supplied_fields,
                    annotator=annotator,
                    cohort_name=cohort_name,
                    fields_root=Path(output_dir) / FIELDS_DIRNAME,
                )
                summary = BatchRunSummary(
                    output_dir=Path(output_dir),
                    annotator=str(annotator or ""),
                    cohort_name=str(cohort_name or ""),
                )
            except Exception:
                record = None
                summary = None
        if (
            isinstance(record, dict)
            and isinstance(summary, BatchRunSummary)
            and isinstance(tables_root, Path)
        ):
            fields_in_record = record.get("fields")
            stopped = stop_run(
                summary,
                error,
                participle="measuring",
                planned_count=(
                    len(fields_in_record)
                    if isinstance(fields_in_record, list)
                    else len(summary.outcomes)
                ),
                failure_code=CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE,
                record_dir=tables_root,
            )
            profile = attempt_state.get("profile")
            profile_fingerprint = attempt_state.get("profile_fingerprint")
            row_counts = attempt_state.get("table_row_counts")
            try:
                _write_measure_run_record(
                    record,
                    summary=summary,
                    profile=profile if isinstance(profile, Path) else None,
                    profile_fingerprint=(
                        profile_fingerprint
                        if isinstance(profile_fingerprint, str)
                        else None
                    ),
                    table_row_counts=row_counts if isinstance(row_counts, dict) else {},
                    record_dirs=(tables_root,),
                )
            except OSError as record_error:
                # The record is the write that failed, or it fails for the
                # same cause; the stop is still reported to the caller.
                stopped.record_not_written(record_error)
            raise stopped from error
        raise


__all__ = [
    "FIELD_MEASUREMENT_FAILED",
    "MEASUREMENT_CHANGED_DURING_RUN",
    "collect_folder_notices",
    "confluence_folder_notices",
    "fields_ready_to_measure",
    "fields_require_minimum_nucleus_diameter",
    "measure_batch",
    "measure_field_package",
    "record_field_notices",
    "refuse_a_folder_without_a_prediction_pass",
    "resolve_measurement_profile",
]
