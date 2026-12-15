"""The records of a folder run and the concatenation of its per-field tables.

The run and field records a folder run is summarised in, the per-field
completion check, and the concatenation of per-field tables into folder
tables. The directory layout they are written into is
:mod:`ciliascope.io.folder_run_layout`.

Notes
-----
Each field records its own completion beside its own output, and a later run
reuses that output only when the record was produced under the same settings,
so an interrupted run resumes without discarding finished fields and a field
measured under different settings is never passed off as this run's. The run
record carries what produced every table, so the output can be traced without
the operator remembering what they typed.

The dock's cohort scope reads this module, so it imports no model, planning or
measurement code at run time.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING

from ciliascope.batch.progress import FieldProgress, ProgressSink
from ciliascope.hashing import sha256_of_file
from ciliascope.io.csv_tables import open_csv_table
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.package.source_fingerprints import (
    SourceChangedDuringRead,
    source_fingerprint_for_paths,
)
from ciliascope.io.folder_run_layout import (
    FIELD_NOTICES_NAME,
    FIELD_RECORD_NAME,
    INCOMING_PACKAGE_DIRNAME,
    MEASURE_DIRNAME,
    PACKAGE_DIRNAME,
    RUN_RECORD_NAME,
    SUPERSEDED_PACKAGE_DIRNAME,
    apply_incoming_record,
    field_record_is_edited,
    read_field_record,
    remove_tree,
    seal_incoming_record,
    write_incoming_record,
)
from ciliascope.io.workspace.durable_fs import move_tree_durably
from ciliascope.io.workspace.field_lock import field_dir_lock
from ciliascope.io.yaml_files import read_yaml_mapping_or_none, write_yaml

if TYPE_CHECKING:
    from ciliascope.batch.field_plan import FieldJob, ImageOnAnotherCiliumStain
    from ciliascope.batch.model_pairing import ModelPairing

PER_CILIUM_TABLE = "per_cilium.csv"
PER_NUCLEUS_TABLE = "per_nucleus.csv"
PER_FIELD_TABLE = "per_field_summary.csv"

_CONCATENATED_TABLES = (PER_CILIUM_TABLE, PER_NUCLEUS_TABLE, PER_FIELD_TABLE)

SOURCE_FOLDER_COLUMN = "source_folder"
"""Added to every concatenated row so conditions stay separable.

The per-field CSVs a single field produces know nothing about the
delivery they belong to. Grouping fields by condition is a later
question, and answering it needs the folder each row came from; a
concatenated table without it can only be regrouped by parsing the
sample id, which re-derives what was already known here.
"""


NO_PACKAGE_TO_MEASURE = "no masks to measure"
"""Why a planned field was skipped by a folder measurement: it has no
stored package, so there are no masks to measure. Not a failure. The run
record keeps this sentence as the field's reason and every reader shows it
as written."""


@dataclass(frozen=True)
class FieldOutcome:
    """Field outcome with any counts, timings and measured package digest. Distinguish
    reused results from new measurements and skipped fields from failures.
    """

    sample_id: str
    source_folder: str
    status: str
    cilium_count: int | None = None
    nucleus_count: int | None = None
    inference_seconds: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_detail: str | None = None
    """For a failed field, the class and text of the error behind
    ``error_message``, for whoever looks into the failure; the message is the
    sentence shown to the person."""
    unresolved_parent_count: int | None = None
    """Cilia whose proximity search found no parent; the field's rate waits on review."""
    measured_package_manifest_sha256: str | None = None
    """For a field measured or reused, the SHA-256 of the package manifest the
    tables were made from (:data:`MEASURED_PACKAGE_KEY`); the run record keeps
    it, so whether the folder still holds exactly what a run measured can be
    told from the run alone."""
    signal_markers_measured: tuple[str, ...] | None = None
    """For a field measured or reused, the signal markers it was measured
    for, sorted. A run measures every marker any of its fields carries; a
    field that carries fewer has empty cells for the others (their reason
    ``missing_channel``), and this list, kept in the run record as
    :data:`SIGNAL_MARKERS_MEASURED_KEY`, says which of its cells hold
    measurements."""


@dataclass(frozen=True)
class FolderNotice:
    """One sentence about a folder run, with how many of its fields it applied to.

    A measurement run can return notices the person needs to see, for example
    that linked cilia were left out of percent_ciliated. A folder
    reports each distinct notice once rather than once per field:
    ``field_count`` of the ``field_total`` measured fields carried it. A
    notice about linked cilia states folder-wide counts, summed over every
    joined field.
    """

    text: str
    field_count: int
    field_total: int

    def to_record(self) -> dict[str, object]:
        return {
            "text": self.text,
            "fields": self.field_count,
            "of_fields": self.field_total,
        }


def folder_notices_from_record(record: object) -> tuple[FolderNotice, ...]:
    """The notices a run record carries; empty for a record that names none."""

    entries = record.get("notices") if isinstance(record, dict) else None
    if not isinstance(entries, list):
        return ()
    notices: list[FolderNotice] = []
    for entry in entries:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("text"), str)
            and isinstance(entry.get("fields"), int)
            and isinstance(entry.get("of_fields"), int)
        ):
            notices.append(
                FolderNotice(entry["text"], entry["fields"], entry["of_fields"])
            )
    return tuple(notices)


def read_run_record_notices(run_dir: Path | str) -> tuple[FolderNotice, ...]:
    """The notices recorded beside a folder run's tables."""

    return folder_notices_from_record(
        read_yaml_mapping_or_none(Path(run_dir) / RUN_RECORD_NAME)
    )


def write_field_notices(measure_dir: Path | str, notices: Iterable[str]) -> None:
    """Keep the notices one field's measurement returned beside its tables.

    Written for every measured field, with an empty list when the measurement
    had nothing to say, so the file states what that measurement reported
    and an earlier measurement's notices never outlive its tables.
    """

    directory = Path(measure_dir)
    directory.mkdir(parents=True, exist_ok=True)
    write_yaml(directory / FIELD_NOTICES_NAME, {"notices": list(notices)})


def read_field_notices(measure_dir: Path | str) -> tuple[str, ...]:
    """The notices kept beside one field's tables; empty when none were kept."""

    record = read_yaml_mapping_or_none(Path(measure_dir) / FIELD_NOTICES_NAME)
    entries = record.get("notices") if record is not None else None
    if not isinstance(entries, list):
        return ()
    return tuple(entry for entry in entries if isinstance(entry, str))


@dataclass
class BatchRunSummary:
    """Run-level summary serialized to batch_run.yaml, collecting per-field outcomes,
    excluded fields, notices, provenance, and stop state.

    pairing is None on measure-only passes (which read producing models from the
    prediction record), and profile_path and profile_fingerprint remain None until
    measurement runs.
    """

    output_dir: Path
    annotator: str
    cohort_name: str = ""
    pairing: ModelPairing | None = None
    profile_path: Path | None = None
    profile_fingerprint: str | None = None
    outcomes: list[FieldOutcome] = dataclass_field(default_factory=list)
    skipped_files: list[str] = dataclass_field(default_factory=list)
    incomplete_fields: list[str] = dataclass_field(default_factory=list)
    # Fields left out because a channel file cannot be opened as an image.
    unreadable_fields: list[str] = dataclass_field(default_factory=list)
    uncalibrated_fields: list[str] = dataclass_field(default_factory=list)
    calibration_conflict_fields: list[str] = dataclass_field(default_factory=list)
    notices: list[FolderNotice] = dataclass_field(default_factory=list)
    # Fields whose package a person edited by hand and whose measurement,
    # taken from that edited package, is among this run's tables. An edited
    # field whose measurement failed is not listed: its package is kept, but
    # the tables hold no row of it, and its entry under ``fields`` says why.
    edited_fields: list[str] = dataclass_field(default_factory=list)
    cancelled: bool = False
    # Why the run stopped part way, as one plain sentence; ``None`` when it
    # did not stop. The exception's own class and text, for the log and the
    # record only, are in ``run_error_detail``.
    run_error: str | None = None
    run_error_detail: str | None = None

    @property
    def measured(self) -> list[FieldOutcome]:
        return [o for o in self.outcomes if o.status == "measured"]

    @property
    def predicted(self) -> list[FieldOutcome]:
        return [o for o in self.outcomes if o.status == "predicted"]

    @property
    def reused(self) -> list[FieldOutcome]:
        return [o for o in self.outcomes if o.status == "reused"]

    @property
    def skipped(self) -> list[FieldOutcome]:
        return [o for o in self.outcomes if o.status == "skipped"]

    @property
    def failed(self) -> list[FieldOutcome]:
        return [o for o in self.outcomes if o.status == "failed"]

    @property
    def terminal_status(self) -> str:
        """A run error takes precedence over cancellation. Otherwise an uncancelled run
        fails with no completed fields and is partial if any field failed or was
        excluded. Reused fields count as completed.
        """

        if self.run_error is not None:
            return "failed"
        if self.cancelled:
            return "cancelled"
        completed = len(self.measured) + len(self.predicted) + len(self.reused)
        if (
            completed > 0
            and len(self.outcomes) == completed
            and not self.incomplete_fields
            and not self.unreadable_fields
            and not self.uncalibrated_fields
            and not self.calibration_conflict_fields
        ):
            return "complete"
        if completed > 0:
            return "partial"
        return "failed"


def _source_read_refusal(sample_id: str, error: OSError | ValueError) -> CiliaScopeError:
    """The per-field refusal for a source image that could not be read.

    A cloud-synced image can time out on download or keep moving; that is one
    field's failure, recorded so the next run tries it again, not the run's.
    """

    return CiliaScopeError(
        code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
        message=(
            f"the source images of {sample_id} could not be read; "
            "running the folder again tries this image again"
        ),
        context={"sample_id": sample_id, "detail": f"{type(error).__name__}: {error}"},
    )


def field_source_fingerprint(
    sample_id: str,
    source_paths: Mapping[str, str | Path],
    *,
    fov_identity: str | None = None,
) -> str:
    """``source_fingerprint_for_paths`` with its read failures refused per field."""

    try:
        return source_fingerprint_for_paths(source_paths, fov_identity=fov_identity)
    except (OSError, SourceChangedDuringRead) as error:
        raise _source_read_refusal(sample_id, error) from error


def _field_input_settings(job: FieldJob, *, hash_sources: bool = True) -> dict[str, object]:
    """Build the input-channel inventory (nucleus, cilium, flat ``signal_channels``, and
    file-order ``channels``) for reuse comparison, optionally adding
    ``source_files_fingerprint`` when ``hash_sources`` is true. Including every
    channel's stain forces re-prediction when any channel's stain changes.
    ``OSError`` resolving or hashing sources raises a per-field refusal via
    :func:`_source_read_refusal`.
    """

    def plane_value(source) -> str:
        return "" if source.plane_index is None else str(int(source.plane_index))

    try:
        physical_paths = sorted(
            {channel.source.path.resolve(strict=True) for channel in job.image_channels},
            key=lambda path: str(path).casefold(),
        )
    except OSError as error:
        raise _source_read_refusal(job.sample_id, error) from error
    source_files_fingerprint = field_source_fingerprint(
        job.sample_id,
        {f"source_{index}": path for index, path in enumerate(physical_paths)},
    ) if hash_sources else None
    # One string, so the settings dict stays flat and comparable by equality:
    # "marker=path@plane;marker=path@plane", empty when there is no signal.
    signal_channels = ";".join(
        f"{marker_id}={source.path}@{plane_value(source)}"
        for marker_id, source in job.signal_image_sources
    )

    return {
        "nucleus_image": str(job.nucleus_image_source.path),
        "nucleus_image_plane": plane_value(job.nucleus_image_source),
        "nucleus_marker_id": job.nucleus_marker_id,
        "cilium_image": str(job.cilium_image_source.path),
        "cilium_image_plane": plane_value(job.cilium_image_source),
        "cilium_marker_id": job.cilium_marker_id,
        "signal_channels": signal_channels,
        "channels": [
            _settings_channel(channel.marker_id, str(channel.source.path), channel.source.plane_index)
            for channel in job.image_channels
        ],
        **({"source_files_fingerprint": source_files_fingerprint} if hash_sources else {}),
    }


def _settings_channel(marker_id: str | None, image: str, plane: int | None) -> dict[str, object]:
    """One channel as the prediction settings name it: its stain (``None`` for none), file and plane."""

    return {
        "marker_id": marker_id,
        "image": image,
        "plane": None if plane is None else int(plane),
    }


def field_record_stains(job: FieldJob) -> dict[str, object]:
    """Serialize a job's per-channel stain provenance (``nucleus_marker_id_source``,
    ``marker_id_source`` for cilia, and ``signal_channels`` with per-plane sources,
    omitted when no signal planes exist).
    """

    stains: dict[str, object] = {
        "nucleus_marker_id": job.nucleus_marker_id,
        "nucleus_marker_id_source": job.nucleus_marker_id_source,
        "cilium_marker_id": job.cilium_marker_id,
        "marker_id_source": job.cilium_marker_id_source,
    }
    if job.signal_image_sources:
        stains["signal_channels"] = [
            {
                "marker_id": marker_id,
                "marker_id_source": marker_id_source,
                "image": str(source.path),
                **({"plane": int(source.plane_index)} if source.plane_index is not None else {}),
            }
            for (marker_id, source), marker_id_source in zip(
                job.signal_image_sources, job.signal_marker_id_sources, strict=True
            )
        ]
    return stains


def channel_planes_of_record(
    record: Mapping[str, object] | None, channel_count: int
) -> tuple[tuple[str, int | None], ...] | None:
    """Return ``(image_path, plane_or_None)`` per channel from
    ``record["predict_settings"]["channels"]`` when it is valid and has length
    ``channel_count``, else ``None``.
    """

    settings = None if record is None else record.get("predict_settings")
    if not isinstance(settings, Mapping):
        return None
    entry = settings.get("channels")
    if not isinstance(entry, list) or len(entry) != channel_count:
        return None
    planes: list[tuple[str, int | None]] = []
    for item in entry:
        if not isinstance(item, Mapping) or not isinstance(item.get("image"), str):
            return None
        plane = item.get("plane")
        if plane is not None and (isinstance(plane, bool) or not isinstance(plane, int)):
            return None
        planes.append((item["image"], plane))
    return tuple(planes)


_MARKER_ID = r"[a-z0-9]+(?:-[a-z0-9]+)*"
# One "marker=path@plane" entry of the flat signal_channels setting; the
# path is everything between the first "=" and the last "@".
_SIGNAL_SETTING = re.compile(rf"({_MARKER_ID})=(.+)@(\d*)")
# The entries are joined by ";", which a path may hold as well; an entry
# starts only where a marker id and "=" follow.
_SIGNAL_SETTING_SEPARATOR = re.compile(rf";(?={_MARKER_ID}=)")


def _settings_plane(
    settings: Mapping[str, object], image_key: str, plane_key: str
) -> tuple[str, int | None] | None:
    """The file and plane a flat prediction setting names; ``None`` when it names none."""

    image = settings.get(image_key)
    plane = settings.get(plane_key)
    if not isinstance(image, str) or not image:
        return None
    if plane in ("", None):
        return image, None
    if isinstance(plane, str) and plane.isdigit():
        return image, int(plane)
    return None


def _signal_planes_of_settings(text: object) -> tuple[tuple[str, int | None], ...] | None:
    """The file and plane of each signal the flat ``signal_channels`` setting names, in order."""

    if not isinstance(text, str):
        return None
    if not text:
        return ()
    planes: list[tuple[str, int | None]] = []
    for entry in _SIGNAL_SETTING_SEPARATOR.split(text):
        match = _SIGNAL_SETTING.fullmatch(entry)
        if match is None:
            return None
        _marker_id, image, plane = match.groups()
        planes.append((image, int(plane) if plane else None))
    return tuple(planes)


def package_channel_planes_of_record(
    record: Mapping[str, object] | None, package_channel_count: int
) -> tuple[tuple[str, int | None], ...] | None:
    """Map package channels to source files and planes. Prefer explicit positions, then
    file order, then legacy nucleus, cilium and signal order. Return None for
    unreadable or inconsistent counts.
    """

    from ciliascope.io.folder_run_layout import (
        PACKAGE_CHANNEL_FILE_POSITIONS_KEY, package_channel_file_positions_of_record,
    )

    if record and PACKAGE_CHANNEL_FILE_POSITIONS_KEY in record:
        positions = package_channel_file_positions_of_record(record, package_channel_count)
        settings = record.get('predict_settings')
        channels = settings.get('channels') if isinstance(settings, Mapping) else None
        if positions is None or not isinstance(channels, list):
            return None
        sources = channel_planes_of_record(record, len(channels))
        if sources is None or any(position >= len(sources) for position in positions):
            return None
        return tuple(sources[position] for position in positions)
    planes = channel_planes_of_record(record, package_channel_count)
    if planes is not None:
        return planes
    settings = None if record is None else record.get("predict_settings")
    if not isinstance(settings, Mapping) or "channels" in settings:
        return None
    nucleus = _settings_plane(settings, "nucleus_image", "nucleus_image_plane")
    cilium = _settings_plane(settings, "cilium_image", "cilium_image_plane")
    signals = _signal_planes_of_settings(settings.get("signal_channels"))
    if nucleus is None or cilium is None or signals is None:
        return None
    held = (nucleus, cilium, *signals)
    return held if len(held) == package_channel_count else None


CILIUM_CHANNEL_MOVED_SINCE_FOUND = (
    "Another channel was named as the one the cilium model reads after its "
    "masks were found, so they were not measured; find objects again first."
)
"""Why a folder measurement refuses an image: its masks were found on one
channel and its package now names another as the cilium channel."""


FOLDER_STAINS_NOT_IN_PACKAGE = (
    "The folder's channel stains were given after its masks were found and its "
    "saved masks could not take them, so they were not measured; find objects again first."
)
"""Why a folder measurement refuses an image: its package still declares the
stains it held before the folder's were given."""


def cilium_channel_found_on(
    record: Mapping[str, object] | None,
    channel_stains: Sequence[str | None],
) -> int | None:
    """Return the package channel index the cilium model ran on if that channel still
    carries ``predict_settings["cilium_marker_id"]``, or ``None`` if unknown,
    changed, or protected by hand edits.
    """

    from ciliascope.batch.object_scope import record_protects_type
    if record is None or record_protects_type(record, 'cilium'):
        return None
    planes = package_channel_planes_of_record(record, len(channel_stains))
    settings = record.get("predict_settings")
    if planes is None or not isinstance(settings, Mapping):
        return None
    cilium_plane = _settings_plane(settings, "cilium_image", "cilium_image_plane")
    if cilium_plane not in planes:
        return None
    position = planes.index(cilium_plane)
    if channel_stains[position] != settings.get("cilium_marker_id"):
        return None
    return position


def cilium_channel_moved_since_found(
    record: Mapping[str, object] | None,
    channel_stains: Sequence[str | None],
    named_cilium_channel_index: int | None,
    read_position: int | None,
) -> bool:
    """Detect a change of segmentation plane after relabelling. Prefer the read
    position, then the named index, then a stain comparison. Ignore hand-protected
    masks or unknown original planes.
    """

    from ciliascope.batch.object_scope import record_protects_type
    if record is None or record_protects_type(record, 'cilium'):
        return False
    planes = package_channel_planes_of_record(record, len(channel_stains))
    settings = record.get("predict_settings")
    if planes is None or not isinstance(settings, Mapping):
        return False
    cilium_plane = _settings_plane(settings, "cilium_image", "cilium_image_plane")
    if cilium_plane not in planes:
        return False
    position = planes.index(cilium_plane)
    if read_position is not None:
        return read_position != position
    if named_cilium_channel_index is not None:
        return named_cilium_channel_index != position
    return channel_stains[position] != settings.get("cilium_marker_id")


def relabelled_field_record(
    record: Mapping[str, object],
    channel_stains: Sequence[str | None],
    signal_positions: Sequence[int] | None,
    *,
    stain_source: str,
) -> dict[str, object]:
    """Relabel channels while preserving masks and original model inputs. Invalidate
    measurements. Retain signal provenance for unchanged marker, file and plane
    combinations.
    """

    relabelled = dict(record)
    planes = package_channel_planes_of_record(record, len(channel_stains))
    every_channel = channel_planes_of_record(record, len(channel_stains)) is not None
    if planes is not None:
        settings = dict(record["predict_settings"])  # type: ignore[arg-type]
        if every_channel:
            settings["channels"] = [
                _settings_channel(stain, image, plane)
                for stain, (image, plane) in zip(channel_stains, planes, strict=True)
            ]
        if signal_positions is not None:
            if every_channel:
                # As _field_input_settings writes it: "marker=path@plane;...".
                settings["signal_channels"] = ";".join(
                    f"{channel_stains[index]}={planes[index][0]}@"
                    f"{'' if planes[index][1] is None else planes[index][1]}"
                    for index in signal_positions
                )
            earlier = {
                (entry.get("marker_id"), entry.get("image"), entry.get("plane")): entry.get(
                    "marker_id_source"
                )
                for entry in record.get("signal_channels") or ()  # type: ignore[union-attr]
                if isinstance(entry, Mapping)
            }
            signals = []
            for index in signal_positions:
                image, plane_index = planes[index]
                marker_id = channel_stains[index]
                signals.append(
                    {
                        "marker_id": marker_id,
                        "marker_id_source": earlier.get((marker_id, image, plane_index))
                        or stain_source,
                        "image": image,
                        **({"plane": plane_index} if plane_index is not None else {}),
                    }
                )
            if signals:
                relabelled["signal_channels"] = signals
            else:
                relabelled.pop("signal_channels", None)
        relabelled["predict_settings"] = settings
    if relabelled.get("status") == "measured":
        relabelled["status"] = "predicted"
    relabelled.pop("settings", None)
    return relabelled


def field_record_at_pixel_size(
    record: Mapping[str, object], pixel_size_um: float, pixel_size_um_source: str
) -> dict[str, object]:
    """Return an updated field record with the new ``pixel_size_um`` (µm/px) and
    ``pixel_size_um_source`` (dropping ``pixel_size_source``), leaving
    ``predict_settings`` intact.

    Resets ``status: "measured"`` to ``"predicted"`` and drops measurement
    ``settings`` because stored micrometre tables are stale
    (:func:`relabelled_field_record`).
    """

    updated = dict(record)
    updated["pixel_size_um"] = float(pixel_size_um)
    updated["pixel_size_um_source"] = str(pixel_size_um_source)
    # A record may also name the source under ``pixel_size_source``, which
    # readers accept as a fallback; only ``pixel_size_um_source`` is kept,
    # so the record names one source.
    updated.pop("pixel_size_source", None)
    if updated.get("status") == "measured":
        updated["status"] = "predicted"
    updated.pop("settings", None)
    return updated


MEASURED_PACKAGE_KEY = "measured_package_manifest_sha256"
"""The field-record key naming the package a field's tables were measured from.

Its value is the SHA-256 of that package's ``sample.yaml`` as it was when it
was measured. The manifest records the digest of every array the package
holds as well as its parent links and basal bodies, so a
change to any of them, by the plugin, by ``ciliascope link`` or by hand,
gives another manifest and another digest."""

SIGNAL_MARKERS_MEASURED_KEY = "signal_markers_measured"
"""The run-record key listing, for one measured field, the signal markers it was measured for.

A folder's tables carry columns for every signal marker any of its fields
carries, so a field declared without one of them (a channel a person chose
not to measure on that image) has empty cells there; this list tells such
a cell from a measurement that failed.
"""


def package_manifest_sha256(field_dir: Path) -> str | None:
    """The SHA-256 of the field's ``package/sample.yaml``; ``None`` when it cannot be read."""

    try:
        return sha256_of_file(field_dir / PACKAGE_DIRNAME / "sample.yaml")
    except OSError:
        return None


def record_planned_stain_sources(field_dir: Path, job: FieldJob) -> None:
    """Update stain-provenance fields (:func:`field_record_stains`) and bump
    ``generation`` in a reused, unedited field's record under ``field_dir_lock`` when
    the planned sources differ from those recorded.
    """

    with field_dir_lock(field_dir):
        record = read_field_record(field_dir)
        if record is None or field_record_is_edited(record):
            return
        planned = field_record_stains(job)
        if all(record.get(key) == value for key, value in planned.items()):
            return
        record.update(planned)
        _bump_field_generation(record)
        write_yaml(field_dir / FIELD_RECORD_NAME, record)


def _completed_field_record(
    field_dir: Path,
    *,
    settings: dict[str, str],
) -> dict[str, object] | None:
    """Return the field record if it is reusable, else ``None``.

    Requires ``status == "measured"``, exact ``settings`` match,
    ``measure/per_field_summary.csv`` on disk, and :data:`MEASURED_PACKAGE_KEY` equal
    to :func:`package_manifest_sha256` (so a missing key reuses only when no readable
    package exists).
    """

    record = read_field_record(field_dir)
    if record is None or record.get("status") != "measured":
        return None
    if record.get("settings") != settings:
        return None
    if record.get(MEASURED_PACKAGE_KEY) != package_manifest_sha256(field_dir):
        return None
    measure_dir = field_dir / MEASURE_DIRNAME
    if not (measure_dir / PER_FIELD_TABLE).is_file():
        # The record claims completion but its output is gone. Trust the
        # files over the claim: a record is a note about what happened,
        # and the tables are what the run is for.
        return None
    return record


def _read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        return [], []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def concatenate_tables(
    output_dir: Path,
    field_dirs: list[tuple[str, Path]],
) -> dict[str, int]:
    """Concatenate each field's ``per_cilium.csv``, ``per_nucleus.csv``, and
    ``per_field_summary.csv`` into ``output_dir`` in ``field_dirs`` order and return
    row counts by filename.

    Prepends :data:`SOURCE_FOLDER_COLUMN`, unions columns in first-seen order
    (writing empty cells for absent columns rather than zeros), and omits writing any
    table with zero rows.
    """

    written: dict[str, int] = {}
    for table_name in _CONCATENATED_TABLES:
        columns: list[str] = [SOURCE_FOLDER_COLUMN]
        collected: list[dict[str, str]] = []
        for source_folder, field_dir in field_dirs:
            names, rows = _read_table(field_dir / MEASURE_DIRNAME / table_name)
            for name in names:
                if name not in columns:
                    columns.append(name)
            for row in rows:
                collected.append({SOURCE_FOLDER_COLUMN: source_folder, **row})
        if not collected:
            written[table_name] = 0
            continue
        destination = output_dir / table_name
        with open_csv_table(destination, columns) as writer:
            writer.writerows(collected)
        written[table_name] = len(collected)
    return written


PREDICT_REVIEW_STATUS = (
    "Every mask and every parent assignment was produced by a model. "
    "The packages are open for editing before any measurement runs; "
    "measure the run to produce its tables."
)
"""What the record says between the two passes: a review is still due."""

MIXED_REVIEW_STATUS = (
    "The fields recorded as predicted had their masks and parent assignments "
    "produced by a model in this pass; the fields recorded as reused kept the "
    "package already there, drawn by hand or found earlier, and each such "
    "package's own manifest names its producer. The packages are open for "
    "editing before any measurement runs."
)
"""What the record says when a pass kept fields it did not predict."""

FIELD_BY_FIELD_REVIEW_STATUS = (
    "masks were produced field by field from the image surface, by a model "
    "or by hand; each package's own manifest names its producer"
)

STRAIGHT_THROUGH_REVIEW_STATUS = (
    "Every mask and every parent assignment in this run was "
    "produced by a model and reviewed by nobody. Each row's "
    "parent_assignment_source names the model or rule that assigned its "
    "parent, so this is legible per row as well as here."
)
"""What a one-pass run record says when a model produced every field."""

_WHAT_IS_RECORDED_OF_EDITS = (
    "Each package's annotator names the person who last wrote its masks, and "
    "each row's parent_assignment_source says whether a rule, a model or a "
    "person assigned its parent. Which masks a person reshaped is not "
    "recorded per object."
)
"""How far the tables and packages say who made what, as a measured record
states it. The mask-producing-model columns name the model a package's masks
started from, on the rows of a reshaped object as on any other, so the
statement claims no per-object account of mask edits. The annotator is
whoever last wrote the masks (a plugin save, or the folder run that
predicted them); ``ciliascope link`` rewrites parent links alone and leaves
it as it was, which is why the sentence names the masks rather than the
last save."""

EDITED_FIELDS_REVIEW_STATUS = (
    "The masks and parent assignments were produced by a model, except in "
    "the fields listed under edited_fields: a person edited those packages "
    "by hand, and this run kept them and measured them as edited. "
    + _WHAT_IS_RECORDED_OF_EDITS
)
"""What a measured run record says when its tables hold fields a person had
edited. A one-pass run and the measure pass of a two-pass run say it in the
same words, because the reader of the tables is told the same thing."""

TWO_PHASE_REVIEW_STATUS = (
    "The masks and parent links were produced by a model, and every "
    "package was open for editing before it was measured. "
    + _WHAT_IS_RECORDED_OF_EDITS
)
"""What the record says after a two-pass run in which no field was edited."""

MIXED_MEASURED_REVIEW_STATUS = (
    "A model produced the masks and parent assignments of some fields in "
    "the prediction pass; the other fields kept a package that was already "
    "there, drawn by hand or found earlier, and each package's own manifest "
    "names its producer. Every package was open for editing before it was "
    "measured, and edited_fields lists the fields a person edited by hand."
)
"""What the record says after measuring a folder whose prediction pass kept
fields it did not predict."""


def measured_review_status(predicted: object, *, edited: bool) -> object:
    """Translate a prediction-pass ``review_status`` into its post-measurement
    equivalent given ``edited``. Leaves other statements (such as
    ``FIELD_BY_FIELD_REVIEW_STATUS``) unchanged.
    """

    if predicted in (
        PREDICT_REVIEW_STATUS,
        TWO_PHASE_REVIEW_STATUS,
        EDITED_FIELDS_REVIEW_STATUS,
    ):
        return EDITED_FIELDS_REVIEW_STATUS if edited else TWO_PHASE_REVIEW_STATUS
    if predicted == MIXED_REVIEW_STATUS:
        return MIXED_MEASURED_REVIEW_STATUS
    return predicted


def install_package_with_record(
    field_dir: Path, package: Path, record: dict[str, object]
) -> None:
    """Install a package and its replacement record under the caller’s field lock. Seal
    the incoming record before the swap so recovery can restore a consistent pair.
    """

    current = read_field_record(field_dir) or {}
    write_incoming_record(
        field_dir,
        set_keys=dict(record),
        unset_keys=tuple(key for key in current if key not in record),
    )
    incoming = field_dir / INCOMING_PACKAGE_DIRNAME
    remove_tree(incoming)
    move_tree_durably(Path(package), incoming)
    seal_incoming_record(field_dir)
    package_dir = field_dir / PACKAGE_DIRNAME
    superseded = field_dir / SUPERSEDED_PACKAGE_DIRNAME
    if package_dir.exists():
        remove_tree(superseded)
        move_tree_durably(package_dir, superseded)
    move_tree_durably(incoming, package_dir)
    apply_incoming_record(field_dir)
    remove_tree(superseded)


def field_failure_detail(err: BaseException) -> str | None:
    """The error behind a field's failure sentence, when the failure carries one.

    A refusal whose message stands for an error the person is not shown
    (a damaged package, a measurement that failed part way, a model result
    that cannot be used) keeps that error's class and text in its
    ``context["detail"]``; the run record keeps it as the field's
    ``error_detail``.
    """

    context = getattr(err, "context", None)
    detail = context.get("detail") if isinstance(context, dict) else None
    return detail if isinstance(detail, str) else None


def record_image_on_another_cilium_stain(
    image: ImageOnAnotherCiliumStain,
    *,
    source_folder: str,
    index: int,
    total: int,
    summary: BatchRunSummary,
    emit: ProgressSink,
) -> None:
    """Report an image whose cilia are found on another stain than the others' as failed.

    The image is neither found nor measured, and nothing of it is written:
    its package and record stay as they were. The failure is reported as
    any one image's failure of a folder run is, with the sentence naming
    both stains, so the rest of the run goes on and the image is named
    where it is listed.
    """

    emit(
        FieldProgress(
            sample_id=image.name,
            index=index,
            total=total,
            phase="failed",
            outcome="failed",
            detail=image.code.value,
            message=image.reason,
        )
    )
    summary.outcomes.append(
        FieldOutcome(
            sample_id=image.name,
            source_folder=source_folder,
            status="failed",
            error_code=image.code.value,
            error_message=image.reason,
        )
    )


def _field_record_entry(outcome: FieldOutcome) -> dict[str, object]:
    return {
        "sample_id": outcome.sample_id,
        "source_folder": outcome.source_folder,
        "status": outcome.status,
        "cilium_count": outcome.cilium_count,
        "nucleus_count": outcome.nucleus_count,
        "inference_seconds": outcome.inference_seconds,
        "error_code": outcome.error_code,
        "error_message": outcome.error_message,
        **(
            {"error_detail": outcome.error_detail}
            if outcome.error_detail is not None
            else {}
        ),
        **(
            {MEASURED_PACKAGE_KEY: outcome.measured_package_manifest_sha256}
            if outcome.measured_package_manifest_sha256 is not None
            else {}
        ),
        **(
            {SIGNAL_MARKERS_MEASURED_KEY: list(outcome.signal_markers_measured)}
            if outcome.signal_markers_measured is not None
            else {}
        ),
    }


def _field_generation(record: dict | None) -> int:
    """The monotonic mutation generation carried by one field record."""

    if not isinstance(record, dict):
        return 0
    value = record.get("generation")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _bump_field_generation(record: dict) -> None:
    record["generation"] = _field_generation(record) + 1


def prediction_run_phase(output_dir: str | Path) -> str | None:
    """Return ``"predicted"`` or ``"measured"`` for a two-pass run record in
    ``output_dir``, or ``None`` when absent or straight-through (which carries no
    ``phase``).
    """

    record = read_yaml_mapping_or_none(Path(output_dir) / RUN_RECORD_NAME)
    if record is None:
        return None
    phase = record.get("phase")
    return phase if phase in {"predicted", "measured"} else None


def run_record_is_straight_through(output_dir: str | Path) -> bool:
    """Whether ``output_dir`` holds a one-pass run record.

    :func:`ciliascope.batch.measure.measure_batch` refuses such a folder,
    because its fields were never a prediction pass that a measure pass
    could complete.
    """

    record = read_yaml_mapping_or_none(Path(output_dir) / RUN_RECORD_NAME)
    return record is not None and record.get("phase") not in {"predicted", "measured"}


__all__ = [
    "EDITED_FIELDS_REVIEW_STATUS",
    "FIELD_BY_FIELD_REVIEW_STATUS",
    "MIXED_MEASURED_REVIEW_STATUS",
    "MIXED_REVIEW_STATUS",
    "PER_CILIUM_TABLE",
    "PER_FIELD_TABLE",
    "PER_NUCLEUS_TABLE",
    "PREDICT_REVIEW_STATUS",
    "SOURCE_FOLDER_COLUMN",
    "STRAIGHT_THROUGH_REVIEW_STATUS",
    "TWO_PHASE_REVIEW_STATUS",
    "BatchRunSummary",
    "channel_planes_of_record",
    "package_channel_planes_of_record",
    "CILIUM_CHANNEL_MOVED_SINCE_FOUND",
    "FOLDER_STAINS_NOT_IN_PACKAGE",
    "cilium_channel_found_on",
    "cilium_channel_moved_since_found",
    "FieldOutcome",
    "FolderNotice",
    "concatenate_tables",
    "field_failure_detail",
    "field_record_stains",
    "folder_notices_from_record",
    "measured_review_status",
    "prediction_run_phase",
    "read_field_notices",
    "record_planned_stain_sources",
    "field_record_at_pixel_size",
    "relabelled_field_record",
    "read_run_record_notices",
    "run_record_is_straight_through",
    "write_field_notices",
]
