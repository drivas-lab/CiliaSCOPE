"""Read a settled measurement run folder into typed comparison input.

A run whose record says complete or partial reads; any other terminal
status (failed, cancelled) is refused, as is a folder that holds only a
prediction. The images come from the run manifest, which names only what
was measured; the planned count and the images left out come from the run
record, so a partial run says what it covers.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

import yaml

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.errors import InputRefusal, os_error_in_words
from ciliascope.io.folder_run_layout import RUN_RECORD_NAME
from ciliascope.io.yaml_files import read_yaml
from ciliascope.contracts.validators import require_mapping, require_text
from ciliascope.contracts.experiment_metadata import ExperimentMetadata
from ciliascope.contracts.measurement_run import (
    MeasurementRunManifest,
    RunRecordVersionNotRead,
    TableVersionNotRead,
)
from ciliascope.measurement.results_view import (
    UnmeasuredField,
    load_run_record_coverage,
    record_is_a_prediction_pass,
    unmeasured_images_text,
)

from .profile_reduction import PROFILE_TABLE_ROLE, read_profile_table_markers

_COMPARABLE_TERMINAL_STATUSES = frozenset({"complete", "partial"})
# How a run record's terminal status reads in a sentence about the run.
_UNFINISHED_IN_WORDS = {"failed": "failed", "cancelled": "was cancelled"}


_PER_FIELD_TABLE_ROLE = "per_field_summary"


def _read_field_counts(path: Path) -> FieldCounts | None:
    """The counts in a one-row per-field summary, or ``None`` if it cannot be read."""

    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    if len(rows) != 1:
        return None
    row = rows[0]
    return FieldCounts(
        nuclei=_count(row.get("total_nuclei")),
        # The cilia the statistics count, as total_nuclei counts nuclei.
        cilia=_count(row.get("cilia_included")),
        # The unresolved fraction is over every cilium the field counts, the
        # edge-cut and outlier-flagged ones included, so it is recovered as a
        # count against that denominator rather than against cilia_included.
        parentage_cilia=_count(row.get("cilia_counted_for_parentage")),
        unresolved_parent_fraction=_fraction(row.get("unresolved_parent_cilium_fraction")),
    )


def _count(value: object) -> int | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return int(number) if number == int(number) else None


def _fraction(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if 0.0 <= number <= 1.0 else None


class RunFolderError(InputRefusal):
    """The folder is not a readable, settled measurement run.

    Its message is one or more whole sentences, each capitalised and ending
    in a full stop, and names the folder by its name (never its full path),
    so a caller shows it as it is rather than putting the name before it.
    """


def _why_unreadable(err: BaseException) -> str:
    """Why a record of the run could not be read, as a clause for the person.

    The line and column the YAML parser stopped at, which is where to look
    in the file; the file system's refusal in plain words; or the record's
    own complaint about a value it holds.
    """

    if isinstance(err, yaml.MarkedYAMLError) and err.problem_mark is not None:
        mark = err.problem_mark
        return f"it is not valid YAML at line {mark.line + 1}, column {mark.column + 1}"
    if isinstance(err, yaml.YAMLError):
        return "it is not valid YAML"
    if isinstance(err, UnicodeDecodeError):
        return "it is not UTF-8 text"
    if isinstance(err, OSError):
        return os_error_in_words(err)
    return str(err).strip().rstrip(".") or "it holds a value that is not valid"


def _as_sentence(text: str) -> str:
    text = text.strip().rstrip(".")
    return f"{text[:1].upper()}{text[1:]}."


@dataclass(frozen=True)
class FieldCounts:
    """The per-image counts a scientist scans before trusting a comparison.

    Read once, when the run folder is read, from the image's one-row
    per-field summary table, so that code showing them repeatedly never goes
    back to disk. Each count is ``None`` when its column is missing or not a
    whole number.

    Attributes
    ----------
    nuclei : int or None
        ``total_nuclei``.
    cilia : int or None
        ``cilia_included``: the cilia the statistics count.
    parentage_cilia : int or None
        ``cilia_counted_for_parentage``: every cilium the field counts,
        edge-cut and outlier-flagged ones included; the denominator of
        ``unresolved_parent_fraction``.
    unresolved_parent_fraction : float or None
        ``unresolved_parent_cilium_fraction``; ``None`` when missing or
        outside [0, 1].
    """

    nuclei: int | None
    cilia: int | None
    parentage_cilia: int | None
    unresolved_parent_fraction: float | None


@dataclass(frozen=True)
class RunFolderImage:
    """One measured image of a run folder, as its run manifest records it.

    Attributes
    ----------
    sample_id : str
        The image's sample identifier within the run.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    pixel_size_um_source : str
        Where the pixel size came from, as the manifest records it.
    annotator : str or None
        The annotator the manifest records; ``None`` when it records none.
    cilium_mask_model_id : str or None
        Profile id of the model that predicted the cilium mask; ``None`` when
        no model is recorded.
    table_roles : frozenset of str
        Roles of every table the manifest lists for the image.
    property_ids : frozenset of str
        Properties the image was measured for (requested summaries only).

    The fields from ``image_sha256`` on are described where they are declared.
    """

    sample_id: str
    pixel_size_um: float
    pixel_size_um_source: str
    annotator: str | None
    cilium_mask_model_id: str | None
    table_roles: frozenset[str]
    property_ids: frozenset[str]
    image_sha256: str
    """The digest of the image's pixel array, which every run manifest records.

    Two images with the same digest hold the same pixel data, whatever they
    are called.
    """
    artifact_paths: Mapping[str, Path] = MappingProxyType({})
    """Absolute path of each table the image wrote, by table role."""
    profile_marker_ids: frozenset[str] = frozenset()
    """Markers with intensity samples in the image's profile table, if it wrote one."""
    binned_marker_ids: frozenset[str] = frozenset()
    """Markers with base-to-tip bins in the image's profile table, if it wrote one."""
    field_counts: FieldCounts | None = None
    """Nucleus and cilium counts from the image's per-field summary, if readable."""
    cilium_length_bounds: CiliumLengthBounds | None = None
    """The cilium length span the image's package was found under, as the run
    recorded it; ``None`` when the package records none."""
    cilium_length_bounds_objects_edited_by_hand: bool | None = None
    """Whether the image's cilia were edited by hand after that span's
    prediction; ``None`` when the package records no span."""


@dataclass(frozen=True)
class RunFolder:
    """Resolved measurement folder with images in manifest order. A missing run record
    leaves terminal status unknown.
    """

    path: Path
    run_id: str
    timestamp_utc: str
    tool_version: str | None
    provenance_tier: str
    profile_fingerprint: str | None
    profile_path: Path | None
    run_manifest_path: Path
    terminal_status: str | None
    experiment: ExperimentMetadata | None
    images: tuple[RunFolderImage, ...]
    planned_image_count: int | None = None
    """Images the folder run set out to measure, from its run record."""
    unmeasured: tuple[UnmeasuredField, ...] = ()
    """The planned images the run did not measure, with the recorded reason."""

    @property
    def table_roles(self) -> frozenset[str]:
        """Table roles every image in the run wrote."""
        if not self.images:
            return frozenset()
        return frozenset.intersection(*(image.table_roles for image in self.images))

    @property
    def property_ids(self) -> frozenset[str]:
        """Properties every image in the run was measured for."""

        if not self.images:
            return frozenset()
        return frozenset.intersection(*(image.property_ids for image in self.images))

    @property
    def display_name(self) -> str:
        """What the scientist called the folder they measured, else the folder name."""

        if self.experiment is not None and self.experiment.label.strip():
            return self.experiment.label.strip()
        return self.path.name

    @property
    def measured_on(self) -> str:
        """The measurement date as a person writes it, from the run's timestamp."""

        try:
            when = datetime.fromisoformat(self.timestamp_utc.replace("Z", "+00:00"))
        except ValueError:
            return self.timestamp_utc
        return f"{when.day} {when.strftime('%b %Y')}"

    @property
    def display_label(self) -> str:
        """:meth:`label_named` applied to :attr:`display_name`."""
        return self.label_named(self.display_name)

    def label_named(self, name: str) -> str:
        """Describe a run by name, image count and measurement date.

        Parameters
        ----------
        name : str
            Name to use for this run.

        Returns
        -------
        str
            Label including the planned image count when it exceeds the measured count.
        """

        count = len(self.images)
        planned = self.planned_image_count
        if planned is not None and planned > count:
            images = f"{count} of {planned} images"
        else:
            images = "1 image" if count == 1 else f"{count} images"
        return f"{name} · {images} · measured {self.measured_on}"

    @property
    def unmeasured_text(self) -> str:
        """``Not measured: b (reason); c (reason)`` for the gap, else empty."""

        return unmeasured_images_text(self.unmeasured)


def distinct_run_names(
    runs: Mapping[str, RunFolder], names: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Each run's name as a comparison shows it, by run id, no two alike.

    Parameters
    ----------
    runs : Mapping[str, RunFolder]
        The runs by run id.
    names : Mapping[str, str] or None, optional
        Names chosen for some runs, by run id.

    Returns
    -------
    dict of str to str
        A run is called by its name in ``names``, else by
        :attr:`RunFolder.display_name`. Where two runs would share a name,
        each such name is followed by a middle dot and the folder's name, and by
        the folder's whole path instead when the folder names agree too.
    """

    chosen = {
        run_id: (names or {}).get(run_id, run.display_name) for run_id, run in runs.items()
    }
    for widen in (lambda run: run.path.name, lambda run: str(run.path)):
        counts: dict[str, int] = {}
        for name in chosen.values():
            counts[name] = counts.get(name, 0) + 1
        if all(count == 1 for count in counts.values()):
            break
        base = {
            run_id: (names or {}).get(run_id, run.display_name) for run_id, run in runs.items()
        }
        chosen = {
            run_id: f"{base[run_id]} · {widen(runs[run_id])}"
            if counts[chosen[run_id]] > 1
            else chosen[run_id]
            for run_id in runs
        }
    return chosen


def read_run_folder(path: str | Path) -> RunFolder:
    """Read a measurement run folder for comparison.

    Parameters
    ----------
    path : str or Path
        The run folder; it is resolved and only read.

    Returns
    -------
    RunFolder
        The run and its measured images. A profile table the manifest names
        but that is missing or cannot be parsed is dropped from the image's
        ``artifact_paths`` and leaves its marker sets empty, so the profile
        families are withheld for that image while the scalar families,
        read from other tables, still load.

    Raises
    ------
    RunFolderError
        When the folder does not exist; holds no ``measurement_run.yaml``;
        the manifest, its tables' versions, the run record
        (``batch_run.yaml``) or ``experiment.yaml`` cannot be read or are
        refused; the run record describes a prediction that was not
        measured; or the run record states no terminal status or one other
        than ``complete`` or ``partial``. A folder without a run record is
        read.
    """
    folder = Path(path).resolve()
    manifest_path = folder / "measurement_run.yaml"
    if not folder.exists():
        # A comparison saved on another machine, or before its runs were
        # moved, names a folder that is not there; that is not a folder
        # holding no measurement.
        raise RunFolderError(
            f"The folder {folder.name} does not exist; it may have been moved, "
            "renamed or be on a drive that is not connected."
        )
    if not manifest_path.is_file():
        raise RunFolderError(
            f"{folder.name} holds no CiliaSCOPE measurement; choose the folder "
            "a measurement was saved to."
        )
    try:
        manifest = MeasurementRunManifest.read_yaml(manifest_path)
    except TableVersionNotRead as refusal:
        raise RunFolderError(str(refusal.naming(f"{folder.name}/{refusal.subject}"))) from refusal
    except RunRecordVersionNotRead as refusal:
        raise RunFolderError(
            str(refusal.naming(f"The measurement_run.yaml in {folder.name}"))
        ) from refusal
    except (OSError, TypeError, ValueError, yaml.YAMLError) as err:
        raise RunFolderError(
            f"The measurement_run.yaml in {folder.name} could not be read "
            f"({_why_unreadable(err)}), so this run cannot be compared."
        ) from err

    terminal_status = None
    planned_image_count = None
    unmeasured: tuple[UnmeasuredField, ...] = ()
    batch_path = folder / RUN_RECORD_NAME
    if batch_path.is_file():
        try:
            batch = require_mapping(read_yaml(batch_path), "batch measurement run")
        except (OSError, TypeError, ValueError, yaml.YAMLError) as err:
            raise RunFolderError(
                f"The run record of {folder.name} could not be read "
                f"({_why_unreadable(err)}), so this run cannot be compared."
            ) from err
        if record_is_a_prediction_pass(batch):
            # A readable record of a folder that was predicted and not yet
            # measured: nothing is wrong with the file, the run is unfinished.
            raise RunFolderError(
                f"{folder.name} holds a prediction that has not been measured; "
                "measure it with 'ciliascope batch measure' or with Measure all images "
                "in Measure, then compare the measured run."
            )
        try:
            terminal_status = require_text(batch.get("terminal_status"), "terminal_status")
        except (TypeError, ValueError) as err:
            raise RunFolderError(
                f"The run record of {folder.name} does not say whether the run "
                "finished, so this run cannot be compared."
            ) from err
        if terminal_status not in _COMPARABLE_TERMINAL_STATUSES:
            raise RunFolderError(
                f"{folder.name} {_UNFINISHED_IN_WORDS.get(terminal_status, 'did not finish')}; "
                "a run has to finish, completely or partially, before it can be compared."
            )
        coverage = load_run_record_coverage(folder)
        if coverage is not None:
            planned_image_count = coverage.planned_count
            unmeasured = coverage.unmeasured

    experiment = None
    experiment_path = folder / "experiment.yaml"
    if experiment_path.is_file():
        try:
            experiment = ExperimentMetadata.from_dict(read_yaml(experiment_path))
        except InputRefusal as err:
            # The contract's refusal is written for the person (an unread
            # schema version, a factor without a definition) and is said whole.
            raise RunFolderError(
                f"The experiment.yaml in {folder.name} is not read. {_as_sentence(str(err))}"
            ) from err
        except (OSError, TypeError, ValueError, yaml.YAMLError) as err:
            raise RunFolderError(
                f"The experiment.yaml in {folder.name} could not be read "
                f"({_why_unreadable(err)}), so this run cannot be compared."
            ) from err

    profile_path = folder / "measurement_profile.yaml"
    images = []
    for sample in manifest.samples:
        artifact_paths = {
            artifact.table_role: folder / artifact.relative_path for artifact in sample.artifacts
        }
        profile_table = artifact_paths.get(PROFILE_TABLE_ROLE)
        try:
            profile_markers, binned_markers = (
                (frozenset(), frozenset())
                if profile_table is None
                else read_profile_table_markers(profile_table)
            )
        except (OSError, KeyError, ValueError):
            # A profile table the manifest names but the disk lacks or cannot
            # parse withholds the profile families for this run; the scalar
            # families, read from other tables, still load.
            profile_markers, binned_markers = frozenset(), frozenset()
            artifact_paths.pop(PROFILE_TABLE_ROLE, None)
        field_table = artifact_paths.get(_PER_FIELD_TABLE_ROLE)
        images.append(
            RunFolderImage(
                sample_id=sample.sample_id,
                image_sha256=sample.image_sha256,
                field_counts=None if field_table is None else _read_field_counts(field_table),
                pixel_size_um=sample.pixel_size_um,
                pixel_size_um_source=sample.pixel_size_um_source,
                annotator=sample.annotator,
                cilium_mask_model_id=(
                    None
                    if sample.cilium_mask_model is None
                    else sample.cilium_mask_model.profile_id
                ),
                table_roles=frozenset(artifact.table_role for artifact in sample.artifacts),
                property_ids=frozenset(
                    summary.property_id
                    for summary in sample.property_summaries
                    if summary.requested
                ),
                artifact_paths=MappingProxyType(artifact_paths),
                profile_marker_ids=profile_markers,
                binned_marker_ids=binned_markers,
                cilium_length_bounds=sample.cilium_length_bounds,
                cilium_length_bounds_objects_edited_by_hand=(
                    sample.cilium_length_bounds_objects_edited_by_hand
                ),
            )
        )
    return RunFolder(
        path=folder,
        run_id=manifest.measurement_run_id,
        timestamp_utc=manifest.timestamp_utc,
        tool_version=manifest.tool_version,
        provenance_tier=manifest.provenance_tier,
        profile_fingerprint=manifest.measurement_profile_fingerprint,
        profile_path=profile_path if profile_path.is_file() else None,
        run_manifest_path=manifest_path,
        terminal_status=terminal_status,
        experiment=experiment,
        images=tuple(images),
        planned_image_count=planned_image_count,
        unmeasured=unmeasured,
    )
