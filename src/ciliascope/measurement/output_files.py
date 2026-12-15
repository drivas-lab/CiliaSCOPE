"""Measurement CSV bundle filenames and safe output-directory checks."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ciliascope.contracts.measurement_graph import GRAPH_OUTPUT_FILENAMES
from ciliascope.errors import InputRefusal

PER_NUCLEUS_CSV = "per_nucleus.csv"
PER_CILIUM_CSV = "per_cilium.csv"
PER_CILIUM_PROFILES_CSV = "per_cilium_profiles.csv"
PER_FIELD_SUMMARY_CSV = "per_field_summary.csv"

MEASUREMENT_OUTPUT_FILENAMES = (
    PER_NUCLEUS_CSV,
    PER_CILIUM_CSV,
    PER_CILIUM_PROFILES_CSV,
    PER_FIELD_SUMMARY_CSV,
    *GRAPH_OUTPUT_FILENAMES,
)

# The per-object cilium tables a run always writes. The general graph tables
# are opt-in, so a run that requests the graph adds GRAPH_OUTPUT_FILENAMES to
# what it expects on disk.
CILIUM_CORE_OUTPUT_FILENAMES = (
    PER_CILIUM_CSV,
    PER_CILIUM_PROFILES_CSV,
    PER_FIELD_SUMMARY_CSV,
)

CILIUM_MEASUREMENT_OUTPUT_FILENAMES = (
    *CILIUM_CORE_OUTPUT_FILENAMES,
    *GRAPH_OUTPUT_FILENAMES,
)

NUCLEUS_MEASUREMENT_OUTPUT_FILENAMES = (PER_NUCLEUS_CSV,)


class MeasurementOutputDirectoryError(InputRefusal):
    """The selected exact run directory cannot safely receive a new run.

    Its message is a sentence for the person; the operating-system error
    behind it, when there is one, is kept as its cause.
    """


def _os_reason(error: OSError) -> str:
    """The reason the operating system gave, in brackets, or nothing.

    Only the reason itself ("permission denied") is said, never the path or
    native error code the full error text carries.
    """

    text = error.strerror
    if not text and len(error.args) == 1 and isinstance(error.args[0], str):
        text = error.args[0]
    text = (text or "").strip().rstrip(".")
    if not text or any(mark in text for mark in ("/", "\\", ":")):
        return ""
    return f" ({text[:1].lower()}{text[1:]})"


def measurement_output_directory_issue(output_dir: Path | None) -> str | None:
    """Return the reason an exact run directory cannot receive a new run, or ``None``.

    A directory can receive a run when it is absent or an empty, readable
    folder.
    """

    if output_dir is None:
        return "Choose an output folder."
    if output_dir.exists() and not output_dir.is_dir():
        return "Choose a folder path; output must be a folder, not a file."
    try:
        occupied = output_dir.exists() and next(output_dir.iterdir(), None) is not None
    except OSError as error:
        return (
            "Choose a readable output folder; this folder could not be "
            f"read{_os_reason(error)}."
        )
    return "This output folder already holds files; choose an empty output folder." if occupied else None


def prepare_empty_measurement_output_directory(output_dir: Path) -> Path:
    """Create and write-probe an absent or empty exact run directory.

    Creates the directory, writes and removes a temporary probe file in it,
    and returns it. Raises :class:`MeasurementOutputDirectoryError` when
    :func:`measurement_output_directory_issue` names a reason or the
    directory cannot be created or written.
    """

    issue = measurement_output_directory_issue(output_dir)
    if issue is not None:
        raise MeasurementOutputDirectoryError(issue)
    descriptor: int | None = None
    probe_path: Path | None = None
    probe_error: OSError | None = None
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        issue = measurement_output_directory_issue(output_dir)
        if issue is not None:
            raise MeasurementOutputDirectoryError(issue)
        descriptor, probe_name = tempfile.mkstemp(
            prefix=".ciliascope-write-probe-", dir=output_dir
        )
        probe_path = Path(probe_name)
        try:
            os.close(descriptor)
            descriptor = None
        except OSError as error:
            probe_error = error
        try:
            probe_path.unlink()
            probe_path = None
        except OSError as error:
            probe_error = probe_error or error
    except MeasurementOutputDirectoryError:
        raise
    except OSError as error:
        probe_error = error
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
                descriptor = None
            except OSError as error:
                probe_error = probe_error or error
        if probe_path is not None:
            try:
                probe_path.unlink(missing_ok=True)
                probe_path = None
            except OSError as error:
                probe_error = probe_error or error
    if probe_error is not None:
        raise MeasurementOutputDirectoryError(
            "Choose a writable output folder; this folder is not "
            f"writable{_os_reason(probe_error)}."
        ) from probe_error
    return output_dir


def measurement_output_files_exist(output_dir: Path) -> bool:
    """Return True when any known measurement CSV already exists."""

    return any((output_dir / filename).exists() for filename in MEASUREMENT_OUTPUT_FILENAMES)
