"""The pixel size a person entered once for every image of a folder.

Some deliveries carry no pixel size in any image file: no OME block, no
resolution tags, no ImageJ block, no sidecar. Others state one that is
wrong for every image alike: a scale carried into each file by Fiji's
Global box, or an objective calibrated after the images were taken. Every
image of such a folder was taken at the same pixel size, and entering it
image by image is how one of them ends up measured at the wrong one. A
person may instead enter the value once for the folder. It is kept in
``folder_pixel_size.yaml`` in the folder run's directory, beside its
``fields/`` directory, with the sources a person chose for the folder where
an image's own sources state different pixel sizes.

:func:`write_folder_pixel_size` holds the file's key-by-key specification;
:func:`read_folder_pixel_size` states how images take the folder's value,
and :func:`write_folder_chosen_sources` how they take a chosen source.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path

from ciliascope.contracts.provenance import PIXEL_SIZE_SOURCE_VALUES
from ciliascope.io.calibration.pixel_size_calibration import pixel_size_outside_accepted_range
from ciliascope.io.calibration.pixel_size_probes import (
    FOLDER_PIXEL_SIZE_SOURCE,
    FolderChosenSources,
    FolderPixelSize,
)
from ciliascope.io.yaml_files import read_yaml_mapping_or_none, write_yaml

FOLDER_PIXEL_SIZE_NAME = "folder_pixel_size.yaml"

_VALUE_KEYS = ("pixel_size_um", "pixel_size_um_source", "pixel_size_um_text")
_CHOSEN_SOURCE_KEY = "pixel_size_um_source_chosen_in_conflict"

# The sources a conflict can be settled in favour of: every recorded source
# a file, or a record kept beside the images, states. A value entered by
# hand is not a source that conflicts with the files.
_FILE_SOURCES = frozenset(PIXEL_SIZE_SOURCE_VALUES) - {"user_supplied", FOLDER_PIXEL_SIZE_SOURCE}


def folder_pixel_size_path(run_folder: str | Path) -> Path:
    """The path of the folder's pixel-size record in a folder run's directory."""
    return Path(run_folder) / FOLDER_PIXEL_SIZE_NAME


def _typed_text_of(value: float, text: object) -> str | None:
    """``text`` when it is a plain decimal number equal to ``value``; ``None`` otherwise."""

    if not isinstance(text, str):
        return None
    try:
        typed = Decimal(text.strip())
    except InvalidOperation:
        return None
    if not typed.is_finite() or float(typed) != float(value):
        return None
    return text.strip()


def read_folder_pixel_size(run_folder: str | Path) -> FolderPixelSize | None:
    """Read the folder value in µm/px, or None for missing or invalid settings. Preserve
    the typed text only if it parses to the same value. Agreement always uses four
    decimal places.
    """

    payload = read_yaml_mapping_or_none(folder_pixel_size_path(run_folder))
    if payload is None:
        return None
    value = payload.get("pixel_size_um")
    if payload.get("pixel_size_um_source") != FOLDER_PIXEL_SIZE_SOURCE:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not float(value) > 0 or pixel_size_outside_accepted_range(float(value)) is not None:
        return None
    return FolderPixelSize(
        pixel_size_um=float(value),
        text=_typed_text_of(float(value), payload.get("pixel_size_um_text")),
    )


def folder_pixel_size_as_typed(pixel_size_um: float, text: str | None) -> FolderPixelSize:
    """The folder's pixel size ``pixel_size_um`` with the text it was typed as.

    Parameters
    ----------
    pixel_size_um : float
        The value, in micrometres per pixel.
    text : str | None
        The number as typed. Kept, as the record of what was typed, when it
        reads as the same number; otherwise dropped.

    Returns
    -------
    FolderPixelSize
        The value with its text. Either way the value is held to the fourth
        decimal place
        (:data:`~ciliascope.io.calibration.pixel_size_probes.FOLDER_PIXEL_SIZE_HALF_UNIT_UM_PER_PX`).
    """

    value = float(pixel_size_um)
    return FolderPixelSize(pixel_size_um=value, text=_typed_text_of(value, text))


def write_folder_pixel_size(
    run_folder: str | Path,
    pixel_size_um: float | None,
    *,
    text: str | None = None,
) -> None:
    """Record pixel_size_um (µm/px) with pixel_size_um_source set to
    user_supplied_folder. Optional pixel_size_um_text preserves the entry without
    changing the four-decimal agreement rule.

    Keep the ordered file sources in pixel_size_um_source_chosen_in_conflict
    independent of the value. Replace the file atomically or remove it once both
    settings are clear.
    """

    record: dict[str, object] = {}
    if pixel_size_um is not None:
        value = float(pixel_size_um)
        if not value > 0:
            raise ValueError(f"the folder's pixel size must be positive, got {value!r}")
        refused = pixel_size_outside_accepted_range(value)
        if refused is not None:
            raise ValueError(f"the folder's pixel size is refused: {refused}")
        record = {
            "pixel_size_um": value,
            "pixel_size_um_source": FOLDER_PIXEL_SIZE_SOURCE,
        }
        if text is not None:
            typed = _typed_text_of(value, text)
            if typed is None:
                raise ValueError(
                    f"the folder's pixel size {value!r} was given as {text!r}, another number"
                )
            record["pixel_size_um_text"] = typed
    chosen = read_folder_chosen_sources(run_folder)
    if chosen is not None:
        record[_CHOSEN_SOURCE_KEY] = list(chosen.sources)
    _write_record(run_folder, record)


def read_folder_chosen_sources(run_folder: str | Path) -> FolderChosenSources | None:
    """The sources chosen for the folder's images where their sources conflict, in order.

    Parameters
    ----------
    run_folder : str | Path
        The folder run's output directory.

    Returns
    -------
    FolderChosenSources | None
        The sources in the order chosen. ``None`` when none was chosen, and
        when the record is not a non-empty list of distinct sources a file
        states: a single word, a value entered by hand, or a word no source
        is recorded as settles no conflict.
    """

    payload = read_yaml_mapping_or_none(folder_pixel_size_path(run_folder))
    if payload is None:
        return None
    sources = payload.get(_CHOSEN_SOURCE_KEY)
    if (
        not isinstance(sources, list)
        or not sources
        or not all(isinstance(source, str) and source in _FILE_SOURCES for source in sources)
        or len(set(sources)) != len(sources)
    ):
        return None
    return FolderChosenSources(tuple(sources))


def write_folder_chosen_sources(
    run_folder: str | Path, chosen: FolderChosenSources | None
) -> None:
    """Record or clear the ordered conflict preferences while preserving a valid folder
    calibration. Choose the first in-range file source unless an explicit value or
    individual choice takes precedence.
    """

    for source in () if chosen is None else chosen.sources:
        if source not in _FILE_SOURCES:
            raise ValueError(
                f"{source!r} is not a source a file states, so it cannot be "
                "chosen where an image's sources conflict"
            )
    payload = read_yaml_mapping_or_none(folder_pixel_size_path(run_folder)) or {}
    record: dict[str, object] = {}
    if read_folder_pixel_size(run_folder) is not None:
        record = {key: payload[key] for key in _VALUE_KEYS if key in payload}
    if chosen is not None:
        record[_CHOSEN_SOURCE_KEY] = list(chosen.sources)
    _write_record(run_folder, record)


def _write_record(run_folder: str | Path, record: dict[str, object]) -> None:
    """Write the folder's record, or remove the file when nothing is left in it.

    The file is replaced in one rename, so a folder run reading it never
    sees half of it.
    """

    path = folder_pixel_size_path(run_folder)
    if not record:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, record)


__all__ = [
    "FOLDER_PIXEL_SIZE_NAME",
    "folder_pixel_size_as_typed",
    "folder_pixel_size_path",
    "read_folder_chosen_sources",
    "read_folder_pixel_size",
    "write_folder_chosen_sources",
    "write_folder_pixel_size",
]
