"""On-disk layout of a folder run.

A folder run writes ``<output_dir>/batch_run.yaml`` plus one directory per
field under ``<output_dir>/fields/<sample_id>/`` holding ``package/``,
``measure/`` and a ``field_run.yaml`` record. ``measure/`` holds the field's
tables and ``measurement_notices.yaml``, the notices its measurement returned.
The batch passes that write this layout, and the results view, working
store, cohort ledger and compare readers that read it, take its names from
here.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ciliascope.io.package.manifest_file import read_package_manifest_mapping_or_none
from ciliascope.contracts.validators import PIXEL_SIZE_CROSS_CHECK_KEYS
from ciliascope.hashing import sha256_of_file
from ciliascope.io.workspace.durable_fs import move_tree_durably
from ciliascope.io.yaml_files import read_yaml_mapping_or_none, write_yaml

RUN_RECORD_NAME = "batch_run.yaml"
FIELDS_DIRNAME = "fields"
FIELD_RECORD_NAME = "field_run.yaml"
PACKAGE_DIRNAME = "package"
MEASURE_DIRNAME = "measure"
FIELD_NOTICES_NAME = "measurement_notices.yaml"
"""In a field's ``measure/``: what its measurement had to say besides the tables.

Written with the tables and replaced with them, so a later folder run that
reuses the field's tables reads the notices that came with those tables."""

FIELD_SETTINGS_NAME = "field_settings.yaml"
"""What a person decided about an image before it had a package (its pixel
size, the stain of a channel); see :mod:`ciliascope.io.field_settings`.

The package carries the same decisions once it is written, so every write of
a package removes this record (:func:`apply_incoming_record`)."""

MEASURE_INCOMING_DIRNAME = ".measure.incoming"
"""Where a field's new tables are written before they replace ``measure/``."""

MEASURE_SUPERSEDED_DIRNAME = ".measure.superseded"
"""Where a field's earlier tables are kept while new ones are moved into place.

An interrupted swap can leave the field's only complete tables here; the
measure pass puts them back when ``measure/`` is absent."""

MEASURE_PACKAGE_SNAPSHOT_DIRNAME = ".measure.package.snapshot"
"""The copy of a field's package a measurement reads, taken under the field's
lock and removed when the measurement of the field ends."""

SUPERSEDED_PACKAGE_DIRNAME = ".package.superseded"
"""Where the predict pass retires a field's package while installing its
replacement. A crash during that install can leave the field's only package
here, so the working store's recovery restores it as well as its own swap
temporaries."""


INCOMING_PACKAGE_DIRNAME = ".package.incoming"
"""Where a field's new package is written before it is moved into place."""

INCOMING_RECORD_NAME = ".package.incoming.record.yaml"
"""Beside ``.package.incoming``: what the field record says once that package is in place.

Written before the package itself, so a whole package waiting there always
has it. Its ``set`` mapping holds the record keys to write and its ``unset``
list the keys to drop (the measure settings, which no longer describe the
masks). Whichever step puts the waiting package in place, the write that
made it or a later read that finishes the swap, writes these into the
field's ``field_run.yaml`` in the same hold of the field's lock, so the
record never describes another package than the one in place."""

DISCARDED_INCOMING_NAME = ".package.incoming.discarded"
"""Beside ``.package.incoming``: the package waiting there holds an edit the
person discarded and is never put in place.

Written when a discarded edit's waiting package could not be removed at
once (another program had a file of it open). The next read or write of
the field removes the package and then this marker."""

OUTGOING_PACKAGE_DIRNAME = ".package.outgoing"
"""Where a field's package is moved while its replacement is moved into place."""

HELD_BEFORE_EDIT_DIRNAME = ".package.before-edit"
"""Beside a field's package: the package the folder held before an edit the
person may still discard, kept whole by the edit's first write."""

DISCARD_PENDING_NAME = ".package.before-edit.discard.yaml"
"""Beside ``.package.before-edit``: the person discarded the edit, and the
package kept there is the one to put back, with the record it had (under
``record``; ``null`` for none).

Written before a discard moves anything. When the moves are refused both
ways, ``package/`` is absent and the edit's package waits in
``.package.outgoing``; the next read then puts the kept package in place
and writes the record back, so a discard is never undone by a repair
(:func:`restore_interrupted_package_swap`). A discard that finishes, or that
was refused before anything moved, removes it."""

DISCARD_COMPLETES_AT_NEXT_READ = (
    "The image's masks from before the discarded edit are put back the next time the "
    "run is opened, searched for objects or measured"
)
"""What a discard says when its moves were refused both ways: the package
from before the edit goes back at the next read, by the same readers that
repair a swap. A clause for
:func:`~ciliascope.io.workspace.durable_fs.rename_refused_sentence`."""

PACKAGE_SET_ASIDE = (
    "The new masks are written to the run the next time it is opened, searched "
    "for objects or measured"
)
"""What a refused package swap says it left when the new package could not be
moved in and the one it replaces could not be moved back. Both wait whole in
the swap directories. The events named are the ones that put the new one in
place, because each repairs the swap before it reads the field: opening the
folder in the dock (its image list), a folder-wide search for objects
(``batch predict``, ``batch run``) and a measurement (the dock's folder
measure, ``batch measure``, ``measure run`` on the image's package folder).
So does showing the image again, and the next save of it. When the edit is
discarded first, the earlier package goes back instead
(:func:`discard_waiting_package`). A clause for
:func:`~ciliascope.io.workspace.durable_fs.rename_refused_sentence`, kept
short enough for the whole sentence to fit the strip under the image list."""


NEW_PACKAGE_WAITS = (
    "The masks are written to the run the next time it is opened, searched for "
    "objects or measured"
)
"""What a refused first write of an image's package says it left: the
package is whole in ``.package.incoming`` and the image had none before.
Every reader named here repairs the swap before it reads the field, and so
puts the package in place: opening the folder in the dock (its image list),
a folder-wide search for objects (``batch predict``, ``batch run``) and a
measurement (the dock's folder measure, ``batch measure``, ``measure run``
on the image's package folder). So does showing the image again, and the
next save of it. An edit discarded first is not written
(:func:`discard_waiting_package`). A clause for
:func:`~ciliascope.io.workspace.durable_fs.rename_refused_sentence`."""


def remove_tree(path: Path) -> None:
    """Remove a temporary directory left by an interrupted swap, if present."""

    if path.exists():
        shutil.rmtree(path)


def is_written_package(package_dir: Path) -> bool:
    """Whether a directory holds a fully written package, not a partial one."""

    return (package_dir / "sample.yaml").is_file()


def _remove_file(path: Path) -> None:
    path.unlink(missing_ok=True)


# The pixel-size fields of a package, as its sample.yaml names them.
PIXEL_SIZE_RECORD_KEYS: tuple[str, ...] = (
    "pixel_size_um",
    "pixel_size_um_source",
    *PIXEL_SIZE_CROSS_CHECK_KEYS,
)


def package_pixel_size_record(package_dir: Path) -> dict[str, Any] | None:
    """The pixel-size fields of the package's sample.yaml, copied as written.

    Parameters
    ----------
    package_dir : Path
        The package directory.

    Returns
    -------
    dict[str, Any] | None
        The fields of :data:`PIXEL_SIZE_RECORD_KEYS` the manifest holds. A
        field the manifest does not hold is not in the result: a package with
        no cross-checked source gives only the value and its source. ``None``
        when there is no readable manifest or it holds no ``pixel_size_um``.
    """

    manifest = read_package_manifest_mapping_or_none(package_dir)
    if manifest is None or "pixel_size_um" not in manifest:
        return None
    return {key: manifest[key] for key in PIXEL_SIZE_RECORD_KEYS if key in manifest}


def with_package_pixel_size_record(record: dict[str, Any], package_dir: Path) -> dict[str, Any]:
    """``record`` with its pixel-size fields replaced by those of the package.

    Parameters
    ----------
    record : dict[str, Any]
        A field record.
    package_dir : Path
        The package the record describes.

    Returns
    -------
    dict[str, Any]
        A new record that says of the pixel size exactly what the package's
        sample.yaml says, cross-checked sources, the values they state and
        the drift included, and nothing the package does not say, because a
        field record describes the package in place. ``record`` itself when
        :func:`package_pixel_size_record` finds nothing.
    """

    copied = package_pixel_size_record(package_dir)
    if copied is None:
        return record
    updated = {key: value for key, value in record.items() if key not in PIXEL_SIZE_RECORD_KEYS}
    updated.update(copied)
    return updated


def write_incoming_record(
    field_dir: Path, *, set_keys: dict[str, Any], unset_keys: tuple[str, ...]
) -> None:
    """Record what the field record says once the incoming package is in place.

    Parameters
    ----------
    field_dir : Path
        The field's directory; the record is written to
        :data:`INCOMING_RECORD_NAME` there, beside the package about to be
        written to ``.package.incoming``.
    set_keys : dict[str, Any]
        Field-record keys to write, under ``set``.
    unset_keys : tuple[str, ...]
        Field-record keys to drop, under ``unset``.
    """

    write_yaml(
        field_dir / INCOMING_RECORD_NAME,
        {"set": dict(set_keys), "unset": list(unset_keys)},
    )


def _manifest_sha256(package_dir: Path) -> str | None:
    try:
        return sha256_of_file(package_dir / "sample.yaml")
    except OSError:
        return None


def seal_incoming_record(field_dir: Path) -> None:
    """Add to :data:`INCOMING_RECORD_NAME` the digest of the incoming package's manifest.

    Parameters
    ----------
    field_dir : Path
        The field's directory. Nothing is written when it holds no readable
        incoming record or ``.package.incoming`` has no readable
        ``sample.yaml``.

    Notes
    -----
    The SHA-256 of ``.package.incoming/sample.yaml`` is written under
    ``manifest_sha256``. It tells, after the package was moved in, that the
    package in place is the one the record describes, so a record left by a
    write that stopped before its package was whole is never applied to
    another one. The record's pixel-size keys are also made to say what the
    written package says: its pixel-size fields go under ``set`` and every
    other pixel-size key under ``unset``.
    """

    recorded = _read_incoming_record(field_dir)
    digest = _manifest_sha256(field_dir / INCOMING_PACKAGE_DIRNAME)
    if recorded is None or digest is None:
        return
    recorded["manifest_sha256"] = digest
    # The record says of the pixel size what the package written says.
    copied = package_pixel_size_record(field_dir / INCOMING_PACKAGE_DIRNAME)
    if copied is not None:
        recorded["set"].update(copied)
        unset = [key for key in recorded.get("unset") or () if key not in copied]
        unset.extend(
            key for key in PIXEL_SIZE_RECORD_KEYS if key not in copied and key not in unset
        )
        recorded["unset"] = unset
    write_yaml(field_dir / INCOMING_RECORD_NAME, recorded)


def _read_incoming_record(field_dir: Path) -> dict[str, Any] | None:
    recorded = read_yaml_mapping_or_none(field_dir / INCOMING_RECORD_NAME)
    if recorded is None or not isinstance(recorded.get("set"), dict):
        return None
    return recorded


def _with_incoming_record(record: dict[str, Any], recorded: dict[str, Any]) -> dict[str, Any]:
    updated = dict(record)
    updated.update(recorded["set"])
    unset = recorded.get("unset")
    for key in unset if isinstance(unset, list) else ():
        updated.pop(key, None)
    return updated


def record_once_waiting_package_is_in_place(
    field_dir: Path, record: dict[str, Any]
) -> dict[str, Any]:
    """Return a copy of record with the pending incoming package record's set and unset
    updates applied.

    Returns record unchanged if the waiting package in .package.incoming is absent,
    incomplete, marked discarded, or lacks a readable incoming record.
    """

    if (field_dir / DISCARDED_INCOMING_NAME).exists():
        return record
    if not is_written_package(field_dir / INCOMING_PACKAGE_DIRNAME):
        return record
    recorded = _read_incoming_record(field_dir)
    return record if recorded is None else _with_incoming_record(record, recorded)


def apply_incoming_record(field_dir: Path) -> None:
    """Apply .package.incoming.record.yaml to field_run.yaml, increment its generation
    by one, and remove both the incoming record and field_settings.yaml.

    Removes field_settings.yaml unconditionally so the folder never retains
    pre-package settings alongside an installed package, and removes an unreadable
    incoming record without modifying field_run.yaml.
    """

    _remove_file(field_dir / FIELD_SETTINGS_NAME)
    recorded = _read_incoming_record(field_dir)
    if recorded is None:
        _remove_file(field_dir / INCOMING_RECORD_NAME)
        return
    record = read_field_record(field_dir) or {}
    record = _with_incoming_record(record, recorded)
    generation = record.get("generation")
    current = (
        generation if isinstance(generation, int) and not isinstance(generation, bool) else 0
    )
    record["generation"] = current + 1
    write_yaml(field_dir / FIELD_RECORD_NAME, record)
    _remove_file(field_dir / INCOMING_RECORD_NAME)


def discard_waiting_package(field_dir: Path) -> None:
    """Prevent a waiting package in .package.incoming from ever being installed and
    remove it, under the field lock.

    Marks .package.incoming.discarded before deleting the incoming record and
    directory so an interrupted or blocked deletion cannot promote the discarded
    edit, and restores .package.outgoing to package/ if package/ is absent. If open
    file handles block removal or restoration, the marker or outgoing copy remains
    intact for the next read to finish.
    """

    incoming = field_dir / INCOMING_PACKAGE_DIRNAME
    if not incoming.exists() and not (field_dir / INCOMING_RECORD_NAME).exists():
        return
    marker = field_dir / DISCARDED_INCOMING_NAME
    write_yaml(marker, {"discarded": True})
    _remove_file(field_dir / INCOMING_RECORD_NAME)
    _remove_discarded_incoming(field_dir)
    outgoing = field_dir / OUTGOING_PACKAGE_DIRNAME
    package_dir = field_dir / PACKAGE_DIRNAME
    if not is_written_package(package_dir) and is_written_package(outgoing):
        try:
            remove_tree(package_dir)
            move_tree_durably(outgoing, package_dir)
        except OSError:
            pass
    if not incoming.exists():
        _remove_file(marker)


def restore_interrupted_package_swap(field_dir: Path) -> None:
    """Finish a pending discard before repairing a swap under the field lock. Apply the
    incoming record only after installation or a matching manifest digest. Keep a
    blocked discard marked until removal is possible.
    """

    package_dir = field_dir / PACKAGE_DIRNAME
    incoming = field_dir / INCOMING_PACKAGE_DIRNAME
    if _finish_pending_discard(field_dir):
        return
    temps = [
        incoming,
        field_dir / OUTGOING_PACKAGE_DIRNAME,
        field_dir / SUPERSEDED_PACKAGE_DIRNAME,
    ]
    if not is_written_package(package_dir):
        source = package_to_be_in_place(field_dir)
        if source is not None:
            remove_tree(package_dir)
            move_tree_durably(source, package_dir)
            if source == incoming:
                apply_incoming_record(field_dir)
    elif not incoming.exists():
        recorded = _read_incoming_record(field_dir)
        if recorded is not None and recorded.get("manifest_sha256") == _manifest_sha256(
            package_dir
        ):
            # The waiting package was moved in and the record was not yet
            # written when the write stopped.
            apply_incoming_record(field_dir)
    # The slot holds the package (or never lost it); any temp still present
    # is a stale copy from a swap that got past the move into place. The
    # record of a waiting package goes before the package, so a record
    # left alone always belongs to a package already in place.
    _remove_file(field_dir / INCOMING_RECORD_NAME)
    for temp in temps:
        if temp == incoming and (field_dir / DISCARDED_INCOMING_NAME).exists():
            _remove_discarded_incoming(field_dir)
        else:
            remove_tree(temp)
    if not incoming.exists():
        _remove_file(field_dir / DISCARDED_INCOMING_NAME)


def _remove_discarded_incoming(field_dir: Path) -> None:
    """Remove a waiting package that holds a discarded edit, if it can be removed.

    When another program has a file of it open the removal is refused; the
    package and its :data:`DISCARDED_INCOMING_NAME` marker are then left
    for the next read or write of the field, and the pass that called this
    goes on. The marker keeps the package from ever being put in place
    meanwhile, so leaving it is safe, and stopping a whole folder's search
    for objects or measurement over it would not be.
    """

    try:
        remove_tree(field_dir / INCOMING_PACKAGE_DIRNAME)
    except OSError:
        pass


def package_to_be_in_place(field_dir: Path) -> Path | None:
    """Return the swap directory that should replace a missing or incomplete package/,
    or None if package/ is already complete or no complete candidate exists.

    Selects .package.before-edit first when a discard is pending, otherwise picks the
    first complete package among .package.incoming (unless marked discarded),
    .package.outgoing, .package.superseded, and .package.before-edit.
    """

    if is_written_package(field_dir / PACKAGE_DIRNAME):
        return None
    held = field_dir / HELD_BEFORE_EDIT_DIRNAME
    if (field_dir / DISCARD_PENDING_NAME).exists() and is_written_package(held):
        return held
    discarded = (field_dir / DISCARDED_INCOMING_NAME).exists()
    candidates = [
        *(() if discarded else (field_dir / INCOMING_PACKAGE_DIRNAME,)),
        field_dir / OUTGOING_PACKAGE_DIRNAME,
        field_dir / SUPERSEDED_PACKAGE_DIRNAME,
        held,
    ]
    return next((source for source in candidates if is_written_package(source)), None)


def _finish_pending_discard(field_dir: Path) -> bool:
    """Put back the package a refused discard left waiting; True when that was done.

    With :data:`DISCARD_PENDING_NAME` present and ``package/`` absent, the
    package kept in ``.package.before-edit`` goes in place, the record it
    had is written back (its generation moved forward), and what is left of
    the swap is removed. With ``package/`` in place the discard was refused
    before anything moved and the edit stayed: the marker alone goes.
    """

    marker = field_dir / DISCARD_PENDING_NAME
    if not marker.exists():
        return False
    package_dir = field_dir / PACKAGE_DIRNAME
    held = field_dir / HELD_BEFORE_EDIT_DIRNAME
    if is_written_package(package_dir) or not is_written_package(held):
        _remove_file(marker)
        return False
    wanted = read_yaml_mapping_or_none(marker) or {}
    remove_tree(package_dir)
    move_tree_durably(held, package_dir)
    record_before = wanted.get("record")
    record_path = field_dir / FIELD_RECORD_NAME
    if isinstance(record_before, dict):
        current = read_field_record(field_dir) or {}
        record = dict(record_before)
        record["generation"] = max(
            _generation_of(current) + 1, _generation_of(record_before) + 1
        )
        write_yaml(record_path, record)
    else:
        _remove_file(record_path)
    _remove_file(field_dir / INCOMING_RECORD_NAME)
    incoming = field_dir / INCOMING_PACKAGE_DIRNAME
    if incoming.exists():
        # Whatever waits there belongs to the discarded edit.
        write_yaml(field_dir / DISCARDED_INCOMING_NAME, {"discarded": True})
        _remove_discarded_incoming(field_dir)
    for name in (OUTGOING_PACKAGE_DIRNAME, SUPERSEDED_PACKAGE_DIRNAME):
        remove_tree(field_dir / name)
    if not incoming.exists():
        _remove_file(field_dir / DISCARDED_INCOMING_NAME)
    _remove_file(marker)
    return True


def _generation_of(record: dict[str, Any]) -> int:
    value = record.get("generation")
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def read_field_record(field_dir: Path) -> dict[str, Any] | None:
    """The field's ``field_run.yaml`` as written, or ``None`` when absent or unreadable."""

    return read_yaml_mapping_or_none(field_dir / FIELD_RECORD_NAME)


def field_record_is_edited(record: dict[str, Any] | None) -> bool:
    """Whether a field record marks the field's masks as corrected by hand."""

    return bool(record and record.get("edited") is True)


CILIUM_CHANNEL_MOVED_KEY = "cilium_channel_moved_since_masks_found"
"""The field-record key saying the image's masks were found on another channel than the one the cilium model now reads.

Written ``true`` when the channels of a package a folder run wrote are
given other stains and that moves the cilium model's channel off the plane
the masks were predicted from, and removed when a later change of stains
puts it back. A folder run that finds the image's objects again writes a
new record without it, and so does the plugin when a model finds the open
image's whole cilium mask again.
"""


FOLDER_STAINS_NOT_IN_PACKAGE_KEY = "folder_channel_stains_not_in_package"
"""The field-record key saying the folder's channel stains were given after the image's masks were found, and its package could not take them.

Written ``true`` when the folder's channel stains are given and the image's
package holds channels that cannot be told by the image's files (fewer
than the image has, and nothing naming the file of each), so it still
declares the stains it held. A folder run finds the objects of such an
image again with the folder's stains and writes a new record without it;
so does the plugin when a model finds the open image's whole cilium mask
again.
"""


def field_record_masks_to_find_again(record: Mapping[str, Any] | None) -> bool:
    """Whether a field record says the image's masks no longer describe it.

    Parameters
    ----------
    record : Mapping[str, Any] | None
        A field record, or ``None`` for none.

    Returns
    -------
    bool
        True when the record says the cilium model's channel moved since the
        masks were found (:data:`CILIUM_CHANNEL_MOVED_KEY`), or that the
        folder's channel stains could not be given to its package
        (:data:`FOLDER_STAINS_NOT_IN_PACKAGE_KEY`), and the record's
        authorship does not protect the cilium masks from replacement
        (:func:`ciliascope.batch.object_scope.record_protects_type`): masks a
        person edited are that person's, whatever channel they were drawn on.
    """

    from ciliascope.batch.object_scope import record_protects_type
    return bool(
        record
        and (
            record.get(CILIUM_CHANNEL_MOVED_KEY) is True
            or record.get(FOLDER_STAINS_NOT_IN_PACKAGE_KEY) is True
        )
        and not record_protects_type(record, "cilium")
    )


PACKAGE_CHANNEL_FILE_POSITIONS_KEY = "package_channel_file_positions"
"""The field-record key naming, by package position, the position in the image's files of each package channel.

A package the plugin writes holds the channels of the image as it was
opened. An image opened from a package a folder run wrote before packages
held every channel shows that package's channels, in its order, which is
not the order of the image's files; its record named the file and plane
each was read from in the folder run's prediction settings. When the
plugin writes such an image's package with a record that no longer names
those settings, the record keeps the position in the image's files of
each of the package's channels under this key instead, so a channel of
the package can still be named by its position in the files. Written only
when that order differs from the files' own.
"""


def package_channel_file_positions_of_record(
    record: Mapping[str, Any] | None, package_channel_count: int
) -> tuple[int, ...] | None:
    """The file positions :data:`PACKAGE_CHANNEL_FILE_POSITIONS_KEY` names, by package position.

    Parameters
    ----------
    record : Mapping[str, Any] | None
        A field record, or ``None`` for none.
    package_channel_count : int
        The number of channels the package holds.

    Returns
    -------
    tuple[int, ...] | None
        The position in the image's files of each package channel. ``None``
        when the record names none, or names a list that is not one distinct
        non-negative whole number per channel of a package of
        ``package_channel_count`` channels.
    """

    if not record:
        return None
    value = record.get(PACKAGE_CHANNEL_FILE_POSITIONS_KEY)
    if not isinstance(value, list) or len(value) != package_channel_count:
        return None
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        return None
    if any(item < 0 for item in value) or len(set(value)) != len(value):
        return None
    return tuple(value)


CHANNELS_NAMED_FOR_THE_IMAGE_KEY = "channels_named_for_the_image"
"""The field-record key holding the channel stains named for that image alone."""

CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY = "cilium_model_channel_named_for_the_image"
"""The field-record key holding the channel named, for that image alone, as the one the cilium model reads."""


@dataclass(frozen=True)
class NamedForTheImage:
    """The channel decisions made for one image alone, by channel position.

    Before an image has a package these live in its record of settings
    (:mod:`ciliascope.io.field_settings`); once it has one, in its field
    record (:meth:`to_record`), so a folder run plans the image with them
    as it did before, and a stain given to the whole folder or named for
    one run does not pass for one named for the image.

    Attributes
    ----------
    markers : Mapping[int, tuple[str, str]]
        Channel position to the stain named for it and how that stain was
        determined, ``(marker_id, marker_id_source)``.
    not_measured : frozenset[int]
        Channel positions declared not measured.
    cilium_model_channel : int | None
        Position of the channel named as the one the cilium model reads;
        ``None`` when the image names none of its own.
    """

    markers: Mapping[int, tuple[str, str]] = field(default_factory=dict)
    not_measured: frozenset[int] = frozenset()
    cilium_model_channel: int | None = None

    def is_empty(self) -> bool:
        """Whether the image names no stain, no channel not measured and no cilium model channel."""
        return not self.markers and not self.not_measured and self.cilium_model_channel is None

    def to_record(self) -> dict[str, object]:
        """The field-record entries holding these decisions; none when there are none.

        Returns
        -------
        dict[str, object]
            Under :data:`CHANNELS_NAMED_FOR_THE_IMAGE_KEY`, a mapping from
            channel position (as text, in position order) to
            ``{"marker_id": ..., "marker_id_source": ...}``, or to ``None``
            for a channel declared not measured; under
            :data:`CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY`, the cilium
            model's channel position. Each key is present only when it holds
            something.
        """

        entries: dict[str, object] = {}
        channels: dict[str, object] = {
            str(index): {"marker_id": marker_id, "marker_id_source": source}
            for index, (marker_id, source) in sorted(self.markers.items())
        }
        channels.update({str(index): None for index in sorted(self.not_measured)})
        if channels:
            entries[CHANNELS_NAMED_FOR_THE_IMAGE_KEY] = dict(
                sorted(channels.items(), key=lambda item: int(item[0]))
            )
        if self.cilium_model_channel is not None:
            entries[CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY] = int(self.cilium_model_channel)
        return entries

    @classmethod
    def from_record(cls, record: Mapping[str, Any] | None) -> NamedForTheImage:
        """Parse per-image channel decisions from a field record, returning an empty
        NamedForTheImage when record is None or omits those keys.

        Raises ValueError if the stored channel mapping, marker entries, or cilium
        model channel position are malformed so unreadable per-image choices cannot
        silently fall back to folder-level stains.
        """

        if record is None:
            return cls()
        markers: dict[int, tuple[str, str]] = {}
        not_measured: set[int] = set()
        raw = record.get(CHANNELS_NAMED_FOR_THE_IMAGE_KEY) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"{CHANNELS_NAMED_FOR_THE_IMAGE_KEY} must be a mapping, got {raw!r}")
        for key, value in raw.items():
            if not str(key).isdigit():
                raise ValueError(
                    f"{CHANNELS_NAMED_FOR_THE_IMAGE_KEY} names channel {key!r}, not a position"
                )
            if value is None:
                not_measured.add(int(key))
                continue
            marker_id = value.get("marker_id") if isinstance(value, Mapping) else None
            source = value.get("marker_id_source") if isinstance(value, Mapping) else None
            if not isinstance(marker_id, str) or not isinstance(source, str):
                raise ValueError(
                    f"{CHANNELS_NAMED_FOR_THE_IMAGE_KEY} gives channel {key} {value!r}, "
                    "not a stain with its source"
                )
            markers[int(key)] = (marker_id, source)
        named = record.get(CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY)
        if named is not None and (isinstance(named, bool) or not isinstance(named, int) or named < 0):
            raise ValueError(
                f"{CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY} must be a channel position, "
                f"got {named!r}"
            )
        return cls(markers=markers, not_measured=frozenset(not_measured), cilium_model_channel=named)


def with_named_for_the_image(
    record: Mapping[str, Any], named: NamedForTheImage
) -> dict[str, Any]:
    """``record`` holding ``named`` as the image's own channel decisions, and no others."""

    updated = {
        key: value
        for key, value in record.items()
        if key not in (CHANNELS_NAMED_FOR_THE_IMAGE_KEY, CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY)
    }
    updated.update(named.to_record())
    return updated


__all__ = [
    "CHANNELS_NAMED_FOR_THE_IMAGE_KEY",
    "CILIUM_CHANNEL_MOVED_KEY",
    "CILIUM_MODEL_CHANNEL_NAMED_FOR_THE_IMAGE_KEY",
    "FOLDER_STAINS_NOT_IN_PACKAGE_KEY",
    "NamedForTheImage",
    "PACKAGE_CHANNEL_FILE_POSITIONS_KEY",
    "package_channel_file_positions_of_record",
    "with_named_for_the_image",
    "DISCARDED_INCOMING_NAME",
    "DISCARD_COMPLETES_AT_NEXT_READ",
    "DISCARD_PENDING_NAME",
    "HELD_BEFORE_EDIT_DIRNAME",
    "FIELDS_DIRNAME",
    "FIELD_NOTICES_NAME",
    "FIELD_RECORD_NAME",
    "INCOMING_PACKAGE_DIRNAME",
    "INCOMING_RECORD_NAME",
    "MEASURE_DIRNAME",
    "NEW_PACKAGE_WAITS",
    "OUTGOING_PACKAGE_DIRNAME",
    "PACKAGE_DIRNAME",
    "PACKAGE_SET_ASIDE",
    "RUN_RECORD_NAME",
    "SUPERSEDED_PACKAGE_DIRNAME",
    "apply_incoming_record",
    "discard_waiting_package",
    "field_record_is_edited",
    "field_record_masks_to_find_again",
    "is_written_package",
    "package_to_be_in_place",
    "read_field_record",
    "record_once_waiting_package_is_in_place",
    "restore_interrupted_package_swap",
    "remove_tree",
    "seal_incoming_record",
    "write_incoming_record",
    "PIXEL_SIZE_RECORD_KEYS",
    "package_pixel_size_record",
    "with_package_pixel_size_record",
]
