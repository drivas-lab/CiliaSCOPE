"""Thread-safe per-open cache of image file pixel-size and header metadata.

Reads TIFF tags, ImageJ/Keyence blocks, OME-XML, and layout facts in a single file
open, keyed by ``(path, inode, size, mtime_ns)`` so replaced or modified files are
re-read. Concurrent requests for the same file share one read.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    import numpy as np

import tifffile

from ciliascope.io.source.tiff_header import (
    TiffHeaderFacts,
    UNREADABLE_TIFF_ERRORS,
    read_tiff_header_facts,
)

from ciliascope.io.calibration.keyence_metadata import (
    KeyenceMetadataResult,
    read_keyence_calibration_from_open_file,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    PixelSizeCalibration,
    ResolutionTagsReadTwoWays,
    UnreadableImageFile,
    read_out_of_range_tiff_pixel_size_from_tif,
    read_pixel_size_probe_from_tif,
    read_imagej_pixel_size_probe_from_tif,
    read_resolution_tags_read_two_ways_from_tif,
    unreadable_image_file,
)
from ciliascope.io.calibration.source_encoding_precision import SourceEncodingPrecision

_TIFF_SUFFIXES = frozenset({".tif", ".tiff"})

PixelSizeProbe = tuple[PixelSizeCalibration, SourceEncodingPrecision]
T = TypeVar("T")


@dataclass(frozen=True)
class _Outcome:
    """What one read returned, or the exception it raised."""

    value: Any = None
    error: BaseException | None = None

    def get(self) -> Any:
        if self.error is not None:
            # One kept error may be raised in several threads; each raise
            # starts its own traceback rather than growing a shared one.
            raise self.error.with_traceback(None)
        return self.value

    @property
    def transient(self) -> bool:
        """Return whether the stored error (or its ``__cause__`` chain) is a transient
        ``OSError`` rather than a lasting content defect.
        """

        error = self.error
        while error is not None:
            if isinstance(error, OSError):
                return True
            error = error.__cause__
        return False


def _transient_failure(outcome: _Outcome) -> bool:
    """Whether ``outcome``, or any outcome inside a reading it holds, failed transiently."""

    if outcome.transient:
        return True
    reading = outcome.value
    if isinstance(reading, ImageFileReading):
        return any(
            part.transient
            for part in (
                reading._tiff_probe,
                reading._imagej_probe,
                reading._tags_read_two_ways,
                reading._out_of_range,
                reading._ome_xml,
                reading._header_facts,
                reading._series_layout,
                reading._photometric_rgb,
                reading._first_page_shape,
                reading._width_and_height,
                reading._keyence,
            )
        )
    return False


def _outcome_of(read: Callable[[], Any]) -> _Outcome:
    try:
        return _Outcome(value=read())
    except Exception as err:
        return _Outcome(error=err)


@dataclass(frozen=True)
class ImageFileReading:
    """Cached calibration probes, OME-XML, and layout facts read in one file opening.
    Non-TIFF suffixes skip TIFF calibration unless an open TIFF was supplied.
    ``header_facts`` returns ``None`` on damaged/non-TIFF headers (propagating
    ``PermissionError``). Layout/colour reads raise ``UnreadableImageFile``.
    Calibration probes re-raise their own metadata errors.
    """

    path: Path
    _tiff_probe: _Outcome
    _imagej_probe: _Outcome
    _tags_read_two_ways: _Outcome
    _out_of_range: _Outcome
    _ome_xml: _Outcome
    _first_page_shape: _Outcome
    _width_and_height: _Outcome
    _keyence: _Outcome
    _header_facts: _Outcome
    _series_layout: _Outcome
    _photometric_rgb: _Outcome

    def tiff_probe(self) -> PixelSizeProbe | None:
        """The OME-XML or baseline-tag probe (:func:`read_pixel_size_probe`)."""

        return self._tiff_probe.get()

    def imagej_probe(self) -> PixelSizeProbe | None:
        """The pixel size the ImageJ block states (:func:`read_imagej_pixel_size_probe`)."""

        return self._imagej_probe.get()

    def resolution_tags_read_two_ways(self) -> ResolutionTagsReadTwoWays | None:
        """Resolution tags that give two pixel sizes (:func:`read_resolution_tags_read_two_ways`)."""

        return self._tags_read_two_ways.get()

    def out_of_range(self) -> PixelSizeCalibration | None:
        """A stated value outside the accepted range (:func:`read_out_of_range_tiff_pixel_size`)."""

        return self._out_of_range.get()

    def series_layout(self) -> tuple[tuple[int, ...], str, np.dtype[Any] | None]:
        """Primary series shape, axes and dtype; an unreadable layout raises ``UnreadableImageFile``."""

        try:
            return self._series_layout.get()
        except UnreadableImageFile:
            raise
        except (*UNREADABLE_TIFF_ERRORS, OSError) as err:
            raise UnreadableImageFile(self.path, "has an unreadable TIFF image layout") from err

    def photometric_rgb(self) -> bool:
        """Whether a non-OME sample axis encodes RGB; an unreadable tag raises ``UnreadableImageFile``."""

        try:
            return self._photometric_rgb.get()
        except UnreadableImageFile:
            raise
        except (*UNREADABLE_TIFF_ERRORS, OSError) as err:
            raise UnreadableImageFile(self.path, "has unreadable TIFF colour encoding") from err

    def header_facts(self) -> TiffHeaderFacts | None:
        """Return series shape, axes, and OME facts, or ``None`` for an unreadable
        header (propagating ``PermissionError``).
        """

        return self._header_facts.get()

    def ome_xml(self) -> str:
        """The file's OME-XML, empty when it carries none."""

        return self._ome_xml.get()

    def first_page_shape(self) -> tuple[int, ...]:
        """The shape of the file's first page; raises when it cannot be read as a TIFF."""

        return self._first_page_shape.get()

    def width_and_height(self) -> tuple[int, int] | None:
        """Pixel counts of the first page, or ``None`` for a file that is not a readable TIFF."""

        if self.path.suffix.lower() not in _TIFF_SUFFIXES or self._width_and_height.error:
            return None
        return self._width_and_height.value

    def keyence(self) -> KeyenceMetadataResult | None:
        """The Keyence BZ-X block's calibration (:func:`read_keyence_calibration_from_tiff`)."""

        return self._keyence.get()


def _reading_from_tif(
    path: Path,
    tif: tifffile.TiffFile,
    keyence: _Outcome,
    *,
    by_name: bool,
) -> ImageFileReading:
    # Path-level calibration probes require a TIFF suffix. A file the caller
    # opened as a TIFF supplies calibration whatever its name. Channel layout
    # and OME names are read in either case.
    is_tiff_name = not by_name or path.suffix.lower() in _TIFF_SUFFIXES

    def tiff_only(read: Callable[[], Any], silent: Any = None) -> _Outcome:
        return _outcome_of(read) if is_tiff_name else _Outcome(value=silent)

    def page_shape() -> tuple[int, ...]:
        return tuple(tif.pages[0].shape)

    def width_height() -> tuple[int, int]:
        page = tif.pages[0]
        return int(page.imagewidth), int(page.imagelength)

    def series_layout() -> tuple[tuple[int, ...], str, np.dtype[Any] | None]:
        series = tif.series[0]
        return (
            tuple(int(size) for size in series.shape),
            str(series.axes),
            series.dtype,
        )

    ome_xml = _outcome_of(lambda: tif.ome_metadata or "")
    layout = _outcome_of(series_layout)
    # OME planes use their axes and channel declarations. RGB encoding is
    # needed only to distinguish rendered colour samples in plain TIFFs.
    photometric_rgb = (
        _Outcome(value=False)
        if (ome_xml.error is None and ome_xml.value) or (
            layout.error is None and not any(
                axis.upper() == "S" and size > 1
                for axis, size in zip(layout.value[1], layout.value[0])
            )
        )
        else _outcome_of(lambda: tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB)
    )

    return ImageFileReading(
        path=path,
        _header_facts=_outcome_of(lambda: read_tiff_header_facts(path, open_file=tif)),
        _series_layout=layout,
        _photometric_rgb=photometric_rgb,
        _tiff_probe=tiff_only(lambda: read_pixel_size_probe_from_tif(tif)),
        _imagej_probe=tiff_only(lambda: read_imagej_pixel_size_probe_from_tif(tif)),
        _tags_read_two_ways=tiff_only(
            lambda: read_resolution_tags_read_two_ways_from_tif(tif)
        ),
        _out_of_range=tiff_only(lambda: read_out_of_range_tiff_pixel_size_from_tif(tif)),
        _ome_xml=ome_xml,
        _first_page_shape=_outcome_of(page_shape),
        _width_and_height=_outcome_of(width_height),
        _keyence=keyence,
    )


def _unopened_reading(path: Path, failure: BaseException, keyence: _Outcome) -> ImageFileReading:
    """The reading of a file that could not be opened as a TIFF."""

    is_tiff_name = path.suffix.lower() in _TIFF_SUFFIXES
    tiff = _Outcome(error=failure) if is_tiff_name else _Outcome(value=None)
    header = _Outcome(value=None)
    cause: BaseException | None = failure
    while cause is not None:
        if isinstance(cause, PermissionError):
            header = _Outcome(error=cause)
            break
        cause = cause.__cause__
    return ImageFileReading(
        path=path,
        _header_facts=header,
        _series_layout=_Outcome(error=failure),
        _photometric_rgb=_Outcome(error=failure),
        _tiff_probe=tiff,
        _imagej_probe=tiff,
        _tags_read_two_ways=tiff,
        _out_of_range=tiff,
        _ome_xml=_Outcome(error=failure),
        _first_page_shape=_Outcome(error=failure),
        _width_and_height=_Outcome(error=failure),
        _keyence=keyence,
    )


def read_image_file(path: Path, open_file: tifffile.TiffFile | None = None) -> ImageFileReading:
    """Read all pixel-size metadata and layout facts from ``path`` in a single open.
    Reuses ``open_file`` if provided (reading calibration regardless of suffix).
    Otherwise, opens once, reading any trailing Keyence block before parsing TIFF
    structure. Stores open/format failures in the returned reading rather than
    raising.
    """

    if open_file is not None:
        handle = open_file.filehandle
        keyence = _outcome_of(
            lambda: read_keyence_calibration_from_open_file(handle, handle.size, path)
        )
        return _reading_from_tif(path, open_file, keyence, by_name=False)
    if path.is_dir():
        failure = UnreadableImageFile(path, "is a folder, not an image file")
        return _unopened_reading(path, failure, _Outcome(value=None))
    try:
        raw = open(path, "rb")
    except OSError as err:
        # The Keyence reader declines a path that is not a file, and lets
        # any other refusal of the operating system through.
        keyence = (
            _Outcome(value=None)
            if isinstance(err, FileNotFoundError)
            else _Outcome(error=err)
        )
        return _unopened_reading(path, _unreadable(path, err), keyence)
    with raw:
        size = os.fstat(raw.fileno()).st_size
        keyence = _outcome_of(lambda: read_keyence_calibration_from_open_file(raw, size, path))
        raw.seek(0)
        try:
            tif = tifffile.TiffFile(raw, name=path.name)
        except (tifffile.TiffFileError, OSError) as err:
            return _unopened_reading(path, _unreadable(path, err), keyence)
        except Exception as err:
            return _unopened_reading(path, err, keyence)
        with tif:
            return _reading_from_tif(path, tif, keyence, by_name=True)


def _unreadable(path: Path, err: tifffile.TiffFileError | OSError) -> UnreadableImageFile:
    """Wrap ``err`` in ``UnreadableImageFile`` with ``__cause__`` preserved so transient
    ``OSError``s stay distinguishable from content errors.
    """

    refusal = unreadable_image_file(path, err)
    refusal.__cause__ = err
    return refusal


class _Pending:
    """One reading in progress or done; later askers wait on ``done``."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.outcome: _Outcome | None = None


def _file_key(
    path: Path, open_file: tifffile.TiffFile | None = None,
) -> tuple[str, int, int, int] | None:
    """The identity of the file's current bytes, or ``None`` when it cannot be stated."""

    try:
        stat = (
            os.stat(path) if open_file is None
            else os.fstat(open_file.filehandle.fileno())
        )
    except (OSError, ValueError):
        return None
    return (
        os.path.normcase(os.path.abspath(path)),
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
    )


class PixelSizeFileReads:
    """Thread-safe cache of :class:`ImageFileReading`s, derived file values, and
    metadata-directory lookups while files remain unchanged.

    Caches lasting content errors. Never caches transient ``OSError`` failures or
    readings of files whose stat identity changed mid-read.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple, _Pending] = {}
        self._entries_by_path: dict[str, set[tuple]] = {}
        self._files_read = 0

    @property
    def files_read(self) -> int:
        """The number of image files opened so far by :meth:`reading`."""
        with self._lock:
            return self._files_read

    def reading(
        self, path: str | Path, *, open_file: tifffile.TiffFile | None = None
    ) -> ImageFileReading:
        """Return the cached :class:`ImageFileReading` for ``path`` while ``(inode,
        size, mtime_ns)`` is unchanged, else read fresh (unstat-able files are not
        cached).
        """

        path = Path(path)
        key = _file_key(path, open_file)
        if key is None:
            # A file that cannot be looked at cannot be told apart from a
            # later file at the same path, so its reading is not kept.
            return read_image_file(path, open_file)

        def read() -> ImageFileReading:
            reading = read_image_file(path, open_file)
            with self._lock:
                self._files_read += 1
            return reading

        # A file opened by the caller is read as a TIFF whatever its name, so
        # only for a name that is not a TIFF's does that reading differ from
        # one opened here.
        read_as_tiff_whatever_its_name = (
            open_file is not None and path.suffix.lower() not in _TIFF_SUFFIXES
        )
        return self._once(("image", read_as_tiff_whatever_its_name, *key), read, path)

    def derived(self, path: str | Path, kind: str, compute: Callable[[], T]) -> T:
        """Compute and cache ``compute()`` under ``(kind, path, inode, size,
        mtime_ns)``, caching lasting errors but not transient ``OSError``s.
        """

        key = _file_key(Path(path))
        if key is None:
            return compute()
        return self._once((kind, *key), compute, Path(path))

    def metadata_dir(self, image_dir: Path, find: Callable[[Path], Path | None]) -> Path | None:
        """Cache ``find(image_dir)`` keyed by ``image_dir``'s ``mtime_ns`` (unstat-able
        directories are not cached).
        """

        try:
            stat = os.stat(image_dir)
        except OSError:
            return find(image_dir)
        key = ("metadata_dir", os.path.normcase(os.path.abspath(image_dir)), stat.st_mtime_ns)
        return self._once(key, lambda: find(image_dir), None)

    def _once(self, key: tuple, compute: Callable[[], T], path: Path | None) -> T:
        """Run ``compute()`` once per ``key`` while concurrent callers wait. Evict
        entries on transient ``OSError`` or mid-read stat change, and drop older stat
        keys for ``path``.
        """

        with self._lock:
            pending = self._entries.get(key)
            owner = pending is None
            if owner:
                pending = _Pending()
                self._entries[key] = pending
                if path is not None:
                    self._entries_by_path.setdefault(key[-4], set()).add(key)
        assert pending is not None
        if owner:
            try:
                pending.outcome = _outcome_of(compute)
            finally:
                lasting = pending.outcome is not None and not _transient_failure(
                    pending.outcome
                )
                if lasting and path is not None:
                    lasting = _file_key(path) == key[-4:]
                with self._lock:
                    if lasting and path is not None and self._entries.get(key) is pending:
                        # Recheck under the lock so an older in-flight read
                        # cannot evict the reading of a replacement file.
                        lasting = _file_key(path) == key[-4:]
                        if lasting:
                            same_path = self._entries_by_path[key[-4]]
                            for older in tuple(same_path):
                                if older[-4:] != key[-4:]:
                                    del self._entries[older]
                                    same_path.remove(older)
                    if not lasting:
                        if self._entries.get(key) is pending:
                            del self._entries[key]
                            if path is not None:
                                same_path = self._entries_by_path[key[-4]]
                                same_path.remove(key)
                                if not same_path:
                                    del self._entries_by_path[key[-4]]
                pending.done.set()
        else:
            pending.done.wait()
        if pending.outcome is None:
            # The computing thread was interrupted before it had a result.
            return compute()
        return pending.outcome.get()


def file_reads_or_new(file_reads: PixelSizeFileReads | None) -> PixelSizeFileReads:
    """Return ``file_reads`` if given, else a new empty :class:`PixelSizeFileReads`."""

    return file_reads if file_reads is not None else PixelSizeFileReads()


__all__ = [
    "ImageFileReading",
    "PixelSizeFileReads",
    "file_reads_or_new",
    "read_image_file",
]
