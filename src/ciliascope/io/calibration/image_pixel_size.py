"""Combine file calibration with per-image and folder decisions. Unreadable pixels and
unusable calibration are separate errors.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.calibration.pixel_size_agreement import (
    ChannelsPartlyStatePixelSize,
    resolve_reference_calibration,
)
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.calibration.pixel_size_calibration import (
    PixelSizeCalibration,
    PixelSizeProbeResult,
    UnreadableImageFile,
    read_pixel_size_probe,
)
from ciliascope.io.calibration.pixel_size_file_reads import (
    PixelSizeFileReads,
    file_reads_or_new,
)
from ciliascope.io.calibration.pixel_size_probes import (
    FOLDER_PIXEL_SIZE_SOURCE,
    ChosenPixelSize,
    FilesPixelSizeStatement,
    FolderChosenSources,
    FolderPixelSize,
    FolderPixelSizeTaken,
    KeptPixelSize,
    PixelSizeDecisions,
    PixelSizeStatedByChannel,
    conflict_settled_by,
    files_pixel_size_statement,
    folder_pixel_size_over,
    folder_taken_reports,
    pixel_size_decision_key,
    pixel_size_stated_by_channel,
    reader_reason,
    resolution_reports,
    resolved_file_calibration,
)
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_source_label
from ciliascope.io.formats.annotation_yaml import AnnotationManifest
from ciliascope.knowledge.types import ChannelConvention

if TYPE_CHECKING:
    import tifffile

_LOG = logging.getLogger(__name__)

PixelSizeSettlement = Literal[
    "kept_for_image", "folder_value", "chosen_for_image", "chosen_for_folder", "files"
]
"""Which decision gave an image its pixel size.

``kept_for_image``: a value entered for the image alone and kept.
``folder_value``: the value entered for the image's folder.
``chosen_for_image``: one source chosen where this image's sources conflict.
``chosen_for_folder``: one of the sources chosen for the folder's images where
their sources conflict. ``files``: the files alone, with no decision.
"""

_UNREADABLE_METADATA = (
    CiliaScopeError,
    UnreadableImageFile,
    ValueError,
    LeicaSidecarMalformed,
    KeyenceSidecarMalformed,
    OSError,
)


@dataclass(frozen=True)
class ImagePixelSize:
    """Resolved pixel size (µm/px), settlement decision, and underlying file statement
    for one image.

    ``settled_by`` is ``None`` when no usable calibration exists or a contradiction
    remains unresolved. Under a kept value, ``statement`` may be ``None`` if file
    metadata could not be read.
    """

    settled_by: PixelSizeSettlement | None
    statement: FilesPixelSizeStatement | None = None
    result: PixelSizeProbeResult | None = None
    kept: KeptPixelSize | None = None
    folder_taken: FolderPixelSizeTaken | None = None
    stated_by_channel: PixelSizeStatedByChannel = field(default_factory=dict)

    @property
    def pixel_size_um(self) -> float | None:
        """The value the image is measured at; ``None`` without one."""

        if self.kept is not None:
            return float(self.kept.pixel_size_um)
        if self.folder_taken is not None:
            return float(self.folder_taken.pixel_size_um)
        if self.settled_by is not None and self.result is not None and self.result.resolved:
            return float(self.result.resolved.pixel_size_um)
        return None

    @property
    def source(self) -> str | None:
        """Recorded pixel-size source (``user_supplied``, ``user_supplied_folder``, or
        the winning file source), or ``None``.
        """

        if self.kept is not None:
            return "user_supplied"
        if self.folder_taken is not None:
            return FOLDER_PIXEL_SIZE_SOURCE
        if self.settled_by is not None and self.result is not None and self.result.resolved:
            return str(self.result.resolved.source)
        return None

    @property
    def cross_checked_sources(self) -> tuple[str, ...]:
        """The sources the value was compared with, in a fixed order."""

        if self.kept is not None:
            return tuple(self.kept.cross_checked_sources)
        if self.folder_taken is not None:
            return self.folder_taken.cross_checked_sources
        if self.settled_by is not None and self.result is not None:
            return tuple(str(source) for source in self.result.cross_checked_sources)
        return ()

    @property
    def cross_checked_stated_um_per_px(self) -> dict[str, float]:
        """What each source the value was compared with states, keyed by source."""

        if self.kept is not None:
            return dict(self.kept.stated_um_per_px)
        if self.folder_taken is not None:
            return dict(self.folder_taken.stated_um_per_px)
        if self.settled_by is not None and self.result is not None:
            return dict(self.result.cross_checked_stated_um_per_px)
        return {}

    @property
    def drift_um_per_px(self) -> float | None:
        """The largest gap between the value and a source it was compared with, past their rounding."""

        if self.kept is not None:
            return self.kept.drift_um_per_px
        if self.folder_taken is not None:
            return self.folder_taken.drift_um_per_px
        if self.settled_by is not None and self.result is not None:
            drift = self.result.drift_warning_absolute_um_per_px
            return None if drift is None else float(drift)
        return None

    @property
    def conflict(self) -> CiliaScopeError | None:
        """The error of sources that conflict with nothing to settle them; ``None`` otherwise."""

        if self.settled_by is not None or self.statement is None:
            return None
        return self.statement.conflict

    @property
    def channels_disagreement(self) -> Exception | None:
        """The error of channel files that do not state one pixel size, when the image has none."""

        if self.settled_by is not None or self.statement is None:
            return None
        return self.statement.channels_disagreement

    @property
    def reports(self) -> tuple[str, ...]:
        """Prose report sentences beyond the settled value: ``folder_taken_reports`` for
        folder overrides, ``resolution_reports`` for file/chosen values (plus a
        folder-choice note for ``chosen_for_folder``), and ``()`` for kept or
        unsettled images.
        """

        if self.settled_by == "folder_value" and self.statement is not None:
            return folder_taken_reports(self.statement)
        if self.settled_by in ("files", "chosen_for_image", "chosen_for_folder"):
            assert self.result is not None
            reports = resolution_reports(self.result)
            if self.settled_by == "chosen_for_folder":
                assert self.result.resolved is not None
                reports += (
                    f"{_capitalised(pixel_size_source_label(self.result.resolved.source))} "
                    "was chosen for the folder's images where their pixel-size sources "
                    "disagree.",
                )
            return reports
        return ()


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _stated_by_channel_if_readable(
    paths: Sequence[Path], file_reads: PixelSizeFileReads
) -> PixelSizeStatedByChannel:
    """What each channel file states, or nothing when their metadata cannot be read."""

    try:
        return pixel_size_stated_by_channel(paths, file_reads=file_reads)
    except _UNREADABLE_METADATA:
        return {}


def image_pixel_size(
    source_paths: Sequence[Path],
    decisions: PixelSizeDecisions | None = None,
    *,
    folder_pixel_size: FolderPixelSize | None = None,
    folder_chosen_sources: FolderChosenSources | None = None,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    annotation_manifest: AnnotationManifest | None = None,
    file_reads: PixelSizeFileReads | None = None,
    statement: FilesPixelSizeStatement | None = None,
    unavailable: CiliaScopeError | None = None,
) -> ImagePixelSize:
    """Resolve µm/px in priority order. Only a kept image value overrides unreadable
    metadata. Use a folder value unless the files agree with it, even if sources or
    channels conflict with each other. Otherwise use the file result. For remaining
    source conflicts try the saved image choice, then the ordered folder sources.
    """

    paths = tuple(Path(path) for path in source_paths)
    reads = file_reads_or_new(file_reads)
    decision = (
        decisions.get(pixel_size_decision_key(paths[0])) if decisions and paths else None
    )

    def files_state() -> FilesPixelSizeStatement:
        return files_pixel_size_statement(
            paths,
            channel_conventions=channel_conventions,
            annotation_manifest=annotation_manifest,
            file_reads=reads,
        )

    if isinstance(decision, KeptPixelSize):
        kept_over = statement
        if kept_over is None and unavailable is None:
            try:
                kept_over = files_state()
            except _UNREADABLE_METADATA:
                kept_over = None
        return ImagePixelSize(
            settled_by="kept_for_image",
            statement=kept_over,
            kept=decision,
            stated_by_channel=(
                _stated_by_channel_if_readable(paths, reads)
                if kept_over is None
                else dict(kept_over.stated_by_channel)
            ),
        )
    folder = decision if isinstance(decision, FolderPixelSize) else folder_pixel_size
    if statement is None:
        if unavailable is not None:
            raise unavailable
        statement = files_state()
    by_channel = dict(statement.stated_by_channel)
    if folder is not None:
        taken = folder_pixel_size_over(folder, statement)
        if taken is not None:
            return ImagePixelSize(
                settled_by="folder_value",
                statement=statement,
                folder_taken=taken,
                stated_by_channel=by_channel,
            )
    result = statement.result
    if result is not None:
        return ImagePixelSize(
            settled_by="files" if result.resolved is not None else None,
            statement=statement,
            result=result,
            stated_by_channel=by_channel,
        )
    if statement.conflict is not None:
        choices: list[tuple[PixelSizeSettlement, ChosenPixelSize | FolderChosenSources]] = []
        if isinstance(decision, ChosenPixelSize):
            choices.append(("chosen_for_image", decision))
        if folder_chosen_sources is not None:
            choices.append(("chosen_for_folder", folder_chosen_sources))
        for settled_by, choice in choices:
            settled = conflict_settled_by(statement, choice)
            if settled is not None:
                return ImagePixelSize(
                    settled_by=settled_by,
                    statement=statement,
                    result=settled,
                    stated_by_channel=by_channel,
                )
    return ImagePixelSize(settled_by=None, statement=statement, stated_by_channel=by_channel)


def pixel_size_unavailable(
    source_paths: Sequence[Path],
    error: Exception,
    *,
    file_reads: PixelSizeFileReads | None = None,
) -> CiliaScopeError:
    """Build a ``CiliaScopeError`` (``PIXEL_SIZE_UNAVAILABLE``) explaining why
    unreadable calibration metadata left ``source_paths`` without a pixel size.

    Re-raises ``UnreadableImageFile`` instead of wrapping it, since an unreadable
    image file is distinct from unusable calibration metadata.
    """

    paths = tuple(Path(path) for path in source_paths)
    path = paths[0]

    def unavailable(text: str, image: Path = path) -> CiliaScopeError:
        return CiliaScopeError(
            code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
            message=f"{_clause(text)}.",
            context={"image": str(image)},
        )

    if isinstance(error, KeyenceSidecarMalformed):
        # The Keyence reader words each refusal for the person, naming the
        # file that holds the block, which may be a sibling of ``path``.
        return unavailable(f"{_clause(str(error))}, so no pixel size can be read from it")
    if isinstance(error, LeicaSidecarMalformed):
        return unavailable(
            f"{path.name} carries no pixel-size metadata of its own, and its "
            f"acquisition sidecar cannot be used: {reader_reason(error)}"
        )
    if len(paths) == 1:
        if isinstance(error, UnreadableImageFile):
            raise error
        return unavailable(
            f"The pixel-size metadata of {path.name} cannot be read as one "
            f"pixel size: {reader_reason(error)}"
        )
    reads = file_reads_or_new(file_reads)
    for channel in paths:
        try:
            reads.reading(channel).tiff_probe()
        except UnreadableImageFile:
            raise
        except ValueError as channel_error:
            return unavailable(
                f"The pixel-size tags of {channel.name} cannot be read as one "
                f"pixel size: {reader_reason(channel_error)}",
                channel,
            )
    if isinstance(error, UnreadableImageFile):
        raise error
    names = ", ".join(channel.name for channel in paths)
    return unavailable(
        f"The pixel-size metadata of the channel files {names} cannot be read "
        f"as one pixel size: {reader_reason(error)}"
    )


@dataclass(frozen=True)
class FilesCalibration:
    """File-only pixel-size result before user decisions: ``calibration`` (``None`` if
    absent, conflicting, channel-disagreeing, or unreadable) plus ``unreadable`` and
    ``unavailable`` on metadata defects.
    """

    calibration: PixelSizeCalibration | None
    unreadable: Exception | None = None
    unavailable: CiliaScopeError | None = None


def files_calibration(
    source_paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    first_file: tifffile.TiffFile | None = None,
) -> FilesCalibration:
    """Resolve file-only pixel size for ``source_paths`` without applying user
    decisions.

    Checks inter-channel agreement then :func:`resolved_file_calibration`. Turns
    channel disagreements into ``FilesCalibration(None)`` and malformed metadata
    (``ValueError``, ``LeicaSidecarMalformed``, ``KeyenceSidecarMalformed``) into
    ``FilesCalibration(None, err, pixel_size_unavailable(...))``. Propagates
    ``UnreadableImageFile``, ``OSError``, and other ``CiliaScopeError`` exceptions.
    """

    paths = tuple(Path(path) for path in source_paths)
    try:
        if len(paths) > 1:
            resolve_reference_calibration(
                [(path, read_pixel_size_probe(path)) for path in paths]
            )
        calibration = resolved_file_calibration(
            paths, channel_conventions=channel_conventions, first_file=first_file
        )
    except UnreadableImageFile:
        raise
    except ChannelsPartlyStatePixelSize:
        return FilesCalibration(None)
    except CiliaScopeError as err:
        if err.code is not CiliaScopeErrorCode.INTRA_CHANNEL_CALIBRATION_DISAGREEMENT:
            raise
        return FilesCalibration(None)
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
        return FilesCalibration(None, err, pixel_size_unavailable(paths, err))
    return FilesCalibration(calibration)


def _clause(text: str) -> str:
    """``text`` with its closing full stop taken off, to sit inside another sentence."""

    return text.rstrip().rstrip(".")


class ListedPixelSize(NamedTuple):
    """Listed image pixel size (µm/px), recorded source, and whether a folder-wide
    conflict choice settled it.
    """

    pixel_size_um: float
    source: str
    settled_by_the_folders_choice: bool = False


def pixel_size_for_listing(
    source_paths: Sequence[Path],
    pixel_size_decisions: PixelSizeDecisions | None,
    *,
    folder_chosen_sources: FolderChosenSources | None = None,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> ListedPixelSize | None:
    """Return :class:`ListedPixelSize` from :func:`image_pixel_size`, or ``None`` if
    absent, conflicted, or unreadable (logging read errors).
    """

    paths = tuple(Path(path) for path in source_paths)
    try:
        settled = image_pixel_size(
            paths,
            pixel_size_decisions,
            folder_chosen_sources=folder_chosen_sources,
            channel_conventions=channel_conventions,
            file_reads=file_reads,
        )
    except Exception:
        _LOG.warning(
            "the pixel size of %s could not be read", ", ".join(map(str, paths)), exc_info=True
        )
        return None
    if settled.pixel_size_um is None or settled.source is None:
        return None
    return ListedPixelSize(
        settled.pixel_size_um,
        settled.source,
        settled_by_the_folders_choice=settled.settled_by == "chosen_for_folder",
    )


__all__ = [
    "FilesCalibration",
    "ImagePixelSize",
    "ListedPixelSize",
    "PixelSizeSettlement",
    "files_calibration",
    "image_pixel_size",
    "pixel_size_for_listing",
    "pixel_size_unavailable",
]
