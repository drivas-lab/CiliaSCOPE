"""Discovery and resolution of file-borne pixel-size calibrations.

Collects ``(calibration, precision)`` probes from TIFF tags/OME-XML, ImageJ metadata,
Keyence XML, Leica sidecars, ``annotation.yaml``, and ``sample_metadata.yaml`` and
resolves them through :func:`discover_pixel_size_calibration`. User decisions are
layered on top by
:func:`ciliascope.io.calibration.image_pixel_size.image_pixel_size`.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import tifffile

from ciliascope.io.package.manifest_file import read_package_manifest
from ciliascope.io.calibration.pixel_size_agreement import (
    ChannelsPartlyStatePixelSize,
    channels_stated_values,
    resolve_reference_calibration,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    _IMAGE_STATED_SOURCES,
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    UnreadableImageFile,
    PixelSizeCalibration,
    PixelSizeProbeResult,
    _with_out_of_range,
    discover_pixel_size_calibration,
    out_of_range_statement_subject,
    pixel_size_is_plausible,
    square_ome_divisor_corrected_against_sidecar,
)
from ciliascope.io.calibration.pixel_size_resolution import precision_for_stated_pixel_size
from ciliascope.io.calibration.source_encoding_precision import (
    SourceEncodingPrecision,
    agree_within_half_units,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_label,
    pixel_size_source_states,
    pixel_size_value_text,
    same_calibration,
)
from ciliascope.io.formats.annotation_yaml import (
    AnnotationManifest,
    AnnotationYamlMalformed,
    pixel_size_probe_from_manifest,
    read_annotation_manifest,
)
from ciliascope.io.calibration.leica_metadata import (
    LeicaSidecarMalformed,
    usable_leica_sidecar_for_sources,
)
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.keyence_siblings import (
    read_keyence_calibration_for_sibling_group,
)
from ciliascope.io.calibration.pixel_size_file_reads import (
    ImageFileReading,
    PixelSizeFileReads,
    file_reads_or_new,
)
from ciliascope.io.source.sample_metadata_sidecar import (
    pixel_size_probe_from_sidecar,
    read_sidecar,
)
from ciliascope.knowledge.types import ChannelConvention

PixelSizeProbe = tuple[PixelSizeCalibration, SourceEncodingPrecision]

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeptPixelSize:
    """Manual per-image pixel size (µm/px) kept by a user, overriding file metadata.

    Retains ``cross_checked_sources``, ``drift_um_per_px``, and ``stated_um_per_px``
    for package provenance.
    """

    pixel_size_um: float
    cross_checked_sources: tuple[str, ...] = ()
    drift_um_per_px: float | None = None
    stated_um_per_px: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ChosenPixelSize:
    """One source's pixel size (µm/px) chosen to settle a per-image source conflict.

    Applies only while the image's sources conflict and ``source`` still states
    ``pixel_size_um`` within its encoding half-unit.
    """

    source: str
    pixel_size_um: float


@dataclass(frozen=True)
class FolderChosenSources:
    """Ordered list of sources chosen to settle pixel-size conflicts across a folder.
    Carries source names without values. Each conflicting image takes the first
    listed source present in its conflict with a plausible value. Raises
    ``ValueError`` if ``sources`` is empty or contains duplicates.
    """

    sources: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError("a folder's chosen sources name at least one source")
        if len(set(self.sources)) != len(self.sources):
            raise ValueError(f"a source is listed twice among {list(self.sources)!r}")

    def with_source(self, source: str) -> FolderChosenSources:
        """These sources with ``source`` appended; the same sources when it is listed already."""

        if source in self.sources:
            return self
        return FolderChosenSources((*self.sources, source))


FOLDER_PIXEL_SIZE_SOURCE = "user_supplied_folder"
"""The recorded source of a pixel size entered once for a whole folder."""

FOLDER_PIXEL_SIZE_HALF_UNIT_UM_PER_PX = 0.00005
"""How far a folder's pixel size reaches either side of its value: half of 0.0001 µm/px.

A stated value within this distance of the folder's, plus the stated
value's own rounding, agrees with it (:func:`folder_pixel_size_over`).
"""


@dataclass(frozen=True)
class FolderPixelSize:
    """Folder-wide pixel size (µm/px, source ``user_supplied_folder``) applied unless
    files agree with it.

    Compared at fixed four-decimal half-unit
    ``FOLDER_PIXEL_SIZE_HALF_UNIT_UM_PER_PX`` (0.00005 µm/px) regardless of typed
    precision, so explicit overrides like ``0.1`` replace ``0.13`` while
    rounding-level matches (``0.0913`` vs ``0.09127``) keep the file value.
    Overridden by per-image :class:`KeptPixelSize`.
    """

    pixel_size_um: float
    text: str | None = None

    @property
    def half_unit_um_per_px(self) -> float:
        """Half a unit in the fourth decimal place, whatever the value was typed as."""

        return FOLDER_PIXEL_SIZE_HALF_UNIT_UM_PER_PX


PixelSizeStatedByChannel = Mapping[int, Mapping[str, float]]
"""What each channel file of one image states about its pixel size.

Keyed by the channel's position among the image's channel files, which is
its position in the image's channel stack (``channels[].index`` of its
package); each value maps a source of that file (its OME block or
resolution tags, its ImageJ block) to the µm/px it states, and is empty for
a file that states none. Kept only for channel files that do not state one
pixel size (:func:`pixel_size_stated_by_channel`).
"""


@dataclass(frozen=True)
class FolderPixelSizeTaken:
    """Resolved folder pixel size (µm/px) for one image alongside the file and
    per-channel statements it overrides.
    """

    pixel_size_um: float
    stated_um_per_px: Mapping[str, float] = field(default_factory=dict)
    stated_by_channel: PixelSizeStatedByChannel = field(default_factory=dict)

    @property
    def cross_checked_sources(self) -> tuple[str, ...]:
        """The sources the folder's value stood over, in a fixed order."""

        return tuple(sorted(self.stated_um_per_px))

    @property
    def drift_um_per_px(self) -> float | None:
        """The largest gap between the folder's value and a stated one; ``None`` without one."""

        largest = max(
            (
                abs(float(self.pixel_size_um) - float(value))
                for value in self.stated_um_per_px.values()
            ),
            default=0.0,
        )
        return largest if largest > 0 else None


@dataclass(frozen=True)
class FilesPixelSizeStatement:
    """Unapplied pixel-size state of an image's files, including unresolved
    contradictions. ``result`` is ``None`` when sources conflict or channel files
    disagree/partially state calibration. ``contradicting``, ``reports``,
    ``conflict``, ``channels_disagreement``, and ``probes`` carry the failure
    details.
    """

    result: PixelSizeProbeResult | None
    contradicting: Mapping[str, float] = field(default_factory=dict)
    reports: tuple[str, ...] = ()
    stated_by_channel: PixelSizeStatedByChannel = field(default_factory=dict)
    conflict: CiliaScopeError | None = None
    channels_disagreement: Exception | None = None
    probes: "FilePixelSizeProbes | None" = None


def conflict_stated_values(err: CiliaScopeError) -> dict[str, float]:
    """Extract ``{source: pixel_size_um}`` numeric entries from a
    ``PIXEL_SIZE_CONFLICT`` error's context.
    """

    stated: dict[str, float] = {}
    for entry in err.context.get("calibrations") or ():
        if not isinstance(entry, Mapping):
            continue
        value = entry.get("pixel_size_um")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            stated[str(entry.get("source"))] = float(value)
    return stated


def _channels_disagreement_stated_values(err: CiliaScopeError) -> dict[str, float]:
    """What the two channels a channel-disagreement error names state, keyed by source."""

    stated: dict[str, float] = {}
    for entry in err.context.get("channels") or ():
        if not isinstance(entry, Mapping):
            continue
        value = entry.get("pixel_size_um")
        source = entry.get("source")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and source:
            stated.setdefault(str(source), float(value))
    return stated


def files_pixel_size_statement(
    source_paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    annotation_manifest: AnnotationManifest | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> FilesPixelSizeStatement:
    """Collect and resolve an image's file pixel-size statements without applying user
    decisions. Checks inter-channel agreement first, then resolves file probes.
    Captures ``ChannelsPartlyStatePixelSize``, ``PIXEL_SIZE_CONFLICT``, and
    ``INTRA_CHANNEL_CALIBRATION_DISAGREEMENT`` into a statement with ``result=None``.
    It propagates other ``CiliaScopeError`` and unreadable-metadata errors.
    """

    paths = tuple(Path(path) for path in source_paths)
    reads = file_reads_or_new(file_reads)
    by_channel = pixel_size_stated_by_channel(paths, file_reads=reads)
    collection: FilePixelSizeProbes | None = None
    try:
        if len(paths) > 1:
            resolve_reference_calibration(
                [(path, reads.reading(path).tiff_probe()) for path in paths]
            )
        collection = collect_file_pixel_size_probes(
            paths,
            channel_conventions=channel_conventions,
            annotation_manifest=annotation_manifest,
            file_reads=reads,
        )
        result = _resolve_collected(paths, collection)
    except ChannelsPartlyStatePixelSize as err:
        return FilesPixelSizeStatement(
            result=None,
            contradicting=dict(err.stated),
            reports=(str(err),),
            stated_by_channel=by_channel,
            channels_disagreement=err,
        )
    except CiliaScopeError as err:
        if err.code is CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT:
            return FilesPixelSizeStatement(
                result=None,
                contradicting=conflict_stated_values(err),
                reports=(err.message,),
                stated_by_channel=by_channel,
                conflict=err,
                probes=collection,
            )
        if err.code is CiliaScopeErrorCode.INTRA_CHANNEL_CALIBRATION_DISAGREEMENT:
            return FilesPixelSizeStatement(
                result=None,
                contradicting=_channels_disagreement_stated_values(err),
                reports=(err.message,),
                stated_by_channel=by_channel,
                channels_disagreement=err,
            )
        raise
    return FilesPixelSizeStatement(
        result=result, stated_by_channel=by_channel, probes=collection
    )


def _file_pixel_size_statements(reading: ImageFileReading) -> dict[str, float]:
    """Return ``{source: pixel_size_um}`` stated by one channel file (TIFF, ImageJ,
    out-of-range), or ``{}`` if its resolution tags read two ways.
    """

    if reading.resolution_tags_read_two_ways() is not None:
        return {}
    stated: dict[str, float] = {}
    for probe in (reading.tiff_probe(), reading.imagej_probe()):
        if probe is not None:
            stated.setdefault(str(probe[0].source), float(probe[0].pixel_size_um))
    out_of_range = reading.out_of_range()
    if out_of_range is not None:
        stated.setdefault(str(out_of_range.source), float(out_of_range.pixel_size_um))
    return stated


def pixel_size_stated_by_channel(
    source_paths: Sequence[Path],
    *,
    file_reads: PixelSizeFileReads | None = None,
) -> dict[int, dict[str, float]]:
    """Return per-channel ``{index: {source: µm/px}}`` when channel files fail to state
    one agreeing pixel size, else ``{}``. Checks TIFF tags then ImageJ probes across
    ``source_paths`` in channel order. It returns ``{}`` for single-file images or
    agreeing channels. Re-raises errors other than ``ChannelsPartlyStatePixelSize``
    and ``INTRA_CHANNEL_CALIBRATION_DISAGREEMENT``.
    """

    paths = tuple(Path(path) for path in source_paths)
    if len(paths) < 2:
        return {}
    reads = file_reads_or_new(file_reads)
    readings = [reads.reading(path) for path in paths]
    disagree = False
    try:
        resolve_reference_calibration(
            [(path, reading.tiff_probe()) for path, reading in zip(paths, readings)]
        )
    except ChannelsPartlyStatePixelSize:
        disagree = True
    except CiliaScopeError as err:
        if err.code is not CiliaScopeErrorCode.INTRA_CHANNEL_CALIBRATION_DISAGREEMENT:
            raise
        disagree = True
    if not disagree and not any(
        reading.resolution_tags_read_two_ways() is not None for reading in readings
    ):
        _probe, defect, _reason = _imagej_probe_of_channels(paths, readings[0], reads)
        disagree = defect is not None
    if not disagree:
        return {}
    return {
        index: _file_pixel_size_statements(reading) for index, reading in enumerate(readings)
    }


def _distinct_value_texts(values: Sequence[float]) -> dict[float, str]:
    """Format pixel sizes to six significant digits, increasing up to 17 digits until
    all distinct values format differently.
    """

    distinct = sorted({float(value) for value in values})
    texts = {value: pixel_size_value_text(value) for value in distinct}
    digits = 7
    while len(set(texts.values())) < len(distinct) and digits <= 17:
        texts = {value: f"{value:.{digits}g}" for value in distinct}
        digits += 1
    return texts


def channel_statements_clauses(
    source_paths: Sequence[Path], stated_by_channel: PixelSizeStatedByChannel
) -> tuple[str, ...]:
    """Format per-channel pixel-size statements in channel order as prose clauses,
    falling back to ``"channel <index>"`` when a path is absent.
    """

    paths = tuple(Path(path) for path in source_paths)
    texts = _distinct_value_texts(
        [value for stated in stated_by_channel.values() for value in stated.values()]
    )
    clauses: list[str] = []
    for index in sorted(stated_by_channel):
        name = paths[index].name if 0 <= index < len(paths) else f"channel {index}"
        stated = stated_by_channel[index]
        if not stated:
            clauses.append(f"{name} states none")
            continue
        statements = " and ".join(
            f"the {pixel_size_source_states(source)} {texts[float(value)]} µm/px"
            for source, value in stated.items()
        )
        clauses.append(f"for {name} {statements}")
    return tuple(clauses)


def channels_disagree_sentence(
    source_paths: Sequence[Path], stated_by_channel: PixelSizeStatedByChannel
) -> str:
    """Format channel-file pixel-size disagreement as one full sentence naming sources
    and values.
    """

    clauses = "; ".join(channel_statements_clauses(source_paths, stated_by_channel))
    return f"The channel files of this image do not state one pixel size: {clauses}."


def channels_disagree_brief(
    source_paths: Sequence[Path], stated_by_channel: PixelSizeStatedByChannel
) -> str:
    """Format channel-file pixel-size disagreement concisely without source names,
    suitable for prompts.
    """

    return (
        "The channel files do not state one pixel size: "
        f"{channel_values_brief(source_paths, stated_by_channel)}."
    )


def channel_values_brief(
    source_paths: Sequence[Path], stated_by_channel: PixelSizeStatedByChannel
) -> str:
    """List values by channel without source names. Use the channel index if no filename
    is available.
    """

    paths = tuple(Path(path) for path in source_paths)
    texts = _distinct_value_texts(
        [value for stated in stated_by_channel.values() for value in stated.values()]
    )
    parts: list[str] = []
    for index in sorted(stated_by_channel):
        name = paths[index].name if 0 <= index < len(paths) else f"channel {index}"
        values = sorted({float(value) for value in stated_by_channel[index].values()})
        stated = " or ".join(f"{texts[value]} µm/px" for value in values) if values else "none"
        parts.append(f"{name} {stated}")
    return ", ".join(parts)


def folder_pixel_size_over(
    folder: FolderPixelSize, statement: FilesPixelSizeStatement
) -> FolderPixelSizeTaken | None:
    """Apply a folder pixel size over an image's file statement.

    Returns ``None`` (keep the file value) only when ``statement`` resolves to a
    value agreeing with ``folder`` within the sum of the file's encoding precision
    and ``folder.half_unit_um_per_px`` (0.00005 µm/px). Otherwise returns
    ``FolderPixelSizeTaken`` recording all overridden file/channel statements.
    """

    folder_um = float(folder.pixel_size_um)
    result = statement.result
    if result is None:
        return FolderPixelSizeTaken(
            pixel_size_um=folder_um,
            stated_um_per_px={
                str(source): float(value) for source, value in statement.contradicting.items()
            },
            stated_by_channel=statement.stated_by_channel,
        )
    stated = {
        str(calibration.source): float(calibration.pixel_size_um)
        for calibration in result.calibrations
    }
    if result.out_of_range is not None:
        stated.setdefault(
            str(result.out_of_range.source), float(result.out_of_range.pixel_size_um)
        )
    resolved = result.resolved
    if resolved is not None:
        precision = next(
            (
                encoding
                for calibration, encoding in zip(
                    result.calibrations, result.encoding_precisions
                )
                if calibration == resolved
            ),
            None,
        )
        if agree_within_half_units(
            float(resolved.pixel_size_um),
            precision_for_stated_pixel_size(
                float(resolved.pixel_size_um), precision=precision
            ).half_unit_absolute_um_per_px,
            folder_um,
            folder.half_unit_um_per_px,
        ):
            return None
    return FolderPixelSizeTaken(
        pixel_size_um=folder_um,
        stated_um_per_px=stated,
        stated_by_channel=statement.stated_by_channel,
    )


PixelSizeDecisions = Mapping[str, "KeptPixelSize | ChosenPixelSize | FolderPixelSize"]
"""The pixel-size decisions a person has made, by image.

Each key is the first channel file of an image, as :func:`pixel_size_decision_key`
writes it. A :class:`KeptPixelSize` is a value the person entered by hand
and kept; it stands whatever the files state (:func:`kept_pixel_size`). A
:class:`ChosenPixelSize` is one source's value chosen where the image's
sources conflict. A :class:`FolderPixelSize` is the value entered for the
whole folder, which the image takes unless its files state a value that
agrees with it (:func:`folder_pixel_size_over`); it replaces a source
chosen in a conflict. An image whose files state one pixel size needs no
decision and has no entry.

The mapping is how a decision made in one place (a click in the plugin, or
an earlier opening of the image whose package records it) reaches another
that resolves the same files (the folder plan a run is built from) without
anything being written beside the images. A source chosen for the whole
folder (:class:`FolderChosenSources`) is not a decision of one image and is
not held here; it is kept in the folder's record.
"""


def recorded_pixel_size_decision(
    pixel_size_um: float,
    source: str,
    cross_checked_sources: Sequence[str] = (),
    drift_um_per_px: float | None = None,
    stated_um_per_px: Mapping[str, float] | None = None,
) -> KeptPixelSize | ChosenPixelSize | FolderPixelSize | None:
    """Reconstruct the pixel-size decision implied by stored provenance fields, or
    ``None``.

    Maps ``user_supplied_folder`` to :class:`FolderPixelSize`, ``user_supplied`` to
    :class:`KeptPixelSize`, any other source with non-empty ``cross_checked_sources``
    to :class:`ChosenPixelSize`, and single-source file values to ``None``.
    """

    if source == FOLDER_PIXEL_SIZE_SOURCE:
        return FolderPixelSize(pixel_size_um=float(pixel_size_um))
    if source == "user_supplied":
        return KeptPixelSize(
            pixel_size_um=float(pixel_size_um),
            cross_checked_sources=tuple(str(item) for item in cross_checked_sources),
            drift_um_per_px=None if drift_um_per_px is None else float(drift_um_per_px),
            stated_um_per_px={
                str(source): float(value) for source, value in (stated_um_per_px or {}).items()
            },
        )
    if tuple(cross_checked_sources):
        return ChosenPixelSize(source=str(source), pixel_size_um=float(pixel_size_um))
    return None


def package_pixel_size_decision(
    package_dir: str | Path,
) -> KeptPixelSize | ChosenPixelSize | FolderPixelSize | None:
    """Read the pixel-size decision recorded in ``package_dir/sample.yaml``, or ``None``
    if absent, unreadable, or undecided.
    """

    manifest_path = Path(package_dir) / "sample.yaml"
    if not manifest_path.is_file():
        return None
    try:
        manifest = read_package_manifest(manifest_path)
    except Exception:
        return None
    if not isinstance(manifest, dict):
        return None
    size = manifest.get("pixel_size_um")
    source = manifest.get("pixel_size_um_source")
    if (
        not isinstance(size, (int, float))
        or isinstance(size, bool)
        or not isinstance(source, str)
    ):
        return None
    cross_checked = manifest.get("pixel_size_um_cross_checked_sources") or ()
    drift = manifest.get("pixel_size_um_cross_check_drift_warning_absolute_um_per_px")
    stated = manifest.get("pixel_size_um_cross_checked_stated_um_per_px")
    return recorded_pixel_size_decision(
        float(size),
        source,
        tuple(str(item) for item in cross_checked)
        if isinstance(cross_checked, (list, tuple))
        else (),
        float(drift)
        if isinstance(drift, (int, float)) and not isinstance(drift, bool)
        else None,
        {
            str(source): float(value)
            for source, value in stated.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if isinstance(stated, dict)
        else None,
    )


def kept_pixel_size(
    source_paths: Sequence[Path],
    decisions: PixelSizeDecisions | None,
) -> KeptPixelSize | None:
    """Return the :class:`KeptPixelSize` keyed by ``source_paths[0]`` in ``decisions``,
    or ``None``.
    """

    if not decisions or not source_paths:
        return None
    decision = decisions.get(pixel_size_decision_key(source_paths[0]))
    return decision if isinstance(decision, KeptPixelSize) else None


def folder_pixel_size(
    source_paths: Sequence[Path],
    decisions: PixelSizeDecisions | None,
) -> FolderPixelSize | None:
    """Return the :class:`FolderPixelSize` keyed by ``source_paths[0]`` in
    ``decisions``, or ``None`` (caller checks :func:`folder_pixel_size_over`).
    """

    if not decisions or not source_paths:
        return None
    decision = decisions.get(pixel_size_decision_key(source_paths[0]))
    return decision if isinstance(decision, FolderPixelSize) else None


def pixel_size_decision_key(path: str | Path) -> str:
    """Normalize an image's first channel path (``normcase(abspath)``) as its decision
    lookup key.
    """

    return os.path.normcase(os.path.abspath(str(path)))


@dataclass(frozen=True)
class FilePixelSizeProbes:
    """Collected file-borne pixel-size probes in fixed order, with ignored statements
    (``sidecar_problems``) and any ``out_of_range`` reading.
    """

    probes: tuple[PixelSizeProbe, ...]
    sidecar_problems: tuple[str, ...] = ()
    out_of_range: PixelSizeCalibration | None = None


def collect_file_pixel_size_probes(
    source_paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    annotation_manifest: AnnotationManifest | None = None,
    first_file: tifffile.TiffFile | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> FilePixelSizeProbes:
    """Probe TIFF, ImageJ, Keyence, Leica, annotation and sample metadata in order.
    Ambiguous resolution tags suppress TIFF and ImageJ. For Leica channel conventions
    a matching sidecar can correct a square OME divisor. Separate out-of-range
    readings.

    A partial or inconsistent ImageJ reading or malformed Leica sidecar is fatal only
    without another probe. Record Leica dimension mismatches as warnings. Malformed
    in-file calibration still raises.
    """

    probes: list[PixelSizeProbe] = []
    paths = tuple(Path(path) for path in source_paths)
    if not paths:
        return FilePixelSizeProbes(probes=())
    first_path = paths[0]
    reads = file_reads_or_new(file_reads)
    first_reading = reads.reading(first_path, open_file=first_file)

    tiff_probe = first_reading.tiff_probe()
    if tiff_probe is not None:
        probes.append(tiff_probe)

    read_two_ways = [
        statement.sentence(path.name)
        for index, path in enumerate(paths)
        if (
            statement := (
                first_reading if index == 0 else reads.reading(path)
            ).resolution_tags_read_two_ways()
        )
        is not None
    ]
    imagej_probe: PixelSizeProbe | None = None
    imagej_defect: Exception | None = None
    defect_reason: str | None = None
    if not read_two_ways:
        # A channel file whose tags read two ways states no ImageJ value,
        # so the channels have no one ImageJ pixel size to compare; the
        # contradiction is what is reported, in place of a remark that only
        # some files state one.
        imagej_probe, imagej_defect, defect_reason = _imagej_probe_of_channels(
            paths, first_reading, reads
        )
    out_of_range: PixelSizeCalibration | None = None
    if imagej_probe is not None and not pixel_size_is_plausible(
        imagej_probe[0].pixel_size_um
    ):
        # Not a sample-plane pixel size: reported, and not used.
        out_of_range = imagej_probe[0]
        imagej_probe = None
    if imagej_probe is not None:
        probes.append(imagej_probe)
    if tiff_probe is None and out_of_range is None:
        # The file's OME-XML, or baseline tags with an absolute unit, can
        # state such a value too (a print density, a wrong unit); the TIFF
        # reader does not return it, and it is reported the same way.
        out_of_range = first_reading.out_of_range()

    keyence_result = read_keyence_calibration_for_sibling_group(paths, file_reads=reads)
    if keyence_result is not None:
        probes.append((keyence_result.calibration, keyence_result.encoding_precision))

    leica = usable_leica_sidecar_for_sources(
        paths, channel_conventions=channel_conventions, file_reads=reads
    )
    if leica.sidecar is not None:
        sidecar_probe_of_leica = (
            leica.sidecar.calibration,
            leica.sidecar.pixel_size_precision,
        )
        if tiff_probe is not None and tiff_probe[0].source == "tiff_metadata_ome":
            # A square image's OME value carries the pixel-count divisor with
            # no signature of its own; the sidecar's length and count show it.
            corrected = square_ome_divisor_corrected_against_sidecar(
                first_reading.ome_xml(), tiff_probe, sidecar_probe_of_leica
            )
            if corrected is not None:
                # The image file's own probe is always the first one taken.
                probes[0] = corrected
        probes.append(sidecar_probe_of_leica)

    if annotation_manifest is not None:
        probes.append(pixel_size_probe_from_manifest(annotation_manifest))

    sidecar_probe = pixel_size_probe_from_sidecar(read_sidecar(first_path.parent))
    if sidecar_probe is not None:
        probes.append(sidecar_probe)

    problems: list[str] = []
    if leica.problem is not None:
        if leica.malformed and not probes:
            raise LeicaSidecarMalformed(leica.problem)
        problems.append(leica.problem)
    if imagej_defect is not None:
        if not probes:
            raise imagej_defect
        problems.append(
            "The pixel size the channel files' ImageJ metadata states was not "
            f"compared, because {defect_reason}"
        )
    problems.extend(read_two_ways)
    return FilePixelSizeProbes(
        probes=tuple(probes),
        sidecar_problems=tuple(problems),
        out_of_range=out_of_range,
    )


def _imagej_probe_of_channels(
    paths: Sequence[Path],
    first_reading: ImageFileReading,
    file_reads: PixelSizeFileReads,
) -> tuple[PixelSizeProbe | None, Exception | None, str | None]:
    """Return the unanimous ImageJ probe across channel files, or ``(None, exc,
    reason_clause)`` on partial or disagreeing channels.

    Returns ``(None, None, None)`` when no channel file states an ImageJ pixel size.
    """

    by_channel = [
        (
            path,
            first_reading.imagej_probe()
            if index == 0
            else file_reads.reading(path).imagej_probe(),
        )
        for index, path in enumerate(paths)
    ]
    stated = [path.name for path, probe in by_channel if probe is not None]
    silent = [path.name for path, probe in by_channel if probe is None]
    if not stated:
        return None, None, None
    if silent:
        where = f"it is stated in {', '.join(stated)} and not in {', '.join(silent)}"
        return (
            None,
            ChannelsPartlyStatePixelSize(
                "Only some channel files state a pixel size in ImageJ metadata: "
                f"{where}.",
                channels_stated_values(probe[0] for _path, probe in by_channel if probe),
            ),
            f"only some of the files state one: {where}.",
        )
    try:
        resolve_reference_calibration(by_channel)
    except CiliaScopeError as err:
        return (
            None,
            err,
            f"the files state different values in it. {err.message}",
        )
    return by_channel[0][1], None, None


def collect_pixel_size_probes(
    source_paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    annotation_manifest: AnnotationManifest | None = None,
) -> list[PixelSizeProbe]:
    """Return the probe list from :func:`collect_file_pixel_size_probes` without sidecar
    problems or out-of-range metadata.

    Raises the same exceptions as :func:`collect_file_pixel_size_probes`.
    """

    return list(
        collect_file_pixel_size_probes(
            source_paths,
            channel_conventions=channel_conventions,
            annotation_manifest=annotation_manifest,
        ).probes
    )


def resolve_file_pixel_size(
    source_paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
    annotation_manifest: AnnotationManifest | None = None,
    first_file: tifffile.TiffFile | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> PixelSizeProbeResult:
    """Collect file-borne probes for ``source_paths`` and resolve them via
    :func:`discover_pixel_size_calibration`.

    Raises ``ValueError`` / ``ChannelsPartlyStatePixelSize`` (malformed metadata or
    sole partial ImageJ), ``KeyenceSidecarMalformed``, ``LeicaSidecarMalformed``
    (sole malformed sidecar), and ``CiliaScopeError`` (``PIXEL_SIZE_CONFLICT`` or
    sole ``INTRA_CHANNEL_CALIBRATION_DISAGREEMENT``).
    """

    paths = tuple(Path(path) for path in source_paths)
    collection = collect_file_pixel_size_probes(
        paths,
        channel_conventions=channel_conventions,
        annotation_manifest=annotation_manifest,
        first_file=first_file,
        file_reads=file_reads,
    )
    return _resolve_collected(paths, collection)


def _resolve_collected(
    paths: tuple[Path, ...], collection: FilePixelSizeProbes
) -> PixelSizeProbeResult:
    """Dispatch collected probes, ``sidecar_problems``, and ``out_of_range`` through
    :func:`discover_pixel_size_calibration` using ``paths[0]``.
    """

    return discover_pixel_size_calibration(
        collection.probes,
        image_path=paths[0] if paths else None,
        sidecar_problems=collection.sidecar_problems,
        out_of_range=collection.out_of_range,
    )


def resolved_file_calibration(
    paths: Sequence[Path],
    *,
    channel_conventions: Sequence[ChannelConvention] | None,
    first_file: tifffile.TiffFile | None = None,
    file_reads: PixelSizeFileReads | None = None,
) -> PixelSizeCalibration | None:
    """Return ``resolve_file_pixel_size(...).resolved``, turning ``PIXEL_SIZE_CONFLICT``
    into ``None`` while propagating all other errors.
    """

    try:
        return resolve_file_pixel_size(
            paths, channel_conventions=channel_conventions, first_file=first_file,
            file_reads=file_reads
        ).resolved
    except CiliaScopeError as err:
        if err.code is not CiliaScopeErrorCode.PIXEL_SIZE_CONFLICT:
            raise
        return None


def conflict_settled_by(
    statement: FilesPixelSizeStatement,
    choice: ChosenPixelSize | FolderChosenSources,
) -> PixelSizeProbeResult | None:
    """Apply a conflict choice to ``statement``, returning a ``"warning"``
    :class:`PixelSizeProbeResult` or ``None``. ``ChosenPixelSize`` settles the
    conflict while its source is conflicting and matches within its encoding
    half-unit. ``FolderChosenSources`` picks the first listed conflicting source with
    a plausible value. Preserves ``out_of_range`` and ``sidecar_problems``. Returns
    ``None`` if there is no conflict or no match.
    """

    err = statement.conflict
    collection = statement.probes
    if err is None or collection is None:
        return None
    stated = [
        probe
        for probe in collection.probes
        if pixel_size_is_plausible(probe[0].pixel_size_um)
    ]
    conflicting = conflicting_sources_of(err)
    if isinstance(choice, ChosenPixelSize):
        chosen = probe_chosen_in_conflict(choice, stated, conflicting)
    else:
        chosen = next(
            (
                probe
                for source in choice.sources
                if source in conflicting
                for probe in stated
                if probe[0].source == source
            ),
            None,
        )
    if chosen is None:
        return None
    result = pixel_size_chosen_over(
        chosen,
        [probe for probe in stated if probe is not chosen],
        sidecar_problems=collection.sidecar_problems,
    )
    set_aside = [
        probe[0]
        for probe in collection.probes
        if not pixel_size_is_plausible(probe[0].pixel_size_um)
    ]
    if collection.out_of_range is not None:
        set_aside.insert(0, collection.out_of_range)
    return _with_out_of_range(result, set_aside) if set_aside else result


def conflicting_sources_of(err: CiliaScopeError) -> frozenset[str]:
    """Return the set of source keys listed in a ``PIXEL_SIZE_CONFLICT`` error's
    ``calibrations`` context.
    """

    return frozenset(
        str(entry.get("source"))
        for entry in err.context.get("calibrations") or ()
        if isinstance(entry, Mapping)
    )


def probe_chosen_in_conflict(
    decision: ChosenPixelSize,
    probes: Sequence[PixelSizeProbe],
    conflicting_sources: Collection[str],
) -> PixelSizeProbe | None:
    """Return the probe matching ``decision`` when its source is in
    ``conflicting_sources`` and agrees within the probe's half-unit, else ``None``.
    """

    if decision.source not in conflicting_sources:
        return None
    return next(
        (
            probe
            for probe in probes
            if probe[0].source == decision.source
            and agree_within_half_units(
                float(probe[0].pixel_size_um),
                probe[1].half_unit_absolute_um_per_px,
                float(decision.pixel_size_um),
                0.0,
            )
        ),
        None,
    )


def pixel_size_chosen_over(
    chosen: PixelSizeProbe,
    others: Sequence[PixelSizeProbe],
    *,
    sidecar_problems: Sequence[str] = (),
) -> PixelSizeProbeResult:
    """Build a :class:`PixelSizeProbeResult` resolving ``chosen`` over ``others``.
    Yields ``"warning"`` with ``cross_checked_sources`` and max absolute drift when
    ``others`` is non-empty, or ``"agreement"`` when empty. Tolerance is the max
    half-unit.
    """

    calibration, precision = chosen
    others = list(others)
    return PixelSizeProbeResult(
        calibrations=(calibration, *(probe[0] for probe in others)),
        encoding_precisions=(precision, *(probe[1] for probe in others)),
        verdict="warning" if others else "agreement",
        resolved=calibration,
        cross_checked_sources=tuple(sorted(probe[0].source for probe in others)),
        tolerance_absolute_um_per_px=max(
            [precision.half_unit_absolute_um_per_px]
            + [probe[1].half_unit_absolute_um_per_px for probe in others]
        ),
        drift_warning_absolute_um_per_px=max(
            abs(float(calibration.pixel_size_um) - float(probe[0].pixel_size_um))
            for probe in others
        )
        if others
        else None,
        sidecar_problems=tuple(sidecar_problems),
    )


class PixelSizeStatementRefused(ValueError):
    """``ValueError`` raised when files do not state a claimed pixel size.
    ``unreadable`` holds any underlying ``UnreadableImageFile``.
    """

    unreadable: UnreadableImageFile | None = None


def _metadata_refusal(first: Path, err: Exception) -> PixelSizeStatementRefused:
    """Wrap a metadata-reading error in :class:`PixelSizeStatementRefused`, preserving
    ``UnreadableImageFile`` on ``.unreadable``.
    """

    if isinstance(err, UnreadableImageFile):
        refusal = PixelSizeStatementRefused(f"{err.path.name} {err.reason}")
        refusal.unreadable = err
        return refusal
    return PixelSizeStatementRefused(
        f"the pixel-size metadata of {first.name} cannot be used: "
        f"{reader_reason(err)}"
    )


def reader_reason(err: Exception) -> str:
    """Format a metadata-reader error as a trailing sentence clause without a final
    period.

    Normalizes ``UnreadableImageFile`` and ``OSError`` into platform-independent
    wording and lowercases a title-cased leading word while preserving acronyms.
    """

    if isinstance(err, UnreadableImageFile):
        return f"{err.path.name} {err.reason}"
    if isinstance(err, OSError):
        return _os_error_clause(err)
    text = (getattr(err, "message", None) or str(err)).strip().rstrip(".")
    if text[:2].istitle():
        return text[:1].lower() + text[1:]
    return text


def _os_error_clause(err: OSError) -> str:
    """Format an ``OSError`` into a platform-independent clause, checking ``is_dir()``
    before ``PermissionError`` for Windows folders.
    """

    name = Path(err.filename).name if err.filename else "a file beside the image"
    if isinstance(err, FileNotFoundError):
        reason = "does not exist"
    elif isinstance(err, IsADirectoryError) or (
        err.filename and Path(err.filename).is_dir()
    ):
        reason = "is a folder, not a file"
    elif isinstance(err, PermissionError):
        reason = "cannot be opened: reading it is not permitted"
    else:
        reason = "cannot be read"
    return f"{name} {reason}"


def pixel_size_stated_by(
    source_paths: Sequence[Path],
    stated_um: float,
    source: str,
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
) -> float:
    """Verify that ``source`` states ``stated_um`` (µm/px) to six significant digits for
    ``source_paths`` and return the file's float.

    Includes out-of-range values and reads ``annotation.yaml`` when ``source ==
    "annotation_yaml"``. Raises ``PixelSizeStatementRefused`` if the files cannot be
    read, ``source`` states nothing, or it states another value.
    """

    paths = tuple(Path(path) for path in source_paths)
    first = paths[0]
    states = pixel_size_source_states(source)
    try:
        manifest = (
            read_annotation_manifest(first.parent)
            if source == "annotation_yaml"
            else None
        )
        collection = collect_file_pixel_size_probes(
            paths,
            channel_conventions=channel_conventions,
            annotation_manifest=manifest,
        )
    except (
        AnnotationYamlMalformed,
        CiliaScopeError,
        KeyenceSidecarMalformed,
        LeicaSidecarMalformed,
        OSError,
        ValueError,
    ) as err:
        raise _metadata_refusal(first, err) from err
    stated = [
        calibration
        for calibration, _precision in collection.probes
        if calibration.source == source
    ]
    if (
        collection.out_of_range is not None
        and collection.out_of_range.source == source
    ):
        stated.append(collection.out_of_range)
    if not stated:
        raise PixelSizeStatementRefused(f"for {first.name}, {states} no pixel size")
    for calibration in stated:
        if same_calibration(stated_um, float(calibration.pixel_size_um)):
            return float(calibration.pixel_size_um)
    values = ", ".join(pixel_size_value_text(cal.pixel_size_um) for cal in stated)
    raise PixelSizeStatementRefused(
        f"for {first.name}, {states} {values} µm/px, not "
        f"{pixel_size_value_text(stated_um)} µm/px"
    )


def image_stated_pixel_size_decision(
    source_paths: Sequence[Path],
    stated_um: float,
    *,
    channel_conventions: Sequence[ChannelConvention] | None = None,
) -> ChosenPixelSize:
    """Build a :class:`ChosenPixelSize` matching ``stated_um`` (µm/px, six significant
    digits) against plausible image-stated sources.

    Matches only ``_IMAGE_STATED_SOURCES`` (OME, baseline tags, ImageJ, Keyence,
    Leica sidecar). Rejects ``sample_metadata_yaml`` and ``annotation.yaml``. Raises
    ``PixelSizeStatementRefused`` on unreadable metadata or no match.
    """

    paths = tuple(Path(path) for path in source_paths)
    first = paths[0]
    try:
        collection = collect_file_pixel_size_probes(
            paths, channel_conventions=channel_conventions
        )
    except (
        CiliaScopeError,
        KeyenceSidecarMalformed,
        LeicaSidecarMalformed,
        OSError,
        ValueError,
    ) as err:
        raise _metadata_refusal(first, err) from err
    stated = [
        calibration
        for calibration, _precision in collection.probes
        if calibration.source in _IMAGE_STATED_SOURCES
        and pixel_size_is_plausible(calibration.pixel_size_um)
    ]
    for calibration in stated:
        if same_calibration(stated_um, float(calibration.pixel_size_um)):
            return ChosenPixelSize(
                source=calibration.source, pixel_size_um=float(calibration.pixel_size_um)
            )
    if not stated:
        raise PixelSizeStatementRefused(
            f"{first.name} states no pixel size of its own"
        )
    values = "; ".join(
        f"{pixel_size_source_states(cal.source)} "
        f"{pixel_size_value_text(cal.pixel_size_um)} µm/px"
        for cal in stated
    )
    raise PixelSizeStatementRefused(
        f"the image itself states no {pixel_size_value_text(stated_um)} µm/px: "
        f"for {first.name}, {values}"
    )


def out_of_range_pixel_size_note(result: PixelSizeProbeResult) -> str | None:
    """Format ``result.out_of_range`` as an explanatory clause in µm/px, or return
    ``None`` if absent.
    """

    if result.out_of_range is None:
        return None
    low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
    return (
        f"its {out_of_range_statement_subject(result.out_of_range.source)} "
        f"{pixel_size_value_text(result.out_of_range.pixel_size_um)} "
        f"µm/px, outside the {low:g} to {high:g} µm/px accepted for a "
        "sample-plane pixel size, so it is not used"
    )


def _sentence(text: str) -> str:
    """``text`` ending in exactly one full stop."""

    return f"{text.rstrip().rstrip('.')}."


def folder_taken_reports(statement: FilesPixelSizeStatement) -> tuple[str, ...]:
    """Return full-sentence reports of contradictions, sole out-of-range values, and
    ignored sources overridden by a folder pixel size.
    """

    reports = [_sentence(report) for report in statement.reports]
    result = statement.result
    if result is not None:
        note = None if result.resolved is not None else out_of_range_pixel_size_note(result)
        if note is not None:
            reports.append(_sentence(note[:1].upper() + note[1:]))
        reports.extend(_sentence(problem) for problem in result.sidecar_problems)
    return tuple(reports)


def resolution_reports(result: PixelSizeProbeResult) -> tuple[str, ...]:
    """Return full-sentence notices, ignored-source problems, and ``"warning"`` drift
    summaries for a resolved :class:`PixelSizeProbeResult`.

    Raises ``ValueError`` if ``result.resolved`` is ``None``.
    """

    if result.resolved is None:
        raise ValueError("resolution_reports needs a result with a resolved pixel size")
    reports = [_sentence(notice) for notice in result.notices]
    reports.extend(_sentence(problem) for problem in result.sidecar_problems)
    if result.verdict == "warning":
        reports.append(
            "Pixel-size sources differ by up to "
            f"{pixel_size_value_text(result.drift_warning_absolute_um_per_px)} "
            "µm/px, more than their rounding explains; "
            f"{pixel_size_source_label(result.resolved.source)} is used (also read: "
            f"{', '.join(pixel_size_source_label(s) for s in result.cross_checked_sources)})."
        )
    return tuple(reports)


__all__ = [
    "PixelSizeDecisions",
    "KeptPixelSize",
    "kept_pixel_size",
    "recorded_pixel_size_decision",
    "FilePixelSizeProbes",
    "PixelSizeProbe",
    "collect_file_pixel_size_probes",
    "collect_pixel_size_probes",
    "PixelSizeStatementRefused",
    "ChosenPixelSize",
    "FolderChosenSources",
    "conflict_settled_by",
    "FOLDER_PIXEL_SIZE_HALF_UNIT_UM_PER_PX",
    "FOLDER_PIXEL_SIZE_SOURCE",
    "FolderPixelSize",
    "FilesPixelSizeStatement",
    "FolderPixelSizeTaken",
    "PixelSizeStatedByChannel",
    "channel_statements_clauses",
    "channel_values_brief",
    "channels_disagree_brief",
    "channels_disagree_sentence",
    "pixel_size_stated_by_channel",
    "conflict_stated_values",
    "files_pixel_size_statement",
    "folder_pixel_size",
    "folder_pixel_size_over",
    "image_stated_pixel_size_decision",
    "conflicting_sources_of",
    "pixel_size_chosen_over",
    "probe_chosen_in_conflict",
    "package_pixel_size_decision",
    "pixel_size_stated_by",
    "pixel_size_decision_key",
    "out_of_range_pixel_size_note",
    "reader_reason",
    "folder_taken_reports",
    "resolution_reports",
    "out_of_range_statement_subject",
    "resolve_file_pixel_size",
    "resolved_file_calibration",
]
