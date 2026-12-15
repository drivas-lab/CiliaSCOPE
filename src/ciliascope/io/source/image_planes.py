"""Read one declared image plane without assuming how TIFF channels are stored."""

from __future__ import annotations

from ciliascope.errors import InputRefusal

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

from ciliascope.io.calibration.pixel_size_calibration import PixelSizeCalibration
from ciliascope.io.calibration.pixel_size_probes import resolved_file_calibration


@dataclass(frozen=True)
class ImagePlaneSource:
    """A whole image file (plane_index=None) or one zero-based channel plane in a packed
    TIFF.
    """

    path: Path
    plane_index: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if self.plane_index is not None and (
            isinstance(self.plane_index, bool)
            or not isinstance(self.plane_index, int)
            or self.plane_index < 0
        ):
            raise ValueError("plane_index must be a non-negative integer or None")


@dataclass(frozen=True)
class PackedImage:
    """Channel-first 2D planes (singleton axes dropped), ``live_plane_indices``,
    optional ``calibration``, and ``colour_overlay`` flag for one packed TIFF.
    """

    path: Path
    channel_first: np.ndarray
    live_plane_indices: tuple[int, ...]
    calibration: PixelSizeCalibration | None
    colour_overlay: bool = False

    @property
    def kept_plane_indices(self) -> tuple[int, ...]:
        """Source planes that become channels; see :func:`kept_plane_indices`."""

        return kept_plane_indices(self.channel_first, colour_overlay=self.colour_overlay)


@dataclass(frozen=True)
class PackedPlanes:
    """Channel-first array and ``colour_overlay`` flag (true only for ``S`` axis with
    RGB photometric interpretation, not raw ``C`` stacks or greyscale samples).
    """

    channel_first: np.ndarray
    colour_overlay: bool


@dataclass(frozen=True)
class PackedChannelLayout:
    """Result of packed-channel axis inspection: ``channel_axis`` index in the squeezed
    shape, or ``None`` with a user-facing ``refusal``.
    """

    channel_axis: int | None
    refusal: str | None = None


_AXIS_MEANING = {
    "Z": "z-slices",
    "T": "time points",
    "Q": "planes along an unlabelled page axis",
    "I": "planes along an unlabelled page axis",
}


def shape_words(shape: tuple[int, ...]) -> str:
    """Format an array shape (rows, cols last) in width-by-height prose (e.g. ``"512 by
    256 pixels"`` or ``"3 by 4 planes of 16 by 16 pixels"``).
    """

    sizes = tuple(int(size) for size in shape)
    if len(sizes) < 2:
        return f"{' by '.join(str(size) for size in sizes) or 'no'} values in a row"
    height, width = sizes[-2], sizes[-1]
    plane = f"{width} by {height} pixels"
    if len(sizes) == 2:
        return plane
    return f"{' by '.join(str(size) for size in sizes[:-2])} planes of {plane}"


def squeeze_series_layout(
    shape: tuple[int, ...], axes: str | None
) -> tuple[tuple[int, ...], str]:
    """Drop length-1 axes from ``(shape, axes)``, padding missing axis labels with
    ``"?"``.
    """

    axes_text = str(axes or "")
    sizes = tuple(int(size) for size in shape)
    keep = tuple(index for index, size in enumerate(sizes) if size != 1)
    squeezed_axes = "".join(
        axes_text[index] if index < len(axes_text) else "?" for index in keep
    )
    return tuple(sizes[index] for index in keep), squeezed_axes


def packed_channel_layout(
    shape: tuple[int, ...], axes: str | None, *, name: str = "this TIFF"
) -> PackedChannelLayout:
    """Determine the channel axis from singleton-squeezed ``(shape, axes)``, or return a
    user-facing refusal. Accepts only >=3D layouts with one ``C`` or ``S`` axis and
    all remaining axes spatial ``Y``/``X``. It refuses single planes, missing axis
    labels, multiple ``C``/``S`` axes, or extra ``Z``/``T``/unlabelled page axes.
    """

    sizes = tuple(int(size) for size in shape)
    axes_text = str(axes or "").upper()
    if len(sizes) < 3:
        return PackedChannelLayout(
            None,
            f"{name} holds a single image plane, so there are no packed "
            "channels to split.",
        )
    if len(axes_text) != len(sizes):
        return PackedChannelLayout(
            None,
            f"{name} holds {shape_words(sizes)}, but its metadata does not "
            "say what every axis is, so the role of its planes is unknown.",
        )
    channel_axes = [i for i, a in enumerate(axes_text) if a in "CS"]
    extra = [
        (a, sizes[i]) for i, a in enumerate(axes_text) if a not in "CSYX"
    ]
    if len(channel_axes) == 1 and not extra:
        return PackedChannelLayout(channel_axes[0])
    scaffold_hint = (
        "To use the planes as channels, name one marker per plane with "
        "ciliascope sample scaffold --channels followed by the markers, or "
        "re-save the file with a channel axis (an OME-TIFF with axes CYX, or "
        "an ImageJ hyperstack with its channels set); a file of several "
        "z-slices or time points needs one file per field first."
    )
    if extra:
        described = " and ".join(
            f"{n} {_AXIS_MEANING.get(a, 'planes along an unnamed axis')}"
            for a, n in extra
        )
        if channel_axes:
            reason = (
                f"{name} declares a channel axis but also {described}, so its "
                "planes cannot be told apart as the channels of one field of "
                "view."
            )
        else:
            reason = (
                f"{name} holds {described} and no channel axis, so its planes "
                "could be channels, z-slices or time points, and the file does "
                "not say which."
            )
    else:
        reason = (
            f"{name} declares more than one channel or colour-sample axis, so "
            "which one holds the channels is ambiguous."
        )
    return PackedChannelLayout(None, f"{reason} {scaffold_hint}")


def live_plane_indices(channel_first: np.ndarray) -> tuple[int, ...]:
    """Return source-plane indexes that contain any signal."""

    return tuple(
        index
        for index in range(channel_first.shape[0])
        if bool(channel_first[index].any())
    )


def kept_plane_indices(
    channel_first: np.ndarray, *, colour_overlay: bool
) -> tuple[int, ...]:
    """Return all plane indices for raw channel stacks (preserving all-zero channels) or
    only non-zero ``live_plane_indices`` for ``colour_overlay=True``.
    """

    if colour_overlay:
        return live_plane_indices(channel_first)
    return tuple(range(int(channel_first.shape[0])))


def read_packed_channel_first(source_path: Path) -> np.ndarray:
    """Read the primary TIFF series with its channel axis moved to axis 0 without
    reading calibration metadata.
    """

    return read_packed_planes(source_path).channel_first


def read_packed_planes(source_path: Path) -> PackedPlanes:
    """Read the primary TIFF series channel-first and detect ``colour_overlay`` (``S``
    axis with RGB photometric) without reading calibration metadata.

    Raises ``InputRefusal`` if the series lacks an unambiguous packed-channel layout
    or its planes are not 2D.
    """

    with tifffile.TiffFile(str(source_path)) as tif:
        series = tif.series[0]
        array = np.asarray(series.asarray())
        axes = str(series.axes)
        photometric_rgb = (
            tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB
        )
    squeezed_shape, squeezed_axes = squeeze_series_layout(array.shape, axes)
    array = np.squeeze(array)
    layout = packed_channel_layout(
        squeezed_shape, squeezed_axes, name=source_path.name
    )
    channel_axis = layout.channel_axis
    if channel_axis is None:
        raise InputRefusal(layout.refusal)
    channel_first = np.moveaxis(array, channel_axis, 0)
    _require_two_dimensional_planes(source_path, channel_first.shape[1:])
    colour_overlay = squeezed_axes[channel_axis].upper() == "S" and photometric_rgb
    return PackedPlanes(channel_first=channel_first, colour_overlay=colour_overlay)


def read_packed_image(path: str | Path) -> PackedImage:
    """Read channel-first planes, live indices and calibration in µm/px. Missing or
    conflicting calibration gives None. Malformed metadata raises a parsing error and
    invalid layouts raise InputRefusal.
    """

    source_path = Path(path)
    planes = read_packed_planes(source_path)
    calibration = resolved_file_calibration((source_path,), channel_conventions=None)
    return PackedImage(
        path=source_path,
        channel_first=planes.channel_first,
        live_plane_indices=live_plane_indices(planes.channel_first),
        calibration=calibration,
        colour_overlay=planes.colour_overlay,
    )


def read_image_plane(source: ImagePlaneSource) -> np.ndarray:
    """Read the 2D image named by ``source`` (squeezed whole file or indexed packed
    plane), raising ``InputRefusal`` on non-2D planes, invalid layout, or
    out-of-range index.
    """

    if source.plane_index is None:
        image = np.squeeze(np.asarray(tifffile.imread(source.path)))
        _require_two_dimensional_planes(source.path, image.shape)
        return image

    channel_first = read_packed_channel_first(source.path)
    if source.plane_index >= int(channel_first.shape[0]):
        raise InputRefusal(
            _plane_out_of_range(source, int(channel_first.shape[0]))
        )
    plane = np.asarray(channel_first[source.plane_index])
    _require_two_dimensional_planes(source.path, plane.shape)
    return plane


def image_plane_facts(source: ImagePlaneSource) -> tuple[tuple[int, ...], np.dtype]:
    """Return ``(plane_shape, dtype)`` for ``source`` from TIFF headers without decoding
    pixels. Raises ``InputRefusal`` on the same layout/index/2D violations as
    :func:`read_image_plane`.
    """

    with tifffile.TiffFile(str(source.path)) as tif:
        series = tif.series[0]
        if source.plane_index is None:
            shape = tuple(int(size) for size in series.shape if int(size) != 1)
            _require_two_dimensional_planes(source.path, shape)
            return shape, np.dtype(series.dtype)
        shape, axes = squeeze_series_layout(series.shape, series.axes)
        dtype = np.dtype(series.dtype)

    layout = packed_channel_layout(shape, axes, name=source.path.name)
    channel_axis = layout.channel_axis
    if channel_axis is None:
        raise InputRefusal(layout.refusal)
    channel_count = shape[channel_axis]
    if source.plane_index >= channel_count:
        raise InputRefusal(_plane_out_of_range(source, int(channel_count)))
    plane_shape = tuple(size for index, size in enumerate(shape) if index != channel_axis)
    _require_two_dimensional_planes(source.path, plane_shape)
    return plane_shape, dtype


def _plane_out_of_range(source: ImagePlaneSource, plane_count: int) -> str:
    """Format an out-of-range 0-based plane index refusal message naming ``plane_count``
    and ``0..plane_count-1``.
    """

    return (
        f"Plane {source.plane_index} was asked of {source.path.name}, which "
        f"has {plane_count} planes, numbered 0 to {plane_count - 1}."
    )


def _require_two_dimensional_planes(path: Path, plane_shape: tuple[int, ...]) -> None:
    if len(plane_shape) != 2:
        raise InputRefusal(
            f"{path.name} is not a two-dimensional image once its channel is "
            f"chosen, because it holds {shape_words(plane_shape)}, and "
            "CiliaSCOPE reads one plane per channel."
        )


__all__ = [
    "ImagePlaneSource",
    "PackedChannelLayout",
    "PackedImage",
    "PackedPlanes",
    "image_plane_facts",
    "kept_plane_indices",
    "live_plane_indices",
    "packed_channel_layout",
    "read_image_plane",
    "read_packed_channel_first",
    "read_packed_image",
    "read_packed_planes",
    "shape_words",
    "squeeze_series_layout",
]
