"""Turn a headless sample read into napari image layers.

The core loaders return a :class:`ciliascope.io.source.loaders.SampleRead` (a
channel-first pixel stack, per-channel layer names, markers, calibration).
This module is the plugin's side of that boundary: it adds one image layer per
channel to the viewer, applies the display state (additive blending, one-shot
auto-contrast, per-marker gamma, colormap and contrast percentiles), and
returns the layer-bearing :class:`LoadedSample` the load surface works with.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ciliascope.contracts.channels import SampleChannels
from ciliascope.errors import CiliaScopeError
from ciliascope.io.calibration.pixel_size_calibration import PixelSizeCalibration
from ciliascope.io.source.loaders import SampleRead, logical_channel_layer_paths


@dataclass
class LoadedSample:
    """A sample on the canvas: its image layers plus the metadata it was read with.

    ``calibration`` is ``None`` when the files state no pixel size, when
    their sources disagree, and when their pixel-size metadata cannot be
    read; the Load images tab then asks for a value before the image is
    finalized or measured. ``pixel_size_unavailable`` says why in the last
    case, as the read of the files found it
    (:attr:`ciliascope.io.source.loaders.SampleRead.pixel_size_unavailable`),
    and is ``None`` otherwise.

    ``channels`` records, per channel, the marker the loader believes is in
    that channel and how that belief was determined: ``inferred`` (read from a
    filename or metadata convention), ``cohort_manifest`` (a cohort-level
    binding declaration), or ``user_confirmed`` (an annotator's explicit pick).

    ``source_plane_indices`` names the file plane behind each channel and
    ``source_plane_count`` the planes the file holds, for a sample split from
    one multi-plane file. ``overlay_derived`` is True only when that file is a
    rendered RGB overlay, whose empty colour planes were dropped; a raw
    channel stack keeps every plane. All three keep their defaults on a
    one-file-per-channel load.

    ``cilium_model_channel`` is the channel a person named as the one the
    cilium model reads, as recorded for the image, its folder, or the
    remembered plane map of its packed file; ``None`` when none is named.

    ``channel_names`` is the name the file's own metadata gives each channel
    (an OME-TIFF's channel names), ``None`` where it gives none and for a
    file kind that names no channels.
    """

    image_layer: object  # the first image layer, for single-channel callers
    image_layers: tuple[object, ...]  # every image layer, in channel order
    calibration: PixelSizeCalibration | None
    source_paths: tuple[Path, ...]
    sample_id_suggestion: str
    channels: SampleChannels
    channel_layer_paths: tuple[Path, ...] | None = None
    overlay_derived: bool = False
    source_plane_indices: tuple[int, ...] | None = None
    source_plane_count: int | None = None
    cilium_model_channel: int | None = None
    channel_names: tuple[str | None, ...] | None = None
    pixel_size_unavailable: CiliaScopeError | None = None

    def __post_init__(self) -> None:
        if self.channel_layer_paths is None:
            self.channel_layer_paths = logical_channel_layer_paths(
                tuple(self.source_paths),
                image_layer_count=len(tuple(self.image_layers)),
                source_plane_indices=self.source_plane_indices,
            )


def add_sample_layers(
    viewer: Any,
    read: SampleRead,
    *,
    marker_colormaps: Mapping[str, str | object] | None = None,
    marker_gamma: Mapping[str, float] | None = None,
    marker_contrast_percentiles: Mapping[str, tuple[float, float]] | None = None,
) -> LoadedSample:
    """Add one image layer per channel of ``read`` and style each by its marker."""

    result = viewer.add_image(
        read.channel_stack,
        channel_axis=0,
        name=list(read.layer_names),
    )
    image_layers = tuple(result) if isinstance(result, (list, tuple)) else (result,)
    apply_contrast_and_colormap(
        image_layers,
        [read.channel_stack[index] for index in range(read.channel_count)],
        channel_marker_ids=read.display_marker_ids,
        marker_colormaps=marker_colormaps,
        marker_gamma=marker_gamma,
        marker_contrast_percentiles=marker_contrast_percentiles,
    )
    return LoadedSample(
        image_layer=image_layers[0],
        image_layers=image_layers,
        calibration=read.calibration,
        source_paths=read.source_paths,
        sample_id_suggestion=read.sample_id_suggestion,
        channels=read.channels,
        channel_layer_paths=read.channel_layer_paths,
        overlay_derived=read.overlay_derived,
        source_plane_indices=read.source_plane_indices,
        source_plane_count=read.source_plane_count,
        channel_names=read.channel_names,
        pixel_size_unavailable=read.pixel_size_unavailable,
    )


def compute_contrast_limits(
    arr: np.ndarray,
    *,
    lo_percentile: float = 1.0,
    hi_percentile: float = 99.0,
) -> tuple[float, float]:
    """Percentile-clipped contrast limits for a single-channel image array.

    Default pair (1, 99) is biology-agnostic: rejects the handful of
    saturated pixels (hot pixels, autofluorescent debris) that would
    otherwise compress the visible range and bury the dim cilium-tip
    signal length and curvature measurements depend on. Sparse-puncta
    channels (pericentrin) want a more aggressive low end like (50,
    99.9); the loader passes role-specific percentiles in from user
    preferences. Uses ``nanpercentile`` so NaN-bearing arrays do not
    silently yield NaN limits. Returns finite limits even for blank
    or constant-value channels.
    """
    lo = float(np.nanpercentile(arr, lo_percentile))
    hi = float(np.nanpercentile(arr, hi_percentile))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)


def _apply_auto_contrast_once(layer: Any, arr: np.ndarray) -> None:
    reset = getattr(layer, "reset_contrast_limits", None)
    if callable(reset):
        try:
            reset()
        except TypeError:
            reset(None)
        return
    layer.contrast_limits = compute_contrast_limits(arr)


def apply_contrast_and_colormap(
    image_layers: Sequence[Any],
    arrays: Sequence[np.ndarray],
    channel_marker_ids: Sequence[str | None] | None = None,
    marker_colormaps: Mapping[str, str | object] | None = None,
    marker_gamma: Mapping[str, float] | None = None,
    marker_contrast_percentiles: Mapping[str, tuple[float, float]] | None = None,
) -> None:
    """Set additive blending, one-shot auto-contrast, gamma, and colormaps.

    Initial display limits use napari's public ``reset_contrast_limits``
    primitive where available, matching the layer-controls "once"
    action. The slider range stays at the data min/max so the annotator
    can inspect the full channel range after the initial reset. When
    a caller passes explicit marker percentile preferences, those
    preferences are applied after the reset so the displayed channel
    controls and layer state agree.

    Gamma is napari's per-layer display power-law; values below 1
    lift the dim tail (useful for log-distributed signal like cilium
    intensity where the dim tip carries measurement information).

    Per-marker display overrides are applied only when the caller passes
    resolved marker-keyed mappings.
    """
    marker_ids: tuple[str | None, ...] = tuple(channel_marker_ids or ())
    for i, (layer, arr) in enumerate(zip(image_layers, arrays)):
        layer.blending = "additive"
        data_lo = float(np.nanmin(arr))
        data_hi = float(np.nanmax(arr))
        if data_hi <= data_lo:
            data_hi = data_lo + 1.0
        layer.contrast_limits_range = (data_lo, data_hi)

        marker_id = marker_ids[i] if marker_ids and i < len(marker_ids) else None

        _apply_auto_contrast_once(layer, arr)
        if marker_id and marker_contrast_percentiles is not None:
            pair = marker_contrast_percentiles.get(marker_id)
            if pair is not None:
                layer.contrast_limits = compute_contrast_limits(
                    arr,
                    lo_percentile=float(pair[0]),
                    hi_percentile=float(pair[1]),
                )

        if marker_id and marker_gamma is not None:
            gamma = marker_gamma.get(marker_id)
            if gamma is not None and hasattr(layer, "gamma"):
                layer.gamma = float(gamma)

        if marker_id and marker_colormaps is not None:
            cmap = marker_colormaps.get(marker_id)
            if cmap is not None:
                layer.colormap = cmap


__all__ = [
    "LoadedSample",
    "add_sample_layers",
    "apply_contrast_and_colormap",
    "compute_contrast_limits",
]
