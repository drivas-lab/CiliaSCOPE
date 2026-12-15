"""Default display appearance for each fluorescence marker.

A channel's marker id selects its colour (the bright endpoint of the napari
lookup table the marker library names), its display gamma and its contrast-clip
percentiles. Annotator overrides from the preferences file replace those
defaults, clamped so a stale or corrupt preference cannot produce a degenerate
display. These values are read by the preferences model and by the plugin's
canvas and overlay code, and they carry no napari or Qt dependency.
"""

from __future__ import annotations

from ciliascope.knowledge.markers import MarkerLibrary, bundled_marker_library

# Characteristic RGB endpoints for the four bundled napari LUTs the
# marker library reaches for via ``default_lut_id``. The triplets are
# the bright endpoints of napari's built-in colormaps of the same
# name; overlay contrast picks text and border colours against these,
# and the per-channel colormap factory anchors its black-to-colour
# ramp on them. ``gray`` is the documented fallback for ``unknown-
# stain`` and for marker_ids the merged library does not carry: a
# light grey reads visibly against napari's dark canvas without
# implying a specific stain identity.
_LUT_RGB_ENDPOINTS: dict[str, tuple[float, float, float]] = {
    "blue": (0.0, 0.0, 1.0),
    "green": (0.0, 1.0, 0.0),
    "red": (1.0, 0.0, 0.0),
    "gray": (0.7, 0.7, 0.7),
}

# Saturated LUT endpoints supplied to the achromatic contrast derivation
# (``overlay_contrast``) as the high-saturation worst cases. The
# derivation reads this triple statically so the WCAG-grounded threshold
# is stable across cohort-added markers; a cohort marker whose endpoint
# exits the sRGB-saturation envelope these three cover would only relax
# the contrast requirement, not tighten it.
contrast_derivation_default_channel_rgbs: tuple[
    tuple[float, float, float], ...
] = (
    _LUT_RGB_ENDPOINTS["blue"],
    _LUT_RGB_ENDPOINTS["red"],
    _LUT_RGB_ENDPOINTS["green"],
)

# Display-pipeline fallback values for any marker the library does not
# carry an explicit ``default_contrast_bounds`` for. Gamma stays at
# napari's identity (1.0) so the no-override path never surprises an
# annotator with an unfamiliar imaging protocol; contrast falls back
# to a tight (1, 99) clip which preserves filled-distribution signal
# (DAPI, ARL13B) and only over-clips on sparse-puncta channels
# (pericentrin), at which point the library entry's own
# ``default_contrast_bounds`` overrides the fallback.
_DEFAULT_FALLBACK_GAMMA: float = 1.0
_DEFAULT_FALLBACK_CONTRAST_PERCENTILES: tuple[float, float] = (1.0, 99.0)

# Documented gray fallback for ``unknown-stain`` and for marker_ids
# the merged library does not carry. Public so call sites and tests
# can reference the same string without re-deriving it.
UNKNOWN_MARKER_LUT_ID: str = "gray"
UNKNOWN_MARKER_RGB: tuple[float, float, float] = _LUT_RGB_ENDPOINTS["gray"]


def _clamp_unit(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _normalise_rgb(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return (_clamp_unit(rgb[0]), _clamp_unit(rgb[1]), _clamp_unit(rgb[2]))


def lut_rgb_for_marker(
    marker_id: str, library: MarkerLibrary | None = None
) -> tuple[float, float, float]:
    """Return the characteristic sRGB endpoint for a marker's default LUT.

    Looks up the marker library entry's ``default_lut_id`` and maps it
    onto an sRGB triplet via :data:`_LUT_RGB_ENDPOINTS`. Marker_ids the
    library does not carry, or library entries whose ``default_lut_id``
    is not one of the bundled napari LUTs, fall back to
    :data:`UNKNOWN_MARKER_RGB` so the channel still renders visibly.
    """

    resolved_library = library if library is not None else bundled_marker_library()
    entry = resolved_library.get(marker_id)
    if entry is None:
        return UNKNOWN_MARKER_RGB
    return _LUT_RGB_ENDPOINTS.get(entry.default_lut_id, UNKNOWN_MARKER_RGB)


def lut_id_for_marker(
    marker_id: str, library: MarkerLibrary | None = None
) -> str:
    """Return the napari LUT name the marker library declares, or the
    gray fallback when the marker is absent from the library.
    """

    resolved_library = library if library is not None else bundled_marker_library()
    entry = resolved_library.get(marker_id)
    if entry is None:
        return UNKNOWN_MARKER_LUT_ID
    return entry.default_lut_id


def resolve_channel_marker_colors(
    marker_ids: tuple[str, ...],
    overrides: dict[str, tuple[float, float, float]] | None = None,
    *,
    library: MarkerLibrary | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Return the per-marker characteristic sRGB triplets after overrides.

    The contrast helpers in :mod:`overlays.overlay_contrast` need the
    rendered colour of each channel so they can pick text and border
    colours that read against it. Defaults come from the marker
    library's ``default_lut_id``; overrides replace the LUT endpoint
    with the annotator's chosen colour. Marker_ids absent from the
    library fall back to :data:`UNKNOWN_MARKER_RGB`.
    """

    resolved_library = library if library is not None else bundled_marker_library()
    resolved: dict[str, tuple[float, float, float]] = {}
    for marker_id in marker_ids:
        override = (overrides or {}).get(marker_id)
        if override is not None:
            resolved[marker_id] = _normalise_rgb(override)
        else:
            resolved[marker_id] = lut_rgb_for_marker(marker_id, resolved_library)
    return resolved


# Bounds for the gamma override. Below 0.1 the display is effectively
# binary; above 5.0 the entire image collapses to near-black for any
# non-trivial intensity. The bounds match the range napari's layer
# controls expose and are wide enough to cover any imaging protocol's
# legitimate tuning.
GAMMA_MIN: float = 0.1
GAMMA_MAX: float = 5.0


def _clamp_gamma(value: float) -> float:
    if not (value == value):  # NaN check
        return 1.0
    if value < GAMMA_MIN:
        return GAMMA_MIN
    if value > GAMMA_MAX:
        return GAMMA_MAX
    return float(value)


def resolve_channel_marker_gamma(
    marker_ids: tuple[str, ...],
    overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """Return the per-marker display gamma after overrides.

    The marker library does not currently carry a per-marker gamma
    default, so the no-override path returns
    :data:`_DEFAULT_FALLBACK_GAMMA` (1.0, napari's identity transform)
    for every marker. Overrides are clamped into
    [:data:`GAMMA_MIN`, :data:`GAMMA_MAX`] so a stale or corrupt
    preference value cannot push napari into a degenerate display
    state.
    """

    resolved: dict[str, float] = {
        marker_id: _DEFAULT_FALLBACK_GAMMA for marker_id in marker_ids
    }
    if not overrides:
        return resolved
    for marker_id, gamma in overrides.items():
        if marker_id not in resolved:
            continue
        resolved[marker_id] = _clamp_gamma(float(gamma))
    return resolved


def _normalise_percentile_pair(
    pair: tuple[float, float],
) -> tuple[float, float]:
    lo = float(pair[0])
    hi = float(pair[1])
    if lo < 0.0:
        lo = 0.0
    if hi > 100.0:
        hi = 100.0
    if hi <= lo:
        # A degenerate pair would collapse the display range; fall back
        # to the project default rather than letting the preference file
        # silently disable the percentile clip.
        return _DEFAULT_FALLBACK_CONTRAST_PERCENTILES
    return (lo, hi)


def resolve_channel_marker_contrast_percentiles(
    marker_ids: tuple[str, ...],
    overrides: dict[str, tuple[float, float]] | None = None,
    *,
    library: MarkerLibrary | None = None,
) -> dict[str, tuple[float, float]]:
    """Return the per-marker contrast-clip percentile pair after overrides.

    Defaults come from the marker library entry's
    ``default_contrast_bounds`` when present; markers whose library
    entry carries ``None`` (the v0.1.x baseline for every bundled
    marker) and markers absent from the library fall back to
    :data:`_DEFAULT_FALLBACK_CONTRAST_PERCENTILES` ``(1.0, 99.0)``,
    a tight clip that preserves filled-distribution signal without
    silently disabling the percentile stretch.

    Overrides are clamped to [0, 100] and reject inverted or
    degenerate pairs by falling back to the project default; the
    goal is that any preference value the user dials in either clips
    reasonably or falls back, never produces a NaN or empty display
    range.
    """

    resolved_library = library if library is not None else bundled_marker_library()
    resolved: dict[str, tuple[float, float]] = {}
    for marker_id in marker_ids:
        entry = resolved_library.get(marker_id)
        if entry is not None and entry.default_contrast_bounds is not None:
            resolved[marker_id] = entry.default_contrast_bounds
        else:
            resolved[marker_id] = _DEFAULT_FALLBACK_CONTRAST_PERCENTILES
    if not overrides:
        return resolved
    for marker_id, pair in overrides.items():
        if marker_id not in resolved:
            continue
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            continue
        resolved[marker_id] = _normalise_percentile_pair(tuple(pair))
    return resolved
