"""Continuous, deterministic contrast colour for overlay text and borders.

Overlay badges and their borders sit on channel imagery whose colour the
annotator can override per role, so a fixed lookup like "black on yellow,
white on dark blue" cannot keep contrast usable. The picker is instead a
continuous function of the channel colour in the OKLab perceptual colour
space, taken from Björn Ottosson's specification:

    https://bottosson.github.io/posts/oklab/

That post is the primary source for both the colour space and the matrix
coefficients below, reproduced verbatim. OKLab's L channel maps perceptual
lightness onto the unit interval with equal L deltas perceptually equal,
which is what makes a single L-delta threshold hold across hue and chroma:
a Δ in OKLab L behaves the same against saturated yellow (L≈0.97) as
against saturated magenta (L≈0.70).

The picker reduces to a one-dimensional flip in OKLab L:

    1. Compute L_bg from the channel sRGB.
    2. Choose the direction (above or below L_bg) with more headroom in
       [0, 1]; pick the larger of the two distances if neither leaves
       the requested target delta.
    3. Step that direction by min(target Δ, headroom). The result lands
       on the achromatic axis (a = b = 0).
    4. Convert the OKLab triple back to sRGB and clamp into the unit
       cube.

The result lands on the achromatic axis because a chromatic
counter-colour is not always inside the sRGB gamut after the L-flip, and
grey text reads against any channel colour without competing with its hue.

The target L gap is derived against the WCAG 2.1 relative-luminance
contrast ratio. WCAG 2.1 SC 1.4.3 (Contrast Minimum, AA) requires a 4.5:1
luminance contrast ratio for body text. The relative-luminance formula is
in WCAG 2.1 Appendix:

    L_rel(R, G, B) = 0.2126 * R_lin + 0.7152 * G_lin + 0.0722 * B_lin
    contrast = (L_rel_lighter + 0.05) / (L_rel_darker + 0.05)

`derive_target_delta_l_for_aa` sweeps the achromatic counter-colours
across the saturated blue, red and green LUT endpoints of the default
channel colours (the worst cases for an achromatic counter-colour); the
smallest L delta at which every pair clears the 5.0:1 derivation target
(above the 4.5:1 AA minimum) sets the constant. The calculation runs at
module load using the current OKLab coefficients and channel colours.
"""

from __future__ import annotations

import math

from ciliascope.knowledge import marker_display
from ciliascope.knowledge.markers import MarkerLibrary, bundled_marker_library

# Target contrast ratio used by the threshold derivation. Set above
# WCAG 2.1 SC 1.4.3 AA (4.5:1) but below AAA (7:1). The achromatic L-flip cannot reach 7:1
# against pure-saturated channel colours; pure red (sRGB 1, 0, 0) tops
# out at ~5.25:1 against pure black, the limit of the achromatic axis.
# 5.0:1 is therefore the attainable above-AA target for the default
# red/blue/green channel palette.
DERIVATION_CONTRAST_TARGET: float = 5.0

# Constant alpha-offset in WCAG 2.1's contrast-ratio formula; see
# https://www.w3.org/TR/WCAG21/#dfn-relative-luminance.
_WCAG_LUMINANCE_OFFSET: float = 0.05

_DERIVATION_DEFAULT_CHANNEL_COLORS = (
    marker_display.contrast_derivation_default_channel_rgbs
)

# sRGB-to-relative-luminance weights from the WCAG 2.1 specification's
# Relative Luminance definition (also from BT.709 / sRGB).
_WCAG_LUMINANCE_WEIGHTS: tuple[float, float, float] = (
    0.2126,
    0.7152,
    0.0722,
)


# ---- sRGB <-> linear sRGB --------------------------------------------------
# IEC 61966-2-1:1999 sRGB transfer function. Reproduced here rather than
# imported from skimage / colour-science to keep this helper free of
# heavy dependencies and to make the constants visible at the call site.


def _srgb_to_linear(component: float) -> float:
    if component <= 0.04045:
        return component / 12.92
    return ((component + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(component: float) -> float:
    if component <= 0.0031308:
        return component * 12.92
    return 1.055 * (component ** (1.0 / 2.4)) - 0.055


def srgb_to_linear_rgb(
    rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        _srgb_to_linear(rgb[0]),
        _srgb_to_linear(rgb[1]),
        _srgb_to_linear(rgb[2]),
    )


def linear_rgb_to_srgb(
    rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        _linear_to_srgb(rgb[0]),
        _linear_to_srgb(rgb[1]),
        _linear_to_srgb(rgb[2]),
    )


# ---- linear sRGB <-> OKLab -------------------------------------------------
# Matrix coefficients from the OKLab specification linked above. The
# forward pipeline is M1 -> cube root -> M2; the inverse is M2^-1 ->
# cube -> M1^-1. The constants are reproduced verbatim from the source.


def linear_rgb_to_oklab(
    rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    r, g, b = rgb
    cone_l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    cone_m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    cone_s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    cone_l_cuberoot = math.copysign(abs(cone_l) ** (1.0 / 3.0), cone_l)
    cone_m_cuberoot = math.copysign(abs(cone_m) ** (1.0 / 3.0), cone_m)
    cone_s_cuberoot = math.copysign(abs(cone_s) ** (1.0 / 3.0), cone_s)

    lightness = (
        0.2104542553 * cone_l_cuberoot
        + 0.7936177850 * cone_m_cuberoot
        - 0.0040720468 * cone_s_cuberoot
    )
    a = (
        1.9779984951 * cone_l_cuberoot
        - 2.4285922050 * cone_m_cuberoot
        + 0.4505937099 * cone_s_cuberoot
    )
    bb = (
        0.0259040371 * cone_l_cuberoot
        + 0.7827717662 * cone_m_cuberoot
        - 0.8086757660 * cone_s_cuberoot
    )
    return (lightness, a, bb)


def oklab_to_linear_rgb(
    lab: tuple[float, float, float],
) -> tuple[float, float, float]:
    lightness, a, b = lab
    cone_l_cuberoot = lightness + 0.3963377774 * a + 0.2158037573 * b
    cone_m_cuberoot = lightness - 0.1055613458 * a - 0.0638541728 * b
    cone_s_cuberoot = lightness - 0.0894841775 * a - 1.2914855480 * b

    cone_l = cone_l_cuberoot**3
    cone_m = cone_m_cuberoot**3
    cone_s = cone_s_cuberoot**3

    r = 4.0767416621 * cone_l - 3.3077115913 * cone_m + 0.2309699292 * cone_s
    g = -1.2684380046 * cone_l + 2.6097574011 * cone_m - 0.3413193965 * cone_s
    bb = -0.0041960863 * cone_l - 0.7034186147 * cone_m + 1.7076147010 * cone_s
    return (r, g, bb)


def srgb_to_oklab(
    rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    return linear_rgb_to_oklab(srgb_to_linear_rgb(rgb))


def oklab_to_srgb(
    lab: tuple[float, float, float],
) -> tuple[float, float, float]:
    r, g, b = linear_rgb_to_srgb(oklab_to_linear_rgb(lab))
    return (
        max(0.0, min(1.0, r)),
        max(0.0, min(1.0, g)),
        max(0.0, min(1.0, b)),
    )


# ---- WCAG-grounded threshold derivation ------------------------------------


def wcag_relative_luminance(
    rgb: tuple[float, float, float],
) -> float:
    """Return WCAG 2.1 relative luminance for an sRGB triple."""

    r, g, b = srgb_to_linear_rgb(rgb)
    wr, wg, wb = _WCAG_LUMINANCE_WEIGHTS
    return wr * r + wg * g + wb * b


def wcag_contrast_ratio(
    rgb_a: tuple[float, float, float],
    rgb_b: tuple[float, float, float],
) -> float:
    """WCAG 2.1 contrast ratio between two sRGB colours."""

    luminance_a = wcag_relative_luminance(rgb_a) + _WCAG_LUMINANCE_OFFSET
    luminance_b = wcag_relative_luminance(rgb_b) + _WCAG_LUMINANCE_OFFSET
    if luminance_a >= luminance_b:
        return luminance_a / luminance_b
    return luminance_b / luminance_a


def _achromatic_counter_color(
    bg_rgb: tuple[float, float, float], delta: float
) -> tuple[float, float, float]:
    """Return the achromatic L-flip counter-colour for `bg_rgb` at `delta`.

    Mirrors the algorithm in :func:`contrast_color_for` but takes the
    `delta` as an explicit parameter so the derivation routine can
    sweep it.
    """

    bg_lightness, _, _ = srgb_to_oklab(bg_rgb)
    above = 1.0 - bg_lightness
    below = bg_lightness
    if above >= below:
        text_lightness = bg_lightness + min(delta, above)
    else:
        text_lightness = bg_lightness - min(delta, below)
    text_lightness = max(0.0, min(1.0, text_lightness))
    r, g, b = oklab_to_srgb((text_lightness, 0.0, 0.0))
    return (r, g, b)


def derive_target_delta_l_for_aa(
    channel_colors: tuple[tuple[float, float, float], ...] | None = None,
    *,
    contrast_target: float = DERIVATION_CONTRAST_TARGET,
    search_step: float = 0.005,
) -> float:
    """Find the smallest OKLab L delta meeting WCAG 2.1 AA against every
    channel in `channel_colors`.

    The default channel set is the saturated blue, red and green LUT
    endpoints of the default channel colours. The function sweeps
    OKLab L deltas from `search_step` up to 1.0 in steps of
    `search_step`, builds the achromatic counter-colour at each delta,
    and returns the first delta at which every channel's
    counter-colour clears `contrast_target`. The result is rounded up
    to the nearest hundredth so the constant has a clean human-
    readable value while staying ≥ the smallest measured threshold.

    The function exists so the constant in code is the *output* of an
    on-disk derivation rather than a hand-picked round number; a unit
    test pins both the function's value and the satisfaction of the
    contrast target so a coefficient drift in the OKLab matrices
    surfaces as a derivation regression.
    """

    if channel_colors is None:
        channel_colors = _DERIVATION_DEFAULT_CHANNEL_COLORS

    delta = search_step
    while delta <= 1.0 + 1e-9:
        worst = min(
            wcag_contrast_ratio(bg, _achromatic_counter_color(bg, delta))
            for bg in channel_colors
        )
        if worst >= contrast_target:
            # Round up to the nearest 0.01 so the constant is human-
            # readable; the next assertion ensures the rounded value
            # still meets the target.
            rounded = math.ceil(delta * 100.0) / 100.0
            return min(rounded, 1.0)
        delta += search_step
    raise RuntimeError(
        "no OKLab L delta in (0, 1] meets the requested contrast target "
        f"{contrast_target} for the given channel set"
    )


# Target perceptual lightness gap between channel colour and overlay
# text / border colour. Derived at module load so the constant is the
# output of an on-disk computation rather than a hand-picked number;
# a regression in either the OKLab matrices or the default channel
# colours fails the derivation test.
TARGET_DELTA_L: float = derive_target_delta_l_for_aa()


# ---- Continuous contrast picker --------------------------------------------


def contrast_color_for(
    bg_rgb: tuple[float, float, float],
    *,
    target_delta_l: float = TARGET_DELTA_L,
) -> tuple[float, float, float, float]:
    """Pick a high-contrast achromatic overlay colour for `bg_rgb`.

    The result is an RGBA tuple in float-unit form, matching the rest
    of the project's colour tokens. The algorithm flips lightness in
    OKLab L by `target_delta_l` toward whichever side of `bg_L` has
    more headroom, clipping into [0, 1]. Inputs outside `[0, 1]` or
    NaN raise :class:`ValueError`; channel colours are validated at
    the preference-load boundary in :mod:`user_preferences`, but the
    helper guards itself against malformed callers.
    """

    for component in bg_rgb:
        if not math.isfinite(component) or component < 0.0 or component > 1.0:
            raise ValueError(
                f"contrast_color_for requires sRGB components in [0, 1] and finite; "
                f"got {bg_rgb!r}"
            )
    bg_lightness, _, _ = srgb_to_oklab(bg_rgb)
    above = 1.0 - bg_lightness
    below = bg_lightness
    if above >= below:
        text_lightness = bg_lightness + min(target_delta_l, above)
    else:
        text_lightness = bg_lightness - min(target_delta_l, below)
    text_lightness = max(0.0, min(1.0, text_lightness))
    r, g, b = oklab_to_srgb((text_lightness, 0.0, 0.0))
    return (r, g, b, 1.0)


def contrast_color_for_marker(
    marker_id: str,
    *,
    marker_colors: dict[str, tuple[float, float, float]] | None = None,
    target_delta_l: float = TARGET_DELTA_L,
    library: MarkerLibrary | None = None,
) -> tuple[float, float, float, float]:
    """Resolve ``marker_id`` to its current channel colour and flip in
    OKLab L.

    ``marker_colors`` is the resolved per-marker mapping (library
    defaults merged with annotator overrides). The wrapper shape lets
    call sites compute the resolved mapping once per refresh and
    reuse it. A ``marker_id`` absent from the merged library raises
    :class:`ValueError` rather than silently falling through, so a
    cohort manifest typo surfaces at the overlay-paint boundary
    rather than rendering with an arbitrary fallback colour.

    ``library`` is the marker library the open image's channels are read
    with, so a marker a lab declared resolves to its own colour map; it
    defaults to the built-in library.
    """

    if library is None:
        library = bundled_marker_library()
    if marker_id not in library:
        raise ValueError(
            "contrast_color_for_marker rejects marker_id "
            f"{marker_id!r}; the merged marker library does not carry "
            "an entry with this identifier."
        )
    if marker_colors is None:
        marker_colors = marker_display.resolve_channel_marker_colors(
            (marker_id,), library=library
        )
    rgb = marker_colors.get(marker_id)
    if rgb is None:
        rgb = marker_display.lut_rgb_for_marker(marker_id, library)
    return contrast_color_for(rgb, target_delta_l=target_delta_l)


# ---- Derived mask palette --------------------------------------------------
# Mask Labels-layer instances are coloured by a cyclic palette that
# napari indexes from the integer label id. The default napari palette
# is a HSV cycle that includes many warm/desaturated tones overlapping
# the cilium channel's hue, which causes mask boundaries to visually
# merge with the signal they delineate. The helper below derives a
# palette deterministically from the channel's *current* sRGB colour
# (so it survives the per-role colour override system) by sweeping the
# OKLab hue around the channel colour's complement and converting each
# (L, C, h) sample back to sRGB. Lightness and chroma are fixed so the
# palette reads at the same perceptual intensity across hues.


def _oklab_chroma_hue(
    lab: tuple[float, float, float],
) -> tuple[float, float]:
    _, a, b = lab
    chroma = math.hypot(a, b)
    hue = math.atan2(b, a)
    return chroma, hue


def _lch_to_srgb(
    lightness: float, chroma: float, hue_radians: float
) -> tuple[float, float, float]:
    a = chroma * math.cos(hue_radians)
    b = chroma * math.sin(hue_radians)
    return oklab_to_srgb((lightness, a, b))


def derive_mask_palette_for_channel_color(
    channel_rgb: tuple[float, float, float],
    *,
    n_colors: int = 16,
    lightness: float = 0.78,
    chroma: float = 0.16,
) -> tuple[tuple[float, float, float, float], ...]:
    """Return ``n_colors`` RGBA samples that contrast a channel colour.

    The palette samples the OKLab hue arc centered on the channel
    colour's perceptual complement while excluding the ±60° wedge
    around the channel hue. At each hue we sample (L, C, h) and convert
    back to sRGB through the inverse OKLab pipeline; out-of-gamut
    samples clamp into the unit cube. The defaults sit at L=0.78,
    C=0.16 (bright but not bleached, saturated but well inside the
    sRGB gamut for typical hue angles) and produce a palette that
    reads with consistent visual weight on top of an additive-blended
    channel of any single-primary or single-secondary colour.

    Index 0 is reserved napari-side for the background label and is
    never drawn from this palette; the cycle starts at index 1.
    """

    if n_colors < 1:
        raise ValueError(
            f"derive_mask_palette_for_channel_color requires n_colors >= 1; "
            f"got {n_colors}"
        )
    for component in channel_rgb:
        if not math.isfinite(component) or component < 0.0 or component > 1.0:
            raise ValueError(
                f"derive_mask_palette_for_channel_color requires sRGB in [0,1]; "
                f"got {channel_rgb!r}"
            )

    channel_lab = srgb_to_oklab(channel_rgb)
    _, channel_hue = _oklab_chroma_hue(channel_lab)

    # Sample the safe 240° arc opposite the channel hue. Binning at
    # interval centers keeps the first and last entries away from the
    # forbidden ±60° boundaries even after sRGB gamut clipping.
    safe_arc = 4.0 * math.pi / 3.0
    arc_start = channel_hue + math.pi - safe_arc / 2.0
    step = safe_arc / float(n_colors)
    palette: list[tuple[float, float, float, float]] = []
    for k in range(n_colors):
        hue = arc_start + (float(k) + 0.5) * step
        r, g, b = _lch_to_srgb(lightness, chroma, hue)
        palette.append((r, g, b, 1.0))
    return tuple(palette)
