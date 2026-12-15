"""Shared per-role channel-display helpers.

The three biological channel roles (nucleus, cilium, basal body) bind to
canonical fluorophore marker ids, and the per-role display colour and
contrast-percentile defaults persist under those marker ids in
``UserPreferences``. The Settings "Channel display" group reads and writes
them through this module, under the same marker-keyed preferences the
sample loader applies when it displays a channel.

Resolution of a marker id to a concrete colour or percentile pair, and
the OKLab palette derivation, stay in their existing homes
(``visual_tokens.resolve_channel_marker_colormaps`` and the
``UserPreferences.resolved_channel_marker_*`` helpers). This module only
names the role bindings, renders the swatch, and writes the preference
keys; it adds no colour maths of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ciliascope.knowledge.channels.roles import marker_id_for_role
from ciliascope_napari.shared.chrome import visual_tokens as tokens

if TYPE_CHECKING:
    from ciliascope.preferences.preferences_model import UserPreferences

PreferenceReader = Callable[[], "UserPreferences"]
PreferenceUpdater = Callable[..., "UserPreferences"]

# Ordered (role_id, display label) for the three role rows. The labels
# match the loader's role-axis order so the two surfaces read alike.
CHANNEL_DISPLAY_ROLES: tuple[tuple[str, str], ...] = (
    ("nucleus", "Nucleus"),
    ("cilium", "Cilium"),
    ("pericentrin", "Basal body"),
)


def channel_display_role_markers() -> tuple[tuple[str, str, str], ...]:
    """Return ``(role_id, label, marker_id)`` for every bound role row."""
    rows: list[tuple[str, str, str]] = []
    for role_id, label in CHANNEL_DISPLAY_ROLES:
        marker_id = marker_id_for_role(role_id)
        if marker_id:
            rows.append((role_id, label, marker_id))
    return tuple(rows)


def channel_swatch_qss(rgb: tuple[float, float, float]) -> str:
    """Background-and-border QSS for a colour swatch button."""
    r, g, b = (int(round(max(0.0, min(1.0, c)) * 255)) for c in rgb)
    return (
        "QPushButton {"
        f" background-color: rgb({r}, {g}, {b});"
        f" border: 1px solid {tokens.channel_swatch_border_qss};"
        " padding: 0px;"
        " min-width: 18px;"
        " min-height: 18px;"
        "}"
    )


def resolved_marker_color(
    marker_id: str,
    *,
    load_preferences: PreferenceReader,
) -> tuple[float, float, float] | None:
    """Resolved display colour for ``marker_id`` (override or library default)."""
    return load_preferences().resolved_channel_marker_colors(
        (marker_id,)
    ).get(marker_id)


def has_color_override(
    marker_id: str,
    *,
    load_preferences: PreferenceReader,
) -> bool:
    """Whether the user has set an explicit colour override for ``marker_id``."""
    return marker_id in load_preferences().channel_marker_colors_dict()


def resolved_marker_contrast_percentiles(
    marker_id: str,
    *,
    load_preferences: PreferenceReader,
) -> tuple[float, float]:
    """Resolved (low, high) contrast percentile pair for ``marker_id``."""
    return load_preferences().resolved_channel_marker_contrast_percentiles(
        (marker_id,)
    ).get(marker_id, (1.0, 99.0))


def set_marker_color(
    marker_id: str,
    rgb: tuple[float, float, float],
    *,
    load_preferences: PreferenceReader,
    update_preferences: PreferenceUpdater,
) -> None:
    """Persist an explicit colour override for ``marker_id``.

    ``update_preferences`` is the session preference store's updater, so
    the write emits ``channel_marker_defaults_changed``, which the sample
    loader turns into a live re-apply onto the layer holding the marker.
    No layer is touched here.
    """
    overrides = load_preferences().channel_marker_colors_dict()
    overrides[marker_id] = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    update_preferences(
        channel_marker_colors=tuple(overrides.items()),
    )


def revert_marker_color(
    marker_id: str,
    *,
    load_preferences: PreferenceReader,
    update_preferences: PreferenceUpdater,
) -> None:
    """Remove an explicit colour override, restoring the library default."""
    overrides = load_preferences().channel_marker_colors_dict()
    if marker_id not in overrides:
        return
    del overrides[marker_id]
    update_preferences(
        channel_marker_colors=tuple(overrides.items()),
    )


def set_marker_contrast_percentiles(
    marker_id: str,
    low: float,
    high: float,
    *,
    load_preferences: PreferenceReader,
    update_preferences: PreferenceUpdater,
) -> None:
    """Persist a (low, high) contrast-percentile override for ``marker_id``."""
    overrides = load_preferences().channel_marker_contrast_percentiles_dict()
    overrides[marker_id] = (float(low), float(high))
    update_preferences(
        channel_marker_contrast_percentiles=tuple(overrides.items()),
    )
