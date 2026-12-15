"""Active channel naming conventions and exact-name lookup shared by the plugin and CLI.

Lists non-disabled built-in conventions followed by user-defined conventions stored
in ``~/.ciliascope/annotator.yaml``.
"""

from __future__ import annotations

from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.source.channel_conventions import (
    ChannelConvention,
    builtin_conventions,
    convention_identity_key,
    convention_label,
)
from ciliascope.preferences.preferences_model import UserPreferences


def convention_identity_keys(convention: ChannelConvention) -> set[str]:
    """The collision keys of a convention's name and label."""

    return {
        convention_identity_key(value)
        for value in (convention.name, convention_label(convention))
        if value.strip()
    }


def active_channel_conventions(prefs: UserPreferences) -> list[ChannelConvention]:
    """Return active built-in conventions followed by user-defined ones, excluding
    disabled built-ins and later entries whose folded name or label collides with an
    earlier convention.
    """

    active: list[ChannelConvention] = []
    active_keys: set[str] = set()
    for convention in builtin_conventions():
        if convention.name in prefs.disabled_builtin_conventions:
            continue
        keys = convention_identity_keys(convention)
        if active_keys & keys:
            continue
        active.append(convention)
        active_keys.update(keys)
    for user_conv in prefs.channel_conventions:
        if user_conv.builtin:
            continue
        keys = convention_identity_keys(user_conv)
        if active_keys & keys:
            continue
        active.append(user_conv)
        active_keys.update(keys)
    return active


def active_channel_convention_named(
    name: str, prefs: UserPreferences | None = None
) -> ChannelConvention:
    """Return the active convention with internal ``name``, loading saved preferences if
    ``prefs`` is omitted. Raises ``CiliaScopeError`` on corrupt preferences or
    unknown ``name`` (listing valid names).
    """

    if prefs is None:
        from ciliascope.preferences.preferences_io import (
            PreferencesCorruptedError,
            load_user_preferences,
        )

        try:
            prefs = load_user_preferences()
        except PreferencesCorruptedError as err:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
                message=(
                    f"channel convention {name!r} cannot be looked up: the "
                    f"saved preferences that hold user-defined conventions "
                    f"cannot be read. {err}"
                ),
                context={"kind": "channel_convention", "value": name},
            ) from err
    conventions = active_channel_conventions(prefs)
    for convention in conventions:
        if convention.name == name:
            return convention
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.INVALID_REGISTRY_ENTRY,
        message=(
            f"unknown channel convention {name!r}; the conventions on offer "
            f"are {sorted(c.name for c in conventions)}"
        ),
        context={"kind": "channel_convention", "value": name},
    )


__all__ = [
    "active_channel_convention_named",
    "active_channel_conventions",
    "convention_identity_keys",
]
