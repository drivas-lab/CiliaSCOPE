"""Non-raising update probes for the napari UI.

The launch banner and the Settings control must never raise into the Qt event
loop, so these wrappers turn every :class:`UpdateError` into a quiet ``None``
(for the banner, which simply hides) or an actionable reason string (for the
Settings control, which shows the user what to do: check the connection). ``resolve_status`` is the single seam that both the UI
probes and the ``ciliascope-update`` CLI share.
"""
from __future__ import annotations

import logging

import ciliascope
from ciliascope.distribution import dist_repo
from ciliascope.distribution.update.release_check import (
    UpdateError,
    UpdateStatus,
    compute_update_status,
    latest_release_tag,
)

_log = logging.getLogger(__name__)


def resolve_status() -> UpdateStatus:
    """Read the installed version and compare it to the release repo's latest.

    Raises an :class:`UpdateError` subclass when the release cannot be reached.
    """
    installed = ciliascope.__version__
    tag = latest_release_tag(dist_repo())
    return compute_update_status(installed=installed, latest_tag=tag)


def probe_update_status() -> UpdateStatus | None:
    """Return the update status, or ``None`` on any failure (banner-safe).

    The launch banner hides on both a failed probe and an up-to-date install,
    so every outcome is logged: a silent no-op in the field would otherwise
    leave no trace to tell an unreachable server apart
    from a genuinely current install.
    """
    try:
        status = resolve_status()
    except UpdateError as exc:
        _log.warning("Update check could not complete: %s", exc)
        return None
    if status.available:
        _log.info("Update available: %s (installed %s).", status.latest, status.current)
    else:
        _log.info(
            "No update: installed %s, latest %s.", status.current, status.latest
        )
    return status


def probe_status_or_reason() -> tuple[UpdateStatus | None, str | None]:
    """Return ``(status, None)`` on success or ``(None, reason)`` on failure.

    The reason is the actionable, user-facing message from the underlying
    :class:`UpdateError`, suitable to show directly in the Settings control.
    """
    try:
        return resolve_status(), None
    except UpdateError as exc:
        return None, str(exc)


__all__ = ["resolve_status", "probe_update_status", "probe_status_or_reason"]
