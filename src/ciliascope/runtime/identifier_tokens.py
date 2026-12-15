"""Sanitize arbitrary text into a safe identifier token.

The supervised harness and the persistent inference worker both derive
filesystem paths and systemd unit names from caller-supplied identifiers
(a runner id, a run name, a model key). Both must reduce that text to the
characters those names allow. This single definition governs that
reduction; callers apply their own fallback when nothing survives,
because the harness wants a ``run`` placeholder while the worker prefers
a per-field default (``default`` for a missing model key).
"""

from __future__ import annotations


def safe_token(value: str) -> str:
    """Reduce ``value`` to alphanumerics, hyphen, and underscore.

    Every other character becomes a hyphen, and leading or trailing
    hyphens and underscores are stripped. The result may be empty when no
    permitted character survives; the caller decides the fallback.
    """

    token = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in value)
    return token.strip("-_")
