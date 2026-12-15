"""Shared user-facing copy for unusable annotator identities. Acceptance is defined in
:func:`ciliascope.contracts.provenance.is_unacceptable_annotator_identity`. This
module only formats the rejection text.
"""

from __future__ import annotations

from ciliascope.contracts.provenance import (
    is_placeholder_provenance_text,
    is_unacceptable_annotator_identity,
)

_PLACEHOLDER_PROBLEM = (
    "Annotator name looks like a placeholder; enter your real name in Settings."
)
_TOO_SHORT_PROBLEM = (
    "Annotator name is too short; enter your full name in Settings."
)


def annotator_identity_problem(annotator: str) -> str | None:
    """Return the user-facing rejection sentence for an unacceptable annotator name
    (distinguishing placeholder text from too-short names), or ``None`` when accepted
    by ``is_unacceptable_annotator_identity``.
    """

    if not is_unacceptable_annotator_identity(annotator):
        return None
    if is_placeholder_provenance_text(annotator):
        return _PLACEHOLDER_PROBLEM
    return _TOO_SHORT_PROBLEM


def annotator_identity_instruction(action: str) -> str:
    """Tooltip-shaped instruction for a control blocked on annotator identity."""

    return f"Enter your real name in Settings before {action}."
