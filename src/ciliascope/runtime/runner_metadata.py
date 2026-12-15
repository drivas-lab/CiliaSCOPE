"""Validation of the source-model and device provenance a runner reports."""

from __future__ import annotations

from ciliascope.contracts.provenance import is_placeholder_provenance_text

_RUNNER_METADATA_EXTRA_PLACEHOLDERS = frozenset({
    "unused",
    "placeholder",
    "todo",
    "device not reported",
})
"""Device-label and source-model stand-ins specific to inference runners.

These lie outside the general provenance vocabulary in
:data:`ciliascope.contracts.provenance.PLACEHOLDER_PROVENANCE_VALUES` (a runner
that reports ``"device not reported"`` or a scaffolding source model left as
``"todo"``), so the runner check layers them on top of the shared predicate
rather than duplicating the whole set."""


def is_placeholder_text(value: str) -> bool:
    """True if *value* is a recognized placeholder token.

    Combines the shared provenance vocabulary (``"unknown"``, ``"n/a"``,
    ``"not applicable"``, and the rest) with the runner-specific stand-ins in
    :data:`_RUNNER_METADATA_EXTRA_PLACEHOLDERS`.
    """
    if is_placeholder_provenance_text(value):
        return True
    return value.casefold().strip() in _RUNNER_METADATA_EXTRA_PLACEHOLDERS


def runner_device_label(runner: object) -> str:
    """Extract and validate the device label from a runner object.

    Raises ValueError if the label is missing, empty, or a placeholder.
    """
    label = getattr(runner, "device_label", None)
    if label is None or not str(label).strip():
        raise ValueError("runner must report a non-empty device_label")
    label_text = str(label).strip()
    if is_placeholder_text(label_text):
        raise ValueError("runner device_label must not be a placeholder")
    return label_text


def runner_source_model_id(runner: object) -> str:
    """Extract and validate the source model ID from a runner object.

    Raises ValueError if the ID is missing, empty, or a placeholder.
    """
    source_model_id = getattr(runner, "source_model_id", None)
    if not isinstance(source_model_id, str) or not source_model_id.strip():
        raise ValueError("runner must report a non-empty source_model_id")
    source_text = source_model_id.strip()
    if is_placeholder_text(source_text):
        raise ValueError("runner source_model_id must not be a placeholder")
    return source_text
