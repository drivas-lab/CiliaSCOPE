"""Readable model status without changing profile identity or eligibility.

A model picker shows each model by its name alone, so the name is what a
narrow dock keeps when it shortens the closed picker; the model's status,
its held-out check and why it cannot run here are its tooltip.
"""

from ciliascope.contracts.model_profiles import normalize_model_status
from ciliascope_napari.shared.copy.model_status import model_status_sentence


def profile_tooltip(
    display_name: str,
    model_status: str | None,
    unavailable_reasons: tuple[str, ...] = (),
    held_out_note: str | None = None,
) -> str:
    lines = [display_name]
    if model_status is not None:
        lines.append(model_status_sentence(normalize_model_status(model_status)))
    if held_out_note is not None:
        lines.append(f"Held-out check: {held_out_note}.")
    lines.extend(unavailable_reasons)
    return "\n".join(lines)
