"""How a model's status reads in the dock.

One sentence saying what the status means for the masks the model finds,
shown in the model picker's tooltip; the picker row itself shows only the
model's name. The status values themselves are the model-profile
contract's; only their wording lives here.
"""

from __future__ import annotations

from collections.abc import Mapping

MODEL_STATUS_SENTENCES: Mapping[str, str] = {
    "annotation_assist_only": (
        "It is a drawing aid: its masks are a starting point for drawing by "
        "hand, not for measurement."
    ),
    "local_only": "It was trained on this computer or in this lab and is not published.",
    "comparison_only": "It is kept as a baseline for comparison with other models.",
    "paper_candidate": "It is a candidate for the published model, still under evaluation.",
    "methods_paper_default": "It is the published default model.",
}


def model_status_sentence(status: str) -> str:
    """One sentence saying what a model's status means for the masks it finds."""

    return MODEL_STATUS_SENTENCES.get(
        status, f"Its status is {status.replace('_', ' ')}."
    )
