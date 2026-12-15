"""What the dock says about the workspace folder, wherever it says it.

The Load images tab asks for the workspace folder at the first launch and
Settings shows the folder afterwards; both describe it in the same words.
"""

from __future__ import annotations

WHAT_THE_WORKSPACE_HOLDS = "Where CiliaSCOPE keeps masks and results."
MOVING_IMAGES_BREAKS_THE_LINK = (
    "Your images stay where they are; moving them later unlinks their masks."
)
OPEN_IMAGES_REFUSAL = "Choose a workspace folder on the Load images tab before opening images."

__all__ = [
    "MOVING_IMAGES_BREAKS_THE_LINK",
    "OPEN_IMAGES_REFUSAL",
    "WHAT_THE_WORKSPACE_HOLDS",
]
