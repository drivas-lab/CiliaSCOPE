"""How a run's end reads in the dock: the one set of words for every run surface.

A run the user asked to stop reads "stopped by you", never "failed"; a run
that ended on an error reads "failed", with its reason, never "stopped".
"stopped" alone is left for a run that ended before every image was reached
when nothing recorded why.
"""

from __future__ import annotations

STOPPED_BY_YOU = "stopped by you"

# The run record's terminal status, as a person says how the run ended.
RUN_END_WORDS: dict[str, str] = {
    "complete": "finished",
    "partial": "partly finished",
    "failed": "failed",
    "cancelled": STOPPED_BY_YOU,
    "stopped": "stopped",
}


def run_end_word(status: str) -> str:
    """The words for a run's terminal status; an unknown status is shown as written."""

    return RUN_END_WORDS.get(status, status)
