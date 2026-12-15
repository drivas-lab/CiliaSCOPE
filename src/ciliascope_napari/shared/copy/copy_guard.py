"""Length guard for hint/banner copy: two sentences, then disclosure.

The status vocabulary allows a state word and an actionable noun, not an
essay. Components that render free-form reasons clamp through this guard;
when copy is cut, the component puts the full text in its tooltip so
nothing is lost; it just stops being a wall.
"""

from __future__ import annotations

import re

# Abbreviations that end with a period mid-sentence must not count as a
# sentence boundary; each lookbehind is fixed-width as the regex engine
# requires.
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bet al\.)\s+")
MAX_SENTENCES = 2
MAX_CHARS = 220


def _clamp_chars(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_CHARS:
        return text, False
    cut = text[:MAX_CHARS].rsplit(" ", 1)[0].rstrip()
    return f"{cut}…", True


def guard_brief(text: str) -> tuple[str, bool]:
    """Return (display_text, was_truncated)."""

    sentences = _SENTENCE_END.split(text.strip())
    if len(sentences) > MAX_SENTENCES:
        kept = " ".join(sentences[:MAX_SENTENCES])
        # Two kept sentences can still exceed the character budget.
        clamped, _ = _clamp_chars(kept)
        return f"{clamped} …" if clamped == kept else clamped, True
    return _clamp_chars(text)
