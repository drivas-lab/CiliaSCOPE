"""Active-voice disabled-control hint helpers."""

from __future__ import annotations


def active_voice_hint(action: str, blocker: str) -> str:
    """Return an imperative hint when a blocker names a prerequisite.

    ``action`` is the disabled control's operation in infinitive form,
    for example ``"find nuclei"``. ``blocker`` is the existing gate
    message. Messages that do not use the project's prerequisite
    wording are returned unchanged.
    """

    cleaned_action = _clean_fragment(action)
    original = blocker.strip()
    cleaned_blocker = _clean_fragment(blocker)
    if not cleaned_action or not cleaned_blocker:
        return original

    lowered = cleaned_blocker.lower()
    for marker in (" first before ", " before "):
        index = lowered.find(marker)
        if index < 0:
            continue
        prerequisite = _drop_trailing_first(cleaned_blocker[:index])
        if not prerequisite:
            return original
        return f"{prerequisite} to {cleaned_action}."

    if lowered.endswith(" first"):
        prerequisite = _drop_trailing_first(cleaned_blocker)
        if not prerequisite or ";" in prerequisite:
            return original
        return f"{prerequisite} to {cleaned_action}."

    return original


def _clean_fragment(text: str) -> str:
    return " ".join(text.strip().rstrip(".!?").split())


def _drop_trailing_first(text: str) -> str:
    cleaned = _clean_fragment(text)
    if cleaned.lower().endswith(" first"):
        return cleaned[:-6].rstrip()
    return cleaned
