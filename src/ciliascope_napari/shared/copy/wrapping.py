"""Let long locations wrap in a narrow label."""

from __future__ import annotations

import re

# Written as a code point so that no invisible character sits in this file.
_ZERO_WIDTH_SPACE = chr(0x200B)
# The longest word left as it is. The dock at its narrowest (360 px) gives a
# banner's text about 305 px, which holds some forty characters of the
# application font at body size: thirty characters of a name in ordinary
# mixed letters and digits take 225 to 270 px.
_LONGEST_WORD = 30
# Inside a longer word, the longest run of characters left without a place to
# wrap at. The widest letters of the font (capital W and M) take 11.3 px
# each, so twenty-four of them are 272 px and fit the 305 px too.
_LONGEST_RUN = 24
_WORDS_AND_GAPS = re.compile(r"(\s+)")
# Characters a location is cut after wherever they occur: the separators of
# its folders, and the hyphens and underscores inside a name.
_WRAP_AFTER = "\\/-_"


def _with_places_to_wrap(word: str, longest_run: int) -> str:
    pieces: list[str] = []
    run = 0
    for character in word:
        if character == _ZERO_WIDTH_SPACE:
            # A place to wrap the word already has: kept, and not doubled.
            if pieces and pieces[-1] != _ZERO_WIDTH_SPACE:
                pieces.append(character)
            run = 0
            continue
        # A separator that ends the run is kept on the line with its name.
        if run >= longest_run and character not in _WRAP_AFTER:
            pieces.append(_ZERO_WIDTH_SPACE)
            run = 0
        pieces.append(character)
        run += 1
        if character in _WRAP_AFTER:
            pieces.append(_ZERO_WIDTH_SPACE)
            run = 0
    return "".join(pieces)


def breakable(text: str, *, longest_run: int | None = None) -> str:
    """``text`` with places to wrap at inside a long file location.

    A label wraps only between words, and after a hyphen only when a letter
    follows it: between a hyphen and a digit, at a dot and at an underscore
    it does not wrap. A file location is one word, and the names the
    application gives its own folders are dates, counters and digests joined
    by hyphens and dots, so in the narrow dock a location would run past the
    label's edge and be cut there. Every word of more than thirty characters
    gets a zero-width space after each ``\\``, ``/``, ``-`` and ``_``, and
    one more wherever twenty-four characters still follow one another without
    a place to wrap at (a long folder name, a digest). Shorter words, a short
    relative location among them, are left exactly as they are.

    Those two lengths fit a label as wide as the dock. A label that has only
    part of the dock's width (a page beside the sidebar) passes
    ``longest_run``, the number of the font's widest letters its width holds:
    every word longer than that is given the places to wrap, and no run in
    it is left longer.

    Nothing that is read changes, and places to wrap that ``text`` already
    carries are kept, so a text may pass through here twice. The result is
    for display in a label only; a location copied from it would carry the
    invisible spaces, so it is not used for text a person can select, for a
    tooltip or for a log.
    """
    if longest_run is None:
        longest_word, longest_run = _LONGEST_WORD, _LONGEST_RUN
    else:
        longest_word = longest_run
    return "".join(
        _with_places_to_wrap(part, longest_run)
        if len(part.replace(_ZERO_WIDTH_SPACE, "")) > longest_word
        else part
        for part in _WORDS_AND_GAPS.split(text)
    )


__all__ = ["breakable"]
