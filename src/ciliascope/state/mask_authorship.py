"""Attribute masks to the annotator who last changed them.

Unchanged masks from a working copy retain their recorded annotator.
Attribution affects annotator-disjoint training splits, which rely on
linking the masks to the correct person.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from ciliascope.hashing import hash_sample_array

# How the caller records where an annotator name came from (the working
# snapshot's identity source); kept and handed back as it was given.
Origin = TypeVar("Origin")


def _masks_digest(masks: Sequence[np.ndarray | None]) -> tuple[str | None, ...]:
    return tuple(None if mask is None else hash_sample_array(np.asarray(mask)) for mask in masks)


@dataclass(frozen=True)
class RecordedAnnotator(Generic[Origin]):
    """Resolved annotator name and its provenance origin for a save."""

    name: str | None
    origin: Origin | None


@dataclass
class MaskAuthorship(Generic[Origin]):
    """The annotator a restored working copy's masks keep until they are changed.

    The masks are tied to the image they belong to (its source
    fingerprint), so the name never follows the person to another image.
    """

    _annotator: str | None = None
    _origin: Origin | None = None
    _image: str | None = None
    _digest: tuple[str | None, ...] | None = None

    def keep_from_restore(
        self,
        annotator: str | None,
        origin: Origin | None,
        *,
        image: str | None,
        masks: Sequence[np.ndarray | None],
    ) -> None:
        """Retain restored ``annotator``, ``origin``, ``image`` fingerprint, and mask
        digests. Clears retained attribution if ``annotator`` is blank or ``image``
        is missing.
        """

        name = (annotator or "").strip()
        if not name or not image:
            self.clear()
            return
        self._annotator = name
        self._origin = origin
        self._image = image
        self._digest = _masks_digest(masks)

    def clear(self) -> None:
        """Forget restored attribution and its associated mask digests."""
        self._annotator = None
        self._origin = None
        self._image = None
        self._digest = None

    def recorded(
        self,
        dock_annotator: str | None,
        dock_origin: Origin | None,
        *,
        image: str | None,
        masks: Sequence[np.ndarray | None],
    ) -> RecordedAnnotator[Origin]:
        """Keep the restored annotator while image and mask digests match. The first
        mismatch permanently returns attribution to the current annotator, even after
        undo.
        """

        if self._annotator is not None and (
            image != self._image or _masks_digest(masks) != self._digest
        ):
            self.clear()
        if self._annotator is None:
            return RecordedAnnotator(dock_annotator, dock_origin if dock_annotator else None)
        return RecordedAnnotator(self._annotator, self._origin)


__all__ = ["MaskAuthorship", "RecordedAnnotator"]
