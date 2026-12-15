"""Qt-free parent-review ID badge presentation state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.sample_package import (
    MACHINE_PARENT_ASSIGNMENT_SOURCES,
    ParentLink,
    is_accepted_parent_link,
    is_suggested_parent_absence,
)
from ciliascope_napari.shared.overlays import review_overlay_primitives as review_overlay

_LINK_ID_CILIUM_TEXT_OFFSET = (-14.0, -14.0)
_LINK_ID_NUCLEUS_TEXT_OFFSET = (14.0, 14.0)


@dataclass(frozen=True)
class LinkReviewIdOverlayProvider:
    """Qt-free parent-review ID overlay display state."""

    cilium_layer: object | None
    nucleus_layer: object | None
    cilium_ids: tuple[int, ...]
    nucleus_ids: set[int] | tuple[int, ...]
    parent_links: Mapping[int, ParentLink]
    marker_ids: tuple[str, str]
    cilium_centroids: Mapping[int, np.ndarray]
    nucleus_centroids: Mapping[int, np.ndarray]
    cilium_review_states: Mapping[int, str]
    marker_color_signature: tuple[tuple[str, tuple[object, ...]], ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "cilium_ids",
            tuple(int(value) for value in self.cilium_ids),
        )
        object.__setattr__(
            self,
            "nucleus_ids",
            tuple(sorted(int(value) for value in self.nucleus_ids)),
        )
        object.__setattr__(
            self,
            "parent_links",
            {int(cilium_id): link for cilium_id, link in self.parent_links.items()},
        )
        object.__setattr__(
            self,
            "cilium_centroids",
            {
                int(cilium_id): np.asarray(point)
                for cilium_id, point in self.cilium_centroids.items()
            },
        )
        object.__setattr__(
            self,
            "nucleus_centroids",
            {
                int(nucleus_id): np.asarray(point)
                for nucleus_id, point in self.nucleus_centroids.items()
            },
        )
        object.__setattr__(
            self,
            "cilium_review_states",
            {
                int(cilium_id): str(review_state)
                for cilium_id, review_state in self.cilium_review_states.items()
            },
        )

    def id_overlay_signature(self) -> tuple[object, ...]:
        return _id_overlay_signature(
            cilium_layer=self.cilium_layer,
            nucleus_layer=self.nucleus_layer,
            cilium_ids=self.cilium_ids,
            nucleus_ids=self.nucleus_ids,
            parent_links=self.parent_links,
            marker_ids=self.marker_ids,
            marker_color_signature=self.marker_color_signature,
        )

    def parent_review_display_map(self) -> dict[tuple[str, int], tuple[str, str]]:
        return _parent_review_display_map(
            cilium_centroids=self.cilium_centroids,
            nucleus_centroids=self.nucleus_centroids,
            parent_links=self.parent_links,
        )

    def overlay_points_labels_and_states(
        self,
    ) -> tuple[
        list[np.ndarray],
        list[str],
        list[str],
        list[str],
        list[str],
    ]:
        return _review_id_overlay_payload(
            cilium_centroids=self.cilium_centroids,
            nucleus_centroids=self.nucleus_centroids,
            display=self.parent_review_display_map(),
            cilium_review_states=self.cilium_review_states,
            parent_links=self.parent_links,
        )

    def review_handle_text(self, role: str, mask_id: int) -> str | None:
        return _review_handle_text(self.parent_review_display_map(), role, mask_id)

    def cilium_badge_treatment(self, cilium_id: int) -> str:
        return _cilium_badge_treatment(self.cilium_review_states[int(cilium_id)])

    def nucleus_badge_treatment(self, nucleus_id: int) -> str:
        return _nucleus_badge_treatment(int(nucleus_id), self.parent_links)


def _parent_link_signature(
    parent_links: Mapping[int, ParentLink],
) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (
            int(cilium_id),
            int(link.cilium_id),
            None if link.parent_nucleus_id is None else int(link.parent_nucleus_id),
            link.scope,
            link.assignment_source,
            link.predicted_confidence,
            link.parent_assignment_recipe_id,
            link.base_row_px,
            link.base_col_px,
            link.base_inference_hash,
        )
        for cilium_id, link in sorted(parent_links.items())
    )


def _id_overlay_signature(
    *,
    cilium_layer: object | None,
    nucleus_layer: object | None,
    cilium_ids: tuple[int, ...],
    nucleus_ids: set[int] | tuple[int, ...],
    parent_links: Mapping[int, ParentLink],
    marker_ids: tuple[str, str],
    marker_color_signature: tuple[tuple[str, tuple[object, ...]], ...],
) -> tuple[object, ...]:
    return (
        review_overlay.layer_data_identity(cilium_layer),
        review_overlay.layer_data_identity(nucleus_layer),
        tuple(int(value) for value in cilium_ids),
        tuple(sorted(int(value) for value in nucleus_ids)),
        _parent_link_signature(parent_links),
        marker_color_signature,
    )


def _parent_review_display_labels(
    cilium_ids: tuple[int, ...],
    nucleus_ids: tuple[int, ...],
    parent_links: Mapping[int, ParentLink],
) -> dict[tuple[str, int], tuple[str, str]]:
    """Per-instance badge text and review state for the Masks › Parent links overlay.

    Each badge carries the object's mask label id, so the canvas, Parent
    links and the mask tools name every cilium and nucleus by one number:
    ``C5`` is cilium 5 wherever it is mentioned, and its parent reads
    ``N2`` when that nucleus is mask label 2. Explicit orphan cilia and
    suggested orphans (the proximity rule's "no nucleus in range" record,
    a cascade model's no-parent claim) read ``OC{label}``; unreviewed or
    stale cilia, and cilia whose parent was withdrawn, read ``C{label}``;
    nuclei that are no cilium's parent read ``UN{label}``. A nucleus that
    is the parent of several cilia carries ``pending_link`` if any of
    those links is pending review.
    """
    display: dict[tuple[str, int], tuple[str, str]] = {}
    nucleus_id_set = {int(value) for value in nucleus_ids}
    paired_nucleus_states: dict[int, str] = {}

    for cilium_id in sorted(int(value) for value in cilium_ids):
        link = parent_links.get(cilium_id)
        if link is None:
            display[("cilium", cilium_id)] = (f"C{cilium_id}", "pending_link")
            continue
        if link.parent_nucleus_id is None:
            if is_accepted_parent_link(link):
                display[("cilium", cilium_id)] = (f"OC{cilium_id}", "orphan_cilium")
            elif is_suggested_parent_absence(link):
                display[("cilium", cilium_id)] = (f"OC{cilium_id}", "pending_link")
            else:
                display[("cilium", cilium_id)] = (f"C{cilium_id}", "pending_link")
            continue
        nucleus_id = int(link.parent_nucleus_id)
        if nucleus_id not in nucleus_id_set:
            display[("cilium", cilium_id)] = (f"C{cilium_id}", "stale_link")
            continue
        review_state = "reviewed_link" if is_accepted_parent_link(link) else "pending_link"
        existing = paired_nucleus_states.get(nucleus_id, "reviewed_link")
        if review_state == "pending_link" or existing == "pending_link":
            paired_nucleus_states[nucleus_id] = "pending_link"
        else:
            paired_nucleus_states[nucleus_id] = "reviewed_link"
        display[("cilium", cilium_id)] = (f"C{cilium_id}", review_state)

    for nucleus_id in sorted(int(value) for value in nucleus_ids):
        key = ("nucleus", nucleus_id)
        if nucleus_id in paired_nucleus_states:
            display[key] = (f"N{nucleus_id}", paired_nucleus_states[nucleus_id])
        else:
            display[key] = (f"UN{nucleus_id}", "unpaired_nucleus")

    return display


_HANDLE_ROLE_WORDS = (
    # Longest prefix first, so "OC" and "UN" are not read as "C" and "N".
    ("OC", "cilium"),
    ("UN", "nucleus"),
    ("C", "cilium"),
    ("N", "nucleus"),
)


def handle_in_words(handle: str) -> str:
    """Write a canvas badge handle the way the dock names objects.

    The canvas badges carry compact handles (``C7``, ``OC3``, ``N7``,
    ``UN4``). Dock text names the same object in words with the same
    number, its mask label id: ``cilium 7``, ``cilium 3``, ``nucleus 7``
    and ``nucleus 4``. Whether a cilium is an orphan or a nucleus is
    unpaired is said by the row's state, not by the name. Text that is
    not a handle is returned unchanged.
    """

    parts = str(handle).split("+")
    role: str | None = None
    numbers: list[str] = []
    for part in parts:
        for prefix, word in _HANDLE_ROLE_WORDS:
            number = part[len(prefix):]
            if part.startswith(prefix) and number.isdigit():
                if role is not None and role != word:
                    return str(handle)
                role = word
                numbers.append(number)
                break
        else:
            return str(handle)
    return f"{role} {'+'.join(numbers)}"


def _parent_review_display_map(
    *,
    cilium_centroids: Mapping[int, np.ndarray],
    nucleus_centroids: Mapping[int, np.ndarray],
    parent_links: Mapping[int, ParentLink],
) -> dict[tuple[str, int], tuple[str, str]]:
    return _parent_review_display_labels(
        tuple(cilium_centroids),
        tuple(nucleus_centroids),
        parent_links,
    )


def _review_handle_text(
    display: Mapping[tuple[str, int], tuple[str, str]],
    role: str,
    mask_id: int,
) -> str | None:
    entry = display.get((role, int(mask_id)))
    return None if entry is None else entry[0]


def _role_offset_badge_text_points(
    data: np.ndarray,
    roles: list[str],
) -> np.ndarray:
    points = np.asarray(data, dtype=np.float64).copy()
    if len(points) != len(roles):
        raise ValueError(
            "badge text offsets require one role per point; "
            f"got {len(roles)} roles for {len(points)} points"
        )
    for index, role in enumerate(roles):
        if role == "cilium":
            row_offset, col_offset = _LINK_ID_CILIUM_TEXT_OFFSET
        elif role == "nucleus":
            row_offset, col_offset = _LINK_ID_NUCLEUS_TEXT_OFFSET
        else:
            row_offset, col_offset = (0.0, 0.0)
        points[index, 0] += row_offset
        points[index, 1] += col_offset
    return points


def _review_id_overlay_payload(
    *,
    cilium_centroids: Mapping[int, np.ndarray],
    nucleus_centroids: Mapping[int, np.ndarray],
    display: Mapping[tuple[str, int], tuple[str, str]],
    cilium_review_states: Mapping[int, str],
    parent_links: Mapping[int, ParentLink],
) -> tuple[
    list[np.ndarray],
    list[str],
    list[str],
    list[str],
    list[str],
]:
    points: list[np.ndarray] = []
    labels: list[str] = []
    review_states: list[str] = []
    badge_treatments: list[str] = []
    roles: list[str] = []
    for cilium_id in sorted(cilium_centroids):
        label, review_state = display[("cilium", cilium_id)]
        points.append(cilium_centroids[cilium_id])
        labels.append(label)
        review_states.append(review_state)
        badge_treatments.append(
            _cilium_badge_treatment(cilium_review_states[int(cilium_id)])
        )
        roles.append("cilium")
    for nucleus_id in sorted(nucleus_centroids):
        label, review_state = display[("nucleus", nucleus_id)]
        points.append(nucleus_centroids[nucleus_id])
        labels.append(label)
        review_states.append(review_state)
        badge_treatments.append(_nucleus_badge_treatment(nucleus_id, parent_links))
        roles.append("nucleus")
    return points, labels, review_states, badge_treatments, roles


def _cilium_badge_treatment(link_review_state: str) -> str:
    if link_review_state == "suggested":
        return "hatched"
    return "filled"


def _nucleus_badge_treatment(
    nucleus_id: int,
    parent_links: Mapping[int, ParentLink],
) -> str:
    for link in parent_links.values():
        if link.parent_nucleus_id != int(nucleus_id):
            continue
        if (
            not is_accepted_parent_link(link)
            and link.assignment_source in MACHINE_PARENT_ASSIGNMENT_SOURCES
        ):
            return "hatched"
    return "filled"
