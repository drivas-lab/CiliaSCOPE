"""What the dock does about an object label in disconnected pieces.

One object is one connected piece. A label in several pieces is given a
label per piece in three ways, and the dock treats the three alike:

* the Split fragments action of the Masks tab, for a label drawn that way
  outside an edit session;
* a working copy restored;
* an image opened again from its stored package.

In each, the records of the split objects are held to one rule
(:meth:`MaskEventCoordinator.hold_records_to_split`), a person is told
which reviewed records that cleared, and the masks are stored, so the
working copy and the folder hold the labels the canvas shows. The Split
fragments action is a hand edit and is stored as one; a split made on
reading is a mechanical correction and is stored without flagging the
image edited by a person.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ciliascope.instance_edit.normalize import SplitRecord, multi_component_label_ids
from ciliascope.instance_edit.piece_sentences import (
    SPLIT_FRAGMENTS_WAITS_FOR_EDIT,
    cleared_records_sentence,
    equally_near_pieces_sentence,
    relinked_parents_sentence,
    separate_labels_sentence,
)
from ciliascope_napari.shared.overlays.object_projection_ui import (
    nucleus_projection_is_read_only,
)

class DisconnectedPiecesCoordinator:
    """Split disconnected pieces on request and store a split made on reading."""

    def __init__(
        self,
        *,
        state: Any,
        loader_section: Any,
        mask_coordinator: Any,
        instance_edit_section: Any,
        activate_cilium_target: Callable[[], None],
        store_split: Callable[[], None],
        current_field_id: Callable[[], str | None],
        show_masks_note: Callable[[str, frozenset[int], str], None],
        set_status: Callable[[str], None],
        defer: Callable[[Callable[[], None]], None],
        edit_is_open: Callable[[], bool] = lambda: False,
    ) -> None:
        self._state = state
        self._loader_section = loader_section
        self._mask_coordinator = mask_coordinator
        self._instance_edit_section = instance_edit_section
        self._activate_cilium_target = activate_cilium_target
        self._store_split = store_split
        self._current_field_id = current_field_id
        self._show_masks_note = show_masks_note
        self._set_status = set_status
        self._defer = defer
        self._edit_is_open = edit_is_open
        # The folder image whose masks were split on reading and handed to
        # the save path, until the folder has written them.
        self._field_awaiting_write: str | None = None

    # -- the Masks tab action -------------------------------------------------

    def pieces_of_target(self) -> tuple[str, tuple[tuple[int, int], ...]]:
        """The mask the Masks tab notice and its Split fragments act on, and
        ``(label, piece count)`` for each of its labels in disconnected pieces.

        While Nucleus is the target and a nucleus is in pieces, that is the
        nucleus mask; otherwise it is the cilium mask, whatever the target.
        The notice names one mask at a time, so it holds one line.
        """

        if self._state.active_annotate_target == "nucleus":
            nuclei = self._disconnected_nucleus_pieces()
            if nuclei:
                return "nucleus", nuclei
        return "cilium", tuple(self._mask_coordinator.disconnected_cilium_pieces())

    def _disconnected_nucleus_pieces(self) -> tuple[tuple[int, int], ...]:
        """``(label, piece count)`` for each nucleus label in disconnected pieces.

        A nucleus with its own object mask is left out, as a cilium with one
        is, because another object drawn across it can hide its middle in
        the label image. Nothing is reported while the nucleus mask is a
        read-only projection of object masks, which Split fragments cannot
        change.
        """

        layer = self._state.target_mask_layer("nucleus")
        if layer is None or nucleus_projection_is_read_only(self._state):
            return ()
        return multi_component_label_ids(
            np.asarray(layer.data),
            protected_ids=self._state.object_mask_ids("nucleus"),
            known_label_ids=self._state.nucleus_label_ids(),
        )

    def split_fragments(self) -> None:
        """Give each disconnected piece on the mask the notice names a label of its own.

        The mask is the one :meth:`pieces_of_target` names: the nucleus mask
        while Nucleus is the target and a nucleus is in pieces, the cilium
        mask otherwise. For the cilium mask with another target active the
        action makes Cilium the target, and says so with its outcome. The
        edit is undoable and is stored like any other mask edit. When it
        moved or cleared reviewed records the Masks tab says which; when
        nothing could be split the footer says why.

        Nothing is done while an edit session is open. Splitting then would
        take the canvas from the session, which ends it and loses what was
        drawn in it. The Masks tab does not offer the action during an
        edit; this holds for any other caller.
        """

        if self._edit_is_open():
            self._set_status(SPLIT_FRAGMENTS_WAITS_FOR_EDIT)
            return
        if self.pieces_of_target()[0] == "nucleus":
            self._split_nucleus_fragments()
            return
        # The action works on the cilium mask, so it makes Cilium the target.
        # Moving away from another chosen target (Nucleus) is said with the
        # outcome; with no target chosen yet there is nothing to move from.
        previous_target = self._state.active_annotate_target
        target_switched = previous_target not in (None, "cilium")
        if previous_target != "cilium":
            self._activate_cilium_target()
        changes: list[Any] = []
        splits = self._instance_edit_section.split_disconnected_fragments(
            after_apply=lambda records: changes.append(
                self._mask_coordinator.hold_records_to_split({"cilium": records})
            )
        )
        if not splits:
            # The Target toggle shows the switch to Cilium; it is not said.
            self._set_status(self._instance_edit_section.status_label.text())
            return
        cleared = (
            cleared_records_sentence(changes[0].cleared_links, changes[0].cleared_basal)
            if changes
            else ""
        )
        if cleared or target_switched:
            # Said in the Masks tab, where it stays until acknowledged: the
            # footer line of the save that follows would replace it within
            # the second.
            parts = [separate_labels_sentence({"cilium": splits})]
            if cleared:
                parts.append(cleared)
            self._show_masks_note(
                " ".join(parts),
                frozenset(int(record.source_id) for record in splits),
                "cilium",
            )

    def _split_nucleus_fragments(self) -> None:
        """Split the nucleus mask's labels in pieces, and say where their links went.

        A parent link to a split nucleus goes to the piece its cilium is
        nearest, and is cleared when two pieces are equally near
        (:meth:`MaskEventCoordinator.hold_records_to_split`).
        """

        changes: list[Any] = []
        splits = self._instance_edit_section.split_disconnected_fragments(
            after_apply=lambda records: changes.append(
                self._mask_coordinator.hold_records_to_split({"nucleus": records})
            )
        )
        if not splits:
            self._set_status(self._instance_edit_section.status_label.text())
            return
        said = (
            " ".join(
                sentence
                for sentence in (
                    relinked_parents_sentence(changes[0].relinked),
                    equally_near_pieces_sentence(changes[0].cleared_links_equally_near),
                    cleared_records_sentence(
                        changes[0].cleared_links, changes[0].cleared_basal
                    ),
                )
                if sentence
            )
            if changes
            else ""
        )
        if said:
            # Said in the Masks tab, where it stays until acknowledged: the
            # footer line of the save that follows would replace it within
            # the second.
            self._show_masks_note(
                f"{separate_labels_sentence({'nucleus': splits})} {said}",
                frozenset(int(record.source_id) for record in splits),
                "nucleus",
            )

    # -- a split made while reading a stored copy -------------------------------

    def on_load_time_splits(
        self, splits_by_target: Mapping[str, tuple[SplitRecord, ...]]
    ) -> None:
        """Hold the records to a split made on reading, and store the masks.

        Reading a stored copy changes nothing on disk, so until the masks
        are stored again the folder and the working copy hold the label in
        pieces and the command line refuses to measure the image. The work
        is put off until the load that reported the split has returned: a
        folder image is put on the canvas with folder writes held back, and
        a write asked for inside that would be dropped.
        """

        source_paths = tuple(self._state.identity.source_paths or ())
        splits = {target: tuple(records) for target, records in splits_by_target.items()}

        def store() -> None:
            if tuple(self._state.identity.source_paths or ()) != source_paths:
                return
            if not self._loader_section.mask_component_split_awaits_saving():
                return
            changes = self._mask_coordinator.hold_records_to_split(splits)
            self._loader_section.note_mask_component_split_record_changes(
                changes.cleared_links,
                changes.cleared_basal,
                relinked=changes.relinked,
                equally_near=changes.cleared_links_equally_near,
            )
            self._field_awaiting_write = self._current_field_id()
            # Nobody corrected the image: the stored label was in pieces and
            # is given a label per piece. It is stored without flagging the
            # image edited by a person, so a folder run may still refine it.
            self._store_split()

        self._defer(store)

    def on_folder_write_succeeded(self, sample_id: str) -> None:
        """Say the masks were saved, once the folder has written the split image.

        Called for every image the folder writes. The sentence gains its
        saved clause only for the image that was split on reading, only
        after that image's own write, and only while the sentence is up; a
        refused write is reported where every refused write is, and leaves
        the sentence as it stands.
        """

        if self._field_awaiting_write is None or sample_id != self._field_awaiting_write:
            return
        self._field_awaiting_write = None
        if self._current_field_id() != sample_id:
            return
        self._loader_section.mark_mask_component_split_saved()
