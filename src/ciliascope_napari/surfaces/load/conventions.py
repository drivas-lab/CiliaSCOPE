"""Channel convention behavior for the sample-loader section."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from qtpy.QtCore import QSignalBlocker

from ciliascope.contracts.mask_schemas import NUCLEUS_INSTANCE
from ciliascope.instance_edit.normalize import SplitRecord
from ciliascope.instance_edit.piece_sentences import (
    SEPARATE_LABELS_SAVED,
    cleared_records_sentence,
    equally_near_pieces_sentence,
    relinked_parents_sentence,
    separate_labels_sentence,
)
from ciliascope.io.source.channel_conventions import (
    MANUAL_ASSIGNMENT_CONVENTION_NAME,
    ChannelConvention,
    ChannelRule,
    builtin_conventions,
    convention_identity_key,
    convention_label,
    convention_marker_source,
    packaged_builtin_conventions,
    suggest_channel_roles_for_filenames,
)
from ciliascope.io.source.convention_detection import (
    groups_any_image,
    read_folder_conventions,
    survey_tree_under_pick,
)
from ciliascope.io.source.convention_preview import (
    guess_channel_parts,
    preview_convention,
    suggest_marker_for_part,
)
from ciliascope.io.source.folder_survey import (
    field_source_folder,
    folder_tiffs,
)
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope.preferences.preferences_model import UserPreferences
from ciliascope.preferences.active_conventions import (
    active_channel_conventions,
    convention_identity_keys,
)


@dataclass(frozen=True)
class _MaskComponentSplitSummary:
    """Banner-driving split bookkeeping for a load that carries no payload.

    The working-copy restore has no :class:`SamplePayload`, but it auto-splits
    multi-component projection-only labels exactly as a package load does. This
    carries the same fields the banner renderer reads off a payload so both
    surface through one widget and one sentence.
    """

    mask_splits: tuple[SplitRecord, ...] = ()
    companion_mask_splits: dict[str, tuple[SplitRecord, ...]] = field(default_factory=dict)
    dropped_parent_link_count: int = 0
    dropped_basal_body_record_count: int = 0


def _cilium_ids_missing_after_read(payload, attribute: str) -> frozenset[int]:
    """The cilia whose records of one kind the stored package holds and the read package lacks."""

    stored = getattr(payload, "stored_package", None)
    package = getattr(payload, "package", None)
    if stored is None or package is None:
        return frozenset()
    before = {int(record.cilium_id) for record in getattr(stored, attribute, ())}
    after = {int(record.cilium_id) for record in getattr(package, attribute, ())}
    return frozenset(before - after)


def _splits_by_target(payload) -> dict[str, tuple[SplitRecord, ...]]:
    """The split records of a load, by the kind of object each mask holds.

    The primary mask of a package holds cilia unless its schema is the
    nucleus-instance one; a restored working copy's primary mask is the
    cilium projection. Companion masks other than the nucleus mask hold
    predictions that are not edited, and are left out.
    """

    package = getattr(payload, "package", None)
    primary = (
        "nucleus"
        if getattr(package, "mask_schema", None) == NUCLEUS_INSTANCE.schema_id
        else "cilium"
    )
    by_target: dict[str, tuple[SplitRecord, ...]] = {}
    if payload.mask_splits:
        by_target[primary] = tuple(payload.mask_splits)
    nucleus = tuple(payload.companion_mask_splits.get("nucleus", ()))
    if nucleus:
        by_target["nucleus"] = (*by_target.get("nucleus", ()), *nucleus)
    return by_target


# Returned by the define-a-convention step when the user asks to assign one
# image's files by hand instead.
_ASSIGN_BY_HAND = object()


def _preview_filenames(tiffs: list[Path]) -> tuple[str, ...]:
    """The file names of the folder that holds most of ``tiffs``.

    A tree load spans several folders whose file names repeat; the editor
    previews one folder, the one with the most TIFFs, so its images are not
    merged with same-named images from a sibling folder.
    """

    counts = Counter(path.parent for path in tiffs)
    folder = max(counts, key=lambda parent: (counts[parent], str(parent)))
    return tuple(sorted(path.name for path in tiffs if path.parent == folder))


def _unique_convention_name(base: str, taken: set[str]) -> str:
    base = base.strip() or "New convention"
    name = base
    suffix = 2
    while convention_identity_key(name) in taken:
        name = f"{base} {suffix}"
        suffix += 1
    return name


class SampleLoaderConventionMixin:
    def _active_conventions_list(self) -> list[ChannelConvention]:
        """Return the full set of active conventions for auto-detection.

        Built-ins disabled by the annotator are excluded; user-defined
        conventions are appended after the remaining built-ins unless
        an active knowledge-pack convention already owns the same name.
        """
        return active_channel_conventions(self._load_preferences())
    def _resolve_folder_convention(
        self,
        tiffs: list[Path],
    ) -> ChannelConvention | None:
        """The channel convention a folder of TIFF paths opens under.

        A convention a person picked in the list, the one remembered in the
        preferences, opens the folder when it groups at least one of its
        files into an image
        (:func:`~ciliascope.io.source.convention_detection.groups_any_image`):
        the pick is the person's statement of how the files are named, and
        another convention reading more of the files with markers from a
        catalogue does not override it. Files the pick leaves out are named
        among the folder's unmatched files. With "Detect from filenames"
        remembered, or a pick that groups none of the files, the folder is
        read under every active convention
        (:func:`~ciliascope.io.source.convention_detection.read_folder_conventions`).
        Returns the resolved convention (possibly chosen through a dialog),
        or ``None`` when the user cancels without assigning roles. Side
        effects:

        - When a pick opens the folder, shows it in the combo.
        - Otherwise, when exactly one reading places every image file in a field with
          a marker of its own, selects that convention in the combo, or
          names it in ``convention_detect_label`` if the combo does not
          list it.
        - Opens :class:`_channel_convention_dialogs.MultipleConventionsDialog`
          when the whole readings differ, or when conventions read only part
          of the folder; each partial reading says how many files it leaves
          out, and none is selected for the user.
        - Opens the convention editor, seeded with the guessed channel
          text and a preview of the folder, when no convention matches; the
          convention defined there is saved to user prefs and used for the
          load. "Assign files by hand instead" opens
          :class:`_channel_convention_dialogs.ManualChannelRolesDialog`
          for a one-off image.
        - Updates the convention combo to the resolved convention name.
        """
        from ciliascope_napari.surfaces.load.dialogs.convention_dialogs import (
            MultipleConventionsDialog,
        )

        filenames = tuple(p.name for p in tiffs)
        manual_requested = False
        active = self._active_conventions_list()
        picked_name = self._load_preferences().active_convention_name
        picked = next((conv for conv in active if conv.name == picked_name), None)
        if picked is not None and groups_any_image(tiffs, picked):
            self.convention_detect_label.setText("")
            self._select_convention_in_combo(picked.name)
            return picked
        readings = read_folder_conventions(tiffs, tuple(active))

        if readings.recognised is not None:
            convention = readings.recognised.convention
            # Sync the combo to the detected convention. The combo then
            # names it and each channel row says its stain came from the
            # file name, so the label stays empty; a convention the combo
            # does not list is named in the label.
            idx = self.convention_combo.findData(convention.name)
            self.convention_detect_label.setText(
                ""
                if idx >= 0
                else f"{convention_label(convention)} recognised from the file names."
            )
            if idx >= 0:
                self.convention_combo.blockSignals(True)
                self.convention_combo.setCurrentIndex(idx)
                self.convention_combo.blockSignals(False)
            return convention

        if readings.candidates:
            self.convention_detect_label.setText("")
            dialog = MultipleConventionsDialog(readings, parent=self)
            if not dialog.exec_():
                return None
            chosen = dialog.chosen_convention()
            if chosen is None:
                # Annotator chose manual assignment; fall through to 0-winner path.
                manual_requested = True
            else:
                idx = self.convention_combo.findData(chosen.name)
                if idx >= 0:
                    self.convention_combo.blockSignals(True)
                    self.convention_combo.setCurrentIndex(idx)
                    self.convention_combo.blockSignals(False)
                return chosen

        # Zero winners: define a convention for the folder. A user who
        # chose manual assignment from the multi-winner dialog goes straight
        # to the per-file dialog.
        self.convention_detect_label.setText("")
        if not manual_requested:
            defined = self._define_convention_for_folder(tiffs, active)
            if defined is not _ASSIGN_BY_HAND:
                return defined
        return self._assign_files_by_hand(filenames)

    def _define_convention_for_folder(
        self,
        tiffs: list[Path],
        active: list[ChannelConvention],
    ):
        """Open the editor on a new convention seeded from the folder's names.

        Returns the convention saved and selected, ``None`` when the user
        cancels, or ``_ASSIGN_BY_HAND``.
        """
        from qtpy.QtWidgets import QDialog

        from ciliascope_napari.surfaces.load.dialogs.convention_editor import (
            MANUAL_ASSIGNMENT_RESULT,
            ChannelRowSeed,
            ConventionEditorDialog,
        )

        prefs = self._load_preferences()
        filenames = _preview_filenames(tiffs)
        taken = {
            key
            for convention in (*active, *prefs.channel_conventions)
            for key in convention_identity_keys(convention)
        }
        name = _unique_convention_name(tiffs[0].parent.name, taken)
        seeds = tuple(
            ChannelRowSeed(part, suggest_marker_for_part(part))
            for part in guess_channel_parts([Path(n).stem for n in filenames])
        )
        dialog = ConventionEditorDialog(
            user_conventions=[
                *prefs.channel_conventions,
                ChannelConvention(name=name),
            ],
            **self._convention_editor_scope(prefs),
            parent=self,
            preview_filenames=filenames,
            initial_selection=name,
            seed_rows=seeds,
            offer_manual_assignment=True,
            theme_name=self._theme_broker.current_theme,
        )
        result = dialog.exec_()
        if result == MANUAL_ASSIGNMENT_RESULT:
            return _ASSIGN_BY_HAND
        if result != QDialog.Accepted:
            return None
        self._save_convention_editor_result(dialog)
        selected = dialog.result_selected_convention()
        if selected is None:
            return None
        self._select_convention_in_combo(selected.name)
        self.convention_detect_label.setText(
            f"{convention_label(selected)} defined for this folder."
        )
        return selected

    def _assign_files_by_hand(
        self, filenames: tuple[str, ...]
    ) -> ChannelConvention | None:
        """Assign a marker to each file of one image, without a convention."""
        from ciliascope_napari.surfaces.load.dialogs.convention_dialogs import (
            ManualChannelRolesDialog,
        )

        dialog = ManualChannelRolesDialog(filenames, parent=self)
        if not dialog.exec_():
            return None
        marker_assignments = dialog.role_assignments()
        if not marker_assignments:
            self._fail("No channel roles were assigned. Load cancelled.")
            return None

        rules = tuple(
            ChannelRule(
                marker_id=marker_id,
                pattern=f"^{re.escape(Path(filename).stem)}$",
                is_regex=True,
            )
            for filename, marker_id in marker_assignments.items()
        )
        # This convention is never saved as a convention: nothing writes
        # ``active_convention_name`` with its name to ``annotator.yaml``
        # (``_persist_active_convention_name`` saves the name the combo
        # shows, and the combo is not set to this name), and it
        # is not added to the saved conventions. A folder run planned under
        # it writes its rules into the run record, marked
        # ``manual_assignment``, so the record says how the files were
        # assigned.
        return ChannelConvention(
            name=MANUAL_ASSIGNMENT_CONVENTION_NAME,
            rules=rules,
            builtin=False,
        )

    def load_folder(self, folder: Path) -> None:
        """Load TIFFs in a folder, grouping by FOV when multiple are present.

        On each folder load, every active convention is tested against
        the folder's filenames:

        - One reading places every image file in a field with its own
          marker: the convention is used silently and the combo shows it.
          Conventions that read the folder identically are one reading.
        - Readings that differ, or only partial ones: the annotator picks
          from a dialog that says what each leaves out.
        - No reading: the annotator defines a convention for the folder or
          assigns roles by hand.

        The convention combo remains as an override: changing it after
        load re-applies that convention to the loaded channels.
        """
        self._sample_loader_controller.load_folder(folder)
    def _active_convention(self) -> ChannelConvention | None:
        """Return the currently selected convention, or None."""
        name = self.convention_combo.currentData()
        if name is None:
            return None
        for conv in self._all_conventions:
            if conv.name == name:
                return conv
        return None
    def _on_convention_changed(self, _index: int) -> None:
        """Take the convention picked in the list.

        With a folder open, the folder is read again under the pick and
        opens at its first image. The pick is remembered for the next folder
        only once it has read this one (:meth:`_resurvey_after_guard`): a
        convention that reads none of the open files does not come into
        force, the list goes back to the one that is, and a remembered name
        the list does not show would open the next folder under a choice
        nobody can see. With no folder open the pick is remembered as made,
        and the channels of a loaded image are matched again under it.

        The auto-detect label is cleared here because it reflects a
        previous auto-detection result that no longer applies once the
        annotator has manually overridden the convention selection.
        """
        self.convention_detect_label.setText("")

        if self._folder_survey is not None:
            self._resurvey_with_active_convention()
            return

        self._persist_active_convention_name()
        if not self.state.image_layers:
            return
        self._reapply_active_convention()
    def _resurvey_with_active_convention(self) -> None:
        """Read the open folder again under the convention picked in the list.

        The pick is held from here, so a guard that saves first and
        continues later reads the folder under what was picked. Until the
        folder has been read again the list shows the convention the folder
        is read under: when the guard refuses or defers, the list goes back
        to it.
        """
        picked_name = self.convention_combo.currentData()

        def read_again() -> None:
            self._resurvey_after_guard(picked_name)

        outcome = self._sample_change_guard(
            "change the channel convention",
            read_again,
        )
        if outcome == "proceed":
            read_again()
            return
        in_force = getattr(self._folder_survey, "convention", None)
        if in_force is not None:
            self._select_convention_in_combo(in_force.name)

    def _resurvey_after_guard(self, picked_name: str | None) -> None:
        """Read the open folder under the convention named, and remember it if it reads.

        ``picked_name`` is ``None`` for "Detect from filenames": the open
        folder stays as read, and the next folder opened is detected.
        """
        old_survey = self._folder_survey
        if old_survey is None:
            return
        convention = next(
            (conv for conv in self._all_conventions if conv.name == picked_name), None
        )
        if convention is None:
            if picked_name is None:
                self._remember_convention_in_force(None)
            return
        # Re-walk the same tree the load spanned rather than re-grouping a flat
        # list of its files: fields with a shared prefix in different folders
        # (Image001 under two conditions) must stay distinct, which only a
        # per-folder survey preserves. ``old_survey.folder`` is the loaded root
        # for both a single folder and a recursive tree.
        new_survey = survey_tree_under_pick(
            old_survey.folder, convention, self._all_conventions
        )

        if not new_survey.fov_groups:
            # The picked convention reads none of this folder's files. The
            # open image and its folder stay as they were read, the list
            # goes back to the convention they were read under, and the
            # remembered convention stays the one it was.
            self._show_convention_in_force(old_survey.convention, picked=convention)
            return

        self._remember_convention_in_force(picked_name)
        self._folder_survey = new_survey
        self._fov_index = 0

        if new_survey.single_fov:
            self._hide_fov_navigator()
            self._folder_survey = new_survey
        else:
            self._show_fov_navigator(new_survey)

        self.fov_switch_requested.emit(0)
    def _reapply_active_convention(self) -> None:
        """Re-match the active convention against loaded source paths."""
        convention = self._active_convention()
        if convention is None:
            return
        source_paths = self.state.identity.source_paths or ()
        if not source_paths:
            return
        filenames = tuple(p.name for p in source_paths)
        suggestion = suggest_channel_roles_for_filenames(filenames, convention)
        # A channel no rule names was not confirmed as anything.
        sources = tuple(
            convention_marker_source(convention) if role else "inferred"
            for role in suggestion.roles
        )
        self._forget_channel_declarations(self.state.channel_layer_paths or ())
        self.state.set_channels_from_marker_ids(
            suggestion.roles, marker_id_sources=sources
        )
        self.state.identity.update_channel_marker_assignments(
            self.state.channels.assignments if self.state.channels is not None else ()
        )
        self._note_stains_a_written_convention_gave(source_paths, self.state.channels)
        self.populate_channel_markers()
        self.channel_marker_assignments_changed.emit()

    def current_naming_convention(self) -> str | None:
        return self.convention_combo.currentData()

    def choose_naming_convention(self, name: str | None) -> None:
        """Take ``name`` as the convention for the next folder opened, and remember it.

        Chosen before a folder opens (in New run), so nothing open is
        paired again with it.
        """

        index = self.convention_combo.findData(name)
        if index < 0 or index == self.convention_combo.currentIndex():
            return
        with QSignalBlocker(self.convention_combo):
            self.convention_combo.setCurrentIndex(index)
        self.convention_detect_label.setText("")
        self._persist_active_convention_name()

    def _remember_convention_in_force(self, name: str | None) -> None:
        """Show ``name`` in the list and remember it for the next folder opened."""

        index = self.convention_combo.findData(name)
        if index < 0:
            return
        with QSignalBlocker(self.convention_combo):
            self.convention_combo.setCurrentIndex(index)
        self._persist_active_convention_name()

    def _persist_active_convention_name(self) -> None:
        name = self.convention_combo.currentData()
        prefs = self._load_preferences()
        if prefs.active_convention_name == name:
            return
        self._update_preferences(
            active_convention_name=name,
        )
    def _on_channel_convention_preferences_changed(self, *_args: object) -> None:
        prefs = self._load_preferences()
        self._rebuild_convention_combo(prefs, prefs.active_convention_name)

    def _rebuild_convention_combo(
        self, prefs: UserPreferences, selected_name: str | None
    ) -> None:
        """List the active conventions in the combo and select one by name.

        The list is the one auto-detection uses, so a convention whose name
        or label collides with an earlier one is left out on every path.
        """
        self._all_conventions = active_channel_conventions(prefs)
        self.convention_combo.blockSignals(True)
        try:
            self.convention_combo.clear()
            self.convention_combo.addItem("Detect from filenames", None)
            for conv in self._all_conventions:
                self.convention_combo.addItem(convention_label(conv), conv.name)
            if selected_name:
                idx = self.convention_combo.findData(selected_name)
                if idx >= 0:
                    self.convention_combo.setCurrentIndex(idx)
        finally:
            self.convention_combo.blockSignals(False)

    def _select_convention_in_combo(self, name: str) -> None:
        idx = self.convention_combo.findData(name)
        if idx >= 0:
            self.convention_combo.blockSignals(True)
            self.convention_combo.setCurrentIndex(idx)
            self.convention_combo.blockSignals(False)

    def _show_convention_in_force(
        self,
        convention: ChannelConvention | None,
        *,
        picked: ChannelConvention | None = None,
    ) -> None:
        """Show in the list the convention the open image's files were read under.

        Called when the picked convention read none of the opened file names
        and the image was read under the one that pairs them, or stayed as
        it was read. The list is what says which convention is in force, so
        it follows the read; as when a folder's convention is recognised,
        nothing is re-read and the remembered pick is left as it was. The
        detection line names the convention that was picked and read
        nothing, until the next pick or the next image opened clears it.
        ``picked`` is that convention when the list has already gone back
        to the one in force; otherwise it is the one the list shows.
        """

        if picked is None:
            picked = self._active_convention()
        if convention is not None:
            self._select_convention_in_combo(convention.name)
        if picked is not None and picked.name != getattr(convention, "name", None):
            self.convention_detect_label.setText(
                f"{convention_label(picked)} does not read these file names."
            )

    def _convention_editor_scope(self, prefs: UserPreferences) -> dict:
        """The built-in state and reserved names the editor is opened with."""
        active_convention_names = {
            value
            for convention in builtin_conventions()
            for value in (convention.name, convention_label(convention))
        }
        packaged_builtin_names = {
            convention.name for convention in packaged_builtin_conventions()
        }
        return {
            "disabled_builtin_names": prefs.disabled_builtin_conventions,
            "unavailable_builtin_names": frozenset(
                packaged_builtin_names - active_convention_names
            ),
            "reserved_convention_names": frozenset(active_convention_names),
        }

    def _save_convention_editor_result(self, dialog) -> UserPreferences:
        current_name = self.convention_combo.currentData()
        updated_prefs = self._update_preferences(
            channel_conventions=tuple(dialog.result_conventions()),
            disabled_builtin_conventions=dialog.result_disabled_builtins(),
        )
        self._rebuild_convention_combo(updated_prefs, current_name)
        return updated_prefs

    def _open_folder_filenames(self) -> tuple[str, ...] | None:
        """The file names of the folder the open image came from, if any.

        For a folder load, the TIFFs of the open field's folder; for files
        opened together, those files.
        """
        survey = self._folder_survey
        if survey is not None and survey.fov_groups and not survey.opened_files:
            index = min(max(self._fov_index, 0), len(survey.fov_groups) - 1)
            try:
                tiffs = folder_tiffs(field_source_folder(survey.fov_groups[index]))
            except OSError:
                tiffs = []
            if tiffs:
                return tuple(path.name for path in tiffs)
        source_paths = self.state.identity.source_paths or ()
        if source_paths:
            return tuple(Path(path).name for path in source_paths)
        return None

    def _edit_conventions(self) -> None:
        """Open the convention editor, previewing on the open folder.

        When the convention selected at OK reads the open folder (at least
        one image carries every marker its rules name), it is selected in
        the combo and applied to the folder at once, without a reload.
        """
        from ciliascope_napari.surfaces.load.dialogs.convention_editor import (
            ConventionEditorDialog,
        )

        prefs = self._load_preferences()
        filenames = self._open_folder_filenames()
        dialog = ConventionEditorDialog(
            user_conventions=list(prefs.channel_conventions),
            **self._convention_editor_scope(prefs),
            parent=self,
            preview_filenames=filenames,
            initial_selection=self.convention_combo.currentData(),
            theme_name=self._theme_broker.current_theme,
        )
        if not dialog.exec_():
            return
        self._save_convention_editor_result(dialog)
        selected = dialog.result_selected_convention()
        if (
            selected is not None
            and filenames
            and self.convention_combo.findData(selected.name) >= 0
            and preview_convention(filenames, selected).classifies_folder
        ):
            idx = self.convention_combo.findData(selected.name)
            self.convention_combo.blockSignals(True)
            self.convention_combo.setCurrentIndex(idx)
            self.convention_combo.blockSignals(False)
            self._on_convention_changed(idx)
            self.convention_detect_label.setText(
                f"{convention_label(selected)} applied to this folder."
            )
            return
        if not self.state.image_layers:
            return
        active = self._active_convention()
        if (
            active is not None
            and filenames
            and not preview_convention(filenames, active).classifies_folder
        ):
            # Re-applying a convention that no longer reads these names
            # would strip every channel of its marker; the open image keeps
            # the markers it has.
            self.convention_detect_label.setText(
                f"{convention_label(active)} does not read this folder's file "
                "names; the open image keeps its channels."
            )
            return
        # Re-apply matching, since the active convention may have
        # changed (edited rules, deleted and fell back to another).
        self._reapply_active_convention()

    def _show_mask_component_split_banner_if_any(self, payload) -> None:
        """Say that disconnected pieces of a stored label were given labels of their own.

        A stored mask can hold an object label in several disconnected
        pieces. Reading it gives each extra piece a new label, and the
        sentence names the labels that kept their largest piece and the new
        ones. It is shown here and, through
        ``mask_component_split_notice_changed``, in the Masks tab, and stays
        until Acknowledge is pressed or another image is opened, so the
        change of labels is never missed. The masks are stored again with
        the new labels right after; :meth:`mark_mask_component_split_saved`
        then adds that they were saved.
        """

        splits_by_target = _splits_by_target(payload)
        sentence = separate_labels_sentence(splits_by_target)
        if not sentence:
            self._dismiss_mask_component_split_banner()
            return
        self._mask_component_split_sentence = sentence
        self._mask_component_split_saved = False
        # The links a package read moved to another piece of a split nucleus,
        # or cleared because two pieces were equally near, are named by the
        # payload and said in their own sentences.
        self._mask_component_split_relinked = {
            int(cilium): int(nucleus)
            for cilium, nucleus in dict(
                getattr(payload, "parent_nucleus_after_split", None) or {}
            ).items()
        }
        self._mask_component_split_equally_near = frozenset(
            int(value)
            for value in getattr(payload, "parent_links_cleared_equally_near", ())
        )
        # A package read has already cleared the records its split left
        # without a cilium; they are the ones the stored package holds and
        # the package as read does not.
        self._mask_component_split_cleared_links = (
            _cilium_ids_missing_after_read(payload, "parent_links")
            - self._mask_component_split_equally_near
        )
        self._mask_component_split_cleared_basal = _cilium_ids_missing_after_read(
            payload, "basal_body_annotations"
        )
        split_lines: list[str] = []
        for target, records in sorted(splits_by_target.items()):
            split_lines.extend(_split_record_line(target, record) for record in records)
        self.mask_component_split_banner_label.setToolTip(
            some_names(split_lines, shown=TOOLTIP_NAMES_SHOWN, separator="\n")
        )
        self._render_mask_component_split_banner()

    def _render_mask_component_split_banner(self) -> None:
        text = self._mask_component_split_sentence
        relinked = relinked_parents_sentence(self._mask_component_split_relinked)
        if relinked:
            text = f"{text} {relinked}"
        equally_near = equally_near_pieces_sentence(
            self._mask_component_split_equally_near
        )
        if equally_near:
            text = f"{text} {equally_near}"
        cleared = cleared_records_sentence(
            self._mask_component_split_cleared_links,
            self._mask_component_split_cleared_basal,
        )
        if cleared:
            text = f"{text} {cleared}"
        if self._mask_component_split_saved:
            text = f"{text} {SEPARATE_LABELS_SAVED}"
        self.mask_component_split_banner_label.setText(text)
        self.mask_component_split_banner.setVisible(True)
        self.mask_component_split_notice_changed.emit(text)

    def mark_mask_component_split_saved(self) -> None:
        """Add to the sentence that the masks were saved with the new labels."""

        if not self._mask_component_split_sentence or self._mask_component_split_saved:
            return
        self._mask_component_split_saved = True
        self._render_mask_component_split_banner()

    def note_mask_component_split_record_changes(
        self, link_cilium_ids, basal_body_cilium_ids, *, relinked=None, equally_near=()
    ) -> None:
        """Add to the sentence the records the dock cleared or moved for the split objects.

        ``relinked`` maps a cilium to the nucleus label its parent link
        names after a nucleus was split; ``equally_near`` are the cilia
        whose link was cleared because two pieces were equally near.
        """

        if not self._mask_component_split_sentence:
            return
        links = frozenset(int(value) for value in link_cilium_ids)
        basal = frozenset(int(value) for value in basal_body_cilium_ids)
        moved = {int(cilium): int(nucleus) for cilium, nucleus in dict(relinked or {}).items()}
        tied = frozenset(int(value) for value in equally_near)
        if not (links or basal or moved or tied):
            return
        self._mask_component_split_cleared_links |= links
        self._mask_component_split_cleared_basal |= basal
        self._mask_component_split_equally_near |= tied
        self._mask_component_split_relinked = {
            **self._mask_component_split_relinked,
            **moved,
        }
        self._render_mask_component_split_banner()

    def mask_component_split_awaits_saving(self) -> bool:
        """Whether the sentence is up and does not yet say the masks were saved."""

        return bool(self._mask_component_split_sentence) and not self._mask_component_split_saved

    def _dismiss_mask_component_split_banner(self) -> None:
        self._mask_component_split_sentence = ""
        self._mask_component_split_saved = False
        self._mask_component_split_cleared_links = frozenset()
        self._mask_component_split_cleared_basal = frozenset()
        self._mask_component_split_relinked = {}
        self._mask_component_split_equally_near = frozenset()
        self.mask_component_split_banner_label.setText("")
        self.mask_component_split_banner_label.setToolTip("")
        self.mask_component_split_banner.setVisible(False)
        self.mask_component_split_notice_changed.emit("")

    def surface_mask_component_split_banner(
        self,
        *,
        mask_splits: tuple[SplitRecord, ...] = (),
        companion_mask_splits: Mapping[str, tuple[SplitRecord, ...]] | None = None,
    ) -> None:
        """Drive the sentence from a restored working copy.

        The working-copy restore gives the disconnected pieces of a stored
        label their own labels the same way a package read does, but holds
        no :class:`SamplePayload`. This feeds its split records to the same
        renderer, so both say it in one sentence; an empty split set takes
        a sentence left from an earlier load down. The cilium projection is
        the restore's primary mask.
        """

        summary = _MaskComponentSplitSummary(
            mask_splits=tuple(mask_splits),
            companion_mask_splits=dict(companion_mask_splits or {}),
        )
        self._show_mask_component_split_banner_if_any(summary)
        self.announce_load_time_splits(summary)

    def announce_load_time_splits(self, payload) -> None:
        """Tell the dock which labels a load just split, once the masks are on the canvas.

        The dock holds the records of the split objects to the rule every
        split follows and stores the masks with their new labels.
        """

        splits_by_target = _splits_by_target(payload)
        if any(splits_by_target.values()):
            self.load_time_splits_applied.emit(splits_by_target)


def _split_record_line(target: str, record) -> str:
    """One split label in words, for the tooltip of the split-on-reading note."""

    new_ids = [int(value) for value in record.new_ids]
    if len(new_ids) == 1:
        others = f"the other piece is new {target} {new_ids[0]}"
    else:
        plural = "nuclei" if target == "nucleus" else "cilia"
        others = f"the other {len(new_ids)} pieces are new {plural} {some_names(new_ids)}"
    size = int(record.component_sizes[0])
    return (
        f"{target.capitalize()} {record.source_id} keeps its largest piece "
        f"({size} {'pixel' if size == 1 else 'pixels'}); {others}."
    )
