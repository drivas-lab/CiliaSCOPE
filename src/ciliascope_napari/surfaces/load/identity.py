"""Identity field behavior for the sample-loader section."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from qtpy.QtWidgets import (
    QLineEdit,
)

from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.provenance import (
    is_placeholder_provenance_text,
    is_unacceptable_annotator_identity,
)
from ciliascope.preferences.annotator_copy import (
    annotator_identity_instruction,
    annotator_identity_problem,
)
from ciliascope.state.session_signals import should_reseed_default
from ciliascope_napari.surfaces.load.identity_presentation import (
    SLIDE_ID_NOT_INFERRED_TOOLTIP,
    AnnotatorOrigin,
)
from ciliascope.io.source.sample_identity import (
    RawLoadIdentityFields,
    resolve_raw_load_identity,
)


def identity_issue(*, annotator: str, slide_id: str) -> str | None:
    """Return why the sample's identity cannot be finalized, or ``None``.

    Saving for training records the annotator and slide id as provenance, so
    an empty or placeholder annotator, or a placeholder slide id, blocks it.
    """
    if not annotator:
        return annotator_identity_instruction("finalizing")
    problem = annotator_identity_problem(annotator)
    if problem is not None:
        return problem
    if is_placeholder_provenance_text(slide_id):
        return "Slide id looks like a placeholder. Enter the real identifier."
    return None


class SampleLoaderIdentityMixin:
    def _set_identity_fields(
        self,
        *,
        sample_id: str | None = None,
        sample_source: str | None = None,
        sample_source_recipe_id: str | None = None,
        slide_id: str | None = None,
        slide_source: str | None = None,
        slide_source_recipe_id: str | None = None,
        slide_entered: bool = False,
        annotator: str | None = None,
        annotator_source: str | None = None,
        annotator_source_recipe_id: str | None = None,
        annotator_origin: AnnotatorOrigin = "loaded",
        experiment_id: str | None = None,
        experiment_source: str | None = None,
        experiment_source_recipe_id: str | None = None,
    ) -> None:
        """Set identity editors and the metadata source recorded for each.

        Every ``*_source`` is a sample-package metadata-source value or
        ``""`` for a field without a value. ``slide_entered`` marks a slide
        id the annotator typed while this folder is open, which follows them to
        the next image of the folder. ``annotator_origin`` records whether
        the annotator came from the Settings preference, was typed while
        this folder is open, or was loaded with the sample.
        """
        self._setting_identity_fields = True
        try:
            if sample_id is not None:
                self.sample_id_edit.setText(sample_id)
            if slide_id is not None:
                self.slide_id_edit.setText(slide_id)
            if experiment_id is not None:
                self.experiment_id_edit.setText(experiment_id)
            if annotator is not None:
                self.annotator_edit.setText(annotator)
            # A name longer than its field shows from its start: the
            # opening words tell samples apart, and a field scrolled to
            # its end reads as a fragment cut inside a word.
            for edit in (
                self.sample_id_edit,
                self.slide_id_edit,
                self.experiment_id_edit,
                self.annotator_edit,
            ):
                if not edit.hasFocus():
                    edit.setCursorPosition(0)
        finally:
            self._setting_identity_fields = False
        if annotator_source is not None:
            self._annotator_identity_source = annotator_source
            self._annotator_origin = annotator_origin
            self._annotator_source_recipe_id = annotator_source_recipe_id
            self._refresh_annotator_source()
        if sample_source is not None:
            self._sample_id_source_recipe_id = sample_source_recipe_id
            self._refresh_sample_id_source(sample_source)
        if slide_source is not None:
            self._slide_id_source_recipe_id = slide_source_recipe_id
            self._refresh_slide_id_source(slide_source, entered=slide_entered)
        if experiment_source is not None:
            self._experiment_id_source_recipe_id = experiment_source_recipe_id
            self._refresh_experiment_id_source(experiment_source)
    @property
    def identity_fields_are_populating(self) -> bool:
        return self._setting_identity_fields
    def _on_sample_id_edited(self, text: str) -> None:
        if self._setting_identity_fields:
            return
        self.state.identity.update_sample_id(text.strip() or None)
        self._sample_id_source_recipe_id = None
        self._refresh_sample_id_source(
            "user_supplied" if text.strip() else ""
        )
    def _on_slide_id_edited(self, text: str) -> None:
        if self._setting_identity_fields:
            return
        self._slide_id_source_recipe_id = None
        self._refresh_slide_id_source(
            "user_supplied" if text.strip() else "",
            entered=bool(text.strip()),
        )
    def _on_experiment_id_edited(self, text: str) -> None:
        if self._setting_identity_fields:
            return
        self.state.identity.update_experiment_id(text.strip() or None)
        self._experiment_id_source_recipe_id = None
        self._refresh_experiment_id_source(
            "user_supplied" if text.strip() else ""
        )
    def _on_annotator_edited(self, text: str) -> None:
        if not self._setting_identity_fields:
            self._annotator_source_recipe_id = None
            self._annotator_identity_source = (
                "user_supplied" if text.strip() else ""
            )
            self._annotator_origin = "entered"
            self._refresh_annotator_source()
        else:
            # ``_refresh_annotator_source`` already handles the
            # affordance refresh; on the suppressed path we still
            # want the affordance to track the new text value so
            # programmatic ``_set_identity_fields(annotator="")``
            # calls (notably the re-ingest path) make the claim
            # surface visible immediately.
            self._refresh_annotator_required_affordance()
    def _on_annotator_identity_preference_changed(
        self,
        old_identity: object,
        new_identity: object,
    ) -> None:
        current_identity = self.annotator_edit.text().strip() or None
        current_invalid = current_identity is not None and (
            is_unacceptable_annotator_identity(current_identity)
        )
        current_unattested = self._annotator_identity_source == "legacy_unattested"
        if current_invalid or current_unattested:
            new_identity_text = str(new_identity or "").strip()
            if (
                not new_identity_text
                or is_unacceptable_annotator_identity(new_identity_text)
            ):
                return
        else:
            if not should_reseed_default(
                override_active=self._annotator_origin != "preference",
                current_value=current_identity,
                old_default=old_identity,
                editor=self.annotator_edit,
            ):
                return
        self._setting_identity_fields = True
        try:
            self.annotator_edit.setText(str(new_identity or ""))
        finally:
            self._setting_identity_fields = False
        self._annotator_identity_source = "user_supplied" if new_identity else ""
        self._annotator_origin = "preference"
        self._refresh_annotator_source()
    def persist_annotator_preference(self) -> None:
        if self._annotator_origin != "entered":
            return
        identity = self.annotator_edit.text().strip()
        if identity and is_unacceptable_annotator_identity(identity):
            return
        prefs = self._load_preferences()
        new_identity = identity or None
        if prefs.annotator_identity == new_identity:
            return
        self._update_preferences(
            annotator_identity=new_identity,
        )
        self._annotator_identity_source = "user_supplied" if new_identity else ""
        self._annotator_origin = "preference"
        self._refresh_annotator_source()
    def has_user_supplied_annotator(self) -> bool:
        return (
            bool(self.annotator_edit.text().strip())
            and self._annotator_origin == "entered"
            and self._annotator_identity_source == "user_supplied"
        )
    def apply_package_identity(
        self,
        *,
        metadata_slots: Mapping[str, MetadataSlot] | None = None,
    ) -> None:
        slots = _identity_metadata_slots(metadata_slots)
        sample_id_slot = slots["sample_id"]
        slide_id_slot = slots["slide_id"]
        annotator_slot = slots["annotator"]
        experiment_id_slot = slots["experiment_id"]
        if sample_id_slot.value is None:
            raise ValueError("sample_id is required")
        slide_present = (
            slide_id_slot.value is not None and str(slide_id_slot.value).strip() != ""
        )
        dock_annotator = (
            self.annotator_edit.text().strip(),
            self._annotator_identity_source,
            self._annotator_origin,
        )
        self._set_identity_fields(
            sample_id=str(sample_id_slot.value),
            sample_source=sample_id_slot.source or "legacy_unattested",
            sample_source_recipe_id=sample_id_slot.source_recipe_id,
            slide_id=str(slide_id_slot.value) if slide_present else "",
            slide_source=(
                (slide_id_slot.source or "legacy_unattested") if slide_present else ""
            ),
            slide_source_recipe_id=slide_id_slot.source_recipe_id,
            annotator=str(annotator_slot.value or ""),
            annotator_source=(
                (annotator_slot.source or "legacy_unattested")
                if annotator_slot.value
                else ""
            ),
            annotator_source_recipe_id=annotator_slot.source_recipe_id,
            annotator_origin="loaded" if annotator_slot.value else "preference",
            experiment_id=str(experiment_id_slot.value or ""),
            experiment_source=(
                (experiment_id_slot.source or "legacy_unattested")
                if experiment_id_slot.value
                else ""
            ),
            experiment_source_recipe_id=experiment_id_slot.source_recipe_id,
        )
        if not annotator_slot.value:
            # A package that names no annotator (one measured from the
            # Measure tab before anyone named themselves) leaves the field to
            # the person at the dock, who is the one who will save or measure
            # it: their name stays, or the remembered name fills it when none
            # was typed.
            name, source, origin = dock_annotator
            if name:
                self._set_identity_fields(
                    annotator=name, annotator_source=source, annotator_origin=origin
                )
            else:
                self._apply_raw_load_annotator(preserve_annotator=False)
        microscope_slot = slots["microscope"]
        protocol_slot = slots["protocol"]
        cell_line_slot = slots["cell_line"]
        self.microscope_edit.setText(_slot_text(microscope_slot))
        self.protocol_edit.setText(_slot_text(protocol_slot))
        self.cell_line_edit.setText(_slot_text(cell_line_slot))
        micro_src = _loaded_source_text(microscope_slot)
        proto_src = _loaded_source_text(protocol_slot)
        cell_src = _loaded_source_text(cell_line_slot)
        self._microscope_source_string = micro_src
        self._microscope_source_recipe_id = microscope_slot.source_recipe_id
        self._protocol_source_string = proto_src
        self._protocol_source_recipe_id = protocol_slot.source_recipe_id
        self._cell_line_source_string = cell_src
        self._cell_line_source_recipe_id = cell_line_slot.source_recipe_id
        self._refresh_metadata_field_source(
            self.microscope_row_label, self.microscope_edit, "Microscope", micro_src
        )
        self._refresh_metadata_field_source(
            self.protocol_row_label, self.protocol_edit, "Protocol", proto_src
        )
        self._refresh_metadata_field_source(
            self.cell_line_row_label, self.cell_line_edit, "Cell line", cell_src
        )
        # Cohort fields with explicit per-field source on SamplePackage
        # restore the source enum verbatim so a reopened package shows
        # the same provenance the annotator originally recorded.
        self._set_cohort_field_from_package(
            "objective_edit",
            "objective_row_label",
            "_objective_source_string",
            "Objective",
            _slot_optional_text(slots["objective"]),
            slots["objective"].source,
            slots["objective"].source_recipe_id,
        )
        self._set_cohort_field_from_package(
            "acquisition_date_edit",
            "acquisition_date_row_label",
            "_acquisition_date_source_string",
            "Acquired",
            _slot_optional_text(slots["acquisition_date"]),
            slots["acquisition_date"].source,
            slots["acquisition_date"].source_recipe_id,
        )
        self._set_cohort_field_from_package(
            "cohort_condition_edit",
            "cohort_condition_row_label",
            "_cohort_condition_source_string",
            "Condition",
            _slot_optional_text(slots["condition"]),
            slots["condition"].source,
            slots["condition"].source_recipe_id,
        )
        self._set_cohort_field_from_package(
            "cohort_replicate_edit",
            "cohort_replicate_row_label",
            "_cohort_replicate_source_string",
            "Replicate",
            _slot_optional_text(slots["replicate"]),
            slots["replicate"].source,
            slots["replicate"].source_recipe_id,
        )
        self._set_cohort_field_from_package(
            "cohort_position_edit",
            "cohort_position_row_label",
            "_cohort_position_source_string",
            "Image no.",
            _slot_optional_text(slots["position"]),
            slots["position"].source,
            slots["position"].source_recipe_id,
        )
        self._set_cohort_field_from_package(
            "glucose_mM_edit",
            "glucose_mM_row_label",
            "_glucose_mM_source_string",
            "Glucose (mM)",
            _slot_numeric_text(slots["glucose_mM"]),
            slots["glucose_mM"].source,
            slots["glucose_mM"].source_recipe_id,
        )
        self._set_cohort_field_from_package(
            "insulin_nM_edit",
            "insulin_nM_row_label",
            "_insulin_nM_source_string",
            "Insulin (nM)",
            _slot_numeric_text(slots["insulin_nM"]),
            slots["insulin_nM"].source,
            slots["insulin_nM"].source_recipe_id,
        )
    def _set_cohort_field_from_package(
        self,
        edit_attr: str,
        label_attr: str,
        source_attr: str,
        base_label: str,
        value: str | None,
        source: str | None,
        recipe_id: str | None = None,
    ) -> None:
        """Apply a (value, source) pair from a reopened package onto a cohort editor."""
        edit: QLineEdit = getattr(self, edit_attr)
        edit.setText(value or "")
        src = source if (value and source) else ""
        setattr(self, source_attr, src)
        self._set_recipe_id_for_source_attr(source_attr, recipe_id if src else None)
        self._refresh_metadata_field_source(
            getattr(self, label_attr), edit, base_label, src
        )
    def _apply_annotation_manifest_annotator_claim(self) -> None:
        """Surface the annotator-claim prompt when the active manifest
        carries ``annotator: null``.

        Runs after ``_populate_identity_for_raw_load`` (which may
        have filled the editor from the user's stored preference) so
        the prompt overrides the preference rather than racing it.
        When no manifest is present, or the manifest carries an
        actual annotator string, the Settings action follows the field
        and the annotator field is left untouched.
        """

        manifest = self._pending_annotation_manifest
        if manifest is None:
            # No re-ingest payload: the affordance reflects whatever
            # the field carries from the raw-load path (a remembered
            # preference, or empty if none was set).
            self._refresh_annotator_required_affordance()
            return
        if manifest.annotator is not None:
            # The YAML records an annotator. The downstream contract
            # gate (``is_unacceptable_annotator_identity``) decides
            # whether the recorded value is acceptable; the claim
            # surface is reserved for the explicit null case.
            self._refresh_annotator_required_affordance()
            return
        # ``annotator: null`` in the YAML. Clear the field, mark the
        # identity-source as empty, and focus the field so the user's
        # next keystroke lands on it. The Settings button becomes
        # visible alongside the field and goes once a name is entered.
        self._set_identity_fields(
            annotator="", annotator_source="", annotator_origin="preference"
        )
        self._refresh_annotator_required_affordance()
        self.annotator_edit.setFocus()

    def _populate_identity_for_raw_load(
        self,
        *,
        preserve_identity: bool,
        preserve_annotator: bool,
    ) -> None:
        """Refresh sample/slide identity and annotator on a raw file load.

        ``preserve_identity`` is the package-reopen path; the loaders
        path always resets sample/slide identity to the new file's
        inferred values. ``preserve_annotator`` keeps the annotator
        editor non-empty when the user typed a value before loading
        (the unsaved-session preservation rule).
        """
        if self.state.identity.sample_id:
            resolved = self._resolve_raw_load_identity_fields(
                preserve_identity=preserve_identity
            )
            self._apply_resolved_raw_load_identity(resolved)
        else:
            self._set_identity_fields(
                sample_id="",
                sample_source="",
                slide_id="",
                slide_source="",
                experiment_id="",
                experiment_source="",
            )
        if preserve_identity:
            return
        self._clear_optional_metadata_editors()
        # Priority order (lowest to highest): folder_name → OME-XML → sidecar.
        # Apply lowest-priority first so each higher-priority source can
        # overwrite its predecessor.
        self._apply_raw_load_metadata_sources()
        # Lowest priority: a vendor name inferred from the matched channel
        # convention fills a microscope no higher-priority source supplied.
        self._apply_loader_vendor_metadata()
        self._apply_raw_load_annotator(preserve_annotator=preserve_annotator)

    def _resolve_raw_load_identity_fields(
        self,
        *,
        preserve_identity: bool,
    ) -> RawLoadIdentityFields:
        prefs = self._load_preferences()
        source_paths = tuple(self.state.identity.source_paths or ())
        return resolve_raw_load_identity(
            sample_id=self.state.identity.sample_id,
            source_paths=source_paths,
            user_patterns=prefs.filename_patterns,
            disabled_builtin_patterns=prefs.disabled_builtin_filename_patterns,
            preserve_identity=preserve_identity,
            current_slide_id=self.slide_id_edit.text(),
            current_sample_source=self._sample_id_source_string,
            current_sample_source_recipe_id=self._sample_id_source_recipe_id,
            current_slide_source=self._slide_id_source_string,
            current_slide_source_recipe_id=self._slide_id_source_recipe_id,
            current_experiment_id=self.experiment_id_edit.text(),
            current_experiment_source=self._experiment_id_source_string,
            current_experiment_source_recipe_id=self._experiment_id_source_recipe_id,
        )

    def _apply_resolved_raw_load_identity(
        self,
        resolved: RawLoadIdentityFields,
    ) -> None:
        self._set_identity_fields(
            sample_id=resolved.sample_id,
            sample_source=resolved.sample_source,
            sample_source_recipe_id=resolved.sample_source_recipe_id,
            slide_id=resolved.slide_id or "",
            slide_source=resolved.slide_source,
            slide_source_recipe_id=resolved.slide_source_recipe_id,
            experiment_id=resolved.experiment_id or "",
            experiment_source=resolved.experiment_source,
            experiment_source_recipe_id=resolved.experiment_source_recipe_id,
            # A slide id the annotator typed survives only when inference
            # kept the current identity rather than re-reading the file.
            slide_entered=(
                self._slide_id_entered
                and resolved.slide_source == self._slide_id_source_string
            ),
        )
        self.state.identity.update_experiment_id(resolved.experiment_id or None)
        if not resolved.slide_id:
            self.slide_id_edit.setToolTip(SLIDE_ID_NOT_INFERRED_TOOLTIP)

    def _clear_optional_metadata_editors(self) -> None:
        self.microscope_edit.setText("")
        self.objective_edit.setText("")
        self.protocol_edit.setText("")
        self.cell_line_edit.setText("")
        self.acquisition_date_edit.setText("")
        self._microscope_source_string = ""
        self._microscope_source_recipe_id = None
        self._objective_source_string = ""
        self._objective_source_recipe_id = None
        self._protocol_source_string = ""
        self._protocol_source_recipe_id = None
        self._cell_line_source_string = ""
        self._cell_line_source_recipe_id = None
        self._acquisition_date_source_string = ""
        self._acquisition_date_source_recipe_id = None
        self.state.cohort_metadata.clear()
        self._refresh_metadata_field_source(
            self.microscope_row_label, self.microscope_edit, "Microscope", ""
        )
        self._refresh_metadata_field_source(
            self.objective_row_label, self.objective_edit, "Objective", ""
        )
        self._refresh_metadata_field_source(
            self.protocol_row_label, self.protocol_edit, "Protocol", ""
        )
        self._refresh_metadata_field_source(
            self.cell_line_row_label, self.cell_line_edit, "Cell line", ""
        )
        self._refresh_metadata_field_source(
            self.acquisition_date_row_label, self.acquisition_date_edit, "Acquired", ""
        )
        self._clear_cohort_metadata_fields()

    def _apply_raw_load_metadata_sources(self) -> None:
        source_paths = self.state.identity.source_paths or ()
        source_folder: Path | None = None
        if source_paths:
            p = Path(source_paths[0])
            source_folder = p.parent if p.is_file() else p
        # A recursive folder load lets the user pick which nesting level names
        # the group; that chosen level fills the condition. Once a level is
        # chosen the condition comes only from it: a field shallower than the
        # level carries no tag rather than falling back to the immediate-parent
        # guess. Only when no level is chosen (a single flat folder, or grouping
        # left as none) does the immediate folder name feed the recipe.
        level_chosen = getattr(self, "_group_tag_level", None) is not None
        if level_chosen:
            tag = self._current_grouping_tag()
            if tag is not None:
                self.apply_grouping_tag(tag)
        elif source_folder is not None and source_folder.name:
            self.apply_folder_name_metadata(source_folder.name)
        self._apply_tiff_metadata()
        self._apply_leica_sidecar_metadata()
        if source_folder is not None:
            self.apply_sidecar_metadata(source_folder)

    def _apply_raw_load_annotator(self, *, preserve_annotator: bool) -> None:
        remembered = self._load_preferences().annotator_identity
        current_annotator = self.annotator_edit.text().strip()
        if preserve_annotator and current_annotator:
            self._set_identity_fields(
                annotator=current_annotator,
                annotator_source=self._annotator_identity_source,
                annotator_origin=self._annotator_origin,
            )
        elif remembered:
            self._set_identity_fields(
                annotator=remembered,
                annotator_source="user_supplied",
                annotator_origin="preference",
            )
        else:
            self._set_identity_fields(
                annotator="", annotator_source="", annotator_origin="preference"
            )


def _identity_metadata_slots(
    metadata_slots: Mapping[str, MetadataSlot] | None,
) -> dict[str, MetadataSlot]:
    slots = {
        field_name: MetadataSlot(None, None)
        for field_name in _IDENTITY_METADATA_SLOT_FIELDS
    }
    if metadata_slots is None:
        return slots
    unknown_fields = sorted(set(metadata_slots) - set(slots))
    if unknown_fields:
        raise ValueError(f"unknown metadata_slots fields: {unknown_fields}")
    for field_name, slot in metadata_slots.items():
        if not isinstance(slot, MetadataSlot):
            raise TypeError(
                f"metadata_slots[{field_name!r}] must be a MetadataSlot, "
                f"got {type(slot).__name__}"
            )
        if not slot.has_value:
            fallback = slots[field_name]
            slot = MetadataSlot(
                fallback.value,
                slot.source,
                slot.source_recipe_id,
            )
        slots[field_name] = slot
    return slots


_IDENTITY_METADATA_SLOT_FIELDS = (
    "sample_id",
    "slide_id",
    "annotator",
    "experiment_id",
    "microscope",
    "protocol",
    "cell_line",
    "condition",
    "replicate",
    "position",
    "objective",
    "acquisition_date",
    "glucose_mM",
    "insulin_nM",
)


def _slot_text(slot: MetadataSlot) -> str:
    return "" if slot.value is None else str(slot.value)


def _slot_optional_text(slot: MetadataSlot) -> str | None:
    return None if slot.value is None else str(slot.value)


def _slot_numeric_text(slot: MetadataSlot) -> str | None:
    if slot.value is None:
        return None
    if isinstance(slot.value, float):
        return f"{slot.value:g}"
    return str(slot.value)


def _loaded_source_text(slot: MetadataSlot) -> str:
    return (slot.source or "legacy_unattested") if slot.value else ""
