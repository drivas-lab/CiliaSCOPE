"""Metadata field behavior for the sample-loader section."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from qtpy.QtCore import QSignalBlocker
from qtpy.QtWidgets import (
    QFormLayout,
    QLabel,
    QLineEdit,
    QWidget,
)

from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.contracts.experiment_metadata import ExperimentMetadata, MetadataValue
from ciliascope.contracts.provenance import (
    METADATA_SOURCE_VALUES,
    METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID,
)
from ciliascope.contracts.metadata_slots import (
    CohortFields,
    MetadataSlot,
    cohort_metadata_slots,
)
from ciliascope.io.source.cohort_patterns import parse_folder_name
from ciliascope.io.calibration.leica_metadata import (
    leica_acquisition_metadata,
    sidecar_value_replaces,
)
from ciliascope.io.source.loaders import loader_vendor_microscope
from ciliascope.io.source.sample_metadata_sidecar import (
    read_sidecar,
)
from ciliascope.io.source.tiff_metadata import extract_tiff_metadata
from ciliascope_napari.shared.chrome import (
    DisclosureGroup,
)
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width, make_subsection_caption
from ciliascope_napari.surfaces.load.factor_editor import FactorEditor
from ciliascope_napari.surfaces.load.identity_presentation import (
    METADATA_FIELD_SOURCE_PRESENTATION,
    present_annotator_attribution,
    present_source_attribution,
)
from ciliascope_napari.surfaces.load.metadata_errors import (
    EXPERIMENT_METADATA_ERROR_TYPES,
)

from ciliascope_napari.shared.copy.failure_text import user_facing_failure


class SampleLoaderMetadataMixin:
    def present_experiment_metadata(
        self,
        manifest: ExperimentMetadata | None,
        sample_id: str | None,
        store: ExperimentMetadataStore | None = None,
        image_name: str | None = None,
    ) -> None:
        """Present one manifest row without recording it as a manual edit."""

        self._experiment_metadata_store = store
        self._experiment_metadata_sample_id = sample_id

        image = (
            manifest.image(sample_id) if manifest is not None and sample_id is not None else None
        )
        condition = image.factors.get("condition") if image is not None else None
        values: tuple[tuple[QLineEdit, str, MetadataValue | None], ...] = (
            (
                self.experiment_id_edit,
                "_experiment_id_source_string",
                (
                    MetadataValue(manifest.experiment_id, "experiment_manifest")
                    if manifest is not None
                    else None
                ),
            ),
            (
                self.cohort_condition_edit,
                "_cohort_condition_source_string",
                condition,
            ),
            (
                self.cohort_replicate_edit,
                "_cohort_replicate_source_string",
                image.replicate if image is not None else None,
            ),
            (
                self.cohort_position_edit,
                "_cohort_position_source_string",
                image.field if image is not None else None,
            ),
        )
        acquisition_values = image.acquisition if image is not None else {}
        for key, (edit_attr, _label_attr, source_attr) in self._COHORT_FIELD_MAP.items():
            if key in {"replicate", "position"}:
                continue
            values += ((getattr(self, edit_attr), source_attr, acquisition_values.get(key)),)

        blockers = tuple(QSignalBlocker(edit) for edit, _source_attr, _value in values)
        try:
            for edit, source_attr, value in values:
                edit.setText("" if value is None else value.value)
                source = "" if value is None else value.source
                setattr(self, source_attr, source)
                self._set_recipe_id_for_source_attr(
                    source_attr,
                    None if value is None else value.source_recipe_id,
                )
        finally:
            del blockers

        # The caption is the same for every image: the image open is named
        # in the Name field above and highlighted in the image list.
        self.selected_image_scope_label.setToolTip(image_name or "")
        self.factor_editor.present(manifest, sample_id, store)

        self._refresh_experiment_id_source("" if manifest is None else "experiment_manifest")
        for edit_attr, label_attr, source_attr in (
            self._COHORT_CONDITION_ENTRY,
            *self._COHORT_FIELD_MAP.values(),
        ):
            self._refresh_cohort_field_source(
                label_attr,
                edit_attr,
                getattr(self, source_attr, ""),
            )

    def _init_identity_row_labels(self) -> None:
        """Instantiate and attach all identity-form row labels."""
        for attr_name, label_text, _field_attr in self._IDENTITY_FORM_ROWS:
            if attr_name == "sample_row_label":
                setattr(self, attr_name, self.sample_id_row.label)
            elif attr_name == "annotator_row_label":
                setattr(self, attr_name, self.annotator_row.label)
            elif attr_name == "slide_row_label":
                setattr(self, attr_name, self.slide_id_row.label)
            elif attr_name == "experiment_row_label":
                setattr(self, attr_name, self.experiment_row.label)
            else:
                setattr(self, attr_name, QLabel(label_text, self))

    def _add_identity_form_rows(self) -> None:
        """Build the optional metadata group.

        Sample and slide rows are added directly to Source. Annotator
        identity is edited in Settings and mirrored into the hidden
        annotator field for export-facing code.
        """
        self._build_optional_metadata_group()

    def _build_optional_metadata_group(self) -> None:
        # Folder-wide definitions and selected-image values share one
        # borderless disclosure. Inference fills it without opening it.
        self.optional_metadata_group = DisclosureGroup(
            "Metadata",
            "Experiment factors and selected-image acquisition metadata.",
            checked=False,
            inner=True,
            parent=self,
        )

        self.folder_scope_label = make_subsection_caption(
            "Folder", parent=self.optional_metadata_group
        )
        self.optional_metadata_group.content_layout.addWidget(self.folder_scope_label)
        folder_form_widget = QWidget(self.optional_metadata_group)
        folder_form = QFormLayout(folder_form_widget)
        folder_form.setContentsMargins(0, 0, 0, 0)
        folder_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        folder_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        # The folder's own name is the run's, shown in the header; the
        # folder block holds only what is defined across its images.
        self.factor_editor = FactorEditor(self.optional_metadata_group)
        self.factor_editor.value_changed.connect(self._on_factor_value_changed)
        self.factor_editor.factor_removed.connect(self._on_factor_removed)
        folder_form.addRow("Factors", self.factor_editor)
        self.optional_metadata_group.content_layout.addWidget(folder_form_widget)

        self.selected_image_scope_label = make_subsection_caption(
            "This image", parent=self.optional_metadata_group
        )
        allow_narrow_width(self.selected_image_scope_label)
        self.optional_metadata_group.content_layout.addWidget(self.selected_image_scope_label)
        selected_form_widget = QWidget(self.optional_metadata_group)
        self.selected_image_form = QFormLayout(selected_form_widget)
        self.selected_image_form.setContentsMargins(0, 0, 0, 0)
        self.selected_image_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.selected_image_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.selected_image_form.addRow(
            self.cohort_replicate_row_label, self.cohort_replicate_edit
        )
        self.selected_image_form.addRow(
            self.cohort_position_row_label, self.cohort_position_edit
        )
        self.optional_metadata_group.content_layout.addWidget(selected_form_widget)

        self.acquisition_metadata_group = DisclosureGroup(
            "Acquisition",
            "Microscope, objective, protocol, cell line, date, and acquisition values.",
            checked=False,
            inner=True,
            parent=self.optional_metadata_group,
        )
        self.optional_metadata_form_widget = QWidget(self.acquisition_metadata_group)
        self.optional_metadata_form = QFormLayout(self.optional_metadata_form_widget)
        self.optional_metadata_form.setContentsMargins(0, 0, 0, 0)
        self.optional_metadata_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.optional_metadata_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.acquisition_metadata_group.content_layout.addWidget(
            self.optional_metadata_form_widget
        )
        for label_attr, _label_text, field_attr in self._OPTIONAL_METADATA_FORM_ROWS:
            if field_attr in {
                "cohort_condition_edit",
                "cohort_replicate_edit",
                "cohort_position_edit",
            }:
                if field_attr == "cohort_condition_edit":
                    # Condition is edited through FactorEditor.  Keep the
                    # legacy field synchronized for package wiring without
                    # leaving unlaid child widgets visible at the section
                    # origin.
                    getattr(self, label_attr).hide()
                    getattr(self, field_attr).hide()
                continue
            self.optional_metadata_form.addRow(getattr(self, label_attr), getattr(self, field_attr))
        self.optional_metadata_group.content_layout.addWidget(self.acquisition_metadata_group)

    def _refresh_sample_id_source(self, source_string: str) -> None:
        self._sample_id_source_string = source_string
        presentation = present_source_attribution(
            "sample_id",
            "Name",
            source_string,
        )
        self.sample_id_edit.setToolTip(presentation.tooltip)
        self.sample_row_label.setText(presentation.label)

    def _refresh_slide_id_source(
        self, source_string: str, *, entered: bool = False
    ) -> None:
        self._slide_id_source_string = source_string
        self._slide_id_entered = entered
        presentation = present_source_attribution(
            "slide_id",
            "Slide",
            source_string,
        )
        self.slide_id_edit.setToolTip(presentation.tooltip)
        self.slide_row_label.setText(presentation.label)

    def _refresh_experiment_id_source(self, source_string: str) -> None:
        self._experiment_id_source_string = source_string
        presentation = present_source_attribution(
            "experiment_id",
            "Experiment",
            source_string,
        )
        self.experiment_id_edit.setToolTip(presentation.tooltip)
        self.experiment_row_label.setText(presentation.label)

    def _refresh_annotator_source(self) -> None:
        presentation = present_annotator_attribution(
            self._annotator_identity_source,
            self._annotator_origin,
        )
        self.annotator_edit.setToolTip(presentation.tooltip)
        self.annotator_row_label.setText(presentation.label)
        # The Annotator field is edited in Settings, not Load. The
        # row stays hidden; the visible affordance is the Settings
        # button driven by ``_refresh_annotator_required_affordance``.
        self.annotator_row.hide()
        self._refresh_annotator_required_affordance()

    def _refresh_annotator_required_affordance(self) -> None:
        """Show the Set-in-Settings button while the annotator field
        is empty; hide it as soon as the field carries a value.

        Reading the editor text rather than the cached preference
        means typing into the field, programmatic
        ``_set_identity_fields`` calls, and the re-ingest path all
        converge on the same answer.
        """

        annotator_widget = vars(self).get("annotator_edit")
        settings_button = vars(self).get("set_annotator_in_settings_button")
        if annotator_widget is None or settings_button is None:
            return
        settings_button.setVisible(not annotator_widget.text().strip())

    def _refresh_metadata_field_source(
        self,
        row_label: QLabel,
        edit: QLineEdit,
        base_label: str,
        source_string: str,
    ) -> None:
        presentation = present_source_attribution(
            "metadata",
            base_label,
            source_string,
        )
        edit.setToolTip(presentation.tooltip)
        row_label.setText(presentation.label)
        row_label.setProperty("provenance", False)
        row_label.style().unpolish(row_label)
        row_label.style().polish(row_label)

    @staticmethod
    def _source_after_metadata_edit(
        current_source: str,
        text: str,
    ) -> str:
        if not text:
            return ""
        if current_source in {
            "inherited_from_batch_defaults",
            "user_overridden_from_inherited",
        }:
            return "user_overridden_from_inherited"
        return "user_supplied"

    _METADATA_FIELD_SOURCE_PRESENTATION = METADATA_FIELD_SOURCE_PRESENTATION

    # ---- Cohort-metadata field helpers -----------------------------------

    # Maps cohort-metadata field names → (widget attr, row label attr,
    # source string attr) on this instance. Used by both folder-name
    # parsing (entries the parser does not capture are left untouched)
    # and sidecar import (entries absent from the sidecar are left
    # untouched). The ``condition`` field is named separately because
    # its widget uses the ``cohort_condition_*`` prefix.
    _COHORT_FIELD_MAP: ClassVar[dict[str, tuple[str, str, str]]] = {
        "objective": ("objective_edit", "objective_row_label", "_objective_source_string"),
        "microscope": ("microscope_edit", "microscope_row_label", "_microscope_source_string"),
        "protocol": ("protocol_edit", "protocol_row_label", "_protocol_source_string"),
        "cell_line": (
            "cell_line_edit",
            "cell_line_row_label",
            "_cell_line_source_string",
        ),
        "acquisition_date": (
            "acquisition_date_edit",
            "acquisition_date_row_label",
            "_acquisition_date_source_string",
        ),
        "replicate": (
            "cohort_replicate_edit",
            "cohort_replicate_row_label",
            "_cohort_replicate_source_string",
        ),
        "position": (
            "cohort_position_edit",
            "cohort_position_row_label",
            "_cohort_position_source_string",
        ),
        "glucose_mM": ("glucose_mM_edit", "glucose_mM_row_label", "_glucose_mM_source_string"),
        "insulin_nM": ("insulin_nM_edit", "insulin_nM_row_label", "_insulin_nM_source_string"),
    }

    _COHORT_CONDITION_ENTRY: tuple[str, str, str] = (
        "cohort_condition_edit",
        "cohort_condition_row_label",
        "_cohort_condition_source_string",
    )
    _COHORT_SOURCE_RECIPE_ATTRS: ClassVar[dict[str, str]] = {
        "_objective_source_string": "_objective_source_recipe_id",
        "_microscope_source_string": "_microscope_source_recipe_id",
        "_protocol_source_string": "_protocol_source_recipe_id",
        "_cell_line_source_string": "_cell_line_source_recipe_id",
        "_acquisition_date_source_string": "_acquisition_date_source_recipe_id",
        "_cohort_condition_source_string": "_cohort_condition_source_recipe_id",
        "_cohort_replicate_source_string": "_cohort_replicate_source_recipe_id",
        "_cohort_position_source_string": "_cohort_position_source_recipe_id",
        "_glucose_mM_source_string": "_glucose_mM_source_recipe_id",
        "_insulin_nM_source_string": "_insulin_nM_source_recipe_id",
    }

    # Maps the base label text for each row label attribute.
    _COHORT_ROW_BASE_LABELS: ClassVar[dict[str, str]] = {
        "objective_row_label": "Objective",
        "microscope_row_label": "Microscope",
        "protocol_row_label": "Protocol",
        "cohort_condition_row_label": "Condition",
        "cohort_replicate_row_label": "Replicate",
        "cohort_position_row_label": "Image no.",
        "glucose_mM_row_label": "Glucose (mM)",
        "insulin_nM_row_label": "Insulin (nM)",
        "acquisition_date_row_label": "Acquired",
    }

    def _refresh_cohort_field_source(
        self,
        row_label_attr: str,
        edit_attr: str,
        source: str,
    ) -> None:
        """Update row label and tooltip for a cohort-metadata field."""
        row_label: QLabel = getattr(self, row_label_attr)
        edit: QLineEdit = getattr(self, edit_attr)
        base = self._COHORT_ROW_BASE_LABELS.get(row_label_attr, row_label.text().split(" (")[0])
        self._refresh_metadata_field_source(row_label, edit, base, source)

    def _set_recipe_id_for_source_attr(
        self,
        source_attr: str,
        recipe_id: str | None,
    ) -> None:
        recipe_attr = self._COHORT_SOURCE_RECIPE_ATTRS.get(source_attr)
        if recipe_attr is not None:
            setattr(self, recipe_attr, recipe_id)

    def apply_sidecar_metadata(self, sidecar_folder: Path) -> None:
        """Apply cohort-metadata values from a ``sample_metadata.yaml`` sidecar.

        Reads the sidecar adjacent to ``sidecar_folder``. Each field in
        the sidecar overwrites the current editor value unless the annotator
        typed it: the lab's own file outranks a folder-name guess, OME-XML
        and the Leica acquisition sidecar alike. Fields whose current
        source is ``user_supplied`` are left alone so an annotator-typed
        value is never silently clobbered by a sidecar re-read.

        Silently does nothing when the sidecar file is absent.
        """
        sidecar = read_sidecar(sidecar_folder)
        if not sidecar.fields:
            return

        for group_name, (edit_attr, label_attr, source_attr) in self._COHORT_FIELD_MAP.items():
            value = sidecar.fields.get(group_name)
            if value is None:
                continue
            if getattr(self, source_attr, "") == "user_supplied":
                continue
            edit: QLineEdit = getattr(self, edit_attr)
            edit.setText(value)
            setattr(self, source_attr, "sidecar")
            self._set_recipe_id_for_source_attr(source_attr, None)
            self._refresh_cohort_field_source(label_attr, edit_attr, "sidecar")

        if "condition" in sidecar.fields:
            edit_attr, label_attr, source_attr = self._COHORT_CONDITION_ENTRY
            if getattr(self, source_attr, "") != "user_supplied":
                self.cohort_condition_edit.setText(sidecar.fields["condition"])
                setattr(self, source_attr, "sidecar")
                self._set_recipe_id_for_source_attr(source_attr, None)
                self._refresh_cohort_field_source(label_attr, edit_attr, "sidecar")

    def apply_folder_name_metadata(self, folder_name: str) -> None:
        """Pre-populate cohort-metadata fields from a folder-name regex match.

        Runs ``parse_folder_name`` on the given name.  For each captured
        group that maps to a known field, the corresponding editor is
        filled and its source label set to ``(from folder name)``.  Fields
        not captured by the matching pattern (or when no pattern matches)
        are left unchanged.  An annotator override after this call sets
        the source to ``(entered)``.
        """
        match = parse_folder_name(
            folder_name,
            user_patterns=self._load_preferences().folder_patterns,
        )
        if match is None:
            return
        for group_name, (edit_attr, label_attr, source_attr) in self._COHORT_FIELD_MAP.items():
            value = match.fields.get(group_name)
            if value is None:
                continue
            edit: QLineEdit = getattr(self, edit_attr)
            # Do not overwrite a field the annotator already populated.
            if edit.text().strip():
                continue
            edit.setText(value)
            setattr(self, source_attr, "folder_name")
            self._set_recipe_id_for_source_attr(source_attr, match.pattern_name)
            self._refresh_cohort_field_source(label_attr, edit_attr, "folder_name")
        condition = match.fields.get("condition")
        if condition is not None and not self.cohort_condition_edit.text().strip():
            self.cohort_condition_edit.setText(condition)
            self._cohort_condition_source_string = "folder_name"
            self._cohort_condition_source_recipe_id = match.pattern_name
            self._refresh_cohort_field_source(
                "cohort_condition_row_label",
                "cohort_condition_edit",
                "folder_name",
            )
        self._apply_derived_cohort_fields(match)

    def apply_grouping_tag(self, tag: str) -> None:
        """Fill the condition from the chosen folder-nesting level.

        The user picked which nesting folder names each field's group, so its
        name becomes the condition. This overwrites a condition previously
        derived from a folder name, but never one the annotator typed by hand.
        """
        if getattr(self, "_cohort_condition_source_string", "") == "user_supplied":
            return
        self.cohort_condition_edit.setText(tag)
        self._cohort_condition_source_string = "folder_name"
        self._cohort_condition_source_recipe_id = None
        self._refresh_cohort_field_source(
            "cohort_condition_row_label",
            "cohort_condition_edit",
            "folder_name",
        )

    def _cohort_entry_for_target(self, target: str) -> tuple[str, str, str] | None:
        """Return the (editor, row-label, source-string) attrs for a target."""
        if target == "condition":
            return self._COHORT_CONDITION_ENTRY
        return self._COHORT_FIELD_MAP.get(target)

    def _apply_derived_cohort_fields(self, match) -> None:
        """Fill cohort editors a recipe synthesized from captured tokens.

        Runs after the verbatim ``field_map`` and condition prefill, so a
        value lifted directly from a single capture always wins over a
        synthesized one and an annotator-typed value is never overwritten.
        Each synthesized field is attributed to
        ``folder_name_recipe_derived`` so the manifest can tell a value the
        recipe constructed from a value that appears verbatim in the folder
        name.
        """
        for target, value in match.derived_fields.items():
            entry = self._cohort_entry_for_target(target)
            if entry is None:
                continue
            edit_attr, label_attr, source_attr = entry
            edit: QLineEdit = getattr(self, edit_attr)
            if edit.text().strip():
                continue
            edit.setText(value)
            setattr(self, source_attr, "folder_name_recipe_derived")
            self._set_recipe_id_for_source_attr(source_attr, match.pattern_name)
            self._refresh_cohort_field_source(label_attr, edit_attr, "folder_name_recipe_derived")

    def _on_microscope_edited(self) -> None:
        text = self.microscope_edit.text().strip()
        src = self._source_after_metadata_edit(self._microscope_source_string, text)
        self._microscope_source_string = src
        self._microscope_source_recipe_id = None
        self._refresh_metadata_field_source(
            self.microscope_row_label, self.microscope_edit, "Microscope", src
        )

    def _on_protocol_edited(self) -> None:
        text = self.protocol_edit.text().strip()
        src = self._source_after_metadata_edit(self._protocol_source_string, text)
        self._protocol_source_string = src
        self._protocol_source_recipe_id = None
        self._refresh_metadata_field_source(
            self.protocol_row_label, self.protocol_edit, "Protocol", src
        )

    def _on_cell_line_edited(self) -> None:
        text = self.cell_line_edit.text().strip()
        src = self._source_after_metadata_edit(self._cell_line_source_string, text)
        self._cell_line_source_string = src
        self._cell_line_source_recipe_id = None
        self._refresh_metadata_field_source(
            self.cell_line_row_label, self.cell_line_edit, "Cell line", src
        )

    def _on_objective_edited(self) -> None:
        text = self.objective_edit.text().strip()
        src = self._source_after_metadata_edit(self._objective_source_string, text)
        self._objective_source_string = src
        self._objective_source_recipe_id = None
        self._refresh_metadata_field_source(
            self.objective_row_label, self.objective_edit, "Objective", src
        )

    def _on_acquisition_date_edited(self) -> None:
        text = self.acquisition_date_edit.text().strip()
        src = self._source_after_metadata_edit(
            self._acquisition_date_source_string,
            text,
        )
        self._acquisition_date_source_string = src
        self._acquisition_date_source_recipe_id = None
        self._refresh_metadata_field_source(
            self.acquisition_date_row_label, self.acquisition_date_edit, "Acquired", src
        )

    def _on_cohort_condition_edited(self) -> None:
        text = self.cohort_condition_edit.text().strip()
        src = self._source_after_metadata_edit(
            self._cohort_condition_source_string,
            text,
        )
        self._cohort_condition_source_string = src
        self._cohort_condition_source_recipe_id = None
        self._refresh_cohort_field_source(
            "cohort_condition_row_label", "cohort_condition_edit", src
        )
        self._persist_experiment_factor("condition", text)

    def _on_cohort_replicate_edited(self) -> None:
        text = self.cohort_replicate_edit.text().strip()
        src = self._source_after_metadata_edit(
            self._cohort_replicate_source_string,
            text,
        )
        self._cohort_replicate_source_string = src
        self._cohort_replicate_source_recipe_id = None
        self._refresh_cohort_field_source(
            "cohort_replicate_row_label", "cohort_replicate_edit", src
        )
        self._persist_experiment_structure("replicate", text)

    def _on_cohort_position_edited(self) -> None:
        text = self.cohort_position_edit.text().strip()
        src = self._source_after_metadata_edit(
            self._cohort_position_source_string,
            text,
        )
        self._cohort_position_source_string = src
        self._cohort_position_source_recipe_id = None
        self._refresh_cohort_field_source("cohort_position_row_label", "cohort_position_edit", src)
        self._persist_experiment_structure("field", text)

    def _experiment_store_context(
        self,
    ) -> tuple[ExperimentMetadataStore, str] | None:
        store = getattr(self, "_experiment_metadata_store", None)
        sample_id = getattr(self, "_experiment_metadata_sample_id", None)
        if store is None or sample_id is None:
            return None
        return store, sample_id

    def _persist_experiment_factor(self, key: str, value: str) -> None:
        context = self._experiment_store_context()
        if context is None:
            return
        store, sample_id = context
        try:
            if value:
                store.set_factor_value(sample_id, key, value, source="user_supplied")
            else:
                store.clear_factor_value(sample_id, key)
            manifest = store.read()
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self._restore_experiment_metadata_after_error(store, sample_id)
            self._show_experiment_metadata_error(err)
            return
        self.factor_editor.present(manifest, sample_id, store)

    def _persist_experiment_structure(self, key: str, value: str) -> None:
        context = self._experiment_store_context()
        if context is None:
            return
        store, sample_id = context
        try:
            if value:
                store.set_structure(sample_id, **{key: value})
            else:
                store.clear_structure(sample_id, key)
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self._restore_experiment_metadata_after_error(store, sample_id)
            self._show_experiment_metadata_error(err)

    def _persist_experiment_acquisition(self, key: str, value: str) -> None:
        context = self._experiment_store_context()
        if context is None:
            return
        store, sample_id = context
        try:
            if value:
                store.set_acquisition_value(
                    sample_id,
                    key,
                    value,
                    source="user_supplied",
                )
            else:
                store.clear_acquisition_value(sample_id, key)
        except EXPERIMENT_METADATA_ERROR_TYPES as err:
            self._restore_experiment_metadata_after_error(store, sample_id)
            self._show_experiment_metadata_error(err)

    def _restore_experiment_metadata_after_error(
        self,
        store: ExperimentMetadataStore,
        sample_id: str,
    ) -> None:
        """Restore the canonical row or detach unsaved values from export ports."""

        try:
            manifest = store.read()
        except EXPERIMENT_METADATA_ERROR_TYPES:
            self.present_experiment_metadata(None, None, None)
            return
        self.present_experiment_metadata(manifest, sample_id, store)

    def _show_experiment_metadata_error(self, error: Exception) -> None:
        self.error_label.setText(user_facing_failure("Metadata save", error))
        self.error_label.setVisible(True)

    def _on_factor_value_changed(self, key: str, value: str) -> None:
        if key != "condition":
            return
        with QSignalBlocker(self.cohort_condition_edit):
            self.cohort_condition_edit.setText(value)
        self._cohort_condition_source_string = "user_supplied" if value else ""
        self._cohort_condition_source_recipe_id = None
        self._refresh_cohort_field_source(
            "cohort_condition_row_label",
            "cohort_condition_edit",
            self._cohort_condition_source_string,
        )

    def _on_factor_removed(self, key: str) -> None:
        if key == "condition":
            self._on_factor_value_changed(key, "")

    def _on_glucose_mM_edited(self) -> None:
        text = self.glucose_mM_edit.text().strip()
        src = self._source_after_metadata_edit(self._glucose_mM_source_string, text)
        self._glucose_mM_source_string = src
        self._glucose_mM_source_recipe_id = None
        self._refresh_cohort_field_source("glucose_mM_row_label", "glucose_mM_edit", src)

    def _on_insulin_nM_edited(self) -> None:
        text = self.insulin_nM_edit.text().strip()
        src = self._source_after_metadata_edit(self._insulin_nM_source_string, text)
        self._insulin_nM_source_string = src
        self._insulin_nM_source_recipe_id = None
        self._refresh_cohort_field_source("insulin_nM_row_label", "insulin_nM_edit", src)

    def _cohort_fields_for_export(self) -> CohortFields:
        return CohortFields(
            condition=self.cohort_condition_edit.text(),
            condition_source=self._cohort_condition_source_string or "",
            condition_source_recipe_id=self._cohort_condition_source_recipe_id,
            replicate=self.cohort_replicate_edit.text(),
            replicate_source=self._cohort_replicate_source_string or "",
            replicate_source_recipe_id=self._cohort_replicate_source_recipe_id,
            position=self.cohort_position_edit.text(),
            position_source=self._cohort_position_source_string or "",
            position_source_recipe_id=self._cohort_position_source_recipe_id,
            objective=self.objective_edit.text(),
            objective_source=self._objective_source_string or "",
            objective_source_recipe_id=self._objective_source_recipe_id,
            acquisition_date=self.acquisition_date_edit.text(),
            acquisition_date_source=self._acquisition_date_source_string or "",
            acquisition_date_source_recipe_id=(self._acquisition_date_source_recipe_id),
            glucose_mM=self.glucose_mM_edit.text(),
            glucose_mM_source=self._glucose_mM_source_string or "",
            glucose_mM_source_recipe_id=self._glucose_mM_source_recipe_id,
            insulin_nM=self.insulin_nM_edit.text(),
            insulin_nM_source=self._insulin_nM_source_string or "",
            insulin_nM_source_recipe_id=self._insulin_nM_source_recipe_id,
        )

    def cohort_metadata_export_slots(self) -> dict[str, MetadataSlot]:
        """Read structured cohort-metadata slots for export."""

        return cohort_metadata_slots(self._cohort_fields_for_export())

    def _metadata_source_for_export(self, source_string: str | None) -> str | None:
        source = (source_string or "").strip()
        if not source:
            return None
        if source not in METADATA_SOURCE_VALUES:
            raise ValueError(
                f"metadata source {source!r} is not a sample-package "
                "metadata source"
            )
        return source

    def _recipe_id_for_export(
        self,
        *,
        source: str | None,
        recipe_id: str | None,
    ) -> str | None:
        if source in METADATA_SOURCES_WITH_OPTIONAL_RECIPE_ID:
            return recipe_id
        return None

    def top_level_metadata_export_slots(self) -> dict[str, MetadataSlot]:
        """Return structured slots for top-level SamplePackage metadata."""

        field_specs = (
            (
                "sample_id",
                self.sample_id_edit.text().strip(),
                self._sample_id_source_string,
                self._sample_id_source_recipe_id,
            ),
            (
                "slide_id",
                self.slide_id_edit.text().strip(),
                self._slide_id_source_string,
                self._slide_id_source_recipe_id,
            ),
            (
                "experiment_id",
                self.experiment_id_edit.text().strip(),
                self._experiment_id_source_string,
                self._experiment_id_source_recipe_id,
            ),
            (
                "annotator",
                self.annotator_edit.text().strip(),
                self._annotator_identity_source,
                self._annotator_source_recipe_id,
            ),
            (
                "microscope",
                self.microscope_edit.text().strip(),
                self._microscope_source_string,
                self._microscope_source_recipe_id,
            ),
            (
                "protocol",
                self.protocol_edit.text().strip(),
                self._protocol_source_string,
                self._protocol_source_recipe_id,
            ),
            (
                "cell_line",
                self.cell_line_edit.text().strip(),
                self._cell_line_source_string,
                self._cell_line_source_recipe_id,
            ),
        )
        slots: dict[str, MetadataSlot] = {}
        for field_name, value, source_string, recipe_id in field_specs:
            source = self._metadata_source_for_export(source_string)
            if not value:
                source = None
            exported_recipe_id = self._recipe_id_for_export(source=source, recipe_id=recipe_id)
            slots[field_name] = MetadataSlot(
                value or None,
                source=source,
                source_recipe_id=exported_recipe_id,
            )
        return slots

    def legacy_unattested_provenance_fields(self) -> tuple[str, ...]:
        """No metadata field blocks finalization on origin grounds.

        Per-field origin is session state behind the load-tab attribution
        badge and is not part of the on-disk schema, so a package records no
        attestation status the writer could re-demand. The annotator owns
        metadata correctness, as they own the channel bindings, so
        finalization is not gated on the ``legacy_unattested`` sentinel a
        reloaded package reads back. The empty result keeps the
        export-blocker slot in place without ever firing.
        """

        return ()

    def _clear_cohort_metadata_fields(self) -> None:
        """Reset all cohort-metadata editors and source strings to empty."""
        for _group, (edit_attr, label_attr, source_attr) in self._COHORT_FIELD_MAP.items():
            edit: QLineEdit = getattr(self, edit_attr)
            edit.setText("")
            setattr(self, source_attr, "")
            self._set_recipe_id_for_source_attr(source_attr, None)
            self._refresh_cohort_field_source(label_attr, edit_attr, "")
        self.cohort_condition_edit.setText("")
        self._cohort_condition_source_string = ""
        self._cohort_condition_source_recipe_id = None
        self._refresh_cohort_field_source("cohort_condition_row_label", "cohort_condition_edit", "")

    def _apply_tiff_metadata(self) -> None:
        source_paths = self.state.identity.source_paths
        if not source_paths:
            return
        first_tiff = None
        for p in source_paths:
            if Path(p).suffix.lower() in {".tif", ".tiff"}:
                first_tiff = Path(p)
                break
        if first_tiff is None:
            return
        meta = extract_tiff_metadata(first_tiff)
        # OME-XML has higher priority than folder-name parsing; overwrite
        # folder_name-sourced values (verbatim or recipe-synthesized) but do
        # not overwrite user_supplied ones.
        _lower_priority = {"folder_name", "folder_name_recipe_derived", ""}
        if meta.microscope_name and (
            not self.microscope_edit.text().strip()
            or self._microscope_source_string in _lower_priority
        ):
            self.microscope_edit.setText(meta.microscope_name)
            source = meta.source.get("microscope_name", "")
            self._microscope_source_string = source
            self._refresh_metadata_field_source(
                self.microscope_row_label,
                self.microscope_edit,
                "Microscope",
                source,
            )
        if meta.objective_name and (
            not self.objective_edit.text().strip()
            or self._objective_source_string in _lower_priority
        ):
            self.objective_edit.setText(meta.objective_name)
            source = meta.source.get("objective_name", "")
            self._objective_source_string = source
            self._refresh_metadata_field_source(
                self.objective_row_label,
                self.objective_edit,
                "Objective",
                source,
            )
        if meta.acquisition_date and (
            not self.acquisition_date_edit.text().strip()
            or self._acquisition_date_source_string in _lower_priority
        ):
            self.acquisition_date_edit.setText(meta.acquisition_date)
            source = meta.source.get("acquisition_date", "")
            self._acquisition_date_source_string = source
            self._refresh_metadata_field_source(
                self.acquisition_date_row_label,
                self.acquisition_date_edit,
                "Acquired",
                source,
            )

    def _apply_leica_sidecar_metadata(self) -> None:
        """Fill microscope and objective from the Leica LAS acquisition sidecar.

        The reading and the precedence rule live in the headless core
        (:func:`leica_acquisition_metadata`, :func:`sidecar_value_replaces`);
        this only writes the result into the form. A folder run reads the
        same sidecar with the same function, and since the sidecar is its
        only source for these two fields there is nothing for the sidecar
        value to outrank there. It runs before the vendor-name gap-fill, so
        the vendor name is used only when no sidecar records a model.
        """
        source_paths = self.state.identity.source_paths or ()
        if not source_paths:
            return
        active_conventions = getattr(self, "_active_conventions_list", None)
        convention_registry = tuple(active_conventions()) if callable(active_conventions) else None
        slots = leica_acquisition_metadata(
            tuple(Path(p) for p in source_paths),
            channel_conventions=convention_registry,
        )
        for field_name, edit, row_label, base_label, source_attr, recipe_attr in (
            (
                "microscope",
                self.microscope_edit,
                self.microscope_row_label,
                "Microscope",
                "_microscope_source_string",
                "_microscope_source_recipe_id",
            ),
            (
                "objective",
                self.objective_edit,
                self.objective_row_label,
                "Objective",
                "_objective_source_string",
                "_objective_source_recipe_id",
            ),
        ):
            slot = slots.get(field_name)
            if slot is None or not sidecar_value_replaces(
                edit.text(), getattr(self, source_attr, "")
            ):
                continue
            edit.setText(str(slot.value))
            setattr(self, source_attr, slot.source)
            setattr(self, recipe_attr, None)
            self._refresh_metadata_field_source(row_label, edit, base_label, slot.source)

    def _apply_loader_vendor_metadata(self) -> None:
        """Fill a blank microscope from the matched acquisition-vendor convention.

        A Leica or Keyence channel-sibling load identifies the acquisition
        vendor from the filename convention even when the TIFF carries no
        Software/OME microscope tag. The vendor name (``"Leica"``,
        ``"Keyence"``) is less specific than a folder-name token or an OME
        ``Instrument/Microscope`` model, so this is the lowest-priority
        gap-fill: it populates only a blank microscope field and never
        overwrites a value any other source supplied. On the raw-load path it
        runs after every higher-priority source has had its turn.
        """
        if self.microscope_edit.text().strip():
            return
        source_paths = self.state.identity.source_paths or ()
        if not source_paths:
            return
        active_conventions = getattr(self, "_active_conventions_list", None)
        convention_registry = tuple(active_conventions()) if callable(active_conventions) else None
        microscope = loader_vendor_microscope(
            tuple(Path(p) for p in source_paths),
            convention_registry=convention_registry,
        )
        if not microscope:
            return
        self.microscope_edit.setText(microscope)
        self._microscope_source_string = "loader_vendor"
        self._refresh_metadata_field_source(
            self.microscope_row_label,
            self.microscope_edit,
            "Microscope",
            "loader_vendor",
        )
