"""Build the sample-loader ports from the Load images tab's section.

The shell calls these once, after constructing :class:`SampleLoaderSection`,
and hands the resulting :mod:`ciliascope_napari.shared.ports.sample_loader`
ports to every consumer, so no consumer reaches into the section's widgets or
private helpers.
"""

from __future__ import annotations

from typing import Any

from ciliascope_napari.shared.ports.sample_loader import (
    SampleLoadApplicationPort,
    SampleLoaderExportPort,
)
from ciliascope_napari.surfaces.load.identity import identity_issue


def _line_edit_text_or_none(edit: Any) -> str | None:
    text = edit.text().strip()
    return text or None


def _cohort_metadata(section: Any) -> dict[str, object]:
    values: dict[str, object] = {}
    for name, getter in (
        ("microscope", lambda: _line_edit_text_or_none(section.microscope_edit)),
        ("protocol", lambda: _line_edit_text_or_none(section.protocol_edit)),
        ("cell_line", lambda: _line_edit_text_or_none(section.cell_line_edit)),
    ):
        value = getter()
        if value:
            values[name] = value
    cohort_slots = section.cohort_metadata_export_slots()
    for name in (
        "condition",
        "replicate",
        "position",
        "objective",
        "acquisition_date",
        "glucose_mM",
        "insulin_nM",
    ):
        slot = cohort_slots.get(name)
        value = None if slot is None else slot.value
        if value is not None:
            values[name] = value
    return values


def _cohort_metadata_sources(section: Any) -> dict[str, str]:
    sources: dict[str, str] = {}
    top_level = section.top_level_metadata_export_slots()
    for name in ("microscope", "protocol", "cell_line"):
        slot = top_level.get(name)
        source = None if slot is None else slot.source
        if source:
            sources[name] = str(source)
    cohort_slots = section.cohort_metadata_export_slots()
    for name in (
        "condition",
        "replicate",
        "position",
        "objective",
        "acquisition_date",
        "glucose_mM",
        "insulin_nM",
    ):
        slot = cohort_slots.get(name)
        source = None if slot is None else slot.source
        if source:
            sources[name] = str(source)
    return sources


def sample_loader_export_port_from_sample_loader(
    section: Any,
) -> SampleLoaderExportPort:
    return SampleLoaderExportPort(
        current_sample_id=lambda: section.sample_id_edit.text(),
        current_sample_id_is_present=(
            lambda: bool(section.sample_id_edit.text().strip())
        ),
        sample_id_changed=section.sample_id_edit.textChanged,
        current_slide_id=lambda: section.slide_id_edit.text().strip(),
        slide_id_changed=section.slide_id_edit.textChanged,
        current_experiment_id=lambda: _line_edit_text_or_none(section.experiment_id_edit),
        current_annotator=lambda: section.annotator_edit.text().strip(),
        annotator_changed=section.annotator_edit.textChanged,
        current_identity_issue=lambda: identity_issue(
            annotator=section.annotator_edit.text().strip(),
            slide_id=section.slide_id_edit.text().strip(),
        ),
        current_pixel_size_um=lambda: section.pixel_size_um_spin.value(),
        current_pixel_size_um_exact=section.current_pixel_size_um_exact,
        current_pixel_size_um_source=lambda: section.pixel_size_um_source,
        pixel_size_changed=section.pixel_size_um_spin.valueChanged,
        pixel_size_plausibility_unresolved=lambda: bool(
            section.state.pixel_size.plausibility_unresolved
        ),
        pixel_size_plausibility_message=lambda: (
            section.state.pixel_size.plausibility_message
        ),
        current_microscope=lambda: _line_edit_text_or_none(section.microscope_edit),
        microscope_changed=section.microscope_edit.textChanged,
        current_protocol=lambda: _line_edit_text_or_none(section.protocol_edit),
        protocol_changed=section.protocol_edit.textChanged,
        current_cell_line=lambda: _line_edit_text_or_none(section.cell_line_edit),
        cell_line_changed=section.cell_line_edit.textChanged,
        current_acquisition_date=lambda: _line_edit_text_or_none(
            section.acquisition_date_edit
        ),
        acquisition_date_changed=section.acquisition_date_edit.textChanged,
        current_cohort_metadata=lambda: _cohort_metadata(section),
        current_cohort_metadata_sources=lambda: _cohort_metadata_sources(section),
        top_level_metadata_export_slots=section.top_level_metadata_export_slots,
        cohort_metadata_export_slots=section.cohort_metadata_export_slots,
        legacy_unattested_provenance_fields=section.legacy_unattested_provenance_fields,
        has_role_conflict=section.has_role_conflict,
        has_unresolved_unassigned_channels=(
            section.has_unresolved_unassigned_channels
        ),
        contested_unset_channel_indices=section.contested_unset_channel_indices,
        acknowledged_unidentified_channel_indices=(
            section.acknowledged_unidentified_channel_indices
        ),
        acknowledged_unidentified_channel_filenames=(
            section.acknowledged_unidentified_channel_filenames
        ),
        pixel_size_conflict_unresolved=lambda: bool(
            section.state.pixel_size.conflict_unresolved
        ),
        pixel_size_follows_the_folders_choice=section.pixel_size_follows_the_folders_choice,
    )


def _current_fov_identity(section: Any) -> str | None:
    """Name the loaded field of view within a multi-FOV folder.

    The identity is hashed into the source fingerprint, so an index that
    does not name a field in the survey raises ``ValueError`` rather than
    producing an identity for no real field. The working-copy fingerprint
    checks treat that error as "source cannot be identified". Single-FOV
    folders and plain file loads have no FOV identity.
    """
    survey = getattr(section, "_folder_survey", None)
    if survey is None or len(survey.fov_groups) <= 1:
        return None
    index = int(section._current_fov_index())
    if not 0 <= index < len(survey.fov_groups):
        raise ValueError(
            f"field-of-view index {index} is outside the "
            f"{len(survey.fov_groups)} fields of view in the loaded folder"
        )
    return f"fov:{index}:{survey.fov_groups[index].prefix}"


_FOV_PERSISTED_COHORT_FIELDS = (
    "microscope",
    "objective",
    "protocol",
    "cell_line",
    "acquisition_date",
    "condition",
    "replicate",
    "glucose_mM",
    "insulin_nM",
)


def _cohort_field_entry(section: Any, field_name: str) -> tuple[str, str, str]:
    if field_name == "condition":
        return section._COHORT_CONDITION_ENTRY
    return section._COHORT_FIELD_MAP[field_name]


def _user_supplied_fov_metadata(section: Any) -> dict[str, str]:
    values: dict[str, str] = {}
    if (
        getattr(section, "_slide_id_entered", False)
        and section.slide_id_edit.text().strip()
    ):
        values["slide_id"] = section.slide_id_edit.text().strip()
    for field_name in _FOV_PERSISTED_COHORT_FIELDS:
        edit_attr, _label_attr, source_attr = _cohort_field_entry(
            section, field_name
        )
        if getattr(section, source_attr, "") != "user_supplied":
            continue
        value = getattr(section, edit_attr).text().strip()
        if value:
            values[field_name] = value
    return values


def _apply_user_supplied_fov_metadata(
    section: Any, values: dict[str, str]
) -> None:
    if "slide_id" in values:
        section._set_identity_fields(
            slide_id=values["slide_id"],
            slide_source="user_supplied",
            slide_entered=True,
        )
    fields = []
    for field_name in _FOV_PERSISTED_COHORT_FIELDS:
        if field_name not in values:
            continue
        edit_attr, label_attr, source_attr = _cohort_field_entry(
            section, field_name
        )
        fields.append(
            (
                field_name,
                edit_attr,
                label_attr,
                source_attr,
                values[field_name],
            )
        )
    previous_signal_states = []
    for _field_name, edit_attr, _label_attr, _source_attr, _value in fields:
        edit = getattr(section, edit_attr)
        previous_signal_states.append(edit.blockSignals(True))
    try:
        for field_name, edit_attr, label_attr, source_attr, value in fields:
            edit = getattr(section, edit_attr)
            edit.setText(value)
            setattr(section, source_attr, "user_supplied")
            if field_name == "condition":
                section._refresh_cohort_field_source(
                    label_attr, edit_attr, "user_supplied"
                )
            else:
                base_label = section._COHORT_ROW_BASE_LABELS.get(label_attr, "")
                section._refresh_metadata_field_source(
                    getattr(section, label_attr),
                    edit,
                    base_label,
                    "user_supplied",
                )
    finally:
        for (
            _field_name,
            edit_attr,
            _label_attr,
            _source_attr,
            _value,
        ), was_blocked in zip(fields, previous_signal_states, strict=True):
            edit = getattr(section, edit_attr)
            edit.blockSignals(was_blocked)
    if "microscope" in values:
        section.state.cohort_metadata.update_microscope(values["microscope"])
    if "protocol" in values:
        section.state.cohort_metadata.update_protocol(values["protocol"])
    if "cell_line" in values:
        section.state.cohort_metadata.update_cell_line(values["cell_line"])


def _load_fov_at_index(section: Any, index: int) -> bool:
    return bool(section._load_fov_at_index(index))


def _update_fov_navigation_state(section: Any) -> None:
    section._update_nav_button_states()


def _activate_fov_index(section: Any, index: int) -> None:
    section._fov_index = int(index)
    section._update_nav_button_states()


def sample_load_application_port_from_sample_loader(
    section: Any,
) -> SampleLoadApplicationPort:
    return SampleLoadApplicationPort(
        refresh_after_sample_loaded=(
            lambda **kwargs: section.on_sample_loaded(**kwargs)
        ),
        has_user_supplied_annotator=(
            lambda: section.has_user_supplied_annotator()
        ),
        identity_fields_are_populating=(
            lambda: section.identity_fields_are_populating
        ),
        reset_calibration=lambda **kwargs: section.reset_calibration(**kwargs),
        active_convention=lambda: section._active_convention(),
        active_conventions=lambda: tuple(section._active_conventions_list()),
        show_convention_in_force=(
            lambda convention: section._show_convention_in_force(convention)
        ),
        retire_previous_sample=(
            lambda **kwargs: section._retire_previous_sample(**kwargs)
        ),
        apply_loaded_sample=lambda loaded: section._apply_loaded_sample(loaded),
        load_fov_at_index=lambda index: _load_fov_at_index(section, index),
        activate_fov_index=lambda index: _activate_fov_index(section, index),
        update_fov_navigation_state=lambda: _update_fov_navigation_state(section),
        sample_load_viewer=lambda: section._sample_load_viewer(),
        current_marker_colormaps=lambda: section._current_marker_colormaps(),
        current_marker_gamma=lambda: section._current_marker_gamma(),
        current_marker_contrast_percentiles=(
            lambda: section._current_marker_contrast_percentile_overrides()
        ),
        apply_package_identity=(
            lambda **kwargs: section.apply_package_identity(**kwargs)
        ),
        current_annotator_source=lambda: getattr(
            section,
            "_annotator_identity_source",
            None,
        ),
        current_annotator_origin=lambda: getattr(
            section,
            "_annotator_origin",
            None,
        ),
        apply_annotator_identity=(
            lambda **kwargs: section._set_identity_fields(**kwargs)
        ),
        current_user_supplied_fov_metadata=(
            lambda: _user_supplied_fov_metadata(section)
        ),
        apply_user_supplied_fov_metadata=(
            lambda values: _apply_user_supplied_fov_metadata(section, values)
        ),
        apply_loaded_pixel_size=(
            lambda **kwargs: section.apply_loaded_pixel_size(**kwargs)
        ),
        pixel_size_in_use=lambda: section.pixel_size_in_use(),
        keep_pixel_size_in_use=lambda kept: section.keep_pixel_size_in_use(kept),
        populate_channel_markers=lambda: section.populate_channel_markers(),
        current_fov_identity=lambda: _current_fov_identity(section),
        fail=lambda message: section._fail(message),
    )
