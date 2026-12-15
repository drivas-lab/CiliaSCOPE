"""Cilium model picker state for Find objects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from qtpy.QtCore import Qt

from ciliascope.inference.profiles.artifact_registry import AvailableCiliumProfile
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.surfaces.run.profile_resolver import (
    CiliumProfileResolver,
    _unavailable_reason_text,
)
from ciliascope_napari.surfaces.run.records import CiliumProfileFallback
from ciliascope_napari.surfaces.run.profile_presentation import profile_tooltip

_CILIUM_PROFILE_TOOLTIP_PROPERTY = "ciliascope_base_tooltip"
# What an empty cilium picker shows, rather than a blank box: no model is
# installed, or none of the installed ones could be read.
_NO_CILIUM_MODEL = "No cilium model installed"
_NO_READABLE_CILIUM_MODEL = "No readable cilium model"


@dataclass(frozen=True)
class CiliumProfileSelectorPorts:
    cilium_model_combo: Any
    resolver: CiliumProfileResolver
    state: AnnotationState
    preference_signals: object | None
    cilium_runner_factory_available: Callable[[], bool]
    refresh_cilium_filter_summary: Callable[[], None]
    refresh_cilium_button: Callable[[], None]
    refresh_cilium_replace_button: Callable[[], None]
    cilium_profile_fallback_setter: Callable[[CiliumProfileFallback | None], None]


class CiliumProfileSelectorCoordinator:
    """Synchronize the cilium model picker with preferences and state."""

    def __init__(self, ports: CiliumProfileSelectorPorts) -> None:
        self._ports = ports

    def refresh_model_combo(
        self,
        *,
        cilium_predicted_companion_role: str,
        load_preferences: Callable[[], Any],
        preserve_current_selection: bool = True,
    ) -> None:
        ports = self._ports
        combo = ports.cilium_model_combo
        if ports.cilium_runner_factory_available():
            combo.blockSignals(True)
            combo.clear()
            combo.blockSignals(False)
            combo.setVisible(False)
            combo.setEnabled(False)
            _set_combo_tooltip_with_selection(combo, "")
            ports.refresh_cilium_filter_summary()
            return

        previous_id = combo.currentData() if preserve_current_selection else None
        recorded_id = ports.state.prediction.prediction_source_model_ids.get(
            cilium_predicted_companion_role
        )
        available_profiles, discovery_errors = (
            ports.resolver._discover_cilium_profiles()
        )
        runnable_ids = tuple(
            profile.profile_id
            for profile in available_profiles
            if not profile.unavailable_reasons
        )
        preferred_id = load_preferences().cilium_profile_id
        desired_id = ports.resolver._preferred_cilium_profile_id(
            available_profiles=available_profiles,
            available_ids=runnable_ids,
            recorded_id=recorded_id,
            preferred_id=preferred_id,
            previous_id=previous_id if isinstance(previous_id, str) else None,
        )
        recorded_profile_warning = self.recorded_profile_warning(
            recorded_id=recorded_id,
            available_profiles=available_profiles,
            desired_id=desired_id,
        )

        combo.blockSignals(True)
        combo.clear()
        if runnable_ids and desired_id is None:
            combo.addItem("Choose a cilium model...", None)
        if not available_profiles:
            combo.addItem(
                _NO_READABLE_CILIUM_MODEL if discovery_errors else _NO_CILIUM_MODEL, None
            )
        for profile in available_profiles:
            # The name alone; the status is the entry's tooltip.
            combo.addItem(profile.display_name, profile.profile_id)
            index = combo.count() - 1
            combo.setItemData(index, profile_tooltip(
                profile.display_name, profile.model_status, profile.unavailable_reasons, profile.held_out_note,
            ), Qt.ItemDataRole.ToolTipRole)
            reason = _unavailable_reason_text(profile.unavailable_reasons)
            if reason is not None:
                item = combo.model().item(index)
                if item is not None:
                    item.setEnabled(False)
        if desired_id is not None:
            index = combo.findData(desired_id)
            if index >= 0:
                combo.setCurrentIndex(index)
        elif runnable_ids:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

        combo.setVisible(True)
        if runnable_ids:
            combo.setEnabled(True)
            tooltip = (
                "Choose a cilium model before finding cilia." if desired_id is None else ""
            )
            if recorded_profile_warning is not None:
                tooltip = f"{tooltip} {recorded_profile_warning}".strip()
            if discovery_errors:
                tooltip = (
                    f"{tooltip} Not readable: "
                    f"{some_names(discovery_errors, shown=TOOLTIP_NAMES_SHOWN, separator='; ')}"
                ).strip()
            _set_combo_tooltip_with_selection(combo, tooltip)
        elif available_profiles:
            combo.setEnabled(True)
            selected_profile = ports.resolver._selected_cilium_profile()
            selected_reason = (
                None
                if selected_profile is None
                else _unavailable_reason_text(selected_profile.unavailable_reasons)
            )
            # The selected model's own entry already says why it cannot run;
            # only with nothing selected does the picker say it for them all.
            _set_combo_tooltip_with_selection(
                combo,
                ""
                if selected_reason is not None
                else "The installed cilium models can't run on this computer.",
            )
        else:
            combo.setEnabled(False)
            discovery_issue = some_names(discovery_errors, shown=TOOLTIP_NAMES_SHOWN, separator="; ")
            _set_combo_tooltip_with_selection(
                combo,
                discovery_issue or "No cilium models are installed.",
            )
        ports.refresh_cilium_filter_summary()

    def recorded_profile_fallback(
        self,
        *,
        recorded_id: str | None,
        available_profiles: tuple[AvailableCiliumProfile, ...],
        desired_id: str | None,
    ) -> CiliumProfileFallback | None:
        return self._ports.resolver._recorded_cilium_profile_fallback(
            recorded_id=recorded_id,
            available_profiles=available_profiles,
            desired_id=desired_id,
        )

    def recorded_profile_warning(
        self,
        *,
        recorded_id: str | None,
        available_profiles: tuple[AvailableCiliumProfile, ...],
        desired_id: str | None,
    ) -> str | None:
        ports = self._ports
        result = ports.resolver._recorded_cilium_profile_warning(
            recorded_id=recorded_id,
            available_profiles=available_profiles,
            desired_id=desired_id,
        )
        ports.cilium_profile_fallback_setter(ports.resolver._cilium_profile_fallback)
        return result

    def on_selection_changed(
        self,
        *,
        load_preferences: Callable[[], Any],
        update_preferences: Callable[..., None],
    ) -> None:
        ports = self._ports
        ports.resolver._cilium_runner_cache = None
        self.remember_selection(
            load_preferences=load_preferences,
            update_preferences=update_preferences,
        )
        ports.refresh_cilium_filter_summary()
        ports.refresh_cilium_button()
        ports.refresh_cilium_replace_button()
        _refresh_combo_tooltip_selection(ports.cilium_model_combo)

    def remember_selection(
        self,
        *,
        load_preferences: Callable[[], Any],
        update_preferences: Callable[..., None],
    ) -> None:
        ports = self._ports
        profile_id = ports.resolver._selected_cilium_profile_id()
        if profile_id is None:
            return
        prefs = load_preferences()
        if prefs.cilium_profile_id == profile_id:
            return
        update_preferences(cilium_profile_id=profile_id)


def _set_combo_tooltip_with_selection(combo: Any, tooltip: str) -> None:
    combo.setProperty(_CILIUM_PROFILE_TOOLTIP_PROPERTY, tooltip)
    _refresh_combo_tooltip_selection(combo)


def _refresh_combo_tooltip_selection(combo: Any) -> None:
    """The picker's tooltip: what stands in the way, then the selected
    model's name and status."""

    tooltip = str(combo.property(_CILIUM_PROFILE_TOOLTIP_PROPERTY) or "")
    details = combo.currentData(Qt.ItemDataRole.ToolTipRole)
    if details:
        tooltip = f"{tooltip}\n{details}".strip()
    combo.setToolTip(tooltip)
