"""Cilium filter profile defaults and Run-tab control state."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    NNUNET_CILIUM_ARTIFACT_FORMAT,
)
from ciliascope.contracts.cilium_detection_bounds import (
    MAXIMUM_CILIUM_LENGTH_UM,
    MINIMUM_CILIUM_LENGTH_UM,
    CiliumLengthBounds,
)
from ciliascope.errors import InputRefusal
from ciliascope.inference.profiles.artifact_registry import AvailableCiliumProfile
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.session_signals import should_reseed_default
from ciliascope_napari.surfaces.run.helpers import (
    _config_non_negative_float,
    _config_positive_float,
)
from ciliascope_napari.surfaces.run.records import CiliumFilterDefaults
from ciliascope_napari.surfaces.run.profile_resolver import CiliumProfileResolver
from ciliascope_napari.shared.copy.failure_text import user_facing_failure

_LOG = logging.getLogger("ciliascope_napari")
# What a disabled filter control says when the model's settings file lacks
# a value the filters need; the missing key goes to the log.
_INCOMPLETE_SETTINGS = "This cilium model's settings file is incomplete; its filters can't be edited."
from ciliascope.io.yaml_files import read_yaml_document
from ciliascope.preferences.preferences_model import (
    CILIUM_FILTER_THRESHOLD_NAMES,
    CiliumFilterThresholds,
)


def _shown_length_span(params: Any) -> tuple[float, float]:
    """The floor and ceiling the two length controls show for ``params``.

    A bound no profile has seeded shows its documented default. The pair is
    not checked here: a ceiling at or under the floor is refused when a run
    asks for the span, with the two values named.
    """

    floor = params.min_cilium_length_um
    ceiling = params.max_cilium_length_um
    return (
        MINIMUM_CILIUM_LENGTH_UM if floor is None else float(floor),
        MAXIMUM_CILIUM_LENGTH_UM if ceiling is None else float(ceiling),
    )


# The two thresholds that make the cilium length span.
_LENGTH_SPAN_NAMES = ("min_cilium_length_um", "max_cilium_length_um")


class CiliumFilterDefaultsUnavailable(FileNotFoundError):
    """The selected profile has no editable cilium-filter defaults."""


@dataclass(frozen=True)
class CiliumFilterControlPorts:
    min_major_spin: Any
    min_aspect_spin: Any
    min_area_spin: Any
    min_mean_intensity_spin: Any
    min_length_spin: Any
    max_length_spin: Any
    # Shows a length span in the two length controls at once, so neither
    # control's limit, which follows the other's value, clamps the span.
    show_length_span: Callable[[float, float], None]
    revert_button: Any
    state: AnnotationState
    resolver: CiliumProfileResolver
    cilium_runner_factory_available: Callable[[], bool]
    load_preferences: Callable[[], Any]
    update_preferences: Callable[..., None]


class CiliumFilterControlCoordinator:
    """Synchronize the cilium filter controls with the selected model's defaults."""

    def __init__(self, ports: CiliumFilterControlPorts) -> None:
        self._ports = ports
        self._profile_id: str | None = None
        self._profile_defaults: CiliumFilterDefaults | None = None
        self._profile_error: str | None = None
        self._syncing_controls = False
        # What each control says about itself, read the first time the
        # controls are enabled or disabled, so an enabled control shows it
        # again after a disabled one showed why it was disabled.
        self._own_tooltips: dict[int, str] | None = None
        self._thresholds_enabled = True
        self._length_span_enabled = True
        # Whether there is a cilium model the filters would apply to.
        self._has_a_model = True

    def _filter_spins(self) -> tuple[Any, ...]:
        ports = self._ports
        return (
            ports.min_major_spin,
            ports.min_aspect_spin,
            ports.min_area_spin,
            ports.min_mean_intensity_spin,
            ports.min_length_spin,
            ports.max_length_spin,
        )

    def _spin_for(self, name: str) -> Any:
        ports = self._ports
        return {
            "min_major_diameter_um": ports.min_major_spin,
            "min_aspect_ratio": ports.min_aspect_spin,
            "min_object_area_um2": ports.min_area_spin,
            "min_mean_intensity": ports.min_mean_intensity_spin,
            "min_cilium_length_um": ports.min_length_spin,
            "max_cilium_length_um": ports.max_length_spin,
        }[name]

    @property
    def profile_error(self) -> str | None:
        return self._profile_error

    def has_a_model(self) -> bool:
        """Whether a cilium model is chosen and installed for the filters to apply to.

        Without one the controls would show numbers no model set, so the
        page does not show them.
        """

        return self._has_a_model

    def refresh_summary(self) -> None:
        ports = self._ports
        profile_id = ports.resolver._selected_cilium_profile_id()
        if profile_id is None:
            self._profile_id = None
            self._profile_defaults = None
            self._profile_error = None
            self._has_a_model = ports.cilium_runner_factory_available()
            if not ports.cilium_runner_factory_available():
                self.clear_state()
            self.set_controls_enabled(
                ports.cilium_runner_factory_available(),
                "Choose a cilium model to edit its filters.",
            )
            self.sync_controls_from_state()
            return
        profile = next(
            (
                item
                for item in ports.resolver._available_cilium_profiles()
                if item.profile_id == profile_id
            ),
            None,
        )
        if profile is None:
            self._profile_id = None
            self._profile_defaults = None
            self._profile_error = (
                "The selected cilium model is not installed."
            )
            self._has_a_model = False
            self.clear_state()
            self.set_controls_enabled(
                False,
                self._profile_error,
            )
            self.sync_controls_from_state()
            return
        self._has_a_model = True
        try:
            defaults = self.read_defaults(profile)
        except Exception as exc:
            # The defaults readers refuse an unusable profile file with a
            # sentence naming the key, raised as InputRefusal; that key is for
            # the log, and the control says the file is incomplete. Anything
            # else goes through the failure helper.
            if isinstance(exc, InputRefusal):
                _LOG.warning("cilium filter defaults of %s not read: %s", profile_id, exc)
                tooltip = _INCOMPLETE_SETTINGS
            else:
                tooltip = user_facing_failure("Cilium filter defaults read", exc)
            self._profile_error = None if isinstance(exc, FileNotFoundError) else tooltip
            self.clear_state()
            # The length span does not come from the model, and the harness
            # holds this model's cilia to it as to any other, so it stays
            # settable, and kept for this model, without the model's
            # thresholds.
            if profile_id != self._profile_id:
                self._ports.state.filter_params.update_cilium_filter(
                    min_cilium_length_um=None, max_cilium_length_um=None
                )
                self._apply_saved_thresholds(profile_id, names=_LENGTH_SPAN_NAMES)
            self._profile_id = profile_id
            self._profile_defaults = None
            self.set_controls_enabled(False, tooltip, length_span_enabled=True)
            self.sync_controls_from_state()
            return
        self._profile_error = None
        if profile_id != self._profile_id:
            self.apply_defaults(defaults)
            self._apply_saved_thresholds(profile_id)
        self._profile_id = profile_id
        self._profile_defaults = defaults
        self.set_controls_enabled(
            True,
            "Filters for the next time cilia are found.",
        )
        self.sync_controls_from_state()

    def read_defaults(
        self,
        profile: AvailableCiliumProfile,
    ) -> CiliumFilterDefaults:
        if profile.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT:
            return self._read_conditioned_defaults(profile)
        if profile.artifact_format == NNUNET_CILIUM_ARTIFACT_FORMAT:
            return self._read_nnunet_defaults()
        raise CiliumFilterDefaultsUnavailable(
            f"no cilium filter defaults are read for {profile.artifact_format!r} models"
        )

    @staticmethod
    def _read_nnunet_defaults() -> CiliumFilterDefaults:
        """Filter defaults for an nnU-Net cilium model.

        An nnU-Net pack ships the semantic network only; the mask-to-instance
        morphology thresholds are not stored per-pack. They come from the fixed
        cilium instance filter ("filtered") the fold re-scorer and benchmark
        adapter apply, so the interactive run
        starts from the same documented thresholds the scored evaluation used,
        rather than a value invented here. The user can still adjust them for a
        given run.
        """

        from ciliascope.inference.runners.nnunet_cilium_runner import default_instance_filter_kwargs

        knobs = default_instance_filter_kwargs()
        return CiliumFilterDefaults(
            min_major_diameter_um=knobs["min_max_diameter_um"],
            min_aspect_ratio=knobs["min_aspect_ratio"],
            min_object_area_um2=knobs["min_object_area_um2"],
            min_mean_intensity=knobs["min_mean_intensity"],
        )

    def _read_conditioned_defaults(
        self,
        profile: AvailableCiliumProfile,
    ) -> CiliumFilterDefaults:
        manifest_path = profile.model_dir / "model.yaml"
        manifest = read_yaml_document(manifest_path)
        filter_settings = (
            manifest.get("filter_settings") if isinstance(manifest, dict) else None
        )
        if filter_settings is None:
            raise CiliumFilterDefaultsUnavailable(
                "conditioned cilium model.yaml has no filter_settings block"
            )
        if not isinstance(filter_settings, dict):
            raise InputRefusal("selected profile has no readable filter_settings block")
        missing = [
            key
            for key in (
                "min_max_diameter_um",
                "min_aspect_ratio",
                "min_object_area_um2",
            )
            if key not in filter_settings
        ]
        if missing:
            raise InputRefusal(
                "selected profile filter_settings missing " + ", ".join(sorted(missing))
            )
        return CiliumFilterDefaults(
            min_major_diameter_um=_config_non_negative_float(
                filter_settings["min_max_diameter_um"],
                name="min_max_diameter_um",
            ),
            min_aspect_ratio=_config_non_negative_float(
                filter_settings["min_aspect_ratio"],
                name="min_aspect_ratio",
            ),
            min_object_area_um2=_config_positive_float(
                filter_settings["min_object_area_um2"],
                name="min_object_area_um2",
            ),
            min_mean_intensity=_config_non_negative_float(
                filter_settings.get("min_mean_intensity", 0.0),
                name="min_mean_intensity",
            ),
        )

    def apply_defaults(
        self,
        defaults: CiliumFilterDefaults,
    ) -> None:
        self._ports.state.filter_params.apply_profile_cilium_defaults(
            min_major_diameter_um=defaults.min_major_diameter_um,
            min_aspect_ratio=defaults.min_aspect_ratio,
            min_object_area_um2=defaults.min_object_area_um2,
            min_mean_intensity=defaults.min_mean_intensity,
            min_cilium_length_um=defaults.min_cilium_length_um,
            max_cilium_length_um=defaults.max_cilium_length_um,
        )

    def _apply_saved_thresholds(
        self, profile_id: str, *, names: tuple[str, ...] = CILIUM_FILTER_THRESHOLD_NAMES
    ) -> None:
        """Put the thresholds saved for ``profile_id`` over the model's defaults.

        Thresholds are saved per cilium model, so a model shows and runs
        with the values set for it in this panel, in this run or an earlier
        one, and a threshold never set for it stays at the model's default.
        Choosing another model and coming back finds them as they were.
        """
        saved = self._ports.load_preferences().cilium_filter_thresholds_for(profile_id)
        values = {name: value for name, value in saved.set_values().items() if name in names}
        if values:
            self._ports.state.filter_params.update_cilium_filter(**values)

    def _save_thresholds(self, profile_id: str, thresholds: CiliumFilterThresholds) -> None:
        """Store ``thresholds`` as the ones set for ``profile_id``; empty ones forget them."""
        prefs = self._ports.load_preferences()
        updated = prefs.with_cilium_filter_thresholds(profile_id, thresholds)
        if updated.cilium_filter_thresholds_by_model != prefs.cilium_filter_thresholds_by_model:
            self._ports.update_preferences(
                cilium_filter_thresholds_by_model=updated.cilium_filter_thresholds_by_model
            )

    def clear_state(self) -> None:
        """Forget the model's thresholds; the length span set here is kept.

        The span is not a property of a model, so a model whose thresholds
        cannot be read, or no model, does not take the span the person set
        back to its default.
        """

        self._ports.state.filter_params.clear_cilium_model_thresholds()

    def set_controls_enabled(
        self,
        enabled: bool,
        tooltip: str,
        *,
        length_span_enabled: bool | None = None,
    ) -> None:
        """Enable or disable the controls; the length span may differ from the thresholds.

        ``length_span_enabled`` defaults to ``enabled``. The thresholds a
        disabled control shows are not read into the run's filter state.
        """

        if self._own_tooltips is None:
            self._own_tooltips = {
                id(widget): widget.toolTip() for widget in self._filter_spins()
            }
        span_enabled = enabled if length_span_enabled is None else length_span_enabled
        self._thresholds_enabled = bool(enabled)
        self._length_span_enabled = bool(span_enabled)
        length_spins = (self._ports.min_length_spin, self._ports.max_length_spin)
        for widget in self._filter_spins():
            on = span_enabled if widget in length_spins else enabled
            widget.setEnabled(on)
            # An enabled control says what it does; a disabled one says why
            # it is disabled.
            own = self._own_tooltips.get(id(widget), "")
            widget.setToolTip(own if on and own else tooltip)
        can_revert = enabled and self._profile_defaults is not None
        self._ports.revert_button.setEnabled(can_revert)
        self._ports.revert_button.setToolTip(tooltip)

    def sync_controls_from_state(self) -> None:
        ports = self._ports
        params = ports.state.filter_params.cilium_filter
        self._syncing_controls = True
        try:
            ports.min_major_spin.setValue(float(params.min_major_diameter_um or 0.0))
            ports.min_aspect_spin.setValue(float(params.min_aspect_ratio or 0.0))
            ports.min_area_spin.setValue(float(params.min_object_area_um2 or 0.0))
            ports.min_mean_intensity_spin.setValue(
                float(params.min_mean_intensity or 0.0)
            )
            ports.show_length_span(*_shown_length_span(params))
        finally:
            self._syncing_controls = False

    def on_filter_changed(self) -> None:
        """Take the controls' values into the run's filter state, and keep what the user changed.

        A threshold is saved, for the selected model, only for a control
        whose value differs from the one the panel showed before, which is
        the control that was just edited. The other three hold whatever
        they were last given and say nothing about what the user wants:
        saved, each would replace a value set from elsewhere in the
        meantime with the one the panel happened to show. With no model
        selected there is no model to keep a threshold for, and the value
        is used for the next run only.
        """
        if self._syncing_controls:
            return
        ports = self._ports
        shown = ports.state.filter_params.cilium_filter
        shown_floor, shown_ceiling = _shown_length_span(shown)
        # What each control showed, as ``sync_controls_from_state`` sets it.
        before = {
            "min_major_diameter_um": float(shown.min_major_diameter_um or 0.0),
            "min_aspect_ratio": float(shown.min_aspect_ratio or 0.0),
            "min_object_area_um2": float(shown.min_object_area_um2 or 0.0),
            "min_mean_intensity": float(shown.min_mean_intensity or 0.0),
            "min_cilium_length_um": shown_floor,
            "max_cilium_length_um": shown_ceiling,
        }
        # Only an enabled control is read: a disabled one shows a placeholder,
        # not a value anyone set.
        now = {
            name: float(self._spin_for(name).value())
            for name in CILIUM_FILTER_THRESHOLD_NAMES
            if (
                self._length_span_enabled
                if name in _LENGTH_SPAN_NAMES
                else self._thresholds_enabled
            )
        }
        if not now:
            return
        ports.state.filter_params.update_cilium_filter(**now)
        if self._profile_id is None:
            return
        # A control shows its value rounded to its decimals, so a model
        # default it rounds (an area converted from pixels) is not an edit.
        edited = {
            name: value
            for name, value in now.items()
            if value != round(before[name], self._spin_for(name).decimals())
        }
        if not edited:
            return
        saved = ports.load_preferences().cilium_filter_thresholds_for(self._profile_id)
        self._save_thresholds(self._profile_id, replace(saved, **edited))

    def on_default_preference_changed(
        self,
        model_id: str,
        name: str,
        old_value: object,
        new_value: object,
    ) -> None:
        """Show a threshold saved elsewhere for the selected model, and use it for the next run.

        Only a threshold saved for the model selected here is taken up. It is
        taken up when the panel still holds what stood for it before the
        change: the earlier saved value, or, when there was none, the
        model's default. A saved threshold that was forgotten returns
        the panel to the model's default on the same condition. A value the
        user dialled for this run and that was not saved is left alone. Only
        the one threshold changes: the others keep what the run's filter
        state holds, whether or not their controls can show it.
        """
        ports = self._ports
        if model_id != self._profile_id or name not in CILIUM_FILTER_THRESHOLD_NAMES:
            return
        model_default = self._model_default(name)
        if new_value is None:
            if model_default is None:
                return
            new_value = model_default
        spin = self._spin_for(name)
        stood_before = old_value if old_value is not None else model_default
        if not should_reseed_default(
            override_active=False,
            current_value=getattr(ports.state.filter_params.cilium_filter, name),
            old_default=stood_before,
            editor=spin,
        ):
            return
        if name in _LENGTH_SPAN_NAMES:
            # One bound taken up beside the other as the run's state holds it
            # must still make a span, or the controls, which cannot show a
            # ceiling at or under the floor, would show another span than the
            # one a run would use. Such a bound is not taken up.
            floor, ceiling = _shown_length_span(ports.state.filter_params.cilium_filter)
            if name == "min_cilium_length_um":
                floor = float(new_value)
            else:
                ceiling = float(new_value)
            if ceiling <= floor:
                return
        ports.state.filter_params.update_cilium_filter(**{name: float(new_value)})
        self.sync_controls_from_state()

    def _model_default(self, name: str) -> float | None:
        """The value ``name`` takes when nothing was saved for the selected model.

        The length span's is the documented one whatever the model; a model
        threshold's is the model's own, or ``None`` when its defaults could
        not be read.
        """

        if name == "min_cilium_length_um":
            return MINIMUM_CILIUM_LENGTH_UM
        if name == "max_cilium_length_um":
            return MAXIMUM_CILIUM_LENGTH_UM
        if self._profile_defaults is None:
            return None
        return getattr(self._profile_defaults, name)

    def thresholds_differ_from_model(self) -> bool:
        """Whether the next cilium run filters with other values than the built-in ones.

        True when the length span in the run's filter state is not the
        documented 0 to 10 µm, whatever model is selected, since no model
        supplies a span; or when a model is selected, its defaults could be
        read, and one of its thresholds in the run's filter state is not
        that default. Either was dialled in this panel, in this run or an
        earlier one, or came with the image's saved work.
        """
        in_force = self._ports.state.filter_params.cilium_filter
        floor, ceiling = _shown_length_span(in_force)
        if (
            abs(floor - MINIMUM_CILIUM_LENGTH_UM) > 1e-9
            or abs(ceiling - MAXIMUM_CILIUM_LENGTH_UM) > 1e-9
        ):
            return True
        defaults = self._profile_defaults
        if defaults is None:
            return False
        return any(
            getattr(in_force, name) is not None
            and abs(float(getattr(in_force, name)) - float(getattr(defaults, name))) > 1e-9
            for name in CILIUM_FILTER_THRESHOLD_NAMES
            if name not in _LENGTH_SPAN_NAMES
        )

    def revert_to_profile_defaults(self) -> None:
        defaults = self._profile_defaults
        if defaults is None:
            return
        self.apply_defaults(defaults)
        self.sync_controls_from_state()
        if self._profile_id is not None:
            self._save_thresholds(self._profile_id, CiliumFilterThresholds())

    def length_bounds_for_run(self) -> CiliumLengthBounds:
        """The length span the next cilium run is held to, as the controls show it.

        Raises ``ValueError`` when the run's filter state holds a ceiling at
        or under its floor, which the two controls cannot be set to.
        """

        return self._ports.state.filter_params.cilium_filter.length_bounds()

    def overrides_for_run(self) -> dict[str, object]:
        params = self._ports.state.filter_params.cilium_filter
        overrides: dict[str, object] = {}
        if params.min_major_diameter_um is not None:
            overrides["min_max_diameter_um"] = float(params.min_major_diameter_um)
        if params.min_aspect_ratio is not None:
            overrides["min_aspect_ratio"] = float(params.min_aspect_ratio)
        if params.min_object_area_um2 is not None:
            overrides["min_object_area_um2"] = float(params.min_object_area_um2)
        if params.min_mean_intensity is not None:
            overrides["min_mean_intensity"] = float(params.min_mean_intensity)
        return overrides
