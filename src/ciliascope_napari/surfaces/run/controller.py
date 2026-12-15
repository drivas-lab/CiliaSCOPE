"""Preflight checks and run-gate logic for the Run section.

Holds the pure-logic blocker methods, policy-text builders, context
capture, and staleness checks, so the widget class keeps only construction
and wiring. No Qt imports: all UI interaction goes through injected
callables.
"""

from __future__ import annotations

import logging

from collections.abc import Callable

import numpy as np

from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.runtime.runner_metadata import runner_device_label, runner_source_model_id
from ciliascope.knowledge.channels.input_bindings import (
    NUCLEUS_RUNNER_BINDING,
    cilium_model_channel_refusal,
)
from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    ParentLink,
)
from ciliascope.runtime.devices import probe_device_for_runner
from ciliascope.runtime.runner_contract import get_inference_runner
from ciliascope.runtime.safety_policy import preflight
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE
from ciliascope.inference.postprocess.run_merge import layer_differs_from_prediction
from ciliascope.inference.postprocess.smart_merge import (
    erased_since_opening,
    labels_present_since_opening,
)
from ciliascope.state.annotation_state import AnnotationState, cilium_model_image_layer
from ciliascope_napari.surfaces.run.helpers import (
    _has_nonzero_mask,
    _pixel_size_plausibility_blocker,
    _public_device_label,
    _refresh_preservation_policy_text,
    _source_model_display_name,
)
from ciliascope_napari.surfaces.run.helpers import (
    _valid_pixel_size_um as _default_valid_pixel_size_um,
)
from ciliascope_napari.surfaces.run.profile_resolver import CiliumProfileResolver
from ciliascope_napari.surfaces.run.records import CiliumRunContext, NucleusRunContext
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.copy.main_mask_condition import main_mask_not_per_cilium
from ciliascope_napari.surfaces.run.profile_resolver import RUNNER_NOT_REGISTERED

_NUCLEUS_MARKER_ID = NUCLEUS_RUNNER_BINDING.required_marker_id
_BASAL_BODY_BASE_TAB_MESSAGE = (
    "Basal-body points are suggested in Masks › Basal bodies; use Suggest "
    "points there to review the positions found on the centrosome channel."
)
_RUN_ATTEMPT_RESULT_MARKER = "Run attempt result."


_LOG = logging.getLogger("ciliascope_napari")

def _parent_link_signature(
    parent_links,
) -> tuple[tuple[int, ParentLink], ...]:
    return tuple(
        (int(key), link)
        for key, link in sorted(parent_links.items(), key=lambda item: int(item[0]))
    )


def _basal_body_signature(
    basal_body_annotations,
) -> tuple[tuple[int, BasalBodyAnnotation], ...]:
    return tuple(
        (int(key), annotation)
        for key, annotation in sorted(
            basal_body_annotations.items(),
            key=lambda item: int(item[0]),
        )
    )


class InferenceRunController:
    """Preflight policy checks and run-gate logic.

    Plain Python class -- no Qt imports.  Constructed with keyword-only
    arguments so :class:`RunSection` can wire it up in ``__init__``.
    """

    def __init__(
        self,
        *,
        state: AnnotationState,
        resolver: CiliumProfileResolver,
        has_role_conflict: Callable[[], bool] | None = None,
        find_image_layer_for_marker: Callable[[str], object | None] | None = None,
        find_cilium_model_image_layer: Callable[[], object | None] | None = None,
        is_nucleus_running: Callable[[], bool] | None = None,
        is_cilium_running: Callable[[], bool] | None = None,
        emit_failure: Callable[..., None] | None = None,
        emit_status: Callable[..., None] | None = None,
        show_preflight_warning: Callable[[str, str], bool] | None = None,
        valid_pixel_size_um: Callable[[float | None], bool] | None = None,
    ) -> None:
        self.state = state
        self._resolver = resolver
        self._has_role_conflict = has_role_conflict
        self._find_image_layer_for_marker = find_image_layer_for_marker or (lambda _marker: None)
        self._find_cilium_model_image_layer = find_cilium_model_image_layer or (
            lambda: cilium_model_image_layer(state)
        )
        self._is_nucleus_running = is_nucleus_running or (lambda: False)
        self._is_cilium_running = is_cilium_running or (lambda: False)
        self._emit_failure = emit_failure or (lambda label, msg: None)
        self._emit_status = emit_status or (lambda label, msg, **_kwargs: None)
        self._show_preflight_warning = show_preflight_warning or (lambda title, msg: False)
        self._valid_pixel_size_um = valid_pixel_size_um or _default_valid_pixel_size_um

    # -- Preflight gate -------------------------------------------------

    def _gate_supervised_nucleus_run(
        self,
        *,
        runner_id: str,
        image: np.ndarray,
        merge_policy: str,
        nucleus_status_label,
    ) -> tuple[str, str] | None:
        """Run the preflight gate for a supervised nucleus dispatch.

        Returns ``(runner_label, device_label)`` for the status message,
        or ``None`` when the preflight refuses or the user cancels at
        the warning prompt -- both shapes are signalled into the nucleus
        status label by this method, so the caller just bails.
        """
        del merge_policy
        try:
            spec = get_inference_runner(runner_id)
        except KeyError:
            _LOG.error("nucleus runner %s is not registered", runner_id)
            self._emit_failure(nucleus_status_label, RUNNER_NOT_REGISTERED)
            return None
        try:
            device_info = probe_device_for_runner(spec)
        except Exception as err:
            self._emit_failure(
                nucleus_status_label,
                user_facing_failure("Nucleus run", err),
            )
            return None
        runner_label = _source_model_display_name(runner_id)
        device_label = _public_device_label(device_info.label)
        decision = preflight(
            image_shapes=(tuple(image.shape),),
            dtype=image.dtype,
            device=device_info,
            estimate_peak_memory=spec.estimate_peak_memory,
        )
        if not self._handle_preflight_decision(
            status_label=nucleus_status_label,
            decision=decision,
            runner_label=runner_label,
            # No nucleus progress line exists yet at this point.
            ends_run=False,
        ):
            return None
        return runner_label, device_label

    def _handle_preflight_decision(
        self,
        *,
        status_label,
        decision,
        runner_label: str,
        ends_run: bool,
    ) -> bool:
        """Return True to proceed, False to abort the run.

        The preflight policy emits one of three kinds. ``ok`` proceeds
        silently. ``warn`` opens a Yes/Cancel dialog quoting the
        decision's user-facing message; the user's choice gates the
        run. ``refuse`` paints the refusal message into the status
        label and never starts a worker.

        ``ends_run`` says whether the caller already painted this run's
        footer progress line before reaching the preflight. The cilium
        path does, so a declined dialog must clear it; the nucleus path
        has not started anything yet, and clearing would erase another
        run's line instead.
        """

        kind = getattr(decision, "kind", "ok")
        if kind == "ok":
            return True
        message = getattr(decision, "user_message", None) or (
            f"{runner_label} memory check could not complete."
        )
        if kind == "refuse":
            self._emit_failure(status_label, f"{runner_label}: {message}")
            return False
        # warn
        proceed = self._show_preflight_warning(
            "Not enough memory?",
            f"{runner_label}: {message}\n\nRun anyway?",
        )
        if not proceed:
            self._emit_status(
                status_label,
                "Not started.",
                ends_run=ends_run,
            )
            status_label.setToolTip(_RUN_ATTEMPT_RESULT_MARKER)
            return False
        return True

    # -- Nucleus blocker ------------------------------------------------

    def _nucleus_run_blocker(self) -> str | None:
        if self._is_nucleus_running():
            return "Nuclei are being found."
        if not self._sample_available():
            return "Open an image on the Load images tab before finding nuclei."
        conflict = self._role_conflict_blocker(runner_label="nucleus")
        if conflict is not None:
            return conflict
        marker_ids = self.state.channel_marker_ids
        if _NUCLEUS_MARKER_ID not in marker_ids:
            return "Assign a nucleus channel on the Load images tab before finding nuclei."
        if self._find_image_layer_for_marker(_NUCLEUS_MARKER_ID) is None:
            return "The nucleus channel is not open on the canvas; reopen the image on the Load images tab."
        if not self._valid_pixel_size_um(self.state.pixel_size.value):
            return (
                f"{pixel_size_requirement()} "
                "on the Load images tab before running the nucleus model."
            )
        plausibility_blocker = _pixel_size_plausibility_blocker(self.state.pixel_size)
        if plausibility_blocker is not None:
            return plausibility_blocker
        recorded_blocker = self._resolver._recorded_nucleus_runner_blocker()
        if recorded_blocker is not None:
            return recorded_blocker
        selected_blocker = self._resolver._selected_nucleus_profile_unavailable_reason()
        if selected_blocker is not None:
            return selected_blocker
        if not self._resolver._available_nucleus_runner_ids():
            # How to install one is a command for whoever installs the
            # plugin; it goes to the log.
            _LOG.info(
                "no nucleus model can run here; pip install 'ciliascope[annotator]' "
                "or 'ciliascope[nucleus-cellpose-sam]' installs one"
            )
            return "No nucleus model is installed."
        if self._resolver._selected_nucleus_runner_id() is None:
            return "Choose a nucleus model before finding nuclei."
        return None

    # -- Cilium blocker -------------------------------------------------

    def _cilium_run_blocker(
        self,
        *,
        allow_downstream_clear: bool = False,
    ) -> str | None:
        del allow_downstream_clear
        if self._is_nucleus_running():
            return "Wait for the nucleus run to finish before finding cilia."
        if self._is_cilium_running():
            return "Cilia are being found."
        if not self._sample_available():
            return "Open an image on the Load images tab before finding cilia."
        conflict = self._role_conflict_blocker(runner_label="cilium")
        if conflict is not None:
            return conflict
        missing_nucleus = _NUCLEUS_MARKER_ID not in self.state.channel_marker_ids
        cilium_channel = self.state.cilium_model_channel()
        if missing_nucleus and cilium_channel.reason == "no_cilium_stain":
            return "Assign nucleus and cilium channels on the Load images tab before finding cilia."
        if missing_nucleus:
            return "Assign a nucleus channel on the Load images tab before finding cilia."
        cilium_channel_refusal = cilium_model_channel_refusal(cilium_channel)
        if cilium_channel_refusal is not None:
            return cilium_channel_refusal
        if self._find_image_layer_for_marker(_NUCLEUS_MARKER_ID) is None:
            return "The nucleus channel is not open on the canvas; reopen the image on the Load images tab."
        if self._find_cilium_model_image_layer() is None:
            return "The cilium channel is not open on the canvas; reopen the image on the Load images tab."
        if not self._valid_pixel_size_um(self.state.pixel_size.value):
            return (
                f"{pixel_size_requirement()} "
                "on the Load images tab before running the cilium model."
            )
        plausibility_blocker = _pixel_size_plausibility_blocker(self.state.pixel_size)
        if plausibility_blocker is not None:
            return plausibility_blocker
        if (
            self.state.schema is not None
            and self.state.schema.schema_id != CILIUM_INSTANCE.schema_id
        ):
            return (
                "Cilia cannot be found on this image: its main mask "
                f"{main_mask_not_per_cilium(self.state.schema.schema_id)}, and a "
                "cilium run writes one label per cilium."
            )
        if self._resolver._cilium_runner_factory is not None:
            try:
                cilium_runner = self._resolver._make_cilium_runner()
                runner_device_label(cilium_runner)
                runner_source_model_id(cilium_runner)
            except Exception as err:
                # The runner's own error goes to the session log; the reason
                # the run is held back is said in plain words.
                user_facing_failure("Preparing the cilium model", err)
                return "This cilium model can't run here; choose another."
        selection_issue = self._resolver._cilium_profile_selection_issue()
        if selection_issue is not None:
            return selection_issue
        if self._resolver._cilium_runner_factory is None:
            runtime_issue = self._resolver._cilium_runtime_blocker()
            if runtime_issue is not None:
                return runtime_issue
        return None

    # -- Role conflict --------------------------------------------------

    def _role_conflict_blocker(self, *, runner_label: str) -> str | None:
        """Return a conflict-aware blocker message when role rows clash.

        ``state.channels`` is cleared to ``None`` during a conflict, so
        the per-marker presence checks below would otherwise surface
        "No nucleus channel" and send the user looking for a missing
        channel rather than the contested one.
        """
        has_conflict = (
            self._has_role_conflict()
            if self._has_role_conflict is not None
            else False
        )
        if not has_conflict:
            return None
        return (
            "Resolve the channel-role conflict on the Load images tab before "
            f"running the {runner_label} model."
        )

    # -- Recorded nucleus runner ----------------------------------------

    def _recorded_nucleus_runner_blocker(self) -> str | None:
        return self._resolver._recorded_nucleus_runner_blocker()

    # -- Policy text ----------------------------------------------------

    def _opened_objects_on_layer(self, target: str, layer) -> tuple[bool, bool]:
        """Whether ``layer`` still holds, and has had erased, objects the image was opened with.

        Returns ``(present, erased)``. A record of another size than the
        layer gives ``(False, False)`` here; the run itself refuses it and
        says so.
        """

        opened = self.state.prediction.mask_when_opened(target)
        if layer is None or opened is None:
            return False, False
        current = np.asarray(layer.data)
        if np.asarray(opened).shape != current.shape:
            return False, False
        present = labels_present_since_opening(current, opened).size > 0
        erased = bool(np.any(erased_since_opening(current, opened)))
        return present, erased

    def _nucleus_run_policy_text(self, merge_policy: str) -> str:
        if merge_policy == "replace_all":
            return "fresh nucleus mask will be written"
        layer = self.state.layers.nucleus_mask_layer
        prior_baseline = self._resolver._nucleus_edit_baseline()
        has_opened, erased_since_open = self._opened_objects_on_layer("nucleus", layer)
        has_edits = erased_since_open or (
            layer is not None
            and layer_differs_from_prediction(
                current_final=np.asarray(layer.data),
                prior_prediction=prior_baseline,
            )
        )
        has_imported = _has_nonzero_mask(
            self.state.prediction.nucleus_imported_from_prediction_mask
        )
        if has_edits or has_imported or has_opened:
            return _refresh_preservation_policy_text(
                has_edits=has_edits,
                has_imported=has_imported,
                has_opened=has_opened,
                noun="nucleus",
            )
        if prior_baseline is None:
            return "nucleus mask will be created"
        return "nucleus mask will be refreshed"

    def _cilium_run_policy_text(
        self,
        merge_policy: str,
        downstream_records_present: bool,
    ) -> str:
        if merge_policy == "replace_all":
            policy_text = "fresh cilium mask will be written"
        else:
            layer = self.state.layers.mask_layer
            has_opened, erased_since_open = self._opened_objects_on_layer(
                "cilium", layer
            )
            has_edits = erased_since_open or (
                layer is not None
                and layer_differs_from_prediction(
                    current_final=np.asarray(layer.data),
                    prior_prediction=self.state.prediction.predicted_cilium_mask,
                )
            )
            has_imported = (
                self.state.prediction.cilium_imported_from_prediction_preserves_on_rerun
                and _has_nonzero_mask(
                    self.state.prediction.cilium_imported_from_prediction_mask
                )
            )
            if has_edits or has_imported or has_opened:
                policy_text = _refresh_preservation_policy_text(
                    has_edits=has_edits,
                    has_imported=has_imported,
                    has_opened=has_opened,
                    noun="cilium",
                )
            elif self.state.prediction.predicted_cilium_mask is None:
                policy_text = "cilium mask will be created"
            else:
                policy_text = "cilium mask will be refreshed"
        if downstream_records_present:
            return f"{policy_text}; records for changed cilia will be cleared"
        return policy_text

    # -- Basal-body blocker ---------------------------------------------

    def _basal_body_blocker(self) -> str | None:
        return _BASAL_BODY_BASE_TAB_MESSAGE

    # -- Sample availability --------------------------------------------

    def _sample_available(self) -> bool:
        return self.state.image_layer is not None or bool(self.state.image_layers)

    # -- Context capture / staleness ------------------------------------

    def _capture_nucleus_run_context(self):
        source_paths = tuple(str(path) for path in (self.state.identity.source_paths or ()))
        nucleus_run_shape = (
            tuple(np.asarray(self.state.prediction.predicted_nucleus_mask).shape)
            if self.state.prediction.predicted_nucleus_mask is not None
            else None
        )
        nucleus_image_layer = self._find_image_layer_for_marker(_NUCLEUS_MARKER_ID)
        return NucleusRunContext(
            sample_id=self.state.identity.sample_id,
            source_paths=source_paths,
            pixel_size_um=(
                float(self.state.pixel_size.value)
                if self.state.pixel_size.value is not None
                else None
            ),
            channel_marker_ids=self.state.channel_marker_ids,
            image_layer_id=(id(nucleus_image_layer) if nucleus_image_layer is not None else None),
            nucleus_mask_layer_id=(
                id(self.state.layers.nucleus_mask_layer)
                if self.state.layers.nucleus_mask_layer is not None
                else None
            ),
            nucleus_run_shape=nucleus_run_shape,
            parent_links=_parent_link_signature(self.state.link.links),
        )

    def _nucleus_run_context_is_current(self, context) -> bool:
        """True when ``context`` (taken at kickoff) still matches the sample."""
        return context is not None and context == self._capture_nucleus_run_context()

    def _capture_cilium_run_context(self):
        source_paths = tuple(str(path) for path in (self.state.identity.source_paths or ()))
        cilium_run_shape = (
            tuple(np.asarray(self.state.prediction.predicted_cilium_mask).shape)
            if self.state.prediction.predicted_cilium_mask is not None
            else None
        )
        cilium_channel = self.state.cilium_model_channel()
        return CiliumRunContext(
            sample_id=self.state.identity.sample_id,
            source_paths=source_paths,
            pixel_size_um=(
                float(self.state.pixel_size.value)
                if self.state.pixel_size.value is not None
                else None
            ),
            channel_marker_ids=self.state.channel_marker_ids,
            cilium_model_channel_index=(
                None if cilium_channel.assignment is None else cilium_channel.assignment.index
            ),
            image_layer_ids=tuple(id(layer) for layer in (self.state.image_layers or ())),
            schema_id=(self.state.schema.schema_id if self.state.schema is not None else None),
            mask_layer_id=(
                id(self.state.layers.mask_layer)
                if self.state.layers.mask_layer is not None
                else None
            ),
            nucleus_mask_layer_id=(
                id(self.state.layers.nucleus_mask_layer)
                if self.state.layers.nucleus_mask_layer is not None
                else None
            ),
            parent_links=_parent_link_signature(self.state.link.links),
            basal_body_annotations=_basal_body_signature(self.state.basal_body.annotations),
            cilium_run_shape=cilium_run_shape,
        )

    def _cilium_run_context_is_current(self, context) -> bool:
        """True when ``context`` (taken at kickoff) still matches the sample."""
        return context is not None and context == self._capture_cilium_run_context()
