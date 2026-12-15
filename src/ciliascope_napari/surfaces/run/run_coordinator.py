"""Run-and-apply lifecycle for nucleus and cilium predictions.

Owns the control flow that turns a Find objects button press into a
worker launch and turns a worker result into applied state: precondition
re-checks at kickoff time, runner resolution, the supervised preflight
gate, result validation, the merge-and-write into ``AnnotationState``,
and the chained "predict all" sequencing where a cilium run follows a
successful nucleus run.

Threading itself lives in :class:`RunExecutionController`; the pure
blocker/policy/context logic lives in :class:`InferenceRunController`;
the merge decisions live in :mod:`apply_policy`. This coordinator
sequences those collaborators and routes their results to the section's
status labels and buttons through :class:`RunCoordinatorPorts`, so the
widget class is left holding only construction and wiring.
"""

from __future__ import annotations

import logging

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from qtpy.QtWidgets import QLabel, QTextEdit, QToolButton

from ciliascope.batch.object_scope import (
    prediction_settings_for_type, cilium_prediction_parameters,
)
from ciliascope.batch.predict import nucleus_settings_fingerprint
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.runtime.runner_metadata import runner_device_label, runner_source_model_id
from ciliascope.knowledge.channels.input_bindings import NUCLEUS_RUNNER_BINDING
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, get_mask_schema
from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    NNUNET_CILIUM_ARTIFACT_FORMAT,
)
from ciliascope.contracts.sample_package import ProducingModelIdentity
from ciliascope.data.labels import label_ids
from ciliascope.errors import InputRefusal
from ciliascope.runtime.devices import probe_device_for_runner
from ciliascope.hashing import hash_sample_array
from ciliascope.inference.postprocess.nucleus_postprocess import (
    stray_pieces_dropped_sentence,
)
from ciliascope.inference.base_side_result import merge_predicted_base_points
from ciliascope.linking.cascade_links import CascadeParentage
from ciliascope.inference.postprocess.run_merge import check_run_result
from ciliascope.inference.postprocess.smart_merge import prediction_import_for_rerun
from ciliascope.inference.profiles.model_identity import producing_model_identity_for_profile
from ciliascope.inference.profiles.model_profile_store import (
    cilium_runner_role_kwarg,
    nucleus_dispatch_extra_env,
)
from ciliascope.runtime.child_env import (
    CILIUM_PROFILE_ID_ENV_VAR,
    NUCLEUS_DIAMETER_PX_ENV_VAR,
)
from ciliascope.runtime.runner_contract import (
    InferenceEstimateContext,
    get_inference_runner,
)
from ciliascope.runtime.safety_policy import InferenceFailureReport, preflight
from ciliascope_napari.shared.debug.session_log import (
    log_run_attempt,
    log_run_failure,
    log_run_stale_result,
    log_run_success,
)
from ciliascope_napari.shared.overlays.mask_layer_styling import (
    create_nucleus_companion_layer,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.copy.failure_text import (
    plain_failure_reason,
    user_facing_failure,
)
from ciliascope.state.registries.prediction_registry import (
    PredictionRegistry, applied_prediction_settings,
)
from ciliascope_napari.surfaces.run.apply_policy import (
    CiliumRunCurrentState,
    CiliumRunResult,
    NucleusRunCurrentState,
    NucleusRunResult,
    apply_cilium_run_result,
    apply_nucleus_run_result,
)
from ciliascope_napari.surfaces.run.controller import InferenceRunController
from ciliascope_napari.surfaces.run.execution import RunExecutionController
from ciliascope_napari.surfaces.run.helpers import (
    _join_human_list,
    _pixel_size_plausibility_blocker,
    _public_device_label,
    _run_details_parts,
    _run_success_text,
    _length_bounds_fragment,
    _opened_objects_fragment,
    _short_split_fragment,
    _source_model_display_name,
    nucleus_diameter_cap_warning,
)
from ciliascope.inference.nucleus_diameter import nucleus_diameter_env_value
from ciliascope_napari.surfaces.run.profile_resolver import (
    RUNNER_NOT_REGISTERED,
    CiliumProfileResolver,
)

_NUCLEUS_MARKER_ID = NUCLEUS_RUNNER_BINDING.required_marker_id


_LOG = logging.getLogger("ciliascope_napari")

# The status line when the open image, or its masks, changed while a model
# ran: the result belongs to the image as it was, so none of it is applied.
IMAGE_CHANGED_WHILE_FINDING = (
    "The image changed while finding {objects}; nothing was applied. Find again."
)


def _model_files_unverified(run: str, error: BaseException) -> str:
    """What the person is told when the chosen model's files fail their check.

    The installed files are compared with the record written when the model
    was installed or trained. Which file and which hash differ go to the
    session log; the person needs to know the model was not run and that
    another model, or a fresh install of this one, gets them going.
    """

    _LOG.error("%s: the selected model's files could not be verified", run, exc_info=error)
    return (
        f"{run} unavailable: the selected model's files could not be verified. "
        "Choose another model, or install this one again."
    )



def _recording_failed_text(action: str, error: BaseException, *, undo_takes_it_back: bool) -> str:
    """The run line when a prediction arrived but recording it on the image failed.

    Starts with "<action> failed", as every failed run's line does. The
    traceback goes to the session log. ``undo_takes_it_back`` is set when
    the prediction was written over a mask already on the canvas: that write
    is one undo step, so the line says Undo takes it back. A prediction that
    was never written, or that made a new layer, leaves nothing to undo.
    """

    _LOG.error("%s: recording the prediction on the image failed", action, exc_info=error)
    reason = plain_failure_reason(error)
    why = "details are in the session log" if reason is None else reason
    text = f"{action} failed while its result was being recorded: {why}."
    if undo_takes_it_back:
        text = f"{text} Undo takes back what it changed in the mask."
    return text

@dataclass(frozen=True)
class RunCoordinatorPorts:
    """Section-side seams the run coordinator drives.

    Every entry is either a status label the coordinator paints, a worker
    layer the coordinator may have to create, or a section callable that
    reaches Qt state the coordinator does not own (combo text, filter
    overrides, button refreshes). Keeping them behind callables lets a
    behavioral test stand a fake section in for the live widget.
    """

    nucleus_status_label: QLabel
    cilium_status_label: QLabel
    nucleus_details_panel: QTextEdit
    cilium_details_panel: QTextEdit
    nucleus_show_details_button: QToolButton
    cilium_show_details_button: QToolButton
    find_image_layer_for_marker: Callable[[str], object | None]
    # The image layer of the channel the cilium model reads, as the declared
    # stains and a named channel settle it; ``None`` when none is settled.
    find_cilium_model_image_layer: Callable[[], object | None]
    emit_status: Callable[..., None]
    emit_progress: Callable[..., None]
    emit_failure: Callable[[QLabel, str], None]
    set_status_tooltip: Callable[[QLabel, str], None]
    populate_failure_panel: Callable[..., None]
    disable_nucleus_run_buttons: Callable[[], None]
    disable_cilium_run_buttons: Callable[[], None]
    refresh_nucleus_button: Callable[[], None]
    refresh_nucleus_replace_button: Callable[[], None]
    refresh_cilium_button: Callable[[], None]
    refresh_cilium_replace_button: Callable[[], None]
    refresh_controls: Callable[[], None]
    add_cilium_labels_layer: Callable[[np.ndarray, str], object]
    style_cilium_labels_layer: Callable[[object], None]
    set_active_layer: Callable[[object], None]
    cilium_image_scale_translate: Callable[[], tuple[object, object] | None]
    cilium_run_blocker: Callable[[], str | None]
    cilium_model_combo_text: Callable[[], str]
    cilium_filter_overrides_for_run: Callable[[], Mapping[str, object]]
    cilium_length_bounds_for_run: Callable[[], CiliumLengthBounds]
    emit_run_applied: Callable[[], None]
    # Said of a cilium run whose prediction became the whole cilium mask
    # of the open image, before ``emit_run_applied``.
    emit_cilium_mask_found_whole: Callable[[], None]
    # The section's public cilium entry point. The chained run goes
    # through this rather than the coordinator's own ``run_cilium`` so a
    # caller that swaps the section method (the empty-state "Predict all"
    # path) still has its substitute honoured.
    run_cilium_entry: Callable[[], None]
    # Section-owned slots for the run-worker result signals.
    # The workers emit from their own thread, so the coordinator connects
    # these bound methods of the section (a QObject on the GUI thread)
    # rather than its own methods; Qt then resolves the section as the
    # receiver and delivers each slot queued onto the GUI thread instead of
    # running it directly on the worker thread, where it would touch
    # widgets across threads. Each slot delegates straight back to the
    # matching coordinator handler.
    nucleus_run_succeeded_slot: Callable[..., None]
    nucleus_run_failed_slot: Callable[..., None]
    cilium_run_succeeded_slot: Callable[..., None]
    cilium_run_failed_slot: Callable[..., None]
    # Told, with the target ("cilium" or "nucleus"), just before an applied
    # prediction writes an existing mask layer and just after, so the
    # write and the records it changes become one undo step.
    emit_layer_replacing: Callable[[str], None] = lambda _target: None
    emit_layer_replaced: Callable[[str], None] = lambda _target: None
    # Told, with the basal-body records as they were before the run, when a
    # run placed predicted base points without replacing a mask layer (the
    # run created the layer). No layer-replacement undo step exists then, so
    # the Basal tab records one that gives back the records as they were.
    record_model_base_points: Callable[[object], None] = lambda _before: None
    # Told, with the cascade's parentage, once a conditioned cascade run has
    # put its nuclei and cilia on the canvas; the linking surface carries
    # the cascade's links onto them.
    carry_cascade_parentage: Callable[[object], None] = lambda _parentage: None


class PredictionRunCoordinator:
    """Sequence a Find objects run from button press through applied state."""

    def __init__(
        self,
        *,
        viewer,
        state: AnnotationState,
        execution: RunExecutionController,
        controller: InferenceRunController,
        resolver: CiliumProfileResolver,
        ports: RunCoordinatorPorts,
    ) -> None:
        self._viewer = viewer
        self._state = state
        self._execution = execution
        self._controller = controller
        self._resolver = resolver
        self._ports = ports
        # Set when the empty-state "Predict all" button schedules a
        # cilium run to chain off a successful nucleus run. Cleared on
        # cilium kickoff, on nucleus failure, and on nucleus cancellation
        # so a chained run never fires from a stale flag.
        self._pending_cilium_after_nucleus = False
        self._pending_nucleus_model_identity: ProducingModelIdentity | None = None
        self._pending_cilium_model_identity: ProducingModelIdentity | None = None
        self._pending_nucleus_settings = None
        self._pending_cilium_settings = None
        self._pending_conditioned_nucleus_settings = None
        self._apply_conditioned_nucleus_result = False
        self._pending_conditioned_nucleus_model_identity: ProducingModelIdentity | None = None

    def _prediction_input_channel(self, layer):
        """Map a model's image layer back to its physical source channel."""
        layers = self._state.image_layers or ()
        index = next((i for i, candidate in enumerate(layers) if candidate is layer), None)
        if index is None:
            return None
        markers = self._state.channel_marker_ids
        marker = markers[index] if index < len(markers) else None
        stored = getattr(layer, "metadata", {}).get("ciliascope_prediction_source")
        if stored is not None:
            return {**stored, "marker_id": marker}
        paths = self._state.channel_layer_paths
        physical_paths = self._state.identity.source_paths or ()
        if len(physical_paths) == 1 and len(layers) > 1:
            source_path = physical_paths[0]
        elif index < len(paths):
            source_path = paths[index]
        else:
            return None
        # Standalone packages have synthetic layer names, not input files.
        if not Path(source_path).is_file():
            return None
        return {
            "path": str(Path(source_path).resolve()),
            "plane_index": self._state.channel_source_plane_indices().get(index),
            "marker_id": marker,
        }

    def _nucleus_prediction_settings(self, model_identity, image_layer):
        channel = self._prediction_input_channel(image_layer)
        if model_identity is None or channel is None:
            return None
        return prediction_settings_for_type(
            "nucleus", model_identity=model_identity,
            input_channels=(channel,),
            pixel_size_um=self._state.pixel_size.value,
            parameters=nucleus_settings_fingerprint(
                self._state.filter_params.nucleus_filter,
                self._state.filter_params.nucleus_inference,
            ),
        )

    # -- Pending-cilium chaining ----------------------------------------

    @property
    def pending_cilium_after_nucleus(self) -> bool:
        return self._pending_cilium_after_nucleus

    def schedule_cilium_after_nucleus(self) -> None:
        self._pending_cilium_after_nucleus = True

    def clear_pending_cilium(self) -> None:
        self._pending_cilium_after_nucleus = False

    def schedule_conditioned_predict_all(self) -> None:
        """Apply the conditioned runner's single nested nucleus result."""

        self._pending_cilium_after_nucleus = False
        self._apply_conditioned_nucleus_result = True

    def _clear_conditioned_nucleus_result_state(self) -> None:
        self._apply_conditioned_nucleus_result = False
        self._pending_conditioned_nucleus_model_identity = None
        self._pending_conditioned_nucleus_settings = None

    def chain_pending_cilium(self) -> None:
        """Run the chained cilium prediction if one was scheduled.

        Always clears the pending flag so a later isolated nucleus run
        does not accidentally trigger a stale chain.
        """

        if not self._pending_cilium_after_nucleus:
            return
        self._pending_cilium_after_nucleus = False
        self._ports.run_cilium_entry()

    # -- Nucleus run ----------------------------------------------------

    def run_nucleus(self, *, merge_policy: str = "auto") -> None:
        ports = self._ports
        label = ports.nucleus_status_label
        issue = self._controller._nucleus_run_blocker()
        if issue is not None:
            log_run_attempt(
                self._state,
                target="nucleus",
                result="blocked",
                merge_policy=merge_policy,
                reason=issue,
                runner_id=self._resolver._selected_nucleus_runner_id(),
            )
            self._pending_cilium_after_nucleus = False
            ports.emit_status(label, issue, ends_run=False)
            return

        ports.disable_nucleus_run_buttons()
        ports.emit_progress(label, "Preparing to find nuclei…")

        nucleus_image_layer = ports.find_image_layer_for_marker(_NUCLEUS_MARKER_ID)
        if nucleus_image_layer is None:
            self._fail_nucleus("The nucleus channel is no longer open.")
            return
        image = np.asarray(nucleus_image_layer.data)
        if image.ndim != 2:
            self._fail_nucleus(
                f"Nuclei are found in a 2-D image; this one has shape {image.shape}."
            )
            return
        pixel_size_um = self._state.pixel_size.value
        if not self._controller._valid_pixel_size_um(pixel_size_um):
            self._fail_nucleus(f"{pixel_size_requirement()} on the Load images tab first.")
            return
        plausibility_blocker = _pixel_size_plausibility_blocker(self._state.pixel_size)
        if plausibility_blocker is not None:
            self._fail_nucleus(plausibility_blocker)
            return

        profile_id = self._resolver._selected_nucleus_runner_id()
        if profile_id is None:
            self._fail_nucleus("Choose a nucleus model under Advanced.")
            return
        runner_id = self._resolver._nucleus_runner_id_for_profile_id(profile_id)

        try:
            runner = self._resolver._resolve_nucleus_test_runner(runner_id)
        except Exception as err:
            self._fail_nucleus(user_facing_failure("Nucleus run", err))
            return

        if runner is not None:
            try:
                runner_label = _source_model_display_name(runner_source_model_id(runner))
                device_label = _public_device_label(runner_device_label(runner))
            except ValueError as err:
                self._fail_nucleus(user_facing_failure("Nucleus run", err))
                return
        else:
            preflight_action = self._controller._gate_supervised_nucleus_run(
                runner_id=runner_id,
                image=image,
                merge_policy=merge_policy,
                nucleus_status_label=label,
            )
            if preflight_action is None:
                self._pending_cilium_after_nucleus = False
                self._ports.refresh_nucleus_button()
                self._ports.refresh_nucleus_replace_button()
                return
            runner_label, device_label = preflight_action

        self._execution.nucleus_merge_policy = merge_policy
        if runner is None:
            selected_profile = self._resolver._selected_nucleus_profile()
            if selected_profile is None:
                self._fail_nucleus("The chosen nucleus model is no longer installed.")
                return
            try:
                self._pending_nucleus_model_identity = (
                    producing_model_identity_for_profile(selected_profile)
                )
            except ValueError as err:
                self._fail_nucleus(_model_files_unverified("Nucleus run", err))
                return
        else:
            self._pending_nucleus_model_identity = None
        policy_text = self._controller._nucleus_run_policy_text(merge_policy)
        image_shape = tuple(int(dim) for dim in image.shape)
        cap_warning = self._nucleus_diameter_cap_warning(
            pixel_size_um=float(pixel_size_um),
            nucleus_image_shape=image_shape,
        )
        status_text = "Finding nuclei…"
        if cap_warning is not None:
            status_text += " The diameter is too large for this image; using native size."
        ports.emit_progress(label, status_text)
        tooltip_lines = [f"Run details: {runner_label} on {device_label}; {policy_text}."]
        if cap_warning is not None:
            tooltip_lines.append(cap_warning)
        ports.set_status_tooltip(label, "\n".join(tooltip_lines))

        diameter_env_value = self._nucleus_diameter_env_value(
            pixel_size_um=float(pixel_size_um),
            nucleus_image_shape=image_shape,
        )
        self._pending_nucleus_settings = self._nucleus_prediction_settings(
            self._pending_nucleus_model_identity, nucleus_image_layer
        )
        self._execution.start_nucleus(
            runner=runner,
            profile_id=None if runner is not None else profile_id,
            nucleus_image=image,
            pixel_size_um=float(pixel_size_um),
            device_label=device_label,
            nucleus_diameter_px=(
                None if diameter_env_value is None else float(diameter_env_value)
            ),
            context=self._controller._capture_nucleus_run_context(),
            on_succeeded=self._ports.nucleus_run_succeeded_slot,
            on_failed=self._ports.nucleus_run_failed_slot,
        )

    def _fail_nucleus(self, message: str) -> None:
        self._pending_cilium_after_nucleus = False
        self._pending_nucleus_model_identity = None
        self._pending_nucleus_settings = None
        self._ports.emit_failure(self._ports.nucleus_status_label, message)
        self._ports.refresh_nucleus_button()
        self._ports.refresh_nucleus_replace_button()

    def _nucleus_diameter_env_value(
        self,
        *,
        pixel_size_um: float,
        nucleus_image_shape: tuple[int, ...] | None = None,
    ) -> str | None:
        inference_params = self._state.filter_params.nucleus_inference
        profile_id = self._resolver._selected_nucleus_runner_id()
        runner_id = (
            self._resolver._nucleus_runner_id_for_profile_id(profile_id)
            if profile_id is not None
            else None
        )
        return nucleus_diameter_env_value(
            runner_id=runner_id,
            auto_diameter=bool(inference_params.auto_diameter),
            diameter_um=inference_params.diameter_um,
            pixel_size_um=pixel_size_um,
            nucleus_image_shape=nucleus_image_shape,
        )

    def _nucleus_diameter_cap_warning(
        self,
        *,
        pixel_size_um: float,
        nucleus_image_shape: tuple[int, ...] | None,
    ) -> str | None:
        inference_params = self._state.filter_params.nucleus_inference
        profile_id = self._resolver._selected_nucleus_runner_id()
        runner_id = (
            self._resolver._nucleus_runner_id_for_profile_id(profile_id)
            if profile_id is not None
            else None
        )
        return nucleus_diameter_cap_warning(
            runner_id=runner_id,
            auto_diameter=bool(inference_params.auto_diameter),
            diameter_um=inference_params.diameter_um,
            pixel_size_um=pixel_size_um,
            nucleus_image_shape=nucleus_image_shape,
        )

    def on_nucleus_succeeded(
        self,
        new_prediction: np.ndarray,
        expected_shape: tuple[int, ...],
        source_model_id: str,
        device_label: str,
        elapsed_seconds: float,
        warning_messages: tuple[str, ...],
        stray_pieces_dropped: int = 0,
    ) -> None:
        """Put a finished nucleus prediction on the canvas and say what the run did.

        ``stray_pieces_dropped`` is how many stray pieces the inference
        harness removed from the prediction before returning it.
        """

        ports = self._ports
        label = ports.nucleus_status_label
        model_identity = getattr(self, "_pending_nucleus_model_identity", None)
        prediction_settings = getattr(self, "_pending_nucleus_settings", None)
        self._pending_nucleus_model_identity = None
        self._pending_nucleus_settings = None
        # Compare the sample as it was at kickoff with the sample now; a
        # result computed for a different sample state is discarded.
        if not self._controller._nucleus_run_context_is_current(
            self._execution.nucleus_context
        ):
            self._pending_cilium_after_nucleus = False
            log_run_stale_result(
                self._state,
                target="nucleus",
                reason="context_changed",
                output_shape=np.asarray(new_prediction).shape,
            )
            ports.emit_status(label, IMAGE_CHANGED_WHILE_FINDING.format(objects="nuclei"))
            return
        raw_prediction = np.asarray(new_prediction)
        # Reject a wrong-shape or wrong-dtype runner result before
        # filtering it; the filter assumes a 2D uint16 label image. The
        # run's merge applies the same check, so a nucleus run says the
        # same thing whichever step finds the fault first.
        try:
            check_run_result("nucleus", raw_prediction, expected_shape)
        except InputRefusal as err:
            self._pending_cilium_after_nucleus = False
            ports.emit_failure(label, user_facing_failure("Nucleus run", err))
            return
        try:
            filter_result = self._resolver._postprocess_nucleus_prediction(
                raw_prediction
            )
        except ValueError as err:
            self._pending_cilium_after_nucleus = False
            ports.emit_failure(label, user_facing_failure("Nucleus run", err))
            return
        filtered_prediction = filter_result.labels
        if prediction_settings is not None:
            # Diameter inference ran at launch; this filter ran on completion.
            prediction_settings["parameters"]["nucleus_filter"] = nucleus_settings_fingerprint(
                self._state.filter_params.nucleus_filter,
                self._state.filter_params.nucleus_inference,
            )["nucleus_filter"]

        nucleus_layer = self._state.layers.nucleus_mask_layer
        try:
            nucleus_imported_kept = prediction_import_for_rerun(
                self._state.prediction.nucleus_imported_from_prediction_mask,
                None if nucleus_layer is None else nucleus_layer.data,
            )
        except InputRefusal as err:
            self._pending_cilium_after_nucleus = False
            ports.emit_failure(label, user_facing_failure("Nucleus run", err))
            return
        current = NucleusRunCurrentState(
            nucleus_mask_data=(
                np.asarray(nucleus_layer.data) if nucleus_layer is not None else None
            ),
            nucleus_imported_from_prediction_mask=nucleus_imported_kept,
            prior_baseline=self._resolver._nucleus_edit_baseline(),
            expected_shape=expected_shape,
            mask_when_opened=self._state.prediction.mask_when_opened("nucleus"),
        )
        prior_imported_source = (
            self._state.prediction.nucleus_imported_from_prediction_source
        )
        outcome = apply_nucleus_run_result(
            current=current,
            result=NucleusRunResult(
                raw_prediction=raw_prediction,
                filtered_prediction=filtered_prediction,
                source_model_id=source_model_id,
            ),
            merge_policy=self._execution.nucleus_merge_policy,
        )
        if outcome.status == "rejected":
            self._pending_cilium_after_nucleus = False
            ports.emit_failure(label, outcome.failure_message or "Nucleus run failed.")
            return

        target_data = outcome.new_mask_data
        replacing = not outcome.needs_layer_creation
        written = False
        if replacing:
            ports.emit_layer_replacing("nucleus")
        try:
            if not replacing:
                nucleus_layer = self._create_nucleus_layer(expected_shape)
            nucleus_layer.data = target_data
            written = True
            self._resolver._record_nucleus_filter_provenance(
                filter_result, np.asarray(nucleus_layer.data)
            )
            # The new projection supersedes any carried per-object masks; reset the
            # dict so a later re-derive cannot resurrect the prior image's masks.
            self._state.reset_object_masks_for_target("nucleus")
            raw_prediction_for_state = raw_prediction.copy()
            self._state.prediction.record_nucleus_inference(
                raw_prediction_for_state,
                outcome.new_prediction_source_model_id,
                model_identity=model_identity,
                prediction_settings=applied_prediction_settings(
                    prediction_settings, target_data,
                    handmade=not outcome.prediction_taken_whole,
                    previous_settings=self._state.prediction.prediction_settings_by_type.get("nucleus"),
                    previous_mask=current.nucleus_mask_data,
                    previous_prediction=current.prior_baseline,
                ),
            )
            # The baseline the next run compares the layer against is the
            # filtered prediction as placed: a nucleus the merge gave a fresh
            # label is recorded under that label, not read as painted.
            self._state.prediction.record_filtered_nucleus(
                np.asarray(outcome.prediction_as_placed).copy(),
                PredictionRegistry.nucleus_filter_cache_key(
                    raw_prediction_for_state,
                    self._state.pixel_size.value,
                    self._state.filter_params.nucleus_filter,
                ),
            )
            self._state.prediction.record_imported_pixels(
                "nucleus",
                outcome.new_imported_from_prediction_mask,
                source=prior_imported_source,
            )
            self._state.prediction.record_mask_when_opened(
                "nucleus", outcome.mask_when_opened
            )

            followup_parts: list[str] = []
            filtered_count = len(label_ids(filtered_prediction))
            if outcome.removed_count:
                followup_parts.append(
                    f"{outcome.removed_count} small objects removed"
                )
            nuclei_changed = current.nucleus_mask_data is None or not np.array_equal(
                current.nucleus_mask_data, np.asarray(target_data)
            )
            if self._state.link.links and nuclei_changed:
                # A nucleus relabel refreshes the machine suggestion tier but
                # must never erase a reviewer's confirmed parent assignments or
                # explicit no-parent decisions. Drop only the machine
                # suggestions; the auto-bootstrap re-seeds proximity predictions
                # for the freed cilia and flags any reviewed link whose parent
                # nucleus vanished. A run that kept every nucleus as it was
                # leaves the suggestions alone: they still describe the same
                # nuclei, and the auto-bootstrap, which runs only when a mask
                # changes, would not put back what was dropped.
                self._state.link.discard_machine_suggestions()
            if outcome.split_records:
                followup_parts.append(_short_split_fragment(outcome.split_records))
            # The pixels of a stray piece are not in the mask on the canvas; the
            # harness drops them for a runner that declares it segments nuclei,
            # the post-processing above for any other.
            dropped_text = stray_pieces_dropped_sentence(
                int(stray_pieces_dropped) + int(filter_result.stray_pieces_dropped)
            )
            if dropped_text:
                followup_parts.append(dropped_text)

            warning_details, details_button_text = _run_details_parts(
                result_text=outcome.result_text,
                source_model_id=source_model_id,
                device_label=device_label,
                elapsed_seconds=elapsed_seconds,
                followup_parts=tuple(followup_parts),
                warning_messages=warning_messages,
            )
            success_text = _run_success_text("nucleus", filtered_count, elapsed_seconds)
            opened_fragment = _opened_objects_fragment(
                "nucleus",
                opened=current.mask_when_opened,
                kept=outcome.mask_when_opened,
                before=current.nucleus_mask_data,
                after=np.asarray(target_data),
            )
            if opened_fragment is not None:
                success_text = f"{success_text}; {opened_fragment}"
            if outcome.split_records:
                success_text = f"{success_text}; {_short_split_fragment(outcome.split_records)}"
            if dropped_text:
                success_text = f"{success_text}; {dropped_text}"
            ports.emit_status(
                label,
                f"{success_text}.",
                tooltip=warning_details,
                details_button_text=details_button_text,
            )
            log_run_success(
                self._state,
                target="nucleus",
                merge_policy=self._execution.nucleus_merge_policy,
                source_model_id=source_model_id,
                device=device_label,
                elapsed_seconds=elapsed_seconds,
                output_shape=raw_prediction.shape,
                object_count=filtered_count,
            )
            ports.refresh_controls()
        except Exception as err:
            # Raised into the Qt event loop, the failure would leave the run
            # line saying the run is under way and a queued cilium run waiting.
            self._pending_cilium_after_nucleus = False
            ports.emit_failure(
                label,
                _recording_failed_text(
                    "Nucleus run", err, undo_takes_it_back=replacing and written
                ),
            )
        finally:
            # The dock groups everything between these two signals into one
            # undo step; a failure while recording the run must still close it.
            if replacing:
                ports.emit_layer_replaced("nucleus")
        ports.emit_run_applied()

    def on_nucleus_failed(
        self,
        report: InferenceFailureReport,
        log_directory: str,
    ) -> None:
        # The "Nucleus run failed:" prefix lets the section's ready-status
        # guard recognize this label as a result and not clear it when the
        # worker thread finishes.
        self._pending_cilium_after_nucleus = False
        self._pending_nucleus_model_identity = None
        self._pending_nucleus_settings = None
        message = report.user_message
        if not message.startswith("Nucleus run "):
            message = f"Nucleus run failed: {message}"
        log_context = self._execution.nucleus_log_context
        log_run_failure(
            self._state,
            target="nucleus",
            failure_kind=report.failure_kind,
            message=message,
            detail=report.detail_message,
            log_directory=log_directory,
            log_context=log_context,
            elapsed_seconds=self._execution.elapsed_for_log_context(log_context),
        )
        ports = self._ports
        ports.emit_failure(ports.nucleus_status_label, message)
        ports.populate_failure_panel(
            details_text=ports.nucleus_details_panel,
            details_button=ports.nucleus_show_details_button,
            report=report,
            log_directory=log_directory,
        )

    def _create_nucleus_layer(self, image_shape: tuple[int, ...]):
        h, w = image_shape[-2], image_shape[-1]
        layer = create_nucleus_companion_layer(self._viewer, height=h, width=w)
        self._state.layers.replace_after_inference("nucleus", layer)
        return layer

    # -- Cilium run -----------------------------------------------------

    def run_cilium(
        self,
        *,
        merge_policy: str = "auto",
        downstream_records_present: bool | None = None,
    ) -> None:
        if downstream_records_present is None:
            downstream_records_present = bool(
                self._state.link.links or self._state.basal_body.annotations
            )
        ports = self._ports
        label = ports.cilium_status_label
        issue = ports.cilium_run_blocker()
        if issue is not None:
            self._clear_conditioned_nucleus_result_state()
            log_run_attempt(
                self._state,
                target="cilium",
                result="blocked",
                merge_policy=merge_policy,
                reason=issue,
                profile_id=self._resolver._selected_cilium_profile_id(),
            )
            ports.emit_status(label, issue, ends_run=False)
            return

        ports.disable_cilium_run_buttons()
        ports.emit_progress(label, "Preparing to find cilia…")

        nucleus_image_layer = ports.find_image_layer_for_marker(_NUCLEUS_MARKER_ID)
        cilium_image_layer = ports.find_cilium_model_image_layer()
        if nucleus_image_layer is None or cilium_image_layer is None:
            self._fail_cilium("The nucleus or cilium channel is no longer open.")
            return
        if not self._controller._valid_pixel_size_um(self._state.pixel_size.value):
            self._fail_cilium(f"{pixel_size_requirement()} on the Load images tab first.")
            return
        plausibility_blocker = _pixel_size_plausibility_blocker(self._state.pixel_size)
        if plausibility_blocker is not None:
            self._fail_cilium(plausibility_blocker)
            return
        nucleus_image = np.asarray(nucleus_image_layer.data)
        cilium_image = np.asarray(cilium_image_layer.data)
        if nucleus_image.ndim != 2 or cilium_image.ndim != 2:
            self._fail_cilium(
                "Cilia are found in 2-D nucleus and cilium channels; these have "
                f"shapes {nucleus_image.shape} and {cilium_image.shape}."
            )
            return
        if nucleus_image.shape != cilium_image.shape:
            self._fail_cilium(
                "The nucleus and cilium channels differ in shape: "
                f"{nucleus_image.shape} and {cilium_image.shape}."
            )
            return

        depends_on_nuclei = False
        cilium_filter_overrides = dict(ports.cilium_filter_overrides_for_run())
        try:
            cilium_length_bounds = ports.cilium_length_bounds_for_run()
        except ValueError:
            self._fail_cilium(
                "Set max cilium length above min cilium length under Advanced."
            )
            return
        nucleus_mask_layer = self._state.layers.nucleus_mask_layer
        object_count_hint = (
            None
            if nucleus_mask_layer is None
            else len(label_ids(np.asarray(nucleus_mask_layer.data)))
        )

        if self._resolver._cilium_runner_factory is not None:
            try:
                runner = self._resolver._make_cilium_runner()
            except ImportError as err:
                self._fail_cilium(user_facing_failure("Cilium run", err))
                return
            except Exception as err:
                self._fail_cilium(user_facing_failure("Cilium run", err))
                return
            try:
                runner_source_model_id(runner)
                device_label = _public_device_label(runner_device_label(runner))
            except ValueError as err:
                self._fail_cilium(user_facing_failure("Cilium run", err))
                return
            extra_env: Mapping[str, str] | None = None
            runner_id_for_dispatch: str | None = None
            prior_nucleus_instances: np.ndarray | None = None
        else:
            runner = None
            profile_id = self._resolver._selected_cilium_profile_id()
            if profile_id is None:
                self._fail_cilium("Choose a cilium model.")
                return
            runner_id_for_dispatch = self._resolver._runner_id_for_cilium_profile(
                profile_id
            )
            if runner_id_for_dispatch is None:
                self._fail_cilium(
                    "Cilium run unavailable: the selected profile is no longer "
                    "installed."
                )
                return
            try:
                spec = get_inference_runner(runner_id_for_dispatch)
            except KeyError:
                _LOG.error(
                    "cilium runner %s is not registered", runner_id_for_dispatch
                )
                self._fail_cilium(RUNNER_NOT_REGISTERED)
                return
            try:
                device_info = probe_device_for_runner(spec)
            except Exception as err:
                self._fail_cilium(user_facing_failure("Cilium run", err))
                return
            device_label = _public_device_label(device_info.label)
            extra_env = {CILIUM_PROFILE_ID_ENV_VAR: profile_id}
            resolved_cilium = self._state.cilium_model_channel()
            active_cilium_marker = (
                None if resolved_cilium.assignment is None else resolved_cilium.assignment.marker_id
            )
            cilium_filter_overrides.update(
                cilium_runner_role_kwarg(profile_id, active_cilium_marker)
            )
            prior_nucleus_instances: np.ndarray | None = None
            selected_profile = self._resolver._selected_cilium_profile()
            if (
                selected_profile is not None
                and selected_profile.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT
            ):
                depends_on_nuclei = True
                nucleus_profile_id = self._resolver._selected_nucleus_runner_id()
                if nucleus_profile_id is None:
                    self._fail_cilium(
                        "Cilium run unavailable: conditioned inference requires "
                        "a selected nucleus profile."
                    )
                    return
                extra_env.update(nucleus_dispatch_extra_env(nucleus_profile_id))
                diameter_env_value = self._nucleus_diameter_env_value(
                    pixel_size_um=float(self._state.pixel_size.value),
                    nucleus_image_shape=tuple(int(dim) for dim in nucleus_image.shape),
                )
                if diameter_env_value is not None:
                    extra_env[NUCLEUS_DIAMETER_PX_ENV_VAR] = diameter_env_value
                from ciliascope.inference.legacy_runners.conditioned_cilium_spec import (
                    estimate_nucleus_object_count_hint,
                )

                object_count_hint = estimate_nucleus_object_count_hint(
                    nucleus_image,
                    pixel_size_um=float(self._state.pixel_size.value),
                    nucleus_diameter_px=(
                        None
                        if diameter_env_value is None
                        else float(diameter_env_value)
                    ),
                )
            elif (
                selected_profile is not None
                and selected_profile.artifact_format == NNUNET_CILIUM_ARTIFACT_FORMAT
                and selected_profile.model_dir is not None
            ):
                from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
                    MODEL_MANIFEST_FILENAME,
                    NnUnetCiliumInferenceManifest,
                )

                manifest_path = Path(selected_profile.model_dir) / MODEL_MANIFEST_FILENAME
                if (
                    manifest_path.is_file()
                    and NnUnetCiliumInferenceManifest.read_yaml(manifest_path).requires_nucleus_prior
                ):
                    depends_on_nuclei = True
                    if (
                        nucleus_mask_layer is not None
                        and np.asarray(nucleus_mask_layer.data).shape == nucleus_image.shape
                    ):
                        prior_nucleus_instances = np.asarray(nucleus_mask_layer.data).copy()
                    if prior_nucleus_instances is None:
                        nucleus_profile_id = self._resolver._selected_nucleus_runner_id()
                        if nucleus_profile_id is None:
                            self._fail_cilium(
                                "Cilium run unavailable: this 3-channel cilium model requires "
                                "either a nucleus mask on the image or a selected nucleus profile."
                            )
                            return
                        extra_env.update(nucleus_dispatch_extra_env(nucleus_profile_id))
                        diameter_env_value = self._nucleus_diameter_env_value(
                            pixel_size_um=float(self._state.pixel_size.value),
                            nucleus_image_shape=tuple(int(dim) for dim in nucleus_image.shape),
                        )
                        if diameter_env_value is not None:
                            extra_env[NUCLEUS_DIAMETER_PX_ENV_VAR] = diameter_env_value
            estimate_runner_kwargs = dict(cilium_filter_overrides)
            if prior_nucleus_instances is not None:
                estimate_runner_kwargs["nucleus_instances_path"] = "<precomputed>"
            estimate_context = InferenceEstimateContext(
                pixel_size_um=float(self._state.pixel_size.value),
                extra_env=dict(extra_env),
                runner_kwargs=estimate_runner_kwargs,
                object_count_hint=object_count_hint,
            )
            decision = preflight(
                image_shapes=(tuple(nucleus_image.shape), tuple(cilium_image.shape)),
                dtype=cilium_image.dtype,
                device=device_info,
                estimate_peak_memory=lambda shapes, dtype: spec.estimate_peak_memory(
                    shapes, dtype, context=replace(estimate_context, device_kind=device_info.kind)
                ),
            )
            preflight_runner_label = (
                ports.cilium_model_combo_text().strip() or "the cilium model"
            )
            if not self._controller._handle_preflight_decision(
                status_label=label,
                decision=decision,
                runner_label=preflight_runner_label,
                # "Preparing to find cilia…" is already in the footer.
                ends_run=True,
            ):
                self._clear_conditioned_nucleus_result_state()
                self._ports.refresh_cilium_button()
                self._ports.refresh_cilium_replace_button()
                return

        self._execution.cilium_merge_policy = merge_policy
        if runner is None:
            selected_cilium_profile = self._resolver._selected_cilium_profile()
            if selected_cilium_profile is None:
                self._fail_cilium(
                    "Cilium run unavailable: the selected profile is no longer "
                    "installed."
                )
                return
            try:
                self._pending_cilium_model_identity = (
                    producing_model_identity_for_profile(
                        selected_cilium_profile,
                        target_role="cilium",
                    )
                )
            except ValueError as err:
                self._fail_cilium(_model_files_unverified("Cilium run", err))
                return
        else:
            self._pending_cilium_model_identity = None
        conditioned_cilium = (
            runner is None
            and selected_cilium_profile.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT
        )
        if self._apply_conditioned_nucleus_result or conditioned_cilium:
            selected_nucleus_profile = self._resolver._selected_nucleus_profile()
            if selected_nucleus_profile is None:
                self._fail_cilium(
                    "Cilium run unavailable: the selected nucleus profile is no longer installed."
                )
                return
            try:
                self._pending_conditioned_nucleus_model_identity = (
                    producing_model_identity_for_profile(selected_nucleus_profile)
                )
            except ValueError as err:
                self._fail_cilium(_model_files_unverified("Cilium run", err))
                return
        selected_profile = ports.cilium_model_combo_text().strip() or "selected profile"
        policy_text = self._controller._cilium_run_policy_text(
            merge_policy,
            downstream_records_present,
        )
        ports.emit_progress(label, "Finding cilia…")
        ports.set_status_tooltip(
            label,
            f"Run details: {selected_profile} on {device_label}; {policy_text}.",
        )
        self._pending_cilium_settings = None
        self._pending_conditioned_nucleus_settings = None
        if self._apply_conditioned_nucleus_result or conditioned_cilium:
            self._pending_conditioned_nucleus_settings = self._nucleus_prediction_settings(
                self._pending_conditioned_nucleus_model_identity, nucleus_image_layer
            )
        if self._pending_cilium_model_identity is not None:
            input_layers = (
                (nucleus_image_layer, cilium_image_layer)
                if get_inference_runner(runner_id_for_dispatch).input_arity == 2
                else (cilium_image_layer,)
            )
            input_channels = tuple(self._prediction_input_channel(layer) for layer in input_layers)
            if all(channel is not None for channel in input_channels):
                self._pending_cilium_settings = prediction_settings_for_type(
                    "cilium", model_identity=self._pending_cilium_model_identity,
                    input_channels=input_channels, pixel_size_um=self._state.pixel_size.value,
                    parameters=cilium_prediction_parameters(cilium_filter_overrides, cilium_length_bounds),
                    depends_on_nuclei=depends_on_nuclei,
                    nucleus_prediction=self._pending_conditioned_nucleus_settings if conditioned_cilium else None,
                )
        self._execution.start_cilium(
            runner=runner,
            runner_id=runner_id_for_dispatch,
            extra_env=extra_env,
            nucleus_image=nucleus_image,
            cilium_image=cilium_image,
            pixel_size_um=float(self._state.pixel_size.value),
            cilium_filter_overrides=cilium_filter_overrides,
            cilium_length_bounds=cilium_length_bounds,
            object_count_hint=object_count_hint,
            nucleus_instances=prior_nucleus_instances,
            device_label=device_label,
            context=self._controller._capture_cilium_run_context(),
            on_succeeded=self._ports.cilium_run_succeeded_slot,
            on_failed=self._ports.cilium_run_failed_slot,
        )

    def _fail_cilium(self, message: str) -> None:
        self._pending_cilium_model_identity = None
        self._pending_cilium_settings = None
        self._clear_conditioned_nucleus_result_state()
        self._ports.emit_failure(self._ports.cilium_status_label, message)
        self._ports.refresh_cilium_button()
        self._ports.refresh_cilium_replace_button()

    def on_cilium_succeeded(
        self,
        new_prediction: np.ndarray,
        expected_shape: tuple[int, ...],
        source_model_id: str,
        device_label: str,
        elapsed_seconds: float,
        warning_messages: tuple[str, ...],
        input_fingerprints: object,
        result_metadata: Mapping[str, object] | None = None,
    ) -> None:
        ports = self._ports
        label = ports.cilium_status_label
        model_identity = getattr(self, "_pending_cilium_model_identity", None)
        prediction_settings = getattr(self, "_pending_cilium_settings", None)
        nested_prediction_settings = getattr(self, "_pending_conditioned_nucleus_settings", None)
        self._pending_cilium_settings = None
        self._pending_conditioned_nucleus_settings = None
        apply_nested_nucleus = getattr(
            self, "_apply_conditioned_nucleus_result", False
        )
        nested_model_identity = getattr(
            self, "_pending_conditioned_nucleus_model_identity", None
        )
        self._pending_cilium_model_identity = None
        self._clear_conditioned_nucleus_result_state()
        if not self._controller._cilium_run_context_is_current(
            self._execution.cilium_context
        ):
            log_run_stale_result(
                self._state,
                target="cilium",
                reason="context_changed",
                output_shape=np.asarray(new_prediction).shape,
            )
            ports.emit_status(label, IMAGE_CHANGED_WHILE_FINDING.format(objects="cilia"))
            return
        if not self._cilium_input_fingerprints_are_current(input_fingerprints):
            log_run_stale_result(
                self._state,
                target="cilium",
                reason="image_data_changed",
                output_shape=np.asarray(new_prediction).shape,
            )
            ports.emit_status(label, IMAGE_CHANGED_WHILE_FINDING.format(objects="cilia"))
            return

        preserves_before = (
            self._state.prediction.cilium_view.imported_from_prediction_preserves_on_rerun
        )
        cilium_layer_before = self._state.layers.mask_layer
        try:
            cilium_imported_from_prediction_mask = (
                prediction_import_for_rerun(
                    self._state.prediction.cilium_view.imported_from_prediction_mask,
                    None if cilium_layer_before is None else cilium_layer_before.data,
                )
                if preserves_before
                else None
            )
        except InputRefusal as err:
            ports.emit_failure(label, user_facing_failure("Cilium run", err))
            return

        metadata = dict(result_metadata or {})
        cascade_parentage: CascadeParentage | None = None
        if apply_nested_nucleus:
            nested_nucleus = metadata.get("nucleus_instances")
            if nested_nucleus is None:
                ports.emit_failure(
                    label,
                    "Cilium run failed: conditioned prediction did not return its nucleus labels.",
                )
                return
            nested_array = np.asarray(nested_nucleus)
            provenance = metadata.get("provenance")
            provenance_map = provenance if isinstance(provenance, Mapping) else {}
            # Record the nucleus that actually produced this prior, which is the
            # one the user selected, not the nucleus the cilium model was
            # conditioned on. The two agree in the common case, but a
            # conditioned model may run on a different role-compatible nucleus,
            # and the provenance must name the nucleus that truly ran.
            nucleus_source_model_id = str(
                self._resolver._selected_nucleus_runner_id()
                or provenance_map.get("nucleus_model_id")
                or ""
            )
            phase_durations = metadata.get("phase_durations_s")
            phase_map = phase_durations if isinstance(phase_durations, Mapping) else {}
            self._execution.nucleus_context = self._controller._capture_nucleus_run_context()
            self._execution.nucleus_merge_policy = "auto"
            self._pending_nucleus_model_identity = nested_model_identity
            self._pending_nucleus_settings = nested_prediction_settings
            self.on_nucleus_succeeded(
                nested_array,
                expected_shape,
                nucleus_source_model_id,
                device_label,
                float(phase_map.get("nucleus_inference", 0.0)),
                (),
                int(metadata.get("nucleus_stray_pieces_dropped") or 0),
            )
            recorded_nucleus = self._state.prediction.nucleus_view.predicted_mask
            if recorded_nucleus is None or not np.array_equal(
                np.asarray(recorded_nucleus), nested_array
            ):
                ports.emit_failure(
                    label,
                    "Cilium run failed: nested nucleus labels could not be applied.",
                )
                return
            assignments = metadata.get("parent_assignments")
            if isinstance(assignments, Mapping):
                distances = metadata.get("centroid_distances_px")
                cascade_parentage = CascadeParentage(
                    parent_assignments={
                        int(cilium): None if parent is None else int(parent)
                        for cilium, parent in assignments.items()
                    },
                    model_cilium_labels=np.asarray(new_prediction).copy(),
                    model_nucleus_labels=nested_array.copy(),
                    centroid_distances_px=(
                        dict(distances) if isinstance(distances, Mapping) else {}
                    ),
                )

        target_layer = self._state.layers.mask_layer
        cilium_view = self._state.prediction.cilium_view
        prior_imported_was_preserved = (
            cilium_imported_from_prediction_mask is not None
            and bool(np.any(np.asarray(cilium_imported_from_prediction_mask) != 0))
        )
        prior_imported_source = (
            self._state.prediction.cilium_imported_from_prediction_source
        )
        current = CiliumRunCurrentState(
            cilium_mask_data=(
                np.asarray(target_layer.data) if target_layer is not None else None
            ),
            cilium_imported_from_prediction_mask=cilium_imported_from_prediction_mask,
            prior_prediction=cilium_view.predicted_mask,
            expected_shape=expected_shape,
            prior_parent_link_ids=tuple(self._state.link.links.keys()),
            prior_basal_body_ids=tuple(self._state.basal_body.annotations.keys()),
            mask_when_opened=self._state.prediction.mask_when_opened("cilium"),
        )
        base_side = metadata.get("base_side")
        outcome = apply_cilium_run_result(
            current=current,
            result=CiliumRunResult(
                new_prediction=np.asarray(new_prediction),
                source_model_id=source_model_id,
                base_points=(
                    dict(base_side.base_coordinates) if base_side is not None else {}
                ),
            ),
            merge_policy=self._execution.cilium_merge_policy,
        )
        if outcome.status == "rejected":
            ports.emit_failure(label, outcome.failure_message or "Cilium run failed.")
            return

        target_data = outcome.new_mask_data
        replacing = not outcome.needs_layer_creation
        written = False
        # Whether the run was recorded in full, its status line included.
        recorded = False
        if replacing:
            ports.emit_layer_replacing("cilium")
        try:
            if not replacing:
                target_layer = self._create_cilium_layer(target_data)
            else:
                self._sync_cilium_layer_spatial_transform(target_layer)
                target_layer.data = target_data
            written = True
            # The new projection supersedes any carried per-object masks; reset the
            # dict so a later re-derive cannot resurrect the prior image's masks.
            self._state.reset_object_masks_for_target("cilium")
            # The prediction is recorded as it went on the layer, a label in
            # pieces given a label per piece; the model's array would differ from
            # an untouched layer there and read as painted edits on the next run.
            prediction_as_placed = np.asarray(outcome.prediction_as_placed)
            self._state.prediction.record_cilium_inference(
                prediction_as_placed.copy(),
                outcome.new_prediction_source_model_id,
                model_identity=model_identity,
                # What the harness's length bound did to these detections;
                # it travels with the cilia into the stored package.
                length_bounds=metadata.get("cilium_length_bounds"),
                prediction_settings=applied_prediction_settings(
                    prediction_settings, target_data, handmade=not outcome.prediction_taken_whole,
                    previous_settings=self._state.prediction.prediction_settings_by_type.get("cilium"),
                    previous_mask=current.cilium_mask_data,
                    previous_prediction=current.prior_prediction,
                ),
            )
            # record_imported_pixels resets preserves to True. The branch
            # below decides the final preserves value from the pre-call
            # state captured above.
            if prior_imported_was_preserved:
                self._state.prediction.record_imported_pixels(
                    "cilium",
                    outcome.new_imported_from_prediction_mask,
                    source=prior_imported_source,
                )
            else:
                self._state.prediction.record_imported_pixels(
                    "cilium", outcome.new_imported_from_prediction_mask
                )
            if self._execution.cilium_merge_policy != "replace_all" and (
                outcome.needs_layer_creation or not preserves_before
            ):
                self._state.prediction.record_imported_pixels(
                    "cilium", prediction_as_placed.copy()
                )
                self._state.prediction.set_preserves_on_rerun("cilium", False)
            self._state.prediction.record_mask_when_opened(
                "cilium", outcome.mask_when_opened
            )

            followup_parts: list[str] = []
            cleared_records_fragment: str | None = None
            if outcome.parent_links_to_clear or outcome.basal_body_annotations_to_clear:
                link_ids = {int(cilium_id) for cilium_id in outcome.parent_links_to_clear}
                basal_body_ids = {
                    int(cilium_id) for cilium_id in outcome.basal_body_annotations_to_clear
                }
                parent_link_count = sum(
                    1 for cilium_id in link_ids if cilium_id in self._state.link.links
                )
                basal_body_count = sum(
                    1
                    for cilium_id in basal_body_ids
                    if cilium_id in self._state.basal_body.annotations
                )
                self._state.relationships.notify_cilium_ids_disappeared(
                    link_ids=link_ids,
                    basal_body_ids=basal_body_ids,
                )
                cleared_parts: list[str] = []
                counted_parts: list[str] = []
                if parent_link_count:
                    cleared_parts.append("links")
                    counted_parts.append(
                        f"{parent_link_count} link{'s' if parent_link_count != 1 else ''}"
                    )
                if basal_body_count:
                    cleared_parts.append("basal bodies")
                    counted_parts.append(
                        f"{basal_body_count} basal "
                        f"{'bodies' if basal_body_count != 1 else 'body'}"
                    )
                if cleared_parts:
                    followup_parts.append(
                        f"{_join_human_list(cleared_parts).capitalize()} cleared for re-review"
                    )
                    # Only the records of cilia the prediction changed or removed
                    # are cleared; the count says how much reviewed work that was.
                    cleared_records_fragment = (
                        f"{_join_human_list(counted_parts)} cleared for re-review"
                    )
            if cascade_parentage is not None:
                # The cascade's links, carried onto the nuclei Find's size
                # filter kept and the cilia the run placed, as a folder run
                # carries them.
                ports.carry_cascade_parentage(cascade_parentage)
            if outcome.split_records:
                followup_parts.append(_short_split_fragment(outcome.split_records))
            base_points_fragment = None
            if base_side is not None:
                base_points_fragment = self._place_model_base_points(
                    base_side,
                    outcome.placed_base_points,
                    source_model_id=source_model_id,
                    record_undo_step=not replacing,
                )
                followup_parts.append(base_points_fragment)
            length_bounds_fragment = _length_bounds_fragment(
                metadata.get("cilium_length_bounds")
            )
            if length_bounds_fragment is not None:
                followup_parts.append(length_bounds_fragment)

            predicted_count = len(label_ids(np.asarray(new_prediction)))
            warning_details, details_button_text = _run_details_parts(
                result_text=outcome.result_text,
                source_model_id=source_model_id,
                device_label=device_label,
                elapsed_seconds=elapsed_seconds,
                followup_parts=tuple(followup_parts),
                warning_messages=warning_messages,
            )
            success_text = _run_success_text("cilium", predicted_count, elapsed_seconds)
            opened_fragment = _opened_objects_fragment(
                "cilium",
                opened=current.mask_when_opened,
                kept=outcome.mask_when_opened,
                before=current.cilium_mask_data,
                after=np.asarray(outcome.new_mask_data),
            )
            if opened_fragment is not None:
                success_text = f"{success_text}; {opened_fragment}"
            if outcome.split_records:
                success_text = f"{success_text}; {_short_split_fragment(outcome.split_records)}"
            # On the status line itself, not only behind Details: a user who
            # re-runs a field and sees fewer objects needs to read why without
            # opening a panel first.
            if length_bounds_fragment is not None:
                success_text = f"{success_text}; {length_bounds_fragment}"
            # Reviewed links and basal bodies are a person's work; how many the
            # prediction cleared is said on the line, not only behind Details.
            if cleared_records_fragment is not None:
                success_text = f"{success_text}; {cleared_records_fragment}"
            if base_points_fragment is not None:
                success_text = f"{success_text}; {base_points_fragment}"
            ports.emit_status(
                label,
                f"{success_text}.",
                tooltip=warning_details,
                details_button_text=details_button_text,
            )
            log_run_success(
                self._state,
                target="cilium",
                merge_policy=self._execution.cilium_merge_policy,
                source_model_id=source_model_id,
                device=device_label,
                elapsed_seconds=elapsed_seconds,
                output_shape=np.asarray(new_prediction).shape,
                object_count=predicted_count,
                phase_durations_s=(
                    metadata.get("phase_durations_s")
                    if isinstance(metadata.get("phase_durations_s"), Mapping)
                    else None
                ),
                object_counts=(
                    metadata.get("object_counts")
                    if isinstance(metadata.get("object_counts"), Mapping)
                    else None
                ),
            )
            recorded = True
        except Exception as err:
            # Raised into the Qt event loop, the failure would leave the run
            # line saying the run is under way.
            ports.emit_failure(
                label,
                _recording_failed_text(
                    "Cilium run", err, undo_takes_it_back=replacing and written
                ),
            )
        finally:
            # The dock groups everything between these two signals into one
            # undo step; a failure while recording the run must still close it.
            if replacing:
                ports.emit_layer_replaced("cilium")
        if recorded and outcome.prediction_taken_whole:
            # Every cilium on the mask is one this run found, with the
            # channel the cilium model reads now; none is one the image was
            # opened with.
            ports.emit_cilium_mask_found_whole()
        ports.emit_run_applied()

    def _place_model_base_points(
        self,
        base_side,
        placed_points,
        *,
        source_model_id: str,
        record_undo_step: bool,
    ) -> str:
        """Write a run's predicted base points as predicted basal-body records.

        ``placed_points`` are keyed by the labels their cilia took on the
        mask. A cilium a person already decided, or one with a
        centrosome-channel suggestion, keeps its record. Inside a
        layer replacement the write folds into that undo step; when the run
        created the layer, ``record_undo_step`` asks the Basal tab to record
        one. Returns the status fragment naming what was placed.

        An image whose basal bodies are turned off in its per-image overrides
        has the Basal bodies section closed and its records set aside on the
        next open, so no point is written there; the fragment says why the
        model's points are absent.

        The run's line is also the dock footer's, one line of a narrow dock,
        so the fragment is kept short enough that the count and where to
        review the points fit beside the cilium count.
        """

        overrides = getattr(self._state, "spec_overrides", None)
        if overrides is not None and overrides.basal_body_suggestion_disabled:
            count = len(placed_points)
            return (
                f"{count} base point{'s' if count != 1 else ''} not placed: "
                "Basal bodies is off for this image"
            )
        before = self._state.basal_body.record_full_snapshot()
        merged = merge_predicted_base_points(
            self._state.basal_body.annotations,
            placed_points,
            recipe_id=base_side.provenance.recipe_id,
            source_model_profile_id=source_model_id,
        )
        if merged.changed:
            self._state.basal_body.replace_annotations(merged.annotations)
            if record_undo_step:
                self._ports.record_model_base_points(before)
        # Every point that stands as the model's after the run, counting one a
        # re-run left exactly as it was, so an unchanged re-run does not read
        # as having placed none.
        present = len(placed_points) - merged.kept_human - merged.kept_suggestion
        fragment = f"{present} base point{'s' if present != 1 else ''} in Basal bodies"
        kept: list[str] = []
        if merged.kept_human:
            kept.append(f"{merged.kept_human} kept a person's decision")
        if merged.kept_suggestion:
            kept.append(f"{merged.kept_suggestion} kept a centrosome suggestion")
        if kept:
            fragment = f"{fragment} ({'; '.join(kept)})"
        return fragment

    def _cilium_input_fingerprints_are_current(
        self,
        input_fingerprints: object,
    ) -> bool:
        if not isinstance(input_fingerprints, tuple) or len(input_fingerprints) != 2:
            return False
        ports = self._ports
        nucleus_image_layer = ports.find_image_layer_for_marker(_NUCLEUS_MARKER_ID)
        cilium_image_layer = ports.find_cilium_model_image_layer()
        if nucleus_image_layer is None or cilium_image_layer is None:
            return False
        current = (
            hash_sample_array(np.asarray(nucleus_image_layer.data)),
            hash_sample_array(np.asarray(cilium_image_layer.data)),
        )
        return current == input_fingerprints

    def on_cilium_failed(
        self,
        report: InferenceFailureReport,
        log_directory: str,
    ) -> None:
        message = report.user_message
        self._pending_cilium_model_identity = None
        self._pending_cilium_settings = None
        self._clear_conditioned_nucleus_result_state()
        if not message.startswith("Cilium run "):
            message = f"Cilium run failed: {message}"
        log_context = self._execution.cilium_log_context
        log_run_failure(
            self._state,
            target="cilium",
            failure_kind=report.failure_kind,
            message=message,
            detail=report.detail_message,
            log_directory=log_directory,
            log_context=log_context,
            elapsed_seconds=self._execution.elapsed_for_log_context(log_context),
        )
        ports = self._ports
        ports.emit_failure(ports.cilium_status_label, message)
        ports.populate_failure_panel(
            details_text=ports.cilium_details_panel,
            details_button=ports.cilium_show_details_button,
            report=report,
            log_directory=log_directory,
        )

    def _create_cilium_layer(self, data: np.ndarray):
        schema = get_mask_schema(CILIUM_INSTANCE.schema_id)
        layer = self._ports.add_cilium_labels_layer(
            np.asarray(data, dtype=np.uint16),
            f"{schema.schema_id} mask",
        )
        self._sync_cilium_layer_spatial_transform(layer)
        layer.brush_size = schema.default_brush_size_px
        layer.selected_label = max(1, int(np.max(data)) + 1)
        self._ports.style_cilium_labels_layer(layer)
        self._ports.set_active_layer(layer)
        self._state.schema = schema
        self._state.layers.replace_after_inference("cilium", layer)
        return layer

    def _sync_cilium_layer_spatial_transform(self, layer) -> None:
        transform = self._ports.cilium_image_scale_translate()
        if transform is None:
            return
        scale, translate = transform
        layer.scale = scale
        layer.translate = translate
