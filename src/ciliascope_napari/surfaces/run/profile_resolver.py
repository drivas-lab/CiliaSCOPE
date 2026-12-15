"""Profile and runner resolution for the Run section.

Centralises profile discovery, caching, preference resolution,
and test-factory runner construction so :class:`RunSection` can
delegate without carrying the bookkeeping inline.
"""

from __future__ import annotations

import logging

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    NNUNET_CILIUM_ARTIFACT_FORMAT,
    UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL,
)
from ciliascope.contracts.sample_package import NucleusInstanceProvenance, nucleus_pixel_digest
from ciliascope.data.labels import foreground_labels
from ciliascope.errors import NucleusRunnerNotInstalled, NucleusRunnerUnknown
from ciliascope.inference.profiles.artifact_registry import (
    AvailableCiliumProfile,
    default_cilium_profile_id,
    release_aware_cilium_profiles,
)
from ciliascope.inference.profiles.model_profile_store import (
    InferenceProfile,
    ModelProfileStore,
    clear_profile_cache,
    default_profile_id_among,
)
from ciliascope.inference.profiles.click_add import cilium_click_add_refusal
from ciliascope.inference.profiles.model_release_store import ModelReleaseStore
from ciliascope.inference.postprocess.nucleus_postprocess import (
    NucleusPostprocessResult,
    postprocess_nucleus_prediction_for_editing,
)
from ciliascope.inference.runners.nucleus_runner import (
    get_nucleus_runner_info as _default_get_nucleus_runner_info,
)
from ciliascope.inference.runners.nucleus_runner import (
    iter_available_nucleus_runners as _default_iter_available_nucleus_runners,
)
from ciliascope.inference.runners.nucleus_runner import (
    nucleus_runner_requires_accelerator,
)
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.registries.prediction_registry import PredictionRegistry
from ciliascope_napari.surfaces.run.helpers import (
    _nucleus_runner_not_installed_message,
    _nucleus_runner_unknown_message,
    nucleus_profile_display_name,
)
from ciliascope_napari.surfaces.run.records import (
    CiliumProfileFallback,
    format_cilium_profile_fallback,
)
from ciliascope_napari.shared.copy.failure_text import user_facing_failure

_NUCLEUS_PREDICTED_COMPANION_ROLE = "nucleus_predicted"
_CILIUM_PREDICTED_COMPANION_ROLE = "cilium_predicted"

_LOG = logging.getLogger("ciliascope_napari")

# The chosen model has no files on this computer, or names a way of
# running it that this install lacks.
_MODEL_CANNOT_RUN_HERE = "This model can't run here; choose another."
# A cilium model trained with a nucleus channel needs a nucleus model run
# first; the nucleus picker is under Advanced.
_NEEDS_A_NUCLEUS_MODEL = "This cilium model needs a nucleus model. Choose one under Advanced."

RUNNER_NOT_REGISTERED = _MODEL_CANNOT_RUN_HERE


@dataclass(frozen=True)
class NucleusProfileOption:
    """One nucleus picker row, runnable or disabled with a reason."""

    profile_id: str
    display_name: str
    unavailable_reasons: tuple[str, ...] = ()
    model_status: str | None = None
    held_out_note: str | None = None


def _unavailable_reason_text(reasons: tuple[str, ...]) -> str | None:
    cleaned = tuple(str(reason).strip() for reason in reasons if str(reason).strip())
    if not cleaned:
        return None
    return " ".join(cleaned)


def default_discover_nucleus_profiles() -> tuple[InferenceProfile, ...]:
    """Discover installed nucleus profiles for the Run-section combo.

    Mirrors the cilium combo's discovery: the model store is the single
    source for both the built-in runner-default profiles and any
    fine-tuned profile (e.g. a Cellpose-SAM checkpoint) dropped into the
    user model root. Hashes are not verified here -- discovery stays
    cheap on the UI path -- so a checkpoint surfaces as long as its
    manifest and runner resolve.
    """

    profiles, _errors = ModelProfileStore(verify_hashes=False).discover("nucleus")
    return profiles


def nucleus_provenance_for_written_layer(
    existing: tuple[NucleusInstanceProvenance, ...],
    result: NucleusPostprocessResult,
    written: np.ndarray,
) -> tuple[NucleusInstanceProvenance, ...]:
    """Return the provenance tuple for a nucleus layer built from ``result``.

    Records are keyed to field nucleus ids, and the filter's output labels
    are field ids only for objects the layer took from the filtered
    prediction unchanged. A merge that keeps the annotator's edits (and the
    split pass after it) can renumber those objects or keep edited nuclei,
    such as click-added ones, whose ids the filter also emits for other
    objects. So a written id counts as taken from the prediction only when
    it covers exactly the pixels of one filtered label; that id gets the
    filter's record for the label, or no record if the filter fitted none.
    Every other written id keeps its existing record, and records for ids no
    longer in the layer are dropped. When the layer is the filtered
    prediction itself, the result is the filter's records.
    """

    filtered = np.asarray(result.labels)
    layer = np.asarray(written)
    taken: dict[int, int] = {}
    if filtered.shape == layer.shape:
        w = layer.ravel().astype(np.int64)
        f = filtered.ravel().astype(np.int64)
        foreground = (w > 0) | (f > 0)
        w = w[foreground]
        f = f[foreground]
        w_ids, w_counts = np.unique(w, return_counts=True)
        f_ids, f_counts = np.unique(f, return_counts=True)
        w_count = dict(zip(w_ids.tolist(), w_counts.tolist()))
        f_count = dict(zip(f_ids.tolist(), f_counts.tolist()))
        stride = int(f.max(initial=0)) + 1
        pair_codes, pair_counts = np.unique(w * stride + f, return_counts=True)
        for code, count in zip(pair_codes.tolist(), pair_counts.tolist()):
            written_id, filtered_id = divmod(int(code), stride)
            if (
                written_id > 0
                and filtered_id > 0
                and count == w_count[written_id] == f_count[filtered_id]
            ):
                taken[filtered_id] = written_id
    present = foreground_labels(layer)
    taken_ids = set(taken.values())
    kept = [
        record
        for record in existing
        if int(record.nucleus_id) in present
        and int(record.nucleus_id) not in taken_ids
    ]
    fresh = [
        NucleusInstanceProvenance(
            nucleus_id=taken[int(record.output_label)],
            diameter_estimated_from_arc=record.diameter_estimated_from_arc,
            visible_arc_angle_deg=record.visible_arc_angle_deg,
            fitted_diameter_um=record.fitted_diameter_um,
            pixel_set_sha256=nucleus_pixel_digest(layer, taken[int(record.output_label)]),
        )
        for record in result.recovery_records
        if int(record.output_label) in taken
    ]
    return tuple(kept + fresh)


class CiliumProfileResolver:
    """Profile/runner discovery, caching, and preference resolution.

    Plain Python class -- no Qt imports.  Constructed with keyword-only
    arguments so :class:`RunSection` can wire it up in ``__init__``.
    """

    def __init__(
        self,
        *,
        state: AnnotationState,
        nucleus_runner_factories: Mapping[str, Callable[[], object]] | None = None,
        cilium_runner_factory: Callable[[], object] | None = None,
        get_cilium_combo_data: Callable[[], object] | None = None,
        get_nucleus_combo_data: Callable[[], object] | None = None,
        iter_available_nucleus_runners: Callable[[], object] = (
            _default_iter_available_nucleus_runners
        ),
        get_nucleus_runner_info: Callable[[str], object] = (
            _default_get_nucleus_runner_info
        ),
        discover_nucleus_profiles: Callable[[], tuple[InferenceProfile, ...]] = (
            default_discover_nucleus_profiles
        ),
    ) -> None:
        self.state = state
        self._nucleus_runner_factories = dict(nucleus_runner_factories or {})
        self._cilium_runner_factory = cilium_runner_factory
        self._get_cilium_combo_data = get_cilium_combo_data or (lambda: None)
        self._get_nucleus_combo_data = get_nucleus_combo_data or (lambda: None)
        self._iter_available_nucleus_runners = iter_available_nucleus_runners
        self._get_nucleus_runner_info = get_nucleus_runner_info
        self._discover_nucleus_profiles_source = discover_nucleus_profiles
        self._nucleus_profile_snapshot: tuple[InferenceProfile, ...] | None = None
        self._cilium_runner_cache: tuple[tuple[str, str], object] | None = None
        self._cilium_profile_snapshot: (
            tuple[tuple[AvailableCiliumProfile, ...], tuple[str, ...]] | None
        ) = None
        # Structured fallback record, refreshed by _recorded_cilium_profile_warning.
        self._cilium_profile_fallback = None

    # -- Cilium profiles ------------------------------------------------

    def refresh_profiles(self) -> None:
        """Drop cached cilium-profile discovery so the next read re-scans.

        Call after a model is trained or installed while the plugin is
        running so the newly written pack becomes selectable without
        restarting the plugin. Clears both this resolver's discovery snapshot
        and the module-level profile-store cache the discovery path consults.
        """

        self._cilium_profile_snapshot = None
        self._nucleus_profile_snapshot = None
        clear_profile_cache()

    def _available_cilium_profiles(self) -> tuple[AvailableCiliumProfile, ...]:
        profiles, _errors = self._discover_cilium_profiles()
        return profiles

    def _discover_cilium_profiles(
        self,
    ) -> tuple[tuple[AvailableCiliumProfile, ...], tuple[str, ...]]:
        if self._cilium_runner_factory is not None:
            return (), ()
        if self._cilium_profile_snapshot is None:
            try:
                profiles, errors = ModelProfileStore(
                    verify_hashes=False
                ).discover("cilium")
                release, release_errors = ModelReleaseStore(
                    verify_hashes=False
                ).active_release()
                self._cilium_profile_snapshot = (
                    release_aware_cilium_profiles(
                        profiles=profiles,
                        active_release=release,
                    ),
                    (*errors, *release_errors),
                )
            except Exception as err:
                self._cilium_profile_snapshot = (
                    (),
                    (user_facing_failure("Model scan", err),),
                )
        return self._cilium_profile_snapshot

    def _selected_cilium_profile_id(self) -> str | None:
        profile_id = self._get_cilium_combo_data()
        if isinstance(profile_id, str) and profile_id:
            return profile_id
        return None

    def _runner_id_for_cilium_profile(self, profile_id: str) -> str | None:
        """Return the inference runner id the named cilium profile dispatches to.

        Returns ``None`` when the profile is not among the discoverable set,
        so the Run section can refuse rather than dispatch a stale selection.
        """

        for profile in self._available_cilium_profiles():
            if profile.profile_id == profile_id:
                return profile.runner_id
        return None

    def _selected_cilium_profile(self) -> AvailableCiliumProfile | None:
        profile_id = self._selected_cilium_profile_id()
        if profile_id is None:
            return None
        for profile in self._available_cilium_profiles():
            if profile.profile_id == profile_id:
                return profile
        return None

    def _cilium_runtime_blocker(self) -> str | None:
        """Return why the selected cilium profile cannot run, runner-aware.

        Branches on the selected profile's artifact format, so each model is
        gated by its own runner's real availability and its own artifact
        check. A profile in a format no cilium runner of this version loads is
        refused with :data:`UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL`. Returns
        ``None`` when the selected profile is runnable.
        """

        profile = self._selected_cilium_profile()
        if profile is None:
            # No discoverable selection; the selection-issue check upstream
            # owns that message.
            return None
        unavailable_reason = _unavailable_reason_text(profile.unavailable_reasons)
        if unavailable_reason is not None:
            return unavailable_reason
        if profile.artifact_format == NNUNET_CILIUM_ARTIFACT_FORMAT:
            return self._nnunet_cilium_runtime_blocker(profile)
        if profile.artifact_format == CONDITIONED_CILIUM_ARTIFACT_FORMAT:
            return self._conditioned_cilium_runtime_blocker(profile)
        return UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL

    @staticmethod
    def _nnunet_cilium_runtime_blocker(
        profile: AvailableCiliumProfile,
    ) -> str | None:
        """Return why a packaged nnU-Net cilium model cannot run, or ``None``.

        It is runnable when its registered runner's declared dependencies are
        importable and the pack's manifest loads. Structural validation only -- the runner re-verifies the
        checkpoint hash before inference, so the gate does not re-hash the
        weights on the UI thread.
        """

        from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
            NnUnetCiliumArtifactError,
            validate_nnunet_cilium_artifact,
        )
        from ciliascope.runtime.runner_contract import (
            get_inference_runner,
            runner_unavailable_reasons,
        )

        try:
            spec = get_inference_runner(profile.runner_id)
        except KeyError:
            _LOG.error("runner %s is not registered", profile.runner_id)
            return RUNNER_NOT_REGISTERED
        reasons = runner_unavailable_reasons(spec)
        if reasons:
            return " ".join(reasons)
        if profile.model_dir is None:
            return _MODEL_CANNOT_RUN_HERE
        try:
            validate_nnunet_cilium_artifact(profile.model_dir, verify_hashes=False)
        except (FileNotFoundError, NnUnetCiliumArtifactError, ValueError) as err:
            # The pack validator refuses with sentences naming the artifact
            # and the missing piece, under its own class; that text is written
            # for the user. A bare ValueError from the manifest reader is a
            # schema violation whose detail belongs in the log.
            return user_facing_failure(
                "Model load", err, authored=(NnUnetCiliumArtifactError,)
            )
        return None

    def _conditioned_cilium_runtime_blocker(
        self,
        profile: AvailableCiliumProfile,
    ) -> str | None:
        from yaml import YAMLError

        from ciliascope.contracts.conditioned_artifacts import (
            ConditionedCiliumArtifactError,
        )
        from ciliascope.inference.legacy_runners.conditioned_cilium_spec import (
            conditioned_cilium_nucleus_mismatch_note,
        )
        from ciliascope.runtime.runner_contract import (
            get_inference_runner,
            runner_unavailable_reasons,
        )

        try:
            spec = get_inference_runner(profile.runner_id)
        except KeyError:
            _LOG.error("runner %s is not registered", profile.runner_id)
            return RUNNER_NOT_REGISTERED
        reasons = runner_unavailable_reasons(spec)
        if reasons:
            return " ".join(reasons)
        if profile.model_dir is None:
            return _MODEL_CANNOT_RUN_HERE
        nucleus_profile_id = self._selected_nucleus_runner_id()
        if nucleus_profile_id is None:
            return _NEEDS_A_NUCLEUS_MODEL
        if nucleus_profile_id not in self._available_nucleus_runner_ids():
            return _NEEDS_A_NUCLEUS_MODEL
        nucleus_runner_id = self._nucleus_runner_id_for_profile_id(nucleus_profile_id)
        try:
            self._get_nucleus_runner_info(nucleus_runner_id)
        except NucleusRunnerNotInstalled as err:
            return _nucleus_runner_not_installed_message(err)
        except NucleusRunnerUnknown as err:
            return _nucleus_runner_unknown_message(err)
        # Validate the artifact so a genuinely broken model blocks. A nucleus
        # mismatch does not: a conditioned model runs on whichever
        # role-compatible nucleus the user selected, the run records that
        # actual nucleus, and the mismatch surfaces as a soft advisory.
        try:
            conditioned_cilium_nucleus_mismatch_note(
                profile.model_dir,
                cilium_profile_id=profile.profile_id,
                nucleus_profile_id=nucleus_profile_id,
                nucleus_runner_id=nucleus_runner_id,
                verify_hashes=False,
            )
        except (OSError, TypeError, ValueError, YAMLError) as err:
            # The conditioned-artifact validator refuses under its own class
            # with a sentence naming the artifact and what is wrong with it.
            return user_facing_failure(
                "Model load", err, authored=(ConditionedCiliumArtifactError,)
            )
        return None

    def conditioned_cilium_nucleus_advisory(self) -> str | None:
        """Return the soft nucleus-mismatch advisory for the current selection.

        A conditioned cilium model consumes a nucleus prior and was trained on
        one nucleus model's predictions. Running it on a different
        role-compatible nucleus is allowed; the run records the nucleus that
        actually produced the prior. This returns the advisory naming that
        divergence so the Run section can surface it under the enabled button,
        or ``None`` when the selection is not a conditioned model, no nucleus is
        selected, or the selected nucleus matches the trained one.

        Callers invoke this only when the cilium run is unblocked, so the
        artifact is already known to load; a genuine load failure here degrades
        to ``None`` (the blocker path owns integrity failures) rather than
        masquerading as an advisory.
        """

        profile = self._selected_cilium_profile()
        if profile is None:
            return None
        if profile.artifact_format != CONDITIONED_CILIUM_ARTIFACT_FORMAT:
            return None
        if profile.model_dir is None:
            return None
        nucleus_profile_id = self._selected_nucleus_runner_id()
        if nucleus_profile_id is None:
            return None
        nucleus_runner_id = self._nucleus_runner_id_for_profile_id(nucleus_profile_id)

        from yaml import YAMLError

        from ciliascope.inference.legacy_runners.conditioned_cilium_spec import (
            conditioned_cilium_nucleus_mismatch_note,
        )

        try:
            return conditioned_cilium_nucleus_mismatch_note(
                profile.model_dir,
                cilium_profile_id=profile.profile_id,
                nucleus_profile_id=nucleus_profile_id,
                nucleus_runner_id=nucleus_runner_id,
                verify_hashes=False,
            )
        except (OSError, TypeError, ValueError, YAMLError):
            return None

    def _preferred_cilium_profile_id(
        self,
        *,
        available_profiles: tuple[AvailableCiliumProfile, ...],
        available_ids: tuple[str, ...],
        recorded_id: str | None,
        preferred_id: str | None,
        previous_id: str | None,
    ) -> str | None:
        for candidate in (previous_id, recorded_id, preferred_id):
            if candidate in available_ids:
                return candidate
        default_id = default_cilium_profile_id(available_profiles)
        if default_id in available_ids:
            return default_id
        if len(available_ids) == 1:
            return available_ids[0]
        return None

    def _recorded_cilium_profile_fallback(
        self,
        *,
        recorded_id: str | None,
        available_profiles: tuple[AvailableCiliumProfile, ...],
        desired_id: str | None,
    ):
        """Structured fallback record when ``recorded_id`` is not installed.

        Returns ``None`` when no fallback is needed.
        """
        available_ids = tuple(profile.profile_id for profile in available_profiles)
        if recorded_id is None or recorded_id in available_ids:
            return None
        fallback_display: str | None = None
        if desired_id is not None:
            fallback_display = desired_id
            for profile in available_profiles:
                if profile.profile_id == desired_id:
                    fallback_display = profile.display_name
                    break
        return CiliumProfileFallback(
            recorded_id=recorded_id,
            fallback_profile_id=desired_id,
            fallback_display_name=fallback_display,
        )

    def _recorded_cilium_profile_warning(
        self,
        *,
        recorded_id: str | None,
        available_profiles: tuple[AvailableCiliumProfile, ...],
        desired_id: str | None,
    ) -> str | None:
        fallback = self._recorded_cilium_profile_fallback(
            recorded_id=recorded_id,
            available_profiles=available_profiles,
            desired_id=desired_id,
        )
        self._cilium_profile_fallback = fallback
        if fallback is None:
            return None
        return format_cilium_profile_fallback(fallback)

    def _make_cilium_runner(self):
        """Build a test-factory cilium runner.

        Real callers (the napari Run section) route the cilium dispatch
        through the supervised harness with the selected profile threaded
        via the child ``CILIASCOPE_CILIUM_PROFILE_ID`` environment variable,
        so this path only runs when a test has injected
        ``cilium_runner_factory``.
        """

        if self._cilium_runner_factory is None:
            raise RuntimeError(
                "_make_cilium_runner is only valid for tests that inject "
                "a cilium_runner_factory; the napari Run section's "
                "cilium dispatch goes through run_supervised_inference_async "
                "with the profile env var"
            )
        key = ("factory", str(id(self._cilium_runner_factory)))
        if self._cilium_runner_cache is not None and self._cilium_runner_cache[0] == key:
            return self._cilium_runner_cache[1]
        runner = self._cilium_runner_factory()
        self._cilium_runner_cache = (key, runner)
        return runner

    def _cilium_profile_selection_issue(self) -> str | None:
        if self._cilium_runner_factory is not None:
            return None
        available_profiles, discovery_errors = self._discover_cilium_profiles()
        if not available_profiles:
            if discovery_errors:
                return _cilium_profile_discovery_blocker(discovery_errors)
            return "No cilium model is installed."
        selected_profile = self._selected_cilium_profile()
        if selected_profile is not None:
            unavailable_reason = _unavailable_reason_text(
                selected_profile.unavailable_reasons
            )
            if unavailable_reason is not None:
                return unavailable_reason
        if self._selected_cilium_profile_id() is None:
            return "Choose a cilium model before finding cilia."
        return None

    # -- Nucleus runners ------------------------------------------------

    def _resolve_nucleus_test_runner(self, runner_id: str) -> object | None:
        """Return a pre-built test-factory runner, or None for the supervised path.

        Tests inject fake runners through ``nucleus_runner_factories`` so
        the dispatch can run in-process against a known no-op object. Real
        callers (the napari Run section) leave the factories unset; this
        returns ``None`` and the caller routes the run through
        :func:`run_supervised_inference_async` keyed by the runner id.
        """

        factory = self._nucleus_runner_factories.get(runner_id)
        if factory is not None:
            return factory()
        return None

    def _selected_nucleus_runner_id(self) -> str | None:
        runner_id = self._get_nucleus_combo_data()
        if isinstance(runner_id, str) and runner_id:
            return runner_id
        return self._default_nucleus_profile_id(self._available_nucleus_runner_ids())

    def _nucleus_runner_id_for_profile_id(self, profile_id: str) -> str:
        """Return the registered runner that executes a nucleus profile id."""

        for profile in self._discover_nucleus_profiles():
            if profile.profile_id == profile_id:
                return profile.runner_id
        return profile_id

    def _selected_nucleus_profile(self) -> InferenceProfile | None:
        profile_id = self._selected_nucleus_runner_id()
        if profile_id is None:
            return None
        for profile in self._discover_nucleus_profiles():
            if profile.profile_id == profile_id:
                return profile
        return None

    def _discover_nucleus_profiles(self) -> tuple[InferenceProfile, ...]:
        """Cached nucleus-profile discovery snapshot for the running plugin.

        Refreshed by ``refresh_profiles`` after a model is installed so a
        newly registered checkpoint becomes selectable without restarting
        the plugin. A discovery failure is logged and cached as an empty
        snapshot until the next refresh; the picker then lists no nucleus
        models, and the log holds the reason.
        """

        if self._nucleus_profile_snapshot is None:
            try:
                self._nucleus_profile_snapshot = tuple(
                    self._discover_nucleus_profiles_source()
                )
            except Exception:
                _LOG.warning(
                    "nucleus model discovery failed; no nucleus models are listed",
                    exc_info=True,
                )
                self._nucleus_profile_snapshot = ()
        return self._nucleus_profile_snapshot

    def _nucleus_runner_accelerator_flags(
        self, runner_ids: set[str]
    ) -> dict[str, bool]:
        """Whether each runner needs a graphics card, for the picker's order.

        The runners that can run here report it themselves; a runner listed
        disabled because it cannot run here is answered from its
        registration, so a model that needs a graphics card is ordered with
        those models whether or not this computer can run it.
        """

        flags = {
            runner_id: nucleus_runner_requires_accelerator(runner_id)
            for runner_id in runner_ids
        }
        flags.update(
            {
                info.runner_id: info.requires_accelerator
                for info in self._iter_available_nucleus_runners()
            }
        )
        return flags

    def _profile_unavailable_reasons(
        self, profile: InferenceProfile
    ) -> tuple[str, ...]:
        """Why a nucleus profile cannot run, as the Run section will run it.

        A runner supplied through ``nucleus_runner_factories`` runs in this
        process in place of the child runtime, so the store's reasons about
        that runtime (no usable graphics card, a device check still running)
        do not apply to the profile it stands for.
        """

        if profile.profile_id in self._nucleus_runner_factories:
            return ()
        return profile.unavailable_reasons

    def _nucleus_profile_options(self) -> tuple[NucleusProfileOption, ...]:
        """Return all nucleus picker rows, including disabled installed profiles.

        Populated from ``ModelProfileStore.discover("nucleus")``, mirroring
        the cilium combo, so a discovered fine-tuned checkpoint profile is
        offered alongside the built-ins (whose ``profile_id`` equals their
        ``runner_id``). The list shows models that run on the CPU before
        models that need a graphics card; the accelerator class of a
        profile's ``runner_id`` is read from the runner registry. The order
        is for reading only: which model is selected by default is decided
        by :meth:`_default_nucleus_profile_id`, not by position.
        Test-injected runner factories are appended so the in-process test
        path still surfaces them.
        """

        profiles = list(self._discover_nucleus_profiles())
        accelerator_flags = self._nucleus_runner_accelerator_flags(
            {profile.runner_id for profile in profiles}
        )
        profiles.sort(
            key=lambda profile: bool(accelerator_flags.get(profile.runner_id, False))
        )

        options: list[NucleusProfileOption] = []
        seen: set[str] = set()
        for profile in profiles:
            if profile.profile_id in seen:
                continue
            options.append(
                NucleusProfileOption(
                    profile_id=profile.profile_id,
                    display_name=nucleus_profile_display_name(
                        profile.profile_id, profile.display_name
                    ),
                    unavailable_reasons=self._profile_unavailable_reasons(profile),
                    model_status=profile.model_status,
                    held_out_note=profile.held_out_note,
                )
            )
            seen.add(profile.profile_id)
        for runner_id in self._nucleus_runner_factories:
            if runner_id not in seen:
                options.append(
                    NucleusProfileOption(
                        profile_id=runner_id,
                        display_name=nucleus_profile_display_name(runner_id, None),
                    )
                )
                seen.add(runner_id)
        return tuple(options)

    def _available_nucleus_profile_options(self) -> tuple[tuple[str, str], ...]:
        """Return runnable ``(profile_id, display_name)`` pairs."""

        return tuple(
            (option.profile_id, option.display_name)
            for option in self._nucleus_profile_options()
            if not option.unavailable_reasons
        )

    def _available_nucleus_runner_ids(self) -> tuple[str, ...]:
        """Return runnable nucleus profile ids in display order."""

        return tuple(
            profile_id for profile_id, _display in self._available_nucleus_profile_options()
        )

    def _selected_nucleus_profile_unavailable_reason(self) -> str | None:
        selected_id = self._get_nucleus_combo_data()
        if not isinstance(selected_id, str) or not selected_id:
            return None
        for option in self._nucleus_profile_options():
            if option.profile_id != selected_id:
                continue
            return _unavailable_reason_text(option.unavailable_reasons)
        return None

    def _preferred_nucleus_runner_id(
        self,
        *,
        available_ids: tuple[str, ...],
        recorded_id: str | None,
        preferred_id: str | None,
        previous_id: str | None,
    ) -> str | None:
        # The picker's current choice is kept; the open image's recorded
        # runner is shown when nothing is chosen, as when a package is opened.
        if previous_id in available_ids:
            return previous_id
        if recorded_id is not None:
            if recorded_id in available_ids:
                return recorded_id
            try:
                recorded_runner = self._get_nucleus_runner_info(recorded_id)
            except NucleusRunnerNotInstalled:
                return previous_id if previous_id in available_ids else None
            except NucleusRunnerUnknown:
                return previous_id if previous_id in available_ids else None
            recorded_canonical_id = recorded_runner.runner_id
            if recorded_canonical_id in available_ids:
                return recorded_canonical_id
        for candidate in (previous_id, preferred_id):
            if candidate in available_ids:
                return candidate
        return self._default_nucleus_profile_id(available_ids)

    def _default_nucleus_profile_id(self, available_ids: tuple[str, ...]) -> str | None:
        """The nucleus model selected when nothing chosen or recorded applies.

        The profile store's default rule over the runnable models: a promoted
        model, else the nucleus model the release bundle carries. Where the
        bundled model cannot run (a computer with no CUDA or Apple Silicon
        graphics), the rule names none among the built-in baselines and the
        first runnable model listed is used, which is Watershed.
        """

        if not available_ids:
            return None
        runnable = [
            option
            for option in self._nucleus_profile_options()
            if option.profile_id in available_ids
        ]
        default_id = default_profile_id_among("nucleus", runnable)
        if default_id in available_ids:
            return default_id
        return available_ids[0]

    # -- Nucleus edit baseline / filter ---------------------------------

    def _nucleus_edit_baseline(self) -> np.ndarray | None:
        """Return the filtered prior nucleus prediction the layer is compared against.

        A cache miss refilters the raw prediction and caches the labels, but
        never touches ``nucleus_instance_provenance``: this runs from status
        text and merge checks, and the provenance tuple is keyed to field
        nucleus ids (including click-added nuclei) that a refilter of the raw
        prediction knows nothing about.
        """
        prior_prediction = self.state.prediction.predicted_nucleus_mask
        if prior_prediction is None:
            return None
        raw = np.asarray(prior_prediction)
        baseline, baseline_key = self.state.prediction.filtered_nucleus_with_key()
        cache_key = PredictionRegistry.nucleus_filter_cache_key(
            raw,
            self.state.pixel_size.value,
            self.state.filter_params.nucleus_filter,
        )
        if baseline is not None:
            baseline_array = np.asarray(baseline)
            if (
                baseline_array.shape == raw.shape
                and baseline_key == cache_key
            ):
                return baseline_array
        filtered = self._postprocess_nucleus_prediction(raw).labels
        self.state.prediction.record_filtered_nucleus(filtered.copy(), cache_key)
        return filtered

    def _postprocess_nucleus_prediction(
        self, prediction: np.ndarray
    ) -> NucleusPostprocessResult:
        params = self.state.filter_params.nucleus_filter
        return postprocess_nucleus_prediction_for_editing(
            prediction,
            pixel_size_um=self.state.pixel_size.value,
            min_nucleus_diameter_um=params.min_diameter_um,
            max_nucleus_diameter_um=params.max_diameter_um,
            recover_edge_truncated=params.recover_edge_truncated,
            min_visible_arc_angle_deg=params.min_visible_arc_angle_deg,
        )

    def _record_nucleus_filter_provenance(
        self, result: NucleusPostprocessResult, written: np.ndarray
    ) -> None:
        """Update arc-fit provenance for the nucleus layer data just written.

        Call only after ``written`` has become the editable nucleus layer (a
        nucleus run or a change of the diameter bounds); a run or refilter
        that fails before writing the layer leaves the provenance as it was.
        See :func:`nucleus_provenance_for_written_layer` for how records are
        keyed to the field ids in ``written``.
        """
        self.state.prediction.record_nucleus_filter_provenance(
            nucleus_provenance_for_written_layer(
                tuple(self.state.prediction.nucleus_instance_provenance),
                result,
                written,
            )
        )

    def _recorded_nucleus_runner_blocker(self) -> str | None:
        recorded_id = self.state.prediction.prediction_source_model_ids.get(
            _NUCLEUS_PREDICTED_COMPANION_ROLE
        )
        if recorded_id is None:
            return None
        runner_id = recorded_id
        for profile in self._discover_nucleus_profiles():
            if profile.profile_id != recorded_id:
                continue
            unavailable_reason = _unavailable_reason_text(
                self._profile_unavailable_reasons(profile)
            )
            if unavailable_reason is not None:
                return unavailable_reason
            runner_id = profile.runner_id
            break
        if runner_id in self._nucleus_runner_factories:
            return None
        try:
            self._get_nucleus_runner_info(runner_id)
        except NucleusRunnerNotInstalled as err:
            return _nucleus_runner_not_installed_message(err)
        except NucleusRunnerUnknown as err:
            return _nucleus_runner_unknown_message(err)
        return None

    def has_runnable_runner_for_target(self, target: str) -> bool:
        """True iff a runner is selected for ``target`` and its deps are present.

        "Selected" follows the same fallback the Run section uses
        (combo data, else first available). "Deps present" means the
        selected id appears in the currently-discoverable runner /
        profile set: a remembered cilium profile whose package is no
        longer installed remains "selected" by the combo but is not
        runnable, and this predicate returns False for that case.

        For the cilium target it is also False when Click cannot add a
        cilium with the selected model (:meth:`cilium_click_add_refusal`).

        The Click-add palette tile reads this through the run section
        to decide whether to render enabled or to show the no-runner
        tooltip.
        """
        if target == "nucleus":
            selected_id = self._selected_nucleus_runner_id()
            if selected_id is None:
                return False
            if self._selected_nucleus_profile_unavailable_reason() is not None:
                return False
            return selected_id in self._available_nucleus_runner_ids()
        if target == "cilium":
            selected_id = self._selected_cilium_profile_id()
            if selected_id is None:
                return False
            available_ids = tuple(
                profile.profile_id
                for profile in self._available_cilium_profiles()
                if not profile.unavailable_reasons
            )
            if selected_id not in available_ids:
                return False
            return self.cilium_click_add_refusal() is None
        return False

    def cilium_click_add_refusal(self) -> str | None:
        """Why Click cannot add a cilium with the selected cilium model, or ``None``.

        ``None`` too when no cilium model is selected; the Click tile then
        asks for one. The sentence is
        :func:`~ciliascope.inference.profiles.click_add.cilium_click_add_refusal`'s,
        which a click asks again before it starts a run.
        """

        profile = self._selected_cilium_profile()
        if profile is None:
            return None
        return cilium_click_add_refusal(profile)


def _cilium_profile_discovery_blocker(discovery_errors: tuple[str, ...]) -> str:
    """What blocks finding cilia when an installed cilium model cannot be read.

    The errors themselves are the cilium picker's tooltip. When every pack was
    refused for one reason the button says that reason: the format this
    version does not run, in the discovery error's own sentence, or two packs
    under one profile id. Mixed reasons get the general sentence, so no pack
    is hidden behind another's.
    """

    if all(UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL in error for error in discovery_errors):
        return UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL
    if all(
        "duplicate cilium profile id" in error.casefold() for error in discovery_errors
    ):
        return "Two installed cilium models share a name."
    return "An installed cilium model could not be read."
