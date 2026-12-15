"""The model pairing a batch run holds fixed across every field.

Both profiles resolve through the model-profile store, the same
discovery the Run section's pickers use: a model pack in the release
install's models/ folder, one registered under the user model root, and
one pinned through the store's other sources are all equally runnable.
Every field in a run must see the same models, or fields measured
early and fields measured late would carry different producers under
one run identity.

Resolving them once, here, also means a profile id that names nothing
installed is refused before the run starts, not in the child process of
its first field after the operator has walked away.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_RUNNER_ID,
    NNUNET_CILIUM_RUNNER_ID,
)
from ciliascope.contracts.sample_package import ProducingModelIdentity
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.inference.profiles.artifact_validators.cellpose_checkpoint_dir import (
    CellposeCheckpointArtifactError,
)
from ciliascope.inference.profiles.model_identity import producing_model_identity_for_profile
from ciliascope.inference.profiles.model_profile_store import (
    USER_MODEL_ROOT_ENV_VAR,
    ProfileUnknown,
    clear_profile_cache,
    discover_available_profiles,
    nucleus_checkpoint_path_for_profile_id,
    nucleus_runner_id_for_profile_id,
    resolve_profile,
)
from ciliascope.runtime.child_env import (
    CILIUM_PROFILE_ID_ENV_VAR,
    NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
    NUCLEUS_PROFILE_ID_ENV_VAR,
)

CONDITIONED_CASCADE_RUNNER_ID = CONDITIONED_CILIUM_RUNNER_ID
"""The runner id that produces parentage, base points, and nuclei together."""

MODEL_ROOT_ENV_VAR = USER_MODEL_ROOT_ENV_VAR


@dataclass(frozen=True)
class ModelPairing:
    """Fixed profiles and provenance for a folder run. Select a conditioned cascade or
    separate models with proximity linking. A custom model root applies only to
    discovery and child processes.
    """

    cilium_profile_id: str
    nucleus_profile_id: str
    cilium_runner_id: str
    nucleus_runner_id: str
    nucleus_checkpoint_path: str | None
    cilium_model_identity: ProducingModelIdentity
    nucleus_model_identity: ProducingModelIdentity
    model_root: Path | None = None

    @property
    def uses_conditioned_cascade(self) -> bool:
        """Whether the cilium runner is the conditioned cascade."""
        return self.cilium_runner_id == CONDITIONED_CASCADE_RUNNER_ID

    def nucleus_child_env(self) -> dict[str, str]:
        """Variables a standalone nucleus run needs to load these weights."""

        env = {NUCLEUS_PROFILE_ID_ENV_VAR: self.nucleus_profile_id}
        if self.model_root is not None:
            env[MODEL_ROOT_ENV_VAR] = str(self.model_root)
        if self.nucleus_checkpoint_path is not None:
            env[NUCLEUS_CHECKPOINT_PATH_ENV_VAR] = self.nucleus_checkpoint_path
        return env

    def child_env(self) -> dict[str, str]:
        """Return the variables a cilium child needs to resolve the pairing.

        These go in ``extra_env``, the mapping laid over that one child's
        environment, never into this process's own. The harness also reads
        the model root back from the same mapping when it estimates the
        run's memory, so the estimate and the child resolve the same pack.
        """

        env = self.nucleus_child_env()
        env[CILIUM_PROFILE_ID_ENV_VAR] = self.cilium_profile_id
        return env


def resolve_model_pairing(
    *,
    cilium_profile_id: str,
    nucleus_profile_id: str,
    model_root: str | Path | None = None,
) -> ModelPairing:
    """Resolve both model profiles and verify the nucleus checkpoint digest. An explicit
    model root refreshes discovery so newly added packs are visible.
    """

    root: Path | None = None
    if model_root is not None:
        # Absolute, because the resolved root is handed to a child process
        # whose working directory is not this one; a relative root would
        # resolve against the child's cwd and find nothing.
        root = Path(model_root).resolve()
        if not root.is_dir():
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=(
                    f"model root {root} does not exist; profiles are installed "
                    "beneath a <root>/<role>/<profile_id>/ tree, or leave the "
                    "root unset to use the packaged and per-user models"
                ),
                context={"model_root": str(root)},
            )

    if root is not None:
        # Discovery caches each root's scan. A root a run is pointed at is
        # read afresh, so a pack added to it since the last run in this
        # process is found and every pack is hashed as the run begins.
        clear_profile_cache()
    profiles = {}
    for role, profile_id in (
        ("cilium", cilium_profile_id),
        ("nucleus", nucleus_profile_id),
    ):
        try:
            profiles[role] = resolve_profile(role, profile_id, model_root=root)
        except ProfileUnknown as err:
            where = (
                f"under {root}" if root is not None
                else "among the packaged and per-user models"
            )
            message = f"No installed {role} profile has id {profile_id!r} {where}."
            context: dict[str, object] = {
                "model_root": None if root is None else str(root),
                "role": role,
                "profile_id": profile_id,
            }
            # A pack that could not be read (damaged, or in a format this
            # version does not run) is not installed, so naming its id finds
            # nothing. The refusal says which packs were refused and why, so
            # a refused pack is not mistaken for a missing one.
            _profiles, unreadable = discover_available_profiles(role, model_root=root)
            if unreadable:
                message += (
                    " Model packs that could not be read: "
                    + "; ".join(unreadable)
                    + "."
                )
                context["unreadable_model_packs"] = list(unreadable)
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.MODEL_ARTIFACT_INVALID,
                message=message,
                context=context,
            ) from err
    cilium = profiles["cilium"]
    nucleus = profiles["nucleus"]
    # The store resolves aliases, but the checkpoint and runner
    # lookups below key on the canonical id, and so does everything
    # the pairing hands to a child. From here on the canonical ids
    # are the pairing's ids, whatever the operator typed.
    cilium_profile_id = str(cilium.profile_id)
    nucleus_profile_id = str(nucleus.profile_id)
    if cilium.model_dir is None:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MODEL_ARTIFACT_INVALID,
            message=(
                f"cilium profile {cilium_profile_id!r} resolved without a "
                "model directory, so no runner can load it"
            ),
            context={"role": "cilium", "profile_id": cilium_profile_id},
        )
    # Rechecks the checkpoint's recorded digest against the bytes on
    # disk, so a pairing that resolves is one whose weights were
    # verified when the run began.
    try:
        nucleus_checkpoint_path = nucleus_checkpoint_path_for_profile_id(
            nucleus_profile_id, model_root=root
        )
    except CellposeCheckpointArtifactError as err:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MODEL_ARTIFACT_INVALID,
            message=(
                f"nucleus profile {nucleus_profile_id!r} at "
                f"{nucleus.model_dir} does not resolve a usable "
                f"checkpoint: {err}. The run refuses nucleus weights it "
                "cannot verify"
            ),
            context={
                "nucleus_profile_id": nucleus_profile_id,
                "nucleus_model_dir": str(nucleus.model_dir),
            },
        ) from err
    identities = {
        role: producing_model_identity_for_profile(profile, target_role=role)
        for role, profile in profiles.items()
    }
    nucleus_runner_id = nucleus_runner_id_for_profile_id(
        nucleus_profile_id, model_root=root
    )

    return ModelPairing(
        cilium_profile_id=cilium_profile_id,
        nucleus_profile_id=nucleus_profile_id,
        cilium_runner_id=cilium.runner_id,
        nucleus_runner_id=nucleus_runner_id,
        nucleus_checkpoint_path=nucleus_checkpoint_path,
        cilium_model_identity=identities["cilium"],
        nucleus_model_identity=identities["nucleus"],
        model_root=root,
    )


def cilium_runner_kwargs_for(cilium_runner_id: str) -> dict[str, float] | None:
    """Return
    :func:`ciliascope.inference.runners.nnunet_cilium_runner.default_instance_filter_kwargs`
    for the nnU-Net cilium runner, or ``None`` for other runners (the conditioned
    cascade uses its pack's ``model.yaml`` ``filter_settings``).
    """

    if cilium_runner_id == NNUNET_CILIUM_RUNNER_ID:
        from ciliascope.inference.runners.nnunet_cilium_runner import default_instance_filter_kwargs

        return default_instance_filter_kwargs()
    return None


__all__ = [
    "CILIUM_PROFILE_ID_ENV_VAR",
    "CONDITIONED_CASCADE_RUNNER_ID",
    "MODEL_ROOT_ENV_VAR",
    "NUCLEUS_CHECKPOINT_PATH_ENV_VAR",
    "NUCLEUS_PROFILE_ID_ENV_VAR",
    "ModelPairing",
    "cilium_runner_kwargs_for",
    "resolve_model_pairing",
]
