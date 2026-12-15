"""Lightweight runner registration for ``nnunet-cilium`` without importing torch,
nnU-Net, or nibabel.

Lazy-loads ``NnUnetCiliumRunner`` in the supervised child from the selected cilium
profile ID and registers peak-memory estimation and persistent-worker keying.
"""

from __future__ import annotations

import math
import os

import numpy as np

from ciliascope.contracts.model_profiles import (
    NNUNET_CILIUM_ARTIFACT_FORMAT,
    NNUNET_CILIUM_RUNNER_ID,
)
from ciliascope.inference.profiles.model_profile_store import USER_MODEL_ROOT_ENV_VAR
from ciliascope.runtime.child_env import (
    CILIUM_PROFILE_ID_ENV_VAR,
    INFERENCE_DEVICE_ENV_VAR,
    NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
    NUCLEUS_DIAMETER_PX_ENV_VAR,
    NUCLEUS_PROFILE_ID_ENV_VAR,
    nucleus_diameter_px_from_env,
)
from ciliascope.runtime.child_process_worker import cilium_profile_id_from_env
from ciliascope.runtime.runner_contract import (
    InferenceEstimateContext,
    register_inference_runner,
)


def _build_lazy_nucleus_runner():
    """Return a cached lazy nucleus runner used by 3-channel prior packs only when no
    nucleus mask is passed.

    Reads ``CILIASCOPE_NUCLEUS_PROFILE_ID`` and temporarily pins its checkpoint path
    during construction. Raises ``RuntimeError`` if the nucleus profile env var is
    unset.
    """

    cached: dict[tuple[str, str | None], object] = {}

    def _run_nucleus(nucleus_channel: np.ndarray, pixel_size_um: float) -> np.ndarray:
        from ciliascope.inference.profiles.model_profile_store import (
            nucleus_checkpoint_path_for_profile_id,
            nucleus_runner_id_for_profile_id,
        )
        from ciliascope.runtime.runner_contract import get_inference_runner

        nucleus_profile_id = os.environ.get(NUCLEUS_PROFILE_ID_ENV_VAR, "").strip()
        if not nucleus_profile_id:
            raise RuntimeError(
                "3-channel nnU-Net cilium inference without a precomputed nucleus mask "
                f"requires {NUCLEUS_PROFILE_ID_ENV_VAR}"
            )
        expected_ckpt = nucleus_checkpoint_path_for_profile_id(nucleus_profile_id)
        key = (nucleus_profile_id, expected_ckpt)
        nucleus_runner_id = nucleus_runner_id_for_profile_id(nucleus_profile_id)
        nucleus_spec = get_inference_runner(nucleus_runner_id)
        runner = cached.get(key)
        if runner is None:
            previous_ckpt = os.environ.get(NUCLEUS_CHECKPOINT_PATH_ENV_VAR)
            if expected_ckpt is not None:
                os.environ[NUCLEUS_CHECKPOINT_PATH_ENV_VAR] = expected_ckpt
            try:
                runner = nucleus_spec.factory()
            finally:
                if expected_ckpt is not None:
                    if previous_ckpt is None:
                        os.environ.pop(NUCLEUS_CHECKPOINT_PATH_ENV_VAR, None)
                    else:
                        os.environ[NUCLEUS_CHECKPOINT_PATH_ENV_VAR] = previous_ckpt
            cached[key] = runner
        nucleus_kwargs = (
            {"nucleus_diameter_px": nucleus_diameter_px_from_env()}
            if nucleus_spec.consumes_nucleus_diameter
            else {}
        )
        return np.asarray(
            runner.run(nucleus_channel, pixel_size_um=float(pixel_size_um), **nucleus_kwargs)
        )

    return _run_nucleus


def _make_nnunet_cilium_runner():
    """Build an NnUnetCiliumRunner; imports nnU-Net at call time, not import."""

    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
        MODEL_MANIFEST_FILENAME,
        NnUnetCiliumInferenceManifest,
    )
    from ciliascope.inference.profiles.model_profile_store import resolve_profile
    from ciliascope.inference.runners.nnunet_cilium_runner import NnUnetCiliumRunner

    profile_id = cilium_profile_id_from_env()
    if profile_id is None:
        raise RuntimeError(
            "the nnU-Net cilium runner needs a selected cilium profile id; "
            f"the parent harness must set {CILIUM_PROFILE_ID_ENV_VAR}"
        )
    profile = resolve_profile("cilium", profile_id, include_annotation_assist=True)
    if profile.artifact_format != NNUNET_CILIUM_ARTIFACT_FORMAT:
        raise RuntimeError(
            f"cilium profile {profile_id!r} has artifact format "
            f"{profile.artifact_format!r}, not {NNUNET_CILIUM_ARTIFACT_FORMAT!r}"
        )
    if profile.model_dir is None:
        raise RuntimeError(
            f"cilium profile {profile_id!r} resolved without a model directory; "
            "it cannot be executed by the nnU-Net cilium runner"
        )
    device = os.environ.get(INFERENCE_DEVICE_ENV_VAR, "cpu").strip() or "cpu"
    manifest = NnUnetCiliumInferenceManifest.read_yaml(
        profile.model_dir / MODEL_MANIFEST_FILENAME
    )
    nucleus_runner = _build_lazy_nucleus_runner() if manifest.requires_nucleus_prior else None
    return NnUnetCiliumRunner.from_pack(
        profile.model_dir,
        device=device,
        nucleus_runner=nucleus_runner,
    )


def _selected_pack_and_manifest(
    context: InferenceEstimateContext | None,
):
    """Resolve the selected nnU-Net cilium profile and its parsed manifest, or ``None``."""

    if context is None:
        return None
    profile_id = str(context.extra_env.get(CILIUM_PROFILE_ID_ENV_VAR, "")).strip()
    if not profile_id:
        return None
    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
        MODEL_MANIFEST_FILENAME,
        NnUnetCiliumInferenceManifest,
    )
    from ciliascope.inference.profiles.model_profile_store import (
        ProfileUnknown,
        model_root_in,
        resolve_profile,
    )

    try:
        profile = resolve_profile(
            "cilium",
            profile_id,
            include_annotation_assist=True,
            model_root=model_root_in(context.extra_env),
        )
    except ProfileUnknown:
        # The runner's own factory refuses an unknown profile with its reason.
        return None
    if profile.artifact_format != NNUNET_CILIUM_ARTIFACT_FORMAT or profile.model_dir is None:
        return None
    manifest = NnUnetCiliumInferenceManifest.read_yaml(
        profile.model_dir / MODEL_MANIFEST_FILENAME
    )
    return profile, manifest


def _base_head_grid_bytes(resolved, image_shapes, pixel_size_um: float) -> int:
    """Estimate dense model-grid buffer bytes retained by tiled two-class base-head
    ensemble inference.

    Scales padded target-spacing pixels from ``plans.json`` across channel, blend,
    output, and multi-member reduction buffers.
    """
    from ciliascope.io.yaml_files import read_yaml_document

    profile, manifest = resolved
    plans_path = manifest.model_folder_in(profile.model_dir) / "plans.json"
    plans = read_yaml_document(plans_path)
    configuration = plans["configurations"][manifest.nnunet_configuration]
    target = float(min(float(value) for value in configuration["spacing"]))
    factor = 1
    for stride in configuration["architecture"]["arch_kwargs"]["strides"]:
        factor *= int(max(int(value) for value in stride))
    # Use the finest target spacing as an upper bound for anisotropic plans.
    # nnU-Net rounds the resampled extent before the forward pads it.
    scale = float(np.float32(pixel_size_um)) / target
    grid_pixels = 0
    for shape in image_shapes:
        if len(shape) >= 2:
            padded_shape = (
                math.ceil(round(int(n) * scale) / factor) * factor for n in shape[-2:]
            )
            grid_pixels = max(grid_pixels, math.prod(padded_shape))

    fp32 = np.dtype("float32").itemsize
    fp64 = np.dtype("float64").itemsize
    classes = 2  # background and cilium
    channels = len(manifest.channel_order)
    members = 1 + len(manifest.ensemble_checkpoints)
    # Input before and after padding; class, base and weight accumulators and
    # inverse weights; logits, probabilities and base on device and on host.
    output_planes = 2 * classes + 1
    forward = (2 * channels + classes + 3 + 2 * output_planes) * fp32
    if members > 1:
        # Earlier members survive the next forward. The previous output dict
        # also lives until the next call has returned.
        retained = classes * fp64 + fp32
        forward += (members - 1) * retained + output_planes * fp32
        # np.mean stacks the float64 class planes before reducing them, with
        # the last forward's outputs and all member base planes still alive.
        reduction = (
            members * (retained + classes * fp64) + classes * fp64
            + (channels + output_planes) * fp32
        )
        forward = max(forward, reduction)
    return grid_pixels * forward


def _nnunet_cilium_peak_memory(
    image_shapes: tuple[tuple[int, ...], ...],
    dtype: np.dtype,
    context: InferenceEstimateContext | None = None,
) -> int:
    """Estimate peak memory in bytes for one 2D nnU-Net cilium field.

    Combines a 2560 MiB predictor floor (+1024 MiB on MPS for base-head models),
    staged float32 planes and int32 labels, nested nucleus-runner memory for prior
    packs without ``nucleus_instances_path``, ensemble checkpoint sizes, and
    base-head grid buffers.
    """

    resolved = _selected_pack_and_manifest(context)
    staged_channels = (
        len(resolved[1].channel_order)
        if resolved is not None
        else max(2, len(image_shapes))
    )
    requires_prior = resolved is not None and resolved[1].requires_nucleus_prior
    total_pixels = sum(int(np.prod(shape)) if shape else 0 for shape in image_shapes)
    spatial_pixels = max(
        (int(np.prod(shape)) if shape else 0 for shape in image_shapes),
        default=0,
    )
    input_bytes = total_pixels * int(dtype.itemsize)
    staged_float32 = spatial_pixels * staged_channels * np.dtype("float32").itemsize
    label_bytes = spatial_pixels * np.dtype("int32").itemsize
    predictor_floor = 2560 * 1024**2
    if resolved is not None and resolved[1].predicts_base_side and context.device_kind == "mps":
        # Four fp32 mirror views share one Metal forward. On an M3 Pro a
        # three-seed ResEnc-M ensemble on a 2048-square field peaked at 4.70 GiB
        # of unified process memory, about 1 GiB above this estimate with the
        # ordinary floor and the three device weight banks. Reserve 1 GiB more
        # for the tile working set Metal keeps between forwards.
        predictor_floor += 1024 * 1024**2
    estimate = input_bytes + staged_float32 + label_bytes + predictor_floor
    if (
        requires_prior
        and context is not None
        and not context.runner_kwargs.get("nucleus_instances_path")
    ):
        nucleus_profile_id = str(
            context.extra_env.get(NUCLEUS_PROFILE_ID_ENV_VAR, "")
        ).strip()
        if nucleus_profile_id and image_shapes:
            from ciliascope.inference.profiles.model_profile_store import (
                model_root_in,
                nucleus_runner_id_for_profile_id,
            )
            from ciliascope.runtime.runner_contract import get_inference_runner

            nucleus_spec = get_inference_runner(
                nucleus_runner_id_for_profile_id(
                    nucleus_profile_id, model_root=model_root_in(context.extra_env)
                )
            )
            estimate += nucleus_spec.estimate_peak_memory(
                (image_shapes[0],),
                dtype,
                context=context,
            )
    if resolved is not None:
        profile, manifest = resolved
        # The uncompressed checkpoint size bounds one member's tensors and
        # metadata. A base-head ensemble keeps a deduplicated bank of every
        # member, the first included, on the run device beside the network's
        # own weights (covered by predictor_floor). Other ensembles keep the
        # additional members' weights in host memory, which a CUDA run does
        # not compare against its free device memory.
        member_paths = [profile.model_dir / member.path for member in manifest.ensemble_checkpoints]
        if member_paths and manifest.predicts_base_side:
            member_paths.append(
                manifest.model_folder_in(profile.model_dir)
                / f"fold_{manifest.fold}"
                / manifest.checkpoint_name
            )
        if manifest.predicts_base_side or context.device_kind != "cuda":
            estimate += sum(path.stat().st_size for path in member_paths)
        if manifest.predicts_base_side:
            estimate += _base_head_grid_bytes(resolved, image_shapes, context.pixel_size_um)
    return estimate


register_inference_runner(
    runner_id=NNUNET_CILIUM_RUNNER_ID,
    factory=_make_nnunet_cilium_runner,
    target_role="cilium",
    requires=("nnunetv2", "torch", "nibabel", "SimpleITK"),
    requires_accelerator=False,
    supports_accelerator=True,
    input_arity=2,
    max_input_arity=3,
    estimate_peak_memory=_nnunet_cilium_peak_memory,
    supports_persistent_worker=True,
    supports_cooperative_cancel=False,
    # The factory resolves the profile id under the child's model root, so
    # one id under two roots is two different packs and two workers.
    # A 3-channel model given no nucleus mask segments nuclei in this child
    # from the nucleus model and diameter named in its environment, which a
    # warm worker keeps from the request that started it; a request naming
    # another of either is therefore another worker. A request that brings
    # its nucleus mask names no diameter, so the fields of a folder, at
    # whatever pixel sizes, share one worker.
    model_identity_extra_env_keys=(
        CILIUM_PROFILE_ID_ENV_VAR,
        USER_MODEL_ROOT_ENV_VAR,
        NUCLEUS_PROFILE_ID_ENV_VAR,
        NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
        NUCLEUS_DIAMETER_PX_ENV_VAR,
    ),
)
