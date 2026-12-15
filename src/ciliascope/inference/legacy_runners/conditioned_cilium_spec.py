"""Lightweight runner registration for ``conditioned-cilium-twohead`` without importing
torch.

Provides peak-memory estimation, nucleus-density hints, and trained-pairing mismatch
advisories before dispatch.
"""

from __future__ import annotations

import math
import os
import warnings

import numpy as np

from ciliascope.contracts.model_profiles import (
    CONDITIONED_CILIUM_ARTIFACT_FORMAT,
    CONDITIONED_CILIUM_RUNNER_ID,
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
from ciliascope.runtime.runner_contract import (
    InferenceEstimateContext,
    get_inference_runner,
    register_inference_runner,
)

# Pixel size, in um/px, at and below which the estimates add no object-work
# headroom; a coarser pixel covers (pixel_size_um / 0.09) ** 2 times the
# area, and so more objects per pixel (see ``_physical_field_scale``).
_REFERENCE_PIXEL_SIZE_UM = 0.09


def estimate_nucleus_object_count_hint(
    nucleus_image: np.ndarray,
    *,
    pixel_size_um: float,
    nucleus_diameter_px: float | None = None,
) -> int:
    """Estimate fresh-field nucleus count for memory/supervision budgets only (never a
    segmentation).

    Divides Otsu foreground pixels on a 2-D finite image by circular footprint area
    at ``nucleus_diameter_px`` (px) or the 10–30 µm midpoint converted by
    ``pixel_size_um`` (µm/px), returning ``ceil(foreground / footprint) >= 1`` or
    ``0`` for empty/constant images. Raises ``ValueError`` on non-2D, non-finite, or
    non-positive inputs.
    """

    from skimage.filters import threshold_otsu

    from ciliascope.inference.postprocess.nucleus_postprocess import (
        TYPICAL_MAX_NUCLEUS_DIAMETER_UM,
        TYPICAL_MIN_NUCLEUS_DIAMETER_UM,
    )

    image = np.asarray(nucleus_image)
    if image.ndim != 2:
        raise ValueError(
            "nucleus scheduling density requires a 2-D image, got "
            f"shape {image.shape}"
        )
    pixel_size = float(pixel_size_um)
    if not math.isfinite(pixel_size) or pixel_size <= 0.0:
        raise ValueError(f"pixel_size_um must be positive, got {pixel_size_um!r}")
    float_image = np.asarray(image, dtype=np.float32)
    if not np.all(np.isfinite(float_image)):
        raise ValueError("nucleus scheduling density image contains non-finite values")
    if float_image.size == 0 or float_image.min() == float_image.max():
        return 0
    threshold = float(threshold_otsu(float_image))
    foreground_pixels = int(np.count_nonzero(float_image > threshold))
    if foreground_pixels == 0:
        return 0
    if nucleus_diameter_px is None:
        diameter_um = (
            TYPICAL_MIN_NUCLEUS_DIAMETER_UM + TYPICAL_MAX_NUCLEUS_DIAMETER_UM
        ) / 2.0
        diameter_px = diameter_um / pixel_size
    else:
        diameter_px = float(nucleus_diameter_px)
        if not math.isfinite(diameter_px) or diameter_px <= 0.0:
            raise ValueError(
                "nucleus_diameter_px must be positive when provided, got "
                f"{nucleus_diameter_px!r}"
            )
    footprint_pixels = math.pi * (diameter_px / 2.0) ** 2
    return max(1, int(math.ceil(foreground_pixels / footprint_pixels)))


class _ConditionedCiliumDispatchRunner:
    def __init__(
        self,
        *,
        cascade_runner,
        cilium_profile_id: str,
        device_label: str,
    ) -> None:
        self._cascade_runner = cascade_runner
        self.source_model_id = cilium_profile_id
        self.device_label = device_label
        provenance = getattr(cascade_runner, "provenance", None)
        self.training_commit_sha = getattr(provenance, "training_commit", None)

    def run(
        self,
        nucleus_channel: np.ndarray,
        cilium_channel: np.ndarray,
        *,
        pixel_size_um: float,
        min_max_diameter_um: float | None = None,
        min_aspect_ratio: float | None = None,
        min_object_area_um2: float | None = None,
        min_mean_intensity: float | None = None,
    ):
        nucleus = np.asarray(nucleus_channel)
        cilium = np.asarray(cilium_channel)
        if nucleus.shape != cilium.shape:
            raise ValueError(
                "conditioned cilium inference requires matching nucleus and "
                f"cilium channel shapes; got {nucleus.shape} and {cilium.shape}"
            )
        image = np.stack([nucleus, cilium], axis=0)
        return self._cascade_runner.run(
            image,
            pixel_size_um=pixel_size_um,
            min_max_diameter_um=min_max_diameter_um,
            min_aspect_ratio=min_aspect_ratio,
            min_object_area_um2=min_object_area_um2,
            min_mean_intensity=min_mean_intensity,
        )


def _read_required_env(key: str) -> str:
    value = os.environ.get(key, "").strip()
    if not value:
        raise RuntimeError(
            f"conditioned cilium inference requires {key}; the Run dispatcher "
            "must pin both the cilium profile and the selected nucleus profile"
        )
    return value


def _conditioned_cilium_nucleus_mismatch_note_for_record(
    *,
    recorded_pair: str | None,
    cilium_profile_id: str,
    nucleus_profile_id: str,
    nucleus_runner_id: str,
) -> str | None:
    """Return a non-blocking advisory string when the selected nucleus differs from
    ``recorded_pair``, else ``None``.
    """

    if recorded_pair and recorded_pair not in {nucleus_profile_id, nucleus_runner_id}:
        return (
            f"cilium model {cilium_profile_id!r} was conditioned on nucleus "
            f"{recorded_pair!r}; it will run with the selected nucleus "
            f"{nucleus_profile_id!r} (via {nucleus_runner_id!r}), so results "
            "can differ from the trained pairing"
        )
    return None


def conditioned_cilium_nucleus_mismatch_note(
    artifact_dir,
    *,
    cilium_profile_id: str,
    nucleus_profile_id: str,
    nucleus_runner_id: str,
    verify_hashes: bool = False,
) -> str | None:
    """Validate a conditioned cilium artifact and return a non-blocking advisory if the
    selected nucleus differs from its trained pairing.

    Raises ``ConditionedCiliumArtifactError`` if the artifact itself fails
    validation.
    """

    from ciliascope.contracts.conditioned_artifacts import (
        validate_conditioned_cilium_artifact,
    )

    artifact = validate_conditioned_cilium_artifact(
        artifact_dir,
        verify_hashes=verify_hashes,
        expected_profile_id=cilium_profile_id,
        strict_ancestry=False,
    )
    return _conditioned_cilium_nucleus_mismatch_note_for_record(
        recorded_pair=artifact.nucleus_model_id,
        cilium_profile_id=cilium_profile_id,
        nucleus_profile_id=nucleus_profile_id,
        nucleus_runner_id=nucleus_runner_id,
    )


def _make_conditioned_cilium_runner() -> _ConditionedCiliumDispatchRunner:
    from ciliascope.inference.legacy_runners.conditioned_cilium_runner import ConditionedCiliumRunner
    from ciliascope.inference.profiles.model_profile_store import (
        nucleus_checkpoint_path_for_profile_id,
        nucleus_runner_id_for_profile_id,
        resolve_profile,
    )
    from ciliascope.runtime.runner_contract import get_inference_runner

    cilium_profile_id = _read_required_env(CILIUM_PROFILE_ID_ENV_VAR)
    nucleus_profile_id = _read_required_env(NUCLEUS_PROFILE_ID_ENV_VAR)
    cilium_profile = resolve_profile("cilium", cilium_profile_id)
    if cilium_profile.runner_id != CONDITIONED_CILIUM_RUNNER_ID:
        raise RuntimeError(
            f"cilium profile {cilium_profile_id!r} dispatches to "
            f"{cilium_profile.runner_id!r}, not {CONDITIONED_CILIUM_RUNNER_ID!r}"
        )
    if cilium_profile.artifact_format != CONDITIONED_CILIUM_ARTIFACT_FORMAT:
        raise RuntimeError(
            f"cilium profile {cilium_profile_id!r} has artifact format "
            f"{cilium_profile.artifact_format!r}, not "
            f"{CONDITIONED_CILIUM_ARTIFACT_FORMAT!r}"
        )
    if cilium_profile.model_dir is None:
        raise RuntimeError(
            f"cilium profile {cilium_profile_id!r} resolved without a model directory"
        )

    nucleus_runner_id = nucleus_runner_id_for_profile_id(nucleus_profile_id)
    expected_checkpoint = nucleus_checkpoint_path_for_profile_id(nucleus_profile_id)
    actual_checkpoint = os.environ.get(NUCLEUS_CHECKPOINT_PATH_ENV_VAR, "").strip()
    actual_checkpoint = actual_checkpoint or None
    if expected_checkpoint != actual_checkpoint:
        raise RuntimeError(
            f"nucleus profile {nucleus_profile_id!r} expects checkpoint "
            f"{expected_checkpoint!r}, but the dispatcher provided "
            f"{actual_checkpoint!r}"
        )

    # Validates the artifact (a genuine integrity failure still raises) and
    # notes a nucleus mismatch without blocking: the model runs on whichever
    # nucleus the user selected, and the run records that actual nucleus.
    nucleus_mismatch_note = conditioned_cilium_nucleus_mismatch_note(
        cilium_profile.model_dir,
        cilium_profile_id=cilium_profile_id,
        nucleus_profile_id=nucleus_profile_id,
        nucleus_runner_id=nucleus_runner_id,
        verify_hashes=False,
    )
    if nucleus_mismatch_note is not None:
        warnings.warn(nucleus_mismatch_note, stacklevel=2)

    nucleus_spec = get_inference_runner(nucleus_runner_id)
    nucleus_runner = nucleus_spec.factory()
    # The cascade's warm worker is keyed on the diameter variable, so the
    # value this child started with is the one every request it serves asked for.
    nucleus_kwargs = (
        {"nucleus_diameter_px": nucleus_diameter_px_from_env()}
        if nucleus_spec.consumes_nucleus_diameter
        else {}
    )

    def _run_nucleus(image_dapi_arl13b: np.ndarray, pixel_size_um: float) -> np.ndarray:
        image = np.asarray(image_dapi_arl13b)
        return nucleus_runner.run(image[0], pixel_size_um=pixel_size_um, **nucleus_kwargs)

    device_label = os.environ.get(INFERENCE_DEVICE_ENV_VAR, "cpu").strip() or "cpu"
    device = _torch_device_from_label(device_label)
    cascade = ConditionedCiliumRunner.from_artifact(
        cilium_profile.model_dir,
        nucleus_runner=_run_nucleus,
        device=device,
    )
    return _ConditionedCiliumDispatchRunner(
        cascade_runner=cascade,
        cilium_profile_id=cilium_profile_id,
        device_label=device_label,
    )


def _torch_device_from_label(label: str):
    if label == "cpu":
        return None
    import torch

    return torch.device(label)


def _conditioned_cilium_peak_memory(
    image_shapes: tuple[tuple[int, ...], ...],
    dtype: np.dtype,
    context: InferenceEstimateContext | None = None,
) -> int:
    spatial_pixels = max(
        (int(np.prod(shape)) if shape else 0 for shape in image_shapes),
        default=0,
    )
    input_pixels = sum(int(np.prod(shape)) if shape else 0 for shape in image_shapes)
    input_bytes = input_pixels * int(dtype.itemsize)
    stacked_float32 = spatial_pixels * 4 * np.dtype("float32").itemsize
    output_heads = spatial_pixels * 6 * np.dtype("float32").itemsize
    nucleus_prior = spatial_pixels * np.dtype("float32").itemsize
    labels_and_work = spatial_pixels * 4 * np.dtype("uint16").itemsize
    model_and_activation_floor = 768 * 1024**2
    own_peak = (
        input_bytes
        + stacked_float32
        + output_heads
        + nucleus_prior
        + labels_and_work
        + model_and_activation_floor
    )
    if context is None:
        return own_peak
    physical_scale = _physical_field_scale(context)
    physical_object_work = int(
        spatial_pixels * np.dtype("float64").itemsize * max(0.0, physical_scale - 1.0)
    )
    counted_object_work = int(context.object_count_hint or 0) * 64 * 1024
    nested = _selected_nucleus_spec(context).estimate_peak_memory(
        (image_shapes[0],),
        dtype,
        context=context,
    )
    # Both models remain resident in the conditioned worker, so their model
    # footprints compose even though their forward passes are sequential.
    return own_peak + nested + physical_object_work + counted_object_work


def _physical_field_scale(context: InferenceEstimateContext) -> float:
    """Scale object-work headroom by physical area at a fixed pixel shape."""

    return max(1.0, (context.pixel_size_um / _REFERENCE_PIXEL_SIZE_UM) ** 2)


def _selected_nucleus_spec(context: InferenceEstimateContext):
    from ciliascope.inference.profiles.model_profile_store import (
        model_root_in,
        nucleus_runner_id_for_profile_id,
    )

    profile_id = str(context.extra_env.get(NUCLEUS_PROFILE_ID_ENV_VAR, "")).strip()
    if not profile_id:
        raise ValueError(
            "conditioned estimates require CILIASCOPE_NUCLEUS_PROFILE_ID"
        )
    return get_inference_runner(
        nucleus_runner_id_for_profile_id(
            profile_id, model_root=model_root_in(context.extra_env)
        )
    )


register_inference_runner(
    runner_id=CONDITIONED_CILIUM_RUNNER_ID,
    factory=_make_conditioned_cilium_runner,
    target_role="cilium",
    requires=("torch", "dynamic_network_architectures", "safetensors", "scipy"),
    requires_accelerator=False,
    supports_accelerator=True,
    input_arity=2,
    estimate_peak_memory=_conditioned_cilium_peak_memory,
    supports_persistent_worker=True,
    # Both profiles resolve under the child's model root, so the root is
    # part of which weights the warm worker holds.
    model_identity_extra_env_keys=(
        CILIUM_PROFILE_ID_ENV_VAR,
        USER_MODEL_ROOT_ENV_VAR,
        NUCLEUS_PROFILE_ID_ENV_VAR,
        NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
        NUCLEUS_DIAMETER_PX_ENV_VAR,
    ),
)
