"""Cellpose-SAM nucleus-inference runner for supervised child execution."""

from __future__ import annotations

import os

import numpy as np

from ciliascope.runtime.devices import (
    DeviceSelectionError,
    background_device_probe_failure,
    background_device_probe_pending,
    probe_device,
)
from ciliascope.inference.runners.cellpose_sam_core import cellpose_sam_predict
from ciliascope.inference.runners.nucleus_runner import (
    _nucleus_source_model_id_from_env_or,
    register_nucleus_runner,
)
from ciliascope.runtime.child_env import (
    NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
    NUCLEUS_PROFILE_ID_ENV_VAR,
)
from ciliascope.runtime.runner_contract import register_inference_runner

CELLPOSE_SAM_CPSAM_RUNNER_ID = "cellpose-sam-cpsam"


def _model_id_is_checkpoint_path(model_id: str) -> bool:
    """Return whether ``model_id`` contains a path separator, distinguishing a
    checkpoint path from a built-in tag.
    """

    return os.sep in model_id or bool(os.altsep and os.altsep in model_id)


class CellposeSAMRunner:
    """Lazy Cellpose-SAM nucleus runner accepting a built-in tag (``"cpsam"``) or
    checkpoint path.

    Defers model load to ``cellpose_sam_predict``. The nucleus diameter in
    pixels is given per call to :meth:`run`; the constructor's
    ``nucleus_diameter_px`` applies only to calls that give none. The runner
    never reads the diameter from its environment: one warm worker serves
    fields at different pixel sizes, and a value fixed when the worker
    started would rescale every later field by the first field's diameter.
    ``source_model_id`` resolves from ``CILIASCOPE_NUCLEUS_PROFILE_ID`` or the tag
    (raising ``ValueError`` for a checkpoint path without a custom profile ID).
    """

    def __init__(
        self,
        *,
        model_id: str = "cpsam",
        nucleus_diameter_px: float | None = None,
    ) -> None:
        self.model_id = model_id
        self.nucleus_diameter_px = nucleus_diameter_px

    @property
    def source_model_id(self) -> str:
        if _model_id_is_checkpoint_path(self.model_id):
            # A fine-tuned checkpoint is still executed by the cpsam
            # runner; its weights identity is the selected profile, carried by
            # ``CILIASCOPE_NUCLEUS_PROFILE_ID``. The filesystem path never becomes
            # a provenance label, and a missing/built-in profile id would make
            # custom bytes indistinguishable from bundled cpsam weights.
            default = _custom_checkpoint_profile_id_from_env(
                context=f"checkpoint path {self.model_id!r}"
            )
        elif self.model_id == "cpsam":
            # Built-in cpsam has no model artifact bytes; the runner id is
            # the stable provenance label unless the parent explicitly pins
            # a profile id in the child environment.
            default = CELLPOSE_SAM_CPSAM_RUNNER_ID
        else:
            default = f"cellpose-sam-{self.model_id.casefold().replace('_', '-')}"
        return _nucleus_source_model_id_from_env_or(default)

    @property
    def device_label(self) -> str:
        return probe_device().selected

    def run(
        self,
        image: np.ndarray,
        *,
        pixel_size_um: float,
        nucleus_diameter_px: float | None = None,
    ) -> np.ndarray:
        """Predict a 2-D ``uint16`` nucleus instance mask at ``pixel_size_um`` (µm/px).

        ``nucleus_diameter_px`` (px) is applied at ``model.eval`` time without
        changing cached weights, falling back to the constructor's value when
        ``None``; with neither, Cellpose-SAM estimates the diameter from the image.
        """

        return cellpose_sam_predict(
            image,
            model_id=self.model_id,
            pixel_size_um=pixel_size_um,
            nucleus_diameter_px=(
                self.nucleus_diameter_px
                if nucleus_diameter_px is None
                else float(nucleus_diameter_px)
            ),
        )


def _make_default_cellpose_sam_runner() -> CellposeSAMRunner:
    checkpoint_path = _nucleus_checkpoint_path_from_env()
    if checkpoint_path is not None:
        return CellposeSAMRunner(model_id=checkpoint_path)
    return CellposeSAMRunner(model_id="cpsam")


def _nucleus_checkpoint_path_from_env() -> str | None:
    """Read ``CILIASCOPE_NUCLEUS_CHECKPOINT_PATH`` from the child environment, or
    ``None`` for built-in ``cpsam``.

    Raises ``ValueError`` if a custom ``CILIASCOPE_NUCLEUS_PROFILE_ID`` is set
    without a checkpoint path or a checkpoint path is paired with a missing or
    built-in profile ID.
    """

    raw = os.environ.get(NUCLEUS_CHECKPOINT_PATH_ENV_VAR, "").strip()
    profile_id = os.environ.get(NUCLEUS_PROFILE_ID_ENV_VAR, "").strip()
    if raw:
        _custom_checkpoint_profile_id_from_env(
            context=f"{NUCLEUS_CHECKPOINT_PATH_ENV_VAR}"
        )
        return raw
    if profile_id and profile_id != CELLPOSE_SAM_CPSAM_RUNNER_ID:
        raise ValueError(
            f"{NUCLEUS_PROFILE_ID_ENV_VAR}={profile_id!r} requires "
            f"{NUCLEUS_CHECKPOINT_PATH_ENV_VAR}; refusing to load bundled "
            "cpsam weights under a custom profile id"
        )
    return None


def _custom_checkpoint_profile_id_from_env(*, context: str) -> str:
    profile_id = os.environ.get(NUCLEUS_PROFILE_ID_ENV_VAR, "").strip()
    if not profile_id:
        raise ValueError(
            f"{context} requires {NUCLEUS_PROFILE_ID_ENV_VAR}; refusing to "
            "load custom checkpoint bytes without exact profile provenance"
        )
    if profile_id == CELLPOSE_SAM_CPSAM_RUNNER_ID:
        raise ValueError(
            f"{context} cannot be paired with "
            f"{NUCLEUS_PROFILE_ID_ENV_VAR}={CELLPOSE_SAM_CPSAM_RUNNER_ID!r}; "
            "custom checkpoint bytes require a custom profile id"
        )
    return profile_id


def _cellpose_sam_startup_availability() -> str | None:
    """Return a startup-safe blocker string if the host cannot run Cellpose-SAM, else
    ``None``.

    Reports pending or failed background device probes without waiting or importing
    torch, and blocks hosts with neither CUDA nor MPS.
    """

    if background_device_probe_pending():
        return (
            "Checking whether this computer's graphics card can run "
            "Cellpose-SAM; it can be chosen once the check finishes."
        )
    failure = background_device_probe_failure()
    if failure is not None:
        return failure
    try:
        device = probe_device()
    except DeviceSelectionError as exc:
        return str(exc)
    if device.cuda_available or device.mps_available:
        return None
    return (
        "Cellpose-SAM needs an NVIDIA graphics card (CUDA) or an Apple Silicon "
        "Mac, and this computer has neither."
    )


def _cellpose_sam_peak_memory(
    image_shapes: tuple[tuple[int, ...], ...], dtype: np.dtype
) -> int:
    """Estimate peak memory in bytes for Cellpose-SAM: 1536 MiB floor plus ``16 * pixels
    * itemsize`` of the first image.
    """

    primary = image_shapes[0] if image_shapes else ()
    pixels = int(np.prod(primary)) if primary else 0
    input_and_activations = pixels * int(dtype.itemsize) * 16
    model_and_runtime_floor = 1536 * 1024**2
    return model_and_runtime_floor + input_and_activations


register_nucleus_runner(
    CELLPOSE_SAM_CPSAM_RUNNER_ID,
    _make_default_cellpose_sam_runner,
    requires=("cellpose",),
    requires_accelerator=True,
    availability_checks=(_cellpose_sam_startup_availability,),
    execution_mode="child_process",
)

register_inference_runner(
    runner_id=CELLPOSE_SAM_CPSAM_RUNNER_ID,
    display_name="Cellpose-SAM",
    factory=_make_default_cellpose_sam_runner,
    target_role="nucleus",
    requires=("cellpose",),
    requires_accelerator=True,
    supports_accelerator=True,
    availability_checks=(_cellpose_sam_startup_availability,),
    consumes_nucleus_diameter=True,
    estimate_peak_memory=_cellpose_sam_peak_memory,
    # A large SAM-class encoder whose process startup, framework import,
    # and accelerator-context initialization dominate a single
    # prediction. Keeping the process warm lets a repeat prediction skip
    # both that startup and the weight load.
    supports_persistent_worker=True,
    # The warm worker freezes its environment at spawn, so every input
    # that selects which weights load must be part of the key or a later
    # click is served stale state. Cellpose-SAM reads two such inputs:
    # the fine-tuned checkpoint path handed to ``CellposeModel`` as
    # ``pretrained_model``, and the profile id that becomes the recorded
    # inference provenance.
    # The nucleus diameter is excluded: it is a ``model.eval``-time
    # argument selecting no model state, given with each request as the
    # ``nucleus_diameter_px`` runner argument, and keying on it would split one
    # set of weights across two workers and churn per image, since a
    # micrometre diameter converts to a different pixel value at each
    # sample's pixel size. ``model_id`` is the keyed checkpoint path, or
    # ``"cpsam"`` without one, and the device cannot drift because the
    # runner refuses a CPU downgrade.
    model_identity_extra_env_keys=(
        NUCLEUS_CHECKPOINT_PATH_ENV_VAR,
        NUCLEUS_PROFILE_ID_ENV_VAR,
    ),
    model_identity_request_kwargs=(),
)
