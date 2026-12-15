"""Pre-start disk, GPU, and nnU-Net checks for a training job. Imports ``torch`` lazily
only for GPU inspection.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.training_job import BASAL_BODY_STUDENT_RECIPE, CILIUM_NNUNET, TrainingJob

NEW_CILIUM_NETWORK_BYTES = 473_749_455
APPLE_GPU_NAME = "Apple GPU"
APPLE_GPU_UNTESTED = (
    "training on an Apple GPU is untested: no run on one has been checked, so a run here may stop with an "
    "error, and a model it trains has not been compared with one trained on an NVIDIA GPU"
)
NNUNET_PLANNING_GPU_BYTES = 8 * 10**9
_FLOAT32 = 4
_LABEL = 1


@dataclass(frozen=True)
class Preflight:
    """Job disk and GPU requirements compared against local capacity, with ``blockers``
    (disabling Start) and non-blocking ``gpu_notes``.
    """

    disk_needed_bytes: int
    disk_free_bytes: int | None
    model_root_needed_bytes: int
    model_root_free_bytes: int | None
    gpu_name: str | None
    gpu_memory_bytes: int | None
    blockers: tuple[str, ...]
    gpu_notes: tuple[str, ...] = ()

    @property
    def can_start(self) -> bool:
        """Whether nothing blocks Start."""
        return not self.blockers


def _image_shape(package_dir: Path) -> tuple[int, int]:
    from ciliascope.io.package.reader import load_sample_package
    from ciliascope.io.package.verification import open_payload_group, payload_dir_for_loaded_package

    package = load_sample_package(package_dir)
    root = open_payload_group(package.root_dir, payload_dir_for_loaded_package(package))
    shape = tuple(root["image"].shape)
    return int(shape[-2]), int(shape[-1])


def _pixel_size(package_dir: Path) -> float:
    from ciliascope.io.package.reader import load_sample_package

    return float(load_sample_package(package_dir).pixel_size_um)


def disk_needed_bytes(job: TrainingJob, *, network_bytes: int, target_spacing_um: float | None) -> tuple[int, int]:
    """Estimate run and model storage in bytes from uncompressed float32 planes, byte
    labels and checkpoint copies. Scale resampled area by the squared
    native-to-target spacing ratio. The student recipe also needs teacher and logit
    storage.
    """

    held_out = set(job.evaluation.held_out_image_keys)
    from ciliascope.io.package.image_key import package_image_key

    if job.recipe == BASAL_BODY_STUDENT_RECIPE:
        return _basal_body_student_disk_bytes(job, held_out, network_bytes=network_bytes,
                                              target_spacing_um=target_spacing_um)
    roles = 2 if job.kind == CILIUM_NNUNET else 1
    per_pixel = roles * _FLOAT32 + _LABEL
    run_bytes = 0
    for package in job.packages:
        height, width = _image_shape(package.path)
        pixels = height * width
        training = package_image_key(package.path) not in held_out
        if job.kind == CILIUM_NNUNET:
            run_bytes += pixels * per_pixel
            if training:
                ratio = 1.0 if target_spacing_um is None else _pixel_size(package.path) / target_spacing_um
                run_bytes += int(pixels * ratio * ratio) * per_pixel
        elif training:
            run_bytes += pixels * per_pixel
    checkpoints_in_run = 3 if job.kind == CILIUM_NNUNET else 1
    return run_bytes + checkpoints_in_run * network_bytes, network_bytes


def _basal_body_student_disk_bytes(job: TrainingJob, held_out: set[str], *, network_bytes: int,
                                   target_spacing_um: float | None) -> tuple[int, int]:
    """Compute ``(run_dir, model_root)`` byte upper bounds for ``basal_body_student``,
    accounting for 3-channel teacher and 2-channel student exports, int64 auxiliary
    instance rasters, preprocessed arrays, float32 teacher logits, checkpoints, and
    optional matched control.
    """

    from ciliascope.io.package.image_key import package_image_key

    teacher_plane = 3 * _FLOAT32 + _LABEL
    student_plane = 2 * _FLOAT32 + _LABEL
    auxiliary_plane = 2 * 8
    logits_plane = 3 * _FLOAT32
    student_exports = 3 if job.with_control else 2
    run_bytes = 0
    for package in job.packages:
        height, width = _image_shape(package.path)
        pixels = height * width
        run_bytes += pixels * (teacher_plane + student_exports * (student_plane + auxiliary_plane)
                               + auxiliary_plane)
        if package_image_key(package.path) not in held_out:
            ratio = 1.0 if target_spacing_um is None else _pixel_size(package.path) / target_spacing_um
            resampled = int(pixels * ratio * ratio)
            run_bytes += resampled * (teacher_plane + student_plane + logits_plane)
    networks = 8 if job.with_control else 5
    return run_bytes + networks * network_bytes, network_bytes


def _free_bytes(path: Path) -> int | None:
    probe = Path(path)
    while not probe.exists():
        if probe.parent == probe:
            return None
        probe = probe.parent
    return shutil.disk_usage(probe).free


def training_device() -> str:
    """Prefer CUDA, then MPS. Without either, request CUDA so preflight reports the
    missing GPU.
    """

    try:
        import torch
    except ImportError:
        return "cuda"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cuda"


PYTORCH_INSTALL_HINT = (
    "install the PyTorch build for this computer's GPU with the pip command "
    "pytorch.org/get-started/locally gives for it"
)


def untested_device_note(device: str) -> str | None:
    """Return ``APPLE_GPU_UNTESTED`` for ``"mps"`` and ``None`` for other devices."""

    return APPLE_GPU_UNTESTED if device == "mps" else None


def _gpu() -> tuple[str | None, int | None, str | None]:
    """Return ``(gpu_name, memory_bytes, blocker)`` for CUDA or Apple MPS,
    distinguishing missing PyTorch, non-macOS CPU-only PyTorch builds, and absent
    GPUs.
    """

    try:
        import torch
    except ImportError:
        return None, None, f"PyTorch is not installed, so nothing can train; {PYTORCH_INSTALL_HINT}"
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        return properties.name, int(properties.total_memory), None
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return APPLE_GPU_NAME, int(torch.mps.recommended_max_memory()), None
    if sys.platform != "darwin" and getattr(torch.version, "cuda", None) is None:
        return None, None, ("training needs an NVIDIA GPU (CUDA) or an Apple GPU, and the PyTorch installed "
                            "here is a CPU-only build that cannot use an NVIDIA GPU; if this computer has one, "
                            f"{PYTORCH_INSTALL_HINT}")
    return None, None, "training needs an NVIDIA GPU (CUDA) or an Apple GPU, and this computer has neither"


def preflight(job: TrainingJob, *, network_bytes: int | None, target_spacing_um: float | None) -> Preflight:
    """Check disk and GPU capacity and the stock nnU-Net installation for cilium jobs.
    Combine space requirements on shared disks. The cilium memory check uses the
    planner’s 8 GB target, below the installation guide’s 10 GB recommendation.
    Cellpose-SAM memory is unmeasured. MPS uses float32 and remains untested.
    """

    from ciliascope.inference.profiles.trained_model_registry import user_model_root

    if network_bytes is None:
        if job.kind != CILIUM_NNUNET:
            raise ValueError("a nucleus run starts from a base whose weights size is known")
        network_bytes = NEW_CILIUM_NETWORK_BYTES
    run_needed, install_needed = disk_needed_bytes(job, network_bytes=network_bytes,
                                                   target_spacing_um=target_spacing_um)
    run_free = _free_bytes(job.output_dir)
    model_root = user_model_root()
    root_free = _free_bytes(model_root)
    blockers: list[str] = []
    same_disk = run_free is not None and root_free is not None and _same_disk(job.output_dir, model_root)
    if same_disk:
        if run_needed + install_needed > run_free:
            blockers.append(f"the run needs up to {_gb(run_needed + install_needed)} of disk and "
                            f"{_gb(run_free)} is free")
    else:
        if run_free is None or run_needed > run_free:
            blockers.append(f"the run folder needs up to {_gb(run_needed)} and "
                            f"{'its disk cannot be found' if run_free is None else _gb(run_free) + ' is free'}")
        if root_free is None or install_needed > root_free:
            blockers.append(f"installing the model needs {_gb(install_needed)} under {model_root} and "
                            f"{'its disk cannot be found' if root_free is None else _gb(root_free) + ' is free'}")
    name, memory, gpu_problem = _gpu()
    if gpu_problem is not None:
        blockers.append(gpu_problem)
    elif job.kind == CILIUM_NNUNET and memory is not None and memory < NNUNET_PLANNING_GPU_BYTES:
        blockers.append(f"{name} has {_gb(memory)} of memory; nnU-Net plans its networks for 8 GB")
    if job.kind == CILIUM_NNUNET:
        from ciliascope.training.jobs.nnunet_installation import installed_nnunet

        try:
            installed_nnunet()
        except RuntimeError as error:
            blockers.append(str(error))
    gpu_notes = (APPLE_GPU_UNTESTED,) if gpu_problem is None and name == APPLE_GPU_NAME else ()
    return Preflight(disk_needed_bytes=run_needed, disk_free_bytes=run_free, model_root_needed_bytes=install_needed,
                     model_root_free_bytes=root_free, gpu_name=name, gpu_memory_bytes=memory,
                     blockers=tuple(blockers), gpu_notes=gpu_notes)


def _same_disk(left: Path, right: Path) -> bool:
    def anchor(path: Path) -> Path:
        probe = Path(path)
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return probe

    try:
        return anchor(left).stat().st_dev == anchor(right).stat().st_dev
    except OSError:
        return False


def _gb(value: int) -> str:
    return f"{value / 10**9:.1f} GB"


__all__ = ["APPLE_GPU_NAME", "APPLE_GPU_UNTESTED", "NEW_CILIUM_NETWORK_BYTES", "NNUNET_PLANNING_GPU_BYTES",
           "PYTORCH_INSTALL_HINT", "Preflight", "disk_needed_bytes", "preflight", "training_device",
           "untested_device_note"]
