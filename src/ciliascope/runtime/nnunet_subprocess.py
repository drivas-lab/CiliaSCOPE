"""What the nnU-Net inference and training runners share before launching nnU-Net.

The inference worker (``ciliascope.inference.runners.nnunet_predict_worker``)
and the training runner (``ciliascope.training.nnunet.training_runner``) both
launch upstream nnU-Net executables. This module holds the one definition of
what they share: validation of caller-supplied arguments (SHA-256 hex digests,
required non-empty text, process and worker counts, the device name), the
explicit environment and provenance record of the nnU-Net subprocess
(:func:`compose_nnunet_environment`), and the resolution and hash check of the
executables it runs.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import sysconfig
from collections.abc import Mapping
from pathlib import Path

from ciliascope.runtime.cpu_containment import CPU_CONTAINMENT_ENV_VAR, spec_by_name
from ciliascope.hashing import sha256_of_file
from ciliascope.runtime.child_env import child_source_roots
from ciliascope.training.nnunet.trainer_discovery import (
    NNUNET_EXT_TRAINER_ENV,
    trainer_discovery_environment,
)

ALLOWED_DEVICES = {"cpu", "cuda", "mps"}

# Ambient variables that survive from the parent into the nnU-Net subprocess.
# PATH-like, home/temp, operating-system login and CUDA toolkit location
# variables are preserved.
# PyTorch uses getpass.getuser() while importing its cache machinery; on
# Windows getpass falls through to the unavailable Unix ``pwd`` module when
# USERNAME was stripped, so an otherwise complete nnU-Net install cannot start.
# nnU-Net mounts and PYTHONPATH remain explicit so ambient model paths cannot
# leak in.
_NNUNET_PRESERVED_ENV_NAMES = (
    "PATH",
    "Path",
    "SYSTEMROOT",
    "SystemRoot",
    "COMSPEC",
    "ComSpec",
    "PATHEXT",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LOGNAME",
    "USER",
    "LNAME",
    "USERNAME",
    # Where the CUDA toolkit and its tools are. torch.compile, which nnU-Net
    # enables by default, generates Triton kernels, and Triton compiles a small
    # CUDA helper with gcc before the first one runs. The pip Triton carries the
    # headers and ptxas inside its package; the NVIDIA PyTorch base image's
    # Triton carries neither, and its environment points Triton at
    # /usr/local/cuda through these names instead. Stripped, the training child
    # stops at epoch 0 with "cuda.h: No such file or directory". They locate
    # tools and do not change what is computed.
    "CUDA_HOME",
    "CUDA_PATH",
    "TRITON_CUDACRT_PATH",
    "TRITON_CUDART_PATH",
    "TRITON_CUPTI_INCLUDE_PATH",
    "TRITON_CUPTI_LIB_PATH",
    "TRITON_LIBCUDA_PATH",
    "TRITON_LIBDEVICE_PATH",
    "TRITON_PTXAS_PATH",
    "TRITON_CUOBJDUMP_PATH",
    "TRITON_NVDISASM_PATH",
    # The GPU the parent was given. Slurm and LSF hide a job's other devices,
    # but on a machine with several GPUs and no scheduler isolation a child
    # without it sees every device and trains on GPU 0, which another run may
    # already fill, and runs out of CUDA memory. An explicit
    # cuda_visible_devices argument still takes precedence, and the value is
    # recorded either way.
    "CUDA_VISIBLE_DEVICES",
)

# CiliaSCOPE-namespaced training-objective parameters a trainer reads from its
# environment at construction (the uniform loss warmup length the skeleton-recall
# term is gated with, the auxiliary-head selection). Unlike the ambient
# PATH-like names above, these carry the training objective and schedule, so
# they are forwarded into the nnU-Net subprocess explicitly and recorded as
# provenance: a run must record the objective and warmup it trained with.
# Enumerated rather than a blanket passthrough, so no unrelated ambient variable
# can reach the subprocess, and only forwarded when actually set, so a run that
# leaves them unset records nothing (and the warmup then defaults inside the
# trainer). Without the forward the allowlist strips them; what each one then
# silently becomes is noted beside it.
_NNUNET_TRAINER_OBJECTIVE_ENV_NAMES = (
    "CILIASCOPE_LOSS_WARMUP_EPOCHS",
    "CILIASCOPE_AUX_HEADS",
    # The pericentrin trainers read these at construction: the masked-input
    # trainer's pericentrin zeroing rate (unforwarded, it falls back to its
    # default rate), and the distillation student's teacher-logit store
    # (unforwarded, the student finds no store).
    "CILIASCOPE_PERICENTRIN_DROPOUT",
    "CILIASCOPE_TEACHER_LOGITS",
    # The declared epoch budget. Unforwarded, the trainer falls back silently
    # to nnU-Net's own 1000-epoch default, a difference no downstream check
    # can see, because a run's recorded objective is a copy of the declaration
    # rather than of what the subprocess received.
    "CILIASCOPE_MAX_EPOCHS",
    # The distillation student's loss weight and softmax temperature.
    # Unforwarded, the student falls back silently to its defaults, so a run
    # that declares other values would train the defaults instead.
    "CILIASCOPE_KD_WEIGHT",
    "CILIASCOPE_KD_TEMPERATURE",
    # The CiliaSCOPE trainers' schedule and fine-tuning source. Those trainers
    # refuse to start without them, so a missing forward fails loudly rather
    # than training a default; forwarding records what the run trained with.
    "CILIASCOPE_PEAK_LR",
    "CILIASCOPE_WARMUP_EPOCHS",
    "CILIASCOPE_FINETUNE_FROM",
    "CILIASCOPE_FINETUNE_HEADS",
    # How often the CiliaSCOPE trainers write checkpoint_latest, which bounds
    # how many epochs a stopped run loses when it resumes.
    "CILIASCOPE_SAVE_EVERY",
    # The auxiliary-head trainer's objective and augmentation: the base-head
    # loss weight, whether saved suggested basal-body points supervise, the
    # continuous rotation and scaling after the dihedral transform, and the
    # skeleton-recall segmentation term with its weight. Unforwarded, each
    # silently becomes the trainer default (base weight 0.1, suggested points
    # on, continuous augmentation on, skeleton recall off, recall weight 1.0)
    # while an arm declaring otherwise records its declaration.
    "CILIASCOPE_BASE_LOSS_WEIGHT",
    "CILIASCOPE_INCLUDE_PREDICTED_BASAL_BODIES",
    "CILIASCOPE_AUX_SPATIAL_AUG",
    "CILIASCOPE_AUX_SKELETON_RECALL",
    "CILIASCOPE_AUX_SKELETON_RECALL_WEIGHT",
    # Skips the post-training whole-image validation, for timing and
    # end-to-end checks of the training path. Unforwarded, such a check runs the
    # full validation it asked to skip.
    "CILIASCOPE_SKIP_ACTUAL_VALIDATION",
)

# nnU-Net's own resource-control variables. Like the objective names, these are
# stripped by the allowlist unless forwarded here, and forwarded only when set so
# a run that leaves them unset takes nnU-Net's defaults. ``nnUNet_n_proc_DA`` caps
# the data-augmentation worker processes nnU-Net spawns per training run; on a
# core-constrained node those fork workers can deadlock, so a caller that trains
# many folds on such a node sets it low (a positive integer -- the planner passes
# it to ``torch.set_num_threads``, which rejects zero). ``nnUNet_compile`` toggles
# torch.compile, which nnU-Net enables by default; compiling the network can take
# far longer than a short run's whole budget on an older GPU, so a caller proving
# a one-epoch chain sets it false to train eagerly. Neither changes the trained
# result on a run that completes -- only its scheduling and startup cost.
_NNUNET_RESOURCE_ENV_NAMES = ("nnUNet_n_proc_DA", "nnUNet_compile")

# Thread caps derived from the CPU containment spec of the calling process. A
# contained worker sets ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` on itself,
# but the allowlist above would strip them from the nnU-Net subprocess, whose
# PyTorch, NumPy and SciPy would then size their pools to the whole machine.
# ``nnUNet_def_n_proc`` is nnU-Net's own default worker and thread count: it
# caps PyTorch's intra-op pool during the sliding-window forward pass and the
# segmentation export, and the default size of the pools nnU-Net opens for
# validation and preprocessing. Setting it to the spec's intra-op count keeps
# those inside the same cap. What these variables cannot reach: on CPU,
# ``nnUNetv2_train`` and ``nnUNetv2_predict`` call
# ``torch.set_num_threads(multiprocessing.cpu_count())`` right after argument
# parsing, so outside the two capped stages the intra-op pool is one thread
# per logical core, and PyTorch's inter-op pool, which has no environment
# variable, keeps its default size. The affinity mask, priority and CPU rate
# cap are inherited by the subprocess and still bound the CPU it can use.
_CONTAINMENT_THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "nnUNet_def_n_proc",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_sha256(value: str, label: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a lowercase 64-character hex SHA-256 digest."""
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase 64-character SHA-256 hex digest")


def validate_required_text(value: object, label: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a non-empty ``str``."""
    if isinstance(value, bool) or not isinstance(value, str) or value == "":
        raise ValueError(f"{label} must be a non-empty string")


def validate_positive_int(value: object, label: str) -> None:
    """Raise ``ValueError`` unless ``value`` is an ``int`` (not ``bool``) of at least 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def validate_worker_count(value: object, label: str) -> None:
    """Accept an nnU-Net worker count, where zero means run in-process.

    Raises ``ValueError`` unless ``value`` is an ``int`` (not ``bool``) of
    at least 0. ``nnUNetv2_predict`` treats ``-npp 0 -nps 0`` as its sequential path: no
    spawned preprocessing or export workers, so no tensor ever crosses a process
    boundary.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")


def forwarded_trainer_objective_env(base_env: Mapping[str, str | None]) -> dict[str, str]:
    """The training-objective variables an nnU-Net subprocess receives from ``base_env``.

    Only the enumerated objective names are taken, and only when set to a
    non-blank value, so the result is exactly what
    :func:`compose_nnunet_environment` forwards and records.
    """

    return {
        key: str(base_env[key])
        for key in _NNUNET_TRAINER_OBJECTIVE_ENV_NAMES
        if key in base_env
        and base_env[key] is not None
        and str(base_env[key]).strip() != ""
    }


def _interpreter_libstdcxx_dir() -> Path | None:
    """The lib directory of the running interpreter's installation that holds libstdc++.

    Looks in ``sys.prefix`` first and then in ``sys.base_prefix``, which differ
    when the interpreter runs from a virtual environment layered over another
    installation. ``None`` when neither lib directory carries libstdc++, as for
    a system interpreter that takes it from the system loader path.
    """
    for prefix in dict.fromkeys((sys.prefix, sys.base_prefix)):
        lib_dir = Path(prefix) / "lib"
        if (lib_dir / "libstdc++.so.6").is_file():
            return lib_dir
    return None


def compose_nnunet_environment(
    *,
    base_env: Mapping[str, str],
    nnunet_raw: Path,
    nnunet_preprocessed: Path,
    nnunet_results: Path,
    nnunet_source_root: Path,
    cuda_visible_devices: str | None,
    extra_pythonpath: tuple[Path, ...] = (),
    num_processes_preprocessing: int,
    num_processes_segmentation_export: int,
) -> tuple[dict[str, str], dict[str, object]]:
    """Compose the explicit nnU-Net subprocess environment and provenance record.

    Parameters
    ----------
    base_env : Mapping[str, str]
        The parent environment the allowed variables are taken from.
    nnunet_raw, nnunet_preprocessed, nnunet_results : Path
        The three nnU-Net mount directories, already resolved, so the
        inference runner (which derives ``raw`` and ``preprocessed`` under a
        scratch directory) and the training runner (which mounts a persistent
        preprocessed directory) share one builder.
    nnunet_source_root : Path
        The nnU-Net source tree, placed on ``PYTHONPATH`` after CiliaSCOPE's
        own roots.
    cuda_visible_devices : str | None
        When given, overrides any inherited ``CUDA_VISIBLE_DEVICES``.
    extra_pythonpath : tuple[Path, ...]
        Further ``PYTHONPATH`` entries, placed last.
    num_processes_preprocessing, num_processes_segmentation_export : int
        nnU-Net worker counts; zero runs that stage in-process.

    Returns
    -------
    env : dict[str, str]
        The subprocess environment.
    record : dict[str, object]
        Provenance: the mounts, ``nnUNet_extTrainer``, ``PYTHONPATH``, the
        worker counts, ``LD_LIBRARY_PATH`` and ``CUDA_VISIBLE_DEVICES`` when
        set, and the forwarded training-objective variables under
        ``trainer_objective_env`` when any were set.

    Raises
    ------
    ValueError
        If a worker count is not a non-negative ``int``, or ``base_env``
        names an unknown CPU containment spec.

    Notes
    -----
    Only the PATH-like, home/temp, login-name, CUDA toolkit location and
    ``CUDA_VISIBLE_DEVICES`` variables in ``base_env`` survive into the
    child, plus the training-objective and nnU-Net resource variables when
    set. The nnU-Net mounts, ``nnUNet_extTrainer`` (CiliaSCOPE's trainer
    directory) and ``PYTHONPATH`` are always set explicitly so an ambient
    value cannot leak in. ``PYTHONPATH`` starts with the running CiliaSCOPE's
    own import roots (:func:`ciliascope.runtime.child_env.child_source_roots`).
    ``LD_LIBRARY_PATH`` is the lib directory of the interpreter installation
    that holds libstdc++ (see :func:`_interpreter_libstdcxx_dir`), when there
    is one, followed by the inherited entries, which carry a container's GPU
    driver. ``PYTHONDONTWRITEBYTECODE`` is set. Login names support platform
    runtime caches and are not scientific run parameters, so they are not
    copied into the provenance record. When ``base_env`` names a CPU
    containment spec, the spec's intra-op thread count is written to the
    thread variables in ``_CONTAINMENT_THREAD_ENV_NAMES``; like the resource
    knobs, they change scheduling only and are not recorded.
    """

    validate_worker_count(num_processes_preprocessing, "num_processes_preprocessing")
    validate_worker_count(
        num_processes_segmentation_export,
        "num_processes_segmentation_export",
    )
    env: dict[str, str] = {
        key: str(base_env[key])
        for key in _NNUNET_PRESERVED_ENV_NAMES
        if key in base_env and base_env[key] is not None
    }
    # The training-objective parameters (see _NNUNET_TRAINER_OBJECTIVE_ENV_NAMES);
    # an auxiliary-head trainer given no CILIASCOPE_AUX_HEADS aborts at __init__.
    objective_env = forwarded_trainer_objective_env(base_env)
    env.update(objective_env)
    # Forward nnU-Net's own resource knobs (e.g. the augmentation worker cap) the
    # same way: only when the parent set them, so the default is nnU-Net's.
    env.update(
        {
            key: str(base_env[key])
            for key in _NNUNET_RESOURCE_ENV_NAMES
            if key in base_env
            and base_env[key] is not None
            and str(base_env[key]).strip() != ""
        }
    )
    containment_name = str(base_env.get(CPU_CONTAINMENT_ENV_VAR) or "").strip()
    if containment_name:
        intraop = str(spec_by_name(containment_name).intraop_threads)
        env.update({key: intraop for key in _CONTAINMENT_THREAD_ENV_NAMES})
    env["nnUNet_raw"] = str(nnunet_raw)
    env["nnUNet_preprocessed"] = str(nnunet_preprocessed)
    env["nnUNet_results"] = str(nnunet_results)
    # CiliaSCOPE's trainers are not part of nnunetv2; nnU-Net finds them, by the
    # class name a run trains or a checkpoint records, through this directory.
    env.update(trainer_discovery_environment())
    # The running CiliaSCOPE source leads, so a trainer or reader that imports
    # ``ciliascope`` inside the nnU-Net subprocess gets this process's code
    # rather than whatever install the node carries;
    # nnU-Net's own source and the caller's extra entries follow.
    env["PYTHONPATH"] = os.pathsep.join(
        [
            *child_source_roots(),
            str(Path(nnunet_source_root)),
            *(str(Path(path)) for path in extra_pythonpath),
        ]
    )
    # The nnU-Net source root is imported from in place, and its file tree is
    # digested as provenance: a run records nnunet_source_tree_sha256 and
    # refuses a tree whose digest differs from the one it was given. The digest
    # covers Python sources only, but a child that wrote __pycache__ into a
    # source checkout would leave files no run asked for, so the child writes
    # no bytecode.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Put the shared-library directory of the interpreter's installation ahead
    # of whatever the loader would otherwise reach. nnU-Net's compiled
    # dependencies (scipy's distance extension via skimage) are built against
    # the libstdc++ that installation carries, as a conda environment does; on
    # a cluster node whose system /lib64/libstdc++ predates that C++ ABI, the
    # extension fails to import unless the newer libstdc++ is found first. A
    # virtual environment layered over the installation has no libstdc++ of its
    # own, so the directory is looked up in the venv and then in the base
    # installation, and only a directory that holds libstdc++ is added: a
    # system interpreter's /usr/lib adds nothing the loader lacks and would
    # move every system library ahead of the inherited entries. Those follow it
    # rather than being dropped: inside an Apptainer container started with
    # --nv the host's GPU driver (libcuda) is reachable only through
    # /.singularity.d/libs on that path, and a training child without it sees
    # no CUDA device at all.
    libstdcxx_dir = _interpreter_libstdcxx_dir()
    library_path = [str(libstdcxx_dir)] if libstdcxx_dir is not None else []
    for entry in str(base_env.get("LD_LIBRARY_PATH") or "").split(os.pathsep):
        if entry and entry not in library_path:
            library_path.append(entry)
    if library_path:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(library_path)
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    record: dict[str, object] = {
        "nnUNet_raw": env["nnUNet_raw"],
        "nnUNet_preprocessed": env["nnUNet_preprocessed"],
        "nnUNet_results": env["nnUNet_results"],
        NNUNET_EXT_TRAINER_ENV: env[NNUNET_EXT_TRAINER_ENV],
        "PYTHONPATH": env["PYTHONPATH"],
        "num_processes_preprocessing": int(num_processes_preprocessing),
        "num_processes_segmentation_export": int(num_processes_segmentation_export),
    }
    if "LD_LIBRARY_PATH" in env:
        record["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
    if "CUDA_VISIBLE_DEVICES" in env:
        record["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
    if objective_env:
        record["trainer_objective_env"] = dict(objective_env)
    return env, record


def validate_device(device: str) -> None:
    """Raise ``ValueError`` unless ``device`` is one of ``cpu``, ``cuda`` or ``mps``."""
    if device not in ALLOWED_DEVICES:
        raise ValueError("device must be one of cpu, cuda, mps")


def interpreter_console_script(name: str) -> Path | None:
    """A console script installed beside the running Python interpreter, or ``None``.

    The nnU-Net commands a CiliaSCOPE run invokes must be the ones installed
    with the ``nnunetv2`` this interpreter imports, not whatever another
    environment puts first on ``PATH``.

    The first place looked is the interpreter's own install scheme, where pip
    writes the console scripts of a package it installs. That is not always
    beside the interpreter: a Debian or Ubuntu system Python (the base of the
    NVIDIA PyTorch container image, for one) runs from ``/usr/bin`` and
    installs scripts into ``/usr/local/bin``. Then ``python_dir`` itself,
    its ``Scripts`` and its ``bin`` are tried, each for ``name`` and
    ``name.exe``.
    """

    python_dir = Path(sys.executable).resolve().parent
    scheme_scripts = sysconfig.get_path("scripts")
    candidates = [Path(scheme_scripts)] if scheme_scripts else []
    candidates.extend((python_dir, python_dir / "Scripts", python_dir / "bin"))
    for directory in candidates:
        for filename in (name, f"{name}.exe"):
            candidate = directory / filename
            if candidate.is_file():
                return candidate.resolve()
    return None


def resolve_executable_metadata(
    executable: str,
    *,
    expected_sha256: str,
    name_key: str,
) -> dict[str, str]:
    """Resolve an executable on PATH and verify its SHA-256, returning provenance.

    Parameters
    ----------
    executable : str
        Name or path given to :func:`shutil.which`.
    expected_sha256 : str
        The digest the resolved file must have.
    name_key : str
        Key under which ``executable`` is recorded: the inference runner
        resolves the single nnU-Net predict command (``nnunet_executable``),
        while the training runner resolves two distinct commands and records
        each under a generic ``executable_name``.

    Returns
    -------
    dict[str, str]
        ``name_key``, ``resolved_executable`` and
        ``resolved_executable_sha256``.

    Raises
    ------
    ModuleNotFoundError
        If ``executable`` is not found on PATH.
    ValueError
        If the resolved file's SHA-256 differs from ``expected_sha256``.
    """

    resolved = shutil.which(executable)
    if resolved is None:
        raise ModuleNotFoundError(
            f"nnU-Net executable {executable!r} not found on PATH"
        )
    resolved_path = Path(resolved)
    actual = sha256_of_file(resolved_path)
    if actual != expected_sha256:
        raise ValueError(
            "nnU-Net executable SHA-256 mismatch for "
            f"{resolved_path}: expected {expected_sha256}, got {actual}"
        )
    return {
        name_key: executable,
        "resolved_executable": str(resolved_path),
        "resolved_executable_sha256": actual,
    }
