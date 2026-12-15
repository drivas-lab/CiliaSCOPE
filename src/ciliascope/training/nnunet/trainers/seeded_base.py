"""The seeded base every CiliaSCOPE nnU-Net trainer derives from.

Stock nnU-Net v2.8.0 trains with whatever state the process's random generators
happen to be in, always for 1000 epochs, and saves checkpoints that a resumed run
cannot continue the random sequence from. ``nnUNetTrainerSeeded`` changes
upstream's ``nnUNetTrainer`` in these places:

* the run's seed comes from ``CILIASCOPE_TRAINING_SEED``; the trainer seeds
  Python's, NumPy's and torch's generators from it before the network is built,
  and refuses to start training without it;
* the epoch budget comes from ``CILIASCOPE_MAX_EPOCHS`` and the periodic
  checkpoint interval from ``CILIASCOPE_SAVE_EVERY`` when the run states them;
* every augmentation worker reseeds its generators from the run seed, the worker
  index, the cases its loader draws from and, on a resumed run, the epoch it
  resumes at (``nnUNetDataLoaderSeeded``);
* intensity (photometric) augmentation acts only on the fluorescence channels
  when the dataset also carries non-fluorescence input channels;
* each checkpoint carries the main process's generator states (CPU, CUDA and
  Apple GPU), restored when a stopped run resumes from it, and is written beside
  the previous checkpoint and renamed over it only once complete;
* SIGTERM (and SIGUSR1 where the platform has it) stops the run at the next
  epoch boundary after writing ``checkpoint_latest.pth``;
* ``CILIASCOPE_SKIP_ACTUAL_VALIDATION`` skips the whole-image validation after
  training;
* at the start of training the trainer writes every setting it resolved, and
  where each came from, to ``trainer_settings.yaml`` in the fold's output folder,
  and a continued run refuses to train on settings that differ from that record
  (``settings_record``).

Upstream builds its loaders and its checkpoint dictionary inside the bodies of
``get_dataloaders`` and ``save_checkpoint``, so those two methods are copied
from upstream 2.8.0 here and the changed lines are marked. The copies are why
CiliaSCOPE pins nnunetv2 to exactly 2.8.0.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import signal
import sys
from typing import Union

import numpy as np
import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.utilities.file_and_folder_operations import join
from torch._dynamo import OptimizedModule

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA

from ciliascope.training.nnunet.checkpoint_reading import load_checkpoint_weights_only
from ciliascope.training.nnunet.photometric_augmentation import (
    fluorescence_channel_indices,
    restrict_photometric_transforms_to_channels,
)
from ciliascope.training.nnunet.trainers.settings_record import (
    ResolvedSetting,
    TrainerSettingsChanged,
    fixed_setting,
    record_or_check_trainer_settings,
    variable_setting,
)

# A CiliaSCOPE training run passes its seed in this variable. The
# trainer seeds its own process from it before building the network, and each
# augmentation worker reseeds from it as it starts, so the weight
# initialisation, the patch sampling and the augmentation draws all follow from
# the seed. The workers still deliver batches in whichever order they finish
# them, so two runs with one seed draw the same patches per worker but can
# train on them in a different order.
CILIASCOPE_TRAINING_SEED_ENV = "CILIASCOPE_TRAINING_SEED"
MAX_CILIASCOPE_TRAINING_SEED = 2 ** 32 - 1

# The epoch budget a run states. Unset, the trainer keeps upstream's 1000.
CILIASCOPE_MAX_EPOCHS_ENV = "CILIASCOPE_MAX_EPOCHS"

# Optional periodic checkpoint interval in epochs (unset keeps upstream's 50).
CILIASCOPE_SAVE_EVERY_ENV = "CILIASCOPE_SAVE_EVERY"

# Optional opt-in flag to skip post-training whole-image validation during short
# timing or smoke probes (default False so normal training runs always validate).
CILIASCOPE_SKIP_ACTUAL_VALIDATION_ENV = "CILIASCOPE_SKIP_ACTUAL_VALIDATION"

# A resumed run trains from a later epoch. Its augmentation workers start again,
# so a worker seeded only from (seed, worker, cases) would replay the draws of
# epoch 0. The trainer publishes the epoch it starts from in this variable before
# the workers start, and a nonzero start epoch enters the worker seed. A fresh
# run starts at epoch 0, which adds nothing to the worker seed.
CILIASCOPE_START_EPOCH_ENV = "CILIASCOPE_START_EPOCH"


def _resolve_positive_int_env(env_name: str, default):
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"{env_name} must be a positive integer, got {raw!r}"
        ) from exc
    if value <= 0:
        raise RuntimeError(
            f"{env_name} must be a positive integer, got {raw!r}"
        )
    return value


def resolve_float_env(env_name: str, default, *, positive: bool = False, at_most: float | None = None):
    """Read a finite number from ``env_name``, or ``default`` when it is unset or blank.

    Parameters
    ----------
    env_name : str
        The environment variable to read.
    default
        Returned unchanged when the variable is unset or blank.
    positive : bool, optional
        Require a value above zero; otherwise zero is accepted.
    at_most : float or None, optional
        An inclusive upper bound, when the setting has one.

    Returns
    -------
    float or the default

    Raises
    ------
    RuntimeError
        Naming the variable and its raw value, when the value is not a number,
        not finite (``nan``, ``inf``, or a literal too large for a float), or
        outside the stated range. A non-finite loss weight or temperature would
        make every training step's objective ``nan``.
    """
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        value = math.nan
    lower_ok = value > 0.0 if positive else value >= 0.0
    if not (math.isfinite(value) and lower_ok and (at_most is None or value <= at_most)):
        lower = "above 0" if positive else "at least 0"
        upper = "" if at_most is None else f" and at most {at_most:g}"
        raise RuntimeError(f"{env_name} must be a finite number {lower}{upper}, got {raw!r}")
    return value


def _resolve_ciliascope_max_epochs(default):
    return _resolve_positive_int_env(CILIASCOPE_MAX_EPOCHS_ENV, default)


def _resolve_ciliascope_save_every(default):
    return _resolve_positive_int_env(CILIASCOPE_SAVE_EVERY_ENV, default)


def _resolve_ciliascope_skip_actual_validation() -> bool:
    raw = os.environ.get(CILIASCOPE_SKIP_ACTUAL_VALIDATION_ENV)
    if raw is None or not raw.strip():
        return False
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise RuntimeError(
        f"{CILIASCOPE_SKIP_ACTUAL_VALIDATION_ENV} must be boolean (0/1/true/false), got {raw!r}"
    )


def ciliascope_training_seed() -> Union[int, None]:
    """Read the run seed from ``CILIASCOPE_TRAINING_SEED``.

    Returns
    -------
    int or None
        The seed, from 0 to ``MAX_CILIASCOPE_TRAINING_SEED`` (2**32 - 1)
        inclusive; ``None`` when the variable is unset.

    Raises
    ------
    RuntimeError
        If the variable is set to anything other than an integer in that range.
    """
    raw = os.environ.get(CILIASCOPE_TRAINING_SEED_ENV)
    if raw is None:
        return None
    try:
        seed = int(raw)
    except ValueError:
        seed = -1
    if not 0 <= seed <= MAX_CILIASCOPE_TRAINING_SEED:
        raise RuntimeError(
            f"{CILIASCOPE_TRAINING_SEED_ENV} must be an integer from 0 to "
            f"{MAX_CILIASCOPE_TRAINING_SEED}, got {raw!r}"
        )
    return seed


def seed_ciliascope_process(seed: int) -> None:
    """Seed Python's, NumPy's and torch's global generators (torch on every device).

    Parameters
    ----------
    seed : int
        Seed passed unchanged to ``random.seed``, ``np.random.seed`` and
        ``torch.manual_seed``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def draw_generator_seed() -> int:
    """Draw a seed for a loader's private generator from NumPy's global stream.

    Returns
    -------
    int
        A value from 0 to ``MAX_CILIASCOPE_TRAINING_SEED`` inclusive; drawing it
        advances NumPy's global generator.
    """
    return int(np.random.randint(MAX_CILIASCOPE_TRAINING_SEED + 1, dtype=np.int64))


def ciliascope_start_epoch() -> int:
    """Read the epoch a run starts from out of ``CILIASCOPE_START_EPOCH``.

    Returns
    -------
    int
        The start epoch; 0 when the variable is unset or blank.

    Raises
    ------
    RuntimeError
        If the variable is not a non-negative integer.
    """
    raw = os.environ.get(CILIASCOPE_START_EPOCH_ENV)
    if raw is None or not raw.strip():
        return 0
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise RuntimeError(f"{CILIASCOPE_START_EPOCH_ENV} must be a non-negative integer, got {raw!r}")
    return value


def ciliascope_worker_seed(seed: int, thread_id: int, identifiers, start_epoch: int = 0) -> int:
    """Derive one augmentation worker's seed from the run seed.

    Parameters
    ----------
    seed : int
        The run seed.
    thread_id : int
        The worker's index within its loader.
    identifiers
        The case identifiers the worker's loader draws from; their order does
        not matter (they are sorted before hashing).
    start_epoch : int, optional
        The epoch the run starts from. 0 (a fresh run) adds nothing to the
        entropy.

    Returns
    -------
    int
        The first 32-bit word of ``np.random.SeedSequence([seed, thread_id,
        cases(, start_epoch)])``, where ``cases`` is the first 8 bytes,
        little-endian, of the SHA-256 of the sorted identifiers joined by NUL.

    Notes
    -----
    The worker index separates the workers of one loader. The cases the loader
    draws from separate the training loader's workers from the validation
    loader's, which would otherwise repeat each other's draws. A resumed run's
    start epoch separates its workers from the ones that ran before it.
    """
    cases = hashlib.sha256("\0".join(sorted(identifiers)).encode("utf-8")).digest()
    entropy = [seed, thread_id, int.from_bytes(cases[:8], "little")]
    if start_epoch:
        entropy.append(start_epoch)
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def capture_rng_state() -> dict:
    """Capture the main process's generator states for a checkpoint.

    Returns
    -------
    dict
        ``"python"`` (``random.getstate()``), ``"numpy"`` (the global
        ``np.random`` state as a tuple with the key array as a list),
        ``"torch"`` (the CPU generator state), ``"cuda"`` (every device's
        state, only when CUDA is available) and ``"mps"`` (only when Apple MPS
        is available).
    """
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), int(position), int(has_gauss), float(cached_gaussian)),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if _mps_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return mps is not None and mps.is_available()


def restore_rng_state(state: dict) -> None:
    """Restore generator states captured by :func:`capture_rng_state`.

    CUDA and MPS states are restored only when the checkpoint holds them and the
    device is available here.

    Parameters
    ----------
    state : dict
        The checkpoint's ``"rng_state"`` entry.

    Raises
    ------
    RuntimeError
        If the checkpoint holds a different number of CUDA generator states from
        the number of CUDA devices on this machine.
    """
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError(
                f"checkpoint holds {len(state['cuda'])} CUDA generator states; "
                f"this machine has {torch.cuda.device_count()} devices"
            )
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    if "mps" in state and _mps_available():
        torch.mps.set_rng_state(state["mps"].cpu())


class nnUNetDataLoaderSeeded(nnUNetDataLoader):
    """Upstream's ``nnUNetDataLoader``, with each augmentation worker reseeded from the run seed.

    Without ``CILIASCOPE_TRAINING_SEED`` the loader behaves exactly as upstream's.
    """

    def set_thread_id(self, thread_id):
        """Record the worker index and reseed this worker's generators.

        Each augmentation worker calls this once as it starts. The seed is
        :func:`ciliascope_worker_seed` of the run seed, the worker index, this
        loader's cases and ``CILIASCOPE_START_EPOCH``.
        """
        super().set_thread_id(thread_id)
        seed = ciliascope_training_seed()
        if seed is not None:
            seed_ciliascope_process(
                ciliascope_worker_seed(seed, thread_id, self.indices, start_epoch=ciliascope_start_epoch())
            )


_SCHEDULE_ATTRIBUTES = frozenset({"num_epochs", "save_every"})


class nnUNetTrainerSeeded(nnUNetTrainer):
    """Upstream's trainer with a stated seed, epoch budget and resumable random state.

    Extends nnU-Net 2.8.0's ``nnUNetTrainer``. Loss, network, learning-rate
    schedule and augmentation are upstream's, except that photometric
    augmentation is restricted to fluorescence channels (see the module
    docstring for the full list of changes). A checkpoint stores upstream's
    entries plus ``rng_state`` (:func:`capture_rng_state`).

    Attributes
    ----------
    training_seed : int or None
        The run seed read from ``CILIASCOPE_TRAINING_SEED``.
    skip_actual_validation : bool
        Whether :meth:`perform_actual_validation` is skipped.

    Raises
    ------
    RuntimeError
        At construction, if one of the environment variables below is
        malformed.

    Notes
    -----
    Environment variables, all read at construction before upstream creates
    the output folder and log:

    ``CILIASCOPE_TRAINING_SEED``
        Integer 0 to 2**32 - 1. Required to train: :meth:`on_train_start`
        refuses to start without it. Unset, :meth:`initialize` does not seed.
    ``CILIASCOPE_MAX_EPOCHS``
        Positive integer epoch budget; unset keeps upstream's 1000.
    ``CILIASCOPE_SAVE_EVERY``
        Positive integer periodic-checkpoint interval in epochs; unset keeps
        upstream's 50.
    ``CILIASCOPE_SKIP_ACTUAL_VALIDATION``
        ``1``/``true``/``yes`` or ``0``/``false``/``no``; default false.

    The trainer writes ``CILIASCOPE_START_EPOCH`` at the start of training for
    its augmentation workers to read, and records the settings of
    :meth:`trainer_settings` (see :meth:`on_train_start`).
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        # Both variables are read before upstream's constructor creates the
        # output folder and log, so a malformed value stops the run first.
        max_epochs = _resolve_ciliascope_max_epochs(None)
        save_every = _resolve_ciliascope_save_every(None)
        skip_actual_validation = _resolve_ciliascope_skip_actual_validation()
        training_seed = ciliascope_training_seed()
        super().__init__(plans, configuration, fold, dataset_json, device)
        if max_epochs is not None:
            self.num_epochs = max_epochs
        if save_every is not None:
            self.save_every = save_every
        # From here on an assignment to the epoch budget or the checkpoint
        # interval is a trainer class fixing it over the variable; ``__setattr__``
        # notes which were assigned.
        self._schedule_fixed_by_class: set[str] = set()
        self.skip_actual_validation = skip_actual_validation
        self.training_seed = training_seed
        self._stop_signal_received: int | None = None
        self._previous_signal_handlers: dict[int, object] = {}

    def trainer_settings(self) -> dict[str, ResolvedSetting]:
        """Every setting this trainer trains with, by name.

        Subclasses extend the mapping with their own settings and replace an
        entry whose value or source they change.

        Returns
        -------
        dict[str, ResolvedSetting]
            ``training_seed``; ``epoch_count`` and ``checkpoint_interval_epochs``
            (``fixed`` when the trainer class set them after this constructor);
            ``skip_final_validation``; ``peak_learning_rate`` and
            ``learning_rate_warmup_epochs`` (upstream's initial rate and its poly
            schedule, which has no warmup).

        Raises
        ------
        RuntimeError
            If ``CILIASCOPE_TRAINING_SEED`` is not set.
        """
        if self.training_seed is None:
            raise RuntimeError(
                f"{CILIASCOPE_TRAINING_SEED_ENV} is not set; a CiliaSCOPE training run takes its seed from it"
            )
        settings = {
            "training_seed": variable_setting(self.training_seed, CILIASCOPE_TRAINING_SEED_ENV),
            "skip_final_validation": variable_setting(
                bool(self.skip_actual_validation), CILIASCOPE_SKIP_ACTUAL_VALIDATION_ENV
            ),
            "peak_learning_rate": fixed_setting(float(self.initial_lr)),
            "learning_rate_warmup_epochs": fixed_setting(0),
        }
        for name, attribute, variable in (
            ("epoch_count", "num_epochs", CILIASCOPE_MAX_EPOCHS_ENV),
            ("checkpoint_interval_epochs", "save_every", CILIASCOPE_SAVE_EVERY_ENV),
        ):
            value = getattr(self, attribute)
            settings[name] = (
                fixed_setting(value, variable)
                if attribute in self._schedule_fixed_by_class
                else variable_setting(value, variable)
            )
        return settings

    def __setattr__(self, name: str, value) -> None:
        # A trainer class that assigns the epoch budget or checkpoint interval
        # after this class's constructor fixes it, whatever the variable says
        # and also when the two agree; the settings record states that source.
        if name in _SCHEDULE_ATTRIBUTES and "_schedule_fixed_by_class" in self.__dict__:
            self._schedule_fixed_by_class.add(name)
        super().__setattr__(name, value)

    def _record_trainer_settings(self) -> None:
        """Write the settings record, or on a continued run require the stopped run's.

        A run resuming from a checkpoint has ``current_epoch`` above 0 here. On a
        refusal the reason is written to the log and to standard error, the
        training runner's report of a refused continuation, before the process
        exits with the refusal code.
        """
        try:
            record_or_check_trainer_settings(
                self.output_folder,
                type(self).__name__,
                self.trainer_settings(),
                continuing=self.current_epoch > 0,
            )
        except TrainerSettingsChanged as refusal:
            self.print_to_log_file(str(refusal))
            print(str(refusal), file=sys.stderr, flush=True)
            raise

    def _handle_stop_signal(self, signum: int, _frame) -> None:
        # Record only the signal number inside the handler; flushing the atomic
        # checkpoint happens safely at the next epoch boundary.
        self._stop_signal_received = int(signum)

    def _install_stop_signal_handlers(self) -> None:
        self._stop_signal_received = None
        self._previous_signal_handlers = {}
        candidates = [signal.SIGTERM]
        if hasattr(signal, "SIGUSR1"):
            candidates.append(signal.SIGUSR1)
        for sig in candidates:
            try:
                self._previous_signal_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_stop_signal)
            except (OSError, RuntimeError, ValueError):
                # Not on the main thread or unsupported on this platform.
                pass

    def _restore_stop_signal_handlers(self) -> None:
        for sig, prev in self._previous_signal_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, RuntimeError, ValueError):
                pass
        self._previous_signal_handlers = {}

    def initialize(self):
        """Seed the process from the run seed, then build the network as upstream does.

        Raises
        ------
        RuntimeError
            If a seed is set and the trainer runs under DDP.
        """
        if not self.was_initialized and self.training_seed is not None:
            # Distributed ranks would share one seed and draw identical
            # patches, so a seeded run trains in a single process.
            if self.is_ddp:
                raise RuntimeError(
                    f"{CILIASCOPE_TRAINING_SEED_ENV} is set, and a seeded run trains in one process, not with DDP"
                )
            seed_ciliascope_process(self.training_seed)
        super().initialize()

    def on_train_start(self):
        """Require the seed, record the settings, publish the start epoch and install the stop-signal handlers.

        The settings record is written (a fresh run) or checked (a run resuming
        from a checkpoint) before upstream's start of training builds the loaders.

        Raises
        ------
        RuntimeError
            If ``CILIASCOPE_TRAINING_SEED`` is not set.
        TrainerSettingsChanged
            On a continued run whose settings differ from the stopped run's
            record, or that has no readable record (a ``SystemExit`` with the
            refusal code).
        """
        if self.training_seed is None:
            raise RuntimeError(
                f"{CILIASCOPE_TRAINING_SEED_ENV} is not set; a CiliaSCOPE training run takes its seed from it"
            )
        if not self.was_initialized:
            self.initialize()
        self._record_trainer_settings()
        # Workers read the start epoch as they start; a resumed run has loaded its
        # checkpoint before this point, so current_epoch is the epoch it resumes at.
        os.environ[CILIASCOPE_START_EPOCH_ENV] = str(self.current_epoch)
        self._install_stop_signal_handlers()
        super().on_train_start()

    def on_epoch_end(self):
        """After upstream's epoch end, stop cleanly if a stop signal arrived.

        On a recorded SIGTERM or SIGUSR1 the trainer writes
        ``checkpoint_latest.pth`` so that ``--c`` resumes at the next epoch,
        shuts down the augmentation workers, restores the previous signal
        handlers and raises ``SystemExit(0)``.
        """
        finished_epoch = self.current_epoch
        super().on_epoch_end()
        if getattr(self, "_stop_signal_received", None) is not None:
            sig = self._stop_signal_received
            self.print_to_log_file(
                f"Signal {sig} received; saving atomic checkpoint_latest.pth after epoch "
                f"{finished_epoch} and stopping cleanly for --c resume."
            )
            # save_checkpoint stores self.current_epoch + 1; super().on_epoch_end()
            # already incremented self.current_epoch, so restore finished_epoch
            # while writing the checkpoint so resume starts at finished_epoch + 1.
            self.current_epoch = finished_epoch
            try:
                self.save_checkpoint(join(self.output_folder, "checkpoint_latest.pth"))
            finally:
                self.current_epoch = finished_epoch + 1
            for loader_attr in ("dataloader_train", "dataloader_val"):
                loader = getattr(self, loader_attr, None)
                if loader is not None and hasattr(loader, "_finish"):
                    try:
                        loader._finish()
                    except Exception:
                        pass
            self._restore_stop_signal_handlers()
            raise SystemExit(0)

    def on_train_end(self):
        """Run upstream's train end, then restore the previous signal handlers."""
        try:
            super().on_train_end()
        finally:
            self._restore_stop_signal_handlers()

    def perform_actual_validation(self, save_probabilities: bool = False):
        """Run upstream's whole-image validation unless ``CILIASCOPE_SKIP_ACTUAL_VALIDATION`` is set.

        Returns an empty dict when skipped.
        """
        if getattr(self, "skip_actual_validation", False):
            self.print_to_log_file(
                f"{CILIASCOPE_SKIP_ACTUAL_VALIDATION_ENV}=1 set; skipping post-training "
                "perform_actual_validation."
            )
            return {}
        return super().perform_actual_validation(save_probabilities=save_probabilities)

    # Copy of nnunetv2 2.8.0 nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py,
    # nnUNetTrainer.get_dataloaders. Two changes: both loaders are
    # nnUNetDataLoaderSeeded, so each augmentation worker reseeds, and the
    # training transforms' photometric steps are restricted to the fluorescence
    # channels when the input also has non-fluorescence channels.
    def get_dataloaders(self):
        """Build upstream's loaders with seeded workers and fluorescence-only photometric augmentation."""
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        # we use the patch size to determine whether we need 2D or 3D dataloaders. We also use it to determine whether
        # we need to use dummy 2D augmentation (in case of 3D training) and what our initial patch size should be
        patch_size = self.configuration_manager.patch_size

        # needed for deep supervision: how much do we need to downscale the segmentation targets for the different
        # outputs?
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # training pipeline
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)
        fluor_channels = fluorescence_channel_indices(self.dataset_json, self.num_input_channels)
        if len(fluor_channels) < self.num_input_channels:
            tr_transforms = restrict_photometric_transforms_to_channels(
                tr_transforms, fluor_channels
            )

        # validation pipeline
        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoaderSeeded(dataset_tr, self.batch_size,
                                       initial_patch_size,
                                       self.configuration_manager.patch_size,
                                       self.label_manager,
                                       oversample_foreground_percent=self.oversample_foreground_percent,
                                       sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                       probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoaderSeeded(dataset_val, self.batch_size,
                                        self.configuration_manager.patch_size,
                                        self.configuration_manager.patch_size,
                                        self.label_manager,
                                        oversample_foreground_percent=self.oversample_foreground_percent,
                                        sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                        probabilistic_oversampling=self.probabilistic_oversampling)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        # # let's get this party started
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    # Copy of nnunetv2 2.8.0 nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py,
    # nnUNetTrainer.save_checkpoint. Two changes: the checkpoint carries the
    # generator states under 'rng_state', and it is written to a partial file
    # that replaces the previous checkpoint only once complete and on disk.
    def save_checkpoint(self, filename: str) -> None:
        """Write upstream's checkpoint plus ``rng_state``, replacing the previous file only once complete."""
        if self.local_rank == 0:
            if not self.disable_checkpointing:
                if self.is_ddp:
                    mod = self.network.module
                else:
                    mod = self.network
                if isinstance(mod, OptimizedModule):
                    mod = mod._orig_mod

                checkpoint = {
                    'network_weights': mod.state_dict(),
                    'optimizer_state': self.optimizer.state_dict(),
                    'grad_scaler_state': self.grad_scaler.state_dict() if self.grad_scaler is not None else None,
                    'logging': self.logger.get_checkpoint(),
                    '_best_ema': self._best_ema,
                    'current_epoch': self.current_epoch + 1,
                    'init_args': self.my_init_kwargs,
                    'trainer_name': self.__class__.__name__,
                    'inference_allowed_mirroring_axes': self.inference_allowed_mirroring_axes,
                    'rng_state': capture_rng_state(),
                }
                # A run stopped mid-save must keep the checkpoint it would resume
                # from. The new checkpoint is written beside it and takes its name
                # only once complete and on disk; a stop before then leaves the
                # previous checkpoint and a partial file that the next save
                # overwrites.
                partial = filename + '.partial'
                with open(partial, 'wb') as f:
                    torch.save(checkpoint, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(partial, filename)
            else:
                self.print_to_log_file('No checkpoint written, checkpointing is disabled')

    def load_checkpoint(self, filename_or_checkpoint: Union[dict, str]) -> None:
        """Load the checkpoint as upstream does, then restore its generator states if it has them."""
        # A path is first read weights-only (see checkpoint_reading) into memory,
        # so no mapping is left on a file training replaces. Only 'rng_state' is
        # kept from that read, restored after upstream's load; upstream still gets
        # the path, as nnU-Net 2.8.0 assigns its checkpoint only from a path.
        if isinstance(filename_or_checkpoint, str):
            rng_state = load_checkpoint_weights_only(filename_or_checkpoint, mmap=False).get('rng_state')
        else:
            rng_state = filename_or_checkpoint.get('rng_state')
        super().load_checkpoint(filename_or_checkpoint)
        if rng_state is not None:
            restore_rng_state(rng_state)
