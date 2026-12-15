"""Run packaged 2-D nnU-Net models for cilium instances. Combine segmentation logits
across ensemble members and use only supervised base heads. Missing stain slots
receive zeros.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from packaging.version import Version

from ciliascope.contracts.basal_body_prediction_recipes import (
    NNUNET_AUX_ENDPOINT_SIDE_RECIPE_ID,
)
from ciliascope.contracts.model_profiles import NNUNET_CILIUM_RUNNER_ID
from ciliascope.contracts.validators import require_non_negative_float, require_positive_float
from ciliascope.runtime.cpu_containment import cap_torch_threads_from_env
from ciliascope.hashing import sha256_of_file
from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
    MODEL_MANIFEST_FILENAME,
    NNUNET_RESULTS_DIRNAME,
    NnUnetCiliumInferenceManifest,
)
from ciliascope.data.model_grid_geometry import ModelCaseGeometry
from ciliascope.inference.base_side_result import (
    BaseSideProvenance,
    BaseSideRunResult,
    PredictedBaseSide,
)
from ciliascope.inference.postprocess.base_endpoint_side import base_points_on_model_grid
from ciliascope.inference.postprocess.cilium_instances import (
    DEFAULT_INSTANCE_FILTERS,
    cilium_instances_from_binary,
)
from ciliascope.runtime.child_process_worker import cilium_profile_id_from_env
from ciliascope.runtime.nnunet_subprocess import interpreter_console_script
from ciliascope.io.yaml_files import read_yaml_document


class _SemanticPredictorSession(Protocol):
    """One initialized nnU-Net predictor reused for successive fields."""

    def predict(self, channel_stack: np.ndarray, pixel_size_um: float) -> np.ndarray: ...


PredictorSessionFactory = Callable[[], _SemanticPredictorSession]


@dataclass(frozen=True)
class BaseHeadPrediction:
    """Multi-head prediction: native ``(Y, X)`` semantic labels, preprocessed ``(Y',
    X')`` float32 base logits, and ``ModelCaseGeometry``.
    """

    semantic_labels: np.ndarray
    base_scores: np.ndarray
    geometry: ModelCaseGeometry


def _unwrapped_network(network):
    """The module behind a ``torch.compile`` or data-parallel wrapper."""

    module = network
    for attribute in ("_orig_mod", "module"):
        inner = getattr(module, attribute, None)
        if inner is not None:
            module = inner
    return module


def _request_one_interop_thread(torch_module) -> None:
    """Request 1 PyTorch inter-op thread for GPU prediction, ignoring ``RuntimeError``
    if the pool is already initialized.
    """

    try:
        torch_module.set_num_interop_threads(1)
    except RuntimeError:
        pass


def prepare_in_memory_nnunet_case(
    channel_stack: np.ndarray,
    pixel_size_um: float,
) -> tuple[np.ndarray, dict[str, object], tuple[int, int]]:
    """Build the in-memory ``(C, 1, Y, X)`` float32 case array, spacing dict, and ``(Y,
    X)`` shape matching ``NibabelIO.read_images``.

    Sets ``properties["spacing"] = [z_spacing, in_plane, in_plane]`` rounded through
    ``np.float32`` with ``z_spacing = pixel_size_um * Z_SPACING_RATIO`` (µm/px) to
    match NIfTI-1 header zooms bit-for-bit. Raises ``ValueError`` on non-positive
    ``pixel_size_um`` or invalid channel shapes.
    """
    from ciliascope.inference.runners.nnunet_predict_worker import channel_images_to_stage
    from ciliascope.io.formats.nnunet_nifti import Z_SPACING_RATIO

    px = require_positive_float(pixel_size_um, "pixel_size_um")
    channel_images, spatial_shape = channel_images_to_stage(channel_stack)
    raw_data = np.ascontiguousarray(
        np.stack(
            [np.asarray(plane, dtype=np.float32)[None, :, :] for plane in channel_images],
            axis=0,
        ),
        dtype=np.float32,
    )
    in_plane = float(np.float32(px))
    z_spacing = float(np.float32(px * Z_SPACING_RATIO))
    properties: dict[str, object] = {
        "spacing": [z_spacing, in_plane, in_plane],
    }
    return raw_data, properties, tuple(spatial_shape)


def _require_nibabel_reader(dataset_json: Mapping[str, object], plans_manager) -> None:
    """Refuse in-memory NibabelIO case preparation when the pack declares a different reader."""
    from nnunetv2.imageio.reader_writer_registry import (
        determine_reader_writer_from_dataset_json,
    )

    file_ending = str(dataset_json.get("file_ending", ".nii.gz"))
    selected_cls = determine_reader_writer_from_dataset_json(
        dict(dataset_json),
        f"case_0000{file_ending}",
        verbose=False,
    )
    if selected_cls.__name__ != "NibabelIO":
        raise ValueError(
            "in-memory nnU-Net case preparation requires NibabelIO, "
            f"got {selected_cls.__name__!r}"
        )
    plans_reader_cls = plans_manager.image_reader_writer_class
    if plans_reader_cls.__name__ != "NibabelIO":
        raise ValueError(
            "in-memory nnU-Net case preparation requires NibabelIO in plans, "
            f"got {plans_reader_cls.__name__!r}"
        )


def convert_nnunet_logits_to_2d_labels(
    seg_logits_c1yx,
    *,
    properties: Mapping[str, object],
    plans_manager,
    configuration_manager,
    dataset_json: Mapping[str, object],
    spatial_shape: tuple[int, int],
) -> np.ndarray:
    """Resample and argmax preprocessed ``(K, 1, Y', X')`` logits into native ``(Y, X)``
    int32 labels in memory.

    Mirrors ``NibabelIO`` export/reload without temporary NIfTI files. Raises
    ``ValueError`` if the resampled output is not ``(1, Y, X)`` matching
    ``spatial_shape``.
    """
    from nnunetv2.inference.export_prediction import (
        convert_predicted_logits_to_segmentation_with_correct_shape,
    )

    label_manager = plans_manager.get_label_manager(dataset_json)
    seg_3d = convert_predicted_logits_to_segmentation_with_correct_shape(
        seg_logits_c1yx,
        plans_manager,
        configuration_manager,
        label_manager,
        dict(properties),
        return_probabilities=False,
    )
    seg_arr = np.asarray(seg_3d)
    if seg_arr.ndim != 3 or seg_arr.shape[0] != 1:
        raise ValueError(
            "nnU-Net predictor expects a singleton-Z 3D label array (1, Y, X), "
            f"got shape {seg_arr.shape}"
        )
    labels = np.ascontiguousarray(seg_arr[0], dtype=np.int32)
    if labels.shape != spatial_shape:
        raise ValueError(
            "nnU-Net predictor expects a 2D label image matching the "
            f"input, got shape {labels.shape} for {spatial_shape}"
        )
    return labels


class NnUnetPredictorSession:
    """Reuse one predictor across fields with half-tile steps, Gaussian weighting and
    mirroring. Validate checkpoints before loading and keep multi-member base-head
    weights on the device.
    """

    def __init__(
        self,
        *,
        model_folder: Path,
        fold: str | Sequence[str],
        checkpoint_name: str,
        device: str,
        expected_package_version: str,
        extra_checkpoint_paths: Sequence[str | Path] = (),
    ) -> None:
        runtime = _resolve_installed_nnunet_runtime(
            expected_version=expected_package_version
        )

        import multiprocessing

        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        if isinstance(fold, str):
            folds = (fold,)
        else:
            folds = tuple(str(item) for item in fold)
        if not folds:
            raise ValueError("NnUnetPredictorSession requires at least one fold")

        if device == "cpu":
            # A contained CPU child keeps the thread counts its containment
            # spec allows; only an uncontained caller takes the
            # nnUNetv2_predict CPU default of one intra-op thread per core.
            if cap_torch_threads_from_env() is None:
                torch.set_num_threads(multiprocessing.cpu_count())
        elif device == "cuda":
            torch.set_num_threads(1)
            _request_one_interop_thread(torch)
        elif device != "mps":
            raise ValueError(
                f"nnU-Net device must be 'cpu', 'cuda', or 'mps'; got {device!r}"
            )

        # The nnUNetv2_predict defaults: 0.5 step size, Gaussian weighting,
        # TTA, on-device prediction when supported, and no progress bar.
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=torch.device(device),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        # The installed nnU-Net source and version checked before
        # initialization; the runner reports it as this predictor's runtime.
        self.runtime = runtime
        from ciliascope.training.nnunet.checkpoint_reading import (
            check_checkpoint_weights_only,
            load_checkpoint_weights_only,
        )
        from ciliascope.training.nnunet.trainer_discovery import trainer_discovery_in_process

        # Each fold's checkpoint is checked weights-only at the path nnU-Net's
        # full unpickler reads it from (see checkpoint_reading).
        for fold_name in folds:
            fold_dir = f"fold_{fold_name if fold_name == 'all' else int(fold_name)}"
            check_checkpoint_weights_only(Path(model_folder) / fold_dir / checkpoint_name)
        # The checkpoint names its trainer class, which may be one of
        # CiliaSCOPE's trainers rather than one of nnU-Net's.
        with trainer_discovery_in_process():
            predictor.initialize_from_trained_model_folder(
                str(model_folder),
                folds,
                checkpoint_name=checkpoint_name,
            )
        from ciliascope.training.nnunet.inference_mirroring import resolve_predictor_mirror_axes

        # A dihedral trainer's checkpoint that declares no axes is still read
        # over both, by nnU-Net's sliding window and the multi-head tiler alike.
        resolve_predictor_mirror_axes(predictor)
        for extra_path in extra_checkpoint_paths:
            ckpt_path = Path(extra_path)
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"ensemble checkpoint not found at {ckpt_path}"
                )
            # Read into memory, not mapped: the session keeps these weights,
            # and a mapping would hold the pack's file open for its lifetime.
            checkpoint = load_checkpoint_weights_only(ckpt_path, mmap=False)
            predictor.list_of_parameters.append(checkpoint["network_weights"])
        self._predictor = predictor
        self._nibabel_reader_checked = False
        self._resident_ensemble_weights = None
        # Move multi-head ensemble weights onto the run device once so
        # predict_with_base_head swaps deduplicated device tensors instead of
        # repeating host-to-device load_state_dict on every field.
        # initialize_from_trained_model_folder leaves the first member loaded.
        self._prepare_resident_ensemble_weights(active_index=0)

    def _prepare_resident_ensemble_weights(self, *, active_index: int | None = None):
        """Bind deduplicated on-device ``ResidentEnsembleWeights`` once for multi-member
        (>= 2) base-head ensembles.

        Updates ``predictor.list_of_parameters`` to reference the device tensors so
        host copies can be reclaimed while keeping ``predict()`` valid.
        """
        if self._resident_ensemble_weights is not None:
            return self._resident_ensemble_weights
        predictor = self._predictor
        network = getattr(predictor, "network", None)
        params = getattr(predictor, "list_of_parameters", None)
        if network is None or not params or len(params) < 2:
            return None
        import torch

        unwrapped = _unwrapped_network(network)
        if not (
            isinstance(unwrapped, torch.nn.Module)
            and hasattr(unwrapped, "base_head")
            and hasattr(unwrapped, "seg_only_forward")
        ):
            return None
        from ciliascope.training.nnunet.whole_image_forward import ResidentEnsembleWeights

        resident = ResidentEnsembleWeights.from_state_dicts(
            unwrapped,
            params,
            device=getattr(predictor, "device", None),
            active_index=active_index,
        )
        # Point list_of_parameters at the same deduplicated device tensors so
        # the CPU state_dicts can be reclaimed while keeping predict() valid.
        predictor.list_of_parameters = list(resident.state_dicts())
        self._resident_ensemble_weights = resident
        return resident

    def _stage(
        self, scratch: Path, channel_stack: np.ndarray, pixel_size_um: float
    ) -> tuple[list[Path], tuple[int, ...]]:
        """Write the field as nnU-Net's per-channel NIfTI case and check the reader."""

        from ciliascope.inference.runners.nnunet_predict_worker import (
            channel_images_to_stage,
            inspect_upstream_reader,
            require_reader_observation_matches_staged_image,
            stage_case_channel_niftis,
        )

        staged_input = scratch / "input"
        staged_input.mkdir()
        channel_images, spatial_shape = channel_images_to_stage(channel_stack)
        staged_paths = stage_case_channel_niftis(
            "case",
            channel_images,
            staged_input,
            float(pixel_size_um),
        )
        observation = inspect_upstream_reader(
            self._predictor.dataset_json,
            staged_paths[0],
        )
        require_reader_observation_matches_staged_image(
            observation=observation,
            image_shape=spatial_shape,
            pixel_size_um=float(pixel_size_um),
        )
        return [Path(path) for path in staged_paths], tuple(spatial_shape)

    def _prepare_in_memory_case(
        self, channel_stack: np.ndarray, pixel_size_um: float
    ) -> tuple[np.ndarray, dict[str, object], tuple[int, int]]:
        """Validate NibabelIO convention and build the in-memory case array and properties."""
        if not self._nibabel_reader_checked:
            # The pack's reader cannot change while this predictor lives; check it once.
            _require_nibabel_reader(self._predictor.dataset_json, self._predictor.plans_manager)
            self._nibabel_reader_checked = True
        return prepare_in_memory_nnunet_case(channel_stack, pixel_size_um)

    def _hold_network_in(self, dtype) -> None:
        """Cast floating-point network weights to ``dtype`` if needed and invalidate
        resident ensemble tracking.
        """
        import torch

        network = _unwrapped_network(getattr(self._predictor, "network", None))
        if not isinstance(network, torch.nn.Module):
            return
        parameter = next(
            (p for p in network.parameters() if p.is_floating_point()), None
        )
        if parameter is None or parameter.dtype == dtype:
            return
        network.to(dtype)
        if self._resident_ensemble_weights is not None:
            self._resident_ensemble_weights.invalidate()

    def _before_nnunet_member_loop(self) -> None:
        """Restore float32 weights and invalidate resident ensemble tracking before
        nnU-Net's own member loop overwrites weights.
        """
        import torch

        self._hold_network_in(torch.float32)
        if self._resident_ensemble_weights is not None:
            self._resident_ensemble_weights.invalidate()

    def segment_preprocessed_case(
        self, channel_stack: np.ndarray, pixel_size_um: float
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Preprocess (C, Y, X) planes at the supplied µm/px in memory. Return native
        (Y, X) int32 labels, preprocessed data and properties.
        """

        import torch

        predictor = self._predictor
        plans_manager = predictor.plans_manager
        configuration_manager = predictor.configuration_manager
        raw_data, raw_properties, spatial_shape = self._prepare_in_memory_case(
            channel_stack, pixel_size_um
        )
        preprocessor = configuration_manager.preprocessor_class(verbose=False)
        data, _seg, properties = preprocessor.run_case_npy(
            raw_data,
            None,
            raw_properties,
            plans_manager,
            configuration_manager,
            predictor.dataset_json,
        )
        del raw_data
        self._before_nnunet_member_loop()
        logits = predictor.predict_logits_from_preprocessed_data(
            torch.from_numpy(data)
        ).cpu()
        labels = convert_nnunet_logits_to_2d_labels(
            logits,
            properties=properties,
            plans_manager=plans_manager,
            configuration_manager=configuration_manager,
            dataset_json=predictor.dataset_json,
            spatial_shape=spatial_shape,
        )
        del logits
        return labels, data, properties

    def predict_with_base_head(
        self, channel_stack: np.ndarray, pixel_size_um: float
    ) -> BaseHeadPrediction:
        """Segment ``(C, Y, X)`` planes at ``pixel_size_um`` (µm/px) and read the base
        head in one tiled mirrored pass.

        Runs ``predict_multihead_ensemble`` on the preprocessed grid (float16 on
        MPS), converts segmentation logits to native ``(Y, X)`` int32 labels, and
        returns ``BaseHeadPrediction``. Raises ``ValueError`` if the network has no
        base head.
        """

        import torch

        from ciliascope.training.nnunet.inference_mirroring import predictor_mirror_axes
        from ciliascope.training.nnunet.whole_image_forward import (
            DEFAULT_TILE_SIZE,
            multihead_network_dtype,
            predict_multihead_ensemble,
        )

        predictor = self._predictor
        network = _unwrapped_network(predictor.network)
        if not (hasattr(network, "base_head") and hasattr(network, "seg_only_forward")):
            raise ValueError(
                "the model pack lists the base head as supervised, but the trained "
                f"network ({type(network).__name__}) has no base head to read"
            )
        plans_manager = predictor.plans_manager
        configuration_manager = predictor.configuration_manager
        patch_size = tuple(int(v) for v in getattr(configuration_manager, "patch_size", DEFAULT_TILE_SIZE))
        tile_size = (patch_size[-2], patch_size[-1]) if len(patch_size) >= 2 else DEFAULT_TILE_SIZE
        mirror_axes = predictor_mirror_axes(predictor)
        raw_data, raw_properties, spatial_shape = self._prepare_in_memory_case(
            channel_stack, pixel_size_um
        )
        preprocessor = configuration_manager.preprocessor_class(verbose=False)
        data, _seg, properties = preprocessor.run_case_npy(
            raw_data,
            None,
            raw_properties,
            plans_manager,
            configuration_manager,
            predictor.dataset_json,
        )
        del raw_data
        image_chw = np.ascontiguousarray(data[:, 0])
        resident_weights = self._prepare_resident_ensemble_weights(active_index=None)
        member_params = list(getattr(predictor, "list_of_parameters", None) or ())
        # float16 on MPS; the resident banks keep the checkpoint's weights, so
        # each swap rounds them as a cast of the checkpoint would.
        self._hold_network_in(multihead_network_dtype(getattr(predictor, "device", None)))
        network.seg_only_forward = False
        try:
            planes = predict_multihead_ensemble(
                network,
                image_chw,
                # A single member is already the network's weights: nnU-Net
                # loads it at initialization and its own loop reloads only it.
                state_dicts=(
                    None
                    if resident_weights is not None or len(member_params) < 2
                    else member_params
                ),
                resident_weights=resident_weights,
                tile_size=tile_size,
                step_size=float(getattr(predictor, "tile_step_size", 0.5)),
                use_gaussian=bool(getattr(predictor, "use_gaussian", True)),
                mirror_axes=mirror_axes,
                device=getattr(predictor, "device", None),
            )
        finally:
            network.seg_only_forward = True
        seg_logits_3d = torch.from_numpy(
            np.ascontiguousarray(planes["seg_logits"][:, None, :, :], dtype=np.float32)
        )
        labels = convert_nnunet_logits_to_2d_labels(
            seg_logits_3d,
            properties=properties,
            plans_manager=plans_manager,
            configuration_manager=configuration_manager,
            dataset_json=predictor.dataset_json,
            spatial_shape=spatial_shape,
        )
        del seg_logits_3d
        geometry = ModelCaseGeometry(
            properties=dict(properties),
            transpose_forward=tuple(int(axis) for axis in plans_manager.transpose_forward),
            target_spatial_shape=tuple(int(value) for value in data.shape[1:]),
            target_spacing=tuple(float(value) for value in configuration_manager.spacing),
            resampling_fn_seg=configuration_manager.resampling_fn_seg,
        )
        return BaseHeadPrediction(
            semantic_labels=labels,
            base_scores=np.asarray(planes["base_pred"], dtype=np.float32),
            geometry=geometry,
        )

    def predict(self, channel_stack: np.ndarray, pixel_size_um: float) -> np.ndarray:
        """Stage ``(C, Y, X)`` planes at ``pixel_size_um`` (µm/px) as NIfTIs, verify the
        upstream reader, and run ``predict_from_files_sequential``.

        Returns native ``(Y, X)`` semantic labels. Raises ``ValueError`` if the
        output is not 2-D with the input shape.
        """
        from ciliascope.inference.runners.nnunet_predict_worker import read_case_output

        with tempfile.TemporaryDirectory(
            prefix="ciliascope-nnunet-cilium-warm-"
        ) as scratch_dir:
            scratch = Path(scratch_dir)
            staged_paths, spatial_shape = self._stage(scratch, channel_stack, pixel_size_um)
            staged_input = staged_paths[0].parent
            output_dir = scratch / "output"
            output_dir.mkdir()
            # Zero-worker nnUNetv2_predict dispatches to this sequential
            # method. Calling it on the retained predictor preserves that
            # preprocessing/export path while avoiding another weight load.
            self._before_nnunet_member_loop()
            self._predictor.predict_from_files_sequential(
                str(staged_input),
                str(output_dir),
                save_probabilities=False,
                overwrite=True,
                folder_with_segs_from_prev_stage=None,
            )
            labels = read_case_output(output_dir, "case")
            if labels.ndim != 2 or labels.shape != spatial_shape:
                raise ValueError(
                    "nnU-Net predictor expects a 2D label image matching the "
                    f"input, got shape {labels.shape} for {spatial_shape}"
                )
            return np.asarray(labels)


class NnUnetCiliumRunner:
    """Run a packaged nnU-Net v2 cilium model (2-channel, 3-slot, or 3-channel
    nucleus-prior). Lazily creates and retains one predictor after one-time
    checkpoint SHA-256 and ``dataset.json`` channel-order verification. Blank
    ``device`` defaults to ``"cpu"``. It raises ``ValueError`` if ``ensemble_folds``
    is passed empty.
    """

    def __init__(
        self,
        *,
        model_dir: str | Path,
        manifest: NnUnetCiliumInferenceManifest,
        device: str = "cpu",
        semantic_predictor: Callable[[np.ndarray, np.ndarray, float], np.ndarray]
        | None = None,
        predictor_session_factory: PredictorSessionFactory | None = None,
        ensemble_folds: Sequence[str] | None = None,
        ensemble_checkpoint_paths: Sequence[str | Path] | None = None,
        nucleus_runner: Callable[[np.ndarray, float], np.ndarray] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self._manifest = manifest
        self._device = str(device).strip() or "cpu"
        self._model_folder = manifest.model_folder_in(self.model_dir)
        self._checkpoint_path = (
            self._model_folder / f"fold_{manifest.fold}" / manifest.checkpoint_name
        )
        self._ensemble_folds: tuple[str, ...] = (
            tuple(str(f) for f in ensemble_folds)
            if ensemble_folds is not None
            else (str(manifest.fold),)
        )
        if not self._ensemble_folds:
            raise ValueError("ensemble_folds must be non-empty when provided")
        self._manifest_ensemble_members: tuple[tuple[Path, str], ...] = tuple(
            (self.model_dir / member.path, member.sha256)
            for member in manifest.ensemble_checkpoints
        )
        explicit_extra = (
            tuple(Path(p) for p in ensemble_checkpoint_paths)
            if ensemble_checkpoint_paths is not None
            else ()
        )
        self._ensemble_checkpoint_paths: tuple[Path, ...] = (
            tuple(path for path, _ in self._manifest_ensemble_members) + explicit_extra
        )
        self._nucleus_runner = nucleus_runner
        # Injection seam for the semantic-mask step. Default (None) uses one
        # initialized nnU-Net predictor for the lifetime of this supervised
        # inference child; a test supplies a stub semantic mask to exercise the
        # channel checks and shared post-processing without the nnU-Net runtime.
        self._semantic_predictor = semantic_predictor
        self._predictor_session_factory = predictor_session_factory
        self._predictor_session: _SemanticPredictorSession | None = None
        self._artifact_identity_verified = False

    @classmethod
    def from_pack(
        cls,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        semantic_predictor: Callable[[np.ndarray, np.ndarray, float], np.ndarray]
        | None = None,
        predictor_session_factory: PredictorSessionFactory | None = None,
        ensemble_folds: Sequence[str] | None = None,
        ensemble_checkpoint_paths: Sequence[str | Path] | None = None,
        nucleus_runner: Callable[[np.ndarray, float], np.ndarray] | None = None,
    ) -> NnUnetCiliumRunner:
        """Read ``model_manifest.yaml`` in ``model_dir`` and build an
        ``NnUnetCiliumRunner`` with the given options.
        """
        model_dir = Path(model_dir)
        manifest = NnUnetCiliumInferenceManifest.read_yaml(
            model_dir / MODEL_MANIFEST_FILENAME
        )
        return cls(
            model_dir=model_dir,
            manifest=manifest,
            device=device,
            semantic_predictor=semantic_predictor,
            predictor_session_factory=predictor_session_factory,
            ensemble_folds=ensemble_folds,
            ensemble_checkpoint_paths=ensemble_checkpoint_paths,
            nucleus_runner=nucleus_runner,
        )

    @property
    def source_model_id(self) -> str:
        """The selected cilium profile id from the child environment, else the pack's dataset id."""
        env_id = cilium_profile_id_from_env()
        if env_id:
            return env_id
        return self._manifest.dataset_id

    @property
    def device_label(self) -> str:
        return self._device

    @property
    def inference_runtime(self) -> dict[str, str] | None:
        """Return installed ``nnunetv2`` version and source/executable SHA-256 digests
        once loaded, or ``None``.
        """

        runtime = getattr(self._predictor_session, "runtime", None)
        if not isinstance(runtime, _InstalledNnUnetRuntime):
            return None
        return {
            "nnunet_package_version": runtime.package_version,
            "nnunet_source_tree_sha256": runtime.source_tree_sha256,
            "nnunet_predict_executable_sha256": runtime.executable_sha256,
        }

    def _verify_checkpoint_on_disk(self) -> None:
        """Verify the fold checkpoint and manifest ensemble checkpoints exist and match
        their recorded SHA-256 digests.
        """

        if not self._checkpoint_path.is_file():
            raise FileNotFoundError(
                f"nnU-Net cilium checkpoint not found at {self._checkpoint_path}; "
                "the model pack does not point at a trained fold"
            )
        actual = sha256_of_file(self._checkpoint_path)
        expected = self._manifest.checkpoint_sha256
        if actual != expected:
            raise ValueError(
                "nnU-Net cilium checkpoint SHA-256 mismatch for "
                f"{self._checkpoint_path}: expected {expected}, got {actual}"
            )
        manifest_sha_by_path = {
            path: expected_sha for path, expected_sha in self._manifest_ensemble_members
        }
        for extra_path in self._ensemble_checkpoint_paths:
            if not extra_path.is_file():
                raise FileNotFoundError(
                    f"nnU-Net ensemble checkpoint not found at {extra_path}"
                )
            expected_member_sha = manifest_sha_by_path.get(extra_path)
            if expected_member_sha is not None:
                actual_member_sha = sha256_of_file(extra_path)
                if actual_member_sha != expected_member_sha:
                    raise ValueError(
                        "nnU-Net ensemble checkpoint SHA-256 mismatch for "
                        f"{extra_path}: expected {expected_member_sha}, got {actual_member_sha}"
                    )

    def _verify_channel_identity_on_disk(self) -> None:
        """Verify ``dataset.json`` ``channel_names`` (``0..n-1``) match
        ``manifest.channel_order`` exactly.
        """

        dataset_json_path = self._model_folder / "dataset.json"
        if not dataset_json_path.is_file():
            raise FileNotFoundError(
                f"nnU-Net cilium dataset.json not found at {dataset_json_path}"
            )
        payload = read_yaml_document(dataset_json_path)
        if not isinstance(payload, Mapping):
            raise ValueError(f"nnU-Net dataset.json must be a mapping: {dataset_json_path}")
        channel_names = payload.get("channel_names")
        if not isinstance(channel_names, Mapping):
            raise ValueError("nnU-Net dataset.json must declare channel_names")
        declared = tuple(
            str(channel_names[str(index)])
            for index in range(len(channel_names))
            if str(index) in channel_names
        )
        if len(declared) != len(channel_names) or declared != self._manifest.channel_order:
            raise ValueError(
                "nnU-Net cilium channel order mismatch: the trained model declares "
                f"channel_names {declared!r}, but the manifest requests "
                f"{self._manifest.channel_order!r}"
            )

    def run(
        self,
        nucleus_channel: np.ndarray,
        cilium_channel: np.ndarray,
        secondary_cilium_channel: np.ndarray | None = None,
        *,
        pixel_size_um: float,
        cilium_role: str | None = None,
        min_max_diameter_um: float | None = None,
        min_aspect_ratio: float | None = None,
        min_object_area_um2: float | None = None,
        min_mean_intensity: float | None = None,
        nucleus_instances: np.ndarray | None = None,
        nucleus_instances_path: str | Path | None = None,
    ) -> np.ndarray | BaseSideRunResult:
        """Predict uint16 instances and, for supervised base heads, endpoints. Supply
        matching 2-D channels, calibration (µm/px), diameter (µm), aspect ratio and
        area (µm²) thresholds.

        For a single cilium stain in a three-slot model, cilium_role selects its slot
        and the other receives zeros. For a nucleus prior provide labels or a path,
        never both, or let the nucleus runner generate it.
        """

        pixel_size_um = require_positive_float(pixel_size_um, "pixel_size_um")
        if min_max_diameter_um is None:
            raise ValueError(
                "min_max_diameter_um is required; the Run section must supply the "
                "post-processing filter knobs"
            )
        min_max_diameter_um = require_non_negative_float(
            min_max_diameter_um, "min_max_diameter_um"
        )
        if min_aspect_ratio is None:
            raise ValueError("min_aspect_ratio is required; supply the filter knobs")
        min_aspect_ratio = require_non_negative_float(min_aspect_ratio, "min_aspect_ratio")
        if min_object_area_um2 is None:
            raise ValueError("min_object_area_um2 is required; supply the filter knobs")
        min_object_area_um2 = require_positive_float(min_object_area_um2, "min_object_area_um2")
        if min_mean_intensity is None:
            min_mean_intensity = 0.0
        min_mean_intensity = require_non_negative_float(min_mean_intensity, "min_mean_intensity")

        instance_filters = {
            "pixel_size_um": pixel_size_um,
            "min_max_diameter_um": min_max_diameter_um,
            "min_aspect_ratio": min_aspect_ratio,
            "min_object_area_um2": min_object_area_um2,
            "intensity_image": cilium_channel,
            "min_mean_intensity": min_mean_intensity,
        }
        if self._manifest.predicts_base_side:
            return self._run_with_base_side(
                nucleus_channel,
                cilium_channel,
                pixel_size_um=pixel_size_um,
                cilium_role=cilium_role,
                secondary_cilium_channel=secondary_cilium_channel,
                instance_filters=instance_filters,
                nucleus_instances=nucleus_instances,
                nucleus_instances_path=nucleus_instances_path,
            )
        foreground = self.predict_foreground(
            nucleus_channel,
            cilium_channel,
            pixel_size_um=pixel_size_um,
            cilium_role=cilium_role,
            secondary_cilium_channel=secondary_cilium_channel,
            nucleus_instances=nucleus_instances,
            nucleus_instances_path=nucleus_instances_path,
        )
        return cilium_instances_from_binary(foreground, **instance_filters)

    def _run_with_base_side(
        self,
        nucleus_channel: np.ndarray,
        cilium_channel: np.ndarray,
        *,
        pixel_size_um: float,
        cilium_role: str | None = None,
        secondary_cilium_channel: np.ndarray | None = None,
        instance_filters: Mapping[str, object],
        nucleus_instances: np.ndarray | None = None,
        nucleus_instances_path: str | Path | None = None,
    ) -> BaseSideRunResult:
        """Segment the field and decide each kept cilium's base end."""

        nucleus_channel, cilium_channel, secondary_cilium_channel = self._checked_channels(
            nucleus_channel,
            cilium_channel,
            cilium_role=cilium_role,
            secondary_cilium_channel=secondary_cilium_channel,
        )
        self._verify_artifact_identity_once()
        if self._semantic_predictor is not None:
            raise ValueError(
                "a pack with a supervised base head needs a predictor session that "
                "reads the base head; a semantic-mask predictor cannot"
            )
        prior_plane = self._resolve_nucleus_prior_plane(
            nucleus_channel=nucleus_channel,
            pixel_size_um=pixel_size_um,
            nucleus_instances=nucleus_instances,
            nucleus_instances_path=nucleus_instances_path,
        )
        stack = self._ordered_channel_stack(
            nucleus_channel,
            cilium_channel,
            cilium_role=cilium_role,
            secondary_cilium_channel=secondary_cilium_channel,
            prior_plane=prior_plane,
        )
        session = self._get_predictor_session()
        predict_with_base_head = getattr(session, "predict_with_base_head", None)
        if predict_with_base_head is None:
            raise ValueError(
                "the predictor session cannot read a base head, but the model pack "
                "lists the base head as supervised"
            )
        prediction = predict_with_base_head(stack, pixel_size_um)
        semantic = np.asarray(prediction.semantic_labels)
        if semantic.shape != nucleus_channel.shape:
            raise ValueError(
                f"semantic prediction shape {semantic.shape} does not match the "
                f"input {nucleus_channel.shape}"
            )
        foreground = np.ascontiguousarray(
            semantic == int(self._manifest.cilium_label), dtype=bool
        )
        instances = cilium_instances_from_binary(foreground, **instance_filters)
        auxiliary_heads = self._manifest.auxiliary_heads
        if auxiliary_heads is None or not auxiliary_heads.base_target_representation:
            raise ValueError(
                "the pack's manifest names no supervised base head with a base target "
                "representation, so its base head cannot be read; a base-side run "
                "needs auxiliary_heads.base_target_representation in the manifest"
            )
        base_side = PredictedBaseSide(
            base_coordinates=base_points_on_model_grid(
                instances, prediction.base_scores, prediction.geometry
            ),
            provenance=BaseSideProvenance(
                recipe_id=NNUNET_AUX_ENDPOINT_SIDE_RECIPE_ID,
                base_target_representation=auxiliary_heads.base_target_representation,
                supervised_heads=tuple(sorted(auxiliary_heads.supervised)),
                checkpoint_sha256=self._manifest.checkpoint_sha256,
            ),
        )
        return BaseSideRunResult(cilium_instances=instances, base_side=base_side)

    def predict_foreground(
        self,
        nucleus_channel: np.ndarray,
        cilium_channel: np.ndarray,
        secondary_cilium_channel: np.ndarray | None = None,
        *,
        pixel_size_um: float,
        cilium_role: str | None = None,
        nucleus_instances: np.ndarray | None = None,
        nucleus_instances_path: str | Path | None = None,
    ) -> np.ndarray:
        """Return the unfiltered boolean ``(Y, X)`` mask where semantic prediction
        equals ``manifest.cilium_label``.

        Applies the same channel, prior, and artifact checks as ``run()`` without
        instance filtering.
        """

        pixel_size_um = require_positive_float(pixel_size_um, "pixel_size_um")
        nucleus_channel, cilium_channel, secondary_cilium_channel = self._checked_channels(
            nucleus_channel,
            cilium_channel,
            cilium_role=cilium_role,
            secondary_cilium_channel=secondary_cilium_channel,
        )
        self._verify_artifact_identity_once()

        semantic = self._predict_semantic(
            nucleus_channel=nucleus_channel,
            cilium_channel=cilium_channel,
            pixel_size_um=pixel_size_um,
            cilium_role=cilium_role,
            secondary_cilium_channel=secondary_cilium_channel,
            nucleus_instances=nucleus_instances,
            nucleus_instances_path=nucleus_instances_path,
        )
        return np.ascontiguousarray(np.asarray(semantic) == int(self._manifest.cilium_label), dtype=bool)

    def _checked_channels(
        self,
        nucleus_channel: np.ndarray,
        cilium_channel: np.ndarray,
        *,
        cilium_role: str | None = None,
        secondary_cilium_channel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Validate 2-D channel planes and check compatibility with the pack's declared slots."""

        nucleus_channel = np.asarray(nucleus_channel)
        cilium_channel = np.asarray(cilium_channel)
        if nucleus_channel.ndim != 2 or cilium_channel.ndim != 2:
            raise ValueError(
                "NnUnetCiliumRunner expects 2-D channels; got shapes "
                f"{nucleus_channel.shape} and {cilium_channel.shape}"
            )
        if nucleus_channel.shape != cilium_channel.shape:
            raise ValueError(
                "nucleus and cilium channel shapes must match: "
                f"{nucleus_channel.shape} vs {cilium_channel.shape}"
            )
        secondary_role = self._manifest.secondary_cilium_role
        expected_slots = (
            2
            + (1 if secondary_role is not None else 0)
            + (1 if self._manifest.requires_nucleus_prior else 0)
        )
        if len(self._manifest.channel_order) != expected_slots:
            raise ValueError(
                f"NnUnetCiliumRunner expects {expected_slots} channels for this pack; "
                f"this pack declares channel_order {self._manifest.channel_order!r}"
            )
        active_role = self._manifest.cilium_role if cilium_role is None else str(cilium_role)
        allowed_roles = (
            (self._manifest.cilium_role,)
            if secondary_role is None
            else (self._manifest.cilium_role, secondary_role)
        )
        if active_role not in allowed_roles:
            raise ValueError(
                f"cilium_role {active_role!r} is not supported by this pack; "
                f"supported cilium roles: {allowed_roles!r}"
            )
        if secondary_cilium_channel is not None:
            if secondary_role is None:
                raise ValueError(
                    "this pack declares no secondary_cilium_role and cannot accept "
                    "secondary_cilium_channel"
                )
            if active_role != self._manifest.cilium_role:
                raise ValueError(
                    "secondary_cilium_channel requires the primary cilium channel to carry "
                    f"{self._manifest.cilium_role!r}, got cilium_role={active_role!r}"
                )
            secondary_cilium_channel = np.asarray(secondary_cilium_channel)
            if secondary_cilium_channel.ndim != 2:
                raise ValueError(
                    "NnUnetCiliumRunner expects a 2-D secondary cilium channel; got shape "
                    f"{secondary_cilium_channel.shape}"
                )
            if secondary_cilium_channel.shape != nucleus_channel.shape:
                raise ValueError(
                    "secondary cilium channel shape must match nucleus shape: "
                    f"{secondary_cilium_channel.shape} vs {nucleus_channel.shape}"
                )
        return nucleus_channel, cilium_channel, secondary_cilium_channel

    def _resolve_nucleus_prior_plane(
        self,
        *,
        nucleus_channel: np.ndarray,
        pixel_size_um: float,
        nucleus_instances: np.ndarray | None,
        nucleus_instances_path: str | Path | None,
    ) -> np.ndarray | None:
        """Build the derived nucleus-prior raster when this pack declares one."""

        prior_spec = self._manifest.nucleus_prior
        if prior_spec is None:
            return None
        if nucleus_instances is not None and nucleus_instances_path is not None:
            raise ValueError(
                "supply at most one of nucleus_instances or nucleus_instances_path"
            )
        if nucleus_instances_path is not None:
            mask_path = Path(nucleus_instances_path)
            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"nucleus_instances_path not found: {mask_path}"
                )
            if mask_path.suffix.lower() == ".npy":
                resolved_mask = np.asarray(np.load(str(mask_path)))
            else:
                import tifffile

                resolved_mask = np.asarray(tifffile.imread(str(mask_path)))
        elif nucleus_instances is not None:
            resolved_mask = np.asarray(nucleus_instances)
        elif self._nucleus_runner is not None:
            from ciliascope.inference.postprocess.nucleus_postprocess import (
                nucleus_labels_one_piece_each,
            )

            resolved_mask = nucleus_labels_one_piece_each(
                np.asarray(self._nucleus_runner(nucleus_channel, float(pixel_size_um)))
            ).labels
        else:
            raise ValueError(
                f"this 3-channel nnU-Net cilium pack requires a nucleus mask "
                f"(nucleus_instances / nucleus_instances_path) or a configured "
                f"nucleus_runner to build its {prior_spec.representation!r} prior channel"
            )
        if resolved_mask.ndim != 2 or resolved_mask.shape != nucleus_channel.shape:
            raise ValueError(
                "nucleus_instances must be a 2-D mask matching the input channels; "
                f"got shape {resolved_mask.shape} for {nucleus_channel.shape}"
            )
        from ciliascope.training.nucleus.prior import (
            DEFAULT_DECAY_SIGMA_UM,
            nucleus_prior_raster,
        )

        return nucleus_prior_raster(
            resolved_mask,
            representation=prior_spec.representation,  # type: ignore[arg-type]
            pixel_size_um=float(pixel_size_um),
            decay_sigma_um=(
                DEFAULT_DECAY_SIGMA_UM
                if prior_spec.decay_sigma_um is None
                else float(prior_spec.decay_sigma_um)
            ),
        )

    def _verify_artifact_identity_once(self) -> None:
        if not self._artifact_identity_verified:
            self._verify_checkpoint_on_disk()
            self._verify_channel_identity_on_disk()
            self._artifact_identity_verified = True

    def _ordered_channel_stack(
        self,
        nucleus_channel: np.ndarray,
        cilium_channel: np.ndarray,
        *,
        cilium_role: str | None = None,
        secondary_cilium_channel: np.ndarray | None = None,
        prior_plane: np.ndarray | None = None,
    ) -> np.ndarray:
        """Stack float32 input planes in ``manifest.channel_order``, zero-filling absent
        3-slot stains and inserting ``prior_plane``.
        """

        nucleus_f = np.asarray(nucleus_channel, dtype=np.float32)
        cilium_f = np.asarray(cilium_channel, dtype=np.float32)
        secondary_role = self._manifest.secondary_cilium_role
        if secondary_role is None:
            role_to_image: dict[str, np.ndarray] = {
                self._manifest.nucleus_role: nucleus_f,
                self._manifest.cilium_role: cilium_f,
            }
        else:
            active_role = self._manifest.cilium_role if cilium_role is None else str(cilium_role)
            absent = np.zeros(nucleus_f.shape, dtype=np.float32)
            if secondary_cilium_channel is not None:
                role_to_image = {
                    self._manifest.nucleus_role: nucleus_f,
                    self._manifest.cilium_role: cilium_f,
                    secondary_role: np.asarray(secondary_cilium_channel, dtype=np.float32),
                }
            elif active_role == self._manifest.cilium_role:
                role_to_image = {
                    self._manifest.nucleus_role: nucleus_f,
                    self._manifest.cilium_role: cilium_f,
                    secondary_role: absent,
                }
            else:
                role_to_image = {
                    self._manifest.nucleus_role: nucleus_f,
                    self._manifest.cilium_role: absent,
                    secondary_role: cilium_f,
                }
        if self._manifest.nucleus_prior is not None:
            if prior_plane is None:
                raise ValueError(
                    "a 3-channel nucleus-prior pack requires prior_plane before stacking"
                )
            role_to_image[self._manifest.nucleus_prior.channel_name] = np.asarray(
                prior_plane, dtype=np.float32
            )
        if set(self._manifest.channel_order) != set(role_to_image):
            raise ValueError(
                f"channel_order {self._manifest.channel_order!r} does not match the "
                f"runner's roles {sorted(role_to_image)}"
            )
        return np.stack(
            [role_to_image[role] for role in self._manifest.channel_order], axis=0
        )

    def _predict_semantic(
        self,
        *,
        nucleus_channel: np.ndarray,
        cilium_channel: np.ndarray,
        pixel_size_um: float,
        cilium_role: str | None = None,
        secondary_cilium_channel: np.ndarray | None = None,
        nucleus_instances: np.ndarray | None = None,
        nucleus_instances_path: str | Path | None = None,
    ) -> np.ndarray:
        if self._semantic_predictor is not None:
            if secondary_cilium_channel is not None or (
                cilium_role is not None and str(cilium_role) != self._manifest.cilium_role
            ):
                raise ValueError(
                    "injected semantic_predictor only accepts (nucleus, primary cilium, "
                    "pixel_size_um) and cannot route secondary_cilium_channel or alternate "
                    "cilium_role; inject a predictor_session_factory instead"
                )
            semantic = np.asarray(
                self._semantic_predictor(
                    nucleus_channel, cilium_channel, float(pixel_size_um)
                )
            )
            if semantic.shape != nucleus_channel.shape:
                raise ValueError(
                    "semantic predictor returned shape "
                    f"{semantic.shape}, expected {nucleus_channel.shape}"
                )
            return semantic
        prior_plane = self._resolve_nucleus_prior_plane(
            nucleus_channel=nucleus_channel,
            pixel_size_um=pixel_size_um,
            nucleus_instances=nucleus_instances,
            nucleus_instances_path=nucleus_instances_path,
        )
        stack = self._ordered_channel_stack(
            nucleus_channel,
            cilium_channel,
            cilium_role=cilium_role,
            secondary_cilium_channel=secondary_cilium_channel,
            prior_plane=prior_plane,
        )
        return np.asarray(self._get_predictor_session().predict(stack, pixel_size_um))

    def _get_predictor_session(self) -> _SemanticPredictorSession:
        if self._predictor_session is None:
            if self._predictor_session_factory is not None:
                self._predictor_session = self._predictor_session_factory()
            else:
                self._predictor_session = NnUnetPredictorSession(
                    model_folder=self._model_folder,
                    fold=self._ensemble_folds,
                    checkpoint_name=self._manifest.checkpoint_name,
                    device=self._device,
                    expected_package_version=self._manifest.nnunet_package_version,
                    extra_checkpoint_paths=self._ensemble_checkpoint_paths,
                )
        return self._predictor_session


@dataclass(frozen=True)
class _InstalledNnUnetRuntime:
    source_root: Path
    source_tree_sha256: str
    executable: str
    executable_sha256: str
    package_version: str


def nnunet_versions_match(installed: str, recorded: str) -> bool:
    """Compare PEP 440 public versions so CiliaSCOPE training builds
    (``2.8.0+ciliascope.<tree>``) match upstream releases.
    """
    return Version(installed).public == Version(recorded).public


def _resolve_installed_nnunet_runtime(
    *, expected_version: str
) -> _InstalledNnUnetRuntime:
    """Resolve installed ``nnunetv2`` version, source-tree SHA-256, and
    ``nnUNetv2_predict`` script SHA-256.

    Warns if the public version differs from ``expected_version``. Raises
    ``RuntimeError`` if ``nnunetv2`` or ``nnUNetv2_predict`` is missing.
    """

    import importlib.metadata
    import shutil

    try:
        import nnunetv2
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "nnU-Net cilium inference requires the 'nnunetv2' package; it is a "
            "base dependency of ciliascope, so a missing import means the "
            "environment is incomplete"
        ) from exc

    from ciliascope.code_identity import compute_source_tree_sha256

    installed_version = importlib.metadata.version("nnunetv2")
    if not nnunet_versions_match(installed_version, expected_version):
        warnings.warn(
            "installed nnU-Net version "
            f"{installed_version!r} differs from the version the packaged cilium "
            f"model was trained with ({expected_version!r}); predictions may "
            "differ from the recorded model",
            stacklevel=2,
        )
    package_dir = Path(nnunetv2.__file__).resolve().parent
    source_root = package_dir.parent
    source_tree_sha256 = compute_source_tree_sha256(package_dir)
    executable = "nnUNetv2_predict"
    interpreter_script = interpreter_console_script(executable)
    resolved = (
        str(interpreter_script)
        if interpreter_script is not None
        else shutil.which(executable)
    )
    if resolved is None:
        raise RuntimeError(
            f"nnU-Net executable {executable!r} was not installed beside "
            f"{sys.executable!r} and was not found on PATH; the base install "
            "must expose the nnunetv2 console scripts"
        )
    resolved_path = Path(resolved).resolve()
    executable_sha256 = sha256_of_file(resolved_path)
    return _InstalledNnUnetRuntime(
        source_root=source_root,
        source_tree_sha256=source_tree_sha256,
        executable=str(resolved_path),
        executable_sha256=executable_sha256,
        package_version=installed_version,
    )


def default_instance_filter_kwargs() -> dict[str, float]:
    """Return a fresh dict of the ``"filtered"`` ``DEFAULT_INSTANCE_FILTERS`` thresholds
    for ``NnUnetCiliumRunner.run``.
    """

    chosen = next(item for item in DEFAULT_INSTANCE_FILTERS if item.name == "filtered")
    return {
        "min_max_diameter_um": float(chosen.min_max_diameter_um),
        "min_aspect_ratio": float(chosen.min_aspect_ratio),
        "min_object_area_um2": float(chosen.min_object_area_um2),
        "min_mean_intensity": float(chosen.min_mean_intensity),
    }


__all__ = [
    "BaseHeadPrediction",
    "MODEL_MANIFEST_FILENAME",
    "NNUNET_CILIUM_RUNNER_ID",
    "NNUNET_RESULTS_DIRNAME",
    "NnUnetCiliumInferenceManifest",
    "NnUnetCiliumRunner",
    "convert_nnunet_logits_to_2d_labels",
    "default_instance_filter_kwargs",
    "prepare_in_memory_nnunet_case",
]
