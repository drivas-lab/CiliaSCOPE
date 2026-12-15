"""Run one model on held-out sample packages and score each image against its annotation.

``python -m ciliascope.training.evaluation.held_out_scoring --request REQUEST.yaml --result RESULT.yaml``

A cilium model is run as an installed nnU-Net cilium pack on each package's
nucleus and cilium planes, with the cilium runner's default instance filters
and the default cilium detection bounds. The same network foreground, split
into 8-connected components with no filter, is scored as well, and both are
scored for object matching and for mask overlap (Dice, clDice). A nucleus
model is Cellpose-SAM (the built-in ``cpsam`` weights or a fine-tuned
checkpoint) on the nuclear-stain plane, sized by Cellpose-SAM itself. Both
models of a comparison go through the same path with the same settings, which
the result records (:func:`prediction_settings`).

The model runs in a supervised child process, as every heavy prediction does,
so a stop or a stalled GPU ends the child and not the caller.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ciliascope.io.yaml_files import read_yaml_document, write_yaml
from ciliascope.training.evaluation.comparison import ImageScore, score_image

EXIT_OK = 0
EXIT_RUNTIME_FAILURE = 43
ROLES = ("cilium", "nucleus")
# The child writes one prediction per image; a single image takes seconds on a
# GPU and a few minutes on a slow CPU, so this long without a new file is a stall.
SILENCE_SECONDS = 900.0


@dataclass(frozen=True)
class ScoredModel:
    """The model to score: a cilium pack folder, or a nucleus checkpoint path or ``cpsam``.

    Attributes
    ----------
    role : str
        ``"cilium"`` or ``"nucleus"``.
    profile_id : str
        The model's profile identifier.
    location : str
        For a cilium model, the installed pack folder; for a nucleus model, a
        fine-tuned checkpoint path or ``cpsam`` for the built-in weights.

    Raises
    ------
    ValueError
        If ``role`` is not one of ``ROLES``.
    """

    role: str
    profile_id: str
    location: str

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {list(ROLES)}, got {self.role!r}")


def prediction_settings(role: str) -> dict[str, object]:
    """The post-processing both models of a comparison share, as recorded beside the scores.

    Parameters
    ----------
    role : str
        ``"cilium"``; any other value is treated as a nucleus model.

    Returns
    -------
    dict[str, object]
        For a cilium model: the runner name, the default instance-filter
        keyword arguments, the detection bounds (minimum and maximum length
        in micrometres and the length estimator) and how the unfiltered
        prediction is formed. For a nucleus model: the runner name and
        ``nucleus_diameter_px`` ``None`` (Cellpose-SAM sizes nuclei itself).
    """

    if role == "cilium":
        from ciliascope.contracts.cilium_detection_bounds import (
            LENGTH_ESTIMATOR_RAW_CHORD,
            CiliumLengthBounds,
        )
        from ciliascope.inference.runners.nnunet_cilium_runner import default_instance_filter_kwargs

        bounds = CiliumLengthBounds()
        return {"runner": "nnunet-cilium", "instance_filters": dict(default_instance_filter_kwargs()),
                "detection_bounds": {"minimum_length_um": float(bounds.minimum_length_um),
                                     "maximum_length_um": float(bounds.maximum_length_um),
                                     "length_estimator": LENGTH_ESTIMATOR_RAW_CHORD},
                "unfiltered": "8-connected components of the network foreground"}
    return {"runner": "cellpose-sam-cpsam", "nucleus_diameter_px": None}


@dataclass(frozen=True)
class ModelScores:
    """One model's scores on the held-out images, and for a cilium model the same images before filtering.

    Attributes
    ----------
    scores : tuple[ImageScore, ...]
        Scores of the filtered predictions, one per package.
    unfiltered : tuple[ImageScore, ...] | None
        Scores of the unfiltered cilium foreground; ``None`` for a nucleus
        model.
    """

    scores: tuple[ImageScore, ...]
    unfiltered: tuple[ImageScore, ...] | None

    def to_dict(self) -> dict[str, object]:
        return {"scores": [s.to_dict() for s in self.scores],
                "unfiltered_scores": None if self.unfiltered is None else [s.to_dict() for s in self.unfiltered]}

    @classmethod
    def from_dict(cls, payload) -> ModelScores:
        unfiltered = payload.get("unfiltered_scores")
        return cls(scores=tuple(ImageScore(**row) for row in payload["scores"]),
                   unfiltered=None if unfiltered is None else tuple(ImageScore(**row) for row in unfiltered))


def _predictor(model: ScoredModel, device: str):
    """``predict(payload, roles)`` returning the filtered prediction and the unfiltered one, or ``None``."""

    if model.role == "cilium":
        from ciliascope.benchmarking.metrics.cilium_instance_metrics import connected_component_instances
        from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
        from ciliascope.inference.postprocess.cilium_detection_bounds import bound_cilium_labels
        from ciliascope.inference.postprocess.cilium_instances import cilium_instances_from_binary
        from ciliascope.inference.runners.nnunet_cilium_runner import (
            NnUnetCiliumRunner,
            default_instance_filter_kwargs,
        )

        runner = NnUnetCiliumRunner.from_pack(model.location, device=device)
        filters = default_instance_filter_kwargs()

        def predict(payload, roles):
            channels = payload.package.channels
            nucleus = payload.image[channels.for_marker(roles["nucleus"])[0].index]
            cilium = payload.image[channels.for_marker(roles["cilium"])[0].index]
            pixel_size_um = payload.package.pixel_size_um
            foreground = runner.predict_foreground(nucleus, cilium, pixel_size_um=pixel_size_um)
            instances = cilium_instances_from_binary(foreground, pixel_size_um=pixel_size_um,
                                                     intensity_image=cilium, **filters)
            # The detection bounds every cilium run passes through, so the
            # filtered score counts the objects a user's run keeps.
            filtered, _report = bound_cilium_labels(instances, pixel_size_um=pixel_size_um,
                                                    bounds=CiliumLengthBounds())
            return filtered, connected_component_instances(foreground)

        return predict

    import torch

    from ciliascope.datasets.cpsam_nucleus_export import dapi_channel_index
    from ciliascope.inference.runners.cellpose_sam_core import cellpose_sam_predict_headless

    torch_device = torch.device(device)

    def predict(payload, roles):
        plane = payload.image[dapi_channel_index(payload.package, roles["nucleus"])]
        return cellpose_sam_predict_headless(plane, model_id=model.location,
                                             pixel_size_um=payload.package.pixel_size_um,
                                             device=torch_device), None

    return predict


def _annotation(payload, role: str) -> np.ndarray:
    if role == "cilium":
        from ciliascope.datasets.target_views import annotated_cilium_instances

        return annotated_cilium_instances(payload)
    return np.asarray(payload.companion_masks["nucleus"])


def score_held_out(
    model: ScoredModel,
    packages: Sequence[tuple[Path, Mapping[str, str]]],
    *,
    device: str,
    predictions_dir: Path,
) -> ModelScores:
    """Score in package order and save calibrated int32 OME-TIFF predictions by image
    key. Keep unfiltered cilium components under unfiltered/. Reject duplicate keys
    within the run but overwrite matching output files.
    """

    from ciliascope.io.formats.ome_tiff import write_ome_tiff
    from ciliascope.io.package.reader import load_sample_payload
    from ciliascope.io.package.image_key import image_key_of

    predict = _predictor(model, device)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    mask_scored = model.role == "cilium"
    scores, unfiltered_scores = [], []
    seen_images: set[str] = set()
    for package_dir, roles in packages:
        payload = load_sample_payload(package_dir)
        sample_id = payload.package.sample_id
        image_key = image_key_of(payload.image)
        if image_key in seen_images:
            raise ValueError(f"several held-out packages hold the same image {image_key}")
        seen_images.add(image_key)
        filtered, unfiltered = predict(payload, dict(roles))
        pixel_size_um = payload.package.pixel_size_um
        annotated = _annotation(payload, model.role)
        mask_pixel_size = pixel_size_um if mask_scored else None
        for predicted, folder, into in ((filtered, predictions_dir, scores),
                                        (unfiltered, predictions_dir / "unfiltered", unfiltered_scores)):
            if predicted is None:
                continue
            predicted = np.asarray(predicted).astype(np.int32, copy=False)
            folder.mkdir(parents=True, exist_ok=True)
            write_ome_tiff(folder / f"{image_key}.ome.tif", predicted, pixel_size_um=pixel_size_um)
            into.append(score_image(sample_id, predicted, annotated, mask_pixel_size_um=mask_pixel_size, image_key=image_key))
    return ModelScores(scores=tuple(scores), unfiltered=tuple(unfiltered_scores) if mask_scored else None)


def run_scoring_child(
    model: ScoredModel,
    packages: Sequence[tuple[Path, Mapping[str, str]]],
    *,
    device: str,
    work_dir: Path,
    cancel: threading.Event | None = None,
) -> ModelScores:
    """Score in a supervised child, replacing request.yaml and result.yaml in work_dir.
    Cancellation, a failed exit, prolonged file inactivity or the overall timeout
    raise SupervisedInferenceError.
    """

    from ciliascope.runtime.child_env import child_env_with_current_source_root
    from ciliascope.runtime.process import run_supervised_process
    from ciliascope.runtime.runtime_safety import MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS
    from ciliascope.training.jobs.supervision import WorkTreeActivity

    work_dir.mkdir(parents=True, exist_ok=True)
    request_path = work_dir / "request.yaml"
    result_path = work_dir / "result.yaml"
    predictions_dir = work_dir / "predictions"
    write_yaml(request_path, {
        "model": {"role": model.role, "profile_id": model.profile_id, "location": model.location},
        "packages": [{"path": str(path), "channel_roles": dict(roles)} for path, roles in packages],
        "device": device,
        "predictions_dir": str(predictions_dir),
    })
    run_supervised_process(
        [sys.executable, "-m", "ciliascope.training.evaluation.held_out_scoring",
         "--request", str(request_path), "--result", str(result_path)],
        timeout_seconds=SILENCE_SECONDS,
        log_root=work_dir / "supervision",
        run_name=f"held-out-{model.role}",
        env=child_env_with_current_source_root(os.environ.copy()),
        cancel_event=cancel,
        activity_probe=WorkTreeActivity([work_dir]),
        # Scoring many images outlasts one silence budget; the child's own watchdog runs to the
        # longest a training child accepts, and the budget alone stops scoring that goes quiet.
        max_total_seconds=MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS,
    )
    return ModelScores.from_dict(read_yaml_document(result_path))


def _mark_child_context() -> None:
    from ciliascope.runtime.child_process_worker import apply_containment_from_env
    from ciliascope.runtime.runtime_safety import (
        mark_supervised_training_child_context,
        require_supervised_runtime_context,
    )

    record = apply_containment_from_env()
    if record is not None and record.get("verified") is False:
        raise RuntimeError("the held-out scoring could not verify its CPU containment")
    mark_supervised_training_child_context(record)
    require_supervised_runtime_context("held-out scoring", cpu_containment_required=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ciliascope.training.evaluation.held_out_scoring")
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _mark_child_context()
        request = read_yaml_document(args.request)
        model = ScoredModel(**request["model"])
        scores = score_held_out(
            model,
            [(Path(entry["path"]), dict(entry["channel_roles"])) for entry in request["packages"]],
            device=request["device"],
            predictions_dir=Path(request["predictions_dir"]),
        )
        write_yaml(args.result, {**scores.to_dict(), "settings": prediction_settings(model.role)})
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stderr)
        return EXIT_RUNTIME_FAILURE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
