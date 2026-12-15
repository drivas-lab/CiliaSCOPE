"""Supervised child that exports nucleus training images and fine-tunes Cellpose-SAM on them.

``python -m ciliascope.training.nucleus.finetune_worker --request REQUEST.yaml --result RESULT.yaml``

The request names the packages, each one's nuclear-stain marker, the base
checkpoint and its digest, the number of epochs, the ``min_train_masks``
threshold, the seed and the output folder. The worker writes the stage it
enters to the phase file, exports the training images with the nucleus export,
fine-tunes on every exported image with no validation split, and writes the
result: the checkpoint and its digest, the images Cellpose drops, the export
manifest and the fine-tune provenance without its RNG state. It exits 0 on
success and 43 (``EXIT_RUNTIME_FAILURE``) on any failure, with the traceback
on standard error.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml_document, write_yaml

EXIT_OK = 0
EXIT_RUNTIME_FAILURE = 43


def _phase(path: Path, phase: str) -> None:
    write_yaml(path, {"phase": phase, "started": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def run_request(request: dict) -> dict:
    """Export packages and fine-tune Cellpose-SAM on GPU with all cases and no
    validation split. Override only the epoch count in the default recipe. Record
    phase times and return checkpoint identity, exclusions and provenance without RNG
    state.
    """
    from ciliascope.datasets.cpsam_nucleus_export import export_cpsam_nucleus_dataset
    from ciliascope.training.nucleus.cellpose_finetune import (
        DEFAULT_FINETUNE_RECIPE,
        FineTuneRecipe,
        finetune_cpsam_nucleus,
    )

    output_dir = Path(request["output_dir"])
    phase_path = Path(request["phase_path"])
    _phase(phase_path, "export")
    dataset = export_cpsam_nucleus_dataset(
        [Path(path) for path in request["package_dirs"]],
        output_dir / "cpsam_export",
        dataset_id="training-run",
        default_microscope=request.get("default_microscope"),
        default_microscope_source=request.get("default_microscope_source"),
        group_field=None,
        nucleus_marker_by_case=dict(request["nucleus_marker_by_case"]),
    )
    recipe = FineTuneRecipe(
        learning_rate=DEFAULT_FINETUNE_RECIPE.learning_rate,
        weight_decay=DEFAULT_FINETUNE_RECIPE.weight_decay,
        n_epochs=int(request["epochs"]),
        batch_size=DEFAULT_FINETUNE_RECIPE.batch_size,
    )
    _phase(phase_path, "train")
    train_dir = output_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    result = finetune_cpsam_nucleus(
        dataset.manifest_path,
        train_case_ids=[sample.case_id for sample in dataset.samples],
        val_case_ids=(),
        output_dir=train_dir,
        seed=int(request["seed"]),
        recipe=recipe,
        training_commit_sha=request.get("training_commit_sha"),
        use_gpu=True,
        model_name=request["model_name"],
        base_checkpoint=request["base_checkpoint"],
        base_checkpoint_sha256=request["base_checkpoint_sha256"],
        min_train_masks=int(request["min_train_masks"]),
    )
    provenance = asdict(result.provenance)
    provenance["recipe"] = asdict(result.provenance.recipe)
    provenance.pop("rng_state", None)
    return {
        "checkpoint_path": str(result.checkpoint_path),
        "checkpoint_sha256": sha256_of_file(result.checkpoint_path),
        "dropped_sample_ids": [s.sample_id for s in dataset.samples if s.case_id in result.dropped_case_ids],
        "dropped_image_keys": list(result.dropped_case_ids),
        "export_manifest": str(dataset.manifest_path),
        "samples": [
            {"sample_id": s.sample_id, "image_key": s.image_key, "nucleus_marker": s.nucleus_marker, "plane_sha256": s.plane_sha256,
             "n_nuclei": s.n_nuclei, "pixel_size_um": s.pixel_size_um}
            for s in dataset.samples
        ],
        "provenance": provenance,
    }


def _mark_child_context() -> None:
    from ciliascope.runtime.child_process_worker import apply_containment_from_env
    from ciliascope.runtime.runtime_safety import (
        mark_supervised_training_child_context,
        require_supervised_runtime_context,
    )

    record = apply_containment_from_env()
    if record is not None and record.get("verified") is False:
        raise RuntimeError("the nucleus fine-tune could not verify its CPU containment")
    mark_supervised_training_child_context(record)
    require_supervised_runtime_context("Cellpose-SAM nucleus fine-tune", cpu_containment_required=False)


def main(argv: list[str] | None = None) -> int:
    """Run one request file and write its result file; return the exit code.

    The process first applies and checks the CPU containment its supervisor
    set in the environment and refuses to run when the containment record
    says it could not be verified. Returns ``EXIT_OK`` or, on any exception,
    ``EXIT_RUNTIME_FAILURE`` after printing the traceback to standard error.
    """
    parser = argparse.ArgumentParser(prog="python -m ciliascope.training.nucleus.finetune_worker")
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _mark_child_context()
        request = read_yaml_document(args.request)
        write_yaml(args.result, run_request(dict(request)))
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stderr)
        return EXIT_RUNTIME_FAILURE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
