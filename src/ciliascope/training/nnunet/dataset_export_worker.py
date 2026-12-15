"""Supervised child entry point verifying parent supervision proof and CPU containment
before running :func:`export_split_to_nnunet_dataset` and writing its YAML result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from ciliascope.io.atomic import atomic_write_text

EXIT_OK = 0
EXIT_RUNTIME_FAILURE = 43


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, verify supervision/containment, export the requested split
    folds (and optional held-out cases) via :func:`export_split_to_nnunet_dataset`,
    and atomically write ``--result-yaml``. Returns ``EXIT_OK`` (0) on success or
    ``EXIT_RUNTIME_FAILURE`` (43) on post-parse exceptions (printed to stderr).
    ``argparse`` errors raise ``SystemExit``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-manifest", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--result-yaml", required=True, type=Path)
    parser.add_argument("--fold-assignment", action="append", required=True)
    parser.add_argument(
        "--allow-mixed-spacing",
        action="store_true",
        help=(
            "write each case's own pixel size instead of requiring one uniform "
            "spacing, so nnU-Net's planner resamples a mixed-spacing corpus"
        ),
    )
    parser.add_argument(
        "--derived-plane",
        action="append",
        default=[],
        metavar="MARKER=PRIOR_DIR",
        help=(
            "append a computed input plane MARKER read from PRIOR_DIR/"
            "{sample_id}.zarr after every case's package channels (repeat)"
        ),
    )
    parser.add_argument(
        "--export-auxiliary-targets",
        action="store_true",
        help=(
            "additionally write the per-case auxTr sidecar of instance masks and "
            "parent-link/basal-body records the multi-head arm re-derives its "
            "head targets from"
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="cases written at once; capped by the CPUs the export may run on",
    )
    parser.add_argument(
        "--held-out-case-id",
        action="append",
        default=[],
        help=(
            "write this held-out case, named as the dataset manifest names it, "
            "under nnU-Net's test-set folders so the auxiliary panel can be "
            "scored on it without its entering training (repeat the flag per case)"
        ),
    )
    parser.add_argument(
        "--channel-marker-id",
        action="append",
        default=None,
        help=(
            "restrict the export to these marker ids, in the given order, so one "
            "corpus yields channel-selected datasets (repeat the flag per marker); "
            "omitted exports every channel each package carries in package order"
        ),
    )
    parser.add_argument(
        "--channel-markers-by-case",
        type=Path,
        default=None,
        help=(
            "YAML mapping each case, named as the dataset manifest names it, to "
            "its own markers for the dataset channels the --channel-marker-id flags name"
        ),
    )
    args = parser.parse_args(argv)

    try:
        _mark_dataset_export_child_context()
        from ciliascope.contracts.sample_catalog import DatasetManifest
        from ciliascope.contracts.training_datasets import SplitManifest
        from ciliascope.io.formats.prior_planes import DerivedInputPlane
        from ciliascope.training.nnunet.dataset_export import (
            export_split_to_nnunet_dataset,
            read_markers_by_case,
            training_universe_sample_ids,
        )

        split_manifest = SplitManifest.read_yaml(args.split_manifest)
        result = export_split_to_nnunet_dataset(
            dataset_manifest=DatasetManifest.read_yaml(args.dataset_manifest),
            split_manifest=split_manifest,
            output_root=args.output_root,
            dataset_id=args.dataset_id,
            sample_ids=training_universe_sample_ids(
                split_manifest, tuple(args.fold_assignment)
            ),
            channel_marker_ids=(
                tuple(args.channel_marker_id) if args.channel_marker_id else None
            ),
            require_uniform_spacing=not args.allow_mixed_spacing,
            derived_input_planes=_parse_derived_planes(
                args.derived_plane, DerivedInputPlane
            ),
            export_auxiliary_targets=args.export_auxiliary_targets,
            held_out_case_ids=tuple(args.held_out_case_id),
            num_workers=args.num_workers,
            channel_marker_ids_by_case=(
                None
                if args.channel_markers_by_case is None
                else read_markers_by_case(args.channel_markers_by_case)
            ),
        )
        args.result_yaml.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            args.result_yaml,
            yaml.safe_dump(result.to_dict(), sort_keys=True),
            encoding="utf-8",
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_RUNTIME_FAILURE
    return EXIT_OK


def _parse_derived_planes(values: list[str], plane_cls: type) -> tuple:
    """Parse repeated ``MARKER=PRIOR_DIR`` arguments, splitting on the first ``=`` so
    paths may contain ``=``. Raises ``ValueError`` if malformed.
    """
    planes = []
    for value in values:
        marker_id, sep, prior_dir = value.partition("=")
        if not sep or not marker_id or not prior_dir:
            raise ValueError(
                f"--derived-plane expects MARKER=PRIOR_DIR, got {value!r}"
            )
        planes.append(plane_cls(marker_id=marker_id, prior_dir=Path(prior_dir)))
    return tuple(planes)


def _mark_dataset_export_child_context() -> None:
    from ciliascope.runtime.child_process_worker import apply_containment_from_env
    from ciliascope.runtime.runtime_safety import (
        MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS,
        has_supervised_parent_proof,
        mark_supervised_training_child_context,
        require_supervised_runtime_context,
    )

    if not has_supervised_parent_proof(
        consume=False,
        max_timeout_seconds=MAX_SUPERVISION_TRAINING_TIMEOUT_SECONDS,
    ):
        raise RuntimeError(
            "nnU-Net dataset export requires the supervised parent and a "
            "valid supervision proof."
        )
    containment_record = apply_containment_from_env()
    if containment_record is None or containment_record.get("verified") is False:
        raise RuntimeError(
            "nnU-Net dataset export requires verified CPU containment before "
            "reading and writing training arrays."
        )
    mark_supervised_training_child_context(containment_record)
    require_supervised_runtime_context(
        "nnU-Net dataset export",
        cpu_containment_required=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
