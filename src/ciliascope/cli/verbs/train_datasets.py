"""``ciliascope train`` sub-verbs that write dataset, split and batch-metadata files.

A benchmark recipe names a dataset manifest (which sample packages) and a split
manifest (which of them are held out). These sub-verbs write both from a set of
sample packages, and the batch-metadata catalogue whose microscope, protocol
and cell-line columns a grouped split reads.

* ``create-dataset-manifest --dataset-id ID --dataset-root DIR --sample-dir PKG ...
  [--sample-metadata CATALOG] [--validation-count N] [--require-metadata F1,F2]``
  writes ``dataset.yaml`` and an order-based ``splits.yaml`` under the root. With
  ``--require-metadata`` it refuses, naming each field and the samples that
  lack it, when any sample has no value for a named field; the dataset manifest
  is then written but the split is not.
* ``generate-metadata-template --sample-dir PKG ... --out FILE [--force]`` writes
  a catalogue with one entry per package, holding only its sample id, for a
  person to fill in; an existing file is replaced only with ``--force``.
* ``report-metadata-coverage --dataset-manifest FILE [--sample-metadata CATALOG]``
  reports, per metadata field, how many samples carry it and which do not, and
  which leave-one-group-out splits that blocks.
* ``create-group-split-manifest --dataset-manifest FILE --out FILE --group-field
  FIELD`` writes one held-out assignment per value of the field.

Each prints one YAML document on stdout; a refusal is a coded YAML document on
stderr. The human-readable coverage and annotation summaries go to stderr.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from ciliascope.cli._yaml_io import emit_success
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode


# Listed in the help apart from the everyday path, in this order.
BY_HAND = {
    "create-dataset-manifest": "Write a dataset manifest and a default split over sample packages.",
    "create-group-split-manifest": "Write a leave-one-group-out split manifest.",
    "generate-metadata-template": "Write a batch-metadata catalogue with one entry per package.",
    "report-metadata-coverage": "Report which samples of a dataset carry each batch-metadata field.",
}


def help_epilog() -> str:
    """The ``ciliascope train --help`` section that lists the by-hand dataset tools."""

    width = max(len(name) for name in BY_HAND) + 2
    lines = [
        "building a benchmark dataset by hand:",
        "  write-job already chooses a job's packages and held-out images; these write",
        "  the dataset and split manifests a benchmark recipe names, fixed exactly.",
        "",
        *(f"  {name:<{width}}{summary}" for name, summary in BY_HAND.items()),
    ]
    return "\n".join(lines)


def add_parsers(subparsers) -> None:
    """Register the dataset sub-verbs on the ``ciliascope train`` parser, unlisted in its sub-verb list."""

    dataset = subparsers.add_parser("create-dataset-manifest", description=BY_HAND["create-dataset-manifest"])
    dataset.add_argument("--dataset-id", required=True)
    dataset.add_argument("--dataset-root", required=True, type=Path,
                         help="the folder dataset.yaml and splits.yaml are written in")
    dataset.add_argument("--sample-dir", required=True, action="append", type=Path, dest="sample_dirs")
    dataset.add_argument("--sample-metadata", type=Path, default=None,
                         help="a batch-metadata catalogue matched to the packages by sample id")
    dataset.add_argument("--validation-count", type=int, default=1,
                         help="the last N samples form the default split's validation set; 0 trains on all")
    dataset.add_argument("--require-metadata", default=None, metavar="FIELD[,FIELD...]",
                         help="refuse unless every sample carries each named batch-metadata field")

    group_split = subparsers.add_parser("create-group-split-manifest",
                                        description=BY_HAND["create-group-split-manifest"])
    group_split.add_argument("--dataset-manifest", required=True, type=Path)
    group_split.add_argument("--out", required=True, type=Path)
    group_split.add_argument("--group-field", required=True)

    template = subparsers.add_parser("generate-metadata-template", description=BY_HAND["generate-metadata-template"])
    template.add_argument("--sample-dir", required=True, action="append", type=Path, dest="sample_dirs")
    template.add_argument("--out", required=True, type=Path)
    template.add_argument("--force", action="store_true", help="replace an existing file at --out")

    coverage = subparsers.add_parser("report-metadata-coverage", description=BY_HAND["report-metadata-coverage"])
    coverage.add_argument("--dataset-manifest", required=True, type=Path)
    coverage.add_argument("--sample-metadata", type=Path, default=None)


def _refused(message: str, flag: str) -> CiliaScopeError:
    return CiliaScopeError(code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT, message=message, context={"flag": flag})


def _stderr_line(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _create_dataset_manifest(args: argparse.Namespace) -> int:
    from ciliascope.datasets.batch_metadata import coverage_report
    from ciliascope.datasets.dataset_manifest import assemble_dataset_manifest
    from ciliascope.datasets.splits import write_default_split_manifest

    try:
        manifest = assemble_dataset_manifest(
            dataset_root=args.dataset_root, dataset_id=args.dataset_id, sample_dirs=args.sample_dirs,
            sample_metadata_path=args.sample_metadata, summary_sink=_stderr_line)
    except (OSError, ValueError) as error:
        raise _refused(str(error), "--sample-dir") from error
    if args.require_metadata:
        required = tuple(name.strip() for name in args.require_metadata.split(",") if name.strip())
        # Naming the required fields as the grouped fields makes the report
        # look at each of them on every entry, a field that rides in the
        # entries' extra bag included; otherwise a field outside the three
        # named columns would report nothing missing and the check would pass.
        report = coverage_report(catalog=None, manifest=manifest, grouped_fields=required)
        problems = [f"{name}: missing for {', '.join(report.labelled(report.missing[name]))}"
                    for name in required if report.missing.get(name)]
        if problems:
            raise _refused("required batch metadata is missing:\n  " + "\n  ".join(problems), "--require-metadata")
    root = Path(args.dataset_root).expanduser().resolve()
    split_path = root / "splits.yaml"
    try:
        split = write_default_split_manifest(manifest, split_path, validation_count=args.validation_count)
    except ValueError as error:
        raise _refused(str(error), "--validation-count") from error
    emit_success({"dataset_id": manifest.dataset_id, "samples": len(manifest.entries),
                  "dataset_manifest": str(root / "dataset.yaml"), "split_manifest": str(split_path),
                  "split_strategy": split.strategy})
    return EXIT_SUCCESS


def _generate_metadata_template(args: argparse.Namespace) -> int:
    from ciliascope.datasets.batch_metadata import generate_metadata_template
    from ciliascope.io.atomic import atomic_write_text
    from ciliascope.io.package.manifest_file import read_package_manifest

    if args.out.exists() and not args.force:
        raise _refused(f"{args.out} already exists; pass --force to replace it", "--out")
    sample_ids = []
    for sample_dir in args.sample_dirs:
        try:
            sample_ids.append(str(read_package_manifest(sample_dir)["sample_id"]))
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise _refused(f"{sample_dir} is not a sample package with a sample id: {error}",
                           "--sample-dir") from error
    catalog = generate_metadata_template(sample_ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.out, yaml.safe_dump(catalog.to_dict(), sort_keys=False), encoding="utf-8")
    emit_success({"metadata": str(args.out), "samples": len(sample_ids)})
    return EXIT_SUCCESS


def _report_metadata_coverage(args: argparse.Namespace) -> int:
    from ciliascope.contracts.sample_catalog import DatasetManifest
    from ciliascope.contracts.training_datasets import SampleMetadataCatalog
    from ciliascope.datasets.batch_metadata import coverage_report

    try:
        manifest = DatasetManifest.read_yaml(args.dataset_manifest)
    except (OSError, ValueError) as error:
        raise _refused(f"{args.dataset_manifest}: {error}", "--dataset-manifest") from error
    catalog = None
    if args.sample_metadata is not None:
        try:
            catalog = SampleMetadataCatalog.read_yaml(args.sample_metadata)
        except (OSError, ValueError) as error:
            raise _refused(f"{args.sample_metadata}: {error}", "--sample-metadata") from error
    report = coverage_report(catalog=catalog, manifest=manifest)
    _stderr_line(report.format_text())
    emit_success(report.to_dict())
    return EXIT_SUCCESS


def _create_group_split_manifest(args: argparse.Namespace) -> int:
    from ciliascope.contracts.sample_catalog import DatasetManifest
    from ciliascope.datasets.splits import write_group_split_manifest

    try:
        manifest = DatasetManifest.read_yaml(args.dataset_manifest)
    except (OSError, ValueError) as error:
        raise _refused(f"{args.dataset_manifest}: {error}", "--dataset-manifest") from error
    try:
        split = write_group_split_manifest(manifest, args.out, group_field=args.group_field)
    except ValueError as error:
        raise _refused(str(error), "--group-field") from error
    emit_success({"split_manifest": str(args.out), "group_field": args.group_field,
                  "held_out_groups": [assignment.metadata["held_out_group"] for assignment in split.assignments]})
    return EXIT_SUCCESS


HANDLERS = {
    "create-dataset-manifest": _create_dataset_manifest,
    "create-group-split-manifest": _create_group_split_manifest,
    "generate-metadata-template": _generate_metadata_template,
    "report-metadata-coverage": _report_metadata_coverage,
}


__all__ = ["BY_HAND", "HANDLERS", "add_parsers", "help_epilog"]
