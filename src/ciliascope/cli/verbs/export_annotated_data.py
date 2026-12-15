"""``ciliascope export-annotated-data``: package finalized samples into a zip.

Scans the packages folder (``<workspace>/packages/``, or the folder given
with ``--packages`` when another was chosen for finalization) and zips
the selected ones into a single file the annotator can transport to any
downstream consumer (training, archive, sharing).

By default, only samples whose ``exported_history`` in the workspace
finalization ledger is empty are included (``--new-only``, the
default).  Pass ``--include-all`` to package every finalized sample
regardless of prior export history.  Cohorts are selected with metadata
filters on ``sample.yaml`` fields, not by directory names.

The annotator identity is read from the environment variable
``CILIASCOPE_ANNOTATOR_IDENTITY`` for direct CLI runs. UI callers pass the
identity explicitly from their own preference state. If no identity is
available the verb exits with a non-zero code and an explicit error;
annotator identity is required so the output filename and ledger provenance
are traceable.

``--source-lab`` names the lab sending the export, and is required: each
packed package that does not already name the lab it came from records it,
so a model can later be scored on labs whose images it never trained on.

Output filename format::

    <annotator>_annotated-data_<yyyymmddTHHMMSSZ>.zip

Characters illegal on at least one major platform (``/ \\ : * ? " < > |``)
are stripped from the annotator component before the filename is assembled;
the UTC token contains only digits and the letter ``T`` / ``Z`` and needs
no sanitization.

On success the verb writes an ``export`` event to the workspace finalization
ledger for each packaged sample via
:func:`~ciliascope.io.workspace.ledger.append_ledger_event`.
"""

from __future__ import annotations

import os
from pathlib import Path

from ciliascope.cli._yaml_io import YamlArgumentParser, emit_error, emit_success
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.errors import EXIT_SUCCESS, CiliaScopeError, CiliaScopeErrorCode
from ciliascope.finalization.annotated_export import (
    _FILTER_FIELDS,
    ExportError,
    LedgerCorruptError,
    MissingAnnotatorIdentity,
    MissingSourceLab,
    PartialLedgerWriteError,
    export_annotated_data,
)
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_workspace


def _resolve_annotator_identity() -> str | None:
    """Return the annotator identity from the CLI environment, or None."""
    env_identity = os.environ.get("CILIASCOPE_ANNOTATOR_IDENTITY", "").strip()
    if env_identity:
        return env_identity

    return None


def run(argv: list[str]) -> int:
    """Entry point called by the CLI dispatcher."""

    parser = YamlArgumentParser(
        prog="ciliascope export-annotated-data",
        description=(
            "Package finalized annotation samples into a ZIP for transport "
            "to a downstream consumer.  By default, only samples not yet "
            "exported are included."
        ),
    )
    for field in _FILTER_FIELDS:
        parser.add_argument(
            f"--filter-{field.replace('_', '-')}",
            dest=f"filter_{field}",
            metavar="VALUE",
            default=None,
            help=f"Include only packages whose sample.yaml {field} equals VALUE.",
        )
    parser.add_argument(
        "--workspace",
        metavar="PATH",
        default=None,
        help="Workspace root. Defaults to the current working directory.",
    )
    parser.add_argument(
        "--source-lab",
        metavar="LAB",
        default=None,
        help=(
            "The lab sending the export, recorded in every package that does not "
            "already name the lab it came from. Required."
        ),
    )
    parser.add_argument(
        "--packages",
        metavar="PATH",
        default=None,
        help=(
            "Folder the sample packages were finalized into. Defaults to "
            "<workspace>/packages; give it when a different Packages folder "
            "was chosen in Settings."
        ),
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default=None,
        help=(
            "Path for the output ZIP file.  Defaults to "
            "<workspace>/exports/<annotator>_annotated-data_<utcYYYYMMDDTHHMMSSZ>.zip"
        ),
    )
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--new-only",
        action="store_true",
        default=False,
        help=(
            "Include only samples that have not been exported before (default behavior)."
        ),
    )
    selection_group.add_argument(
        "--include-all",
        action="store_true",
        default=False,
        help="Include all finalized samples, even previously exported ones.",
    )

    args = parser.parse_args(argv)

    # --new-only is the default when neither flag is given.
    include_all: bool = args.include_all

    # Resolve annotator identity.
    annotator = _resolve_annotator_identity()
    if not annotator:
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=(
                "annotator identity is required for export but is not set; "
                "set the environment variable CILIASCOPE_ANNOTATOR_IDENTITY "
                "before running this command, or export in napari from the "
                "Masks tab, under Save for training"
            ),
            context={"environment_variable": "CILIASCOPE_ANNOTATOR_IDENTITY"},
        )
        emit_error(err)
        return err.exit_code

    workspace_root = Path(args.workspace) if args.workspace else Path.cwd()
    # An export writes its ZIP and the export history under the workspace.
    refuse_writing_into_ciliaml_workspace(workspace_root)

    filters = {
        field: value
        for field in _FILTER_FIELDS
        if (value := getattr(args, f"filter_{field}")) is not None
    }
    try:
        result = export_annotated_data(
            workspace_root=workspace_root,
            annotator_identity=annotator,
            source_lab=args.source_lab,
            packages_dir=Path(args.packages) if args.packages else None,
            include_all=include_all,
            filters=filters,
            output_path=Path(args.output) if args.output else None,
            emit_warnings=False,
        )
    except MissingAnnotatorIdentity as exc:
        # Two refusals share the exception: a placeholder identity, and
        # an identity that survives the placeholder filter but leaves
        # nothing usable once the characters a filename cannot carry are
        # stripped. Only the first is the placeholder code.
        if is_unacceptable_annotator_identity(annotator):
            err = CiliaScopeError(
                code=CiliaScopeErrorCode.PLACEHOLDER_ANNOTATOR_REJECTED,
                message=(
                    f"{exc} CILIASCOPE_ANNOTATOR_IDENTITY is {annotator!r}, which "
                    "is a placeholder or single-character stand-in; set a real "
                    "annotator identity (two-letter initials accepted)."
                ),
                context={
                    "annotator": annotator,
                    "environment_variable": "CILIASCOPE_ANNOTATOR_IDENTITY",
                },
            )
        else:
            err = CiliaScopeError(
                code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
                message=(
                    f"{exc} CILIASCOPE_ANNOTATOR_IDENTITY is {annotator!r}, which "
                    "leaves no usable name for the archive once characters a "
                    "filename cannot carry are removed."
                ),
                context={
                    "annotator": annotator,
                    "environment_variable": "CILIASCOPE_ANNOTATOR_IDENTITY",
                },
            )
        emit_error(err)
        return err.exit_code
    except MissingSourceLab as exc:
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=f"{exc} Name it with --source-lab.",
            context={"flag": "--source-lab", "source_lab": args.source_lab},
        )
        emit_error(err)
        return err.exit_code
    except LedgerCorruptError as exc:
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.WORKSPACE_LEDGER_UNREADABLE,
            message=str(exc),
            context={"ledger_path": str(exc.ledger_path)},
        )
        emit_error(err)
        return err.exit_code
    except PartialLedgerWriteError as exc:
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.EXPORT_LEDGER_INCOMPLETE,
            message=str(exc),
            context={
                "zip_path": str(exc.result.zip_path),
                "sample_count": exc.result.sample_count,
                "unrecorded_sample_ids": list(exc.unrecorded_sample_ids),
            },
        )
        emit_error(err)
        return err.exit_code
    except ExportError as exc:
        # A package-shaped directory that was found and rejected is the
        # reason there was nothing to export; the caller gets each one
        # with why, not only the count of zero.
        skipped = getattr(exc, "skipped_packages", ())
        err = CiliaScopeError(
            code=CiliaScopeErrorCode.INVALID_CLI_ARGUMENT,
            message=str(exc),
            context={
                "workspace": str(workspace_root),
                "include_all": include_all,
                "filters": dict(filters),
                "skipped_packages": [
                    {"path": str(item.package_path), "reason": item.reason}
                    for item in skipped
                ],
            },
        )
        emit_error(err)
        return err.exit_code

    emit_success(
        {
            "zip_path": str(result.zip_path),
            "sample_count": result.sample_count,
            "sample_ids": list(result.sample_ids),
            "size_bytes": result.size_bytes,
            "skipped_packages": [
                {"path": str(skipped.package_path), "reason": skipped.reason}
                for skipped in result.skipped_packages
            ],
            "warnings": list(result.warnings),
        }
    )
    return EXIT_SUCCESS


__all__ = ["run"]
