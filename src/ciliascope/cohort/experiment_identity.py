"""Experiment identity for a folder or collection of source folders.

The workspace stores ``experiment.yaml`` under ``cohorts/`` alongside
per-field packages. Each measured run carries a copy so runs from the same
experiment can supersede each other across interactive and batch workflows.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import yaml

from ciliascope.io.folder_run_layout import (
    FIELD_RECORD_NAME,
    FIELDS_DIRNAME,
    RUN_RECORD_NAME,
)
from ciliascope.cohort.experiment_metadata_store import (
    ExperimentMetadataStore,
    InferredImageMetadata,
)
from ciliascope.contracts.experiment_metadata import ExperimentMetadata, MetadataValue
from ciliascope.io.source.filename_experiment_metadata import infer_filename_experiment_metadata
from ciliascope.io.workspace.ciliaml_workspace import (
    refuse_writing_into_ciliaml_folder_record,
)
from ciliascope.io.yaml_files import read_yaml

COHORT_STORE_DIRNAME = "cohorts"
_SLOT_DIGEST_LENGTH = 16
# The longest single path component ext4 and APFS accept, in bytes of UTF-8.
# NTFS allows 255 UTF-16 code units, which a name never exceeds when its
# UTF-8 encoding fits in 255 bytes, so this bound holds on all three.
_MAX_PATH_COMPONENT_BYTES = 255
_COHORT_SLOT = re.compile(rf"^(?P<name>.+)__[0-9a-f]{{{_SLOT_DIGEST_LENGTH}}}$")


def cohort_output_dir_for(workspace_root: str | Path, source_folder: str | Path) -> Path:
    """Return the ``cohorts/`` slot path for ``source_folder`` without creating it.

    Names the slot ``<folder>__<digest>`` using the first 16 hex digits of the
    SHA-256 of the resolved path, or the digest alone when the path has no name.
    Reopening the same folder reuses its packages here, while measurement tables live
    in their chosen output directory.
    """

    source = Path(source_folder)
    resolved = str(source.resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:_SLOT_DIGEST_LENGTH]
    name = source.name
    slot = f"{name}__{digest}" if name else digest
    return Path(workspace_root) / COHORT_STORE_DIRNAME / slot


def cohort_slot_folder_name(slot: str) -> str | None:
    """Return the folder-name prefix before ``__<16-hex-digest>`` in a cohort slot name,
    or ``None`` for a digest-only or unrecognised name.
    """

    match = _COHORT_SLOT.match(slot)
    return None if match is None else match.group("name")


def output_dir_display(path: str | Path) -> str:
    """Format an output path without its workspace slot digest as ``<name> ›
    <relative>`` (or ``<name>``), falling back to ``str(path)`` outside a named
    ``cohorts/`` slot.
    """

    parts = Path(path).parts
    for index, part in enumerate(parts[:-1]):
        if part != COHORT_STORE_DIRNAME:
            continue
        name = cohort_slot_folder_name(parts[index + 1])
        if name is None:
            break
        rest = "/".join(parts[index + 2 :])
        return f"{name} › {rest}" if rest else name
    return str(path)


def automatic_measurement_run_dir_for(
    root: str | Path,
    subject_name: str,
    *,
    now: datetime | None = None,
) -> Path:
    """Choose an unused ``<subject>__<YYYYMMDD-HHMMSS>`` path under ``root`` without
    creating it.

    Sanitises ``subject_name`` (defaulting to ``measurement`` if empty), uses UTC
    when ``now`` is omitted, and appends ``-2``, ``-3``, ... on collision.
    """

    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    safe_subject = re.sub(r"[^A-Za-z0-9._-]+", "-", subject_name.strip()).strip(
        "-."
    )
    if not safe_subject:
        safe_subject = "measurement"
    base_name = f"{safe_subject}__{stamp}"
    root = Path(root)
    candidate = root / base_name
    suffix = 2
    while candidate.exists():
        candidate = root / f"{base_name}-{suffix}"
        suffix += 1
    return candidate


def experiment_store_dir_for(
    workspace_root: str | Path, source_folders: Sequence[str | Path]
) -> Path:
    """Return the ``cohorts/`` manifest directory for one or more source folders without
    creating it. A single folder uses its cohort slot. Multiple folders hash the
    sorted resolved paths (including duplicates) and join sorted distinct names with
    ``+``, truncating the first name with ``+<n> more`` to stay within 255 UTF-8
    bytes. Raises ``ValueError`` when ``source_folders`` is empty.
    """

    folders = [Path(folder) for folder in source_folders]
    if not folders:
        raise ValueError("a run needs at least one source folder to identify its experiment")
    if len(folders) == 1:
        return cohort_output_dir_for(workspace_root, folders[0])
    resolved = sorted(str(folder.resolve()) for folder in folders)
    digest = hashlib.sha256("\n".join(resolved).encode("utf-8")).hexdigest()[:_SLOT_DIGEST_LENGTH]
    names = sorted({folder.name for folder in folders if folder.name})
    name = "+".join(names)
    suffix = f"__{digest}"
    if len((name + suffix).encode("utf-8")) > _MAX_PATH_COMPONENT_BYTES:
        others = f"+{len(names) - 1} more"
        room = _MAX_PATH_COMPONENT_BYTES - len((suffix + others).encode("utf-8"))
        # Cut the first name to the bytes left, never inside a character.
        first = names[0].encode("utf-8")[:room].decode("utf-8", errors="ignore")
        name = f"{first}{others}"
    slot = f"{name}{suffix}" if name else digest
    return Path(workspace_root) / COHORT_STORE_DIRNAME / slot


def initialize_experiment_manifest(
    store_dir: str | Path,
    *,
    label: str,
    roster: Sequence[tuple[str, str | None]],
) -> ExperimentMetadata:
    """Create or extend ``experiment.yaml`` in ``store_dir`` and return the updated
    manifest.

    Infers missing condition, replicate and field values from non-``None`` filename
    prefixes while preserving existing identity, label and values in at most one
    write. Raises ``CiliaMLWriteRefused`` for an unconverted CiliaML folder record.
    """

    refuse_writing_into_ciliaml_folder_record(store_dir)
    store = ExperimentMetadataStore(store_dir)
    store.initialize(
        experiment_id=f"exp-{uuid.uuid4().hex}",
        label=label,
        sample_ids=[sample_id for sample_id, _prefix in roster],
        inferences=[
            _filename_inference(sample_id, prefix)
            for sample_id, prefix in roster
            if prefix is not None
        ],
    )
    return store.read()


def _filename_inference(sample_id: str, prefix: str) -> InferredImageMetadata:
    """What the filename recipe reads from one field's prefix."""

    inferred = infer_filename_experiment_metadata(prefix)

    def value(text: str | None) -> MetadataValue | None:
        if text is None:
            return None
        return MetadataValue(text, "filename_regex", inferred.recipe_id)

    condition = value(inferred.condition)
    return InferredImageMetadata(
        sample_id,
        replicate=value(inferred.replicate),
        field=value(inferred.field),
        factors={} if condition is None else {"condition": condition},
    )


def experiment_for_run_record(
    workspace_root: str | Path, run_dir: str | Path
) -> ExperimentMetadata:
    """Reconstruct workspace experiment metadata from the run record without changing
    its directory. Use per-field folders if the source list is absent and include
    only fields with sample IDs.
    """

    run = Path(run_dir)
    record_path = run / RUN_RECORD_NAME
    try:
        record = read_yaml(record_path)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"run record at {record_path} is unreadable: {error}") from error
    if not isinstance(record, dict):
        raise ValueError(f"run record at {record_path} is not a mapping")
    sources = record.get("sources")
    folders = [
        str(entry.get("folder"))
        for entry in (sources if isinstance(sources, list) else [])
        if isinstance(entry, dict) and entry.get("folder")
    ]
    fields = record.get("fields")
    entries = [
        entry
        for entry in (fields if isinstance(fields, list) else [])
        if isinstance(entry, dict) and entry.get("sample_id")
    ]
    if not folders:
        folders = sorted(
            {
                str(entry["source_folder"])
                for entry in entries
                if entry.get("source_folder")
            }
        )
    if not folders:
        raise ValueError(f"run record at {record_path} names no source folder")
    roster = [
        (str(entry["sample_id"]), _field_prefix_for(run, str(entry["sample_id"])))
        for entry in entries
    ]
    return experiment_for_roster(
        workspace_root,
        folders=folders,
        roster=roster,
        cohort_name=str(record.get("cohort_name") or "") or None,
    )


def experiment_for_roster(
    workspace_root: str | Path,
    *,
    folders: Sequence[str | Path],
    roster: Sequence[tuple[str, str | None]],
    cohort_name: str | None,
) -> ExperimentMetadata:
    """Create or extend the workspace experiment manifest for ``folders`` and
    ``roster``, defaulting a blank ``cohort_name`` to the first folder's name.

    Raises ``ValueError`` when ``folders`` is empty and ``CiliaMLWriteRefused`` for
    an unconverted CiliaML slot.
    """

    if not folders:
        raise ValueError("a run needs at least one source folder to identify its experiment")
    label = (cohort_name or "").strip() or Path(folders[0]).name
    store_dir = experiment_store_dir_for(workspace_root, folders)
    return initialize_experiment_manifest(store_dir, label=label, roster=roster)


def _field_prefix_for(run_dir: Path, sample_id: str) -> str | None:
    """The filename prefix a field record kept, or ``None`` for an older record."""

    record_path = run_dir / FIELDS_DIRNAME / sample_id / FIELD_RECORD_NAME
    if not record_path.is_file():
        return None
    try:
        record = read_yaml(record_path)
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(record, dict):
        return None
    prefix = record.get("field_prefix")
    return prefix if isinstance(prefix, str) and prefix else None


__all__ = [
    "COHORT_STORE_DIRNAME",
    "cohort_output_dir_for",
    "experiment_for_roster",
    "experiment_for_run_record",
    "experiment_store_dir_for",
    "initialize_experiment_manifest",
]
