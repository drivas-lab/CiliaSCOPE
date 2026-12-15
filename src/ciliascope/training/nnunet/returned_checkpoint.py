"""Attest whether a returned nnU-Net checkpoint file matches its training-recorded
SHA-256 directly or via a ``return-manifests/*.yaml`` momentum-stripped copy entry
(``source_sha256``).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.checkpoint_attestation import (
    BASIS_RECORDED_DIGEST,
    BASIS_RETURN_MANIFEST,
)
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml

RETURN_PART_SCHEMA = "ciliascope-decision-run-return-part-v1"
PART_MANIFEST_DIR = "return-manifests"


def part_manifest_entries(manifests_dir: str | Path) -> Iterator[tuple[Path, Mapping[str, object]]]:
    """Yield ``(manifest_path, entry)`` across sorted ``*.yaml`` files in
    ``manifests_dir``, raising ``ValueError`` if any file's ``schema`` is not
    ``ciliascope-decision-run-return-part-v1``.
    """

    for manifest_path in sorted(Path(manifests_dir).glob("*.yaml")):
        manifest = read_yaml(manifest_path)
        if manifest.get("schema") != RETURN_PART_SCHEMA:
            raise ValueError(f"{manifest_path} is not a return part manifest")
        for entry in manifest.get("files", ()):
            yield manifest_path, entry


@dataclass(frozen=True)
class CheckpointAttestation:
    """Checkpoint acceptance record holding ``basis`` (``BASIS_RECORDED_DIGEST`` or
    ``BASIS_RETURN_MANIFEST``), ``file_sha256``, ``recorded_sha256``, and (on the
    manifest basis) attesting manifest path, manifest SHA-256, and ``run_root``.
    """

    basis: str
    file_sha256: str
    recorded_sha256: str
    return_manifest: Path | None = None
    return_manifest_sha256: str | None = None
    run_root: Path | None = None


def returned_run_root(path: str | Path) -> Path | None:
    """Return the nearest resolved ancestor of ``path`` containing a
    ``return-manifests/`` directory, or ``None``.
    """

    for ancestor in Path(path).resolve().parents:
        if (ancestor / PART_MANIFEST_DIR).is_dir():
            return ancestor
    return None


def attest_checkpoint(
    checkpoint_path: str | Path,
    *,
    recorded_sha256: str,
    run_root: str | Path | None,
    return_manifests_dir: str | Path | None = None,
) -> CheckpointAttestation:
    """Verify ``checkpoint_path`` against ``recorded_sha256`` directly or via a unique
    ``return-manifests/`` entry matching relative path, ``sha256``, and
    ``source_sha256``. Raises ``ValueError`` on digest mismatch, missing manifests,
    wrong schema, or ambiguous entries.
    """

    checkpoint_path = Path(checkpoint_path)
    file_sha256 = sha256_of_file(checkpoint_path)
    if file_sha256 == recorded_sha256:
        return CheckpointAttestation(BASIS_RECORDED_DIGEST, file_sha256, recorded_sha256)
    differs = f"{checkpoint_path} hashes to {file_sha256}, not the recorded {recorded_sha256}"
    if run_root is None:
        raise ValueError(
            f"{differs}, and it sits in no run root of a return, so no return manifest "
            "can say what it is"
        )
    run_root = Path(run_root)
    manifests_dir = (
        run_root / PART_MANIFEST_DIR if return_manifests_dir is None else Path(return_manifests_dir)
    )
    if not manifests_dir.is_dir():
        raise ValueError(
            f"{differs}, and there are no return manifests at {manifests_dir} to say what it is"
        )
    relative = checkpoint_path.resolve().relative_to(run_root.resolve()).as_posix()
    entries = [
        (manifest, entry)
        for manifest, entry in part_manifest_entries(manifests_dir)
        if str(entry.get("path")) == relative
    ]
    attesting = [
        manifest
        for manifest, entry in entries
        if entry.get("sha256") == file_sha256 and entry.get("source_sha256") == recorded_sha256
    ]
    if len(entries) != 1 or len(attesting) != 1:
        listed = [
            (manifest.name, entry.get("sha256"), entry.get("source_sha256"))
            for manifest, entry in entries
        ]
        raise ValueError(
            f"{differs}, and the return manifests in {manifests_dir} do not list it once as "
            f"the copy of that checkpoint (entries for {relative}: {listed})"
        )
    return CheckpointAttestation(
        BASIS_RETURN_MANIFEST,
        file_sha256,
        recorded_sha256,
        return_manifest=attesting[0],
        return_manifest_sha256=sha256_of_file(attesting[0]),
        run_root=run_root,
    )


__all__ = [
    "CheckpointAttestation",
    "PART_MANIFEST_DIR",
    "RETURN_PART_SCHEMA",
    "attest_checkpoint",
    "part_manifest_entries",
    "returned_run_root",
]
