"""Validate the single Cellpose-SAM checkpoint named in a nucleus pack."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ciliascope.contracts.validators import require_sha256
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml_document

CELLPOSE_CHECKPOINT_ARTIFACT_FORMAT = "cellpose_checkpoint_dir"

_PROFILE_FILENAME = "profile.yaml"


class CellposeCheckpointArtifactError(ValueError):
    """A Cellpose-SAM checkpoint artifact directory is malformed."""


@dataclass(frozen=True)
class CellposeCheckpointArtifact:
    """Validated Cellpose-SAM checkpoint pack: ``model_dir``, direct
    ``checkpoint_path``, and recorded ``checkpoint_sha256``.
    """

    model_dir: Path
    checkpoint_path: Path
    checkpoint_sha256: str


def _read_manifest(model_dir: Path) -> dict[str, Any]:
    path = model_dir / _PROFILE_FILENAME
    if not path.exists():
        raise CellposeCheckpointArtifactError(
            f"Cellpose checkpoint artifact missing {_PROFILE_FILENAME}: {path}"
        )
    try:
        payload = read_yaml_document(path)
    except Exception as err:
        raise CellposeCheckpointArtifactError(
            f"Cellpose checkpoint artifact {_PROFILE_FILENAME} could not be read: {err}"
        ) from err
    if not isinstance(payload, dict):
        raise CellposeCheckpointArtifactError(
            f"Cellpose checkpoint artifact {_PROFILE_FILENAME} must contain a YAML mapping"
        )
    return payload


def _checkpoint_block(manifest: dict[str, Any]) -> dict[str, Any]:
    block = manifest.get("checkpoint")
    if not isinstance(block, dict):
        raise CellposeCheckpointArtifactError(
            "Cellpose checkpoint profile.yaml must carry a 'checkpoint' mapping "
            "with 'filename' and 'sha256'"
        )
    return block


def _resolve_checkpoint_path(model_dir: Path, filename: object) -> Path:
    if not isinstance(filename, str) or not filename.strip():
        raise CellposeCheckpointArtifactError(
            "Cellpose checkpoint 'filename' must be a non-empty string"
        )
    root = model_dir.resolve()
    candidate = (model_dir / filename).resolve()
    if candidate.parent != root:
        raise CellposeCheckpointArtifactError(
            f"Cellpose checkpoint file {filename!r} resolves outside the "
            "artifact directory"
        )
    if not candidate.is_file():
        raise CellposeCheckpointArtifactError(
            f"Cellpose checkpoint file is not a regular file: {candidate}"
        )
    return candidate


def validate_cellpose_checkpoint_dir(
    model_dir: str | Path,
    *,
    verify_hashes: bool = True,
) -> CellposeCheckpointArtifact:
    """Validate a ``cellpose_checkpoint_dir`` pack and optionally verify its checkpoint
    SHA-256.

    Requires ``profile.yaml`` with a ``checkpoint`` mapping naming a regular file
    directly inside ``model_dir`` and a real 64-character lowercase hex ``sha256``
    (rejecting placeholders even when ``verify_hashes=False``). Raises
    ``CellposeCheckpointArtifactError`` on any failure.
    """

    model_dir = Path(model_dir)
    manifest = _read_manifest(model_dir)
    block = _checkpoint_block(manifest)

    recorded_sha = block.get("sha256")
    if not isinstance(recorded_sha, str):
        raise CellposeCheckpointArtifactError(
            "Cellpose checkpoint 'sha256' must be a 64-character lowercase hex string"
        )
    try:
        require_sha256(recorded_sha, "checkpoint.sha256")
    except ValueError as err:
        raise CellposeCheckpointArtifactError(str(err)) from err

    checkpoint_path = _resolve_checkpoint_path(model_dir, block.get("filename"))

    if verify_hashes:
        actual_sha = sha256_of_file(checkpoint_path)
        if actual_sha != recorded_sha:
            raise CellposeCheckpointArtifactError(
                "Cellpose checkpoint sha256 mismatch for "
                f"{checkpoint_path.name}: profile.yaml has {recorded_sha}, "
                f"file has {actual_sha}"
            )

    return CellposeCheckpointArtifact(
        model_dir=model_dir,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=recorded_sha,
    )


__all__ = [
    "CELLPOSE_CHECKPOINT_ARTIFACT_FORMAT",
    "CellposeCheckpointArtifact",
    "CellposeCheckpointArtifactError",
    "validate_cellpose_checkpoint_dir",
]
