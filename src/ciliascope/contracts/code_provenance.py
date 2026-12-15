"""The identity of the code bytes that produced a trained model or a run.

A digest of the loaded CiliaSCOPE code, the built package version when there
is one, and optionally the source commit and a source bundle digest. Every
consumer that records which code trained a model shares this one record.
"""

from __future__ import annotations

from dataclasses import dataclass

from ciliascope.contracts.provenance import is_placeholder_provenance_text

from .validators import (
    require_exact_keys,
    require_git_sha,
    require_non_empty_text,
    require_sha256,
    require_text,
)


@dataclass(frozen=True)
class CodeProvenance:
    """Immutable identity of the code bytes used by one training job."""

    code_fingerprint: str
    package_version: str | None
    """The built CiliaSCOPE version, or ``None`` when the training code had no
    built version (a source checkout); ``code_fingerprint`` identifies the
    bytes either way."""
    training_commit_sha: str | None = None
    source_bundle_sha256: str | None = None

    def __post_init__(self) -> None:
        require_sha256(self.code_fingerprint, "code_fingerprint")
        if self.package_version is not None:
            require_non_empty_text(self.package_version, "package_version")
            if is_placeholder_provenance_text(self.package_version):
                raise ValueError("package_version must not be placeholder provenance")
        if self.training_commit_sha is not None:
            require_git_sha(self.training_commit_sha, "training_commit_sha")
        if self.source_bundle_sha256 is not None:
            require_sha256(self.source_bundle_sha256, "source_bundle_sha256")

    def to_dict(self) -> dict[str, object]:
        return {
            "code_fingerprint": self.code_fingerprint,
            "package_version": self.package_version,
            "training_commit_sha": self.training_commit_sha,
            "source_bundle_sha256": self.source_bundle_sha256,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> CodeProvenance:
        require_exact_keys(
            payload,
            required={"code_fingerprint", "package_version"},
            optional={"training_commit_sha", "source_bundle_sha256"},
            field_name="code_provenance",
        )
        code_fingerprint = require_text(payload["code_fingerprint"], "code_fingerprint")
        raw_package_version = payload["package_version"]
        package_version = (
            None
            if raw_package_version is None
            else require_text(raw_package_version, "package_version")
        )
        raw_commit_sha = payload.get("training_commit_sha")
        training_commit_sha = (
            None if raw_commit_sha is None else require_text(raw_commit_sha, "training_commit_sha")
        )
        raw_bundle_sha = payload.get("source_bundle_sha256")
        source_bundle_sha256 = (
            None if raw_bundle_sha is None else require_text(raw_bundle_sha, "source_bundle_sha256")
        )
        return cls(
            code_fingerprint=code_fingerprint,
            package_version=package_version,
            training_commit_sha=training_commit_sha,
            source_bundle_sha256=source_bundle_sha256,
        )


__all__ = ["CodeProvenance"]
