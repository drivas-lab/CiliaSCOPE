"""Model profile roles, model status, and evidence requirements."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.model_lineage import TrainingLineage
from ciliascope.io.yaml_files import read_yaml
from .validators import require_non_empty_text, require_sha256, require_text

# The role-declaring manifest the inference profile store reads from each
# discoverable model pack directory, so the store can place the pack under a
# target role without parsing its weights.
MODEL_PROFILE_FILENAME = "profile.yaml"
# The trained-data provenance record for an artifact that was not produced by a
# fold run. A fold run writes fold_report.yaml, which carries the held-out
# evaluation alongside the training identity; an artifact exported directly from
# a selected checkpoint has no folds and no held-out report, so it records the
# same training identity under this name instead.
TRAINED_DATA_PROVENANCE_FILENAME = "training_provenance.yaml"

CONDITIONED_CILIUM_ARTIFACT_FORMAT = "conditioned_cilium_artifact"
NNUNET_CILIUM_ARTIFACT_FORMAT = "nnunet_cilium_artifact"

# What a person is told when a model pack's manifest names a format outside
# ARTIFACT_FORMATS: a format this version cannot run, whatever wrote it.
UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL = (
    "This model pack is in a format this version of CiliaSCOPE does not run; "
    "install a current model."
)

MODEL_ROLES = frozenset(
    {
        "annotation_assist",
        "local_intermediate",
        "comparison_candidate",
        "paper_candidate",
        "methods_paper_default",
    }
)
ARTIFACT_FORMATS = frozenset(
    {
        CONDITIONED_CILIUM_ARTIFACT_FORMAT,
        NNUNET_CILIUM_ARTIFACT_FORMAT,
        "cellpose_checkpoint_dir",
        "external_method",
        "runner_builtin_default",
    }
)
MODEL_STATUSES = frozenset(
    {
        "annotation_assist_only",
        "local_only",
        "comparison_only",
        "paper_candidate",
        "methods_paper_default",
    }
)
PROMOTED_ROLES = frozenset({"paper_candidate", "methods_paper_default"})
PROMOTED_MODEL_STATUSES = frozenset({"paper_candidate", "methods_paper_default"})
TARGET_ROLES = frozenset({"nucleus", "cilium"})
_MISSING = object()

_RUNNER_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def normalize_model_role(value: object, *, field_name: str = "role") -> str:
    """Return the role as non-empty text; membership is checked by ``ModelProfileEntry``."""

    return require_text(value, field_name)


def normalize_model_status(value: object, *, field_name: str = "model_status") -> str:
    """Return the status as non-empty text; the record holding it checks membership."""

    return require_text(value, field_name)


def model_status_from_mapping(
    payload: Mapping[str, object],
    *,
    default: object | None = None,
) -> str:
    """Read the model status from profile metadata."""

    if "model_status" not in payload:
        if default is None:
            raise KeyError("model_status")
        return normalize_model_status(default)
    return normalize_model_status(payload["model_status"])


def _require_init_argument(value: object, name: str) -> object:
    if value is _MISSING:
        raise TypeError(f"missing required argument: {name!r}")
    return value


@dataclass(frozen=True, init=False)
class ModelProfileEntry:
    """One model profile plus the role it is allowed to play."""

    profile_id: str
    display_name: str
    target_role: str
    runner_id: str
    model_family: str
    artifact_format: str
    role: str
    model_status: str
    intended_use: str
    training_domain: str
    evaluation_records: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    source_manifest_sha256: str | None = None
    lineage: TrainingLineage | None = None

    def __init__(
        self,
        profile_id: object,
        display_name: object,
        target_role: object,
        runner_id: object,
        model_family: object,
        artifact_format: object,
        role: object,
        model_status: object = _MISSING,
        intended_use: object = _MISSING,
        training_domain: object = _MISSING,
        evaluation_records: tuple[str, ...] = (),
        aliases: tuple[str, ...] = (),
        source_manifest_sha256: str | None = None,
        lineage: TrainingLineage | None = None,
    ) -> None:
        object.__setattr__(self, "profile_id", profile_id)
        object.__setattr__(self, "display_name", display_name)
        object.__setattr__(self, "target_role", target_role)
        object.__setattr__(self, "runner_id", runner_id)
        object.__setattr__(self, "model_family", model_family)
        object.__setattr__(self, "artifact_format", artifact_format)
        object.__setattr__(self, "role", role)
        object.__setattr__(
            self,
            "model_status",
            _require_init_argument(model_status, "model_status"),
        )
        object.__setattr__(
            self,
            "intended_use",
            _require_init_argument(intended_use, "intended_use"),
        )
        object.__setattr__(
            self,
            "training_domain",
            _require_init_argument(training_domain, "training_domain"),
        )
        object.__setattr__(self, "evaluation_records", evaluation_records)
        object.__setattr__(self, "aliases", aliases)
        object.__setattr__(self, "source_manifest_sha256", source_manifest_sha256)
        object.__setattr__(self, "lineage", lineage)
        self.__post_init__()

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile_id", require_text(self.profile_id, "profile_id"))
        object.__setattr__(self, "display_name", require_text(self.display_name, "display_name"))
        object.__setattr__(self, "target_role", require_text(self.target_role, "target_role"))
        if self.target_role not in TARGET_ROLES:
            raise ValueError(
                f"target_role must be one of {sorted(TARGET_ROLES)}, "
                f"got {self.target_role!r}"
            )
        object.__setattr__(self, "runner_id", require_text(self.runner_id, "runner_id"))
        if _RUNNER_ID_PATTERN.fullmatch(self.runner_id) is None:
            raise ValueError(
                "runner_id must be lowercase kebab-case with letters, digits, and "
                f"hyphens only; got {self.runner_id!r}"
            )
        object.__setattr__(self, "model_family", require_text(self.model_family, "model_family"))
        object.__setattr__(
            self,
            "artifact_format",
            require_text(self.artifact_format, "artifact_format"),
        )
        object.__setattr__(self, "role", normalize_model_role(self.role))
        object.__setattr__(
            self,
            "model_status",
            normalize_model_status(self.model_status),
        )
        object.__setattr__(self, "intended_use", require_text(self.intended_use, "intended_use"))
        object.__setattr__(
            self,
            "training_domain",
            require_text(self.training_domain, "training_domain"),
        )
        records = tuple(
            require_text(record, "evaluation_record") for record in self.evaluation_records
        )
        object.__setattr__(self, "evaluation_records", records)
        aliases = tuple(require_text(alias, "alias") for alias in self.aliases)
        object.__setattr__(self, "aliases", aliases)
        if self.source_manifest_sha256 is not None:
            require_sha256(self.source_manifest_sha256, "source_manifest_sha256")
        if self.lineage is not None and not isinstance(self.lineage, TrainingLineage):
            raise TypeError("lineage must be a TrainingLineage or absent")

        if self.artifact_format not in ARTIFACT_FORMATS:
            raise ValueError(UNSUPPORTED_ARTIFACT_FORMAT_REFUSAL)
        if self.role not in MODEL_ROLES:
            raise ValueError(f"role must be one of {sorted(MODEL_ROLES)}, got {self.role!r}")
        if self.model_status not in MODEL_STATUSES:
            raise ValueError(
                "model_status must be one of "
                f"{sorted(MODEL_STATUSES)}, got {self.model_status!r}"
            )
        if self.role == "annotation_assist" and self.model_status != "annotation_assist_only":
            raise ValueError(
                "annotation_assist profiles must use model_status='annotation_assist_only'"
            )
        if (
            self.role in PROMOTED_ROLES or self.model_status in PROMOTED_MODEL_STATUSES
        ) and not self.evaluation_records:
            raise ValueError(
                f"{self.role}/{self.model_status} profiles require evaluation_records"
            )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "target_role": self.target_role,
            "runner_id": self.runner_id,
            "model_family": self.model_family,
            "artifact_format": self.artifact_format,
            "role": self.role,
            "model_status": self.model_status,
            "intended_use": self.intended_use,
            "training_domain": self.training_domain,
            "evaluation_records": list(self.evaluation_records),
            "aliases": list(self.aliases),
        }
        if self.source_manifest_sha256 is not None:
            payload["source_manifest_sha256"] = self.source_manifest_sha256
        if self.lineage is not None:
            payload["lineage"] = self.lineage.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ModelProfileEntry:
        if not isinstance(payload, Mapping):
            raise TypeError("model profile payload must be a mapping")
        raw_records = payload.get("evaluation_records", ())
        if raw_records is None:
            records: tuple[str, ...] = ()
        elif isinstance(raw_records, list | tuple):
            records = tuple(raw_records)
        else:
            raise TypeError("evaluation_records must be a list or tuple when present")
        raw_aliases = payload.get("aliases", ())
        if raw_aliases is None:
            aliases: tuple[str, ...] = ()
        elif isinstance(raw_aliases, list | tuple):
            aliases = tuple(raw_aliases)
        else:
            raise TypeError("aliases must be a list or tuple when present")
        profile_id = payload["profile_id"]
        if isinstance(profile_id, str):
            profile_id = current_conditioned_cilium_profile_id(profile_id)
        return cls(
            profile_id=profile_id,
            display_name=payload["display_name"],
            target_role=payload["target_role"],
            runner_id=payload["runner_id"],
            model_family=payload["model_family"],
            artifact_format=payload["artifact_format"],
            role=payload["role"],
            model_status=model_status_from_mapping(payload),
            intended_use=payload["intended_use"],
            training_domain=payload["training_domain"],
            evaluation_records=records,
            aliases=aliases,
            # Passed as read: a digest written as a YAML number is refused by
            # the digest check rather than turned into text that passes it.
            source_manifest_sha256=payload.get("source_manifest_sha256"),
            lineage=(
                None
                if payload.get("lineage") is None
                else TrainingLineage.from_dict(payload["lineage"])
            ),
        )


class ModelProfileRegistry:
    """Lookup table for model profiles that may use different artifact formats."""

    def __init__(self, entries: tuple[ModelProfileEntry, ...]):
        if not entries:
            raise ValueError("model profile registry must contain at least one entry")
        by_id: dict[str, ModelProfileEntry] = {}
        for entry in entries:
            if entry.profile_id in by_id:
                raise ValueError(f"duplicate model profile id: {entry.profile_id}")
            by_id[entry.profile_id] = entry
        self._by_id = by_id

    def require(self, profile_id: str) -> ModelProfileEntry:
        require_non_empty_text(profile_id, "profile_id")
        try:
            return self._by_id[profile_id]
        except KeyError as err:
            raise KeyError(f"unknown model profile: {profile_id}") from err

    def entries(self) -> tuple[ModelProfileEntry, ...]:
        return tuple(self._by_id[key] for key in sorted(self._by_id))


def builtin_model_profile_registry() -> ModelProfileRegistry:
    """Return built-in profile role declarations."""

    return ModelProfileRegistry(
        (
            ModelProfileEntry(
                profile_id="cellpose-sam-cpsam",
                display_name="Cellpose-SAM (pretrained)",
                target_role="nucleus",
                runner_id="cellpose-sam-cpsam",
                model_family="Cellpose-SAM",
                artifact_format="runner_builtin_default",
                role="comparison_candidate",
                model_status="comparison_only",
                intended_use=(
                    "Cellpose-SAM cpsam pretrained weights for nucleus "
                    "instance prediction; a benchmark candidate for the "
                    "paper baseline."
                ),
                training_domain=(
                    "Upstream Cellpose-SAM cpsam training set; not "
                    "fine-tuned on CiliaSCOPE data."
                ),
            ),
            ModelProfileEntry(
                profile_id="watershed-otsu-distance",
                display_name="Classical watershed",
                target_role="nucleus",
                runner_id="watershed-otsu-distance",
                model_family="Watershed",
                artifact_format="runner_builtin_default",
                role="comparison_candidate",
                model_status="comparison_only",
                intended_use=(
                    "Classical Otsu-thresholded distance-transform watershed "
                    "for nucleus instance prediction; the always-available "
                    "baseline that needs no model package."
                ),
                training_domain=(
                    "Procedural recipe with no training data; parameters "
                    "tuned on synthetic and Leica MICA 63x DAPI fields."
                ),
            ),
        )
    )


CONDITIONED_CILIUM_PROFILE_ID = "conditioned-cilium-twohead-annotated-corpus"
# The former id of the base conditioned-cilium profile, which an artifact or
# training job spec on disk may record. ``current_conditioned_cilium_profile_id``
# maps it to the current id; nothing writes it.
_LEGACY_CONDITIONED_CILIUM_PROFILE_IDS = {
    "conditioned-cilium-twohead-interim": CONDITIONED_CILIUM_PROFILE_ID,
}
CONDITIONED_CILIUM_DICECE_PROFILE_ID = "conditioned-cilium-twohead-dicece"
CONDITIONED_CILIUM_TOPOGRAPH_PROFILE_ID = "conditioned-cilium-twohead-topograph"
BASAL_PRIVILEGED_CILIUM_PROFILE_ID = "conditioned-cilium-basal-privileged-pilot"
CONDITIONED_CILIUM_RUNNER_ID = "conditioned-cilium-twohead"
NNUNET_CILIUM_RUNNER_ID = "nnunet-cilium"


def current_conditioned_cilium_profile_id(profile_id: str) -> str:
    """The current id for a conditioned-cilium profile id read from disk.

    The base profile's former id maps to its current id; every other id is
    returned unchanged.
    """

    return _LEGACY_CONDITIONED_CILIUM_PROFILE_IDS.get(profile_id, profile_id)


@dataclass(frozen=True)
class ConditionedCiliumProfile:
    """A registered multi-output cilium artifact and its provenance.

    Pairs the role-declaring :class:`ModelProfileEntry` with the artifact
    directory it resolves to and the provenance read from that artifact's
    ``model.yaml``. Provenance fields are complete or ``None``: a scratch
    artifact with no recorded training commit, fingerprint, or nucleus
    model id carries ``None``, never a placeholder.
    """

    entry: ModelProfileEntry
    artifact_dir: Path
    training_commit: str | None
    cilium_artifact_fingerprint: str | None
    nucleus_model_id: str | None


def build_conditioned_cilium_profile(
    artifact_dir: str | Path,
    *,
    profile_id: str | None = None,
    display_name: str | None = None,
    role: str = "local_intermediate",
    model_status: str = "local_only",
    intended_use: str | None = None,
    training_domain: str | None = None,
    evaluation_records: Sequence[str] = (),
) -> ConditionedCiliumProfile:
    """Register a trained multi-output cilium artifact as a cilium-role profile.

    Reads the artifact's ``model.yaml`` for provenance and builds a
    ``cilium`` profile entry whose source identity is the recorded artifact
    fingerprint (``None`` when the artifact does not carry one). By default
    this is a local scratch profile. Bundle assembly can pass an explicit
    ``profile_id`` and comparison status so more than one conditioned
    artifact can be packaged side by side.
    """
    artifact_dir = Path(artifact_dir)
    resolved_profile_id = profile_id or CONDITIONED_CILIUM_PROFILE_ID
    from .conditioned_artifacts import validate_conditioned_cilium_artifact

    manifest = read_yaml(artifact_dir / "model.yaml")
    has_recorded_fingerprint = (
        isinstance(manifest, Mapping)
        and manifest.get("cilium_artifact_fingerprint") is not None
    )
    validate_conditioned_cilium_artifact(
        artifact_dir,
        verify_hashes=has_recorded_fingerprint,
        expected_profile_id=resolved_profile_id,
        strict_ancestry=False,
    )
    assert isinstance(manifest, Mapping)
    fingerprint = manifest.get("cilium_artifact_fingerprint")
    fingerprint = None if fingerprint is None else str(fingerprint)
    training_commit = manifest.get("training_commit")
    training_commit = None if training_commit is None else str(training_commit)
    nucleus_model_id = manifest.get("nucleus_model_id")
    nucleus_model_id = None if nucleus_model_id is None else str(nucleus_model_id)

    prior_source = manifest.get("prior_source")
    if resolved_profile_id == BASAL_PRIVILEGED_CILIUM_PROFILE_ID:
        default_display_name = "Conditioned cilium with basal-body privileged input (pilot)"
        default_intended_use = (
            "Local pilot checkpoint for reviewed basal-body endpoint supervision "
            "with optional pericentrin input during training; run via the "
            "two-stage nucleus-then-cilium cascade."
        )
        default_training_domain = (
            "Current checkpoint corpus packages with human-reviewed basal-body "
            "records; predicted basal-body records are excluded from supervised "
            "base-endpoint loss."
        )
    elif prior_source == "ground_truth_ablation":
        default_display_name = "Conditioned multi-output cilium (ground-truth prior)"
        default_intended_use = (
            "Nucleus-conditioned multi-output cilium model for a "
            "ground-truth-prior ablation; not for cascade inference and not "
            "the paper cilium model."
        )
        default_training_domain = (
            "Locally trained on the annotated cilium corpus with ground-truth "
            "nucleus priors as an ablation; held-out-batch evaluation."
        )
    else:
        default_display_name = "Conditioned multi-output cilium (interim)"
        default_intended_use = (
            "Nucleus-conditioned multi-output cilium model; run via the "
            "two-stage nucleus-then-cilium cascade. The trained weights of "
            "this architecture are the interim annotation-assist "
            "checkpoints, not the paper cilium model."
        )
        default_training_domain = (
            "Locally trained on the annotated cilium corpus with out-of-fold "
            "predicted-nucleus priors; held-out-batch evaluation."
        )

    entry = ModelProfileEntry(
        profile_id=resolved_profile_id,
        display_name=display_name or default_display_name,
        target_role="cilium",
        runner_id=CONDITIONED_CILIUM_RUNNER_ID,
        model_family="ConditionedCiliumNet",
        artifact_format=CONDITIONED_CILIUM_ARTIFACT_FORMAT,
        role=role,
        model_status=model_status,
        intended_use=intended_use or default_intended_use,
        training_domain=training_domain or default_training_domain,
        evaluation_records=tuple(evaluation_records),
        source_manifest_sha256=fingerprint,
    )
    return ConditionedCiliumProfile(
        entry=entry,
        artifact_dir=artifact_dir,
        training_commit=training_commit,
        cilium_artifact_fingerprint=fingerprint,
        nucleus_model_id=nucleus_model_id,
    )


__all__ = [
    "ARTIFACT_FORMATS",
    "BASAL_PRIVILEGED_CILIUM_PROFILE_ID",
    "CONDITIONED_CILIUM_ARTIFACT_FORMAT",
    "CONDITIONED_CILIUM_DICECE_PROFILE_ID",
    "CONDITIONED_CILIUM_PROFILE_ID",
    "CONDITIONED_CILIUM_RUNNER_ID",
    "CONDITIONED_CILIUM_TOPOGRAPH_PROFILE_ID",
    "ConditionedCiliumProfile",
    "build_conditioned_cilium_profile",
    "current_conditioned_cilium_profile_id",
    "MODEL_PROFILE_FILENAME",
    "MODEL_ROLES",
    "ModelProfileEntry",
    "ModelProfileRegistry",
    "PROMOTED_MODEL_STATUSES",
    "PROMOTED_ROLES",
    "MODEL_STATUSES",
    "TARGET_ROLES",
    "builtin_model_profile_registry",
    "model_status_from_mapping",
    "normalize_model_role",
    "normalize_model_status",
]
