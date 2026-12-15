"""Contract for trained conditioned-cilium cascade artifacts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.serde import fingerprint_payload
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml
from ciliascope.contracts.validators import (
    require_git_sha,
    require_sha256,
    require_text,
)
from ciliascope.contracts.base_target_representation import (
    BASE_TARGET_COORDINATE_HEATMAP_V1,
    BASE_TARGET_ENDPOINT_SIDE_V1,
    BASE_TARGET_REVIEWED_BASAL_BODY,
    BASE_TARGET_UNAVAILABLE_V1,
    resolve_base_target_representation,
    validate_base_target_policy_pair,
)
from ciliascope.contracts.code_provenance import CodeProvenance
from ciliascope.contracts.model_profiles import (
    BASAL_PRIVILEGED_CILIUM_PROFILE_ID,
    CONDITIONED_CILIUM_DICECE_PROFILE_ID,
    CONDITIONED_CILIUM_TOPOGRAPH_PROFILE_ID,
)

_MODEL_FAMILY = "ConditionedCiliumNet"
_PRIOR_SOURCES = frozenset(
    {"oof_predicted", "ground_truth_ablation", "full_corpus_predicted"}
)
_ARTIFACT_DERIVATIONS = frozenset(
    {"selected_checkpoint_state_dict", "post_fit_model_state"}
)
_CONDITIONED_VALIDATION_SCOPE = "whole_image"
_RESERVED_PROFILE_CONTRACTS = {
    CONDITIONED_CILIUM_DICECE_PROFILE_ID: {
        "seg_loss.kind": "dice_ce",
        "prior_source": "oof_predicted",
        "nucleus_prior_source_model_id": "nucleus-cpsam-combined-annotator-oof",
        "nucleus_model_id": "nucleus-cellpose-sam-v1",
    },
    CONDITIONED_CILIUM_TOPOGRAPH_PROFILE_ID: {
        "seg_loss.kind": "dice_ce_topograph",
        "prior_source": "full_corpus_predicted",
        "nucleus_prior_source_model_id": "nucleus-cellpose-sam-v1",
        "nucleus_model_id": "nucleus-cellpose-sam-v1",
    },
    BASAL_PRIVILEGED_CILIUM_PROFILE_ID: {
        "model_kwargs.in_channels": 4,
        "base_target_representation.version": "endpoint_side_v1",
        "basal_label_policy.base_target_policy": "reviewed_basal_body",
        "pericentrin_channel_policy.mode": "optional_zero_fill",
    },
}


class ConditionedCiliumArtifactError(ValueError):
    """A conditioned-cilium artifact is missing required identity."""


@dataclass(frozen=True)
class ConditionedCiliumArtifact:
    """A validated conditioned-cilium artifact directory."""

    model_dir: Path
    weights_path: Path
    weights_sha256: str | None
    artifact_fingerprint: str | None
    manifest_fingerprint: str
    code_provenance: CodeProvenance | None
    training_commit: str | None
    nucleus_model_id: str | None
    nucleus_prior_source_model_id: str | None
    prior_source: str | None
    loss_kind: str | None
    base_target_representation: dict[str, str]
    base_target_policy: str | None
    artifact_derivation: str | None
    initialized_from_artifact: dict[str, object] | None
    training_publication: dict[str, object] | None


def _contained_file(root: Path, raw_path: object, field_name: str) -> Path:
    relative = Path(require_text(raw_path, field_name))
    if relative.is_absolute() or ".." in relative.parts:
        raise ConditionedCiliumArtifactError(
            f"{field_name} must be a relative path inside the artifact directory"
        )
    root_resolved = root.resolve(strict=True)
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root_resolved):
        raise ConditionedCiliumArtifactError(
            f"{field_name} resolves outside the artifact directory"
        )
    if not path.is_file():
        raise ConditionedCiliumArtifactError(f"{field_name} is not a file: {relative}")
    return path


def _artifact_optional_text(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        return require_text(value, key)
    except (TypeError, ValueError) as err:
        raise ConditionedCiliumArtifactError(str(err)) from err


def _artifact_text(value: object, key: str) -> str:
    try:
        return require_text(value, key)
    except (TypeError, ValueError) as err:
        raise ConditionedCiliumArtifactError(str(err)) from err


def _loss_kind(payload: Mapping[str, object]) -> str | None:
    seg_loss = payload.get("seg_loss")
    if seg_loss is None:
        return None
    if not isinstance(seg_loss, Mapping):
        raise ConditionedCiliumArtifactError("seg_loss must be a mapping")
    return _artifact_optional_text(seg_loss, "kind")


def _validate_reserved_profile_contract(
    profile_id: str | None,
    *,
    payload: Mapping[str, object],
    loss_kind: str | None,
    prior_source: str | None,
    nucleus_prior_source_model_id: str | None,
    nucleus_model_id: str | None,
) -> None:
    contract = _RESERVED_PROFILE_CONTRACTS.get(profile_id)
    if contract is None:
        return
    observed = {
        "seg_loss.kind": loss_kind,
        "prior_source": prior_source,
        "nucleus_prior_source_model_id": nucleus_prior_source_model_id,
        "nucleus_model_id": nucleus_model_id,
    }
    for field_name, expected in contract.items():
        actual = observed.get(field_name, _nested_value(payload, field_name))
        if actual != expected:
            raise ConditionedCiliumArtifactError(
                f"reserved profile {profile_id!r} requires {field_name} "
                f"to be {expected!r}, got {actual!r}"
            )
    if profile_id == BASAL_PRIVILEGED_CILIUM_PROFILE_ID:
        dropout = _nested_value(
            payload,
            "pericentrin_channel_policy.dropout_probability",
        )
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(float(dropout))
            or not 0.0 <= float(dropout) <= 1.0
        ):
            raise ConditionedCiliumArtifactError(
                "reserved basal profile requires "
                "pericentrin_channel_policy.dropout_probability in [0, 1]"
            )


def _nested_value(payload: Mapping[str, object], field_name: str) -> object:
    value: object = payload
    for part in field_name.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def _validate_training_commit(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return require_git_sha(value, "training_commit")
    except (TypeError, ValueError) as err:
        raise ConditionedCiliumArtifactError(str(err)) from err


def validate_conditioned_initialization_ancestry(
    value: object,
    *,
    strict: bool = True,
) -> dict[str, object] | None:
    """Check an artifact's ``initialized_from_artifact`` warm-start record; ``None`` when absent."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ConditionedCiliumArtifactError(
            "initialized_from_artifact must be a mapping"
        )
    ancestry = dict(value)
    if any(not isinstance(key, str) for key in ancestry):
        raise ConditionedCiliumArtifactError(
            "initialized_from_artifact field names must be strings"
        )
    if ancestry.get("mode") == "from_scratch":
        if ancestry != {"mode": "from_scratch"}:
            raise ConditionedCiliumArtifactError(
                "from_scratch initialization provenance may contain only mode"
            )
        return ancestry
    if not strict:
        # Warm-start ancestry is informational: nothing at read time is derived
        # from it, so an artifact whose ancestry schema differs from this field
        # set must still load, register, and run. The recorded provenance is
        # preserved verbatim rather than rejected over a metadata-only mismatch.
        # Freshly authored artifacts are validated strictly at the write site.
        return ancestry
    allowed = {
        "mode",
        "artifact_kind",
        "model_family",
        "artifact_fingerprint",
        "artifact_manifest_fingerprint",
        "weights_sha256",
        "profile_fingerprint",
        "profile_id",
        "training_commit",
        "prior_source",
    }
    unknown = sorted(set(ancestry) - allowed)
    if unknown:
        raise ConditionedCiliumArtifactError(
            "initialized_from_artifact has unsupported fields: "
            + ", ".join(unknown)
        )
    required_text = {
        "mode": "from_model_artifact",
        "artifact_kind": "conditioned_cilium",
        "model_family": _MODEL_FAMILY,
    }
    for field_name, expected in required_text.items():
        observed = _artifact_text(
            ancestry.get(field_name),
            f"initialized_from_artifact.{field_name}",
        )
        if observed != expected:
            raise ConditionedCiliumArtifactError(
                f"initialized_from_artifact.{field_name} must be "
                f"{expected!r}, got {observed!r}"
            )
    for field_name in (
        "artifact_fingerprint",
        "artifact_manifest_fingerprint",
        "weights_sha256",
        "profile_fingerprint",
    ):
        observed = _artifact_text(
            ancestry.get(field_name),
            f"initialized_from_artifact.{field_name}",
        )
        try:
            require_sha256(observed, f"initialized_from_artifact.{field_name}")
        except ValueError as err:
            raise ConditionedCiliumArtifactError(str(err)) from err
    if ancestry["artifact_fingerprint"] != ancestry["weights_sha256"]:
        raise ConditionedCiliumArtifactError(
            "initialized_from_artifact.artifact_fingerprint must match "
            "initialized_from_artifact.weights_sha256"
        )
    _artifact_text(
        ancestry.get("profile_id"),
        "initialized_from_artifact.profile_id",
    )
    if "training_commit" in ancestry:
        _validate_training_commit(
            _artifact_text(ancestry["training_commit"], "training_commit")
        )
    if "prior_source" in ancestry:
        prior_source = _artifact_text(ancestry["prior_source"], "prior_source")
        if prior_source not in _PRIOR_SOURCES:
            raise ConditionedCiliumArtifactError(
                "initialized_from_artifact.prior_source must be one of "
                f"{sorted(_PRIOR_SOURCES)}, got {prior_source!r}"
            )
    return ancestry


def _validate_training_publication(
    value: object,
    *,
    artifact_held_out_group: str | None,
) -> dict[str, object] | None:
    """Validate the compact scientific record retained with an installed model."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ConditionedCiliumArtifactError(
            "training_publication must be a mapping"
        )
    publication = dict(value)
    if any(not isinstance(key, str) for key in publication):
        raise ConditionedCiliumArtifactError(
            "training_publication field names must be strings"
        )
    required = {
        "dataset_fingerprint",
        "split_fingerprint",
        "method_fingerprint",
        "initialization_fingerprint",
        "initialization_provenance",
        "job_fingerprint",
        "checkpoint_monitor",
        "checkpoint_mode",
        "checkpoint_score",
        "checkpoint_epoch",
        "checkpoint_sha256",
        "artifact_derivation",
        "evaluation",
    }
    allowed = required | {"origin_job_fingerprint"}
    missing = sorted(required - set(publication))
    if missing:
        raise ConditionedCiliumArtifactError(
            "training_publication is missing fields: " + ", ".join(missing)
        )
    unknown = sorted(set(publication) - allowed)
    if unknown:
        raise ConditionedCiliumArtifactError(
            "training_publication has unsupported fields: " + ", ".join(unknown)
        )
    for field_name in (
        "dataset_fingerprint",
        "split_fingerprint",
        "method_fingerprint",
        "initialization_fingerprint",
        "job_fingerprint",
        "checkpoint_sha256",
    ):
        try:
            require_sha256(
                _artifact_text(publication[field_name], field_name),
                f"training_publication.{field_name}",
            )
        except ValueError as err:
            raise ConditionedCiliumArtifactError(str(err)) from err
    if "origin_job_fingerprint" in publication:
        try:
            require_sha256(
                _artifact_text(
                    publication["origin_job_fingerprint"],
                    "origin_job_fingerprint",
                ),
                "training_publication.origin_job_fingerprint",
            )
        except ValueError as err:
            raise ConditionedCiliumArtifactError(str(err)) from err
    initialization = publication["initialization_provenance"]
    if not isinstance(initialization, Mapping):
        raise ConditionedCiliumArtifactError(
            "training_publication.initialization_provenance must be a mapping"
        )
    if (
        fingerprint_payload(dict(initialization))
        != publication["initialization_fingerprint"]
    ):
        raise ConditionedCiliumArtifactError(
            "training_publication initialization_fingerprint does not match "
            "initialization_provenance"
        )
    monitor = _artifact_text(
        publication["checkpoint_monitor"],
        "training_publication.checkpoint_monitor",
    )
    publication["checkpoint_monitor"] = monitor
    mode = _artifact_text(
        publication["checkpoint_mode"],
        "training_publication.checkpoint_mode",
    )
    if mode not in {"min", "max"}:
        raise ConditionedCiliumArtifactError(
            "training_publication.checkpoint_mode must be 'min' or 'max'"
        )
    score = publication["checkpoint_score"]
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
    ):
        raise ConditionedCiliumArtifactError(
            "training_publication.checkpoint_score must be finite"
        )
    epoch = publication["checkpoint_epoch"]
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ConditionedCiliumArtifactError(
            "training_publication.checkpoint_epoch must be a non-negative integer"
        )
    if publication["artifact_derivation"] != "selected_checkpoint_state_dict":
        raise ConditionedCiliumArtifactError(
            "training_publication.artifact_derivation must be "
            "'selected_checkpoint_state_dict'"
        )
    evaluation = publication["evaluation"]
    if not isinstance(evaluation, Mapping):
        raise ConditionedCiliumArtifactError(
            "training_publication.evaluation must be a mapping"
        )
    if any(not isinstance(key, str) for key in evaluation):
        raise ConditionedCiliumArtifactError(
            "training_publication.evaluation field names must be strings"
        )
    unknown_evaluation = sorted(
        set(evaluation) - {"metrics", "validation_scope", "held_out_group"}
    )
    if unknown_evaluation:
        raise ConditionedCiliumArtifactError(
            "training_publication.evaluation has unsupported fields: "
            + ", ".join(unknown_evaluation)
        )
    missing_evaluation = sorted(
        {"metrics", "validation_scope", "held_out_group"} - set(evaluation)
    )
    if missing_evaluation:
        raise ConditionedCiliumArtifactError(
            "training_publication.evaluation is missing: "
            + ", ".join(missing_evaluation)
        )
    validation_scope = _artifact_text(
        evaluation["validation_scope"],
        "training_publication.evaluation.validation_scope",
    )
    if validation_scope != _CONDITIONED_VALIDATION_SCOPE:
        raise ConditionedCiliumArtifactError(
            "training_publication.evaluation.validation_scope must be "
            f"{_CONDITIONED_VALIDATION_SCOPE!r}"
        )
    held_out_group = _artifact_text(
        evaluation["held_out_group"],
        "training_publication.evaluation.held_out_group",
    )
    if artifact_held_out_group is None:
        raise ConditionedCiliumArtifactError(
            "training_publication requires artifact held_out_group"
        )
    if held_out_group != artifact_held_out_group:
        raise ConditionedCiliumArtifactError(
            "training_publication.evaluation.held_out_group does not match "
            "artifact held_out_group"
        )
    metrics = evaluation.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        raise ConditionedCiliumArtifactError(
            "training_publication.evaluation.metrics must be a non-empty mapping"
        )
    for metric_name, metric_value in metrics.items():
        _artifact_text(metric_name, "training_publication metric name")
        if (
            isinstance(metric_value, bool)
            or not isinstance(metric_value, (int, float))
            or not math.isfinite(float(metric_value))
        ):
            raise ConditionedCiliumArtifactError(
                "training_publication evaluation metrics must be finite numbers"
            )
    return publication


def validate_conditioned_cilium_artifact(
    artifact_dir: str | Path,
    *,
    verify_hashes: bool = True,
    expected_artifact_fingerprint: str | None = None,
    expected_weights_sha256: str | None = None,
    expected_profile_id: str | None = None,
    strict_ancestry: bool = True,
) -> ConditionedCiliumArtifact:
    """Validate a conditioned-cilium cascade artifact.

    The conditioned cascade uses its own manifest, consumed by
    ``ConditionedCiliumRunner``, so registration and release checks
    validate the fields that make the cascade reproducible: model family,
    contained weights path, recorded prior source, training commit when
    present, and the weight SHA256.

    ``strict_ancestry`` governs only the informational ``initialized_from_artifact``
    warm-start provenance block. Authoring or publishing a fresh artifact keeps it
    ``True`` so the recorded ancestry conforms to the schema. Read paths that load
    an already-produced artifact to run, register, or identify it pass ``False``,
    so an artifact whose ancestry schema differs still loads instead of being
    rejected over metadata that read time never consults.
    """

    artifact_dir = Path(artifact_dir)
    if not artifact_dir.is_dir():
        raise ConditionedCiliumArtifactError(
            f"conditioned cilium artifact directory does not exist: {artifact_dir}"
        )
    manifest_path = artifact_dir / "model.yaml"
    if not manifest_path.is_file():
        raise ConditionedCiliumArtifactError(
            f"conditioned cilium artifact is missing {manifest_path}"
        )
    payload = read_yaml(manifest_path)
    if not isinstance(payload, Mapping):
        raise ConditionedCiliumArtifactError("model.yaml must contain a mapping")
    model_family = _artifact_text(payload.get("model_family"), "model_family")
    if model_family != _MODEL_FAMILY:
        raise ConditionedCiliumArtifactError(
            f"model_family must be {_MODEL_FAMILY!r}, got {model_family!r}"
        )
    model_kwargs = payload.get("model_kwargs")
    if not isinstance(model_kwargs, Mapping):
        raise ConditionedCiliumArtifactError("model_kwargs must be a mapping")
    _artifact_text(payload.get("prior_representation"), "prior_representation")
    _artifact_text(payload.get("normalization_scheme"), "normalization_scheme")

    prior_source = _artifact_optional_text(payload, "prior_source")
    if prior_source is not None and prior_source not in _PRIOR_SOURCES:
        raise ConditionedCiliumArtifactError(
            f"prior_source must be one of {sorted(_PRIOR_SOURCES)}, got {prior_source!r}"
        )
    training_commit = _validate_training_commit(_artifact_optional_text(payload, "training_commit"))
    training_release_id = _artifact_optional_text(payload, "training_release_id")
    if training_release_id is not None:
        require_sha256(training_release_id, "training_release_id")
    raw_code_provenance = payload.get("code_provenance")
    if raw_code_provenance is None:
        code_provenance = None
    elif not isinstance(raw_code_provenance, Mapping):
        raise ConditionedCiliumArtifactError("code_provenance must be a mapping")
    else:
        try:
            code_provenance = CodeProvenance.from_dict(dict(raw_code_provenance))
        except (KeyError, TypeError, ValueError) as err:
            raise ConditionedCiliumArtifactError(f"invalid code_provenance: {err}") from err
        if training_commit is not None and training_commit != code_provenance.training_commit_sha:
            raise ConditionedCiliumArtifactError(
                "training_commit does not match code_provenance.training_commit_sha"
            )
    nucleus_model_id = _artifact_optional_text(payload, "nucleus_model_id")
    nucleus_prior_source_model_id = _artifact_optional_text(
        payload, "nucleus_prior_source_model_id"
    )
    loss_kind = _loss_kind(payload)
    artifact_derivation = _artifact_optional_text(payload, "artifact_derivation")
    if artifact_derivation is not None and artifact_derivation not in _ARTIFACT_DERIVATIONS:
        raise ConditionedCiliumArtifactError(
            "artifact_derivation must be one of "
            f"{sorted(_ARTIFACT_DERIVATIONS)}, got {artifact_derivation!r}"
        )
    initialized_from_artifact = validate_conditioned_initialization_ancestry(
        payload.get("initialized_from_artifact"),
        strict=strict_ancestry,
    )
    if initialized_from_artifact == {"mode": "from_scratch"}:
        raise ConditionedCiliumArtifactError(
            "initialized_from_artifact must be absent for from_scratch training"
        )
    held_out_group = _artifact_optional_text(payload, "held_out_group")
    training_publication = _validate_training_publication(
        payload.get("training_publication"),
        artifact_held_out_group=held_out_group,
    )
    _validate_reserved_profile_contract(
        expected_profile_id,
        payload=payload,
        loss_kind=loss_kind,
        prior_source=prior_source,
        nucleus_prior_source_model_id=nucleus_prior_source_model_id,
        nucleus_model_id=nucleus_model_id,
    )
    try:
        base_target_representation = resolve_base_target_representation(payload)
    except ValueError as err:
        raise ConditionedCiliumArtifactError(str(err)) from err
    raw_base_target_policy = _nested_value(payload, "basal_label_policy.base_target_policy")
    base_target_policy = (
        None
        if raw_base_target_policy is None
        else _artifact_text(raw_base_target_policy, "basal_label_policy.base_target_policy")
    )
    representation_version = base_target_representation["version"]
    if base_target_policy is not None:
        try:
            validate_base_target_policy_pair(base_target_policy, representation_version)
        except ValueError as err:
            raise ConditionedCiliumArtifactError(str(err)) from err
    elif representation_version == BASE_TARGET_ENDPOINT_SIDE_V1:
        # An endpoint-side artifact carrying no explicit policy admits only one,
        # so its closed representation identifies the reviewed-basal policy
        # without ambiguity.
        base_target_policy = BASE_TARGET_REVIEWED_BASAL_BODY
    elif representation_version != BASE_TARGET_COORDINATE_HEATMAP_V1:
        name = (
            "unavailable"
            if representation_version == BASE_TARGET_UNAVAILABLE_V1
            else representation_version
        )
        raise ConditionedCiliumArtifactError(
            f"{name} base_target_representation requires basal_label_policy.base_target_policy"
        )

    fingerprint = _artifact_optional_text(payload, "cilium_artifact_fingerprint")
    if fingerprint is not None:
        require_sha256(fingerprint, "cilium_artifact_fingerprint")
    elif (
        verify_hashes
        or expected_artifact_fingerprint is not None
        or expected_weights_sha256 is not None
    ):
        raise ConditionedCiliumArtifactError(
            "cilium_artifact_fingerprint is required for hash verification"
        )
    if expected_artifact_fingerprint is not None:
        expected_artifact_fingerprint = require_text(
            expected_artifact_fingerprint,
            "expected_artifact_fingerprint",
        )
        require_sha256(expected_artifact_fingerprint, "expected_artifact_fingerprint")
        if fingerprint != expected_artifact_fingerprint:
            raise ConditionedCiliumArtifactError(
                "artifact_fingerprint does not match conditioned cilium artifact"
            )
    if expected_weights_sha256 is not None:
        expected_weights_sha256 = require_text(
            expected_weights_sha256,
            "expected_weights_sha256",
        )
        require_sha256(expected_weights_sha256, "expected_weights_sha256")
        if fingerprint != expected_weights_sha256:
            raise ConditionedCiliumArtifactError(
                "weights_sha256 does not match conditioned cilium artifact"
            )

    weights_path = _contained_file(
        artifact_dir,
        payload.get("weights_path"),
        "weights_path",
    )
    weights_sha256 = fingerprint
    if verify_hashes:
        weights_sha256 = sha256_of_file(weights_path)
        if weights_sha256 != fingerprint:
            raise ConditionedCiliumArtifactError(
                "weights sha256 does not match cilium_artifact_fingerprint"
            )
        if expected_weights_sha256 is not None and weights_sha256 != expected_weights_sha256:
            raise ConditionedCiliumArtifactError(
                "weights_sha256 does not match conditioned cilium weights"
            )

    return ConditionedCiliumArtifact(
        model_dir=artifact_dir,
        weights_path=weights_path,
        weights_sha256=weights_sha256,
        artifact_fingerprint=fingerprint,
        manifest_fingerprint=fingerprint_payload(dict(payload)),
        code_provenance=code_provenance,
        training_commit=training_commit,
        nucleus_model_id=nucleus_model_id,
        nucleus_prior_source_model_id=nucleus_prior_source_model_id,
        prior_source=prior_source,
        loss_kind=loss_kind,
        base_target_representation=base_target_representation,
        base_target_policy=base_target_policy,
        artifact_derivation=artifact_derivation,
        initialized_from_artifact=initialized_from_artifact,
        training_publication=training_publication,
    )


__all__ = [
    "ConditionedCiliumArtifact",
    "ConditionedCiliumArtifactError",
    "validate_conditioned_initialization_ancestry",
    "validate_conditioned_cilium_artifact",
]
