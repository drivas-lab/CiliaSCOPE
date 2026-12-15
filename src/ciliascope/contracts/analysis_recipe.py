"""Immutable scientific identity for an executable analysis recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from .serde import (
    ContractMixin,
    fingerprint_payload,
    freeze_yaml_mapping,
    thaw_yaml_mapping,
)
from ciliascope.hashing import sha256_of_file
from ciliascope.io.yaml_files import read_yaml
from .validators import (
    require_exact_keys,
    require_sha256,
    require_text,
)
from .analysis_endpoints import (
    EndpointCapabilityRequest,
    get_analysis_endpoint_declaration,
)

RecipeReleaseStatus = Literal["validated_reported", "workflow_check_only"]
VerificationComponentKind = Literal["measurement_producer", "reducer"]
EvidenceStatus = Literal["accepted"]

_RELEASE_STATUSES = frozenset({"validated_reported", "workflow_check_only"})
_COMPONENT_KINDS = frozenset({"measurement_producer", "reducer"})


def _require_hashed_paths(value: object, field_name: str) -> None:
    """Require a mapping of role name to the path and content hash of one file."""

    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"source_identity must carry a non-empty {field_name} mapping")
    for role, entry in value.items():
        owner = f"{field_name}.{role}"
        if not isinstance(entry, Mapping):
            raise TypeError(f"{owner} must be a mapping")
        require_exact_keys(entry, required={"path", "sha256"}, field_name=owner)
        require_text(entry["path"], f"{owner}.path")
        require_sha256(entry["sha256"], f"{owner}.sha256")


@dataclass(frozen=True)
class EndpointRecipeBinding:
    """One requested property, its producer semantics, and its reducer."""

    property_id: str
    endpoint_request: EndpointCapabilityRequest
    reducer_id: str
    reducer_version: str
    measurement_property_id: str
    measurement_producer_id: str
    measurement_producer_version: str
    eligibility_policy: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "property_id", require_text(self.property_id, "property_id"))
        if not isinstance(self.endpoint_request, EndpointCapabilityRequest):
            raise TypeError("endpoint_request must be an EndpointCapabilityRequest")
        object.__setattr__(self, "reducer_id", require_text(self.reducer_id, "reducer_id"))
        object.__setattr__(
            self,
            "reducer_version",
            require_text(self.reducer_version, "reducer_version"),
        )
        object.__setattr__(
            self,
            "measurement_property_id",
            require_text(self.measurement_property_id, "measurement_property_id"),
        )
        object.__setattr__(
            self,
            "measurement_producer_id",
            require_text(self.measurement_producer_id, "measurement_producer_id"),
        )
        object.__setattr__(
            self,
            "measurement_producer_version",
            require_text(
                self.measurement_producer_version,
                "measurement_producer_version",
            ),
        )
        policy = freeze_yaml_mapping(self.eligibility_policy, "eligibility_policy")
        if not policy:
            raise ValueError("eligibility_policy must be a complete non-empty snapshot")
        object.__setattr__(self, "eligibility_policy", policy)

        declaration = get_analysis_endpoint_declaration(self.endpoint_request.endpoint_id)
        if declaration.producer_property_id != self.measurement_property_id:
            raise ValueError(
                "measurement_property_id does not match the endpoint producer: "
                f"expected {declaration.producer_property_id!r}, got "
                f"{self.measurement_property_id!r}"
            )

    def to_dict(self) -> dict[str, object]:
        declaration = get_analysis_endpoint_declaration(self.endpoint_request.endpoint_id)
        return {
            "property_id": self.property_id,
            "endpoint_request": self.endpoint_request.to_dict(),
            "endpoint_contract_version": declaration.contract_version,
            "endpoint_contract_fingerprint": declaration.contract_fingerprint,
            "reducer_id": self.reducer_id,
            "reducer_version": self.reducer_version,
            "measurement_property_id": self.measurement_property_id,
            "measurement_producer_id": self.measurement_producer_id,
            "measurement_producer_version": self.measurement_producer_version,
            "eligibility_policy": thaw_yaml_mapping(self.eligibility_policy),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> EndpointRecipeBinding:
        required = {
            "property_id",
            "endpoint_request",
            "endpoint_contract_version",
            "endpoint_contract_fingerprint",
            "reducer_id",
            "reducer_version",
            "measurement_property_id",
            "measurement_producer_id",
            "measurement_producer_version",
            "eligibility_policy",
        }
        require_exact_keys(payload, required=required, field_name="endpoint recipe binding")
        request = payload["endpoint_request"]
        if not isinstance(request, Mapping):
            raise TypeError("endpoint_request must be a mapping")
        endpoint_request = EndpointCapabilityRequest.from_dict(request)
        declaration = get_analysis_endpoint_declaration(endpoint_request.endpoint_id)
        serialized_version = require_text(
            payload["endpoint_contract_version"],
            "endpoint_contract_version",
        )
        serialized_fingerprint = cast(str, payload["endpoint_contract_fingerprint"])
        require_sha256(serialized_fingerprint, "endpoint_contract_fingerprint")
        if serialized_version != declaration.contract_version:
            raise ValueError(
                "endpoint contract version does not match the current endpoint declaration"
            )
        if serialized_fingerprint != declaration.contract_fingerprint:
            raise ValueError(
                "endpoint contract fingerprint does not match the current endpoint declaration"
            )
        return cls(
            property_id=cast(str, payload["property_id"]),
            endpoint_request=endpoint_request,
            reducer_id=cast(str, payload["reducer_id"]),
            reducer_version=cast(str, payload["reducer_version"]),
            measurement_property_id=cast(str, payload["measurement_property_id"]),
            measurement_producer_id=cast(str, payload["measurement_producer_id"]),
            measurement_producer_version=cast(
                str,
                payload["measurement_producer_version"],
            ),
            eligibility_policy=cast(Mapping[str, object], payload["eligibility_policy"]),
        )


@dataclass(frozen=True)
class RecipeVerificationBinding:
    """Hash-bound evidence accepting one recipe component."""

    component_kind: VerificationComponentKind
    component_id: str
    component_version: str
    claim_id: str
    ledger_path: str
    ledger_entry_sha256: str
    evidence_status: EvidenceStatus
    evidence_artifact_path: str
    evidence_artifact_sha256: str
    source_identity: Mapping[str, object]

    def __post_init__(self) -> None:
        if self.component_kind not in _COMPONENT_KINDS:
            raise ValueError("component_kind must be 'measurement_producer' or 'reducer'")
        for field_name in (
            "component_id",
            "component_version",
            "claim_id",
            "ledger_path",
            "evidence_artifact_path",
        ):
            object.__setattr__(
                self,
                field_name,
                require_text(getattr(self, field_name), field_name),
            )
        require_sha256(self.ledger_entry_sha256, "ledger_entry_sha256")
        require_sha256(self.evidence_artifact_sha256, "evidence_artifact_sha256")
        if self.evidence_status != "accepted":
            raise ValueError("evidence_status must be 'accepted'")
        source_identity = freeze_yaml_mapping(self.source_identity, "source_identity")
        if not source_identity:
            raise ValueError("source_identity must be non-empty")
        object.__setattr__(self, "source_identity", source_identity)
        # Evidence is tied to a source tree by the content hash of every file it
        # was verified against, not by a commit id: a commit id names a history
        # that can be rewritten out from under the artifact, while the file
        # hashes stay true. The binding therefore has to carry both the
        # implementation files and the tests that discharged the claim, so no
        # binding can assert it was verified without naming what verified it.
        _require_hashed_paths(source_identity.get("implementation"), "implementation")
        _require_hashed_paths(source_identity.get("enforcing_tests"), "enforcing_tests")

    def scientific_payload(self) -> dict[str, object]:
        return {
            "component_kind": self.component_kind,
            "component_id": self.component_id,
            "component_version": self.component_version,
            "claim_id": self.claim_id,
            "ledger_entry_sha256": self.ledger_entry_sha256,
            "evidence_status": self.evidence_status,
            "evidence_artifact_sha256": self.evidence_artifact_sha256,
            "source_identity": thaw_yaml_mapping(self.source_identity),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "component_kind": self.component_kind,
            "component_id": self.component_id,
            "component_version": self.component_version,
            "claim_id": self.claim_id,
            "ledger_path": self.ledger_path,
            "ledger_entry_sha256": self.ledger_entry_sha256,
            "evidence_status": self.evidence_status,
            "evidence_artifact_path": self.evidence_artifact_path,
            "evidence_artifact_sha256": self.evidence_artifact_sha256,
            "source_identity": thaw_yaml_mapping(self.source_identity),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> RecipeVerificationBinding:
        required = {
            "component_kind",
            "component_id",
            "component_version",
            "claim_id",
            "ledger_path",
            "ledger_entry_sha256",
            "evidence_status",
            "evidence_artifact_path",
            "evidence_artifact_sha256",
            "source_identity",
        }
        require_exact_keys(payload, required=required, field_name="recipe verification binding")
        return cls(
            component_kind=cast(VerificationComponentKind, payload["component_kind"]),
            component_id=cast(str, payload["component_id"]),
            component_version=cast(str, payload["component_version"]),
            claim_id=cast(str, payload["claim_id"]),
            ledger_path=cast(str, payload["ledger_path"]),
            ledger_entry_sha256=cast(str, payload["ledger_entry_sha256"]),
            evidence_status=cast(EvidenceStatus, payload["evidence_status"]),
            evidence_artifact_path=cast(str, payload["evidence_artifact_path"]),
            evidence_artifact_sha256=cast(str, payload["evidence_artifact_sha256"]),
            source_identity=cast(Mapping[str, object], payload["source_identity"]),
        )


@dataclass(frozen=True)
class AnalysisRecipe(ContractMixin):
    """Complete immutable recipe snapshot for one analysis intent."""

    recipe_id: str
    recipe_version: str
    display_name: str
    release_status: RecipeReleaseStatus
    measurement_profile_fingerprint: str
    endpoint_bindings: tuple[EndpointRecipeBinding, ...]
    verification_bindings: tuple[RecipeVerificationBinding, ...]
    recipe_fingerprint: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("recipe_id", "recipe_version", "display_name"):
            object.__setattr__(
                self,
                field_name,
                require_text(getattr(self, field_name), field_name),
            )
        if self.release_status not in _RELEASE_STATUSES:
            raise ValueError(f"release_status must be one of {sorted(_RELEASE_STATUSES)}")
        require_sha256(
            self.measurement_profile_fingerprint,
            "measurement_profile_fingerprint",
        )
        endpoints = tuple(self.endpoint_bindings)
        if not endpoints:
            raise ValueError("endpoint_bindings must contain at least one endpoint")
        if not all(isinstance(binding, EndpointRecipeBinding) for binding in endpoints):
            raise TypeError("endpoint_bindings must contain EndpointRecipeBinding values")
        object.__setattr__(self, "endpoint_bindings", endpoints)
        self._require_unique_endpoints()

        verification = tuple(self.verification_bindings)
        if not all(isinstance(binding, RecipeVerificationBinding) for binding in verification):
            raise TypeError("verification_bindings must contain RecipeVerificationBinding values")
        object.__setattr__(self, "verification_bindings", verification)
        if self.release_status == "validated_reported":
            self._require_component_evidence()

        expected = fingerprint_payload(self.scientific_payload())
        if self.recipe_fingerprint is None:
            object.__setattr__(self, "recipe_fingerprint", expected)
        else:
            require_sha256(self.recipe_fingerprint, "recipe_fingerprint")
            if self.recipe_fingerprint != expected:
                raise ValueError("recipe_fingerprint does not match scientific payload")

    def _require_unique_endpoints(self) -> None:
        property_ids = [binding.property_id for binding in self.endpoint_bindings]
        duplicate_properties = sorted(
            value for value in set(property_ids) if property_ids.count(value) > 1
        )
        if duplicate_properties:
            raise ValueError(f"duplicate property_id binding(s): {duplicate_properties}")
        endpoint_ids = [binding.endpoint_request.endpoint_id for binding in self.endpoint_bindings]
        duplicate_endpoints = sorted(
            value for value in set(endpoint_ids) if endpoint_ids.count(value) > 1
        )
        if duplicate_endpoints:
            raise ValueError(f"duplicate endpoint_id binding(s): {duplicate_endpoints}")

    def _require_component_evidence(self) -> None:
        accepted = {
            (binding.component_kind, binding.component_id, binding.component_version)
            for binding in self.verification_bindings
            if binding.evidence_status == "accepted"
        }
        for endpoint in self.endpoint_bindings:
            producer = (
                "measurement_producer",
                endpoint.measurement_producer_id,
                endpoint.measurement_producer_version,
            )
            reducer = ("reducer", endpoint.reducer_id, endpoint.reducer_version)
            if producer not in accepted:
                raise ValueError(
                    f"measurement producer {endpoint.measurement_producer_id!r} "
                    "has no accepted verification binding"
                )
            if reducer not in accepted:
                raise ValueError(
                    f"reducer {endpoint.reducer_id!r} has no accepted verification binding"
                )

    def scientific_payload(self) -> dict[str, object]:
        return {
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "release_status": self.release_status,
            "measurement_profile_fingerprint": self.measurement_profile_fingerprint,
            "endpoint_bindings": [binding.to_dict() for binding in self.endpoint_bindings],
            "verification_bindings": [
                binding.scientific_payload() for binding in self.verification_bindings
            ],
        }

    def fingerprint(self) -> str:
        return fingerprint_payload(self.scientific_payload())

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "display_name": self.display_name,
            "release_status": self.release_status,
            "measurement_profile_fingerprint": self.measurement_profile_fingerprint,
            "endpoint_bindings": [binding.to_dict() for binding in self.endpoint_bindings],
            "verification_bindings": [binding.to_dict() for binding in self.verification_bindings],
            "recipe_fingerprint": self.recipe_fingerprint,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> AnalysisRecipe:
        required = {
            "recipe_id",
            "recipe_version",
            "display_name",
            "release_status",
            "measurement_profile_fingerprint",
            "endpoint_bindings",
            "verification_bindings",
            "recipe_fingerprint",
        }
        require_exact_keys(payload, required=required, field_name="analysis recipe")
        raw_endpoints = payload["endpoint_bindings"]
        raw_verification = payload["verification_bindings"]
        if not isinstance(raw_endpoints, (list, tuple)):
            raise TypeError("endpoint_bindings must be a list")
        if not isinstance(raw_verification, (list, tuple)):
            raise TypeError("verification_bindings must be a list")
        return cls(
            recipe_id=cast(str, payload["recipe_id"]),
            recipe_version=cast(str, payload["recipe_version"]),
            display_name=cast(str, payload["display_name"]),
            release_status=cast(RecipeReleaseStatus, payload["release_status"]),
            measurement_profile_fingerprint=cast(str, payload["measurement_profile_fingerprint"]),
            endpoint_bindings=tuple(
                EndpointRecipeBinding.from_dict(cast(Mapping[str, object], item))
                for item in raw_endpoints
            ),
            verification_bindings=tuple(
                RecipeVerificationBinding.from_dict(cast(Mapping[str, object], item))
                for item in raw_verification
            ),
            recipe_fingerprint=cast(str, payload["recipe_fingerprint"]),
        )


def validate_analysis_recipe_evidence(
    recipe: AnalysisRecipe,
    repo_root: str | Path,
) -> None:
    """Resolve every binding against its exact live ledger and artifact."""

    root = Path(repo_root)
    for binding in recipe.verification_bindings:
        ledger = read_yaml(root / binding.ledger_path)
        raw_claims = ledger.get("claims")
        if not isinstance(raw_claims, list):
            raise ValueError(f"{binding.ledger_path} does not contain a claims list")
        claims = [
            claim
            for claim in raw_claims
            if isinstance(claim, Mapping) and claim.get("id") == binding.claim_id
        ]
        if len(claims) != 1:
            raise ValueError(
                f"claim {binding.claim_id!r} must resolve exactly once in {binding.ledger_path}"
            )
        claim = cast(Mapping[str, object], claims[0])
        if claim.get("status") != "enforced":
            raise ValueError(f"claim {binding.claim_id!r} is not enforced")
        live_claim_hash = fingerprint_payload(dict(claim))
        if live_claim_hash != binding.ledger_entry_sha256:
            raise ValueError(f"claim {binding.claim_id!r} registered claim hash does not match")

        artifacts = claim.get("artifacts")
        if not isinstance(artifacts, list):
            raise ValueError(f"claim {binding.claim_id!r} has no registered artifacts")
        artifact_identity = {
            (entry.get("path"), entry.get("sha256"))
            for entry in artifacts
            if isinstance(entry, Mapping)
        }
        expected_artifact = (
            binding.evidence_artifact_path,
            binding.evidence_artifact_sha256,
        )
        if expected_artifact not in artifact_identity:
            raise ValueError(f"claim {binding.claim_id!r} does not register the bound artifact")
        artifact_path = root / binding.evidence_artifact_path
        if sha256_of_file(artifact_path) != binding.evidence_artifact_sha256:
            raise ValueError(f"claim {binding.claim_id!r} artifact hash does not match")
        artifact = read_yaml(artifact_path)
        if artifact.get("source_identity") != thaw_yaml_mapping(binding.source_identity):
            raise ValueError(f"claim {binding.claim_id!r} source identity does not match")
