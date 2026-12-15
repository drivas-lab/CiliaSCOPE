"""Validate packaged nnU-Net v2 cilium artifacts without importing model runtimes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ciliascope.contracts.base_target_representation import (
    BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1,
    BASE_TARGET_ENDPOINT_SIDE_V1,
)
from ciliascope.contracts.checkpoint_attestation import (
    BASIS_RECORDED_DIGEST,
    BASIS_RETURN_MANIFEST,
    CHECKPOINT_ATTESTATION_BASES,
)
from ciliascope.contracts.validators import require_sha256
from ciliascope.contracts.model_profiles import NNUNET_CILIUM_ARTIFACT_FORMAT
from ciliascope.hashing import sha256_of_file
from ciliascope.io.formats.nnunet_derived_channels import (
    DerivedChannel,
    derived_channels_beside,
    is_no_norm_channel_name,
    parse_derived_channels,
    require_derived_channels_match,
)
from ciliascope.io.yaml_files import read_yaml_document
from ciliascope.knowledge.markers import DERIVED_PRIOR_MARKER_ID

MODEL_MANIFEST_FILENAME = "model_manifest.yaml"
NNUNET_RESULTS_DIRNAME = "nnUNet_results"
_DEFAULT_CHANNEL_ORDER = ("dapi", "arl13b")
_ACTUB_BRANCH_TRAINERS = frozenset(
    {"nnUNetTrainerAcTubBranch", "nnUNetTrainerAcTubBranchLC"}
)
_SUPPORTED_FILE_ENDING = ".nii.gz"
_SUPPORTED_READER = "NibabelIO"

# Required identity: which trained fold to run and the nnU-Net version it was
# trained with. ``training_commit`` is optional, and omitted when absent rather
# than filled with a placeholder: provenance is complete or absent.
_REQUIRED_MANIFEST_FIELDS = (
    "dataset_id",
    "nnunet_configuration",
    "fold",
    "trainer_name",
    "plans_identifier",
    "checkpoint_name",
    "checkpoint_sha256",
    "nnunet_package_version",
)
# Everything else a manifest may carry. A key outside both sets is refused
# rather than dropped, so a field a writer believed in cannot vanish on read;
# training lineage belongs on the profile entry, not here.
_OPTIONAL_MANIFEST_FIELDS = frozenset(
    {
        "training_commit",
        "channel_order",
        "nucleus_role",
        "cilium_role",
        "secondary_cilium_role",
        "cilium_label",
        "dataset_json_sha256",
        "plans_sha256",
        "held_out_evaluation",
        "auxiliary_heads",
        "derived_from",
        "checkpoint_attestation",
        "nucleus_prior",
        "ensemble_checkpoints",
        "derived_channels",
        "trained_model_folder",
    }
)

_PRIOR_REPRESENTATIONS = frozenset({"binary", "distance", "decay_outside"})
_NUCLEUS_PRIOR_FIELDS = frozenset({"channel_name", "representation", "decay_sigma_um"})
_ENSEMBLE_CHECKPOINT_FIELDS = frozenset({"path", "sha256", "seed", "source_checkpoint_sha256"})

#: The auxiliary heads an nnU-Net multi-head network can carry, by the name the
#: manifest lists them under: the base-endpoint head and the nucleus-distance head.
AUXILIARY_HEAD_BASE = "base"
AUXILIARY_HEAD_NAMES = frozenset({AUXILIARY_HEAD_BASE, "nucleus_distance"})
#: The base targets an nnU-Net base head can be decoded from. Only the
#: endpoint-side targets have a decode: the head scores the two ends of each
#: cilium's centreline. The reviewed-only and the attested target differ in
#: which base coordinates supervised training, not in what the head outputs,
#: so one decode serves both.
_DECODABLE_BASE_TARGETS = frozenset(
    {BASE_TARGET_ENDPOINT_SIDE_V1, BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1}
)


class NnUnetCiliumArtifactError(ValueError):
    """A packaged nnU-Net cilium model artifact is malformed."""


@dataclass(frozen=True)
class AuxiliaryHeads:
    """Supervised auxiliary heads declared in ``model_manifest.yaml``. Lists
    ``supervised`` head names from ``AUXILIARY_HEAD_NAMES`` and requires a decodable
    ``base_target_representation`` iff ``"base"`` is supervised. Unsupervised heads
    are untrained noise and must never be read.
    """

    supervised: frozenset[str]
    base_target_representation: str | None = None

    @classmethod
    def from_mapping(cls, payload: object) -> AuxiliaryHeads:
        """Parse and validate the ``auxiliary_heads`` mapping, raising
        ``NnUnetCiliumArtifactError`` on invalid schema.

        Rejects unknown keys, duplicate or unknown head names, missing or undecodable
        ``base_target_representation`` when ``"base"`` is supervised, or a
        representation set without ``"base"``.
        """
        if not isinstance(payload, Mapping):
            raise NnUnetCiliumArtifactError("auxiliary_heads must be a mapping")
        unknown_keys = sorted(set(payload) - {"supervised", "base_target_representation"})
        if unknown_keys:
            raise NnUnetCiliumArtifactError(
                f"auxiliary_heads has unknown fields {unknown_keys}"
            )
        raw = payload.get("supervised")
        if isinstance(raw, str) or not isinstance(raw, Sequence):
            raise NnUnetCiliumArtifactError(
                "auxiliary_heads.supervised must list the heads training supervised"
            )
        supervised = [str(name) for name in raw]
        unknown = sorted(set(supervised) - AUXILIARY_HEAD_NAMES)
        if unknown:
            raise NnUnetCiliumArtifactError(
                f"auxiliary_heads.supervised names unknown heads {unknown}; "
                f"known heads are {sorted(AUXILIARY_HEAD_NAMES)}"
            )
        if len(set(supervised)) != len(supervised):
            raise NnUnetCiliumArtifactError(
                "auxiliary_heads.supervised lists a head more than once"
            )
        representation = payload.get("base_target_representation")
        if AUXILIARY_HEAD_BASE in supervised:
            if representation is None:
                raise NnUnetCiliumArtifactError(
                    "auxiliary_heads supervises the base head but names no "
                    "base_target_representation, so its output cannot be decoded"
                )
            if str(representation) not in _DECODABLE_BASE_TARGETS:
                raise NnUnetCiliumArtifactError(
                    f"auxiliary_heads.base_target_representation {representation!r} has "
                    f"no decode; supported: {sorted(_DECODABLE_BASE_TARGETS)}"
                )
        elif representation is not None:
            raise NnUnetCiliumArtifactError(
                "auxiliary_heads names a base_target_representation but does not "
                "list the base head as supervised"
            )
        return cls(
            supervised=frozenset(supervised),
            base_target_representation=(
                None if representation is None else str(representation)
            ),
        )

    def to_mapping(self) -> dict[str, object]:
        """The block as written in a manifest, heads sorted by name."""
        payload: dict[str, object] = {"supervised": sorted(self.supervised)}
        if self.base_target_representation is not None:
            payload["base_target_representation"] = self.base_target_representation
        return payload

    @property
    def supervises_base(self) -> bool:
        """Whether the base head is among the supervised heads."""
        return AUXILIARY_HEAD_BASE in self.supervised


_DERIVED_FROM_FIELDS = frozenset({"source_checkpoint_sha256", "removed_tensors", "reason"})


@dataclass(frozen=True)
class DerivedCheckpoint:
    """Provenance of a packed checkpoint pruned from a training checkpoint. Records
    ``source_checkpoint_sha256``, sorted ``removed_tensors``, and ``reason``. All
    remaining tensors are unchanged from the source.
    """

    source_checkpoint_sha256: str
    removed_tensors: tuple[str, ...]
    reason: str

    @classmethod
    def from_mapping(cls, payload: object) -> DerivedCheckpoint:
        """Parse the ``derived_from`` mapping, raising ``NnUnetCiliumArtifactError`` on
        missing, unknown, or invalid fields.

        Requires a valid SHA-256 digest, a non-empty list of unique tensor names, and
        a non-blank ``reason``.
        """
        if not isinstance(payload, Mapping):
            raise NnUnetCiliumArtifactError("derived_from must be a mapping")
        unknown = sorted(set(payload) - _DERIVED_FROM_FIELDS)
        if unknown:
            raise NnUnetCiliumArtifactError(f"derived_from has unknown fields {unknown}")
        missing = sorted(_DERIVED_FROM_FIELDS - set(payload))
        if missing:
            raise NnUnetCiliumArtifactError(f"derived_from is missing {missing}")
        source = str(payload["source_checkpoint_sha256"])
        try:
            require_sha256(source, "derived_from.source_checkpoint_sha256")
        except ValueError as err:
            raise NnUnetCiliumArtifactError(str(err)) from err
        removed = payload["removed_tensors"]
        if isinstance(removed, str) or not isinstance(removed, Sequence) or not removed:
            raise NnUnetCiliumArtifactError(
                "derived_from.removed_tensors must list the tensors left out"
            )
        names = [str(name) for name in removed]
        if any(not name.strip() for name in names) or len(set(names)) != len(names):
            raise NnUnetCiliumArtifactError(
                "derived_from.removed_tensors must name each tensor once"
            )
        reason = payload["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise NnUnetCiliumArtifactError(
                "derived_from.reason must say why the tensors were left out"
            )
        return cls(
            source_checkpoint_sha256=source,
            removed_tensors=tuple(sorted(names)),
            reason=reason,
        )

    def to_mapping(self) -> dict[str, object]:
        """The block as written in a manifest."""
        return {
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "removed_tensors": list(self.removed_tensors),
            "reason": self.reason,
        }


_ATTESTATION_FIELDS = frozenset({"basis", "checkpoint_sha256", "recorded_checkpoint_sha256"})
_RETURN_MANIFEST_FIELDS = frozenset({"return_manifest", "return_manifest_sha256"})


@dataclass(frozen=True)
class AttestedCheckpoint:
    """Provenance linking a pack's checkpoint to its training record.

    ``basis`` is ``"recorded_digest"`` (equal digests) or ``"return_manifest"``
    (unequal digests with ``return_manifest`` path and ``return_manifest_sha256``
    vouching for the optimizer-stripped copy).
    """

    basis: str
    checkpoint_sha256: str
    recorded_checkpoint_sha256: str
    return_manifest: str | None = None
    return_manifest_sha256: str | None = None

    @classmethod
    def from_mapping(cls, payload: object) -> AttestedCheckpoint:
        """Parse ``checkpoint_attestation``, raising ``NnUnetCiliumArtifactError`` on
        invalid schema or basis rules.

        Enforces equal digests with no return-manifest fields for
        ``"recorded_digest"``, and distinct digests with both return-manifest fields
        and valid SHA-256 digests for ``"return_manifest"``.
        """
        if not isinstance(payload, Mapping):
            raise NnUnetCiliumArtifactError("checkpoint_attestation must be a mapping")
        unknown = sorted(set(payload) - _ATTESTATION_FIELDS - _RETURN_MANIFEST_FIELDS)
        if unknown:
            raise NnUnetCiliumArtifactError(
                f"checkpoint_attestation has unknown fields {unknown}"
            )
        missing = sorted(_ATTESTATION_FIELDS - set(payload))
        if missing:
            raise NnUnetCiliumArtifactError(f"checkpoint_attestation is missing {missing}")
        basis = str(payload["basis"])
        if basis not in CHECKPOINT_ATTESTATION_BASES:
            raise NnUnetCiliumArtifactError(
                f"checkpoint_attestation.basis {basis!r} is not one of "
                f"{sorted(CHECKPOINT_ATTESTATION_BASES)}"
            )
        file_sha256 = str(payload["checkpoint_sha256"])
        recorded = str(payload["recorded_checkpoint_sha256"])
        try:
            require_sha256(file_sha256, "checkpoint_attestation.checkpoint_sha256")
            require_sha256(recorded, "checkpoint_attestation.recorded_checkpoint_sha256")
        except ValueError as err:
            raise NnUnetCiliumArtifactError(str(err)) from err
        given = _RETURN_MANIFEST_FIELDS & set(payload)
        if basis == BASIS_RECORDED_DIGEST:
            if file_sha256 != recorded:
                raise NnUnetCiliumArtifactError(
                    "checkpoint_attestation on the recorded digest names two digests "
                    f"({file_sha256}, {recorded})"
                )
            if given:
                raise NnUnetCiliumArtifactError(
                    f"checkpoint_attestation on the recorded digest names {sorted(given)}"
                )
            return cls(basis, file_sha256, recorded)
        if given != _RETURN_MANIFEST_FIELDS:
            raise NnUnetCiliumArtifactError(
                "checkpoint_attestation on a return manifest must name "
                f"{sorted(_RETURN_MANIFEST_FIELDS)}"
            )
        if file_sha256 == recorded:
            raise NnUnetCiliumArtifactError(
                "checkpoint_attestation on a return manifest names one digest twice; "
                "a file with the recorded digest is attested by that digest"
            )
        manifest = str(payload["return_manifest"])
        manifest_sha256 = str(payload["return_manifest_sha256"])
        if not manifest.strip():
            raise NnUnetCiliumArtifactError("checkpoint_attestation.return_manifest is empty")
        try:
            require_sha256(manifest_sha256, "checkpoint_attestation.return_manifest_sha256")
        except ValueError as err:
            raise NnUnetCiliumArtifactError(str(err)) from err
        return cls(basis, file_sha256, recorded, manifest, manifest_sha256)

    def to_mapping(self) -> dict[str, object]:
        """The block as written in a manifest."""
        payload: dict[str, object] = {
            "basis": self.basis,
            "checkpoint_sha256": self.checkpoint_sha256,
            "recorded_checkpoint_sha256": self.recorded_checkpoint_sha256,
        }
        if self.basis == BASIS_RETURN_MANIFEST:
            payload["return_manifest"] = self.return_manifest
            payload["return_manifest_sha256"] = self.return_manifest_sha256
        return payload


@dataclass(frozen=True)
class NucleusPriorSpec:
    """Nucleus-prior input-channel specification for a 3-channel nnU-Net cilium pack.

    Names the ``dataset.json`` ``channel_name`` (typically ``"noNorm"``),
    ``representation`` (``binary``, ``distance``, or ``decay_outside``), and positive
    finite ``decay_sigma_um`` in µm (required iff ``representation ==
    "decay_outside"``).
    """

    channel_name: str
    representation: str
    decay_sigma_um: float | None = None

    @classmethod
    def from_mapping(cls, payload: object) -> NucleusPriorSpec:
        """Parse ``nucleus_prior``, raising ``NnUnetCiliumArtifactError`` on invalid
        keys, representation, or ``decay_sigma_um``.
        """
        if not isinstance(payload, Mapping):
            raise NnUnetCiliumArtifactError("nucleus_prior must be a mapping")
        unknown = sorted(set(payload) - _NUCLEUS_PRIOR_FIELDS)
        if unknown:
            raise NnUnetCiliumArtifactError(f"nucleus_prior has unknown fields {unknown}")
        channel_name = payload.get("channel_name")
        if not isinstance(channel_name, str) or not channel_name.strip():
            raise NnUnetCiliumArtifactError(
                "nucleus_prior.channel_name must be a non-empty string"
            )
        representation = payload.get("representation")
        if not isinstance(representation, str) or representation not in _PRIOR_REPRESENTATIONS:
            raise NnUnetCiliumArtifactError(
                f"nucleus_prior.representation must be one of "
                f"{sorted(_PRIOR_REPRESENTATIONS)}, got {representation!r}"
            )
        raw_sigma = payload.get("decay_sigma_um")
        decay_sigma_um: float | None = None
        if representation == "decay_outside":
            if raw_sigma is None or isinstance(raw_sigma, bool):
                raise NnUnetCiliumArtifactError(
                    "nucleus_prior.decay_sigma_um must be a positive number for "
                    "representation 'decay_outside'"
                )
            try:
                sigma_val = float(raw_sigma)
            except (TypeError, ValueError) as err:
                raise NnUnetCiliumArtifactError(
                    f"nucleus_prior.decay_sigma_um must be a number, got {raw_sigma!r}"
                ) from err
            if not math.isfinite(sigma_val) or sigma_val <= 0.0:
                raise NnUnetCiliumArtifactError(
                    f"nucleus_prior.decay_sigma_um must be positive and finite, got {raw_sigma!r}"
                )
            decay_sigma_um = sigma_val
        elif raw_sigma is not None:
            raise NnUnetCiliumArtifactError(
                f"nucleus_prior.decay_sigma_um applies only to 'decay_outside', "
                f"not {representation!r}"
            )
        return cls(
            channel_name=channel_name.strip(),
            representation=representation,
            decay_sigma_um=decay_sigma_um,
        )

    def to_mapping(self) -> dict[str, object]:
        """The block as written in a manifest."""
        payload: dict[str, object] = {
            "channel_name": self.channel_name,
            "representation": self.representation,
        }
        if self.decay_sigma_um is not None:
            payload["decay_sigma_um"] = float(self.decay_sigma_um)
        return payload


@dataclass(frozen=True)
class EnsembleCheckpoint:
    """Additional ensemble member checkpoint inside a multi-seed or multi-fold pack.

    Stores a pack-relative POSIX ``path`` (never absolute or containing ``..``), its
    ``sha256``, optional non-negative integer ``seed``, and optional
    ``source_checkpoint_sha256``.
    """

    path: str
    sha256: str
    seed: int | None = None
    source_checkpoint_sha256: str | None = None

    @classmethod
    def from_mapping(cls, payload: object) -> EnsembleCheckpoint:
        """Parse one ``ensemble_checkpoints`` entry, raising
        ``NnUnetCiliumArtifactError`` on invalid path, digest, or seed.
        """
        if not isinstance(payload, Mapping):
            raise NnUnetCiliumArtifactError("ensemble_checkpoints entries must be mappings")
        unknown = sorted(set(payload) - _ENSEMBLE_CHECKPOINT_FIELDS)
        if unknown:
            raise NnUnetCiliumArtifactError(
                f"ensemble_checkpoints entry has unknown fields {unknown}"
            )
        raw_path = payload.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise NnUnetCiliumArtifactError(
                "ensemble_checkpoints entry must declare a relative path"
            )
        rel = Path(raw_path.strip())
        if rel.is_absolute() or ".." in rel.parts:
            raise NnUnetCiliumArtifactError(
                f"ensemble_checkpoints path must stay within the pack directory: {raw_path!r}"
            )
        raw_sha = payload.get("sha256")
        if not isinstance(raw_sha, str):
            raise NnUnetCiliumArtifactError(
                "ensemble_checkpoints entry must declare sha256"
            )
        try:
            require_sha256(raw_sha, "ensemble_checkpoints.sha256")
        except ValueError as err:
            raise NnUnetCiliumArtifactError(str(err)) from err
        raw_seed = payload.get("seed")
        seed: int | None = None
        if raw_seed is not None:
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
                raise NnUnetCiliumArtifactError(
                    f"ensemble_checkpoints.seed must be a non-negative integer, got {raw_seed!r}"
                )
            seed = int(raw_seed)
        raw_source_sha = payload.get("source_checkpoint_sha256")
        source_sha: str | None = None
        if raw_source_sha is not None:
            if not isinstance(raw_source_sha, str):
                raise NnUnetCiliumArtifactError(
                    "ensemble_checkpoints.source_checkpoint_sha256 must be a string"
                )
            try:
                require_sha256(
                    raw_source_sha, "ensemble_checkpoints.source_checkpoint_sha256"
                )
            except ValueError as err:
                raise NnUnetCiliumArtifactError(str(err)) from err
            source_sha = raw_source_sha
        return cls(
            path=rel.as_posix(),
            sha256=raw_sha,
            seed=seed,
            source_checkpoint_sha256=source_sha,
        )

    def to_mapping(self) -> dict[str, object]:
        """The entry as written in a manifest."""
        payload: dict[str, object] = {
            "path": self.path,
            "sha256": self.sha256,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.source_checkpoint_sha256 is not None:
            payload["source_checkpoint_sha256"] = self.source_checkpoint_sha256
        return payload


@dataclass(frozen=True)
class NnUnetCiliumInferenceManifest:
    """Trained-fold identity, expected channel order and checkpoint provenance. The
    nnU-Net runtime digest is resolved during inference.
    """

    dataset_id: str
    nnunet_configuration: str
    fold: str
    trainer_name: str
    plans_identifier: str
    checkpoint_name: str
    checkpoint_sha256: str
    nnunet_package_version: str
    training_commit: str | None = None
    channel_order: tuple[str, ...] = _DEFAULT_CHANNEL_ORDER
    nucleus_role: str = "dapi"
    cilium_role: str = "arl13b"
    secondary_cilium_role: str | None = None
    cilium_label: int = 1
    dataset_json_sha256: str | None = None
    plans_sha256: str | None = None
    held_out_evaluation: Mapping[str, Any] | None = field(default=None, hash=False)
    auxiliary_heads: AuxiliaryHeads | None = None
    derived_from: DerivedCheckpoint | None = None
    checkpoint_attestation: AttestedCheckpoint | None = None
    nucleus_prior: NucleusPriorSpec | None = None
    ensemble_checkpoints: tuple[EnsembleCheckpoint, ...] = ()
    derived_channels: tuple[DerivedChannel, ...] = ()
    trained_model_folder: str | None = None

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> NnUnetCiliumInferenceManifest:
        """Parse a model manifest and verify channel roles, ensemble paths and
        checkpoint provenance. AcTub trainers require nucleus, primary cilium and
        secondary cilium roles in that order.
        """
        unknown = sorted(set(payload) - set(_REQUIRED_MANIFEST_FIELDS) - _OPTIONAL_MANIFEST_FIELDS)
        if unknown:
            raise NnUnetCiliumArtifactError(
                f"nnunet_cilium model manifest has unknown fields {unknown}; "
                "training lineage belongs in profile.yaml"
            )
        missing = [key for key in _REQUIRED_MANIFEST_FIELDS if payload.get(key) is None]
        if missing:
            raise NnUnetCiliumArtifactError(
                "nnunet_cilium model manifest is missing required fields "
                f"{sorted(missing)}"
            )
        raw_channel_order = payload.get("channel_order", _DEFAULT_CHANNEL_ORDER)
        if isinstance(raw_channel_order, str) or not isinstance(
            raw_channel_order, Sequence
        ):
            raise NnUnetCiliumArtifactError(
                "channel_order must be a list of channel role ids"
            )
        channel_order = tuple(str(role) for role in raw_channel_order)
        if not channel_order:
            raise NnUnetCiliumArtifactError(
                "channel_order must name at least one channel role"
            )
        nucleus_role = str(payload.get("nucleus_role", "dapi"))
        cilium_role = str(payload.get("cilium_role", "arl13b"))
        raw_secondary = payload.get("secondary_cilium_role")
        secondary_cilium_role: str | None = None
        if raw_secondary is not None:
            secondary_cilium_role = str(raw_secondary).strip()
            if not secondary_cilium_role:
                raise NnUnetCiliumArtifactError(
                    "secondary_cilium_role must be a non-empty role id when present"
                )
            if secondary_cilium_role in {nucleus_role, cilium_role}:
                raise NnUnetCiliumArtifactError(
                    f"secondary_cilium_role {secondary_cilium_role!r} must differ from "
                    f"nucleus_role {nucleus_role!r} and cilium_role {cilium_role!r}"
                )
        raw_nucleus_prior = payload.get("nucleus_prior")
        nucleus_prior = (
            None
            if raw_nucleus_prior is None
            else NucleusPriorSpec.from_mapping(raw_nucleus_prior)
        )
        expected_roles: set[str] = {nucleus_role, cilium_role}
        if secondary_cilium_role is not None:
            expected_roles.add(secondary_cilium_role)
        if nucleus_prior is not None:
            if nucleus_prior.channel_name in expected_roles:
                raise NnUnetCiliumArtifactError(
                    f"nucleus_prior.channel_name {nucleus_prior.channel_name!r} "
                    f"must differ from nucleus_role {nucleus_role!r} and "
                    f"cilium_role {cilium_role!r}"
                )
            expected_roles.add(nucleus_prior.channel_name)
        # The runner feeds its inputs into the model by role, so channel_order
        # must name each declared role (plus any declared nucleus-prior channel)
        # once in the exact order the model trained with, or a run would
        # mis-condition the network.
        if len(channel_order) != len(expected_roles) or set(channel_order) != expected_roles:
            if nucleus_prior is not None:
                raise NnUnetCiliumArtifactError(
                    f"channel_order {channel_order!r} must contain exactly "
                    f"{sorted(expected_roles)} when nucleus_prior is declared"
                )
            if secondary_cilium_role is None:
                raise NnUnetCiliumArtifactError(
                    f"channel_order {channel_order!r} must be the two roles "
                    f"{nucleus_role!r} and {cilium_role!r}"
                )
            raise NnUnetCiliumArtifactError(
                f"channel_order {channel_order!r} must be the three roles "
                f"{nucleus_role!r}, {cilium_role!r}, and {secondary_cilium_role!r}"
            )
        trainer_name = str(payload["trainer_name"])
        if trainer_name in _ACTUB_BRANCH_TRAINERS:
            if secondary_cilium_role is None:
                raise NnUnetCiliumArtifactError(
                    f"trainer {trainer_name!r} requires secondary_cilium_role in the manifest"
                )
            required_order = (nucleus_role, cilium_role, secondary_cilium_role)
            if channel_order != required_order:
                raise NnUnetCiliumArtifactError(
                    f"trainer {trainer_name!r} indexes input channels positionally and requires "
                    f"channel_order {required_order!r}, got {channel_order!r}"
                )
        raw_ensemble = payload.get("ensemble_checkpoints")
        ensemble_checkpoints: tuple[EnsembleCheckpoint, ...] = ()
        if raw_ensemble is not None:
            if isinstance(raw_ensemble, str) or not isinstance(raw_ensemble, Sequence):
                raise NnUnetCiliumArtifactError(
                    "ensemble_checkpoints must be a list of checkpoint entries"
                )
            parsed_members = tuple(
                EnsembleCheckpoint.from_mapping(entry) for entry in raw_ensemble
            )
            member_paths = [member.path for member in parsed_members]
            if len(set(member_paths)) != len(member_paths):
                raise NnUnetCiliumArtifactError(
                    "ensemble_checkpoints lists the same checkpoint path more than once"
                )
            ensemble_checkpoints = parsed_members
        derived_channels = _parse_manifest_derived_channels(
            payload.get("derived_channels"), channel_order
        )
        fold = str(payload["fold"])
        if fold != "all" and not fold.isdecimal():
            raise NnUnetCiliumArtifactError(
                "fold must be 'all' or a non-negative integer string"
            )
        checkpoint_sha256 = str(payload["checkpoint_sha256"])
        try:
            require_sha256(checkpoint_sha256, "checkpoint_sha256")
        except ValueError as err:
            raise NnUnetCiliumArtifactError(str(err)) from err
        dataset_json_sha256 = payload.get("dataset_json_sha256")
        plans_sha256 = payload.get("plans_sha256")
        training_commit = payload.get("training_commit")
        held_out_evaluation = payload.get("held_out_evaluation")
        if held_out_evaluation is not None and not isinstance(held_out_evaluation, Mapping):
            raise NnUnetCiliumArtifactError("held_out_evaluation must be a mapping when present")
        raw_auxiliary_heads = payload.get("auxiliary_heads")
        auxiliary_heads = (
            None
            if raw_auxiliary_heads is None
            else AuxiliaryHeads.from_mapping(raw_auxiliary_heads)
        )
        raw_derived_from = payload.get("derived_from")
        derived_from = (
            None if raw_derived_from is None else DerivedCheckpoint.from_mapping(raw_derived_from)
        )
        raw_attestation = payload.get("checkpoint_attestation")
        attestation = (
            None if raw_attestation is None else AttestedCheckpoint.from_mapping(raw_attestation)
        )
        if attestation is not None:
            # The attested file is the packed checkpoint, or the source a
            # derived checkpoint was written from.
            attested_file = (
                checkpoint_sha256
                if derived_from is None
                else derived_from.source_checkpoint_sha256
            )
            if attestation.checkpoint_sha256 != attested_file:
                raise NnUnetCiliumArtifactError(
                    f"checkpoint_attestation attests checkpoint {attestation.checkpoint_sha256}, "
                    f"not {attested_file}, the checkpoint the pack was built from"
                )
        trained_model_folder = _parse_trained_model_folder(payload.get("trained_model_folder"))
        cilium_label = _parse_cilium_label(payload)
        return cls(
            dataset_id=str(payload["dataset_id"]),
            nnunet_configuration=str(payload["nnunet_configuration"]),
            fold=fold,
            trainer_name=str(payload["trainer_name"]),
            plans_identifier=str(payload["plans_identifier"]),
            checkpoint_name=str(payload["checkpoint_name"]),
            checkpoint_sha256=checkpoint_sha256,
            nnunet_package_version=str(payload["nnunet_package_version"]),
            training_commit=None if training_commit is None else str(training_commit),
            channel_order=channel_order,
            nucleus_role=nucleus_role,
            cilium_role=cilium_role,
            secondary_cilium_role=secondary_cilium_role,
            cilium_label=cilium_label,
            dataset_json_sha256=(
                None if dataset_json_sha256 is None else str(dataset_json_sha256)
            ),
            plans_sha256=None if plans_sha256 is None else str(plans_sha256),
            held_out_evaluation=None if held_out_evaluation is None else dict(held_out_evaluation),
            auxiliary_heads=auxiliary_heads,
            derived_from=derived_from,
            checkpoint_attestation=attestation,
            nucleus_prior=nucleus_prior,
            ensemble_checkpoints=ensemble_checkpoints,
            derived_channels=derived_channels,
            trained_model_folder=trained_model_folder,
        )

    @classmethod
    def read_yaml(cls, path: str | Path) -> NnUnetCiliumInferenceManifest:
        """Read and parse ``model_manifest.yaml``, raising ``NnUnetCiliumArtifactError``
        on I/O, YAML, or validation failure.
        """
        path = Path(path)
        try:
            payload = read_yaml_document(path)
        except (OSError, yaml.YAMLError) as err:
            raise NnUnetCiliumArtifactError(
                f"nnunet_cilium model manifest could not be read: {err}"
            ) from err
        if not isinstance(payload, Mapping):
            raise NnUnetCiliumArtifactError(
                f"nnunet_cilium model manifest must be a mapping: {path}"
            )
        return cls.from_mapping(payload)

    @property
    def predicts_base_side(self) -> bool:
        """Return whether ``auxiliary_heads`` supervises ``"base"`` with a decodable
        endpoint-side target.
        """

        return self.auxiliary_heads is not None and self.auxiliary_heads.supervises_base

    @property
    def requires_nucleus_prior(self) -> bool:
        """Whether this pack expects a derived nucleus-prior input channel."""

        return self.nucleus_prior is not None

    @property
    def model_folder_name(self) -> str:
        """nnU-Net's model folder name, ``<trainer>__<plans>__<config>``."""
        return (
            f"{self.trainer_name}__{self.plans_identifier}__{self.nnunet_configuration}"
        )

    @property
    def trained_model_folder_path(self) -> PurePosixPath:
        """Return the pack-relative POSIX path to the nnU-Net model folder.

        Uses ``trained_model_folder`` when set, else
        ``nnUNet_results/<dataset_id>/<trainer>__<plans>__<config>``.
        """

        if self.trained_model_folder is not None:
            return PurePosixPath(self.trained_model_folder)
        return PurePosixPath(NNUNET_RESULTS_DIRNAME, self.dataset_id, self.model_folder_name)

    def model_folder_in(self, model_dir: str | Path) -> Path:
        """The nnU-Net model folder of the pack at ``model_dir``."""

        return Path(model_dir).joinpath(*self.trained_model_folder_path.parts)


def _parse_cilium_label(payload: Mapping[str, Any]) -> int:
    """The output class that is the cilium; 1 when the manifest does not name one.

    Only a real integer is read. A null, a fraction (``int`` would truncate
    1.5 to class 1), a quoted number or a boolean (Python counts ``True`` as
    1) would silently pick a class the manifest did not state, so each is
    refused. So is a class below 1: class 0 is the network's background, and
    reading it as the cilium would label everything outside the cilia.
    """

    if "cilium_label" not in payload:
        return 1
    raw = payload["cilium_label"]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise NnUnetCiliumArtifactError(
            f"cilium_label must be an integer output class, got {raw!r}"
        )
    if raw < 1:
        raise NnUnetCiliumArtifactError(
            f"cilium_label must be a foreground class (1 or above), got {raw!r}"
        )
    return raw


def _parse_trained_model_folder(raw: object) -> str | None:
    """Hold ``trained_model_folder`` to a relative folder inside the pack."""

    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise NnUnetCiliumArtifactError(
            "trained_model_folder must be a non-empty folder path relative to the pack"
        )
    if "\\" in raw:
        raise NnUnetCiliumArtifactError(
            f"trained_model_folder must use forward slashes: {raw!r}"
        )
    # A drive ("C:/x") is relative to PurePosixPath but absolute once joined
    # to a Windows pack folder, so a colon is refused outright.
    if ":" in raw:
        raise NnUnetCiliumArtifactError(
            f"trained_model_folder must be a plain relative path inside the pack: {raw!r}"
        )
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or "." in raw.split("/") or path.as_posix() != raw:
        raise NnUnetCiliumArtifactError(
            f"trained_model_folder must be a plain relative path inside the pack: {raw!r}"
        )
    return raw


def _parse_manifest_derived_channels(
    raw: object, channel_order: tuple[str, ...]
) -> tuple[DerivedChannel, ...]:
    """Parse ``derived_channels`` and verify its indices match all ``noNorm`` slots in
    ``channel_order``.

    Raises ``NnUnetCiliumArtifactError`` on out-of-range, duplicate, or mismatched
    indices.
    """

    source = "nnunet_cilium model manifest"
    try:
        channels = () if raw is None else parse_derived_channels(raw, source=source)
    except ValueError as err:
        raise NnUnetCiliumArtifactError(str(err)) from err
    for channel in channels:
        if channel.index >= len(channel_order):
            raise NnUnetCiliumArtifactError(
                f"{source}: derived_channels index {channel.index} is outside "
                f"channel_order {list(channel_order)}"
            )
    try:
        require_derived_channels_match(channels, channel_order, source=f"{source} derived_channels")
    except ValueError as err:
        raise NnUnetCiliumArtifactError(str(err)) from err
    return channels


@dataclass(frozen=True)
class NnUnetCiliumArtifact:
    """Validated nnU-Net cilium model pack with resolved ``model_folder``,
    ``checkpoint_path``, digest, and ``training_commit``.
    """

    model_dir: Path
    manifest: NnUnetCiliumInferenceManifest
    model_folder: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    training_commit: str | None


def _read_dataset_json(model_folder: Path) -> dict[str, Any]:
    dataset_json_path = model_folder / "dataset.json"
    if not dataset_json_path.is_file():
        raise NnUnetCiliumArtifactError(
            f"nnU-Net cilium dataset.json not found: {dataset_json_path}"
        )
    try:
        payload = read_yaml_document(dataset_json_path)
    except (OSError, yaml.YAMLError) as err:
        raise NnUnetCiliumArtifactError(
            f"nnU-Net cilium dataset.json could not be read: {err}"
        ) from err
    if not isinstance(payload, dict):
        raise NnUnetCiliumArtifactError(
            f"nnU-Net cilium dataset.json must be a mapping: {dataset_json_path}"
        )
    return payload


def _validate_channels_and_labels(
    dataset_json: dict[str, Any],
    manifest: NnUnetCiliumInferenceManifest,
) -> None:
    file_ending = dataset_json.get("file_ending")
    if file_ending != _SUPPORTED_FILE_ENDING:
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium model must be a calibrated "
            f"{_SUPPORTED_FILE_ENDING!r} model, got file_ending {file_ending!r}"
        )
    reader = dataset_json.get("overwrite_image_reader_writer")
    if reader != _SUPPORTED_READER:
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium dataset.json must set overwrite_image_reader_writer "
            f"{_SUPPORTED_READER!r}, got {reader!r}"
        )
    channel_names = dataset_json.get("channel_names")
    if not isinstance(channel_names, Mapping):
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium dataset.json must declare channel_names"
        )
    declared = tuple(
        str(channel_names[str(index)])
        for index in range(len(channel_names))
        if str(index) in channel_names
    )
    if len(declared) != len(channel_names):
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium dataset.json channel_names must be indexed 0..n-1"
        )
    if declared != manifest.channel_order:
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium channel order mismatch: dataset.json declares "
            f"{declared!r}, manifest declares {manifest.channel_order!r}"
        )
    labels = dataset_json.get("labels")
    if not isinstance(labels, Mapping):
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium dataset.json must declare a labels mapping"
        )
    if labels.get("background") != 0:
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium dataset.json must map background to label 0"
        )
    positive = {
        str(name): int(value)
        for name, value in labels.items()
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
    }
    if positive != {"cilium": int(manifest.cilium_label)}:
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium model must have a single positive cilium label "
            f"{int(manifest.cilium_label)}, got positive labels {positive}"
        )


def validate_nnunet_cilium_artifact(
    model_dir: str | Path,
    *,
    verify_hashes: bool = True,
    expected_checkpoint_sha256: str | None = None,
) -> NnUnetCiliumArtifact:
    """Check the model directory against its manifest, including channel order, binary
    labels and ensemble membership. A noNorm prior slot must retain its original
    scale. Optionally verify checkpoint, dataset and plan digests.
    """

    model_dir = Path(model_dir)
    manifest = NnUnetCiliumInferenceManifest.read_yaml(
        model_dir / MODEL_MANIFEST_FILENAME
    )
    if expected_checkpoint_sha256 is not None and (
        expected_checkpoint_sha256 != manifest.checkpoint_sha256
    ):
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium checkpoint_sha256 mismatch: expected "
            f"{expected_checkpoint_sha256}, manifest has {manifest.checkpoint_sha256}"
        )

    model_folder = manifest.model_folder_in(model_dir)
    if not model_folder.is_dir():
        raise NnUnetCiliumArtifactError(
            f"nnU-Net cilium results tree not found: {model_folder}"
        )
    dataset_json = _read_dataset_json(model_folder)
    _validate_channels_and_labels(dataset_json, manifest)
    # The results folder carries the derived-channel record beside its
    # dataset.json, as every trained model folder does; it must name the same
    # planes the manifest does.
    try:
        folder_derived = derived_channels_beside(
            model_folder / "dataset.json", manifest.channel_order
        )
    except ValueError as err:
        raise NnUnetCiliumArtifactError(str(err)) from err
    if folder_derived != manifest.derived_channels:
        raise NnUnetCiliumArtifactError(
            "nnU-Net cilium pack's derived_channels "
            f"{[channel.to_mapping() for channel in manifest.derived_channels]} differ from "
            f"the record beside its dataset.json {[channel.to_mapping() for channel in folder_derived]}"
        )
    no_norm_prior_idx = (
        manifest.channel_order.index(manifest.nucleus_prior.channel_name)
        if manifest.nucleus_prior is not None
        and is_no_norm_channel_name(manifest.nucleus_prior.channel_name)
        else None
    )
    if no_norm_prior_idx is not None:
        # The network's dataset.json names every derived plane "noNorm"; the
        # manifest's derived_channels says which plane each is, and only the
        # derived-prior plane is the nucleus prior this pack is fed.
        prior_idx = no_norm_prior_idx
        marker = {
            channel.index: channel.marker_id for channel in manifest.derived_channels
        }.get(prior_idx)
        if marker != DERIVED_PRIOR_MARKER_ID:
            raise NnUnetCiliumArtifactError(
                f"nnU-Net cilium pack feeds a nucleus prior to channel {prior_idx}, "
                f"but its manifest's derived_channels records that channel as "
                f"{marker!r}, not {DERIVED_PRIOR_MARKER_ID!r}"
            )

    plans_path = model_folder / "plans.json"
    if not plans_path.is_file():
        raise NnUnetCiliumArtifactError(
            f"nnU-Net cilium plans.json not found: {plans_path}"
        )
    if no_norm_prior_idx is not None:
        try:
            plans_payload = read_yaml_document(plans_path)
        except (OSError, yaml.YAMLError) as err:
            raise NnUnetCiliumArtifactError(
                f"nnU-Net cilium plans.json could not be read: {err}"
            ) from err
        configs = plans_payload.get("configurations") if isinstance(plans_payload, Mapping) else None
        cfg = configs.get(manifest.nnunet_configuration) if isinstance(configs, Mapping) else None
        norm_schemes = cfg.get("normalization_schemes") if isinstance(cfg, Mapping) else None
        prior_idx = no_norm_prior_idx
        if (
            not isinstance(norm_schemes, Sequence)
            or isinstance(norm_schemes, str)
            or prior_idx >= len(norm_schemes)
            or str(norm_schemes[prior_idx]) != "NoNormalization"
        ):
            raise NnUnetCiliumArtifactError(
                "nnU-Net cilium pack declares a 'noNorm' nucleus_prior channel, "
                f"but plans.json normalization_schemes={norm_schemes!r} at index "
                f"{prior_idx} is not 'NoNormalization'"
            )
    checkpoint_path = (
        model_folder / f"fold_{manifest.fold}" / manifest.checkpoint_name
    )
    if not checkpoint_path.is_file():
        raise NnUnetCiliumArtifactError(
            f"nnU-Net cilium checkpoint is not a regular file: {checkpoint_path}"
        )
    resolved_model_dir = model_dir.resolve()
    ensemble_paths: list[tuple[EnsembleCheckpoint, Path]] = []
    for member in manifest.ensemble_checkpoints:
        member_path = (model_dir / member.path).resolve()
        try:
            member_path.relative_to(resolved_model_dir)
        except ValueError as err:
            raise NnUnetCiliumArtifactError(
                f"ensemble checkpoint path escapes model directory: {member.path!r}"
            ) from err
        if not member_path.is_file():
            raise NnUnetCiliumArtifactError(
                f"nnU-Net ensemble checkpoint is not a regular file: {member_path}"
            )
        ensemble_paths.append((member, member_path))

    if verify_hashes:
        actual_checkpoint = sha256_of_file(checkpoint_path)
        if actual_checkpoint != manifest.checkpoint_sha256:
            raise NnUnetCiliumArtifactError(
                "nnU-Net cilium checkpoint sha256 mismatch for "
                f"{checkpoint_path}: manifest has {manifest.checkpoint_sha256}, "
                f"file has {actual_checkpoint}"
            )
        for member, member_path in ensemble_paths:
            actual_member = sha256_of_file(member_path)
            if actual_member != member.sha256:
                raise NnUnetCiliumArtifactError(
                    "nnU-Net ensemble checkpoint sha256 mismatch for "
                    f"{member_path}: manifest has {member.sha256}, "
                    f"file has {actual_member}"
                )
        if manifest.dataset_json_sha256 is not None:
            actual_dataset_json = sha256_of_file(model_folder / "dataset.json")
            if actual_dataset_json != manifest.dataset_json_sha256:
                raise NnUnetCiliumArtifactError(
                    "nnU-Net cilium dataset.json sha256 mismatch: manifest has "
                    f"{manifest.dataset_json_sha256}, file has {actual_dataset_json}"
                )
        if manifest.plans_sha256 is not None:
            actual_plans = sha256_of_file(plans_path)
            if actual_plans != manifest.plans_sha256:
                raise NnUnetCiliumArtifactError(
                    "nnU-Net cilium plans.json sha256 mismatch: manifest has "
                    f"{manifest.plans_sha256}, file has {actual_plans}"
                )

    return NnUnetCiliumArtifact(
        model_dir=model_dir,
        manifest=manifest,
        model_folder=model_folder,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=manifest.checkpoint_sha256,
        training_commit=manifest.training_commit,
    )


__all__ = [
    "AUXILIARY_HEAD_BASE",
    "AttestedCheckpoint",
    "AUXILIARY_HEAD_NAMES",
    "AuxiliaryHeads",
    "DerivedCheckpoint",
    "EnsembleCheckpoint",
    "MODEL_MANIFEST_FILENAME",
    "NNUNET_CILIUM_ARTIFACT_FORMAT",
    "NNUNET_RESULTS_DIRNAME",
    "NnUnetCiliumArtifact",
    "NnUnetCiliumArtifactError",
    "NnUnetCiliumInferenceManifest",
    "NucleusPriorSpec",
    "validate_nnunet_cilium_artifact",
]
