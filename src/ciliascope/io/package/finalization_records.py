"""Disk-level finalization records for train-ready sample packages.

:func:`write_finalization_block_records` stamps a package as finalized. The
inverse, archiving the package and returning the sample to editable state, is
:func:`ciliascope.finalization.recovery_transactions.unfinalize_with_recovery`;
this module holds the error and result types it shares with the napari shell.

When a sample has already been exported, unfinalize raises
:exc:`UnfinalizeRequiresExportedAcknowledgment` unless the caller passes
``allow_replace_export=True``. The annotator needs to be told first that any
existing copy of the previous export goes stale once a re-export lands.
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import yaml

from ciliascope.io.package.manifest_file import read_package_manifest
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_package
from ciliascope.contracts.serde import require_schema, fingerprint_payload
from ciliascope.io.yaml_files import write_yaml
from ciliascope.contracts.validators import (
    pixel_size_stated_by_channel_fingerprint_form,
    require_iso_timestamp,
    require_sha256,
    require_text,
)
from ciliascope.contracts.provenance import is_placeholder_provenance_text
from ciliascope.contracts.sample_package import (
    is_finalization_eligible_basal_body,
    is_finalization_eligible_parent_link,
)
from ciliascope.contracts.sample_package_errors import SamplePackageSemanticError
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.io.package.inventory import manifest_carries_finalization_record
from ciliascope.io.package.package_faults import package_fault
from ciliascope.io.package.reader import load_sample_payload, manifest_sha256

FINALIZATION_SCHEMA = "ciliascope-finalized-sample-v1"
FINALIZATION_GATE_VERSION = "ciliascope-finalization-gate-v1"

# Key of an optional finalization-block sub-record holding one boolean. Its
# value does not change which records are valid (a model-produced record is
# finalizable whatever it says), but a block that carries it fingerprints it,
# so the key stays readable and its shape is checked.
_SUGGESTED_POSITIVE_POLICY_KEY = "suggested_positive_policy"
_ALLOW_SUGGESTED_POSITIVE_KEY = "allow_suggested_positive_predictions"


class FinalizedPackageValidationError(ValueError):
    """Raised when a package is missing or fails its finalization record."""


def _read_manifest_for_finalization(manifest_path: Path) -> Any:
    """The parsed ``sample.yaml`` at ``manifest_path``, or the finalization refusal.

    A manifest that cannot be read, is not valid YAML (a hand edit can leave
    an unclosed bracket) or does not hold a mapping is a package finalization
    cannot check, so it is refused as such, in the words every surface uses
    for a damaged package, with the reader's error as the cause. The refusal
    of a package CiliaML wrote keeps its own type.
    """

    try:
        return read_package_manifest(manifest_path)
    except SamplePackageSemanticError:
        raise
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise FinalizedPackageValidationError(
            "the package could not be read to check its finalization record: "
            f"{package_fault(manifest_path.parent, error)}"
        ) from error


class FinalizedPackagePixelSizeOutOfRange(FinalizedPackageValidationError):
    """Raised for a finalized package whose recorded pixel size is outside the accepted range.

    The package reads and its records match; nothing can be measured from
    it. The message is the sentence to show a person: the value, the range,
    where the package says the value came from, and what to do.
    """


class UnfinalizeRequiresExportedAcknowledgment(ValueError):
    """Raised when unfinalize is attempted on an already-exported sample.

    The caller must acknowledge that any existing copy of the previous
    export goes stale once a re-export lands, then retry with
    ``allow_replace_export=True`` on the unfinalize request.
    """


@dataclass(frozen=True)
class VerifiedSamplePackage:
    """Package payload and fingerprints verified from disk in one transaction.

    Attributes
    ----------
    payload : SamplePayload
        The package as loaded and verified.
    payload_fingerprint : str
        The verified payload's fingerprint.
    package_payload_fingerprint : str
        Fingerprint over the manifest as the finalization record attests it
        (:func:`manifest_attested_by_finalization`) and the payload
        fingerprint.
    manifest_sha256 : str
        Digest of the ``sample.yaml`` read.
    """

    payload: SamplePayload
    payload_fingerprint: str
    package_payload_fingerprint: str
    manifest_sha256: str


@dataclass(frozen=True)
class UnfinalizeResult:
    """Result of a successful recovery-store unfinalize."""

    sample_id: str
    batch_id: str | None
    was_exported_before_unfinalize: bool
    restored_snapshot_path: Path | None
    archived_package_path: Path


def write_finalization_block_records(
    package_dir: str | Path,
    *,
    finalized_by: str,
    source_fingerprint: str,
    working_key: str,
    finalized_at: str | None = None,
    verified_package: VerifiedSamplePackage | None = None,
) -> dict[str, object]:
    """Write the package-local finalization block and validate its records.

    This is the io-only half of finalization: it writes the block and
    checks every record-level training-readiness condition that depends
    only on the package manifest and payload. It does not run the
    centerline-extractability probe, which lives one tier up in
    :mod:`ciliascope.finalization` because that probe traverses the cilium
    mask through the measurement layer. The full finalize gate composes
    this writer with the centerline probe.

    Parameters
    ----------
    package_dir : str | Path
        The package directory.
    finalized_by : str
        Who finalizes; a placeholder is refused.
    source_fingerprint : str
        The package's source fingerprint, a SHA-256 hex digest.
    working_key : str
        The working-copy key the package was finalized from; a placeholder
        is refused.
    finalized_at : str | None
        ISO timestamp; ``None`` records the current UTC time.
    verified_package : VerifiedSamplePackage | None
        A verification of this package already made; ``None`` loads and
        verifies it here.

    Returns
    -------
    dict[str, object]
        The finalization block as written and validated.

    Raises
    ------
    ciliascope.io.workspace.ciliaml_workspace.CiliaMLWriteRefused
        If the package was written by CiliaML; raised before its manifest is
        touched.
    FinalizedPackageValidationError
        If the package cannot be read, the payload fingerprint changed after
        verification, a timestamp or name is unusable, or a record is not
        ready for training (see Notes).
    ValueError
        If ``source_fingerprint`` is not a SHA-256 hex digest.
    TypeError
        If a text field is not a string.

    Notes
    -----
    Training readiness requires mask schema ``cilium-instance``, a real
    annotator, an annotation status whose cilium mask is complete and whose
    nucleus mask and parent links are complete or not applicable, a nucleus
    mask when the nucleus mask is complete, parent links that name a parent
    nucleus or claim there is none, and basal-body records of persistent
    scope that are a point or an explicit not-visible decision. Basal-body
    annotation itself is optional. A model's parent links, no-parent claims
    and basal points are finalized exactly as a person's are, each keeping
    its source; what blocks is a cilium with no answer at all.

    The block records ``schema``, ``finalized_at``, ``finalized_by``,
    ``gate_version``, ``source_fingerprint``, ``working_key`` and
    ``package_payload_fingerprint``, and ``finalization_fingerprint`` over
    those.
    """

    package_dir = Path(package_dir)
    refuse_writing_into_ciliaml_package(package_dir)
    manifest_path = package_dir / "sample.yaml"
    manifest = _read_manifest_for_finalization(manifest_path)
    manifest.pop("finalization", None)
    manifest_without_finalization = manifest_attested_by_finalization(manifest)
    verified = verified_package or load_verified_sample_package_for_finalization(
        package_dir,
        manifest_without_finalization=manifest_without_finalization,
    )
    expected_manifest_fingerprint = _package_payload_fingerprint_from_payload(
        verified.payload_fingerprint,
        manifest_without_finalization=manifest_without_finalization,
    )
    if expected_manifest_fingerprint != verified.package_payload_fingerprint:
        raise FinalizedPackageValidationError(
            "package_payload_fingerprint changed after payload verification"
        )
    stored_package = verified.payload.stored_package or verified.payload.package
    manifest = stored_package.to_manifest_dict()
    manifest_without_finalization = dict(manifest)
    package_payload_fingerprint = _package_payload_fingerprint_from_payload(
        verified.payload_fingerprint,
        manifest_without_finalization=manifest_without_finalization,
    )
    finalized_at_text = finalized_at or datetime.now(UTC).isoformat()
    _require_timestamp(finalized_at_text, "finalized_at")
    finalized_by_text = _require_real_text(finalized_by, "finalized_by")
    require_sha256(source_fingerprint, "source_fingerprint")
    working_key_text = _require_real_text(working_key, "working_key")
    block: dict[str, object] = {
        "schema": FINALIZATION_SCHEMA,
        "finalized_at": finalized_at_text,
        "finalized_by": finalized_by_text,
        "gate_version": FINALIZATION_GATE_VERSION,
        "source_fingerprint": source_fingerprint,
        "working_key": working_key_text,
        "package_payload_fingerprint": package_payload_fingerprint,
    }
    block["finalization_fingerprint"] = fingerprint_payload(block)
    _validate_training_readiness_records(verified.payload)
    manifest["finalization"] = block
    write_yaml(manifest_path, manifest)
    return _validate_finalization_records_from_manifest(
        manifest,
        manifest_path=manifest_path,
        manifest_without_finalization=manifest_without_finalization,
        verified_package=verified,
    )


def validate_finalized_sample_package_records(
    package_dir: str | Path,
) -> dict[str, object]:
    """Return the finalization block after the io-only record checks.

    Validates every finalization condition that depends only on the
    package manifest and payload: block metadata, the payload
    fingerprint, mask schema, annotator, annotation status, parent links
    and basal-body annotations. It does not run the
    centerline-extractability probe; the full finalize gate in
    :mod:`ciliascope.finalization` composes this validator with that
    probe.

    Parameters
    ----------
    package_dir : str | Path
        The package directory.

    Returns
    -------
    dict[str, object]
        The finalization block.

    Raises
    ------
    FinalizedPackageValidationError
        If the package cannot be read, carries no finalization block, or a
        check fails (see :func:`write_finalization_block_records`).
    ValueError
        If a recorded fingerprint is not a SHA-256 hex digest.
    TypeError
        If a block field that must be text is not a string.
    """

    package_dir = Path(package_dir)
    verified = load_verified_sample_package_for_finalization(package_dir)
    return _validate_finalized_sample_package_records_with_verified_package(
        package_dir,
        verified_package=verified,
    )


def _validate_finalized_sample_package_records_with_verified_package(
    package_dir: str | Path,
    *,
    verified_package: VerifiedSamplePackage,
) -> dict[str, object]:
    package_dir = Path(package_dir)
    manifest_path = package_dir / "sample.yaml"
    manifest = read_package_manifest(manifest_path)
    manifest_without_finalization = manifest_attested_by_finalization(manifest)
    return _validate_finalization_records_from_manifest(
        manifest,
        manifest_path=manifest_path,
        manifest_without_finalization=manifest_without_finalization,
        verified_package=verified_package,
    )


def _validate_finalization_records_from_manifest(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    manifest_without_finalization: dict[str, Any],
    verified_package: VerifiedSamplePackage,
) -> dict[str, object]:
    if not manifest_carries_finalization_record(manifest):
        raise FinalizedPackageValidationError(
            f"{manifest_path} is missing finalization block"
        )
    block = dict(manifest["finalization"])
    _validate_finalization_metadata(block)
    manifest_source_fingerprint = manifest.get("source_fingerprint")
    block_source_fingerprint = block.get("source_fingerprint")
    if manifest_source_fingerprint != block_source_fingerprint:
        raise FinalizedPackageValidationError(
            "manifest source_fingerprint disagrees with finalization block: "
            f"manifest={manifest_source_fingerprint!r}, "
            f"finalization={block_source_fingerprint!r}"
        )
    expected_payload_fingerprint = str(block["package_payload_fingerprint"])
    actual_payload_fingerprint = _package_payload_fingerprint_from_payload(
        verified_package.payload_fingerprint,
        manifest_without_finalization=manifest_without_finalization,
    )
    if actual_payload_fingerprint != expected_payload_fingerprint:
        raise FinalizedPackageValidationError(
            "package_payload_fingerprint mismatch: "
            f"expected {expected_payload_fingerprint}, got "
            f"{actual_payload_fingerprint}"
        )
    _validate_training_readiness_records(verified_package.payload)
    return block


def read_source_fingerprint_lenient(package_dir: str | Path) -> str:
    """Return the manifest's ``source_fingerprint`` without re-validating payload.

    The full finalize validator recomputes the package payload fingerprint,
    which fails on a package missing fields the writer requires. The export
    gate needs to distinguish "your own package is invalid" from "a
    different image's package occupies this directory" before invoking the
    full validator, otherwise the second case surfaces as an opaque
    "invalid" instead of a name-collision warning. This reader walks only as
    far as needed to read the top-level ``source_fingerprint`` text.

    Parameters
    ----------
    package_dir : str | Path
        The package directory.

    Returns
    -------
    str
        The manifest's ``source_fingerprint``.

    Raises
    ------
    ValueError
        If the manifest is not valid YAML, the fingerprint is missing or not
        a non-empty string, or the package was written by CiliaML
        (``SamplePackageSemanticError``).
    """

    package_path = Path(package_dir)
    manifest_path = package_path / "sample.yaml"
    try:
        manifest = read_package_manifest(manifest_path)
    except yaml.YAMLError as error:
        raise ValueError(f"{manifest_path} is not valid YAML: {error}") from error
    fingerprint = manifest.get("source_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError(
            f"{manifest_path} is missing a usable source_fingerprint"
        )
    return fingerprint


def package_payload_fingerprint_for_finalization(
    package_dir_or_manifest: str | Path,
) -> str:
    """Fingerprint package YAML records plus verified payload arrays.

    Parameters
    ----------
    package_dir_or_manifest : str | Path
        The package directory or its ``.yaml`` manifest.

    Returns
    -------
    str
        The ``package_payload_fingerprint`` a finalization record of the
        package as it is now would hold.

    Raises
    ------
    FinalizedPackageValidationError
        If the package cannot be read.
    """

    path = Path(package_dir_or_manifest)
    manifest_path = path if path.name.endswith(".yaml") else path / "sample.yaml"
    manifest = _read_manifest_for_finalization(manifest_path)
    manifest.pop("finalization", None)
    return load_verified_sample_package_for_finalization(
        manifest_path.parent,
        manifest_without_finalization=manifest,
    ).package_payload_fingerprint


def load_verified_sample_package_for_finalization(
    package_dir: str | Path,
    *,
    manifest_without_finalization: dict[str, Any] | None = None,
) -> VerifiedSamplePackage:
    """Load a package once and carry fingerprints for finalization checks.

    Parameters
    ----------
    package_dir : str | Path
        The package directory.
    manifest_without_finalization : dict[str, Any] | None
        The manifest as the finalization record attests it; ``None`` reads
        it from ``sample.yaml``.

    Returns
    -------
    VerifiedSamplePackage
        The payload and its fingerprints.

    Raises
    ------
    FinalizedPackageValidationError
        If the manifest or the package cannot be read; the message names
        the part at fault in the words of
        :func:`~ciliascope.io.package.package_faults.package_fault`, and the
        reader's error is the cause.
    """

    package_path = Path(package_dir)
    manifest_path = package_path / "sample.yaml"
    try:
        if manifest_without_finalization is None:
            manifest_without_finalization = manifest_attested_by_finalization(read_package_manifest(manifest_path))
        payload = load_sample_payload(package_path)
    except Exception as exc:
        # What is wrong is said in the words every surface uses for a
        # damaged package (the part at fault, or that it could not be read);
        # the reader's own error stays as the cause, for the log and for the
        # readers that word a damaged package themselves.
        raise FinalizedPackageValidationError(
            "the package could not be read to check its finalization record: "
            f"{package_fault(package_path, exc)}"
        ) from exc
    payload_fingerprint = payload.package.payload_fingerprint
    package_payload_fingerprint = _package_payload_fingerprint_from_payload(
        payload_fingerprint,
        manifest_without_finalization=manifest_without_finalization,
    )
    return VerifiedSamplePackage(
        payload=payload,
        payload_fingerprint=payload_fingerprint,
        package_payload_fingerprint=package_payload_fingerprint,
        manifest_sha256=manifest_sha256(manifest_path),
    )


# Manifest keys the finalization record does not attest.
_NOT_ATTESTED_BY_FINALIZATION = ("finalization", "source_lab")


def manifest_attested_by_finalization(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The sample manifest as its finalization record attests it.

    Parameters
    ----------
    manifest : Mapping[str, Any]
        A parsed ``sample.yaml``.

    Returns
    -------
    dict[str, Any]
        A copy without the keys ``finalization`` and ``source_lab``.

    Notes
    -----
    The record's ``package_payload_fingerprint`` is taken over this mapping
    and the verified payload, so a change to any key in it invalidates the
    record. Two keys are left out. ``finalization`` is the record itself.
    ``source_lab`` names the lab that sent the package: the sending lab's
    export writes it into the copy of each finalized package it packs, and
    the receiving lab's intake into a received package that names none, both
    after the package was finalized and by someone other than the annotator
    who finalized it. It says where the package came from, not what was
    annotated, so naming it leaves the record valid. Every other key, the
    annotation, its identity and its calibration, stays attested.
    """

    return {key: value for key, value in manifest.items() if key not in _NOT_ATTESTED_BY_FINALIZATION}


def _package_payload_fingerprint_from_payload(
    payload_fingerprint: str,
    *,
    manifest_without_finalization: dict[str, Any],
) -> str:
    sample_manifest = manifest_attested_by_finalization(manifest_without_finalization)
    # What each channel file states is keyed by channel position, an
    # integer; the fingerprint hashes mappings keyed by text.
    stated_by_channel = sample_manifest.get("pixel_size_um_stated_by_channel")
    if stated_by_channel:
        sample_manifest["pixel_size_um_stated_by_channel"] = (
            pixel_size_stated_by_channel_fingerprint_form(stated_by_channel)
        )
    return fingerprint_payload(
        {
            "sample_manifest": sample_manifest,
            "verified_payload_fingerprint": payload_fingerprint,
        }
    )


def _validate_finalization_metadata(block: dict[str, object]) -> None:
    schema = require_text(block.get("schema"), "finalization.schema")
    try:
        require_schema({"schema": schema}, FINALIZATION_SCHEMA, source="finalization")
    except ValueError as error:
        raise FinalizedPackageValidationError(str(error)) from error
    finalized_at = require_text(block.get("finalized_at"), "finalized_at")
    _require_timestamp(finalized_at, "finalized_at")
    _require_real_text(block.get("finalized_by"), "finalized_by")
    gate_version = require_text(block.get("gate_version"), "gate_version")
    if gate_version != FINALIZATION_GATE_VERSION:
        raise FinalizedPackageValidationError(
            "gate_version must be "
            f"{FINALIZATION_GATE_VERSION!r}, got {gate_version!r}"
        )
    source_fingerprint = require_text(
        block.get("source_fingerprint"),
        "source_fingerprint",
    )
    require_sha256(source_fingerprint, "source_fingerprint")
    _require_real_text(block.get("working_key"), "working_key")
    package_payload_fingerprint = require_text(
        block.get("package_payload_fingerprint"),
        "package_payload_fingerprint",
    )
    require_sha256(package_payload_fingerprint, "package_payload_fingerprint")
    _validate_suggested_positive_policy(block)
    finalization_fingerprint = require_text(
        block.get("finalization_fingerprint"),
        "finalization_fingerprint",
    )
    require_sha256(finalization_fingerprint, "finalization_fingerprint")
    expected_block = dict(block)
    expected_block.pop("finalization_fingerprint", None)
    actual_fingerprint = fingerprint_payload(expected_block)
    if actual_fingerprint != finalization_fingerprint:
        raise FinalizedPackageValidationError(
            "finalization_fingerprint mismatch: "
            f"expected {finalization_fingerprint}, got {actual_fingerprint}"
        )


def _validate_suggested_positive_policy(block: dict[str, object]) -> None:
    """Validate the shape of a block's optional suggested-positive sub-record.

    The writer here records none. Where one is present it is part of the
    block's fingerprint, so its shape is checked: a mapping holding a boolean
    ``allow_suggested_positive_predictions``. Its value does not change
    which records are valid.
    """

    raw = block.get(_SUGGESTED_POSITIVE_POLICY_KEY)
    if raw is None:
        return
    if not isinstance(raw, dict):
        raise FinalizedPackageValidationError(
            f"{_SUGGESTED_POSITIVE_POLICY_KEY} must be a mapping, got {type(raw).__name__}"
        )
    if _ALLOW_SUGGESTED_POSITIVE_KEY not in raw:
        raise FinalizedPackageValidationError(
            f"{_SUGGESTED_POSITIVE_POLICY_KEY} must record "
            f"{_ALLOW_SUGGESTED_POSITIVE_KEY!r}"
        )
    if not isinstance(raw[_ALLOW_SUGGESTED_POSITIVE_KEY], bool):
        raise FinalizedPackageValidationError(
            f"{_SUGGESTED_POSITIVE_POLICY_KEY}.{_ALLOW_SUGGESTED_POSITIVE_KEY} "
            "must be a boolean"
        )


def _validate_training_readiness_records(payload: SamplePayload) -> None:
    package = payload.package
    if package.mask_schema != "cilium-instance":
        raise FinalizedPackageValidationError(
            "finalized annotator packages require mask_schema 'cilium-instance', "
            f"got {package.mask_schema!r}"
        )
    if package.annotator is None or is_placeholder_provenance_text(package.annotator):
        raise FinalizedPackageValidationError(
            "finalized packages require a real package annotator"
        )

    status = payload.post_split_annotation_status
    if status is None:
        raise FinalizedPackageValidationError(
            "finalized packages require annotation_status"
        )
    if status.cilium_mask != "complete":
        raise FinalizedPackageValidationError(
            f"cilium_mask must be complete, got {status.cilium_mask!r}"
        )
    if status.nucleus_mask not in {"complete", "not_applicable"}:
        raise FinalizedPackageValidationError(
            f"nucleus_mask must be complete or not_applicable, got {status.nucleus_mask!r}"
        )
    if status.parent_nucleus_links not in {"complete", "not_applicable"}:
        raise FinalizedPackageValidationError(
            "parent_nucleus_links must be complete or not_applicable, "
            f"got {status.parent_nucleus_links!r}"
        )
    # Basal-body annotation is optional: a package whose basal bodies are
    # recorded for some cilia only is still finalizable, and each record it
    # carries is checked on its own below.

    if status.nucleus_mask == "complete":
        nucleus_mask = payload.companion_masks.get("nucleus")
        if nucleus_mask is None:
            raise FinalizedPackageValidationError(
                "finalized packages with complete nucleus_mask require a nucleus mask"
            )

    for link in package.parent_links:
        if is_finalization_eligible_parent_link(link):
            continue
        raise FinalizedPackageValidationError(
            "finalized parent links must name a parent nucleus or claim there is "
            "none (an orphan mark, or a model's no-parent answer); cilium_id "
            f"{link.cilium_id} has source {link.assignment_source!r}, scope "
            f"{link.scope!r} and parent_nucleus_id {link.parent_nucleus_id!r}"
        )

    for annotation in package.basal_body_annotations:
        if annotation.scope != "persistent":
            raise FinalizedPackageValidationError(
                "finalized basal-body annotations require persistent scope"
            )
        if is_finalization_eligible_basal_body(annotation):
            continue
        raise FinalizedPackageValidationError(
            "finalized basal-body annotations must be a point or an explicit "
            f"not-visible decision; cilium_id {annotation.cilium_id} has status "
            f"{annotation.status!r}"
        )


def _require_real_text(value: object, field_name: str) -> str:
    text = require_text(value, field_name)
    if is_placeholder_provenance_text(text):
        raise FinalizedPackageValidationError(
            f"{field_name} must be real, got placeholder {text!r}"
        )
    return text


def _require_timestamp(value: str, field_name: str) -> None:
    try:
        require_iso_timestamp(value, field_name)
    except ValueError as exc:
        raise FinalizedPackageValidationError(str(exc)) from exc
