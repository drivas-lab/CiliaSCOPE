"""The one verdict on a sample package returned by an annotator.

Every annotated package that comes back from a collaborator is checked
on arrival, before it is allowed into the training corpus. This is the
only guard for packages already in flight: a defect in an exported
package cannot be repaired retroactively, so the corpus must refuse to
ingest a package whose ground truth is not trustworthy.

The verdict has three parts, each a group of named checks:

* structural validity: the manifest loads under the package contract
  (:mod:`ciliascope.io.package.reader`) and every payload array matches
  its recorded hash and the records that refer to it;
* finalization completeness: the package carries a finalization record
  that the full finalization gate
  (:func:`~ciliascope.finalization.finalized_packages.finalized_package_verdict`)
  accepts against the package's contents;
* training eligibility: the annotator identity is a usable human
  identifier rather than a one-character stand-in, each channel marker
  names a real stain identity, and a batch of packages agrees on the
  object cardinality each declares.

A nucleus recorded as the parent of several cilia in a package declaring
solitary cilia is reported as a warning, not a failure: it is plausible
biology the annotator was shown before finalizing, not content that cannot
be read or measured.

A package is *accepted*, and annotator-export intake admits it into the
annotated data, when it is structurally valid and finalized. Training
eligibility is reported beside acceptance: a package that fails it is
kept, and the intake readiness report blocks it from every training
target. The ``ciliascope-qc`` command and the intake run this same
verdict, so they cannot disagree about a package.

The finalization ledger of the workspace a package was exported from is
not consulted. A delivery does not carry it, and the finalization record
inside the package, bound by hashes to the package's contents, is the
evidence of finalization the gate checks.

Each package yields a :class:`PackageValidationReport`: a pass/fail per
check with an itemised reason for every failure and every warning, and
the key of the package's image (:mod:`ciliascope.io.package.image_key`),
which tells two packages that share a sample id apart. A batch of returned
packages is triaged at once into a CSV through
:func:`write_validation_report_csv`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.contracts.sample_package import (
    SamplePackage,
    several_cilia_on_one_nucleus_warning,
)
from ciliascope.contracts.sample_package_errors import (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.io.csv_tables import open_csv_table
from ciliascope.io.package.image_key import image_key_of
from ciliascope.io.package.reader import (
    load_sample_package,
    load_sample_payload,
)
from ciliascope.finalization.finalized_packages import finalized_package_verdict
from ciliascope.knowledge.declared_markers import local_declared_markers, package_declared_markers
from ciliascope.knowledge.markers import resolve_marker_id

STRUCTURE_CHECK_KEYS: tuple[str, ...] = ("schema_conformance", "mask_integrity")
FINALIZATION_CHECK_KEYS: tuple[str, ...] = ("finalization_record",)
TRAINING_ELIGIBILITY_CHECK_KEYS: tuple[str, ...] = (
    "provenance_honesty",
    "link_cardinality",
    "cohort_cardinality_agreement",
)
CHECK_KEYS: tuple[str, ...] = (
    *STRUCTURE_CHECK_KEYS,
    *FINALIZATION_CHECK_KEYS,
    *TRAINING_ELIGIBILITY_CHECK_KEYS,
)
"""The fixed battery of checks, in report and CSV-column order.

Stable so a batch of returned packages always produces the same columns
and a downstream triage can rely on the layout.
"""

# Exceptions the package contract raises when a manifest or its payload
# is malformed. ``OSError`` covers a missing or unreadable manifest;
# ``yaml.YAMLError`` covers a manifest whose text was truncated or
# garbled in transit, so a torn ``sample.yaml`` becomes a failed
# schema_conformance verdict rather than aborting the whole triage.
_CONTRACT_ERRORS = (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
    ValueError,
    TypeError,
    OSError,
    yaml.YAMLError,
)


@dataclass(frozen=True)
class PackageCheck:
    """One named check's verdict for one package.

    ``detail`` is the human-readable reason a check failed; it is empty
    for a passed check that has nothing to note, and may carry a note
    (for example, that a single package has no cohort to agree with) on
    a passed check whose context is worth recording. ``warning`` marks a
    passed check whose ``detail`` is something a reviewer should look at
    before the package enters a corpus, though it does not fail the
    package.
    """

    name: str
    passed: bool
    detail: str = ""
    warning: bool = False


@dataclass(frozen=True)
class PackageValidationReport:
    """The full QC verdict for one returned package."""

    package_dir: Path
    sample_id: str | None
    slide_id: str | None
    checks: tuple[PackageCheck, ...]
    # The object cardinality the package declares, or ``None`` when the
    # package did not load. Reported so a batch that splits on the
    # declaration shows which packages said what, rather than only that
    # they disagreed.
    object_cardinality: str | None = None
    # The key of the package's image, or ``None`` when its arrays could not
    # be read with their hash checks.
    image_key: str | None = None

    @property
    def structurally_valid(self) -> bool:
        return all(self.check(key).passed for key in STRUCTURE_CHECK_KEYS)

    @property
    def finalized(self) -> bool:
        return all(self.check(key).passed for key in FINALIZATION_CHECK_KEYS)

    @property
    def training_eligible(self) -> bool:
        return all(self.check(key).passed for key in TRAINING_ELIGIBILITY_CHECK_KEYS)

    @property
    def accepted(self) -> bool:
        """Whether intake admits the package: structurally valid and finalized."""
        return self.structurally_valid and self.finalized

    @property
    def passed(self) -> bool:
        """Whether every check passed: accepted and eligible for training."""
        return all(check.passed for check in self.checks)

    def check(self, name: str) -> PackageCheck:
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(name)

    def failing_reasons(self, keys: Iterable[str] = CHECK_KEYS) -> tuple[str, ...]:
        """``"<check>: <reason>"`` for each failed check among ``keys``."""
        return tuple(
            f"{check.name}: {check.detail}"
            for check in (self.check(key) for key in keys)
            if not check.passed
        )

    def acceptance_reasons(self) -> tuple[str, ...]:
        """Why the package is not accepted: its failed structure and finalization checks."""
        return self.failing_reasons((*STRUCTURE_CHECK_KEYS, *FINALIZATION_CHECK_KEYS))

    def warnings(self) -> tuple[str, ...]:
        return tuple(
            f"{check.name}: {check.detail}"
            for check in self.checks
            if check.passed and check.warning
        )

    def eligibility_reasons(self) -> tuple[str, ...]:
        """Why the package is not eligible for training."""
        return self.failing_reasons(TRAINING_ELIGIBILITY_CHECK_KEYS)


def validate_received_package(package_dir: str | Path) -> PackageValidationReport:
    """Run single-package QC checks on ``package_dir`` using its stored
    ``object_cardinality`` declaration. Passes ``cohort_cardinality_agreement`` with
    a single-package note. Use ``validate_received_packages`` for batch agreement.
    """

    package_dir = Path(package_dir)
    by_name: dict[str, PackageCheck] = {}

    package = _load_for_schema(package_dir, by_name)
    image_key = _record_mask_integrity(package_dir, package, by_name)

    if package is None:
        for key in (*FINALIZATION_CHECK_KEYS, *TRAINING_ELIGIBILITY_CHECK_KEYS):
            by_name[key] = PackageCheck(
                key, False, "not evaluated: package did not load"
            )
        sample_id = None
        slide_id = None
        object_cardinality = None
    else:
        by_name["finalization_record"] = _check_finalization_record(package_dir)
        by_name["provenance_honesty"] = _check_provenance_honesty(package, package_dir)
        by_name["link_cardinality"] = _check_link_cardinality(package)
        by_name["cohort_cardinality_agreement"] = PackageCheck(
            "cohort_cardinality_agreement",
            True,
            "single package: no cohort to compare the declaration against",
        )
        sample_id = package.sample_id
        slide_id = package.slide_id
        object_cardinality = package.object_cardinality

    return PackageValidationReport(
        package_dir=package_dir,
        sample_id=sample_id,
        slide_id=slide_id,
        checks=tuple(by_name[key] for key in CHECK_KEYS),
        object_cardinality=object_cardinality,
        image_key=image_key,
    )


def validate_received_packages(
    package_dirs: Iterable[str | Path],
) -> list[PackageValidationReport]:
    """Validate ``package_dirs`` in input order and fail
    ``cohort_cardinality_agreement`` on every loaded package if the batch declares
    multiple ``object_cardinality`` values.
    """

    reports = [validate_received_package(package_dir) for package_dir in package_dirs]
    return _apply_cohort_cardinality_agreement(reports)


def _apply_cohort_cardinality_agreement(
    reports: list[PackageValidationReport],
) -> list[PackageValidationReport]:
    """Replace the agreement check across a batch that split on the declaration."""

    declared = {
        report.object_cardinality
        for report in reports
        if report.object_cardinality is not None
    }
    if len(declared) < 2:
        return reports

    detail = "; ".join(
        f"{value}: {count} package(s)"
        for value, count in sorted(
            (
                (value, sum(1 for r in reports if r.object_cardinality == value))
                for value in declared
            )
        )
    )
    resolved: list[PackageValidationReport] = []
    for report in reports:
        if report.object_cardinality is None:
            resolved.append(report)
            continue
        failure = PackageCheck(
            "cohort_cardinality_agreement",
            False,
            f"batch declares more than one object cardinality ({detail}); "
            f"this package declares {report.object_cardinality!r}",
        )
        resolved.append(
            replace(
                report,
                checks=tuple(
                    failure if check.name == "cohort_cardinality_agreement" else check
                    for check in report.checks
                ),
            )
        )
    return resolved


def write_validation_report_csv(
    reports: Iterable[PackageValidationReport],
    csv_path: str | Path,
) -> Path:
    """Write a batch of reports to a machine-readable CSV triage table.

    One row per package: the package directory, identity, the three
    parts of the verdict and acceptance, the overall verdict, a pass/fail
    per check, the joined reasons for every failed check, and the joined
    warnings of every check that passed with one.
    """

    csv_path = Path(csv_path)
    fieldnames = [
        "package_dir",
        "sample_id",
        "image_key",
        "slide_id",
        "object_cardinality",
        "structurally_valid",
        "finalized",
        "training_eligible",
        "accepted",
        "passed",
        *CHECK_KEYS,
        "reasons",
        "warnings",
    ]
    with open_csv_table(csv_path, fieldnames) as writer:
        for report in reports:
            row: dict[str, str] = {
                "package_dir": str(report.package_dir),
                "sample_id": report.sample_id or "",
                "image_key": report.image_key or "",
                "slide_id": report.slide_id or "",
                "object_cardinality": report.object_cardinality or "",
                "structurally_valid": "pass" if report.structurally_valid else "fail",
                "finalized": "pass" if report.finalized else "fail",
                "training_eligible": "pass" if report.training_eligible else "fail",
                "accepted": "pass" if report.accepted else "fail",
                "passed": "pass" if report.passed else "fail",
                "reasons": " | ".join(report.failing_reasons()),
                "warnings": " | ".join(report.warnings()),
            }
            for key in CHECK_KEYS:
                row[key] = "pass" if report.check(key).passed else "fail"
            writer.writerow(row)
    return csv_path


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------


def _load_for_schema(
    package_dir: Path, by_name: dict[str, PackageCheck]
) -> SamplePackage | None:
    """Load ``package_dir`` through ``load_sample_package``, record
    ``schema_conformance`` in ``by_name``, and return the package or ``None`` on
    contract/I/O errors.
    """

    try:
        package = load_sample_package(package_dir)
    except _CONTRACT_ERRORS as exc:
        by_name["schema_conformance"] = PackageCheck(
            "schema_conformance", False, _message(exc, package_dir)
        )
        return None
    by_name["schema_conformance"] = PackageCheck("schema_conformance", True)
    return package


def _record_mask_integrity(
    package_dir: Path,
    package: SamplePackage | None,
    by_name: dict[str, PackageCheck],
) -> str | None:
    """Verify payload arrays, hashes, record cross-references, and annotation status via
    ``load_sample_payload``, recording ``mask_integrity`` in ``by_name``.

    Returns the decoded ``image_key``, or ``None`` if ``package`` is ``None`` or
    loading fails.
    """

    if package is None:
        by_name["mask_integrity"] = PackageCheck(
            "mask_integrity", False, "not evaluated: package did not load"
        )
        return None
    try:
        image_key = image_key_of(load_sample_payload(package_dir).image)
    except _CONTRACT_ERRORS as exc:
        by_name["mask_integrity"] = PackageCheck(
            "mask_integrity", False, _message(exc, package_dir)
        )
        return None
    by_name["mask_integrity"] = PackageCheck("mask_integrity", True)
    return image_key


def _check_provenance_honesty(package: SamplePackage, package_dir: Path) -> PackageCheck:
    """Reject placeholder annotator identities, unknown markers and package marker
    definitions that conflict with local definitions.
    """

    violations: list[str] = []
    # Stain identities resolve in this machine's marker library plus the
    # definitions the package carries for its lab's own markers; a carried
    # definition that differs from this machine's is itself a violation.
    local = local_declared_markers()
    try:
        library = package_declared_markers(local, package, package_dir).library
    except ValueError as error:
        violations.append(str(error))
        library = local.library
    if package.annotator is None or is_unacceptable_annotator_identity(
        package.annotator
    ):
        violations.append(
            f"annotator identity {package.annotator!r} is not a usable "
            "human identifier"
        )
    for assignment in package.channels:
        if resolve_marker_id(assignment.marker_id, library) is None:
            violations.append(
                f"channel {assignment.index} marker {assignment.marker_id!r} "
                "is not a known marker identity"
            )
    if violations:
        return PackageCheck("provenance_honesty", False, "; ".join(violations))
    return PackageCheck("provenance_honesty", True)


def _check_link_cardinality(package: SamplePackage) -> PackageCheck:
    """Warn when a nucleus parents several cilia under a solitary declaration.

    The check always passes. Its warning is the sentence the Save tab
    showed the annotator before finalizing, so the reviewer of a returned
    package reads the same nuclei and cilia the annotator was asked to
    check.
    """

    warning = several_cilia_on_one_nucleus_warning(
        package.parent_links, package.object_cardinality
    )
    if warning is None:
        return PackageCheck("link_cardinality", True)
    return PackageCheck("link_cardinality", True, warning, warning=True)


def _check_finalization_record(package_dir: Path) -> PackageCheck:
    """Confirm the package's finalization record passes the full finalization gate.

    The gate is the one export and intake run: the record is present, every
    condition it states holds, its fingerprints match the package's
    contents, and every cilium can carry one centerline. A package saved
    as a draft and never finalized fails here.
    """

    failure = finalized_package_verdict(package_dir).failure
    if failure is None:
        return PackageCheck("finalization_record", True)
    return PackageCheck(
        "finalization_record", False, _message(failure, package_dir) or type(failure).__name__
    )


def _message(exc: BaseException, package_dir: Path) -> str:
    """Return a one-line reason string for a caught contract error.

    A file of the package is named by its place in the package. The same
    package is checked where it was unpacked and again where it is kept,
    and the reason has to read the same in both places.
    """

    text = str(exc)
    for prefix in {str(package_dir), str(package_dir.resolve()), package_dir.as_posix()}:
        # The package reader opens its refusal with the folder it read.
        text = text.replace(f"invalid sample package {prefix}: ", "")
        for separator in ("\\", "/"):
            text = text.replace(prefix + separator, "")
    return " ".join(text.split())


__all__ = (
    "CHECK_KEYS",
    "PackageCheck",
    "PackageValidationReport",
    "validate_received_package",
    "validate_received_packages",
    "write_validation_report_csv",
)
