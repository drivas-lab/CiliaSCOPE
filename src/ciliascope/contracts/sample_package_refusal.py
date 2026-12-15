"""The public refusal for a sample package the loader could not read.

Every command that opens a package a user handed over reports a damaged one
the same way: the package-integrity code, or the schema-version code when the
manifest names a version this engine cannot read. The mapping lives here, below
the command layer, so the verbs and the measurement run share one answer and a
malformed manifest value is not a different error depending on which command
touched it first.

The message is one sentence for the person who handed the package over: which
package, and what is wrong with it in plain words. The loader's own text, with
manifest field names and checksums, goes into the error's context as
``detail``, with the checksums and the field under their own keys.
"""

from __future__ import annotations

import re
from pathlib import Path

from ciliascope.contracts.sample_package import KNOWN_PACKAGE_SCHEMA_VERSIONS
from ciliascope.contracts.sample_package_errors import (
    CILIAML_PACKAGE_REFUSAL,
    ManifestValueRefused,
    PackageSchemaVersionError,
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
    record_naming_absent_object,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode

# The exceptions a sample package loader raises for a package the user
# handed over that cannot be read as one: a digest mismatch, a semantic
# violation (a manifest missing a field arrives as one), a schema version
# the engine cannot read, and the contract's refusal of a manifest value,
# such as an annotator that is a number or a pixel size of zero. A plain
# ValueError or TypeError is not among them: one raised while a package is
# loaded comes from a fault in the loader or a library it calls, and is
# left to reach internal_error. Every command that loads a package catches
# exactly this tuple, plus the YAML parser's error for a manifest that is
# not YAML, and reports through sample_package_error.
SAMPLE_PACKAGE_LOAD_ERRORS: tuple[type[BaseException], ...] = (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
    PackageSchemaVersionError,
    ManifestValueRefused,
)


# The loader's words for a manifest without a field, and the contract's for a
# field whose value it refuses ("pixel_size_um must be > 0, got 0.0"). The
# field is named to the person because it is the line of sample.yaml to look
# at; the rest of the text stays in the context.
_MISSING_FIELD = re.compile(r"missing the field '?([A-Za-z_][A-Za-z0-9_.]*)'?")
_UNKNOWN_VERSION = re.compile(r"package_schema_version (-?\d+) is not supported")
_REFUSED_FIELD = re.compile(r"([a-z_][a-z0-9_.]*) must (?:be|record|name|hold)\b")
# The package readers' words for a stored array or store record that is cut
# off, and for a part of the store the manifest names and the store lacks.
_UNDECODABLE_STORE = re.compile(r"could not be decoded")
_MISSING_FROM_STORE = re.compile(r"missing from the Zarr store|missing .+ from Zarr store")


def sample_package_error(
    exc: BaseException, *, context: dict[str, object] | None = None
) -> CiliaScopeError:
    """The coded error for a sample package the loader refused.

    ``context`` names the input at fault for the refusals whose
    exception does not carry a path of its own.
    """
    detail = str(exc)
    package_path = getattr(exc, "package_path", None)
    where = package_path if package_path is not None else (context or {}).get("sample")
    if where is not None and Path(str(where)).name == "sample.yaml":
        where = Path(str(where)).parent
    package = f"The sample package {where}" if where else "The sample package"
    if isinstance(exc, SamplePackageIntegrityError):
        return CiliaScopeError(
            code=CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY,
            message=(
                f"{package} is not read because one of its files no longer matches the "
                "checksum its sample.yaml records, so it was changed after it was written."
            ),
            context={
                "field": exc.field,
                "expected_sha256": exc.expected_sha256,
                "actual_sha256": exc.actual_sha256,
                "package_path": str(exc.package_path),
                "detail": detail,
            },
        )
    absent = record_naming_absent_object(exc)
    if absent is not None:
        reason = absent.plain_sentence
    elif isinstance(exc, PackageSchemaVersionError):
        unknown = _UNKNOWN_VERSION.search(detail)
        if unknown is not None:
            reason = (
                f"its sample.yaml states package version {unknown.group(1)}, which this "
                "version of CiliaSCOPE does not read"
            )
            if int(unknown.group(1)) < min(KNOWN_PACKAGE_SCHEMA_VERSIONS):
                reason += "; export it again from its source annotations"
        elif "must be an int" in detail:
            reason = "the package version its sample.yaml states is not a whole number"
        else:
            reason = "its sample.yaml does not state a package version"
    elif (missing := _MISSING_FIELD.search(detail)) is not None:
        reason = f"its sample.yaml lacks the field {missing.group(1)}"
    elif isinstance(exc, SamplePackageSemanticError) and detail.endswith(
        CILIAML_PACKAGE_REFUSAL
    ):
        # The reader's own sentence says what the package is and what to do.
        reason = CILIAML_PACKAGE_REFUSAL
    elif ": sample.yaml is not UTF-8 text" in detail:
        reason = "its sample.yaml is not UTF-8 text"
    elif ": sample.yaml does not hold a package record" in detail:
        reason = "its sample.yaml does not hold a package record"
    elif isinstance(exc, SamplePackageSemanticError) and _UNDECODABLE_STORE.search(detail):
        reason = "a file of its image and masks store sample.zarr is empty or cut off"
    elif isinstance(exc, SamplePackageSemanticError) and _MISSING_FROM_STORE.search(detail):
        reason = "its image and masks store sample.zarr lacks a part its sample.yaml names"
    elif isinstance(exc, SamplePackageSemanticError):
        reason = (
            "its records are incomplete or do not agree with its image and masks"
        )
    elif (refused := _REFUSED_FIELD.match(detail)) is not None:
        reason = f"the value of {refused.group(1)} in its sample.yaml is missing or not valid"
    else:
        reason = "its sample.yaml holds a value that is not valid"
    message = f"{package} is not read because {reason}."
    if isinstance(exc, SamplePackageSemanticError):
        return CiliaScopeError(
            code=CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY,
            message=message,
            context={"package_path": str(exc.package_path), "detail": detail},
        )
    # A manifest whose schema version this engine cannot read (absent, not
    # an integer, or unknown) is the schema-version code's documented scope;
    # every other refusal is the package's own integrity.
    code = (
        CiliaScopeErrorCode.PACKAGE_SCHEMA_PREDATES_VERSIONING
        if isinstance(exc, PackageSchemaVersionError)
        else CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY
    )
    return CiliaScopeError(
        code=code, message=message, context={**(context or {}), "detail": detail}
    )


__all__ = ["SAMPLE_PACKAGE_LOAD_ERRORS", "sample_package_error"]
