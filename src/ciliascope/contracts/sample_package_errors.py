"""Sample-package integrity and semantic error types."""

from __future__ import annotations

from pathlib import Path

CILIAML_PACKAGE_REFUSAL = (
    "it was written by CiliaML, the earlier name of CiliaSCOPE, which this version "
    "does not read; open its image in CiliaSCOPE and finalize it again"
)
"""What the package reader says of a sample package CiliaML wrote, after naming it.

The reader recognizes such a package by the name CiliaML in its manifest or
array-store metadata (``ciliascope.io.workspace.ciliaml_workspace``) and
refuses it with this sentence before parsing it, because its form is not
one this version reads.
"""


class SamplePackageIntegrityError(ValueError):
    """Raised when the on-disk payload no longer matches its recorded hashes."""

    def __init__(
        self,
        *,
        package_path: str | Path,
        field: str,
        expected_sha256: str,
        actual_sha256: str,
    ) -> None:
        self.package_path = Path(package_path)
        self.field = field
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256
        super().__init__(
            f"{field} mismatch for sample package {self.package_path}: "
            f"expected {expected_sha256}, observed {actual_sha256}"
        )


class RecordNamesAbsentObject(ValueError):
    """Raised when a stored record names an object that its mask does not hold.

    The message keeps the field names of the manifest, for logs and command
    output. ``plain_sentence`` says which record names which missing object
    in words for the person at the microscope; it starts in lower case and
    has no final stop, so a caller can place it inside a sentence. The dock
    never stores such a record, so a package that holds one was changed by
    something else after it was written.
    """

    def __init__(self, message: str, *, plain_sentence: str) -> None:
        super().__init__(message)
        self.plain_sentence = plain_sentence


def record_naming_absent_object(
    error: BaseException | None,
) -> RecordNamesAbsentObject | None:
    """The refusal for a record of an absent object that ``error`` came from, if any."""

    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, RecordNamesAbsentObject):
            return error
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return None


class SamplePackageSemanticError(ValueError):
    """Raised when a manifest cannot be read as a package or disagrees with its arrays.

    Covers a manifest missing a required field as well as records that
    disagree with the verified arrays; ``package_path`` names the package.
    """

    def __init__(self, *, package_path: str | Path, message: str) -> None:
        self.package_path = Path(package_path)
        super().__init__(f"invalid sample package {self.package_path}: {message}")


class ManifestValueRefused(ValueError):
    """Raised when a value in a sample package manifest is not one the contract accepts.

    ``SamplePackage.from_dict`` raises it for every value it refuses while
    reading a manifest: a field of the wrong type, a number out of range, a
    word outside its vocabulary, a record that names an absent object (whose
    own error is the cause). The message keeps the contract's text, which
    names the field. A plain ``ValueError`` or ``TypeError`` raised anywhere
    else while a package is loaded is not a refused manifest value.
    """


class PackageSchemaVersionError(ValueError, TypeError):
    """Raised when a manifest's ``package_schema_version`` is not readable.

    The version is absent, is not an integer, or is one this engine does
    not know. It subclasses ``ValueError`` (an absent or unknown version)
    and ``TypeError`` (a non-integer version) so that code catching either
    for a refused manifest value also catches it, while the command line
    can tell a schema-version refusal from any other by type.
    """
