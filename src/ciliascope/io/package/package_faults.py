"""Say in plain words what is wrong with a sample package that cannot be read.

A finalized package on disk can be damaged after it was written: a copy that
was interrupted, a sync that brought half of it, an edit by hand. The readers
refuse such a package with the error of whichever layer met the damage first:
the YAML parser's report with line and column, the text decoder of an array's
metadata, a decompression error, a contract message about a missing field.
Those are written for the log. The places that show a person why a
package was left out, or why an action on it was refused (the save section of
the Masks tab, the annotator export and its command), ask here for one clause
that names the part of the package at fault.

Two questions are answered. :func:`manifest_fault` looks at the manifest
itself, which costs one small read and tells the commonest damage apart
without running a reader. :func:`fault_clause` words an exception a reader
raised, by the kinds of error found in its chain of causes; it returns
``None`` for an error it does not recognise. A caller shows the message of
such an error only when it was written for the person (the finalization
checks word their refusals themselves, as ``InputRefusal`` and
``CiliaScopeError`` do); any other error is said in general words, its
text going to the log or the record.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from ciliascope.contracts.sample_package_errors import (
    CILIAML_PACKAGE_REFUSAL,
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.errors import CiliaScopeError, InputRefusal
from ciliascope.io.package.manifest_file import refuse_package_ciliaml_wrote
from ciliascope.io.yaml_files import parse_yaml

MANIFEST_NAME = "sample.yaml"
_MANIFEST_NOT_YAML = (
    f"its record file {MANIFEST_NAME} could not be read: it is not valid YAML (it may have "
    "been cut off while it was written)"
)
_UNDECODABLE_ARRAY = re.compile(r"stored array (\S+) could not be decoded")
# The readers' own words for a manifest without a field, for a part of the
# array store the manifest names and the store does not hold, and for a mask
# kind (schema id) that is not registered in this version.
_MISSING_MANIFEST_FIELD = re.compile(r"manifest is missing the field (\S+)")
_MISSING_FROM_STORE = re.compile(
    r"(?:stored array (?P<array>\S+) is missing from the Zarr store"
    r"|missing (?P<object>.+?) from Zarr store)"
)
_UNKNOWN_MASK_KIND = re.compile(r"must be a registered (?:mask )?schema(?: id)?, got (\S+)")
# What each checksum a sample.yaml records covers, in words, by the name of
# the manifest field that holds it. A field holding an object id between its
# two parts (``nucleus_objects.<id>.mask_sha256``) is matched by its first and
# last part.
_CHECKSUMMED_PART = {
    "payload_fingerprint": "its image and masks as a whole",
    "image_sha256": "its image",
    "mask_sha256": "its cilium mask",
}


def checksummed_part(field: str) -> str:
    """The part of a package the checksum held in manifest field ``field`` covers, in words.

    Parameters
    ----------
    field : str
        The manifest field holding the checksum, dotted for nested fields
        (``companion_masks.<role>.<field>``,
        ``nucleus_objects.<id>.mask_sha256``). A field holding an object id
        between its two parts is matched by its first and last part.

    Returns
    -------
    str
        A noun phrase such as ``"its image"``; ``"one of its files"`` for a
        field not recognised.
    """

    if field in _CHECKSUMMED_PART:
        return _CHECKSUMMED_PART[field]
    parts = field.split(".")
    if len(parts) == 3 and parts[0] == "companion_masks":
        return f"its {parts[1]} mask"
    if len(parts) == 3 and parts[0] == "cilium_polylines":
        return f"the centerline of its cilium {parts[1]}"
    if len(parts) == 3 and parts[2] == "mask_sha256":
        kind = parts[0].removesuffix("_objects").replace("_", " ")
        return f"the mask of its {kind} {parts[1]}"
    return "one of its files"


# The reader names an object whose mask the array store lacks as
# ``<kind> object <id> mask`` (``nucleus object 3 mask``).
_OBJECT_MASK = re.compile(r"(?P<kind>[a-z_ ]+?) object (?P<id>\S+) mask")


def stored_part(path: str) -> str:
    """The part of a package an array of its image and masks file holds, in words.

    Parameters
    ----------
    path : str
        The array's place in ``sample.zarr`` as the readers name it:
        ``image``, ``labels/mask`` (the cilium mask), ``labels/<role>`` (a
        companion mask), ``<kind>_objects/<id>/mask`` (one object's mask) or
        ``cilium_polylines/<id>/points`` (one cilium's centerline).

    Returns
    -------
    str
        The same words as :func:`checksummed_part` uses for the checksum of
        that part; ``"one of its parts"`` for a path not recognised.
    """

    if path == "image":
        return "its image"
    parts = path.split("/")
    if parts == ["labels", "mask"]:
        return "its cilium mask"
    if len(parts) == 2 and parts[0] == "labels":
        return f"its {parts[1].replace('_', ' ')} mask"
    if len(parts) == 3 and parts[0] == "cilium_polylines" and parts[2] == "points":
        return f"the centerline of its cilium {parts[1]}"
    if len(parts) == 3 and parts[0].endswith("_objects") and parts[2] == "mask":
        kind = parts[0].removesuffix("_objects").replace("_", " ")
        return f"the mask of its {kind} {parts[1]}"
    return "one of its parts"


_PROGRAM_ERRORS = (
    AssertionError,
    AttributeError,
    IndexError,
    NameError,
    NotImplementedError,
    ZeroDivisionError,
)


def manifest_fault(package_dir: str | Path) -> str | None:
    """What is wrong with the manifest of the package, as one clause; ``None`` when it reads as one.

    Looked at are the things that make every reader fail before it reaches
    the arrays: the package was written by CiliaML, or the file is missing,
    cannot be opened, is empty, is not UTF-8 YAML, or is not a mapping. A
    manifest that passes can still be refused by a reader for a field it
    lacks or one that does not fit; the reader words that.

    Parameters
    ----------
    package_dir : str | Path
        The package directory.

    Returns
    -------
    str | None
        The clause, or ``None`` when the manifest reads as a mapping.
    """

    manifest_path = Path(package_dir) / MANIFEST_NAME
    # A package CiliaML wrote is refused by every reader before its manifest
    # is parsed; that refusal is what is wrong with it.
    try:
        refuse_package_ciliaml_wrote(package_dir)
    except SamplePackageSemanticError:
        return CILIAML_PACKAGE_REFUSAL
    try:
        data = manifest_path.read_bytes()
    except FileNotFoundError:
        return f"its record file {MANIFEST_NAME} is missing"
    except OSError as error:
        return (
            f"its record file {MANIFEST_NAME} could not be read "
            f"({error.strerror or 'the file system refused'})"
        )
    if not data.strip():
        return f"its record file {MANIFEST_NAME} could not be read: it is empty"
    try:
        manifest = parse_yaml(data.decode("utf-8"), source=manifest_path)
    except (yaml.YAMLError, UnicodeDecodeError):
        return _MANIFEST_NOT_YAML
    if not isinstance(manifest, dict):
        return (
            f"its record file {MANIFEST_NAME} could not be read: it does not hold a package "
            "record"
        )
    return None


def array_store_fault(package_dir: str | Path) -> str | None:
    """``"its image and masks file sample.zarr is missing"`` when the package has none; else ``None``.

    The array store's readers report a store that is not there as a file
    not found with no name, which says nothing about which part is gone.

    Parameters
    ----------
    package_dir : str | Path
        The package directory.

    Returns
    -------
    str | None
        The clause when ``sample.zarr`` is not a directory there, else
        ``None``.
    """

    if (Path(package_dir) / "sample.zarr").is_dir():
        return None
    return "its image and masks file sample.zarr is missing"


def _chain(error: BaseException) -> list[BaseException]:
    """``error`` and the errors it was raised from, outermost first."""

    found: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in found:
        found.append(current)
        current = current.__cause__ or current.__context__
    return found


def fault_clause(error: BaseException) -> str | None:
    """One clause for an error a package reader raised, or ``None`` when its kind is not known here.

    Parameters
    ----------
    error : BaseException
        The error a package reader raised.

    Returns
    -------
    str | None
        The clause, or ``None`` when the error's kind is not known here.

    Notes
    -----
    Recognised, anywhere in the error's chain of causes: a package CiliaML
    wrote, a manifest that is not YAML, a manifest that lacks a field, a
    manifest that names a mask kind this version does not know, array-store
    metadata that cannot be decoded as text (an empty or cut-off
    ``zarr.json``), a stored array that cannot be decoded (an empty or
    cut-off chunk file), a part of the array store that the manifest names
    and the store does not hold, files that no longer match the checksums
    the manifest records, and a file the file system would not give. An
    error of the program itself (an assertion, attribute, index, name,
    not-implemented or zero-division error at the root of the chain, when
    nothing above matched) is said to be one. The array store is blamed only
    where the reader reports it at fault; any other error is not known here.
    """

    chain = _chain(error)
    if any(isinstance(link, yaml.YAMLError) for link in chain):
        return _MANIFEST_NOT_YAML
    # The decoder's error class is told by its name: the module that defines
    # it is not imported in this code base.
    if any(type(link).__name__ == "JSONDecodeError" for link in chain):
        return (
            "the index of its image and masks file sample.zarr cannot be read (a zarr.json file "
            "in it is empty or cut off)"
        )
    for link in chain:
        if isinstance(link, SamplePackageSemanticError):
            message = str(link)
            if message.endswith(CILIAML_PACKAGE_REFUSAL):
                return CILIAML_PACKAGE_REFUSAL
            undecodable = _UNDECODABLE_ARRAY.search(message)
            if undecodable is not None:
                return (
                    f"{stored_part(undecodable.group(1))} cannot be decoded from its image and "
                    "masks file sample.zarr (a file in it is empty or cut off)"
                )
            missing_field = _MISSING_MANIFEST_FIELD.search(message)
            if missing_field is not None:
                return (
                    f"its record file {MANIFEST_NAME} lacks the field {missing_field.group(1)}"
                )
            missing_part = _MISSING_FROM_STORE.search(message)
            if missing_part is not None:
                if missing_part.group("array"):
                    what = stored_part(missing_part.group("array"))
                else:
                    named = missing_part.group("object")
                    object_mask = _OBJECT_MASK.fullmatch(named)
                    if object_mask is not None:
                        kind = object_mask.group("kind").replace("_", " ")
                        what = f"the mask of its {kind} {object_mask.group('id')}"
                    else:
                        what = f"the {named}"
                return (
                    f"its image and masks file sample.zarr does not hold {what}, which its "
                    f"record file {MANIFEST_NAME} names"
                )
    for link in chain:
        unknown_kind = _UNKNOWN_MASK_KIND.search(str(link))
        if isinstance(link, ValueError) and unknown_kind is not None:
            return (
                f"its record file {MANIFEST_NAME} names a kind of mask, {unknown_kind.group(1)}, that this "
                "version of CiliaSCOPE does not know"
            )
    for link in chain:
        if isinstance(link, SamplePackageIntegrityError):
            return (
                f"{checksummed_part(link.field)} no longer matches the checksum its record "
                f"file {MANIFEST_NAME} records (a file of the package was changed after it "
                "was written)"
            )
    for link in chain:
        if isinstance(link, FileNotFoundError):
            if link.filename:
                return f"its file {Path(link.filename).name} is missing"
            return "one of its files is missing"
    for link in chain:
        if isinstance(link, OSError):
            name = Path(link.filename).name if link.filename else "a file of it"
            if isinstance(link, PermissionError):
                why = "another program has it open, or this account may not read it"
            else:
                why = "the system refused to read it"
            return f"{name} could not be read ({why})"
    # Errors of the program itself: nothing about the package is known from
    # them, and the person is told so rather than that a file is damaged.
    if isinstance(chain[-1], _PROGRAM_ERRORS):
        return (
            "a fault in CiliaSCOPE itself stopped it from being read, and the "
            "package may be whole"
        )
    return None


def package_fault(package_dir: str | Path, error: BaseException) -> str:
    """The clause to show for ``error``, raised while the package at ``package_dir`` was read.

    Parameters
    ----------
    package_dir : str | Path
        The package directory.
    error : BaseException
        The error raised while reading it.

    Returns
    -------
    str
        The first that applies: the manifest's own fault
        (:func:`manifest_fault`), an array store that is not there
        (:func:`array_store_fault`), the kind of the error
        (:func:`fault_clause`), the error's own message when it was written
        for the person (:func:`authored_clause`), and otherwise ``"it could
        not be read"``.
    """

    return (
        manifest_fault(package_dir)
        or array_store_fault(package_dir)
        or fault_clause(error)
        or authored_clause(error)
        or "it could not be read"
    )


def authored_clause(error: BaseException) -> str | None:
    """The message of ``error`` without its full stop, when it was written for the person.

    Parameters
    ----------
    error : BaseException
        Any error.

    Returns
    -------
    str | None
        The message of an ``InputRefusal`` or a ``CiliaScopeError``,
        stripped of surrounding whitespace and trailing full stops; ``None``
        for any other error (or an empty message), whose text is for the
        log: a library's or a contract check's words name internal fields
        and types.
    """

    if isinstance(error, (InputRefusal, CiliaScopeError)):
        text = str(error.message if isinstance(error, CiliaScopeError) else error).strip()
        return text.rstrip(".") or None
    return None


__all__ = [
    "MANIFEST_NAME",
    "array_store_fault",
    "authored_clause",
    "checksummed_part",
    "fault_clause",
    "manifest_fault",
    "package_fault",
    "stored_part",
]
