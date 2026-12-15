"""Tell what CiliaML wrote, so that CiliaSCOPE never writes into it.

CiliaML is the name CiliaSCOPE carried through version 0.2.15. Nothing
CiliaML wrote is written into, replaced, moved, renamed or deleted. Before
each write one of four questions is asked, from the bytes of records at fixed
places; nothing is loaded and no lock is taken.

Notes
-----
The four questions and the refusal that asks each:

1. Is this sample package CiliaML's
   (:func:`refuse_writing_into_ciliaml_package`)? The package reader refuses
   every package that carries CiliaML's identity, with no exemption for a
   converted working folder, so this refusal stands behind it.
2. Did CiliaML measure into this folder
   (:func:`refuse_writing_into_ciliaml_measurement`,
   :func:`refuse_writing_inside_ciliaml_measurement`)?
3. Is this record of a folder of images CiliaML's
   (:func:`refuse_writing_into_ciliaml_folder_record`)?
4. Is this working folder CiliaML's as a whole
   (:func:`refuse_writing_into_ciliaml_workspace`)? Also asked when the dock
   starts.

A working folder that holds a completed conversion record
(``.ciliascope-migration.yaml`` with ``phase: complete``) was converted once
and is CiliaSCOPE's own: none of the write refusals applies inside it
(:func:`inside_converted_workspace`).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml

from ciliascope.contracts.sample_package_errors import CILIAML_PACKAGE_REFUSAL
from ciliascope.errors import InputRefusal
from ciliascope.io.package.naming import package_bucket_dir_name
from ciliascope.io.yaml_files import read_yaml_document

CILIAML_WORKSPACE_REFUSAL = (
    "This workspace folder was written by CiliaML, the earlier name of CiliaSCOPE, "
    "and this version of CiliaSCOPE does not read it."
)
"""What to say of a working folder :func:`is_unconverted_ciliaml_workspace` reports."""

CILIAML_RECORD_REFUSAL = (
    "it was written by CiliaML, the earlier name of CiliaSCOPE, and this version of "
    "CiliaSCOPE does not read it"
)
"""What the working-copy store says of a store in CiliaML's form, after naming it."""

_CONVERSION_RECORD_NAME = ".ciliascope-migration.yaml"
_CONVERSION_RECORD_SCHEMA = b"ciliascope-identity-conversion-transaction-v1"
_PHASE_COMPLETE = re.compile(rb"^phase: complete\s*$", re.MULTILINE)
_SCHEMA = re.compile(rb"^schema: (ciliaml|ciliascope)-", re.MULTILINE)
_CONTRACT = re.compile(rb"contract_id: (ciliaml|ciliascope)-")
_ZARR_NAMESPACE = re.compile(rb'"(ciliaml|ciliascope)"\s*:')
_COMPARISON_SUFFIXES = {".ciliaml-compare.yaml": "ciliaml", ".ciliascope-compare.yaml": "ciliascope"}
_RUN_RECORD_NAME = "measurement_run.yaml"
_EXPERIMENT_RECORD_NAME = "experiment.yaml"
# CiliaML recorded a value taken from a file name with the source ``filename``.
# This version writes ``filename_regex`` and does not read the other word.
_CILIAML_METADATA_SOURCE = re.compile(rb"^[ \t]*source:[ \t]*filename[ \t]*\r?$", re.MULTILINE)
# CiliaML's first experiment records carried schema_version 1.0; this version
# has only ever written 1.1, the form CiliaML moved to soon after.
_CILIAML_EXPERIMENT_SCHEMA = re.compile(
    rb"^schema_version:[ \t]*['\"]?1\.0['\"]?[ \t]*\r?$", re.MULTILINE
)
# An identity value in a package manifest that starts with CiliaML's name (the
# finalization record CiliaML wrote), and the group of attributes CiliaML kept
# its own under in the root metadata of a package's array store.
_MANIFEST_IDENTITY = re.compile(
    rb"^[ \t-]*(?:schema|gate_version|contract_id|producer_id):[ \t]*['\"]?ciliaml-",
    re.MULTILINE,
)
_CILIAML_ZARR_NAMESPACE = re.compile(rb'"ciliaml"\s*:')
_HEAD_BYTES = 4096
# How many images of a measured folder are asked who wrote them. A folder
# CiliaML wrote holds nothing but records in CiliaML's form, so the first
# image that names its writer answers for the folder; the others looked at
# are there to pass over images that name neither application (one never
# searched for objects, or whose measurement failed, has no package or no
# run record). Looking at 25 answers any folder in which fewer than 25 such
# images are listed before the first that names its writer, and bounds the
# question at four reads for each image looked at, 100 in all, however many
# images the folder holds.
_ENTRIES_LOOKED_AT = 25


class CiliaMLWriteRefused(InputRefusal):
    """A write was asked for into something CiliaML wrote, and nothing was written.

    The message is written for the person who named that place, so a command
    reports it as a refusal of its input and not as a failure of its own.

    Attributes
    ----------
    path : Path
        The folder or package the write was refused for.
    """

    def __init__(self, message: str, path: Path) -> None:
        super().__init__(message)
        self.path = path


def _head(path: Path) -> bytes:
    try:
        with path.open("rb") as handle:
            return handle.read(_HEAD_BYTES)
    except OSError:
        return b""


def _first_entries(directory: Path) -> list[Path]:
    """Up to ``_ENTRIES_LOOKED_AT`` entries of ``directory``; none when it cannot be listed."""
    found: list[Path] = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                found.append(Path(entry.path))
                if len(found) >= _ENTRIES_LOOKED_AT:
                    break
    except OSError:
        return []
    return found


def _entries(directory: Path) -> list[Path]:
    """Every entry of ``directory``; none when it cannot be listed or is no folder."""
    try:
        with os.scandir(directory) as entries:
            return [Path(entry.path) for entry in entries]
    except OSError:
        return []


def _writer(pattern: re.Pattern[bytes], head: bytes) -> str | None:
    """``"ciliaml"`` or ``"ciliascope"`` as the bytes name it, or ``None`` for neither."""
    found = pattern.search(head)
    return found.group(1).decode("ascii") if found else None


def _run_writer(folder: Path) -> str | None:
    """Which application wrote the measurement run recorded in ``folder``, if one is.

    Told by the first table contract the run record names, read from the
    whole record. Every route that asks whether CiliaML made a measurement
    run (the write refusals, the list of a folder's images, the list of
    measured runs, Compare) asks here.
    """
    return _writer(_CONTRACT, _whole(folder / _RUN_RECORD_NAME))


def _package_writer(package: Path) -> str | None:
    """Which application wrote the sample package at ``package``.

    ``"ciliaml"`` for a package that carries CiliaML's identity
    (:func:`package_bytes_written_by_ciliaml`, wherever it lies); otherwise
    the application whose name the root metadata of its array store keeps
    the package attributes under, or ``None`` for neither. Three reads: the
    manifest and the two store metadata files, each read once.
    """
    payload = package / "sample.zarr"
    store_metadata = (_whole(payload / "zarr.json"), _whole(payload / ".zattrs"))
    if package_bytes_written_by_ciliaml(_whole(package / "sample.yaml"), store_metadata):
        return "ciliaml"
    return _writer(_ZARR_NAMESPACE, b"".join(store_metadata))


def is_ciliaml_package(package_dir: str | Path) -> bool:
    """Whether the sample package at ``package_dir`` is CiliaML's, for the write refusal.

    Parameters
    ----------
    package_dir : str | Path
        Folder of the sample package.

    Returns
    -------
    bool
        True when the package carries CiliaML's identity
        (:func:`package_carries_ciliaml_identity`) and does not lie in a
        converted working folder (:func:`inside_converted_workspace`). False
        for a folder that is no package or cannot be read.
    """
    return package_carries_ciliaml_identity(package_dir) and not inside_converted_workspace(
        package_dir
    )


def _whole(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""


def package_bytes_written_by_ciliaml(manifest: bytes, store_metadata: Iterable[bytes]) -> bool:
    """Whether a sample package carries CiliaML's identity, told from the bytes of its records.

    Parameters
    ----------
    manifest : bytes
        The package's ``sample.yaml``.
    store_metadata : Iterable[bytes]
        The root metadata of its array store (``sample.zarr/zarr.json`` and
        ``sample.zarr/.zattrs``, whichever exist).

    Returns
    -------
    bool
        True when the manifest holds an identity value (``schema``,
        ``gate_version``, ``contract_id`` or ``producer_id``) starting with
        ``ciliaml-`` (the finalization record CiliaML wrote), or the root
        metadata keeps the package attributes under a ``"ciliaml"`` key.
    """
    if _MANIFEST_IDENTITY.search(manifest):
        return True
    return any(_CILIAML_ZARR_NAMESPACE.search(metadata) for metadata in store_metadata)


def package_carries_ciliaml_identity(package_dir: str | Path) -> bool:
    """Whether the sample package at ``package_dir`` carries CiliaML's identity.

    Asks :func:`package_bytes_written_by_ciliaml` of its manifest and the
    root metadata of its array store, each read whole. A file that cannot be
    read counts as empty, so a folder that is no package is not recognised.

    Parameters
    ----------
    package_dir : str | Path
        Folder of the sample package.

    Returns
    -------
    bool
        Whether the package carries CiliaML's identity, wherever it lies.
    """
    package_dir = Path(package_dir)
    payload = package_dir / "sample.zarr"
    return package_bytes_written_by_ciliaml(
        _whole(package_dir / "sample.yaml"),
        (_whole(payload / name) for name in ("zarr.json", ".zattrs")),
    )


def is_ciliaml_measurement_run(folder: str | Path) -> bool:
    """Whether ``folder`` holds the record of a measurement run CiliaML made.

    Parameters
    ----------
    folder : str | Path
        Folder that may hold a ``measurement_run.yaml``.

    Returns
    -------
    bool
        True when the first table contract of the run record names CiliaML.

    Notes
    -----
    The answer does not depend on a conversion record: the record of a
    folder's images asks it to show an image CiliaML alone measured as
    predicted, wherever the folder lies, and
    :func:`refuse_writing_inside_ciliaml_measurement` asks it of the
    ``measure`` folder inside each folder it checks, after asking
    :func:`inside_converted_workspace` itself.
    """
    return _run_writer(Path(folder)) == "ciliaml"


def inside_converted_workspace(path: str | Path) -> bool:
    """Whether ``path`` is, or lies in, a working folder that holds a completed conversion record.

    Such a working folder was converted once (``.ciliascope-migration.yaml``
    of the conversion schema, with ``phase: complete``, read to its first
    4 kB) and is CiliaSCOPE's own since: what it still holds in CiliaML's
    form is replaced by a new measurement or a new save of the same image,
    as any earlier result of that image is.

    Parameters
    ----------
    path : str | Path
        Any path; it and each of its parents are asked.

    Returns
    -------
    bool
        Whether a completed conversion record lies at ``path`` or a parent.
    """
    path = Path(path).absolute()
    return any(_was_converted(folder) for folder in (path, *path.parents))


def holds_ciliaml_measurement(folder: str | Path) -> bool:
    """Whether ``folder`` is a result folder, or a measured folder of images, that CiliaML wrote.

    At most ``_ENTRIES_LOOKED_AT`` images are looked at, with up to four
    reads each (the run record, and the package's manifest and store
    metadata), and nothing is walked.

    Parameters
    ----------
    folder : str | Path
        Result folder or measured folder of images.

    Returns
    -------
    bool
        True when the folder's own run record is CiliaML's, or when one of
        its first images under ``fields/`` has a run record
        (``fields/<image>/measure``) or a package (``fields/<image>/package``)
        CiliaML wrote.
    """
    folder = Path(folder)
    if _run_writer(folder) == "ciliaml":
        return True
    for field in _first_entries(folder / "fields"):
        if _run_writer(field / "measure") == "ciliaml" or _package_writer(field / "package") == "ciliaml":
            return True
    return False


def refuse_writing_into_ciliaml_measurement(folder: str | Path) -> None:
    """Refuse to write measurement or prediction output into a folder CiliaML measured.

    Called at the moment such output is about to be written, for the folder
    it goes into, by every function that writes it; never when a folder is
    only opened, listed or read. A folder that does not exist, or holds
    nothing CiliaML wrote, passes.

    Parameters
    ----------
    folder : str | Path
        Folder the output goes into.

    Raises
    ------
    CiliaMLWriteRefused
        When :func:`holds_ciliaml_measurement` says so and the folder is not
        inside a converted working folder
        (:func:`inside_converted_workspace`).
    """
    folder = Path(folder)
    if holds_ciliaml_measurement(folder) and not inside_converted_workspace(folder):
        raise CiliaMLWriteRefused(
            f"{folder} holds a measurement made by CiliaML, the earlier name of CiliaSCOPE, "
            "and CiliaSCOPE does not write into or replace what CiliaML wrote. Measure into "
            "another folder, or move that folder away first.",
            folder,
        )


def refuse_writing_inside_ciliaml_measurement(target: str | Path) -> None:
    """Refuse to write measurement output at or inside a folder CiliaML measured.

    Every folder from ``target`` up to the root of its drive is asked
    :func:`holds_ciliaml_measurement`, and so is the ``measure`` folder
    inside each (the measurement of one image of a folder run). A target
    inside a converted working folder (:func:`inside_converted_workspace`),
    or with no such folder above it, passes.

    Parameters
    ----------
    target : str | Path
        Folder the measurement output is to be written into.

    Raises
    ------
    CiliaMLWriteRefused
        Naming the first folder, nearest ``target`` first, that holds a
        measurement CiliaML made.
    """
    target = Path(target).absolute()
    if inside_converted_workspace(target):
        return
    for folder in (target, *target.parents):
        refuse_writing_into_ciliaml_measurement(folder)
        measured_image = folder / "measure"
        if is_ciliaml_measurement_run(measured_image):
            refuse_writing_into_ciliaml_measurement(measured_image)


def refuse_writing_into_ciliaml_package(package_dir: str | Path) -> None:
    """Refuse to change a sample package CiliaML wrote.

    Called, before anything is written, by every function that rewrites a
    package where it lies (its manifest, its stored centerlines) or replaces
    one with another. Any folder :func:`is_ciliaml_package` does not report
    passes.

    Parameters
    ----------
    package_dir : str | Path
        Folder of the sample package.

    Raises
    ------
    CiliaMLWriteRefused
        For a package :func:`is_ciliaml_package` reports.
    """
    package_dir = Path(package_dir)
    if is_ciliaml_package(package_dir):
        raise CiliaMLWriteRefused(
            f"the sample package {package_dir} was written by CiliaML, the earlier name of "
            "CiliaSCOPE, and CiliaSCOPE does not change what CiliaML wrote. The package was "
            "left as it is.",
            package_dir,
        )


def is_ciliaml_folder_record(record_dir: str | Path) -> bool:
    """Whether a working folder's record folder of a folder of images was written by CiliaML.

    Parameters
    ----------
    record_dir : str | Path
        Record folder kept under ``cohorts/`` for one folder of images.

    Returns
    -------
    bool
        True when it holds what CiliaML measured or saved
        (:func:`holds_ciliaml_measurement`), when its ``experiment.yaml``
        gives ``source: filename`` for a value (the word CiliaML wrote for a
        condition, replicate or field read from a file name; this version
        writes ``filename_regex``), or when that record carries
        ``schema_version`` 1.0, the form of CiliaML's first experiment
        records, which this version never wrote. The experiment record is
        read whole, as bytes.

    Notes
    -----
    Not told apart: a record folder in which a later CiliaML only opened the
    images and took no value from their names. That CiliaML wrote its
    experiment records at ``schema_version`` 1.1 in the form this version
    writes, so the record reads as this version's and it is answered False.
    """
    record_dir = Path(record_dir)
    if holds_ciliaml_measurement(record_dir):
        return True
    experiment = _whole(record_dir / _EXPERIMENT_RECORD_NAME)
    return (
        _CILIAML_METADATA_SOURCE.search(experiment) is not None
        or _CILIAML_EXPERIMENT_SCHEMA.search(experiment) is not None
    )


def refuse_writing_into_ciliaml_folder_record(record_dir: str | Path) -> None:
    """Refuse to write a folder of images' experiment record into a record folder CiliaML wrote.

    The working folder keeps one record folder under ``cohorts/`` for each
    folder of images, and the folder's experiment record is written into it
    when the folder is opened and when a run of it made from the command
    line is registered. This is the one case in which opening a folder of
    images is refused: every other CiliaML item is left out or refused by
    the reader or writer that meets it, and opening goes on. A record folder
    that does not exist, or holds nothing CiliaML wrote, passes.

    Parameters
    ----------
    record_dir : str | Path
        Record folder under ``cohorts/`` the experiment record goes into.

    Raises
    ------
    CiliaMLWriteRefused
        Before the experiment record is written or read, when the record
        folder is CiliaML's (:func:`is_ciliaml_folder_record`) and is not
        inside a converted working folder
        (:func:`inside_converted_workspace`).
    """
    record_dir = Path(record_dir)
    if is_ciliaml_folder_record(record_dir) and not inside_converted_workspace(record_dir):
        raise CiliaMLWriteRefused(
            "CiliaML, the earlier name of CiliaSCOPE, wrote the record this workspace keeps of "
            f"this folder of images, {record_dir}, and CiliaSCOPE does not write into it; to "
            "use these images in this workspace, move that record folder out of it.",
            record_dir,
        )


def _was_converted(root: Path) -> bool:
    head = _head(root / _CONVERSION_RECORD_NAME)
    return _CONVERSION_RECORD_SCHEMA in head and _PHASE_COMPLETE.search(head) is not None


# The folders a working folder keeps its own records in. A ``root`` that is
# itself the packages folder of a working folder holds slides instead.
_WORKING_FOLDER_PLACES = frozenset({
    "batch-runs",
    "cohorts",
    "compare-exports",
    "compare-projects",
    "measurements",
    "packages",
    "runs",
    "studies",
    "working-annotations",
})


def _writers_found(root: Path) -> Iterator[str | None]:
    """Which application wrote each record at the places of ``root`` that name their writer.

    One answer for each record, ``None`` for one that names neither
    application. Every entry of a place is read, in whatever order the file
    system lists it, so what is found does not depend on which record sorts
    first; the caller stops asking when it has its answer.
    """
    stores = root / "working-annotations"
    for store in _entries(stores):
        # A store under a hidden temporary name was cut off before it was
        # whole and is no working copy.
        if store.name != "current" and not store.name.startswith("."):
            yield _writer(_SCHEMA, _head(store / "ownership.yaml"))
    for slot in _entries(stores / "current"):
        if slot.name.startswith("source-"):
            yield _writer(_SCHEMA, _head(slot / "working.yaml"))
    for project in _entries(root / "compare-projects"):
        for suffix, writer in _COMPARISON_SUFFIXES.items():
            if project.name.endswith(suffix):
                yield writer
    for slide in _entries(root / "packages"):
        for package in _entries(slide):
            yield _package_writer(package)
    measurements = root / "measurements"
    yield _run_writer(measurements)
    for run in _entries(measurements):
        yield _run_writer(run)
    for group in ("cohorts", "batch-runs"):
        for folder in _entries(root / group):
            yield _run_writer(folder)
            for field in _entries(folder / "fields"):
                yield _package_writer(field / "package")
    for study in _entries(root / "studies"):
        for measured in _entries(study / "measurements"):
            yield _run_writer(measured)
        for package in _entries(study / "packages"):
            yield _package_writer(package)
    # ``root`` itself as a ``packages/`` folder: with the packages folder of
    # a CiliaML working folder chosen as the working folder, working copies
    # and packages would be written beside its slides. Asked only of a folder
    # laid out as one, each of its slide folders holding at least one package
    # and no other folder: any other folder (a lab folder of image folders,
    # say) that merely holds, somewhere among its contents, a
    # folder of packages CiliaML wrote (an old training export kept beside
    # image folders) is not CiliaML's packages folder, and refusing it would
    # refuse a working folder, or the folder a new one is made in, for what
    # sits beside them.
    slides = [
        slide
        for slide in _entries(root)
        if slide.name not in _WORKING_FOLDER_PLACES
        and not slide.name.startswith(".")
        and slide.is_dir()
    ]
    if all(_holds_only_packages(slide) for slide in slides):
        for slide in slides:
            for package in _entries(slide):
                yield _package_writer(package)


def _holds_only_packages(slide: Path) -> bool:
    """Whether ``slide`` holds at least one sample package and no other folder.

    A package is a folder that holds a ``sample.yaml``. Hidden folders,
    which a writer uses for a package not yet whole, are passed over, and
    files beside the packages do not count against it. A folder with no
    package in it (an image folder of channel files, an empty folder) is no
    slide of a packages folder.
    """
    packages = 0
    for entry in _entries(slide):
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        if not (entry / "sample.yaml").is_file():
            return False
        packages += 1
    return packages > 0


# The records a working folder keeps at its root and rewrites in ordinary
# use: the list of measured runs, the ledger of finalized packages, the log
# of what was done to them, and the list of folders opened lately.
_RUN_LIST_NAME = "measurement-runs-ledger.yaml"
_FINALIZATION_LEDGER_NAME = "finalization-ledger.yaml"
_AUDIT_EVENTS_NAME = "audit-events.yaml"
_RECENT_FOLDERS_NAME = "recent-folders.yaml"
_EXPERIMENT_ID = re.compile(rb"^experiment_id:[ \t]*['\"]?([^'\"\s]+)", re.MULTILINE)


def _mappings_in(path: Path, key: str | None = None) -> list[dict]:
    """The entries of a root record: a YAML list of mappings, or the list under ``key``.

    Empty for a record that is missing, cannot be read or has another shape.
    """
    try:
        document = read_yaml_document(path)
    except (OSError, ValueError, yaml.YAMLError):
        return []
    if key is not None:
        document = document.get(key) if isinstance(document, dict) else None
    if not isinstance(document, list):
        return []
    return [entry for entry in document if isinstance(entry, dict)]


def _stripped_string_value(entry: dict, name: str) -> str:
    """The string ``entry`` holds under ``name``, stripped; empty when it holds no string."""

    value = entry.get(name)
    return value.strip() if isinstance(value, str) else ""


def _folder_record_writer(record: Path) -> str | None:
    """Which application wrote the record folder kept of a folder of images, if it can be told.

    CiliaML's by :func:`is_ciliaml_folder_record`; this version's when its
    own run record, or the run record or package of one of its first
    ``_ENTRIES_LOOKED_AT`` images, is in the current form. A record folder holding an experiment
    record alone, in which no value came from a file name, names neither.
    """
    if is_ciliaml_folder_record(record):
        return "ciliaml"
    if _run_writer(record) == "ciliascope":
        return "ciliascope"
    for field in _first_entries(record / "fields"):
        if "ciliascope" in (_run_writer(field / "measure"), _package_writer(field / "package")):
            return "ciliascope"
    return None


def _run_list_writers(root: Path) -> Iterator[str | None]:
    """Who made each run the list of measured runs names.

    Told by the run record in the run's folder, where the folder still
    lies where the list says; otherwise by the record folder under
    ``cohorts/`` that carries the entry's experiment, which does not depend
    on where the working folder lies now.
    """
    experiments: dict[str, Path] | None = None
    for entry in _mappings_in(root / _RUN_LIST_NAME):
        result_dir = _stripped_string_value(entry, "result_dir")
        writer = _run_writer(Path(result_dir)) if result_dir else None
        experiment_id = _stripped_string_value(entry, "experiment_id")
        if writer is None and experiment_id:
            if experiments is None:
                experiments = {}
                for record in _entries(root / "cohorts"):
                    found = _EXPERIMENT_ID.search(_head(record / _EXPERIMENT_RECORD_NAME))
                    if found:
                        experiments[found.group(1).decode("utf-8", "replace")] = record
            record = experiments.get(experiment_id)
            writer = None if record is None else _folder_record_writer(record)
        yield writer


def _store_writer(root: Path, source_fingerprint: str) -> str | None:
    """Who wrote the working copy of the image with ``source_fingerprint``, if it has one here.

    The store is named as every writer of working copies names it
    (:func:`ciliascope.io.workspace.working_annotations.working_key_for_source`).
    ``None`` for a value that is no source fingerprint, which no store is
    named for.
    """
    # Imported here: the working-copy module asks this one who wrote a
    # working copy, and this module is kept free of what that one loads.
    from ciliascope.io.workspace.working_annotations import working_key_for_source

    try:
        working_key = working_key_for_source(source_fingerprint)
    except (TypeError, ValueError):
        return None
    store = root / "working-annotations" / working_key
    return _writer(_SCHEMA, _head(store / "ownership.yaml"))


def _finalization_ledger_writers(root: Path) -> Iterator[str | None]:
    """Who wrote the package, or failing that the working copy, each entry in the ledger is about."""
    for entry in _mappings_in(root / _FINALIZATION_LEDGER_NAME):
        sample_id = _stripped_string_value(entry, "sample_id")
        fingerprint = _stripped_string_value(entry, "source_fingerprint")
        writer = None
        if sample_id:
            try:
                bucket = package_bucket_dir_name(
                    _stripped_string_value(entry, "slide_id") or None, fingerprint
                )
            except ValueError:
                bucket = None
            if bucket:
                writer = _package_writer(root / "packages" / bucket / sample_id)
        yield writer or _store_writer(root, fingerprint)


def _audit_event_writers(root: Path) -> Iterator[str | None]:
    """Who wrote the snapshot each audit event names.

    An event recorded before a package was finalized names the snapshot of
    the working copy it kept, under ``working-annotations/.pre-finalize/``,
    and that snapshot declares its writer in its ``working.yaml``. The
    snapshot is looked for under this working folder by the part of the
    recorded location below ``working-annotations``, so a working folder
    that was moved is told as well; a snapshot that is gone is answered by
    the working copy of the same image. An event of another kind names a
    sample only and names neither application.
    """
    for event in _mappings_in(root / _AUDIT_EVENTS_NAME):
        parts = _stripped_string_value(event, "snapshot_path").replace("\\", "/").split("/")
        if "working-annotations" not in parts:
            yield None
            continue
        below = parts[parts.index("working-annotations") + 1 :]
        writer = _writer(
            _SCHEMA, _head(root.joinpath("working-annotations", *below, "working.yaml"))
        )
        if writer is None and len(below) >= 2 and below[0] == ".pre-finalize":
            writer = _store_writer(root, below[1])
        yield writer


def _recent_folder_writers(root: Path) -> Iterator[str | None]:
    """Who wrote the record folder each lately opened folder was given here."""
    for entry in _mappings_in(root / _RECENT_FOLDERS_NAME, "folders"):
        name = Path(_stripped_string_value(entry, "store_dir").replace("\\", "/")).name
        yield _folder_record_writer(root / "cohorts" / name) if name else None


_ROOT_RECORD_SURVEYS = (
    (_RUN_LIST_NAME, _run_list_writers),
    (_FINALIZATION_LEDGER_NAME, _finalization_ledger_writers),
    (_AUDIT_EVENTS_NAME, _audit_event_writers),
    (_RECENT_FOLDERS_NAME, _recent_folder_writers),
)


def _record_is_ciliamls(writers: Iterator[str | None]) -> bool:
    """CiliaML's when an entry is about something CiliaML wrote and none about this version's."""
    ciliaml_seen = False
    for writer in writers:
        if writer == "ciliascope":
            return False
        ciliaml_seen = ciliaml_seen or writer == "ciliaml"
    return ciliaml_seen


def is_ciliaml_root_record(root: str | Path, name: str) -> bool:
    """Whether the root record ``name`` of the working folder ``root`` is CiliaML's.

    Parameters
    ----------
    root : str | Path
        The working folder.
    name : str
        File name of one of the four root records named under
        :func:`root_record_written_by_ciliaml`.

    Returns
    -------
    bool
        The answer of the rule in :func:`root_record_written_by_ciliaml` for
        that record; False for any other name.
    """
    root = Path(root)
    for record_name, writers in _ROOT_RECORD_SURVEYS:
        if record_name == name:
            return _record_is_ciliamls(writers(root))
    return False


def is_ciliaml_working_copy(snapshot_dir: str | Path) -> bool:
    """Whether the working copy at ``snapshot_dir`` declares CiliaML's schema.

    Parameters
    ----------
    snapshot_dir : str | Path
        Folder of the working copy, holding its ``working.yaml``.

    Returns
    -------
    bool
        :func:`declares_ciliaml_schema` of the manifest's first 4 kB; False
        when ``working.yaml`` cannot be read. A caller that must tell an
        unreadable manifest apart reads it and asks
        :func:`declares_ciliaml_schema` itself.
    """
    return declares_ciliaml_schema(_head(Path(snapshot_dir) / "working.yaml"))


def declares_ciliaml_schema(head: bytes) -> bool:
    """Whether the start of a working copy's ``working.yaml`` declares CiliaML's schema.

    Parameters
    ----------
    head : bytes
        The manifest's first 4 kB.

    Returns
    -------
    bool
        True when a line starting ``schema: ciliaml-`` is found. The schema
        is told by a top-level ``schema:`` line, so a nested key that merely
        contains the words is not taken for it.
    """
    return _writer(_SCHEMA, head) == "ciliaml"


def root_record_written_by_ciliaml(root: str | Path) -> Path | None:
    """The first root record of the working folder ``root`` that CiliaML wrote, or ``None``.

    Parameters
    ----------
    root : str | Path
        The working folder.

    Returns
    -------
    Path or None
        The path of the first of the four root records, in the order
        ``measurement-runs-ledger.yaml``, ``finalization-ledger.yaml``,
        ``audit-events.yaml``, ``recent-folders.yaml``, that is CiliaML's;
        ``None`` when none is.

    Notes
    -----
    The four root records (the list of measured runs, the ledger of
    finalized packages, its audit log and the list of folders opened lately)
    carry no name of their writer. Each is told by what its entries are
    about: the run a list entry registers, the package an entry in the
    ledger finalized, the snapshot an audit event kept, the record folder a
    lately opened folder was given. A record is CiliaML's when at least one
    entry is about something CiliaML wrote and none is about something this
    version wrote: once this version has added an entry, the record is this
    version's. An entry about something that is gone, or that names neither
    application, counts for neither side, so a record of such entries alone
    is not CiliaML's. The reading of a record stops at its first entry of
    this version.
    """
    root = Path(root)
    for name, writers in _ROOT_RECORD_SURVEYS:
        if _record_is_ciliamls(writers(root)):
            return root / name
    return None


def is_unconverted_ciliaml_workspace(root: str | Path) -> bool:
    """Whether ``root`` is a working folder CiliaML wrote, which is not opened.

    Parameters
    ----------
    root : str | Path
        The working folder.

    Returns
    -------
    bool
        False for a folder that holds a completed conversion record, and for
        one that does not exist or cannot be read. Otherwise the answer of
        the two questions in the notes.

    Notes
    -----
    First, of the records a working folder keeps at its root
    (:func:`root_record_written_by_ciliaml`). Ordinary use rewrites them:
    opening any folder rewrites the list of folders opened lately, measuring
    one the list of runs, finalizing a package the ledger and its audit log.
    A working folder in which one of them is CiliaML's cannot be used
    without writing into it, so it is CiliaML's as a whole, whatever items
    in the current form it also holds.

    Second, when the root records are absent or this version's, of the
    items in it, every entry of each of these places: the ownership record
    of each working copy (``working-annotations/<store>/ownership.yaml``),
    each older working copy (``working-annotations/current/source-*/working.yaml``),
    the saved comparisons (``compare-projects/*-compare.yaml``, by name), each
    saved package (``packages/<slide>/<sample>``, and ``<slide>/<sample>`` for
    a ``root`` that is itself the packages folder of a working folder), the
    measurement records under ``measurements/``, in each folder under
    ``cohorts/`` or ``batch-runs/`` its ``measurement_run.yaml`` and the
    package of each of its images, and in each folder under ``studies/`` the
    record of each measurement and each package. True when at least one of
    them is in CiliaML's form and none is in the current form, whichever
    sorts first. A folder that holds both forms there is a CiliaSCOPE working
    folder into which something CiliaML wrote was copied: it is not refused
    as a whole, and each CiliaML item in it is refused, or left out, by the
    reader or writer that meets it.

    Cost: the four root records are parsed, and the entries of each are
    looked up until the first one of this version: a working copy's record
    is read to 4 kB (one read), a package's manifest and store metadata and
    a run record whole (three reads and one), and an entry whose run folder
    is gone through the record folder of its experiment, which asks up to
    ``_ENTRIES_LOOKED_AT`` of its images (:func:`holds_ciliaml_measurement`).
    Among the items, the first record in the current form ends the reading,
    so a working folder of this version costs a few reads; a folder that is
    CiliaML's throughout is read to its last record: one read for each
    working copy and measurement run, three for each package, a measured
    image's included, and none for a saved comparison.
    """
    root = Path(root)
    if _was_converted(root):
        return False
    if root_record_written_by_ciliaml(root) is not None:
        return True
    ciliaml_seen = False
    for writer in _writers_found(root):
        if writer == "ciliascope":
            return False
        ciliaml_seen = ciliaml_seen or writer == "ciliaml"
    return ciliaml_seen


def refuse_writing_into_ciliaml_workspace(root: str | Path) -> None:
    """Refuse to write under a working folder that is CiliaML's as a whole.

    Called, before anything is computed for the write, by every command
    that takes a working folder and writes under it: the registration of a
    run made by ``batch run`` or ``batch measure`` (the folder named by
    ``CILIASCOPE_WORKSPACE_ROOT``, or the default one) and
    ``export-annotated-data`` (the folder given, or the current one); and by
    the functions that write under a working folder or a root record of one
    they are handed (registering or withdrawing a run, moving a run to the
    trash and restoring it, finalizing and unfinalizing a package,
    exporting, noting a folder as opened). Any other folder passes. The dock
    asks the same question when it starts and keeps its pages that write
    disabled.

    Parameters
    ----------
    root : str | Path
        The working folder.

    Raises
    ------
    CiliaMLWriteRefused
        When :func:`is_unconverted_ciliaml_workspace` says so.
    """
    root = Path(root)
    if is_unconverted_ciliaml_workspace(root):
        raise CiliaMLWriteRefused(
            f"{CILIAML_WORKSPACE_REFUSAL} Nothing in it was changed ({root}). "
            "Use another workspace folder.",
            root,
        )


__all__ = [
    "CILIAML_RECORD_REFUSAL",
    "CILIAML_WORKSPACE_REFUSAL",
    "CiliaMLWriteRefused",
    "CILIAML_PACKAGE_REFUSAL",
    "holds_ciliaml_measurement",
    "inside_converted_workspace",
    "is_ciliaml_folder_record",
    "is_ciliaml_measurement_run",
    "is_ciliaml_package",
    "is_ciliaml_root_record",
    "is_ciliaml_working_copy",
    "declares_ciliaml_schema",
    "is_unconverted_ciliaml_workspace",
    "package_bytes_written_by_ciliaml",
    "package_carries_ciliaml_identity",
    "refuse_writing_into_ciliaml_folder_record",
    "refuse_writing_into_ciliaml_measurement",
    "refuse_writing_into_ciliaml_package",
    "refuse_writing_into_ciliaml_workspace",
    "refuse_writing_inside_ciliaml_measurement",
    "root_record_written_by_ciliaml",
]
