"""Per-case auxiliary sources on nnU-Net's preprocessed grid, written once per run.

The multi-head dataloader crops instance masks and base evidence points that lie
on the case's preprocessed grid. Moving a sidecar's native masks onto that grid
(:func:`preprocessed_aux_sources`) reads the whole sidecar and, for a case whose
spacing differs from the target, resamples both label maps over the whole
field; done inside the loader, every augmentation worker would pay that cost on
every case it had not recently seen. :func:`ensure_aux_source_store` does it
once, in the trainer's main process before any worker starts, and writes the
result beside the preprocessed case files, so a loader crops a patch straight
from disk. The store's layout, keys and immutability rules are in its ``Notes``.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import yaml
import zarr

from ciliascope.hashing import text_lf_bytes
from ciliascope.io.atomic import temporary_sibling
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.training.nnunet.aux_case_resampling import preprocessed_aux_sources
from ciliascope.training.nnunet.aux_target_sidecar import (
    aux_target_sidecar_sha256,
    read_aux_target_sidecar,
)
from ciliascope.training.objectives.base_orientation_target import BaseEvidencePoint

#: The store's directory name inside nnU-Net's configuration folder.
AUX_SOURCE_STORE_DIRNAME = "ciliascope_aux_sources"

#: Incremented when the layout or meaning of an entry changes in a way the module
#: sources alone would not show.
STORE_FORMAT_VERSION = 1

#: The modules whose code decides an entry's contents: the resampling of the
#: masks and the mapping of the base points onto the grid, the derivation of base
#: points from basal-body records and parent links and the source names they
#: carry, the reading of the sidecar, and the writing of the entry itself.
PRODUCER_MODULES: tuple[str, ...] = (
    "ciliascope.training.nnunet.aux_source_store",
    "ciliascope.training.nnunet.aux_case_resampling",
    "ciliascope.training.nnunet.aux_target_sidecar",
    "ciliascope.data.model_grid_geometry",
    "ciliascope.contracts.base_target_representation",
)

#: A build directory older than this is taken to belong to a killed build.
BUILD_DIRECTORY_MAX_AGE_SECONDS = 24 * 60 * 60

_RECORD_NAME = "record.yaml"
_INSTANCES_NAME = "instances.zarr"
_CILIUM = "cilium_instances"
_NUCLEUS = "nucleus_instances"
_KEY_HEX_CHARS = 32
_BUILD_KIND = "building"
# The name temporary_sibling gives a build of the entry ``<key>``.
_BUILD_DIR_PATTERN = re.compile(
    rf"^\.[0-9a-f]{{{_KEY_HEX_CHARS}}}\.{_BUILD_KIND}-\d+-[0-9a-f]{{32}}$"
)


class AuxSourceStoreNotWritable(PermissionError):
    """The configuration folder cannot hold the auxiliary-source store."""


@dataclass(frozen=True)
class AuxSourceRecord:
    """One case's base evidence and grid pixel size, as the store holds them.

    Attributes
    ----------
    base_points : tuple[BaseEvidencePoint, ...]
        Base evidence points in the preprocessed frame, before augmentation.
    pixel_size_um : float
        The preprocessed grid's pixel size in micrometres.
    spatial_shape : tuple[int, int]
        The ``(Y', X')`` shape of the case's instance maps, the preprocessed
        in-plane shape.
    """

    base_points: tuple[BaseEvidencePoint, ...]
    pixel_size_um: float
    spatial_shape: tuple[int, int]


@dataclass(frozen=True)
class AuxSourceEntries:
    """The entry each case of a run reads, and the cases this call built.

    Attributes
    ----------
    paths : dict[str, Path]
        Case id to its entry directory; the loaders take it as is.
    built : tuple[str, ...]
        The cases whose entry this call placed, in resolution order.
    """

    paths: dict[str, Path]
    built: tuple[str, ...]


def aux_source_store_dir(preprocessed_dataset_folder: str | Path) -> Path:
    """Where a configuration's auxiliary-source store lives.

    Parameters
    ----------
    preprocessed_dataset_folder : str | Path
        nnU-Net's preprocessed configuration folder.

    Returns
    -------
    Path
        ``<preprocessed_dataset_folder>/ciliascope_aux_sources``.
    """
    return Path(preprocessed_dataset_folder) / AUX_SOURCE_STORE_DIRNAME


def producer_sha256() -> str:
    """SHA-256 over the code and versions that decide an entry's contents.

    Returns
    -------
    str
        Hex digest.

    Raises
    ------
    importlib.metadata.PackageNotFoundError
        If ``nnunetv2`` is not installed.

    Notes
    -----
    Folds, in order, the store format version, the installed ``nnunetv2``
    version (whose resampler moves the masks) and the source of every module in
    :data:`PRODUCER_MODULES`, each as ``label NUL length NUL payload``, with
    line endings normalised so a Windows and a Linux checkout of one commit
    agree.
    """
    digest = hashlib.sha256()

    def fold(label: str, payload: bytes) -> None:
        digest.update(f"{label}\0{len(payload)}\0".encode("utf-8"))
        digest.update(payload)

    fold("store_format_version", str(STORE_FORMAT_VERSION).encode("utf-8"))
    fold("nnunetv2", importlib.metadata.version("nnunetv2").encode("utf-8"))
    for name in PRODUCER_MODULES:
        module = importlib.import_module(name)
        fold(name, text_lf_bytes(module.__file__))
    return digest.hexdigest()


def entry_key(*, sidecar_sha256: str, grid: Mapping[str, object], producer: str) -> str:
    """The directory name of the entry made from these inputs.

    Parameters
    ----------
    sidecar_sha256 : str
        :func:`aux_target_sidecar_sha256` of the case.
    grid : Mapping[str, object]
        :func:`grid_parameters` of the case.
    producer : str
        :func:`producer_sha256`.

    Returns
    -------
    str
        The first 32 hex characters of the SHA-256 of a sorted-key block YAML
        dump of the three inputs.
    """
    identity = yaml.safe_dump(
        {
            "aux_target_sidecar_sha256": sidecar_sha256,
            "grid": dict(grid),
            "producer_sha256": producer,
        },
        default_flow_style=False,
        sort_keys=True,
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:_KEY_HEX_CHARS]


def _resampler_description(resampling_fn_seg: Callable[..., np.ndarray] | None) -> str:
    """A stable text naming the segmentation resampler and its bound arguments."""
    if resampling_fn_seg is None:
        return "none"
    if isinstance(resampling_fn_seg, partial):
        func = resampling_fn_seg.func
        name = f"{getattr(func, '__module__', '')}.{getattr(func, '__qualname__', repr(func))}"
        args = ", ".join(repr(a) for a in resampling_fn_seg.args)
        keywords = ", ".join(
            f"{key}={value!r}" for key, value in sorted(resampling_fn_seg.keywords.items())
        )
        return f"{name}({args}; {keywords})"
    return f"{getattr(resampling_fn_seg, '__module__', '')}.{getattr(resampling_fn_seg, '__qualname__', repr(resampling_fn_seg))}"


def grid_parameters(
    *,
    properties: Mapping[str, object],
    transpose_forward: Sequence[int],
    target_spacing: Sequence[float],
    target_spatial_shape: Sequence[int],
    resampling_fn_seg: Callable[..., np.ndarray] | None,
    include_predicted_basal_bodies: bool = True,
) -> dict[str, object]:
    """Every input besides the sidecar that decides a case's entry, as plain YAML values.

    Parameters
    ----------
    properties : Mapping[str, object]
        nnU-Net's preprocessing properties of the case; ``spacing``,
        ``bbox_used_for_cropping`` and
        ``shape_after_cropping_and_before_resampling`` are read.
    transpose_forward : Sequence[int]
        The plan's forward transpose.
    target_spacing : Sequence[float]
        The configuration's target spacing.
    target_spatial_shape : Sequence[int]
        The case's preprocessed spatial shape.
    resampling_fn_seg : Callable[..., np.ndarray] | None
        The label resampler, recorded by module, qualified name and, for a
        ``functools.partial``, its bound arguments; ``"none"`` for ``None``.
    include_predicted_basal_bodies : bool
        Whether model-predicted basal-body points become base points.

    Returns
    -------
    dict[str, object]
        Keys ``transpose_forward``, ``target_spacing``,
        ``target_spatial_shape``, ``source_spacing``,
        ``bbox_used_for_cropping``,
        ``shape_after_cropping_and_before_resampling``, ``resampling_fn_seg``
        and ``include_predicted_basal_bodies``.

    Raises
    ------
    KeyError
        If ``properties`` lacks one of the keys read.
    """
    params: dict[str, object] = {
        "transpose_forward": [int(a) for a in transpose_forward],
        "target_spacing": [float(v) for v in target_spacing],
        "target_spatial_shape": [int(v) for v in target_spatial_shape],
        "source_spacing": [float(v) for v in properties["spacing"]],
        "bbox_used_for_cropping": [
            [int(lower), int(upper)] for lower, upper in properties["bbox_used_for_cropping"]
        ],
        "shape_after_cropping_and_before_resampling": [
            int(v) for v in properties["shape_after_cropping_and_before_resampling"]
        ],
        "resampling_fn_seg": _resampler_description(resampling_fn_seg),
        "include_predicted_basal_bodies": bool(include_predicted_basal_bodies),
    }
    return params


def _chunks(shape: tuple[int, int], chunk_shape: Sequence[int]) -> tuple[int, int]:
    return tuple(max(1, min(int(c), int(s))) for c, s in zip(chunk_shape, shape))


def _write_entry(
    directory: Path,
    *,
    case_id: str,
    sidecar_sha256: str,
    grid: Mapping[str, object],
    producer: str,
    sources,
    chunk_shape: Sequence[int],
) -> None:
    directory.mkdir(parents=True)
    root = zarr.open_group(str(directory / _INSTANCES_NAME), mode="w")
    for name, array in ((_CILIUM, sources.cilium_instances), (_NUCLEUS, sources.nucleus_instances)):
        array = np.ascontiguousarray(np.asarray(array, dtype=np.int32))
        root.create_array(name, data=array, chunks=_chunks(array.shape, chunk_shape))
    write_yaml(
        directory / _RECORD_NAME,
        {
            "case_id": str(case_id),
            "aux_target_sidecar_sha256": sidecar_sha256,
            "grid": dict(grid),
            "producer_sha256": producer,
            "spatial_shape": [int(v) for v in sources.cilium_instances.shape],
            # Python's float repr, which the YAML writer uses, reads back to the
            # same double, so the points the loader reads are the ones computed.
            "pixel_size_um": float(sources.pixel_size_um),
            "base_points": [
                {
                    "cilium_id": int(point.cilium_id),
                    "row_px": float(point.row_px),
                    "col_px": float(point.col_px),
                    "source": str(point.source),
                }
                for point in sources.base_points
            ],
        },
    )


def _check_entry(
    entry: Path, *, sidecar_sha256: str, grid: Mapping[str, object], producer: str
) -> None:
    """Raise unless ``entry`` is whole and records the inputs its key was made from.

    A key directory appears only by the rename of a finished build, so anything
    else was made or altered outside this module. It is reported, never
    repaired, because another job may be reading it.
    """
    record_path = entry / _RECORD_NAME
    if not record_path.is_file() or not (entry / _INSTANCES_NAME).is_dir():
        raise RuntimeError(
            f"the auxiliary-source entry {entry} lacks its {_RECORD_NAME} or "
            f"{_INSTANCES_NAME}; entries are placed whole, so it was altered outside "
            "the store and must be removed by hand once no job reads it"
        )
    record = read_yaml(record_path)
    recorded = (
        record.get("aux_target_sidecar_sha256"),
        record.get("grid"),
        record.get("producer_sha256"),
    )
    if recorded != (sidecar_sha256, dict(grid), producer):
        raise RuntimeError(
            f"the auxiliary-source entry {entry} records inputs other than those its "
            "key was made from; remove it by hand once no job reads it"
        )


def _place_entry(built: Path, entry: Path) -> bool:
    """Rename ``built`` onto ``entry`` if no entry is there; True if ours was placed.

    When another builder placed the same key first, the rename fails (a
    directory is never renamed onto an existing, non-empty one) and ours is left
    for the caller to discard. A failure with no entry in place is raised.
    """
    if entry.is_dir():
        return False
    try:
        os.rename(built, entry)
    except OSError:
        if entry.is_dir():
            return False
        raise
    return True


def _sweep_abandoned_builds(store_dir: Path, *, now: float) -> None:
    """Remove this module's build directories last written over a day ago."""
    for case_dir in store_dir.iterdir():
        if not case_dir.is_dir():
            continue
        for child in case_dir.iterdir():
            if not _BUILD_DIR_PATTERN.match(child.name):
                continue
            try:
                age = now - child.stat().st_mtime
            except OSError:
                continue
            if age > BUILD_DIRECTORY_MAX_AGE_SECONDS:
                shutil.rmtree(child, ignore_errors=True)


def _require_writable(store_dir: Path) -> None:
    """Create the store directory and prove a file can be written in it."""
    try:
        store_dir.mkdir(parents=True, exist_ok=True)
        probe = temporary_sibling(store_dir / "write-probe", kind="probe")
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as error:
        raise AuxSourceStoreNotWritable(
            f"cannot write the auxiliary-source store {store_dir} ({error}). The "
            "auxiliary-head trainers write each case's instance masks and base "
            "points, moved onto the preprocessed grid, into this store before their "
            f"loaders start, so the configuration folder {store_dir.parent} must be "
            "writable by the training job"
        ) from error


def ensure_aux_source_store(
    store_dir: str | Path,
    *,
    sidecar_dir: str | Path,
    dataset,
    case_ids: Iterable[str],
    transpose_forward: Sequence[int],
    target_spacing: Sequence[float],
    resampling_fn_seg: Callable[..., np.ndarray] | None,
    chunk_shape: Sequence[int],
    include_predicted_basal_bodies: bool = True,
) -> AuxSourceEntries:
    """Resolve every case's entry, building those not yet in the store.

    Build directories over a day old (:data:`BUILD_DIRECTORY_MAX_AGE_SECONDS`)
    are deleted first. Existing entries are never replaced or removed. Draws
    nothing from any random generator.

    Parameters
    ----------
    store_dir : str | Path
        The store directory (:func:`aux_source_store_dir`); created if absent.
    sidecar_dir : str | Path
        The ``auxTr`` folder holding each case's sidecar.
    dataset
        nnU-Net's preprocessed dataset (anything with ``load_case``); each
        case's preprocessed shape and properties come from it.
    case_ids : Iterable[str]
        The cases to resolve.
    transpose_forward : Sequence[int]
        The plan's forward transpose.
    target_spacing : Sequence[float]
        The configuration's target spacing.
    resampling_fn_seg : Callable[..., np.ndarray] | None
        The configuration's label resampler.
    chunk_shape : Sequence[int]
        Zarr chunk shape for the maps, about the training patch size; each
        side is clipped to ``[1, map side]``.
    include_predicted_basal_bodies : bool
        Whether model-predicted basal-body points become base points; part of
        the key.

    Returns
    -------
    AuxSourceEntries
        Each case's entry directory, and the cases whose entry this call
        placed.

    Raises
    ------
    AuxSourceStoreNotWritable
        If the store directory cannot be created or written.
    FileNotFoundError
        If a case has no sidecar.
    RuntimeError
        If an entry lacks its record or maps, or records inputs other than
        those its key was made from; such an entry is reported, never repaired,
        because another job may be reading it.

    Notes
    -----
    An entry is named by what it was made from. Its key is the first 32 hex
    characters of a SHA-256 over a sorted-key YAML dump of three things: the
    digest of the case's sidecar (:func:`aux_target_sidecar_sha256`), the grid
    parameters (:func:`grid_parameters`: plan transpose, target spacing,
    preprocessed shape, the case's spacing, crop box and cropped shape, the
    segmentation resampler and whether predicted basal bodies are included),
    and the producer digest (:func:`producer_sha256`). Each entry is a
    directory ``<store>/<case_id>/<key>/`` holding

    * ``instances.zarr``: the ``cilium_instances`` and ``nucleus_instances``
      int32 ``(Y', X')`` maps exactly as :func:`preprocessed_aux_sources`
      returns them, chunked at about the training patch size so a crop reads a
      few chunks;
    * ``record.yaml``: ``case_id``, the three inputs of the key, the map's
      ``spatial_shape``, the grid's ``pixel_size_um`` and the ``base_points``
      (``cilium_id``, ``row_px``, ``col_px``, ``source``; in the preprocessed
      frame, before any augmentation), written so every float reads back to
      the same double.

    Entries are immutable. A changed sidecar, grid or producer gives a new key
    and a new entry beside the old one; no entry is replaced or removed, so a
    job reading one entry is never disturbed by another job sharing the
    configuration folder. An entry is built in a hidden sibling directory and
    renamed onto its key only when the key is absent; a builder that loses that
    race discards its own copy and uses the winner's, which holds the same
    contents. A key directory therefore exists only whole, and every resolved
    entry, built or found, is checked against its key's inputs. A build killed
    before its rename leaves its hidden directory, which a later call removes
    once it is a day old (cluster nodes share the filesystem, so the builder's
    process id says nothing about whether it still runs).

    The trainer resolves every case's entry once and hands the loaders that
    mapping, so a loader and each of its augmentation workers read exactly the
    entries its run resolved, never a key resolved again later.

    The store directory lives inside nnU-Net's configuration folder, which must
    therefore be writable. nnU-Net lists its cases by file suffix and infers its
    dataset class from files only, so a subdirectory is invisible to both; the
    training runner's preprocessed-file digest leaves it out by name, because
    it is derived from files that digest already covers and from the sidecars,
    whose digests each entry records.
    """
    store_dir = Path(store_dir)
    _require_writable(store_dir)
    _sweep_abandoned_builds(store_dir, now=time.time())
    producer = producer_sha256()
    paths: dict[str, Path] = {}
    built_ids: list[str] = []
    for case_id in case_ids:
        case_id = str(case_id)
        sidecar_sha256 = aux_target_sidecar_sha256(sidecar_dir, case_id)
        data, _seg, _seg_prev, properties = dataset.load_case(case_id)
        target_spatial_shape = tuple(int(v) for v in data.shape[1:])
        grid = grid_parameters(
            properties=properties,
            transpose_forward=transpose_forward,
            target_spacing=target_spacing,
            target_spatial_shape=target_spatial_shape,
            resampling_fn_seg=resampling_fn_seg,
            include_predicted_basal_bodies=include_predicted_basal_bodies,
        )
        entry = store_dir / case_id / entry_key(
            sidecar_sha256=sidecar_sha256, grid=grid, producer=producer
        )
        if not entry.is_dir():
            raw = read_aux_target_sidecar(sidecar_dir, case_id)
            sources = preprocessed_aux_sources(
                cilium_instances_native=raw.cilium_instances,
                nucleus_instances_native=raw.nucleus_instances,
                basal_records=raw.basal_records,
                parent_links=raw.parent_links,
                properties=properties,
                transpose_forward=transpose_forward,
                target_spatial_shape=target_spatial_shape,
                target_spacing=target_spacing,
                resampling_fn_seg=resampling_fn_seg,
                include_predicted_basal_bodies=include_predicted_basal_bodies,
            )
            entry.parent.mkdir(parents=True, exist_ok=True)
            built = temporary_sibling(entry, kind=_BUILD_KIND)
            try:
                _write_entry(
                    built,
                    case_id=case_id,
                    sidecar_sha256=sidecar_sha256,
                    grid=grid,
                    producer=producer,
                    sources=sources,
                    chunk_shape=chunk_shape,
                )
                if _place_entry(built, entry):
                    built_ids.append(case_id)
            finally:
                if built.exists():
                    shutil.rmtree(built, ignore_errors=True)
        _check_entry(entry, sidecar_sha256=sidecar_sha256, grid=grid, producer=producer)
        paths[case_id] = entry
    return AuxSourceEntries(paths=paths, built=tuple(built_ids))


def read_aux_source_record(entry: str | Path) -> AuxSourceRecord:
    """An entry's base points, pixel size and map shape.

    Parameters
    ----------
    entry : str | Path
        An entry directory.

    Returns
    -------
    AuxSourceRecord
        Read from the entry's ``record.yaml``; absent or null ``base_points``
        read as none.
    """
    record = read_yaml(Path(entry) / _RECORD_NAME)
    return AuxSourceRecord(
        base_points=tuple(
            BaseEvidencePoint(
                cilium_id=int(point["cilium_id"]),
                row_px=float(point["row_px"]),
                col_px=float(point["col_px"]),
                source=str(point["source"]),
            )
            for point in record.get("base_points") or ()
        ),
        pixel_size_um=float(record["pixel_size_um"]),
        spatial_shape=tuple(int(v) for v in record["spatial_shape"]),
    )


def open_aux_source_maps(entry: str | Path):
    """An entry's lazily read ``(cilium_instances, nucleus_instances)`` arrays.

    Parameters
    ----------
    entry : str | Path
        An entry directory.

    Returns
    -------
    tuple
        The two zarr arrays of ``instances.zarr``, opened read-only; slicing
        reads only the chunks touched.
    """
    root = zarr.open_group(str(Path(entry) / _INSTANCES_NAME), mode="r")
    return root[_CILIUM], root[_NUCLEUS]


def open_aux_cilium_map(entry: str | Path):
    """An entry's lazily read ``cilium_instances`` array without opening nuclei.

    Parameters
    ----------
    entry : str | Path
        An entry directory.

    Returns
    -------
    zarr.Array
        The ``cilium_instances`` array of ``instances.zarr``, opened read-only.
    """
    root = zarr.open_group(str(Path(entry) / _INSTANCES_NAME), mode="r")
    return root[_CILIUM]
