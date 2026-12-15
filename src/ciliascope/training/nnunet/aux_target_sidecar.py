"""Per-case source records for the multi-head network's auxiliary targets.

The nnU-Net export writes the image and a binary segmentation label. The
auxiliary heads need more per case: the cilium and nucleus instance masks, the
parent links, and the basal-body coordinates, whether a person or a model wrote
them; each record keeps the source that says which. The sidecar is
self-contained inside the nnU-Net dataset directory (an ``auxTr`` folder beside
``imagesTr``/``labelsTr``, and ``auxTs`` for the held-out images), so the
exported dataset travels without depending on the source packages being
present at training time. Its layout is in :func:`write_aux_target_sidecar`.

Notes
-----
Rather than pre-render the target planes (which would fix the augmentation
frame at export time and forbid the in-frame re-derivation), the sidecar
carries the *source records*, and the multi-head dataloader re-derives the
actual target planes at load time in the augmented frame.

The masks are written at native resolution; the trainer moves them onto
nnU-Net's preprocessed geometry once per run
(:mod:`ciliascope.training.nnunet.aux_source_store`), so they stay aligned with
the resampled image the network sees.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import zarr

from ciliascope.hashing import package_tree_records_sha256, sha256_of_file
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.sample_package import BasalBodyAnnotation, ParentLink
from ciliascope.training.release.package_bundle import sample_package_instance_sources

#: nnU-Net's test-set folders, reused for the fold's held-out images.
HELD_OUT_IMAGES_DIRNAME = "imagesTs"
HELD_OUT_LABELS_DIRNAME = "labelsTs"
#: The auxiliary sidecars for the held-out images, beside ``auxTr``.
HELD_OUT_AUX_SIDECAR_DIRNAME = "auxTs"

#: The folder, beside imagesTr/labelsTr, that holds the auxiliary sidecars.
AUX_SIDECAR_DIRNAME = "auxTr"


@dataclass(frozen=True)
class AuxTargetSources:
    """The per-case source records the multi-head dataloader re-derives from.

    Attributes
    ----------
    sample_id : str
        The package's sample id, the label a person reads.
    pixel_size_um : float
        The native pixel size in micrometres.
    cilium_instances : np.ndarray
        Native-grid cilium instance labels (int32 as written and read here).
    nucleus_instances : np.ndarray
        Native-grid nucleus instance labels (int32 as written and read here).
    parent_links : tuple[ParentLink, ...]
        The package's cilium-to-nucleus links.
    basal_records : tuple[BasalBodyAnnotation, ...]
        The package's basal-body records, each with its source.
    """

    sample_id: str
    pixel_size_um: float
    cilium_instances: np.ndarray
    nucleus_instances: np.ndarray
    parent_links: tuple[ParentLink, ...]
    basal_records: tuple[BasalBodyAnnotation, ...]


def aux_target_sources_from_package(
    package_dir: str | Path,
    *,
    pixel_size_um: float,
) -> AuxTargetSources:
    """Read one package's auxiliary source records via the canonical bundle reader.

    Parameters
    ----------
    package_dir : str | Path
        The sample package.
    pixel_size_um : float
        The package's pixel size in micrometres, recorded as given.

    Returns
    -------
    AuxTargetSources
        The masks cast to contiguous int32, and the package's links and
        basal-body records.

    Raises
    ------
    ValueError
        If the package's cilium mask is binary rather than the instance schema
        (raised by ``sample_package_instance_sources``).

    Notes
    -----
    ``sample_package_instance_sources`` returns the masks and records of
    ``sample_package_to_bundle`` without its image, read by the same rules,
    so the masks are exactly the ones the target math was validated against:
    the instance-schema requirement and the all-zero nucleus field for a
    package with no nucleus companion. No image plane is read: the image
    travels through the ordinary nnU-Net export, so the sources do not depend
    on which stains the package binds, and there is no second projection
    convention to diverge.
    """
    cilium_instances, nucleus_instances, parent_links, sample_id, basal_records = (
        sample_package_instance_sources(package_dir)
    )
    return AuxTargetSources(
        sample_id=str(sample_id),
        pixel_size_um=float(pixel_size_um),
        cilium_instances=np.ascontiguousarray(np.asarray(cilium_instances).astype(np.int32)),
        nucleus_instances=np.ascontiguousarray(np.asarray(nucleus_instances).astype(np.int32)),
        parent_links=tuple(parent_links),
        basal_records=tuple(basal_records),
    )


def write_aux_target_sidecar(
    sources: AuxTargetSources, aux_dir: str | Path, *, case_id: str | None = None
) -> Path:
    """Write one case's instance masks (zarr) and source records (YAML).

    Replaces any existing store and YAML of the same case.

    Parameters
    ----------
    sources : AuxTargetSources
        The case's records.
    aux_dir : str | Path
        The sidecar folder (``auxTr`` or ``auxTs``); created if absent.
    case_id : str | None
        The name of the case's files; ``None`` uses ``sources.sample_id``,
        as frozen datasets name their cases by sample label.

    Returns
    -------
    Path
        The case's zarr store, ``<aux_dir>/<case_id>.zarr``.

    Notes
    -----
    Layout per case:

    - ``<case_id>.zarr``: a group with arrays ``cilium_instances`` and
      ``nucleus_instances`` at native resolution.
    - ``<case_id>.yaml``: ``sample_id`` (the human sample label, kept whatever
      the case id), ``pixel_size_um``, ``parent_links`` and
      ``basal_body_annotations``, each a list of the dataclass fields. The
      links and records are plain frozen dataclasses of scalars, round-tripped
      through YAML.
    """
    aux_dir = Path(aux_dir)
    aux_dir.mkdir(parents=True, exist_ok=True)
    case_id = sources.sample_id if case_id is None else case_id

    store_path = aux_dir / f"{case_id}.zarr"
    root = zarr.open_group(str(store_path), mode="w")
    root.create_array("cilium_instances", data=sources.cilium_instances)
    root.create_array("nucleus_instances", data=sources.nucleus_instances)

    records = {
        "sample_id": sources.sample_id,
        "pixel_size_um": float(sources.pixel_size_um),
        "parent_links": [asdict(link) for link in sources.parent_links],
        "basal_body_annotations": [asdict(record) for record in sources.basal_records],
    }
    write_yaml(aux_dir / f"{case_id}.yaml", records)
    return store_path


def aux_target_sidecar_sha256(aux_dir: str | Path, case_id: str) -> str:
    """Digest of one case's sidecar: every file of its zarr store and its YAML records.

    Parameters
    ----------
    aux_dir : str | Path
        The sidecar folder.
    case_id : str
        The case's file name stem.

    Returns
    -------
    str
        ``package_tree_records_sha256`` over each file's path relative to
        ``aux_dir``, its size and the SHA-256 of its bytes, so the digest
        changes with any edit to the masks or the records the multi-head
        dataloader reads.

    Raises
    ------
    FileNotFoundError
        If the case's zarr directory or YAML file is absent.
    """
    aux_dir = Path(aux_dir)
    store = aux_dir / f"{case_id}.zarr"
    records = aux_dir / f"{case_id}.yaml"
    if not store.is_dir() or not records.is_file():
        raise FileNotFoundError(f"no auxiliary sidecar for {case_id!r} under {aux_dir}")
    files = [records, *(path for path in store.rglob("*") if path.is_file())]
    return package_tree_records_sha256(
        (path.relative_to(aux_dir).as_posix(), path.stat().st_size, sha256_of_file(path))
        for path in files
    )


def read_aux_target_sidecar(aux_dir: str | Path, case_id: str) -> AuxTargetSources:
    """Read one case's auxiliary source records back into an ``AuxTargetSources``.

    Parameters
    ----------
    aux_dir : str | Path
        The sidecar folder.
    case_id : str
        The case's file name stem, as the export named it.

    Returns
    -------
    AuxTargetSources
        Masks cast to int32; ``sample_id`` is the one the records keep, the
        label a person reads. Absent ``parent_links`` or
        ``basal_body_annotations`` read as empty.

    Raises
    ------
    KeyError
        If the YAML lacks ``sample_id`` or ``pixel_size_um``. An absent store,
        mask array or YAML file raises whatever zarr and the YAML reader raise.
    """
    aux_dir = Path(aux_dir)
    root = zarr.open_group(str(aux_dir / f"{case_id}.zarr"), mode="r")
    cilium_instances = np.asarray(root["cilium_instances"][...]).astype(np.int32)
    nucleus_instances = np.asarray(root["nucleus_instances"][...]).astype(np.int32)

    records = read_yaml(aux_dir / f"{case_id}.yaml")
    parent_links = tuple(
        ParentLink(**record) for record in records.get("parent_links", [])
    )
    basal_records = tuple(
        BasalBodyAnnotation(**record)
        for record in records.get("basal_body_annotations", [])
    )
    return AuxTargetSources(
        sample_id=str(records["sample_id"]),
        pixel_size_um=float(records["pixel_size_um"]),
        cilium_instances=cilium_instances,
        nucleus_instances=nucleus_instances,
        parent_links=parent_links,
        basal_records=basal_records,
    )
