"""Write CiliaSCOPE sample packages as an nnU-Net v2 raw dataset folder.

:func:`export_split_to_nnunet_dataset` writes the cases a
``DatasetManifest`` + ``SplitManifest`` pair names, and optionally a fold's
held-out cases, under ``<output_root>/<dataset_id>/``;
:func:`export_held_out_cases_to_nnunet_dataset` writes a folder of test-set
cases only. Both refuse a dataset folder that already has content, and delete
the whole dataset folder when any case is refused. nnU-Net's own
``splits_final.json``, written by
:mod:`ciliascope.training.nnunet.training_runner`, decides which exported
cases each fold uses. The on-disk layout and the export policy are in the
Notes of :func:`export_split_to_nnunet_dataset`.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from ciliascope.contracts.channels import SampleChannels
from ciliascope.contracts.mask_schemas import get_mask_schema
from ciliascope.contracts.sample_catalog import (
    DatasetEntry,
    DatasetManifest,
)
from ciliascope.contracts.training_datasets import SplitManifest
from ciliascope.data.pixel_identity import selected_plane_sha256s
from ciliascope.data.validation import validate_class_index_labels
from ciliascope.hashing import sha256_of_file, sha256_of_text_file
from ciliascope.io.atomic import atomic_write_text
from ciliascope.io.formats.nnunet_derived_channels import (
    DERIVED_CHANNELS_RECORD_NAME,
    NNUNET_NO_NORM_CHANNEL_NAME,
    DerivedChannel,
    write_derived_channels_record,
)
from ciliascope.io.formats.nnunet_json import dump_nnunet_dataset_json
from ciliascope.io.yaml_files import read_yaml_document
from ciliascope.io.formats.nnunet_nifti import require_nibabel_available, write_singleton_z_nifti
from ciliascope.io.package.reader import (
    current_payload_fingerprint,
    load_sample_payload,
)
from ciliascope.knowledge.declared_markers import (
    DeclaredMarkers,
    local_declared_markers,
    package_declared_markers,
)
from ciliascope.knowledge.markers import (
    DERIVED_CHANNEL_CATEGORY,
    MarkerLibrary,
    is_channel_category_selector,
)
from ciliascope.datasets.live_manifest import require_entry_matches_live_package
from ciliascope.training.nnunet.aux_target_sidecar import (
    AUX_SIDECAR_DIRNAME,
    HELD_OUT_AUX_SIDECAR_DIRNAME,
    HELD_OUT_IMAGES_DIRNAME,
    HELD_OUT_LABELS_DIRNAME,
    aux_target_sidecar_sha256,
    aux_target_sources_from_package,
    write_aux_target_sidecar,
)
from ciliascope.io.formats.prior_planes import DerivedInputPlane, load_prior_raster
from ciliascope.training.objectives.target_masks import (
    CILIUM_INSTANCE_MASK_SCHEMA,
    semantic_class_index_training_mask,
)

DATASET_FILE_ENDING = ".nii.gz"
DATASET_READER = "NibabelIO"

_SUPPORTED_BINARY_SCHEMAS: dict[str, str] = {
    "cilium-instance": "cilium",
    "cilium-semantic-binary": "cilium",
    "nucleus-semantic-binary": "nucleus",
}


@dataclass(frozen=True)
class NnUnetCaseExport:
    """Per-case provenance for one exported nnU-Net case, training or held out.

    Attributes
    ----------
    sample_id : str
        The package's own sample id, kept for a reader.
    case_id : str
        The nnU-Net case identifier the case's files are named by: the name
        the dataset manifest gives the sample, its image key or its sample id
        (:meth:`~ciliascope.contracts.sample_catalog.DatasetManifest.sample_name`).
    source_mask_schema : str
        The sample-package mask schema the case was exported from. nnU-Net
        trains semantic segmentation, so cilium instance packages are
        converted to binary training targets at export; this field lets a
        reader tell "this case was already binary" from "instance information
        was discarded at export" without re-loading the source mask.
    image_paths : tuple[Path, ...]
        The written channel NIfTI files, in channel order, derived planes
        last.
    image_sha256s : tuple[str, ...]
        sha256 of each file in ``image_paths``.
    label_path : Path
        The written label NIfTI.
    label_sha256 : str
        sha256 of the label file.
    marker_ids : tuple[str, ...]
        The package markers exported as the case's channels, in channel
        order. Derived input planes are computed, not imaged, and are not
        listed.
    plane_sha256s : tuple[str, ...]
        Pixel digests of those planes as the package stores them (before any
        NIfTI conversion), which name the image in a trained model's lineage.
    aux_sidecar_sha256 : str | None
        Digest of the case's auxiliary-target sidecar (its instance-mask store
        and source records, which the multi-head dataloader reads during
        training); ``None`` for an export that writes no sidecars.
    """

    sample_id: str
    case_id: str
    source_mask_schema: str
    image_paths: tuple[Path, ...]
    image_sha256s: tuple[str, ...]
    label_path: Path
    label_sha256: str
    marker_ids: tuple[str, ...] = ()
    plane_sha256s: tuple[str, ...] = ()
    aux_sidecar_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "case_id": self.case_id,
            "source_mask_schema": self.source_mask_schema,
            "image_paths": [str(path) for path in self.image_paths],
            "image_sha256s": list(self.image_sha256s),
            "label_path": str(self.label_path),
            "label_sha256": self.label_sha256,
            "marker_ids": list(self.marker_ids),
            "plane_sha256s": list(self.plane_sha256s),
            "aux_sidecar_sha256": self.aux_sidecar_sha256,
        }


@dataclass(frozen=True)
class NnUnetDatasetExport:
    """Provenance for one nnU-Net v2 raw dataset written from CiliaSCOPE packages.

    Attributes
    ----------
    dataset_id : str
        Name of the dataset folder (``DatasetNNN_Name``).
    dataset_root : Path
        ``<output_root>/<dataset_id>``.
    dataset_json_path : Path
        The written ``dataset.json``.
    dataset_json_sha256 : str
        Text digest of ``dataset.json`` (CRLF and lone CR read as LF), so it
        does not depend on the platform that wrote the file.
    channel_names : tuple[str, ...]
        ``dataset.json``'s channel names in channel order: the package
        markers, then ``noNorm`` once per derived plane.
    foreground_class_name : str
        The single foreground class, ``cilium`` or ``nucleus``.
    pixel_size_um : float | None
        The one dataset spacing in µm/px when spacing is uniform; ``None``
        when each case keeps its own.
    cases : tuple[NnUnetCaseExport, ...]
        The training cases, in export order.
    case_pixel_sizes : tuple[float, ...]
        Each training case's package pixel size in µm/px, in the order of
        ``cases``; held-out cases are not listed.
    held_out_cases : tuple[NnUnetCaseExport, ...]
        The held-out images, written under nnU-Net's test-set folders so they
        never enter training, checkpoint selection or the dataset
        fingerprint, and the auxiliary panel can still be scored on them.
    derived_channels_path : Path | None
        The record of which derived plane each ``noNorm`` channel is;
        ``None`` for an export without derived planes, which writes no record.
    derived_channels_sha256 : str | None
        Text digest of that record, taken as for ``dataset.json``; ``None``
        when there is no record.
    """

    dataset_id: str
    dataset_root: Path
    dataset_json_path: Path
    dataset_json_sha256: str
    channel_names: tuple[str, ...]
    foreground_class_name: str
    pixel_size_um: float | None
    cases: tuple[NnUnetCaseExport, ...] = field(default_factory=tuple)
    case_pixel_sizes: tuple[float, ...] = ()
    held_out_cases: tuple[NnUnetCaseExport, ...] = ()
    derived_channels_path: Path | None = None
    derived_channels_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_root": str(self.dataset_root),
            "dataset_json_path": str(self.dataset_json_path),
            "dataset_json_sha256": self.dataset_json_sha256,
            "derived_channels_path": (
                None if self.derived_channels_path is None else str(self.derived_channels_path)
            ),
            "derived_channels_sha256": self.derived_channels_sha256,
            "channel_names": list(self.channel_names),
            "foreground_class_name": self.foreground_class_name,
            "pixel_size_um": self.pixel_size_um,
            "cases": [case.to_dict() for case in self.cases],
            "case_pixel_sizes": [float(size) for size in self.case_pixel_sizes],
            "held_out_cases": [case.to_dict() for case in self.held_out_cases],
        }

    def case_ids(self) -> tuple[str, ...]:
        """The training cases' ``case_id`` values, in export order."""
        return tuple(case.case_id for case in self.cases)

    def held_out_case_ids(self) -> tuple[str, ...]:
        """The held-out cases' ``case_id`` values, in export order."""
        return tuple(case.case_id for case in self.held_out_cases)


def export_split_to_nnunet_dataset(
    *,
    dataset_manifest: DatasetManifest,
    split_manifest: SplitManifest,
    output_root: str | Path,
    dataset_id: str,
    sample_ids: Iterable[str] | None = None,
    channel_marker_ids: tuple[str, ...] | None = None,
    require_uniform_spacing: bool = True,
    derived_input_planes: Sequence[DerivedInputPlane] = (),
    export_auxiliary_targets: bool = False,
    held_out_case_ids: Iterable[str] = (),
    num_workers: int = 1,
    channel_marker_ids_by_case: Mapping[str, tuple[str, ...]] | None = None,
) -> NnUnetDatasetExport:
    """Write one nnU-Net v2 raw dataset folder from CiliaSCOPE manifests.

    Creates ``<output_root>/<dataset_id>/`` with ``imagesTr``, ``labelsTr``
    and ``dataset.json``, plus the optional folders and records listed in
    Notes. A dataset folder that already exists with content is refused; if
    any case is refused while cases are being written, the whole dataset
    folder is deleted before the error is raised.

    Parameters
    ----------
    dataset_manifest : DatasetManifest
        The packages available to export. Every name below (split ids,
        ``sample_ids``, ``held_out_case_ids``, keys of
        ``channel_marker_ids_by_case``, and each case's file stem
        ``case_id``) is the name this manifest gives a sample
        (:meth:`~ciliascope.contracts.sample_catalog.DatasetManifest.sample_name`):
        its image key or its sample id. Two images that share a sample id
        therefore export as two cases.
    split_manifest : SplitManifest
        The split; its ``dataset_id`` must equal the dataset manifest's. Its
        assignments are read only when ``sample_ids`` is ``None``.
    output_root : str | Path
        Parent directory of the dataset folder; the directory that becomes
        ``$nnUNet_raw`` for the training run.
    dataset_id : str
        Name of the dataset folder. Must be non-empty, start with
        ``Dataset`` and contain ``_`` (nnU-Net's ``DatasetNNN_Name``).
    sample_ids : Iterable[str] | None
        The training cases to export, in this order; must not repeat a name.
        ``None`` exports the sorted union of every ``train_ids`` and
        ``val_ids`` across the split's assignments.
    channel_marker_ids : tuple[str, ...] | None
        ``None`` exports every channel each package carries, in the package's
        own channel order, and that order must then be the same in every
        case. A tuple exports only those markers, in the given order: each
        marker id, or a category selector such as ``centrosome``, is mapped
        to the package's channel plane by marker identity, independent of the
        package's channel ordering, and the selected planes are written as
        nnU-Net's ``_0000``, ``_0001``, ... channels. ``dataset.json``'s
        ``channel_names`` is then this tuple. The tuple must be non-empty and
        must not repeat a marker. A package that carries no channel, or more
        than one channel, for a requested marker is refused rather than
        skipped or zero-filled. One corpus can thereby yield datasets with
        different channel sets, such as ``(dapi, arl13b, pericentrin)`` and
        ``(dapi, arl13b)``.
    require_uniform_spacing : bool
        ``True`` (default): every case must share the first case's pixel size
        (``numpy.isclose`` with ``rtol=1e-6``, ``atol=1e-9`` µm), and each
        NIfTI is written with that one spacing. ``False``: each NIfTI carries
        its own case's ``pixel_size_um``, so nnU-Net's planner sees the true
        spacings and resamples them to a common target itself; the result's
        ``pixel_size_um`` is then ``None``.
    derived_input_planes : Sequence[DerivedInputPlane]
        Computed input planes appended after every case's package channels,
        in this order. Each is identified by a registered
        ``derived``-category marker and read from
        ``<prior_dir>/<sample_id>.zarr``; because rasters are filed by sample
        id, a non-empty sequence requires that no two entries of the whole
        dataset manifest share a sample id. Each raster must have exactly the
        shape of the case's image plane.
    export_auxiliary_targets : bool
        ``False`` (default) writes only images and labels. ``True``
        additionally writes, per case, an auxiliary-target sidecar under
        ``auxTr`` (``auxTs`` for held-out cases) carrying the case's cilium
        and nucleus instance masks and its parent-link and basal-body source
        records (a person's and a model's alike, each keeping its source),
        from which the multi-head dataloader re-derives the head targets in
        the augmented frame. Sidecars are filed by the same ``case_id`` as
        the images and labels. The instance masks require the
        ``cilium-instance`` schema; a binary-cilium package raises when this
        is set.
    held_out_case_ids : Iterable[str]
        The fold's held-out images, exported in sorted order under nnU-Net's
        test-set folders (``imagesTs``, ``labelsTs``, and ``auxTs`` when
        sidecars are on). They pass every check a training case passes. Their
        sidecars carry every record too; the held-out panel leaves out
        predicted basal points, which nobody confirmed, when it scores them.
    num_workers : int
        How many cases are checked and written at once, in spawned worker
        processes when more than one. Must be at least 1; capped by the CPUs
        this process may run on and by the number of cases. Each case's bytes
        are the same whatever the count.
    channel_marker_ids_by_case : Mapping[str, tuple[str, ...]] | None
        Per-case markers for the dataset's channels, for a set whose labs
        stained the same structure differently (one cilium channel ARL13B,
        another acetylated tubulin). Requires ``channel_marker_ids``, which
        then only names the channels in ``dataset.json``; every exported case,
        held-out cases included, must have an entry of the same length with
        distinct markers, and its markers select its planes. ``None`` selects
        every case's planes by ``channel_marker_ids``.

    Returns
    -------
    NnUnetDatasetExport
        Paths and digests of everything written, the channel names (derived
        planes as ``noNorm``), the foreground class, and per-case provenance
        for the training and held-out cases.

    Raises
    ------
    ValueError
        When the two manifests name different ``dataset_id`` values; when
        ``dataset_id`` is malformed; when no sample is selected or
        ``sample_ids`` repeats a name; when the dataset folder exists and is
        not an empty directory; when ``num_workers`` is below 1; for an
        unsupported mask schema, a mixed foreground class, an incomplete
        ``annotation_status``, an invalid training mask, a manifest row or
        payload fingerprint that does not match the live package, a marker
        that is undeclared, unregistered or not bindable, a derived plane
        whose marker is not a ``derived``-category marker or whose raster has
        the wrong shape, a channel order, channel count or pixel size that
        does not match the dataset, or a malformed
        ``channel_marker_ids`` / ``channel_marker_ids_by_case``.
        :class:`~ciliascope.contracts.sample_catalog.SampleNamingError`, a
        subclass, when derived planes are requested and two entries share a
        sample id.
    KeyError
        When a requested name is not in the dataset manifest.
    FileNotFoundError
        When a derived plane has no raster for a sample.
    ModuleNotFoundError
        When ``nibabel`` is not installed.

    Notes
    -----
    The folder nnU-Net v2 reads under ``$nnUNet_raw/<dataset_id>/``::

        imagesTr/<case>_0000.nii.gz    # channel 0 of a training case
        imagesTr/<case>_0001.nii.gz    # channel 1, if multi-channel
        labelsTr/<case>.nii.gz         # label image
        imagesTs/, labelsTs/           # held-out cases, same naming
        auxTr/, auxTs/                 # auxiliary-target sidecars, when requested
        dataset.json                   # nnU-Net's format: channel_names, labels,
                                       # numTraining, file_ending,
                                       # overwrite_image_reader_writer
        derived_channels.yaml          # which derived plane each noNorm channel is

    Only single-foreground-class mask schemas are exported:
    ``cilium-instance``, ``cilium-semantic-binary`` and
    ``nucleus-semantic-binary`` all reduce to
    ``{"background": 0, "<class>": 1}`` on disk, and schemas may mix in one
    export only when they reduce to the same class. A cilium-instance package
    contributes its binarized cilium mask as the semantic training target,
    because nnU-Net v2 trains semantic, not instance, segmentation; each
    case's ``source_mask_schema`` records whether instance information was
    discarded. ``nucleus-instance`` packages are refused. A case is exported
    only when its ``annotation_status.<class>_mask`` is ``complete``. Labels
    are written as int32 ``mask > 0``; images as float32.

    Each case uses the affine convention of the inference adapter
    (:mod:`ciliascope.io.formats.nnunet_nifti`): singleton-Z NIfTI with the
    in-plane spacing on Y and X and a large Z spacing, so nnU-Net's planner
    detects 2D.

    Derived planes are written under nnU-Net's ``noNorm`` channel name so
    nnU-Net keeps their physical scale instead of Z-scoring them per image,
    and ``derived_channels.yaml`` beside ``dataset.json`` records which plane
    each of those channels is
    (:mod:`ciliascope.io.formats.nnunet_derived_channels`); it is written only
    when there are derived planes, and ``dataset.json`` carries only nnU-Net's
    own keys. A derived plane carries a ``derived``-category marker so a
    computed input cannot pass as a biological stain.

    Markers are read with this machine's marker library (the built-in
    library, then the user's own) plus the definitions each package's
    manifest carries for the non-built-in markers it binds. A package binding
    a marker none of them declares, or defining a marker differently from
    this machine, is refused (:mod:`ciliascope.knowledge.declared_markers`).

    The dataset-level decisions (channel names, foreground class, the shared
    spacing) come from the first training case. Every case is then read once,
    in the parent or a worker, checked against those decisions and against
    its manifest row, and written; the derived-plane shape check happens per
    case just before that case is written. A refused case deletes the whole
    dataset folder because nnU-Net's planner would otherwise fit on whatever
    cases had been written.

    The test-set folders are never read by nnU-Net's planner, preprocessor or
    split, so the trainer can score its auxiliary panel on held-out cases
    without their entering training, checkpoint selection or the dataset
    fingerprint. Within one fold the split contract already keeps held-out ids
    out of that fold's training and selection sets; an export covering
    several folds at once may carry one fold's held-out image as another
    fold's training case, so no cross-fold check is made here.
    """
    if dataset_manifest.dataset_id != split_manifest.dataset_id:
        raise ValueError(
            "dataset and split manifests refer to different dataset_ids: "
            f"{dataset_manifest.dataset_id!r} != {split_manifest.dataset_id!r}"
        )
    if not dataset_id or not isinstance(dataset_id, str):
        raise ValueError("dataset_id must be a non-empty string")
    if not dataset_id.startswith("Dataset") or "_" not in dataset_id:
        raise ValueError(
            "dataset_id must follow nnU-Net's DatasetNNN_Name convention, "
            f"got {dataset_id!r}"
        )
    require_nibabel_available()
    if derived_input_planes:
        dataset_manifest.require_unique_sample_ids(
            "an nnU-Net export with derived input planes, whose rasters are filed by sample id,"
        )

    selected_ids = _resolve_export_sample_ids(split_manifest, sample_ids)
    entries = [dataset_manifest.get_entry(sample_id) for sample_id in selected_ids]
    if not entries:
        raise ValueError("export requested zero sample ids")
    held_out_ids = tuple(sorted(set(held_out_case_ids)))
    held_out_entries = [dataset_manifest.get_entry(case_id) for case_id in held_out_ids]

    dataset_root = Path(output_root) / dataset_id
    _refuse_non_empty_dataset_root(dataset_root)
    return _export_entries(
        dataset_manifest=dataset_manifest,
        dataset_root=dataset_root,
        dataset_id=dataset_id,
        entries=entries,
        held_out_entries=held_out_entries,
        channel_marker_ids=channel_marker_ids,
        require_uniform_spacing=require_uniform_spacing,
        derived_input_planes=derived_input_planes,
        export_auxiliary_targets=export_auxiliary_targets,
        num_workers=num_workers,
        channel_marker_ids_by_case=channel_marker_ids_by_case,
    )


def export_held_out_cases_to_nnunet_dataset(
    *,
    dataset_manifest: DatasetManifest,
    output_root: str | Path,
    dataset_id: str,
    case_ids: Iterable[str],
    channel_marker_ids: tuple[str, ...],
    num_workers: int = 1,
) -> NnUnetDatasetExport:
    """Write images no model trained on as an nnU-Net raw test set, with their sidecars.

    For scoring trained models on fields outside every fold's training: each
    named sample is checked and written exactly as a fold's held-out image is
    (:func:`export_split_to_nnunet_dataset` with ``held_out_case_ids``), under
    ``imagesTs``, ``labelsTs`` and ``auxTs``, with no training cases beside
    them. A dataset folder that already has content is refused; if any case
    is refused, the whole dataset folder is deleted.

    Parameters
    ----------
    dataset_manifest : DatasetManifest
        The packages; ``case_ids`` are the names this manifest gives them.
    output_root : str | Path
        Parent directory of the dataset folder.
    dataset_id : str
        Name of the dataset folder; must be non-empty, start with ``Dataset``
        and contain ``_``.
    case_ids : Iterable[str]
        The samples to write, exported in sorted order without repeats; at
        least one.
    channel_marker_ids : tuple[str, ...]
        Selects each package's planes by marker identity, in this order, so a
        package that does not carry one of them is refused.
    num_workers : int
        Cases checked and written at once, as in
        :func:`export_split_to_nnunet_dataset`.

    Returns
    -------
    NnUnetDatasetExport
        With no training cases, ``pixel_size_um`` ``None`` and every case in
        ``held_out_cases``.

    Raises
    ------
    ValueError
        When ``dataset_id`` is malformed, ``case_ids`` is empty, the dataset
        folder is not empty, or a case fails a check, as in
        :func:`export_split_to_nnunet_dataset`.
    KeyError
        When a case id is not in the dataset manifest.
    ModuleNotFoundError
        When ``nibabel`` is not installed.

    Notes
    -----
    Each case keeps its own pixel size; nnU-Net's preprocessor resamples it
    to a model's target spacing when the model reads it. ``dataset.json``
    names the channels and counts no training cases. Sidecars are always
    written, so every package must have the ``cilium-instance`` schema.
    """
    if not dataset_id or not isinstance(dataset_id, str):
        raise ValueError("dataset_id must be a non-empty string")
    if not dataset_id.startswith("Dataset") or "_" not in dataset_id:
        raise ValueError(
            "dataset_id must follow nnU-Net's DatasetNNN_Name convention, "
            f"got {dataset_id!r}"
        )
    require_nibabel_available()
    held_out_ids = tuple(sorted(set(case_ids)))
    if not held_out_ids:
        raise ValueError("a held-out export needs at least one case id")
    held_out_entries = [dataset_manifest.get_entry(case_id) for case_id in held_out_ids]
    dataset_root = Path(output_root) / dataset_id
    _refuse_non_empty_dataset_root(dataset_root)
    return _export_entries(
        dataset_manifest=dataset_manifest,
        dataset_root=dataset_root,
        dataset_id=dataset_id,
        entries=[],
        held_out_entries=held_out_entries,
        channel_marker_ids=tuple(channel_marker_ids),
        require_uniform_spacing=False,
        derived_input_planes=(),
        export_auxiliary_targets=True,
        num_workers=num_workers,
        channel_marker_ids_by_case=None,
    )


def _export_entries(
    *,
    dataset_manifest: DatasetManifest,
    dataset_root: Path,
    dataset_id: str,
    entries: Sequence[DatasetEntry],
    held_out_entries: Sequence[DatasetEntry],
    channel_marker_ids: tuple[str, ...] | None,
    require_uniform_spacing: bool,
    derived_input_planes: Sequence[DerivedInputPlane],
    export_auxiliary_targets: bool,
    num_workers: int,
    channel_marker_ids_by_case: Mapping[str, tuple[str, ...]] | None,
) -> NnUnetDatasetExport:
    """Check and write the training and held-out cases into an empty dataset root.

    The dataset-level decisions (channel names, foreground class, the shared
    spacing) come from the first training case, or the first held-out case
    when there are no training cases.
    """
    held_out_ids = tuple(dataset_manifest.sample_name(entry) for entry in held_out_entries)
    first_entry = entries[0] if entries else held_out_entries[0]
    first_payload = load_sample_payload(first_entry.manifest_path)
    selecting_channels = channel_marker_ids is not None
    if channel_marker_ids_by_case is not None:
        if channel_marker_ids is None:
            raise ValueError(
                "channel_marker_ids_by_case requires channel_marker_ids to name "
                "the dataset's channels"
            )
        exported_ids = [dataset_manifest.sample_name(entry) for entry in entries] + list(
            held_out_ids
        )
        missing = sorted(set(exported_ids) - set(channel_marker_ids_by_case))
        if missing:
            raise ValueError(f"channel_marker_ids_by_case names no markers for {missing}")
        for case_id in exported_ids:
            markers = tuple(channel_marker_ids_by_case[case_id])
            if len(markers) != len(channel_marker_ids) or len(set(markers)) != len(markers):
                raise ValueError(
                    f"case {case_id} names markers {markers!r}; it needs "
                    f"{len(channel_marker_ids)} distinct markers, one per dataset channel"
                )
    if selecting_channels:
        channel_names = tuple(channel_marker_ids)
        if not channel_names:
            raise ValueError(
                "channel_marker_ids, when provided, must name at least one marker"
            )
        if len(set(channel_names)) != len(channel_names):
            raise ValueError(
                f"channel_marker_ids may not repeat a marker: {channel_names!r}"
            )
    else:
        channel_names = tuple(c.marker_id for c in first_payload.package.channels)
        if not channel_names:
            raise ValueError(
                f"sample {first_entry.sample_id} has no channel marker_ids recorded; "
                "nnU-Net dataset.json requires explicit channel names"
            )
    # Each case is read with this machine's marker library plus the entries
    # its own manifest carries; the dataset's channel names are checked with
    # the first case's (the first held-out case when none trains).
    local_markers = local_declared_markers()
    marker_library = package_declared_markers(
        local_markers, first_payload.package, first_entry.package_dir
    ).library
    _require_bindable_channel_marker_ids(
        first_entry.sample_id,
        channel_names,
        marker_library=marker_library,
    )
    plane_marker_ids = tuple(plane.marker_id for plane in derived_input_planes)
    _require_derived_plane_marker_ids(plane_marker_ids, marker_library=marker_library)
    # Export derived planes under nnU-Net's "noNorm" channel scheme so nnU-Net
    # preserves their physical scale instead of per-image Z-scoring them, and
    # record which plane each of those channels is in derived_channels.yaml.
    output_channel_names = tuple(channel_names) + tuple(
        NNUNET_NO_NORM_CHANNEL_NAME for _ in plane_marker_ids
    )
    derived_channels = tuple(
        DerivedChannel(index=len(channel_names) + idx, marker_id=marker_id)
        for idx, marker_id in enumerate(plane_marker_ids)
    )
    require_entry_matches_live_package(first_entry, first_payload.package)
    foreground_class_name = _resolve_foreground_class(first_payload.package.mask_schema)
    # In uniform mode every case shares the first case's spacing and the
    # per-case check enforces it. In heterogeneous mode each case keeps its own
    # spacing, so this dataset-level value is provenance-only (reported as None).
    uniform_pixel_size_um = float(first_payload.package.pixel_size_um)

    first_payload = None
    roled_entries = [(entry, "train") for entry in entries] + [
        (entry, "held_out") for entry in held_out_entries
    ]

    dirs_by_role = {
        "train": (dataset_root / "imagesTr", dataset_root / "labelsTr"),
        "held_out": (
            dataset_root / HELD_OUT_IMAGES_DIRNAME,
            dataset_root / HELD_OUT_LABELS_DIRNAME,
        ),
    }
    for role, (images_dir, labels_dir) in dirs_by_role.items():
        if (role == "held_out" and not held_out_entries) or (role == "train" and not entries):
            continue
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

    aux_dir_by_role = {
        "train": dataset_root / AUX_SIDECAR_DIRNAME if export_auxiliary_targets else None,
        "held_out": (
            dataset_root / HELD_OUT_AUX_SIDECAR_DIRNAME if export_auxiliary_targets else None
        ),
    }

    context = _CaseExportContext(
        channel_names=tuple(channel_names),
        select_channels=selecting_channels,
        foreground_class_name=foreground_class_name,
        require_uniform_spacing=require_uniform_spacing,
        uniform_pixel_size_um=uniform_pixel_size_um,
        output_channel_names=tuple(output_channel_names),
        derived_input_planes=tuple(derived_input_planes),
        local_markers=local_markers,
        dirs_by_role={role: tuple(dirs) for role, dirs in dirs_by_role.items()},
        aux_dir_by_role=dict(aux_dir_by_role),
    )
    tasks = [
        _CaseExportTask(
            role=role,
            entry=entry,
            case_id=dataset_manifest.sample_name(entry),
            context=context,
            channel_marker_ids=(
                None
                if channel_marker_ids_by_case is None
                else tuple(channel_marker_ids_by_case[dataset_manifest.sample_name(entry)])
            ),
        )
        for entry, role in roled_entries
    ]
    worker_count = _resolve_export_worker_count(num_workers, len(tasks))
    try:
        if worker_count > 1:
            # Each worker reads its case from the package once, checks it, and
            # writes it; the parent holds only the returned provenance. Fresh
            # interpreters rather than forks, so the pool behaves the same on
            # every platform and never inherits the parent's open handles.
            with multiprocessing.get_context("spawn").Pool(processes=worker_count) as pool:
                written = pool.map(_export_one_case, tasks, chunksize=1)
        else:
            written = [_export_one_case(task) for task in tasks]
    except BaseException:
        # A refused case means the dataset is not the one the split named.
        # nnU-Net's planner would fit on whatever cases had been written, so
        # none of them may stay.
        shutil.rmtree(dataset_root, ignore_errors=True)
        raise

    cases: list[NnUnetCaseExport] = []
    held_out_cases: list[NnUnetCaseExport] = []
    case_pixel_sizes: list[float] = []
    for task, (case_export, pixel_size_um) in zip(tasks, written, strict=True):
        if task.role == "train":
            cases.append(case_export)
            case_pixel_sizes.append(pixel_size_um)
        else:
            held_out_cases.append(case_export)

    dataset_json_path = dataset_root / "dataset.json"
    dataset_json_payload = _build_dataset_json_payload(
        channel_names=output_channel_names,
        foreground_class_name=foreground_class_name,
        num_training=len(cases),
    )
    dump_nnunet_dataset_json(dataset_json_payload, dataset_json_path)
    dataset_json_sha256 = sha256_of_text_file(dataset_json_path)
    derived_channels_path: Path | None = None
    derived_channels_sha256: str | None = None
    if derived_channels:
        derived_channels_path = dataset_root / DERIVED_CHANNELS_RECORD_NAME
        write_derived_channels_record(derived_channels_path, derived_channels)
        derived_channels_sha256 = sha256_of_text_file(derived_channels_path)

    return NnUnetDatasetExport(
        dataset_id=dataset_id,
        dataset_root=dataset_root,
        dataset_json_path=dataset_json_path,
        dataset_json_sha256=dataset_json_sha256,
        channel_names=tuple(output_channel_names),
        foreground_class_name=foreground_class_name,
        pixel_size_um=uniform_pixel_size_um if require_uniform_spacing else None,
        cases=tuple(cases),
        case_pixel_sizes=tuple(case_pixel_sizes),
        held_out_cases=tuple(held_out_cases),
        derived_channels_path=derived_channels_path,
        derived_channels_sha256=derived_channels_sha256,
    )


@dataclass(frozen=True)
class _CaseExportContext:
    """The dataset-level decisions every worker checks its case against.

    They come from the first package and the caller, never from the case
    itself, so every case is held to the same channel set, foreground class,
    and (in uniform mode) spacing.
    """

    channel_names: tuple[str, ...]
    select_channels: bool
    foreground_class_name: str
    require_uniform_spacing: bool
    uniform_pixel_size_um: float
    output_channel_names: tuple[str, ...]
    derived_input_planes: tuple[DerivedInputPlane, ...]
    local_markers: DeclaredMarkers
    dirs_by_role: dict[str, tuple[Path, Path]]
    aux_dir_by_role: dict[str, Path | None]


@dataclass(frozen=True)
class _CaseExportTask:
    """One case to check and write: its role, its manifest row, and the context."""

    role: str
    entry: DatasetEntry
    # The nnU-Net case identifier: the name the dataset manifest gives the sample.
    case_id: str
    context: _CaseExportContext
    # This case's own markers for the dataset channels, when packages name
    # them per sample; otherwise the dataset's channel names select them.
    channel_marker_ids: tuple[str, ...] | None = None


def _resolve_export_worker_count(requested: int, case_count: int) -> int:
    """Cap the requested worker count by the CPUs this process may run on.

    Under CPU containment the affinity mask is the real budget, so a request
    for more workers than that would only make them take turns.
    """

    if int(requested) < 1:
        raise ValueError(f"num_workers must be >= 1, got {requested!r}")
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, min(int(requested), available, max(case_count, 1)))


def _export_one_case(task: _CaseExportTask) -> tuple[NnUnetCaseExport, float]:
    """Read one case once, check it, and write its images, label, and sidecar.

    Runs in the parent or in a pool worker. Every check that decides whether
    the case belongs in the dataset happens here on the arrays that are then
    written: the manifest row against the live package (including the payload
    fingerprint), the annotation status, the effective training mask, the
    channel selection, the spacing, and the derived planes' geometry.
    """

    entry = task.entry
    context = task.context
    _require_entry_payload_fingerprint(entry)
    payload = load_sample_payload(entry.manifest_path)
    require_entry_matches_live_package(entry, payload.package, image=payload.image)
    payload_foreground_class = _resolve_foreground_class(payload.package.mask_schema)
    if payload_foreground_class != context.foreground_class_name:
        raise ValueError(
            f"sample {entry.sample_id} mask_schema {payload.package.mask_schema!r} "
            f"reduces to foreground class {payload_foreground_class!r}, "
            f"but the nnU-Net dataset target is {context.foreground_class_name!r}. "
            "Schemas may mix only when they reduce to the same training target."
        )
    _require_training_annotation_complete(
        payload.package,
        sample_id=entry.sample_id,
        foreground_class_name=context.foreground_class_name,
    )
    effective_mask = semantic_class_index_training_mask(
        payload,
        target_classes=("background", context.foreground_class_name),
        method_id="nnunet_export",
        sample_id=entry.sample_id,
    )
    _validate_effective_training_mask(
        payload.package,
        effective_mask,
        sample_id=entry.sample_id,
    )
    expected_pixel_size_um = (
        context.uniform_pixel_size_um
        if context.require_uniform_spacing
        else float(payload.package.pixel_size_um)
    )
    declared = package_declared_markers(context.local_markers, payload.package, entry.package_dir)
    declared.require_declared(entry.sample_id, tuple(c.marker_id for c in payload.package.channels))
    marker_library = declared.library
    case_markers = task.channel_marker_ids or context.channel_names
    if context.select_channels:
        channel_plane_indices = _resolve_case_channel_plane_indices(
            entry.sample_id,
            payload.package.channels,
            case_markers,
            marker_library=marker_library,
        )
        exported_marker_ids = tuple(
            payload.package.channels.for_index(index).marker_id for index in channel_plane_indices
        )
    else:
        channel_plane_indices = tuple(range(len(context.channel_names)))
        exported_marker_ids = tuple(c.marker_id for c in payload.package.channels)
    # On the selection path the exported channels are the selected set, so
    # that is what must be bindable; the package's non-selected channels are
    # dropped and never reach the trainer. On the default path the package's
    # own channels are the exported set.
    _require_bindable_channel_marker_ids(
        entry.sample_id,
        case_markers
        if context.select_channels
        else tuple(c.marker_id for c in payload.package.channels),
        marker_library=marker_library,
    )
    plane_rasters = _load_derived_plane_rasters(
        entry.sample_id,
        context.derived_input_planes,
        np.asarray(payload.image).shape[1:],
    )
    images_dir, labels_dir = context.dirs_by_role[task.role]
    case_export = _stage_one_case(
        sample_id=entry.sample_id,
        case_id=task.case_id,
        payload_image=payload.image,
        payload_mask=effective_mask,
        payload_channel_marker_ids=tuple(c.marker_id for c in payload.package.channels),
        payload_pixel_size_um=float(payload.package.pixel_size_um),
        payload_mask_schema=payload.package.mask_schema,
        expected_channel_names=context.channel_names,
        channel_plane_indices=channel_plane_indices,
        select_channels=context.select_channels,
        expected_foreground_class_name=context.foreground_class_name,
        expected_pixel_size_um=expected_pixel_size_um,
        require_uniform_spacing=context.require_uniform_spacing,
        images_dir=images_dir,
        labels_dir=labels_dir,
        source_mask_schema=payload.package.mask_schema,
        derived_plane_rasters=plane_rasters,
        output_channel_names=context.output_channel_names,
        exported_marker_ids=exported_marker_ids,
    )
    aux_dir = context.aux_dir_by_role[task.role]
    if aux_dir is not None:
        # The sidecar carries native-resolution instance masks and source
        # records; the multi-head trainer resamples them onto the grid and its
        # dataloader re-derives the targets.
        sources = aux_target_sources_from_package(
            entry.package_dir,
            pixel_size_um=float(payload.package.pixel_size_um),
        )
        write_aux_target_sidecar(sources, aux_dir, case_id=task.case_id)
        case_export = replace(
            case_export,
            aux_sidecar_sha256=aux_target_sidecar_sha256(aux_dir, task.case_id),
        )
    return case_export, float(payload.package.pixel_size_um)


def _require_bindable_channel_marker_ids(
    sample_id: str,
    marker_ids: tuple[str, ...],
    *,
    marker_library: MarkerLibrary,
) -> None:
    unexportable = []
    for marker_id in marker_ids:
        # A category selector (``centrosome``) resolves per package to that
        # package's own bindable marker in the category; the case-level
        # selection rejects a package that carries none, so the selector
        # itself is exportable.
        if is_channel_category_selector(marker_id):
            continue
        entry = marker_library.get(marker_id)
        if entry is None:
            unexportable.append(marker_id)
            continue
        if entry.bindable:
            continue
        # A registered non-bindable marker is admitted only when it names a
        # derived channel plane (a computed network input such as the nucleus
        # prior), which exports under its own registered identity. The
        # unknown-stain sentinel and any other non-bindable marker stay
        # rejected so an unidentified stain cannot reach nnU-Net export.
        if entry.category == DERIVED_CHANNEL_CATEGORY:
            continue
        unexportable.append(marker_id)
    if unexportable:
        marker_text = ", ".join(sorted(set(unexportable)))
        raise ValueError(
            f"sample {sample_id} channel marker_ids include unregistered "
            f"or non-bindable "
            f"marker(s): {marker_text}; assign biological marker identities "
            "before nnU-Net export"
        )


def _require_derived_plane_marker_ids(
    marker_ids: tuple[str, ...],
    *,
    marker_library: MarkerLibrary,
) -> None:
    """Reject a plane identity that is not a registered derived-category marker.

    An appended input plane is a computed network input, not a stain, so it must
    carry a ``derived``-category marker (such as ``derived-prior``). A biological
    marker id would let the prior plane masquerade as a stain; an unregistered id
    has no registered identity at all. Both are refused here.
    """
    offending = []
    for marker_id in marker_ids:
        entry = marker_library.get(marker_id)
        if entry is not None and entry.category == DERIVED_CHANNEL_CATEGORY:
            continue
        offending.append(marker_id)
    if offending:
        marker_text = ", ".join(sorted(set(offending)))
        raise ValueError(
            f"derived input plane marker_id(s) {marker_text} are not registered "
            f"{DERIVED_CHANNEL_CATEGORY!r}-category markers; an appended input "
            "plane must carry a derived channel identity, not a biological stain "
            "or an unregistered id"
        )


def _load_derived_plane_rasters(
    sample_id: str,
    derived_input_planes: Sequence[DerivedInputPlane],
    image_plane_shape: tuple[int, ...],
) -> list[np.ndarray]:
    """Load and shape-check every derived plane raster for one case.

    Each plane's raster is read from ``{prior_dir}/{sample_id}.zarr``; a missing
    one raises ``FileNotFoundError``. A raster whose shape differs from the
    case's image plane is a hard ``ValueError`` rather than a resample or a crop,
    since a prior on a different grid would mis-condition the model. The check is
    on shape only: the prior materializers author every raster on the sample's
    own image grid, so a raster of the right shape is aligned by construction,
    and the shape check catches the wrong-size and non-square-transpose cases a
    differently-sourced plane could introduce. Rasters are read as float32.
    """
    rasters: list[np.ndarray] = []
    for plane in derived_input_planes:
        raster_path = Path(plane.prior_dir) / f"{sample_id}.zarr"
        if not raster_path.exists():
            raise FileNotFoundError(
                f"derived input plane {plane.marker_id!r} has no raster for sample "
                f"{sample_id!r} at {raster_path}"
            )
        raster = np.asarray(load_prior_raster(raster_path), dtype=np.float32)
        if raster.shape != image_plane_shape:
            raise ValueError(
                f"sample {sample_id} derived plane {plane.marker_id!r} raster shape "
                f"{raster.shape} does not match the case image plane shape "
                f"{image_plane_shape}; a prior plane on a different grid would "
                "mis-condition the model"
            )
        rasters.append(raster)
    return rasters


def _resolve_case_channel_plane_indices(
    sample_id: str,
    package_channels: SampleChannels,
    channel_marker_ids: tuple[str, ...],
    *,
    marker_library: MarkerLibrary,
) -> tuple[int, ...]:
    """Map each selected marker id or category to the package's channel plane index.

    The mapping is by marker identity, not by the package's channel ordering, so
    a package whose channels are declared in any order still resolves each
    requested marker to the correct image plane. A category selector such as
    ``centrosome`` resolves to the package's one bindable marker in that
    category, so a pericentrin package and a gamma-tubulin package fill the same
    input slot. A missing marker is a hard error naming the sample and selector
    -- the export never silently drops a case or zero-fills an absent channel --
    and a selector matching more than one channel is rejected because there is
    no single plane to export.
    """
    plane_indices: list[int] = []
    for marker_id in channel_marker_ids:
        matches = package_channels.for_selector(marker_id, marker_library)
        if not matches:
            raise ValueError(
                f"sample {sample_id} has no {marker_id} channel, and every marker "
                "the model takes must be present in each image"
            )
        if len(matches) > 1:
            raise ValueError(
                f"sample {sample_id} carries {len(matches)} channels for "
                f"marker {marker_id!r}; nnU-Net channel selection requires "
                "exactly one channel per selected marker"
            )
        plane_indices.append(int(matches[0].index))
    return tuple(plane_indices)


def _stage_one_case(
    *,
    sample_id: str,
    case_id: str,
    payload_image: np.ndarray,
    payload_mask: np.ndarray,
    payload_channel_marker_ids: tuple[str, ...],
    payload_pixel_size_um: float,
    payload_mask_schema: str,
    expected_channel_names: tuple[str, ...],
    channel_plane_indices: tuple[int, ...],
    select_channels: bool = False,
    expected_foreground_class_name: str,
    expected_pixel_size_um: float,
    require_uniform_spacing: bool = True,
    images_dir: Path,
    labels_dir: Path,
    source_mask_schema: str,
    output_channel_names: tuple[str, ...],
    derived_plane_rasters: Sequence[np.ndarray] = (),
    exported_marker_ids: tuple[str, ...] = (),
) -> NnUnetCaseExport:
    image_array, mask_array = _validate_case_export_inputs(
        sample_id=sample_id,
        payload_image=payload_image,
        payload_mask=payload_mask,
        payload_channel_marker_ids=payload_channel_marker_ids,
        payload_pixel_size_um=payload_pixel_size_um,
        payload_mask_schema=payload_mask_schema,
        expected_channel_names=expected_channel_names,
        channel_plane_indices=channel_plane_indices,
        select_channels=select_channels,
        expected_foreground_class_name=expected_foreground_class_name,
        expected_pixel_size_um=expected_pixel_size_um,
        require_uniform_spacing=require_uniform_spacing,
    )

    # ``channel_plane_indices`` maps each selected package channel to the source
    # image plane it reads: the identity range on the default path, or the
    # by-marker plane order on the selection path. The derived input planes
    # (materialized per sample, not in the source image) append after them, so a
    # case's channels are the selected package channels followed by every derived
    # plane, matching ``output_channel_names``.
    channel_arrays = [image_array[plane_index] for plane_index in channel_plane_indices]
    plane_sha256s = selected_plane_sha256s(image_array, channel_plane_indices)
    channel_arrays.extend(derived_plane_rasters)
    if len(channel_arrays) != len(output_channel_names):
        raise ValueError(
            f"sample {sample_id} assembled {len(channel_arrays)} channels but the "
            f"dataset declares {len(output_channel_names)}"
        )

    image_paths: list[Path] = []
    image_sha256s: list[str] = []
    for channel_index, channel_array in enumerate(channel_arrays):
        suffix = f"_{channel_index:04d}"
        image_path = images_dir / f"{case_id}{suffix}.nii.gz"
        write_singleton_z_nifti(
            channel_array,
            image_path,
            pixel_size_um=expected_pixel_size_um,
            dtype=np.float32,
        )
        image_paths.append(image_path)
        image_sha256s.append(sha256_of_file(image_path))

    label_path = labels_dir / f"{case_id}.nii.gz"
    binary_mask = (mask_array > 0).astype(np.int32, copy=False)
    write_singleton_z_nifti(
        binary_mask,
        label_path,
        pixel_size_um=expected_pixel_size_um,
        dtype=np.int32,
    )

    return NnUnetCaseExport(
        sample_id=sample_id,
        case_id=case_id,
        source_mask_schema=source_mask_schema,
        image_paths=tuple(image_paths),
        image_sha256s=tuple(image_sha256s),
        label_path=label_path,
        label_sha256=sha256_of_file(label_path),
        marker_ids=tuple(exported_marker_ids),
        plane_sha256s=plane_sha256s,
    )


def _validate_case_export_inputs(
    *,
    sample_id: str,
    payload_image: np.ndarray,
    payload_mask: np.ndarray,
    payload_channel_marker_ids: tuple[str, ...],
    payload_pixel_size_um: float,
    payload_mask_schema: str,
    expected_channel_names: tuple[str, ...],
    channel_plane_indices: tuple[int, ...],
    select_channels: bool = False,
    expected_foreground_class_name: str,
    expected_pixel_size_um: float,
    require_uniform_spacing: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if not select_channels and payload_channel_marker_ids != expected_channel_names:
        # The default path exports every package channel in package order, so
        # every case must share that order. The selection path instead maps the
        # requested markers to each package's planes by marker identity, so a
        # differing package channel order is expected and handled per case.
        raise ValueError(
            f"sample {sample_id} channel marker_ids {payload_channel_marker_ids!r} "
            f"do not match dataset channel_names {expected_channel_names!r}; "
            "every case in one nnU-Net dataset must share channel order"
        )
    actual_foreground_class = _resolve_foreground_class(payload_mask_schema)
    if actual_foreground_class != expected_foreground_class_name:
        raise ValueError(
            f"sample {sample_id} mask schema {payload_mask_schema!r} maps to "
            f"foreground class {actual_foreground_class!r}, expected "
            f"{expected_foreground_class_name!r}"
        )
    if require_uniform_spacing and not np.isclose(
        payload_pixel_size_um,
        expected_pixel_size_um,
        rtol=1e-6,
        atol=1e-9,
    ):
        raise ValueError(
            f"sample {sample_id} pixel_size_um {payload_pixel_size_um!r} "
            f"differs from dataset pixel_size_um {expected_pixel_size_um!r}; "
            "nnU-Net planner requires uniform spacing within one Dataset"
        )

    image_array = np.asarray(payload_image)
    if select_channels:
        if image_array.ndim != 3:
            raise ValueError(
                f"sample {sample_id} image shape {image_array.shape} is not a "
                "(channel, y, x) stack; nnU-Net channel selection needs a "
                "channel axis to select planes from"
            )
        plane_count = image_array.shape[0]
        for plane_index in channel_plane_indices:
            if not 0 <= plane_index < plane_count:
                raise ValueError(
                    f"sample {sample_id} image has {plane_count} channel plane(s) "
                    f"but a selected channel maps to plane index {plane_index}"
                )
    elif image_array.ndim != 3 or image_array.shape[0] != len(expected_channel_names):
        raise ValueError(
            f"sample {sample_id} image shape {image_array.shape} does not match "
            f"channel count {len(expected_channel_names)}"
        )
    mask_array = np.asarray(payload_mask)
    if mask_array.ndim != 2 or mask_array.shape != image_array.shape[1:]:
        raise ValueError(
            f"sample {sample_id} mask shape {mask_array.shape} does not match "
            f"image plane shape {image_array.shape[1:]}"
        )
    return image_array, mask_array


def _require_training_annotation_complete(
    package,
    *,
    sample_id: str,
    foreground_class_name: str,
) -> None:
    if foreground_class_name not in {"cilium", "nucleus"}:
        return
    status = package.annotation_status
    if status is None:
        raise ValueError(
            f"sample {sample_id!r} lacks annotation_status required for nnU-Net export"
        )
    status_field = f"{foreground_class_name}_mask"
    status_value = getattr(status, status_field)
    if status_value != "complete":
        raise ValueError(
            f"sample {sample_id!r} annotation_status.{status_field} must be "
            f"complete for nnU-Net export, got {status_value!r}"
        )


def _validate_effective_training_mask(
    package,
    effective_mask: np.ndarray,
    *,
    sample_id: str,
) -> None:
    schema = get_mask_schema(package.mask_schema)
    if (
        schema.foreground_kind != "semantic"
        and package.mask_schema != CILIUM_INSTANCE_MASK_SCHEMA
    ):
        return
    try:
        validate_class_index_labels(
            np.asarray(effective_mask),
            num_classes=2,
            require_valid_label=True,
        )
    except ValueError as exc:
        raise ValueError(
            f"sample {sample_id!r} mask payload is not valid for nnU-Net export: {exc}"
        ) from exc


def _require_entry_payload_fingerprint(entry: DatasetEntry) -> None:
    live_fingerprint = current_payload_fingerprint(entry.manifest_path)
    if entry.payload_fingerprint != live_fingerprint:
        raise ValueError(
            f"dataset manifest entry {entry.sample_id!r} does not match live "
            "sample package field 'payload_fingerprint': "
            f"{entry.payload_fingerprint!r} != {live_fingerprint!r}"
        )


def write_markers_by_case(path: Path, markers_by_case: Mapping[str, Sequence[str]]) -> None:
    """Write each case's channel markers, keyed by case name, the form the export worker reads.

    Parameters
    ----------
    path : Path
        The YAML file to write; replaced atomically if it exists.
    markers_by_case : Mapping[str, Sequence[str]]
        Each case's markers for the dataset channels, in channel order. Keys
        and markers are written as strings, keys sorted.
    """

    atomic_write_text(
        Path(path),
        yaml.safe_dump(
            {str(case): [str(marker) for marker in markers] for case, markers in markers_by_case.items()},
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def read_markers_by_case(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Read the per-case channel markers :func:`write_markers_by_case` writes.

    Parameters
    ----------
    path : str | Path
        A YAML file mapping each case name to a list of marker ids.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Each case's markers, keys and markers converted to ``str``.

    Raises
    ------
    ValueError
        When the document is not a mapping.
    """
    payload = read_yaml_document(Path(path))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must map each case to its channel markers")
    return {str(case): tuple(str(marker) for marker in markers) for case, markers in payload.items()}


def training_universe_sample_ids(
    split_manifest: SplitManifest,
    fold_names: Iterable[str],
) -> tuple[str, ...]:
    """The sample ids the named folds fit and select a checkpoint on.

    Parameters
    ----------
    split_manifest : SplitManifest
        The split.
    fold_names : Iterable[str]
        Names of the folds to be trained.

    Returns
    -------
    tuple[str, ...]
        The sorted union of the folds' ``train_ids`` and ``selection_ids``.

    Raises
    ------
    KeyError
        When the split has no assignment of a given name (raised by
        ``SplitManifest.get_assignment``).

    Notes
    -----
    For a held-out benchmark split a fold's nnU-Net universe is exactly its
    ``train_ids`` (gradient) and ``selection_ids`` (the confound-free set used
    for checkpoint selection). The ``val_ids`` are the held-out evaluation group
    and must never reach the trainer -- neither as training cases, nor as the
    validation fold, nor as cases the dataset-fingerprint normalization is fit
    over -- so they are excluded here. Restricting the export to only the folds
    actually trained also keeps every other fold's held-out annotator out of the
    exported dataset.
    """
    universe: set[str] = set()
    for name in fold_names:
        assignment = split_manifest.get_assignment(name)
        universe.update(assignment.train_ids)
        universe.update(assignment.selection_ids)
    return tuple(sorted(universe))


def held_out_case_ids(
    split_manifest: SplitManifest,
    fold_names: Iterable[str],
) -> tuple[str, ...]:
    """The held-out ``val_ids`` of the named folds, in sorted order.

    Parameters
    ----------
    split_manifest : SplitManifest
        The split.
    fold_names : Iterable[str]
        Names of the folds to be trained.

    Returns
    -------
    tuple[str, ...]
        The sorted union of the folds' ``val_ids``.

    Raises
    ------
    KeyError
        When the split has no assignment of a given name.

    Notes
    -----
    These are exported under nnU-Net's test-set folders, never as training
    cases, so the whole-image auxiliary panel can be scored on the images the
    fold actually holds out.
    """
    held_out: set[str] = set()
    for name in fold_names:
        held_out.update(split_manifest.get_assignment(name).val_ids)
    return tuple(sorted(held_out))


def _resolve_export_sample_ids(
    split_manifest: SplitManifest,
    sample_ids: Iterable[str] | None,
) -> tuple[str, ...]:
    if sample_ids is not None:
        explicit = tuple(sample_ids)
        if len(set(explicit)) != len(explicit):
            raise ValueError("sample_ids may not contain duplicates")
        return explicit
    union: set[str] = set()
    for assignment in split_manifest.assignments:
        union.update(assignment.train_ids)
        union.update(assignment.val_ids)
    return tuple(sorted(union))


def _resolve_foreground_class(schema_id: str) -> str:
    foreground_class = _SUPPORTED_BINARY_SCHEMAS.get(schema_id)
    if foreground_class is not None:
        get_mask_schema(schema_id)  # raises if the schema id is not registered
        return foreground_class
    raise ValueError(
        f"nnU-Net dataset export only supports single-foreground-class mask "
        f"schemas {sorted(_SUPPORTED_BINARY_SCHEMAS)}; got {schema_id!r}"
    )


def _build_dataset_json_payload(
    *,
    channel_names: tuple[str, ...],
    foreground_class_name: str,
    num_training: int,
) -> dict[str, object]:
    return {
        "channel_names": {str(index): name for index, name in enumerate(channel_names)},
        "labels": {"background": 0, foreground_class_name: 1},
        "numTraining": int(num_training),
        "file_ending": DATASET_FILE_ENDING,
        "overwrite_image_reader_writer": DATASET_READER,
    }


def _refuse_non_empty_dataset_root(dataset_root: Path) -> None:
    if not dataset_root.exists():
        return
    if not dataset_root.is_dir():
        raise ValueError(
            "nnU-Net dataset root already exists and is not a directory; "
            f"explicit overwrite is not implemented: {dataset_root}"
        )
    try:
        next(dataset_root.iterdir())
    except StopIteration:
        return
    raise ValueError(
        "nnU-Net dataset root already exists and is non-empty; explicit resume "
        f"or overwrite is not implemented: {dataset_root}"
    )

