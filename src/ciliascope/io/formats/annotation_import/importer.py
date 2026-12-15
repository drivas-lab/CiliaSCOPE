"""Assemble a :class:`SamplePackageWriteRequest` from a delivered annotation folder read
via :func:`ciliascope.io.formats.annotation_yaml.read_annotation_manifest`.

Stacks channels as ``(2, H, W)`` in ``(nucleus, cilia)`` order with inferred markers
``dapi`` (index 0) and ``arl13b`` (index 1), and composes
``nuclei_instances/<NNN>.tif`` in ascending id order so higher ids win overlaps,
matching delivered ``nuclei_mask.tif``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.sample_package import ParentLink
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.calibration.pixel_size_calibration import (
    PixelSizeProbeResult,
    UnreadableImageFile,
    pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.pixel_size_probes import (
    pixel_size_stated_by_channel,
    reader_reason,
    resolve_file_pixel_size,
)
from ciliascope.io.formats.annotation_import.slide_id import (
    ANNOTATION_SLIDE_ID_RECIPE_ID,
    derive_slide_id,
)
from ciliascope.io.formats.annotation_yaml import AnnotationManifest, read_annotation_manifest
from ciliascope.io.package.write_request import SamplePackageWriteRequest
from ciliascope.io.package.source_fingerprints import source_fingerprint_for_paths

_NUCLEUS_MARKER_ID = "dapi"
_CILIA_MARKER_ID = "arl13b"


def build_sample_package_write_request(
    sample_folder: str | Path,
    *,
    package_dir: str | Path,
    plugin_version: str | None = None,
) -> SamplePackageWriteRequest:
    """Prepare a package from the delivered nucleus and cilium planes, instance masks
    and parent links. Fingerprint the input TIFFs. Reject inconsistent shapes,
    missing annotations and conflicts between image and manifest calibration.
    """

    sample_folder = Path(sample_folder)
    manifest = read_annotation_manifest(sample_folder)
    if manifest is None:
        raise ValueError(
            f"no annotation.yaml found under {sample_folder}; nothing to import"
        )
    if manifest.annotator is None:
        raise ValueError(
            f"annotation.yaml under {sample_folder} has no annotator identity; "
            "a canonical package requires a real annotator and the importer "
            "does not substitute a placeholder"
        )
    out_of_range = pixel_size_outside_accepted_range(manifest.pixel_size_um)
    if out_of_range is not None:
        raise ValueError(
            f"annotation.yaml under {sample_folder} states a pixel size that "
            f"is not used: {out_of_range}. Correct the pixel size in "
            "annotation.yaml and import again."
        )

    pixel_size = _resolved_pixel_size(sample_folder, manifest)
    stated_by_channel = _stated_by_channel(sample_folder, manifest)
    image = _load_channel_stack(sample_folder, manifest)
    cilia_mask = np.asarray(
        tifffile.imread(manifest.masks.cilia_instance_label_map_tif)
    )
    nucleus_mask, nucleus_instance_paths = _compose_nucleus_instance_map(
        manifest, image_shape_hw=tuple(cilia_mask.shape)
    )
    parent_links = _build_parent_links(manifest)
    slide_id = derive_slide_id(sample_folder.name)

    fingerprint_paths: dict[str, Path] = {
        "nucleus_channel": sample_folder / manifest.nucleus_channel_filename,
        "cilia_channel": sample_folder / manifest.cilia_channel_filename,
        "cilia_mask": manifest.masks.cilia_instance_label_map_tif,
    }
    for path in nucleus_instance_paths:
        fingerprint_paths[f"nucleus_instance_{path.stem}"] = path
    source_fingerprint = source_fingerprint_for_paths(
        fingerprint_paths,
        fov_identity=manifest.sample_id,
    )

    channels = SampleChannels(
        assignments=(
            ChannelAssignment(
                index=0,
                marker_id=_NUCLEUS_MARKER_ID,
                marker_id_source="inferred",
                display_name=_NUCLEUS_MARKER_ID.upper(),
            ),
            ChannelAssignment(
                index=1,
                marker_id=_CILIA_MARKER_ID,
                marker_id_source="inferred",
                display_name=_CILIA_MARKER_ID.upper(),
            ),
        )
    )

    if plugin_version is None:
        from ciliascope import provenance_version

        plugin_version = provenance_version

    metadata_slots = {
        "sample_id": MetadataSlot(manifest.sample_id, "user_supplied"),
        "pixel_size_um": MetadataSlot(
            float(pixel_size.resolved.pixel_size_um), pixel_size.resolved.source
        ),
        "annotator": MetadataSlot(manifest.annotator, "annotation_manifest"),
        "slide_id": MetadataSlot(
            slide_id, "filename_regex", ANNOTATION_SLIDE_ID_RECIPE_ID
        ),
    }

    return SamplePackageWriteRequest(
        package_dir=package_dir,
        sample_id=manifest.sample_id,
        image=image,
        mask=cilia_mask,
        pixel_size_um=float(pixel_size.resolved.pixel_size_um),
        pixel_size_um_source=pixel_size.resolved.source,
        pixel_size_um_cross_checked_sources=tuple(pixel_size.cross_checked_sources),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            pixel_size.drift_warning_absolute_um_per_px
        ),
        pixel_size_um_cross_checked_stated_um_per_px=pixel_size.cross_checked_stated_um_per_px,
        pixel_size_um_stated_by_channel=stated_by_channel,
        annotator=manifest.annotator,
        annotator_source="annotation_manifest",
        slide_id=slide_id,
        slide_id_source="filename_regex",
        slide_id_source_recipe_id=ANNOTATION_SLIDE_ID_RECIPE_ID,
        sample_id_source="user_supplied",
        source_fingerprint=source_fingerprint,
        plugin_version=plugin_version,
        mask_schema="cilium-instance",
        metadata_slots=metadata_slots,
        companion_masks={"nucleus": (nucleus_mask, "nucleus-instance")},
        parent_links=parent_links,
        channels=channels,
    )


def _resolved_pixel_size(
    sample_folder: Path, manifest: AnnotationManifest
) -> PixelSizeProbeResult:
    """Resolve pixel size (µm/px) across ``annotation.yaml``, channel TIFF
    metadata/sidecars, and ``sample_metadata.yaml`` via
    :func:`ciliascope.io.calibration.pixel_size_probes.resolve_file_pixel_size`.

    Raises :exc:`CiliaScopeError` (``PIXEL_SIZE_CONFLICT``) when ``annotation.yaml``
    contradicts image calibration beyond encoding rounding, and ``ValueError`` for
    unreadable image files or malformed calibration metadata.
    """

    paths = _channel_paths(sample_folder, manifest)
    try:
        result = resolve_file_pixel_size(paths, annotation_manifest=manifest)
    except UnreadableImageFile as err:
        # The file is named once, by its name, with why it cannot be read.
        raise ValueError(f"{err.path.name} {err.reason}.") from err
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed, OSError) as err:
        raise ValueError(
            "The pixel-size metadata of the channel files in "
            f"{sample_folder.name} cannot be read as one pixel size: "
            f"{reader_reason(err)}."
        ) from err
    # The annotation.yaml's own value is among the sources and lies inside the
    # accepted range (checked before this is called), so the resolver either
    # resolves a value or raises the conflict: it never leaves none.
    return result


def _channel_paths(sample_folder: Path, manifest: AnnotationManifest) -> tuple[Path, Path]:
    """The nucleus and cilia channel files, in the order the package holds their channels."""

    return (
        sample_folder / manifest.nucleus_channel_filename,
        sample_folder / manifest.cilia_channel_filename,
    )


def _stated_by_channel(
    sample_folder: Path, manifest: AnnotationManifest
) -> dict[int, dict[str, float]]:
    """Return per-channel stated pixel sizes (µm/px) keyed by package channel index
    (``0`` nucleus, ``1`` cilia) when the channel TIFFs disagree, or ``{}`` when they
    agree. Raises ``ValueError`` on unreadable metadata.
    """

    try:
        return pixel_size_stated_by_channel(_channel_paths(sample_folder, manifest))
    except UnreadableImageFile as err:
        raise ValueError(f"{err.path.name} {err.reason}.") from err
    except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed, OSError) as err:
        raise ValueError(
            "The pixel-size metadata of the channel files in "
            f"{sample_folder.name} cannot be read: {reader_reason(err)}."
        ) from err


def _load_channel_stack(
    sample_folder: Path,
    manifest: AnnotationManifest,
) -> np.ndarray:
    """Stack the nucleus and cilia channel TIFFs into a (2, H, W) array."""

    nucleus = np.asarray(
        tifffile.imread(sample_folder / manifest.nucleus_channel_filename)
    )
    cilia = np.asarray(
        tifffile.imread(sample_folder / manifest.cilia_channel_filename)
    )
    if nucleus.ndim != 2 or cilia.ndim != 2:
        raise ValueError(
            "annotation channel TIFFs must be single-plane 2-D images; got "
            f"nucleus ndim={nucleus.ndim}, cilia ndim={cilia.ndim}"
        )
    if nucleus.shape != cilia.shape:
        raise ValueError(
            "nucleus and cilia channels have mismatched shapes: "
            f"{nucleus.shape} vs {cilia.shape}"
        )
    return np.stack([nucleus, cilia], axis=0)


def _compose_nucleus_instance_map(
    manifest: AnnotationManifest,
    *,
    image_shape_hw: tuple[int, ...],
) -> tuple[np.ndarray, list[Path]]:
    """Compose per-nucleus TIFFs into an int32 (H, W) mask and return it with the sorted
    paths. Higher IDs win overlaps. Require positive IDs and matching shapes.
    """

    instance_paths = sorted(
        manifest.masks.nuclei_instances_dir.glob("*.tif"),
        key=lambda path: int(path.stem),
    )
    if not instance_paths:
        raise ValueError(
            "nuclei_instances directory "
            f"{manifest.masks.nuclei_instances_dir} contains no per-nucleus "
            "TIFFs; a nucleus companion mask cannot be composed"
        )
    height, width = int(image_shape_hw[0]), int(image_shape_hw[1])
    composed = np.zeros((height, width), dtype=np.int32)
    for path in instance_paths:
        nucleus_id = int(path.stem)
        if nucleus_id < 1:
            raise ValueError(
                f"per-nucleus mask {path.name} has a non-positive id; "
                "instance ids must be >= 1 (0 is background)"
            )
        instance = np.asarray(tifffile.imread(path))
        if instance.shape != (height, width):
            raise ValueError(
                f"per-nucleus mask {path.name} shape {instance.shape} does not "
                f"match the cilia mask shape {(height, width)}"
            )
        composed[instance > 0] = nucleus_id
    return composed, instance_paths


def _build_parent_links(manifest: AnnotationManifest) -> tuple[ParentLink, ...]:
    """Convert ``manifest.associations`` into persistent :class:`ParentLink` records
    carrying sub-pixel ``base_row_px`` and ``base_col_px``
    (``assignment_source="annotator"`` when ``nucleus_id`` is set, else
    ``"orphan"``).
    """

    links: list[ParentLink] = []
    for association in manifest.associations:
        if association.nucleus_id is None:
            links.append(
                ParentLink(
                    cilium_id=association.cilium_id,
                    parent_nucleus_id=None,
                    scope="persistent",
                    base_inference_hash=None,
                    assignment_source="orphan",
                    base_row_px=association.base_row_px,
                    base_col_px=association.base_col_px,
                )
            )
        else:
            links.append(
                ParentLink(
                    cilium_id=association.cilium_id,
                    parent_nucleus_id=association.nucleus_id,
                    scope="persistent",
                    base_inference_hash=None,
                    assignment_source="annotator",
                    base_row_px=association.base_row_px,
                    base_col_px=association.base_col_px,
                )
            )
    return tuple(links)


__all__ = [
    "build_sample_package_write_request",
]
