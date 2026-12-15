"""OME-NGFF Zarr payload writer backing
:class:`~ciliascope.contracts.sample_payload.SamplePayload` and in-place pixel-size
attribute updates.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from time import sleep

import numpy as np
import zarr

from ciliascope.contracts.sample_package import CiliumPolyline
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.io.package.cilium_polyline_store import write_cilium_polyline_group

_ZARR_METADATA_RETRY_DELAYS_S = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)


def _update_root_attributes(root, payload_dir: Path, attributes: Mapping[str, object]) -> None:
    """Update ``root.attrs`` and remove leftover ``zarr.*.partial`` files in
    ``payload_dir``, retrying ``PermissionError`` with exponential backoff across
    transient Windows scanner locks before re-raising.
    """

    for attempt in range(len(_ZARR_METADATA_RETRY_DELAYS_S) + 1):
        try:
            root.attrs.update(attributes)
            break
        except PermissionError:
            if attempt == len(_ZARR_METADATA_RETRY_DELAYS_S):
                raise
            sleep(_ZARR_METADATA_RETRY_DELAYS_S[attempt])

    for partial in sorted(payload_dir.glob("zarr.*.partial")):
        for attempt in range(len(_ZARR_METADATA_RETRY_DELAYS_S) + 1):
            try:
                partial.unlink(missing_ok=True)
                break
            except PermissionError:
                if attempt == len(_ZARR_METADATA_RETRY_DELAYS_S):
                    raise
                sleep(_ZARR_METADATA_RETRY_DELAYS_S[attempt])



def set_payload_pixel_size(payload_dir: Path, pixel_size_um: float) -> None:
    """Update OME-NGFF spatial scales and the pixel size attribute (µm/px) in place.
    Leave channel scales and arrays untouched.
    """

    root = zarr.open_group(str(payload_dir), mode="a")
    attributes = dict(root.attrs)
    value = float(pixel_size_um)
    multiscales = []
    for multiscale in attributes.get("multiscales") or ():
        multiscale = dict(multiscale)
        spatial = [
            index
            for index, axis in enumerate(multiscale.get("axes") or ())
            if isinstance(axis, Mapping) and axis.get("type") == "space"
        ]
        datasets = []
        for dataset in multiscale.get("datasets") or ():
            dataset = dict(dataset)
            transforms = []
            for transform in dataset.get("coordinateTransformations") or ():
                transform = dict(transform)
                if transform.get("type") == "scale":
                    scale = list(transform["scale"])
                    for index in spatial:
                        scale[index] = value
                    transform["scale"] = scale
                transforms.append(transform)
            dataset["coordinateTransformations"] = transforms
            datasets.append(dataset)
        multiscale["datasets"] = datasets
        multiscales.append(multiscale)
    ciliascope = dict(attributes.get("ciliascope") or {})
    ciliascope["pixel_size_um"] = value
    _update_root_attributes(
        root, Path(payload_dir), {"multiscales": multiscales, "ciliascope": ciliascope}
    )

def _write_payload(
    payload_dir: Path,
    *,
    image: np.ndarray,
    mask: np.ndarray,
    pixel_size_um: float,
    companion_masks: Mapping[str, np.ndarray] | None = None,
    cilium_polylines: tuple[CiliumPolyline, ...] = (),
    cilium_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None,
    nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None,
) -> None:
    """Write a fresh OME-NGFF 0.4 Zarr store at ``payload_dir``, overwriting any
    existing store.

    Writes ``image``, ``labels/mask``, companion masks under ``labels/<role>``,
    optional full-canvas bool masks under ``{cilium,nucleus}_objects/<id>/mask`` in
    ascending id order, cilium polylines, and root attributes for ``(c, y, x)`` axes
    scaled ``[1.0, pixel_size_um, pixel_size_um]`` in micrometres plus ``ciliascope``
    metadata.
    """
    root = zarr.open_group(str(payload_dir), mode="w")
    root.create_array("image", data=np.asarray(image))
    labels = root.create_group("labels")
    labels.create_array("mask", data=np.asarray(mask))
    for role, array in dict(companion_masks or {}).items():
        labels.create_array(role, data=np.asarray(array))
    if cilium_object_masks:
        objects_group = root.create_group("cilium_objects")
        for cilium_id, array in sorted(
            dict(cilium_object_masks).items(),
            key=lambda item: int(item[0]),
        ):
            canvas_bool = (
                array.to_full_canvas()
                if isinstance(array, BBoxMask)
                else np.asarray(array, dtype=np.bool_)
            )
            object_group = objects_group.create_group(str(int(cilium_id)))
            object_group.create_array("mask", data=canvas_bool)
    if nucleus_object_masks:
        objects_group = root.create_group("nucleus_objects")
        for nucleus_id, array in sorted(
            dict(nucleus_object_masks).items(),
            key=lambda item: int(item[0]),
        ):
            canvas_bool = (
                array.to_full_canvas()
                if isinstance(array, BBoxMask)
                else np.asarray(array, dtype=np.bool_)
            )
            object_group = objects_group.create_group(str(int(nucleus_id)))
            object_group.create_array("mask", data=canvas_bool)
    write_cilium_polyline_group(root, cilium_polylines)
    _update_root_attributes(
        root,
        payload_dir,
        {
            "multiscales": [
                {
                    "version": "0.4",
                    "name": "image",
                    "datasets": [
                        {
                            "path": "image",
                            "coordinateTransformations": [
                                {
                                    "type": "scale",
                                    "scale": [
                                        1.0,
                                        float(pixel_size_um),
                                        float(pixel_size_um),
                                    ],
                                }
                            ],
                        }
                    ],
                    "axes": [
                        {"name": "c", "type": "channel"},
                        {"name": "y", "type": "space", "unit": "micrometer"},
                        {"name": "x", "type": "space", "unit": "micrometer"},
                    ],
                }
            ],
            "ciliascope": {
                "pixel_size_um": float(pixel_size_um),
                "label_path": "labels/mask",
            },
        },
    )
