"""Turn a canonical sample package into a multi-head training bundle.

:func:`sample_package_to_bundle` reads one canonical sample package off disk
into a positional tuple with the image already normalized. The frozen-corpus
loader and the nucleus-prior builder read packages through it, and the
auxiliary-target sidecar builder through its image-free part
(:func:`sample_package_instance_sources`), so every consumer sees the same
channels, masks and normalization.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    ParentLink,
)
from ciliascope.data.image_normalization import (
    DEFAULT_PERCENTILE_PARAMS,
    PER_IMAGE_PERCENTILE_SCHEME,
    apply_image_normalization,
)
from ciliascope.io.package.reader import load_sample_payload

# The only primary mask schema that carries per-cilium identity; the binary
# cilium-vs-background schema collapses every cilium to one label. The base
# head (which of a cilium's two centerline ends is the base) and the parent
# links are per cilium; see sample_package_to_bundle.
_CILIUM_INSTANCE_SCHEMA = "cilium-instance"
_NUCLEUS_COMPANION_ROLE = "nucleus"
_BACKGROUND_LABEL = 0

CiliumBundle = (
    tuple[np.ndarray, np.ndarray, np.ndarray, tuple[ParentLink, ...], str]
    | tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[ParentLink, ...],
        str,
        tuple[BasalBodyAnnotation, ...],
    ]
)


def sample_package_to_bundle(
    package_dir: str | Path,
    *,
    normalization_scheme: str = PER_IMAGE_PERCENTILE_SCHEME,
    normalization_params: Mapping[str, object] | None = None,
    include_pericentrin_channel: bool = False,
    include_basal_body_annotations: bool = False,
) -> CiliumBundle:
    """Read one canonical sample package into a conditioned-cilium bundle.

    Parameters
    ----------
    package_dir : str | Path
        The sample package folder.
    normalization_scheme : str
        The image normalization scheme; per-image percentiles by default.
    normalization_params : Mapping[str, object] | None
        Parameters of the scheme; ``None`` takes the percentile defaults.
    include_pericentrin_channel : bool
        Add a third plane, ``pericentrin``; a package without it receives a
        zero-filled plane.
    include_basal_body_annotations : bool
        Append the package's basal-body annotations as a sixth element.

    Returns
    -------
    CiliumBundle
        ``(image_chw, cilium_instances, nucleus_instances, parent_links,
        sample_id)``, with ``basal_records`` appended when requested. The
        order is relied on positionally.

    Raises
    ------
    ValueError
        If the package's primary mask schema is not ``cilium-instance``.

    Notes
    -----
    * ``image_chw``: float32, the ``(dapi, arl13b)`` channels (then
      ``pericentrin`` when requested), selected by marker identity, not
      storage order, and normalized with the same scheme the inference
      cascade applies, so the bundle the model trains on matches what it is
      served at inference;
    * ``cilium_instances``: the package's primary cilium instance mask.
      Parent-nucleus assignment and the base head are supervised per cilium
      instance, so a package whose primary mask is the binary
      cilium-vs-background schema carries no per-cilium identity for the
      parent links to key against and is rejected rather than silently
      mis-trained;
    * ``nucleus_instances``: the ground-truth nucleus companion mask, the
      supervision source for the assignment centroid, the nucleus-distance
      target, and the validation metrics; all zero when the package has no
      nucleus companion. This is distinct from the predicted nucleus *prior*
      fed as the input channel: the target uses the annotated nucleus, the
      input prior uses an out-of-fold prediction, so no nucleus ground truth
      leaks into the conditioning channel;
    * ``parent_links`` / ``sample_id``: passed through from the package.
    """
    payload = load_sample_payload(package_dir)
    package = payload.package
    _require_cilium_instance_schema(package)

    channel_indices = _conditioned_channel_indices(
        package,
        include_pericentrin_channel=include_pericentrin_channel,
    )
    return _assemble_cilium_bundle(
        payload,
        channel_indices=channel_indices,
        parent_links=tuple(package.parent_links),
        basal_records=tuple(package.basal_body_annotations),
        normalization_scheme=normalization_scheme,
        normalization_params=normalization_params,
        include_basal_body_annotations=include_basal_body_annotations,
    )


def _assemble_cilium_bundle(
    payload,
    *,
    channel_indices: tuple[int | None, ...],
    parent_links: tuple[ParentLink, ...],
    basal_records: tuple[BasalBodyAnnotation, ...],
    normalization_scheme: str,
    normalization_params: Mapping[str, object] | None,
    include_basal_body_annotations: bool,
) -> CiliumBundle:
    raw_chw = _stack_channels(
        np.asarray(payload.image, dtype=np.float32),
        channel_indices,
    )
    params = (
        dict(DEFAULT_PERCENTILE_PARAMS)
        if normalization_params is None
        else dict(normalization_params)
    )
    image_chw = apply_image_normalization(
        raw_chw, scheme=normalization_scheme, params=params
    ).astype(np.float32)

    cilium_instances, nucleus_instances = _instance_masks(payload)

    bundle = (
        image_chw,
        cilium_instances,
        nucleus_instances,
        parent_links,
        payload.package.sample_id,
    )
    if include_basal_body_annotations:
        return bundle + (basal_records,)
    return bundle


def sample_package_instance_sources(
    package_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, tuple[ParentLink, ...], str, tuple[BasalBodyAnnotation, ...]]:
    """One canonical package's instance masks and source records, without its image.

    No channel is read, so the result does not depend on which stains the
    package binds.

    Parameters
    ----------
    package_dir : str | Path
        The sample package folder.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, tuple[ParentLink, ...], str, tuple[BasalBodyAnnotation, ...]]
        ``(cilium_instances, nucleus_instances, parent_links, sample_id,
        basal_records)``, the masks and records
        :func:`sample_package_to_bundle` returns for the package, read by the
        same rules (an all-zero nucleus field when there is no nucleus
        companion).

    Raises
    ------
    ValueError
        If the package's primary mask schema is not ``cilium-instance``.
    """

    payload = load_sample_payload(package_dir)
    package = payload.package
    _require_cilium_instance_schema(package)
    cilium_instances, nucleus_instances = _instance_masks(payload)
    return (
        cilium_instances,
        nucleus_instances,
        tuple(package.parent_links),
        package.sample_id,
        tuple(package.basal_body_annotations),
    )


def _require_cilium_instance_schema(package) -> None:
    if package.mask_schema != _CILIUM_INSTANCE_SCHEMA:
        raise ValueError(
            f"sample package {package.sample_id!r} has primary mask schema "
            f"{package.mask_schema!r}, not {_CILIUM_INSTANCE_SCHEMA!r}; the "
            "per-cilium training targets need instance identity, which the "
            "binary cilium schema does not carry"
        )


def _instance_masks(payload) -> tuple[np.ndarray, np.ndarray]:
    cilium_instances = np.asarray(payload.mask)
    nucleus = payload.companion_masks.get(_NUCLEUS_COMPANION_ROLE)
    nucleus_instances = np.zeros_like(cilium_instances) if nucleus is None else np.asarray(nucleus)
    return cilium_instances, nucleus_instances


def _conditioned_channel_indices(
    package,
    *,
    include_pericentrin_channel: bool,
) -> tuple[int | None, ...]:
    dapi_index = package.channels.for_marker("dapi")[0].index
    arl13b_index = package.channels.for_marker("arl13b")[0].index
    indices: list[int | None] = [int(dapi_index), int(arl13b_index)]
    if include_pericentrin_channel:
        pericentrin = package.channels.for_marker("pericentrin")
        indices.append(None if not pericentrin else int(pericentrin[0].index))
    return tuple(indices)


def _stack_channels(image_chw: np.ndarray, indices: tuple[int | None, ...]) -> np.ndarray:
    channels: list[np.ndarray] = []
    for index in indices:
        if index is None:
            channels.append(np.zeros_like(image_chw[0], dtype=np.float32))
        else:
            channels.append(np.asarray(image_chw[index], dtype=np.float32))
    return np.ascontiguousarray(np.stack(channels, axis=0), dtype=np.float32)


def load_dapi_channel(package_dir: str | Path) -> np.ndarray:
    """Load a package's raw ``dapi`` channel as a ``(H, W)`` float32 array.

    Parameters
    ----------
    package_dir : str | Path
        The sample package folder.

    Returns
    -------
    np.ndarray
        The first channel bound to the ``dapi`` marker, float32, not
        normalized.

    Notes
    -----
    The nucleus stage predicts from the ``dapi`` channel alone (the
    Cellpose-SAM nucleus model is fine-tuned DAPI-only), so the
    out-of-fold prior generator reads just this channel. The pixels are
    raw (the nucleus runner applies its own normalization).
    """
    payload = load_sample_payload(package_dir)
    dapi_index = payload.package.channels.for_marker("dapi")[0].index
    return np.asarray(payload.image, dtype=np.float32)[dapi_index]
