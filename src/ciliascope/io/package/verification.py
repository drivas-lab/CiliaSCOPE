"""Load-time read, hash-verify, and validate primitives for sample packages.

These are the lowest layer of the package-IO stack: they read arrays straight
off the Zarr store, check their SHA-256 against the manifest, and validate the
geometric and relational invariants a canonical package must satisfy. The
reader composes them into the public load path and the semantic-validation
layer reuses them, so they depend only on the contract vocabulary and the data
primitives -- never on the higher reader, semantics, or public-API modules.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import zarr

from ciliascope.contracts.validators import validated_sample_payload_path
from ciliascope.contracts.sample_package import (
    ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    BASAL_BODY_STATUSES_WITH_COORDINATES,
    CILIUM_OBJECT_PROJECTION_POLICY,
    NUCLEUS_OBJECT_PROJECTION_POLICY,
    BasalBodyAnnotation,
    CiliumObject,
    CiliumPolyline,
    NucleusInstanceProvenance,
    NucleusObject,
    ParentLink,
    SamplePackage,
)
from ciliascope.contracts.sample_package_errors import (
    RecordNamesAbsentObject,
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import EIGHT_CONNECTIVITY, foreground_labels
from ciliascope.data.object_projection import (
    accepted_object_ids,
    derive_instance_projection,
    find_multicomponent_projection_only_label,
)
from ciliascope.data.validation import validate_mask, validate_sample_image
from ciliascope.hashing import hash_sample_array
from ciliascope.numerics.mask.morphology import fill_unresolved_interior_holes


def contained_payload_dir(
    package_dir: Path,
    payload_path: Path,
) -> Path:
    """Return the payload directory of a package, refusing one outside it.

    Parameters
    ----------
    package_dir : Path
        The sample package directory; it must exist.
    payload_path : Path
        The manifest's ``payload_path``, relative to ``package_dir``.

    Returns
    -------
    Path
        ``package_dir / payload_path``, unresolved.

    Raises
    ------
    ValueError
        From :func:`ciliascope.contracts.validators.validated_sample_payload_path`
        when ``payload_path`` is absolute or drive-qualified, is ``.``, or
        contains ``..``.
    SamplePackageSemanticError
        When either path cannot be resolved, or the payload path resolves
        outside the package directory (through a link).
    """
    payload_path = validated_sample_payload_path(payload_path)
    payload_dir = package_dir / payload_path
    try:
        package_root = package_dir.resolve(strict=True)
        resolved_payload = payload_dir.resolve(strict=False)
    except OSError as err:
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message=f"payload_path could not be resolved: {err}",
        ) from err
    if not resolved_payload.is_relative_to(package_root):
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message=(
                "payload_path must resolve inside the sample package directory; "
                f"got {payload_path}"
            ),
        )
    return payload_dir


def payload_dir_for_loaded_package(package: SamplePackage) -> Path:
    """Return the payload directory of a package read from disk.

    Parameters
    ----------
    package : SamplePackage
        A package loaded from disk, so ``root_dir`` is set.

    Returns
    -------
    Path
        :func:`contained_payload_dir` of the package's ``root_dir`` and
        ``payload_path``.

    Raises
    ------
    ValueError
        When ``package.root_dir`` is ``None``, or as :func:`contained_payload_dir`.
    SamplePackageSemanticError
        As :func:`contained_payload_dir`.
    """
    if package.root_dir is None:
        raise ValueError("sample package must have root_dir when loaded from disk")
    return contained_payload_dir(package.root_dir, package.payload_path)


def mask_schema_uses_instance_ids(mask_schema: str) -> bool:
    """Whether a mask schema id names an instance-id label image.

    An instance schema's id ends in ``-instance`` (``cilium-instance``,
    ``nucleus-instance``); every other schema holds class labels.
    """
    return str(mask_schema).endswith("-instance")


def validate_cilium_polylines(
    polylines: tuple[CiliumPolyline, ...],
    *,
    mask_schema: str,
    cilium_labels: frozenset[int],
    mask: np.ndarray,
    image_shape_hw: tuple[int, int],
    pixel_size_um: float | None,
) -> None:
    """Refuse stored centre lines inconsistent with the cilium mask.

    Parameters
    ----------
    polylines : tuple[CiliumPolyline, ...]
        The package's stored centre lines; empty and partial coverage of
        the cilia are both accepted.
    mask_schema : str
        The primary mask's schema id.
    cilium_labels : frozenset[int]
        The foreground labels of the primary cilium mask.
    mask : np.ndarray
        The primary cilium label image.
    image_shape_hw : tuple[int, int]
        Image height and width in pixels.
    pixel_size_um : float or None
        The image's pixel size, ``None`` only for an image whose pixel size
        is not yet known (see :func:`polyline_inside_pixels`).

    Raises
    ------
    ValueError
        When centre lines are present and ``mask_schema`` is not
        ``cilium-instance``; when two centre lines share a ``cilium_id``;
        when a point lies outside the image bounds; or when a point, a
        segment (sampled at half-pixel spacing) or the rasterized tube of
        width ``width_px`` leaves the pixels of its label (as given by
        :func:`polyline_inside_pixels`).
    RecordNamesAbsentObject
        When a centre line's ``label_id`` is not in ``cilium_labels``.
    """
    if polylines and mask_schema != "cilium-instance":
        raise ValueError(
            f"cilium_polylines require mask_schema 'cilium-instance', got {mask_schema!r}"
        )
    # Measurement derives centrelines from the cilium-instance mask and
    # does not read stored ``cilium_polylines`` as input, so both an
    # empty tuple and partial coverage are accepted. The checks below
    # still enforce structural consistency:
    # no duplicate cilium ids, every referenced label present on the
    # mask, every point inside its own label. A centerline is traced
    # across the interior holes of its label that the optics cannot
    # resolve at the package's pixel size, so inside means inside the
    # label or one of those holes (see `polyline_inside_pixels`).
    seen_cilium_ids: set[int] = set()
    height, width = image_shape_hw
    for polyline in polylines:
        if polyline.cilium_id in seen_cilium_ids:
            raise ValueError(f"cilium_polylines contains duplicate cilium_id={polyline.cilium_id}")
        seen_cilium_ids.add(polyline.cilium_id)
        if polyline.label_id not in cilium_labels:
            raise RecordNamesAbsentObject(
                "cilium_polylines reference label_id "
                f"{polyline.label_id}, but that label is absent from the "
                "primary cilium mask",
                plain_sentence=(
                    f"the centerline of cilium {polyline.cilium_id} names "
                    f"label {polyline.label_id}, which is not in the cilium mask"
                ),
            )
        inside = polyline_inside_pixels(
            mask, polyline.label_id, pixel_size_um=pixel_size_um
        )
        for index, (row, col) in enumerate(polyline.points):
            _require_polyline_point_inside_label(
                polyline=polyline,
                point_index=index,
                row=row,
                col=col,
                inside=inside,
                image_shape_hw=image_shape_hw,
            )
        _require_segments_inside(
            polyline=polyline,
            inside=inside,
            image_shape_hw=image_shape_hw,
        )


def validate_cilium_polyline_annotator(
    polylines: tuple[CiliumPolyline, ...],
    *,
    annotator: str | None,
) -> None:
    """Refuse stored centre lines on a package that names no annotator.

    Raises
    ------
    ValueError
        When ``polylines`` is non-empty and ``annotator`` is ``None``.
    """
    if annotator is None and polylines:
        raise ValueError("annotator is required when cilium_polylines are present")


def polyline_inside_pixels(
    mask: np.ndarray, label_id: int, *, pixel_size_um: float | None
) -> np.ndarray:
    """The pixels a stored centre line of ``label_id`` may cover.

    Parameters
    ----------
    mask : np.ndarray
        The cilium label image.
    label_id : int
        The label the centre line belongs to.
    pixel_size_um : float or None
        The image's pixel size in micrometres. ``None`` only where an
        image's records are judged before its pixel size is known (an image
        being annotated); a package always has a pixel size.

    Returns
    -------
    np.ndarray
        Boolean array of ``mask``'s shape: the label's own pixels, plus the
        pixels of its interior holes that the optics cannot resolve at
        ``pixel_size_um``
        (:func:`ciliascope.numerics.mask.morphology.fill_unresolved_interior_holes`,
        the holes a centre line is traced across) that are background (0)
        in ``mask``. With ``pixel_size_um=None``, the label's own pixels
        only.

    Notes
    -----
    A hole pixel that carries another label is not added, so a stored
    centre line never crosses another cilium, and a hole the optics
    resolve, such as the opening of a cilium curled into a loop, is not
    added either. Without a pixel size, which holes the optics cannot
    resolve is unknown, so only the label's own pixels count as inside: a
    centre line inside them is inside under any pixel size.
    """

    labels = np.asarray(mask)
    own = labels == int(label_id)
    if pixel_size_um is None:
        return own
    filled = fill_unresolved_interior_holes(own, pixel_size_um=pixel_size_um)
    return own | (filled & (labels == 0))


def _require_polyline_point_inside_label(
    *,
    polyline: CiliumPolyline,
    point_index: int,
    row: float,
    col: float,
    inside: np.ndarray,
    image_shape_hw: tuple[int, int],
) -> None:
    height, width = image_shape_hw
    if row < 0.0 or col < 0.0 or row >= height or col >= width:
        raise ValueError(
            "cilium_polylines for cilium_id "
            f"{polyline.cilium_id} have point {point_index} outside image "
            f"bounds {image_shape_hw}: ({row}, {col})"
        )
    point_row = int(round(row))
    point_col = int(round(col))
    if (
        point_row < 0
        or point_col < 0
        or point_row >= height
        or point_col >= width
        or not bool(inside[point_row, point_col])
    ):
        raise ValueError(
            "cilium_polylines for cilium_id "
            f"{polyline.cilium_id} have point {point_index} outside "
            f"label_id {polyline.label_id}: ({row}, {col})"
        )


def require_polyline_segments_inside_label(
    *,
    polyline: CiliumPolyline,
    mask: np.ndarray,
    image_shape_hw: tuple[int, int],
    pixel_size_um: float | None,
) -> None:
    """Refuse a stored centre line whose segments or tube leave its label.

    Parameters
    ----------
    polyline : CiliumPolyline
        The centre line, with the ``label_id`` it must lie inside.
    mask : np.ndarray
        The cilium label image.
    image_shape_hw : tuple[int, int]
        Image height and width in pixels.
    pixel_size_um : float or None
        As for :func:`polyline_inside_pixels`.

    Raises
    ------
    ValueError
        When a segment, sampled at half-pixel spacing, leaves the image or
        :func:`polyline_inside_pixels` of ``mask`` at ``pixel_size_um``, or
        when the centre line rasterized at its ``width_px`` does.
    """

    _require_segments_inside(
        polyline=polyline,
        inside=polyline_inside_pixels(mask, polyline.label_id, pixel_size_um=pixel_size_um),
        image_shape_hw=image_shape_hw,
    )


def _require_segments_inside(
    *,
    polyline: CiliumPolyline,
    inside: np.ndarray,
    image_shape_hw: tuple[int, int],
) -> None:
    for segment_index, (start, end) in enumerate(
        zip(polyline.points[:-1], polyline.points[1:], strict=True)
    ):
        row0, col0 = start
        row1, col1 = end
        length = float(np.hypot(row1 - row0, col1 - col0))
        sample_count = max(2, int(np.ceil(length * 2.0)) + 1)
        for sample_index, fraction in enumerate(np.linspace(0.0, 1.0, sample_count)):
            row = row0 + (row1 - row0) * float(fraction)
            col = col0 + (col1 - col0) * float(fraction)
            try:
                _require_polyline_point_inside_label(
                    polyline=polyline,
                    point_index=sample_index,
                    row=row,
                    col=col,
                    inside=inside,
                    image_shape_hw=image_shape_hw,
                )
            except ValueError as err:
                raise ValueError(
                    "cilium_polylines for cilium_id "
                    f"{polyline.cilium_id} have segment {segment_index} "
                    f"outside label_id {polyline.label_id}"
                ) from err
    _require_polyline_tube_inside_label(
        polyline=polyline,
        inside=inside,
        image_shape_hw=image_shape_hw,
    )


def _require_polyline_tube_inside_label(
    *,
    polyline: CiliumPolyline,
    inside: np.ndarray,
    image_shape_hw: tuple[int, int],
) -> None:
    from ciliascope.data.polyline_rasterization import rasterize_polylines_to_binary

    tube = rasterize_polylines_to_binary(
        (polyline,),
        mask_shape=image_shape_hw,
    )
    outside_label = tube & ~inside
    if bool(np.any(outside_label)):
        raise ValueError(
            "cilium_polylines for cilium_id "
            f"{polyline.cilium_id} have width_px {polyline.width_px} "
            f"outside label_id {polyline.label_id}"
        )


def _validate_object_mask_array(
    mask: np.ndarray,
    *,
    noun: str,
    object_id: int,
    image_shape_hw: tuple[int, int],
) -> None:
    """Validate a single per-object mask array (bool, 2-D, non-empty, connected).

    Shared by both targets; ``noun`` ("nucleus" / "cilium") selects the
    object-noun in every diagnostic message.
    """

    if mask.dtype != np.bool_:
        raise ValueError(f"{noun} object {object_id} mask must have bool dtype")
    if mask.ndim != 2:
        raise ValueError(
            f"{noun} object {object_id} mask must be 2-D, got {mask.shape}"
        )
    if tuple(mask.shape) != image_shape_hw:
        raise ValueError(
            f"{noun} object {object_id} mask shape {tuple(mask.shape)} "
            f"does not match image shape {image_shape_hw}"
        )
    if not bool(np.any(mask)):
        raise ValueError(f"{noun} object {object_id} mask must be non-empty")
    from scipy.ndimage import label as ndimage_label

    _component_labels, component_count = ndimage_label(
        mask,
        structure=EIGHT_CONNECTIVITY,
    )
    if int(component_count) != 1:
        raise ValueError(
            f"{noun} object {object_id} mask must be one connected component, "
            f"got {int(component_count)}"
        )


def normalize_object_mask_value(
    mask: BBoxMask | np.ndarray,
    *,
    noun: str,
    object_id: int,
    image_shape_hw: tuple[int, int],
) -> BBoxMask:
    """Validate one object's mask and return it as a :class:`BBoxMask`.

    Parameters
    ----------
    mask : BBoxMask or np.ndarray
        A bounding-box mask on the image canvas, or a full-canvas array.
    noun : str
        ``"cilium"`` or ``"nucleus"``, used in every error message.
    object_id : int
        The object's id, used in every error message.
    image_shape_hw : tuple[int, int]
        Image height and width in pixels.

    Returns
    -------
    BBoxMask
        ``mask`` itself when it is a :class:`BBoxMask`, otherwise the
        full-canvas array cropped to its bounding box.

    Raises
    ------
    ValueError
        When the canvas shape differs from ``image_shape_hw``, or the mask
        is not a non-empty 2-D bool array of one 8-connected component.
    """
    if isinstance(mask, BBoxMask):
        if mask.canvas_shape != image_shape_hw:
            raise ValueError(
                f"{noun} object {object_id} mask canvas shape {mask.canvas_shape} "
                f"does not match image shape {image_shape_hw}"
            )
        _validate_object_mask_dense(
            mask.dense,
            noun=noun,
            object_id=object_id,
        )
        return mask
    array = np.asarray(mask)
    _validate_object_mask_array(
        array,
        noun=noun,
        object_id=object_id,
        image_shape_hw=image_shape_hw,
    )
    return BBoxMask.from_full_canvas(
        np.ascontiguousarray(array, dtype=np.bool_),
        canvas_shape=image_shape_hw,
    )


def _validate_object_mask_dense(
    dense: np.ndarray,
    *,
    noun: str,
    object_id: int,
) -> None:
    if dense.dtype != np.bool_:
        raise ValueError(f"{noun} object {object_id} mask must have bool dtype")
    if dense.ndim != 2:
        raise ValueError(
            f"{noun} object {object_id} mask must be 2-D, got {dense.shape}"
        )
    if not bool(np.any(dense)):
        raise ValueError(f"{noun} object {object_id} mask must be non-empty")
    from scipy.ndimage import label as ndimage_label

    _component_labels, component_count = ndimage_label(
        dense,
        structure=EIGHT_CONNECTIVITY,
    )
    if int(component_count) != 1:
        raise ValueError(
            f"{noun} object {object_id} mask must be one connected component, "
            f"got {int(component_count)}"
        )


def validate_parent_links(
    parent_links: tuple[ParentLink, ...],
    *,
    cilium_ids: frozenset[int],
    companion_masks: Mapping[str, np.ndarray],
    nucleus_object_ids: frozenset[int] | None = None,
) -> None:
    """Refuse parent links that name a cilium or nucleus the package lacks.

    Parameters
    ----------
    parent_links : tuple[ParentLink, ...]
        The package's cilium-to-nucleus links.
    cilium_ids : frozenset[int]
        The ids of the image's cilia.
    companion_masks : Mapping[str, np.ndarray]
        Companion masks by role; the ``nucleus`` role is read when
        ``nucleus_object_ids`` is ``None``.
    nucleus_object_ids : frozenset[int] or None, optional
        Accepted nucleus object ids (:func:`accepted_nucleus_object_id_set`).
        When given, a link's nucleus is checked against them; when
        ``None``, against the labels of the nucleus companion mask.

    Raises
    ------
    RecordNamesAbsentObject
        When a link's ``cilium_id`` is not in ``cilium_ids``, or its
        ``parent_nucleus_id`` is not a label of the nucleus companion mask.
    ValueError
        When a link's ``parent_nucleus_id`` is not in ``nucleus_object_ids``,
        or a link names a nucleus and there is neither a nucleus object set
        nor a nucleus companion mask.

    Notes
    -----
    A link whose ``parent_nucleus_id`` is ``None`` (a cilium recorded as
    having no parent nucleus) is checked only for its cilium.
    """
    nucleus_mask = companion_masks.get("nucleus")
    nucleus_labels = (
        frozenset() if nucleus_mask is None else foreground_labels(np.asarray(nucleus_mask))
    )
    for link in parent_links:
        if link.cilium_id not in cilium_ids:
            raise RecordNamesAbsentObject(
                "parent_links reference cilium_id "
                f"{link.cilium_id}, but that id is absent from the "
                "sample's cilium records",
                plain_sentence=(
                    f"the parent link of cilium {link.cilium_id} names a cilium "
                    "that is not among the image's cilia"
                ),
            )
        if link.parent_nucleus_id is None:
            continue
        if nucleus_object_ids is not None:
            if link.parent_nucleus_id not in nucleus_object_ids:
                raise ValueError(
                    "parent_links reference parent_nucleus_id "
                    f"{link.parent_nucleus_id}, but that id is not an "
                    "accepted nucleus object"
                )
            continue
        if nucleus_mask is None:
            raise ValueError("parent_links with parent_nucleus_id require a nucleus companion mask")
        if link.parent_nucleus_id not in nucleus_labels:
            raise RecordNamesAbsentObject(
                "parent_links reference parent_nucleus_id "
                f"{link.parent_nucleus_id}, but that label is absent from "
                "the nucleus companion mask",
                plain_sentence=(
                    f"the parent link of cilium {link.cilium_id} names nucleus "
                    f"{link.parent_nucleus_id}, which is not in the nucleus mask"
                ),
            )


def validate_basal_body_annotations(
    annotations: tuple[BasalBodyAnnotation, ...],
    *,
    cilium_ids: frozenset[int],
    image_shape_hw: tuple[int, int],
) -> None:
    """Refuse basal-body records that name an absent cilium or lie off the image.

    Parameters
    ----------
    annotations : tuple[BasalBodyAnnotation, ...]
        The package's basal-body records.
    cilium_ids : frozenset[int]
        The ids of the image's cilia.
    image_shape_hw : tuple[int, int]
        Image height and width in pixels.

    Raises
    ------
    RecordNamesAbsentObject
        When a record's ``cilium_id`` is not in ``cilium_ids``.
    ValueError
        When a record whose status carries coordinates
        (``BASAL_BODY_STATUSES_WITH_COORDINATES``) has ``row_px`` at or past
        the image height or ``col_px`` at or past its width.

    Notes
    -----
    Only the upper bounds are checked here: :class:`BasalBodyAnnotation`
    itself refuses missing, negative or non-finite coordinates for a status
    that carries them.
    """
    height, width = image_shape_hw
    for annotation in annotations:
        if annotation.cilium_id not in cilium_ids:
            raise RecordNamesAbsentObject(
                "basal_body_annotations reference cilium_id "
                f"{annotation.cilium_id}, but that id is absent from the "
                "sample's cilium records",
                plain_sentence=(
                    f"the basal body of cilium {annotation.cilium_id} names a cilium "
                    "that is not among the image's cilia"
                ),
            )
        if annotation.status not in BASAL_BODY_STATUSES_WITH_COORDINATES:
            continue
        assert annotation.row_px is not None
        assert annotation.col_px is not None
        if annotation.row_px >= height or annotation.col_px >= width:
            raise ValueError(
                "basal_body_annotations for cilium_id "
                f"{annotation.cilium_id} have coordinates outside image "
                f"bounds {image_shape_hw}: "
                f"({annotation.row_px}, {annotation.col_px})"
            )


def validate_nucleus_instance_provenance(
    records: tuple[NucleusInstanceProvenance, ...],
    *,
    companion_masks: Mapping[str, np.ndarray],
    nucleus_object_ids: Iterable[int] | None = None,
) -> None:
    """Refuse nucleus provenance records that name a nucleus the package lacks.

    Parameters
    ----------
    records : tuple[NucleusInstanceProvenance, ...]
        One record per nucleus, naming where it came from.
    companion_masks : Mapping[str, np.ndarray]
        Companion masks by role; the ``nucleus`` role is read when no
        accepted nucleus object ids are given.
    nucleus_object_ids : Iterable[int] or None, optional
        Accepted nucleus object ids. When non-empty, each record's
        ``nucleus_id`` is checked against them; when ``None`` or empty,
        against the labels of the nucleus companion mask.

    Raises
    ------
    ValueError
        When a record's ``nucleus_id`` is not an accepted nucleus object id,
        is not a label of the nucleus companion mask, or there are records
        and neither object ids nor a nucleus companion mask.
    """
    if not records:
        return
    accepted_ids = frozenset(int(object_id) for object_id in (nucleus_object_ids or ()))
    if accepted_ids:
        for record in records:
            if record.nucleus_id not in accepted_ids:
                raise ValueError(
                    "nucleus_instance_provenance references nucleus_id "
                    f"{record.nucleus_id}, but that id is absent from the "
                    "accepted nucleus objects"
                )
        return
    nucleus = companion_masks.get("nucleus")
    if nucleus is None:
        raise ValueError("nucleus_instance_provenance requires a 'nucleus' companion mask")
    nucleus_labels = foreground_labels(np.asarray(nucleus))
    for record in records:
        if record.nucleus_id not in nucleus_labels:
            raise ValueError(
                "nucleus_instance_provenance references nucleus_id "
                f"{record.nucleus_id}, but that label is absent from the "
                "'nucleus' companion mask"
            )


def accepted_nucleus_object_id_set(
    nucleus_objects: tuple[NucleusObject, ...],
) -> frozenset[int] | None:
    """Accepted nucleus ids, or ``None`` when the package stores no nucleus objects.

    Parameters
    ----------
    nucleus_objects : tuple[NucleusObject, ...]
        The package's nucleus object records.

    Returns
    -------
    frozenset[int] or None
        The ids of records whose review status is
        ``ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS``, or ``None`` when
        ``nucleus_objects`` is empty. ``None`` tells the parent-link and
        provenance checks to validate against the nucleus companion label
        image instead of an object-record set.
    """

    if not nucleus_objects:
        return None
    return frozenset(
        accepted_object_ids(
            nucleus_objects,
            id_attr="nucleus_id",
            accepted_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
        )
    )


def accepted_cilium_object_id_set(
    cilium_objects: tuple[CiliumObject, ...],
) -> frozenset[int]:
    """The ids of the cilium object records whose review status is accepted.

    Empty when there are no records; unlike
    :func:`accepted_nucleus_object_id_set`, never ``None``.
    """
    return frozenset(
        accepted_object_ids(
            cilium_objects,
            id_attr="cilium_id",
            accepted_status=ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
        )
    )


def decoded_array(package: SamplePackage, what: str, read) -> np.ndarray:
    """Decode one stored array; an array that cannot be decoded is a damaged package.

    Parameters
    ----------
    package : SamplePackage
        The package the array belongs to; its ``root_dir`` names it in errors.
    what : str
        The array's path in the store (``image``, ``labels/mask``), used in
        error messages.
    read : callable
        Takes no arguments and returns the store's array node.

    Returns
    -------
    np.ndarray
        The decoded array.

    Raises
    ------
    SamplePackageSemanticError
        "stored array ``what`` is missing from the Zarr store" when the
        store does not hold it (``KeyError`` or ``NodeNotFoundError``), and
        "stored array ``what`` could not be decoded (a file of it is empty
        or cut off)" for any other non-``OSError`` failure, with the
        store's or codec's error kept as the cause.
    OSError
        Passed through unchanged: the file is unreadable, not damaged, and
        the caller words it.

    Notes
    -----
    The array store and its codecs raise errors of their own for a
    truncated or empty chunk (the Zstandard codec raises a bare
    ``RuntimeError``), and the store raises ``ValueError`` for an array
    whose ``zarr.json`` (or ``.zarray``) is cut off or is not the metadata
    it should be. Callers that must not act on a package they could not
    read catch the package errors, so every such failure is raised as one.
    Both messages are for the log: the clause a person reads is worded from
    them by :func:`ciliascope.io.package.package_faults.fault_clause`,
    which recognises these two sentences.
    """

    try:
        return np.asarray(read())
    except (KeyError, zarr.errors.NodeNotFoundError) as err:
        raise SamplePackageSemanticError(
            package_path=package.root_dir,
            message=f"stored array {what} is missing from the Zarr store",
        ) from err
    except OSError:
        raise
    except Exception as err:
        raise SamplePackageSemanticError(
            package_path=package.root_dir,
            message=(
                f"stored array {what} could not be decoded (a file of it is empty or cut off)"
            ),
        ) from err


def open_payload_group(package_path: Path, payload_dir: Path) -> zarr.Group:
    """Open a package's ``sample.zarr`` for reading; a damaged root record is a damaged package.

    Parameters
    ----------
    package_path : Path
        The package directory, named in errors.
    payload_dir : Path
        The Zarr store directory (:func:`contained_payload_dir`).

    Returns
    -------
    zarr.Group
        The store's root group, opened read-only.

    Raises
    ------
    SamplePackageSemanticError
        When the store raises ``ValueError`` because the group's own
        ``zarr.json`` (or ``.zgroup``) is cut off or does not hold group
        metadata; the store's error is kept as the cause, so a command
        reports the package-integrity refusal rather than an internal error.
    OSError
        Passed through for an absent store or a file-system failure, for
        the caller to word.
    """

    try:
        return zarr.open_group(str(payload_dir), mode="r")
    except OSError:
        raise
    except ValueError as err:
        raise SamplePackageSemanticError(
            package_path=package_path,
            message=(
                "the record zarr.json at the root of the Zarr store could not be "
                "decoded (it is empty or cut off)"
            ),
        ) from err


def load_verified_payload(
    package: SamplePackage,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Read the image and primary mask off disk and verify them against the manifest.

    Parameters
    ----------
    package : SamplePackage
        A package loaded from disk.

    Returns
    -------
    image : np.ndarray
        The image, ``(C, H, W)``, as validated by
        :func:`ciliascope.data.validation.validate_sample_image`.
    mask : np.ndarray
        The primary mask as stored on disk, validated against the image's
        height and width.
    image_sha256 : str
        Hash of the stored image bytes.
    mask_sha256 : str
        Hash of the stored mask bytes.

    Raises
    ------
    SamplePackageIntegrityError
        When either hash differs from the manifest's ``image_sha256`` or
        ``mask_sha256``.
    SamplePackageSemanticError
        When the store or either array cannot be read as stored
        (:func:`open_payload_group`, :func:`decoded_array`), or the payload
        path is outside the package.
    ValueError
        When the image or mask fails validation, or the package has no
        ``root_dir``.
    OSError
        When a file cannot be read.

    Notes
    -----
    The returned mask is the on-disk bytes. The single-8-connected-component
    invariant for instance-id masks is applied by the public load wrappers
    after the annotation-status semantic check, which derives its
    expectation from the on-disk label set.
    """

    payload_dir = payload_dir_for_loaded_package(package)
    root = open_payload_group(package.root_dir, payload_dir)
    image = decoded_array(package, "image", lambda: root["image"])
    mask = decoded_array(package, "labels/mask", lambda: root["labels"]["mask"])
    image_sha256 = hash_sample_array(image)
    mask_sha256 = hash_sample_array(mask)
    require_matching_hash(
        package_path=package.root_dir,
        field="image_sha256",
        expected_sha256=package.image_sha256,
        actual_sha256=image_sha256,
    )
    require_matching_hash(
        package_path=package.root_dir,
        field="mask_sha256",
        expected_sha256=package.mask_sha256,
        actual_sha256=mask_sha256,
    )
    image = validate_sample_image(image, expected_channels=int(image.shape[0]))
    mask = validate_mask(
        mask,
        valid_labels=set(np.unique(mask).tolist()),
        image_shape_hw=tuple(image.shape[-2:]),
    )
    return image, mask, image_sha256, mask_sha256


def load_verified_companion_masks(
    package: SamplePackage,
    *,
    image_shape_hw: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Read every declared companion mask off disk and verify it against the manifest.

    Parameters
    ----------
    package : SamplePackage
        A package loaded from disk.
    image_shape_hw : tuple[int, int]
        Image height and width each mask must match.

    Returns
    -------
    dict[str, np.ndarray]
        The on-disk masks by role, in role order; empty when the package
        declares none.

    Raises
    ------
    SamplePackageIntegrityError
        When a mask's hash differs from its manifest entry's ``sha256``.
    SamplePackageSemanticError
        When the store or a mask cannot be read as stored.
    ValueError
        When a mask is not a 2-D integer array of ``image_shape_hw``.
    OSError
        When a file cannot be read.

    Notes
    -----
    The public load wrappers apply the single-component invariant for
    instance-id masks after the semantic check.
    """

    if not package.companion_masks:
        return {}
    payload_dir = payload_dir_for_loaded_package(package)
    root = open_payload_group(package.root_dir, payload_dir)
    loaded: dict[str, np.ndarray] = {}
    for role, entry in sorted(package.companion_masks.items()):
        array = decoded_array(
            package,
            f"labels/{entry.payload_name}",
            lambda name=entry.payload_name: root["labels"][name],
        )
        actual = hash_sample_array(array)
        require_matching_hash(
            package_path=package.root_dir,
            field=f"companion_masks.{role}.sha256",
            expected_sha256=entry.sha256,
            actual_sha256=actual,
        )
        validate_mask(
            array,
            valid_labels=set(np.unique(array).tolist()),
            image_shape_hw=image_shape_hw,
        )
        loaded[role] = array
    return loaded


def _load_verified_object_masks(
    package: SamplePackage,
    *,
    objects: tuple,
    field: str,
    id_attr: str,
    noun: str,
    image_shape_hw: tuple[int, int],
) -> dict[int, BBoxMask]:
    """Load, hash-verify, and geometry-validate per-object masks from the store.

    Shared by both targets. ``field`` is the Zarr group name
    ("nucleus_objects" / "cilium_objects"), ``id_attr`` the per-object id field,
    and ``noun`` selects the object-noun in every diagnostic message.
    """

    if not objects:
        return {}
    payload_dir = payload_dir_for_loaded_package(package)
    root = open_payload_group(package.root_dir, payload_dir)
    loaded: dict[int, BBoxMask] = {}
    for obj in sorted(objects, key=lambda item: getattr(item, id_attr)):
        object_id = getattr(obj, id_attr)
        try:
            node = root[field][str(object_id)]["mask"]
        except (KeyError, FileNotFoundError) as err:
            raise SamplePackageSemanticError(
                package_path=package.root_dir,
                message=f"missing {noun} object {object_id} mask from Zarr store",
            ) from err
        try:
            array = decoded_array(package, f"{field}/{object_id}/mask", lambda node=node: node)
        except FileNotFoundError as err:
            raise SamplePackageSemanticError(
                package_path=package.root_dir,
                message=f"missing {noun} object {object_id} mask from Zarr store",
            ) from err
        actual = hash_sample_array(array)
        require_matching_hash(
            package_path=package.root_dir,
            field=f"{field}.{object_id}.mask_sha256",
            expected_sha256=obj.mask_sha256,
            actual_sha256=actual,
        )
        try:
            _validate_object_mask_array(
                array,
                noun=noun,
                object_id=object_id,
                image_shape_hw=image_shape_hw,
            )
        except ValueError as err:
            raise SamplePackageSemanticError(
                package_path=package.root_dir,
                message=str(err),
            ) from err
        canvas_bool = np.ascontiguousarray(array, dtype=np.bool_)
        loaded[object_id] = BBoxMask.from_full_canvas(
            canvas_bool, canvas_shape=image_shape_hw
        )
    return loaded


def load_verified_nucleus_object_masks(
    package: SamplePackage,
    *,
    image_shape_hw: tuple[int, int],
) -> dict[int, BBoxMask]:
    """Read, hash-verify and validate the package's nucleus object masks.

    Parameters
    ----------
    package : SamplePackage
        A package loaded from disk.
    image_shape_hw : tuple[int, int]
        Image height and width each mask must match.

    Returns
    -------
    dict[int, BBoxMask]
        One mask per nucleus object, by ``nucleus_id`` in ascending order,
        read from ``nucleus_objects/<id>/mask``; empty when the package has
        no nucleus objects.

    Raises
    ------
    SamplePackageIntegrityError
        When a mask's hash differs from its record's ``mask_sha256``.
    SamplePackageSemanticError
        When a mask is missing or cannot be decoded, or is not a non-empty
        bool array of the image's shape holding one 8-connected component.
    OSError
        When a file cannot be read for a reason other than its absence.
    """
    return _load_verified_object_masks(
        package,
        objects=package.nucleus_objects,
        field="nucleus_objects",
        id_attr="nucleus_id",
        noun="nucleus",
        image_shape_hw=image_shape_hw,
    )


def load_verified_cilium_object_masks(
    package: SamplePackage,
    *,
    image_shape_hw: tuple[int, int],
) -> dict[int, BBoxMask]:
    """Read, hash-verify and validate the package's cilium object masks.

    As :func:`load_verified_nucleus_object_masks`, for the records in
    ``cilium_objects``, keyed by ``cilium_id`` and read from
    ``cilium_objects/<id>/mask``.
    """
    return _load_verified_object_masks(
        package,
        objects=package.cilium_objects,
        field="cilium_objects",
        id_attr="cilium_id",
        noun="cilium",
        image_shape_hw=image_shape_hw,
    )


def validate_object_projection(
    *,
    objects: tuple,
    object_masks: Mapping[int, BBoxMask],
    projection: np.ndarray | None,
    base_mask: np.ndarray | None,
    policy_value: str | None,
    policy_const: str,
    policy_attr: str,
    id_attr: str,
    accepted_status: str,
    noun: str,
    projection_label: str,
    image_shape_hw: tuple[int, int],
) -> None:
    """Equality-check a stored projection against the deterministic re-derivation.

    Shared by both targets; :func:`validate_cilium_object_projection` and
    :func:`validate_nucleus_object_projection` fill in the per-target
    arguments.

    Parameters
    ----------
    objects : tuple
        The object records; nothing is checked when empty.
    object_masks : Mapping[int, BBoxMask]
        Verified object masks by object id.
    projection : np.ndarray or None
        The stored label image the object masks project onto.
    base_mask : np.ndarray or None
        Label image whose labels without accepted object records are kept
        in the re-derivation, or ``None`` for a projection derived from the
        object masks alone.
    policy_value : str or None
        The package's recorded projection policy.
    policy_const : str
        The only projection policy accepted.
    policy_attr : str
        The manifest field holding the policy, named in errors.
    id_attr : str
        The record attribute holding the object id.
    accepted_status : str
        The review status of the records that enter the projection.
    noun : str
        ``"cilium"`` or ``"nucleus"``, used in error messages.
    projection_label : str
        What the projection is called in error messages.
    image_shape_hw : tuple[int, int]
        Image height and width in pixels.

    Raises
    ------
    ValueError
        When ``policy_value`` differs from ``policy_const``, ``projection``
        is ``None``, or ``projection`` differs from
        :func:`ciliascope.data.object_projection.derive_instance_projection`
        of the accepted object masks over ``base_mask``. When it differs
        and a label outside the accepted ids has several disconnected
        components, the message names that label instead.

    Notes
    -----
    In the re-derivation a pixel two accepted objects share goes to the
    lower object id. The cilium path passes ``projection=mask`` and ``base_mask=mask`` so
    implicit non-overlap cilia from the label image are unioned in; the
    nucleus path passes ``projection=companion_masks['nucleus']`` and
    ``base_mask=None`` so the projection is purely object-mask-derived and
    a missing companion is an error.
    """

    if not objects:
        return
    if policy_value != policy_const:
        raise ValueError(
            f"{policy_attr} must be {policy_const!r} when {noun}_objects are present"
        )
    if projection is None:
        raise ValueError(f"{noun}_objects require a {projection_label}")
    accepted_masks = {
        getattr(obj, id_attr): object_masks[getattr(obj, id_attr)]
        for obj in objects
        if obj.review_status == accepted_status
    }
    expected_projection = derive_instance_projection(
        accepted_masks,
        shape=image_shape_hw,
        base_mask=base_mask,
    )
    projection_array = np.asarray(projection)
    if not np.array_equal(projection_array, expected_projection):
        # A stored projection-only label spread over two or more
        # disconnected components cannot be lifted to a single object mask
        # on load, so name the instance the annotator has to redo instead
        # of only reporting that the projection disagrees. Anything in the
        # stored projection outside the accepted object ids is
        # projection-only. Reached only after the equality check failed,
        # so this refines the message and never refuses on its own.
        offending = find_multicomponent_projection_only_label(
            projection_array, accepted_masks.keys()
        )
        if offending is not None:
            label, component_count = offending
            raise ValueError(
                f"{noun} projection-only label {label} has {component_count} "
                "disconnected components; re-annotate that instance under the "
                "current single-component model"
            )
        raise ValueError(
            f"{projection_label} does not match deterministic {noun} object projection"
        )


def validate_cilium_object_projection(
    package: SamplePackage,
    *,
    mask: np.ndarray,
    cilium_object_masks: Mapping[int, BBoxMask],
    image_shape_hw: tuple[int, int],
) -> None:
    """Check the primary cilium mask against its cilium object masks.

    :func:`validate_object_projection` with the primary mask as both the
    projection and the base, the policy ``CILIUM_OBJECT_PROJECTION_POLICY``
    and the accepted status ``ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS``; it
    raises ``ValueError`` as that function does.
    """
    validate_object_projection(
        objects=package.cilium_objects,
        object_masks=cilium_object_masks,
        projection=mask,
        base_mask=mask,
        policy_value=package.cilium_object_projection_policy,
        policy_const=CILIUM_OBJECT_PROJECTION_POLICY,
        policy_attr="cilium_object_projection_policy",
        id_attr="cilium_id",
        accepted_status=ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
        noun="cilium",
        projection_label="primary cilium projection",
        image_shape_hw=image_shape_hw,
    )


def validate_nucleus_object_projection(
    package: SamplePackage,
    *,
    companion_masks: Mapping[str, np.ndarray],
    nucleus_object_masks: Mapping[int, BBoxMask],
    image_shape_hw: tuple[int, int],
) -> None:
    """Check the nucleus companion mask against the nucleus object masks.

    :func:`validate_object_projection` with the ``nucleus`` companion mask
    as the projection and no base, the policy
    ``NUCLEUS_OBJECT_PROJECTION_POLICY`` and the accepted status
    ``ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS``; it raises ``ValueError`` as
    that function does, including when nucleus objects exist and the
    companion mask does not.
    """
    validate_object_projection(
        objects=package.nucleus_objects,
        object_masks=nucleus_object_masks,
        projection=companion_masks.get("nucleus"),
        base_mask=None,
        policy_value=package.nucleus_object_projection_policy,
        policy_const=NUCLEUS_OBJECT_PROJECTION_POLICY,
        policy_attr="nucleus_object_projection_policy",
        id_attr="nucleus_id",
        accepted_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
        noun="nucleus",
        projection_label="nucleus companion projection",
        image_shape_hw=image_shape_hw,
    )


def require_matching_hash(
    *,
    package_path: Path,
    field: str,
    expected_sha256: str,
    actual_sha256: str,
) -> None:
    """Refuse a stored array or record whose hash differs from the manifest.

    Raises
    ------
    SamplePackageIntegrityError
        When ``actual_sha256`` differs from ``expected_sha256``, naming the
        package, the manifest ``field`` and both digests.
    """
    if actual_sha256 != expected_sha256:
        raise SamplePackageIntegrityError(
            package_path=package_path,
            field=field,
            expected_sha256=expected_sha256,
            actual_sha256=actual_sha256,
        )
