"""Write canonical per-sample annotation packages."""

from __future__ import annotations

from ciliascope.errors import InputRefusal

import shutil
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ciliascope.contracts.channels import SampleChannels, SpecOverrides
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.nucleus_size_filter import NucleusSizeFilterRecord
from ciliascope.contracts.metadata_slots import (
    MISSING_METADATA_VALUE,
    MetadataSlot,
)
from ciliascope.contracts.provenance import (
    MetadataSource,
    PixelSizeSource,
)
from ciliascope.contracts.sample_package import (
    ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    CILIUM_OBJECT_PROJECTION_POLICY,
    NUCLEUS_OBJECT_PROJECTION_POLICY,
    BasalBodyAnnotation,
    CiliumObject,
    CiliumPolyline,
    DerivedMetadataEntry,
    ImportedPredictionSource,
    MaskEntry,
    NucleusInstanceProvenance,
    NucleusObject,
    ObjectCardinality,
    ParentLink,
    ProducingModelIdentity,
    SampleAnnotationStatus,
    SamplePackage,
    parent_links_for_a_field_without_nuclei,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import foreground_labels
from ciliascope.data.validation import validate_mask, validate_sample_image
from ciliascope.hashing import hash_bbox_as_full_canvas, hash_sample_array
from ciliascope.io.calibration.pixel_size_calibration import (
    pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_source_label
from ciliascope.io.package import verification as package_verification
from ciliascope.knowledge.declared_markers import (
    local_declared_markers,
    package_marker_entries_to_carry,
)
from ciliascope.knowledge.markers import MarkerLibraryEntry


def write_sample_package(
    *,
    package_dir: str | Path,
    payload_path: str | Path = Path("sample.zarr"),
    sample_id: str,
    image: np.ndarray,
    mask: np.ndarray,
    pixel_size_um: float,
    pixel_size_um_source: PixelSizeSource,
    annotator: str,
    slide_id: str | None,
    sample_id_source: MetadataSource | None = None,
    sample_id_source_recipe_id: str | None = None,
    annotator_source: MetadataSource | None = None,
    annotator_source_recipe_id: str | None = None,
    slide_id_source: MetadataSource | None = None,
    slide_id_source_recipe_id: str | None = None,
    source_fingerprint: str,
    plugin_version: str | None,
    mask_schema: str,
    metadata_slots: Mapping[str, MetadataSlot] | None = None,
    companion_masks: Mapping[str, tuple[np.ndarray, str]] | None = None,
    parent_links: Iterable[ParentLink] | None = None,
    cilium_polylines: Iterable[CiliumPolyline] | None = None,
    cilium_objects: Iterable[CiliumObject] | None = None,
    cilium_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None,
    nucleus_objects: Iterable[NucleusObject] | None = None,
    nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray] | None = None,
    basal_body_annotations: Iterable[BasalBodyAnnotation] | None = None,
    channels: SampleChannels | None = None,
    spec_overrides: SpecOverrides | None = None,
    overlay_derived: bool = False,
    overlay_source_planes: tuple[int, ...] | None = None,
    overlay_source_plane_count: int | None = None,
    confirmed_no_cilia: bool = False,
    confirmed_no_nuclei: bool = False,
    object_cardinality: ObjectCardinality = "one_per_nucleus",
    annotation_status_override: SampleAnnotationStatus | None = None,
    prediction_source_model_ids: Mapping[str, str | None] | None = None,
    prediction_source_model_identities: (
        Mapping[str, ProducingModelIdentity] | None
    ) = None,
    imported_prediction_sources: (
        Mapping[str, ImportedPredictionSource | Mapping[str, object]] | None
    ) = None,
    nucleus_instance_provenance: Iterable[NucleusInstanceProvenance] | None = None,
    cilium_length_bounds: CiliumLengthBoundsReport | None = None,
    cilium_length_bounds_objects_edited_by_hand: bool | None = None,
    nucleus_size_filter: NucleusSizeFilterRecord | None = None,
    derived_from_sample_id: str | None = None,
    derived_from_sample_fingerprint: str | None = None,
    derivation_id: str | None = None,
    derived_metadata: Mapping[str, DerivedMetadataEntry] | None = None,
    pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...] = (),
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None,
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] | None = None,
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] | None = None,
    carried_marker_entries: Iterable[MarkerLibraryEntry] = (),
    source_lab: str | None = None,
) -> SamplePackage:
    """Write a sample manifest plus a zarr payload directory.

    Every input is validated before anything is written; a failure while
    writing removes the ``sample.yaml`` and payload written so far, and the
    package directory when this call created it.

    Parameters
    ----------
    package_dir : str | Path
        The package directory; created if missing, otherwise it must be an
        empty directory.
    payload_path : str | Path
        The payload Zarr store, relative to ``package_dir`` and contained
        in it.
    sample_id, slide_id, annotator : str, str | None, str
        Identity values. Each value must arrive with the source it came
        from (the matching ``*_source`` argument or ``metadata_slots``);
        the writer never supplies one.
    sample_id_source, annotator_source, slide_id_source : MetadataSource | None
        Where each identity value came from.
    sample_id_source_recipe_id, annotator_source_recipe_id, slide_id_source_recipe_id : str | None
        The derivation rule that produced each value, where one did.
    image : np.ndarray
        The ``(C, Y, X)`` image stack.
    mask : np.ndarray
        The primary instance mask, the shape of one image plane. When
        ``cilium_objects`` are given, it becomes their deterministic
        projection over this base mask.
    pixel_size_um : float
        Pixel size in micrometres per pixel.
    pixel_size_um_source : PixelSizeSource
        Where the pixel size came from.
    source_fingerprint : str
        Digest of the source files the package was built from.
    plugin_version : str | None
        The CiliaSCOPE version that writes the package.
    mask_schema : str
        Schema id of the primary mask.
    metadata_slots : Mapping[str, MetadataSlot] | None
        Values with sources for the identity fields, ``pixel_size_um``,
        ``experiment_id`` and the optional metadata fields (microscope,
        protocol, cell line, condition, replicate, position, objective,
        acquisition date, glucose in mM, insulin in nM). A slot for an
        identity field or the pixel size must agree with its argument.
    companion_masks : Mapping[str, tuple[np.ndarray, str]] | None
        Role to ``(array, schema_id)``; each array has the shape of one
        image plane.
    parent_links, cilium_polylines, basal_body_annotations : Iterable | None
        Annotation records, validated against the masks and cilium ids.
    cilium_objects, nucleus_objects : Iterable | None
        Accepted per-object records; each needs a mask in the matching
        ``*_object_masks`` with the same ids. Their masks' digests are
        recomputed here.
    cilium_object_masks, nucleus_object_masks : Mapping[int, BBoxMask | np.ndarray] | None
        Per-object masks, keyed by object id.
    channels : SampleChannels | None
        One assignment per image channel; ``None`` writes an empty set.
    spec_overrides : SpecOverrides | None
        Stored as given; ``None`` writes the defaults.
    overlay_derived, overlay_source_planes, overlay_source_plane_count : bool, tuple[int, ...] | None, int | None
        Whether the channels were split from a packed overlay, and from
        which planes of how many.
    confirmed_no_cilia : bool
        The annotator's statement that the field holds no cilia; recorded
        only when the mask indeed holds no cilium label.
    confirmed_no_nuclei : bool
        The annotator's statement that the field holds no nuclei (see
        Notes).
    object_cardinality : ObjectCardinality
        Cilia per nucleus: ``"one_per_nucleus"`` or
        ``"multiple_per_nucleus"``.
    annotation_status_override : SampleAnnotationStatus | None
        Only for derived packages; a canonical package's status is derived
        from its masks and annotations.
    prediction_source_model_ids, prediction_source_model_identities, imported_prediction_sources : Mapping | None
        The models, or imported files, that produced masks, by mask role.
    nucleus_instance_provenance : Iterable[NucleusInstanceProvenance] | None
        Per-nucleus provenance, validated against the nucleus mask.
    cilium_length_bounds, cilium_length_bounds_objects_edited_by_hand, nucleus_size_filter : optional
        Records of the post-processing filters the masks passed through,
        stored as given.
    derived_from_sample_id, derived_from_sample_fingerprint, derivation_id, derived_metadata : optional
        Lineage of a package derived from another sample; a non-``None``
        ``derived_from_sample_id`` makes the package derived.
    pixel_size_um_cross_checked_sources : tuple[PixelSizeSource, ...]
        Other sources the pixel size was compared with.
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px : float | None
        Largest difference from those sources, in µm/px, when it exceeded
        their rounding.
    pixel_size_um_cross_checked_stated_um_per_px : Mapping[str, float] | None
        What each cross-checked source stated, in µm/px.
    pixel_size_um_stated_by_channel : Mapping[int, Mapping[str, float]] | None
        What each channel file stated, by channel position, when the
        channel files do not state one pixel size.
    carried_marker_entries : Iterable[MarkerLibraryEntry]
        Marker definitions the package being saved again or derived from
        carried.
    source_lab : str | None
        The lab that sent the package, carried over when a package that
        names one is saved again or derived from; ``None`` writes no lab.

    Returns
    -------
    SamplePackage
        The manifest as written.

    Raises
    ------
    InputRefusal
        If the pixel size is outside the accepted range or ``mask`` is
        ``None``; its subclass ``CarriedMarkerDefinitionRefused`` if a
        carried marker definition cannot be read or conflicts with this
        machine's.
    ValueError
        If the image is not 3-D or fails validation, ``channels`` does not
        match the channel count, a mask fails validation, a companion mask
        has no array, the field is stated to hold no nuclei but carries
        nucleus objects or a nucleus label, a ``nucleus`` companion mask
        differs from the projection of the nucleus objects, object records
        and masks disagree or an object is not accepted, an annotation
        record fails validation, ``annotation_status_override`` is given
        for a canonical package, a metadata slot is unknown, empty or
        conflicts with its argument, or a value has no source.
    TypeError
        If a companion mask is not an ``(array, schema_id)`` tuple or a
        metadata slot is not a :class:`MetadataSlot`.
    FileExistsError
        If ``package_dir`` exists and is not an empty directory.

    Notes
    -----
    The manifest carries the definition of every bound marker the built-in
    marker library does not define, taken from this machine's marker library
    (built-in, then the user's own) and from ``carried_marker_entries``. A
    carried definition that differs from this machine's is refused rather
    than resolved either way; a bound marker neither defines is written
    without one, and training refuses the package until it is declared.

    A pixel size outside the accepted range is refused before anything is
    written. Each way of stating a pixel size refuses such a value where it
    is stated; this is the one place every package passes through, so a
    value that reached it by any other way is not stored either.

    ``confirmed_no_nuclei`` records the annotator's statement that the field
    of view holds no nuclei. The package then carries an empty nucleus mask
    (written here when none is given) and every cilium as an orphan; a
    nucleus mask holding a label, or nucleus objects, contradict the
    statement and are refused.
    """

    if isinstance(pixel_size_um, (int, float)) and pixel_size_um > 0:
        # Zero, negative and non-numeric values are refused further on, by
        # the manifest's own check, in its words.
        out_of_range = pixel_size_outside_accepted_range(pixel_size_um)
        if out_of_range is not None:
            raise InputRefusal(
                f"sample {sample_id} is not written: {out_of_range} (its "
                f"pixel size, from {pixel_size_source_label(pixel_size_um_source)}); "
                "state the pixel size of the image in µm/px."
            )

    image_array = np.asarray(image)
    if image_array.ndim != 3:
        raise ValueError(f"expected image shape (C, Y, X), got {image_array.shape}")
    image = validate_sample_image(
        image_array,
        expected_channels=int(image_array.shape[0]),
    )
    if channels is not None and len(channels) != int(image.shape[0]):
        raise ValueError(
            "channels length "
            f"{len(channels)} does not match image channel count "
            f"{int(image.shape[0])}"
        )

    if mask is None:
        raise InputRefusal(
            "a cilium mask is required to write a sample package; "
            "draw or find cilia in this image before saving it."
        )
    mask = np.asarray(mask)
    validate_mask(
        mask,
        valid_labels=set(np.unique(mask).tolist()),
        image_shape_hw=tuple(image.shape[-2:]),
    )
    cilium_objects_tuple, cilium_object_mask_arrays = (
        _normalize_cilium_object_write_inputs(
            tuple(cilium_objects or ()),
            cilium_object_masks=cilium_object_masks,
            image_shape_hw=tuple(image.shape[-2:]),
        )
    )
    if cilium_objects_tuple:
        from ciliascope.data.cilium_object_projection import (
            derive_cilium_instance_projection,
        )

        mask = derive_cilium_instance_projection(
            cilium_object_mask_arrays,
            shape=tuple(image.shape[-2:]),
            base_mask=mask,
        )
    cilium_labels = foreground_labels(mask)

    companion_arrays: dict[str, np.ndarray] = {}
    companion_entries: dict[str, MaskEntry] = {}
    for role, value in dict(companion_masks or {}).items():
        if not isinstance(value, tuple) or len(value) != 2:
            raise TypeError(
                f"companion_masks[{role!r}] must be a (array, schema_id) tuple, "
                f"got {type(value).__name__}"
            )
        array, schema_id = value
        if array is None:
            raise ValueError(f"companion_masks[{role!r}] has no mask array")
        array = np.asarray(array)
        validate_mask(
            array,
            valid_labels=set(np.unique(array).tolist()),
            image_shape_hw=tuple(image.shape[-2:]),
        )
        companion_arrays[role] = array
        companion_entries[role] = MaskEntry(
            role=role,
            schema_id=schema_id,
            sha256=hash_sample_array(array),
            payload_name=role,
        )
    if confirmed_no_nuclei:
        if nucleus_objects:
            raise ValueError(
                f"sample {sample_id} is stated to hold no nuclei but carries nucleus objects"
            )
        if "nucleus" not in companion_arrays:
            empty_nucleus = np.zeros(tuple(image.shape[-2:]), dtype=np.uint16)
            companion_arrays["nucleus"] = empty_nucleus
            companion_entries["nucleus"] = MaskEntry(
                role="nucleus",
                schema_id="nucleus-instance",
                sha256=hash_sample_array(empty_nucleus),
                payload_name="nucleus",
            )
        elif foreground_labels(companion_arrays["nucleus"]):
            raise ValueError(
                f"sample {sample_id} is stated to hold no nuclei but its nucleus "
                "mask holds a nucleus"
            )
    nucleus_objects_tuple, nucleus_object_mask_arrays = (
        _normalize_nucleus_object_write_inputs(
            tuple(nucleus_objects or ()),
            nucleus_object_masks=nucleus_object_masks,
            image_shape_hw=tuple(image.shape[-2:]),
        )
    )
    if nucleus_objects_tuple:
        from ciliascope.data.nucleus_object_projection import (
            derive_nucleus_instance_projection,
        )

        nucleus_projection = derive_nucleus_instance_projection(
            nucleus_object_mask_arrays,
            shape=tuple(image.shape[-2:]),
        )
        if "nucleus" in companion_arrays and not np.array_equal(
            companion_arrays["nucleus"],
            nucleus_projection,
        ):
            raise ValueError(
                "provided companion_masks['nucleus'] does not match the "
                "deterministic projection of accepted nucleus objects"
            )
        companion_arrays["nucleus"] = nucleus_projection
        companion_entries["nucleus"] = MaskEntry(
            role="nucleus",
            schema_id="nucleus-instance",
            sha256=hash_sample_array(nucleus_projection),
            payload_name="nucleus",
        )
    channels_value = channels if channels is not None else SampleChannels()
    spec_overrides_value = spec_overrides if spec_overrides is not None else SpecOverrides()
    parent_links_tuple = tuple(parent_links or ())
    cilium_polylines_tuple = tuple(cilium_polylines or ())
    basal_body_annotations_tuple = tuple(basal_body_annotations or ())
    package_verification.validate_cilium_polylines(
        cilium_polylines_tuple,
        mask_schema=mask_schema,
        cilium_labels=cilium_labels,
        mask=mask,
        image_shape_hw=tuple(image.shape[-2:]),
        pixel_size_um=float(pixel_size_um),
    )
    package_verification.validate_cilium_polyline_annotator(
        cilium_polylines_tuple,
        annotator=annotator,
    )
    cilium_ids = (
        frozenset(polyline.cilium_id for polyline in cilium_polylines_tuple)
        if cilium_polylines_tuple
        else cilium_labels
    )
    if cilium_objects_tuple:
        cilium_ids = frozenset(cilium_ids) | package_verification.accepted_cilium_object_id_set(
            cilium_objects_tuple
        )
    if confirmed_no_nuclei:
        parent_links_tuple = parent_links_for_a_field_without_nuclei(
            parent_links_tuple, cilium_ids
        )
    package_verification.validate_parent_links(
        parent_links_tuple,
        cilium_ids=cilium_ids,
        companion_masks=companion_arrays,
        nucleus_object_ids=package_verification.accepted_nucleus_object_id_set(nucleus_objects_tuple),
    )
    package_verification.validate_basal_body_annotations(
        basal_body_annotations_tuple,
        cilium_ids=cilium_ids,
        image_shape_hw=tuple(image.shape[-2:]),
    )
    nucleus_instance_provenance_tuple = tuple(nucleus_instance_provenance or ())
    package_verification.validate_nucleus_instance_provenance(
        nucleus_instance_provenance_tuple,
        companion_masks=companion_arrays,
        nucleus_object_ids=package_verification.accepted_nucleus_object_id_set(
            nucleus_objects_tuple
        ),
    )
    is_derived_package = derived_from_sample_id is not None
    if is_derived_package:
        annotation_status = annotation_status_override
    else:
        if annotation_status_override is not None:
            raise ValueError(
                "annotation_status_override is only valid for derived packages; "
                "canonical packages derive annotation_status from persisted masks "
                "and annotations"
            )
        from ciliascope.contracts.annotation_status import derive_annotation_status

        annotation_status = derive_annotation_status(
            cilium_labels=cilium_labels,
            cilium_ids=cilium_ids,
            companion_masks=companion_arrays,
            parent_links=parent_links_tuple,
            basal_body_annotations=basal_body_annotations_tuple,
            confirmed_no_nuclei=bool(confirmed_no_nuclei),
        )

    package_dir = Path(package_dir)
    payload_path = Path(payload_path)
    slots = _writer_metadata_slots(
        metadata_slots,
        sample_id=sample_id,
        slide_id=slide_id,
        sample_id_source=sample_id_source,
        sample_id_source_recipe_id=sample_id_source_recipe_id,
        annotator_source=annotator_source,
        annotator_source_recipe_id=annotator_source_recipe_id,
        slide_id_source=slide_id_source,
        slide_id_source_recipe_id=slide_id_source_recipe_id,
        annotator=annotator,
        pixel_size_um=float(pixel_size_um),
        pixel_size_um_source=pixel_size_um_source,
    )
    sample_id = str(slots["sample_id"].value)
    slide_id = None if slots["slide_id"].value is None else str(slots["slide_id"].value)
    annotator = None if slots["annotator"].value is None else str(slots["annotator"].value)
    pixel_size_um = float(slots["pixel_size_um"].value)

    marker_entries = package_marker_entries_to_carry(
        (assignment.marker_id for assignment in channels_value),
        local_declared_markers().with_package_entries(
            tuple(carried_marker_entries), package=f"sample {sample_id}"
        ),
    )

    package = SamplePackage(
        sample_id=slots["sample_id"].value,
        payload_path=payload_path,
        pixel_size_um=slots["pixel_size_um"].value,
        pixel_size_um_source=slots["pixel_size_um"].source,
        pixel_size_um_cross_checked_sources=tuple(pixel_size_um_cross_checked_sources),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            None
            if pixel_size_um_cross_check_drift_warning_absolute_um_per_px is None
            else float(pixel_size_um_cross_check_drift_warning_absolute_um_per_px)
        ),
        pixel_size_um_cross_checked_stated_um_per_px=dict(pixel_size_um_cross_checked_stated_um_per_px or {}),
        pixel_size_um_stated_by_channel=dict(pixel_size_um_stated_by_channel or {}),
        annotator=slots["annotator"].value,
        annotator_source=slots["annotator"].source,
        annotator_source_recipe_id=slots["annotator"].source_recipe_id,
        slide_id=slots["slide_id"].value,
        slide_id_source=slots["slide_id"].source,
        slide_id_source_recipe_id=slots["slide_id"].source_recipe_id,
        sample_id_source=slots["sample_id"].source,
        sample_id_source_recipe_id=slots["sample_id"].source_recipe_id,
        experiment_id=slots["experiment_id"].value,
        experiment_id_source=slots["experiment_id"].source,
        experiment_id_source_recipe_id=slots["experiment_id"].source_recipe_id,
        image_sha256=hash_sample_array(image),
        mask_sha256=hash_sample_array(mask),
        source_fingerprint=source_fingerprint,
        plugin_version=plugin_version,
        mask_schema=mask_schema,
        companion_masks=companion_entries,
        parent_links=parent_links_tuple,
        cilium_polylines=cilium_polylines_tuple,
        cilium_objects=cilium_objects_tuple,
        cilium_object_projection_policy=(
            CILIUM_OBJECT_PROJECTION_POLICY if cilium_objects_tuple else None
        ),
        nucleus_objects=nucleus_objects_tuple,
        nucleus_object_projection_policy=(
            NUCLEUS_OBJECT_PROJECTION_POLICY if nucleus_objects_tuple else None
        ),
        basal_body_annotations=basal_body_annotations_tuple,
        annotation_status=annotation_status,
        channels=channels_value,
        spec_overrides=spec_overrides_value,
        overlay_derived=bool(overlay_derived),
        # Record the true-negative confirmation only when the package genuinely
        # holds no cilia. The Save-tab flag is the annotator's intent; the mask
        # is the truth. Clamping here keeps the manifest from ever claiming
        # "confirmed no cilia" alongside an actual cilium label, no matter what
        # stale UI state reached the writer.
        confirmed_no_cilia=bool(confirmed_no_cilia) and not cilium_labels,
        confirmed_no_nuclei=bool(confirmed_no_nuclei),
        marker_entries=marker_entries,
        source_lab=source_lab,
        object_cardinality=object_cardinality,
        overlay_source_planes=(
            tuple(overlay_source_planes)
            if overlay_source_planes is not None
            else None
        ),
        overlay_source_plane_count=overlay_source_plane_count,
        prediction_source_model_ids=dict(prediction_source_model_ids or {}),
        prediction_source_model_identities=dict(
            prediction_source_model_identities or {}
        ),
        imported_prediction_sources=dict(imported_prediction_sources or {}),
        nucleus_instance_provenance=nucleus_instance_provenance_tuple,
        cilium_length_bounds=cilium_length_bounds,
        cilium_length_bounds_objects_edited_by_hand=cilium_length_bounds_objects_edited_by_hand,
        nucleus_size_filter=nucleus_size_filter,
        derived_from_sample_id=derived_from_sample_id,
        derived_from_sample_fingerprint=derived_from_sample_fingerprint,
        derivation_id=derivation_id,
        derived_metadata=dict(derived_metadata or {}),
        microscope=slots["microscope"].value,
        microscope_source=slots["microscope"].source,
        microscope_source_recipe_id=slots["microscope"].source_recipe_id,
        protocol=slots["protocol"].value,
        protocol_source=slots["protocol"].source,
        protocol_source_recipe_id=slots["protocol"].source_recipe_id,
        cell_line=slots["cell_line"].value,
        cell_line_source=slots["cell_line"].source,
        cell_line_source_recipe_id=slots["cell_line"].source_recipe_id,
        condition=slots["condition"].value,
        condition_source=slots["condition"].source,
        condition_source_recipe_id=slots["condition"].source_recipe_id,
        replicate=slots["replicate"].value,
        replicate_source=slots["replicate"].source,
        replicate_source_recipe_id=slots["replicate"].source_recipe_id,
        position=slots["position"].value,
        position_source=slots["position"].source,
        position_source_recipe_id=slots["position"].source_recipe_id,
        objective=slots["objective"].value,
        objective_source=slots["objective"].source,
        objective_source_recipe_id=slots["objective"].source_recipe_id,
        acquisition_date=slots["acquisition_date"].value,
        acquisition_date_source=slots["acquisition_date"].source,
        acquisition_date_source_recipe_id=slots["acquisition_date"].source_recipe_id,
        glucose_mM=slots["glucose_mM"].value,
        glucose_mM_source=slots["glucose_mM"].source,
        glucose_mM_source_recipe_id=slots["glucose_mM"].source_recipe_id,
        insulin_nM=slots["insulin_nM"].value,
        insulin_nM_source=slots["insulin_nM"].source,
        insulin_nM_source_recipe_id=slots["insulin_nM"].source_recipe_id,
        root_dir=package_dir,
    )
    created_package_dir = False
    if package_dir.exists():
        if not package_dir.is_dir():
            raise FileExistsError(
                "sample package output path already exists and is not a directory: "
                f"{package_dir}"
            )
        if any(package_dir.iterdir()):
            if (package_dir / "sample.yaml").exists() or (
                package_dir / "sample.zarr"
            ).exists():
                raise FileExistsError(
                    f"sample package output directory already exists: {package_dir}"
                )
            raise FileExistsError(f"sample package output directory is non-empty: {package_dir}")
    else:
        package_dir.mkdir(parents=True)
        created_package_dir = True

    try:
        from ciliascope.io.package.payload import _write_payload

        payload_dir = package_verification.contained_payload_dir(package_dir, payload_path)
        _write_payload(
            payload_dir,
            image=image,
            mask=mask,
            pixel_size_um=float(pixel_size_um),
            companion_masks=companion_arrays,
            cilium_polylines=cilium_polylines_tuple,
            cilium_object_masks=cilium_object_mask_arrays,
            nucleus_object_masks=nucleus_object_mask_arrays,
        )

        package.write_yaml(package_dir / "sample.yaml")
    except Exception:
        _rollback_failed_package_write(
            package_dir,
            payload_path=payload_path,
            remove_package_dir=created_package_dir,
        )
        raise
    return package


def _writer_metadata_slots(
    metadata_slots: Mapping[str, MetadataSlot] | None,
    *,
    sample_id: str,
    slide_id: str | None,
    annotator: str | None,
    sample_id_source: MetadataSource | None,
    sample_id_source_recipe_id: str | None,
    annotator_source: MetadataSource | None,
    annotator_source_recipe_id: str | None,
    slide_id_source: MetadataSource | None,
    slide_id_source_recipe_id: str | None,
    pixel_size_um: float,
    pixel_size_um_source: PixelSizeSource,
) -> dict[str, MetadataSlot]:
    """Merge the explicit identity arguments with ``metadata_slots``.

    Every value that reaches the package must name where it came from. The
    writer never supplies a source itself: a value whose caller left the
    source out is refused, because a default such as ``user_supplied`` would
    record a value read from a filename or a sidecar as typed by hand.
    """

    fallback_slots = {
        "sample_id": MetadataSlot(sample_id, sample_id_source, sample_id_source_recipe_id),
        "slide_id": MetadataSlot(slide_id, slide_id_source, slide_id_source_recipe_id),
        "annotator": MetadataSlot(annotator, annotator_source, annotator_source_recipe_id),
        "experiment_id": MetadataSlot(None, None),
        "pixel_size_um": MetadataSlot(pixel_size_um, pixel_size_um_source),
        **{name: MetadataSlot(None, None) for name in _WRITER_OPTIONAL_METADATA_FIELDS},
    }
    slots = dict(fallback_slots)
    if metadata_slots is not None:
        explicit_required_sources = {
            "sample_id": sample_id_source is not None,
            "slide_id": slide_id_source is not None,
            "annotator": annotator_source is not None,
        }
        explicit_required_source_recipe_ids = {
            "sample_id": sample_id_source_recipe_id is not None,
            "slide_id": slide_id_source_recipe_id is not None,
            "annotator": annotator_source_recipe_id is not None,
        }
        unknown_fields = sorted(set(metadata_slots) - set(fallback_slots))
        if unknown_fields:
            raise ValueError(f"unknown metadata_slots fields: {unknown_fields}")
        for field_name, slot in metadata_slots.items():
            if not isinstance(slot, MetadataSlot):
                raise TypeError(
                    f"metadata_slots[{field_name!r}] must be a MetadataSlot, "
                    f"got {type(slot).__name__}"
                )
            fallback = fallback_slots[field_name]
            if not slot.has_value:
                slot = MetadataSlot(
                    fallback.value,
                    slot.source,
                    slot.source_recipe_id,
                )
            if slot.value is MISSING_METADATA_VALUE:
                raise ValueError(f"metadata_slots[{field_name!r}] must carry a value")
            if field_name in _WRITER_REQUIRED_METADATA_FIELDS:
                if slot.value != fallback.value:
                    raise ValueError(
                        f"metadata_slots[{field_name!r}] value conflicts with the "
                        f"{field_name} argument"
                    )
                if (
                    explicit_required_sources.get(field_name, False)
                    and slot.source != fallback.source
                ):
                    raise ValueError(
                        f"metadata_slots[{field_name!r}] source conflicts with the "
                        f"{field_name}_source argument"
                    )
                if (
                    explicit_required_source_recipe_ids.get(field_name, False)
                    and slot.source_recipe_id != fallback.source_recipe_id
                ):
                    raise ValueError(
                        f"metadata_slots[{field_name!r}] source_recipe_id conflicts "
                        f"with the {field_name}_source_recipe_id argument"
                    )
            slots[field_name] = slot
    for field_name, slot in slots.items():
        _require_source_for_value(field_name, slot)
    return slots


def _require_source_for_value(field_name: str, slot: MetadataSlot) -> None:
    """Refuse a metadata value that arrives without the source it came from.

    A blank string is no value, so it needs no source; the package contract
    normalizes it to absent.
    """

    value = slot.value
    if value is None or (isinstance(value, str) and not value.strip()):
        return
    if slot.source is None:
        raise ValueError(
            f"{field_name}={value!r} has no source; the writer does not guess "
            "where a value came from, so pass the source that produced it "
            f"({field_name}_source or metadata_slots[{field_name!r}])"
        )


_WRITER_REQUIRED_METADATA_FIELDS = frozenset(
    {
        "sample_id",
        "slide_id",
        "annotator",
        "pixel_size_um",
    }
)


_WRITER_OPTIONAL_METADATA_FIELDS = frozenset(
    {
        "microscope",
        "protocol",
        "cell_line",
        "condition",
        "replicate",
        "position",
        "objective",
        "acquisition_date",
        "glucose_mM",
        "insulin_nM",
    }
)


def _rollback_failed_package_write(
    package_dir: Path,
    *,
    payload_path: Path,
    remove_package_dir: bool,
) -> None:
    """Remove what a failed write left: the manifest, the payload and a directory it created."""
    for child in (package_dir / "sample.yaml", package_dir / payload_path):
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            with suppress(FileNotFoundError):
                child.unlink()
    if remove_package_dir:
        with suppress(OSError):
            package_dir.rmdir()


def _normalize_object_write_inputs(
    objects: tuple[Any, ...],
    *,
    object_masks: Mapping[int, BBoxMask | np.ndarray] | None,
    image_shape_hw: tuple[int, int],
    noun: str,
    id_getter: Callable[[Any], int],
    accepted_status: str,
) -> tuple[tuple[Any, ...], dict[int, BBoxMask]]:
    masks_field = f"{noun}_object_masks"
    objects_field = f"{noun}_objects"
    if not objects:
        if object_masks:
            raise ValueError(f"{masks_field} require matching {objects_field}")
        return (), {}
    if object_masks is None:
        raise ValueError(f"{objects_field} require {masks_field}")
    nonaccepted = [
        obj for obj in objects if obj.review_status != accepted_status
    ]
    if nonaccepted:
        statuses = ", ".join(
            f"{id_getter(obj)}:{obj.review_status}" for obj in nonaccepted
        )
        raise ValueError(
            f"normal sample-package export requires accepted {noun} objects; "
            f"non-accepted objects: {statuses}"
        )

    expected_ids = {id_getter(obj) for obj in objects}
    provided_masks = {int(object_id): mask for object_id, mask in object_masks.items()}
    if set(provided_masks) != expected_ids:
        raise ValueError(
            f"{masks_field} ids must match {objects_field} ids, got "
            f"mask ids {sorted(provided_masks)} and object ids {sorted(expected_ids)}"
        )

    normalized_masks: dict[int, BBoxMask] = {}
    normalized_objects: list[Any] = []
    for obj in sorted(objects, key=id_getter):
        object_id = id_getter(obj)
        bbox_mask = package_verification.normalize_object_mask_value(
            provided_masks[object_id],
            noun=noun,
            object_id=object_id,
            image_shape_hw=image_shape_hw,
        )
        normalized_masks[object_id] = bbox_mask
        normalized_objects.append(
            replace(
                obj,
                mask_sha256=hash_bbox_as_full_canvas(bbox_mask),
            )
        )
    return tuple(normalized_objects), normalized_masks


def _normalize_nucleus_object_write_inputs(
    nucleus_objects: tuple[NucleusObject, ...],
    *,
    nucleus_object_masks: Mapping[int, BBoxMask | np.ndarray] | None,
    image_shape_hw: tuple[int, int],
) -> tuple[tuple[NucleusObject, ...], dict[int, BBoxMask]]:
    return _normalize_object_write_inputs(
        nucleus_objects,
        object_masks=nucleus_object_masks,
        image_shape_hw=image_shape_hw,
        noun="nucleus",
        id_getter=lambda obj: obj.nucleus_id,
        accepted_status=ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    )


def _normalize_cilium_object_write_inputs(
    cilium_objects: tuple[CiliumObject, ...],
    *,
    cilium_object_masks: Mapping[int, BBoxMask | np.ndarray] | None,
    image_shape_hw: tuple[int, int],
) -> tuple[tuple[CiliumObject, ...], dict[int, BBoxMask]]:
    return _normalize_object_write_inputs(
        cilium_objects,
        object_masks=cilium_object_masks,
        image_shape_hw=image_shape_hw,
        noun="cilium",
        id_getter=lambda obj: obj.cilium_id,
        accepted_status=ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
    )
