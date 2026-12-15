"""Per-object runtime inputs for measurement, built from a loaded sample payload.

A measurement run needs, for every cilium and every nucleus in a field, the
object's mask, its centerline source, its parent link and the nucleus context
it sits in. The iterators here assemble those inputs from the sample payload,
refusing a payload whose splits or parent links would make a row ambiguous.
The same module resolves which image channel feeds each measurement role: the
cilium segmentation channel, the nucleus DAPI channel, and any marker a role
binding names. An explicit channel index wins; otherwise the cilium channel is
the one the cilium model reads, settled from the declared stains and the
channel a person named, and the other channels come from the sample's
declared marker bindings. An absent or ambiguous binding is refused rather
than guessed. The chosen plane is widened to ``float64`` so
every estimator sees one intensity dtype.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ciliascope.knowledge.channels.input_bindings import (
    NUCLEUS_RUNNER_BINDING,
    CiliumModelChannelReason,
    cilium_model_channel,
)
from ciliascope.knowledge.declared_markers import package_marker_library
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.contracts.basal_body_prediction_recipes import is_model_predicted_base_recipe
from ciliascope.contracts.measurement_output import (
    CiliumRuntimeInput,
    NucleusDapiSource,
    NucleusRuntimeInput,
)
from ciliascope.contracts.sample_package import (
    CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES,
    is_explicit_parent_absence,
    is_export_sufficient_parent_link,
)
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import label_ids
from ciliascope.data.label_geometry import label_centroids
from ciliascope.measurement.cilium_geometry_sources import (
    PathProvider,
    iter_cilium_geometry_sources,
    iter_measurement_cilium_ids,
)
from ciliascope.measurement.nucleus_rows import (
    _edge_contact_from_feature,
    _edge_contact_from_mask,
    _nucleus_exclusion_mask,
    _nucleus_feature_map,
    _nucleus_geometry_mask_metadata,
    _nucleus_instance_mask,
    _nucleus_measurement_mask,
    _nucleus_measurement_mask_metadata,
    _nucleus_object_centroid_map,
    _nucleus_object_masks_for_measurement,
    _validate_parent_links_against_measured_objects,
)
from ciliascope.measurement.payload_validation import (
    _parent_assignment_source_from_link,
    _validate_no_load_time_splits_for_measurement,
    _validate_parent_link_source_parent_pair,
)
from ciliascope.numerics.nucleus.geometry import centroid_distance_um, mask_boundary_distance_um


def iter_nucleus_runtime_inputs(
    payload: SamplePayload,
    *,
    include_primary_nucleus: bool = False,
) -> Iterator[NucleusRuntimeInput]:
    """Yield one nucleus runtime-input bundle per measured nucleus.

    The nuclei come from the package's nucleus object masks when it has
    them, else from the nucleus-instance companion label mask; a
    nucleus-instance primary mask is read only with
    ``include_primary_nucleus``. Yields nothing when no nucleus mask is
    available. Raises ``ValueError`` for load-time splits and, on a
    cilium-instance package, for parent links that name an unmeasured
    cilium or nucleus.
    """

    nucleus_label_mask = _nucleus_measurement_mask(
        payload,
        include_primary_nucleus=include_primary_nucleus,
    )
    if nucleus_label_mask is None:
        return
    _validate_no_load_time_splits_for_measurement(payload)
    object_masks = _nucleus_object_masks_for_measurement(payload)
    if object_masks is None:
        nucleus_labels = label_ids(nucleus_label_mask)
    else:
        nucleus_labels = tuple(sorted(object_masks))
    label_mask_sha256, label_mask_source = _nucleus_measurement_mask_metadata(
        payload,
        include_primary_nucleus=include_primary_nucleus,
    )
    if payload.package.mask_schema == "cilium-instance":
        _validate_parent_links_against_measured_objects(
            payload,
            cilium_ids=iter_measurement_cilium_ids(payload),
            nucleus_labels=nucleus_labels,
        )

    for nucleus_id in nucleus_labels:
        if object_masks is None:
            nucleus_mask = np.asarray(nucleus_label_mask) == nucleus_id
            geometry_sha256, geometry_source = _nucleus_geometry_mask_metadata(
                payload,
                nucleus_id=nucleus_id,
                label_mask_sha256=label_mask_sha256,
                label_mask_source=label_mask_source,
            )
        else:
            # NucleusRuntimeInput.nucleus_mask is a canvas-shape bool ndarray
            # consumed downstream by the DAPI scalar routine, which
            # expects a 2-D bool array shaped like the primary mask.
            nucleus_mask = object_masks[nucleus_id].to_full_canvas()
            geometry_sha256, geometry_source = _nucleus_geometry_mask_metadata(
                payload,
                nucleus_id=nucleus_id,
                label_mask_sha256=None,
                label_mask_source=None,
            )
        yield NucleusRuntimeInput(
            nucleus_id=nucleus_id,
            nucleus_mask=nucleus_mask,
            nucleus_label_mask=np.asarray(nucleus_label_mask),
            nucleus_geometry_mask_sha256=geometry_sha256,
            nucleus_geometry_mask_source=geometry_source,
        )


def iter_cilium_runtime_inputs(
    payload: SamplePayload,
    *,
    path_provider: PathProvider,
) -> Iterator[CiliumRuntimeInput]:
    """Yield one runtime-input bundle per measured cilium.

    Bundles are built lazily, one cilium at a time. Each carries the full
    integer label mask so the label-based background sampler can derive
    exclusion inline.
    ``cilium_id`` and ``label_id`` are both derived from cilium-instance
    mask labels. A package's stored ``cilium_polylines`` are the centerlines
    the previous measurement derived and wrote back; they are not read as
    input here.
    """

    _validate_no_load_time_splits_for_measurement(payload)
    nucleus_mask = _nucleus_exclusion_mask(payload)
    nucleus_object_masks = _nucleus_object_masks_for_measurement(payload)
    nucleus_feature_by_label = _nucleus_feature_map(
        payload,
        include_primary_nucleus=False,
    )
    parent_links = {link.cilium_id: link for link in payload.package.parent_links}
    basal_body_annotations = {
        annotation.cilium_id: annotation for annotation in payload.package.basal_body_annotations
    }
    # The sources are consumed one at a time: each carries canvas-shaped
    # arrays for its own cilium, and holding them all would cost one canvas
    # per cilium. The id set the link checks need is known without them.
    cilium_ids = set(iter_measurement_cilium_ids(payload))
    geometry_sources = iter_cilium_geometry_sources(payload, path_provider=path_provider)
    raw_nucleus_mask_for_centroids = None
    nucleus_centroids: dict[int, np.ndarray] = {}
    nucleus_object_centroids = (
        _nucleus_object_centroid_map(nucleus_object_masks)
        if nucleus_object_masks is not None
        else {}
    )
    stale_links = sorted(set(parent_links) - cilium_ids)
    if stale_links:
        raise ValueError(
            f"parent link references cilium_id {stale_links[0]}, "
            "but that id is absent from the measured cilium records"
        )
    stale_basal_body_annotations = sorted(set(basal_body_annotations) - cilium_ids)
    if stale_basal_body_annotations:
        raise ValueError(
            "basal-body annotation references cilium_id "
            f"{stale_basal_body_annotations[0]}, but that id is absent "
            "from the measured cilium records"
        )
    for source in geometry_sources:
        current_mask = source.cilium_mask
        cilium_edge_contact = _edge_contact_from_mask(current_mask)
        path = source.path
        skeleton_status = source.skeleton_status
        skeleton_error = source.skeleton_error
        link = parent_links.get(source.cilium_id)
        nucleus_centroid = None
        parent_nucleus_edge_contact = None
        parent_id = None
        is_orphan = None
        parent_assignment_source = None
        distance_um = None
        boundary_distance_um = None
        correction_scope = None
        parent_link_base_inference_hash = None
        parent_link_predicted_confidence = None
        parent_assignment_recipe_id = None
        basal_body_base_endpoint_px = None
        basal_body_annotation_status = None
        if link is not None:
            parent_link_base_inference_hash = link.base_inference_hash
            parent_assignment_recipe_id = link.parent_assignment_recipe_id
            link_assignment_source = _parent_assignment_source_from_link(link)
            parent_link_predicted_confidence = link.predicted_confidence
            _validate_parent_link_source_parent_pair(link)
            # A valid machine-suggested positive parent link (auto-confirmed or
            # flagged) names a real parent nucleus and is measurable, keeping
            # its provenance in the output columns. The orphan-candidate
            # prediction -- a proximity prediction that named no parent
            # nucleus -- is not an orphan claim: the search found nothing in
            # cap and nobody has looked. The cilium's morphology is measured
            # and its row keeps the source and confidence, but its parentage
            # stays unresolved (``is_orphan`` empty): it ciliates no nucleus
            # and is counted in the field's unresolved_parent_cilium_fraction
            # until the orphan is confirmed or a parent assigned.
            unresolved_prediction = (
                link_assignment_source == "proximity_predicted"
                and not (
                    is_export_sufficient_parent_link(link)
                    or is_explicit_parent_absence(link)
                )
            )
            # link.parent_nucleus_id is None iff the annotation records an
            # explicit orphan: a cilium the annotator inspected and judged
            # to have no in-frame parent nucleus. The assignment-source
            # and parent-link provenance columns preserve that reviewed
            # orphan state without overloading the parent-id correction
            # scope, which remains paired with concrete parent IDs.
            if link.parent_nucleus_id is not None:
                is_orphan = False
                parent_assignment_source = link_assignment_source
                correction_scope = link.scope
                parent_id = int(link.parent_nucleus_id)
                if nucleus_object_masks is not None:
                    parent_nucleus_mask = nucleus_object_masks.get(parent_id)
                    nucleus_centroid = nucleus_object_centroids.get(parent_id)
                    if parent_nucleus_mask is None or nucleus_centroid is None:
                        raise ValueError(
                            "parent link for cilium_id "
                            f"{source.cilium_id} references parent "
                            f"nucleus object {parent_id}, but that object is absent "
                            "from the accepted nucleus object masks"
                        )
                else:
                    raw_nucleus_mask = _nucleus_instance_mask(
                        payload,
                        required_for=f"parent link for cilium_id {source.cilium_id}",
                    )
                    if raw_nucleus_mask_for_centroids is not raw_nucleus_mask:
                        raw_nucleus_mask_for_centroids = raw_nucleus_mask
                        nucleus_centroids = label_centroids(raw_nucleus_mask)
                    nucleus_centroid = nucleus_centroids.get(parent_id)
                    if nucleus_centroid is None:
                        raise ValueError(
                            "parent link for cilium_id "
                            f"{source.cilium_id} references parent "
                            f"nucleus label {parent_id}, but that label is absent "
                            "from the nucleus companion mask"
                        )
                    parent_nucleus_mask = np.asarray(raw_nucleus_mask == parent_id, dtype=bool)
                parent_feature = nucleus_feature_by_label.get(parent_id)
                if parent_feature is None:
                    raise ValueError(
                        "parent link for cilium_id "
                        f"{source.cilium_id} references parent "
                        f"nucleus id {parent_id}, but that id is absent "
                        "from the measured nucleus feature set"
                    )
                parent_nucleus_edge_contact = _edge_contact_from_feature(parent_feature)
                distance_um = float(
                    centroid_distance_um(
                        nucleus_centroid,
                        source.cilium_centroid,
                        payload.package.pixel_size_um,
                    )
                )
                if not source.shares_label_with_other_polyline:
                    # parent_nucleus_mask is a BBoxMask when the package
                    # stores per-nucleus object masks and an ndarray when it
                    # is cut from the nucleus-instance companion label mask.
                    # The boundary-distance routine takes a canvas-shape
                    # bool ndarray; inflate here once per cilium.
                    parent_nucleus_canvas = (
                        parent_nucleus_mask.to_full_canvas()
                        if isinstance(parent_nucleus_mask, BBoxMask)
                        else parent_nucleus_mask
                    )
                    boundary_distance_um = float(
                        mask_boundary_distance_um(
                            current_mask,
                            parent_nucleus_canvas,
                            payload.package.pixel_size_um,
                        )
                    )
            elif unresolved_prediction:
                is_orphan = None
                parent_assignment_source = link_assignment_source
            elif link_assignment_source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES:
                # A withdrawn parent is not an orphan. The rule that assigned
                # the parent named a nucleus and the solitary-cilium rule
                # took it away, so nothing ever claimed this cilium has no
                # parent. Setting
                # is_orphan here would put that claim in the CSV and inflate
                # the field's orphan fraction with this pipeline's own
                # arbitration. The row carries no parent distances because
                # the nucleus it was measured against is no longer its.
                is_orphan = False
                parent_assignment_source = link_assignment_source
            else:
                # The link's own source, not the literal "orphan": a
                # cascade's no-parent claim and an annotator's are both
                # recorded with parent_nucleus_id=None, and stamping every
                # one of them "orphan" would report machine output as a
                # reviewed human decision in the per-cilium CSV.
                is_orphan = True
                parent_assignment_source = link_assignment_source
        model_base_point_px = None
        basal_body_annotation = basal_body_annotations.get(source.cilium_id)
        if basal_body_annotation is not None:
            basal_body_annotation_status = basal_body_annotation.status
            if basal_body_annotation.status == "annotated":
                assert basal_body_annotation.row_px is not None
                assert basal_body_annotation.col_px is not None
                basal_body_base_endpoint_px = np.asarray(
                    [
                        float(basal_body_annotation.row_px),
                        float(basal_body_annotation.col_px),
                    ],
                    dtype=np.float64,
                )
            elif basal_body_annotation.status == "predicted" and is_model_predicted_base_recipe(
                basal_body_annotation.source_recipe_id
            ):
                # A trained base head's point orients the cilium until a
                # person accepts or replaces it. A centrosome-channel
                # suggestion is a recipe's reading of a stain, not a model's,
                # and orients nothing until it is accepted.
                assert basal_body_annotation.row_px is not None
                assert basal_body_annotation.col_px is not None
                model_base_point_px = np.asarray(
                    [
                        float(basal_body_annotation.row_px),
                        float(basal_body_annotation.col_px),
                    ],
                    dtype=np.float64,
                )
        yield CiliumRuntimeInput(
            cilium_id=source.cilium_id,
            label_id=source.label_id,
            path=path,
            cilium_mask=current_mask,
            centerline_mask=source.centerline_mask,
            cilium_label_mask=source.cilium_label_mask,
            nucleus_mask=nucleus_mask,
            nucleus_centroid=nucleus_centroid,
            cilium_edge_contact=cilium_edge_contact,
            parent_nucleus_edge_contact=parent_nucleus_edge_contact,
            parent_nucleus_id=parent_id,
            is_orphan=is_orphan,
            parent_assignment_source=parent_assignment_source,
            parent_assignment_recipe_id=parent_assignment_recipe_id,
            distance_to_parent_nucleus_um=distance_um,
            distance_to_parent_nucleus_boundary_um=boundary_distance_um,
            parent_boundary_distance_unavailable=source.shares_label_with_other_polyline,
            parent_nucleus_id_correction_scope=correction_scope,
            parent_link_base_inference_hash=parent_link_base_inference_hash,
            parent_link_predicted_confidence=parent_link_predicted_confidence,
            basal_body_base_endpoint_px=basal_body_base_endpoint_px,
            basal_body_annotation_status=basal_body_annotation_status,
            model_base_point_px=model_base_point_px,
            skeleton_status=skeleton_status,
            skeleton_error=skeleton_error,
            path_source=source.path_source,
            path_source_sha256=source.path_source_sha256,
        )


def _marker_channel(package, channel_count: int, marker_id: str) -> tuple[str, int | None]:
    """Classify how the sample binds ``marker_id`` to an image channel.

    Returns ``("absent", None)`` when no channel binds it, ``("ambiguous",
    None)`` when more than one does, ``("out_of_range", index)`` when the one
    bound index is not a channel of the image, and ``("ok", index)``
    otherwise. Callers word the outcome for their own context.
    """

    matches = tuple(package.channels.for_marker(marker_id))
    if not matches:
        return "absent", None
    if len(matches) > 1:
        return "ambiguous", None
    index = matches[0].index
    if not 0 <= index < channel_count:
        return "out_of_range", index
    return "ok", index


class CiliumChannelUnsettled(ValueError):
    """A field's stains, and the channel it names, settle no channel to measure cilia on.

    ``reason`` is why (:data:`CiliumModelChannelReason`): no channel carries
    a cilium stain, or several do and none is named, so a caller can say
    what settles it in the terms its own user acts in.
    """

    def __init__(self, message: str, reason: CiliumModelChannelReason) -> None:
        super().__init__(message)
        self.reason: CiliumModelChannelReason = reason


def resolve_image_channel_index(
    package,
    image: np.ndarray,
    requested_index: int | None,
    *,
    marker_library: MarkerLibrary | None = None,
) -> int:
    """Return the channel the cilium measurements read.

    Parameters
    ----------
    package
        The sample package whose declared channels and
        ``spec_overrides.cilium_bootstrap_channel_index`` are read.
    image : np.ndarray
        The sample image, shaped ``(C, Y, X)``.
    requested_index : int | None
        A channel chosen explicitly; it wins over every other rule.
    marker_library : MarkerLibrary | None
        The stain definitions to read the channels with. ``None`` uses this
        machine's markers and the definitions the package carries, so a
        lab's own cilium stain resolves as it was labelled.

    Returns
    -------
    int
        The channel index.

    Raises
    ------
    CiliumChannelUnsettled
        If no channel is requested and the stains settle none: no channel
        carries a cilium stain, or several do and none is named. The message
        names the stains declared.
    ValueError
        If the image is not 3-D, if the requested or resolved index is not a
        channel of the image, or if the named channel carries no cilium-body
        stain.

    Notes
    -----
    Without ``requested_index`` the channel is the one the cilium model
    reads (:func:`cilium_model_channel`): the channel the package names,
    else the one carrying ARL13B, else the field's only cilium-body stain.
    """

    image_array = np.asarray(image)
    if image_array.ndim != 3:
        raise ValueError(f"sample image must have shape (C, Y, X), got {image_array.shape}")
    channel_count = image_array.shape[0]
    if requested_index is not None:
        index = int(requested_index)
        if not 0 <= index < channel_count:
            raise ValueError(
                f"image_channel_index {requested_index} is outside channel range "
                f"[0, {channel_count - 1}]"
            )
        return index

    library = marker_library if marker_library is not None else package_marker_library(package)
    resolved = cilium_model_channel(
        package.channels,
        library,
        named_channel_index=package.spec_overrides.cilium_bootstrap_channel_index,
    )
    if resolved.assignment is None:
        declared = ", ".join(
            f"channel {assignment.index} {assignment.marker_id}"
            for assignment in sorted(package.channels, key=lambda a: a.index)
        ) or "no stain"
        if resolved.reason == "no_cilium_stain":
            raise CiliumChannelUnsettled(
                f"no channel carries a cilium stain (declared: {declared}); declare the "
                "cilium stain, or name the channel the cilium model reads",
                resolved.reason,
            )
        raise CiliumChannelUnsettled(
            f"several channels carry cilium stains, so the stains alone do not say which "
            f"one shows the cilia (declared: {declared}); name the channel the cilium "
            "model reads",
            resolved.reason,
        )
    index = resolved.assignment.index
    if not 0 <= index < channel_count:
        raise ValueError(
            f"{resolved.assignment.marker_id!r} channel index {index} is outside channel "
            f"range [0, {channel_count - 1}]"
        )
    return index


def image_channel_marker_id_for_index(package, index: int) -> str | None:
    """The marker the package declares on channel ``index``, or ``None`` if it declares none."""
    try:
        return str(package.channels.for_index(int(index)).marker_id)
    except KeyError:
        return None


def resolve_nucleus_dapi_source(package, image: np.ndarray) -> NucleusDapiSource:
    """Find the DAPI channel the per-nucleus intensity scalars read.

    Never raises; the outcome is the source's ``status``: ``ok`` with the
    channel as ``float64``, ``absent`` when no channel binds DAPI,
    ``ambiguous`` when several do, and ``failed_input`` when the image is
    not 3-D or the bound index is not a channel of it.
    """
    image_array = np.asarray(image)
    required_marker_id = NUCLEUS_RUNNER_BINDING.required_marker_id
    if image_array.ndim != 3:
        return NucleusDapiSource(
            status="failed_input",
            error=f"sample image must have shape (C, Y, X), got {image_array.shape}",
            channel_index=None,
            channel_marker_id=None,
            image=None,
        )
    channel_count = image_array.shape[0]
    status, index = _marker_channel(package, channel_count, required_marker_id)
    if status == "absent":
        return NucleusDapiSource(
            status="absent",
            error=None,
            channel_index=None,
            channel_marker_id=None,
            image=None,
        )
    if status == "ambiguous":
        return NucleusDapiSource(
            status="ambiguous",
            error=(f"sample package binds {required_marker_id!r} on more than one image channel"),
            channel_index=None,
            channel_marker_id=None,
            image=None,
        )
    if status == "out_of_range":
        return NucleusDapiSource(
            status="failed_input",
            error=(
                f"{required_marker_id!r} channel index {index} is outside "
                f"channel range [0, {channel_count - 1}]"
            ),
            channel_index=index,
            channel_marker_id=required_marker_id,
            image=None,
        )
    return NucleusDapiSource(
        status="ok",
        error=None,
        channel_index=index,
        channel_marker_id=required_marker_id,
        image=_select_image_channel(image_array, index),
    )


def _resolve_role_binding_channel(
    package, image: np.ndarray, marker_id: str
) -> tuple[int, np.ndarray] | None:
    """Resolve a role binding's channel by marker: (index, single-channel image).

    Returns ``None`` when no channel binds the marker: a sample without the
    declared channel produces no rows for it. A marker bound to more than
    one channel, or to an index the image lacks, is a sample
    misconfiguration and raises, as the nucleus channel's ambiguous and
    failed-input outcomes are kept distinct from absence.
    """

    image_array = np.asarray(image)
    if image_array.ndim != 3:
        raise ValueError(
            f"sample image must have shape (C, Y, X) to resolve role binding "
            f"marker {marker_id!r}, got {image_array.shape}"
        )
    channel_count = image_array.shape[0]
    status, index = _marker_channel(package, channel_count, marker_id)
    if status == "absent":
        return None
    if status == "ambiguous":
        raise ValueError(
            f"role binding marker {marker_id!r} binds more than one image "
            f"channel; the sample's channel assignments are ambiguous"
        )
    if status == "out_of_range":
        raise ValueError(
            f"role binding marker {marker_id!r} channel index {index} is "
            f"outside channel range [0, {channel_count - 1}]"
        )
    return index, _select_image_channel(image_array, index)


def _select_image_channel(image: np.ndarray, index: int) -> np.ndarray:
    """Return one channel of a sample image as a float64 intensity array.

    Channel resolution is where the measurement layer's intensity image is
    defined, so it is where the array acquires its canonical dtype. Sample
    packages store detector counts as ``uint8`` or ``uint16``; the estimators
    and the numerical kernels work in ``f64``. Widening here is exact for
    every integer count a detector produces, gives every downstream consumer
    one dtype to reason about, and removes the integer-overflow hazard that a
    raw-count array carries into any arithmetic performed on it.
    """

    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"sample image must have shape (C, Y, X), got {image.shape}")
    if not 0 <= int(index) < image.shape[0]:
        raise ValueError(
            f"image_channel_index {index} is outside channel range [0, {image.shape[0] - 1}]"
        )
    return np.asarray(image[int(index)], dtype=np.float64)
