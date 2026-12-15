"""Checks a sample must pass before it is measured, and the parent-link state a row may carry."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ciliascope.contracts.validators import require_sha256
from ciliascope.contracts.measurement_profile import PARENT_ASSIGNMENT_SOURCES
from ciliascope.contracts.provenance import is_unacceptable_annotator_identity
from ciliascope.contracts.sample_package import (
    CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES,
    MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES,
    PARENT_LINK_SCOPES,
    PREDICTED_CONFIDENCE_VALUES,
    REVIEWED_ASSIGNMENT_SOURCES,
    ProducingModelIdentity,
    SamplePackage,
)
from ciliascope.contracts.sample_payload import SamplePayload
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode, InputRefusal
from ciliascope.hashing import hash_sample_array
from ciliascope.instance_edit.piece_sentences import stored_label_in_pieces_refusal
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    recorded_pixel_size_outside_accepted_range,
)


def require_measurable_pixel_size(package: SamplePackage) -> None:
    """Refuse to measure a sample whose pixel size is outside the accepted range.

    Every length, width, curvature and distance a run reports is the pixel
    count multiplied by this number, so a value no light-microscopy image
    has (a print density taken for a calibration, a unit slip) would be
    carried into every table without any row looking wrong. The package
    writer refuses such a value, but a manifest can still hold one (it was
    edited by hand, or written where the writer did not check the range),
    and this is where it is caught. The refusal names the sample, the value
    and the source the package records for it, and says how to put it
    right: the pixel size is stated on the image again and the sample saved.
    """

    statement = recorded_pixel_size_outside_accepted_range(
        package.pixel_size_um, package.pixel_size_um_source
    )
    if statement is None:
        return
    low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
    raise CiliaScopeError(
        code=CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE,
        message=(
            f"Sample {package.sample_id} is not measured: {statement}; open the image "
            "in the plugin, state its pixel size in Load images and save it."
        ),
        context={
            "kind": "pixel_size_outside_accepted_range",
            "sample_id": package.sample_id,
            "pixel_size_um": float(package.pixel_size_um),
            "pixel_size_um_source": str(package.pixel_size_um_source),
            "accepted_range_um_per_px": [low, high],
        },
    )


def validate_measurement_sample_payload(payload: SamplePayload) -> None:
    """Reject a sample that cannot be measured per cilium.

    The pixel size must lie in the accepted range
    (:func:`require_measurable_pixel_size`, ``CiliaScopeError``), the
    primary mask must be a cilium instance mask with non-negative labels
    (``ValueError``), and no stored label of it or of the nucleus companion
    may have been read as several pieces, since the labels in memory would
    then not be those the manifest hashes describe (``InputRefusal``).
    """

    require_measurable_pixel_size(payload.package)
    if payload.package.mask_schema != "cilium-instance":
        raise ValueError(
            "per-cilium measurements require primary mask_schema "
            f"'cilium-instance', got {payload.package.mask_schema!r}"
        )
    mask = np.asarray(payload.mask)
    if np.any(mask < 0):
        raise ValueError("per-cilium measurements require non-negative mask labels")
    _validate_no_load_time_splits_for_measurement(payload)


def _validate_no_load_time_splits_for_measurement(payload: SamplePayload) -> None:
    split_sources = stored_label_in_pieces_sources(payload)
    if not split_sources:
        return
    # Reading gave each extra piece a label of its own, so the labels in
    # memory are not the ones the stored hashes and counts describe, and a
    # measurement of them would be of a sample that is stored nowhere.
    message = (
        f"Sample {payload.package.sample_id} is not measured: "
        f"{stored_label_in_pieces_refusal(split_sources)}"
    )
    raise InputRefusal(message)


def stored_label_in_pieces_sources(payload: SamplePayload) -> tuple[str, ...]:
    """Name each mask whose stored labels the read split into pieces, with how many.

    Covers the primary mask and the nucleus companion, the two masks a
    measurement and a parent link are made from. Empty when every stored
    label of both is one connected piece, which is when the labels in
    memory are the stored ones.
    """

    sources = []
    if payload.mask_splits:
        primary = (
            "nucleus mask"
            if payload.package.mask_schema == "nucleus-instance"
            else "cilium mask"
        )
        sources.append(_format_load_split_source(primary, len(payload.mask_splits)))
    nucleus_splits = payload.companion_mask_splits.get("nucleus", ())
    if nucleus_splits:
        sources.append(
            _format_load_split_source(
                "nucleus mask",
                len(nucleus_splits),
            )
        )
    return tuple(sources)


def _format_load_split_source(name: str, split_count: int) -> str:
    unit = "label" if split_count == 1 else "labels"
    return f"{name}: {split_count} {unit}"


def _cilium_object_mask_sha256_map(payload: SamplePayload) -> dict[int, str]:
    """Map each object-backed cilium id to the hash of its per-object mask.

    For a cilium with an explicit object record this is the stored
    ``cilium_object.mask_sha256`` (the same value the package records), so a
    crossing row is independently re-derivable from the stored per-object mask
    rather than the lossy lowest-id-wins projection. A package without object
    records carries no per-object masks, so the map is empty and the column is
    left blank rather than implying a per-object identity that does not exist.
    """

    stored = {
        int(cilium_object.cilium_id): cilium_object.mask_sha256
        for cilium_object in payload.package.cilium_objects
    }
    if not stored:
        return {}
    from ciliascope.data.cilium_object_projection import effective_cilium_bbox_masks

    # An implicit cilium (a primary-mask label with no object record) has no
    # stored hash; its canvas-shaped mask is built only to be hashed.
    shas: dict[int, str] = {}
    for cilium_id, bbox in effective_cilium_bbox_masks(payload).items():
        cilium_id = int(cilium_id)
        shas[cilium_id] = stored.get(cilium_id) or hash_sample_array(
            np.ascontiguousarray(bbox.to_full_canvas(), dtype=np.bool_)
        )
    return shas


def _companion_mask_sha256(payload: SamplePayload, role: str) -> str | None:
    entry = payload.package.companion_masks.get(role)
    if entry is None:
        return None
    return entry.sha256


def _producing_model_id(payload: SamplePayload, target_role: str) -> str | None:
    """The model id recorded as having produced ``target_role``'s mask.

    A producing identity can only be declared under a ``*_predicted``
    companion role, so ``"cilium"`` is looked up as ``"cilium_predicted"``.
    Returns ``None`` when no such identity was declared, which is the
    correct answer for a hand-annotated package: no model produced it.

    Reports the identity's ``profile_id``, the name of the trained model
    profile, falling back to the looser ``prediction_source_model_ids``
    entry (a runner id) when no structured identity was declared. The exact
    weights behind the profile are pinned by the identity's
    ``content_sha256`` in ``sample.yaml``; this column answers which model,
    not which bytes, because a row needs to be readable without joining.
    """

    role = f"{target_role}_predicted"
    identity = payload.package.prediction_source_model_identities.get(role)
    if identity is not None:
        profile_id = getattr(identity, "profile_id", None)
        if profile_id:
            return str(profile_id)
    declared = payload.package.prediction_source_model_ids.get(role)
    return None if declared is None else str(declared)


def _producing_model_identity(
    payload: SamplePayload, target_role: str
) -> ProducingModelIdentity | None:
    """The structured producing identity for ``target_role``'s mask, if any.

    A producing identity is declared under the ``*_predicted`` companion role,
    so ``"cilium"`` is looked up as ``"cilium_predicted"``. Returns ``None`` for
    a hand-annotated mask, which no model produced.
    """

    role = f"{target_role}_predicted"
    return payload.package.prediction_source_model_identities.get(role)


def _validate_path_source(
    path_source: str | None,
    path_source_sha256: str | None,
) -> None:
    if path_source is not None and not path_source.strip():
        raise ValueError("path_source must be non-empty when provided")
    if path_source_sha256 is not None:
        require_sha256(path_source_sha256, "path_source_sha256")


def _parent_assignment_source_from_link(link: object) -> str:
    source = getattr(link, "assignment_source", None)
    if source is None:
        raise ValueError("parent link is missing required assignment_source")
    return str(source)


def _validate_parent_link_source_parent_pair(link: object) -> None:
    source = _parent_assignment_source_from_link(link)
    parent_id = getattr(link, "parent_nucleus_id", None)
    cilium_id = getattr(link, "cilium_id", None)
    # A flagged proximity prediction may carry no parent: the search found
    # no nucleus in cap, and the contract admits exactly that combination
    # as an unresolved suggestion rather than a claim.
    unresolved_prediction = (
        source == "proximity_predicted"
        and getattr(link, "predicted_confidence", None) == "flagged"
    )
    if (
        parent_id is None
        and source != "orphan"
        and source not in MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES
        and source not in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES
        and not unresolved_prediction
    ):
        raise ValueError(
            "non-orphan parent link requires parent_nucleus_id; "
            f"cilium_id={cilium_id!r}, assignment_source={source!r}"
        )
    if parent_id is not None and source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES:
        raise ValueError(
            "a withdrawn-parent link requires parent_nucleus_id=None; "
            f"cilium_id={cilium_id!r}, assignment_source={source!r}"
        )
    if parent_id is not None and source == "orphan":
        raise ValueError(
            f"orphan parent link requires parent_nucleus_id=None; cilium_id={cilium_id!r}"
        )


def _validate_parent_assignment_state(
    *,
    parent_nucleus_id: int | None,
    is_orphan: bool | None,
    parent_assignment_source: str | None,
    distance_to_parent_nucleus_um: float | None,
    distance_to_parent_nucleus_boundary_um: float | None,
    allow_missing_parent_boundary_distance: bool,
    parent_nucleus_id_correction_scope: str | None,
    annotator: str | None,
    parent_link_base_inference_hash: str | None,
    parent_link_predicted_confidence: str | None,
) -> str | None:
    """Refuse a per-cilium row whose parentage fields contradict each other.

    A row is in one of four states: linked (a parent id, ``is_orphan``
    False, a non-orphan source, the centroid distance and correction scope,
    and the boundary distance unless allowed missing; a reviewed source
    needs the ``persistent`` scope); withdrawn (a cardinality-demoted
    source, ``is_orphan`` False, no distances or scope); orphan
    (``is_orphan`` True, an orphan or model no-parent source, no distances
    or scope); or unresolved (no source, distances or scope, except a
    flagged proximity prediction that found no parent). A predicted
    confidence belongs to ``proximity_predicted`` alone, which requires
    one; a reviewed source requires a real annotator. Returns
    ``parent_assignment_source``; raises ``ValueError`` (``TypeError`` for a
    non-boolean ``is_orphan``) otherwise.
    """
    if is_orphan is not None and not isinstance(is_orphan, bool):
        raise TypeError(f"is_orphan must be a bool or None, got {type(is_orphan).__name__}")
    if parent_assignment_source is not None and (
        not isinstance(parent_assignment_source, str)
        or parent_assignment_source not in PARENT_ASSIGNMENT_SOURCES
    ):
        raise ValueError(
            f"parent_assignment_source must be one of {PARENT_ASSIGNMENT_SOURCES} or None"
        )
    if parent_assignment_source == "proximity_predicted":
        # A machine-suggested positive parent link is export-sufficient and
        # measurable whether the model auto-confirmed it or flagged it as
        # low-confidence; the row preserves the confidence column either way.
        # ParentLink validation already constrains the value to this set, and
        # the row builder mirrors it rather than demanding auto_confirmed.
        if parent_link_predicted_confidence not in PREDICTED_CONFIDENCE_VALUES:
            raise ValueError(
                "proximity_predicted parent assignments require "
                "parent_link_predicted_confidence in "
                f"{sorted(PREDICTED_CONFIDENCE_VALUES)}"
            )
    elif parent_link_predicted_confidence is not None:
        raise ValueError(
            "parent_link_predicted_confidence is only valid for "
            "parent_assignment_source='proximity_predicted'"
        )

    has_parent = parent_nucleus_id is not None
    has_centroid_distance = distance_to_parent_nucleus_um is not None
    has_boundary_distance = distance_to_parent_nucleus_boundary_um is not None
    has_scope = parent_nucleus_id_correction_scope is not None
    if has_scope and parent_nucleus_id_correction_scope not in PARENT_LINK_SCOPES:
        raise ValueError(
            "parent_nucleus_id_correction_scope must be one of "
            f"{sorted(PARENT_LINK_SCOPES)} or None"
        )

    if has_parent:
        if is_orphan is not False:
            raise ValueError("is_orphan must be False when parent_nucleus_id is set")
        if parent_assignment_source in (None, "orphan"):
            raise ValueError(
                "parent_assignment_source must be a non-orphan source when parent_nucleus_id is set"
            )
        if not (has_centroid_distance and has_scope):
            raise ValueError(
                "accepted non-orphan rows require centroid distance and "
                "parent_nucleus_id_correction_scope"
            )
        if (
            parent_assignment_source in REVIEWED_ASSIGNMENT_SOURCES
            and parent_nucleus_id_correction_scope != "persistent"
        ):
            raise ValueError(
                "reviewed parent assignments require "
                "parent_nucleus_id_correction_scope='persistent'"
            )
        if not has_boundary_distance and not allow_missing_parent_boundary_distance:
            raise ValueError("accepted non-orphan rows require boundary distance")
    elif parent_assignment_source in CARDINALITY_DEMOTED_ASSIGNMENT_SOURCES:
        # The third parentage state: a real cilium with no parent that is not
        # an orphan. The cascade named a parent and the solitary-cilium rule
        # withdrew it, so `is_orphan` is False (no head claimed absence), yet
        # there is no nucleus to carry a distance to. Both of the other
        # branches would reject this: the has_parent branch needs a parent, and
        # the orphan branch needs is_orphan True.
        if is_orphan is not False:
            raise ValueError(
                "is_orphan must be False on a withdrawn-parent row; the "
                "cascade named a parent and a cardinality rule removed it, "
                "which is not a no-parent claim"
            )
        if has_centroid_distance or has_boundary_distance or has_scope:
            raise ValueError(
                "withdrawn-parent rows must not carry parent distances or "
                "parent_nucleus_id_correction_scope; the parent they were "
                "measured against is no longer theirs"
            )
    else:
        if is_orphan is False:
            raise ValueError("parent_nucleus_id must be set when is_orphan is False")
        if is_orphan is True:
            if (
                parent_assignment_source != "orphan"
                and parent_assignment_source
                not in MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES
            ):
                raise ValueError(
                    "parent_assignment_source must be 'orphan' or a source "
                    "that carries a model no-parent claim "
                    f"({sorted(MODEL_CLAIMED_ABSENCE_ASSIGNMENT_SOURCES)}) "
                    "when is_orphan is True"
                )
            if has_centroid_distance or has_boundary_distance or has_scope:
                raise ValueError(
                    "orphan rows must not carry parent distances or "
                    "parent_nucleus_id_correction_scope"
                )
        else:
            # Two unresolved states. A cilium nobody has linked carries
            # nothing. A cilium the proximity rule searched for and found
            # no nucleus in cap keeps the source and its flagged confidence,
            # so the row says a rule looked and came up empty rather than
            # that nobody looked; it still carries no parent distances and
            # no correction scope, because there is no parent.
            unresolved_prediction = (
                parent_assignment_source == "proximity_predicted"
                and parent_link_predicted_confidence == "flagged"
            )
            if (
                (parent_assignment_source is not None and not unresolved_prediction)
                or has_centroid_distance
                or has_boundary_distance
                or has_scope
            ):
                raise ValueError(
                    "unreviewed parent assignment rows must leave source, "
                    "distances, and correction scope empty, unless the source "
                    "is a flagged proximity prediction that found no parent"
                )

    # A link record names its source but neither who made it nor when, so the
    # row carries no per-link author or time. A reviewed source still asserts
    # that a person decided the parentage, and the only person a package names
    # is its annotator; a reviewed row with none would claim a human decision
    # with no human on record.
    if parent_assignment_source in REVIEWED_ASSIGNMENT_SOURCES and (
        annotator is None or is_unacceptable_annotator_identity(annotator)
    ):
        raise ValueError(
            "reviewed parent assignments require a real annotator on the row"
        )
    if parent_assignment_source is None and (
        parent_link_base_inference_hash is not None
        or parent_link_predicted_confidence is not None
    ):
        raise ValueError(
            "parent-link provenance must be empty when parent assignment is unreviewed"
        )
    return parent_assignment_source


def _validate_timestamp_utc(value: str, *, field_name: str) -> str:
    """Return ``value`` if it is an ISO-8601 timestamp at UTC offset zero (``Z`` allowed)."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 UTC timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{field_name} must include a UTC offset")
    return value


def _timestamp_now_utc() -> str:
    """The current UTC time to the second, as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_nucleus_mask(
    mask: np.ndarray,
    *,
    image_shape_hw: tuple[int, int],
) -> None:
    if mask.ndim != 2:
        raise ValueError(f"nucleus companion mask must be 2-D, got {mask.ndim}D")
    if mask.shape != image_shape_hw:
        raise ValueError(
            "nucleus companion mask shape "
            f"{mask.shape} does not match primary mask shape {image_shape_hw}"
        )
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"nucleus companion mask must use an integer dtype, got {mask.dtype}")
    if np.any(mask < 0):
        raise ValueError("nucleus companion mask labels must be non-negative")
