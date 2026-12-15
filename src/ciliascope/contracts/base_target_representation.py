"""Closed manifest contract for conditioned-cilium base targets."""

from __future__ import annotations

from collections.abc import Mapping

BASE_TARGET_COORDINATE_HEATMAP_V1 = "coordinate_heatmap_v1"
BASE_TARGET_ENDPOINT_SIDE_V1 = "endpoint_side_v1"
BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1 = "endpoint_side_attested_v1"
BASE_TARGET_UNAVAILABLE_V1 = "unavailable_v1"

BASE_TARGET_PARENT_LINK = "parent_link_base"
BASE_TARGET_REVIEWED_BASAL_BODY = "reviewed_basal_body"
# Every base coordinate an exported package carries supervises the base side,
# whoever placed it: a parent-link base, a person's basal-body point, or a
# point a recipe predicted and the annotator exported. A cilium still gets no
# side when the annotator recorded its basal body as not visible, when its
# base coordinates point to opposite ends and no recorded conflict decision
# picks one, when no centerline can be derived from its mask, or when a
# coordinate is equidistant from both ends.
BASE_TARGET_ATTESTED_COORDINATES = "attested_base_coordinates"
BASE_TARGET_UNAVAILABLE = "unavailable"

_BASE_TARGET_REPRESENTATIONS: dict[str, dict[str, str]] = {
    BASE_TARGET_COORDINATE_HEATMAP_V1: {
        "kind": "coordinate_heatmap",
        "version": BASE_TARGET_COORDINATE_HEATMAP_V1,
        "endpoint_source": "none",
        "positive_evidence": "coordinate_base_point",
        "not_visible_policy": "reviewed_zero_heatmap",
        "predicted_record_policy": "excluded_from_reviewed_basal_policy",
    },
    BASE_TARGET_ENDPOINT_SIDE_V1: {
        "kind": "endpoint_side_classifier",
        "version": BASE_TARGET_ENDPOINT_SIDE_V1,
        "endpoint_source": "centerline-skeletonize",
        "positive_evidence": "reviewed_or_calibrated_base_point",
        "not_visible_policy": "counted_but_not_side_supervised",
        "predicted_record_policy": "excluded_from_supervision",
    },
    BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1: {
        "kind": "endpoint_side_classifier",
        "version": BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1,
        "endpoint_source": "centerline-skeletonize",
        "positive_evidence": "any_exported_base_coordinate",
        "not_visible_policy": "counted_but_not_side_supervised",
        "predicted_record_policy": "supervised_and_counted_separately",
    },
    BASE_TARGET_UNAVAILABLE_V1: {
        "kind": "unavailable",
        "version": BASE_TARGET_UNAVAILABLE_V1,
        "endpoint_source": "none",
        "positive_evidence": "none",
        "not_visible_policy": "excluded",
        "predicted_record_policy": "excluded_from_supervision",
    },
}

_BASE_TARGET_POLICIES = frozenset(
    {
        BASE_TARGET_PARENT_LINK,
        BASE_TARGET_REVIEWED_BASAL_BODY,
        BASE_TARGET_ATTESTED_COORDINATES,
        BASE_TARGET_UNAVAILABLE,
    }
)


def base_target_representation_payload(representation: str) -> dict[str, str]:
    """Return the closed manifest payload for a base-target representation."""

    try:
        return dict(_BASE_TARGET_REPRESENTATIONS[str(representation)])
    except KeyError as err:
        raise ValueError(
            "base_target_representation must be one of "
            f"{sorted(_BASE_TARGET_REPRESENTATIONS)}, got {representation!r}"
        ) from err


def resolve_base_target_representation(
    manifest: Mapping[str, object],
) -> dict[str, str]:
    """Return the closed representation payload a manifest records.

    A manifest that records no ``base_target_representation`` reads as
    ``coordinate_heatmap_v1``; a recorded one must equal one of the closed
    payloads exactly.
    """

    raw = manifest.get("base_target_representation")
    if raw is None:
        return base_target_representation_payload(BASE_TARGET_COORDINATE_HEATMAP_V1)
    if not isinstance(raw, Mapping):
        raise ValueError("base_target_representation must be a mapping")
    kind = raw.get("kind")
    version = raw.get("version")
    for expected in _BASE_TARGET_REPRESENTATIONS.values():
        if kind == expected["kind"] and version == expected["version"]:
            payload = {str(key): str(value) for key, value in raw.items()}
            if payload != expected:
                raise ValueError(
                    f"base_target_representation must match the closed {version!r} payload"
                )
            return dict(expected)
    raise ValueError(
        "base_target_representation must be one of the closed representation "
        f"payloads, got kind={kind!r} version={version!r}"
    )


def validate_base_target_policy_pair(policy: str, representation: str) -> None:
    """Reject any policy/representation pair that could invent base labels."""

    if policy not in _BASE_TARGET_POLICIES:
        raise ValueError(
            f"base_target_policy must be one of {sorted(_BASE_TARGET_POLICIES)}, got {policy!r}"
        )
    base_target_representation_payload(representation)
    if policy == BASE_TARGET_UNAVAILABLE:
        if representation != BASE_TARGET_UNAVAILABLE_V1:
            raise ValueError(
                "base_target_policy='unavailable' requires "
                "base_target_representation='unavailable_v1'"
            )
        return
    if representation == BASE_TARGET_UNAVAILABLE_V1:
        raise ValueError(
            "base_target_representation='unavailable_v1' requires base_target_policy='unavailable'"
        )
    # The attested representation and policy name each other only: a reviewed
    # policy read through it would claim predicted points it excluded, and the
    # attested policy read through a reviewed representation would hide the
    # predicted points it supervises.
    if (representation == BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1) != (
        policy == BASE_TARGET_ATTESTED_COORDINATES
    ):
        raise ValueError(
            "endpoint_side_attested_v1 and base_target_policy='attested_base_coordinates' "
            "require each other"
        )
    if representation == BASE_TARGET_ENDPOINT_SIDE_V1 and policy != BASE_TARGET_REVIEWED_BASAL_BODY:
        raise ValueError(
            "endpoint_side_v1 requires base_target_policy='reviewed_basal_body'; "
            "parent-link base coordinates remain coordinate-heatmap targets"
        )


__all__ = [
    "BASE_TARGET_ATTESTED_COORDINATES",
    "BASE_TARGET_COORDINATE_HEATMAP_V1",
    "BASE_TARGET_ENDPOINT_SIDE_ATTESTED_V1",
    "BASE_TARGET_ENDPOINT_SIDE_V1",
    "BASE_TARGET_PARENT_LINK",
    "BASE_TARGET_REVIEWED_BASAL_BODY",
    "BASE_TARGET_UNAVAILABLE",
    "BASE_TARGET_UNAVAILABLE_V1",
    "base_target_representation_payload",
    "resolve_base_target_representation",
    "validate_base_target_policy_pair",
]
