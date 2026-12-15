"""Derive channel-role bindings for declared cilium-localized signal markers.

Resolves the segmentation channel via ``cilium_model_channel`` (named channel, else
ARL13B, else sole cilium-body stain) and binds every other cilium-body stain to
``intensity_along_centerline``, ``intensity_within_mask``, and
``background_subtracted_intensity`` according to what the profile measures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.contracts.measurement_profile import (
    NOT_MEASURED_ESTIMATOR_ID,
    MeasurementProfile,
)
from ciliascope.contracts.measurement_roles import MeasurementRoleBinding
from ciliascope.contracts.within_mask_scalars import WITHIN_MASK_ROLE_KIND
from ciliascope.contracts.background_subtracted_scalars import (
    BACKGROUND_PARAMETER_KEYS,
    BACKGROUND_SUBTRACTED_QUANTITY,
    BACKGROUND_SUBTRACTED_ROLE_KIND,
)
from ciliascope.knowledge.channels.input_bindings import (
    cilium_model_channel,
    measured_cilium_stains,
)
from ciliascope.knowledge.markers import MarkerLibrary, load_marker_library

CENTERLINE_ROLE_KIND = "intensity_along_centerline"


def signal_marker_ids(
    channels: SampleChannels,
    *,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
) -> tuple[str, ...]:
    """Cilium-body markers on channels other than the one the cilium model reads, sorted.

    Empty when the declared stains and ``named_channel_index`` settle no
    channel for the model. A named channel that carries no cilium-body stain
    raises ``ValueError``.
    """

    library = marker_library if marker_library is not None else load_marker_library()
    return measured_cilium_stains(channels, library, named_channel_index=named_channel_index)


def signal_markers_among(
    marker_ids_by_channel: Sequence[str | None],
    library: MarkerLibrary,
    *,
    named_channel_index: int | None = None,
) -> tuple[str, ...]:
    """Return sorted signal marker IDs from per-channel marker declarations using the
    ``signal_marker_ids`` rule.
    """

    channels = SampleChannels(
        assignments=tuple(
            ChannelAssignment(
                index=index,
                marker_id=marker_id,
                marker_id_source=None,
                display_name=marker_id,
            )
            for index, marker_id in enumerate(marker_ids_by_channel)
            if marker_id
        )
    )
    return measured_cilium_stains(channels, library, named_channel_index=named_channel_index)


def segmentation_marker_id(
    channels: SampleChannels,
    *,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
) -> str | None:
    """The stain on the channel the cilium model reads, or ``None`` when none is settled."""

    library = marker_library if marker_library is not None else load_marker_library()
    resolved = cilium_model_channel(channels, library, named_channel_index=named_channel_index)
    return None if resolved.assignment is None else resolved.assignment.marker_id


def markers_profiled_along_cilium(
    profile: MeasurementProfile,
    channels: SampleChannels | None,
    *,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
) -> tuple[str, ...]:
    """List declared centerline signals, prefixed by the segmentation marker when its
    profile sampler is enabled.
    """

    if channels is None or not channels.assignments:
        return ()
    library = marker_library if marker_library is not None else load_marker_library()
    markers: list[str] = []
    sampler = profile.estimators["intensity_profile"]
    if sampler.estimator_id != NOT_MEASURED_ESTIMATOR_ID:
        segmentation = segmentation_marker_id(
            channels, marker_library=library, named_channel_index=named_channel_index
        )
        if segmentation is not None:
            markers.append(segmentation)
    bound = with_signal_role_bindings(
        profile, channels, marker_library=library, named_channel_index=named_channel_index
    )
    declared = {assignment.marker_id for assignment in channels}
    markers.extend(
        binding.marker_id
        for binding in bound.role_bindings
        if binding.role_kind == CENTERLINE_ROLE_KIND
        and binding.marker_id in declared
        and binding.marker_id not in markers
    )
    return tuple(markers)


def markers_measured_within_mask(
    profile: MeasurementProfile,
    channels: SampleChannels | None,
    *,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
) -> tuple[str, ...]:
    """List declared within-mask and background-subtracted signals. Prepend the
    segmentation marker when either corresponding estimator is enabled. Explicit
    signal bindings still apply independently.
    """

    if channels is None or not channels.assignments:
        return ()
    library = marker_library if marker_library is not None else load_marker_library()
    markers: list[str] = []
    if any(
        profile.estimators[quantity].estimator_id != NOT_MEASURED_ESTIMATOR_ID
        for quantity in ("intensity_within_mask", BACKGROUND_SUBTRACTED_QUANTITY)
    ):
        segmentation = segmentation_marker_id(
            channels, marker_library=library, named_channel_index=named_channel_index
        )
        if segmentation is not None:
            markers.append(segmentation)
    bound = with_signal_role_bindings(
        profile, channels, marker_library=library, named_channel_index=named_channel_index
    )
    declared = {assignment.marker_id for assignment in channels}
    for binding in bound.role_bindings:
        if (
            binding.role_kind in (WITHIN_MASK_ROLE_KIND, BACKGROUND_SUBTRACTED_ROLE_KIND)
            and binding.marker_id in declared
            and binding.marker_id not in markers
        ):
            markers.append(binding.marker_id)
    return tuple(markers)


def with_signal_role_bindings(
    profile: MeasurementProfile,
    channels: SampleChannels | None,
    *,
    marker_library: MarkerLibrary | None = None,
    named_channel_index: int | None = None,
    signal_markers: Sequence[str] | None = None,
) -> MeasurementProfile:
    """Bind additional signal markers to the measured intensity quantities in quantity
    then marker order. Centerline profiles require tip_base. Keep explicit bindings
    and preserve the fingerprint when no new bindings apply.
    """

    if profile.role_bindings:
        return profile
    if signal_markers is not None:
        markers = tuple(signal_markers)
    elif channels is None:
        return profile
    else:
        markers = signal_marker_ids(
            channels, marker_library=marker_library, named_channel_index=named_channel_index
        )
    if not markers:
        return profile
    bindings: list[MeasurementRoleBinding] = []
    sampler = profile.estimators["intensity_profile"]
    tip_base = profile.estimators["tip_base"]
    if NOT_MEASURED_ESTIMATOR_ID not in (sampler.estimator_id, tip_base.estimator_id):
        bindings.extend(
            MeasurementRoleBinding(
                role_kind=CENTERLINE_ROLE_KIND,
                marker_id=marker_id,
                geometry="cilium-centerline",
                parameters={
                    "radius_um": sampler.parameters["radius_um"],
                    "endpoint_fraction": sampler.parameters["endpoint_fraction"],
                    "end_window_um": sampler.parameters["end_window_um"],
                },
                version=sampler.version,
            )
            for marker_id in markers
        )
    within_mask = profile.estimators["intensity_within_mask"]
    if within_mask.estimator_id != NOT_MEASURED_ESTIMATOR_ID:
        bindings.extend(
            MeasurementRoleBinding(
                role_kind=WITHIN_MASK_ROLE_KIND,
                marker_id=marker_id,
                geometry="cilium-mask",
                parameters={},
                version=within_mask.version,
            )
            for marker_id in markers
        )
    background = profile.estimators[BACKGROUND_SUBTRACTED_QUANTITY]
    if background.estimator_id != NOT_MEASURED_ESTIMATOR_ID:
        bindings.extend(
            MeasurementRoleBinding(
                role_kind=BACKGROUND_SUBTRACTED_ROLE_KIND,
                marker_id=marker_id,
                geometry="cilium-mask",
                parameters={key: background.parameters[key] for key in BACKGROUND_PARAMETER_KEYS},
                version=background.version,
            )
            for marker_id in markers
        )
    if not bindings:
        return profile
    return replace(profile, role_bindings=tuple(bindings))


__all__ = [
    "CENTERLINE_ROLE_KIND",
    "markers_measured_within_mask",
    "markers_profiled_along_cilium",
    "segmentation_marker_id",
    "signal_marker_ids",
    "signal_markers_among",
    "with_signal_role_bindings",
]
