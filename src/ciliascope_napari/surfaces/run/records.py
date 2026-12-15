"""Small value records shared by the Run surface modules."""

from __future__ import annotations

from dataclasses import dataclass

from ciliascope.contracts.cilium_detection_bounds import (
    MAXIMUM_CILIUM_LENGTH_UM,
    MINIMUM_CILIUM_LENGTH_UM,
)

from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    ParentLink,
)


@dataclass(frozen=True)
class RunLogContext:
    target: str
    runner_id: str | None
    profile_id: str | None
    device: str | None
    merge_policy: str
    start_elapsed_seconds: float


@dataclass(frozen=True)
class NucleusRunContext:
    sample_id: str | None
    source_paths: tuple[str, ...]
    pixel_size_um: float | None
    channel_marker_ids: tuple[str | None, ...]
    image_layer_id: int | None
    nucleus_mask_layer_id: int | None
    nucleus_run_shape: tuple[int, ...] | None
    parent_links: tuple[tuple[int, ParentLink], ...]


@dataclass(frozen=True)
class CiliumProfileFallback:
    """Recorded-but-unavailable cilium profile and selected fallback."""

    recorded_id: str
    fallback_profile_id: str | None
    fallback_display_name: str | None


@dataclass(frozen=True)
class CiliumFilterDefaults:
    """The cilium filter values a model starts from.

    The four morphology thresholds come from the model; the length span is
    the same documented 0 to 10 µm for every model, since none records one.
    """

    min_major_diameter_um: float
    min_aspect_ratio: float
    min_object_area_um2: float
    min_mean_intensity: float
    min_cilium_length_um: float = MINIMUM_CILIUM_LENGTH_UM
    max_cilium_length_um: float = MAXIMUM_CILIUM_LENGTH_UM


@dataclass(frozen=True)
class CiliumRunContext:
    sample_id: str | None
    source_paths: tuple[str, ...]
    pixel_size_um: float | None
    channel_marker_ids: tuple[str | None, ...]
    # The channel the cilium model reads; naming another channel while a run
    # is out makes its result stale even when no stain changed.
    cilium_model_channel_index: int | None
    image_layer_ids: tuple[int, ...]
    schema_id: str | None
    mask_layer_id: int | None
    nucleus_mask_layer_id: int | None
    parent_links: tuple[tuple[int, ParentLink], ...]
    basal_body_annotations: tuple[tuple[int, BasalBodyAnnotation], ...]
    cilium_run_shape: tuple[int, ...] | None


def format_cilium_profile_fallback(fallback: CiliumProfileFallback) -> str:
    if fallback.fallback_display_name is None:
        return "These cilia were found with a model that is not installed."
    return (
        "These cilia were found with a model that is not installed; finding "
        f"again uses {fallback.fallback_display_name}."
    )
