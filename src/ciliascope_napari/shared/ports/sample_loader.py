"""What the shell and the other tabs may read from, and ask of, the Load images tab.

``SampleLoaderExportPort`` is the read side: the loaded sample's identity,
pixel size, cohort metadata and channel-role state, with the change signals a
consumer connects to. ``SampleLoadApplicationPort`` is the write side the
sample-load lifecycle drives: applying a loaded sample, switching fields of
view, and restoring identity and user-supplied metadata. The Load images tab builds
both from its section; consumers hold only these types.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ciliascope.contracts.metadata_slots import MetadataSlot


def _default_active_conventions() -> None:
    return None


def _never() -> bool:
    return False


@dataclass(frozen=True)
class SampleLoaderExportPort:
    current_sample_id: Callable[[], str]
    current_sample_id_is_present: Callable[[], bool]
    sample_id_changed: Any
    current_slide_id: Callable[[], str]
    slide_id_changed: Any
    current_experiment_id: Callable[[], str | None]
    current_annotator: Callable[[], str]
    annotator_changed: Any
    current_identity_issue: Callable[[], str | None]
    current_pixel_size_um: Callable[[], float]
    current_pixel_size_um_exact: Callable[[], float | None]
    current_pixel_size_um_source: Callable[[], Any]
    pixel_size_changed: Any
    pixel_size_plausibility_unresolved: Callable[[], bool]
    pixel_size_plausibility_message: Callable[[], str | None]
    current_microscope: Callable[[], str | None]
    microscope_changed: Any
    current_protocol: Callable[[], str | None]
    protocol_changed: Any
    current_cell_line: Callable[[], str | None]
    cell_line_changed: Any
    current_acquisition_date: Callable[[], str | None]
    acquisition_date_changed: Any
    current_cohort_metadata: Callable[[], dict[str, object]]
    current_cohort_metadata_sources: Callable[[], dict[str, str]]
    top_level_metadata_export_slots: Callable[[], dict[str, MetadataSlot]]
    cohort_metadata_export_slots: Callable[[], dict[str, MetadataSlot]]
    legacy_unattested_provenance_fields: Callable[[], tuple[str, ...]]
    has_role_conflict: Callable[[], bool]
    has_unresolved_unassigned_channels: Callable[[], bool]
    contested_unset_channel_indices: Callable[[], tuple[int, ...]]
    acknowledged_unidentified_channel_indices: Callable[[], tuple[int, ...]]
    acknowledged_unidentified_channel_filenames: Callable[[], tuple[str, ...]]
    pixel_size_conflict_unresolved: Callable[[], bool]
    # Whether the pixel size in use was settled by the source chosen for
    # the folder's conflicts, which the folder's record keeps, not the image's.
    pixel_size_follows_the_folders_choice: Callable[[], bool] = _never


@dataclass(frozen=True)
class SampleLoadApplicationPort:
    refresh_after_sample_loaded: Callable[..., None]
    has_user_supplied_annotator: Callable[[], bool]
    identity_fields_are_populating: Callable[[], bool]
    reset_calibration: Callable[..., None]
    active_convention: Callable[[], Any]
    show_convention_in_force: Callable[[Any], None]
    retire_previous_sample: Callable[..., None]
    apply_loaded_sample: Callable[[Any], None]
    load_fov_at_index: Callable[[int], bool]
    activate_fov_index: Callable[[int], None]
    update_fov_navigation_state: Callable[[], None]
    sample_load_viewer: Callable[[], object]
    current_marker_colormaps: Callable[[], dict]
    current_marker_gamma: Callable[[], dict[str, float]]
    current_marker_contrast_percentiles: Callable[[], dict[str, tuple[float, float]]]
    apply_package_identity: Callable[..., None]
    current_annotator_source: Callable[[], str | None]
    current_annotator_origin: Callable[[], str | None]
    apply_annotator_identity: Callable[..., None]
    current_user_supplied_fov_metadata: Callable[[], dict[str, str]]
    apply_user_supplied_fov_metadata: Callable[[dict[str, str]], None]
    apply_loaded_pixel_size: Callable[..., None]
    pixel_size_in_use: Callable[[], Any]
    keep_pixel_size_in_use: Callable[[Any], bool]
    populate_channel_markers: Callable[[], None]
    current_fov_identity: Callable[[], str | None]
    fail: Callable[[str], None]
    active_conventions: Callable[[], tuple[Any, ...] | None] = (
        _default_active_conventions
    )
