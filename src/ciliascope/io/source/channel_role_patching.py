"""Pure channel-role patching and role-conflict detection for loaded samples.

Patching functions return copies with only ``channels`` replaced, working on both
headless ``SampleRead`` and GUI samples.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ciliascope.contracts.channels import (
    ChannelAssignment,
    ChannelLayoutBinding,
    SampleChannels,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.source.channel_conventions import ChannelConvention
from ciliascope.io.source.loaders import (
    channel_sibling_marker_id_for,
    resolve_channel_sibling_tiffs,
)
from ciliascope.knowledge.markers import (
    UNKNOWN_STAIN_MARKER_ID,
    MarkerLibrary,
)


def fill_unidentified_channels(
    channels: SampleChannels | None,
    channel_count: int,
    deferred_contested_indices: tuple[int, ...] = (),
    source_plane_indices: Mapping[int, int] | None = None,
) -> SampleChannels:
    """Fill missing indices in ``range(channel_count)`` with ``unknown-stain``
    (``marker_id_source=None``), preserving existing assignments.

    Marks filled indices in ``deferred_contested_indices`` with
    ``deferred_contested=True`` and attaches ``source_plane_indices`` to filled
    channels or existing assignments lacking one. Raises ``ValueError`` for
    negative/out-of-range counts or indices and ``TypeError`` for non-integer indices
    (including ``bool``).
    """

    if channel_count < 0:
        raise ValueError(f"channel_count must be non-negative, got {channel_count}")
    existing_by_index = {a.index: a for a in (channels or SampleChannels())}
    out_of_range = sorted(i for i in existing_by_index if i >= channel_count)
    if out_of_range:
        raise ValueError(
            "channel assignment indices "
            f"{out_of_range} exceed image channel count {channel_count}"
        )
    deferred = set(deferred_contested_indices)
    if any(isinstance(index, bool) or not isinstance(index, int) for index in deferred):
        raise TypeError("deferred contested indices must be integers")
    deferred_out_of_range = sorted(
        index for index in deferred if index < 0 or index >= channel_count
    )
    if deferred_out_of_range:
        raise ValueError(
            "deferred contested indices "
            f"{deferred_out_of_range} exceed image channel count {channel_count}"
        )
    source_planes = dict(source_plane_indices or {})
    for index, source_plane in source_planes.items():
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("source plane channel indices must be integers")
        if index < 0 or index >= channel_count:
            raise ValueError(
                f"source plane channel index {index} exceeds image channel count "
                f"{channel_count}"
            )
        if isinstance(source_plane, bool) or not isinstance(source_plane, int):
            raise TypeError("source plane indices must be integers")
        if source_plane < 0:
            raise ValueError("source plane indices must be non-negative")
    filled: list[ChannelAssignment] = []
    for index in range(channel_count):
        existing = existing_by_index.get(index)
        if existing is not None:
            filled.append(
                replace(existing, source_plane_index=source_planes[index])
                if existing.source_plane_index is None and index in source_planes
                else existing
            )
            continue
        filled.append(
            ChannelAssignment(
                index=index,
                marker_id=UNKNOWN_STAIN_MARKER_ID,
                marker_id_source=None,
                display_name="UNKNOWN-STAIN",
                deferred_contested=index in deferred,
                source_plane_index=source_planes.get(index),
            )
        )
    return SampleChannels(assignments=tuple(filled))


def _role_for_path_via_annotation_manifest(
    path: Path,
    manifest: Any,
    convention: ChannelConvention,
) -> tuple[str, str] | None:
    """Return ``(marker_id, source)`` for ``path`` when the manifest enumerates it."""

    basename = path.name
    if basename not in manifest.enumerated_channel_filenames:
        return None
    if manifest.source_files_schema == "nucleus_cilia":
        if basename == manifest.nucleus_channel_filename:
            return ("dapi", "user_confirmed")
        if basename == manifest.cilia_channel_filename:
            return ("arl13b", "user_confirmed")
        return None
    on_disk = (
        resolve_channel_sibling_tiffs(path, channel_conventions=(convention,)) or ()
        if path.parent.is_dir()
        else ()
    )
    known_paths = tuple(dict.fromkeys((
        *on_disk,
        *(path.parent / name for name in manifest.enumerated_channel_filenames),
    )))
    marker_id = channel_sibling_marker_id_for(
        path,
        channel_conventions=(convention,),
        sibling_paths=known_paths,
    )
    if marker_id is None:
        return None
    return (marker_id, "user_confirmed")


def apply_annotation_manifest_roles_to_loaded_sample(
    loaded: Any,
    manifest: Any,
    convention: ChannelConvention,
) -> Any:
    """Return a copy of ``loaded`` upgrading manifest-enumerated channels to
    ``user_confirmed`` provenance. Maps ``nucleus_cilia`` manifest files to
    ``dapi``/``arl13b`` and numbered channels via ``convention`` (using all channel
    files so unnamed measurement channels are not confirmed). Unenumerated channels
    keep existing assignments. Raises ``CiliaScopeError`` (``LOADER_NOT_RECOGNIZED``)
    if channel count and path count differ.
    """

    channel_paths = tuple(loaded.channel_layer_paths or loaded.source_paths)
    if len(channel_paths) != len(loaded.channels):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=(
                "channel-marker tuple length does not match source-path "
                f"length: {len(loaded.channels)} channels vs "
                f"{len(channel_paths)} paths"
            ),
            context={
                "source_paths": [str(p) for p in loaded.source_paths],
                "channel_layer_paths": [str(p) for p in channel_paths],
            },
        )

    existing_by_index = {assignment.index: assignment for assignment in loaded.channels}
    new_assignments: list[ChannelAssignment] = []
    for index, path in enumerate(channel_paths):
        existing = existing_by_index.get(index)
        display_name = existing.display_name if existing is not None else ""
        resolved = _role_for_path_via_annotation_manifest(path, manifest, convention)
        if resolved is not None:
            marker_id, source = resolved
            new_assignments.append(
                ChannelAssignment(
                    index=index,
                    marker_id=marker_id,
                    marker_id_source=source,
                    display_name=display_name or marker_id.upper(),
                    source_plane_index=(
                        None if existing is None else existing.source_plane_index
                    ),
                )
            )
            continue
        # A manifest that does not enumerate this channel or cannot name
        # its stain gives it no confirmed identity. Keep what the loader
        # read, including unknown-stain for a channel with no stain read.
        if existing is not None:
            new_assignments.append(existing)
            continue
        new_assignments.append(
            ChannelAssignment(
                index=index,
                marker_id=UNKNOWN_STAIN_MARKER_ID,
                marker_id_source="inferred",
                display_name="UNKNOWN-STAIN",
            )
        )

    return replace(loaded, channels=SampleChannels(assignments=tuple(new_assignments)))


def apply_cohort_default_bindings_to_loaded_sample(
    loaded: Any,
    manifest: Any,
    signature: str,
    *,
    library: MarkerLibrary | None = None,
) -> Any:
    """Return ``loaded`` with the cohort manifest's unique ``default_channel_bindings``
    entry for ``signature`` applied, or ``loaded`` unchanged if none matches.

    Raises ``CiliaScopeError`` (``LOADER_NOT_RECOGNIZED``) on duplicate bindings for
    ``signature`` or markers absent from ``library``.
    """

    matching = [
        binding
        for binding in manifest.default_channel_bindings
        if binding.signature == signature
    ]
    if not matching:
        return loaded
    if len(matching) > 1:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
            message=(
                "cohort manifest contains duplicate default_channel_bindings "
                f"for signature {signature!r}"
            ),
            context={"signature": signature},
        )
    return apply_channel_layout_binding(loaded, matching[0], library=library)


def apply_channel_layout_binding(
    loaded: Any,
    binding: ChannelLayoutBinding,
    *,
    library: MarkerLibrary | None = None,
) -> Any:
    """Return a copy of ``loaded`` applying ``binding`` with source ``cohort_manifest``,
    leaving unlisted channels unchanged.

    Raises ``CiliaScopeError`` (``LOADER_NOT_RECOGNIZED``) if ``library`` is given
    and omits any declared ``marker_id``.
    """

    if library is not None:
        for index, marker_id in binding.bindings.items():
            if marker_id not in library:
                raise CiliaScopeError(
                    code=CiliaScopeErrorCode.LOADER_NOT_RECOGNIZED,
                    message=(
                        "channel layout binding declares unknown marker_id "
                        f"{marker_id!r} for channel index {index} under "
                        f"signature {binding.signature!r}; the merged marker "
                        "library does not carry an entry with this identifier."
                    ),
                    context={
                        "signature": binding.signature,
                        "channel_index": index,
                        "marker_id": marker_id,
                    },
                )

    new_assignments: list[ChannelAssignment] = []
    for assignment in loaded.channels:
        declared_marker = binding.bindings.get(assignment.index)
        if declared_marker is None:
            new_assignments.append(assignment)
            continue
        display_name = (
            assignment.display_name
            if assignment.display_name
            else declared_marker.upper()
        )
        new_assignments.append(
            ChannelAssignment(
                index=assignment.index,
                marker_id=declared_marker,
                marker_id_source="cohort_manifest",
                display_name=display_name,
                source_plane_index=assignment.source_plane_index,
            )
        )
    return replace(loaded, channels=SampleChannels(assignments=tuple(new_assignments)))


@dataclass(frozen=True)
class RoleConflictReport:
    """Duplicate-channel conflict report: ``has_conflict``, sorted
    ``conflicting_indices``, and ``role_groups`` mapping each conflicting index to
    sorted role ids.
    """

    has_conflict: bool
    conflicting_indices: tuple[int, ...]
    role_groups: dict[int, tuple[str, ...]] = field(default_factory=dict)


def resolve_role_conflicts(
    selection: Mapping[str, int | None],
) -> RoleConflictReport:
    """Return a :class:`RoleConflictReport` for any channel index claimed by more than
    one role in ``selection`` (ignoring ``None`` entries).
    """

    by_channel: dict[int, list[str]] = {}
    for role_id, channel_index in selection.items():
        if channel_index is None:
            continue
        by_channel.setdefault(channel_index, []).append(role_id)
    conflicting_indices: list[int] = []
    role_groups: dict[int, tuple[str, ...]] = {}
    for channel_index, roles_here in sorted(by_channel.items()):
        if len(roles_here) > 1:
            conflicting_indices.append(channel_index)
            role_groups[channel_index] = tuple(sorted(roles_here))
    return RoleConflictReport(
        has_conflict=bool(conflicting_indices),
        conflicting_indices=tuple(conflicting_indices),
        role_groups=role_groups,
    )


__all__ = [
    "RoleConflictReport",
    "_role_for_path_via_annotation_manifest",
    "apply_annotation_manifest_roles_to_loaded_sample",
    "apply_cohort_default_bindings_to_loaded_sample",
    "apply_channel_layout_binding",
    "resolve_role_conflicts",
]
