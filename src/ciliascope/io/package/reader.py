"""Read canonical per-sample annotation packages."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ciliascope.contracts.serde import fingerprint_payload
from ciliascope.data.labels import foreground_labels
from ciliascope.hashing import hash_sample_array, sha256_of_file
from ciliascope.io.yaml_files import read_yaml
from ciliascope.io.package.manifest_file import (
    read_package_manifest,
    refuse_package_ciliaml_wrote,
)
from yaml import YAMLError
from ciliascope.contracts.validators import validated_sample_payload_path
from ciliascope.contracts.annotation_status import derive_annotation_status
from ciliascope.contracts.mask_schemas import NUCLEUS_INSTANCE
from ciliascope.contracts.sample_package import (
    BASAL_BODY_STATUSES_WITH_COORDINATES,
    BasalBodyAnnotation,
    CiliumPolyline,
    ParentLink,
    SampleAnnotationStatus,
    SamplePackage,
    channels_from_manifest,
    hash_cilium_polyline_points,
    marker_entries_from_manifest,
)
from ciliascope.contracts.channels import SampleChannels, SpecOverrides
from ciliascope.knowledge.markers import MarkerLibraryEntry
from ciliascope.contracts.sample_package_errors import (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.data.nucleus_component_policy import (
    DroppedComponent,
    apply_nucleus_component_policy,
)
from ciliascope.data.object_projection import lift_projection_to_object_masks
from ciliascope.data.validation import validate_mask
from ciliascope.instance_edit.normalize import (
    SplitRecord,
    split_multicomponent_ids,
    split_multicomponent_ids_except,
)
from ciliascope.linking.parent_assignment import parent_links_after_nucleus_split
from ciliascope.io.package.semantics import (
    _validate_loaded_package_semantics,
)
from ciliascope.io.package.verification import (
    contained_payload_dir,
    decoded_array,
    load_verified_cilium_object_masks,
    load_verified_companion_masks,
    load_verified_nucleus_object_masks,
    load_verified_payload,
    mask_schema_uses_instance_ids,
    open_payload_group,
    payload_dir_for_loaded_package,
    require_matching_hash,
    require_polyline_segments_inside_label,
    validate_nucleus_object_projection,
)

if TYPE_CHECKING:
    from ciliascope.contracts.sample_payload import SamplePayload
    from ciliascope.data.bbox_mask import BBoxMask


def _companion_holds_nucleus_instances(schema_id: str) -> bool:
    """Whether a companion mask holds nucleus instances, whatever its role name.

    Three roles carry this schema: the annotator's ``nucleus``, the model's
    ``nucleus_predicted``, and ``nucleus_imported_from_prediction``. One blob
    per nucleus is a property of what the mask contains, not of what the role
    is called, so the de-speckle-then-split policy keys on the schema; keying
    on the role name alone would let the prediction-derived roles split
    sub-nucleus debris into phantom instances.
    """

    return str(schema_id) == NUCLEUS_INSTANCE.schema_id


def read_package_marker_entries(package_dir: str | Path) -> tuple[MarkerLibraryEntry, ...]:
    """The marker definitions a package's manifest carries, without opening the package.

    Parameters
    ----------
    package_dir : str or Path
        The sample package directory.

    Returns
    -------
    tuple[MarkerLibraryEntry, ...]
        The manifest's ``markers``; empty when the package has no
        ``sample.yaml`` or it cannot be read as a YAML mapping, since
        opening the package is where that defect is reported.

    Raises
    ------
    ValueError
        When ``markers`` is not a list of marker definitions, as opening
        the package does.
    """

    manifest_path = Path(package_dir) / "sample.yaml"
    if not manifest_path.is_file():
        return ()
    try:
        manifest = read_package_manifest(manifest_path)
    except (OSError, ValueError, YAMLError):
        return ()
    if not isinstance(manifest, Mapping):
        return ()
    return marker_entries_from_manifest(manifest.get("markers"))


@dataclass(frozen=True)
class PackageChannelDeclaration:
    """What a package's manifest declares of its channels, read without opening the package.

    Attributes
    ----------
    channels : SampleChannels
        The package's channel bindings.
    named_cilium_channel_index : int or None
        The channel a person named as the one the cilium model reads
        (``spec_overrides.cilium_bootstrap_channel_index``), ``None`` when
        nobody named one.
    marker_entries : tuple[MarkerLibraryEntry, ...]
        The marker definitions the package carries for the stains its
        channels name.
    basal_body_suggestion_disabled : bool
        Whether the image was opted out of basal-body suggestions.
    """

    channels: SampleChannels
    named_cilium_channel_index: int | None
    marker_entries: tuple[MarkerLibraryEntry, ...]
    basal_body_suggestion_disabled: bool = False


def read_package_channel_declaration(
    package_dir: str | Path,
) -> PackageChannelDeclaration | None:
    """The channels a package declares, from its manifest alone; ``None`` when it cannot say.

    Parameters
    ----------
    package_dir : str or Path
        The sample package directory.

    Returns
    -------
    PackageChannelDeclaration or None
        ``None`` when the package has no ``sample.yaml``, or its manifest
        cannot be read as a YAML mapping or its ``channels`` or
        ``spec_overrides`` as written: opening the package is where that
        defect is reported.

    Raises
    ------
    ValueError
        When ``markers`` is not a list of marker definitions, as opening
        the package does.
    """

    manifest_path = Path(package_dir) / "sample.yaml"
    if not manifest_path.is_file():
        return None
    try:
        manifest = read_package_manifest(manifest_path)
    except (OSError, ValueError, YAMLError):
        return None
    if not isinstance(manifest, Mapping):
        return None
    marker_entries = marker_entries_from_manifest(manifest.get("markers"))
    try:
        channels = channels_from_manifest(manifest.get("channels"))
        overrides = SpecOverrides.from_dict(manifest.get("spec_overrides"))
    except (KeyError, TypeError, ValueError):
        return None
    return PackageChannelDeclaration(
        channels=channels,
        named_cilium_channel_index=overrides.cilium_bootstrap_channel_index,
        marker_entries=marker_entries,
        basal_body_suggestion_disabled=overrides.basal_body_suggestion_disabled,
    )


def load_sample_package(package_dir_or_manifest: str | Path) -> SamplePackage:
    """Read and check a package's manifest, with its stored centre lines.

    The arrays other than the centre lines are not read; see
    :func:`load_sample_payload` for the whole package.

    Parameters
    ----------
    package_dir_or_manifest : str or Path
        The package directory, or its ``sample.yaml`` (any path ending in
        ``.yaml`` is taken as the manifest).

    Returns
    -------
    SamplePackage
        The manifest's record, with each centre line's points read from
        ``cilium_polylines/<cilium_id>/points`` in the store.

    Raises
    ------
    SamplePackageSemanticError
        When the package was written by CiliaML (from
        :func:`ciliascope.io.package.manifest_file.refuse_package_ciliaml_wrote`);
        when the manifest is not UTF-8 text, does not hold a YAML mapping,
        or lacks a required field; when ``cilium_polylines`` is not a list
        of mappings each with an integer ``cilium_id`` and a
        ``points_sha256`` and without inline ``points``; when a centre
        line's points are missing, cannot be decoded, or are not a float64
        ``(N, 2)`` array; when ``payload_path`` is invalid or outside the
        package; or when the manifest has no ``payload_fingerprint``.
    SamplePackageIntegrityError
        When a centre line's points or the recomputed payload fingerprint
        differ from the hash the manifest records.
    ValueError, TypeError
        When a manifest field fails the package record's own validation
        (:meth:`SamplePackage.from_dict`).
    yaml.YAMLError
        When the manifest is not YAML, including a repeated key.
    OSError
        When a file cannot be read.
    """
    path = Path(package_dir_or_manifest)
    manifest_path = (
        path if path.name.endswith(".yaml") else path / "sample.yaml"
    ).resolve()
    return _load_sample_package_from_manifest(manifest_path)


def _load_sample_package_from_manifest(manifest_path: Path) -> SamplePackage:
    # A package CiliaML wrote is told by its name in the manifest or the array
    # store's root metadata and refused before anything in it is parsed.
    refuse_package_ciliaml_wrote(manifest_path.parent)
    # A manifest that is not UTF-8 text, or whose YAML holds something other
    # than a mapping (a list, a bare number), is a damaged package, refused
    # as one with every other manifest fault rather than as a fault of the
    # reader. A manifest that is not YAML at all keeps the parser's error,
    # which callers catch beside these.
    try:
        payload = read_yaml(manifest_path)
    except YAMLError:
        # Includes a repeated key, which is also a ValueError.
        raise
    except UnicodeDecodeError as err:
        raise SamplePackageSemanticError(
            package_path=manifest_path.parent,
            message="sample.yaml is not UTF-8 text",
        ) from err
    except ValueError as err:
        raise SamplePackageSemanticError(
            package_path=manifest_path.parent,
            message="sample.yaml does not hold a package record (a YAML mapping)",
        ) from err
    payload = _manifest_payload_with_polyline_points(
        payload,
        package_dir=manifest_path.parent,
    )
    try:
        package = SamplePackage.from_dict(payload, root_dir=manifest_path.parent)
    except KeyError as err:
        raise SamplePackageSemanticError(
            package_path=manifest_path.parent,
            message=f"manifest is missing the field {err.args[0]!r}",
        ) from err
    _require_manifest_payload_fingerprint(
        package,
        payload=payload,
        package_dir=manifest_path.parent,
    )
    return package


def _manifest_payload_with_polyline_points(
    payload: dict[str, object],
    *,
    package_dir: Path,
) -> dict[str, object]:
    if "cilium_polylines" not in payload:
        return payload
    raw_polylines = payload["cilium_polylines"]
    if not isinstance(raw_polylines, list):
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message=(
                "cilium_polylines manifest field must be a list, "
                f"got {type(raw_polylines).__name__}"
            ),
        )
    if not raw_polylines:
        return payload

    try:
        payload_path = validated_sample_payload_path(
            str(payload.get("payload_path", "sample.zarr"))
        )
    except ValueError as exc:
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message=str(exc),
        ) from exc
    payload_dir = contained_payload_dir(package_dir, payload_path)
    # The store is opened once, for the first outline, and every other
    # outline is read from the same group: a package holds one outline per
    # cilium, and opening the store reads its metadata from disk each time.
    opened: list[object] = []

    def payload_root():
        if not opened:
            opened.append(open_payload_group(package_dir, payload_dir))
        return opened[0]

    hydrated: list[dict[str, object]] = []
    for raw_entry in raw_polylines:
        if not isinstance(raw_entry, dict):
            raise SamplePackageSemanticError(
                package_path=package_dir,
                message=(
                    "cilium_polylines manifest entries must be mappings, "
                    f"got {type(raw_entry).__name__}"
                ),
            )
        entry = dict(raw_entry)
        if "points" in entry:
            raise SamplePackageSemanticError(
                package_path=package_dir,
                message=("cilium_polylines manifest entries must not contain inline points"),
            )
        if "points_sha256" not in entry:
            raise SamplePackageSemanticError(
                package_path=package_dir,
                message=("cilium_polylines manifest entries must include points_sha256"),
            )
        if "cilium_id" not in entry:
            raise SamplePackageSemanticError(
                package_path=package_dir,
                message="cilium_polylines manifest entries must include cilium_id",
            )
        try:
            cilium_id = int(entry["cilium_id"])
        except (TypeError, ValueError) as err:
            raise SamplePackageSemanticError(
                package_path=package_dir,
                message="cilium_polylines manifest cilium_id must be an integer",
            ) from err
        points = _load_polyline_points(
            package_dir,
            payload_root=payload_root,
            cilium_id=cilium_id,
        )
        expected = str(entry["points_sha256"])
        actual = hash_cilium_polyline_points(points)
        require_matching_hash(
            package_path=package_dir,
            field=f"cilium_polylines.{cilium_id}.points_sha256",
            expected_sha256=expected,
            actual_sha256=actual,
        )
        entry["points"] = [[row, col] for row, col in points]
        hydrated.append(entry)

    payload = dict(payload)
    payload["cilium_polylines"] = hydrated
    return payload


def _require_manifest_payload_fingerprint(
    package: SamplePackage,
    *,
    payload: Mapping[str, object],
    package_dir: Path,
) -> None:
    expected = payload.get("payload_fingerprint")
    if expected is None:
        # Every manifest the loader accepts carries a schema version, and
        # every versioned manifest records its payload fingerprint.
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message="sample manifest is missing payload_fingerprint",
        )
    require_matching_hash(
        package_path=package_dir,
        field="payload_fingerprint",
        expected_sha256=str(expected),
        actual_sha256=package.payload_fingerprint,
    )


def _load_polyline_points(
    package_dir: Path,
    *,
    payload_root: Callable[[], object],
    cilium_id: int,
) -> tuple[tuple[float, float], ...]:
    part = f"cilium_polylines/{cilium_id}/points"
    undecodable = f"stored array {part} could not be decoded (a file of it is empty or cut off)"
    try:
        node = payload_root()["cilium_polylines"][str(cilium_id)]["points"]
    except (KeyError, FileNotFoundError) as err:
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message=f"stored array {part} is missing from the Zarr store",
        ) from err
    except SamplePackageSemanticError:
        raise
    except ValueError as err:
        # The group or array's zarr.json is cut off or is not metadata.
        raise SamplePackageSemanticError(package_path=package_dir, message=undecodable) from err
    try:
        points_array = np.asarray(node)
    except (KeyError, OSError):
        raise
    except Exception as err:
        # The codecs raise errors of their own for an empty or cut-off chunk
        # (the Zstandard codec a bare RuntimeError, the store a ValueError);
        # said as the package's damage, in the sentence the other stored
        # arrays use, which package_faults.fault_clause words for a person,
        # with the codec's error kept as the cause for the log.
        raise SamplePackageSemanticError(package_path=package_dir, message=undecodable) from err
    if points_array.dtype != np.float64:
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message=(f"cilium polyline cilium_id={cilium_id} points must be float64"),
        )
    if points_array.ndim != 2 or points_array.shape[1] != 2:
        raise SamplePackageSemanticError(
            package_path=package_dir,
            message=(f"cilium polyline cilium_id={cilium_id} points must be (N, 2)"),
        )
    return tuple((float(row), float(col)) for row, col in points_array)


def load_sample_arrays(package_dir_or_manifest: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a package's image and primary mask, hash-verified.

    Parameters
    ----------
    package_dir_or_manifest : str or Path
        The package directory or its ``sample.yaml``.

    Returns
    -------
    image : np.ndarray
        The image, ``(C, H, W)``.
    mask : np.ndarray
        The primary mask. For an instance-id schema each label is one
        8-connected component: a label in several pieces keeps its id on
        the largest and the others get new ids, except labels that have a
        cilium object record, which are left whole.

    Raises
    ------
    SamplePackageSemanticError, SamplePackageIntegrityError, ValueError, OSError
        As :func:`load_sample_package` and
        :func:`ciliascope.io.package.verification.load_verified_payload`.

    Notes
    -----
    Unlike :func:`load_sample_payload`, companion masks and object masks
    are not read and the manifest is not checked against the masks.
    """
    package = load_sample_package(package_dir_or_manifest)
    image, mask, _, _ = load_verified_payload(package)
    if mask_schema_uses_instance_ids(package.mask_schema):
        if package.cilium_objects:
            mask, _ = split_multicomponent_ids_except(
                mask,
                protected_ids={cilium_object.cilium_id for cilium_object in package.cilium_objects},
            )
        else:
            mask, _ = split_multicomponent_ids(mask)
    return image, mask


def load_sample_payload(
    package_dir_or_manifest: str | Path,
    *,
    lift_projection_object_masks: bool = True,
) -> SamplePayload:
    """Read a sample package and every declared payload array with hash checks.

    Parameters
    ----------
    package_dir_or_manifest : str or Path
        The package directory or its ``sample.yaml``.
    lift_projection_object_masks : bool, optional
        When true (the default), every label of an instance-id projection
        (the primary cilium mask, and a ``nucleus`` companion mask on a
        package without nucleus object records) that has no object mask is
        given one at read time. ``False`` is for restoring a working-cohort
        package: it keeps projection-only predictions without object
        records instead of manufacturing object-mask backing that a
        finalized-package read treats as accepted.

    Returns
    -------
    SamplePayload
        The package after the load-time policies below, the package as
        stored (``stored_package``, so a writer that rewrites it can put
        back what was recorded), the image, the masks, the object masks,
        the annotation status derived after the split, and a record of
        every split, dropped speck, dropped record and moved parent link.

    Raises
    ------
    SamplePackageSemanticError
        As :func:`load_sample_package`; when an array cannot be read as
        stored; when the manifest disagrees with the on-disk masks; or when
        a projection cannot be lifted to object masks.
    SamplePackageIntegrityError
        When a stored array's hash differs from the manifest.
    ValueError, TypeError
        As :func:`load_sample_package`, and when an array fails shape or
        dtype validation.
    yaml.YAMLError, OSError
        As :func:`load_sample_package`.

    Notes
    -----
    Order matters: the semantic-status check derives its expectation from
    the on-disk label set, so the single-8-connected invariant for
    instance-id masks is applied after it. SHA-256 verification runs
    against on-disk bytes, the manifest is cross-checked against the
    on-disk masks, and only then does the in-memory mask pass through
    ``split_multicomponent_ids`` (labels with a cilium object record are
    left whole). Semantic-binary masks are class labels, not object ids,
    and are not split; neither are nucleus companion projections derived
    from ``nucleus_objects``, which are a view of the object records
    rather than canonical object geometry. A companion mask holding
    nucleus instances, whatever its role, goes through the shared nucleus
    component policy instead
    (:func:`ciliascope.data.nucleus_component_policy.apply_nucleus_component_policy`),
    which drops specks before splitting.

    After the split, parent links and basal-body records of a split
    cilium label that no longer describe it are dropped
    (:func:`records_kept_after_split`), and a parent link naming a split
    nucleus is moved to the piece nearest its cilium, or dropped when two
    pieces are equally near
    (:func:`ciliascope.linking.parent_assignment.parent_links_after_nucleus_split`).

    Nothing on disk changes; the user's next save persists any post-split
    state.
    """

    package = load_sample_package(package_dir_or_manifest)
    # Held before the load-time policies run, so a writer that rewrites this
    # package on disk can put back what was recorded rather than what this read
    # derived from it.
    stored_package = package
    image, mask, _, _ = load_verified_payload(package)
    companion_masks = load_verified_companion_masks(
        package,
        image_shape_hw=tuple(image.shape[-2:]),
    )
    cilium_object_masks = load_verified_cilium_object_masks(
        package,
        image_shape_hw=tuple(image.shape[-2:]),
    )
    nucleus_object_masks = load_verified_nucleus_object_masks(
        package,
        image_shape_hw=tuple(image.shape[-2:]),
    )
    _validate_loaded_package_semantics(
        package,
        mask=mask,
        companion_masks=companion_masks,
        cilium_object_masks=cilium_object_masks,
        nucleus_object_masks=nucleus_object_masks,
        image_shape_hw=tuple(image.shape[-2:]),
    )
    if mask_schema_uses_instance_ids(package.mask_schema):
        if package.cilium_objects:
            mask, mask_splits = split_multicomponent_ids_except(
                mask,
                protected_ids={cilium_object.cilium_id for cilium_object in package.cilium_objects},
            )
        else:
            mask, mask_splits = split_multicomponent_ids(mask)
    else:
        mask_splits = ()
    companion_mask_splits: dict[str, tuple[SplitRecord, ...]] = {}
    companion_speck_drops: dict[str, tuple[DroppedComponent, ...]] = {}
    for role, entry in package.companion_masks.items():
        if role == "nucleus" and package.nucleus_objects:
            continue
        if not mask_schema_uses_instance_ids(entry.schema_id):
            continue
        if _companion_holds_nucleus_instances(entry.schema_id):
            # A nucleus is one connected blob, so the shared
            # de-speckle-then-split policy reads a blob plus stray pixels as
            # one nucleus rather than several phantom 1-px nuclei. Trimmed
            # fragments are recorded as drops. The policy only decides what
            # is a fragment of what, so no label is emptied and every parent
            # link still names a nucleus that exists; which piece of a split
            # nucleus a link names is settled below.
            policy = apply_nucleus_component_policy(companion_masks[role])
            companion_masks[role] = policy.mask
            if policy.splits:
                companion_mask_splits[role] = tuple(policy.splits)
            if policy.dropped:
                companion_speck_drops[role] = tuple(policy.dropped)
            continue
        companion_masks[role], role_splits = split_multicomponent_ids(companion_masks[role])
        if role_splits:
            companion_mask_splits[role] = tuple(role_splits)
    if (
        lift_projection_object_masks
        and mask_schema_uses_instance_ids(package.mask_schema)
    ):
        cilium_object_masks = _lift_loaded_projection_to_object_masks(
            package,
            target="cilium",
            projection=mask,
            object_masks=cilium_object_masks,
        )
    nucleus_entry = package.companion_masks.get("nucleus")
    if (
        lift_projection_object_masks
        and "nucleus" in companion_masks
        and nucleus_entry is not None
        and mask_schema_uses_instance_ids(nucleus_entry.schema_id)
        and not package.nucleus_objects
    ):
        nucleus_object_masks = _lift_loaded_projection_to_object_masks(
            package,
            target="nucleus",
            projection=companion_masks["nucleus"],
            object_masks=nucleus_object_masks,
        )
    (
        package,
        dropped_parent_link_count,
        dropped_basal_body_record_count,
    ) = _drop_records_invalidated_by_load_split(
        package,
        post_split_mask=mask,
        mask_splits=tuple(mask_splits),
        pixel_size_um=float(package.pixel_size_um),
    )
    (
        package,
        parent_nucleus_after_split,
        parent_links_cleared_equally_near,
    ) = _move_parent_links_to_nearest_nucleus_piece(
        package,
        cilium_mask=mask,
        nucleus_mask=companion_masks.get("nucleus"),
        nucleus_splits=companion_mask_splits.get("nucleus", ()),
    )
    post_split_cilium_ids = (
        frozenset(polyline.cilium_id for polyline in package.cilium_polylines)
        if package.cilium_polylines
        else foreground_labels(mask)
    )
    post_split_annotation_status = derive_annotation_status(
        cilium_labels=foreground_labels(mask),
        cilium_ids=post_split_cilium_ids,
        companion_masks=companion_masks,
        parent_links=package.parent_links,
        basal_body_annotations=package.basal_body_annotations,
        confirmed_no_nuclei=package.confirmed_no_nuclei,
    )
    from ciliascope.contracts.sample_payload import SamplePayload

    return SamplePayload(
        package=package,
        stored_package=stored_package,
        image=image,
        mask=mask,
        companion_masks=companion_masks,
        cilium_object_masks=cilium_object_masks,
        nucleus_object_masks=nucleus_object_masks,
        post_split_annotation_status=post_split_annotation_status,
        mask_splits=tuple(mask_splits),
        companion_mask_splits=companion_mask_splits,
        companion_speck_drops=companion_speck_drops,
        dropped_parent_link_count=dropped_parent_link_count,
        dropped_basal_body_record_count=dropped_basal_body_record_count,
        parent_nucleus_after_split=parent_nucleus_after_split,
        parent_links_cleared_equally_near=parent_links_cleared_equally_near,
    )


def _move_parent_links_to_nearest_nucleus_piece(
    package: SamplePackage,
    *,
    cilium_mask: np.ndarray,
    nucleus_mask: np.ndarray | None,
    nucleus_splits: tuple[SplitRecord, ...],
) -> tuple[SamplePackage, dict[int, int], tuple[int, ...]]:
    """Settle which piece of a split nucleus each parent link names.

    A stored link names the label the pieces shared. After the split it
    names the piece its cilium is nearest, by the proximity rule's own
    distance, and is dropped when two pieces are equally near
    (:func:`parent_links_after_nucleus_split`). Returns the package with
    those links, the nucleus each moved link names by cilium id, and the
    cilia whose link was dropped. Applies only where the primary mask
    holds the cilia the links are about.
    """

    if (
        not nucleus_splits
        or nucleus_mask is None
        or not package.parent_links
        or package.mask_schema == NUCLEUS_INSTANCE.schema_id
        or not mask_schema_uses_instance_ids(package.mask_schema)
        or np.asarray(nucleus_mask).shape != np.asarray(cilium_mask).shape
    ):
        return package, {}, ()
    rewritten, cleared = parent_links_after_nucleus_split(
        {int(link.cilium_id): link for link in package.parent_links},
        cilium_mask=cilium_mask,
        nucleus_mask=nucleus_mask,
        pieces_by_nucleus={
            int(record.source_id): (
                int(record.surviving_id),
                *(int(new_id) for new_id in record.new_ids),
            )
            for record in nucleus_splits
        },
    )
    if not rewritten and not cleared:
        return package, {}, ()
    links = tuple(
        rewritten.get(int(link.cilium_id), link)
        for link in package.parent_links
        if int(link.cilium_id) not in cleared
    )
    return (
        replace(package, parent_links=links),
        {
            int(cilium_id): int(link.parent_nucleus_id)
            for cilium_id, link in sorted(rewritten.items())
        },
        tuple(sorted(cleared)),
    )


def _lift_loaded_projection_to_object_masks(
    package: SamplePackage,
    *,
    target: str,
    projection: np.ndarray,
    object_masks: Mapping[int, BBoxMask],
) -> dict[int, BBoxMask]:
    """Return loaded object masks plus read-time masks for projection-only ids."""

    try:
        lifted = lift_projection_to_object_masks(projection, object_masks)
    except ValueError as err:
        raise SamplePackageSemanticError(
            package_path=package.root_dir or package.payload_path,
            message=f"{target} projection cannot be lifted to object masks: {err}",
        ) from err
    if not lifted:
        return dict(sorted(object_masks.items()))
    merged = {int(object_id): bbox for object_id, bbox in object_masks.items()}
    merged.update(lifted)
    return dict(sorted(merged.items()))


def _drop_records_invalidated_by_load_split(
    package: SamplePackage,
    *,
    post_split_mask: np.ndarray,
    mask_splits: tuple[SplitRecord, ...],
    pixel_size_um: float,
) -> tuple[SamplePackage, int, int]:
    split_source_ids = frozenset(record.source_id for record in mask_splits)
    if not split_source_ids:
        return package, 0, 0
    kept_parent_links, kept_basal_body_annotations = records_kept_after_split(
        parent_links=package.parent_links,
        basal_body_annotations=package.basal_body_annotations,
        cilium_polylines=package.cilium_polylines,
        split_source_ids=split_source_ids,
        post_split_mask=post_split_mask,
        pixel_size_um=pixel_size_um,
    )
    dropped_parent_link_count = len(package.parent_links) - len(kept_parent_links)
    dropped_basal_body_record_count = len(package.basal_body_annotations) - len(
        kept_basal_body_annotations
    )
    if dropped_parent_link_count == 0 and dropped_basal_body_record_count == 0:
        return package, 0, 0
    return (
        replace(
            package,
            parent_links=kept_parent_links,
            basal_body_annotations=kept_basal_body_annotations,
        ),
        dropped_parent_link_count,
        dropped_basal_body_record_count,
    )


def records_kept_after_split(
    *,
    parent_links: Iterable[ParentLink],
    basal_body_annotations: Iterable[BasalBodyAnnotation],
    cilium_polylines: Iterable[CiliumPolyline],
    split_source_ids: Collection[int],
    post_split_mask: np.ndarray,
    pixel_size_um: float | None,
) -> tuple[tuple[ParentLink, ...], tuple[BasalBodyAnnotation, ...]]:
    """Return the parent links and basal bodies that still describe their cilium after a split.

    Parameters
    ----------
    parent_links : Iterable[ParentLink]
        The cilium-to-nucleus links.
    basal_body_annotations : Iterable[BasalBodyAnnotation]
        The basal-body records.
    cilium_polylines : Iterable[CiliumPolyline]
        The stored centre lines; a record whose cilium has one is judged
        against its centre line's ``label_id``, otherwise against the label
        equal to its ``cilium_id``.
    split_source_ids : Collection[int]
        The labels that were split.
    post_split_mask : np.ndarray
        The cilium label image after the split.
    pixel_size_um : float or None
        The image's pixel size, ``None`` while it is unknown (see
        :func:`ciliascope.io.package.verification.polyline_inside_pixels`).

    Returns
    -------
    parent_links : tuple[ParentLink, ...]
        The links kept, in input order.
    basal_body_annotations : tuple[BasalBodyAnnotation, ...]
        The basal-body records kept, in input order.

    Notes
    -----
    When the disconnected pieces of a cilium label are given labels of
    their own, the largest piece keeps the label and its records. A record
    of a split label is dropped when the point it was made at (the base of
    a parent link, the basal body), rounded to the nearest pixel, now lies
    on another label, which is the piece that was split away, or when the
    cilium's stored centre line no longer lies inside the piece that kept
    the label. A record without a point, or with its point on background
    or off the image, is kept. No record is moved to a new label: a new
    piece starts with none. Every route that splits a stored or drawn label
    applies this one rule.

    A record whose cilium has no stored centre line is returned untouched
    when its label was not split. A record whose cilium has one is checked
    by its point whether or not that label was split, so it is also
    dropped when its point lies on a label other than its centre line's.
    Nothing is checked at all when ``split_source_ids`` is empty.
    """

    sources = frozenset(int(value) for value in split_source_ids)
    parent_links = tuple(parent_links)
    basal_body_annotations = tuple(basal_body_annotations)
    if not sources:
        return parent_links, basal_body_annotations
    polylines = tuple(cilium_polylines)
    polyline_label_by_cilium_id = {
        polyline.cilium_id: polyline.label_id for polyline in polylines
    }
    invalidated_polyline_ids = _polyline_ids_invalidated_by_load_split(
        polylines,
        post_split_mask=post_split_mask,
        split_source_ids=sources,
        pixel_size_um=pixel_size_um,
    )
    kept_parent_links = tuple(
        link
        for link in parent_links
        if _parent_link_still_targets_surviving_cilium(
            link,
            split_source_ids=sources,
            post_split_mask=post_split_mask,
            polyline_label_by_cilium_id=polyline_label_by_cilium_id,
            invalidated_polyline_ids=invalidated_polyline_ids,
        )
    )
    kept_basal_body_annotations = tuple(
        annotation
        for annotation in basal_body_annotations
        if _basal_record_still_targets_surviving_cilium(
            annotation,
            split_source_ids=sources,
            post_split_mask=post_split_mask,
            polyline_label_by_cilium_id=polyline_label_by_cilium_id,
            invalidated_polyline_ids=invalidated_polyline_ids,
        )
    )
    return kept_parent_links, kept_basal_body_annotations


def _polyline_ids_invalidated_by_load_split(
    cilium_polylines: tuple[CiliumPolyline, ...],
    *,
    post_split_mask: np.ndarray,
    split_source_ids: frozenset[int],
    pixel_size_um: float | None,
) -> frozenset[int]:
    invalidated: set[int] = set()
    for polyline in cilium_polylines:
        if polyline.label_id not in split_source_ids:
            continue
        if not _polyline_still_targets_label(
            polyline,
            post_split_mask=post_split_mask,
            pixel_size_um=pixel_size_um,
        ):
            invalidated.add(polyline.cilium_id)
    return frozenset(invalidated)


def _polyline_still_targets_label(
    polyline: CiliumPolyline,
    *,
    post_split_mask: np.ndarray,
    pixel_size_um: float | None,
) -> bool:
    try:
        require_polyline_segments_inside_label(
            polyline=polyline,
            mask=post_split_mask,
            image_shape_hw=tuple(post_split_mask.shape),
            pixel_size_um=pixel_size_um,
        )
    except ValueError:
        return False
    return True


def _parent_link_still_targets_surviving_cilium(
    link: ParentLink,
    *,
    split_source_ids: frozenset[int],
    post_split_mask: np.ndarray,
    polyline_label_by_cilium_id: dict[int, int],
    invalidated_polyline_ids: frozenset[int],
) -> bool:
    label_id = polyline_label_by_cilium_id.get(link.cilium_id)
    if label_id is not None:
        if link.cilium_id in invalidated_polyline_ids:
            return False
        if link.base_row_px is None or link.base_col_px is None:
            return True
        return _relationship_coordinate_still_targets_surviving_cilium(
            row_px=link.base_row_px,
            col_px=link.base_col_px,
            label_id=label_id,
            post_split_mask=post_split_mask,
    )
    return _legacy_record_still_targets_surviving_cilium(
        cilium_id=link.cilium_id,
        row_px=link.base_row_px,
        col_px=link.base_col_px,
        split_source_ids=split_source_ids,
        post_split_mask=post_split_mask,
    )


def _basal_record_still_targets_surviving_cilium(
    annotation: BasalBodyAnnotation,
    *,
    split_source_ids: frozenset[int],
    post_split_mask: np.ndarray,
    polyline_label_by_cilium_id: dict[int, int],
    invalidated_polyline_ids: frozenset[int],
) -> bool:
    label_id = polyline_label_by_cilium_id.get(annotation.cilium_id)
    if label_id is not None:
        if annotation.cilium_id in invalidated_polyline_ids:
            return False
        if annotation.status not in BASAL_BODY_STATUSES_WITH_COORDINATES:
            return True
        return _relationship_coordinate_still_targets_surviving_cilium(
            row_px=annotation.row_px,
            col_px=annotation.col_px,
            label_id=label_id,
            post_split_mask=post_split_mask,
        )
    if annotation.status not in BASAL_BODY_STATUSES_WITH_COORDINATES:
        return True
    return _legacy_record_still_targets_surviving_cilium(
        cilium_id=annotation.cilium_id,
        row_px=annotation.row_px,
        col_px=annotation.col_px,
        split_source_ids=split_source_ids,
        post_split_mask=post_split_mask,
    )


def _legacy_record_still_targets_surviving_cilium(
    *,
    cilium_id: int,
    row_px: float | None,
    col_px: float | None,
    split_source_ids: frozenset[int],
    post_split_mask: np.ndarray,
) -> bool:
    """Whether a record of a cilium without a stored centre line still holds.

    Such a record names its cilium by the label equal to its ``cilium_id``;
    it is kept unless that label was split and its point now lies on
    another label.
    """
    if cilium_id not in split_source_ids:
        return True
    if row_px is None or col_px is None:
        return True
    return _relationship_coordinate_still_targets_surviving_cilium(
        row_px=row_px,
        col_px=col_px,
        label_id=cilium_id,
        post_split_mask=post_split_mask,
    )


def _relationship_coordinate_still_targets_surviving_cilium(
    *,
    row_px: float | None,
    col_px: float | None,
    label_id: int,
    post_split_mask: np.ndarray,
) -> bool:
    observed = _label_at_coordinate(
        row_px=row_px,
        col_px=col_px,
        post_split_mask=post_split_mask,
    )
    if observed is None or observed == 0:
        return True
    return observed == int(label_id)


def _label_at_coordinate(
    *,
    row_px: float | None,
    col_px: float | None,
    post_split_mask: np.ndarray,
) -> int | None:
    if row_px is None or col_px is None:
        return None
    row = int(round(float(row_px)))
    col = int(round(float(col_px)))
    height, width = post_split_mask.shape
    if row < 0 or col < 0 or row >= height or col >= width:
        return None
    return int(post_split_mask[row, col])


def derive_persisted_annotation_status(
    package: SamplePackage,
    *,
    parent_links: Iterable[ParentLink] | None = None,
    basal_body_annotations: Iterable[BasalBodyAnnotation] | None = None,
) -> SampleAnnotationStatus:
    """Derive the manifest status from the verified on-disk package arrays.

    Parameters
    ----------
    package : SamplePackage
        A package loaded from disk.
    parent_links : Iterable[ParentLink] or None, optional
        Links to judge in place of the package's own.
    basal_body_annotations : Iterable[BasalBodyAnnotation] or None, optional
        Basal-body records to judge in place of the package's own.

    Returns
    -------
    SampleAnnotationStatus
        :func:`ciliascope.contracts.annotation_status.derive_annotation_status`
        of the on-disk primary and companion masks, unsplit. The cilia are
        the stored centre lines' ``cilium_id`` values when there are any,
        otherwise the primary mask's labels.

    Raises
    ------
    SamplePackageSemanticError, SamplePackageIntegrityError, ValueError, OSError
        As :func:`ciliascope.io.package.verification.load_verified_payload`
        and :func:`ciliascope.io.package.verification.load_verified_companion_masks`.
    """

    image, mask, _, _ = load_verified_payload(package)
    companion_masks = load_verified_companion_masks(
        package,
        image_shape_hw=tuple(image.shape[-2:]),
    )
    cilium_labels = foreground_labels(mask)
    cilium_ids = (
        frozenset(polyline.cilium_id for polyline in package.cilium_polylines)
        if package.cilium_polylines
        else cilium_labels
    )
    return derive_annotation_status(
        cilium_labels=cilium_labels,
        cilium_ids=cilium_ids,
        companion_masks=companion_masks,
        parent_links=tuple(package.parent_links if parent_links is None else parent_links),
        basal_body_annotations=tuple(
            package.basal_body_annotations
            if basal_body_annotations is None
            else basal_body_annotations
        ),
        confirmed_no_nuclei=package.confirmed_no_nuclei,
    )


def load_companion_mask(
    package_dir_or_manifest: str | Path,
    *,
    role: str,
) -> np.ndarray:
    """Read a companion mask from disk with hash verification.

    Parameters
    ----------
    package_dir_or_manifest : str or Path
        The package directory or its ``sample.yaml``.
    role : str
        The companion mask's role (``nucleus``, ``nucleus_predicted``, ...).

    Returns
    -------
    np.ndarray
        The mask. An instance-id mask has single-component ids (see Notes);
        the ``nucleus`` mask of a package with nucleus object records is
        returned as stored, after checking it against those records.

    Raises
    ------
    KeyError
        When the package declares no companion mask for ``role``.
    SamplePackageIntegrityError
        When the mask's hash differs from its manifest entry, or the image
        or primary mask fail their hash check.
    SamplePackageSemanticError
        When an array cannot be read as stored, or the ``nucleus`` mask of
        a package with nucleus object records disagrees with them.
    ValueError, OSError
        As :func:`load_sample_package`, and when the mask is not a 2-D
        integer array of the image's height and width.

    Notes
    -----
    Hash verification and shape validation run against the on-disk bytes;
    then an instance-id mask is normalized so callers never see a
    multi-component id, whatever the bytes on disk hold. A mask holding
    nucleus instances, whatever its role, goes through the shared nucleus
    component policy, which drops true specks before splitting. Semantic-
    binary companion masks are class labels and are not split.
    """

    package = load_sample_package(package_dir_or_manifest)
    if role not in package.companion_masks:
        raise KeyError(
            f"sample package has no companion mask for role {role!r}; "
            f"registered roles: {sorted(package.companion_masks)}"
        )
    entry = package.companion_masks[role]
    payload_dir = payload_dir_for_loaded_package(package)
    root = open_payload_group(package.root_dir, payload_dir)
    array = decoded_array(
        package,
        f"labels/{entry.payload_name}",
        lambda: root["labels"][entry.payload_name],
    )
    actual = hash_sample_array(array)
    require_matching_hash(
        package_path=package.root_dir,
        field=f"companion_masks.{role}.sha256",
        expected_sha256=entry.sha256,
        actual_sha256=actual,
    )
    image, _, _, _ = load_verified_payload(package)
    image_shape_hw = tuple(image.shape[-2:])
    validate_mask(
        array,
        valid_labels=set(np.unique(array).tolist()),
        image_shape_hw=image_shape_hw,
    )
    if role == "nucleus" and package.nucleus_objects:
        try:
            nucleus_object_masks = load_verified_nucleus_object_masks(
                package,
                image_shape_hw=image_shape_hw,
            )
            validate_nucleus_object_projection(
                package,
                companion_masks={"nucleus": array},
                nucleus_object_masks=nucleus_object_masks,
                image_shape_hw=image_shape_hw,
            )
        except (SamplePackageIntegrityError, SamplePackageSemanticError):
            raise
        except ValueError as err:
            raise SamplePackageSemanticError(
                package_path=package.root_dir,
                message=str(err),
            ) from err
        return array
    if mask_schema_uses_instance_ids(entry.schema_id):
        if _companion_holds_nucleus_instances(entry.schema_id):
            policy = apply_nucleus_component_policy(array)
            return policy.mask
        array, _ = split_multicomponent_ids(array)
    return array


def current_payload_fingerprint(package_dir_or_manifest: str | Path) -> str:
    """Fingerprint the package's payload as it is on disk now.

    Parameters
    ----------
    package_dir_or_manifest : str or Path
        The package directory or its ``sample.yaml``.

    Returns
    -------
    str
        :func:`ciliascope.contracts.serde.fingerprint_payload` of a mapping
        holding ``image_sha256`` and ``mask_sha256``, and, where the
        package has them, ``companion_masks`` (hash by role),
        ``cilium_objects`` and ``nucleus_objects`` (each record's
        fingerprint fields, by id), the two object projection policies and
        ``cilium_polylines`` (by ``cilium_id``).

    Raises
    ------
    SamplePackageSemanticError, SamplePackageIntegrityError, ValueError, OSError
        As :func:`load_sample_package`, and when a stored array cannot be
        read, fails its hash check against the manifest, or fails shape
        validation.

    Notes
    -----
    Every array that enters the fingerprint is hash-verified against the
    manifest first, and the object masks are read and validated, so the
    fingerprint never stands for bytes the manifest does not describe.
    """
    package = load_sample_package(package_dir_or_manifest)
    _, _, image_sha256, mask_sha256 = load_verified_payload(package)
    payload: dict[str, object] = {
        "image_sha256": image_sha256,
        "mask_sha256": mask_sha256,
    }
    payload_dir = payload_dir_for_loaded_package(package)
    root = open_payload_group(package.root_dir, payload_dir)
    if package.companion_masks:
        companion_hashes: dict[str, str] = {}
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
                image_shape_hw=tuple(root["image"].shape[-2:]),
            )
            companion_hashes[role] = actual
        payload["companion_masks"] = companion_hashes
    if package.cilium_objects:
        image_shape_hw = tuple(root["image"].shape[-2:])
        load_verified_cilium_object_masks(
            package,
            image_shape_hw=(int(image_shape_hw[0]), int(image_shape_hw[1])),
        )
        payload["cilium_objects"] = [
            cilium_object.to_payload_fingerprint_dict()
            for cilium_object in sorted(
                package.cilium_objects,
                key=lambda item: item.cilium_id,
            )
        ]
    if package.cilium_object_projection_policy is not None:
        payload["cilium_object_projection_policy"] = package.cilium_object_projection_policy
    if package.nucleus_objects:
        image_shape_hw = tuple(root["image"].shape[-2:])
        load_verified_nucleus_object_masks(
            package,
            image_shape_hw=(int(image_shape_hw[0]), int(image_shape_hw[1])),
        )
        payload["nucleus_objects"] = [
            nucleus_object.to_payload_fingerprint_dict()
            for nucleus_object in sorted(
                package.nucleus_objects,
                key=lambda item: item.nucleus_id,
            )
        ]
    if package.nucleus_object_projection_policy is not None:
        payload["nucleus_object_projection_policy"] = package.nucleus_object_projection_policy
    if package.cilium_polylines:
        payload["cilium_polylines"] = [
            polyline.to_payload_fingerprint_dict()
            for polyline in sorted(
                package.cilium_polylines,
                key=lambda item: item.cilium_id,
            )
        ]
    return fingerprint_payload(payload)


def current_package_fingerprint(package_dir_or_manifest: str | Path) -> str:
    """Fingerprint the verified payload together with the manifest bytes.

    Parameters
    ----------
    package_dir_or_manifest : str or Path
        The package directory or its ``sample.yaml``.

    Returns
    -------
    str
        :func:`package_fingerprint_from_components` of the manifest file's
        SHA-256 and :func:`current_payload_fingerprint`.

    Raises
    ------
    SamplePackageSemanticError, SamplePackageIntegrityError, ValueError, OSError
        As :func:`current_payload_fingerprint`.
    """

    path = Path(package_dir_or_manifest)
    manifest_path = path if path.name.endswith(".yaml") else path / "sample.yaml"
    payload_fingerprint = current_payload_fingerprint(manifest_path)
    return package_fingerprint_from_components(
        manifest_digest=manifest_sha256(manifest_path),
        payload_fingerprint=payload_fingerprint,
    )


def package_fingerprint_from_components(
    *,
    manifest_digest: str,
    payload_fingerprint: str,
) -> str:
    """Combine already-verified manifest and payload digests."""

    return fingerprint_payload(
        {
            "manifest_sha256": manifest_digest,
            "payload_fingerprint": payload_fingerprint,
        }
    )


def manifest_sha256(package_dir_or_manifest: str | Path) -> str:
    """Return the SHA-256 digest for a package's ``sample.yaml`` manifest."""

    path = Path(package_dir_or_manifest)
    manifest_path = path if path.name.endswith(".yaml") else path / "sample.yaml"
    return sha256_of_file(manifest_path)
