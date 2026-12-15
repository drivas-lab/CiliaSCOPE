"""Annotation-state integrity walk for the finalize gate.

These helpers read the section's :class:`AnnotationState` and report the
finalization-eligibility and integrity findings the export-blocker
policy consumes. They hold no Qt references, so the same walk runs from
a CLI verb or a notebook with no viewer attached.
"""

from __future__ import annotations

import numpy as np

from ciliascope.knowledge.channels.input_bindings import (
    NUCLEUS_RUNNER_BINDING,
)
from ciliascope.contracts.basal_body_recipes import (
    centrosome_suggestions_lack_a_centrosome_channel,
)
from ciliascope.contracts.sample_package import (
    ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS,
    ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS,
    BASAL_BODY_STATUSES_WITH_COORDINATES,
    ParentLink,
    is_finalization_eligible_basal_body,
    parent_links_for_a_field_without_nuclei,
    partition_parent_link_finalization,
)
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import foreground_labels
from ciliascope.hashing import hash_sample_array
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, NUCLEUS_INSTANCE
from ciliascope.name_lists import some_names
from ciliascope.state.annotation_state import AnnotationState
from ciliascope_napari.shared.ports.workflow_tabs import WorkflowTab
from ciliascope_napari.surfaces.annotate.save.export_policy import (
    BasalBodyIntegrityIssue,
    CiliumGeometryIssue,
    NucleusObjectIssue,
    ParentLinkIntegrityIssue,
)
from ciliascope_napari.shared.ports.save_blockers import BlockerCategory, BlockerEntry
from ciliascope_napari.shell.registry import tab_label_for

_LABEL_GEOMETRY_CACHE_LIMIT = 8


def _cilia_named(cilium_ids) -> str:
    """Cilia by the name the dock gives them, in label order: ``Cilium 3``,
    ``Cilia 3 and 5``, ``Cilia 3, 5, 8 and 2 more``."""

    ids = sorted(int(value) for value in cilium_ids)
    if len(ids) == 1:
        return f"Cilium {ids[0]}"
    return f"Cilia {some_names(ids)}"


def _basal_body_finalization_issue(annotation) -> str | None:
    if annotation.scope != "persistent":
        return None
    if is_finalization_eligible_basal_body(annotation):
        return None
    return (
        f"basal-body record for cilium {annotation.cilium_id} is in a state this "
        "version does not recognize; select the cilium, clear it with Clear "
        "selected and mark its basal body again (Masks › Basal bodies)"
    )



def still_a_suggestion(kind: str, object_id: int) -> str:
    """The blocker for an object a model proposed that nobody has accepted."""

    return f"{kind} {object_id} is still a suggestion: accept or delete it"


def records_inconsistent(kind: str, object_id: int) -> str:
    """The blocker for an accepted object without its mask, or a mask without
    its accepted object. Drawing and accepting keep the two together, so
    this is a fault in the records rather than a step the person missed;
    reopening the image rebuilds them from what is saved."""

    return f"the records of {kind} {object_id} are inconsistent; reopen the image"


class ExportIntegrityScanner:
    """Walk the annotation state for finalize-gate integrity findings.

    Owns the cilium-id derivation and the four record-tuple integrity
    walks (nucleus objects, parent links, basal bodies, plus the small
    set of category-routed extras) and the per-cilium centerline-geometry
    probe. The collector composes this scanner; nothing here touches Qt.
    """

    def __init__(self, state: AnnotationState) -> None:
        self.state = state
        self._object_geometry_cache: dict[
            tuple[int, tuple[tuple[int, int], tuple[int, int], tuple[int, int], str], float],
            tuple[CiliumGeometryIssue, ...],
        ] = {}
        self._label_geometry_cache: dict[
            tuple[str, tuple[int, ...], float],
            tuple[CiliumGeometryIssue, ...],
        ] = {}

    def _visible_cilium_ids(self, mask: np.ndarray) -> set[int]:
        layer = self.state.layers.mask_layer
        if layer is not None and np.asarray(layer.data) is mask:
            return set(self.state.cilium_label_ids())
        return set(foreground_labels(mask))

    def cilium_ids_for_export(self, mask: np.ndarray | None = None) -> set[int]:
        if mask is None:
            if self.state.layers.mask_layer is None:
                return set()
            mask = np.asarray(self.state.layers.mask_layer.data)
        visible_ids = self._visible_cilium_ids(mask)
        object_record_ids = {int(cilium_id) for cilium_id in self.state.cilium_objects}
        object_mask_ids = {int(cilium_id) for cilium_id in self.state.cilium_object_masks}
        return visible_ids | object_record_ids | object_mask_ids

    def cilium_label_ids_for_geometry(
        self,
        mask: np.ndarray | None = None,
    ) -> set[int]:
        if mask is None:
            if self.state.layers.mask_layer is None:
                return set()
            mask = np.asarray(self.state.layers.mask_layer.data)
        return self._visible_cilium_ids(mask)

    def parent_links_as_recorded(self, cilium_ids: set[int]) -> dict[int, ParentLink]:
        """The parent records the finalized package will carry for ``cilium_ids``.

        On a field its annotator stated holds no nuclei, every cilium is
        recorded as an orphan when the package is written, so the gate reads
        the same records. A record still naming a nucleus contradicts the
        statement; the records are then read as they stand, and the stale
        parent reference is reported on its own.
        """

        links = self.state.link.links
        if not self.state.confirmed_no_nuclei or any(
            link.parent_nucleus_id is not None for link in links.values()
        ):
            return dict(links)
        return {
            int(link.cilium_id): link
            for link in parent_links_for_a_field_without_nuclei(links.values(), cilium_ids)
        }

    def integrity_findings(
        self,
        *,
        mask: np.ndarray | None = None,
        cilium_ids: set[int] | None = None,
        roles: tuple[str, ...] | None = None,
    ) -> tuple[
        tuple[NucleusObjectIssue, ...],
        tuple[ParentLinkIntegrityIssue, ...],
        tuple[BasalBodyIntegrityIssue, ...],
        tuple[BlockerEntry, ...],
    ]:
        """Walk the annotation state for integrity findings.

        Returns four parallel record sets the classifier consumes:
        nucleus-object issues, parent-link integrity issues, basal-body
        integrity issues, plus a small set of extra entries that don't
        map cleanly onto a per-record dataclass (the cilium-object
        findings and the role-derived channel reminder).
        """

        if self.state.layers.mask_layer is None:
            return ((), (), (), ())
        if mask is None:
            mask = np.asarray(self.state.layers.mask_layer.data)
        if cilium_ids is None:
            cilium_ids = self.cilium_ids_for_export(mask)
        if roles is None:
            roles = self.state.channel_marker_ids

        primary_schema_id = self.state.schema.schema_id if self.state.schema is not None else None
        nucleus_role_present = NUCLEUS_RUNNER_BINDING.required_marker_id in roles
        nucleus_issues = self._nucleus_object_issues()
        # The annotator's statement that the field holds no nuclei is what
        # completes an absent or empty nucleus mask.
        if (
            nucleus_role_present
            and primary_schema_id != NUCLEUS_INSTANCE.schema_id
            and not self.state.confirmed_no_nuclei
        ):
            nucleus_issues.extend(self._nucleus_mask_presence_issues())
        parent_issues: list[ParentLinkIntegrityIssue] = []
        if nucleus_role_present and primary_schema_id == CILIUM_INSTANCE.schema_id:
            parent_issues.extend(self._parent_decision_issues(cilium_ids))
        parent_issues.extend(self._parent_reference_issues(cilium_ids))
        basal_issues = self._basal_body_issues(
            cilium_ids,
            image_shape=mask.shape[-2:],
        )
        extras = self._cilium_object_entries()
        # A centrosome-channel suggestion needs the channel it read; a base
        # point a cilium model predicted, and a person's decision on one,
        # need none. The package contract applies the same predicate.
        if centrosome_suggestions_lack_a_centrosome_channel(
            self.state.basal_body.annotations.values(), roles
        ):
            extras.append(
                BlockerEntry(
                    message="centrosome channel missing (Load images tab)",
                    category=BlockerCategory.CHANNEL_MARKERS,
                    target_tab=WorkflowTab.LOAD,
                )
            )
        return (
            tuple(nucleus_issues),
            tuple(parent_issues),
            tuple(basal_issues),
            tuple(extras),
        )

    def _nucleus_object_issues(self) -> list[NucleusObjectIssue]:
        """Nucleus objects that are not accepted or lack their object mask."""

        issues: list[NucleusObjectIssue] = []
        if not self.state.nucleus_objects:
            return issues
        accepted_object_ids: set[int] = set()
        for nucleus_id, nucleus_object in sorted(self.state.nucleus_objects.items()):
            if nucleus_object.review_status != ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS:
                issues.append(
                    NucleusObjectIssue(
                        message=still_a_suggestion("nucleus", int(nucleus_id)),
                        detail=f"nucleus #{int(nucleus_id)}",
                        nucleus_id=int(nucleus_id),
                    )
                )
            else:
                accepted_object_ids.add(int(nucleus_id))
        object_mask_ids = {int(nucleus_id) for nucleus_id in self.state.nucleus_object_masks}
        for nucleus_id in sorted(accepted_object_ids - object_mask_ids):
            issues.append(
                NucleusObjectIssue(
                    message=records_inconsistent("nucleus", nucleus_id),
                    detail=f"nucleus #{nucleus_id}",
                    nucleus_id=nucleus_id,
                )
            )
        for nucleus_id in sorted(object_mask_ids - accepted_object_ids):
            issues.append(
                NucleusObjectIssue(
                    message=records_inconsistent("nucleus", nucleus_id),
                    detail=f"nucleus #{nucleus_id}",
                    nucleus_id=nucleus_id,
                )
            )
        return issues

    def _cilium_object_entries(self) -> list[BlockerEntry]:
        """Cilium objects that are not accepted or lack their object mask."""

        entries: list[BlockerEntry] = []
        if not self.state.cilium_objects:
            return entries

        def _entry(message: str, cilium_id: int) -> BlockerEntry:
            return BlockerEntry(
                message=message,
                category=BlockerCategory.CILIUM_GEOMETRY,
                target_tab=WorkflowTab.ANNOTATE,
                detail=f"cilium #{cilium_id}",
                cilium_id=int(cilium_id),
            )

        accepted_object_ids: set[int] = set()
        for cilium_id, cilium_object in sorted(self.state.cilium_objects.items()):
            if cilium_object.review_status != ACCEPTED_CILIUM_OBJECT_REVIEW_STATUS:
                entries.append(
                    _entry(still_a_suggestion("cilium", int(cilium_id)), int(cilium_id))
                )
            else:
                accepted_object_ids.add(int(cilium_id))
        object_mask_ids = {int(cilium_id) for cilium_id in self.state.cilium_object_masks}
        for cilium_id in sorted(accepted_object_ids - object_mask_ids):
            entries.append(
                _entry(records_inconsistent("cilium", cilium_id), cilium_id)
            )
        for cilium_id in sorted(object_mask_ids - accepted_object_ids):
            entries.append(
                _entry(records_inconsistent("cilium", cilium_id), cilium_id)
            )
        return entries

    def _nucleus_mask_presence_issues(self) -> list[NucleusObjectIssue]:
        """A nucleus channel is bound but no usable nucleus mask exists."""

        if self.state.nucleus_objects:
            if self.state.nucleus_object_masks:
                return []
            return [
                NucleusObjectIssue(
                    message=(
                        "nucleus object masks missing "
                        f"({tab_label_for(WorkflowTab.ANNOTATE)} tab)"
                    ),
                    target_tab=WorkflowTab.ANNOTATE,
                )
            ]
        nucleus_layer = self.state.layers.nucleus_mask_layer
        if nucleus_layer is None:
            return [
                NucleusObjectIssue(
                    message=f"nucleus mask missing ({tab_label_for(WorkflowTab.RUN)} tab)",
                    target_tab=WorkflowTab.RUN,
                )
            ]
        if not bool(np.any(np.asarray(nucleus_layer.data))):
            return [
                NucleusObjectIssue(
                    message=f"nucleus mask empty ({tab_label_for(WorkflowTab.ANNOTATE)} tab)",
                    target_tab=WorkflowTab.ANNOTATE,
                )
            ]
        return []

    def _parent_decision_issues(
        self,
        cilium_ids: set[int],
    ) -> list[ParentLinkIntegrityIssue]:
        """Finalize readiness of parent decisions across the export set.

        A cilium is open when it has no parent answer: no record, a
        session-only record, a proximity record that found no nucleus in
        range, or a withdrawn parent. Any link naming a parent, a person's
        orphan mark and a model's no-parent claim all answer it, whoever
        wrote them.
        """

        partition = partition_parent_link_finalization(
            self.parent_links_as_recorded(cilium_ids), cilium_ids
        )
        issues: list[ParentLinkIntegrityIssue] = []
        if partition.unresolved:
            undecided = len(partition.unresolved)
            noun = "cilium" if undecided == 1 else "cilia"
            # One finding for the whole set, counted as the cilia it names.
            # The cilia are named, so the person knows which to open: a link
            # the proximity rule no longer confirms (a nucleus beyond the
            # distance limit in force) leaves its cilium among these.
            issues.append(
                ParentLinkIntegrityIssue(
                    message=(
                        f"{undecided} {noun} "
                        f"without a parent decision: {_cilia_named(partition.unresolved)} "
                        "(Masks › Parent links)"
                    ),
                    object_count=undecided,
                )
            )
        return issues

    def _parent_reference_issues(
        self,
        cilium_ids: set[int],
    ) -> list[ParentLinkIntegrityIssue]:
        """Parent links whose cilium or parent nucleus no longer exists."""

        issues: list[ParentLinkIntegrityIssue] = []
        nucleus_ids: set[int] | None = None
        accepted_object_ids: set[int] | None = None
        all_object_ids: set[int] | None = None
        for link in self.state.link.links.values():
            if int(link.cilium_id) not in cilium_ids:
                issues.append(
                    ParentLinkIntegrityIssue(
                        message=f"stale parent link for absent cilium {link.cilium_id}",
                        detail=f"cilium #{int(link.cilium_id)}",
                        cilium_id=int(link.cilium_id),
                    )
                )
                continue
            if link.parent_nucleus_id is None:
                continue
            if self.state.layers.nucleus_mask_layer is None and not self.state.nucleus_objects:
                issues.append(
                    ParentLinkIntegrityIssue(
                        message="parent link requires nucleus mask",
                        detail=f"cilium #{int(link.cilium_id)}",
                        cilium_id=int(link.cilium_id),
                    )
                )
                continue
            parent_nucleus_id = int(link.parent_nucleus_id)
            if self.state.nucleus_objects:
                if accepted_object_ids is None:
                    accepted_object_ids = {
                        int(nucleus_id)
                        for nucleus_id, nucleus_object in self.state.nucleus_objects.items()
                        if nucleus_object.review_status == ACCEPTED_NUCLEUS_OBJECT_REVIEW_STATUS
                    }
                    all_object_ids = {int(nucleus_id) for nucleus_id in self.state.nucleus_objects}
                if parent_nucleus_id in accepted_object_ids:
                    continue
                if all_object_ids is not None and parent_nucleus_id in all_object_ids:
                    message = (
                        f"a cilium is linked to nucleus {parent_nucleus_id}, which is still "
                        "a suggestion: accept it or link the cilium elsewhere"
                    )
                else:
                    message = f"stale parent link for absent nucleus {parent_nucleus_id}"
                issues.append(
                    ParentLinkIntegrityIssue(
                        message=message,
                        detail=f"nucleus #{parent_nucleus_id}",
                        nucleus_id=parent_nucleus_id,
                    )
                )
                continue
            if nucleus_ids is None:
                nucleus = np.asarray(self.state.layers.nucleus_mask_layer.data)
                nucleus_ids = set(foreground_labels(nucleus))
            if parent_nucleus_id not in nucleus_ids:
                issues.append(
                    ParentLinkIntegrityIssue(
                        message=f"stale parent link for absent nucleus {link.parent_nucleus_id}",
                        detail=f"nucleus #{parent_nucleus_id}",
                        nucleus_id=parent_nucleus_id,
                    )
                )
        return issues

    def _basal_body_issues(
        self,
        cilium_ids: set[int],
        *,
        image_shape: tuple[int, ...],
    ) -> list[BasalBodyIntegrityIssue]:
        """Basal-body records that are stale, unresolved, or out of bounds."""

        issues: list[BasalBodyIntegrityIssue] = []
        height, width = image_shape
        for annotation in self.state.basal_body.annotations.values():
            detail = f"cilium #{int(annotation.cilium_id)}"
            cilium_id = int(annotation.cilium_id)
            if int(annotation.cilium_id) not in cilium_ids:
                issues.append(
                    BasalBodyIntegrityIssue(
                        message=(
                            f"stale basal-body annotation for absent cilium {annotation.cilium_id}"
                        ),
                        detail=detail,
                        cilium_id=cilium_id,
                    )
                )
                continue
            finalization_issue = _basal_body_finalization_issue(annotation)
            if finalization_issue is not None:
                issues.append(
                    BasalBodyIntegrityIssue(
                        message=finalization_issue, detail=detail, cilium_id=cilium_id
                    )
                )
            if annotation.status not in BASAL_BODY_STATUSES_WITH_COORDINATES:
                continue
            if annotation.row_px is None or annotation.col_px is None:
                issues.append(
                    BasalBodyIntegrityIssue(
                        message=(
                            f"basal-body record missing point for cilium {annotation.cilium_id}"
                        ),
                        detail=detail,
                        cilium_id=cilium_id,
                    )
                )
                continue
            if annotation.row_px >= height or annotation.col_px >= width:
                issues.append(
                    BasalBodyIntegrityIssue(
                        message=(
                            f"basal-body point outside image bounds for cilium "
                            f"{annotation.cilium_id}"
                        ),
                        detail=detail,
                        cilium_id=cilium_id,
                    )
                )
        return issues

    def cilium_geometry_findings(
        self,
        *,
        mask: np.ndarray,
        cilium_ids: set[int] | None = None,
        pixel_size_um: float,
    ) -> tuple[CiliumGeometryIssue, ...]:
        """Return per-cilium mask centerline-extractability findings.

        Cilium centerlines are derived from the cilium-instance mask at
        measurement time. The gate's job for cilium geometry is to
        confirm every cilium in the export set has a mask shape from
        which a single endpoint-to-endpoint centerline can be
        extracted at ``pixel_size_um``, which sets which interior holes
        the optics cannot resolve and the trace fills. Stored
        cilium_polylines on legacy packages are not consulted.
        """

        from ciliascope.measurement.mask_centerline_sanity import (
            centerline_sanity_findings,
            centerline_sanity_findings_for_object_masks,
        )

        if cilium_ids is None:
            cilium_ids = self.cilium_label_ids_for_geometry(mask)
        object_mask_ids = {int(cilium_id) for cilium_id in self.state.cilium_object_masks}
        object_backed_ids = cilium_ids & object_mask_ids
        label_only_ids = cilium_ids - object_backed_ids
        issues: list[CiliumGeometryIssue] = []
        if label_only_ids:
            # Save/export state refreshes several times while one package is
            # being hydrated. The projection is immutable across those
            # refreshes, so skeletonizing every label again only blocks image
            # navigation. Content identity, rather than ndarray identity,
            # invalidates the cache after an in-place brush edit.
            label_cache_key = (
                hash_sample_array(mask),
                tuple(sorted(label_only_ids)),
                float(pixel_size_um),
            )
            cached_issues = self._label_geometry_cache.pop(label_cache_key, None)
            if cached_issues is None:
                cached_issues = tuple(
                    CiliumGeometryIssue(
                        message=finding.message,
                        detail=f"cilium #{finding.label_id}",
                        cilium_id=int(finding.label_id),
                    )
                    for finding in centerline_sanity_findings(
                        mask, pixel_size_um=pixel_size_um
                    )
                    if finding.label_id in label_only_ids
                )
            self._label_geometry_cache[label_cache_key] = cached_issues
            if len(self._label_geometry_cache) > _LABEL_GEOMETRY_CACHE_LIMIT:
                oldest_key = next(iter(self._label_geometry_cache))
                self._label_geometry_cache.pop(oldest_key)
            issues.extend(cached_issues)
        active_cache_keys: set[
            tuple[int, tuple[tuple[int, int], tuple[int, int], tuple[int, int], str], float]
        ] = set()
        for cilium_id in sorted(object_backed_ids):
            object_mask = self.state.cilium_object_masks[cilium_id]
            cache_key = (
                cilium_id,
                _object_mask_geometry_key(object_mask),
                float(pixel_size_um),
            )
            active_cache_keys.add(cache_key)
            if cache_key not in self._object_geometry_cache:
                self._object_geometry_cache[cache_key] = tuple(
                    CiliumGeometryIssue(
                        message=finding.message,
                        detail=f"cilium #{finding.label_id}",
                        cilium_id=int(finding.label_id),
                    )
                    for finding in centerline_sanity_findings_for_object_masks(
                        {cilium_id: object_mask}, pixel_size_um=pixel_size_um
                    )
                )
            issues.extend(self._object_geometry_cache[cache_key])
        self._object_geometry_cache = {
            key: findings
            for key, findings in self._object_geometry_cache.items()
            if key in active_cache_keys
        }
        return tuple(issues)


def _object_mask_geometry_key(
    mask: BBoxMask | np.ndarray,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], str]:
    if isinstance(mask, BBoxMask):
        dense = mask.dense
        return (
            mask.origin_yx,
            mask.canvas_shape,
            tuple(int(axis) for axis in dense.shape),
            hash_sample_array(dense),
        )
    array = np.asarray(mask, dtype=bool)
    shape = tuple(int(axis) for axis in array.shape)
    return ((0, 0), shape, shape, hash_sample_array(array))
