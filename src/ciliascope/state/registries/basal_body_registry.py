"""A single basal body annotation per cilium.

A human annotation applies regardless of stain. Suggestions may come from
a centrosome channel with a suitable recipe or a cilium model trained
with a base head.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ciliascope.contracts.channels import SampleChannels, SpecOverrides
from ciliascope.contracts.sample_package import BasalBodyAnnotation
from ciliascope.state.registry_arguments import instance_of, label_id


@dataclass(frozen=True)
class BasalBodySessionSnapshotToken:
    """Snapshot of basal-body annotations by cilium ID captured before an edit."""

    annotations: Mapping[int, BasalBodyAnnotation]


@dataclass(frozen=True)
class BasalBodyFullSnapshotToken:
    """Complete snapshot of basal-body annotations by cilium ID for full restoration."""

    annotations: Mapping[int, BasalBodyAnnotation]


@dataclass(frozen=True)
class BasalBodyHydrationResult:
    """Counts from hydrating saved basal-body annotations: kept (``hydrated_count``),
    missing-cilium (``stale_cilium_count``), and excluded when review does not apply
    (``not_applicable_count``).
    """

    hydrated_count: int
    stale_cilium_count: int
    not_applicable_count: int


@dataclass
class BasalBodyRegistry:
    """Owns the per-cilium basal-body annotations."""

    _annotations: dict[int, BasalBodyAnnotation] = field(default_factory=dict)
    _annotations_view: MappingProxyType | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def annotations(self) -> MappingProxyType:
        """Read-only view of annotations by cilium ID."""
        if self._annotations_view is None:
            self._annotations_view = MappingProxyType(self._annotations)
        return self._annotations_view

    def annotation_for(self, cilium_id: int) -> BasalBodyAnnotation | None:
        """Return the basal-body annotation for positive ``cilium_id``, or ``None`` if
        absent.
        """
        return self._annotations.get(label_id(cilium_id, "cilium_id"))

    def __contains__(self, cilium_id: object) -> bool:
        try:
            key = label_id(cilium_id, "cilium_id")
        except (TypeError, ValueError):
            return False
        return key in self._annotations

    def __len__(self) -> int:
        return len(self._annotations)

    def set_annotation(
        self, cilium_id: int, annotation: BasalBodyAnnotation
    ) -> None:
        """Assign or replace a basal-body annotation under ``cilium_id``. Raises
        ``TypeError`` on invalid types and ``ValueError`` if ``cilium_id`` is
        nonpositive or differs from ``annotation.cilium_id``.
        """
        key = label_id(cilium_id, "cilium_id")
        coerced = instance_of(annotation, BasalBodyAnnotation, "annotation")
        if int(coerced.cilium_id) != key:
            raise ValueError(
                "annotation.cilium_id must match the mapping key, "
                f"got key={key}, annotation.cilium_id={coerced.cilium_id}"
            )
        updated = dict(self._annotations)
        updated[key] = coerced
        self._replace_annotations(updated)

    def remove_annotation(self, cilium_id: int) -> BasalBodyAnnotation | None:
        """Remove and return the basal-body annotation for positive ``cilium_id``, or
        ``None`` if absent.
        """
        key = label_id(cilium_id, "cilium_id")
        if key not in self._annotations:
            return None
        updated = dict(self._annotations)
        removed = updated.pop(key, None)
        self._replace_annotations(updated)
        return removed

    def purge_for_instances(self, cilium_ids: set[int]) -> int:
        """Remove all annotations for disappeared ``cilium_ids`` and return the count
        removed.
        """
        keys = {label_id(cid, "cilium_ids") for cid in cilium_ids}
        if not keys:
            return 0
        kept = {
            cid: annotation
            for cid, annotation in self._annotations.items()
            if cid not in keys
        }
        removed_count = len(self._annotations) - len(kept)
        if removed_count:
            self._replace_annotations(kept)
        return removed_count

    def purge_predictions_for_instances(self, cilium_ids: set[int]) -> int:
        """Remove only ``"predicted"`` annotations for shape-edited ``cilium_ids`` and
        return the count removed, preserving human ``"annotated"`` and
        ``"not_visible"`` decisions.
        """

        keys = {label_id(cid, "cilium_ids") for cid in cilium_ids}
        if not keys:
            return 0
        kept = {
            cid: annotation
            for cid, annotation in self._annotations.items()
            if cid not in keys or annotation.status != "predicted"
        }
        removed_count = len(self._annotations) - len(kept)
        if removed_count:
            self._replace_annotations(kept)
        return removed_count

    def discard_machine_suggestions(self) -> int:
        """Remove all ``"predicted"`` annotations while preserving human decisions and
        return the count removed (no-op when zero).
        """

        kept = {
            cid: annotation
            for cid, annotation in self._annotations.items()
            if annotation.status != "predicted"
        }
        removed_count = len(self._annotations) - len(kept)
        if removed_count:
            self._replace_annotations(kept)
        return removed_count

    def clear(self) -> int:
        """Remove all annotations and return the count removed."""
        removed_count = len(self._annotations)
        if removed_count:
            self._replace_annotations({})
        return removed_count

    def replace_annotations(
        self,
        annotations: Mapping[int, BasalBodyAnnotation] | Iterable[BasalBodyAnnotation],
    ) -> None:
        """Replace all annotations from a mapping or iterable (last record per ID wins).
        Raises ``ValueError`` on nonpositive or mismatched keys.
        """
        self._replace_annotations(
            _coerce_annotation_mapping(annotations, "annotations")
        )

    def record_session_snapshot(self) -> BasalBodySessionSnapshotToken:
        """Capture a shallow copy of current annotations for edit undo."""
        return BasalBodySessionSnapshotToken(annotations=dict(self._annotations))

    def restore_session_snapshot(
        self, token: BasalBodySessionSnapshotToken
    ) -> None:
        """Replace all annotations from a ``BasalBodySessionSnapshotToken``. Raises
        ``TypeError`` otherwise.
        """
        snapshot = instance_of(token, BasalBodySessionSnapshotToken, "token")
        self._replace_annotations(dict(snapshot.annotations))

    def restore_session_snapshot_for_cilium_ids(
        self,
        token: BasalBodySessionSnapshotToken,
        cilium_ids: set[int],
        live_cilium_ids: set[int],
    ) -> int:
        """Selectively restore annotations for ``cilium_ids`` present in
        ``live_cilium_ids``, removing entries for affected IDs absent from
        ``live_cilium_ids`` or the snapshot, and return the count changed.
        """
        snapshot = instance_of(token, BasalBodySessionSnapshotToken, "token")
        keys = {label_id(cid, "cilium_ids") for cid in cilium_ids}
        live_keys = {
            label_id(cid, "live_cilium_ids") for cid in live_cilium_ids
        }
        updated = dict(self._annotations)
        changed = 0
        for cilium_id in keys:
            replacement = (
                snapshot.annotations.get(cilium_id)
                if cilium_id in live_keys
                else None
            )
            current = updated.get(cilium_id)
            if replacement is None:
                if cilium_id in updated:
                    updated.pop(cilium_id, None)
                    changed += 1
                continue
            if current != replacement:
                updated[cilium_id] = replacement
                changed += 1
        if changed:
            self._replace_annotations(updated)
        return changed

    def record_full_snapshot(self) -> BasalBodyFullSnapshotToken:
        """Capture a shallow copy of all annotations for full restoration."""
        return BasalBodyFullSnapshotToken(annotations=dict(self._annotations))

    def restore_full_snapshot(self, token: BasalBodyFullSnapshotToken) -> None:
        """Replace all annotations from a ``BasalBodyFullSnapshotToken``. Raises
        ``TypeError`` otherwise.
        """
        snapshot = instance_of(token, BasalBodyFullSnapshotToken, "token")
        self._replace_annotations(dict(snapshot.annotations))

    def serialize_for_save(self) -> tuple[BasalBodyAnnotation, ...]:
        """Return annotations as a tuple ordered by ascending cilium ID."""
        return tuple(self._annotations[cid] for cid in sorted(self._annotations))

    def hydrate_from_save(
        self,
        annotations: Iterable[BasalBodyAnnotation],
        *,
        cilium_label_ids: set[int],
        channels: SampleChannels | None,
        spec_overrides: SpecOverrides | None = None,
    ) -> BasalBodyHydrationResult:
        """Replace current annotations with applicable saved records and return kept,
        stale, and inapplicable counts. Clears the registry and counts all records as
        inapplicable when review does not apply. Otherwise, retains only records
        whose cilium ID is in ``cilium_label_ids``.
        """
        saved = _coerce_annotation_mapping(annotations, "annotations")
        # Saved records apply whatever the image's stains. Only the per-image
        # opt-out, or an image with no channels bound, sets them aside.
        if not self.review_applies_to_current_sample(
            channels, spec_overrides=spec_overrides
        ):
            self._replace_annotations({})
            return BasalBodyHydrationResult(
                hydrated_count=0,
                stale_cilium_count=0,
                not_applicable_count=len(saved),
            )
        live_ids = {
            label_id(cid, "cilium_label_ids") for cid in cilium_label_ids
        }
        hydrated: dict[int, BasalBodyAnnotation] = {}
        stale_count = 0
        for cilium_id, annotation in saved.items():
            if cilium_id not in live_ids:
                stale_count += 1
                continue
            hydrated[cilium_id] = annotation
        self._replace_annotations(hydrated)
        return BasalBodyHydrationResult(
            hydrated_count=len(hydrated),
            stale_cilium_count=stale_count,
            not_applicable_count=0,
        )

    def review_applies_to_current_sample(
        self,
        channels: SampleChannels | None,
        *,
        spec_overrides: SpecOverrides | None = None,
    ) -> bool:
        """Return ``True`` whenever at least one channel is bound regardless of stain,
        unless ``spec_overrides.basal_body_suggestion_disabled`` is set.
        """

        if channels is None or len(channels) == 0:
            return False
        return not (
            spec_overrides is not None and spec_overrides.basal_body_suggestion_disabled
        )

    def _replace_annotations(
        self, annotations: dict[int, BasalBodyAnnotation]
    ) -> None:
        self._annotations = annotations
        self._annotations_view = None


def _coerce_annotation_mapping(
    annotations: Mapping[int, BasalBodyAnnotation] | Iterable[BasalBodyAnnotation],
    name: str,
) -> dict[int, BasalBodyAnnotation]:
    if isinstance(annotations, Mapping):
        iterable = annotations.items()
    else:
        iterable = ((None, annotation) for annotation in annotations)
    coerced: dict[int, BasalBodyAnnotation] = {}
    for raw_cilium_id, raw_annotation in iterable:
        annotation = instance_of(raw_annotation, BasalBodyAnnotation, name)
        if raw_cilium_id is None:
            raw_cilium_id = annotation.cilium_id
        cilium_id = label_id(raw_cilium_id, f"{name}.cilium_id")
        if int(annotation.cilium_id) != cilium_id:
            raise ValueError(
                "annotation.cilium_id must match the mapping key, "
                f"got key={cilium_id}, annotation.cilium_id={annotation.cilium_id}"
            )
        coerced[cilium_id] = annotation
    return coerced
