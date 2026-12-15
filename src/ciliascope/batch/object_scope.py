"""Decide which object types need finding from their masks, authorship and settings.

Hand-made objects are retained. Model results are retained only while their
model, input channels and prediction parameters remain current. Cilia using
a nucleus prior must be found again when that prior changes. Refreshes
read source-file identities and small records, never image or mask pixels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ciliascope.batch.partial_package import SavedMasks
    from ciliascope.cohort.working_store import CohortFieldStatus
from ciliascope.contracts.sample_package import ProducingModelIdentity, SamplePackage, ParentLink, BasalBodyAnnotation
from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBounds
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text


def freeze_record(value: Any) -> Any:
    """Copy a YAML value into recursively immutable mappings and tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze_record(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(freeze_record(item) for item in value)
    return value


@dataclass(frozen=True, kw_only=True)
class PredictionStatus:
    """Prediction eligibility from the field record and package inventory without
    reading pixels. Hand edits and confirmed absences protect a type even when model
    settings change.
    """
    has_package: bool = False
    nucleus_count: int | None = None
    cilium_count: int | None = None
    prediction_roles: tuple[str, ...] = ()
    confirmed_no_cilia: bool = False
    confirmed_no_nuclei: bool = False
    prediction_settings_by_type: Mapping[str, Any] = field(default_factory=dict)
    requested_prediction_settings: Mapping[str, Any] = field(default_factory=dict)
    hand_edited_types: tuple[str, ...] = ()
    edited: bool = False
    masks_to_find_again: bool = False
    cilium_depends_on_nuclei: bool = False
    coupled: bool = False
    legacy_pair_current: bool | None = None
    package_settings_current: bool = True
    nucleus_revision: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, 'prediction_settings_by_type', freeze_record(self.prediction_settings_by_type or {}))
        object.__setattr__(self, 'requested_prediction_settings', freeze_record(self.requested_prediction_settings or {}))


def source_file_identity(path: str | Path) -> tuple[int, int, int]:
    """File identity, modification time and size, as used by the working store."""
    stat = Path(path).stat()
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def recorded_hand_edited_types(record: Mapping[str, Any]) -> set[str]:
    """Return the hand-edited object types named by ``record["hand_edited_types"]``, or
    ``{"nucleus", "cilium"}`` when a legacy record has ``edited: true`` without
    ``hand_edited_types`` or ``prediction_settings_by_type``.
    """
    types = set(record.get('hand_edited_types') or ())
    if (
        record.get('edited') is True
        and 'hand_edited_types' not in record
        and not record.get('prediction_settings_by_type')
    ):
        types.update(('nucleus', 'cilium'))
    return types


def annotation_protected_types(parent_links: Sequence[ParentLink], basal_body_annotations: Sequence[BasalBodyAnnotation]) -> tuple[str, ...]:
    """Types whose identities or basal annotations were set by a person."""
    return annotation_protected_types_from_sources(
        tuple(link.assignment_source for link in parent_links),
        tuple(base.status for base in basal_body_annotations),
    )


def annotation_protected_types_from_sources(link_sources: tuple[str, ...], basal_statuses: tuple[str, ...]) -> tuple[str, ...]:
    """Types protected by the authorship recorded on links and basal bodies."""
    if any(source in ('annotator', 'orphan') for source in link_sources):
        return ('nucleus', 'cilium')
    if any(status in ('annotated', 'not_visible') for status in basal_statuses):
        return ('cilium',)
    return ()

def prediction_settings_for_type(
    target: str, *, model_identity: ProducingModelIdentity,
    input_channels: Sequence[Mapping[str, Any]], pixel_size_um: float,
    parameters: Mapping[str, Any], depends_on_nuclei: bool = False,
    nucleus_prediction: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record per-type reuse settings including model, channel identities, calibration
    (µm/px), parameters and any dependency on the raw nucleus prediction.
    """
    if target not in ('nucleus', 'cilium'):
        raise ValueError(f'Unknown prediction target: {target}')
    settings = {
        "model_identity": model_identity.to_dict(),
        "profile_id": model_identity.profile_id,
        "runner_id": model_identity.runner_id,
        "content_sha256": model_identity.content_sha256,
        "inputs": [
            {"source_identity": list(source_file_identity(channel['path'])),
             "channel": {**channel, 'path': str(Path(channel['path']).resolve())}}
            for channel in input_channels
        ],
        "pixel_size_um": float(pixel_size_value_text(pixel_size_um)),
        "parameters": deepcopy(dict(parameters)),
        "depends_on_nuclei": bool(depends_on_nuclei),
    }
    if nucleus_prediction is not None:
        settings['nucleus_prediction'] = raw_nucleus_prediction_settings(nucleus_prediction)
    return settings


def raw_nucleus_prediction_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The raw nucleus model inputs before its display-only size filter."""
    raw = dict(settings)
    for key in ("result_mask_sha256", "handmade", "nucleus_prior_sha256"):
        raw.pop(key, None)
    raw["parameters"] = dict(raw.get("parameters", {}))
    raw["parameters"].pop("nucleus_filter", None)
    return raw


def settings_match(saved: Mapping[str, Any], requested: Mapping[str, Any]) -> bool:
    """Compare source facts and parameters, excluding mask digests and authorship."""
    ignored = {"result_mask_sha256", "handmade", "nucleus_prior_sha256", "nucleus_prior_revision"}
    return freeze_record({k: v for k, v in saved.items() if k not in ignored}) == freeze_record(
        {k: v for k, v in requested.items() if k not in ignored}
    ) and ('nucleus_prior_revision' not in requested
           or saved.get('nucleus_prior_revision') == requested['nucleus_prior_revision'])

def prediction_targets_for_status(
    status: PredictionStatus | CohortFieldStatus, scope: str = "remaining", *,
    requested_settings: Mapping[str, Any] | None = None,
    cilium_depends_on_nuclei: bool | None = None, coupled: bool | None = None,
) -> tuple[str, ...]:
    """Select missing or stale types, or all unprotected types, nuclei first. Include
    dependent cilia when nuclei change and both directions for coupled models.
    Preserve hand annotations and confirmed absences.
    """
    if not status.has_package:
        return ("nucleus", "cilium")
    roles = status.prediction_roles
    saved_settings = status.prediction_settings_by_type or {}
    requested = requested_settings
    if requested is None:
        requested = status.requested_prediction_settings or {}
    protected = set(status.hand_edited_types)
    if status.edited and not protected:
        protected.update(('nucleus', 'cilium'))
    targets = set()
    for target in ("nucleus", "cilium"):
        predicted = f"{target}_predicted" in roles
        present = ((status.nucleus_count if target == "nucleus" else status.cilium_count) or 0) > 0
        absent = (status.confirmed_no_nuclei if target == "nucleus" else status.confirmed_no_cilia)
        saved = saved_settings.get(target)
        if absent or (present and not predicted) or (saved and saved.get("handmade")):
            protected.add(target)
        if target in protected:
            continue
        if status.legacy_pair_current is not None and not saved_settings:
            if scope == 'all' or not status.legacy_pair_current:
                targets.add(target)
        elif predicted and not saved_settings:
            # A record that holds no per-type settings states staleness for
            # the pair by its own flag; the run compares its paired settings.
            if scope == 'all' or status.masks_to_find_again:
                targets.add(target)
        elif not status.package_settings_current:
            targets.add(target)
        elif not (present or predicted):
            targets.add(target)
        elif saved and saved.get("mixed_predictions"):
            targets.add(target)
        elif scope == "all":
            targets.add(target)
        elif target == "cilium" and status.masks_to_find_again:
            targets.add(target)
        elif target in requested and predicted:
            # A type whose settings were not recorded is no proof of a match.
            if saved is None or not settings_match(saved, requested[target]):
                targets.add(target)
    depends = cilium_depends_on_nuclei
    if depends is None:
        depends = status.cilium_depends_on_nuclei
    depends = depends or bool(saved_settings.get("cilium", {}).get("depends_on_nuclei"))
    paired = coupled if coupled is not None else status.coupled
    if (depends or paired) and "nucleus" in targets and "cilium" not in protected:
        targets.add("cilium")
    if paired and "cilium" in targets and "nucleus" not in protected:
        targets.add("nucleus")
    return tuple(target for target in ("nucleus", "cilium") if target in targets)


def package_settings_match(record: Mapping[str, Any], requested: Mapping[str, Any]) -> bool:
    """Keep a folder package only while its channel inventory and object type agree.

    A single-image write need not have paired settings. When a folder pass
    recorded them, every packaged channel matters, including unmeasured ones.
    Model-specific settings are compared separately for each object type.
    The annotator name is provenance, not an input to either model: a folder
    another person found is kept, in the run as in the image list.
    """
    saved = record.get('predict_settings')
    if not isinstance(saved, Mapping):
        return True
    return all(freeze_record(saved.get(key)) == freeze_record(requested[key])
               for key in ('channels', 'object_cardinality') if key in requested)


def paired_settings_match(record: Mapping[str, Any], requested: Mapping[str, Any]) -> bool:
    """Return whether a legacy record (status ``"predicted"`` or ``"measured"``) matches
    ``requested`` on paired ``predict_settings``, ignoring
    ``prediction_settings_by_type``, ``cilium_uses_conditioned_cascade``, and
    ``annotator``.
    """
    saved = record.get('predict_settings')
    if not isinstance(saved, Mapping):
        return False
    added = {'prediction_settings_by_type', 'cilium_uses_conditioned_cascade', 'annotator'}
    return record.get('status') in ('predicted', 'measured') and freeze_record(
        {key: value for key, value in saved.items() if key not in added}
    ) == freeze_record({key: value for key, value in requested.items() if key not in added})


def prediction_status_from_record(record: Mapping[str, Any], *, has_package: bool) -> PredictionStatus:
    """Describe the masks and authorship a field writer recorded."""
    from ciliascope.io.folder_run_layout import field_record_masks_to_find_again

    roles = record.get('prediction_roles')
    if roles is None and isinstance(record.get('predict_settings'), Mapping):
        roles = ('nucleus_predicted', 'cilium_predicted')
    return PredictionStatus(
        has_package=has_package, edited=record.get('edited') is True,
        nucleus_revision=int(record.get('nucleus_revision', 0)),
        nucleus_count=record.get('nucleus_count'), cilium_count=record.get('cilium_count'),
        prediction_roles=tuple(roles or ()),
        confirmed_no_cilia=bool(record.get('confirmed_no_cilia')),
        confirmed_no_nuclei=bool(record.get('confirmed_no_nuclei')),
        prediction_settings_by_type=record.get('prediction_settings_by_type') or {},
        hand_edited_types=tuple(sorted(recorded_hand_edited_types(record))),
        masks_to_find_again=field_record_masks_to_find_again(record),
    )


def prediction_status_from_package(package: SamplePackage, record: Mapping[str, Any] | None = None) -> PredictionStatus:
    """Describe saved objects from their manifest and field record alone."""

    from ciliascope.io.folder_run_layout import field_record_masks_to_find_again

    record = record or {}
    settings = record.get("prediction_settings_by_type", {}) or {}
    edited = recorded_hand_edited_types(record)
    edited.update(annotation_protected_types(package.parent_links, package.basal_body_annotations))
    return PredictionStatus(
        has_package=True, edited=record.get("edited") is True,
        nucleus_revision=int(record.get('nucleus_revision', 0)),
        nucleus_count=record.get("nucleus_count", len(package.nucleus_objects) or None),
        cilium_count=record.get("cilium_count", len(package.cilium_objects) or None),
        prediction_roles=tuple(package.companion_masks),
        confirmed_no_cilia=package.confirmed_no_cilia,
        confirmed_no_nuclei=package.confirmed_no_nuclei,
        prediction_settings_by_type=settings, hand_edited_types=tuple(sorted(edited)),
        masks_to_find_again=field_record_masks_to_find_again(record),
    )


def record_protects_type(record: Mapping[str, Any], target: str) -> bool:
    """Whether a field's recorded authorship protects a type from replacement."""
    status = PredictionStatus(
        has_package=True, edited=record.get('edited') is True,
        hand_edited_types=tuple(sorted(recorded_hand_edited_types(record))),
        prediction_settings_by_type=record.get('prediction_settings_by_type') or {},
    )
    return target not in prediction_targets_for_status(status, 'all')


def prediction_status_from_payload(payload: SavedMasks, record: Mapping[str, Any] | None = None) -> PredictionStatus:
    """Describe arrays already loaded by a writer or a requested package read."""
    from ciliascope.io.package.object_counts import object_count
    return replace(
        prediction_status_from_package(payload.package, record),
        nucleus_count=object_count(payload.companion_masks.get('nucleus'), payload.package.nucleus_objects),
        cilium_count=object_count(payload.mask, payload.package.cilium_objects),
    )


def cilium_prediction_parameters(runner_kwargs: Mapping[str, Any], length_bounds: CiliumLengthBounds) -> dict[str, Any]:
    """The physical detection parameters used by either prediction entry point."""
    return {
        'cilium_runner_kwargs': dict(runner_kwargs),
        'cilium_length_bounds': {
            'minimum_length_um': float(length_bounds.minimum_length_um),
            'maximum_length_um': float(length_bounds.maximum_length_um),
        },
    }
