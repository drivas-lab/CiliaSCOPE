"""Accepted masks and their sources provide the baseline for merging predictions with
edits. Snapshots share arrays and the nucleus filter cache keys on array identity.
Replace arrays to avoid stale results and preserve undo.
"""

from __future__ import annotations

from copy import deepcopy

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np

from ciliascope.contracts.cilium_detection_bounds import CiliumLengthBoundsReport
from ciliascope.contracts.sample_package import (
    ImportedPredictionSource,
    NucleusInstanceProvenance,
    ProducingModelIdentity,
)
from ciliascope.hashing import hash_sample_array

# Canonical companion-role names, exported so the run and profile-resolver
# writers share one spelling. The model provenance dictionaries key on them.
NUCLEUS_PREDICTED_COMPANION_ROLE: Final[str] = "nucleus_predicted"
CILIUM_PREDICTED_COMPANION_ROLE: Final[str] = "cilium_predicted"


NucleusFilterCacheKey = tuple[int, float | None, float, float | None, bool, float]
"""Six-element cache key for the nucleus filter call.

Elements, in order: ``(id(predicted_mask), pixel_size_um, min_diameter_um,
max_diameter_um, recover_edge_truncated, min_visible_arc_angle_deg)``.

The key answers whether anything that would change the filtered output has
changed since the last filter call. ``pixel_size_um`` is ``None`` when no
pixel size is known; ``max_diameter_um`` is ``None`` when no upper bound is
set. The first element is ``id()`` of the raw predicted mask, so a re-run
that writes a new array object invalidates the cache without a content
hash; this holds only while writers do not mutate stored arrays in place.
Every writer builds the key through
:meth:`PredictionRegistry.nucleus_filter_cache_key` so all agree on its
shape. It is an invalidation token, not provenance, and is never persisted:
after a reopen the filtered mask is recomputed from the raw mask and the
current parameters.
"""


@dataclass(frozen=True)
class NucleusPredictionView:
    """Frozen view of raw predicted mask, imported mask, ``nucleus_predicted`` model ID,
    and per-nucleus arc-fit provenance. Read the filtered cache via
    :meth:`PredictionRegistry.filtered_nucleus_with_key`.
    """

    predicted_mask: np.ndarray | None
    imported_from_prediction_mask: np.ndarray | None
    model_id: str | None
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...] = ()


@dataclass(frozen=True)
class CiliumPredictionView:
    """Frozen view of raw predicted mask, imported mask, preserves-on-rerun flag, and
    ``cilium_predicted`` model ID.
    """

    predicted_mask: np.ndarray | None
    imported_from_prediction_mask: np.ndarray | None
    imported_from_prediction_preserves_on_rerun: bool
    model_id: str | None

@dataclass(frozen=True)
class CiliumLengthBoundsRecord:
    """Length-bound report for the cilium prediction, whether cilia were edited by hand
    (``edited_by_hand``), and the baseline cilium labels (``objects``) last known to
    match it.

    When ``objects`` is ``None``, saves conservatively mark the cilia as edited.
    """

    report: CiliumLengthBoundsReport
    edited_by_hand: bool
    objects: np.ndarray | None


@dataclass(frozen=True)
class PredictionSessionSnapshotToken:
    """Edit-undo snapshot bundling imported masks, their ``ImportedPredictionSource``
    records, the cilium preserves-on-rerun flag, model IDs and identities by
    companion role, nucleus arc-fit provenance, and prediction settings so undo
    cannot attribute pixels to the wrong model.
    """

    nucleus_imported_from_prediction_mask: np.ndarray | None
    nucleus_imported_from_prediction_source: ImportedPredictionSource | None
    cilium_imported_from_prediction_mask: np.ndarray | None
    cilium_imported_from_prediction_source: ImportedPredictionSource | None
    cilium_imported_from_prediction_preserves_on_rerun: bool
    prediction_source_model_ids: Mapping[str, str | None]
    prediction_source_model_identities: Mapping[str, ProducingModelIdentity]
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...]
    prediction_settings_by_type: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictionFullSnapshotToken:
    """Layer-removal snapshot of every ``PredictionRegistry`` field, including raw,
    filtered, imported, and opened masks, filter cache key, model provenance,
    prediction settings, arc-fit provenance, and cilium length bounds.
    """

    predicted_nucleus_mask: np.ndarray | None
    filtered_nucleus_prediction_mask: np.ndarray | None
    filtered_nucleus_prediction_key: NucleusFilterCacheKey | None
    nucleus_imported_from_prediction_mask: np.ndarray | None
    nucleus_imported_from_prediction_source: ImportedPredictionSource | None
    predicted_cilium_mask: np.ndarray | None
    cilium_imported_from_prediction_mask: np.ndarray | None
    cilium_imported_from_prediction_source: ImportedPredictionSource | None
    cilium_imported_from_prediction_preserves_on_rerun: bool
    prediction_source_model_ids: Mapping[str, str | None]
    prediction_source_model_identities: Mapping[str, ProducingModelIdentity]
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...]
    prediction_settings_by_type: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    nucleus_mask_when_opened: np.ndarray | None = None
    cilium_mask_when_opened: np.ndarray | None = None
    cilium_length_bounds: CiliumLengthBoundsRecord | None = None


@dataclass(frozen=True)
class _PredictionState:
    """Immutable bundle of all prediction fields replaced wholesale on every write so
    readers never observe partial updates.
    """

    predicted_nucleus_mask: np.ndarray | None = None
    filtered_nucleus_prediction_mask: np.ndarray | None = None
    filtered_nucleus_prediction_key: NucleusFilterCacheKey | None = None
    nucleus_imported_from_prediction_mask: np.ndarray | None = None
    nucleus_imported_from_prediction_source: ImportedPredictionSource | None = None
    predicted_cilium_mask: np.ndarray | None = None
    cilium_imported_from_prediction_mask: np.ndarray | None = None
    cilium_imported_from_prediction_source: ImportedPredictionSource | None = None
    cilium_imported_from_prediction_preserves_on_rerun: bool = True
    prediction_source_model_ids: Mapping[str, str | None] = field(
        default_factory=dict
    )
    prediction_source_model_identities: Mapping[str, ProducingModelIdentity] = field(
        default_factory=dict
    )
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...] = ()
    prediction_settings_by_type: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    nucleus_mask_when_opened: np.ndarray | None = None
    cilium_mask_when_opened: np.ndarray | None = None
    cilium_length_bounds: CiliumLengthBoundsRecord | None = None


def applied_prediction_settings(settings, mask, *, handmade=False, previous_settings=None, previous_mask=None, previous_prediction=None):
    """Return a deep copy of ``settings`` stamped with ``result_mask_sha256`` and
    ``handmade``, or ``None`` if ``settings`` is ``None``.

    When ``handmade`` is true but ``previous_mask`` equals ``previous_prediction``
    and was not marked handmade, resets ``handmade`` to ``False`` and sets
    ``mixed_predictions=True`` if ``previous_settings`` is absent or differs under
    :func:`ciliascope.batch.object_scope.settings_match`.
    """
    if settings is None:
        return None
    mixed = False
    if handmade and previous_prediction is not None and previous_mask is not None:
        from ciliascope.batch.object_scope import settings_match
        if np.array_equal(previous_mask, previous_prediction) and not (previous_settings or {}).get("handmade"):
            # Keeping an unchanged model mask does not turn it into a drawing.
            handmade = False
            mixed = previous_settings is None or not settings_match(previous_settings, settings)
    result = {
        **deepcopy(dict(settings)),
        "result_mask_sha256": hash_sample_array(np.asarray(mask)),
        "handmade": bool(handmade),
    }
    if mixed:
        result["mixed_predictions"] = True
    return result


_VALID_TARGETS: Final[frozenset[str]] = frozenset({"nucleus", "cilium"})
_TARGET_ROLE: Final[Mapping[str, str]] = {
    "nucleus": NUCLEUS_PREDICTED_COMPANION_ROLE,
    "cilium": CILIUM_PREDICTED_COMPANION_ROLE,
}
_CURRENT_PREDICTION_SOURCE: Final[object] = object()


@dataclass
class PredictionRegistry:
    """Owns prediction masks, filter cache, settings, and model provenance for one open
    image. Validating writers check inputs before atomically replacing state. Stored
    arrays are shared by reference and must not be mutated in place.
    """

    _state: _PredictionState = field(default_factory=_PredictionState)

    # ----- Read API ----------------------------------------------

    @property
    def predicted_nucleus_mask(self) -> np.ndarray | None:
        """Raw mask stored as ``nucleus_predicted``."""
        return self._state.predicted_nucleus_mask

    @property
    def filtered_nucleus_prediction_mask(self) -> np.ndarray | None:
        """Filtered nucleus mask used for merging or refiltering."""
        return self._state.filtered_nucleus_prediction_mask

    @property
    def filtered_nucleus_prediction_key(self) -> NucleusFilterCacheKey | None:
        """Cache key for the filtered mask."""
        return self._state.filtered_nucleus_prediction_key

    @property
    def nucleus_imported_from_prediction_mask(self) -> np.ndarray | None:
        """Nucleus mask accepted from prediction."""
        return self._state.nucleus_imported_from_prediction_mask

    @property
    def nucleus_imported_from_prediction_source(
        self,
    ) -> ImportedPredictionSource | None:
        """Raw prediction and model identity behind the imported nucleus mask."""
        return self._state.nucleus_imported_from_prediction_source

    @property
    def nucleus_imported_from_prediction_source_sha256(self) -> str | None:
        """Digest of the raw nucleus prediction used for import, if known."""
        source = self._state.nucleus_imported_from_prediction_source
        return None if source is None else source.raw_prediction_sha256

    @property
    def predicted_cilium_mask(self) -> np.ndarray | None:
        """Raw cilium prediction."""
        return self._state.predicted_cilium_mask

    @property
    def cilium_length_bounds(self) -> CiliumLengthBoundsRecord | None:
        """Recorded length limits and affected objects."""
        return self._state.cilium_length_bounds

    def cilium_length_bounds_for_save(
        self, cilium_mask: np.ndarray | None
    ) -> tuple[CiliumLengthBoundsReport | None, bool | None]:
        """Return the length report and edit flag, or (None, None) without a bounded
        prediction. Count a prior edit or a changed pixel partition as edited. Ignore
        label numbering and treat None as empty.
        """

        record = self._state.cilium_length_bounds
        if record is None:
            return None, None
        edited = record.edited_by_hand or not _same_objects(record.objects, cilium_mask)
        return record.report, edited

    @property
    def cilium_imported_from_prediction_mask(self) -> np.ndarray | None:
        """Cilium mask accepted from prediction."""
        return self._state.cilium_imported_from_prediction_mask

    @property
    def cilium_imported_from_prediction_source(
        self,
    ) -> ImportedPredictionSource | None:
        """Raw prediction and model identity behind the imported cilium mask."""
        return self._state.cilium_imported_from_prediction_source

    @property
    def cilium_imported_from_prediction_preserves_on_rerun(self) -> bool:
        """Whether to preserve the import when running prediction again."""
        return self._state.cilium_imported_from_prediction_preserves_on_rerun

    def mask_when_opened(self, target: str) -> np.ndarray | None:
        """Return the ``"nucleus"`` or ``"cilium"`` mask as it stood when the image
        opened, or ``None`` if opened empty. Raises ``ValueError`` for unknown
        targets. Never persisted. It tracks objects finalized before opening so later
        prediction runs can preserve them.
        """

        if target == "nucleus":
            return self._state.nucleus_mask_when_opened
        if target == "cilium":
            return self._state.cilium_mask_when_opened
        raise ValueError(f"target must be 'nucleus' or 'cilium'; got {target!r}")

    @property
    def prediction_source_model_ids(self) -> Mapping[str, str | None]:
        """Model IDs by companion role. Treat the returned mapping as read-only."""
        return self._state.prediction_source_model_ids

    @property
    def prediction_source_model_identities(
        self,
    ) -> Mapping[str, ProducingModelIdentity]:
        """The model identity recorded for each predicted companion role."""

        return self._state.prediction_source_model_identities

    @property
    def prediction_settings_by_type(self) -> Mapping[str, Mapping[str, Any]]:
        """The inputs and settings that produced each object type."""
        return self._state.prediction_settings_by_type

    @property
    def nucleus_instance_provenance(
        self,
    ) -> tuple[NucleusInstanceProvenance, ...]:
        """The per-nucleus arc-fit provenance tuple.

        Returned by reference because the tuple is immutable.
        """

        return self._state.nucleus_instance_provenance

    @property
    def nucleus_view(self) -> NucleusPredictionView:
        """Return a frozen ``NucleusPredictionView`` sharing the stored nucleus arrays."""
        return NucleusPredictionView(
            predicted_mask=self._state.predicted_nucleus_mask,
            imported_from_prediction_mask=(
                self._state.nucleus_imported_from_prediction_mask
            ),
            model_id=self._state.prediction_source_model_ids.get(
                NUCLEUS_PREDICTED_COMPANION_ROLE
            ),
            nucleus_instance_provenance=(
                self._state.nucleus_instance_provenance
            ),
        )

    @property
    def cilium_view(self) -> CiliumPredictionView:
        """Return a frozen ``CiliumPredictionView`` sharing the stored cilium arrays."""
        return CiliumPredictionView(
            predicted_mask=self._state.predicted_cilium_mask,
            imported_from_prediction_mask=(
                self._state.cilium_imported_from_prediction_mask
            ),
            imported_from_prediction_preserves_on_rerun=(
                self._state.cilium_imported_from_prediction_preserves_on_rerun
            ),
            model_id=self._state.prediction_source_model_ids.get(
                CILIUM_PREDICTED_COMPANION_ROLE
            ),
        )

    def filtered_nucleus_with_key(
        self,
    ) -> tuple[np.ndarray | None, NucleusFilterCacheKey | None]:
        """Return the cached ``(filtered_nucleus_prediction_mask,
        filtered_nucleus_prediction_key)`` pair.
        """

        return (
            self._state.filtered_nucleus_prediction_mask,
            self._state.filtered_nucleus_prediction_key,
        )

    def model_id_for(self, target: str) -> str | None:
        """Return the recorded companion model ID for ``"nucleus"`` or ``"cilium"``, or
        ``None``. Raises ``ValueError`` for unknown targets.
        """

        role = _TARGET_ROLE.get(target)
        if role is None:
            raise ValueError(
                f"target must be 'nucleus' or 'cilium'; got {target!r}"
            )
        return self._state.prediction_source_model_ids.get(role)

    def imported_prediction_source_for(
        self, target: str
    ) -> ImportedPredictionSource | None:
        """Return the ``ImportedPredictionSource`` behind the ``"nucleus"`` or
        ``"cilium"`` imported mask, or ``None``. Raises ``ValueError`` for unknown
        targets.
        """

        if target == "nucleus":
            return self._state.nucleus_imported_from_prediction_source
        if target == "cilium":
            return self._state.cilium_imported_from_prediction_source
        raise ValueError(
            f"target must be 'nucleus' or 'cilium'; got {target!r}"
        )

    def imported_prediction_source_matches_current_prediction(
        self, target: str
    ) -> bool:
        """Return ``True`` only when the target's stored imported source matches both
        the current raw prediction hash and model identity. Raises ``ValueError`` for
        unknown targets.
        """

        stored = self.imported_prediction_source_for(target)
        current = self._current_prediction_source(target)
        return stored is not None and stored == current

    # ----- Canonical cache-key compute ---------------------------

    @staticmethod
    def nucleus_filter_cache_key(
        predicted_mask: np.ndarray,
        pixel_size_um: float | None,
        nucleus_filter_params: Any,
    ) -> NucleusFilterCacheKey:
        """Build the six-element :data:`NucleusFilterCacheKey` from
        ``id(predicted_mask)``, ``pixel_size_um`` (µm/px or ``None``), and the four
        ``NucleusFilterParams`` attributes.
        """

        pixel_size = (
            None if pixel_size_um is None else float(pixel_size_um)
        )
        max_diameter = nucleus_filter_params.max_diameter_um
        return (
            id(predicted_mask),
            pixel_size,
            float(nucleus_filter_params.min_diameter_um),
            None if max_diameter is None else float(max_diameter),
            bool(nucleus_filter_params.recover_edge_truncated),
            float(nucleus_filter_params.min_visible_arc_angle_deg),
        )

    # ----- Inference completion writes ---------------------------

    def record_nucleus_inference(
        self,
        mask: np.ndarray | None,
        model_id: str | None,
        *,
        model_identity: ProducingModelIdentity | None = None,
        prediction_settings: Mapping[str, Any] | None = None,
    ) -> None:
        """Record the nucleus prediction, provenance and settings. Clear the filtered
        cache and keep imported masks. All-zero predictions retain provenance,
        whereas None removes the model and settings.
        """

        _validate_optional_array(mask, "mask")
        _validate_optional_str(model_id, "model_id")
        _validate_optional_model_identity(model_identity, "model_identity")
        new_model_ids, new_model_identities = self._model_provenance_after_inference(
            NUCLEUS_PREDICTED_COMPANION_ROLE, mask, model_id, model_identity
        )
        self._state = replace(
            self._state,
            predicted_nucleus_mask=mask,
            prediction_settings_by_type=self._settings_after_inference("nucleus", mask, prediction_settings),
            filtered_nucleus_prediction_mask=None,
            filtered_nucleus_prediction_key=None,
            prediction_source_model_ids=new_model_ids,
            prediction_source_model_identities=new_model_identities,
        )

    def record_cilium_inference(
        self,
        mask: np.ndarray | None,
        model_id: str | None,
        *,
        model_identity: ProducingModelIdentity | None = None,
        length_bounds: CiliumLengthBoundsReport | None = None,
        prediction_settings: Mapping[str, Any] | None = None,
    ) -> None:
        """Record the cilium prediction, provenance, settings and length bounds.
        Preserve imports and rerun policy. All-zero predictions retain provenance,
        whereas None removes the model and settings.
        """

        _validate_optional_array(mask, "mask")
        _validate_optional_str(model_id, "model_id")
        _validate_optional_model_identity(model_identity, "model_identity")
        new_model_ids, new_model_identities = self._model_provenance_after_inference(
            CILIUM_PREDICTED_COMPANION_ROLE, mask, model_id, model_identity
        )
        if length_bounds is not None and not isinstance(
            length_bounds, CiliumLengthBoundsReport
        ):
            raise TypeError("length_bounds must be a CiliumLengthBoundsReport or None")
        self._state = replace(
            self._state,
            predicted_cilium_mask=mask,
            prediction_settings_by_type=self._settings_after_inference("cilium", mask, prediction_settings),
            prediction_source_model_ids=new_model_ids,
            prediction_source_model_identities=new_model_identities,
            cilium_length_bounds=(
                None
                if length_bounds is None
                else CiliumLengthBoundsRecord(
                    report=length_bounds, edited_by_hand=False, objects=mask
                )
            ),
        )

    def _settings_after_inference(self, target, mask, settings):
        recorded = deepcopy(dict(self._state.prediction_settings_by_type))
        if mask is None or settings is None:
            recorded.pop(target, None)
        else:
            recorded[target] = deepcopy(dict(settings))
        return recorded

    def restore_prediction_settings(self, settings: Mapping[str, Mapping[str, Any]]) -> None:
        """Replace ``prediction_settings_by_type`` with a deep copy of ``settings``."""
        self._state = replace(
            self._state, prediction_settings_by_type=deepcopy(dict(settings)),
        )

    def _model_provenance_after_inference(
        self,
        role: str,
        mask: np.ndarray | None,
        model_id: str | None,
        model_identity: ProducingModelIdentity | None,
    ) -> tuple[dict[str, str | None], dict[str, ProducingModelIdentity]]:
        """Compute updated model ID and identity dicts for ``role``, removing ``role``
        from both when ``mask is None`` so packages never cite a model for a missing
        mask (all-zero masks keep their model).
        """

        model_ids = dict(self._state.prediction_source_model_ids)
        model_identities = dict(self._state.prediction_source_model_identities)
        if mask is None:
            model_ids.pop(role, None)
            model_identities.pop(role, None)
            return model_ids, model_identities
        model_ids[role] = model_id
        if model_identity is None:
            model_identities.pop(role, None)
        else:
            model_identities[role] = model_identity
        return model_ids, model_identities

    def record_filtered_nucleus(
        self,
        mask: np.ndarray | None,
        key: NucleusFilterCacheKey | None,
    ) -> None:
        """Replace the cached filtered nucleus mask and its
        :meth:`nucleus_filter_cache_key` pair (pass ``(None, None)`` to clear).
        """

        self._state = replace(
            self._state,
            filtered_nucleus_prediction_mask=mask,
            filtered_nucleus_prediction_key=key,
        )

    def record_nucleus_refilter_settings(self, parameters, mask, *, handmade=False) -> None:
        """Update ``parameters["nucleus_filter"]`` and recompute
        ``applied_prediction_settings`` for ``"nucleus"`` (preserving any existing
        ``handmade=True`` flag). No-op if no nucleus settings are recorded.
        """
        settings = deepcopy(dict(self._state.prediction_settings_by_type))
        previous = settings.get("nucleus")
        if previous is None:
            return
        previous["parameters"]["nucleus_filter"] = deepcopy(dict(parameters))
        settings["nucleus"] = applied_prediction_settings(
            previous, mask, handmade=bool(handmade or previous.get("handmade")),
        )
        self._state = replace(self._state, prediction_settings_by_type=settings)

    def record_nucleus_filter_provenance(
        self, records: Iterable[NucleusInstanceProvenance]
    ) -> None:
        """Replace per-nucleus arc-fit provenance tied to editable nucleus label IDs
        (pass ``()`` to clear). Validates entries before writing and raises
        ``TypeError`` on invalid inputs.
        """

        coerced = _coerce_provenance_tuple(records, "records")
        self._state = replace(
            self._state, nucleus_instance_provenance=coerced
        )

    def record_imported_pixels(
        self,
        target: str,
        mask: np.ndarray | None,
        *,
        source: ImportedPredictionSource | Mapping[str, object] | None | object = (
            _CURRENT_PREDICTION_SOURCE
        ),
    ) -> None:
        """Store the accepted mask by reference and preserve imported cilia on rerun. An
        all-zero mask remains stored without a source. Pass the original source or
        None on restore to avoid attributing older imports to the current prediction.
        """

        _validate_optional_array(mask, "mask")
        source_for_write = self._imported_source_for_write(
            target=target,
            mask=mask,
            source=source,
        )
        if target == "nucleus":
            self._state = replace(
                self._state,
                nucleus_imported_from_prediction_mask=mask,
                nucleus_imported_from_prediction_source=source_for_write,
            )
        elif target == "cilium":
            self._state = replace(
                self._state,
                cilium_imported_from_prediction_mask=mask,
                cilium_imported_from_prediction_source=source_for_write,
                cilium_imported_from_prediction_preserves_on_rerun=True,
            )
        else:
            raise ValueError(
                f"target must be 'nucleus' or 'cilium'; got {target!r}"
            )

    def record_mask_when_opened(self, target: str, mask: np.ndarray | None) -> None:
        """Keep the opening mask by reference, or None for an empty mask. Pass a copy if
        the original may change.
        """

        _validate_optional_array(mask, "mask")
        recorded = mask if _has_nonzero_mask(mask) else None
        if target == "nucleus":
            self._state = replace(self._state, nucleus_mask_when_opened=recorded)
        elif target == "cilium":
            self._state = replace(self._state, cilium_mask_when_opened=recorded)
        else:
            raise ValueError(
                f"target must be 'nucleus' or 'cilium'; got {target!r}"
            )

    def set_preserves_on_rerun(self, target: str, value: bool) -> None:
        """Set whether a cilium rerun preserves imported pixels. Other targets raise
        ValueError.
        """

        if target == "cilium":
            self._state = replace(
                self._state,
                cilium_imported_from_prediction_preserves_on_rerun=bool(value),
            )
            return
        if target == "nucleus":
            raise ValueError(
                "set_preserves_on_rerun is cilium-only; the nucleus "
                "import path has no preserves-on-rerun flag."
            )
        raise ValueError(
            f"target must be 'nucleus' or 'cilium'; got {target!r}"
        )

    # ----- Clear / reset ----------------------------------------

    def clear_target(self, target: str) -> None:
        """Clear raw, imported, opened, model-provenance, and settings fields for
        ``"nucleus"`` or ``"cilium"``, plus the filtered cache and arc-fit provenance
        for nuclei or length bounds (resetting preserves-on-rerun to ``True``) for
        cilia. Raises ``ValueError`` for unknown targets.
        """

        if target not in _VALID_TARGETS:
            raise ValueError(
                f"target must be 'nucleus' or 'cilium'; got {target!r}"
            )
        role = _TARGET_ROLE[target]
        new_model_ids = dict(self._state.prediction_source_model_ids)
        new_model_ids.pop(role, None)
        new_model_identities = dict(
            self._state.prediction_source_model_identities
        )
        new_model_identities.pop(role, None)
        settings = deepcopy(dict(self._state.prediction_settings_by_type))
        settings.pop(target, None)
        if target == "nucleus":
            self._state = replace(
                self._state,
                predicted_nucleus_mask=None,
                filtered_nucleus_prediction_mask=None,
                filtered_nucleus_prediction_key=None,
                nucleus_imported_from_prediction_mask=None,
                nucleus_imported_from_prediction_source=None,
                prediction_source_model_ids=new_model_ids,
                prediction_source_model_identities=new_model_identities,
                prediction_settings_by_type=settings,
                nucleus_instance_provenance=(),
                nucleus_mask_when_opened=None,
            )
        else:
            self._state = replace(
                self._state,
                predicted_cilium_mask=None,
                cilium_imported_from_prediction_mask=None,
                cilium_imported_from_prediction_source=None,
                cilium_imported_from_prediction_preserves_on_rerun=True,
                prediction_source_model_ids=new_model_ids,
                prediction_source_model_identities=new_model_identities,
                prediction_settings_by_type=settings,
                cilium_mask_when_opened=None,
                cilium_length_bounds=None,
            )

    def clear_all(self) -> None:
        """Empty every owned slot back to the registry's initial state."""

        self._state = _PredictionState()

    # ----- Package reopen ---------------------------------------

    def apply_package_reopen(self, package: Any) -> None:
        """Atomically replace all prediction fields from a reopened package, validating
        before writing (``TypeError`` on bad types).

        Keeps an imported source only when its imported mask is nonzero, sets
        ``cilium_length_bounds`` baseline ``objects`` to ``package.cilium_mask``, and
        resets the filtered nucleus cache, masks-when-opened, and prediction settings
        to empty.
        """

        predicted_nucleus = getattr(package, "predicted_nucleus_mask", None)
        nucleus_imported = getattr(
            package, "nucleus_imported_from_prediction_mask", None
        )
        predicted_cilium = getattr(package, "predicted_cilium_mask", None)
        cilium_imported = getattr(
            package, "cilium_imported_from_prediction_mask", None
        )
        _validate_optional_array(predicted_nucleus, "predicted_nucleus_mask")
        _validate_optional_array(
            nucleus_imported, "nucleus_imported_from_prediction_mask"
        )
        _validate_optional_array(predicted_cilium, "predicted_cilium_mask")
        _validate_optional_array(
            cilium_imported, "cilium_imported_from_prediction_mask"
        )

        model_ids_raw = getattr(package, "prediction_source_model_ids", None)
        if model_ids_raw is None:
            model_ids: dict[str, str | None] = {}
        else:
            model_ids = {}
            for raw_key, raw_value in dict(model_ids_raw).items():
                _validate_optional_str(
                    raw_value, f"prediction_source_model_ids[{raw_key!r}]"
                )
                model_ids[str(raw_key)] = (
                    None if raw_value is None else str(raw_value)
                )
        preserves = getattr(
            package, "cilium_imported_from_prediction_preserves_on_rerun", True
        )
        provenance_raw = getattr(package, "nucleus_instance_provenance", ()) or ()
        provenance = _coerce_provenance_tuple(
            provenance_raw, "package.nucleus_instance_provenance"
        )
        model_identities = _coerce_model_identity_mapping(
            getattr(package, "prediction_source_model_identities", None),
            "package.prediction_source_model_identities",
        )
        imported_sources = _coerce_imported_source_mapping(
            getattr(package, "imported_prediction_sources", None),
            "package.imported_prediction_sources",
        )
        nucleus_source = imported_sources.get(
            "nucleus_imported_from_prediction"
        )
        cilium_source = imported_sources.get(
            "cilium_imported_from_prediction"
        )
        length_bounds = _length_bounds_record(
            getattr(package, "cilium_length_bounds", None),
            getattr(package, "cilium_length_bounds_objects_edited_by_hand", None),
            getattr(package, "cilium_mask", None),
            "package",
        )
        self._state = _PredictionState(
            predicted_nucleus_mask=predicted_nucleus,
            filtered_nucleus_prediction_mask=None,
            filtered_nucleus_prediction_key=None,
            nucleus_imported_from_prediction_mask=nucleus_imported,
            nucleus_imported_from_prediction_source=(
                nucleus_source if _has_nonzero_mask(nucleus_imported) else None
            ),
            predicted_cilium_mask=predicted_cilium,
            cilium_imported_from_prediction_mask=cilium_imported,
            cilium_imported_from_prediction_source=(
                cilium_source if _has_nonzero_mask(cilium_imported) else None
            ),
            cilium_imported_from_prediction_preserves_on_rerun=bool(preserves),
            prediction_source_model_ids=model_ids,
            prediction_source_model_identities=model_identities,
            nucleus_instance_provenance=provenance,
            cilium_length_bounds=length_bounds,
        )

    # ----- Edit snapshot ----------------------------------------

    def record_session_snapshot(self) -> PredictionSessionSnapshotToken:
        """Capture edit-undo prediction state with shared mask arrays and copied model
        mappings and settings.
        """

        return PredictionSessionSnapshotToken(
            nucleus_imported_from_prediction_mask=(
                self._state.nucleus_imported_from_prediction_mask
            ),
            nucleus_imported_from_prediction_source=(
                self._state.nucleus_imported_from_prediction_source
            ),
            cilium_imported_from_prediction_mask=(
                self._state.cilium_imported_from_prediction_mask
            ),
            cilium_imported_from_prediction_source=(
                self._state.cilium_imported_from_prediction_source
            ),
            cilium_imported_from_prediction_preserves_on_rerun=(
                self._state.cilium_imported_from_prediction_preserves_on_rerun
            ),
            prediction_source_model_ids=dict(
                self._state.prediction_source_model_ids
            ),
            prediction_source_model_identities=dict(
                self._state.prediction_source_model_identities
            ),
            prediction_settings_by_type=deepcopy(dict(self._state.prediction_settings_by_type)),
            nucleus_instance_provenance=(
                self._state.nucleus_instance_provenance
            ),
        )

    def restore_session_snapshot(
        self, token: PredictionSessionSnapshotToken
    ) -> None:
        """Restore edit-undo prediction state from ``token`` and clear the filtered
        nucleus mask and cache key so a prior baseline cannot leak across undo.
        """

        self._state = replace(
            self._state,
            filtered_nucleus_prediction_mask=None,
            filtered_nucleus_prediction_key=None,
            nucleus_imported_from_prediction_mask=(
                token.nucleus_imported_from_prediction_mask
            ),
            nucleus_imported_from_prediction_source=(
                token.nucleus_imported_from_prediction_source
            ),
            cilium_imported_from_prediction_mask=(
                token.cilium_imported_from_prediction_mask
            ),
            cilium_imported_from_prediction_source=(
                token.cilium_imported_from_prediction_source
            ),
            cilium_imported_from_prediction_preserves_on_rerun=bool(
                token.cilium_imported_from_prediction_preserves_on_rerun
            ),
            prediction_source_model_ids=dict(
                token.prediction_source_model_ids
            ),
            prediction_source_model_identities=dict(
                token.prediction_source_model_identities
            ),
            prediction_settings_by_type=deepcopy(dict(token.prediction_settings_by_type)),
            nucleus_instance_provenance=tuple(
                token.nucleus_instance_provenance
            ),
        )

    # ----- Layer-removal snapshot -------------------------------

    def record_full_snapshot(
        self,
    ) -> PredictionFullSnapshotToken:
        """Capture every prediction field (including cached and opened masks,
        provenance, and length bounds) before layer removal.
        """

        return PredictionFullSnapshotToken(
            predicted_nucleus_mask=self._state.predicted_nucleus_mask,
            filtered_nucleus_prediction_mask=(
                self._state.filtered_nucleus_prediction_mask
            ),
            filtered_nucleus_prediction_key=(
                self._state.filtered_nucleus_prediction_key
            ),
            nucleus_imported_from_prediction_mask=(
                self._state.nucleus_imported_from_prediction_mask
            ),
            nucleus_imported_from_prediction_source=(
                self._state.nucleus_imported_from_prediction_source
            ),
            predicted_cilium_mask=self._state.predicted_cilium_mask,
            cilium_imported_from_prediction_mask=(
                self._state.cilium_imported_from_prediction_mask
            ),
            cilium_imported_from_prediction_source=(
                self._state.cilium_imported_from_prediction_source
            ),
            cilium_imported_from_prediction_preserves_on_rerun=(
                self._state.cilium_imported_from_prediction_preserves_on_rerun
            ),
            prediction_source_model_ids=dict(
                self._state.prediction_source_model_ids
            ),
            prediction_source_model_identities=dict(
                self._state.prediction_source_model_identities
            ),
            prediction_settings_by_type=deepcopy(dict(self._state.prediction_settings_by_type)),
            nucleus_instance_provenance=(
                self._state.nucleus_instance_provenance
            ),
            nucleus_mask_when_opened=self._state.nucleus_mask_when_opened,
            cilium_mask_when_opened=self._state.cilium_mask_when_opened,
            cilium_length_bounds=self._state.cilium_length_bounds,
        )

    def restore_full_snapshot(
        self, token: PredictionFullSnapshotToken
    ) -> None:
        """Restore every prediction field from ``token`` after undoing layer removal."""

        self._state = _PredictionState(
            predicted_nucleus_mask=token.predicted_nucleus_mask,
            filtered_nucleus_prediction_mask=(
                token.filtered_nucleus_prediction_mask
            ),
            filtered_nucleus_prediction_key=(
                token.filtered_nucleus_prediction_key
            ),
            nucleus_imported_from_prediction_mask=(
                token.nucleus_imported_from_prediction_mask
            ),
            nucleus_imported_from_prediction_source=(
                token.nucleus_imported_from_prediction_source
            ),
            predicted_cilium_mask=token.predicted_cilium_mask,
            cilium_imported_from_prediction_mask=(
                token.cilium_imported_from_prediction_mask
            ),
            cilium_imported_from_prediction_source=(
                token.cilium_imported_from_prediction_source
            ),
            cilium_imported_from_prediction_preserves_on_rerun=bool(
                token.cilium_imported_from_prediction_preserves_on_rerun
            ),
            prediction_source_model_ids=dict(
                token.prediction_source_model_ids
            ),
            prediction_source_model_identities=dict(
                token.prediction_source_model_identities
            ),
            prediction_settings_by_type=deepcopy(dict(token.prediction_settings_by_type)),
            nucleus_instance_provenance=tuple(
                token.nucleus_instance_provenance
            ),
            nucleus_mask_when_opened=token.nucleus_mask_when_opened,
            cilium_mask_when_opened=token.cilium_mask_when_opened,
            cilium_length_bounds=token.cilium_length_bounds,
        )

    # ----- Working-save serde -----------------------------------

    def serialize_for_save(self) -> dict[str, Any]:
        """Return a working-save dict with the five masks, serialized imported sources,
        preserves-on-rerun flag, model IDs and identities, deep-copied settings, and
        arc-fit provenance.

        Omits the ephemeral filter cache key, session-only masks-when-opened, and
        ``cilium_length_bounds`` (which callers pass separately to
        :meth:`hydrate_from_save`).
        """

        return {
            "predicted_nucleus_mask": self._state.predicted_nucleus_mask,
            "filtered_nucleus_prediction_mask": (
                self._state.filtered_nucleus_prediction_mask
            ),
            "nucleus_imported_from_prediction_mask": (
                self._state.nucleus_imported_from_prediction_mask
            ),
            "nucleus_imported_from_prediction_source": _imported_source_payload(
                self._state.nucleus_imported_from_prediction_source
            ),
            "predicted_cilium_mask": self._state.predicted_cilium_mask,
            "cilium_imported_from_prediction_mask": (
                self._state.cilium_imported_from_prediction_mask
            ),
            "cilium_imported_from_prediction_source": _imported_source_payload(
                self._state.cilium_imported_from_prediction_source
            ),
            "cilium_imported_from_prediction_preserves_on_rerun": (
                self._state.cilium_imported_from_prediction_preserves_on_rerun
            ),
            "prediction_source_model_ids": dict(
                self._state.prediction_source_model_ids
            ),
            "prediction_settings_by_type": deepcopy(dict(self._state.prediction_settings_by_type)),
            "prediction_source_model_identities": _model_identity_payloads(
                self._state.prediction_source_model_identities
            ),
            "nucleus_instance_provenance": (
                self._state.nucleus_instance_provenance
            ),
        }

    def hydrate_from_save(self, data: Mapping[str, Any]) -> None:
        """Restore saved predictions and reset the filter cache and opening masks. A
        nonempty import without a source key inherits the saved prediction and model
        identity. Other missing keys reset to their defaults.
        """

        preserves = data.get(
            "cilium_imported_from_prediction_preserves_on_rerun", True
        )
        model_ids_raw = data.get("prediction_source_model_ids") or {}
        model_ids: dict[str, str | None] = {
            str(key): (None if value is None else str(value))
            for key, value in dict(model_ids_raw).items()
        }
        model_identities = _coerce_model_identity_mapping(
            data.get("prediction_source_model_identities") or {},
            "prediction_source_model_identities",
        )
        provenance_raw = data.get("nucleus_instance_provenance", ()) or ()
        provenance = _coerce_provenance_tuple(
            provenance_raw, "nucleus_instance_provenance"
        )
        predicted_nucleus = data.get("predicted_nucleus_mask")
        nucleus_imported = data.get("nucleus_imported_from_prediction_mask")
        predicted_cilium = data.get("predicted_cilium_mask")
        cilium_imported = data.get("cilium_imported_from_prediction_mask")
        has_nucleus_source_payload = (
            "nucleus_imported_from_prediction_source" in data
        )
        nucleus_source = _coerce_imported_prediction_source(
            data.get("nucleus_imported_from_prediction_source"),
            "nucleus_imported_from_prediction_source",
        )
        if (
            not has_nucleus_source_payload
            and nucleus_source is None
            and _has_nonzero_mask(nucleus_imported)
        ):
            nucleus_source = _source_for_prediction(
                predicted_nucleus,
                model_identities.get(NUCLEUS_PREDICTED_COMPANION_ROLE),
            )
        has_cilium_source_payload = (
            "cilium_imported_from_prediction_source" in data
        )
        cilium_source = _coerce_imported_prediction_source(
            data.get("cilium_imported_from_prediction_source"),
            "cilium_imported_from_prediction_source",
        )
        if (
            not has_cilium_source_payload
            and cilium_source is None
            and _has_nonzero_mask(cilium_imported)
        ):
            cilium_source = _source_for_prediction(
                predicted_cilium,
                model_identities.get(CILIUM_PREDICTED_COMPANION_ROLE),
            )
        self._state = _PredictionState(
            predicted_nucleus_mask=predicted_nucleus,
            filtered_nucleus_prediction_mask=data.get(
                "filtered_nucleus_prediction_mask"
            ),
            filtered_nucleus_prediction_key=None,
            nucleus_imported_from_prediction_mask=nucleus_imported,
            nucleus_imported_from_prediction_source=nucleus_source,
            predicted_cilium_mask=predicted_cilium,
            cilium_imported_from_prediction_mask=cilium_imported,
            cilium_imported_from_prediction_source=cilium_source,
            cilium_imported_from_prediction_preserves_on_rerun=bool(preserves),
            prediction_source_model_ids=model_ids,
            prediction_source_model_identities=model_identities,
            prediction_settings_by_type=deepcopy(dict(data.get("prediction_settings_by_type") or {})),
            nucleus_instance_provenance=provenance,
            cilium_length_bounds=_length_bounds_record(
                data.get("cilium_length_bounds"),
                data.get("cilium_length_bounds_objects_edited_by_hand"),
                data.get("cilium_mask"),
                "working save",
            ),
        )

    def _current_prediction_source(
        self, target: str
    ) -> ImportedPredictionSource | None:
        if target == "nucleus":
            return _source_for_prediction(
                self._state.predicted_nucleus_mask,
                self._state.prediction_source_model_identities.get(
                    NUCLEUS_PREDICTED_COMPANION_ROLE
                ),
            )
        if target == "cilium":
            return _source_for_prediction(
                self._state.predicted_cilium_mask,
                self._state.prediction_source_model_identities.get(
                    CILIUM_PREDICTED_COMPANION_ROLE
                ),
            )
        raise ValueError(
            f"target must be 'nucleus' or 'cilium'; got {target!r}"
        )

    def _imported_source_for_write(
        self,
        *,
        target: str,
        mask: np.ndarray | None,
        source: ImportedPredictionSource | Mapping[str, object] | None | object,
    ) -> ImportedPredictionSource | None:
        if not _has_nonzero_mask(mask):
            return None
        if source is _CURRENT_PREDICTION_SOURCE:
            return self._current_prediction_source(target)
        return _coerce_imported_prediction_source(source, "source")


def _length_bounds_record(
    report: object, edited_by_hand: object, objects: object, source: str
) -> CiliumLengthBoundsRecord | None:
    """Build a ``CiliumLengthBoundsRecord`` from saved report, boolean edited flag, and
    baseline ``cilium_mask`` (or ``None`` if ``report is None``). Raises
    ``TypeError`` on invalid types.
    """

    if report is None:
        return None
    if not isinstance(report, CiliumLengthBoundsReport):
        raise TypeError(f"{source}.cilium_length_bounds must be a CiliumLengthBoundsReport")
    if not isinstance(edited_by_hand, bool):
        raise TypeError(
            f"{source}.cilium_length_bounds_objects_edited_by_hand must be a bool "
            "beside a length-bound record"
        )
    _validate_optional_array(objects, f"{source}.cilium_mask")
    return CiliumLengthBoundsRecord(
        report=report, edited_by_hand=edited_by_hand, objects=objects
    )


def _same_objects(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    """Return whether two cilium label arrays partition the exact same foreground pixels
    into the same objects regardless of label numbering (``None`` and all-zero arrays
    are equivalent).
    """

    left_labels = None if left is None else np.asarray(left)
    right_labels = None if right is None else np.asarray(right)
    if left_labels is None or not np.any(left_labels):
        return right_labels is None or not np.any(right_labels)
    if right_labels is None or left_labels.shape != right_labels.shape:
        return False
    if not np.array_equal(left_labels > 0, right_labels > 0):
        return False
    foreground = left_labels > 0
    pairs = np.unique(
        np.stack([left_labels[foreground], right_labels[foreground]]), axis=1
    )
    return (
        pairs.shape[1]
        == np.unique(left_labels[foreground]).size
        == np.unique(right_labels[foreground]).size
    )


def _validate_optional_array(value: object, name: str) -> None:
    if value is None or isinstance(value, np.ndarray):
        return
    raise TypeError(
        f"{name} must be numpy.ndarray | None; got {type(value).__name__}"
    )


def _validate_optional_str(value: object, name: str) -> None:
    if value is None or isinstance(value, str):
        return
    raise TypeError(
        f"{name} must be str | None; got {type(value).__name__}"
    )


def _validate_optional_model_identity(value: object, name: str) -> None:
    if value is None or isinstance(value, ProducingModelIdentity):
        return
    raise TypeError(
        f"{name} must be ProducingModelIdentity | None; got {type(value).__name__}"
    )


def _coerce_model_identity_mapping(
    value: object,
    name: str,
) -> dict[str, ProducingModelIdentity]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    identities: dict[str, ProducingModelIdentity] = {}
    for role, identity in dict(value).items():
        if isinstance(identity, ProducingModelIdentity):
            identities[str(role)] = identity
        elif isinstance(identity, Mapping):
            identities[str(role)] = ProducingModelIdentity.from_dict(identity)
        else:
            raise TypeError(
                f"{name}[{role!r}] must be ProducingModelIdentity or mapping, "
                f"got {type(identity).__name__}"
            )
    return identities


def _model_identity_payloads(
    identities: Mapping[str, ProducingModelIdentity],
) -> dict[str, dict[str, object]]:
    return {
        str(role): identity.to_dict()
        for role, identity in dict(identities).items()
    }


def _source_for_prediction(
    prediction: object,
    identity: ProducingModelIdentity | None,
) -> ImportedPredictionSource | None:
    if prediction is None or identity is None:
        return None
    _validate_optional_array(prediction, "prediction")
    return ImportedPredictionSource(
        raw_prediction_sha256=hash_sample_array(np.asarray(prediction)),
        model_identity=identity,
    )


def _has_nonzero_mask(mask: object) -> bool:
    if mask is None:
        return False
    _validate_optional_array(mask, "mask")
    return bool(np.any(np.asarray(mask) != 0))


def _imported_source_payload(
    source: ImportedPredictionSource | None,
) -> dict[str, object] | None:
    return None if source is None else source.to_dict()


def _coerce_imported_prediction_source(
    value: object,
    name: str,
) -> ImportedPredictionSource | None:
    if value is None:
        return None
    if isinstance(value, ImportedPredictionSource):
        return value
    if isinstance(value, Mapping):
        return ImportedPredictionSource.from_dict(value)
    raise TypeError(
        f"{name} must be ImportedPredictionSource or mapping, "
        f"got {type(value).__name__}"
    )


def _coerce_imported_source_mapping(
    value: object,
    name: str,
) -> dict[str, ImportedPredictionSource]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    sources: dict[str, ImportedPredictionSource] = {}
    for role, source in dict(value).items():
        coerced = _coerce_imported_prediction_source(
            source,
            f"{name}[{role!r}]",
        )
        if coerced is not None:
            sources[str(role)] = coerced
    return sources


def _coerce_provenance_tuple(
    value: object, name: str
) -> tuple[NucleusInstanceProvenance, ...]:
    if value is None:
        return ()
    try:
        items = tuple(value)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an iterable of NucleusInstanceProvenance; "
            f"got {type(value).__name__}"
        ) from exc
    for index, item in enumerate(items):
        if not isinstance(item, NucleusInstanceProvenance):
            raise TypeError(
                f"{name}[{index}] must be NucleusInstanceProvenance; got "
                f"{type(item).__name__}"
            )
    return items


__all__ = (
    "CILIUM_PREDICTED_COMPANION_ROLE",
    "CiliumPredictionView",
    "NUCLEUS_PREDICTED_COMPANION_ROLE",
    "NucleusFilterCacheKey",
    "NucleusPredictionView",
    "PredictionFullSnapshotToken",
    "PredictionRegistry",
    "PredictionSessionSnapshotToken",
)
