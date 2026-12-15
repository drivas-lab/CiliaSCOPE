"""Filter thresholds and inference scale survive pixel edits and layer removal. Restore
them separately from a filter snapshot or working save.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from ciliascope.contracts.cilium_detection_bounds import (
    MAXIMUM_CILIUM_LENGTH_UM,
    MINIMUM_CILIUM_LENGTH_UM,
    CiliumLengthBounds,
)
from ciliascope.inference.postprocess.nucleus_postprocess import (
    DEFAULT_MIN_NUCLEUS_DIAMETER_UM,
    DEFAULT_MIN_VISIBLE_ARC_ANGLE_DEG,
    DEFAULT_NUCLEUS_AUTO_DIAMETER,
    DEFAULT_NUCLEUS_DIAMETER_UM,
    DEFAULT_RECOVER_EDGE_TRUNCATED,
)
from ciliascope.preferences.preferences_model import CILIUM_FILTER_LENGTH_DECIMALS

if TYPE_CHECKING:
    from ciliascope.preferences.preferences_model import UserPreferences


class _MissingType:
    """Sentinel distinguishing omitted update arguments from explicit ``None``, which
    clears cilium thresholds or removes the nucleus maximum diameter bound.
    """

    _instance: "_MissingType | None" = None

    def __new__(cls) -> "_MissingType":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "_MISSING"

    def __bool__(self) -> bool:
        return False


_MISSING: Final[_MissingType] = _MissingType()


@dataclass(frozen=True)
class NucleusFilterParams:
    """Frozen nucleus filter settings: equivalent-circular diameter bounds in µm
    (``max_diameter_um=None`` for unbounded), edge-truncated recovery flag, and
    minimum visible-arc angle in degrees.
    """

    min_diameter_um: float = DEFAULT_MIN_NUCLEUS_DIAMETER_UM
    max_diameter_um: float | None = None
    recover_edge_truncated: bool = DEFAULT_RECOVER_EDGE_TRUNCATED
    min_visible_arc_angle_deg: float = DEFAULT_MIN_VISIBLE_ARC_ANGLE_DEG


@dataclass(frozen=True)
class NucleusInferenceParams:
    """Frozen nucleus inference scale: ``diameter_um`` hint in µm and ``auto_diameter``
    flag to segment at native resolution ignoring the hint.
    """

    diameter_um: float = DEFAULT_NUCLEUS_DIAMETER_UM
    auto_diameter: bool = DEFAULT_NUCLEUS_AUTO_DIAMETER


@dataclass(frozen=True)
class CiliumFilterParams:
    """Frozen cilium filter thresholds (``min_major_diameter_um`` in µm,
    ``min_aspect_ratio``, ``min_object_area_um2`` in µm², ``min_mean_intensity``, and
    centerline length bounds in µm). ``None`` means unset or cleared.
    """

    min_major_diameter_um: float | None = None
    min_aspect_ratio: float | None = None
    min_object_area_um2: float | None = None
    min_mean_intensity: float | None = None
    min_cilium_length_um: float | None = None
    max_cilium_length_um: float | None = None

    def length_bounds(self) -> CiliumLengthBounds:
        """Resolve ``CiliumLengthBounds`` in µm, substituting
        ``MINIMUM_CILIUM_LENGTH_UM`` or ``MAXIMUM_CILIUM_LENGTH_UM`` for unset
        limits. Raises ``ValueError`` on nonfinite limits, negative minimum, or ``max
        <= min``.
        """

        return CiliumLengthBounds(
            minimum_length_um=(
                MINIMUM_CILIUM_LENGTH_UM
                if self.min_cilium_length_um is None
                else float(self.min_cilium_length_um)
            ),
            maximum_length_um=(
                MAXIMUM_CILIUM_LENGTH_UM
                if self.max_cilium_length_um is None
                else float(self.max_cilium_length_um)
            ),
        )


@dataclass(frozen=True)
class FilterParamSnapshotToken:
    """Frozen snapshot of ``nucleus_filter``, ``nucleus_inference``, and
    ``cilium_filter``.
    """

    nucleus_filter: NucleusFilterParams
    nucleus_inference: NucleusInferenceParams
    cilium_filter: CiliumFilterParams


@dataclass
class FilterParamRegistry:
    """Owns the frozen ``nucleus_filter``, ``nucleus_inference``, and ``cilium_filter``
    parameter groups. Mutate through its methods only.
    """

    _nucleus_filter: NucleusFilterParams = field(
        default_factory=NucleusFilterParams
    )
    _nucleus_inference: NucleusInferenceParams = field(
        default_factory=NucleusInferenceParams
    )
    _cilium_filter: CiliumFilterParams = field(
        default_factory=CiliumFilterParams
    )

    # ----- Read accessors ----------------------------------------

    @property
    def nucleus_filter(self) -> NucleusFilterParams:
        """Current nucleus filter settings."""
        return self._nucleus_filter

    @property
    def nucleus_inference(self) -> NucleusInferenceParams:
        """Current nucleus inference settings."""
        return self._nucleus_inference

    @property
    def cilium_filter(self) -> CiliumFilterParams:
        """Current cilium filter settings."""
        return self._cilium_filter

    # ----- Hydrate from preferences ------------------------------

    def hydrate_from_preferences(
        self, prefs: "UserPreferences"
    ) -> None:
        """Apply non-``None`` nucleus inference, nucleus diameter filter, and preferred
        cilium-profile threshold overrides from ``prefs``, preserving unset fields.
        """

        diameter = prefs.nucleus_inference_diameter_um
        auto = prefs.nucleus_inference_auto_diameter
        self._nucleus_inference = NucleusInferenceParams(
            diameter_um=(
                float(diameter)
                if diameter is not None
                else self._nucleus_inference.diameter_um
            ),
            auto_diameter=(
                bool(auto)
                if auto is not None
                else self._nucleus_inference.auto_diameter
            ),
        )
        if (
            prefs.nucleus_filter_min_diameter_um is not None
            or prefs.nucleus_filter_max_diameter_um is not None
        ):
            self.update_nucleus_filter(
                min_diameter_um=(
                    float(prefs.nucleus_filter_min_diameter_um)
                    if prefs.nucleus_filter_min_diameter_um is not None
                    else self._nucleus_filter.min_diameter_um
                ),
                max_diameter_um=(
                    float(prefs.nucleus_filter_max_diameter_um)
                    if prefs.nucleus_filter_max_diameter_um is not None
                    else self._nucleus_filter.max_diameter_um
                ),
            )
        # Once the model is known, its defaults and then its saved thresholds
        # take precedence over these initial values.
        saved = prefs.cilium_filter_thresholds_for(prefs.cilium_profile_id).set_values()
        if saved:
            self.update_cilium_filter(**saved)

    # ----- Profile-side cilium defaults --------------------------

    def apply_profile_cilium_defaults(
        self,
        *,
        min_major_diameter_um: float,
        min_aspect_ratio: float,
        min_object_area_um2: float,
        min_mean_intensity: float,
        min_cilium_length_um: float = MINIMUM_CILIUM_LENGTH_UM,
        max_cilium_length_um: float = MAXIMUM_CILIUM_LENGTH_UM,
    ) -> None:
        """Replace all six cilium filter settings (overwriting manual edits). Length
        bounds default to ``MINIMUM_CILIUM_LENGTH_UM``–``MAXIMUM_CILIUM_LENGTH_UM``
        (0–10 µm) because model profiles supply no length interval.
        """

        self._cilium_filter = CiliumFilterParams(
            min_major_diameter_um=float(min_major_diameter_um),
            min_aspect_ratio=float(min_aspect_ratio),
            min_object_area_um2=float(min_object_area_um2),
            min_mean_intensity=float(min_mean_intensity),
            min_cilium_length_um=float(min_cilium_length_um),
            max_cilium_length_um=float(max_cilium_length_um),
        )

    def clear_cilium_model_thresholds(self) -> None:
        """Clear four model thresholds while preserving both length bounds.

        Use when a profile is missing or its thresholds cannot be read.
        """

        self._cilium_filter = replace(
            self._cilium_filter,
            min_major_diameter_um=None,
            min_aspect_ratio=None,
            min_object_area_um2=None,
            min_mean_intensity=None,
        )

    # ----- User-edit partial updates ----------------------------

    def update_nucleus_filter(
        self,
        *,
        min_diameter_um: float | _MissingType = _MISSING,
        max_diameter_um: float | None | _MissingType = _MISSING,
        recover_edge_truncated: bool | _MissingType = _MISSING,
        min_visible_arc_angle_deg: float | _MissingType = _MISSING,
    ) -> None:
        """Update supplied nucleus thresholds in µm and degrees. Set max_diameter_um to
        None to remove the upper bound.
        """

        changes: dict[str, Any] = {}
        if not isinstance(min_diameter_um, _MissingType):
            changes["min_diameter_um"] = float(min_diameter_um)
        if not isinstance(max_diameter_um, _MissingType):
            changes["max_diameter_um"] = (
                None
                if max_diameter_um is None
                else float(max_diameter_um)
            )
        if not isinstance(recover_edge_truncated, _MissingType):
            changes["recover_edge_truncated"] = bool(recover_edge_truncated)
        if not isinstance(min_visible_arc_angle_deg, _MissingType):
            changes["min_visible_arc_angle_deg"] = float(
                min_visible_arc_angle_deg
            )
        if changes:
            self._nucleus_filter = replace(self._nucleus_filter, **changes)

    def update_nucleus_inference(
        self,
        *,
        diameter_um: float | _MissingType = _MISSING,
        auto_diameter: bool | _MissingType = _MISSING,
    ) -> None:
        """Update only the supplied nucleus inference scale fields (``diameter_um`` in
        µm, ``auto_diameter``).
        """

        changes: dict[str, Any] = {}
        if not isinstance(diameter_um, _MissingType):
            changes["diameter_um"] = float(diameter_um)
        if not isinstance(auto_diameter, _MissingType):
            changes["auto_diameter"] = bool(auto_diameter)
        if changes:
            self._nucleus_inference = replace(
                self._nucleus_inference, **changes
            )

    def update_cilium_filter(
        self,
        *,
        min_major_diameter_um: float | None | _MissingType = _MISSING,
        min_aspect_ratio: float | None | _MissingType = _MISSING,
        min_object_area_um2: float | None | _MissingType = _MISSING,
        min_mean_intensity: float | None | _MissingType = _MISSING,
        min_cilium_length_um: float | None | _MissingType = _MISSING,
        max_cilium_length_um: float | None | _MissingType = _MISSING,
    ) -> None:
        """Update only the supplied cilium filter thresholds (units in µm and µm²).
        Explicit ``None`` clears a threshold while omitting it preserves the existing
        value.
        """

        changes: dict[str, Any] = {}
        for name, value in (
            ("min_cilium_length_um", min_cilium_length_um),
            ("max_cilium_length_um", max_cilium_length_um),
        ):
            if not isinstance(value, _MissingType):
                changes[name] = None if value is None else float(value)
        if not isinstance(min_major_diameter_um, _MissingType):
            changes["min_major_diameter_um"] = (
                None
                if min_major_diameter_um is None
                else float(min_major_diameter_um)
            )
        if not isinstance(min_aspect_ratio, _MissingType):
            changes["min_aspect_ratio"] = (
                None
                if min_aspect_ratio is None
                else float(min_aspect_ratio)
            )
        if not isinstance(min_object_area_um2, _MissingType):
            changes["min_object_area_um2"] = (
                None
                if min_object_area_um2 is None
                else float(min_object_area_um2)
            )
        if not isinstance(min_mean_intensity, _MissingType):
            changes["min_mean_intensity"] = (
                None
                if min_mean_intensity is None
                else float(min_mean_intensity)
            )
        if changes:
            self._cilium_filter = replace(self._cilium_filter, **changes)

    # ----- Snapshot / serde -------------------------------------

    def record_snapshot(self) -> FilterParamSnapshotToken:
        """Capture all three frozen parameter groups for restoration."""
        return FilterParamSnapshotToken(
            nucleus_filter=self._nucleus_filter,
            nucleus_inference=self._nucleus_inference,
            cilium_filter=self._cilium_filter,
        )

    def restore_snapshot(self, token: FilterParamSnapshotToken) -> None:
        """Replace all three parameter groups from ``token``."""
        self._nucleus_filter = token.nucleus_filter
        self._nucleus_inference = token.nucleus_inference
        self._cilium_filter = token.cilium_filter

    def serialize_for_save(self) -> dict[str, dict[str, Any]]:
        """Return ``{"cilium_filter_state": ..., "nucleus_filter_state": ...}``
        containing all six cilium thresholds, four nucleus filter fields,
        ``inference_diameter_um``, and ``inference_auto_diameter``.
        """

        return {
            "cilium_filter_state": {
                "min_major_diameter_um": self._cilium_filter.min_major_diameter_um,
                "min_aspect_ratio": self._cilium_filter.min_aspect_ratio,
                "min_object_area_um2": self._cilium_filter.min_object_area_um2,
                "min_mean_intensity": self._cilium_filter.min_mean_intensity,
                "min_cilium_length_um": self._cilium_filter.min_cilium_length_um,
                "max_cilium_length_um": self._cilium_filter.max_cilium_length_um,
            },
            "nucleus_filter_state": {
                "min_diameter_um": self._nucleus_filter.min_diameter_um,
                "max_diameter_um": self._nucleus_filter.max_diameter_um,
                "recover_edge_truncated": self._nucleus_filter.recover_edge_truncated,
                "min_visible_arc_angle_deg": self._nucleus_filter.min_visible_arc_angle_deg,
                "inference_diameter_um": self._nucleus_inference.diameter_um,
                "inference_auto_diameter": self._nucleus_inference.auto_diameter,
            },
        }

    def hydrate_from_save(
        self,
        *,
        cilium_filter_state: Mapping[str, Any] | None,
        nucleus_filter_state: Mapping[str, Any] | None,
    ) -> None:
        """Apply saved ``cilium_filter_state`` and ``nucleus_filter_state`` mappings,
        preserving current values for absent keys or ``None`` mappings, ignoring
        unknown keys, and rounding supplied cilium length bounds to 0.01 µm.
        """

        if cilium_filter_state:
            self.update_cilium_filter(
                min_major_diameter_um=_coerce_or_missing(
                    cilium_filter_state, "min_major_diameter_um"
                ),
                min_aspect_ratio=_coerce_or_missing(
                    cilium_filter_state, "min_aspect_ratio"
                ),
                min_object_area_um2=_coerce_or_missing(
                    cilium_filter_state, "min_object_area_um2"
                ),
                min_mean_intensity=_coerce_or_missing(
                    cilium_filter_state, "min_mean_intensity"
                ),
                min_cilium_length_um=_length_or_missing(
                    cilium_filter_state, "min_cilium_length_um"
                ),
                max_cilium_length_um=_length_or_missing(
                    cilium_filter_state, "max_cilium_length_um"
                ),
            )
        if nucleus_filter_state:
            self.update_nucleus_filter(
                min_diameter_um=_coerce_or_missing(
                    nucleus_filter_state, "min_diameter_um"
                ),
                max_diameter_um=_coerce_or_missing(
                    nucleus_filter_state, "max_diameter_um"
                ),
                recover_edge_truncated=_coerce_or_missing(
                    nucleus_filter_state, "recover_edge_truncated"
                ),
                min_visible_arc_angle_deg=_coerce_or_missing(
                    nucleus_filter_state, "min_visible_arc_angle_deg"
                ),
            )
            self.update_nucleus_inference(
                diameter_um=_coerce_or_missing(
                    nucleus_filter_state, "inference_diameter_um"
                ),
                auto_diameter=_coerce_or_missing(
                    nucleus_filter_state, "inference_auto_diameter"
                ),
            )

    def clear(self) -> None:
        """Reset every owned slot back to its dataclass default."""

        self._nucleus_filter = NucleusFilterParams()
        self._nucleus_inference = NucleusInferenceParams()
        self._cilium_filter = CiliumFilterParams()


def _length_or_missing(
    mapping: Mapping[str, Any], key: str
) -> float | None | _MissingType:
    """Round full-precision saved lengths to the hundredth of a µm used for prediction."""

    value = _coerce_or_missing(mapping, key)
    if isinstance(value, _MissingType) or value is None:
        return value
    return round(float(value), CILIUM_FILTER_LENGTH_DECIMALS)


def _coerce_or_missing(
    mapping: Mapping[str, Any], key: str
) -> Any | _MissingType:
    if key not in mapping:
        return _MISSING
    return mapping[key]


__all__ = (
    "CiliumFilterParams",
    "FilterParamRegistry",
    "FilterParamSnapshotToken",
    "NucleusFilterParams",
    "NucleusInferenceParams",
)
