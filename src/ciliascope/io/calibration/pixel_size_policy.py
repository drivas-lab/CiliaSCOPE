"""Keep full-precision calibration (µm/px) and its source. Unresolved conflicts and
implausible manual entries block export.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from ciliascope.contracts.provenance import (
    PixelSizeSource,
    validate_pixel_size_source,
)
from ciliascope.io.calibration.pixel_size_calibration import PixelSizeProbeResult
from ciliascope.io.calibration.pixel_size_resolution import (
    PixelSizeResolution,
    pixel_size_relative_drift,
    resolve_pixel_size_agreement,
)
from ciliascope.io.calibration.source_encoding_precision import SourceEncodingPrecision
from ciliascope.io.source.channel_conventions import filename_stem
from ciliascope.knowledge.registry import load_pixel_size_catalog

# ----- Catalog -----------------------------------------------------------


def _load_catalog_yaml() -> tuple[tuple[float, ...], dict[float, str]]:
    """Load ``PIXEL_SIZE_CATALOG_UM`` and per-value tooltips from the knowledge pack
    once at import.
    """

    entries = load_pixel_size_catalog()
    values: list[float] = []
    tooltips: dict[float, str] = {}
    for entry in entries:
        value = entry.pixel_size_um
        values.append(value)
        tooltips[value] = entry.tooltip
    return tuple(values), tooltips


# Typical pixel sizes for the cilium-imaging setups most likely to
# produce a sample without recorded pixel-size metadata. Three are the
# Nyquist sampling pixel size ``λ / (4·NA·M_extra)`` of a representative
# objective family at 488 nm; the fourth is the camera-limited pixel
# size of a 10x survey scan. The values are physics, not lab inventory,
# and none is derived from any image: the catalog is a list a person
# picks from, never a default, and a typed value outside it is accepted
# all the same. The full per-value derivation lives in the tracked YAML
# under ``ciliascope/knowledge/data/pixel_size_catalog.yaml``.
PIXEL_SIZE_CATALOG_UM, PIXEL_SIZE_CATALOG_TOOLTIPS = _load_catalog_yaml()


def pixel_size_catalog() -> tuple[float, ...]:
    """Return ``PIXEL_SIZE_CATALOG_UM`` (µm/px) in catalog order."""

    return PIXEL_SIZE_CATALOG_UM


def pixel_size_catalog_value_text(value_um: float) -> str:
    """Format a catalog pixel size (µm/px) to two decimals when exact, else six
    significant digits.
    """

    value = float(value_um)
    two_decimals = f"{value:.2f}"
    if float(two_decimals) == value:
        return two_decimals
    return f"{value:.6g}"


def suggestion_match(
    value_um: float,
    catalog: tuple[float, ...] = PIXEL_SIZE_CATALOG_UM,
    *,
    tolerance_um: float = 1e-9,
) -> float | None:
    """Return the closest entry in ``catalog`` within ``tolerance_um`` (default ``1e-9``
    µm/px, first wins ties), or ``None``.
    """

    if value_um is None:
        return None
    best: float | None = None
    best_gap: float | None = None
    for entry in catalog:
        gap = abs(float(value_um) - entry)
        if gap > tolerance_um:
            continue
        if best is None or (best_gap is not None and gap < best_gap):
            best = entry
            best_gap = gap
    return best


# ----- Lifecycle state machine ------------------------------------------


PixelSizeVerdict = Literal[
    "agreement",
    "drift_warning",
    "conflict",
    "unresolved",
    "no_value",
]
"""High-level lifecycle verdict for the loader's pixel-size state.

* ``agreement`` -- the dispatcher returned an ``agreement`` probe
  result; the resolved value is held.
* ``drift_warning`` -- the dispatcher returned a ``warning`` probe
  result; the resolved value is held and the drift is shown to the
  user.
* ``conflict`` -- the dispatcher raised a conflict and the user has
  not picked one of the disagreeing probes yet.
* ``unresolved`` -- a conflict was surfaced but the user neither
  picked nor cleared; export is gated.
* ``no_value`` -- no probe returned a calibration and the user has
  not typed one; the catalog suggestions are offered.
"""


@dataclass(frozen=True)
class InvalidPixelSizeStateError(Exception):
    """Raised by :meth:`PixelSizeState.validate` on broken state invariants or by
    :func:`resolve_pixel_size_disagreement` when a disagreement has no
    ``present_dialog`` renderer.
    """

    message: str

    def __str__(self) -> str:  # pragma: no cover -- inherited str
        return self.message


@dataclass(frozen=True)
class PixelSizeState:
    """Frozen lifecycle state for a loaded sample's pixel size (µm/px), provenance,
    encoding precision, overrides, and conflict/plausibility gates.

    Stores ``loaded_source_precision`` explicitly because precision depends on
    on-disk encoding rather than source name alone.
    """

    loaded_exact_um: float | None = None
    loaded_source: PixelSizeSource | None = None
    loaded_source_precision: SourceEncodingPrecision | None = None
    user_edited_um: float | None = None
    suggestion_applied_um: float | None = None
    conflict_unresolved: bool = False
    plausibility_unresolved: bool = False
    plausibility_message: str | None = None
    plausibility_correction_um: float | None = None
    verdict: PixelSizeVerdict = "no_value"

    def current_exact_um(self) -> float | None:
        """Return authoritative full-precision µm/px with precedence: ``user_edited_um``
        > ``suggestion_applied_um`` > ``loaded_exact_um`` > ``None``.
        """

        if self.user_edited_um is not None:
            return self.user_edited_um
        if self.suggestion_applied_um is not None:
            return self.suggestion_applied_um
        return self.loaded_exact_um

    def current_source(self) -> PixelSizeSource | None:
        """Return authoritative ``PixelSizeSource`` (``"user_supplied"`` for typed or
        catalog-picked values, else ``loaded_source`` or ``None``).
        """

        if self.user_edited_um is not None:
            return "user_supplied"
        if self.suggestion_applied_um is not None:
            return "user_supplied"
        return self.loaded_source

    def current_source_label(self) -> str:
        """Return UI category key: ``"user"`` (edited/suggested), ``"warning"`` (no
        value/source), ``"tiff"`` (OME/baseline TIFF), or literal ``loaded_source``.
        """

        if (
            self.user_edited_um is not None
            or self.suggestion_applied_um is not None
        ):
            return "user"
        if self.loaded_exact_um is None or self.loaded_source is None:
            return "warning"
        if self.loaded_source in (
            "tiff_metadata_ome",
            "tiff_metadata_ome_pitch_corrected",
            "tiff_metadata_baseline",
        ):
            return "tiff"
        return self.loaded_source

    def apply_loaded(
        self,
        *,
        pixel_size_um: float | None,
        source: PixelSizeSource | None,
        precision: SourceEncodingPrecision | None = None,
        verdict: PixelSizeVerdict = "agreement",
    ) -> PixelSizeState:
        """Return a new state seeded from the dispatcher's result, clearing prior edits,
        suggestions, and conflict/plausibility flags.

        Validates ``source`` via ``validate_pixel_size_source`` (raising
        ``ValueError`` on out-of-vocabulary sources). Accepts ``None`` for
        ``no_value`` and ``conflict``.
        """

        validate_pixel_size_source(source)
        return PixelSizeState(
            loaded_exact_um=pixel_size_um,
            loaded_source=source,
            loaded_source_precision=precision,
            user_edited_um=None,
            suggestion_applied_um=None,
            conflict_unresolved=False,
            plausibility_unresolved=False,
            plausibility_message=None,
            plausibility_correction_um=None,
            verdict=verdict,
        )

    def apply_edited(self, *, pixel_size_um: float) -> PixelSizeState:
        """Apply a user-typed ``pixel_size_um`` (µm/px), clearing suggestion, conflict,
        and plausibility flags. Non-positive values clear both user and suggestion
        slots.
        """

        if pixel_size_um <= 0:
            return replace(
                self,
                user_edited_um=None,
                suggestion_applied_um=None,
                conflict_unresolved=False,
                plausibility_unresolved=False,
                plausibility_message=None,
                plausibility_correction_um=None,
            )
        return replace(
            self,
            user_edited_um=float(pixel_size_um),
            suggestion_applied_um=None,
            conflict_unresolved=False,
            plausibility_unresolved=False,
            plausibility_message=None,
            plausibility_correction_um=None,
        )

    def apply_suggestion(self, *, pixel_size_um: float) -> PixelSizeState:
        """Apply a catalog-picked ``pixel_size_um`` (µm/px), clearing any prior typed
        edit, conflict flag, and plausibility finding.
        """

        return replace(
            self,
            user_edited_um=None,
            suggestion_applied_um=float(pixel_size_um),
            conflict_unresolved=False,
            plausibility_unresolved=False,
            plausibility_message=None,
            plausibility_correction_um=None,
        )

    def mark_conflict_unresolved(self) -> PixelSizeState:
        """Set ``conflict_unresolved=True`` and ``verdict="conflict"``, clearing any
        plausibility finding.
        """

        return replace(
            self,
            conflict_unresolved=True,
            plausibility_unresolved=False,
            plausibility_message=None,
            plausibility_correction_um=None,
            verdict="conflict",
        )

    def mark_conflict_resolved(self) -> PixelSizeState:
        """Clear ``conflict_unresolved`` and set ``verdict="agreement"`` without
        altering values.
        """

        return replace(self, conflict_unresolved=False, verdict="agreement")

    def mark_plausibility_unresolved(
        self,
        *,
        message: str,
        correction_um: float | None = None,
    ) -> PixelSizeState:
        """Record a blocking warning for a plausible manual-entry mistake."""

        return replace(
            self,
            plausibility_unresolved=True,
            plausibility_message=str(message),
            plausibility_correction_um=(
                None if correction_um is None else float(correction_um)
            ),
        )

    def mark_plausibility_resolved(self) -> PixelSizeState:
        """Clear any manual-entry plausibility warning."""

        return replace(
            self,
            plausibility_unresolved=False,
            plausibility_message=None,
            plausibility_correction_um=None,
        )

    def revert_to_loaded(self) -> PixelSizeState:
        """Clear user overrides and expose the loaded dispatcher value."""

        return replace(
            self,
            user_edited_um=None,
            suggestion_applied_um=None,
            plausibility_unresolved=False,
            plausibility_message=None,
            plausibility_correction_um=None,
        )

    def reset(self) -> PixelSizeState:
        """Return an empty :class:`PixelSizeState` clearing loaded, edited, and
        suggested values.
        """

        return PixelSizeState()

    def validate(self) -> None:
        """Raise :class:`InvalidPixelSizeStateError` if ``conflict_unresolved`` coexists
        with a user/suggestion override or ``plausibility_unresolved`` lacks a
        ``user_supplied`` value or message.
        """

        if self.conflict_unresolved and (
            self.user_edited_um is not None
            or self.suggestion_applied_um is not None
        ):
            raise InvalidPixelSizeStateError(
                message=(
                    "conflict_unresolved is true while a user-typed or "
                    "suggestion-applied value is held; the user's pick "
                    "is the resolution and the flag must clear"
                )
            )
        if self.plausibility_unresolved:
            if self.current_source() != "user_supplied":
                raise InvalidPixelSizeStateError(
                    message=(
                        "plausibility_unresolved is true without an active "
                        "user-supplied pixel-size value"
                    )
                )
            if not self.plausibility_message:
                raise InvalidPixelSizeStateError(
                    message=(
                        "plausibility_unresolved is true without a "
                        "user-facing message"
                    )
                )


# ----- Manual plausibility guard ----------------------------------------


@dataclass(frozen=True)
class PixelSizePlausibilityFinding:
    """Blocking finding for a likely manual pixel-size decimal slip: user-facing
    ``message`` and suggested ``correction_um`` (µm/px).
    """

    message: str
    correction_um: float


# The verified 40x Keyence BZ-X frame documented in
# ``ciliascope.io.calibration.keyence_metadata.read_keyence_calibration_from_tiff``:
# a 362344 nm field of view across
# 1920 captured pixels. Pixel size is field of view over pixel count.
KEYENCE_BZX_40X_FIELD_OF_VIEW_NM = 362_344
KEYENCE_BZX_40X_FRAME_WIDTH_PX = 1920
KEYENCE_BZX_40X_PIXEL_SIZE_UM = (
    KEYENCE_BZX_40X_FIELD_OF_VIEW_NM / KEYENCE_BZX_40X_FRAME_WIDTH_PX / 1000.0
)

# Half a unit in the fourth decimal of the corrected value: a slipped
# entry typed to three or more decimals (1.887, 1.8872) divides to within
# it of the BZ-X 40x pixel size, while a coarser entry (1.89) does not and
# is left alone rather than flagged on a guess.
_KEYENCE_DECIMAL_SLIP_TOLERANCE_UM = 5e-5
_KEYENCE_CHANNEL_SUFFIX_RE = re.compile(r"(?i)_ch\d{3}$")
_KEYENCE_CONTEXT_RE = re.compile(r"(?i)(keyence|bz[-_ ]?x|well\d+image\d+)")


def _keyence_like_context(
    *,
    source_paths: tuple[Path, ...] = (),
    sample_id: str | None = None,
) -> bool:
    if sample_id and _KEYENCE_CONTEXT_RE.search(sample_id):
        return True
    for path in source_paths:
        stem = filename_stem(path.name)
        text = f"{stem} {path.parent.name}"
        if _KEYENCE_CHANNEL_SUFFIX_RE.search(stem):
            return True
        if _KEYENCE_CONTEXT_RE.search(text):
            return True
    return False


def evaluate_pixel_size_plausibility(
    *,
    pixel_size_um: float | None,
    source: PixelSizeSource | None,
    source_paths: tuple[Path, ...] = (),
    sample_id: str | None = None,
) -> PixelSizePlausibilityFinding | None:
    """Flag a 10× manual decimal slip on Keyence-like samples (within
    ``_KEYENCE_DECIMAL_SLIP_TOLERANCE_UM`` of ``KEYENCE_BZX_40X_PIXEL_SIZE_UM`` after
    dividing by 10). Checks only positive ``user_supplied`` values when ``sample_id``
    or ``source_paths`` match Keyence/BZ-X/``_CH###``/``Well<n>Image<n>`` patterns.
    It returns ``None`` otherwise.
    """

    if source != "user_supplied" or pixel_size_um is None:
        return None
    value = float(pixel_size_um)
    if value <= 0:
        return None
    if not _keyence_like_context(source_paths=source_paths, sample_id=sample_id):
        return None
    correction_um = KEYENCE_BZX_40X_PIXEL_SIZE_UM
    if abs((value / 10.0) - correction_um) > _KEYENCE_DECIMAL_SLIP_TOLERANCE_UM:
        return None
    correction_text = f"{correction_um:.5f}"
    return PixelSizePlausibilityFinding(
        correction_um=correction_um,
        message=(
            "Pixel size looks 10x too large for this Keyence sample; "
            f"use {correction_text} µm/px."
        ),
    )


# ----- Pixel-size disagreement resolution --------------------------------
#
# Stated-precision half-unit agreement and the agreement-branch resolution
# live in :mod:`ciliascope.io.calibration.pixel_size_resolution`. This module
# owns the escalation path: building the picker adapter and handing it to an
# injected renderer when the two values disagree beyond their half-units.


def resolve_pixel_size_disagreement(
    tiff_value: float,
    tiff_source: str,
    annotator_value: float,
    annotator_source: str,
    *,
    tiff_precision: SourceEncodingPrecision | None = None,
    annotator_precision: SourceEncodingPrecision | None = None,
    tiff_text: str | None = None,
    annotator_text: str | None = None,
    present_dialog: Callable[[PixelSizeDisagreementDialog], int] | None = None,
) -> PixelSizeResolution | None:
    """Resolve a metadata-vs-annotator pixel-size pair (µm/px), escalating to
    ``present_dialog`` when they disagree past their summed half-units.

    Returns the annotator's value on agreement, the user's choice on disagreement, or
    ``None`` if cancelled. Raises :class:`InvalidPixelSizeStateError` if they
    disagree and ``present_dialog`` is ``None``.
    """

    resolution = resolve_pixel_size_agreement(
        tiff_value,
        tiff_source,
        annotator_value,
        annotator_source,
        tiff_precision=tiff_precision,
        annotator_precision=annotator_precision,
        tiff_text=tiff_text,
        annotator_text=annotator_text,
    )
    if resolution is not None:
        return resolution

    # Disagreement beyond stated half-units: present the picker through the
    # injected renderer.
    if present_dialog is None:
        raise InvalidPixelSizeStateError(
            "resolve_pixel_size_disagreement needs a present_dialog renderer "
            "when the two pixel sizes disagree beyond their stated precision"
        )
    dialog = PixelSizeDisagreementDialog(
        tiff_value=tiff_value,
        tiff_source=tiff_source,
        annotator_value=annotator_value,
        annotator_source=annotator_source,
        relative_drift=pixel_size_relative_drift(tiff_value, annotator_value),
    )
    result = present_dialog(dialog)
    if result == _DIALOG_CANCELLED:
        return None
    return dialog.resolution()


class PixelSizeDisagreementDialog:
    """Headless adapter for the metadata-vs-annotator disagreement picker (``USE_TIFF``,
    ``USE_ANNOTATOR``, ``CANCEL``).
    """

    USE_TIFF = 1
    USE_ANNOTATOR = 2
    CANCEL = 0

    def __init__(
        self,
        *,
        tiff_value: float,
        tiff_source: str,
        annotator_value: float,
        annotator_source: str,
        relative_drift: float,
    ) -> None:
        self._tiff_value = tiff_value
        self._tiff_source = tiff_source
        self._annotator_value = annotator_value
        self._annotator_source = annotator_source
        self._relative_drift = relative_drift
        self._choice: int = self.CANCEL

    @property
    def tiff_value(self) -> float:
        return self._tiff_value

    @property
    def tiff_source(self) -> str:
        return self._tiff_source

    @property
    def annotator_value(self) -> float:
        return self._annotator_value

    @property
    def annotator_source(self) -> str:
        return self._annotator_source

    @property
    def relative_drift(self) -> float:
        return self._relative_drift

    @property
    def choice(self) -> int:
        return self._choice

    def record_choice(self, choice: int) -> None:
        """Record ``USE_TIFF``, ``USE_ANNOTATOR``, or ``CANCEL``. Raises ``ValueError``
        for any other value.
        """

        if choice not in (self.USE_TIFF, self.USE_ANNOTATOR, self.CANCEL):
            raise ValueError(f"unknown pixel-size disagreement choice: {choice!r}")
        self._choice = choice

    def resolution(self) -> PixelSizeResolution:
        """Return :class:`PixelSizeResolution` for the recorded choice with absolute
        drift (µm/px) and cross-check provenance (defaults to annotator value if not
        ``USE_TIFF``).
        """

        drift_absolute = abs(self._tiff_value - self._annotator_value)
        if self._choice == self.USE_TIFF:
            return PixelSizeResolution(
                value=self._tiff_value,
                source=self._tiff_source,  # type: ignore[arg-type]
                cross_checked_sources=(self._annotator_source,),
                drift_absolute_um_per_px=drift_absolute,
                cross_checked_stated_um_per_px={
                    self._annotator_source: float(self._annotator_value)
                },
            )
        # USE_ANNOTATOR (or any other value as safe fallback)
        return PixelSizeResolution(
            value=self._annotator_value,
            source=self._annotator_source,  # type: ignore[arg-type]
            cross_checked_sources=(self._tiff_source,),
            drift_absolute_um_per_px=drift_absolute,
            cross_checked_stated_um_per_px={self._tiff_source: float(self._tiff_value)},
        )


_DIALOG_CANCELLED = PixelSizeDisagreementDialog.CANCEL


# ----- What to tell the user when no pixel size is in use ----------------


def pixel_size_requirement() -> str:
    """Return the shared imperative prompt fragment ``"Set the pixel size"``."""

    return "Set the pixel size"


# ----- The state a resolved pixel size seeds ------------------------------


def pixel_size_state_seed(result: PixelSizeProbeResult) -> PixelSizeState:
    """Seed a :class:`PixelSizeState` from a :class:`PixelSizeProbeResult`, preserving
    the resolved probe's encoding precision and mapping ``"warning"`` to
    ``"drift_warning"``.
    """

    if result.verdict == "no_value":
        return PixelSizeState(verdict="no_value")
    resolved = result.resolved
    if resolved is None:
        # The dispatcher never returns agreement or warning without a
        # resolved value; if it did, there would be no value to hold.
        return PixelSizeState(verdict="no_value")
    if result.verdict == "warning":
        verdict: PixelSizeVerdict = "drift_warning"
    else:
        verdict = "agreement"
    resolved_precision: SourceEncodingPrecision | None = None
    for calibration, precision in zip(
        result.calibrations, result.encoding_precisions, strict=True
    ):
        if calibration is resolved or (
            calibration.source == resolved.source
            and calibration.pixel_size_um == resolved.pixel_size_um
        ):
            resolved_precision = precision
            break
    return PixelSizeState(
        loaded_exact_um=float(resolved.pixel_size_um),
        loaded_source=resolved.source,
        loaded_source_precision=resolved_precision,
        verdict=verdict,
    )


__all__ = (
    "InvalidPixelSizeStateError",
    "PIXEL_SIZE_CATALOG_TOOLTIPS",
    "PIXEL_SIZE_CATALOG_UM",
    "PixelSizeDisagreementDialog",
    "PixelSizePlausibilityFinding",
    "PixelSizeState",
    "PixelSizeVerdict",
    "evaluate_pixel_size_plausibility",
    "pixel_size_catalog",
    "pixel_size_catalog_value_text",
    "pixel_size_requirement",
    "pixel_size_state_seed",
    "resolve_pixel_size_disagreement",
    "suggestion_match",
)
