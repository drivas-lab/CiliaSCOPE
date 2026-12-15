"""Open-sample pixel size (µm/px), provenance, and cross-source calibration evidence
governed by :mod:`ciliascope.io.calibration.pixel_size_policy`.

A ``PIXEL_SIZE_CONFLICT`` stays marked unresolved until a value is chosen and blocks
saving for training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ciliascope.contracts.validators import validated_pixel_size_stated_by_channel
from ciliascope.io.calibration.pixel_size_policy import (
    PixelSizeState,
    PixelSizeVerdict,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ciliascope.contracts.provenance import PixelSizeSource
    from ciliascope.io.calibration.pixel_size_calibration import (
        PixelSizeCalibration,
        PixelSizeProbeResult,
    )
    from ciliascope.io.calibration.source_encoding_precision import SourceEncodingPrecision


@dataclass(frozen=True)
class PixelSizeSnapshotToken:
    """Frozen snapshot of ``PixelSizeState``, metadata calibration, active µm/px value
    and source, probe result, cross-checked sources/values, drift warning (µm/px),
    and per-channel stated values. Mappings are copied on capture and restore.
    """

    state: PixelSizeState
    calibration: PixelSizeCalibration | None
    pixel_size_um: float | None
    pixel_size_um_source: PixelSizeSource | None
    probe_result: PixelSizeProbeResult | None
    cross_checked_sources: tuple[str, ...]
    drift_warning_um_per_px: float | None
    cross_checked_stated_um_per_px: Mapping[str, float] = field(default_factory=dict)
    stated_by_channel: Mapping[int, Mapping[str, float]] = field(default_factory=dict)


@dataclass
class PixelSizeRegistry:
    """Current calibration and the evidence supporting it."""

    _state: PixelSizeState = field(default_factory=PixelSizeState)
    _calibration: PixelSizeCalibration | None = None
    _pixel_size_um: float | None = None
    _pixel_size_um_source: PixelSizeSource | None = None
    _probe_result: PixelSizeProbeResult | None = None
    _cross_checked_sources: tuple[str, ...] = ()
    _drift_warning_um_per_px: float | None = None
    _cross_checked_stated_um_per_px: dict[str, float] = field(default_factory=dict)
    _stated_by_channel: dict[int, dict[str, float]] = field(default_factory=dict)

    # ----- Read accessors ----------------------------------------

    @property
    def value(self) -> float | None:
        """Selected calibration in µm/px."""
        return self._pixel_size_um

    @property
    def source(self) -> PixelSizeSource | None:
        """Origin of the selected calibration."""
        return self._pixel_size_um_source

    @property
    def calibration(self) -> PixelSizeCalibration | None:
        """Calibration derived from image metadata."""
        return self._calibration

    @property
    def probe_result(self) -> PixelSizeProbeResult | None:
        """Result of probing the source files, if available."""
        return self._probe_result

    @property
    def cross_checked_sources(self) -> tuple[str, ...]:
        """Sources compared with the selected value."""
        return self._cross_checked_sources

    @property
    def drift_warning_um_per_px(self) -> float | None:
        """Absolute discrepancy between sources in µm/px."""
        return self._drift_warning_um_per_px

    @property
    def cross_checked_stated_um_per_px(self) -> dict[str, float]:
        """The value each cross-checked source states, keyed by source."""

        return dict(self._cross_checked_stated_um_per_px)

    @property
    def stated_by_channel(self) -> dict[int, dict[str, float]]:
        """Per-channel µm/px values for disagreeing multi-file images. Empty for
        agreeing channels, single-file images or no open image.
        """

        return _by_channel(self._stated_by_channel)

    @property
    def conflict_unresolved(self) -> bool:
        """Whether a source conflict still needs resolution."""
        return self._state.conflict_unresolved

    @property
    def plausibility_unresolved(self) -> bool:
        """Whether a plausibility warning remains active."""
        return self._state.plausibility_unresolved

    @property
    def plausibility_message(self) -> str | None:
        """Explanation of the plausibility warning, if present."""
        return self._state.plausibility_message

    @property
    def plausibility_correction_um(self) -> float | None:
        """Suggested corrected calibration in µm/px."""
        return self._state.plausibility_correction_um

    @property
    def state(self) -> PixelSizeState:
        """Calibration choices, warnings and conflict state."""
        return self._state

    # ----- Owner-side lifecycle ---------------------------------

    def apply_calibration(
        self, calibration: PixelSizeCalibration
    ) -> None:
        """Record image metadata ``calibration`` and adopt its µm/px value and source
        under an ``"agreement"`` verdict.
        """

        self._calibration = calibration
        new_state = self._state.apply_loaded(
            pixel_size_um=calibration.pixel_size_um,
            source=calibration.source,
            precision=None,
            verdict="agreement",
        )
        self._state = new_state
        self._pixel_size_um = float(calibration.pixel_size_um)
        self._pixel_size_um_source = calibration.source

    def apply_loaded(
        self,
        *,
        pixel_size_um: float | None,
        pixel_size_um_source: PixelSizeSource | None,
        precision: SourceEncodingPrecision | None = None,
        verdict: PixelSizeVerdict = "agreement",
    ) -> None:
        """Apply a cross-checked loaded calibration in µm/px with source, encoding
        precision, and verdict (or ``None`` with ``"no_value"`` to clear and allow
        suggestions). Raises ``ValueError`` for an unknown source.
        """

        new_state = self._state.apply_loaded(
            pixel_size_um=pixel_size_um,
            source=pixel_size_um_source,
            precision=precision,
            verdict=verdict,
        )
        self._state = new_state
        self._pixel_size_um = (
            None if pixel_size_um is None else float(pixel_size_um)
        )
        self._pixel_size_um_source = pixel_size_um_source

    def apply_edited(self, *, pixel_size_um: float) -> None:
        """Apply a manual µm/px entry and sync value and source from the resulting
        policy state. A nonpositive value clears manual and suggested choices.
        """

        new_state = self._state.apply_edited(
            pixel_size_um=pixel_size_um
        )
        self._state = new_state
        self._pixel_size_um = new_state.current_exact_um()
        self._pixel_size_um_source = new_state.current_source()

    def apply_suggestion(self, *, pixel_size_um: float) -> None:
        """Adopt a suggested µm/px value, clearing any manual entry, and sync value and
        source from the resulting policy state.
        """

        new_state = self._state.apply_suggestion(
            pixel_size_um=pixel_size_um
        )
        self._state = new_state
        self._pixel_size_um = new_state.current_exact_um()
        self._pixel_size_um_source = new_state.current_source()

    def mark_conflict_unresolved(self) -> None:
        """Mark a source conflict unresolved on policy state without changing the active
        value or source.
        """

        self._state = self._state.mark_conflict_unresolved()

    def mark_conflict_resolved(self) -> None:
        """Mark the conflict between pixel-size sources as resolved.

        Called once the user has chosen one of the disagreeing values.
        """

        self._state = self._state.mark_conflict_resolved()

    def mark_plausibility_unresolved(
        self,
        *,
        message: str,
        correction_um: float | None = None,
    ) -> None:
        """Record a blocking plausibility warning on a manual entry with its explanation
        and optional suggested correction in µm/px.
        """

        self._state = self._state.mark_plausibility_unresolved(
            message=message,
            correction_um=correction_um,
        )

    def mark_plausibility_resolved(self) -> None:
        """Clear any manual-entry plausibility warning."""

        self._state = self._state.mark_plausibility_resolved()

    def revert_to_loaded(self) -> None:
        """Drop a typed or chosen value and return to the loaded one.

        The value in use and its source are read again from the state.
        """

        new_state = self._state.revert_to_loaded()
        self._state = new_state
        self._pixel_size_um = new_state.current_exact_um()
        self._pixel_size_um_source = new_state.current_source()

    def reset(self) -> None:
        """Clear every field, as when the open sample is closed or replaced."""

        self._state = PixelSizeState()
        self._calibration = None
        self._pixel_size_um = None
        self._pixel_size_um_source = None
        self._probe_result = None
        self._cross_checked_sources = ()
        self._drift_warning_um_per_px = None
        self._cross_checked_stated_um_per_px = {}
        self._stated_by_channel = {}

    def clear_calibration_record(self) -> None:
        """Drop the ``PixelSizeCalibration`` record without changing the active value or
        source (e.g., for user-supplied values).
        """

        self._calibration = None

    def reset_value_state(self) -> None:
        """Reset policy state, value, source, and calibration record while retaining
        probe, cross-check, drift, and per-channel evidence.
        """

        self._state = PixelSizeState()
        self._calibration = None
        self._pixel_size_um = None
        self._pixel_size_um_source = None

    def clear_value_projection(self) -> None:
        """Clear only the value in use and its source, leaving the state as it is."""

        self._pixel_size_um = None
        self._pixel_size_um_source = None

    def adopt_state(self, state: PixelSizeState) -> None:
        """Replace ``PixelSizeState`` and sync active value and source from it."""

        self._state = state
        self._pixel_size_um = state.current_exact_um()
        self._pixel_size_um_source = state.current_source()

    # ----- Dispatcher integration -------------------------------

    def set_probe_result(
        self, probe_result: PixelSizeProbeResult | None
    ) -> None:
        """Record or clear the metadata probe result."""
        self._probe_result = probe_result

    def set_cross_checked_sources(
        self,
        sources: Iterable[str],
        stated_um_per_px: Mapping[str, float] | None = None,
    ) -> None:
        """Replace cross-checked source names in order and retain ``stated_um_per_px``
        (µm/px) entries only for listed sources.
        """

        self._cross_checked_sources = tuple(str(s) for s in sources)
        self._cross_checked_stated_um_per_px = _stated_for(
            self._cross_checked_sources, stated_um_per_px
        )

    def set_stated_by_channel(
        self, stated_by_channel: Mapping[int, Mapping[str, float]] | None
    ) -> None:
        """Store calibrations in µm/px by channel position. Use None or an empty mapping
        when files agree. Manual edits, suggestions and folder defaults leave this
        evidence intact.
        """

        self._stated_by_channel = validated_pixel_size_stated_by_channel(stated_by_channel)

    def set_drift_warning(self, drift: float | None) -> None:
        """Record or clear the absolute cross-source discrepancy in µm/px."""
        self._drift_warning_um_per_px = (
            None if drift is None else float(drift)
        )

    def restore_evidence(self, token: PixelSizeSnapshotToken) -> None:
        """Restore probe result, cross-checked sources/values, and drift warning from
        ``token`` without changing the active pixel size, policy state, or
        ``stated_by_channel``.
        """

        self._probe_result = token.probe_result
        self._cross_checked_sources = token.cross_checked_sources
        self._cross_checked_stated_um_per_px = dict(token.cross_checked_stated_um_per_px)
        self._drift_warning_um_per_px = token.drift_warning_um_per_px

    def add_cross_check(self, source: PixelSizeSource, stated_um_per_px: float) -> None:
        """Append a cross-checked source and its stated µm/px value, ignoring the active
        source or already-recorded sources.
        """

        if source == self._pixel_size_um_source or source in self._cross_checked_sources:
            return
        self._cross_checked_sources = (*self._cross_checked_sources, str(source))
        self._cross_checked_stated_um_per_px = {
            **self._cross_checked_stated_um_per_px,
            str(source): float(stated_um_per_px),
        }

    def drop_channel(self, index: int) -> None:
        """Remove channel ``index`` from ``stated_by_channel``, shifting higher indices
        down by one and clearing the record if fewer than two channels remain.
        """

        kept = {
            (channel - 1 if channel > index else channel): stated
            for channel, stated in self._stated_by_channel.items()
            if channel != index
        }
        self._stated_by_channel = validated_pixel_size_stated_by_channel(
            kept if len(kept) >= 2 else {}
        )

    # ----- Non-owner load paths ---------------------------------

    def apply_fresh_load(
        self, calibration: PixelSizeCalibration | None
    ) -> None:
        """Clear prior per-channel evidence and apply ``calibration``, or reset
        calibration, value, source, and policy state when ``calibration`` is
        ``None``.
        """

        self._stated_by_channel = {}
        if calibration is None:
            self._calibration = None
            self._pixel_size_um = None
            self._pixel_size_um_source = None
            self._state = PixelSizeState()
            return
        self.apply_calibration(calibration)

    def apply_package_reopen(
        self,
        *,
        pixel_size_um: float,
        pixel_size_um_source: PixelSizeSource,
        cross_checked_sources: Iterable[str] = (),
        drift_warning_absolute_um_per_px: float | None = None,
        calibration: PixelSizeCalibration | None = None,
        cross_checked_stated_um_per_px: Mapping[str, float] | None = None,
        stated_by_channel: Mapping[int, Mapping[str, float]] | None = None,
    ) -> None:
        """Replace all calibration fields from a reopened package without re-running
        cross-source checks and clear ``probe_result``.

        ``"user_supplied"`` initializes edited state while other sources initialize
        loaded ``"agreement"`` state. Drops ``cross_checked_stated_um_per_px``
        entries outside ``cross_checked_sources`` and validates
        ``stated_by_channel``.
        """

        exact_um = float(pixel_size_um)
        if pixel_size_um_source == "user_supplied":
            new_state = PixelSizeState().apply_edited(
                pixel_size_um=exact_um
            )
        else:
            new_state = PixelSizeState().apply_loaded(
                pixel_size_um=exact_um,
                source=pixel_size_um_source,
                precision=None,
                verdict="agreement",
            )
        self._state = new_state
        self._calibration = calibration
        self._pixel_size_um = exact_um
        self._pixel_size_um_source = pixel_size_um_source
        self._probe_result = None
        self._cross_checked_sources = tuple(
            str(source) for source in cross_checked_sources
        )
        self._cross_checked_stated_um_per_px = _stated_for(
            self._cross_checked_sources, cross_checked_stated_um_per_px
        )
        self._drift_warning_um_per_px = (
            None
            if drift_warning_absolute_um_per_px is None
            else float(drift_warning_absolute_um_per_px)
        )
        self._stated_by_channel = validated_pixel_size_stated_by_channel(stated_by_channel)

    def hydrate_from_save(
        self,
        *,
        pixel_size_um: float | None,
        pixel_size_um_source: PixelSizeSource | None,
        cross_checked_sources: Iterable[str] = (),
        drift_warning_absolute_um_per_px: float | None = None,
        cross_checked_stated_um_per_px: Mapping[str, float] | None = None,
        stated_by_channel: Mapping[int, Mapping[str, float]] | None = None,
    ) -> None:
        """Replace all calibration fields from a working save, clearing ``calibration``
        and ``probe_result`` and restoring validated ``stated_by_channel``
        unconditionally. If ``pixel_size_um`` or ``pixel_size_um_source`` is
        ``None``, clears state, value, source, and cross-check evidence. Otherwise,
        rebuilds edited (``"user_supplied"``) or loaded (``"agreement"``) state
        without re-checking sources.
        """

        self._stated_by_channel = validated_pixel_size_stated_by_channel(stated_by_channel)
        self._calibration = None
        self._probe_result = None
        self._cross_checked_sources = ()
        self._drift_warning_um_per_px = None
        self._cross_checked_stated_um_per_px = {}
        if pixel_size_um is not None and pixel_size_um_source is not None:
            self._cross_checked_sources = tuple(
                str(source) for source in cross_checked_sources
            )
            self._cross_checked_stated_um_per_px = _stated_for(
                self._cross_checked_sources, cross_checked_stated_um_per_px
            )
            self._drift_warning_um_per_px = (
                None
                if drift_warning_absolute_um_per_px is None
                else float(drift_warning_absolute_um_per_px)
            )
        if pixel_size_um is None or pixel_size_um_source is None:
            self._state = PixelSizeState()
            self._pixel_size_um = None
            self._pixel_size_um_source = None
            return
        exact_um = float(pixel_size_um)
        if pixel_size_um_source == "user_supplied":
            self._state = PixelSizeState().apply_edited(
                pixel_size_um=exact_um
            )
        else:
            self._state = PixelSizeState().apply_loaded(
                pixel_size_um=exact_um,
                source=pixel_size_um_source,
                precision=None,
                verdict="agreement",
            )
        self._pixel_size_um = exact_um
        self._pixel_size_um_source = pixel_size_um_source

    # ----- Snapshot / serde -------------------------------------

    def record_snapshot(self) -> PixelSizeSnapshotToken:
        """Capture calibration state and evidence with copied source and per-channel
        mappings.
        """
        return PixelSizeSnapshotToken(
            state=self._state,
            calibration=self._calibration,
            pixel_size_um=self._pixel_size_um,
            pixel_size_um_source=self._pixel_size_um_source,
            probe_result=self._probe_result,
            cross_checked_sources=self._cross_checked_sources,
            drift_warning_um_per_px=self._drift_warning_um_per_px,
            cross_checked_stated_um_per_px=dict(self._cross_checked_stated_um_per_px),
            stated_by_channel=_by_channel(self._stated_by_channel),
        )

    def restore_snapshot(self, token: PixelSizeSnapshotToken) -> None:
        """Restore calibration state and evidence from ``token``, copying its mutable
        mappings.
        """
        self._state = token.state
        self._calibration = token.calibration
        self._pixel_size_um = token.pixel_size_um
        self._pixel_size_um_source = token.pixel_size_um_source
        self._probe_result = token.probe_result
        self._cross_checked_sources = token.cross_checked_sources
        self._drift_warning_um_per_px = token.drift_warning_um_per_px
        self._cross_checked_stated_um_per_px = dict(token.cross_checked_stated_um_per_px)
        self._stated_by_channel = _by_channel(token.stated_by_channel)

    def serialize_for_save(self) -> dict[str, object]:
        """Return a working-save dict with ``pixel_size_um``, ``pixel_size_um_source``,
        ``cross_checked_sources``, and ``drift_warning_absolute_um_per_px``, adding
        ``cross_checked_stated_um_per_px`` and ``stated_by_channel`` only when
        non-empty.
        """

        payload: dict[str, object] = {
            "pixel_size_um": self._pixel_size_um,
            "pixel_size_um_source": self._pixel_size_um_source,
            "cross_checked_sources": self._cross_checked_sources,
            "drift_warning_absolute_um_per_px": self._drift_warning_um_per_px,
        }
        # Present only when a cross-checked source's value was recorded.
        if self._cross_checked_stated_um_per_px:
            payload["cross_checked_stated_um_per_px"] = dict(
                self._cross_checked_stated_um_per_px
            )
        # Present only for channel files that do not state one pixel size.
        if self._stated_by_channel:
            payload["stated_by_channel"] = _by_channel(self._stated_by_channel)
        return payload

    def clear(self) -> None:
        """Clear every field; the same as :meth:`reset`."""

        self.reset()


def _stated_for(
    sources: tuple[str, ...], stated_um_per_px: Mapping[str, float] | None
) -> dict[str, float]:
    """The stated values of ``sources`` that ``stated_um_per_px`` holds, in source order."""

    stated = dict(stated_um_per_px or {})
    return {source: float(stated[source]) for source in sources if source in stated}


def _by_channel(
    stated_by_channel: Mapping[int, Mapping[str, float]],
) -> dict[int, dict[str, float]]:
    """A copy of what each channel file states, by the channel's position."""

    return {int(channel): dict(stated) for channel, stated in stated_by_channel.items()}


__all__ = (
    "PixelSizeRegistry",
    "PixelSizeSnapshotToken",
)
