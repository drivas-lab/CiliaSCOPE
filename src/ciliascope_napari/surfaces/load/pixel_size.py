"""Pixel-size behavior for the sample-loader section."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from qtpy.compat import isalive
from qtpy.QtCore import QTimer

from ciliascope.cohort.working_store import FolderPixelSizeGiven, FolderPixelSizeReach
from ciliascope.contracts.provenance import PixelSizeSource
from ciliascope.io.calibration.image_pixel_size import (
    ImagePixelSize,
    image_pixel_size,
    pixel_size_unavailable,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    PixelSizeCalibration,
    PixelSizeProbeResult,
    UnreadableImageFile,
    pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.pixel_size_policy import (
    PIXEL_SIZE_CATALOG_UM,
    PixelSizeState,
    evaluate_pixel_size_plausibility,
    pixel_size_state_seed,
    resolve_pixel_size_disagreement,
)
from ciliascope.io.calibration.pixel_size_source_words import (
    FOLDER_CHOICE_WORD,
    PIXEL_SIZE_SOURCE_LABELS,
    pixel_size_source_label,
    pixel_size_source_states,
    pixel_size_source_word,
)
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.calibration.pixel_size_resolution import pixel_size_relative_drift
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.calibration.pixel_size_probes import (
    FOLDER_PIXEL_SIZE_SOURCE,
    ChosenPixelSize,
    FolderChosenSources,
    FolderPixelSize,
    FolderPixelSizeTaken,
    KeptPixelSize,
    channel_statements_clauses,
    channels_disagree_brief,
    out_of_range_statement_subject,
    pixel_size_decision_key,
    recorded_pixel_size_decision,
    resolve_file_pixel_size,
)
from ciliascope.io.folder_pixel_size import folder_pixel_size_as_typed
from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_value_text,
    same_calibration,
)
from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope.state.registries.pixel_size import PixelSizeSnapshotToken
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.debug import session_log
from ciliascope_napari.surfaces.load.pixel_size_conflict_dialog import (
    PixelSizeConflictDialog,
    PixelSizeConflictRow,
)
from ciliascope_napari.surfaces.load.widgets.cross_source_drift_warning_row import (
    CrossSourceDriftProbe,
    CrossSourceDriftWarningRow,
)

# These suggestions are shared with the export blocker. None is a
# measurement of the image. Only an explicit choice sets the pixel size.
_PIXEL_SIZE_SUGGESTIONS_UM: tuple[float, ...] = PIXEL_SIZE_CATALOG_UM

# What the Load images step says about that list. The label says what the
# values are (typical of common objectives, not read from the image); the
# action names the value it records once one is chosen.
TYPICAL_PIXEL_SIZES_LABEL = "Typical pixel sizes for common objectives"
USE_TYPICAL_PIXEL_SIZE_TEXT = "Use this value"
_CHOOSE_TYPICAL_PIXEL_SIZE_HINT = "Choose a value in the list, or type the pixel size."

# The names of the sources a pixel size can be read from, as every sentence
# of the plugin and the command line gives them. A value entered by hand,
# for the image or for the folder, is not read from anything and is worded
# where it is shown.
_SOURCE_LABEL = {
    source: label
    for source, label in PIXEL_SIZE_SOURCE_LABELS.items()
    if source not in ("user_supplied", FOLDER_PIXEL_SIZE_SOURCE)
}


def _restore_pixel_size_before_typing(
    section,
    metadata_um: float,
    metadata_source: str,
    *,
    typed_um_checked: float | None = None,
) -> None:
    """Undo a typed pixel size that was not kept.

    The loaded metadata value is applied again: applying
    the calibration adopts it and clears the conflict flag through the
    agreement verdict, so the state is reported resolved only as a
    consequence of the restore completing. The cross-source evidence
    recorded for it at load (another source that agreed with it, the
    drift between them) is put back as it was before the typing. With
    ``typed_um_checked`` (the person was shown both values and kept the
    image's), the typed value is recorded beside that evidence as a
    cross-check, so the package names it and states it; without it (the
    question was dismissed) nothing of the typing is kept. Both ways
    the rest of the dock is told, so nothing keeps the typed number as
    the value in use.
    """

    # Until the metadata value is back, the typed value is withdrawn and the
    # disagreement counts as unresolved: a restore that fails then leaves
    # Save blocked on the conflict, instead of the typed value standing as
    # a settled pixel size the person did not keep. Applying the calibration
    # clears the flag.
    section.state.pixel_size.apply_edited(pixel_size_um=0.0)
    section.state.pixel_size.mark_conflict_unresolved()
    try:
        section.apply_calibration(
            PixelSizeCalibration(pixel_size_um=metadata_um, source=metadata_source)
        )
    except Exception:
        # The field and the rest of the dock say what the state says once
        # the typed value is withdrawn, with the conflict still to settle,
        # never the typed value the person did not keep.
        in_state = section.state.pixel_size.value
        section._pixel_size_exact_um = float(in_state) if in_state else None
        spin = section.pixel_size_um_spin
        was_blocked = spin.blockSignals(True)
        try:
            spin.setValue(float(in_state) if in_state else 0.0)
        finally:
            spin.blockSignals(was_blocked)
        section._announce_pixel_size()
        raise
    kept_aside = section._evidence_before_typing
    section._evidence_before_typing = None
    if kept_aside is not None and kept_aside[0] == section._open_image_file_paths():
        section.state.pixel_size.restore_evidence(kept_aside[1])
        probe_result = kept_aside[1].probe_result
        if probe_result is not None and probe_result.verdict == "warning":
            section._summon_pixel_size_drift_warning_row(probe_result)
    if typed_um_checked is not None:
        section.state.pixel_size.add_cross_check("user_supplied", typed_um_checked)
    section._show_pixel_size_recovery_ui(False)
    section._refresh_pixel_size_detected_controls()
    section._announce_pixel_size()


@dataclass(frozen=True)
class OpenImagePixelSize:
    """The open image, as a pixel size entered for its folder meets it.

    ``first_file`` is its first channel file, under which its decisions are
    kept. ``own_value`` says a value of its own is in use on it now (typed,
    or a typical value chosen), which its record may not hold yet; the
    folder's value leaves it as it is.
    """

    first_file: Path
    own_value: bool


def _no_folder_run() -> bool:
    return False


def _no_chosen_sources() -> FolderChosenSources | None:
    return None


@dataclass(frozen=True)
class FolderPixelSizePorts:
    """Where the Load images tab reads and records the open folder's pixel size.

    ``read`` returns the pixel size entered for every image of the folder,
    with the text it was typed as, or ``None``. ``record`` enters a value,
    or takes it back with ``None``, with the open image as it is now
    (``None`` with no image open), returns what that did to the images with
    saved masks (:class:`ciliascope.cohort.working_store.FolderPixelSizeGiven`),
    and raises ``ValueError`` for a value outside the accepted range or
    ``OSError`` when it cannot be written. ``reach`` says what a value, or
    any value with ``None``, does to the folder's images with the open
    image as it is now
    (:meth:`ciliascope.cohort.CohortWorkingStore.folder_pixel_size_reach`).
    ``folder_run_busy`` says a folder run is writing the folder's packages
    and records; the value is neither entered nor taken back while it is.

    ``read_chosen_sources`` returns the sources chosen, in order, for the
    folder's images where their pixel-size sources conflict, or ``None``,
    and ``record_chosen_sources`` records them, or removes them with
    ``None``, raising ``ValueError`` for a source no file states and
    ``OSError`` when they cannot be written
    (:meth:`ciliascope.cohort.CohortWorkingStore.record_folder_chosen_sources`).
    Without ``record_chosen_sources`` a source chosen in a conflict is the
    open image's alone.
    """

    read: Callable[[], FolderPixelSize | None]
    record: Callable[[FolderPixelSize | None, OpenImagePixelSize | None], FolderPixelSizeGiven]
    reach: Callable[[FolderPixelSize | None, OpenImagePixelSize | None], FolderPixelSizeReach]
    folder_run_busy: Callable[[], bool] = _no_folder_run
    read_chosen_sources: Callable[[], FolderChosenSources | None] = _no_chosen_sources
    record_chosen_sources: Callable[[FolderChosenSources | None], None] | None = None


@dataclass(frozen=True)
class PixelSizeInUse:
    """The pixel size in use on the open image, with everything recorded and shown for it.

    Taken by :meth:`SampleLoaderPixelSizeMixin.pixel_size_in_use` and put
    back by :meth:`SampleLoaderPixelSizeMixin.keep_pixel_size_in_use`, so an
    action that rebuilds the image's annotations (restoring its working
    copy) can keep the value in use exactly as it stood: the value and its
    source, the sources it was checked against and the drift between them,
    the resolver's result that the source tooltip and the drift row read, the
    evidence kept aside before a value was typed, which taking the image's
    value back restores, and which decision settled a value read from the
    files (``settled_by``, as
    :attr:`ciliascope.io.calibration.image_pixel_size.ImagePixelSize.settled_by`
    names it).
    """

    pixel_size_um: float | None
    source: PixelSizeSource | None
    registry: PixelSizeSnapshotToken
    from_metadata: bool
    source_details_text: str
    evidence_before_typing: tuple[tuple[Path, ...], PixelSizeSnapshotToken] | None
    settled_by: str | None = None


# Said after the source of a value one of the sources chosen for the
# folder's conflicts settled, in the source details of the pixel size in use.
_CHOSEN_FOR_THE_FOLDER = ", chosen for the folder where the image's sources disagree"


def _set_aside_lead(source: str) -> str:
    """The words that introduce the value a kept typed pixel size replaced.

    The source that states it, by the name every sentence gives it:
    ``ImageJ metadata states``, ``OME-TIFF metadata states``,
    ``TIFF resolution tags state``.
    """

    return pixel_size_source_states(source)


class SampleLoaderPixelSizeMixin:
    def current_pixel_size_um_exact(self) -> float | None:
        """Return the full-precision pixel size for export and draft writes."""
        return self._pixel_size_exact_um
    def apply_calibration(self, calibration: PixelSizeCalibration) -> None:
        self._pixel_size_from_metadata = True
        self.pixel_size_um_source = calibration.source
        self._pixel_size_exact_um = float(calibration.pixel_size_um)
        try:
            self.pixel_size_um_spin.blockSignals(True)
            self.pixel_size_um_spin.setValue(self._pixel_size_exact_um)
        finally:
            self.pixel_size_um_spin.blockSignals(False)
        label = _SOURCE_LABEL.get(calibration.source, calibration.source)
        if self._pixel_size_settled_by_folder_choice(calibration.source):
            label = f"{label}{_CHOSEN_FOR_THE_FOLDER}"
        self._set_pixel_size_source_text(label, source=calibration.source)
        self.state.pixel_size.apply_calibration(calibration)

    def open_image_saved(self) -> bool:
        """Make the open image's pixel size its own once its package is written.

        A package records the source an image took where its sources
        conflict as a choice of the image's own
        (:func:`~ciliascope.io.calibration.pixel_size_probes.recorded_pixel_size_decision`),
        so an image the folder's choice settled no longer follows that
        choice once its masks are saved: removing or changing the folder's
        choice leaves it at the value its masks were made at. Its source
        indicator stops naming the folder's choice. Returns whether the
        image followed the folder's choice until now.
        """

        if not self.pixel_size_follows_the_folders_choice():
            return False
        self._pixel_size_settled_by = "chosen_for_image"
        self._set_pixel_size_source_text(
            self._pixel_size_source_details_text.replace(_CHOSEN_FOR_THE_FOLDER, ""),
            source=self.pixel_size_um_source,
        )
        return True

    def _pixel_size_settled_by_folder_choice(self, source: str | None) -> bool:
        """Whether a value read from ``source`` was settled by a source chosen for the folder."""

        return (
            getattr(self, "_pixel_size_settled_by", None) == "chosen_for_folder"
            and source in _SOURCE_LABEL
        )

    def pixel_size_source_word_in_use(self, source: str | None) -> str:
        """The word said after the pixel size in use, read from ``source``.

        The folder's choice (:data:`FOLDER_CHOICE_WORD`) for a value a
        source chosen for the folder's conflicts settled, so the image is
        never shown as read from its files with no decision; otherwise the
        word for the source.
        """

        if self._pixel_size_settled_by_folder_choice(source):
            return FOLDER_CHOICE_WORD
        return pixel_size_source_word(source)

    def pixel_size_follows_the_folders_choice(self) -> bool:
        """Whether the pixel size in use was settled by a source chosen for the folder's conflicts.

        Such a value is the folder's decision, not the image's: the folder's
        record keeps it, so the image follows a change of it until the
        image is saved.
        """

        return bool(getattr(self, "_pixel_size_exact_um", None)) and (
            self._pixel_size_settled_by_folder_choice(self.pixel_size_um_source)
        )
    def _set_pixel_size_source_text(
        self,
        text: str,
        *,
        source: PixelSizeSource | None,
    ) -> None:
        """Update the pixel-size provenance pill and any status badge.

        When ``source`` is non-None, the row-label pill carries the
        three-tier provenance state (``Pixel size (from file)``,
        ``Pixel size (saved)``, ``Pixel size (entered)``) while the
        spinbox tooltip names the exact source (OME-TIFF,
        ``annotation.yaml``, manual entry, ...). The status badge is
        hidden, since a known source needs no further prompt.

        When ``source`` is None, the row label drops the pill and the
        badge is left as it is (``text`` is the empty state). A dropped
        image turned away because its pixel size cannot be read opens
        nothing, and its reason is said on the Source block's error line,
        not here.
        """

        if source is None:
            self.pixel_size_row_label.setText("Pixel size")
            self._pixel_size_source_details_text = ""
            self._show_pixel_size_source_details()
            # The empty state leaves badge visibility alone.
            # The pixel-size recovery UI (``_show_pixel_size_recovery_ui``)
            # owns the badge / suggestions-combo / use-suggestion trio
            # as a group; a plain ``reset_calibration(message="no
            # calibration")`` must not steal visibility out from under
            # the recovery prompt the loader has just put up.
            return
        pill = self.pixel_size_source_word_in_use(source)
        self.pixel_size_row_label.setText(
            f"Pixel size ({pill})" if pill else "Pixel size"
        )
        self.pixel_size_warning_badge.setVisible(False)
        self._pixel_size_source_details_text = text
        self._show_pixel_size_source_details()

    def _show_pixel_size_source_details(self) -> None:
        """Say where the pixel size in use came from, on the row label's and the field's tooltip.

        The first line names the source; a value derived from what its
        source writes, and any statement that was not used, follow on
        lines of their own. For an image whose channel files do not state
        one pixel size, what each of them states follows, one line per
        file, whether or not the image has a value in use.
        """

        text = self._pixel_size_source_details_text
        lines = [f"From {text}"] if text else []
        channels = self._channels_disagreeing_of_open_image()
        if channels is not None:
            paths, by_channel = channels
            lines.append("The channel files do not state one pixel size:")
            lines.extend(channel_statements_clauses(paths, by_channel))
        tooltip = "\n".join(lines)
        self.pixel_size_row_label.setToolTip(tooltip)
        self.pixel_size_um_spin.setToolTip(tooltip)

    def _channels_disagreeing_of_open_image(
        self,
    ) -> tuple[tuple[Path, ...], dict[int, dict[str, float]]] | None:
        """The open image's channel files and what each states, when they do not state one pixel size.

        What each states is the open image's record of it, read from its
        files when they were opened and from its package when a package was.
        The files are named when the statements were read from them; a
        reopened package's channels, which record no file names, are named
        by position (``channel 0``).
        """

        by_channel = self.state.pixel_size.stated_by_channel
        if not by_channel:
            return None
        open_paths = tuple(self.state.identity.source_paths or ())
        read_from = getattr(self, "_channel_statements_read_from", ())
        return (open_paths if read_from == open_paths else (), by_channel)
    def apply_loaded_pixel_size(
        self,
        *,
        pixel_size_um: float,
        pixel_size_um_source: PixelSizeSource,
    ) -> bool:
        """Put a pixel size that is already recorded for the image in use.

        Returns False, and leaves the image without a pixel size, when the
        value lies outside the accepted range.
        """

        self._evidence_before_typing = None
        self._pixel_size_settled_by = None
        refused = (
            pixel_size_outside_accepted_range(pixel_size_um)
            if pixel_size_um > 0
            else None
        )
        if refused is not None:
            # A stored sample can record such a value (one written by a
            # version that did not refuse it, or edited by hand). It is not
            # put in use. The image is left without a pixel size, the prompt
            # says what the sample records, and the value stated in its
            # place is what the next save stores.
            self.reset_calibration(message="no calibration")
            self._discard_dispatcher_provenance()
            self._stored_out_of_range_statement = refused
            self._stored_out_of_range_paths = tuple(self.state.identity.source_paths or ())
            self._show_pixel_size_recovery_ui(True)
            self.stored_pixel_size_refused.emit()
            return False
        self._pixel_size_from_metadata = pixel_size_um_source in _SOURCE_LABEL
        self.pixel_size_um_source = pixel_size_um_source
        self._pixel_size_exact_um = float(pixel_size_um)
        try:
            self.pixel_size_um_spin.blockSignals(True)
            self.pixel_size_um_spin.setValue(self._pixel_size_exact_um)
        finally:
            self.pixel_size_um_spin.blockSignals(False)
        if pixel_size_um_source == "user_supplied":
            label = "a value you typed"
        elif pixel_size_um_source == FOLDER_PIXEL_SIZE_SOURCE:
            label = "the value entered for the folder"
        else:
            label = _SOURCE_LABEL.get(pixel_size_um_source, pixel_size_um_source)
        self._set_pixel_size_source_text(label, source=pixel_size_um_source)
        # A value that did not come from the metadata dispatcher (a
        # suggestion, a restore, a typed value) carries none of its
        # cross-check evidence.
        self._discard_dispatcher_provenance()
        # Route through the policy state machine so a non-dispatcher
        # apply (suggestion click, programmatic restore, reload of a
        # raw-loaded sample with a previously typed value) goes
        # through the same apply-edited transition the spinbox path
        # uses. The conflict-unresolved flag clears because the user
        # picked a value -- the export gate's typed block lifts.
        if pixel_size_um_source == "user_supplied":
            self.state.pixel_size.apply_edited(
                pixel_size_um=self._pixel_size_exact_um
            )
        else:
            self.state.pixel_size.apply_loaded(
                pixel_size_um=self._pixel_size_exact_um,
                pixel_size_um_source=pixel_size_um_source,
                precision=None,
                verdict="agreement",
            )
        self._clear_pixel_size_drift_warning_row()
        # The image has a pixel size in use, so the prompt for one goes.
        self._show_pixel_size_recovery_ui(False)
        self._refresh_pixel_size_detected_controls()
        self._refresh_pixel_size_plausibility_guard()
        return True

    def pixel_size_in_use(self) -> PixelSizeInUse:
        """The pixel size in use now, with its evidence, for :meth:`keep_pixel_size_in_use`."""

        return PixelSizeInUse(
            pixel_size_um=self._pixel_size_exact_um,
            source=self.pixel_size_um_source,
            registry=self.state.pixel_size.record_snapshot(),
            from_metadata=bool(self._pixel_size_from_metadata),
            source_details_text=self._pixel_size_source_details_text,
            evidence_before_typing=self._evidence_before_typing,
            settled_by=getattr(self, "_pixel_size_settled_by", None),
        )

    def keep_pixel_size_in_use(self, kept: PixelSizeInUse) -> bool:
        """Put a pixel size taken by :meth:`pixel_size_in_use` back in use, as it stood.

        Applying a value to the form drops the evidence gathered for it,
        as it must for a value newly chosen there. A value kept through a
        rebuild of the image's annotations was chosen before, so its
        evidence comes back with it: what the next save records, the drift
        row, the source tooltip naming what was not used, the caption under a
        typed value, and the evidence that taking the image's value back
        restores. Returns False, leaving the image without a pixel size,
        when there was none in use or the value lies outside the accepted
        range.
        """

        if not kept.pixel_size_um or kept.source is None:
            return False
        if not self.apply_loaded_pixel_size(
            pixel_size_um=float(kept.pixel_size_um),
            pixel_size_um_source=kept.source,
        ):
            return False
        self.state.pixel_size.restore_snapshot(kept.registry)
        self._pixel_size_from_metadata = kept.from_metadata
        self._evidence_before_typing = kept.evidence_before_typing
        self._pixel_size_settled_by = kept.settled_by
        self._set_pixel_size_source_text(kept.source_details_text, source=kept.source)
        probe_result = kept.registry.probe_result
        if probe_result is not None and probe_result.verdict == "warning":
            self._summon_pixel_size_drift_warning_row(probe_result)
        self._refresh_pixel_size_detected_controls()
        self._refresh_pixel_size_plausibility_guard()
        return True

    def _discard_dispatcher_provenance(self) -> None:
        """Drop the metadata dispatcher's probe result and cross-checks.

        Called whenever the active value stops being the dispatcher's pick,
        so an export never pairs a new value with evidence gathered for an
        old one.
        """
        self.state.pixel_size.set_probe_result(None)
        self.state.pixel_size.set_cross_checked_sources(())
        self.state.pixel_size.set_drift_warning(None)
        self.state.pixel_size.clear_calibration_record()

    def reset_calibration(self, *, message: str) -> None:
        self._evidence_before_typing = None
        self._pixel_size_settled_by = None
        self._pixel_size_from_metadata = False
        self.pixel_size_um_source = None
        self._pixel_size_exact_um = None
        try:
            self.pixel_size_um_spin.blockSignals(True)
            self.pixel_size_um_spin.setValue(0.0)
        finally:
            self.pixel_size_um_spin.blockSignals(False)
        self._set_pixel_size_source_text(message, source=None)
        self.state.pixel_size.reset_value_state()
        # ``reset_calibration`` is called from two distinct contexts:
        # a no-probes load (legitimate empty state) and the cancel
        # arm of the conflict dialog (the conflict flag is set right
        # after the call returns). The state machine resets to its
        # empty default here; the conflict-unresolved transition runs
        # at the caller site so this method stays neutral on whether
        # a conflict produced the empty state.
        self._refresh_pixel_size_detected_controls()
        self.state.pixel_size.mark_plausibility_resolved()

    def _on_pixel_size_edited(self, value: float) -> None:
        if self._announcing_pixel_size:
            # The value was applied from metadata, not typed; the signal is
            # only telling the rest of the dock which pixel size is in use.
            return
        refused = (
            pixel_size_outside_accepted_range(value) if value > 0 else None
        )
        if refused is not None:
            # A typed value outside the accepted range changes nothing: the
            # field shows again what was in use before (or nothing, when
            # nothing was), shared state is not touched, and the line above
            # the field says what was refused. The dock does not count the
            # refused number as an edit of the image (see
            # ``typed_pixel_size_is_refused``).
            in_use = self._pixel_size_exact_um
            try:
                self.pixel_size_um_spin.blockSignals(True)
                self.pixel_size_um_spin.setValue(in_use or 0.0)
            finally:
                self.pixel_size_um_spin.blockSignals(False)
            if in_use is None:
                text = self._pixel_size_not_used_text("The typed pixel size", refused)
            else:
                text = (
                    f"The typed pixel size is not used: {refused}. "
                    f"{in_use:.6g} µm/px stays in use."
                )
            self.pixel_size_warning_badge.setText(text)
            self.pixel_size_warning_badge.setVisible(True)
            return
        # 0.0 is the spinbox's "Missing" special value: the user cleared it.
        if value <= 0:
            self.pixel_size_um_source = None
            self._pixel_size_exact_um = None
            self._set_pixel_size_source_text("no calibration", source=None)
            # Clearing does not resolve a conflict; the export gate refuses
            # a pixel size <= 0, so the provenance can be dropped here.
            self._discard_dispatcher_provenance()
            # The policy module's apply_edited with a zero value clears the
            # user-typed slot and the conflict flag while leaving any prior
            # loaded value in place, which is the state a cleared spinbox
            # must land in.
            self.state.pixel_size.apply_edited(pixel_size_um=0.0)
            self.state.pixel_size.clear_value_projection()
            self.state.pixel_size.mark_plausibility_resolved()
            # Clearing the spinbox leaves the sample uncalibrated. When no
            # metadata value is available to restore, re-raise the recovery
            # prompt so the user is not silently left without a pixel size
            # and without a warning -- the inverse of a stuck badge.
            cleared_state = self.state.pixel_size.state
            if cleared_state.loaded_exact_um is None or cleared_state.loaded_source is None:
                self._show_pixel_size_recovery_ui(True)
            self._clear_pixel_size_drift_warning_row()
            self._refresh_pixel_size_detected_controls()
            return
        # A user edit collapses to the spinbox's displayed precision by
        # definition -- that IS what the user typed.
        self._pixel_size_exact_um = float(value)
        if self._pixel_size_from_metadata:
            self._pixel_size_from_metadata = False
            self.pixel_size_um_source = "user_supplied"
            self._set_pixel_size_source_text(
                "a value you typed over the file's",
                source="user_supplied",
            )
        elif self.pixel_size_um_source in (None, FOLDER_PIXEL_SIZE_SOURCE):
            # A value typed over the folder's is this image's own; the
            # folder's value is not a statement of the image to compare with.
            self.pixel_size_um_source = "user_supplied"
            self._set_pixel_size_source_text(
                "a value you typed",
                source="user_supplied",
            )
        # A typed value replaces the dispatcher's pick, so its cross-check
        # evidence goes; ``PixelSizeCalibration`` cannot hold a
        # ``user_supplied`` source, so the value and its source tag live on
        # shared state alone. Typing a value also resolves an unresolved
        # conflict: the user has chosen. The evidence is kept aside first
        # (once per typing: the field announces each committed value, on
        # Enter, a change of focus or an arrow step), so that taking the
        # image's value back restores it.
        paths = self._open_image_file_paths()
        if self._evidence_before_typing is None or self._evidence_before_typing[0] != paths:
            self._evidence_before_typing = (paths, self.state.pixel_size.record_snapshot())
        self._discard_dispatcher_provenance()
        self.state.pixel_size.apply_edited(
            pixel_size_um=self._pixel_size_exact_um
        )
        # A valid manual entry resolves the no-calibration state, so the
        # recovery prompt (warning badge, suggestions combo, use-suggestion
        # button) must come down -- mirroring the suggestion-apply path.
        self._show_pixel_size_recovery_ui(False)
        self._clear_pixel_size_drift_warning_row()
        self._refresh_pixel_size_detected_controls()
        self._refresh_pixel_size_plausibility_guard()

    def typed_pixel_size_is_refused(self, value: float) -> bool:
        """Whether a number arriving from the pixel-size field is one the form refuses.

        The field announces each committed value (Enter, a change of
        focus, an arrow step), a refused one included, before the form has
        put the earlier value back. A
        listener that would treat the announcement as a change to the
        image asks here first: a value outside the accepted range is never
        in use, so its announcement is not a change.
        """

        return value > 0 and pixel_size_outside_accepted_range(value) is not None

    def _refresh_pixel_size_plausibility_guard(self) -> None:
        finding = evaluate_pixel_size_plausibility(
            pixel_size_um=self.state.pixel_size.value,
            source=self.state.pixel_size.source,
            source_paths=tuple(self.state.identity.source_paths or ()),
            sample_id=self.state.identity.sample_id,
        )
        if finding is None:
            self.state.pixel_size.mark_plausibility_resolved()
            return
        self.state.pixel_size.mark_plausibility_unresolved(
            message=finding.message,
            correction_um=finding.correction_um,
        )
        self.pixel_size_warning_badge.setText(finding.message)
        self.pixel_size_warning_badge.setVisible(True)

    def _on_pixel_size_editing_finished(self) -> None:
        """Compare a typed pixel size with what the image's metadata states.

        Fires when the annotator presses Enter or moves focus away from
        the pixel-size field. The typed value is compared with the value
        the metadata supplied for this image, the one that was loaded.

        When the typed value and metadata agree within the sum of their
        encoding half-units, the typed value stands and the metadata source
        is recorded as a cross-check. Beyond that, a modal asks which value
        to keep:

        * the typed value: it stands, with the metadata source recorded as
          a cross-check and the difference shown under the field;
        * the metadata value: it is put back;
        * neither (the dialog is dismissed): everything returns to what it
          was before the typing, in the field, in shared state, and in
          every part of the dock that shows or uses the pixel size.

        No-op when the image's metadata states no pixel size.
        """

        # Skip when the disagreement was already resolved for this sample.
        # cross_checked_sources is populated when resolve_pixel_size_disagreement
        # accepted a value (either at load time or on the first spinbox edit);
        # re-firing on a subsequent editingFinished event would reopen the modal
        # for a value the annotator already confirmed.
        if self.state.pixel_size.cross_checked_sources:
            return

        current_um = self._pixel_size_exact_um
        if current_um is None or current_um <= 0:
            return
        # Only a value the user typed is compared.
        if self.state.pixel_size.state.current_source() != "user_supplied":
            return

        loaded_um = self.state.pixel_size.state.loaded_exact_um
        loaded_source = self.state.pixel_size.state.loaded_source
        if loaded_source == FOLDER_PIXEL_SIZE_SOURCE:
            # The folder's value is not anything the image states: a value
            # typed over it has nothing of the image's own to be held to.
            return
        if loaded_um is None or loaded_source is None:
            return
        metadata_um = float(loaded_um)
        metadata_source = str(loaded_source)
        metadata_precision = self.state.pixel_size.state.loaded_source_precision
        if current_um == metadata_um:
            return

        from ciliascope_napari.surfaces.load.pixel_size_disagreement_dialog import (
            exec_pixel_size_disagreement_dialog,
        )

        typed_text = getattr(self.pixel_size_um_spin, "last_typed_text", None)
        resolution = resolve_pixel_size_disagreement(
            tiff_value=metadata_um,
            tiff_source=metadata_source,
            annotator_value=current_um,
            annotator_source="user_supplied",
            tiff_precision=metadata_precision,
            annotator_text=typed_text,
            present_dialog=exec_pixel_size_disagreement_dialog,
        )
        if resolution is None:
            _restore_pixel_size_before_typing(self, metadata_um, metadata_source)
            return
        if resolution.source != "user_supplied":
            # The metadata value was chosen over the typed one. It is kept as
            # read, with the evidence recorded for it at load, and the typed
            # value is named as a cross-check with the value it stated.
            _restore_pixel_size_before_typing(
                self, metadata_um, metadata_source, typed_um_checked=current_um
            )
            return

        # The typed value stands: write cross-check provenance.
        self.state.pixel_size.set_cross_checked_sources(
            resolution.cross_checked_sources,
            resolution.cross_checked_stated_um_per_px,
        )
        self.state.pixel_size.set_drift_warning(
            resolution.drift_absolute_um_per_px
        )
        self._set_aside_pixel_size = (
            self._open_image_file_paths(),
            float(metadata_um),
            _set_aside_lead(metadata_source),
        )
        self._refresh_set_aside_caption()

    def _open_image_file_paths(self) -> tuple[Path, ...]:
        """The files of the image on the canvas, as they are on disk.

        An image shown from its stored package carries the package's own
        names in shared state, so a folder's image is named by the files
        the folder lists for it.
        """

        survey = getattr(self, "_folder_survey", None)
        index = getattr(self, "_fov_index", None)
        if survey is not None and index is not None and 0 <= index < len(survey.fov_groups):
            return tuple(Path(path) for path in survey.fov_groups[index].paths)
        return tuple(Path(path) for path in self.state.identity.source_paths or ())

    def _value_set_aside_for_the_typed_one(self) -> tuple[float, str] | None:
        """What the image's metadata states, when a typed value was kept over it.

        Returns the metadata value and the words that introduce it, or
        ``None`` when the value in use is not one a person entered and kept
        over the image's own statement. The value is the one the question
        was asked about; for an image opened again later (from its stored
        package or its working copy, which record the kept value, the
        source it was compared with and how far apart they were, and not
        the other value itself) it is read from the image's files again.
        Reading writes nothing. When the files cannot be read again the
        reason goes to the session log once, and the failure is remembered
        for these files, so the files are not read again on every refresh.
        """

        registry = self.state.pixel_size
        current = registry.value
        if registry.source != "user_supplied" or not registry.cross_checked_sources or not current:
            return None
        paths = self._open_image_file_paths()
        remembered = self._set_aside_pixel_size
        if remembered is not None and remembered[0] == paths:
            if remembered[1] is None:
                return None
            return remembered[1], remembered[2]
        if not paths or not all(path.is_file() for path in paths):
            return None
        active_conventions = getattr(self, "_active_conventions_list", None)
        try:
            result = resolve_file_pixel_size(
                paths,
                channel_conventions=(
                    tuple(active_conventions()) if callable(active_conventions) else None
                ),
            )
        except (
            CiliaScopeError,
            ValueError,
            OSError,
            LeicaSidecarMalformed,
            KeyenceSidecarMalformed,
        ):
            # With the image's own statement unread there is nothing to name
            # under the field; why goes to the session log.
            session_log.get_session_logger().warning(
                "the pixel size the image states could not be read again for "
                "the caption under the typed value",
                exc_info=True,
            )
            self._set_aside_pixel_size = (paths, None, "")
            return None
        stated = result.resolved
        if stated is None or stated.source not in registry.cross_checked_sources:
            return None
        lead = _set_aside_lead(stated.source)
        self._set_aside_pixel_size = (paths, float(stated.pixel_size_um), lead)
        return float(stated.pixel_size_um), lead

    def _refresh_set_aside_caption(self) -> None:
        """Name, under the field, the value a kept typed pixel size replaced.

        A typed value never stands without the statement it replaced: the
        line says what the image's metadata states and how far the value in
        use is from it, for as long as the kept value is in use. When the
        image's files cannot be read again for that statement there is no
        value to name, and no line.
        """

        caption = getattr(self, "detected_pixel_size_caption", None)
        if caption is None:
            return
        set_aside = self._value_set_aside_for_the_typed_one()
        if set_aside is None:
            return
        metadata_um, lead = set_aside
        # The relative drift |metadata - typed| / |typed| is the same
        # quantity the resolver computes; derive it from the core function
        # so the displayed percent and the resolver agree by construction.
        drift_pct = (
            pixel_size_relative_drift(metadata_um, float(self.state.pixel_size.value)) * 100.0
        )
        caption.setText(
            f"{lead} {pixel_size_value_text(metadata_um)} µm/px; current value differs "
            f"by {drift_pct:.1f}%."
        )
        caption.setVisible(True)

    def _announce_pixel_size(self) -> None:
        """Tell the rest of the dock the pixel size in use has changed.

        A value applied from metadata is written with the field's signals
        blocked. Everything that waits on a pixel size listens to the
        field, so the change is announced there; the section's own handler
        ignores this one emission, because the value was not typed.
        """

        self._announcing_pixel_size = True
        try:
            self.pixel_size_um_spin.valueChanged.emit(self.pixel_size_um_spin.value())
        finally:
            self._announcing_pixel_size = False

    def _pixel_size_not_used_text(self, what: str, out_of_range: str) -> str:
        """The prompt for a pixel size that was refused for being out of range.

        ``what`` names the value (the typed one, the saved sample's) and
        ``out_of_range`` is the clause saying it is outside the accepted
        range. The second sentence says what to do next: enter the pixel
        size or choose a typical value. The
        prompt is kept to two sentences, the most the banner shows.
        """

        return (
            f"{what} is not used: {out_of_range}. "
            "Enter the pixel size, or choose a typical value below."
        )

    def _show_pixel_size_recovery_ui(self, visible: bool) -> None:
        """Show or hide the prompt for an image that has no pixel size in use.

        Such an image gets the catalog's list of typical values, with none
        chosen, and the value field stays open for the image's own number.
        """

        if visible:
            # The warning badge is shared with the multi-file / anisotropic
            # status path; reset its text to the recovery prompt before
            # showing the list of typical values so a prior error message
            # does not masquerade as the recovery prompt.
            out_of_range = self._reported_out_of_range_pixel_size()
            if out_of_range is not None:
                low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
                self.pixel_size_warning_badge.setText(
                    f"{out_of_range_statement_subject(out_of_range.source)} "
                    f"{float(out_of_range.pixel_size_um):.6g} µm/px, outside "
                    f"the accepted {low:g} to {high:g} µm/px. Enter the pixel size, "
                    "or choose a typical value below."
                )
            else:
                self.pixel_size_warning_badge.setText(
                    "Pixel size required: enter it, or choose a typical value below."
                )
            unreadable = self._unreadable_pixel_size_of_open_image()
            if unreadable is not None:
                # The reason names a channel file and what its tags state;
                # the request after it is kept short so that both fit in the
                # banner's length, and the typical values below carry their
                # own heading.
                self.pixel_size_warning_badge.setText(
                    f"{unreadable.message} Enter the pixel size."
                )
            channels = self._channels_disagreeing_of_open_image()
            if channels is not None:
                # The sources each file states its value in are named on
                # the row's tooltip; the prompt keeps to the values.
                self.pixel_size_warning_badge.setText(
                    f"{channels_disagree_brief(*channels)} "
                    "Enter the pixel size, or choose a typical value below."
                )
            conflict = self._unresolved_pixel_size_conflict_text()
            if conflict is not None:
                self.pixel_size_warning_badge.setText(conflict)
            stored = self._reported_stored_out_of_range_statement()
            if stored is not None:
                self.pixel_size_warning_badge.setText(
                    self._pixel_size_not_used_text("The saved sample's pixel size", stored)
                )
        self.pixel_size_warning_badge.setVisible(visible)
        # A typical value is chosen for one image. The choice does not
        # outlive the prompt it was made in and does not carry over to
        # another image, so the action below it never records a value
        # that was picked for something else.
        paths = tuple(self.state.identity.source_paths or ())
        if not visible or paths != self._typical_pixel_size_choice_paths:
            self.pixel_size_suggestions_combo.clear_choice()
        self._typical_pixel_size_choice_paths = paths
        self.suggested_pixel_size_label.setVisible(visible)
        self.pixel_size_suggestions_combo.setVisible(visible)
        # The Sample block's one filled action records the typical value
        # chosen in the list.
        self.use_pixel_size_suggestion_button.setVisible(visible)
        self._refresh_typical_pixel_size_action()

    def _on_typical_pixel_size_choice_changed(self, _index: int) -> None:
        self._refresh_typical_pixel_size_action()

    # ----- What the form keeps about the pixel size between its steps -----

    def _init_pixel_size_state(self) -> None:
        # Whether the open folder's image files are still being read away
        # from the UI thread (answered by the dock that opens the folder).
        self._folder_reading_pending = None
        self._announcing_pixel_size = False
        # The value a kept typed pixel size replaced: the image's files, the
        # value its metadata states, and the words that introduce it.
        # The value is ``None`` when the files could not be read again for it.
        self._set_aside_pixel_size: tuple[tuple[Path, ...], float | None, str] | None = None
        # The cross-source evidence in place before a value was typed over
        # the image's own, with the image's files: put back when the person
        # takes the image's value again (see ``_restore_pixel_size_before_typing``).
        self._evidence_before_typing: tuple[tuple[Path, ...], PixelSizeSnapshotToken] | None = None
        # A pixel size one of the open image's sources states that lies
        # outside the accepted range, with the files it was resolved for.
        # It is reported in the prompt and never used or offered.
        self._out_of_range_pixel_size: PixelSizeCalibration | None = None
        self._out_of_range_pixel_size_paths: tuple[Path, ...] = ()
        # The same for a value the image's saved sample records: the clause
        # saying it is outside the range, and the files of that image.
        self._stored_out_of_range_statement: str | None = None
        self._stored_out_of_range_paths: tuple[Path, ...] = ()
        # The open image's sources that disagree, while the question that
        # offers them was dismissed and no value was entered: the files
        # they were read for, and the calibrations.
        self._unresolved_pixel_size_conflict: (
            tuple[tuple[Path, ...], tuple[PixelSizeCalibration, ...]] | None
        ) = None
        # Why the open image's pixel-size metadata cannot be read, when it
        # cannot and no value was kept for the image, with the files it was
        # read from. The prompt for a value says it.
        self._unreadable_pixel_size: tuple[tuple[Path, ...], CiliaScopeError] | None = None
        # The files the open image's record of what each channel file states
        # was read from; the prompt and the source details name each file
        # by its name when that record came from these files.
        self._channel_statements_read_from: tuple[Path, ...] = ()
        # The files of the image the list of typical pixel sizes was last
        # shown for; a row chosen there belongs to that image only.
        self._typical_pixel_size_choice_paths: tuple[Path, ...] = ()
        # Where the open folder's pixel size is read and recorded (see
        # ``set_folder_pixel_size_ports``), the value the folder field last
        # showed, and the distinct pixel sizes the folder's plan measures its
        # images at (see ``set_folder_pixel_sizes``).
        self._folder_pixel_size_ports: FolderPixelSizePorts | None = None
        self._folder_pixel_size_shown: float | None = None
        self._folder_pixel_sizes: tuple[tuple[float, int], ...] = ()
        # Which decision settled the pixel size read from the open image's
        # files (``files``, ``chosen_for_image``, ``chosen_for_folder``), as
        # :func:`ciliascope.io.calibration.image_pixel_size.image_pixel_size`
        # names it; ``None`` for a value stored, entered or taken from the
        # folder, and with no value.
        self._pixel_size_settled_by: str | None = None

    def set_stored_pixel_size_decisions_provider(self, provider) -> None:
        """Name where the open folder's stored pixel-size decisions are read.

        ``provider`` returns, by image, the decisions the folder records
        (:meth:`ciliascope.cohort.CohortWorkingStore.pixel_size_decisions`):
        a value entered by hand and kept, or one source's value chosen where
        the image's sources conflict, from the image's package or its record
        of settings, and the folder's value for an image without a package.
        An image opened from its files is decided from its entry
        (:meth:`_stored_decision_for_image`), as a folder run decides it.
        """

        self._stored_pixel_size_decisions = provider

    def set_folder_pixel_size_ports(self, ports: FolderPixelSizePorts) -> None:
        """Name where the open folder's pixel size is read and recorded."""

        self._folder_pixel_size_ports = ports

    def _folder_pixel_size_entered(self) -> FolderPixelSize | None:
        ports = getattr(self, "_folder_pixel_size_ports", None)
        return None if ports is None else ports.read()

    def _folder_pixel_size_um(self) -> float | None:
        entered = self._folder_pixel_size_entered()
        return None if entered is None else float(entered.pixel_size_um)

    def _folder_run_busy(self) -> bool:
        ports = getattr(self, "_folder_pixel_size_ports", None)
        return ports is not None and bool(ports.folder_run_busy())

    def _open_image_for_folder(self) -> OpenImagePixelSize | None:
        """The open image as the folder's pixel size meets it; ``None`` with none open."""

        first = self._open_image_first_file()
        if first is None:
            return None
        return OpenImagePixelSize(
            first_file=first,
            own_value=(
                self.pixel_size_um_source == "user_supplied"
                and bool(getattr(self, "_pixel_size_exact_um", None))
            ),
        )

    def _folder_pixel_size_reach(
        self, folder: FolderPixelSize | None
    ) -> FolderPixelSizeReach | None:
        """What ``folder`` entered for the open folder does to its images.

        As the folder records them, with the open image as it is now: one
        with a value of its own in use (typed, or a typical value chosen)
        keeps it, though its record may not hold it yet. ``None`` while no
        folder of several images is open, and while its files are still
        being read away from the UI thread.
        """

        ports = getattr(self, "_folder_pixel_size_ports", None)
        survey = getattr(self, "_folder_survey", None)
        if ports is None or survey is None or survey.single_fov:
            return None
        pending = getattr(self, "_folder_reading_pending", None)
        if pending is not None and pending(survey):
            # The folder's files are still being read away from the UI
            # thread; the dock refreshes these controls once they are.
            return None
        return ports.reach(folder, self._open_image_for_folder())

    def _folder_pixel_size_typed(self, value: float) -> FolderPixelSize:
        """The folder field's ``value`` as the folder would take it.

        The folder's own value when the field shows it, so its recorded
        precision is kept; otherwise the value with the text typed for it.
        """

        entered = self._folder_pixel_size_entered()
        if entered is not None and same_calibration(value, float(entered.pixel_size_um)):
            return entered
        return folder_pixel_size_as_typed(
            value, getattr(self.folder_pixel_size_spin, "last_typed_text", None)
        )

    def refresh_folder_pixel_size_controls(self) -> None:
        """Show the folder's pixel size, where it comes from and how many images, under the image's own.

        Shown whenever a folder of several images is open and its files have
        been read. The field holds the value entered for the folder, or,
        with none entered, the one pixel size every image's files state, and
        is empty otherwise. The tag under it says
        where the value comes from and for how many images, or how many
        pixel sizes the folder's images are measured at when there are
        several. The action that enters the field's value names how many
        images take it and what their files say, and is enabled for a value
        in the accepted range that changes some image's pixel size and is
        not already the folder's.

        While a value other than the one shown is typed, the tag says what
        the files of the images it would reach state instead (``files say
        0.0913``), and the action names how many images take it. At the
        dock's narrow width the two do not fit on the action together.
        """

        block = getattr(self, "folder_pixel_size_block", None)
        if block is None:
            return
        any_value = self._folder_pixel_size_reach(None)
        block.setVisible(any_value is not None)
        if any_value is None:
            self._folder_pixel_size_shown = None
            return
        folder = self._folder_pixel_size_entered()
        folder_um = None if folder is None else float(folder.pixel_size_um)
        shown = folder_um
        every_image_states = any_value.every_image_states
        if shown is None and every_image_states is not None:
            shown = every_image_states.pixel_size_um
        spin = self.folder_pixel_size_spin
        if shown != self._folder_pixel_size_shown:
            # The field shows the folder's value; what a person is typing is
            # left alone until that value changes.
            was_blocked = spin.blockSignals(True)
            try:
                spin.setValue(shown or 0.0)
            finally:
                spin.blockSignals(was_blocked)
            self._folder_pixel_size_shown = shown
        # A line under the field is kept for a failure to record the value.
        self.folder_pixel_size_failure_label.setText("")
        self.folder_pixel_size_failure_label.setVisible(False)
        value = float(spin.value())
        refused = pixel_size_outside_accepted_range(value) if value > 0 else None
        entered = folder_um is not None and value > 0 and same_calibration(value, folder_um)
        reach = any_value
        if value > 0 and refused is None:
            reach = self._folder_pixel_size_reach(self._folder_pixel_size_typed(value)) or any_value
        typed_over = (
            value > 0
            and refused is None
            and not (shown is not None and same_calibration(value, shown))
        )
        self._refresh_folder_pixel_size_tag(
            folder,
            any_value,
            reach if entered else None,
            stated=reach.stated_um_per_px if typed_over else (),
        )
        # The count names the images a value typed would reach; with no
        # value in the accepted range typed, it would name the images some
        # other value reaches.
        count = len(reach.images) if value > 0 and refused is None else 0
        button = self.apply_folder_pixel_size_button
        if count:
            button.setText(f"Use for {count} {'image' if count == 1 else 'images'}")
        else:
            button.setText("Use for the folder")
        busy = self._folder_run_busy()
        if busy:
            button.setEnabled(False)
            button.setToolTip("Available when the folder run ends.")
        elif value <= 0:
            button.setEnabled(False)
            button.setToolTip("Enter a pixel size above first.")
        elif refused is not None:
            button.setEnabled(False)
            button.setToolTip(f"Enter another pixel size: {refused}.")
        elif not reach.changing:
            button.setEnabled(False)
            button.setToolTip(
                "This is already the folder's pixel size."
                if entered
                else "Every image already has this pixel size."
            )
        else:
            # A value already entered is still changing images whose saved
            # masks could not take it; using it again writes them again.
            button.setEnabled(True)
            measured = len(reach.measured)
            tooltip = (
                "Some images with saved masks do not have it yet; they are written again."
                if entered
                else "Images with a pixel size of their own keep it."
            )
            if measured:
                tooltip += (
                    f" {measured} measured {'image' if measured == 1 else 'images'} "
                    "will need measuring again."
                )
            button.setToolTip(tooltip)
        clear = self.clear_folder_pixel_size_button
        clear.setVisible(folder_um is not None)
        clear.setEnabled(not busy)
        if folder_um is not None:
            clear.setToolTip(
                "Available when the folder run ends."
                if busy
                else "Remove the folder value; images go back to what their files state, "
                "and images with masks whose files state none keep it."
            )
        self._refresh_folder_chosen_sources_line(any_value, busy=busy)

    def _refresh_folder_chosen_sources_line(
        self, any_value: FolderPixelSizeReach, *, busy: bool
    ) -> None:
        """Name the sources chosen for the folder's conflicts, in order, and the images they settle.

        One line under the folder's value while a source is chosen
        (``Where sources disagree: Leica sidecar, then TIFF resolution tags
        · 3 images``), with the action that removes the whole choice;
        hidden otherwise.
        """

        row = getattr(self, "folder_chosen_sources_row", None)
        if row is None:
            return
        ports = getattr(self, "_folder_pixel_size_ports", None)
        chosen = None if ports is None else ports.read_chosen_sources()
        row.setVisible(chosen is not None)
        if chosen is None:
            return
        labels = ", then ".join(pixel_size_source_label(source) for source in chosen.sources)
        count = len(any_value.chosen_sources_settle)
        self.folder_chosen_sources_label.setText(
            f"Where sources disagree: {labels} · {count} {'image' if count == 1 else 'images'}"
        )
        self.folder_chosen_sources_label.setToolTip(
            (
                f"Images whose pixel-size sources disagree take the value stated by the "
                f"{labels} where that source is one of theirs. "
                if len(chosen.sources) == 1
                else "Images whose pixel-size sources disagree take the value stated by "
                f"the first of these sources that is one of theirs: {labels}. "
            )
            + "A pixel size entered for the image or the folder stands over it, and "
            "images with saved masks keep the pixel size they were saved at."
        )
        clear = self.clear_folder_chosen_sources_button
        clear.setEnabled(not busy)
        clear.setToolTip(
            "Available when the folder run ends."
            if busy
            else f"Remove {'this choice' if len(chosen.sources) == 1 else 'every source listed'}; "
            "images whose sources disagree are asked again, the open one at once."
        )

    def _refresh_folder_pixel_size_tag(
        self,
        folder: FolderPixelSize | None,
        any_value: FolderPixelSizeReach,
        entered: FolderPixelSizeReach | None,
        *,
        stated: tuple[float, ...] = (),
    ) -> None:
        """Say under the folder's field where its value comes from and for how many images.

        ``N sizes in folder`` when the folder's images are measured at more
        than one pixel size, its tooltip listing them; otherwise, while
        another value is typed, what the files of the images it would reach
        state (``stated``: ``files say 0.0913``, or ``files say N sizes``);
        otherwise ``entered · N images`` for a value entered for the folder,
        or the source word and image count of the one pixel size every image
        of the folder states. Hidden when there is nothing to say.
        """

        tag = self.folder_pixel_sizes_tag
        sizes = getattr(self, "_folder_pixel_sizes", ())
        text = ""
        tooltip = ""
        if len(sizes) >= 2:
            text = f"{len(sizes)} sizes in folder"
            tooltip = some_names(
                (
                    f"{pixel_size_value_text(value)} µm/px: {count} "
                    f"{'image' if count == 1 else 'images'}"
                    for value, count in sizes
                ),
                shown=TOOLTIP_NAMES_SHOWN,
                separator="\n",
            )
        elif len(stated) == 1:
            text = f"files say {pixel_size_value_text(stated[0])}"
            tooltip = "The pixel size the files of the images it would reach state."
        elif stated:
            text = f"files say {len(stated)} sizes"
            tooltip = some_names(
                (f"{pixel_size_value_text(value)} µm/px" for value in stated),
                shown=TOOLTIP_NAMES_SHOWN,
                separator="\n",
            )
        elif folder is not None:
            reach = entered if entered is not None else self._folder_pixel_size_reach(folder)
            count = 0 if reach is None else len(reach.images)
            text = (
                f"{pixel_size_source_word('user_supplied')} · {count} "
                f"{'image' if count == 1 else 'images'}"
            )
        elif any_value.every_image_states is not None:
            every = any_value.every_image_states
            text = (
                f"{pixel_size_source_word(every.source)} · {every.images} "
                f"{'image' if every.images == 1 else 'images'}"
            )
        tag.setText(text)
        tag.setToolTip(tooltip)
        tag.setVisible(bool(text))

    def _record_folder_pixel_size(
        self, folder: FolderPixelSize | None
    ) -> FolderPixelSizeGiven | None:
        ports = getattr(self, "_folder_pixel_size_ports", None)
        if ports is None:
            return None
        try:
            return ports.record(folder, self._open_image_for_folder())
        except (OSError, ValueError) as err:
            self.folder_pixel_size_failure_label.setText(
                user_facing_failure("Saving the folder's pixel size", err)
            )
            self.folder_pixel_size_failure_label.setVisible(True)
            return None

    def _apply_folder_pixel_size_taken(self, taken: FolderPixelSizeTaken) -> bool:
        """Put the folder's value in use on the open image, with what its files state beside it."""

        if not self.apply_loaded_pixel_size(
            pixel_size_um=float(taken.pixel_size_um),
            pixel_size_um_source=FOLDER_PIXEL_SIZE_SOURCE,
        ):
            return False
        # Applying a value drops cross-check evidence; what the image's files
        # state is recorded beside the folder's value it gave way to.
        self.state.pixel_size.set_cross_checked_sources(
            taken.cross_checked_sources, dict(taken.stated_um_per_px)
        )
        self.state.pixel_size.set_drift_warning(taken.drift_um_per_px)
        self._unresolved_pixel_size_conflict = None
        return True

    def _read_open_image_pixel_size_again(self) -> None:
        """Read the open image's pixel size again, as opening it does, under the folder's value now.

        Its files' value, the folder's where it takes it, a question when
        its sources conflict, and the prompt for a value when there is none.
        """

        self._discover_pixel_size_of_files(
            self._open_image_file_paths(),
            unavailable=self._unreadable_pixel_size_of_open_image(),
        )
        self._show_pixel_size_recovery_ui(self.state.pixel_size.value is None)
        self._announce_pixel_size()

    def _apply_folder_pixel_size(self) -> None:
        """Enter the folder field's value for every image of the folder without one of its own.

        Every image takes it unless its files state a value that agrees
        with it within the precision each was stated to; images with saved
        masks take it in their packages, and the dock withdraws the
        folder's measurements when one did. Entering the folder's own value
        again writes the packages that could not take it before. The open
        image takes it at once when it is one of them, and goes back to
        what its files state when it held the folder's earlier value and
        its files agree with the new one. The folder is planned again.
        Nothing is entered while a folder run is writing the folder.
        """

        if self._folder_run_busy():
            return
        value = float(self.folder_pixel_size_spin.value())
        if value <= 0 or pixel_size_outside_accepted_range(value) is not None:
            return
        folder = self._folder_pixel_size_typed(value)
        reach = self._folder_pixel_size_reach(folder)
        if reach is None or not reach.changing:
            return
        open_image = self._open_image_for_folder()
        if self._record_folder_pixel_size(folder) is None:
            return
        if open_image is not None and not open_image.own_value:
            taken = reach.taken.get(pixel_size_decision_key(open_image.first_file))
            if taken is not None:
                if self._apply_folder_pixel_size_taken(taken):
                    self._announce_pixel_size()
            elif self.pixel_size_um_source == FOLDER_PIXEL_SIZE_SOURCE:
                self._read_open_image_pixel_size_again()
        self.refresh_folder_pixel_size_controls()
        self.pixel_size_decisions_changed.emit()

    def _clear_folder_pixel_size(self) -> None:
        """Take the folder's pixel size back.

        Images go back to what their files state. An image whose files
        state none has no pixel size again, unless it has saved masks,
        which were made at the folder's value and keep it. The open image,
        when it held the folder's value, is read again as opening it reads
        it; one with a value of its own keeps it. Nothing is taken back
        while a folder run is writing the folder.
        """

        if self._folder_run_busy() or self._folder_pixel_size_entered() is None:
            return
        given = self._record_folder_pixel_size(None)
        if given is None:
            return
        first = self._open_image_first_file()
        if self.pixel_size_um_source == FOLDER_PIXEL_SIZE_SOURCE and first is not None:
            key = pixel_size_decision_key(first)
            if not any(pixel_size_decision_key(path) == key for path in given.kept):
                self._read_open_image_pixel_size_again()
        self.refresh_folder_pixel_size_controls()
        self.pixel_size_decisions_changed.emit()

    def _clear_folder_chosen_sources(self) -> None:
        """Remove every source chosen for the folder's conflicts.

        Images without saved masks whose sources conflict have no pixel size
        again until a person chooses; saved packages keep the source they
        were saved with. The open image, when the choice settled it and it
        has no package yet, is read again at once, so the question of which
        source is right is put again, and the source used then becomes the
        folder's choice. Nothing is removed while a folder run is writing
        the folder.
        """

        ports = getattr(self, "_folder_pixel_size_ports", None)
        if (
            ports is None
            or ports.record_chosen_sources is None
            or self._folder_run_busy()
            or ports.read_chosen_sources() is None
        ):
            return
        # An image whose package is written records the source it took as
        # its own, so it keeps the value its masks were made at.
        first = self._open_image_first_file()
        settled_by_it = self.pixel_size_follows_the_folders_choice() and not isinstance(
            None if first is None else self._stored_decision_for_image((first,)),
            (ChosenPixelSize, KeptPixelSize),
        )
        try:
            ports.record_chosen_sources(None)
        except (OSError, ValueError) as err:
            self.folder_pixel_size_failure_label.setText(
                user_facing_failure("Removing the folder's choice of source", err)
            )
            self.folder_pixel_size_failure_label.setVisible(True)
            return
        if settled_by_it:
            self._read_open_image_pixel_size_again()
        self.refresh_folder_pixel_size_controls()
        self.pixel_size_decisions_changed.emit()

    def set_field_settings_provider(self, provider) -> None:
        """Name where an image's recorded settings are read when it is opened from its files.

        ``provider`` is given the image's channel files and returns the
        :class:`ciliascope.io.field_settings.FieldSettings` the open folder
        records for an image it holds no package of, or ``None``. The
        image is opened with the pixel size and channel stains a person
        decided for it there.
        """

        self._field_settings_provider = provider

    def _recorded_field_settings(self, source_paths):
        """The settings the open folder records for the image with these files, if any."""

        provider = getattr(self, "_field_settings_provider", None)
        if provider is None or not source_paths:
            return None
        return provider(tuple(source_paths))

    def _apply_kept_pixel_size(self, kept: KeptPixelSize) -> None:
        """Put back a pixel size a person entered for the image, with what it was compared with.

        ``kept`` is the value as the folder records it for the image, in its
        package or its record of settings.
        """

        if not self.apply_loaded_pixel_size(
            pixel_size_um=float(kept.pixel_size_um),
            pixel_size_um_source="user_supplied",
        ):
            return
        # Applying the value drops cross-check evidence, as for a value newly
        # entered; this one was entered before, and what it was compared
        # with then is recorded with it.
        self.state.pixel_size.set_cross_checked_sources(
            kept.cross_checked_sources, dict(kept.stated_um_per_px)
        )
        self.state.pixel_size.set_drift_warning(kept.drift_um_per_px)
        # The record names what the value was compared with and what that
        # source stated then, which is the value the person was shown beside
        # the typed one; the caption under the field names it again. With no
        # stated value recorded, the caption reads the files as it does for
        # an image opened from its package.
        stated = dict(kept.stated_um_per_px)
        source = next(
            (
                source
                for source in kept.cross_checked_sources
                if source in stated and source != "user_supplied"
            ),
            None,
        )
        if source is not None:
            self._set_aside_pixel_size = (
                self._open_image_file_paths(),
                float(stated[source]),
                _set_aside_lead(source),
            )
        self._refresh_set_aside_caption()

    def pixel_size_decisions(self) -> dict:
        """Every pixel-size decision for the open folder's images, as the dock holds it now.

        The stored decisions and, over them, the decision the open image's
        pixel size in use stands for. The open image's package is written some moments after a
        change, so a folder run planned in between would otherwise take the
        package's earlier decision: a value typed and kept is a
        :class:`KeptPixelSize` here at once, and an image whose pixel size
        in use is read from its files with no decision of its own behind it
        (none, or a source chosen for the folder, which the folder's
        record holds) has the stored one dropped. An open image with no
        pixel size in use changes nothing.
        """

        provider = getattr(self, "_stored_pixel_size_decisions", None)
        stored = dict(provider()) if provider is not None else {}
        decisions = dict(stored)
        first_path = (
            self._open_image_first_file()
            if getattr(self, "_folder_survey", None) is not None
            else None
        )
        pixel_size = self.state.pixel_size
        if first_path is not None and pixel_size.value is not None and pixel_size.source:
            live = recorded_pixel_size_decision(
                float(pixel_size.value),
                str(pixel_size.source),
                tuple(pixel_size.cross_checked_sources or ()),
                pixel_size.drift_warning_um_per_px,
                pixel_size.cross_checked_stated_um_per_px,
            )
            key = pixel_size_decision_key(first_path)
            if live is None or self.pixel_size_follows_the_folders_choice():
                decisions.pop(key, None)
            else:
                decisions[key] = live
        return decisions

    def _open_image_first_file(self) -> Path | None:
        """The first channel file of the open image, under which its decisions are kept.

        For an image of the open folder this is the folder's own first file
        for it. The identity of an image restored from its package names
        made-up per-channel files (``<sample id>--C00.tif``), which are not
        the key a folder run looks its decision up by, so the folder's
        record of the image is read instead. ``None`` with no image open.
        """

        survey = getattr(self, "_folder_survey", None)
        index = getattr(self, "_fov_index", None)
        if (
            survey is not None
            and isinstance(index, int)
            and 0 <= index < len(survey.fov_groups)
            and survey.fov_groups[index].paths
        ):
            return Path(survey.fov_groups[index].paths[0])
        paths = tuple(self.state.identity.source_paths or ())
        return Path(paths[0]) if paths else None

    def _reported_out_of_range_pixel_size(self) -> PixelSizeCalibration | None:
        """The value the open image states when it is outside the accepted range."""

        if self._out_of_range_pixel_size is None:
            return None
        if tuple(self.state.identity.source_paths or ()) != self._out_of_range_pixel_size_paths:
            return None
        return self._out_of_range_pixel_size

    def _unreadable_pixel_size_of_open_image(self) -> CiliaScopeError | None:
        """Why the open image's pixel-size metadata cannot be read, when it cannot.

        The reason a folder run gives for leaving the image out
        (:func:`pixel_size_unavailable`), read when the image was opened
        with no value kept for it. ``None`` for an image whose metadata was
        read.
        """

        unreadable = getattr(self, "_unreadable_pixel_size", None)
        if unreadable is None:
            return None
        paths, reason = unreadable
        if tuple(self.state.identity.source_paths or ()) != tuple(paths):
            return None
        return reason

    def _unresolved_pixel_size_conflict_text(self) -> str | None:
        """The prompt for an image whose sources disagree and nobody chose between them.

        The question that offers the values was dismissed, so the image has
        no pixel size and the conflict is still open. The prompt names each
        source with its value and says how it is settled here: by entering
        the pixel size. ``None`` when the open image has no such conflict.
        """

        conflict = self._unresolved_pixel_size_conflict
        if conflict is None or not self.state.pixel_size.conflict_unresolved:
            return None
        paths, calibrations = conflict
        if tuple(self.state.identity.source_paths or ()) != tuple(paths):
            return None
        values = " and ".join(
            f"{out_of_range_statement_subject(cal.source)} "
            f"{float(cal.pixel_size_um):.6g} µm/px"
            for cal in calibrations
        )
        return f"The pixel size is not settled: {values}. Enter the pixel size."

    def _reported_stored_out_of_range_statement(self) -> str | None:
        """What the open image's saved sample records, when that is outside the range."""

        if self._stored_out_of_range_statement is None:
            return None
        if tuple(self.state.identity.source_paths or ()) != self._stored_out_of_range_paths:
            return None
        return self._stored_out_of_range_statement

    def set_folder_reading_pending_provider(self, provider) -> None:
        """Name who says whether a folder's image files are being read away from the UI thread.

        ``provider(survey)`` is true while ``survey``'s image files are
        still being read elsewhere for the folder's plan. The controls for
        the folder's pixel size stay hidden until then, and the dock
        refreshes them once the files are read.
        """

        self._folder_reading_pending = provider

    def set_folder_pixel_sizes(self, sizes: tuple[tuple[float, int], ...]) -> None:
        """Mark the folder's pixel size when the open folder's images are at more than one.

        ``sizes`` are the distinct pixel sizes the folder's images will be
        measured at, each with how many images
        (:meth:`ciliascope.cohort.session.CohortSession.distinct_pixel_sizes`).
        With two or more the tag under the folder's field says how many,
        its tooltip listing the first twenty with their image counts
        (:meth:`refresh_folder_pixel_size_controls`).
        """

        self._folder_pixel_sizes = tuple(sizes)
        self.refresh_folder_pixel_size_controls()

    def _refresh_typical_pixel_size_action(self) -> None:
        """Name, on the Sample block's filled action, the typical value it records."""

        accept = self.use_pixel_size_suggestion_button
        # No typical value is chosen until a person picks one, and the
        # action cannot record a pixel size before that. Once a row is
        # chosen the action names the value it records.
        chosen = self.pixel_size_suggestions_combo.chosen_value_text()
        accept.setEnabled(chosen is not None)
        if chosen is None:
            accept.setText(USE_TYPICAL_PIXEL_SIZE_TEXT)
            accept.setToolTip(_CHOOSE_TYPICAL_PIXEL_SIZE_HINT)
            return
        accept.setText(f"Use {chosen}")
        accept.setToolTip("")

    def _apply_selected_suggestion(self) -> None:
        # Nothing is recorded while the list is on its placeholder: a
        # catalog value becomes the pixel size only when a person chose it.
        value = self.pixel_size_suggestions_combo.chosen_value_um()
        if value is None or value <= 0:
            return
        # Apply the chosen value through the canonical user-supplied path
        # so the spinbox, source label, and shared state all update in
        # one step. The spinbox edit signal is fine here because the
        # value is exactly what the user picked.
        self.apply_loaded_pixel_size(
            pixel_size_um=value,
            pixel_size_um_source="user_supplied",
        )
        # Override the apply_loaded_pixel_size transition's apply_edited
        # write with apply_suggestion: the catalog-click path lands the
        # value in the suggestion-applied slot rather than the typed
        # slot, which is the provenance distinction the state machine
        # exists to carry. Both arms resolve any conflict and both
        # report ``user_supplied`` source, so the export-facing fields
        # written above remain correct.
        self.state.pixel_size.apply_suggestion(pixel_size_um=value)
        self.pixel_size_suggestion_applied.emit(value)
        # Once applied, the recovery UI hides; the user can still edit
        # the value through the spinbox if they picked the wrong
        # suggestion.
        self._show_pixel_size_recovery_ui(False)
        self._refresh_pixel_size_detected_controls()

    def _refresh_pixel_size_detected_controls(self) -> None:
        # Whether the open image takes the folder's value can change with
        # every change of its own value.
        self.refresh_folder_pixel_size_controls()
        state = self.state.pixel_size.state
        loaded_um = state.loaded_exact_um
        current_um = state.current_exact_um()
        if loaded_um is None or state.loaded_source is None:
            self.detected_pixel_size_caption.setVisible(False)
            self.use_detected_pixel_size_button.setVisible(False)
            self._refresh_set_aside_caption()
            return
        self.detected_pixel_size_caption.setText("")
        self.detected_pixel_size_caption.setVisible(False)
        self._refresh_set_aside_caption()
        # A cleared field holds no pixel size while the detected one is
        # still known; the restore action is then the way back to it.
        cleared = self.state.pixel_size.value is None
        show_restore = cleared or (
            current_um is not None
            and abs(float(current_um) - float(loaded_um)) > 1e-12
        )
        self.use_detected_pixel_size_button.setVisible(show_restore)
        self.use_detected_pixel_size_button.setEnabled(
            show_restore and not state.conflict_unresolved
        )
        if state.loaded_source == FOLDER_PIXEL_SIZE_SOURCE:
            self.use_detected_pixel_size_button.setText(
                f"Use the folder's value ({pixel_size_value_text(float(loaded_um))} µm/px)"
            )
            self.use_detected_pixel_size_button.setToolTip("")
            return
        self.use_detected_pixel_size_button.setText(
            f"Use file value ({pixel_size_value_text(float(loaded_um))} µm/px)"
        )
        self.use_detected_pixel_size_button.setToolTip(
            "The image's files state more than one pixel size; enter the right one."
            if state.conflict_unresolved
            else ""
        )

    def _use_detected_pixel_size(self) -> None:
        state = self.state.pixel_size.state
        loaded_um = state.loaded_exact_um
        loaded_source = state.loaded_source
        if loaded_um is None or loaded_source is None:
            return
        if state.conflict_unresolved:
            self._refresh_pixel_size_detected_controls()
            return
        self.apply_loaded_pixel_size(
            pixel_size_um=float(loaded_um),
            pixel_size_um_source=loaded_source,
        )
        self.state.pixel_size.revert_to_loaded()
        self._refresh_pixel_size_detected_controls()
    def _clear_pixel_size_drift_warning_row(self) -> None:
        """Tear down a previously rendered drift-warning row.

        Called at the start of every dispatcher pass so a prior load's
        warning does not bleed into a subsequent ``verdict="agreement"``
        load.
        """

        if self._pixel_size_drift_warning_row is None:
            self.pixel_size_drift_warning_container.setVisible(False)
            return
        self._pixel_size_drift_warning_layout.removeWidget(
            self._pixel_size_drift_warning_row
        )
        self._pixel_size_drift_warning_row.setParent(None)
        self._pixel_size_drift_warning_row.deleteLater()
        self._pixel_size_drift_warning_row = None
        self.pixel_size_drift_warning_container.setVisible(False)
    def _summon_pixel_size_drift_warning_row(
        self, probe_result: PixelSizeProbeResult
    ) -> None:
        """Render the cross-source drift warning row for a warning verdict.

        Reads display values from the dispatcher's
        :class:`PixelSizeProbeResult`, never from a UI control, so
        the row's text matches the dispatcher's actual decision.
        """

        if probe_result.resolved is None:
            return
        if probe_result.drift_warning_absolute_um_per_px is None:
            return
        resolved_source = probe_result.resolved.source
        resolved_label = _SOURCE_LABEL.get(resolved_source, resolved_source)
        probes = tuple(
            CrossSourceDriftProbe(
                source=cal.source,
                display_label=_SOURCE_LABEL.get(cal.source, cal.source),
                pixel_size_um=float(cal.pixel_size_um),
                encoding_precision_um_per_px=float(
                    precision.half_unit_absolute_um_per_px
                ),
            )
            for cal, precision in zip(
                probe_result.calibrations,
                probe_result.encoding_precisions,
                strict=True,
            )
        )
        self._clear_pixel_size_drift_warning_row()
        row = CrossSourceDriftWarningRow(
            resolved_source_label=resolved_label,
            resolved_pixel_size_um=float(probe_result.resolved.pixel_size_um),
            drift_um_per_px=float(probe_result.drift_warning_absolute_um_per_px),
            probes=probes,
            parent=self.pixel_size_drift_warning_container,
        )
        self._pixel_size_drift_warning_layout.addWidget(row)
        self._pixel_size_drift_warning_row = row
        self.pixel_size_drift_warning_container.setVisible(True)
    def _summon_pixel_size_conflict_dialog(
        self,
        *,
        calibrations: tuple[PixelSizeCalibration, ...],
        image_path: Path | None,
    ) -> tuple[str, float] | None:
        """Open the conflict dialog modally; return the user's pick or None.

        ``calibrations`` are the sources that conflict, each with its
        value. Each becomes a row in the dialog; the user either uses one
        value (returning ``(source, pixel_size_um)``) or decides later
        (returning ``None``, and the image has no pixel size). For an image
        of a folder the dialog says that the source used is chosen for the
        folder's other images too.
        """

        rows = tuple(
            PixelSizeConflictRow(
                source=cal.source,
                display_label=_SOURCE_LABEL.get(cal.source, cal.source),
                pixel_size_um=float(cal.pixel_size_um),
            )
            for cal in calibrations
        )
        dialog = PixelSizeConflictDialog(
            rows, settles_folder=self._folder_choice_recordable(), parent=self
        )
        picked: list[tuple[str, float]] = []

        def _record(source: str, pixel_size_um: float) -> None:
            picked.append((source, float(pixel_size_um)))

        dialog.calibration_applied.connect(_record)
        accepted = dialog.exec_()
        if not accepted or not picked:
            return None
        return picked[-1]

    def _name_unused_sources_in_details(
        self, probe_result: PixelSizeProbeResult | None
    ) -> None:
        """Add how the value was obtained, and what was not used, to the source details.

        A value derived from what its source writes (an OME block whose X and
        Y pixel sizes its converter divided by the pixel count) says so
        first. Every statement that was not used (a sidecar that could not
        be used, a value outside the accepted range) is then named once, in
        the source tooltip of the Pixel size row, under a "Not used:" line below the
        source that was used. The resolver words each of those as a whole
        sentence, and puts a value it set aside for being out of range among
        them whenever another source supplied the value in use, so the
        sentences are shown as written.
        """

        if probe_result is None:
            return
        lines = list(probe_result.notices)
        if probe_result.sidecar_problems:
            lines.append("Not used:")
            lines.extend(probe_result.sidecar_problems)
        self._pixel_size_source_details_text += "".join(f"\n{line}" for line in lines)

    def _apply_pixel_size_probe_result(
        self,
        probe_result: PixelSizeProbeResult,
        *,
        state_seed: PixelSizeState | None = None,
    ) -> None:
        """Write a resolved probe result through the calibration helpers.

        Sets ``state.pixel_size.probe_result`` (consumed by the
        drift-warning row) and the registry-owned cross-check fields
        (consumed by the export gate). Both writes precede the
        calibration helpers so any downstream side effect sees the
        dispatcher's decision in its final shape.

        ``state_seed`` is the :class:`PixelSizeState` the result seeds
        (:func:`~ciliascope.io.calibration.pixel_size_policy.pixel_size_state_seed`):
        the resolved probe's precision and the verdict already mapped onto
        the lifecycle shape, so the section adopts it rather than
        rebuilding the equivalent state from the calibration writes below.
        Without one an agreement seed is derived from the resolved
        calibration, so the state slot still tracks the active value.
        """

        # Evidence kept aside from before an earlier typing belongs to the
        # value that was in use then, not to this one.
        self._evidence_before_typing = None
        self.state.pixel_size.set_probe_result(probe_result)
        self.state.pixel_size.set_cross_checked_sources(
            probe_result.cross_checked_sources,
            probe_result.cross_checked_stated_um_per_px,
        )
        self.state.pixel_size.set_drift_warning(
            probe_result.drift_warning_absolute_um_per_px
        )
        resolved = probe_result.resolved
        if resolved is None:
            self.reset_calibration(message="no calibration")
            return
        self.apply_calibration(resolved)
        self._name_unused_sources_in_details(probe_result)
        self._show_pixel_size_source_details()
        if state_seed is None:
            # An agreement-verdict state from the resolved calibration; the
            # precision is the resolved probe's parsed half-unit.
            precision = (
                probe_result.encoding_precisions[0]
                if probe_result.encoding_precisions
                else None
            )
            state_seed = self.state.pixel_size.state.apply_loaded(
                pixel_size_um=float(resolved.pixel_size_um),
                source=resolved.source,
                precision=precision,
                verdict="agreement",
            )
        self.state.pixel_size.adopt_state(state_seed)
    def _discover_and_apply_pixel_size_calibration(
        self, loaded
    ) -> None:
        """Resolve calibration using the file reader's metadata error when available."""

        self._discover_pixel_size_of_files(
            tuple(loaded.source_paths),
            unavailable=getattr(loaded, "pixel_size_unavailable", None),
        )

    def _folder_choice_recordable(self) -> bool:
        """Whether a source chosen in a conflict is recorded for the open folder.

        It is while a folder of several images is open whose record can
        hold the choice, and no folder run is writing it.
        """

        ports = getattr(self, "_folder_pixel_size_ports", None)
        survey = getattr(self, "_folder_survey", None)
        return (
            ports is not None
            and ports.record_chosen_sources is not None
            and survey is not None
            and not survey.single_fov
            and not self._folder_run_busy()
        )

    def _image_pixel_size(
        self,
        source_paths: tuple[Path, ...],
        decision=None,
        *,
        chosen: FolderChosenSources | None = None,
        statement=None,
        unavailable: CiliaScopeError | None = None,
    ) -> ImagePixelSize:
        """The pixel size of the image with these files, in the one order of decisions.

        :func:`~ciliascope.io.calibration.image_pixel_size.image_pixel_size`
        with what this tab knows: ``decision``, the one the folder records
        for the image alone; the folder's pixel size and the sources chosen
        for its conflicts (``chosen`` in their place when given), from the
        folder's ports; the conventions in force; and the
        ``annotation.yaml`` delivered with the sample. ``statement`` is what
        the files state when it was read already, and ``unavailable`` why
        their metadata cannot be read when that was found already. Raises
        what reading the files raises, or ``unavailable``, when their
        metadata cannot be read and no value was kept for the image.
        """

        paths = tuple(Path(path) for path in source_paths)
        ports = getattr(self, "_folder_pixel_size_ports", None)
        if chosen is None and ports is not None:
            chosen = ports.read_chosen_sources()
        active_conventions = getattr(self, "_active_conventions_list", None)
        return image_pixel_size(
            paths,
            None if decision is None or not paths else {pixel_size_decision_key(paths[0]): decision},
            folder_pixel_size=None if ports is None else ports.read(),
            folder_chosen_sources=chosen,
            channel_conventions=(
                tuple(active_conventions()) if callable(active_conventions) else None
            ),
            annotation_manifest=getattr(self, "_pending_annotation_manifest", None),
            statement=statement,
            unavailable=unavailable,
        )

    def _stored_decision_for_image(self, source_paths: tuple[Path, ...]):
        """What the open folder records about the pixel size of the image with these files.

        The entry its stored decisions hold for the image
        (:meth:`set_stored_pixel_size_decisions_provider`): from the image's
        package once one is written, a value entered for it and kept or the
        source it took where its sources were compared; before that, from
        its record of settings, or the folder's value. ``None`` with no
        folder open and for an image with no entry.
        """

        provider = getattr(self, "_stored_pixel_size_decisions", None)
        if provider is None or not source_paths:
            return None
        return provider().get(pixel_size_decision_key(Path(source_paths[0])))

    def _discover_pixel_size_of_files(
        self,
        source_paths: tuple[Path, ...],
        *,
        unavailable: CiliaScopeError | None = None,
    ) -> None:
        """Put in use the pixel size of the image with these files, as opening it does.

        The order of decisions is the core's
        (:meth:`_image_pixel_size`): a value kept for the image, the
        folder's value, the files' own, a source chosen for the image, the
        sources chosen for the folder. What the folder records for the image
        is read from its package once it has one, so an image saved with a
        source it took is not asked again. Sources that conflict with
        nothing to settle them are put to the person; the source used is
        recorded for the folder when a folder is open
        (:meth:`_settled_by_pick`). Metadata that cannot be read, with no
        value kept for the image, leaves it with no pixel size, and the
        prompt for one says why: ``unavailable``, the reason the read of the
        files found, which spares reading them again, or else the reason
        reading them now gives (:func:`pixel_size_unavailable`). The image
        is still shown, and a value entered for it is kept for it. A file
        that can no longer be read at all (moved, deleted or locked since
        the image was opened) leaves the image with no pixel size, and the
        Source error line says what became of the file.
        """

        source_paths = tuple(source_paths)
        self._clear_pixel_size_drift_warning_row()
        self.state.pixel_size.set_probe_result(None)
        self.state.pixel_size.set_cross_checked_sources(())
        self.state.pixel_size.set_drift_warning(None)
        # Clear any prior load's state-machine slot through the policy
        # module's reset, mirroring the flat conflict-unresolved flag
        # at the same time.
        self.state.pixel_size.reset()
        self._pixel_size_settled_by = None
        self._out_of_range_pixel_size = None
        self._out_of_range_pixel_size_paths = ()
        self._stored_out_of_range_statement = None
        self._stored_out_of_range_paths = ()
        self._unresolved_pixel_size_conflict = None
        self._unreadable_pixel_size = None
        self.state.pixel_size.set_stated_by_channel({})
        self._channel_statements_read_from = source_paths

        # What a person decided for this image: a value entered by hand, or
        # a source chosen among conflicting ones.
        decision = self._stored_decision_for_image(source_paths)
        try:
            try:
                settled = self._image_pixel_size(
                    source_paths, decision, unavailable=unavailable
                )
            except UnreadableImageFile:
                raise
            except CiliaScopeError as err:
                if err.code is not CiliaScopeErrorCode.PIXEL_SIZE_UNAVAILABLE:
                    raise
                reason = err
            except (ValueError, LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
                # Says what of the files cannot be read, and raises
                # UnreadableImageFile for a file that cannot be read at all.
                reason = pixel_size_unavailable(source_paths, err)
            else:
                reason = None
        except UnreadableImageFile as err:
            self.reset_calibration(message="no calibration")
            self.error_label.setText(user_facing_failure("Reading the pixel size", err))
            return
        if reason is not None:
            self._unreadable_pixel_size = (source_paths, reason)
            self.reset_calibration(message="no calibration")
            return
        # What each channel file states is recorded with the image, so the
        # package saved from it and a measurement of it carry the record.
        self.state.pixel_size.set_stated_by_channel(dict(settled.stated_by_channel))
        if settled.conflict is not None:
            conflict = settled.conflict
            probes = () if settled.statement.probes is None else settled.statement.probes.probes
            calibrations = tuple(
                next(cal for cal, _precision in probes if cal.source == entry["source"])
                for entry in conflict.context.get("calibrations") or ()
            )
            pick = self._summon_pixel_size_conflict_dialog(
                calibrations=calibrations,
                image_path=source_paths[0] if source_paths else None,
            )
            if pick is None:
                # Record the unresolved-conflict state for the export
                # gate. ``reset_calibration`` does not touch this flag
                # because cleared-calibration on its own (e.g., a load
                # that found no probes) is not a conflict. The values in
                # conflict are kept so the prompt can go on naming them.
                self._unresolved_pixel_size_conflict = (source_paths, calibrations)
                self.reset_calibration(message="no calibration")
                self.state.pixel_size.mark_conflict_unresolved()
                return
            settled = self._settled_by_pick(source_paths, decision, settled, pick)
        self._apply_image_pixel_size(settled, source_paths)

    def _settled_by_pick(
        self,
        source_paths: tuple[Path, ...],
        decision,
        settled: ImagePixelSize,
        pick: tuple[str, float],
    ) -> ImagePixelSize:
        """The image's pixel size once a person chose ``pick`` among its conflicting sources.

        In an open folder the source is added to the end of the sources
        chosen for the folder, which every image of the folder whose sources
        conflict follows; the image is settled by it, and the folder is
        planned again. Otherwise,
        or when the folder's record cannot be written (said under the
        folder's value), the choice is the image's own. The image's files
        are not read again.
        """

        source, pixel_size_um = pick
        if self._folder_choice_recordable():
            # Appended to the sources chosen before, which settle the
            # conflicts they settled as before: the person is asked only
            # where none of them is among the image's conflicting sources.
            earlier = self._folder_pixel_size_ports.read_chosen_sources()
            chosen = (
                FolderChosenSources((str(source),))
                if earlier is None
                else earlier.with_source(str(source))
            )
            try:
                self._folder_pixel_size_ports.record_chosen_sources(chosen)
            except (OSError, ValueError) as err:
                self.folder_pixel_size_failure_label.setText(
                    user_facing_failure("Saving the folder's choice of source", err)
                )
                self.folder_pixel_size_failure_label.setVisible(True)
            else:
                # The folder is planned again once the image is open, so the
                # images the choice settles leave the list of those a run
                # leaves out.
                QTimer.singleShot(0, self._announce_pixel_size_decisions_changed)
                settled_for_folder = self._image_pixel_size(
                    source_paths, decision, chosen=chosen, statement=settled.statement
                )
                if settled_for_folder.settled_by is not None:
                    return settled_for_folder
        return self._image_pixel_size(
            source_paths,
            ChosenPixelSize(source=str(source), pixel_size_um=float(pixel_size_um)),
            statement=settled.statement,
        )

    def _announce_pixel_size_decisions_changed(self) -> None:
        if isalive(self):
            self.refresh_folder_pixel_size_controls()
            self.pixel_size_decisions_changed.emit()

    def _apply_files_result(
        self, result: PixelSizeProbeResult, source_paths: tuple[Path, ...]
    ) -> None:
        """Put a resolver's result in use: its value, the sources it set aside, the drift row."""

        if result.out_of_range is not None:
            # Whatever source stated it, a value outside the accepted range
            # was set aside by the resolver; the prompt names it.
            self._out_of_range_pixel_size = result.out_of_range
            self._out_of_range_pixel_size_paths = source_paths
        if result.verdict == "warning":
            self._summon_pixel_size_drift_warning_row(result)
        self._apply_pixel_size_probe_result(result, state_seed=pixel_size_state_seed(result))

    def _apply_image_pixel_size(
        self,
        settled: ImagePixelSize,
        source_paths: tuple[Path, ...],
    ) -> None:
        """Put the image's settled pixel size in use, with what its files state beside it.

        A kept value and the folder's value go in over the files' own
        result, which is applied first where the files resolve, so the
        value the files state stays known to the field. A value from the
        files or a chosen source carries the decision that settled it,
        which its source indicator shows. Without a value the image is
        left with none.
        """

        statement = settled.statement
        files_result = None if statement is None else statement.result
        if settled.settled_by == "kept_for_image":
            assert settled.kept is not None
            if files_result is not None:
                self._apply_files_result(files_result, source_paths)
            self._apply_kept_pixel_size(settled.kept)
            return
        if settled.settled_by == "folder_value":
            if files_result is not None:
                self._apply_files_result(files_result, source_paths)
            self._apply_folder_pixel_size_taken(settled.folder_taken)
            return
        if settled.result is not None:
            # A value from the files or from a source chosen in a conflict,
            # or files that state no usable value.
            self._pixel_size_settled_by = settled.settled_by
            self._apply_files_result(settled.result, source_paths)
            return
        # Channel files that disagree give no value; the image is open with
        # no pixel size, as one whose files state none.
        self.reset_calibration(message="no calibration")
