"""Keep the loaded folder's cohort store in step with the live field.

The loaded folder is the working unit: every field the user predicts or edits
is written into the folder's cohort store as a package, so the image list, a
folder-wide measure, and a later session all read one canonical copy. This
coordinator owns when that write happens and what it records:

* the first hand edit on a field is written at once, so the image list and
  the Measure-all gate reflect it immediately; later events in the same paint
  burst coalesce into one write after the stroke settles;
* a prediction or derived relationship refresh is written without flagging
  the field edited, so a background pass may still refine it;
* a write that cannot be made (missing provenance, an I/O error) stays
  pending and blocks navigation away from the field, because the live state
  is then the only truthful copy;
* every change invalidates the folder's recorded measurement runs, so
  Compare never offers numbers computed from masks that no longer exist.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ciliascope.cohort.measured_cohort_ledger import (
    WithdrawnMeasurementRuns,
    reinstate_withdrawn_measurement_runs,
    withdraw_measurement_runs_for_experiment,
)
import yaml

from ciliascope.cohort import ImageChannelLabels
from ciliascope.cohort.session import CohortSession
from ciliascope.cohort.snapshot_package import snapshot_channels
from ciliascope.contracts.basal_body_recipes import (
    centrosome_suggestions_lack_a_centrosome_channel,
)
from ciliascope.contracts.sample_package_errors import record_naming_absent_object
from ciliascope.contracts.sample_package_errors import (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.contracts.sample_package_refusal import SAMPLE_PACKAGE_LOAD_ERRORS
from ciliascope.errors import CiliaScopeError
from ciliascope.io.calibration.pixel_size_probes import FOLDER_PIXEL_SIZE_SOURCE
from ciliascope.io.field_settings import FieldSettings
from ciliascope.io.folder_run_layout import field_record_is_edited
from ciliascope.io.calibration.pixel_size_policy import pixel_size_requirement
from ciliascope.io.workspace.working_annotations import detach_snapshot_for_memory
from ciliascope_napari.shared.copy.failure_text import (
    refused_while_in_use,
    user_facing_failure,
)
from ciliascope_napari.shell.refused_save_retry import RefusedSaveRetry

# A brush burst fires many content events; the package rewrite waits until the
# stroke has been quiet this long.
COHORT_WRITE_COALESCE_MS = 250

# What the footer says when channel stains named for an image while its
# package could not be written find a package that cannot take them.
CHANNEL_STAINS_NOT_KEPT = "Channel stains named for an image could not be kept with its masks."

# What the footer and the Masks tab say while the image on the canvas has a
# stored package that could not be read. The footer lines are one short
# sentence each because the footer shows a single line; the Masks tab carries
# the whole reason.
STORED_MASKS_NOT_SHOWN_FOOTER = "Not saved: stored masks not shown."
# What reading a stored package raises for one that cannot be read: the
# package loader's declared errors, the YAML parser's error for a manifest
# that is not YAML, a missing array, and a file-system failure.
_PACKAGE_READ_ERRORS: tuple[type[BaseException], ...] = (
    *SAMPLE_PACKAGE_LOAD_ERRORS,
    yaml.YAMLError,
    KeyError,
    OSError,
    CiliaScopeError,
)

# What putting an already read package on the canvas raises because of the
# package: its own integrity and semantic refusals, and a file-system
# failure. Its arrays were read and hash-checked by the read above, so a
# KeyError, TypeError or plain ValueError from this step is a fault in the
# plugin, not a damaged package, and is not reported as one.
_PACKAGE_APPLY_ERRORS: tuple[type[BaseException], ...] = (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
    CiliaScopeError,
    OSError,
)

STORED_MASKS_UNREADABLE_FOOTER ="Stored masks could not be read."
# The footer's short form of a refused folder write; its tooltip and the line
# under the image list carry the reason, which opens with the same words and
# a colon.
WRITE_REFUSED_OPENING = "Image not saved to the run"
WRITE_REFUSED_FOOTER = f"{WRITE_REFUSED_OPENING}."
# The footer line after an image was left with its masks out of the folder.
MASKS_KEPT_IN_WORKING_COPY_FOOTER = "Masks kept in the saved draft."


@dataclass(frozen=True)
class LeftOutOfFolder:
    """The words for what the folder could not store of an image that is being left.

    One set for each thing an image can hold that the folder lacks: masks,
    the declaration that the image has no cilia, or both. The question
    asked on leaving, its Leave button and the footer line afterwards all
    take their words from the same set, so they name the same thing.
    """

    title: str
    # The opening of the cause sentence, up to "to the folder"; ``{image}``
    # is the image's name.
    not_saved: str
    informative: str
    leave_button: str
    footer: str


_MASKS_LEFT_OUT = LeftOutOfFolder(
    title="Masks not saved to the run",
    not_saved="The masks on {image} are not saved to the run",
    informative=(
        "Masks left out of the run stay in this image's saved draft; "
        "“Restore saved draft…” in Masks brings them back."
    ),
    leave_button="Leave, keep masks in the saved draft",
    footer=MASKS_KEPT_IN_WORKING_COPY_FOOTER,
)
_DECLARATION_LEFT_OUT = LeftOutOfFolder(
    title="Declaration not saved to the run",
    not_saved="The declaration that {image} has no cilia is not saved to the run",
    informative=(
        "A declaration left out of the run stays in this image's saved draft; "
        "“Restore saved draft…” in Masks brings it back."
    ),
    leave_button="Leave, keep the declaration in the saved draft",
    footer="Declaration kept in the saved draft.",
)
_MASKS_AND_DECLARATION_LEFT_OUT = LeftOutOfFolder(
    title="Masks and declaration not saved to the run",
    not_saved=(
        "The masks on {image} and the declaration that it has no cilia are not saved "
        "to the run"
    ),
    informative=(
        "Masks and a declaration left out of the run stay in this image's saved "
        "draft; “Restore saved draft…” in Masks brings them back."
    ),
    leave_button="Leave, keep both in the saved draft",
    footer="Masks and declaration kept in the saved draft.",
)


def left_out_of_folder(
    *, masks_present: bool, declared_no_cilia: bool, masks_erased: bool = False
) -> LeftOutOfFolder:
    """The words for what an image holds that the folder could not store.

    ``masks_present`` is whether a mask on the canvas carries any object,
    and ``declared_no_cilia`` whether the person confirmed that the image
    has no cilia. An image with an empty mask and that confirmation holds
    only a declaration, and calling it "masks" would tell the person that
    something they never drew is at stake. An image with neither is named
    as masks: what the folder lacks is then an empty mask.

    ``masks_erased`` is whether the canvas carries no object while the
    folder's package of the image still holds some. The erasure is then a
    mask change the folder lacks, so it is named as masks, with a cause and
    a note that say the masks were erased and not that they were drawn.
    """

    if masks_erased and not masks_present:
        named = _MASKS_AND_DECLARATION_LEFT_OUT if declared_no_cilia else _MASKS_LEFT_OUT
        kept = "the erased state and the declaration" if declared_no_cilia else "the erased state"
        return replace(
            named,
            not_saved=(
                "The erasing of the masks on {image} and the declaration that it has no "
                "cilia are not saved to the run"
                if declared_no_cilia
                else "The erasing of the masks on {image} is not saved to the run"
            ),
            informative=(
                "The run keeps the masks as they were. This image's saved draft holds "
                f"{kept}; “Restore saved draft…” in Masks brings "
                f"{'them' if declared_no_cilia else 'it'} back."
            ),
        )
    if declared_no_cilia and masks_present:
        return _MASKS_AND_DECLARATION_LEFT_OUT
    if declared_no_cilia:
        return _DECLARATION_LEFT_OUT
    return _MASKS_LEFT_OUT

# What the refused folder write says of an image that has nuclei and no
# cilium mask; it follows "Image not saved to the run: ".
NUCLEI_ALONE_NOT_SAVED = (
    "Its cilia have not been found or drawn yet. "
    "The nuclei are kept in the saved draft."
)
# The same for a nucleus prediction that found none, and for an image whose
# empty nucleus mask holds nothing at all.
NO_NUCLEUS_FOUND_NOT_SAVED = (
    "Its cilia have not been found or drawn yet. "
    "The nucleus search, which found none, is kept in the saved draft."
)
NO_CILIA_YET = "Its cilia have not been found or drawn yet."
# An image holding basal-body suggestions read from a centrosome stain, with no
# channel named as a centrosome stain; the Save tab names the same gap. Naming
# the channel, or discarding the suggestions where the image has no such stain,
# lets the write succeed. Kept within the image list banner's 220 characters.
CENTROSOME_CHANNEL_MISSING = (
    "No channel is named as the centrosome stain its basal-body suggestions were "
    "read from. Name it on the Load images tab, or use Discard suggestions in "
    "Masks › Basal bodies."
)

STORED_MASKS_UNREADABLE_NOTICE = (
    "This image's stored masks could not be read, so masks drawn here are not "
    "saved to the run. The session log has the reason."
)


def stored_masks_unreadable_notice(
    error: BaseException | None,
    *,
    restore_offered: bool = False,
    working_copy_falls_short: bool = False,
) -> str:
    """The Masks tab sentence for a stored package that could not be read.

    A package refused because one of its records names an object its mask
    does not hold is named as that: which record, which object, and that
    the package was changed after CiliaSCOPE wrote it, since CiliaSCOPE
    does not store such a record. Any other cause is left to the session
    log. With ``restore_offered`` the image has a working copy, and the
    sentence ends by naming the action that brings it back; without one no
    action is named, because there is none to take. With
    ``working_copy_falls_short`` the image has a working copy that holds
    fewer cilia or nuclei than the folder recorded for it, and the
    sentence says that it cannot replace the stored package: restoring
    it is still possible, but the folder keeps the package.
    """

    refusal = None if error is None else record_naming_absent_object(error)
    if refusal is None:
        if working_copy_falls_short and not restore_offered:
            return (
                "This image's stored masks could not be read, so masks drawn here "
                "are not saved to the run. Its saved draft holds fewer cilia or "
                "nuclei than the run recorded, so it does not replace them."
            )
        if restore_offered:
            return (
                "This image's stored masks could not be read, so masks drawn here "
                "are not saved to the run. “Restore saved draft…” brings back the "
                "saved draft; the session log has the reason."
            )
        return STORED_MASKS_UNREADABLE_NOTICE
    # Two sentences within the banner's length, so that the cause and the
    # consequence are both on the tab and not only in the hover text.
    if working_copy_falls_short and not restore_offered:
        return (
            "This image's stored package was changed outside CiliaSCOPE: "
            f"{refusal.plain_sentence}. The saved draft has fewer objects than "
            "were stored and cannot replace them."
        )
    if restore_offered:
        return (
            "This image's stored package was changed outside CiliaSCOPE: "
            f"{refusal.plain_sentence}. Its masks are not shown; "
            "“Restore saved draft…” brings them back."
        )
    return (
        "This image's stored package was changed outside CiliaSCOPE: "
        f"{refusal.plain_sentence}. Its masks are not shown, and masks drawn "
        "here are not saved to the run."
    )


@dataclass(frozen=True)
class _HeldChannelLabels:
    """A channel change named on an image with masks, waiting until its package can be written.

    ``labels`` are taken by the image's files, so they reach whichever
    package of the image is in place when they are written.
    ``canvas_replaced`` says the canvas was given the image's package again
    since (a folder run found its objects again), so the canvas no longer
    shows the change.
    """

    sample_id: str
    session: CohortSession
    labels: ImageChannelLabels
    canvas_replaced: bool = False


def _same_folder(session: CohortSession | None, other: CohortSession) -> bool:
    """Whether ``session`` is the open folder ``other`` was."""

    return session is not None and session.store.output_dir == other.store.output_dir


def _held_key(session: CohortSession, sample_id: str) -> tuple[str, str]:
    """Identify a pending channel change by output directory and sample ID."""

    return (str(session.store.output_dir), sample_id)


@dataclass(frozen=True)
class CohortFieldPersistencePorts:
    """What the coordinator reads from and drives in the dock."""

    current_session: Callable[[], CohortSession | None]
    current_field_index: Callable[[], int]
    state: Any
    build_snapshot: Callable[[], Any]
    current_source_fingerprint: Callable[[], str | None]
    sample_loader_export_port: Any
    plugin_version: str | None
    present_object_cardinality: Callable[[Any], None]
    measure_section: Callable[[], Any | None]
    compare_section: Callable[[], Any | None]
    image_list: Callable[[], Any | None]
    # Shows ``message`` in the footer for a few seconds; ``full_text`` is the
    # whole sentence when ``message`` is a short form of it.
    set_transient_status: Callable[..., None]
    refresh_folder_views: Callable[[], None]
    cohort_mutation_suppressed: Callable[[], bool]
    suppress_cohort_mutations: Callable[[], AbstractContextManager[Any]]
    inference_running: Callable[[], bool]
    folder_run_busy: Callable[[], bool]
    apply_restored_payload: Callable[[Any], object]
    # The line the footer shows for a few seconds now, or ``None``. A refusal
    # that no longer holds takes its own line down and leaves any other.
    transient_status_text: Callable[[], str | None] = lambda: None
    # Shows a line about what followed an action without hiding the action's
    # own line (a run's result); ``None`` shows it as ``set_transient_status``.
    confirm_transient_status: Callable[..., None] | None = None
    # Shows a sentence in the Masks tab until it is called with ``None``.
    show_stored_masks_notice: Callable[[str | None], None] = lambda _text: None
    # Re-evaluates the stages and actions that wait on masks being present
    # or stored (the Measure stage, its two buttons and their reasons).
    refresh_mask_gates: Callable[[], None] = lambda: None
    # Told the sample id of an image each time its package has been written
    # to the folder. A refused or failed write does not reach it.
    field_written: Callable[[str], None] = lambda _sample_id: None
    # Asks the person what to do when the image is being left and the folder
    # could not store its masks or its declaration of no cilia. Given the
    # refusal sentence; answers ``"leave"`` (go on; what the folder lacks stays
    # in the working copy) or ``"stay"``.
    ask_about_masks_not_in_folder: Callable[[str], str] = lambda _reason: "stay"
    # Whether a mask on the canvas carries any object. With none, an image
    # that was declared to have no cilia holds a declaration and no masks,
    # and the footer line after leaving it says so.
    masks_present: Callable[[], bool] = lambda: True
    # Whether the canvas carries no object while the folder's package of the
    # image still holds some: the person erased every mask and the folder
    # does not have that yet.
    masks_erased: Callable[[], bool] = lambda: False
    # Whether an edit of an object is open on the canvas. Until Done or
    # Cancel the mask is half changed and may be put back as it was, so the
    # folder is not written from it.
    edit_open: Callable[[], bool] = lambda: False
    # Asks what to do with the open edit (save it, discard it, or stay)
    # before what the reason names ("switch FOV", "close the application");
    # True when no edit is open afterwards.
    settle_open_edit: Callable[[str], bool] = lambda _reason: False
    # Whether the canvas holds a change the working copy does not have yet,
    # the change "Discard changes" throws away.
    unsaved_edit_open: Callable[[], bool] = lambda: False
    # The stains the person named for channels of the open image alone, by
    # channel position; stains the folder's confirmation gives every image
    # are left out (they reach the image again from the folder).
    channel_stains_of_image_alone: Callable[[], dict[int, str]] = lambda: {}
    # The channels the person declared not measured for the open image alone,
    # by position; declarations the folder's channel assignment gives every
    # image of the same channel files are left out.
    channels_not_measured_of_image_alone: Callable[[], tuple[int, ...]] = lambda: ()
    # The position of the channel the person named for the open image alone
    # as the one the cilium model reads, ``None`` when none is named or the
    # name is the one the folder's channel assignment gives the image.
    cilium_model_channel_of_image_alone: Callable[[], int | None] = lambda: None


def snapshot_has_annotation(snapshot: Any) -> bool:
    """Whether a snapshot carries any mask worth persisting.

    A field the user only navigated past carries no mask, so it has nothing
    to write to the cohort store; only predicted or edited fields do.
    """

    return any(
        (
            snapshot.cilium_mask is not None,
            snapshot.nucleus_mask is not None,
            snapshot.predicted_cilium_mask is not None,
            snapshot.predicted_nucleus_mask is not None,
            bool(snapshot.cilium_object_masks),
            bool(snapshot.nucleus_object_masks),
            bool(snapshot.cilium_polylines),
        )
    )


class CohortFieldPersistence:
    """Write the live field into the folder's cohort store at the right moments."""

    def __init__(self, *, ports: CohortFieldPersistencePorts, timer: Any) -> None:
        self._ports = ports
        # Single-shot timer that coalesces a hand-edit burst into one write.
        self._timer = timer
        self._timer.setSingleShot(True)
        self._timer.setInterval(COHORT_WRITE_COALESCE_MS)
        self._timer.timeout.connect(self.flush_pending)
        # Starts the timer again after a write Windows refused because
        # another program was reading the workspace folder, so the package
        # is written once that program lets go without waiting for an edit.
        self._refused_retry = RefusedSaveRetry(self._timer)
        # Whether the last folder write failed that way.
        self._write_refused_in_use = False
        # While the canvas holds an edit the working copy lacks: the image,
        # its folder record as it was before the edit's first change to the
        # folder, and the digest of its package manifest then, ``None`` for
        # no package (the package itself is kept by the store). Discarding
        # the edit puts these back.
        self._folder_before_edit: tuple[str, dict | None, str | None] | None = None
        # The folder's measurement runs withdrawn while that edit was open,
        # with the packages they measured; put back when a discard returns
        # the folder to exactly those packages.
        self._runs_withdrawn_in_edit: WithdrawnMeasurementRuns | None = None
        # The field whose live state is newer than its package, and whether
        # that pending write flags the field edited.
        self.pending_sample_id: str | None = None
        self.pending_mark_edited = True
        # The image on the canvas whose whole cilium mask a model found since
        # its package was last written; the write that lands next, whenever
        # that is, records its cilia as found again (see
        # ``cilium_mask_found_whole``).
        self._cilia_found_whole_on: str | None = None
        # The channel changes of images with masks made while their packages
        # could not be written (see ``channel_labels_changed``), one per
        # image, keyed by the image's folder and sample id. Each is kept when
        # its image is left or another folder is opened, until it is written;
        # a later change of the same image replaces only that image's.
        self._held_labels: dict[tuple[str, str], _HeldChannelLabels] = {}
        # Fields flagged edited since this folder was loaded. A later edit on
        # one of them is coalesced instead of rewritten synchronously.
        self.edited_marked: set[str] = set()
        # The image on the canvas whose stored package could not be read, so
        # the canvas shows it from its TIFFs without the stored masks.
        self._unread_sample_id: str | None = None
        # What the reader raised for that package; the notice is worded from it.
        self._unread_error: BaseException | None = None
        # Whether that image had a working copy when it was shown, from
        # before anything was drawn on the canvas that lacks its masks.
        self._unread_restore_offered = False
        # Whether the Masks tab is showing that the stored masks are not on
        # the canvas.
        self._stored_masks_notice_shown = False
        # The sentence of the last refused folder write, until one succeeds,
        # and whether a missing pixel size was its only cause.
        self._write_refusal_reason: str | None = None
        self._refused_for_pixel_size_alone = False
        # The footer line that refusal was shown with.
        self._refusal_footer_line: str | None = None
        # While the person is asked about what the folder lacks: what is being
        # left ("switch FOV", "close the widget", ...), so the answer's
        # consequences can be said in the right words.
        self.leaving_for: str | None = None
        # The image whose refused write the person agreed to leave out of
        # the folder, while the close that asked is still going on.
        self._leave_agreed_for: str | None = None

    # -- state ------------------------------------------------------------

    def reset_for_new_cohort(self) -> None:
        """Forget pending writes and edit flags when another folder loads."""

        self.edited_marked = set()
        self._folder_before_edit = None
        self._runs_withdrawn_in_edit = None
        self._timer.stop()
        self.pending_sample_id = None
        self.pending_mark_edited = True
        self._cilia_found_whole_on = None
        self._leave_agreed_for = None
        self._unread_sample_id = None
        self._clear_stored_masks_notice()
        self.set_write_refusal(None)

    def stop_timer(self) -> None:
        """Stop the pending write and any repeat of a refused one; the dock is closing.

        Every channel change that waited is written first
        (:meth:`apply_held_channel_labels_on_closing`): once the dock is
        gone nothing is left to write it.
        """

        self.apply_held_channel_labels_on_closing()
        self._timer.stop()
        self._refused_retry.cancel()

    def current_field(self) -> tuple[CohortSession, str] | None:
        """The loaded cohort and the sample id of the field on the canvas."""

        session = self._ports.current_session()
        if session is None:
            return None
        index = self._ports.current_field_index()
        if not (0 <= index < session.field_count):
            return None
        return session, session.sample_id_at(index)

    def has_package(self, sample_id: str) -> bool:
        session = self._ports.current_session()
        return session is not None and session.store.has_package(sample_id)

    def has_pending(self) -> bool:
        """Return whether the live cohort is newer than its package."""

        return self.pending_sample_id is not None

    def queue(self, sample_id: str, *, mark_edited: bool = True) -> None:
        """Keep a failed or coalesced field write visible to every read gate.

        A pending write of the same image that a hand edit asked to flag
        edited keeps that flag whatever is queued after it: the write is
        made from the canvas, which still holds the hand edit, and written
        unflagged it would leave the drawn masks open to being predicted
        over by a folder run.
        """

        carries_hand_edit = self.pending_sample_id == sample_id and self.pending_mark_edited
        self.pending_sample_id = sample_id
        self.pending_mark_edited = bool(mark_edited) or carries_hand_edit
        self._refused_retry.reset()
        if self._ports.edit_open():
            # The write waits for the edit to end; see ``edit_closed``.
            self._timer.stop()
            return
        self._timer.start()

    def cilium_mask_found_whole(self) -> None:
        """Record that a model found the open image's whole cilium mask.

        Every cilium on the canvas was found by that run, with the channel
        the cilium model reads now, and none is one the image was opened
        with. The folder write of the image that lands next, the one the
        run asks for or a later one when that is refused or waits, records
        the image's cilia as found again: no longer found on another
        channel, and with no folder run's prediction settings
        (:meth:`~ciliascope.cohort.CohortWorkingStore.materialize`). It does
        not mark the image edited; a hand edit written with it does, as any
        hand edit does. Leaving the image without a write, or discarding
        the edit, forgets it.
        """

        current = self.current_field()
        if current is None:
            return
        self._cilia_found_whole_on = current[1]

    def edit_closed(self) -> None:
        """Make the folder write that waited for an open edit.

        Called when an edit ends with Done or Cancel. A write that came due
        while the edit was open was kept pending and is made after the usual
        short delay. An edit ended with Cancel changed nothing, so with no
        write pending from before it there is nothing to write, except a
        channel change named while it was open
        (:meth:`apply_held_channel_labels`).
        """

        if self.pending_sample_id is not None:
            self._timer.start()
        # A channel change named while the edit was open is written now.
        self.apply_held_channel_labels()

    def clear_pending(self, sample_id: str) -> None:
        """Drop the queued write for ``sample_id`` once nothing is left to write."""

        if self._cilia_found_whole_on == sample_id:
            self._cilia_found_whole_on = None
        if self.pending_sample_id != sample_id:
            return
        self._timer.stop()
        self.pending_sample_id = None
        self.pending_mark_edited = True

    def discard_pending_write(self) -> bool:
        """Give the folder back what it held before the edit the person discarded.

        "Discard changes" throws away what is on the canvas and not yet in
        the working copy. The folder is written at the first stroke and
        after each pause, so part of that edit may already be in the
        folder, and a write still queued would put the rest there as the
        image is left. The queued write, its repeats and the notice of its
        refusal all go; the package and the record the folder held before
        the edit's first write are put back (a package of the edit waiting
        after a refused write is removed with them), and the image counts
        as edited by a person again only if it did before.

        False when the folder could not be put back: the line under the
        image list then says why, and the person stays on the image.
        """

        current = self.current_field()
        sample_id = self.pending_sample_id
        held = self._folder_before_edit
        if sample_id is None and held is not None and current is not None:
            sample_id = held[0] if held[0] == current[1] else None
        if sample_id is None:
            return True
        self.clear_pending(sample_id)
        self._write_refused_in_use = False
        self._refused_retry.reset()
        self.set_write_refusal(None)
        self._folder_before_edit = None
        withdrawn, self._runs_withdrawn_in_edit = self._runs_withdrawn_in_edit, None
        session = self._ports.current_session()
        if session is None:
            return True
        try:
            # Without anything kept, nothing of the edit reached the folder:
            # what is kept is taken before the edit's first folder write or
            # flag, a refused one included, so a package of the edit left
            # waiting after a refused write always has it.
            if held is not None and held[0] == sample_id:
                _sample_id, record_before, package_before = held
                session.store.discard_unwritten_edit(
                    sample_id, record_before=record_before, package_before=package_before
                )
                if not field_record_is_edited(record_before):
                    self.edited_marked.discard(sample_id)
        except (OSError, ValueError) as err:
            self.set_write_refusal(
                user_facing_failure("Putting the run back as it was before the edit", err)
            )
            return False
        if held is not None and held[0] == sample_id:
            # The image list and the Measure actions read the record put back.
            self._ports.refresh_mask_gates()
            # A run withdrawn when the edit began is offered again when its
            # record shows it measured exactly the packages now in the folder.
            if withdrawn is not None:
                try:
                    reinstated = reinstate_withdrawn_measurement_runs(
                        withdrawn, package_digests=session.store.package_digests()
                    )
                except (OSError, ValueError) as err:
                    self._ports.set_transient_status(
                        user_facing_failure("Offering the earlier measurement again", err)
                    )
                    reinstated = False
                compare = self._ports.compare_section()
                if reinstated and compare is not None:
                    compare.refresh()
        self._ports.refresh_folder_views()
        return True

    def hold_before_writing(self, sample_id: str) -> bool:
        """Keep what the folder holds of the open image before a write the canvas did not make.

        As before any write of the image (:meth:`_hold_folder_before_edit`):
        True when the image holds an edit that may still be discarded and
        its package is to be copied aside before it is written.
        """

        session = self._ports.current_session()
        return session is not None and self._hold_folder_before_edit(session, sample_id)

    def _hold_folder_before_edit(self, session: CohortSession, sample_id: str) -> bool:
        """Keep what the folder holds of the image before an edit's first change to it.

        An edit here is what the canvas holds beyond the working copy, the
        span the "Discard changes" answer throws away. Its record and the
        digest of its package manifest (``None`` for no package) are kept
        here; True when the package the next write replaces is to be kept by
        the store, which is when the image had a package before the edit (one
        first written by the edit is removed on a discard instead). While the
        canvas holds nothing beyond the working copy there is nothing to
        discard, and anything kept for an earlier edit is let go.
        """

        if not self._ports.unsaved_edit_open():
            self.unsaved_edit_settled()
            return False
        held = self._folder_before_edit
        if held is None or held[0] != sample_id:
            self.unsaved_edit_settled()
            # A package kept by a session that ended without deciding is stale.
            session.store.drop_folder_before_edit(sample_id)
            record = session.store.field_record(sample_id)
            held = (
                sample_id,
                None if record is None else dict(record),
                session.store.package_manifest_before_edit(sample_id),
            )
            self._folder_before_edit = held
        return held[2] is not None

    def unsaved_edit_settled(self) -> None:
        """The canvas holds nothing beyond the working copy, or the image was left with its edit.

        What was kept of the folder for discarding the edit is let go.
        """

        held, self._folder_before_edit = self._folder_before_edit, None
        self._runs_withdrawn_in_edit = None
        if held is None:
            return
        session = self._ports.current_session()
        if session is None:
            return
        try:
            session.store.drop_folder_before_edit(held[0])
        except OSError:
            # Left in place, it is removed by the image's next edit.
            pass

    def set_write_refusal(self, reason: str | None, *, pixel_size_alone: bool = False) -> None:
        """Show why the folder write was refused on the image list.

        The image list keeps the reason until a write succeeds, because a
        refused switch is otherwise a click that does nothing once the footer
        message fades. ``pixel_size_alone`` says that a missing
        pixel size is the only cause, so that supplying one is
        an action that lets the write succeed.
        """

        had_reason = self._write_refusal_reason is not None
        self._write_refusal_reason = reason or None
        self._refused_for_pixel_size_alone = bool(reason) and pixel_size_alone
        if had_reason and not reason:
            # The refusal no longer holds; its footer line goes with it, when
            # that line is still the one shown. A line something else put up
            # since stays.
            shown = self._refusal_footer_line
            if shown is not None and self._ports.transient_status_text() == shown:
                self._ports.set_transient_status("")
            self._refusal_footer_line = None
        if reason:
            # The footer holds one line. A refusal that names what the image
            # needs is given there by its opening words, with the whole
            # sentence on the tooltip and under the image list; any other
            # failure is short enough to be shown as it is.
            if reason.startswith(f"{WRITE_REFUSED_OPENING}:"):
                self._say_refusal(WRITE_REFUSED_FOOTER, reason)
            else:
                self._say_refusal(reason.strip(), reason.strip())
        image_list = self._ports.image_list()
        if image_list is not None:
            # A refusal that names what the image needs (cilia, an annotator,
            # a pixel size) is not cured by trying the save again, so the
            # list does not say a retry is coming; a failed write is.
            image_list.set_navigation_block(
                reason,
                retry_can_cure=not (reason or "").startswith(f"{WRITE_REFUSED_OPENING}:"),
            )

    def _say_refusal(self, line: str, whole: str) -> None:
        """Put a refused write's line in the footer, after the line of the run that led to it.

        A run's new masks start the save that the folder refuses, so the
        refusal arrives in the same second as the run's result; it is added
        after that line rather than taking its place, and the line under
        the image list keeps the refusal while it holds.
        """

        confirm = self._ports.confirm_transient_status
        if confirm is None:
            self._ports.set_transient_status(line, full_text=whole)
        else:
            confirm(line, after_action=line, full_text=whole)
        self._refusal_footer_line = self._ports.transient_status_text() or line

    # -- writes -----------------------------------------------------------

    def materialize_field(self, sample_id: str, *, mark_edited: bool) -> bool | None:
        """Persist the current field's live state into the cohort store.

        Writes the field's package from the working snapshot so the image list
        and a later batch pass read one canonical store. A field with no mask
        has no package; what the person decided about it (its pixel size and
        channel stains) is kept in its record of settings instead
        (:meth:`record_settings_without_package`). A field that has a mask
        but whose provenance is incomplete is not written either -- a package
        with placeholder identity is worse than none -- but the user is told,
        so an edit is never dropped silently on the next switch. ``None`` means
        the field has no annotation to persist; ``False`` means annotation
        exists but could not be written. While an edit is open the canvas
        holds a mask that Cancel can still put back, so nothing is written
        and nothing is reported as refused: the answer is ``False``, the
        caller keeps the write pending, and :meth:`edit_closed` makes it.
        """

        ports = self._ports
        session = ports.current_session()
        if session is None:
            return False
        if ports.edit_open():
            return False
        state = ports.state
        export_port = ports.sample_loader_export_port
        was_raw = state.object_cardinality is None
        try:
            snapshot = detach_snapshot_for_memory(ports.build_snapshot())
            if not snapshot_has_annotation(snapshot):
                self.clear_pending(sample_id)
                self.set_write_refusal(None)
                if self.record_settings_without_package(session, sample_id):
                    # The open image's settings can change whether Find in
                    # all images can start and which images it leaves out.
                    ports.refresh_folder_views()
                return None
            mask_schema = snapshot.mask_schema_id
            # A package is a cilium mask with its nuclei beside it. Nuclei
            # with no cilium mask are not stored with an empty one made up
            # for them: an empty cilium mask says cilia were looked for and
            # none found, and measurement would count the nuclei as
            # unciliated.
            nuclei_alone = snapshot.cilium_mask is None and snapshot.nucleus_mask is not None
            source_fingerprint = ports.current_source_fingerprint()
            pixel_size_um = export_port.current_pixel_size_um_exact()
            pixel_size_um_source = export_port.current_pixel_size_um_source()
            # The person at the dock must have a name to write to the folder;
            # the name recorded is the snapshot's, the person who last changed
            # the masks (a restored working copy's annotator until they change).
            annotator = export_port.current_annotator()
            pixel_size_missing = not pixel_size_um or not pixel_size_um_source
            # A basal-body suggestion read from a centrosome stain is kept only
            # in a package with a channel named as that stain; the channel can
            # have been renamed, or set back to unconfirmed, since.
            centrosome_channel_missing = centrosome_suggestions_lack_a_centrosome_channel(
                snapshot.basal_body_annotations, snapshot.channel_marker_ids.values()
            )
            if (
                nuclei_alone
                or not mask_schema
                or not source_fingerprint
                or not annotator
                or pixel_size_missing
                or centrosome_channel_missing
            ):
                # Each cause is a sentence of its own, saying what is
                # missing and, where the person can supply it, where.
                needs = []
                if nuclei_alone:
                    if np.any(np.asarray(snapshot.nucleus_mask)):
                        needs.append(NUCLEI_ALONE_NOT_SAVED)
                    elif snapshot.predicted_nucleus_mask is not None:
                        needs.append(NO_NUCLEUS_FOUND_NOT_SAVED)
                    else:
                        needs.append(NO_CILIA_YET)
                elif not mask_schema:
                    # What is held is not a cilium or nucleus mask on the
                    # canvas (a stored prediction with no mask layer, say),
                    # so there is nothing the folder's package is built on.
                    needs.append(
                        "It has no cilium or nucleus mask on the canvas yet. "
                        "Draw one in Masks, or use Find objects."
                    )
                if not source_fingerprint:
                    needs.append(
                        "Its image files could not be read to identify it. "
                        "Open the image again."
                    )
                if not annotator:
                    needs.append("It has no annotator name. Enter your name in Settings.")
                if pixel_size_missing:
                    # The same step every other surface names.
                    requirement = pixel_size_requirement()
                    needs.append(f"{requirement} on the Load images tab.")
                if centrosome_channel_missing:
                    needs.append(CENTROSOME_CHANNEL_MISSING)
                sentence = " ".join(needs)
                self.set_write_refusal(
                    f"{WRITE_REFUSED_OPENING}: " + sentence[0].lower() + sentence[1:],
                    pixel_size_alone=pixel_size_missing and len(needs) == 1,
                )
                # The masks exist on the canvas though the folder holds no
                # package of them, so the Measure actions are told at once;
                # they would otherwise go on saying no masks were drawn.
                ports.refresh_mask_gates()
                return False
            identity_slots = export_port.top_level_metadata_export_slots()
            slide_id = export_port.current_slide_id() or None
            recorded_annotator = snapshot.annotator or annotator
            annotator_origin = (
                snapshot.identity_sources.get("annotator")
                if snapshot.annotator
                else identity_slots.get("annotator")
            )
            slide_id_slot = identity_slots.get("slide_id")
            if slide_id is None:
                slide_id_slot = None
            hold = self._hold_folder_before_edit(session, sample_id)
            session.store.materialize(
                sample_id,
                snapshot,
                source_folder=session.source_folder,
                annotator=recorded_annotator,
                annotator_source=None if annotator_origin is None else annotator_origin.source,
                annotator_source_recipe_id=(
                    None if annotator_origin is None else annotator_origin.source_recipe_id
                ),
                slide_id=slide_id,
                slide_id_source=None if slide_id_slot is None else slide_id_slot.source,
                slide_id_source_recipe_id=(
                    None if slide_id_slot is None else slide_id_slot.source_recipe_id
                ),
                source_fingerprint=source_fingerprint,
                plugin_version=ports.plugin_version,
                mask_schema=mask_schema,
                pixel_size_um=pixel_size_um,
                pixel_size_um_source=pixel_size_um_source,
                pixel_size_um_cross_checked_sources=state.pixel_size.cross_checked_sources,
                pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                    state.pixel_size.drift_warning_um_per_px
                ),
                pixel_size_um_cross_checked_stated_um_per_px=(
                    state.pixel_size.cross_checked_stated_um_per_px
                ),
                mark_edited=mark_edited,
                hold_replaced_package=hold,
                cilium_masks_found_whole=self._cilia_found_whole_on == sample_id,
            )
        except (OSError, ValueError) as err:
            self._write_refused_in_use = refused_while_in_use(err) is not None
            self.set_write_refusal(
                user_facing_failure(
                    "Saving the image to the run",
                    err,
                    will_be_repeated=(
                        self._write_refused_in_use and self._refused_retry.repeats_left > 0
                    ),
                )
            )
            return False
        self._write_refused_in_use = False
        self._refused_retry.reset()
        self.set_write_refusal(None)
        self.clear_pending(sample_id)
        key = _held_key(session, sample_id)
        held = self._held_labels.get(key)
        if held is not None and not held.canvas_replaced and not ports.folder_run_busy():
            # Written from the canvas, which shows the change that waited.
            del self._held_labels[key]
        state.object_cardinality = snapshot.object_cardinality
        if was_raw:
            ports.present_object_cardinality(snapshot.object_cardinality)
        if mark_edited:
            self.invalidate_measurements()
        # The folder now holds this image's masks, which is what the folder
        # measure waits on; its button and reason are brought up to date.
        ports.refresh_mask_gates()
        ports.field_written(sample_id)
        return True

    def _settings_on_canvas(self) -> FieldSettings:
        """The pixel size and channel stains decided for the open image, as a record holds them.

        The channel named for the image alone as the one the cilium model
        reads goes with the stains. A pixel size is included when it is a decision (entered by hand,
        or one source chosen where the image's
        sources disagreed); one the files state with nothing to decide is
        read from them again when the image is opened. Neither the folder's
        pixel size nor a value settled by a source chosen for the folder's
        conflicts is one of the image's own decisions: the folder's record
        keeps them, so the image follows a change of either.
        """

        ports = self._ports
        export_port = ports.sample_loader_export_port
        pixel_state = ports.state.pixel_size
        pixel_size_um = export_port.current_pixel_size_um_exact()
        source = export_port.current_pixel_size_um_source()
        stains = {
            str(index): str(marker_id)
            for index, marker_id in ports.channel_stains_of_image_alone().items()
        }
        named = ports.cilium_model_channel_of_image_alone()
        settings = FieldSettings(
            channel_marker_ids=stains,
            channel_marker_sources=dict.fromkeys(stains, "user_confirmed"),
            channels_not_measured=tuple(
                str(index)
                for index in ports.channels_not_measured_of_image_alone()
                if str(index) not in stains and index != named
            ),
            cilium_model_channel=None if named is None else str(named),
            basal_body_suggestion_disabled=bool(
                ports.state.spec_overrides.basal_body_suggestion_disabled
            ),
        )
        if (
            not pixel_size_um
            or not source
            or source == FOLDER_PIXEL_SIZE_SOURCE
            or export_port.pixel_size_follows_the_folders_choice()
        ):
            # The folder's pixel size and the source chosen for its
            # conflicts are kept once, in the folder's record, so a change
            # of either reaches every image that takes it.
            return settings
        with_pixel_size = replace(
            settings,
            pixel_size_um=float(pixel_size_um),
            pixel_size_um_source=str(source),
            pixel_size_um_cross_checked_sources=tuple(pixel_state.cross_checked_sources or ()),
            pixel_size_um_cross_checked_stated_um_per_px=dict(
                pixel_state.cross_checked_stated_um_per_px or {}
            ),
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                pixel_state.drift_warning_um_per_px
            ),
        )
        return with_pixel_size if with_pixel_size.pixel_size_decision() is not None else settings

    def record_settings_without_package(self, session: CohortSession, sample_id: str) -> bool:
        """Keep the pixel size and channel stains decided for an image the folder holds no package of.

        They are written to the image's record of settings in the folder
        (:mod:`ciliascope.io.field_settings`), so the image opens with them
        again and a folder run planned from the folder takes its pixel
        size. A write that fails is said in the footer; the image's masks
        are not concerned, so leaving it is not held back. Returns whether
        the settings were written; the caller refreshes the folder views
        when this image stays open.
        """

        if session.store.has_package(sample_id):
            return False
        try:
            return session.store.record_field_settings(sample_id, self._settings_on_canvas())
        except (OSError, ValueError) as err:
            self._ports.set_transient_status(
                user_facing_failure("Saving the image's pixel size and stains to the run", err)
            )
            return False

    def invalidate_measurements(self) -> int:
        """Stop Compare offering runs made before this cohort changed."""

        session = self._ports.current_session()
        if session is None:
            return 0
        measure_section = self._ports.measure_section()
        if measure_section is not None:
            measure_section.invalidate_live_results(
                "This image changed since the displayed measurement."
            )
        # Inside an edit that can still be discarded, what the folder held
        # before it is kept first, and the runs withdrawn now are kept with
        # it: a discard offers them again when their own records show they
        # measured exactly the packages the folder then holds.
        held = None
        current = self.current_field()
        if current is not None and current[0] is session and self._ports.unsaved_edit_open():
            try:
                self._hold_folder_before_edit(session, current[1])
                held = self._folder_before_edit
            except OSError:
                held = None

        withdrawn = withdraw_measurement_runs_for_experiment(
            session.workspace_root,
            session.experiment_id,
        )
        removed = 0 if withdrawn is None else len(withdrawn.entries)
        if withdrawn is not None and held is not None:
            self._runs_withdrawn_in_edit = withdrawn
        compare = self._ports.compare_section()
        if removed and compare is not None:
            compare.refresh()
        return removed

    def persist_declaration(self) -> None:
        """Write a field-scoped biological declaration before another action reads it."""

        measure_section = self._ports.measure_section()
        if measure_section is not None:
            measure_section.invalidate_live_results()
        current = self.current_field()
        if current is None:
            return
        session, sample_id = current
        if self._refuse_write_over_unread_package(session, sample_id):
            return
        self._timer.stop()
        outcome = self.materialize_field(sample_id, mark_edited=True)
        if outcome:
            self.edited_marked.add(sample_id)
            self._ports.refresh_folder_views()
            return
        if outcome is False:
            self.queue(sample_id)

    def materialize_before_switch(self, sample_id: str) -> bool:
        """Persist a field before navigation, blocking only an unsaved live change.

        True when the image may be left; it is then left at once, so what
        belongs to the open image alone is let go here (see :meth:`_image_left`).
        """

        # A channel change that waited is written before the image is left;
        # while a folder run goes it waits on, by the image's files.
        self.apply_held_channel_labels()
        pending_sample_id = self.pending_sample_id
        if pending_sample_id is None:
            # The mask/declaration signal already materialized this state. A
            # navigation-only rewrite would demote a measured field and could
            # invalidate a current Compare run despite no biological change.
            # An image with no package keeps its settings in its record,
            # written here in case a change of them reached no write before.
            current = self.current_field()
            if current is not None and current[1] == sample_id:
                self.record_settings_without_package(current[0], sample_id)
            return self._image_left()
        if pending_sample_id != sample_id:
            # Never leave a live write attached to another field unresolved.
            return False
        mark_edited = self.pending_mark_edited
        outcome = self.materialize_field(sample_id, mark_edited=mark_edited)
        if outcome:
            if mark_edited:
                self.edited_marked.add(sample_id)
            return self._image_left()
        if outcome is None:
            return self._image_left()
        # A raw field with no annotation has nothing to write and may be left.
        # A pending write for this field means the live state is newer than the
        # package, so leaving without a word would discard the only truthful
        # copy, and refusing without a word would leave the person stuck:
        # they are asked.
        if self.pending_sample_id != sample_id:
            return self._image_left()
        if not self.resolve_refused_write_on_leaving("switch FOV"):
            return False
        return self._image_left()

    def _image_left(self) -> bool:
        """Let go of what belongs to the image being left; always True.

        Called only once the image is really left. Until then the stored
        package that could not be read stays protected, with its notice,
        and a write the person agreed to leave out of the folder stays
        pending, so that a leave that does not happen changes nothing.
        """

        self._unread_sample_id = None
        self._cilia_found_whole_on = None
        self._clear_stored_masks_notice()
        self.confirm_left()
        # The image is left with its edit, which is then no longer one that
        # can be discarded.
        self.unsaved_edit_settled()
        return True

    def confirm_left(self) -> None:
        """The image the person agreed to leave with its masks out of the folder is now left.

        The pending write and the refusal line under the image list go,
        and the footer names what was kept in the working copy. Nothing
        happens when no such agreement was made.
        """

        sample_id = self._leave_agreed_for
        self._leave_agreed_for = None
        if sample_id is None or self.pending_sample_id != sample_id:
            # No agreement, or a write made since then stored the masks.
            return
        kept = left_out_of_folder(
            masks_present=self._ports.masks_present(),
            declared_no_cilia=bool(self._ports.state.confirmed_no_cilia),
            masks_erased=self._ports.masks_erased(),
        )
        self.clear_pending(sample_id)
        self._refused_retry.reset()
        self.set_write_refusal(None)
        self.unsaved_edit_settled()
        self._ports.set_transient_status(kept.footer)

    def leave_cancelled(self) -> None:
        """The close the person agreed to leave on did not happen; they stay on the image.

        The pending write and its refusal line were kept for this, and stay;
        the question is asked again on the next attempt to leave.
        """

        self._leave_agreed_for = None

    def resolve_refused_write_on_leaving(self, reason: str = "leave the image") -> bool:
        """Ask what to do about what the folder could not store; True when the image may be left.

        Called when the image, the dock or the application is being left
        and the pending folder write was just refused. What the folder
        lacks is the image's masks, its declaration of no cilia, or both.
        The person can leave with it kept in the working copy and out of
        the folder, or stay. The footer then names what was kept. With
        nothing pending there is nothing to ask and the image may be left.
        """

        sample_id = self.pending_sample_id
        if sample_id is None:
            return True
        current = self.current_field()
        if current is None or current[1] != sample_id:
            # The pending write is not for the image on the canvas, so there
            # is nothing here the person could decide about.
            return False
        if self._leave_agreed_for == sample_id:
            # Already answered for this close; a close passes here more than once.
            return True
        if self._ports.edit_open():
            # The write was not refused: it waits for the open edit. The
            # person is asked about the edit, and the write is made once
            # the edit is saved or discarded. Asking about the folder here
            # would name no cause, and leaving would drop the write.
            if not self._ports.settle_open_edit(reason) or self._ports.edit_open():
                return False
            return self.flush_pending() or self.resolve_refused_write_on_leaving(reason)
        self.leaving_for = reason
        try:
            answer = self._ports.ask_about_masks_not_in_folder(self._write_refusal_reason or "")
        finally:
            self.leaving_for = None
        if answer == "leave":
            # The write stays pending until the image is really left
            # (:meth:`confirm_left`); a close that is then cancelled leaves
            # the person on the image with the write and its refusal intact
            # (:meth:`leave_cancelled`).
            self._leave_agreed_for = sample_id
            return True
        return False

    def restore_field(self, sample_id: str) -> bool:
        """Put a field's stored package on the canvas; False when it was not.

        A package that cannot be read or applied (a damaged file, a hash that
        does not match the stored arrays, a manifest the reader refuses) is
        reported in the footer and the Masks tab and left untouched on disk.
        The caller then shows the image from its TIFFs, and
        :meth:`_refuse_write_over_unread_package` keeps anything drawn on
        it from replacing the stored package.
        """

        session = self._ports.current_session()
        if session is None:
            return False
        key = _held_key(session, sample_id)
        held = self._held_labels.get(key)
        if held is not None:
            self._held_labels[key] = replace(held, canvas_replaced=True)
        # The package counts as unread from here until it is on the canvas,
        # so a failure of any kind in between, including one that is not
        # among the errors handled below, still leaves the stored package
        # protected from being replaced.
        self._unread_sample_id = sample_id
        try:
            payload = session.store.restore_payload(sample_id)
        except _PACKAGE_READ_ERRORS as err:
            self._note_package_unread(sample_id, err)
            return False
        if payload is None:
            self._unread_sample_id = None
            return False
        # A background prediction can rehydrate the currently visible field
        # without going through the FOV-switch lifecycle. Retiring the old
        # layers emits the same Qt signals as a user deletion, so bracket every
        # cohort restore here (including that direct path) rather than relying
        # on callers to suppress those programmatic mutations.
        try:
            with self._ports.suppress_cohort_mutations():
                self._ports.apply_restored_payload(payload)
                self._ports.state.prediction.restore_prediction_settings(
                    session.store.restored_prediction_settings(sample_id, payload),
                )
                channels = session.store.prediction_input_channels(sample_id)
                for layer, channel in zip(self._ports.state.image_layers or (), channels, strict=False):
                    layer.metadata["ciliascope_prediction_source"] = dict(channel)
        except _PACKAGE_APPLY_ERRORS as err:
            self._note_package_unread(sample_id, err)
            return False
        self._unread_sample_id = None
        self._clear_stored_masks_notice()
        return True

    def _note_package_unread(self, sample_id: str, error: BaseException) -> None:
        """Record and report that a field's stored package did not reach the canvas."""

        # The helper writes the cause to the session log; its sentence is too
        # long for the one-line footer.
        user_facing_failure("Reading the image's stored masks", error)
        self._unread_sample_id = sample_id
        self._unread_error = error
        self._unread_restore_offered = False
        self._show_stored_masks_notice(
            STORED_MASKS_UNREADABLE_FOOTER, stored_masks_unreadable_notice(error)
        )

    def write_refused(self) -> bool:
        """Whether the last folder write of the open image was refused."""

        return self._write_refusal_reason is not None

    def refused_for_pixel_size_alone(self) -> bool:
        """Whether the last refused folder write lacked a pixel size and nothing else."""

        return self._write_refusal_reason is not None and self._refused_for_pixel_size_alone

    def unread_sample_id(self) -> str | None:
        """The image on the canvas whose stored package could not be read, if any."""

        return self._unread_sample_id

    def say_whether_restore_is_offered(
        self, restore_offered: bool, *, working_copy_falls_short: bool = False
    ) -> None:
        """Word the unread-package sentence for whether the image has a working copy.

        Called once the image is on the canvas from its source files and its
        working copy has been looked for. With one, the sentence ends by
        naming "Restore saved draft…"; with none it names no action;
        with one that holds fewer objects than the folder recorded it says so.
        """

        if self._unread_sample_id is None or not self._stored_masks_notice_shown:
            return
        self._unread_restore_offered = bool(restore_offered)
        self._ports.show_stored_masks_notice(
            stored_masks_unreadable_notice(
                self._unread_error,
                restore_offered=restore_offered,
                working_copy_falls_short=working_copy_falls_short,
            )
        )

    def working_copy_restored(self) -> None:
        """The image's working copy was put on the canvas.

        The canvas then holds the image's masks again, so the reason for
        refusing a write over the unread package (the canvas showed none of
        them) no longer holds: the notice is taken down and the folder is
        written by the same path as after any other restore, with that
        path's own refusals. This applies to a working copy the image had
        when it was shown. One first written afterwards holds only what
        was drawn on the canvas without the stored masks, and restoring it
        leaves the stored package protected.
        """

        if self._unread_sample_id is None or not self._unread_restore_offered:
            return
        self._unread_restore_offered = False
        self._unread_sample_id = None
        self._unread_error = None
        self._clear_stored_masks_notice()

    def _show_stored_masks_notice(self, footer: str, notice: str) -> None:
        """Say in the footer and in the Masks tab that the stored masks are not shown.

        The footer line fades; the Masks tab sentence stays until the
        stored package is on the canvas or the image is left.
        """

        self._ports.set_transient_status(footer)
        if not self._stored_masks_notice_shown:
            self._ports.show_stored_masks_notice(notice)
            self._stored_masks_notice_shown = True

    def _clear_stored_masks_notice(self) -> None:
        if self._stored_masks_notice_shown:
            self._ports.show_stored_masks_notice(None)
            self._stored_masks_notice_shown = False

    def _refuse_write_over_unread_package(self, session: CohortSession, sample_id: str) -> bool:
        """Refuse to replace a stored package that could not be read.

        The folder's record of an image is rewritten from the canvas. When
        the image's stored package could not be read, the canvas shows the
        image from its TIFFs with none of the stored masks and links, and
        writing it would replace them with whatever was just drawn. The
        write is refused and the footer says so; the Masks tab already
        carries the reason, which stays while the image is open.
        """

        if self._unread_sample_id != sample_id or not session.store.has_package(sample_id):
            return False
        self._show_stored_masks_notice(
            STORED_MASKS_NOT_SHOWN_FOOTER, STORED_MASKS_UNREADABLE_NOTICE
        )
        return True

    def channel_labels_changed(self) -> None:
        """Persist stain, cilium-channel and basal-body choices for the open field.

        Relabel an unedited package in place so a channel choice alone does
        not count as a hand edit. A changed package invalidates its folder
        measurements. A pending canvas write carries the new labels itself.

        During a folder run, prediction or mask edit, retain the latest
        choices per field. :meth:`apply_held_channel_labels` can match
        labels by file position even after the user opens another field.

        Use a full canvas write for hand edits, missing packages or channels
        that cannot be matched by file position. Refuse to replace a stored
        package whose masks could not be read.
        """

        ports = self._ports
        if ports.cohort_mutation_suppressed():
            return
        current = self.current_field()
        if current is None:
            return
        session, sample_id = current
        if (
            sample_id == self._unread_sample_id
            or sample_id in self.edited_marked
            or (sample_id == self.pending_sample_id and self.pending_mark_edited)
            or not session.store.has_package(sample_id)
            or session.store.is_edited(sample_id)
        ):
            self._let_go_of_held_labels(session, sample_id)
            self.mark_current_field_edited()
            return
        if self._channel_labels_wait():
            held = self._labels_on_canvas(session, sample_id)
            if held is None:
                self._let_go_of_held_labels(session, sample_id)
                self.mark_current_field_edited()
                return
            self._held_labels[_held_key(session, sample_id)] = held
            return
        self._let_go_of_held_labels(session, sample_id)
        if sample_id == self.pending_sample_id:
            # The write that waits is made from the canvas and carries the labels.
            self.queue(sample_id, mark_edited=False)
            return
        if not self._relabel_current_field(session, sample_id):
            self.mark_current_field_edited()

    def apply_held_channel_labels(self) -> None:
        """Write each channel change that waited, once nothing holds its image any more.

        Called when a folder run ends, when an edit of the masks closes
        (saved or discarded), when a model finishes finding objects on the
        open image, and before the image is left. While a folder run goes
        every change waits on; once none goes, each image's change is
        written unless the image is on the canvas with an edit open or a
        model finding objects on it. On the image still on the canvas, with
        the canvas as it was when the change was made, the change is made
        from the canvas as it is now (:meth:`channel_labels_changed`): an
        edit saved meanwhile makes it a hand edit's write. Otherwise (the
        image was left, or a folder run put its new package on the canvas)
        the labels taken by the image's files are written into the package
        now in place
        (:meth:`~ciliascope.cohort.CohortWorkingStore.relabel_field_by_file_position`),
        and an image on the canvas shows that package again. A package that
        cannot take them is said in the footer.
        """

        ports = self._ports
        if not self._held_labels or ports.folder_run_busy():
            return
        current = self.current_field()
        for key, held in list(self._held_labels.items()):
            if self._held_labels.get(key) is not held:
                continue
            on_canvas = (
                current is not None
                and current[1] == held.sample_id
                and _same_folder(current[0], held.session)
            )
            if on_canvas and (ports.edit_open() or ports.inference_running()):
                continue
            del self._held_labels[key]
            if on_canvas and not held.canvas_replaced:
                self.channel_labels_changed()
                continue
            self._write_held_labels(held, on_canvas=on_canvas)

    def apply_held_channel_labels_on_closing(self) -> None:
        """Write every channel change that waited, as the dock closes.

        Called on every way the dock closes (:meth:`stop_timer`), before
        anything is torn down, whether or not a folder run, an edit or a
        model still holds the image: no later moment comes once the dock
        is gone. Each change is written as the labels taken by its image's
        files, into the package in place, which records them as the
        image's own channel decisions; nothing is shown again, since the
        dock is going. A folder run whose worker has not yet stopped keeps
        the change: each of its passes puts a package or measurements in
        place only if the image's record was not written while it worked,
        and the relabelling writes the record.
        """

        for key, held in list(self._held_labels.items()):
            if self._held_labels.get(key) is not held:
                continue
            del self._held_labels[key]
            self._write_held_labels(held, on_canvas=False)

    def _write_held_labels(self, held: _HeldChannelLabels, *, on_canvas: bool) -> None:
        """Write a waiting change's labels into the image's package now in place.

        ``on_canvas`` says the image is the one on the canvas, which then
        shows its package again and holds the package it replaces before an
        edit.
        """

        ports = self._ports
        try:
            outcome = held.session.store.relabel_field_by_file_position(
                held.sample_id,
                held.labels,
                hold_replaced_package=on_canvas and self.hold_before_writing(held.sample_id),
            )
        except (OSError, ValueError, CiliaScopeError) as err:
            ports.set_transient_status(
                user_facing_failure("Saving the image's channel stains to the run", err)
            )
            return
        if outcome is None:
            ports.set_transient_status(CHANNEL_STAINS_NOT_KEPT)
            return
        if outcome != "relabelled":
            return
        if _same_folder(ports.current_session(), held.session):
            measure_section = ports.measure_section()
            if measure_section is not None:
                measure_section.invalidate_live_results()
            self.invalidate_measurements()
            ports.refresh_folder_views()
        else:
            withdraw_measurement_runs_for_experiment(
                held.session.workspace_root, held.session.experiment_id
            )
        if on_canvas:
            self.restore_field(held.sample_id)
            ports.field_written(held.sample_id)

    def _channel_labels_wait(self) -> bool:
        """Whether a channel change of the open image must wait before it is written."""

        ports = self._ports
        return bool(ports.inference_running() or ports.edit_open() or ports.folder_run_busy())

    def _labels_on_canvas(
        self, session: CohortSession, sample_id: str
    ) -> _HeldChannelLabels | None:
        """The open image's channel labels, taken by its files; ``None`` when they cannot be."""

        snapshot = self._ports.build_snapshot()
        try:
            labels = session.store.channel_labels_of_package(
                sample_id,
                snapshot_channels(snapshot),
                cilium_model_channel=snapshot.spec_overrides.cilium_bootstrap_channel_index,
                marker_entries=snapshot.marker_entries,
                basal_body_suggestion_disabled=(
                    snapshot.spec_overrides.basal_body_suggestion_disabled
                ),
            )
        except (OSError, ValueError):
            return None
        if labels is None:
            return None
        return _HeldChannelLabels(sample_id=sample_id, session=session, labels=labels)

    def _let_go_of_held_labels(self, session: CohortSession, sample_id: str) -> None:
        """Forget a waiting channel change of ``sample_id``; a write made now carries the canvas."""

        self._held_labels.pop(_held_key(session, sample_id), None)

    def _relabel_current_field(self, session: CohortSession, sample_id: str) -> bool:
        """Rewrite the open image's channel labels in its package; False when that does not apply."""

        ports = self._ports
        snapshot = ports.build_snapshot()
        try:
            hold = self._hold_folder_before_edit(session, sample_id)
            relabelled = session.store.relabel_field(
                sample_id,
                snapshot_channels(snapshot),
                cilium_model_channel=snapshot.spec_overrides.cilium_bootstrap_channel_index,
                marker_entries=snapshot.marker_entries,
                hold_replaced_package=hold,
                basal_body_suggestion_disabled=(
                    snapshot.spec_overrides.basal_body_suggestion_disabled
                ),
            )
        except (OSError, ValueError) as err:
            # The package is written whole from the canvas once the folder
            # takes writes again, still not as a hand edit.
            ports.set_transient_status(
                user_facing_failure("Saving the image's channel stains to the run", err)
            )
            self.queue(sample_id, mark_edited=False)
            return True
        if relabelled is None:
            return False
        if relabelled == "already_so":
            return True
        measure_section = ports.measure_section()
        if measure_section is not None:
            measure_section.invalidate_live_results()
        self.invalidate_measurements()
        ports.refresh_folder_views()
        ports.field_written(sample_id)
        return True

    def mark_current_field_edited(self) -> None:
        """Persist a hand edit and protect it from background prediction.

        The first mutation writes the package synchronously so the image row
        and folder measure gate reflect the mask immediately. Further events
        in the same paint burst are coalesced by a short single-shot timer.
        """

        ports = self._ports
        if ports.cohort_mutation_suppressed():
            return
        measure_section = ports.measure_section()
        if measure_section is not None:
            measure_section.invalidate_live_results()
        # A prediction applies its mask by writing the layer data, which fires
        # the same content signal a hand edit does; while inference is running
        # that write is a prediction, not a correction, so it must not flag the
        # field edited (a background pass is free to refine a live prediction).
        if ports.current_session() is None or ports.inference_running():
            return
        current = self.current_field()
        if current is None:
            return
        session, sample_id = current
        if self._refuse_write_over_unread_package(session, sample_id):
            return
        if sample_id in self.edited_marked:
            # The field may have been measured again since its first edit.
            # Invalidate synchronously on every later mutation instead of
            # leaving Compare stale until the coalesced package write fires.
            self.invalidate_measurements()
            if ports.folder_run_busy() or session.store.field_phase(sample_id) == "measured":
                # A folder measure writes ``status: measured`` under the field
                # lock. Re-assert the edit synchronously so its final freshness
                # check cannot accept the earlier package while the full package
                # rewrite is still coalesced behind the paint-burst timer.
                try:
                    self._hold_folder_before_edit(session, sample_id)
                    session.store.mark_edited(
                        sample_id,
                        source_folder=session.source_folder,
                    )
                except (OSError, ValueError) as err:
                    ports.set_transient_status(
                        user_facing_failure("Flagging the field as edited", err)
                    )
            self.queue(sample_id)
            return
        if session.store.has_package(sample_id):
            # A found package can carry links keyed to the old cilium labels.
            # Mark the correction at once, then let relationship refresh settle
            # before the coalesced package rewrite validates those links.
            try:
                self._hold_folder_before_edit(session, sample_id)
                session.store.mark_edited(
                    sample_id,
                    source_folder=session.source_folder,
                )
            except (OSError, ValueError) as err:
                ports.set_transient_status(
                    user_facing_failure("Flagging the field as edited", err)
                )
                return
            self.invalidate_measurements()
            self.edited_marked.add(sample_id)
            self.queue(sample_id)
            ports.refresh_folder_views()
            return
        outcome = self.materialize_field(sample_id, mark_edited=True)
        if outcome:
            self.edited_marked.add(sample_id)
            # The image list is where the user reads which images they have
            # been through, so the correction shows on its row at once.
            ports.refresh_folder_views()
            return
        if outcome is False:
            self.queue(sample_id)

    def flush_pending(self) -> bool:
        """Write the latest snapshot after a coalesced hand-edit burst.

        Returns False only when the pending write could not be made, which
        is what keeps a close or a folder measure from reading a package
        older than the canvas. A close then puts the refused write to the
        person with :meth:`resolve_refused_write_on_leaving`; the timer and
        a folder measure do not ask.
        """

        sample_id = self.pending_sample_id
        if sample_id is None:
            return True
        if self._ports.edit_open():
            # Kept pending until the edit ends.
            return False
        current = self.current_field()
        if current is None:
            return False
        _session, current_sample_id = current
        if current_sample_id != sample_id:
            # Field-switch persistence already wrote the outgoing field's
            # latest snapshot before the canvas moved to this image.
            self.pending_sample_id = None
            self.pending_mark_edited = True
            if self._cilia_found_whole_on == sample_id:
                self._cilia_found_whole_on = None
            return True
        outcome = self.materialize_field(sample_id, mark_edited=self.pending_mark_edited)
        if outcome:
            self._ports.refresh_folder_views()
            return True
        if outcome is False and self._write_refused_in_use:
            # Another program had the folder open. The write stays pending
            # and the timer is started again, a bounded number of times.
            self._refused_retry.schedule()
        return outcome is None

    def materialize_current_field(self, *, measured_runs_follow_this_image: bool = False) -> None:
        """Persist an automatic prediction-derived update without a hand-edit flag.

        With ``measured_runs_follow_this_image`` the update is a mechanical
        correction of masks already stored (a label in pieces given a label
        per piece on reading): the folder's recorded measurement runs are
        withdrawn only when they measured this image's stored masks, which
        the image's record says by its ``measured`` phase. Otherwise every
        run of the folder is withdrawn, as for any change of what was found.
        """

        if self._ports.cohort_mutation_suppressed():
            return
        current = self.current_field()
        if current is None:
            return
        session, sample_id = current
        if self._refuse_write_over_unread_package(session, sample_id):
            return
        # A prediction or derived relationship refresh makes prior measurements
        # stale whether or not the canonical package write succeeds. Keep the
        # failed write pending separately so navigation and Measure all cannot
        # read the old package while Compare offers its old results.
        if not measured_runs_follow_this_image or session.store.field_phase(sample_id) == (
            "measured"
        ):
            self.invalidate_measurements()
        else:
            measure_section = self._ports.measure_section()
            if measure_section is not None:
                measure_section.invalidate_live_results(
                    "This image changed since the displayed measurement."
                )
        if (
            self.pending_sample_id == sample_id
            and self.pending_mark_edited
            and self._timer.isActive()
        ):
            # A write of a hand edit of this image made a moment ago is
            # waiting on the timer. It is made from the canvas when the
            # timer fires, so it carries this update too, and it keeps its
            # edited flag. Writing here as well would write the package
            # twice for one edit. A waiting write that carries no hand edit
            # (nuclei found before any cilia, which the folder does not
            # keep alone, or a change of channel stains) is not waited
            # for: this update is written now, which ends the waiting
            # write, so a prediction is in the folder as soon as it is
            # applied whatever the timer's state.
            return
        # A hand edit of this image whose write was refused is still on the
        # canvas, so this write carries it and flags the image edited.
        carries_hand_edit = self.pending_sample_id == sample_id and self.pending_mark_edited
        outcome = self.materialize_field(sample_id, mark_edited=carries_hand_edit)
        if outcome and carries_hand_edit:
            self.edited_marked.add(sample_id)
        if outcome is False:
            self.queue(sample_id, mark_edited=carries_hand_edit)

    def prepare_folder_measurement(self) -> bool:
        """Persist the queued live field before any folder measure snapshots it."""

        self._timer.stop()
        return self.flush_pending()
