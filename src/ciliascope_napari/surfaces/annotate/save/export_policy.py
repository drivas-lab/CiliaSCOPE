"""Export-blocker policy: why Save for training refuses to finalize a sample.

:func:`classify_export_blockers` turns an :class:`ExportInputs` snapshot into
an :class:`ExportBlockerReport` of :class:`BlockerEntry` items, each filed
under a closed :class:`BlockerCategory` and routed to the
:class:`WorkflowTab` where the user can fix it, so the disclosure never has
to re-classify a message string. No Qt or napari imports; a test enforces
this.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.provenance import (
    is_iso_calendar_date,
    is_placeholder_provenance_text,
)
from ciliascope.io.calibration.pixel_size_calibration import (
    PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX,
    pixel_size_outside_accepted_range,
)
from ciliascope.io.calibration.pixel_size_source_words import pixel_size_value_text
from ciliascope_napari.shared.ports.save_blockers import (
    BlockerCategory,
    BlockerEntry,
    ExportBlockerReport,
)
from ciliascope_napari.shared.ports.workflow_tabs import WorkflowTab

# Default tab routing per category. The classifier reads this table and
# writes the resolved ``target_tab`` onto every emitted entry, so the
# routing is explicit per entry rather than re-derived at render time.
_CATEGORY_DEFAULT_TAB: dict[BlockerCategory, WorkflowTab] = {
    BlockerCategory.IDENTITY: WorkflowTab.LOAD,
    BlockerCategory.SOURCE: WorkflowTab.LOAD,
    BlockerCategory.LEGACY_UNATTESTED_PROVENANCE: WorkflowTab.LOAD,
    BlockerCategory.CHANNEL_MARKERS: WorkflowTab.LOAD,
    BlockerCategory.PARENT_LINKS: WorkflowTab.PARENT_LINKS,
    BlockerCategory.BASAL_BODY: WorkflowTab.BASAL,
    BlockerCategory.MEASUREMENT_PROFILE: WorkflowTab.SAVE,
    BlockerCategory.CILIUM_GEOMETRY: WorkflowTab.ANNOTATE,
}


@dataclass(frozen=True)
class ExistingPackageValidity:
    """Snapshot of the existing on-disk finalized package check.

    Section pre-runs ``validate_finalized_sample_package`` and writes
    the result here. ``is_valid`` is true when the on-disk package
    fingerprint matches the active sample; ``reason`` carries the
    explanation when ``is_valid`` is false.
    """

    is_valid: bool
    reason: str | None = None


@dataclass(frozen=True)
class ParentLinkStatus:
    """Per-cilium parent-link state needed for classification.

    ``cilium_id`` names the cilium; ``has_recorded_parent`` is true
    when the cilium carries a finalized parent link. A cilium without
    a recorded parent is the blocker-emitting case. Stale-link and
    related integrity findings come in via :class:`ParentLinkIntegrityIssue`.
    """

    cilium_id: int
    has_recorded_parent: bool


@dataclass(frozen=True)
class ParentLinkIntegrityIssue:
    """Free-form parent-link integrity finding from the section.

    The section's ``_record_integrity_issues`` produces
    parent-link findings beyond the per-cilium recorded/missing
    distinction (stale links pointing at absent ids, links targeting
    non-accepted nucleus objects, links that require a nucleus mask).
    Those are surfaced as ``PARENT_LINKS`` entries verbatim; this
    dataclass carries the message and optional sub-target so the
    disclosure can route a row-click without re-classifying the string.
    ``object_count`` is how many cilia the one finding names, so the
    category row counts cilia rather than findings.
    """

    message: str
    detail: str | None = None
    object_count: int = 1
    cilium_id: int | None = None
    nucleus_id: int | None = None


@dataclass(frozen=True)
class CiliumGeometryIssue:
    """Per-cilium mask centerline-extractability finding from the section.

    Carries one per-cilium message verbatim. The probe is the
    centerline-sanity check (the centre-line thinning + the BFS-diameter
    traversal) that determines whether a cilium's mask is in a shape
    from which a single endpoint-to-endpoint centerline can be
    extracted at measurement time. Each finding names the cilium id
    and the corrective action.
    """

    message: str
    detail: str | None = None
    cilium_id: int | None = None


@dataclass(frozen=True)
class NucleusObjectIssue:
    """Nucleus-object integrity finding from the section.

    The section's ``_record_integrity_issues`` produces several
    nucleus-side findings (non-accepted-with-status objects, accepted
    objects without a mask, masks without an accepted object, mask
    missing entirely). All are surfaced as ``SOURCE``
    entries verbatim.
    """

    message: str
    detail: str | None = None
    target_tab: WorkflowTab | None = None
    """The tab where the fix happens; ``None`` takes the category default."""
    nucleus_id: int | None = None


@dataclass(frozen=True)
class BasalBodyIntegrityIssue:
    """Basal-body integrity finding from the section.

    Stale annotations for absent cilia, malformed records, points
    outside image bounds. Surfaced as ``BASAL_BODY`` entries
    verbatim.
    """

    message: str
    detail: str | None = None
    cilium_id: int | None = None


@dataclass(frozen=True)
class BasalBodyDecisionStatus:
    """Per-cilium basal-body decision state."""

    cilium_id: int
    decision_recorded: bool


@dataclass(frozen=True)
class ImportedMaskStatus:
    """Per-role imported-mask snapshot for the SOURCE category.

    ``has_imported_pixels`` is true when an imported-from-prediction
    mask is non-empty for the role. Current packages require those
    accepted pixels to carry their own explicit source token; that
    token is independent of any raw predicted companion that may also
    be exported.
    """

    role: str
    has_imported_pixels: bool
    has_imported_prediction_source: bool = False


@dataclass(frozen=True)
class ExportInputs:
    """Snapshot of the inputs the classifier reads.

    Every field is either a primitive value or a tuple of typed
    records. The classifier does no disk I/O and reads no Qt widget;
    the caller is responsible for gathering the fields from whatever
    runtime state holds them.

    Fields with defaults are optional: the classifier skips the
    corresponding gate when the input is empty.
    """

    sample_id: str = ""
    slide_id: str = ""
    annotator: str = ""
    pixel_size_um: float | None = None
    pixel_size_conflict_unresolved: bool = False
    pixel_size_plausibility_unresolved: bool = False
    pixel_size_plausibility_message: str | None = None
    identity_provenance_issue: str | None = None
    source_paths: tuple[Path, ...] = ()
    source_paths_issue: str | None = None
    source_fingerprint: str | None = None
    source_fingerprint_issue: str | None = None
    existing_finalized_package_validity: ExistingPackageValidity | None = None
    content_drift_detected: bool = False
    transient_input_active: bool = False
    channel_markers_assigned: tuple[bool, ...] = ()
    channel_marker_conflict: bool = False
    # Count of channels the loader detected and deferred as contested
    # measurement channels that the user has neither identified nor marked
    # not-measured. These block export until the user makes a deliberate
    # choice; a channel marked not-measured (acknowledged) does not count.
    contested_channels_unacknowledged: int = 0
    nucleus_object_issues: tuple[NucleusObjectIssue, ...] = ()
    parent_links: tuple[ParentLinkStatus, ...] = ()
    parent_link_integrity_issues: tuple[ParentLinkIntegrityIssue, ...] = ()
    basal_body_decisions: tuple[BasalBodyDecisionStatus, ...] = ()
    basal_body_integrity_issues: tuple[BasalBodyIntegrityIssue, ...] = ()
    imported_masks: tuple[ImportedMaskStatus, ...] = ()
    cilium_geometry_issues: tuple[CiliumGeometryIssue, ...] = ()
    measurement_profile_path: Path | None = None
    measurement_profile_recognized: bool = True
    measurement_profile_required: bool = True
    # True when the chosen profile states no minimum nucleus diameter and
    # the sample carries nucleus instances to judge against one. Both halves
    # matter: a semantic-binary nucleus mask has no instances, so the same
    # profile is measurable there and must not be blocked.
    measurement_profile_needs_minimum_nucleus_diameter: bool = False
    measurement_minimum_nucleus_diameter_um: float | None = None
    legacy_unattested_provenance_fields: tuple[str, ...] = ()
    # Batch metadata fields required for leave-one-microscope-out splits
    # and annotator-disjoint evaluation. When any of these is set (i.e.,
    # the grouped-split path is configured), all four are required. When
    # none is set, the blocker rules below are skipped: an unannotated
    # sample in a single-lab dataset does not need these fields.
    batch_microscope: str = ""
    batch_protocol: str = ""
    batch_cell_line: str = ""
    batch_acquisition_date: str = ""


# Public messages the classifier emits. The strings are stable: the
# disclosure and the status line show them verbatim and tests pin them.
_MSG_SAMPLE_ID_MISSING = "enter sample id (Load images tab)"
# The person's name is entered in Settings, as Export also says.
_MSG_ANNOTATOR_MISSING = "enter your name (Settings tab)"
_MSG_PIXEL_SIZE_MISSING = "set pixel size (Load images tab)"
# A pixel size was typed and looks mistaken (ten times what a Keyence
# image of this kind has, for one). The finding that says so carries its
# own sentence; this line stands in when it carries none.
_MSG_PIXEL_SIZE_LOOKS_MISTAKEN = "correct pixel size (Load images tab)"
_MSG_PIXEL_SIZE_CONFLICT = "resolve pixel-size conflict (Load images tab)"
_MSG_TRANSIENT_FIT = (
    "Save or discard the active edit before saving a draft"
)
_MSG_SOURCE_PATH_MISSING = "source image path missing (Load images tab)"
_MSG_SOURCE_FINGERPRINT_MISSING = "source fingerprint missing (Load images tab)"
_MSG_CONTENT_DRIFT = (
    "source image content drifted since load; re-load the sample (Load images tab)"
)
_MSG_IMPORTED_MASK_WITHOUT_SOURCE = (
    "imported {role} mask is missing the accepted source prediction token "
    "(Masks tab)"
)
_MSG_CHANNEL_MARKERS_INCOMPLETE = (
    "assign {n} unassigned channel {noun} (Load images tab)"
)
_MSG_CHANNEL_MARKER_CONFLICT = (
    "two channel markers claim the same channel (Load images tab)"
)
_MSG_CONTESTED_CHANNELS_UNACKNOWLEDGED = (
    "identify {n} detected {noun}, or mark not measured (Load images tab)"
)
_MSG_PARENT_LINK_MISSING = (
    "cilium {cilium_id} has no parent link (Masks › Parent links)"
)
_MSG_BASAL_BODY_MISSING = (
    "cilium {cilium_id} basal body decision pending (Masks › Basal bodies)"
)
_MSG_MEASUREMENT_PROFILE_MISSING = (
    "select a measurement profile (Measure tab)"
)
_MSG_MEASUREMENT_PROFILE_UNRECOGNIZED = (
    "measurement profile not recognized (Measure tab)"
)
# The packaged presets state no minimum nucleus diameter on purpose, so
# measurement refuses any field carrying nucleus instances until one is
# stated. Without this blocker the refusal arrives after the user commits
# to the export: the control looks ready and fails on click, the dishonest
# shape this gate exists to keep off the export button.
_MSG_MEASUREMENT_MINIMUM_NUCLEUS_DIAMETER_MISSING = (
    "state the minimum nucleus diameter (Measure tab)"
)
_MSG_BATCH_MICROSCOPE_PLACEHOLDER = (
    "remove placeholder microscope value, or leave it blank if unknown (Load images tab)"
)
_MSG_BATCH_PROTOCOL_PLACEHOLDER = (
    "remove placeholder protocol value, or leave it blank if unknown (Load images tab)"
)
_MSG_BATCH_CELL_LINE_PLACEHOLDER = (
    "remove placeholder cell line value, or leave it blank if unknown (Load images tab)"
)
_MSG_BATCH_ACQUISITION_DATE_PLACEHOLDER = (
    "remove placeholder acquisition date, or leave it blank if unknown (Load images tab)"
)
_MSG_BATCH_ACQUISITION_DATE_FORMAT = (
    "acquisition date must be a calendar date YYYY-MM-DD, or blank if "
    "unknown (Load images tab)"
)
_MSG_LEGACY_UNATTESTED_PROVENANCE = (
    "re-attest {field} metadata source before finalizing (Load images tab)"
)


def _entry(
    message: str,
    category: BlockerCategory,
    *,
    detail: str | None = None,
    target_tab: WorkflowTab | None = None,
    object_count: int = 1,
    cilium_id: int | None = None,
    nucleus_id: int | None = None,
) -> BlockerEntry:
    """Construct a :class:`BlockerEntry` with the documented tab routing."""

    return BlockerEntry(
        message=message,
        category=category,
        target_tab=target_tab or _CATEGORY_DEFAULT_TAB[category],
        detail=detail,
        object_count=object_count,
        cilium_id=cilium_id,
        nucleus_id=nucleus_id,
    )


def classify_export_blockers(inputs: ExportInputs) -> ExportBlockerReport:
    """Fold a snapshot into a typed :class:`ExportBlockerReport`.

    Emits at most one entry per gate. Nucleus integrity, parent-link,
    basal-body, and cilium-geometry categories emit one entry per
    sub-target. Emission order is enumeration order over the
    snapshot fields; the per-category disclosure regroups by
    :class:`BlockerCategory`.
    """

    entries: list[BlockerEntry] = []
    entries.extend(_classify_identity(inputs))
    entries.extend(_classify_source(inputs))
    entries.extend(_classify_legacy_unattested_provenance(inputs))
    entries.extend(_classify_channel_markers(inputs))
    entries.extend(_classify_nucleus_integrity(inputs))
    entries.extend(_classify_parent_links(inputs))
    entries.extend(_classify_basal_body(inputs))
    entries.extend(_classify_cilium_geometry(inputs))
    entries.extend(_classify_measurement_profile(inputs))
    return ExportBlockerReport(blockers=tuple(entries))


def _classify_identity(inputs: ExportInputs) -> Iterable[BlockerEntry]:
    if inputs.identity_provenance_issue is not None:
        yield _entry(
            inputs.identity_provenance_issue, BlockerCategory.IDENTITY
        )
        # Provenance issue shadows the per-field gates because it
        # already names the field the user must edit.
        return
    # Emission order mirrors the user-facing inspection order: the
    # annotator field comes first because it is the most-frequently-
    # missed identity field, then sample_id, then pixel size. The slide
    # field is optional and never gates finalize: an absent slide simply
    # places the package in a source-fingerprint bucket. Tests pin the
    # first blocker the status label displays; reordering here is a
    # user-visible change.
    if not inputs.annotator.strip():
        yield _entry(
            _MSG_ANNOTATOR_MISSING, BlockerCategory.IDENTITY, target_tab=WorkflowTab.SETTINGS
        )
    if not inputs.sample_id.strip():
        yield _entry(_MSG_SAMPLE_ID_MISSING, BlockerCategory.IDENTITY)
    if inputs.pixel_size_conflict_unresolved:
        yield _entry(_MSG_PIXEL_SIZE_CONFLICT, BlockerCategory.IDENTITY)
    elif inputs.pixel_size_plausibility_unresolved:
        yield _entry(
            inputs.pixel_size_plausibility_message or _MSG_PIXEL_SIZE_LOOKS_MISTAKEN,
            BlockerCategory.IDENTITY,
        )
    elif inputs.pixel_size_um is None or inputs.pixel_size_um <= 0:
        yield _entry(_MSG_PIXEL_SIZE_MISSING, BlockerCategory.IDENTITY)
    elif pixel_size_outside_accepted_range(inputs.pixel_size_um) is not None:
        # The package writer refuses such a value; the reason is shown
        # here, before Finalize is pressed, short enough for the one-line
        # status in Save for training, against the same accepted range.
        low, high = PLAUSIBLE_PIXEL_SIZE_RANGE_UM_PER_PX
        yield _entry(
            f"pixel size {pixel_size_value_text(inputs.pixel_size_um)} µm/px outside "
            f"{low:g}-{high:g} µm/px (Load images tab)",
            BlockerCategory.IDENTITY,
        )
    if inputs.transient_input_active:
        yield _entry(_MSG_TRANSIENT_FIT, BlockerCategory.IDENTITY)
    # Batch metadata (microscope / protocol / cell line / acquisition date)
    # supports grouped-split evaluation but is not required to finalize. A
    # field is frequently auto-populated from OME-TIFF metadata while the
    # others are genuinely unknown, so an empty field means the value is
    # simply unset, not an error: emptiness never blocks. A placeholder value
    # ("unknown", "n/a", ...) is the one batch error worth catching here: a
    # placeholder masquerades as real provenance, and the package contract
    # rejects it at write, so the gate surfaces a readable message before the
    # annotator hits a raw validation error. Whether a grouped split mandates
    # these fields is a cohort-manifest concern, not a per-sample finalize gate
    # (the manifest already carries microscope / protocol / cell_line).
    for value, message in (
        (inputs.batch_microscope, _MSG_BATCH_MICROSCOPE_PLACEHOLDER),
        (inputs.batch_protocol, _MSG_BATCH_PROTOCOL_PLACEHOLDER),
        (inputs.batch_cell_line, _MSG_BATCH_CELL_LINE_PLACEHOLDER),
        (inputs.batch_acquisition_date, _MSG_BATCH_ACQUISITION_DATE_PLACEHOLDER),
    ):
        if value.strip() and is_placeholder_provenance_text(value):
            yield _entry(message, BlockerCategory.IDENTITY)
    # A non-empty acquisition date that is not a YYYY-MM-DD calendar date is
    # rejected by the package write the same way a placeholder is. Header
    # auto-population is normalized to a calendar date at ingestion, so this
    # surfaces a readable message only for a value the annotator typed by hand
    # in a non-date form: without it that value passes the gate and the write
    # then raises a raw error that finalize does not catch.
    acquisition = inputs.batch_acquisition_date.strip()
    if (
        acquisition
        and not is_placeholder_provenance_text(acquisition)
        and not is_iso_calendar_date(acquisition)
    ):
        yield _entry(
            _MSG_BATCH_ACQUISITION_DATE_FORMAT, BlockerCategory.IDENTITY
        )


def _classify_source(inputs: ExportInputs) -> Iterable[BlockerEntry]:
    if inputs.source_paths_issue is not None:
        yield _entry(inputs.source_paths_issue, BlockerCategory.SOURCE)
        # Path issue shadows the fingerprint gate because the
        # fingerprint is computed from the same path.
        return
    if not inputs.source_paths:
        yield _entry(_MSG_SOURCE_PATH_MISSING, BlockerCategory.SOURCE)
        return
    if inputs.source_fingerprint_issue is not None:
        yield _entry(
            inputs.source_fingerprint_issue, BlockerCategory.SOURCE
        )
    elif not inputs.source_fingerprint:
        yield _entry(
            _MSG_SOURCE_FINGERPRINT_MISSING, BlockerCategory.SOURCE
        )
    validity = inputs.existing_finalized_package_validity
    if validity is not None and not validity.is_valid and validity.reason:
        # The section already computed a legible, action-naming reason
        # (collision / current-fingerprint-unreadable / not-a-valid-package);
        # surface it verbatim as the SOURCE blocker rather than overwriting
        # it with a generic line.
        yield _entry(validity.reason, BlockerCategory.SOURCE)
    if inputs.content_drift_detected:
        yield _entry(_MSG_CONTENT_DRIFT, BlockerCategory.SOURCE)
    for entry in inputs.imported_masks:
        if entry.has_imported_pixels and not entry.has_imported_prediction_source:
            yield _entry(
                _MSG_IMPORTED_MASK_WITHOUT_SOURCE.format(role=entry.role),
                BlockerCategory.SOURCE,
                detail=f"role={entry.role}",
                target_tab=WorkflowTab.ANNOTATE,
            )


def _classify_legacy_unattested_provenance(
    inputs: ExportInputs,
) -> Iterable[BlockerEntry]:
    for field_name in inputs.legacy_unattested_provenance_fields:
        yield _entry(
            _MSG_LEGACY_UNATTESTED_PROVENANCE.format(field=field_name),
            BlockerCategory.LEGACY_UNATTESTED_PROVENANCE,
            detail=field_name,
        )


def _classify_channel_markers(inputs: ExportInputs) -> Iterable[BlockerEntry]:
    if inputs.channel_marker_conflict:
        yield _entry(
            _MSG_CHANNEL_MARKER_CONFLICT, BlockerCategory.CHANNEL_MARKERS
        )
        return
    unassigned = sum(1 for assigned in inputs.channel_markers_assigned if not assigned)
    if unassigned > 0:
        noun = "marker" if unassigned == 1 else "markers"
        yield _entry(
            _MSG_CHANNEL_MARKERS_INCOMPLETE.format(n=unassigned, noun=noun),
            BlockerCategory.CHANNEL_MARKERS,
            detail=f"unassigned={unassigned}",
            object_count=unassigned,
        )
    contested = inputs.contested_channels_unacknowledged
    if contested > 0:
        noun = "channel" if contested == 1 else "channels"
        yield _entry(
            _MSG_CONTESTED_CHANNELS_UNACKNOWLEDGED.format(n=contested, noun=noun),
            BlockerCategory.CHANNEL_MARKERS,
            detail=f"contested_unacknowledged={contested}",
            object_count=contested,
        )


def _classify_nucleus_integrity(
    inputs: ExportInputs,
) -> Iterable[BlockerEntry]:
    for issue in inputs.nucleus_object_issues:
        yield _entry(
            issue.message,
            BlockerCategory.SOURCE,
            detail=issue.detail,
            target_tab=issue.target_tab or WorkflowTab.ANNOTATE,
            nucleus_id=issue.nucleus_id,
        )


def _classify_parent_links(inputs: ExportInputs) -> Iterable[BlockerEntry]:
    for record in inputs.parent_links:
        if record.has_recorded_parent:
            continue
        yield _entry(
            _MSG_PARENT_LINK_MISSING.format(cilium_id=record.cilium_id),
            BlockerCategory.PARENT_LINKS,
            detail=f"cilium #{record.cilium_id}",
            cilium_id=int(record.cilium_id),
        )
    for issue in inputs.parent_link_integrity_issues:
        yield _entry(
            issue.message,
            BlockerCategory.PARENT_LINKS,
            detail=issue.detail,
            object_count=issue.object_count,
            cilium_id=issue.cilium_id,
            nucleus_id=issue.nucleus_id,
        )


def _classify_basal_body(inputs: ExportInputs) -> Iterable[BlockerEntry]:
    for record in inputs.basal_body_decisions:
        if record.decision_recorded:
            continue
        yield _entry(
            _MSG_BASAL_BODY_MISSING.format(cilium_id=record.cilium_id),
            BlockerCategory.BASAL_BODY,
            detail=f"cilium #{record.cilium_id}",
            cilium_id=int(record.cilium_id),
        )
    for issue in inputs.basal_body_integrity_issues:
        yield _entry(
            issue.message,
            BlockerCategory.BASAL_BODY,
            detail=issue.detail,
            cilium_id=issue.cilium_id,
        )


def _classify_cilium_geometry(
    inputs: ExportInputs,
) -> Iterable[BlockerEntry]:
    for issue in inputs.cilium_geometry_issues:
        yield _entry(
            issue.message,
            BlockerCategory.CILIUM_GEOMETRY,
            detail=issue.detail,
            cilium_id=issue.cilium_id,
        )


def _classify_measurement_profile(
    inputs: ExportInputs,
) -> Iterable[BlockerEntry]:
    if inputs.measurement_profile_path is None:
        if inputs.measurement_profile_required:
            yield _entry(
                _MSG_MEASUREMENT_PROFILE_MISSING,
                BlockerCategory.MEASUREMENT_PROFILE,
            )
        return
    if not inputs.measurement_profile_recognized:
        yield _entry(
            _MSG_MEASUREMENT_PROFILE_UNRECOGNIZED,
            BlockerCategory.MEASUREMENT_PROFILE,
            detail=str(inputs.measurement_profile_path),
        )
        return
    if (
        inputs.measurement_profile_needs_minimum_nucleus_diameter
        and inputs.measurement_minimum_nucleus_diameter_um is None
    ):
        yield _entry(
            _MSG_MEASUREMENT_MINIMUM_NUCLEUS_DIAMETER_MISSING,
            BlockerCategory.MEASUREMENT_PROFILE,
            detail=(
                "this profile states no minimum, and the sample carries "
                "nucleus instances, so the smallest object counted as a "
                "cell is undeclared"
            ),
        )


__all__ = (
    "BasalBodyDecisionStatus",
    "BasalBodyIntegrityIssue",
    "CiliumGeometryIssue",
    "ExistingPackageValidity",
    "ExportInputs",
    "ImportedMaskStatus",
    "NucleusObjectIssue",
    "ParentLinkIntegrityIssue",
    "ParentLinkStatus",
    "classify_export_blockers",
)
