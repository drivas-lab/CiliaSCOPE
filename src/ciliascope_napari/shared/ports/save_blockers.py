"""Save-blocker vocabulary shared by Save for training and the dock chrome.

A sample cannot be saved for training while any :class:`BlockerEntry` is
active. Each entry is filed under a closed :class:`BlockerCategory` and names
the :class:`WorkflowTab` where the user fixes it; an
:class:`ExportBlockerReport` groups the entries. The plain-text formatters
render a report as the category-row titles and bullet lines the disclosure in
Save for training shows, so the status footer and the save-blocker routing can
describe blockers without building the disclosure widget. No Qt imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ciliascope.name_lists import TOOLTIP_NAMES_SHOWN, some_names
from ciliascope_napari.shared.ports.workflow_tabs import WorkflowTab


class BlockerCategory(str, Enum):
    """Closed set of export-blocker categories.

    Adding a category means changing this enum, the classifier, and the
    disclosure renderer together; nothing derives the set at runtime.
    """

    IDENTITY = "identity"
    SOURCE = "source"
    LEGACY_UNATTESTED_PROVENANCE = "legacy_unattested_provenance"
    CHANNEL_MARKERS = "channel_markers"
    PARENT_LINKS = "parent_links"
    BASAL_BODY = "basal_body"
    MEASUREMENT_PROFILE = "measurement_profile"
    CILIUM_GEOMETRY = "cilium_geometry"


@dataclass(frozen=True)
class BlockerEntry:
    """One reason the export gate refuses finalization.

    ``message`` is the user-facing reason. ``category`` picks the
    disclosure row it is grouped under, and ``target_tab`` the tab a
    click on it opens. ``detail`` optionally names the offending item
    (``"cilium #7"``, ``"channel C02"``) next to the message.
    ``object_count`` is how many of the things the category row counts
    this one entry stands for: one finding that names five undecided
    cilia, or three unassigned channels, counts five or three.
    ``cilium_id`` is the one cilium the entry is about, when it is about
    one; the category row counts a cilium named by several entries once.
    ``nucleus_id`` is the one nucleus the entry is about, when it is about
    one. A click on the entry selects and centres that cilium or nucleus.
    """

    message: str
    category: BlockerCategory
    target_tab: WorkflowTab
    detail: str | None = None
    object_count: int = 1
    cilium_id: int | None = None
    nucleus_id: int | None = None


@dataclass(frozen=True)
class ExportBlockerReport:
    """Grouped report the disclosure renders."""

    blockers: tuple[BlockerEntry, ...] = field(default_factory=tuple)

    def by_category(
        self,
    ) -> dict[BlockerCategory, tuple[BlockerEntry, ...]]:
        """Return per-category entry tuples in enum-declaration order.

        Empty categories are present in the returned dict with an
        empty tuple so the disclosure can show a "no blockers" row
        per category without re-doing the grouping logic.
        """

        grouped: dict[BlockerCategory, list[BlockerEntry]] = {
            category: [] for category in BlockerCategory
        }
        for entry in self.blockers:
            grouped[entry.category].append(entry)
        return {
            category: tuple(entries) for category, entries in grouped.items()
        }

    def is_blocked(self) -> bool:
        """True when the report holds at least one entry."""

        return bool(self.blockers)

    def short_summary(self) -> str:
        """One-line summary for the primary blocker.

        Returns the first entry's message verbatim. When more than
        one entry is held, appends ``(+N more)`` so the consumer
        knows the disclosure is multi-row. Any prefix wrapping (e.g.
        ``"blocked: "``) and width-based truncation are
        UI concerns and live at the consumer; this contract is
        intentionally bare.
        """

        if not self.blockers:
            return ""
        head = self.blockers[0].message
        extra = len(self.blockers) - 1
        if extra == 0:
            return head
        return f"{head} (+{extra} more)"


# Singular and plural forms for the category-row title. The text is
# user-facing so it reads as scientific prose: "Cilium has a geometry
# issue" / "5 cilia have geometry issues", not "1 cilium-geometry
# blocker" / "5 cilium-geometry blockers". The singular form omits a
# leading count because the expanded entry list already names the
# single offender; the plural template carries the count via
# ``{count}`` since the entry list summarises multiple offenders.
_CATEGORY_ROW_TITLE_FORMS: dict[BlockerCategory, tuple[str, str]] = {
    BlockerCategory.IDENTITY: (
        "Sample details to complete",
        "{count} sample details to complete",
    ),
    BlockerCategory.SOURCE: (
        "Source images need attention",
        "{count} source image problems",
    ),
    BlockerCategory.LEGACY_UNATTESTED_PROVENANCE: (
        "Record of origin missing",
        "{count} records of origin missing",
    ),
    BlockerCategory.CHANNEL_MARKERS: (
        "Channel marker to confirm",
        "{count} channel markers to confirm",
    ),
    BlockerCategory.PARENT_LINKS: (
        "Parent link missing",
        "{count} parent links missing",
    ),
    BlockerCategory.BASAL_BODY: (
        "Basal-body decision pending",
        "{count} basal-body decisions pending",
    ),
    BlockerCategory.MEASUREMENT_PROFILE: (
        "Measurement profile needed",
        "{count} measurement profile problems",
    ),
    BlockerCategory.CILIUM_GEOMETRY: (
        "Cilium has a geometry issue",
        "{count} cilia have geometry issues",
    ),
}


def category_object_count(entries: tuple[BlockerEntry, ...]) -> int:
    """How many things one category's entries name, for its row title.

    Each entry counts its ``object_count``. Entries about the same cilium
    (one ``cilium_id``) count it once, since one cilium can fail two checks
    in the same category; the titles count cilia, not findings.
    """

    total = 0
    cilia_counted: set[int] = set()
    for entry in entries:
        if entry.cilium_id is not None:
            if entry.cilium_id in cilia_counted:
                continue
            cilia_counted.add(entry.cilium_id)
        total += entry.object_count
    return total


def category_row_title(category: BlockerCategory, count: int) -> str:
    """Return the category-row title for ``count`` objects.

    ``count`` comes from :func:`category_object_count`. Uses the singular
    form when ``count == 1``, the plural template otherwise.
    """

    singular, plural_template = _CATEGORY_ROW_TITLE_FORMS[category]
    if count == 1:
        return singular
    return plural_template.format(count=count)


def format_blocker_report_details(report: ExportBlockerReport) -> str:
    """Plain-text mirror of the rendered disclosure."""

    if not report.blockers:
        return ""
    sections: list[str] = []
    grouped = report.by_category()
    for category in BlockerCategory:
        entries = grouped[category]
        if not entries:
            continue
        bullet_lines = [
            f"  * {entry.message} [{workflow_tab_chip_text(entry.target_tab)}]"
            for entry in entries
        ]
        title = category_row_title(category, category_object_count(entries))
        # A category may hold one entry per cilium; the disclosure rows
        # count them, and the text names the first twenty.
        sections.append(f"{title}:\n" + some_names(bullet_lines, shown=TOOLTIP_NAMES_SHOWN, separator="\n"))
    return "\n\n".join(sections)


def format_active_blockers_only(report: ExportBlockerReport) -> str:
    """Same text as :func:`format_blocker_report_details`, which already
    omits categories with no entries."""

    return format_blocker_report_details(report)


def workflow_tab_chip_text(tab: WorkflowTab) -> str:
    """User-facing tab label shown in blocker rows."""

    labels = {
        WorkflowTab.LOAD: "Load images",
        WorkflowTab.RUN: "Find objects",
        WorkflowTab.ANNOTATE: "Masks",
        WorkflowTab.PARENT_LINKS: "Masks › Parent links",
        WorkflowTab.SAVE: "Masks › Save for training",
        WorkflowTab.BASAL: "Masks › Basal bodies",
        WorkflowTab.METADATA: "Load images · Details",
        WorkflowTab.SETTINGS: "Settings",
    }
    return labels[tab]
