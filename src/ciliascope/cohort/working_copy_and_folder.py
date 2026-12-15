"""Compare live canvas masks against the working copy and folder package using manifest
digests and absence declarations without opening arrays. Confirmed absence of nuclei
takes precedence over the nucleus digest because packaging may write an empty mask.
An unreadable package allows only object-count comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ciliascope.cohort.working_store import CohortWorkingStore
from ciliascope.hashing import hash_sample_array
from ciliascope.io.workspace.working_annotations import (
    WorkingAnnotationInventory,
    WorkingSnapshotMaskRecord,
    nucleus_mask_identity,
)


@dataclass(frozen=True)
class CanvasMasks:
    """Live mask SHA-256 digests, object presence and confirmed-absence flags for an
    open image.

    ``confirmed_no_nuclei`` is kept only when the nucleus mask is absent or empty.
    """

    cilium_sha256: str | None
    nucleus_sha256: str | None
    confirmed_no_cilia: bool
    holds_objects: bool
    confirmed_no_nuclei: bool = False

    @property
    def nucleus_identity(self) -> str | None:
        """Nucleus identity accounting for confirmed absence."""
        return nucleus_mask_identity(
            self.nucleus_sha256, confirmed_no_nuclei=self.confirmed_no_nuclei
        )


def canvas_masks(
    cilium_mask: Any | None,
    nucleus_mask: Any | None,
    *,
    confirmed_no_cilia: bool,
    confirmed_no_nuclei: bool = False,
) -> CanvasMasks:
    """Hash live masks with the package convention and summarize object presence,
    clearing ``confirmed_no_nuclei`` if ``nucleus_mask`` contains objects.
    """

    def digest(mask: Any | None) -> str | None:
        return None if mask is None else hash_sample_array(np.asarray(mask))

    nucleus_holds_objects = nucleus_mask is not None and bool(np.any(np.asarray(nucleus_mask)))
    return CanvasMasks(
        cilium_sha256=digest(cilium_mask),
        nucleus_sha256=digest(nucleus_mask),
        confirmed_no_cilia=bool(confirmed_no_cilia),
        holds_objects=nucleus_holds_objects
        or (cilium_mask is not None and bool(np.any(np.asarray(cilium_mask)))),
        # A nucleus drawn on the canvas withdraws the statement.
        confirmed_no_nuclei=bool(confirmed_no_nuclei) and not nucleus_holds_objects,
    )


def _package_identity(recorded: tuple) -> tuple:
    cilium_sha256, nucleus_sha256, declared_no_cilia, declared_no_nuclei = recorded
    return (
        cilium_sha256,
        nucleus_mask_identity(nucleus_sha256, confirmed_no_nuclei=declared_no_nuclei),
        declared_no_cilia,
        declared_no_nuclei,
    )


def canvas_shows_the_folders_package(
    store: CohortWorkingStore, sample_id: str, canvas: CanvasMasks
) -> bool:
    """Return ``True`` only when ``sample_id`` has a readable package mask record
    matching ``canvas`` in both mask identities and both absence declarations.
    """

    recorded = store.package_mask_record(sample_id)
    if recorded is None:
        return False
    return (
        canvas.cilium_sha256,
        canvas.nucleus_identity,
        canvas.confirmed_no_cilia,
        canvas.confirmed_no_nuclei,
    ) == _package_identity(recorded)


def canvas_is_saved_in_the_folder(
    store: CohortWorkingStore, sample_id: str, canvas: CanvasMasks, *, write_pending: bool
) -> bool:
    """Return ``True`` when no write is pending and the folder holds a matching package
    for ``canvas``, returning ``False`` on missing package, mismatch or ``OSError``.
    """

    if write_pending:
        return False
    try:
        return store.has_package(sample_id) and canvas_shows_the_folders_package(
            store, sample_id, canvas
        )
    except OSError:
        return False


def masks_erased_from_folder(
    store: CohortWorkingStore, sample_id: str, canvas: CanvasMasks
) -> bool:
    """Return ``True`` when ``canvas`` holds no objects and ``sample_id`` has a readable
    package whose mask identities differ (without inspecting saved object counts).
    """

    if canvas.holds_objects or not store.has_package(sample_id):
        return False
    recorded = store.package_mask_record(sample_id)
    if recorded is None:
        return False
    return (canvas.cilium_sha256, canvas.nucleus_identity) != _package_identity(recorded)[:2]


@dataclass(frozen=True)
class HeldOnlyInWorkingCopy:
    """Recovery-copy differences not present in the open image or folder package:
    unsaved masks, a later full erasure, a newer absence declaration, or
    ``undecided`` when edit order cannot be determined.
    """

    in_folder: bool
    masks: bool
    erased: bool
    declaration: bool
    undecided: bool = False

    @property
    def anything(self) -> bool:
        """Whether any difference or unresolved edit order was found."""
        return self.masks or self.erased or self.declaration or self.undecided


NOTHING_HELD_ONLY_IN_WORKING_COPY = HeldOnlyInWorkingCopy(
    in_folder=False, masks=False, erased=False, declaration=False
)


def held_only_in_working_copy(
    store: CohortWorkingStore | None,
    sample_id: str | None,
    canvas: CanvasMasks,
    working: WorkingSnapshotMaskRecord | None,
    inventory: WorkingAnnotationInventory | None,
) -> HeldOnlyInWorkingCopy:
    """Identify masks, erasures or absence declarations held only in the working copy.
    Without a folder package, compares object presence and declarations against
    ``canvas``. With a package, reports later or undecided recovery changes only
    while ``canvas`` matches that package. Missing ``working`` or ``inventory``
    reports no differences.
    """

    if working is None or inventory is None:
        return NOTHING_HELD_ONLY_IN_WORKING_COPY
    holds_objects = bool(inventory.cilia or inventory.nuclei or inventory.cilium_is_semantic)
    in_folder = store is not None and sample_id is not None and store.has_package(sample_id)
    if not in_folder:
        return HeldOnlyInWorkingCopy(
            in_folder=False,
            masks=holds_objects and not canvas.holds_objects,
            erased=False,
            declaration=(working.confirmed_no_cilia and not canvas.confirmed_no_cilia)
            or (working.confirmed_no_nuclei and not canvas.confirmed_no_nuclei),
        )
    if not canvas_shows_the_folders_package(store, sample_id, canvas):
        return HeldOnlyInWorkingCopy(in_folder=True, masks=False, erased=False, declaration=False)
    later = store.later_in_working_copy(sample_id, working)
    return HeldOnlyInWorkingCopy(
        in_folder=True,
        masks=later.masks and holds_objects,
        # The working copy can be the later one with no object left in it:
        # every mask was erased and that write did not reach the folder,
        # whose masks are then on the canvas again.
        erased=later.masks and not holds_objects and canvas.holds_objects,
        declaration=later.declaration,
        undecided=later.undecided,
    )


def autosave_would_bury_working_copy(
    store: CohortWorkingStore | None,
    sample_id: str | None,
    canvas: CanvasMasks,
    working: WorkingSnapshotMaskRecord | None,
    inventory: WorkingAnnotationInventory | None,
) -> bool:
    """Return ``True`` if autosaving ``canvas`` would supersede recoverable work in the
    newest working-copy generation.

    True when ``canvas`` matches a folder package that the working copy is later than
    (or ``undecided`` against), or when there is no package and ``canvas`` is empty
    and undeclared while the working copy holds masks or declarations.
    """

    if working is None or inventory is None:
        return False
    if store is not None and sample_id is not None and store.has_package(sample_id):
        # Any later state of the working copy counts, an empty one included.
        if not canvas_shows_the_folders_package(store, sample_id, canvas):
            return False
        later = store.later_in_working_copy(sample_id, working)
        # A working copy that may be the later one is kept as the one a
        # restore brings back, as one known to be later is.
        return later.masks or later.declaration or later.undecided
    holds_work = bool(
        inventory.cilia
        or inventory.nuclei
        or inventory.cilium_is_semantic
        or working.confirmed_no_cilia
        or working.confirmed_no_nuclei
    )
    return (
        holds_work
        and not canvas.holds_objects
        and not canvas.confirmed_no_cilia
        and not canvas.confirmed_no_nuclei
    )


def working_copy_covers_unread_package(
    record: Mapping[str, Any] | None, inventory: WorkingAnnotationInventory | None
) -> bool:
    """Return ``True`` when ``inventory`` has at least the integer ``cilium_count`` and
    ``nucleus_count`` recorded in ``record``.

    Used as a safety gate over an unreadable package. Counts alone cannot prove that
    individual masks match.
    """

    if inventory is None or record is None:
        return False
    cilia = record.get("cilium_count")
    nuclei = record.get("nucleus_count")
    if not isinstance(cilia, int) or not isinstance(nuclei, int):
        return False
    return inventory.cilia >= cilia and inventory.nuclei >= nuclei
