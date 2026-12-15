"""In-memory loaded sample payload.

:class:`SamplePayload` is the result of reading a canonical sample package:
the verified image, primary mask, companion masks, per-object masks, and the
load-time split bookkeeping. It is the contract type the measurement layer
consumes, so it sits beside the package schema below the io readers and
writers that construct it. The per-object mask container and split-record
types appear only in field annotations and are imported under
``TYPE_CHECKING``, so this module carries no runtime dependency on the
layers that own them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ciliascope.contracts.sample_package import SampleAnnotationStatus, SamplePackage

if TYPE_CHECKING:
    from ciliascope.data.bbox_mask import BBoxMask
    from ciliascope.data.nucleus_component_policy import DroppedComponent
    from ciliascope.instance_edit.normalize import SplitRecord


@dataclass(frozen=True)
class SamplePayload:
    """One sample package read and verified: its records, arrays and load-time bookkeeping."""

    package: SamplePackage
    image: np.ndarray
    mask: np.ndarray
    companion_masks: dict[str, np.ndarray]
    # ``package`` is the working copy: reading a package applies the load-time
    # policies and updates the records they affect (a record invalidated by
    # splitting a multi-component cilium label is dropped; a parent link to a
    # split nucleus is moved to the nearest piece, or cleared when two pieces
    # are equally near).
    # ``stored_package`` is the same package as it was written. The two differ
    # by a view, not by a correction, so anything rewriting the package on disk
    # works from ``stored_package`` and measurement works from ``package``.
    # ``None`` means the payload was assembled in memory rather than read from
    # a package directory, and so has nothing stored to preserve.
    stored_package: SamplePackage | None = None
    cilium_object_masks: dict[int, BBoxMask] = field(default_factory=dict)
    nucleus_object_masks: dict[int, BBoxMask] = field(default_factory=dict)
    mask_splits: tuple[SplitRecord, ...] = ()
    companion_mask_splits: dict[str, tuple[SplitRecord, ...]] = field(default_factory=dict)
    companion_speck_drops: dict[str, tuple[DroppedComponent, ...]] = field(
        default_factory=dict
    )
    post_split_annotation_status: SampleAnnotationStatus | None = None
    dropped_parent_link_count: int = 0
    dropped_basal_body_record_count: int = 0
    # What the read did to the parent links that named a nucleus label split
    # into pieces: the cilia whose link now names another piece, with that
    # piece's label, and the cilia whose link was cleared because two pieces
    # were equally near.
    parent_nucleus_after_split: dict[int, int] = field(default_factory=dict)
    parent_links_cleared_equally_near: tuple[int, ...] = ()
