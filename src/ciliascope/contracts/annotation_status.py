"""Derive the annotation-status summary a canonical sample package carries.

The summary is a function of package content (cilium and nucleus mask
labels, parent links and basal-body annotations) and does not depend on how
that content was obtained, nor on which stains the image carries. The package
reader (arrays read off disk), the writer and the live measurement builder
(in-memory layers) all call this one derivation.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ciliascope.contracts.sample_package import (
    BasalBodyAnnotation,
    ParentLink,
    SampleAnnotationStatus,
    is_finalization_eligible_basal_body,
    is_finalization_eligible_parent_link,
)
from ciliascope.data.labels import foreground_labels


def derive_annotation_status(
    *,
    cilium_labels: frozenset[int],
    cilium_ids: frozenset[int],
    companion_masks: Mapping[str, np.ndarray],
    parent_links: tuple[ParentLink, ...],
    basal_body_annotations: tuple[BasalBodyAnnotation, ...],
    confirmed_no_nuclei: bool = False,
) -> SampleAnnotationStatus:
    """Derive the per-layer annotation status of one sample's content.

    Parameters
    ----------
    cilium_labels : frozenset[int]
        Foreground labels of the cilium mask. Not read: the status is taken
        over ``cilium_ids``.
    cilium_ids : frozenset[int]
        The package's cilium ids: its centerline ids where it has
        centerlines, otherwise the cilium mask labels.
    companion_masks : Mapping[str, np.ndarray]
        Companion masks by role; only ``"nucleus"`` is read.
    parent_links : tuple[ParentLink, ...]
        The package's parent-nucleus links.
    basal_body_annotations : tuple[BasalBodyAnnotation, ...]
        The package's basal-body records.
    confirmed_no_nuclei : bool
        The annotator's statement that the field holds no nuclei.

    Returns
    -------
    SampleAnnotationStatus
        The status of each layer and the record counts.

    Raises
    ------
    ValueError
        If ``confirmed_no_nuclei`` is set while the nucleus mask is absent or
        carries a label.
    """

    cilium_count = len(cilium_ids)
    has_nucleus_mask = "nucleus" in companion_masks
    nucleus_labels = (
        foreground_labels(np.asarray(companion_masks["nucleus"]))
        if has_nucleus_mask
        else frozenset()
    )
    # A nucleus companion mask says the sample annotates nuclei; no mask makes
    # the nucleus layer not applicable. A mask carrying no label is complete
    # only when the annotator stated that the field holds no nuclei: that
    # statement is what tells a field with no nucleus in frame from one whose
    # nuclei nobody drew. Reading a package never empties a nucleus label (the
    # component policy only trims fragments relative to their own label), so
    # an empty mask is one written empty.
    #
    # The reader runs this on the arrays as written, where the stored and
    # derived statuses are compared, and again after its multi-component
    # split; the finalization gate reads the second.
    if confirmed_no_nuclei:
        if not has_nucleus_mask:
            raise ValueError("a field stated to hold no nuclei needs its empty nucleus mask")
        if nucleus_labels:
            raise ValueError(
                f"a field stated to hold no nuclei has {len(nucleus_labels)} "
                "nucleus label(s) in its nucleus mask"
            )
    nucleus_mask_status = (
        "complete"
        if nucleus_labels or confirmed_no_nuclei
        else "incomplete"
        if has_nucleus_mask
        else "not_applicable"
    )
    # A cilium's parent is resolved when a link names its parent nucleus
    # (whoever wrote it) or claims it has none: a person's orphan mark or a
    # cascade model's no-parent answer. A proximity record that found no
    # nucleus in range, or a withdrawn parent, leaves it unresolved.
    resolved_parent_ids = frozenset(
        link.cilium_id
        for link in parent_links
        if is_finalization_eligible_parent_link(link)
    )
    parent_link_status = (
        "not_applicable"
        if not has_nucleus_mask
        else "complete"
        if cilium_ids.issubset(resolved_parent_ids)
        else "incomplete"
    )
    # A cilium's basal decision is resolved by a point, a person's or a
    # model's, or by an explicit not-visible claim.
    resolved_basal_body_ids = frozenset(
        annotation.cilium_id
        for annotation in basal_body_annotations
        if is_finalization_eligible_basal_body(annotation)
    )
    # Basal-body annotation is optional and open on every image, whatever its
    # stains, and the status follows the records the package carries. A package
    # is its annotator's attestation, so suggested points saved in it count as
    # records like placed points and not-visible decisions. No record at all is
    # "not_applicable"; a record for every cilium is "complete"; records for some
    # cilia only are "incomplete".
    basal_body_status = (
        "not_applicable"
        if not basal_body_annotations
        else "complete"
        if cilium_ids.issubset(resolved_basal_body_ids)
        else "incomplete"
    )
    return SampleAnnotationStatus(
        cilium_mask="complete" if cilium_count else "incomplete",
        nucleus_mask=nucleus_mask_status,
        parent_nucleus_links=parent_link_status,
        basal_bodies=basal_body_status,
        cilium_count=cilium_count,
        parent_link_count=len(parent_links),
        explicit_orphan_count=sum(1 for link in parent_links if link.parent_nucleus_id is None),
        basal_body_record_count=len(basal_body_annotations),
    )
