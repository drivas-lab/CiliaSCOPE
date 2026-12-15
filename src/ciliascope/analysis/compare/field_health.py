"""Per-image counts a scientist checks before trusting a comparison.

Before reading a dose response, a biologist looks at whether the fields were
healthy: how many nuclei each image held, how many cilia were found, and how
many of those cilia the measurement could not place on a nucleus. This module
summarises those counts per group from the
:class:`~.run_folder.FieldCounts` read with each run folder, so the table can
be built before the comparison is run, and rebuilt after every change of
assignment, without reading a file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median

from .project import AnalysisProject
from .run_folder import RunFolder, RunFolderImage

UNAVAILABLE = "—"
"""A cell whose count no image of the group recorded."""


@dataclass(frozen=True)
class ImageCounts:
    """The field counts of one included, grouped image.

    Attributes
    ----------
    group : str
        The image's group.
    sample_id : str
        The image's sample identifier.
    nuclei, cilia, parentage_cilia : int or None
        As in :class:`~.run_folder.FieldCounts`; ``None`` when not recorded.
    unresolved_fraction : float or None
        ``FieldCounts.unresolved_parent_fraction``; ``None`` when not recorded.
    """

    group: str
    sample_id: str
    nuclei: int | None
    cilia: int | None
    parentage_cilia: int | None
    unresolved_fraction: float | None


def image_counts(
    project: AnalysisProject, runs: Mapping[str, RunFolder]
) -> tuple[ImageCounts, ...]:
    """The nucleus and cilium counts of every included, grouped image.

    Parameters
    ----------
    project : AnalysisProject
        The comparison; images are taken in its order.
    runs : Mapping[str, RunFolder]
        The read run folders by run id. An image whose run is absent is
        skipped; an image its run does not list has every count ``None``.

    Returns
    -------
    tuple of ImageCounts
    """

    counts: list[ImageCounts] = []
    by_run: dict[str, dict[str, RunFolderImage]] = {
        run_id: {image.sample_id: image for image in run.images} for run_id, run in runs.items()
    }
    for image in project.images:
        if not image.include or image.group is None:
            continue
        run_images = by_run.get(image.run_id)
        if run_images is None:
            continue
        run_image = run_images.get(image.sample_id)
        field = None if run_image is None else run_image.field_counts
        counts.append(
            ImageCounts(
                group=image.group,
                sample_id=image.sample_id,
                nuclei=None if field is None else field.nuclei,
                cilia=None if field is None else field.cilia,
                parentage_cilia=None if field is None else field.parentage_cilia,
                unresolved_fraction=None if field is None else field.unresolved_parent_fraction,
            )
        )
    return tuple(counts)


def field_health_table(
    project: AnalysisProject, runs: Mapping[str, RunFolder]
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Summarize counts by group as image medians and ranges. Pool unresolved parentage
    across images with both counts and fractions. Its denominator includes edge-cut
    cilia, so it can exceed the measured count.
    """

    headers = (
        "Group",
        "Images",
        "Nuclei",
        "Cilia measured",
        "Parent not decided",
    )
    by_group: dict[str, list[ImageCounts]] = {}
    for item in image_counts(project, runs):
        by_group.setdefault(item.group, []).append(item)
    rows = []
    for group in project.groups():
        items = by_group.get(group, [])
        rows.append(
            (
                group,
                str(len(items)),
                _median_and_range([item.nuclei for item in items]),
                _median_and_range([item.cilia for item in items]),
                _unresolved_summary(items),
            )
        )
    return headers, tuple(rows)


def _median_and_range(values: Sequence[int | None]) -> str:
    known = [value for value in values if value is not None]
    if not known:
        return UNAVAILABLE
    low, high = min(known), max(known)
    middle = median(known)
    middle_text = f"{middle:g}"
    if low == high:
        return middle_text
    return f"{middle_text} ({low} to {high})"


def _unresolved_summary(items: Sequence[ImageCounts]) -> str:
    total_cilia = 0
    unresolved = 0.0
    known = 0
    for item in items:
        if item.parentage_cilia is None or item.unresolved_fraction is None:
            continue
        known += 1
        total_cilia += item.parentage_cilia
        unresolved += item.unresolved_fraction * item.parentage_cilia
    if not known:
        return UNAVAILABLE
    count = int(round(unresolved))
    if count == 0:
        return "none"
    share = 100.0 * unresolved / total_cilia if total_cilia else 0.0
    return f"{count} of {total_cilia} counted ({share:.1f}%)"


__all__ = ["UNAVAILABLE", "ImageCounts", "field_health_table", "image_counts"]
