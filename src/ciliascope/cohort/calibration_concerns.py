"""Pixel-size checks before pooling measurements across a folder."""

from __future__ import annotations

from collections import Counter

__all__ = ["calibration_concerns"]

_READ_FROM_FILE = frozenset(
    {
        "tiff_metadata_ome",
        "tiff_metadata_ome_pitch_corrected",
        "tiff_metadata_baseline",
        "imagej_metadata",
        "leica_xml",
        "keyence_xml",
    }
)
"""Pixel-size sources read out of the image or its vendor sidecar; every
other source (an annotation file, a sample metadata file, a value the user
typed) was entered by a person at some point and is worth a second look.
A value from the image's ImageJ metadata is the file's own number."""


def calibration_concerns(statuses) -> list[str]:
    """Return prefixes in input order for images whose spatial calibration needs review
    before pooling.

    Pixel sizes in µm/px are rounded to six decimal places and counted once per
    ``sample_id``. Flags any image with a missing value, a value outside the unique
    mode (or every image when the mode is tied or all values are missing), or a
    ``pixel_size_source`` other than image or vendor metadata.
    """

    statuses = tuple(statuses)
    sizes = {
        s.sample_id: round(float(s.pixel_size_um), 6)
        for s in statuses
        if s.pixel_size_um is not None
    }
    counts = Counter(sizes.values())
    common = None
    if counts:
        top = max(counts.values())
        modes = [size for size, count in counts.items() if count == top]
        common = modes[0] if len(modes) == 1 else None
    concerns: list[str] = []
    for status in statuses:
        size = sizes.get(status.sample_id)
        if (
            size is None
            or common is None
            or size != common
            or str(status.pixel_size_source or "") not in _READ_FROM_FILE
        ):
            concerns.append(status.prefix)
    return concerns
