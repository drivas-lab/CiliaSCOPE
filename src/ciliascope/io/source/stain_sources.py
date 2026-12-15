"""Display tags mapping channel ``marker_id_source`` provenance to short UI labels.

Distinguishes single-file metadata vs per-file names for ``inferred``, and
user-written conventions vs manual edits for ``user_confirmed``.
"""

from __future__ import annotations

from collections.abc import Collection

from ciliascope.contracts.channels import SampleChannels

FROM_FILE_NAME = "from file name"
FROM_FILE_METADATA = "from file metadata"
FROM_YOUR_PATTERN = "from your pattern"
SET_BY_YOU = "set by you"
SET_FOR_FOLDER = "set for folder"


def stain_source_tag(
    marker_id_source: str | None,
    *,
    planes_of_one_file: bool,
    from_written_convention: bool = False,
) -> str | None:
    """Map ``marker_id_source`` to a display tag
    (``FROM_FILE_METADATA``/``FROM_FILE_NAME`` for ``inferred``, ``SET_FOR_FOLDER``
    for ``cohort_manifest``, ``FROM_YOUR_PATTERN``/``SET_BY_YOU`` for
    ``user_confirmed``), or ``None`` if unknown.
    """

    if marker_id_source == "inferred":
        return FROM_FILE_METADATA if planes_of_one_file else FROM_FILE_NAME
    if marker_id_source == "cohort_manifest":
        return SET_FOR_FOLDER
    if marker_id_source == "user_confirmed":
        return FROM_YOUR_PATTERN if from_written_convention else SET_BY_YOU
    return None


def channel_stain_sources(
    channels: SampleChannels,
    *,
    planes_of_one_file: bool,
    from_written_convention: Collection[int] = (),
) -> dict[int, str]:
    """Return ``{channel_index: stain_source_tag}`` for every channel in ``channels``
    with a known source.
    """

    sources: dict[int, str] = {}
    for assignment in channels.assignments:
        tag = stain_source_tag(
            assignment.marker_id_source,
            planes_of_one_file=planes_of_one_file,
            from_written_convention=assignment.index in from_written_convention,
        )
        if tag is not None:
            sources[assignment.index] = tag
    return sources
