"""Resolution of which parts of Masks are unavailable on the current image.

The plugin hides a section entirely when the image's own settings or its
masks leave the section's prerequisites unmet. The footer names each
hidden section with what the user does to bring it back, so an annotator
opening an unfamiliar folder is not left looking for a missing section.

:func:`resolve_inactive_sections` returns the ``(name, title, reason)``
entries the footer renders. The function is pure: it reads the image's
per-image settings and whether its cilium mask holds objects. Whether the
cilium model has a channel to read is a Find objects question and is
answered on that tab, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

from ciliascope.contracts.channels import SampleChannels, SpecOverrides


@dataclass(frozen=True)
class InactiveSection:
    """One Masks section that is hidden on the current sample.

    ``title`` is the section's name as the dock shows it; ``reason`` says
    what brings it back, written to follow the title after a colon.
    """

    name: str
    title: str
    reason: str


_BASAL_BODY_PER_SAMPLE_DISABLED_REASON = (
    "turned off for this image in Load images › Details › Per-image overrides."
)
_PARENT_LINKS_NEEDS_CILIA_REASON = "draw a cilium first."


def resolve_inactive_sections(
    channels: SampleChannels | None,
    spec_overrides: SpecOverrides | None,
    *,
    has_cilium_objects: bool | None = None,
) -> tuple[InactiveSection, ...]:
    """Return the entries the inactive-sections footer renders.

    ``has_cilium_objects`` says whether the cilium mask holds at least one
    object; Parent links needs one, and nothing more, since a cilium with no
    nucleus in frame is answered there with an orphan mark. ``None`` means
    the caller does not know, and no Parent links entry is made.
    Basal bodies is open on every image whatever its stains, so it is listed
    only when the image's per-image setting turns it off.
    Returns an empty tuple when every section is available, so the
    footer widget can stay hidden in the common case.
    """

    entries: list[InactiveSection] = []
    if channels is None or len(channels) == 0:
        return ()
    overrides = spec_overrides if spec_overrides is not None else SpecOverrides()

    if has_cilium_objects is False:
        entries.append(
            InactiveSection(
                name="parent_links",
                title="Parent links",
                reason=_PARENT_LINKS_NEEDS_CILIA_REASON,
            )
        )

    if overrides.basal_body_suggestion_disabled:
        entries.append(
            InactiveSection(
                name="basal_body",
                title="Basal bodies",
                reason=_BASAL_BODY_PER_SAMPLE_DISABLED_REASON,
            )
        )

    return tuple(entries)
