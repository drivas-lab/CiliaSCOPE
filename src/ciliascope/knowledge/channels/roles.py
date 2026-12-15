"""Which marker each image channel carries, and why.

The loader presents three role rows (nucleus, cilium, basal body). Each role
names a canonical fluorophore marker: the marker the bootstrap nucleus and
cilium runners require, and pericentrin for the basal-body row. Picking the
nucleus or basal-body role keeps a compatible stain already on the channel,
or writes its canonical marker when no compatible stain is present. A
per-channel marker override takes precedence over either role. The cilium
role writes no marker. A field may carry several cilium stains (ARL13B,
acetylated tubulin, Smoothened), each
declared on its channel with the channel's marker choice and kept there
whatever the roles say; Role = Cilium only names which of them the cilium
model reads, so it never records a stain nobody declared. Basal-body review
needs neither the row nor any particular stain. A channel's marker identity drives which measurements run on it
and what an export records, so the rule that turns the user's role picks,
per-channel marker overrides, and the loader's own inferences into one marker
per channel lives here, independent of any widget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ciliascope.knowledge.markers import MarkerLibrary

# Role rows in the order the loader presents them. The basal-body row's id is
# "pericentrin", the name it has always been stored under.
CHANNEL_ROLE_IDS: tuple[str, ...] = ("nucleus", "cilium", "pericentrin")

# The marker the basal-body row writes when no compatible stain or explicit
# override is present. A channel stained for another centrosome marker keeps
# that marker when the role is picked.
BASAL_BODY_ROLE_MARKER_ID = "pericentrin"


def marker_id_for_role(role_id: str) -> str | None:
    """Return the canonical fluorophore marker id a role binds.

    Nucleus and cilium read their fluorophore from the bootstrap bindings;
    the basal-body row writes ``BASAL_BODY_ROLE_MARKER_ID``. The cilium
    role's marker is the stain the cilium model was trained on, and it is
    never written onto a channel because the role was picked
    (:func:`resolve_channel_markers`).
    """

    from ciliascope.knowledge.channels.input_bindings import (
        CILIUM_MODEL_BINDING,
        NUCLEUS_RUNNER_BINDING,
    )

    if role_id == "nucleus":
        return NUCLEUS_RUNNER_BINDING.required_marker_id
    if role_id == "cilium":
        return CILIUM_MODEL_BINDING.required_marker_id
    if role_id == "pericentrin":
        return BASAL_BODY_ROLE_MARKER_ID
    return None


def role_id_for_marker(marker_id: str | None) -> str | None:
    """Return the role whose canonical marker is exactly ``marker_id``.

    Only the canonical markers imply a role. Another bindable marker, even
    one sharing a library category (acetylated tubulin beside ARL13B in
    ``cilium-body``), does not assign a role by itself, so it is not demoted
    as a duplicate claim on the role.
    """

    if not marker_id:
        return None
    for role_id in CHANNEL_ROLE_IDS:
        if marker_id == marker_id_for_role(role_id):
            return role_id
    return None


def marker_can_carry_role(
    marker_id: str | None, role_id: str, library: MarkerLibrary
) -> bool:
    """Whether a channel's stain is compatible with a role.

    The stain must be bindable: an identity a channel can actually hold,
    rather than "not measured" or another placeholder. Its library category
    must match the role's canonical marker: nuclear dyes carry Nucleus,
    centrosome stains carry Basal body, and cilium-body stains carry Cilium.
    An absent stain, an unknown marker id, or an unknown role carries none.
    This tests compatibility only; it neither assigns roles nor chooses
    the channel the cilium model reads.
    """

    canonical_marker_id = marker_id_for_role(role_id)
    if marker_id is None or canonical_marker_id is None:
        return False
    marker = library.get(marker_id)
    canonical_marker = library.get(canonical_marker_id)
    return (
        marker is not None
        and marker.bindable
        and canonical_marker is not None
        and marker.category == canonical_marker.category
    )


def sole_channel_for_role(
    marker_ids: Sequence[str | None],
    role_id: str,
    library: MarkerLibrary,
    *,
    taken: frozenset[int] = frozenset(),
) -> int | None:
    """The one channel whose stain implies a role, or ``None``.

    A channel carrying the role's canonical marker (DAPI for Nucleus,
    pericentrin for Basal body) implies the role through
    :func:`role_id_for_marker`, and then no other channel does. When no channel
    carries it, a stain of the same
    library category implies it if exactly one channel outside ``taken``
    carries such a stain: the image's only nuclear dye is its nucleus
    channel, whether DAPI or Hoechst, as the folder planner reads it. Two
    candidates leave the role for the person to give. The Cilium role is
    never implied here; it names the channel the cilium model reads.
    """

    if role_id == "cilium" or any(role_id_for_marker(m) == role_id for m in marker_ids):
        return None
    candidates = [
        index
        for index, marker_id in enumerate(marker_ids)
        if index not in taken and marker_can_carry_role(marker_id, role_id, library)
    ]
    return candidates[0] if len(candidates) == 1 else None


def resolve_channel_markers(
    n_channels: int,
    *,
    prior_marker_ids: Sequence[str | None],
    prior_sources: Mapping[int, str | None],
    role_selection: Mapping[str, int | None],
    role_sources: Mapping[str, str],
    marker_overrides: Mapping[int, str],
    library: MarkerLibrary,
) -> tuple[tuple[str | None, ...], tuple[str | None, ...]]:
    """Resolve one marker, and the source of that decision, per channel.

    Precedence, highest first:

    1. An explicit per-channel marker override (a marker the user picked
       that is not the role's canonical fluorophore, as when the cilium
       channel is stained for acetylated tubulin rather than ARL13B) wins
       outright and is recorded as ``user_confirmed``.
    2. Otherwise the nucleus or basal-body role assigned to the channel
       keeps a compatible prior stain, or writes the role's canonical
       marker when no compatible stain is present. Its source is the role's own
       source (``user_confirmed`` for a fresh pick) or, failing that, the
       channel's prior source. The cilium role writes nothing: it names the
       channel the model reads among those already declared to carry a
       cilium stain, and the channel keeps its prior marker and source.
    3. Otherwise a prior marker is kept with its prior source, unless it is
       the canonical marker of the nucleus or basal-body role, which those
       roles own: clearing the role clears it. Cilium stains are never owned
       by a role, so ARL13B stays on its channel with no role on it.

    ``prior_sources`` maps a channel index to its prior ``marker_id_source``;
    ``None`` means no source is known, as for a stain reopened from a saved
    package, which records stains but not where each came from. Such a
    stain keeps ``None``: it is never given a source it did not have. An
    empty role source counts as no source. Role picks and overrides that
    point outside ``range(n_channels)`` are ignored. Returns
    ``(marker_ids, sources)``, both of length ``n_channels``; an unresolved
    channel has marker ``None`` and source ``None``.
    """

    from ciliascope.knowledge.channels.input_bindings import (
        CILIUM_ROLE_ID,
        is_cilium_stain,
    )

    marker_ids: list[str | None] = [None] * n_channels
    sources: list[str | None] = [None] * n_channels

    for channel_index, marker_id in enumerate(prior_marker_ids):
        if channel_index >= n_channels or marker_id is None:
            continue
        if role_id_for_marker(marker_id) is not None and not is_cilium_stain(
            marker_id, library
        ):
            continue
        if channel_index in marker_overrides:
            continue
        marker_ids[channel_index] = marker_id
        prior_source = prior_sources.get(channel_index)
        if prior_source is not None:
            sources[channel_index] = str(prior_source)

    for role_id, channel_index in role_selection.items():
        if channel_index is None or not (0 <= channel_index < n_channels):
            continue
        if channel_index in marker_overrides:
            continue
        if role_id == CILIUM_ROLE_ID:
            continue
        prior_marker = (
            prior_marker_ids[channel_index]
            if channel_index < len(prior_marker_ids)
            else None
        )
        marker_ids[channel_index] = (
            prior_marker
            if marker_can_carry_role(prior_marker, role_id, library)
            else marker_id_for_role(role_id)
        )
        role_source = role_sources.get(role_id, "")
        prior_source = prior_sources.get(channel_index)
        if role_source:
            sources[channel_index] = role_source
        elif prior_source is not None:
            sources[channel_index] = str(prior_source)

    for channel_index, override_marker in marker_overrides.items():
        if not (0 <= channel_index < n_channels):
            continue
        marker_ids[channel_index] = override_marker
        sources[channel_index] = "user_confirmed"

    return tuple(marker_ids), tuple(sources)


__all__ = [
    "BASAL_BODY_ROLE_MARKER_ID",
    "CHANNEL_ROLE_IDS",
    "marker_can_carry_role",
    "marker_id_for_role",
    "resolve_channel_markers",
    "role_id_for_marker",
]
