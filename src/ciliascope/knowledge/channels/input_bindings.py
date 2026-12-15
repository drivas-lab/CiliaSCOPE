"""Select the named cilium channel, then a unique trained-marker match, then the sole
cilium-body stain. Other cilium stains remain available for measurement. Flag
inference on an untrained stain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.knowledge.markers import MarkerId, MarkerLibrary, load_marker_library


BootstrapMultiplicity = Literal["single"]


@dataclass(frozen=True)
class BootstrapInputBinding:
    """Per-model declaration of the marker the model reads.

    `required_marker_id` is the lowercase-kebab marker_id whose
    channel the model expects at inference. No fallback list: a
    cohort missing the required marker loses access to this
    model entirely.

    `multiplicity` is `"single"`: the model reads exactly one
    channel.
    """

    required_marker_id: MarkerId
    multiplicity: BootstrapMultiplicity = "single"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.required_marker_id, str)
            or not self.required_marker_id.strip()
        ):
            raise ValueError(
                "BootstrapInputBinding.required_marker_id must be a "
                f"non-empty string, got {self.required_marker_id!r}"
            )
        if self.multiplicity != "single":
            raise ValueError(
                "BootstrapInputBinding.multiplicity must be 'single', "
                f"got {self.multiplicity!r}"
            )


def validate_binding_against_library(
    binding: BootstrapInputBinding, library: MarkerLibrary
) -> None:
    """Verify a binding's `required_marker_id` is registered and
    bindable in the supplied marker library.

    Raises `ValueError` when the marker_id is unknown or non-bindable.
    Module-level bindings call this against the bundled core library
    at import time; tests exercise the refusal paths with
    constructed libraries.
    """

    entry = library.get(binding.required_marker_id)
    if entry is None:
        raise ValueError(
            f"bootstrap binding references unknown marker_id "
            f"{binding.required_marker_id!r}; the marker library must "
            f"register the marker before a binding targets it"
        )
    if not entry.bindable:
        raise ValueError(
            f"bootstrap binding refuses to bind against non-bindable "
            f"marker_id {binding.required_marker_id!r}"
        )


def _validated(binding: BootstrapInputBinding) -> BootstrapInputBinding:
    validate_binding_against_library(binding, load_marker_library())
    return binding


CILIUM_MODEL_BINDING: BootstrapInputBinding = _validated(
    BootstrapInputBinding(required_marker_id="arl13b")
)

NUCLEUS_RUNNER_BINDING: BootstrapInputBinding = _validated(
    BootstrapInputBinding(required_marker_id="dapi")
)


def resolve_bootstrap_channel(
    channels: SampleChannels,
    binding: BootstrapInputBinding,
    override_channel_index: int | None = None,
) -> int | None:
    """Return the channel index the model should read for this
    sample, or `None` when no channel matches and no override is set.

    When `override_channel_index` is provided, the override wins
    unconditionally: the annotator chose to point the model at
    that channel, even if it does not bind the model's required
    marker. The model will run; the binding's marker
    documentation is the annotator's responsibility to honor.

    When no override is set, the resolver scans the sample's
    channel assignments in channel-index order and returns the first
    index whose marker_id matches `binding.required_marker_id`. The
    cilium-segmentation case always finds the lower-index ARL13B
    channel when multiple are present.
    """

    if override_channel_index is not None:
        return override_channel_index
    for assignment in sorted(channels, key=lambda a: a.index):
        if assignment.marker_id == binding.required_marker_id:
            return assignment.index
    return None


CILIUM_BODY_CATEGORY = "cilium-body"

CiliumModelChannelReason = Literal[
    "named",
    "model_marker",
    "sole_cilium_stain",
    "no_cilium_stain",
    "several_cilium_stains",
    "named_channel_not_cilium_stain",
]

NAME_THE_CILIUM_CHANNEL = (
    "set Role to Cilium on the channel that shows the cilia, on the Load images tab"
)
"""What a person does when a field's stains do not settle the channel the
cilium model reads: the Load images tab's channel rows carry a Role choice,
and Role = Cilium names the channel."""


@dataclass(frozen=True)
class CiliumModelChannel:
    """Settled cilium segmentation channel and the reason it was chosen or left
    unsettled.

    assignment is None when reason is no_cilium_stain, several_cilium_stains, or
    named_channel_not_cilium_stain (returned only by
    cilium_model_channel_or_unsettled, since cilium_model_channel raises ValueError
    on a non-cilium named channel).
    """

    assignment: ChannelAssignment | None
    reason: CiliumModelChannelReason


def is_cilium_stain(marker_id: str | None, library: MarkerLibrary) -> bool:
    """Whether a marker stains the cilium body and a channel can be bound to it.

    The one predicate that decides which channels can show the cilium model a
    cilium and which are measured in each cilium: the folder planner, the
    cilium model's channel and the measured signals all ask it.
    """

    if not marker_id:
        return False
    entry = library.get(marker_id)
    return entry is not None and entry.bindable and entry.category == CILIUM_BODY_CATEGORY


def _cilium_stain_channels(
    channels: SampleChannels, library: MarkerLibrary
) -> tuple[ChannelAssignment, ...]:
    """The channels carrying a bindable cilium-body stain, in channel order."""

    return tuple(
        assignment
        for assignment in sorted(channels, key=lambda a: a.index)
        if is_cilium_stain(assignment.marker_id, library)
    )


def cilium_model_channel(
    channels: SampleChannels | None,
    library: MarkerLibrary,
    *,
    named_channel_index: int | None = None,
) -> CiliumModelChannel:
    """Settle which channel the cilium model reads from the declared stains.

    A channel a person named is read, and stands over every other rule. It
    must carry a bindable cilium-body stain: naming the nucleus channel, a
    centrosome stain, an unidentified channel or a channel the field does
    not have raises ``ValueError``, because none of them shows the model a
    cilium and the masks would be recorded against a stain that cannot
    carry them.

    With no channel named, the one channel carrying the model's own stain
    (:data:`CILIUM_MODEL_BINDING`) is read, whatever other cilium-body stains
    sit beside it. Failing that, a field with exactly one cilium-body stain
    is read on it. Every other field settles nothing, and the reason says
    whether it has no cilium-body stain or several.

    The rule decides which pixels the model is shown. It says nothing about
    how well a model trained on one stain segments another.
    """

    if channels is None:
        return CiliumModelChannel(None, "no_cilium_stain")
    cilium_channels = _cilium_stain_channels(channels, library)

    if named_channel_index is not None:
        for assignment in cilium_channels:
            if assignment.index == named_channel_index:
                return CiliumModelChannel(assignment, "named")
        carried = [a.marker_id for a in channels if a.index == named_channel_index]
        described = f"carries {carried[0]!r}" if carried else "is not a channel of this field"
        raise ValueError(
            f"channel {named_channel_index} was named as the channel the cilium model "
            f"reads, but it {described}; the model reads a channel carrying a cilium stain "
            f"({', '.join(a.marker_id for a in cilium_channels) or 'none is declared'})"
        )

    if not cilium_channels:
        return CiliumModelChannel(None, "no_cilium_stain")
    own = [a for a in cilium_channels if a.marker_id == CILIUM_MODEL_BINDING.required_marker_id]
    if len(own) == 1:
        return CiliumModelChannel(own[0], "model_marker")
    if not own and len(cilium_channels) == 1:
        return CiliumModelChannel(cilium_channels[0], "sole_cilium_stain")
    return CiliumModelChannel(None, "several_cilium_stains")


CILIUM_ROLE_ID = "cilium"
"""The Role choice on a channel that names it as the one the cilium model reads."""


def _carries_cilium_stain(
    channels: SampleChannels, library: MarkerLibrary, channel_index: int
) -> bool:
    return any(
        assignment.index == channel_index and is_cilium_stain(assignment.marker_id, library)
        for assignment in channels
    )


def cilium_channel_name_kept(
    channels: SampleChannels | None,
    library: MarkerLibrary,
    named_channel_index: int | None,
) -> int | None:
    """The named channel while it still carries a cilium stain, else ``None``.

    A name stands for the channel a person said shows the cilia. Once that
    channel's stain is declared as something that cannot show the model a
    cilium (a nucleus stain, no stain), the statement no longer holds and the
    name is dropped rather than left to refuse every run.
    """

    if named_channel_index is None or channels is None:
        return None
    if not _carries_cilium_stain(channels, library, named_channel_index):
        return None
    return named_channel_index


CILIUM_ROLE_NEEDS_A_CILIUM_STAIN = (
    "Role was not set to Cilium: this channel's Marker is not a cilium stain. The "
    "cilium model reads only a channel carrying a cilium stain; to have it read this "
    "one, first choose its cilium stain in Marker."
)
"""Said on a channel row where Role = Cilium was chosen and not applied
(:func:`cilium_role_choice_applies`): the row's Marker choice declares the stain."""


def cilium_role_choice_applies(
    channels: SampleChannels | None,
    library: MarkerLibrary,
    *,
    channel_index: int,
    role_id: str | None,
) -> bool:
    """Whether a Role choice on one channel can be applied to the field's stains.

    ``channels`` are the field's stains before the choice. Role = Cilium
    names, among the channels declared to carry a cilium-body stain, the one
    the cilium model reads; it states nothing about which stain a channel
    carries. On a channel whose declared stain is not a cilium stain (a
    nucleus stain, an unidentified channel) it would name a channel that
    cannot show the model a cilium, or record a stain nobody declared, so it
    is not applied: the stain is declared first, with the channel's Marker
    choice. Every other role choice applies.
    """

    if role_id != CILIUM_ROLE_ID:
        return True
    return channels is not None and _carries_cilium_stain(channels, library, channel_index)


def cilium_channel_name_after_role_choice(
    channels: SampleChannels | None,
    library: MarkerLibrary,
    *,
    named_channel_index: int | None,
    channel_index: int,
    role_id: str | None,
) -> int | None:
    """The channel to record as the one the cilium model reads after a Role choice.

    ``channels`` are the field's stains once the choice has been applied
    (a Role choice changes no cilium stain, so they are the stains before it
    on that channel), ``named_channel_index`` the name recorded before it,
    ``channel_index`` the channel whose Role was chosen and ``role_id`` the
    choice (:data:`CILIUM_ROLE_ID`, another role, or ``None`` for no role).
    Only an applicable choice (:func:`cilium_role_choice_applies`) reaches
    this function.

    Role = Cilium on a channel carrying a cilium stain names that channel,
    unless :func:`cilium_model_channel` with no name already reads it, in
    which case no name is recorded: the stains say it themselves, and a
    redundant name would outlive a later change of stains. Any other role on
    the named channel withdraws the name. The returned name always carries
    a cilium stain (:func:`cilium_channel_name_kept`).
    """

    if channels is None:
        return None
    if role_id == CILIUM_ROLE_ID and _carries_cilium_stain(channels, library, channel_index):
        by_stains = cilium_model_channel(channels, library)
        if by_stains.assignment is not None and by_stains.assignment.index == channel_index:
            return None
        return channel_index
    if role_id != CILIUM_ROLE_ID and named_channel_index == channel_index:
        return None
    return cilium_channel_name_kept(channels, library, named_channel_index)


def cilium_channel_name_to_record(
    channels: SampleChannels | None,
    library: MarkerLibrary,
    *,
    read_channel_index: int | None,
    inherited_named_index: int | None,
) -> int | None:
    """Persist a per-image input only when inheritance would choose differently. Ignore
    an inherited channel that lost its cilium stain. None cannot suppress a valid
    inherited choice.
    """

    if read_channel_index is None or channels is None:
        return None
    inherited = cilium_model_channel(
        channels,
        library,
        named_channel_index=cilium_channel_name_kept(channels, library, inherited_named_index),
    )
    if inherited.assignment is not None and inherited.assignment.index == read_channel_index:
        return None
    return read_channel_index


def measured_cilium_stains(
    channels: SampleChannels | None,
    library: MarkerLibrary,
    *,
    named_channel_index: int | None = None,
) -> tuple[str, ...]:
    """The cilium-body stains measured in each cilium without being segmented, sorted.

    Every bindable cilium-body stain on a channel other than the one the
    model reads. Empty when the model's channel is not settled: a stain is
    measured in the cilia of a known channel or not at all.
    """

    if channels is None:
        return ()
    resolved = cilium_model_channel(channels, library, named_channel_index=named_channel_index)
    if resolved.assignment is None:
        return ()
    return tuple(
        sorted(
            {
                assignment.marker_id
                for assignment in _cilium_stain_channels(channels, library)
                if assignment.index != resolved.assignment.index
            }
        )
    )


def cilium_model_channel_or_unsettled(
    channels: SampleChannels | None,
    library: MarkerLibrary,
    *,
    named_channel_index: int | None = None,
) -> CiliumModelChannel:
    """:func:`cilium_model_channel` for an image a person has open.

    The answer is the rule's, except that a named channel carrying no cilium
    stain is returned unsettled with reason ``named_channel_not_cilium_stain``
    instead of raising: on an open image the declaration can be mid-edit, and
    the surfaces that offer a cilium run hold it back and say why.
    """

    try:
        return cilium_model_channel(channels, library, named_channel_index=named_channel_index)
    except ValueError:
        return CiliumModelChannel(None, "named_channel_not_cilium_stain")


def cilium_model_channel_refusal(resolved: CiliumModelChannel) -> str | None:
    """One sentence saying why no channel is read and what settles it, or ``None``.

    ``None`` when ``resolved`` names a channel. A field with several cilium
    stains is settled by naming the channel that shows the cilia, which the
    stains alone cannot say.
    """

    if resolved.assignment is not None:
        return None
    if resolved.reason == "no_cilium_stain":
        return (
            "No channel carries a cilium stain; declare the stain that shows the "
            "cilia on the Load images tab."
        )
    if resolved.reason == "several_cilium_stains":
        return (
            "Several channels carry cilium stains, so the stains alone do not say "
            f"which one shows the cilia; {NAME_THE_CILIUM_CHANNEL}."
        )
    return (
        "The channel set to Role Cilium does not carry a cilium stain; "
        f"{NAME_THE_CILIUM_CHANNEL}."
    )


def _display_name(marker_id: str, library: MarkerLibrary) -> str:
    entry = library.get(marker_id)
    return marker_id if entry is None else entry.display_name


def cilium_model_stain_caveat(
    resolved: CiliumModelChannel,
    library: MarkerLibrary,
    *,
    supported_markers: Sequence[str] | None = None,
) -> str | None:
    """The sentence a cilium run on an untrained stain carries, or ``None``.

    By default, a cilium model is assumed to be trained on ARL13B alone. A
    multi-stain model (such as a 3-slot ARL13B + Acetylated Tubulin pack) passes
    its declared ``supported_markers`` so reading any trained stain produces no
    mismatch caveat. Run on any other cilium-body stain, the model segments
    pixels its training never showed it; the run is allowed and this sentence
    says so before it starts. ``None`` when the model reads a supported stain or
    no channel.
    """

    if resolved.assignment is None:
        return None
    trained = tuple(supported_markers) if supported_markers else (CILIUM_MODEL_BINDING.required_marker_id,)
    if resolved.assignment.marker_id in trained:
        return None
    trained_names = " and ".join(_display_name(marker_id, library) for marker_id in trained)
    return (
        f"The cilium model was trained on {trained_names}; its accuracy on "
        f"{_display_name(resolved.assignment.marker_id, library)} is not characterized."
    )
