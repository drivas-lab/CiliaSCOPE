"""Channel-to-marker assignment shapes carried by a sample package.

The channel surface in a sample package binds image-stack channel
indices to biological markers (``dapi``, ``arl13b``, ``pericentrin``,
...). Each binding records the marker identity and a display label
suitable for layer naming. While an image is open, each binding is also
tagged with how it was produced (alias inference, a cohort manifest
declaration, or an annotator's confirmation) so the annotator can glance
at the channel rows of the Load images tab and confirm the bindings look
right. That tag is in-memory state only; it is not written to the sample
package.

``SpecOverrides`` carries the per-sample exceptions to the
cohort-level recipe and bootstrap defaults: disabling the basal-body
suggestion for one sample, or overriding which channel index the
cilium-segmentation bootstrap reads when alias inference picks the
wrong layer.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from ciliascope.knowledge.markers import (
    UNKNOWN_STAIN_MARKER_ID,
    MarkerLibrary,
    is_channel_category_selector,
)

MarkerIdSource = Literal["inferred", "cohort_manifest", "user_confirmed"]

_ALLOWED_MARKER_ID_SOURCES: tuple[MarkerIdSource, ...] = (
    "inferred",
    "cohort_manifest",
    "user_confirmed",
)


@dataclass(frozen=True)
class ChannelAssignment:
    """One channel-to-marker binding.

    Attributes
    ----------
    index : int
        The channel's position in the image stack, zero-based.
    marker_id : str
        The lowercase-kebab marker identifier from the marker library.
    marker_id_source : MarkerIdSource | None
        Which authority produced the binding: alias inference at load time
        (``inferred``), a cohort manifest declaration (``cohort_manifest``),
        or an annotator's explicit confirmation (``user_confirmed``). It is
        the in-memory tag behind the channel's attribution pill on the Load
        images tab and is never serialized, so it is ``None`` when no
        attribution is known, most importantly when a saved package is
        reopened: a reopened binding shows no pill rather than a fabricated
        authority.
    display_name : str
        The human-readable label the napari plugin paints onto the
        channel's layer, typically the marker library entry's
        ``display_name`` or a user-edited override.
    deferred_contested : bool
        The channel is declared not measured. Serialized so the declaration
        survives reopening, whether or not a stain was ever inferred for the
        channel. True only with ``unknown-stain``; a named stain, or an
        unnamed channel still awaiting a decision, carries ``False``.
    source_plane_index : int | None
        The channel's physical plane in its source image when packaging
        re-stacks selected planes into a new image stack; ``None`` for a
        whole-file channel source. Unlike ``marker_id_source``, this
        acquisition provenance is serialized.
    """

    index: int
    marker_id: str
    marker_id_source: MarkerIdSource | None
    display_name: str
    deferred_contested: bool = False
    source_plane_index: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.index, int) or self.index < 0:
            raise ValueError(
                f"ChannelAssignment.index must be a non-negative int, "
                f"got {self.index!r}"
            )
        if not isinstance(self.marker_id, str) or not self.marker_id.strip():
            raise ValueError(
                f"ChannelAssignment.marker_id must be a non-empty string, "
                f"got {self.marker_id!r}"
            )
        if (
            self.marker_id_source is not None
            and self.marker_id_source not in _ALLOWED_MARKER_ID_SOURCES
        ):
            raise ValueError(
                f"ChannelAssignment.marker_id_source must be None or one of "
                f"{_ALLOWED_MARKER_ID_SOURCES}, got {self.marker_id_source!r}"
            )
        if not isinstance(self.display_name, str):
            raise ValueError(
                f"ChannelAssignment.display_name must be a string, "
                f"got {self.display_name!r}"
            )
        if not isinstance(self.deferred_contested, bool):
            raise ValueError(
                f"ChannelAssignment.deferred_contested must be a bool, "
                f"got {type(self.deferred_contested).__name__}"
            )
        if self.source_plane_index is not None and (
            isinstance(self.source_plane_index, bool)
            or not isinstance(self.source_plane_index, int)
            or self.source_plane_index < 0
        ):
            raise ValueError(
                "ChannelAssignment.source_plane_index must be a non-negative "
                f"int or None, got {self.source_plane_index!r}"
            )
        if self.deferred_contested and self.marker_id != UNKNOWN_STAIN_MARKER_ID:
            # A channel cannot both name a stain and declare that it is not
            # measured: reopening must never erase an explicitly named stain.
            raise ValueError(
                "ChannelAssignment.deferred_contested may only be True on an "
                f"undefined ({UNKNOWN_STAIN_MARKER_ID!r}) channel, got "
                f"marker_id={self.marker_id!r}"
            )


@dataclass(frozen=True)
class SampleChannels:
    """Ordered tuple of channel assignments for one sample's image stack.

    Channel indices are unique. ``for_marker`` returns a tuple because the
    same marker can appear on more than one channel: that is rare, but the
    contract does not forbid it.
    """

    assignments: tuple[ChannelAssignment, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.assignments, tuple):
            raise ValueError(
                f"SampleChannels.assignments must be a tuple, "
                f"got {type(self.assignments).__name__}"
            )
        seen_indices: set[int] = set()
        for entry in self.assignments:
            if not isinstance(entry, ChannelAssignment):
                raise ValueError(
                    "SampleChannels.assignments entries must be "
                    f"ChannelAssignment instances, got {type(entry).__name__}"
                )
            if entry.index in seen_indices:
                raise ValueError(
                    f"SampleChannels contains duplicate channel index "
                    f"{entry.index}"
                )
            seen_indices.add(entry.index)

    def __len__(self) -> int:
        return len(self.assignments)

    def __iter__(self) -> Iterator[ChannelAssignment]:
        return iter(self.assignments)

    def for_marker(self, marker_id: str) -> tuple[ChannelAssignment, ...]:
        return tuple(a for a in self.assignments if a.marker_id == marker_id)

    def for_selector(
        self, selector: str, library: MarkerLibrary
    ) -> tuple[ChannelAssignment, ...]:
        """Channels a training or scoring channel list names by ``selector``.

        A selector is a marker id (``pericentrin``) or a selectable marker
        category (``centrosome``). A category resolves to every channel whose
        marker the library registers, bindable, in that category, so one
        model-input slot can take pericentrin from one package and
        gamma-tubulin from another. Marker ids and category names are
        disjoint vocabularies, so a selector never means both.
        """
        if not is_channel_category_selector(selector):
            return self.for_marker(selector)
        return tuple(
            a
            for a in self.assignments
            if (entry := library.get(a.marker_id)) is not None
            and entry.bindable
            and entry.category == selector
        )

    def for_index(self, index: int) -> ChannelAssignment:
        for entry in self.assignments:
            if entry.index == index:
                return entry
        raise KeyError(
            f"no channel assignment for index {index}; "
            f"known indices: {sorted(a.index for a in self.assignments)}"
        )


@dataclass(frozen=True)
class ChannelLayoutBinding:
    """Cohort-level default channel→marker map for one channel layout.

    A cohort routinely contains many samples imaged with the same channel
    arrangement: the same microscope settings, the same number of channels
    in the same order. Rather than confirming the mapping on each sample,
    the cohort manifest declares it once per layout, and every sample whose
    layout matches the signature inherits the declared bindings with
    ``marker_id_source="cohort_manifest"``
    (:func:`ciliascope.io.source.channel_role_patching.apply_cohort_default_bindings_to_loaded_sample`).

    Attributes
    ----------
    signature : str
        The cohort author's free-form identifier for one channel
        arrangement (e.g. ``"3ch_leica_mica_double_dash"``); opaque to the
        contract layer.
    bindings : Mapping[int, str]
        Channel index → ``marker_id``, non-empty. The map need not cover
        every channel: a cohort may declare the cilium and nucleus channels
        and leave a centrosome channel for the annotator to confirm per
        sample. Indices it does not declare keep their existing assignment,
        typically ``inferred``.
    """

    signature: str
    bindings: Mapping[int, str]

    def __post_init__(self) -> None:
        if not isinstance(self.signature, str) or not self.signature.strip():
            raise ValueError(
                "ChannelLayoutBinding.signature must be a non-empty string, "
                f"got {self.signature!r}"
            )
        if not isinstance(self.bindings, Mapping):
            raise ValueError(
                "ChannelLayoutBinding.bindings must be a mapping of "
                f"int → marker_id, got {type(self.bindings).__name__}"
            )
        if not self.bindings:
            raise ValueError(
                f"ChannelLayoutBinding.bindings on signature "
                f"{self.signature!r} must be non-empty"
            )
        normalized: dict[int, str] = {}
        for index, marker_id in self.bindings.items():
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ValueError(
                    f"ChannelLayoutBinding.bindings keys must be non-negative "
                    f"ints, got {index!r}"
                )
            if not isinstance(marker_id, str) or not marker_id.strip():
                raise ValueError(
                    f"ChannelLayoutBinding.bindings values must be non-empty "
                    f"marker_id strings, got {marker_id!r} for index {index}"
                )
            normalized[index] = marker_id
        object.__setattr__(self, "bindings", MappingProxyType(normalized))


@dataclass(frozen=True)
class SpecOverrides:
    """Per-sample exceptions to the cohort-level recipe and bootstrap.

    Cilium-per-nucleus cardinality is not a per-sample override: whether
    the object type is multiciliated describes the material, not one
    sample's exception to a recipe. It is declared once as
    ``SamplePackage.object_cardinality``.

    Attributes
    ----------
    basal_body_suggestion_disabled : bool
        Opts this sample out of the basal-body recipe even when the cohort
        declares a centrosome marker, for a sample where the recipe
        overshoots on unusual staining or where the annotator reviews the
        prediction rather than relying on it.
    cilium_bootstrap_channel_index : int | None
        The channel the cilium-segmentation bootstrap reads, when alias
        inference picked a different channel than the annotator wants the
        model to see; ``None`` keeps the inferred channel.
    """

    basal_body_suggestion_disabled: bool = False
    cilium_bootstrap_channel_index: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.basal_body_suggestion_disabled, bool):
            raise ValueError(
                "SpecOverrides.basal_body_suggestion_disabled must be a bool, "
                f"got {self.basal_body_suggestion_disabled!r}"
            )
        if self.cilium_bootstrap_channel_index is not None:
            # bool is a subclass of int in Python; a True or False here is a
            # mistyped record, not channel 1 or 0.
            if (
                isinstance(self.cilium_bootstrap_channel_index, bool)
                or not isinstance(self.cilium_bootstrap_channel_index, int)
                or self.cilium_bootstrap_channel_index < 0
            ):
                raise ValueError(
                    "SpecOverrides.cilium_bootstrap_channel_index must be a "
                    "non-negative int or None, got "
                    f"{self.cilium_bootstrap_channel_index!r}"
                )

    def overrides_anything(self) -> bool:
        """Whether this records any exception at all; records written omit it when not."""

        return self.basal_body_suggestion_disabled or self.cilium_bootstrap_channel_index is not None

    def to_dict(self) -> dict[str, object]:
        """The mapping a sample package and a working copy store."""

        return {
            "basal_body_suggestion_disabled": self.basal_body_suggestion_disabled,
            "cilium_bootstrap_channel_index": self.cilium_bootstrap_channel_index,
        }

    @classmethod
    def from_dict(cls, payload: object) -> SpecOverrides:
        """Read the mapping :meth:`to_dict` writes; an absent record reads as no exceptions.

        Values are taken as stored, without coercion: a quoted ``"false"`` or a
        fractional channel index in a hand-edited manifest is refused with
        ``ValueError`` rather than read as ``True`` or truncated to another channel.
        """

        raw = payload or {}
        if not isinstance(raw, Mapping):
            raise TypeError(f"spec_overrides must be a mapping, got {type(raw).__name__}")
        return cls(
            basal_body_suggestion_disabled=raw.get("basal_body_suggestion_disabled", False),
            cilium_bootstrap_channel_index=raw.get("cilium_bootstrap_channel_index"),
        )
