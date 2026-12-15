"""Identity and provenance of the open sample.

Loading, reopening and restoration replace the identity as a whole.
Editing pixels preserves it, so only layer removal needs a full identity
snapshot for undo.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.contracts.metadata_slots import MetadataSlot


@dataclass(frozen=True)
class IdentityView:
    """Immutable view of sample identity: ``sample_id``, original ``source_paths``
    (distinct from live ``AnnotationState.channel_layer_paths``),
    ``source_fingerprint``, ``channel_marker_assignments`` (with optional
    ``"inferred"``, ``"cohort_manifest"``, or ``"user_confirmed"`` attribution), and
    ``experiment_id``.

    For file inputs, ``source_fingerprint`` hashes the optional field of view plus
    each file's role, resolved path, size, and content digest, so moving files can
    change it.
    """

    sample_id: str | None = None
    source_paths: tuple[Path, ...] | None = None
    source_fingerprint: str | None = None
    channel_marker_assignments: tuple[ChannelAssignment, ...] = ()
    experiment_id: str | None = None


@dataclass(frozen=True)
class IdentityFullSnapshotToken:
    """Frozen snapshot of all five sample identity fields captured before layer removal."""

    sample_id: str | None
    source_paths: tuple[Path, ...] | None
    source_fingerprint: str | None
    channel_marker_assignments: tuple[ChannelAssignment, ...]
    experiment_id: str | None = None


@dataclass(frozen=True)
class _IdentityState:
    """Immutable identity bundle replaced wholesale on every write so readers never
    observe partial updates.
    """

    sample_id: str | None = None
    source_paths: tuple[Path, ...] | None = None
    source_fingerprint: str | None = None
    channel_marker_assignments: tuple[ChannelAssignment, ...] = ()
    experiment_id: str | None = None


@dataclass
class IdentityProvenanceRegistry:
    """Owns sample identity and marker provenance. Validates all arguments before
    replacing state so refused calls leave every field unchanged.
    """

    _state: _IdentityState = field(default_factory=_IdentityState)

    # ----- Read accessors ----------------------------------------

    @property
    def sample_id(self) -> str | None:
        """Open sample’s identifier."""
        return self._state.sample_id

    @property
    def source_paths(self) -> tuple[Path, ...] | None:
        """Original channel paths."""
        return self._state.source_paths

    @property
    def source_fingerprint(self) -> str | None:
        """Recorded source identity, if available."""
        return self._state.source_fingerprint

    @property
    def channel_marker_assignments(self) -> tuple[ChannelAssignment, ...]:
        """Marker assignments with their original provenance."""
        return self._state.channel_marker_assignments

    @property
    def experiment_id(self) -> str | None:
        """Experiment or project identifier."""
        return self._state.experiment_id

    @property
    def identity_view(self) -> IdentityView:
        """Return an immutable ``IdentityView`` of all five identity fields."""
        return IdentityView(
            sample_id=self._state.sample_id,
            source_paths=self._state.source_paths,
            source_fingerprint=self._state.source_fingerprint,
            channel_marker_assignments=self._state.channel_marker_assignments,
            experiment_id=self._state.experiment_id,
        )

    @property
    def identity_metadata_slots(self) -> dict[str, MetadataSlot]:
        """Return ``{"sample_id": MetadataSlot(...), "experiment_id":
        MetadataSlot(...)}``.
        """
        return {
            "sample_id": MetadataSlot(self._state.sample_id),
            "experiment_id": MetadataSlot(self._state.experiment_id),
        }

    # ----- Fresh load --------------------------------------------

    def apply_fresh_load(
        self,
        *,
        sample_id: str | None,
        source_paths: Iterable[Path] | None,
        channel_marker_assignments: Iterable[ChannelAssignment],
        experiment_id: str | None = None,
    ) -> None:
        """Replace all identity fields for a freshly opened image, coercing string
        ``source_paths`` to ``Path`` and clearing ``source_fingerprint`` so a prior
        image's identity cannot leak.

        Validates all arguments before writing. Raises ``TypeError`` on invalid types
        or bare string/path containers.
        """

        coerced_sample_id = _coerce_optional_str(sample_id, "sample_id")
        coerced_source_paths = _coerce_optional_path_tuple(
            source_paths, "source_paths"
        )
        coerced_assignments = _coerce_channel_assignment_tuple(
            channel_marker_assignments, "channel_marker_assignments"
        )
        coerced_experiment_id = _coerce_optional_str(
            experiment_id, "experiment_id"
        )
        self._state = _IdentityState(
            sample_id=coerced_sample_id,
            source_paths=coerced_source_paths,
            source_fingerprint=None,
            channel_marker_assignments=coerced_assignments,
            experiment_id=coerced_experiment_id,
        )

    # ----- Package reopen ----------------------------------------

    def apply_package_reopen(
        self, package: Any, *, source_paths: Iterable[Path]
    ) -> None:
        """Replace all identity fields from a reopened package plus explicit
        ``source_paths`` (packages omit per-channel paths), copying
        ``package.channels.assignments`` unchanged (typically with
        ``marker_id_source=None``).

        Validates before writing. Raises ``ValueError`` if ``package.channels`` is
        missing or ``None`` and ``TypeError`` on invalid field types.
        """

        coerced_source_paths = _coerce_optional_path_tuple(
            source_paths, "source_paths"
        )
        sample_id = _coerce_optional_str(
            getattr(package, "sample_id", None), "package.sample_id"
        )
        source_fingerprint = _coerce_optional_str(
            getattr(package, "source_fingerprint", None),
            "package.source_fingerprint",
        )
        channels = getattr(package, "channels", None)
        if channels is None:
            raise ValueError(
                "apply_package_reopen requires the SamplePackage to carry "
                "a non-null `channels` field; got None."
            )
        if not isinstance(channels, SampleChannels):
            raise TypeError(
                "package.channels must be a SampleChannels instance; "
                f"got {type(channels).__name__}"
            )
        assignments = tuple(channels.assignments)
        experiment_id = _coerce_optional_str(
            getattr(package, "experiment_id", None),
            "package.experiment_id",
        )
        self._state = _IdentityState(
            sample_id=sample_id,
            source_paths=coerced_source_paths,
            source_fingerprint=source_fingerprint,
            channel_marker_assignments=assignments,
            experiment_id=experiment_id,
        )

    # ----- Stored package that could not be read -----------------

    def keep_identity_of_unread_package(
        self,
        *,
        sample_id: str,
        source_fingerprint: str | None,
    ) -> None:
        """Record ``sample_id`` and (when non-``None``) ``source_fingerprint`` for an
        image whose stored package could not be read, leaving ``source_paths``,
        marker assignments, and ``experiment_id`` unchanged. Raises ``TypeError`` on
        invalid types.
        """

        coerced_sample_id = _coerce_optional_str(sample_id, "sample_id")
        coerced_fingerprint = _coerce_optional_str(
            source_fingerprint, "source_fingerprint"
        )
        self._state = replace(
            self._state,
            sample_id=coerced_sample_id,
            source_fingerprint=(
                self._state.source_fingerprint
                if coerced_fingerprint is None
                else coerced_fingerprint
            ),
        )

    # ----- Working-save restore ----------------------------------

    def hydrate_from_save(
        self,
        *,
        sample_id: str | None,
        source_paths: Iterable[Path] | None,
        source_fingerprint: str | None,
        channel_marker_assignments: Iterable[ChannelAssignment],
        experiment_id: str | None = None,
    ) -> None:
        """Replace every identity field unconditionally from a working save, preserving
        ``source_fingerprint=None`` when unset. Validates all arguments before
        writing and raises ``TypeError`` on malformed inputs.
        """

        coerced_sample_id = _coerce_optional_str(sample_id, "sample_id")
        coerced_source_paths = _coerce_optional_path_tuple(
            source_paths, "source_paths"
        )
        coerced_source_fingerprint = _coerce_optional_str(
            source_fingerprint, "source_fingerprint"
        )
        coerced_assignments = _coerce_channel_assignment_tuple(
            channel_marker_assignments, "channel_marker_assignments"
        )
        coerced_experiment_id = _coerce_optional_str(
            experiment_id, "experiment_id"
        )
        self._state = _IdentityState(
            sample_id=coerced_sample_id,
            source_paths=coerced_source_paths,
            source_fingerprint=coerced_source_fingerprint,
            channel_marker_assignments=coerced_assignments,
            experiment_id=coerced_experiment_id,
        )

    # ----- Per-field user-form edits -----------------------------

    def update_sample_id(self, value: str | None) -> None:
        """Set ``sample_id`` verbatim (or ``None`` to clear). Raises ``TypeError`` for
        non-``str | None``.
        """

        self._state = replace(
            self._state,
            sample_id=_coerce_optional_str(value, "sample_id"),
        )

    def record_source_fingerprint(self, value: str) -> None:
        """Set ``source_fingerprint`` computed during finalization. Raises ``TypeError``
        for non-``str | None``.
        """

        self._state = replace(
            self._state,
            source_fingerprint=_coerce_optional_str(value, "source_fingerprint"),
        )

    def update_experiment_id(self, value: str | None) -> None:
        """Set ``experiment_id`` verbatim (or ``None`` to clear). Raises ``TypeError``
        for non-``str | None``.
        """

        self._state = replace(
            self._state,
            experiment_id=_coerce_optional_str(value, "experiment_id"),
        )

    def update_channel_marker_assignments(
        self, value: Iterable[ChannelAssignment]
    ) -> None:
        """Replace the full tuple of ``ChannelAssignment`` records. Raises ``TypeError``
        on non-iterable, bare string, or non-``ChannelAssignment`` entries.
        """

        self._state = replace(
            self._state,
            channel_marker_assignments=_coerce_channel_assignment_tuple(
                value, "channel_marker_assignments"
            ),
        )

    # ----- Clear --------------------------------------------------

    def clear(self) -> None:
        """Reset every owned slot back to the registry's initial state."""

        self._state = _IdentityState()

    # ----- Layer-removal snapshot --------------------------------

    def record_full_snapshot(
        self,
    ) -> IdentityFullSnapshotToken:
        """Capture all five identity fields before layer removal."""
        return IdentityFullSnapshotToken(
            sample_id=self._state.sample_id,
            source_paths=self._state.source_paths,
            source_fingerprint=self._state.source_fingerprint,
            channel_marker_assignments=self._state.channel_marker_assignments,
            experiment_id=self._state.experiment_id,
        )

    def restore_full_snapshot(
        self, token: IdentityFullSnapshotToken
    ) -> None:
        """Replace all five identity fields from ``token``."""
        self._state = _IdentityState(
            sample_id=token.sample_id,
            source_paths=token.source_paths,
            source_fingerprint=token.source_fingerprint,
            channel_marker_assignments=token.channel_marker_assignments,
            experiment_id=token.experiment_id,
        )

    # ----- Working-save serde ------------------------------------

    def serialize_for_save(self) -> dict[str, Any]:
        """Return a working-save dict with ``sample_id``, ``source_paths``,
        ``source_fingerprint``, ``channel_marker_assignments``, and
        ``experiment_id``.
        """

        return {
            "sample_id": self._state.sample_id,
            "source_paths": self._state.source_paths,
            "source_fingerprint": self._state.source_fingerprint,
            "channel_marker_assignments": self._state.channel_marker_assignments,
            "experiment_id": self._state.experiment_id,
        }


# ----- Type guards ----------------------------------------------------


def _coerce_optional_str(value: object, name: str) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise TypeError(
        f"{name} must be str | None; got {type(value).__name__}"
    )


def _coerce_channel_assignment_tuple(
    value: object, name: str
) -> tuple[ChannelAssignment, ...]:
    if value is None:
        raise TypeError(
            f"{name} must be an iterable of ChannelAssignment; got None"
        )
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{name} must be an iterable of ChannelAssignment, not a bare "
            f"string; got {value!r}"
        )
    try:
        items = tuple(value)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an iterable of ChannelAssignment; got "
            f"{type(value).__name__}"
        ) from exc
    for index, item in enumerate(items):
        if not isinstance(item, ChannelAssignment):
            raise TypeError(
                f"{name}[{index}] must be a ChannelAssignment; got "
                f"{type(item).__name__}"
            )
    return items


def _coerce_optional_path_tuple(
    value: object, name: str
) -> tuple[Path, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        raise TypeError(
            f"{name} must be an iterable of Path, not a single value; "
            f"got {type(value).__name__}"
        )
    try:
        items = tuple(value)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an iterable of Path; got {type(value).__name__}"
        ) from exc
    coerced: list[Path] = []
    for index, item in enumerate(items):
        if isinstance(item, Path):
            coerced.append(item)
        elif isinstance(item, str):
            coerced.append(Path(item))
        else:
            raise TypeError(
                f"{name}[{index}] must be Path or str; got "
                f"{type(item).__name__}"
            )
    return tuple(coerced)


__all__ = (
    "IdentityFullSnapshotToken",
    "IdentityProvenanceRegistry",
    "IdentityView",
)
