"""Open-sample ``microscope``, ``protocol``, and ``cell_line`` registry (``str | None``,
``None`` when unset). Other working-copy ``cohort_metadata`` keys remain outside this
registry. Values survive pixel-edit and layer-removal undo and are restored only from
a :class:`CohortMetadataSnapshotToken` or working save.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final


class _MissingType:
    """Singleton default meaning "not given" in :meth:`CohortMetadataRegistry.update`.

    ``None`` is a real value (a cleared field), so leaving a field alone
    needs a different default.
    """

    _instance: "_MissingType | None" = None

    def __new__(cls) -> "_MissingType":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "_MISSING"

    def __bool__(self) -> bool:
        return False


_MISSING: Final[_MissingType] = _MissingType()


@dataclass(frozen=True)
class CohortMetadata:
    """Frozen ``microscope``, ``protocol``, and ``cell_line`` fields for one sample
    (``None`` when unset).
    """

    microscope: str | None = None
    protocol: str | None = None
    cell_line: str | None = None


@dataclass(frozen=True)
class CohortMetadataSnapshotToken:
    """Captured ``CohortMetadata`` snapshot for restoration."""

    metadata: CohortMetadata


@dataclass
class CohortMetadataRegistry:
    """Owns the open sample's ``microscope``, ``protocol``, and ``cell_line``. All
    writers accept only ``str | None`` (preserving empty strings verbatim) and raise
    ``TypeError`` otherwise.
    """

    _metadata: CohortMetadata = field(default_factory=CohortMetadata)

    # ----- Read accessors ----------------------------------------

    @property
    def metadata(self) -> CohortMetadata:
        """Current immutable metadata."""
        return self._metadata

    @property
    def microscope(self) -> str | None:
        """Imaging instrument, if recorded."""
        return self._metadata.microscope

    @property
    def protocol(self) -> str | None:
        """Staining or acquisition protocol, if recorded."""
        return self._metadata.protocol

    @property
    def cell_line(self) -> str | None:
        """Recorded cell line, if any."""
        return self._metadata.cell_line

    # ----- Package reopen ----------------------------------------

    def apply_package_reopen(self, package: Any) -> None:
        """Replace ``microscope``, ``protocol``, and ``cell_line`` from ``package``'s
        attributes in one write. Raises ``TypeError`` if any value is not ``str |
        None``.
        """

        self._metadata = CohortMetadata(
            microscope=_coerce_optional_str(package.microscope),
            protocol=_coerce_optional_str(package.protocol),
            cell_line=_coerce_optional_str(package.cell_line),
        )

    # ----- Composite + per-field updates -------------------------

    def update(
        self,
        *,
        microscope: str | None | _MissingType = _MISSING,
        protocol: str | None | _MissingType = _MISSING,
        cell_line: str | None | _MissingType = _MISSING,
    ) -> None:
        """Update any subset of ``microscope``, ``protocol``, and ``cell_line``. Omitted
        keywords stay unchanged, ``None`` clears the field, and non-``str | None``
        values raise ``TypeError``.
        """

        changes: dict[str, Any] = {}
        if not isinstance(microscope, _MissingType):
            changes["microscope"] = _coerce_optional_str(microscope)
        if not isinstance(protocol, _MissingType):
            changes["protocol"] = _coerce_optional_str(protocol)
        if not isinstance(cell_line, _MissingType):
            changes["cell_line"] = _coerce_optional_str(cell_line)
        if changes:
            self._metadata = replace(self._metadata, **changes)

    def update_microscope(self, value: str | None) -> None:
        """Set the microscope verbatim or clear it with None."""
        self._metadata = replace(
            self._metadata, microscope=_coerce_optional_str(value)
        )

    def update_protocol(self, value: str | None) -> None:
        """Set the protocol verbatim or clear it with None."""
        self._metadata = replace(
            self._metadata, protocol=_coerce_optional_str(value)
        )

    def update_cell_line(self, value: str | None) -> None:
        """Set the cell line verbatim or clear it with None."""
        self._metadata = replace(
            self._metadata, cell_line=_coerce_optional_str(value)
        )

    # ----- Clear --------------------------------------------------

    def clear(self) -> None:
        """Reset every owned slot back to ``None``."""

        self._metadata = CohortMetadata()

    # ----- Snapshot / serde --------------------------------------

    def record_snapshot(self) -> CohortMetadataSnapshotToken:
        """Capture the current ``CohortMetadata`` for restoration."""
        return CohortMetadataSnapshotToken(metadata=self._metadata)

    def restore_snapshot(self, token: CohortMetadataSnapshotToken) -> None:
        """Replace current metadata from ``token``."""
        self._metadata = token.metadata

    def serialize_for_save(self) -> dict[str, str | None]:
        """Return ``{"microscope", "protocol", "cell_line"}`` for the working copy's
        ``cohort_metadata`` mapping.
        """

        return {
            "microscope": self._metadata.microscope,
            "protocol": self._metadata.protocol,
            "cell_line": self._metadata.cell_line,
        }

    def hydrate_from_save(self, data: Mapping[str, object]) -> None:
        """Replace all three fields from a saved mapping. Absent keys clear their
        fields, empty strings are kept verbatim, unknown keys are ignored, and
        non-``str | None`` values raise ``TypeError``.
        """

        self._metadata = CohortMetadata(
            microscope=_coerce_optional_str(data.get("microscope")),
            protocol=_coerce_optional_str(data.get("protocol")),
            cell_line=_coerce_optional_str(data.get("cell_line")),
        )


def _coerce_optional_str(value: object) -> str | None:
    """Return ``value`` unchanged if it is ``str`` or ``None``; raise :class:`TypeError` otherwise."""

    if value is None or isinstance(value, str):
        return value
    raise TypeError(
        "CohortMetadataRegistry slots are str | None; got "
        f"{type(value).__name__}"
    )


__all__ = (
    "CohortMetadata",
    "CohortMetadataRegistry",
    "CohortMetadataSnapshotToken",
)
