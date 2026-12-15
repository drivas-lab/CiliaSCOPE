"""Resolve markers for one record without changing the user library. Prefer cohort
definitions over user and built-in entries. Keep local display choices and reject
category or bindability conflicts. Carry custom definitions with the record.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ciliascope.errors import InputRefusal
from ciliascope.knowledge.markers import (
    MEANING_FIELDS,
    RENAME_IN_USER_LIBRARY,
    BuiltInMarkerRedefined,
    MarkerLibrary,
    MarkerLibraryEntry,
    built_in_redefinition_refusal,
    bundled_marker_library,
    default_user_marker_library_path,
    entries_beside_built_in,
    is_channel_category_selector,
    load_user_marker_entries,
    marker_library_entry_from_dict,
    meaning_differences,
    merge_libraries,
)

if TYPE_CHECKING:
    from ciliascope.contracts.sample_package import SamplePackage

BUILT_IN_SCOPE = "the built-in marker library"

CARRIED_MARKERS_KEY = "markers"
"""The key under which a package manifest or a folder run's record carries marker definitions."""


class CarriedMarkerDefinitionRefused(InputRefusal):
    """A record's carried marker definitions cannot be read, or name a stain this machine reads as another.

    The record is not read without them: its channels would then mean
    something other than what they were labelled with.
    """


@dataclass(frozen=True)
class DeclaredMarkers:
    """A merged marker library and, for each of its markers, where it is declared.

    ``declared_in`` maps each marker id in ``library`` to a phrase naming its
    scope (the built-in library, the user marker library at a path, a cohort,
    a package's manifest), used in refusals so a person can find the
    definition. ``user_path`` is the user marker library file this machine
    reads, named where a refusal says where to declare a marker.
    """

    library: MarkerLibrary
    declared_in: Mapping[str, str]
    user_path: Path
    _built_in_ids: frozenset[str] = field(default=frozenset(), repr=False)

    def with_package_entries(
        self, entries: Iterable[MarkerLibraryEntry], *, package: str
    ) -> DeclaredMarkers:
        """The library one package is read with: this one plus the package's own entries.

        ``package`` names the package in refusals (its sample id and folder).
        See :meth:`with_carried_entries`.
        """

        return self.with_carried_entries(entries, scope=f"the manifest of {package}")

    def with_carried_entries(
        self, entries: Iterable[MarkerLibraryEntry], *, scope: str
    ) -> DeclaredMarkers:
        """The library a record carrying ``entries`` is read with: this one plus those entries.

        ``scope`` names the record in refusals. An entry whose id this
        library (or an earlier entry of ``entries``) defines with a different
        category or bindability is refused with
        :class:`CarriedMarkerDefinitionRefused`, naming both definitions and
        the fields that differ. One that differs only in display or
        documentation is read under the definition already held.
        """

        added: dict[str, MarkerLibraryEntry] = {}
        declared_in = dict(self.declared_in)
        for entry in entries:
            held = added.get(entry.marker_id) or self.library.get(entry.marker_id)
            if held is None:
                added[entry.marker_id] = entry
                declared_in[entry.marker_id] = scope
                continue
            differing = meaning_differences(held, entry)
            if not differing:
                continue
            raise CarriedMarkerDefinitionRefused(
                f"marker {entry.marker_id!r} is defined by {scope} and, differently "
                f"({', '.join(differing)}), by {declared_in[entry.marker_id]}; "
                "the two would read one marker id as two stains. Make the "
                "definitions agree, or bind the channel to a marker id of its own"
            )
        if not added:
            return self
        return DeclaredMarkers(
            library=merge_libraries(self.library, added.values()),
            declared_in=declared_in,
            user_path=self.user_path,
            _built_in_ids=self._built_in_ids,
        )

    def entries_to_carry(self, marker_ids: Iterable[str | None]) -> tuple[MarkerLibraryEntry, ...]:
        """The definitions a record naming ``marker_ids`` carries; see :func:`package_marker_entries_to_carry`."""

        return package_marker_entries_to_carry(
            (marker_id for marker_id in marker_ids if marker_id), self
        )

    def require_declared(self, sample_id: str, marker_ids: Sequence[str]) -> None:
        """Refuse a sample binding a marker id no scope declares, naming it and where to declare it.

        A category selector (``centrosome``) names no marker and is skipped.
        """

        undeclared = sorted(
            {
                marker_id
                for marker_id in marker_ids
                if not is_channel_category_selector(marker_id)
                and marker_id not in self.library
            }
        )
        if undeclared:
            raise ValueError(
                f"sample {sample_id} binds marker(s) {', '.join(undeclared)} that no marker library "
                "declares: not the built-in one, the user marker library "
                f"{self.user_path}, nor the package's own manifest. Declare each "
                "in the Marker library group of the plugin's Settings, which "
                "writes that file, and export the package again so it carries "
                "the definition"
            )


def local_declared_markers(
    *,
    user_path: Path | None = None,
    cohort_entries: Iterable[MarkerLibraryEntry] = (),
    cohort: str | None = None,
) -> DeclaredMarkers:
    """This machine's marker library: built-in, then the user's, then a cohort's entries.

    ``user_path`` defaults to the user marker library file; a missing file
    declares nothing. ``cohort`` names the cohort whose manifest contributed
    ``cohort_entries`` and is required when there are any.
    """

    resolved_user_path = (
        default_user_marker_library_path() if user_path is None else Path(user_path)
    )
    core = tuple(bundled_marker_library())
    user = entries_beside_built_in(
        core,
        load_user_marker_entries(resolved_user_path),
        scope=f"The user marker library {resolved_user_path}",
        remedy=RENAME_IN_USER_LIBRARY,
    )
    cohort_tuple = tuple(cohort_entries)
    if cohort_tuple and not cohort:
        raise ValueError("cohort marker entries need the name of the cohort declaring them")
    cohort_tuple = entries_beside_built_in(
        core,
        cohort_tuple,
        scope=f"The manifest of cohort {cohort}",
        remedy="give the cohort's marker an id of its own in its manifest",
    )
    declared_in: dict[str, str] = {entry.marker_id: BUILT_IN_SCOPE for entry in core}
    for entry in user:
        declared_in[entry.marker_id] = f"the user marker library {resolved_user_path}"
    for entry in cohort_tuple:
        declared_in[entry.marker_id] = f"the manifest of cohort {cohort}"
    return DeclaredMarkers(
        library=merge_libraries(core, user, cohort_tuple),
        declared_in=declared_in,
        user_path=resolved_user_path,
        _built_in_ids=frozenset(entry.marker_id for entry in core),
    )


def declared_markers_of(library: MarkerLibrary, *, scope: str) -> DeclaredMarkers:
    """``library``, a caller's own marker library, with each marker declared in ``scope``.

    For a caller that reads with a library other than this machine's
    (:func:`local_declared_markers`); refusals name ``scope`` as where a
    marker of it that is not built in is declared.
    """

    built_in = frozenset(entry.marker_id for entry in bundled_marker_library())
    return DeclaredMarkers(
        library=library,
        declared_in={
            entry.marker_id: BUILT_IN_SCOPE if entry.marker_id in built_in else scope
            for entry in library
        },
        user_path=default_user_marker_library_path(),
        _built_in_ids=built_in,
    )


def package_declared_markers(
    local: DeclaredMarkers, package: SamplePackage, package_dir: str | Path
) -> DeclaredMarkers:
    """The library ``package`` is read with: ``local`` plus the entries its manifest carries."""

    return local.with_package_entries(
        package.marker_entries, package=f"sample {package.sample_id} ({Path(package_dir)})"
    )


def package_marker_library(
    package: SamplePackage, package_dir: str | Path | None = None
) -> MarkerLibrary:
    """The marker library ``package`` is read with on this machine.

    :func:`local_declared_markers` plus the entries the package's manifest
    carries; refused with :class:`CarriedMarkerDefinitionRefused` when one
    gives a marker another category or bindability than this machine's.
    """

    where = f"sample {package.sample_id}" + ("" if package_dir is None else f" ({Path(package_dir)})")
    return local_declared_markers().with_package_entries(package.marker_entries, package=where).library


def package_marker_entries_to_carry(
    marker_ids: Iterable[str], declared: DeclaredMarkers
) -> tuple[MarkerLibraryEntry, ...]:
    """The definitions a package written with these bound markers carries in its manifest.

    Every bound marker the built-in library lacks and ``declared`` defines,
    sorted by marker id. A built-in marker travels with the software, not the
    package; a marker nothing declares has no definition to carry, and
    readiness refuses the package for it.
    """

    carried = {}
    for marker_id in marker_ids:
        if marker_id in declared._built_in_ids:
            continue
        entry = declared.library.get(marker_id)
        if entry is not None:
            carried[marker_id] = entry
    return tuple(carried[marker_id] for marker_id in sorted(carried))


def read_carried_marker_entries(raw: object, *, source: str) -> tuple[MarkerLibraryEntry, ...]:
    """The marker definitions a folder run's record carries under :data:`CARRIED_MARKERS_KEY`.

    ``raw`` is the value under that key; ``None`` (the key absent) carries
    nothing. ``source`` names the record. Anything other than a list of
    marker definitions in the shape of the user marker library, or a marker
    defined twice, refuses the record with
    :class:`CarriedMarkerDefinitionRefused` and the reason. A definition of a
    built-in marker id with the built-in category and bindability is read as
    the built-in marker and left out of the entries; one that differs refuses
    the record, naming the clash. The entries are returned sorted by marker
    id.
    """

    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise CarriedMarkerDefinitionRefused(
            f"{source}: {CARRIED_MARKERS_KEY} must be a list of marker definitions, "
            f"got {type(raw).__name__}"
        )
    built_in = bundled_marker_library()
    entries: dict[str, MarkerLibraryEntry] = {}
    # Built-in markers the record restates with their built-in meaning.
    restated: set[str] = set()
    for position, item in enumerate(raw, start=1):
        label = (
            f"marker {item.get('marker_id')!r}"
            if isinstance(item, Mapping) and item.get("marker_id") is not None
            else f"definition {position}"
        )
        try:
            entry = marker_library_entry_from_dict(
                dict(item) if isinstance(item, Mapping) else item, source=source
            )
        except KeyError as err:
            raise CarriedMarkerDefinitionRefused(
                f"{source}: the carried definition of {label} has no {err.args[0]}"
            ) from err
        except (TypeError, ValueError) as err:
            raise CarriedMarkerDefinitionRefused(
                f"{source}: the carried definition of {label} is not a marker definition ({err})"
            ) from err
        if entry.marker_id in entries or entry.marker_id in restated:
            raise CarriedMarkerDefinitionRefused(
                f"{source} carries two definitions of marker {entry.marker_id!r}"
            )
        held = built_in.get(entry.marker_id)
        if held is None:
            entries[entry.marker_id] = entry
            continue
        if meaning_differences(held, entry):
            raise CarriedMarkerDefinitionRefused(
                built_in_redefinition_refusal(
                    held,
                    entry,
                    scope=source,
                    remedy=(
                        "the lab that wrote it must give its marker an id of its own "
                        "and bind the channels to that id"
                    ),
                )
            )
        restated.add(entry.marker_id)
    return tuple(entries[marker_id] for marker_id in sorted(entries))


def carried_marker_entries_payload(entries: Iterable[MarkerLibraryEntry]) -> list[dict[str, object]]:
    """``entries`` as a record writes them under :data:`CARRIED_MARKERS_KEY`, sorted by marker id."""

    return [entry.to_dict() for entry in sorted(entries, key=lambda entry: entry.marker_id)]


__all__ = [
    "BUILT_IN_SCOPE",
    "CARRIED_MARKERS_KEY",
    "BuiltInMarkerRedefined",
    "CarriedMarkerDefinitionRefused",
    "DeclaredMarkers",
    "MEANING_FIELDS",
    "carried_marker_entries_payload",
    "declared_markers_of",
    "local_declared_markers",
    "meaning_differences",
    "package_declared_markers",
    "package_marker_library",
    "package_marker_entries_to_carry",
    "read_carried_marker_entries",
]
