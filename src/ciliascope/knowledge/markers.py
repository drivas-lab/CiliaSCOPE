"""Marker library: the catalog of biological markers a sample channel
can carry.

A marker is the biological identity of a stain: ``dapi`` (DNA),
``arl13b`` (cilium membrane), ``pericentrin`` (centrosome scaffold),
and so on. Marker library entries carry the canonical identifier
(``marker_id``), human-facing display text, aliases the cohort-load
code resolves against incoming channel names, the imaging defaults
(LUT, contrast bounds), a category for inactive-section footer text,
a primary-source citation, and a ``bindable`` flag that lets consumer
registries (``BASAL_BODY_RECIPES``, ``BootstrapInputBinding``) refuse
to bind a non-bindable identity like ``unknown-stain``.

The library is an identity catalog only. It does not carry consumer
semantics (which recipes apply, which model bootstrap reads what,
which measurement profile lives where). Those are declared by the
consumers and dispatched off ``marker_id``.

The merge order across scopes is core ∪ user ∪ cohort, with cohort
winning over user winning over core for repeated ``marker_id``s.

A built-in marker's meaning is the same on every machine. A lab may have
declared a marker before the built-in library gained one of the same id (a
lab's own ``smo`` written before Smoothened was built in). When that
definition agrees with the built-in one on what the stain is
(:data:`MEANING_FIELDS`), it is the built-in stain, shown as the lab's file
shows it; when it disagrees, the library is refused with a sentence naming
the clash and asking the lab to give its marker an id of its own
(:func:`entries_beside_built_in`).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ciliascope.errors import InputRefusal
from ciliascope.io.yaml_files import parse_yaml, write_yaml

# ``MarkerId`` is a string. The invariant lives in the validator:
# lowercase, kebab-case, ASCII alphanumerics only. The type alias is
# documentation; runtime enforcement happens in
# ``MarkerLibraryEntry.__post_init__``.
MarkerId = str

# The non-bindable sentinel marker assigned to a channel whose biological
# identity is not yet known: a single dropped file the active convention
# cannot place, or a manifest that does not enumerate the channel. It is
# part of the core marker library, with ``bindable=False`` so runners refuse to
# bind it, and the unassigned-channel UI surfaces any channel carrying it so
# the annotator can assign a real marker before export.
UNKNOWN_STAIN_MARKER_ID: MarkerId = "unknown-stain"

# The identity carried by a channel plane the pipeline computes rather than
# reads off the microscope: the nucleus prior fed to the segmentation network
# as an extra input channel. It is part of the core marker library, in the
# ``derived`` category with ``bindable=False`` so measurement and recipe
# consumers refuse to treat it as a biological stain, while the nnU-Net export
# validator admits it on the strength of its category so the prior plane exports
# under its own registered identity rather than under a biological marker id.
DERIVED_PRIOR_MARKER_ID: MarkerId = "derived-prior"


_MARKER_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

# ``derived`` names channels the pipeline computes as network inputs (the
# nucleus prior), not stains an annotator identifies. Such channels are
# non-bindable (no measurement or recipe consumer binds them) but they are a
# legitimate, explicitly-labeled export channel, distinct from the
# ``unidentified`` sentinel used for a stain whose identity is unknown.
_ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    {
        "cilium-body",
        "centrosome",
        "nucleus",
        "tubulin-network",
        "transmitted-light",
        "unidentified",
        "derived",
    }
)

# The category whose markers are computed network-input planes. The nnU-Net
# export validator admits a channel carrying such a marker even though it is
# non-bindable, because it is a derived input plane rather than an
# unidentified stain.
DERIVED_CHANNEL_CATEGORY: str = "derived"

# Categories whose markers back a segmentation mask schema the model and
# annotator both produce and review. A wrong identity on such a channel
# yields a visibly bad mask (the channel self-checks), so the channel
# loader is free to keep an inferred identity in these categories as an
# auto-suggestion.
SEGMENTATION_TARGET_CATEGORIES: frozenset[str] = frozenset(
    {"nucleus", "cilium-body"}
)

# Categories whose markers feed downstream cross-channel measurement and
# carry no segmentation self-check, so a wrong identity exports silently.
# The channel loader resets an inferred identity in these categories to
# unset and asks the user to confirm it: the basal-body / "third
# channel" case (pericentrin, the centrins, gamma-tubulin, and any
# tubulin-network marker). ``transmitted-light`` and ``unidentified`` are
# deliberately excluded: a DIC/brightfield channel carries no mislabel
# hazard, and the unidentified sentinel is routed by the existing
# unassigned-channel path rather than the contested-measurement reset.
MEASUREMENT_MARKER_CATEGORIES: frozenset[str] = frozenset(
    {"centrosome", "tubulin-network"}
)


_GREEK_TO_ASCII: dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "ι": "iota",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "ξ": "xi",
    "ο": "omicron",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "υ": "upsilon",
    "φ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
}


def normalize_alias(text: str) -> str:
    """ASCII-fold and lowercase an alias for matching.

    Greek glyphs map to their ASCII spellings (``γ`` → ``gamma``).
    Accents and combining marks are stripped. Internal whitespace and
    punctuation other than hyphens collapse to a single hyphen so an
    incoming ``ARL13B`` matches an alias of ``arl-13b`` or
    ``arl_13b``. The result is suitable for an equality compare
    against a normalized alias table.
    """

    if not isinstance(text, str):
        raise ValueError(f"normalize_alias expects str, got {type(text).__name__}")
    lowered = text.lower()
    replaced = "".join(_GREEK_TO_ASCII.get(ch, ch) for ch in lowered)
    decomposed = unicodedata.normalize("NFKD", replaced)
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))
    collapsed = re.sub(r"[^a-z0-9]+", "-", ascii_only)
    return collapsed.strip("-")


@dataclass(frozen=True)
class MarkerLibraryEntry:
    """One marker the library knows about.

    Fields:

    - ``marker_id``: canonical lowercase-kebab identity
      (``^[a-z0-9]+(-[a-z0-9]+)*$``). Stable across versions; consumer
      registries dispatch on this value.
    - ``display_name``: human-readable label rendered in UI. Greek
      glyphs and capitalization belong here, never in ``marker_id``.
    - ``aliases``: alternative spellings the cohort-load alias
      resolver can match. Authored in ASCII-folded form (no Greek
      glyphs, no whitespace), against which incoming channel names
      compare after ``normalize_alias``.
    - ``bindable``: when ``False``, consumer registries
      (``BASAL_BODY_RECIPES``, ``BootstrapInputBinding``) refuse to
      register a recipe or binding against this marker_id.
      ``unknown-stain`` is declared with ``bindable=False`` so the
      cohort-load fallback for un-identifiable channels is a
      structurally-typed value rather than an annotator typo.
    - ``category``: one of the closed-vocab category strings; powers
      the inactive-sections-footer text in Masks.
    - ``default_lut_id``: the napari LUT id the channel-display logic
      reaches for when this marker binds a channel.
    - ``default_contrast_bounds``: the (low_percentile, high_percentile)
      pair the channel-display logic seeds the contrast slider with,
      or ``None`` to fall back to the global default.
    - ``primary_source``: DOI or primary literature citation where
      the marker's biological function is documented, or ``None`` when no
      citation has been registered yet (label-free entries such as ``dic``
      and ``brightfield``, the ``unknown-stain`` fallback, and entries
      whose citation registration is still pending). ``None`` rather than a
      placeholder string so an absent citation is not mistaken for a value.
    - ``notes``: free text the library curator can use to record
      gotchas, lot-number caveats, or staining-protocol tips.
    """

    marker_id: MarkerId
    display_name: str
    aliases: tuple[str, ...] = ()
    bindable: bool = True
    category: str = "unidentified"
    default_lut_id: str = "gray"
    default_contrast_bounds: tuple[float, float] | None = None
    primary_source: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.marker_id, str) or not _MARKER_ID_PATTERN.fullmatch(
            self.marker_id
        ):
            raise ValueError(
                f"marker_id must match {_MARKER_ID_PATTERN.pattern!r}, "
                f"got {self.marker_id!r}"
            )
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError(
                f"display_name must be a non-empty string, "
                f"got {self.display_name!r}"
            )
        if not isinstance(self.aliases, tuple) or not all(
            isinstance(a, str) and a for a in self.aliases
        ):
            raise ValueError(
                f"aliases must be a tuple of non-empty strings, "
                f"got {self.aliases!r}"
            )
        # Aliases are authored in ASCII-folded form; reject Greek
        # glyphs and whitespace at construction time so library
        # authoring does not silently produce un-matchable entries.
        for alias in self.aliases:
            normalized = normalize_alias(alias)
            if normalized != alias:
                raise ValueError(
                    f"alias {alias!r} on marker {self.marker_id!r} must be "
                    f"authored in ASCII-folded form (expected {normalized!r})"
                )
        if not isinstance(self.bindable, bool):
            raise ValueError(
                f"bindable must be a bool, got {type(self.bindable).__name__}"
            )
        if self.category not in _ALLOWED_CATEGORIES:
            raise ValueError(
                f"category must be one of {sorted(_ALLOWED_CATEGORIES)}, "
                f"got {self.category!r}"
            )
        if not isinstance(self.default_lut_id, str) or not self.default_lut_id:
            raise ValueError(
                f"default_lut_id must be a non-empty string, "
                f"got {self.default_lut_id!r}"
            )
        if self.default_contrast_bounds is not None:
            if (
                not isinstance(self.default_contrast_bounds, tuple)
                or len(self.default_contrast_bounds) != 2
            ):
                raise ValueError(
                    "default_contrast_bounds must be a (low, high) tuple or None, "
                    f"got {self.default_contrast_bounds!r}"
                )
            low, high = self.default_contrast_bounds
            if not (0.0 <= low < high <= 100.0):
                raise ValueError(
                    "default_contrast_bounds must satisfy "
                    f"0 <= low < high <= 100, got {self.default_contrast_bounds!r}"
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize the entry to a YAML-ready mapping.

        The shape matches the one ``marker_library_entry_from_dict``
        reads, so an entry that ``to_dict``-then-``…_from_dict``-
        roundtrips produces an equal instance. The cohort manifest reaches for
        this when persisting cohort-scoped marker additions alongside
        the rest of the manifest.
        """

        bounds = self.default_contrast_bounds
        return {
            "marker_id": self.marker_id,
            "display_name": self.display_name,
            "aliases": list(self.aliases),
            "bindable": self.bindable,
            "category": self.category,
            "default_lut_id": self.default_lut_id,
            "default_contrast_bounds": (
                None if bounds is None else [float(bounds[0]), float(bounds[1])]
            ),
            "primary_source": self.primary_source,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class MarkerLibrary:
    """A merged view of marker library entries, keyed by marker_id.

    The library is constructed by merging entries from up to three
    scopes (core, user, cohort) with cohort > user > core for repeated
    ``marker_id``s.
    """

    entries: tuple[MarkerLibraryEntry, ...]

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for entry in self.entries:
            if entry.marker_id in seen:
                raise ValueError(
                    f"MarkerLibrary contains duplicate marker_id "
                    f"{entry.marker_id!r}"
                )
            seen.add(entry.marker_id)

    def __iter__(self) -> Iterator[MarkerLibraryEntry]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, marker_id: str) -> MarkerLibraryEntry | None:
        for entry in self.entries:
            if entry.marker_id == marker_id:
                return entry
        return None

    def __contains__(self, marker_id: object) -> bool:
        return isinstance(marker_id, str) and self.get(marker_id) is not None


# The fields of a marker definition that decide what a channel bound to it is:
# ``category``, the kind of structure it stains, from which a training role, a
# measurement role or the basal-body recipe picks its channel; and
# ``bindable``, whether a channel may be bound to the marker at all. The other
# fields are display and documentation. Aliases among them match a source
# file's channel names to marker ids when channels are first bound, against this
# machine's library; a package's channels are already bound by marker id, so
# the aliases it carries resolve none of them.
MEANING_FIELDS = ("bindable", "category")


def meaning_differences(first: MarkerLibraryEntry, second: MarkerLibraryEntry) -> tuple[str, ...]:
    """The fields of :data:`MEANING_FIELDS` on which two definitions of one marker disagree."""

    return tuple(name for name in MEANING_FIELDS if getattr(first, name) != getattr(second, name))


class BuiltInMarkerRedefined(InputRefusal):
    """A lab's definition gives a built-in marker id another meaning than the built-in one."""


def _meaning_text(entry: MarkerLibraryEntry, fields: tuple[str, ...]) -> str:
    parts = []
    for name in fields:
        if name == "category":
            parts.append(f"category {entry.category}")
        else:
            parts.append("bindable" if entry.bindable else "not bindable")
    return ", ".join(parts)


def built_in_redefinition_refusal(
    built_in: MarkerLibraryEntry, entry: MarkerLibraryEntry, *, scope: str, remedy: str
) -> str:
    """The sentence refusing ``entry``, declared by ``scope``, for giving a built-in id another meaning.

    ``remedy`` is the closing clause saying how the lab gives its marker an
    id of its own.
    """

    differing = meaning_differences(built_in, entry)
    return (
        f"{scope} defines the marker {entry.marker_id!r} as "
        f"{_meaning_text(entry, differing)}, but {entry.marker_id!r} is a built-in "
        f"marker, {built_in.display_name}, defined as "
        f"{_meaning_text(built_in, differing)}. One marker id cannot name two "
        f"stains, so {remedy}"
    )


RENAME_IN_USER_LIBRARY = (
    "create a marker with an id of its own in the Marker library group of the "
    "plugin's Settings, bind the channels to it, and delete this definition there"
)
"""How a lab whose own marker clashes with a built-in one gives it an id of its own."""


def entries_beside_built_in(
    built_in: Iterable[MarkerLibraryEntry],
    entries: Iterable[MarkerLibraryEntry],
    *,
    scope: str,
    remedy: str,
) -> tuple[MarkerLibraryEntry, ...]:
    """``entries``, once none of them gives a built-in marker id another meaning.

    A definition of a built-in marker id that agrees with the built-in one on
    :data:`MEANING_FIELDS` is the built-in stain and is kept: the lab's own
    library may show it its own way, as it may any built-in marker. One that
    disagrees raises :class:`BuiltInMarkerRedefined` naming ``scope``, the
    marker and both meanings, ending with ``remedy``.
    """

    by_id = {entry.marker_id: entry for entry in built_in}
    kept = tuple(entries)
    for entry in kept:
        held = by_id.get(entry.marker_id)
        if held is not None and meaning_differences(held, entry):
            raise BuiltInMarkerRedefined(
                built_in_redefinition_refusal(held, entry, scope=scope, remedy=remedy)
            )
    return kept


def merge_libraries(
    core: Iterable[MarkerLibraryEntry],
    user: Iterable[MarkerLibraryEntry] = (),
    cohort: Iterable[MarkerLibraryEntry] = (),
) -> MarkerLibrary:
    """Merge marker library entries across scopes.

    Precedence: cohort > user > core. Repeated ``marker_id``s in a
    higher-precedence scope replace the lower-precedence entry
    wholesale (no field-level merge). Marker_ids unique to a single
    scope pass through unchanged.

    The returned library preserves a deterministic order: marker_ids
    are sorted alphabetically. This is the ordering the merge hash
    runs over and the ordering the napari dropdown surfaces.
    """

    merged: dict[str, MarkerLibraryEntry] = {}
    for entry in core:
        merged[entry.marker_id] = entry
    for entry in user:
        merged[entry.marker_id] = entry
    for entry in cohort:
        merged[entry.marker_id] = entry
    ordered = tuple(merged[mid] for mid in sorted(merged))
    return MarkerLibrary(entries=ordered)


def resolve_marker_id(name: str, library: MarkerLibrary) -> MarkerId | None:
    """Return the canonical marker_id whose aliases or marker_id
    matches an incoming channel name, or ``None`` when no match.

    The match runs after ``normalize_alias`` on both sides so an
    incoming ``"γ-tubulin"`` resolves against an alias authored as
    ``"gamma-tubulin"``. Marker_ids themselves are valid match keys
    (an incoming channel literally named ``arl13b`` resolves to
    ``arl13b`` without needing an explicit alias).
    """

    if not isinstance(name, str):
        return None
    normalized = normalize_alias(name)
    if not normalized:
        return None
    for entry in library.entries:
        if normalized == entry.marker_id:
            return entry.marker_id
        if normalized in entry.aliases:
            return entry.marker_id
    return None


def is_segmentation_target_marker(
    marker_id: str, library: MarkerLibrary
) -> bool:
    """Return whether ``marker_id`` names a segmentation-target marker.

    True when the marker's library category backs a mask schema the
    model and annotator produce and review (``nucleus`` or
    ``cilium-body``). An unknown ``marker_id`` (one not registered in
    ``library``) returns False, because only a registered marker
    carries a category to classify.
    """

    entry = library.get(marker_id)
    return entry is not None and entry.category in SEGMENTATION_TARGET_CATEGORIES


def is_measurement_marker(marker_id: str, library: MarkerLibrary) -> bool:
    """Return whether ``marker_id`` names a measurement marker whose
    identity the channel loader must defer to the user.

    True when the marker's library category is a measurement category
    (``centrosome`` or ``tubulin-network``), the identities that feed
    cross-channel measurement and would export silently if mislabeled.
    An unknown ``marker_id`` returns False.
    """

    entry = library.get(marker_id)
    return entry is not None and entry.category in MEASUREMENT_MARKER_CATEGORIES


# The category whose markers stain the centrosome, and so the basal body at a
# cilium's base: pericentrin, gamma-tubulin, the centrins. Any bindable marker
# a human has registered here can carry the basal-body role in training and
# measurement; a new marker joins by being named in the library, never by an
# edit to a conditional somewhere downstream.
CENTROSOME_CATEGORY: str = "centrosome"

# The categories a training or scoring channel list may name in place of a
# marker id. A selector naming one of these resolves, per package, to that
# package's single bindable channel in the category, so one three-channel
# arm can take pericentrin from one package and gamma-tubulin from another as
# the same "centrosome" input plane.
SELECTABLE_CHANNEL_CATEGORIES: frozenset[str] = frozenset({CENTROSOME_CATEGORY})


def centrosome_marker_ids(library: MarkerLibrary) -> frozenset[MarkerId]:
    """Every bindable marker registered in the centrosome category."""

    return frozenset(
        entry.marker_id
        for entry in library
        if entry.category == CENTROSOME_CATEGORY and entry.bindable
    )


def is_channel_category_selector(name: str) -> bool:
    """Return whether ``name`` names a category a channel list may select by."""

    return name in SELECTABLE_CHANNEL_CATEGORIES


_DEFAULT_CORE_ENTRY_CACHE: dict[str, tuple[MarkerLibraryEntry, ...]] = {}


_USER_LIBRARY_DEFAULT = object()


def load_marker_library(
    core_path: Path | None = None,
    user_path: Path | None | object = _USER_LIBRARY_DEFAULT,
    cohort_entries: Iterable[MarkerLibraryEntry] = (),
) -> MarkerLibrary:
    """Load and merge marker library scopes.

    ``core_path`` defaults to the package's bundled library YAML at
    ``knowledge/data/marker_library/core.yaml``, read as package data so it
    resolves whether the package is installed on disk or imported straight
    from a wheel archive. A missing core library is an error, never an empty
    library: every recipe and role binding validates against it, and an empty
    library would make each of them fail on its first marker.

    ``user_path`` is the person's own markers, those created in Settings ›
    Markers or from a channel's marker list on the Load images tab. It
    defaults to :func:`default_user_marker_library_path`, read when the file
    exists, so a marker a person created is offered for every channel and is
    known to the folder plan and the measurement that bind channels by
    marker. ``None`` loads no user markers. ``cohort_entries`` is the
    in-memory tuple of entries a cohort manifest contributes; the cohort
    layer is highest-precedence.
    """

    core_entries = (
        _load_library_yaml(core_path) if core_path is not None else _load_default_core()
    )
    if user_path is _USER_LIBRARY_DEFAULT:
        resolved_user_path: Path | None = default_user_marker_library_path()
        user_entries = load_user_marker_entries()
    elif user_path is None:
        resolved_user_path = None
        user_entries = ()
    else:
        resolved_user_path = Path(user_path)  # type: ignore[arg-type]
        user_entries = _load_library_yaml(resolved_user_path)
    user_entries = entries_beside_built_in(
        core_entries,
        user_entries,
        scope=f"The user marker library {resolved_user_path}",
        remedy=RENAME_IN_USER_LIBRARY,
    )
    cohort_tuple = entries_beside_built_in(
        core_entries,
        cohort_entries,
        scope="The cohort manifest",
        remedy="give the cohort's marker an id of its own in the cohort manifest",
    )
    return merge_libraries(core_entries, user_entries, cohort_tuple)


@lru_cache(maxsize=1)
def bundled_marker_library() -> MarkerLibrary:
    """Return the packaged core marker library, loaded once per process.

    Channel-name resolution, role-binding validation and marker colour
    lookups consult the core library on every call; this shares one merged
    instance between them. It carries no user or cohort entries; call
    :func:`load_marker_library` to merge those scopes.
    """

    return load_marker_library(user_path=None)


def _default_core_resource():
    from importlib.resources import files

    return files("ciliascope") / "knowledge" / "data" / "marker_library" / "core.yaml"


def _load_default_core() -> tuple[MarkerLibraryEntry, ...]:
    resource = _default_core_resource()
    cache_key = str(resource)
    cached = _DEFAULT_CORE_ENTRY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if not resource.is_file():
        raise FileNotFoundError(
            "the packaged marker library knowledge/data/marker_library/core.yaml "
            "is missing from the ciliascope package"
        )
    entries = _parse_library_yaml(
        resource.read_text(encoding="utf-8"),
        source=str(resource),
    )
    _DEFAULT_CORE_ENTRY_CACHE[cache_key] = entries
    return entries


def _load_library_yaml(path: Path) -> tuple[MarkerLibraryEntry, ...]:
    return _parse_library_yaml(path.read_text(encoding="utf-8"), source=str(path))


def _parse_library_yaml(text: str, *, source: str) -> tuple[MarkerLibraryEntry, ...]:
    raw = parse_yaml(text, source=source) or {}
    path = source
    if not isinstance(raw, dict):
        raise ValueError(
            f"marker library {path} must be a YAML mapping at the top level, "
            f"got {type(raw).__name__}"
        )
    entries_raw = raw.get("entries", ())
    if not isinstance(entries_raw, list):
        raise ValueError(
            f"marker library {path} 'entries' must be a list, "
            f"got {type(entries_raw).__name__}"
        )
    return tuple(marker_library_entry_from_dict(d, source=str(path)) for d in entries_raw)


def default_user_marker_library_path() -> Path:
    """Return the on-disk path for the user-scoped marker library.

    Annotator-authored marker entries persist to
    ``~/.ciliascope/user_markers.yaml`` alongside the rest of the
    per-user state. The path is created on first save and read on
    every library load.
    """

    return Path.home() / ".ciliascope" / "user_markers.yaml"


def load_user_marker_entries(
    path: Path | None = None,
) -> tuple[MarkerLibraryEntry, ...]:
    """Read the user marker library file, returning the entries.

    Returns an empty tuple when the file does not exist. Raises
    ``ValueError`` on malformed YAML so a corrupt file surfaces in
    the UI rather than silently dropping annotator-authored entries.
    """

    resolved = path if path is not None else default_user_marker_library_path()
    if not resolved.exists():
        return ()
    return _load_library_yaml(resolved)


def save_user_marker_entries(
    entries: Iterable[MarkerLibraryEntry],
    path: Path | None = None,
) -> Path:
    """Persist the user marker library file, replacing prior contents.

    Writes atomically through the shared YAML writer so a crash mid-write
    leaves either the prior file or the new file. The directory is created
    if absent. Returns the path written to.
    """
    resolved = path if path is not None else default_user_marker_library_path()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {"entries": [entry.to_dict() for entry in entries]}
    write_yaml(resolved, payload)
    return resolved


def _normalized_primary_source(value: object) -> str | None:
    """Return a real citation string, or ``None`` for an absent one.

    A missing key, an explicit ``null``, an empty string, and the legacy
    ``"n/a"`` placeholder all map to ``None`` so an unpopulated citation is
    represented as absent rather than as a sentinel string.
    """

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"primary_source must be a string or null, got {type(value).__name__}"
        )
    stripped = value.strip()
    if stripped == "" or stripped == "n/a":
        return None
    return value


def marker_library_entry_from_dict(
    d: object, *, source: str = "<in-memory>"
) -> MarkerLibraryEntry:
    """Materialize a ``MarkerLibraryEntry`` from a dict-shaped payload.

    Symmetric with ``MarkerLibraryEntry.to_dict``: a round-trip through
    those two functions yields an equal entry. ``source`` is a
    free-form label for error messages identifying where the payload
    came from (a file path, a cohort manifest, an in-memory test
    fixture).
    """

    if not isinstance(d, dict):
        raise ValueError(
            f"marker library {source}: entry must be a mapping, "
            f"got {type(d).__name__}"
        )
    # Cohort manifests and user libraries may carry an empty ``binds_as``
    # family list from an older writer. Empty is read as absent; a non-empty
    # list names a family expansion that nothing implements, so it is refused
    # rather than silently dropped.
    if d.get("binds_as"):
        raise ValueError(
            f"marker library {source}: marker {d.get('marker_id')!r} declares "
            f"binds_as {d['binds_as']!r}, but marker family expansion is not "
            "supported; bind each channel to one marker_id"
        )
    bounds_raw = d.get("default_contrast_bounds")
    if bounds_raw is None:
        bounds: tuple[float, float] | None = None
    else:
        if not isinstance(bounds_raw, (list, tuple)) or len(bounds_raw) != 2:
            raise ValueError(
                f"marker library {source}: default_contrast_bounds must be a "
                f"[low, high] pair, got {bounds_raw!r}"
            )
        bounds = (float(bounds_raw[0]), float(bounds_raw[1]))
    return MarkerLibraryEntry(
        marker_id=d["marker_id"],
        display_name=d["display_name"],
        aliases=tuple(d.get("aliases", ())),
        bindable=bool(d.get("bindable", True)),
        category=d.get("category", "unidentified"),
        default_lut_id=d.get("default_lut_id", "gray"),
        default_contrast_bounds=bounds,
        primary_source=_normalized_primary_source(d.get("primary_source")),
        notes=d.get("notes", ""),
    )
