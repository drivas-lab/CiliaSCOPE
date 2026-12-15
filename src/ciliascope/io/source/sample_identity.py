"""Conservative sample, slide, and experiment identity inference with source provenance.

Populates identity fields only when backed by a registered pattern or known Leica
export layout (``.xlef`` sidecar or parent folder name), leaving unattested fields
empty.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ciliascope.io.source.leica_project_file import read_xlef_project

_LEICA_CHANNEL_SUFFIX_RE = re.compile(r"--C\d+$", re.IGNORECASE)
_LEICA_IMAGE_STEM_RE = re.compile(
    r"^(?P<well>[A-Za-z]\d+)-Image(?P<image_no>\d+)$"
)

DEFAULT_FILENAME_PATTERNS: tuple[tuple[str, str], ...] = (
    ("leica_image_stem", r"^(?P<slide_id>.+)-Image\d+$"),
)
"""Built-in filename patterns, as ``(recipe id, regex)`` pairs.

Only the Leica image-stem shape (``<slide_id>-Image<n>``) is built in. User
patterns are passed in before this default and therefore take precedence.
"""


@dataclass(frozen=True)
class IdentityMatch:
    """Inferred identity fields (``recipe_id``, ``sample_id``, optional
    ``slide_id``/``experiment_id``, and captured ``fields``).
    """

    recipe_id: str
    sample_id: str
    slide_id: str | None
    experiment_id: str | None = None
    fields: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RawLoadIdentityFields:
    """Resolved sample, slide, and experiment ids paired with their ``MetadataSource``
    vocabulary strings (or ``""``) and attesting ``*_recipe_id``s.
    """

    sample_id: str
    sample_source: str
    sample_source_recipe_id: str | None
    slide_id: str | None
    slide_source: str
    slide_source_recipe_id: str | None
    experiment_id: str | None
    experiment_source: str
    experiment_source_recipe_id: str | None


def preview_pattern(regex: str, text: str) -> tuple[str, dict[str, str]]:
    """Match ``regex`` at start of stripped ``text`` (``re.match``), returning
    ``("Match", non_empty_named_groups)`` or an error status with ``{}``.
    """

    try:
        compiled = re.compile(regex)
    except re.error:
        return "Pattern is incomplete", {}
    match = compiled.match(text.strip())
    if match is None:
        return "No match", {}
    fields = {name: value for name, value in match.groupdict().items() if value}
    if not fields:
        return "Regex names no fields", {}
    return "Match", fields


def match_filename_identity(
    filename: str,
    *,
    user_patterns: tuple[tuple[str, str], ...] = (),
    disabled_builtin_patterns: frozenset[str] = frozenset(),
) -> IdentityMatch | None:
    """Return the first :class:`IdentityMatch` for ``filename`` (stripping
    ``.ome.tif``/``.tif``/``.tiff``/``.czi``/``.nd2``/``.lif``) across
    ``user_patterns`` then enabled built-ins, or ``None``.

    Falls back to the stem as ``sample_id`` when a matching pattern captures only
    auxiliary fields such as ``slide_id``/``slide``.
    """

    raw = filename.strip()
    if not raw:
        return None
    path = Path(raw)
    stem = _image_stem(path.name)
    if stem == path.name and path.suffix.lower() in {".czi", ".nd2", ".lif"}:
        stem = path.stem
    builtin_patterns = tuple(
        pattern
        for pattern in DEFAULT_FILENAME_PATTERNS
        if pattern[0] not in disabled_builtin_patterns
    )
    for recipe_id, regex in (*user_patterns, *builtin_patterns):
        status, fields = preview_pattern(regex, stem)
        if status != "Match":
            continue
        sample_id = fields.get("sample_id") or stem
        slide_id = fields.get("slide_id") or fields.get("slide")
        return IdentityMatch(
            recipe_id=recipe_id,
            sample_id=sample_id,
            slide_id=slide_id,
            fields=fields,
        )
    return None


def match_path_identity(
    path: str | Path,
    *,
    user_patterns: tuple[tuple[str, str], ...] = (),
    disabled_builtin_patterns: frozenset[str] = frozenset(),
) -> IdentityMatch | None:
    """Try user patterns and enabled built-in patterns before the Leica fallback. For
    Leica, use the uppercase well as slide ID and prefix the sample with the
    experiment from the first readable .xlef or the parent folder.
    """

    source = Path(path)
    user_match = match_filename_identity(
        source.name,
        user_patterns=user_patterns,
        disabled_builtin_patterns=disabled_builtin_patterns,
    )
    if user_match is not None and user_match.recipe_id != "leica_image_stem":
        return IdentityMatch(
            recipe_id=user_match.recipe_id,
            sample_id=user_match.sample_id,
            slide_id=user_match.slide_id,
            experiment_id=None,
            fields=user_match.fields,
        )

    leica = _match_leica_image_filename(source.name)
    if leica is None:
        return None
    image_stem = f"{leica['well']}-Image{leica['image_no']}"
    parent = source.parent
    experiment_id, recipe_id = _resolve_leica_experiment_id(parent)
    if experiment_id is None:
        # The bare Leica filename without container metadata behaves
        # like the existing leica_image_stem fallback: the loader
        # composes sample_id from the stem, and the recipe carries
        # no project identity.
        return IdentityMatch(
            recipe_id="leica_image_stem",
            sample_id=image_stem,
            slide_id=leica["well"],
            experiment_id=None,
            fields={"slide_id": leica["well"], "image_no": leica["image_no"]},
        )
    return IdentityMatch(
        recipe_id=recipe_id,
        sample_id=f"{experiment_id}.{image_stem}",
        slide_id=leica["well"],
        experiment_id=experiment_id,
        fields={
            "slide_id": leica["well"],
            "image_no": leica["image_no"],
            "experiment_id": experiment_id,
        },
    )


def resolve_raw_load_identity(
    *,
    sample_id: str | None,
    source_paths: tuple[str | Path, ...] = (),
    user_patterns: tuple[tuple[str, str], ...] = (),
    disabled_builtin_patterns: frozenset[str] = frozenset(),
    preserve_identity: bool = False,
    current_slide_id: str = "",
    current_sample_source: str = "",
    current_sample_source_recipe_id: str | None = None,
    current_slide_source: str = "",
    current_slide_source_recipe_id: str | None = None,
    current_experiment_id: str = "",
    current_experiment_source: str = "",
    current_experiment_source_recipe_id: str | None = None,
) -> RawLoadIdentityFields:
    """Resolve ``sample_id``, ``slide_id``, and ``experiment_id`` with provenance
    sources for a raw load.

    Preserves non-blank ``current_slide_id``/``current_experiment_id`` (and their
    sources) when ``preserve_identity=True``. Otherwise attests matched filename ids
    as ``filename_regex`` (else ``legacy_unattested``) and experiment ids from
    ``source_paths[0]`` as ``leica_sidecar`` (``.xlef``), ``folder_name``, or
    ``filename_regex``. Returns empty fields when ``sample_id`` is blank.
    """
    sample_id_value = (sample_id or "").strip()
    if not sample_id_value:
        return RawLoadIdentityFields(
            sample_id="",
            sample_source="",
            sample_source_recipe_id=None,
            slide_id="",
            slide_source="",
            slide_source_recipe_id=None,
            experiment_id="",
            experiment_source="",
            experiment_source_recipe_id=None,
        )

    filename_match = match_filename_identity(
        sample_id_value,
        user_patterns=user_patterns,
        disabled_builtin_patterns=disabled_builtin_patterns,
    )
    slide_id = (
        filename_match.slide_id
        if filename_match is not None
        else infer_slide_id_from_sample_id(sample_id_value)
    )

    path_match = None
    if source_paths:
        path_match = match_path_identity(
            source_paths[0],
            user_patterns=user_patterns,
            disabled_builtin_patterns=disabled_builtin_patterns,
        )
    experiment_id_value = (
        path_match.experiment_id if path_match is not None else None
    )

    if preserve_identity and current_slide_id.strip():
        slide_id = current_slide_id.strip()
        sample_source = current_sample_source
        sample_recipe_id = current_sample_source_recipe_id
        slide_source = current_slide_source
        slide_recipe_id = current_slide_source_recipe_id
    elif filename_match is not None:
        sample_source = "filename_regex"
        sample_recipe_id = filename_match.recipe_id
        slide_source = "filename_regex" if slide_id else ""
        slide_recipe_id = filename_match.recipe_id if slide_id else None
    else:
        sample_source = "legacy_unattested"
        sample_recipe_id = None
        slide_source = "legacy_unattested" if slide_id else ""
        slide_recipe_id = None

    if preserve_identity and current_experiment_id.strip():
        experiment_id_value = current_experiment_id.strip()
        experiment_source = current_experiment_source
        experiment_recipe_id = current_experiment_source_recipe_id
    elif experiment_id_value:
        recipe_id = path_match.recipe_id if path_match is not None else ""
        if recipe_id == "leica_project_xlef":
            # The .xlef project file is written by the Leica LAS acquisition
            # software, so its project name is attested by the Leica sidecar.
            experiment_source = "leica_sidecar"
            experiment_recipe_id = recipe_id
        elif recipe_id == "leica_project_dirname":
            experiment_source = "folder_name"
            experiment_recipe_id = recipe_id
        else:
            experiment_source = "filename_regex"
            experiment_recipe_id = recipe_id or None
    else:
        experiment_source = ""
        experiment_recipe_id = None

    return RawLoadIdentityFields(
        sample_id=sample_id_value,
        sample_source=sample_source,
        sample_source_recipe_id=sample_recipe_id,
        slide_id=slide_id or "",
        slide_source=slide_source,
        slide_source_recipe_id=slide_recipe_id,
        experiment_id=experiment_id_value or "",
        experiment_source=experiment_source,
        experiment_source_recipe_id=experiment_recipe_id,
    )


def _image_stem(name: str) -> str:
    lower_name = name.lower()
    if lower_name.endswith(".ome.tif"):
        return name[:-8]
    if lower_name.endswith(".tiff"):
        return name[:-5]
    if lower_name.endswith(".tif"):
        return name[:-4]
    return name


def _match_leica_image_filename(filename: str) -> dict[str, str] | None:
    stem = _image_stem(filename)
    stem = _LEICA_CHANNEL_SUFFIX_RE.sub("", stem)
    match = _LEICA_IMAGE_STEM_RE.match(stem)
    if match is None:
        return None
    return {
        "well": match.group("well").upper(),
        "image_no": match.group("image_no"),
    }


def _resolve_leica_experiment_id(directory: Path) -> tuple[str | None, str]:
    """Return ``(experiment_id, recipe_id)`` for ``directory``: first readable
    ``*.xlef`` (``leica_project_xlef``), else directory name
    (``leica_project_dirname``), else ``(None, "leica_image_stem")``.
    """

    if directory.is_dir():
        xlef_candidates = sorted(directory.glob("*.xlef"))
        for sidecar in xlef_candidates:
            try:
                project = read_xlef_project(sidecar)
            except FileNotFoundError:
                continue
            if project is not None:
                return project.name, "leica_project_xlef"
        dirname = directory.name.strip()
        if dirname:
            return dirname, "leica_project_dirname"
    return None, "leica_image_stem"


def infer_slide_id_from_sample_id(sample_id: str) -> str | None:
    """Return the trimmed ``slide_id`` captured by built-in filename patterns for
    ``sample_id``, or ``None``.
    """

    match = match_filename_identity(sample_id)
    if match is None:
        return None
    slide_id = (match.slide_id or "").strip()
    return slide_id or None
