"""A comparison references measurement folders without modifying them.

Images are keyed by (run_id, sample_id). Groups identify conditions and
replicates identify independent experiments. Grouped images without a
declared replicate contribute to summaries only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

import yaml

import ciliascope
from ciliascope.errors import InputRefusal
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.validators import present_text_or_none, require_mapping, require_text

from .run_folder import RunFolder

PROJECT_SCHEMA_VERSION = "1.0"
PROJECT_FILENAME_SUFFIX = ".ciliascope-compare.yaml"
ImageKey = tuple[str, str]
CiliationEdgePolicy = Literal["include_edge_touching_nuclei", "exclude_edge_touching_nuclei"]
_EDGE_POLICIES = frozenset({"include_edge_touching_nuclei", "exclude_edge_touching_nuclei"})
_UNSPECIFIED = object()
ASSUMED_REPLICATE_LABEL = "1 (assumed)"
"""The replicate an image with a Group and no declared Replicate is summarized under.

All such images of one Group form this one replicate, shown with the word
"assumed" wherever it appears. It is never a declared replicate: it does not
enter a statistical test or a group's replicate count beside declared ones,
and a declared Replicate cannot take this label.
"""
CONTROL_NAMES = (
    "control",
    "controls",
    "ctrl",
    "wt",
    "wild type",
    "wild-type",
    "vehicle",
    "dmso",
    "mock",
    "untreated",
)
"""Conventional names for the control condition. A group is read as the
control when its name is one of these or begins with one followed by
something other than a letter or digit: "Control", "WT", "DMSO 0.1%",
"Mock-transfected", but not "WTAP knockout". Matched without regard to case
or surrounding spaces."""

_CONTROL_NAME = re.compile(
    "(?:" + "|".join(re.escape(name) for name in CONTROL_NAMES) + r")(?![^\W_])"
)


def is_control_name(group: str) -> bool:
    """Match a conventional control name or prefix, ignoring case and outer spaces."""

    return _CONTROL_NAME.match(group.strip().casefold()) is not None


_TOP_LEVEL_KEYS = frozenset(
    {"schema_version", "name", "ciliascope_version", "runs", "metadata_columns", "images", "settings"}
)


@dataclass(frozen=True)
class ProjectRun:
    """A measurement run and its provenance. The saved folder path is absolute."""

    run_id: str
    path: Path
    timestamp_utc: str
    tool_version: str | None
    experiment_id: str | None

    def to_dict(self) -> dict[str, object]:
        """Record the run with its resolved folder path."""
        return {
            "run_id": self.run_id,
            "path": str(self.path.resolve()),
            "timestamp_utc": self.timestamp_utc,
            "tool_version": self.tool_version,
            "experiment_id": self.experiment_id,
        }


@dataclass(frozen=True)
class ProjectImage:
    """One image's assignments and a read-only copy of its free-text metadata."""

    run_id: str
    sample_id: str
    include: bool = True
    group: str | None = None
    replicate: str | None = None
    metadata: Mapping[str, str] = MappingProxyType({})

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def replicate_assumed(self) -> bool:
        """The image has a Group and no declared Replicate."""

        return self.group is not None and self.replicate is None

    @property
    def summary_replicate(self) -> str | None:
        """The declared Replicate, else the assumed one for an image with a Group."""

        if self.replicate is not None:
            return self.replicate
        return ASSUMED_REPLICATE_LABEL if self.group is not None else None

    def to_dict(self) -> dict[str, object]:
        """Copy the image assignments and metadata into the comparison document."""
        return {
            "run_id": self.run_id,
            "sample_id": self.sample_id,
            "include": self.include,
            "group": self.group,
            "replicate": self.replicate,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ProjectSettings:
    """Choose measurements, contrasts, replicate pairing and group order.

    The ciliation edge policy determines whether nuclei touching the image
    border enter the denominator.
    """

    reference_group: str | None = None
    measurements: tuple[str, ...] = ()
    ciliation_edge_policy: CiliationEdgePolicy = "exclude_edge_touching_nuclei"
    replicates_matched: bool = False
    """Each replicate was one experiment that included every group, and one
    Replicate label names it in every group. The statistics then pair the
    groups' replicates by label; off, a label in two groups is two unrelated
    replicates. Pairing comes only from this declaration, never from labels
    that happen to recur."""
    group_order: tuple[str, ...] = ()
    """The order groups are shown in: figures left to right, tables top to
    bottom, exported rows. A group not named here follows the named ones in
    the order its first image appears; a name with no included image is
    skipped. Empty means first-appearance order throughout. The order never
    chooses the reference group, which is set on its own."""

    def __post_init__(self) -> None:
        if not isinstance(self.replicates_matched, bool):
            raise ValueError(
                f"replicates_matched must be true or false, got {self.replicates_matched!r}"
            )
        if self.ciliation_edge_policy not in _EDGE_POLICIES:
            raise ValueError(
                f"ciliation_edge_policy must be one of {sorted(_EDGE_POLICIES)}, "
                f"got {self.ciliation_edge_policy!r}"
            )
        object.__setattr__(self, "measurements", tuple(self.measurements))
        object.__setattr__(self, "group_order", tuple(self.group_order))
        if len(set(self.group_order)) != len(self.group_order):
            raise ValueError(f"group_order names a group twice: {list(self.group_order)}")

    def to_dict(self) -> dict[str, object]:
        """Record the comparison settings."""
        return {
            "reference_group": self.reference_group,
            "measurements": list(self.measurements),
            "ciliation_edge_policy": self.ciliation_edge_policy,
            "replicates_matched": self.replicates_matched,
            "group_order": list(self.group_order),
        }


@dataclass(frozen=True)
class AnalysisProject:
    """A comparison of runs with one entry per image in run order.

    Reading a comparison preserves the version recorded at creation, including
    a missing build version.
    """

    name: str
    runs: tuple[ProjectRun, ...]
    images: tuple[ProjectImage, ...]
    metadata_columns: tuple[str, ...] = ()
    settings: ProjectSettings = ProjectSettings()
    ciliascope_version: str | None = field(
        default_factory=lambda: ciliascope.provenance_version
    )
    schema_version: str = PROJECT_SCHEMA_VERSION

    def image(self, key: ImageKey) -> ProjectImage:
        """Look up (run_id, sample_id), raising KeyError for an unknown image."""
        for image in self.images:
            if (image.run_id, image.sample_id) == key:
                return image
        raise KeyError(key)

    def included(self) -> tuple[ProjectImage, ...]:
        """Return all included images, even those without a group."""
        return tuple(image for image in self.images if image.include)

    def analyzed(self) -> tuple[ProjectImage, ...]:
        """Return grouped, included images with either declared or assumed replicates."""

        return tuple(image for image in self.images if image.include and image.group is not None)

    def declared(self) -> tuple[ProjectImage, ...]:
        """Only grouped, included images with declared replicates can enter a test."""

        return tuple(image for image in self.analyzed() if image.replicate is not None)

    def groups(self) -> tuple[str, ...]:
        """List included groups in saved order, then new groups in order of appearance."""

        present = self._groups_by_first_appearance()
        ordered = tuple(group for group in self.settings.group_order if group in present)
        return (*ordered, *(group for group in present if group not in ordered))

    def default_reference_group(self) -> str | None:
        """For two groups, choose the sole control if one exists. Otherwise return None."""

        present = self._groups_by_first_appearance()
        if len(present) != 2:
            return None
        controls = [group for group in present if is_control_name(group)]
        return controls[0] if len(controls) == 1 else None

    def _groups_by_first_appearance(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(image.group for image in self.included() if image.group is not None)
        )

    def to_dict(self) -> dict[str, object]:
        """Build the YAML document for write_project."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "ciliascope_version": self.ciliascope_version,
            "runs": [run.to_dict() for run in self.runs],
            "metadata_columns": list(self.metadata_columns),
            "images": [image.to_dict() for image in self.images],
            "settings": self.settings.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: object) -> AnalysisProject:
        """Read a comparison mapping, rejecting unknown top-level keys or schema versions.

        A missing version raises ValueError. An unsupported version or extra
        top-level field raises ComparisonNotSavedByThisVersion.
        """
        mapping = require_mapping(payload, "analysis project")
        unknown = set(mapping) - _TOP_LEVEL_KEYS
        if "schema_version" not in mapping:
            # A file that states no schema version is some other YAML file,
            # not a comparison another version saved.
            if unknown:
                raise ValueError(f"unknown analysis project key: {sorted(unknown)[0]}")
            raise ValueError("it states no schema_version")
        if unknown:
            raise ComparisonNotSavedByThisVersion(
                f"it records {sorted(unknown)[0]}, which this version does not write"
            )
        schema = mapping.get("schema_version")
        if schema != PROJECT_SCHEMA_VERSION:
            raise ComparisonNotSavedByThisVersion(f"it records version {schema!r}")
        settings = require_mapping(mapping.get("settings"), "settings")
        return cls(
            name=require_text(mapping.get("name"), "name"),
            runs=tuple(_parse_run(item) for item in _sequence(mapping.get("runs"), "runs")),
            images=tuple(_parse_image(item) for item in _sequence(mapping.get("images"), "images")),
            metadata_columns=tuple(
                require_text(item, "metadata column")
                for item in _sequence(mapping.get("metadata_columns"), "metadata_columns")
            ),
            settings=ProjectSettings(
                reference_group=present_text_or_none(settings.get("reference_group"), "reference_group"),
                measurements=tuple(
                    require_text(item, "measurement")
                    for item in _sequence(settings.get("measurements"), "measurements")
                ),
                ciliation_edge_policy=cast(
                    CiliationEdgePolicy, settings.get("ciliation_edge_policy")
                ),
                # An absent key declares no matched replicates.
                replicates_matched=cast(bool, settings.get("replicates_matched", False)),
                # An absent key means first-appearance order.
                group_order=tuple(
                    require_text(item, "group_order entry")
                    for item in _sequence(settings.get("group_order", ()), "group_order")
                ),
            ),
            ciliascope_version=present_text_or_none(
                _required_key(mapping, "ciliascope_version"), "ciliascope_version"
            ),
            schema_version=cast(str, schema),
        )


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence")
    return value


def _required_key(mapping: Mapping[str, object], key: str) -> object:
    if key not in mapping:
        raise ValueError(f"analysis project is missing {key!r}")
    return mapping[key]


def _parse_run(value: object) -> ProjectRun:
    row = require_mapping(value, "run")
    return ProjectRun(
        require_text(row.get("run_id"), "run_id"),
        Path(require_text(row.get("path"), "path")),
        require_text(row.get("timestamp_utc"), "timestamp_utc"),
        present_text_or_none(row.get("tool_version"), "tool_version"),
        present_text_or_none(row.get("experiment_id"), "experiment_id"),
    )


def _parse_image(value: object) -> ProjectImage:
    row = require_mapping(value, "image")
    metadata = require_mapping(row.get("metadata"), "metadata")
    include = row.get("include")
    if not isinstance(include, bool):
        raise ValueError(f"include must be true or false, got {include!r}")
    return ProjectImage(
        require_text(row.get("run_id"), "run_id"),
        require_text(row.get("sample_id"), "sample_id"),
        include,
        present_text_or_none(row.get("group"), "group"),
        present_text_or_none(row.get("replicate"), "replicate"),
        {
            require_text(key, "metadata key"): require_text(item, f"metadata.{key}")
            for key, item in metadata.items()
        },
    )


def _from_folder(run: RunFolder) -> ProjectRun:
    return ProjectRun(
        run.run_id,
        run.path.resolve(),
        run.timestamp_utc,
        run.tool_version,
        None if run.experiment is None else run.experiment.experiment_id,
    )


def new_project(name: str, runs: Sequence[RunFolder]) -> AnalysisProject:
    """Include all images unassigned. Require a nonblank name and distinct run IDs."""
    project = AnalysisProject(require_text(name, "name"), (), ())
    for run in runs:
        project = add_run(project, run)
    return project


def add_run(project: AnalysisProject, run: RunFolder) -> AnalysisProject:
    """Include every image unassigned and reject duplicate run IDs."""
    if any(item.run_id == run.run_id for item in project.runs):
        raise ValueError(f"run_id already present: {run.run_id}")
    return replace(
        project,
        runs=(*project.runs, _from_folder(run)),
        images=(
            *project.images,
            *(ProjectImage(run.run_id, image.sample_id) for image in run.images),
        ),
    )


def remove_run(project: AnalysisProject, run_id: str) -> AnalysisProject:
    """Omit a run and its images without touching the run folder. Ignore absent IDs."""
    return replace(
        project,
        runs=tuple(run for run in project.runs if run.run_id != run_id),
        images=tuple(image for image in project.images if image.run_id != run_id),
    )


def assign(
    project: AnalysisProject,
    keys: Sequence[ImageKey],
    *,
    include: object = _UNSPECIFIED,
    group: object = _UNSPECIFIED,
    replicate: object = _UNSPECIFIED,
    metadata: Mapping[str, str] | None = None,
) -> AnalysisProject:
    """Update images by (run_id, sample_id). An unknown key cancels the whole change.

    Omitted fields stay unchanged. Empty strings or None clear a group or
    replicate. Metadata entries merge by column, with empty strings removing
    individual values. A new group follows the last group its images occupied
    in the saved order.
    """
    selected = set(keys)
    for key in selected:
        project.image(key)
    images = []
    for image in project.images:
        if (image.run_id, image.sample_id) not in selected:
            images.append(image)
        else:
            images.append(
                replace(
                    image,
                    include=image.include if include is _UNSPECIFIED else cast(bool, include),
                    group=image.group
                    if group is _UNSPECIFIED
                    else (None if group == "" else cast(str | None, group)),
                    replicate=image.replicate
                    if replicate is _UNSPECIFIED
                    else (None if replicate == "" else cast(str | None, replicate)),
                    metadata=image.metadata
                    if metadata is None
                    else {
                        key: value
                        for key, value in {**image.metadata, **metadata}.items()
                        if value != ""
                    },
                )
            )
    assigned = replace(project, images=tuple(images))
    if group is _UNSPECIFIED or not project.settings.group_order:
        return assigned
    return replace(
        assigned,
        settings=replace(
            project.settings,
            group_order=_order_after_regrouping(
                project.settings.group_order,
                cast(str | None, None if group == "" else group),
                {project.image(key).group for key in selected},
            ),
        ),
    )


def swap_groups(project: AnalysisProject, first: str, second: str) -> tuple[str, ...]:
    """Exchange two groups in the saved order, preserving excluded groups' places.

    Append unlisted visible groups before the swap. Both names must then exist.
    """

    order = list(project.settings.group_order)
    order.extend(group for group in project.groups() if group not in order)
    a, b = order.index(first), order.index(second)
    order[a], order[b] = order[b], order[a]
    return tuple(order)


def _order_after_regrouping(
    order: tuple[str, ...], group: str | None, previous: set[str | None]
) -> tuple[str, ...]:
    """Keep a group's place when renaming its images one at a time."""

    if group is None or group in order:
        return order
    places = [order.index(name) for name in previous if name in order]
    if not places:
        return order
    after = max(places) + 1
    return (*order[:after], group, *order[after:])


def add_metadata_column(project: AnalysisProject, key: str) -> AnalysisProject:
    """Append a nonblank metadata column unless it already exists."""
    key = require_text(key, "metadata column")
    return (
        project
        if key in project.metadata_columns
        else replace(project, metadata_columns=(*project.metadata_columns, key))
    )


def relocate_run(project: AnalysisProject, run_id: str, new_folder: RunFolder) -> AnalysisProject:
    """Move a run reference without losing assignments. The run ID must match."""
    if new_folder.run_id != run_id:
        raise ValueError(f"that folder holds run {new_folder.run_id}, not run {run_id}")
    if not any(run.run_id == run_id for run in project.runs):
        raise KeyError(run_id)
    return replace(
        project,
        runs=tuple(
            _from_folder(new_folder) if run.run_id == run_id else run for run in project.runs
        ),
    )


class ComparisonNotSavedByThisVersion(ValueError):
    """A saved comparison in a form this version does not write: an unknown key or another schema version."""


def read_project(path: str | Path) -> AnalysisProject:
    """Read a UTF-8 comparison YAML file without opening its measurement folders.

    Only the current schema is accepted. Use null for absent values and a
    boolean for image inclusion. An omitted pairing choice means independent
    replicates and an omitted group order means first appearance. Invalid YAML
    or incompatible project fields raise InputRefusal.
    """
    # Each refusal names the file by its name, not its whole path, and the
    # field that stops it from opening; the error behind it stays its cause.
    name = Path(path).name
    try:
        payload = read_yaml(path)
    except yaml.YAMLError as err:
        # The parser's own report runs to several lines; the line to look
        # at is what the person needs, and the report stays the cause.
        mark = getattr(err, "problem_mark", None)
        where = "" if mark is None else f" (see line {mark.line + 1})"
        raise InputRefusal(f"{name} is not valid YAML{where}.") from err
    try:
        return AnalysisProject.from_dict(payload)
    except ComparisonNotSavedByThisVersion as err:
        # Another program or schema version saved it; the person chooses
        # its runs again rather than editing the file.
        raise InputRefusal(
            f"{name} was not saved by this version of CiliaSCOPE, which does not open it "
            f"({err}); set the comparison up again in Compare."
        ) from err
    except InputRefusal:
        # Already a whole sentence for the person; a second one around it
        # would bury it.
        raise
    except (ValueError, TypeError) as err:
        # A field with a value the comparison does not take, or one of the
        # wrong kind (a number where a name belongs, say), is a file that
        # cannot be opened, reported as such rather than raised as a
        # programming error. The reader's own refusal names the field.
        raise InputRefusal(f"{name} is not a saved comparison CiliaSCOPE can open ({err}).") from err


def write_project(project: AnalysisProject, path: str | Path) -> None:
    """Write the YAML atomically, creating parent directories and leaving runs intact."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(target, project.to_dict())
