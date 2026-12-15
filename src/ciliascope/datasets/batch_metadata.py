"""Batch metadata coverage for grouped splits.

The default axes are ``microscope``, ``protocol`` and ``cell_line``.
Additional fields are read from each entry’s ``extra`` mapping.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ciliascope.contracts.sample_catalog import (
    DatasetEntry,
    DatasetManifest,
)
from ciliascope.contracts.training_datasets import (
    SampleMetadataCatalog,
    SampleMetadataEntry,
)

_DEFAULT_GROUPED_FIELDS: tuple[str, ...] = ("microscope", "protocol", "cell_line")


def generate_metadata_template(sample_ids: Iterable[str]) -> SampleMetadataCatalog:
    """Create an unpopulated ``SampleMetadataCatalog`` with string-coerced ids in input
    order. Raises ``ValueError`` if empty.
    """
    ids = [str(sample_id) for sample_id in sample_ids]
    if not ids:
        raise ValueError("no sample_ids provided for metadata template")
    entries = [SampleMetadataEntry(sample_id=sample_id) for sample_id in ids]
    return SampleMetadataCatalog(entries=entries)


@dataclass(frozen=True)
class CoverageReport:
    """Which samples of a manifest carry each metadata field.

    Attributes
    ----------
    sample_count : int
        Number of samples.
    populated : Mapping[str, frozenset[str]]
        Names with nonblank values by field.
    missing : Mapping[str, frozenset[str]]
        Names missing each field.
    blocked_strategies : Mapping[str, tuple[str, ...]]
        Names blocking each leave-one-group-out split.
    orphan_metadata_rows : tuple[str, ...]
        Sorted catalog ids absent from the manifest.
    labels : Mapping[str, str]
        Manifest names mapped to sample ids by
        :meth:`~ciliascope.contracts.sample_catalog.DatasetManifest.sample_labels`.
    """

    sample_count: int
    populated: Mapping[str, frozenset[str]]
    missing: Mapping[str, frozenset[str]]
    blocked_strategies: Mapping[str, tuple[str, ...]]
    orphan_metadata_rows: tuple[str, ...] = ()
    labels: Mapping[str, str] = field(default_factory=dict)

    def labelled(self, names: Iterable[str]) -> list[str]:
        """Resolve manifest sample names through ``self.labels`` into a sorted list,
        keeping unmapped names as-is.
        """

        return sorted(self.labels.get(name, name) for name in names)

    def to_dict(self) -> dict[str, object]:
        """Return plain-data coverage counts, missing and blocking sample labels, and
        orphan catalog ids.
        """

        return {
            "samples": self.sample_count,
            "fields": {
                field_name: {
                    "populated": len(self.populated[field_name]),
                    "missing": self.labelled(self.missing[field_name]),
                }
                for field_name in self.populated
            },
            "blocked_strategies": {
                strategy: self.labelled(blockers) for strategy, blockers in self.blocked_strategies.items()
            },
            "orphan_metadata_rows": list(self.orphan_metadata_rows),
        }

    def format_text(self) -> str:
        """Format field coverage, blocked leave-one-group-out strategies, and orphan
        catalog ids as multiline text.
        """
        sample_word = "sample" if self.sample_count == 1 else "samples"
        lines = [f"Batch metadata coverage ({self.sample_count} {sample_word}):"]
        width = max(len(name) for name in self.populated) + 2
        for field_name in self.populated:
            populated = self.populated[field_name]
            missing = self.missing[field_name]
            label = (
                f"  {field_name:<{width}}: "
                f"{len(populated)}/{self.sample_count} populated"
            )
            if missing:
                label += f"; missing: {', '.join(self.labelled(missing))}"
            lines.append(label)
        if self.blocked_strategies:
            lines.append("Blocked grouped-split strategies:")
            for strategy, blockers in self.blocked_strategies.items():
                lines.append(f"  {strategy} blocked by: {', '.join(self.labelled(blockers))}")
        if self.orphan_metadata_rows:
            lines.append(
                "Orphan metadata rows (in catalog, absent from manifest): "
                + ", ".join(self.orphan_metadata_rows)
            )
        return "\n".join(lines)


def _entry_field_value(entry: DatasetEntry, field_name: str) -> str | None:
    if field_name in _DEFAULT_GROUPED_FIELDS:
        value = getattr(entry, field_name, None)
    else:
        value = entry.extra.get(field_name)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def coverage_report(
    catalog: SampleMetadataCatalog | None,
    manifest: DatasetManifest,
    *,
    grouped_fields: Sequence[str] = _DEFAULT_GROUPED_FIELDS,
) -> CoverageReport:
    """Report metadata coverage across default axes (``microscope``, ``protocol``,
    ``cell_line``) plus ``grouped_fields``.

    Uses ``catalog`` only to find orphan rows absent from ``manifest``. In a nonempty
    dataset, a leave-one-group-out strategy is blocked by missing/blank values or
    fewer than two distinct values.
    """
    report_fields = tuple(dict.fromkeys((*_DEFAULT_GROUPED_FIELDS, *grouped_fields)))
    sample_names = manifest.sample_names()

    populated: dict[str, frozenset[str]] = {}
    missing: dict[str, frozenset[str]] = {}
    for field_name in report_fields:
        has = {
            manifest.sample_name(entry)
            for entry in manifest.entries
            if _entry_field_value(entry, field_name) is not None
        }
        populated[field_name] = frozenset(has)
        missing[field_name] = frozenset(set(sample_names) - has)

    blocked_strategies: dict[str, tuple[str, ...]] = {}
    for field_name in grouped_fields:
        distinct_values = {
            _entry_field_value(entry, field_name)
            for entry in manifest.entries
            if _entry_field_value(entry, field_name) is not None
        }
        # Report the missing samples first, then check for a single group.
        if missing[field_name]:
            blocked_strategies[f"leave-one-{field_name}-out"] = tuple(
                sorted(missing[field_name])
            )
        elif len(distinct_values) < 2 and sample_names:
            blocked_strategies[f"leave-one-{field_name}-out"] = tuple(sorted(sample_names))

    orphan_rows: tuple[str, ...] = ()
    if catalog is not None:
        manifest_ids = {entry.sample_id for entry in manifest.entries}
        orphans = [
            entry.sample_id for entry in catalog.entries if entry.sample_id not in manifest_ids
        ]
        orphan_rows = tuple(sorted(orphans))

    return CoverageReport(
        sample_count=len(sample_names),
        populated=populated,
        missing=missing,
        blocked_strategies=blocked_strategies,
        orphan_metadata_rows=orphan_rows,
        labels=manifest.sample_labels(),
    )
