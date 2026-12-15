"""Neutral sample-package catalogue schema.

A ``DatasetManifest`` is a catalogue of sample packages. It is a general
set-of-packages contract read by training and analysis alike, so it lives here
rather than in the training-named dataset module. A ``DatasetEntry`` is built
from a ``SamplePackage``, so this module depends on the per-sample package
schema.

A manifest says how it names its samples (``named_by``), and every split,
lookup and nnU-Net case that reads it uses that name:

* ``"image_key"``: by the key of each package's image
  (:mod:`ciliascope.io.package.image_key`). Packages received from several
  labs may share a sample id (two labs' ``Pos001``) while holding different
  images, so a manifest built from received or registered packages names its
  samples this way. The sample id stays on each entry as the label a person
  reads. No two entries may hold the same image.
* ``"sample_id"``: by sample id, which must then be unique. The frozen lab
  corpus guarantees unique sample ids, and its manifests are named this way.

Code that identifies samples by sample id (the decision runs, nucleus
training, benchmarking, cohort analysis) calls
:meth:`DatasetManifest.require_unique_sample_ids` where it takes a manifest,
and looks entries up with :meth:`DatasetManifest.entry_for_sample_id`, so a
sample id that two images share is refused there and never taken for one
sample.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, TYPE_CHECKING

from .serde import (
    ContractMixin,
    fingerprint_payload,
    parse_path,
    stringify_path,
)
from .serde import (
    resolve_path as _resolve_path,
)
from .serde import (
    serialize_path as _serialize_path,
)
from .validators import (
    ALLOWED_PIXEL_SIZE_SOURCES,
    normalize_extra,
    validate_pixel_size_cross_check_fields,
    validated_pixel_size_cross_check_stated_values,
    validated_pixel_size_stated_by_channel,
    optional_provenance_text,
    provenance_text,
    require_non_empty_text,
    require_positive_float,
    require_sha256,
)
from .provenance import PixelSizeSource
from .sample_package import DerivedMetadataEntry, SamplePackage

if TYPE_CHECKING:
    from .training_datasets import SampleMetadataEntry


@dataclass(frozen=True)
class DatasetEntry:
    """Reference to one sample package inside a dataset manifest."""

    sample_id: str
    package_dir: Path
    manifest_path: Path
    payload_path: Path
    payload_fingerprint: str
    pixel_size_um: float
    pixel_size_um_source: PixelSizeSource
    annotator: str | None
    slide_id: str | None
    mask_schema: str
    microscope: str | None = None
    protocol: str | None = None
    cell_line: str | None = None
    extra: Mapping[str, str] = field(default_factory=dict)
    sample_fingerprint: str | None = None
    # Mirrors the SamplePackage cross-source provenance fields so a
    # dataset manifest preserves the cross-check evidence across the
    # manifest roundtrip. Empty tuple / None are the single-source
    # defaults; the validator enforces the same invariants as on
    # SamplePackage.
    pixel_size_um_cross_checked_sources: tuple[PixelSizeSource, ...] = ()
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] = field(
        default_factory=dict
    )
    # What each channel file of the package's image states, by the channel's
    # position (SamplePackage.pixel_size_um_stated_by_channel); empty when
    # the channel files state one pixel size.
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] = field(
        default_factory=dict
    )
    # The key of the package's image (see ciliascope.io.package.image_key).
    # Required by a manifest that names its samples by image key; a manifest
    # named by sample id may leave it out.
    image_key: str | None = None
    # The lab that sent the package (``SamplePackage.source_lab``), so a split
    # can hold out every image of one lab; ``None`` when the package names none.
    source_lab: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "package_dir", Path(self.package_dir))
        object.__setattr__(self, "manifest_path", Path(self.manifest_path))
        object.__setattr__(self, "payload_path", Path(self.payload_path))
        require_non_empty_text(self.sample_id, "sample_id")
        object.__setattr__(
            self,
            "annotator",
            optional_provenance_text(self.annotator, "annotator"),
        )
        object.__setattr__(
            self,
            "slide_id",
            optional_provenance_text(self.slide_id, "slide_id"),
        )
        require_positive_float(self.pixel_size_um, "pixel_size_um")
        if self.pixel_size_um_source not in ALLOWED_PIXEL_SIZE_SOURCES:
            raise ValueError(
                "pixel_size_um_source must be one of "
                f"{sorted(ALLOWED_PIXEL_SIZE_SOURCES)}, "
                f"got {self.pixel_size_um_source!r}"
            )
        validate_pixel_size_cross_check_fields(
            self.pixel_size_um_source,
            self.pixel_size_um_cross_checked_sources,
            self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px,
        )
        object.__setattr__(
            self,
            "pixel_size_um_cross_checked_sources",
            tuple(str(source) for source in self.pixel_size_um_cross_checked_sources),
        )
        object.__setattr__(
            self,
            "pixel_size_um_cross_checked_stated_um_per_px",
            validated_pixel_size_cross_check_stated_values(
                self.pixel_size_um_cross_checked_sources,
                self.pixel_size_um_cross_checked_stated_um_per_px,
            ),
        )
        object.__setattr__(
            self,
            "pixel_size_um_stated_by_channel",
            validated_pixel_size_stated_by_channel(self.pixel_size_um_stated_by_channel),
        )
        require_non_empty_text(self.mask_schema, "mask_schema")
        from ciliascope.contracts.mask_schemas import get_mask_schema

        try:
            get_mask_schema(self.mask_schema)
        except KeyError as err:
            raise ValueError(
                f"mask_schema must be a registered schema id, got {self.mask_schema!r}"
            ) from err
        require_sha256(self.payload_fingerprint, "payload_fingerprint")
        if self.sample_fingerprint is not None:
            require_sha256(self.sample_fingerprint, "sample_fingerprint")
        if self.image_key is not None:
            require_sha256(self.image_key, "image_key")
        object.__setattr__(
            self, "microscope", optional_provenance_text(self.microscope, "microscope")
        )
        object.__setattr__(self, "protocol", optional_provenance_text(self.protocol, "protocol"))
        object.__setattr__(self, "cell_line", optional_provenance_text(self.cell_line, "cell_line"))
        if self.source_lab is not None:
            object.__setattr__(self, "source_lab", provenance_text(self.source_lab, "source_lab"))
        object.__setattr__(self, "extra", dict(normalize_extra(self.extra)))

    def to_dict(self, *, relative_to: str | Path | None = None) -> dict[str, object]:
        relative_root = None if relative_to is None else Path(relative_to)
        payload: dict[str, object] = {
            "sample_id": self.sample_id,
            "package_dir": _serialize_path(self.package_dir, relative_root),
            "manifest_path": _serialize_path(self.manifest_path, relative_root),
            "payload_path": _serialize_path(self.payload_path, relative_root),
            "payload_fingerprint": self.payload_fingerprint,
            "pixel_size_um": float(self.pixel_size_um),
            "pixel_size_um_source": self.pixel_size_um_source,
            "annotator": self.annotator,
            "slide_id": self.slide_id,
            "mask_schema": self.mask_schema,
        }
        if self.microscope is not None:
            payload["microscope"] = self.microscope
        if self.protocol is not None:
            payload["protocol"] = self.protocol
        if self.cell_line is not None:
            payload["cell_line"] = self.cell_line
        if self.extra:
            payload["extra"] = {key: self.extra[key] for key in sorted(self.extra)}
        if self.sample_fingerprint is not None:
            payload["sample_fingerprint"] = self.sample_fingerprint
        if self.image_key is not None:
            payload["image_key"] = self.image_key
        if self.source_lab is not None:
            payload["source_lab"] = self.source_lab
        if self.pixel_size_um_cross_checked_sources:
            payload["pixel_size_um_cross_checked_sources"] = list(
                self.pixel_size_um_cross_checked_sources
            )
        if self.pixel_size_um_cross_checked_stated_um_per_px:
            payload["pixel_size_um_cross_checked_stated_um_per_px"] = dict(
                self.pixel_size_um_cross_checked_stated_um_per_px
            )
        if self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px is not None:
            payload["pixel_size_um_cross_check_drift_warning_absolute_um_per_px"] = float(
                self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
            )
        if self.pixel_size_um_stated_by_channel:
            payload["pixel_size_um_stated_by_channel"] = {
                int(channel): dict(stated)
                for channel, stated in self.pixel_size_um_stated_by_channel.items()
            }
        return payload

    def fingerprint_dict(self) -> dict[str, object]:
        payload = self._fingerprint_fields()
        # Added only when present, so an entry with no image key hashes as if
        # the field did not exist and fingerprints already recorded for such
        # entries stay valid.
        if self.image_key is not None:
            payload["image_key"] = self.image_key
        # Likewise the sending lab.
        if self.source_lab is not None:
            payload["source_lab"] = self.source_lab
        return payload

    def _fingerprint_fields(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "payload_fingerprint": self.payload_fingerprint,
            "sample_fingerprint": self.sample_fingerprint,
            "pixel_size_um": float(self.pixel_size_um),
            "pixel_size_um_source": self.pixel_size_um_source,
            "annotator": self.annotator,
            "slide_id": self.slide_id,
            "mask_schema": self.mask_schema,
            "microscope": self.microscope,
            "protocol": self.protocol,
            "cell_line": self.cell_line,
            "extra": {key: self.extra[key] for key in sorted(self.extra)},
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, object],
        *,
        root_dir: str | Path | None = None,
    ) -> DatasetEntry:
        raw_cross_checked = payload.get("pixel_size_um_cross_checked_sources") or ()
        if not isinstance(raw_cross_checked, (list, tuple)):
            raise TypeError(
                "pixel_size_um_cross_checked_sources must be a list or "
                f"tuple, got {type(raw_cross_checked).__name__}"
            )
        cross_checked_sources = tuple(str(source) for source in raw_cross_checked)
        raw_drift_warning = payload.get(
            "pixel_size_um_cross_check_drift_warning_absolute_um_per_px"
        )
        if raw_drift_warning is None:
            drift_warning: float | None = None
        else:
            if isinstance(raw_drift_warning, bool) or not isinstance(
                raw_drift_warning, (int, float)
            ):
                raise TypeError(
                    "pixel_size_um_cross_check_drift_warning_absolute_um_per_px "
                    f"must be int, float, or absent, got {type(raw_drift_warning).__name__}"
                )
            drift_warning = float(raw_drift_warning)
        return cls(
            sample_id=str(payload["sample_id"]),
            package_dir=_resolve_path(str(payload["package_dir"]), root_dir),
            manifest_path=_resolve_path(str(payload["manifest_path"]), root_dir),
            payload_path=_resolve_path(str(payload["payload_path"]), root_dir),
            payload_fingerprint=str(payload["payload_fingerprint"]),
            pixel_size_um=float(payload["pixel_size_um"]),
            pixel_size_um_source=str(payload["pixel_size_um_source"]),
            annotator=optional_provenance_text(payload.get("annotator"), "annotator"),
            slide_id=optional_provenance_text(payload.get("slide_id"), "slide_id"),
            mask_schema=str(payload["mask_schema"]),
            microscope=optional_provenance_text(payload.get("microscope"), "microscope"),
            protocol=optional_provenance_text(payload.get("protocol"), "protocol"),
            cell_line=optional_provenance_text(payload.get("cell_line"), "cell_line"),
            extra=normalize_extra(payload.get("extra")),
            sample_fingerprint=(
                None
                if payload.get("sample_fingerprint") is None
                else str(payload["sample_fingerprint"])
            ),
            image_key=None if payload.get("image_key") is None else str(payload["image_key"]),
            source_lab=payload.get("source_lab"),
            pixel_size_um_cross_checked_sources=cross_checked_sources,
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=drift_warning,
            pixel_size_um_cross_checked_stated_um_per_px=(
                validated_pixel_size_cross_check_stated_values(
                    cross_checked_sources,
                    payload.get("pixel_size_um_cross_checked_stated_um_per_px"),
                )
            ),
            pixel_size_um_stated_by_channel=validated_pixel_size_stated_by_channel(
                payload.get("pixel_size_um_stated_by_channel")
            ),
        )

    @classmethod
    def from_sample_package(
        cls,
        package: SamplePackage,
        *,
        package_dir: str | Path,
        payload_fingerprint: str | None = None,
        metadata: SampleMetadataEntry | None = None,
        split_identity: Mapping[str, DerivedMetadataEntry] | None = None,
        image_key: str | None = None,
    ) -> DatasetEntry:
        """Build a dataset row from a sample package plus optional catalog row.

        ``microscope``, ``protocol``, ``cell_line`` and the extra cohort
        fields come only from the ``SampleMetadataCatalog`` row: the loader
        metadata a ``SamplePackage`` carries for them stays package-local.
        ``slide_id`` and ``annotator`` come from the package.

        A finalized package's ``derived_metadata`` block is the exception. A
        value a sample-id recipe derived (the physical-slide identity, or a
        filled experiment id) wins over the recorded field, so a
        leave-one-slide-out or experiment-grouped fold groups on the repaired
        identity rather than the raw slide-and-well name. The package's own
        ``slide_id`` is untouched; only this row carries the derived value.
        ``experiment_id`` rides the ``extra`` bag, where a catalog-supplied
        experiment id also travels, and the derived value wins there too.

        ``well_id`` rides ``extra`` only when a recipe merged a recorded
        slide-and-well name up to the physical slide, the well being the
        recorded value it superseded. A package with no finer identity gets no
        ``well_id`` rather than a copy of its slide posing as one, and a split
        that groups by well refuses such a row.

        ``split_identity`` replaces the package's own derived block, for a
        frozen corpus that keeps every package byte-exact and carries its
        corrections as a separate layer. ``sample_fingerprint`` is always the
        package as given, so it still names the bytes on disk.

        ``image_key`` is the key of the package's image, which the caller has
        from its own read of the image; a manifest named by image key requires
        it.
        """

        package_dir = Path(package_dir)
        derived = package.derived_metadata if split_identity is None else split_identity
        derived_slide_id = derived.get("slide_id")
        derived_experiment_id = derived.get("experiment_id")
        extra = dict(metadata.extra) if metadata is not None else {}
        if derived_experiment_id is not None:
            extra["experiment_id"] = derived_experiment_id.value
        if derived_slide_id is not None and derived_slide_id.kind == "superseded":
            extra["well_id"] = derived_slide_id.superseded_value
        return cls(
            sample_id=package.sample_id,
            package_dir=package_dir,
            manifest_path=package_dir / "sample.yaml",
            payload_path=package_dir / package.payload_path,
            payload_fingerprint=(
                package.payload_fingerprint if payload_fingerprint is None else payload_fingerprint
            ),
            pixel_size_um=package.pixel_size_um,
            pixel_size_um_source=package.pixel_size_um_source,
            annotator=package.annotator,
            slide_id=(derived_slide_id.value if derived_slide_id is not None else package.slide_id),
            mask_schema=package.mask_schema,
            microscope=None if metadata is None else metadata.microscope,
            protocol=None if metadata is None else metadata.protocol,
            cell_line=None if metadata is None else metadata.cell_line,
            extra=extra,
            sample_fingerprint=package.fingerprint(),
            image_key=image_key,
            source_lab=package.source_lab,
            pixel_size_um_cross_checked_sources=package.pixel_size_um_cross_checked_sources,
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                package.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
            ),
            pixel_size_um_cross_checked_stated_um_per_px=(
                package.pixel_size_um_cross_checked_stated_um_per_px
            ),
            pixel_size_um_stated_by_channel=package.pixel_size_um_stated_by_channel,
        )

    def with_payload_fingerprint(self, payload_fingerprint: str) -> DatasetEntry:
        return DatasetEntry(
            sample_id=self.sample_id,
            package_dir=self.package_dir,
            manifest_path=self.manifest_path,
            payload_path=self.payload_path,
            payload_fingerprint=payload_fingerprint,
            pixel_size_um=self.pixel_size_um,
            pixel_size_um_source=self.pixel_size_um_source,
            annotator=self.annotator,
            slide_id=self.slide_id,
            mask_schema=self.mask_schema,
            microscope=self.microscope,
            protocol=self.protocol,
            cell_line=self.cell_line,
            extra=dict(self.extra),
            sample_fingerprint=self.sample_fingerprint,
            image_key=self.image_key,
            source_lab=self.source_lab,
            pixel_size_um_cross_checked_sources=self.pixel_size_um_cross_checked_sources,
            pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
                self.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
            ),
            pixel_size_um_cross_checked_stated_um_per_px=dict(
                self.pixel_size_um_cross_checked_stated_um_per_px
            ),
            pixel_size_um_stated_by_channel=self.pixel_size_um_stated_by_channel,
        )


NAMED_BY_IMAGE_KEY = "image_key"
NAMED_BY_SAMPLE_ID = "sample_id"
SAMPLE_NAMINGS = (NAMED_BY_IMAGE_KEY, NAMED_BY_SAMPLE_ID)


class SampleNamingError(ValueError):
    """A manifest whose images share a sample id reached code that identifies samples by it."""


@dataclass(frozen=True)
class DatasetManifest(ContractMixin):
    """Manifest listing the sample packages that define a training dataset.

    ``named_by`` is how splits, lookups and exported cases name the samples
    (see the module docstring): by each entry's ``image_key`` or by its
    ``sample_id``. Either way the name is unique across the manifest.
    """

    PATHS_RELATIVE_TO_FILE: ClassVar[bool] = True

    dataset_id: str
    entries: list[DatasetEntry]
    named_by: str
    root_dir: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "entries",
            sorted(
                list(self.entries),
                key=lambda entry: (entry.sample_id, entry.image_key or ""),
            ),
        )
        object.__setattr__(self, "root_dir", None if self.root_dir is None else Path(self.root_dir))
        require_non_empty_text(self.dataset_id, "dataset_id")
        if self.named_by not in SAMPLE_NAMINGS:
            raise ValueError(
                f"named_by must be one of {list(SAMPLE_NAMINGS)}, got {self.named_by!r}"
            )
        if self.named_by == NAMED_BY_SAMPLE_ID:
            seen: set[str] = set()
            for entry in self.entries:
                if entry.sample_id in seen:
                    raise ValueError(f"duplicate sample_id in dataset manifest: {entry.sample_id}")
                seen.add(entry.sample_id)
            return
        holders: dict[str, DatasetEntry] = {}
        for entry in self.entries:
            if entry.image_key is None:
                raise ValueError(
                    f"dataset entry {entry.sample_id} ({entry.package_dir}) has no image_key, "
                    "and this manifest names its samples by image key"
                )
            earlier = holders.get(entry.image_key)
            if earlier is not None:
                raise ValueError(
                    f"sample {earlier.sample_id} ({earlier.package_dir}) and sample "
                    f"{entry.sample_id} ({entry.package_dir}) hold the same image, and a "
                    "dataset holds each image once"
                )
            holders[entry.image_key] = entry

    def sample_name(self, entry: DatasetEntry) -> str:
        """The name splits and exported cases give ``entry``: its image key or its sample id."""

        if self.named_by == NAMED_BY_IMAGE_KEY:
            assert entry.image_key is not None
            return entry.image_key
        return entry.sample_id

    def sample_names(self) -> tuple[str, ...]:
        """Every entry's name, in entry order."""

        return tuple(self.sample_name(entry) for entry in self.entries)

    def sample_labels(self) -> dict[str, str]:
        """How a message for a person names each entry, keyed by the entry's name.

        A person knows a sample by its sample id, and fills in metadata
        against it, so that is the label. Where two entries share a sample
        id, each label adds the start of the entry's image key so that it
        still names one image.
        """

        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry.sample_id] = counts.get(entry.sample_id, 0) + 1
        labels: dict[str, str] = {}
        for entry in self.entries:
            label = entry.sample_id
            if counts[entry.sample_id] > 1 and entry.image_key is not None:
                label = f"{entry.sample_id} (image {entry.image_key[:12]})"
            labels[self.sample_name(entry)] = label
        return labels

    def require_unique_sample_ids(self, reader: str) -> DatasetManifest:
        """Return the manifest when no two of its entries share a sample id; refuse otherwise.

        Called where code that identifies samples by sample id (``reader``
        says which) takes a manifest, so that two images sharing a sample id
        are refused there rather than read as one sample.
        """

        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry.sample_id] = counts.get(entry.sample_id, 0) + 1
        shared = sorted(sample_id for sample_id, count in counts.items() if count > 1)
        if shared:
            raise SampleNamingError(
                f"{reader} identifies samples by sample id, and in the dataset "
                f"{self.dataset_id} different images share the sample id(s) "
                f"{', '.join(shared)}"
            )
        return self

    def entry_for_sample_id(self, sample_id: str, *, reader: str) -> DatasetEntry:
        """The one entry with ``sample_id``, for code that identifies samples by sample id.

        Refused, as :meth:`require_unique_sample_ids` refuses, when two
        entries of the manifest share a sample id.
        """

        self.require_unique_sample_ids(reader)
        for entry in self.entries:
            if entry.sample_id == sample_id:
                return entry
        raise KeyError(sample_id)

    def to_dict(self, *, relative_to: str | Path | None = None) -> dict[str, object]:
        relative_root = None if relative_to is None else Path(relative_to)
        return {
            "dataset_id": self.dataset_id,
            "named_by": self.named_by,
            "entries": [entry.to_dict(relative_to=relative_root) for entry in self.entries],
        }

    def fingerprint(self) -> str:
        payload: dict[str, object] = {
            "dataset_id": self.dataset_id,
            "entries": [entry.fingerprint_dict() for entry in self.entries],
        }
        # Added only for a manifest named by image key, so a manifest named by
        # sample id hashes as if the field did not exist and fingerprints
        # already recorded for such manifests stay valid.
        if self.named_by != NAMED_BY_SAMPLE_ID:
            payload["named_by"] = self.named_by
        return fingerprint_payload(payload)

    def get_entry(self, name: str) -> DatasetEntry:
        """The entry this manifest names ``name``: an image key or a sample id, per ``named_by``."""

        for entry in self.entries:
            if self.sample_name(entry) == name:
                return entry
        raise KeyError(name)

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, object],
        *,
        root_dir: str | Path | None = None,
    ) -> DatasetManifest:
        if "named_by" not in payload:
            raise ValueError(
                "this dataset manifest does not say how it names its samples (named_by); "
                "it was written before manifests did, so build it again from its packages"
            )
        return cls(
            dataset_id=str(payload["dataset_id"]),
            entries=[
                DatasetEntry.from_dict(item, root_dir=root_dir) for item in list(payload["entries"])
            ],
            named_by=str(payload["named_by"]),
            root_dir=parse_path(stringify_path(root_dir)),
        )
