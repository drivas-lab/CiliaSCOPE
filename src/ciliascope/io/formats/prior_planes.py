"""Per-sample Zarr prior-plane stores (``{prior_dir}/{sample_id}.zarr``, array
``prior``, attribute ``prior_provenance``) and their input-plane specification shared
across dataset export, scoring, and prior materialization.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

from ciliascope.contracts.validators import require_sha256
from ciliascope.hashing import hash_sample_array

# Array name inside a per-sample prior store.
PRIOR_ARRAY = "prior"

# The prior store's provenance stamp attribute.
_PRIOR_PROVENANCE_ATTR = "prior_provenance"

# The three prior sources. Predicted priors come from an out-of-fold nucleus
# model and carry that model's checkpoint identity; oracle and placebo priors
# are not model outputs and carry no producing checkpoint.
PRIOR_SOURCE_PREDICTED = "predicted"
PRIOR_SOURCE_ORACLE = "oracle"
PRIOR_SOURCE_PLACEBO = "placebo"


@dataclass(frozen=True)
class DerivedInputPlane:
    """Derived input plane appended after package channels, backed by
    ``{prior_dir}/{sample_id}.zarr`` (array ``prior``) under a registered
    ``derived``-category ``marker_id``.

    ``expected_source`` (``predicted``, ``oracle``, ``placebo``) and
    ``expected_representation`` (``binary``, ``distance``) are ignored by export and
    checked by the scoring adapter against on-disk provenance stamps when set.
    """

    marker_id: str
    prior_dir: Path
    expected_source: str | None = None
    expected_representation: str | None = None


@dataclass(frozen=True)
class PriorProvenance:
    """A predicted prior requires a producing checkpoint and may include its lowercase
    SHA-256 digest. Oracle and placebo planes carry no checkpoint. A placebo has no
    representation.
    """

    source: str
    representation: str | None = None
    producing_checkpoint: str | None = None
    producing_checkpoint_sha256: str | None = None

    def __post_init__(self) -> None:
        # A predicted prior is a model output and must name the model; the
        # oracle and placebo are not and must not claim one. Either way round,
        # a stamp that disagrees with its source would bind a scored prediction
        # to a checkpoint that did not produce its prior, or hide one that did.
        if self.source == PRIOR_SOURCE_PREDICTED:
            if self.producing_checkpoint is None:
                raise ValueError(
                    "a predicted prior's provenance must name the nucleus "
                    "checkpoint that produced it"
                )
        elif self.producing_checkpoint is not None:
            raise ValueError(
                f"a {self.source!r} prior is not a model output and cannot "
                "claim a producing_checkpoint"
            )
        if self.producing_checkpoint_sha256 is not None:
            if self.producing_checkpoint is None:
                raise ValueError(
                    "a prior provenance cannot carry a producing_checkpoint_sha256 "
                    "without the producing_checkpoint it digests"
                )
            require_sha256(
                self.producing_checkpoint_sha256, "producing_checkpoint_sha256"
            )

    def to_stamp(self) -> dict[str, str]:
        """Serialize to the store stamp, omitting fields that do not apply."""
        stamp = {"source": self.source}
        if self.representation is not None:
            stamp["representation"] = self.representation
        if self.producing_checkpoint is not None:
            stamp["producing_checkpoint"] = self.producing_checkpoint
        if self.producing_checkpoint_sha256 is not None:
            stamp["producing_checkpoint_sha256"] = self.producing_checkpoint_sha256
        return stamp

    @classmethod
    def from_stamp(cls, stamp: Mapping[str, object]) -> "PriorProvenance":
        source = stamp.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError(f"prior provenance stamp has no source: {dict(stamp)!r}")
        representation = stamp.get("representation")
        producing_checkpoint = stamp.get("producing_checkpoint")
        producing_checkpoint_sha256 = stamp.get("producing_checkpoint_sha256")
        return cls(
            source=source,
            representation=(
                str(representation) if representation is not None else None
            ),
            producing_checkpoint=(
                str(producing_checkpoint)
                if producing_checkpoint is not None
                else None
            ),
            producing_checkpoint_sha256=(
                str(producing_checkpoint_sha256)
                if producing_checkpoint_sha256 is not None
                else None
            ),
        )


class PriorPlaneConflict(ValueError):
    """A sample's prior plane already exists with content other than what would be written."""


def prior_plane_sha256(prior: np.ndarray, provenance: PriorProvenance | None) -> str:
    """Hash raster dtype, shape and C-order bytes with prior source, representation and
    checkpoint digest. Omit the checkpoint path. Unstamped planes hash distinctly.
    """
    digest = hashlib.sha256()
    digest.update(b"ciliascope-prior-plane-v2\0")
    digest.update(hash_sample_array(np.asarray(prior)).encode("ascii"))
    if provenance is None:
        digest.update(b"\0unstamped")
    else:
        for value in (
            provenance.source,
            provenance.representation,
            provenance.producing_checkpoint_sha256,
        ):
            digest.update(b"\0" + (b"-" if value is None else b"=" + value.encode("utf-8")))
    return digest.hexdigest()


def stored_prior_plane_sha256(store_path: Path) -> str:
    """:func:`prior_plane_sha256` of the plane a per-sample store holds."""
    group = zarr.open_group(str(Path(store_path)), mode="r")
    stamp = group.attrs.get(_PRIOR_PROVENANCE_ATTR)
    provenance = PriorProvenance.from_stamp(stamp) if isinstance(stamp, Mapping) else None
    return prior_plane_sha256(np.asarray(group[PRIOR_ARRAY]), provenance)


def prior_dir_sha256(prior_dir: Path) -> str:
    """Compute a location-independent hex SHA-256 over all ``{sample_id}.zarr`` stores
    in ``prior_dir`` in sorted order. Raises ``FileNotFoundError`` if none exist.
    """
    stores = sorted(Path(prior_dir).glob("*.zarr"))
    if not stores:
        raise FileNotFoundError(f"no '{{sample_id}}.zarr' prior store in {prior_dir}")
    digest = hashlib.sha256()
    digest.update(b"ciliascope-prior-dir-v1\0")
    for store in stores:
        digest.update(f"{store.name[: -len('.zarr')]}={stored_prior_plane_sha256(store)}\n".encode("utf-8"))
    return digest.hexdigest()


def write_prior_plane(
    out_path: Path, prior: np.ndarray, provenance: PriorProvenance | None
) -> None:
    """Write ``prior`` and optional ``provenance`` to ``out_path`` via a ``.partial``
    sibling renamed into place, keeping an existing store untouched if its
    :func:`prior_plane_sha256` matches.

    Raises :exc:`PriorPlaneConflict` without overwriting if ``out_path`` already
    exists with unreadable content or a different digest.
    """
    out_path = Path(out_path)
    sample_id = out_path.name[: -len(".zarr")] if out_path.name.endswith(".zarr") else out_path.name
    if out_path.exists():
        try:
            existing = stored_prior_plane_sha256(out_path)
        except Exception as error:
            raise PriorPlaneConflict(
                f"the prior plane for sample {sample_id!r} at {out_path} exists but "
                f"cannot be read as a prior plane ({type(error).__name__}: {error}); it "
                "is not overwritten"
            ) from error
        if existing != prior_plane_sha256(prior, provenance):
            raise PriorPlaneConflict(
                f"the prior plane for sample {sample_id!r} at {out_path} already exists "
                "with content other than what this materialization computes; it is not "
                "overwritten, since a model may have trained on it. Move it aside to "
                "build the prior again, and retrain whatever trained on it."
            )
        return
    partial = out_path.with_name(f"{out_path.name}.partial")
    if partial.exists():
        # Left by a write that did not finish; it was never renamed into place,
        # so nothing read it.
        shutil.rmtree(partial)
    out_group = zarr.open_group(str(partial), mode="w")
    out_group.create_array(PRIOR_ARRAY, data=prior)
    if provenance is not None:
        out_group.attrs[_PRIOR_PROVENANCE_ATTR] = provenance.to_stamp()
    partial.rename(out_path)


def load_prior_provenance(prior_path: Path) -> PriorProvenance:
    """Read and validate the ``prior_provenance`` stamp from ``prior_path``, raising
    ``ValueError`` if absent or invalid.
    """
    group = zarr.open_group(str(Path(prior_path)), mode="r")
    stamp = group.attrs.get(_PRIOR_PROVENANCE_ATTR)
    if not isinstance(stamp, Mapping):
        raise ValueError(
            f"prior store {prior_path} has no provenance stamp; a materialized "
            "prior must record what produced it so a scored prior can be bound "
            "to what trained the model"
        )
    return PriorProvenance.from_stamp(stamp)


def load_prior_raster(prior_path: Path) -> np.ndarray:
    """Read array ``prior`` from ``prior_path`` as a ``float32`` NumPy array."""
    group = zarr.open_group(str(Path(prior_path)), mode="r")
    return np.asarray(group[PRIOR_ARRAY], dtype=np.float32)
