"""Registry of reviewable inference kinds in the napari annotation UI.

This is a deliberate cross-surface registration seam, which is why it lives
under ``shared/`` rather than inside any one feature surface. Any surface can
register an :class:`InferenceKind` and any surface can look one up by id; the
linking surface is the only registrant today, but the registry is generic by
design so a future surface can add its own reviewable kinds without taking a
dependency on ``surfaces/annotate/link``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Estimator:
    """One computation estimator for an inference kind."""

    estimator_id: str
    description: str
    compute: Callable[..., object]
    availability: Callable[..., bool]
    batch_compute: Callable[..., dict] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.estimator_id, str) or not self.estimator_id.strip():
            raise ValueError(
                f"estimator_id must be a non-empty string, got {self.estimator_id!r}"
            )
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(
                f"description must be a non-empty string, got {self.description!r}"
            )
        if self.batch_compute is not None and not callable(self.batch_compute):
            raise TypeError("batch_compute must be callable or None")

    def compute_batch(self, state: object, cilium_ids: Iterable[int]) -> dict:
        """Return the endpoint for each cilium id as ``{id: value}``.

        Estimators that declare a ``batch_compute`` recipe use it so a single
        mask scan serves every id; the result is identical to calling
        :attr:`compute` once per id. Estimators without a batch recipe fall
        back to that per-id loop, so every estimator works unchanged.
        """
        ids = [int(cilium_id) for cilium_id in cilium_ids]
        if self.batch_compute is not None:
            return self.batch_compute(state, ids)
        return {cid: self.compute(state, cilium_id=cid) for cid in ids}


@dataclass(frozen=True)
class InferenceKind:
    """One reviewable inference kind registered against the annotation UI."""

    kind_id: str
    provenance_schema: type
    estimators: tuple[Estimator, ...]
    layer_factory: Callable[..., object] | None = None
    correction_handler: Callable[..., object] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind_id, str) or not self.kind_id.strip():
            raise ValueError(
                f"kind_id must be a non-empty string, got {self.kind_id!r}"
            )
        if self.layer_factory is not None and not callable(self.layer_factory):
            raise TypeError("layer_factory must be callable or None")
        if self.correction_handler is not None and not callable(
            self.correction_handler
        ):
            raise TypeError("correction_handler must be callable or None")
        if not isinstance(self.estimators, tuple) or len(self.estimators) == 0:
            raise ValueError(
                f"estimators must be a non-empty tuple, got {self.estimators!r}"
            )
        seen: set[str] = set()
        for estimator in self.estimators:
            if estimator.estimator_id in seen:
                raise ValueError(
                    f"duplicate estimator_id {estimator.estimator_id!r} in "
                    f"inference kind {self.kind_id!r}"
                )
            seen.add(estimator.estimator_id)


_REGISTRY: dict[str, InferenceKind] = {}


def register_inference_kind(kind: InferenceKind) -> None:
    if kind.kind_id in _REGISTRY:
        raise ValueError(
            f"inference kind {kind.kind_id!r} is already registered"
        )
    _REGISTRY[kind.kind_id] = kind


def get_inference_kind(kind_id: str) -> InferenceKind:
    try:
        return _REGISTRY[kind_id]
    except KeyError as err:
        known = sorted(_REGISTRY)
        raise KeyError(
            f"unknown inference kind {kind_id!r}; registered kinds: {known}"
        ) from err


def list_inference_kinds() -> tuple[InferenceKind, ...]:
    return tuple(_REGISTRY.values())
