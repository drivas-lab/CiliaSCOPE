"""Per-cilium basal-body suggestion iterator.

Pure Python, no Qt. Wraps :func:`diagnose_basal_body_channel` in a
generator that polls a cancel event between cilia and reports
progress. The napari layer's ``BasalBodyWorker`` adapts this generator
to the Qt thread world; tests can iterate it directly without any UI
machinery.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from ciliascope.contracts.basal_body_recipes import BasalBodyRecipe
from ciliascope.contracts.sample_package import BasalBodyAnnotation
from ciliascope.hashing import hash_sample_array
from ciliascope.measurement import basal_body as basal_body_module

# Identity of the pericentrin starter-suggestion procedure. It is the first
# line of every run's provenance hash and the ``source_recipe_id`` recorded
# on each suggested record, so any change to the procedure's behavior must
# change this string.
BASAL_BODY_SUGGESTION_RECIPE_ID = "pericentrin-centroid-recipe-v2"

# The recipe has no default max distance or dilation radius. It has not been
# calibrated against a labeled pericentrin subset, so there is no measured
# typical value to fall back on, and every caller supplies both. Both values
# enter the provenance hash, so records produced at different settings stay
# distinguishable. The dilation radius is in pixels, so its physical reach
# scales with pixel size.


@dataclass(frozen=True)
class BasalBodyResult:
    """One per-cilium suggestion result.

    The caller decides whether a miss leaves the per-cilium annotation
    untouched or surfaces the gap.

    Attributes
    ----------
    cilium_id : int
        Instance id of the cilium in the cilium mask.
    row_px, col_px : float | None
        Suggested basal-body position in pixels; both ``None`` when the
        recipe could not suggest a candidate for this cilium.
    reason : str | None
        Diagnostic miss code from the recipe primitive
        (``no_pericentrin_signal``, ``no_local_pericentrin_signal``,
        ``outside_distance_cap``, etc.) when there is no candidate;
        ``None`` when a candidate point was returned.
    """

    cilium_id: int
    row_px: float | None
    col_px: float | None
    reason: str | None = None


@dataclass(frozen=True)
class BasalBodySuggestionChange:
    """One annotation-map mutation produced by applying suggestion results.

    Attributes
    ----------
    cilium_id : int
        Cilium whose basal-body record was added, replaced or removed.
    previous : BasalBodyAnnotation | None
        The record before the change; ``None`` when the change added a
        record where there was none.
    """

    cilium_id: int
    previous: BasalBodyAnnotation | None


@dataclass(frozen=True)
class BasalBodySuggestionApplication:
    """Annotation-map transition from applying basal-body suggestion results.

    Attributes
    ----------
    basal_body_annotations : dict[int, BasalBodyAnnotation]
        The annotation mapping after the results were applied, keyed by
        cilium id.
    changes : tuple[BasalBodySuggestionChange, ...]
        One entry per added, replaced or removed record, in result order.
    added, updated, removed : int
        Counts of predicted records written where none existed, predicted
        records replaced, and predicted records removed by a miss.
    no_pericentrin_signal : int
        Misses with the recipe miss code of the same name; each of the
        next seven fields likewise counts its own miss code.
    no_local_pericentrin_signal : int
    outside_distance_cap : int
    flat_local_pericentrin_signal : int
    no_thresholded_pericentrin : int
    no_nearby_pericentrin_component : int
    pericentrin_component_too_small : int
    pericentrin_component_too_large : int
    no_candidate : int
        Misses whose code is none of the above, including ``None``.
    """

    basal_body_annotations: dict[int, BasalBodyAnnotation]
    changes: tuple[BasalBodySuggestionChange, ...]
    added: int = 0
    updated: int = 0
    removed: int = 0
    no_pericentrin_signal: int = 0
    no_local_pericentrin_signal: int = 0
    outside_distance_cap: int = 0
    flat_local_pericentrin_signal: int = 0
    no_thresholded_pericentrin: int = 0
    no_nearby_pericentrin_component: int = 0
    pericentrin_component_too_small: int = 0
    pericentrin_component_too_large: int = 0
    no_candidate: int = 0


class _SuggestionApplicationBuilder:
    def __init__(
        self,
        basal_body_annotations: Mapping[int, BasalBodyAnnotation],
    ) -> None:
        self.annotations = {
            int(cilium_id): record
            for cilium_id, record in basal_body_annotations.items()
        }
        self.changes: list[BasalBodySuggestionChange] = []
        self.added = 0
        self.updated = 0
        self.removed = 0
        self.no_pericentrin_signal = 0
        self.no_local_pericentrin_signal = 0
        self.outside_distance_cap = 0
        self.flat_local_pericentrin_signal = 0
        self.no_thresholded_pericentrin = 0
        self.no_nearby_pericentrin_component = 0
        self.pericentrin_component_too_small = 0
        self.pericentrin_component_too_large = 0
        self.no_candidate = 0

    def count_miss(self, reason: str | None) -> None:
        if reason == "no_pericentrin_signal":
            self.no_pericentrin_signal += 1
        elif reason == "no_local_pericentrin_signal":
            self.no_local_pericentrin_signal += 1
        elif reason == "outside_distance_cap":
            self.outside_distance_cap += 1
        elif reason == "flat_local_pericentrin_signal":
            self.flat_local_pericentrin_signal += 1
        elif reason == "no_thresholded_pericentrin":
            self.no_thresholded_pericentrin += 1
        elif reason == "no_nearby_pericentrin_component":
            self.no_nearby_pericentrin_component += 1
        elif reason == "pericentrin_component_too_small":
            self.pericentrin_component_too_small += 1
        elif reason == "pericentrin_component_too_large":
            self.pericentrin_component_too_large += 1
        else:
            self.no_candidate += 1

    def build(self) -> BasalBodySuggestionApplication:
        return BasalBodySuggestionApplication(
            basal_body_annotations=dict(self.annotations),
            changes=tuple(self.changes),
            added=self.added,
            updated=self.updated,
            removed=self.removed,
            no_pericentrin_signal=self.no_pericentrin_signal,
            no_local_pericentrin_signal=self.no_local_pericentrin_signal,
            outside_distance_cap=self.outside_distance_cap,
            flat_local_pericentrin_signal=self.flat_local_pericentrin_signal,
            no_thresholded_pericentrin=self.no_thresholded_pericentrin,
            no_nearby_pericentrin_component=self.no_nearby_pericentrin_component,
            pericentrin_component_too_small=self.pericentrin_component_too_small,
            pericentrin_component_too_large=self.pericentrin_component_too_large,
            no_candidate=self.no_candidate,
        )


def apply_basal_body_suggestions(
    *,
    basal_body_annotations: Mapping[int, BasalBodyAnnotation],
    results: Iterable[BasalBodyResult],
    recipe_id: str,
) -> BasalBodySuggestionApplication:
    """Apply suggestion results to a basal-body annotation mapping.

    A record whose status is not ``"predicted"`` (a human record) is
    protected: it is neither mutated nor counted as a miss. A miss
    removes an older predicted suggestion for the same cilium; a hit
    writes a new predicted, persistent record tied to ``recipe_id``.

    Parameters
    ----------
    basal_body_annotations : Mapping[int, BasalBodyAnnotation]
        Current records keyed by cilium id; not mutated.
    results : Iterable[BasalBodyResult]
        Suggestion results, applied in order.
    recipe_id : str
        Recorded as ``source_recipe_id`` on every record written.

    Returns
    -------
    BasalBodySuggestionApplication
        The new mapping, the per-record changes, and hit and miss counts.
    """

    builder = _SuggestionApplicationBuilder(basal_body_annotations)
    for result in results:
        cilium_id = int(result.cilium_id)
        existing = builder.annotations.get(cilium_id)
        if existing is not None and existing.status != "predicted":
            continue
        if result.row_px is None:
            if existing is not None:
                builder.annotations.pop(cilium_id, None)
                builder.removed += 1
                builder.changes.append(
                    BasalBodySuggestionChange(
                        cilium_id=cilium_id,
                        previous=existing,
                    )
                )
            builder.count_miss(result.reason)
            continue
        record = BasalBodyAnnotation(
            cilium_id=cilium_id,
            status="predicted",
            row_px=float(result.row_px),
            col_px=float(result.col_px),
            scope="persistent",
            source_recipe_id=recipe_id,
        )
        builder.annotations[cilium_id] = record
        if existing is None:
            builder.added += 1
        else:
            builder.updated += 1
        builder.changes.append(
            BasalBodySuggestionChange(cilium_id=cilium_id, previous=existing)
        )
    return builder.build()


def iterate_basal_body_suggestions(
    *,
    cilium_ids: list[int],
    centrosome_channel: np.ndarray,
    cilium_mask: np.ndarray,
    max_distance_um: float,
    dilation_radius_px: int,
    pixel_size_um: float,
    recipe: BasalBodyRecipe,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Iterator[BasalBodyResult]:
    """Yield one :class:`BasalBodyResult` per cilium id.

    Parameters
    ----------
    cilium_ids : list[int]
        Cilia to suggest for, in yield order.
    centrosome_channel : np.ndarray
        Centrosome-marker image; same shape as ``cilium_mask``.
    cilium_mask : np.ndarray
        Cilium instance labels.
    max_distance_um : float
        Distance cap in micrometres between a candidate and the cilium's
        mask extremes.
    dilation_radius_px : int
        Radius in pixels of the disk dilation of the cilium footprint that
        bounds the searched neighbourhood.
    pixel_size_um : float
        Pixel size in micrometres.
    recipe : BasalBodyRecipe
        Per-marker thresholds forwarded into
        :func:`ciliascope.measurement.basal_body.diagnose_basal_body_channel`,
        the same thresholds :func:`basal_body_suggestion_input_hash`
        digests, so the cache key and the computation stay coupled.
    cancel_event : threading.Event | None
        Polled before each cilium's computation; when set, the iterator
        returns without yielding the next result.
    progress_callback : Callable[[int, int], None] | None
        Called with ``(completed, total)`` after each yielded result, so a
        UI can render progress without polling the iterator.

    Yields
    ------
    BasalBodyResult
        The candidate point, or ``None`` coordinates and the miss reason.

    Raises
    ------
    ValueError
        From the recipe primitive when the mask and channel shapes differ,
        or a pixel size, distance cap or dilation radius is not positive.
    TypeError
        From the recipe primitive when ``pixel_size_um`` or
        ``max_distance_um`` is not a real number.
    """

    total = len(cilium_ids)
    for index, cilium_id in enumerate(cilium_ids):
        if cancel_event is not None and cancel_event.is_set():
            return
        diagnostic = basal_body_module.diagnose_basal_body_channel(
            cilium_mask=cilium_mask,
            cilium_id=cilium_id,
            centrosome_channel=centrosome_channel,
            pixel_size_um=pixel_size_um,
            max_distance_um=max_distance_um,
            dilation_radius_px=dilation_radius_px,
            recipe=recipe,
        )
        if diagnostic.point is None:
            yield BasalBodyResult(
                cilium_id=int(cilium_id),
                row_px=None,
                col_px=None,
                reason=diagnostic.reason,
            )
        else:
            yield BasalBodyResult(
                cilium_id=int(cilium_id),
                row_px=float(diagnostic.point[0]),
                col_px=float(diagnostic.point[1]),
                reason=None,
            )
        if progress_callback is not None:
            progress_callback(index + 1, total)


def basal_body_suggestion_input_hash(
    *,
    recipe_id: str,
    recipe: BasalBodyRecipe,
    centrosome_channel: np.ndarray,
    cilium_mask: np.ndarray,
    pixel_size_um: float,
    max_distance_um: float,
    dilation_radius_px: int,
) -> str:
    """Return a digest identifying the inputs of one suggestion run.

    Parameters
    ----------
    recipe_id : str
        Procedure identity, hashed first (normally
        :data:`BASAL_BODY_SUGGESTION_RECIPE_ID`).
    recipe : BasalBodyRecipe
        Contributes its marker id and component-support thresholds.
    centrosome_channel, cilium_mask : np.ndarray
        Contribute their canonical array digests.
    pixel_size_um, max_distance_um : float
        Pixel size and distance cap in micrometres.
    dilation_radius_px : int
        Search radius in pixels.

    Returns
    -------
    str
        SHA-256 hex digest; two runs share it only when every input they
        read is the same.
    """
    digest = hashlib.sha256()
    digest.update(f"{recipe_id}\n".encode())
    digest.update(f"pixel_size_um={float(pixel_size_um)!r}\n".encode())
    digest.update(f"max_distance_um={float(max_distance_um)!r}\n".encode())
    digest.update(f"dilation_radius_px={int(dilation_radius_px)}\n".encode())
    digest.update(f"recipe_marker_id={recipe.marker_id}\n".encode())
    digest.update(
        "component_support_fraction="
        f"{float(recipe.component_support_fraction)!r}\n".encode()
    )
    digest.update(
        "component_min_support_px="
        f"{int(recipe.component_min_support_px)}\n".encode()
    )
    digest.update(
        "component_max_support_px="
        f"{int(recipe.component_max_support_px)}\n".encode()
    )
    for name, array in (
        ("cilium_mask", cilium_mask),
        ("centrosome_channel", centrosome_channel),
    ):
        digest.update(f"{name}={hash_sample_array(array)}\n".encode())
    return digest.hexdigest()


__all__ = [
    "BasalBodySuggestionApplication",
    "BasalBodySuggestionChange",
    "BasalBodyResult",
    "apply_basal_body_suggestions",
    "basal_body_suggestion_input_hash",
    "iterate_basal_body_suggestions",
]
