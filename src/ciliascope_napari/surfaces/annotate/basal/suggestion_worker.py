"""Qt worker around the pure-Python basal-body suggestion iterator.

The iterator at :func:`ciliascope.inference.postprocess.basal_body_suggestion.iterate_basal_body_suggestions`
is the actual computation; this adapter exposes Qt signals that the
napari Basal section can connect: ``cilium_completed`` carries each
:class:`BasalBodyResult` as it finishes, ``prepared`` carries the run
summary and input hash once the worker has copied its layer data,
``progressed`` carries ``(completed, total)`` after each result, and ``finished`` fires once
the iterator is exhausted (success, cancel, or failure). ``cancel()``
is thread-safe (it just sets a ``threading.Event``) so the GUI thread
can request cancellation from a button click while the worker is
mid-iteration.
"""

from __future__ import annotations

import threading

import numpy as np
from qtpy.QtCore import QObject, Signal, Slot

from ciliascope.contracts.basal_body_recipes import BasalBodyRecipe
from ciliascope.data.labels import label_ids
from ciliascope.inference.postprocess.basal_body_suggestion import (
    BASAL_BODY_SUGGESTION_RECIPE_ID,
    BasalBodyResult,
    basal_body_suggestion_input_hash,
    iterate_basal_body_suggestions,
)
from ciliascope_napari.shared.copy.failure_text import worker_failure_text


class BasalBodyWorker(QObject):
    prepared = Signal(int, int, int, str)
    cilium_completed = Signal(object)  # BasalBodyResult
    progressed = Signal(int, int)
    finished = Signal()
    failed = Signal(str)

    def __init__(
        self,
        *,
        cilium_ids: list[int] | None = None,
        protected_cilium_ids: set[int] | None = None,
        centrosome_channel: np.ndarray,
        cilium_mask: np.ndarray,
        max_distance_um: float,
        dilation_radius_px: int,
        pixel_size_um: float,
        recipe: BasalBodyRecipe,
        recipe_id: str = BASAL_BODY_SUGGESTION_RECIPE_ID,
    ) -> None:
        super().__init__()
        self._cilium_ids = None if cilium_ids is None else list(cilium_ids)
        self._protected_cilium_ids = set(protected_cilium_ids or ())
        self._centrosome_channel = centrosome_channel
        self._cilium_mask = cilium_mask
        self._max_distance_um = float(max_distance_um)
        self._dilation_radius_px = int(dilation_radius_px)
        self._pixel_size_um = float(pixel_size_um)
        self._recipe = recipe
        self._recipe_id = recipe_id
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            self._cilium_mask = np.ascontiguousarray(self._cilium_mask.copy())
            self._centrosome_channel = np.ascontiguousarray(self._centrosome_channel.copy())
            if self._cilium_ids is None:
                cilium_ids = list(label_ids(self._cilium_mask))
            else:
                cilium_ids = list(self._cilium_ids)
            protected = len(
                [cid for cid in cilium_ids if cid in self._protected_cilium_ids]
            )
            runnable_ids = [
                cid for cid in cilium_ids if cid not in self._protected_cilium_ids
            ]
            inference_hash = basal_body_suggestion_input_hash(
                recipe_id=self._recipe_id,
                recipe=self._recipe,
                centrosome_channel=self._centrosome_channel,
                cilium_mask=self._cilium_mask,
                pixel_size_um=self._pixel_size_um,
                max_distance_um=self._max_distance_um,
                dilation_radius_px=self._dilation_radius_px,
            )
            self.prepared.emit(
                len(cilium_ids),
                len(runnable_ids),
                protected,
                inference_hash,
            )
            if not runnable_ids or self._cancel_event.is_set():
                return
            for result in iterate_basal_body_suggestions(
                cilium_ids=runnable_ids,
                centrosome_channel=self._centrosome_channel,
                cilium_mask=self._cilium_mask,
                max_distance_um=self._max_distance_um,
                dilation_radius_px=self._dilation_radius_px,
                pixel_size_um=self._pixel_size_um,
                recipe=self._recipe,
                cancel_event=self._cancel_event,
                progress_callback=lambda c, t: self.progressed.emit(c, t),
            ):
                if self._cancel_event.is_set():
                    break
                self.cilium_completed.emit(result)
        except Exception as exc:
            self.failed.emit(worker_failure_text(exc))
        finally:
            self.finished.emit()


__all__ = ["BasalBodyResult", "BasalBodyWorker"]
