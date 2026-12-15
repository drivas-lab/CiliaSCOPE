"""Run-tab nucleus size-filter control state.

The nucleus size filter is the structural twin of the cilium filter in
``cilium_filters.py``: a change to either diameter bound
invalidates the cached filtered prediction, refilters the raw nucleus
prediction, smart-merges the refiltered result against the annotator's
painted edits, auto-splits any multi-component id the merge produced,
and writes the result back to the nucleus Labels layer. The coordinator
owns that policy; the section keeps a one-line delegate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ciliascope.batch.predict import nucleus_settings_fingerprint
from ciliascope.inference.postprocess.smart_merge import (
    merge_prediction_keeping_work,
    prediction_as_placed,
)
from ciliascope.instance_edit.normalize import split_multicomponent_ids
from ciliascope.state.annotation_state import AnnotationState
from ciliascope.state.registries.prediction_registry import PredictionRegistry
from ciliascope_napari.surfaces.run.helpers import (
    _cast_split_result_or_raise,
    _short_split_fragment,
)
from ciliascope_napari.surfaces.run.profile_resolver import CiliumProfileResolver
from ciliascope_napari.shared.copy.failure_text import user_facing_failure


@dataclass(frozen=True)
class NucleusFilterControlPorts:
    min_diameter_spin: Any
    max_diameter_spin: Any
    state: AnnotationState
    resolver: CiliumProfileResolver
    status_label: Any
    emit_status: Callable[..., None]
    emit_failure: Callable[..., None]
    refresh_controls: Callable[[], None]
    load_preferences: Callable[[], Any] | None = None
    update_preferences: Callable[..., Any] | None = None


class NucleusFilterControlCoordinator:
    """Refilter, merge, split, and write back on a nucleus size-filter edit."""

    def __init__(self, ports: NucleusFilterControlPorts) -> None:
        self._ports = ports

    def _persist_bounds(
        self, min_diameter_um: float, max_diameter_um: float | None
    ) -> None:
        """Write the dialed bounds to preferences so they outlive the sample."""

        ports = self._ports
        if ports.load_preferences is None or ports.update_preferences is None:
            return
        prefs = ports.load_preferences()
        changes: dict[str, object] = {}
        if prefs.nucleus_filter_min_diameter_um != min_diameter_um:
            changes["nucleus_filter_min_diameter_um"] = min_diameter_um
        if prefs.nucleus_filter_max_diameter_um != max_diameter_um:
            changes["nucleus_filter_max_diameter_um"] = max_diameter_um
        if changes:
            ports.update_preferences(**changes)

    def on_filter_changed(self) -> None:
        ports = self._ports
        min_diameter_um = float(ports.min_diameter_spin.value())
        max_value = float(ports.max_diameter_spin.value())
        max_diameter_um = None if max_value <= 0.0 else max_value
        if max_diameter_um is not None and max_diameter_um < min_diameter_um:
            max_diameter_um = min_diameter_um
            ports.max_diameter_spin.blockSignals(True)
            try:
                ports.max_diameter_spin.setValue(max_diameter_um)
            finally:
                ports.max_diameter_spin.blockSignals(False)
        prior_filtered = ports.state.prediction.filtered_nucleus_prediction_mask
        old_baseline = None if prior_filtered is None else np.asarray(prior_filtered).copy()
        ports.state.filter_params.update_nucleus_filter(
            min_diameter_um=min_diameter_um,
            max_diameter_um=max_diameter_um,
        )
        self._persist_bounds(min_diameter_um, max_diameter_um)
        # Invalidate the cache key (and the cached filtered mask
        # alongside it) before refiltering: the new filter
        # parameters make the prior cache stale.
        ports.state.prediction.record_filtered_nucleus(None, None)
        raw_prediction = ports.state.prediction.predicted_nucleus_mask
        if raw_prediction is None:
            ports.refresh_controls()
            return
        raw = np.asarray(raw_prediction)
        try:
            filter_result = ports.resolver._postprocess_nucleus_prediction(raw)
        except ValueError as err:
            ports.emit_failure(
                ports.status_label,
                user_facing_failure("Nucleus filter", err),
            )
            return
        filtered = filter_result.labels
        filter_key = PredictionRegistry.nucleus_filter_cache_key(
            raw,
            ports.state.pixel_size.value,
            ports.state.filter_params.nucleus_filter,
        )
        ports.state.prediction.record_filtered_nucleus(filtered.copy(), filter_key)
        nucleus_layer = ports.state.layers.nucleus_mask_layer
        split_message = ""
        if nucleus_layer is not None:
            current = np.asarray(nucleus_layer.data)
            handmade = False
            try:
                if old_baseline is None or old_baseline.shape != filtered.shape:
                    target_data = filtered.astype(nucleus_layer.data.dtype, copy=False)
                else:
                    merge = merge_prediction_keeping_work(
                        old_prediction=old_baseline,
                        current_final=current.astype(filtered.dtype, copy=False),
                        new_prediction=filtered,
                        imported_from_prediction=(
                            ports.state.prediction.nucleus_imported_from_prediction_mask
                        ),
                        # The nuclei the image was opened with were finished
                        # by a person; new size bounds neither drop nor
                        # reshape them.
                        mask_when_opened=ports.state.prediction.mask_when_opened(
                            "nucleus"
                        ),
                    )
                    handmade = bool(np.any(merge.kept))
                    target_data = merge.mask.astype(nucleus_layer.data.dtype, copy=False)
                    target_data, splits = split_multicomponent_ids(target_data)
                    target_data = _cast_split_result_or_raise(
                        target_data,
                        layer_dtype=nucleus_layer.data.dtype,
                        target_role="nucleus",
                    )
                    # The baseline the next run compares the layer against
                    # is the filtered prediction as placed, so a nucleus the
                    # merge gave a fresh label is not read as painted.
                    ports.state.prediction.record_filtered_nucleus(
                        prediction_as_placed(target_data, merge, filtered).astype(
                            filtered.dtype, copy=False
                        ),
                        filter_key,
                    )
                    if splits:
                        split_message = " " + _short_split_fragment(splits)
            except ValueError as err:
                ports.emit_failure(
                    ports.status_label,
                    user_facing_failure("Nucleus filter", err),
                )
                return
            filter_settings = nucleus_settings_fingerprint(
                ports.state.filter_params.nucleus_filter,
                ports.state.filter_params.nucleus_inference,
            )["nucleus_filter"]
            if np.array_equal(target_data, current):
                ports.state.prediction.record_nucleus_refilter_settings(
                    filter_settings, target_data, handmade=handmade,
                )
                # The new bounds keep and discard the same nuclei as the old
                # ones, so the image is as it was. Assigning the layer would
                # still announce a changed nucleus mask, and the image would
                # be treated as edited by hand: its parent links cleared and
                # its package saved as a person's edit.
                ports.refresh_controls()
                ports.emit_status(
                    ports.status_label,
                    "Nucleus size filter updated; nuclei unchanged.",
                    ends_run=False,
                )
                return
            nucleus_layer.data = target_data
            ports.state.prediction.record_nucleus_refilter_settings(
                filter_settings, target_data, handmade=handmade,
            )
            ports.resolver._record_nucleus_filter_provenance(
                filter_result, np.asarray(nucleus_layer.data)
            )
            # The refiltered projection supersedes any carried per-object
            # masks; reset the dict so a later re-derive cannot resurrect the
            # pre-refilter masks over the new projection.
            ports.state.reset_object_masks_for_target("nucleus")
        ports.refresh_controls()
        ports.emit_status(
            ports.status_label,
            f"Nucleus size filter updated.{split_message}",
            ends_run=False,
        )
