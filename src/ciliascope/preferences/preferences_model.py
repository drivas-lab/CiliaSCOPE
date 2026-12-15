"""Per-user preferences read at plugin start.

Each value is written by the surface that owns it: profiles and conventions
from their choosers, annotator identity when its edit is saved, dock width
after a resize. Review attestation is per sample and never stored here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ciliascope.io.source.channel_conventions import ChannelConvention
from ciliascope.knowledge.marker_display import (
    resolve_channel_marker_colors,
    resolve_channel_marker_contrast_percentiles,
    resolve_channel_marker_gamma,
)
from ciliascope.knowledge.markers import MarkerLibrary


# The values the Find objects panel's controls can hold, as (smallest,
# largest). The preference reader brings a recorded number to the nearest
# value in its range, so that the number the panel shows is the number a run
# uses. The smallest cilium area is the smallest the control can show with
# its four decimals; a largest nucleus diameter is either not set (no upper
# bound) or within its range. The short-and-round rule's two thresholds start
# at zero, which turns the rule off.
NUCLEUS_INFERENCE_DIAMETER_RANGE_UM = (0.5, 200.0)
NUCLEUS_FILTER_MIN_DIAMETER_RANGE_UM = (0.1, 100.0)
NUCLEUS_FILTER_MAX_DIAMETER_RANGE_UM = (0.1, 200.0)
CILIUM_FILTER_MIN_MAJOR_RANGE_UM = (0.0, 1000.0)
CILIUM_FILTER_MIN_ASPECT_RANGE = (0.0, 100.0)
CILIUM_FILTER_MIN_AREA_RANGE_UM2 = (0.0001, 100000.0)
CILIUM_FILTER_MAX_MEAN_INTENSITY = 1_000_000_000.0
# The cilium length span: a floor of zero keeps every detection, and a
# ceiling must exceed the floor, so it starts one control step above zero.
# The largest is the control's own limit, far past any cilium.
CILIUM_FILTER_MIN_LENGTH_RANGE_UM = (0.0, 1000.0)
CILIUM_FILTER_MAX_LENGTH_RANGE_UM = (0.01, 1000.0)
# The decimals of a micrometre the two length controls show. A span read
# from a file is brought to them, so the span a control shows is the one a
# run uses.
CILIUM_FILTER_LENGTH_DECIMALS = 2


# The six cilium-filter thresholds a person can set in the Find objects
# panel, by their name in the run's filter state.
CILIUM_FILTER_THRESHOLD_NAMES = (
    "min_major_diameter_um",
    "min_aspect_ratio",
    "min_object_area_um2",
    "min_mean_intensity",
    "min_cilium_length_um",
    "max_cilium_length_um",
)


@dataclass(frozen=True)
class CiliumFilterThresholds:
    """Per-model cilium filter overrides. ``None`` defers to the model's own default,
    and entries are scoped to one model ID because post-processing defaults are
    model-specific.
    """

    min_major_diameter_um: float | None = None
    min_aspect_ratio: float | None = None
    min_object_area_um2: float | None = None
    min_mean_intensity: float | None = None
    min_cilium_length_um: float | None = None
    max_cilium_length_um: float | None = None

    def set_values(self) -> dict[str, float]:
        """The thresholds that were set, by name."""

        return {
            name: float(getattr(self, name))
            for name in CILIUM_FILTER_THRESHOLD_NAMES
            if getattr(self, name) is not None
        }

    def is_empty(self) -> bool:
        return not self.set_values()


@dataclass(frozen=True)
class UserPreferences:
    """Hashable per-user defaults (using tuples and frozensets) that survive sample
    switches and restarts. ``None`` numeric fields defer to built-in defaults, and
    per-sample working copies take precedence.
    """

    annotator_identity: str | None = None
    # The lab this person's annotator exports name as their sender, entered
    # once on the export form and offered again on every later export.
    source_lab: str | None = None
    nucleus_profile_id: str | None = None
    cilium_profile_id: str | None = None
    # Run / Predict defaults, kept so a protocol's typical nucleus size and
    # filter thresholds are not re-dialed on every load. ``None`` for the
    # nucleus maximum means no upper bound.
    nucleus_inference_diameter_um: float | None = None
    # ``None`` means the person has not chosen, so the built-in default
    # applies; ``False`` is a choice to supply the diameter.
    nucleus_inference_auto_diameter: bool | None = None
    # Cilium-filter thresholds a person set, per cilium model id. A model
    # with no entry runs at its own defaults.
    cilium_filter_thresholds_by_model: tuple[
        tuple[str, CiliumFilterThresholds], ...
    ] = ()
    nucleus_filter_min_diameter_um: float | None = None
    nucleus_filter_max_diameter_um: float | None = None
    # Radius of the bridge a wrap-merge fills between non-adjacent nucleus
    # fragments so they commit as one connected label.
    nucleus_wrap_radius_px: int | None = None
    # Brush and trace width per target, in micrometres so a stroke covers the
    # same physical structure at any pixel size. ``None`` defers to
    # ``ciliascope.instance_edit.default_brush_size_um``.
    cilium_brush_size_um: float | None = None
    nucleus_brush_size_um: float | None = None
    annotator_panel_width_px: int | None = None
    channel_conventions: tuple[ChannelConvention, ...] = ()
    # Built-in conventions excluded from auto-detection and the convention
    # combo, keyed by ``ChannelConvention.name``. Names that no longer match
    # a built-in are ignored.
    disabled_builtin_conventions: frozenset[str] = frozenset()
    active_convention_name: str | None = None
    # Per-marker display overrides keyed by marker id. A marker without an
    # entry uses the defaults in ``ciliascope.knowledge.marker_display``: gamma 1.0
    # (a no-op) and a (1.0, 99.0) percentile contrast clip. napari displays
    # ``value ** gamma``, so gamma below 1 lifts dim cilium tips and gamma
    # above 1 deepens shadows. The contrast slider range stays at the data
    # min/max so the annotator can drag past the clip.
    channel_marker_colors: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    channel_marker_gamma: tuple[tuple[str, float], ...] = ()
    channel_marker_contrast_percentiles: tuple[
        tuple[str, tuple[float, float]], ...
    ] = ()
    # Set once the annotator opens their first EDIT_SELECTED session; the
    # plugin never resets it.
    first_session_tip_dismissed: bool = False
    # ``False`` draws the cilium mask as an outline, for boundary review;
    # ``True`` draws a translucent fill, for coverage review.
    cilium_mask_fill_mode: bool = False
    # Whether the linked object type is multiciliated. Primary cilia are
    # solitary, one cilium per nucleus, so the default ``False`` makes the
    # proximity predictor and manual review refuse a second cilium on an
    # already-parented nucleus. ``True`` declares a multiciliated object type
    # (airway epithelium, ependymal cells, flagella). It is a cohort-level
    # biological property, so it is one setting rather than a per-sample
    # override.
    #
    # This is the authoring declaration, not the record of it. Export stamps
    # it onto each package as ``SamplePackage.object_cardinality``, and
    # returned-package QC and the ciliation numerator read the package, so a
    # later stage cannot reach a different conclusion by running with a
    # different preference file.
    allow_multiple_cilia_per_nucleus: bool = False
    # Settings-owned locations. ``None`` uses the default: the install's
    # ``Workspace/`` directory (``preferred_workspace_root``) for the
    # workspace root, and paths under the active workspace for the outputs.
    workspace_root: str | None = None
    measurement_output_dir: str | None = None
    package_export_root_override: str | None = None
    # User metadata-extraction patterns as ordered (recipe_id, regex) pairs.
    filename_patterns: tuple[tuple[str, str], ...] = ()
    folder_patterns: tuple[tuple[str, str], ...] = ()
    disabled_builtin_filename_patterns: frozenset[str] = frozenset()
    # Whether the person has chosen the workspace folder. Until they have,
    # the workbench asks for it before any image is opened; a workspace
    # folder recorded without this was resolved silently, not chosen.
    workspace_chosen: bool = False
    # Channel-to-marker mappings for packed-overlay datasets, keyed by the
    # dataset signature (folder name plus source planes), so a cohort's
    # mapping is declared once. Each entry is (signature, ((index, marker_id), ...)).
    packed_channel_bindings: tuple[
        tuple[str, tuple[tuple[int, str], ...]], ...
    ] = ()
    # The source plane named as the one the cilium model reads, for the
    # packed datasets whose mapping names one, keyed by the same signature:
    # (signature, plane). A dataset with several cilium stains (acetylated
    # tubulin beside Smoothened) is read on the plane named here at every
    # field, as its stains are.
    packed_cilium_model_planes: tuple[tuple[str, int], ...] = ()

    def brush_size_um_for_target(self, target: str) -> float:
        """Return the persisted brush width in µm for ``"nucleus"`` or cilium, falling
        back to :func:`ciliascope.instance_edit.default_brush_size_um` when unset.
        """

        from ciliascope.instance_edit import default_brush_size_um

        if target == "nucleus":
            persisted = self.nucleus_brush_size_um
        else:
            persisted = self.cilium_brush_size_um
        if persisted is not None:
            return persisted
        return default_brush_size_um(target)

    def cilium_filter_thresholds_for(self, model_id: str | None) -> CiliumFilterThresholds:
        """The thresholds set for ``model_id``; empty when none were set."""

        for stored_model_id, thresholds in self.cilium_filter_thresholds_by_model:
            if stored_model_id == model_id:
                return thresholds
        return CiliumFilterThresholds()

    def cilium_filter_thresholds_dict(self) -> dict[str, CiliumFilterThresholds]:
        return dict(self.cilium_filter_thresholds_by_model)

    def with_cilium_filter_thresholds(
        self, model_id: str, thresholds: CiliumFilterThresholds
    ) -> UserPreferences:
        """Return a copy with ``thresholds`` stored for ``model_id`` sorted by model ID,
        removing the entry when ``thresholds`` is empty.
        """

        entries = {
            stored_model_id: stored
            for stored_model_id, stored in self.cilium_filter_thresholds_by_model
            if stored_model_id != model_id
        }
        if not thresholds.is_empty():
            entries[model_id] = thresholds
        return replace(
            self, cilium_filter_thresholds_by_model=tuple(sorted(entries.items()))
        )

    def channel_marker_colors_dict(self) -> dict[str, tuple[float, float, float]]:
        return {marker_id: rgb for marker_id, rgb in self.channel_marker_colors}

    def resolved_channel_marker_colors(
        self, marker_ids: tuple[str, ...], *, library: MarkerLibrary | None = None
    ) -> dict[str, tuple[float, float, float]]:
        """Resolve RGB display colors for ``marker_ids`` using user overrides first,
        then ``library`` (defaulting to the built-in marker library).
        """

        return resolve_channel_marker_colors(
            marker_ids, self.channel_marker_colors_dict(), library=library
        )

    def channel_marker_gamma_dict(self) -> dict[str, float]:
        return {marker_id: gamma for marker_id, gamma in self.channel_marker_gamma}

    def resolved_channel_marker_gamma(
        self, marker_ids: tuple[str, ...]
    ) -> dict[str, float]:
        return resolve_channel_marker_gamma(
            marker_ids, self.channel_marker_gamma_dict()
        )

    def channel_marker_contrast_percentiles_dict(
        self,
    ) -> dict[str, tuple[float, float]]:
        return {
            marker_id: pair
            for marker_id, pair in self.channel_marker_contrast_percentiles
        }

    def resolved_channel_marker_contrast_percentiles(
        self, marker_ids: tuple[str, ...]
    ) -> dict[str, tuple[float, float]]:
        return resolve_channel_marker_contrast_percentiles(
            marker_ids, self.channel_marker_contrast_percentiles_dict()
        )

    def packed_channel_binding_for_signature(
        self, signature: str
    ) -> dict[int, str]:
        """Return the ``{channel_index: marker_id}`` mapping for a packed dataset
        signature, or ``{}`` when unset.
        """

        for stored_signature, index_pairs in self.packed_channel_bindings:
            if stored_signature == signature:
                return dict(index_pairs)
        return {}

    def packed_cilium_model_plane_for_signature(self, signature: str) -> int | None:
        """Return the cilium-model source plane index recorded for a packed dataset
        signature, or ``None`` when unset.
        """

        for stored_signature, plane in self.packed_cilium_model_planes:
            if stored_signature == signature:
                return plane
        return None

    def with_packed_channel_binding(
        self,
        signature: str,
        bindings: dict[int, str],
        *,
        cilium_model_plane: int | None = None,
    ) -> UserPreferences:
        """Return a copy replacing the packed channel mapping (sorted by index) and
        optional ``cilium_model_plane`` for ``signature``. Raises ``ValueError`` if a
        non-``None`` plane is not in ``bindings``.
        """

        if cilium_model_plane is not None and cilium_model_plane not in bindings:
            raise ValueError(
                f"plane {cilium_model_plane} is named as the one the cilium model reads "
                f"but the mapping declares planes {sorted(bindings)}"
            )
        planes = tuple(
            (stored_signature, plane)
            for stored_signature, plane in self.packed_cilium_model_planes
            if stored_signature != signature
        )
        if cilium_model_plane is not None:
            planes = (*planes, (signature, int(cilium_model_plane)))

        index_pairs: tuple[tuple[int, str], ...] = tuple(sorted(bindings.items()))
        updated: list[tuple[str, tuple[tuple[int, str], ...]]] = [
            (stored_signature, pairs)
            for stored_signature, pairs in self.packed_channel_bindings
            if stored_signature != signature
        ]
        updated.append((signature, index_pairs))
        return replace(
            self,
            packed_channel_bindings=tuple(updated),
            packed_cilium_model_planes=planes,
        )
