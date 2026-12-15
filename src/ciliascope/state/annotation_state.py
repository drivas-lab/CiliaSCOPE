"""Mutable annotation state for one open image.

Registries own fields with interdependent update or reset rules. Change
these through their registry methods. The in-memory representation is
independent of the sample package format.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ciliascope.contracts.channels import (
    ChannelAssignment,
    MarkerIdSource,
    SampleChannels,
    SpecOverrides,
)
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE, NUCLEUS_INSTANCE
from ciliascope.data.bbox_mask import BBoxMask
from ciliascope.data.labels import label_ids
from ciliascope.knowledge.channels.input_bindings import (
    CiliumModelChannel,
    cilium_model_channel_or_unsettled,
)
from ciliascope.knowledge.declared_markers import local_declared_markers
from ciliascope.knowledge.markers import MarkerLibrary, MarkerLibraryEntry
from ciliascope.state.mask_authorship import MaskAuthorship
from ciliascope.state.object_store import ObjectStore
from ciliascope.state.registries.basal_body_registry import BasalBodyRegistry
from ciliascope.state.registries.cohort_metadata import CohortMetadataRegistry
from ciliascope.state.registries.filter_params import FilterParamRegistry
from ciliascope.state.registries.identity_provenance import IdentityProvenanceRegistry
from ciliascope.state.registries.layer_registry import LayerRegistry
from ciliascope.state.registries.link_registry import LinkRegistry
from ciliascope.state.registries.pixel_size import PixelSizeRegistry
from ciliascope.state.registries.prediction_registry import PredictionRegistry
from ciliascope.state.registries.selection import SelectionRegistry
from ciliascope.state.relationship_coordinator import RelationshipCoordinator

if TYPE_CHECKING:
    from ciliascope.contracts.mask_schemas import MaskSchema
    from ciliascope.contracts.sample_package import (
        CiliumObject,
        CiliumPolyline,
        NucleusObject,
        ObjectCardinality,
    )


_REGISTRY_OWNED_FIELDS: dict[str, str] = {
    "sample_id": "state.identity.update_sample_id(...)",
    "source_paths": (
        "state.identity.apply_fresh_load(...) / apply_package_reopen(...) / hydrate_from_save(...)"
    ),
    "source_fingerprint": "state.identity.hydrate_from_save(...)",
    "channel_marker_assignments": "state.identity.update_channel_marker_assignments(...)",
    "nucleus_instance_provenance": ("state.prediction.record_nucleus_filter_provenance(...)"),
    "parent_links": "state.link.set_link(...) / remove_link(...)",
    "basal_body_annotations": "state.basal_body.set_annotation(...) / remove_annotation(...)",
    "selected_ids": (
        "state.selection.replace_selection(...) / select_one(...) / clear_selection(...)"
    ),
    "selected_instance_seeds_yx": "state.selection.record_seed(...) / clear_seeds_for_target(...)",
    "active_annotate_target": "state.selection.set_active_target(...) / arm_target(...)",
    "active_cilium_id": "state.selection.select_cilium_for_review(...) / set_active_cilium(...)",
    "active_nucleus_object_id": (
        "state.selection.select_nucleus_for_review(...) / set_active_nucleus_object(...)"
    ),
    "mask_layer": "state.layers.set_mask_layer(...)",
    "nucleus_mask_layer": "state.layers.set_nucleus_mask_layer(...)",
}


def image_layer_for_marker(state: AnnotationState, marker_id: str) -> object | None:
    """Locate the first image layer carrying a marker.

    Parameters
    ----------
    state : AnnotationState
        Annotation state holding the relevant registries.
    marker_id : str
        Marker identifier to find.

    Returns
    -------
    object | None
        First matching layer in channel order, or ``None`` if absent.
    """
    for assigned, layer in zip(state.channel_marker_ids, state.image_layers or (), strict=False):
        if assigned == marker_id:
            return layer
    return None


def cilium_model_image_layer(state: AnnotationState) -> object | None:
    """Locate the image layer used for cilium prediction.

    Parameters
    ----------
    state : AnnotationState
        Annotation state holding the relevant registries.

    Returns
    -------
    object | None
        Layer at the selected channel index, or ``None`` without a resolved
        assignment and open layer. The index distinguishes channels bearing the same
        stain.
    """

    assignment = state.cilium_model_channel().assignment
    layers = state.image_layers or ()
    if assignment is None or not 0 <= assignment.index < len(layers):
        return None
    return layers[assignment.index]


@dataclass(init=False)
class AnnotationState:
    """The open sample's channels, masks, objects and annotation statements.

    Fields marked ephemeral describe the current load. The package records
    source planes only for channels split from a rendered overlay.

    Attributes
    ----------
    pixel_size : PixelSizeRegistry
        Selected calibration and its supporting evidence.
    filter_params : FilterParamRegistry
        Inference scale and object filter settings.
    cohort_metadata : CohortMetadataRegistry
        Imaging instrument, protocol and cell line.
    identity : IdentityProvenanceRegistry
        Source paths, sample identity and marker assignments.
    prediction : PredictionRegistry
        Raw predictions, accepted masks and model provenance.
    link : LinkRegistry
        Parent nucleus assignments by cilium ID.
    basal_body : BasalBodyRegistry
        Basal body annotations by cilium ID.
    selection : SelectionRegistry
        Selected instances, component seeds and active review targets.
    layers : LayerRegistry
        Primary and nucleus label layers.
    relationships : RelationshipCoordinator
        Passes structural removals (an object deleted, a layer removed) on
        to the link and basal-body registries; it holds the same registry
        instances as this state.
    image_layers : tuple[object, ...] | None
        The open image's channel layers, in channel order.
    channel_layer_paths : tuple[Path, ...]
        Ephemeral. The file each entry of ``image_layers`` was loaded from,
        in the same order. A channel removed by :meth:`drop_channel` loses
        its entry, and unloading the sample empties it. The load-time
        identity record used for fingerprinting is
        ``identity.source_paths``, which does not change.
    channels : SampleChannels | None
        The marker bound to each channel of the open sample, in the shape
        the sample package writes; ``channels.for_index(i).marker_id`` is
        channel ``i``'s marker. The authoring history of those bindings is
        on ``identity``.
    overlay_derived : bool
        True for channels split from a rendered RGB overlay after dropping
        empty colour planes. A package without overlay planes represents a
        raw acquisition.
    overlay_source_plane_indices : tuple[int, ...] | None
        Source plane for each channel of a raw stack or colour overlay.
        The cohort uses these positions to map channels. A load with one
        file per channel leaves this and the plane count unset.
    overlay_source_plane_count : int | None
        Total number of planes in the source file before any were dropped.
    stains_read_from_file_names : bool
        Ephemeral. ``True`` when the channel stains were read from the
        image's files: from their names by a built-in filename convention,
        or from the channel names an OME-TIFF states; this holds for an
        image opened from such files and for a working copy of one. Such
        stains are used as read, and a measurement stain among them is
        kept rather than cleared for the annotator to name, as one inferred
        from channel position is. ``False`` for any other load and for a
        reopened package, whose stains are what was saved.
    confirmed_no_cilia : bool
        The annotator stated that this field of view contains no cilia: a
        true-negative example, distinct from an unfinished one whose cilium
        mask happens to be empty. Set only by that explicit statement when
        saving for training, cleared when the sample is unloaded, and
        restored from the working copy on reopen. No load re-derives it,
        so it must be reset explicitly when the sample changes.
    confirmed_no_nuclei : bool
        The annotator stated that this field of view holds no nuclei, which
        completes an absent or empty nucleus mask and answers every
        cilium's parent question with an orphan record. Set only by that
        explicit statement when saving for training, cleared when the
        sample is unloaded, withdrawn when a nucleus is drawn
        (:meth:`withdraw_no_nuclei_statement_beside_a_nucleus`), and
        restored from the working copy or package on reopen.
    object_cardinality : ObjectCardinality | None
        A reopened package's declared relationship cardinality, kept
        unchanged through navigation and rewrites. ``None`` when the image
        was not opened from a package; the current cohort preference then
        applies.
    marker_entries : tuple[MarkerLibraryEntry, ...]
        The marker definitions a reopened package carried for bound markers
        the built-in library lacks. Restored with the package or working
        copy and cleared when the sample is unloaded; a package saved from
        this state carries them again, so a received package keeps them on
        a machine that never declared those markers.
    source_lab : str | None
        The lab a reopened package names as its sender. Restored with the
        package or working copy and cleared when the sample is unloaded; a
        package saved from this state names it again, so held-out
        evaluation by lab still places a received package that was
        corrected and saved.
    spec_overrides : SpecOverrides
        Per-sample exceptions to the cohort-level recipe and bootstrap
        defaults, loaded from and saved to the sample package's
        ``spec_overrides`` field. Never ``None``: no exceptions is an empty
        :class:`SpecOverrides`.
    object_store : ObjectStore
        The per-object masks and records of both targets, the annotation
        truth the headless measurement and training code reads. The
        integer label layer is a lossy lowest-id-wins projection of it for
        display and editing; ``nucleus_objects``, ``nucleus_object_masks``,
        ``cilium_objects`` and ``cilium_object_masks`` are properties onto
        its live dicts.
    mask_authorship : MaskAuthorship
        Whose name a save records as annotator of the masks on the canvas;
        a restored working copy's masks keep their own annotator until
        changed.
    nucleus_fit_points_by_id : dict[int, tuple[tuple[float, float], ...]]
        Fitted contour points per nucleus instance id, held in memory to
        edit those contours; not provenance and not exported. A freehand
        nucleus has no entry.
    """

    pixel_size: PixelSizeRegistry = field(default_factory=PixelSizeRegistry)
    filter_params: FilterParamRegistry = field(default_factory=FilterParamRegistry)
    cohort_metadata: CohortMetadataRegistry = field(default_factory=CohortMetadataRegistry)
    identity: IdentityProvenanceRegistry = field(default_factory=IdentityProvenanceRegistry)
    prediction: PredictionRegistry = field(default_factory=PredictionRegistry)
    link: LinkRegistry = field(default_factory=LinkRegistry)
    basal_body: BasalBodyRegistry = field(default_factory=BasalBodyRegistry)
    selection: SelectionRegistry = field(default_factory=SelectionRegistry)
    layers: LayerRegistry = field(default_factory=LayerRegistry)
    relationships: RelationshipCoordinator = field(init=False)
    schema: MaskSchema | None = None
    image_layer: object | None = None
    image_layers: tuple[object, ...] | None = None
    channel_layer_paths: tuple[Path, ...] = ()
    channels: SampleChannels | None = None
    _channel_source_plane_indices: dict[int, int] = field(
        default_factory=dict,
        repr=False,
    )
    overlay_derived: bool = False
    overlay_source_plane_indices: tuple[int, ...] | None = None
    overlay_source_plane_count: int | None = None
    stains_read_from_file_names: bool = False
    confirmed_no_cilia: bool = False
    confirmed_no_nuclei: bool = False
    object_cardinality: ObjectCardinality | None = None
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    source_lab: str | None = None
    spec_overrides: SpecOverrides = field(default_factory=SpecOverrides)
    object_store: ObjectStore = field(default_factory=ObjectStore)
    mask_authorship: MaskAuthorship = field(default_factory=MaskAuthorship)
    object_backed_projection_read_only: bool = False
    cilium_polylines: tuple[CiliumPolyline, ...] = ()
    nucleus_fit_points_by_id: dict[int, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    # Label-id cache, so several readers of the same mask data do not each
    # scan it. Each entry is (id(layer.data), sorted nonzero ids): assigning
    # new layer data invalidates it by identity, and an in-place paint must
    # call invalidate_label_cache().
    _cilium_label_cache: tuple[int, tuple[int, ...]] | None = field(default=None, repr=False)
    _nucleus_label_cache: tuple[int, tuple[int, ...]] | None = field(default=None, repr=False)

    def __init__(
        self,
        *,
        pixel_size: PixelSizeRegistry | None = None,
        filter_params: FilterParamRegistry | None = None,
        cohort_metadata: CohortMetadataRegistry | None = None,
        identity: IdentityProvenanceRegistry | None = None,
        prediction: PredictionRegistry | None = None,
        link: LinkRegistry | None = None,
        basal_body: BasalBodyRegistry | None = None,
        selection: SelectionRegistry | None = None,
        layers: LayerRegistry | None = None,
        relationships: RelationshipCoordinator | None = None,
        schema: MaskSchema | None = None,
        image_layer: object | None = None,
        image_layers: tuple[object, ...] | None = None,
        channel_layer_paths: tuple[Path, ...] = (),
        channels: SampleChannels | None = None,
        spec_overrides: SpecOverrides | None = None,
        nucleus_objects: dict[int, NucleusObject] | None = None,
        nucleus_object_masks: dict[int, np.ndarray] | None = None,
        cilium_objects: dict[int, CiliumObject] | None = None,
        cilium_object_masks: dict[int, np.ndarray] | None = None,
        object_backed_projection_read_only: bool = False,
        cilium_polylines: tuple[CiliumPolyline, ...] = (),
        nucleus_fit_points_by_id: dict[int, tuple[tuple[float, float], ...]] | None = None,
    ) -> None:
        layers_registry = layers if layers is not None else LayerRegistry()

        object.__setattr__(
            self, "pixel_size", pixel_size if pixel_size is not None else PixelSizeRegistry()
        )
        object.__setattr__(
            self,
            "filter_params",
            filter_params if filter_params is not None else FilterParamRegistry(),
        )
        object.__setattr__(
            self,
            "cohort_metadata",
            cohort_metadata if cohort_metadata is not None else CohortMetadataRegistry(),
        )
        object.__setattr__(
            self,
            "identity",
            identity if identity is not None else IdentityProvenanceRegistry(),
        )
        object.__setattr__(
            self, "prediction", prediction if prediction is not None else PredictionRegistry()
        )
        object.__setattr__(self, "link", link if link is not None else LinkRegistry())
        object.__setattr__(
            self, "basal_body", basal_body if basal_body is not None else BasalBodyRegistry()
        )
        object.__setattr__(
            self, "selection", selection if selection is not None else SelectionRegistry()
        )
        object.__setattr__(self, "layers", layers_registry)
        if relationships is None:
            relationships = RelationshipCoordinator(
                link=self.link, basal_body=self.basal_body
            )
        object.__setattr__(self, "relationships", relationships)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "image_layer", image_layer)
        object.__setattr__(self, "image_layers", image_layers)
        object.__setattr__(self, "channel_layer_paths", channel_layer_paths)
        self.replace_channels(channels)
        if spec_overrides is not None and not isinstance(spec_overrides, SpecOverrides):
            raise TypeError(
                "AnnotationState.spec_overrides must be a SpecOverrides or "
                f"None; got {type(spec_overrides).__name__}"
            )
        object.__setattr__(
            self,
            "spec_overrides",
            spec_overrides if spec_overrides is not None else SpecOverrides(),
        )
        object.__setattr__(self, "object_store", ObjectStore())
        object.__setattr__(self, "mask_authorship", MaskAuthorship())
        # These ``object.__setattr__`` calls go through the property setters
        # below (a property is a data descriptor, so it takes precedence even
        # here), so the object store owns the four dicts from construction on.
        object.__setattr__(
            self,
            "nucleus_objects",
            nucleus_objects if nucleus_objects is not None else {},
        )
        object.__setattr__(
            self,
            "nucleus_object_masks",
            nucleus_object_masks if nucleus_object_masks is not None else {},
        )
        object.__setattr__(
            self,
            "cilium_objects",
            cilium_objects if cilium_objects is not None else {},
        )
        object.__setattr__(
            self,
            "cilium_object_masks",
            cilium_object_masks if cilium_object_masks is not None else {},
        )
        object.__setattr__(
            self,
            "object_backed_projection_read_only",
            object_backed_projection_read_only,
        )
        object.__setattr__(self, "cilium_polylines", cilium_polylines)
        object.__setattr__(
            self,
            "nucleus_fit_points_by_id",
            nucleus_fit_points_by_id if nucleus_fit_points_by_id is not None else {},
        )
        object.__setattr__(self, "_cilium_label_cache", None)
        object.__setattr__(self, "_nucleus_label_cache", None)

    @property
    def parent_links(self):
        """Current parent assignments by cilium ID."""
        return self.link.links

    # The four object dicts live on the ObjectStore. Each getter returns the
    # store's live dict, so in-place mutation (``state.cilium_object_masks[id]
    # = mask``, ``.clear()``) changes the stored dict; each setter replaces it
    # whole, as a load or a working-copy restore does.
    @property
    def nucleus_objects(self) -> dict[int, NucleusObject]:
        """Live nucleus records keyed by instance ID."""
        return self.object_store.nucleus_objects

    @nucleus_objects.setter
    def nucleus_objects(self, value: dict[int, NucleusObject]) -> None:
        self.object_store.nucleus_objects = value

    @property
    def nucleus_object_masks(self) -> dict[int, BBoxMask]:
        """Live nucleus masks keyed by instance ID."""
        return self.object_store.nucleus_masks

    @nucleus_object_masks.setter
    def nucleus_object_masks(self, value: dict[int, BBoxMask]) -> None:
        self.object_store.nucleus_masks = value

    @property
    def cilium_objects(self) -> dict[int, CiliumObject]:
        """Live cilium records keyed by instance ID."""
        return self.object_store.cilium_objects

    @cilium_objects.setter
    def cilium_objects(self, value: dict[int, CiliumObject]) -> None:
        self.object_store.cilium_objects = value

    @property
    def cilium_object_masks(self) -> dict[int, BBoxMask]:
        """Live cilium masks keyed by instance ID."""
        return self.object_store.cilium_masks

    @cilium_object_masks.setter
    def cilium_object_masks(self, value: dict[int, BBoxMask]) -> None:
        self.object_store.cilium_masks = value

    @property
    def channel_marker_ids(self) -> tuple[str | None, ...]:
        """The marker id bound to each channel, indexed by channel.

        Derived from ``channels``, which is the record. The tuple has one
        entry per image layer (or runs to the highest assigned channel
        index when no layer is open), holding the marker id where
        ``channels`` records an assignment and ``None`` elsewhere. Empty
        when no channel and no layer is present.
        """

        layers = self.image_layers or ()
        channels = self.channels
        if channels is None and not layers:
            return ()
        if channels is None:
            return tuple(None for _ in layers)
        by_index: dict[int, str] = {
            entry.index: entry.marker_id for entry in channels.assignments
        }
        if layers:
            length = len(layers)
        elif by_index:
            length = max(by_index) + 1
        else:
            length = 0
        return tuple(by_index.get(i) for i in range(length))

    def __setattr__(self, name: str, value) -> None:
        if name in _REGISTRY_OWNED_FIELDS:
            raise AttributeError(
                f"'{type(self).__name__}.{name}' is owned by a LayerRegistry; "
                f"write through {_REGISTRY_OWNED_FIELDS[name]} instead."
            )
        object.__setattr__(self, name, value)

    def add_selected_ids_listener(self, callback: Callable[[tuple[int, ...]], None]) -> None:
        """Subscribe to selection changes.

        Parameters
        ----------
        callback : Callable[[tuple[int, ...]], None]
            Receives the selected identifiers as a tuple.
        """
        self.selection.add_selected_ids_listener(callback)

    @property
    def selected_ids(self) -> tuple[int, ...]:
        """Selected instance IDs."""
        return self.selection.selected_ids

    @property
    def selected_instance_seeds_yx(self):
        """Selected instance seeds in row, column order."""
        return self.selection.selected_instance_seeds_yx

    @property
    def active_annotate_target(self) -> str | None:
        """Object type currently being edited, if any."""
        return self.selection.active_annotate_target

    @property
    def active_cilium_id(self) -> int | None:
        """Active cilium ID, if any."""
        return self.selection.active_cilium_id

    @property
    def active_nucleus_object_id(self) -> int | None:
        """Active nucleus object ID, if any."""
        return self.selection.active_nucleus_object_id

    def _label_ids_from_layer(self, layer: object | None) -> tuple[int, ...]:
        if layer is None:
            return ()
        return label_ids(np.asarray(layer.data))  # type: ignore[union-attr]

    def cilium_label_ids(self) -> tuple[int, ...]:
        """List labels in the primary mask layer.

        Returns
        -------
        tuple[int, ...]
            Cached labels or an empty tuple without the layer. In-place edits
            require :meth:`invalidate_label_cache`.
        """
        layer = self.layers.mask_layer
        if layer is None:
            return ()
        data_id = id(layer.data)  # type: ignore[union-attr]
        if self._cilium_label_cache is not None and self._cilium_label_cache[0] == data_id:
            return self._cilium_label_cache[1]
        ids = self._label_ids_from_layer(layer)
        self._cilium_label_cache = (data_id, ids)
        return ids

    def nucleus_label_ids(self) -> tuple[int, ...]:
        """List labels in the nucleus mask.

        Returns
        -------
        tuple[int, ...]
            Cached labels or an empty tuple without a layer. A nucleus-instance
            sample can use the primary mask as its nucleus layer.
        """
        layer = self.layers.nucleus_mask_layer
        schema_id = self.schema.schema_id if self.schema is not None else None
        if layer is None and schema_id == NUCLEUS_INSTANCE.schema_id:
            layer = self.layers.mask_layer
        if layer is None:
            return ()
        data_id = id(layer.data)  # type: ignore[union-attr]
        if self._nucleus_label_cache is not None and self._nucleus_label_cache[0] == data_id:
            return self._nucleus_label_cache[1]
        ids = self._label_ids_from_layer(layer)
        self._nucleus_label_cache = (data_id, ids)
        return ids

    def target_mask_layer(self, target: str | None):
        """Resolve the mask layer for the requested object type.

        Parameters
        ----------
        target : str | None
            Object type, ``"cilium"`` or ``"nucleus"``.

        Notes
        -----
        Prefer the dedicated layer for nuclei. Otherwise return the primary
        layer only when its schema matches the requested type. An unknown
        type or unavailable layer gives ``None``, which cannot establish
        that the target has no instances.
        """
        if target not in {"cilium", "nucleus"}:
            return None
        schema_id = self.schema.schema_id if self.schema is not None else None
        if target == "nucleus":
            if self.layers.nucleus_mask_layer is not None:
                return self.layers.nucleus_mask_layer
            if schema_id == NUCLEUS_INSTANCE.schema_id:
                return self.layers.mask_layer
            return None
        if schema_id == CILIUM_INSTANCE.schema_id:
            return self.layers.mask_layer
        return None

    def object_mask_ids(self, target: str | None) -> set[int]:
        """List IDs with individual masks.

        Parameters
        ----------
        target : str | None
            Object type, ``"cilium"`` or ``"nucleus"``.

        Returns
        -------
        set[int]
            IDs for the target, empty for an unknown target.
        """

        if target == "cilium":
            return {int(value) for value in self.cilium_object_masks}
        if target == "nucleus":
            return {int(value) for value in self.nucleus_object_masks}
        return set()

    def live_instance_ids(self, target: str | None) -> set[int] | None:
        """Combine projected labels and per-object mask identifiers.

        Parameters
        ----------
        target : str | None
            Object type, ``"cilium"`` or ``"nucleus"``.

        Returns
        -------
        set[int] | None
            Union of instance IDs, or ``None`` if the layer is missing or its data
            has fewer than two dimensions.

        Notes
        -----
        A lower identifier can obscure every pixel of another instance in the
        projection. Use the union before deleting records. An unknown result cannot
        establish that an ID has disappeared.
        """
        layer = self.target_mask_layer(target)
        if layer is None:
            return None
        data = getattr(layer, "data", None)
        if data is None:
            return None
        raster = np.asarray(data)
        if raster.ndim < 2:
            return None
        if target == "cilium":
            ids = {int(value) for value in self.cilium_label_ids()}
        elif target == "nucleus":
            ids = {int(value) for value in self.nucleus_label_ids()}
        else:
            ids = set()
        ids.update(self.object_mask_ids(target))
        return ids

    def invalidate_label_cache(self, target: str | None = None) -> None:
        """Forget cached labels after changing a mask in place.

        Parameters
        ----------
        target : str | None
            ``"cilium"``, ``"nucleus"`` or ``None`` to invalidate both.
        """
        if target is None or target == "cilium":
            self._cilium_label_cache = None
        if target is None or target == "nucleus":
            self._nucleus_label_cache = None

    def set_channels_from_marker_ids(
        self,
        marker_ids: tuple[str | None, ...] | None,
        *,
        marker_id_sources: tuple[str | None, ...] | None = None,
        source_plane_indices: Mapping[int, int] | None = None,
        library: MarkerLibrary | None = None,
    ) -> None:
        """Write ``channels`` from a channel-indexed tuple of marker ids.

        Only assigned channels get a :class:`ChannelAssignment`; an
        unassigned channel (one still pending mid-load) keeps its layer at
        the same index of ``image_layers`` with no assignment. The
        authoring history on :class:`IdentityProvenanceRegistry` is not
        written here; callers that need it call that registry's methods.

        Parameters
        ----------
        marker_ids : tuple[str | None, ...] | None
            The alias-resolved canonical marker id of each channel, ``None``
            or empty for an unassigned one. ``None`` sets ``channels`` to
            ``None``.
        marker_id_sources : tuple[str | None, ...] | None, optional
            Parallel to ``marker_ids``: where each binding came from,
            ``"inferred"``, ``"cohort_manifest"`` or ``"user_confirmed"``. A
            ``None`` or empty entry, a missing entry and an omitted tuple
            all record no source, so a stain reopened from a saved package,
            which does not record where its stains came from, is not
            presented as a guess read from a file name.
        source_plane_indices : Mapping[int, int] | None, optional
            Replaces the map from package-channel index to source plane of
            the file. When omitted, the current map is kept, including the
            entry of a channel whose marker is cleared for now.
        library : MarkerLibrary | None, optional
            The marker library to read display names from; defaults to
            :meth:`marker_library`. A marker it lacks is displayed as its id
            in upper case.

        Raises
        ------
        ValueError
            If a ``source_plane_indices`` key or value is not a non-negative
            integer, or a marker source is not one of the three names, an
            empty string or ``None``.
        """

        if marker_ids is None:
            self.replace_channels(None)
            return
        resolved_library = library if library is not None else self.marker_library()
        sources = marker_id_sources or ()
        if source_plane_indices is not None:
            normalized_source_planes: dict[int, int] = {}
            for index, source_plane in source_plane_indices.items():
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or index < 0
                ):
                    raise ValueError(
                        "source_plane_indices keys must be non-negative integers"
                    )
                if (
                    isinstance(source_plane, bool)
                    or not isinstance(source_plane, int)
                    or source_plane < 0
                ):
                    raise ValueError(
                        "source_plane_indices values must be non-negative integers"
                    )
                normalized_source_planes[index] = source_plane
            self._channel_source_plane_indices = normalized_source_planes
        elif self.channels is not None:
            self._channel_source_plane_indices.update(
                {
                    assignment.index: assignment.source_plane_index
                    for assignment in self.channels.assignments
                    if assignment.source_plane_index is not None
                }
            )
        assignments: list[ChannelAssignment] = []
        for index, marker_id in enumerate(marker_ids):
            if marker_id is None or not marker_id:
                continue
            entry = resolved_library.get(marker_id)
            display_name = entry.display_name if entry is not None else marker_id.upper()
            source_raw = sources[index] if index < len(sources) else None
            if source_raw is None or source_raw == "":
                marker_id_source: MarkerIdSource | None = None
            elif source_raw in ("inferred", "cohort_manifest", "user_confirmed"):
                marker_id_source = source_raw
            else:
                raise ValueError(
                    f"channel {index} marker source must be 'inferred', "
                    f"'cohort_manifest', 'user_confirmed' or None; got {source_raw!r}"
                )
            assignments.append(
                ChannelAssignment(
                    index=index,
                    marker_id=marker_id,
                    marker_id_source=marker_id_source,
                    display_name=display_name,
                    source_plane_index=self._channel_source_plane_indices.get(index),
                )
            )
        object.__setattr__(
            self, "channels", SampleChannels(assignments=tuple(assignments))
        )

    def cilium_model_channel(self) -> CiliumModelChannel:
        """Resolve the cilium channel from declared stains and overrides.

        Returns
        -------
        CiliumModelChannel
            Assignment or explanation. A named channel without a cilium stain gives
            ``named_channel_not_cilium_stain``.

        Notes
        -----
        The explicit channel index comes from
        ``spec_overrides.cilium_bootstrap_channel_index``.
        """

        return cilium_model_channel_or_unsettled(
            self.channels,
            self.marker_library(),
            named_channel_index=self.spec_overrides.cilium_bootstrap_channel_index,
        )

    def marker_library(self) -> MarkerLibrary:
        """Resolve local and package marker definitions.

        Returns
        -------
        MarkerLibrary
            Built-in and user-defined markers supplemented with package entries.
            Display or documentation differences retain the existing definition.

        Raises
        ------
        CarriedMarkerDefinitionRefused
            A duplicate identifier differs in category or bindability.
        """

        return local_declared_markers().with_package_entries(
            self.marker_entries, package="the open sample"
        ).library

    def replace_channels(self, channels: SampleChannels | None) -> None:
        """Replace channel assignments and rebuild the acquisition-plane map.

        Parameters
        ----------
        channels : SampleChannels | None
            New assignments, or ``None`` to clear them.

        Raises
        ------
        TypeError
            The argument is neither ``SampleChannels`` nor ``None``.
        """

        if channels is not None and not isinstance(channels, SampleChannels):
            raise TypeError(
                "AnnotationState.channels must be a SampleChannels or "
                f"None; got {type(channels).__name__}"
            )
        object.__setattr__(self, "channels", channels)
        self._channel_source_plane_indices = (
            {
                assignment.index: assignment.source_plane_index
                for assignment in channels.assignments
                if assignment.source_plane_index is not None
            }
            if channels is not None
            else {}
        )

    def drop_channel(self, index: int) -> None:
        """Remove a channel from the open image’s metadata.

        Parameters
        ----------
        index : int
            Position of the layer just removed from ``image_layers``.

        Notes
        -----
        Shift later assignments with their stains, provenance, paths, source planes
        and calibration. Update identity and the named cilium plane, clearing that
        choice if removed. ``overlay_source_plane_count`` still describes the
        unchanged source file.
        """

        def moved(position: int) -> int:
            return position - 1 if position > index else position

        paths = tuple(self.channel_layer_paths or ())
        if 0 <= index < len(paths):
            self.channel_layer_paths = paths[:index] + paths[index + 1 :]
        planes = self.overlay_source_plane_indices
        if planes is not None and 0 <= index < len(planes):
            self.overlay_source_plane_indices = tuple(planes[:index]) + tuple(
                planes[index + 1 :]
            )
        source_planes = {
            moved(position): plane
            for position, plane in self._channel_source_plane_indices.items()
            if position != index
        }
        if self.channels is not None:
            kept = tuple(
                replace(assignment, index=moved(assignment.index))
                for assignment in self.channels.assignments
                if assignment.index != index
            )
            object.__setattr__(self, "channels", SampleChannels(assignments=kept))
            self.identity.update_channel_marker_assignments(kept)
        self._channel_source_plane_indices = source_planes
        self.pixel_size.drop_channel(index)
        named = self.spec_overrides.cilium_bootstrap_channel_index
        if named is not None and named >= index:
            self.spec_overrides = replace(
                self.spec_overrides,
                cilium_bootstrap_channel_index=None if named == index else moved(named),
            )

    def channel_source_plane_indices(self) -> Mapping[int, int]:
        """Read acquisition provenance.

        Returns
        -------
        Mapping[int, int]
            Copy of the mapping from package channel to physical source plane.
        """

        return dict(self._channel_source_plane_indices)

    def reset_object_masks_for_target(self, target: str) -> None:
        """Clear per-object masks and records for a fresh projection.

        Parameters
        ----------
        target : str
            Object type. Ignore values other than ``"cilium"`` and ``"nucleus"``.

        Notes
        -----
        Fresh predictions contain no overlaps. Until editing creates individual
        masks, instances live in the label image. See
        :meth:`ObjectStore.clear_target`.
        """
        if target in ("nucleus", "cilium"):
            self.object_store.clear_target(target)

    def holds_a_nucleus(self) -> bool:
        """Check for evidence of an annotated nucleus.

        Returns
        -------
        bool
            True for a nucleus record, a per-object mask or a nonzero pixel in the
            dedicated nucleus layer.
        """

        if self.nucleus_objects or self.nucleus_object_masks:
            return True
        layer = self.layers.nucleus_mask_layer
        return layer is not None and bool(np.any(np.asarray(layer.data)))

    def withdraw_no_nuclei_statement_beside_a_nucleus(self) -> bool:
        """Clear an absence declaration contradicted by a nucleus.

        Returns
        -------
        bool
            True when the declaration was withdrawn. The package writer rejects the
            contradiction.
        """

        if self.confirmed_no_nuclei and self.holds_a_nucleus():
            self.confirmed_no_nuclei = False
            return True
        return False

    def clear_object_annotation_state(self) -> None:
        """Clear objects, contours, active IDs and the projection edit restriction."""
        self.object_store.clear()
        self.cilium_polylines = ()
        self.nucleus_fit_points_by_id.clear()
        self.selection.set_active_nucleus_object(None)
        self.selection.set_active_cilium(None)
        self.object_backed_projection_read_only = False

    def fit_points_for(
        self, target: str, instance_id: int
    ) -> tuple[tuple[float, float], ...] | None:
        """Return the stored contour fit points of a nucleus instance, or ``None``.

        Only nuclei have fit points (``nucleus_fit_points_by_id``). Cilium
        centerlines are derived from the mask during measurement.

        Parameters
        ----------
        target : str
            Must be ``"nucleus"``.
        instance_id : int
            Nucleus identifier.

        Returns
        -------
        tuple[tuple[float, float], ...] | None
            The ``(row, col)`` points, or ``None`` when the nucleus has none.

        Raises
        ------
        ValueError
            If ``target`` is not ``"nucleus"``, including ``"cilium"``.
        """
        if target == "nucleus":
            stored = self.nucleus_fit_points_by_id.get(int(instance_id))
            if stored is None:
                return None
            return tuple((float(row), float(col)) for row, col in stored)
        raise ValueError(f"Unknown target: {target}")
