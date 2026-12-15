"""Channel role behavior for the sample-loader section."""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtWidgets import (
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from ciliascope.knowledge.channels.roles import (
    marker_id_for_role as _default_marker_id_for_role,
)
from ciliascope.knowledge.channels.roles import (
    CHANNEL_ROLE_IDS,
    marker_can_carry_role,
    sole_channel_for_role,
    resolve_channel_markers,
    role_id_for_marker,
)
from ciliascope.batch.field_plan import channel_stains_in_order
from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.io.folder_channel_stains import FOLDER_CHANNEL_STAIN_SOURCE
from ciliascope.io.source.stain_corrections import (
    file_name_stains,
    is_contested_inferred_stain,
    stains_read_from_file_names,
)
from ciliascope.io.formats.annotation_yaml import (
    AnnotationYamlMalformed,
    read_annotation_manifest,
)
from ciliascope.io.source.channel_naming import (
    NoMatchingConvention,
    _resolve_convention_for,
)
from ciliascope.io.source.channel_role_patching import (
    apply_annotation_manifest_roles_to_loaded_sample,
    resolve_role_conflicts,
)
from ciliascope.io.source.loaders import (
    channel_layer_name,
    packed_channel_signature,
)
from ciliascope.knowledge.markers import (
    UNKNOWN_STAIN_MARKER_ID,
    MarkerLibraryEntry,
    is_measurement_marker,
    is_segmentation_target_marker,
)
from ciliascope.knowledge.channels.input_bindings import (
    CILIUM_ROLE_ID,
    CILIUM_ROLE_NEEDS_A_CILIUM_STAIN,
    CiliumModelChannel,
    cilium_channel_name_after_role_choice,
    cilium_channel_name_kept,
    cilium_channel_name_to_record,
    cilium_role_choice_applies,
    cilium_model_channel_refusal,
    cilium_model_stain_caveat,
    is_cilium_stain,
)
from ciliascope.contracts.mask_schemas import CILIUM_INSTANCE
from ciliascope.numerics.intensity.saturation import ChannelClippingShare, channel_clipping_share
from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.dock_layout import allow_narrow_width
from ciliascope_napari.shared.chrome.dock_stylesheet import (
    set_button_role,
)
from ciliascope_napari.shared.copy.failure_text import user_facing_failure
from ciliascope_napari.shared.overlays.mask_layer_styling import (
    build_cilium_mask_colormap,
    cilium_display_marker,
)
from ciliascope_napari.shared.viewer.sample_layers import (
    compute_contrast_limits,
)
from ciliascope_napari.shared.viewer.viewer_layer_controller import (
    LayerTransaction,
)
from ciliascope.io.source.stain_sources import stain_source_tag
from ciliascope_napari.shared.copy.wrapping import breakable
from ciliascope_napari.surfaces.load.widgets.channel_file_row import (
    NEW_MARKER_CHOICE,
    UNSETTLED_ROW_TEXT,
    ChannelFileRow,
    channel_file_label,
)
from ciliascope_napari.surfaces.load.widgets.unassigned_channel_row import UnassignedChannelRow

_LOG = logging.getLogger("ciliascope_napari")


def cilium_model_row_text(
    channel_index: int,
    marker_id: str | None,
    resolved: CiliumModelChannel,
    library: Any,
    *,
    named_channel_index: int | None,
    supported_markers: Sequence[str] | None = None,
) -> str | None:
    """The line under one channel's dropdowns saying what the cilium model does with it.

    The channel the model reads carries the sentence that the model's
    accuracy on the stain is not characterized when the stain is not among the
    ones it was trained on, and nothing otherwise. While several cilium
    stains leave the channel unsettled, each of them says what settles it; a named
    channel that carries no cilium stain says the same. ``None`` for every
    other channel.
    """

    if resolved.assignment is not None:
        if channel_index == resolved.assignment.index:
            caveat = cilium_model_stain_caveat(
                resolved,
                library,
                supported_markers=supported_markers,
            )
            return caveat
        return None
    if resolved.reason == "several_cilium_stains" and is_cilium_stain(marker_id, library):
        return UNSETTLED_ROW_TEXT
    if resolved.reason == "named_channel_not_cilium_stain" and channel_index == named_channel_index:
        return cilium_model_channel_refusal(resolved)
    return None


@dataclass(frozen=True)
class FolderChannelReach:
    """The other images of the open folder a channel assignment for the open image's layout reaches.

    ``others_taking`` are every other image with the same channel files,
    those with saved masks included, which take it in their packages;
    ``others_with_own`` of them have stains named for that image alone,
    which it replaces.
    """

    others_taking: int
    others_with_own: int


@dataclass(frozen=True)
class ImagesLeftAsTheyWere:
    """The other images with saved masks a channel assignment given to the folder did not reach.

    ``found_again`` were saved with channels that cannot be told by the
    image's files, and nobody edited them by hand: the next Find objects
    finds them again with the folder's stains. ``edited`` were saved
    before every channel was kept and edited by hand, which Find objects
    never finds again. ``basal_bodies`` hold
    basal bodies suggested from a centrosome stain the folder's stains
    leave on no channel. ``failed`` holds, for each image whose saved masks
    could not be read or written, the reason.
    """

    found_again: int = 0
    edited: int = 0
    basal_bodies: int = 0
    failed: tuple[str, ...] = ()

    def kept(self) -> int:
        """How many images keep the stains they had.

        Not those whose saved channels cannot be told by their files and
        were never edited: Find objects gives them the folder's stains when
        it runs again.
        """

        return self.edited + self.basal_bodies + len(self.failed)

    def details(self) -> str:
        """Which images kept their stains and why, for the hint's tooltip."""

        parts = []
        if self.edited:
            parts.append(f"{self.edited} saved before every channel was kept and edited by hand")
        if self.basal_bodies:
            parts.append(
                f"{self.basal_bodies} with basal bodies suggested from a centrosome stain"
            )
        if self.failed:
            parts.append(f"{len(self.failed)} could not be written ({self.failed[0]})")
        return "; ".join(parts)


@dataclass(frozen=True)
class FolderChannelStainsPorts:
    """Where the open folder's channel assignment for one channel layout is read and kept.

    Each takes the open image's files: its channel files in channel order,
    or the one OME-TIFF that holds every channel.
    ``of_image`` gives the folder's assignment for the image's layout by
    channel position (markers, and the positions declared not measured);
    ``reach`` says which other images it reaches, ``None`` when no folder
    is open or the image has no channel layout; ``record`` keeps the given
    assignment for the image's layout. ``taken_by_others`` gives the stains
    the folder's other images of the layout take in a folder run, in the
    form ``of_image`` gives (the folder decides this, by the order a folder
    run plans stains in), ``None`` when it cannot be told.
    ``carried_markers`` gives the marker
    definitions the folder's records of the image carry: the lab's own
    markers its stains were named with, which this machine's library may
    lack. It is empty when no folder is open, and ``None`` when a record's
    definitions cannot be used (the dock says why in its footer): the
    image's recorded stains are then not applied, since a marker id would
    be read as a different stain from the one the record named.
    ``cilium_model_channel_of_image`` gives the position of the channel the
    folder's assignment names as the one the cilium model reads, ``None``
    when it names none or the image has saved masks, whose package names
    its own; ``record`` takes that position as its ``cilium_model_channel``
    keyword, and returns the other images with saved masks it left as they
    were (:class:`ImagesLeftAsTheyWere`), or ``None``.
    ``cilium_model_channel_taken_by_others`` gives the position the
    folder's other images of the layout read their cilia on by the
    folder's assignment, whether or not the open image has saved masks
    (``None`` falls back to ``cilium_model_channel_of_image``).
    ``files_of_packaged_image`` gives the files of the open folder image
    when it was opened from its saved masks, whose channels are then the
    package's and carry no file of their own; ``None`` when the image was
    opened from its files, or its package does not hold one channel per
    channel of its layout. ``folder_run_busy`` says whether a folder run is
    going, which writes every image's package: the assignment is not given
    while it does.
    """

    of_image: Callable[[tuple[Path, ...]], tuple[dict[int, str], tuple[int, ...]]]
    reach: Callable[[tuple[Path, ...]], FolderChannelReach | None]
    record: Callable[..., ImagesLeftAsTheyWere | None]
    taken_by_others: Callable[
        [tuple[Path, ...]], tuple[dict[int, str], tuple[int, ...]] | None
    ]
    carried_markers: Callable[[tuple[Path, ...]], tuple[MarkerLibraryEntry, ...] | None] = (
        lambda _paths: ()
    )
    cilium_model_channel_of_image: Callable[[tuple[Path, ...]], int | None] = (
        lambda _paths: None
    )
    cilium_model_channel_taken_by_others: Callable[[tuple[Path, ...]], int | None] | None = None
    files_of_packaged_image: Callable[[], tuple[Path, ...] | None] | None = None
    folder_run_busy: Callable[[], bool] = lambda: False


def _log_display_setting_failure(setting: str, layer: object) -> None:
    """Record a display setting napari refused; the other channels still apply."""
    _LOG.warning(
        "could not apply %s to layer %r",
        setting,
        getattr(layer, "name", layer),
        exc_info=True,
    )


def _channel_indexed_marker_sources(
    assignments: tuple[ChannelAssignment, ...], length: int
) -> tuple[str, ...]:
    """Return a channel-indexed tuple of ``marker_id_source`` strings.

    Indices not present in ``assignments`` get an empty string so the
    parallel-with-marker_ids shape sections work in is preserved.
    """

    sources = ["" for _ in range(length)]
    for assignment in assignments:
        if 0 <= assignment.index < length:
            # ``None`` (a reloaded binding with no known attribution) maps to
            # the same empty string an unassigned channel index carries, so
            # no pill is drawn.
            if assignment.marker_id_source is not None:
                sources[assignment.index] = str(assignment.marker_id_source)
    return tuple(sources)


def _channel_marker_is_resolved(marker_id: str | None) -> bool:
    """Return True when a channel carries a usable biological marker.

    A channel is unresolved (and therefore surfaced in the
    unassigned-channel UI for the annotator to assign) when it has no
    marker (``None``) or carries the ``unknown-stain`` sentinel that the
    loaders attach to channels the active convention or manifest could
    not place. The sentinel is non-bindable, so leaving it in place
    would let an unidentified channel reach export; treating it as
    unresolved keeps the export gate accurate and matches the loader
    contract that the unassigned-channel UI surfaces it by marker_id.
    """

    return marker_id is not None and marker_id != UNKNOWN_STAIN_MARKER_ID


def _bindable_marker_choices(library) -> tuple[tuple[str, str], ...]:
    """``(display_name, marker_id)`` for every marker a channel may be bound to."""

    return tuple(
        (entry.display_name, entry.marker_id) for entry in library if entry.bindable
    )


class SampleLoaderChannelsMixin:
    def _reset_contested_inferred_channels(self) -> None:
        """Reset an inferred measurement-marker channel to unset at load.

        A channel whose marker was inferred by a naming convention and
        whose identity is a measurement marker (centrosome or
        tubulin-network) is *contested*: the convention's positional guess
        is untrustworthy: an acetylated-tubulin channel imaged in the
        third slot inherits the same pericentrin guess, and it would
        export silently mislabeled. Such a channel is cleared to unset so
        the user defines it in the Channels group; a marker the user or a
        cohort manifest confirmed is left untouched. A stain a built-in
        file-name convention read is not cleared either: it is used as
        read, as a folder run reading the same file names uses it, and the
        person changes it on the image when the lab's channel order differs
        (:func:`is_contested_inferred_stain`).

        ``self._contested_channel_paths`` records which channels were reset,
        keyed by path so the record survives channel reindexing and
        persists across rebuilds of the same sample. Once a channel's
        marker is cleared its inferred identity is gone, so without this
        record a later rebuild could not tell a cleared inferred stain
        apart from a channel whose stain was never inferred. The channel
        row and Save use that distinction when asking for a decision.
        """

        layer_paths = self.state.channel_layer_paths or ()
        n_channels = len(self.state.image_layers or ())
        if n_channels == 0 or not layer_paths:
            return
        library = self.state.marker_library()
        marker_ids = list(self.state.channel_marker_ids)
        while len(marker_ids) < n_channels:
            marker_ids.append(None)
        sources = list(
            _channel_indexed_marker_sources(
                self.state.identity.channel_marker_assignments, n_channels
            )
        )
        while len(sources) < n_channels:
            sources.append("")

        # Packages and working copies record a channel declared not measured
        # as unknown-stain with deferred_contested set. The flag records the
        # declaration, not evidence that a stain was inferred.
        deferred_flags = [False] * n_channels
        channels = self.state.channels
        if channels is not None:
            for assignment in channels.assignments:
                if 0 <= assignment.index < n_channels:
                    deferred_flags[assignment.index] = assignment.deferred_contested

        for index in range(min(n_channels, len(layer_paths))):
            path = Path(layer_paths[index])
            marker_id = marker_ids[index]
            source = sources[index]
            if deferred_flags[index]:
                self._acknowledged_unidentified_paths.add(path)
                if source == FOLDER_CHANNEL_STAIN_SOURCE:
                    self._folder_not_measured_paths.add(path)
            elif is_contested_inferred_stain(
                marker_id,
                source,
                library,
                read_by_file_name_convention=self.state.stains_read_from_file_names,
            ):
                # A freshly-inferred measurement identity the user has not
                # confirmed: defer it to the user.
                self._contested_channel_paths.add(path)
            elif (
                self.state.stains_read_from_file_names
                and source == "inferred"
                and _channel_marker_is_resolved(marker_id)
            ):
                # A stain read from the file name is used as read, whatever
                # an earlier opening of the same file recorded for it. A
                # channel the file names give no stain keeps a recorded
                # declaration that it is not measured.
                self._contested_channel_paths.discard(path)
                self._acknowledged_unidentified_paths.discard(path)
            elif source == "inferred" and is_segmentation_target_marker(
                marker_id, library
            ):
                # Re-inferred as a segmentation marker (e.g. after a
                # convention change): it self-checks, so it is no longer
                # contested.
                self._contested_channel_paths.discard(path)
                self._acknowledged_unidentified_paths.discard(path)
            elif source in ("user_confirmed", "cohort_manifest"):
                # The user or a cohort manifest defined it: honor the choice.
                self._contested_channel_paths.discard(path)
                self._acknowledged_unidentified_paths.discard(path)

        changed = False
        for index in range(min(n_channels, len(layer_paths))):
            path = Path(layer_paths[index])
            if (
                path in self._contested_channel_paths
                or path in self._acknowledged_unidentified_paths
            ) and marker_ids[index] is not None:
                marker_ids[index] = None
                sources[index] = ""
                changed = True
        if changed:
            self.state.set_channels_from_marker_ids(
                tuple(marker_ids), marker_id_sources=tuple(sources)
            )
            self.state.identity.update_channel_marker_assignments(
                self.state.channels.assignments
                if self.state.channels is not None
                else ()
            )

    def _note_file_channel_names(self, loaded: Any) -> None:
        """Keep the name an opened image's own metadata gives each of its channels.

        An OME-TIFF names its channels. A name that names a known stain
        gives the channel that stain; one that names none still tells the
        channels apart, so each channel row is titled with it and the
        channel is named in that row. Nothing is kept for a file kind that
        names no channels.
        """

        image = tuple(Path(path) for path in (getattr(loaded, "source_paths", ()) or ()))
        names = getattr(loaded, "channel_names", None)
        layer_paths = tuple(
            Path(path) for path in (getattr(loaded, "channel_layer_paths", None) or ())
        )
        # The channels in the order the image was opened with: the position
        # a record of the image's stains counts from, whatever channel is
        # skipped afterwards.
        self._opened_channel_paths = (image, layer_paths)
        if names is None or len(names) != len(layer_paths):
            self._file_channel_names_by_image.pop(image, None)
            return
        self._file_channel_names_by_image[image] = dict(
            zip(layer_paths, names, strict=True)
        )

    def _opened_position(self, channel_index: int) -> int:
        """The position channel ``channel_index`` had among the open image's channels as opened.

        Skipping a channel moves the ones after it up by one among the
        channels shown, while the image's files still hold it. What is
        recorded for the image (a stain, a channel not measured, the channel
        the cilium model reads) is keyed by the position in the files, so
        that it names the same channel when the image is opened again and
        when a folder run reads the record. Equal to ``channel_index`` while
        no channel was skipped.
        """

        image, opened = vars(self).get("_opened_channel_paths") or ((), ())
        path = self._channel_path(channel_index)
        if (
            path is None
            or image != tuple(Path(p) for p in (self.state.identity.source_paths or ()))
            or path not in opened
        ):
            return channel_index
        return opened.index(path)

    def _file_channel_names_of_open_image(self) -> dict[Path, str | None]:
        """Channel layer path to the name the open image's metadata gives the channel."""

        image = tuple(Path(path) for path in (self.state.identity.source_paths or ()))
        return self._file_channel_names_by_image.get(image, {})

    def _channel_is_described_by_its_file(self, channel_index: int) -> bool:
        """Whether the open image's own metadata lists the channel at ``channel_index``."""

        path = self._channel_path(channel_index)
        return path is not None and path in self._file_channel_names_of_open_image()

    def _channel_is_contested(self, channel_index: int) -> bool:
        """Whether an inferred measurement stain was left for the person to name."""

        layer_paths = self.state.channel_layer_paths or ()
        if not (0 <= channel_index < len(layer_paths)):
            return False
        return Path(layer_paths[channel_index]) in self._contested_channel_paths

    def refresh_marker_choices(self) -> None:
        """Offer the marker library as it is now, after a marker was declared or edited in Settings.

        Each channel row's Marker dropdown and each unassigned channel's
        dropdown is refilled from the library while every channel keeps its
        binding, and the channels are recoloured, since an edited marker can
        carry a new colour map. Nothing is bound or unbound here.
        """

        if not self.state.image_layers:
            return
        bound = self.state.channel_marker_ids
        choices = _bindable_marker_choices(self.state.marker_library())
        for channel_index, row in self.channel_file_rows.items():
            row.set_marker_choices(
                choices,
                bound_marker_id=bound[channel_index] if channel_index < len(bound) else None,
            )
        self._populate_unassigned_channel_rows()
        self._apply_role_colormaps_to_all_layers()

    def _channel_clipping_cache(self) -> dict[int, tuple[weakref.ref, ChannelClippingShare | str]]:
        """Each read channel's clipping, keyed by the id of the array it was read from.

        The value is the share, or the reason the channel's values could not
        be judged at all (an empty channel, a value that is not finite). The
        weak reference to the array tells a live entry from one whose id a
        later array reuses.
        """

        return vars(self).setdefault("_channel_clipping_shares", {})

    def _channel_clipping(self, data: object) -> ChannelClippingShare | str:
        """``data``'s clipping, read once per loaded array and cached."""

        cache = self._channel_clipping_cache()
        entry = cache.get(id(data))
        if entry is not None and entry[0]() is data:
            return entry[1]
        try:
            value: ChannelClippingShare | str = channel_clipping_share(np.asarray(data))
        except ValueError as error:
            value = str(error)
        cache[id(data)] = (weakref.ref(data), value)
        return value

    def _show_channel_clipping(self) -> None:
        """Show on each channel row whether its channel clipped in this image.

        A channel is read once per loaded array, which takes about 25 ms for
        a 2048 x 2048 16-bit plane and 110 ms for a 4096 x 4096 one. The read
        runs on the UI thread: on a worker it would hold the dock open, since
        closing the dock waits for every background worker to finish. Rows are
        rebuilt on every role or marker change; those rebuilds read the cache.
        """

        cache = self._channel_clipping_cache()
        layers = self.state.image_layers or ()
        live_ids = {id(getattr(layer, "data", None)) for layer in layers}
        for key in [key for key, (ref, _value) in cache.items() if ref() is None or key not in live_ids]:
            del cache[key]
        for channel_index, row in self.channel_file_rows.items():
            data = getattr(layers[channel_index], "data", None) if channel_index < len(layers) else None
            row.show_clipping(None if data is None else self._channel_clipping(data))

    def populate_channel_markers(self) -> None:
        """Rebuild the per-channel rows from current state.

        Each loaded channel gets a file label, a role and a marker.
        Keep explicit marker overrides when roles change. The cilium
        role follows the model's input channel, so two cilium stains
        can coexist without making competing claims on the role.

        Nucleus and Basal body remain on a channel whose stain can carry
        them, unless another channel's canonical marker claims the role.
        Retention follows loaded layers through channel removal; new
        layers derive their roles from the image's stored stains.
        """
        layers = self.state.image_layers or ()
        previous_layers = getattr(self, "_role_channel_layers", ())
        if layers and not any(
            layer is previous for layer in layers for previous in previous_layers
        ):
            # New image layers take their declarations from the records being
            # opened, including when these same channel files were visited before.
            self._forget_channel_declarations(self.state.channel_layer_paths or ())
        prior_roles = {
            role_id: next(
                (
                    index for index, layer in enumerate(layers)
                    if layer is previous_layers[old_index]
                ),
                None,
            )
            for role_id, old_index in self._role_selection.items()
            if old_index is not None and 0 <= old_index < len(previous_layers)
        }
        self._role_channel_layers = tuple(layers)
        for row in self.channel_file_rows.values():
            self.channel_group_layout.removeWidget(row)
            # Deletion is deferred to the event loop; until then a row that
            # is merely removed from the layout stays a visible child of the
            # group, painted at the origin over whatever the rebuild lays
            # out there. Detach it now.
            row.hide()
            row.setParent(None)
            row.deleteLater()
        for spacer in self._role_row_spacers:
            self.channel_group_layout.removeItem(spacer)
        self._role_row_spacers.clear()
        self.channel_file_rows.clear()
        self._role_selection.clear()
        self._role_sources.clear()
        self._channel_marker_overrides.clear()
        self._cilium_role_refused_channel = None
        self.role_conflict_banner.setVisible(False)
        self.role_demote_banner.setVisible(False)
        self.role_demote_banner.setText("")

        if not layers:
            # Keep the Channels group visible so its convention controls
            # stay reachable before a sample is loaded; only the
            # per-channel rows are absent until channels exist.
            self.channel_group.setVisible(True)
            self._refresh_channel_identity_correction_button()
            # Hide the overlay caption too: with no channels loaded it would
            # otherwise assert an overlay origin for a sample that is gone
            # (e.g. after every channel layer is removed).
            self._update_overlay_channels_caption()
            return

        # Defer any inferred measurement-marker channel to the user before
        # reading state, so the rebuilt rows and the derived state both
        # reflect the contested channel as unset.
        self._reset_contested_inferred_channels()

        n_channels = len(layers)
        layer_paths = self.state.channel_layer_paths or ()
        incoming_marker_ids = self.state.channel_marker_ids
        incoming_sources = _channel_indexed_marker_sources(
            self.state.identity.channel_marker_assignments, n_channels
        )
        library = self.state.marker_library()

        rendered_role_ids = {
            role_id
            for role_id, _label, min_channels in self._ROLE_AXIS_ORDER
            if n_channels >= min_channels
        }

        # For roles assigned by canonical marker, keep the first match
        # and report any competing channel in the demotion banner.
        for role_id in rendered_role_ids:
            self._role_selection[role_id] = None
            self._role_sources[role_id] = ""
        demoted: list[tuple[str, int]] = []
        for channel_index, marker_id in enumerate(incoming_marker_ids):
            if marker_id is None:
                continue
            role_id = role_id_for_marker(marker_id)
            if role_id == CILIUM_ROLE_ID:
                continue
            if role_id is None or role_id not in rendered_role_ids:
                # A bindable marker that is not any role's canonical
                # fluorophore (e.g. acetylated-tubulin on a cilium
                # channel) is an explicit per-channel override the user
                # confirmed; preserve it so a role-driven sync does not
                # overwrite it with the role's canonical marker.
                if channel_index < len(incoming_sources) and (
                    incoming_sources[channel_index] == "user_confirmed"
                ):
                    self._channel_marker_overrides[channel_index] = marker_id
                continue
            if self._role_selection.get(role_id) is not None:
                demoted.append((role_id, channel_index))
                continue
            self._role_selection[role_id] = channel_index
            if channel_index < len(incoming_sources):
                self._role_sources[role_id] = incoming_sources[channel_index]
        if CILIUM_ROLE_ID in rendered_role_ids:
            settled = self.state.cilium_model_channel().assignment
            if settled is not None and 0 <= settled.index < n_channels:
                self._role_selection[CILIUM_ROLE_ID] = settled.index
                self._role_sources[CILIUM_ROLE_ID] = incoming_sources[settled.index] if (
                    settled.index < len(incoming_sources)
                ) else ""

        # Only an existing role may follow a non-canonical stain. A role
        # read from its own marker, or the channel the cilium model reads,
        # takes precedence. Every retained role is checked against the
        # stain left on its channel after inferred identities are cleared.
        for role_id, channel_index in prior_roles.items():
            if (
                role_id == CILIUM_ROLE_ID
                or role_id not in rendered_role_ids
                or channel_index is None
                or channel_index >= len(incoming_marker_ids)
                or self._role_selection.get(role_id) is not None
                or channel_index in self._role_selection.values()
                or not marker_can_carry_role(
                    incoming_marker_ids[channel_index], role_id, library
                )
            ):
                continue
            self._role_selection[role_id] = channel_index
            self._role_sources[role_id] = incoming_sources[channel_index]

        # A role still unset follows the image's only stain that can carry
        # it (a lone Hoechst channel is the nucleus channel), so a reopened
        # image shows the role its stains imply without storing it.
        for role_id in sorted(rendered_role_ids - {CILIUM_ROLE_ID}):
            if self._role_selection.get(role_id) is not None:
                continue
            channel_index = sole_channel_for_role(
                incoming_marker_ids,
                role_id,
                library,
                taken=frozenset(
                    index for index in self._role_selection.values() if index is not None
                ),
            )
            if channel_index is None:
                continue
            self._role_selection[role_id] = channel_index
            self._role_sources[role_id] = (
                incoming_sources[channel_index] if channel_index < len(incoming_sources) else ""
            )

        display_names: list[str] = []
        for channel_index, layer in enumerate(layers):
            if channel_index < len(layer_paths):
                display_names.append(layer_paths[channel_index].name)
            else:
                display_names.append(getattr(layer, "name", f"Channel {channel_index}"))

        marker_choices = _bindable_marker_choices(library)

        # Map each rendered channel back to the role it currently holds
        # (the inverse of ``_role_selection``) so the row's role dropdown
        # opens on the channel's assigned role.
        role_by_channel: dict[int, str] = {
            channel: role
            for role, channel in self._role_selection.items()
            if channel is not None
        }

        self._setting_role_selection = True
        self._setting_channel_override_selection = True
        try:
            for channel_index, display_name in enumerate(display_names):
                if channel_index > 0:
                    # Daylight between channel rows so the boundary
                    # between consecutive channels reads at a glance.
                    spacer = QSpacerItem(
                        0,
                        6,
                        QSizePolicy.Minimum,
                        QSizePolicy.Fixed,
                    )
                    self.channel_group_layout.addItem(spacer)
                    self._role_row_spacers.append(spacer)
                is_contested = self._channel_is_contested(channel_index)
                row = ChannelFileRow(
                    channel_index=channel_index,
                    filename=display_name,
                    marker_choices=marker_choices,
                    unassigned_label=(
                        "Other marker"
                        if is_contested
                        else "Not identified"
                        if self._channel_is_described_by_its_file(channel_index)
                        else "No marker"
                    ),
                    unidentified_choice=(
                        ("Not measured", UNKNOWN_STAIN_MARKER_ID)
                        if is_contested
                        or self._channel_is_acknowledged_unidentified(channel_index)
                        or self._file_reads_measurement_stain(channel_index)
                        else None
                    ),
                    parent=self.channel_group,
                )
                assigned_role = role_by_channel.get(channel_index)
                if assigned_role is not None:
                    role_idx = row.role_combo.findData(assigned_role)
                    if role_idx >= 0:
                        row.role_combo.setCurrentIndex(role_idx)
                current_marker = (
                    incoming_marker_ids[channel_index]
                    if channel_index < len(incoming_marker_ids)
                    else None
                )
                if current_marker is not None:
                    marker_idx = row.marker_combo.findData(current_marker)
                    if marker_idx >= 0:
                        row.marker_combo.setCurrentIndex(marker_idx)
                elif self._channel_is_acknowledged_unidentified(
                    channel_index
                ):
                    # Keep the declaration visible when the channel row is rebuilt.
                    disclaim_idx = row.marker_combo.findData(UNKNOWN_STAIN_MARKER_ID)
                    if disclaim_idx >= 0:
                        row.marker_combo.setCurrentIndex(disclaim_idx)

                row.role_combo.currentIndexChanged.connect(
                    lambda _idx, i=channel_index: self._on_channel_role_changed(i)
                )
                row.marker_combo.currentIndexChanged.connect(
                    lambda _idx, i=channel_index: self._on_channel_override_changed(i)
                )
                # A channel the file's own metadata lists that carries no
                # stain is named in this row, so the row also offers what a
                # channel file without a stain is offered: leaving it out.
                row.offer_skip(
                    self._channel_is_described_by_its_file(channel_index)
                    and not is_contested
                    and not _channel_marker_is_resolved(current_marker)
                )
                row.skip_button.clicked.connect(
                    lambda _checked=False, i=channel_index: self._skip_channel(i)
                )
                self.channel_group_layout.addWidget(row)
                self.channel_file_rows[channel_index] = row
        finally:
            self._setting_role_selection = False
            self._setting_channel_override_selection = False
        self._show_channel_clipping()
        block = vars(self).get("folder_channel_stains_block")
        if block is not None:
            self.channel_group_layout.removeWidget(block)
            if self.channel_file_rows:
                last_row = self.channel_file_rows[max(self.channel_file_rows)]
                self.channel_group_layout.insertWidget(
                    self.channel_group_layout.indexOf(last_row) + 1, block
                )
            else:
                self.channel_group_layout.addWidget(block)

        # Sync state from the rebuilt selection first so the provenance
        # pill the file-row refresh reads reflects the post-demote,
        # post-override channel markers rather than the raw incoming
        # tuple.
        self._sync_state_from_role_selection()
        self._refresh_role_source_labels()
        self._reapply_channel_role_label_styles()
        if demoted:
            parts: list[str] = []
            for role_id, channel_index in demoted:
                if channel_index < len(display_names):
                    file_name = display_names[channel_index]
                else:
                    file_name = f"channel {channel_index}"
                label = {r: name for r, name, _n in self._ROLE_AXIS_ORDER}.get(role_id, role_id)
                parts.append(f"{label} from {file_name}")
            self.role_demote_banner.setText(
                "The saved image gave one role to several channels; removed "
                f"{'; '.join(parts)}. Check the Roles."
            )
            self.role_demote_banner.setVisible(True)
        self.channel_group.setVisible(True)
        self._refresh_channel_identity_correction_button()
        self._update_overlay_channels_caption()
        self._show_one_control_set_per_channel()
        self.refresh_folder_channel_stains_controls()

    def _update_overlay_channels_caption(self) -> None:
        """Show or hide the RGB-overlay origin caption for the Channels group.

        For a packed-overlay load the caption names the overlay origin and how
        many empty colour planes were dropped, so the intensities are visibly
        flagged as not-raw before measurement. Hidden for every raw load.
        """
        caption = vars(self).get("overlay_channels_caption")
        if caption is None:
            return
        if not self.state.image_layers or not getattr(
            self.state, "overlay_derived", False
        ):
            caption.setVisible(False)
            return
        total = self.state.overlay_source_plane_count
        # The planes the image was opened with: a channel skipped since then
        # is not an empty colour plane.
        image, opened = vars(self).get("_opened_channel_paths") or ((), ())
        live = (
            opened
            if opened
            and image == tuple(Path(p) for p in (self.state.identity.source_paths or ()))
            else self.state.overlay_source_plane_indices or ()
        )
        dropped = (total - len(live)) if total is not None else 0
        text = "Split from a colour overlay: intensities are not raw signal."
        if dropped == 1:
            text += " 1 empty colour plane was left out."
        elif dropped > 1:
            text += f" {dropped} empty colour planes were left out."
        caption.setText(text)
        caption.setVisible(True)

    def _refresh_channel_identity_correction_button(self) -> None:
        button = vars(self).get("correct_channel_identities_button")
        if button is None:
            return
        has_channels = bool(self.state.image_layers)
        button.setEnabled(has_channels)
        if has_channels:
            button.setToolTip(
                "Correct this sample's channel markers without changing naming conventions."
            )
        else:
            button.setToolTip("Load a sample to correct channel identities.")

    def _on_channel_override_changed(self, index: int) -> None:
        if self._setting_channel_override_selection:
            return
        row = self.channel_file_rows.get(index)
        if row is None:
            return
        data = row.marker_combo.currentData()
        if data == NEW_MARKER_CHOICE:
            # Creating a marker is not a choice of marker yet: the list shows
            # what the channel carries until the new marker is saved.
            self._show_marker_choice_of_state(row, index)
            self.create_marker_for_channel(index)
            return
        if data == UNKNOWN_STAIN_MARKER_ID:
            # The user marked the channel "not measured": record the
            # deliberate disclaimer and keep the channel unset. No marker is
            # bound (the channel exports as unknown-stain), so this never
            # fabricates an identity to clear the gate.
            self._mark_channel_not_measured(index)
            return
        # Any real marker (or the leading prompt) supersedes a prior
        # disclaimer on this channel.
        self._acknowledged_unidentified_paths.discard(self._channel_path(index))
        self._folder_not_measured_paths.discard(self._channel_path(index))
        self.apply_channel_marker_override(index, data if isinstance(data, str) else None)

    def _channel_path(self, channel_index: int) -> Path | None:
        """Return the layer path for ``channel_index`` (for set membership),
        or ``None`` when the index is out of range, matching the bounds
        guard on :meth:`_channel_is_contested` and
        :meth:`_channel_is_acknowledged_unidentified`. A ``None`` result is
        harmless at the call site (``set.discard(None)`` is a no-op)."""

        layer_paths = self.state.channel_layer_paths or ()
        if not (0 <= channel_index < len(layer_paths)):
            return None
        return Path(layer_paths[channel_index])

    def _channel_is_acknowledged_unidentified(self, channel_index: int) -> bool:
        layer_paths = self.state.channel_layer_paths or ()
        if not (0 <= channel_index < len(layer_paths)):
            return False
        return Path(layer_paths[channel_index]) in self._acknowledged_unidentified_paths

    def _forget_channel_declarations(self, channel_paths: Sequence[Path]) -> None:
        """Discard remembered choices for channels whose records are being read anew."""

        paths = {Path(path) for path in channel_paths}
        self._acknowledged_unidentified_paths.difference_update(paths)
        self._folder_not_measured_paths.difference_update(paths)
        self._contested_channel_paths.difference_update(paths)

    def _mark_channel_not_measured(self, index: int) -> None:
        """Record that the user deliberately left a channel not measured.

        The channel stops awaiting a stain and exports as ``unknown-stain``.
        Its declaration is saved separately from any inferred stain so it
        remains not measured when opened again.
        """

        layer_paths = self.state.channel_layer_paths or ()
        if not (0 <= index < len(layer_paths)):
            return
        path = Path(layer_paths[index])
        self._acknowledged_unidentified_paths.add(path)
        # Declared for this image: kept in its own record, not the folder's.
        self._folder_not_measured_paths.discard(path)
        marker_ids = list(self.state.channel_marker_ids)
        if index < len(marker_ids) and marker_ids[index] is not None:
            # Neither a stain read from the file nor an unknown-stain
            # sentinel binds a marker after the declaration.
            sources = list(
                _channel_indexed_marker_sources(
                    self.state.identity.channel_marker_assignments, len(marker_ids)
                )
            )
            marker_ids[index] = None
            sources[index] = ""
            self.state.set_channels_from_marker_ids(
                tuple(marker_ids), marker_id_sources=tuple(sources)
            )
            self.state.identity.update_channel_marker_assignments(
                self.state.channels.assignments
                if self.state.channels is not None
                else ()
            )
        self.populate_channel_markers()
        self.channel_marker_assignments_changed.emit()

    def _file_reads_measurement_stain(self, channel_index: int) -> bool:
        """Whether the open image's files read a measurement stain for this channel.

        From the channel file's name, or from the name an OME-TIFF states
        for the channel. Such a channel may be declared not measured, as one
        cleared at load for its inferred measurement stain may, whether or
        not its stain has since been corrected.
        """

        read = self._file_name_stains_of_open_image().get(channel_index)
        return read is not None and is_measurement_marker(read, self.state.marker_library())

    def _on_channel_role_changed(self, channel_index: int) -> None:
        """Apply a role pick on one channel's role dropdown.

        Picking a role binds it to this channel with move semantics: the
        role moves to this channel and is cleared from whichever other
        channel held it before, and any other role this channel held is
        dropped, since a channel shows one role. Picking "No role" clears
        whatever role this channel held. The marker the role implies is
        resolved in ``_sync_state_from_role_selection``, where an explicit
        per-channel marker override wins over the role's canonical marker;
        the Cilium role implies none.

        Role = Cilium names, among the channels declared to carry a cilium
        stain, the one the cilium model reads. On a channel that carries
        none it is not applied
        (:func:`~ciliascope.knowledge.channels.input_bindings.cilium_role_choice_applies`):
        the row's Role returns to what it was, its stain and every name stay
        as they were, and the row says to choose the stain in Marker first.
        An applied choice records in
        ``state.spec_overrides.cilium_bootstrap_channel_index`` what
        :func:`~ciliascope.knowledge.channels.input_bindings.cilium_channel_name_after_role_choice`
        decides: the channel, unless the declared stains alone already read
        it. The rows then show Cilium on whichever channel the model reads,
        so a role the stains overrule (No role on the only cilium stain)
        returns to Cilium and the row's line says the model reads it.
        """
        if self._setting_role_selection:
            return
        row = self.channel_file_rows.get(channel_index)
        if row is None:
            return
        new_role = row.role_combo.currentData()
        new_role_id = new_role if isinstance(new_role, str) else None
        if not cilium_role_choice_applies(
            self.state.channels,
            self.state.marker_library(),
            channel_index=channel_index,
            role_id=new_role_id,
        ):
            self._cilium_role_refused_channel = channel_index
            self._show_roles_on_rows()
            self._refresh_role_source_labels()
            return
        self._cilium_role_refused_channel = None

        for role_id, mapped_channel in list(self._role_selection.items()):
            if mapped_channel == channel_index and role_id != new_role_id:
                self._role_selection[role_id] = None
                self._role_sources[role_id] = ""
        if new_role_id is not None:
            self._role_selection[new_role_id] = channel_index
            self._role_sources[new_role_id] = "user_confirmed"

        # Sync state first so the provenance pill the file-row refresh
        # reads reflects the just-applied selection rather than the prior
        # channel-marker assignments.
        self._sync_state_from_role_selection()
        self._name_cilium_model_channel(
            cilium_channel_name_after_role_choice(
                self.state.channels,
                self.state.marker_library(),
                named_channel_index=self.state.spec_overrides.cilium_bootstrap_channel_index,
                channel_index=channel_index,
                role_id=new_role_id,
            )
        )
        self._show_cilium_role_from_rule()
        self._refresh_role_source_labels()
        self.channel_marker_assignments_changed.emit()

    def _name_cilium_model_channel(self, channel_index: int | None) -> None:
        """Record ``channel_index`` as the channel the cilium model reads on the open image.

        Writes ``state.spec_overrides`` and announces the new overrides on
        :attr:`spec_overrides_changed`, through which the dock refreshes
        every surface that reads the channel (Find cilia, Measure, the mask
        palette, the Masks footer). No-op when the name is unchanged. A
        packed sample's remembered channel map is updated with it.
        """

        current = self.state.spec_overrides
        if current.cilium_bootstrap_channel_index == channel_index:
            return
        overrides = replace(current, cilium_bootstrap_channel_index=channel_index)
        self.state.spec_overrides = overrides
        self._persist_packed_binding()
        self.spec_overrides_changed.emit(overrides)

    def _show_cilium_role_from_rule(self) -> None:
        """Show Cilium on the channel the cilium model reads, and on no other.

        The channel is :meth:`AnnotationState.cilium_model_channel`'s: the
        named channel, else the one carrying ARL13B, else the only cilium
        stain. With none settled no row shows Cilium, and the rows of the
        cilium stains say what settles it. The role dropdowns are set
        without re-entering :meth:`_on_channel_role_changed`.
        """

        if CILIUM_ROLE_ID in self._role_selection:
            settled = self.state.cilium_model_channel().assignment
            target = settled.index if settled is not None else None
            if self._role_selection.get(CILIUM_ROLE_ID) != target:
                self._role_selection[CILIUM_ROLE_ID] = target
                self._role_sources[CILIUM_ROLE_ID] = (
                    "" if target is None else self._channel_marker_source(target)
                )
            if target is not None:
                for role_id, mapped_channel in list(self._role_selection.items()):
                    if role_id != CILIUM_ROLE_ID and mapped_channel == target:
                        self._role_selection[role_id] = None
                        self._role_sources[role_id] = ""
        self._show_roles_on_rows()

    def _show_roles_on_rows(self) -> None:
        """Set each row's role dropdown to the role ``_role_selection`` gives its channel."""

        role_by_channel = {
            mapped_channel: role_id
            for role_id, mapped_channel in self._role_selection.items()
            if mapped_channel is not None
        }
        self._setting_role_selection = True
        try:
            for index, row in self.channel_file_rows.items():
                wanted = row.role_combo.findData(role_by_channel.get(index))
                if wanted >= 0 and row.role_combo.currentIndex() != wanted:
                    row.role_combo.setCurrentIndex(wanted)
        finally:
            self._setting_role_selection = False

    def apply_channel_marker_override(self, index: int, marker_id: str | None) -> None:
        """Give one channel of the open image the stain a person chose.

        The choice holds for this image alone, whether or not a file name
        read the channel's stain; "Use for N other images" gives it to the
        other images of the same channel files. Naming conventions are left
        untouched; dependent sections re-gate through
        ``channel_marker_assignments_changed``.
        """

        layers = self.state.image_layers or ()
        n_channels = len(layers)
        self._cilium_role_refused_channel = None
        if not (0 <= index < n_channels):
            raise IndexError(
                f"channel marker override targets channel {index}, but the "
                f"loaded sample has {n_channels} channel(s). The channel "
                "layer paths and the loaded image layers are expected to "
                "stay aligned; a mismatch here would silently target a "
                "channel that is not loaded."
            )

        marker_ids = list(self.state.channel_marker_ids)
        while len(marker_ids) < n_channels:
            marker_ids.append(None)
        marker_ids[index] = marker_id or None

        sources = list(
            _channel_indexed_marker_sources(
                self.state.identity.channel_marker_assignments,
                n_channels,
            )
        )
        while len(sources) < n_channels:
            sources.append("")
        sources[index] = "user_confirmed" if marker_id else ""

        self.state.set_channels_from_marker_ids(
            tuple(marker_ids),
            marker_id_sources=tuple(sources),
        )
        self.state.identity.update_channel_marker_assignments(
            self.state.channels.assignments if self.state.channels is not None else ()
        )
        # A channel named as the one the cilium model reads stays named only
        # while it carries a cilium stain.
        self._name_cilium_model_channel(
            cilium_channel_name_kept(
                self.state.channels,
                self.state.marker_library(),
                self.state.spec_overrides.cilium_bootstrap_channel_index,
            )
        )
        # The rebuild retains each channel's role only while its stain can
        # carry it and no canonical marker claims that role elsewhere.
        self._apply_layer_names_from_state()
        self._apply_role_colormaps_to_all_layers()
        self.populate_channel_markers()
        # Naming or clearing a channel's stain changes which channels still
        # await one, so the rows for those channels and the group's
        # disclosure are read again from the state.
        self._populate_unassigned_channel_rows()
        self._refresh_channel_group_disclosure()
        packed_binding_persisted = self._persist_packed_binding()
        self.channel_marker_assignments_changed.emit()
        if packed_binding_persisted:
            self.packed_channel_binding_persisted.emit()

    def apply_channel_marker_assignments(
        self,
        assignments: dict[str, str | None],
    ) -> None:
        """Apply filename-keyed marker assignments from the correction dialog."""

        layer_paths = tuple(self.state.channel_layer_paths or ())
        index_by_name: dict[str, int] = {}
        for index, path in enumerate(layer_paths):
            path_obj = Path(path)
            index_by_name[path_obj.name] = index
            index_by_name[str(path_obj)] = index

        for filename, marker_id in assignments.items():
            index = index_by_name.get(str(filename))
            if index is None:
                continue
            self.apply_channel_marker_override(index, marker_id)

    def open_channel_marker_override_dialog(self) -> None:
        """Open the per-sample channel-marker correction dialog."""

        layer_paths = tuple(self.state.channel_layer_paths or ())
        if not layer_paths:
            self._refresh_channel_identity_correction_button()
            return

        from ciliascope_napari.surfaces.load.dialogs.convention_dialogs import (
            ManualChannelRolesDialog,
        )

        filenames = tuple(Path(path).name for path in layer_paths)
        dialog = ManualChannelRolesDialog(
            filenames,
            initial_markers=tuple(self.state.channel_marker_ids),
            parent=self,
        )
        if dialog.exec_():
            self.apply_channel_marker_assignments(dialog.role_assignments())

    def _sync_state_from_role_selection(self) -> None:
        """Apply role and marker choices to the loaded channels.

        If roles conflict, clear the resolved bindings but keep the choices
        visible for correction. Refresh the marker rows and layer names
        from the resolved state so only assigned stains appear as suffixes.
        """
        layers = self.state.image_layers or ()
        n_channels = len(layers)
        if n_channels == 0:
            self.state.set_channels_from_marker_ids(None)
            self.state.identity.update_channel_marker_assignments(())
            self._refresh_channel_marker_rows()
            self._refresh_channel_group_disclosure()
            return

        if self._has_role_conflict_in_selection():
            self.state.set_channels_from_marker_ids(None)
            self.state.identity.update_channel_marker_assignments(())
            self._show_role_conflict_banner()
            self._apply_layer_names_from_state()
            self._refresh_channel_marker_rows()
            self._refresh_channel_group_disclosure()
            return

        self.role_conflict_banner.setVisible(False)
        # Override, then role, then preserved prior marker: the precedence
        # rule lives in ``resolve_channel_markers`` so a headless run applies
        # the same identity decisions.
        marker_ids_out, sources_out = resolve_channel_markers(
            n_channels,
            prior_marker_ids=self.state.channel_marker_ids,
            prior_sources={
                a.index: a.marker_id_source
                for a in self.state.identity.channel_marker_assignments
            },
            role_selection=self._role_selection,
            role_sources=self._role_sources,
            marker_overrides=self._channel_marker_overrides,
            library=self.state.marker_library(),
        )
        for index, marker_id in enumerate(marker_ids_out):
            if _channel_marker_is_resolved(marker_id):
                path = self._channel_path(index)
                self._acknowledged_unidentified_paths.discard(path)
                self._folder_not_measured_paths.discard(path)
                self._contested_channel_paths.discard(path)
        self.state.set_channels_from_marker_ids(
            marker_ids_out, marker_id_sources=sources_out
        )
        self.state.identity.update_channel_marker_assignments(
            self.state.channels.assignments if self.state.channels is not None else ()
        )
        self._apply_layer_names_from_state()
        self._apply_role_colormaps_to_all_layers()
        self._refresh_channel_marker_rows()
        self._refresh_channel_group_disclosure()
        self._persist_packed_binding()

    def _refresh_channel_marker_rows(self) -> None:
        """Show the resolved stains and offer Skip only on unresolved channels."""

        marker_ids = self.state.channel_marker_ids
        for index, row in self.channel_file_rows.items():
            self._show_marker_choice_of_state(row, index)
            marker_id = marker_ids[index] if index < len(marker_ids) else None
            row.offer_skip(
                self._channel_is_described_by_its_file(index)
                and not self._channel_is_contested(index)
                and not _channel_marker_is_resolved(marker_id)
            )
        self._populate_unassigned_channel_rows()

    def _note_stains_read_from_file_names(self, loaded: Any) -> None:
        """Note which of an opened image's stains a built-in filename convention read.

        Runs on every image opened from files, before any stain the run
        folder records is laid over its channels. A channel whose stain the
        convention read carries it as read (``inferred``), and the image is
        marked as holding such stains. The stains an OME-TIFF's own channel
        names name are noted and marked the same way: they were read from
        the file too, and are used as read. A packed file names no plane,
        and is left unmarked.
        """

        source_paths = tuple(getattr(loaded, "source_paths", ()) or ())
        channels = getattr(loaded, "channels", None)
        one_file_per_channel = bool(
            getattr(loaded, "source_plane_indices", None) is None and source_paths
        )
        names_its_channels = getattr(loaded, "channel_names", None) is not None
        read = (
            stains_read_from_file_names(channels)
            if one_file_per_channel or names_its_channels
            else {}
        )
        self._file_name_stains_image = tuple(Path(path) for path in source_paths)
        self._file_name_stains_noted = read
        self.state.stains_read_from_file_names = bool(read)

    def channel_stains_named_for_this_image(self) -> dict[int, str]:
        """The stains a person named for channels of the open image alone, by channel.

        A stain counts when the person chose it (``user_confirmed``) and it
        names a real marker, whether or not a file name read the channel's
        stain. Left out are the channels of an image split from one file
        when the person declared every one of them, because that declaration
        is kept for every image of the same layout, and the channels still
        holding the stain a naming convention a person wrote gave them
        (:meth:`_note_stains_a_written_convention_gave`): the convention
        gives it again when the image is opened, and a stain kept for the
        image alone would stand over a later edit of the convention.
        """

        channels = self.state.channels
        if channels is None:
            return {}
        source_planes = tuple(self.state.overlay_source_plane_indices or ())
        named = {
            assignment.index: assignment.marker_id
            for assignment in channels.assignments
            if assignment.marker_id_source == "user_confirmed"
            and assignment.marker_id
            and assignment.marker_id != UNKNOWN_STAIN_MARKER_ID
        }
        if source_planes and len(named) == len(channels.assignments):
            return {}
        image = tuple(Path(path) for path in (self.state.identity.source_paths or ()))
        from_convention = (
            dict(vars(self).get("_written_convention_stains") or {})
            if vars(self).get("_written_convention_stains_image") == image
            else {}
        )
        return {
            self._opened_position(index): marker
            for index, marker in named.items()
            if from_convention.get(index) != marker
        }

    def _note_stains_a_written_convention_gave(
        self, source_paths: Any, channels: SampleChannels | None
    ) -> None:
        """Keep the stains the open image's channels took from a naming convention a person wrote.

        Such a convention's stains are the choice of whoever wrote it
        (``user_confirmed``), the same source a stain picked for one image
        carries, so they are told apart here: ``channels`` is the image as
        its files were read under the convention, before any stain recorded
        for the folder or the image is laid over it.
        """

        self._written_convention_stains_image = tuple(
            Path(path) for path in (source_paths or ())
        )
        self._written_convention_stains = (
            {}
            if channels is None
            else {
                assignment.index: assignment.marker_id
                for assignment in channels.assignments
                if assignment.marker_id_source == "user_confirmed" and assignment.marker_id
            }
        )

    def _apply_recorded_channel_stains(self, loaded: Any) -> Any:
        """Give an image opened from its files the channel stains recorded for it.

        Runs on every image opened from files. Two records speak of its
        channels: the folder's channel assignment for images with the same
        channel files (:meth:`set_folder_channel_stains_ports`), and what
        was decided for this image alone, kept in the folder's record of an
        image it holds no package of (:meth:`set_field_settings_provider`).
        Which of them a channel takes, over the stain its file gave it, and
        with which source, is settled by
        :func:`~ciliascope.batch.field_plan.channel_stains_in_order`, the
        order a folder run plans the image in; nothing here ranks one
        record against the other. A channel left declared not measured is
        acknowledged as such, and noted as the folder's declaration when
        the folder's record is the one that stands. A recorded position the
        image has no channel at is left out. The channel named as the one
        the cilium model reads is taken onto ``loaded.cilium_model_channel``,
        the image's own over the folder's.
        """

        channels = getattr(loaded, "channels", None)
        source_paths = tuple(getattr(loaded, "source_paths", ()) or ())
        channel_paths = tuple(
            Path(path)
            for path in (getattr(loaded, "channel_layer_paths", None) or source_paths)
        )
        self._forget_channel_declarations(channel_paths)
        # An image opened from its files holds the marker definitions its
        # folder's records carry and no others: none of the image open before.
        self.state.marker_entries = ()
        if channels is None:
            return loaded
        count = len(channel_paths)
        folder_markers: dict[int, str] = {}
        folder_not_measured: set[int] = set()
        own_markers: dict[int, tuple[str, str]] = {}
        own_not_measured: set[int] = set()
        ports = vars(self).get("_folder_channel_stains_ports")
        carried: tuple[MarkerLibraryEntry, ...] = ()
        if ports is not None and source_paths:
            taken = ports.carried_markers(tuple(Path(path) for path in source_paths))
            if taken is None:
                return loaded
            carried = tuple(taken)
        # The image's stains may be named with a lab's own marker that this
        # machine's library lacks; the folder's records carry its definition.
        # The open field holds those definitions as it holds a package's, so
        # the channel lists offer the marker, it is shown and measured as
        # defined, and a package saved from the field carries it on.
        self.state.marker_entries = carried
        # The folder keys an OME-TIFF's layout by the one file, whose
        # channels are its planes; any other image by its channel files.
        layout_paths = (
            tuple(Path(path) for path in source_paths)
            if getattr(loaded, "channel_names", None) is not None
            else channel_paths
        )
        if ports is not None and channel_paths:
            of_folder, of_folder_not_measured = ports.of_image(layout_paths)
            folder_markers = {
                int(index): marker_id
                for index, marker_id in of_folder.items()
                if 0 <= int(index) < count
            }
            folder_not_measured = {
                int(index) for index in of_folder_not_measured if 0 <= int(index) < count
            }
            folder_named = ports.cilium_model_channel_of_image(layout_paths)
            if folder_named is not None and 0 <= folder_named < count:
                loaded.cilium_model_channel = folder_named
        recorded = self._recorded_field_settings(source_paths)
        loaded.basal_body_suggestion_disabled = bool(
            recorded is not None and recorded.basal_body_suggestion_disabled
        )
        if recorded is not None and recorded.cilium_model_channel is not None:
            named = int(recorded.cilium_model_channel)
            if 0 <= named < count:
                loaded.cilium_model_channel = named
        if recorded is not None:
            own_markers = {
                int(key): (marker_id, recorded.channel_marker_sources[key])
                for key, marker_id in recorded.channel_marker_ids.items()
                if 0 <= int(key) < count
            }
            own_not_measured = {
                int(key) for key in recorded.channels_not_measured if 0 <= int(key) < count
            }
        opened = {assignment.index: assignment for assignment in channels.assignments}
        # A channel no record speaks of keeps the assignment it opened
        # with, so the source handed in for it is never read back.
        stains, sources = channel_stains_in_order(
            tuple(getattr(opened.get(index), "marker_id", None) for index in range(count)),
            tuple(
                getattr(opened.get(index), "marker_id_source", None) or "inferred"
                for index in range(count)
            ),
            folder_markers=folder_markers,
            folder_not_measured=folder_not_measured,
            own_markers=own_markers,
            own_not_measured=own_not_measured,
        )
        markers = {
            index: (stains[index], sources[index])
            for index in sorted(set(folder_markers) | set(own_markers))
            if stains[index] is not None
        }
        not_measured = {
            index for index in folder_not_measured | own_not_measured if stains[index] is None
        }
        from_folder = {
            index for index in not_measured if sources[index] == FOLDER_CHANNEL_STAIN_SOURCE
        }
        library = self.state.marker_library()
        # A channel declared not measured carries no stain, whatever its file
        # name read or the folder gave it. It opens in the Channels group
        # as Not measured, including when the file names give it no stain.
        if not markers and not not_measured:
            return loaded
        by_index = {
            assignment.index: assignment
            for assignment in channels.assignments
        }
        for index in not_measured:
            assignment = by_index.get(index)
            by_index[index] = ChannelAssignment(
                index=index,
                marker_id=UNKNOWN_STAIN_MARKER_ID,
                marker_id_source=(
                    FOLDER_CHANNEL_STAIN_SOURCE if index in from_folder else "user_confirmed"
                ),
                display_name="Not measured",
                deferred_contested=True,
                source_plane_index=(
                    assignment.source_plane_index if assignment is not None else None
                ),
            )
        for index, (marker_id, source) in markers.items():
            entry = library.get(marker_id)
            display_name = entry.display_name if entry is not None else marker_id.upper()
            assignment = by_index.get(index)
            by_index[index] = (
                ChannelAssignment(
                    index=index,
                    marker_id=marker_id,
                    marker_id_source=source,
                    display_name=display_name,
                )
                if assignment is None
                else replace(
                    assignment,
                    marker_id=marker_id,
                    marker_id_source=source,
                    display_name=display_name,
                    deferred_contested=False,
                )
            )
        loaded.channels = SampleChannels(
            assignments=tuple(by_index[index] for index in sorted(by_index))
        )
        return loaded

    def set_folder_channel_stains_ports(self, ports: FolderChannelStainsPorts) -> None:
        """Name where the folder's channel assignment for images of one layout is read and kept.

        See :class:`FolderChannelStainsPorts`. Without them the Channels
        group offers no folder assignment.
        """

        self._folder_channel_stains_ports = ports
        self.refresh_folder_channel_stains_controls()

    def channels_not_measured_for_this_image(self) -> tuple[int, ...]:
        """The channels a person declared not measured for the open image alone, by position.

        A declaration the image took from the folder's channel assignment is
        left out: it reaches the image again from the folder.
        """

        layer_paths = self.state.channel_layer_paths or ()
        return tuple(
            self._opened_position(index)
            for index in self.acknowledged_unidentified_channel_indices()
            if index < len(layer_paths)
            and Path(layer_paths[index]) not in self._folder_not_measured_paths
        )

    def _cilium_model_channel_to_give(self) -> int | None:
        """The position the open image names as the one the cilium model reads, ``None`` for none."""

        return self.state.spec_overrides.cilium_bootstrap_channel_index

    def cilium_model_channel_for_this_image(self) -> int | None:
        """The channel the open image records as its own for the cilium model to read.

        What :func:`~ciliascope.knowledge.channels.input_bindings.cilium_channel_name_to_record`
        decides from the open image's stains, the channel its cilium model
        reads, and the name it takes from elsewhere when opened
        (:meth:`_inherited_cilium_model_channel`): ``None`` when that name
        and the stains read the same channel again, the channel otherwise.
        An image left unsettled records ``None`` and so takes the inherited
        name again when it is opened.
        """

        resolved = self.state.cilium_model_channel().assignment
        named = cilium_channel_name_to_record(
            self.state.channels,
            self.state.marker_library(),
            read_channel_index=None if resolved is None else resolved.index,
            inherited_named_index=self._inherited_cilium_model_channel(),
        )
        return None if named is None else self._opened_position(named)

    def _inherited_cilium_model_channel(self) -> int | None:
        """The position the open image takes a cilium-model channel name for from elsewhere.

        The folder's channel assignment for the image's channel layout, or,
        for an image split from the planes of one file that the folder's
        assignment names no channel of, the plane its remembered plane map
        names, as a channel position of the image. ``None`` when neither
        names a channel the image has.
        """

        ports = vars(self).get("_folder_channel_stains_ports")
        paths = self._open_image_channel_paths()
        if ports is not None and paths is not None:
            named = ports.cilium_model_channel_of_image(paths)
            if named is not None or not self.state.overlay_source_plane_indices:
                return named
        source_paths = tuple(self.state.identity.source_paths or ())
        source_planes = tuple(int(plane) for plane in (self.state.overlay_source_plane_indices or ()))
        plane_count = self.state.overlay_source_plane_count
        if not source_paths or not source_planes or plane_count is None:
            return None
        named_plane = self._load_preferences().packed_cilium_model_plane_for_signature(
            packed_channel_signature(source_paths[0], int(plane_count))
        )
        if named_plane is None or int(named_plane) not in source_planes:
            return None
        return source_planes.index(int(named_plane))

    def _channel_assignment_to_give(self) -> tuple[dict[int, str], tuple[int, ...]]:
        """The open image's channel assignment as the folder would keep it, by position.

        Every channel that carries a stain, whether a person chose it, the
        folder already gave it, the file name read it or it was saved with
        the image's masks (a stain read back from a package records no
        source), and every channel declared not measured. The folder's
        record is then the whole layout: it names the cilium-model channel
        among its stains and carries the definition of a lab's own marker
        with it to another machine.
        """

        channels = self.state.channels
        markers = {
            assignment.index: assignment.marker_id
            for assignment in (channels.assignments if channels is not None else ())
            if assignment.marker_id_source
            in (None, "user_confirmed", "inferred", FOLDER_CHANNEL_STAIN_SOURCE)
            and _channel_marker_is_resolved(assignment.marker_id)
        }
        not_measured = tuple(
            index
            for index in self.acknowledged_unidentified_channel_indices()
            if index not in markers
        )
        return markers, not_measured

    def _open_image_channel_paths(self) -> tuple[Path, ...] | None:
        """The open image's files, when its channels have a layout other images can share.

        The channel files, when each channel is one whole file of the
        image; the one file, when it is an OME-TIFF that states its
        channels and every one of them is open; the image's files, when it
        was opened from saved masks that hold every channel of it. ``None`` when a channel was
        skipped, and for planes split from a file that states no channel
        names: such an image has no channel layout to share. Whether the
        files do have a layout is the folder's answer
        (:func:`~ciliascope.io.folder_channel_stains.image_channel_texts`):
        an OME-TIFF that leaves any plane unnamed has none, and nothing is
        offered to the folder from it.
        """

        layer_paths = tuple(Path(path) for path in (self.state.channel_layer_paths or ()))
        source_paths = tuple(Path(path) for path in (self.state.identity.source_paths or ()))
        if len(layer_paths) < 2:
            return None
        ports = vars(self).get("_folder_channel_stains_ports")
        packaged = None if ports is None else ports.files_of_packaged_image
        files = None if packaged is None else packaged()
        if files is not None:
            # An image opened from its saved masks: the package holds every
            # channel of the image in file order, so its channel positions are
            # those of the image's files.
            return files
        if self._open_image_is_one_file_stating_its_channels():
            return source_paths
        if layer_paths != source_paths or self.state.overlay_source_plane_indices:
            return None
        return layer_paths

    def _open_image_is_one_file_stating_its_channels(self) -> bool:
        """Whether the open image is one OME-TIFF with every channel it states open.

        Each channel's position is then the position of its plane in the
        file, which is what the folder's channel record and a folder run
        count from.
        """

        layer_paths = tuple(Path(path) for path in (self.state.channel_layer_paths or ()))
        source_paths = tuple(self.state.identity.source_paths or ())
        planes = tuple(int(plane) for plane in (self.state.overlay_source_plane_indices or ()))
        return (
            len(source_paths) == 1
            and bool(layer_paths)
            and tuple(self._file_channel_names_of_open_image()) == layer_paths
            and planes == tuple(range(len(layer_paths)))
            and self.state.overlay_source_plane_count == len(layer_paths)
        )

    def refresh_folder_channel_stains_controls(self) -> None:
        """Offer the open image's channel stains to the other images with the same channel files.

        The button names how many images it reaches. Why it cannot be
        pressed, and which images kept their own stains once these were
        given, is in its tooltip. With no other
        image of the same channel files there is nothing to offer, and the
        control is hidden.
        """

        block = vars(self).get("folder_channel_stains_block")
        if block is None:
            return
        ports = vars(self).get("_folder_channel_stains_ports")
        paths = self._open_image_channel_paths()
        reach = None if ports is None or paths is None else ports.reach(paths)
        if reach is None or reach.others_taking == 0:
            block.setVisible(False)
            return
        block.setVisible(True)
        markers, not_measured = self._channel_assignment_to_give()
        others = reach.others_taking
        images = f"{others} other image{'s' if others != 1 else ''}"
        # What makes two images alike: their channel files, or the channel
        # names their OME-TIFFs state.
        same = (
            "channel names"
            if self._open_image_is_one_file_stating_its_channels()
            else "channel files"
        )
        button = self.apply_channels_to_folder_button
        button.setText(f"Use for {images}")
        given = vars(self).get("_images_left_as_they_were")
        left = given[1] if given is not None and given[0] == paths else None
        taken_name = (
            ports.cilium_model_channel_taken_by_others
            or ports.cilium_model_channel_of_image
        )
        if ports.folder_run_busy():
            button.setEnabled(False)
            button.setToolTip("Available when the folder run ends.")
        elif not markers and not not_measured:
            button.setEnabled(False)
            button.setToolTip("Name a channel's stain first.")
        elif ports.taken_by_others(paths) == (markers, not_measured) and (
            taken_name(paths) == self._cilium_model_channel_to_give()
        ):
            button.setEnabled(False)
            button.setToolTip(
                left.details()
                if left is not None and left.kept()
                else "These stains are already the folder's."
            )
        else:
            tip = f"Give these stains to the {images} with the same {same}."
            if reach.others_with_own:
                own = reach.others_with_own
                tip += (
                    f" {own} of them {'has' if own == 1 else 'have'} stains named for "
                    f"{'that image' if own == 1 else 'those images'} alone, which "
                    "this replaces."
                )
            button.setEnabled(True)
            button.setToolTip(tip)

    def apply_channel_assignment_to_folder(
        self, *, confirm: Callable[[str], bool] | None = None
    ) -> bool:
        """Give the open image's channel stains to every image of the folder with the same channel files.

        The channel named as the one the cilium model reads goes with them.
        An image whose masks were saved takes them in its package, its masks
        untouched; those whose package cannot be given them by channel
        position are named in the button's tooltip while this image is open. When some of
        the other images have stains named for them alone, those are
        replaced, and ``confirm`` is asked first with a sentence saying so
        (a question dialog by default). Nothing is given while a folder run
        is going.
        Afterwards the open image's decided channels are the folder's
        (``cohort_manifest``), so a later change of the folder's assignment
        reaches it as it reaches the others. Returns whether the assignment
        was recorded.
        """

        ports = vars(self).get("_folder_channel_stains_ports")
        paths = self._open_image_channel_paths()
        reach = None if ports is None or paths is None else ports.reach(paths)
        markers, not_measured = self._channel_assignment_to_give()
        if (
            reach is None
            or reach.others_taking == 0
            or not (markers or not_measured)
            or ports.folder_run_busy()
        ):
            self.refresh_folder_channel_stains_controls()
            return False
        own = reach.others_with_own
        if own:
            question = (
                f"{own} of the {reach.others_taking} other images with these channel "
                f"files {'has' if own == 1 else 'have'} stains named for "
                f"{'that image' if own == 1 else 'those images'} alone. Replace them "
                "with this image's stains?"
            )
            ask = confirm if confirm is not None else self._confirm_replacing_image_stains
            if not ask(question):
                return False
        try:
            left = ports.record(
                paths,
                markers,
                not_measured,
                cilium_model_channel=self._cilium_model_channel_to_give(),
            )
        except (OSError, ValueError) as err:
            self.error_label.setText(
                user_facing_failure("Giving the stains to the folder", err)
            )
            return False
        self._images_left_as_they_were = (
            paths,
            left if isinstance(left, ImagesLeftAsTheyWere) else None,
        )
        channels = self.state.channels
        if channels is not None:
            assignments = tuple(
                replace(assignment, marker_id_source=FOLDER_CHANNEL_STAIN_SOURCE)
                if assignment.index in markers
                else assignment
                for assignment in channels.assignments
            )
            self.state.replace_channels(SampleChannels(assignments=assignments))
            self.state.identity.update_channel_marker_assignments(assignments)
        for index in not_measured:
            channel_path = self._channel_path(index)
            if channel_path is not None:
                self._folder_not_measured_paths.add(channel_path)
        self.populate_channel_markers()
        self.channel_marker_assignments_changed.emit()
        self.refresh_folder_channel_stains_controls()
        return True

    def _confirm_replacing_image_stains(self, question: str) -> bool:
        answer = QMessageBox.question(
            self,
            "Replace stains named for single images",
            question,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _build_folder_channel_stains_block(self) -> None:
        """The control that gives the open image's channel stains to the folder."""

        self.apply_channels_to_folder_button = set_button_role(
            QPushButton("Use for the folder", self), "secondary"
        )
        allow_narrow_width(self.apply_channels_to_folder_button)
        self.folder_channel_stains_block = QWidget(self)
        layout = QVBoxLayout(self.folder_channel_stains_block)
        layout.setContentsMargins(0, tokens.section_stack_gap_px, 0, 0)
        layout.setSpacing(tokens.control_gap_px)
        layout.addWidget(self.apply_channels_to_folder_button)
        allow_narrow_width(self.folder_channel_stains_block)
        self.folder_channel_stains_block.setVisible(False)
        self.channel_group_layout.addWidget(self.folder_channel_stains_block)
        self.apply_channels_to_folder_button.clicked.connect(
            lambda _checked=False: self.apply_channel_assignment_to_folder()
        )
        self.channel_marker_assignments_changed.connect(
            self.refresh_folder_channel_stains_controls
        )

    def create_marker_for_channel(self, index: int) -> None:
        """Create a marker in the person's own markers and give it to channel ``index``.

        Opens the creation dialog Settings › Markers uses
        (:class:`~ciliascope_napari.surfaces.settings.markers.NewMarkerDialog`);
        the new marker is saved with the person's other markers, offered in
        every marker list, and chosen for the channel. Cancelling changes
        nothing.
        """

        from ciliascope_napari.surfaces.settings import markers as marker_settings

        dialog = marker_settings.NewMarkerDialog(parent=self)
        marker_settings.exec_new_marker_dialog(dialog)
        created = dialog.created
        if created is None:
            return
        self.user_markers_changed.emit()
        self._acknowledged_unidentified_paths.discard(self._channel_path(index))
        self._folder_not_measured_paths.discard(self._channel_path(index))
        self.apply_channel_marker_override(index, created.marker_id)

    def reload_marker_choices(self) -> None:
        """Offer the marker library as it now is in every channel's marker list."""

        if not self.state.image_layers:
            return
        self.populate_channel_markers()
        self._populate_unassigned_channel_rows()

    def _create_marker_for_unassigned_channel(self, channel_path: Path) -> None:
        layer_paths = self.state.channel_layer_paths or ()
        for index, path in enumerate(layer_paths):
            if Path(path) == Path(channel_path):
                self.create_marker_for_channel(index)
                return

    def _show_marker_choice_of_state(self, row: ChannelFileRow, index: int) -> None:
        """Put a channel's marker list back on what the channel carries."""

        marker_ids = self.state.channel_marker_ids
        current = marker_ids[index] if index < len(marker_ids) else None
        position = row.marker_combo.findData(current) if current is not None else -1
        if position < 0 and self._channel_is_acknowledged_unidentified(index):
            position = row.marker_combo.findData(UNKNOWN_STAIN_MARKER_ID)
        self._setting_channel_override_selection = True
        try:
            row.marker_combo.setCurrentIndex(max(position, 0))
        finally:
            self._setting_channel_override_selection = False

    def _file_name_stains_of_open_image(self) -> dict[int, str]:
        """The stain each of the open image's channel files' names reads, by channel index.

        Read through the open folder's naming convention when the image is
        one whole file per channel of a folder
        (:func:`~ciliascope.io.source.stain_corrections.file_name_stains`),
        so an image whose stains a person or the folder changed is still
        keyed by what its file names read; otherwise the stains noted when
        the image was opened, which for an OME-TIFF are the ones its own
        channel names name. Empty for an image split from a file that
        states no channel names.
        """

        image = tuple(Path(path) for path in (self.state.identity.source_paths or ()))
        noted = (
            dict(vars(self).get("_file_name_stains_noted") or {})
            if vars(self).get("_file_name_stains_image") == image
            else {}
        )
        if self._file_channel_names_of_open_image():
            # Noted by the position each channel was opened at; a channel
            # skipped since then moved the later ones up.
            return {
                index: noted[self._opened_position(index)]
                for index in range(len(self.state.channel_layer_paths or ()))
                if self._opened_position(index) in noted
            }
        if self.state.overlay_source_plane_indices:
            return {}
        paths = self._open_image_channel_paths()
        convention = getattr(vars(self).get("_folder_survey"), "convention", None)
        if paths is not None and convention is not None:
            return file_name_stains(convention, paths)
        return noted

    def _persist_packed_binding(self) -> bool:
        """Record a complete user-declared channel→marker map for a packed sample.

        Applies to any sample split from the planes of one file (a raw
        channel stack or a colour overlay); a sample loaded one file per
        channel records no source planes and is left alone. The mapping is
        stored under the dataset signature so the next field of
        the same cohort inherits it (declare once). It is persisted only when
        *every* channel of the sample carries a user-confirmed bindable
        marker, which is a complete, deliberate declaration. A field where
        some channels were auto-applied from the cohort mapping
        (``cohort_manifest``) or are still inferred is not a fresh
        declaration: a per-file override on such a field wins for that
        field but must not rewrite the cohort default for the rest of the
        cohort, so nothing is persisted. The plane named as the one the
        cilium model reads is persisted with the map, and a map persisted
        with none named withdraws an earlier name.
        """

        channels = self.state.channels
        source_paths = self.state.identity.source_paths or ()
        source_planes = tuple(self.state.overlay_source_plane_indices or ())
        source_plane_count = self.state.overlay_source_plane_count
        if (
            channels is None
            or not channels.assignments
            or not source_paths
            or not source_planes
            or source_plane_count is None
        ):
            return False
        bindings: dict[int, str] = {}
        for assignment in channels.assignments:
            if (
                assignment.marker_id_source != "user_confirmed"
                or not assignment.marker_id
                or assignment.marker_id == UNKNOWN_STAIN_MARKER_ID
            ):
                # Not a complete fresh declaration (an auto-applied or still
                # inferred channel is present); leave the cohort default as-is.
                return False
            if not 0 <= int(assignment.index) < len(source_planes):
                return False
            bindings[int(source_planes[assignment.index])] = assignment.marker_id
        if not bindings:
            return False
        signature = packed_channel_signature(
            source_paths[0], int(source_plane_count)
        )
        named = self.state.spec_overrides.cilium_bootstrap_channel_index
        named_plane = (
            int(source_planes[named])
            if named is not None and 0 <= named < len(source_planes)
            else None
        )
        self._mutate_preferences(
            lambda prefs: prefs.with_packed_channel_binding(
                signature, bindings, cilium_model_plane=named_plane
            )
        )
        return True

    def _apply_layer_names_from_state(self) -> None:
        """Append the assigned marker ID to each napari channel name.

        Recognised filenames use the sample ID and channel number, or
        just the number with its C prefix if the sample ID is empty.
        Other files keep their basename. Clearing the marker removes
        the suffix in either case.
        """
        layers = self.state.image_layers or ()
        if not layers:
            return
        roles = self.state.channel_marker_ids or tuple(None for _ in layers)
        layer_paths = self.state.channel_layer_paths or ()
        sample_stem = self.state.identity.sample_id or ""
        for channel_index, layer in enumerate(layers):
            if not hasattr(layer, "name"):
                continue
            role = roles[channel_index] if channel_index < len(roles) else None
            if channel_index < len(layer_paths):
                channel_path = layer_paths[channel_index]
            else:
                channel_path = Path(f"channel_{channel_index}")
            layer.name = channel_layer_name(sample_stem, channel_path, role)

    def _has_role_conflict_in_selection(self) -> bool:
        return resolve_role_conflicts(self._role_selection).has_conflict

    def has_role_conflict(self) -> bool:
        """True when two role rows currently point at the same channel.

        Downstream sections that already gate on
        :py:meth:`all_channel_markers_assigned` see the conflict
        indirectly because ``state.channel_roles`` is held as a tuple
        of ``None`` while the conflict persists. This predicate is the
        explicit signal a section can read to render a conflict-aware
        message rather than the generic "assign channel roles" copy.
        """
        return self._has_role_conflict_in_selection()

    def _show_role_conflict_banner(self) -> None:
        by_channel: dict[int, list[str]] = {}
        for role_id, channel_index in self._role_selection.items():
            if channel_index is None:
                continue
            by_channel.setdefault(channel_index, []).append(role_id)
        layers = self.state.image_layers or ()
        layer_paths = self.state.channel_layer_paths or ()
        parts: list[str] = []
        for channel_index, roles_here in sorted(by_channel.items()):
            if len(roles_here) < 2:
                continue
            if channel_index < len(layer_paths):
                file_name = layer_paths[channel_index].name
            elif channel_index < len(layers):
                file_name = getattr(
                    layers[channel_index],
                    "name",
                    f"channel {channel_index}",
                )
            else:
                file_name = f"channel {channel_index}"
            names = {role: label for role, label, _n in self._ROLE_AXIS_ORDER}
            labels = [names.get(role_id, role_id) for role_id in roles_here]
            parts.append(f"{len(labels)} roles on {file_name}: {' and '.join(labels)}.")
        text = " ".join(parts) + " Change one Role." if parts else ""
        self.role_conflict_banner.setText(text)
        self.role_conflict_banner.setVisible(True)

    def _reapply_channel_role_label_styles(self) -> None:
        foreground = self._theme_broker.colors.foreground
        for row in self.channel_file_rows.values():
            row.filename_label.setStyleSheet(f"color: {foreground};")

    def _channel_marker_source(self, channel_index: int) -> str:
        """Return the marker_id_source string recorded for a channel.

        ``None`` (a reloaded binding whose tag is session-only under
        schema version 4) and a missing assignment both map to the empty
        string, so no provenance pill is drawn.
        """

        for assignment in self.state.identity.channel_marker_assignments:
            if assignment.index == channel_index:
                if assignment.marker_id_source is None:
                    return ""
                return str(assignment.marker_id_source)
        return ""

    def _refresh_role_source_labels(self) -> None:
        """Name each channel's file on its row, and say where its stain came from.

        Each channel carrying a cilium stain also says what the cilium model
        does with it (:func:`cilium_model_row_text`).

        The row's title names the channel's number and file, or the name the
        file's own metadata gives the channel, and a short tag beside it says
        where the channel's stain came from
        (:func:`~ciliascope.io.source.stain_sources.stain_source_tag`),
        because one image can take its stains from several places. A channel
        with no stain, or whose stain has no recorded source, shows no tag.
        """

        layer_paths = self.state.channel_layer_paths or ()
        marker_ids = self.state.channel_marker_ids
        sibling_names = [
            layer_paths[index].name if index < len(layer_paths) else row.filename
            for index, row in self.channel_file_rows.items()
        ]
        file_channel_names = self._file_channel_names_of_open_image()
        library = self.state.marker_library()
        resolved = self.state.cilium_model_channel()
        named = self.state.spec_overrides.cilium_bootstrap_channel_index
        planes_of_one_file = self.state.overlay_source_plane_count is not None
        image = tuple(Path(path) for path in (self.state.identity.source_paths or ()))
        from_convention = (
            dict(vars(self).get("_written_convention_stains") or {})
            if vars(self).get("_written_convention_stains_image") == image
            else {}
        )
        from ciliascope.inference.profiles.model_profile_store import (
            cilium_profile_supported_markers,
            default_profile_id,
        )

        prefs_loader = getattr(self, "_load_preferences", None)
        preferred_profile_id = (
            None if prefs_loader is None else prefs_loader().cilium_profile_id
        )
        supported_markers = cilium_profile_supported_markers(
            preferred_profile_id or default_profile_id("cilium")
        )
        for channel_index, row in self.channel_file_rows.items():
            cilium_line = cilium_model_row_text(
                channel_index,
                marker_ids[channel_index] if channel_index < len(marker_ids) else None,
                resolved,
                library,
                named_channel_index=named,
                supported_markers=supported_markers,
            )
            if channel_index == vars(self).get("_cilium_role_refused_channel"):
                cilium_line = CILIUM_ROLE_NEEDS_A_CILIUM_STAIN
            row.cilium_model_label.setText(cilium_line or "")
            row.cilium_model_label.setVisible(cilium_line is not None)
            if channel_index < len(layer_paths):
                basename = layer_paths[channel_index].name
            else:
                basename = row.filename or f"Channel {channel_index}"
            has_marker = channel_index < len(marker_ids) and _channel_marker_is_resolved(
                marker_ids[channel_index]
            )
            source_tag = (
                stain_source_tag(
                    self._channel_marker_source(channel_index) or None,
                    planes_of_one_file=planes_of_one_file,
                    from_written_convention=(
                        from_convention.get(channel_index) == marker_ids[channel_index]
                    ),
                )
                if has_marker
                else None
            )
            # The channel number is the one the per-image overrides count
            # from 0; file names alone (``_dapi``, ``_gfp``) do not say it.
            # A channel the file itself names is titled with that name.
            named_by_file = (
                file_channel_names.get(Path(layer_paths[channel_index]))
                if channel_index < len(layer_paths)
                else None
            )
            row.filename_label.setText(
                breakable(
                    f"Channel {channel_index} · "
                    f"{named_by_file or channel_file_label(basename, sibling_names)}"
                )
            )
            row.filename_label.setToolTip(basename)
            row.show_stain_source(source_tag)

    def all_channel_markers_assigned(self) -> bool:
        """True when every loaded channel carries a marker_id."""
        marker_ids = self.state.channel_marker_ids
        if not marker_ids:
            return False
        return all(r is not None for r in marker_ids)

    def _refresh_channel_group_disclosure(self) -> None:
        """Expand the role editor when a loaded channel needs attention.

        The group reopens itself when a channel still lacks a marker, when
        two roles point at the same channel, or when an unassigned channel
        is unresolved, so the user always sees the row that needs work.
        It never collapses on its own: folding a populated section away is
        the user's call, not the loader's.
        """

        channel_group = vars(self).get("channel_group")
        if channel_group is None:
            return
        if not channel_group.isCheckable():
            return
        needs_attention = (
            not self.all_channel_markers_assigned()
            or self._has_role_conflict_in_selection()
            or self.has_unresolved_unassigned_channels()
        )
        if needs_attention:
            channel_group.setChecked(True)

    def _current_marker_ids_for_resolution(self) -> tuple[str, ...]:
        marker_ids = tuple(
            mid for mid in self.state.channel_marker_ids if mid is not None
        )
        # Tokens fall back to the marker library; if no sample is
        # loaded, include the three role rows' markers so the role-axis
        # defaults render off-the-shelf without a load.
        if not marker_ids:
            marker_ids = tuple(
                marker_id
                for role_id in CHANNEL_ROLE_IDS
                if (marker_id := _default_marker_id_for_role(role_id)) is not None
            )
        return marker_ids

    def _resolved_marker_color_overrides(
        self,
    ) -> dict[str, tuple[float, float, float]]:
        return self._load_preferences().channel_marker_colors_dict()

    def _resolved_marker_colors(self) -> dict[str, tuple[float, float, float]]:
        return self._load_preferences().resolved_channel_marker_colors(
            self._current_marker_ids_for_resolution(),
            library=self.state.marker_library(),
        )

    def _current_marker_colormaps(self) -> dict:
        return tokens.resolve_channel_marker_colormaps(
            self._current_marker_ids_for_resolution(),
            self._resolved_marker_color_overrides(),
            library=self.state.marker_library(),
        )

    def _current_marker_gamma(self) -> dict[str, float]:
        return self._load_preferences().resolved_channel_marker_gamma(
            self._current_marker_ids_for_resolution()
        )

    def _current_marker_contrast_percentiles(
        self,
    ) -> dict[str, tuple[float, float]]:
        return self._load_preferences().resolved_channel_marker_contrast_percentiles(
            self._current_marker_ids_for_resolution()
        )

    def _current_marker_contrast_percentile_overrides(
        self,
    ) -> dict[str, tuple[float, float]]:
        return self._load_preferences().channel_marker_contrast_percentiles_dict()

    def _on_channel_marker_default_preference_changed(
        self,
        marker_id: str,
        field_name: str,
        old_value: object,
        new_value: object,
    ) -> None:
        # The colour and contrast editors live in the Settings Channel
        # display group; this handler is how a preference written there
        # reaches the live layers the loader owns.
        if field_name == "color":
            self._apply_role_colormaps_to_all_layers()
            if marker_id == cilium_display_marker(self.state)[0]:
                self._apply_cilium_mask_palette_if_present()
            self.channel_color_changed.emit(marker_id)
            return
        if field_name == "gamma":
            self._apply_role_gamma_to_all_layers()
            return
        if field_name == "contrast_percentiles":
            self._apply_role_contrast_percentiles_to_all_layers()

    def _layers_with_marker_setting(
        self, resolve_settings: Callable[[], dict]
    ) -> list[tuple[object, object]]:
        """Pair each image layer with its channel marker's display setting.

        ``resolve_settings`` returns the per-marker settings and is only
        called when a sample is loaded. Channels without a marker, beyond
        the loaded layers, or whose marker has no setting are skipped.
        """
        marker_ids = self.state.channel_marker_ids
        layers = self.state.image_layers or ()
        if not marker_ids or not layers:
            return []
        settings = resolve_settings()
        pairs = []
        for layer, marker_id in zip(layers, marker_ids):
            if marker_id is None:
                continue
            setting = settings.get(marker_id)
            if setting is not None:
                pairs.append((layer, setting))
        return pairs

    def _apply_role_colormaps_to_all_layers(self) -> None:
        """Re-apply each channel's marker colormap to its assigned layer."""
        applied = False
        for layer, cmap in self._layers_with_marker_setting(self._current_marker_colormaps):
            try:
                layer.colormap = cmap
            except Exception:
                _log_display_setting_failure("colormap", layer)
                continue
            applied = True
        if applied:
            self._after_marker_colormaps_applied()

    def _apply_role_gamma_to_all_layers(self) -> None:
        """Re-apply each channel marker's display gamma to its layer."""
        for layer, gamma in self._layers_with_marker_setting(self._current_marker_gamma):
            if not hasattr(layer, "gamma"):
                continue
            try:
                layer.gamma = float(gamma)
            except Exception:
                _log_display_setting_failure("gamma", layer)

    def _apply_cilium_mask_palette_if_present(self) -> None:
        """Re-derive the cilium mask palette from the current channel colour.

        Called after a channel colour change or sample load so the
        cilium Labels layer's cyclic palette stays orthogonal to the hue
        of the channel the cilium model reads. No-op when no cilium mask
        layer is live.
        """

        mask_layer = self.state.layers.mask_layer
        if mask_layer is None:
            return
        if self.state.schema is None:
            return
        if self.state.schema.schema_id != CILIUM_INSTANCE.schema_id:
            return
        cilium_marker_id, library = cilium_display_marker(self.state)
        cilium_rgb = self._load_preferences().resolved_channel_marker_colors(
            (cilium_marker_id,), library=library
        ).get(cilium_marker_id)
        if cilium_rgb is None:
            return
        try:
            mask_layer.colormap = build_cilium_mask_colormap(cilium_rgb)
        except Exception:
            return

    def _apply_role_contrast_percentiles_to_all_layers(self) -> None:
        """Recompute contrast limits from each marker's current percentile pair.

        Re-reads the layer's data array each time so the limits track
        the current pixels (rather than holding a stale value from the
        last percentile-change event).
        """
        for layer, pair in self._layers_with_marker_setting(
            self._current_marker_contrast_percentiles
        ):
            data = getattr(layer, "data", None)
            if data is None:
                continue
            try:
                layer.contrast_limits = compute_contrast_limits(
                    np.asarray(data),
                    lo_percentile=float(pair[0]),
                    hi_percentile=float(pair[1]),
                )
            except Exception:
                _log_display_setting_failure("contrast limits", layer)

    def _populate_unassigned_channel_rows(self) -> None:
        """Refresh the unassigned-channel UI from current state.

        A channel is "unassigned" when it carries no marker (``None``)
        or the ``unknown-stain`` sentinel: the state the loaders attach
        to a channel the active convention or manifest could not place
        (a single dropped file, or a channel a manifest does NOT
        enumerate). ``_channel_marker_is_resolved`` is the single
        predicate both this method and ``has_unresolved_unassigned_channels``
        consult so the rendered rows and the export gate never disagree.

        Each unresolved channel renders one ``UnassignedChannelRow``
        wired to ``_on_unassigned_marker_chosen`` and
        ``_on_unassigned_skip``, except a channel the file's own metadata
        lists (an OME-TIFF's channels), which is named in its Role/Marker
        row and still counts as unresolved for the export gate.
        Previously-rendered rows are torn down before the refresh so a
        re-load does not stack stale widgets.
        """

        # Tear down any prior rows so a re-load starts clean.
        for row in self._unassigned_channel_rows:
            self._unassigned_channels_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._unassigned_channel_rows.clear()

        layer_paths = self.state.channel_layer_paths or ()
        roles = self.state.channel_marker_ids
        described_by_file = self._file_channel_names_of_open_image()
        for index, path in enumerate(layer_paths):
            marker_id = roles[index] if index < len(roles) else None
            if _channel_marker_is_resolved(marker_id):
                continue
            if Path(path) in self._contested_channel_paths:
                # An inferred measurement stain is decided in the
                # channel's Role/Marker row.
                continue
            if Path(path) in self._acknowledged_unidentified_paths:
                continue
            if Path(path) in described_by_file:
                # A channel the file's own metadata lists is named in its
                # Role/Marker row, which reads "Not identified" until then.
                continue
            row = UnassignedChannelRow(
                Path(path),
                self.unassigned_channels_container,
                channel_index=index,
                library=self.state.marker_library(),
            )
            row.marker_chosen.connect(self._on_unassigned_marker_chosen)
            row.skip_clicked.connect(self._on_unassigned_skip)
            row.new_marker_requested.connect(self._create_marker_for_unassigned_channel)
            self._unassigned_channels_layout.addWidget(row)
            self._unassigned_channel_rows.append(row)

        self.unassigned_channels_container.setVisible(bool(self._unassigned_channel_rows))
        self._show_one_control_set_per_channel()

    def _show_one_control_set_per_channel(self) -> None:
        """Hide the Role/Marker row of a channel that still awaits its marker.

        A channel without a marker offers a stain, Not measured or Skip in its
        unassigned-channel row; showing its Role/Marker row as well would
        offer the same channel twice. Its row returns once a stain or
        Not measured is chosen.
        """

        awaiting = {row.channel_index for row in self._unassigned_channel_rows}
        for channel_index, row in self.channel_file_rows.items():
            row.setVisible(channel_index not in awaiting)

    def has_unresolved_unassigned_channels(self) -> bool:
        """Return True when at least one genuinely-unidentified channel is
        still awaiting a stain, Not measured or Skip. The sample.yaml export gate
        refuses to write while this returns True.

        Channels declared not measured are settled. An inferred measurement
        stain left for the person to name is checked separately by Save,
        which asks for a stain or a Not measured declaration.
        """

        layer_paths = tuple(self.state.channel_layer_paths or ())
        roles = tuple(self.state.channel_marker_ids)
        unresolved_paths = {
            Path(path)
            for index, path in enumerate(layer_paths)
            if not _channel_marker_is_resolved(
                roles[index] if index < len(roles) else None
            )
            and Path(path) not in self._contested_channel_paths
            and Path(path) not in self._acknowledged_unidentified_paths
        }
        return bool(unresolved_paths)

    def contested_unset_channel_indices(self) -> tuple[int, ...]:
        """Indices whose inferred measurement stains were cleared and remain unnamed.

        Save asks for a stain or a Not measured declaration on these channels.
        """

        layer_paths = self.state.channel_layer_paths or ()
        roles = self.state.channel_marker_ids
        indices: list[int] = []
        for index, path in enumerate(layer_paths):
            if Path(path) not in self._contested_channel_paths:
                continue
            marker_id = roles[index] if index < len(roles) else None
            if marker_id is None:
                indices.append(index)
        return tuple(indices)

    def acknowledged_unidentified_channel_indices(self) -> tuple[int, ...]:
        """Channel indices declared not measured by the image or its folder.

        A declaration from this image or its folder is retained even when
        the file names give the channel no stain. These channels export as
        ``unknown-stain`` and do not await another choice. Undeclared
        channels are not reported here. Naming a stain withdraws the
        declaration, so an identified channel is never reported here.
        """

        layer_paths = self.state.channel_layer_paths or ()
        roles = self.state.channel_marker_ids
        indices: list[int] = []
        for index, path in enumerate(layer_paths):
            channel_path = Path(path)
            if channel_path not in self._acknowledged_unidentified_paths:
                continue
            marker_id = roles[index] if index < len(roles) else None
            if marker_id is None:
                indices.append(index)
        return tuple(indices)

    def acknowledged_unidentified_channel_filenames(self) -> tuple[str, ...]:
        """Filenames of the channels
        :meth:`acknowledged_unidentified_channel_indices` reports, for the
        Save-surface confirmation that they will export as not measured."""

        layer_paths = self.state.channel_layer_paths or ()
        return tuple(
            Path(layer_paths[index]).name
            for index in self.acknowledged_unidentified_channel_indices()
            if index < len(layer_paths)
        )

    def _on_unassigned_marker_chosen(self, channel_path: Path, role: str) -> None:
        """Record the stain or Not measured chosen for an awaiting channel.

        A not-measured declaration follows the channel row's declaration
        path. A stain is a user-confirmed marker assignment. Both replace
        the awaiting row with the channel's Role/Marker row.
        """

        layer_paths = self.state.channel_layer_paths or ()
        try:
            index = next(i for i, p in enumerate(layer_paths) if Path(p) == channel_path)
        except StopIteration:
            return
        if role == UNKNOWN_STAIN_MARKER_ID:
            self._mark_channel_not_measured(index)
            return
        roles = list(self.state.channel_marker_ids or (None,) * len(layer_paths))
        while len(roles) <= index:
            roles.append(None)
        marker_id_for_role = _default_marker_id_for_role(role) or role
        duplicate_index = next(
            (
                role_index
                for role_index, existing_role in enumerate(roles)
                if role_index != index and existing_role == marker_id_for_role
            ),
            None,
        )
        if duplicate_index is not None:
            entry = self.state.marker_library().get(marker_id_for_role)
            stain = entry.display_name if entry is not None else marker_id_for_role
            holder = (
                Path(layer_paths[duplicate_index]).name
                if duplicate_index < len(layer_paths)
                else f"channel {duplicate_index}"
            )
            self.error_label.setText(f"{stain} is already on {holder}.")
            for row in self._unassigned_channel_rows:
                if row.channel_path != channel_path:
                    continue
                row.marker_combo.blockSignals(True)
                row.marker_combo.setCurrentIndex(0)
                row.marker_combo.blockSignals(False)
                break
            self.channel_marker_assignments_changed.emit()
            return
        self.apply_channel_marker_override(index, marker_id_for_role)

    def _on_unassigned_skip(self, channel_path: Path) -> None:
        """The user clicked Skip on a channel that carries no stain.

        The channel's image layer is removed from the viewer and the channel
        leaves the open image's records
        (:meth:`~ciliascope.state.annotation_state.AnnotationState.drop_channel`):
        the channels after it move up one position, each keeping its own
        stain, path and plane. The Skip decision is not persisted to a
        package contract, so re-opening the same image re-surfaces the
        channel. The immutable load-time identity record
        ``identity.source_paths`` is left untouched: Skip is an ephemeral
        edit to the working channel set, not to what was loaded.
        """

        channel_path = Path(channel_path)
        layer_paths = self.state.channel_layer_paths or ()
        try:
            index = next(i for i, p in enumerate(layer_paths) if Path(p) == channel_path)
        except StopIteration:
            return
        named_before = self.state.spec_overrides.cilium_bootstrap_channel_index
        image_layers = list(self.state.image_layers or ())
        if index < len(image_layers):
            self._remove_layer(
                image_layers[index],
                transaction=LayerTransaction.USER_LAYER_EDIT,
                reason="skip unassigned channel",
            )
        if any(Path(p) == channel_path for p in (self.state.channel_layer_paths or ())):
            # Nothing followed the layer out of the viewer (the section is
            # used without a dock that listens for removed layers): take the
            # channel out of the image's records here.
            remaining = tuple(
                layer for position, layer in enumerate(image_layers) if position != index
            )
            self.state.image_layers = remaining or None
            self.state.image_layer = remaining[0] if remaining else None
            self.state.drop_channel(index)
        self._apply_layer_names_from_state()
        self.populate_channel_markers()
        self._populate_unassigned_channel_rows()
        self._refresh_channel_group_disclosure()
        overrides = self.state.spec_overrides
        if overrides.cilium_bootstrap_channel_index != named_before:
            # The channel named as the one the cilium model reads moved up
            # with its channel; the surfaces that read it follow.
            self._persist_packed_binding()
            self.spec_overrides_changed.emit(overrides)
        self.channel_marker_assignments_changed.emit()

    def _skip_channel(self, channel_index: int) -> None:
        """Leave the channel at ``channel_index`` out of the open image, as its row's Skip asks."""

        path = self._channel_path(channel_index)
        if path is not None:
            self._on_unassigned_skip(path)

    def _reapply_annotation_manifest_roles_if_present(self, loaded):
        """Re-derive ``channel_roles_source`` from a co-located
        ``annotation.yaml`` when one exists.

        For samples loaded via a channel-sibling TIFF convention, channel
        files live directly under the sample folder and the manifest sits at
        ``<sample_folder>/annotations/annotation.yaml`` (flat) or
        ``<sample_folder>/annotations/<sample_id>/annotation.yaml``
        (nested). When the manifest enumerates a channel basename, the
        role-source for that channel becomes ``"annotation_yaml"``;
        for the ``nucleus_cilia`` schema the explicit YAML keys also
        override any inferred role; for the ``c00_c01`` schema the
        role value still comes from the active convention's index map
        but the source records the YAML's enumeration authority.
        Channels on disk that the manifest does NOT enumerate keep the
        convention's inferred marker and ``"inferred"`` source
        untouched; the contested-channel reset below then defers an
        inferred measurement marker (the third-channel pericentrin
        guess) to unset for the Channels-group "Other marker" prompt.

        The parsed manifest is stashed on ``self._pending_annotation_manifest``
        so ``_apply_loaded_sample`` can consume it for the annotator-
        claim prompt and the unassigned-channel row enumeration
        without re-reading the file. The reference is cleared when no
        manifest is present so a previous load's manifest does not
        leak into the current state.

        No manifest, an unreadable manifest, or a file outside any
        registered channel-naming convention leaves ``loaded``
        unchanged.
        """

        self._pending_annotation_manifest = None
        if not loaded.source_paths:
            return loaded
        first = loaded.source_paths[0]
        sample_folder = first.parent
        try:
            active_conventions = getattr(self, "_active_conventions_list", None)
            convention_registry = (
                tuple(active_conventions()) if callable(active_conventions) else None
            )
            convention = (
                _resolve_convention_for(first, registry=convention_registry)
                if convention_registry is not None
                else _resolve_convention_for(first)
            )
        except NoMatchingConvention:
            return loaded
        try:
            manifest = read_annotation_manifest(sample_folder)
        except AnnotationYamlMalformed:
            # A malformed manifest is a real on-disk problem the user
            # must resolve. Bubble it to the loader-error UI rather
            # than silently dropping back to convention defaults.
            raise
        if manifest is None:
            return loaded
        self._pending_annotation_manifest = manifest
        return apply_annotation_manifest_roles_to_loaded_sample(loaded, manifest, convention)
