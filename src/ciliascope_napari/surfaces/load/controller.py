"""Threaded orchestration for sample loading and main-thread application."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from inspect import Parameter, signature
from pathlib import Path
from typing import Any
from qtpy.QtCore import (
    QCoreApplication,
    QEventLoop,
    QObject,
    Qt,
    QThread,
    Signal,
    Slot,
)

from ciliascope.batch.field_plan import packed_channel_binding_issue
from ciliascope.contracts.channels import ChannelLayoutBinding
from ciliascope.errors import CiliaScopeError, InputRefusal
from ciliascope.contracts.sample_package_errors import (
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)
from ciliascope.io.formats.annotation_yaml import AnnotationYamlMalformed
from ciliascope.io.source.channel_conventions import (
    builtin_conventions,
    convention_label,
)
from ciliascope.io.source.channel_role_patching import apply_channel_layout_binding
from ciliascope.io.source.convention_detection import (
    survey_tree_under_convention_in_force,
)
from ciliascope.io.source.folder_survey import (
    OME_MULTICHANNELS,
    PACKED_CHANNELS,
    FolderSurvey,
    FovGroup,
    classify_tree,
    survey_ome_tree_from,
    survey_packed_tree_from,
)
from ciliascope.io.calibration.keyence_metadata import KeyenceSidecarMalformed
from ciliascope.io.calibration.leica_metadata import LeicaSidecarMalformed
from ciliascope.io.source.loaders import (
    ChannelSiblingTiffLoader,
    GenericOmeTiffLoader,
    PackedChannelTiffLoader,
    SampleRead,
    find_loader_for,
    ome_tiff_plane_count,
    packed_channel_signature,
    read_fov_group,
    read_single_file_fov_group,
)
from ciliascope.io.package.reader import load_sample_payload
from ciliascope.knowledge.declared_markers import (
    local_declared_markers,
    package_declared_markers,
)
from ciliascope_napari.shared.viewer.sample_layers import LoadedSample, add_sample_layers
from ciliascope_napari.shared.copy.failure_text import user_facing_failure

# The loaders refuse unusable input by raising ``InputRefusal`` with a
# sentence written for the user; the failure helper passes those through on
# its own. The named types here are the package-load refusals that carry
# authored sentences under their own classes: a malformed annotation manifest
# names the file so the annotator can fix it; the package reader's integrity
# and semantic errors name the package and the mismatch. A bare ``ValueError``
# ferried out of a worker is NOT authored: tifffile and numpy raise it with
# programmer vocabulary, and that detail stays in the log.
_LOADER_AUTHORED = (
    AnnotationYamlMalformed,
    SamplePackageIntegrityError,
    SamplePackageSemanticError,
)


def refuse_disagreeing_marker_definitions(package: Any) -> None:
    """Refuse a package carrying a marker definition that differs from this machine's.

    A package carries the definition of each bound marker the built-in
    library lacks. One that defines a marker id differently from this
    machine's marker library means two stains under one name, and the field
    could be neither shown nor saved under either definition, so it is not
    opened; the refusal names both definitions.
    """

    package_dir = package.root_dir if package.root_dir is not None else package.sample_id
    try:
        package_declared_markers(local_declared_markers(), package, package_dir)
    except ValueError as err:
        raise SamplePackageSemanticError(package_path=package_dir, message=str(err)) from err


def _read_package_for_reopening(package_dir: Path):
    payload = load_sample_payload(package_dir)
    refuse_disagreeing_marker_definitions(payload.package)
    return payload


@dataclass(frozen=True)
class _DecodedLoad:
    """A sample read off the UI thread, waiting for its layers.

    ``read`` holds the pixels; the controller thread turns it into image
    layers. ``sibling_loader`` and ``ome_loader`` record which loader family
    produced it, which decides the folder survey an opened file set gets.
    ``convention`` is the naming convention whose stains the channel files
    carry: the picked one when it reads their names, otherwise the one that
    pairs them. ``None`` for a one-file image.
    """

    read: SampleRead
    sibling_loader: bool = False
    ome_loader: bool = False
    convention: Any = None


@dataclass(frozen=True)
class _FolderScan:
    tiffs: tuple[Path, ...]
    kind: str
    survey: FolderSurvey | None = None
    declared_binding_signature: str | None = None


@dataclass(frozen=True)
class _FolderLoad:
    survey: FolderSurvey
    decoded: _DecodedLoad | None
    # The convention the folder was read under, when the one it was opened
    # with read none of its files and another reads every image of it.
    gave_way_to: Any = None


@dataclass(frozen=True)
class _WorkerOutcome:
    value: Any = None
    error: Exception | None = None


class _LoadWorker(QObject):
    completed = Signal(object)
    finished = Signal()

    def __init__(self, operation: Callable[[], Any]) -> None:
        super().__init__()
        self._operation = operation

    @Slot()
    def run(self) -> None:
        try:
            outcome = _WorkerOutcome(value=self._operation())
        except Exception as err:
            outcome = _WorkerOutcome(error=err)
        try:
            self.completed.emit(outcome)
        finally:
            self.finished.emit()


class _LoadCompletion(QObject):
    """Holds the worker's outcome; written on the worker thread.

    The store is a plain attribute assignment delivered through a direct
    connection, so the result does not depend on queued-event delivery.
    The waiting side reads it only after joining the worker thread.
    """

    def __init__(self) -> None:
        super().__init__()
        self.outcome: _WorkerOutcome | None = None

    @Slot(object)
    def accept(self, outcome: _WorkerOutcome) -> None:
        self.outcome = outcome


def _decode_paths(
    paths: tuple[Path, ...],
    *,
    active_conventions: tuple[Any, ...] | None,
    chosen_convention: Any,
) -> _DecodedLoad:
    loader = find_loader_for(paths, channel_conventions=active_conventions)
    if loader is None:
        raise InputRefusal("these files are not images CiliaSCOPE can open")
    sibling_loader = isinstance(loader, ChannelSiblingTiffLoader)
    ome_loader = isinstance(loader, GenericOmeTiffLoader)
    convention = None
    if sibling_loader:
        loader = ChannelSiblingTiffLoader(
            channel_conventions=active_conventions,
            picked_convention=chosen_convention,
        )
        convention = loader.convention_in_force(paths)
    elif ome_loader:
        loader = GenericOmeTiffLoader(channel_conventions=active_conventions)
    return _DecodedLoad(
        read=loader.read(paths),
        sibling_loader=sibling_loader,
        ome_loader=ome_loader,
        convention=convention,
    )


def _scan_folder(
    folder: Path,
    *,
    active_conventions: tuple[Any, ...] | None,
) -> _FolderScan:
    classification = classify_tree(
        folder,
        channel_conventions=active_conventions,
    )
    tiffs = classification.tiffs
    if not tiffs:
        return _FolderScan(tiffs=(), kind="empty")
    if classification.uniformly(GenericOmeTiffLoader.loader_id):
        survey = survey_ome_tree_from(classification)
        signature = None
        if survey.fov_groups:
            path = survey.fov_groups[0].paths[0]
            plane_count = ome_tiff_plane_count(path)
            signature = packed_channel_signature(path, plane_count)
        return _FolderScan(
            tiffs=tiffs,
            kind="ome",
            survey=survey,
            declared_binding_signature=signature,
        )
    if classification.uniformly(PackedChannelTiffLoader.loader_id):
        return _FolderScan(
            tiffs=tiffs,
            kind="packed",
            survey=survey_packed_tree_from(classification),
        )
    return _FolderScan(tiffs=tiffs, kind="siblings")


def _decode_sibling_folder(
    folder: Path,
    *,
    convention: Any,
    active_conventions: tuple[Any, ...] | None = None,
) -> _FolderLoad:
    """Read the first image of ``folder`` under the convention in force for it.

    That is ``convention`` when it groups the folder's files into images,
    otherwise the active convention that reads every image of the folder
    (:func:`~ciliascope.io.source.convention_detection.survey_tree_under_convention_in_force`),
    and the result names the one ``convention`` gave way to.
    """

    survey = survey_tree_under_convention_in_force(
        folder,
        convention,
        builtin_conventions() if active_conventions is None else active_conventions,
    )
    if not survey.fov_groups:
        return _FolderLoad(survey=survey, decoded=None)
    in_force = survey.convention
    read = read_fov_group(survey.fov_groups[0], in_force)
    return _FolderLoad(
        survey=survey,
        decoded=_DecodedLoad(read),
        gave_way_to=None if in_force.name == convention.name else in_force,
    )


def _decode_single_file_folder(
    survey: FolderSurvey,
    *,
    active_conventions: tuple[Any, ...] | None,
    declared_channel_bindings: dict[int, str] | None,
) -> _DecodedLoad:
    resolved_loader_id = (
        GenericOmeTiffLoader.loader_id
        if survey.convention is OME_MULTICHANNELS
        else PackedChannelTiffLoader.loader_id
    )
    read = read_single_file_fov_group(
        survey.fov_groups[0],
        channel_conventions=active_conventions,
        declared_channel_bindings=declared_channel_bindings,
        resolved_loader_id=resolved_loader_id,
    )
    return _DecodedLoad(read)


def _decode_fov(
    survey: FolderSurvey,
    index: int,
    *,
    active_conventions: tuple[Any, ...] | None,
    declared_channel_bindings: dict[int, str] | None,
) -> _DecodedLoad:
    convention = survey.convention
    if convention in (PACKED_CHANNELS, OME_MULTICHANNELS):
        resolved_loader_id = (
            GenericOmeTiffLoader.loader_id
            if convention == OME_MULTICHANNELS
            else PackedChannelTiffLoader.loader_id
        )
        read = read_single_file_fov_group(
            survey.fov_groups[index],
            channel_conventions=active_conventions,
            declared_channel_bindings=declared_channel_bindings,
            resolved_loader_id=resolved_loader_id,
        )
    else:
        read = read_fov_group(survey.fov_groups[index], convention)
    return _DecodedLoad(read)


def _noop_discard_loaded_sample(_loaded: Any) -> None:
    return None


def _default_active_conventions() -> None:
    return None


def _invoke_sample_change_guard(
    guard: Callable[..., object],
    *,
    reason: str,
    continuation: Callable[[], None],
) -> object:
    """Call the guard, passing the continuation only if it accepts one.

    The guard returns a sample-change outcome (``"proceed"``, ``"cancel"`` or
    ``"pending"``), which is handed back unchanged.
    """

    try:
        parameters = tuple(signature(guard).parameters.values())
    except (TypeError, ValueError):
        parameters = ()
    accepts_continuation = not parameters or any(
        parameter.kind is Parameter.VAR_POSITIONAL for parameter in parameters
    ) or sum(
        parameter.kind
        in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters
    ) >= 2
    return guard(reason, continuation) if accepts_continuation else guard(reason)


@dataclass(frozen=True)
class SampleLoaderControllerPorts:
    sample_change_guard: Callable[[str, Callable[[], None]], object]
    clear_convention_detection: Callable[[], None]
    hide_fov_navigator: Callable[[], None]
    sample_load_viewer: Callable[[], object]
    current_marker_colormaps: Callable[[], dict]
    current_marker_gamma: Callable[[], dict[str, float]]
    current_marker_contrast_percentiles: Callable[[], dict[str, tuple[float, float]]]
    active_convention: Callable[[], Any]
    resolve_folder_convention: Callable[[list[Path]], Any | None]
    reapply_annotation_manifest_roles: Callable[[Any], Any]
    retire_previous_sample: Callable[..., None]
    apply_loaded_sample: Callable[[Any], None]
    apply_package_payload: Callable[[Any], bool]
    fail: Callable[[str], None]
    folder_survey: Callable[[], Any]
    set_folder_survey: Callable[[Any | None], None]
    set_fov_index: Callable[[int], None]
    show_fov_navigator: Callable[[Any], None]
    update_fov_navigation_state: Callable[[], None]
    active_conventions: Callable[[], tuple[Any, ...] | None] = (
        _default_active_conventions
    )
    discard_loaded_sample: Callable[[Any], None] = _noop_discard_loaded_sample
    # Returns the stored channel->marker mapping for a packed-overlay dataset
    # signature ({} when none is declared yet), so the second field of a cohort
    # inherits the mapping declared on the first.
    packed_binding_for_signature: Callable[[str], dict[int, str]] = (
        lambda _signature: {}
    )
    # The source plane that mapping names as the one the cilium model reads,
    # ``None`` when it names none.
    packed_cilium_model_plane_for_signature: Callable[[str], int | None] = (
        lambda _signature: None
    )
    # Shows, in the convention list, the convention files were read under
    # when the picked one did not read them.
    show_convention_in_force: Callable[[Any], None] = lambda _convention: None


def _survey_for_loaded_files(
    source_paths: tuple[Path, ...], *, prefix: str, convention,
    single_file_convention=None,
) -> FolderSurvey:
    """One field from the channel files that were opened together.

    ``prefix`` is the field name the loader derived from the files (the
    stem without its channel suffix), so the field's identity matches what
    a folder survey of the same files would assign.
    """

    files = tuple(Path(p) for p in source_paths)
    if len(files) == 1:
        return FolderSurvey(
            folder=files[0].parent,
            convention=single_file_convention or PACKED_CHANNELS,
            fov_groups=(FovGroup(prefix=files[0].stem, paths=files),),
            unmatched=(),
            opened_files=True,
        )
    return FolderSurvey(
        folder=files[0].parent,
        # Without a recognized convention the files are still one field;
        # the packed sentinel says no sibling scan applies to them.
        convention=convention if convention is not None else PACKED_CHANNELS,
        fov_groups=(FovGroup(prefix=prefix, paths=files),),
        unmatched=(),
        opened_files=True,
    )


class SampleLoaderController(QObject):
    """Run file reads in owned worker threads and apply results on Qt's thread."""

    def __init__(self, ports: SampleLoaderControllerPorts) -> None:
        super().__init__()
        self.ports = ports
        self._generation = 0
        self._active_workers: dict[
            int,
            tuple[QThread, _LoadWorker, _LoadCompletion],
        ] = {}

    def _next_generation(self) -> int:
        self._generation += 1
        return self._generation

    def _run_in_worker(
        self,
        operation: Callable[[], Any],
    ) -> _WorkerOutcome:
        """Run one read operation while keeping the GUI paint pipeline live.

        The wait pumps queued events explicitly rather than entering a
        nested event loop. A nested ``QEventLoop.exec`` dispatches
        ``DeferredDelete`` events, so a widget scheduled for deletion
        while a load is in flight (a folder reopen tearing down the
        previous dock) would be destroyed from inside the load call.
        ``processEvents`` leaves deferred deletions queued, and
        ``ExcludeUserInputEvents`` keeps a second click from re-entering
        the load surface mid-load. The worker's outcome arrives through
        a direct connection (an attribute store on the worker thread),
        so completion never depends on queued delivery either.
        """

        completion = _LoadCompletion()
        thread = QThread(self)
        worker = _LoadWorker(operation)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(completion.accept, Qt.DirectConnection)
        worker.finished.connect(thread.quit, Qt.DirectConnection)
        # No worker.deleteLater: the worker is a parentless Python-created
        # QObject, so dropping the last Python reference to it deletes it. A
        # deleteLater would also delete it, on the worker thread as that thread
        # winds down, while the GUI thread drops its reference; the two
        # deletions race and crash the process.
        thread.finished.connect(thread.deleteLater)
        worker_id = id(worker)
        self._active_workers[worker_id] = (thread, worker, completion)
        thread.start()
        app = QCoreApplication.instance()
        try:
            while thread.isRunning():
                if app is not None:
                    app.processEvents(
                        QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                    )
                thread.wait(10)
            thread.wait()
            if completion.outcome is None:
                return _WorkerOutcome(
                    error=RuntimeError("sample-load worker exited without a result")
                )
            return completion.outcome
        finally:
            if thread.isRunning():
                thread.quit()
                thread.wait()
            self._active_workers.pop(worker_id, None)
            completion.deleteLater()

    def _materialize_decoded_load(
        self,
        decoded: _DecodedLoad,
        display_kwargs: dict[str, Any],
    ) -> LoadedSample:
        """Create viewer layers from a decoded read on the controller thread."""

        return add_sample_layers(
            self.ports.sample_load_viewer(),
            decoded.read,
            **display_kwargs,
        )

    def _apply_declared_packed_binding(self, loaded: Any) -> Any:
        """Apply a previously declared channel mapping to a packed load.

        When a mapping for this dataset's signature has been declared (on an
        earlier field of the same cohort), every channel it covers inherits the
        declared marker with ``marker_id_source="cohort_manifest"`` so the
        annotator does not re-tag each field. The plane the mapping names as
        the one the cilium model reads becomes the field's named channel
        (``loaded.cilium_model_channel``). With no stored mapping the
        channels stay inferred and the unassigned-row surface prompts once. A
        stale binding (a marker since removed) is ignored rather than failing
        the load.
        """

        if not loaded.source_paths:
            return loaded
        source_planes = tuple(loaded.source_plane_indices or ())
        source_plane_count = loaded.source_plane_count
        if not source_planes or source_plane_count is None:
            return loaded
        signature = packed_channel_signature(loaded.source_paths[0], source_plane_count)
        physical_bindings = self.ports.packed_binding_for_signature(signature)
        bindings = {
            display_index: physical_bindings[int(source_plane)]
            for display_index, source_plane in enumerate(source_planes)
            if int(source_plane) in physical_bindings
        }
        if not bindings:
            return loaded
        named_plane = self.ports.packed_cilium_model_plane_for_signature(signature)
        try:
            binding = ChannelLayoutBinding(signature=signature, bindings=bindings)
            bound = apply_channel_layout_binding(
                loaded, binding, library=local_declared_markers().library
            )
            if named_plane is not None and named_plane in source_planes:
                bound.cilium_model_channel = source_planes.index(named_plane)
            return bound
        except (ValueError, CiliaScopeError):
            # A stale binding (a marker since removed from the library, or a
            # malformed stored entry) is ignored rather than failing the load
            # or applying a marker the library no longer knows.
            return loaded

    def _apply_manifest_roles_or_fail(self, loaded: Any) -> Any | None:
        try:
            return self.ports.reapply_annotation_manifest_roles(loaded)
        except Exception as err:
            self.ports.discard_loaded_sample(loaded)
            # Manifest-role validation refuses under its own error classes,
            # which the failure helper renders verbatim.
            self.ports.fail(user_facing_failure("Load", err, authored=_LOADER_AUTHORED))
            return None

    def load_paths(self, paths: tuple[Path, ...]) -> None:
        """Resolve a raw-file loader and apply the loaded sample on success."""

        outcome = _invoke_sample_change_guard(
            self.ports.sample_change_guard,
            reason="load files",
            continuation=lambda: self._load_paths_after_guard(paths),
        )
        if outcome == "proceed":
            self._load_paths_after_guard(paths)

    def _load_paths_after_guard(self, paths: tuple[Path, ...]) -> None:
        generation = self._next_generation()
        self.ports.clear_convention_detection()
        active_conventions = self.ports.active_conventions()
        if active_conventions is not None:
            active_conventions = tuple(active_conventions)
        chosen_convention = self.ports.active_convention()
        display_kwargs = {
            "marker_colormaps": self.ports.current_marker_colormaps(),
            "marker_gamma": self.ports.current_marker_gamma(),
            "marker_contrast_percentiles": (
                self.ports.current_marker_contrast_percentiles()
            ),
        }
        outcome = self._run_in_worker(
            lambda: _decode_paths(
                paths,
                active_conventions=active_conventions,
                chosen_convention=chosen_convention,
            )
        )
        if generation != self._generation:
            return
        if outcome.error is not None:
            self.ports.fail(user_facing_failure("Load", outcome.error, authored=_LOADER_AUTHORED))
            return
        decoded: _DecodedLoad = outcome.value
        try:
            loaded = self._materialize_decoded_load(decoded, display_kwargs)
        except Exception as err:
            self.ports.fail(user_facing_failure("Load", err))
            return
        loaded = self._apply_manifest_roles_or_fail(loaded)
        if loaded is None:
            return

        self.ports.hide_fov_navigator()
        if (
            chosen_convention is not None
            and decoded.convention is not None
            and decoded.convention.name != chosen_convention.name
        ):
            # The picked convention read none of these file names; the list
            # shows the one the image was read under.
            self.ports.show_convention_in_force(decoded.convention)
        # Whatever was opened is a folder of one image: the loaded sample's
        # channel files form its single field, keyed on their folder. One
        # packed file carries the packed-channels convention so the load-time
        # preflight scans no siblings; several channel files carry the
        # convention their stains were read under. Without this survey the
        # Find and Measure surfaces would refuse with "no folder" for an
        # image that is plainly open.
        self.ports.set_folder_survey(
            _survey_for_loaded_files(
                loaded.source_paths or tuple(Path(p) for p in paths),
                prefix=loaded.sample_id_suggestion or Path(paths[0]).stem,
                convention=decoded.convention if decoded.sibling_loader else None,
                single_file_convention=(
                    OME_MULTICHANNELS
                    if decoded.ome_loader
                    else None
                ),
            )
        )
        self.ports.set_fov_index(0)
        self.ports.retire_previous_sample(
            skip_layers=loaded.image_layers,
            include_untracked=True,
        )
        try:
            self.ports.apply_loaded_sample(loaded)
        except (LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
            # The pixel-size sidecar probe runs while the loaded sample is
            # applied; a malformed Leica/Keyence sidecar must fail the load
            # with a clear message rather than escaping the load slot
            # unhandled (a partially-written or anisotropic vendor file is a
            # routine real-microscope input).
            self.ports.fail(
                user_facing_failure(
                    "Load",
                    err,
                    authored=(LeicaSidecarMalformed, KeyenceSidecarMalformed),
                )
            )

    def load_package(self, package_dir: Path, *, guard: bool = True) -> bool:
        """Load a sample-package payload and apply it only after a valid read."""

        if guard:
            outcome = _invoke_sample_change_guard(
                self.ports.sample_change_guard,
                reason="reopen a package",
                continuation=lambda: self._load_package_after_guard(package_dir),
            )
            if outcome != "proceed":
                return False
        return self._load_package_after_guard(package_dir)

    def _load_package_after_guard(self, package_dir: Path) -> bool:
        generation = self._next_generation()
        self.ports.clear_convention_detection()
        outcome = self._run_in_worker(lambda: _read_package_for_reopening(package_dir))
        if generation != self._generation:
            return False
        if outcome.error is not None:
            self.ports.fail(user_facing_failure("Load", outcome.error, authored=_LOADER_AUTHORED))
            return False
        self.ports.hide_fov_navigator()
        self.ports.set_fov_index(0)
        return bool(self.ports.apply_package_payload(outcome.value))

    def load_folder(self, folder: Path) -> None:
        """Discover a folder load target and apply it after a successful load."""

        outcome = _invoke_sample_change_guard(
            self.ports.sample_change_guard,
            reason="load a folder",
            continuation=lambda: self._load_folder_after_guard(folder),
        )
        if outcome == "proceed":
            self._load_folder_after_guard(folder)

    def _load_folder_after_guard(self, folder: Path) -> None:
        generation = self._next_generation()
        self.ports.clear_convention_detection()
        active_conventions = self.ports.active_conventions()
        if active_conventions is not None:
            active_conventions = tuple(active_conventions)
        scan_outcome = self._run_in_worker(
            lambda: _scan_folder(
                folder,
                active_conventions=active_conventions,
            )
        )
        if generation != self._generation:
            return
        if scan_outcome.error is not None:
            self.ports.fail(user_facing_failure("Load", scan_outcome.error, authored=_LOADER_AUTHORED))
            return
        scan: _FolderScan = scan_outcome.value
        if not scan.tiffs:
            self.ports.fail(
                "No images found in this folder or its subfolders."
            )
            return
        display_kwargs = {
            "marker_colormaps": self.ports.current_marker_colormaps(),
            "marker_gamma": self.ports.current_marker_gamma(),
            "marker_contrast_percentiles": (
                self.ports.current_marker_contrast_percentiles()
            ),
        }
        apply_packed_binding = scan.kind == "packed"
        if scan.kind == "siblings":
            convention = self.ports.resolve_folder_convention(
                list(scan.tiffs)
            )
            if convention is None:
                return
            load_outcome = self._run_in_worker(
                lambda: _decode_sibling_folder(
                    folder,
                    convention=convention,
                    active_conventions=active_conventions,
                )
            )
            if generation != self._generation:
                return
            if load_outcome.error is not None:
                self.ports.fail(user_facing_failure("Load", load_outcome.error, authored=_LOADER_AUTHORED))
                return
            folder_load: _FolderLoad = load_outcome.value
            survey = folder_load.survey
            if folder_load.gave_way_to is not None:
                self.ports.show_convention_in_force(folder_load.gave_way_to)
            if folder_load.decoded is None:
                self.ports.fail(
                    f"No file names here match {convention_label(convention)} naming. "
                    "Choose another file naming under Channels."
                )
                return
            decoded = folder_load.decoded
        else:
            survey = scan.survey
            if survey is None or not survey.fov_groups:
                self.ports.fail("No images found in this folder or its subfolders.")
                return
            declared_bindings = None
            if scan.declared_binding_signature is not None:
                candidate = self.ports.packed_binding_for_signature(
                    scan.declared_binding_signature
                )
                named_plane = self.ports.packed_cilium_model_plane_for_signature(
                    scan.declared_binding_signature
                )
                if (
                    packed_channel_binding_issue(candidate, cilium_model_channel=named_plane)
                    is None
                ):
                    declared_bindings = candidate
            load_outcome = self._run_in_worker(
                lambda: _decode_single_file_folder(
                    survey,
                    active_conventions=active_conventions,
                    declared_channel_bindings=declared_bindings,
                )
            )
            if generation != self._generation:
                return
            if load_outcome.error is not None:
                self.ports.fail(user_facing_failure("Load", load_outcome.error, authored=_LOADER_AUTHORED))
                return
            decoded = load_outcome.value
        try:
            loaded = self._materialize_decoded_load(decoded, display_kwargs)
        except Exception as err:
            self.ports.fail(user_facing_failure("Load", err))
            return
        if apply_packed_binding:
            loaded = self._apply_declared_packed_binding(loaded)
        loaded = self._apply_manifest_roles_or_fail(loaded)
        if loaded is None:
            return
        if survey.single_fov:
            self.ports.hide_fov_navigator()
            self.ports.set_folder_survey(survey)
            self.ports.set_fov_index(0)
        else:
            self.ports.set_folder_survey(survey)
            self.ports.set_fov_index(0)
            self.ports.show_fov_navigator(survey)
        self.ports.retire_previous_sample(
            skip_layers=loaded.image_layers,
            include_untracked=True,
        )
        try:
            self.ports.apply_loaded_sample(loaded)
        except (LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
            # The pixel-size sidecar probe runs while the loaded sample is
            # applied; a malformed Leica/Keyence sidecar must fail the load
            # with a clear message rather than escaping the load slot
            # unhandled (a partially-written or anisotropic vendor file is a
            # routine real-microscope input).
            self.ports.fail(
                user_facing_failure(
                    "Load",
                    err,
                    authored=(LeicaSidecarMalformed, KeyenceSidecarMalformed),
                )
            )

    @staticmethod
    def _ome_binding_signature(
        group: FovGroup, survey: FolderSurvey
    ) -> str | None:
        """Return an unnamed OME field's binding key after reading metadata."""

        if survey.convention is not OME_MULTICHANNELS or len(group.paths) != 1:
            return None
        path = group.paths[0]
        plane_count = ome_tiff_plane_count(path)
        return packed_channel_signature(path, plane_count)

    def load_fov_at_index(self, index: int) -> bool:
        """Load a target FOV and apply it only after the load succeeds."""

        survey = self.ports.folder_survey()
        if survey is None or index < 0 or index >= len(survey.fov_groups):
            return False
        generation = self._next_generation()
        convention = survey.convention
        active_conventions = self.ports.active_conventions()
        if active_conventions is not None:
            active_conventions = tuple(active_conventions)
        declared_bindings = None
        if convention is OME_MULTICHANNELS:
            signature_outcome = self._run_in_worker(
                lambda: self._ome_binding_signature(
                    survey.fov_groups[index], survey
                )
            )
            if generation != self._generation:
                return False
            if signature_outcome.error is not None:
                self.ports.fail(user_facing_failure("Load", signature_outcome.error, authored=_LOADER_AUTHORED))
                return False
            signature = signature_outcome.value
            if signature is not None:
                candidate = self.ports.packed_binding_for_signature(signature)
                named_plane = self.ports.packed_cilium_model_plane_for_signature(signature)
                if (
                    packed_channel_binding_issue(candidate, cilium_model_channel=named_plane)
                    is None
                ):
                    declared_bindings = candidate
        display_kwargs = {
            "marker_colormaps": self.ports.current_marker_colormaps(),
            "marker_gamma": self.ports.current_marker_gamma(),
            "marker_contrast_percentiles": (
                self.ports.current_marker_contrast_percentiles()
            ),
        }
        outcome = self._run_in_worker(
            lambda: _decode_fov(
                survey,
                index,
                active_conventions=active_conventions,
                declared_channel_bindings=declared_bindings,
            )
        )
        if generation != self._generation:
            return False
        if outcome.error is not None:
            self.ports.fail(user_facing_failure("Load", outcome.error, authored=_LOADER_AUTHORED))
            return False
        try:
            loaded = self._materialize_decoded_load(outcome.value, display_kwargs)
        except Exception as err:
            self.ports.fail(user_facing_failure("Load", err))
            return False
        if convention is PACKED_CHANNELS:
            loaded = self._apply_declared_packed_binding(loaded)
        loaded = self._apply_manifest_roles_or_fail(loaded)
        if loaded is None:
            return False
        self.ports.set_fov_index(index)
        self.ports.retire_previous_sample(
            skip_layers=loaded.image_layers,
            include_untracked=True,
        )
        try:
            self.ports.apply_loaded_sample(loaded)
        except (LeicaSidecarMalformed, KeyenceSidecarMalformed) as err:
            # The pixel-size sidecar probe runs while the loaded sample is
            # applied; a malformed Leica/Keyence sidecar must fail the load
            # with a clear message rather than escaping the load slot
            # unhandled (a partially-written or anisotropic vendor file is a
            # routine real-microscope input).
            self.ports.fail(
                user_facing_failure(
                    "Load",
                    err,
                    authored=(LeicaSidecarMalformed, KeyenceSidecarMalformed),
                )
            )
            return False
        self.ports.update_fov_navigation_state()
        return True
