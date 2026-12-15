"""Measure sample packages or live masks. Package runs share one timestamp and run ID.
Live results carry quick_look provenance.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ciliascope.contracts.channels import SampleChannels
from ciliascope.contracts.measurement_status import MeasurementPropertySummary
from ciliascope.contracts.provenance import MetadataSource, PixelSizeSource
from ciliascope.contracts.sample_package_refusal import (
    SAMPLE_PACKAGE_LOAD_ERRORS,
    sample_package_error,
)
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode, InputRefusal
from ciliascope.io.atomic import promote_files_atomically
from ciliascope.io.folder_run_layout import (
    PACKAGE_DIRNAME,
    is_written_package,
    package_to_be_in_place,
    restore_interrupted_package_swap,
)
from ciliascope.io.workspace.field_lock import field_dir_lock
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_inside_ciliaml_measurement
from ciliascope.contracts.sample_package import BasalBodyAnnotation, ParentLink
from ciliascope.contracts.sample_package_errors import SamplePackageIntegrityError
from ciliascope.io.package.reader import load_sample_package
from ciliascope.knowledge.declared_markers import (
    CarriedMarkerDefinitionRefused,
    local_declared_markers,
    package_marker_library,
)
from ciliascope.knowledge.channels.input_bindings import NAME_THE_CILIUM_CHANNEL
from ciliascope.knowledge.markers import MarkerLibrary, MarkerLibraryEntry
from ciliascope.measurement.ciliation_exclusions import ciliation_exclusion_notice
from ciliascope.measurement.edge_exclusion import edge_bias_notice
from ciliascope.measurement.effective_profile import (
    confluence_floor_not_applied_notice,
    effective_measurement_profile,
    materialize_effective_profile,
    refuse_a_conflicting_confluence_area,
    refuse_a_second_minimum,
    refuse_a_conflicting_minimum_cilium_length,
    refuse_conflicting_excluded_edges,
    stated_profile_for_run,
)
from ciliascope.measurement.profile_reading import (
    MeasurementProfileUnusable,
    plain_problem,
    profile_label,
    read_measurement_profile,
)
from ciliascope.measurement.output_files import (
    CILIUM_CORE_OUTPUT_FILENAMES,
    CILIUM_MEASUREMENT_OUTPUT_FILENAMES,
    MEASUREMENT_OUTPUT_FILENAMES,
    NUCLEUS_MEASUREMENT_OUTPUT_FILENAMES,
    PER_CILIUM_CSV,
    measurement_output_files_exist,
)
from ciliascope.measurement.path_provider import (
    PathFixture,
    build_path_provider_from_profile,
    load_path_fixture,
    profile_uses_fixture,
    resolve_path_source,
    resolve_path_source_sha256,
)
from ciliascope.measurement.run_manifest import write_measurement_run_manifest
from ciliascope.measurement.estimator_execution import MeasurementRuntimeError

# Import the measurement orchestration at run time so building the napari
# Measure surface can use LiveMeasurementRequest without loading the
# numerical runtime.


@dataclass(frozen=True)
class MeasurementRunRequest:
    """Measure one sample directly in output or multiple samples in per-sample folders
    with a shared manifest. Per-cilium runs require a profile and a fixture only for
    an unmeasured skeleton path. Nucleus-only runs reject both and all field
    overrides. Lengths are in µm. Force replaces only CiliaSCOPE outputs.
    """

    sample_dirs: tuple[Path, ...]
    output: Path
    profile_path: Path | None = None
    path_provider_fixture: Path | None = None
    minimum_nucleus_diameter_um: float | None = None
    confluence_area: str | None = None
    """``all_nucleus_foreground`` or ``nuclei_meeting_minimum_diameter``, the
    nucleus pixels ``confluence_nuclei_area_fraction`` counts; ``None`` keeps
    what the profile states."""
    excluded_edges: tuple[str, ...] | None = None
    """Image edges (``top``, ``bottom``, ``left``, ``right``) whose touching
    cilia and nuclei every statistic leaves out; ``None`` or empty keeps what
    the profile states."""
    minimum_cilium_length_um: float | None = None
    """The shortest measured ``length_um``, in micrometres, a cilium may have
    and still be counted; ``None`` or zero keeps what the profile states."""
    image_channel_index: int | None = None
    channel_index_option: str | None = None
    """The option through which the person starting the run names the channel
    to measure (``--image-channel-index`` on the command line), offered when a
    sample's stains settle no channel. ``None`` for a run that takes no such
    choice, as a folder measurement does: its refusal says where in the plugin
    the channel the cilium model reads is named."""
    force: bool = False
    nucleus_only: bool = False
    measurement_graph: bool = False
    write_back_centerlines: bool = True
    """Store the centerlines traced from each cilium mask on the sample package
    measured. False leaves every package as it was read, for a caller that
    measures a copy of a package and must not change the package itself. The
    measurements are the same either way; the rows name the package as it
    was read."""


@dataclass(frozen=True)
class MeasurementRunResult:
    """Outcome of :func:`run_measurement`, holding non-fatal ``notices`` (unapplied
    confluence floor, edge-bias warning, excluded linked cilia).
    """

    notices: tuple[str, ...] = ()


def refuse_input(
    kind: str,
    message: str,
    context: dict[str, object] | None = None,
) -> CiliaScopeError:
    """Construct a ``CiliaScopeError`` coded ``MEASUREMENT_INPUT_VIOLATION`` with
    ``context["kind"] = kind``.
    """

    return CiliaScopeError(
        code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
        message=message,
        context={"kind": kind, **(context or {})},
    )


def _restore_set_aside_field_packages(sample_dirs: Iterable[Path]) -> None:
    """Restore any interrupted folder-layout package swap under ``sample_dirs`` before
    loading. Acts only on missing ``package`` directories with a pending swap beside
    them. Leaves other paths untouched.
    """

    for sample_dir in sample_dirs:
        sample_dir = Path(sample_dir)
        field_dir = sample_dir.parent
        if sample_dir.name != PACKAGE_DIRNAME or is_written_package(sample_dir):
            continue
        if package_to_be_in_place(field_dir) is None:
            continue
        with field_dir_lock(field_dir):
            restore_interrupted_package_swap(field_dir)


def run_measurement(
    request: MeasurementRunRequest,
    *,
    report: Callable[[str], None] | None = None,
) -> MeasurementRunResult:
    """Validate ``request``, measure every sample, and publish outputs and manifest.

    Streams non-fatal notices to ``report`` when provided and returns them in
    ``MeasurementRunResult``. Raises ``CiliaScopeError``
    (``MEASUREMENT_INPUT_VIOLATION``, package-integrity error, or
    ``MEASUREMENT_EXECUTION_FAILURE``), ``SamplePackageIntegrityError``, or
    ``MeasurementRuntimeError``.
    """

    try:
        _restore_set_aside_field_packages(request.sample_dirs)
        if request.nucleus_only:
            notices = _run_nucleus_only(request)
        else:
            notices = _run_cilium(request, report=report)
        return MeasurementRunResult(notices=tuple(notices))
    except (CiliaScopeError, SamplePackageIntegrityError, MeasurementRuntimeError):
        raise
    except Exception as exc:
        # Every input check has passed, so an untyped failure happened inside
        # the run and is reported as an execution failure. A refusal written
        # for the person (a profile parameter an estimator does not take)
        # keeps its sentence; any other error's text is written for a
        # programmer, so it goes in the context, not the message.
        written_for_the_person = isinstance(exc, InputRefusal) and str(exc).strip()
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MEASUREMENT_EXECUTION_FAILURE,
            message=(
                str(exc).strip()
                if written_for_the_person
                else "The measurement stopped on an unexpected error; the error's "
                "detail names it."
            ),
            context={"exception_type": type(exc).__name__, "detail": _detail(exc)},
        ) from exc


def _detail(exc: BaseException) -> str:
    """An exception as its class and text, for the context of a refusal."""

    return f"{type(exc).__name__}: {exc}"


def _load_sample_packages(sample_paths: Sequence[Path]):
    """Load sample packages and verify each has ``sample.yaml`` and a plausible pixel
    size.

    Wraps package-load failures under the package-integrity code before profile or
    fixture checks run.
    """

    from ciliascope.measurement.payload_validation import (
        require_measurable_pixel_size,
    )

    packages = []
    for sample_path in sample_paths:
        given = Path(sample_path)
        manifest = given if given.name.endswith(".yaml") else given / "sample.yaml"
        if not manifest.is_file():
            raise refuse_input(
                "sample_manifest_not_found",
                f"{given.name} holds no sample.yaml, so it is not a sample "
                "package; give the folder of a saved sample.",
                {"sample": str(sample_path)},
            )
        try:
            package = load_sample_package(sample_path)
        except (*SAMPLE_PACKAGE_LOAD_ERRORS, yaml.YAMLError) as exc:
            raise sample_package_error(exc, context={"sample": str(sample_path)}) from exc
        try:
            require_measurable_pixel_size(package)
        except CiliaScopeError as err:
            err.context.setdefault("sample", str(sample_path))
            raise
        packages.append(package)
    return packages


def _package_marker_libraries(
    packages: Sequence[object], sample_paths: Sequence[Path]
) -> list[MarkerLibrary]:
    """Build per-package marker libraries combining local and carried definitions.
    Raises input refusal on conflicting definitions.
    """

    libraries: list[MarkerLibrary] = []
    for package, sample_path in zip(packages, sample_paths, strict=True):
        try:
            libraries.append(package_marker_library(package, sample_path))
        except CarriedMarkerDefinitionRefused as err:
            raise refuse_input(
                "marker_definition_conflict", str(err), {"sample": str(sample_path)}
            ) from err
    return libraries


def _refused_before_run(exc: Exception) -> CiliaScopeError:
    """Wrap a pre-run validation error as
    ``CiliaScopeError(MEASUREMENT_INPUT_VIOLATION)``, preserving ``InputRefusal``
    messages.
    """

    message = (
        str(exc).strip()
        if isinstance(exc, InputRefusal) and str(exc).strip()
        else (
            "The sample or the measurement settings could not be used; the "
            "error's detail says what was wrong."
        )
    )
    return CiliaScopeError(
        code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
        message=message,
        context={
            "kind": "input_validation_failed",
            "exception_type": type(exc).__name__,
            "detail": _detail(exc),
        },
    )


def _run_cilium(
    request: MeasurementRunRequest,
    *,
    report: Callable[[str], None] | None,
) -> list[str]:
    notices: list[str] = []

    def note(text: str) -> None:
        notices.append(text)
        if report is not None:
            report(text)

    from ciliascope.measurement import sample_measurement
    from ciliascope.measurement.graph_export import measurement_run_id_for

    if request.profile_path is None:
        raise refuse_input(
            "profile_required",
            "per-cilium measurements require --profile; use "
            "--nucleus-only for primary nucleus-instance measurement",
        )
    profile_path = Path(request.profile_path)
    if not profile_path.exists():
        raise refuse_input(
            "profile_not_found",
            f"measurement profile path does not exist: {profile_path}",
            {"path": str(profile_path)},
        )
    fixture_path = request.path_provider_fixture
    if fixture_path is not None and not Path(fixture_path).exists():
        raise refuse_input(
            "fixture_not_found",
            f"path-provider fixture does not exist: {fixture_path}",
            {"path": str(fixture_path)},
        )

    sample_paths = [Path(sample) for sample in request.sample_dirs]
    try:
        try:
            stated = read_measurement_profile(profile_path)
        except MeasurementProfileUnusable as err:
            raise refuse_input("profile_unusable", err.sentence, {"path": str(profile_path)}) from err
        try:
            refuse_a_second_minimum(
                stated,
                profile_path,
                minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
            )
            effective_measurement_profile(
                stated,
                minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
                channels=None,
            )
        except (TypeError, ValueError) as err:
            raise refuse_input(
                "minimum_nucleus_diameter_rejected",
                (
                    err.sentence
                    if isinstance(err, MeasurementProfileUnusable)
                    else MeasurementProfileUnusable(
                        profile_label(profile_path), plain_problem(err)
                    ).sentence
                ),
                {
                    "path": str(profile_path),
                    "minimum_nucleus_diameter_um": request.minimum_nucleus_diameter_um,
                },
            ) from err
        try:
            refuse_conflicting_excluded_edges(
                stated, profile_path, excluded_edges=request.excluded_edges
            )
        except ValueError as err:
            raise refuse_input(
                "excluded_edges_rejected",
                (
                    err.sentence
                    if isinstance(err, MeasurementProfileUnusable)
                    else MeasurementProfileUnusable(
                        profile_label(profile_path), plain_problem(err)
                    ).sentence
                ),
                {"path": str(profile_path), "excluded_edges": request.excluded_edges},
            ) from err
        try:
            refuse_a_conflicting_minimum_cilium_length(
                stated,
                profile_path,
                minimum_cilium_length_um=request.minimum_cilium_length_um,
            )
            effective_measurement_profile(
                stated,
                minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
                channels=None,
                minimum_cilium_length_um=request.minimum_cilium_length_um,
            )
        except (TypeError, ValueError) as err:
            raise refuse_input(
                "minimum_cilium_length_rejected",
                (
                    err.sentence
                    if isinstance(err, MeasurementProfileUnusable)
                    else MeasurementProfileUnusable(
                        profile_label(profile_path), plain_problem(err)
                    ).sentence
                ),
                {
                    "path": str(profile_path),
                    "minimum_cilium_length_um": request.minimum_cilium_length_um,
                },
            ) from err
        try:
            refuse_a_conflicting_confluence_area(
                stated, profile_path, confluence_area=request.confluence_area
            )
            effective_measurement_profile(
                stated,
                minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
                channels=None,
                confluence_area=request.confluence_area,
                excluded_edges=request.excluded_edges,
                minimum_cilium_length_um=request.minimum_cilium_length_um,
            )
        except (TypeError, ValueError) as err:
            raise refuse_input(
                "confluence_area_rejected",
                (
                    err.sentence
                    if isinstance(err, MeasurementProfileUnusable)
                    else MeasurementProfileUnusable(
                        profile_label(profile_path), plain_problem(err)
                    ).sentence
                ),
                {"path": str(profile_path), "confluence_area": request.confluence_area},
            ) from err
        packages = _load_sample_packages(sample_paths)
        # Each package's channels are read with this machine's markers and
        # the definitions the package carries, so a lab's own cilium marker
        # binds as it was labelled wherever the package is measured.
        marker_libraries = _package_marker_libraries(packages, sample_paths)
        # The nucleus floor and each package's cilium-localized markers
        # determine the profile identity carried by the rows. Packages
        # that declare different markers cannot share a run.
        derived = [
            effective_measurement_profile(
                stated,
                minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
                channels=package.channels,
                confluence_area=request.confluence_area,
                excluded_edges=request.excluded_edges,
                minimum_cilium_length_um=request.minimum_cilium_length_um,
                marker_library=library,
                named_channel_index=package.spec_overrides.cilium_bootstrap_channel_index,
            )
            for package, library in zip(packages, marker_libraries, strict=True)
        ]
        if len({candidate.fingerprint() for candidate in derived}) > 1:
            raise refuse_input(
                "signal_markers_differ",
                "the sample packages declare different signal markers; "
                "measure packages with the same channel declaration together",
                {
                    "sample_dirs": [str(path) for path in sample_paths],
                    "markers": sorted(
                        {b.marker_id for candidate in derived for b in candidate.role_bindings}
                    ),
                },
            )
        profile = derived[0]
        confluence_notice = confluence_floor_not_applied_notice(
            stated,
            minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
            confluence_area=request.confluence_area,
        )
        if confluence_notice is not None:
            note(confluence_notice)
        edge_notice = edge_bias_notice(profile)
        if edge_notice is not None:
            note(edge_notice)
        targets = _target_output_dirs(Path(request.output), sample_paths, packages)
        _refuse_duplicate_targets(targets)
        skeleton_estimator = profile.estimators["skeleton_path"].estimator_id
        if profile_uses_fixture(profile) and fixture_path is None:
            raise refuse_input(
                "fixture_required",
                "measurement profile selects skeleton_path estimator "
                "'not_measured'; pass --path-provider-fixture with a "
                "path-provider CSV, or select a producer-mode profile "
                "(estimator_id 'medial_axis' or 'skeletonize') to "
                "extract centerlines from each cilium's mask at runtime",
                {"skeleton_path_estimator_id": skeleton_estimator},
            )
        if not profile_uses_fixture(profile) and fixture_path is not None:
            raise refuse_input(
                "fixture_forbidden",
                "measurement profile selects a producer-mode "
                "skeleton_path estimator; --path-provider-fixture must "
                "not be supplied because paths are extracted from each "
                "cilium's mask at runtime",
                {
                    "skeleton_path_estimator_id": skeleton_estimator,
                    "path": str(fixture_path),
                },
            )
        fixture = load_path_fixture(Path(fixture_path)) if fixture_path is not None else None
        if fixture is not None and len(sample_paths) > 1 and not fixture.has_sample_id:
            raise refuse_input(
                "multi_sample_without_sample_id",
                "multiple sample directories require a path-provider "
                "fixture with a sample_id column",
                {"sample_count": len(sample_paths)},
            )
        if fixture is not None:
            _validate_fixture_samples(fixture, packages)
        _refuse_existing_outputs(targets, force=request.force)
    except (CiliaScopeError, SamplePackageIntegrityError, MeasurementRuntimeError):
        raise
    except Exception as exc:
        raise _refused_before_run(exc) from exc

    providers = []
    for package in packages:
        try:
            providers.append(
                build_path_provider_from_profile(
                    profile, fixture=fixture, sample_id=package.sample_id
                )
            )
        except ValueError as exc:
            raise refuse_input(
                "path_provider_construction_failed",
                (
                    "The centerlines this measurement profile asks for could not be "
                    "set up for this sample; the error's detail says why."
                ),
                {"sample_id": package.sample_id, "detail": _detail(exc)},
            ) from exc

    # One timestamp is shared by every sample in the run and recorded in the
    # manifest, so the per-sample tables and measurement_run.yaml agree on
    # when the run happened. It is read through the orchestration module so
    # a test that pins the clock there governs the whole run.
    timestamp_utc = sample_measurement._timestamp_now_utc()
    measurement_run_id = measurement_run_id_for(
        timestamp_utc=timestamp_utc,
        measurement_profile_fingerprint=profile.fingerprint(),
        sample_ids=tuple(package.sample_id for package in packages),
    )
    outputs = []

    def measure_into(output_dirs: list[Path]) -> None:
        for sample_path, output_dir, provider, preflight, marker_library in zip(
            sample_paths, output_dirs, providers, packages, marker_libraries, strict=True
        ):
            try:
                payload = _load_and_validate_payload(
                    sample_path,
                    fixture=fixture,
                    image_channel_index=request.image_channel_index,
                    channel_index_option=request.channel_index_option,
                    marker_library=marker_library,
                )
            except (SamplePackageIntegrityError, MeasurementRuntimeError, CiliaScopeError):
                raise
            except Exception as exc:
                raise _refused_before_run(exc) from exc
            if (
                payload.package.sample_id != preflight.sample_id
                or payload.package.mask_sha256 != preflight.mask_sha256
            ):
                raise refuse_input(
                    "package_changed_during_run",
                    f"sample package changed during measurement run: {sample_path}",
                    {"sample_dir": str(sample_path)},
                )
            outputs.append(
                sample_measurement.run_measurements_for_payload(
                    payload,
                    profile,
                    output_dir=output_dir,
                    path_provider=provider,
                    image_channel_index=request.image_channel_index,
                    path_source=resolve_path_source(profile),
                    path_source_sha256=resolve_path_source_sha256(
                        profile,
                        fixture=fixture,
                        package_mask_sha256=preflight.mask_sha256,
                    ),
                    timestamp_utc=timestamp_utc,
                    measurement_run_id=measurement_run_id,
                    emit_measurement_graph=request.measurement_graph,
                    write_back_centerlines=request.write_back_centerlines,
                    marker_library=marker_library,
                )
            )

    _measure_into_targets(
        measure_into,
        output_root=Path(request.output),
        targets=targets,
        required_filenames=(
            CILIUM_MEASUREMENT_OUTPUT_FILENAMES
            if request.measurement_graph
            else CILIUM_CORE_OUTPUT_FILENAMES
        ),
    )
    # The profile the rows were measured with, nucleus floor and confluence
    # area included, beside the run record, as folder and live runs keep it,
    # so the settings read without decoding the fingerprint. Written before
    # the manifest, which is the last write of a finished run: a manifest
    # never stands beside tables whose profile copy is missing.
    materialize_effective_profile(
        Path(request.output),
        profile_path,
        minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
        channels=packages[0].channels,
        confluence_area=request.confluence_area,
        excluded_edges=request.excluded_edges,
        minimum_cilium_length_um=request.minimum_cilium_length_um,
        marker_library=marker_libraries[0],
        named_channel_index=packages[0].spec_overrides.cilium_bootstrap_channel_index,
    )
    write_measurement_run_manifest(
        manifest_dir=Path(request.output),
        outputs=outputs,
        published_output_dirs=targets,
    )
    exclusion_notice = ciliation_exclusion_notice(
        [target / PER_CILIUM_CSV for target in targets], profile
    )
    if exclusion_notice is not None:
        note(exclusion_notice)
    return notices


def _run_nucleus_only(request: MeasurementRunRequest) -> list[str]:
    from ciliascope.measurement import sample_measurement
    from ciliascope.measurement.graph_export import measurement_run_id_for

    if request.profile_path is not None:
        raise refuse_input(
            "nucleus_only_profile_forbidden",
            "nucleus-only measurements use the fixed nucleus geometry "
            "contract and do not accept a cilium measurement profile",
            {"path": str(request.profile_path)},
        )
    if request.path_provider_fixture is not None:
        raise refuse_input(
            "nucleus_only_fixture_forbidden",
            "nucleus-only measurements do not accept "
            "--path-provider-fixture because no cilium paths are measured",
            {"path": str(request.path_provider_fixture)},
        )
    if request.minimum_nucleus_diameter_um is not None:
        raise refuse_input(
            "nucleus_only_minimum_diameter_forbidden",
            "nucleus-only measurements do not accept "
            "--minimum-nucleus-diameter-um because they write per-nucleus "
            "geometry for every instance and no per-field counts",
            {"minimum_nucleus_diameter_um": request.minimum_nucleus_diameter_um},
        )
    if request.confluence_area is not None:
        raise refuse_input(
            "nucleus_only_confluence_area_forbidden",
            "nucleus-only measurements do not accept --confluence-area "
            "because they write no per-field summary and so no confluence",
            {"confluence_area": request.confluence_area},
        )
    # Zero states no minimum, so it asks nothing of a run that measures no
    # cilia; any other value (a positive minimum, or one that is not a valid
    # minimum at all) is refused.
    if request.minimum_cilium_length_um is not None and request.minimum_cilium_length_um != 0:
        raise refuse_input(
            "nucleus_only_minimum_cilium_length_forbidden",
            "nucleus-only measurements do not accept "
            "--exclude-cilia-shorter-than-um because they measure no cilia",
            {"minimum_cilium_length_um": request.minimum_cilium_length_um},
        )
    if request.excluded_edges:
        raise refuse_input(
            "nucleus_only_excluded_edges_forbidden",
            "nucleus-only measurements do not accept --exclude-edge "
            "because they write no per-field summary to leave the objects out of",
            {"excluded_edges": request.excluded_edges},
        )
    if request.image_channel_index is not None:
        raise refuse_input(
            "nucleus_only_channel_index_forbidden",
            "nucleus-only measurements do not accept --image-channel-index "
            "because nucleus geometry is measured from the primary label mask",
            {"image_channel_index": request.image_channel_index},
        )

    sample_paths = [Path(sample) for sample in request.sample_dirs]
    try:
        packages = _load_sample_packages(sample_paths)
        for package in packages:
            if package.mask_schema != "nucleus-instance":
                raise refuse_input(
                    "nucleus_only_schema_required",
                    "nucleus-only measurements require primary mask_schema "
                    f"'nucleus-instance', got {package.mask_schema!r}",
                    {"sample_id": package.sample_id, "mask_schema": package.mask_schema},
                )
        targets = _target_output_dirs(Path(request.output), sample_paths, packages)
        _refuse_duplicate_targets(targets)
        _refuse_existing_outputs(targets, force=request.force)
    except (CiliaScopeError, SamplePackageIntegrityError):
        raise
    except Exception as exc:
        raise _refused_before_run(exc) from exc

    timestamp_utc = sample_measurement._timestamp_now_utc()
    measurement_run_id = measurement_run_id_for(
        timestamp_utc=timestamp_utc,
        measurement_profile_fingerprint=None,
        sample_ids=tuple(package.sample_id for package in packages),
    )
    outputs = []

    def measure_into(output_dirs: list[Path]) -> None:
        for sample_path, output_dir in zip(sample_paths, output_dirs, strict=True):
            outputs.append(
                sample_measurement.run_nucleus_measurements_for_sample(
                    sample_path,
                    output_dir=output_dir,
                    timestamp_utc=timestamp_utc,
                    measurement_run_id=measurement_run_id,
                )
            )

    _measure_into_targets(
        measure_into,
        output_root=Path(request.output),
        targets=targets,
        required_filenames=NUCLEUS_MEASUREMENT_OUTPUT_FILENAMES,
    )
    write_measurement_run_manifest(
        manifest_dir=Path(request.output),
        outputs=outputs,
        published_output_dirs=targets,
    )
    return []


def _refuse_duplicate_targets(targets: Sequence[Path]) -> None:
    if len(set(targets)) != len(targets):
        raise refuse_input(
            "duplicate_output_dirs",
            "multiple sample directories resolve to duplicate output directories",
            {"targets": [str(target) for target in targets]},
        )


def _refuse_existing_outputs(targets: Sequence[Path], *, force: bool) -> None:
    """Refuse targets inside CiliaML measurement trees unconditionally, and existing
    CiliaSCOPE outputs unless ``force=True``.
    """
    for target in targets:
        refuse_writing_inside_ciliaml_measurement(target)
        if measurement_output_files_exist(target) and not force:
            raise refuse_input(
                "output_exists",
                f"Measurement output already exists under {target}; use --force to "
                "replace it.",
                {"target": str(target)},
            )


def _measure_into_targets(
    measure_into: Callable[[list[Path]], None],
    *,
    output_root: Path,
    targets: list[Path],
    required_filenames: Iterable[str],
) -> None:
    """Execute ``measure_into`` in place for one sample, or via a sibling temp directory
    with atomic promotion for multiple samples.
    """

    if len(targets) == 1:
        measure_into(targets)
        return
    output_parent = output_root.resolve(strict=False).parent
    output_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="ciliascope-measurement.",
        dir=output_parent,
    ) as temp_output_root:
        temporary_dirs = [Path(temp_output_root) / str(index) for index in range(len(targets))]
        measure_into(temporary_dirs)
        promote_measurement_outputs(
            zip(temporary_dirs, targets, strict=True),
            required_filenames=required_filenames,
        )


def _target_output_dirs(
    output_root: Path,
    sample_paths: list[Path],
    packages,
) -> list[Path]:
    if len(sample_paths) == 1:
        return [output_root]
    output_root_resolved = output_root.resolve(strict=False)
    targets: list[Path] = []
    for package in packages:
        target = (output_root_resolved / _safe_sample_output_name(package.sample_id)).resolve(
            strict=False
        )
        if target != output_root_resolved and output_root_resolved not in target.parents:
            raise _unsafe_sample_id(package.sample_id)
        targets.append(target)
    return targets


def _unsafe_sample_id(sample_id: str) -> InputRefusal:
    return InputRefusal(
        f"Sample {sample_id} cannot name a folder inside the output folder, "
        "so these samples cannot be measured together; measure that sample on its own."
    )


def _safe_sample_output_name(sample_id: str) -> str:
    sample_path = Path(sample_id)
    if (
        sample_path.is_absolute()
        or sample_path.drive
        or len(sample_path.parts) != 1
        or sample_id in {".", ".."}
    ):
        raise _unsafe_sample_id(sample_id)
    return sample_id


def _validate_fixture_samples(fixture: PathFixture, packages) -> None:
    if not fixture.has_sample_id:
        return
    requested = {package.sample_id for package in packages}
    provided = set(fixture.paths_by_sample)
    missing = sorted(requested - provided)
    if missing:
        raise InputRefusal(
            "The path-provider fixture has no rows for "
            + ", ".join(missing)
            + "; add their paths or leave those samples out of the run."
        )
    extra = sorted(provided - requested)
    if extra:
        raise InputRefusal(
            "The path-provider fixture has rows for "
            + ", ".join(extra)
            + ", which this run does not measure; remove those rows or add the samples to the run."
        )


def _load_and_validate_payload(
    sample_path: Path,
    *,
    fixture: PathFixture | None,
    image_channel_index: int | None,
    channel_index_option: str | None,
    marker_library: MarkerLibrary,
):
    """Load, schema-validate, and channel-resolve one cilium sample package.

    Rejects extra fixture ``cilium_id`` rows and unresolved measurement channels
    using ``marker_library`` and ``channel_index_option``.
    """

    from ciliascope.measurement.cilium_geometry_sources import (
        iter_measurement_cilium_ids,
    )
    from ciliascope.measurement.payload_validation import (
        validate_measurement_sample_payload,
    )
    from ciliascope.measurement.runtime_inputs import (
        CiliumChannelUnsettled,
        resolve_image_channel_index,
    )
    from ciliascope.measurement.sample_measurement import load_payload_or_refuse

    payload = load_payload_or_refuse(sample_path)
    sample_id = payload.package.sample_id
    if payload.package.mask_schema != "cilium-instance":
        raise refuse_input(
            "cilium_instance_mask_required",
            f"Sample {sample_id} holds a {payload.package.mask_schema} mask, and "
            "per-cilium measurement needs a cilium-instance mask.",
            {"sample_id": sample_id, "mask_schema": payload.package.mask_schema},
        )
    validate_measurement_sample_payload(payload)
    if fixture is not None:
        provided = set(fixture.paths_by_sample[sample_id if fixture.has_sample_id else None])
        extra = sorted(provided - set(iter_measurement_cilium_ids(payload)))
        if extra:
            raise InputRefusal(
                f"The path-provider fixture has a path for cilium_id {extra[0]}, "
                f"which sample {sample_id} does not hold; remove that row."
            )
    try:
        resolve_image_channel_index(
            payload.package, payload.image, image_channel_index, marker_library=marker_library
        )
    except ValueError as exc:
        if image_channel_index is not None:
            message = (
                f"Channel {image_channel_index} is not one of the channels of sample "
                f"{sample_id}; choose another "
                f"{channel_index_option or 'channel to measure'}."
            )
        elif channel_index_option is not None:
            message = (
                f"Sample {sample_id} does not settle the channel its cilia are measured "
                f"on: {exc}, or name the channel to measure with {channel_index_option}."
            )
        elif isinstance(exc, CiliumChannelUnsettled) and exc.reason == "no_cilium_stain":
            message = (
                f"Sample {sample_id} does not settle the channel its cilia are measured "
                f"on: {exc}, on the Load images tab."
            )
        else:
            message = (
                f"Sample {sample_id} does not settle the channel its cilia are measured "
                f"on: {exc}: {NAME_THE_CILIUM_CHANNEL}."
            )
        raise refuse_input(
            "image_channel_unresolved",
            message,
            {
                "sample_id": sample_id,
                "image_channel_index": image_channel_index,
                "detail": _detail(exc),
            },
        ) from exc
    return payload


def promote_measurement_outputs(
    sources_and_targets,
    *,
    required_filenames: Iterable[str] = MEASUREMENT_OUTPUT_FILENAMES,
) -> None:
    """Atomically move staged measurement files to their target directories and remove
    absent optional outputs.

    Raises ``ValueError`` for unknown ``required_filenames`` or ``FileNotFoundError``
    if any required staged file is missing.
    """

    required = set(required_filenames)
    unknown_required = required - set(MEASUREMENT_OUTPUT_FILENAMES)
    if unknown_required:
        raise ValueError(
            "required_filenames contains unknown measurement output "
            f"{sorted(unknown_required)[0]!r}"
        )

    entries = []
    absent_targets = []
    for source_dir, target_dir in sources_and_targets:
        for filename in MEASUREMENT_OUTPUT_FILENAMES:
            source = Path(source_dir) / filename
            target = Path(target_dir) / filename
            if source.exists():
                entries.append((source, target))
            elif filename in required:
                raise FileNotFoundError(f"required measurement output {source} was not written")
            else:
                absent_targets.append(target)
    promote_files_atomically(entries, remove_paths=absent_targets)


@dataclass(frozen=True)
class LiveMeasurementRequest:
    """In-memory array snapshot and settings for measuring unfinalized live masks off
    the UI thread.

    Carries ``(C, Y, X)`` ``image``, integer ``cilium_instance_mask``, optional
    ``nucleus_mask``, calibration in µm/px with provenance, producer-mode
    ``profile_path``, optional µm/edge/confluence overrides, and empty
    ``output_dir``.
    """

    image: np.ndarray
    cilium_instance_mask: np.ndarray
    nucleus_mask: np.ndarray | None
    pixel_size_um: float
    pixel_size_um_source: PixelSizeSource
    sample_id: str
    sample_id_source: MetadataSource
    annotator: str | None
    annotator_source: MetadataSource | None
    slide_id: str | None
    slide_id_source: MetadataSource | None
    profile_path: Path
    minimum_nucleus_diameter_um: float | None
    image_channel_index: int
    output_dir: Path
    confluence_area: str | None = None
    """The nucleus pixels confluence counts, as on
    :class:`MeasurementRunRequest`; ``None`` keeps what the profile states."""
    excluded_edges: tuple[str, ...] | None = None
    """The image edges whose touching objects are left out, as on
    :class:`MeasurementRunRequest`; ``None`` or empty keeps what the profile
    states."""
    minimum_cilium_length_um: float | None = None
    """The minimum cilium length, as on :class:`MeasurementRunRequest`;
    ``None`` or zero keeps what the profile states."""
    channels: SampleChannels | None = None
    """The declared plane-to-marker map; a cilium-localized marker beyond the
    segmentation channel is profiled along every centerline."""
    named_cilium_channel_index: int | None = None
    """The channel a person named as the one the cilium model reads, the
    image's ``spec_overrides.cilium_bootstrap_channel_index``; ``None`` when
    nobody named one. With two cilium stains and no ARL13B it alone settles
    which stain is measured as a signal."""
    marker_entries: tuple[MarkerLibraryEntry, ...] = ()
    """The marker definitions the image's package carried when it was
    opened. The channels are read with this machine's markers and these,
    so a lab's own marker the package carries binds as it was labelled."""
    pixel_size_um_cross_checked_sources: tuple[str, ...] = ()
    pixel_size_um_cross_checked_stated_um_per_px: Mapping[str, float] = field(
        default_factory=dict
    )
    pixel_size_um_cross_check_drift_warning_absolute_um_per_px: float | None = None
    """The other sources the pixel size was checked against, what each
    states, and how far apart they were, as the image's package records
    them; the measurement's record of the image carries them."""
    pixel_size_um_stated_by_channel: Mapping[int, Mapping[str, float]] = field(
        default_factory=dict
    )
    """What each channel file of the image states, by the channel's position,
    for channel files that do not state one pixel size; empty when they do.
    The measurement's record of the image carries it beside the value."""
    basal_body_annotations: tuple[BasalBodyAnnotation, ...] = ()
    """The basal-body records on the image: a placed or accepted point, a
    trained base head's point, or a not-visible decision. A point orients its
    cilium's base end; a record for a cilium no longer in the mask is left
    out."""
    parent_links: tuple[ParentLink, ...] = ()
    """The image's parent links, which give each linked cilium its parent
    nucleus and, without a basal-body point, the nucleus its base is nearer;
    a link whose cilium or nucleus is no longer in the masks is left out."""


@dataclass(frozen=True)
class LiveMeasurementResult:
    """Outputs of :func:`run_live_measurement`: ``output_dir``, written ``csv_paths``,
    ``property_summaries``, ``provenance_tier="quick_look"``, and ``notices``.
    """

    output_dir: Path
    csv_paths: tuple[Path, ...]
    property_summaries: tuple[MeasurementPropertySummary, ...] = ()
    provenance_tier: str = "quick_look"
    notices: tuple[str, ...] = ()
    """How the profile affected the results, for display beside the tables."""


def run_live_measurement(request: LiveMeasurementRequest) -> LiveMeasurementResult:
    """Measure live in-memory arrays into ``output_dir`` and write a ``quick_look``
    manifest and effective profile.

    Raises ``InputRefusal`` if the profile is unusable or fixture-mode, or if
    ``output_dir`` already contains measurement outputs or lies inside CiliaML
    output.
    """

    from ciliascope.measurement.live_payload import build_live_measurement_payload
    from ciliascope.measurement.sample_measurement import run_measurements_for_payload

    try:
        stated = stated_profile_for_run(
            request.profile_path,
            minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
            confluence_area=request.confluence_area,
            excluded_edges=request.excluded_edges,
            minimum_cilium_length_um=request.minimum_cilium_length_um,
        )
    except MeasurementProfileUnusable as err:
        raise InputRefusal(err.sentence) from err
    # Refused, naming both, when a carried definition gives a marker another
    # category or bindability than this machine's.
    marker_library = local_declared_markers().with_package_entries(
        request.marker_entries, package="the open sample"
    ).library
    profile = effective_measurement_profile(
        stated,
        minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
        channels=request.channels,
        confluence_area=request.confluence_area,
        excluded_edges=request.excluded_edges,
        minimum_cilium_length_um=request.minimum_cilium_length_um,
        marker_library=marker_library,
        named_channel_index=request.named_cilium_channel_index,
    )
    if profile_uses_fixture(profile):
        raise InputRefusal(
            "The chosen measurement profile takes its centerlines from a file, so it "
            "cannot measure the masks drawn here; choose a profile that finds the "
            "centerlines from the masks (medial_axis or skeletonize)."
        )
    refuse_writing_inside_ciliaml_measurement(request.output_dir)
    if measurement_output_files_exist(request.output_dir):
        raise InputRefusal(
            f"Measurement output already exists under {request.output_dir}; "
            "choose an empty output directory."
        )

    notices: list[str] = []
    confluence_notice = confluence_floor_not_applied_notice(
        stated,
        minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
        confluence_area=request.confluence_area,
    )
    if confluence_notice is not None:
        notices.append(confluence_notice)
    edge_notice = edge_bias_notice(profile)
    if edge_notice is not None:
        notices.append(edge_notice)

    payload = build_live_measurement_payload(
        image=request.image,
        cilium_instance_mask=request.cilium_instance_mask,
        nucleus_mask=request.nucleus_mask,
        pixel_size_um=request.pixel_size_um,
        pixel_size_um_source=request.pixel_size_um_source,
        sample_id=request.sample_id,
        sample_id_source=request.sample_id_source,
        annotator=request.annotator,
        annotator_source=request.annotator_source,
        slide_id=request.slide_id,
        slide_id_source=request.slide_id_source,
        channels=request.channels,
        pixel_size_um_cross_checked_sources=request.pixel_size_um_cross_checked_sources,
        pixel_size_um_cross_checked_stated_um_per_px=(
            request.pixel_size_um_cross_checked_stated_um_per_px
        ),
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            request.pixel_size_um_cross_check_drift_warning_absolute_um_per_px
        ),
        pixel_size_um_stated_by_channel=request.pixel_size_um_stated_by_channel,
        basal_body_annotations=request.basal_body_annotations,
        parent_links=request.parent_links,
    )
    output = run_measurements_for_payload(
        payload,
        profile,
        output_dir=request.output_dir,
        path_provider=build_path_provider_from_profile(
            profile, fixture=None, sample_id=payload.package.sample_id
        ),
        image_channel_index=request.image_channel_index,
        path_source=resolve_path_source(profile),
        path_source_sha256=resolve_path_source_sha256(
            profile, fixture=None, package_mask_sha256=payload.package.mask_sha256
        ),
        marker_library=marker_library,
    )
    materialize_effective_profile(
        request.output_dir,
        request.profile_path,
        minimum_nucleus_diameter_um=request.minimum_nucleus_diameter_um,
        channels=request.channels,
        confluence_area=request.confluence_area,
        excluded_edges=request.excluded_edges,
        minimum_cilium_length_um=request.minimum_cilium_length_um,
        marker_library=marker_library,
        named_channel_index=request.named_cilium_channel_index,
    )
    write_measurement_run_manifest(
        manifest_dir=request.output_dir,
        outputs=(output,),
        published_output_dirs=(output.output_dir,),
        provenance_tier="quick_look",
    )
    exclusion_notice = ciliation_exclusion_notice([output.per_cilium_csv], profile)
    if exclusion_notice is not None:
        notices.append(exclusion_notice)
    optional_tables = (
        output.per_nucleus_csv,
        output.objects_csv,
        output.relationships_csv,
        output.measurement_runs_csv,
        output.measurements_long_csv,
        output.quality_control_csv,
    )
    return LiveMeasurementResult(
        output_dir=output.output_dir,
        csv_paths=(
            output.per_cilium_csv,
            output.per_cilium_profiles_csv,
            output.per_field_summary_csv,
            *(path for path in optional_tables if path is not None),
        ),
        property_summaries=output.property_summaries,
        provenance_tier="quick_look",
        notices=tuple(notices),
    )


__all__ = [
    "LiveMeasurementRequest",
    "LiveMeasurementResult",
    "MeasurementRunRequest",
    "MeasurementRunResult",
    "promote_measurement_outputs",
    "refuse_input",
    "run_live_measurement",
    "run_measurement",
]
