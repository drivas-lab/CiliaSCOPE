"""Predict reviewable packages before measurement. Parent links refer to the filtered
nucleus mask. Retain the unfiltered prediction and filter settings for review.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic

import numpy as np
import yaml

from ciliascope.io.field_settings import FieldSettings
from ciliascope.batch.field_plan import (
    SAMPLE_ID_RECIPE_ID,
    SAMPLE_ID_SOURCE,
    FieldJob,
    FolderPlan,
    channel_convention_record,
    plan_folders,
    sample_id_for,
)
from ciliascope.batch.model_pairing import (
    CONDITIONED_CASCADE_RUNNER_ID,
    ModelPairing,
)
from ciliascope.batch.progress import (
    FieldProgress,
    ProgressSink,
    run_message,
    select_progress_sink,
)
from ciliascope.batch.run_stop import stop_run
from ciliascope.batch.records import (
    MIXED_REVIEW_STATUS,
    PREDICT_REVIEW_STATUS,
    BatchRunSummary,
    FieldOutcome,
    _field_generation,
    _field_input_settings,
    field_source_fingerprint,
    _field_record_entry,
    field_failure_detail,
    field_record_stains,
    install_package_with_record,
    record_image_on_another_cilium_stain,
    record_planned_stain_sources,
)
from ciliascope.io.folder_run_layout import (
    with_package_pixel_size_record,
    FIELDS_DIRNAME,
    PACKAGE_DIRNAME,
    RUN_RECORD_NAME,
    SUPERSEDED_PACKAGE_DIRNAME,
    field_record_is_edited,
    package_channel_file_positions_of_record,
    PACKAGE_CHANNEL_FILE_POSITIONS_KEY,
    read_field_record,
    remove_tree,
    restore_interrupted_package_swap,
)
from ciliascope.contracts.channels import ChannelAssignment, SampleChannels, SpecOverrides
from ciliascope.contracts.cilium_detection_bounds import (
    CiliumLengthBounds,
    CiliumLengthBoundsReport,
)
from ciliascope.contracts.nucleus_size_filter import NucleusSizeFilterRecord
from ciliascope.contracts.metadata_slots import MetadataSlot
from ciliascope.contracts.sample_package import (
    NucleusInstanceProvenance,
    nucleus_pixel_digest,
    ParentLink,
    object_cardinality_for_multiciliated,
)
from ciliascope.data.labels import label_ids
from ciliascope.errors import CiliaScopeError, CiliaScopeErrorCode
from ciliascope.io.calibration.pixel_size_conversions import micrometers_to_pixels
from ciliascope.io.calibration.pixel_size_probes import PixelSizeDecisions
from ciliascope.io.package.reader import load_sample_package
from ciliascope.batch.object_scope import (
    prediction_targets_for_status, prediction_status_from_payload, prediction_settings_for_type, prediction_status_from_package,
    cilium_prediction_parameters,
    prediction_status_from_record, package_settings_match, paired_settings_match,
)
from ciliascope.batch.partial_package import SavedMasks, add_missing_predictions, load_saved_masks
from ciliascope.io.package.writer import write_sample_package
from ciliascope.io.source.channel_conventions import ChannelConvention
from ciliascope.io.source.channel_role_patching import fill_unidentified_channels
from ciliascope.io.source.stain_corrections import StainCorrections
from ciliascope.io.source.image_planes import (
    ImagePlaneSource,
    image_plane_facts,
    read_image_plane,
)
from ciliascope.io.workspace.ciliaml_workspace import refuse_writing_into_ciliaml_measurement
from ciliascope.io.workspace.field_lock import field_dir_lock
from ciliascope.io.yaml_files import write_yaml
from ciliascope.inference.base_side_result import PredictedBaseSide
from ciliascope.inference.conditioned_cascade_result import CascadeResultInvalid
from ciliascope.inference.postprocess.run_merge import points_following_labels
from ciliascope.inference.postprocess.cilium_instances import (
    one_connected_piece_per_cilium_label,
)
from ciliascope.inference.nucleus_diameter import (
    nucleus_diameter_env_value,
    runner_consumes_nucleus_diameter,
)
from ciliascope.inference.postprocess.nucleus_postprocess import (
    NucleusPostprocessResult,
    nucleus_labels_one_piece_each,
    postprocess_nucleus_prediction_for_editing,
    stray_pieces_dropped_sentence,
)
from ciliascope.linking.cascade_links import cascade_parent_links_for_masks
from ciliascope.linking.parent_assignment import (
    DEFAULT_MAX_PARENT_LINK_DISTANCE_UM,
    predict_parent_links_by_proximity,
)
from ciliascope.runtime.child_env import NUCLEUS_DIAMETER_PX_ENV_VAR
from ciliascope.runtime.inference_dispatch import run_supervised_inference_from_paths
from ciliascope.runtime.runner_contract import get_inference_runner
from ciliascope.state.registries.filter_params import (
    NucleusFilterParams,
    NucleusInferenceParams,
)

CILIUM_MASK_SCHEMA = "cilium-instance"
"""Schema of the primary mask a cascade run writes into the package."""

NUCLEUS_COMPANION_ROLE = "nucleus"
"""Companion role the measurement layer reads its nucleus denominator from.

Named explicitly because the choice is load-bearing: the per-field
nucleus context looks up exactly this role, so a conditioned nucleus
mask filed under any other role would leave ``total_nuclei`` and the
ciliation denominator empty while the mask sat in the package unread.
"""

NUCLEUS_COMPANION_SCHEMA = "nucleus-instance"
"""Instance schema, not semantic-binary: the parent ids index into labels."""

NUCLEUS_PREDICTED_ROLE = "nucleus_predicted"
CILIUM_PREDICTED_ROLE = "cilium_predicted"
"""The roles that carry a model's unedited output and name the model.

A package's source-model ids attach to predicted companion roles, and
the contract requires the two to agree in both directions: a predicted
companion with no model id is refused, and a model id for a role that
is not present is refused. So a run that wants its models recorded (and
a machine-produced package that did not record them would have no
provenance at all) writes the predictions under these roles.

In a batch package the cilium prediction is the working cilium mask,
because nothing corrected it, and the nucleus prediction is the model's
nuclei before the nucleus size filter that made the working nucleus mask.
That is what makes the package legible to the annotation surface, which
filters the prediction with its own settings and sees the working mask
diverge from it as soon as anyone edits it.
"""


@dataclass(frozen=True)
class FieldPredictResult:
    """Counts after splitting and filtering, model identities and elapsed inference time
    for one packaged field.
    """

    sample_id: str
    package_dir: Path
    cilium_count: int
    nucleus_count: int
    inference_seconds: float
    cilium_source_model_id: str | None
    nucleus_source_model_id: str | None
    parent_link_count: int
    phase_seconds: Mapping[str, float] | None = None
    """Where the inference time went, phase by phase, when accounted.

    The conditioned cascade times its own phases (nucleus inference, the
    nucleus prior, normalization, cilium inference, postprocessing) and
    this carries that accounting verbatim. ``None`` for a run that
    produced no such accounting (a two-stage field, or a cascade sidecar
    that records no phase times), because an unmeasured phase must read
    as absent, not as zero seconds.
    """
    worker_cold_start: bool | None = None
    """Whether this field paid a worker spawn; ``None`` outside the warm path."""
    unresolved_parent_count: int = 0
    """Cilia whose parent search found nothing in cap and await review.

    Nonzero only on a two-stage field: the cascade's orphan head answers
    the question, the proximity rule cannot. Such a field measures its
    morphology but reports no ciliation rate until those cilia are
    confirmed as orphans or given a parent in the plugin.
    """
    stray_nucleus_pieces_dropped: int = 0
    """Stray pieces of nucleus labels the prediction lost before it was stored.

    Their pixels are not in the package's nucleus mask. A two-stage field
    counts them where its nucleus labels are made one piece each; a
    cascade field reads the count the cascade returns.
    """
    mask_digests: Mapping[str, str] | None = None
    """The digest the written package states for each of its masks, by object type.

    The field's record keeps them as what the model produced, so a later
    save can tell a mask a person changed from one left as found. ``None``
    when the writer reported none; the record then keeps no such digest.
    """


@dataclass(frozen=True)
class FieldPrediction:
    """In-memory prediction arrays, parent links, timing, and provenance for one field
    across either conditioned-cascade or two-stage inference.

    nucleus_labels holds the filtered (or retained) nuclei indexed by parent_links,
    while nucleus_predicted_labels optionally retains the pre-filter model nuclei.
    """

    cilium_labels: np.ndarray
    nucleus_labels: np.ndarray
    parent_links: tuple[ParentLink, ...]
    cilium_count: int
    nucleus_count: int
    inference_seconds: float
    cilium_source_model_id: str | None
    nucleus_source_model_id: str | None
    phase_seconds: Mapping[str, float] | None = None
    """The cascade's own per-phase timing, or ``None`` where none exists."""
    cilium_length_bounds: CiliumLengthBoundsReport | None = None
    """What the cilium detection bounds removed, or ``None`` for a family
    that has no such pass. Carried so the package records the bound the
    field was predicted under; the filtering itself already happened
    inside the inference harness."""
    worker_cold_start: bool | None = None
    """Whether this field paid a persistent worker's spawn and model load.

    For a two-stage field the flag is true when either of its two runs
    spawned a worker, because either spawn is startup cost this field
    paid. ``None`` when no run went through the persistent path.
    """
    stray_nucleus_pieces_dropped: int = 0
    """Stray pieces of nucleus labels dropped before the labels were linked and stored."""
    base_side: PredictedBaseSide | None = None
    """Each cilium's predicted base point, keyed by ``cilium_labels``, from a
    cilium model whose pack lists a supervised base head; ``None`` otherwise.
    Written into the package as predicted basal-body records."""
    nucleus_predicted_labels: np.ndarray | None = None
    """The model's nuclei, one connected piece each, before the size filter
    made ``nucleus_labels`` of them; ``None`` where no filter ran and the two
    are the same."""
    nucleus_instance_provenance: tuple[NucleusInstanceProvenance, ...] = ()
    """The fitted diameter of each nucleus the filter kept on its visible
    arc, keyed by ``nucleus_labels``."""
    nucleus_size_filter: NucleusSizeFilterRecord | None = None
    """The settings the nucleus size filter ran with and what it removed."""

    @property
    def unresolved_parent_count(self) -> int:
        """Links whose search found no parent and that nobody has reviewed."""

        return sum(
            1
            for link in self.parent_links
            if link.assignment_source == "proximity_predicted"
            and link.parent_nucleus_id is None
        )


def _run_inference_from_sources(
    *,
    runner_id: str,
    sources: tuple[ImagePlaneSource, ...],
    pixel_size_um: float,
    log_root: Path,
    extra_env: dict[str, str],
    runner_kwargs: Mapping[str, object] | None = None,
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
):
    """Run from logical image planes while preserving the path-only fast path.

    ``cilium_length_bounds`` is the span the harness holds a cilium runner's
    detections to; a nucleus run is not bounded and leaves it at its default.
    """

    kwargs = {
        "runner_id": runner_id,
        "image_paths": tuple(source.path for source in sources),
        "pixel_size_um": pixel_size_um,
        "log_root": log_root,
        "extra_env": extra_env,
        "cilium_length_bounds": cilium_length_bounds,
    }
    channels = tuple(source.plane_index for source in sources)
    if any(channel is not None for channel in channels):
        kwargs["input_channels"] = channels
    if runner_kwargs is not None:
        kwargs["runner_kwargs"] = dict(runner_kwargs)
    return run_supervised_inference_from_paths(**kwargs)


def _refuse_failed_inference(job: FieldJob, result, *, runner_id: str, what: str) -> None:
    """Raise the driver's per-field failure for an inference that did not run.

    A refusal is raised rather than returned so the driver's per-field
    failure record is written from one place, with the same shape for
    an inference refusal as for a measurement failure.
    """

    if result.failure_report is not None or result.prediction is None:
        report = result.failure_report
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
            message=(
                f"{what} inference failed on {job.sample_id}: "
                f"{getattr(report, 'user_message', None) or 'no prediction returned'}"
            ),
            context={
                "sample_id": job.sample_id,
                "runner_id": runner_id,
                "failure_kind": getattr(report, "failure_kind", None),
                "detail": getattr(report, "detail_message", None),
            },
        )


def _cascade_labels_in_pieces(cilium_labels: np.ndarray, nucleus_labels: np.ndarray) -> bool:
    """Whether a cascade result holds a cilium or nucleus label in disconnected pieces."""

    from ciliascope.instance_edit.normalize import multi_component_label_ids

    return any(
        multi_component_label_ids(np.asarray(labels))
        for labels in (cilium_labels, nucleus_labels)
    )


def _predict_with_cascade(
    job: FieldJob,
    pairing: ModelPairing,
    log_root: Path,
    *,
    allow_multiple_cilia_per_nucleus: bool,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> FieldPrediction:
    """Filter stored nuclei after cascade inference so its internal prior stays
    unfiltered. Split disconnected labels and project the required cascade parentage
    onto the final masks.
    """

    try:
        result = _run_inference_from_sources(
            runner_id=CONDITIONED_CASCADE_RUNNER_ID,
            sources=(job.nucleus_image_source, job.cilium_image_source),
            pixel_size_um=job.pixel_size_um,
            log_root=log_root,
            extra_env=_cascade_env(
                pairing.child_env(),
                nucleus_runner_id=pairing.nucleus_runner_id,
                job=job,
                nucleus_inference=nucleus_inference,
            ),
            runner_kwargs=cilium_runner_kwargs,
            cilium_length_bounds=cilium_length_bounds,
        )
    except CascadeResultInvalid as err:
        # The model ran; what it returned cannot be used. The fault in the
        # result record is kept in the context, not shown.
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MODEL_OUTPUT_INVALID,
            message=(
                "The cascade model returned a result for this image that cannot "
                "be used, so it was not predicted; the run record gives the fault."
            ),
            context={
                "sample_id": job.sample_id,
                "runner_id": CONDITIONED_CASCADE_RUNNER_ID,
                "profile_id": pairing.cilium_profile_id,
                "field": err.field,
                "result_record": str(err.sidecar_path),
                "detail": f"{type(err).__name__}: {err}",
            },
        ) from err
    _refuse_failed_inference(
        job, result, runner_id=CONDITIONED_CASCADE_RUNNER_ID, what="cascade"
    )
    if result.cascade is None:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            message=(
                f"cascade run on {job.sample_id} returned labels but no "
                "parentage; a package built from this would report no "
                "ciliation rate, so the field is recorded as failed "
                "rather than measured into silently empty columns"
            ),
            context={"sample_id": job.sample_id},
        )
    cascade = result.cascade
    model_cilium_labels = np.asarray(result.prediction)
    model_nucleus_labels = np.asarray(cascade.nucleus_instances)
    stray_pieces_dropped = int(getattr(cascade, "nucleus_stray_pieces_dropped", 0))
    # One object is one connected piece. A label the cascade returned in
    # pieces is given one label per piece by the rule the plugin and the
    # two-stage path apply, and stray nucleus pieces are dropped and counted.
    cilium_labels = model_cilium_labels
    nucleus_labels = model_nucleus_labels
    if _cascade_labels_in_pieces(model_cilium_labels, model_nucleus_labels):
        cilium_labels = one_connected_piece_per_cilium_label(model_cilium_labels)
        nuclei = nucleus_labels_one_piece_each(model_nucleus_labels)
        nucleus_labels = nuclei.labels
        stray_pieces_dropped += int(nuclei.stray_pieces_dropped)
    # The cascade's nuclei pass Find's size filter, as a run on one image
    # does, and its links are carried onto the cilia and nuclei stored: a
    # link stands where both its objects were stored whole, and the
    # proximity rule links the rest (a cilium whose nucleus was dropped or
    # split, a cilium split into pieces).
    filtered = _filtered_nuclei(nucleus_labels, job=job, nucleus_filter=nucleus_filter)
    parent_links = tuple(
        record
        for _cilium_id, record in sorted(
            cascade_parent_links_for_masks(
                cascade.parent_assignments,
                cascade.centroid_distances_px(),
                model_cilium_labels=model_cilium_labels,
                model_nucleus_labels=model_nucleus_labels,
                cilium_labels=cilium_labels,
                nucleus_labels=filtered.labels,
                max_distance_px=micrometers_to_pixels(
                    DEFAULT_MAX_PARENT_LINK_DISTANCE_UM, job.pixel_size_um
                ),
                allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
            ).items()
        )
    )
    nucleus_predicted_labels = nucleus_labels
    nucleus_labels = filtered.labels
    cilium_count = len(label_ids(cilium_labels))
    nucleus_count = len(label_ids(nucleus_labels))
    return FieldPrediction(
        cilium_labels=cilium_labels,
        nucleus_labels=nucleus_labels,
        parent_links=parent_links,
        cilium_count=cilium_count,
        nucleus_count=nucleus_count,
        inference_seconds=float(result.elapsed_seconds),
        cilium_source_model_id=result.source_model_id,
        nucleus_source_model_id=cascade.provenance.nucleus_model_id,
        # A sidecar may carry no phase accounting at all; an empty mapping
        # is that same absence, not a run of zero-second phases.
        phase_seconds=(
            {str(name): float(seconds) for name, seconds in cascade.phase_durations_s.items()}
            or None
        ),
        cilium_length_bounds=cascade.provenance.cilium_length_bounds,
        worker_cold_start=result.worker_cold_start,
        stray_nucleus_pieces_dropped=stray_pieces_dropped,
        nucleus_predicted_labels=nucleus_predicted_labels,
        nucleus_instance_provenance=_arc_fit_provenance(filtered),
        nucleus_size_filter=_nucleus_filter_record(nucleus_filter, filtered),
    )


def _nucleus_diameter_px(
    *,
    nucleus_runner_id: str,
    job: FieldJob,
    nucleus_inference: NucleusInferenceParams,
) -> float | None:
    """The nucleus diameter in pixels this field's nucleus model is given.

    The diameter in micrometres converts at this field's pixel size, exactly
    as Find objects converts it for a single image. ``None`` when the
    diameter is to be estimated from the image, when it is wider than the
    image's shorter side, or when the nucleus runner takes no diameter.
    """

    value = nucleus_diameter_env_value(
        runner_id=nucleus_runner_id,
        auto_diameter=nucleus_inference.auto_diameter,
        diameter_um=nucleus_inference.diameter_um,
        pixel_size_um=job.pixel_size_um,
        nucleus_image_shape=(
            None
            if nucleus_inference.auto_diameter
            else image_plane_facts(job.nucleus_image_source)[0]
        ),
    )
    return None if value is None else float(value)


def _nucleus_runner_kwargs(
    *,
    nucleus_runner_id: str,
    job: FieldJob,
    nucleus_inference: NucleusInferenceParams,
) -> dict[str, object] | None:
    """The per-request nucleus diameter for a runner that takes one, else ``None``.

    The diameter goes with every request, ``None`` included, because a warm
    worker serves many fields from one runner: a value fixed when the worker
    started would rescale later fields by the first field's diameter. The
    request record therefore states the diameter the model applied.
    """

    if not runner_consumes_nucleus_diameter(nucleus_runner_id):
        return None
    return {
        "nucleus_diameter_px": _nucleus_diameter_px(
            nucleus_runner_id=nucleus_runner_id,
            job=job,
            nucleus_inference=nucleus_inference,
        )
    }


def _cascade_env(
    env: Mapping[str, str],
    *,
    nucleus_runner_id: str,
    job: FieldJob,
    nucleus_inference: NucleusInferenceParams,
) -> dict[str, str]:
    """``env`` with the diameter the cascade's own nucleus model is given.

    The cascade runs its nucleus model inside its own child, whose warm
    worker is keyed on this variable, so the diameter travels in the
    environment and a field with another diameter gets another worker.
    """

    diameter_px = _nucleus_diameter_px(
        nucleus_runner_id=nucleus_runner_id,
        job=job,
        nucleus_inference=nucleus_inference,
    )
    if diameter_px is None:
        return dict(env)
    return {**env, NUCLEUS_DIAMETER_PX_ENV_VAR: f"{diameter_px:.6f}"}


def _filtered_nuclei(
    nucleus_labels: np.ndarray,
    *,
    job: FieldJob,
    nucleus_filter: NucleusFilterParams,
) -> NucleusPostprocessResult:
    """The nucleus size filter Find objects applies, with the run's settings."""

    return postprocess_nucleus_prediction_for_editing(
        nucleus_labels,
        pixel_size_um=job.pixel_size_um,
        min_nucleus_diameter_um=nucleus_filter.min_diameter_um,
        max_nucleus_diameter_um=nucleus_filter.max_diameter_um,
        recover_edge_truncated=nucleus_filter.recover_edge_truncated,
        min_visible_arc_angle_deg=nucleus_filter.min_visible_arc_angle_deg,
    )


def _nucleus_filter_record(
    nucleus_filter: NucleusFilterParams,
    filtered: NucleusPostprocessResult,
) -> NucleusSizeFilterRecord | None:
    """What the filter ran with and removed, or ``None`` where it could not run."""

    if not filtered.size_filter_applied:
        return None
    return NucleusSizeFilterRecord(
        minimum_diameter_um=float(nucleus_filter.min_diameter_um),
        maximum_diameter_um=(
            None
            if nucleus_filter.max_diameter_um is None
            else float(nucleus_filter.max_diameter_um)
        ),
        recover_edge_truncated=bool(nucleus_filter.recover_edge_truncated),
        minimum_visible_arc_angle_deg=float(nucleus_filter.min_visible_arc_angle_deg),
        nuclei_removed=int(filtered.nuclei_removed),
    )


def _arc_fit_provenance(
    filtered: NucleusPostprocessResult,
) -> tuple[NucleusInstanceProvenance, ...]:
    """The fitted diameter of each nucleus the filter kept on its visible arc."""

    return tuple(
        NucleusInstanceProvenance(
            nucleus_id=int(record.output_label),
            diameter_estimated_from_arc=True,
            visible_arc_angle_deg=float(record.visible_arc_angle_deg),
            fitted_diameter_um=float(record.fitted_diameter_um),
            pixel_set_sha256=nucleus_pixel_digest(filtered.labels, int(record.output_label)),
        )
        for record in filtered.recovery_records
    )


def _cilium_pack_requires_nucleus_prior(pairing: ModelPairing) -> bool:
    """Whether the paired nnU-Net cilium pack expects a derived nucleus-prior plane."""

    from ciliascope.contracts.model_profiles import (
        NNUNET_CILIUM_ARTIFACT_FORMAT,
        NNUNET_CILIUM_RUNNER_ID,
    )
    from ciliascope.inference.profiles.artifact_validators.nnunet_cilium_artifact import (
        MODEL_MANIFEST_FILENAME,
        NnUnetCiliumInferenceManifest,
    )
    from ciliascope.inference.profiles.model_profile_store import (
        ProfileUnknown,
        resolve_profile,
    )

    if pairing.cilium_runner_id != NNUNET_CILIUM_RUNNER_ID:
        return False
    try:
        profile = resolve_profile(
            "cilium",
            pairing.cilium_profile_id,
            include_annotation_assist=True,
            model_root=pairing.model_root,
        )
    except ProfileUnknown:
        return False
    if profile.artifact_format != NNUNET_CILIUM_ARTIFACT_FORMAT or profile.model_dir is None:
        return False
    manifest_path = Path(profile.model_dir) / MODEL_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False
    return NnUnetCiliumInferenceManifest.read_yaml(manifest_path).requires_nucleus_prior


def _predict_two_stage(
    job: FieldJob,
    pairing: ModelPairing,
    log_root: Path,
    *,
    allow_multiple_cilia_per_nucleus: bool,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    retained_payload: SavedMasks | None = None,
    targets: tuple[str, ...] = ("nucleus", "cilium"),
) -> FieldPrediction:
    """Filter new nuclei before prior export and proximity linking. Split disconnected
    cilia and remap base points. Retained masks bypass inference and postprocessing.
    """

    nucleus_result = None
    nuclei = filtered = None
    if "nucleus" in targets:
        nucleus_result = _run_inference_from_sources(
            runner_id=pairing.nucleus_runner_id,
            sources=(job.nucleus_image_source,),
            pixel_size_um=job.pixel_size_um,
            log_root=log_root,
            extra_env=pairing.nucleus_child_env(),
            runner_kwargs=_nucleus_runner_kwargs(
                nucleus_runner_id=pairing.nucleus_runner_id,
                job=job,
                nucleus_inference=nucleus_inference,
            ),
        )
        _refuse_failed_inference(
            job, nucleus_result, runner_id=pairing.nucleus_runner_id, what="nucleus"
        )
        nuclei = nucleus_labels_one_piece_each(np.asarray(nucleus_result.prediction))
        filtered = _filtered_nuclei(nuclei.labels, job=job, nucleus_filter=nucleus_filter)
        nucleus_labels = filtered.labels
    else:
        nucleus_labels = retained_payload.companion_masks.get("nucleus")
        if nucleus_labels is None:
            nucleus_labels = np.zeros_like(retained_payload.mask)
    cilium_result = None
    if "cilium" in targets:
        arity = get_inference_runner(pairing.cilium_runner_id).input_arity
        cilium_sources = (
            (job.nucleus_image_source, job.cilium_image_source)
            if arity == 2
            else (job.cilium_image_source,)
        )
        from ciliascope.inference.profiles.model_profile_store import (
            cilium_runner_role_kwarg,
        )

        effective_cilium_kwargs: dict[str, object] = dict(cilium_runner_kwargs or {})
        if "cilium_role" not in effective_cilium_kwargs:
            effective_cilium_kwargs.update(
                cilium_runner_role_kwarg(
                    pairing.cilium_profile_id,
                    job.cilium_marker_id,
                    model_root=pairing.model_root,
                )
            )
        if _cilium_pack_requires_nucleus_prior(pairing):
            import tempfile
            import tifffile

            with tempfile.TemporaryDirectory(
                prefix="ciliascope-prior-mask-"
            ) as prior_tmp_dir:
                prior_mask_path = Path(prior_tmp_dir) / "nucleus_instances.tif"
                mask_arr = np.asarray(nucleus_labels)
                tifffile.imwrite(
                    str(prior_mask_path),
                    mask_arr.astype(np.uint16 if int(mask_arr.max(initial=0)) <= 65535 else np.int32),
                )
                effective_cilium_kwargs["nucleus_instances_path"] = str(prior_mask_path)
                cilium_result = _run_inference_from_sources(
                    runner_id=pairing.cilium_runner_id,
                    sources=cilium_sources,
                    pixel_size_um=job.pixel_size_um,
                    log_root=log_root,
                    extra_env=pairing.child_env(),
                    runner_kwargs=effective_cilium_kwargs or None,
                    cilium_length_bounds=cilium_length_bounds,
                )
        else:
            cilium_result = _run_inference_from_sources(
                runner_id=pairing.cilium_runner_id,
                sources=cilium_sources,
                pixel_size_um=job.pixel_size_um,
                log_root=log_root,
                extra_env=pairing.child_env(),
                runner_kwargs=effective_cilium_kwargs or None,
                cilium_length_bounds=cilium_length_bounds,
            )
        _refuse_failed_inference(
            job, cilium_result, runner_id=pairing.cilium_runner_id, what="cilium"
        )
    if cilium_result is None:
        cilium_labels = retained_payload.mask
        base_side = None
    else:
        # Each label is made one connected piece here, on what kind of object
        # the image holds and not on what its runner declares: a runner that
        # declares no role is not post-processed by the harness, and its label
        # in two pieces would be stored and then refused at measurement. The
        # links are derived after, so they name the labels that are stored.
        returned_labels = np.asarray(cilium_result.prediction)
        cilium_labels = one_connected_piece_per_cilium_label(returned_labels)
        base_side = getattr(cilium_result, "base_side", None)
        if base_side is not None and cilium_labels is not returned_labels:
            # A label stored in pieces is renumbered piece by piece; each point
            # follows the piece nearest it.
            base_side = replace(
                base_side,
                base_coordinates=points_following_labels(
                    base_side.base_coordinates, before=returned_labels, after=cilium_labels
                ),
            )
    parent_links = predict_parent_links_by_proximity(
        cilium_labels,
        nucleus_labels,
        max_distance_px=micrometers_to_pixels(
            DEFAULT_MAX_PARENT_LINK_DISTANCE_UM, job.pixel_size_um
        ),
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
    )
    return FieldPrediction(
        cilium_labels=cilium_labels,
        nucleus_labels=nucleus_labels,
        parent_links=parent_links,
        cilium_count=len(label_ids(cilium_labels)),
        nucleus_count=len(label_ids(nucleus_labels)),
        inference_seconds=sum(
            float(result.elapsed_seconds)
            for result in (nucleus_result, cilium_result) if result is not None
        ),
        cilium_source_model_id=(
            cilium_result.source_model_id if cilium_result is not None
            else retained_payload.package.prediction_source_model_ids.get("cilium_predicted")
        ),
        nucleus_source_model_id=(
            nucleus_result.source_model_id if nucleus_result is not None
            else retained_payload.package.prediction_source_model_ids.get("nucleus_predicted")
        ),
        # Proximity linking above ran against the labels the detection
        # bounds already left standing, because the harness applies the
        # bound on the way out of the cilium run. What it removed is
        # recorded here so the package says what the field was predicted
        # under.
        cilium_length_bounds=(
            cilium_result.cilium_length_bounds if cilium_result is not None
            else retained_payload.package.cilium_length_bounds
        ),
        worker_cold_start=_combined_cold_start(nucleus_result, cilium_result),
        # The harness drops stray pieces for a runner that declares it
        # segments nuclei and the step above for any other; one of the two
        # counts is zero.
        stray_nucleus_pieces_dropped=(
            int(getattr(nucleus_result, "nucleus_stray_pieces_dropped", 0))
            + (nuclei.stray_pieces_dropped if nuclei is not None else 0)
        ),
        base_side=base_side,
        nucleus_predicted_labels=nuclei.labels if nuclei is not None else None,
        nucleus_instance_provenance=_arc_fit_provenance(filtered) if filtered is not None else (),
        nucleus_size_filter=_nucleus_filter_record(nucleus_filter, filtered) if filtered is not None else None,
    )


def _combined_cold_start(*results) -> bool | None:
    """One field's cold-start fact across however many runs served it.

    A field that paid any worker spawn is a cold-start field: the
    startup cost landed in its wall time whichever of its runs incurred
    it. ``None`` when no run reported the fact, which is how a field
    served entirely outside the persistent path stays silent rather
    than claiming warmth it never had.
    """

    flags = [
        result.worker_cold_start
        for result in results
        if getattr(result, "worker_cold_start", None) is not None
    ]
    if not flags:
        return None
    return any(flags)


def predict_field_masks(
    job: FieldJob,
    pairing: ModelPairing,
    log_root: Path,
    *,
    allow_multiple_cilia_per_nucleus: bool = False,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> FieldPrediction:
    """Predict one field using the conditioned cascade or two-stage proximity pairing
    per ``pairing.uses_conditioned_cascade``, keeping detections within
    ``cilium_length_bounds`` (µm).

    Raises ``CiliaScopeError``: ``BACKEND_NOT_RUNNABLE`` on inference failure,
    ``MODEL_OUTPUT_INVALID`` on unusable cascade output, or
    ``MISSING_MEASUREMENT_INPUT`` if the cascade returns no parentage.
    """

    family = _predict_with_cascade if pairing.uses_conditioned_cascade else _predict_two_stage
    return family(
        job,
        pairing,
        log_root,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
        cilium_runner_kwargs=cilium_runner_kwargs,
        nucleus_filter=nucleus_filter,
        nucleus_inference=nucleus_inference,
        cilium_length_bounds=cilium_length_bounds,
    )


def _package_image(job: FieldJob) -> np.ndarray:
    """Read and stack every channel of ``job.image_channels`` along axis 0 in file order
    so image indices match package channel indices.

    Raises per-field ``CiliaScopeError``: ``LOADER_VALIDATION_FAILED`` on an
    unreadable channel file and ``MEASUREMENT_INPUT_VIOLATION`` if channel plane
    shapes differ.
    """

    def read(source: ImagePlaneSource) -> np.ndarray:
        try:
            return read_image_plane(source)
        except OSError as err:
            if isinstance(err, PermissionError):
                cause = "another program has it open or this account may not read it"
            elif isinstance(err, FileNotFoundError):
                cause = "it is no longer in its folder"
            else:
                cause = "the system refused the read"
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.LOADER_VALIDATION_FAILED,
                message=(
                    f"{Path(source.path).name} could not be read because {cause}, "
                    "so this image was not predicted."
                ),
                context={
                    "sample_id": job.sample_id,
                    "image": str(source.path),
                    "detail": f"{type(err).__name__}: {err}",
                },
            ) from err

    planes = [
        (f"channel {index} ({channel.marker_id or 'no stain'})", read(channel.source))
        for index, channel in enumerate(job.image_channels)
    ]
    (first_name, first_plane), *others = planes
    for name, plane in others:
        if plane.shape != first_plane.shape:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
                message=(
                    f"field {job.sample_id} has {first_name} of shape "
                    f"{first_plane.shape} and {name} of shape {plane.shape}; "
                    "the two are not the same field of view"
                ),
                context={
                    "sample_id": job.sample_id,
                    "shapes": {channel: list(array.shape) for channel, array in planes},
                },
            )
    return np.stack([plane for _name, plane in planes], axis=0)


def field_package_channels(job: FieldJob) -> SampleChannels:
    """Build the file-order :class:`~ciliascope.contracts.channels.SampleChannels` for
    ``job``, recording each channel's stain, ``marker_id_source``, and
    ``source_plane_index``, and declaring unstained channels as ``unknown-stain``.
    """

    stained = SampleChannels(
        assignments=tuple(
            ChannelAssignment(
                index=index,
                marker_id=channel.marker_id,
                marker_id_source=channel.marker_id_source,  # type: ignore[arg-type]
                display_name=channel.marker_id.upper(),
                source_plane_index=channel.source.plane_index,
            )
            for index, channel in enumerate(job.image_channels)
            if channel.marker_id is not None
        )
    )
    return fill_unidentified_channels(
        stained,
        len(job.image_channels),
        source_plane_indices={
            index: int(channel.source.plane_index)
            for index, channel in enumerate(job.image_channels)
            if channel.source.plane_index is not None
        },
    )


def _retained_package_channels(
    job: FieldJob, positions: tuple[int, ...] | None
) -> SampleChannels:
    """The plan's channel declaration for a kept package's channels.

    A kept package stores either every channel of the image, in file order,
    or the channels at ``positions`` of it, in that order; each package
    channel takes the declaration the plan gives the image channel it holds.
    """

    planned = field_package_channels(job)
    if positions is None:
        return planned
    return SampleChannels(
        assignments=tuple(
            replace(planned.for_index(position), index=index)
            for index, position in enumerate(positions)
        )
    )


def field_package_spec_overrides(job: FieldJob) -> SpecOverrides | None:
    """Return :class:`~ciliascope.contracts.channels.SpecOverrides` recording an
    explicitly named cilium channel index and/or ``basal_body_suggestion_disabled``,
    or ``None`` when neither is overridden.
    """

    overrides = SpecOverrides(
        cilium_bootstrap_channel_index=(
            job.channel_index_of(job.cilium_image_source)
            if job.cilium_model_channel_named
            else None
        ),
        basal_body_suggestion_disabled=job.basal_body_suggestion_disabled,
    )
    return overrides if overrides.overrides_anything() else None


def field_record_named_for_the_image(job: FieldJob) -> dict[str, object]:
    """The field record's entries holding the channel decisions made for the image alone.

    Its record of settings is removed once the image has a package, so a
    later folder run reads these from the field record and plans the image
    as this run did (:class:`~ciliascope.io.folder_run_layout.NamedForTheImage`);
    empty when none were made.
    """

    return job.named_for_the_image.to_record()


def write_field_package(
    job: FieldJob,
    prediction: FieldPrediction,
    *,
    pairing: ModelPairing,
    package_dir: Path,
    annotator: str,
    plugin_version: str | None,
    allow_multiple_cilia_per_nucleus: bool = False,
) -> int:
    """Write all channels, predictions, working masks and provenance to a sample
    package. Return the number of parent links.
    """

    image = _package_image(job)
    parent_links = prediction.parent_links
    cilium_labels = prediction.cilium_labels
    nucleus_labels = prediction.nucleus_labels

    acquisition_slots = {
        name: slot
        for name, slot in (("microscope", job.microscope), ("objective", job.objective))
        if slot is not None
    }

    source_fingerprint = field_source_fingerprint(
        job.sample_id,
        {
            f"channel_{index}": channel.source.path
            for index, channel in enumerate(job.image_channels)
        },
        fov_identity=job.sample_id,
    )

    write_sample_package(
        package_dir=package_dir,
        sample_id=job.sample_id,
        image=image,
        mask=cilium_labels,
        pixel_size_um=job.pixel_size_um,
        pixel_size_um_source=job.pixel_size_source,
        pixel_size_um_cross_checked_sources=job.pixel_size_cross_checked_sources,
        pixel_size_um_cross_check_drift_warning_absolute_um_per_px=(
            job.pixel_size_cross_check_drift_warning_um_per_px
        ),
        pixel_size_um_cross_checked_stated_um_per_px=(
            job.pixel_size_cross_checked_stated_um_per_px
        ),
        pixel_size_um_stated_by_channel=job.pixel_size_stated_by_channel,
        annotator=annotator,
        slide_id=None,
        # The identity is composed from the source folder's name and the
        # field-of-view prefix the convention's rules split out of the
        # channel filenames; see SAMPLE_ID_SOURCE for why the filename is
        # the source recorded.
        sample_id_source=SAMPLE_ID_SOURCE,
        sample_id_source_recipe_id=SAMPLE_ID_RECIPE_ID,
        annotator_source="user_supplied",
        slide_id_source=None,
        metadata_slots={
            "sample_id": MetadataSlot(
                job.sample_id, SAMPLE_ID_SOURCE, SAMPLE_ID_RECIPE_ID
            ),
            "pixel_size_um": MetadataSlot(
                job.pixel_size_um, job.pixel_size_source
            ),
            "annotator": MetadataSlot(annotator, "user_supplied"),
            "slide_id": MetadataSlot(None, None),
            **acquisition_slots,
        },
        source_fingerprint=source_fingerprint,
        plugin_version=plugin_version,
        mask_schema=CILIUM_MASK_SCHEMA,
        companion_masks={
            NUCLEUS_COMPANION_ROLE: (
                nucleus_labels,
                NUCLEUS_COMPANION_SCHEMA,
            ),
            NUCLEUS_PREDICTED_ROLE: (
                (
                    nucleus_labels
                    if prediction.nucleus_predicted_labels is None
                    else prediction.nucleus_predicted_labels
                ),
                NUCLEUS_COMPANION_SCHEMA,
            ),
            CILIUM_PREDICTED_ROLE: (
                cilium_labels,
                CILIUM_MASK_SCHEMA,
            ),
        },
        parent_links=parent_links,
        basal_body_annotations=(
            prediction.base_side.basal_body_annotations(
                source_model_profile_id=prediction.cilium_source_model_id
            )
            if prediction.base_side is not None
            else None
        ),
        object_cardinality=object_cardinality_for_multiciliated(
            allow_multiple_cilia_per_nucleus
        ),
        channels=field_package_channels(job),
        spec_overrides=field_package_spec_overrides(job),
        # The definitions of the lab's own markers the job names, as the
        # plan read them, so the package means the same on every machine.
        carried_marker_entries=job.marker_entries,
        overlay_source_planes=(
            tuple(int(channel.source.plane_index) for channel in job.image_channels)
            if job.overlay_derived
            and all(channel.source.plane_index is not None for channel in job.image_channels)
            else None
        ),
        overlay_source_plane_count=(job.source_plane_count if job.overlay_derived else None),
        overlay_derived=job.overlay_derived,
        # The cilium id comes from the run that produced the labels; the
        # nucleus id comes from the pairing the operator chose, which is
        # the model that actually ran. The cascade's own provenance
        # records the nucleus model the cilium artifact was *trained*
        # against, which is a different claim and can differ from the
        # one paired at run time.
        prediction_source_model_ids={
            CILIUM_PREDICTED_ROLE: prediction.cilium_source_model_id,
            NUCLEUS_PREDICTED_ROLE: pairing.nucleus_profile_id,
        },
        prediction_source_model_identities={
            CILIUM_PREDICTED_ROLE: pairing.cilium_model_identity,
            NUCLEUS_PREDICTED_ROLE: pairing.nucleus_model_identity,
        },
        cilium_length_bounds=prediction.cilium_length_bounds,
        # A folder run writes the prediction's objects as it placed them.
        cilium_length_bounds_objects_edited_by_hand=(
            None if prediction.cilium_length_bounds is None else False
        ),
        nucleus_instance_provenance=prediction.nucleus_instance_provenance,
        nucleus_size_filter=prediction.nucleus_size_filter,
    )
    return len(parent_links)


def predict_field(
    job: FieldJob,
    *,
    pairing: ModelPairing,
    annotator: str,
    field_dir: Path,
    plugin_version: str | None,
    log_root: Path | None = None,
    allow_multiple_cilia_per_nucleus: bool = False,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    retained_package_dir: Path | None = None,
    prediction_targets: tuple[str, ...] | None = None,
    retained_channel_positions: tuple[int, ...] | None = None,
) -> FieldPredictResult:
    """Predict one field without measuring. Verify image bytes and channel positions
    before moving a retained package and updating selected types. Reject conflicts
    with annotations or an incompatible partial cascade.
    """

    field_dir.mkdir(parents=True, exist_ok=True)
    package_dir = field_dir / "package"
    if log_root is None:
        log_root = field_dir / "logs"

    retained = None if retained_package_dir is None else load_saved_masks(retained_package_dir)
    targets = prediction_targets or (("nucleus", "cilium") if retained is None else prediction_targets_for_status(
        prediction_status_from_payload(retained)
    ))
    if retained is not None:
        source_image = _package_image(job)
        if retained_channel_positions is not None:
            if (len(retained_channel_positions) != len(retained.image)
                    or len(set(retained_channel_positions)) != len(retained_channel_positions)
                    or any(position < 0 or position >= len(source_image) for position in retained_channel_positions)):
                raise CiliaScopeError(
                    code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
                    message='The saved channel positions do not belong to this source image.',
                    context={'sample_id': job.sample_id},
                )
            source_image = source_image[list(retained_channel_positions)]
        if not np.array_equal(source_image, retained.image):
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
                message="The source image differs from the saved package; missing objects cannot be added to masks of another image.",
                context={"sample_id": job.sample_id},
            )
    if retained is not None and pairing.uses_conditioned_cascade and "cilium" in targets:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
            message="The conditioned cascade cannot find cilia while keeping saved nuclei. Choose separate models or explicitly find both again.",
            context={"sample_id": job.sample_id},
        )
    if retained is not None and pairing.uses_conditioned_cascade and targets == ('nucleus',) and any(
        link.assignment_source in ('model_cascade', 'model_cascade_demoted')
        for link in retained.package.parent_links
    ):
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
            message='This model cannot find nuclei alone while keeping the saved cilia and their model-assigned parents.',
            context={'sample_id': job.sample_id},
        )
    predict_masks = predict_field_masks if retained is None else _predict_two_stage
    partial_kwargs = {} if retained is None else {"retained_payload": retained, "targets": targets}
    prediction = predict_masks(
        job,
        pairing,
        log_root,
        allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
        cilium_runner_kwargs=cilium_runner_kwargs,
        nucleus_filter=nucleus_filter,
        nucleus_inference=nucleus_inference,
        cilium_length_bounds=cilium_length_bounds,
        **partial_kwargs,
    )
    if retained is None:
        parent_link_count = write_field_package(
            job,
            prediction,
            pairing=pairing,
            package_dir=package_dir,
            annotator=annotator,
            plugin_version=plugin_version,
            allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
        )
    else:
        retained_package_dir.rename(package_dir)
        try:
            parent_link_count = add_missing_predictions(
                package_dir, retained, prediction, pairing, targets, plugin_version=plugin_version,
                channels=_retained_package_channels(job, retained_channel_positions),
                carried_marker_entries=tuple(job.marker_entries),
                object_cardinality=object_cardinality_for_multiciliated(
                    allow_multiple_cilia_per_nucleus
                ),
            )
        except ValueError as error:
            raise CiliaScopeError(
                code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
                message=f"The prediction cannot be combined with the saved annotations: {error}",
                context={"sample_id": job.sample_id},
            ) from error
        from ciliascope.io.package.object_counts import package_object_counts

        counts = package_object_counts(package_dir)
        prediction = replace(
            prediction, cilium_count=counts.cilium_count, nucleus_count=counts.nucleus_count,
            parent_links=load_sample_package(package_dir).parent_links,
        )
    return FieldPredictResult(
        sample_id=job.sample_id,
        package_dir=package_dir,
        cilium_count=prediction.cilium_count,
        nucleus_count=prediction.nucleus_count,
        inference_seconds=prediction.inference_seconds,
        cilium_source_model_id=prediction.cilium_source_model_id,
        nucleus_source_model_id=prediction.nucleus_source_model_id,
        parent_link_count=parent_link_count,
        mask_digests=_written_mask_digests(package_dir),
        phase_seconds=prediction.phase_seconds,
        worker_cold_start=prediction.worker_cold_start,
        unresolved_parent_count=prediction.unresolved_parent_count,
        stray_nucleus_pieces_dropped=prediction.stray_nucleus_pieces_dropped,
    )


def _written_mask_digests(package_dir: Path) -> dict[str, str]:
    """The digests the package just written states for its two masks."""

    written = load_sample_package(package_dir)
    digests = {"cilium": written.mask_sha256}
    nucleus = written.companion_masks.get("nucleus")
    if nucleus is not None:
        digests["nucleus"] = nucleus.sha256
    return digests


def prediction_depends_on_nuclei(pairing: ModelPairing) -> bool:
    """Whether cilium inference consumes the saved or newly found nucleus mask."""
    return pairing.uses_conditioned_cascade or _cilium_pack_requires_nucleus_prior(pairing)


@dataclass
class PairingLookups:
    """Facts of one model pairing that every image's settings share, each read once.

    Both facts come from the cilium model's manifest, found among the
    installed model packs under the pairing's model root and read from
    disk. Whoever describes many images under one pairing (a folder run, a
    refresh of the image list) makes one of these and passes it for every
    image, so the manifest is read once rather than once per image.
    """

    pairing: ModelPairing
    _depends_on_nuclei: bool | None = None
    _stain_roles: dict[str | None, dict[str, object]] = field(default_factory=dict)

    def depends_on_nuclei(self) -> bool:
        if self._depends_on_nuclei is None:
            self._depends_on_nuclei = prediction_depends_on_nuclei(self.pairing)
        return self._depends_on_nuclei

    def stain_role(self, marker_id: str | None) -> dict[str, object]:
        """The runner argument that asks the cilium model to read ``marker_id``."""
        from ciliascope.inference.profiles import model_profile_store

        if marker_id not in self._stain_roles:
            self._stain_roles[marker_id] = model_profile_store.cilium_runner_role_kwarg(
                self.pairing.cilium_profile_id, marker_id, model_root=self.pairing.model_root,
            )
        return self._stain_roles[marker_id]


def prediction_settings_for_job(
    job: FieldJob, pairing: ModelPairing, *,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    lookups: PairingLookups | None = None,
) -> dict[str, dict[str, object]]:
    """Return ``{"nucleus": ..., "cilium": ...}`` per-type settings for ``job`` via
    :func:`prediction_settings_for_channels`, reusing ``lookups`` across images.

    Raises ``CiliaScopeError`` (``MISSING_MEASUREMENT_INPUT``) if a source channel
    file cannot be stat'd or read.
    """
    try:
        return _prediction_settings_for_job(
            job, pairing, nucleus_filter=nucleus_filter, nucleus_inference=nucleus_inference,
            cilium_length_bounds=cilium_length_bounds, cilium_runner_kwargs=cilium_runner_kwargs,
            lookups=lookups,
        )
    except OSError as error:
        raise CiliaScopeError(
            code=CiliaScopeErrorCode.MISSING_MEASUREMENT_INPUT,
            message='A source channel could not be read.',
            context={'sample_id': job.sample_id, 'detail': str(error)},
        ) from error


def _prediction_settings_for_job(
    job: FieldJob, pairing: ModelPairing, *,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    lookups: PairingLookups | None = None,
) -> dict[str, dict[str, object]]:
    """The per-type model inputs a folder Find would use for one image."""
    return prediction_settings_for_channels(
        pairing, nucleus_channel={"path": str(job.nucleus_image_source.path.resolve()),
            "plane_index": job.nucleus_image_source.plane_index, "marker_id": job.nucleus_marker_id},
        cilium_channel={"path": str(job.cilium_image_source.path.resolve()),
            "plane_index": job.cilium_image_source.plane_index, "marker_id": job.cilium_marker_id},
        pixel_size_um=job.pixel_size_um, nucleus_filter=nucleus_filter,
        nucleus_inference=nucleus_inference, cilium_length_bounds=cilium_length_bounds,
        cilium_runner_kwargs=cilium_runner_kwargs, lookups=lookups,
    )


def prediction_settings_for_channels(
    pairing: ModelPairing, *, nucleus_channel: Mapping[str, object],
    cilium_channel: Mapping[str, object], pixel_size_um: float,
    nucleus_filter: NucleusFilterParams, nucleus_inference: NucleusInferenceParams,
    cilium_length_bounds: CiliumLengthBounds, cilium_runner_kwargs: Mapping[str, object] | None,
    lookups: PairingLookups | None = None,
) -> dict[str, dict[str, object]]:
    """Describe prediction from declared channels without opening their images."""
    if lookups is None:
        lookups = PairingLookups(pairing)
    kwargs = dict(cilium_runner_kwargs or {})
    if "cilium_role" not in kwargs:
        kwargs.update(lookups.stain_role(cilium_channel["marker_id"]))
    kwargs.pop("nucleus_instances_path", None)
    depends = lookups.depends_on_nuclei()
    two_inputs = pairing.uses_conditioned_cascade or get_inference_runner(pairing.cilium_runner_id).input_arity == 2
    nucleus, cilium = nucleus_channel, cilium_channel
    result = {}
    for target, identity, inputs, parameters in (
        ("nucleus", pairing.nucleus_model_identity, [nucleus], nucleus_settings_fingerprint(nucleus_filter, nucleus_inference)),
        ("cilium", pairing.cilium_model_identity, [nucleus, cilium] if two_inputs else [cilium],
         cilium_prediction_parameters(kwargs, cilium_length_bounds)),
    ):
        result[target] = prediction_settings_for_type(
            target, model_identity=identity, input_channels=inputs,
            pixel_size_um=pixel_size_um, parameters=parameters,
            depends_on_nuclei=target == "cilium" and depends,
            nucleus_prediction=result.get('nucleus') if target == 'cilium' and pairing.uses_conditioned_cascade else None,
        )
    return result


def _predict_settings_fingerprint(
    *,
    pairing: ModelPairing,
    annotator: str,
    job: FieldJob,
    allow_multiple_cilia_per_nucleus: bool = False,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    hash_sources: bool = True,
    lookups: PairingLookups | None = None,
) -> dict[str, object]:
    """Build the prediction reuse key combining legacy paired settings (models, object
    cardinality, nucleus/cilium detection parameters, runner kwargs, channel/source
    inputs, annotator) with ``prediction_settings_by_type``. It omits
    measurement-profile settings.
    """

    settings: dict[str, object] = {
        "cilium_uses_conditioned_cascade": pairing.uses_conditioned_cascade,
        "object_cardinality": (
            "multiple_per_nucleus"
            if allow_multiple_cilia_per_nucleus
            else "one_per_nucleus"
        ),
        "cilium_model_content_sha256": (
            pairing.cilium_model_identity.content_sha256 or ""
        ),
        "nucleus_model_content_sha256": (
            pairing.nucleus_model_identity.content_sha256 or ""
        ),
        "cilium_profile_id": pairing.cilium_profile_id,
        "nucleus_profile_id": pairing.nucleus_profile_id,
        "annotator": annotator,
        **nucleus_settings_fingerprint(nucleus_filter, nucleus_inference),
        **cilium_length_bounds_fingerprint(cilium_length_bounds),
        **_field_input_settings(job, hash_sources=hash_sources),
    }
    if cilium_runner_kwargs is not None:
        settings["cilium_runner_kwargs"] = {
            key: cilium_runner_kwargs[key] for key in sorted(cilium_runner_kwargs)
        }
    settings["prediction_settings_by_type"] = prediction_settings_for_job(
        job, pairing, nucleus_filter=nucleus_filter, nucleus_inference=nucleus_inference,
        cilium_length_bounds=cilium_length_bounds, cilium_runner_kwargs=cilium_runner_kwargs,
        lookups=lookups,
    )
    return settings


def cilium_length_bounds_fingerprint(bounds: CiliumLengthBounds) -> dict[str, object]:
    """The cilium length span a field's cilia were kept under, for its reuse key.

    The span decides which detections reach the package, so a field
    predicted under another span is not the field this run would produce.
    """

    return {
        "cilium_length_bounds": {
            "minimum_length_um": float(bounds.minimum_length_um),
            "maximum_length_um": float(bounds.maximum_length_um),
        }
    }


def nucleus_settings_fingerprint(
    nucleus_filter: NucleusFilterParams,
    nucleus_inference: NucleusInferenceParams,
) -> dict[str, object]:
    """The nucleus settings a field's nuclei were predicted under, for its reuse key."""

    return {
        "nucleus_filter": {
            "min_diameter_um": float(nucleus_filter.min_diameter_um),
            "max_diameter_um": (
                None
                if nucleus_filter.max_diameter_um is None
                else float(nucleus_filter.max_diameter_um)
            ),
            "recover_edge_truncated": bool(nucleus_filter.recover_edge_truncated),
            "min_visible_arc_angle_deg": float(nucleus_filter.min_visible_arc_angle_deg),
        },
        "nucleus_inference": {
            "auto_diameter": bool(nucleus_inference.auto_diameter),
            # The diameter decides nothing while it is estimated from the image.
            "diameter_um": (
                None if nucleus_inference.auto_diameter else float(nucleus_inference.diameter_um)
            ),
        },
    }


def _allow_multiple_for_existing_package(
    field_dir: Path,
    *,
    default: bool,
) -> bool:
    """Keep a valid field package's declaration; use the raw-field default otherwise.

    A found image keeps the object type its package declares, which a person
    sets per image; the folder's setting applies to images not yet found.
    The image list reads the same declaration from the package manifest,
    so it and the run agree on which images a changed setting sends back
    to Find.
    """

    package_dir = field_dir / PACKAGE_DIRNAME
    if not (package_dir / "sample.yaml").is_file():
        return default
    try:
        package = load_sample_package(package_dir)
    except (KeyError, OSError, TypeError, UnicodeError, ValueError):
        return default
    return package.object_cardinality == "multiple_per_nucleus"


def _completed_predict_record(
    field_dir: Path,
    *,
    settings: dict[str, object],
) -> dict[str, object] | None:
    """Reuse a saved field when channel stains and per-type settings still match or hand
    edits protect the affected types. Ignore annotator changes. Return None if
    prediction is needed.
    """

    record = read_field_record(field_dir)
    if record is None:
        return None
    if not (field_dir / PACKAGE_DIRNAME).is_dir():
        # The record claims a package but its directory is gone. Trust
        # the files over the claim, exactly as the measure-side reuse
        # trusts the tables over their record.
        return None
    if field_record_is_edited(record) and not (field_dir / PACKAGE_DIRNAME / 'sample.yaml').is_file():
        return None
    facts = prediction_status_from_record(record, has_package=True)
    facts = replace(
        facts, legacy_pair_current=paired_settings_match(record, settings),
        package_settings_current=package_settings_match(record, settings),
    )
    requested = dict(settings['prediction_settings_by_type'])
    if requested['cilium'].get('depends_on_nuclei') and not settings.get('cilium_uses_conditioned_cascade'):
        requested['cilium'] = {**requested['cilium'], 'nucleus_prior_revision': facts.nucleus_revision}
    return record if not prediction_targets_for_status(
        facts, requested_settings=requested,
        coupled=bool(settings.get('cilium_uses_conditioned_cascade')),
    ) else None


def _reuse_detail(record: Mapping[str, object]) -> str:
    """Say why a field was left as it is: a person's edit, or an unchanged prediction."""

    if field_record_is_edited(dict(record)):
        return "edited by hand, kept"
    return "drawn by hand, kept" if record.get("origin") == "drawn" else "already predicted, reusing"


def _predict_field_record(
    field_dir: Path,
    *,
    job: FieldJob,
    result: FieldPredictResult,
    settings: dict[str, object],
    package_dir: Path,
    retained_targets: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """The record a field has once the package predicted at ``package_dir`` is in place.

    It carries the generation the field's record has now; putting the
    package in place moves it on
    (:func:`~ciliascope.batch.records.install_package_with_record`).
    """

    prior = read_field_record(field_dir)
    record = {
        "status": "predicted",
        "sample_id": job.sample_id,
        "source_folder": str(job.source_folder),
        "field_prefix": job.field_prefix,
        "nucleus_image": str(job.nucleus_image_path),
        "cilium_image": str(job.cilium_image_path),
        **field_record_stains(job),
        "pixel_size_um": job.pixel_size_um,
        "pixel_size_um_source": job.pixel_size_source,
        "cilium_count": result.cilium_count,
        "nucleus_count": result.nucleus_count,
        "parent_link_count": result.parent_link_count,
        "unresolved_parent_count": result.unresolved_parent_count,
        "inference_seconds": result.inference_seconds,
        "predict_settings": settings,
        "prediction_roles": [NUCLEUS_PREDICTED_ROLE, CILIUM_PREDICTED_ROLE],
        "prediction_settings_by_type": dict(settings["prediction_settings_by_type"]),
    }
    if result.phase_seconds:
        record["phase_seconds"] = dict(result.phase_seconds)
    if result.worker_cold_start is not None:
        record["worker_cold_start"] = bool(result.worker_cold_start)
    if job.nucleus_image_source.plane_index is not None:
        record["nucleus_image_plane"] = job.nucleus_image_source.plane_index
    if job.cilium_image_source.plane_index is not None:
        record["cilium_image_plane"] = job.cilium_image_source.plane_index
    record.update(field_record_named_for_the_image(job))
    if prior is not None:
        record["generation"] = _field_generation(prior)
    if retained_targets is not None:
        # Per-type records decide prediction reuse for this mixed package.
        # The kept type's paired settings stay as they were; the channel
        # declaration and object type are the ones the package was just
        # rewritten under, so a later run of the same plan finds nothing.
        if prior is not None and isinstance(prior.get('predict_settings'), Mapping):
            record['predict_settings'] = dict(prior['predict_settings'])
            for target in retained_targets:
                for key, value in settings.items():
                    if key.startswith(f'{target}_'):
                        record['predict_settings'][key] = value
            for key in ('channels', 'object_cardinality'):
                if key in settings:
                    record['predict_settings'][key] = settings[key]
        record["prediction_roles"] = list(load_sample_package(package_dir).prediction_source_model_ids)
        record["predicted_object_types"] = list(retained_targets)
        if prior is not None:
            kept_record = dict(prior)
            kept_record.pop("settings", None)
            kept_record.pop("predict_settings", None)
            kept_record.update(record)
            record = kept_record
            record["edited"] = field_record_is_edited(prior)
            record["origin"] = "found"
            if record["edited"]:
                record["status"] = "edited"
            if "cilium" not in retained_targets:
                for key in ("cilium_image", "cilium_image_plane", "cilium_marker_id", "marker_id_source"):
                    record.pop(key, None)
                    if key in prior:
                        record[key] = prior[key]
    digests = result.mask_digests or {}
    type_settings = dict((prior or {}).get("prediction_settings_by_type") or {}) if retained_targets is not None else {}
    for target in retained_targets or ("nucleus", "cilium"):
        type_settings[target] = dict(settings["prediction_settings_by_type"][target])
        if target in digests:
            type_settings[target]["result_mask_sha256"] = digests[target]
    nucleus_revision = int((prior or {}).get('nucleus_revision', 0)) + int(retained_targets is None or 'nucleus' in retained_targets)
    record['nucleus_revision'] = nucleus_revision
    if (retained_targets is None or 'cilium' in retained_targets) and type_settings['cilium'].get('depends_on_nuclei') and not settings.get('cilium_uses_conditioned_cascade'):
        type_settings['cilium']['nucleus_prior_revision'] = nucleus_revision
    record["prediction_settings_by_type"] = type_settings
    if retained_targets is None or "cilium" in retained_targets:
        from ciliascope.io.folder_run_layout import CILIUM_CHANNEL_MOVED_KEY, FOLDER_STAINS_NOT_IN_PACKAGE_KEY
        record.pop(CILIUM_CHANNEL_MOVED_KEY, None)
        record.pop(FOLDER_STAINS_NOT_IN_PACKAGE_KEY, None)
    # Of the pixel size, the record says what the field's package says.
    return with_package_pixel_size_record(record, package_dir)


def _pairing_identity_block(pairing: ModelPairing) -> dict[str, str]:
    """Return the four model identity fields stored in the prediction run record so
    :func:`ciliascope.batch.measure._measure_settings_from_record` can rebuild its
    reuse key without resolving a
    :class:`~ciliascope.batch.model_pairing.ModelPairing`.
    """

    return {
        "cilium_model_content_sha256": (
            pairing.cilium_model_identity.content_sha256 or ""
        ),
        "nucleus_model_content_sha256": (
            pairing.nucleus_model_identity.content_sha256 or ""
        ),
        "cilium_profile_id": pairing.cilium_profile_id,
        "nucleus_profile_id": pairing.nucleus_profile_id,
    }


PARTIAL_PREDICT_REVIEW_STATUS = (
    "In images with saved masks, only missing or stale model-produced object types were predicted. "
    "Each package retains the annotations and model identities of the objects "
    "it already held. Images recorded as reused kept their entire package. "
    "The packages are open for editing before any measurement runs."
)


def _prediction_review_status(summary: BatchRunSummary) -> str:
    if any(
        (read_field_record(summary.output_dir / FIELDS_DIRNAME / outcome.sample_id) or {}).get(
            "predicted_object_types"
        )
        for outcome in summary.outcomes if outcome.status == "predicted"
    ):
        return PARTIAL_PREDICT_REVIEW_STATUS
    if any(outcome.status == "reused" for outcome in summary.outcomes):
        return MIXED_REVIEW_STATUS
    return PREDICT_REVIEW_STATUS


def _write_predict_run_record(
    summary: BatchRunSummary,
    *,
    plans: tuple[FolderPlan, ...],
) -> None:
    pairing = summary.pairing
    assert pairing is not None  # a prediction pass always carries its pairing
    write_yaml(
        summary.output_dir / RUN_RECORD_NAME,
        {
            "kind": "batch_measurement_run",
            "phase": "predicted",
            "cohort_name": summary.cohort_name,
            "cancelled": summary.cancelled,
            # How the prediction pass ended, by the rule every run record
            # uses (``BatchRunSummary.terminal_status``). With ``phase``
            # ``predicted`` it describes the prediction pass only; a reader
            # after a measurement's status must not take it for one.
            "terminal_status": summary.terminal_status,
            "run_error": summary.run_error,
            "run_error_detail": summary.run_error_detail,
            "annotator": summary.annotator,
            "models": {
                "model_root": (
                    None if pairing.model_root is None else str(pairing.model_root)
                ),
                "cilium": pairing.cilium_model_identity.to_dict(),
                "nucleus": pairing.nucleus_model_identity.to_dict(),
            },
            "pairing_identity": _pairing_identity_block(pairing),
            "sources": [
                {
                    "folder": str(plan.folder),
                    **channel_convention_record(plan.convention),
                    "field_count": len(plan.jobs),
                    "unclassified_files": [str(p) for p in plan.skipped],
                    "fields_missing_a_channel": list(plan.incomplete),
                    "fields_missing_a_channel_reasons": [
                        {"field": prefix, "reason": reason}
                        for prefix, reason in plan.incomplete_reasons
                    ],
                    "fields_unreadable": [prefix for prefix, _ in plan.unreadable],
                    "fields_unreadable_reasons": [
                        {"field": prefix, "reason": reason}
                        for prefix, reason in plan.unreadable
                    ],
                    "fields_uncalibrated": list(plan.uncalibrated),
                    "pixel_size_reports": list(plan.pixel_size_reports),
                    "fields_calibration_conflict": [
                        conflict.field_prefix
                        for conflict in plan.calibration_conflicts
                    ],
                    "calibration_conflicts": [
                        conflict.as_record()
                        for conflict in plan.calibration_conflicts
                    ],
                    "fields_on_another_cilium_stain": [
                        image.as_record() for image in plan.on_another_cilium_stain
                    ],
                }
                for plan in plans
            ],
            "fields": [
                _field_record_entry(outcome) for outcome in summary.outcomes
            ],
            "review_status": _prediction_review_status(summary),
        },
    )


_PREDICTING_PACKAGE_DIRNAME = ".package.predicting"


def _recover_orphaned_package(field_dir: Path) -> None:
    """Finish or roll back an interrupted package swap (``.package.superseded``,
    ``.package.incoming``, ``.package.outgoing``) via
    :func:`~ciliascope.io.folder_run_layout.restore_interrupted_package_swap` before
    reading ``field_dir``.
    """

    restore_interrupted_package_swap(field_dir)


def _stage_existing_package_aside(field_dir: Path) -> Path | None:
    """Move an occupied package slot aside, returning where it went or ``None``.

    Lets the package writer, which refuses an occupied slot, write a fresh
    prediction where a live prediction already sat, while keeping the old
    package recoverable until the new one is written.
    """

    package_dir = field_dir / PACKAGE_DIRNAME
    if not package_dir.exists():
        return None
    superseded = field_dir / SUPERSEDED_PACKAGE_DIRNAME
    if superseded.exists():
        shutil.rmtree(superseded)
    package_dir.rename(superseded)
    return superseded


def _discard_superseded_package(superseded: Path | None) -> None:
    """Drop the staged package once its replacement is written."""

    if superseded is not None and superseded.exists():
        shutil.rmtree(superseded)


def _predict_batch_unchecked(
    folders: list[str | Path],
    *,
    output_dir: str | Path,
    pairing: ModelPairing,
    annotator: str,
    plugin_version: str | None,
    cohort_name: str,
    convention_name: str | None = None,
    convention: ChannelConvention | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    packed_cilium_model_channel: int | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
    stain_corrections: StainCorrections | None = None,
    cohort_root: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
    progress_events: ProgressSink | None = None,
    should_cancel: Callable[[], bool] | None = None,
    allow_multiple_cilia_per_nucleus: bool = False,
    skip_sample_ids: Iterable[str] = (),
    overwrite_existing: bool = False,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
    _attempt_state: dict[str, object],
) -> BatchRunSummary:
    """The prediction pass; :func:`predict_batch` records a stop part way."""

    refuse_writing_into_ciliaml_measurement(output_dir)

    output_root = Path(output_dir)
    plans = plan_folders(
        folders,
        convention_name=convention_name,
        convention=convention,
        cohort_root=cohort_root,
        packed_channel_bindings=packed_channel_bindings,
        packed_cilium_model_channel=packed_cilium_model_channel,
        image_channel_decisions=image_channel_decisions,
        pixel_size_decisions=pixel_size_decisions,
        run_folder=output_root,
        stain_corrections=stain_corrections,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    summary = BatchRunSummary(
        output_dir=output_root,
        annotator=annotator,
        pairing=pairing,
        cohort_name=cohort_name,
    )
    _attempt_state["summary"] = summary
    _attempt_state["plans"] = plans
    for plan in plans:
        summary.skipped_files.extend(str(path) for path in plan.skipped)
        summary.incomplete_fields.extend(
            f"{plan.folder.name}: {prefix}" for prefix in plan.incomplete
        )
        summary.unreadable_fields.extend(
            f"{plan.folder.name}: {prefix}" for prefix, _ in plan.unreadable
        )
        summary.uncalibrated_fields.extend(
            f"{plan.folder.name}: {prefix}" for prefix in plan.uncalibrated
        )
        summary.calibration_conflict_fields.extend(
            f"{plan.folder.name}: {conflict.field_prefix}"
            for conflict in plan.calibration_conflicts
        )

    emit = select_progress_sink(progress, progress_events)

    skip = set(skip_sample_ids)
    jobs = [(plan, job) for plan in plans for job in plan.jobs]
    # A field the plan excluded never reaches the loop below; its row would
    # otherwise read as queued after the run is over.
    root_path = None if cohort_root is None else Path(cohort_root)
    for plan in plans:
        # The sentence saying which channel an image lacks goes with its
        # event, so the image's line gives it where the image is named.
        which_channel = dict(plan.incomplete_reasons)
        for prefix, reason, sentence in (
            *((p, "missing a channel", which_channel.get(p)) for p in plan.incomplete),
            *((p, "can't be read", sentence) for p, sentence in plan.unreadable),
            *((p, "no pixel size", None) for p in plan.uncalibrated),
            *(
                (c.field_prefix, "pixel-size sources conflict", None)
                for c in plan.calibration_conflicts
            ),
        ):
            emit(FieldProgress(
                sample_id=sample_id_for(plan.folder, prefix, root=root_path),
                index=0, total=len(jobs), phase="skipped", outcome="skipped",
                detail=reason, message=sentence,
            ))
        for image in plan.on_another_cilium_stain:
            record_image_on_another_cilium_stain(
                image, source_folder=str(plan.folder), index=0, total=len(jobs),
                summary=summary, emit=emit,
            )
    def record_field_failure(
        plan, job: FieldJob, index: int, err: CiliaScopeError, *, elapsed_seconds: float | None = None,
    ) -> None:
        emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                           phase="failed", outcome="failed", detail=err.code.value,
                           message=err.message, elapsed_seconds=elapsed_seconds))
        summary.outcomes.append(
            FieldOutcome(
                sample_id=job.sample_id,
                source_folder=str(plan.folder),
                status="failed",
                error_code=err.code.value,
                error_message=err.message,
                error_detail=field_failure_detail(err),
            )
        )

    lookups = PairingLookups(pairing)
    for index, (plan, job) in enumerate(jobs, start=1):
        if should_cancel is not None and should_cancel():
            summary.cancelled = True
            emit(run_message("cancelled by request", phase="cancelled"))
            break
        started = monotonic()
        field_dir = output_root / FIELDS_DIRNAME / job.sample_id
        predicting_dir = field_dir / _PREDICTING_PACKAGE_DIRNAME
        if job.sample_id in skip:
            # A field kept from an earlier pass may still carry a package
            # left mid-swap by a crash; put it right before reporting it.
            with field_dir_lock(field_dir):
                _recover_orphaned_package(field_dir)
                record = read_field_record(field_dir) or {}
                if (
                    (record.get("cilium_count") is None or record.get("nucleus_count") is None)
                    and (field_dir / PACKAGE_DIRNAME / "sample.yaml").is_file()
                ):
                    try:
                        facts = prediction_status_from_payload(load_saved_masks(field_dir / PACKAGE_DIRNAME))
                    except CiliaScopeError as err:
                        record_field_failure(plan, job, index, err)
                        continue
                    except (OSError, ValueError, yaml.YAMLError) as err:
                        record_field_failure(plan, job, index, CiliaScopeError(
                            code=CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY,
                            message=str(err), context={"sample_id": job.sample_id},
                        ))
                        continue
                    record = {**record, "cilium_count": facts.cilium_count, "nucleus_count": facts.nucleus_count}
            emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                               phase="reused", outcome="reused",
                               detail=(
                                   "edited by hand, kept"
                                   if field_record_is_edited(record)
                                   else "already found, kept"
                               ),
                               nucleus_count=record.get("nucleus_count"),
                               cilium_count=record.get("cilium_count")))
            summary.outcomes.append(
                FieldOutcome(
                    sample_id=job.sample_id,
                    source_folder=str(plan.folder),
                    status="reused",
                    cilium_count=record.get("cilium_count"),
                    nucleus_count=record.get("nucleus_count"),
                    inference_seconds=record.get("inference_seconds"),
                )
            )
            continue

        # Decide reuse and clear the way under the field lock, then release it
        # for the minutes-long inference so a live field switch is never blocked
        # on this pass. The live editor writes this same field's package through
        # the cohort working store on the UI thread; the lock keeps that write
        # and this pass's swaps from interleaving without holding it across the
        # compute.
        with field_dir_lock(field_dir):
            _recover_orphaned_package(field_dir)
            field_allow_multiple = _allow_multiple_for_existing_package(
                field_dir,
                default=allow_multiple_cilia_per_nucleus,
            )
            try:
                settings = _predict_settings_fingerprint(
                    pairing=pairing,
                    annotator=annotator,
                    job=job,
                    allow_multiple_cilia_per_nucleus=field_allow_multiple,
                    cilium_runner_kwargs=cilium_runner_kwargs,
                    nucleus_filter=nucleus_filter,
                    nucleus_inference=nucleus_inference,
                    cilium_length_bounds=cilium_length_bounds,
                    hash_sources=not bool((read_field_record(field_dir) or {}).get('prediction_settings_by_type')),
                    lookups=lookups,
                )
            except CiliaScopeError as err:
                record_field_failure(plan, job, index, err)
                continue
            retained_package_dir = None
            retained = None
            targets = ("nucleus", "cilium")
            reusable = None if overwrite_existing else _completed_predict_record(field_dir, settings=settings)
            if reusable is None and (field_dir / PACKAGE_DIRNAME / "sample.yaml").is_file():
                try:
                    retained = load_sample_package(field_dir / PACKAGE_DIRNAME)
                    original_record = read_field_record(field_dir) or {}
                    scope_record = dict(original_record)
                    facts = replace(
                        prediction_status_from_package(retained, scope_record),
                        package_settings_current=package_settings_match(original_record, settings),
                    )
                    if settings['prediction_settings_by_type']['cilium'].get('depends_on_nuclei') and not pairing.uses_conditioned_cascade:
                        settings['prediction_settings_by_type']['cilium']['nucleus_prior_revision'] = facts.nucleus_revision
                    if not original_record.get('prediction_settings_by_type'):
                        facts = replace(facts, legacy_pair_current=paired_settings_match(original_record, settings))
                    targets = prediction_targets_for_status(
                        facts,
                        "all" if overwrite_existing else "remaining",
                        requested_settings=settings["prediction_settings_by_type"],
                        cilium_depends_on_nuclei=lookups.depends_on_nuclei(),
                        coupled=pairing.uses_conditioned_cascade,
                    )
                except CiliaScopeError as err:
                    record_field_failure(plan, job, index, err)
                    continue
                except (OSError, ValueError, yaml.YAMLError) as err:
                    record_field_failure(plan, job, index, CiliaScopeError(
                        code=CiliaScopeErrorCode.SAMPLE_PACKAGE_INTEGRITY,
                        message=str(err), context={"sample_id": job.sample_id},
                    ))
                    continue
            if retained is not None and not targets:
                reusable = {
                    **(read_field_record(field_dir) or {}),
                    "nucleus_count": facts.nucleus_count,
                    "cilium_count": facts.cilium_count,
                }
            if reusable is not None:
                # Only a recorded folder prediction can take revised stain
                # sources from this plan; a canvas save owns its declarations.
                if isinstance(reusable.get('predict_settings'), Mapping):
                    record_planned_stain_sources(field_dir, job)
                emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                                   phase="reused", outcome="reused",
                                   detail=_reuse_detail(reusable),
                                   nucleus_count=reusable.get("nucleus_count"),
                                   cilium_count=reusable.get("cilium_count")))
                summary.outcomes.append(
                    FieldOutcome(
                        sample_id=job.sample_id,
                        source_folder=str(plan.folder),
                        status="reused",
                        cilium_count=reusable.get("cilium_count"),
                        nucleus_count=reusable.get("nucleus_count"),
                        inference_seconds=reusable.get("inference_seconds"),
                    )
                )
                continue
            # Predict into a private temp directory, not the live slot: the
            # user can keep restoring this field from its existing package while
            # inference runs, and the package moves into the slot only at the
            # end, under the lock. Clear any temp a prior crash left behind.
            remove_tree(predicting_dir)
            starting_record = read_field_record(field_dir)
            starting_generation = _field_generation(starting_record)
            if retained is not None and targets != ("nucleus", "cilium"):
                retained_package_dir = predicting_dir / "kept"
                shutil.copytree(field_dir / PACKAGE_DIRNAME, retained_package_dir)

        emit(
            FieldProgress(
                sample_id=job.sample_id,
                index=index,
                total=len(jobs),
                phase="predicting",
            )
        )
        try:
            predict_kwargs = {
                "pairing": pairing,
                "annotator": annotator,
                "field_dir": predicting_dir,
                "plugin_version": plugin_version,
                "log_root": output_root / "inference_logs",
                "allow_multiple_cilia_per_nucleus": field_allow_multiple,
                "nucleus_filter": nucleus_filter,
                "nucleus_inference": nucleus_inference,
                "cilium_length_bounds": cilium_length_bounds,
            }
            if cilium_runner_kwargs is not None:
                predict_kwargs["cilium_runner_kwargs"] = dict(cilium_runner_kwargs)
            if retained_package_dir is not None:
                predict_kwargs["retained_package_dir"] = retained_package_dir
                predict_kwargs["prediction_targets"] = targets
                positions = package_channel_file_positions_of_record(original_record, len(retained.channels))
                if positions is None and PACKAGE_CHANNEL_FILE_POSITIONS_KEY in original_record:
                    raise CiliaScopeError(
                        code=CiliaScopeErrorCode.MEASUREMENT_INPUT_VIOLATION,
                        message='The saved channel positions do not identify every package channel.',
                        context={'sample_id': job.sample_id},
                    )
                if positions is not None:
                    predict_kwargs['retained_channel_positions'] = positions
            result = predict_field(job, **predict_kwargs)
        except CiliaScopeError as err:
            remove_tree(predicting_dir)
            record_field_failure(plan, job, index, err, elapsed_seconds=monotonic() - started)
            continue

        # A write during inference supersedes this output. For a partial
        # prediction the starting package may already be hand-edited, so
        # its generation, rather than its edit flag, distinguishes a newer
        # save from the annotations deliberately kept by this pass.
        with field_dir_lock(field_dir):
            current = read_field_record(field_dir)
            written_meanwhile = (
                current is not None
                and _field_generation(current) != starting_generation
                and (field_dir / PACKAGE_DIRNAME).is_dir()
            )
            superseding = (
                current if written_meanwhile else (
                    _completed_predict_record(field_dir, settings=settings)
                    if retained is None else None
                )
            )
            if superseding is not None and not written_meanwhile and overwrite_existing and not field_record_is_edited(superseding):
                superseding = None
            if superseding is not None:
                if not written_meanwhile:
                    record_planned_stain_sources(field_dir, job)
                remove_tree(predicting_dir)
                emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                                   phase="reused", outcome="reused",
                                   detail="kept the field's newer state, prediction dropped",
                                   nucleus_count=superseding.get("nucleus_count"),
                                   cilium_count=superseding.get("cilium_count")))
                summary.outcomes.append(
                    FieldOutcome(
                        sample_id=job.sample_id,
                        source_folder=str(plan.folder),
                        status="reused",
                        cilium_count=superseding.get("cilium_count"),
                        nucleus_count=superseding.get("nucleus_count"),
                        inference_seconds=superseding.get("inference_seconds"),
                    )
                )
                continue
            _recover_orphaned_package(field_dir)
            # The new package goes in with its record through the swap every
            # writer makes, so a reader of the folder never sees it beside
            # the record of the package it replaces.
            install_package_with_record(
                field_dir,
                predicting_dir / PACKAGE_DIRNAME,
                _predict_field_record(
                    field_dir,
                    job=job,
                    result=result,
                    settings=settings,
                    package_dir=predicting_dir / PACKAGE_DIRNAME,
                    retained_targets=targets if retained_package_dir is not None else None,
                ),
            )
            remove_tree(predicting_dir)
            emit(FieldProgress(sample_id=job.sample_id, index=index, total=len(jobs),
                               phase="done", outcome="predicted",
                               detail=stray_pieces_dropped_sentence(
                                   result.stray_nucleus_pieces_dropped
                               ) or None,
                               nucleus_count=result.nucleus_count,
                               cilium_count=result.cilium_count,
                               elapsed_seconds=monotonic() - started,
                               worker_cold_start=result.worker_cold_start))
            summary.outcomes.append(
                FieldOutcome(
                    sample_id=job.sample_id,
                    source_folder=str(plan.folder),
                    status="predicted",
                    cilium_count=result.cilium_count,
                    nucleus_count=result.nucleus_count,
                    inference_seconds=result.inference_seconds,
                )
            )

    _write_predict_run_record(summary, plans=plans)
    emit(run_message(
        f"predicted {len(summary.predicted)}, reused {len(summary.reused)}, "
        f"failed {len(summary.failed)}",
        phase="summary",
    ))
    return summary


def predict_batch(
    folders: list[str | Path],
    *,
    output_dir: str | Path,
    pairing: ModelPairing,
    annotator: str,
    plugin_version: str | None,
    cohort_name: str,
    convention_name: str | None = None,
    convention: ChannelConvention | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    packed_cilium_model_channel: int | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
    stain_corrections: StainCorrections | None = None,
    cohort_root: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
    progress_events: ProgressSink | None = None,
    should_cancel: Callable[[], bool] | None = None,
    allow_multiple_cilia_per_nucleus: bool = False,
    skip_sample_ids: Iterable[str] = (),
    overwrite_existing: bool = False,
    cilium_runner_kwargs: Mapping[str, object] | None = None,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    nucleus_filter: NucleusFilterParams = NucleusFilterParams(),
    nucleus_inference: NucleusInferenceParams = NucleusInferenceParams(),
    cilium_length_bounds: CiliumLengthBounds = CiliumLengthBounds(),
) -> BatchRunSummary:
    """Predict fields for review before measurement. Plan all folders first and preserve
    hand-edited types even when overwriting. A concurrent edit takes precedence over
    a new prediction.

    Record individual field failures and continue. Planning failures leave no run
    record. Unexpected failures after planning raise RunStopped with the reason
    recorded.
    """

    attempt_state: dict[str, object] = {}
    try:
        return _predict_batch_unchecked(
            folders,
            output_dir=output_dir,
            pairing=pairing,
            annotator=annotator,
            plugin_version=plugin_version,
            cohort_name=cohort_name,
            convention_name=convention_name,
            convention=convention,
            packed_channel_bindings=packed_channel_bindings,
            packed_cilium_model_channel=packed_cilium_model_channel,
            image_channel_decisions=image_channel_decisions,
            stain_corrections=stain_corrections,
            cohort_root=cohort_root,
            progress=progress,
            progress_events=progress_events,
            should_cancel=should_cancel,
            allow_multiple_cilia_per_nucleus=allow_multiple_cilia_per_nucleus,
            skip_sample_ids=skip_sample_ids,
            overwrite_existing=overwrite_existing,
            cilium_runner_kwargs=cilium_runner_kwargs,
            pixel_size_decisions=pixel_size_decisions,
            nucleus_filter=nucleus_filter,
            nucleus_inference=nucleus_inference,
            cilium_length_bounds=cilium_length_bounds,
            _attempt_state=attempt_state,
        )
    except Exception as error:
        summary = attempt_state.get("summary")
        plans = attempt_state.get("plans")
        if not isinstance(summary, BatchRunSummary) or not isinstance(plans, tuple):
            raise
        stopped = stop_run(
            summary,
            error,
            participle="predicting",
            planned_count=sum(len(plan.jobs) for plan in plans),
            # What a prediction ends with when inference did not finish.
            failure_code=CiliaScopeErrorCode.BACKEND_NOT_RUNNABLE,
        )
        try:
            _write_predict_run_record(summary, plans=plans)
        except OSError as record_error:
            # The record is the write that failed, or it fails for the same
            # cause; the stop is still reported to the caller.
            stopped.record_not_written(record_error)
        raise stopped from error


__all__ = [
    "CILIUM_MASK_SCHEMA",
    "CILIUM_PREDICTED_ROLE",
    "NUCLEUS_COMPANION_ROLE",
    "NUCLEUS_COMPANION_SCHEMA",
    "NUCLEUS_PREDICTED_ROLE",
    "FieldPrediction",
    "FieldPredictResult",
    "field_package_channels",
    "field_package_spec_overrides",
    "field_record_named_for_the_image",
    "nucleus_settings_fingerprint",
    "predict_batch",
    "predict_field",
    "predict_field_masks",
    "write_field_package",
]
