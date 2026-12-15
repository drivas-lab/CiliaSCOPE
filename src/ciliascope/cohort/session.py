"""Working state and prediction planning for an open image folder.

The source survey determines which fields can enter prediction. Folder
measurement instead reads saved packages and their channel declarations.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from ciliascope.batch.field_plan import (
    FolderPlan,
    field_identities_or_raise,
    plan_folders,
    sample_id_for,
)
from ciliascope.cohort.experiment_identity import (
    cohort_output_dir_for,
    initialize_experiment_manifest,
)
from ciliascope.cohort.experiment_metadata_store import ExperimentMetadataStore
from ciliascope.cohort.working_store import CohortWorkingStore
from ciliascope.cohort.workspace_runs import (
    RunAlreadyExists,
    require_run_name,
    run_for_folder,
)
from ciliascope.errors import CiliaScopeError, InputRefusal
from ciliascope.io.field_settings import FieldSettings
from ciliascope.io.calibration.pixel_size_file_reads import PixelSizeFileReads
from ciliascope.io.calibration.pixel_size_probes import PixelSizeDecisions
from ciliascope.io.source.channel_conventions import ChannelConvention
from ciliascope.io.calibration.pixel_size_source_words import (
    pixel_size_source_label,
    pixel_size_value_text,
    same_calibration,
)
from ciliascope.io.workspace.ciliaml_workspace import (
    refuse_writing_into_ciliaml_folder_record,
)
from ciliascope.io.source.folder_survey import (
    FolderSurvey,
    discover_tiff_folders,
    field_source_folder,
)


def _preflight_plans(
    source_folder: Path,
    survey: FolderSurvey,
    pixel_size_decisions: PixelSizeDecisions | None = None,
    file_reads: PixelSizeFileReads | None = None,
    run_folder: Path | None = None,
    packed_channel_bindings: Mapping[int, str] | None = None,
    packed_cilium_model_channel: int | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
) -> tuple[tuple[FolderPlan, ...] | None, str | None]:
    """Plan folder prediction under ``survey.convention``, returning ``(plans, None)``
    or ``(None, error_text)`` on ``CiliaScopeError`` or ``InputRefusal``. Returns
    ``((), None)`` for individually opened files. Explicit
    ``image_channel_decisions`` override those stored in ``run_folder``.
    """

    if not _preflight_reads_files(survey):
        return (), None
    try:
        folders = list(discover_tiff_folders(source_folder)) or [source_folder]
        plans = plan_folders(
            folders,
            cohort_root=source_folder,
            pixel_size_decisions=pixel_size_decisions,
            convention=survey.convention,
            file_reads=file_reads,
            run_folder=run_folder,
            packed_channel_bindings=packed_channel_bindings,
            packed_cilium_model_channel=packed_cilium_model_channel,
            image_channel_decisions=image_channel_decisions,
        )
    except (CiliaScopeError, InputRefusal) as err:
        # A planning refusal (unreadable, unrecognized, or ambiguous folder) is
        # surfaced as the report text rather than crashing the load.
        return None, str(err)
    return plans, None


def _preflight_reads_files(survey: FolderSurvey) -> bool:
    """Whether planning this cohort reads its image files (see :func:`_preflight_plans`)."""

    return not survey.opened_files


def _preflight_skip_lines(
    plans: tuple[FolderPlan, ...], prefixes: Mapping[str, str] | None = None
) -> list[str]:
    """Format per-field exclusion lines (unreadable, uncalibrated, conflicting µm/px,
    missing channel, other cilium stain) and unclassified files, returning ``[]``
    when clear.

    Maps ``on_another_cilium_stain`` sample IDs through ``prefixes`` when provided,
    falling back to the recorded name.
    """

    lines: list[str] = []
    for plan in plans:
        folder = Path(plan.folder).name
        for prefix, reason in plan.unreadable:
            lines.append(f"skip (can't be read): {folder}: {prefix}: {reason}")
        for prefix in plan.uncalibrated:
            lines.append(f"skip (no pixel size): {folder}: {prefix}")
        for conflict in plan.calibration_conflicts:
            values = ", ".join(
                f"{pixel_size_source_label(source)} {pixel_size_value_text(value)} µm/px"
                for source, value in conflict.pixel_sizes_um
            )
            suggested = (
                ""
                if conflict.suggested_source is None
                else f"; {pixel_size_source_label(conflict.suggested_source)} suggested"
            )
            lines.append(
                "skip (pixel-size sources conflict): "
                f"{folder}: {conflict.field_prefix} ({values}{suggested})"
            )
        which_channel = dict(plan.incomplete_reasons)
        for prefix in plan.incomplete:
            line = f"skip (missing a channel): {folder}: {prefix}"
            reason = which_channel.get(prefix)
            lines.append(line if reason is None else f"{line}: {reason}")
        for image in plan.on_another_cilium_stain:
            name = (prefixes or {}).get(image.name, image.name)
            lines.append(f"skip (cilia on another stain): {folder}: {name}: {image.reason}")
        for path in plan.skipped:
            lines.append(f"unclassified file: {Path(path).name}")
    return lines


def _preflight_summary(plans: tuple[FolderPlan, ...], field_count: int) -> str:
    """Count-first skip report: how many fields will not measure, and why.

    Unclassified files are not fields, so they appear only in the detailed
    skip list, not in this count.
    """

    unreadable = sum(len(plan.unreadable) for plan in plans)
    uncalibrated = sum(len(plan.uncalibrated) for plan in plans)
    incomplete = sum(len(plan.incomplete) for plan in plans)
    conflicting = sum(len(plan.calibration_conflicts) for plan in plans)
    on_another_stain = sum(len(plan.on_another_cilium_stain) for plan in plans)
    skipped_fields = unreadable + uncalibrated + incomplete + conflicting + on_another_stain
    if not skipped_fields:
        return ""
    reasons = []
    if unreadable:
        reasons.append(f"{unreadable} can't be read")
    if uncalibrated:
        reasons.append(f"{uncalibrated} missing pixel size")
    if conflicting:
        reasons.append(f"{conflicting} with conflicting pixel sizes")
    if incomplete:
        reasons.append(f"{incomplete} missing a channel")
    if on_another_stain:
        reasons.append(f"{on_another_stain} with cilia on another stain")
    noun = "image" if field_count == 1 else "images"
    return (
        f"{skipped_fields} of {field_count} {noun} cannot be measured: "
        f"{', '.join(reasons)}."
    )


def distinct_pixel_sizes(pixel_sizes_um: Iterable[float]) -> tuple[tuple[float, int], ...]:
    """Group ``pixel_sizes_um`` (µm/px) within six significant digits and return
    ``(min_size_um, count)`` pairs ordered by descending count, then ascending size.

    Sorting first makes each group's minimum representative independent of input
    order.
    """

    groups: list[tuple[float, int]] = []
    for value in sorted(float(value) for value in pixel_sizes_um):
        if groups and same_calibration(groups[-1][0], value):
            groups[-1] = (groups[-1][0], groups[-1][1] + 1)
        else:
            groups.append((value, 1))
    return tuple(sorted(groups, key=lambda group: (-group[1], group[0])))


@dataclass(frozen=True)
class CohortSession:
    """Immutable snapshot of an open source folder, its working store, experiment
    metadata, channel choices and preflight planning state.
    """

    workspace_root: Path
    source_folder: Path
    output_dir: Path
    survey: FolderSurvey
    store: CohortWorkingStore
    metadata_store: ExperimentMetadataStore
    experiment_id: str
    packed_channel_bindings: Mapping[int, str] = field(default_factory=dict)
    packed_cilium_model_channel: int | None = None
    image_channel_decisions: Mapping[str, FieldSettings] = field(default_factory=dict)
    preflight: tuple[FolderPlan, ...] | None = None
    preflight_error: str | None = None
    preflight_failed_unexpectedly: bool = False
    """Whether the plan failed unexpectedly rather than returning an authored refusal."""
    display_name: str | None = None
    """The run's name, the label of its experiment record; the folder name when it has none."""
    preflight_pending: bool = False
    """Whether the preflight plan is still to be made (:meth:`with_preflight`).

    While it is, ``preflight`` and ``preflight_error`` say nothing: the
    folder's images have not all been read, so no image is yet known to
    be left out."""
    file_reads: PixelSizeFileReads = field(
        default_factory=PixelSizeFileReads, compare=False, repr=False
    )
    """What the cohort's image files state about their pixel size, read once
    while each file is unchanged and shared by every resolution of them: the
    preflight plan and the folder's image list."""

    @property
    def name(self) -> str:
        """Experiment label or the source folder name when no label is set."""
        return self.display_name or self.source_folder.name

    @property
    def preflight_refusal_text(self) -> str | None:
        """The plan's refusal as written, with a subject for an unexpected failure."""

        if not self.preflight_error:
            return None
        if self.preflight_failed_unexpectedly:
            return f"Could not read this folder: {self.preflight_error}"
        return self.preflight_error

    @property
    def naming_convention(self) -> ChannelConvention | None:
        """Channel convention chosen or detected at opening, if recorded.

        All folder plans use the same grouping. Ambiguous filenames require a
        choice between the conventions that match.
        """

        return self.survey.convention

    @classmethod
    def for_folder(
        cls,
        *,
        workspace_root: str | Path,
        source_folder: str | Path,
        survey: FolderSurvey,
        pixel_size_decisions: PixelSizeDecisions | None = None,
        new_run_name: str | None = None,
        plan: bool = True,
        packed_channel_bindings: Mapping[int, str] | None = None,
        packed_cilium_model_channel: int | None = None,
        image_channel_decisions: Mapping[str, FieldSettings] | None = None,
    ) -> CohortSession:
        """Open a source folder, initialize or extend its ``cohorts/`` experiment
        manifest, and optionally run preflight planning. When ``plan=False``, skips
        reading image files and sets ``preflight_pending=True``. Passing
        ``new_run_name`` enforces a new run rather than reopening an existing one.
        Raises ``CiliaMLWriteRefused`` for an unconverted CiliaML slot,
        ``RunNameRequired`` for a blank name, ``RunAlreadyExists`` if the folder
        already has a run, and ``InputRefusal`` before writing if two fields share an
        on-disk identity.
        """

        source = Path(source_folder)
        output_dir = cohort_output_dir_for(workspace_root, source)
        refuse_writing_into_ciliaml_folder_record(output_dir)
        if new_run_name is not None:
            new_run_name = require_run_name(new_run_name)
            existing = run_for_folder(workspace_root, source)
            if existing is not None:
                raise RunAlreadyExists(existing)
        store = CohortWorkingStore(output_dir, survey)
        # Refuse a cohort whose fields would share an on-disk slot before any
        # field is written, naming the offending folders, rather than letting a
        # collision silently merge two fields' packages and rows later.
        field_identities_or_raise(
            [
                (store.sample_id_for_group(group), field_source_folder(group), group.prefix)
                for group in survey.fov_groups
            ]
        )
        sample_ids = tuple(store.sample_id_for_group(group) for group in survey.fov_groups)
        manifest = initialize_experiment_manifest(
            output_dir,
            label=new_run_name or source.name,
            roster=list(
                zip(sample_ids, (group.prefix for group in survey.fov_groups), strict=True)
            ),
        )
        metadata_store = ExperimentMetadataStore(output_dir)
        file_reads = PixelSizeFileReads()
        if plan:
            # The decisions the stored packages record stand beside those
            # made since the application started; a newer one for the same
            # image replaces the stored one until its package is written
            # again.
            preflight, preflight_error = _preflight_plans(
                source,
                survey,
                {**store.pixel_size_decisions(), **(pixel_size_decisions or {})},
                file_reads,
                run_folder=output_dir,
                packed_channel_bindings=packed_channel_bindings,
                packed_cilium_model_channel=packed_cilium_model_channel,
                image_channel_decisions=image_channel_decisions,
            )
        else:
            preflight, preflight_error = None, None
        return cls(
            workspace_root=Path(workspace_root),
            source_folder=source,
            output_dir=output_dir,
            survey=survey,
            store=store,
            metadata_store=metadata_store,
            experiment_id=manifest.experiment_id,
            preflight=preflight,
            preflight_error=preflight_error,
            display_name=manifest.label or None,
            preflight_pending=not plan,
            file_reads=file_reads,
            packed_channel_bindings=dict(packed_channel_bindings or {}),
            packed_cilium_model_channel=packed_cilium_model_channel,
            image_channel_decisions=dict(image_channel_decisions or {}),
        )

    def with_channel_choices(
        self, *, packed_channel_bindings: Mapping[int, str] | None,
        packed_cilium_model_channel: int | None,
        image_channel_decisions: Mapping[str, FieldSettings],
    ) -> CohortSession:
        """Return a copy with replaced packed plane bindings, cilium channel and
        per-image overrides without re-running preflight.
        """
        return replace(
            self, packed_channel_bindings=dict(packed_channel_bindings or {}),
            packed_cilium_model_channel=packed_cilium_model_channel,
            image_channel_decisions=dict(image_channel_decisions),
        )

    def with_pixel_size_decisions(self, newer_decisions: PixelSizeDecisions) -> CohortSession:
        """Return a copy with preflight recomputed after overlaying ``newer_decisions``
        on the store's saved calibration choices.
        """

        return self.with_preflight(
            preflight_for(self, self.pixel_size_decisions(newer_decisions))
        )

    def with_preflight(
        self, planned: tuple[tuple[FolderPlan, ...] | None, str | None],
        *, failed_unexpectedly: bool = False,
    ) -> CohortSession:
        """Return a copy with ``planned`` attached as ``(preflight, preflight_error)``,
        ``preflight_failed_unexpectedly`` updated, and ``preflight_pending`` cleared.
        """

        preflight, preflight_error = planned
        return replace(
            self,
            preflight=preflight,
            preflight_error=preflight_error,
            preflight_failed_unexpectedly=failed_unexpectedly,
            preflight_pending=False,
        )

    def pixel_size_decisions(self, newer_decisions: PixelSizeDecisions | None = None) -> dict:
        """Return the store's saved pixel-size decisions overlaid with
        ``newer_decisions`` (which take precedence per image).
        """

        return {**self.store.pixel_size_decisions(), **(newer_decisions or {})}

    def preflight_lines(self) -> list[str]:
        """Return formatted skip and unclassified-file lines for the current plan, or
        ``[]`` when clear or unplanned (whole-folder refusals live in
        ``preflight_error``).
        """

        if self.preflight is None:
            return []
        return _preflight_skip_lines(
            self.preflight,
            {
                self.store.sample_id_for_group(group): group.prefix
                for group in self.survey.fov_groups
            },
        )

    def excluded_sample_ids(self) -> frozenset[str]:
        """Return ``sample_id`` values excluded from folder prediction by unreadable or
        missing channels, missing or conflicting calibration, or a different cilium
        stain, or an empty set when unplanned.
        """

        if self.preflight is None:
            return frozenset()
        excluded: set[str] = set()
        for plan in self.preflight:
            prefixes = (
                *plan.incomplete,
                *(prefix for prefix, _reason in plan.unreadable),
                *plan.uncalibrated,
                *(conflict.field_prefix for conflict in plan.calibration_conflicts),
            )
            excluded.update(
                sample_id_for(plan.folder, prefix, root=self.source_folder)
                for prefix in prefixes
            )
            excluded.update(image.name for image in plan.on_another_cilium_stain)
        return frozenset(excluded)

    def images_on_another_cilium_stain(self) -> int:
        """Count excluded images with a different cilium stain, zero without a plan."""

        if self.preflight is None:
            return 0
        return sum(len(plan.on_another_cilium_stain) for plan in self.preflight)

    def preflight_summary(self) -> str:
        """Summarise excluded fields, excluding unclassified files from the count."""

        if self.preflight is None:
            return ""
        return _preflight_summary(self.preflight, self.field_count)

    def distinct_pixel_sizes(self) -> tuple[tuple[float, int], ...]:
        """Count planned images at each calibration in µm/px from ``preflight`` without
        re-reading files, excluding skipped images and returning ``()`` when
        unplanned or refused.
        """

        if self.preflight is None:
            return ()
        return distinct_pixel_sizes(
            job.pixel_size_um for plan in self.preflight for job in plan.jobs
        )

    @property
    def preflight_reads_files(self) -> bool:
        """Whether preflight reads image files.

        Individually opened files bypass folder planning. Folder surveys,
        including multichannel images, require file reads.
        """

        return _preflight_reads_files(self.survey)

    @property
    def field_paths(self) -> tuple[tuple[str, tuple[Path, ...]], ...]:
        """Each field's name and channel files, in survey order."""

        return tuple(
            (group.prefix, tuple(Path(path) for path in group.paths))
            for group in self.survey.fov_groups
        )

    @property
    def field_count(self) -> int:
        """Number of surveyed fields, including those excluded by planning."""
        return len(self.survey.fov_groups)

    def sample_id_at(self, index: int) -> str:
        """Return the store ``sample_id`` for ``survey.fov_groups[index]``,
        disambiguating identical prefixes across subfolders.
        """

        return self.store.sample_id_for_group(self.survey.fov_groups[index])


def preflight_for(
    session: CohortSession,
    decisions: PixelSizeDecisions,
    *,
    packed_channel_bindings: Mapping[int, str] | None = None,
    packed_cilium_model_channel: int | None = None,
    image_channel_decisions: Mapping[str, FieldSettings] | None = None,
) -> tuple[tuple[FolderPlan, ...] | None, str | None]:
    """Run folder preflight for ``session`` using ``decisions``, returning ``(plans,
    refusal_text)`` (empty tuple for individually opened files, ``None`` on refusal).

    Defaults omitted bindings and per-image overrides to ``session``, inheriting
    ``session.packed_cilium_model_channel`` only when both plane arguments are
    ``None``. Safe to run on a background thread because only the shared
    ``file_reads`` cache is updated.
    """

    return _preflight_plans(
        session.source_folder,
        session.survey,
        decisions,
        session.file_reads,
        run_folder=session.output_dir,
        packed_channel_bindings=(
            session.packed_channel_bindings
            if packed_channel_bindings is None else packed_channel_bindings
        ),
        packed_cilium_model_channel=(
            session.packed_cilium_model_channel
            if packed_channel_bindings is None and packed_cilium_model_channel is None
            else packed_cilium_model_channel
        ),
        image_channel_decisions=(
            session.image_channel_decisions
            if image_channel_decisions is None else image_channel_decisions
        ),
    )
