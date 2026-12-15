"""Build complete training jobs from high-level choices: eligible bases, held-out
splits, fine-tune schedules, and folder-based remote jobs.

``LENGTH_PRESETS`` and ``DEFAULT_HELD_OUT_FRACTION`` have not been measured on cilia
data.
"""

from __future__ import annotations

import math
import random
import re
import secrets
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from ciliascope.contracts.model_lineage import TrainingLineage
from ciliascope.contracts.training_job import (
    CILIUM_NNUNET,
    MAX_SEED,
    NUCLEUS_CPSAM,
    SUPERVISED_RECIPE,
    USER_PROFILE_PREFIX,
    Evaluation,
    FineTuneStart,
    JobPackage,
    TrainingJob,
    TrainingJobError,
)
from ciliascope.training.jobs.errors import TrainingRefused
from ciliascope.training.jobs.grouping import (
    CHOSEN_GROUPING_KEYS,
    IMAGE_KEY,
    PREFIX_KEY,
    SLIDE_KEY,
    evident_siblings,
    has_position_suffix,
)

# Not measured on cilia data: Quick shows whether a run works at all, Standard
# and Long trade time for fit. The tab shows a time estimate beside the choice.
LENGTH_PRESETS = {"Quick": 25, "Standard": 100, "Long": 250}
# Not measured on cilia data: a fifth of the groups, at least one, is held out.
DEFAULT_HELD_OUT_FRACTION = 0.2
FINE_TUNE_PEAK_LR = 1e-2
FINE_TUNE_WARMUP_FRACTION = 0.05


@dataclass(frozen=True)
class EligibleBase:
    """Installed model eligible to initialize a training run, or an ineligible entry
    carrying ``reason_ineligible``.

    ``spacing_um`` is the in-plane target spacing in µm/px for cilium fine-tunes
    (``None`` for nucleus models).
    """

    kind: str
    profile_id: str
    display_name: str
    weights_sha256: str | None
    reason_ineligible: str | None
    lineage: TrainingLineage | None = None
    weights_bytes: int | None = None
    # The in-plane spacing (um per pixel) every image is resampled to for a cilium fine-tune.
    spacing_um: float | None = None

    @property
    def eligible(self) -> bool:
        """Whether a run can start from the model."""
        return self.reason_ineligible is None


def installed_bases(kind: str) -> tuple[EligibleBase, ...]:
    """Return installed models for ``kind`` (``CILIUM_NNUNET`` or ``NUCLEUS_CPSAM``),
    eligible first then by case-insensitive display name. Unreadable model folders
    are listed as ineligible with their error. Nucleus jobs always include stock
    ``cpsam``. Raises ``ValueError`` for unknown ``kind``.
    """

    from ciliascope.inference.profiles.model_profile_store import clear_profile_cache, discover_available_profiles

    clear_profile_cache()
    if kind == CILIUM_NNUNET:
        role, resolve = "cilium", _cilium_base
    elif kind == NUCLEUS_CPSAM:
        role, resolve = "nucleus", _nucleus_base
    else:
        raise ValueError(f"kind must be {CILIUM_NNUNET!r} or {NUCLEUS_CPSAM!r}, got {kind!r}")
    profiles, errors = discover_available_profiles(role, include_annotation_assist=True)
    bases = {profile.profile_id: resolve(profile.profile_id, profile.display_name) for profile in profiles}
    # A model folder the store could not read is listed with what is wrong with it.
    for error in errors:
        where, _, reason = error.partition(": ")
        name = Path(where).name or where
        bases.setdefault(name, EligibleBase(kind, name, name, None, reason or error))
    if kind == NUCLEUS_CPSAM:
        from ciliascope.training.jobs.nucleus_cpsam import STOCK_PROFILE_ID

        bases.setdefault(STOCK_PROFILE_ID, resolve(STOCK_PROFILE_ID, "Cellpose-SAM (cpsam)"))
    return tuple(sorted(bases.values(), key=lambda base: (not base.eligible, base.display_name.casefold())))


def _cilium_base(profile_id: str, display_name: str) -> EligibleBase:
    from ciliascope.training.jobs.cilium_nnunet import resolve_cilium_base

    try:
        # Discovery in installed_bases has just checked this model's files
        # against its manifest's digests; hashing a checkpoint of several
        # hundred megabytes a second time on every plan adds nothing.
        base = resolve_cilium_base(profile_id, verify_hashes=False)
    except TrainingRefused as refusal:
        return EligibleBase(CILIUM_NNUNET, profile_id, display_name, None, _reason(refusal, profile_id))
    return EligibleBase(CILIUM_NNUNET, base.profile_id, base.display_name, base.checkpoint_sha256, None,
                        lineage=base.lineage, weights_bytes=base.checkpoint_path.stat().st_size,
                        spacing_um=base.spacing_um)


def _nucleus_base(profile_id: str, display_name: str) -> EligibleBase:
    from ciliascope.training.jobs.nucleus_cpsam import resolve_nucleus_base

    try:
        checkpoint, digest, lineage = resolve_nucleus_base(profile_id)
    except TrainingRefused as refusal:
        return EligibleBase(NUCLEUS_CPSAM, profile_id, display_name, None, _reason(refusal, profile_id))
    from ciliascope.training.jobs.nucleus_cpsam import STOCK_PROFILE_ID
    from ciliascope.training.nucleus.cellpose_finetune import stock_cpsam_checkpoint_file

    path = stock_cpsam_checkpoint_file() if profile_id == STOCK_PROFILE_ID else Path(checkpoint)
    return EligibleBase(NUCLEUS_CPSAM, profile_id, display_name, digest, None, lineage=lineage,
                        weights_bytes=Path(path).stat().st_size)


def _reason(refusal: TrainingRefused, profile_id: str) -> str:
    # The refusal names the profile for a log; the picker shows it beside the name already.
    text = str(refusal)
    prefix = f"{profile_id!r} "
    return text[len(prefix):] if text.startswith(prefix) else text


@dataclass(frozen=True)
class HeldOutSplit:
    """Result of a held-out group split, carrying ``held_out_image_keys``, base-overlap
    keys (``seen_by_base``), or ``refusal`` when no fair split exists.
    """

    grouping_key: str | None
    group_count: int
    held_out_groups: tuple[str, ...]
    # The held-out images, named by the keys of their images: packages may
    # share a sample id and hold different images.
    held_out_image_keys: tuple[str, ...]
    # Image keys of held-out images the starting model trained or was
    # selected on: kept out of training but left out of the comparison.
    seen_by_base: tuple[str, ...]
    refusal: str | None = None

    @property
    def usable(self) -> bool:
        """Whether the split was made (no refusal)."""
        return self.refusal is None


def _refused_split(reason: str, key: str | None = None, groups: int = 0) -> HeldOutSplit:
    return HeldOutSplit(grouping_key=key, group_count=groups, held_out_groups=(), held_out_image_keys=(),
                        seen_by_base=(), refusal=reason)


def held_out_split(
    kind: str,
    packages: Sequence[tuple[Path, Mapping[str, str]]],
    *,
    fraction: float,
    seed: int,
    base_lineage: TrainingLineage | None = None,
    grouping_key: str | None = None,
) -> HeldOutSplit:
    """Hold out ``min(groups - 1, max(1, round(fraction * groups)))`` groups drawn with
    ``random.Random(seed)``, preferring groups unseen by ``base_lineage``.

    Refuses duplicate images, missing ``source_lab`` values when grouped by lab,
    evident numbered siblings under image/prefix grouping, or single-group sets.
    Raises ``ValueError`` if ``fraction`` is outside ``(0, 1)`` or ``grouping_key``
    is not in ``CHOSEN_GROUPING_KEYS``.
    """

    from ciliascope.io.package.image_key import package_image_key
    from ciliascope.io.package.reader import load_sample_package
    from ciliascope.training.jobs._common import group_value

    if not 0.0 < float(fraction) < 1.0:
        raise ValueError(f"the held-out fraction must lie strictly between 0 and 1, got {fraction!r}")
    loaded = [(Path(path), load_sample_package(path), dict(roles)) for path, roles in packages]
    image_keys = [package_image_key(path) for path, _, _ in loaded]
    if len(set(image_keys)) != len(image_keys):
        return _refused_split("several packages hold the same image; select one package per image")
    labels = [sample.sample_id for _, sample, _ in loaded]
    slides = [group_value(sample, path, SLIDE_KEY) for path, sample, _ in loaded]
    if grouping_key is not None:
        if grouping_key not in CHOSEN_GROUPING_KEYS:
            raise ValueError(f"a held-out split may be asked to group by {list(CHOSEN_GROUPING_KEYS)}, "
                             f"not {grouping_key!r}")
        key = grouping_key
        unnamed = sorted(sample.sample_id for path, sample, _ in loaded if group_value(sample, path, key) is None)
        if unnamed:
            shown = ", ".join(unnamed[:4]) + (" ..." if len(unnamed) > 4 else "")
            return _refused_split(
                f"images {shown} do not name the lab that sent them, so they cannot be held out by lab; "
                "name the lab when the packages are received, or hold out by slide", key, len(loaded))
    else:
        key = (SLIDE_KEY if slides and all(slides) else
               PREFIX_KEY if any(has_position_suffix(label) for label in labels) else IMAGE_KEY)
    if key in (IMAGE_KEY, PREFIX_KEY):
        # Images no suffix places in a group stand alone, so numbered siblings among them would split.
        siblings = evident_siblings(sorted({s for s in labels if key == IMAGE_KEY or not has_position_suffix(s)}))
        if siblings:
            shown = ", ".join(siblings[:4]) + (" ..." if len(siblings) > 4 else "")
            return _refused_split(
                f"images such as {shown} look like fields of one slide, and none records its slide; holding "
                "one out would score the model on its neighbour's conditions. Record each image's slide, or "
                "train on every image without a held-out check", key, len(slides))
    members: dict[str, list[str]] = defaultdict(list)
    for image_key, (path, sample, _) in zip(image_keys, loaded, strict=True):
        # Grouped by image, each image is its own group, whatever its sample id.
        group = image_key if key == IMAGE_KEY else group_value(sample, path, key)
        members[group].append(image_key)
    if len(members) < 2:
        return _refused_split(f"all {len(loaded)} images belong to one group by {key}, so none can be held out "
                              "while another trains", key, len(members))
    seen_ids = _seen_by_base(kind, loaded, image_keys, base_lineage)
    count = min(len(members) - 1, max(1, round(float(fraction) * len(members))))
    rng = random.Random(seed)
    groups = sorted(members)
    rng.shuffle(groups)
    # Groups the starting model never saw come first, so the comparison keeps as many images as it can.
    groups.sort(key=lambda group: any(s in seen_ids for s in members[group]))
    chosen = tuple(sorted(groups[:count]))
    held_out = tuple(sorted(s for group in chosen for s in members[group]))
    return HeldOutSplit(grouping_key=key, group_count=len(members), held_out_groups=chosen,
                        held_out_image_keys=held_out, seen_by_base=tuple(s for s in held_out if s in seen_ids))


def _seen_by_base(kind, loaded, image_keys, base_lineage: TrainingLineage | None) -> set[str]:
    if base_lineage is None:
        return set()
    from ciliascope.training.jobs._common import role_planes

    local_markers = None
    if kind == CILIUM_NNUNET:
        from ciliascope.knowledge.declared_markers import local_declared_markers, package_declared_markers

        local_markers = local_declared_markers()

    def library(sample, path):
        return None if local_markers is None else package_declared_markers(local_markers, sample, path).library

    seen = set(base_lineage.training_plane_sha256s) | set(base_lineage.selection_plane_sha256s)
    return {image_key for image_key, (path, sample, roles) in zip(image_keys, loaded, strict=True)
            if set(role_planes(kind, sample, path, roles, library(sample, path))) & seen}


def resolve_length(length: str | int) -> int:
    """Resolve a ``LENGTH_PRESETS`` name or positive integer epoch count. Raises
    ``ValueError`` for unknown presets, booleans, or counts below 1.
    """

    if isinstance(length, str):
        if length not in LENGTH_PRESETS:
            raise ValueError(f"length must be one of {list(LENGTH_PRESETS)} or a number of epochs, got {length!r}")
        return LENGTH_PRESETS[length]
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError(f"a raw length must be a whole number of epochs of at least 1, got {length!r}")
    return length


def fine_tune_warmup_epochs(epochs: int) -> int:
    """Return fine-tune LR warmup length ``min(ceil(0.05 * epochs), epochs - 1)`` (0 for
    1 epoch), matching nnU-Net's fine-tuning guide (peak LR ``1e-2``, poly decay, 5%
    warmup as in ``nnUNetTrainer_warmup``).
    """

    return min(math.ceil(FINE_TUNE_WARMUP_FRACTION * epochs), epochs - 1)


def default_model_name(kind: str, base_display_name: str | None, today: date) -> str:
    """Return ``"New <cilium|nucleus> model YYYY-MM-DD"`` from scratch or ``"<base>
    fine-tune YYYY-MM-DD"`` when fine-tuning.
    """
    if base_display_name is None:
        return f"New {'cilium' if kind == CILIUM_NNUNET else 'nucleus'} model {today:%Y-%m-%d}"
    return f"{base_display_name} fine-tune {today:%Y-%m-%d}"


def profile_id_for(model_name: str) -> str:
    """Derive the installed profile ID as ``USER_PROFILE_PREFIX`` plus the lower-cased
    slug of ``model_name``, matching ``TrainingJob.profile_id``.
    """

    return USER_PROFILE_PREFIX + re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")


def build_training_job(
    *,
    kind: str,
    base: EligibleBase | None,
    packages: Sequence[tuple[Path, Mapping[str, str]]],
    split: HeldOutSplit | None,
    length: str | int,
    model_name: str,
    runs_root: Path,
    seed: int | None,
    heads: str = "transfer",
    now: datetime | None = None,
    recipe: str = SUPERVISED_RECIPE,
    with_control: bool = False,
    max_hours: float | None = None,
    for_this_computer: bool = True,
) -> TrainingJob:
    """Build a job with package fingerprints and a run directory. Generate a seed if
    omitted. Cilium fine-tuning defaults to transferred heads and a warmup. Portable
    jobs leave device and name conflicts to the destination machine.
    """

    from ciliascope.io.package.reader import current_payload_fingerprint
    from ciliascope.training.jobs._common import installed_name_conflict

    epochs = resolve_length(length)
    if base is not None and not base.eligible:
        raise TrainingRefused(f"{base.display_name} cannot be fine-tuned: {base.reason_ineligible}")
    if base is not None and base.kind != kind:
        raise TrainingRefused(f"{base.display_name} is not a {kind} model")
    if kind == NUCLEUS_CPSAM and base is None:
        raise TrainingRefused("a nucleus model is fine-tuned from Cellpose-SAM; choose the model to start from")
    if split is not None and not split.usable:
        raise TrainingRefused(f"no fair held-out split: {split.refusal}")
    if not packages:
        raise TrainingRefused("choose at least one ready package to train on")
    start = None
    if base is not None and kind == CILIUM_NNUNET:
        start = FineTuneStart(base_profile_id=base.profile_id, base_weights_sha256=base.weights_sha256,
                              heads=heads, peak_lr=FINE_TUNE_PEAK_LR,
                              warmup_epochs=fine_tune_warmup_epochs(epochs))
    elif base is not None:
        start = FineTuneStart(base_profile_id=base.profile_id, base_weights_sha256=base.weights_sha256)
    role = "cilium" if kind == CILIUM_NNUNET else "nucleus"
    profile_id = profile_id_for(model_name)
    conflict = installed_name_conflict(role, profile_id, model_name) if for_this_computer else None
    if conflict is not None:
        raise TrainingRefused(conflict)
    if seed is None:
        seed = secrets.randbelow(MAX_SEED + 1)
    evaluation = (Evaluation(mode="train_on_all") if split is None else
                  Evaluation(mode="held_out", grouping_key=split.grouping_key,
                             held_out_image_keys=split.held_out_image_keys))
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    try:
        return _job(kind, start, packages, evaluation, epochs, seed, model_name,
                    Path(runs_root) / f"{profile_id}-{stamp}", current_payload_fingerprint,
                    recipe=recipe, with_control=with_control, max_hours=max_hours,
                    for_this_computer=for_this_computer)
    except TrainingJobError as error:
        raise TrainingRefused(str(error)) from error


def _job(kind, start, packages, evaluation, epochs, seed, model_name, output_dir, fingerprint, *, recipe,
         with_control, max_hours, for_this_computer) -> TrainingJob:
    from ciliascope.training.jobs.preflight import training_device

    return TrainingJob(
        kind=kind,
        start=start,
        packages=tuple(JobPackage(path=Path(path), payload_fingerprint=fingerprint(path),
                                  channel_roles=tuple(sorted(dict(roles).items())))
                       for path, roles in packages),
        evaluation=evaluation,
        epochs=epochs,
        seed=seed,
        device=training_device() if for_this_computer else None,
        model_name=model_name,
        output_dir=output_dir,
        max_hours=max_hours,
        recipe=recipe,
        with_control=with_control,
    )


def job_for_packages_folder(
    packages_root: Path,
    *,
    kind: str,
    base_profile_id: str | None,
    length: str | int,
    held_out: bool,
    runs_root: Path,
    channel_markers: Mapping[str, str] | None = None,
    held_out_fraction: float = DEFAULT_HELD_OUT_FRACTION,
    recipe: str = SUPERVISED_RECIPE,
    with_control: bool = False,
    model_name: str | None = None,
    seed: int | None = None,
    heads: str = "transfer",
    max_hours: float | None = None,
    held_out_by: str | None = None,
) -> TrainingJob:
    """Build a portable job from ready packages, checking channel roles and any seeded
    held-out split for leakage. Choose the device and verify the model name on the
    destination machine.
    """

    from ciliascope.io.package.discovery import walk_package_dirs
    from ciliascope.training.jobs._common import check_packages, refuse_unready
    from ciliascope.training.jobs.plan import channel_choices, draw_seed
    from ciliascope.training.jobs.readiness import classify_packages

    package_dirs = walk_package_dirs(packages_root)
    if not package_dirs:
        raise TrainingRefused(f"{packages_root} holds no sample packages")
    base = None
    if base_profile_id is not None:
        base = next((b for b in installed_bases(kind) if b.profile_id == base_profile_id), None)
        if base is None:
            raise TrainingRefused(f"no {kind} model with id {base_profile_id!r} is installed to start from")
    defaults = {choice.role: choice.default for choice in channel_choices(kind, package_dirs, base)}
    unknown = sorted(set(channel_markers or {}) - set(defaults))
    if unknown:
        raise TrainingRefused(f"a {kind} model has the channel roles {sorted(defaults)}, not {unknown}")
    roles = {**defaults, **dict(channel_markers or {})}
    packages = [(path, roles) for path in package_dirs]
    refuse_unready(classify_packages(kind, packages, recipe=recipe))
    seed = draw_seed() if seed is None else seed
    if held_out_by is not None and not held_out:
        raise TrainingRefused("a grouping for the held-out images needs a held-out evaluation")
    split = (held_out_split(kind, packages, fraction=held_out_fraction, seed=seed,
                            base_lineage=None if base is None else base.lineage, grouping_key=held_out_by)
             if held_out else None)
    if model_name is None:
        model_name = default_model_name(kind, None if base is None else base.display_name, date.today())
    job = build_training_job(kind=kind, base=base, packages=packages, split=split, length=length,
                             model_name=model_name, runs_root=runs_root, seed=seed, heads=heads, recipe=recipe,
                             with_control=with_control, max_hours=max_hours, for_this_computer=False)
    # The checks a run makes of its packages before it trains (one image in two
    # packages, a held-out group with training images, planes shared across the
    # split), so a job that is written is one its packages let run.
    check_packages(job)
    return job


__all__ = [
    "DEFAULT_HELD_OUT_FRACTION",
    "EligibleBase",
    "FINE_TUNE_PEAK_LR",
    "HeldOutSplit",
    "LENGTH_PRESETS",
    "build_training_job",
    "default_model_name",
    "fine_tune_warmup_epochs",
    "held_out_split",
    "installed_bases",
    "job_for_packages_folder",
    "profile_id_for",
    "resolve_length",
]
