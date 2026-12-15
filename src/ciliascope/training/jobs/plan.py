"""Derive pre-start Train-tab state (channel defaults, package readiness, held-out
split, job, preflight, and time estimate) from user choices.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ciliascope.contracts.training_job import CILIUM_NNUNET, MAX_SEED, NUCLEUS_CPSAM, TrainingJob
from ciliascope.training.jobs.errors import TrainingRefused
from ciliascope.training.jobs.job_builder import (
    EligibleBase,
    HeldOutSplit,
    build_training_job,
    held_out_split,
    resolve_length,
)
from ciliascope.training.jobs.preflight import Preflight
from ciliascope.training.jobs.readiness import ROLES_BY_KIND, PackageReadiness

# The marker-library category of the markers that can play each channel role.
ROLE_CATEGORIES = {"nucleus": "nucleus", "cilium": "cilium-body"}


def draw_seed() -> int:
    """A fresh seed for a run whose user has not chosen one; the job records it."""

    return secrets.randbelow(MAX_SEED + 1)


@dataclass(frozen=True)
class ChannelChoice:
    """Available bindable markers for one channel role, its chosen default, and the
    explanation ``source``.
    """

    role: str
    default: str | None
    available: tuple[str, ...]
    # Why the default is the default, as the tab states it.
    source: str


def channel_choices(kind: str, package_dirs: Sequence[Path], base: EligibleBase | None) -> tuple[ChannelChoice, ...]:
    """Return one ``ChannelChoice`` per role in ``ROLES_BY_KIND[kind]`` from packages'
    declared markers.

    Unreadable packages are skipped here (readiness reports them). Defaults to the
    base model's sole learned marker for that role if recorded, otherwise the
    standard role marker (DAPI for nucleus, ARL13B for cilium).
    """

    from ciliascope.io.package.reader import load_sample_package
    from ciliascope.knowledge.channels.roles import marker_id_for_role
    from ciliascope.knowledge.declared_markers import local_declared_markers, package_declared_markers

    local = local_declared_markers()
    # Each package's markers, with the entry it is read with: this machine's
    # library plus the definitions the package's own manifest carries.
    carried: dict[str, object] = {}
    for package_dir in package_dirs:
        try:
            package = load_sample_package(package_dir)
            library = package_declared_markers(local, package, package_dir).library
        except Exception:  # an unreadable or conflicting package is reported by readiness, not here
            continue
        for assignment in package.channels:
            entry = library.get(assignment.marker_id)
            if entry is not None:
                carried[assignment.marker_id] = entry
    learned = {} if base is None or base.lineage is None else dict(base.lineage.markers_by_role)
    choices = []
    for role in ROLES_BY_KIND[kind]:
        available = tuple(sorted(
            marker for marker, entry in carried.items()
            if entry.bindable and entry.category == ROLE_CATEGORIES[role]))
        trained_on = tuple(learned.get(role, ()))
        if len(trained_on) == 1:
            default, source = trained_on[0], "the marker the starting model was trained on"
        else:
            default, source = marker_id_for_role(role), "the usual marker for this role"
        choices.append(ChannelChoice(role=role, default=default, available=available, source=source))
    return tuple(choices)


@dataclass(frozen=True)
class TrainingSet:
    """Readiness entries for candidate packages with summary counts of ready/unready
    items, annotated objects, and slides.
    """

    readiness: tuple[PackageReadiness, ...]

    @property
    def ready(self) -> tuple[PackageReadiness, ...]:
        """The packages that can train."""
        return tuple(r for r in self.readiness if r.ready)

    @property
    def not_ready(self) -> tuple[PackageReadiness, ...]:
        """The packages that cannot train."""
        return tuple(r for r in self.readiness if not r.ready)

    def not_ready_by_reason(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Each reason a package is not ready, with the images it holds back, the commonest first."""

        groups: dict[str, list[str]] = {}
        for readiness in self.not_ready:
            name = readiness.sample_id or readiness.package_dir.name
            for reason in readiness.refusals:
                groups.setdefault(reason, []).append(name)
        return tuple(sorted(((reason, tuple(names)) for reason, names in groups.items()),
                            key=lambda item: (-len(item[1]), item[0])))

    @property
    def objects(self) -> int:
        """Annotated objects summed over the ready packages."""
        return sum(r.objects or 0 for r in self.ready)

    @property
    def slides(self) -> int:
        """Distinct slides among the ready images that record one."""

        return len({r.slide_id for r in self.ready if r.slide_id})

    @property
    def images_without_slide(self) -> int:
        """Ready images that record no slide."""
        return sum(1 for r in self.ready if not r.slide_id)


@dataclass(frozen=True)
class TrainingChoices:
    """User-selected training inputs from the Train tab. All other job fields are
    derived from these.
    """

    kind: str
    base_profile_id: str | None
    channel_markers: Mapping[str, str]
    held_out: bool
    held_out_fraction: float
    seed: int
    length: str | int
    model_name: str
    heads: str = "transfer"


@dataclass(frozen=True)
class TrainingPlan:
    """Pre-start training plan pairing ``TrainingChoices`` with readiness, split,
    ``TrainingJob`` (or ``refusal``), preflight, epoch count, and pace estimate.
    """

    choices: TrainingChoices
    base: EligibleBase | None
    training_set: TrainingSet
    split: HeldOutSplit | None
    job: TrainingJob | None
    refusal: str | None
    preflight: Preflight | None
    epochs: int
    estimated_training_seconds: float | None
    bases: tuple[EligibleBase, ...] = field(default=())

    @property
    def can_start(self) -> bool:
        """Whether a job was built and its preflight allows Start."""
        return self.job is not None and self.preflight is not None and self.preflight.can_start


def plan_training(
    choices: TrainingChoices,
    package_dirs: Sequence[Path],
    *,
    runs_root: Path,
    bases: Sequence[EligibleBase] | None = None,
    readiness: Sequence[PackageReadiness] | None = None,
) -> TrainingPlan:
    """Build a ``TrainingPlan`` from ``choices`` and ``package_dirs``, running
    readiness, optional held-out split, job construction, preflight, and pace
    estimation.

    Sets ``refusal`` instead of ``job`` when the base is missing, no package is
    ready, or split/job checks refuse. Raises ``ValueError`` for invalid kind,
    length, or held-out fraction.
    """

    from ciliascope.training.jobs.job_builder import installed_bases
    from ciliascope.training.jobs.preflight import preflight
    from ciliascope.training.jobs.readiness import classify_packages
    from ciliascope.training.jobs.run_history import estimated_training_seconds

    kind = choices.kind
    if kind not in (CILIUM_NNUNET, NUCLEUS_CPSAM):
        raise ValueError(f"kind must be {CILIUM_NNUNET!r} or {NUCLEUS_CPSAM!r}, got {kind!r}")
    bases = tuple(installed_bases(kind) if bases is None else bases)
    base = None
    if choices.base_profile_id is not None:
        base = next((b for b in bases if b.profile_id == choices.base_profile_id), None)
    epochs = resolve_length(choices.length)
    roles = dict(choices.channel_markers)
    if readiness is None:
        readiness = classify_packages(kind, [(Path(d), roles) for d in package_dirs])
    training_set = TrainingSet(tuple(readiness))
    ready = [(r.package_dir, roles) for r in training_set.ready]

    def plan(*, split=None, job=None, refusal=None, checked=None):
        training_images = len(ready) - (len(split.held_out_image_keys) if split is not None and split.usable else 0)
        estimate = estimated_training_seconds(runs_root, kind, epochs=epochs, training_images=training_images)
        return TrainingPlan(choices=choices, base=base, training_set=training_set, split=split, job=job,
                            refusal=refusal, preflight=checked, epochs=epochs,
                            estimated_training_seconds=estimate, bases=bases)

    if choices.base_profile_id is not None and base is None:
        return plan(refusal=f"the model {choices.base_profile_id} is no longer installed")
    if not ready:
        return plan(refusal="no package is ready to train on")
    split = None
    if choices.held_out:
        split = held_out_split(kind, ready, fraction=choices.held_out_fraction, seed=choices.seed,
                               base_lineage=None if base is None else base.lineage)
    try:
        job = build_training_job(kind=kind, base=base, packages=ready, split=split, length=epochs,
                                 model_name=choices.model_name, runs_root=runs_root, seed=choices.seed,
                                 heads=choices.heads)
    except TrainingRefused as refusal:
        return plan(split=split, refusal=str(refusal))
    checked = preflight(job, network_bytes=None if base is None else base.weights_bytes,
                        target_spacing_um=None if base is None else base.spacing_um)
    return plan(split=split, job=job, checked=checked)


__all__ = [
    "ChannelChoice",
    "TrainingChoices",
    "TrainingPlan",
    "TrainingSet",
    "channel_choices",
    "draw_seed",
    "plan_training",
]
