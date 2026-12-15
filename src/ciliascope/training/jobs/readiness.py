"""Evaluate package training readiness by invoking the dataset exporters' own validation
rules directly so readiness and export cannot diverge.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.contracts.training_job import BASAL_BODY_STUDENT_RECIPE, SUPERVISED_RECIPE, TRAINING_RECIPES
from ciliascope.data.labels import label_ids
from ciliascope.datasets.target_views import annotated_cilium_instances
from ciliascope.datasets.cpsam_nucleus_export import (
    dapi_channel_index,
    nucleus_companion_schema,
    require_nucleus_annotation_complete,
)
from ciliascope.io.package.reader import load_sample_package, load_sample_payload
from ciliascope.knowledge.declared_markers import local_declared_markers, package_declared_markers
from ciliascope.knowledge.markers import MarkerLibrary
from ciliascope.training.nnunet.dataset_export import (
    _require_bindable_channel_marker_ids,
    _require_training_annotation_complete,
    _resolve_case_channel_plane_indices,
    _resolve_foreground_class,
)
from ciliascope.training.objectives.target_masks import _require_supervised_training_target_source

CILIUM_KIND = "cilium-nnunet"
NUCLEUS_KIND = "nucleus-cpsam"
CILIUM_ROLES = ("nucleus", "cilium")
NUCLEUS_ROLES = ("nucleus",)
ROLES_BY_KIND = {CILIUM_KIND: CILIUM_ROLES, NUCLEUS_KIND: NUCLEUS_ROLES}


@dataclass(frozen=True)
class PackageReadiness:
    """Per-package readiness result carrying ``sample_id``, ``pixel_size_um``,
    ``slide_id``, ``refusals``, and annotated object count (``None`` when unready).
    """

    package_dir: Path
    sample_id: str | None
    pixel_size_um: float | None
    slide_id: str | None
    refusals: tuple[str, ...]
    # Annotated objects of the job's role in a ready package (cilia, or nuclei).
    objects: int | None = None

    @property
    def ready(self) -> bool:
        """Whether the package has no refusal."""
        return not self.refusals

    def to_dict(self) -> dict[str, object]:
        return {
            "package_dir": str(self.package_dir),
            "sample_id": self.sample_id,
            "pixel_size_um": self.pixel_size_um,
            "slide_id": self.slide_id,
            "ready": self.ready,
            "refusals": list(self.refusals),
            "objects": self.objects,
        }


def _collect(refusals: list[str], check, *args, **kwargs) -> object:
    try:
        return check(*args, **kwargs)
    except ValueError as error:
        refusals.append(str(error))
        return None


def cilium_package_refusals(
    package: SamplePackage,
    *,
    channel_roles: Mapping[str, str],
    marker_library: MarkerLibrary,
    recipe: str = SUPERVISED_RECIPE,
) -> tuple[str, ...]:
    """Return export-rule refusals for a cilium nnU-Net package: role mismatch,
    unsupported mask schema, incomplete cilium annotation, missing/ambiguous bindable
    channel markers, and (for ``basal_body_student``) missing/multiple basal-body
    channels.
    """

    if set(channel_roles) != set(CILIUM_ROLES):
        return (f"channel roles must name exactly {list(CILIUM_ROLES)}, got {sorted(channel_roles)}",)
    refusals: list[str] = []
    sample_id = package.sample_id
    foreground = _collect(refusals, _resolve_foreground_class, package.mask_schema)
    if foreground is not None:
        _collect(refusals, _require_training_annotation_complete, package, sample_id=sample_id,
                 foreground_class_name=foreground)
    markers = tuple(channel_roles[role] for role in CILIUM_ROLES)
    _collect(refusals, _resolve_case_channel_plane_indices, sample_id, package.channels, markers,
             marker_library=marker_library)
    _collect(refusals, _require_bindable_channel_marker_ids, sample_id, markers, marker_library=marker_library)
    if recipe == BASAL_BODY_STUDENT_RECIPE:
        from ciliascope.training.nnunet.basal_body_distillation.recipe import basal_body_marker_channel

        _collect(refusals, basal_body_marker_channel, sample_id, package.channels, marker_library)
    return tuple(refusals)


def nucleus_package_refusals(package: SamplePackage, *, nucleus_marker: str) -> tuple[str, ...]:
    """Return export-rule refusals for a Cellpose-SAM nucleus package: missing nucleus
    instance companion, incomplete nucleus annotation, or missing/ambiguous
    nuclear-stain channel.
    """

    refusals: list[str] = []
    _collect(refusals, nucleus_companion_schema, package)
    _collect(refusals, require_nucleus_annotation_complete, package)
    _collect(refusals, dapi_channel_index, package, nucleus_marker)
    return tuple(refusals)


def classify_packages(
    kind: str,
    packages: Sequence[tuple[str | Path, Mapping[str, str]]],
    *,
    recipe: str = SUPERVISED_RECIPE,
) -> tuple[PackageReadiness, ...]:
    """Classify ``(package_dir, channel_roles)`` pairs for ``kind`` and ``recipe``,
    turning unreadable packages into refusal entries.

    Enforces declared-marker consistency against the local library, finalized-target
    provenance (reading arrays for cilium packages), and centrosome-category
    basal-body channels for ``basal_body_student``. Raises ``ValueError`` for unknown
    ``kind``/``recipe`` or ``basal_body_student`` on nucleus jobs.
    """

    if kind not in ROLES_BY_KIND:
        raise ValueError(f"training kind must be one of {sorted(ROLES_BY_KIND)}, got {kind!r}")
    if recipe not in TRAINING_RECIPES:
        raise ValueError(f"training recipe must be one of {list(TRAINING_RECIPES)}, got {recipe!r}")
    if recipe == BASAL_BODY_STUDENT_RECIPE and kind != CILIUM_KIND:
        raise ValueError(f"the {BASAL_BODY_STUDENT_RECIPE} recipe trains a cilium model, not a {kind} model")
    local_markers = local_declared_markers()
    results: list[PackageReadiness] = []
    for package_dir, channel_roles in packages:
        package_dir = Path(package_dir)
        try:
            package = load_sample_package(package_dir)
        except Exception as error:  # an unreadable package is a refusal, not a crash of the list
            results.append(PackageReadiness(package_dir, None, None, None, (f"package cannot be read: {error}",)))
            continue
        objects = None
        marker_refusals: list[str] = []
        declared = _collect(marker_refusals, package_declared_markers, local_markers, package, package_dir)
        if declared is None:
            # The package's other checks still run, with this machine's own library.
            declared = local_markers
        else:
            _collect(marker_refusals, declared.require_declared, package.sample_id,
                     tuple(a.marker_id for a in package.channels))
        if kind == CILIUM_KIND:
            refusals = list(cilium_package_refusals(package, channel_roles=channel_roles,
                                                    marker_library=declared.library, recipe=recipe))
            try:
                payload = load_sample_payload(package_dir)
                _require_supervised_training_target_source(
                    payload,
                    method_id="nnunet_export",
                    sample_id=package.sample_id,
                )
            except Exception as error:
                refusals.insert(0, f"package is not a finalized training target: {error}")
            else:
                objects = len(label_ids(annotated_cilium_instances(payload)))
        else:
            if set(channel_roles) != set(NUCLEUS_ROLES):
                refusals = [f"channel roles must name exactly {list(NUCLEUS_ROLES)}, got {sorted(channel_roles)}"]
            else:
                refusals = list(nucleus_package_refusals(package, nucleus_marker=channel_roles["nucleus"]))
                if not refusals:
                    objects = len(label_ids(np.asarray(load_sample_payload(package_dir).companion_masks["nucleus"])))
        refusals = [_without_sample_prefix(package, reason) for reason in marker_refusals + refusals]
        results.append(
            PackageReadiness(
                package_dir=package_dir,
                sample_id=package.sample_id,
                pixel_size_um=float(package.pixel_size_um),
                slide_id=package.slide_id,
                refusals=tuple(refusals),
                objects=objects if not refusals else None,
            )
        )
    return tuple(results)


def _without_sample_prefix(package: SamplePackage, reason: str) -> str:
    # The export names the sample in its words; the readiness row names it already.
    prefix = f"sample {package.sample_id} "
    return reason[len(prefix):] if reason.startswith(prefix) else reason


__all__ = [
    "CILIUM_KIND",
    "NUCLEUS_KIND",
    "PackageReadiness",
    "ROLES_BY_KIND",
    "cilium_package_refusals",
    "classify_packages",
    "nucleus_package_refusals",
]
