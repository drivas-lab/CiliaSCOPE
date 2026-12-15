"""Build custom measurement profiles by selecting a subset of a preset's quantities.
Retained quantities keep the base preset's estimators and parameters verbatim.
Omitted ones become ``not_measured``. Automatically closes over runtime dependencies
(including ``skeleton_path``, which mask runs always require) and saves presets under
``~/.ciliascope/knowledge/measurement_profiles/``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from ciliascope.contracts.measurement_profile import (
    ALL_QUANTITIES,
    NOT_MEASURED_ESTIMATOR_ID,
    MeasurementEstimator,
    MeasurementProfile,
)
from ciliascope.errors import InputRefusal
from ciliascope.io.yaml_files import write_yaml
from ciliascope.knowledge import MeasurementProfilePreset
from ciliascope.measurement.profile_rows import runtime_dependencies_for_quantities

# Each quantity as a person choosing what to measure would name it.
QUANTITY_WORDS: Mapping[str, str] = {
    "skeleton_path": "Centerline",
    "length": "Length",
    "curvature": "Curvature",
    "width": "Width",
    "tangent": "Tangent",
    "intensity_profile": "Intensity along the cilium",
    "tip_base": "Base and tip",
    "orientation": "Orientation",
    "distribution_shape": "Signal distribution shape",
    "area_um2": "Area",
    "perimeter_um": "Perimeter",
    "form_factor": "Form factor",
    "eccentricity": "Eccentricity",
    "axis_major_length_um": "Major axis",
    "axis_minor_length_um": "Minor axis",
    "intensity_within_mask": "Intensity within the mask",
    "background_subtracted_intensity": "Background-subtracted intensity",
}

# What a centerline-profiled channel role needs, in the words the checklist
# shows beside the quantity it locks.
CHANNEL_ROLES_WORDS = "channel profiles along the cilium"
# What a channel's local background needs, in the same words.
CHANNEL_BACKGROUND_WORDS = "channel backgrounds around the cilium"


def measured_quantities(profile: MeasurementProfile) -> tuple[str, ...]:
    """The quantities ``profile`` measures, in ``ALL_QUANTITIES`` order."""

    return tuple(
        quantity
        for quantity in ALL_QUANTITIES
        if profile.estimators[quantity].estimator_id != NOT_MEASURED_ESTIMATOR_ID
    )


def _direct_requirements(
    base: MeasurementProfile, quantity: str
) -> frozenset[str]:
    """Return the direct dependency quantities required to measure ``quantity`` under
    ``base``.

    Always includes ``skeleton_path`` (unless ``quantity`` is itself
    ``skeleton_path``) plus runtime dependencies from
    ``runtime_dependencies_for_quantities``.
    """

    required: set[str] = {"skeleton_path"}
    for needed, needed_by in runtime_dependencies_for_quantities(
        base, [quantity]
    ).items():
        if quantity in needed_by:
            required.add(needed)
    required.discard(quantity)
    return frozenset(required)


@dataclass(frozen=True)
class ChecklistSelection:
    """Closed checklist selection over ``base``, tracking user-``ticked`` quantities and
    ``needed_by`` dependency reasons.
    """

    base: MeasurementProfile
    ticked: tuple[str, ...]
    needed_by: Mapping[str, tuple[str, ...]]

    @property
    def measured(self) -> tuple[str, ...]:
        """Every quantity ticked or required, in ``ALL_QUANTITIES`` order."""
        chosen = set(self.ticked) | set(self.needed_by)
        return tuple(quantity for quantity in ALL_QUANTITIES if quantity in chosen)


def checklist_selection(
    base: MeasurementProfile, ticked: Iterable[str]
) -> ChecklistSelection:
    """Close ``ticked`` quantities over ``base``'s estimator and channel-role
    dependencies.

    Raises ``ValueError`` for unknown quantities, quantities ``base`` does not
    measure, or missing dependencies in ``base``.
    """

    ticked_list = list(dict.fromkeys(ticked))
    available = set(measured_quantities(base))
    for quantity in ticked_list:
        if quantity not in ALL_QUANTITIES:
            raise ValueError(f"{quantity!r} is not a measurable quantity")
        if quantity not in available:
            raise ValueError(
                f"measurement profile {base.profile_id!r} does not measure "
                f"{quantity}, so it has no estimator to keep for it"
            )
    reasons: dict[str, set[str]] = {}
    if any(
        binding.geometry == "cilium-centerline" for binding in base.role_bindings
    ):
        # The base profiles a channel along the oriented centerline, and the
        # role bindings carry over unchanged, so the base must measure both.
        for needed in ("tip_base", "skeleton_path"):
            if needed not in available:
                raise ValueError(
                    f"measurement profile {base.profile_id!r} profiles a channel "
                    f"along the cilium but does not measure {needed}, which that needs"
                )
            reasons.setdefault(needed, set()).add(CHANNEL_ROLES_WORDS)
    if any(
        binding.role_kind == "background_subtracted_intensity" for binding in base.role_bindings
    ):
        # A bound channel's background is taken over the segmentation
        # channel's grown region, divided by its length and binned along its
        # oriented centerline, so the base must measure all three.
        for needed in ("background_subtracted_intensity", "length", "tip_base"):
            if needed not in available:
                raise ValueError(
                    f"measurement profile {base.profile_id!r} takes a channel's local "
                    f"background but does not measure {needed}, which that needs"
                )
            reasons.setdefault(needed, set()).add(CHANNEL_BACKGROUND_WORDS)
    pending = list(ticked_list) + [q for q in reasons if q not in ticked_list]
    seen: set[str] = set()
    while pending:
        quantity = pending.pop()
        if quantity in seen:
            continue
        seen.add(quantity)
        for needed in _direct_requirements(base, quantity):
            if needed not in available:
                raise ValueError(
                    f"measurement profile {base.profile_id!r} measures "
                    f"{quantity} but not {needed}, which it needs"
                )
            reasons.setdefault(needed, set()).add(quantity)
            pending.append(needed)
    needed_by = {
        quantity: tuple(
            sorted(
                reasons[quantity],
                key=lambda item: (
                    ALL_QUANTITIES.index(item) if item in ALL_QUANTITIES else len(ALL_QUANTITIES)
                ),
            )
        )
        for quantity in ALL_QUANTITIES
        if quantity in reasons
    }
    return ChecklistSelection(
        base=base,
        ticked=tuple(q for q in ALL_QUANTITIES if q in ticked_list),
        needed_by=needed_by,
    )


def checklist_profile(
    selection: ChecklistSelection, profile_id: str
) -> MeasurementProfile:
    """Return a copy of ``selection.base`` measuring only ``selection.measured`` and
    setting others to ``not_measured``. Preserves all field policies, ciliation
    rules, and role bindings. It raises ``ValueError`` if no quantities are selected.
    """

    measured = set(selection.measured)
    if not measured:
        raise ValueError("choose at least one quantity to measure")
    estimators = {
        quantity: (
            selection.base.estimators[quantity]
            if quantity in measured
            else MeasurementEstimator(
                estimator_id=NOT_MEASURED_ESTIMATOR_ID,
                quantity=quantity,
                parameters={},
                version="1.0.0",
            )
        )
        for quantity in ALL_QUANTITIES
    }
    return replace(selection.base, profile_id=profile_id, estimators=estimators)


_NAME_PATTERN = re.compile(r"[^a-z0-9]+")


def checklist_profile_name(title: str) -> str:
    """Normalize ``title`` to a lowercase ASCII-alphanumeric/underscore preset slug, or
    ``""`` if none.
    """

    return _NAME_PATTERN.sub("_", title.strip().lower()).strip("_")


def user_measurement_profile_dir() -> Path:
    """The user knowledge layer's preset directory, whether or not it exists yet."""

    return Path.home() / ".ciliascope" / "knowledge" / "measurement_profiles"


def checklist_name_problem(
    title: str, existing: Iterable[MeasurementProfilePreset]
) -> str | None:
    """Return a validation error for blank, unusable or duplicate preset names,
    otherwise None.
    """

    if not title.strip():
        return "Enter a name."
    name = checklist_profile_name(title)
    if not name:
        return "Use at least one letter or digit in the name."
    for preset in existing:
        if preset.name == name:
            return f"That name is taken by {preset.title}."
    return None


def save_checklist_preset(
    selection: ChecklistSelection,
    *,
    base_preset: MeasurementProfilePreset,
    title: str,
    existing: Iterable[MeasurementProfilePreset],
    user_dir: Path | None = None,
) -> Path:
    """Write ``selection`` as a user preset YAML preserving ``base_preset`` status and
    caveat, and return its path.

    Raises ``InputRefusal`` if ``title`` is invalid, collides with an existing
    preset, or its target file already exists.
    """

    existing = tuple(existing)
    problem = checklist_name_problem(title, existing)
    if problem is not None:
        raise InputRefusal(problem)
    name = checklist_profile_name(title)
    directory = user_dir if user_dir is not None else user_measurement_profile_dir()
    path = directory / f"{name}.yaml"
    if path.exists():
        raise InputRefusal(f"A profile file named {path.name} already exists; choose another name.")
    profile = checklist_profile(selection, name)
    words = ", ".join(QUANTITY_WORDS[q].lower() for q in selection.measured)
    document: dict[str, object] = {
        "preset": {
            "name": name,
            "title": title.strip(),
            "summary": (
                f"Measures {words}, each with the estimator and parameters of "
                f"the {base_preset.title} profile ({base_preset.name})."
            ),
            "status": base_preset.status,
            "caveat": " ".join(base_preset.caveat.split()),
        },
        **profile.to_dict(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    write_yaml(path, document)
    return path


__all__ = [
    "CHANNEL_BACKGROUND_WORDS",
    "CHANNEL_ROLES_WORDS",
    "ChecklistSelection",
    "QUANTITY_WORDS",
    "checklist_name_problem",
    "checklist_profile",
    "checklist_profile_name",
    "checklist_selection",
    "measured_quantities",
    "save_checklist_preset",
    "user_measurement_profile_dir",
]
