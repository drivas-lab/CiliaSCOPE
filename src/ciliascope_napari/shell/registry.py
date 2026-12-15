"""Declarative table of the workflow surfaces the dock shell assembles.

The dock builds its sidebar from this table: tab order, titles, activation
aliases, the undo control, scope bands, and which ``WorkflowTab`` routing
members land on each tab. Adding a surface is one ``SurfaceSpec`` entry.

``sections`` runs after the widget has built its sections and returns the
tab's content widgets. ``workflow_tab_names`` holds ``WorkflowTab`` member
names rather than members, so this table does not import the WorkflowTab
enum.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LockedLandingSpec:
    """Fixed banner/CTA strings for a stage that renders a locked landing.

    The per-evaluation ``(enabled, reason)`` comes from the spec's
    ``precondition``; this carries the stage title and the call-to-action that
    routes the user to the enabling stage.
    """

    title: str
    cta_label: str
    cta_target_key: str


@dataclass(frozen=True)
class SurfaceSpec:
    key: str
    """Stable tab key used in ``workflow_tab_indices`` and routing."""

    title: str
    """Sidebar display title (equals ``key`` except where they intentionally differ)."""

    tooltip: str
    sections: Callable[[Any], tuple]
    """``widget -> tuple[QWidget, ...]`` producing this tab's content."""

    activate_aliases: tuple[str, ...] = ()
    """Extra names ``activate_tab`` accepts as routes to this tab."""

    has_undo: bool = False
    workflow_tab_names: tuple[str, ...] = ()
    """``WorkflowTab`` enum member names that route to this tab. A member
    whose content is hosted as a section inside this tab (parent links,
    basal bodies, and save-for-training inside Masks; details inside Images)
    routes here too, and :func:`sub_section_for_workflow_tab` names the
    section to open."""

    numeral: int | None = None
    """The step number painted before the title, for the five steps of the
    folder flow; ``None`` for the training and workspace surfaces."""

    scope: str = "steps"
    """Sidebar grouping band. ``steps`` are the numbered stages of the
    folder flow; ``training`` builds models from registered samples; and
    ``workspace`` is global configuration. One divider is drawn at each
    band change (see :func:`scope_band_starts`)."""

    precondition: Callable[[Any], tuple[bool, str]] | None = None
    """``widget -> (enabled, reason)``. When present and disabled, the sidebar item is
    disabled and the reason is shown before interaction. ``None`` means always enabled."""

    locked_landing: LockedLandingSpec | None = None
    """When set, a failing ``precondition`` renders a selectable locked landing
    (reason banner + CTA) instead of disabling the row."""

    sub_band_caption: str | None = None
    """An intra-band sub-caption painted above this surface's row. It
    subordinates this surface (and the rows following it within the same band)
    under a quieter label than the band caption, and marks no band boundary of
    its own."""

    def __post_init__(self) -> None:
        # A locked landing is driven entirely by the precondition result: with no
        # precondition there is nothing to decide locked from unlocked, so the row
        # would open a landing it can never leave. Refuse that configuration at
        # import time rather than fail deep in widget construction.
        if self.locked_landing is not None and self.precondition is None:
            raise ValueError(
                f"Surface {self.key!r} sets locked_landing but no precondition; "
                "a locked landing needs a precondition to unlock it."
            )


SURFACE_REGISTRY: tuple[SurfaceSpec, ...] = (
    SurfaceSpec(
        key="Load",
        title="Load images",
        tooltip="Open a folder of images.",
        sections=lambda w: (w.sample_loader_section,),
        activate_aliases=("images", "metadata"),
        workflow_tab_names=("LOAD", "METADATA"),
        numeral=1,
    ),
    SurfaceSpec(
        key="Run",
        title="Find objects",
        tooltip="Find nuclei and cilia in this image or in every image of the run.",
        sections=lambda w: (w.run_section,),
        activate_aliases=("predict", "find"),
        workflow_tab_names=("RUN",),
        numeral=2,
    ),
    SurfaceSpec(
        key="Annotate",
        title="Masks",
        tooltip="Draw masks by hand, or check and fix found ones.",
        sections=lambda w: (
            w.annotate_section,
            w.links_group,
            w.basal_group,
            w.save_for_training_group,
        ),
        activate_aliases=(
            "mask", "annotate", "cilia", "nuclei",
            "links", "basal", "package", "pkg", "reviewed",
        ),
        has_undo=True,
        workflow_tab_names=("ANNOTATE", "PARENT_LINKS", "BASAL", "SAVE"),
        numeral=3,
    ),
    # Measure runs on the image's current masks, or over every image of the
    # folder that has masks. It stays selectable while locked: with no masks
    # its landing names the two ways to get some, rather than disabling the row.
    SurfaceSpec(
        key="Measure",
        title="Measure",
        tooltip="Measure this image's objects, or every image of the run.",
        sections=lambda w: (w.measure_section,),
        activate_aliases=("measure",),
        precondition=lambda w: w.measure_section.surface_activation_state(),
        locked_landing=LockedLandingSpec(
            title="Measure this image",
            cta_label="Find objects",
            cta_target_key="Run",
        ),
        numeral=4,
    ),
    SurfaceSpec(
        # The routing key names the route, not the visible surface: the tab
        # the user reads as Compare groups is addressed as "CohortAnalysis".
        key="CohortAnalysis",
        title="Compare groups",
        tooltip="Compare conditions in a separate window.",
        sections=lambda w: (w.compare_tab_section,),
        activate_aliases=("Compare", "compare", "cohort", "overview"),
        numeral=None,
    ),
    SurfaceSpec(
        key="Corpus",
        title="Corpus",
        tooltip="Images saved for training.",
        sections=lambda w: (w.corpus_header_badge, w.corpus_tab_section),
        scope="training",
    ),
    SurfaceSpec(
        key="Train",
        title="Train",
        tooltip="Train a model on your saved images.",
        sections=lambda w: (w.train_tab_section,),
        scope="training",
        precondition=lambda w: w.train_tab_section.activation_state(),
        locked_landing=LockedLandingSpec(
            title="Train a model",
            cta_label="Open Corpus",
            cta_target_key="Corpus",
        ),
    ),
    SurfaceSpec(
        key="Settings",
        title="Settings",
        tooltip="Workspace folder and your name.",
        sections=lambda w: (w.settings_section,),
        scope="workspace",
        workflow_tab_names=("SETTINGS",),
    ),
)


# A ``WorkflowTab`` member whose content lives as a section inside a tab, and
# the section key the host tab opens for it.
_SUB_SECTION_FOR_WORKFLOW_TAB: dict[str, str] = {
    # The mask tools are a section of Masks too; routing to them from Save
    # for training, which sits in the same tab, has to switch the section.
    "ANNOTATE": "masks",
    "PARENT_LINKS": "links",
    "BASAL": "basal",
    "SAVE": "save",
    "METADATA": "details",
}

# Activation aliases that name a section inside a tab rather than the tab.
_SUB_SECTION_FOR_ALIAS: dict[str, str] = {
    "links": "links",
    "basal": "basal",
    "package": "save",
    "pkg": "save",
    "reviewed": "save",
    "metadata": "details",
}


def sub_section_for_workflow_tab(name: str) -> str | None:
    """The hosted section a ``WorkflowTab`` member name opens, if any."""

    return _SUB_SECTION_FOR_WORKFLOW_TAB.get(name)


def sub_section_for_alias(alias: str) -> str | None:
    """The hosted section an activation alias opens, if any."""

    return _SUB_SECTION_FOR_ALIAS.get(alias)


def _validate_registry(specs: tuple[SurfaceSpec, ...]) -> None:
    """Reject a registry whose locked-landing call-to-action points nowhere.

    A call-to-action that routes to a key no surface answers to would render a
    button that silently does nothing when clicked. Catch that when the registry
    is built rather than leaving a dead control in place.
    """
    route_keys = {spec.key for spec in specs}
    route_keys |= {alias for spec in specs for alias in spec.activate_aliases}
    for spec in specs:
        if spec.locked_landing is None:
            continue
        target = spec.locked_landing.cta_target_key
        if target not in route_keys:
            raise ValueError(
                f"Surface {spec.key!r} routes its locked-landing call-to-action "
                f"to {target!r}, which no surface answers to."
            )


_validate_registry(SURFACE_REGISTRY)


def activation_aliases() -> dict[str, str]:
    """Activation alias -> tab key."""
    return {alias: spec.key for spec in SURFACE_REGISTRY for alias in spec.activate_aliases}


def tabs_with_undo() -> frozenset[str]:
    """Tab keys that carry the undo control."""
    return frozenset(spec.key for spec in SURFACE_REGISTRY if spec.has_undo)


def tab_label_for(tab) -> str:
    """The visible sidebar title for a ``WorkflowTab`` routing member.

    The registry's ``title`` is the one source of truth for what the user
    reads on the tab, so a blocker message naming a destination and the
    button routing to it can never disagree.
    """

    key = workflow_tab_name_to_key().get(tab.name)
    for spec in SURFACE_REGISTRY:
        if spec.key == key:
            return spec.title
    return str(getattr(tab, "value", tab))


def workflow_tab_name_to_key() -> dict[str, str]:
    """``WorkflowTab`` member name -> tab key."""
    return {
        name: spec.key
        for spec in SURFACE_REGISTRY
        for name in spec.workflow_tab_names
    }


_SCOPE_BAND_CAPTIONS: dict[str, str] = {
    "steps": "",
    "training": "Training",
    "workspace": "",
}


def scope_band_captions() -> tuple[tuple[str, str], ...]:
    """First tab key of each captioned scope band paired with its caption.

    The numbered steps carry no caption (their numerals say what they are)
    and Settings needs none; the training band is captioned so it can be
    folded and unfolded by name.
    """
    pairs: list[tuple[str, str]] = []
    previous_scope: str | None = None
    for spec in SURFACE_REGISTRY:
        if spec.scope != previous_scope and _SCOPE_BAND_CAPTIONS[spec.scope]:
            pairs.append((spec.key, _SCOPE_BAND_CAPTIONS[spec.scope]))
        previous_scope = spec.scope
    return tuple(pairs)


def scope_band_starts() -> tuple[tuple[str, str], ...]:
    """First tab key of every scope band paired with the band's scope key."""

    pairs: list[tuple[str, str]] = []
    previous_scope: str | None = None
    for spec in SURFACE_REGISTRY:
        if spec.scope != previous_scope:
            pairs.append((spec.key, spec.scope))
        previous_scope = spec.scope
    return tuple(pairs)


def sub_band_captions() -> tuple[tuple[str, str], ...]:
    """Tab key paired with its intra-band sub-caption, for surfaces that set one.

    Mirrors :func:`scope_band_captions`: the dock resolves each key to its tab
    index and paints the sub-caption above that row, subordinating it under the
    band caption without adding a selectable row.
    """
    return tuple(
        (spec.key, spec.sub_band_caption)
        for spec in SURFACE_REGISTRY
        if spec.sub_band_caption is not None
    )
