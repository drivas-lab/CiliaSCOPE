"""Basal-body suggestion recipes, and the image a basal-body point is placed on.

Basal-body annotation is open on every image whatever its stains: a person's
basal-body records are their own attestation, and nothing here decides which
stain may mark a basal body. What depends on the stain is the automatic
suggestion. A basal-body recipe is the per-marker procedure for turning a
centrosome-channel image into one starter-suggestion point per cilium, and
only `PERICENTRIN_RECIPE` is registered, because pericentrin is the only stain
whose focus bounds have been set; on every other image the suggestion is
unavailable and each point is placed by hand. `resolve_basal_body_recipe`
says whether it applies. The registry refuses to
register a recipe against a marker_id whose library entry is non-bindable
(e.g. `unknown-stain`), so a structural typo or sentinel binding cannot pull
through to runtime.

`basal_body_image_channel` names the channel a point is placed on when the
image has a centrosome stain (any bindable marker the marker library registers
in the centrosome category), so the point is put on the stain the person is
reading. Without one the point is placed on the cilium mask.

These recipes are declarative per-marker parameters, not estimator logic:
the focus-detection algorithm that consumes them lives in
``ciliascope.numerics``, and this registry only names the parameters and the
marker each set binds to.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing import Iterable

from ciliascope.contracts.basal_body_prediction_recipes import is_model_predicted_base_recipe
from ciliascope.contracts.channels import ChannelAssignment, SampleChannels
from ciliascope.knowledge.markers import (
    CENTROSOME_CATEGORY,
    MarkerId,
    MarkerLibrary,
    bundled_marker_library,
    load_marker_library,
)


@dataclass(frozen=True)
class BasalBodyRecipe:
    """Per-marker basal-body starter-suggestion parameters.

    Attributes
    ----------
    marker_id : MarkerId
        The marker whose channel the suggestion reads.
    component_support_fraction : float
        Threshold, as a fraction of a component's peak intensity, that
        estimates the half-peak support region around a candidate focus;
        ``0 < f <= 1``. Smaller fractions admit broader components; larger
        fractions pin the support to the peak's immediate neighbourhood.
    component_min_support_px : int
        Smallest half-peak support, in pixels, accepted as a focus-like
        candidate; single-pixel speckles fall below it.
    component_max_support_px : int
        Largest half-peak support, in pixels, accepted before the candidate
        region is treated as a merged centrosomal blob rather than a single
        focus; must exceed ``component_min_support_px``.
    """

    marker_id: MarkerId
    component_support_fraction: float
    component_min_support_px: int
    component_max_support_px: int

    def __post_init__(self) -> None:
        if not isinstance(self.marker_id, str) or not self.marker_id.strip():
            raise ValueError(
                f"BasalBodyRecipe.marker_id must be a non-empty string, "
                f"got {self.marker_id!r}"
            )
        if not 0.0 < self.component_support_fraction <= 1.0:
            raise ValueError(
                "BasalBodyRecipe.component_support_fraction must satisfy "
                f"0 < f <= 1, got {self.component_support_fraction!r}"
            )
        if (
            not isinstance(self.component_min_support_px, int)
            or self.component_min_support_px < 1
        ):
            raise ValueError(
                "BasalBodyRecipe.component_min_support_px must be a positive "
                f"int, got {self.component_min_support_px!r}"
            )
        if (
            not isinstance(self.component_max_support_px, int)
            or self.component_max_support_px <= self.component_min_support_px
        ):
            raise ValueError(
                "BasalBodyRecipe.component_max_support_px must be a positive "
                f"int greater than component_min_support_px, "
                f"got max={self.component_max_support_px!r}, "
                f"min={self.component_min_support_px!r}"
            )


# The pericentrin support thresholds are provisional starter-suggestion
# bounds, not yet calibrated against a labeled pericentrin subset. The
# half-peak support fraction of 0.5 is the standard full-width-at-half-
# maximum cut for a single focus; the 2-to-96-pixel support window
# brackets a single centrosomal focus (above single-pixel speckle, below
# the area at which a tight mother-daughter doublet reads as one merged
# blob) at the ~0.09 µm/px pixel sizes these images are acquired at.
PERICENTRIN_RECIPE = BasalBodyRecipe(
    marker_id="pericentrin",
    component_support_fraction=0.5,
    component_min_support_px=2,
    component_max_support_px=96,
)


def build_basal_body_registry(
    recipes: Iterable[BasalBodyRecipe],
    library: MarkerLibrary,
) -> dict[MarkerId, BasalBodyRecipe]:
    """Build a basal-body recipe registry, checking each recipe's marker against ``library``.

    Raises `ValueError` when a recipe targets a marker_id the library
    does not know, or targets one whose entry is non-bindable. The
    module-level `BASAL_BODY_RECIPES` is the result of calling this
    with `(PERICENTRIN_RECIPE,)` and the bundled core library.
    """

    registry: dict[MarkerId, BasalBodyRecipe] = {}
    for recipe in recipes:
        entry = library.get(recipe.marker_id)
        if entry is None:
            raise ValueError(
                f"basal-body recipe references unknown marker_id "
                f"{recipe.marker_id!r}; the marker library must register "
                f"the marker before a recipe binds against it"
            )
        if not entry.bindable:
            raise ValueError(
                f"basal-body recipe refuses to bind against non-bindable "
                f"marker_id {recipe.marker_id!r}"
            )
        registry[recipe.marker_id] = recipe
    return registry


BASAL_BODY_RECIPES: dict[MarkerId, BasalBodyRecipe] = build_basal_body_registry(
    (PERICENTRIN_RECIPE,), load_marker_library()
)


def centrosome_suggestions_lack_a_centrosome_channel(
    annotations: Iterable[object],
    marker_ids: Iterable[str | None],
    library: MarkerLibrary | None = None,
) -> bool:
    """Whether basal-body suggestions read from a centrosome stain sit on an image without one.

    A suggestion read from the centrosome stain (a ``predicted`` record whose
    recipe is not a trained model's base head) can only exist where such a
    stain was imaged, so a sample package refuses it unless a channel carries
    a bindable centrosome-category marker. A base point a cilium model
    predicted from the nucleus and cilium channels needs no such channel, and
    neither does a person's decision on a point. The state arises when the
    channel a suggestion was read from is renamed, or is set back to
    unconfirmed, after the suggestion was made.

    ``annotations`` are ``BasalBodyAnnotation`` records; ``marker_ids`` are
    the image's channel markers, ``None`` for an unnamed channel. ``library``
    defaults to what :func:`load_marker_library` loads with no arguments: the
    bundled core library, with no user-authored or cohort entries.
    """

    if not any(
        getattr(annotation, "status", None) == "predicted"
        and not is_model_predicted_base_recipe(getattr(annotation, "source_recipe_id", None))
        for annotation in annotations
    ):
        return False
    resolved = library if library is not None else load_marker_library()
    for marker_id in marker_ids:
        if marker_id is None:
            continue
        entry = resolved.get(marker_id)
        if entry is not None and entry.bindable and entry.category == CENTROSOME_CATEGORY:
            return False
    return True


def basal_body_image_channel(
    channels: SampleChannels, library: MarkerLibrary | None = None
) -> ChannelAssignment | None:
    """Return the channel a basal-body point is placed on, or None.

    That is a channel carrying a centrosome stain: any bindable marker the
    marker library registers in the centrosome category, with or without a
    suggestion recipe. When several qualify (rare), one with a recipe wins,
    so the point is placed on the image the suggestion reads; otherwise the
    lowest channel index wins. None means the image has no centrosome stain,
    and a point is placed on the cilium mask instead; review is open either
    way.

    ``library`` is the marker library the channels are read with; a marker a
    lab declared in the centrosome category qualifies through it. It defaults
    to the built-in library.
    """

    resolved = resolve_basal_body_recipe(channels)
    if resolved is not None:
        return resolved[1]
    matches = channels.for_selector(
        CENTROSOME_CATEGORY, bundled_marker_library() if library is None else library
    )
    if not matches:
        return None
    return min(matches, key=lambda assignment: assignment.index)


def resolve_basal_body_recipe(
    channels: SampleChannels,
) -> tuple[BasalBodyRecipe, ChannelAssignment] | None:
    """Return the registered recipe and the channel it applies to, or None.

    None means no channel binds a marker that has a recipe. When several
    channels do (a misconfigured image), the lowest channel index wins;
    the resolver does not raise.
    """

    for assignment in sorted(channels, key=lambda a: a.index):
        recipe = BASAL_BODY_RECIPES.get(assignment.marker_id)
        if recipe is not None:
            return recipe, assignment
    return None
