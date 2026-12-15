"""Excluded edge objects remain marked in the tables. Omitting them from summaries does
not correct spatial bias in density or nearest-neighbour distance.
"""

from __future__ import annotations

from ciliascope.contracts.measurement_profile import MeasurementProfile

EDGE_EXCLUSION_EXPLANATION = (
    "Cilia and nuclei touching a ticked edge stay in the tables but are left "
    "out of every statistic. This does not correct edge bias in nucleus "
    "density or nearest-neighbour distance."
)


def edge_bias_notice(profile: MeasurementProfile) -> str | None:
    """The sentence a reader of density readouts needs when edges are excluded.

    ``None`` when the profile excludes no edge.
    """

    edges = profile.field_aggregator.excluded_edges
    if not edges:
        return None
    named = _edge_list(edges)
    fraction = profile.field_aggregator.minimum_visible_arc_fraction
    rescue = (
        ""
        if fraction is None
        else (
            f" (a nucleus whose outline is at least {fraction:.0%} visible was "
            "kept)"
        )
    )
    return (
        f"Cilia and nuclei touching the {named} image "
        f"{'edge were' if len(edges) == 1 else 'edges were'} left out of every "
        f"statistic{rescue}; they stay in the tables, named in excluded_by. Each count "
        "follows its own object: a counted nucleus is still ciliated by a linked "
        "cilium the frame cuts, and an interior cilium still counts when its "
        "nucleus touches an excluded edge. Leaving them "
        "out does not correct edge bias in nucleus density or nearest-neighbour "
        "distance, because a nucleus inside the frame can have its nearest "
        "neighbour outside it. The edge-corrected nearest-neighbour distance "
        "accounts for that; the uncorrected density and distance do not."
    )


def _edge_list(edges: tuple[str, ...]) -> str:
    if len(edges) == 1:
        return edges[0]
    return ", ".join(edges[:-1]) + " and " + edges[-1]


__all__ = [
    "EDGE_EXCLUSION_EXPLANATION",
    "edge_bias_notice",
]
