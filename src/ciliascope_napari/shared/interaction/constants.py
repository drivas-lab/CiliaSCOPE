"""Centralized numeric constants for canvas-click interaction."""

from __future__ import annotations

# Square radius around a click within which click resolution searches for a
# single resolvable label. Five pixels keeps nucleus selection local while
# still forgiving near-edge clicks.
CLICK_HIT_RADIUS_PX: int = 5

# Cilia are thin, frequently only a few pixels wide, and often lie next
# to or across nuclei. Their selection target therefore needs a larger
# acquisition radius than nucleus masks. The resolver still refuses
# equal-distance ties between different labels, so enlarging this radius
# mainly helps isolated near-misses rather than selecting through
# ambiguous clusters.
CILIUM_CLICK_HIT_RADIUS_PX: int = 14

# Place-mode clicks use the same pointer-grace concept as selection clicks.
BASAL_PLACEMENT_VALIDATION_RADIUS_PX: int = CLICK_HIT_RADIUS_PX
