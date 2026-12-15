"""The dock's workflow-tab routing taxonomy.

``WorkflowTab`` enumerates the workflow tabs that are routing and
activation targets, listed in the order they appear in the dock. Both the
dock shell's tab-activation API (``activate_workflow_tab`` /
``can_activate_workflow_tab``) and the export-blocker disclosure route by
these members: the export classifier stamps a ``target_tab`` on each
blocker entry so a row-click opens the right tab without re-classifying
the reason string. Members route by name, not by position.

Settings is a member because the person's name, which every finalized
image records as its annotator, is entered there. Measure, Compare and
Corpus are not members: none is an export-blocker destination, so none
needs a routing identity here.

The enum is Qt-free and napari-free so the shell, the export surface,
and the pure export policy can all share one taxonomy.
"""

from __future__ import annotations

from enum import Enum
from typing import ClassVar


class WorkflowTab(str, Enum):
    """The workflow-tab routing identities, in dock order."""

    LOAD = "load"
    RUN = "run"
    ANNOTATE = "annotate"
    PARENT_LINKS = "links"
    BASAL = "basal"
    SAVE = "save"
    METADATA = "metadata"
    SETTINGS = "settings"


class WorkflowTabIndexMap(dict[str, int]):
    """Expose canonical workflow keys while accepting known route aliases."""

    # A surface that lives as a section inside another tab routes by its own
    # key to the host tab; the host then opens the section itself.
    _ALIASES: ClassVar[dict[str, str]] = {
        "Link": "Annotate",
        "Links": "Annotate",
        "Basal": "Annotate",
        "Save": "Annotate",
        "Metadata": "Load",
    }

    def __getitem__(self, key: str) -> int:
        return super().__getitem__(self._ALIASES.get(key, key))

    def get(self, key: str, default: int | None = None) -> int | None:
        return super().get(self._ALIASES.get(key, key), default)
