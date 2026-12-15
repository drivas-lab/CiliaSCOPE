"""Dock assembly and the coordination that spans workflow tabs.

``dock.py`` builds the CiliaSCOPE dock widget from the table in
``registry.py`` and is the only shell module that imports ``surfaces/``. The
rest coordinate state no single tab owns: dock lifecycle
(``dock_lifecycle.py``) and the application close guard for pending writes
(``shutdown_guard.py``), the workflow sidebar (``sidebar.py``), sample and
layer lifecycle (``sample/``), working-copy save and restore
(``working_copy/``), per-cohort scope and persistence (``cohort/``), undo,
mask-event coordination, and status-footer and save-blocker routing.
"""
