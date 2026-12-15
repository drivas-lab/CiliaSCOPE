"""Qt widgets, napari layer adapters and ports used by both the shell and the tabs.

Modules here carry no workflow policy of their own and do not import
``surfaces/``. ``ports/`` holds the plain types through which the shell and
the tabs exchange sample loading, workflow-tab routing, inference kinds and
save blockers without importing each other.
"""
