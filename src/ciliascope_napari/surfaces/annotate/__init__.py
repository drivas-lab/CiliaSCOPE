"""The Masks tab: mask editing plus the sections that complete an annotation.

The editing loop lives in ``section.py``, ``workflow_controller.py`` and
``edit_session/``, with the tools in ``click_add/``, ``boundary_tools/``,
``instance_ops/`` and ``palette/``. The Masks tab also hosts parent-nucleus
linking (``link/``), basal-body placement and review (``basal/``), and saving
the annotated sample for training (``save/``).
"""
