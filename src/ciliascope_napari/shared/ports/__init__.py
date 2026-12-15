"""Interfaces the shell and the tabs share without importing each other.

- ``sample_loader``: the read and write ports onto the Load images tab's loaded
  sample.
- ``save_blockers``: the vocabulary of reasons a sample cannot be saved for
  training, and their plain-text rendering.
- ``workflow_tabs``: the tab routing taxonomy.
- ``inference_kinds``: the registry of reviewable inference kinds.
"""
