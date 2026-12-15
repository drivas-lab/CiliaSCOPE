"""One package per workflow tab in the dock sidebar.

The tab set and order come from ``shell/registry.py``: Images (``load``),
Find objects (``run``), Masks (``annotate``, which also holds the parent-link,
basal-body and save-for-training sections), Measure, Compare (``compare``),
Corpus, Train, and Settings. Types that the shell and the tabs exchange live
in ``shared/ports/``.
"""
