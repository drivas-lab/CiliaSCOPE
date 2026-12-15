"""Getting CiliaSCOPE and its models onto a user's machine, headless and without Qt.

* ``update/``: check for a newer release, pick the asset for this
  machine, download and hash-verify it, and plan its promotion over a live
  install; ``probe`` feeds the napari update banner.
* ``release/``: validate and archive a staged annotator bundle, record the
  provenance of every artifact in it, and build the model and model-pack
  wheels from model-profile packs.
* ``diagnostics/``: assemble bug reports from session logs and check that the
  loaded native extensions belong to their installed wheels.
* ``nnunet_cilium_pack``: assemble a discoverable model pack from a trained
  nnU-Net cilium fold.

Install and workspace roots are planned by
:mod:`ciliascope.preferences.workspace_layout`, beside the preferences that
name them.

Release checks and downloads use public GitHub URLs without credentials.
"""
from __future__ import annotations

import os

_DEFAULT_DIST_REPO = "drivas-lab/CiliaSCOPE"


def dist_repo() -> str:
    return os.environ.get("CILIASCOPE_DIST_REPO", _DEFAULT_DIST_REPO)


__all__ = ["dist_repo"]
