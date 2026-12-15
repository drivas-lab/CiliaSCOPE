"""The grounds on which a checkpoint file is taken for the one its training recorded.

A training run records its final checkpoint by sha256. A file is the recorded
checkpoint on its own digest, or, when a return of trained cells carried it
without its optimizer momentum, on the return part manifest that lists the
file's digest beside the digest of the checkpoint as trained. The attestation
itself is :func:`ciliascope.training.nnunet.returned_checkpoint.attest_checkpoint`;
a model pack's manifest records which basis held.
"""

from __future__ import annotations

#: The file hashes to the digest its training recorded.
BASIS_RECORDED_DIGEST = "recorded_digest"
#: A return part manifest lists the file as the copy, without optimizer
#: momentum, of the checkpoint whose digest its training recorded.
BASIS_RETURN_MANIFEST = "return_manifest"

CHECKPOINT_ATTESTATION_BASES = frozenset({BASIS_RECORDED_DIGEST, BASIS_RETURN_MANIFEST})

__all__ = ["BASIS_RECORDED_DIGEST", "BASIS_RETURN_MANIFEST", "CHECKPOINT_ATTESTATION_BASES"]
