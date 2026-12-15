"""SHA-256 integrity gate for a downloaded annotator bundle.

The release script writes a ``SHA256SUMS`` file of ``<hex>  <path>`` lines
(paths relative to the bundle root). Some checksum tools emit the binary-mode
variant ``<hex> *<path>``; the verifier accepts both forms. Before a bundle
replaces installed files, every listed file is recomputed and compared; any
mismatch, a missing listed file, a missing sums file, or a candidate bundle
artifact that the sums file does not cover fails candidate preparation. This
catches the realistic failure for a small trusted channel (a corrupted or truncated
download) without the cost of full signing.
"""
from __future__ import annotations

from pathlib import Path

from ciliascope.distribution.update.release_check import UpdateError
from ciliascope.hashing import sha256_of_file
from ciliascope.name_lists import some_names


class IntegrityError(UpdateError):
    pass


_SWAPPED_FILES = ("pixi.toml", "pixi.lock", "bundle-provenance.yaml")
# Bundle-root files beyond the swapped pixi pair that must be covered by
# SHA256SUMS when present. The launchers are the load-bearing case: the updater
# swaps them in and marks them executable, so a truncated launcher the gate did
# not cover would brick the next double-click launch. ANNOTATING.md and the
# generated PLATFORM.txt are part of every bundle root and are covered for the same
# corrupted-download reason.
_BUNDLE_ROOT_FILES = (
    "Start CiliaSCOPE.command",
    "Start CiliaSCOPE.bat",
    "ANNOTATING.md",
    "PLATFORM.txt",
    "owned-targets.yaml",
)


def _parse_sums(text: str) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # '<hex>  <path>': the digest is the first field, the rest is the path
        # (which may, in principle, contain spaces).
        digest, _, rel = line.partition(" ")
        rel = rel.strip()
        if rel.startswith("*"):
            rel = rel[1:]
        if not digest or not rel:
            raise IntegrityError(f"Malformed SHA256SUMS line: {line!r}")
        sums[rel] = digest.lower()
    return sums


def verify_bundle_hashes(bundle_dir: Path | str) -> None:
    """Verify installed bundle files against ``SHA256SUMS``.

    Raises :class:`IntegrityError` on a missing sums file, a listed file that is
    absent, a digest mismatch, or a wheel / knowledge pack / model pack /
    launcher / swapped bundle-root file present on disk that the sums file does
    not cover. Returns ``None`` when everything matches.
    """
    bundle_dir = Path(bundle_dir)
    sums_path = bundle_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise IntegrityError(
            f"Bundle is missing its SHA256SUMS integrity file at {sums_path}."
        )
    expected = _parse_sums(sums_path.read_text())

    for rel, digest in expected.items():
        target = bundle_dir / rel
        if not target.is_file():
            raise IntegrityError(f"SHA256SUMS lists {rel} but it is not in the bundle.")
        actual = sha256_of_file(target)
        if actual != digest:
            raise IntegrityError(
                f"Hash mismatch for {rel}: expected {digest}, got {actual}."
            )

    # Fail closed on any installed file the sums file does not
    # account for. Old bundles without a knowledge pack remain valid; a bundle
    # that contains any installed knowledge file must list each one.
    listed = set(expected)
    for wheel in (bundle_dir / "wheels").glob("*.whl"):
        rel = wheel.relative_to(bundle_dir).as_posix()
        if rel not in listed:
            raise IntegrityError(
                f"Wheel {rel} is present but not listed in SHA256SUMS."
            )
    for rel in (*_SWAPPED_FILES, *_BUNDLE_ROOT_FILES):
        if (bundle_dir / rel).is_file() and rel not in listed:
            raise IntegrityError(
                f"Bundle file {rel} is present but not listed in SHA256SUMS."
            )
    knowledge_root = bundle_dir / "knowledge"
    if knowledge_root.is_dir():
        for knowledge in knowledge_root.rglob("*"):
            if not knowledge.is_file():
                continue
            rel = knowledge.relative_to(bundle_dir).as_posix()
            if rel not in listed:
                raise IntegrityError(
                    f"Knowledge pack file {rel} is present but not listed in SHA256SUMS."
                )
    models_root = bundle_dir / "models"
    if models_root.is_dir():
        for model_file in models_root.rglob("*"):
            if not (model_file.is_file() or model_file.is_symlink()):
                continue
            rel = model_file.relative_to(bundle_dir).as_posix()
            if rel not in listed:
                raise IntegrityError(
                    f"Model pack file {rel} is present but not listed in SHA256SUMS."
                )
    attestation_root = bundle_dir / "attestations"
    if attestation_root.is_dir():
        for attestation in attestation_root.rglob("*"):
            if not attestation.is_file():
                continue
            rel = attestation.relative_to(bundle_dir).as_posix()
            if rel not in listed:
                raise IntegrityError(
                    f"Build attestation {rel} is present but not listed in SHA256SUMS."
                )


def refuse_files_outside_sums(bundle_dir: Path | str) -> None:
    """Refuse an assembled bundle holding any file ``SHA256SUMS`` does not list.

    This is the check before a release archive is written, stricter than
    :func:`verify_bundle_hashes`, which runs on an installed bundle that
    legitimately carries its built environment. A bundle being assembled must contain
    exactly the listed artifacts plus the sums file itself: anything else
    (above all an environment pixi installed while locking the manifest, built
    for the releasing machine rather than the bundle's platform) would ship
    unverified and inflate the archive.
    """
    bundle_dir = Path(bundle_dir)
    sums_path = bundle_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise IntegrityError(
            f"Bundle is missing its SHA256SUMS integrity file at {sums_path}."
        )
    listed = set(_parse_sums(sums_path.read_text()))
    unlisted = sorted(
        rel
        for rel in (
            path.relative_to(bundle_dir).as_posix()
            for path in bundle_dir.rglob("*")
            if path.is_file() or path.is_symlink()
        )
        if rel != "SHA256SUMS" and rel not in listed
    )
    if unlisted:
        raise IntegrityError(
            f"Assembled bundle holds {len(unlisted)} file(s) SHA256SUMS does not "
            f"list: {some_names(unlisted)}."
        )


__all__ = ["IntegrityError", "refuse_files_outside_sums", "verify_bundle_hashes"]
