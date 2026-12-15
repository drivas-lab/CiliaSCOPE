"""Content digests recorded in CiliaSCOPE provenance.

Every digest a record stores comes from this module, so two records that name
the same bytes carry the same hex string and a reader can recompute either.
Each digest is a hex SHA-256; what differs is what it covers.

File digests
    :func:`sha256_of_file` hashes a file's bytes exactly as stored.
    :func:`sha256_of_text_file` hashes a text file with every CRLF and every
    lone CR read as LF (:func:`text_lf_bytes`), so a source file checked out
    with Windows or classic Mac line endings keeps the identity it has on
    Linux and macOS. Ledger pins of tracked text, nnU-Net reader-source,
    ``dataset.json`` and ``splits_final.json`` digests, and the nnU-Net
    source-tree digest all use this one rule.

Array digests
    :func:`hash_sample_array` covers a fixed header (format tag, dtype string,
    rank, shape) and then the C-ordered array bytes, so two arrays with the
    same bytes but a different dtype or shape never collide. A digest over
    several arrays and parameters folds each array's digest by name rather
    than framing the raw bytes again.

Package inventory tree digest
    :func:`package_tree_sha256` identifies an expanded sample-package tree
    from its sorted relative paths, byte lengths and file digests. The frozen
    corpus records it as ``package_tree_sha256`` and its tag is fixed.

Recovery tree identity
    :func:`recovery_tree_identity` identifies a finalized package tree in the
    finalize and Unfinalize receipts: every directory and every file's bytes,
    streamed in walk order, with the total byte count beside the digest. It is
    a different quantity from the inventory tree digest, so it carries its
    own tag and records its version beside the digest.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ciliascope.io.workspace import write_tracking
from ciliascope.io.workspace.durable_fs import ensure_path_not_reparse_point, is_link_or_reparse_point

# NumPy is imported inside the array digests only. The contract layer reaches
# this module at import time, and the supervised inference child entry points
# import the contracts before any array exists, so a module-level NumPy import
# would load it into every child whether or not it hashes an array.
if TYPE_CHECKING:
    import numpy as np

    from ciliascope.data.bbox_mask import BBoxMask

_CHUNK_BYTES = 1024 * 1024


# ---------------------------------------------------------------------------
# File digests
# ---------------------------------------------------------------------------


def sha256_of_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file's bytes as stored.

    Streams the file in 1 MiB chunks so a large artifact (a model
    checkpoint, an exported weight file) is hashed without loading it whole
    into memory. The digest is the plain hash of the content, with no
    framing prefix.
    """

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_lf_bytes(path: str | Path) -> bytes:
    """Return a text file's bytes with CRLF and lone CR both rewritten to LF.

    The rewrite works on bytes, so it needs no decoding: in UTF-8 and ASCII a
    CR byte is always the carriage-return character, never part of a
    multi-byte sequence. A digest that frames several files (a source-tree
    digest over relative paths) folds these bytes; a digest of one file uses
    :func:`sha256_of_text_file`.
    """

    return Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def sha256_of_text_file(path: str | Path) -> str:
    """Return the hex SHA-256 of :func:`text_lf_bytes` for one text file."""

    return hashlib.sha256(text_lf_bytes(path)).hexdigest()


# ---------------------------------------------------------------------------
# Array digests
# ---------------------------------------------------------------------------


def _write_array_header(digest: hashlib._Hash, dtype: np.dtype, shape: tuple[int, ...]) -> None:
    import numpy as np

    digest.update(b"ciliaml-array-v1\0")
    digest.update(np.dtype(dtype).str.encode("ascii"))
    digest.update(b"\0")
    digest.update(str(len(shape)).encode("ascii"))
    digest.update(b"\0")
    for dim in shape:
        digest.update(str(int(dim)).encode("ascii"))
        digest.update(b"\0")


def hash_sample_array(array: np.ndarray) -> str:
    """Return the canonical digest of an array: header, then C-ordered bytes."""
    import numpy as np

    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    _write_array_header(digest, contiguous.dtype, contiguous.shape)
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def hash_bbox_as_full_canvas(mask: BBoxMask) -> str:
    """Hash a bbox-backed bool mask as its logical full-canvas array.

    Equal to ``hash_sample_array(mask.to_full_canvas())`` but streams the
    zero rows and column padding instead of allocating the canvas.
    """
    import numpy as np

    digest = hashlib.sha256()
    _write_array_header(digest, np.dtype(np.bool_), tuple(mask.canvas_shape))

    height, width = mask.canvas_shape
    y0, x0 = mask.origin_yx
    dense_height, dense_width = mask.dense.shape
    zero_row = b"\0" * width
    prefix = b"\0" * x0
    suffix = b"\0" * (width - x0 - dense_width)
    dense = np.ascontiguousarray(mask.dense, dtype=np.bool_)
    for row in range(height):
        local_y = row - y0
        if 0 <= local_y < dense_height:
            digest.update(prefix)
            digest.update(dense[local_y].tobytes())
            digest.update(suffix)
        else:
            digest.update(zero_row)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Package inventory tree digest
# ---------------------------------------------------------------------------


def package_tree_sha256(package_root: str | Path) -> str:
    """Hash sorted relative paths, lengths, and file digests for a package tree.

    Links, reparse points and entries that are neither files nor directories
    are refused, since the digest could not say what they point at. A file
    the active durable-write owner has verified on its own is left out.
    """

    root = Path(package_root)
    if not root.is_dir() or is_link_or_reparse_point(root):
        raise ValueError(f"package root must be a plain directory: {root}")
    files: list[Path] = []
    for path in root.rglob("*"):
        if is_link_or_reparse_point(path):
            raise ValueError(f"package tree contains a link or reparse point: {path}")
        if path.is_file():
            if not write_tracking.excluded(path):
                files.append(path)
        elif not path.is_dir():
            raise ValueError(f"package tree contains a non-ordinary entry: {path}")
    return package_tree_records_sha256(
        (
            path.relative_to(root).as_posix(),
            path.stat().st_size,
            sha256_of_file(path),
        )
        for path in files
    )


def package_tree_records_sha256(records: Iterable[tuple[str, int, str]]) -> str:
    """Hash already-inventoried ``(relative path, byte length, file digest)`` records.

    Gives the same digest as :func:`package_tree_sha256` over the tree the
    records describe.
    """

    ordered = sorted(records, key=lambda item: item[0])
    relative_paths = [item[0] for item in ordered]
    if len(relative_paths) != len(set(relative_paths)):
        raise ValueError("package tree records contain repeated relative paths")
    digest = hashlib.sha256()
    digest.update(b"ciliaml-package-tree-v1\0")
    for relative_path, byte_length, file_sha256 in ordered:
        relative = relative_path.encode("utf-8")
        file_digest = file_sha256.encode("ascii")
        digest.update(str(len(relative)).encode("ascii"))
        digest.update(b":")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(str(byte_length).encode("ascii"))
        digest.update(b"\0")
        digest.update(file_digest)
        digest.update(b"\n")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Recovery tree identity
# ---------------------------------------------------------------------------

# The digest version a receipt records beside each tree identity. Its domain
# tag keeps a recovery tree digest apart from the inventory tree digest above,
# which frames a different record stream.
RECOVERY_TREE_DIGEST_VERSION = 2
_RECOVERY_TREE_TAG = b"ciliascope-recovery-tree-v2\0"


def recovery_tree_identity(root: str | Path) -> dict[str, object]:
    """Digest and byte count of a package tree as a recovery receipt records them.

    Parameters
    ----------
    root : str or Path
        The package folder.

    Returns
    -------
    dict
        ``sha256``, the tree digest; ``size_bytes``, the total bytes of its
        files; and ``tree_digest_version``, :data:`RECOVERY_TREE_DIGEST_VERSION`.

    Raises
    ------
    ValueError
        When ``root`` is not a folder.

    Notes
    -----
    After the domain tag, directories and files are visited in sorted walk
    order. A directory contributes ``D``, its relative path, and NUL
    separators; a file contributes ``F`` and its relative path the same way,
    then its bytes and a NUL. A link or reparse point anywhere under the tree
    is refused.
    """

    root = Path(root)
    ensure_path_not_reparse_point(root)
    if not root.is_dir():
        raise ValueError(f"package tree does not exist: {root}")
    digest = hashlib.sha256()
    digest.update(_RECOVERY_TREE_TAG)
    size_bytes = 0
    for current, directory_names, file_names in os.walk(root, followlinks=False):
        current_path = Path(current)
        directory_names.sort()
        file_names.sort()
        for directory_name in directory_names:
            directory = current_path / directory_name
            ensure_path_not_reparse_point(directory)
            relative = directory.relative_to(root).as_posix().encode("utf-8")
            digest.update(b"D\0" + relative + b"\0")
        for file_name in file_names:
            path = current_path / file_name
            ensure_path_not_reparse_point(path)
            relative = path.relative_to(root).as_posix().encode("utf-8")
            digest.update(b"F\0" + relative + b"\0")
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
                    size_bytes += len(chunk)
                    digest.update(chunk)
            digest.update(b"\0")
    return {
        "sha256": digest.hexdigest(),
        "size_bytes": size_bytes,
        "tree_digest_version": RECOVERY_TREE_DIGEST_VERSION,
    }


def recovery_tree_matches(root: str | Path, recorded: Mapping[str, object]) -> bool:
    """Whether ``root`` still has the tree identity a receipt recorded.

    Parameters
    ----------
    root : str or Path
        The package folder.
    recorded : Mapping
        The identity as a receipt holds it; a ``resolved_path`` beside it is
        ignored.

    Returns
    -------
    bool
        True when :func:`recovery_tree_identity` of ``root`` equals it.
    """

    expected = {
        key: value for key, value in recorded.items() if key != "resolved_path"
    }
    return recovery_tree_identity(root) == expected


__all__ = [
    "RECOVERY_TREE_DIGEST_VERSION",
    "hash_bbox_as_full_canvas",
    "hash_sample_array",
    "package_tree_records_sha256",
    "package_tree_sha256",
    "recovery_tree_identity",
    "recovery_tree_matches",
    "sha256_of_file",
    "sha256_of_text_file",
    "text_lf_bytes",
]
