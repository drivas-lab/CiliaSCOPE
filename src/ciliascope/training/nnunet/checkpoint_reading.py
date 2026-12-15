"""Reading nnU-Net checkpoints without running code they carry.

Every checkpoint CiliaSCOPE unpickles is read here with PyTorch's weights-only
unpickler, or, where a library unpickles it in full, checked here first.

Notes
-----
A PyTorch checkpoint is a pickle, and a pickle may name any importable callable
to be called, with arguments it carries, while it is read. PyTorch's full
unpickler makes those calls, so opening a checkpoint from another machine (a
downloaded model pack, a collaborator's returned fold, a stopped run's
checkpoint on shared storage) can run code. A digest a pack records about its
own files does not change this: it says the bytes are the ones the pack was
built with, not that they are safe to unpickle.

The weights-only unpickler builds tensors, plain containers and primitives,
and refuses any other object a pickle names unless it is on the allowlist.
nnU-Net's logger records its losses and Dice values, and ``_best_ema``, as
NumPy scalars (float32 under NumPy 2, float64 under NumPy 1.x), so the
allowlist adds the scalar constructor ``multiarray.scalar``, ``numpy.dtype``
and the dtype classes of :data:`NUMPY_SCALAR_DTYPES`. The unpickler refuses a
dtype of any other class (complex, string, object, structured) when it sets
the dtype's state, so a scalar of one is refused. The module is
``numpy._core`` under NumPy 2 and ``numpy.core`` under NumPy 1.x, and a
pickle keeps the name it was written under, so the constructor is allowed
under both names and a checkpoint written under either NumPy reads under
either. Every checkpoint nnU-Net 2.8.0
writes reads under this allowlist: model packs, inference copies without
optimizer momentum, and full training checkpoints with SGD momentum,
grad-scaler state, the logger's lists, the trainer's ``init_args`` and
CiliaSCOPE's random-generator state. A checkpoint that needs anything else is
refused with :class:`UntrustedCheckpointRefused`, naming the file and the
objects, and is never loaded with the full unpickler.

PyTorch keeps the allowlist as one set for the process, replaced whole when
entries are added. The NumPy entries are added once, on the first read, and
never removed, so no read on any thread loses an entry it found; an allowlist
added around each read and removed after it would be removed from under a
read still running on another thread.

Where a library reads a checkpoint with its own full unpickler (nnU-Net's
predictor, its trainer's resume), :func:`check_checkpoint_weights_only` reads
the same file first. Bytes the weights-only unpickler accepts name no object
outside its allowlist, so the library's second read of them builds nothing
else.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

NETWORK_WEIGHTS_KEY = "network_weights"

#: The NumPy scalar types a checkpoint may hold: booleans, integers and floats.
NUMPY_SCALAR_DTYPES = (
    "bool",
    "float16",
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
)

#: The scalar constructor under its NumPy 2 and NumPy 1.x names.
_SCALAR_CONSTRUCTOR_NAMES = ("numpy._core.multiarray.scalar", "numpy.core.multiarray.scalar")

_registration_lock = threading.Lock()
_registered = False


class UntrustedCheckpointRefused(ValueError):
    """A checkpoint holds something the weights-only unpickler does not allow.

    Also raised for a file that unpickles but is not an nnU-Net checkpoint
    dictionary. A subclass of ``ValueError``.
    """


def _numpy_dtype_classes() -> tuple[type, ...]:
    import numpy as np

    return tuple(
        sorted({type(np.dtype(name)) for name in NUMPY_SCALAR_DTYPES}, key=lambda cls: cls.__qualname__)
    )


@functools.cache
def _numpy_safe_globals() -> tuple[tuple[object, str], ...]:
    """Each NumPy object the allowlist holds, with the name a pickle gives it."""

    import numpy as np

    try:
        from numpy._core import multiarray
    except ImportError:  # NumPy 1.x
        from numpy.core import multiarray

    return (
        *((multiarray.scalar, name) for name in _SCALAR_CONSTRUCTOR_NAMES),
        (np.dtype, "numpy.dtype"),
        *((cls, f"{cls.__module__}.{cls.__qualname__}") for cls in _numpy_dtype_classes()),
    )


def allow_numpy_scalars() -> None:
    """Add the NumPy scalar entries to PyTorch's weights-only allowlist, once per process.

    Every reader in this module calls it first. Code that calls
    ``torch.load(weights_only=True)`` itself calls it before that read.
    Thread-safe; later calls return at once.

    Notes
    -----
    Each entry is given with the name a pickle uses for it, a form
    ``torch.serialization.add_safe_globals`` accepts from PyTorch 2.6; that is
    how the scalar constructor is allowed under its NumPy 1.x name.
    """

    global _registered
    if _registered:
        return
    with _registration_lock:
        if _registered:
            return
        import torch

        torch.serialization.add_safe_globals(list(_numpy_safe_globals()))
        _registered = True


@functools.cache
def _record_globals() -> dict[tuple[str, str], object]:
    import _codecs
    import collections

    import numpy as np

    dtype_classes = _numpy_dtype_classes()

    def checked_dtype(*args: object) -> object:
        # The weights-only unpickler refuses a dtype of another class when it
        # sets the dtype's state. The C unpickler a record reader uses sets
        # that state with NumPy's own method and checks nothing, so the class
        # is checked here, as the dtype is built.
        built = np.dtype(*args)
        if type(built) not in dtype_classes:
            raise UntrustedCheckpointRefused(
                f"it holds a NumPy {built} scalar; the weights-only unpickler allows only "
                "boolean, integer and floating NumPy scalars"
            )
        return built

    # PyTorch's weights-only unpickler allows these outside torch's own
    # modules by default, in every release from 2.6: the ordered dictionary
    # that holds network weights, the counter, the codec call pickle protocol 2
    # rebuilds bytes with, and the built-in bytearray, set and complex.
    defaults = (
        (collections.OrderedDict, "collections.OrderedDict"),
        (collections.Counter, "collections.Counter"),
        (_codecs.encode, "_codecs.encode"),
        (bytearray, "builtins.bytearray"),
        (set, "builtins.set"),
        (complex, "builtins.complex"),
    )
    resolved: dict[tuple[str, str], object] = {}
    for entry, full_name in (*defaults, *_numpy_safe_globals()):
        module, _, name = full_name.rpartition(".")
        resolved[(module, name)] = checked_dtype if entry is np.dtype else entry
    return resolved


def record_global(module: str, name: str) -> object:
    """Resolve a name a checkpoint's record gives outside torch, as the weights-only unpickler does.

    For a reader that unpickles the pickled record itself and leaves every
    object in torch's modules unbuilt.

    Parameters
    ----------
    module, name : str
        The module and name the pickle gives, as ``pickle.Unpickler.find_class``
        receives them. Python 2 names, which pickle protocol 2 uses for some
        built-ins (``__builtin__``), are mapped to their Python 3 names first,
        as the weights-only unpickler maps them.

    Returns
    -------
    object
        The allowed object. ``numpy.dtype`` resolves to a constructor that
        refuses a dtype outside the allowlist as it builds it.

    Raises
    ------
    UntrustedCheckpointRefused
        If the weights-only unpickler does not allow the name.
    """

    from _compat_pickle import IMPORT_MAPPING, NAME_MAPPING

    if (module, name) in NAME_MAPPING:
        module, name = NAME_MAPPING[(module, name)]
    elif module in IMPORT_MAPPING:
        module = IMPORT_MAPPING[module]
    try:
        return _record_globals()[(module, name)]
    except KeyError:
        raise UntrustedCheckpointRefused(
            f"it names {module}.{name}, which the weights-only unpickler does not allow"
        ) from None


def names_outside_allowlist(path: str | Path) -> list[str]:
    """List the objects a checkpoint's record names that the weights-only unpickler refuses.

    PyTorch reads the names from the record's instructions without carrying
    them out, so nothing is built or called.

    Parameters
    ----------
    path : str or Path
        The checkpoint.

    Returns
    -------
    list of str
        The refused names as ``module.name``, sorted; empty when there are
        none.

    Raises
    ------
    pickle.UnpicklingError
        If the record holds an instruction the weights-only unpickler does not
        read.
    EOFError
        If the record ends early.
    """

    import torch

    allow_numpy_scalars()
    return sorted(torch.serialization.get_unsafe_globals_in_checkpoint(path))


def _refusal_reason(path: Path, error: Exception) -> str:
    """What in the checkpoint the weights-only unpickler refused, for the person who opened it.

    PyTorch wraps the unpickler's own sentence in advice on loading the file
    anyway; the objects the pickle names outside the allowlist, or failing
    that the unpickler's own sentence, say what is wrong without it.
    """

    import pickle

    try:
        named = names_outside_allowlist(path)
    except (ValueError, pickle.UnpicklingError, EOFError):  # a record that cannot be walked lists nothing
        named = []
    if named:
        return f"it names {', '.join(named)}"
    return f"the weights-only unpickler refused it: {error.__context__ or error}"


def load_checkpoint_weights_only(path: str | Path, *, mmap: bool = True) -> dict[str, Any]:
    """Read an nnU-Net checkpoint on the CPU with the weights-only unpickler.

    A file that is not a PyTorch archive at all raises what ``torch.load``
    raises.

    Parameters
    ----------
    path : str or Path
        The checkpoint.
    mmap : bool, default True
        Memory-map the file, so a checkpoint of a gigabyte is not copied into
        memory to read one value from it. A caller that keeps what it read
        (ensemble weights held across many predictions, the generator state
        of a resumed run) passes ``False``, so no mapping holds the file open:
        Windows cannot replace a mapped file, which training does to its
        latest checkpoint as it goes on.

    Returns
    -------
    dict
        The checkpoint, holding a ``network_weights`` mapping.

    Raises
    ------
    UntrustedCheckpointRefused
        If the pickle names an object outside the allowlist (the message names
        the file and the objects), or the file is not an nnU-Net checkpoint
        dictionary.
    """

    import pickle

    import torch

    allow_numpy_scalars()
    path = Path(path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    except pickle.UnpicklingError as error:
        raise UntrustedCheckpointRefused(
            f"{path} is not loaded: {_refusal_reason(path, error)}. The weights-only "
            "unpickler builds only tensors, NumPy numeric scalars and plain containers, "
            "and refuses every other object a pickle names, because it cannot tell an "
            "inert one from one that runs code as the file is read"
        ) from error
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get(NETWORK_WEIGHTS_KEY), Mapping
    ):
        raise UntrustedCheckpointRefused(
            f"{path} is not an nnU-Net checkpoint: it has no {NETWORK_WEIGHTS_KEY} mapping"
        )
    return checkpoint


def check_checkpoint_weights_only(path: str | Path) -> None:
    """Refuse a checkpoint unless the weights-only unpickler reads it.

    Parameters
    ----------
    path : str or Path
        A checkpoint another reader is about to unpickle with the full
        unpickler.

    Raises
    ------
    UntrustedCheckpointRefused
        As :func:`load_checkpoint_weights_only` raises it.

    Notes
    -----
    Nothing read is kept, so this copy is released before the other reader
    makes its own, and the peak is one copy. The read is into memory rather
    than mapped: on Windows a full read of a file straight after a mapping of
    it was released took longer than the mapped read saved (0.61 s against
    0.35 s, for a 474 MB checkpoint read weights-only and then in full).
    """

    load_checkpoint_weights_only(path, mmap=False)
