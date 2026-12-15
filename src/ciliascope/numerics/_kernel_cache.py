"""numba compilation of the numerics kernels, cached on disk one file per specialization.

A kernel is compiled once for each combination of argument types and CPU it
is used with (a specialization), and the machine code is kept on disk so a
later process loads it without compiling.

Notes
-----
numba's own cache (``cache=True``) keeps, for each function, one index file
that maps every specialization to a numbered data file. To save one, a
process reads the index, takes the lowest unused number, writes the index
back and then writes the data file, with nothing held across those steps.
Two processes that save different specializations of one function at the
same moment can both take the same number. The index entry that survives
then names a data file holding the other specialization's machine code, and
a later process loads and runs it, because nothing read back from the data
file says which specialization it was compiled for (numba issue 10862,
present in numba 0.65.0). For these kernels the wrong code returns plausible
wrong numbers: the spline evaluator compiled for a constant derivative order
of 0 returns positions when asked for first and second derivatives. The
wrong entry stays until the kernel's source file changes.
The same collision between two CPU models sharing one cache folder, as the
nodes of a cluster do, runs code built for another CPU's instruction set.

Here every specialization has a file of its own, named by a digest of
everything numba distinguishes specializations by: the argument types, the
CPU name and feature set, and the bytecode of the function and its closure
values. The file holds the numba version, a stamp of the source the code was
compiled from, that key, and the compiled code, written under a temporary
name and moved into place in one step. A process loads a file only when all
three match its own, so a file can supply code for nothing but the
specialization it was saved for. Processes that save the same specialization
at once write equivalent files and either one may remain; a process that
reads while another writes finds the old file, the new one or none, and a
file it cannot read or use is a miss that it compiles and replaces.

The source stamp is the size and modification time of the kernel's own
source file, which is all numba's cache watches, together with a digest of
every source file of this package. A kernel's machine code contains the code
of the kernels it calls and the values of the module constants it reads, and
those live in other files of the package (the periodic fit calls the spline
evaluator in ``fitpack``; the circle fits read their status codes from
``status``). Watching only the kernel's own file would keep serving code
built from the old callee after the callee is edited. With the digest, a
process started after an edit to any file of the package compiles every
kernel again.

A process reads the digest once, when it starts, and may still be running
when the package is edited; the modules it imports after that are the edited
ones. Code it compiled then would carry the digest of the source it started
with while containing the edited source, so before saving, a process reads
the digest again and saves nothing when it has changed.
"""

from __future__ import annotations

import glob
import hashlib
import os
import pickle
import uuid

import numba
from numba import njit
from numba.core.caching import FunctionCache
from numba.core.serialize import dumps
from numba.extending import is_jitted

_FILE_SUFFIX = ".kernel"


def source_digest(package_folder: str) -> str:
    """Digest of the name and contents of every Python source file under ``package_folder``.

    Parameters
    ----------
    package_folder : str
        Folder walked recursively, in sorted order.

    Returns
    -------
    str
        SHA-256 hex digest over each ``.py`` file's relative path, byte
        length and contents.
    """
    digest = hashlib.sha256()
    for folder, subfolders, names in os.walk(package_folder):
        subfolders.sort()
        for name in sorted(names):
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            relative = os.path.relpath(path, package_folder).replace(os.sep, "/")
            with open(path, "rb") as handle:
                contents = handle.read()
            # Lengths keep one file's name and bytes from running into the next's.
            digest.update(f"{relative}\0{len(contents)}\0".encode("utf-8"))
            digest.update(contents)
    return digest.hexdigest()


_NUMERICS_FOLDER = os.path.dirname(os.path.abspath(__file__))
_NUMERICS_SOURCE_DIGEST = source_digest(_NUMERICS_FOLDER)


class SpecializationCache(FunctionCache):
    """Disk cache of one kernel's compiled specializations, one self-describing file each.

    Parameters
    ----------
    py_func
        The Python function the kernel is compiled from.

    Notes
    -----
    A saved file is loaded only when its numba version, source stamp and
    specialization key all equal the loading process's; see the module
    docstring for why each is needed.
    """

    def __init__(self, py_func):
        super().__init__(py_func)
        self._source_stamp = (self._impl.locator.get_source_stamp(), _NUMERICS_SOURCE_DIGEST)

    def _specialization_path(self, key) -> str:
        signature, cpu, code_hashes = key
        text = repr((str(signature), cpu, code_hashes))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return os.path.join(
            self._cache_path, f"{self._impl.filename_base}-{digest}{_FILE_SUFFIX}"
        )

    def _load_overload(self, sig, target_context):
        if not self._enabled:
            return None
        key = self._index_key(sig, target_context.codegen())
        try:
            with open(self._specialization_path(key), "rb") as handle:
                # The version is pickled apart from the rest, which another
                # numba version may not be able to unpickle.
                if pickle.load(handle) != numba.__version__:
                    return None
                source_stamp, saved_key, compiled = pickle.loads(handle.read())
        except (EOFError, pickle.UnpicklingError):
            # Not a whole file, as a full disk or an interrupted copy leaves.
            return None
        except OSError:
            # No file yet, or one that cannot be read at this moment: a network
            # filesystem reports a stale handle for a file another node has
            # just replaced. numba's cache treats an unreadable data file as a
            # miss in the same way.
            return None
        if source_stamp != self._source_stamp or saved_key != key:
            return None
        return self._impl.rebuild(target_context, compiled)

    def _save_overload(self, sig, data):
        if not self._enabled or not self._impl.check_cachable(data):
            return
        if source_digest(_NUMERICS_FOLDER) != self._source_stamp[1]:
            # The package was edited after this process read its digest, so
            # this code may hold source the digest does not describe.
            return
        self._impl.locator.ensure_cache_path()
        key = self._index_key(sig, data.codegen)
        record = dumps((self._source_stamp, key, self._impl.reduce(data)))
        path = self._specialization_path(key)
        temporary = f"{path}.tmp.{uuid.uuid4().hex[:16]}"
        try:
            with open(temporary, "wb") as handle:
                pickle.dump(numba.__version__, handle, protocol=-1)
                handle.write(record)
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def flush(self):
        """Remove every saved specialization of this kernel."""
        pattern = os.path.join(
            glob.escape(self._cache_path),
            glob.escape(self._impl.filename_base) + "-*" + _FILE_SUFFIX,
        )
        for path in glob.glob(pattern):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


def cached_njit(function):
    """Compile ``function`` in nopython mode, keeping each specialization on disk.

    Parameters
    ----------
    function
        Python function to compile.

    Returns
    -------
    numba dispatcher or function
        The compiled dispatcher, using :class:`SpecializationCache`. With
        ``NUMBA_DISABLE_JIT`` set, numba returns the Python function and
        nothing is cached.

    Notes
    -----
    The cache folder is the one numba would use for ``cache=True``:
    ``NUMBA_CACHE_DIR`` when set, otherwise ``__pycache__`` beside the source
    file, otherwise the per-user numba cache folder.
    """
    compiled = njit(function)
    if is_jitted(compiled):
        compiled._cache = SpecializationCache(function)
    return compiled
