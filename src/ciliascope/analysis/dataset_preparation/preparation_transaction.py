"""Prepare a measured cohort in a resumable filesystem transaction.

Samples are measured one at a time into a hidden pending tree beside the
destination, ``.ciliascope-preparation-<run_id>.incomplete``, whose
``preparation-run.yaml`` records the frozen run specification and each
sample's state. A sample appears under ``samples/<opaque id>`` only after its
attempt directory is verified and renamed into place, and the finished cohort
reaches the destination by one rename of a fully staged and verified tree. An
interrupted run can therefore be resumed or discarded without guessing what a
half-written directory holds. Only one process at a time may act on a
destination (:class:`PreparationOwnerLock`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO

from ciliascope.hashing import sha256_of_file
from ciliascope.io.atomic import fsync_parent_best_effort, fsync_tree_best_effort
from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.contracts.validators import require_sha256
from ciliascope.contracts.preparation_run import (
    PREPARATION_RUN_SCHEMA_VERSION,
    PreparationRunManifest,
    PreparationRunSpec,
    PreparationSampleState,
    PreparationSourceSample,
)
from ciliascope.io.workspace.copy_integrity import require_tree_copy_integrity

MANIFEST_NAME = "preparation-run.yaml"
_EVIDENCE_NAME = "publication-evidence.yaml"
_FINAL_SIDECAR_NAME = "cohort-sidecar.yaml"
_FINAL_CONTRACT_NAME = "validation-contract.yaml"
_FINAL_PROFILE_NAME = "measurement-profile.yaml"
_FINAL_RECIPE_NAME = "analysis-recipe.yaml"
_FailureInjector = Callable[[str, dict[str, object]], None]
_PrepareSample = Callable[[PreparationSourceSample, Path], None]
_VerifySample = Callable[[PreparationSourceSample, Path], Mapping[str, str]]
_WriteDataset = Callable[[Path, PreparationRunManifest], None]
_WriteCohort = Callable[[Path, Path, PreparationRunManifest], None]
_VerifyPublication = Callable[[Path, Path, PreparationRunManifest], Mapping[str, str]]


class PreparationCancellationToken:
    """Thread-safe cancellation request, timed by the monotonic clock.

    One thread calls :meth:`cancel`; the preparation and the code supervising
    its child process poll :meth:`is_cancelled`. Only the first call to
    :meth:`cancel` records a time, in ``cancelled_at`` (``time.monotonic()``
    seconds; ``None`` until cancelled).
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._cancelled_at: float | None = None

    def cancel(self) -> None:
        """Request cancellation and record the monotonic time of the first request."""
        with self._lock:
            if self._cancelled_at is None:
                self._cancelled_at = time.monotonic()
                self._event.set()

    def is_cancelled(self) -> bool:
        """Check for a cancellation request.

        Returns
        -------
        bool
            True once :meth:`cancel` has set the shared event.
        """
        return self._event.is_set()

    @property
    def cancelled_at(self) -> float | None:
        with self._lock:
            return self._cancelled_at


class PreparationCancelledError(RuntimeError):
    """Raised when a preparation is cancelled, after any running child has stopped.

    ``stdout`` and ``stderr`` hold what the stopped child process wrote, or
    empty strings when there was none.
    """

    def __init__(self, message: str, *, stdout: str = "", stderr: str = "") -> None:
        super().__init__(message)
        self.stdout = stdout
        self.stderr = stderr


class PreparationOwnedElsewhereError(RuntimeError):
    """Raised when another process currently owns the preparation run."""


class PreparationOwnerLock:
    """Exclusive advisory lock on one preparation destination, held as a context.

    The lock file is
    ``<destination parent>/.ciliascope-preparation-<destination name>.owner.lock``,
    locked without waiting through ``msvcrt.locking`` on Windows and
    ``fcntl.flock`` elsewhere. It is never deleted.

    Parameters
    ----------
    pending_root : str | Path
        The run's pending tree.
    destination_root : str | Path | None, optional
        The destination; ``None`` reads it from the run manifest in
        `pending_root`.

    Raises
    ------
    ValueError
        If `destination_root` is ``None`` and the pending tree holds no run
        manifest.
    PreparationOwnedElsewhereError
        On entry, if another process holds the lock.
    """

    def __init__(
        self,
        pending_root: str | Path,
        destination_root: str | Path | None = None,
    ) -> None:
        self.pending_root = Path(pending_root).resolve(strict=False)
        if destination_root is None:
            manifest_path = self.pending_root / MANIFEST_NAME
            if not manifest_path.is_file():
                raise ValueError("destination_root is required before a run manifest exists")
            destination_root = PreparationRunManifest.read_yaml(manifest_path).spec.destination_root
        self.destination_root = Path(destination_root).resolve(strict=False)
        self.path = self.destination_root.parent / (
            f".ciliascope-preparation-{self.destination_root.name}.owner.lock"
        )
        self._stream: BinaryIO | None = None

    def __enter__(self) -> PreparationOwnerLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
            os.fsync(stream.fileno())
        stream.seek(0)
        try:
            _lock_stream(stream)
        except OSError as exc:
            stream.close()
            raise PreparationOwnedElsewhereError(
                f"preparation destination is active in another process: {self.destination_root}"
            ) from exc
        self._stream = stream
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc, traceback
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                _unlock_stream(stream)
            finally:
                stream.close()


def _lock_stream(stream: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        return
    import fcntl

    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_stream(stream: BinaryIO) -> None:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def own_preparation(
    pending_root: str | Path,
    destination_root: str | Path | None = None,
):
    """Hold the destination's :class:`PreparationOwnerLock` for a whole action.

    Parameters
    ----------
    pending_root : str | Path
        The run's pending tree.
    destination_root : str | Path | None, optional
        The destination; ``None`` reads it from the run manifest.

    Yields
    ------
    PreparationOwnerLock
        The held lock, which may be passed as ``_owner_lock`` to the
        functions of this module so they do not lock again.
    """

    with PreparationOwnerLock(pending_root, destination_root) as owner:
        yield owner


def _owner_context(
    pending_root: str | Path,
    owner_lock: PreparationOwnerLock | None,
    *,
    destination_root: str | Path | None = None,
):
    expected = Path(pending_root).resolve(strict=False)
    if owner_lock is None:
        return own_preparation(expected, destination_root)
    if destination_root is None and (expected / MANIFEST_NAME).is_file():
        destination_root = PreparationRunManifest.read_yaml(
            expected / MANIFEST_NAME
        ).spec.destination_root
    expected_destination = Path(
        owner_lock.destination_root if destination_root is None else destination_root
    ).resolve(strict=False)
    if (
        owner_lock.pending_root != expected
        or owner_lock.destination_root != expected_destination
        or owner_lock._stream is None
    ):
        raise ValueError("owner lock does not belong to the active preparation run")
    return nullcontext(owner_lock)


def preparation_tool_source_fingerprint() -> str:
    """Fingerprint the installed ``ciliascope`` package that runs preparation.

    Returns
    -------
    str
        Hex SHA-256 over every ``.py``, ``.pyd``, ``.so``, ``.dll`` and
        ``.dylib`` file of the package, in sorted order of
        ``ciliascope/<package-relative path>``; each name and each file's
        bytes are preceded by their length as 8 big-endian bytes.

    Raises
    ------
    RuntimeError
        If the package cannot be found or holds no such file.

    Notes
    -----
    Any change to those files, including a compiled extension added or
    removed, changes the fingerprint, so a recorded fingerprint names the code
    that ran.
    """

    digest = hashlib.sha256()
    for package_name in ("ciliascope",):
        spec = importlib.util.find_spec(package_name)
        if spec is None:
            raise RuntimeError(f"cannot resolve executable package {package_name!r}")
        roots = tuple(Path(path) for path in (spec.submodule_search_locations or ()))
        if not roots and spec.origin is not None:
            roots = (Path(spec.origin),)
        files: list[tuple[str, Path]] = []
        for root in roots:
            if root.is_file():
                files.append((root.name, root))
                continue
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.lower() in {
                    ".py",
                    ".pyd",
                    ".so",
                    ".dll",
                    ".dylib",
                }:
                    files.append((path.relative_to(root).as_posix(), path))
        if not files:
            raise RuntimeError(f"executable package {package_name!r} has no hashable files")
        for relative_path, path in sorted(files):
            framed_name = f"{package_name}/{relative_path}".encode()
            digest.update(len(framed_name).to_bytes(8, "big"))
            digest.update(framed_name)
            content = path.read_bytes()
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
    return digest.hexdigest()


def _pending_root_for(spec: PreparationRunSpec) -> Path:
    return Path(spec.destination_parent) / (f".ciliascope-preparation-{spec.run_id}.incomplete")


def _validated_pending_root(path: str | Path, manifest: PreparationRunManifest) -> Path:
    supplied = Path(path).resolve(strict=False)
    expected = _pending_root_for(manifest.spec).resolve(strict=False)
    if supplied != expected:
        raise ValueError("pending path does not match the validated preparation run")
    return supplied


def _manifest_path(pending_root: Path) -> Path:
    return pending_root / MANIFEST_NAME


def _write_manifest(pending_root: Path, manifest: PreparationRunManifest) -> None:
    manifest.write_yaml(_manifest_path(pending_root))


def _refuse_other_incomplete_destination_run(
    pending_root: Path,
    destination_root: Path,
) -> None:
    for manifest_path in pending_root.parent.glob(
        ".ciliascope-preparation-*.incomplete/preparation-run.yaml"
    ):
        if manifest_path.parent.resolve(strict=False) == pending_root.resolve(strict=False):
            continue
        try:
            manifest = PreparationRunManifest.read_yaml(manifest_path)
        except (OSError, TypeError, ValueError):
            continue
        if manifest.status != "completed" and Path(manifest.spec.destination_root).resolve(
            strict=False
        ) == destination_root.resolve(strict=False):
            raise FileExistsError(
                "another incomplete preparation already targets destination: "
                f"{manifest.spec.run_id}"
            )


def _load_manifest(pending_root: str | Path) -> tuple[Path, PreparationRunManifest]:
    root = Path(pending_root)
    manifest = PreparationRunManifest.read_yaml(_manifest_path(root))
    return _validated_pending_root(root, manifest), manifest


def _replace_sample(
    manifest: PreparationRunManifest,
    index: int,
    state: PreparationSampleState,
    *,
    status: str | None = None,
) -> PreparationRunManifest:
    states = list(manifest.samples)
    states[index] = state
    return replace(
        manifest,
        status=manifest.status if status is None else status,
        revision=manifest.revision + 1,
        samples=tuple(states),
    )


def _inject(
    failure_injector: _FailureInjector | None,
    point: str,
    **context: object,
) -> None:
    if failure_injector is not None:
        failure_injector(point, context)


def _validate_sample_evidence(evidence: Mapping[str, str]) -> dict[str, str]:
    expected = {
        "output_package_sha256",
        "output_payload_sha256",
        "producer_manifest_sha256",
    }
    if set(evidence) != expected:
        raise ValueError("sample verification must return the complete terminal hash set")
    validated = dict(evidence)
    for field_name, digest in validated.items():
        require_sha256(digest, field_name)
    return validated


def _validate_publication_evidence(evidence: Mapping[str, str]) -> dict[str, str]:
    expected = {"dataset_sha256", "cohort_sha256"}
    if set(evidence) != expected:
        raise ValueError("publication verification must return dataset and cohort hashes")
    validated = dict(evidence)
    for field_name, digest in validated.items():
        require_sha256(digest, field_name)
    return validated


def _source_for(
    manifest: PreparationRunManifest,
    state: PreparationSampleState,
) -> PreparationSourceSample:
    source = manifest.spec.source_samples[
        manifest.spec.selected_sample_ids.index(state.source_sample_id)
    ]
    if source.opaque_sample_id != state.opaque_sample_id:
        raise ValueError("private sample mapping differs from the frozen run")
    return source


def _nearest_existing_ancestor(path: Path) -> Path:
    candidate = path.resolve(strict=False)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise FileNotFoundError(f"no existing ancestor for {path}")
        candidate = parent
    return candidate


def _published_state(
    state: PreparationSampleState,
    evidence: Mapping[str, str],
) -> PreparationSampleState:
    return PreparationSampleState(
        source_sample_id=state.source_sample_id,
        opaque_sample_id=state.opaque_sample_id,
        status="published",
        attempt_count=state.attempt_count,
        output_package_sha256=evidence["output_package_sha256"],
        output_payload_sha256=evidence["output_payload_sha256"],
        producer_manifest_sha256=evidence["producer_manifest_sha256"],
        published_package_path=f"samples/{state.opaque_sample_id}",
    )


def _verify_published_sample(
    pending_root: Path,
    manifest: PreparationRunManifest,
    state: PreparationSampleState,
    verify_sample: _VerifySample,
) -> dict[str, str]:
    final_path = pending_root / "samples" / state.opaque_sample_id
    if not final_path.is_dir():
        raise FileNotFoundError(f"published sample is missing: {state.opaque_sample_id}")
    evidence = _validate_sample_evidence(verify_sample(_source_for(manifest, state), final_path))
    if state.status == "published":
        recorded = {
            "output_package_sha256": state.output_package_sha256,
            "output_payload_sha256": state.output_payload_sha256,
            "producer_manifest_sha256": state.producer_manifest_sha256,
        }
        if evidence != recorded:
            raise ValueError(f"published sample evidence mismatch: {state.opaque_sample_id}")
    return evidence


def start_preparation(
    spec: PreparationRunSpec,
    *,
    _owner_lock: PreparationOwnerLock | None = None,
) -> PreparationRunManifest:
    """Start an incomplete run with every sample pending. The destination and pending
    tree must share a filesystem for atomic publication. Refuse a competing run or an
    existing destination.
    """

    pending_root = _pending_root_for(spec)
    with _owner_context(
        pending_root,
        _owner_lock,
        destination_root=spec.destination_root,
    ):
        destination_parent = Path(spec.destination_parent)
        destination_root = Path(spec.destination_root)
        destination_parent.mkdir(parents=True, exist_ok=True)
        destination_device = os.stat(_nearest_existing_ancestor(destination_root)).st_dev
        if os.stat(destination_parent).st_dev != destination_device:
            raise OSError("preparation pending tree and destination must share a filesystem")
        if destination_root.exists():
            raise FileExistsError(f"destination collision: {destination_root}")
        _refuse_other_incomplete_destination_run(pending_root, destination_root)
        if pending_root.exists():
            raise FileExistsError(
                f"preparation pending tree already exists: {pending_root}"
            )

        pending_root.mkdir()
        (pending_root / "samples").mkdir()
        fsync_parent_best_effort(destination_parent)
        manifest = PreparationRunManifest(
            schema_version=PREPARATION_RUN_SCHEMA_VERSION,
            spec=spec,
            status="incomplete",
            revision=0,
            samples=tuple(
                PreparationSampleState(
                    source_sample_id=sample.source_sample_id,
                    opaque_sample_id=sample.opaque_sample_id,
                    status="pending",
                    attempt_count=0,
                )
                for sample in spec.source_samples
            ),
        )
        _write_manifest(pending_root, manifest)
        return manifest


def prepare_next_sample(
    pending_root: str | Path,
    *,
    prepare_sample: _PrepareSample,
    verify_sample: _VerifySample,
    failure_injector: _FailureInjector | None = None,
    cancellation_token: PreparationCancellationToken | None = None,
    _owner_lock: PreparationOwnerLock | None = None,
) -> PreparationRunManifest:
    """Prepare the first unpublished sample in its own attempt directory. Verify the
    package, payload and producer digests before renaming it. Cancellation before
    work starts costs no attempt, and a finished sample can still be published after
    a cancellation request. Keep failed attempts for inspection and re-raise the
    error.
    """

    root = Path(pending_root).resolve(strict=False)
    with _owner_context(root, _owner_lock):
        return _prepare_next_sample_owned(
            root,
            prepare_sample=prepare_sample,
            verify_sample=verify_sample,
            failure_injector=failure_injector,
            cancellation_token=cancellation_token,
        )


def _prepare_next_sample_owned(
    root: Path,
    *,
    prepare_sample: _PrepareSample,
    verify_sample: _VerifySample,
    failure_injector: _FailureInjector | None,
    cancellation_token: PreparationCancellationToken | None,
) -> PreparationRunManifest:
    root, manifest = _load_manifest(root)
    if cancellation_token is not None and cancellation_token.is_cancelled():
        return _cancel_preparation_owned(manifest.spec.run_id, root)
    unfinished = next(
        (
            (index, state)
            for index, state in enumerate(manifest.samples)
            if state.status != "published"
        ),
        None,
    )
    if unfinished is None:
        return manifest
    index, previous = unfinished
    final_path = root / "samples" / previous.opaque_sample_id
    if final_path.exists():
        raise FileExistsError("verified final sample already exists; resume the preparation first")

    attempt_number = previous.attempt_count + 1
    attempt_path = (
        root / "samples" / (f"{previous.opaque_sample_id}.attempt-{attempt_number:06d}.incomplete")
    )
    if attempt_path.exists():
        raise FileExistsError(f"sample attempt collision: {attempt_path.name}")
    running = PreparationSampleState(
        source_sample_id=previous.source_sample_id,
        opaque_sample_id=previous.opaque_sample_id,
        status="running",
        attempt_count=attempt_number,
    )
    manifest = _replace_sample(manifest, index, running, status="incomplete")
    _write_manifest(root, manifest)

    attempt_path.mkdir()
    fsync_parent_best_effort(attempt_path.parent)
    source = _source_for(manifest, running)
    try:
        _inject(failure_injector, "before_measurement", opaque_sample_id=running.opaque_sample_id)
        prepare_sample(source, attempt_path)
        _inject(failure_injector, "after_measurement", opaque_sample_id=running.opaque_sample_id)
        evidence = _validate_sample_evidence(verify_sample(source, attempt_path))
        _inject(
            failure_injector,
            "after_producer_verification",
            opaque_sample_id=running.opaque_sample_id,
        )
        fsync_tree_best_effort(attempt_path)
        os.replace(attempt_path, final_path)
        fsync_parent_best_effort(final_path.parent)
        _inject(
            failure_injector,
            "after_sample_promotion",
            opaque_sample_id=running.opaque_sample_id,
        )
    except PreparationCancelledError:
        cancelled = PreparationSampleState(
            source_sample_id=running.source_sample_id,
            opaque_sample_id=running.opaque_sample_id,
            status="cancelled",
            attempt_count=running.attempt_count,
            failure_reason_code="user_cancelled",
        )
        manifest = _replace_sample(
            manifest,
            index,
            cancelled,
            status="cancelled",
        )
        _write_manifest(root, manifest)
        return manifest
    except Exception:
        failed = PreparationSampleState(
            source_sample_id=running.source_sample_id,
            opaque_sample_id=running.opaque_sample_id,
            status="failed",
            attempt_count=running.attempt_count,
            failure_reason_code="preparation_error",
        )
        _write_manifest(root, _replace_sample(manifest, index, failed, status="failed"))
        raise

    run_status = (
        "cancelled"
        if cancellation_token is not None and cancellation_token.is_cancelled()
        else "incomplete"
    )
    manifest = _replace_sample(
        manifest,
        index,
        _published_state(running, evidence),
        status=run_status,
    )
    _write_manifest(root, manifest)
    return manifest


def _cancel_preparation_owned(
    run_id: str,
    root: Path,
) -> PreparationRunManifest:
    """Record cancellation without deleting attempts or published samples.

    The run becomes ``cancelled``, and so does its first unpublished sample
    (reason ``user_cancelled``). A run already cancelled is returned as is; a
    completed run or another run's id raises ``ValueError``.
    """

    root, manifest = _load_manifest(root)
    if run_id != manifest.spec.run_id:
        raise ValueError("run_id does not match the validated preparation run")
    if manifest.status == "completed":
        raise ValueError("completed preparation runs cannot be cancelled")
    if manifest.status == "cancelled":
        return manifest

    candidates = [
        (index, state)
        for index, state in enumerate(manifest.samples)
        if state.status != "published"
    ]
    selected = candidates[0] if candidates else None
    if selected is None:
        manifest = replace(manifest, status="cancelled", revision=manifest.revision + 1)
        _write_manifest(root, manifest)
        return manifest

    index, state = selected
    cancelled = PreparationSampleState(
        source_sample_id=state.source_sample_id,
        opaque_sample_id=state.opaque_sample_id,
        status="cancelled",
        attempt_count=state.attempt_count,
        failure_reason_code="user_cancelled",
    )
    manifest = _replace_sample(manifest, index, cancelled, status="cancelled")
    _write_manifest(root, manifest)
    return manifest


def resume_preparation(
    pending_root: str | Path,
    *,
    expected_spec: PreparationRunSpec,
    verify_sample: _VerifySample,
    _owner_lock: PreparationOwnerLock | None = None,
) -> PreparationRunManifest:
    """Reconcile the record with disk after checking the scientific fingerprint, paths
    and termination grace period. Recheck published digests, recover verified but
    unrecorded samples and mark interrupted attempts failed. Retain earlier attempts.
    """

    root = Path(pending_root).resolve(strict=False)
    with _owner_context(root, _owner_lock):
        return _resume_preparation_owned(
            root,
            expected_spec=expected_spec,
            verify_sample=verify_sample,
        )


def _resume_preparation_owned(
    root: Path,
    *,
    expected_spec: PreparationRunSpec,
    verify_sample: _VerifySample,
) -> PreparationRunManifest:
    root, manifest = _load_manifest(root)
    if (
        manifest.spec.scientific_fingerprint() != expected_spec.scientific_fingerprint()
        or manifest.spec.termination_grace_seconds != expected_spec.termination_grace_seconds
        or Path(manifest.spec.destination_parent).resolve(strict=False)
        != Path(expected_spec.destination_parent).resolve(strict=False)
        or Path(manifest.spec.destination_root).resolve(strict=False)
        != Path(expected_spec.destination_root).resolve(strict=False)
    ):
        raise ValueError("preparation identity does not match the expected run specification")

    verification_manifest = replace(manifest, spec=expected_spec)

    if manifest.status == "completed":
        for state in manifest.samples:
            _verify_published_sample(root, verification_manifest, state, verify_sample)
        if manifest.spec != expected_spec:
            manifest = replace(
                manifest,
                spec=expected_spec,
                revision=manifest.revision + 1,
            )
            _write_manifest(root, manifest)
        return manifest

    states = list(manifest.samples)
    changed = manifest.status != "incomplete" or manifest.spec != expected_spec
    for index, state in enumerate(states):
        final_path = root / "samples" / state.opaque_sample_id
        if state.status == "published":
            _verify_published_sample(root, verification_manifest, state, verify_sample)
        elif final_path.exists():
            evidence = _verify_published_sample(
                root,
                verification_manifest,
                state,
                verify_sample,
            )
            states[index] = _published_state(state, evidence)
            changed = True
        elif state.status == "running":
            states[index] = PreparationSampleState(
                source_sample_id=state.source_sample_id,
                opaque_sample_id=state.opaque_sample_id,
                status="failed",
                attempt_count=state.attempt_count,
                failure_reason_code="interrupted_attempt",
            )
            changed = True

    if changed:
        manifest = replace(
            manifest,
            spec=expected_spec,
            status="incomplete",
            revision=manifest.revision + 1,
            samples=tuple(states),
        )
        _write_manifest(root, manifest)
    return manifest


def _publication_paths(
    pending_root: Path,
    *,
    dataset_name: str,
    cohort_name: str,
) -> tuple[Path, Path, Path]:
    publication_root = pending_root / "publication"
    destination_name = Path(_load_manifest(pending_root)[1].spec.destination_root).name
    draft_root = publication_root / f"{destination_name}.incomplete"
    return (
        draft_root / dataset_name,
        draft_root / cohort_name,
        publication_root / _EVIDENCE_NAME,
    )


def _read_publication_evidence(path: Path) -> dict[str, Any]:
    payload = read_yaml(path)
    expected = {
        "run_id",
        "final_dataset_path",
        "final_cohort_manifest_path",
        "dataset_sha256",
        "cohort_sha256",
    }
    if set(payload) != expected:
        raise ValueError("publication evidence has an invalid field set")
    for field_name in ("dataset_sha256", "cohort_sha256"):
        require_sha256(payload[field_name], field_name)
    return payload


def _matches_digest(path: Path, expected: object, owner: str) -> None:
    if not path.is_file() or sha256_of_file(path) != expected:
        raise ValueError(f"{owner} does not match staged publication evidence")


def _preserve_incomplete_publication_draft(draft_root: Path) -> None:
    if not draft_root.exists():
        return
    counter = 1
    while True:
        preserved = draft_root.with_name(f"{draft_root.name}.interrupted-{counter:06d}")
        if not preserved.exists():
            os.replace(draft_root, preserved)
            fsync_parent_best_effort(draft_root.parent)
            return
        counter += 1


def publish_prepared_cohort(
    pending_root: str | Path,
    *,
    final_dataset_path: str | Path,
    final_cohort_manifest_path: str | Path,
    write_dataset: _WriteDataset,
    write_cohort_manifest: _WriteCohort,
    verify_publication: _VerifyPublication,
    failure_injector: _FailureInjector | None = None,
    cancellation_token: PreparationCancellationToken | None = None,
    _owner_lock: PreparationOwnerLock | None = None,
) -> PreparationRunManifest:
    """Publish the cohort with one rename after verifying every sample copy. The dataset
    and cohort manifests must be direct children of the destination. Preserve
    interrupted drafts. After a rename, resume checks the published manifests against
    their recorded digests.
    """

    root = Path(pending_root).resolve(strict=False)
    with _owner_context(root, _owner_lock):
        return _publish_prepared_cohort_owned(
            root,
            final_dataset_path=final_dataset_path,
            final_cohort_manifest_path=final_cohort_manifest_path,
            write_dataset=write_dataset,
            write_cohort_manifest=write_cohort_manifest,
            verify_publication=verify_publication,
            failure_injector=failure_injector,
            cancellation_token=cancellation_token,
        )


def _publish_prepared_cohort_owned(
    root: Path,
    *,
    final_dataset_path: str | Path,
    final_cohort_manifest_path: str | Path,
    write_dataset: _WriteDataset,
    write_cohort_manifest: _WriteCohort,
    verify_publication: _VerifyPublication,
    failure_injector: _FailureInjector | None,
    cancellation_token: PreparationCancellationToken | None,
) -> PreparationRunManifest:

    root, manifest = _load_manifest(root)
    if any(state.status != "published" for state in manifest.samples):
        raise ValueError("every sample must be published before cohort publication")
    final_dataset = Path(final_dataset_path).resolve(strict=False)
    final_cohort = Path(final_cohort_manifest_path).resolve(strict=False)
    destination_root = Path(manifest.spec.destination_root).resolve(strict=False)
    for path in (final_dataset, final_cohort):
        if path.parent != destination_root:
            raise ValueError("publication outputs must be direct children of destination_root")

    staged_dataset, staged_cohort, evidence_path = _publication_paths(
        root,
        dataset_name=final_dataset.name,
        cohort_name=final_cohort.name,
    )
    draft_root = staged_dataset.parent
    if not evidence_path.exists():
        if destination_root.exists():
            raise FileExistsError(f"destination collision: {destination_root}")
        _preserve_incomplete_publication_draft(draft_root)
        draft_root.mkdir(parents=True, exist_ok=False)
        packages_root = draft_root / "packages"
        packages_root.mkdir()
        for state in manifest.samples:
            source_package = root / "samples" / state.opaque_sample_id
            copied_package = packages_root / state.opaque_sample_id
            shutil.copytree(source_package, copied_package)
            require_tree_copy_integrity(
                source_package,
                copied_package,
                context="publication package copy",
            )
        shutil.copy2(
            manifest.spec.measurement_profile_path,
            draft_root / _FINAL_PROFILE_NAME,
        )
        sidecar_payload = manifest.spec.to_dict()["reviewed_sidecar_snapshot"]
        if not isinstance(sidecar_payload, dict):
            raise TypeError("reviewed sidecar snapshot must be a mapping")
        sidecar_payload["measurement_profile_path"] = _FINAL_PROFILE_NAME
        recipe_snapshot = manifest.spec.analysis_recipe_snapshot
        has_recipe_file = "analysis_recipe" not in recipe_snapshot
        if has_recipe_file:
            shutil.copy2(
                manifest.spec.analysis_recipe_path,
                draft_root / _FINAL_RECIPE_NAME,
            )
            sidecar_payload["analysis_recipe_path"] = _FINAL_RECIPE_NAME
        else:
            sidecar_payload["analysis_recipe_path"] = None
        if sidecar_payload.get("validation_contract_path") is not None:
            shutil.copy2(
                manifest.spec.validation_contract_path,
                draft_root / _FINAL_CONTRACT_NAME,
            )
            sidecar_payload["validation_contract_path"] = _FINAL_CONTRACT_NAME
        else:
            sidecar_payload["validation_contract_path"] = None
        write_yaml(draft_root / _FINAL_SIDECAR_NAME, sidecar_payload)
        write_dataset(staged_dataset, manifest)
        write_cohort_manifest(staged_cohort, staged_dataset, manifest)
        fsync_tree_best_effort(draft_root)
        hashes = _validate_publication_evidence(
            verify_publication(staged_dataset, staged_cohort, manifest)
        )
        write_yaml(
            evidence_path,
            {
                "run_id": manifest.spec.run_id,
                "final_dataset_path": final_dataset.as_posix(),
                "final_cohort_manifest_path": final_cohort.as_posix(),
                **hashes,
            },
        )
    evidence = _read_publication_evidence(evidence_path)
    if evidence["run_id"] != manifest.spec.run_id:
        raise ValueError("publication evidence belongs to a different run")
    if evidence["final_dataset_path"] != final_dataset.as_posix():
        raise ValueError("final dataset path differs from staged publication evidence")
    if evidence["final_cohort_manifest_path"] != final_cohort.as_posix():
        raise ValueError("cohort path differs from staged publication evidence")

    _inject(failure_injector, "before_cohort_publication", run_id=manifest.spec.run_id)
    if destination_root.exists():
        _matches_digest(final_dataset, evidence["dataset_sha256"], "final dataset")
        _matches_digest(final_cohort, evidence["cohort_sha256"], "cohort marker")
    else:
        if cancellation_token is not None and cancellation_token.is_cancelled():
            _cancel_preparation_owned(manifest.spec.run_id, root)
            raise PreparationCancelledError("cohort preparation was cancelled")
        _matches_digest(staged_dataset, evidence["dataset_sha256"], "staged dataset")
        _matches_digest(staged_cohort, evidence["cohort_sha256"], "staged cohort marker")
        require_tree_copy_integrity(
            root / "samples",
            draft_root / "packages",
            context="publication package copy",
        )
        os.replace(draft_root, destination_root)
        fsync_parent_best_effort(destination_root.parent)
    _inject(
        failure_injector,
        "after_final_dataset_publication",
        run_id=manifest.spec.run_id,
    )

    _inject(
        failure_injector,
        "after_final_cohort_publication",
        run_id=manifest.spec.run_id,
    )
    verified = _validate_publication_evidence(
        verify_publication(final_dataset, final_cohort, manifest)
    )
    if verified != {
        "dataset_sha256": evidence["dataset_sha256"],
        "cohort_sha256": evidence["cohort_sha256"],
    }:
        raise ValueError("published cohort differs from staged publication evidence")
    if manifest.status != "completed":
        manifest = replace(
            manifest,
            status="completed",
            revision=manifest.revision + 1,
        )
        _write_manifest(root, manifest)
    return manifest


def discard_incomplete_preparation(
    run_id: str,
    pending_root: str | Path,
    *,
    expected_destination_root: str | Path | None = None,
    _owner_lock: PreparationOwnerLock | None = None,
) -> None:
    """Delete the pending tree of one named run that has not completed.

    Parameters
    ----------
    run_id : str
        Id of the run to delete; must match the run manifest.
    pending_root : str | Path
        The run's pending tree, removed with everything in it (attempts,
        published samples and any staged publication).
    expected_destination_root : str | Path | None, optional
        When given, must match the run's destination.
    _owner_lock : PreparationOwnerLock | None, optional
        An already held lock for this run.

    Raises
    ------
    ValueError
        If the run id or destination does not match, the pending path is not
        this run's, or the run is ``completed``.
    PreparationOwnedElsewhereError
        If another process holds the destination's lock.
    """

    root = Path(pending_root).resolve(strict=False)
    with _owner_context(root, _owner_lock):
        root, manifest = _load_manifest(root)
        if run_id != manifest.spec.run_id:
            raise ValueError("run_id does not match the validated preparation run")
        if expected_destination_root is not None and (
            Path(expected_destination_root).resolve(strict=False)
            != Path(manifest.spec.destination_root).resolve(strict=False)
        ):
            raise ValueError("destination does not match the validated preparation run")
        if manifest.status == "completed":
            raise ValueError("completed preparation runs cannot be discarded")
        shutil.rmtree(root)
        fsync_parent_best_effort(root.parent)
