"""One-shot supervised inference child entry point (``python -m
ciliascope.runtime.child_process_worker``).

Enforces CPU containment, supervision proof, and accelerator checks before importing
heavy runners, then writes labels and ``child_result.yaml``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ciliascope.io.yaml_files import read_yaml, write_yaml
from ciliascope.runtime.cpu_containment import (
    CPU_CONTAINMENT_ENV_VAR,
    ContainmentVerificationError,
    apply_self_containment,
    cap_torch_threads_from_env,
    spec_by_name,
    verify_self_containment,
)
from ciliascope.runtime.runner_metadata import (
    runner_source_model_id as _runner_source_model_id,
)
from ciliascope.runtime.child_env import (
    CILIUM_PROFILE_ID_ENV_VAR,
    INFERENCE_DEVICE_ENV_VAR,
    INFERENCE_LOG_DIR_ENV_VAR,
    INFERENCE_REGISTRATION_MODULES_ENV_VAR,
)
from ciliascope.runtime.child_result import runner_lineage_fields, write_inference_outputs
from ciliascope.runtime.runtime_safety import (
    SUPERVISED_CHILD_ENV_VAR,
    has_supervised_parent_proof,
    mark_supervised_child_context,
)

if TYPE_CHECKING:
    import numpy as np

# Runner arguments the harness supplies itself; a caller's runner kwargs may
# not set them.
RUNNER_KWARGS_RESERVED_KEYS = frozenset({"pixel_size_um", "cancel_check"})

__all__ = [
    "CILIUM_PROFILE_ID_ENV_VAR",
    "INFERENCE_DEVICE_ENV_VAR",
    "INFERENCE_LOG_DIR_ENV_VAR",
    "INFERENCE_REGISTRATION_MODULES_ENV_VAR",
    "RUNNER_KWARGS_RESERVED_KEYS",
    "SUPERVISED_CHILD_ENV_VAR",
    "apply_containment_from_env",
    "cilium_profile_id_from_env",
    "env_requests_accelerator",
    "main",
    "resolve_inference_device",
]


def resolve_inference_device() -> str:
    """Return the parent-pinned ``CILIASCOPE_INFERENCE_DEVICE`` label (default
    ``"cpu"``) without probing locally.
    """

    return os.environ.get(INFERENCE_DEVICE_ENV_VAR, "cpu")


def main(argv: list[str] | None = None) -> int:
    """Execute one CLI inference request and write ``--result-yaml``, returning 0 on
    success, 1 on failure, or 2 on argparse error.

    Aborts with a failure YAML before heavy imports if requested CPU containment
    fails, a CPU run lacks containment, supervision proof is missing, or a requested
    accelerator is unusable.
    """
    if sys.platform.startswith("win"):
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    containment_record = apply_containment_from_env()
    if containment_record is not None and containment_record.get("verified") is False:
        abort_argv = sys.argv[1:] if argv is None else argv
        return _abort_on_failed_containment(abort_argv, containment_record)

    parser = argparse.ArgumentParser(
        description="Run one CiliaSCOPE inference action in a child process."
    )
    parser.add_argument("--kind", choices=("inference",), required=True)
    parser.add_argument("--runner-id")
    parser.add_argument("--input-image", type=Path, action="append", default=[])
    parser.add_argument("--input-channel", type=int, action="append", default=[])
    parser.add_argument("--output-labels", type=Path, required=True)
    parser.add_argument("--pixel-size-um", type=float, required=True)
    parser.add_argument("--result-yaml", type=Path, required=True)
    parser.add_argument("--runner-kwargs-yaml", type=Path)
    args = parser.parse_args(argv)

    started = time.monotonic()
    # Inference must run contained (or on an accelerator) and under a
    # supervising parent that owns its timeout and process-tree cleanup.
    if containment_record is None and not env_requests_accelerator():
        return _abort_on_missing_cpu_containment(args, started_at=started)
    if not has_supervised_parent_proof(consume=False):
        return _abort_on_missing_supervised_parent(args, started_at=started)
    try:
        # Using the proof checks it again, and the parent's deadline can pass
        # between the two checks; that is the same refusal as a missing proof.
        mark_supervised_child_context(containment_record)
    except RuntimeError as error:
        return _abort_on_missing_supervised_parent(
            args, started_at=started, reported=str(error)
        )

    try:
        if env_requests_accelerator():
            from ciliascope.runtime.devices import require_requested_accelerator_runtime

            require_requested_accelerator_runtime(
                resolve_inference_device(),
                surface=f"{args.kind} child worker",
            )
        if containment_record is not None:
            # The OpenMP variable containment set is replaced by any later
            # torch.set_num_threads call, and the inter-op pool has no
            # variable at all; size both pools before the runner starts work.
            cap_torch_threads_from_env()
        payload = _run_inference(args, started_at=started)
    except Exception as exc:
        payload = {
            "status": "failed",
            "kind": args.kind,
            "runner_id": args.runner_id or args.kind,
            "elapsed_seconds": max(0.0, time.monotonic() - started),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        if containment_record is not None:
            payload["cpu_containment"] = containment_record
        write_yaml(args.result_yaml, payload)
        return 1
    if containment_record is not None:
        payload["cpu_containment"] = containment_record
    write_yaml(args.result_yaml, payload)
    return 0


def cilium_profile_id_from_env() -> str | None:
    """The cilium profile id the parent pinned for this child, or None when unset."""

    return os.environ.get(CILIUM_PROFILE_ID_ENV_VAR, "").strip() or None


def env_requests_accelerator() -> bool:
    """Return whether ``CILIASCOPE_INFERENCE_DEVICE`` requests a CUDA or MPS
    accelerator.
    """

    from ciliascope.runtime.devices import requested_accelerator_kind

    return requested_accelerator_kind(os.environ.get(INFERENCE_DEVICE_ENV_VAR, "")) is not None


def _abort_on_missing_cpu_containment(
    args: argparse.Namespace,
    *,
    started_at: float,
) -> int:
    payload = {
        "status": "failed",
        "kind": args.kind,
        "runner_id": args.runner_id or args.kind,
        "elapsed_seconds": max(0.0, time.monotonic() - started_at),
        "exception_type": "ContainmentRequiredError",
        "message": (
            "Direct CPU child-worker inference requires CPU containment; "
            "launch it through the supervised parent so timeout, process-tree "
            "cleanup, and containment policy are applied before heavy imports."
        ),
    }
    write_yaml(args.result_yaml, payload)
    return 1


def _abort_on_missing_supervised_parent(
    args: argparse.Namespace,
    *,
    started_at: float,
    reported: str | None = None,
) -> int:
    """Write the supervision refusal as the child's result and return exit code 1.

    ``reported`` is what the check that failed said, when it said something:
    the refusal names it, so a failure that is not the proof itself (the
    deadline watchdog could not be started) is not read as a missing proof.
    """

    message = (
        "Heavy child-worker inference requires the supervised parent and "
        "a valid supervision proof; "
        "launch it through the parent harness so timeout and process-tree "
        "cleanup are owned outside the heavy runtime."
    )
    if reported:
        message = f"{message} The check reported: {reported}"
    payload = {
        "status": "failed",
        "kind": args.kind,
        "runner_id": args.runner_id or args.kind,
        "elapsed_seconds": max(0.0, time.monotonic() - started_at),
        "exception_type": "SupervisionRequiredError",
        "message": message,
    }
    write_yaml(args.result_yaml, payload)
    return 1


def apply_containment_from_env() -> dict[str, Any] | None:
    """Apply and verify ``CILIASCOPE_CPU_CONTAINMENT`` if set, returning the containment
    record or ``None``.

    Returns a record with ``verified=False`` on unknown spec, apply error, or
    verification failure so the child aborts before heavy imports.
    """

    name = os.environ.get(CPU_CONTAINMENT_ENV_VAR, "").strip()
    if not name:
        return None
    try:
        spec = spec_by_name(name)
    except ValueError as exc:
        return {
            "requested": name,
            "applied": False,
            "verified": False,
            "error": str(exc),
        }
    try:
        applied = apply_self_containment(spec)
    except Exception as exc:
        return {
            "requested": name,
            "applied": False,
            "verified": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    applied["requested"] = name
    application_errors = _containment_application_errors(applied)
    if application_errors:
        applied["verified"] = False
        applied["verification_error"] = "; ".join(application_errors)
        return applied
    try:
        applied["verification"] = verify_self_containment(applied)
        applied["verified"] = True
    except ContainmentVerificationError as exc:
        applied["verified"] = False
        applied["verification_error"] = f"{type(exc).__name__}: {exc}"
    return applied


def _containment_application_errors(applied: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key, value in applied.items():
        if not isinstance(value, dict):
            continue
        if value.get("applied") is False:
            detail = value.get("error")
            if detail:
                errors.append(f"{key}: {detail}")
            elif value.get("reason"):
                continue
            else:
                errors.append(f"{key}: not applied")
    return errors


def _abort_on_failed_containment(
    argv: list[str] | None,
    containment_record: dict[str, Any],
) -> int:
    """Scan ``argv`` manually for ``--result-yaml``, ``--kind``, and ``--runner-id``,
    write a containment failure record, and return 1.
    """

    result_yaml: Path | None = None
    runner_id: str | None = None
    kind: str | None = None
    args_iter = iter(argv if argv is not None else [])
    for token in args_iter:
        if token == "--result-yaml":
            try:
                result_yaml = Path(next(args_iter))
            except StopIteration:
                break
        elif token == "--kind":
            try:
                kind = next(args_iter)
            except StopIteration:
                break
        elif token == "--runner-id":
            try:
                runner_id = next(args_iter)
            except StopIteration:
                break
    # ``kind`` and ``runner_id`` are omitted when they could not be recovered
    # rather than recorded as a placeholder; the parent's kind and runner-id
    # checks then classify the failure from what is present.
    payload: dict[str, Any] = {
        "status": "failed",
        "elapsed_seconds": 0.0,
        "exception_type": "ContainmentVerificationError",
        "message": (
            "CPU containment requested by parent did not apply or verify; "
            "child aborted before any heavy import to keep the host "
            "responsive."
        ),
        "cpu_containment": containment_record,
    }
    if kind is not None:
        payload["kind"] = kind
    if runner_id is not None:
        payload["runner_id"] = runner_id
    if result_yaml is not None:
        try:
            write_yaml(result_yaml, payload)
        except Exception:
            pass
    return 1


def _import_registration_modules() -> tuple[str, ...]:
    """Import the modules listed in ``CILIASCOPE_INFERENCE_REGISTRATION_MODULES``.

    Each registers its runners on import. Returns the imported names in order.
    """

    raw = os.environ.get(INFERENCE_REGISTRATION_MODULES_ENV_VAR, "").strip()
    if not raw:
        return ()
    from importlib import import_module

    imported: list[str] = []
    for name in raw.split(","):
        module_name = name.strip()
        if not module_name:
            continue
        import_module(module_name)
        imported.append(module_name)
    return tuple(imported)


def _run_inference(args: argparse.Namespace, *, started_at: float) -> dict[str, Any]:
    if args.runner_id is None:
        raise ValueError("--runner-id is required for inference action")
    if not args.input_image:
        raise ValueError(
            "at least one --input-image is required for inference action"
    )

    _import_registration_modules()
    if args.result_yaml is not None:
        # Assigned, not defaulted: the parent exports this variable as the log
        # root, and nested workers must write under this run's directory.
        os.environ[INFERENCE_LOG_DIR_ENV_VAR] = str(Path(args.result_yaml).parent)

    from ciliascope.runtime.runner_contract import (
        get_inference_runner,
        runner_unavailable_reasons,
        spec_accepts_input_arity,
        spec_input_arity_error,
    )

    spec = get_inference_runner(args.runner_id)
    unavailable_reasons = runner_unavailable_reasons(spec)
    if unavailable_reasons:
        raise RuntimeError(" ".join(unavailable_reasons))
    runner = spec.factory()
    channels: tuple[int | None, ...]
    if args.input_channel:
        if len(args.input_channel) != len(args.input_image):
            raise ValueError(
                "--input-channel must be provided once for each --input-image"
            )
        channels = tuple(int(channel) for channel in args.input_channel)
    else:
        channels = tuple(None for _path in args.input_image)
    images = tuple(
        _read_input_image(path, channel=channel)
        for path, channel in zip(args.input_image, channels, strict=True)
    )
    if not spec_accepts_input_arity(spec, len(images)):
        raise ValueError(
            spec_input_arity_error(args.runner_id, spec, len(images), noun="input image(s)")
        )
    run_kwargs: dict[str, Any] = {"pixel_size_um": float(args.pixel_size_um)}
    if args.runner_kwargs_yaml is not None:
        extra_kwargs = read_yaml(args.runner_kwargs_yaml)
        if not isinstance(extra_kwargs, dict):
            raise ValueError("--runner-kwargs-yaml must contain a YAML mapping")
        reserved = [
            str(key)
            for key in extra_kwargs
            if str(key) in RUNNER_KWARGS_RESERVED_KEYS
        ]
        if reserved:
            raise ValueError(
                "--runner-kwargs-yaml contains harness-owned runner argument(s): "
                + ", ".join(sorted(reserved))
            )
        run_kwargs.update(extra_kwargs)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        labels = runner.run(*images, **run_kwargs)
    return _write_success_payload(
        labels,
        output_labels=args.output_labels,
        pixel_size_um=float(args.pixel_size_um),
        kind="inference",
        runner_id=args.runner_id,
        source_model_id=_runner_source_model_id(runner),
        device_label=resolve_inference_device(),
        warning_messages=tuple(str(item.message) for item in captured),
        started_at=started_at,
        **runner_lineage_fields(runner),
    )


def _read_input_image(path: Path, *, channel: int | None) -> np.ndarray:
    from ciliascope.io.source.image_planes import ImagePlaneSource, read_image_plane

    return read_image_plane(ImagePlaneSource(path, channel))


def _write_success_payload(
    labels: object,
    *,
    output_labels: Path,
    pixel_size_um: float,
    kind: str,
    runner_id: str,
    source_model_id: str,
    device_label: str,
    warning_messages: tuple[str, ...],
    training_commit_sha: str | None = None,
    training_data_manifest_sha256: str | None = None,
    inference_runtime: dict[str, str] | None = None,
    started_at: float,
) -> dict[str, Any]:
    """Write the runner's labels (and cascade sidecar) and build the result record."""

    output_fields = write_inference_outputs(
        labels,
        output_labels=output_labels,
        pixel_size_um=pixel_size_um,
        source=f"{kind} inference",
    )
    payload: dict[str, Any] = {
        "status": "succeeded",
        "kind": kind,
        "runner_id": runner_id,
        "source_model_id": source_model_id,
        "device_label": device_label,
        "warning_messages": list(warning_messages),
        "elapsed_seconds": max(0.0, time.monotonic() - started_at),
        **output_fields,
    }
    if training_commit_sha is not None:
        payload["training_commit_sha"] = training_commit_sha
    if training_data_manifest_sha256 is not None:
        payload["training_data_manifest_sha256"] = training_data_manifest_sha256
    if inference_runtime is not None:
        payload["inference_runtime"] = inference_runtime
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
