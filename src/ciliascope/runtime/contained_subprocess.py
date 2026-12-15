"""Supervised wrapper for external training executables.

The nnU-Net training runner launches ``python -m
ciliascope.runtime.contained_subprocess --surface ... --device ... -- <command>``
under :func:`ciliascope.runtime.process.run_supervised_process`. The wrapper
applies and verifies the CPU containment it is given, checks the parent's
supervision proof with the training deadline ceiling, confirms a requested
accelerator is usable, and only then runs the external command, which
inherits the containment.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from ciliascope.runtime.cpu_containment import CPU_CONTAINMENT_ENV_VAR
from ciliascope.runtime.child_process_worker import apply_containment_from_env
from ciliascope.runtime.runtime_safety import (
    device_requires_cpu_containment,
    mark_supervised_training_child_context,
    require_requested_accelerator_runtime,
    require_supervised_runtime_context,
)

EXIT_OK = 0
EXIT_RUNTIME_FAILURE = 43


def main(argv: list[str] | None = None) -> int:
    """Run the command after ``--`` once the supervised context is established.

    ``--cpu-containment`` names the containment spec; without it any
    inherited ``CILIASCOPE_CPU_CONTAINMENT`` is cleared, and a ``cpu``
    device is then refused. Returns the command's exit code, or
    ``EXIT_RUNTIME_FAILURE`` (43) when no command was given, containment
    did not verify, the supervised context or accelerator check failed, or
    the executable was not found.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--cpu-containment")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("contained subprocess requires a command after --", file=sys.stderr)
        return EXIT_RUNTIME_FAILURE

    if args.cpu_containment:
        os.environ[CPU_CONTAINMENT_ENV_VAR] = args.cpu_containment
    else:
        os.environ.pop(CPU_CONTAINMENT_ENV_VAR, None)

    containment_record = apply_containment_from_env()
    if containment_record is not None and containment_record.get("verified") is False:
        print(
            "could not verify CPU containment before external training command: "
            f"{containment_record.get('verification_error') or containment_record.get('error')}",
            file=sys.stderr,
        )
        return EXIT_RUNTIME_FAILURE

    try:
        mark_supervised_training_child_context(containment_record)
        require_supervised_runtime_context(
            args.surface,
            cpu_containment_required=device_requires_cpu_containment(args.device),
        )
        require_requested_accelerator_runtime(
            args.device,
            surface=args.surface,
            abort_reason="aborting before uncapped external execution.",
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_RUNTIME_FAILURE

    try:
        completed = subprocess.run(command, check=False)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_RUNTIME_FAILURE
    return int(completed.returncode or EXIT_OK)


if __name__ == "__main__":
    raise SystemExit(main())
