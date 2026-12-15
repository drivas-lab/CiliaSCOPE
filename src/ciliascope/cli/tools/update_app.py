"""``ciliascope-update``: check for, download, and plan an annotator self-update.

``check`` and ``download`` serve a person at a terminal; ``plan`` is what the
desktop launchers run before promoting a staged candidate over the live
install. A success is a short YAML status on stdout. A failure is one
actionable line of prose (check the connection),
never a traceback, with exit code 1; ``plan`` exits 2 when it lacks its paths
or rejects the candidate, which tells the launcher to keep the current
install. It is not a ``ciliascope`` verb because those answer every failure
with a coded YAML document. The work itself lives in
:mod:`ciliascope.distribution`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from ciliascope.cli._yaml_io import emit_success
from ciliascope.distribution.update.install_upgrade import InstallUpgradeError
from ciliascope.distribution.update.probe import resolve_status
from ciliascope.distribution.update.promotion_plan import plan_promotion
from ciliascope.distribution.update.release_check import UpdateError, UpdateRefused
from ciliascope.distribution.update.updater import (
    BUNDLE_FAILED_CHECK,
    BundleFailedCheck,
    fetch_and_stage_update,
)
from ciliascope.cli._yaml_io import protect_output_streams


def _run_check() -> int:
    try:
        status = resolve_status()
    except UpdateError as exc:
        print(str(exc))
        return 1
    emit_success({
        "current": status.current,
        "latest": status.latest,
        "available": status.available,
    })
    return 0


def _run_download(install_root: str) -> int:
    try:
        version = fetch_and_stage_update(install_root)
    except UpdateError as exc:
        # The plugin's sentence for a bundle that failed its check sends the
        # person to its session log; the command line keeps none, so it says
        # what happened without that pointer.
        print(f"{BUNDLE_FAILED_CHECK}." if isinstance(exc, BundleFailedCheck) else str(exc))
        # A refusal whose cause is a check's finding (file names, digests,
        # the verifier's last line) prints that finding after it, since the
        # command line keeps no log to hold it.
        cause = exc.__cause__
        if isinstance(exc, UpdateRefused) and isinstance(cause, UpdateError):
            print(f"What the check found: {str(cause).strip()}")
        return 1
    emit_success({"staged": True, "version": version})
    return 0


def _resolve_plan_path(argv_value: str | None, env_name: str) -> str | None:
    """Prefer the explicit argv value; fall back to an environment variable.

    A Windows double-click launcher cannot pass an install path that contains
    a shell metacharacter (``&``, ``%``, spaces) as a command-line argument
    through a batch ``pixi`` shim without cmd re-parsing it, so it hands the
    path in an environment variable instead, the same mechanism the launcher
    already uses to reach :func:`verify_promoted_install`. A macOS launcher
    passes the path as an argument, where quoting is sufficient.
    """
    if argv_value:
        return argv_value
    env_value = os.environ.get(env_name)
    return env_value or None


def _run_plan(candidate: str | None, live: str | None, preserve_root: str | None) -> int:
    candidate = _resolve_plan_path(candidate, "CILIASCOPE_PLAN_CANDIDATE")
    live = _resolve_plan_path(live, "CILIASCOPE_PLAN_LIVE")
    preserve_root = _resolve_plan_path(preserve_root, "CILIASCOPE_PLAN_PRESERVE")
    if not candidate or not live:
        print(
            "ciliascope-update plan needs a candidate and a live install root, "
            "given as --candidate/--live or via CILIASCOPE_PLAN_CANDIDATE/"
            "CILIASCOPE_PLAN_LIVE."
        )
        return 2
    try:
        plan = plan_promotion(
            candidate_root=Path(candidate),
            live_root=Path(live),
            preserve_root=Path(preserve_root) if preserve_root else None,
        )
    except InstallUpgradeError as exc:
        # A deterministic pre-transaction rejection: nothing was mutated and the
        # same candidate will be rejected identically on every launch. Exit 2 is
        # the launcher's signal to abandon the candidate and keep running the
        # current install.
        print(str(exc))
        return 2
    emit_success({
        "schema_version": 1,
        "candidate_id": plan.candidate_id,
        "prior_version": plan.prior_version,
        "platform": plan.platform,
        "live_root": str(plan.live_root),
        "candidate_root": str(plan.candidate_root),
        "preserve_root": str(plan.preserve_root),
        "owned_targets": list(plan.owned_targets),
        "protected_paths": [str(path) for path in plan.protected_paths],
    })
    return 0


def main(argv: list[str] | None = None) -> int:
    protect_output_streams()
    parser = argparse.ArgumentParser(
        prog="ciliascope-update",
        description="Check for and stage CiliaSCOPE releases.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="Report whether a newer release exists.")
    download_parser = subparsers.add_parser(
        "download",
        help="Download, verify, and stage the latest release for the next launch.",
    )
    download_parser.add_argument(
        "--install-root", default=".",
        help="The install root beside which to stage the verified candidate.",
    )
    plan_parser = subparsers.add_parser(
        "plan",
        help="Validate a staged candidate against a live install and emit the "
        "ordered promotion plan for the launcher to execute.",
    )
    plan_parser.add_argument(
        "--candidate", default=None,
        help="The staged candidate root to validate and promote from "
        "(or CILIASCOPE_PLAN_CANDIDATE).",
    )
    plan_parser.add_argument(
        "--live", default=None,
        help="The existing install root to upgrade in place "
        "(or CILIASCOPE_PLAN_LIVE).",
    )
    plan_parser.add_argument(
        "--preserve-root", default=None,
        help="The data root to keep untouched (or CILIASCOPE_PLAN_PRESERVE; "
        "default: <live>/Workspace).",
    )

    args = parser.parse_args(argv)
    if args.command == "check":
        return _run_check()
    if args.command == "download":
        return _run_download(args.install_root)
    if args.command == "plan":
        return _run_plan(args.candidate, args.live, args.preserve_root)
    raise AssertionError(f"unhandled command: {args.command}")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
