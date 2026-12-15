"""Corpus readiness counts derived from a session's registered packages.

The training header badge summarizes how far the registered corpus has moved
toward being trainable: how many packages are registered, how many are complete
(every annotation layer complete or not applicable), and how many are finalized. These counts
read the shared session, so they live here as plain functions the badge providers
call from whichever surface hosts the badge.
"""

from __future__ import annotations

from pathlib import Path

from ciliascope.contracts.sample_package import SampleAnnotationStatus
from ciliascope.finalization.finalized_packages import finalized_package_verdict
from ciliascope.io.package.reader import load_sample_package
from ciliascope_napari.shared.debug import session_log

_LAYER_STATUS_COMPLETE = {"complete", "not_applicable"}


def count_registered_packages(session) -> int:
    return len(session.sample_package_dirs)


def count_complete_packages(session) -> int:
    """How many registered packages have every annotation layer complete.

    The layer states are taken from the package the finalization gate read
    (the same read :func:`count_finalized_packages` reuses), so a refresh
    reads nothing from a package whose files have not changed. A package the
    gate could not read at all is read from its manifest here, and skipped
    when that fails too.
    """

    count = 0
    for package_dir in session.sample_package_dirs:
        try:
            package = finalized_package_verdict(
                package_dir
            ).recorded_package or load_sample_package(Path(package_dir) / "sample.yaml")
        except (OSError, ValueError, RuntimeError) as exc:
            session_log.get_session_logger().warning(
                "Skipping unreadable package %s in complete count: %s",
                package_dir,
                exc,
            )
            continue
        if annotation_status_is_complete(package.annotation_status):
            count += 1
    return count


def count_finalized_packages(session) -> int:
    """How many registered packages clear the full finalization gate as they are now.

    The badge asks this on every registration and every change to the
    packages. The gate's verdict on a package is reused while none of the
    package's files has changed, so a refresh reads no package that was
    already judged, and judges again any package that was written to.
    """

    count = 0
    for package_dir in session.sample_package_dirs:
        verdict = finalized_package_verdict(package_dir)
        if verdict.failure is not None:
            session_log.get_session_logger().warning(
                "Skipping unvalidatable package %s in finalized count: %s",
                package_dir,
                verdict.failure,
            )
            continue
        count += 1
    return count


def annotation_status_is_complete(
    status: SampleAnnotationStatus | None,
) -> bool:
    """A sample is complete when every annotation layer is complete or not applicable.

    A layer is ``complete`` when every object in it has an answer, whether a
    person or a model gave it; a layer in ``not_applicable`` state is explicitly excluded for the sample (e.g., no
    basal bodies in a single-channel acquisition). A layer in ``incomplete``
    state is in progress and does not count.
    """

    if status is None:
        return False
    return all(
        getattr(status, field) in _LAYER_STATUS_COMPLETE
        for field in (
            "cilium_mask",
            "nucleus_mask",
            "parent_nucleus_links",
            "basal_bodies",
        )
    )
