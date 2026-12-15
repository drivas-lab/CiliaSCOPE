"""Import one delivered annotation sample into a finalized package.

Assembling the canonical sample-package write request from a delivery is
pure io (:mod:`ciliascope.io.formats.annotation_import.importer`). Turning the written
package into a train-ready one runs the finalize gate, which lives in this
tier above io. Composing the two (write the package, then finalize it)
therefore sits here rather than in io, the same reason the annotated-data
folder builder does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.finalization.finalized_packages import write_finalization_block
from ciliascope.io.formats.annotation_import.importer import build_sample_package_write_request
from ciliascope.io.package.write_request import write_sample_package_from_request
from ciliascope.io.workspace.working_annotations import working_key_for_source


@dataclass(frozen=True)
class AnnotationImportResult:
    """Outcome of importing one delivered annotation sample.

    ``package`` is the written canonical package, ``slide_id`` the
    derived slide grouping, and ``finalization_block`` the validated
    finalization record the gate returned.
    """

    package: SamplePackage
    slide_id: str
    finalization_block: dict[str, object]


def import_annotation_sample(
    sample_folder: str | Path,
    *,
    package_dir: str | Path,
    plugin_version: str | None = None,
) -> AnnotationImportResult:
    """Import one delivered annotation sample into a finalized package.

    Writes the canonical sample package from the assembled request, then
    runs the finalize gate so the result is train-ready. Raises if the
    package does not clear the gate (a non-extractable cilium centerline,
    or an incomplete annotation status).
    """

    request = build_sample_package_write_request(
        sample_folder,
        package_dir=package_dir,
        plugin_version=plugin_version,
    )
    package = write_sample_package_from_request(request)

    block = write_finalization_block(
        package_dir,
        finalized_by=request.annotator,
        source_fingerprint=request.source_fingerprint,
        working_key=working_key_for_source(request.source_fingerprint),
    )
    return AnnotationImportResult(
        package=package,
        slide_id=request.slide_id,
        finalization_block=block,
    )


__all__ = [
    "AnnotationImportResult",
    "import_annotation_sample",
]
