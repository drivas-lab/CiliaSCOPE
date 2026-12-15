"""Full finalize gate: io record checks plus the centerline-sanity probe.

The io layer validates every finalization condition that depends only on
the package manifest and payload. The remaining condition, that every
cilium in the primary mask is in a shape from which a single
endpoint-to-endpoint centerline can be extracted, traverses the cilium
mask through the measurement layer, so it lives here, one tier above io
and measurement. The two functions below compose the io record helpers
with that probe to form the gate the export and training paths run.

The gate reads and hashes every payload array and traverses every cilium,
which for a megapixel image takes on the order of a second. Surfaces that
ask the same question of the same packages again and again (the corpus
counts, whether a build may start, whether a selected row may be edited)
ask :func:`finalized_package_verdict` instead. It runs the gate once per
package and answers later questions from that run for as long as no file
in the package has changed. Whether a file changed is decided from the
size and modification time of every file under the package directory, and
from the set of files present: a write to any array chunk or to the
manifest, a file added or a file removed, moves that record, and the gate
runs again on the bytes now there. :func:`validate_finalized_sample_package`
itself always runs the gate; the writers that are about to rely on a verdict
call it directly.

A package already frozen into a corpus snapshot is checked with
:func:`validate_frozen_finalized_sample_package`, which runs every check of
the stored bytes and records but not the centerline-sanity probe, whose
verdict depends on the tracer of the day rather than on the package.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ciliascope.io.calibration.pixel_size_calibration import (
    recorded_pixel_size_outside_accepted_range,
)
from ciliascope.contracts.sample_package import SamplePackage
from ciliascope.io.csv_tables import open_csv_table
from ciliascope.io.package.finalization_records import (
    FinalizedPackagePixelSizeOutOfRange,
    FinalizedPackageValidationError,
    VerifiedSamplePackage,
    _validate_finalized_sample_package_records_with_verified_package,
    load_verified_sample_package_for_finalization,
    write_finalization_block_records,
)
from ciliascope.io.package.file_record import package_file_record
from ciliascope.io.package.image_key import image_key_of, remember_package_image_key
from ciliascope.io.package.reader import load_sample_package
from ciliascope.measurement.mask_centerline_sanity import (
    centerline_sanity_findings_for_payload,
)


def write_finalization_block(
    package_dir: str | Path,
    *,
    finalized_by: str,
    source_fingerprint: str,
    working_key: str,
    finalized_at: str | None = None,
) -> dict[str, object]:
    """Write the finalization block and run the full finalize gate."""

    block, _verified_package = write_finalization_block_with_verified_package(
        package_dir,
        finalized_by=finalized_by,
        source_fingerprint=source_fingerprint,
        working_key=working_key,
        finalized_at=finalized_at,
    )
    return block


def write_finalization_block_with_verified_package(
    package_dir: str | Path,
    *,
    finalized_by: str,
    source_fingerprint: str,
    working_key: str,
    finalized_at: str | None = None,
) -> tuple[dict[str, object], VerifiedSamplePackage]:
    """Write finalization and return the verified package used by the gate."""

    package_dir = Path(package_dir)
    verified_package = load_verified_sample_package_for_finalization(package_dir)
    write_finalization_block_records(
        package_dir,
        finalized_by=finalized_by,
        source_fingerprint=source_fingerprint,
        working_key=working_key,
        finalized_at=finalized_at,
        verified_package=verified_package,
    )
    block = _validate_finalized_sample_package_records_with_verified_package(
        package_dir,
        verified_package=verified_package,
    )
    sanity_findings = centerline_sanity_findings_for_payload(verified_package.payload)
    if sanity_findings:
        joined = "; ".join(finding.message for finding in sanity_findings)
        raise FinalizedPackageValidationError(
            "finalized packages require centerline-extractable cilium masks; "
            f"{joined}"
        )
    if block["package_payload_fingerprint"] != verified_package.package_payload_fingerprint:
        stored_package = load_sample_package(package_dir)
        verified_package = replace(
            verified_package,
            payload=replace(
                verified_package.payload,
                package=replace(
                    verified_package.payload.package,
                    package_schema_version=stored_package.package_schema_version,
                ),
                stored_package=stored_package,
            ),
            package_payload_fingerprint=str(block["package_payload_fingerprint"]),
        )
    return block, verified_package


def validate_finalized_sample_package(
    package_dir: str | Path,
) -> dict[str, object]:
    """Run the full finalization gate on ``package_dir`` and return its finalization
    block.

    Checks manifest, payload hashes, pixel-size range, and cilium centerline
    extraction on the primary mask, ignoring stored ``cilium_polylines``.
    """

    package_dir = Path(package_dir)
    verified = load_verified_sample_package_for_finalization(package_dir)
    return _finalize_gate_checks(package_dir, verified)


def validate_frozen_finalized_sample_package(
    package_dir: str | Path,
) -> dict[str, object]:
    """Verify a frozen-corpus package's manifest, payload hashes, finalization record,
    and pixel size without running the tracer-dependent centerline probe. Returns the
    finalization block. Use ``validate_finalized_sample_package`` for packages being
    finalized.
    """

    package_dir = Path(package_dir)
    verified = load_verified_sample_package_for_finalization(package_dir)
    return _finalization_record_checks(package_dir, verified)


def _finalize_gate_checks(
    package_dir: Path,
    verified: VerifiedSamplePackage,
) -> dict[str, object]:
    """Apply every finalization check to a package already read and verified."""

    block = _finalization_record_checks(package_dir, verified)
    sanity_findings = centerline_sanity_findings_for_payload(verified.payload)
    if sanity_findings:
        joined = "; ".join(finding.message for finding in sanity_findings)
        raise FinalizedPackageValidationError(
            "finalized packages require centerline-extractable cilium masks; "
            f"{joined}"
        )
    return block


def _finalization_record_checks(
    package_dir: Path,
    verified: VerifiedSamplePackage,
) -> dict[str, object]:
    """Apply the finalization checks that read the stored package and nothing else."""

    block = _validate_finalized_sample_package_records_with_verified_package(
        package_dir,
        verified_package=verified,
    )
    # A manifest can record a pixel size outside the accepted range (edited
    # by hand, or written where the writer did not check the range). Every
    # length measured from it would be wrong, so it is not a valid finalized
    # package: an export, a corpus and a training set leave it out as they
    # leave out a damaged one. The command line refuses the same package
    # with pixel_size_unavailable, and the sentence says what the other
    # refusals of it say: open the image, state its pixel size in Load images,
    # save it.
    package = verified.payload.package
    out_of_range = recorded_pixel_size_outside_accepted_range(
        package.pixel_size_um, package.pixel_size_um_source
    )
    if out_of_range is not None:
        raise FinalizedPackagePixelSizeOutOfRange(
            f"{out_of_range}, so nothing can be measured from it; open the image in "
            "the plugin, state its pixel size in Load images, save it and finalize it again."
        )
    return block


@dataclass(frozen=True)
class FinalizedPackageVerdict:
    """What the full finalization gate said of one package directory.

    ``failure`` is ``None`` exactly when the package cleared the gate, and
    ``block`` is then its finalization block. The other fields are set
    whenever the payload could be read and verified, whether or not a later
    check refused it. ``package`` is the package as that verified read
    returned it, after the reader's load-time rules (a split nucleus's parent
    links moved to the nearest piece, for instance); ``recorded_package`` is
    the package exactly as its manifest records it, which is what
    :func:`ciliascope.io.package.reader.load_sample_package` returns.
    ``payload_fingerprint`` is the fingerprint of the arrays as they were
    hashed on that read, the value
    :func:`ciliascope.io.package.reader.current_payload_fingerprint` computes,
    and ``image_key`` the key of its image
    (:mod:`ciliascope.io.package.image_key`) taken on the same read.
    A caller that needs any of them therefore does not read the package a
    second time.
    """

    package_dir: Path
    block: Mapping[str, object] | None
    failure: Exception | None
    package: SamplePackage | None
    payload_fingerprint: str | None
    recorded_package: SamplePackage | None = None
    image_key: str | None = None

    @property
    def finalized(self) -> bool:
        return self.failure is None

    def require_finalized(self) -> dict[str, object]:
        """Return the finalization block, or raise what the gate raised."""

        if self.failure is not None:
            # A kept verdict may be raised many times; each raise starts its
            # traceback afresh rather than growing the one before.
            raise self.failure.with_traceback(None)
        assert self.block is not None
        return dict(self.block)


# How many package verdicts are kept. Each holds a finalization block and a
# package's manifest-level record, never its arrays, so this many is a few
# megabytes; it is bounded so that a long run over many folders does not grow
# without limit.
_VERDICTS_KEPT = 4096
_verdicts: OrderedDict[Path, tuple[tuple, FinalizedPackageVerdict]] = OrderedDict()
_verdicts_lock = threading.Lock()


def finalized_package_verdict(package_dir: str | Path) -> FinalizedPackageVerdict:
    """Return the full finalization gate's ``FinalizedPackageVerdict`` for
    ``package_dir``, reusing a bounded cache while files are unchanged.

    Caches only when ``package_file_record`` stays stable across the check and no
    ``OSError`` occurs, and also records ``image_key`` on success.
    """

    path = Path(package_dir)
    key = path.resolve()
    before = package_file_record(path)
    if before is not None:
        with _verdicts_lock:
            kept = _verdicts.get(key)
            if kept is not None and kept[0] == before:
                _verdicts.move_to_end(key)
                return kept[1]
    verdict = _run_finalize_gate(path)
    if (
        before is not None
        and not _failed_on_the_file_system(verdict.failure)
        and package_file_record(path) == before
    ):
        with _verdicts_lock:
            _verdicts[key] = (before, verdict)
            _verdicts.move_to_end(key)
            while len(_verdicts) > _VERDICTS_KEPT:
                _verdicts.popitem(last=False)
        if verdict.image_key is not None:
            # The key was taken on this verified read of these very files, so
            # a later question about the package's image is answered from it.
            remember_package_image_key(key, before, verdict.image_key)
    return verdict


def kept_finalized_package_verdict(package_dir: str | Path) -> FinalizedPackageVerdict | None:
    """Return the verdict kept for ``package_dir`` if its files are unchanged, else ``None``.

    Never runs the gate. For a caller that can use the gate's read when one
    exists and would otherwise read less than the gate does.
    """

    path = Path(package_dir)
    record = package_file_record(path)
    if record is None:
        return None
    with _verdicts_lock:
        kept = _verdicts.get(path.resolve())
    if kept is None or kept[0] != record:
        return None
    return kept[1]


def _run_finalize_gate(package_dir: Path) -> FinalizedPackageVerdict:
    try:
        verified = load_verified_sample_package_for_finalization(package_dir)
        # A package whose image has no key (a value that is not finite, say)
        # cannot be told apart from another, so it fails the gate here.
        image_key = image_key_of(verified.payload.image)
    except Exception as error:
        return FinalizedPackageVerdict(
            package_dir=package_dir,
            block=None,
            failure=error,
            package=None,
            payload_fingerprint=None,
        )
    package = verified.payload.package
    # The fingerprint of the arrays as recorded. The verified read has just
    # hashed every array and found each equal to its recorded hash, so this is
    # also the fingerprint of the arrays as they are on disk.
    as_recorded = verified.payload.stored_package or package
    try:
        block = _finalize_gate_checks(package_dir, verified)
    except Exception as error:
        return FinalizedPackageVerdict(
            package_dir=package_dir,
            block=None,
            failure=error,
            package=package,
            payload_fingerprint=as_recorded.payload_fingerprint,
            recorded_package=as_recorded,
            image_key=image_key,
        )
    return FinalizedPackageVerdict(
        package_dir=package_dir,
        block=block,
        failure=None,
        package=package,
        payload_fingerprint=as_recorded.payload_fingerprint,
        recorded_package=as_recorded,
        image_key=image_key,
    )


def _failed_on_the_file_system(error: BaseException | None) -> bool:
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, OSError):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


def export_finalized_sample_csv(
    workspace_root: str | Path,
    package_dirs: Sequence[Path],
) -> tuple[str, ...]:
    """Write a finalized-package summary CSV under ``workspace_root/exports``.

    Only packages that clear the finalize gate are included; the returned tuple
    names the sample ids written. An empty selection of finalized packages
    writes no file and returns an empty tuple. The CSV carries the sample id,
    package location, slide id, and condition for each finalized package.
    """

    workspace_root = Path(workspace_root)
    finalized_packages = [
        load_sample_package(Path(path) / "sample.yaml")
        for path in package_dirs
        if package_is_finalized(path)
    ]
    if not finalized_packages:
        return ()
    export_dir = workspace_root / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_path = export_dir / "finalized_sample_packages.csv"
    with open_csv_table(export_path, ("sample_id", "package_dir", "slide_id", "condition")) as writer:
        for package in finalized_packages:
            writer.writerow(
                {
                    "sample_id": package.sample_id,
                    "package_dir": str(package.root_dir),
                    "slide_id": package.slide_id,
                    "condition": package.condition or "",
                }
            )
    return tuple(package.sample_id for package in finalized_packages)


def package_is_finalized(package_dir: str | Path) -> bool:
    """Return whether ``package_dir`` holds a sample package that passes finalization validation.

    Answered by :func:`finalized_package_verdict`, so asking again about a
    package whose files have not changed does not read it again.
    """

    return finalized_package_verdict(package_dir).finalized
