"""Download, verify, and stage a release bundle.

The download uses the exact version and platform in the published asset name.
Later steps extract the zip with zip-slip guards, gate it on hashes and provenance,
and place it beside the running runtime for the native launcher to promote.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from http.client import HTTPException
from urllib import request
from urllib.error import HTTPError
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import yaml

from ciliascope.errors import os_error_in_words
from ciliascope.hashing import sha256_of_file
from ciliascope.io.atomic import atomic_write_text
from ciliascope.distribution import dist_repo
from ciliascope.distribution.update.integrity import verify_bundle_hashes
from ciliascope.distribution.update.platform import bundle_asset_glob
from ciliascope.distribution.update.release_check import (
    UNREACHABLE_HELP,
    ReleaseNotFound,
    UpdateError,
    UpdateRefused,
    UpdateServerUnreachable,
    latest_release_tag,
    release_url,
)
from ciliascope.distribution.release.wheel_identity import read_wheel_identity
from ciliascope.io.yaml_files import parse_yaml


class UnsafeBundle(UpdateError):
    pass


_PENDING_MARKER = ".ciliascope-pending-update"
_STAGE_TMP = ".ciliascope-stage-tmp"
_CANDIDATE_DIR = ".ciliascope-update-candidates"
_DRIVE_LETTER = re.compile(r"^[A-Za-z]:")
_ALREADY_PENDING = (
    "An update is already downloaded and is installed when CiliaSCOPE next starts, "
    "so this one was not installed and the version you have is unchanged until then."
)


def download_bundle(repo: str, tag: str, asset_glob: str, dest: Path | str) -> Path:
    """Stream the selected release asset to the temporary download directory."""
    base = release_url(repo, tag)
    if not re.fullmatch(r"[A-Za-z0-9_-]+-\*-[A-Za-z0-9_-]+\.zip", asset_glob):
        raise ReleaseNotFound("No bundle is available for the requested platform.")
    name = asset_glob.replace("*", tag)
    target = Path(dest) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = request.urlopen(request.Request(f"{base}/{name}"), timeout=60)
    except HTTPError as exc:
        if exc.code == 404:
            raise ReleaseNotFound(f"Release {tag} has no bundle named {name}.") from exc
        raise UpdateServerUnreachable(UNREACHABLE_HELP) from exc
    except (OSError, HTTPException) as exc:
        raise UpdateServerUnreachable(UNREACHABLE_HELP) from exc
    with response, target.open("xb") as output:
        while True:
            try:
                block = response.read(1024 * 1024)
            except (OSError, HTTPException) as exc:
                raise UpdateServerUnreachable(UNREACHABLE_HELP) from exc
            if not block:
                break
            output.write(block)
    return target


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract every member of ``zf`` into ``dest`` rejecting unsafe entries.

    ``extractall`` is deliberately avoided: each entry is screened for an
    absolute path, a Windows drive letter, a parent-directory escape, or a
    symlink before any bytes are written, so a malicious or corrupt zip cannot
    place a file outside ``dest`` or plant a link.
    """
    dest_abs = dest.resolve()
    for zi in zf.infolist():
        name = zi.filename
        if not name or (name.endswith("/") and not zi.is_dir()):
            raise UnsafeBundle(f"Bundle entry has an empty or malformed name: {name!r}.")
        if name.startswith("/") or name.startswith("\\") or _DRIVE_LETTER.match(name):
            raise UnsafeBundle(f"Bundle entry has an unsafe path: {name!r}.")
        mode = (zi.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise UnsafeBundle(f"Bundle entry is a symlink, which is not allowed: {name!r}.")
        target = dest_abs / name
        normalized = os.path.normpath(target)
        if os.path.commonpath((dest_abs, Path(normalized))) != str(dest_abs):
            raise UnsafeBundle(f"Bundle entry escapes the extract directory: {name!r}.")
        if zi.is_dir():
            Path(normalized).mkdir(parents=True, exist_ok=True)
            continue
        Path(normalized).parent.mkdir(parents=True, exist_ok=True)
        with zf.open(zi) as src, open(normalized, "wb") as dst:
            shutil.copyfileobj(src, dst)


def _find_bundle_root(extract_dir: Path) -> Path:
    """Locate the directory holding ``pixi.lock`` and ``wheels/``.

    The real release zip nests its contents under a single
    ``ciliascope-<tag>-<rev>/`` directory; a flat zip keeps them at the top.
    Both are accepted; anything else is an unusable bundle.
    """
    if (extract_dir / "pixi.lock").is_file():
        return extract_dir
    subdirs = [p for p in extract_dir.iterdir() if p.is_dir()]
    if len(subdirs) == 1 and (subdirs[0] / "pixi.lock").is_file():
        return subdirs[0]
    raise UpdateError(
        "Bundle does not contain a pixi.lock at its root or a single bundle "
        "directory; it is not a valid CiliaSCOPE release."
    )


def _candidate_id(value: object) -> str:
    if not isinstance(value, str):
        raise UnsafeBundle("Bundle provenance is missing its candidate identity.")
    candidate_id = value
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,127}", candidate_id):
        raise UnsafeBundle("Bundle provenance contains an unsafe candidate identity.")
    return candidate_id


def _candidate_tree_sha256s(root: Path) -> dict[str, str]:
    """Inventory candidate bytes so a rollback retry can reuse only an exact match."""

    inventory: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        inventory[path.relative_to(root).as_posix()] = sha256_of_file(path)
    return inventory


def _make_command_launcher_executable(root: Path) -> None:
    launcher = root / "Start CiliaSCOPE.command"
    if launcher.is_file():
        launcher.chmod(
            launcher.stat().st_mode
            | stat.S_IXUSR
            | stat.S_IXGRP
            | stat.S_IXOTH
        )


def _write_pending_marker(path: Path, payload: dict[str, str]) -> None:
    text = yaml.safe_dump(payload, sort_keys=False)
    atomic_write_text(path, text, encoding="utf-8")


# The schema-sensitive verification of a downloaded bundle runs the bundle's OWN
# code, not the installed app's. The installed verifier hard-codes the provenance
# schema at several layers (dataclass fields, exact attestation equality, the
# provenance-kind set), so a bundle whose provenance schema is newer than the
# running app's would fail to parse and no auto-update could ever cross that
# boundary. The application wheel is pure Python (py3-none-any), so it is
# importable directly from the wheel file; a subprocess with the wheel on
# PYTHONPATH runs validate_staged_bundle_contract and verify_bundle_provenance
# from the downloaded code against the downloaded artifacts. The byte-level
# integrity gate (verify_bundle_hashes) runs first with the installed code,
# because its SHA256SUMS format is stable and it must attest the wheel bytes
# before this process imports and runs code from that wheel.
_VERIFY_SCRIPT = """\
import sys

import yaml

try:
    from ciliascope.distribution.release.bundle_contract import validate_staged_bundle_contract
    from ciliascope.distribution.release.bundle_provenance import verify_bundle_provenance

    root = sys.argv[1]
    validate_staged_bundle_contract(root)
    provenance = verify_bundle_provenance(root)
    applications = [a for a in provenance.artifacts if a.role == "application"]
    if len(applications) != 1:
        raise ValueError(
            "verified bundle provenance must contain exactly one application artifact"
        )
    sys.stdout.write(
        yaml.safe_dump(
            {
                "candidate_id": provenance.candidate_id,
                "application_version": applications[0].version,
            }
        )
    )
except BaseException as exc:  # noqa: BLE001
    sys.stderr.write(f"{type(exc).__name__}: {exc}")
    raise SystemExit(1)
"""


def _application_wheel(root: Path) -> Path:
    """Return the wheel whose distribution is the ``ciliascope`` application.

    Identity comes from each wheel's own METADATA distribution name, not its
    filename: the application wheel carries the pure-Python code that performs
    verification, and any other wheel in the bundle declares a different
    distribution, which that code then refuses.
    """

    matches: list[Path] = []
    for wheel in sorted((root / "wheels").glob("*.whl")):
        try:
            identity = read_wheel_identity(wheel)
        except ValueError as err:
            raise UpdateError(f"Bundle contains an unreadable wheel: {err}") from err
        if identity.distribution.lower() == "ciliascope":
            matches.append(wheel)
    if len(matches) != 1:
        raise UpdateError(
            "Bundle must contain exactly one application wheel to verify with "
            "its own code."
        )
    return matches[0]


def _verify_staged_bundle(root: Path) -> SimpleNamespace:
    """Verify a staged bundle with the bundle's own code and return its identity.

    Runs the downloaded application wheel's verifiers in a subprocess and returns
    a namespace carrying ``candidate_id`` and ``application_version``. Raises
    :class:`UpdateError` when verification fails for any reason, including a
    downloaded wheel this interpreter cannot even import (the message points at
    a reinstall, which is the only remedy when a bundle's toolchain has moved
    past what the installed app can bootstrap).
    """

    wheel = _application_wheel(root)
    # Unpack the application wheel so its verifiers run from files on disk,
    # exactly as they do once the wheel is installed. Importing straight from
    # the archive would hand the code a zip member wherever it reads package
    # data by path, and a verifier that cannot find its own data cannot be
    # trusted to judge the bundle.
    with tempfile.TemporaryDirectory(prefix="ciliascope-update-verifier-") as scratch:
        unpacked = Path(scratch) / "application"
        unpacked.mkdir()
        with zipfile.ZipFile(wheel) as archive:
            _safe_extract(archive, unpacked)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(unpacked), env.get("PYTHONPATH", "")) if part
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", _VERIFY_SCRIPT, str(root)],
                capture_output=True,
                text=True,
                timeout=600,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as exc:
            raise UpdateRefused(
                "The downloaded update could not be checked in time, so it was not "
                "installed and the version you have is unchanged."
            ) from exc
    if result.returncode != 0:
        # A child that writes only blank lines to stderr may still have said
        # what it found on stdout.
        output = result.stderr if result.stderr.strip() else result.stdout
        raise UpdateError(
            f"Downloaded annotator bundle failed verification: {_what_the_check_found(output)}."
        )
    payload = (
        parse_yaml(result.stdout, source="annotator bundle verification output")
        if result.stdout.strip()
        else None
    )
    if not isinstance(payload, dict):
        raise UpdateError(
            "Downloaded annotator bundle verification produced no identity."
        )
    return SimpleNamespace(
        candidate_id=payload.get("candidate_id"),
        application_version=payload.get("application_version"),
    )


def stage_bundle(zip_path: Path | str, *, install_root: Path | str, version: str) -> None:
    """Verify a bundle and stage it without mutating the running runtime.

    Extraction and every verification step finish in owned scratch space first.
    The verified directory is then renamed beneath ``.ciliascope-update-candidates``
    and an atomic YAML marker identifies that exact install-root-relative path.
    Live inputs and ``.pixi`` remain untouched for the native launch transaction.
    """
    zip_path = Path(zip_path)
    install_root = Path(install_root)
    marker = install_root / _PENDING_MARKER
    # Checked before the bundle is unpacked and verified, which can take
    # minutes, so a person asking for a second update is answered at once.
    if marker.exists():
        raise UpdateRefused(_ALREADY_PENDING)
    install_root.mkdir(parents=True, exist_ok=True)
    tmp = install_root / _STAGE_TMP
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        try:
            with zipfile.ZipFile(zip_path) as zf:
                _safe_extract(zf, tmp)

            root = _find_bundle_root(tmp)
            wheels = root / "wheels"
            wheel_files = list(wheels.glob("*.whl")) if wheels.is_dir() else []
            if not (root / "pixi.lock").is_file() or not wheel_files:
                raise UpdateError("Bundle is missing pixi.lock or has no wheels.")
            verify_bundle_hashes(root)
            verified = _verify_staged_bundle(root)
        except UpdateError:
            raise
        except (
            zipfile.BadZipFile,
            yaml.YAMLError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            UnicodeError,
        ) as exc:
            raise UpdateError(
                f"Downloaded annotator bundle failed verification: {_what_the_check_found(str(exc))}."
            ) from exc
        if verified.application_version != version:
            raise UpdateRefused(
                f"The downloaded update holds version {verified.application_version} of "
                f"CiliaSCOPE and not version {version}, which the release names, so it "
                "was not installed and the version you have is unchanged."
            )
        _make_command_launcher_executable(root)
        candidate_id = _candidate_id(verified.candidate_id)
        candidate_relative = PurePosixPath(_CANDIDATE_DIR, candidate_id)
        candidate_root = install_root.joinpath(*candidate_relative.parts)
        # The marker is looked for again: another update may have been set
        # aside while this one was being verified.
        if marker.exists():
            raise UpdateRefused(_ALREADY_PENDING)
        if candidate_root.exists():
            try:
                verify_bundle_hashes(candidate_root)
                retained = _verify_staged_bundle(candidate_root)
            except (
                UpdateError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                UnicodeError,
                yaml.YAMLError,
            ) as exc:
                # What the check of the earlier candidate found is kept as an
                # UpdateError cause, which every surface reports beside the
                # refusal (the plugin in its log, the command line after it).
                found = (
                    exc
                    if isinstance(exc, UpdateError)
                    else UpdateError(
                        "The update already set aside failed verification: "
                        f"{_what_the_check_found(str(exc))}."
                    )
                )
                if found is not exc:
                    found.__cause__ = exc
                raise UpdateRefused(_candidate_in_the_way(candidate_root)) from found
            if (
                retained.candidate_id != candidate_id
                or retained.application_version != version
                or _candidate_tree_sha256s(candidate_root)
                != _candidate_tree_sha256s(root)
            ):
                raise UpdateRefused(_candidate_in_the_way(candidate_root)) from UpdateError(
                    f"Candidate destination already exists with different bytes: "
                    f"{candidate_relative.as_posix()}"
                )
            _make_command_launcher_executable(candidate_root)
            _write_pending_marker(
                marker,
                {
                    "candidate_id": candidate_id,
                    "candidate_path": candidate_relative.as_posix(),
                    "version": version,
                },
            )
            return

        candidates_root = install_root / _CANDIDATE_DIR
        created_candidates_root = not candidates_root.exists()
        candidates_root.mkdir(exist_ok=True)
        try:
            root.rename(candidate_root)
            _write_pending_marker(
                marker,
                {
                    "candidate_id": candidate_id,
                    "candidate_path": candidate_relative.as_posix(),
                    "version": version,
                },
            )
        except Exception:
            if candidate_root.exists():
                shutil.rmtree(candidate_root)
            if (
                created_candidates_root
                and candidates_root.is_dir()
                and not any(candidates_root.iterdir())
            ):
                candidates_root.rmdir()
            raise
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def _candidate_in_the_way(candidate_root: Path) -> str:
    """What a person is told when an earlier copy of this update holds its folder.

    A copy set aside before (one kept after an install was rolled back, or
    one cut short) is in the folder this update would be set aside in, and
    it does not pass the check or is not the same as the one just
    downloaded, so neither is used.
    """

    return (
        f"The folder {candidate_root} holds an earlier copy of this update that is "
        "not the same as the one just downloaded, so this one was not installed and "
        "the version you have is unchanged; remove that folder and update again."
    )


def _what_the_check_found(output: str) -> str:
    """The finding of a failed bundle check, as its last line says it, without an exception name.

    The verifier reports its failure on its last line of output, as
    ``ValueError: candidate id is malformed``; the finding is the text
    after the exception's name, without a trailing full stop.
    """

    lines = [line.strip() for line in (output or "").splitlines() if line.strip()]
    if not lines:
        return "it gave no reason"
    finding = re.sub(r"^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Refusal): ", "", lines[-1])
    return finding.rstrip(".") or "it gave no reason"


def fetch_and_stage_update(install_root: Path | str, *, repo: str | None = None) -> str:
    """Resolve the latest release, download its platform bundle, and stage it.

    The single orchestration entry both the ``ciliascope-update`` CLI and the
    napari Settings control call, so neither re-sequences the steps. Returns the
    staged version. Raises an :class:`UpdateError` subclass on any failure,
    leaving the install untouched (the stage step is the only one that writes to
    ``install_root``, and it aborts before swapping on a bad bundle).
    """
    repo = repo or dist_repo()
    tag = latest_release_tag(repo)
    asset_glob = bundle_asset_glob()
    version = tag.lstrip("v")
    with tempfile.TemporaryDirectory(prefix="ciliascope-update-") as tmp:
        zip_path = download_bundle(repo, tag, asset_glob, tmp)
        try:
            stage_bundle(zip_path, install_root=install_root, version=version)
        except UpdateRefused:
            raise
        except UpdateError as error:
            # A bundle that fails its integrity or verification check: the
            # person is told what happened and what is left in place; the
            # file names, digests and tool output stay with the cause.
            raise BundleFailedCheck(BUNDLE_NOT_INSTALLED) from error
        except OSError as error:
            # The file system refused unpacking or setting the bundle aside
            # (a full disk, a folder another program holds open).
            raise UpdateRefused(
                "The downloaded update could not be set aside beside the install "
                f"({os_error_in_words(error)}), so it was not installed and the version "
                "you have is unchanged."
            ) from error
    return version


BUNDLE_FAILED_CHECK = (
    "The downloaded update did not pass its check, so it was not installed and the "
    "version you have is unchanged"
)
"""What happened to a downloaded bundle that failed its checks, without where the details are."""

BUNDLE_NOT_INSTALLED = (
    f"{BUNDLE_FAILED_CHECK}; the details are in the session log, which "
    "Reveal session log in Settings opens."
)
"""What a person in the plugin is told when a downloaded bundle fails its checks before it is staged.

The command line, which keeps no session log, says :data:`BUNDLE_FAILED_CHECK`
and then what the check found."""


class BundleFailedCheck(UpdateRefused):
    """A downloaded bundle that failed its integrity or verification check before it was staged.

    Its text is :data:`BUNDLE_NOT_INSTALLED`, for the plugin; the
    :class:`UpdateError` holding what the check found is its cause. A
    surface that keeps no log tells it apart by its class and says
    :data:`BUNDLE_FAILED_CHECK` with the cause instead.
    """


def resolve_install_root(start: Path | str | None = None) -> Path:
    """Locate the annotator install root, the pixi project directory.

    The install root is the directory holding ``pixi.toml`` (alongside
    ``.pixi/`` and the wheels). Walk up from ``start`` (default: the process
    working directory) to find it: the launchers and ``pixi run`` both start the
    app from that directory, but a user who launches napari from a subdirectory
    would otherwise stage an update into the wrong place. Fall back to ``start``
    when no project marker is found rather than guessing, so a non-project
    working directory behaves as before instead of picking an unrelated
    ancestor.
    """
    here = (Path(start) if start is not None else Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pixi.toml").is_file():
            return candidate
    return here


def needs_install(install_root: Path | str) -> bool:
    """True when a staged update is waiting for ``pixi install`` on next launch."""
    return (Path(install_root) / _PENDING_MARKER).is_file()


__all__ = ["BundleFailedCheck", "download_bundle", "stage_bundle", "UnsafeBundle",
           "fetch_and_stage_update", "resolve_install_root",
           "needs_install"]
