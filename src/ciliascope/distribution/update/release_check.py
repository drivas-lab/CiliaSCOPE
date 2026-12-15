"""Check the public GitHub release without credentials or a local Git client."""
from __future__ import annotations

import re
from dataclasses import dataclass
from http.client import HTTPException
from urllib import request
from urllib.error import HTTPError

from packaging.version import InvalidVersion, Version

from ciliascope.errors import InputRefusal


class UpdateError(RuntimeError):
    """Base for update failures."""


class UpdateRefused(UpdateError, InputRefusal):
    """An update that cannot go ahead, said in a sentence for the person.

    Shown as it is wherever a failure is reported. A failure whose text
    carries digests or tool output (a bundle that fails verification) stays
    an :class:`UpdateError`, kept as the cause of the refusal shown, and is
    written to the log: in the plugin, the session log Settings opens.
    """


class UpdateServerUnreachable(UpdateRefused):
    pass


class ReleaseNotFound(UpdateRefused):
    pass


UNREACHABLE_HELP = (
    "Could not reach the CiliaSCOPE release source. "
    "Check the internet connection and try again."
)


def release_url(repo: str, tag: str | None = None) -> str:
    """Limit release requests to one GitHub repository and a plain version tag."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-][A-Za-z0-9_.-]*", repo):
        raise ReleaseNotFound("Specify the release repository as owner/name.")
    base = f"https://github.com/{repo}/releases"
    if tag is None:
        return base
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ReleaseNotFound("The release tag must be a version such as v1.0.0.")
    return f"{base}/download/{tag}"


def latest_release_tag(repo: str) -> str:
    """Resolve GitHub's latest-release redirect without reading the HTML page."""
    base = release_url(repo)
    try:
        with request.urlopen(request.Request(f"{base}/latest"), timeout=20) as response:
            url = response.url
    except HTTPError as exc:
        if exc.code == 404:
            raise ReleaseNotFound(f"No published release on {repo}.") from exc
        raise UpdateServerUnreachable(UNREACHABLE_HELP) from exc
    except (OSError, HTTPException) as exc:
        raise UpdateServerUnreachable(UNREACHABLE_HELP) from exc
    prefix = f"{base}/tag/"
    if not url.lower().startswith(prefix.lower()):
        raise ReleaseNotFound(f"No published release on {repo}.")
    tag = url[len(prefix):]
    release_url(repo, tag)
    return tag


@dataclass(frozen=True)
class UpdateStatus:
    current: str
    latest: str
    available: bool


def compute_update_status(*, installed: str, latest_tag: str) -> UpdateStatus:
    # A dev/local checkout (a PEP 440 local version such as 0.2.1.dev3+gabc, or
    # the 0.0.0 unreleased fallback) is not a released annotator install and
    # must never be nagged to "update" to a tagged release.
    latest = latest_tag.lstrip("v")
    # A non-PEP-440 tag (or a malformed installed version) would otherwise raise
    # packaging's InvalidVersion (not an UpdateError) straight into the update
    # worker thread, bypassing the actionable-message-only contract this module
    # promises its callers.
    try:
        v_installed = Version(installed)
        v_latest = Version(latest)
    except InvalidVersion as exc:
        raise ReleaseNotFound(
            f"Could not compare versions ({exc}). The installed version "
            f"({installed!r}) or the latest release tag ({latest_tag!r}) is not "
            "a standard version string."
        ) from exc
    is_dev = (
        v_installed.dev is not None
        or v_installed.local is not None
        or v_installed.base_version == "0.0.0"
    )
    available = (not is_dev) and v_latest > v_installed
    return UpdateStatus(current=installed, latest=latest, available=available)


__all__ = ["UpdateError", "UpdateRefused", "UpdateServerUnreachable",
           "ReleaseNotFound", "latest_release_tag", "release_url",
           "UpdateStatus", "compute_update_status", "UNREACHABLE_HELP"]
