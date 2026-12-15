"""The single decision surface for a standalone annotator upgrade.

The double-click launcher cannot itself judge whether a downloaded candidate is
a real, matching, uncorrupted release that is safe to install over the current
one, and it must not carry that judgement in native shell: the same checks would
live once in the Windows launcher, once in the macOS launcher, and once here.
:func:`plan_promotion` is that judgement, computed once. It runs every gate
against the still-intact live install *before any mutation*, and returns the
exact, ordered set of files the launcher must move. The launcher becomes a dumb
executor of the returned plan; the file swap stays native only because no
interpreter is running while the environment is torn down and rebuilt.

Every gate here is fail-closed: any unreadable marker, identity mismatch,
corrupt candidate byte, protected-path overlap, or unfinished prior transaction
raises :class:`InstallUpgradeError`, which the ``ciliascope-update plan`` entry
point renders as a one-line message and the deterministic rejection exit code.
A rejection changes nothing on disk. The planner makes one change itself, and
only once every gate has passed: it settles a bootstrap-state backup that an
earlier update left behind as its only trace (see
:func:`resolve_prior_update_backups`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ciliascope.distribution.release.bundle_contract import validate_staged_bundle_contract
from ciliascope.distribution.release.bundle_provenance import verify_bundle_provenance
from ciliascope.distribution.update.integrity import IntegrityError, verify_bundle_hashes
from ciliascope.distribution.update.install_upgrade import (
    BOOTSTRAP_STATE_FILENAME,
    InstallUpgradeError,
    _platform_metadata,
    plan_install_upgrade,
)

# The owned target at ordinal 1 is the Pixi environment. It is never copied from
# the candidate (the launcher rebuilds it with ``pixi install`` from the
# promoted manifest), so it is backed up to ``ciliascope.bak`` rather than to a
# numbered slot, and the numbered runtime backups run from ordinal 2 upward. The
# prior bootstrap-state file takes the slot one past the last owned target.
_ENVIRONMENT_ORDINAL = 1
_ENVIRONMENT_TARGET = ".pixi/envs/ciliascope"
_ENVIRONMENT_BACKUP = ".pixi/envs/ciliascope.bak"
# Every numbered backup an update writes in the install folder carries this
# prefix, whatever ownership table the release that wrote it had.
_BACKUP_PREFIX = ".__ciliascope_old_"
# Releases up to 0.5.4 owned thirteen targets and backed the bootstrap-state
# file up to slot 14. From the release that added the model folder on, slot 14
# backs up that folder, so a regular file there was left by one of those
# earlier releases' updates and is their state backup.
_PRIOR_RELEASE_STATE_BACKUP_ORDINAL = 14


def _runtime_backup_name(ordinal: int) -> str:
    return f"{_BACKUP_PREFIX}{ordinal}"


def _is_regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def resolve_prior_update_backups(
    live_root: Path, *, owned_target_count: int
) -> Literal["restored", "discarded"] | None:
    """Refuse an install an earlier update left unrestored, or settle its state record.

    An update moves each owned target aside to a numbered backup (the
    environment to ``ciliascope.bak``, the others to slots
    ``2..owned_target_count``) and the install's bootstrap-state file to the
    slot after them; a rollback moves them all back. Any environment or runtime
    backup still present means an earlier update did not put the install back
    together, so nothing here may build on it: the install is refused. A
    backup is recognised by its name prefix, not only by the slots this
    release's ownership table numbers, so a leftover from a release with a
    longer table is refused too.

    The bootstrap-state backup is the exception when it is the only leftover.
    The state file records which candidate an update is installing and the
    version it replaces; each update writes a fresh one after taking the
    backup, verification reads only that fresh one, and a completed update
    deletes both. Outside an update nothing reads it. A lone state backup
    therefore means the earlier update restored the environment and every
    owned target, and only the return of this record did not happen (its
    single move failed, or the update stopped right after taking it). Refusing
    it would refuse every later update for a file that changes nothing the
    install runs, so it is settled instead:

    * no state file in the install: the backup is moved back to the state
      file's name, the move the earlier update's rollback would have made, so
      the install is exactly as it was before that update began (returns
      ``"restored"``);
    * a state file present: taking the backup moved the state file away, so
      the one present now was written afterwards and is the more recent record
      of the two; the backup is deleted (returns ``"discarded"``).

    Either way the update that follows backs up and clears the state file like
    any other. A state backup or state file that is not a regular file is
    refused untouched. Returns ``None`` when no backup is present.

    Releases up to 0.5.4 kept the state backup in slot 14, which in a table of
    fourteen or more targets backs up the model folder and so only ever holds
    a folder. A regular file there is such a release's state backup and is
    settled by the same rule when it is the only leftover; a folder there is a
    model-folder backup and is refused like any other runtime backup.
    """
    live = Path(live_root)
    if (live / _ENVIRONMENT_BACKUP).exists() or (live / _ENVIRONMENT_BACKUP).is_symlink():
        raise InstallUpgradeError(
            "an unfinished CiliaSCOPE environment backup exists; refusing to overwrite it"
        )
    state_backup_names = {_runtime_backup_name(owned_target_count + 1)}
    prior_release_state_backup = _runtime_backup_name(_PRIOR_RELEASE_STATE_BACKUP_ORDINAL)
    if (
        owned_target_count >= _PRIOR_RELEASE_STATE_BACKUP_ORDINAL
        and _is_regular_file(live / prior_release_state_backup)
    ):
        state_backup_names.add(prior_release_state_backup)
    for ordinal in range(_ENVIRONMENT_ORDINAL + 1, owned_target_count + 1):
        backup = live / _runtime_backup_name(ordinal)
        if backup.name in state_backup_names:
            continue
        if backup.exists() or backup.is_symlink():
            raise InstallUpgradeError(
                f"an unfinished runtime backup exists ({backup.name}); "
                "refusing to overwrite it"
            )
    leftovers = sorted(
        entry.name for entry in live.iterdir() if entry.name.startswith(_BACKUP_PREFIX)
    )
    others = [name for name in leftovers if name not in state_backup_names]
    if others:
        raise InstallUpgradeError(
            f"an unfinished backup from an earlier update exists ({', '.join(others)}); "
            "refusing to modify this install"
        )
    if not leftovers:
        return None
    if len(leftovers) > 1:
        raise InstallUpgradeError(
            "more than one bootstrap-state backup exists "
            f"({', '.join(leftovers)}); refusing to modify this install"
        )
    state_backup_name = leftovers[0]
    state_backup = live / state_backup_name
    if not _is_regular_file(state_backup):
        raise InstallUpgradeError(
            f"the bootstrap-state backup ({state_backup_name}) is not a file; "
            "refusing to modify this install"
        )
    state_file = live / BOOTSTRAP_STATE_FILENAME
    if not (state_file.exists() or state_file.is_symlink()):
        state_backup.rename(state_file)
        return "restored"
    if not _is_regular_file(state_file):
        raise InstallUpgradeError(
            f"the bootstrap-state path ({BOOTSTRAP_STATE_FILENAME}) is not a file; "
            "refusing to modify this install"
        )
    state_backup.unlink()
    return "discarded"


@dataclass(frozen=True)
class PromotionPlan:
    """The verified, ordered instructions the launcher executes verbatim."""

    live_root: Path
    candidate_root: Path
    platform: str
    prior_version: str
    candidate_id: str
    preserve_root: Path
    owned_targets: tuple[str, ...]
    protected_paths: tuple[Path, ...]

    @property
    def state_backup_ordinal(self) -> int:
        """The numbered backup slot for the prior bootstrap-state file."""
        return len(self.owned_targets) + 1


def plan_promotion(
    *,
    candidate_root: Path,
    live_root: Path,
    preserve_root: Path | None = None,
) -> PromotionPlan:
    """Validate a candidate against a live install and return the move plan.

    Runs, in order, on the untouched live install:

    1. candidate integrity: ``SHA256SUMS`` hashes, the staged bundle contract
       (manifest / lock / wheel roles), and provenance against candidate bytes;
    2. candidate identity: the provenance ``candidate_id`` equals the candidate
       directory name, so a renamed or swapped candidate is rejected;
    3. install compatibility: markers, Pixi project identity, supported
       release, matching platform, and the owned/protected ownership tables, via
       :func:`plan_install_upgrade`;
    4. transaction preconditions: every owned file the launcher must copy
       exists in the candidate, and no environment or runtime backup from an
       earlier update is present (:func:`resolve_prior_update_backups`). A
       bootstrap-state backup that is the only leftover is settled there, the
       one change this function makes, after every other gate has passed.

    Any failure raises :class:`InstallUpgradeError` with the install
    unchanged. On success the returned
    :class:`PromotionPlan` carries the ordered owned targets and the resolved
    preserve root the launcher moves.
    """
    candidate = candidate_root.resolve(strict=True)
    live = live_root.resolve(strict=True)

    # 1. Candidate integrity, re-checked at promote time because the staged
    #    candidate on disk may have changed since it was downloaded and verified.
    try:
        verify_bundle_hashes(candidate)
        validate_staged_bundle_contract(candidate)
        provenance = verify_bundle_provenance(candidate)
    except (IntegrityError, ValueError) as exc:
        raise InstallUpgradeError(f"candidate failed integrity checks: {exc}") from exc

    # 2. Candidate identity: the directory name is the transaction's candidate
    #    id, and it must match the provenance the bytes were signed with.
    if provenance.candidate_id != candidate.name:
        raise InstallUpgradeError(
            "candidate directory and provenance identities do not match: "
            f"{candidate.name} vs {provenance.candidate_id}"
        )

    # The live platform marker is the authority for which platform this upgrade
    # targets; plan_install_upgrade then confirms the candidate marker agrees.
    _live_version, platform = _platform_metadata(live / "PLATFORM.txt")

    resolved_preserve = (
        Path(preserve_root) if preserve_root is not None else live / "Workspace"
    ).resolve(strict=False)

    # 3. Install compatibility, ownership, and protected-path overlap.
    install = plan_install_upgrade(
        live,
        candidate_root=candidate,
        platform=platform,
        preserve_roots=(resolved_preserve,),
        candidate_roots=(candidate,),
    )
    owned_names = tuple(target.relative_to(live).as_posix() for target in install.owned_targets)
    if not owned_names or owned_names[0] != _ENVIRONMENT_TARGET:
        raise InstallUpgradeError(
            "ownership table must lead with the Pixi environment "
            f"{_ENVIRONMENT_TARGET!r}"
        )

    # 4. Transaction preconditions: every owned file the launcher copies from
    #    the candidate is present (ordinal 1, the environment, is rebuilt, not
    #    copied), and no earlier update left the install unrestored. The
    #    backup check runs last because it may settle a lone bootstrap-state
    #    backup, which must happen only for a candidate that passed every gate.
    environment = live / _ENVIRONMENT_TARGET
    if (environment.exists() or environment.is_symlink()) and not environment.is_dir():
        raise InstallUpgradeError(
            "the CiliaSCOPE environment path is not a directory; refusing to modify it"
        )
    for name in owned_names[1:]:
        if not (candidate / name).exists():
            raise InstallUpgradeError(f"candidate owned target is missing: {name}")
    resolve_prior_update_backups(live, owned_target_count=len(owned_names))

    return PromotionPlan(
        live_root=live,
        candidate_root=candidate,
        platform=platform,
        prior_version=install.version,
        candidate_id=provenance.candidate_id,
        preserve_root=resolved_preserve,
        owned_targets=owned_names,
        protected_paths=install.protected_paths,
    )
