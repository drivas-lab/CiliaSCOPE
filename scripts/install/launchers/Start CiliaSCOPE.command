#!/usr/bin/env bash
# Double-click launcher for CiliaSCOPE.
set -u
# The number of owned targets in this release's owned-targets.yaml. The
# promotion, the rollback and the cleanup run over numbered backup slots
# 2..owned_target_count (slot 1, the environment, backs up to ciliascope.bak),
# and the prior bootstrap-state file takes the slot one past the last owned
# target, the slot the update planner settles when it is the only leftover. The
# repair scan recognises any numbered backup by its name, whatever slot.
owned_target_count=14
state_backup_slot=$((owned_target_count + 1))
candidate_root=$(cd "$(dirname "$0")" && pwd -P)
cd "$candidate_root"
check_environment_path() {
  local environment_path="$1/.pixi/envs/ciliascope"
  if { [ -e "$environment_path" ] || [ -L "$environment_path" ]; } && [ ! -d "$environment_path" ]; then
    echo "The CiliaSCOPE environment path is not a directory; refusing to modify it."
    exit 75
  fi
}
check_environment_path "$candidate_root"
if ! command -v pixi >/dev/null 2>&1; then
  open ANNOTATING.md 2>/dev/null || true
  echo "CiliaSCOPE needs pixi before it can install the CiliaSCOPE environment."
  echo "See ANNOTATING.md (now open) for the one-time pixi install step."
  read -r -p "Press return to close." _ || true
  exit 1
fi

terminate_process_tree() {
  local parent=$1 signal=${2:-TERM} child
  while IFS= read -r child; do
    [ -n "$child" ] || continue
    terminate_process_tree "$child" "$signal"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
  kill "-$signal" "$parent" 2>/dev/null || true
}

run_with_timeout() {
  local timeout_seconds=$1
  shift
  "$@" &
  local child_pid=$! deadline=$((SECONDS + timeout_seconds)) status
  while kill -0 "$child_pid" 2>/dev/null; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      terminate_process_tree "$child_pid" KILL
      wait "$child_pid" 2>/dev/null || true
      return 124
    fi
    sleep 1
  done
  wait "$child_pid"
  status=$?
  return "$status"
}

run_new_install_smoke_with_timeout() {
  # Allow the bounded device check plus widget imports and profile validation.
  run_with_timeout 240 pixi run --as-is -e ciliascope ciliascope-probe
}

run_recovery_smoke_with_timeout() {
  CILIASCOPE_FAIL_PHASE= run_with_timeout 240 \
    pixi run --as-is -e ciliascope ciliascope capabilities
}

clear_staged_candidate_environment() {
  # Older updaters compare every retained byte with the downloaded archive.
  # Only a private, directly staged candidate owns a disposable environment.
  [ "$(dirname "$candidate_root")" = "$live_root/.ciliascope-update-candidates" ] || return 0
  [ ! -L "$candidate_root/.pixi" ] || return 1
  [ ! -e "$candidate_root/.pixi" ] || rm -rf -- "$candidate_root/.pixi" || return 1
  [ ! -e "$candidate_root/.pixi" ]
}

if [ "${1:-}" = "--legacy-root" ]; then
  live_root=${2:-}
  shift 2 || true
  preserve_root_arg=""
  if [ "${1:-}" = "--preserve-root" ]; then preserve_root_arg=${2:-}; fi
  if [ -z "$live_root" ]; then
    echo "An explicit existing CiliaSCOPE install root is required."
    exit 2
  fi
  live_root=$(cd "$live_root" 2>/dev/null && pwd -P) || {
    echo "The explicit install root does not exist."
    exit 2
  }
  check_environment_path "$live_root"
  command -v pixi >/dev/null 2>&1 || {
    echo "CiliaSCOPE needs pixi before it can upgrade this install."
    exit 2
  }

  # The core is the single upgrade-decision surface. The launcher cannot judge
  # whether a downloaded candidate is a real, matching, uncorrupted release
  # safe to install over the current one without re-implementing every check in
  # native shell; instead it builds the candidate environment so the new
  # decision code is importable, and asks the core. No live file is touched yet.
  if ! (cd "$candidate_root" && pixi install --locked -e ciliascope); then
    echo "CiliaSCOPE could not prepare the update. Check your connection and try again."
    exit 3
  fi

  # plan_promotion runs every safety gate against the still-intact live install
  # and returns the exact ordered move plan as YAML, or rejects deterministically
  # (exit code 2) when the candidate can never be promoted over this install.
  set -- --candidate "$candidate_root" --live "$live_root"
  if [ -n "$preserve_root_arg" ]; then set -- "$@" --preserve-root "$preserve_root_arg"; fi
  plan_output=$(cd "$candidate_root" && pixi run --frozen -e ciliascope ciliascope-update plan "$@")
  plan_status=$?
  if [ "$plan_status" -eq 2 ]; then
    printf '%s\n' "$plan_output"
    exit 2
  fi
  if [ "$plan_status" -ne 0 ]; then
    # An unexpected planner failure (not a clean exit-2 rejection) is a bug, not a
    # transient condition: re-running crashes identically and would wedge the
    # launcher shut on every open. Abandon the candidate and fall through to the
    # current working install, the way a deterministic rejection does. Nothing has
    # been mutated -- the plan runs before any backup or promote.
    printf '%s\n' "$plan_output"
    echo "CiliaSCOPE could not evaluate the update."
    exit 2
  fi

  # Parse the plan the core emitted (a fixed block-YAML shape). Only the short
  # ASCII fields are read back from the YAML; the install roots keep the shell's
  # own resolved values (candidate_root from $0, live_root from the argument),
  # because a long or non-ASCII path does not survive a line-oriented parse of
  # yaml.safe_dump output, which wraps plain scalars past column 80 and quotes
  # non-ASCII. preserve_root is display-only here; the core owns the overlap gate.
  plan_scalar() {
    printf '%s\n' "$plan_output" | awk -v key="$1:" '$1==key { sub(/^[^ ]+ +/, ""); print; exit }'
  }
  candidate_id=$(plan_scalar candidate_id)
  prior_version=$(plan_scalar prior_version)
  preserve_root=${preserve_root_arg:-$live_root/Workspace}
  owned_targets=()
  while IFS= read -r plan_target; do
    [ -n "$plan_target" ] && owned_targets+=("$plan_target")
  done < <(printf '%s\n' "$plan_output" | awk '
    /^owned_targets:/ { grab=1; next }
    grab==1 && /^- / { entry=$0; sub(/^- /, "", entry); print entry; next }
    grab==1 && /^[^ -]/ { grab=0 }
  ')
  # The transaction and this release's repair scan both assume the owned
  # targets this release contains; refuse any other count rather than promote a
  # mismatched set or leave a backup in a slot the repair scan does not look at.
  if [ "${#owned_targets[@]}" -ne "$owned_target_count" ] || [ "${owned_targets[0]}" != ".pixi/envs/ciliascope" ]; then
    echo "The update plan could not be read."
    exit 3
  fi
  # Defense in depth over the core's protected-path gate: even if a buggy core
  # emitted a plan that named a protected data path, never move or delete one.
  # Abandon the candidate and fall through to the current install; nothing has
  # been mutated yet.
  for guard_target in "${owned_targets[@]}"; do
    case "$guard_target" in
      Workspace|Workspace/*|packages|packages/*|working-annotations|working-annotations/*|exports|exports/*)
        echo "The update plan names a protected data path ($guard_target); refusing to apply it."
        exit 2
        ;;
    esac
  done
  state_ordinal=$state_backup_slot

  echo "Candidate source: $candidate_root"
  echo "Existing install: $live_root"
  echo "Preserved data: $preserve_root"

  # Only the launcher can see, at the instant before the rename, whether the
  # live interpreter is still running; the core cannot check that safely.
  case "${OSTYPE:-}" in
    msys*|cygwin*) process_snapshot="" ;;
    *)
      process_snapshot=$(ps -axo command= 2>/dev/null) || {
        echo "The existing CiliaSCOPE process state could not be verified."
        exit 3
      }
      ;;
  esac
  if [ -n "$process_snapshot" ] && printf '%s\n' "$process_snapshot" | grep -F -- "$live_root/.pixi/envs/ciliascope/" >/dev/null 2>&1; then
    echo "CiliaSCOPE is running. Close it before upgrading."
    exit 3
  fi

  backed_up_indices=()
  promoted_indices=()
  environment_backed_up=false
  bootstrap_state_backed_up=false
  rollback_failed=false

  rollback_bootstrap() {
    if [ -e "$live_root/.pixi/envs/ciliascope" ]; then
      rm -rf -- "$live_root/.pixi/envs/ciliascope" || rollback_failed=true
    fi
    if $environment_backed_up; then
      if [ -e "$live_root/.pixi/envs/ciliascope.bak" ]; then
        mv "$live_root/.pixi/envs/ciliascope.bak" "$live_root/.pixi/envs/ciliascope" || rollback_failed=true
      else
        rollback_failed=true
      fi
    fi
    local rollback_index rollback_target
    for rollback_index in "${promoted_indices[@]}"; do
      rollback_target=${owned_targets[$((rollback_index - 1))]}
      [ ! -e "$live_root/$rollback_target" ] || rm -rf -- "$live_root/$rollback_target" || rollback_failed=true
    done
    for rollback_index in "${backed_up_indices[@]}"; do
      rollback_target=${owned_targets[$((rollback_index - 1))]}
      if [ -e "$live_root/.__ciliascope_old_$rollback_index" ]; then
        mv "$live_root/.__ciliascope_old_$rollback_index" "$live_root/$rollback_target" || rollback_failed=true
      else
        rollback_failed=true
      fi
    done
    [ ! -e "$live_root/.ciliascope-bootstrap-state.yaml" ] || rm -f -- "$live_root/.ciliascope-bootstrap-state.yaml" || rollback_failed=true
    if $bootstrap_state_backed_up; then
      if [ -e "$live_root/.__ciliascope_old_$state_ordinal" ]; then
        mv "$live_root/.__ciliascope_old_$state_ordinal" "$live_root/.ciliascope-bootstrap-state.yaml" || rollback_failed=true
      else
        rollback_failed=true
      fi
    fi
    ! $rollback_failed
  }

  fail_bootstrap() {
    echo "Upgrade failed; restoring the exact prior environment and runtime files."
    if ! rollback_bootstrap; then
      echo "Rollback failed; the prior install was not fully restored."
      exit 4
    fi
    rm -f -- "$live_root/.ciliascope-pending-update" || recovery_failed
    if ! clear_staged_candidate_environment; then
      echo "Rollback completed, but the staged environment could not be cleared for retry."
      exit 4
    fi
    if $environment_backed_up && ! (cd "$live_root" && run_recovery_smoke_with_timeout); then
      recovery_failed
    fi
    exit 1
  }
  recovery_failed() {
    echo "Rollback completed, but the restored CiliaSCOPE could not be launched."
    exit 4
  }
  cleanup_failed() {
    echo "Upgrade verification succeeded, but exact backup cleanup failed. Refusing to launch."
    exit 4
  }

  if [ -d "$live_root/.pixi/envs/ciliascope" ]; then
    mv "$live_root/.pixi/envs/ciliascope" "$live_root/.pixi/envs/ciliascope.bak" || {
      echo "CiliaSCOPE is running. Close it before upgrading."
      exit 3
    }
    environment_backed_up=true
  fi
  if [ -e "$live_root/.ciliascope-bootstrap-state.yaml" ]; then
    mv "$live_root/.ciliascope-bootstrap-state.yaml" "$live_root/.__ciliascope_old_$state_ordinal" || fail_bootstrap
    bootstrap_state_backed_up=true
  fi
  index=1
  for target in "${owned_targets[@]:1}"; do
    index=$((index + 1))
    if [ -e "$live_root/$target" ]; then
      mv "$live_root/$target" "$live_root/.__ciliascope_old_$index" || fail_bootstrap
      backed_up_indices+=("$index")
    fi
    promoted_indices+=("$index")
    cp -a "$candidate_root/$target" "$live_root/$target" || fail_bootstrap
  done
  cat >"$live_root/.ciliascope-bootstrap-state.yaml" <<EOF
candidate_id: $candidate_id
prior_version: ${prior_version:-unknown}
EOF
  [ -s "$live_root/.ciliascope-bootstrap-state.yaml" ] || fail_bootstrap
  cd "$live_root"
  clear_bootstrap() {
    local candidate_parent clear_index staging_root
    [ ! -e .ciliascope-bootstrap-state.yaml ] || rm -f -- .ciliascope-bootstrap-state.yaml || return 1
    [ ! -e ".__ciliascope_old_$state_ordinal" ] || rm -f -- ".__ciliascope_old_$state_ordinal" || return 1
    [ ! -e .pixi/envs/ciliascope.bak ] || rm -rf -- .pixi/envs/ciliascope.bak || return 1
    for clear_index in "${backed_up_indices[@]}"; do
      [ ! -e ".__ciliascope_old_$clear_index" ] || rm -rf -- ".__ciliascope_old_$clear_index" || return 1
    done
    [ ! -e .ciliascope-pending-update ] || rm -f -- .ciliascope-pending-update || return 1
    candidate_parent=$(dirname "$candidate_root")
    staging_root="$live_root/.ciliascope-update-candidates"
    if [ "$candidate_parent" = "$staging_root" ]; then
      rm -rf -- "$candidate_root" || return 1
    fi
  }
  bootstrap_ok=true
  pixi install --locked -e ciliascope || bootstrap_ok=false
  $bootstrap_ok && pixi run --as-is -e ciliascope python -c "from pathlib import Path; from ciliascope.distribution.update.install_upgrade import verify_promoted_install; import sys; verify_promoted_install(Path(sys.argv[1]), sys.argv[2])" "$live_root" "$candidate_id" || bootstrap_ok=false
  $bootstrap_ok && run_new_install_smoke_with_timeout || bootstrap_ok=false
  if ! $bootstrap_ok; then
    fail_bootstrap
  fi
  clear_bootstrap || cleanup_failed
  exec pixi run --frozen -e ciliascope start
fi

current_install_needs_repair() {
  # A prior update whose rollback did not finish leaves runtime or environment
  # backups behind; the current install is then half-restored and must be
  # repaired by hand rather than silently launched. Numbered backups are
  # recognised by their name pattern rather than by this release's slot
  # numbers, so a backup left by a release with a longer ownership table is seen
  # too. Without a match the pattern stays literal and fails the existence
  # test, so no nullglob is needed; -L also catches a dangling link. Only this
  # check uses the pattern; backups are only ever moved or deleted by their
  # exact slot names.
  local entry
  { [ -e .pixi/envs/ciliascope.bak ] || [ -L .pixi/envs/ciliascope.bak ]; } && return 0
  for entry in .__ciliascope_old_*; do
    { [ -e "$entry" ] || [ -L "$entry" ]; } && return 0
  done
  return 1
}

if [ -e .ciliascope-pending-update ]; then
  pending_id=$(awk -F': *' '$1 == "candidate_id" {print $2}' .ciliascope-pending-update)
  pending_path=$(awk -F': *' '$1 == "candidate_path" {print $2}' .ciliascope-pending-update)
  pending_version=$(awk -F': *' '$1 == "version" {print $2}' .ciliascope-pending-update)
  expected_pending_path=".ciliascope-update-candidates/$pending_id"
  if [ -z "$pending_id" ] || [ -z "$pending_path" ] || [ -z "$pending_version" ] ||
     [[ ! "$pending_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] ||
     [ "$pending_path" != "$expected_pending_path" ] ||
     [ ! -x "$pending_path/Start CiliaSCOPE.command" ]; then
    echo "The CiliaSCOPE pending update marker is malformed or unreadable."
    exit 1
  fi
  # Run the candidate as a subprocess (not exec) so its exit code can be
  # inspected. Exit code 2 is the candidate's deterministic pre-transaction
  # rejection (the core's plan rejected the candidate, e.g. an install newer
  # than the updater can promote). Nothing has been mutated and the
  # same candidate will be rejected identically on every launch, so abandon it:
  # clear the marker, discard the orphaned candidate, and continue into the
  # current working install. A transient failure (exit 3, CiliaSCOPE running)
  # and any post-transaction failure keep their own marker handling and
  # propagate.
  "$pending_path/Start CiliaSCOPE.command" --legacy-root "$candidate_root"
  update_exit=$?
  if [ "$update_exit" -ne 2 ]; then
    exit "$update_exit"
  fi
  # Only a pre-transaction rejection leaves the marker in place. A completed
  # update clears the marker before it relaunches the new version, so a fresh
  # CiliaSCOPE that happens to exit 2 is not misread as a rejection.
  if [ ! -e .ciliascope-pending-update ]; then
    exit "$update_exit"
  fi
  # A genuine pre-transaction rejection with the marker still present. Before
  # abandoning the candidate and launching the current install, confirm the
  # current install is not itself mid-repair from a prior rollback that did not
  # finish. If it is, stop and tell the user to reinstall rather than silently
  # run a half-restored install.
  if current_install_needs_repair; then
    echo
    echo "This CiliaSCOPE install is in an inconsistent state from an update that did"
    echo "not finish, and it cannot be repaired automatically. Your annotations under"
    echo "Workspace are untouched. Download and reinstall the latest CiliaSCOPE release,"
    echo "then reopen."
    exit 75
  fi
  echo
  echo "This update could not be applied; continuing with your current version."
  rm -f -- .ciliascope-pending-update
  if [ -e .ciliascope-pending-update ]; then
    echo "The CiliaSCOPE pending update marker could not be removed."
    echo "Delete .ciliascope-pending-update by hand, then relaunch to use your current version."
    exit 1
  fi
  rm -rf -- "$pending_path" 2>/dev/null || true
fi

# First run: install the CiliaSCOPE environment before launching.
if [ ! -d .pixi/envs/ciliascope ]; then
  echo "Installing the CiliaSCOPE environment -- this can take a few minutes..."
  if ! pixi install --locked -e ciliascope; then
    open ANNOTATING.md 2>/dev/null || true
    echo "CiliaSCOPE could not install the CiliaSCOPE environment."
    echo "See ANNOTATING.md (now open) for manual install instructions, then try again."
    read -r -p "Press return to close." _ || true
    exit 1
  fi
fi
pixi run --frozen -e ciliascope start || {
  launch_error=$?
  echo "CiliaSCOPE exited with an error. See the messages above for details."
  read -r -p "Press return to close." _ || true
  exit "$launch_error"
}
