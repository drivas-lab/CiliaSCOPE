@echo off
setlocal EnableExtensions DisableDelayedExpansion
REM The number of owned targets in this release's owned-targets.yaml. The
REM promotion loops, the rollback and the cleanup run over numbered backup slots
REM 2..OWNED_TARGET_COUNT (slot 1, the environment, backs up to ciliascope.bak),
REM and the prior bootstrap-state file takes the slot one past the last owned
REM target, the slot the update planner settles when it is the only leftover.
REM The repair scan recognises any numbered backup by its name, whatever slot.
set "OWNED_TARGET_COUNT=14"
set /a STATE_BACKUP_SLOT=OWNED_TARGET_COUNT+1
set "CANDIDATE_ROOT=%~dp0"
if "%CANDIDATE_ROOT:~-1%"=="\" set "CANDIDATE_ROOT=%CANDIDATE_ROOT:~0,-1%"

if exist "%CANDIDATE_ROOT%\.pixi\envs\ciliascope" if not exist "%CANDIDATE_ROOT%\.pixi\envs\ciliascope\" (
  echo The CiliaSCOPE environment path is not a directory; refusing to modify it.
  exit /b 75
)
if /i "%~1"=="--legacy-root" goto :explicit_bootstrap
if /i "%~1"=="--legacy-root-env" goto :explicit_bootstrap_env
cd /d "%CANDIDATE_ROOT%"
setlocal EnableDelayedExpansion

where pixi >nul 2>nul
if errorlevel 1 (
  start "" ANNOTATING.md
  echo CiliaSCOPE needs pixi before it can install the CiliaSCOPE environment.
  echo See ANNOTATING.md ^(now open^) for the one-time pixi install step.
  pause
  exit /b 1
)

if exist ".ciliascope-pending-update" (
  set "PENDING_ID="
  set "PENDING_PATH="
  set "PENDING_VERSION="
  for /f "usebackq tokens=1,* delims=:" %%A in (".ciliascope-pending-update") do (
    set "MARKER_VALUE=%%B"
    if "!MARKER_VALUE:~0,1!"==" " set "MARKER_VALUE=!MARKER_VALUE:~1!"
    if /i "%%A"=="candidate_id" set "PENDING_ID=!MARKER_VALUE!"
    if /i "%%A"=="candidate_path" set "PENDING_PATH=!MARKER_VALUE!"
    if /i "%%A"=="version" set "PENDING_VERSION=!MARKER_VALUE!"
  )
  if not defined PENDING_ID goto :bad_marker
  if not defined PENDING_PATH goto :bad_marker
  if not defined PENDING_VERSION goto :bad_marker
  echo(!PENDING_ID!| findstr /r /x /c:"[A-Za-z0-9][A-Za-z0-9._-]*" >nul
  if errorlevel 1 goto :bad_marker
  set "EXPECTED_PENDING_PATH=.ciliascope-update-candidates/!PENDING_ID!"
  if /i not "!PENDING_PATH!"=="!EXPECTED_PENDING_PATH!" goto :bad_marker
  if not exist "!PENDING_PATH!\Start CiliaSCOPE.bat" goto :bad_marker
  set "CILIASCOPE_LEGACY_ROOT=!CANDIDATE_ROOT!"
  set "CILIASCOPE_PENDING_CANDIDATE=!PENDING_PATH!"
  REM Once the candidate's launcher reports success, its folder is deleted
  REM through the extended-length form of its path, which Remove-Item follows
  REM past 259 characters on Windows without long-path support.
  "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$candidate=[IO.Path]::GetFullPath((Join-Path $env:CILIASCOPE_LEGACY_ROOT $env:CILIASCOPE_PENDING_CANDIDATE)); $psi=[Diagnostics.ProcessStartInfo]::new(); $psi.FileName=$env:ComSpec; $quote=[char]34; $psi.Arguments='/d /c call '+$quote+'.\Start CiliaSCOPE.bat'+$quote+' --legacy-root-env'; $psi.WorkingDirectory=$candidate; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true; $process=[Diagnostics.Process]::Start($psi); $stdout=$process.StandardOutput.ReadToEndAsync(); $stderr=$process.StandardError.ReadToEndAsync(); $process.WaitForExit(); [Console]::Out.Write($stdout.Result); [Console]::Error.Write($stderr.Result); if ($process.ExitCode -ne 0) { exit $process.ExitCode }; if ($candidate.StartsWith('\\')) { $extended='\\?\UNC\'+$candidate.Substring(2) } else { $extended='\\?\'+$candidate }; Remove-Item -LiteralPath $extended -Recurse -Force; if ([IO.Directory]::Exists($candidate)) { exit 1 }; exit 0"
  set "UPDATE_EXIT=!errorlevel!"
  if not "!UPDATE_EXIT!"=="2" goto :propagate_update_exit
  if exist ".ciliascope-pending-update" goto :check_pending_rejection
  goto :propagate_update_exit
)

:normal_launch
REM First run: install the CiliaSCOPE environment before launching.
if not exist ".pixi\envs\ciliascope" (
  echo Installing the CiliaSCOPE environment -- this can take a few minutes...
  "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "& $env:ComSpec /d /c call pixi install --locked -e ciliascope; exit $LASTEXITCODE"
  if errorlevel 1 (
    start "" ANNOTATING.md
    echo CiliaSCOPE could not install the CiliaSCOPE environment.
    echo See ANNOTATING.md ^(now open^) for manual install instructions, then try again.
    pause
    exit /b 1
  )
)

"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "& $env:ComSpec /d /c call pixi run --frozen -e ciliascope start; exit $LASTEXITCODE"
set "LAUNCH_ERROR=%errorlevel%"
if not "%LAUNCH_ERROR%"=="0" pause
exit /b %LAUNCH_ERROR%

:explicit_bootstrap
set "LIVE_ROOT=%~2"
shift
shift
set "PRESERVE_ROOT="
if /i "%~1"=="--preserve-root" set "PRESERVE_ROOT=%~2"
goto :explicit_bootstrap_common

:explicit_bootstrap_env
set "LIVE_ROOT=%CILIASCOPE_LEGACY_ROOT%"
set "PRESERVE_ROOT="

:explicit_bootstrap_common
if not defined LIVE_ROOT (
  echo An explicit existing CiliaSCOPE install root is required.
  exit /b 2
)
for %%R in ("%LIVE_ROOT%") do set "LIVE_ROOT=%%~fR"
for %%R in ("%CANDIDATE_ROOT%") do set "CANDIDATE_ROOT=%%~fR"
if not defined PRESERVE_ROOT set "PRESERVE_ROOT=%LIVE_ROOT%\Workspace"
for %%R in ("%PRESERVE_ROOT%") do set "PRESERVE_ROOT=%%~fR"
if exist "%LIVE_ROOT%\.pixi\envs\ciliascope" if not exist "%LIVE_ROOT%\.pixi\envs\ciliascope\" (
  echo The CiliaSCOPE environment path is not a directory; refusing to modify it.
  exit /b 75
)
REM Hand the install paths to the core through the environment, and stage the
REM plan scratch files under the real temp directory. Both are set while delayed
REM expansion is off so a path that contains "!", "%", or "&" is preserved exactly.
set "CILIASCOPE_PLAN_CANDIDATE=%CANDIDATE_ROOT%"
set "CILIASCOPE_PLAN_LIVE=%LIVE_ROOT%"
set "CILIASCOPE_PLAN_PRESERVE=%PRESERVE_ROOT%"
set "PLAN_FILE=%TEMP%\ciliascope-plan-%RANDOM%%RANDOM%.yaml"
set "PLAN_OWNED_FILE=%TEMP%\ciliascope-plan-owned-%RANDOM%%RANDOM%.txt"
set "PLAN_ID_FILE=%TEMP%\ciliascope-plan-id-%RANDOM%%RANDOM%.txt"
set "PLAN_PRIOR_FILE=%TEMP%\ciliascope-plan-prior-%RANDOM%%RANDOM%.txt"
setlocal EnableDelayedExpansion
echo Candidate source: !CANDIDATE_ROOT!
echo Existing install: !LIVE_ROOT!
echo Preserved data: !PRESERVE_ROOT!
if not exist "!LIVE_ROOT!\pixi.toml" goto :invalid_legacy
if not exist "!LIVE_ROOT!\pixi.lock" goto :invalid_legacy
if not exist "!LIVE_ROOT!\PLATFORM.txt" goto :invalid_legacy
if not exist "!LIVE_ROOT!\Start CiliaSCOPE.bat" goto :invalid_legacy
if not exist "!LIVE_ROOT!\Start CiliaSCOPE.command" goto :invalid_legacy
where pixi >nul 2>nul
if errorlevel 1 (
  echo CiliaSCOPE needs pixi before it can upgrade this install.
  exit /b 2
)

REM The core is the single upgrade-decision surface. Build the candidate
REM environment so the new decision code is importable, then ask the core
REM whether the candidate is safe to install over this one. No live file is
REM touched yet. The install paths carry through the environment rather than
REM the command line, because a path with a shell metacharacter cannot pass
REM through a batch pixi shim as an argument.
pushd "!CANDIDATE_ROOT!"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "& $env:ComSpec /d /c call pixi install --locked -e ciliascope; exit $LASTEXITCODE"
set "CANDIDATE_INSTALL_ERROR=!errorlevel!"
popd
if not "!CANDIDATE_INSTALL_ERROR!"=="0" (
  echo CiliaSCOPE could not prepare the update. Check your connection and try again.
  exit /b 3
)

REM plan_promotion runs every safety gate against the still-intact live install
REM and returns the ordered move plan as YAML, or rejects deterministically
REM (exit code 2) when the candidate can never be promoted over this install.
pushd "!CANDIDATE_ROOT!"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$out = & $env:ComSpec /d /c call pixi run --frozen -e ciliascope ciliascope-update plan; $code=$LASTEXITCODE; [IO.File]::WriteAllText($env:PLAN_FILE, (($out | Out-String))); exit $code"
set "PLAN_ERROR=!errorlevel!"
popd
if "!PLAN_ERROR!"=="2" (
  if exist "!PLAN_FILE!" type "!PLAN_FILE!"
  del /q "!PLAN_FILE!" 2>nul
  exit /b 2
)
if not "!PLAN_ERROR!"=="0" (
  REM An unexpected planner failure (not a clean exit-2 rejection) is a bug, not a
  REM transient condition: re-running crashes identically and would wedge the
  REM launcher shut. Abandon the candidate and fall through to the current install,
  REM the way a deterministic rejection does. Nothing has been mutated yet.
  if exist "!PLAN_FILE!" type "!PLAN_FILE!"
  del /q "!PLAN_FILE!" 2>nul
  echo CiliaSCOPE could not evaluate the update.
  exit /b 2
)

REM Parse the plan the core emitted (a fixed block-YAML shape) into pieces the
REM native transaction consumes. The owned-target names come from the plan.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $lines=[IO.File]::ReadAllLines($env:PLAN_FILE); function Scalar($k){ foreach($l in $lines){ $m=[regex]::Match($l,'^'+[regex]::Escape($k)+':\s*(.*)$'); if($m.Success){ return $m.Groups[1].Value.TrimEnd() } }; return '' }; $owned=New-Object Collections.Generic.List[string]; $grab=$false; foreach($l in $lines){ if($l -match '^owned_targets:'){ $grab=$true; continue }; if($grab){ $m=[regex]::Match($l,'^- (.*)$'); if($m.Success){ $owned.Add($m.Groups[1].Value.TrimEnd()) } elseif($l -match '^[^ -]'){ $grab=$false } } }; [IO.File]::WriteAllLines($env:PLAN_OWNED_FILE, $owned); [IO.File]::WriteAllText($env:PLAN_ID_FILE, (Scalar 'candidate_id')); [IO.File]::WriteAllText($env:PLAN_PRIOR_FILE, (Scalar 'prior_version'))"
if errorlevel 1 (
  del /q "!PLAN_FILE!" "!PLAN_OWNED_FILE!" "!PLAN_ID_FILE!" "!PLAN_PRIOR_FILE!" 2>nul
  echo The update plan could not be read.
  exit /b 3
)
set "OWNED_COUNT=0"
for /f "usebackq delims=" %%A in ("!PLAN_OWNED_FILE!") do (
  set /a OWNED_COUNT+=1
  set "CILIASCOPE_OWNED_TARGET_!OWNED_COUNT!=%%A"
)
REM The transaction loops below run over the owned targets this release
REM contains. A plan that reports a different count is a release the launcher
REM was not built for; refuse it rather than promote a mismatched set or leave a
REM backup in a slot this launcher's repair scan does not look at.
if not "!OWNED_COUNT!"=="%OWNED_TARGET_COUNT%" (
  del /q "!PLAN_FILE!" "!PLAN_OWNED_FILE!" "!PLAN_ID_FILE!" "!PLAN_PRIOR_FILE!" 2>nul
  echo The update plan could not be read.
  exit /b 3
)
if not "!CILIASCOPE_OWNED_TARGET_1!"==".pixi/envs/ciliascope" (
  del /q "!PLAN_FILE!" "!PLAN_OWNED_FILE!" "!PLAN_ID_FILE!" "!PLAN_PRIOR_FILE!" 2>nul
  echo The update plan could not be read.
  exit /b 3
)
REM Defense in depth over the core's protected-path gate: even if a buggy core
REM emitted a plan that named a protected data path, never move or delete one.
REM Abandon the candidate and fall through to the current install; nothing has
REM been mutated yet.
set "PROTECTED_HIT="
for /l %%N in (1,1,%OWNED_TARGET_COUNT%) do (
  set "GUARD_TARGET=!CILIASCOPE_OWNED_TARGET_%%N!"
  for /f "delims=/" %%P in ("!GUARD_TARGET!") do set "GUARD_HEAD=%%P"
  if /i "!GUARD_HEAD!"=="Workspace" set "PROTECTED_HIT=!GUARD_TARGET!"
  if /i "!GUARD_HEAD!"=="packages" set "PROTECTED_HIT=!GUARD_TARGET!"
  if /i "!GUARD_HEAD!"=="working-annotations" set "PROTECTED_HIT=!GUARD_TARGET!"
  if /i "!GUARD_HEAD!"=="exports" set "PROTECTED_HIT=!GUARD_TARGET!"
)
if defined PROTECTED_HIT (
  del /q "!PLAN_FILE!" "!PLAN_OWNED_FILE!" "!PLAN_ID_FILE!" "!PLAN_PRIOR_FILE!" 2>nul
  echo The update plan names a protected data path ^(!PROTECTED_HIT!^); refusing to apply it.
  exit /b 2
)
set "CANDIDATE_ID="
set /p CANDIDATE_ID=<"!PLAN_ID_FILE!"
set "PRIOR_VERSION="
set /p PRIOR_VERSION=<"!PLAN_PRIOR_FILE!"
if not defined CANDIDATE_ID (
  del /q "!PLAN_FILE!" "!PLAN_OWNED_FILE!" "!PLAN_ID_FILE!" "!PLAN_PRIOR_FILE!" 2>nul
  echo The update plan could not be read.
  exit /b 3
)
if not defined PRIOR_VERSION set "PRIOR_VERSION=unknown"
del /q "!PLAN_FILE!" "!PLAN_OWNED_FILE!" "!PLAN_ID_FILE!" "!PLAN_PRIOR_FILE!" 2>nul

if exist "!LIVE_ROOT!\.pixi\envs\ciliascope" (
  if exist "!LIVE_ROOT!\.pixi\envs\ciliascope\python.exe" (
    "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$target=[IO.Path]::GetFullPath((Join-Path $env:LIVE_ROOT '.pixi\envs\ciliascope\python.exe')); try { $running=Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.ExecutablePath -and [IO.Path]::GetFullPath($_.ExecutablePath) -eq $target }; if ($running) { exit 3 } } catch { exit 4 }" >nul 2>nul
    if errorlevel 1 (
      echo CiliaSCOPE is running or its process state could not be verified. Close it before upgrading.
      exit /b 3
    )
  )
  move "!LIVE_ROOT!\.pixi\envs\ciliascope" "!LIVE_ROOT!\.pixi\envs\ciliascope.bak" >nul 2>nul
  if errorlevel 1 (
    echo CiliaSCOPE is running. Close it before upgrading.
    exit /b 3
  )
  set "ENVIRONMENT_BACKED_UP=1"
)
if exist "!LIVE_ROOT!\.ciliascope-bootstrap-state.yaml" (
  move "!LIVE_ROOT!\.ciliascope-bootstrap-state.yaml" "!LIVE_ROOT!\.__ciliascope_old_%STATE_BACKUP_SLOT%" >nul 2>nul
  if errorlevel 1 goto :promotion_failed
  set "BOOTSTRAP_STATE_BACKED_UP=1"
)
for /l %%N in (2,1,%OWNED_TARGET_COUNT%) do (
  set "TARGET=!CILIASCOPE_OWNED_TARGET_%%N!"
  if exist "!LIVE_ROOT!\!TARGET!" (
    move "!LIVE_ROOT!\!TARGET!" "!LIVE_ROOT!\.__ciliascope_old_%%N" >nul 2>nul
    if errorlevel 1 goto :promotion_failed
    set "BACKED_UP_%%N=1"
  )
  set "PROMOTED_%%N=1"
  REM A folder is copied with robocopy, not xcopy: xcopy skips any file whose
  REM path under the update-candidates folder passes the 260-character limit
  REM and still exits 0, so a pack would arrive incomplete without an error,
  REM while robocopy copies it or fails. Robocopy exit codes below 8 mean
  REM every file was copied; a copy that wrote files reports 1, so the level is
  REM cleared afterwards with "(call )", or the bootstrap-state write below,
  REM whose echo leaves the level unchanged, would read it as its own failure.
  if exist "!CANDIDATE_ROOT!\!TARGET!\" (
    "%SystemRoot%\System32\robocopy.exe" "!CANDIDATE_ROOT!\!TARGET!" "!LIVE_ROOT!\!TARGET!" /e /copy:dat /dcopy:dat /r:0 /w:0 /njh /njs /nfl /ndl /np >nul
    if errorlevel 8 goto :promotion_failed
    (call )
  ) else if exist "!CANDIDATE_ROOT!\!TARGET!" (
    copy /y "!CANDIDATE_ROOT!\!TARGET!" "!LIVE_ROOT!\!TARGET!" >nul
    if errorlevel 1 goto :promotion_failed
  ) else (
    goto :promotion_failed
  )
)
(
  echo candidate_id: !CANDIDATE_ID!
  echo prior_version: !PRIOR_VERSION!
) > "!LIVE_ROOT!\.ciliascope-bootstrap-state.yaml"
if errorlevel 1 goto :promotion_failed
cd /d "!LIVE_ROOT!"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "& $env:ComSpec /d /c call pixi install --locked -e ciliascope; exit $LASTEXITCODE"
set "PIXI_ERROR=!errorlevel!"
if not "!PIXI_ERROR!"=="0" goto :bootstrap_failed
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$code='from pathlib import Path; from ciliascope.distribution.update.install_upgrade import verify_promoted_install; import os; verify_promoted_install(Path(os.environ[''LIVE_ROOT'']), os.environ[''CANDIDATE_ID''])'; & $env:ComSpec /d /c call pixi run --as-is -e ciliascope python -c $code; exit $LASTEXITCODE"
set "PIXI_ERROR=!errorlevel!"
if not "!PIXI_ERROR!"=="0" goto :bootstrap_failed
call :run_new_install_smoke_with_timeout
if errorlevel 1 goto :bootstrap_failed
set "IDENTITY=new"
if exist ".pixi\envs\ciliascope\identity.txt" set /p IDENTITY=<".pixi\envs\ciliascope\identity.txt"
call :clear_bootstrap
if errorlevel 1 goto :cleanup_failed
REM The update is in place. The environment built in the candidate folder for
REM the promotion plan is not needed any more, and the installed launcher that
REM started this one deletes the candidate folder once this launcher returns;
REM releases up to 0.5.4 do that with PowerShell's Remove-Item, which on Windows
REM without long-path support stops at the environment's deepest files, more
REM than 259 characters long. Removing the environment here leaves it a folder
REM of short paths. A failure is reported but does not undo the update.
call :clear_staged_candidate_environment
if errorlevel 1 (
  echo The update is complete, but the environment it was prepared in could not be removed:
  echo !CANDIDATE_ROOT!\.pixi
  echo CiliaSCOPE does not use it, and it can be deleted by hand.
)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "& $env:ComSpec /d /c call pixi run --frozen -e ciliascope start; exit $LASTEXITCODE"
set "LAUNCH_ERROR=!errorlevel!"
if not "!LAUNCH_ERROR!"=="0" exit /b !LAUNCH_ERROR!
exit /b 0

:bootstrap_failed
set "BOOTSTRAP_ERROR=!errorlevel!"
REM Exit codes 2 and 3 are the parent's pre-transaction signals: 2 abandons the
REM candidate, 3 marks a transient retry. A post-transaction failure has already
REM mutated and rolled back, and its candidate is retained for retry, so never
REM let a tool's own exit 2 or 3 masquerade as one of those pre-transaction
REM signals.
if "!BOOTSTRAP_ERROR!"=="2" set "BOOTSTRAP_ERROR=1"
if "!BOOTSTRAP_ERROR!"=="3" set "BOOTSTRAP_ERROR=1"
echo Upgrade failed; restoring the exact prior environment and runtime files.
call :rollback_bootstrap
if errorlevel 1 goto :rollback_failed
if exist ".ciliascope-pending-update" del /q ".ciliascope-pending-update"
if exist ".ciliascope-pending-update" goto :recovery_failed
call :clear_staged_candidate_environment
if errorlevel 1 goto :candidate_cleanup_failed
call :run_recovery_smoke_with_timeout
if errorlevel 1 goto :recovery_failed
exit /b %BOOTSTRAP_ERROR%

:promotion_failed
REM A promotion failure rolls back; on a clean rollback the prior install is
REM restored, so report the same "upgrade failed, prior restored" code (1) the
REM macOS/Linux launcher uses, not a code of its own.
set "BOOTSTRAP_ERROR=1"
echo Upgrade failed during native promotion; restoring the exact prior environment and runtime files.
cd /d "!LIVE_ROOT!"
call :rollback_bootstrap
if errorlevel 1 goto :rollback_failed
if exist ".ciliascope-pending-update" del /q ".ciliascope-pending-update"
if exist ".ciliascope-pending-update" goto :recovery_failed
call :clear_staged_candidate_environment
if errorlevel 1 goto :candidate_cleanup_failed
if defined ENVIRONMENT_BACKED_UP (
  call :run_recovery_smoke_with_timeout
  if errorlevel 1 goto :recovery_failed
)
exit /b %BOOTSTRAP_ERROR%

:clear_bootstrap
if exist ".ciliascope-bootstrap-state.yaml" del /q ".ciliascope-bootstrap-state.yaml"
if exist ".ciliascope-bootstrap-state.yaml" exit /b 1
if exist ".__ciliascope_old_%STATE_BACKUP_SLOT%" del /q ".__ciliascope_old_%STATE_BACKUP_SLOT%"
if exist ".__ciliascope_old_%STATE_BACKUP_SLOT%" exit /b 1
if exist ".pixi\envs\ciliascope.bak" (
  set "REMOVE_PATH=!LIVE_ROOT!\.pixi\envs\ciliascope.bak"
  call :remove_folder
  if errorlevel 1 exit /b 1
)
for /l %%N in (2,1,%OWNED_TARGET_COUNT%) do (
  if exist ".__ciliascope_old_%%N\" (
    set "REMOVE_PATH=!LIVE_ROOT!\.__ciliascope_old_%%N"
    call :remove_folder
  )
  if exist ".__ciliascope_old_%%N" del /q ".__ciliascope_old_%%N"
  if exist ".__ciliascope_old_%%N" exit /b 1
)
if exist ".ciliascope-pending-update" del /q ".ciliascope-pending-update"
if exist ".ciliascope-pending-update" exit /b 1
exit /b 0

:rollback_bootstrap
set "ROLLBACK_FAILED="
if exist ".pixi\envs\ciliascope\" (
  set "REMOVE_PATH=!LIVE_ROOT!\.pixi\envs\ciliascope"
  call :remove_folder
  if errorlevel 1 set "ROLLBACK_FAILED=1"
)
if defined ENVIRONMENT_BACKED_UP (
  if exist ".pixi\envs\ciliascope.bak" (
    move ".pixi\envs\ciliascope.bak" ".pixi\envs\ciliascope" >nul 2>nul
    if errorlevel 1 set "ROLLBACK_FAILED=1"
  ) else (
    set "ROLLBACK_FAILED=1"
  )
)
for /l %%N in (2,1,%OWNED_TARGET_COUNT%) do (
  set "TARGET=!CILIASCOPE_OWNED_TARGET_%%N!"
  if defined PROMOTED_%%N if exist "!TARGET!\" (
    set "REMOVE_PATH=!LIVE_ROOT!\!TARGET!"
    call :remove_folder
  )
  if defined PROMOTED_%%N if exist "!TARGET!" del /q "!TARGET!"
  if defined PROMOTED_%%N if exist "!TARGET!" set "ROLLBACK_FAILED=1"
  if defined BACKED_UP_%%N (
    if exist ".__ciliascope_old_%%N" (
      move ".__ciliascope_old_%%N" "!TARGET!" >nul 2>nul
      if errorlevel 1 set "ROLLBACK_FAILED=1"
    ) else (
      set "ROLLBACK_FAILED=1"
    )
  )
)
if exist ".ciliascope-bootstrap-state.yaml" del /q ".ciliascope-bootstrap-state.yaml"
if exist ".ciliascope-bootstrap-state.yaml" set "ROLLBACK_FAILED=1"
if defined BOOTSTRAP_STATE_BACKED_UP (
  if exist ".__ciliascope_old_%STATE_BACKUP_SLOT%" (
    move ".__ciliascope_old_%STATE_BACKUP_SLOT%" ".ciliascope-bootstrap-state.yaml" >nul 2>nul
    if errorlevel 1 set "ROLLBACK_FAILED=1"
  ) else (
    set "ROLLBACK_FAILED=1"
  )
)
if defined ROLLBACK_FAILED exit /b 1
exit /b 0

:run_new_install_smoke_with_timeout
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$psi=[Diagnostics.ProcessStartInfo]::new(); $psi.FileName=$env:ComSpec; $psi.Arguments='/d /s /c "call pixi run --as-is -e ciliascope ciliascope-probe"'; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; $psi.EnvironmentVariables['CILIASCOPE_FAIL_PHASE']=$env:CILIASCOPE_FAIL_PHASE; $process=[Diagnostics.Process]::Start($psi); if (-not $process.WaitForExit(240000)) { & $env:SystemRoot\System32\taskkill.exe /PID $process.Id /T /F *> $null; exit 124 }; exit $process.ExitCode"
set "PROBE_EXIT=!errorlevel!"
exit /b !PROBE_EXIT!

:clear_staged_candidate_environment
REM Only a private directly staged candidate owns a disposable Pixi environment.
REM PowerShell decides whether there is one to remove: exit 10 when the
REM candidate sits directly in this install's update-candidates folder, neither
REM it nor any folder above it is a link, and its .pixi exists and is not a
REM link; exit 0 when there is nothing to remove; exit 1 to refuse. The
REM environment's deepest files lie past 259 characters, so it is removed by
REM :remove_folder.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $candidate=[IO.Path]::GetFullPath($env:CANDIDATE_ROOT); $staging=[IO.Path]::GetFullPath((Join-Path $env:LIVE_ROOT '.ciliascope-update-candidates')); if (-not [String]::Equals([IO.Path]::GetDirectoryName($candidate),$staging,[StringComparison]::OrdinalIgnoreCase)) { exit 0 }; $ancestor=[IO.DirectoryInfo]::new($candidate); while ($null -ne $ancestor) { if ($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) { exit 1 }; $ancestor=$ancestor.Parent }; $cache=Join-Path $candidate '.pixi'; if (-not (Test-Path -LiteralPath $cache)) { exit 0 }; $item=Get-Item -LiteralPath $cache -Force; if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { exit 1 }; exit 10"
set "CANDIDATE_ENVIRONMENT_CHECK=!errorlevel!"
if "!CANDIDATE_ENVIRONMENT_CHECK!"=="0" exit /b 0
if not "!CANDIDATE_ENVIRONMENT_CHECK!"=="10" exit /b 1
set "REMOVE_PATH=!CANDIDATE_ROOT!\.pixi"
call :remove_folder
exit /b !errorlevel!

:remove_folder
REM Delete the folder named by REMOVE_PATH (a full path) and everything in it,
REM and fail if anything is left. On Windows without long-path support, the
REM default, cmd's rmdir given an ordinary path cannot reach a file whose path
REM passes 259 characters, such as the deepest files of a pixi environment;
REM where the volume keeps 8.3 short names it sometimes gets there through them,
REM otherwise it leaves the file and still exits 0. Given the extended-length
REM form of the path (\\?\C:\... or \\?\UNC\server\share\...) it removes the
REM whole tree whatever the depth, so that is the form it is given here.
set "REMOVE_PATH=!REMOVE_PATH:/=\!"
if "!REMOVE_PATH:~0,2!"=="\\" (
  set "REMOVE_EXTENDED=\\?\UNC\!REMOVE_PATH:~2!"
) else (
  set "REMOVE_EXTENDED=\\?\!REMOVE_PATH!"
)
rmdir /s /q "!REMOVE_EXTENDED!"
if exist "!REMOVE_PATH!" exit /b 1
exit /b 0

:candidate_cleanup_failed
echo Rollback completed, but the staged environment could not be cleared for retry.
exit /b 4

:run_recovery_smoke_with_timeout
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$psi=[Diagnostics.ProcessStartInfo]::new(); $psi.FileName=$env:ComSpec; $psi.Arguments='/d /s /c "call pixi run --as-is -e ciliascope ciliascope capabilities"'; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; $psi.EnvironmentVariables['CILIASCOPE_FAIL_PHASE']=''; $process=[Diagnostics.Process]::Start($psi); if (-not $process.WaitForExit(240000)) { & $env:SystemRoot\System32\taskkill.exe /PID $process.Id /T /F *> $null; exit 124 }; exit $process.ExitCode"
set "RECOVERY_EXIT=!errorlevel!"
exit /b !RECOVERY_EXIT!

:rollback_failed
echo Rollback failed; the prior install was not fully restored.
exit /b 4

:cleanup_failed
echo Upgrade verification succeeded, but exact backup cleanup failed. Refusing to launch.
exit /b 4

:recovery_failed
echo Rollback completed, but the restored CiliaSCOPE could not be launched.
exit /b 4

:invalid_legacy
echo The explicit install root is missing a required legacy marker.
exit /b 2

:propagate_update_exit
REM A completed or non-abandonable update run: surface the candidate launcher's
REM own exit code. A successful update has already cleared its marker and
REM launched the new version, so its exit code (including the new CiliaSCOPE's
REM own) is passed straight through here rather than mistaken for a rejection.
exit /b %UPDATE_EXIT%

:check_pending_rejection
REM Exit 2 with the marker still present is a deterministic pre-transaction
REM rejection. Before abandoning the candidate and launching the current install,
REM confirm the current install is not itself mid-repair. A prior update whose
REM rollback did not finish leaves runtime or environment backups behind
REM (.pixi\envs\ciliascope.bak, numbered .__ciliascope_old_ slots); the current
REM install is then half-restored and must be repaired by hand, not silently run.
REM Numbered backups are recognised by their name pattern rather than by this
REM release's slot numbers, so a backup left by a release with a longer
REM ownership table is seen too. The wildcard test matches files and folders,
REM hidden or not. Only this check uses the pattern; backups are only ever moved
REM or deleted by their exact slot names.
if exist ".pixi\envs\ciliascope.bak" goto :install_needs_repair
if exist ".__ciliascope_old_*" goto :install_needs_repair
goto :pending_update_rejected

:pending_update_rejected
REM Exit code 2 is the candidate's deterministic pre-transaction rejection
REM (the core's plan rejected the candidate, e.g. an install newer than the
REM updater can promote). Nothing has been mutated, the current install
REM is intact (the repair check above passed), and the candidate will be rejected
REM identically on every launch, so abandon it: clear the marker, discard the
REM orphaned candidate, and continue into the current working install. A
REM transient failure (exit 3, CiliaSCOPE running) and any post-transaction
REM failure propagate their own exit code above and never reach here.
echo(
echo This update could not be applied; continuing with your current version.
if exist ".ciliascope-pending-update" del /q ".ciliascope-pending-update"
if exist ".ciliascope-pending-update" goto :pending_clear_failed
if exist ".ciliascope-update-candidates\!PENDING_ID!\" (
  set "REMOVE_PATH=!CANDIDATE_ROOT!\.ciliascope-update-candidates\!PENDING_ID!"
  call :remove_folder
  if errorlevel 1 echo The update's folder could not be removed: !REMOVE_PATH!
)
goto :normal_launch

:pending_clear_failed
echo The CiliaSCOPE pending update marker could not be removed.
echo Delete .ciliascope-pending-update by hand, then relaunch to use your current version.
exit /b 1

:bad_marker
echo The CiliaSCOPE pending update marker is malformed or unreadable.
echo Delete nothing; re-download the update or contact the maintainer.
exit /b 1

:install_needs_repair
REM A prior update left this install half-restored (rollback did not finish).
REM Do not discard the candidate and launch a possibly-broken install; stop and
REM tell the user to reinstall. Data under Workspace is never a promotion target
REM and is untouched.
echo(
echo This CiliaSCOPE install is in an inconsistent state from an update that did not
echo finish, and it cannot be repaired automatically. Your annotations under
echo Workspace are untouched. Download and reinstall the latest CiliaSCOPE release,
echo then reopen.
exit /b 75
