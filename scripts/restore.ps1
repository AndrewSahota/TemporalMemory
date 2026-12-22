<#
.SYNOPSIS
  Restore the SQLite evidence store and the Neo4j temporal graph from a backup.

.DESCRIPTION
  Verifies manifest.json, SQLite integrity, sizes, and SHA-256 hashes before changing
  anything. Neo4j is stopped for the graph load. SQLite is copied with sqlite3's backup
  API, which also removes stale -wal/-shm sidecars. A rollback copy is kept until the
  restore completes. The switch -ConfirmRestore is mandatory.

  Use -SkipNeo4j only for a SQLite-only smoke test; the graph is then left untouched.

  Example:
    .\scripts\restore.ps1 -BackupDir backups\20261021T120000 -ConfirmRestore
    .\scripts\restore.ps1 -BackupDir C:\Temp\backup.zip -ConfirmRestore -SkipNeo4j -SkipApiStop
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$BackupDir,
    [switch]$ConfirmRestore,
    [string]$DbPath = "",
    [string]$Neo4jHome = "",
    [string]$Neo4jService = "neo4j",
    [switch]$SkipNeo4j,
    [switch]$SkipApiStop
)

if (-not $ConfirmRestore) {
    throw "Refusing to restore without -ConfirmRestore."
}

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$script:Neo4jStoppedByUs = $false
$script:Neo4jMode = ""
$script:ApiCommands = @()
$script:SqliteReplaced = $false
$tempExtract = $null
$rollbackDb = $null

function Resolve-FromRepo([string]$PathValue) {
    if ([IO.Path]::IsPathRooted($PathValue)) {
        return [IO.Path]::GetFullPath($PathValue)
    }
    return [IO.Path]::GetFullPath((Join-Path $RepoRoot $PathValue))
}

function Stop-Api {
    if ($SkipApiStop) { return }
    $processes = Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^(python|pythonw|uvicorn)(\.exe)?$' -and
        $_.CommandLine -and $_.CommandLine -match 'temporal_memory\.cli\s+serve'
    }
    foreach ($process in @($processes)) {
        if ($process.CommandLine -and $script:ApiCommands -notcontains $process.CommandLine) {
            $script:ApiCommands += $process.CommandLine
        }
        Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped API process $($process.ProcessId)."
    }
}

function Start-Api {
    if ($SkipApiStop) { return }
    foreach ($command in $script:ApiCommands) {
        Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $command `
            -WorkingDirectory $RepoRoot -WindowStyle Minimized
        Write-Host "Restarted one API process."
    }
}

function Stop-Neo4j {
    if ($SkipNeo4j) { return }

    $service = Get-Service -Name $Neo4jService -ErrorAction SilentlyContinue
    if ($service) {
        if ($service.Status -ne "Stopped") {
            Stop-Service -Name $Neo4jService -Force
            $service.WaitForStatus("Stopped", [TimeSpan]::FromSeconds(60))
            $script:Neo4jStoppedByUs = $true
            $script:Neo4jMode = "service"
            Write-Host "Stopped Neo4j service '$Neo4jService'."
        }
        return
    }

    $neo4jBat = if ($Neo4jHome) { Join-Path $Neo4jHome "bin\neo4j.bat" } else { $null }
    if (-not $neo4jBat -or -not (Test-Path $neo4jBat)) {
        throw "Neo4j is not installed as service '$Neo4jService' and neo4j.bat was not found. Set -Neo4jHome or use -SkipNeo4j."
    }

    $escapedHome = [regex]::Escape($Neo4jHome)
    $console = Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -and $_.CommandLine -match $escapedHome -and
        $_.CommandLine -match 'Neo4jCommand\s+"console"'
    }
    if (-not $console) {
        Write-Host "Neo4j is not running."
        return
    }

    & $neo4jBat stop 2>&1 | Out-Host
    Start-Sleep -Seconds 2
    $stillRunning = Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -and $_.CommandLine -match $escapedHome -and
        $_.CommandLine -match 'Neo4jCommand\s+"console"'
    }
    foreach ($process in @($stillRunning)) {
        Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
    }
    $script:Neo4jStoppedByUs = $true
    $script:Neo4jMode = "console"
    Write-Host "Stopped Neo4j console process."
}

function Start-Neo4j {
    if (-not $script:Neo4jStoppedByUs) { return }

    if ($script:Neo4jMode -eq "service") {
        Start-Service -Name $Neo4jService
        (Get-Service -Name $Neo4jService).WaitForStatus("Running", [TimeSpan]::FromSeconds(60))
        Write-Host "Started Neo4j service '$Neo4jService'."
        return
    }

    $neo4jBat = Join-Path $Neo4jHome "bin\neo4j.bat"
    Start-Process -FilePath $neo4jBat -ArgumentList "console" `
        -WorkingDirectory $Neo4jHome -WindowStyle Hidden
    Start-Sleep -Seconds 2
    Write-Host "Restarted Neo4j console in the background."
}

function Assert-Integrity([string]$DatabasePath) {
    $env:TM_VERIFY_DB = $DatabasePath
    try {
        $integrity = & uv run python -c "import os; from pathlib import Path; from temporal_memory.backup import verify_sqlite; print(verify_sqlite(Path(os.environ['TM_VERIFY_DB'])))"
        if ($LASTEXITCODE -ne 0) { throw "SQLite integrity check failed (exit $LASTEXITCODE)." }
        $integrity = ($integrity | Out-String).Trim()
        if ($integrity -ne "ok") { throw "SQLite integrity check failed: $integrity" }
    }
    finally {
        Remove-Item Env:TM_VERIFY_DB -ErrorAction SilentlyContinue
    }
}

function Copy-Sqlite([string]$SourcePath, [string]$DestinationPath) {
    $env:TM_RESTORE_SRC = $SourcePath
    $env:TM_RESTORE_DEST = $DestinationPath
    try {
        & uv run python -c "import os; from pathlib import Path; from temporal_memory.backup import copy_sqlite; copy_sqlite(Path(os.environ['TM_RESTORE_SRC']), Path(os.environ['TM_RESTORE_DEST']))"
        if ($LASTEXITCODE -ne 0) { throw "SQLite copy failed (exit $LASTEXITCODE)." }
    }
    finally {
        Remove-Item Env:TM_RESTORE_SRC -ErrorAction SilentlyContinue
        Remove-Item Env:TM_RESTORE_DEST -ErrorAction SilentlyContinue
    }
}

function Restore-Database([string]$SourcePath) {
    $tempPath = "$($DbPath).restore-tmp"
    foreach ($suffix in @("", "-wal", "-shm")) {
        Remove-Item "$($tempPath)$suffix" -Force -ErrorAction SilentlyContinue
    }
    Copy-Sqlite $SourcePath $tempPath
    Assert-Integrity $tempPath

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $DbPath) | Out-Null
    foreach ($suffix in @("-wal", "-shm")) {
        Remove-Item "$($DbPath)$suffix" -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path $DbPath) {
        # File.Replace requires a real backup path on Windows PowerShell; passing
        # $null throws "The path is not of a legal form".
        $replaceBackup = "$($DbPath).pre-restore"
        Remove-Item $replaceBackup -Force -ErrorAction SilentlyContinue
        [System.IO.File]::Replace($tempPath, $DbPath, $replaceBackup, $true)
        Remove-Item $replaceBackup -Force -ErrorAction SilentlyContinue
    }
    else {
        Move-Item -Path $tempPath -Destination $DbPath
    }
    $script:SqliteReplaced = $true
    Assert-Integrity $DbPath
}

$BackupDir = Resolve-FromRepo $BackupDir
if (-not (Test-Path $BackupDir)) { throw "Backup not found: $BackupDir" }

Push-Location $RepoRoot
try {
    if (-not (Get-Item $BackupDir).PSIsContainer) {
        $tempExtract = Join-Path $env:TEMP "tm-restore-$(Get-Random)"
        Expand-Archive -Path $BackupDir -DestinationPath $tempExtract -Force
        $BackupDir = $tempExtract
    }

    $manifestPath = Join-Path $BackupDir "manifest.json"
    if (-not (Test-Path $manifestPath -PathType Leaf)) {
        throw "manifest.json not found in $BackupDir"
    }
    $manifest = Get-Content -Path $manifestPath -Raw | ConvertFrom-Json
    if ($manifest.sqlite_integrity -ne "ok") {
        throw "Backup manifest does not report sqlite_integrity=ok."
    }

    $dbBackup = Join-Path $BackupDir "temporal_memory.db"
    if (-not (Test-Path $dbBackup -PathType Leaf)) {
        throw "SQLite backup not found: $dbBackup"
    }
    $sizeProperty = $manifest.files.PSObject.Properties["temporal_memory.db"]
    if (-not $sizeProperty) { throw "manifest.json is missing the SQLite size." }
    if ((Get-Item $dbBackup).Length -ne [int64]$sizeProperty.Value) {
        throw "SQLite backup size does not match manifest.json."
    }
    $hashProperty = $manifest.sha256.PSObject.Properties["temporal_memory.db"]
    if (-not $hashProperty) { throw "manifest.json is missing the SQLite SHA-256." }
    $actualHash = (Get-FileHash -Path $dbBackup -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne ([string]$hashProperty.Value).ToLowerInvariant()) {
        throw "SQLite backup SHA-256 does not match manifest.json."
    }
    Assert-Integrity $dbBackup

    if (-not $DbPath) {
        if ($env:TM_DB_PATH) { $DbPath = $env:TM_DB_PATH } else { $DbPath = "data\temporal_memory.db" }
    }
    $DbPath = Resolve-FromRepo $DbPath

    $neo4jAdmin = $null
    $neo4jDump = Join-Path $BackupDir "neo4j.dump"
    if (-not (Test-Path $neo4jDump -PathType Leaf)) {
        # Backups created before the path fix stored the dump one level deeper.
        $legacyDump = Join-Path $BackupDir "neo4j\neo4j.dump"
        if (Test-Path $legacyDump -PathType Leaf) { $neo4jDump = $legacyDump }
    }
    if (-not $SkipNeo4j) {
        if (-not $Neo4jHome) {
            if ($env:NEO4J_HOME) {
                $Neo4jHome = $env:NEO4J_HOME
            }
            elseif (Test-Path (Join-Path $RepoRoot "tools\neo4j\bin\neo4j.bat")) {
                $Neo4jHome = Join-Path $RepoRoot "tools\neo4j"
            }
        }
        if (-not $Neo4jHome) {
            throw "Neo4j home not found. Set -Neo4jHome or NEO4J_HOME, or use -SkipNeo4j."
        }
        $Neo4jHome = Resolve-FromRepo $Neo4jHome
        $neo4jAdmin = Join-Path $Neo4jHome "bin\neo4j-admin.bat"
        if (-not (Test-Path $neo4jAdmin)) { throw "neo4j-admin not found at $neo4jAdmin" }
        if (-not (Test-Path $neo4jDump -PathType Leaf)) {
            throw "Neo4j dump not found at $neo4jDump. Retry with -SkipNeo4j only for a SQLite-only restore."
        }
        $dumpsizeProperty = $manifest.files.PSObject.Properties["neo4j.dump"]
        if (-not $dumpsizeProperty) { throw "manifest.json is missing the Neo4j dump size." }
        if ((Get-Item $neo4jDump).Length -ne [int64]$dumpsizeProperty.Value) {
            throw "Neo4j dump size does not match manifest.json."
        }
        $dumpHashProperty = $manifest.sha256.PSObject.Properties["neo4j.dump"]
        if (-not $dumpHashProperty) { throw "manifest.json is missing the Neo4j dump SHA-256." }
        $actualDumpHash = (Get-FileHash -Path $neo4jDump -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualDumpHash -ne ([string]$dumpHashProperty.Value).ToLowerInvariant()) {
            throw "Neo4j dump SHA-256 does not match manifest.json."
        }
    }

    try {
        Stop-Api
        Stop-Neo4j

        if (Test-Path $DbPath) {
            $rollbackDb = Join-Path $env:TEMP "tm-rollback-$(Get-Random).db"
            Copy-Sqlite $DbPath $rollbackDb
            Assert-Integrity $rollbackDb
        }

        if (-not $SkipNeo4j) {
            $dumpDir = Split-Path -Parent $neo4jDump
            & $neo4jAdmin database load neo4j "--from-path=$dumpDir" "--overwrite-destination=true"
            if ($LASTEXITCODE -ne 0) { throw "Neo4j load failed (exit $LASTEXITCODE)." }
            Write-Host "Restored Neo4j graph from $neo4jDump"
        }
        else {
            Write-Warning "Skipping the Neo4j load; the graph was not restored."
        }

        Restore-Database $dbBackup
        Write-Host "Restored SQLite database to $DbPath"
    }
    catch {
        $restoreError = $_
        if ($script:SqliteReplaced -and $rollbackDb -and (Test-Path $rollbackDb)) {
            try {
                Copy-Sqlite $rollbackDb $DbPath
                Assert-Integrity $DbPath
                Write-Warning "SQLite was rolled back to its pre-restore state."
            }
            catch {
                Write-Warning "SQLite rollback failed: $_"
            }
        }
        throw $restoreError
    }
    finally {
        try { Start-Neo4j }
        catch { Write-Warning "Neo4j did not restart automatically: $_" }
        try { Start-Api }
        catch { Write-Warning "API did not restart automatically: $_" }
    }

    Write-Host "Restore complete."
}
finally {
    Pop-Location
    if ($rollbackDb -and (Test-Path $rollbackDb)) {
        Remove-Item -Path $rollbackDb -Force -ErrorAction SilentlyContinue
    }
    if ($tempExtract -and (Test-Path $tempExtract)) {
        Remove-Item -Path $tempExtract -Recurse -Force -ErrorAction SilentlyContinue
    }
}
