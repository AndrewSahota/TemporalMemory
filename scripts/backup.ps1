<#
.SYNOPSIS
  Back up the SQLite evidence store and the Neo4j temporal graph.

.DESCRIPTION
  Creates backups/<timestamp>/ containing a consistent SQLite copy, an offline Neo4j
  dump, and manifest.json with integrity, sizes, and SHA-256 hashes. The backup contains
  derived data only; .env, tools/, and raw exports are never copied.

  Neo4j must be stopped for the dump. Use -SkipNeo4j only for a SQLite-only smoke test;
  the manifest then records a skipped graph dump.

  Example:
    .\scripts\backup.ps1
    .\scripts\backup.ps1 -SkipNeo4j -SkipApiStop -DbPath C:\Temp\smoke.db -OutDir C:\Temp\backups -NoZip
#>
[CmdletBinding()]
param(
    [string]$OutDir = "backups",
    [string]$DbPath = "",
    [string]$Neo4jHome = "",
    [string]$Neo4jService = "neo4j",
    [string]$Neo4jDumpPath = "",
    [switch]$SkipNeo4j,
    [switch]$SkipApiStop,
    [switch]$NoZip
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$script:Neo4jStoppedByUs = $false
$script:Neo4jMode = ""

function Resolve-FromRepo([string]$PathValue) {
    if ([IO.Path]::IsPathRooted($PathValue)) {
        return [IO.Path]::GetFullPath($PathValue)
    }
    return [IO.Path]::GetFullPath((Join-Path $RepoRoot $PathValue))
}

function Stop-Api {
    if ($SkipApiStop) { return }
    $processes = Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -and $_.CommandLine -match 'temporal_memory\.cli\s+serve'
    }
    foreach ($process in @($processes)) {
        Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped API process $($process.ProcessId)."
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
    # A console-mode Neo4j is visible either as its cmd wrapper (Neo4jCommand
    # "console", started by scripts/start.ps1) or as the bare java entrypoint
    # (--console-mode, started by Start-Neo4j below). Match both so a run can
    # always stop what the previous run started.
    $filter = {
        $_.CommandLine -and $_.CommandLine -match $escapedHome -and (
            $_.CommandLine -match 'Neo4jCommand\s+"?console"?' -or
            $_.CommandLine -match 'CommunityEntryPoint.*--console-mode'
        )
    }
    $console = Get-CimInstance Win32_Process | Where-Object $filter
    if (-not $console) {
        Write-Host "Neo4j is not running."
        return
    }

    & $neo4jBat stop 2>&1 | Out-Host
    Start-Sleep -Seconds 2
    $deadline = (Get-Date).AddSeconds(60)
    do {
        $stillRunning = Get-CimInstance Win32_Process | Where-Object $filter
        if (@($stillRunning).Count -eq 0) { break }
        foreach ($process in @($stillRunning)) {
            Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
    if (@($stillRunning).Count -gt 0) {
        throw "Neo4j console process did not exit within 60 seconds."
    }
    Start-Sleep -Seconds 3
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
    Write-Host "Restarted Neo4j console in the background."
}

if (-not $DbPath) {
    if ($env:TM_DB_PATH) { $DbPath = $env:TM_DB_PATH } else { $DbPath = "data\temporal_memory.db" }
}
$DbPath = Resolve-FromRepo $DbPath
if (-not (Test-Path $DbPath -PathType Leaf)) {
    throw "SQLite database not found: $DbPath"
}

if (-not $Neo4jHome) {
    if ($env:NEO4J_HOME) {
        $Neo4jHome = $env:NEO4J_HOME
    }
    elseif (Test-Path (Join-Path $RepoRoot "tools\neo4j\bin\neo4j.bat")) {
        $Neo4jHome = Join-Path $RepoRoot "tools\neo4j"
    }
}
if ($Neo4jHome) { $Neo4jHome = Resolve-FromRepo $Neo4jHome }

$OutDir = Resolve-FromRepo $OutDir
$timestamp = Get-Date -Format "yyyyMMddTHHmmss"
$runDir = Join-Path $OutDir $timestamp
if (Test-Path $runDir) {
    $runDir = Join-Path $OutDir "$timestamp-$(Get-Random)"
}
New-Item -ItemType Directory -Path $runDir -Force | Out-Null
$dbCopy = Join-Path $runDir "temporal_memory.db"

Push-Location $RepoRoot
try {
    try {
        Stop-Api
        Stop-Neo4j

        $env:TM_BACKUP_DB_SRC = $DbPath
        $env:TM_BACKUP_DB_DEST = $dbCopy
        try {
            & uv run python -c "import os; from pathlib import Path; from temporal_memory.backup import copy_sqlite; copy_sqlite(Path(os.environ['TM_BACKUP_DB_SRC']), Path(os.environ['TM_BACKUP_DB_DEST']))"
            if ($LASTEXITCODE -ne 0) { throw "SQLite copy failed (exit $LASTEXITCODE)." }
        }
        finally {
            Remove-Item Env:TM_BACKUP_DB_SRC -ErrorAction SilentlyContinue
            Remove-Item Env:TM_BACKUP_DB_DEST -ErrorAction SilentlyContinue
        }

        if ($SkipNeo4j) {
            if ($Neo4jDumpPath) {
                $Neo4jDumpPath = Resolve-FromRepo $Neo4jDumpPath
                if (-not (Test-Path $Neo4jDumpPath -PathType Leaf)) {
                    throw "Neo4j dump file not found: $Neo4jDumpPath"
                }
                $dumpCopy = Join-Path $runDir "neo4j.dump"
                if ([IO.Path]::GetFullPath($Neo4jDumpPath) -ne [IO.Path]::GetFullPath($dumpCopy)) {
                    Copy-Item -Path $Neo4jDumpPath -Destination $dumpCopy -Force
                }
                $Neo4jDumpPath = $dumpCopy
            }
            else {
                $Neo4jDumpPath = Join-Path $runDir "neo4j.dump.skipped"
                Set-Content -Path $Neo4jDumpPath -Value "Neo4j dump skipped by -SkipNeo4j." -Encoding UTF8
            }
            Write-Warning "Skipping the Neo4j dump; the graph is not backed up."
        }
        else {
            if (-not $Neo4jHome) {
                throw "Neo4j home not found. Set -Neo4jHome or NEO4J_HOME, or use -SkipNeo4j."
            }
            $neo4jAdmin = Join-Path $Neo4jHome "bin\neo4j-admin.bat"
            if (-not (Test-Path $neo4jAdmin)) {
                throw "neo4j-admin not found at $neo4jAdmin"
            }
            & $neo4jAdmin database dump neo4j "--to-path=$runDir" "--overwrite-destination=true"
            if ($LASTEXITCODE -ne 0) { throw "Neo4j dump failed (exit $LASTEXITCODE)." }
            $Neo4jDumpPath = Join-Path $runDir "neo4j.dump"
            if (-not (Test-Path $Neo4jDumpPath -PathType Leaf)) {
                throw "Neo4j dump was not created at $Neo4jDumpPath"
            }
        }

        $manifestPath = Join-Path $runDir "manifest.json"
        $env:TM_BACKUP_DB = $dbCopy
        $env:TM_BACKUP_DUMP = $Neo4jDumpPath
        $env:TM_BACKUP_MANIFEST = $manifestPath
        try {
            & uv run python -c "import os; from pathlib import Path; from temporal_memory.backup import write_backup_manifest; write_backup_manifest(Path(os.environ['TM_BACKUP_DB']), Path(os.environ['TM_BACKUP_DUMP']), Path(os.environ['TM_BACKUP_MANIFEST']))"
            if ($LASTEXITCODE -ne 0) { throw "Manifest creation failed (exit $LASTEXITCODE)." }
        }
        finally {
            Remove-Item Env:TM_BACKUP_DB -ErrorAction SilentlyContinue
            Remove-Item Env:TM_BACKUP_DUMP -ErrorAction SilentlyContinue
            Remove-Item Env:TM_BACKUP_MANIFEST -ErrorAction SilentlyContinue
        }
    }
    finally {
        try { Start-Neo4j }
        catch { Write-Warning "Neo4j did not restart automatically: $_" }
    }

    if (-not $NoZip) {
        $zipPath = "$runDir.zip"
        Compress-Archive -Path (Join-Path $runDir "*") -DestinationPath $zipPath -Force
        Write-Host "Backup archive: $zipPath"
    }
    Write-Host "Backup directory: $runDir"
}
finally {
    Pop-Location
}
