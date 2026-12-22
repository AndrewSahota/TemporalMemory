<#
.SYNOPSIS
  Install Java 21 and Neo4j 5.26.9 Community for the local temporal memory app.

.DESCRIPTION
  Idempotent. Downloads Neo4j into -InstallDir, configures localhost-only binding and a
  memory budget suitable for 8 GB RAM, and sets the initial password once. The password
  is never printed or written to disk by this script.
#>
[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "tools"),
    [Parameter(Mandatory = $true)][Security.SecureString]$Password
)

$ErrorActionPreference = "Stop"
$Neo4jVersion = "5.26.9"
$Neo4jHome = Join-Path $InstallDir "neo4j"

function Test-Java21([string]$JavaHomePath) {
    if (-not $JavaHomePath) { return $false }
    $exe = Join-Path $JavaHomePath "bin\java.exe"
    if (-not (Test-Path $exe)) { return $false }
    $output = & $exe -version 2>&1 | Out-String
    return $output -match 'version "21\.'
}

$javaHome = $env:JAVA_HOME
if (-not (Test-Java21 $javaHome)) {
    $candidates = Get-ChildItem "C:\Program Files\Eclipse Adoptium" -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "jdk-21*" } |
        Sort-Object Name -Descending
    if ($candidates) {
        $javaHome = $candidates[0].FullName
    }
}

if (-not (Test-Java21 $javaHome)) {
    Write-Host "Installing Temurin 21 JDK with winget..."
    winget install --id EclipseAdoptium.Temurin.21.JDK -e `
        --accept-source-agreements --accept-package-agreements
    $candidates = Get-ChildItem "C:\Program Files\Eclipse Adoptium" -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "jdk-21*" } |
        Sort-Object Name -Descending
    if (-not $candidates) {
        throw "Java 21 was not found after winget install. Install Temurin 21 manually and set JAVA_HOME."
    }
    $javaHome = $candidates[0].FullName
}

$env:JAVA_HOME = $javaHome
[Environment]::SetEnvironmentVariable("JAVA_HOME", $javaHome, "User")
Write-Host "JAVA_HOME=$javaHome"

New-Item -ItemType Directory -Force $InstallDir | Out-Null

if (-not (Test-Path (Join-Path $Neo4jHome "bin\neo4j.bat"))) {
    $zip = Join-Path $env:TEMP "neo4j-community-$Neo4jVersion-windows.zip"
    if (-not (Test-Path $zip)) {
        Write-Host "Downloading Neo4j $Neo4jVersion..."
        Invoke-WebRequest "https://dist.neo4j.org/neo4j-community-$Neo4jVersion-windows.zip" -OutFile $zip
    }
    Write-Host "Extracting Neo4j..."
    Expand-Archive $zip -DestinationPath $InstallDir -Force
    $extracted = Join-Path $InstallDir "neo4j-community-$Neo4jVersion"
    if (Test-Path $extracted) {
        if (Test-Path $Neo4jHome) { Remove-Item $Neo4jHome -Recurse -Force }
        Rename-Item $extracted $Neo4jHome
    }
}

$conf = Join-Path $Neo4jHome "conf\neo4j.conf"
if (-not (Test-Path $conf)) {
    throw "Neo4j configuration not found at $conf"
}

$settings = @(
    "server.default_listen_address=127.0.0.1",
    "server.bolt.listen_address=127.0.0.1:7687",
    "server.http.listen_address=127.0.0.1:7474",
    "server.memory.heap.initial_size=512m",
    "server.memory.heap.max_size=1g",
    "server.memory.pagecache.size=512m",
    "dbms.security.auth_enabled=true"
)
$content = Get-Content $conf -Raw
foreach ($line in $settings) {
    if ($content -notmatch [regex]::Escape($line)) {
        Add-Content -Path $conf -Value $line -Encoding UTF8
    }
}

# Neo4j stores credentials in data\dbms\auth; only set the initial password once.
$authFile = Join-Path $Neo4jHome "data\dbms\auth"
if (-not (Test-Path $authFile)) {
    Write-Host "Setting the initial Neo4j password..."
    $plainPassword = [System.Net.NetworkCredential]::new("", $Password).Password
    try {
        & (Join-Path $Neo4jHome "bin\neo4j-admin.bat") dbms set-initial-password $plainPassword
        if ($LASTEXITCODE -ne 0) {
            throw "neo4j-admin failed to set the initial password (exit $LASTEXITCODE)."
        }
    }
    finally {
        Remove-Variable plainPassword -ErrorAction SilentlyContinue
    }
}
else {
    Write-Host "Neo4j credentials already initialized; password unchanged."
}

Write-Host "Neo4j ready at $Neo4jHome. Start it with:"
Write-Host "  `$env:JAVA_HOME='$javaHome'; & '$Neo4jHome\bin\neo4j.bat' console"
