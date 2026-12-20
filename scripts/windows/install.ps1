<#
.SYNOPSIS
  Installs everything meta4-mixlab needs on Windows 10/11 (no Docker, no GPU required).

.DESCRIPTION
  Safe to run more than once: anything already installed is skipped.
  Run from the repo root in Windows PowerShell:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\scripts\windows\install.ps1

  The script asks you to choose the PostgreSQL superuser password before it
  installs PostgreSQL. Write it down: setup-db.ps1 asks for it once.

.PARAMETER SkipSeparation
  Skip PyTorch and the stem separation models (large download, about 2-3 GB).
.PARAMETER WithEmbeddings
  Also install LAION-CLAP for "sounds like" loop search.
.PARAMETER SkipClaude
  Skip installing Claude Code.
#>
[CmdletBinding()]
param(
    [switch]$SkipSeparation,
    [switch]$WithEmbeddings,
    [switch]$SkipClaude
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')

function Write-Step($Text) { Write-Host "`n==> $Text" -ForegroundColor Cyan }
function Write-Ok($Text)   { Write-Host "    OK  $Text" -ForegroundColor Green }
function Write-Note($Text) { Write-Host "    ..  $Text" -ForegroundColor Yellow }

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = "$machine;$user"
}

function Add-UserPath($Dir) {
    if (-not (Test-Path $Dir)) { return }
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (($user -split ';') -notcontains $Dir) {
        [Environment]::SetEnvironmentVariable('Path', "$user;$Dir", 'User')
        Write-Ok "added $Dir to your PATH"
    }
    Update-SessionPath
}

function Install-WingetPackage {
    param(
        [Parameter(Mandatory)] [string]$Id,
        [Parameter(Mandatory)] [string]$Command
    )
    if (Get-Command $Command -ErrorAction SilentlyContinue) {
        Write-Ok "$Command already installed"
        return
    }
    Write-Note "installing $Id"
    $wingetArgs = @('install', '--id', $Id, '-e', '--accept-package-agreements', '--accept-source-agreements')
    $wingetArgs += '--silent'
    & winget @wingetArgs
    if ($LASTEXITCODE -ne 0) { throw "winget could not install $Id (exit $LASTEXITCODE)" }
    Update-SessionPath
}

Write-Step 'Checking winget'
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw 'winget is missing. Install "App Installer" from the Microsoft Store, then run this script again.'
}
Write-Ok 'winget found'

Write-Step 'Command line tools'
Install-WingetPackage -Id 'Git.Git' -Command 'git'
Install-WingetPackage -Id 'astral-sh.uv' -Command 'uv'
Install-WingetPackage -Id 'Gyan.FFmpeg' -Command 'ffmpeg'
Install-WingetPackage -Id 'OpenJS.NodeJS.LTS' -Command 'node'

Write-Step 'PostgreSQL 17 (local database)'
$pgBin = 'C:\Program Files\PostgreSQL\17\bin'
if (Test-Path (Join-Path $pgBin 'psql.exe')) {
    Write-Ok 'PostgreSQL 17 already installed'
    Write-Note 'if you never set a superuser password, run scripts\windows\reset-pg-password.ps1 as administrator'
} else {
    # winget runs this installer unattended, so it never shows a password screen.
    # Pass the password explicitly instead.
    Write-Note 'choose a password for the PostgreSQL superuser "postgres" (setup-db.ps1 asks for it once)'
    $s1 = Read-Host -AsSecureString 'PostgreSQL superuser password'
    $s2 = Read-Host -AsSecureString 'Type it again'
    $p1 = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s1))
    $p2 = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s2))
    if (-not $p1) { throw 'Password cannot be empty.' }
    if ($p1 -ne $p2) { throw 'The two passwords do not match.' }
    if ($p1 -match '[\s"]') { throw 'Use a password without spaces or double quotes.' }
    $override = "--mode unattended --unattendedmodeui minimal --superpassword `"$p1`" --serverport 5432"
    & winget install --id PostgreSQL.PostgreSQL.17 -e --accept-package-agreements --accept-source-agreements --override $override
    if ($LASTEXITCODE -ne 0) { throw "winget could not install PostgreSQL 17 (exit $LASTEXITCODE)" }
    $p1 = $null; $p2 = $null
    Update-SessionPath
}
Add-UserPath $pgBin
$svc = Get-Service -Name 'postgresql*' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($svc) {
    if ($svc.Status -ne 'Running') { Start-Service $svc.Name }
    Write-Ok "service $($svc.Name) is running"
} else {
    Write-Note 'no PostgreSQL service found yet; finish the installer, then run this script again'
}

if (-not $SkipClaude) {
    Write-Step 'Claude Code'
    if (Get-Command claude -ErrorAction SilentlyContinue) {
        Write-Ok 'claude already installed'
    } else {
        Invoke-RestMethod https://claude.ai/install.ps1 | Invoke-Expression
        Add-UserPath (Join-Path $env:USERPROFILE '.local\bin')
        Write-Note 'run `claude` once in a new terminal and sign in with your Claude Pro account'
    }
}

Write-Step 'Python 3.12 and project packages (uv)'
Push-Location $RepoRoot
try {
    & uv python install 3.12
    if ($LASTEXITCODE -ne 0) { throw 'uv could not install Python 3.12' }
    $extras = @('--extra', 'analysis', '--extra', 'render', '--extra', 'dev')
    if (-not $SkipSeparation) { $extras += @('--extra', 'separation') }
    if ($WithEmbeddings) { $extras += @('--extra', 'embeddings') }
    & uv sync --python 3.12 @extras
    if ($LASTEXITCODE -ne 0) { throw 'uv sync failed; see the output above' }
    Write-Ok 'Python environment ready in .venv'
} finally {
    Pop-Location
}

Write-Step 'Done'
Write-Host '    Next:'
Write-Host '      1. .\scripts\windows\setup-db.ps1   (creates the mixlab database)'
Write-Host '      2. .\scripts\windows\doctor.ps1     (checks everything)'
Write-Host '    Open a new terminal first if any command is not found.'
