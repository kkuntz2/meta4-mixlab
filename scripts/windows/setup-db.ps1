<#
.SYNOPSIS
  Creates the local mixlab database and role, applies db/schema.sql, writes .env.

.DESCRIPTION
  Asks once for the PostgreSQL superuser password you chose in the installer.
  Generates a random password for the mixlab role and stores it in .env
  (git-ignored). Safe to run again: it only applies schema changes after that.
#>
[CmdletBinding()]
param(
    [string]$DbHost = 'localhost',
    [int]$Port = 5432,
    [string]$Superuser = 'postgres'
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')

$svc = Get-Service -Name 'postgresql*' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $svc) { throw 'PostgreSQL service not found. Run scripts\windows\install.ps1 first.' }
if ($svc.Status -ne 'Running') { Start-Service $svc.Name }

Push-Location $RepoRoot
try {
    & uv run mixlab db init --host $DbHost --port $Port --superuser $Superuser
    if ($LASTEXITCODE -ne 0) { throw 'database setup failed; see the output above' }
} finally {
    Pop-Location
}
