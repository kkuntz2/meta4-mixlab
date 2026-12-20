<#
.SYNOPSIS
  Checks tools, Python packages, the database and free disk space.
#>
$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
Push-Location $RepoRoot
try {
    & uv run mixlab doctor
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
