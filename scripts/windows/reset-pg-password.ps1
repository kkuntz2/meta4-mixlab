<#
.SYNOPSIS
  Sets a new password for the local PostgreSQL superuser ("postgres").

.DESCRIPTION
  Use this when you don't know the superuser password, for example after an
  unattended install that never asked for one. Run it in PowerShell opened with
  "Run as administrator".

  What it does:
    1. Backs up pg_hba.conf, then allows local logins without a password.
    2. Restarts PostgreSQL and sets the new password you type.
    3. Puts the original pg_hba.conf back and restarts PostgreSQL again.
  Only connections from this PC (127.0.0.1 and ::1) are opened, and only for
  the few seconds the change takes.
#>
[CmdletBinding()]
param(
    [string]$ServiceName = '',
    [string]$Superuser = 'postgres'
)

$ErrorActionPreference = 'Stop'

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this in PowerShell opened with "Run as administrator".'
}

if ($ServiceName) {
    $svc = Get-CimInstance Win32_Service -Filter "Name='$ServiceName'"
} else {
    $svc = Get-CimInstance Win32_Service | Where-Object { $_.Name -like 'postgresql*' } | Select-Object -First 1
}
if (-not $svc) {
    throw 'No PostgreSQL service found. Reinstall with .\scripts\windows\install.ps1 (it now asks for a password).'
}

# The service command line holds the binary folder and the data folder: ... pg_ctl.exe runservice -N "name" -D "C:\...\data" -w
$pathName = $svc.PathName
$exe = ($pathName -replace '^"([^"]+)".*$', '$1')
$binDir = Split-Path $exe -Parent
if ($pathName -match '-D\s+"([^"]+)"') { $dataDir = $Matches[1] }
elseif ($pathName -match '-D\s+(\S+)') { $dataDir = $Matches[1] }
else { throw "Could not find the data folder in the service command line: $pathName" }

$hba = Join-Path $dataDir 'pg_hba.conf'
$psql = Join-Path $binDir 'psql.exe'
if (-not (Test-Path $hba)) { throw "pg_hba.conf not found at $hba" }
if (-not (Test-Path $psql)) { throw "psql.exe not found at $psql" }

Write-Host "Service:   $($svc.Name)"
Write-Host "Data:      $dataDir"

$secure1 = Read-Host -AsSecureString "New password for '$Superuser'"
$secure2 = Read-Host -AsSecureString 'Type it again'
$plain1 = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure1))
$plain2 = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure2))
if (-not $plain1) { throw 'Password cannot be empty.' }
if ($plain1 -ne $plain2) { throw 'The two passwords do not match.' }

$backup = "$hba.mixlab-backup"
Copy-Item $hba $backup -Force
try {
    $trust = @(
        '# Temporary, written by reset-pg-password.ps1. The original is restored automatically.',
        'host    all    all    127.0.0.1/32    trust',
        'host    all    all    ::1/128         trust'
    )
    Set-Content -Path $hba -Value $trust -Encoding ASCII
    Restart-Service -Name $svc.Name
    Start-Sleep -Seconds 2

    $escaped = $plain1.Replace("'", "''")
    $sqlText = "ALTER USER `"$Superuser`" WITH PASSWORD '$escaped';"
    & $psql -h 127.0.0.1 -U $Superuser -d postgres -w -v ON_ERROR_STOP=1 -c $sqlText | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'psql could not set the password.' }
    Write-Host "Password for '$Superuser' updated." -ForegroundColor Green
} finally {
    Copy-Item $backup $hba -Force
    Restart-Service -Name $svc.Name
    Write-Host 'Original pg_hba.conf restored and PostgreSQL restarted.'
}

Write-Host 'Next: .\scripts\windows\setup-db.ps1 (in a normal PowerShell window) and enter this password.'
