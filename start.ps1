# Spatial3D launcher (Windows). Usage: .\start.ps1
# Only launches. Runs setup.ps1 first if the venv is missing or requirements.lock changed since setup.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$want = (Get-FileHash requirements.lock -Algorithm SHA256).Hash
$have = if (Test-Path .venv\.lock-hash) { (Get-Content .venv\.lock-hash -Raw).Trim() } else { '' }
if (-not (Test-Path .venv\Scripts\python.exe) -or $have -ne $want) {
  Write-Host "Dependencies missing or changed - running setup.ps1 first."
  & "$PSScriptRoot\setup.ps1"
}
$h = if ($env:SPATIAL3D_HOST) { $env:SPATIAL3D_HOST } else { '127.0.0.1' }
$p = if ($env:SPATIAL3D_PORT) { $env:SPATIAL3D_PORT } else { '8765' }
$loopback = @('127.0.0.1', 'localhost', '::1')
if ($loopback -notcontains $h) {
  if ($env:SPATIAL3D_ALLOW_LAN -ne '1') {
    Write-Error "Refusing to listen on '$h': the app has no login and must stay on this PC. Set SPATIAL3D_ALLOW_LAN=1 (and SPATIAL3D_ALLOWED_HOSTS) only on a network you fully trust."
    exit 1
  }
  Write-Warning "Listening on $h WITHOUT authentication - anyone who can reach this port can control the app."
}
Write-Host "Spatial3D -> http://${h}:${p}"
& .\.venv\Scripts\python -m uvicorn spatial3d.app:app --host $h --port $p --workers 1
