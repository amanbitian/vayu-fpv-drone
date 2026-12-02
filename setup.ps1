# Spatial3D setup (Windows). Creates .venv and installs the pinned, known-good dependency set.
# Usage: .\setup.ps1            core app
#        .\setup.ps1 -WithRL    also PyTorch (CPU) for the AI-training tab
param([switch]$WithRL)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) {
  Write-Host "Creating .venv ..."
  py -m venv .venv
}
Write-Host "Installing pinned dependencies from requirements.lock ..."
& .\.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.lock
if ($LASTEXITCODE -ne 0) { throw "pip install failed (exit $LASTEXITCODE)" }
if ($WithRL) {
  Write-Host "Installing PyTorch (CPU) ..."
  & .\.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements-rl.lock --index-url https://download.pytorch.org/whl/cpu
  if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed (exit $LASTEXITCODE)" }
}
(Get-FileHash requirements.lock -Algorithm SHA256).Hash | Set-Content -Encoding ascii .venv\.lock-hash
Write-Host "Setup complete. Start the app with .\start.ps1"
