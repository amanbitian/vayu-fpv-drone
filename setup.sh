#!/usr/bin/env bash
# Spatial3D setup (Linux/macOS): creates .venv and installs the pinned dependency set.
# Usage: ./setup.sh [--with-rl]
# Note: requirements.lock was verified on Windows / Python 3.14; on Linux the same versions are expected
# to install but this path has not been run on this project's test machine.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.lock
if [ "${1:-}" = "--with-rl" ]; then
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements-rl.lock --index-url https://download.pytorch.org/whl/cpu
fi
sha256sum requirements.lock | cut -d' ' -f1 > .venv/.lock-hash
echo "Setup complete. Start the app with ./start.sh"
