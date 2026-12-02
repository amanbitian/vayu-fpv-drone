#!/usr/bin/env bash
# Spatial3D launcher (Linux/macOS). Only launches; runs setup.sh if the venv is missing or the lock changed.
set -euo pipefail
cd "$(dirname "$0")"
WANT="$(sha256sum requirements.lock | cut -d' ' -f1)"
HAVE="$(cat .venv/.lock-hash 2>/dev/null || true)"
if [ ! -x .venv/bin/python ] || [ "$WANT" != "$HAVE" ]; then
  echo "Dependencies missing or changed - running setup.sh first."
  ./setup.sh
fi
HOST="${SPATIAL3D_HOST:-127.0.0.1}"
PORT="${SPATIAL3D_PORT:-8765}"
case "$HOST" in
  127.0.0.1|localhost|::1) ;;
  *)
    if [ "${SPATIAL3D_ALLOW_LAN:-}" != "1" ]; then
      echo "Refusing to listen on '$HOST': the app has no login and must stay on this machine." >&2
      echo "Set SPATIAL3D_ALLOW_LAN=1 (and SPATIAL3D_ALLOWED_HOSTS) only on a network you fully trust." >&2
      exit 1
    fi
    echo "WARNING: listening on $HOST WITHOUT authentication." >&2 ;;
esac
echo "Spatial3D -> http://$HOST:$PORT"
exec .venv/bin/python -m uvicorn spatial3d.app:app --host "$HOST" --port "$PORT" --workers 1
