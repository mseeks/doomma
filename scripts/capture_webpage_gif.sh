#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

output_path="${1:-artifacts/doomma-web-demo.gif}"
duration="${DURATION:-90}"
capture_fps="${CAPTURE_FPS:-2}"
speedup="${SPEEDUP:-6}"
width="${WIDTH:-1600}"
height="${HEIGHT:-900}"
venv="artifacts/.capture-venv"

if [[ ! -x "$venv/bin/python" ]]; then
  python3 -m venv "$venv"
fi

"$venv/bin/python" -m pip show playwright >/dev/null 2>&1 || {
  "$venv/bin/python" -m pip install -U pip
  "$venv/bin/python" -m pip install playwright
}

# Idempotent; uses the cached browser if already installed.
"$venv/bin/python" -m playwright install chromium >/dev/null

"$venv/bin/python" scripts/capture_webpage_gif.py \
  --output "$output_path" \
  --duration "$duration" \
  --capture-fps "$capture_fps" \
  --speedup "$speedup" \
  --width "$width" \
  --height "$height"

printf 'wrote %s\n' "$output_path"
