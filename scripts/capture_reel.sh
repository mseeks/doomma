#!/usr/bin/env bash
set -euo pipefail

# Capture the vertical /reel view and render the LinkedIn MP4.
# Run AFTER `docker compose up` is live and the agent is deciding.
#
#   scripts/capture_reel.sh [output.mp4]
#
# Env overrides: DURATION, SPEEDUP, FPS, WIDTH, HEIGHT, BUMPER, SETTLE_MS,
#                MINTERPOLATE=1, NO_AUDIO=1, KEEP_WORK=1

cd "$(dirname "$0")/.."

output_path="${1:-artifacts/doomma-linkedin.mp4}"
duration="${DURATION:-240}"
speedup="${SPEEDUP:-10}"
fps="${FPS:-30}"
width="${WIDTH:-1080}"
height="${HEIGHT:-1920}"
bumper="${BUMPER:-2.0}"
settle_ms="${SETTLE_MS:-1800}"
venv="artifacts/.capture-venv"

if [[ ! -x "$venv/bin/python" ]]; then
  # Prefer a stable interpreter; some systems ship a python3 (e.g. 3.14) whose
  # ensurepip is broken in venvs.
  py=""
  for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    command -v "$cand" >/dev/null 2>&1 && { py="$cand"; break; }
  done
  "$py" -m venv "$venv"
fi

"$venv/bin/python" -m pip show playwright >/dev/null 2>&1 || {
  "$venv/bin/python" -m pip install -U pip
  "$venv/bin/python" -m pip install playwright numpy
}
"$venv/bin/python" -m pip show numpy >/dev/null 2>&1 || "$venv/bin/python" -m pip install numpy

# Idempotent; uses the cached browser if already installed.
"$venv/bin/python" -m playwright install chromium >/dev/null

extra_args=()
[[ "${EPISODE:-0}" == "1" ]] && extra_args+=(--episode)
[[ "${REBUILD:-0}" == "1" ]] && extra_args+=(--rebuild)
[[ "${MINTERPOLATE:-0}" == "1" ]] && extra_args+=(--minterpolate)
[[ "${NO_AUDIO:-0}" == "1" ]] && extra_args+=(--no-audio)
[[ "${KEEP_WORK:-0}" == "1" ]] && extra_args+=(--keep-work)

"$venv/bin/python" scripts/capture_reel.py \
  --output "$output_path" \
  --duration "$duration" \
  --speedup "$speedup" \
  --fps "$fps" \
  --width "$width" \
  --height "$height" \
  --bumper-seconds "$bumper" \
  --settle-ms "$settle_ms" \
  --max-duration "${MAX_DURATION:-600}" \
  ${extra_args[@]+"${extra_args[@]}"}

printf 'wrote %s\n' "$output_path"
