#!/usr/bin/env bash
# Capture a dashboard-playback demo GIF from the running stack.
# Run AFTER `docker compose up` is live and the agent is deciding.
#
#   scripts/capture_demo_gif.sh [output.gif]
#
# Env overrides: DURATION, INTERVAL, SPEEDUP, WIDTH, HEIGHT
set -euo pipefail

cd "$(dirname "$0")/.."

output_path="${1:-artifacts/doomma-demo.gif}"
duration="${DURATION:-90}"
interval="${INTERVAL:-1.0}"
speedup="${SPEEDUP:-8.0}"
width="${WIDTH:-1600}"
height="${HEIGHT:-900}"
tmp_output="/tmp/doomma-demo.gif"

mkdir -p "$(dirname "$output_path")"

docker compose exec -T agent python -m doomma.tools.demo_capture \
  --duration "$duration" \
  --interval "$interval" \
  --speedup "$speedup" \
  --width "$width" \
  --height "$height" \
  --output "$tmp_output"

container_id="$(docker compose ps -q agent)"
docker cp "$container_id:$tmp_output" "$output_path"

printf 'wrote %s\n' "$output_path"
