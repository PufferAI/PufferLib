#!/bin/bash
# world_view_check.sh OUT_DIR [viewer args]: builds the open-world viewer and runs its headless tour under xvfb.
# Writes one PNG per tour stop and per watch scene (a live World, scripted policy) into OUT_DIR and prints bake, streaming,
# frame time and memory per stop, the walk hitch gate and the viewer per-tick cost.
set -euo pipefail
if [[ -z ${1:-} ]]; then
  echo "usage: $0 OUT_DIR [viewer args]" >&2
  exit 2
fi
command -v xvfb-run >/dev/null || { echo "world_view_check: xvfb-run is required" >&2; exit 1; }
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
shift
exec xvfb-run -a -s "-screen 0 1240x840x24" "$(dirname "$0")/world_view.sh" --out "$out" "$@"
