#!/bin/bash
# Regenerates ocean/osrs/world/gen/quests from the live cache and ocean/osrs/tools/quests/*.qst.
#   ocean/osrs/tools/gen_osrs_quests.sh <live_cache> <out_dir>
# Use CFLAGS_EXTRA and LDLIBS_EXTRA for a nonstandard bzip2 installation.
set -euo pipefail
cache=${1:?expected live cache}
out=${2:?expected output directory}
[[ $cache = /* ]] || cache=$PWD/$cache
[[ $out = /* ]] || out=$PWD/$out
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
mkdir -p "$out"
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT
cc -std=c11 -O2 -Wall -Wextra -Wno-unused-function -Wno-sign-compare -Wno-missing-field-initializers -D_DEFAULT_SOURCE -I. ${CFLAGS_EXTRA:-} \
  -o "$bin" ocean/osrs/tools/gen_osrs_quests.c -lz ${LDLIBS_EXTRA:--lbz2} -lm
"$bin" "$cache" "$out" ocean/osrs/tools/quests/*.qst
