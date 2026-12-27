#!/bin/bash
# Bakes world.bin twice from the live cache (must be byte-identical), re-exports encounter cmaps from that cache
# and runs test_world_static strictly against the re-export. Set OSRS_WORLD_CMAP_DIR to a directory of shipped
# cmaps to require a second comparison against them (b238 differences are reported, not gated).
#   ocean/osrs/tools/world_check.sh <live_cache> <refs_dir> <out_dir>
# Reference directories and revisions for this bake:
#   openrune-server db69cb0c1e897e39c236250706daca1333e36d88 (including .data/raw-cache)
#   shortest-path   4fd7d4a220c06781145dd7ba21e9a1e46ed0fc27
#   lostcity-content 65b754f768b79b941b21b2a1eb3b0d1ecae3cdfe (including **/configs/*.npc)
# CFLAGS_EXTRA / LDLIBS_EXTRA reach the compiler.
set -euo pipefail
cache=${1:?expected live cache}
refs=${2:?expected references directory}
out=${3:?expected output directory}
[[ $cache = /* ]] || cache=$PWD/$cache
[[ $refs = /* ]] || refs=$PWD/$refs
[[ $out = /* ]] || out=$PWD/$out
if [[ ${OSRS_WORLD_CMAP_DIR+x} ]]; then
  [[ -d $OSRS_WORLD_CMAP_DIR ]] || { echo "world_check: expected a directory for OSRS_WORLD_CMAP_DIR: $OSRS_WORLD_CMAP_DIR" >&2; exit 1; }
  [[ $OSRS_WORLD_CMAP_DIR = /* ]] || OSRS_WORLD_CMAP_DIR=$PWD/$OSRS_WORLD_CMAP_DIR
fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
mkdir -p "$out/a" "$out/b" "$out/live_cmaps"
cc -std=c11 -O2 -fwrapv -D_DEFAULT_SOURCE -I. ${CFLAGS_EXTRA:-} -o "$out/osrs_export" ocean/osrs/tools/osrs_export.c -lz ${LDLIBS_EXTRA:--lbz2} -lm
bake() {
  "$out/osrs_export" "$cache" "$1" world "$refs/openrune-server" "$refs/shortest-path" ocean/osrs/tools/world_npc_exclude.tsv ocean/osrs/tools/world_npc_respawn_wiki.tsv \
    ocean/osrs/tools/world_loc_keep.tsv ocean/osrs/tools/world_obj_fix.tsv ocean/osrs/tools/world_loc_drop.tsv "$refs/lostcity-content" ocean/osrs/tools/world_npc_move.tsv \
    ocean/osrs/tools/world_npc_moverestrict.tsv ocean/osrs/tools/world_def_order.tsv ocean/osrs/tools/world_edge_fix.tsv \
    > "$1/bake.log" 2> "$1/bake.err" || {
      local rc=$?
      cat "$1/bake.err" >&2
      return "$rc"
    }
}
TIMEFORMAT='bake seconds %3R'
time bake "$out/a"
bake "$out/b"
cat "$out/a/bake.log"
cmp "$out/a/world.bin" "$out/b/world.bin"
echo "world.bin byte-identical across two bakes"
x() { "$out/osrs_export" "$cache" "$out/live_cmaps" collision "$@" > /dev/null; }
x zulrah 35,47 35,48
x inferno 35,83
x colosseum 28,48
x wilderness 44,48 56,62
for t in guardian:64,87 ezekiel:63,86 dagonhai:63,87 moia:63,88 bork:65,87 dreadnoth:65,88 xarth:65,86; do
  x "tfa_${t%%:*}" "${t#*:}"
done
x tfa_ocellus 64,87 64,88 plane=1
x tfa_nexus 64,87 plane=2
cc -std=gnu11 -O2 -I. -Isrc -o "$out/test_world_static" ocean/osrs/tests/test_world_static.c -lm
echo "== against cmaps re-exported from the live cache"
OSRS_WORLD_BIN="$out/a/world.bin" OSRS_WORLD_CMAP_DIR="$out/live_cmaps" OSRS_WORLD_CMAP_STRICT=1 "$out/test_world_static"
if [[ ${OSRS_WORLD_CMAP_DIR+x} ]]; then
  echo "== against shipped cmaps in $OSRS_WORLD_CMAP_DIR"
  OSRS_WORLD_BIN="$out/a/world.bin" "$out/test_world_static"
fi
