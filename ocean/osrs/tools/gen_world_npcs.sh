#!/bin/bash
# Regenerates {npc_defs,npc_names,drops,npc_rules}_generated.h in OUT_DIR using local references and the tracked wiki snapshot.
#   ocean/osrs/tools/gen_world_npcs.sh <live_cache> <world.bin> <refs_dir> <out_dir>
set -euo pipefail
cache=${1:?expected live cache}
world=${2:?expected world.bin}
refs=${3:?expected references directory}
out=${4:?expected output directory}
[[ $cache = /* ]] || cache=$PWD/$cache
[[ $world = /* ]] || world=$PWD/$world
[[ $refs = /* ]] || refs=$PWD/$refs
[[ $out = /* ]] || out=$PWD/$out
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
python3 ocean/osrs/tools/gen_world_npcs.py --check-refs "$refs"
mkdir -p "$out"
cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. ${CFLAGS_EXTRA:-} -o "$out/dump_world_npc_cache" ocean/osrs/tools/dump_world_npc_cache.c -lz ${LDLIBS_EXTRA:--lbz2} -lm
"$out/dump_world_npc_cache" "$cache" "$world" ocean/osrs/tools/slayer/superiors.tsv "$out/npcs.tsv" "$out/objs.tsv"
GEN_WORLD_NPCS_STRICT=${GEN_WORLD_NPCS_STRICT:-1} python3 ocean/osrs/tools/gen_world_npcs.py "$out/npcs.tsv" "$out/objs.tsv" \
  "$refs" "$out" "$out/report.txt"
