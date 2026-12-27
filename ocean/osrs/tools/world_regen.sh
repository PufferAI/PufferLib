#!/bin/bash
# Build every packaged world table from source and write <out_dir>/world.bin.
#   ocean/osrs/tools/world_regen.sh <live_cache> <refs_dir> <out_dir>
# Stable quest, loc and NPC IDs are inputs as well as outputs. Keep their ledgers across regenerations.
set -euo pipefail
cache=${1:?expected live cache}
refs=${2:?expected references directory}
out=${3:?expected output directory}
[[ $cache = /* ]] || cache=$PWD/$cache
[[ $refs = /* ]] || refs=$PWD/$refs
[[ $out = /* ]] || out=$PWD/$out
if [[ ${OSRS_WORLD_CMAP_DIR-} && $OSRS_WORLD_CMAP_DIR != /* ]]; then
  export OSRS_WORLD_CMAP_DIR=$PWD/$OSRS_WORLD_CMAP_DIR
fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
osrs=ocean/osrs
tools=$osrs/tools
gen=$osrs/world/gen
python3 "$tools/gen_world_npcs.py" --check-refs "$refs"
mkdir -p "$out"
generate() {
  local name=$1
  shift
  cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. ${CFLAGS_EXTRA:-} -o "$out/$name" "$tools/$name.c" -lz ${LDLIBS_EXTRA:--lbz2} -lm
  "$out/$name" "$@"
}

# Do not let an interrupted regeneration look like a complete installed set.
echo regenerating > "$gen/.tables-sha256"
generate gen_osrs_xp_table "$osrs/osrs_xp_table_generated.h"
generate gen_osrs_obj_table "$cache" "$osrs/osrs_obj_table_generated.h" "$osrs/osrs_obj_names_generated.h" "$tools/combat_data/ranged_statreq.tsv"
generate gen_world_construction "$cache" "$tools/construction" "$gen/construction_generated.h"
generate gen_world_market "$cache" "$tools/world_market" "$gen/world_market_generated.h" "$gen/world_shop_generated.h"
"$tools/world_check.sh" "$cache" "$refs" "$out/check"
cp "$out/check/a/world.bin" "$out/world.bin"
cp "$out/check/a/world_def_order.tsv" "$tools/world_def_order.tsv"
"$tools/gen_osrs_quests.sh" "$cache" "$gen/quests"
"$tools/gen_world_npcs.sh" "$cache" "$out/world.bin" "$refs" "$out/npcs"
cp "$out"/npcs/{npc_defs,npc_names,drops,npc_rules}_generated.h "$gen/"
"$tools/skill_check.sh" --update "$cache" "$out/world.bin" "$out/skill"
generate gen_world_env_tables "$cache" "$out/world.bin" "$tools/world_env" "$tools/skill_data/shear.tsv" "$tools/slayer/superiors.tsv" "$gen/world_env_tables_generated.h" "$tools/world_npc_row_order.tsv"
generate gen_world_econ "$cache" "$out/world.bin" "$tools/world_econ" "$tools/skill_data/wiki_npc_ids.tsv" "$gen/world_econ_generated.h"
generate gen_world_slayer "$cache" "$out/world.bin" "$tools/slayer" "$gen/slayer_generated.h"
python3 "$tools/gen_world_charges.py"
python3 "$tools/gen_world_jewellery.py"
python3 "$tools/gen_world_skill_anims.py" gen
python3 "$tools/gen_world_combat_data.py"
python3 "$tools/gen_world_combat_anims.py" gen
# Record the same release baseline as an install, including after local edits.
python3 "$osrs/scripts/osrs_asset_manifest.py" archive-tsv ocean/osrs_world/tables_assets.json |
  cut -f3 > "$gen/.tables-sha256"
