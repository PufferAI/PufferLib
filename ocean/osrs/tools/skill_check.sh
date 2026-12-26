#!/bin/bash
# Test freshly generated skill tables. By default write them to <out_dir>/gen and fail on drift.
#   ocean/osrs/tools/skill_check.sh [--update] <live_cache> <world.bin> <out_dir>
# --update installs the generated tables only after the checks pass.
set -euo pipefail
update=0
if [[ ${1-} == --update ]]; then
  update=1
  shift
fi
cache=${1:?expected live cache}
world=${2:?expected world.bin}
out=${3:?expected output directory}
[[ $cache = /* ]] || cache=$PWD/$cache
[[ $world = /* ]] || world=$PWD/$world
[[ $out = /* ]] || out=$PWD/$out
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
gen=ocean/osrs/world/gen
dest="$out/gen"
if (( update )); then dest=$gen; fi
mkdir -p "$out" "$dest"
stage=$(mktemp -d "$dest/.skill.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/cache" "$stage/$gen"
cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. ${CFLAGS_EXTRA:-} -o "$out/skill_cache_dump" ocean/osrs/tools/skill_cache_dump.c -lz ${LDLIBS_EXTRA:--lbz2} -lm
"$out/skill_cache_dump" "$cache" "$world" "$stage/cache"
python3 ocean/osrs/tools/gen_skill_data.py ocean/osrs/tools/skill_data "$stage/cache" "$stage/$gen"
# Spell graphics are indexed by skill row, including when a non-spell insertion shifts the spell rows.
python3 ocean/osrs/tools/gen_world_combat_gfx.py gen --dir "$stage/$gen"

files=("$stage/$gen"/{skill_tables_generated.h,skill_nodes_generated.h,skill_rows.tsv,combat_gfx_generated.h})
drift=0
for f in "${files[@]}"; do
  [[ -s $f ]] || { echo "skill_check: missing or empty $f" >&2; exit 1; }
  if (( update )) && [[ ! -e $gen/${f##*/} ]]; then
    drift=1
    continue
  fi
  if cmp "$f" "$gen/${f##*/}"; then
    continue
  else
    rc=$?
    (( rc == 1 )) || exit "$rc"
  fi
  echo "skill_check: ${f##*/} differs from the installed copy"
  drift=1
done
cc -std=c11 -O2 -Wall -Wextra -D_DEFAULT_SOURCE -I"$stage" -I. -o "$out/test_skill_data" ocean/osrs/tests/test_skill_data.c -lm
OSRS_WORLD_BIN="$world" "$out/test_skill_data"
printf '#include <ocean/osrs/world/gen/skill_tables_generated.h>\n#include <ocean/osrs/world/gen/skill_nodes_generated.h>\n' |
  g++ -std=c++17 -fsyntax-only -Wall -x c++ -I"$stage" -I. -
if (( ! update || drift )); then mv "${files[@]}" "$dest/"; fi
if (( ! update )); then exit "$drift"; fi
