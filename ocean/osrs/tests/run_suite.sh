#!/usr/bin/env bash
# Builds and runs every ocean/osrs/tests/test_*.c (cc -std=gnu11 -O2 -I. -Isrc ... -lm -lpthread, cwd = repo root; gnu11 so glibc exposes clock_gettime).
# RAYLIB_INC=<dir> / RAYLIB_LIB=<dir> add the raylib headers / link libraylib (the model and render tests need them).
# test_world_env on macOS uses OMP_PREFIX (default: brew --prefix libomp).
#   ocean/osrs/tests/run_suite.sh [-j JOBS] [-t TIMEOUT_SECONDS] [test_name ...]
# One line per variant on stdout: PASS|FAIL|BUILD name seconds. Logs and statuses go to
# $OUT or a fresh directory printed on stderr. Concurrent runs need distinct output directories.
set -eu -o pipefail
JOBS=4
TIMEOUT=900
while getopts "j:t:" opt; do
  if [[ $opt == '?' ]]; then exit 2; fi
  if [[ ! $OPTARG =~ ^[1-9][0-9]*$ ]] || ! [ "$OPTARG" -le 2147483647 ]; then
    echo "-$opt must be a positive integer no greater than 2147483647" >&2
    exit 2
  fi
  case $opt in
    j) JOBS=$OPTARG ;;
    t) TIMEOUT=$OPTARG ;;
  esac
done
shift $((OPTIND - 1))
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export TIMEOUT
export platform=$(uname -s)

if [ $# -gt 0 ]; then
  names=("$@")
else
  names=()
  for f in ocean/osrs/tests/test_*.c; do
    n=${f##*/}
    names+=("${n%.c}")
  done
fi

seen=" "
tables=0
world=0
for n in "${names[@]}"; do
  if [[ ! $n =~ ^test_[a-zA-Z0-9_]+$ || ! -f ocean/osrs/tests/$n.c ]]; then
    echo "Unknown test: $n" >&2
    exit 2
  fi
  if [[ $seen == *" $n "* ]]; then
    echo "Duplicate test: $n" >&2
    exit 2
  fi
  seen+="$n "
  case "$n" in
    test_osrs_obj_table|test_osrs_skills|test_quest_data|test_world_life|test_world_market|test_world_npc_data|test_world_policy_cpu|test_world_shop|test_world_trade) tables=1 ;;
    test_world_*|test_skill_data) tables=1; world=1 ;;
  esac
done

if ((tables)); then python3 ocean/osrs/scripts/world_tables.py; fi
if ((world)) && [[ -z ${OSRS_WORLD_BIN:-} ]]; then
  export OSRS_WORLD_BIN="$PWD/ocean/osrs/data/world.bin"
  OSRS_ASSET_MANIFEST=ocean/osrs_world/world_assets.json OSRS_DATA_DIR="${OSRS_WORLD_BIN%/*}" bash ocean/osrs/scripts/setup-data.sh
fi

if command -v timeout >/dev/null; then
  timer=timeout
elif command -v gtimeout >/dev/null; then
  timer=gtimeout
else
  echo "Missing timeout or gtimeout (install coreutils)" >&2
  exit 1
fi
export timer
if [[ -n ${OUT:-} ]]; then
  mkdir -p -- "$OUT"
  mkdir -- "$OUT/.osrs-suite.lock"
  trap 'rmdir -- "$OUT/.osrs-suite.lock"' EXIT
else
  OUT=$(mktemp -d "${TMPDIR:-/tmp}/osrs-suite.XXXXXX")
  echo "Suite output: $OUT" >&2
fi
export OUT

# Clear and count only this invocation's results, even when reusing an existing OUT.
export topologies="INFERNO ZULRAH COLOSSEUM NH_PVP"
statuses=()
for n in "${names[@]}"; do
  if [ "$n" = test_encounter_route_topology_setup ]; then
    for t in $topologies; do statuses+=("$OUT/${n}_$t.status"); done
  else
    statuses+=("$OUT/$n.status")
  fi
done
rm -f -- "${statuses[@]}"

run_variant() { # label source defines...
  label=$1; src=$2; shift 2
  start=$(date +%s)
  flags=(-std=gnu11 -O2 -I. -Isrc)
  libs=(-lm -lpthread)
  if [[ $src == test_world_policy_cpu && $platform == Darwin ]]; then
    libs+=(-framework Accelerate)
  fi
  if [ -n "${RAYLIB_INC:-}" ]; then flags+=("-I$RAYLIB_INC"); fi
  if [ -n "${RAYLIB_LIB:-}" ]; then
    libs=("-L$RAYLIB_LIB" "-Wl,-rpath,$RAYLIB_LIB" -lraylib "${libs[@]}")
    if [[ $platform == Darwin ]]; then
      libs+=(-framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL)
    else
      libs+=(-lGL -lX11 -ldl -lrt)
    fi
  fi
  if ! cc "${flags[@]}" "$@" -o "$OUT/$label" "ocean/osrs/tests/$src.c" "${libs[@]}" >"$OUT/$label.build.log" 2>&1; then
    echo "BUILD $label $(( $(date +%s) - start ))" | tee "$OUT/$label.status"
    return
  fi
  if "$timer" "$TIMEOUT" "$OUT/$label" >"$OUT/$label.log" 2>&1; then
    echo "PASS $label $(( $(date +%s) - start ))" | tee "$OUT/$label.status"
  else
    rc=$?
    echo "FAIL $label $(( $(date +%s) - start )) rc=$rc" | tee "$OUT/$label.status"
  fi
}
export -f run_variant

run_one() {
  n=$1
  if [ "$n" = test_encounter_route_topology_setup ]; then
    for t in $topologies; do run_variant "${n}_$t" "$n" "-DTEST_ROUTE_TOPOLOGY_$t"; done
  elif [ "$n" = test_world_env ]; then
    if [[ $platform == Darwin ]]; then
      if [ -z "${OMP_PREFIX:-}" ]; then OMP_PREFIX=$(brew --prefix libomp); fi
      run_variant "$n" "$n" -Xclang -fopenmp "-I$OMP_PREFIX/include" "-L$OMP_PREFIX/lib" "-Wl,-rpath,$OMP_PREFIX/lib" -lomp
    else
      run_variant "$n" "$n" -fopenmp
    fi
  else
    run_variant "$n" "$n"
  fi
}
export -f run_one

printf '%s\n' "${names[@]}" | xargs -P "$JOBS" -n 1 "$BASH" -eu -o pipefail -c 'run_one "$1"' _
awk -v expected="${#statuses[@]}" '
  FNR != 1 {exit 1}
  {c[$1]++}
  END {
    for (k in c) printf "%s=%d ", k, c[k]
    print ""
    if (NR != expected || c["PASS"] != expected) exit 1
  }
' "${statuses[@]}"
