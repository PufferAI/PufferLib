#!/bin/bash
# Read-only world inspector (macOS + Linux).
#   ./ocean/osrs/tools/world_view.sh --spectate
#   ./ocean/osrs/tools/world_view.sh --checkpoint /path/to/ckpt.bin --agents 64 --worlds 2 --skip-ticks 10000
#   ./ocean/osrs/tools/world_view_check.sh OUT_DIR    # headless tour under Xvfb
set -euo pipefail

cd "$(dirname "$0")/../../.."
rebuild=
build_only=
world=${OSRS_WORLD_BIN:-}
args=()
for arg in "$@"; do
  if [ "$arg" = "--rebuild" ]; then
    rebuild=-B
  elif [ "$arg" = --build-only ]; then
    build_only=1
  else
    if [ "$arg" = --world ]; then world=explicit; fi
    args+=("$arg")
  fi
done

case $(uname -s) in
  Darwin)
    raylib=raylib-5.5_macos
    libs="-framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL -framework Accelerate"
    ;;
  Linux)
    raylib=raylib-5.5_linux_amd64
    libs="-lGL -ldl"
    ;;
  *) echo "world_view: expected macOS or Linux" >&2; exit 1 ;;
esac
export RAYLIB_INC=${RAYLIB_INC:-$raylib/include} RAYLIB_LIB=${RAYLIB_LIB:-$raylib/lib}
if [[ ! -r $RAYLIB_INC/raylib.h || ! -r $RAYLIB_LIB/libraylib.a ]]; then
  echo "world_view: need $RAYLIB_INC/raylib.h and $RAYLIB_LIB/libraylib.a (run ./build.sh osrs_world --cpu, or set RAYLIB_INC and RAYLIB_LIB)" >&2
  exit 1
fi

python3 ocean/osrs/scripts/world_tables.py
if [ -z "$world" ]; then
  OSRS_ASSET_MANIFEST=ocean/osrs_world/world_assets.json bash ocean/osrs/scripts/setup-data.sh
fi
if [ -z "${OSRS_ASSET_ROOT:-}" ]; then
  export OSRS_ASSET_ROOT="$PWD/ocean/osrs/data/world-viewer"
  OSRS_ASSET_MANIFEST=ocean/osrs_world/viewer_assets.json OSRS_DATA_DIR="$OSRS_ASSET_ROOT" bash ocean/osrs/scripts/setup-data.sh
fi
export OSRS_LIVE_CACHE=${OSRS_LIVE_CACHE:-$OSRS_ASSET_ROOT/cache}

# Cache by checkout and toolchain. The compiler tracks included headers via -MMD.
build=build/osrs_world_view
mkdir -p "$build"
bin=$build/world_view
flags=$(printf '%q ' "${CC:-cc}" "${CPPFLAGS:-}" "${CFLAGS:-}" "${LDFLAGS:-}" \
    "${BZ2_INC:-}" "$RAYLIB_INC" "$RAYLIB_LIB" "$libs")
if [[ ! -f $build/flags || $(<"$build/flags") != "$flags" ]]; then
  printf '%s\n' "$flags" > "$build/flags"
fi
if [[ $RAYLIB_LIB/libraylib.a -nt $bin ]]; then rebuild=-B; fi
make -s -j2 $rebuild -f - build="$build" libs="$libs" <<'MAKE'
.DELETE_ON_ERROR:
objects := $(build)/world_render_main.o $(build)/world_render_bake.o
$(build)/world_view: $(objects)
	$(CC) $(LDFLAGS) -o $@ $^ "$$RAYLIB_LIB/libraylib.a" $(libs) -lz -lbz2 -lm -lpthread

$(build)/%.o: ocean/osrs/world/%.c ocean/osrs/tools/world_view.sh $(build)/flags
	$(CC) -std=gnu11 -O2 -D_DEFAULT_SOURCE -DPLATFORM_DESKTOP -I. -Isrc -I"$$RAYLIB_INC" \
	    $${BZ2_INC:+-I"$$BZ2_INC"} $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

-include $(objects:.o=.d)
MAKE
if [ "$build_only" ]; then exit 0; fi
if [ ${#args[@]} -eq 0 ]; then
  args=(--spectate)
fi
exec "$bin" "${args[@]}"
