# OSRS world

Multiplayer RL environment with a local, read-only spectator. From the repository root:

```bash
./build.sh osrs_world                     # Linux, CUDA, clang++
./puffer train
./puffer eval MODEL.bin --headless --base.eval_episodes=256 --base.eval_agents=256 --vec.num_buffers=1 --vec.num_threads=1 --env.life_ticks=500000

./build.sh osrs_world --cpu               # Spectator only, macOS or Linux; needs zlib and bzip2 headers
./ocean/osrs/tools/world_view.sh --checkpoint MODEL.bin --agents 256
```

`bash ocean/osrs/tests/run_suite.sh test_world_quest` runs a world test without building the trainer. On first use, tests download the generated tables and, when needed, `world.bin` from the asset release. Only the spectator needs the viewer archive; the first CPU build additionally downloads Raylib 5.5 and moves roughly 170 MB of assets and tools. For offline builds, put the archives listed in `ocean/osrs_world/*_assets.json` in `OSRS_ASSET_DOWNLOAD_DIR` and pre-place `raylib-5.5_macos` or `raylib-5.5_linux_amd64` in the repository root to skip Raylib's download.

Builds use installed tables, not edits under `ocean/osrs/tools/`. Regenerate before testing. For quests, run `ocean/osrs/tools/gen_osrs_quests.sh CACHE ocean/osrs/world/gen/quests`. For skills, run `ocean/osrs/tools/skill_check.sh --update CACHE WORLD_BIN OUT`. Keep stable IDs in Git.

`ocean/osrs/tools/world_regen.sh CACHE REFS OUT` rebuilds all tables in place and writes `OUT/world.bin`. Use cache build 241 and the references pinned in `world_check.sh` and `gen_world_npcs.py`. Set `OSRS_WORLD_BIN=OUT/world.bin` to test that world. `OSRS_ASSET_SETUP_FORCE=1` replaces local tables with the release copy.

# OSRS encounters

## Build

```bash
./build.sh osrs_colosseum
./build.sh osrs_inferno
```

## Train and eval

```bash
./puffer train osrs_colosseum
./puffer eval osrs_colosseum
./puffer eval osrs_colosseum --load-model-path=checkpoints/osrs_colosseum/model.bin
./puffer sweep osrs_inferno
```

## Tests

```bash
cc -std=c11 -O2 -I. -o /tmp/t ocean/osrs/tests/test_colosseum_golden.c -lm && /tmp/t
```
