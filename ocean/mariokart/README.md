# Mario Kart Wii (`mariokart`) for PufferLib 5.0

Bit-exact Mario Kart Wii Time Trial environment powered by [BlueShell](https://github.com/Infatoshi/blueshell) (`0-ULP` verified across all 32 courses against lockstep Dolphin) wrapped as a native PufferLib 5.0 Ocean C environment with a real-time 3D Raylib cyber-telemetry visualizer and turnkey Dolphin verification tooling.

## Prerequisites

No Nintendo game files are distributed with PufferLib or BlueShell. Extract your own US Mario Kart Wii disc (`RMCE01`) to a local `DATA/files` directory (see BlueShell's `docs/setup.md`) and point `MKW_DISC_DIR` at it:

```bash
export MKW_DISC_DIR=/path/to/DATA/files
```

By default `./build.sh mariokart` clones `https://github.com/Infatoshi/blueshell.git` into `vendor/blueshell` and builds `out/lib/libblueshell.so`. To build against a local BlueShell checkout (for example, the 32-course parity + 312-dim discovery branch), set `BLUESHELL_DIR`:

```bash
export BLUESHELL_DIR=/path/to/blueshell
```

## Build and Train (PufferLib 5.0 Native CUDA)

```bash
# Single-course Time Trial (default: course=2, Mushroom Gorge)
./build.sh mariokart
./puffer train

# Multi-course generalization across all 32 Time Trial courses (course=-1)
./puffer train --env.course=-1 --vec.total_agents=512 --vec.num_threads=16

# Standalone CPU eval + 3D Raylib visualizer
./build.sh mariokart --cpu
./mariokart --headless --eval_episodes=10
```

Observation and action spaces match BlueShell's exact GameCube PAD mapping (`csrc/nn/mkw_pad.h`):

- **Action space (`MultiDiscrete`)**: `{15, 15, 6, 5}` (discovery build) or `{15, 15, 5, 3}` (base build) for `(stick_x, stick_y, button, dpad_trick)`.
- **Observation space (`float32`)**: `312` ego-frame features (24x7 6-class KCL + object-KCL + soft-wall lidar rays, 66 ego kinematics, 41 prev-action, 4 nearest moving hazards, 12 exploit-physics flags, 5 progress/item scalars) or `248` base ego features.

## 3D Raylib Cyber-Telemetry Viewer & Video Capture

Launch the interactive 3D Raylib viewer built directly from MKWii's live KCL + object-KCL meshes (road, offroad, boost pads, bouncy mushrooms, translucent magenta soft walls, floating KMP checkpoints, moving Goombas/hazards, 24-ray 3D ego lidar fan, GameCube pad widget, polar lidar radar, and track minimap):

```bash
./build.sh mariokart --cpu
./mariokart
```

Hotkeys: `1`–`4` camera modes (chase, low hero, chasm broadcast, tactical top-down), `R` toggle 24-ray 3D lidar, `G` toggle rival ghost, `H` toggle HUD, `P` pause, hold `Left Shift` to drive manually (`WASD` steer, `K` hop/drift, `J` mushroom, `I` trick).

To replay a policy or `.pad` tape against a translucent 3D rival ghost and record a deterministic 1280x720 60 fps MP4 (works headless via `xvfb-run`):

```bash
MKW_DISC_DIR=/path/to/DATA/files \
MKW_COURSE=2 \
MKW_START_FRAME=1940 \
MKW_REPLAY_PAD=/path/to/policy.pad \
MKW_GHOST_PAD=/path/to/baseline.pad \
MKW_CAM_SCRIPT=1 \
PUF_RECORD=out.mp4 \
xvfb-run -a -s "-screen 0 1280x720x24" ./mariokart
```

## Bridging and Verifying Policies in Real Dolphin (Zero Wii Mods)

Dolphin already ships both I/O channels needed by the policy with zero Wii game mods or Gecko codes:

- **Game state -> Policy**: Dolphin's built-in `MemoryWatcher` (`MemoryWatcher/Locations.txt` + Unix DGRAM socket) streams 48 live Wii RAM words per frame (position, velocity, rotation, speed, drift/boost/airtime/surface flags, checkpoint, lap, item count). `libblueshell.so` computes all 24 KCL lidar rays outside Dolphin from your extracted disc `course.kcl` and `course.kmp`.
- **Policy -> GameCube controller**: Dolphin's built-in named pipe (`Pipes/ctrl1`, configured via `ocean/mariokart/dolphin/GCPadNew.ini`) accepts exact GameCube stick and button states for Port 1.

Three workflows are included in `ocean/mariokart/dolphin/`:

### 1. Zero-Mod Stock Dolphin Verification (`.rkg` Ghost + `rksys.dat` + `.dtm` Movie)

No custom Dolphin build is required. Export a `.pad` tape from any PufferLib 5.0 policy and convert it into an official Mario Kart Wii `.rkg` ghost (injectable directly into your Wii save's `rksys.dat` so you can select **Watch Replay** or **Race Ghost** in stock Dolphin GUI) and/or a Dolphin 2512 `.dtm` Input Recording:

```bash
# 1. Export a bit-exact controller tape from PufferLib 5.0 (or puffer_dolphin.py --mode sim-check)
python ocean/mariokart/dolphin/puffer_dolphin.py \
    --weights checkpoints/mariokart/<run>/0000000000491520.bin \
    --course mg --det --mode sim-check --out-pad /tmp/puffer_eval.pad

# 2. Export official MKWii .rkg ghost, inject into stock Dolphin rksys.dat, and export .dtm
python ocean/mariokart/dolphin/export_ghost.py /tmp/puffer_eval.pad \
    --course mg \
    --rkg /tmp/puffer_mg.rkg \
    --inject-rksys ~/path/to/Wii/title/00010004/524d4345/data/rksys.dat \
    --dtm /tmp/puffer_mg.dtm --with-menu
```

Open completely unpatched stock Dolphin GUI, boot `RMCE01`, go to **Time Trials -> Mushroom Gorge -> Watch Replay / Race Ghost** to watch or race against your policy's PB ghost, or load `/tmp/puffer_mg.dtm` via **Movie -> Play Input Recording**.

### 2. Closed-Loop Driving in Stock Unpatched Dolphin (`--mode stock`)

Copy `ocean/mariokart/dolphin/GCPadNew.ini` into your Dolphin `Config/` directory (mapping Port 1 to `Pipe/0/ctrl1`), start the bridge, then boot Mario Kart Wii in stock Dolphin and enter Solo Time Trial:

```bash
python ocean/mariokart/dolphin/puffer_dolphin.py \
    --weights checkpoints/mariokart/<run>/model.bin \
    --course mg --det --mode stock \
    --dolphin-user ~/.local/share/dolphin-emu
```

`puffer_dolphin.py` auto-detects both PufferLib 5.0 `PufferNet` layouts (`312`-dim discovery `{15,15,6,5}` and `248`-dim base `{15,15,5,3}`, including `puf_align8` padding matching `src/puffercpu.c`).

### 3. Deterministic 0-ULP Lockstep Verification (`dolphin_lockstep.patch`)

Stock Dolphin runs asynchronously at 60 Hz, so pipe inputs can slip by 1 frame under CPU jitter. For deterministic 0-ULP frame-by-frame verification and automated headless regression testing, apply our 45-line patch (`ocean/mariokart/dolphin/dolphin_lockstep.patch`) onto Dolphin `2512` (`2614969fa80dfeb87d2a4ad3bdaa703237127074`):

```bash
git clone https://github.com/dolphin-emu/dolphin.git dolphin-lockstep
cd dolphin-lockstep
git checkout 2614969fa80dfeb87d2a4ad3bdaa703237127074
git submodule update --init --recursive
git apply /path/to/PufferLib/ocean/mariokart/dolphin/dolphin_lockstep.patch
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_QT=OFF -DENABLE_HEADLESS=ON
ninja -C build dolphin-emu-nogui
```

Set the environment variables and run any PufferLib 5.0 `.bin` policy closed-loop in lockstep Dolphin (no external recompile required; menus are driven automatically, and all 48 RAM fields are checked for 0-ULP parity on every frame):

```bash
export MKW_DOLPHIN_BIN=/path/to/dolphin-lockstep/build/Binaries/dolphin-emu-nogui
export MKW_WBFS=/path/to/RMCE01.wbfs
export MKW_TEMPLATE_DIR=/path/to/dolphin-template-user-dir
export MKW_SAVE_UNLOCK=/path/to/unlocked-wii-save-dir

python ocean/mariokart/dolphin/puffer_dolphin.py \
    --weights checkpoints/mariokart/<run>/0000000000491520.bin \
    --course mg --det --mode lockstep --max-frames 3600 \
    --out-pad /tmp/puffer_live.pad
```

Pass `--out-mp4 out.mp4 --backend Vulkan --adapter 0` to simultaneously dump a 60 fps Vulkan XFB video from real Dolphin.

## Verified Live Dolphin Reference Receipts

| Check / Route | Live Dolphin Result | Parity |
| --- | --- | --- |
| Puffer 5.0 312-dim `.bin` | `puffer_dolphin.py` live | 601/601 exact (0 ULP) |
| Move-37 312-dim closed-loop | 34.015 s Lap 1 (16/16 unseen) | 2,280/2,280 exact (0 ULP) |
| Exported `.rkg` ghost gate | `verify_live_gate.py` | 600/600 raw+phys (82 fields) |
| Exported `rksys.dat` PB ghost | Native MKWii Race Ghost | Loaded as P1 ghost in Dolphin |
| Exported `.dtm` movie | Stock Dolphin `-m` boot | Clean `RMCE01` boot |
| Conventional bend baseline | 36.018 s Lap 1 | PASS |
| Original beam search | 37.517 s Lap 1 | PASS |
