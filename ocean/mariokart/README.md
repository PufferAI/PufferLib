# Mario Kart Wii (`mariokart`) for PufferLib 5.0

Bit-exact Mario Kart Wii Time Trial environment powered by [BlueShell](https://github.com/Infatoshi/blueshell) (`0-ULP` verified across all 32 courses against lockstep Dolphin) wrapped as a native PufferLib 5.0 Ocean C environment with a real-time 3D Raylib cyber-telemetry visualizer.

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

## Reproducing and Verifying Policies in Live Dolphin (0-ULP)

Because BlueShell maps factored actions through `MKW_STICK_S8` and `MKW_FACTORED_BTN` bit-identically to GameCube controller inputs, any rollout exported via `MKW_EXPORT_PAD` replays 0-ULP identically in live Dolphin:

```bash
# 1. Export a bit-exact controller tape from a PufferLib policy eval
MKW_EXPORT_PAD=/tmp/puffer_eval.pad ./mariokart --headless --eval_episodes=1 /path/to/weights.bin

# 2. Verify 0-ULP lockstep parity across all 82 physics fields in live Dolphin
cd "$BLUESHELL_DIR"
uv run --no-project python tools/verify_live_gate.py \
    --course kinoko_course --driver 22 --vehicle 23 \
    --tape /tmp/puffer_eval.pad --cap 2305 --name puffer_eval --keep

# 3. Optional: closed-loop live Dolphin execution (248-dim ego ABI)
uv run --no-project python tools/demos/dolphin_policy_tt.py \
    --course kinoko_course --combo funky_flame_runner \
    --weights /path/to/weights.bin --det --dry-run
```

## Verified Live Dolphin Reference Receipts

All Mushroom Gorge lap-1 rows below share the exact same prefix through frame 2,050, use zero human demonstrations, and spend 1 mushroom (`item_count` 2 to 1, zero inventory override):

| Route | Lap 1 (s) | Unseen starts | Live Dolphin gate |
| --- | --- | --- | --- |
| Original beam | 37.517 | NA | PASS |
| Old search gap jump | 36.376 | 0/16 | PASS |
| Conventional bend | 36.018 | NA | PASS |
| Polished bend | 35.500 | NA | PASS |
| 135k closed-loop NN | 34.015 | 16/16 | PASS (`2,306/2,306` exact) |
