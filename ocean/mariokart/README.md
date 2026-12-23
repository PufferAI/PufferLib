# Mario Kart Wii (`mariokart`) for PufferLib 5.0

Mario Kart Wii Time Trial environment, checked bit for bit against Dolphin, powered by [BlueShell](https://github.com/Infatoshi/blueshell) (326 of 326 recorded Dolphin traces match bit for bit on CPU and GPU, and all 64 staff ghosts on the 32 courses match live Dolphin from start to finish) with both a native CPU Ocean C environment (`mariokart.h` + 3D Raylib cyber-telemetry viewer) and a contiguous GPU-resident CUDA environment (`mariokart.cu`, PTX-audited `--fmad=false -ftz=true`).

## Quickstart

No Nintendo game files are distributed with PufferLib or BlueShell. Extract your own US Mario Kart Wii disc (`RMCE01`) to a local `DATA/files` directory (see [BlueShell setup](https://github.com/Infatoshi/blueshell/blob/main/docs/setup.md)) and set `MKW_DISC_DIR`:

```bash
export MKW_DISC_DIR=/path/to/RMCE01/DATA/files

# GPU-resident training (--cu): 200M steps in about 20 s on one RTX PRO 6000
./build.sh mariokart --cu
./puffer train --vec.total_agents=16384 --vec.num_buffers=1 --train.horizon=64 --train.total_timesteps=200000000 --train.gpus=1

# CPU training & 3D Raylib viewer (Hold SHIFT to play)
./build.sh mariokart
./build.sh mariokart --cpu
./puffer train --train.total_timesteps=50000000 --train.gpus=1
./mariokart checkpoints/mariokart/<run>/<step>.bin
```

Multi-course generalization across all 32 Time Trial tracks (works on both CPU and `--cu`):

```bash
./puffer train --env.course=-1 --vec.total_agents=4096 --vec.num_buffers=1 --train.gpus=1
```

`build.sh` clones `vendor/blueshell` pinned to `BLUESHELL_REV` and builds `libblueshell.so` (plus `csrc/cuda/build/mkw_gpu_env.o` for `--cu`) on demand (same pattern as `ocean/nethack`). Set `BLUESHELL_DIR=/path/to/blueshell` to build against a local checkout, and `MKW_DISCOVER=1` to enable the 312-channel discovery observation & `{15, 15, 6, 5}` action space.

## GPU training speed

One RTX PRO 6000, Mushroom Gorge, 135K-parameter policy, `--train.horizon=64`. Steps per second for the whole training loop:

| Agents | Steps | Wall time | SPS |
|---:|---:|---:|---:|
| 4,096 | 50M | 12.4 s | 4.0M |
| 16,384 | 200M | 19.7 s | 10.1M |

After the 200M-step run, 83% of training episodes finish the lap. Its greedy policy drives a 48.963 s first lap in live Dolphin, and all 3,601 frames equal the simulator. Training uses 3.8 GB of GPU memory at 4,096 agents and 5.3 GB at 16,384.

All karts on a course share one read-only copy of the track and its moving objects, so a kart costs 3.8 KB instead of 22 KB. Details are in BlueShell's [GPU notes](https://github.com/Infatoshi/blueshell/blob/3cf4a1ec7bd3abff644c1ebd9f78c1b150361f24/docs/gpu.md).

## Spaces

- **Action space (`MultiDiscrete`)**: `{15, 15, 5, 3}` (base BlueShell) or `{15, 15, 6, 5}` (discovery build) mapping bit-identically to GameCube controller `(stick_x, stick_y, button, dpad_trick)`.
- **Observation space (`float32`)**: `248` ego-frame channels (24x7 KCL lidar rays, 42 ego kinematics, 38 prev-action) or `312` discovery channels (+ object-KCL/soft-wall lidar, 4 nearest moving hazards, 12 exploit-physics flags, 5 progress/item scalars).

## 3D Raylib Viewer & Video Capture

Hotkeys in `./mariokart`: `1`–`4` camera modes (chase, low hero, chasm broadcast, tactical top-down), `R` 24-ray 3D lidar, `G` rival ghost, `H` HUD, `P` pause, hold `Left Shift` to drive (`WASD` steer, `K` hop/drift, `J` mushroom, `I` trick).

Headless 1280x720 60 fps MP4 capture:

```bash
MKW_COURSE=2 MKW_START_FRAME=1940 MKW_REPLAY_PAD=/path/to/policy.pad \
MKW_GHOST_PAD=/path/to/baseline.pad MKW_CAM_SCRIPT=1 PUF_RECORD=out.mp4 \
xvfb-run -a -s "-screen 0 1280x720x24" ./mariokart
```

## Real Dolphin Transfer

See [`ocean/mariokart/dolphin/README.md`](dolphin/README.md) for:
- Zero-mod stock Dolphin `.rkg` ghost export, `rksys.dat` Personal-Best ghost injection (**Watch Replay** / **Race Ghost**), and `.dtm` input recordings (`export_ghost.py`).
- Closed-loop PufferLib 5.0 `.bin` execution in stock Dolphin (`--mode stock`) and 0-ULP lockstep Dolphin (`--mode lockstep` with `dolphin_lockstep.patch`) via `puffer_dolphin.py`.
