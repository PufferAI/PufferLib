# Running a PufferLib Mario Kart Wii Checkpoint in Real Dolphin

`ocean/mariokart/dolphin/` bridges any PufferLib 5.0 `mariokart` `.bin` checkpoint back into real Mario Kart Wii (`RMCE01`) running in Dolphin with zero Wii game mods or Gecko codes.

Dolphin already exposes both I/O channels the policy needs:
- **Inputs (Game -> Policy):** built-in `MemoryWatcher` streams 48 live Wii RAM words per frame (position, velocity, rotation, speed, drift/boost/airtime/surface flags, checkpoint, lap, item count), while `libblueshell.so` computes the 24 KCL lidar rays outside Dolphin from your extracted `DATA/files`.
- **Outputs (Policy -> Game):** built-in GameCube named pipe (`Pipes/ctrl1`) accepts exact Port 1 stick and button states, and stock Dolphin natively replays `.rkg` ghosts and `.dtm` movies.

## Prerequisites

- Your own US Mario Kart Wii disc (`RMCE01.wbfs`/`.iso`) extracted to `MKW_DISC_DIR=/path/to/DATA/files` (see [BlueShell setup](https://github.com/Infatoshi/blueshell/blob/main/docs/setup.md)).
- `libblueshell.so` built via `./build.sh mariokart` (or `./build.sh mariokart --cpu`).
- A trained PufferLib 5.0 checkpoint (`checkpoints/mariokart/<run>/<step>.bin`).

## Option A: Zero-Mod Stock Dolphin Ghost & Movie Export (4 Steps)

No custom Dolphin build is required.

### 1. Export a deterministic rollout tape (`.pad`)

```bash
python ocean/mariokart/dolphin/puffer_dolphin.py \
    --weights checkpoints/mariokart/<run>/<step>.bin \
    --course mg --det --mode sim-check --out-pad /tmp/puffer_eval.pad
```

### 2. Convert to `.rkg` ghost, inject into `rksys.dat`, and/or export `.dtm`

```bash
python ocean/mariokart/dolphin/export_ghost.py /tmp/puffer_eval.pad \
    --course mg \
    --rkg /tmp/puffer_mg.rkg \
    --inject-rksys /path/to/Wii/title/00010004/524d4345/data/rksys.dat \
    --dtm /tmp/puffer_mg.dtm --with-menu
```

### 3. Open unpatched stock Dolphin

Launch **Dolphin** normally, boot `RMCE01`, and either:
- Open **Time Trials -> Mushroom Gorge -> Watch Replay** (or **Race Ghost**) to watch or race your policy's injected PB ghost, or
- Open **Movie -> Play Input Recording** and select `/tmp/puffer_mg.dtm`.

### 4. Optional: Live closed-loop driving in stock Dolphin (`--mode stock`)

Copy `ocean/mariokart/dolphin/GCPadNew.ini` into your Dolphin `Config/` directory (mapping `GCPad1` to `Pipe/0/ctrl1`), start the bridge, then enter Solo Time Trial in Dolphin:

```bash
python ocean/mariokart/dolphin/puffer_dolphin.py \
    --weights checkpoints/mariokart/<run>/<step>.bin \
    --course mg --det --mode stock \
    --dolphin-user ~/.local/share/dolphin-emu
```

## Option B: Deterministic 0-ULP Lockstep Verification (`dolphin_lockstep.patch`)

Stock Dolphin runs asynchronously at 60 Hz, so pipe inputs can slip by 1 frame under CPU jitter. For exact 0-ULP frame-aligned verification and automated headless regression tests, apply the 45-line patch onto Dolphin `2512` (`2614969fa80dfeb87d2a4ad3bdaa703237127074`):

```bash
git clone https://github.com/dolphin-emu/dolphin.git dolphin-lockstep
cd dolphin-lockstep
git checkout 2614969fa80dfeb87d2a4ad3bdaa703237127074
git submodule update --init --recursive
git apply /path/to/PufferLib/ocean/mariokart/dolphin/dolphin_lockstep.patch
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_QT=OFF -DENABLE_HEADLESS=ON
ninja -C build dolphin-emu-nogui
```

Run any PufferLib 5.0 `.bin` checkpoint closed-loop (menus driven automatically, all 48 RAM fields checked for 0-ULP parity every frame):

```bash
export MKW_DOLPHIN_BIN=/path/to/dolphin-lockstep/build/Binaries/dolphin-emu-nogui
export MKW_WBFS=/path/to/RMCE01.wbfs
export MKW_TEMPLATE_DIR=/path/to/dolphin-template-user-dir
export MKW_SAVE_UNLOCK=/path/to/unlocked-wii-save-dir

python ocean/mariokart/dolphin/puffer_dolphin.py \
    --weights checkpoints/mariokart/<run>/<step>.bin \
    --course mg --det --mode lockstep --max-frames 3600 \
    --out-pad /tmp/puffer_live.pad
```

Pass `--out-mp4 out.mp4 --backend Vulkan --adapter 0` to dump a 60 fps Vulkan XFB recording directly from real Dolphin.
