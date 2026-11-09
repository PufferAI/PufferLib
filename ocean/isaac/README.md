# The Binding of Isaac: Afterbirth+ (simulator and RL env)

A bit-exact C port of the gameplay logic of the native Linux build of Afterbirth+ (v1.06.T1,
Steam app 250900): the same float/double operations in the game's order, the same MT19937
and RNG-class draws (including those of cosmetic effects, sounds and rendering), the same
update and collision order. It runs on the host and, unchanged, on the GPU as a PufferLib
env. A policy trained in the sim plays the real game through a Lua mod, from observations
built from the game's own memory.

No game data is in the repository: the tables are generated from your installed copy.

## Files

- `isaac.h`: the simulator (`IsGame` is one environment; `is_game_update` is one logic
  frame) and the observation builder `is_observe`. C99-style, every function `IS_FN`
  (host and device), every table `IS_TABLE`.
- `gen_data.py`, `isaac_data.py`: read the game's resources (entities2.xml, anm2, rooms,
  items, ...) into `build/isaac/isaac_data.h`. `gen_libm.py` writes the device ports of
  the glibc math functions the game calls (`build/isaac/isaac_libm_lgpl.h`, needs the
  glibc sources in `vendor/glibc`).
- `isaac.cu`: the CUDA env (one thread per env; config in `config/isaac.ini`).
- `isaac_game.py`, `mod/`: drive the real game headless (Xvfb, sandboxed saves, the mod's
  lockstep sync protocol over TCP; see the header of `mod/main.lua`).
- `isaac_trace.py`: records real-game traces (the game's memory at every sync point).
- `isaac_play.py`, `isaac_play.c`: run a trained policy in the real game.
- `tests/test_isaac_parity.c`: sim vs traces; `tests/test_isaac_gpu.cu`: device vs host.
- `isaac_census.c`, `isaac_census.py`: a checkpoint's fault census (how its episodes end,
  on which floor, on what unported content); `PORTING.md`: what the sim still lacks, in
  the order to port it.

## Build and test

```
python3 ocean/isaac/gen_data.py && python3 ocean/isaac/gen_libm.py
clang -O2 -ffp-contract=off -Wall -Iocean/isaac -Ibuild/isaac tests/test_isaac_parity.c \
    -lm -o build/isaac/test_isaac_parity
build/isaac/test_isaac_parity frames build/isaac/traces/walk1.trace   # 0 differ
build/isaac/test_isaac_parity levels build/isaac/traces/levelsgen2.trace
```

`frames` steps the sim through every recorded frame, compares every modelled field of
every entity, the room, the grid, the sounds and the MT state with the game's, then
re-imports the game's state so a difference never outlives its frame (`ISAAC_DIFFS=N`
prints more). Host builds need `-ffp-contract=off`, device builds `--fmad=false`: FMA
contraction changes results.

Device vs host: `ISAAC_STATES_EVERY=97 build/isaac/test_isaac_parity states TRACES... OUT.bin`
(every 97th frame; a state is a whole `IsGame`), then
`ISAAC_MEM=20G ocean/isaac/capped.sh nvcc -std=c++17 -arch=native --fmad=false -Xcompiler
-ffp-contract=off -Iocean/isaac -Ibuild/isaac tests/test_isaac_gpu.cu -o build/isaac/test_isaac_gpu`
and run it on `OUT.bin` (single frames and 300-frame free-running chains must match;
`test_isaac_gpu levels TRACE...` generates the recorded floors on the device).

The device build needs about 11 GB of RAM (ptxas) and 6 minutes. ptxas memory grows with
the largest function after inlining, so the large routines are separate functions on the
device (`IS_NOINLINE`), and so is anything inlined at many call sites with a big body (the MT
twist behind every draw): check the per-function PTX size (`nvcc -ptx`) after adding code.
Run the device build, the recorder and long parity runs through `ocean/isaac/capped.sh`,
which puts the command in a memory-capped cgroup (`ISAAC_MEM`, default 8G) so a runaway
kills itself rather than the machine. Never run several device builds at once.

## Traces

```
ISAAC_PORT=47390 ISAAC_DISPLAY=:97 ISAAC_XDG=$HOME/.cache/isaac-decomp/xdg-lead \
    python3 ocean/isaac/isaac_trace.py SCENARIO build/isaac/traces/NAME.trace --frames N --seed S
```

Scenarios (in `SCENARIOS`) spawn enemies, grid entities, items or walk through doors, then
play random inputs. Each instance needs its own port, display and save sandbox. A trace is
zstd-compressed in place when its recording ends (about 300x); the parity test reads raw
and compressed traces alike. The game needs a running Steam client: start Steam on the
desktop first (`isaac_game.py` refuses otherwise; the game would start its own Steam on the
hidden display, and that one blocks the desktop's Steam from opening).

The `effectflies`, `darkfire`, and `crispies` scenarios exercise ambient fly lifecycles,
dark fire embers, and the Crispy's ember spawning respectively. `monstros` exercises the
room shockwave parameters as Monstro lands.
`bighorn-bosses` exercises Big Horn and its holes; `bighorn-bombs-bosses` places bombs during
the fight.
`items-pentagram`, `items-speed-ball`, `items-growth-hormones`, and `items-synthoil` cover
pedestal pickup and combat; their `-given` variants start with the collectible and exercise
combat.
`items-little-steven` covers its pedestal pickup, `-given` its homing tears in combat,
`-bomb` its response to blasts, and `-doors` and `-floor` its persistence across transitions.
`items-placenta` covers pedestal pickup; `items-placenta-given` waits for its periodic
half-heart healing roll with health missing.
`items-marrow` covers its bone heart and red-heart drops; `items-marrow-given` exercises
nonlethal spike damage and bone-heart breaks.
`items-old-bandage` covers pickup; `items-old-bandage-given` uses nonlethal spikes and
increased luck to exercise heart drops.
`bombdoor` drops a bomb by the start room's door and walks out and back (Room::SaveState and
RestoreState keep it). `devilroll` walks a stage-2 floor without debug 3 (`walkthrough`'s
`godmode=False`), so hits cost red hearts and the boss room's clear rolls the devil room
chance; the lost roll is ported, a won one (the room and its door) still asserts.
`ragman-revive` aims at Rag Man's rag lings (their pile and revive), `award-gish`,
`-steven`, `-chad`, `-horseman` and `-conquest` take the bosses' own collectibles, and
`champions-pills` the pill champions' drops. `ringflies` shoots a ring of ring flies apart
(the anchor fly's death re-anchors the others).
`items-wafer` covers pickup and combat; `items-wafer-damage` checks its damage cap on spikes.
The `pills` scenario selects a real run colour for `ISAAC_PILL_EFFECT` and presses the
pocket button. Set `ISAAC_PILL_LOW_HEALTH=1` with effect 1 or 6 to exercise the game's
health-dependent replacement. The port covers Bad Trip, Balls of Steel, Bombs Are Key,
Full Health, Health Up/Down, Pretty Fly, and range, speed, tears and luck up/down; the action
mask restricts uses whose player, items or familiar path is not yet ported. With
`IS_CHECK_PILL_INIT=1`, `frames` also compares the debug run's initial pill shuffle and RNG.

`frames` imports the game's state at every 'F' record, so state the sim carries across
frames wrongly is repaired before it shows: a stale Parent link, for one, survives only
until the next import. Such bugs only surface in the free-running env (episodes stuck in a
room the game would open); a throwaway census run that plays the env and inspects its
timeouts is how the stale links of ring flies and rag piles were found.

## Training

```
ISAAC_PORT=47390 ISAAC_DISPLAY=:97 ISAAC_XDG=$HOME/.cache/isaac-decomp/xdg-lead \
    python3 ocean/isaac/isaac_trace.py floors1 build/isaac/floors/NAME.trace --frames 512 --seed S
./build.sh isaac       # the CPU env; ./build.sh isaac --cu builds the CUDA env
./puffer train          # config/isaac.ini
```

The env trains on runs from real Basement floors (`[env] mode = 1`): each episode starts
from one of the run starts recorded by `floors1` (per random seed, the floor the game itself
generates, settled in its start room, with the floor's generation state), and the agent plays
it through its doors, past its bosses (`perf`: floors beaten) and down the trapdoor into the
next floors (`descents`), until it dies or `max_steps` decisions pass without a new floor.
Every run starts on the first, easiest floor, so the deeper floors come as the policy earns
them. The descent is the game's own: StageTransition's trapdoor animation, fade, nightmare
scene and "Appear", Level::SetNextStage, and the next floor's Level::Init from the run's
stage seed into its start room (`floor-transition-rooms25e` traces it at 0). build.sh turns
every trace in `build/isaac/floors` into `build/isaac/floor_states.bin` with the build's
`IsGame` layout; each state carries its run's seeds (Seeds::SetStartSeed over the recorded
start seed) and its floor dump's RoomConfig weights, so the floors below are generated as
the game generates them. Record the floors with the current recorder: the item, card and
pill RNGs, the pill pool and the run's History come from its blobs (12, 13, 15-18), and a
state without them has dead RNGs (tarot cards and pills stay masked).

The rewards follow the NetHack env's sweep-tuned recipes on the trainer's `[-1, 1]` reward
clip: the goals pay the clip's maximum (NetHack's descent; here each floor's bosses beaten
and each new floor reached, 1.0), progress pays once and close to it (rooms cleared and
and entered, like NetHack's new floors), character power and loot pay on gains only
(permanent collectibles, like experience levels; coins, keys, bombs, hearts and pocket items,
like gold, each kind with its own weight: keys the most, since they open the locked treasure
rooms and shops, and a half heart no more than a hit costs), kills pay like the score
recipe's experience points, and death and damage taken cost little.
An active item pays nothing when picked up: swapping one with the D6 on a pedestal raised
the collectible count at every swap (floor11 farmed about 150 swaps a floor), and what an
active or a combination of items is worth the policy learns from what they do. The
coefficients, the NetHack values they follow and what weaker combat rewards did are in
`config/isaac.ini`.

Terminals: a death ends the episode (1); a floor's timeout or a fault cuts it
short (2): the trainer's advantage (`src/algo.cu`, `puff_advantage`) drops the cut step and
bootstraps the steps before it from the last state's value instead of 0. With faults as
plain episode ends the policy learned to avoid whatever the sim had not ported (pedestal
items, several bosses) because touching it ended all future reward; bootstrapping the cut
step with its own state's value made it seek them (a reward paid there inflates the value
to r/(1-gamma)) or avoid them (none paid, the value decays). Dropped, faults are neutral:
the item reward teaches only the items the sim simulates.

The episodes are `isaac_env.h`, run by two backends. The CPU env (`isaac_cpu.h`, the
default) steps each env on the trainer's threads with the host sim: 358K SPS at 4096 envs
with 12 threads and two buffers. The CUDA env (`isaac.cu`, one thread per env) is slower on
this workload (each env walks its own 1.1 MB `IsGame`, and the warps diverge) and its
device compile of the sim needs more than 20 GB. The CPU build compiles the sim host-only
inside nvcc's translation unit (`IS_HOST_ONLY`, gcc as the host compiler), with
`-ffp-contract=off` and without the host compiler's folding of libm calls; the parity test
built the same way (nvcc, `-DIS_HOST_ONLY`, those flags) is at 0 on every trace.

A branch the sim has not ported yet cuts only its own episode short (`faults`): its failed
assert records its `isaac.h` line and ends the step (CPU: a longjmp back into the env's
step; CUDA: the line in a fault slot and a PTX exit), which pays nothing (the bootstrap
already values what it was about to gain); at exit the trainer prints the lines by the
number of episodes they ended, the content training needs next. `mode = 0` is the old
arena (one shut start room with a wave of flies and pooters), kept as a quick test. Train
synchronously (`async = 0`): the async actor/learner pipeline turned the losses NaN on the
CUDA env once the policy learned.

## Playing the real game

```
clang -O2 -ffp-contract=off -shared -fPIC -Wall -Wno-unused-function -Iocean/isaac \
    -Ibuild/isaac -Isrc ocean/isaac/isaac_play.c -lm -o build/isaac/libisaac_play.so
ISAAC_PORT=47390 ISAAC_DISPLAY=:97 ISAAC_XDG=$HOME/.cache/isaac-decomp/xdg-lead \
    python3 ocean/isaac/isaac_play.py checkpoints/isaac/RUN/STEPS.bin build/isaac/play/eval \
    --episodes 30
for f in build/isaac/play/eval-ep*.trace; do build/isaac/test_isaac_parity frames $f; done
```

Each episode is the env's episode on a floor of a new random start seed, set up as the
training floors are (`floors1`), through the floors until the player dies or `max_steps`
decisions pass without a new floor; `--mode arena` plays arena episodes. Every frame is
imported into an `IsGame` with the parity test's import (the floor's state on the first
frame and at each room or floor change), observed with `is_observe` and acted on by the
checkpoint's network
(puffercpu). Every episode is recorded, so the parity test can check that the sim
reproduced the real game under the policy's own inputs; an assert there is content the
real floor reached that the sim has not ported yet.

To watch a checkpoint play, in a window on your desktop at the game's own speed:

```
python3 ocean/isaac/isaac_watch.py checkpoints/isaac/RUN/STEPS.bin                # runs
python3 ocean/isaac/isaac_watch.py checkpoints/isaac/RUN/STEPS.bin --mode arena   # arena waves
```

Each run reports the rooms it entered and cleared, the floors it beat and the stage it
reached. A failed assert in the runner's import or observation ends the run as a `fault`
(as an unported branch ends an env episode) and the next run starts; the held items and
stats come from the game, so items the sim has not ported play on. The game window shows
the policy's last decision on its right edge (`--no-overlay`
hides it): the movement and shooting probabilities with the sampled ones framed, the value
estimate and its last 64, and the two recurrent layers' states as 16x16 heatmaps (the
watcher sends them in a `viz` reply line, the mod draws them in `MC_POST_RENDER`; the
recorder never sends one). It uses its own save and mod sandbox
(`~/.cache/isaac-decomp/xdg-watch`, only the puffer mod enabled; your game and mods are
untouched), `ISAAC_DISPLAY` (default `:0`) and one sync per logic frame (about 2 ms of work
per frame with the overlay, a few ms at room changes). `ISAAC_SOUND=1` turns the sound on;
`--size` sets the window. A checkpoint must match the observation it was trained with
(`IS_OBS_SIZE`, 4664 values since the held card's one-hot; 4608 since the room memory: each
minimap room's items, goods for sale, hearts and other pickups as the player last saw them,
NetHack's object memory at room scale; 4408 before it; `isaac_graft.py` carries a checkpoint
onto appended features). The runner keeps the memory as the env does (`IsObsMem`), cleared
at each run's first decision.
