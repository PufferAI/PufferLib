#!/usr/bin/env python3
# Watch a trained policy play the real game. The game opens a window on your desktop
# (ISAAC_DISPLAY, default :0) with a save and mod sandbox of its own (only the puffer mod;
# the workshop mods are disabled there, your own game and mods are untouched) and runs at
# its own speed: at each logic frame the mod waits for one reply, while the state is read
# from the game's memory, imported with the parity test's import, observed with the env's
# is_observe and, every env.frameskip frames, acted on by the checkpoint's network
# (isaac_play.c, on the CPU). The policy sees and drives the game exactly as it saw and
# drove the env.
#
#   python3 ocean/isaac/isaac_watch.py CHECKPOINT.bin                # runs, as training
#   python3 ocean/isaac/isaac_watch.py CHECKPOINT.bin --mode arena   # an arena policy
#
# run (the training episode, isaac_play.py's floor episode): a fresh run whose first floor is
# regenerated from a new random start seed as floors1 sets up the training floors, played
# through its bosses and down the trapdoors into the next floors until the player dies or
# env.max_steps decisions pass without a new floor; each run reports the rooms it entered
# and cleared, the floors it beat and the stage it reached. arena: isaac_play.py's arena
# episodes, each in a fresh run: the start room shut with ARENA_LUA and a random wave, until
# it is cleared, the player dies or 900 decisions pass. Ctrl-C quits.
# ISAAC_SOUND=1 plays the game's sound (every trace is recorded muted). The game shows the
# policy's last decision on the right edge (--no-overlay hides it): its movement and
# shooting probabilities (the sampled ones framed), its value estimate and the last 64 of
# them, and its two recurrent layers' states as 16x16 heatmaps.
import argparse, math, os, random, time

os.environ.setdefault("ISAAC_DISPLAY", ":0")
os.environ.setdefault("ISAAC_PORT", "47395")
os.environ.setdefault("ISAAC_XDG", os.path.expanduser("~/.cache/isaac-decomp/xdg-watch"))

import ctypes
from isaac_game import IsaacGame, SOUND, XDG, install
from isaac_play import (FAULT, FLOOR_STEPS, FRAMESKIP, MAX_STEPS, RT_BOSS, STATUS, arena,
    load_lib)
from isaac_trace import ARENA_LUA, build_record, level_blob, level_inputs, sync_contents


def window(width, height):
    # the sandbox's options.ini: a window of this size, never paused when it loses focus
    install()
    path = os.path.join(XDG, "binding of isaac afterbirth+", "options.ini")
    want = {"Fullscreen": "0", "PauseOnFocusLost": "0", "WindowWidth": str(width),
        "WindowHeight": str(height), "WindowPosX": "64", "WindowPosY": "64",
        "MusicVolume": "0.5000" if SOUND else "0.0000",
        "SFXVolume": "0.7000" if SOUND else "0.0000"}
    out = []
    for line in open(path).read().splitlines():
        key = line.split("=", 1)[0]
        out.append("%s=%s" % (key, want.pop(key)) if key in want else line)
    out += ["%s=%s" % kv for kv in want.items()]
    open(path, "w").write("\n".join(out) + "\n")


def panel_at(width, height):
    # the overlay panel's top left in render points: the game draws at the largest integer
    # scale that keeps 338x182 points on screen (measured: 1280x720 draws 3 pixels a point,
    # 426x240 points), and the 72x178-point panel sits on the right edge below the minimap
    scale = max(1, min(width // 338, height // 182))
    return width // scale - 78, 52


def overlay_line(lib, last, units, at):
    # the mod's "viz" command: the panel's place, each head's softmax in 15ths and the
    # sampled indices, the value (the decoder's last output), every recurrent unit's state
    # through v / (v + 1). The decoder's 19 outputs: 9 movement, 5 shooting and 4 use logits
    # (none, bomb, active item, pill/card), then the value
    dec = lib.isaac_play_decoder()
    mask = lib.isaac_play_mask()
    # a masked option shows no probability (the sampler never picks it)
    z = [dec[i] if i >= 18 or mask[i] else -1e9 for i in range(19)]

    def probs(logits):
        m = max(logits)
        e = [math.exp(v - m) for v in logits]
        s = sum(e)
        return "".join("%x" % int(15.0 * v / s + 0.5) for v in e)

    st = lib.isaac_play_gru_state()
    h = "".join("%x" % int(15.0 * v / (v + 1.0) + 0.5)
        for v in (max(st[i], 0.0) for i in range(units)))
    lib.isaac_play_last_action(last)
    return "viz %d %d %s %s %s %d %d %d %.3f %s" % (at[0], at[1], probs(z[:9]),
        probs(z[9:14]), probs(z[14:18]), last[0], last[1], last[2], z[18], h)


class Watch:
    def __init__(self, lib, overlay, units, at):
        self.lib = lib
        # the game's own output (launch errors, its log lines) for when the window never shows
        log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
            "../../build/isaac/watch-game.log"), "w")
        self.g = IsaacGame(["--set-stage=1", "--set-stage-type=0"], log=log)
        self.status = (ctypes.c_int * STATUS)()
        self.frames, self.busy, self.where = 0, 0.0, None
        self.overlay, self.units, self.at, self.viz = overlay, units, at, None
        self.last = (ctypes.c_int * 3)()
        self.g.sync()

    def act(self, first):
        # one decision (None on a fault); the overlay's line goes out with the next reply
        held = self.lib.isaac_play_act(first)
        if held == FAULT:
            return None
        if self.overlay:
            self.viz = overlay_line(self.lib, self.last, self.units, self.at)
        return held

    def step(self, held):
        # answers the current 'F' and imports the next one; returns isaac_play_status's ints
        # (None on a fault). The floor's state (blob 10: the view's doors and minimap) comes
        # along on a run's first frame and at every room or floor change (Game+0,
        # Level+0x99f0); in between only the current room's clear bit changes, and blob 6
        # carries it every frame
        self.g.reply(["held %d" % held] + ([self.viz] if self.viz else []))
        self.viz = None
        kind, args = self.g.sync()
        t0 = time.perf_counter()
        assert kind == "F", kind
        extra = []
        where = (self.g.i32(self.g.game()), self.g.i32(self.g.game() + 0x99f0))
        if where != self.where:
            extra = [(10, self.g.game(), level_blob(self.g, False, level_inputs(self.g, False)))]
            self.where = where
        ents, blobs = sync_contents(self.g, kind, args, extra)
        data = build_record(self.g, kind, args, 0, ents, blobs)
        if not self.lib.isaac_play_import(data, len(data)):
            return None
        self.lib.isaac_play_status(self.status)
        self.frames += 1
        self.busy += time.perf_counter() - t0
        return tuple(self.status)

    def new_run(self):
        # a fresh run from its start room, after the room's fade-in (the recorder's 30
        # settle frames)
        self.g.lua('Isaac.ExecuteCommand("restart") return 1')
        self.where = None
        for _ in range(30):
            self.step(0)

    def episode(self, rng):
        # the arena: isaac_play.py's episode in this window
        self.g.lua(ARENA_LUA)
        wave = arena(self.g, rng)
        s = self.step(0)
        if s is None:
            return "fault", 0, wave, 0
        start, first_room = s[1], s[2]
        held, steps, frames = 0, 0, 0
        while True:
            if s[2] != first_room:
                return "left", steps, wave, start - s[1]
            if frames > 0 and s[7]:
                return "died", steps, wave, start - s[1]
            if frames > 0 and s[0] == 0:
                return "cleared", steps, wave, start - s[1]
            if frames % FRAMESKIP == 0:
                if steps == MAX_STEPS:
                    return "timeout", steps, wave, start - s[1]
                held = self.act(1 if steps == 0 else 0)
                if held is None:
                    return "fault", steps, wave, start - s[1]
                steps += 1
            frames += 1
            s = self.step(held)
            if s is None:
                return "fault", steps, wave, 0

    def run(self, rng):
        # the training episode in this window. floors1's setup on the fresh run: the start
        # seed, "stage 1", the 30th frame after it is the env's base state; the policy acts
        # from there, through the floors: the rooms it entered (per stage) and cleared (the
        # room's clear bit set while it was in it), the floors it beat (a boss room's bosses
        # gone after it saw them alive) and the stage it reached
        seed = rng.getrandbits(32) or 1
        self.g.set_start_seed(seed)
        self.g.reply(["exec stage 1"])
        kind, args = self.g.sync()
        assert kind == "F", kind
        self.where = None
        for _ in range(29):
            s = self.step(0)
        if s is None:
            return "fault", 0, seed, 0, 0, 0, 1
        rooms, cleared, bosses, boss_seen = {(s[5], s[2])}, 0, 0, False
        stage, held, steps, floor_steps, frames = s[5], 0, 0, 0, 0
        while True:
            if s[7]:
                print("  death: red %d soul %d black %#x eternal %d bone %d containers %d, "
                    "Dead %d" % s[8:15], flush=True)
                return "died", steps, seed, len(rooms), cleared, bosses, stage
            if frames % FRAMESKIP == 0:
                if floor_steps == FLOOR_STEPS:
                    return "timeout", steps, seed, len(rooms), cleared, bosses, stage
                held = self.act(1 if steps == 0 else 0)
                if held is None:
                    return "fault", steps, seed, len(rooms), cleared, bosses, stage
                steps += 1
                floor_steps += 1
            frames += 1
            prev, s = s, self.step(held)
            if s is None:
                return "fault", steps, seed, len(rooms), cleared, bosses, stage
            if s[5] > stage:
                stage, floor_steps, boss_seen = s[5], 0, False
            rooms.add((s[5], s[2]))
            if s[2] == prev[2] and not prev[6] and s[6]:
                cleared += 1
            if s[3] == RT_BOSS and s[4] > 0:
                boss_seen = True
            elif s[3] == RT_BOSS and boss_seen:
                bosses += 1
                boss_seen = False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--mode", choices=("run", "arena"), default="run")
    ap.add_argument("--episodes", type=int, default=0, help="stop after N (0: until Ctrl-C)")
    ap.add_argument("--seed", type=int, default=None,
        help="the runs' start seeds and the policy's sampling (default: a random one)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--size", default="1280x720", help="window size")
    ap.add_argument("--no-overlay", action="store_true",
        help="no in-game overlay of the policy's outputs and recurrent state")
    a = ap.parse_args()
    if a.seed is None:
        a.seed = random.SystemRandom().getrandbits(31)
    print("seed %d" % a.seed, flush=True)
    lib = load_lib()
    assert lib.isaac_play_init(a.checkpoint.encode(), a.hidden, a.layers, a.seed)
    window(*(int(v) for v in a.size.split("x")))
    size = [int(v) for v in a.size.split("x")]
    w = Watch(lib, not a.no_overlay, a.hidden * a.layers, panel_at(*size))
    rng = random.Random(a.seed)
    count = {}
    k = 0
    try:
        while a.episodes == 0 or k < a.episodes:
            w.new_run()
            if a.mode == "run":
                result, steps, seed, rooms, cleared, bosses, stage = w.run(rng)
                print("run %d: %s after %d steps, start seed %08x: %d rooms entered, %d cleared, "
                    "%d floors beaten, stage %d" % (k, result, steps, seed, rooms, cleared, bosses,
                    stage), flush=True)
            else:
                result, steps, wave, lost = w.episode(rng)
                print("episode %d: %s after %d steps, wave %s, health lost %d"
                    % (k, result, steps, wave, lost), flush=True)
            count[result] = count.get(result, 0) + 1
            k += 1
            print("  %s | %.1f ms of work per game frame" % (", ".join("%s %d" % kv
                for kv in sorted(count.items())), 1000.0 * w.busy / max(w.frames, 1)), flush=True)
    except KeyboardInterrupt:
        pass
    w.g.close()
