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
#   python3 ocean/isaac/isaac_watch.py CHECKPOINT.bin                # training floors
#   python3 ocean/isaac/isaac_watch.py CHECKPOINT.bin --mode run     # whole runs
#   python3 ocean/isaac/isaac_watch.py CHECKPOINT.bin --mode arena   # an arena policy
#
# floor (the training episode, isaac_play.py's floor episode): a fresh run whose first floor
# is regenerated from a new random start seed as floors1 sets up the training floors, played
# until the floor's bosses are dead, the player dies or env.max_steps decisions pass. run:
# whole runs from their start room, a new one when the player dies (past the first floor's
# boss the policy is beyond what it trained on); each run reports the rooms it entered and
# cleared, the bosses it beat and the stage it reached. arena: isaac_play.py's arena
# episodes, each in a fresh run: the start room shut with ARENA_LUA and a random wave, until
# it is cleared, the player dies or 900 decisions pass. Ctrl-C quits.
# ISAAC_SOUND=1 plays the game's sound (every trace is recorded muted).
import argparse, os, random, time

os.environ.setdefault("ISAAC_DISPLAY", ":0")
os.environ.setdefault("ISAAC_PORT", "47395")
os.environ.setdefault("ISAAC_XDG", os.path.expanduser("~/.cache/isaac-decomp/xdg-watch"))

import ctypes
from isaac_game import IsaacGame, SOUND, XDG, install
from isaac_play import FLOOR_STEPS, FRAMESKIP, MAX_STEPS, RT_BOSS, STATUS, arena, load_lib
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


class Watch:
    def __init__(self, lib):
        self.lib = lib
        # the game's own output (launch errors, its log lines) for when the window never shows
        log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
            "../../build/isaac/watch-game.log"), "w")
        self.g = IsaacGame(["--set-stage=1", "--set-stage-type=0"], log=log)
        self.status = (ctypes.c_int * STATUS)()
        self.frames, self.busy, self.room = 0, 0.0, None
        self.g.sync()

    def step(self, held):
        # answers the current 'F' and imports the next one; returns isaac_play_status's ints.
        # The floor's state (blob 10: the view's doors and minimap) comes along on a run's
        # first frame and at every room change (Level+0x99f0); in between only the current
        # room's clear bit changes, and blob 6 carries it every frame
        self.g.reply(["held %d" % held])
        kind, args = self.g.sync()
        t0 = time.perf_counter()
        assert kind == "F", kind
        extra = []
        room = self.g.i32(self.g.game() + 0x99f0)
        if room != self.room:
            extra = [(10, self.g.game(), level_blob(self.g, False, level_inputs(self.g, False)))]
            self.room = room
        ents, blobs = sync_contents(self.g, kind, args, extra)
        data = build_record(self.g, kind, args, 0, ents, blobs)
        self.lib.isaac_play_import(data, len(data))
        self.lib.isaac_play_status(self.status)
        self.frames += 1
        self.busy += time.perf_counter() - t0
        return tuple(self.status)

    def new_run(self):
        # a fresh run from its start room, after the room's fade-in (the recorder's 30
        # settle frames)
        self.g.lua('Isaac.ExecuteCommand("restart") return 1')
        self.room = None
        for _ in range(30):
            self.step(0)

    def episode(self, rng):
        # the arena: isaac_play.py's episode in this window
        self.g.lua(ARENA_LUA)
        wave = arena(self.g, rng)
        s = self.step(0)
        start, first_room = s[1], s[2]
        held, steps, frames = 0, 0, 0
        while True:
            if s[2] != first_room:
                return "left", steps, wave, start - s[1]
            if frames > 0 and s[1] <= 0:
                return "died", steps, wave, start - s[1]
            if frames > 0 and s[0] == 0:
                return "cleared", steps, wave, start - s[1]
            if frames % FRAMESKIP == 0:
                if steps == MAX_STEPS:
                    return "timeout", steps, wave, start - s[1]
                held = self.lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
            frames += 1
            s = self.step(held)

    def floor(self, rng):
        # the training episode in this window. floors1's setup on the fresh run: the start
        # seed, "stage 1", the 30th frame after it is the env's base state; the policy acts
        # from there. A beaten floor stays on screen for 3 seconds
        seed = rng.getrandbits(32) or 1
        self.g.set_start_seed(seed)
        self.g.reply(["exec stage 1"])
        kind, args = self.g.sync()
        assert kind == "F", kind
        self.room = None
        for _ in range(29):
            s = self.step(0)
        rooms, cleared, boss_seen = {s[2]}, 0, False
        held, steps, frames = 0, 0, 0
        while True:
            if s[1] <= 0:
                return "died", steps, seed, len(rooms), cleared
            if boss_seen and s[3] == RT_BOSS and s[4] == 0:
                for _ in range(90):
                    self.step(0)
                return "boss", steps, seed, len(rooms), cleared
            if frames % FRAMESKIP == 0:
                if steps == FLOOR_STEPS:
                    return "timeout", steps, seed, len(rooms), cleared
                held = self.lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
            frames += 1
            prev, s = s, self.step(held)
            rooms.add(s[2])
            if s[2] == prev[2] and not prev[6] and s[6]:
                cleared += 1
            boss_seen = boss_seen or (s[3] == RT_BOSS and s[4] > 0)

    def run(self):
        # a whole run, until the player dies: the rooms it entered (per stage), the rooms it
        # cleared (the room's clear bit set while it was in it), the bosses it beat (a boss
        # room's bosses gone after it saw them alive) and the stage it reached
        s = self.step(0)
        held, steps, frames = 0, 0, 0
        rooms, cleared, bosses, boss_seen = {(s[5], s[2])}, 0, 0, False
        while frames == 0 or s[1] > 0:
            if frames % FRAMESKIP == 0:
                held = self.lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
            frames += 1
            prev, s = s, self.step(held)
            rooms.add((s[5], s[2]))
            if s[2] == prev[2] and not prev[6] and s[6]:
                cleared += 1
            if s[3] == RT_BOSS and s[4] > 0:
                boss_seen = True
            elif s[3] == RT_BOSS and boss_seen:
                bosses += 1
                boss_seen = False
        return steps, len(rooms), cleared, bosses, s[5]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--mode", choices=("floor", "run", "arena"), default="floor")
    ap.add_argument("--episodes", type=int, default=0, help="stop after N (0: until Ctrl-C)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--size", default="1280x720", help="window size")
    a = ap.parse_args()
    lib = load_lib()
    assert lib.isaac_play_init(a.checkpoint.encode(), a.hidden, a.layers, a.seed)
    window(*(int(v) for v in a.size.split("x")))
    w = Watch(lib)
    rng = random.Random(a.seed)
    count = {}
    k = 0
    try:
        while a.episodes == 0 or k < a.episodes:
            w.new_run()
            if a.mode == "floor":
                result, steps, seed, rooms, cleared = w.floor(rng)
                print("floor %d: %s after %d steps, start seed %08x: %d rooms entered, %d "
                    "cleared" % (k, result, steps, seed, rooms, cleared), flush=True)
            elif a.mode == "arena":
                result, steps, wave, lost = w.episode(rng)
                print("episode %d: %s after %d steps, wave %s, health lost %d"
                    % (k, result, steps, wave, lost), flush=True)
            else:
                steps, rooms, cleared, bosses, stage = w.run()
                result = "died"
                print("run %d: died after %d steps: %d rooms entered, %d cleared, %d bosses "
                    "beaten, stage %d" % (k, steps, rooms, cleared, bosses, stage), flush=True)
            count[result] = count.get(result, 0) + 1
            k += 1
            print("  %s | %.1f ms of work per game frame" % (", ".join("%s %d" % kv
                for kv in sorted(count.items())), 1000.0 * w.busy / max(w.frames, 1)), flush=True)
    except KeyboardInterrupt:
        pass
    w.g.close()
