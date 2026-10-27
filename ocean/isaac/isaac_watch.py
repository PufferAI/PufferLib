#!/usr/bin/env python3
# Watch a trained policy play the real game. The game opens a window on your desktop
# (ISAAC_DISPLAY, default :0) with a save and mod sandbox of its own (only the puffer mod;
# the workshop mods are disabled there, your own game and mods are untouched) and runs at
# its own speed: at each logic frame the mod waits for one reply, while the state is read
# from the game's memory, imported with the parity test's import, observed with the env's
# is_observe and, every env.frameskip frames, acted on by the checkpoint's network
# (isaac_play.c, on the CPU). The policy sees and drives the game exactly as it saw and
# drove the CUDA env.
#
#   python3 ocean/isaac/isaac_watch.py CHECKPOINT.bin              # the trained arena
#   python3 ocean/isaac/isaac_watch.py CHECKPOINT.bin --mode run   # whole runs
#
# arena: isaac_play.py's episodes back to back in one window, each in a fresh run (as each
# training episode starts from the base state): the start room shut with ARENA_LUA and a
# random wave, until it is cleared, the player dies or env.max_steps decisions pass.
# run: runs from their start room, a new one when the player dies. Ctrl-C quits.
# ISAAC_SOUND=1 plays the game's sound (every trace is recorded muted).
import argparse, os, random, time

os.environ.setdefault("ISAAC_DISPLAY", ":0")
os.environ.setdefault("ISAAC_PORT", "47395")
os.environ.setdefault("ISAAC_XDG", os.path.expanduser("~/.cache/isaac-decomp/xdg-watch"))

import ctypes
from isaac_game import IsaacGame, SOUND, XDG, install
from isaac_play import FRAMESKIP, MAX_STEPS, arena, load_lib
from isaac_trace import ARENA_LUA, build_record, sync_contents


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
        self.status = (ctypes.c_int * 3)()
        self.frames, self.busy = 0, 0.0
        self.g.sync()

    def step(self, held):
        # answers the current 'F' and imports the next one; returns (enemies, health, room)
        self.g.reply(["held %d" % held])
        kind, args = self.g.sync()
        t0 = time.perf_counter()
        assert kind == "F", kind
        ents, blobs = sync_contents(self.g, kind, args)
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
        for _ in range(30):
            self.step(0)

    def episode(self, rng):
        # the arena: isaac_play.py's episode in this window
        self.g.lua(ARENA_LUA)
        wave = arena(self.g, rng)
        enemies, health, room = self.step(0)
        start, first_room = health, room
        held, steps, frames = 0, 0, 0
        while True:
            if room != first_room:
                return "left", steps, wave, start - health
            if frames > 0 and health <= 0:
                return "died", steps, wave, start - health
            if frames > 0 and enemies == 0:
                return "cleared", steps, wave, start - health
            if frames % FRAMESKIP == 0:
                if steps == MAX_STEPS:
                    return "timeout", steps, wave, start - health
                held = self.lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
            frames += 1
            enemies, health, room = self.step(held)

    def run(self):
        # a whole run, until the player dies
        enemies, health, room = self.step(0)
        held, steps, frames, rooms = 0, 0, 0, {room}
        while frames == 0 or health > 0:
            if frames % FRAMESKIP == 0:
                held = self.lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
            frames += 1
            enemies, health, room = self.step(held)
            rooms.add(room)
        return steps, len(rooms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--mode", choices=("arena", "run"), default="arena")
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
            if a.mode == "arena":
                result, steps, wave, lost = w.episode(rng)
                print("episode %d: %s after %d steps, wave %s, health lost %d"
                    % (k, result, steps, wave, lost), flush=True)
            else:
                steps, rooms = w.run()
                result = "died"
                print("run %d: died after %d steps in %d rooms" % (k, steps, rooms), flush=True)
            count[result] = count.get(result, 0) + 1
            k += 1
            print("  %s | %.1f ms of work per game frame" % (", ".join("%s %d" % kv
                for kv in sorted(count.items())), 1000.0 * w.busy / max(w.frames, 1)), flush=True)
    except KeyboardInterrupt:
        pass
    w.g.close()
