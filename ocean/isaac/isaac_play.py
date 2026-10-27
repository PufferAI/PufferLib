#!/usr/bin/env python3
# Plays a trained policy in the real game, in the CUDA env's arena (ocean/isaac/isaac.cu):
# the start room of a fresh run, marked uncleared with its doors shut (isaac_trace.py's
# `arena` scenario records the env's base state the same way), 1..6 flies, attack flies and
# pooters on free cells at least 120 units from the player, one decision per env.frameskip
# logic frames, until they are all dead (cleared), the player's health is gone, or
# env.max_steps decisions. --open-doors keeps the start room as the run left it (policies
# trained on the first arena, which had its doors open; walking out ends the episode as
# "left"). Each episode is one game launch and one trace, which tests/test_isaac_parity.c
# then checks: the sim must follow the game under the policy's own inputs.
#
#   python3 ocean/isaac/isaac_play.py CHECKPOINT.bin OUT_PREFIX [--episodes N] [--seed S]
#
# The observation is built from the game's memory by the parity test's import and the env's
# is_observe, and the policy runs on the CPU (build/isaac/libisaac_play.so, isaac_play.c).
import argparse, ctypes, math, os, random
from isaac_game import IsaacGame
from isaac_trace import ARENA_LUA, HELD_AT, Trace, record_sync, sync_contents

FRAMESKIP = 2       # config/isaac.ini [env]
MAX_STEPS = 900
# the syncs of the flies/pooters traces (walk(..., shoot=True, bits=2 | 8))
SYNC = 1 | 2 | 4 | 8 | 16 | 1024 | 2048
WAVE = [(13, 0), (18, 0), (14, 0), (14, 1)]     # isaac_reset's r % 4
# isaac_play_status's ints: enemies, health, room index, room type, bosses, stage, cleared
STATUS = 7
RT_BOSS = 5         # eRoomType ROOM_BOSS


def load_lib():
    lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "../../build/isaac/libisaac_play.so"))
    lib.isaac_play_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    lib.isaac_play_import.argtypes = [ctypes.c_char_p, ctypes.c_long]
    lib.isaac_play_act.argtypes = [ctypes.c_int]
    lib.isaac_play_act.restype = ctypes.c_uint32
    lib.isaac_play_status.argtypes = [ctypes.POINTER(ctypes.c_int)]
    return lib


def arena(g, rng):
    # isaac_reset's wave, spawned before the first recorded frame
    w = int(g.lua("return Game():GetRoom():GetGridWidth()"))
    h = int(g.lua("return Game():GetRoom():GetGridHeight()"))
    px, py = (float(v) for v in g.lua("local p = Isaac.GetPlayer(0).Position "
        "return p.X .. ',' .. p.Y").split(","))
    wave = []
    for _ in range(1 + rng.randrange(6)):
        while True:
            i = (1 + rng.randrange(w - 2)) + (1 + rng.randrange(h - 2)) * w
            at = g.lua("local r = Game():GetRoom() if r:GetGridCollision(%d) ~= 0 then "
                "return 'x' end local p = r:GetGridPosition(%d) return p.X .. ',' .. p.Y"
                % (i, i))
            if at == "x":
                continue
            x, y = (float(v) for v in at.split(","))
            if math.hypot(x - px, y - py) >= 120:
                break
        typ, var = WAVE[rng.randrange(4)]
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%r, %r), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
        wave.append((typ, var))
    return wave


def episode(lib, path, rng, open_doors):
    g = IsaacGame(["--set-stage=1", "--set-stage-type=0"])
    g.sync()
    for _ in range(30):     # the recorder's settle frames (room fade-in)
        g.reply()
        g.sync()
    if not open_doors:
        g.lua(ARENA_LUA)
    wave = arena(g, rng)
    t = Trace(path)
    g.reply(["sync %d" % SYNC])
    status = (ctypes.c_int * STATUS)()
    held, frames, steps, start, room, result = 0, 0, 0, None, None, "timeout"
    while True:
        kind, args = g.sync()
        if kind != "F":
            record_sync(g, t, kind, args, held)
            g.reply(["held %d" % held])
            continue
        ents, blobs = sync_contents(g, kind, args)
        data = bytearray(t.build(g, kind, args, 0, ents, blobs))
        lib.isaac_play_import(bytes(data), len(data))
        lib.isaac_play_status(status)
        if start is None:
            start, room = status[1], status[2]
        done = None
        if status[2] != room:
            done = "left"           # out through an open door (the arena has no rooms)
        elif frames > 0 and status[1] <= 0:
            done = "died"
        elif frames > 0 and status[0] == 0:
            done = "cleared"
        elif frames % FRAMESKIP == 0:
            if steps == MAX_STEPS:
                done = "timeout"
            else:
                held = lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
        data[HELD_AT:HELD_AT + 4] = held.to_bytes(4, "little")
        t.write(bytes(data))
        frames += 1
        if done:
            result = done
            break
        g.reply(["held %d" % held])
    g.reply()
    g.close()
    t.close()
    return {"result": result, "steps": steps, "frames": frames, "wave": wave,
        "hurt": start - status[1], "records": t.n}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out_prefix")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--open-doors", action="store_true")
    a = ap.parse_args()
    lib = load_lib()
    assert lib.isaac_play_init(a.checkpoint.encode(), a.hidden, a.layers, a.seed)
    rng = random.Random(a.seed)
    out = []
    for k in range(a.episodes):
        r = episode(lib, "%s-ep%d.trace" % (a.out_prefix, k), rng, a.open_doors)
        out.append(r)
        print("episode %d: %s after %d steps (%d frames), wave %s, health lost %d"
            % (k, r["result"], r["steps"], r["frames"], r["wave"], r["hurt"]), flush=True)
    n = len(out)
    count = {k: sum(r["result"] == k for r in out) for k in ("cleared", "died", "left", "timeout")}
    print("%d episodes: cleared %d, died %d, left %d, timeouts %d, mean steps %.1f, "
        "mean health lost %.2f" % (n, count["cleared"], count["died"], count["left"],
        count["timeout"], sum(r["steps"] for r in out) / n, sum(r["hurt"] for r in out) / n))
