#!/usr/bin/env python3
# Plays a trained policy in the real game as the env (ocean/isaac/isaac_env.h) plays it,
# one decision per env.frameskip logic frames, and records each episode as a trace that
# tests/test_isaac_parity.c then checks: the sim must follow the game under the policy's
# own inputs.
#
# floor (the training mode): a run from a new random start seed, set up as isaac_trace.py
# floors1 sets up the env's base states (Seeds::SetStartSeed, "stage 1", 30 settle frames
# standing still), played through its bosses (a boss room's bosses gone after they were
# seen alive) and down the trapdoors into the next floors, until the player dies or
# env.max_steps decisions pass without a new floor.
# arena (a test): the start room of a fresh run, marked uncleared with its doors shut as
# the env's reset shuts its base state (ARENA_LUA), 1..6 flies, attack flies and pooters on
# free cells at least 120 units from the player, until they are all dead (cleared), the
# player dies, or 900 decisions. --open-doors keeps the start room as the run left it
# (policies trained on the first arena; walking out ends the episode as "left").
#
#   python3 ocean/isaac/isaac_play.py CHECKPOINT.bin OUT_PREFIX [--mode floor|arena]
#       [--episodes N] [--seed S]
#
# The observation is built from the game's memory by the parity test's import and the env's
# is_observe, and the policy runs on the CPU (build/isaac/libisaac_play.so, isaac_play.c).
import argparse, ctypes, math, os, random
from isaac_game import IsaacGame
from isaac_trace import (ARENA_LUA, HELD_AT, Trace, level_blob, level_inputs, record_sync,
    sync_contents)

FRAMESKIP = 2       # config/isaac.ini [env]
MAX_STEPS = 900     # the arena's
FLOOR_STEPS = 4500  # config/isaac.ini [env] max_steps, per floor
# the walkthrough traces' syncs (isaac_trace.py walkthrough): a multi-room frames trace,
# with the familiar, bomb and laser updates (64/128/256) the parity test brackets
FLOOR_SYNC = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 | 2048
# the syncs of the flies/pooters traces (walk(..., shoot=True, bits=2 | 8)), with the same
SYNC = 1 | 2 | 4 | 8 | 16 | 64 | 128 | 256 | 1024 | 2048
WAVE = [(13, 0), (18, 0), (14, 0), (14, 1)]     # isaac_reset's r % 4
# isaac_play_status's ints: enemies, health, room index, room type, bosses, stage, cleared,
# dead (the game's death: its Dead flag, or no red, soul or bone hearts), then the hearts one
# by one (red, soul, black bits, eternal, bone, containers) and the Dead flag alone
STATUS = 15
RT_BOSS = 5         # eRoomType ROOM_BOSS
# isaac_play_act's answer when an assert failed in the runner (isaac_play.c PLAY_FAULT; a
# failed import answers 0): the run ends as a fault, as the env ends an episode
FAULT = 0xFFFFFFFF


def load_lib():
    lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "../../build/isaac/libisaac_play.so"))
    lib.isaac_play_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    lib.isaac_play_import.argtypes = [ctypes.c_char_p, ctypes.c_long]
    lib.isaac_play_act.argtypes = [ctypes.c_int]
    lib.isaac_play_act.restype = ctypes.c_uint32
    lib.isaac_play_status.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.isaac_play_decoder.restype = ctypes.POINTER(ctypes.c_float)
    lib.isaac_play_gru_state.restype = ctypes.POINTER(ctypes.c_float)
    lib.isaac_play_last_action.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.isaac_play_mask.restype = ctypes.POINTER(ctypes.c_uint8)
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
        ok = lib.isaac_play_import(bytes(data), len(data))
        if ok:
            lib.isaac_play_status(status)
        if start is None:
            start, room = status[1], status[2]
        done = None
        if not ok:
            done = "fault"
        elif status[2] != room:
            done = "left"           # out through an open door (the arena has no rooms)
        elif frames > 0 and status[7]:
            done = "died"
        elif frames > 0 and status[0] == 0:
            done = "cleared"
        elif frames % FRAMESKIP == 0:
            if steps == MAX_STEPS:
                done = "timeout"
            else:
                held = lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
                if held == FAULT:
                    done, held = "fault", 0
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


def floor_episode(lib, path, rng):
    g = IsaacGame(["--set-stage=1", "--set-stage-type=0"])
    g.sync()
    seed = rng.getrandbits(32) or 1
    g.set_start_seed(seed)
    g.reply(["exec stage 1"])
    kind, args = g.sync()
    assert kind == "F", kind
    g.reply(["sync %d" % FLOOR_SYNC])
    t = Trace(path)
    status = (ctypes.c_int * STATUS)()
    held, n, steps, floor_steps, result, where = 0, 0, 0, 0, "timeout", None
    rooms, cleared, bosses, boss_seen, stage, prev = set(), 0, 0, False, None, None
    while True:
        kind, args = g.sync()
        if kind != "F":
            record_sync(g, t, kind, args, held)
            g.reply(["held %d" % held])
            continue
        # the 30th frame after "stage 1" is the env's base state (floors1's settle frames)
        n += 1
        ents, blobs = sync_contents(g, kind, args)
        a = g.game()
        own = blobs
        if (g.i32(a), g.i32(a + 0x99f0)) != where:
            # the floor's state for the view's doors and minimap, on the first frame and at
            # every room or floor change (as isaac_watch.py sends it); the trace's first
            # record carries it as a walkthrough trace's does
            where = (g.i32(a), g.i32(a + 0x99f0))
            own = blobs + [(10, a, level_blob(g, False, level_inputs(g, False)))]
        view = t.build(g, kind, args, 0, ents, own)
        ok = lib.isaac_play_import(view, len(view))
        data = bytearray(t.build(g, kind, args, 0, ents, own if n == 1 else blobs))
        if ok:
            lib.isaac_play_status(status)
        s = tuple(status)
        if stage is None or s[5] > stage:
            stage, floor_steps, boss_seen = s[5], 0, False
        rooms.add((s[5], s[2]))
        if prev is not None and s[2] == prev[2] and not prev[6] and s[6]:
            cleared += 1
        if s[3] == RT_BOSS and s[4] > 0:
            boss_seen = True
        elif s[3] == RT_BOSS and boss_seen:
            bosses += 1
            boss_seen = False
        prev = s
        done = None
        if not ok:
            done = "fault"
        elif n > 29 and s[7]:
            done = "died"
        elif n >= 29 and (n - 29) % FRAMESKIP == 0:
            if floor_steps == FLOOR_STEPS:
                done = "timeout"
            else:
                held = lib.isaac_play_act(1 if steps == 0 else 0)
                steps += 1
                floor_steps += 1
                if held == FAULT:
                    done, held = "fault", 0
        data[HELD_AT:HELD_AT + 4] = held.to_bytes(4, "little")
        t.write(bytes(data))
        if done:
            result = done
            break
        g.reply(["held %d" % held])
    g.reply()
    g.close()
    t.close()
    return {"result": result, "steps": steps, "frames": n, "seed": seed, "rooms": len(rooms),
        "cleared": cleared, "bosses": bosses, "stage": stage, "records": t.n}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out_prefix")
    ap.add_argument("--mode", choices=("floor", "arena"), default="floor")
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
        path = "%s-ep%d.trace" % (a.out_prefix, k)
        if a.mode == "floor":
            r = floor_episode(lib, path, rng)
            print("episode %d: %s after %d steps (%d frames), start seed %08x, %d rooms "
                "entered, %d cleared, %d floors beaten, stage %d" % (k, r["result"], r["steps"],
                r["frames"], r["seed"], r["rooms"], r["cleared"], r["bosses"], r["stage"]),
                flush=True)
        else:
            r = episode(lib, path, rng, a.open_doors)
            print("episode %d: %s after %d steps (%d frames), wave %s, health lost %d"
                % (k, r["result"], r["steps"], r["frames"], r["wave"], r["hurt"]), flush=True)
        out.append(r)
    n = len(out)
    kinds = ("died", "timeout", "fault") if a.mode == "floor" else ("cleared", "died", "left",
        "timeout", "fault")
    print("%d episodes: %s, mean steps %.1f" % (n, ", ".join("%s %d" % (k, sum(r["result"] == k
        for r in out)) for k in kinds), sum(r["steps"] for r in out) / n))
    if a.mode == "floor":
        print("mean rooms entered %.2f, rooms cleared %.2f, floors beaten %.2f, deepest "
            "stage %d" % (sum(r["rooms"] for r in out) / n, sum(r["cleared"] for r in out) / n,
            sum(r["bosses"] for r in out) / n, max(r["stage"] for r in out)))
