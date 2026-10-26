#!/usr/bin/env python3
# Records real-game traces for the parity tests (tests/test_isaac_parity.c).
#
#   python3 ocean/isaac/isaac_trace.py SCENARIO OUT.trace [--frames N] [--seed S]
#
# A trace is the game's own memory at sync points (mod/main.lua): after every game
# update ('F': update-list entities, the Room object and its grid entities), after every
# player update ('P': the player and every tear), before/after every NPC update ('B',
# 'A') and after every other entity update ('U'): that entity and the player; after an
# effect's Init ('I') nothing but the MT. Each record carries the global MT19937 state,
# the input mask held for the next reads and the sync's two arguments (frame numbers
# for 'F'/'P'; InitSeed and type or variant otherwise).
# Little-endian:
#   "ISTR" u32 version=1
#   record: u8 kind, i32 arg0, i32 arg1, u32 held, u32 mt_index, u32 mt[624],
#           ('F': arg0 isaac frame, arg1 game frame; 'P': arg0 isaac frame; else the
#           sync's own arguments)
#           u16 n_entities, n x (u64 address, i32 type, u32 size, bytes),
#           u16 n_blobs, n x (u32 tag, u64 address, u32 size, bytes)
#   blob tags: 1 Room object, 2 grid entity (address = its slot index), 3 sound state
#              (address = 60 Hz frame; i32 replay-until frame per sound id, then i32
#              sample count per sound id), 5 an entity's pending DamageEntry vector
#              (address = the entity; 0x38-byte entries), 6 Game fields (i32 stage,
#              stage type, difficulty, victory laps, challenge, u32 debug flags)
import argparse, random, struct
from isaac_game import G_MANAGER, IsaacGame

ROOM_SIZE = 0x4220
GRID_SIZE = 0xa40
MOVES = [0, 1, 2, 4, 8, 1 | 4, 1 | 8, 2 | 4, 2 | 8, 1 | 2, 4 | 8, 15]


class Trace:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(b"ISTR" + struct.pack("<I", 1))
        self.n = 0

    def record(self, g, kind, args, held, ents, blobs=()):
        a0 = args[1] if kind == "F" else args[0]
        a1 = args[0] if kind == "F" else args[1] if len(args) > 1 else -1
        if a0 >= 1 << 31:
            a0 -= 1 << 32
        mt, idx = g.mt()
        out = [struct.pack("<BiiII", ord(kind), a0, a1, held, idx),
            struct.pack("<624I", *mt), struct.pack("<H", len(ents))]
        for addr, b in ents:
            out.append(struct.pack("<QiI", addr, struct.unpack_from("<i", b, 0x30)[0], len(b)) + b)
        out.append(struct.pack("<H", len(blobs)))
        for tag, addr, b in blobs:
            out.append(struct.pack("<IQI", tag, addr, len(b)) + b)
        self.f.write(b"".join(out))
        self.n += 1


def room_blobs(g):
    room = g.room()
    rb = g.read(room, ROOM_SIZE)
    w, h = struct.unpack_from("<ii", rb, 0x14)
    blobs = [(1, room, rb)]
    for i in range(w * h):
        p = struct.unpack_from("<Q", rb, 0x30 + 8 * i)[0]
        if p:
            blobs.append((2, i, g.read(p, GRID_SIZE)))
    return blobs


def sound_blob(g):
    frame, until, samples = g.sounds()
    return (3, frame, struct.pack("<%di" % (2 * len(until)), *until, *samples))


def game_blob(g):
    a = g.game()
    return (6, a, struct.pack("<5iI", g.i32(a), g.i32(a + 4), g.i32(a + 0x296878),
        g.i32(a + 0x216210), g.i32(a + 0x215ea0), g.u32(a + 0x215e60)))


def damage_blobs(g, ents):
    out = []
    for addr, b in ents:
        begin, end = struct.unpack_from("<QQ", b, 0x8)
        if end > begin:
            out.append((5, addr, g.read(begin, end - begin)))
    return out


def typed(ents, *types):
    return [e for e in ents if struct.unpack_from("<i", e[1], 0x30)[0] in types]


def seeded(ents, seed):
    return [e for e in ents if struct.unpack_from("<I", e[1], 0x720)[0] == seed]


def record_sync(g, t, kind, args, held):
    ents = g.entities()
    if kind == "F":
        t.record(g, kind, args, held, ents, room_blobs(g) + [sound_blob(g), game_blob(g)]
            + damage_blobs(g, ents))
    elif kind == "P":
        t.record(g, kind, args, held, typed(ents, 1, 2))
    elif kind == "I":
        t.record(g, kind, args, held, [])
    else:
        t.record(g, kind, args, held, seeded(ents, args[0]) + typed(ents, 1))


# the start room's door centers (1x1 room) and the move that heads back inside from each
DOORS = [((40, 280), 2), ((600, 280), 1), ((320, 120), 8), ((320, 440), 4)]


def walk(g, t, frames, rng, shoot=False, bits=0):
    # random 8-way walking (and with shoot, single-direction shooting) in the start room,
    # turned back near doors so the run stays in it
    g.reply(["sync %d" % (1 | 16 | 1024 | (4 if shoot else 0) | bits)])
    held, left, n = 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            if left <= 0:
                held = rng.choice(MOVES)
                if shoot and rng.random() < 0.7:
                    held |= rng.choice([16, 32, 64, 128])
                left = rng.randint(1, 30)
            left -= 1
            x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
            for (dx, dy), back in DOORS:
                if abs(x - dx) < 70 and abs(y - dy) < 70:
                    held, left = (held & ~15) | back, 10
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def shoot(g, t, frames, rng):
    walk(g, t, frames, rng, True)


def pooters(g, t, frames, rng):
    # pooters (both variants) and black flies shooting and drifting while the player
    # walks and shoots; "debug 3" (infinite HP) keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(6):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % ((14, i % 2, x, y) if i < 4 else (13, 0, x, y)))
    walk(g, t, frames, rng, True, 2 | 8)


def flies(g, t, frames, rng):
    # black and attack flies spawned around the start room (while the game waits in the
    # pending 'F' sync), then walking and shooting among them; "debug 3" (infinite HP)
    # keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(6):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (13 if i % 2 else 18, x, y))
    walk(g, t, frames, rng, True, 2)


# ---- level dumps ----
# Every (stage, stage type) a normal run can generate; the console command "stage N[a|b]"
# sets type 0/1/2 and calls Level::Init
# Stage 9 (the Blue Womb) is generated by Level::generate_blue_womb, not
# Level::generate_dungeon, and is not ported yet, so it is not recorded.
# types 0/1/2 are the original/Afterbirth/WOTL floors of chapters 1-4; Sheol/Cathedral
# (stage 10) and the Dark Room/Chest (stage 11) only have their two, The Void one
LEVEL_STAGES = ([(st, ty) for st in range(1, 9) for ty in (0, 1, 2)]
    + [(10, 0), (10, 1), (11, 0), (11, 1), (12, 0)])
N_CFG_STAGES = 26
DESC_BASE, DESC_STRIDE = 0x18, 0x118
ROOMCONFIG = 0x9a78
PLAYER_LUA = ('local p=Isaac.GetPlayer(0) return string.format("%d,%d,%d,%d,%d,%d,%d,%d,%d", '
    'p:HasTrinket(0x52) and 1 or 0, p:HasTrinket(0x66) and 1 or 0, '
    'p:HasTrinket(0x6e) and 1 or 0, p:HasTrinket(0x6f) and 1 or 0, '
    'p:HasTrinket(0x70) and 1 or 0, p:HasCollectible(0x104) and 1 or 0, '
    'p:HasCollectible(0x226) and 1 or 0, p:GetTrinketMultiplier(), '
    'p:GetEffectiveMaxHearts())')


def level_inputs(g, first):
    # the state Level::Init reads and then mutates: the flags, the 0x215e84 block and (on
    # a run's first floor) the RoomConfig weights must be taken *before* the generation
    a = g.game()
    w = []
    if first:
        for st in range(N_CFG_STAGES):
            base = g.ptr(a + ROOMCONFIG + st * 0x38 + 0x28)
            cnt = g.i32(a + ROOMCONFIG + st * 0x38 + 0x30)
            if cnt:
                w.append((st, [g.f32(base + j * 0x48 + 0x20) for j in range(cnt)]))
    return (struct.unpack("<Q", g.read(a + 0x215e68, 8))[0], g.i32(a + 0x215e84),
        g.i32(a + 0x215e88), g.i32(a + 0x215e8c), w)


def level_blob(g, first, pre):
    # One floor's generation state and all 137 RoomDescriptors, plus the RoomConfig
    # weights on a run's first floor (they carry over between floors).
    a = g.game()
    u32, i32, f32, ptr = g.u32, g.i32, g.f32, g.ptr
    pools = []
    for s in range(N_CFG_STAGES):
        base = ptr(a + ROOMCONFIG + s * 0x38 + 0x28)
        pools.append((base, i32(a + ROOMCONFIG + s * 0x38 + 0x30)))
    stage = i32(a)
    out = [struct.pack("<II", u32(a + 0xbc44), u32(a + 0xbc58 + stage * 4))]
    out.append(struct.pack("<10i", stage, i32(a + 4), i32(a + 0x296878),
        i32(a + 0x216210), i32(a + 0x215ea0), i32(a + 0x2160cc), i32(a + 0x2160b0),
        i32(a + 0x2160c0), i32(a + 0x2160c8), a and g.read(a + 0x2160c9, 1)[0]))
    mgr = ptr(G_MANAGER)
    out.append(struct.pack("<6i", i32(mgr), i32(mgr + 0x1f0), g.read(a + 0x215ea5, 1)[0],
        pre[1], pre[2], pre[3]))
    out.append(struct.pack("<Q", pre[0]))
    out.append(struct.pack("<I", u32(a + 0xc)))
    out.append(struct.pack("<6i", i32(a + 0x99ac), i32(a + 0x99b0), i32(a + 0x99f0),
        i32(a + 0x99f4), i32(a + 0x99f8), i32(a + 0x9a14)))
    out.append(struct.pack("<I", u32(a + 0x9a10)))
    out.append(struct.pack("<II", 1 if first else 0, 0))
    out.append(struct.pack("<169i", *struct.unpack("<169i", g.read(a + 0x9708, 169 * 4))))
    el = g.room() + 0x15d0
    paddr = ptr(ptr(el + 0x70))
    facts = [int(x) for x in g.lua(PLAYER_LUA).split(",")]
    out.append(struct.pack("<7i", i32(paddr + 0x25b8), i32(paddr + 0x25c0),
        i32(paddr + 0x25bc), i32(paddr + 0x25b4), facts[8], i32(paddr + 0x25dc),
        i32(paddr + 0x25d0)))
    out.append(struct.pack("<8i", *facts[:8]))
    out.append(g.read(ptr(G_MANAGER) + 0x10 + 0x20, 512))   # PersistentGameData unlocks
    for i in range(137):
        d = a + DESC_BASE + i * DESC_STRIDE
        data = ptr(d + 0x10)
        pool, idx = 0xffff, 0
        ctype = cvar = csub = cshape = cdiff = cdoors = 0
        cw = 0.0
        if data:
            for s, (base, cnt) in enumerate(pools):
                if base and base <= data < base + cnt * 0x48:
                    pool, idx = s, (data - base) // 0x48
                    break
            ctype, cvar, csub = i32(data + 4), u32(data + 8), u32(data + 0xc)
            cshape, cdiff = i32(data + 0x3c), i32(data + 0x18)
            cdoors = u32(data + 0x28)
            cw = f32(data + 0x20)
        out.append(struct.pack("<iiiIIQ8iIiIIIi5iIf", i32(d), i32(d + 4), i32(d + 8),
            pool, idx, struct.unpack("<Q", g.read(d + 0x20, 8))[0],
            *struct.unpack("<8i", g.read(d + 0x28, 32)), u32(d + 0x50), i32(d + 0x4c),
            u32(d + 0x64), u32(d + 0x68), u32(d + 0x6c), i32(d + 0x110),
            ctype, cvar, csub, cshape, cdiff, cdoors, cw))
    if first:
        # the loaded stage pools' pre-generation RoomConfig weights (sparse: pools load
        # lazily)
        out.append(struct.pack("<I", len(pre[4])))
        for st, ws in pre[4]:
            out.append(struct.pack("<II", st, len(ws)))
            out.append(struct.pack("<%df" % len(ws), *ws))
    return b"".join(out)


def levels(g, t, frames, rng):
    # frames = number of run seeds; each floor is dumped while the game is parked at its
    # 'F' sync, so the memory reads and the seed writes cannot race the game thread
    n = max(1, frames)
    steps = [(k, st, ty) for k in range(n) for (st, ty) in LEVEL_STAGES]

    def cmd(st, ty):
        return "stage %d%s" % (st, "" if ty == 0 else "a" if ty == 1 else "b")

    seed = rng.getrandbits(32) or 1
    g.set_start_seed(seed)
    pre = level_inputs(g, True)
    g.reply(["exec " + cmd(steps[0][1], steps[0][2])])
    kind, args = g.sync()
    assert kind == "F", (kind, args)
    for i, (k, st, ty) in enumerate(steps):
        blob = level_blob(g, i == 0 or steps[i - 1][0] != k, pre)
        t.record(g, "L", (st, ty), 0, [], [(7, 0, blob)])
        if i + 1 == len(steps):
            break
        nk, nst, nty = steps[i + 1]
        if nk != k:
            seed = rng.getrandbits(32) or 1
            g.set_start_seed(seed)
        pre = level_inputs(g, nk != k)
        g.reply(["exec " + cmd(nst, nty)])
        kind, args = g.sync()
        assert kind == "F", (kind, args)


SCENARIOS = {"walk": (walk, ["--set-stage=1", "--set-stage-type=0"]),
    "levels": (levels, ["--set-stage=1", "--set-stage-type=0"]),
    "shoot": (shoot, ["--set-stage=1", "--set-stage-type=0"]),
    "flies": (flies, ["--set-stage=1", "--set-stage-type=0"]),
    "pooters": (pooters, ["--set-stage=1", "--set-stage-type=0"])}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=sorted(SCENARIOS))
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    fn, args = SCENARIOS[a.scenario]
    g = IsaacGame(args)
    g.sync()
    # let the run settle (room fade-in) before recording
    for _ in range(30):
        g.reply()
        g.sync()
    t = Trace(a.out)
    fn(g, t, a.frames, random.Random(a.seed))
    g.reply()
    g.close()
    print("%d records -> %s" % (t.n, a.out))
