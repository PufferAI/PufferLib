#!/usr/bin/env python3
# Records real-game traces for the parity tests (tests/test_isaac_parity.c).
#
#   python3 ocean/isaac/isaac_trace.py SCENARIO OUT.trace [--frames N] [--seed S]
#
# A trace is the game's own memory at sync points (mod/main.lua): after every game
# update ('F': update-list entities, the Room object and its grid entities), after every
# player update ('P': the player and every tear), before/after every NPC update ('B',
# 'A') and after every other entity update ('U'): that entity and the player; after an
# effect's Init ('I') and after every render ('R') nothing but the MT. Each record carries
# the global MT19937 state, the input mask held for the next reads and the sync's two
# arguments (frame numbers for 'F'/'P'/'R'; InitSeed and type or variant otherwise).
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
#              stage type, difficulty, victory laps, challenge, u32 debug flags; the room
#              descriptor's i32 flags, decoration, spawn and award seeds, i32 room index;
#              u32 lighting option, f32 darkness, u32 curses), 7 AwardSeed and
#              ShopItemDiscountIdx
import argparse, random, struct
from isaac_game import IsaacGame, G_MANAGER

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


def desc_blob(g):
    # RoomDescriptor+0x6c AwardSeed and +0x10c ShopItemDiscountIdx
    room = g.room()
    desc = g.ptr(room + 8)
    return (7, desc, struct.pack("<II", g.u32(desc + 0x6c), g.u32(desc + 0x10c)))


def sound_blob(g):
    frame, until, samples = g.sounds()
    return (3, frame, struct.pack("<%di" % (2 * len(until)), *until, *samples))


def game_blob(g):
    # the Game fields the sim models, the current room descriptor's flags and seeds
    # (Room+0x8 -> RoomDescriptor), Level's current room index, and the light pass inputs
    # (Manager+0xf0a8 lighting option, Game+0x1f5dd4 darkness, Level curses at Game+0xc)
    a = g.game()
    desc = g.ptr(g.room() + 8)
    m = g.ptr(G_MANAGER)
    return (6, a, struct.pack("<5iI5iIfI", g.i32(a), g.i32(a + 4), g.i32(a + 0x296878),
        g.i32(a + 0x216210), g.i32(a + 0x215ea0), g.u32(a + 0x215e60),
        g.i32(desc + 0x50) if desc else 0, g.i32(desc + 0x64) if desc else 0,
        g.i32(desc + 0x68) if desc else 0, g.i32(desc + 0x6c) if desc else 0,
        g.i32(a + 0x99f0), g.read(m + 0xf0a8, 1)[0], g.f32(a + 0x1f5dd4), g.u32(a + 0xc)))


def damage_blobs(g, ents):
    out = []
    for addr, b in ents:
        begin, end = struct.unpack_from("<QQ", b, 0x8)
        if end > begin:
            out.append((5, addr, g.read(begin, end - begin)))
    return out


def spawn_clear_award(g, t, held):
    # Room:SpawnClearAward through Lua while the game waits at an 'F' sync; the 'C'
    # record carries the state right after the call
    frame = g.sounds()[0]
    g.lua("Game():GetRoom():SpawnClearAward() return 1")
    ents = g.entities()
    t.record(g, "C", [frame, g.i32(g.game() + 0x1f5db4)], held, ents, [desc_blob(g)])


def typed(ents, *types):
    return [e for e in ents if struct.unpack_from("<i", e[1], 0x30)[0] in types]


def seeded(ents, seed):
    return [e for e in ents if struct.unpack_from("<I", e[1], 0x720)[0] == seed]


def record_sync(g, t, kind, args, held):
    ents = g.entities()
    if kind == "F":
        t.record(g, kind, args, held, ents, room_blobs(g) + [desc_blob(g), sound_blob(g),
            game_blob(g)] + damage_blobs(g, ents))
    elif kind == "P":
        t.record(g, kind, args, held, typed(ents, 1, 2))
    elif kind in ("I", "R"):
        t.record(g, kind, args, held, [])
    else:
        t.record(g, kind, args, held, seeded(ents, args[0]) + typed(ents, 1))


# the start room's door centers (1x1 room) and the move that heads back inside from each
DOORS = [((40, 280), 2), ((600, 280), 1), ((320, 120), 8), ((320, 440), 4)]


def walk(g, t, frames, rng, shoot=False, bits=0, award=False, stop=None):
    # random 8-way walking (and with shoot, single-direction shooting) in the start room,
    # turned back near doors so the run stays in it; with award, Room::SpawnClearAward is
    # called once on the first recorded frame; stop(g) ends the trace after a frame
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048 | (4 if shoot else 0) | bits)])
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
        if kind == "F" and award:
            award = False
            spawn_clear_award(g, t, held)
        g.reply(["held %d" % held])
        if kind == "F" and stop is not None and stop(g):
            break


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


def crawlers(g, t, frames, rng):
    # dips (both variants) and dart flies around the start room: the dips hop and splat,
    # the dart flies spiral in; "debug 3" keeps the run alive and the shooting kills them
    # so their hurt reactions run too
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(217, 0), (217, 1), (256, 0), (217, 0), (256, 0), (217, 1)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def fliers(g, t, frames, rng):
    # suckers, moters, level-2 and full flies, horfs and psychic horfs around the start
    # room; walking and shooting kills them so their death bursts (sucker ring, moter
    # split, full fly ring, psychic shards) run too; "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(61, 0), (80, 0), (214, 0), (249, 0), (12, 0), (248, 0)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def rocks(g, cells):
    # grid entities to path around: rocks (2) and pits (7) at grid (x, y) of a 1x1 room
    for (cx, cy), kind in cells:
        g.lua("Isaac.GridSpawn(%d, 0, Vector(%d, %d), true) return 1"
            % (kind, 40 + 40 * cx, 120 + 40 * cy))


def spawn(g, type, variant, x, y):
    g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
        % (type, variant, x, y))


def gapers(g, t, frames, rng):
    # the gaper family around the start room: rocks and pits to path around
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2), ((6, 4), 2),
        ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7), ((2, 4), 2), ((12, 4), 2)])
    for i, (type, variant) in enumerate([(10, 0), (10, 1), (10, 2), (208, 0)]):
        spawn(g, type, variant, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def squirts(g, t, frames, rng):
    # four squirts around the start room; the shooting kills them, which spawns two dips
    # each (a variant 1 squirt spawns clotties instead, which needs the pathfinder AI, so
    # only variant 0 is spawned here); "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(220, 0), (220, 0), (220, 0), (220, 0)]
    for i, (typ, var) in enumerate(wave):
        x, y = 160 + 120 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


PICKUPS = [(10, 1), (10, 2), (10, 3), (10, 4), (10, 5), (10, 6), (10, 7), (10, 8),
    (10, 9), (10, 10), (10, 11), (20, 1), (20, 2), (20, 3), (20, 4), (20, 6), (30, 1),
    (30, 2), (30, 3), (30, 4), (40, 1), (40, 2), (40, 4), (70, 1), (300, 1), (350, 1),
    (90, 1), (69, 0), (50, 1)]


def pickups(g, t, frames, rng):
    # a pickup of every kind on a grid in the start room, plus a priced coin (shop item);
    # the room-clear award is called on the first recorded frame. Two red hearts of room
    # and 10 coins let the red-heart and shop-item pickups happen.
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddHearts(-4) return 1")
    g.lua("Isaac.GetPlayer(0):AddCoins(10) return 1")
    for i, (v, st) in enumerate(PICKUPS):
        x, y = 120 + 80 * (i % 6), 160 + 40 * (i // 6)
        g.lua("Isaac.Spawn(5, %d, %d, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (v, st, x, y))
    g.lua("local e = Isaac.Spawn(5, 20, 1, Vector(120, 360), Vector(0, 0), nil) "
        "e:ToPickup().Price = 3 return 1")
    walk(g, t, frames, rng, bits=32, award=True)


PILE = [(10, 1), (10, 2), (10, 3), (10, 4), (10, 5), (10, 6), (10, 7), (10, 8), (10, 9),
    (10, 10), (10, 11), (20, 1), (20, 2), (20, 3), (20, 4), (20, 6), (30, 1), (30, 2),
    (30, 3), (30, 4), (40, 1), (40, 2), (40, 4), (70, 1), (300, 1), (300, 2), (300, 3),
    (350, 1), (90, 1), (69, 0), (50, 1)]


def pile(g, t, frames, rng):
    # every pickup kind stacked on the standing player: all acquisition paths run in list
    # order (the pedestal is left to its own trace)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddHearts(-4) return 1")
    g.lua("Isaac.GetPlayer(0):AddCoins(10) return 1")
    for v, st in PILE:
        g.lua("Isaac.Spawn(5, %d, %d, Isaac.GetPlayer(0).Position, Vector(0, 0), nil) return 1"
            % (v, st))
    g.lua("local e = Isaac.Spawn(5, 20, 1, Isaac.GetPlayer(0).Position, Vector(0, 0), nil) "
        "e:ToPickup().Price = 3 return 1")
    g.reply(["sync %d" % (1 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def pedestal(g, t, frames, rng):
    # the collectible pedestal at the standing player: the trace stops a few frames after
    # the item is queued (AddCollectible is the items slice)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.Spawn(5, 100, 1, Isaac.GetPlayer(0).Position, Vector(0, 0), nil) return 1")
    g.reply(["sync %d" % (1 | 16 | 32 | 1024 | 2048)])
    n = extra = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])
        if kind == "F" and struct.unpack_from("<B", typed(g.entities(), 1)[0][1], 0x2605)[0]:
            extra += 1
            if extra == 5:
                break
def gushers(g, t, frames, rng):
    # the gusher family: blood shots in the direction of travel, splats, blubber's burst
    # and the black globin's body throwing spiders
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2), ((6, 4), 2),
        ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7), ((2, 4), 2), ((12, 4), 2)])
    # no Splasher (238): its shots explode, and the explosion's BombDamage is the bombs
    # slice's (is_proj_update asserts on it)
    for i, (type, variant) in enumerate([(11, 0), (11, 1), (210, 0), (211, 0), (280, 0)]):
        spawn(g, type, variant, 120 + 80 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def clotties(g, t, frames, rng):
    # clotty, clot and I.Blob hopping, spitting, and the Mega Clotty ring attack
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2), ((6, 4), 2),
        ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7), ((2, 4), 2), ((12, 4), 2)])
    for i, (type, variant) in enumerate([(15, 0), (15, 1), (15, 2), (282, 0)]):
        spawn(g, type, variant, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def mulligans(g, t, frames, rng):
    # Mulligans walking at the player and bursting into flies on death (the Mulligoon's
    # bomb and the Mulliboom's blast need the bombs slice, so only the plain one)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2), ((6, 4), 2),
        ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7), ((2, 4), 2), ((12, 4), 2)])
    for i in range(3):
        spawn(g, 16, 0, 120 + 160 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def maws(g, t, frames, rng):
    # maws and red maws around the start room: they track the player, spit, and the red
    # ones burst into a ring of shots when killed; "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(26, 0), (26, 1), (26, 0), (26, 1), (26, 0), (26, 1)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


SCENARIOS = {"walk": (walk, ["--set-stage=1", "--set-stage-type=0"]),
    "gushers": (gushers, ["--set-stage=1", "--set-stage-type=0"]),
    "clotties": (clotties, ["--set-stage=1", "--set-stage-type=0"]),
    "mulligans": (mulligans, ["--set-stage=1", "--set-stage-type=0"]),
    "gapers": (gapers, ["--set-stage=1", "--set-stage-type=0"]),
    "pickups": (pickups, ["--set-stage=1", "--set-stage-type=0"]),
    "pedestal": (pedestal, ["--set-stage=1", "--set-stage-type=0"]),
    "pile": (pile, ["--set-stage=1", "--set-stage-type=0"]),
    "shoot": (shoot, ["--set-stage=1", "--set-stage-type=0"]),
    "flies": (flies, ["--set-stage=1", "--set-stage-type=0"]),
    "pooters": (pooters, ["--set-stage=1", "--set-stage-type=0"]),
    "fliers": (fliers, ["--set-stage=1", "--set-stage-type=0"]),
    "crawlers": (crawlers, ["--set-stage=1", "--set-stage-type=0"]),
    "squirts": (squirts, ["--set-stage=1", "--set-stage-type=0"]),
    "maws": (maws, ["--set-stage=1", "--set-stage-type=0"])}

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
