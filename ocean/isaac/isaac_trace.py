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
#              ShopItemDiscountIdx, 8 the player's collectible counts, 9 a fireplace's
#              ember vector (address = its grid slot), 10 the floor's generation state
#              (level_blob: run facts, the 13x13 grid, the 137 RoomDescriptors),
#              11 ai_larryjr's PositionTrail deques (trail_blobs: each segment's two
#              deque sizes and top 8 entries), 12 the player's per-collectible RNG vector
#              (Entity_Player+0x2958: 16-byte RNG states, one per collectible id; the seeds
#              come from the spawn seed, so they cannot be recomputed from the recorded
#              InitSeed)
# Blob 15 holds the player's per-card RNG vector (+0x29a0), also seeded from spawn seed.
# The direct descent scenario additionally records blob 14: StageTransition state, followed
# on F records by NightmareScene's shuffled file order and current index; its first floor
# dump also carries the loaded pools' RoomConfig weights as they are at that frame (the next
# floor picks from pools its Level::Init does not reset).
import argparse, os, random, re, struct, subprocess
from isaac_game import IsaacGame, G_MANAGER

ROOM_SIZE = 0x4220
GRID_SIZE = 0xa40
MOVES = [0, 1, 2, 4, 8, 1 | 4, 1 | 8, 2 | 4, 2 | 8, 1 | 2, 4 | 8, 15]


def build_record(g, kind, args, held, ents, blobs=()):
    # one record's bytes (the held mask sits at offset 9: HELD_AT); an 'X' record is an
    # 'F' sync's state again, after a Lua call
    f = kind in ("F", "X")
    a0 = args[1] if f else args[0]
    a1 = args[0] if f else args[1] if len(args) > 1 else -1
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
    return b"".join(out)


class Trace:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "wb")
        self.f.write(b"ISTR" + struct.pack("<I", 1))
        self.n = 0

    def close(self):
        # compressed in place (zstd, ~300x: the records repeat almost everything); the parity
        # test reads raw and compressed traces alike
        self.f.close()
        subprocess.run(["zstd", "-3", "-q", "-f", self.path, "-o", self.path + ".zst"],
            check=True)
        os.replace(self.path + ".zst", self.path)

    def build(self, g, kind, args, held, ents, blobs=()):
        return build_record(g, kind, args, held, ents, blobs)

    def write(self, data):
        self.f.write(data)
        self.n += 1

    def record(self, g, kind, args, held, ents, blobs=()):
        self.write(self.build(g, kind, args, held, ents, blobs))


HELD_AT = 9


def room_blobs(g):
    room = g.room()
    rb = g.read(room, ROOM_SIZE)
    w, h = struct.unpack_from("<ii", rb, 0x14)
    blobs = [(1, room, rb)]
    for i in range(w * h):
        p = struct.unpack_from("<Q", rb, 0x30 + 8 * i)[0]
        if p:
            b = g.read(p, GRID_SIZE)
            blobs.append((2, i, b))
            if struct.unpack_from("<i", b, 8)[0] == 13:
                start, end = struct.unpack_from("<QQ", b, 0xa20)
                blobs.append((9, i, g.read(start, end - start) if end != start else b""))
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
    # (Manager+0xf0a8 lighting option, Game+0x1f5dd4 darkness, Level curses at Game+0xc);
    # then the clear branch's level state: the descriptor's ListIndex, Level's last boss
    # room ListIndex (+0x99f8) and state flags (+0x9a70), Manager+0x228, and the clear
    # award's L-room test (the descriptor's RoomConfig::Room Shape, +0x3c)
    a = g.game()
    desc = g.ptr(g.room() + 8)
    cfg = g.ptr(desc + 0x10) if desc else 0
    m = g.ptr(G_MANAGER)
    # last, the devil room chance's inputs: Level's second RNG (+0x99c4, which its roll
    # draws), Level+9 DevilRoomDisabled, Game+0x215e74 the last devil door's stage and the
    # room's red-heart damage byte (Room+0x15c0)
    room = g.room()
    return (6, a, struct.pack("<5iI5iIfIiiQii4Iiiif", g.i32(a), g.i32(a + 4),
        g.i32(a + 0x296878), g.i32(a + 0x216210), g.i32(a + 0x215ea0), g.u32(a + 0x215e60),
        g.i32(desc + 0x50) if desc else 0, g.i32(desc + 0x64) if desc else 0,
        g.i32(desc + 0x68) if desc else 0, g.i32(desc + 0x6c) if desc else 0,
        g.i32(a + 0x99f0), g.read(m + 0xf0a8, 1)[0], g.f32(a + 0x1f5dd4), g.u32(a + 0xc),
        g.i32(desc + 8) if desc else 0, g.i32(a + 0x99f8),
        struct.unpack("<Q", g.read(a + 0x9a70, 8))[0], g.i32(m + 0x228),
        g.i32(cfg + 0x3c) if cfg else 0, *struct.unpack("<4I", g.read(a + 0x99c4, 16)),
        g.read(a + 9, 1)[0], g.i32(a + 0x215e74), g.read(room + 0x15c0, 1)[0],
        g.f32(a + 0x99d4)))


def fortunes_blob(g):
    # Game+0xbb78 the Fortunes RNG (Seed, Shift0..2): show_random/ShowSeed draw it, and its
    # seed comes from Game::Start's Seeds RNG, which is not in the trace otherwise
    a = g.game() + 0xbb78
    return (13, a, g.read(a, 16))


def pill_pool_blob(g):
    # ItemPool::Init's pill RNG and colour table; these can change after initialization.
    a = g.game() + 0xa0f0
    return (15, a, g.read(a + 0x75c, 16) + g.read(a + 0x8ac, 56)
        + struct.pack("<IiI", g.u32(g.game() + 0xbc44),
            g.i32(g.ptr(G_MANAGER) + 0xf0b0), g.u32(a)))


def item_blob(g, ents):
    # the player's collectible count vector (Entity_Player+0x28d8, ItemConfig-sized): a Lua
    # or pickup AddCollectible between frames changes it, and every stat follows from it
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] != 1:
            continue
        begin, end = struct.unpack_from("<QQ", b, 0x28d8)
        # ItemConfig-sized (553 ids); anything else is not the count vector
        assert end > begin and end - begin <= 4 * 600, (hex(begin), hex(end))
        return [(8, addr, g.read(begin, end - begin))]
    return []


def item_rng_blob(g, ents):
    # the per-collectible RNG states (Entity_Player+0x2958): Entity_Player::Init seeds them
    # from the spawn seed, and check_familiar draws each new familiar's spawn seed from the
    # item's entry, so the sim has to import them like the counts
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] != 1:
            continue
        begin, end = struct.unpack_from("<QQ", b, 0x2958)
        assert end > begin and end - begin <= 16 * 600, (hex(begin), hex(end))
        return [(12, addr, g.read(begin, end - begin))]
    return []


def card_rng_blob(g, ents):
    # Entity_Player::Init's per-card RNGs, seeded from the unrecorded spawn seed (blob 17;
    # the first card traces recorded it as 15, which the pill pool's blob also uses)
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] == 1:
            begin, end = struct.unpack_from("<QQ", b, 0x29a0)
            assert end > begin and end - begin <= 16 * 100, (hex(begin), hex(end))
            return [(17, addr, g.read(begin, end - begin))]
    return []


def pill_counts_blob(g, ents):
    # Entity_Player::UsePill increments this ItemConfig-sized vector.
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] == 1:
            begin, end = struct.unpack_from("<QQ", b, 0x2908)
            assert end - begin == 47 * 4, (hex(begin), hex(end))
            return [(16, addr, g.read(begin, end - begin))]
    return []


def swallowed_trinkets_blob(g, ents):
    # Entity_Player::HasTrinket reads the byte vector at +0x28c0.
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] == 1:
            begin, end = struct.unpack_from("<QQ", b, 0x28c0)
            assert 0 <= end - begin <= 256, (hex(begin), hex(end))
            return [(19, addr, g.read(begin, end - begin))]
    return []


def effects_blob(g, ents):
    # Entity_Player+0x2780: the TemporaryEffects vector of 16-byte {ItemConfig::Item*,
    # count, cooldown} entries (blob 20); each Item pointer is replaced by the Item's i32
    # ItemType (+0) and id (+4), which name it in the sim
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] == 1:
            begin, end = struct.unpack_from("<QQ", b, 0x2780)
            assert 0 <= end - begin <= 16 * 16 and (end - begin) % 16 == 0, (
                hex(begin), hex(end))
            raw = g.read(begin, end - begin) if end > begin else b""
            out = b""
            for k in range(0, len(raw), 16):
                item, count, cooldown = struct.unpack_from("<Qii", raw, k)
                out += g.read(item, 8) + struct.pack("<ii", count, cooldown)
            return [(20, addr, out)]
    return []


def history_blob(g):
    # Game+0xa0d8 History: the vector of 24-byte HistoryItems AddCollectible appends (the
    # collectible at +4); Room::SpawnClearAward's special boss awards look it up. An empty
    # History is an empty blob (a trace without blob 18 predates it)
    a = g.game() + 0xa0d8
    begin, end = struct.unpack("<QQ", g.read(a, 16))
    assert 0 <= end - begin <= 24 * 1000 and (end - begin) % 24 == 0, (hex(begin), hex(end))
    return [(18, a, g.read(begin, end - begin) if end > begin else b"")]


def damage_blobs(g, ents):
    out = []
    for addr, b in ents:
        begin, end = struct.unpack_from("<QQ", b, 0x8)
        if end > begin:
            out.append((5, addr, g.read(begin, end - begin)))
    return out


# ai_larryjr's and ai_pin's deques (NPC+0xf30, NPC+0xf80): std::deque<Vector2>
LARRY_TYPES = (0x13, 0x59, 0xef, 0x3e)
DEQUE_BUF = 64     # elements per node (512-byte nodes, 8-byte Vector2)
TRAIL_TOP = 16     # entries each 'F' record keeps (the sim's IS_TRAIL)


def deque_size(g, a, off):
    # libstdc++ deque::size() from the two iterators at off (start: +0x10, finish: +0x30)
    cur, first, last, node = struct.unpack("<4Q", g.read(a + off + 0x10, 0x20))
    fcur, ffirst, _, fnode = struct.unpack("<4Q", g.read(a + off + 0x30, 0x20))
    return ((fcur - ffirst) // 8 + (fnode - node) // 8 * DEQUE_BUF - DEQUE_BUF
        + (last - cur) // 8)


def deque_at(g, a, off, i):
    # element i's address (libstdc++ deque iterator arithmetic over its node map): the
    # first (size - i) entries of the current node follow cur, then the previous node's
    cur, first, last, node = struct.unpack("<4Q", g.read(a + off + 0x10, 0x20))
    k = (cur - first) // 8 + i
    if k < (last - first) // 8:
        return cur + 8 * i
    base = struct.unpack("<Q", g.read(node + 8 * (k // DEQUE_BUF), 8))[0]
    return base + 8 * (k % DEQUE_BUF)


def trail_blobs(g, ents):
    # ai_larryjr's and ai_pin's deques: the real size and the top entries (a body reads
    # its own delay off its parent's; the deque's buffer is outside the recorded entity)
    out = []
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] not in LARRY_TYPES:
            continue
        n = deque_size(g, addr, 0xf30)
        assert n == deque_size(g, addr, 0xf80), n
        p = [struct.pack("<I", n)]
        for i in range(min(n, TRAIL_TOP)):
            p.append(g.read(deque_at(g, addr, 0xf30, i), 8))
            p.append(g.read(deque_at(g, addr, 0xf80, i), 8))
        out.append((11, addr, b"".join(p)))
    return out


def homing_blobs(g, ents):
    # Entity_Laser's HomingLaser vectors are heap-backed, unlike its inline state.
    out = []
    for addr, b in ents:
        if struct.unpack_from("<i", b, 0x30)[0] != 7 or not b[0x765]:
            continue
        parts = []
        for off, stride, limit in ((0x790, 8, 51), (0x7a8, 8, 51),
                                   (0x7c0, 8, 51), (0x7e0, 24, 130)):
            begin, end = struct.unpack_from("<QQ", b, off)
            size = end - begin
            assert 0 <= size <= stride * limit and size % stride == 0
            parts.append(struct.pack("<I", size // stride))
            if size:
                parts.append(g.read(begin, size))
        out.append((21, addr, b"".join(parts)))
    return out


def spawn_clear_award(g, t, held):
    # Room:SpawnClearAward through Lua while the game waits at an 'F' sync; the 'C'
    # record carries the state right after the call
    frame = g.sounds()[0]
    g.lua("Game():GetRoom():SpawnClearAward() return 1")
    ents = g.entities()
    t.record(g, "C", [frame, g.i32(g.game() + 0x1f5db4)], held, ents, [desc_blob(g)])


def lua_between_frames(g, t, args, held, code):
    # a Lua call while the game waits at an 'F' sync, after its record: the 'X' record
    # carries the whole state right after the call, which the parity test imports as the
    # state the next frame starts from (the 'F' before it still checks the frame)
    g.lua(code)
    ents, blobs = sync_contents(g, "F", args)
    t.record(g, "X", args, held, ents, blobs)


def typed(ents, *types):
    return [e for e in ents if struct.unpack_from("<i", e[1], 0x30)[0] in types]


def seeded(ents, seed):
    return [e for e in ents if struct.unpack_from("<I", e[1], 0x720)[0] == seed]


def sync_contents(g, kind, args, extra=()):
    # the entities and blobs a sync's record carries
    ents = g.entities()
    if kind == "F":
        return ents, (room_blobs(g) + [desc_blob(g), sound_blob(g), game_blob(g)]
            + item_blob(g, ents) + item_rng_blob(g, ents) + card_rng_blob(g, ents)
            + pill_counts_blob(g, ents) + swallowed_trinkets_blob(g, ents)
            + effects_blob(g, ents)
            + damage_blobs(g, ents) + history_blob(g)
            + trail_blobs(g, ents) + homing_blobs(g, ents)
            + [fortunes_blob(g), pill_pool_blob(g)] + list(extra))
    if kind == "P":
        return typed(ents, 1, 2), []
    if kind in ("I", "R"):
        return [], []
    # only the NPC/tear/projectile the sync is about: the player's own state is recorded at
    # every player update and every 'F' frame, and its 0x3918-byte copy in each of these
    # records was most of a boss fight's file size
    ents = seeded(ents, args[0])
    return ents, homing_blobs(g, ents)


def record_sync(g, t, kind, args, held, extra=()):
    ents, blobs = sync_contents(g, kind, args, extra)
    t.record(g, kind, args, held, ents, blobs)


# the start room's door centers (1x1 room) and the move that heads back inside from each
DOORS = [((40, 280), 2), ((600, 280), 1), ((320, 120), 8), ((320, 440), 4)]


def shoot_at(x, y, tx, ty):
    # the shoot buttons (16 left, 32 right, 64 up, 128 down) towards (tx, ty)
    m = 0
    if tx < x - 6:
        m |= 16
    elif tx > x + 6:
        m |= 32
    if ty < y - 6:
        m |= 64
    elif ty > y + 6:
        m |= 128
    return m


def enemies(g):
    # [(x, y)] of the room's active enemies (Entity:IsActiveEnemy), through Lua
    s = g.lua('local o={} for _,e in ipairs(Isaac.GetRoomEntities()) do '
        'if e:IsActiveEnemy(false) then o[#o+1]=string.format("%.0f,%.0f", e.Position.X, '
        'e.Position.Y) end end return table.concat(o, ";")')
    out = []
    for e in s.split(";"):
        if e:
            x, y = e.split(",")
            out.append((float(x), float(y)))
    return out


def pedestals(g):
    # [(x, y)] of the room's collectible pedestals that still hold an item, through Lua
    s = g.lua('local o={} for _,e in ipairs(Isaac.GetRoomEntities()) do '
        'if e.Type == 5 and e.Variant == 100 and e.SubType ~= 0 then '
        'o[#o+1]=string.format("%.0f,%.0f", e.Position.X, e.Position.Y) end end '
        'return table.concat(o, ";")')
    out = []
    for e in s.split(";"):
        if e:
            x, y = e.split(",")
            out.append((float(x), float(y)))
    return out


def walkthrough(g, t, frames, rng, descend=False, curse=0, spawn=None, onehit=True,
        camp=None, backtrack=False, godmode=True, grab=False, bits=0):
    # a doorway walk across the whole real floor the recorder launched on (--set-stage=N):
    # at every room the walk picks a door whose target was never visited yet (a
    # depth-first walk of the floor), shoots the room clear (debug 4's one-hit kills,
    # debug 3 keeps the run alive) and walks into the door. The player stands still and
    # shoots while an enemy is alive: the doors are shut until the room is cleared
    # the floor is generated from the run's start seed, so the same --seed gives the same
    # floor: Seeds::SetStartSeed's stage seeds, then "stage N" = Level::SetStage + Init
    seed = rng.getrandbits(32) or 1
    g.set_start_seed(seed)
    stage = g.i32(g.game())
    g.reply(["exec stage %d" % stage])
    kind, args = g.sync()
    assert kind == "F", (kind, args)
    print("start seed %08x, stage %d" % (seed, stage))
    if godmode:
        g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    if onehit:
        g.lua('Isaac.ExecuteCommand("debug 4") return 1')
    if callable(camp):
        camp = camp(g)   # a camp room picked on the floor just generated
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048 | bits)])
    held, n, cell, target = 0, 0, -1, None
    parents, visits, hop, camp_left = {}, {}, -1, 0
    lastx, lasty, stuck, fight, wander = 0.0, 0.0, 0, 0, 0
    pre, floor = None, stage
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            if curse and n == 1:
                a0 = g.game()
                g.write(a0 + 0xc, struct.pack("<I", g.u32(a0 + 0xc) | curse))
            a = g.game()
            new_floor = g.i32(a)
            if new_floor != floor:
                extra = [(10, a, level_blob(g, False, pre))]
                floor, cell, parents, visits = new_floor, -1, {}, {}
            c = g.i32(a + 0x99f0)
            if c != cell:
                prev, cell = cell, c
                if cell not in parents:
                    parents[cell] = prev
                visits[cell] = visits.get(cell, 0) + 1
                fight = 0
                target = None
                if spawn is not None:
                    spawn(g, cell)
                if camp is not None:
                    grid, nb = level_graph(g)
                    hop = route_first_hop(grid, nb, cell, camp)
            # the depth-first walk wants an unvisited room behind the door, then the room
            # it came from, and otherwise the least visited one, so a walk on a floor whose
            # rooms were all seen (or one a Curse of the Maze reroll moved the player
            # across) keeps walking instead of standing still. The pick is redone while it
            # found nothing: a room whose doors are still shut opens them when it clears
            if target is None:
                best = None
                for s, pos, var, state, nb in doors_of(g):
                    # only a door that is open (state 2) is walkable: a hidden (0/7),
                    # locked (1/2/3/5, shut) or barred (4) door is a wall to the walk
                    if state != 2 or var not in (1, 8) or nb < 0:
                        continue
                    if camp is not None and nb == hop:
                        score = -2
                    elif backtrack and nb == parents[cell]:
                        score = -1
                    elif nb not in parents:
                        score = 0
                    elif nb == parents[cell]:
                        score = 1
                    else:
                        score = 2 + visits.get(nb, 0)
                    if best is None or score < best[0]:
                        best = (score, s, pos)
                if best is not None:
                    s, pos = best[1], best[2]
                    target = (pos[0] + DOOR_OFFSETS[s % 4][0],
                        pos[1] + DOOR_OFFSETS[s % 4][1], DOOR_MOVES[s % 4])
            x, y = player_xy(g)
            es = enemies(g)
            if camp is not None and camp_desc_of(g, cell) == camp:
                # the target room: keep moving so the camera scrolls while its enemies
                # shoot (no shooting back, so their AIs live); with grab, walk onto the
                # nearest item pedestal first
                peds = pedestals(g) if grab else []
                if peds:
                    px, py = min(peds, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
                    held = steer(x, y, px, py)
                else:
                    if camp_left <= 0:
                        held = rng.choice(MOVES)
                        camp_left = rng.randint(1, 20)
                    camp_left -= 1
            elif es:
                ex, ey = min(es, key=lambda e: (e[0] - x) ** 2 + (e[1] - y) ** 2)
                # Aim along one axis and move onto its line of fire. After a long fight,
                # walk around obstacles instead of repeatedly shooting the same rock.
                fight += 1
                dx, dy = ex - x, ey - y
                if abs(dx) >= abs(dy):
                    held = (32 if dx > 0 else 16) | (8 if dy > 6 else 4 if dy < -6 else 0)
                else:
                    held = (128 if dy > 0 else 64) | (2 if dx > 6 else 1 if dx < -6 else 0)
                left, top, right, bottom = struct.unpack("<ffff",
                    g.read(g.room() + 0x1c, 16))
                if fight > 90 and (fight // 60) % 2:
                    if fight % 30 == 0:
                        wander = rng.choice(MOVES)
                    held = (held & ~15) | wander
                elif x - left < 70 or right - x < 70 or y - top < 70 or bottom - y < 70:
                    held = (held & ~15) | steer(x, y, (left + right) / 2, (top + bottom) / 2)
            elif descend and floor == stage and g.i32(g.room() + 0x10) == 5:
                room = g.room()
                w, h = struct.unpack("<ii", g.read(room + 0x14, 8))
                rb = g.read(room, 0x30 + 8 * w * h)
                trap = None
                for i in range(w * h):
                    ptr = struct.unpack_from("<Q", rb, 0x30 + 8 * i)[0]
                    if ptr and g.i32(ptr + 8) == 17:
                        trap = (40 + 40 * (i % w), 120 + 40 * (i // w))
                        break
                held = steer(x, y, *trap) if trap else 0
            elif target is not None:
                # the door's own direction once the walk reaches its entry point
                held = steer(x, y, target[0], target[1]) or target[2]
            else:
                held = rng.choice(MOVES)
            # a rock or pit between the player and where he is walking: wander a little
            if (x - lastx) ** 2 + (y - lasty) ** 2 < 4:
                stuck += 1
            else:
                stuck = 0
            lastx, lasty = x, y
            if stuck > 12:
                held = (held & ~15) | rng.choice(MOVES)
                if stuck > 40:
                    stuck = 0
            if backtrack and visits[cell] > 1:
                held = 0
            if n == 1:
                pre = level_inputs(g, False)
                extra = [(10, g.game(), level_blob(g, False, pre))]
            elif descend:
                pre = level_inputs(g, False)
        record_sync(g, t, kind, args, held, extra)
        g.reply(["held %d" % held])
        if not godmode and kind == "F" and player_hearts(g) < 1:
            break   # without debug 3 the walk ends where the player dies


def camp_desc_of(g, cell):
    a = g.game()
    if cell < 0 or cell >= 169:
        return -2
    return struct.unpack("<i", g.read(a + 0x9708 + 4 * cell, 4))[0]


def first_l_room(g):
    # the descriptor of the floor's first L-shaped room (its RoomConfig's Shape, +0x3c, 9
    # to 12)
    a = g.game()
    for d in sorted(set(c for c in struct.unpack("<169i", g.read(a + 0x9708, 169 * 4))
            if c >= 0)):
        data = struct.unpack("<Q", g.read(a + DESC_BASE + d * DESC_STRIDE + 0x10, 8))[0]
        if data and 9 <= g.i32(data + 0x3c) <= 12:
            print("camping in L room descriptor %d" % d)
            return d
    raise RuntimeError("no L room on this floor: record another --seed")


def player_addr(g):
    for a, b in g.entities():
        if struct.unpack_from("<i", b, 0x30)[0] == 1:
            return a
    raise RuntimeError("no player")


def maze(g, t, frames, rng):
    # the curse of the maze (Level curses bit 0x20): the player is put into an open door of
    # the current room whenever no room transition runs, so every walk changes rooms and
    # every Level::ChangeRoom rolls the curse's 1-in-10 room reroll (and its 1-in-5
    # room swap). The rooms ping-pong, so the room entered is a visited one and its doors
    # stay open without fighting
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            a = g.game()
            if n == 1:
                g.write(a + 0xc, struct.pack("<I", g.u32(a + 0xc) | 0x20))
            if g.i32(a + 0xa9e8) == 0:
                doors = [d for d in doors_of(g) if d[2] in (1, 8) and d[3] == 2]
                if doors:
                    slot, pos = doors[0][0], doors[0][1]
                    off = DOOR_OFFSETS[slot % 4]
                    g.lua("Isaac.GetPlayer(0).Position = Vector(%d, %d) return 1"
                        % (pos[0] + off[0], pos[1] + off[1]))
            if n == 1:
                pre = level_inputs(g, False)
                extra = [(10, a, level_blob(g, False, pre))]
        record_sync(g, t, kind, args, 0, extra)
        g.reply(["held 0"])


def secretbomb(g, t, frames, rng):
    # a bomb on a secret room's wall: the blast destroys the hidden door grid entity
    # (GridEntity_Door::Destroy -> TryBlowOpen(true), the "Break" animation and its
    # particle burst, Level::UncoverHiddenDoor), then the walk through the hole into the
    # secret room and back out (Level::ChangeRoom's TryBlowOpen of the entry door and the
    # Close of an uncleared room). The floor seed is searched for a start room next to a
    # secret/supersecret room (its hidden door is a variant 0/7 door whose target type is
    # the secret room's)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddBombs(30) return 1")
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 128 | 1024 | 2048)])
    stage = g.i32(g.game())
    seed, wall = None, None
    for attempt in range(120):
        seed = rng.getrandbits(32) or 1
        g.set_start_seed(seed)
        g.reply(["exec stage %d" % stage])
        for i in range(4):
            kind, args = g.sync()
            while kind != "F":   # the render records of sync bit 2048
                g.reply()
                kind, args = g.sync()
            wall = [d for d in doors_of(g) if d[2] == 7 and d[4] != -1]
            wall = wall[0] if wall else None
            if wall is not None or i == 3:
                break
            g.reply(["held 0"])
        if wall is not None:
            break
    assert wall is not None, "no secret door next to a start room in 120 floors"
    print("secretbomb: start seed %08x, hidden door slot %d" % (seed, wall[0]))
    start = g.i32(g.game() + 0x99f0)
    held, n, phase, wait, pb = 0, 0, 0, 0, 0
    pre = None
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            a = g.game()
            if n == 1:
                pre = level_inputs(g, False)
                extra = [(10, a, level_blob(g, False, pre))]
            cell = g.i32(a + 0x99f0)
            doors = doors_of(g)
            hidden = [d for d in doors if d[2] in (0, 7) and d[4] != -1]
            won = [d for d in doors if d[2] == 8 and d[3] == 2]
            x, y = player_xy(g)
            held = 0
            if phase == 0 and cell == start:
                # walk onto the wall and drop a bomb next to it
                if hidden:
                    slot, pos = hidden[0][0], hidden[0][1]
                    tx, ty = pos[0] + DOOR_OFFSETS[slot % 4][0], pos[1] + DOOR_OFFSETS[slot % 4][1]
                    if (x - tx) ** 2 + (y - ty) ** 2 < 55 ** 2:
                        pb += 1
                        if pb <= 3:
                            held = 256   # a rising bomb edge drops one
                        else:
                            pb, phase, wait = 0, 1, 0
                    else:
                        held = steer(x, y, tx, ty)
                else:
                    phase = 2
            elif phase == 1:
                # wait for the blast, then walk into the hole it made
                wait += 1
                if hidden:
                    if wait > 40:
                        phase = 0   # the bomb missed the door: try again
                elif won:
                    phase = 2
                elif wait > 150:
                    phase = 0
            elif phase == 2:
                # the hole in the wall (the door keeps its target room)
                if cell != start:
                    phase = 3
                elif won:
                    slot, pos = won[0][0], won[0][1]
                    held = steer(x, y, pos[0] + DOOR_OFFSETS[slot % 4][0],
                        pos[1] + DOOR_OFFSETS[slot % 4][1])
            elif phase == 3:
                # back out through the door the walk came in by
                if cell == start:
                    phase = 4
                else:
                    back = [d for d in doors if d[3] == 2 and d[4] == start]
                    if back:
                        slot, pos = back[0][0], back[0][1]
                        held = steer(x, y, pos[0] + DOOR_OFFSETS[slot % 4][0],
                            pos[1] + DOOR_OFFSETS[slot % 4][1])
        record_sync(g, t, kind, args, held, extra)
        g.reply(["held %d" % held])


def doorblast(g, t, frames, rng):
    # an explosion at a normal door, from a bomb the run does not own: a TNT block beside
    # the room's first door and a bomb rock beside the second, both shot dead by the
    # player's tears. Each blast's grid pass reaches the door cell
    # (GridEntity_Door::Destroy -> TryBlowOpen(true)); CanBlowOpen refuses a plain door, so
    # TryBlowOpen only hands it back
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    doors = sorted(doors_of(g))[:2]
    assert len(doors) == 2, doors
    inward = {0: (40, 0), 1: (0, 40), 2: (-40, 0), 3: (0, -40)}
    cells = []
    for k, door in enumerate(doors):
        dx, dy = inward[door[0]]
        cells.append(((door[1][0] + dx - 40) // 40, (door[1][1] + dy - 120) // 40,
            12 if k == 0 else 5, 0, 6100 + k, 0))
    grid_cells(g, cells)
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    targets = [(40 + 40 * cx, 120 + 40 * cy) for cx, cy, _, _, _, _ in cells]
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 128 | 1024 | 2048)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            x, y = player_xy(g)
            tx, ty = targets[0 if n < frames // 2 else 1]
            held = shoot_at(x, y, tx, ty)
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def floors(g, t, frames, rng):
    # the CUDA env's floor-mode base states: for each of `frames` run seeds, the floor a run
    # with that seed generates (Seeds::SetStartSeed, then "stage N" = Level::SetStage +
    # Init, as walkthrough does), its start room settled for 30 frames with the player
    # standing still, one 'F' record per floor carrying the floor's generation state (blob
    # 10) as a doorway trace's first 'F' does. The records are not consecutive frames: this
    # is no frames-mode trace; test_isaac_parity states turns it into the env's base states
    stage = g.i32(g.game())
    for k in range(max(1, frames)):
        seed = rng.getrandbits(32) or 1
        g.set_start_seed(seed)
        g.reply(["exec stage %d" % stage])
        for i in range(30):
            kind, args = g.sync()
            assert kind == "F", (kind, args)
            if i < 29:
                g.reply(["held 0"])
        extra = [(10, g.game(), level_blob(g, False, level_inputs(g, False)))]
        record_sync(g, t, kind, args, 0, extra)
        print("floor %d: start seed %08x, stage %d" % (k, seed, stage), flush=True)


def floor_transition(g, t, frames, rng):
    walkthrough(g, t, frames, rng, descend=True)


def floor_transition_direct(g, t, frames, rng, bits=0):
    # A trapdoor in the start room opens before the player walks into it.
    grid_cells(g, [(7, 2, 17, 0, 6384, 0)])
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 300) return 1")
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048 | bits)])
    n, held, floor, pre = 0, 0, g.i32(g.game()), None
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            a = g.game()
            stage = g.i32(a)
            if n == 1 or stage != floor:
                # the first dump carries the RoomConfig weights too: the next floor picks
                # from pools its Level::Init does not reset
                first = n == 1
                extra = [(10, a, level_blob(g, first, level_inputs(g, True) if first
                    else pre))]
                floor = stage
            pre = level_inputs(g, False)
            x, y = player_xy(g)
            held = steer(x, y, 320, 200) if n > 40 and stage == 1 else 0
        a = g.game()
        stage_blob = g.read(a + 0xbb60, 24)
        if kind == "F":
            scene = g.ptr(G_MANAGER) + 0xb9d8
            begin, end = struct.unpack("<QQ", g.read(scene + 8, 16))
            paths = [g.ptr(begin + 8 * i) for i in range((end - begin) // 8)]
            names = [g.read(p, 128).split(b"\0", 1)[0] for p in paths]
            ids = [int(re.search(rb"nightmare(\d+)\.anm2$", name).group(1)) for name in names]
            stage_blob += struct.pack("<II", g.u32(scene + 0x9f0), len(ids)) + bytes(ids)
        extra.append((14, a + 0xbb60, stage_blob))
        ents, blobs = sync_contents(g, kind, args, extra)
        if kind != "F":
            blobs += extra
        t.record(g, kind, args, held, ents, blobs)
        g.reply(["held %d" % held])


def walk(g, t, frames, rng, shoot=False, bits=0, award=False, stop=None, bomb=0, each=None,
        between=None):
    # random 8-way walking (and with shoot, single-direction shooting) in the start room,
    # turned back near doors so the run stays in it; with award, Room::SpawnClearAward is
    # called once on the first recorded frame; with bomb, the bomb button is held for the
    # first frames of every `bomb`-frame window so its rising edge drops one (independent
    # of the movement refresh, which would otherwise swallow most presses); each(g) runs
    # (through Lua) on every 'F' frame while the game waits at the sync; stop(g) ends the
    # trace after a frame; between(g, t, args, held) runs right after each 'F' record (its
    # Lua changes go through lua_between_frames' 'X' records)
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
            if bomb and n % bomb < 3:
                held |= 256
            x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
            for (dx, dy), back in DOORS:
                if abs(x - dx) < 70 and abs(y - dy) < 70:
                    held, left = (held & ~15) | back, 10
        record_sync(g, t, kind, args, held)
        if kind == "F" and between is not None:
            between(g, t, args, held)
        if kind == "F" and award:
            award = False
            spawn_clear_award(g, t, held)
        if kind == "F" and each is not None:
            each(g)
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


def movable_tnt(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(6):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(292, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def wrath(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(4):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(48, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (i % 2, x, y))
    walk(g, t, frames, rng, True, 2 | 8 | 128)


def prides(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(4):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(52, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (i % 2, x, y))
    walk(g, t, frames, rng, True, 2 | 8 | 128 | 256)


def guts(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i, (typ, variant) in enumerate([(218, 0), (218, 0), (40, 0), (40, 1)]):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, variant, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def stoneheads(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(6):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(202, %d, %d, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (0 if i < 4 else 10, i % 4 if i < 4 else i % 2, x, y))
    g.lua("Isaac.Spawn(10, 0, 0, Vector(320, 300), Vector(0, 0), nil) return 1")
    walk(g, t, frames, rng, True, 2 | 8)


def grimaces(g, t, frames, rng):
    # Stone Grimace and Vomit Grimace (42.0, 42.1) shooting at the player while a gaper
    # lives, and the two Gaping Maws (235, 236) pulling the player and its tears
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for typ, var, x, y in ((42, 0, 120, 160), (42, 1, 520, 160), (235, 0, 200, 360),
            (236, 0, 440, 360)):
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    g.lua("Isaac.Spawn(10, 0, 0, Vector(320, 300), Vector(0, 0), nil) return 1")
    walk(g, t, frames, rng, True, 2 | 8)


def spits(g, t, frames, rng):
    # three Spits (61.1) shot down: each one's death fires its big exploding boss shot
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for x, y in ((160, 200), (480, 200), (320, 360)):
        g.lua("Isaac.Spawn(61, 1, 0, Vector(%d, %d), Vector(0, 0), nil) return 1" % (x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def chests(g, t, frames, rng, kinds=(54, 54, 54, 52, 52, 52)):
    # chests around the room and a walk among them (debug 3, five keys): a mimic (54)
    # within 50 of the player shows its spikes, a spiked chest (52) the player touches
    # opens and hurts, a locked (60) or eternal (53) one takes a key
    g.lua('Isaac.ExecuteCommand("debug 3") Isaac.GetPlayer(0):AddKeys(5) return 1')
    spots = ((200, 200), (320, 200), (440, 200), (200, 340), (320, 340), (440, 340))
    for (x, y), kind in zip(spots, kinds):
        g.lua("Isaac.Spawn(5, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (kind, x, y))
    walk(g, t, frames, rng, False, 2 | 8 | 32)


def gurgles(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(6):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(87, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def portals(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(4):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(306, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def pills(g, t, frames, rng, effect=None, item=0):
    # Pick a real run colour by effect, then press the pocket button once (with item, a
    # collectible held first: Virgo's remap turns the effect into its good counterpart)
    table = struct.unpack("<14i", g.read(g.game() + 0xa0f0 + 0x8ac, 56))
    if effect is None:
        effect = int(os.environ.get("ISAAC_PILL_EFFECT", "3"))
    colours = [i for i in range(1, 14) if table[i] == effect]
    if not colours:
        raise RuntimeError("effect %d absent from pill table %s" % (effect, table))
    colour = colours[0]
    print("pill colour %d effect %d" % (colour, effect))
    if item:
        g.lua("Isaac.GetPlayer(0):AddCollectible(%d, 0, true) return 1" % item)
    if (os.environ.get("ISAAC_PILL_LOW_HEALTH") or item) and effect == 1:
        g.lua("Isaac.GetPlayer(0):AddHearts(-4) return 1")
    elif os.environ.get("ISAAC_PILL_LOW_HEALTH") and effect == 6:
        g.lua("Isaac.GetPlayer(0):AddMaxHearts(-4, false) return 1")
    elif effect == 5:
        g.lua("Isaac.GetPlayer(0):AddHearts(-2) return 1")
    elif effect == 3:
        g.lua("local p=Isaac.GetPlayer(0) p:AddBombs(3) p:AddKeys(2) return 1")
    g.lua("Isaac.GetPlayer(0):AddPill(%d) return 1" % colour)
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 1024 if n == 2 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def pills_acid_baby(g, t, frames, rng):
    # Acid Baby's Entity_Familiar::TriggerPillUsed: the used pill (the run's colour of the
    # first effect the sim ports with a passive item held) poisons the four flies for 40
    # frames
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(4):
        g.lua("Isaac.Spawn(13, 0, 0, Vector(%d, 200), Vector(0, 0), nil) return 1"
            % (160 + 100 * i))
    table = struct.unpack("<14i", g.read(g.game() + 0xa0f0 + 0x8ac, 56))
    effect = next(e for e in (3, 2, 7, 5, 6) if e in table[1:])
    pills(g, t, frames, rng, effect, 491)


def babies(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(6):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(259, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (i % 2, x, y))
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


def ringflies(g, t, frames, rng):
    # a ring of ring flies (222): the first is the ring's anchor and the others orbit it;
    # shooting them down kills the anchor at some point, and Entity::ClearReferences makes
    # the others pick the next fly as their anchor
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(6):
        g.lua("Isaac.Spawn(222, 0, 0, Vector(%d, 220), Vector(0, 0), nil) return 1"
            % (300 + 8 * i))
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


def worms(g, t, frames, rng):
    # the round worm family: tube worms, night crawlers, roundies and ulcers around the
    # start room; walking and shooting kills them so their death spawns run too
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(244, 0), (255, 0), (276, 0), (289, 0), (244, 0), (255, 0)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def grubs(g, t, frames, rng):
    # the Grub (239): a chain of four segments 40 px apart (the state-0 proximity check
    # links them) that walks at random and, lined up with the player, charges along its
    # axis until it hits a grid entity (ai_larryjr's I1)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for x in (200, 240, 280, 320):
        g.lua("Isaac.Spawn(239, 0, 0, Vector(%d, 200), Vector(0, 0), nil) return 1" % x)
    walk(g, t, frames, rng, True, 2 | 8)


def waves(g, t, frames, rng):
    # Entity_Effect's 0x3d wave (the roundy's ring): its BombDamage rays (10 damage in a
    # radius of 20) and the 0x3e ground breaks, spawned around the room with enemies and
    # the player standing in them
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(13, 0), (10, 0), (0xf, 0), (244, 0)]
    for i, (typ, var) in enumerate(wave):
        x, y = 140 + 100 * i, 180 + 120 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    for x, y in ((200, 220), (440, 220), (200, 400), (440, 400), (320, 300)):
        g.lua("Isaac.Spawn(1000, 61, 0, Vector(%d, %d), Vector(0, 0), nil) return 1" % (x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def swarms(g, t, frames, rng):
    # the swarm, the ring fly (its fly ring and the burst into flies on death) and the fat
    # bat's dive, around the start room
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(281, 0), (222, 0), (258, 0), (222, 0), (281, 0)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def hoppers(g, t, frames, rng):
    # the hopper family of Entity_NPC::ai_hopper: trite, the leaper, the flaming hopper,
    # the keeper, the ragling and the ministro, jumping and dying among each other
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(29, 0), (29, 1), (34, 0), (54, 0), (86, 0), (246, 0), (305, 0)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def boomflies(g, t, frames, rng):
    # boom fly, red boom fly and the drowned boom fly (its death burst also fires shots
    # and may leave a fly), drifting into walls and dying
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(25, 0), (25, 1), (25, 2)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 160 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def hosts(g, t, frames, rng):
    # the red host (variant 0) and the host (variant 1): stationary, they spit blood shots
    # at the player and die
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(27, 0), (27, 1)]
    for i, (typ, var) in enumerate(wave):
        x, y = 160 + 160 * i, 220
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def blackmaw(g, t, frames, rng):
    # the black maw: it tracks the player, spits and bursts into a blast on death
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    spawn(g, 225, 0, 240, 240)
    spawn(g, 225, 0, 400, 240)
    walk(g, t, frames, rng, True, 2 | 8)


def rocks(g, cells):
    # grid entities to path around: rocks (2) and pits (7) at grid (x, y) of a 1x1 room
    for (cx, cy), kind in cells:
        g.lua("Isaac.GridSpawn(%d, 0, Vector(%d, %d), true) return 1"
            % (kind, 40 + 40 * cx, 120 + 40 * cy))


def spawn(g, type, variant, x, y):
    g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
        % (type, variant, x, y))


# The door slots' entry offsets: Room::check_player_enter_door's per-slot Vector2, i.e.
# eDoorSlot = 0 left, 1 up, 2 right, 3 down, and the move that walks out through each
DOOR_OFFSETS = ((-18, 0), (0, -18), (18, 0), (0, 18))
DOOR_MOVES = (1, 4, 2, 8)


def level_graph(g):
    # the level's 13x13 cell grid (Level+0x9708, each cell's RoomDescriptor index) and the
    # room graph: every occupied cell's descriptor's neighbour cells (RoomDescriptor+0x28)
    a = g.game()
    grid = struct.unpack("<169i", g.read(a + 0x9708, 169 * 4))
    nb = {}
    for cell in range(169):
        d = grid[cell]
        if d < 0:
            continue
        cs = struct.unpack("<8i", g.read(a + DESC_BASE + d * DESC_STRIDE + 0x28, 32))
        nb[cell] = tuple(c for c in cs if 0 <= c < 169)
    return grid, nb


def route_first_hop(grid, nb, start, goal):
    # the neighbour cell of `start` on the shortest path to a cell of descriptor `goal`
    # (a breadth-first walk of the level's room graph), -1 when unreachable
    seen = {start: -1}
    queue = [start]
    for cell in queue:
        for nxt in nb.get(cell, ()):
            if nxt in seen:
                continue
            seen[nxt] = cell
            if grid[nxt] == goal:
                node = nxt
                while seen[node] != start:
                    node = seen[node]
                return node
            queue.append(nxt)
    return -1


def doors_of(g):
    # [(slot, position, variant, state, target)] of the room's door grid entities
    # (Room's door pointer array gives the slot; a newly spawned devil door's own +0x530
    # is uninitialized). The target can change under a Curse of the Maze room swap.
    room = g.room()
    w, h = struct.unpack("<ii", g.read(room + 0x14, 8))
    rb = g.read(room, 0xe98)
    out = []
    for i in range(w * h):
        p = struct.unpack_from("<Q", rb, 0x30 + 8 * i)[0]
        if not p:
            continue
        b = g.read(p, 0xa40)
        if struct.unpack_from("<i", b, 0x8)[0] != 16:
            continue
        slot = next(s for s in range(8) if struct.unpack_from("<Q", rb, 0xe30 + 8 * s)[0] == p)
        var, state = struct.unpack_from("<ii", b, 0xc)
        target = struct.unpack_from("<i", b, 0xa2c)[0]
        out.append((slot, (40 + 40 * (i % w), 120 + 40 * (i // w)), var, state, target))
    return out


def player_xy(g):
    for a, b in g.entities():
        if struct.unpack_from("<i", b, 0x30)[0] == 1:
            return struct.unpack_from("<ff", b, 0x660)
    raise RuntimeError("no player")


def player_hearts(g):
    # Hearts (+0x25b8) and SoulHearts (+0x25c0), in half hearts
    for a, b in g.entities():
        if struct.unpack_from("<i", b, 0x30)[0] == 1:
            return (struct.unpack_from("<i", b, 0x25b8)[0]
                + struct.unpack_from("<i", b, 0x25c0)[0])
    raise RuntimeError("no player")


def steer(x, y, tx, ty):
    # 8-way movement mask towards (tx, ty): 1 left, 2 right, 4 up, 8 down
    m = 0
    if x < tx - 6:
        m |= 2
    elif x > tx + 6:
        m |= 1
    if y < ty - 6:
        m |= 8
    elif y > ty + 6:
        m |= 4
    return m


def devil_room(g, t, frames, rng, angel=False):
    # Room::TrySpawnDevilRoomDoor after a real boss fight, then the special room and return.
    g.set_start_seed(rng.getrandbits(32) or 1)
    g.reply(["exec stage 2"])
    kind, args = g.sync()
    assert kind == "F", (kind, args)
    g.lua('Isaac.ExecuteCommand("debug 3") Isaac.ExecuteCommand("debug 4") '
        'local p = Isaac.GetPlayer(0) p:AddMaxHearts(8) p:AddHearts(8) return 1')
    if angel:
        g.write(g.game() + 0x99d4, struct.pack("<f", 1.0))
    boss = g.i32(g.game() + 0x99f8)
    cell = g.i32(g.game() + DESC_BASE + boss * DESC_STRIDE)
    g.lua("Game():StartRoomTransition(%d, 0, 0) return 1" % cell)
    for _ in range(100):
        g.reply()
        kind, args = g.sync()
        if kind == "F" and g.i32(g.game() + 0x99f0) == cell:
            break
    assert g.i32(g.game() + 0x99f0) == cell
    g.lua("for _, e in ipairs(Isaac.GetRoomEntities()) do if e:IsBoss() then "
        "e.MaxHitPoints = 1 e.HitPoints = 1 end end return 1")
    for _ in range(30):
        g.reply()
        g.sync()
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    held, n, entered, bought, left, pedestal = 0, 0, False, False, False, None
    lastx, lasty, stuck, dodge, dodge_move = 0.0, 0.0, 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            current = g.i32(g.game() + 0x99f0)
            if current == -1:
                assert g.i32(g.room() + 0x10) == (15 if angel else 14)
                entered = True
            left |= entered and current == cell
            x, y = player_xy(g)
            es = enemies(g)
            if es:
                ex, ey = min(es, key=lambda e: (e[0] - x) ** 2 + (e[1] - y) ** 2)
                dx, dy = ex - x, ey - y
                if abs(dx) >= abs(dy):
                    held = (32 if dx > 0 else 16) | (8 if dy > 6 else 4 if dy < -6 else 0)
                else:
                    held = (128 if dy > 0 else 64) | (2 if dx > 6 else 1 if dx < -6 else 0)
            elif current == -1 and not bought:
                pickups = [(a, b) for a, b in g.entities()
                    if struct.unpack_from("<ii", b, 0x30) == (5, 100)
                    and struct.unpack_from("<i", b, 0x38)[0] != 0]
                if pedestal is None and pickups:
                    wafer = [a for a, b in pickups
                        if struct.unpack_from("<i", b, 0x38)[0] == 108]
                    pedestal = wafer[0] if angel and wafer else pickups[0][0]
                item = next((b for a, b in pickups if a == pedestal), None)
                if item is not None:
                    px, py = struct.unpack_from("<ff", item, 0x660)
                    held = steer(x, y, px, py)
                elif pedestal is not None:
                    bought = True
                    held = 0
                else:
                    held = 0
            elif not left:
                target = -1 if not entered else cell
                doors = [d for d in doors_of(g) if d[3] == 2 and d[4] == target]
                if doors:
                    slot, pos, _, _, _ = doors[0]
                    off = DOOR_OFFSETS[slot % 4]
                    held = steer(x, y, pos[0] + off[0], pos[1] + off[1]) \
                        or DOOR_MOVES[slot % 4]
                else:
                    held = 0
            else:
                held = 0
            if (x - lastx) ** 2 + (y - lasty) ** 2 < 4:
                stuck += 1
            else:
                stuck = 0
            lastx, lasty = x, y
            # back in the boss room the run stands still: a dodge could walk onto the
            # trapdoor, and the descent's floor dump is not recorded here
            if not es and stuck > 12 and dodge == 0 and not left:
                dodge = 20
                dodge_move = rng.choice((1, 2, 4, 8))
            if not es and dodge:
                held = dodge_move
                dodge -= 1
            if n == 1:
                pre = level_inputs(g, False)
                extra = [(10, g.game(), level_blob(g, False, pre))]
        record_sync(g, t, kind, args, held, extra)
        g.reply(["held %d" % held])
    print("devil room: entered=%s bought=%s left=%s" % (entered, bought, left))


def doorway(g, t, frames, rng, bits=0):
    # walk into the room's first door, through the room transition, and on into the next
    # room: Room::check_player_enter_door, Game::ChangeRoom / Level::ChangeRoom with
    # Room::Init, and the new room's first updates
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048 | bits)])
    held, n, rooms, desc, target = 0, 0, 0, None, None
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            d = g.ptr(g.room() + 8)
            if d != desc:
                desc, rooms = d, rooms + 1
                doors = doors_of(g)
                slot, pos, var, state, _ = doors[0]
                target = (pos[0] + DOOR_OFFSETS[slot % 4][0], pos[1] + DOOR_OFFSETS[slot % 4][1])
            if rooms <= 2:
                x, y = player_xy(g)
                held = steer(x, y, target[0], target[1]) or held
            else:
                held = rng.choice(MOVES)
            if n == 1:
                # the floor's generation state (the 137 RoomDescriptors, the grid and the
                # run facts): the simulator's Room::Init needs it to build the rooms it
                # walks into; the biases follow only a run's first floor (has_weights)
                pre = level_inputs(g, False)
                extra = [(10, g.game(), level_blob(g, False, pre))]
        record_sync(g, t, kind, args, held, extra)
        g.reply(["held %d" % held])


def bombdoor(g, t, frames, rng):
    # a bomb dropped just before the player walks out of the start room's first door:
    # Room::SaveState keeps it (a visible bomb, with its tear flags, blast damage and
    # radius) and Room::RestoreState spawns it again when the walk comes straight back
    # through the next room's door to the start; its new fuse runs out while the player
    # walks to the middle of the room
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    start = g.i32(g.game() + 0x99f0)
    held, n, desc, target, door, dropped, left = 0, 0, None, None, None, False, False
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            d = g.ptr(g.room() + 8)
            cell = g.i32(g.game() + 0x99f0)
            if d != desc:
                desc = d
                left = left or cell != start
                doors = doors_of(g)
                back = [dd for dd in doors if left and dd[4] == start] or doors
                slot, door = back[0][0], back[0][1]
                off = DOOR_OFFSETS[slot % 4]
                target = (door[0] + off[0], door[1] + off[1])
            x, y = player_xy(g)
            if cell == start and left:
                held = steer(x, y, 320, 280)
            else:
                held = steer(x, y, target[0], target[1]) or held
            if not left and not dropped and (x - door[0]) ** 2 + (y - door[1]) ** 2 < 70 ** 2:
                held |= 256   # the bomb button's rising edge drops one
                dropped = True
            if n == 1:
                pre = level_inputs(g, False)
                extra = [(10, g.game(), level_blob(g, False, pre))]
        record_sync(g, t, kind, args, held, extra)
        g.reply(["held %d" % held])


# The basement (IS_ROOMCFG pool 1, 01.basement.stb) layouts that hold a {5, 0, 0} spawn
# entry: Room::Init's layout spawn then runs Entity_Pickup::Init's random variant roll.
V0_LAYOUTS = (16, 19, 21, 24, 25, 26, 27, 28, 29, 30, 138, 140, 142, 143, 144, 146, 148,
    149, 151, 152, 154, 156, 158, 160, 173, 174, 175, 176, 178, 180, 223, 238, 241, 242,
    245, 334, 344, 355, 385, 906, 916, 921, 934, 996, 1006, 1008, 1009)


def rng_int(seed, shift, n):
    # IsRng (the xorshift) draw: Random(n) over the shift table's triplet
    s0, s1, s2 = {0x23: (5, 9, 7)}[shift]
    x = seed & 0xffffffff
    x ^= x >> s0
    x ^= (x << s1) & 0xffffffff
    x ^= x >> s2
    return x % n if n else 0


def room_desc(g, grid):
    # the RoomDescriptor of a grid index: its data pointer's (stage pool, index) at
    # Game+0x18 + list * 0x118 (+0x10), its 8 door-slot neighbours (+0x28) and its
    # SpawnSeed (+0x68)
    a = g.game()
    for i in range(137):
        d = a + 0x18 + i * 0x118
        if g.i32(d) != grid:
            continue
        data = g.ptr(d + 0x10)
        pool, idx = 0xffff, 0
        if data:
            for st in range(26):
                base = g.ptr(a + ROOMCONFIG + st * 0x38 + 0x28)
                cnt = g.i32(a + ROOMCONFIG + st * 0x38 + 0x30)
                if base and base <= data < base + cnt * 0x48:
                    pool, idx = st, (data - base) // 0x48
                    break
        return pool, idx, [g.i32(d + 0x28 + 4 * k) for k in range(8)], g.i32(d + 0x68)
    return 0xffff, 0, [-1] * 8, 0


def pickups_v0(g, t, frames, rng):
    # the random pickup roll (is_pickup_init's variant 0): floors are generated until the
    # start room has an open door into a basement layout with a {5, 0, 0} entry (the floor
    # the recorder launches is not a fresh run's, so its mutable layout weights differ per
    # launch: the search makes the trace independent of them); walking in runs Room::Init's
    # layout spawn and the pickup's roll, and the next 'F' compares the rolled pickup
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    target = None
    for seed in range(1, 401):
        g.set_start_seed(seed)
        g.reply(["exec stage 1"])
        kind, args = g.sync()
        assert kind == "F", (kind, args)
        if g.i32(g.game() + 0xc) & 0x20:
            continue    # the Curse of the Maze (Level's curses)
        cell = g.i32(g.game() + 0x99f0)
        pool, idx, nb, sp = room_desc(g, cell)
        # Room::Init's first-visit block draws Random(2) from the SpawnSeed and bails on a
        # non-zero: a bailing start room spawns no dust/flies/poofs into the trace
        if rng_int(sp, 0x23, 2) == 0:
            continue
        for slot, pos, var, state, _ in doors_of(g):
            if var not in (1, 8) or slot >= 8 or nb[slot] < 0:
                continue
            p2, i2, _, sp2 = room_desc(g, nb[slot])
            if (p2 == 1 and i2 in V0_LAYOUTS and (pool, idx) != (1, i2)
                    and rng_int(sp2, 0x23, 2) != 0):
                target = (pos[0] + DOOR_OFFSETS[slot % 4][0],
                    pos[1] + DOOR_OFFSETS[slot % 4][1])
                break
        if target is not None:
            print("pickups_v0: floor seed %d, room behind door slot %d (start layout %d/%d, "
                "target %d/%d)" % (seed, slot, pool, idx, p2, i2))
            break
    assert target is not None
    # let the floors the search generated leave the room: their first-visit effects (the
    # ambient fireflies) would otherwise be part of the imported state
    for _ in range(120):
        g.reply()
        g.sync()
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        extra = []
        if kind == "F":
            n += 1
            c = g.i32(g.game() + 0x99f0)
            if c == cell:
                x, y = player_xy(g)
                held = steer(x, y, target[0], target[1]) or held
            else:
                held = 0
            if n == 1:
                pre = level_inputs(g, False)
                extra = [(10, g.game(), level_blob(g, False, pre))]
        record_sync(g, t, kind, args, held, extra)
        g.reply(["held %d" % held])


def award_room(g, t, frames, rng, room_type, boss_id, at=3):
    # Room::SpawnClearAward driven through Lua between frames, one room type per trace.
    # Room+0x10 is the room type, Room+0x24b0 the boss id (the room's EntityConfig's music
    # id) and Level+0x99f8 the floor's last-boss ListIndex; they are written while the
    # game still waits at the pre-record syncs, so every recorded frame has them and the
    # sim sees them from its first 'F' record. The award itself is called between frames
    # and its 'C' record carries the state right after the call.
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    room = g.room()
    g.write(room + 0x10, struct.pack("<i", room_type))
    g.write(room + 0x24b0, struct.pack("<i", boss_id))
    g.write(g.game() + 0x99f8, struct.pack("<i", g.i32(g.ptr(room + 8) + 8)))
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    held, n = 0, 0
    while True:
        kind, args = g.sync()
        if kind != "F":
            record_sync(g, t, kind, args, held)
            g.reply(["held %d" % held])
            continue
        n += 1
        record_sync(g, t, kind, args, held)
        if n == frames:
            break
        if n == at:
            spawn_clear_award(g, t, held)
        g.reply(["held %d" % held])


def award_special(g, t, frames, rng, room_type):
    award_room(g, t, frames, rng, room_type, 0)


def award_arcade(g, t, frames, rng):
    award_special(g, t, frames, rng, 9)


def award_curse(g, t, frames, rng):
    award_special(g, t, frames, rng, 10)


def award_challenge(g, t, frames, rng):
    award_special(g, t, frames, rng, 0xb)


def award_library(g, t, frames, rng):
    award_special(g, t, frames, rng, 0xc)


def award_boss(g, t, frames, rng):
    # the boss room's last-boss award: the grid trapdoor and the boss pool's pedestal item
    award_room(g, t, frames, rng, 5, 6)


def award_angel(g, t, frames, rng):
    # the angel room: the same last-boss branch with the angel pool's item
    award_room(g, t, frames, rng, 0x11, 0)


def boss_award(g, t, frames, rng):
    # Room::SpawnClearAward's special-room centres and its boss-room branch, driven through
    # Lua between frames: Room+0x10 takes the award's room type, Room+0x24b0 a boss id and
    # Level+0x99f8 the room's ListIndex (so a normal run's last-boss path runs: the grid
    # trapdoor and the boss pool's pedestal). The boss award comes last and only two frames
    # follow it: the trapdoor's open animation and the floor change are the rooms slice's.
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    room = g.room()
    listindex = g.i32(g.ptr(room + 8) + 8)
    plan = [(9, 0), (10, 0), (0xb, 0), (0xc, 0), (0x10, 0), (1, 0), (5, 6)]
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    held, n, k, after = 0, 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            if k < len(plan) and n == 1 + 4 * k:
                rt, boss = plan[k]
                k += 1
                g.write(room + 0x10, struct.pack("<i", rt))
                g.write(room + 0x24b0, struct.pack("<i", boss))
                g.write(g.game() + 0x99f8, struct.pack("<i", listindex))
                spawn_clear_award(g, t, held)
            elif k == len(plan):
                after += 1
                if after == 3:
                    record_sync(g, t, kind, args, held)
                    break
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def trollbombs(g, t, frames, rng):
    # live troll bomb pickups (5, 0x28) of subtype 3 and 5: each spawns its bomb entity
    # (type 4 variant 3 / 4) at once and removes itself
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i, sub in enumerate((3, 5)):
        g.lua("Isaac.Spawn(5, 40, %d, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (sub, 220 + 160 * i, 260))
    walk(g, t, frames, rng, bits=2 | 8 | 128)


def poops_trinket(g, t, frames, rng):
    # poops shot by the player's tears: the drop branch's trinket needs Random() < 0.1 and
    # Random(0x14) == 0, then ItemPool::RemoveTrinket(2) spawns the trinket pickup 0x15e.
    # The InitSeeds are picked so the poop's own RNG (shift 1) rolls it; the poops behind
    # roll the coin and the bomb pickups
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    seeds = (12, 38, 55, 63, 64)
    grid_cells(g, [(8 + k, 4, 14, 0, seeds[k], 0) for k in range(5)])
    g.reply(["sync %d" % (1 | 2 | 4 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 32)
        g.reply(["held 32"])


def gapers(g, t, frames, rng):
    # the gaper family around the start room: rocks and pits to path around
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2), ((6, 4), 2),
        ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7), ((2, 4), 2), ((12, 4), 2)])
    for i, (type, variant) in enumerate([(10, 0), (10, 1), (10, 2), (208, 0)]):
        spawn(g, type, variant, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def spittingmaggots(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2),
        ((6, 4), 2), ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7)])
    for i, typ in enumerate((31, 243, 31, 243)):
        spawn(g, typ, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def leeches(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2),
        ((6, 4), 2), ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7)])
    for i in range(4):
        spawn(g, 55, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def chargers(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2),
        ((6, 4), 2), ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7)])
    for i in range(4):
        spawn(g, 23, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def maggot(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2),
        ((6, 4), 2), ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7)])
    for i in range(4):
        spawn(g, 21, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def maggots(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2),
        ((6, 4), 2), ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7)])
    for i, typ in enumerate((21, 23, 31, 55, 237, 243)):
        spawn(g, typ, 0, 120 + 80 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def hives(g, t, frames, rng):
    # hives and small hives walking, shooting fly and spider spawns at the player and
    # bursting into flies, spiders and a hopper on death; "debug 3" keeps the run alive.
    # Only variant 0: the black hive's variant-1 leech needs the variants trace below
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2), ((6, 4), 2),
        ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7), ((2, 4), 2), ((12, 4), 2)])
    # debug 4: the tears kill in one hit, so the death bursts run
    g.lua('Isaac.ExecuteCommand("debug 4") return 1')
    for i, type in enumerate([22, 22, 205, 205]):
        spawn(g, type, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def laser(g, t, frames, rng):
    # Entity_Laser: enemy beams (EntityLaser.ShootAngle) of every straight variant, with
    # timeouts that fade or kill them, a max distance, an active rotation, and both parent
    # cases: a maw's frozen position, a beam riding a fly (its TargetPosition is zero, so
    # the parent follow runs) and one told not to follow. Two maws stand in the beams so
    # the beam's CollisionDamage and the player's 1-point hits both run; "debug 3" keeps
    # the run alive and the player only walks (no tears) into the beams
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.Spawn(26, 0, 0, Vector(200, 300), Vector(0, 0), nil) return 1")
    g.lua("Isaac.Spawn(26, 0, 0, Vector(160, 160), Vector(0, 0), nil) return 1")
    g.lua("EntityLaser.ShootAngle(1, Vector(300, 300), 180.0, 40, Vector(0, 0), nil) return 1")
    g.lua("EntityLaser.ShootAngle(2, Vector(300, 200), 135.0, 12, Vector(0, 0), nil) return 1")
    g.lua("EntityLaser.ShootAngle(3, Vector(120, 320), 0.0, 20, Vector(0, 0), nil) return 1")
    g.lua("local l = EntityLaser.ShootAngle(9, Vector(480, 380), -90.0, 30, Vector(0, 0), nil) "
        "l.MaxDistance = 200 return 1")
    g.lua("local l = EntityLaser.ShootAngle(1, Vector(320, 200), 90.0, 60, Vector(0, 0), nil) "
        "l:SetActiveRotation(20, 45.0, 3.0, false) return 1")
    g.lua("EntityLaser.ShootAngle(5, Vector(200, 120), 45.0, 0, Vector(0, 0), nil) return 1")
    g.lua("EntityLaser.ShootAngle(7, Vector(400, 260), 200.0, 0, Vector(0, 0), nil) return 1")
    g.lua("local l = EntityLaser.ShootAngle(6, Vector(200, 400), -45.0, 0, Vector(0, 0), nil) "
        "l.MaxDistance = 150 return 1")
    g.lua("local f = Isaac.Spawn(13, 0, 0, Vector(380, 140), Vector(0, 0), nil) "
        "EntityLaser.ShootAngle(1, f.Position, 30.0, 0, Vector(0, 0), f) return 1")
    g.lua("local f = Isaac.Spawn(13, 0, 0, Vector(240, 60), Vector(0, 0), nil) "
        "local l = EntityLaser.ShootAngle(1, f.Position, 60.0, 0, Vector(0, 0), f) "
        "l.DisableFollowParent = true return 1")
    g.lua("local l = EntityLaser.ShootAngle(1, Vector(320, 420), -120.0, 20, Vector(0, 0), nil) "
        "l.OneHit = true l.MaxDistance = 120 return 1")
    walk(g, t, frames, rng, bits=2 | 8 | 256)


def spiders(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2),
        ((6, 4), 2), ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7)])
    for i, typ in enumerate((85, 94, 85, 94)):
        spawn(g, typ, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def leapers(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2),
        ((6, 4), 2), ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7)])
    for i in range(4):
        spawn(g, 34, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def squirts(g, t, frames, rng, variant=0):
    # four squirts around the start room; the shooting kills them, which spawns two dips
    # each (two Clots, 15.1, from the Dank Squirt, variant 1); "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(4):
        x, y = 160 + 120 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(220, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (variant, x, y))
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


def pickups_item(g, t, frames, rng, item):
    # the pickups scenario holding an item that answers the pickups (Money = Power's damage
    # follows every coin)
    g.lua("Isaac.GetPlayer(0):AddCollectible(%d, 0, true) return 1" % item)
    pickups(g, t, frames, rng)


def slot_variant(g, t, frames, rng, variant, coins=40, keys=4, bombs=4, explode=0):
    # a slot (6) of one variant in the middle of the start room. The player starts below it
    # and steers into it, so every contact buys (coins, keys or bombs) and the payment
    # states run: the payouts spawn coins, hearts, keys, trinkets, chests or a collectible,
    # which the player walking over them picks up. A beggar teleports away when it pays a
    # collectible; steering at the slot's cell keeps the player in the room after that.
    # With explode, the player drops one of its bombs beside the slot after `explode`
    # frames (through the bomb button, which the sim models) so the blast starts the
    # death and the drops.
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("local p = Isaac.GetPlayer(0) p:AddCoins(%d) p:AddKeys(%d) p:AddBombs(%d) "
        "return 1" % (coins, keys, bombs))
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 400) return 1")
    spawn(g, 6, variant, 320, 300)
    g.reply(["sync %d" % (1 | 2 | 16 | 32 | 128 | 1024 | 2048)])
    held, n = 4, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            x, y = player_xy(g)
            held = steer(x, y, 320, 300)
            if explode and explode <= n < explode + 3:
                held |= 256   # the bomb button's rising edge drops a bomb
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


PILE = [(10, 1), (10, 2), (10, 3), (10, 4), (10, 5), (10, 6), (10, 7), (10, 8), (10, 9),
    (10, 10), (10, 11), (20, 1), (20, 2), (20, 3), (20, 4), (20, 6), (30, 1), (30, 2),
    (30, 3), (30, 4), (40, 1), (40, 2), (40, 4), (70, 1), (300, 1), (300, 2), (300, 3),
    (350, 1), (90, 1), (69, 0), (50, 1)]


RANDOM_PILE = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (301, 0), (150, 0), (150, 0),
    (150, 0), (150, 0), (0, 0), (0, 0), (150, 0), (150, 0), (150, 0), (90, 0)]


def random_pickups(g, t, frames, rng):
    # the random pickup roll (variant 0 of every SubType table), the random card (301) and
    # a row of shop items (150) whose Room::MakeShopItem takes the descriptor's slots in
    # order; the player then walks over whatever spawned
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddHearts(-4) return 1")
    g.lua("Isaac.GetPlayer(0):AddCoins(40) return 1")
    g.lua("Isaac.GetPlayer(0):AddKeys(5) return 1")
    for i, (v, st) in enumerate(RANDOM_PILE):
        x, y = 120 + 80 * (i % 8), 150 + 60 * (i // 8)
        g.lua("Isaac.Spawn(5, %d, %d, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (v, st, x, y))
    walk(g, t, frames, rng, bits=32)


def pedestal_grid(g, t, frames, rng):
    # a collectible pedestal standing on a rock: Room::update's TargetPosition init
    # destroys the grid entity under a variant-100 pickup
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((4, 3), 2), ((8, 3), 2)])
    g.lua("Isaac.Spawn(5, 100, 0, Vector(200, 240), Vector(0, 0), nil) return 1")
    g.lua("Isaac.Spawn(5, 100, 0, Vector(360, 240), Vector(0, 0), nil) return 1")
    g.reply(["sync %d" % (1 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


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


def lucky_penny(g, t, frames, rng):
    # two Lucky Pennies walked over: each adds its coin, DonateLuck's luck (EvaluateItems)
    # and the happy animation
    g.lua("for i = 1, 2 do Isaac.Spawn(5, 20, 5, Isaac.GetPlayer(0).Position "
        "+ Vector(60 * i, 0), Vector(0, 0), nil) end return 1")
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 2 if 5 < n < 90 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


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


def clear(g, t, frames, rng):
    # the start room marked uncleared (Room:SetClear(false)) with four attack flies in it:
    # shooting them dead clears the room again, so Room::Update's clear branch opens the doors, plays
    # the clear sound and spawns the clear award; "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua('Game():GetRoom():SetClear(false) return 1')
    for i in range(4):
        g.lua("Isaac.Spawn(18, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (160 + 80 * i, 200 + 80 * (i % 2)))
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def familiar_clears(g, t, frames, rng, item, lua=""):
    # the item's familiar through many room clears: on the second frame the start room is
    # clear (the first frame's record checks the clear itself) it is marked uncleared again
    # (Room:SetClear(false)) with an attack fly, which the player's one-hit shots (debug 4)
    # kill, so Room::Update's clear branch runs Entity_Player::TriggerRoomClear (the active
    # item's charge, the familiars' triggers). The trinkets and chests the clears dropped
    # are removed then too (the unported ones would end the trace when picked up)
    g.lua('Isaac.ExecuteCommand("debug 3") Isaac.ExecuteCommand("debug 4") '
        'local p = Isaac.GetPlayer(0) p:AddCollectible(%d, 0, true) %s return 1'
        % (item, lua))
    clear = 0

    def rearm(game, trace, args, held):
        nonlocal clear
        is_clear = int(game.lua("return Game():GetRoom():IsClear() and 1 or 0"))
        clear = clear + 1 if is_clear else 0
        if clear == 2:
            clear = 0
            lua_between_frames(game, trace, args, held, "Game():GetRoom():SetClear(false) "
                "Isaac.Spawn(18, 0, 0, Vector(320, 200), Vector(0, 0), nil) "
                "for _, e in ipairs(Isaac.GetRoomEntities()) do if e.Type == 5 and "
                "(e.Variant == 350 or e.Variant == 360 or (e.Variant >= 50 and "
                "e.Variant <= 60)) then e:Remove() end end return 1")

    walk(g, t, frames, rng, True, 2 | 8 | 32, between=rearm)


ARENA_LUA = ("local r = Game():GetRoom() r:SetClear(false) for i = 0, 7 do "
    "local d = r:GetDoor(i) if d then d:Close(true) end end return 1")


def arena(g, t, frames, rng):
    # the CUDA env's arena room (ocean/isaac/isaac.cu): the settled start room, untouched,
    # standing still; its first 'F' is the env's base state. The env shuts it at every reset
    # as isaac_play.py does with ARENA_LUA right before its spawns (shut here, the empty room
    # would clear itself again on the next update and reopen its doors)
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048 | 4 | 2 | 8)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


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


ROCK_CELLS = [((4, 2), 2), ((5, 2), 2), ((7, 2), 2), ((10, 2), 2), ((5, 4), 2), ((6, 4), 2),
    ((8, 4), 2), ((9, 4), 2), ((6, 6), 7), ((8, 6), 7), ((2, 4), 2), ((12, 4), 2)]


def shopkeepers(g, t, frames, rng):
    # the shop keeper (17): variants 0 (shop), 1 (Guy) and 2 (Idle) set their SubType from
    # InitSeed, hold TargetPosition and, killed, drop collectibles, trinkets, coins or
    # thrown spiders from a 0x23 RNG on InitSeed (variants 3/4 would spawn Greed)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for variant, x, y in ((0, 240, 300), (1, 320, 360), (2, 400, 300)):
        spawn(g, 17, variant, x, y)
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def greedgapers(g, t, frames, rng):
    # the Greed Gaper (299): a gaper whose head overlay its static counter cycles and that
    # walks the target path; four of them around the start room
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i in range(4):
        spawn(g, 299, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def nerveendings(g, t, frames, rng):
    # the Nerve Ending (231): variant 0 idles, variant 1 swings at a player beside it and
    # hits on the swing's Hit event
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 300) return 1")
    for variant, x, y in ((0, 240, 300), (1, 320, 316), (1, 400, 290)):
        spawn(g, 231, variant, x, y)
    walk(g, t, frames, rng, True, 2 | 8)


def mulligoons(g, t, frames, rng):
    # the Mulligoon (16 variant 1) dying: its spread of shots and the bomb it leaves
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    spawn(g, 16, 1, 320, 300)
    walk(g, t, frames, rng, True, 2 | 8 | 128)


def flypoop(g, t, frames, rng):
    # a fly (13) that rolls 0 over a poop cell: the poop breaks and the fly becomes a
    # pooter (14), which then shoots at the player
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    grid_cells(g, [(cx, cy, 14, 0, 7300 + k, 0) for k, (cx, cy) in
        enumerate([(3, 3), (5, 3), (7, 3), (9, 3), (4, 5), (6, 5), (8, 5)])])
    for i in range(8):
        spawn(g, 13, 0, 120 + 60 * i, 200 + 30 * (i % 3))
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def globins(g, t, frames, rng):
    # Globin, Gazing Globin, Dank Globin and the Black Globin around rocks and pits while
    # the player walks and shoots: the walk, the black globin's spider throw every 5 HP of
    # damage, then the death branch (the plain globin regenerates with "ReGen", the dank one
    # drops a spider, the black one splits into its body 0x118 and head 0x117)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, (typ, var) in enumerate([(24, 0), (24, 1), (24, 2), (278, 0)]):
        spawn(g, typ, var, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def boils(g, t, frames, rng):
    # Boil, Gut and Sack: the regeneration out of 7 HP, the wasted-damage drop, then the
    # shoot (a fan for the boil, an arced shot for the gut, a thrown spider for the sack)
    # and the shake states
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, var in enumerate((0, 1, 2)):
        spawn(g, 30, var, 160 + 160 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8)


def brains(g, t, frames, rng):
    # Brain, Black Globin's Head and Poison Mind: the walk frames, the contact splats, the
    # charge at the player they pick when they see him, the skull's drift and re-roll
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, typ in enumerate((32, 279, 301)):
        spawn(g, typ, 0, 160 + 160 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8)


def knights(g, t, frames, rng):
    # Knight, Floating Knight and Bone Knight: the axis-aligned walk, the charge at a
    # player in sight, the hop machine of the floating one and the bone knight's death puff
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, typ in enumerate((41, 254, 283)):
        spawn(g, typ, 0, 160 + 160 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8)


def pokys(g, t, frames, rng):
    # Poky and Slide: the leash walk back to its own cell and the charge at the player
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, var in enumerate((0, 1)):
        spawn(g, 44, var, 160 + 200 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8)


def parabites(g, t, frames, rng):
    # Para-Bite and Scarred Para-Bite: the dig-in, the re-emergence at a random cell near
    # the player and the projectile it spits when it has him in sight
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, var in enumerate((0, 1)):
        spawn(g, 58, var, 160 + 200 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8)


def freds(g, t, frames, rng):
    # Fred: the appear, the walk with its damage drop, the head-dive attack (state 6: the
    # accelerating dive, the landing and the 7-shot fire) and the charge
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i in range(3):
        spawn(g, 59, 0, 160 + 160 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8)


def walkingboils(g, t, frames, rng):
    # Walking Boil, Walking Gut and Walking Sack: the walk at the player, the same three
    # shots as the boil's and the damage drop
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, var in enumerate((0, 1, 2)):
        spawn(g, 88, var, 160 + 160 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8)


def longlegs(g, t, frames, rng):
    # Baby Long Legs (both sizes), Crazy Long Legs and its small variant: the lay-egg state
    # (spiders, a boil) and the crazy one's hop attack
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, (typ, var) in enumerate([(206, 0), (206, 1), (207, 0), (207, 1)]):
        spawn(g, typ, var, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def mobilehosts(g, t, frames, rng):
    # Mobile Host and Flesh Mobile Host: the shell absorbing damage into its overlay, the
    # path at the player, the shoot and the frightened skitter
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    spawn(g, 204, 0, 160, 200)
    spawn(g, 247, 0, 460, 360)
    walk(g, t, frames, rng, True, 2 | 8)


def chargervariants(g, t, frames, rng):
    # the charger, leech and spitty variants beyond variant 0: the Drowned Charger's
    # slower walk and its 8-shot on death, the Dank Charger's fly, the kamikaze leech's
    # blast, the holy leech, the spitty's crawl
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, (typ, var) in enumerate([(23, 1), (23, 2), (55, 0), (55, 1), (55, 2), (31, 1)]):
        spawn(g, typ, var, 100 + 80 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def jumpingspiders(g, t, frames, rng):
    # the lvl2 spider and the ticking spider: their jump at a player in sight (state 6: the
    # Jump/Land events, the arc and the fall), the landings, the ticking spider's death blast
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, typ in enumerate((215, 250, 215, 250)):
        spawn(g, typ, 0, 120 + 120 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def golden_hearts(g, t, frames, rng):
    # golden hearts crumbling as the gapers' hits empty their containers (no debug 3: the
    # hearts must really drop): the coin poof, the coins thrown out and the enemies within
    # 80 turned to gold (Midas freeze), whose deaths drop pennies
    g.lua("local p = Isaac.GetPlayer(0) p:AddMaxHearts(12, false) p:AddHearts(12) "
        "p:AddGoldenHearts(6) return 1")
    for i in range(4):
        spawn(g, 10, 0, 160 + 100 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def brittle_bones(g, t, frames, rng):
    # Brittle Bones (549) with three empty bone hearts (no debug 3: the gapers' hits must
    # break them): each break throws a ring of ten bone tears that split in two on what they
    # hit, and raises the tears
    g.lua("local p = Isaac.GetPlayer(0) p:AddCollectible(549, 0, true) "
        "p:AddMaxHearts(12, false) p:AddHearts(12) p:AddBoneHearts(3) return 1")
    for i in range(4):
        spawn(g, 10, 0, 160 + 100 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 4)


def sulfuric_acid(g, t, frames, rng):
    # Sulfuric Acid (463): one tear in four is acid and destroys the grid it dies on; rocks
    # on the start cell's row and column (and two off them) to shoot at, no foes
    rocks(g, [((4, 4), 2), ((10, 4), 2), ((7, 2), 2), ((7, 6), 2), ((3, 2), 2), ((11, 6), 2)])
    items_walk(g, t, frames, rng, [463], foes=False)


def midas_touch(g, t, frames, rng):
    # Midas' Touch (202): an enemy the player touches turns to gold for 90 frames and takes
    # the player's coins in damage (15 given first); a gold enemy that dies bursts into pennies
    g.lua("Isaac.GetPlayer(0):AddCoins(15) return 1")
    items_walk(g, t, frames, rng, [202], bits=2 | 32, foe_types=(10, 10))


def tnt_drops(g, t, frames, rng):
    # 24 TNT barrels (grid 12) blown up by the walk's bombs: each blast's 1-in-100 roll on
    # its seed throws trinket 0x32 or 0x29 out of the pool
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddBombs(30) return 1")
    rocks(g, [((cx, cy), 12) for cx in (1, 3, 5, 9, 11, 13) for cy in (1, 2, 4, 5)])
    walk(g, t, frames, rng, False, 2 | 32 | 128, bomb=60)


def bombs(g, t, frames, rng):
    # the player's bombs: dropping them next to enemies (a boom fly, hoppers, a host and a
    # black maw) and next to blastable grid entities (poop, webs, TNT), so the fuse, the
    # arc, the blast damage and knockback and the blast's grid pass all run; "debug 3"
    # keeps the player alive through its own bombs
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddBombs(20) return 1")
    rocks(g, [((6, 2), 14), ((7, 2), 14), ((8, 2), 11), ((6, 6), 14), ((9, 4), 12),
        ((3, 5), 11)])
    for i, (typ, var) in enumerate([(25, 0), (29, 0), (27, 0), (225, 0)]):
        spawn(g, typ, var, 160 + 120 * i, 200 if i % 2 else 360)
    walk(g, t, frames, rng, True, 2 | 8 | 128, bomb=45)


def items_scatter_given(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'local p = Isaac.GetPlayer(0) p:AddCollectible(366, 0, true) '
        'p:AddBombs(20) return 1')
    walk(g, t, frames, rng, True, 2 | 8 | 128, bomb=45)


def items_gods_flesh_given(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'local p = Isaac.GetPlayer(0) p.Position = Vector(320, 400) '
        'p:AddCollectible(398, 0, true) '
        'local e = Isaac.Spawn(10, 0, 0, Vector(320, 340), Vector(0, 0), nil) '
        'e.MaxHitPoints = 500 e.HitPoints = 500 e:AddFreeze(EntityRef(p), 1000) return 1')
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048 | 4 | 2 | 8)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        # shoot the frozen gaper until it shrinks, then walk up into it (a shrunken
        # non-boss dies on the player's touch)
        held = 64 if 3 * n < 2 * frames else 64 | 4
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def gurdies(g, t, frames, rng):
    # Gurdy Jr. twice: subtype 2 (the small black one, which never picks the ring attack)
    # and subtype 1 (which spawns a partner on its first update and attacks once hurt);
    # slides, the eight-shot ring and the pooters out of its back, then the deathspawn
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.Spawn(99, 0, 2, Vector(320, 180), Vector(0, 0), nil) return 1")
    g.lua("Isaac.Spawn(99, 0, 1, Vector(200, 300), Vector(0, 0), nil) return 1")
    walk(g, t, frames, rng, True, 2 | 8)


def monstros(g, t, frames, rng):
    # Monstro in the start room (no boss room, so no deathspawn hearts/collectible):
    # jumps, spits, dies; "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    spawn(g, 20, 0, 320, 180)
    walk(g, t, frames, rng, True, 2 | 8)


def fistula_bosses(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.Spawn(71, 0, 1, Vector(320, 180), Vector(0, 0), nil) return 1")
    cleared = 0

    def stop(g):
        nonlocal cleared
        cleared = 0 if typed(g.entities(), 71, 72, 73) else cleared + 1
        return cleared == 30

    walk(g, t, frames, rng, True, 2 | 8 | 32, stop=stop)


def fistula_zero_bosses(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.Spawn(71, 0, 0, Vector(320, 180), Vector(0, 0), nil) return 1")
    cleared = 0

    def stop(g):
        nonlocal cleared
        cleared = 0 if typed(g.entities(), 71, 72, 73, 23) else cleared + 1
        return cleared == 30

    walk(g, t, frames, rng, True, 2 | 8 | 32, stop=stop)


def teratoma_bosses(g, t, frames, rng):
    # Teratoma (71.1): the masses split like Fistula's, and each small one that dies on a
    # free cell throws two spiders (85) out of itself
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.Spawn(71, 1, 0, Vector(320, 180), Vector(0, 0), nil) return 1")
    cleared = 0

    def stop(g):
        nonlocal cleared
        cleared = 0 if typed(g.entities(), 71, 72, 73, 85) else cleared + 1
        return cleared == 30

    walk(g, t, frames, rng, True, 2 | 8 | 32, stop=stop)


def status_fight(g, t, frames, rng, apply, types=(10, 18), every=60):
    # status effects on enemies: four foes (`types` alternate) get the status `apply` (Lua
    # run on each vulnerable enemy `e`, with the player `p`) before the first record and
    # again every `every` frames between frames ('X' records); the player walks and shoots
    # among them
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(4):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (types[i % 2], x, y))
    lua = ("local p = Isaac.GetPlayer(0) for _, e in ipairs(Isaac.GetRoomEntities()) do "
        "if e:IsVulnerableEnemy() then %s end end return 1" % apply)
    g.lua(lua)
    frames_seen = 0

    def again(g, t, args, held):
        nonlocal frames_seen
        frames_seen += 1
        if frames_seen % every == 0:
            lua_between_frames(g, t, args, held, lua)

    walk(g, t, frames, rng, True, 2 | 8, between=again)


def boss_fight(g, t, frames, rng, spawns, types, bits=2 | 8, hp=0, variants=None,
        cap_children=True, post="", bomb=0):
    # spawn the given (type, variant, subtype, x, y) at once (as a boss room's layout
    # does), then walk and shoot until every boss of the family is gone for 30 frames.
    # `hp` caps each boss's MaxHitPoints (a shorter fight keeps the trace small; only the
    # AI's HP-ratio phases care), `variants` selects the family members that are bosses.
    # `cap_children` re-caps the bosses an AI spawns every 60 frames: that is a HitPoints
    # change made from Lua between two frames, which the sim cannot reproduce, so a family
    # whose children are bosses themselves keeps their own health (and the stop condition
    # names only the spawned forms). `post` is Lua run on each spawned boss `e` right
    # after its spawn (before any frame, so the trace's first record already has it).
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for typ, var, sub, x, y in spawns:
        code = ("local e = Isaac.Spawn(%d, %d, %d, Vector(%d, %d), Vector(0, 0), nil)"
            % (typ, var, sub, x, y))
        if hp:
            code += " e.MaxHitPoints = %d e.HitPoints = %d" % (hp, hp)
        g.lua(code + " " + post + " return 1")
    cleared, calls = 0, 0
    clamp = ("for _, e in ipairs(Isaac.GetRoomEntities()) do if e:IsBoss() then "
        "e.MaxHitPoints = %d e.HitPoints = math.min(e.HitPoints, %d) end end return 1"
        % (hp, hp))

    def each(g):
        nonlocal calls
        calls += 1
        if hp and calls % 60 == 0:
            g.lua(clamp)   # the children a boss spawns get the same cap

    def alive(g):
        return [e for e in typed(g.entities(), *types)
            if variants is None or struct.unpack_from("<i", e[1], 0x34)[0] in variants]

    def stop(g):
        nonlocal cleared
        cleared = 0 if alive(g) else cleared + 1
        return cleared == 30

    walk(g, t, frames, rng, True, bits, stop=stop, bomb=bomb,
        each=each if hp and cap_children else None)


def larryjr_bosses(g, t, frames, rng):
    # Larry Jr.: the boss room's eight type-19 segments (the layout's cells, 40 px apart so
    # the state-0 proximity check links them into a chain); it weaves, spits and each dead
    # segment leaves a DeathHead/DeathBody01 corpse
    cells = [(250, 200), (290, 200), (330, 200), (370, 200), (150, 360), (190, 360),
        (230, 360), (270, 360)]
    boss_fight(g, t, frames, rng, [(19, 0, 0, x, y) for x, y in cells], (19,), hp=10)


def gemini_bosses(g, t, frames, rng):
    # Gemini (variant 0, whose baby is the variant-10 Gemini Baby) and Steven (variant 1,
    # the variant-11 Steven Baby): the two-part chase and the dash
    boss_fight(g, t, frames, rng, [(79, 0, 0, 250, 200), (79, 1, 0, 390, 360)], (79,),
        hp=30, variants=(0, 1), cap_children=False)


def haunt_bosses(g, t, frames, rng, subtype, hp=60, item=0):
    # The Haunt: immune in its skin while its Lil Haunts (25 HP, not bosses) orbit it, then
    # it peels and floats along the top wall spitting and firing its beam down. SubType 1
    # throws spiders; SubType 2 fires an aimed spiral and two bouncing diagonal beams.
    # SubType 0 rolls a boss colour (Entity_NPC::Init), so a normal Haunt depends on seeds.
    # Polyphemus kills the Lil Haunts quickly while a full-health Haunt lives to attack.
    if item:
        g.lua("Isaac.GetPlayer(0):AddCollectible(%d, 0, true) return 1" % item)
    boss_fight(g, t, frames, rng, [(260, 0, subtype, 320, 200)], (260,), hp=hp,
        variants=(0,), cap_children=False)


def lil_haunts(g, t, frames, rng):
    # three Lil Haunts with no parent: they break away at once, chase and shoot
    boss_fight(g, t, frames, rng, [(260, 10, 0, 200, 200), (260, 10, 0, 440, 200),
        (260, 10, 0, 320, 360)], (260,))


def lil_haunt_orphan(g, t, frames, rng):
    # a Lil Haunt whose parent (a weak gaper, set from Lua) dies is killed with it
    g.lua("local e = Isaac.Spawn(10, 0, 0, Vector(320, 200), Vector(0, 0), nil) "
        "e.MaxHitPoints = 5 e.HitPoints = 5 "
        "local l = Isaac.Spawn(260, 10, 0, Vector(440, 200), Vector(0, 0), nil) "
        "l.Parent = e return 1")
    boss_fight(g, t, frames, rng, [], (260,))


def hollow_bosses(g, t, frames, rng):
    # The Hollow (Larry Jr. variant 1): the same chain, its dark tint and the fart
    cells = [(250, 200), (290, 200), (330, 200), (370, 200), (150, 360), (190, 360),
        (230, 360), (270, 360)]
    boss_fight(g, t, frames, rng, [(19, 1, 0, x, y) for x, y in cells], (19,),
        hp=10, variants=(1,))


def ovum_bosses(g, t, frames, rng):
    # The Blighted Ovum (Gemini variant 2): the charge and its own baby
    boss_fight(g, t, frames, rng, [(79, 2, 0, 320, 200)], (79,), hp=40, variants=(2,),
        cap_children=False)


def megafatty_bosses(g, t, frames, rng):
    # Mega Fatty (264): it sucks the player and the room's shots and pickups in, pukes lobbed
    # shots, jumps at the player's lead and lands in red creep, and farts dips or a burst of
    # shots (hurting the player within 100)
    boss_fight(g, t, frames, rng, [(264, 0, 0, 320, 200)], (264,), hp=150)


def darkone_bosses(g, t, frames, rng):
    # Dark One: the jumps, the eight-way shot, the beam and the charge
    boss_fight(g, t, frames, rng, [(267, 0, 0, 320, 200)], (267,), hp=60,
        bits=2 | 8 | 256)


def megamaw_bosses(g, t, frames, rng, subtype=0):
    # Mega Maw (262): the spit, the hopper summon and the fire rings orbiting it (fire shots
    # that hit enemies too); SubType 2 throws spiders instead and never fires a ring
    boss_fight(g, t, frames, rng, [(262, 0, subtype, 320, 200)], (262,), hp=200,
        post="e.SubType = %d" % subtype)


def polycephalus_bosses(g, t, frames, rng, typ=269, subtype=0):
    # Polycephalus (269; SubType 2 brings a twin) or The Stain (401): the burrow, the
    # surfacing attacks, the worms/chargers they summon and The Stain's creep and volleys
    boss_fight(g, t, frames, rng, [(typ, 0, subtype, 320, 200)], (typ,), hp=60)


def dinglepoop_bosses(g, t, frames, rng):
    # a dirty poop (variant 1) 40 px from the Dingle: is_poop_update's hurt_surroundings
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua('local e = Isaac.Spawn(261, 0, 0, Vector(320, 240), Vector(0, 0), nil) '
        'e.MaxHitPoints = 60 e.HitPoints = 60 return 1')
    g.lua('Isaac.GridSpawn(GridEntityType.GRID_POOP, 1, Vector(320, 280), true) return 1')
    walk(g, t, frames, rng, False, 2 | 8)


def duke_bosses(g, t, frames, rng):
    # The Duke of Flies: the vertical bob, the fly spawns and the head's charge
    boss_fight(g, t, frames, rng, [(67, 0, 0, 320, 200)], (67,), hp=60)


def duke0_bosses(g, t, frames, rng):
    # The subtype-0 Duke (its spawn rolls the boss colour 2 here, so SubType is set back
    # to 0 before the first frame): Attack02 spits a big Attack Fly (0x12, 1.25x scale,
    # 1.8x HP)
    boss_fight(g, t, frames, rng, [(67, 0, 0, 320, 200)], (67,), hp=60, post="e.SubType = 0")


def duke1_bosses(g, t, frames, rng):
    # The subtype-1 Duke: the Attack03 roll without the swarm condition, its nine-shot at
    # the fly push and the Moter it spits (a seed's subtype-0 Duke spits a big Attack Fly)
    boss_fight(g, t, frames, rng, [(67, 0, 1, 320, 200)], (67,), hp=60)


def husk_bosses(g, t, frames, rng, subtype=0):
    # The Husk (the Duke's variant 1), its SubType set after the spawn: the faster drift,
    # the nine-shot from above at the fly push, two attack flies and a thrown spider (a Boom
    # Fly for SubType 1) and the ten boss shots; SubType 2 only pushes and shoots
    boss_fight(g, t, frames, rng, [(67, 1, subtype, 320, 200)], (67,), hp=60,
        post="e.SubType = %d" % subtype)


def forsaken_bosses(g, t, frames, rng, subtype=0):
    # The Forsaken (403; SubType 1 is the black one): the Bony (Black Bony) summons, the faded
    # drift to the room's centre, the four rotating Brimstone beams (SubType 0) and the Dank
    # Death's Heads (SubType 1)
    boss_fight(g, t, frames, rng, [(403, 0, subtype, 320, 200)], (403,), bits=2 | 8 | 256,
        hp=200, post="e.SubType = %d" % subtype)


def bighorn_bosses(g, t, frames, rng, bomb=0):
    # Big Horn (411.0) makes small and big holes (411.1/2); bombs can fall into them
    # and be swallowed or held by the boss.
    if bomb:
        g.lua("Isaac.GetPlayer(0):AddBombs(99) return 1")
    boss_fight(g, t, frames, rng, [(411, 0, 0, 320, 200)], (411,), hp=60,
        variants=(0,), bits=2 | 8 | 128, bomb=bomb)


def famine_bosses(g, t, frames, rng):
    # Famine: the gallop, the jump and the four-shot spread
    boss_fight(g, t, frames, rng, [(63, 0, 0, 320, 200)], (63,), hp=60)


def pestilence_bosses(g, t, frames, rng, subtype=0):
    # Pestilence: the axis walk with its creep and puffs, the acid shot (SubType 1: the
    # burst), the Chargers/Spitties (a Trite) and, below half health, the headless drift
    # with its attack flies (a spider)
    boss_fight(g, t, frames, rng, [(64, 0, subtype, 320, 200)], (64,), hp=60)


def widow_bosses(g, t, frames, rng):
    # Widow: the charge across the room and the spiders/flies it lets out
    boss_fight(g, t, frames, rng, [(100, 0, 0, 320, 200)], (100,), hp=60)


def pin_bosses(g, t, frames, rng):
    # Pin: the burrow and the jump out of the floor (the variants' own segments are not
    # spawned here)
    boss_fight(g, t, frames, rng, [(62, 0, 0, 320, 200)], (62,), hp=60)


def scolex_bosses(g, t, frames, rng):
    # Scolex (Pin variant 1): its burrowing chain and laser attack
    boss_fight(g, t, frames, rng, [(62, 1, 0, 320, 200)], (62,), hp=60)


def frail_bosses(g, t, frames, rng, subtype=0):
    # The Frail (Pin variant 2): its burrowing chain, its revival into the second phase and
    # that phase's held and fired Brimstone beams (Attack3); SubType 1 is the black one
    boss_fight(g, t, frames, rng, [(62, 2, subtype, 320, 200)], (62,), hp=60,
        bits=2 | 8 | 256, post="e.SubType = %d" % subtype)


def dingle_bosses(g, t, frames, rng):
    # Dingle: the charges, the four Dingle flies, the poop spray and its bombs
    boss_fight(g, t, frames, rng, [(261, 0, 0, 320, 200)], (261,), hp=60,
        bits=2 | 8 | 128 | 256)


def dangle_bosses(g, t, frames, rng):
    # Dangle (Dingle's variant 1): corn shots, Corn Mines, the fart and slippery creep of its
    # slide and the brown dips it throws
    boss_fight(g, t, frames, rng, [(261, 1, 0, 320, 200)], (261,), hp=60,
        bits=2 | 8 | 128 | 256)


def dingle_champion_bosses(g, t, frames, rng):
    # the subtype-2 Dingle: the eight-shot ring, the faster slides and the spiders
    boss_fight(g, t, frames, rng, [(261, 0, 2, 320, 200)], (261,), hp=60,
        bits=2 | 8 | 128 | 256)


def turdlings_bosses(g, t, frames, rng):
    # the Turdlings (0xed variant 2): the charges' slippery creep and farts, and the brown
    # dips thrown out at each stop
    boss_fight(g, t, frames, rng, [(237, 2, 0, 260, 200), (237, 2, 0, 380, 260)], (237,),
        hp=60, variants=(2,), bits=2 | 8 | 128 | 256)


def gurglings_troll_bosses(g, t, frames, rng):
    # the subtype-2 Gurglings boss (0xed variant 1): a troll bomb dropped on every 15th frame
    # of its charges, whose blasts hurt it (and its kind) for 5
    boss_fight(g, t, frames, rng, [(237, 1, 2, 260, 200), (237, 1, 2, 380, 260)], (237,),
        hp=60, variants=(1,), bits=2 | 8 | 128 | 256)


def peep_bosses(g, t, frames, rng, variant=0, subtype=0):
    # Peep (68.0) or The Bloat (68.1): the jump and its landing, the rings, the creep, The
    # Bloat's beams when the player lines up and the eyes popping out (68.10, 68.11), which
    # bounce around until their parent dies; subtype 1 drips creep (Peep) or lobs shots and
    # calls chargers (The Bloat)
    boss_fight(g, t, frames, rng, [(68, variant, subtype, 320, 200)], (68,), hp=60,
        variants=(variant,), bits=2 | 8 | 128 | 256)


def blue_gapers(g, t, frames, rng):
    # Blue Gapers (297): Hush's gapers, spawned after the room's first frame, play their
    # appearance, then walk the target path and gasp at a player in sight
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(3):
        spawn(g, 297, 0, 160 + 150 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8)


def blisters(g, t, frames, rng):
    # Blisters (303): the axis hops toward the player, the Dark Ball (404.1) they spit and
    # chase, and the Sack (30.2) each leaves at half health when shot dead
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(3):
        spawn(g, 303, 0, 160 + 150 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8)


def black_bonies(g, t, frames, rng):
    # Black Bonies (277): the Bony walk, three bone throws per attack, and the 40/60 blast
    # (with its saved crater) each dies in
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(3):
        spawn(g, 277, 0, 160 + 150 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8)


def deaths_heads(g, t, frames, rng):
    # Death's Heads: the invincible one (212.0), two Dank ones (212.1) the shots kill and a
    # Flesh one (286); the diagonal bounce, then the fade-out of all but the Dank ones once
    # no enemy is left, the Flesh one bursting into its ring
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i, (tp, v) in enumerate([(212, 0), (212, 1), (212, 1), (286, 0)]):
        spawn(g, tp, v, 160 + 110 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8)


def gurglings_plain(g, t, frames, rng):
    # three plain Gurglings (0xed variant 0): the creep trail and the ring at each stop
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(3):
        x, y = 160 + 150 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(237, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (x, y))
    walk(g, t, frames, rng, True, 2 | 8 | 128 | 256)


def mr_mines(g, t, frames, rng, shoot=True, pits=True, hp=0):
    # Mr. Mine (311): two of them moving between five pits, lunging and digging in and out
    # (with the water's splashes in the Flooded Caves); without pits they never come up
    # and are removed; `hp` caps their health so the shots kill them (the death's ring)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    if pits:
        rocks(g, [((3, 2), 7), ((11, 2), 7), ((3, 6), 7), ((11, 6), 7), ((7, 2), 7)])
    for x in (200, 440):
        code = "local e = Isaac.Spawn(311, 0, 0, Vector(%d, 280), Vector(0, 0), nil)" % x
        if hp:
            code += " e.MaxHitPoints = %d e.HitPoints = %d" % (hp, hp)
        g.lua(code + " return 1")
    walk(g, t, frames, rng, shoot, 2 | 8 | 128 | 256)


def mr_mine_bridge(g, t, frames, rng):
    # Mr. Mine on the room's only pit; on the 90th frame a bomb left of the rock beside the
    # pit blows the rock into it (Room::TryMakeBridge): its pit gone, Mr. Mine dies (or,
    # underground, gives up and is removed)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, [((5, 2), 7), ((4, 2), 2)])
    spawn(g, 311, 0, 440, 280)
    n = 0

    def bomb(game, trace, args, held):
        nonlocal n
        n += 1
        if n == 90:
            lua_between_frames(game, trace, args, held, "Isaac.Spawn(4, 0, 0, "
                "Vector(160, 200), Vector(0, 0), nil) return 1")

    walk(g, t, frames, rng, False, 2 | 8 | 128 | 256, between=bomb)


def items_pyromaniac(g, t, frames, rng):
    # Pyromaniac given with ten bombs and two red hearts short (no debug 3: the blasts
    # really hit the player): the walk drops a bomb every 40 frames, each blast at its feet
    # heals a heart until the hearts are full, then does nothing
    g.lua("local p = Isaac.GetPlayer(0) p:AddCollectible(223, 0, true) p:AddBombs(10) "
        "p:AddHearts(-4) return 1")
    walk(g, t, frames, rng, False, 2 | 8 | 128, bomb=40)


def items_gimpy(g, t, frames, rng):
    # Gimpy among twelve gapers shot down (debug 3): each kill rolls its half heart (one time
    # in 20 for a gaper's 10 hit points), each hit taken its soul heart
    g.lua('Isaac.ExecuteCommand("debug 3") Isaac.GetPlayer(0):AddCollectible(225, 0, true) '
        'return 1')
    for i in range(12):
        g.lua("Isaac.Spawn(10, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (120 + 80 * (i % 6), 200 + 120 * (i // 6)))
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def items_given(g, t, frames, rng, ids, foe_types=(10, 10), bits=2 | 8):
    # the items given at once (AddCollectible from Lua before the first record: no stacked
    # pedestals), then a walk shooting among four foes; bit 8 records the shots' updates (32
    # the pickups', 64 the familiars')
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("local p = Isaac.GetPlayer(0) %s return 1"
        % " ".join("p:AddCollectible(%d, 0, true)" % i for i in ids))
    for i in range(4):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (foe_types[i % 2], x, y))
    walk(g, t, frames, rng, True, bits)


def jaw_bone(g, t, frames, rng):
    # Jaw Bone (548) thrown along the shots: it grabs a free coin or key it overlaps and
    # carries it back to the player, and its throw hits the gapers (any contact sends it back)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddCollectible(548, 0, true) return 1")
    for i in range(4):
        spawn(g, 10, 0, 160 + 100 * i, 180 + 160 * (i % 2))
    for i in range(6):
        g.lua("Isaac.Spawn(5, %d, 1, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (30 if i % 2 else 20, 140 + 75 * i, 200 + 60 * (i % 3)))
    walk(g, t, frames, rng, True, 2 | 8 | 32 | 64)


def strange_attractor(g, t, frames, rng):
    # Strange Attractor (315): its tears and bombs (one every 90 frames) pull the gapers, the
    # free coins and keys and the closed chest within 250
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("local p = Isaac.GetPlayer(0) p:AddCollectible(315, 0, true) p:AddBombs(20) return 1")
    for i in range(4):
        spawn(g, 10, 0, 160 + 100 * i, 180 + 160 * (i % 2))
    for i, v in enumerate((20, 30, 50, 20, 30)):
        g.lua("Isaac.Spawn(5, %d, 1, Vector(%d, 260), Vector(0, 0), nil) return 1"
            % (v, 140 + 90 * i))
    walk(g, t, frames, rng, True, 2 | 8 | 32 | 128, bomb=90)


def plates_fires(g, t, frames, rng):
    # a pressure plate beside the player with red (33.1) and purple (33.3) fireplaces along
    # the room's top: stepping on it marks the room's plates done, turns the red fires into
    # normal ones and the purple into blue ones (Entity_NPC::Morph), each updated at once
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GridSpawn(20, 0, Vector(320, 320), true) return 1")
    for i, v in enumerate((1, 1, 3, 3)):
        spawn(g, 33, v, 160 + 100 * i, 200)
    walk(g, t, frames, rng, False, 2 | 8)


def sissy_longlegs(g, t, frames, rng):
    # Sissy Longlegs (280) among gapers the player leaves alone: it walks and stands in turns
    # and, while the room has enemies, plays Spawn every 150 + Random(300) frames (the first
    # at once), whose event adds a blue spider (AddBlueSpider); the spiders hunt the gapers
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddCollectible(280, 0, true) return 1")
    for i in range(6):
        spawn(g, 10, 0, 160 + 70 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, False, 2 | 8 | 64)


def timed_actives(g, t, frames, rng):
    # the timed active items (Entity_Player::IsItemTimed) fill their charge one a
    # control_active_item call: Butter Bean (294) given empty, then the pedestal walk's Wait
    # What? (484) and Glass Cannon (352) swapped in and out with their charges (never used)
    g.lua("Isaac.GetPlayer(0):AddCollectible(294, 0, true) return 1")
    items_walk(g, t, frames, rng, [484, 352], foes=False)


def spectral_rocks(g, t, frames, rng):
    # Ouija Board (115) and The Parasite (104) among rocks and metal blocks: a spectral tear
    # over a solid grid entity runs its collision effects (the split) one frame in four
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("local p = Isaac.GetPlayer(0) p:AddCollectible(115, 0, true) "
        "p:AddCollectible(104, 0, true) return 1")
    rocks(g, [((x, y), 2 + (x + y) % 2) for x in (3, 5, 7, 9, 11) for y in (1, 5)])
    walk(g, t, frames, rng, True, 2 | 8)


def magneto(g, t, frames, rng):
    # Magneto (53): the free coins, keys, bombs and the hearts the player can take fly to it
    # over a row of rocks (Entity_Pickup::update_magnet_effect); at full health the red
    # heart stays, and so does the battery without an active item to charge
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddCollectible(53, 0, true) return 1")
    rocks(g, [((x, 3), 2) for x in (2, 4, 6, 8, 10, 12)])
    kinds = ((20, 1), (30, 1), (40, 1), (10, 1), (10, 3), (10, 6), (90, 1))
    for i, (v, st) in enumerate(kinds):
        g.lua("Isaac.Spawn(5, %d, %d, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (v, st, 100 + 60 * i, 200 + 100 * (i % 2)))
    walk(g, t, frames, rng, False, 2 | 8 | 32)


def tear_blasts(g, t, frames, rng, flags=0x105038):
    # tears with status flags (confusion, freeze, fear, slow, poison) dropped at rest beside
    # a gaper every 45 frames; explosive (0x1000), they fall and blast it (Game::BombDamage's
    # status effects), else a walking gaper takes them (ApplyTearFlagEffects)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(4):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(10, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1" % (x, y))
    n = 0

    def drop(game, trace, args, held):
        nonlocal n
        n += 1
        if n % 45 == 0:
            lua_between_frames(game, trace, args, held, "for _, e in "
                "ipairs(Isaac.GetRoomEntities()) do if e.Type == 10 then local t = "
                "Isaac.Spawn(2, 0, 0, e.Position + Vector(30, 0), Vector(0, 0), "
                "Isaac.GetPlayer(0)):ToTear() t.TearFlags = %d t.Height = -8 "
                "t.FallingSpeed = 4 break end end return 1" % flags)

    walk(g, t, frames, rng, False, 2 | 4 | 8, between=drop)


def tumors(g, t, frames, rng, variant_type=229, count=3):
    # the Tumor (229) or Psy Tumor (253): the diagonal drift, the random shots and the ones
    # the damage taken brings
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(count):
        spawn(g, variant_type, 0, 160 + 150 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8 | 128 | 256)


def lust_bosses(g, t, frames, rng):
    # Lust and Super Lust: the walk at the player, the plain sight speed-up and the
    # super variant's creep trail
    boss_fight(g, t, frames, rng, [(47, 0, 0, 260, 200), (47, 1, 0, 380, 260)], (47,),
        hp=60, variants=(0, 1))


def envy_bosses(g, t, frames, rng):
    # Envy: the bounce, the wall drift and the death split into two (three for Super
    # Envy) smaller ones; the halves split no further
    boss_fight(g, t, frames, rng, [(51, 0, 0, 260, 200), (51, 1, 0, 380, 260)], (51,),
        hp=60, variants=(0, 1))


def sloth_bosses(g, t, frames, rng):
    # Sloth, Super Sloth and Ultra Pride: the charged shot, the two thrown spiders, the
    # three-shot spread and the creep trail
    boss_fight(g, t, frames, rng, [(46, 0, 0, 240, 200), (46, 1, 0, 320, 300),
        (46, 2, 0, 400, 200)], (46,), hp=60, variants=(0, 1, 2))


def gluttony_bosses(g, t, frames, rng):
    # Gluttony and Super Gluttony: the eight-way ring, the super's five-shot spread and
    # the laser attacks (bit 256 records the beams' own updates)
    boss_fight(g, t, frames, rng, [(49, 0, 0, 260, 200), (49, 1, 0, 380, 260)], (49,),
        hp=60, variants=(0, 1), bits=2 | 8 | 256)


def horseman_bosses(g, t, frames, rng):
    # The Headless Horseman: the body (83) and its head (82), the head's wander and its
    # charged falling shot, the body's charge across the room (with the wrap) and its
    # three-shot spread
    boss_fight(g, t, frames, rng, [(82, 0, 0, 260, 160), (83, 0, 0, 260, 280)], (82, 83),
        hp=60)


def blastocyst_bosses(g, t, frames, rng):
    # Blastocyst: the big body (74) and the two mediums (75) and smalls (76) it splits
    # into; the jump, the shockwave and the ring attacks
    boss_fight(g, t, frames, rng, [(74, 0, 0, 320, 200)], (74, 75, 76), hp=60)


def ragman_bosses(g, t, frames, rng):
    # Rag Man (405 variant 0) with its rolling head (405 variant 1) and the raglings it
    # spits out; the head's roll, the body's hops and the respawn
    boss_fight(g, t, frames, rng, [(405, 0, 0, 320, 180)], (405,), hp=60, variants=(0,))


def ragmega_bosses(g, t, frames, rng, hp=60):
    # Rag Mega (409 variant 0): the diagonal bounce, its three balls (409.1) breaking off at
    # 75/50/25% health, the rag lings of Attack01, the Cover and, once a rag ling lies in a
    # pile, the Rebirth Pillars (409.2) of Attack02 that revive it
    boss_fight(g, t, frames, rng, [(409, 0, 0, 320, 200)], (409,), hp=hp, variants=(0,))


def ragman_revive(g, t, frames, rng):
    # Rag Man (405 variant 0, 400 HP) while the player stands still and shoots along the
    # axis of its nearest standing rag ling (246 variant 1; standing still keeps the walk
    # out of the open doors of the room it was spawned in): a rag ling killed while its Rag
    # Man lives drops into a rag pile (ai_hopper's state 0x10) that the Rag Man revives
    # (state 2)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("local e = Isaac.Spawn(405, 0, 0, Vector(320, 180), Vector(0, 0), nil) "
        "e.MaxHitPoints = 400 e.HitPoints = 400 return 1")
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            x, y = player_xy(g)
            ents = g.entities()
            aims = [struct.unpack_from("<ff", b, 0x660) for a, b in typed(ents, 246)
                if struct.unpack_from("<I", b, 0xec8)[0] not in (2, 0x10)]
            aims = aims or [struct.unpack_from("<ff", b, 0x660) for a, b in typed(ents, 405)]
            held = 0
            if aims:
                ex, ey = min(aims, key=lambda e: (e[0] - x) ** 2 + (e[1] - y) ** 2)
                dx, dy = ex - x, ey - y
                if abs(dx) >= abs(dy):
                    held = 32 if dx > 0 else 16
                else:
                    held = 128 if dy > 0 else 64
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def littlehorn_bosses(g, t, frames, rng):
    # Little Horn: the charge, the dark balls and the hole it drops the player into (bit
    # 128 records the bombs a boss color turns the dark balls into)
    boss_fight(g, t, frames, rng, [(404, 0, 0, 320, 200)], (404,), hp=60, variants=(0,),
        bits=2 | 8 | 128)


def gurdy_bosses(g, t, frames, rng):
    # Gurdy: the pooter spawns from her back, the fly swarms and the triple shot
    boss_fight(g, t, frames, rng, [(36, 0, 0, 320, 190)], (36,), hp=60)


def chub_bosses(g, t, frames, rng, variant=0, subtype=0):
    # Chub, C.H.A.D. and The Carrion Queen: their charges and segmented bodies
    boss_fight(g, t, frames, rng, [(28, variant, subtype, 320, 200)], (28,), hp=60,
        variants=(variant,), post="e.SubType = %d" % subtype)


def monstro2_bosses(g, t, frames, rng):
    # Monstro II: the hop, the brimstone laser and the nine-shot spread (bit 256 records
    # the beam's own update)
    boss_fight(g, t, frames, rng, [(43, 0, 0, 320, 200)], (43,), hp=60, bits=2 | 8 | 256)


def maws(g, t, frames, rng, variants=(0, 1)):
    # maws and red maws around the start room: they track the player, spit, and the red
    # ones burst into a ring of shots when killed (variant 2 keeps an Eternal Fly child);
    # "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    wave = [(26, variants[i % len(variants)]) for i in range(6)]
    for i, (typ, var) in enumerate(wave):
        x, y = 120 + 80 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, var, x, y))
    walk(g, t, frames, rng, True, 2 | 8)


def mr_maws(g, t, frames, rng):
    # Mr. Maws (35.0) and Mr. Red Maws (35.2): the body walks at the player dragging its head,
    # which lunges on its neck (35.10) and is pulled back; a killed head leaves a gusher and
    # a (red) maw, the red one's four shots first, a killed body a maw; "debug 3" keeps the
    # run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i, var in enumerate((0, 2, 0, 2)):
        spawn(g, 35, var, 160 + 100 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8)


def hangers(g, t, frames, rng):
    # Hangers (90): each spawns its Eternal Fly (96) circling it on its first update, picks
    # a head off its InitSeed, drifts toward the player and shoots; "debug 3" keeps the run
    # alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(3):
        spawn(g, 90, 0, 160 + 140 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8)


def fat_sacks(g, t, frames, rng):
    # Fat Sacks (209): they walk the grid at the player and jump at its lead, the landing's
    # ring of six shots and red creeps; a killed one comes back as a Blubber (210) one time
    # in three; "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(3):
        spawn(g, 209, 0, 160 + 140 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8 | 16)


def blue_boils(g, t, frames, rng):
    # Blue Boils (298): they swell, then shoot a big shot or a fan near the player, staying
    # at their spot; "debug 3" keeps the run alive
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(3):
        spawn(g, 298, 0, 160 + 140 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8)


# ---- level dumps ----
# Every (stage, stage type) a normal run can generate; the console command "stage N[a|b]"
# sets type 0/1/2 and calls Level::Init
# Stage 9 (the Blue Womb) is generated by Level::generate_blue_womb, not
# Level::generate_dungeon, but is dumped the same way.
# types 0/1/2 are the original/Afterbirth/WOTL floors of chapters 1-4; Sheol/Cathedral
# (stage 10) and the Dark Room/Chest (stage 11) only have their two, The Void one
LEVEL_STAGES = ([(st, ty) for st in range(1, 9) for ty in (0, 1, 2)]
    + [(9, 0), (10, 0), (10, 1), (11, 0), (11, 1), (12, 0)])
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
    out.append(struct.pack("<7i", i32(mgr), i32(mgr + 0x1f0), g.read(a + 0x215ea5, 1)[0],
        pre[1], pre[2], pre[3], g.read(mgr + 0xf0ae, 1)[0]))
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


# the collectibles the item traces place on pedestals, by effect: the treasure and boss
# pools' stat items (EvaluateItems' blocks), then one tear-flag item per trace.
# The Inner Eye (2) is the tears weapon's own multishot (GetMultiShotParams).
ITEM_STATS = [6, 4, 7, 14, 165, 176, 183, 255, 339, 341, 397, 197, 46, 253, 20, 2]
ITEM_FLAGS = {"pierce": [48], "homing": [3], "spectral": [115], "poison": [103],
    "split": [104], "bounce": [5], "persist": [169], "grow": [132]}


def items_walk(g, t, frames, rng, ids, bits=0, pocket_use=False, foes=True,
        foe_types=(18, 13), shoot_hold=0):
    # the pedestals are spawned before the first recorded frame: a spawn inside the command
    # loop would run its Init (and its MT draws) between frames, which the 'F' records
    # cannot replay, and the trace goes malformed from there. The player keeps returning to
    # the pedestal stack (they are all at its start position), picking one up per item
    # animation while it walks and shoots among flies (`foe_types` alternate; gapers for the
    # ground effects that skip flying enemies) or at the walls without foes (an item whose
    # hit effects are not ported still fires and splashes); "debug 3" keeps the run alive.
    # shoot_hold: hold one random shoot direction that many frames, then let go for ten (the
    # charge weapons fire on the release)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in ids:
        g.lua("Isaac.Spawn(5, 100, %d, Isaac.GetPlayer(0).Position, Vector(0, 0), nil) "
            "return 1" % i)
    for i in range(4 if foes else 0):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (foe_types[i % 2], x, y))
    x0, y0 = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
    g.reply(["sync %d" % (1 | 16 | 32 | 1024 | 2048 | 4 | 2 | bits)])
    held, left, n, use, aim = 0, 0, 0, 0, 16
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            if left <= 0:
                x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
                # stay near the pedestal stack but never walk into a door
                held = steer(x, y, x0, y0) if (x - x0) ** 2 + (y - y0) ** 2 > 4900 \
                    else rng.choice(MOVES)
                if rng.random() < 0.6:
                    held |= rng.choice([16, 32, 64, 128])
                for (dx, dy), back in DOORS:
                    if abs(x - dx) < 70 and abs(y - dy) < 70:
                        held, left = (held & ~15) | back, 6
                        break
                if left <= 0:
                    left = rng.randint(1, 10)
            left -= 1
            use = 1024 if pocket_use and n in (120, 240) else 0
            if shoot_hold:
                phase = n % (shoot_hold + 10)
                if phase == 0:
                    aim = rng.choice([16, 32, 64, 128])
                held = (held & ~240) | (aim if phase < shoot_hold else 0)
        record_sync(g, t, kind, args, held | use)
        g.reply(["held %d" % (held | use)])


def items_trinket_walk(g, t, frames, rng, trinket, ids=(), **walk):
    # ids: pedestals to pick up as well; walk: items_walk's options
    g.lua("Isaac.GetPlayer(0):AddTrinket(%d) return 1" % trinket)
    items_walk(g, t, frames, rng, list(ids), **walk)


def items_bumbo(g, t, frames, rng):
    # Bumbo (385) among 30 pennies spawned before the first recorded frame: it takes them
    # and levels up (6, 12 and 24 coins) to its walking form, which hunts the gapers and
    # bombs them, while its drops come out near the player
    for i in range(30):
        x, y = 100 + 40 * (i % 12), 180 + 60 * (i // 12)
        g.lua("Isaac.Spawn(5, 20, 1, Vector(%d, %d), Vector(0, 0), nil) return 1" % (x, y))
    items_walk(g, t, frames, rng, [385], bits=2 | 4 | 32 | 64 | 128, foe_types=(10, 10))


def items_trinket_coins(g, t, frames, rng, trinket):
    # a penny trinket among 24 pennies spawned before the first recorded frame: each pickup
    # rolls its effect on the trinket's own RNG of the player's trinket vector (the sim
    # derives the vector from the per-collectible one)
    g.lua("Isaac.GetPlayer(0):AddTrinket(%d) return 1" % trinket)
    for i in range(24):
        x, y = 100 + 40 * (i % 12), 180 + 120 * (i // 12)
        g.lua("Isaac.Spawn(5, 20, 1, Vector(%d, %d), Vector(0, 0), nil) return 1" % (x, y))
    items_walk(g, t, frames, rng, [], bits=2 | 32 | 64 | 128, foe_types=(10, 10))


def walkthrough_item(g, t, frames, rng, item, lua="", **walk):
    # lua: more of the player's setup (hearts) after the item; walk: walkthrough's options
    g.lua("local p = Isaac.GetPlayer(0) p:AddCollectible(%d, 0, true) %s return 1"
        % (item, lua))
    walkthrough(g, t, frames, rng, **walk)


def walkthrough_trinket(g, t, frames, rng, trinket, **walk):
    # the walkthrough holding a trinket whose effect needs the floor's uncleared rooms
    g.lua("Isaac.GetPlayer(0):AddTrinket(%d) return 1" % trinket)
    walkthrough(g, t, frames, rng, **walk)


def camwalk(g, t, frames, rng):
    # the walkthrough's floor up to its big room whose Ulcer (289) attacks: the player
    # keeps moving there without shooting, so the enemy's update asks
    # Camera::IsPosVisible against a scrolling camera (record with --seed=332: start seed
    # 0x3fb3a7c5's descriptor 8 is the 26x7 room from config 1100, a guaranteed Ulcer)
    walkthrough(g, t, frames, rng, camp=8)


def lroom_camp(g, t, frames, rng):
    # the walkthrough's floor up to its first L-shaped room, where the player keeps moving
    # without shooting so its enemies live: Room::GetClampedPosition with margins,
    # IsPositionInRoom and GetRandomPosition over the L area, GetCenterPos's fixed cell
    walkthrough(g, t, frames, rng, camp=first_l_room)


def gurdywalk(g, t, frames, rng):
    # the walkthrough's Caves floor up to its boss room, a one-cell Gurdy layout (36 from the
    # room's spawn cell): her first update moves the player to her column at y 400. The
    # player keeps moving there without shooting (record with --seed=8, 12, 33, 34 or 35:
    # their start seeds' descriptor 0 is that room)
    walkthrough(g, t, frames, rng, camp=0)


def optionswalk(g, t, frames, rng):
    # the walkthrough's floor up to its treasure room of SubType 1 (the one-in-a-hundred
    # roll): its two pedestals are options, so taking one makes the other leave. The player
    # walks onto the nearest one (record with --seed=81, 294, 394, 452, 513 or 712: their
    # start seeds' descriptor 3 is that room)
    walkthrough(g, t, frames, rng, camp=3, grab=True)


def items(g, t, frames, rng):
    items_walk(g, t, frames, rng, ITEM_STATS)


def items_wafer(g, t, frames, rng):
    items_walk(g, t, frames, rng, [108])


def items_wafer_damage(g, t, frames, rng):
    g.lua("local p=Isaac.GetPlayer(0) p:AddCollectible(108, 0, true) "
        "p.Position=Vector(320, 280) return 1")
    grid_cells(g, [(7, 4, 8, 0, 7300, 0)])
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def items_health_damage(g, t, frames, rng, item):
    g.lua("local p=Isaac.GetPlayer(0) "
        + "p:AddMaxHearts(8) p:AddHearts(8) "
        + ("for i=1,30 do p:AddCollectible(46, 0, true) end " if item == 219 else "")
        + ("p:AddCollectible(%d, 0, true) " % item if item else "")
        + "p.Position=Vector(240, 280) return 1")
    grid_cells(g, [(7, 4, 8, 0, 7300, 0)])
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            x, _ = player_xy(g)
            held = 2 if n > 5 and x < 318 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def black_hearts(g, t, frames, rng):
    # black hearts lost on spikes: each one that leaves fires The Necronomicon (40 to every
    # enemy) under its giant book (Entity_Player::TakeDamage); the gapers are frozen and far
    # off so only the blasts hurt them
    g.lua("local p=Isaac.GetPlayer(0) p:AddMaxHearts(2) p:AddHearts(2) p:AddBlackHearts(6) "
        "p.Position=Vector(240, 280) "
        "for _, v in ipairs({{120, 160}, {520, 160}, {120, 400}}) do "
        "local e = Isaac.Spawn(10, 0, 0, Vector(v[1], v[2]), Vector(0, 0), nil) "
        "e.MaxHitPoints = 200 e.HitPoints = 200 e:AddFreeze(EntityRef(p), 2000) end return 1")
    grid_cells(g, [(7, 4, 8, 0, 7300, 0)])
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            x, _ = player_xy(g)
            held = 2 if n > 5 and x < 318 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_placenta_heal(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'local p=Isaac.GetPlayer(0) p:AddCollectible(218, 0, true) '
        'p:AddHearts(-2) return 1')
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def items_ball_projectiles(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") local p=Isaac.GetPlayer(0) '
        'p.Position=Vector(320,280) p:AddCollectible(207,0,true) '
        'for y=250,310,10 do local e=Isaac.Spawn(9,0,0,Vector(260,y),'
        'Vector(3,0),nil):ToProjectile() e.Height=-20 e.FallingSpeed=0 '
        'e.FallingAccel=0 end return 1')
    g.reply(["sync %d" % (1 | 8 | 16 | 32 | 64 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def items_shots(g, t, frames, rng, item, variant, every=20, move=False):
    # the familiars that answer enemy shots: the item's familiar (`variant`) by a still
    # player in the room's centre (the shots' knockback must not push him out through the
    # door below the start position), and every `every` frames a ring of eight flat shots
    # closing in on it from 60 units (spawned between frames: an 'X' record, whose state the
    # next frame starts from). With variant None the rings close in on the player (whose
    # hits make Leprosy's orbitals); with move the player walks about (turned back near the
    # doors as walk does)
    g.lua('Isaac.ExecuteCommand("debug 3") local p = Isaac.GetPlayer(0) '
        'p.Position = Vector(320, 280) p:AddCollectible(%d, 0, true) return 1' % item)
    around = "{Isaac.GetPlayer(0)}" if variant is None \
        else "Isaac.FindByType(3, %d, -1, false, false)" % variant
    ring = ("for _, f in ipairs(%s) do "
        "for a = 0, 315, 45 do local d = Vector.FromAngle(a) "
        "local e = Isaac.Spawn(9, 0, 0, f.Position + d * 60, d * -4, nil):ToProjectile() "
        "e.Height = -20 e.FallingSpeed = 0 e.FallingAccel = 0 end end return 1" % around)
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 64 | 1024 | 2048)])
    held, left, n = 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F" and move:
            if left <= 0:
                held, left = rng.choice(MOVES), rng.randint(1, 30)
            left -= 1
            x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
            for (dx, dy), back in DOORS:
                if abs(x - dx) < 70 and abs(y - dy) < 70:
                    held, left = back, 10
        record_sync(g, t, kind, args, held)
        if kind == "F":
            n += 1
            if n % every == 0:
                lua_between_frames(g, t, args, held, ring)
        g.reply(["held %d" % held])


def items_gb_bug(g, t, frames, rng, rerolls=False):
    # GB Bug from the first record among gapers and attack flies the player never shoots
    # and a grid of pennies. Its contact statuses and pickup rerolls need an uncleared room
    # (the descriptor's flag, which spawning enemies into the start room does not reset),
    # hence Room:SetClear(false); the headless gapers' shots need sync bit 8. Its contact
    # set (a heap std::set the records do not carry) must be empty at the first record, so
    # the bug starts in a corner away from the player and the foes. With rerolls the grid
    # is denser and the player stands still, so the pennies stay for the reroll ticks (one
    # reroll in ten twins its pickup instead)
    g.lua('Isaac.ExecuteCommand("debug 3") Isaac.GetPlayer(0):AddCollectible(405, 0, true) '
        'for _, e in ipairs(Isaac.GetRoomEntities()) do '
        'if e.Type == 3 then e.Position = Vector(540, 200) end end return 1')
    xs, ys = (range(100, 541, 55), range(180, 381, 50)) if rerolls \
        else (range(120, 521, 80), (200, 280, 360))
    for x in xs:
        for y in ys:
            g.lua("Isaac.Spawn(5, 20, 1, Vector(%d, %d), Vector(0, 0), nil) return 1"
                % (x, y))
    for i in range(4):
        x, y = 160 + 100 * i, 180 + 160 * (i % 2)
        g.lua("Isaac.Spawn(%d, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % ((10, 18)[i % 2], x, y))
    g.lua("Game():GetRoom():SetClear(false) return 1")
    if not rerolls:
        walk(g, t, frames, rng, False, 2 | 8 | 32)
        return
    # the doors stay open (SetClear does not close them): the foes may shove the idle player
    # out, so it steps back from them as walk does
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048 | 2 | 8 | 32)])
    held, left, n = 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            left -= 1
            if left <= 0:
                held = 0
            x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
            for (dx, dy), back in DOORS:
                if abs(x - dx) < 70 and abs(y - dy) < 70:
                    held, left = back, 10
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_bum(g, t, frames, rng, item, pickup):
    # a bum (Bum Friend 144, Dark Bum 278, Key Bum 388) given from Lua among two rows of its
    # pickups (variant, subtype) while the player stands still in the middle: the bum fetches
    # them (Entity::Collide credits it) and comes back to pay out its rewards; bit 32 records
    # the familiar's updates
    g.lua('Isaac.ExecuteCommand("debug 3") Isaac.GetPlayer(0):AddCollectible(%d, 0, true) '
        'return 1' % item)
    for x in range(120, 521, 80):
        for y in (200, 360):
            g.lua("Isaac.Spawn(5, %d, %d, Vector(%d, %d), Vector(0, 0), nil) return 1"
                % (pickup[0], pickup[1], x, y))
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048 | 2 | 8 | 32)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def items_growth_hormones(g, t, frames, rng):
    items_walk(g, t, frames, rng, [70])


def items_slots_pickup(g, t, frames, item):
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'Isaac.Spawn(5,100,%d,Isaac.GetPlayer(0).Position,Vector(0,0),nil) return 1' % item)
    g.reply(["sync %d" % (1 | 16 | 32 | 1024 | 2048 | 4 | 2)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 1 if 40 <= n < 80 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_slots(g, t, frames, rng, item, given):
    if not given:
        items_slots_pickup(g, t, frames, item)
        return
    if given:
        g.lua("local p=Isaac.GetPlayer(0) p:AddCollectible(%d,0,true) "
            "p:%s return 1" % (item, "AddCard(6)" if item == 454 else "AddTrinket(2)"))
        g.lua("Isaac.GetPlayer(0).Position=Vector(160,160) return 1")
        variant, subtype = (300, 7) if item == 454 else (350, 13)
        g.lua("Isaac.Spawn(5,%d,%d,Isaac.GetPlayer(0).Position,Vector(0,0),nil) "
            "return 1" % (variant, subtype))
        if item == 538:
            grid_cells(g, [(3, 1, 8, 0, 7300, 0)])
    items_walk(g, t, frames, rng, [] if given else [item], pocket_use=given and item == 454)


def items_marbles_gulp(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") local p=Isaac.GetPlayer(0) '
        'p:AddCollectible(538,0,true) p:AddTrinket(2) p.Position=Vector(160,160) return 1')
    grid_cells(g, [(3, 1, 8, 0, 7300, 0)])
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def items_little_steven(g, t, frames, rng):
    g.lua("Isaac.Spawn(5, 100, 100, Isaac.GetPlayer(0).Position, Vector(0, 0), nil) "
        "return 1")
    g.reply(["sync %d" % (1 | 2 | 4 | 16 | 32 | 64 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def items_little_steven_given(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'Isaac.GetPlayer(0):AddCollectible(100, 0, true) '
        'local e = Isaac.Spawn(18, 0, 0, Vector(320, 180), Vector(0, 0), nil) '
        'e.MaxHitPoints = 300 e.HitPoints = 300 return 1')
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 64 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 64)
        g.reply(["held 64"])


def items_familiar_doors(g, t, frames, rng, item):
    seed = rng.getrandbits(32) or 1
    g.set_start_seed(seed)
    g.reply(["exec stage %d" % g.i32(g.game())])
    kind, args = g.sync()
    assert kind == "F", (kind, args)
    g.lua("Isaac.GetPlayer(0):AddCollectible(%d, 0, true) return 1" % item)
    doorway(g, t, frames, rng, bits=64)


def blue_fly_doors(g, t, frames, rng):
    seed = rng.getrandbits(32) or 1
    g.set_start_seed(seed)
    g.reply(["exec stage %d" % g.i32(g.game())])
    kind, args = g.sync()
    assert kind == "F", (kind, args)
    g.lua("local p = Isaac.GetPlayer(0) p:AddBlueFlies(3, p.Position, nil) return 1")
    doorway(g, t, frames, rng, bits=64)


def blue_fly_fight(g, t, frames, rng):
    boss_fight(g, t, frames, rng, [(67, 0, 0, 320, 200)], (67,), bits=2 | 8 | 64,
        hp=60, post="local p = Isaac.GetPlayer(0) p:AddBlueFlies(3, p.Position, nil)")


def items_familiar_floor(g, t, frames, rng, item):
    g.lua("Isaac.GetPlayer(0):AddCollectible(%d, 0, true) return 1" % item)
    floor_transition_direct(g, t, frames, rng, bits=64)


def eternal_heart_floor(g, t, frames, rng):
    # an eternal heart carried into the next floor: TriggerNewStage turns it into a filled
    # heart container behind ItemOverlay 0xd's 62 frames
    g.lua("Isaac.GetPlayer(0):AddEternalHearts(1) return 1")
    floor_transition_direct(g, t, frames, rng)


def items_familiar_bomb(g, t, frames, rng, items):
    # a bomb at the standing player among the familiars of `items`
    # (Entity_Familiar::TakeDamage)
    g.lua('Isaac.ExecuteCommand("debug 3") local p = Isaac.GetPlayer(0) '
        + "".join("p:AddCollectible(%d, 0, true) " % i for i in items)
        + 'Isaac.Spawn(4, 0, 0, p.Position, Vector(0, 0), nil) return 1')
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def items_synthoil(g, t, frames, rng):
    items_walk(g, t, frames, rng, [345])


def items_stat_given(g, t, frames, rng, item):
    boss_fight(g, t, frames, rng, [(67, 0, 0, 320, 200)], (67,), hp=60,
        post="Isaac.GetPlayer(0):AddCollectible(%d, 0, true) e.SubType = 0" % item)


def items_pickup_given(g, t, frames, rng, item):
    boss_fight(g, t, frames, rng, [(67, 0, 0, 320, 200)], (67,), bits=2 | 8 | 32,
        hp=60, post="Isaac.GetPlayer(0):AddCollectible(%d, 0, true) e.SubType = 0" % item)


def items_pentagram(g, t, frames, rng):
    items_walk(g, t, frames, rng, [51])


def items_pentagram_given(g, t, frames, rng):
    boss_fight(g, t, frames, rng, [(67, 0, 0, 320, 200)], (67,), hp=60,
        post="Isaac.GetPlayer(0):AddCollectible(51, 0, true) e.SubType = 0")


def items_speed_ball(g, t, frames, rng):
    items_walk(g, t, frames, rng, [143])


def items_speed_ball_given(g, t, frames, rng):
    boss_fight(g, t, frames, rng, [(67, 0, 0, 320, 200)], (67,), hp=60,
        post="Isaac.GetPlayer(0):AddCollectible(143, 0, true) e.SubType = 0")


def items_virus(g, t, frames, rng):
    items_walk(g, t, frames, rng, [13])


def items_lucky_foot(g, t, frames, rng):
    items_walk(g, t, frames, rng, [46])


def items_moms_eye(g, t, frames, rng):
    items_walk(g, t, frames, rng, [55])


def items_euthanasia(g, t, frames, rng):
    # Euthanasia (496) at 12 luck (DonateLuck): one tear in six a needle at three times the
    # damage, which kills the gaper it hits outright and bursts into ten tears
    g.lua("Isaac.GetPlayer(0):DonateLuck(12) return 1")
    items_walk(g, t, frames, rng, [496], bits=8, foe_types=(10, 10))


def items_backstabber(g, t, frames, rng):
    # BackStabber (506): a tear that hits a hopper or fly from behind (their velocities
    # agree) deals double damage and makes it bleed out (a tenth of its health and three
    # blood particles every 150 frames)
    items_walk(g, t, frames, rng, [506], bits=8, foe_types=(29, 13))


def items_gnawed_leaf(g, t, frames, rng):
    # Gnawed Leaf (210): 120 idle frames (the statue past 60 idle updates: Mass 1000, its
    # poof, the gapers' hits shielded) then 60 of walking and shooting (the statue ends)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddCollectible(210, 0, false) return 1")
    for i in range(3):
        spawn(g, 10, 0, 160 + 150 * i, 180 + 160 * (i % 2))
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048 | 4 | 2 | 8)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            if n % 180 < 120:
                held = 0
            elif n % 180 == 120 or n % 15 == 0:
                held = rng.choice(MOVES[1:]) | rng.choice([16, 32, 64, 128])
            x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
            for (dx, dy), back in DOORS:
                if held and abs(x - dx) < 70 and abs(y - dy) < 70:
                    held = (held & ~15) | back
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_host_hat(g, t, frames, rng):
    # Host Hat (375): the player's own blasts do nothing (a bomb every 150 frames), and one
    # projectile hit in five (Random(5) drawn on every hit) turns back as three of the
    # player's tears, among pooters
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("local p = Isaac.GetPlayer(0) p:AddCollectible(375, 0, false) p:AddBombs(10) "
        "return 1")
    for i in range(3):
        spawn(g, 14, 0, 160 + 150 * i, 180 + 160 * (i % 2))
    walk(g, t, frames, rng, True, 2 | 8 | 128, bomb=150)


def items_linger_bean(g, t, frames, rng):
    # Linger Bean (447): with a shoot key held throughout (its direction changing), a brown
    # cloud (1000.105) at the player every 450 held updates, hitting the maggots inside it
    # with the tear damage and drifting with the tears; slow maggots, since a hit's
    # animation would release the shooting
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddCollectible(447, 0, false) return 1")
    for i in range(3):
        spawn(g, 21, 0, 160 + 150 * i, 180 + 160 * (i % 2))
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048 | 4 | 2 | 8)])
    held, left, n = 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            if left <= 0:
                held = rng.choice(MOVES) | rng.choice([16, 32, 64, 128])
                left = rng.randint(1, 30)
            left -= 1
            x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
            for (dx, dy), back in DOORS:
                if abs(x - dx) < 70 and abs(y - dy) < 70:
                    held, left = (held & ~15) | back, 10
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_vampire(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 4") return 1')
    for i in range(24):
        x, y = 100 + (i % 10) * 48, 160 + (i // 10) * 120
        g.lua("Isaac.Spawn(13,0,0,Vector(%d,%d),Vector(0,0),nil) return 1" % (x, y))
    items_walk(g, t, frames, rng, [62])


def items_lucky_award(g, t, frames, rng):
    g.lua("local p=Isaac.GetPlayer(0) p:AddCollectible(46, 0, false) "
        "p.Position=Vector(100,140) return 1")
    walk(g, t, frames, rng, bits=32, award=True)


def items_restore(g, t, frames, rng):
    spawned = False

    def spawn_pedestal(game, cell):
        nonlocal spawned
        if not spawned:
            game.lua('local e=Isaac.Spawn(5,100,8,Vector(140,140),Vector(0,0),nil) '
                'e:GetSprite():SetOverlayFrame("Alternates",3) return 1')
            spawned = True

    walkthrough(g, t, frames, rng, spawn=spawn_pedestal, backtrack=True)


def slots_restore(g, t, frames, rng):
    # slots left in the start room and found again: Room::SaveState keeps a slot's paid-ins
    # (the restock machine's inserts too) and drops a broken one. A slot machine, a beggar
    # and a restock machine (6.10) stand in the walk's way, with coins to pay them
    spawned = False

    def spawn_slots(game, cell):
        nonlocal spawned
        if not spawned:
            game.lua("Isaac.GetPlayer(0):AddCoins(30) "
                "Isaac.Spawn(6, 1, 0, Vector(240, 260), Vector(0, 0), nil) "
                "Isaac.Spawn(6, 4, 0, Vector(400, 260), Vector(0, 0), nil) "
                "Isaac.Spawn(6, 10, 0, Vector(320, 200), Vector(0, 0), nil) return 1")
            spawned = True

    walkthrough(g, t, frames, rng, spawn=spawn_slots, backtrack=True)

# the familiars the sim drives: the shooting followers Brother Bobby (8, variant 1) and
# Sister Maggy (67, 7), Demon Baby (113, 2), Little Chubby (88, 3) and the orbiting Forever
# Alone (128, 0x1e)
FAMILIARS = [8, 67, 113, 88, 128]


def familiars(g, t, frames, rng):
    # picked up from pedestals as items_walk does, so EvaluateItems' check_familiar spawns
    # them; bit 64 brackets every familiar update. The stack (and the walk's anchor) goes
    # to the room's center: at the player's start, 60 units from the bottom door, knockback
    # and the pickup animations carried the player out of the room
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    items_walk(g, t, frames, rng, FAMILIARS, 64)


# the active items the slot port covers: the run starts with the D6 (Isaac's starting
# active item, collectible 105, in every recorded run), so picking the Bible (33) up swaps
# the slot and picking the D6 again swaps it back
ITEM_ACTIVE = [33, 105]


def items_active(g, t, frames, rng):
    items_walk(g, t, frames, rng, ITEM_ACTIVE)


def items_use(g, t, frames, rng):
    # The D6's use: the run starts with The D6 (105) fully charged in the slot. Two
    # pedestals spawned away from the player's start stay unpicked, so every item-button
    # press rerolls them (a press needs the bit to fall and rise again, hence the
    # one-frame hold): six uses empty the charge, the later presses do nothing
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for x, y in ((240, 300), (400, 300)):
        g.lua("Isaac.Spawn(5, 100, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (x, y))
    x0, y0 = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
    g.reply(["sync %d" % (1 | 16 | 32 | 64 | 1024 | 2048 | 4 | 2)])
    held, left, n = 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            if left <= 0:
                x, y = struct.unpack_from("<ff", typed(g.entities(), 1)[0][1], 0x660)
                # stay near the start position, away from the pedestals
                held = steer(x, y, x0, y0) if (x - x0) ** 2 + (y - y0) ** 2 > 2500 \
                    else rng.choice(MOVES)
                if rng.random() < 0.6:
                    held |= rng.choice([16, 32, 64, 128])
                for (dx, dy), back in DOORS:
                    if abs(x - dx) < 70 and abs(y - dy) < 70:
                        held, left = (held & ~15) | back, 6
                        break
                if left <= 0:
                    left = rng.randint(1, 10)
            left -= 1
            if n % 90 == 45:
                held |= 512   # a one-frame item-button press (the D6)
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_yum_heart(g, t, frames, rng):
    # Start wounded so the fully charged Yum Heart's healing is observable.
    g.lua("local p=Isaac.GetPlayer(0) p:AddCollectible(45, 4, true) "
        "p:AddHearts(-4) return 1")
    g.reply(["sync %d" % (1 | 16 | 32 | 64 | 1024 | 2048 | 4 | 2)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 512 if 45 <= n < 50 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_guppys_paw(g, t, frames, rng):
    # Convert all three red containers, then press again with none remaining.
    g.lua("Isaac.GetPlayer(0):AddCollectible(133, 0, true) return 1")
    g.reply(["sync %d" % (1 | 16 | 32 | 64 | 1024 | 2048 | 4 | 2)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 512 if n >= 45 and (n - 45) % 45 < 5 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_necronomicon(g, t, frames, rng):
    # The boss survives a use, making its 40 damage observable.
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'Isaac.GetPlayer(0):AddCollectible(35, 6, true) '
        'local e=Isaac.Spawn(67, 0, 0, Vector(320,200), Vector(0,0), nil) '
        'e.MaxHitPoints=100 e.HitPoints=100 return 1')
    g.reply(["sync %d" % (1 | 16 | 32 | 64 | 1024 | 2048 | 4 | 2)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 512 if 45 <= n < 50 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_mr_boom(g, t, frames, rng):
    # The bomb explodes in a populated room, with the player protected by debug 3.
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'Isaac.GetPlayer(0):AddCollectible(37, 2, true) '
        'Isaac.Spawn(67, 0, 0, Vector(320,200), Vector(0,0), nil) return 1')
    g.reply(["sync %d" % (1 | 16 | 32 | 64 | 1024 | 2048 | 4 | 2)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 512 if 45 <= n < 50 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def items_box_of_spiders(g, t, frames, rng):
    # Box of Spiders used once beside two gapers (debug 3): one to four blue spiders thrown
    # from the player's feet, then their hunt
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'Isaac.GetPlayer(0):AddCollectible(288, 4, true) '
        'Isaac.Spawn(10, 0, 0, Vector(200,200), Vector(0,0), nil) '
        'Isaac.Spawn(10, 0, 0, Vector(440,320), Vector(0,0), nil) return 1')
    g.reply(["sync %d" % (1 | 16 | 32 | 64 | 1024 | 2048 | 4 | 2)])
    held, n = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 512 if 45 <= n < 50 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def itemptr(name):
    # one tear-flag item's own trace (registered below as "items-<name>")
    def run(g, t, frames, rng):
        items_walk(g, t, frames, rng, ITEM_FLAGS[name])
    return run


def grid_cells(g, cells):
    # [(x, y, grid type, variant, seed, vardata)] in the 1x1 start room
    for cx, cy, typ, var, seed, vd in cells:
        g.lua("local r = Game():GetRoom(); local i = r:GetGridIndex(Vector(%d, %d)); "
            "r:SpawnGridEntity(i, %d, %d, %d, %d); return 1"
            % (40 + 40 * cx, 120 + 40 * cy, typ, var, seed, vd))


def altrock(g, t, frames, rng):
    # one alt rock (the basement backdrop's skeleton kind) next to a bomb in the start
    # room. Seed 6384 is picked so the destroy's rock RNG (RNG(seed, 0x23)) misses the
    # 1-in-50 sparkle and the 1-in-200 collectible and hits the 1-in-40 trinket roll; the
    # other branches' seeds: spiders (6003, 6009, 6012), the hearts burst (6007, 6014,
    # 6016), a trinket (6170). The bomb is spawned before the recording (its Init draws
    # stay outside the trace)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    cells = [(6, 3, 6, 0, 6384, 0)]
    grid_cells(g, cells)
    for cx, cy in ((6, 4),):
        g.lua("Isaac.Spawn(4, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (40 + 40 * cx, 120 + 40 * cy))
    walk(g, t, frames, rng, bits=2 | 4 | 8 | 32 | 128)


def altrock_fart(g, t, frames, rng, seed):
    # a caves mushroom (alt kind 2) next to a bomb, its seed picked so the destroy's burst
    # roll is the kind's fart: two boils 90 units above, out of the blast, are poisoned and
    # hit, and the walk sometimes stands within the fart's 100-unit hit on the player
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    grid_cells(g, [(6, 3, 6, 0, seed, 0)])
    for cx, cy in ((5, 1), (7, 1)):
        g.lua("Isaac.Spawn(30, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (40 + 40 * cx, 120 + 40 * cy))
    g.lua("Isaac.Spawn(4, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
        % (40 + 40 * 6, 120 + 40 * 4))
    walk(g, t, frames, rng, bits=2 | 4 | 8 | 32 | 128)


def items_bombs(g, t, frames, rng, item, every=40):
    # a bomb item's bombs (one every `every` frames) among gapers and flies: the blast's
    # status effects and the item's room-wide ones reach them
    g.lua('Isaac.ExecuteCommand("debug 3") local p = Isaac.GetPlayer(0) '
        'p:AddCollectible(%d, 0, true) p:AddBombs(30) return 1' % item)
    for cx, cy, typ in ((3, 2, 10), (9, 2, 10), (6, 5, 13), (3, 5, 13)):
        g.lua("Isaac.Spawn(%d, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, 40 + 40 * cx, 120 + 40 * cy))
    walk(g, t, frames, rng, True, 2 | 8 | 128, bomb=every)


def black_poop(g, t, frames, rng):
    # a black poop (variant 5) under a bomb among gapers: its destroy hits every vulnerable
    # enemy of the room for 10 and confuses it
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    grid_cells(g, [(6, 3, 14, 5, 6500, 0)])
    for cx, cy in ((3, 2), (9, 2), (3, 5)):
        g.lua("Isaac.Spawn(10, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (40 + 40 * cx, 120 + 40 * cy))
    g.lua("Isaac.Spawn(4, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
        % (40 + 40 * 6, 120 + 40 * 4))
    walk(g, t, frames, rng, bits=2 | 4 | 8 | 32 | 128)


def items_crush(g, t, frames, rng, item):
    # rocks around the start room's centre for a player who breaks them by walking into
    # them (Leo, Thunder Thighs); the rock below the top row has a pit behind it, which the
    # crush bridges when it is walked into from below
    g.lua('Isaac.ExecuteCommand("debug 3") '
        'Isaac.GetPlayer(0):AddCollectible(%d, 0, true) return 1' % item)
    cells = [(5, 3, 2, 0, 6200, 0), (7, 2, 2, 0, 6201, 0), (7, 1, 7, 0, 6202, 0),
        (9, 3, 2, 0, 6203, 0), (5, 5, 2, 0, 6204, 0), (9, 5, 2, 0, 6205, 0),
        (3, 4, 2, 0, 6206, 0), (11, 4, 2, 0, 6207, 0), (7, 6, 2, 0, 6208, 0)]
    grid_cells(g, cells)
    walk(g, t, frames, rng, bits=2 | 8 | 128)


def items_hurt(g, t, frames, rng, ids, trinkets=(), hearts=0, soul=0, bits=2 | 8 | 128):
    # the on-hit items held among gapers, a fly and a pooter, without shooting so the hits
    # keep coming ("debug 3" keeps them at no heart: each still runs TakeDamage's item
    # branches); soul hearts are added and red hearts taken first (Scapular's last-heart
    # save, the heart-threshold items)
    g.lua('Isaac.ExecuteCommand("debug 3") local p = Isaac.GetPlayer(0) %s %s %s %s return 1'
        % (" ".join("p:AddCollectible(%d, 0, true)" % i for i in ids),
            " ".join("p:AddTrinket(%d)" % i for i in trinkets),
            "p:AddSoulHearts(%d)" % soul if soul else "",
            "p:AddHearts(%d)" % -hearts if hearts else ""))
    for cx, cy, typ in ((3, 2, 10), (9, 2, 10), (6, 5, 13), (3, 5, 14)):
        g.lua("Isaac.Spawn(%d, 0, 0, Vector(%d, %d), Vector(0, 0), nil) return 1"
            % (typ, 40 + 40 * cx, 120 + 40 * cy))
    walk(g, t, frames, rng, False, bits)


def trinket_walnut_bombs(g, t, frames, rng):
    # Walnut (trinket 108) held while the player drops a bomb every 40 frames at its feet
    # ("debug 3" keeps the run alive, and TakeDamage still runs on each blast)
    g.lua('Isaac.ExecuteCommand("debug 3") local p = Isaac.GetPlayer(0) p:AddTrinket(108) '
        'p:AddBombs(30) return 1')
    walk(g, t, frames, rng, bits=2 | 8 | 32 | 128, bomb=40)


def grids(g, t, frames, rng):
    # the grid entities a player's bombs destroy in the start room: the poop variants that
    # need no other slice (red, golden, rainbow, black), webs, pits, a TNT block and a lock
    # with keys in hand (the spikes are left out: their player damage hits an off-by-one
    # in the player-damage slice's i-frames)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddKeys(3) return 1")
    g.lua("Isaac.GetPlayer(0):AddBombs(30) return 1")
    cells = [(2 + k, 2, 14, v, 5000 + k, 0) for k, v in enumerate((0, 1, 3, 4, 5))]
    cells += [(3, 3, 10, 0, 5100, 0), (4, 3, 10, 0, 5101, 0),
        (7, 3, 7, 0, 5104, 0), (8, 3, 7, 0, 5105, 0),
        (9, 3, 12, 0, 5106, 0), (10, 3, 11, 0, 5107, 0)]
    grid_cells(g, cells)
    walk(g, t, frames, rng, bits=2 | 8 | 128, bomb=40)


def grids_trinket(g, t, frames, rng, trinket):
    # the grids scenario holding a trinket that answers the poops (Petrified Poop: half of
    # them drop something)
    g.lua("Isaac.GetPlayer(0):AddTrinket(%d) return 1" % trinket)
    grids(g, t, frames, rng)


def trinket_meconium_poops(g, t, frames, rng):
    # Meconium (trinket 91): a black poop the player's bombs destroy drops a black heart on
    # its RNG's Random(20) == 0 (RNG(seed, 1): seeds 5221, 5237 and 5261 hit, 5200-5202 miss)
    g.lua('Isaac.ExecuteCommand("debug 3") local p = Isaac.GetPlayer(0) p:AddTrinket(91) '
        'p:AddBombs(30) return 1')
    seeds = (5221, 5200, 5237, 5201, 5261, 5202)
    cells = ((2, 2), (4, 2), (8, 2), (10, 2), (2, 5), (10, 5))
    grid_cells(g, [(x, y, 14, 5, s, 0) for (x, y), s in zip(cells, seeds)])
    walk(g, t, frames, rng, bits=2 | 8 | 128, bomb=40)


def shootpoopgrid(g, t, frames, rng, typ=14, variant=0):
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    grid_cells(g, [(9, 4, typ, variant, 7200, 0)])
    g.reply(["sync %d" % (1 | 2 | 4 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 32)
        g.reply(["held 32"])


def plates(g, t, frames, rng):
    # reward plates (variant 1) whose InitSeeds are picked so the reward's own RNG (shift
    # 0x23 from the InitSeed) rolls each payout kind: pickups, poop, and the monster burst
    # (seed 8000: Random(3)=1, table row A index 3 = Horf), plus two silver plates; the
    # monster plate shuts the room's doors when it spawns
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    cells = [(2, 2, 20, 1, 8000, 0), (4, 2, 20, 1, 8003, 0), (6, 2, 20, 1, 8007, 0),
        (8, 2, 20, 1, 8017, 0), (10, 2, 20, 1, 8019, 0), (5, 4, 20, 1, 8021, 0),
        (7, 4, 20, 1, 8031, 0), (9, 4, 20, 1, 8706, 0),
        (3, 4, 20, 0, 8100, 0), (11, 4, 20, 0, 8101, 0)]
    grid_cells(g, cells)
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def plates2(g, t, frames, rng):
    # the player steered over a monster reward plate (seed 8000: three Horfs), a pickup
    # reward plate and a silver plate with its shots held: the monster plate shuts the
    # doors and un-clears the room, and killing the Horfs clears it again, so the plate
    # pays out on Room::GetFrameCount == 4 too
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    grid_cells(g, [(2, 2, 20, 1, 8706, 0), (6, 4, 20, 1, 8000, 0),
        (11, 6, 20, 0, 8100, 0)])
    targets = [(120, 200), (280, 280), (480, 360)]
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    held, n, k = 0, 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            if n % 60 == 0 and k + 1 < len(targets):
                k += 1
            x, y = player_xy(g)
            m = steer(x, y, targets[k][0], targets[k][1])
            held = m | (m << 4)
            for (dx, dy), back in DOORS:
                if abs(x - dx) < 70 and abs(y - dy) < 70:
                    held = back
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def fireplaces(g, t, frames, rng):
    # an eternal fireplace (variant 1) shooting fire projectiles at the player and dropping
    # embers, four plain fireplaces shot apart for the hurt/drop rolls (and their Init's
    # 1-in-40 eternal roll), and a corn poop whose Eternal Fly morphs into an attack fly
    # when the poop breaks
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    grid_cells(g, [(5, 4, 13, 1, 7500, 0),
        (8, 2, 13, 0, 7501, 0), (10, 2, 13, 0, 7502, 0),
        (8, 6, 13, 0, 7503, 0), (10, 6, 13, 0, 7504, 0),
        (11, 4, 14, 2, 7505, 0)])
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def fireplaces2(g, t, frames, rng):
    # a corn poop and three fireplaces in a line east of the player, shot apart with a
    # held fire button: the corn poop's Eternal Fly morphs into an attack fly when the poop
    # breaks, and the fireplaces climb to state 4 through their hurt rolls and drop a
    # penny or a nickel; an eternal fire west of the player shoots at it
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    grid_cells(g, [(8, 4, 14, 2, 7602, 0), (10, 4, 13, 0, 7600, 0),
        (11, 4, 13, 0, 7601, 0), (12, 4, 13, 0, 7603, 0), (5, 4, 13, 1, 7604, 0)])
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 32)
        g.reply(["held 32"])


def sacrifice(g, t, frames, rng):
    # the sacrifice room's spike payouts: the start room retyped to ROOM_SACRIFICE (Room
    # +0x10) with one spike cell under the player. The first hit lands before the first
    # recorded frame (its payout is imported), then every hit of the player's 120-frame
    # DamageCooldown advances GridEntity::VarData and runs the next reward; the trace stops
    # at the 8th hit (the 9th spawns Uriel, whose AI is the bosses slice's)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.write(g.room() + 0x10, struct.pack("<i", 0xd))
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    grid_cells(g, [(7, 4, 8, 0, 7300, 0)])
    idx = 7 + 4 * 15
    g.reply(["sync %d" % (1 | 16 | 32 | 128 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        done = False
        if kind == "F":
            cell = g.ptr(g.room() + 0x30 + 8 * idx)
            done = bool(cell) and g.i32(cell + 0x1c) >= 8
        g.reply(["held 0"])
        if done:
            break


def spikescontact(g, t, frames, rng):
    # the player standing still on a spike cell with a gaper walking into it: the contact
    # damage and the spikes' damage take turns on the player's DamageCooldown
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    grid_cells(g, [(7, 4, 8, 0, 7300, 0)])
    spawn(g, 10, 0, 360, 280)
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def spikescontact2(g, t, frames, rng):
    # the same spike cell and gaper with the player walking and shooting: the contact and
    # spike damage now land at different phases of the DamageCooldown
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    grid_cells(g, [(7, 4, 8, 0, 7300, 0), (6, 4, 8, 0, 7301, 0), (8, 4, 8, 0, 7302, 0)])
    spawn(g, 10, 0, 360, 280)
    spawn(g, 16, 0, 280, 240)
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def shootprojgrid(g, t, frames, rng):
    # horfs shooting across a row of rocks: their projectiles (grid collision class
    # BULLET) hit the rocks, splash and are removed
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(400, 280) return 1")
    rocks(g, [((4, 2), 2), ((5, 2), 2), ((6, 2), 2), ((4, 6), 2), ((5, 6), 2),
        ((7, 4), 2), ((9, 2), 2), ((9, 6), 2)])
    spawn(g, 12, 0, 160, 280)
    spawn(g, 12, 0, 200, 380)
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def spikesgrid(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    grid_cells(g, [(7, 4, 8, 0, 7300, 0)])
    g.reply(["sync %d" % (1 | 16 | 1024 | 2048)])
    n = 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
        record_sync(g, t, kind, args, 0)
        g.reply(["held 0"])


def shootgrid(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    cells = [(9, 4, 14, 0, 7100, 0)]
    cells += [(3 + k * 2, 2, 14, v, 7101 + k, 0)
        for k, v in enumerate((1, 2, 3, 4, 5))]
    cells.append((9, 6, 12, 0, 7110, 0))
    grid_cells(g, cells)
    walk(g, t, frames, rng, True, 2 | 8 | 32)


def rocksgrid(g, t, frames, rng):
    # rocks of every kind (arranged in 2x2 clusters for the big frames) and player bombs
    # every 40 frames, so the blast's grid pass destroys them
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddBombs(30) return 1")
    cells = [(3, 2, 2, 0, 6000, 0), (4, 2, 2, 0, 6001, 0),
        (3, 3, 2, 0, 6002, 0), (4, 3, 2, 0, 6003, 0),
        (6, 2, 4, 0, 6004, 0), (7, 2, 3, 0, 6005, 0),
        (9, 2, 5, 0, 6006, 0), (10, 2, 22, 0, 6007, 0),
        (9, 5, 2, 0, 6008, 0), (10, 5, 2, 0, 6009, 0)]
    grid_cells(g, cells)
    walk(g, t, frames, rng, True, 2 | 8 | 128, bomb=40)


def tintedrocks(g, t, frames, rng):
    # tinted (4) and super special (22) rocks around the room and player bombs every 40
    # frames: GridEntity_Rock::Destroy's pickup burst, its short path and the long one
    # (the drop direction, the trinkets' extra drops, the pickups, whose updates bit 32
    # records)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0):AddBombs(30) return 1")
    cells = [(2, 2, 4, 0, 6100, 0), (4, 2, 22, 0, 6101, 0), (8, 2, 4, 0, 6102, 0),
        (10, 2, 22, 0, 6103, 0), (2, 5, 4, 0, 6104, 0), (4, 5, 4, 0, 6105, 0),
        (8, 5, 22, 0, 6106, 0), (10, 5, 4, 0, 6107, 0)]
    grid_cells(g, cells)
    walk(g, t, frames, rng, True, 2 | 8 | 32 | 128, bomb=40)


def npc_fireplaces(g, t, frames, rng):
    # the fireplace NPCs (33) in a 7x4 grid (80 units apart, so no two touch), all spawned
    # before the recording starts with 2 HP: one burned damage entry (1-3 HP, Random(3))
    # extinguishes each, so the extinguish path of the 0/1 variants runs (Dissapear and the
    # DropSeed pickup roll) as the player walks the middle line shooting up on the way east
    # and down on the way west. The red (1) and purple (3) ones shoot fire projectiles at
    # the player, and every lit one puffs embers (the 2/3 extinguish needs fire damage and
    # is not reached here)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua("Isaac.GetPlayer(0).Position = Vector(320, 280) return 1")
    k = 0
    for y in (160, 240, 320, 400):
        for x in range(80, 640, 80):
            g.lua("local e = Isaac.Spawn(33, %d, %d, Vector(%d, %d), Vector(0, 0), nil) "
                "e.HitPoints = 2 return 1" % (k % 4, (k + 1) % 3, x, y))
            k += 1
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    held, n, right = 0, 0, 1
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            x, y = player_xy(g)
            if x > 540:
                right = 0
            elif x < 90:
                right = 1
            # walk the middle line and shoot at the rows above (east) or below (west)
            held = (2 if right else 1) | (64 if right else 128)
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def bonys(g, t, frames, rng):
    # Bony (226 variants 0 and 1) and Bony2 (227): the walk, the Shoot-event bone, the
    # drowned bony's death (the Bony2 morph and the attack-fly burst), the wandering bony
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, (typ, var) in enumerate([(226, 0), (226, 1), (227, 0), (226, 0), (226, 1),
            (227, 0)]):
        spawn(g, typ, var, 100 + 80 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8)


def darkfire(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for x, y in ((220, 220), (320, 300), (420, 380)):
        g.lua("Isaac.Spawn(1000, 66, 0, Vector(%d, %d), Vector(0, 0), nil) return 1" % (x, y))
    walk(g, t, frames, rng, True, 2 | 8 | 16)


def crispies(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i in range(5):
        spawn(g, 226, 2, 100 + 80 * i, 180 if i % 2 else 380)
    walk(g, t, frames, rng, True, 2 | 8 | 16)


def effectflies(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    for i in range(12):
        spawn(g, 1000, 33, 120 + 40 * (i % 6), 200 + 120 * (i // 6))
    walk(g, t, frames, rng, True, 2 | 8 | 16)


def parentflies(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    g.lua('local p=Isaac.Spawn(33, 0, 0, Vector(320, 300), Vector(0, 0), nil) '
        'for i=1,8 do local e=Isaac.Spawn(1000, 33, 0, '
        'Vector(280+i*10, 320), Vector(0, 0), p); e.Parent=p end return 1')
    walk(g, t, frames, rng, True, 2 | 8 | 16)


def wallcreeps(g, t, frames, rng):
    # wall creeps (240) and wall huggers (242): the wall snap and the 1.8 SizeMulti that
    # makes their collisions capsules, the slide along the wall, the creep's frame
    # 10/13/16 spit and the hugger's frame-10 one
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, (typ, x, y) in enumerate([(240, 100, 100), (240, 400, 120), (240, 200, 400),
            (242, 500, 250), (242, 120, 300)]):
        spawn(g, typ, 0, x, y)
    walk(g, t, frames, rng, True, 2 | 8)


def embryos(g, t, frames, rng):
    # Embryos (77): the wander/flee, "Walk Sad", the landing slowdown
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, (x, y) in enumerate([(140, 200), (300, 180), (420, 300), (200, 340)]):
        spawn(g, 77, 0, x, y)
    walk(g, t, frames, rng, True, 2 | 8)


def dukies(g, t, frames, rng):
    # Dukies (288): the drift, the cough's attack-fly spawns (a second one on Random(3))
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for i, (x, y) in enumerate([(150, 200), (300, 170), (420, 320), (250, 380)]):
        spawn(g, 288, 0, x, y)
    walk(g, t, frames, rng, True, 2 | 8)


def oneteeth(g, t, frames, rng):
    # one teeth (232/234): the walk to the player, the random V1 turns and the dash along
    # V2 when the player is in its 80..160 range on a diagonal
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for x, y in [(150, 210), (320, 170), (420, 330), (240, 380)]:
        spawn(g, 234, 0, x, y)
    walk(g, t, frames, rng, True, 2 | 8)


def mushrooms(g, t, frames, rng):
    # mushrooms (300): blocking (the quarter damage), the Reveal shots (modes 6 and 7),
    # the hide/revealed cycle
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for x, y in [(150, 200), (320, 180), (430, 320), (230, 370)]:
        spawn(g, 300, 0, x, y)
    walk(g, t, frames, rng, True, 2 | 8)


# Entity_NPC::MakeChampion's colour roll (its RNG(seed, 0x21)): the colour is the RNG's first
# float and one table index; from stage 5 a roll under 0.01 is colour 6 and one under 0.05
# one of 8, 9 and 11 (the later checks pass on the recorder's floors)
def champ_color(seed, stage=1):
    x = seed & 0xffffffff

    def step():
        nonlocal x
        x ^= x >> 5
        x = ((x << 3) & 0xffffffff) ^ x
        x ^= x >> 21
        x &= 0xffffffff
        return x

    def f32(v):
        return struct.unpack("<f", struct.pack("<f", v))[0]

    r = f32(f32(step()) * f32(2.3283062e-10))
    if 5 <= stage and r < 0.01:
        return 6
    if 5 <= stage and r < 0.05:
        return (8, 9, 11)[step() % 3]
    if r < 0.15:
        return (3, 4, 12)[step() % 3]
    if 0.3 <= r:
        return (0, 1, 2, 5, 7, 10, 13)[step() % 7]
    return 14 + step() % 6


CHAMP_SEEDS = {}
CHAMP_SEEDS5 = {}
for _k in range(1, 8000):
    _s = (_k * 2654435761) & 0xffffffff
    CHAMP_SEEDS.setdefault(champ_color(_s), _s)
    CHAMP_SEEDS5.setdefault(champ_color(_s, 5), _s)


def champ(g, dtype, colour, x, y, variant=0, stage=1):
    # an enemy spawned and made a champion of that colour through the Lua API (the seed is
    # the lowest whose RNG(seed, 0x21) roll gives the colour on that stage); the colour is
    # read back so a wrong seed fails here and not as a trace difference
    seeds = CHAMP_SEEDS5 if 5 <= stage else CHAMP_SEEDS
    col = g.lua("local e = Isaac.Spawn(%d, %d, 0, Vector(%d, %d), Vector(0, 0), nil) "
        "local n = e:ToNPC() n:MakeChampion(%d) return n:GetChampionColorIdx()"
        % (dtype, variant, x, y, seeds[colour]))
    assert int(col) == colour, (dtype, colour, col)


def champions_eternal(g, t, frames, rng):
    # a colour-17 champion's first update spawns its Eternal Fly companion
    # (Entity_NPC::Update), which the shots then meet
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    champ(g, 10, 17, 320, 200)
    walk(g, t, frames, rng, True, 2 | 8)


def champions_invincible(g, t, frames, rng):
    # a colour-6 champion (stage 5 on) is invincible from its first update while another
    # enemy that shuts the doors lives
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    champ(g, 10, 6, 320, 200, stage=5)
    spawn(g, 10, 0, 160, 360)
    walk(g, t, frames, rng, True, 2 | 8)


def champions_ab(g, t, frames, rng):
    # gaper champions of the colours that only change their stats (0, 1, 7), the blood
    # splatter (2) and the shot along the velocity (10): no shooting, so the deaths and
    # their drops stay out of the trace
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for (colour, x, y) in ((0, 160, 200), (1, 320, 200), (7, 160, 380), (2, 320, 380)):
        champ(g, 10, colour, x, y)
    walk(g, t, frames, rng, False, 2 | 8)


def champions_fade(g, t, frames, rng):
    # the fading cycle: a Frowning Gaper (252) fades whether it is a champion or not, and
    # the colour-16 and colour-15 champions pulse (16 pushes the tears around it)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    spawn(g, 252, 0, 160, 200)
    champ(g, 10, 15, 320, 200)
    champ(g, 10, 16, 240, 380)
    walk(g, t, frames, rng, True, 2 | 8)


def champ_at(g, colour, dx, dy, dtype=13):
    # a champion spawned relative to the player (MakeChampion's seed is the colour's own,
    # read back so a wrong seed fails here and not as a trace difference)
    col = g.lua("local p = Isaac.GetPlayer(0) "
        "local e = Isaac.Spawn(%d, 0, 0, p.Position + Vector(%d, %d), Vector(0, 0), nil) "
        "local n = e:ToNPC() n:MakeChampion(%d) return n:GetChampionColorIdx()"
        % (dtype, dx, dy, CHAMP_SEEDS[colour]))
    assert int(col) == colour, (dtype, colour, col)


def blue_fly_champion(g, t, frames, rng):
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    champ_at(g, 4, 0, -80)
    shoot_nearest(g, t, frames)


def champions_die(g, t, frames, rng):
    # Entity_NPC::deathspawn_champion for every colour a stage 1-2 floor rolls: flies (their
    # doubled 3 HP dies to two tears) so all the deathspawns fit in one trace. Colour 5 must
    # die young (under 31 frames) and near the player, so it is spawned last, on top of him,
    # and killed first: its key drop instead of the bomb. Colour 13 is the far one the shots
    # fire over. Colour 12's regen revives it, so it never reaches the deathspawn, and
    # colour 10 drops nothing. Colour 12 is not here: its regen revives it, so it never
    # reaches the deathspawn (verifying that revive needs a sprite-file compare the test's
    # anim index mapping cannot express when the game reloads another anm2). The player aims
    # at the nearest enemy every frame.
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for colour, dx, dy in ((13, 230, 60), (0, -60, 40), (1, 60, -40), (2, -40, -60),
            (3, 80, 40), (7, -80, 0), (10, 0, -80), (14, 100, 0),
            (15, -100, -40), (16, 40, 100), (5, 16, 0)):
        champ_at(g, colour, dx, dy)
    shoot_nearest(g, t, frames)


def shoot_nearest(g, t, frames):
    # the player stands and shoots at the nearest active enemy every frame
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = int(g.lua('local p=Isaac.GetPlayer(0) local b,d=1e9,0 '
                'for _,e in ipairs(Isaac.GetRoomEntities()) do '
                'if e:IsActiveEnemy(false) then local dx,dy=e.Position.X-p.Position.X,'
                'e.Position.Y-p.Position.Y local q=dx*dx+dy*dy if q<b then b=q '
                'd=(dx>6 and 32 or dx<-6 and 16 or 0)+(dy>6 and 128 or dy<-6 and 64 or 0) '
                'end end end return d'))
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


def champions_pills(g, t, frames, rng):
    # the pill champions (colours 18 and 19, flies): a dying one drops, on a Random(5) of 0,
    # the pill whose colour shows effect 0x21 / 0x20 (ItemPool::ForceAddPillEffect gives it
    # a colour from the pill RNG while none shows it)
    g.lua('Isaac.ExecuteCommand("debug 3") return 1')
    rocks(g, ROCK_CELLS)
    for colour, dx, dy in ((18, 60, -40), (19, -60, 40), (18, 100, 0), (19, -100, -40),
            (18, 40, 100), (19, 0, -80), (18, -80, 0), (19, 80, 40), (18, -40, -60),
            (19, 60, 60)):
        champ_at(g, colour, dx, dy)
    shoot_nearest(g, t, frames)


SCENARIOS = {"altrock": (altrock, ["--set-stage=1", "--set-stage-type=0"]),
    "altrock-fart": (lambda g, t, f, r: altrock_fart(g, t, f, r, 6408),
        ["--set-stage=3", "--set-stage-type=0"]),
    "altrock-fart-b": (lambda g, t, f, r: altrock_fart(g, t, f, r, 6411),
        ["--set-stage=3", "--set-stage-type=0"]),
    "black-poop": (black_poop, ["--set-stage=1", "--set-stage-type=0"]),
    "items-mega-bombs": (lambda g, t, f, r: items_bombs(g, t, f, r, 106),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Fast Bombs (517): no bomb cooldown, so a press every 6 frames drops a bomb each time
    "items-fast-bombs": (lambda g, t, f, r: items_bombs(g, t, f, r, 517, every=6),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-butt-bombs": (lambda g, t, f, r: items_bombs(g, t, f, r, 209),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-bobs-curse": (lambda g, t, f, r: items_bombs(g, t, f, r, 140),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hot-bombs": (lambda g, t, f, r: items_bombs(g, t, f, r, 256),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-bomber-boy": (lambda g, t, f, r: items_bombs(g, t, f, r, 353),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Sad Bombs (220): each blast fires a ring of ten of the player's tears; Bobby-Bomb (125):
    # the player's bombs home on the enemies
    "items-sad-bombs": (lambda g, t, f, r: items_bombs(g, t, f, r, 220),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-bobby-bomb": (lambda g, t, f, r: items_bombs(g, t, f, r, 125),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-glitter-bombs": (lambda g, t, f, r: items_bombs(g, t, f, r, 432),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Sticky Bombs (367): the bomb holds on to the first enemy it touches, whose death then
    # bursts into blue spiders
    "items-sticky-bombs": (lambda g, t, f, r: items_bombs(g, t, f, r, 367),
        ["--set-stage=1", "--set-stage-type=0"]),
    "black-hearts": (black_hearts, ["--set-stage=1", "--set-stage-type=0"]),
    "items-wafer": (items_wafer, ["--set-stage=1", "--set-stage-type=0"]),
    "items-wafer-damage": (items_wafer_damage, ["--set-stage=7", "--set-stage-type=0"]),
    "items-squeezy": (lambda g, t, f, r: items_walk(g, t, f, r, [196]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-squeezy-given": (lambda g, t, f, r: items_pickup_given(g, t, f, r, 196),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-crack-jacks": (lambda g, t, f, r: items_walk(g, t, f, r, [354]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-crack-jacks-given": (lambda g, t, f, r: items_pickup_given(g, t, f, r, 354),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-match-book": (lambda g, t, f, r: items_walk(g, t, f, r, [344]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-match-book-given": (lambda g, t, f, r: items_pickup_given(g, t, f, r, 344),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-magic-8-ball": (lambda g, t, f, r: items_walk(g, t, f, r, [194]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-magic-8-ball-given": (lambda g, t, f, r: items_pickup_given(g, t, f, r, 194),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-pageant-boy": (lambda g, t, f, r: items_walk(g, t, f, r, [141]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-pageant-boy-given": (lambda g, t, f, r: items_pickup_given(g, t, f, r, 141),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-latch-key": (lambda g, t, f, r: items_walk(g, t, f, r, [343]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-latch-key-given": (lambda g, t, f, r: items_pickup_given(g, t, f, r, 343),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-mr-dolly": (lambda g, t, f, r: items_walk(g, t, f, r, [370]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-mr-dolly-given": (lambda g, t, f, r: items_pickup_given(g, t, f, r, 370),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-placenta": (lambda g, t, f, r: items_walk(g, t, f, r, [218]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-placenta-given": (items_placenta_heal,
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-health-baseline": (lambda g, t, f, r: items_health_damage(g, t, f, r, 0),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-gods-flesh": (lambda g, t, f, r: items_walk(g, t, f, r, [398]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-gods-flesh-given": (items_gods_flesh_given,
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-scatter": (lambda g, t, f, r: items_walk(g, t, f, r, [366]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-scatter-given": (items_scatter_given, ["--set-stage=1", "--set-stage-type=0"]),
    "items-placenta-heal": (items_placenta_heal,
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-marrow": (lambda g, t, f, r: items_walk(g, t, f, r, [541]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-marrow-given": (lambda g, t, f, r: items_health_damage(g, t, f, r, 541),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-blood-clot": (lambda g, t, f, r: items_walk(g, t, f, r, [254]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-blood-clot-given": (lambda g, t, f, r: items_stat_given(g, t, f, r, 254),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-adrenaline": (lambda g, t, f, r: items_walk(g, t, f, r, [493]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-adrenaline-damage": (lambda g, t, f, r: items_health_damage(g, t, f, r, 493),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-infestation": (lambda g, t, f, r: items_walk(g, t, f, r, [148]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-infestation-damage": (lambda g, t, f, r: items_health_damage(g, t, f, r, 148),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-martyr": (lambda g, t, f, r: items_walk(g, t, f, r, [7]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-pact": (lambda g, t, f, r: items_walk(g, t, f, r, [80]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-chemical-peel": (lambda g, t, f, r: items_walk(g, t, f, r, [154]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-tough-love": (lambda g, t, f, r: items_walk(g, t, f, r, [150]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-soy-milk": (lambda g, t, f, r: items_walk(g, t, f, r, [330]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-dead-onion": (lambda g, t, f, r: items_walk(g, t, f, r, [336]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-sagittarius": (lambda g, t, f, r: items_walk(g, t, f, r, [306]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-pupula": (lambda g, t, f, r: items_walk(g, t, f, r, [379]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-deaths-touch": (lambda g, t, f, r: items_walk(g, t, f, r, [237]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-apple": (lambda g, t, f, r: items_walk(g, t, f, r, [443]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-pinky-eye": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 30),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-push-pin": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 31),
        ["--set-stage=1", "--set-stage-type=0"]),
    # the worm trinkets' tear paths: Pulse Worm (9) pulses the size, Wiggle Worm (10) sways,
    # Ring Worm (11) and Ouroboros Worm (96, spectral, more range) spiral, Flat Worm (12)
    # flattens (SizeMulti (1, 1.5)), Hook Worm (26, more range) turns in squares; Blister (77)
    # knocks back
    "trinket-pulse-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 9),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-wiggle-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 10),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-ring-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 11),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-flat-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 12),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-hook-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 26),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-blister": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 77),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-ouroboros-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 96),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Wiggle Worm with Technology (68): the beam's samples sway (HomingLaser::ApplyWiggle)
    "trinket-wiggle-worm-technology": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 10,
        ids=[68], bits=256), ["--set-stage=1", "--set-stage-type=0"]),
    # the stat trinkets, each with Mom's Box (439) to pick up as the active item (doubling
    # them): Whip Worm (27), Curved Horn (35), Goat Hoof (37), Cancer (39), Tape Worm (65),
    # Lazy Worm (66), Black Feather (80, with Abaddon (230) for its evil items), Cracked Crown
    # (92, with Magic Mushroom (12) and Speed Ball (143) to lift the stats past its thresholds)
    "trinket-whip-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 27, ids=[439]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-curved-horn": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 35,
        ids=[439]), ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-goat-hoof": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 37, ids=[439]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-cancer": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 39, ids=[439]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-tape-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 65, ids=[439]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-lazy-worm": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 66, ids=[439]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-black-feather": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 80,
        ids=[230, 439]), ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-cracked-crown": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 92,
        ids=[12, 143, 439]), ["--set-stage=1", "--set-stage-type=0"]),
    # the revive items held (no death: "debug 3"): Broken Ankh (28) with Ankh (161),
    # Guppy's Collar (212), Judas' Shadow (311) and Lazarus' Rags (332)
    "items-revives": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 28,
        ids=[161, 212, 311, 332]), ["--set-stage=1", "--set-stage-type=0"]),
    "items-contacts-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [110], foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-iron-bar-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [201], foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-perfume-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [228], foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-abaddon-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [230], foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-pisces-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [309], foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-nails-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [359], foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-fire-mind-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [257], foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-dark-matter-walls": (lambda g, t, f, r: items_walk(g, t, f, r, [259],
        foes=False), ["--set-stage=1", "--set-stage-type=0"]),
    "items-mascara": (lambda g, t, f, r: items_walk(g, t, f, r, [310]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-mascara-given": (lambda g, t, f, r: items_stat_given(g, t, f, r, 310),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-steven": (lambda g, t, f, r: items_walk(g, t, f, r, [50]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-steven-given": (lambda g, t, f, r: items_stat_given(g, t, f, r, 50),
        ["--set-stage=1", "--set-stage-type=0"]),
    # the shooting familiars' tears (Entity_Familiar::fire_projectiles)
    "items-abel": (lambda g, t, f, r: items_walk(g, t, f, r, [188]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-ghost-baby": (lambda g, t, f, r: items_walk(g, t, f, r, [163]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-harlequin-baby": (lambda g, t, f, r: items_walk(g, t, f, r, [167]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-rainbow-baby": (lambda g, t, f, r: items_walk(g, t, f, r, [174]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-seraphim": (lambda g, t, f, r: items_walk(g, t, f, r, [390]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-sister-maggy": (lambda g, t, f, r: items_walk(g, t, f, r, [67]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-lil-loki": (lambda g, t, f, r: items_walk(g, t, f, r, [435]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-bandages-l2": (lambda g, t, f, r: items_walk(g, t, f, r, [207, 207]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-old-bandage": (lambda g, t, f, r: items_walk(g, t, f, r, [219]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-old-bandage-given": (lambda g, t, f, r: items_health_damage(g, t, f, r, 219),
        ["--set-stage=1", "--set-stage-type=0"]),
    # the shot blockers (Entity_Familiar::handle_collision), BBF's blast and Bloodshot Eye
    "items-sacrificial-dagger": (lambda g, t, f, r: items_walk(g, t, f, r, [172]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-sacrificial-dagger-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 172, 0x23),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-guardian-angel-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 112, 0x20),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-dry-baby-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 265, 0x33),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-farting-baby-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 404, 0x5f),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-sworn-protector-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 363, 0x53),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-slipped-rib-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 542, 0x7e),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-slipped-rib-walk-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 542, 0x7e,
        move=True), ["--set-stage=1", "--set-stage-type=0"]),
    "items-leprosy-shots": (lambda g, t, f, r: items_shots(g, t, f, r, 525, None),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Leprosy (525) among gapers: each orbital's thirtieth contact hit wears it out
    "items-leprosy": (lambda g, t, f, r: items_walk(g, t, f, r, [525], bits=2 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-bbf": (lambda g, t, f, r: items_walk(g, t, f, r, [272]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-bloodshot-eye": (lambda g, t, f, r: items_walk(g, t, f, r, [509]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-slipped-rib": (lambda g, t, f, r: items_walk(g, t, f, r, [542]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-guillotine": (lambda g, t, f, r: items_walk(g, t, f, r, [206]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-headless-baby": (lambda g, t, f, r: items_walk(g, t, f, r, [269], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-punching-bag": (lambda g, t, f, r: items_walk(g, t, f, r, [281]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-punching-bag-gapers": (lambda g, t, f, r: items_walk(g, t, f, r, [281], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # the status effects on enemies (Entity::Add*), applied from Lua
    "status-fear": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddFear(EntityRef(p), 150)"), ["--set-stage=1", "--set-stage-type=0"]),
    "status-slow": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddSlowing(EntityRef(p), 150, 0.5, Color(1, 1, 1, 1, 0, 0, 0))"),
        ["--set-stage=1", "--set-stage-type=0"]),
    "status-freeze": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddFreeze(EntityRef(p), 150)"), ["--set-stage=1", "--set-stage-type=0"]),
    "status-burn": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddBurn(EntityRef(p), 150, 2.0)"), ["--set-stage=1", "--set-stage-type=0"]),
    "status-shrink": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddShrink(EntityRef(p), 150)"), ["--set-stage=1", "--set-stage-type=0"]),
    "status-charm": (lambda g, t, f, r: status_fight(g, t, f, r,
        "if e.Type == 10 then e:AddCharmed(150) end"),
        ["--set-stage=1", "--set-stage-type=0"]),
    "status-tumor-fear": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddFear(EntityRef(p), 150)", (229, 253)), ["--set-stage=3", "--set-stage-type=0"]),
    "status-tumor-confusion": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddConfusion(EntityRef(p), 150, false)", (229, 253)),
        ["--set-stage=3", "--set-stage-type=0"]),
    # confused boom flies wander (NPCAI_Pathfinder::MoveRandomly)
    "status-boomfly-confusion": (lambda g, t, f, r: status_fight(g, t, f, r,
        "e:AddConfusion(EntityRef(p), 150, false)", (25, 25)),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Jacob's Ladder: tear collisions fire short sampled lasers (bit 256 records them).
    "items-jacobs-ladder": (lambda g, t, f, r: items_given(g, t, f, r, [494],
        bits=2 | 8 | 256), ["--set-stage=1", "--set-stage-type=0"]),
    "items-gb-bug-rerolls": (lambda g, t, f, r: items_gb_bug(g, t, f, r, True),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-gb-bug": (items_gb_bug, ["--set-stage=1", "--set-stage-type=0"]),
    "items-bum-friend": (lambda g, t, f, r: items_bum(g, t, f, r, 144, (20, 1)),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-dark-bum": (lambda g, t, f, r: items_bum(g, t, f, r, 278, (10, 1)),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-key-bum": (lambda g, t, f, r: items_bum(g, t, f, r, 388, (30, 1)),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-peeper": (lambda g, t, f, r: items_walk(g, t, f, r, [155]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # the tear flags' hit effects (Entity_Tear::ApplyTearFlagEffects), one item each (two
    # stacked pedestals pick up early in the sim): Mom's Contacts, Iron Bar, Mom's Perfume,
    # Dark Matter; Pisces and 8 Inch Nails' knockback; Fire Mind. The gapers' heads become
    # Gushers, which shoot: bit 8 records the shots' updates
    "items-contacts-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [110], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-spider-bite-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [89], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-eyeshadow-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [200], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-iron-bar-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [201], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-perfume-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [228], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-dark-matter-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [259], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-pisces-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [309], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-nails-tears": (lambda g, t, f, r: items_walk(g, t, f, r, [359], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-fire-mind": (lambda g, t, f, r: items_walk(g, t, f, r, [257], 8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Fire Mind's blasts carrying the other status tears' flags (Game::BombDamage)
    "items-fire-status": (lambda g, t, f, r: items_given(g, t, f, r, [257, 201, 110, 228]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-pyromaniac": (items_pyromaniac, ["--set-stage=1", "--set-stage-type=0"]),
    "items-spiderbaby": (lambda g, t, f, r: items_hurt(g, t, f, r, [211],
        bits=2 | 8 | 32 | 64 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    "items-infestation2": (lambda g, t, f, r: items_given(g, t, f, r, [234],
        bits=2 | 8 | 32 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "items-moms-wig": (lambda g, t, f, r: items_given(g, t, f, r, [217], bits=2 | 8 | 32 | 64),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-celtic-cross": (lambda g, t, f, r: items_hurt(g, t, f, r, [162]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Betrayal (391): each hit charms the room's enemies for 150 frames (two at least), and
    # the first charm of a hit shows its giant book, pausing the game
    "items-betrayal": (lambda g, t, f, r: items_hurt(g, t, f, r, [391]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Hallowed Ground (543): the first hit sends its familiar to drop a white poop (and Butter
    # Bean's fart); the poop's aura (effect 1000.112, a Random() a frame) keeps the player's
    # countdown up near it, which halves the fire delay and blocks half the hits
    "items-hallowed-ground": (lambda g, t, f, r: items_hurt(g, t, f, r, [543],
        bits=2 | 8 | 16 | 64 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    "items-piggy-bank": (lambda g, t, f, r: items_hurt(g, t, f, r, [227], bits=2 | 8 | 32 | 128),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-gimpy": (items_gimpy, ["--set-stage=1", "--set-stage-type=0"]),
    "items-smart-fly": (lambda g, t, f, r: items_hurt(g, t, f, r, [264], bits=2 | 8 | 64 | 128),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-samsons-chains": (lambda g, t, f, r: items_walk(g, t, f, r, [321], 64),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-samsons-chains-run": (lambda g, t, f, r: items_given(g, t, f, r, [321],
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "items-daddy-longlegs": (lambda g, t, f, r: items_given(g, t, f, r, [170],
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "items-lil-haunt": (lambda g, t, f, r: items_given(g, t, f, r, [277],
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "jaw-bone": (jaw_bone, ["--set-stage=1", "--set-stage-type=0"]),
    "strange-attractor": (strange_attractor, ["--set-stage=1", "--set-stage-type=0"]),
    "items-crickets-body": (lambda g, t, f, r: items_given(g, t, f, r, [224]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-anti-gravity": (lambda g, t, f, r: items_given(g, t, f, r, [222]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-bobs-brain": (lambda g, t, f, r: items_given(g, t, f, r, [273],
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "items-hushy": (lambda g, t, f, r: items_given(g, t, f, r, [470], foe_types=(14, 15),
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "items-blue-baby-friend": (lambda g, t, f, r: items_given(g, t, f, r, [320],
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "items-lost-fly": (lambda g, t, f, r: items_given(g, t, f, r, [365],
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "items-multidimensional": (lambda g, t, f, r: items_given(g, t, f, r, [431],
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    "plates-fires": (plates_fires, ["--set-stage=1", "--set-stage-type=0"]),
    "sissy-longlegs": (sissy_longlegs, ["--set-stage=1", "--set-stage-type=0"]),
    "timed-actives": (timed_actives, ["--set-stage=1", "--set-stage-type=0"]),
    "spectral-rocks": (spectral_rocks, ["--set-stage=1", "--set-stage-type=0"]),
    "magneto": (magneto, ["--set-stage=1", "--set-stage-type=0"]),
    "items-libra": (lambda g, t, f, r: items_walk(g, t, f, r, [304, 101, 189, 27]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-maps": (lambda g, t, f, r: items_walk(g, t, f, r, [21, 54, 246, 333]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-the-mind-floor": (lambda g, t, f, r: items_familiar_floor(g, t, f, r, 333),
        ["--set-stage=1", "--set-stage-type=0"]),
    "tear-blasts": (tear_blasts, ["--set-stage=1", "--set-stage-type=0"]),
    "tear-status-drops": (lambda g, t, f, r: tear_blasts(g, t, f, r, 0x104038),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-guardian-angel": (lambda g, t, f, r: items_walk(g, t, f, r, [112]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Cain's Other Eye with The Common Cold and Tough Love, whose GetTearHitParams rolls run
    # for the eye's shots too
    "items-cains-eye": (lambda g, t, f, r: items_walk(g, t, f, r, [319, 103, 150]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "blue-fly-champion": (blue_fly_champion, ["--set-stage=1", "--set-stage-type=0"]),
    "blue-fly-fight": (blue_fly_fight, ["--set-stage=1", "--set-stage-type=0"]),
    "blue-fly-doors": (blue_fly_doors, ["--set-stage=1", "--set-stage-type=0"]),
    "items-obsessed-fan": (lambda g, t, f, r: items_walk(g, t, f, r, [426], 64),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-obsessed-fan-doors": (lambda g, t, f, r: items_familiar_doors(g, t, f, r, 426),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-brother-bobby": (lambda g, t, f, r: items_walk(g, t, f, r, [8], 64),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-brother-bobby-doors": (lambda g, t, f, r: items_familiar_doors(g, t, f, r, 8),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-brother-bobby-floor": (lambda g, t, f, r: items_familiar_floor(g, t, f, r, 8),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-ball-of-bandages": (lambda g, t, f, r: items_walk(g, t, f, r, [207], 64),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-ball-of-bandages-given": (lambda g, t, f, r: boss_fight(
        g, t, f, r, [(67, 0, 0, 320, 200)], (67,), bits=2 | 8 | 64, hp=60,
        post="Isaac.GetPlayer(0):AddCollectible(207, 0, true) e.SubType = 0"),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-ball-of-bandages-projectiles": (items_ball_projectiles,
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-ball-of-bandages-doors": (lambda g, t, f, r: items_familiar_doors(g, t, f, r, 207),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-ball-of-bandages-floor": (lambda g, t, f, r: items_familiar_floor(g, t, f, r, 207),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-experimental": (lambda g, t, f, r: items_walk(g, t, f, r, [240]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-experimental-given": (lambda g, t, f, r: items_stat_given(g, t, f, r, 240),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Ipecac (149): EvaluateItems' weapon block (the tears) and its lobbed, poisoning and
    # explosive tears among gapers
    "items-ipecac": (lambda g, t, f, r: items_walk(g, t, f, r, [149], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Flat Stone (540): the tears skip off the floor, splashing a quarter of their damage
    # around each skip; with Ipecac (149) each skip explodes at half damage, with Cricket's
    # Body (224) each landing splits
    "items-flat-stone": (lambda g, t, f, r: items_walk(g, t, f, r, [540], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-flat-stone-ipecac": (lambda g, t, f, r: items_walk(g, t, f, r, [540, 149],
        bits=8, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-flat-stone-crickets-body": (lambda g, t, f, r: items_walk(g, t, f, r,
        [540, 224], bits=8, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Haemolacria (531): lobbed blood balloons (variant 0x23, 1.71 of the scale) that trail
    # blood every other frame and burst into 6 to 11 blood tears; with Monstro's Lung (229)
    # 7 of them a charged shot, 3 to 5 each; with Cricket's Body (224) the split
    "items-haemolacria": (lambda g, t, f, r: items_walk(g, t, f, r, [531], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-haemolacria-lung": (lambda g, t, f, r: items_walk(g, t, f, r, [531, 229],
        bits=8, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-haemolacria-crickets-body": (lambda g, t, f, r: items_walk(g, t, f, r,
        [531, 224], bits=8, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Lachryphagy (532): hovering bubbles (variant 0x24, flag 1 << 57) that slow, merge with
    # each other and burst into 8 tears at their size limit, their frame limit or a wall;
    # with Cricket's Body (224) 12 a burst
    "items-lachryphagy": (lambda g, t, f, r: items_walk(g, t, f, r, [532], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-lachryphagy-crickets-body": (lambda g, t, f, r: items_walk(g, t, f, r,
        [532, 224], bits=8, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # E. Coli (236): a gaper the player touches turns into a poop NPC (245), which the tears
    # break down stage by stage to its drop; with Midas' Touch (202) the poops are golden
    "items-e-coli": (lambda g, t, f, r: items_walk(g, t, f, r, [236], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-e-coli-midas": (lambda g, t, f, r: items_walk(g, t, f, r, [236, 202], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-euthanasia": (items_euthanasia, ["--set-stage=1", "--set-stage-type=0"]),
    "items-backstabber": (items_backstabber, ["--set-stage=1", "--set-stage-type=0"]),
    # Rubber Cement (221): the tears bounce off the walls and rocks they hit in flight (and
    # off the flies)
    "items-rubber-cement": (lambda g, t, f, r: items_walk(g, t, f, r, [221], bits=8),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Contagion (466): the room's first kill farts (poison) and marks the gapers within 85
    # contagious, whose deaths fart in turn
    "items-contagion": (lambda g, t, f, r: items_walk(g, t, f, r, [466], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Aries (300): the speed up, and the 18-damage ram of a player faster than 4 into the
    # gapers
    "items-aries": (lambda g, t, f, r: items_walk(g, t, f, r, [300], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-linger-bean": (items_linger_bean, ["--set-stage=1", "--set-stage-type=0"]),
    # Dead Eye (373): two charges per hit on a gaper (the damage up 12.5% each, 8 at most)
    # and the misses on the walls, rocks and floor that roll to clear them
    "items-dead-eye": (lambda g, t, f, r: items_walk(g, t, f, r, [373], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-host-hat": (items_host_hat, ["--set-stage=1", "--set-stage-type=0"]),
    "items-gnawed-leaf": (items_gnawed_leaf, ["--set-stage=1", "--set-stage-type=0"]),
    # Head of the Keeper (429): coin tears (2.20, the coin burst at their death) dropping a
    # penny at a free spot on one hit in 20, among gapers
    "items-head-of-the-keeper": (lambda g, t, f, r: items_walk(g, t, f, r, [429], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Mutant Spider (153): four tears a shot (GetMultiShotParams) at the slower fire rate
    "items-mutant-spider": (lambda g, t, f, r: items_walk(g, t, f, r, [153], bits=8),
        ["--set-stage=1", "--set-stage-type=0"]),
    # The Inner Eye (2): three tears a shot, all from the player's position (more than one
    # shot drops the eye's muzzle offset)
    "items-inner-eye": (lambda g, t, f, r: items_walk(g, t, f, r, [2], bits=4,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Serpent's Kiss (393): poison tears marking their target (15%) and the poisoning,
    # marking touch; a marked gaper drops a black heart on one death in five
    "items-serpents-kiss": (lambda g, t, f, r: items_walk(g, t, f, r, [393], bits=8 | 32,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Metal Plate (449): one pooter shot in four (its collectible RNG, drawn on every hit)
    # turns back as a homing, confusing tear
    "items-metal-plate": (lambda g, t, f, r: items_walk(g, t, f, r, [449], bits=8,
        foe_types=(14, 14)), ["--set-stage=1", "--set-stage-type=0"]),
    # Anemic (214): the range down, and each pooter hit's effect: blood splats every third
    # frame and the player's red creep (Random(5) on even frames) along the path
    "items-anemic": (lambda g, t, f, r: items_walk(g, t, f, r, [214], bits=8,
        foe_types=(14, 14)), ["--set-stage=1", "--set-stage-type=0"]),
    # Shard of Glass (448): on each pooter hit, its collectible RNG's red heart (one in four)
    # and Anemic's effect (one in ten: the splats and the red creep)
    "items-shard-of-glass": (lambda g, t, f, r: items_walk(g, t, f, r, [448], bits=8 | 32,
        foe_types=(14, 14)), ["--set-stage=1", "--set-stage-type=0"]),
    # Aquarius (308): the holy water creep (1000.54, half the lifetime) laid on every other
    # frame, hurting the gapers that walk it
    "items-aquarius": (lambda g, t, f, r: items_walk(g, t, f, r, [308], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Ball of Tar (231): its slowing tears and the tar creep (1000.45) laid on every other
    # frame, slowing the gapers that walk it
    "items-ball-of-tar": (lambda g, t, f, r: items_walk(g, t, f, r, [231], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Continuum (369): spectral tears that wrap to the room's far side 100 units past a wall
    "items-continuum": (lambda g, t, f, r: items_walk(g, t, f, r, [369], bits=8),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Mysterious Liquid (317): a dead tear leaves green creep (1000.53) that hurts the gapers
    # walking it every 30 frames
    "items-mysterious-liquid": (lambda g, t, f, r: items_walk(g, t, f, r, [317], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Proptosis (261): double-size, double-damage tears that shed 0.09 scale and 0.1 damage
    # an update until they die short of the walls
    "items-proptosis": (lambda g, t, f, r: items_walk(g, t, f, r, [261], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Tiny Planet (233): spectral, slow-falling tears that orbit the player toward a 150 ring
    "items-tiny-planet": (lambda g, t, f, r: items_walk(g, t, f, r, [233], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Pop! (529): eyeball tears that bounce off each other and only fall once stopped
    "items-pop": (lambda g, t, f, r: items_walk(g, t, f, r, [529], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Best Bud (274): a gaper's hit adds its effect, the room's fast orbiting fly (3.60)
    "items-best-bud": (lambda g, t, f, r: items_walk(g, t, f, r, [274], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Dead Bird (117): a gaper's hit adds its effect, the room's bird (3.14) chasing enemies
    "items-dead-bird": (lambda g, t, f, r: items_walk(g, t, f, r, [117], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Holy Water (178) and Milk! (436): a gaper's hit drops the vial, which leaves holy water
    # creep (1000.37) hurting the gapers, or a milk puddle (1000.90) and Milk!'s tears effect
    "items-holy-water": (lambda g, t, f, r: items_walk(g, t, f, r, [178], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-milk": (lambda g, t, f, r: items_walk(g, t, f, r, [436], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Angry Fly (511): the fly circles a random gaper (the player once they are gone)
    "items-angry-fly": (lambda g, t, f, r: items_walk(g, t, f, r, [511], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Lil Gurdy (384): it charges while the player shoots and dashes on the release, hitting
    # the gapers by its speed
    "items-lil-gurdy": (lambda g, t, f, r: items_walk(g, t, f, r, [384], bits=2 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Pointy Rib (544): the rib swings out along the shots and stabs the gapers it reaches
    # (harder the faster the player moves along it), chipping the grid under it
    "items-pointy-rib": (lambda g, t, f, r: items_walk(g, t, f, r, [544], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Finger! (467): the finger swings out along the shots and fires a thin beam outward on
    # every third frame (a tenth of the tear damage)
    "items-finger": (lambda g, t, f, r: items_walk(g, t, f, r, [467], bits=2 | 64 | 256,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # YO LISTEN! (492): the fairy seeks the room's secrets (secret doors, the crawlspace rock,
    # the tinted rock) or wanders to random spots
    "items-yo-listen": (lambda g, t, f, r: items_walk(g, t, f, r, [492], bits=2 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Papa Fly (430): the fly trails the player 30 frames late and shoots tears at the
    # enemies it sees within 150, its animation sped by its speed
    "items-papa-fly": (lambda g, t, f, r: items_walk(g, t, f, r, [430], bits=2 | 4 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Fate's Reward (361): the follower fires the player's own tears (a random eye's
    # GetTearHitParams) every 60 frames along the fire direction
    "items-fates-reward": (lambda g, t, f, r: items_walk(g, t, f, r, [361], bits=2 | 4 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Incubus (360): the follower fires the player's volley (GetMultiShotPositionVelocity per
    # slot) at the player's fire rate; with Mutant Spider (153) four tears a volley
    "items-incubus": (lambda g, t, f, r: items_walk(g, t, f, r, [360], bits=2 | 4 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-incubus-spider": (lambda g, t, f, r: items_walk(g, t, f, r, [360, 153],
        bits=2 | 4 | 64, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Technology Zero (524): each tear links to its nearest tear with a thin beam that
    # follows both (re-aimed on the odd frames too) and goes past 350
    "items-technology-zero": (lambda g, t, f, r: items_walk(g, t, f, r, [524],
        bits=2 | 4 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Technology (68): the laser weapon's thin beam from the left eye's costume null on every
    # shot; with Loki's Horns (87) its extra beams backwards and to the sides
    "items-technology": (lambda g, t, f, r: items_walk(g, t, f, r, [68], bits=2 | 256,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-technology-loki": (lambda g, t, f, r: items_walk(g, t, f, r, [68, 87],
        bits=2 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Tiny Planet (233) with Technology: the beam circles Isaac (HomingLaser::Orbit's path)
    "items-technology-tiny-planet": (lambda g, t, f, r: items_walk(g, t, f, r, [68, 233],
        bits=2 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Technology with My Reflection (5): the beam bends back (HomingLaser::UTurn, its curve
    # following the player's sideways speed); with Tiny Planet too, after the orbit
    "items-technology-my-reflection": (lambda g, t, f, r: items_walk(g, t, f, r, [68, 5],
        bits=2 | 256), ["--set-stage=1", "--set-stage-type=0"]),
    "items-technology-my-reflection-tiny-planet": (lambda g, t, f, r: items_walk(g, t, f, r,
        [68, 5, 233], bits=2 | 256), ["--set-stage=1", "--set-stage-type=0"]),
    # Tech X (395): a held shot charges, a release past MaxFireDelay fires a ring (a circle
    # laser) of radius 20 to 80 that flies until near a wall; with Spoon Bender (3) its
    # points take the flies, with Lump of Coal (132) it widens away from the player. The
    # player holds each shot 25 frames
    "items-tech-x": (lambda g, t, f, r: items_walk(g, t, f, r, [395], bits=2 | 256,
        foe_types=(10, 10), shoot_hold=25), ["--set-stage=1", "--set-stage-type=0"]),
    "items-tech-x-spoon-bender": (lambda g, t, f, r: items_walk(g, t, f, r, [395, 3],
        bits=2 | 256, foe_types=(10, 10), shoot_hold=25),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-tech-x-lump-of-coal": (lambda g, t, f, r: items_walk(g, t, f, r, [395, 132],
        bits=2 | 256, foe_types=(10, 10), shoot_hold=25),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Monstro's Lung (229): a shot held MaxFireDelay (4.3 times the tears') fires 14 tears at
    # once on the release, Mom's Eye's (55) backwards too. The player holds each shot 50
    "items-monstros-lung": (lambda g, t, f, r: items_walk(g, t, f, r, [229], bits=2 | 4,
        foe_types=(10, 10), shoot_hold=50), ["--set-stage=1", "--set-stage-type=0"]),
    "items-monstros-lung-moms-eye": (lambda g, t, f, r: items_walk(g, t, f, r, [229, 55],
        bits=2 | 4, foe_types=(10, 10), shoot_hold=50),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Chocolate Milk (69): a held shot charges up to MaxFireDelay (2.5 times the tears'), the
    # release fires one tear whose damage scales with the charge (0.1 to 4 times); with Soy
    # Milk (330) the tears fire as usual. The player holds each shot 20 frames
    "items-chocolate-milk": (lambda g, t, f, r: items_walk(g, t, f, r, [69], bits=2 | 4,
        foe_types=(10, 10), shoot_hold=20), ["--set-stage=1", "--set-stage-type=0"]),
    "items-chocolate-milk-soy-milk": (lambda g, t, f, r: items_walk(g, t, f, r, [69, 330],
        bits=2 | 4, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Lil Spewer (537): while the player shoots it charges 30 frames, and a release spews a
    # chain of ten green creeps (its first state) along its last shot, one a frame; BFFS!
    # (247) lengthens the chain. The player holds each shot 40 frames
    "items-lil-spewer": (lambda g, t, f, r: items_walk(g, t, f, r, [537], bits=2 | 32,
        foe_types=(10, 10), shoot_hold=40), ["--set-stage=1", "--set-stage-type=0"]),
    # Evil Eye (410): a shot becomes an eye on Random(30 - Luck) == 0, drifting at 0.3 of the
    # tear's speed and firing the player's tears along the shots until it meets a wall or
    # touches a fly
    "items-evil-eye": (lambda g, t, f, r: items_walk(g, t, f, r, [410], bits=4 | 32,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Tech.5 (244): a forehead beam on Random(3) != 0 every 16th update while shooting tears
    "items-tech5": (lambda g, t, f, r: items_walk(g, t, f, r, [244], bits=2 | 4 | 256,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Epiphora (368): shooting one way speeds the tears up (every 90 frames, three steps)
    # and spreads them; a turn resets it
    "items-epiphora": (lambda g, t, f, r: items_walk(g, t, f, r, [368], bits=4,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Juicy Sack (266): the sack lays white creep (1000.44) every 4th frame, slowing the
    # gapers on it
    "items-juicy-sack": (lambda g, t, f, r: items_walk(g, t, f, r, [266], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # The Mulligan (151): one tear hit in six spawns a blue fly that goes for the gaper
    "items-mulligan": (lambda g, t, f, r: items_walk(g, t, f, r, [151], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Dead Tooth (446): shooting raises a poisoning aura (1000.106) around the player, gone
    # when the shooting stops
    "items-dead-tooth": (lambda g, t, f, r: items_walk(g, t, f, r, [446], bits=8 | 16,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Bursting Sack (377): the spiders (85) and big spiders (94) reload their inert sprite and
    # push the player without hurting it
    "items-bursting-sack": (lambda g, t, f, r: items_walk(g, t, f, r, [377], bits=2,
        foe_types=(85, 94)), ["--set-stage=1", "--set-stage-type=0"]),
    # Lost Contact (213): the player's variant 10 tears kill the pooters' (14) shots they meet
    "items-lost-contact": (lambda g, t, f, r: items_walk(g, t, f, r, [213], bits=4 | 8,
        foe_types=(14, 14)), ["--set-stage=1", "--set-stage-type=0"]),
    # Explosivo (401): one tear in four sticks to the gaper it hits and blows up 90 frames
    # later; Sinus Infection (459): one in five sticks as a booger, hitting again every 30
    "items-explosivo": (lambda g, t, f, r: items_walk(g, t, f, r, [401], bits=2 | 4,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-sinus-infection": (lambda g, t, f, r: items_walk(g, t, f, r, [459], bits=2 | 4,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # No. 2 (378): 150 updates of unbroken shooting drop a butt bomb at the player (no foes:
    # their hits would break the shooting)
    "items-no-2": (lambda g, t, f, r: items_walk(g, t, f, r, [378], bits=128, foes=False),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Lead Pencil (444): one eye only, and every 15th shot a burst of twelve blood tears
    "items-lead-pencil": (lambda g, t, f, r: items_walk(g, t, f, r, [444], bits=4,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Glaucoma (460): one tear in twenty confuses the gaper it hits for good
    "items-glaucoma": (lambda g, t, f, r: items_walk(g, t, f, r, [460], bits=8,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Holy Light (374): a lucky tear calls a beam of light (1000.19) down on the gaper it
    # hits, striking everything within 100 once
    "items-holy-light": (lambda g, t, f, r: items_walk(g, t, f, r, [374], bits=8 | 16,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Loki's Horns (87): on Random(8 - Luck) == 0 a shot adds tears backwards and to both
    # sides (with Mom's Eye, whose roll comes first, in items-lokis-horns-eye)
    "items-lokis-horns": (lambda g, t, f, r: items_walk(g, t, f, r, [87], bits=8),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-lokis-horns-eye": (lambda g, t, f, r: items_walk(g, t, f, r, [87, 55], bits=8),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Parasitoid (461): egg tears (2.27) leaving white creep where they burst, and the blue
    # flies or spiders a hit gapers hatch
    "items-parasitoid": (lambda g, t, f, r: items_walk(g, t, f, r, [461], bits=8 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Lil' Brimstone (275): the familiar charges while the player shoots and fires its
    # brimstone beam when the shooting stops, through the gapers
    "items-lil-brimstone": (lambda g, t, f, r: items_walk(g, t, f, r, [275],
        bits=8 | 64 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Lil Monstro (471): the same charge, released as twelve blood tears with their own
    # spread, size and height
    "items-lil-monstro": (lambda g, t, f, r: items_walk(g, t, f, r, [471],
        bits=2 | 4 | 64, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Gemini (318): the familiar charges the enemies near the player on a leash of 150
    "items-gemini": (lambda g, t, f, r: items_walk(g, t, f, r, [318], bits=2 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Depression (469): the follower lays Aquarius' creep on most third frames
    "items-depression": (lambda g, t, f, r: items_walk(g, t, f, r, [469], bits=2 | 16 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Mongo Baby (322) copies the held babies in turn: Rainbow Baby's (174) roll (past 2 always
    # the third kind) and Robo-Baby's (95) beam, at twice the damage
    "items-mongo-rainbow": (lambda g, t, f, r: items_walk(g, t, f, r, [322, 174],
        bits=2 | 4 | 64, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-mongo-robo": (lambda g, t, f, r: items_walk(g, t, f, r, [322, 95],
        bits=2 | 64 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Rotten Baby (268): instead of a shot, a blue fly at the enemy picked within 200, none
    # while the last one lives
    "items-rotten-baby": (lambda g, t, f, r: items_walk(g, t, f, r, [268], bits=2 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Isaac's Heart (276): the enemies chase the heart trailing the player (GetNPCTarget's
    # decoy) and the player takes only the hits the heart hands over
    "items-isaacs-heart": (lambda g, t, f, r: items_walk(g, t, f, r, [276], bits=2 | 64,
        foe_types=(18, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Leech (270) paths to the enemy it picks (two chain up behind each other) and heals a
    # red heart for each one it kills; Cube of Meat's third level (73 three times) walks as
    # Meat Boy after the enemies, splatting blood
    "items-leech": (lambda g, t, f, r: items_walk(g, t, f, r, [270, 270], bits=2 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Tractor Beam (397): its beam (laser 7.7) points away from the head, which no longer
    # turns to the movement, and the tears ride it (velocity and position on the beam)
    "items-tractor-beam": (lambda g, t, f, r: items_walk(g, t, f, r, [397],
        bits=2 | 4 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    # Technology 2 (152): the right eye's beam (laser 7.2 at a fifth of the Damage) follows
    # the aim while a shoot button is held and goes when none is; only the left eye fires
    # tears. With Mom's Eye (55) and Loki's Horns (87) every update aiming rolls their
    # backward and side beams
    "items-technology-2": (lambda g, t, f, r: items_walk(g, t, f, r, [152, 55, 87],
        bits=2 | 4 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-meat-boy": (lambda g, t, f, r: items_walk(g, t, f, r, [73, 73, 73], bits=2 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-bumbo": (items_bumbo, ["--set-stage=1", "--set-stage-type=0"]),
    # Robo-Baby (95) shoots one-hit technology beams along the player's shots; Robo-Baby 2.0
    # (267) flies where the shoot buttons point and beams the nearest gaper every 10th frame
    "items-robo-baby": (lambda g, t, f, r: items_walk(g, t, f, r, [95],
        bits=8 | 64 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-robo-baby-2": (lambda g, t, f, r: items_walk(g, t, f, r, [267],
        bits=8 | 64 | 256, foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-growth-hormones": (items_growth_hormones, ["--set-stage=1", "--set-stage-type=0"]),
    "items-little-steven": (items_little_steven, ["--set-stage=1", "--set-stage-type=0"]),
    "items-little-steven-given": (items_little_steven_given,
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-little-steven-doors": (lambda g, t, f, r: items_familiar_doors(g, t, f, r, 100),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-little-steven-floor": (lambda g, t, f, r: items_familiar_floor(g, t, f, r, 100),
        ["--set-stage=1", "--set-stage-type=0"]),
    "eternal-heart-floor": (eternal_heart_floor, ["--set-stage=1", "--set-stage-type=0"]),
    "items-little-steven-bomb": (lambda g, t, f, r: items_familiar_bomb(g, t, f, r, [100]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-familiars-bomb": (lambda g, t, f, r: items_familiar_bomb(g, t, f, r,
        [8, 67, 113, 128, 435, 57]), ["--set-stage=1", "--set-stage-type=0"]),
    "items-synthoil": (items_synthoil, ["--set-stage=1", "--set-stage-type=0"]),
    "items-growth-hormones-given": (lambda g, t, f, r: items_stat_given(g, t, f, r, 70),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-synthoil-given": (lambda g, t, f, r: items_stat_given(g, t, f, r, 345),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-pentagram": (items_pentagram, ["--set-stage=1", "--set-stage-type=0"]),
    "items-pentagram-given": (items_pentagram_given, ["--set-stage=1", "--set-stage-type=0"]),
    "items-speed-ball": (items_speed_ball, ["--set-stage=1", "--set-stage-type=0"]),
    "items-speed-ball-given": (items_speed_ball_given, ["--set-stage=1", "--set-stage-type=0"]),
    "babies": (babies, ["--set-stage=1", "--set-stage-type=0"]),
    "pills": (pills, ["--set-stage=1", "--set-stage-type=0"]),
    "pills-acid-baby": (pills_acid_baby, ["--set-stage=1", "--set-stage-type=0"]),
    "camwalk": (camwalk, ["--set-stage=1", "--set-stage-type=0"]),
    "gurdywalk": (gurdywalk, ["--set-stage=3", "--set-stage-type=0"]),
    "optionswalk": (optionswalk, ["--set-stage=1", "--set-stage-type=0"]),
    "grids": (grids, ["--set-stage=1", "--set-stage-type=0"]),
    "grids-petrified-poop": (lambda g, t, f, r: grids_trinket(g, t, f, r, 2),
        ["--set-stage=1", "--set-stage-type=0"]),
    "movable_tnt": (movable_tnt, ["--set-stage=1", "--set-stage-type=0"]),
    "wrath": (wrath, ["--set-stage=1", "--set-stage-type=0"]),
    "prides": (prides, ["--set-stage=1", "--set-stage-type=0"]),
    "guts": (guts, ["--set-stage=1", "--set-stage-type=0"]),
    "stoneheads": (stoneheads, ["--set-stage=1", "--set-stage-type=0"]),
    "grimaces": (grimaces, ["--set-stage=1", "--set-stage-type=0"]),
    "spits": (spits, ["--set-stage=1", "--set-stage-type=0"]),
    "chests": (chests, ["--set-stage=1", "--set-stage-type=0"]),
    "chests-locked": (lambda g, t, f, r: chests(g, t, f, r, (60, 60, 60, 53, 53, 50)),
        ["--set-stage=1", "--set-stage-type=0"]),
    # red chests (360): pedestals, spiders, a mega troll bomb, blue flies or spiders, soul
    # hearts, troll bomb pickups or pills (a devil room teleport asserts)
    "chests-red": (lambda g, t, f, r: chests(g, t, f, r, (360, 360, 360, 360, 360, 360)),
        ["--set-stage=1", "--set-stage-type=0"]),
    "gurgles": (gurgles, ["--set-stage=1", "--set-stage-type=0"]),
    "portals": (portals, ["--set-stage=1", "--set-stage-type=0"]),
    "parentflies": (parentflies, ["--set-stage=1", "--set-stage-type=0"]),
    "effectflies": (effectflies, ["--set-stage=1", "--set-stage-type=0"]),
    "crispies": (crispies, ["--set-stage=1", "--set-stage-type=0"]),
    "darkfire": (darkfire, ["--set-stage=1", "--set-stage-type=0"]),
    "shootgrid": (shootgrid, ["--set-stage=1", "--set-stage-type=0"]),
    "shoottntgrid": (lambda g, t, f, r: shootpoopgrid(g, t, f, r, 12),
        ["--set-stage=1", "--set-stage-type=0"]),
    "shootfiregrid": (lambda g, t, f, r: shootpoopgrid(g, t, f, r, 13),
        ["--set-stage=1", "--set-stage-type=0"]),
    "spikesgrid": (spikesgrid, ["--set-stage=1", "--set-stage-type=0"]),
    "sacrifice": (sacrifice, ["--set-stage=1", "--set-stage-type=0"]),
    "spikescontact": (spikescontact, ["--set-stage=1", "--set-stage-type=0"]),
    "spikescontact2": (spikescontact2, ["--set-stage=1", "--set-stage-type=0"]),
    "shootprojgrid": (shootprojgrid, ["--set-stage=1", "--set-stage-type=0"]),
    "plates": (plates, ["--set-stage=1", "--set-stage-type=0"]),
    "plates2": (plates2, ["--set-stage=1", "--set-stage-type=0"]),
    "fireplaces": (fireplaces, ["--set-stage=1", "--set-stage-type=0"]),
    "fireplaces2": (fireplaces2, ["--set-stage=1", "--set-stage-type=0"]),
    "npcfireplaces": (npc_fireplaces, ["--set-stage=1", "--set-stage-type=0"]),
    "shootpoopgrid": (shootpoopgrid, ["--set-stage=1", "--set-stage-type=0"]),
    "cavesgrid": (walk, ["--set-stage=3", "--set-stage-type=0"]),
    "cavesaltgrid": (walk, ["--set-stage=3", "--set-stage-type=2"]),
    "basementaltgrid": (walk, ["--set-stage=1", "--set-stage-type=2"]),
    "rocksgrid": (rocksgrid, ["--set-stage=1", "--set-stage-type=0"]),
    "tintedrocks": (tintedrocks, ["--set-stage=1", "--set-stage-type=0"]),
    "arena": (arena, ["--set-stage=1", "--set-stage-type=0"]),
    "clear": (clear, ["--set-stage=1", "--set-stage-type=0"]),
    "walk": (walk, ["--set-stage=1", "--set-stage-type=0"]),
    "gushers": (gushers, ["--set-stage=1", "--set-stage-type=0"]),
    "clotties": (clotties, ["--set-stage=1", "--set-stage-type=0"]),
    "mulligans": (mulligans, ["--set-stage=1", "--set-stage-type=0"]),
    "shopkeepers": (shopkeepers, ["--set-stage=1", "--set-stage-type=0"]),
    "greedgapers": (greedgapers, ["--set-stage=1", "--set-stage-type=0"]),
    "nerveendings": (nerveendings, ["--set-stage=1", "--set-stage-type=0"]),
    "mulligoons": (mulligoons, ["--set-stage=1", "--set-stage-type=0"]),
    "flypoop": (flypoop, ["--set-stage=1", "--set-stage-type=0"]),
    "doorway": (doorway, ["--set-stage=1", "--set-stage-type=0"]),
    "bombdoor": (bombdoor, ["--set-stage=1", "--set-stage-type=0"]),
    "pickups_v0": (pickups_v0, ["--set-stage=1", "--set-stage-type=0"]),
    "boss_award": (boss_award, ["--set-stage=1", "--set-stage-type=0"]),
    "award_arcade": (award_arcade, ["--set-stage=1", "--set-stage-type=0"]),
    "award_curse": (award_curse, ["--set-stage=1", "--set-stage-type=0"]),
    "award_challenge": (award_challenge, ["--set-stage=1", "--set-stage-type=0"]),
    "award_library": (award_library, ["--set-stage=1", "--set-stage-type=0"]),
    "award_boss": (award_boss, ["--set-stage=1", "--set-stage-type=0"]),
    "award_angel": (award_angel, ["--set-stage=1", "--set-stage-type=0"]),
    # the boss awards that leave the boss's own collectible while the run's History lacks it
    # (Gish, Steven, C.H.A.D., the Headless Horseman, Conquest; Steven's Random(6) picks
    # Little Steven or Steven)
    "award-gish": (lambda g, t, f, r: award_room(g, t, f, r, 5, 0x13), ["--set-stage=1",
        "--set-stage-type=0"]),
    "award-steven": (lambda g, t, f, r: award_room(g, t, f, r, 5, 0x14), ["--set-stage=1",
        "--set-stage-type=0"]),
    "award-chad": (lambda g, t, f, r: award_room(g, t, f, r, 5, 0x15), ["--set-stage=1",
        "--set-stage-type=0"]),
    "award-horseman": (lambda g, t, f, r: award_room(g, t, f, r, 5, 0x16), ["--set-stage=1",
        "--set-stage-type=0"]),
    "award-conquest": (lambda g, t, f, r: award_room(g, t, f, r, 5, 0x26), ["--set-stage=1",
        "--set-stage-type=0"]),
    "walkthrough1": (walkthrough, ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-lroom": (lroom_camp, ["--set-stage=1", "--set-stage-type=0"]),
    # Robo-Baby 2.0 (267) camping in the floor's first L room (enemies at full health): its
    # technology beams end at the L's notch (Entity_Laser::CalculateEndPoint's L cut)
    "walkthrough-lroom-lasers": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 267,
        camp=first_l_room, onehit=False, bits=64 | 256),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-fire-mind": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 257),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Toxic Shock (350): every room's enemies are poisoned on its first frame, and each
    # dying one leaves green creep (1000.53)
    "walkthrough-toxic-shock": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 350),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Taurus (299): a first visit's effect ramps the speed up while the room holds enemies;
    # at 2 the charge (180 frames) rams them for 40, breaks the grid ahead, holds the shots
    # and flashes (its tints drawn from the MT); no one-hit kills, so the rooms last
    "walkthrough-taurus": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 299,
        onehit=False, bits=2), ["--set-stage=1", "--set-stage-type=0"]),
    # Zodiac (392): the floor's pick (its stage seed's Random(12) over the twelve zodiac items)
    # acts as held: stats and tear flags, Gemini's familiar, Aquarius' creep, Cancer's and
    # Virgo's hits, Aries' and Taurus' contact; the walkthrough's later floors pick again
    # (TriggerNewStage evaluates every block)
    "items-zodiac": (lambda g, t, f, r: items_walk(g, t, f, r, [392], bits=2 | 16 | 64,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-zodiac": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 392,
        onehit=False, bits=2 | 16 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    # Kidney Stone (440): 450 + Random(15) * 30 updates after the pickup it starts charging
    # (a held shot builds 30, 60 or 90 updates); releasing it full fires the stone (variant
    # 0x16, five times the damage, spectral and piercing) and a 90-update burst whose fire
    # delay starts at 0 and whose aim holds; no one-hit kills, so the shooting lasts
    "walkthrough-kidney-stone": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 440,
        onehit=False, bits=2 | 4), ["--set-stage=1", "--set-stage-type=0"]),
    # Louse (trinket 70): in an uncleared room, a blue spider on its 900th frames one time in
    # two (its 1800th always); no one-hit kills, so the rooms stay uncleared longer
    "walkthrough-louse": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 70,
        onehit=False, bits=64), ["--set-stage=1", "--set-stage-type=0"]),
    # the Locusts of War (113), Pestilence (114), Famine (115), Death (116) and Conquest (117):
    # each first visit of an uncleared room sends out a locust (a blue fly of SubType 1-5;
    # Conquest Random(4) + 1 of them on its trinket RNG) whose hit also blasts, poisons, slows
    # or hits again; no one-hit kills, so the rooms last
    "walkthrough-locust-war": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 113,
        onehit=False, bits=64), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-locust-pestilence": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 114,
        onehit=False, bits=64), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-locust-famine": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 115,
        onehit=False, bits=64), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-locust-death": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 116,
        onehit=False, bits=64), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-locust-conquest": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 117,
        onehit=False, bits=64), ["--set-stage=1", "--set-stage-type=0"]),
    # Liberty Cap (trinket 32): each room's entry, one time in four, adds the effect of a
    # mushroom (The Compass, Mini Mush, Odd Mushroom Thick or Thin) for the room: the stats
    # come and go with the rooms
    "walkthrough-liberty-cap": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 32),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Bloody (49), Burnt (50), Flat (51) and Counterfeit (52) Penny: a coin's pickup rolls a
    # half heart, a bomb, a key or a coin more on the trinket's RNG; Butt Penny (24) farts,
    # Rotten Penny (126) sends a blue fly
    "items-bloody-penny": (lambda g, t, f, r: items_trinket_coins(g, t, f, r, 49),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-burnt-penny": (lambda g, t, f, r: items_trinket_coins(g, t, f, r, 50),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-flat-penny": (lambda g, t, f, r: items_trinket_coins(g, t, f, r, 51),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-counterfeit-penny": (lambda g, t, f, r: items_trinket_coins(g, t, f, r, 52),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-butt-penny": (lambda g, t, f, r: items_trinket_coins(g, t, f, r, 24),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-rotten-penny": (lambda g, t, f, r: items_trinket_coins(g, t, f, r, 126),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Samson's Lock (trinket 58): each kill adds its half-point damage effect one time in 15
    # (at luck 0), for the rest of the room
    "walkthrough-samsons-lock": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 58),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Maggy's Faith (trinket 55): the walk descends, and the next floor's TriggerNewStage adds
    # an eternal heart
    "walkthrough-maggys-faith": (lambda g, t, f, r: walkthrough_trinket(g, t, f, r, 55,
        descend=True), ["--set-stage=1", "--set-stage-type=0"]),
    # Dog Tooth (445): entering a room beside an unvisited secret room (or over a
    # crawlspace rock) queues its howl (the player's delayed voice)
    "walkthrough-dog-tooth": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 445),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Juicy Sack (266) over a floor: every cleared room throws one or two blue spiders
    "walkthrough-juicy-sack": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 266, bits=64),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-leo-rocks": (lambda g, t, f, r: items_crush(g, t, f, r, 302),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-thighs-rocks": (lambda g, t, f, r: items_crush(g, t, f, r, 314),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-holy-mantle": (lambda g, t, f, r: items_hurt(g, t, f, r, [313]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-scapular": (lambda g, t, f, r: items_hurt(g, t, f, r, [142], hearts=5),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-cancer": (lambda g, t, f, r: items_hurt(g, t, f, r, [301]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-virgo": (lambda g, t, f, r: items_hurt(g, t, f, r, [303]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-bloody-lust": (lambda g, t, f, r: items_hurt(g, t, f, r, [157]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-stop-watch": (lambda g, t, f, r: items_hurt(g, t, f, r, [232]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-hurt-blind-rage": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (81,)),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Swallowed Penny (trinket 1): every hit flings a penny in a random direction
    "trinket-hurt-swallowed-penny": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (1,),
        bits=2 | 8 | 32 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-hurt-fish-head": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (29,)),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Monkey Paw (trinket 20): at half a heart or less each hit drops a black heart, the
    # third breaking it
    "trinket-hurt-monkey-paw": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (20,),
        hearts=5, bits=2 | 8 | 32 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    # Wish Bone (104) and Bag Lunch (105): one hit in 50 drops a collectible (Lunch) and
    # breaks the trinket; Finger Bone (128): one hit in 50 adds a bone heart
    "trinket-hurt-wish-bone": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (104,),
        bits=2 | 8 | 32 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-hurt-bag-lunch": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (105,),
        bits=2 | 8 | 32 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-hurt-finger-bone": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (128,)),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Wooden Cross (121): Holy Mantle's shield once per floor (the broken shield sets level
    # state flag 15, so the room's next entries add none)
    "trinket-hurt-wooden-cross": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (121,)),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Walnut (108): the player's own bombs crack it one blast in three, dropping a trinket,
    # a heart, a key and a coin
    "trinket-walnut-bombs": (trinket_walnut_bombs, ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-meconium-poops": (trinket_meconium_poops,
        ["--set-stage=1", "--set-stage-type=0"]),
    # Umbilical Cord (33): at half a heart a hit adds Little Steven's effect (its familiar for
    # the room) unless it is on
    "trinket-hurt-umbilical-cord": (lambda g, t, f, r: items_hurt(g, t, f, r, [], (33,),
        hearts=5, bits=2 | 8 | 32 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    # Black Tooth (95): one shot in 33 is a poisonous black tooth
    "trinket-black-tooth": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 95),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Isaac's Head (54): its familiar (0xc) off the trinket's RNG; Eve's Bird Foot (60): a kill
    # one time in 20 (Luck 2.5 a point off) adds its effect, a dead bird (0xf) for the room
    "trinket-isaacs-head": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 54,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "trinket-eves-bird-foot": (lambda g, t, f, r: items_trinket_walk(g, t, f, r, 60,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-holy-mantle": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 313),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-scapular": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 142),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-stop-watch": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 232),
        ["--set-stage=1", "--set-stage-type=0"]),
    "pills-virgo": (lambda g, t, f, r: pills(g, t, f, r, 1, 303),
        ["--set-stage=1", "--set-stage-type=0"]),
    "pills-virgo-health": (lambda g, t, f, r: pills(g, t, f, r, 6, 303),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-curse-tower": (lambda g, t, f, r: items_hurt(g, t, f, r, [371]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # The Black Bean's fart at each hit (with Ghost Pepper a red candle flame too) and Cone
    # Head's one hit in five shrugged off
    "items-hurt-black-bean": (lambda g, t, f, r: items_hurt(g, t, f, r, [180]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-black-bean-pepper": (lambda g, t, f, r: items_hurt(g, t, f, r, [180, 495]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-cone-head": (lambda g, t, f, r: items_hurt(g, t, f, r, [457]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-lusty-blood": (lambda g, t, f, r: items_walk(g, t, f, r, [411]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-whore": (lambda g, t, f, r: items_hurt(g, t, f, r, [122], hearts=5),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-crown-light": (lambda g, t, f, r: items_walk(g, t, f, r, [415]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # The Small Rock (90): its stats and blood tears; Big Fan (279): the layer-1 orbital at a
    # third of the speed, its contact damage and the shots it blocks
    "items-small-rock": (lambda g, t, f, r: items_walk(g, t, f, r, [90]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-big-fan": (lambda g, t, f, r: items_given(g, t, f, r, [279], foe_types=(14, 10),
        bits=2 | 8 | 64), ["--set-stage=1", "--set-stage-type=0"]),
    # The Soul (335): the enemies and shots within 80 of the player pushed off it
    "items-hurt-the-soul": (lambda g, t, f, r: items_hurt(g, t, f, r, [335]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Infamy (242): half the shots blocked on the player and (with the Punching Bag, 281)
    # on the bag, by opposite Random(2) outcomes
    "items-hurt-infamy": (lambda g, t, f, r: items_hurt(g, t, f, r, [242]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-infamy-bag": (lambda g, t, f, r: items_hurt(g, t, f, r, [242, 281],
        bits=2 | 8 | 64 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    # Habit (156) charging an empty D6 (105) a bar per hit; Fanny Pack (204) dropping a
    # heart, coin, key or bomb on half the hits
    "items-hurt-habit": (lambda g, t, f, r: items_hurt(g, t, f, r, [105, 156]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-fanny-pack": (lambda g, t, f, r: items_hurt(g, t, f, r, [204],
        bits=2 | 8 | 32 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-crown-light": (lambda g, t, f, r: items_hurt(g, t, f, r, [415]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-dark-prince": (lambda g, t, f, r: items_hurt(g, t, f, r, [442], hearts=4),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-purity": (lambda g, t, f, r: items_walk(g, t, f, r, [407]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-purity": (lambda g, t, f, r: items_hurt(g, t, f, r, [407]),
        ["--set-stage=1", "--set-stage-type=0"]),
    "items-hurt-empty-vessel": (lambda g, t, f, r: items_hurt(g, t, f, r, [409], hearts=6,
        soul=4), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-camo": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 497),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-xray": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 76),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-empty-vessel": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 409,
        'Isaac.ExecuteCommand("debug 3") p:AddSoulHearts(6) p:AddHearts(-6)'),
        ["--set-stage=1", "--set-stage-type=0"]),
    # the bags' room-clear drops (Entity_Familiar::TriggerRoomClear) in a floor walk, and
    # the active item's room-clear charge from an emptied D6
    "walkthrough-sack-of-pennies": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 94),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-little-chad": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 96),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Entity_Familiar::TriggerNewRoom's walk to a random spot for the Punching Bag and
    # Sissy Longlegs (and her blue spiders in the rooms with enemies)
    "walkthrough-punching-bag": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 281),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-sissy-longlegs": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 280),
        ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-charge": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 105,
        "p:DischargeActiveItem()"), ["--set-stage=1", "--set-stage-type=0"]),
    # Hairpin (trinket 120): the boss room's first frame fully charges the discharged D6
    "walkthrough-hairpin": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 105,
        "p:DischargeActiveItem() p:AddTrinket(120)"), ["--set-stage=1", "--set-stage-type=0"]),
    # and through many clears of the start room
    "clears-bomb-bag": (lambda g, t, f, r: familiar_clears(g, t, f, r, 131),
        ["--set-stage=1", "--set-stage-type=0"]),
    "clears-relic": (lambda g, t, f, r: familiar_clears(g, t, f, r, 98),
        ["--set-stage=1", "--set-stage-type=0"]),
    "clears-mystery-sack": (lambda g, t, f, r: familiar_clears(g, t, f, r, 271),
        ["--set-stage=1", "--set-stage-type=0"]),
    "clears-lil-chest": (lambda g, t, f, r: familiar_clears(g, t, f, r, 362),
        ["--set-stage=1", "--set-stage-type=0"]),
    "clears-rune-bag": (lambda g, t, f, r: familiar_clears(g, t, f, r, 389),
        ["--set-stage=1", "--set-stage-type=0"]),
    "clears-acid-baby": (lambda g, t, f, r: familiar_clears(g, t, f, r, 491),
        ["--set-stage=1", "--set-stage-type=0"]),
    "clears-sack-of-sacks": (lambda g, t, f, r: familiar_clears(g, t, f, r, 500),
        ["--set-stage=1", "--set-stage-type=0"]),
    "clears-charge": (lambda g, t, f, r: familiar_clears(g, t, f, r, 105,
        "p:DischargeActiveItem()"), ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough-spelunker": (lambda g, t, f, r: walkthrough_item(g, t, f, r, 91),
        ["--set-stage=1", "--set-stage-type=0"]),
    "floors1": (floors, ["--set-stage=1", "--set-stage-type=0"]),
    "maze": (maze, ["--set-stage=1", "--set-stage-type=0"]),
    "mazewalk": (lambda g, t, f, r: walkthrough(g, t, f, r, curse=0x20),
        ["--set-stage=1", "--set-stage-type=0"]),
    "secretbomb": (secretbomb, ["--set-stage=1", "--set-stage-type=0"]),
    "doorblast": (doorblast, ["--set-stage=1", "--set-stage-type=0"]),
    "walkthrough2": (walkthrough, ["--set-stage=2", "--set-stage-type=0"]),
    # without debug 3 the enemies' hits cost red hearts (Level/Room::SetRedHeartDamage) and
    # the boss room's clear rolls the devil room chance (Room::TrySpawnDevilRoomDoor)
    "devilroll": (lambda g, t, f, r: walkthrough(g, t, f, r, godmode=False),
        ["--set-stage=2", "--set-stage-type=0"]),
    "devil-room": (devil_room, ["--set-stage=2", "--set-stage-type=0"]),
    "angel-room": (lambda g, t, f, r: devil_room(g, t, f, r, True),
        ["--set-stage=2", "--set-stage-type=0"]),
    "walkthrough3": (walkthrough, ["--set-stage=3", "--set-stage-type=0"]),
    "walkthrough4": (walkthrough, ["--set-stage=4", "--set-stage-type=0"]),
    "walkthrough5": (walkthrough, ["--set-stage=5", "--set-stage-type=0"]),
    "walkthrough6": (walkthrough, ["--set-stage=6", "--set-stage-type=0"]),
    "floor-transition": (floor_transition, ["--set-stage=1", "--set-stage-type=0"]),
    "floor-transition-direct": (floor_transition_direct, ["--set-stage=1", "--set-stage-type=0"]),
    "gapers": (gapers, ["--set-stage=1", "--set-stage-type=0"]),
    "water-enemies": (lambda g, t, f, r: boss_fight(g, t, f, r,
        [(10, 0, 0, 250, 200), (10, 0, 0, 390, 360)], (10,)),
        ["--set-stage=3", "--set-stage-type=2"]),
    "hives": (hives, ["--set-stage=1", "--set-stage-type=0"]),
    "leapers": (leapers, ["--set-stage=1", "--set-stage-type=0"]),
    "spiders": (spiders, ["--set-stage=1", "--set-stage-type=0"]),
    "maggots": (maggots, ["--set-stage=1", "--set-stage-type=0"]),
    "maggot": (maggot, ["--set-stage=1", "--set-stage-type=0"]),
    "chargers": (chargers, ["--set-stage=1", "--set-stage-type=0"]),
    "leeches": (leeches, ["--set-stage=1", "--set-stage-type=0"]),
    "spittingmaggots": (spittingmaggots, ["--set-stage=1", "--set-stage-type=0"]),
    "pickups": (pickups, ["--set-stage=1", "--set-stage-type=0"]),
    "pickups-money-power": (lambda g, t, f, r: pickups_item(g, t, f, r, 109),
        ["--set-stage=1", "--set-stage-type=0"]),
    "pickups-phd": (lambda g, t, f, r: pickups_item(g, t, f, r, 75),
        ["--set-stage=1", "--set-stage-type=0"]),
    "pickups-random": (random_pickups, ["--set-stage=1", "--set-stage-type=0"]),
    "pickups-pedestal-grid": (pedestal_grid, ["--set-stage=1", "--set-stage-type=0"]),
    "pedestal": (pedestal, ["--set-stage=1", "--set-stage-type=0"]),
    "lucky-penny": (lucky_penny, ["--set-stage=1", "--set-stage-type=0"]),
    "pile": (pile, ["--set-stage=1", "--set-stage-type=0"]),
    "levels": (levels, ["--set-stage=1", "--set-stage-type=0"]),
    "shoot": (shoot, ["--set-stage=1", "--set-stage-type=0"]),
    "flies": (flies, ["--set-stage=1", "--set-stage-type=0"]),
    "pooters": (pooters, ["--set-stage=1", "--set-stage-type=0"]),
    "fliers": (fliers, ["--set-stage=1", "--set-stage-type=0"]),
    "crawlers": (crawlers, ["--set-stage=1", "--set-stage-type=0"]),
    "items": (items, ["--set-stage=1", "--set-stage-type=0"]),
    "items-active": (items_active, ["--set-stage=1", "--set-stage-type=0"]),
    "items-use": (items_use, ["--set-stage=1", "--set-stage-type=0"]),
    "items-yum-heart": (items_yum_heart, ["--set-stage=1", "--set-stage-type=0"]),
    "items-guppys-paw": (items_guppys_paw, ["--set-stage=1", "--set-stage-type=0"]),
    "items-necronomicon": (items_necronomicon, ["--set-stage=1", "--set-stage-type=0"]),
    "items-mr-boom": (items_mr_boom, ["--set-stage=1", "--set-stage-type=0"]),
    "items-box-of-spiders": (items_box_of_spiders, ["--set-stage=1", "--set-stage-type=0"]),
    "items-virus": (items_virus, ["--set-stage=1", "--set-stage-type=0"]),
    "items-lucky-foot": (items_lucky_foot, ["--set-stage=1", "--set-stage-type=0"]),
    "items-moms-eye": (items_moms_eye, ["--set-stage=1", "--set-stage-type=0"]),
    "items-vampire": (items_vampire, ["--set-stage=1", "--set-stage-type=0"]),
    "items-lucky-award": (items_lucky_award, ["--set-stage=1", "--set-stage-type=0"]),
    "items-restore": (items_restore, ["--set-stage=1", "--set-stage-type=0"]),
    "slots-restore": (slots_restore, ["--set-stage=1", "--set-stage-type=0"]),
    "familiars": (familiars, ["--set-stage=1", "--set-stage-type=0"]),
    "items-pierce": (itemptr("pierce"), ["--set-stage=1", "--set-stage-type=0"]),
    "items-homing": (itemptr("homing"), ["--set-stage=1", "--set-stage-type=0"]),
    "items-spectral": (itemptr("spectral"), ["--set-stage=1", "--set-stage-type=0"]),
    "items-poison": (itemptr("poison"), ["--set-stage=1", "--set-stage-type=0"]),
    "items-split": (itemptr("split"), ["--set-stage=1", "--set-stage-type=0"]),
    "items-bounce": (itemptr("bounce"), ["--set-stage=1", "--set-stage-type=0"]),
    "items-persist": (itemptr("persist"), ["--set-stage=1", "--set-stage-type=0"]),
    "items-grow": (itemptr("grow"), ["--set-stage=1", "--set-stage-type=0"]),
    "squirts": (squirts, ["--set-stage=1", "--set-stage-type=0"]),
    "dank-squirts": (lambda g, t, f, r: squirts(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "maws": (maws, ["--set-stage=1", "--set-stage-type=0"]),
    "maws-eternal": (lambda g, t, f, r: maws(g, t, f, r, (2,)),
        ["--set-stage=1", "--set-stage-type=0"]),
    "mr-maws": (mr_maws, ["--set-stage=1", "--set-stage-type=0"]),
    "hangers": (hangers, ["--set-stage=1", "--set-stage-type=0"]),
    "fat-sacks": (fat_sacks, ["--set-stage=1", "--set-stage-type=0"]),
    "blue-boils": (blue_boils, ["--set-stage=1", "--set-stage-type=0"]),
    "bombs": (bombs, ["--set-stage=1", "--set-stage-type=0"]),
    "tnt-drops": (tnt_drops, ["--set-stage=1", "--set-stage-type=0"]),
    "golden-hearts": (golden_hearts, ["--set-stage=1", "--set-stage-type=0"]),
    "items-brittle-bones": (brittle_bones, ["--set-stage=1", "--set-stage-type=0"]),
    "items-sulfuric-acid": (sulfuric_acid, ["--set-stage=1", "--set-stage-type=0"]),
    # Sulfuric Acid (463) among gapers: the acid tears also hit enemies (the flag only acts
    # where a tear dies on a grid)
    "items-sulfuric-acid-foes": (lambda g, t, f, r: items_walk(g, t, f, r, [463], bits=2 | 4,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-midas-touch": (midas_touch, ["--set-stage=1", "--set-stage-type=0"]),
    # Varicose Veins (452): every hit fires Tammy's Head's ring of tears
    "items-varicose-veins": (lambda g, t, f, r: items_hurt(g, t, f, r, [452]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # Large Zit (502): a firing frame on the 30th sprays white creep and a slowing tear along
    # the shot one time in three, every hit does so in a random direction
    "items-large-zit": (lambda g, t, f, r: items_walk(g, t, f, r, [502], bits=2 | 4 | 16,
        foe_types=(10, 10)), ["--set-stage=1", "--set-stage-type=0"]),
    "items-large-zit-hurt": (lambda g, t, f, r: items_hurt(g, t, f, r, [502],
        bits=2 | 4 | 8 | 16 | 128), ["--set-stage=1", "--set-stage-type=0"]),
    # Bozo (513): each hit's rainbow poop roll, every fifth frame's fear/charm rolls
    "items-bozo": (lambda g, t, f, r: items_hurt(g, t, f, r, [513]),
        ["--set-stage=1", "--set-stage-type=0"]),
    # 3 Dollar Bill (191): a random item's effect on every 180th room frame
    "items-3-dollar-bill": (lambda g, t, f, r: items_walk(g, t, f, r, [191], bits=8 | 16),
        ["--set-stage=1", "--set-stage-type=0"]),
    "fistula-bosses": (fistula_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "fistula-zero-bosses": (fistula_zero_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "teratoma-bosses": (teratoma_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "darkone-bosses": (darkone_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "megamaw-bosses": (megamaw_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "megamaw-bosses-2": (lambda g, t, f, r: megamaw_bosses(g, t, f, r, 2),
        ["--set-stage=1", "--set-stage-type=0"]),
    "polycephalus-bosses": (polycephalus_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "polycephalus-bosses-2": (lambda g, t, f, r: polycephalus_bosses(g, t, f, r, 269, 2),
        ["--set-stage=1", "--set-stage-type=0"]),
    "stain-bosses": (lambda g, t, f, r: polycephalus_bosses(g, t, f, r, 401, 0),
        ["--set-stage=1", "--set-stage-type=0"]),
    "stain-bosses-1": (lambda g, t, f, r: polycephalus_bosses(g, t, f, r, 401, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "hollow-bosses": (hollow_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "ovum-bosses": (ovum_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "larryjr-bosses": (larryjr_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "gemini-bosses": (gemini_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "megafatty-bosses": (megafatty_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "haunt-bosses": (lambda g, t, f, r: haunt_bosses(g, t, f, r, 0),
        ["--set-stage=1", "--set-stage-type=0"]),
    "haunt-black-bosses": (lambda g, t, f, r: haunt_bosses(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "haunt-pink-bosses": (lambda g, t, f, r: haunt_bosses(g, t, f, r, 2, 0, 169),
        ["--set-stage=1", "--set-stage-type=0"]),
    "haunt-polyphemus-bosses": (lambda g, t, f, r: haunt_bosses(g, t, f, r, 0, 0, 169),
        ["--set-stage=1", "--set-stage-type=0"]),
    "lil-haunts": (lil_haunts, ["--set-stage=1", "--set-stage-type=0"]),
    "lil-haunt-orphan": (lil_haunt_orphan, ["--set-stage=1", "--set-stage-type=0"]),
    "dinglepoop-bosses": (dinglepoop_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "duke-bosses": (duke_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "duke0-bosses": (duke0_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "duke1-bosses": (duke1_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "husk-bosses": (husk_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "husk-bosses-1": (lambda g, t, f, r: husk_bosses(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "husk-bosses-2": (lambda g, t, f, r: husk_bosses(g, t, f, r, 2),
        ["--set-stage=1", "--set-stage-type=0"]),
    "forsaken-bosses": (forsaken_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "forsaken-bosses-1": (lambda g, t, f, r: forsaken_bosses(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "bighorn-bosses": (bighorn_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "bighorn-bombs-bosses": (lambda g, t, f, r: bighorn_bosses(g, t, f, r, 60),
        ["--set-stage=1", "--set-stage-type=0"]),
    "famine-bosses": (famine_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "pestilence-bosses": (pestilence_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "pestilence-bosses-1": (lambda g, t, f, r: pestilence_bosses(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "widow-bosses": (widow_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "pin-bosses": (pin_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "scolex-bosses": (scolex_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "frail-bosses": (frail_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "frail-bosses-1": (lambda g, t, f, r: frail_bosses(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "dingle-bosses": (dingle_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "dangle-bosses": (dangle_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "dingle-champion-bosses": (dingle_champion_bosses,
        ["--set-stage=1", "--set-stage-type=0"]),
    "turdlings-bosses": (turdlings_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "gurglings-troll-bosses": (gurglings_troll_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "peep-bosses": (peep_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "peep-bosses-1": (lambda g, t, f, r: peep_bosses(g, t, f, r, 0, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "bloat-bosses": (lambda g, t, f, r: peep_bosses(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "bloat-bosses-1": (lambda g, t, f, r: peep_bosses(g, t, f, r, 1, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "blue-gapers": (blue_gapers, ["--set-stage=1", "--set-stage-type=0"]),
    "blisters": (blisters, ["--set-stage=1", "--set-stage-type=0"]),
    "black-bonies": (black_bonies, ["--set-stage=1", "--set-stage-type=0"]),
    "deaths-heads": (deaths_heads, ["--set-stage=1", "--set-stage-type=0"]),
    "gurglings-plain": (gurglings_plain, ["--set-stage=1", "--set-stage-type=0"]),
    "mr-mines": (mr_mines, ["--set-stage=3", "--set-stage-type=0"]),
    "mr-mines-flooded": (lambda g, t, f, r: mr_mines(g, t, f, r, False),
        ["--set-stage=3", "--set-stage-type=2"]),
    "mr-mines-no-pits": (lambda g, t, f, r: mr_mines(g, t, f, r, True, False),
        ["--set-stage=3", "--set-stage-type=0"]),
    "mr-mines-weak": (lambda g, t, f, r: mr_mines(g, t, f, r, hp=6),
        ["--set-stage=3", "--set-stage-type=0"]),
    "mr-mine-bridge": (mr_mine_bridge, ["--set-stage=3", "--set-stage-type=0"]),
    "tumors": (tumors, ["--set-stage=3", "--set-stage-type=0"]),
    "psy-tumors": (lambda g, t, f, r: tumors(g, t, f, r, 253, 2),
        ["--set-stage=3", "--set-stage-type=0"]),
    "lust-bosses": (lust_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "envy-bosses": (envy_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "sloth-bosses": (sloth_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "gluttony-bosses": (gluttony_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "horseman-bosses": (horseman_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "blastocyst-bosses": (blastocyst_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "ragman-bosses": (ragman_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "ragman-revive": (ragman_revive, ["--set-stage=1", "--set-stage-type=0"]),
    "ragmega-bosses": (ragmega_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "ragmega-long": (lambda g, t, f, r: ragmega_bosses(g, t, f, r, 300),
        ["--set-stage=1", "--set-stage-type=0"]),
    "ringflies": (ringflies, ["--set-stage=1", "--set-stage-type=0"]),
    "littlehorn-bosses": (littlehorn_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "gurdy-bosses": (gurdy_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "chub-bosses": (chub_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "chub-bosses-1": (lambda g, t, f, r: chub_bosses(g, t, f, r, 0, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "chad-bosses": (lambda g, t, f, r: chub_bosses(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "chad-bosses-1": (lambda g, t, f, r: chub_bosses(g, t, f, r, 1, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "carrion-queen-bosses": (lambda g, t, f, r: chub_bosses(g, t, f, r, 2),
        ["--set-stage=1", "--set-stage-type=0"]),
    "carrion-queen-bosses-1": (lambda g, t, f, r: chub_bosses(g, t, f, r, 2, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "monstro2-bosses": (monstro2_bosses, ["--set-stage=1", "--set-stage-type=0"]),
    "monstros": (monstros, ["--set-stage=1", "--set-stage-type=0"]),
    "gurdies": (gurdies, ["--set-stage=1", "--set-stage-type=0"]),
    "worms": (worms, ["--set-stage=1", "--set-stage-type=0"]),
    "grubs": (grubs, ["--set-stage=1", "--set-stage-type=0"]),
    "swarms": (swarms, ["--set-stage=1", "--set-stage-type=0"]),
    "waves": (waves, ["--set-stage=1", "--set-stage-type=0"]),
    "hoppers": (hoppers, ["--set-stage=1", "--set-stage-type=0"]),
    "boomflies": (boomflies, ["--set-stage=1", "--set-stage-type=0"]),
    "hosts": (hosts, ["--set-stage=1", "--set-stage-type=0"]),
    "blackmaw": (blackmaw, ["--set-stage=1", "--set-stage-type=0"]),
    "globins": (globins, ["--set-stage=1", "--set-stage-type=0"]),
    "boils": (boils, ["--set-stage=1", "--set-stage-type=0"]),
    "brains": (brains, ["--set-stage=1", "--set-stage-type=0"]),
    "knights": (knights, ["--set-stage=1", "--set-stage-type=0"]),
    "pokys": (pokys, ["--set-stage=1", "--set-stage-type=0"]),
    "parabites": (parabites, ["--set-stage=1", "--set-stage-type=0"]),
    "freds": (freds, ["--set-stage=1", "--set-stage-type=0"]),
    "walkingboils": (walkingboils, ["--set-stage=1", "--set-stage-type=0"]),
    "longlegs": (longlegs, ["--set-stage=1", "--set-stage-type=0"]),
    "mobilehosts": (mobilehosts, ["--set-stage=1", "--set-stage-type=0"]),
    "chargervariants": (chargervariants, ["--set-stage=1", "--set-stage-type=0"]),
    "jumpingspiders": (jumpingspiders, ["--set-stage=1", "--set-stage-type=0"]),
    "laser": (laser, ["--set-stage=1", "--set-stage-type=0"]),
    "bonys": (bonys, ["--set-stage=1", "--set-stage-type=0"]),
    "wallcreeps": (wallcreeps, ["--set-stage=1", "--set-stage-type=0"]),
    "embryos": (embryos, ["--set-stage=1", "--set-stage-type=0"]),
    "dukies": (dukies, ["--set-stage=1", "--set-stage-type=0"]),
    "oneteeth": (oneteeth, ["--set-stage=1", "--set-stage-type=0"]),
    "mushrooms": (mushrooms, ["--set-stage=1", "--set-stage-type=0"]),
    "trollbombs": (trollbombs, ["--set-stage=1", "--set-stage-type=0"]),
    "poops_trinket": (poops_trinket, ["--set-stage=1", "--set-stage-type=0"]),
    # Entity_Slot (6) variants 1-10, then the same with an exploded slot
    "slotmachine": (lambda g, t, f, r: slot_variant(g, t, f, r, 1),
        ["--set-stage=1", "--set-stage-type=0"]),
    "blooddonation": (lambda g, t, f, r: slot_variant(g, t, f, r, 2),
        ["--set-stage=1", "--set-stage-type=0"]),
    "fortuneteller": (lambda g, t, f, r: slot_variant(g, t, f, r, 3),
        ["--set-stage=1", "--set-stage-type=0"]),
    "beggar": (lambda g, t, f, r: slot_variant(g, t, f, r, 4),
        ["--set-stage=1", "--set-stage-type=0"]),
    "devilbeggar": (lambda g, t, f, r: slot_variant(g, t, f, r, 5),
        ["--set-stage=1", "--set-stage-type=0"]),
    "shellgame": (lambda g, t, f, r: slot_variant(g, t, f, r, 6),
        ["--set-stage=1", "--set-stage-type=0"]),
    "keymaster": (lambda g, t, f, r: slot_variant(g, t, f, r, 7),
        ["--set-stage=1", "--set-stage-type=0"]),
    "donationmachine": (lambda g, t, f, r: slot_variant(g, t, f, r, 8),
        ["--set-stage=1", "--set-stage-type=0"]),
    "bomb_bum": (lambda g, t, f, r: slot_variant(g, t, f, r, 9),
        ["--set-stage=1", "--set-stage-type=0"]),
    "restockmachine": (lambda g, t, f, r: slot_variant(g, t, f, r, 10),
        ["--set-stage=1", "--set-stage-type=0"]),
    "slotmachine_blast": (lambda g, t, f, r: slot_variant(g, t, f, r, 1, coins=0,
        explode=70), ["--set-stage=1", "--set-stage-type=0"]),
    "beggar_blast": (lambda g, t, f, r: slot_variant(g, t, f, r, 4, coins=0,
        explode=70), ["--set-stage=1", "--set-stage-type=0"]),
    "championsab": (champions_ab, ["--set-stage=1", "--set-stage-type=0"]),
    "championsfade": (champions_fade, ["--set-stage=1", "--set-stage-type=0"]),
    "championsdie": (champions_die, ["--set-stage=1", "--set-stage-type=0"]),
    "champions-pills": (champions_pills, ["--set-stage=1", "--set-stage-type=0"]),
    "champions-eternal": (champions_eternal, ["--set-stage=1", "--set-stage-type=0"]),
    "champions-invincible": (champions_invincible, ["--set-stage=5", "--set-stage-type=0"])}

SCENARIOS["items-ghost-pepper"] = (
    lambda g, t, f, r: items_walk(g, t, f, r, [495]),
    ["--set-stage=1", "--set-stage-type=0"])
SCENARIOS["items-ghost-pepper-given"] = (
    lambda g, t, f, r: items_pickup_given(g, t, f, r, 495),
    ["--set-stage=1", "--set-stage-type=0"])

for _name, _item in (("marbles", 538), ("polydactyly", 454), ("belly-button", 458)):
    for _given in (False, True):
        SCENARIOS["items-" + _name + ("-given" if _given else "")] = (
            lambda g, t, f, r, item=_item, given=_given: items_slots(g, t, f, r, item, given),
            ["--set-stage=1", "--set-stage-type=0"])
SCENARIOS["items-marbles-gulp"] = (items_marbles_gulp,
    ["--set-stage=1", "--set-stage-type=0"])


def card_use(g, t, frames, card, empty=False):
    resources = ("p:AddBombs(-99) p:AddCoins(-99) p:AddKeys(-99)" if empty else
        "p:AddBombs(3) p:AddCoins(4) p:AddKeys(5) p:AddHearts(-3)")
    g.lua("local p = Isaac.GetPlayer(0) p:AddCard(%d) %s return 1" % (card, resources))
    g.reply(["sync %d" % (1 | 2 | 4 | 8 | 16 | 32 | 1024 | 2048)])
    n, held = 0, 0
    while n < frames:
        kind, args = g.sync()
        if kind == "F":
            n += 1
            held = 1024 if n == 3 else 0
        record_sync(g, t, kind, args, held)
        g.reply(["held %d" % held])


for _card in (6, 7, 9, 11, 15, *range(0x17, 0x1b)):
    SCENARIOS["card-%d" % _card] = (
        lambda g, t, f, r, card=_card: card_use(g, t, f, card),
        ["--set-stage=1", "--set-stage-type=0"])
for _card in range(0x17, 0x1a):
    SCENARIOS["card-empty-%d" % _card] = (
        lambda g, t, f, r, card=_card: card_use(g, t, f, card, True),
        ["--set-stage=1", "--set-stage-type=0"])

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
    t.close()
    print("%d records -> %s" % (t.n, a.out))
