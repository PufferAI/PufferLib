#!/usr/bin/env python3
# Generates build/isaac/isaac_data.h, the game data tables isaac.h compiles in, from the
# installed game's unpacked resources (tools/ResourceExtractor output):
#
#   python3 ocean/isaac/gen_data.py [RESOURCES_DIR] [OUT]
#
# Numbers become float32 the way the game reads them, (float)strtod(text), and are
# written as hex floats so the C compiler cannot round them differently. The output is
# game data: it lives in build/ (git-ignored), never in the repo.
import os, re, struct, sys
import isaac_data

RES = os.path.expanduser("~/.cache/isaac-decomp/abp/extracted/resources")


def f32(v):
    x = struct.unpack("<f", struct.pack("<f", float(v)))[0]
    return "%sf" % x.hex() if x != 0 else "0.0f"


def ident(prefix, names):
    # C identifiers for game strings (case kept: the game compares them with strcmp)
    out, used = {}, set()
    for n in sorted(names):
        base = prefix + re.sub(r"[^0-9A-Za-z]", "_", n)
        c, k = base, 2
        while c in used:
            c, k = "%s_%d" % (base, k), k + 1
        used.add(c)
        out[n] = c
    return out


def anm2_file(e, data):
    path = e.get("anm2path", "")
    return path.replace("\\", "/").lower() if isinstance(path, str) and path else None


GIB_BITS = {"blood": 1, "bone": 2, "gut": 4, "eye": 8, "large": 0x10, "poop": 0x20,
    "worm": 0x40, "rock": 0x80}


def gibs(e):
    # <gibs amount=.. blood=1 ...>: (amount, flag bits as EntityConfig::Load sets them)
    g = next(c["attributes"] for c in e["children"] if c["tag"] == "gibs")
    return g.get("amount", 0), sum(b for k, b in GIB_BITS.items() if g.get(k, 0) == 1)


def shadow(e):
    # shadowSize parses as an integer, then float division by 100
    n = struct.unpack("<f", struct.pack("<f", float(int(e.get("shadowSize", 0)))))[0]
    x = struct.unpack("<f", struct.pack("<f", n / 100.0))[0]
    return "%sf" % x.hex() if x != 0 else "0.0f"


def configs(data, anm2_index):
    rows = []
    for e in data["entities"]:
        gc = {"none": 0, "walls": 3, "ground": 5}.get(e.get("gridCollision", ""), -1)
        rows.append((e["id"], e.get("variant", 0), e.get("subtype", 0),
            "{%d, %d, %d, %s, %s, %s, %s, %s, %s, %s, %d, %d, %d, %d, %d, %d, %d, %d, %d}" % (
            e["id"], e.get("variant", 0), e.get("subtype", 0), shadow(e),
            f32(e.get("collisionDamage", 0)), f32(e.get("collisionRadius", 0)),
            f32(e.get("collisionMass", 0)), f32(e.get("friction", 1)), f32(e.get("baseHP", 0)),
            f32(e.get("stageHP", 0)), e.get("numGridCollisionPoints", 0), gc,
            int(e.get("boss", 0) or 0), int(e.get("champion", 0) or 0),
            {"true": 1, "false": 0}.get(str(e.get("shutdoors", "")), 1),
            *gibs(e), anm2_index.get(anm2_file(e, data), -1),
            int(e.get("bossID", 0) or 0))))
    rows.sort(key=lambda r: r[:3])
    out = ["#define IS_N_CONFIGS %d" % len(rows),
        "IS_TABLE(IsConfig, IS_CONFIGS, [IS_N_CONFIGS], {"]
    out += ["    %s," % r[3] for r in rows]
    out.append("})")
    out += boss_colors(data, rows)
    return out


def boss_colors(data, rows):
    # EntityConfig::LoadBossColors: the <color> entries of each <boss id= variant=>, sorted
    # by idx; a boss spawned with subtype N takes entry N-1 as its color (BossColorIdx =
    # idx, SpriteScale and Scale = scale, MaxHitPoints *= hp). One row per entity config,
    # in IS_CONFIGS order (n, first entry).
    by_key = {}
    for b in data["bosscolors"]["children"]:
        a = b["attributes"]
        cols = [(c["attributes"].get("idx", -1), c["attributes"].get("scale", 1),
            c["attributes"].get("hp", 1)) for c in b["children"]]
        assert all(c[0] >= 0 for c in cols), b
        by_key[(a["id"], a.get("variant", 0))] = sorted(cols)
    crow, colors = [], []
    for r in rows:
        cols = by_key.get((r[0], r[1]), ())
        crow.append("{%d, %d}" % (len(cols), len(colors)))
        colors += ["{%d, %s, %s}" % (c[0], f32(c[1]), f32(c[2])) for c in cols]
    assert colors or not by_key
    out = ["#define IS_N_COLORS %d" % len(colors),
        "IS_TABLE(IsBossColor, IS_BOSSCOLORS, [IS_N_CONFIGS], {"]
    out += ["    " + ", ".join(crow[i:i + 8]) + "," for i in range(0, len(crow), 8)]
    out += ["})", "IS_TABLE(IsColor, IS_COLORS, [IS_N_COLORS], {"]
    out += ["    " + ", ".join(colors[i:i + 6]) + "," for i in range(0, len(colors), 6)]
    out.append("})")
    return out


def anm2s(data):
    # every anm2 an entity config names, plus the grid sprites (the grid entities' own
    # ANM2s, which no entity config names) and the HUD's fortune paper (its SlideIn/SlideOut
    # sound is a gameplay draw), in a stable order; animation names and event names become
    # global ids (IS_AN_*, IS_EV_*) the sim's code refers to
    files = sorted(({anm2_file(e, data) for e in data["entities"]}
        | {f for f in data["anm2"] if f.startswith("grid/")}
        | {"ui/ui_fortunepaper.anm2", "ui/boss/versusscreen.anm2"}) & set(data["anm2"]))
    # the costume ANM2s whose nulls gameplay reads (Entity_Player::get_costume_null_pos for
    # the beams' offsets), after the sorted ones so every other index stays put
    costumes = [f for f in ["characters/068_technology.anm2"] if f in data["anm2"]]
    files += costumes
    anim_names = {a["name"] for f in files for a in data["anm2"][f]["animations"]}
    event_names = {n for f in files for n in data["anm2"][f]["events"].values()}
    null_names = {n for f in files for n in data["anm2"][f]["nulls"].values()}
    an, ev = ident("IS_AN_", anim_names), ident("IS_EV_", event_names)
    nu = ident("IS_NU_", null_names)
    an_id = {n: i for i, n in enumerate(sorted(anim_names))}
    ev_id = {n: i for i, n in enumerate(sorted(event_names))}
    nu_id = {n: i for i, n in enumerate(sorted(null_names))}
    out = ["enum {"] + ["    %s = %d," % (an[n], an_id[n]) for n in sorted(anim_names)]
    out += ["    IS_N_ANIM_NAMES = %d" % len(anim_names), "};", "enum {"]
    out += ["    %s = %d," % (ev[n], ev_id[n]) for n in sorted(event_names)]
    out += ["    IS_N_EVENT_NAMES = %d" % len(event_names), "};", "enum {"]
    out += ["    %s = %d," % (nu[n], nu_id[n]) for n in sorted(null_names)]
    out += ["    IS_N_NULL_NAMES = %d" % len(null_names), "};"]
    frows, arows, trows, erows, nrows, narows, krows = [], [], [], [], [], [], []
    for f in files:
        a = data["anm2"][f]
        anims = a["animations"]
        names = [x["name"] for x in anims]
        default = names.index(a["default_animation"]) if a["default_animation"] in names else -1
        events = a["events"]
        nulls = a["nulls"]
        assert sorted(events) == list(range(len(events))), f
        assert sorted(nulls) == list(range(len(nulls))), f
        frows.append("{%d, %d, %d, %d, %d, %d, %d}, // %s" % (len(arows), len(anims),
            len(erows), len(events), len(nrows), len(nulls), default, f))
        erows += ["%s" % ev[events[i]] for i in range(len(events))]
        nrows += ["%s" % nu[nulls[i]] for i in range(len(nulls))]
        for x in anims:
            # the nulls with frame keys here, each key's end its start plus its Delay
            # (advance_nulllayer_position steps past a key whose end the position reached)
            first_nanim = len(narows)
            for null, keys in x["null_keys"]:
                assert len(keys) < 256 and all(k[2] > 0 for k in keys), f
                narows.append("{%d, %d, %d}" % (null, len(keys), len(krows)))
                krows += ["{%s, %s, %d, %d}" % (f32(kx), f32(ky), delay, visible)
                    for kx, ky, delay, visible in keys]
            arows.append("{%s, %d, %d, %d, %d, %d, %d}" % (an[x["name"]], x["frame_num"],
                x["loop"], len(trows), len(x["triggers"]), first_nanim,
                len(narows) - first_nanim))
            trows += ["{%d, %d}" % t for t in x["triggers"]]
    index = {f: i for i, f in enumerate(files)}
    doors = [f for f in files if f.startswith("grid/") or f.startswith("ui/") or f in costumes]
    anm2_id = ident("IS_ANM2_", doors)
    out += ["enum {  // the grid entities' own sprites (the door kinds, the plate, the fire)",
        "             // and the HUD's and the room transition's own ANM2s"]
    out += ["    %s = %d," % (anm2_id[f], index[f]) for f in doors]
    out += ["};"]
    out += ["#define IS_N_ANM2 %d" % len(files), "#define IS_N_ANIMS %d" % len(arows),
        "#define IS_N_TRIGGERS %d" % len(trows), "#define IS_N_ANM2_EVENTS %d" % len(erows),
        "#define IS_N_ANM2_NULLS %d" % len(nrows), "#define IS_N_NULL_ANIMS %d" % len(narows),
        "#define IS_N_NULL_KEYS %d" % len(krows)]
    out += ["IS_TABLE(IsAnm2, IS_ANM2, [IS_N_ANM2], {"] + ["    %s" % r for r in frows] + ["})"]
    out += ["IS_TABLE(IsAnim, IS_ANIMS, [IS_N_ANIMS], {"]
    out += ["    " + ", ".join(arows[i:i + 6]) + "," for i in range(0, len(arows), 6)] + ["})"]
    out += ["IS_TABLE(IsTrigger, IS_TRIGGERS, [IS_N_TRIGGERS], {"]
    out += ["    " + ", ".join(trows[i:i + 10]) + "," for i in range(0, len(trows), 10)] + ["})"]
    out += ["IS_TABLE(int16_t, IS_ANM2_EVENTS, [IS_N_ANM2_EVENTS], {"]
    out += ["    " + ", ".join(erows[i:i + 6]) + "," for i in range(0, len(erows), 6)] + ["})"]
    out += ["IS_TABLE(int16_t, IS_ANM2_NULLS, [IS_N_ANM2_NULLS], {"]
    out += ["    " + ", ".join(nrows[i:i + 8]) + "," for i in range(0, len(nrows), 8)] + ["})"]
    out += ["IS_TABLE(IsNullAnim, IS_NULL_ANIMS, [IS_N_NULL_ANIMS], {"]
    out += ["    " + ", ".join(narows[i:i + 8]) + "," for i in range(0, len(narows), 8)] + ["})"]
    out += ["IS_TABLE(IsNullKey, IS_NULL_KEYS, [IS_N_NULL_KEYS], {"]
    out += ["    " + ", ".join(krows[i:i + 4]) + "," for i in range(0, len(krows), 4)] + ["})"]
    return out, index


def door_mask(room):
    # RoomConfig::read_room's door-type -> DoorSlot mapping (0x851130..0x8521f0); the room's
    # own shape picks the second-door variant of a door
    m, shape = 0, room["shape"]
    for typ, var, exists in room["doors"]:
        typ, var = typ & 0xffff, var & 0xffff     # isaac_data parses them signed
        if not exists:
            continue
        if typ in (12, 0xffff):
            if var == 3:
                m |= 1
            elif var == 10:
                m |= 0x10
            continue
        if typ == 6:
            if var == 0xffff:
                m |= 2
            elif var == 0xe:
                m |= 2 if shape == 11 else 8
            elif var == 6:
                if shape == 9:
                    m |= 2
            elif var in (0xe, 7):
                m |= 8
            continue
        if typ == 0x13:
            if var == 0xffff:
                m |= 0x20
            elif var == 0xe:
                m |= 0x20 if shape == 12 else 0x80
            elif var == 6:
                if shape == 10:
                    m |= 0x20
            elif var in (0xe, 7):
                m |= 0x80
            continue
        if typ in (0x1a, 0xd):
            if var == 3:
                m |= 4
            elif var == 10:
                m |= 0x40
    return m


def room_cfgs(data):
    # RoomConfig::Room as level generation reads it: the .stb records of the 27 stage files
    # in file order (the pools' order decides the weighted choice), stage id in the name
    stages = sorted(data["rooms"])
    rows, ranges, names = [], [], []
    for stage, fname in enumerate(stages):
        pool = data["rooms"][fname]
        ranges.append((len(rows), len(pool)))
        for r in pool:
            assert 0 <= r["shape"] < 13 and r["type"] < 24 and r["variant"] < 0x10000
            assert r["subtype"] < 0x10000 and r["difficulty"] < 0x100
            rows.append("{%d, %d, %d, %d, %d, %d, %s}" % (r["variant"], r["subtype"],
                r["type"], r["shape"], r["difficulty"], door_mask(r), f32(r["weight"])))
            names.append(r["name"])
        assert int(fname.split(".")[0]) == stage, (fname, stage)
    out = ["#define IS_N_ROOMCFG %d" % len(rows), "#define IS_N_ROOMCFG_STAGES %d" % len(stages),
        "// RoomConfig::Room: variant, subtype, type, shape, difficulty, AllowedDoors, base weight"]
    out += ["IS_TABLE(IsRoomCfg, IS_ROOMCFG, [IS_N_ROOMCFG], {"]
    out += ["    " + ", ".join(rows[i:i + 4]) + "," for i in range(0, len(rows), 4)]
    out += ["})", "IS_TABLE(uint16_t, IS_ROOMCFG_RANGE, [%d][2], {" % len(stages)]
    out += ["    {%d, %d}," % r for r in ranges]
    out += ["})"]
    return out


ITEM_TYPES = {"passive": 1, "trinket": 2, "active": 3, "familiar": 4}
ITEM_CACHE = {"damage": 1, "firedelay": 2, "shotspeed": 4, "range": 8, "speed": 0x10,
    "tearflag": 0x20, "tearcolor": 0x40, "flying": 0x80, "weapon": 0x100,
    "familiars": 0x200, "luck": 0x400}


def item_cfgs(data):
    # ItemConfig::Item as items.xml fills it (type, cache flags, achievement, health and
    # consumable grants, charges); an id without an entry is a zero row (a null config).
    # Trinkets are a second table: their ids overlap the collectibles'.
    def rows(kinds):
        out = {}
        for e in data["items"]["children"]:
            t = ITEM_TYPES.get(e["tag"])
            if t not in kinds:
                continue
            a = e["attributes"]
            cache = a.get("cache", "")
            # cache="all" sets every flag (the uint32_t mask 0xffffffff)
            bits = 0xffffffff if cache == "all" else sum(ITEM_CACHE[k] for k in str(cache).split())
            if t == 4 and cache != "all":
                bits |= 0x200   # familiars flag themselves
            truth = lambda k: {"true": 1, "false": 0}.get(str(a.get(k, "")), 0)
            out[a["id"]] = "{%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d}" % (
                t, truth("special"), truth("discharged"), a.get("maxhearts", 0),
                a.get("hearts", 0), a.get("soulhearts", 0), a.get("blackhearts", 0),
                a.get("bombs", 0), a.get("keys", 0), a.get("coins", 0),
                a.get("achievement", -1), a.get("maxcharges", 0), a.get("cooldown", 0), bits,
                a.get("devilprice", 1))
        n = max(out) + 1
        return n, [out.get(i, "{0}") for i in range(n)]

    zero = "{0}"
    out = []
    for kinds, name, tbl in (((1, 3, 4), "ITEMCFG", "IS_ITEMCFG"),
            ((2,), "TRINKETCFG", "IS_TRINKETCFG")):
        n, r = rows(kinds)
        out += ["#define IS_N_%s %d" % (name, n),
            "// %s: type, special, discharged, maxhearts, hearts, soulhearts, blackhearts, "
            "bombs, keys, coins, achievement, maxcharges, cooldown, cache flags, devil "
            "price"
            % name.lower()]
        out += ["IS_TABLE(IsItemCfg, %s, [IS_N_%s], {" % (tbl, name)]
        out += ["    " + ", ".join(r[i:i + 4]) + "," for i in range(0, len(r), 4)]
        out += ["})"]
    assert zero == "{0}"
    return out


def cards(data):
    # ItemConfig::LoadPocketItems' card vector: the <card> and <rune> entries in file order
    # (the vector index is the card id) with their unlock and greed-mode byte
    rows = []
    for e in data["pocketitems"]["children"]:
        if e["tag"] not in ("card", "rune"):
            continue
        a = e["attributes"]
        rows.append("{%d, %d}" % (a.get("achievement", -1),
            {"true": 1, "false": 0}.get(str(a.get("greedmode", "")), 0)))
    out = ["#define IS_N_CARDS %d" % len(rows),
        "// ItemConfig::Card: achievement, greedmode"]
    out += ["IS_TABLE(IsCardCfg, IS_CARDS, [IS_N_CARDS], {"]
    out += ["    " + ", ".join(rows[i:i + 8]) + "," for i in range(0, len(rows), 8)]
    out += ["})"]
    return out


def item_pools(data):
    # itempools.xml in file order: <Pool Name> -> eItemPoolType by position, then each
    # <Item Id Weight DecreaseBy RemoveOn> as ItemPool::PoolItem (weight is kept twice: the
    # selection weight and the mutable copy, both start at Weight)
    rows, ranges = [], []
    for name, pool in enumerate(data["itempools"]["children"]):
        assert pool["attributes"]["Name"] == [
            "treasure", "shop", "boss", "devil", "angel", "secret", "library", "challenge",
            "goldenChest", "redChest", "beggar", "demonBeggar", "curse", "keyMaster",
            "bossrush", "dungeon", "greedTreasure", "greedBoss", "greedShop", "greedCurse",
            "greedDevil", "greedAngel", "greedLibrary", "greedSecret", "greedGoldenChest",
            "bombBum"][name], name
        ranges.append((len(rows), len(pool["children"])))
        for item in pool["children"]:
            a = item["attributes"]
            rows.append("{%d, %s, %s, %s}" % (a["Id"], f32(a["Weight"]), f32(a["DecreaseBy"]),
                f32(a["RemoveOn"])))
    out = ["#define IS_N_POOLITEM %d" % len(rows),
        "// ItemPool::PoolItem: id, weight, DecreaseBy, RemoveOn"]
    out += ["IS_TABLE(IsPoolItem, IS_POOLITEM, [IS_N_POOLITEM], {"]
    out += ["    " + ", ".join(rows[i:i + 3]) + "," for i in range(0, len(rows), 3)]
    out += ["})", "IS_TABLE(uint16_t, IS_POOLRANGE, [%d][2], {" % len(ranges)]
    out += ["    {%d, %d}," % r for r in ranges]
    out += ["})"]
    return out


def f32_add(a, b):
    # the loader's float32 accumulation of a spawn's entry weights
    return struct.unpack("<f", struct.pack("<f", a + b))[0]


def png_rgba(path):
    # A 8-bit RGBA, non-interlaced PNG's pixel rows (the only kind the creep sheet is):
    # zlib-decode the IDAT stream, then undo the per-row filters.
    import zlib
    d = open(path, "rb").read()
    assert d[:8] == b"\x89PNG\r\n\x1a\n", path
    pos, idat, w = 8, b"", None
    while pos < len(d):
        n, kind = struct.unpack(">I4s", d[pos:pos + 8])
        body = d[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and ctype == 6 and inter == 0, (path, depth, ctype, inter)
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    raw = zlib.decompress(idat)
    stride = w * 4
    out, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        row = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = row[i - 4] if i >= 4 else 0
            b = prev[i]
            c = prev[i - 4] if i >= 4 else 0
            if f == 1:
                row[i] = (row[i] + a) & 0xff
            elif f == 2:
                row[i] = (row[i] + b) & 0xff
            elif f == 3:
                row[i] = (row[i] + (a + b) // 2) & 0xff
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else b if pb <= pc else c
                row[i] = (row[i] + pr) & 0xff
            else:
                assert f == 0, (path, f)
        out.append(row)
        prev = row
    return w, h, out


def effects(data, res):
    # The creeps' contact test is ANM2::GetTexel: the query point must lie in the current
    # animation's destination rect and land on a texel of the sheet whose alpha is above
    # 0.5. The five creep sprites share one sheet and one animation list (24 animations of
    # one layer whose frame keys share their geometry), so the table holds one row per
    # animation (indexed by the animation's index in the file) plus the sheet's alpha bits.
    cfg = {(e["id"], e.get("variant", 0)): e for e in data["entities"]}
    paths = [cfg[(1000, v)]["anm2path"].replace("\\", "/").lower() for v in range(0x16, 0x1b)]
    anims, sheet = None, None
    for p in paths:
        a = data["anm2"][p]
        rows = []
        for an in a["animations"]:
            assert len(an["frames"]) > 0, (p, an["name"])
            geoms = set()
            for _, f in an["frames"]:
                # only the geometry GetTexel reads; the tints animate but never the alpha
                assert f["Visible"] == "true" and f["AlphaTint"] == "255", (p, an["name"], f)
                assert f["XScale"] == "100" and f["YScale"] == "100", (p, an["name"], f)
                assert f["Rotation"] in ("0", None), (p, an["name"], f)
                geoms.add(tuple(float(f[k]) for k in
                    ("XCrop", "YCrop", "Width", "Height", "XPosition", "YPosition",
                        "XPivot", "YPivot")))
            assert len(geoms) == 1, (p, an["name"], geoms)
            rows.append(geoms.pop())
        assert len(a["sheets"]) == 1, (p, a["sheets"])
        assert anims is None or anims == rows, p
        assert sheet is None or sheet == a["sheets"][0], p
        anims, sheet = rows, a["sheets"][0]
    w, h, px = png_rgba(os.path.join(res, "gfx", sheet.lower()))
    bits = bytearray((w * h + 7) // 8)
    for y in range(h):
        for x in range(w):
            if px[y][4 * x + 3] >= 128:
                k = x + y * w
                bits[k >> 3] |= 1 << (k & 7)
    out = ["#define IS_N_EFFECT_ANIMS %d" % len(anims),
        "#define IS_EFFECT_SHEET_W %d" % w, "#define IS_EFFECT_SHEET_H %d" % h,
        "// the creeps' animations of %s: crop cell, size, position, pivot" % sheet.lower()]
    out += ["IS_TABLE(IsEffectFrame, IS_EFFECT_ANIMS, [IS_N_EFFECT_ANIMS], {"]
    out += ["    {%d, %d, %d, %d, %s, %s, %s, %s}," % (int(g[0]), int(g[1]), int(g[2]),
        int(g[3]), f32(g[4]), f32(g[5]), f32(g[6]), f32(g[7])) for g in anims]
    out += ["})", "// the sheet's alpha bits (>= 0.5), one bit per texel, row-major"]
    out += ["IS_TABLE(uint8_t, IS_EFFECT_ALPHA, [%d], {" % len(bits)]
    out += ["    " + ", ".join(str(b) for b in bits[i:i + 16]) + ","
        for i in range(0, len(bits), 16)]
    out += ["})"]
    return out


def backdrops(data):
    # backdrops.xml: the per-backdrop `walls` count Backdrop::LoadConfig stores at
    # entry+0x28 (indexed by eBackdrop). Room::Init reads it to decide whether the room's
    # first-visit flies spawn.
    rows = {}
    for e in data["backdrops"]["children"]:
        a = e["attributes"]
        rows[a["id"]] = a.get("walls", 0)
    n = max(rows) + 1
    assert 0 not in rows
    return ["#define IS_N_BACKDROPS %d" % n,
        "// Backdrop::LoadConfig's walls count, per eBackdrop id (0: none)",
        "IS_TABLE(uint8_t, IS_BACKDROP_WALLS, [IS_N_BACKDROPS], {%s})"
        % ", ".join(str(rows.get(i, 0)) for i in range(n))]


def room_layouts(data):
    # Every RoomConfig::Room's layout, in the IS_ROOMCFG row order: the .stb's inner size
    # and its spawn stacks (cell + weighted entity entries). Room::Init walks the stacks in
    # this order, drawing one Random() to pick an entry per stack.
    stages = sorted(data["rooms"])
    rooms, stacks, entries = [], [], []
    for fname in stages:
        for r in data["rooms"][fname]:
            first = len(stacks)
            for (x, y, es) in r["stacks"]:
                assert -1 <= x <= 0x100 and -1 <= y <= 0x100, (fname, r["name"], x, y)
                total = 0.0
                idx = len(entries)
                for (t, v, su, w) in es:
                    total = f32_add(total, w)
                    entries.append("{%d, %d, %d, %s}" % (t, v, su, f32(w)))
                stacks.append("{%d, %d, %d, %d, %s}" % (x, y, len(es), idx, f32(total)))
            rooms.append("{%d, %d, %d, %d}" % (r["width"], r["height"], len(r["stacks"]),
                first))
    out = ["#define IS_N_ROOMCFG_STACKS %d" % len(stacks),
        "#define IS_N_ROOMCFG_ENTRIES %d" % len(entries),
        "// Room layouts: inner width/height, spawn count, first spawn stack (IS_ROOMCFG order)"]
    out += ["IS_TABLE(IsRoomLayout, IS_ROOMCFG_ROOM, [%d], {" % len(rooms)]
    out += ["    " + ", ".join(rooms[i:i + 6]) + "," for i in range(0, len(rooms), 6)]
    out += ["})", "// one layout spawn: cell, entry count, first entry, total weight"]
    out += ["IS_TABLE(IsRoomStack, IS_ROOMCFG_STACK, [%d], {" % len(stacks)]
    out += ["    " + ", ".join(stacks[i:i + 4]) + "," for i in range(0, len(stacks), 4)]
    out += ["})", "// one weighted entry: entity type, variant, subtype, weight"]
    out += ["IS_TABLE(IsRoomEntry, IS_ROOMCFG_ENTRY, [%d], {" % len(entries)]
    out += ["    " + ", ".join(entries[i:i + 4]) + "," for i in range(0, len(entries), 4)]
    out += ["})"]
    return out


def fortunes(res):
    # Fortunes::load_txt("fortunes.txt"/"seeds.txt"): the vector starts with one entry, a
    # blank line starts another, and a text line fills the entry's next string (three at
    # most). HUD::ShowFortuneText picks its animation by which strings are empty, so only
    # the per-entry string count matters
    def entries(name):
        text = open(os.path.join(res, name), "rb").read()
        out = [0]
        for line in text.split(b"\n")[:-1]:
            if line.strip(b"\r") == b"":
                out.append(0)
            elif out[-1] < 3:
                out[-1] += 1
        return out
    f = entries("fortunes.txt")
    s = entries("seeds.txt")
    out = ["#define IS_N_FORTUNE %d" % len(f), "#define IS_N_SEED %d" % len(s),
        "// Fortunes::Entry string counts per fortunes.txt / seeds.txt entry"]
    out += ["IS_TABLE(uint8_t, IS_FORTUNE_LINES, [IS_N_FORTUNE], {"]
    out += ["    " + ", ".join("%d" % v for v in f[i:i + 16]) + "," for i in range(0, len(f), 16)]
    out += ["})"]
    return out


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else RES
    out = sys.argv[2] if len(sys.argv) > 2 else "build/isaac/isaac_data.h"
    data = isaac_data.load(res)
    lines = ["// Generated by ocean/isaac/gen_data.py from the game's resources. Do not edit",
        "// or commit: it is the game's data.", "#pragma once"]
    anm2_lines, anm2_index = anm2s(data)
    lines += anm2_lines
    lines += configs(data, anm2_index)
    lines += room_cfgs(data)
    lines += item_cfgs(data)
    lines += item_pools(data)
    lines += cards(data)
    lines += backdrops(data)
    lines += room_layouts(data)
    lines += effects(data, res)
    lines += fortunes(res)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
