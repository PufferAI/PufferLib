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
            "{%d, %d, %d, %s, %s, %s, %s, %s, %s, %s, %d, %d, %d, %d, %d, %d, %d, %d}" % (
            e["id"], e.get("variant", 0), e.get("subtype", 0), shadow(e),
            f32(e.get("collisionDamage", 0)), f32(e.get("collisionRadius", 0)),
            f32(e.get("collisionMass", 0)), f32(e.get("friction", 1)), f32(e.get("baseHP", 0)),
            f32(e.get("stageHP", 0)), e.get("numGridCollisionPoints", 0), gc,
            int(e.get("boss", 0) or 0), int(e.get("champion", 0) or 0),
            {"true": 1, "false": 0}.get(str(e.get("shutdoors", "")), 1),
            *gibs(e), anm2_index.get(anm2_file(e, data), -1))))
    rows.sort(key=lambda r: r[:3])
    out = ["#define IS_N_CONFIGS %d" % len(rows),
        "IS_TABLE(IsConfig, IS_CONFIGS, [IS_N_CONFIGS], {"]
    out += ["    %s," % r[3] for r in rows]
    out.append("})")
    return out


def anm2s(data):
    # every anm2 an entity config names, in a stable order; animation names and event
    # names become global ids (IS_AN_*, IS_EV_*) the sim's code refers to
    files = sorted({anm2_file(e, data) for e in data["entities"]} & set(data["anm2"]))
    anim_names = {a["name"] for f in files for a in data["anm2"][f]["animations"]}
    event_names = {n for f in files for n in data["anm2"][f]["events"].values()}
    an, ev = ident("IS_AN_", anim_names), ident("IS_EV_", event_names)
    an_id = {n: i for i, n in enumerate(sorted(anim_names))}
    ev_id = {n: i for i, n in enumerate(sorted(event_names))}
    out = ["enum {"] + ["    %s = %d," % (an[n], an_id[n]) for n in sorted(anim_names)]
    out += ["    IS_N_ANIM_NAMES = %d" % len(anim_names), "};", "enum {"]
    out += ["    %s = %d," % (ev[n], ev_id[n]) for n in sorted(event_names)]
    out += ["    IS_N_EVENT_NAMES = %d" % len(event_names), "};"]
    frows, arows, trows, erows = [], [], [], []
    for f in files:
        a = data["anm2"][f]
        anims = a["animations"]
        names = [x["name"] for x in anims]
        default = names.index(a["default_animation"]) if a["default_animation"] in names else -1
        events = a["events"]
        assert sorted(events) == list(range(len(events))), f
        frows.append("{%d, %d, %d, %d, %d}, // %s" % (len(arows), len(anims), len(erows),
            len(events), default, f))
        erows += ["%s" % ev[events[i]] for i in range(len(events))]
        for x in anims:
            arows.append("{%s, %d, %d, %d, %d}" % (an[x["name"]], x["frame_num"], x["loop"],
                len(trows), len(x["triggers"])))
            trows += ["{%d, %d}" % t for t in x["triggers"]]
    index = {f: i for i, f in enumerate(files)}
    out += ["#define IS_N_ANM2 %d" % len(files), "#define IS_N_ANIMS %d" % len(arows),
        "#define IS_N_TRIGGERS %d" % len(trows), "#define IS_N_ANM2_EVENTS %d" % len(erows)]
    out += ["IS_TABLE(IsAnm2, IS_ANM2, [IS_N_ANM2], {"] + ["    %s" % r for r in frows] + ["})"]
    out += ["IS_TABLE(IsAnim, IS_ANIMS, [IS_N_ANIMS], {"]
    out += ["    " + ", ".join(arows[i:i + 6]) + "," for i in range(0, len(arows), 6)] + ["})"]
    out += ["IS_TABLE(IsTrigger, IS_TRIGGERS, [IS_N_TRIGGERS], {"]
    out += ["    " + ", ".join(trows[i:i + 10]) + "," for i in range(0, len(trows), 10)] + ["})"]
    out += ["IS_TABLE(int16_t, IS_ANM2_EVENTS, [IS_N_ANM2_EVENTS], {"]
    out += ["    " + ", ".join(erows[i:i + 6]) + "," for i in range(0, len(erows), 6)] + ["})"]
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
    out += ["static const IsRoomCfg IS_ROOMCFG[] = {"]
    out += ["    " + ", ".join(rows[i:i + 4]) + "," for i in range(0, len(rows), 4)]
    out += ["};", "static const uint16_t IS_ROOMCFG_RANGE[%d][2] = {" % len(stages)]
    out += ["    {%d, %d}," % r for r in ranges]
    out += ["};"]
    return out


def f32_add(a, b):
    # the loader's float32 accumulation of a spawn's entry weights
    return struct.unpack("<f", struct.pack("<f", a + b))[0]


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
    out += ["static const IsRoomLayout IS_ROOMCFG_ROOM[] = {"]
    out += ["    " + ", ".join(rooms[i:i + 6]) + "," for i in range(0, len(rooms), 6)]
    out += ["};", "// one layout spawn: cell, entry count, first entry, total weight"]
    out += ["static const IsRoomStack IS_ROOMCFG_STACK[] = {"]
    out += ["    " + ", ".join(stacks[i:i + 4]) + "," for i in range(0, len(stacks), 4)]
    out += ["};", "// one weighted entry: entity type, variant, subtype, weight"]
    out += ["static const IsRoomEntry IS_ROOMCFG_ENTRY[] = {"]
    out += ["    " + ", ".join(entries[i:i + 4]) + "," for i in range(0, len(entries), 4)]
    out += ["};"]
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
    lines += room_layouts(data)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
