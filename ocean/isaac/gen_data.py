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


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else RES
    out = sys.argv[2] if len(sys.argv) > 2 else "build/isaac/isaac_data.h"
    data = isaac_data.load(res)
    lines = ["// Generated by ocean/isaac/gen_data.py from the game's resources. Do not edit",
        "// or commit: it is the game's data.", "#pragma once"]
    anm2_lines, anm2_index = anm2s(data)
    lines += anm2_lines
    lines += configs(data, anm2_index)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
