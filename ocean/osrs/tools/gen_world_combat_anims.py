# /// script
# requires-python = ">=3.11"
# ///
"""Combat animations of the open world: NPC attack/defend/death seqs with the death delay in ticks, weapon attack seqs per stance
and defend seq.

extract OPENRUNE_DIR RSMOD_OBJ_ENRICHER OSRS_DUMPS_DIR LOSTCITY_CONTENT_DIR
  writes ocean/osrs/tools/combat_data/npc_combat_anims.tsv and weapon_combat_anims.tsv.
  OPENRUNE_DIR: OpenRune-Server (rev 241): .data/raw-cache/server/{npcs,items,param}.toml and content/**/pack/configs/*.toml.
  RSMOD_OBJ_ENRICHER: refs/rsmod-data/obj-enricher.toml (rev ~233).
  OSRS_DUMPS_DIR: Joshua-F/osrs-dumps (rev 241): symbols/{npc,seq,obj}.sym, config/dump.npc (readyanim), config/dump.seq (delays).
  LOSTCITY_CONTENT_DIR: LostCity Content (rev 274, 2004): scripts/**/*.npc attack_anim, defend_anim, death_anim params.
  combat_data/seq_skeletons.tsv (dump_seq_skeletons.c on the live cache): the skeleton each seq animates.
  NPC seqs of every world npc type with a ready seq, each kind on its own, the first hit's source recorded per kind:
    openrune: the server's npc param. lostcity: the 2004 param of the same npc name, kept when it animates the skeleton of
    the npc's ready seq. family: the most common param (lowest id on a tie) of the npcs with server data on the same ready seq,
    only death on the human skeleton where attack and defend follow the held weapon. symbol: the seq on the ready seq's skeleton
    named for the kind, an attack named for a style (magic, ranged, else melee) the npc def uses first, that shares the most name
    tokens with the ready seq (double weight) and the npc, then the fewest other tokens, then a melee-named seq; symbol_tie: an
    equal runner-up, lowest id taken. On the human skeleton symbol takes only a seq named for the npc, and before family.
    default: the param default (human_unarmedpunch, human_unarmedblock, human_death) on the human skeleton. none: -1.
  Death delay: OpenRune SequenceServerCodec.tickDuration: trailing delays over 30 dropped with 5 added back, ceil(cycles * 20 / 600);
  a keyframe (Maya) seq floor(keyframerange length / 30). Without a death seq, human_death's (the param default).
  Weapon seqs: OpenRune item params attack_anim_stance1..4 and defend_anim, else rsmod obj-enricher anim_stance1..4 and block_anim.
gen [--check]
  Checks (--check) or writes ocean/osrs/world/gen/combat_anims_generated.h from the two TSVs.

Run from the repo root: python3 ocean/osrs/tools/gen_world_combat_anims.py extract ... && python3 ocean/osrs/tools/gen_world_combat_anims.py gen
"""

import collections
import glob
import math
import re
import sys
import tomllib
from pathlib import Path

TOOLS = "ocean/osrs/tools/combat_data"
NPC_TSV = f"{TOOLS}/npc_combat_anims.tsv"
WEAPON_TSV = f"{TOOLS}/weapon_combat_anims.tsv"
SKELETON_TSV = f"{TOOLS}/seq_skeletons.tsv"
NPC_DEFS = "ocean/osrs/world/gen/npc_defs_generated.h"
OUT = "ocean/osrs/world/gen/combat_anims_generated.h"
KINDS = ("attack_anim", "defend_anim", "death_anim")
KIND_NAME = {
    "attack_anim": re.compile(r"attack|melee|punch|bite"),
    "defend_anim": re.compile(r"defend|block|parry|defence|(^|_)def(_|$)"),
    "death_anim": re.compile(r"death|dying|(^|_)die(_|$)"),
}
KIND_WORDS = re.compile(r"attack|melee|punch|bite|defend|block|parry|defence|death|dying|ready|idle|^def$|^die$")
GENERIC_TOKENS = {"", "ready", "idle", "update", "stand", "human", "npc", "combat", "new", "rework"}
STYLE_MELEE = 0x0F
STYLE_NAME = {0x10: re.compile(r"magic|mage|cast|spell"), 0x20: re.compile(r"range|bow|throw")}
HUMAN_SKELETON = 0


def symbols(path: str) -> dict[str, int]:
    out = {}
    for line in open(path, encoding="utf-8"):
        k, name = line.rstrip("\n").split("\t")[:2]
        out[name] = int(k)
    return out


def configs(path: str) -> dict[str, dict[str, str]]:
    out, cur = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        m = re.match(r"^\[(.+)\]$", line)
        if m:
            cur = out.setdefault(m.group(1), {})
        elif cur is not None and "=" in line and not line.startswith("//"):
            k, v = line.split("=", 1)
            cur.setdefault(k, v.strip('"'))
            if k.startswith("delay"):
                cur.setdefault("_delays", []).append(int(v))
    return out


def tick_duration(seq: dict) -> int:
    if "keyframerange" in seq:
        lo, hi = (int(x) for x in seq["keyframerange"].split(","))
        return (hi - lo) // 30
    delays = seq["_delays"]
    kept = list(delays)
    while kept and kept[-1] > 30:
        kept.pop()
    buffer = 5 if len(kept) != len(delays) else 0
    return math.ceil((sum(kept) + buffer) * 20 / 600)


def tokens(name: str) -> set[str]:
    return {re.sub(KIND_WORDS, "", t).rstrip("0123456789") for t in name.split("_")} - GENERIC_TOKENS


def symbol_seq(kind: str, ready: str, npc: str, styles: int, skeleton_seqs: list[str], seq_id: dict[str, int], human: bool) -> tuple[int, str] | None:
    rt, nt = tokens(ready), tokens(npc)
    ranked = []
    for c in skeleton_seqs:
        if [k for k, r in KIND_NAME.items() if r.search(c)] != [kind]:
            continue
        ct = tokens(c)
        shared, extra = 2 * len(ct & rt) + len(ct & nt), len(ct - rt - nt)
        style = next((s for s, r in STYLE_NAME.items() if r.search(c)), STYLE_MELEE)
        if shared and not (human and (len(ct) < 2 or ct - nt)):
            ranked.append((kind == "attack_anim" and styles and not styles & style, -shared, extra, "melee" not in c, seq_id[c]))
    ranked.sort()
    if not ranked:
        return None
    return ranked[0][4], "symbol_tie" if len(ranked) > 1 and ranked[1][:4] == ranked[0][:4] else "symbol"


def extract(openrune: str, rsmod_objs: str, dumps: str, lostcity: str) -> None:
    seq_id, npc_id, obj_id = (symbols(f"{dumps}/symbols/{t}.sym") for t in ("seq", "npc", "obj"))
    npc_cfg, seq_cfg = configs(f"{dumps}/config/dump.npc"), configs(f"{dumps}/config/dump.seq")
    seq_name = {v: k for k, v in seq_id.items()}
    skeleton = {int(a): int(b) for a, b in (l.split("\t") for l in open(SKELETON_TSV).read().splitlines()[1:])}
    skeleton_seqs = collections.defaultdict(list)
    for q, s in skeleton.items():
        skeleton_seqs[s].append(seq_name[q])
    server = f"{openrune}/.data/raw-cache/server"
    params = {p["id"]: p for p in tomllib.load(open(f"{server}/param.toml", "rb"))["params"]}
    default = {k: seq_id[params[f"param.{k}"]["defaultInt"].removeprefix("seq.")] for k in KINDS}

    def seq(v) -> int:
        return v if isinstance(v, int) else seq_id[v.removeprefix("seq.")]

    def ready_skeleton(name: str) -> int | None:
        return skeleton.get(seq_id.get(npc_cfg.get(name, {}).get("readyanim"), -1))

    explicit = collections.defaultdict(dict)
    config_paths = sorted(glob.iglob(f"{glob.escape(openrune)}/content/**/pack/configs/*.toml", recursive=True))
    if not config_paths:
        raise FileNotFoundError(f"No content/**/pack/configs/*.toml under {openrune}")
    config_paths.insert(0, f"{server}/npcs.toml")
    for path in config_paths:
        for n in tomllib.load(open(path, "rb")).get("npc", []):
            name, p = n["id"].removeprefix("npc."), n.get("params", {})
            for k in KINDS:
                if f"param.{k}" in p and name in npc_id:
                    explicit[name].setdefault(k, (seq(p[f"param.{k}"]), "openrune"))
    npc_paths = sorted(glob.glob(f"{glob.escape(lostcity)}/scripts/**/*.npc", recursive=True))
    if not npc_paths:
        raise FileNotFoundError(f"No scripts/**/*.npc under {lostcity}")
    for path in npc_paths:
        name = None
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"^\[(.+)\]$|^param=(attack_anim|defend_anim|death_anim),(\w+)$", line.strip())
            if m and m.group(1):
                name = m.group(1)
            elif m and m.group(3) in seq_id and ready_skeleton(name) is not None and skeleton.get(seq_id[m.group(3)]) == ready_skeleton(name):
                explicit[name].setdefault(m.group(2), (seq_id[m.group(3)], "lostcity"))
    family = collections.defaultdict(collections.Counter)
    for name, got in explicit.items():
        for k, (v, _) in got.items():
            if ready_skeleton(name) is not None and (ready_skeleton(name) != HUMAN_SKELETON or k == "death_anim"):
                family[(npc_cfg[name]["readyanim"], k)][v] += 1

    src = open(NPC_DEFS).read()
    defs = src[src.index("OSRS_NPC_DEFS[OSRS_NPC_DEF_COUNT]"):src.index("OSRS_NPC_COMBAT[OSRS_NPC_DEF_COUNT]")]
    id_npc = {v: k for k, v in npc_id.items()}
    with open(NPC_TSV, "w") as f:
        f.write(f"# default_death_ticks\t{tick_duration(seq_cfg[seq_name[default['death_anim']]])}\n")
        f.write(f"# human_seqs\t{default['attack_anim']}\t{seq_id['human_unarmedkick']}\t{default['defend_anim']}\t{default['death_anim']}\n")
        f.write("npc\tname\tattack\tdefend\tdeath\tdeath_ticks\tsource\n")
        for i, styles in sorted((int(m.group(1)), int(m.group(2))) for m in re.finditer(r"^    \{(\d+),(?: \d+,){7} (\d+),", defs, re.M)):
            name = id_npc[i]
            ready = npc_cfg[name].get("readyanim")
            if ready is None:
                continue
            sk = skeleton[seq_id[ready]]
            row = {}
            for k in KINDS:
                votes = family[(ready, k)]
                named = symbol_seq(k, ready, name, styles, skeleton_seqs[sk], seq_id, sk == HUMAN_SKELETON)
                row[k] = (explicit[name].get(k)
                          or (sk == HUMAN_SKELETON and named)
                          or (votes and (min(votes, key=lambda v: (-votes[v], v)), "family"))
                          or named
                          or (sk == HUMAN_SKELETON and (default[k], "default"))
                          or (-1, "none"))
            if all(s == "none" for _, s in row.values()):
                continue
            death = row["death_anim"][0] if row["death_anim"][0] >= 0 else default["death_anim"]
            f.write(f"{i}\t{name}\t" + "\t".join(str(row[k][0]) for k in KINDS) + f"\t{tick_duration(seq_cfg[seq_name[death]])}\t"
                    + "/".join(row[k][1] for k in KINDS) + "\n")

    weapons = {}
    for it in tomllib.load(open(f"{server}/items.toml", "rb"))["item"]:
        name, p = it["id"].removeprefix("obj."), it.get("params", {})
        stances = [seq(p[f"param.attack_anim_stance{s}"]) if f"param.attack_anim_stance{s}" in p else -1 for s in range(1, 5)]
        if name in obj_id and (any(s >= 0 for s in stances) or "param.defend_anim" in p):
            weapons[obj_id[name]] = (name, stances, seq(p["param.defend_anim"]) if "param.defend_anim" in p else -1, "openrune")
    for c in tomllib.load(open(rsmod_objs, "rb"))["config"]:
        stances = [c.get(f"anim_stance{s}", -1) for s in range(1, 5)]
        if c["obj"] in obj_id and obj_id[c["obj"]] not in weapons and (any(s >= 0 for s in stances) or "block_anim" in c):
            weapons[obj_id[c["obj"]]] = (c["obj"], stances, c.get("block_anim", -1), "rsmod")
    with open(WEAPON_TSV, "w") as f:
        f.write("obj\tname\tstance1\tstance2\tstance3\tstance4\tdefend\tsource\n")
        for i in sorted(weapons):
            name, s, d, source = weapons[i]
            f.write(f"{i}\t{name}\t{s[0]}\t{s[1]}\t{s[2]}\t{s[3]}\t{d}\t{source}\n")


def gen(*, check: bool = False) -> None:
    def rows(path):
        lines = [l for l in open(path).read().splitlines() if not l.startswith("#")]
        head = lines[0].split("\t")
        return [dict(zip(head, l.split("\t"))) for l in lines[1:]]

    npcs, weapons = rows(NPC_TSV), rows(WEAPON_TSV)
    head = [l.rstrip("\n").split("\t") for l in open(NPC_TSV) if l.startswith("#")]
    default_ticks = int(head[0][1])
    punch, kick, block, death = head[1][1:5]
    out = [
        "/* Generated by ocean/osrs/tools/gen_world_combat_anims.py from ocean/osrs/tools/combat_data/{npc,weapon}_combat_anims.tsv",
        "   (OpenRune-Server and LostCity params, rsmod enrichers, cache seq skeletons and names, osrs-dumps param defaults and seq delays).",
        "   Do not edit. */",
        "#ifndef OSRS_WORLD_COMBAT_ANIMS_GENERATED_H",
        "#define OSRS_WORLD_COMBAT_ANIMS_GENERATED_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "/* Combat seqs of an NPC id (sorted by npc, -1: none), death_ticks: the server's delay from the death seq to the despawn. */",
        "typedef struct {",
        "    uint16_t npc;",
        "    int16_t attack, defend, death;",
        "    uint16_t death_ticks;",
        "} OsrsNpcCombatAnims;",
        "",
        "/* Attack seq per combat stance (-1: the unarmed default of that stance) and defend seq (-1: none) of a wielded obj, sorted by obj. */",
        "typedef struct {",
        "    uint16_t obj;",
        "    int16_t stance[4], defend;",
        "} OsrsWeaponCombatAnims;",
        "",
        "/* The human seqs the attack_anim, defend_anim and death_anim param defaults name, and the unarmed kick (stance 2). */",
        f"#define OSRS_SEQ_HUMAN_UNARMED_PUNCH {punch}",
        f"#define OSRS_SEQ_HUMAN_UNARMED_KICK {kick}",
        f"#define OSRS_SEQ_HUMAN_UNARMED_BLOCK {block}",
        f"#define OSRS_SEQ_HUMAN_DEATH {death}",
        "",
        "/* Despawn delay of an NPC without data: the death_anim param default (human_death). */",
        f"#define OSRS_NPC_DEFAULT_DEATH_TICKS {default_ticks}",
        "",
        f"#define OSRS_NPC_COMBAT_ANIM_COUNT {len(npcs)}",
        "static const OsrsNpcCombatAnims OSRS_NPC_COMBAT_ANIMS[OSRS_NPC_COMBAT_ANIM_COUNT] = {",
    ]
    out += [f"    {{{r['npc']}, {r['attack']}, {r['defend']}, {r['death']}, {r['death_ticks']}}}, /* {r['name']} {r['source']} */" for r in npcs]
    out += ["};", "", f"#define OSRS_WEAPON_COMBAT_ANIM_COUNT {len(weapons)}",
            "static const OsrsWeaponCombatAnims OSRS_WEAPON_COMBAT_ANIMS[OSRS_WEAPON_COMBAT_ANIM_COUNT] = {"]
    out += [f"    {{{r['obj']}, {{{r['stance1']}, {r['stance2']}, {r['stance3']}, {r['stance4']}}}, {r['defend']}}}, /* {r['name']} */" for r in weapons]
    out += ["};", "",
            "/** Combat seqs of NPC id npc, NULL when the data has none. */",
            "static inline const OsrsNpcCombatAnims* osrs_npc_combat_anims(uint32_t npc) {",
            "    int lo = 0, hi = OSRS_NPC_COMBAT_ANIM_COUNT;",
            "    while (lo < hi) {",
            "        int mid = (lo + hi) / 2;",
            "        if (OSRS_NPC_COMBAT_ANIMS[mid].npc < npc) lo = mid + 1;",
            "        else hi = mid;",
            "    }",
            "    return lo < OSRS_NPC_COMBAT_ANIM_COUNT && OSRS_NPC_COMBAT_ANIMS[lo].npc == npc ? &OSRS_NPC_COMBAT_ANIMS[lo] : NULL;",
            "}",
            "",
            "/** Combat seqs of wielded obj, NULL when it has none. */",
            "static inline const OsrsWeaponCombatAnims* osrs_weapon_combat_anims(uint32_t obj) {",
            "    int lo = 0, hi = OSRS_WEAPON_COMBAT_ANIM_COUNT;",
            "    while (lo < hi) {",
            "        int mid = (lo + hi) / 2;",
            "        if (OSRS_WEAPON_COMBAT_ANIMS[mid].obj < obj) lo = mid + 1;",
            "        else hi = mid;",
            "    }",
            "    return lo < OSRS_WEAPON_COMBAT_ANIM_COUNT && OSRS_WEAPON_COMBAT_ANIMS[lo].obj == obj ? &OSRS_WEAPON_COMBAT_ANIMS[lo] : NULL;",
            "}",
            "", "#endif", ""]
    data = "\n".join(out).encode()
    if check:
        if Path(OUT).read_bytes() != data:
            raise SystemExit(f"{OUT} differs from generated combat animations")
    else:
        Path(OUT).write_bytes(data)
    print(f"{len(npcs)} npcs, {len(weapons)} weapons -> {OUT}")


def merge_runec(visuals_path: str, block_anims_path: str, dumps: str) -> None:
    obj_name = {v: k for k, v in symbols(f"{dumps}/symbols/obj.sym").items()}
    seq_name = {v: k for k, v in symbols(f"{dumps}/symbols/seq.sym").items()}
    skeleton = {int(a): int(b) for a, b in (l.split("\t") for l in open(SKELETON_TSV).read().splitlines()[1:])}

    weapons = {}
    for l in open(WEAPON_TSV, encoding="utf-8").read().splitlines()[1:]:
        p = l.split("\t")
        weapons[int(p[0])] = [p[1], [int(p[2]), int(p[3]), int(p[4]), int(p[5])], int(p[6]), p[7]]

    v_stances = collections.defaultdict(lambda: [-1, -1, -1, -1])
    with open(visuals_path, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("|")
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            r = dict(zip(head, line.rstrip("\n").split("|")))
            if r["kind"] == "item" and r["attack_anim"] != "-" and r["stance_idx"] in ("0", "1", "2", "3") and r["attack_key"] == "-":
                seq = int(r["attack_anim"])
                assert seq in seq_name and skeleton.get(seq) == HUMAN_SKELETON
                v_stances[int(r["key"])][int(r["stance_idx"])] = seq

    b_anims = {}
    for line in open(block_anims_path, encoding="utf-8").read().splitlines():
        if not line.strip() or line.startswith("#") or line.startswith("item_id|"):
            continue
        iid, _, seq_s, _ = line.split("|")
        seq = int(seq_s)
        assert seq in seq_name and skeleton.get(seq) == HUMAN_SKELETON
        b_anims[int(iid)] = seq

    for obj in sorted(set(weapons) | set(v_stances) | set(b_anims)):
        if obj in weapons:
            name, st, defend, src = weapons[obj]
            changed = False
            if obj in v_stances:
                for k in range(4):
                    if st[k] == -1 and v_stances[obj][k] >= 0:
                        st[k] = v_stances[obj][k]
                        changed = True
            if defend == -1 and obj in b_anims:
                defend = b_anims[obj]
                changed = True
            if changed and "runec" not in src:
                src = f"{src}+runec"
            weapons[obj] = [name, st, defend, src]
        else:
            assert obj in obj_name, f"unknown weapon obj {obj}"
            st = v_stances[obj] if obj in v_stances else [-1, -1, -1, -1]
            defend = b_anims.get(obj, -1)
            weapons[obj] = [obj_name[obj], st, defend, "runec"]

    with open(WEAPON_TSV, "w", encoding="utf-8") as f:
        f.write("obj\tname\tstance1\tstance2\tstance3\tstance4\tdefend\tsource\n")
        for obj in sorted(weapons):
            name, st, defend, src = weapons[obj]
            f.write(f"{obj}\t{name}\t{st[0]}\t{st[1]}\t{st[2]}\t{st[3]}\t{defend}\t{src}\n")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["extract", openrune, rsmod_objs, dumps, lostcity]:
            extract(openrune, rsmod_objs, dumps, lostcity)
        case ["merge-runec", visuals, block_anims, dumps]:
            merge_runec(visuals, block_anims, dumps)
        case ["gen"]:
            gen()
        case ["gen", "--check"]:
            gen(check=True)
        case _:
            raise SystemExit(f"usage: {sys.argv[0]} gen [--check] | extract OPENRUNE_DIR RSMOD_OBJ_ENRICHER OSRS_DUMPS_DIR LOSTCITY_CONTENT_DIR | "
                             "merge-runec VISUALS BLOCK_ANIMS OSRS_DUMPS_DIR")
