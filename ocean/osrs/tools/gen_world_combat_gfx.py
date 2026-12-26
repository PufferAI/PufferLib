# /// script
# requires-python = ">=3.11"
# ///
"""Combat graphics of the open world: combat spell cast seqs and spotanims, projectiles (client projanim params), impact and splash
spotanims, special attack seqs and spotanims, NPC ranged and magic projectiles, agent ranged ammo and weapon projectiles.

extract OPENRUNE_DIR OSRS_DUMPS_DIR LOSTCITY_CONTENT_DIR
  writes ocean/osrs/tools/combat_data/{spell,npc_attack}_gfx.tsv and staff_objs.tsv.
  OPENRUNE_DIR: OpenRune-Server (rev 241). Spells: content/skills/magic/spell-attacks/.../standard/ElementalSpells.kt (cast seqs with and
    without a staff, launch/travel/impact spotanims, launch height 92, impact height 124, projanim.magic_spell), splash
    spotanim.failedspell_impact at height 124 (api/combat/combat-manager PlayerAttackManager.playMagicSplashFx). Projanims:
    .data/raw-cache/server/projectiles.toml. NPCs: .data/raw-cache/server/npcs.toml params proj_travel and proj_type (absent:
    NvPCombat DEFAULT_PROJECTILE_TYPE, its heights in the quarter units of the 2004 protocol, times 4). Staff: obj category staff
    (.data/gamevals/category.rscm).
  OSRS_DUMPS_DIR: Joshua-F/osrs-dumps (rev 241): symbols/{seq,npc}.sym, config/dump.spot (spotanim ids), config/dump.obj (categories).
  LOSTCITY_CONTENT_DIR: LostCity Content (rev 274, 2004), joined by npc gameval name: ranged npcs (params proj_launch, proj_travel,
    proj_height default 96, flight 40,36,32,15,0,11,5 of skill_combat/scripts/npc/npc_combat_ranged.rs2) and magic npcs whose ai
    script casts exactly one spell (magic_combat_spells.dbrow: spotanim_origin at 92, spotanim_proj, spotanim_target; a fail is
    failedspell_impact at 92, npc_combat_magic.rs2). A 2004 flight (heights in quarter units) resolves to the OpenRune projanim with
    the same delay, angle, length, offset and step when one exists (the one whose heights are the 2004 heights times 4 first), else
    its heights times 4.
  Curse spells (Bind, Snare, Entangle; OpenRune has none): LostCity magic_combat_spells.dbrow anim, staffanim, spotanim_origin at 92
    (player_magic.rs2 pvm_spell_cast), spotanim_proj with its 2004 flight resolved as for the NPC spells, spotanim_target.
  Tele Block (OpenRune and LostCity have none): osrs-dumps seq.sym human_casting_tele_block and its _staff seq, dump.spot
    tele_block_travel_forfail (the only Tele Block travel spotanim) and tele_block_impact, no launch spotanim, the strike heights and
    projanim.magic_spell.
  Rows are kept for world npcs whose world attack style (magic over ranged over melee, world_npc_style) matches the row's.
extract-specs RECORDINGS_DIR [OSRS_DUMPS_DIR]
  Reads symbols/seq.sym and config/dump.spot from OSRS_DUMPS_DIR (default: .refs/osrs-dumps). Requires zstd.
  writes ocean/osrs/tools/combat_data/spec_gfx.tsv from own real-client recordings (RECORDINGS_DIR/*/*.jsonl.zst): per wielded obj the
  world bridges to a shared item row (world_combat.h WORLD_ITEMS), the pair seen most often on one actor in one
  client cycle of a special seq starting (ANIMATION_OBSERVED frame 0, seq gameval named special) and a special spotanim starting
  (ACTOR_EFFECT_OBSERVED frame 0, spotanim gameval named special or sp_attack) with its height, delay and slot.
gen [--check | --dir GEN_DIR]
  Checks (--check) or writes ocean/osrs/world/gen/combat_gfx_generated.h from the TSVs and combat_data/ranged_objs.tsv (gen_world_combat_data.py
  extract-ranged: a weapon's projanim, an ammo's or thrown weapon's launch and travel spotanims).

Run from the repo root.
"""

import collections
import glob
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

TOOLS = "ocean/osrs/tools/combat_data"
SPELL_TSV, NPC_TSV, STAFF_TSV, SPEC_TSV = (f"{TOOLS}/{n}.tsv" for n in ("spell_gfx", "npc_attack_gfx", "staff_objs", "spec_gfx"))
NPC_DEFS = "ocean/osrs/world/gen/npc_defs_generated.h"
PROJ_FIELDS = ("startHeight", "endHeight", "delay", "angle", "lengthAdjustment", "progress", "stepMultiplier")
STYLE_MAGIC, STYLE_RANGED = 16, 32
LC_RANGED_FLIGHT = (40, 36, 32, 15, 0, 11, 5)
LC_PROJ_HEIGHT_DEFAULT = 96
LC_SPELL_CAST_HEIGHT = LC_SPLASH_HEIGHT = 92
OR_DEFAULT_PROJ = (43, 31, 51, 10, 56, 15, 5)
SPEC_SEQ = re.compile(r"special|_spec$|_sa_player|^puncture$")
SPEC_SPOT = re.compile(r"special|^sp_attack_|_claws_spot$")
CURSE_SPELLS = ("Bind", "Snare", "Entangle")
RANGED_TSV = f"{TOOLS}/ranged_objs.tsv"


def symbols(path: str) -> dict[str, int]:
    out = {}
    for line in open(path, encoding="utf-8"):
        k, name = line.rstrip("\n").split("\t")[:2]
        out[name] = int(k)
    return out


def spot_ids(dumps: str) -> dict[str, int]:
    txt = open(f"{dumps}/config/dump.spot", encoding="utf-8", errors="replace").read()
    return {m.group(2): int(m.group(1)) for m in re.finditer(r"^// (\d+)\n\[([^\]]+)\]", txt, re.M)}


def world_npc_styles() -> dict[int, int]:
    src = open(NPC_DEFS).read()
    defs = src[src.index("OSRS_NPC_DEFS[OSRS_NPC_DEF_COUNT]"):src.index("OSRS_NPC_COMBAT[OSRS_NPC_DEF_COUNT]")]
    return {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"^    \{(\d+),(?: \d+,){7} (\d+),", defs, re.M)}


def world_style(styles: int) -> str:
    return "magic" if styles & STYLE_MAGIC else "ranged" if styles & STYLE_RANGED else "melee"


def _scripts(lostcity: str, extension: str) -> list[Path]:
    root = Path(lostcity) / "scripts"
    matches = glob.iglob(f"**/*.{extension}", root_dir=root, recursive=True)
    paths = [root / p for p in sorted(matches) if "/_unpack/" not in f"/{p}"]
    if not paths:
        raise FileNotFoundError(f"No *.{extension} scripts under {root}")
    return paths


def extract(openrune: str, dumps: str, lostcity: str) -> None:
    seq_id, npc_id = symbols(f"{dumps}/symbols/seq.sym"), symbols(f"{dumps}/symbols/npc.sym")
    spot = spot_ids(dumps)
    server = f"{openrune}/.data/raw-cache/server"
    projanims = {p["id"].removeprefix("projanim."): tuple(p[f] for f in PROJ_FIELDS)
                 for p in tomllib.load(open(f"{server}/projectiles.toml", "rb"))["projectile"]}
    def flight_2004(t: tuple) -> tuple[tuple, str]:
        same = [k for k, v in projanims.items() if v[2:] == tuple(t[2:])]
        name = next((k for k in same if projanims[k][:2] == (t[0] * 4, t[1] * 4)), same[0] if same else None)
        return (projanims[name], f"projanim.{name}") if name else ((t[0] * 4, t[1] * 4, *t[2:]), "2004 flight, heights x4")

    def proj_str(p: tuple) -> str:
        return ",".join(map(str, p))

    kt = open(f"{openrune}/content/skills/magic/spell-attacks/src/main/kotlin/org/rsmod/content/skills/magic/spell/attacks/standard/"
              "ElementalSpells.kt").read()
    assert "spotanim(launch, height = 92)" in kt and "hitSpotHeight = 124" in kt and '"projanim.magic_spell"' in kt
    with open(SPELL_TSV, "w") as f:
        f.write("name\tseq\tseq_staff\tlaunch\tlaunch_height\ttravel\timpact\timpact_height\tproj\tsource\n")
        for m in re.finditer(r'spell = "obj\.\d+_(\w+)",\s*attack =\s*ElementalSpellAttack\((.*?)\),\s*\)', kt, re.S):
            a = dict(re.findall(r'(\w+) = "(?:seq|spotanim)\.(\w+)"', m.group(2)))
            name = m.group(1).replace("_", " ").title()
            f.write(f"{name}\t{seq_id[a['unarmedAnim']]}\t{seq_id[a['staffAnim']]}\t{spot[a['launch']]}\t92\t{spot[a['travel']]}"
                    f"\t{spot[a['impact']]}\t124\t{proj_str(projanims['magic_spell'])}\tOpenRune ElementalSpells.kt\n")
        ancient = open(f"{openrune}/content/skills/magic/spell-attacks/src/main/kotlin/org/rsmod/content/skills/magic/spell/attacks/ancient/"
                       "AncientSpell.kt").read()
        tiers = dict(re.findall(r'(\w+)\("seq\.(\w+)", multiTarget', ancient))
        for m in re.finditer(r'\n    (\w+)\(\n(.*?)\n    \)', ancient, re.S):
            a = m.group(2)
            name = re.sub(r"(?<!^)(?=[A-Z])", " ", m.group(1))
            seq = seq_id[tiers[re.search(r"tier = Tier\.(\w+)", a).group(1)]]
            travel = re.search(r'travel = Travel\.(FromCaster)\("spotanim\.(\w+)", endHeight = (\d+)\)', a)
            launch = re.search(r'launch = "spotanim\.(\w+)"', a)
            impact, impact_h = re.search(r'impact = "spotanim\.(\w+)",\s*impactHeight = (\d+)', a).groups()
            proj = (*projanims["magic_spell"][:1], int(travel.group(3)) if travel else projanims["magic_spell"][1], *projanims["magic_spell"][2:])
            f.write(f"{name}\t{seq}\t{seq}\t{spot[launch.group(1)] if launch else 65535}\t92\t{spot[travel.group(2)] if travel else 65535}"
                    f"\t{spot[impact]}\t{impact_h}\t{proj_str(proj)}\tOpenRune AncientSpell.kt (Travel.FromTarget and None draw no travel)\n")
        dbrows = open(f"{lostcity}/scripts/skill_combat/configs/magic/magic_combat_spells.dbrow").read()
        for name in CURSE_SPELLS:
            d = dict(re.findall(r"^data=(\w+),(.*)$", re.search(rf"^\[magic_spell_{name.lower()}\]\n(.*?)(?=^\[|\Z)", dbrows, re.S | re.M).group(1), re.M))
            travel, *flight = d["spotanim_proj"].split(",")
            impact, impact_h = d["spotanim_target"].split(",")
            proj, how = (projanims["bind"], "projanim.bind") if "bind" in projanims else flight_2004(tuple(map(int, flight)))
            f.write(f"{name}\t{seq_id[d['anim']]}\t{seq_id[d['staffanim']]}\t{spot[d['spotanim_origin']]}\t{LC_SPELL_CAST_HEIGHT}\t{spot[travel]}"
                    f"\t{spot[impact]}\t{impact_h}\t{proj_str(proj)}\tLostCity magic_spell_{name.lower()} (magic_combat_spells.dbrow, player_magic.rs2 "
                    f"pvm_spell_cast), flight as {how}\n")
        f.write(f"Tele Block\t{seq_id['human_casting_tele_block']}\t{seq_id['human_casting_tele_block_staff']}\t65535\t92"
                f"\t{spot['tele_block_travel_forfail']}\t{spot['tele_block_impact']}\t124\t{proj_str(projanims['magic_spell'])}\tosrs-dumps seq.sym "
                "human_casting_tele_block(_staff), dump.spot tele_block_travel_forfail and tele_block_impact, projanim.magic_spell\n")

    staff = int(next(l.split("=")[1] for l in open(f"{openrune}/.data/gamevals/category.rscm") if l.startswith("staff=")))
    objs, cur = [], None
    for line in open(f"{dumps}/config/dump.obj", encoding="utf-8", errors="replace"):
        m = re.match(r"^// (\d+)$", line)
        if m:
            cur = int(m.group(1))
        elif line.strip() == f"category=category_{staff}":
            objs.append(cur)
    with open(STAFF_TSV, "w") as f:
        f.write(f"# objs of category staff ({staff}, OpenRune category.rscm) in osrs-dumps dump.obj\n")
        f.write("\n".join(map(str, sorted(objs))) + "\n")

    styles = world_npc_styles()
    found = {}
    for n in tomllib.load(open(f"{server}/npcs.toml", "rb"))["npc"]:
        name, p = n["id"].removeprefix("npc."), n.get("params", {})
        if "param.proj_travel" not in p or name not in npc_id:
            continue
        style = "magic" if p.get("param.npc_attack_type") == "category.attacktype_magic" else "ranged"
        ptype = p.get("param.proj_type", "").removeprefix("projanim.")
        proj = projanims[ptype] if ptype else (OR_DEFAULT_PROJ[0] * 4, OR_DEFAULT_PROJ[1] * 4, *OR_DEFAULT_PROJ[2:])
        found[name] = (style, -1, 0, spot[p["param.proj_travel"].removeprefix("spotanim.")], -1, 0, -1, 0, proj,
                       f"OpenRune npcs.toml proj_travel, {'projanim.' + ptype if ptype else 'NvPCombat default'}")

    configs = collections.defaultdict(dict)
    for path in _scripts(lostcity, "npc"):
        cur = None
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"^\[(\w+)\]$|^param=(proj_launch|proj_travel|proj_height),(\w+)$", line.strip())
            if m and m.group(1):
                cur = m.group(1)
            elif m and cur:
                configs[cur][m.group(2)] = m.group(3)
    lc_spells = {}
    txt = open(f"{lostcity}/scripts/skill_combat/configs/magic/magic_combat_spells.dbrow").read()
    for block in txt.split("\n\n"):
        d = dict(re.findall(r"^data=(\w+),(.*)$", block, re.M))
        if "spell" in d:
            lc_spells[d["spell"].lstrip("^")] = d
    casts = collections.defaultdict(set)
    for path in _scripts(lostcity, "rs2"):
        for m in re.finditer(r"^\[ai_(?:ap|op)player2,(\w+)\]\n(.*?)(?=^\[)", open(path, encoding="utf-8", errors="replace").read() + "\n[", re.S | re.M):
            for s in re.findall(r"~npc_cast_spell(?:_with_forced_max_hit)?\(\^(\w+)", m.group(2)):
                casts[m.group(1)].add(s)
    for name, c in configs.items():
        if name in found or name not in npc_id or c.get("proj_travel") not in spot or c.get("proj_launch", "failedspell_impact") not in spot:
            continue
        proj, how = flight_2004(LC_RANGED_FLIGHT)
        launch = spot[c["proj_launch"]] if "proj_launch" in c else -1
        found[name] = ("ranged", launch, int(c.get("proj_height", LC_PROJ_HEIGHT_DEFAULT)), spot[c["proj_travel"]], -1, 0, -1, 0, proj,
                       f"LostCity {name} params, npc_combat_ranged.rs2 flight as {how}")
    for name, spells in casts.items():
        if name in found or name not in npc_id or len(spells) != 1:
            continue
        s = lc_spells[next(iter(spells))]
        if "spotanim_proj" not in s:
            continue
        travel, *flight = s["spotanim_proj"].split(",")
        impact, impact_h = s["spotanim_target"].split(",")
        proj, how = flight_2004(tuple(map(int, flight)))
        launch = spot[s["spotanim_origin"]] if "spotanim_origin" in s else -1
        found[name] = ("magic", launch, LC_SPELL_CAST_HEIGHT, spot[travel], spot[impact], int(impact_h), spot["failedspell_impact"],
                       LC_SPLASH_HEIGHT, proj, f"LostCity {name} casts {s['spell']} (magic_combat_spells.dbrow), flight as {how}")
    with open(NPC_TSV, "w") as f:
        f.write("npc\tname\tstyle\tlaunch\tlaunch_height\ttravel\timpact\timpact_height\tsplash\tsplash_height\tproj\tsource\n")
        for name in sorted(found, key=lambda n: npc_id[n]):
            i = npc_id[name]
            style, launch, lh, travel, impact, ih, splash, sh, proj, source = found[name]
            if i not in styles or world_style(styles[i]) != style:
                continue
            f.write(f"{i}\t{name}\t{style}\t{launch}\t{lh}\t{travel}\t{impact}\t{ih}\t{splash}\t{sh}\t{proj_str(proj)}\t{source}\n")


def world_spec_objs() -> dict[int, str]:
    combat = open("ocean/osrs/world/world_combat.h").read()
    rows = re.search(r"WORLD_ITEMS\[\] = \{(.*?)\};", combat, re.S).group(1)
    return {int(o): i for o, i in re.findall(r"\{(\d+), (ITEM_\w+)\}", rows)}


def _recording_lines(path: str):
    with subprocess.Popen(["zstd", "-dc", "--", path], stdout=subprocess.PIPE) as proc:
        yield from proc.stdout
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, proc.args)


def extract_specs(recordings: str, dumps: str = ".refs/osrs-dumps") -> None:
    seq_name = {v: k for k, v in symbols(f"{dumps}/symbols/seq.sym").items()}
    spot_name = {v: k for k, v in spot_ids(dumps).items()}
    objs = world_spec_objs()
    pairs = collections.Counter()
    paths = sorted(glob.glob(f"{glob.escape(recordings)}/*/*.jsonl.zst"))
    if not paths:
        raise FileNotFoundError(f"No recordings matching {recordings}/*/*.jsonl.zst")
    for path in paths:
        cycle = {}
        for raw in _recording_lines(path):
            if b"ACTOR_EFFECT_OBSERVED" not in raw and b"ANIMATION_OBSERVED" not in raw:
                continue
            e = json.loads(raw)
            st = e["payload"].get("state") or {}
            tid = e["payload"]["actor"].get("traceIdentity")
            now = e["lastObservedClientCycle"]
            if tid not in cycle or cycle[tid][0] != now:
                cycle[tid] = (now, set(), set())
            eq = (st.get("equipment") or {}).get("rawEquipmentIds") or []
            obj = eq[3] - 2048 if len(eq) > 3 and eq[3] >= 2048 else -1
            seq = st.get("animation", -1)
            _, seqs, spots = cycle[tid]
            new_seqs, new_spots = set(), set()
            if e["eventKind"] == "ANIMATION_OBSERVED" and obj in objs and seq in seq_name and SPEC_SEQ.search(seq_name[seq]) and st.get("animationFrame") == 0:
                new_seqs.add((obj, seq))
            for sp in (st.get("effects") or {}).get("spotAnims") or [] if e["eventKind"] == "ACTOR_EFFECT_OBSERVED" else []:
                if sp.get("frame") == 0 and sp.get("frameCycle") == 0 and SPEC_SPOT.search(spot_name.get(sp["id"], "")):
                    new_spots.add((sp["id"], sp["height"], sp["startCycle"] - now, sp["slot"]))
            for a in new_seqs:
                for b in spots | new_spots:
                    pairs[(*a, *b)] += 1
            for b in new_spots - spots:
                for a in seqs:
                    pairs[(*a, *b)] += 1
            seqs |= new_seqs
            spots |= new_spots
    best = {}
    for (obj, *rest), n in pairs.most_common():
        best.setdefault(obj, (*rest, n))
    with open(SPEC_TSV, "w") as f:
        f.write("obj\titem\tseq\tseq_name\tspot\tspot_name\theight\tdelay\tslot\tseen\tsource\n")
        for obj in sorted(best):
            seq, sp, h, delay, slot, n = best[obj]
            f.write(f"{obj}\t{objs[obj]}\t{seq}\t{seq_name[seq]}\t{sp}\t{spot_name[sp]}\t{h}\t{delay}\t{slot}\t{n}\t"
                    f"own real-client recordings (light gameplay-recordings)\n")
        missing = sorted(set(objs) - set(best))
        f.write("# not recorded: " + " ".join(f"{o}:{objs[o]}" for o in missing) + "\n")


def merge_runec(visuals_path: str, dumps: str) -> None:
    seq_name = {v: k for k, v in symbols(f"{dumps}/symbols/seq.sym").items()}
    obj_name = {v: k for k, v in symbols(f"{dumps}/symbols/obj.sym").items()}
    npc_name = {v: k for k, v in symbols(f"{dumps}/symbols/npc.sym").items()}
    spot_name = {v: k for k, v in spot_ids(dumps).items()}
    objs = world_spec_objs()

    with open(visuals_path, encoding="utf-8") as f:
        vhead = f.readline().rstrip("\n").split("|")
        vrows = [dict(zip(vhead, l.rstrip("\n").split("|"))) for l in f if l.strip() and not l.startswith("#")]

    def vproj(r: dict) -> str:
        vals = [r[k] for k in ("proj_start_height", "proj_end_height", "proj_delay", "proj_angle", "proj_length_adjustment", "proj_progress", "proj_step_multiplier")]
        return "-" if vals[0] == "-" else ",".join(vals)

    def read_tsv(path: str) -> list[dict]:
        lines = [l for l in open(path, encoding="utf-8").read().splitlines() if not l.startswith("#")]
        head = lines[0].split("\t")
        return [dict(zip(head, l.split("\t"))) for l in lines[1:]]

    v_spells = {r["key"]: r for r in vrows if r["kind"] == "spell"}
    spell_rows = read_tsv(SPELL_TSV)
    with open(SPELL_TSV, "w", encoding="utf-8") as f:
        f.write("name\tseq\tseq_staff\tlaunch\tlaunch_height\ttravel\timpact\timpact_height\tproj\tsource\n")
        for r in spell_rows:
            if r["name"] in CURSE_SPELLS and r["name"] in v_spells:
                r["proj"] = vproj(v_spells[r["name"]])
                r["source"] = f"LostCity magic_spell_{r['name'].lower()} (magic_combat_spells.dbrow, player_magic.rs2 pvm_spell_cast), flight as projanim.bind"
            f.write("\t".join(r[k] for k in ("name", "seq", "seq_staff", "launch", "launch_height", "travel", "impact", "impact_height", "proj", "source")) + "\n")

    recorded = {int(r["obj"]): r for r in read_tsv(SPEC_TSV) if int(r.get("seen", "0")) > 0}
    ranged_proj = {int(r["obj"]): r["proj"] for r in read_tsv(RANGED_TSV) if r["proj"] != "-"}
    fallback_spec_proj = {
        20558: "163,146,41,15,5,11,5",
        21207: "163,146,32,15,0,11,5",
        31583: "163,146,32,15,0,11,5",
    }
    twin_recorded = {
        1231: 1215,
        5680: 5698,
        12848: 4153,
        26708: 13652,
        27869: 27690,
    }
    merged_specs = {}
    for r in vrows:
        if r["kind"] != "special" or ":" in r["key"]:
            continue
        obj = int(r["key"])
        assert obj in obj_name, f"unknown spec obj {obj}"
        seq = int(r["attack_anim"])
        assert seq in seq_name, f"unknown spec seq {seq} for {obj}"
        launch = int(r["launch_spotanim"]) if r["launch_spotanim"] != "-" else -1
        travel_s = r["travel_spotanim"] if r["travel_spotanim"] != "-" else r["aux_travel_spotanim"]
        impact_s = r["impact_spotanim"] if r["impact_spotanim"] != "-" else r["aux_impact_spotanim"]
        travel = int(travel_s) if travel_s != "-" else -1
        impact = int(impact_s) if impact_s != "-" else -1
        for sp in (launch, travel, impact):
            assert sp == -1 or sp in spot_name, f"unknown spec spot {sp} for {obj}"
        lh = int(r["launch_gfx_height"]) if r["launch_gfx_height"] != "-" else 0
        ih = int(r["impact_gfx_height"]) if r["impact_gfx_height"] != "-" else 0
        delay, slot, seen = 0, 1, 0
        p = vproj(r)
        if travel != -1 and p == "-":
            p = ranged_proj[obj] if obj in ranged_proj else fallback_spec_proj[obj]
        src = f"RuneC v5.0 visuals.tsv ({r['note']})"
        rec = recorded.get(obj)
        if rec:
            seq = int(rec["seq"])
            launch = int(rec["spot"])
            lh = int(rec["height"])
            delay = int(rec["delay"])
            slot = int(rec["slot"])
            seen = int(rec["seen"])
            if obj == 11838 and impact == launch:
                impact = -1
            base_src = rec["source"].split(" + RuneC v5.0")[0]
            src = base_src if impact == -1 and travel == -1 else f"{base_src} + {src}"
        elif obj in twin_recorded and twin_recorded[obj] in recorded:
            trec = recorded[twin_recorded[obj]]
            seq = int(trec["seq"])
            if launch == -1:
                launch = int(trec["spot"])
                lh = int(trec["height"])
            delay = int(trec["delay"])
            slot = int(trec["slot"])
            src = f"{src} + recorded twin {twin_recorded[obj]}"
        merged_specs[obj] = {
            "obj": str(obj),
            "item": objs.get(obj, obj_name[obj]),
            "seq": str(seq),
            "seq_name": seq_name[seq],
            "spot": str(launch),
            "spot_name": spot_name[launch] if launch != -1 else "-",
            "height": str(lh),
            "delay": str(delay),
            "slot": str(slot),
            "travel": str(travel),
            "impact": str(impact),
            "impact_height": str(ih),
            "proj": p,
            "seen": str(seen),
            "source": src,
        }
    for obj, rec in recorded.items():
        if obj not in merged_specs:
            merged_specs[obj] = {
                "obj": str(obj),
                "item": rec["item"],
                "seq": rec["seq"],
                "seq_name": rec["seq_name"],
                "spot": rec["spot"],
                "spot_name": rec["spot_name"],
                "height": rec["height"],
                "delay": rec["delay"],
                "slot": rec["slot"],
                "travel": "-1",
                "impact": "-1",
                "impact_height": "0",
                "proj": "-",
                "seen": rec["seen"],
                "source": rec["source"],
            }
    spec_cols = ("obj", "item", "seq", "seq_name", "spot", "spot_name", "height", "delay", "slot", "travel", "impact", "impact_height", "proj", "seen", "source")
    with open(SPEC_TSV, "w", encoding="utf-8") as f:
        f.write("\t".join(spec_cols) + "\n")
        for obj in sorted(merged_specs):
            f.write("\t".join(merged_specs[obj][k] for k in spec_cols) + "\n")

    npc_rows = {int(r["npc"]): r for r in read_tsv(NPC_TSV)}
    v_npcs = collections.defaultdict(list)
    for r in vrows:
        if r["kind"] == "npc":
            v_npcs[int(r["key"])].append(r)

    def pick_runec_npc(nid: int, key: str) -> dict:
        return next(r for r in v_npcs[nid] if r["attack_key"] == key)

    r2217 = pick_runec_npc(2217, "Magic Bolt")
    npc_rows[2217].update({
        "launch": r2217["launch_spotanim"],
        "launch_height": str(LC_SPELL_CAST_HEIGHT),
        "impact": r2217["impact_spotanim"],
        "impact_height": "124",
        "splash": "85",
        "splash_height": str(LC_SPLASH_HEIGHT),
        "source": f"OpenRune npcs.toml proj_travel, projanim.magic_spell + RuneC v5.0 ({r2217['note']})",
    })
    r2218 = pick_runec_npc(2218, "Ranged Spear")
    npc_rows[2218].update({
        "launch": r2218["launch_spotanim"],
        "launch_height": str(LC_PROJ_HEIGHT_DEFAULT),
        "source": f"OpenRune npcs.toml proj_travel, projanim.thrown + RuneC v5.0 ({r2218['note']})",
    })
    boss_additions = [
        (239, "Fiery breath", "ranged", 0, 0, -1, 0, "88,124,51,16,-5,318,5"),
        (963, "Magic", "magic", LC_SPELL_CAST_HEIGHT, 124, 85, 124, "265,124,50,15,-4,86,10"),
        (965, "Magic", "magic", LC_SPELL_CAST_HEIGHT, 124, 85, 124, "465,124,50,15,-4,249,10"),
        (2054, "Discord (magic)", "magic", LC_SPELL_CAST_HEIGHT, 124, 85, 124, "190,124,41,20,0,76,10"),
        (2215, "Shockwave", "ranged", 0, 0, -1, 0, "0,0,31,1,15,240,5"),
    ]
    styles = world_npc_styles()
    for nid, akey, style, lh, ih, splash, sh, proj_override in boss_additions:
        assert nid in styles and nid in npc_name
        vr = pick_runec_npc(nid, akey)
        launch = vr["launch_spotanim"] if vr["launch_spotanim"] != "-" else "-1"
        travel = vr["travel_spotanim"]
        impact = vr["impact_spotanim"] if vr["impact_spotanim"] != "-" else "-1"
        for sp in (launch, travel, impact):
            assert sp == "-1" or int(sp) in spot_name
        npc_rows[nid] = {
            "npc": str(nid),
            "name": npc_name[nid],
            "style": style,
            "launch": launch,
            "launch_height": str(lh if launch != "-1" else 0),
            "travel": travel,
            "impact": impact,
            "impact_height": str(ih if impact != "-1" else 0),
            "splash": str(splash),
            "splash_height": str(sh),
            "proj": proj_override,
            "source": f"RuneC v5.0 visuals.tsv ({vr['note']})",
        }
    npc_cols = ("npc", "name", "style", "launch", "launch_height", "travel", "impact", "impact_height", "splash", "splash_height", "proj", "source")
    with open(NPC_TSV, "w", encoding="utf-8") as f:
        f.write("\t".join(npc_cols) + "\n")
        for nid in sorted(npc_rows):
            f.write("\t".join(npc_rows[nid][k] for k in npc_cols) + "\n")


def gen(directory: Path = Path("ocean/osrs/world/gen"), *, check: bool = False) -> None:
    def rows(path):
        lines = [l for l in open(path).read().splitlines() if not l.startswith("#")]
        head = lines[0].split("\t")
        return [dict(zip(head, l.split("\t"))) for l in lines[1:]]

    def proj(p: str) -> str:
        return "{0}" if p == "-" else "{" + ", ".join(p.split(",")) + "}"

    def spot(v: str) -> str:
        return "OSRS_SPOT_NONE" if v == "-1" else v

    skill_rows = directory / "skill_rows.tsv"
    output = directory / "combat_gfx_generated.h"
    spell_row = {r.split("\t")[3]: r.split("\t")[0] for r in skill_rows.read_text().splitlines() if not r.startswith("#") and "\tSPELL\t" in r}
    spells = sorted((dict(r, row=spell_row[r["name"]]) for r in rows(SPELL_TSV)), key=lambda r: int(r["row"]))
    npcs, specs = rows(NPC_TSV), rows(SPEC_TSV)
    ranged = [r for r in rows(RANGED_TSV) if r["proj"] != "-" or r["travel"] != "-1"]
    staff = [l for l in open(STAFF_TSV).read().splitlines() if not l.startswith("#")]
    out = [
        "/* Generated by ocean/osrs/tools/gen_world_combat_gfx.py from ocean/osrs/tools/combat_data/{spell,npc_attack,spec}_gfx.tsv and",
        "   staff_objs.tsv (OpenRune-Server spells, projanims and npc params, LostCity npc params and spells, osrs-dumps ids, own recordings, RuneC v5.0).",
        "   Do not edit. */",
        "#ifndef OSRS_WORLD_COMBAT_GFX_GENERATED_H",
        "#define OSRS_WORLD_COMBAT_GFX_GENERATED_H",
        "",
        "#include <stdint.h>",
        "",
        "#define OSRS_SPOT_NONE 0xFFFF",
        "",
        "/* A projanim: start and end height (model units above the ground), delay before launch, launch angle, flight length adjustment,",
        "   start offset along the line, client cycles per tile of distance (OpenRune ProjAnim: end = delay + length + step * distance). */",
        "typedef struct {",
        "    int16_t start_height, end_height, delay, angle, length, offset, step;",
        "} OsrsProjAnim;",
        "",
        "/* A combat spell by SKILL_ROWS row: cast seq without and with a staff, launch spotanim on the caster, projectile, impact on the",
        "   target when it lands. */",
        "typedef struct {",
        "    uint16_t row;",
        "    int16_t seq, seq_staff;",
        "    uint16_t launch, travel, impact;",
        "    int16_t launch_height, impact_height;",
        "    OsrsProjAnim proj;",
        "} OsrsSpellGfx;",
        "",
        "/* A special attack by wielded obj: its seq, attacker launch spotanim (height, delay, slot), optional travel projectile and target",
        "   impact spotanim (OSRS_SPOT_NONE: none). */",
        "typedef struct {",
        "    uint16_t obj;",
        "    int16_t seq;",
        "    uint16_t spot, travel, impact;",
        "    int16_t height, delay, slot, impact_height;",
        "    OsrsProjAnim proj;",
        "} OsrsSpecGfx;",
        "",
        "/* An NPC's ranged or magic attack by npc id: launch spotanim on the NPC, projectile, impact and splash (a missed magic attack) on",
        "   the target when it lands (OSRS_SPOT_NONE: none). */",
        "typedef struct {",
        "    uint16_t npc;",
        "    uint16_t launch, travel, impact, splash;",
        "    int16_t launch_height, impact_height, splash_height;",
        "    OsrsProjAnim proj;",
        "} OsrsNpcAttackGfx;",
        "",
        "/* A ranged weapon's projectile (proj) or an ammo's or thrown weapon's launch spotanim on the attacker and travel spotanim",
        "   (OpenRune PvNCombat attackRanged: the weapon's proj_type, the ammo's proj_launch at height 96 and proj_travel; a thrown weapon",
        "   is both). */",
        "typedef struct {",
        "    uint16_t obj;",
        "    uint16_t launch, travel;",
        "    OsrsProjAnim proj;",
        "} OsrsRangedGfx;",
        "#define OSRS_RANGED_LAUNCH_HEIGHT 96",
        "",
        "/* A combat spell that misses its accuracy roll splashes: this spotanim on the target when the projectile lands. */",
        "#define OSRS_SPOT_SPLASH 85",
        "#define OSRS_SPLASH_HEIGHT 124",
        "",
        f"#define OSRS_SPELL_GFX_COUNT {len(spells)}",
        "static const OsrsSpellGfx OSRS_SPELL_GFX[OSRS_SPELL_GFX_COUNT] = {",
    ]
    out += [f"    {{{r['row']}, {r['seq']}, {r['seq_staff']}, {r['launch']}, {r['travel']}, {r['impact']}, {r['launch_height']}, {r['impact_height']}, "
            f"{proj(r['proj'])}}}, /* {r['name']}: {r['source']} */" for r in spells]
    out += ["};", "", f"#define OSRS_SPEC_GFX_COUNT {len(specs)}", "static const OsrsSpecGfx OSRS_SPEC_GFX[OSRS_SPEC_GFX_COUNT] = {"]
    out += [f"    {{{r['obj']}, {r['seq']}, {spot(r['spot'])}, {spot(r['travel'])}, {spot(r['impact'])}, {r['height']}, {r['delay']}, {r['slot']}, "
            f"{r['impact_height']}, {proj(r['proj'])}}}, /* {r['item']} {r['seq_name']} {r['spot_name']}: {r['source']} */" for r in specs]
    out += ["};", "", f"#define OSRS_NPC_ATTACK_GFX_COUNT {len(npcs)}", "static const OsrsNpcAttackGfx OSRS_NPC_ATTACK_GFX[OSRS_NPC_ATTACK_GFX_COUNT] = {"]
    out += [f"    {{{r['npc']}, {spot(r['launch'])}, {spot(r['travel'])}, {spot(r['impact'])}, {spot(r['splash'])}, {r['launch_height']}, "
            f"{r['impact_height']}, {r['splash_height']}, {proj(r['proj'])}}}, /* {r['name']} {r['style']}: {r['source']} */" for r in npcs]
    out += ["};", "", f"#define OSRS_RANGED_GFX_COUNT {len(ranged)}", "static const OsrsRangedGfx OSRS_RANGED_GFX[OSRS_RANGED_GFX_COUNT] = {"]
    out += [f"    {{{r['obj']}, {spot(r['launch'])}, {spot(r['travel'])}, {proj(r['proj'])}}}, /* {r['name']} */" for r in ranged]
    out += ["};", "", f"#define OSRS_STAFF_OBJ_COUNT {len(staff)}", "static const uint16_t OSRS_STAFF_OBJS[OSRS_STAFF_OBJ_COUNT] = {"]
    out += ["    " + ", ".join(staff[i:i + 16]) + "," for i in range(0, len(staff), 16)]
    out += ["};", ""]
    for name, table, count, key, typ in (("spell", "OSRS_SPELL_GFX", "OSRS_SPELL_GFX_COUNT", "row", "OsrsSpellGfx"),
                                         ("spec", "OSRS_SPEC_GFX", "OSRS_SPEC_GFX_COUNT", "obj", "OsrsSpecGfx"),
                                         ("npc_attack", "OSRS_NPC_ATTACK_GFX", "OSRS_NPC_ATTACK_GFX_COUNT", "npc", "OsrsNpcAttackGfx"),
                                         ("ranged", "OSRS_RANGED_GFX", "OSRS_RANGED_GFX_COUNT", "obj", "OsrsRangedGfx")):
        out += [f"/** The {name} graphics of {key}, NULL when the data has none. */",
                f"static inline const {typ}* osrs_{name}_gfx(uint32_t {key}) {{",
                f"    int lo = 0, hi = {count};",
                "    while (lo < hi) {",
                "        int mid = (lo + hi) / 2;",
                f"        if ({table}[mid].{key} < {key}) lo = mid + 1;",
                "        else hi = mid;",
                "    }",
                f"    return lo < {count} && {table}[lo].{key} == {key} ? &{table}[lo] : NULL;",
                "}", ""]
    out += ["/** An obj of category staff (casts with the staff seq). */",
            "static inline int osrs_obj_is_staff(uint32_t obj) {",
            "    int lo = 0, hi = OSRS_STAFF_OBJ_COUNT;",
            "    while (lo < hi) {",
            "        int mid = (lo + hi) / 2;",
            "        if (OSRS_STAFF_OBJS[mid] < obj) lo = mid + 1;",
            "        else hi = mid;",
            "    }",
            "    return lo < OSRS_STAFF_OBJ_COUNT && OSRS_STAFF_OBJS[lo] == obj;",
            "}", "", "#endif", ""]
    data = "\n".join(out).encode()
    if check:
        if output.read_bytes() != data:
            raise SystemExit(f"{output} differs from generated combat graphics")
    else:
        output.write_bytes(data)
    print(f"{len(spells)} spells, {len(specs)} specs, {len(npcs)} npcs, {len(ranged)} ranged, {len(staff)} staffs -> {output}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["extract", openrune, dumps, lostcity]:
            extract(openrune, dumps, lostcity)
        case ["extract-specs", recordings, *args] if len(args) <= 1:
            extract_specs(recordings, *args)
        case ["merge-runec", visuals, dumps]:
            merge_runec(visuals, dumps)
        case ["gen"]:
            gen()
        case ["gen", "--check"]:
            gen(check=True)
        case ["gen", "--dir", directory]:
            gen(Path(directory))
        case _:
            raise SystemExit(f"usage: {sys.argv[0]} gen [--check | --dir GEN_DIR] | extract OPENRUNE_DIR OSRS_DUMPS_DIR LOSTCITY_CONTENT_DIR | "
                             "extract-specs RECORDINGS_DIR [OSRS_DUMPS_DIR] | merge-runec VISUALS OSRS_DUMPS_DIR")
