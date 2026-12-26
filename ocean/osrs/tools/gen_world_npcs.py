# /// script
# requires-python = ">=3.11"
# ///
"""Monster definitions, drop tables and Wilderness/NPC rule constants for the open world.

Usage: gen_world_npcs.py NPCS_TSV OBJS_TSV REFS OUT_DIR REPORT
       gen_world_npcs.py --check-refs REFS
NPCS_TSV and OBJS_TSV come from dump_world_npc_cache (live cache). REFS holds the pinned OpenRune and osrs-dps-calc files.
The wiki snapshot and the other inputs are tracked under npc_data/. Writes npc_defs_generated.h, npc_names_generated.h,
drops_generated.h and npc_rules_generated.h into OUT_DIR and every cross-check disagreement into REPORT.

Truth order: wiki infobox > OpenRune server data > LostCity 2004 server data > cache. Members world. Clue, slayer-task, superior and
skilling rows are stripped (ARCHITECTURE DEVIATIONS 3, 4). A main table rolls over the sum of its rows, the stated denominator is
checked against that sum, and every table whose sum differs, or that lost rows, must be listed in npc_data/drops_exceptions.tsv.
"""

import hashlib
import json
import math
import os
import re
import sys
import tomllib
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction

from osrs_wiki import split_args, strip_markup

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "npc_data")
REPORT: list[str] = []


def report(line: str) -> None:
    REPORT.append(line)


def die(msg: str) -> None:
    sys.stderr.write("gen_world_npcs: " + msg + "\n")
    sys.exit(1)


def read_tsv(path: str, encoding: str = "utf-8") -> list[dict[str, str]]:
    with open(path, encoding=encoding) as f:
        lines = [l.rstrip("\n") for l in f if not l.startswith("#")]
    head = lines[0].split("\t")
    return [dict(zip(head, l.split("\t"))) for l in lines[1:]]


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


# ---------------------------------------------------------------- wikitext


def calls(text: str):
    """Top-level `{{...}}` calls of text in order: (name, raw argument text, start, end); a template name as MediaWiki resolves it
    (first letter upper, _ a space), a #parser function's as written."""
    i, n = 0, len(text)
    while True:
        i = text.find("{{", i)
        if i < 0:
            return
        depth, j = 0, i
        while j < n:
            if text.startswith("{{", j):
                depth, j = depth + 1, j + 2
            elif text.startswith("}}", j):
                depth, j = depth - 1, j + 2
                if depth == 0:
                    break
            else:
                j += 1
        inner = text[i + 2 : j - 2]
        bar = split_args(inner)
        name = bar[0].strip()
        if not name.startswith("#"):
            name = (name[:1].upper() + name[1:]).replace("_", " ")
        yield name, inner, i, j
        i = j


def args_of(inner: str) -> tuple[list[str], dict[str, str]]:
    """Positional and named arguments, raw (refs kept), names lowercased."""
    pos, named = [], {}
    for p in split_args(inner)[1:]:
        m = re.match(r"\s*([\w ]+?)\s*=(.*)$", p, re.DOTALL)
        if m:
            named[m.group(1).lower()] = m.group(2).strip()
        else:
            pos.append(p.strip())
    return pos, named


def clean(v: str) -> str:
    v = strip_markup(v)
    v = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", v)
    v = re.sub(r"<[^>]+>", " ", v)
    return v.strip()


def wint(v: str):
    m = re.match(r"^\s*([+-]?\d+)", clean(v).replace(",", ""))
    return int(m.group(1)) if m else None


def wtenths(v: str):
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)", clean(v).replace(",", ""))
    return round(float(m.group(1)) * 10) if m else None


def sections(text: str, level: int) -> list[tuple[str, str]]:
    eq = "=" * level
    heads = [(m.start(), m.end(), m.group(1).strip()) for m in re.finditer(r"^" + eq + r"([^=].*?)" + eq + r"\s*$", text, re.MULTILINE)]
    out = [("", text[: heads[0][0]] if heads else text)]
    for k, (s, e, title) in enumerate(heads):
        out.append((title, text[e : heads[k + 1][0] if k + 1 < len(heads) else len(text)]))
    return out


def fraction(text: str):
    m = re.fullmatch(r"~?\s*([\d.,]+)\s*/\s*([\d.,]+)", text.strip())
    if not m:
        return None
    a, b = Decimal(m.group(1).replace(",", "")), Decimal(m.group(2).replace(",", ""))
    return Fraction(a) / Fraction(b)


# ---------------------------------------------------------------- inputs


def pinned_reference(refs: str, name: str, commit: str, sha256: str) -> str:
    path = os.path.join(refs, name)
    try:
        with open(path, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    except OSError as e:
        die(f"expected {name} from {commit}: {e}")
    if digest != sha256:
        die(f"{path}: expected SHA-256 {sha256} from {commit}, got {digest}")
    return path


def npc_references(refs: str) -> tuple[str, str]:
    openrune = pinned_reference(refs, "openrune-server/.data/raw-cache/server/npcs.toml",
                                "db69cb0c1e897e39c236250706daca1333e36d88",
                                "dfcc1deb238a66733a3d869e5d838a828ff1102f0c8c72cb610f495d5b9c7658")
    dpscalc = pinned_reference(refs, "osrs-dps-calc/cdn/json/monsters.json",
                               "2dfed704b06b2345b024f090716bb3382fc662cc",
                               "aa57d4bb4962807325b39a0a713bdf3a67a6c13f485bf9b8e0173043b8682a17")
    return openrune, dpscalc


def main() -> None:
    npcs_tsv, objs_tsv, refs, out_dir, report_path = sys.argv[1:]
    openrune_toml, dpscalc_json = npc_references(refs)
    cache = {int(r["id"]): r for r in read_tsv(npcs_tsv, "cp1252")}
    for r in cache.values():
        r["ops_list"] = [op.split(":", 1)[1] for op in r["ops"].split("|") if op]
        r["attack_op"] = next((int(op.split(":", 1)[0]) for op in r["ops"].split("|") if op and op.split(":", 1)[1] == "Attack"), 0)
        r["param"] = {int(k): int(v) for k, v in (p.split(":") for p in r["params"].split(",") if p)}
    attackable = {i for i, r in cache.items() if "Attack" in r["ops_list"]}
    monsters_h = open(os.path.join(HERE, "..", "osrs_monsters_generated.h")).read()
    db_ids = {int(m) for m in re.findall(r"\.npc_id = (\d+)", monsters_h)}
    # Include instanced forms absent from the overworld spawns. Cache build 241;
    # the corresponding infoboxes are pinned in npc_data/wiki_monster_pages.jsonl.
    instance_ids = {16640, 16641, 16643, 16645, 16650, 16652, 16653, 16659, 16665, 16666, 16667,
                    16670, 16674, 16675, 16676, 16677, 16678, 16679, 16680, 16681, 16684, 16687}
    wanted = attackable | db_ids | instance_ids

    objs = {int(r["id"]): r for r in read_tsv(objs_tsv, "cp1252")}
    pages = list(PAGE_INDEX.values())
    sources = {r["title"]: r for r in read_jsonl(os.path.join(DATA, "wiki_sources.jsonl"))}
    with open(openrune_toml, "rb") as f:
        openrune = {n["id"].removeprefix("npc."): n for n in tomllib.load(f)["npc"]}
    lostcity = {r["debugname"]: r for r in read_tsv(os.path.join(DATA, "lostcity_npc_server.tsv"))}
    rules = rules_constants(sources)

    defs = build_defs(cache, wanted, pages, sources, openrune, lostcity, rules, db_ids)
    cross_check_cache(defs, cache)
    cross_check_dpscalc(defs, dpscalc_json)

    resolver = ItemResolver(objs, read_tsv(os.path.join(DATA, "wiki_item_ids.tsv")))
    drops = Drops(sources, resolver, out_dir)
    for d in defs.values():
        if d["page"]:
            d["drop_key"] = drops.monster_table(d)
    drops.check_exceptions(read_tsv(os.path.join(DATA, "drops_exceptions.tsv")))
    drops.spot_check(read_tsv(os.path.join(DATA, "wiki_dropsline.tsv")), defs)
    drops.check_shared_against_modules()

    emit_defs(defs, drops, out_dir)
    drops.emit(out_dir, objs)
    emit_rules(rules, out_dir)
    with open(report_path, "w") as f:
        f.write("\n".join(REPORT) + "\n")
    print(f"gen_world_npcs: {len(defs)} defs ({sum(1 for d in defs.values() if d['page'])} wiki, "
          f"{sum(1 for d in defs.values() if not d['page'])} cache only), {len(drops.tables)} drop tables, {len(drops.rows)} rows, "
          f"{len(REPORT)} report lines")


# ---------------------------------------------------------------- rules


def rules_constants(sources: dict) -> list[tuple[str, int, str]]:
    out = []
    for r in read_tsv(os.path.join(DATA, "rules.tsv")):
        page = sources.get(r["page"])
        if not page or r["quote"] not in page["text"]:
            die(f"rules.tsv {r['key']}: quote not in pinned page {r['page']}")
        out.append((r["key"], int(r["value"]), f"{r['page']} rev {page['revid']}"))
    return out


def rule(rules, key: str) -> int:
    return next(v for k, v, _ in rules if k == key)


# ---------------------------------------------------------------- definitions

STYLE_BITS = [("stab", 1), ("slash", 2), ("crush", 4), ("melee", 8), ("magic", 16), ("ranged", 32), ("dragonfire", 64), ("typeless", 128)]
FLAG_AGGRESSIVE, FLAG_POISONOUS, FLAG_VENOMOUS, FLAG_IMMUNE_POISON, FLAG_IMMUNE_VENOM, FLAG_BOSS, FLAG_CACHE_ONLY, FLAG_UNDEAD, FLAG_DEMON, FLAG_SHADE, FLAG_VAMPYRE, FLAG_VAMPYRE2, FLAG_DRAGON = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096
)
HUNT_NONE, HUNT_LEVEL_GATED, HUNT_ALWAYS, HUNT_WEAPON, HUNT_ARMED = 0, 1, 2, 3, 4
RETREAT_NEVER, RETREAT_LOW_HP, RETREAT_ALWAYS = 0, 1, 2
WEAK_ELEMENTS = ("Air", "Water", "Earth", "Fire")
TOLERANCE_NEVER = 0xFFFF
COMBAT_FIELDS = ["att", "str", "def", "mage", "range", "attbns", "strbns", "amagic", "mbns", "arange", "rngbns", "dstab", "dslash",
                 "dcrush", "dmagic", "dlight", "dstandard", "dheavy", "xpbonus"]


def box_versions(box: dict) -> list[str]:
    sfx = {m.group(1) for k in box for m in [re.fullmatch(r"(?:version|id)(\d+)", k)] if m}
    return sorted(sfx, key=int) or [""]


def style_mask(v: str) -> int:
    low = clean(v).lower()
    return sum(bit for word, bit in STYLE_BITS if word in low)


def max_hits(v: str) -> tuple[int | None, int]:
    """(max hit over non-dragonfire parts, dragonfire max hit)."""
    normal, fire = [], []
    v = strip_markup(v)
    while re.search(r"\{\{[^{}]*\}\}", v):
        v = re.sub(r"\{\{[^{}]*\}\}", "", v)
    for part in re.split(r"<br\s*/?>|,|;|\n", v):
        nums = [int(n) for n in re.findall(r"\d+", clean(part).replace(",", ""))]
        (fire if "dragonfire" in part.lower() else normal).extend(nums)
    return (max(normal) if normal else None), (max(fire) if fire else 0)


def linked_titles(text: str) -> list[str]:
    return [m.group(1).split("#")[0].strip() for m in re.finditer(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]", text)]


def bullet_block(text: str, start: str, stop: str) -> str:
    i = text.index(start)
    return text[i : text.index(stop, i)]


def build_defs(cache, wanted, pages, sources, openrune, lostcity, rules, db_ids) -> dict[int, dict]:
    wiki: dict[int, list[dict]] = defaultdict(list)
    for page in pages:
        for bi, box in enumerate(page["infoboxes"]):
            for s in box_versions(box):
                get = lambda k: box.get(k + s, box.get(k, ""))
                for npc in (int(i) for i in re.findall(r"\d+", get("id"))):
                    rec = {k: get(k) for k in ["name", "combat", "hitpoints", "size", "max hit", "attack style", "attack speed",
                                               "aggressive", "poisonous", "poisonresistance", "venomresistance",
                                               "immunepoison", "immunevenom", "dropversion", "version", "attributes", "elementalweaknesstype",
                                               "elementalweaknesspercent"] + COMBAT_FIELDS}
                    rec.update(page=page["title"], revid=page["revid"], box=bi, suffix=s)
                    wiki[npc].append(rec)

    retreat_text = sources["Retreat"]["text"]
    low_hp = {s.casefold() for s in linked_titles(bullet_block(retreat_text, "known to retreat when they reach low health", "Furthermore"))}
    always = {s.casefold() for s in linked_titles(bullet_block(retreat_text, "retreat or stop attacking at any amount of health", "There are several other"))}
    tol_text = sources["Tolerance"]["text"]
    never_tolerant = {s.casefold() for s in linked_titles(bullet_block(tol_text, "Examples include", "* Some monsters never lose aggression under certain"))}
    bosses = set(sources["Category:Bosses"]["members"])
    slow_tolerance = {m.group(1).split("#")[0].casefold(): int(m.group(2)) * 100 for m in
                      re.finditer(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\][^.]*?only become tolerant after (\d+) minutes", tol_text)}
    if not slow_tolerance:
        die("Tolerance page: no per-monster duration found")

    lc_hunt = Counter(int(r["huntrange"]) for r in lostcity.values() if r["huntmode"] and r["huntrange"])
    lc_attack = Counter(int(r["attackrange"]) for r in lostcity.values() if r["attackrange"])
    default_hunt = lc_hunt.most_common(1)[0][0]
    default_attack_far = lc_attack.most_common(1)[0][0]
    report(f"# defaults: hunt range {default_hunt} (LostCity mode over {sum(lc_hunt.values())} hunting npcs {dict(lc_hunt)}), "
           f"non-melee attack range {default_attack_far} (LostCity mode {dict(lc_attack)}), max range {rule(rules, 'NPC_MAX_RANGE_DEFAULT')}")

    by_name_level = {}
    for rs in wiki.values():
        for r in rs:
            by_name_level.setdefault((clean(r["name"]).casefold(), wint(r["combat"])), r)
    defs, conflicts, sources_count = {}, 0, Counter()
    for npc in sorted(wanted):
        c = cache.get(npc)
        recs = wiki.get(npc, [])
        if not recs and c and (c["name"].casefold(), int(c["vislevel"])) in by_name_level:
            recs = [by_name_level[(c["name"].casefold(), int(c["vislevel"]))]]
            report(f"wiki-by-name {npc} {c['gameval']} '{c['name']}' cb {c['vislevel']}: {recs[0]['page']} (no infobox lists the id)")
        form = next((int(m) for m in c["forms"].split(",") if m and int(m) in wiki), None) if not recs and c else None
        if form is not None:
            recs = wiki[form]
            report(f"wiki-by-form {npc} {c['gameval']} '{c['name']}': {recs[0]['page']} (its multinpc form {form})")
        if len(recs) > 1:
            key = lambda r: tuple(r[k] for k in ["combat", "hitpoints", "max hit", "attack speed"] + COMBAT_FIELDS)
            if len({key(r) for r in recs}) > 1:
                conflicts += 1
                report(f"wiki-conflict {npc}: " + "; ".join(f"{r['page']}#{r['suffix']} cb {r['combat']} hp {r['hitpoints']}" for r in recs))
            recs.sort(key=lambda r: (r["page"], r["box"], int(r["suffix"] or 0)))
        if not c and not recs:
            report(f"encounter-npc-without-wiki {npc}: MONSTER_DATABASE row with no world spawn and no wiki Infobox Monster, no def")
            continue
        d = {"npc": npc, "page": None, "flags": 0, "poison": 0}
        gv = c["gameval"] if c else ""
        if recs:
            r = recs[0]
            d.update(page=r["page"], revid=r["revid"], name=clean(r["name"]) or r["page"], dropversion=clean(r["dropversion"]),
                     version=clean(r["version"]))
            d["combat"] = wint(r["combat"])
            d["hp"] = wint(r["hitpoints"])
            d["size"] = wint(r["size"])
            d["max_hit"], d["max_hit_fire"] = max_hits(r["max hit"])
            d["styles"] = style_mask(r["attack style"])
            d["speed"] = wint(r["attack speed"])
            for k in COMBAT_FIELDS:
                d[k] = wint(r[k])
            d["xpbonus"] = wtenths(r["xpbonus"])
            weak = clean(r["elementalweaknesstype"]).capitalize()
            d["weak_element"] = WEAK_ELEMENTS.index(weak) if weak in WEAK_ELEMENTS else 0xFF
            d["weak_pct"] = wint(r["elementalweaknesspercent"]) if weak in WEAK_ELEMENTS else 0
            agg = d["agg"] = clean(r["aggressive"]).lower()
            pois = clean(r["poisonous"]).lower()
            d["flags"] |= FLAG_AGGRESSIVE if agg.startswith("yes") else 0
            d["flags"] |= FLAG_POISONOUS if pois.startswith("yes") else 0
            d["flags"] |= FLAG_VENOMOUS if "venom" in pois else 0
            m = re.match(r"yes \((\d+)\)", pois)
            d["poison"] = int(m.group(1)) if m else 0
            immune = lambda res, old: wint(res) == 100 or clean(old).lower().startswith(("immune", "yes"))
            d["flags"] |= FLAG_IMMUNE_POISON if immune(r["poisonresistance"], r["immunepoison"]) else 0
            d["flags"] |= FLAG_IMMUNE_VENOM if immune(r["venomresistance"], r["immunevenom"]) else 0
            attrs = {a.strip().lower() for a in clean(r["attributes"]).split(",")}
            d["flags"] |= FLAG_UNDEAD if "undead" in attrs else 0
            d["flags"] |= FLAG_DEMON if "demon" in attrs else 0
            d["flags"] |= FLAG_SHADE if ("shade" in attrs or r["page"].endswith("Shade")) else 0
            d["flags"] |= FLAG_VAMPYRE if any(a.startswith("vampyre") for a in attrs) else 0
            d["flags"] |= FLAG_VAMPYRE2 if "vampyre2" in attrs else 0
            d["flags"] |= FLAG_DRAGON if "dragon" in attrs else 0
            sources_count["wiki"] += 1
        else:
            d.update(name=c["name"], dropversion="", combat=int(c["vislevel"]), hp=int(c["hitpoints"]), size=int(c["size"]),
                     max_hit=None, max_hit_fire=0, weak_element=0xFF, weak_pct=0, styles=0, speed=c["param"].get(14), flags=FLAG_CACHE_ONLY)
            for k, ck in [("att", "attack"), ("str", "strength"), ("def", "defence"), ("mage", "magic"), ("range", "ranged")]:
                d[k] = int(c[ck])
            for k in COMBAT_FIELDS[5:]:
                d[k] = None
            d["strbns"] = c["param"].get(10)
            sources_count["cache"] += 1
            report(f"cache-only {npc} {gv} '{c['name']}' cb {c['vislevel']} hp {c['hitpoints']} spawns {c['spawns']}")
        if c:
            for k, ck in [("combat", "vislevel"), ("hp", "hitpoints"), ("size", "size")]:
                if d[k] is None:
                    d[k] = int(c[ck])
            for k, ck in [("att", "attack"), ("str", "strength"), ("def", "defence"), ("mage", "magic"), ("range", "ranged")]:
                if d[k] is None:
                    d[k] = int(c[ck])
        if d["page"] in bosses:
            d["flags"] |= FLAG_BOSS
        d["attack_op"] = c["attack_op"] if c else 0

        orn, lc = openrune.get(gv, {}), lostcity.get(gv, {})
        aggressive = bool(d["flags"] & FLAG_AGGRESSIVE)
        mode = str(orn.get("huntMode", "")).removeprefix("stalk.") or lc.get("huntmode", "")
        armed = d.get("agg", "")
        d["hunt_mode"] = (HUNT_NONE if not aggressive else HUNT_ALWAYS if mode.startswith("aggressive") else
                          HUNT_ARMED if armed.startswith("yes, if wielding a weapon or wearing armour") else
                          HUNT_WEAPON if armed.startswith("yes, if wielding a weapon") else HUNT_LEVEL_GATED)
        if "huntRange" in orn:
            d["hunt_range"], hsrc = orn["huntRange"], "openrune"
        elif lc.get("huntrange"):
            d["hunt_range"], hsrc = int(lc["huntrange"]), "lostcity"
        else:
            d["hunt_range"], hsrc = (default_hunt, "default") if aggressive else (0, "passive")
        sources_count["hunt_" + hsrc] += 1
        melee_only = d["styles"] and not d["styles"] & (16 | 32 | 64)
        if "attackRange" in orn:
            d["attack_range"], asrc = orn["attackRange"], "openrune"
        elif lc.get("attackrange"):
            d["attack_range"], asrc = int(lc["attackrange"]), "lostcity"
        else:
            d["attack_range"], asrc = (1, "melee") if melee_only or not d["styles"] else (default_attack_far, "default")
        sources_count["attack_range_" + asrc] += 1
        d["max_range"] = orn.get("maxRange", rule(rules, "NPC_MAX_RANGE_DEFAULT"))
        sources_count["max_range_" + ("openrune" if "maxRange" in orn else "wiki_default")] += 1
        page = d["page"].casefold() if d["page"] else None
        d["retreat"] = RETREAT_ALWAYS if page in always else RETREAT_LOW_HP if page in low_hp else RETREAT_NEVER
        if page in never_tolerant or d["flags"] & FLAG_BOSS:
            d["tolerance"] = TOLERANCE_NEVER
        else:
            d["tolerance"] = slow_tolerance.get(page, rule(rules, "NPC_TOLERANCE_TICKS"))
        if npc == 319:
            d["hunt_range"], d["max_range"] = 16, 16
        elif npc in (2265, 2266, 2267):
            d["hunt_range"], d["max_range"] = 10, 12
            if npc == 2265 and not d["poison"]:
                d["poison"] = 4
        elif npc in (5947, 5961, 5963):
            d["hunt_range"], d["tolerance"] = 10, TOLERANCE_NEVER
        elif npc in (2520, 2521, 2522, 2523, 2524, 2525, 2526, 10717, 10718, 10719, 10720, 10721) and not d["styles"]:
            d["styles"] = 2  # OSRS_NPC_STYLE_SLASH (wiki infobox omits attack style)
        # Non-venomous OSRS_NPC_POISONOUS NPCs whose wiki infobox says "Yes" / "Yes (special attack)" without severity.
        if npc in (8609, 8615, 8616, 8617, 8618, 8619, 8620, 8621, 8622, 9561, 9562, 9563, 9564, 16667) and not d["poison"]:
            d["poison"] = 4
        # Project Rebalance defences (osrs-dps-calc monsters.json) missing from pinned wiki infoboxes.
        if npc == 2584:  # Abyssal leech
            d["dcrush"], d["dlight"], d["dheavy"] = 100, 10, 10
        elif npc == 2585:  # Abyssal guardian
            d["dcrush"], d["dlight"], d["dheavy"] = 70, 70, 70
        elif npc == 2586:  # Abyssal walker
            d["dcrush"], d["dlight"], d["dheavy"] = 10, 75, 75
        elif npc == 5079:  # Delrith (osrs-dps-calc monsters.json: att=11, str=10, def=5)
            d["att"], d["str"], d["def"] = 11, 10, 5
        elif npc == 16653 and not d["hp"]:  # TFA Animated Sword (wiki infobox omits hitpoints)
            d["hp"] = 80
        # Harmony Island Zombie pirates (versions 2..26): wiki base attack speed is 3, actual speed is 4 (monsters.json).
        if d["page"] == "Zombie pirate (Harmony Island)" and d["speed"] == 3:
            d["speed"] = 4
        for k, fallback in (("combat", 0), ("hp", 0), ("size", 1)):

            if not d[k] and (k == "size" or d[k] is None):
                report(f"{k}-unknown {npc} {d['name']} ({d['page']}), {fallback}")
                d[k] = fallback
        if d["max_hit"] is None:
            sources_count["max_hit_unknown"] += 1
            report(f"max-hit-unknown {npc} {d['name']} ({d['page']})")
            d["max_hit"] = 0
        if not d["speed"]:
            d["speed"] = c["param"].get(14, 4) if c else 4
            sources_count["speed_from_cache_or_default_4"] += 1
            report(f"speed-unknown {npc} {d['name']} ({d['page']}): cache attackrate or its default 4, {d['speed']}")
        for k in COMBAT_FIELDS:
            if d[k] is None:
                d[k] = 0
        d["db"] = npc in db_ids
        defs[npc] = d
    unmatched = [p for p in low_hp | always | never_tolerant | set(slow_tolerance) if p not in {d["page"] for d in defs.values()}]
    report(f"# behaviour-list pages with no world npc: {sorted(unmatched)}")
    print(f"defs: {dict(sources_count)}, {conflicts} ids with conflicting wiki versions (first kept)")
    return defs


def cross_check_cache(defs, cache) -> None:
    fields = [("combat", "vislevel"), ("hp", "hitpoints"), ("size", "size"), ("att", "attack"), ("def", "defence"), ("str", "strength"),
              ("range", "ranged"), ("mage", "magic")]
    bad = Counter()
    for npc, d in defs.items():
        c = cache.get(npc)
        if not c or not d["page"]:
            continue
        diffs = [f"{k} wiki {d[k]} cache {c[ck]}" for k, ck in fields if d[k] != int(c[ck])]
        if 14 in c["param"] and c["param"][14] != d["speed"]:
            diffs.append(f"speed wiki {d['speed']} cache {c['param'][14]}")
        if 10 in c["param"] and c["param"][10] != d["strbns"]:
            diffs.append(f"strbns wiki {d['strbns']} cache {c['param'][10]}")
        for x in diffs:
            bad[x.split()[0]] += 1
        if diffs:
            report(f"cache-disagree {npc} {d['name']} ({d['page']}): " + ", ".join(diffs))
    print(f"cache cross-check disagreements per field: {dict(bad)}")


def cross_check_dpscalc(defs, path) -> None:
    mons = {}
    for m in json.load(open(path)):
        mons.setdefault(m["id"], m)
    pairs = [("hp", lambda m: m["skills"]["hp"]), ("att", lambda m: m["skills"]["atk"]), ("str", lambda m: m["skills"]["str"]),
             ("def", lambda m: m["skills"]["def"]), ("mage", lambda m: m["skills"]["magic"]), ("range", lambda m: m["skills"]["ranged"]),
             ("speed", lambda m: m["speed"]), ("size", lambda m: m["size"]), ("attbns", lambda m: m["offensive"]["atk"]),
             ("strbns", lambda m: m["offensive"]["str"]), ("amagic", lambda m: m["offensive"]["magic"]),
             ("arange", lambda m: m["offensive"]["ranged"]), ("rngbns", lambda m: m["offensive"]["ranged_str"]),
             ("dstab", lambda m: m["defensive"]["stab"]), ("dslash", lambda m: m["defensive"]["slash"]),
             ("dcrush", lambda m: m["defensive"]["crush"]), ("dmagic", lambda m: m["defensive"]["magic"]),
             ("dlight", lambda m: m["defensive"]["light"]), ("dstandard", lambda m: m["defensive"]["standard"]),
             ("dheavy", lambda m: m["defensive"]["heavy"])]
    bad, seen = Counter(), 0
    for npc, d in defs.items():
        m = mons.get(npc)
        if not m or not d["page"]:
            continue
        seen += 1
        diffs = [f"{k} wiki {d[k]} dpscalc {f(m)}" for k, f in pairs if f(m) is not None and d[k] != f(m)]
        for x in diffs:
            bad[x.split()[0]] += 1
        if diffs:
            report(f"dpscalc-disagree {npc} {d['name']} ({d['page']}): " + ", ".join(diffs))
    print(f"dps-calc cross-check over {seen} shared ids, disagreements per field: {dict(bad)}")


# ---------------------------------------------------------------- items


class ItemResolver:
    def __init__(self, objs, wiki_rows):
        self.objs = objs
        self.by_exact = defaultdict(set)
        self.by_page = defaultdict(set)
        self.by_wiki = defaultdict(set)
        for r in wiki_rows:
            ids = {int(i) for i in r["ids"].split(",") if i}
            inm, pg = r["item_name"].casefold(), r["page"].casefold()
            if inm == pg:
                self.by_exact[pg] |= ids
            self.by_page[pg] |= ids
            self.by_wiki[inm] |= ids
            self.by_wiki[pg] |= ids
        self.by_cache = defaultdict(list)
        for i, o in objs.items():
            if o["form"] == "normal":
                self.by_cache[o["name"].casefold()].append(i)
        self.ambiguous: dict[str, list[int]] = {}
        self.unresolved: set[str] = set()

    def resolve(self, name: str, noted: bool):
        if name.endswith(" shortsword") and name.casefold() not in self.by_wiki:
            name = name[: -len("shortsword")] + "sword"  # wiki Steel shortsword: renamed from "Steel sword" on 3 November 2026, after the pinned items
        key = name.casefold()
        cands = []
        for bucket in (self.by_exact, self.by_page, self.by_wiki):
            cands = sorted(i for i in bucket.get(key, ()) if i in self.objs and self.objs[i]["form"] == "normal")
            if cands:
                break
        if not cands:
            cands = sorted(self.by_cache.get(key, []))
        if not cands:
            self.unresolved.add(name)
            return None
        if len(cands) > 1:
            named = [i for i in cands if self.objs[i]["name"] == name] or [i for i in cands if self.objs[i]["name"].casefold() == key]
            cands = named or cands
            if len(cands) > 1:
                self.ambiguous[name] = cands
        obj = cands[0]
        if noted:
            cert = int(self.objs[obj]["cert"])
            if cert < 0:
                self.unresolved.add(name + " (noted)")
                return None
            return cert
        return obj


# ---------------------------------------------------------------- drops

ITEM, TABLE, NOTHING = 0, 1, 2
COND_NONE, COND_WILDERNESS, COND_CATACOMBS, COND_LEGENDS, COND_CHAOS_TALISMAN_AREA, COND_NOT_WILDERNESS, COND_TBWT = 0, 1, 2, 3, 4, 5, 6
COSMETIC = re.compile(r"^(DropsTableHead|DropsTableBottom|[Rr]eflist|Average drop value|DropLogProject|.*TableInfo|Clear|Main|Listen|"
                      r"NamedRef|[Rr]efn|Efn|DropNote|Coins|GEP|HA|Alch|Yes|No|NA|NoCoins|mes|Section|plinkt|Sync|Collection log list|"
                      r"Map|Skilling success chart|Thieving info|SlayerDropValueTable|GDTValue|RDTValue|Cite\w*|PlainCite\w*|Set drop table sources|Set drops vars)$",
                      re.IGNORECASE)
STRIPPED = {"DropsLineClue": "clue", "WildernessSlayerDropTable": "slayer", "WildernessSlayerCaveDropTable": "slayer",
            "SuperiorDropTable": "slayer", "SuperiorDropTableTBL2": "slayer", "AverageSuperiorDrop": "slayer", "DropsLineSkill": "skilling",
            "SkillingTertiaryDropLines": "skilling", "ChasmOfFireContractsDropTable": "slayer", "DropsLineEcumenical": "ecumenical key"}
CLUE_NAME = re.compile(r"^(Clue scroll|Clue geode|Clue nest|Clue bottle|Scroll box|Challenge scroll|Casket \(|Reward casket|"
                       r"Key \((beginner|easy|medium|hard|elite|master)\)|Brimstone key|Larran's key|Ecumenical key)")
EXCEPTIONS_HEADER = ("# Drop tables that fail a gate: main rows do not sum to the stated denominator, or rows could not be compiled. Written by "
                     "gen_world_npcs.py as drops_exceptions.candidate.tsv, reviewed, copied here. Every failing table must be listed, every listed "
                     "table must fail.\ntable\treason\n")
SPOT_STRIPPED = {"Slayer's enchantment", "Larran's key", "Brimstone key", "Ecumenical key", "Imbued heart", "Eternal gem", "Mist battlestaff",
                 "Dust battlestaff"}
STATIC_TEMPLATES = {"Human drop table", "Human drop table members"}
SKIP_L2 = re.compile(r"pickpocket|free-to-play|thieving", re.IGNORECASE)


class Row:
    __slots__ = ("kind", "ref", "frac", "qty", "cond", "alt", "rolls", "dv", "name")

    def __init__(self, kind, ref, frac, qty=(1, 1), cond=COND_NONE, alt=None, rolls=1, dv="", name=""):
        self.kind, self.ref, self.frac, self.qty, self.cond, self.alt, self.rolls, self.dv, self.name = \
            kind, ref, frac, qty, cond, alt, rolls, dv, name

    def key(self):
        return (self.kind, self.ref, self.frac, self.qty, self.cond, self.alt)


class Table:
    def __init__(self, key):
        self.key = key
        self.always, self.preroll, self.main, self.tert = [], [], [], []
        self.before_tbwt = None
        self.problems: list[str] = []
        self.stated = None
        self.vars: dict[str, str] = {}
        self.total = 0
        self.rolls = 1


class Drops:
    def __init__(self, sources, resolver, out_dir):
        self.out_dir = out_dir
        self.sources = sources
        self.resolver = resolver
        self.tables: dict[str, Table] = {}
        self.order: list[str] = []
        self.rows: list = []
        self.stripped = Counter()
        self.ignored = Counter()
        self.members_alt: set[str] = set()
        self.shared_table("Rare drop table", "Rare drop table", "Rare drop table")
        self.shared_table("Gem drop table", "Gem drop table", "Gem Drop Table")
        self.shared_table("Mega-rare drop table", "Gem drop table", "Mega-rare drop table")
        gdt = self.tables["Gem drop table"]
        talis = [r for r in gdt.main if r.kind == ITEM and r.name in ("Chaos talisman", "Nature talisman")]
        if len(talis) != 2 or talis[0].frac != talis[1].frac:
            die("Gem drop table: expected one chaos and one nature talisman row of equal weight")
        t = Table("GDT talisman")
        t.main = [Row(ITEM, talis[0].ref if talis[0].name == "Chaos talisman" else talis[1].ref, Fraction(1), cond=COND_CHAOS_TALISMAN_AREA,
                      alt=(ITEM, talis[1].ref if talis[0].name == "Chaos talisman" else talis[0].ref), name="Chaos talisman")]
        self.add_table(t)
        gdt.main = [r for r in gdt.main if r not in talis] + [Row(TABLE, "GDT talisman", talis[0].frac, name="GDT talisman")]
        for r in gdt.main:
            if r.kind == TABLE and r.ref == "Mega-rare drop table":
                r.cond, r.alt = COND_LEGENDS, (TABLE, "GDT talisman")
        for k in ("Rare drop table", "Gem drop table", "Mega-rare drop table"):
            self.finish(self.tables[k])
        for page in SHADE_CHESTS:
            self.chest_table(page)

    # -- table registry

    def add_table(self, t: Table) -> None:
        if t.key not in self.tables:
            self.order.append(t.key)
        self.tables[t.key] = t
        if not t.total:
            self.finish(t)

    def finish(self, t: Table) -> None:
        if t.before_tbwt is not None:
            die(f"{t.key}: {t.before_tbwt.name} dropped before Tai Bwo Wannai Trio needs a matching 'during and after' row")
        if not t.main:
            t.total = 0
            return
        den = math.lcm(*(r.frac.denominator for r in t.main))
        t.stated = den
        weights = [r.frac * den for r in t.main]
        if any(w.denominator != 1 for w in weights):
            t.problems.append("main weights are not integers over the common denominator")
        t.total = int(sum(weights))
        rolls = {r.rolls for r in t.main}
        if len(rolls) > 1:
            t.problems.append(f"main rows disagree on rolls {sorted(rolls)}")
        t.rolls = max(rolls)
        pre = sum((r.frac for r in t.preroll if not wild_alt(r)), Fraction(0))
        for r in t.main:
            r.frac = r.frac * den
        if t.total != t.stated:
            if t.preroll and Fraction(t.total, t.stated) == 1 - pre:
                t.problems.append(f"SUM main rows sum to {t.total} of {t.stated}, the pre-roll takes the rest, rolled over {t.total}")
            elif t.total < t.stated:
                t.main.append(Row(NOTHING, 0, Fraction(t.stated - t.total), name="Nothing (implicit)"))
                t.problems.append(f"SUM main rows sum to {t.total} of {t.stated}, implicit Nothing {t.stated - t.total}")
                t.total = t.stated
            else:
                t.problems.append(f"SUM main rows sum to {t.total} of {t.stated}, rolled over {t.total}")

    def shared_table(self, key, page, l2):
        t = Table(key)
        body = dict(sections(self.sources[page]["text"], 2))[l2]
        self.parse_section_rows(t, body, "", "main")
        t.always, t.preroll, t.tert = [], [], []
        self.tables[key] = t
        self.order.append(key)

    def chest_table(self, page):
        """A Shade catacombs chest (wiki <Metal> Chest (<colour>)): its Possible rewards rolled once, swamp paste always; of the Tertiary
        rows the coins are the chest effect's (world_mortton.h: a third of a roll over the loot's value) and the flamtaer bag is left out."""
        t = Table(page)
        for head, body in sections(dict(sections(self.sources[page]["text"], 2))["Possible rewards"], 3):
            if head == "Tertiary":
                body = "\n".join(line for line in body.split("\n") if "name=Swamp paste|" in line)
            self.parse_section_rows(t, body, "", "main")
        self.add_table(t)

    # -- templates as sub-tables

    def vardefine_table(self, name: str, pos: list[str], named: dict[str, str]):
        src = self.sources.get("Template:" + name)
        if not src:
            return None
        text = src["text"]
        inc = re.search(r"<includeonly>(.*?)</includeonly>", text, re.DOTALL)
        text = inc.group(1) if inc else text
        m = re.search(r"\{\{#vardefine:(\w+)\|\{\{#expr:\{\{\{1\}\}\}/(\d+)\}\}\}\}", text)
        if not m:
            return None
        var, den = m.group(1), int(m.group(2))
        qty_arg = pos[1] if len(pos) > 1 else None
        key = f"{name}|{qty_arg or ''}|{named.get('multiplier', '')}"
        if key in self.tables:
            return key
        t = Table(key)
        params = {k.lower(): v for k, v in named.items()} | ({"2": qty_arg} if qty_arg else {})
        prev = None
        while text != prev:
            prev = text
            text = re.sub(r"\{\{\{(\w+)\|([^{}]*)\}\}\}", lambda mm: params.get(mm.group(1).lower(), mm.group(2)), text)
            text = re.sub(r"\{\{#expr:([^{}#]*)\}\}", lambda mm: fmt_num(eval_arith(mm.group(1))), text)
        for chunk in text.split("{{DropsLine")[1:]:
            chunk = chunk[: close_of(chunk)]
            args = {m.group(1).lower(): m.group(2).strip() for p in split_args(chunk) for m in [re.match(r"\s*(\w+)\s*=(.*)$", p, re.DOTALL)] if m}
            w = re.search(r"\(\s*([\d.]+)\s*\*\s*\{\{#var:" + var + r"\}\}\)", args.get("rarity", ""))
            if "name" not in args or not w:
                t.problems.append(f"template {name}: unparsed row {chunk[:60]!r}")
                continue
            qtext = args.get("quantity", "1")
            qty, noted, ok = parse_qty(qtext)
            item = args["name"].strip()
            obj = self.resolver.resolve(item, noted)
            if obj is None or not ok or isinstance(qty, list):
                t.problems.append(f"template {name}: item {item!r} quantity {qtext!r}")
                continue
            t.main.append(Row(ITEM, obj, Fraction(Decimal(w.group(1))) / den, qty, name=item))
        self.add_table(t)
        return key

    def general_seed_table(self, level: int):
        key = f"GeneralSeedDropLines|{level}"
        if key in self.tables:
            return key
        text = self.sources["Module:GeneralSeedDropLines"]["text"]
        bands = []
        for m in re.finditer(r"\[(\d+)\]\s*=\s*\{(.*?)\n\t\}", text, re.DOTALL):
            band = Table(f"GeneralSeedDropLines band {m.group(1)}")
            for it in re.finditer(r"item = '([^']+)', quantity = (\d+), rate = '(\d+)/(\d+)'", m.group(2)):
                obj = self.resolver.resolve(it.group(1), False)
                if obj is None:
                    band.problems.append(f"seed item {it.group(1)}")
                    continue
                band.main.append(Row(ITEM, obj, Fraction(int(it.group(3)), int(it.group(4))), (int(it.group(2)), int(it.group(2))),
                                     name=it.group(1)))
            if band.key not in self.tables:
                self.add_table(band)
            bands.append((int(m.group(1)), band.key))
        cc, prev = level * 10, 0
        t = Table(key)
        for limit, bkey in sorted(bands):
            span = min(limit, cc) - prev
            if span > 0:
                t.main.append(Row(TABLE, bkey, Fraction(span, cc), name=bkey))
            prev = limit
            if limit >= cc:
                break
        self.add_table(t)
        return key

    def catacombs_rows(self, named: dict[str, str]) -> list[Row]:
        hp = int(clean(named["hitpoints"]))
        shard = self.resolver.resolve("Ancient shard", False)
        rows = [Row(ITEM, shard, Fraction(1, math.floor(Fraction(2, 3) * (500 - min(hp, 400)))), cond=COND_CATACOMBS, name="Ancient shard")]
        if "dark totem" not in self.tables:
            t = Table("dark totem")
            t.main = [Row(ITEM, self.resolver.resolve(n, False), Fraction(1, 3), name=n) for n in ("Dark totem base", "Dark totem middle",
                                                                                                  "Dark totem top")]
            self.add_table(t)
        rows.append(Row(TABLE, "dark totem", Fraction(1, 500 - hp), cond=COND_CATACOMBS, name="dark totem"))
        return rows

    def fossil_table(self, numulite: int) -> str:
        key = f"FossilDropLines|{numulite}"
        if key in self.tables:
            return key
        text = self.sources["Template:FossilDropLines"]["text"]
        rows = []
        for name, inner, _, _ in calls(text):
            if not name.startswith("DropsLine"):
                continue
            _, named = args_of(inner)
            item = clean(named["name"])
            r = named["rarity"]
            m_den = re.search(r"\*(\d+)\s+round", r)
            m_num = re.search(r"(\d+)\*\{\{\{fossil", r)
            if not m_den:
                die(f"Template:FossilDropLines: unparsed rarity {r!r}")
            rate = Fraction(int(m_num.group(1)) if m_num else 1, int(m_den.group(1)))
            qty = (5, 5 if numulite <= 1 else numulite + 4) if item == "Numulite" else (1, 1)
            obj = self.resolver.resolve(item, False)
            if obj is None:
                die(f"Template:FossilDropLines: unresolved item {item!r}")
            rows.append((obj, rate, qty, item))
        total = sum((r[1] for r in rows), Fraction(0))
        if total != Fraction(2, 35):
            die(f"Template:FossilDropLines: expected sum 2/35, got {total}")
        t = Table(key)
        t.main = [Row(ITEM, obj, rate / total, qty, name=item) for obj, rate, qty, item in rows]
        self.add_table(t)
        return key

    def init_revenants(self) -> None:
        if "Revenants unique" in self.tables:
            return
        text = self.sources["Template:Revenants/Drops"]["text"]
        uniq, good, med = Table("Revenants unique"), Table("Revenants good"), Table("Revenants mediocre")
        self.rev_secondary, self.rev_champs = [], {}
        for h3, b3 in sections(text, 3):
            if h3 == "Unique (on-task)":
                continue
            if h3 == "Tertiary":
                for m in re.finditer(r"\|\s*(Revenant [a-z ]+?)\s*=\s*\{\{DropsLine\|([^}]+)\}\}", b3):
                    _, named = args_of("DropsLine|" + m.group(2))
                    item = clean(named["name"])
                    obj = self.resolver.resolve(item, False)
                    if obj is None:
                        die(f"Template:Revenants/Drops: unresolved champion scroll {item!r}")
                    self.rev_champs[m.group(1).strip()] = (obj, item)
                continue
            for name, inner, _, _ in calls(b3):
                if name != "DropsLine":
                    continue
                _, named = args_of(inner)
                item = clean(named["name"])
                if item in ("Revenant ether", "Coins"):
                    continue
                qty, noted, ok = parse_qty(clean(named.get("quantity", "1")))
                obj = self.resolver.resolve(item, noted)
                if obj is None or not ok or isinstance(qty, list):
                    die(f"Template:Revenants/Drops: bad row {item!r} qty {named.get('quantity')!r}")
                r = named.get("rarity", "")
                if h3 == "Unique":
                    m = re.search(r"\*26\.667\*([\d.]+)", r)
                    if not m:
                        die(f"Template:Revenants/Drops: bad unique rarity {r!r}")
                    uniq.main.append(Row(ITEM, obj, Fraction(1) / Fraction(Decimal(m.group(1))), qty, name=item))
                elif h3 == "Secondary":
                    m = re.search(r"/(\d+)\s+round", r)
                    if not m:
                        die(f"Template:Revenants/Drops: bad secondary rarity {r!r}")
                    self.rev_secondary.append((obj, qty, int(m.group(1)), item))
                elif "{{#var:A}}*40" in r:
                    m = re.search(r"\*40(?:/(\d+))?", r)
                    good.main.append(Row(ITEM, obj, Fraction(int(m.group(1)) if m.group(1) else 1, 40), qty, name=item))
                elif "{{#var:mediocreStandardChance}}" in r:
                    m = re.search(r"/(\d+)\s+round", r)
                    if not m:
                        die(f"Template:Revenants/Drops: bad mediocre rarity {r!r}")
                    med.main.append(Row(ITEM, obj, Fraction(int(m.group(1)), 198), qty, name=item))
        good.main.append(Row(NOTHING, 0, Fraction(1, 40), name="Nothing"))
        for sub in (uniq, good, med):
            self.add_table(sub)
            if sub.problems:
                die(f"Template:Revenants/Drops: {sub.key} problems {sub.problems}")

    def revenant_table(self, d) -> str:
        self.init_revenants()
        cb = d["combat"]
        key = f"{d['page']}#Drops#"
        if key in self.tables:
            return key
        A = 2200 // math.isqrt(cb)
        B = 15 + ((cb + 60) ** 2) // 200
        ether = self.resolver.resolve("Revenant ether", False)
        coins = self.resolver.resolve("Coins", False)
        bag = self.resolver.resolve("Looting bag", False)
        sec_key = f"Revenants secondary|{cb}"
        if sec_key not in self.tables:
            sec = Table(sec_key)
            den = 250 - cb
            sec.main = [Row(ITEM, obj, Fraction(w, den), qty, name=item) for obj, qty, w, item in self.rev_secondary]
            sec.main.append(Row(NOTHING, 0, Fraction(den - sum(w for _, _, w, _ in self.rev_secondary), den), name="Nothing"))
            self.add_table(sec)
        t = Table(key)
        t.always.append(Row(ITEM, ether, Fraction(1), (2, (math.isqrt(cb) + 1) * 2), name="Revenant ether"))
        t.always.append(Row(TABLE, sec_key, Fraction(1), name="Secondary"))
        t.main.append(Row(TABLE, "Revenants good", Fraction(1, A), name="Revenants good"))
        t.main.append(Row(TABLE, "Revenants mediocre", Fraction(min(A, B) - 1, A), name="Revenants mediocre"))
        if A > B:
            t.main.append(Row(ITEM, coins, Fraction(A - B, A), (1, 1 + 25 * math.isqrt(cb)), name="Coins"))
        t.tert.append(Row(TABLE, "Revenants unique", Fraction(3, 80 * A), name="Revenants unique"))
        t.tert.append(Row(ITEM, bag, Fraction(1, 15 if cb < 10 else 3 if cb > 50 else 150 // cb), name="Looting bag"))
        if d["page"] in self.rev_champs:
            cobj, cname = self.rev_champs[d["page"]]
            t.tert.append(Row(ITEM, cobj, Fraction(1, 5000), name=cname))
        self.finish(t)
        self.add_table(t)
        return key

    # -- monster pages

    def monster_table(self, d) -> str | None:
        text = PAGE_INDEX[d["page"]]["drops"]
        if not text.strip():
            if d["page"].startswith("Revenant "):
                return self.revenant_table(d)
            return None
        l2 = [(h, b) for h, b in sections(text, 2) if h and "drop" in h.lower() and not SKIP_L2.search(h)]
        if not l2:
            return None
        keyed = []
        for h, b in l2:
            m = re.fullmatch(r"Drops(?: \((.+)\))?", h)
            lv = re.fullmatch(r"Level (.+?) drops(?: \(.*\))?", h)
            if m:
                keyed.append((norm(m.group(1) or ""), None, h, b))
            elif lv:
                levels = set()
                for a, z in re.findall(r"(\d+)(?:\s*[\u2013-]\s*(\d+))?", lv.group(1)):
                    levels |= set(range(int(a), int(z or a) + 1))
                keyed.append((None, levels, h, b))
            else:
                keyed.append((norm(h.removesuffix(" drops")), None, h, b))
        dv = d["dropversion"]
        if not dv and d.get("version"):
            all_heads = {norm(clean(v)) for v in re.findall(r"\{\{DropsTableHead\|dropversion=([^|}]*)", text)} - {""}
            if norm(d["version"]) in all_heads:
                dv = d["version"]
        dvs = dv_set(dv)
        picks = [
            [k for k in keyed if k[0] is not None and k[0] in dvs - {""}],
            [k for k in keyed if (dvs - {""}) & {norm(clean(v)) for v in re.findall(r"\{\{DropsTableHead\|dropversion=([^|}]*)", k[3])}],
            [k for k in keyed if k[1] and d["combat"] in k[1]],
            [k for k in keyed if any(x and re.search(r"\b" + re.escape(x) + r"\b", norm(k[2])) for x in dvs)],
            [k for k in keyed if k[0] == ""],
            [k for k in keyed if not any(w in norm(k[2]) and w not in norm(dv) for w in ("wilderness slayer cave", "catacombs"))],
        ]
        chosen = next((p[0][2:] for p in picks if len(p) == 1), None)
        key = f"{d['page']}#{chosen[0] if chosen else '?'}#{','.join(sorted(dvs))}"
        if key in self.tables:
            return key
        t = Table(key)
        if not chosen:
            t.problems.append(f"no drop section for version '{dv}' / level {d['combat']} among {[k[2] for k in keyed]}")
            self.add_table(t)
            return key
        body = self.expand_static(chosen[1])
        heads = {norm(clean(v)) for v in re.findall(r"\{\{DropsTableHead\|dropversion=([^|}]*)", body)} - {""}
        if dv and len(heads) == 1 and not heads & dv_set(dv):
            dv = ",".join(sorted(heads))
        for h3, b3 in sections(body, 3):
            if h3 in ("Minor drops", "Frozen tears"):
                sub = Table(key + "#" + ("minor" if h3 == "Minor drops" else h3.lower().replace(" ", "_")))
                self.parse_section_rows(sub, b3, dv, "main")
                self.finish(sub)
                self.add_table(sub)
                t.always.append(Row(TABLE, sub.key, Fraction(1), name=h3))
                continue
            subs = sections(b3, 4)
            versions = {clean(v) for v in re.findall(r"\{\{DropsTableHead\|dropversion=([^|}]*)", b3)}
            section_dv = versions.pop() if len(subs) > 1 and len(versions) == 1 else ""
            for h4, b4 in subs:
                h = h4 or h3
                low = h.lower()
                bucket = "preroll" if "pre-roll" in low else "tert" if ("tertiary" in low or "tertiary" in h3.lower()) else "always" if h == "100%" else "main"
                self.parse_section_rows(t, b4, dv, bucket, section_dv)
        self.finish(t)
        self.add_table(t)
        return key

    def expand_static(self, text: str) -> str:
        out, last = [], 0
        for name, inner, s, e in calls(text):
            if name in STATIC_TEMPLATES:
                pos, named = args_of(inner)
                src = self.sources["Template:" + name]["text"]
                body = re.search(r"<includeonly>(.*?)</includeonly>", src, re.DOTALL).group(1)
                body = re.sub(r"\{\{\{dropversion\|\}\}\}", named.get("dropversion", ""), body)
                out += [text[last:s], body]
                last = e
        return "".join(out) + text[last:]

    def parse_section_rows(self, t: Table, body: str, dv: str, bucket: str, section_dv: str = "") -> None:
        head_dv = section_dv
        for name, inner, _, _ in calls(body):
            pos, named = args_of(inner)
            if name == "DropsTableHead":
                head_dv = clean(named.get("dropversion", ""))
                continue
            if name == "DropsTableBottom":
                head_dv = section_dv
                continue
            if name.startswith("#vardefine:"):
                t.vars[name.split(":", 1)[1].strip()] = pos[0] if pos else ""
                continue
            if name in STRIPPED:
                self.stripped[STRIPPED[name]] += 1
                continue
            if COSMETIC.match(name):
                continue
            if name not in ("DropsLine", "DropsLineReward", "GemDropTable", "RareDropTable", "GeneralSeedDropLines", "CatacombsDropTable") and \
                    "Template:" + name not in self.sources:
                self.ignored[name] += 1
                continue
            row_dv = clean(named.get("dropversion", "")) or head_dv
            if row_dv and norm(row_dv) not in dv_set(dv):
                continue
            if name in ("DropsLine", "DropsLineReward"):
                self.drops_line(t, named, bucket)
            elif name == "GemDropTable":
                self.sub_row(t, bucket, "Gem drop table", pos[0] if pos else "", named)
            elif name == "RareDropTable":
                self.sub_row(t, bucket, "Rare drop table", pos[0] if pos else "", named)
                if len(pos) > 1 and pos[1]:
                    self.sub_row(t, bucket, "Gem drop table", pos[1], named)
            elif name == "GeneralSeedDropLines":
                level = int(clean(pos[1]))
                self.sub_row(t, bucket, self.general_seed_table(level), pos[0], named)
            elif name == "CatacombsDropTable":
                rows = self.catacombs_rows(named)
                for r in rows:
                    r.rolls = 1
                t.tert.extend(rows)
            elif name == "FossilDropLines":
                fossil = Fraction(Decimal(clean(named.get("fossil", "1"))))
                access = Fraction(Decimal(clean(named.get("access", "1"))))
                numulite = int(clean(named.get("numulite", "10")))
                t.tert.append(Row(TABLE, self.fossil_table(numulite), Fraction(2, 35) * fossil * access, name=f"FossilDropLines|{numulite}"))
            else:
                key = self.vardefine_table(name, pos, named)
                if key is None:
                    t.problems.append(f"unsupported template {name}")
                    continue
                self.sub_row(t, bucket, key, pos[0] if pos else "", named)

    def expand_vars(self, t: Table, text: str) -> str:
        prev = None
        while text != prev:
            prev = text
            text = re.sub(r"\{\{#var:\s*(\w+)\s*\}\}", lambda mm: t.vars.get(mm.group(1), mm.group(0)), text)
            text = re.sub(r"\{\{#expr:([^{}]*)\}\}", lambda mm: fmt_num(eval_arith(re.sub(r"\bround\s+\d+", "", mm.group(1)))), text)
        return text

    def sub_row(self, t: Table, bucket: str, key: str, rate: str, named: dict[str, str]) -> None:
        f = fraction(clean(rate))
        if f is None:
            t.problems.append(f"sub-table {key} rate {rate!r}")
            return
        rolls = wint(named.get("rolls", "")) or 1
        getattr(t, bucket).append(Row(TABLE, key, f, rolls=rolls, name=key))

    def drops_line(self, t: Table, named: dict[str, str], bucket: str) -> None:
        raw_name = clean(named.get("name", "")).split("#")[0].strip()
        namenotes = named.get("namenotes", "")
        if "{{(f)}}" in namenotes.replace(" ", ""):
            self.stripped["f2p only"] += 1
            return
        if CLUE_NAME.match(raw_name):
            self.stripped["clue"] += 1
            return
        rarity_raw = named.get("rarity", "")
        if "Brimstone rarity" in rarity_raw:
            self.stripped["slayer"] += 1
            return
        rarity = clean(self.expand_vars(t, rarity_raw))
        if fraction(rarity) is None and re.fullmatch(r"[\d./()*+\- ]+", rarity) and "/" in rarity:
            v = eval_arith(rarity)
            rarity = f"{v.numerator}/{v.denominator}"
        notes = named.get("raritynotes", "") + " " + namenotes
        if re.search(r"(?:only dropped|dropped only) during (?:the )?\[\[", notes, re.IGNORECASE):
            self.stripped["quest"] += 1
            return
        cond = COND_WILDERNESS if re.search(r"only (?:be )?dropped[^.<]*\bWilderness", notes, re.IGNORECASE) else COND_NONE
        alt = fraction(clean(named.get("altrarity", "")))
        wild_alt = None
        if alt is not None and re.search(r"\bmembers\b", notes, re.IGNORECASE) and not re.search(r"only dropped in \[\[members", notes, re.IGNORECASE):
            rarity = f"{alt.numerator}/{alt.denominator}"
            self.stripped["members-world alternate rarity used"] += 1
            self.members_alt.add(raw_name)
        elif alt is not None and re.search(r"Wilderness", notes) and bucket != "main" and cond == COND_NONE:
            wild_alt = alt
        rolls = wint(named.get("rolls", "")) or 1
        if raw_name in ("Gem drop table", "Rare drop table", "Mega-rare drop table"):
            f = fraction(rarity)
            if f is None:
                t.problems.append(f"{raw_name} rarity {rarity!r}")
                return
            getattr(t, bucket).append(Row(TABLE, raw_name, f, cond=cond, rolls=rolls, name=raw_name))
            return
        if rarity.lower() == "always":
            kind_bucket, f = "always", Fraction(1)
        else:
            f = fraction(rarity)
            kind_bucket = bucket if bucket != "always" else "tert"
            if f is None:
                t.problems.append(f"row {raw_name!r} rarity {rarity!r}")
                return
        if raw_name == "Nothing":
            getattr(t, kind_bucket).append(Row(NOTHING, 0, f, rolls=rolls, name="Nothing"))
            return
        qty, noted, ok = parse_qty(clean(named.get("quantity", "1")) + (" (noted)" if "noted" in namenotes.lower() else ""))
        if not ok:
            t.problems.append(f"row {raw_name!r} quantity {named.get('quantity')!r}")
            return
        obj = self.resolver.resolve(raw_name, noted)
        if obj is None:
            t.problems.append(f"row {raw_name!r} unresolved item")
            return
        if isinstance(qty, list):
            sub = Table(f"choice {obj} {qty}")
            sub.main = [Row(ITEM, obj, Fraction(1, len(qty)), (q, q), name=raw_name) for q in qty]
            self.add_table(sub)
            getattr(t, kind_bucket).append(Row(TABLE, sub.key, f, cond=cond, rolls=rolls, name=raw_name))
            self.stripped["quantity choices as uniform sub-table"] += 1
            return
        if wild_alt is not None:
            getattr(t, kind_bucket).append(Row(ITEM, obj, f, qty, cond=COND_NOT_WILDERNESS, rolls=rolls, name=raw_name))
            getattr(t, kind_bucket).append(Row(ITEM, obj, wild_alt, qty, cond=COND_WILDERNESS, rolls=rolls, name=raw_name + " (Wilderness)"))
            self.stripped["Wilderness alternate rarity as a second row"] += 1
            return
        tbwt = re.search(r"dropped (before|during and after) \[\[Tai Bwo Wannai Trio\]\]", notes)
        if tbwt and tbwt.group(1) == "before":
            if t.before_tbwt is not None:
                die(f"{t.key}: {raw_name} would replace unpaired {t.before_tbwt.name} dropped before Tai Bwo Wannai Trio")
            t.before_tbwt = Row(ITEM, obj, f, qty, rolls=rolls, name=raw_name)
            return
        if tbwt:
            before = t.before_tbwt
            if before is None or (before.frac, before.qty, kind_bucket) != (f, qty, "always"):
                die(f"{t.key}: {raw_name} dropped during and after Tai Bwo Wannai Trio needs an always row dropped before it, listed first")
            t.before_tbwt = None
            getattr(t, kind_bucket).append(Row(ITEM, obj, f, qty, cond=COND_TBWT, alt=(ITEM, before.ref), rolls=rolls, name=raw_name))
            self.stripped["Tai Bwo Wannai Trio drop swap as one row (its alt the drop before the quest)"] += 1
            return
        getattr(t, kind_bucket).append(Row(ITEM, obj, f, qty, cond=cond, rolls=rolls, name=raw_name))

    # -- gates

    def check_exceptions(self, rows) -> None:
        listed = {r["table"]: r["reason"] for r in rows}
        failing = {k: t.problems for k, t in self.tables.items() if t.problems}
        for k, probs in sorted(failing.items()):
            report(f"table-problem {k}: " + " | ".join(probs))
        current = {k: " | ".join(p) for k, p in failing.items()}
        missing = sorted(k for k in current if listed.get(k) != current[k])
        stale = sorted(set(listed) - set(current))
        if self.resolver.unresolved:
            report("unresolved-items: " + ", ".join(sorted(self.resolver.unresolved)))
        for name, c in sorted(self.resolver.ambiguous.items()):
            report(f"ambiguous-item {name}: {c} (first kept)")
        sums = sum(1 for p in failing.values() if all(x.startswith("SUM") for x in p))
        report("ignored-templates: " + json.dumps(dict(self.ignored.most_common())))
        print(f"drops: {len(self.tables)} tables, {len(failing)} with problems ({sums} only a sum mismatch), {len(missing)} not in "
              f"drops_exceptions.tsv, {len(stale)} stale exceptions, stripped {dict(self.stripped)}, "
              f"{len(self.resolver.unresolved)} unresolved item names, {len(self.resolver.ambiguous)} ambiguous")
        with open(os.path.join(self.out_dir, "drops_exceptions.candidate.tsv"), "w") as f:
            f.write(EXCEPTIONS_HEADER)
            for k, probs in sorted(failing.items()):
                f.write(f"{k}\t{' | '.join(probs)}\n")
        report("missing-exceptions: " + json.dumps(missing))
        report("stale-exceptions: " + json.dumps(stale))
        if (missing or stale) and os.environ.get("GEN_WORLD_NPCS_STRICT") == "1":
            die(f"{len(missing)} failing tables are not listed in drops_exceptions.tsv with their current reason, {len(stale)} listed tables pass. "
                f"Review drops_exceptions.candidate.tsv: {missing[:5]} {stale[:5]}")

    def flatten(self, key: str, scale: Fraction, out: dict) -> None:
        t = self.tables[key]
        for r in t.always:
            self.flat_row(r, scale, out)
        for r in t.preroll + t.tert:
            self.flat_row(r, scale * r.frac, out)
        miss = 1 - sum((r.frac for r in t.preroll if not wild_alt(r)), Fraction(0))
        for r in t.main:
            self.flat_row(r, scale * miss * Fraction(r.frac) / t.total * t.rolls, out)

    def flat_row(self, r: Row, p: Fraction, out: dict) -> None:
        if wild_alt(r):
            return
        if r.kind == ITEM:
            out[r.name] = out.get(r.name, 0) + p
        elif r.kind == TABLE:
            self.flatten(r.ref, p, out)

    def spot_check(self, wiki_rows, defs) -> None:
        """Compiled marginal rate per item against the wiki dropsline bucket, which the wiki computes from the same page. Rows the
        world strips by design (clue, slayer task, f2p-only) are left out of both sides."""
        by_sub = defaultdict(lambda: defaultdict(float))
        for r in wiki_rows:
            f = Fraction(1) if r["rarity"].lower() == "always" else fraction(r["rarity"])
            if f is None or r["drop_type"] not in ("combat", ""):
                continue
            if "(f)" in r["name_notes"] or CLUE_NAME.match(r["item"]) or r["item"] in SPOT_STRIPPED:
                continue
            by_sub[r["page_sub"].lower()][r["item"].split("#")[0]] += float(f)
        checked, exact = 0, 0
        for page in sorted({r["page"] for r in wiki_rows}):
            ds = [d for d in defs.values() if (d["page"] or "").lower() == page.lower() and d.get("drop_key")]
            if not ds:
                report(f"spot-check {page}: no compiled table")
                continue
            d = min(ds, key=lambda d: (len(d["dropversion"]), d["npc"]))
            heading, dvs = d["drop_key"].split("#")[1], dv_set(d["dropversion"])
            lp = page.lower()
            subs = {lp, f"{lp}#{heading.lower()}"} | {s for s in by_sub if s.startswith(lp + "#") and norm(s.split("#", 1)[1]) in dvs}
            if not subs & set(by_sub):
                report(f"spot-check {page} ({d['drop_key']}): no wiki rows under {sorted(subs)}, not checked")
                continue
            want = defaultdict(float)
            for s in subs:
                for item, v in by_sub.get(s, {}).items():
                    want[item] += v
            got: dict = {}
            self.flatten(d["drop_key"], Fraction(1), got)
            tal = "Chaos or nature talisman"
            got[tal] = got.pop("Chaos talisman", 0) + got.pop("Nature talisman", 0)
            want[tal] = max(want.pop("Chaos talisman", 0), want.pop("Nature talisman", 0))
            bad, members = [], []
            for item in sorted(set(want) | set(got)):
                w, g = want.get(item, 0.0), float(got.get(item, 0))
                if abs(w - g) <= max(0.005 * max(w, g), 1e-9) or (w > 0 and g > 0 and abs(1 / w - 1 / g) < 1.05):
                    continue
                (members if item in self.members_alt else bad).append(f"{item} wiki {w:.6g} ours {g:.6g}")
            if members:
                report(f"spot-check {page}: members-world rate where the wiki bucket shows the free-to-play one: " + "; ".join(members))
            checked += 1
            exact += not bad
            report(f"spot-check {page} ({d['drop_key']}, wiki rows {sorted(subs & set(by_sub))}): {'OK' if not bad else 'DIFF ' + '; '.join(bad)}")
        print(f"spot-check: {checked} pages against the wiki dropsline bucket, {exact} agree on every item")

    def check_shared_against_modules(self) -> None:
        for module, key, var in (("Module:RareDropLines", "Rare drop table", "rdt_rate"), ("Module:GemDropLines", "Gem drop table", "rate")):
            text = self.sources[module]["text"]
            calc = text[text.index("function calculate"):text.index("function make_row")]
            calc = calc.split("elseif chaostalisman then")[0] + calc[calc.index("table.insert(results, {\n\t\titem = 'Uncut diamond'") if
                                                                      "item = 'Uncut diamond'" in calc else len(calc):]
            want = {}
            for m in re.finditer(r"item = '([^']+)',.*?rarity = ([^\n]+?),?\n", calc, re.DOTALL):
                expr = m.group(2).replace(var, "1").replace("gdt_rate", "0")
                want.setdefault(m.group(1), eval_arith(expr))
            got: dict = {}
            self.flatten(key, Fraction(1), got)
            got["Nature talisman"] = got.get("Chaos talisman", 0)
            bad = [f"{i} module {float(w):.6g} ours {float(got.get(i, 0)):.6g}" for i, w in want.items()
                   if i != "Nothing" and abs(float(w) - float(got.get(i, 0))) > 1e-12]
            if bad:
                die(f"{key} disagrees with {module}: " + "; ".join(bad))
            print(f"{key}: flattened rates equal {module} for {len(want) - 1} items")

    # -- emission

    def emit(self, out_dir: str, objs) -> None:
        index = {k: i for i, k in enumerate(self.order)}
        tables, rows = [], []
        for k in self.order:
            t = self.tables[k]
            spans = []
            for part in (t.always, t.preroll, t.main, t.tert):
                spans.append((len(rows), len(part)))
                for r in part:
                    ref = r.ref if r.kind != TABLE else index[r.ref]
                    alt_kind, alt_ref = (NOTHING, 0) if r.alt is None else (r.alt[0], r.alt[1] if r.alt[0] != TABLE else index[r.alt[1]])
                    num, den = (int(r.frac), 0) if part is t.main else (r.frac.numerator, r.frac.denominator)
                    if r.kind == ITEM:
                        assert ref in objs, ref
                    rows.append((num, den, r.qty[0], r.qty[1], ref, r.kind, r.cond, alt_ref, alt_kind))
            tables.append((t.total, *[x for s in spans for x in s], t.rolls, int(bool(t.problems)), k))
        self.rows = rows
        assert len(tables) < 0xFFFF and len(rows) < 1 << 32
        with open(os.path.join(out_dir, "drops_generated.h"), "w") as f:
            f.write("/* Generated by ocean/osrs/tools/gen_world_npcs.py from the pinned wiki snapshot in ocean/osrs/tools/npc_data. Do not edit. */\n")
            f.write("#ifndef OSRS_DROPS_GENERATED_H\n#define OSRS_DROPS_GENERATED_H\n\n")
            f.write(f"#define OSRS_DROP_TABLE_COUNT {len(tables)}\n#define OSRS_DROP_ROW_COUNT {len(rows)}\n")
            for name in ("Rare drop table", "Gem drop table", "Mega-rare drop table", "GDT talisman"):
                f.write(f"#define OSRS_DROP_TABLE_{re.sub('[^A-Z]+', '_', name.upper()).strip('_')} {index[name]}\n")
            assert [index[c] for c in SHADE_CHESTS] == list(range(index[SHADE_CHESTS[0]], index[SHADE_CHESTS[0]] + len(SHADE_CHESTS)))
            f.write(f"#define OSRS_DROP_TABLE_SHADE_CHESTS {index[SHADE_CHESTS[0]]} /* 25 consecutive, metal-major: bronze to gold, red to purple */\n")
            f.write("\nstatic const OsrsDropRow OSRS_DROP_ROWS[OSRS_DROP_ROW_COUNT] = {\n")
            for r in rows:
                assert all(0 <= x < 1 << 64 for x in r[:2]) and all(0 <= x < 1 << 32 for x in r[2:4]), r
                f.write("    {%dull, %dull, %du, %du, %d, %d, %d, %d, %d},\n" % r)
            f.write("};\n\nstatic const OsrsDropTable OSRS_DROP_TABLES[OSRS_DROP_TABLE_COUNT] = {\n")
            for t in tables:
                assert t[0] < 1 << 64
                f.write("    {%dull, %du, %d, %du, %d, %du, %d, %du, %d, %d, %d}, /* %s */\n" % (*t[:-1], t[-1].replace("*/", "* /")))
            f.write("};\n\n#endif\n")


def wild_alt(r) -> bool:
    return r.cond == COND_WILDERNESS and r.name.endswith(" (Wilderness)")


def close_of(chunk: str) -> int:
    depth, i = 1, 0
    while depth:
        if chunk.startswith("{{", i):
            depth, i = depth + 1, i + 2
        elif chunk.startswith("}}", i):
            depth, i = depth - 1, i + 2
        else:
            i += 1
    return i - 2


def norm(s: str) -> str:
    return clean(s).lower().replace("\u2019", "'").strip()


def dv_set(dv: str) -> set[str]:
    return {norm(x) for x in dv.split(",") if norm(x) and norm(x) not in ("free-to-play", "f2p")} | {""}


def fmt_num(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"({f.numerator}/{f.denominator})"


def parse_qty(text: str):
    text = text.replace("–", "-").replace("—", "-")
    noted = "noted" in text.lower()
    text = re.sub(r"\(\s*noted\s*\)", "", text, flags=re.IGNORECASE).replace(",", "").strip()
    if not text or text.upper() == "N/A":
        return (1, 1), noted, True
    if ";" in text:
        parts = [p.strip() for p in text.split(";")]
        if all(p.isdigit() for p in parts):
            return [int(p) for p in parts], noted, True
        return None, noted, False
    m = re.fullmatch(r"(\d+)\s*(?:-\s*(\d+))?", text)
    if not m:
        return None, noted, False
    lo = int(m.group(1))
    hi = int(m.group(2)) if m.group(2) else lo
    return (lo, hi), noted, lo <= hi


def eval_arith(expr: str) -> Fraction:
    tokens = re.findall(r"\d+(?:\.\d+)?|[-+*/()]", expr)
    pos = 0

    def atom():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            v = add()
            pos += 1
            return v
        return Fraction(Decimal(tok))

    def mul():
        nonlocal pos
        v = atom()
        while pos < len(tokens) and tokens[pos] in "*/":
            op = tokens[pos]
            pos += 1
            v = v * atom() if op == "*" else v / atom()
        return v

    def add():
        nonlocal pos
        v = mul()
        while pos < len(tokens) and tokens[pos] in "+-":
            op = tokens[pos]
            pos += 1
            v = v + mul() if op == "+" else v - mul()
        return v

    return add()


# ---------------------------------------------------------------- emission


def emit_defs(defs, drops, out_dir) -> None:
    index = {k: i for i, k in enumerate(drops.order)}
    ids = sorted(defs)
    limit = max(ids) + 1
    with open(os.path.join(out_dir, "npc_defs_generated.h"), "w") as f:
        f.write("/* Generated by ocean/osrs/tools/gen_world_npcs.py from the pinned wiki snapshot in ocean/osrs/tools/npc_data and the live cache. "
                "Do not edit. */\n#ifndef OSRS_NPC_DEFS_GENERATED_H\n#define OSRS_NPC_DEFS_GENERATED_H\n\n")
        f.write(f"#define OSRS_NPC_DEF_COUNT {len(ids)}\n#define OSRS_NPC_ID_LIMIT {limit}\n\n")
        f.write("static const OsrsNpcDef OSRS_NPC_DEFS[OSRS_NPC_DEF_COUNT] = {\n")
        for npc in ids:
            d = defs[npc]
            table = index[d["drop_key"]] if d.get("drop_key") else 0xFFFF
            for k, hi in (("combat", 0xFFFF), ("hp", 0xFFFF), ("max_hit", 0xFFFF), ("size", 0xFF), ("speed", 0xFF),
                          ("hunt_range", 0xFF), ("max_range", 0xFF), ("attack_range", 0xFF)):
                if not 0 <= d[k] <= hi:
                    die(f"npc {npc} {d['name']}: {k} {d[k]} out of range")
            for k in COMBAT_FIELDS + ["max_hit_fire"]:
                if not -0x8000 <= d[k] < 0x8000:
                    die(f"npc {npc} {d['name']}: {k} {d[k]} out of int16 range")
            f.write("    {%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d},\n" % (
                npc, d["combat"], d["hp"], d["max_hit"], d["tolerance"], table, d["flags"], d["size"], d["speed"], d["styles"],
                d["hunt_mode"], d["hunt_range"], d["max_range"], d["attack_range"], d["retreat"],
                d["attack_op"], d["poison"]))
        f.write("};\n\nstatic const OsrsNpcCombat OSRS_NPC_COMBAT[OSRS_NPC_DEF_COUNT] = {\n")
        for npc in ids:
            d = defs[npc]
            f.write("    {" + ", ".join(str(d[k]) for k in ["att", "str", "def", "mage", "range", "attbns", "strbns", "amagic", "mbns", "arange",
                                                              "rngbns", "dstab", "dslash", "dcrush", "dmagic", "dlight", "dstandard",
                                                              "dheavy", "xpbonus", "max_hit_fire", "weak_element", "weak_pct"]) + "},\n")
        f.write("};\n\nstatic const uint16_t OSRS_NPC_DEF_OF_ID[OSRS_NPC_ID_LIMIT] = {")
        pos = {npc: i for i, npc in enumerate(ids)}
        for i in range(limit):
            f.write(("\n    " if i % 16 == 0 else "") + f"{pos.get(i, 0xFFFF)},")
        f.write("\n};\n\n#endif\n")
    with open(os.path.join(out_dir, "npc_names_generated.h"), "w") as f:
        f.write("/* Generated by ocean/osrs/tools/gen_world_npcs.py. Do not edit. Display name and wiki page of every npc def. */\n")
        f.write("#ifndef OSRS_NPC_NAMES_GENERATED_H\n#define OSRS_NPC_NAMES_GENERATED_H\n\n")
        f.write("static const char* const OSRS_NPC_DEF_NAMES[][2] = {\n")
        for npc in ids:
            d = defs[npc]
            f.write(f"    {{{c_str(d['name'])}, {c_str(d['page'] or '')}}},\n")
        f.write("};\n\n#endif\n")


def c_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def emit_rules(rules, out_dir) -> None:
    with open(os.path.join(out_dir, "npc_rules_generated.h"), "w") as f:
        f.write("/* Generated by ocean/osrs/tools/gen_world_npcs.py from ocean/osrs/tools/npc_data/rules.tsv (quotes checked against the pinned "
                "wiki pages). Do not edit. Ticks of 0.6 s. */\n#ifndef OSRS_NPC_RULES_GENERATED_H\n#define OSRS_NPC_RULES_GENERATED_H\n\n")
        for k, v, src in rules:
            f.write(f"#define OSRS_{k} {v} /* {src} */\n")
        f.write("\n#endif\n")


PAGE_INDEX: dict[str, dict] = {}
SHADE_CHESTS = [f"{m} Chest ({c})" for m in ("Bronze", "Steel", "Black", "Silver", "Gold") for c in ("red", "brown", "crimson", "black", "purple")]

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check-refs":
        npc_references(sys.argv[2])
    elif len(sys.argv) == 6:
        PAGE_INDEX = {p["title"]: p for p in read_jsonl(os.path.join(DATA, "wiki_monster_pages.jsonl"))}
        main()
    else:
        die(__doc__)
