# /// script
# requires-python = ">=3.11"
# ///
"""Skill action rows for world_skill.h from pinned wiki data, curated scope tables and the live cache.

Usage: gen_skill_data.py DATA_DIR CACHE_DUMP_DIR OUT_DIR
DATA_DIR: ocean/osrs/tools/skill_data (wiki_*.tsv from fetch_wiki_skill_data.py plus the curated *.tsv).
CACHE_DUMP_DIR: output of skill_cache_dump (objs, locs, npcs, placements, spawns, world).
Writes OUT_DIR/skill_tables_generated.h, OUT_DIR/skill_nodes_generated.h and OUT_DIR/skill_rows.tsv (one line per row with
its source). Any in-scope row that does not resolve to cache ids aborts the run with the full list. Rows out of scope are
listed in exclude.tsv with a reason, never dropped silently.
"""

import json
import re
import sys
from collections import defaultdict
from fractions import Fraction
from operator import itemgetter

SKILLS = ["attack", "defence", "strength", "hitpoints", "ranged", "prayer", "magic", "cooking", "woodcutting", "fletching",
          "fishing", "firemaking", "crafting", "smithing", "mining", "herblore", "agility", "thieving", "slayer", "farming",
          "runecraft", "hunter", "construction", "sailing"]
KINDS = ["GATHER_LOC", "GATHER_NPC", "PRODUCE", "FIREMAKING", "TAN", "PICKPOCKET", "STALL", "CHEST", "OBSTACLE", "RUNECRAFT", "BURY",
         "SPELL", "PLANT", "TRAP"]
TIER_BITS = {"tool": 1, "fire": 2, "range": 4, "lumbridge": 8, "hosidius5": 16, "hosidius10": 32, "gauntlets": 64}
DEPLETE = {"one": 0, "timer": 1, "count": 2, "never": 3}
NONE16 = 0xFFFF
IO_NOTED, IO_FRACTION = 1, 2
IO_LEVEL_STEP_SHIFT = 8
LOOT_TERTIARY = 2
TICKS_UNKNOWN = 0xFF
PROCESSING = {"Cooking", "Smithing", "Fletching", "Crafting", "Herblore"}
GATHER_OPS = {"tree": {"chop down", "cut down", "cut", "chop"}, "rock": {"mine"}, "essence": {"mine"}}

errors: list[str] = []
TERTIARY: set[tuple[str, str]] = set()


def fail(msg: str) -> None:
    errors.append(msg)


def tsv(path: str) -> list[list[str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line and not line.startswith("#"):
                rows.append(line.split("\t"))
    return rows


def _unique_rows(d: str, filename: str, key=itemgetter(0)):
    seen = set()
    for row in tsv(f"{d}/{filename}"):
        k = key(row)
        if k in seen:
            fail(f"{filename}: duplicate key {k!r}")
            continue
        seen.add(k)
        yield row


def strip_links(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\{\{\s*plinkt?\s*\|([^|}]*)[^}]*\}\}", r"\1", s)
    s = re.sub(r"\[\[([^|\]]*)\|([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]*)\]\]", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def tenths(xp: str) -> int:
    v = Fraction(xp.replace(",", ""))
    assert (v * 10).denominator == 1, xp
    return int(v * 10)


def seconds_to_ticks(s: str) -> int | None:
    ticks = Fraction(s) / Fraction(6, 10)
    return int(ticks) if ticks.denominator == 1 else None


def parse_duration(text: str) -> tuple[int, int] | None:
    t = text.lower().replace("seconds", "s").replace("second", "s").replace("minutes", "min").replace("minute", "min")
    m = re.fullmatch(r"\s*([\d.]+)\s*s?\s*-\s*([\d.]+)\s*s\s*", t)
    if m:
        lo, hi = seconds_to_ticks(m.group(1)), seconds_to_ticks(m.group(2))
        return None if lo is None or hi is None else (lo, hi)
    m = re.match(r"\s*(\d+)\s*ticks?\b", t)
    if m:
        return int(m.group(1)), int(m.group(1))
    m = re.match(r"\s*(?:(\d+)\s*min\s*,?\s*)?(?:([\d.]+)\s*s)?\b", t)
    if m and (m.group(1) or m.group(2)):
        v = seconds_to_ticks(str(Fraction(m.group(1) or "0") * 60 + Fraction(m.group(2) or "0")))
        return None if v is None else (v, v)
    return None


class Wiki:
    def __init__(self, d: str) -> None:
        self.pages: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        self.revid: dict[str, str] = {}
        for page, revid, template, _, params in tsv(f"{d}/wiki_templates.tsv"):
            self.pages[page].append(((template[:1].upper() + template[1:]).replace("_", " "), json.loads(params)))
            self.revid[page] = revid
        self.recipes = [(p, json.loads(j)) for p, j in tsv(f"{d}/wiki_recipes.tsv")]
        self.ids: dict[str, dict[str, list[tuple[str, str]]]] = {}
        for label in ("item", "scenery", "npc"):
            table: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for row in tsv(f"{d}/wiki_{label}_ids.tsv"):
                sub, name, ids = (row + ["", ""])[:3]
                page = sub.split("#")[0]
                for i in ids.split(","):
                    if i.isdigit():
                        table[page].append((sub, i))
                        table[sub].append((sub, i))
            self.ids[label] = table

    def templates(self, page: str, name: str) -> list[dict]:
        return [p for t, p in self.pages.get(page, []) if t == name]

    def one(self, page: str, name: str) -> dict | None:
        found = self.templates(page, name)
        return found[0] if len(found) == 1 else None

    def charts(self, page: str) -> list[list[tuple[str, int, int, str]]]:
        out = []
        for p in self.templates(page, "Skilling success chart"):
            lines, n = [], 1
            while f"low{n}" in p:
                lines.append((p.get(f"label{n}", ""), int(p[f"low{n}"]), int(p[f"high{n}"]), p.get(f"req{n}", "")))
                n += 1
            out.append(lines)
        return out

    def infobox_ids(self, page: str, kinds: tuple[str, ...], version: str | None = None) -> list[int]:
        ids: list[int] = []
        for kind in kinds:
            for p in self.templates(page, kind):
                for k, v in sorted(p.items()):
                    if re.fullmatch(r"id\d*", k) and (version is None or p.get("version" + k[2:]) == version):
                        ids += [int(x) for x in re.findall(r"\b\d+\b", v) if not v.strip().startswith("hist")]
        return sorted(set(ids))


class Cache:
    def __init__(self, d: str) -> None:
        self.obj: dict[int, tuple[str, str, str]] = {}
        self.obj_by_gameval: dict[str, int] = {}
        self.obj_by_name: dict[str, list[int]] = defaultdict(list)
        self.no_alchemy: list[int] = []
        for row in self.read(f"{d}/objs.tsv"):
            i = int(row[0])
            if row[6] == "1":
                self.no_alchemy.append(i)
            self.obj[i] = (row[1], row[2], row[3])
            self.obj_by_gameval[row[1]] = i
            if row[3] == "N" and row[2]:
                self.obj_by_name[row[2].lower()].append(i)
        self.loc: dict[int, tuple[str, str, int, int, list[str]]] = {}
        self.loc_by_gameval: dict[str, int] = {}
        self.loc_by_name: dict[str, list[int]] = defaultdict(list)
        self.loc_parents: dict[int, list[int]] = defaultdict(list)
        for row in self.read(f"{d}/locs.tsv"):
            i = int(row[0])
            self.loc[i] = (row[1], row[2], int(row[3]), int(row[4]), row[5:10])
            self.loc_by_gameval[row[1]] = i
            self.loc_by_name[row[2].lower()].append(i)
            for child in filter(None, row[10].split(";")):
                self.loc_parents[int(child)].append(i)
        self.npc: dict[int, tuple[str, str, list[str]]] = {}
        self.npc_by_gameval: dict[str, int] = {}
        for row in self.read(f"{d}/npcs.tsv"):
            self.npc[int(row[0])] = (row[1], row[2], row[4:9])
            self.npc_by_gameval[row[1]] = int(row[0])
        self.placements: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for row in self.read(f"{d}/placements.tsv"):
            p, x, y, plane, loc = (int(v) for v in row[:5])
            self.placements[loc].append((p, x, y, plane))
        self.spawns: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for row in self.read(f"{d}/spawns.tsv"):
            s, x, y, plane, npc = (int(v) for v in row[:5])
            self.spawns[npc].append((s, x, y, plane))
        self.anim_by_gameval = {row[1]: int(row[0]) for row in self.read(f"{d}/anims.tsv")}
        self.spot_by_gameval = {row[1]: int(row[0]) for row in self.read(f"{d}/spotanims.tsv")}
        world = self.read(f"{d}/world.tsv")[0]
        self.world_hash, self.cache_hash, self.loc_count, self.spawn_count = world[0], world[1], int(world[2]), int(world[3])

    @staticmethod
    def read(path: str) -> list[list[str]]:
        with open(path, "rb") as f:
            return [line.decode("cp1252").rstrip("\n").split("\t") for line in f]

    def obj_gameval(self, g: str) -> int:
        if g not in self.obj_by_gameval:
            fail(f"obj gameval {g} not in the cache")
            return NONE16
        return self.obj_by_gameval[g]

    def anim_gameval(self, g: str) -> int:
        if g == "-":
            return NONE16
        if g not in self.anim_by_gameval:
            fail(f"anim gameval {g} not in the cache")
            return NONE16
        return self.anim_by_gameval[g]

    def spot_gameval(self, g: str) -> int:
        if g == "-":
            return NONE16
        if g not in self.spot_by_gameval:
            fail(f"spotanim gameval {g} not in the cache")
            return NONE16
        return self.spot_by_gameval[g]

    def npc_gameval(self, g: str) -> int:
        if g not in self.npc_by_gameval:
            fail(f"npc gameval {g} not in the cache")
            return NONE16
        return self.npc_by_gameval[g]

    def loc_ops(self, i: int) -> list[str]:
        return [o.lower() for o in self.loc[i][4]]

    def with_parents(self, ids: list[int]) -> list[int]:
        return sorted(set(ids) | {p for i in ids for p in self.loc_parents.get(i, [])})

    def npc_ops(self, i: int) -> list[str]:
        return [o.lower() for o in self.npc[i][2]]


def norm(name: str) -> str:
    return name.replace("’", "'").strip().lower()


class Resolver:
    def __init__(self, wiki: Wiki, cache: Cache) -> None:
        self.wiki, self.cache = wiki, cache
        self.memo: dict[str, int | None] = {}

    def obj(self, name: str, ctx: str) -> int:
        name = strip_links(name)
        if name not in self.memo:
            self.memo[name] = self.resolve_obj(name)
        r = self.memo[name]
        if r is None:
            fail(f"{ctx}: obj '{name}' does not resolve to one cache obj")
            return NONE16
        return r

    OBJ_ALIASES = {"Silvthrill rod": "burgh_rod_command1", "Silvthrill rod (e)": "burgh_rod_command2"}

    def normal_ids(self, key: str) -> list[int]:
        ids = sorted({int(i) for _, i in self.wiki.ids["item"].get(key, [])})
        return [i for i in ids if i in self.cache.obj and self.cache.obj[i][2] == "N"]

    def resolve_obj(self, name: str) -> int | None:
        c = self.cache
        if name in self.OBJ_ALIASES:
            return c.obj_gameval(self.OBJ_ALIASES[name])
        dose = re.fullmatch(r"(.+?)\s*\((\d)\)", name)
        key = f"{dose.group(1)}#({dose.group(2)})" if dose and f"{dose.group(1)}#({dose.group(2)})" in self.wiki.ids["item"] else name
        normal = self.normal_ids(key)
        base = norm(re.sub(r"\s*\([^)]*\)$", "", name.split("#")[0]))
        if len(normal) == 1:
            return normal[0]
        named = [i for i in normal if norm(c.obj[i][1]) in (norm(name.split("#")[0]), base)]
        if len(named) == 1:
            return named[0]
        cands = c.obj_by_name.get(norm(name.split("#")[0]), [])
        if len(cands) == 1:
            return cands[0]
        if named and len(set(c.obj[i][1] for i in named)) == 1:
            return min(named)
        return None

    def locs(self, page: str, ctx: str, op: str | None = None) -> list[int]:
        ids = self.wiki.infobox_ids(page, ("Infobox Scenery",)) or sorted({int(i) for _, i in self.wiki.ids["scenery"].get(page, [])})
        ids = [i for i in ids if i in self.cache.loc]
        if op:
            ids = [i for i in ids if op.lower() in self.cache.loc_ops(i)]
        if not ids:
            fail(f"{ctx}: no cache loc for page '{page}'" + (f" with op {op}" if op else ""))
        return ids

    def npcs(self, page: str, ctx: str, op: str | None = None) -> list[int]:
        ids = self.wiki.infobox_ids(page, ("Infobox NPC", "Infobox Monster")) or sorted({int(i) for _, i in self.wiki.ids["npc"].get(page, [])})
        ids = [i for i in ids if i in self.cache.npc]
        if op:
            ids = [i for i in ids if op.lower() in self.cache.npc_ops(i)]
        if not ids:
            fail(f"{ctx}: no cache npc for page '{page}'" + (f" with op {op}" if op else ""))
        return ids


class Tables:
    def __init__(self, d: str) -> None:
        self.exclusions = {(kind, key): reason for kind, key, reason in _unique_rows(d, "exclude.tsv", itemgetter(0, 1))}
        self.used_exclusions: set[tuple[str, str]] = set()
        self.rows: list[dict] = []
        self.io: list[tuple[int, int, int, int]] = []
        self.tiers: list[tuple[int, int, int, int, int, int, int]] = []
        self.groups: list[tuple[int, ...]] = []
        self.group_index: dict[tuple[int, ...], int] = {}
        self.reqs: list[int] = []
        self.targets: list[tuple[int, ...]] = []
        self.target_index: dict[tuple[int, ...], int] = {}
        self.ops: list[str] = [""]
        self.side: dict[str, list[tuple]] = defaultdict(list)
        self.loot: list[tuple[int, int, int, int, int, int]] = []
        self.dest: list[int] = []
        self.report: list[str] = []
        self.row_report: list[str] = []

    def exclusion(self, kind: str, key: str) -> str | None:
        entry = (kind, key)
        if entry in self.exclusions:
            self.used_exclusions.add(entry)
            return self.exclusions[entry]
        return None

    def group(self, objs: list[int]) -> int:
        key = tuple(sorted(set(objs)))
        if key not in self.group_index:
            self.group_index[key] = len(self.groups)
            self.groups.append(key)
        return self.group_index[key]

    def target(self, ids: list[int]) -> int:
        key = tuple(sorted(set(ids)))
        if key not in self.target_index:
            self.target_index[key] = len(self.targets)
            self.targets.append(key)
        return self.target_index[key]

    def op(self, name: str) -> int:
        if name not in self.ops:
            self.ops.append(name)
        return self.ops.index(name)

    def add(self, kind: str, skill: str, level: int, xp_tenths: int, *, ticks: int, first_ticks: int | None = None, single_ticks: int | None = None, row_flags: int = 0,
            low: int = 0, high: int = 0, tiers: list[tuple] = (), target: list[int] | None = None, op: str = "",
            inputs: list[tuple[int, int, int, int]] = (), outputs: list[tuple[int, int, int, int]] = (),
            tools: list[list[int]] = (), facility_mask: int = 0, aux: int = NONE16, fail_obj: int = NONE16,
            source: str = "", name: str = "") -> int:
        assert 1 <= level <= 99 or (kind == "SPELL" and level == 0), (name, level)
        assert 0 <= ticks <= 255 and -0x8000 <= low <= 0x7FFF and 0 <= high <= 0x7FFF and xp_tenths < 1 << 32
        row = dict(kind=KINDS.index(kind), skill=SKILLS.index(skill), level=level, ticks=ticks,
                   first_ticks=ticks if first_ticks is None else first_ticks, tier_count=len(tiers), tier_first=len(self.tiers),
                   low=low, high=high, xp=xp_tenths, target=NONE16 if target is None else self.target(target),
                   io_first=len(self.io), in_count=len(inputs), out_count=len(outputs), req_count=len(tools),
                   op=self.op(op) if op else 0, req_first=len(self.reqs), aux=aux, fail_obj=fail_obj, facility=facility_mask)
        row["single"] = (row["first_ticks"] + (row["first_ticks"] != TICKS_UNKNOWN)) if single_ticks is None else single_ticks
        assert row["single"] <= 255, (name, row["single"])
        row["flags"] = row_flags
        assert row["tier_count"] < 256 and row["in_count"] < 256 and row["out_count"] < 256 and row["req_count"] < 256
        self.tiers += tiers
        self.io += list(inputs) + list(outputs)
        self.reqs += [self.group(t) for t in tools]
        self.rows.append(row)
        self.row_report.append("\t".join([str(len(self.rows) - 1), kind, skill, name, str(level), f"{xp_tenths / 10:g}", str(ticks),
                                      f"{low}/{high}", str(len(tiers)), source]))
        return len(self.rows) - 1


def io(obj: int, qmin: int = 1, qmax: int | None = None, noted: bool = False) -> tuple[int, int, int, int]:
    return obj, 1 if noted else 0, qmin, qmin if qmax is None else qmax


def parse_qty(q: str) -> tuple[int, int, bool] | None:
    noted = "noted" in q.lower()
    q = re.sub(r"\(noted\)|noted", "", q, flags=re.I).replace(",", "").strip()
    m = re.fullmatch(r"(\d+)(?:\s*[-–]\s*(\d+))?", q)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2) or m.group(1)), noted


def parse_rarity(r: str) -> Fraction | None:
    r = r.replace(",", "").strip()
    if r.lower() == "always":
        return Fraction(1)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", r)
    if m:
        return Fraction(m.group(1)) / Fraction(m.group(2))
    return None


def loot_lines(t: Tables, wiki: Wiki, res: Resolver, page: str, skill: str, ctx: str, version: str | None = None) -> tuple[int, int]:
    first = len(t.loot)
    active = version is None
    for template, p in wiki.pages[page]:
        if version and template == "Thieving info":
            active = p.get("dropversion") == version
        if not active or template != "DropsLineSkill":
            continue
        if p.get("skill", "").lower() != skill.lower() or p.get("leagueregion"):
            continue
        rate, qty = parse_rarity(p.get("rarity", "")), parse_qty(p.get("quantity", "1"))
        if rate is None or qty is None:
            t.report.append(f"#\tloot skipped\t{page}\t{p.get('name')}\trarity '{p.get('rarity')}' quantity '{p.get('quantity')}' not numeric")
            continue
        name = strip_links(p["name"])
        reason = ("clue scroll tertiary (ARCHITECTURE: stripped in v1)" if re.match(r"clue scroll|roll from .* clue table", name, re.I)
                  else t.exclusion("loot", name))
        if reason is not None:
            t.report.append(f"#\tloot stripped\t{page}\t{name}\t{reason}")
            continue
        if "rogue equipment" in p.get("raritynotes", "").lower():
            t.report.append(f"#\tloot stripped\t{page}\t{name}\trogue equipment double loot is a modifier, not a table entry")
            continue
        obj = NONE16 if name == "Nothing" else res.obj(name, f"{ctx} loot")
        flags = (IO_NOTED if qty[2] else 0) | (LOOT_TERTIARY if (page, name) in TERTIARY else 0)
        t.loot.append((obj, flags, qty[0], qty[1], rate.numerator, rate.denominator))
    weighted = sum((Fraction(n, dn) for _, fl, _, _, n, dn in t.loot[first:] if n != dn and not fl & LOOT_TERTIARY), Fraction(0))
    if weighted > 1 + Fraction(1, 256):
        fail(f"{ctx} loot {page}: exclusive weights sum to {float(weighted):.4f}, over 1 + 1/256: mark the separate rolls in loot_tertiary.tsv")
    return first, len(t.loot) - first


def fishing_xp_ok(p: dict, level: int, xp: int) -> bool:
    levels = {v for k, v in p.items() if re.fullmatch(r"level\d*|skill1lvl\d*", k)}
    xps = {v for k, v in p.items() if re.fullmatch(r"xp\d*|skill1exp\d*", k)}
    return str(level) in levels and any(re.fullmatch(r"[\d.]+", v) and tenths(v) == xp for v in xps)


def chart_has(wiki: Wiki, pages: list[str], low: int, high: int) -> bool:
    return any((lo, hi) == (low, high) for page in pages for chart in wiki.charts(page) for _, lo, hi, _ in chart)


def tier_rows(t: Tables, cache: Cache, tool_tiers: dict, cls: str, chart: list[tuple[str, int, int, str]] | None,
              low: int, high: int, ctx: str) -> list[tuple]:
    out = []
    by_label = {label: (lo, hi) for label, lo, hi, _ in chart or []}
    for label, (objs, level, interval, fast_den) in tool_tiers[cls].items():
        if chart is not None:
            if label not in by_label:
                continue
            lo, hi = by_label[label]
        else:
            lo, hi = low, high
        g = t.group([cache.obj_gameval(o) for o in objs])
        out.append((lo, hi, g, level, interval, TIER_BITS["tool"], fast_den))
    if not out:
        fail(f"{ctx}: no {cls} tier resolved")
    return out


def gathering(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str, tool_tiers: dict, depleted: dict[int, int], consts: dict[str, int]) -> None:
    for kind, page, version, deplete, despawn, cmin, cmax, respawn, source in tsv(f"{d}/gather.tsv"):
        ctx = f"gather {page}"
        info = wiki.one(page, "Woodcutting info" if kind == "tree" else "Mining info")
        if info is None:
            fail(f"{ctx}: no single info template")
            continue
        level = int(info["level"])
        xp = tenths(info["xp" + version])
        resp = (int(respawn), int(respawn)) if respawn else parse_duration(info.get("time", ""))
        if resp is None:
            fail(f"{ctx}: respawn '{info.get('time')}' is not a whole tick count, set respawn_ticks in gather.tsv")
            continue
        skill = "woodcutting" if kind == "tree" else "mining"
        product = [p for p in wiki.templates(page, "DropsLineSkill") if p.get("rarity") in ("Always", "Common")
                   and p.get("skill", "").lower() == skill and not p.get("dropversion") and "#" not in p["name"]]
        alt = 0
        if kind == "essence":
            if [p["name"] for p in product] != ["Rune essence", "Pure essence"]:
                fail(f"{ctx}: products {[p['name'] for p in product]}, expected rune essence then pure essence")
                continue
            alt = consts["PURE_ESSENCE_LEVEL"]
        elif len(product) != 1:
            fail(f"{ctx}: {len(product)} plain Always/Common products")
            continue
        outs = [res.obj(p["name"], ctx) for p in product]
        locs = res.locs(page, ctx)
        ops = {o for loc in locs for o in cache.loc[loc][4] if o.lower() in GATHER_OPS[kind]}
        locs = cache.with_parents([loc for loc in locs if ops & set(cache.loc[loc][4])])
        if len(ops) != 1:
            fail(f"{ctx}: gather ops {sorted(ops)} on its locs, need exactly one")
            continue
        charts = wiki.charts(page)
        if kind == "tree":
            if len(charts) != 1:
                fail(f"{ctx}: {len(charts)} charts")
                continue
            tiers = tier_rows(t, cache, tool_tiers, "axe", charts[0], 0, 0, ctx)
            low = high = 0
        elif kind == "essence":
            low = high = 256
            tiers = tier_rows(t, cache, tool_tiers, "pickaxe", None, low, high, ctx)
        else:
            if len(charts) != 1 or len(charts[0]) != 1:
                fail(f"{ctx}: rock needs one chart with one line, has {[len(c) for c in charts]}")
                continue
            _, low, high, _ = charts[0][0]
            tiers = tier_rows(t, cache, tool_tiers, "pickaxe", None, low, high, ctx)
        tert = wiki.one(page, "SkillingTertiaryDropLines")
        clue = int(tert["baserate"]) if tert else 0
        gem = 1 if wiki.templates(page, "MiningPreGemDropTable") else 0
        aux = len(t.side["gather"])
        t.side["gather"].append((DEPLETE[deplete], int(cmin), int(cmax), gem, int(despawn), resp[0], resp[1], alt, clue))
        for loc in locs:
            if loc in depleted:
                a, b = cache.loc[loc], cache.loc[depleted[loc]]
                if (a[2], a[3]) != (b[2], b[3]):
                    fail(f"{ctx}: depleted loc {b[0]} size {b[2]}x{b[3]} differs from {a[0]} {a[2]}x{a[3]}")
        t.add("GATHER_LOC", skill, level, xp, ticks=consts["WOODCUTTING_TICKS"] if kind == "tree" else 0, first_ticks=consts["GATHER_FIRST_TICKS"],
              low=low, high=high, tiers=tiers, target=locs,
              op=ops.pop(), outputs=[io(o) for o in outs], aux=aux, name=page,
              source=f"wiki {page} rev {wiki.revid.get(page)}; {source}")


def fishing(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str, tool_tiers: dict, consts: dict[str, int]) -> None:
    first = len(t.rows)
    rows = tsv(f"{d}/fish.tsv")
    gate: dict[tuple[str, str], int] = {}
    for spot, op, _tools, _bait, _fish, level, *_ in rows:
        gate[spot, op] = min(gate.get((spot, op), 99), int(level))
    for spot, op in gate:
        page = [int(p["level"]) for p in wiki.templates(spot, "Fishing info") if str(p.get("level", "")).isdigit()]
        gate[spot, op] = max(gate[spot, op], min(page, default=0))
    for spot, op, tools, bait, fish, level, xp, amount, curve, source in rows:
        ctx = f"fish {spot} {op} {fish}"
        level_i, xp_t = int(level), tenths(xp)
        m = re.fullmatch(r"(\d+)(?:\+level/(\d+))?", amount)
        if not m:
            fail(f"{ctx}: amount {amount} is not N or N+level/S")
        base, step = int(m.group(1)), int(m.group(2) or 0)
        assert step < 1 << 8, (ctx, step)
        infos = wiki.templates(fish, "Fishing info")
        if not any(fishing_xp_ok(p, level_i, xp_t) for p in infos):
            fail(f"{ctx}: level {level} xp {xp} not on the wiki page Fishing info")
        by_op = {o: [i for i in res.npcs(spot, ctx) if o.lower() in cache.npc_ops(i)] for o in op.split("|")}
        if not any(by_op.values()):
            fail(f"{ctx}: no spot npc has op {op}")
        tool_ids = [cache.obj_gameval(g) for g in tools.split(";")]
        inputs = [] if bait == "-" else [io(cache.obj_gameval(bait))]
        if ":" not in curve:
            low, high = (int(v) for v in curve.split("/"))
            if not chart_has(wiki, [fish, spot], low, high):
                fail(f"{ctx}: {low}/{high} not in a chart on {fish} or {spot}")
            tiers = []
        else:
            low = high = 0
            cls, _, pairs = curve.partition(":")
            chart = []
            for pair in pairs.split(","):
                label, _, lh = pair.partition("=")
                lo, hi = (int(v) for v in lh.split("/"))
                if not chart_has(wiki, [fish, spot], lo, hi):
                    fail(f"{ctx}: {label} {lo}/{hi} not in a chart on {fish} or {spot}")
                chart.append((label, lo, hi, ""))
            tiers = tier_rows(t, cache, tool_tiers, cls, chart, 0, 0, ctx)
        for o, npcs in by_op.items():
            if npcs:
                t.add("GATHER_NPC", "fishing", max(level_i, gate[spot, op]), xp_t, ticks=consts["FISHING_TICKS"], first_ticks=consts["FISHING_FIRST_TICKS"], low=low, high=high, tiers=tiers, target=npcs, op=o,
                      inputs=inputs, outputs=[(res.obj(fish, ctx), step << IO_LEVEL_STEP_SHIFT, base, base)], tools=[] if tiers else [tool_ids], name=f"{spot} {o}: {fish}",
                      source=f"wiki {fish} rev {wiki.revid.get(fish)}; {source}" +
                      (f"; the spot opens at {gate[spot, op]} (the op's lowest fish, or the lowest Fishing info level of {spot}: lostcity checks the spot's level before any roll)" if gate[spot, op] > level_i else ""))
    order = sorted(range(first, len(t.rows)), key=lambda r: (t.rows[r]["target"], t.rows[r]["op"], -t.rows[r]["level"]))
    t.rows[first:] = [t.rows[r] for r in order]
    t.row_report[first:] = [re.sub(r"^\d+", str(first + k), t.row_report[r]) for k, r in enumerate(order)]


def recipe_ticks(p: dict, ticksnotes: dict) -> tuple[int, int, int] | None:
    """(ticks, first_ticks, single_ticks): the ticksnote's "N then M" sets the first, "A single <obj> is N" the lone action counted from the op tick (else first + 1: the op queues after the tick's queue pass)."""
    raw = str(p.get("ticks", "")).strip()
    if not raw.isdigit():
        return None
    ticks = first = int(raw)
    note = ticksnotes.get((p.get("output", {}).get("name", "").lower(), raw), "")
    m = re.search(r"(\d+)\s*t?(?:icks?)?\s*,?\s*then\s*(\d+)", note)
    if m:
        ticks, first = int(m.group(2)), int(m.group(1))
    single = re.search(r"single \w+ is (\d+)", note)
    return ticks, first, int(single.group(1)) if single else first + 1


def grinding(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str, consts: dict[str, int]) -> None:
    """A PRODUCE row per grind: every wiki Recipe template with one material, no skill and a Pestle and mortar tool (its output the
    grinding.tsv one for that material: a wiki output page of several versions names no single obj), then grinding.tsv's lostcity grinds the
    wiki lacks. Cooking 1, no xp (the wiki's own skill for its skilled grinds, Ground seaweed and Karambwanji paste: a
    grind is no Herblore action, so no Druidic Ritual), the first grind at the recipe's ticks, GRIND_TICKS apart; an "Auto-crushing" ticks
    note grinds every one held from one use (ROW_HELD_ALL), else the make-X."""
    pestle = cache.obj_gameval("pestle_and_mortar")
    seen = set()
    refined = {}
    for ingredient, ground, source in _sourced_rows(d, "grinding.tsv"):
        mat, out = cache.obj_gameval(ingredient), cache.obj_gameval(ground)
        if NONE16 not in (mat, out):
            refined[mat] = out, source

    def add(mat: int, out: int, first: int, flags: int, name: str, source: str) -> None:
        if (mat, out) in seen:
            return
        seen.add((mat, out))
        t.add("PRODUCE", "cooking", 1, 0, ticks=consts["GRIND_TICKS"], first_ticks=first, row_flags=flags, inputs=[io(mat)], outputs=[io(out)],
              tools=[[pestle]], name=name, source=f"{source}; constants.tsv GRIND_TICKS")

    for page, lst in sorted(wiki.pages.items()):
        for tmpl, p in lst:
            if tmpl != "Recipe" or p.get("tools") != "Pestle and mortar" or p.get("skill1") or p.get("mat2") or not p.get("mat1"):
                continue
            output = p.get("output1", page)
            key = f"grind {p['mat1']} -> {output}"
            ticks = str(p.get("ticks", "")).strip()
            if not ticks.isdigit():
                t.report.append(f"#\tgrind out of scope\t{key}\tticks '{ticks}' not stated on the wiki")
                continue
            mat = res.resolve_obj(p["mat1"])
            note = str(p.get("ticksnote", ""))
            source = f"wiki Recipe {page} rev {wiki.revid.get(page)}" + (f" ({note})" if note else "")
            if mat in refined:
                out, reason = refined[mat]
                if norm(cache.obj[out][1]) != norm(output):
                    fail(f"{key}: grinding.tsv makes {cache.obj[out][1]}, the wiki {output}")
                source += f"; grinding.tsv: {cache.obj[out][0]} ({reason})"
            else:
                variants = res.normal_ids(output)
                if len(variants) > 1:
                    fail(f"{key}: multiple output variants; specify the ground item in grinding.tsv")
                    continue
                out = variants[0] if variants else res.resolve_obj(output)
            if mat is None or out is None:
                t.report.append(f"#\tgrind out of scope\t{key}\tno single cache obj for {p['mat1'] if mat is None else output}")
                continue
            add(mat, out, int(ticks), ROW_HELD_ALL if note.startswith("Auto-crushing") else 0, key, source)
    for mat, (out, source) in refined.items():
        add(mat, out, 0, ROW_HELD_ALL, f"grind {cache.obj[mat][0]}", f"grinding.tsv: {source}")


def ectofuntus(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, facilities: dict, consts: dict[str, int]) -> None:
    """The Ectofuntus, Prayer 1 rows: a bucket on the pool of slime fills every bucket held; bones on the loader grind every one of
    the kind held, a pot each, a silver bar to silver dust (wiki Bone grinder Recipe rows); Worship takes a bonemeal and a bucket of slime for the wiki Ectofuntus
    recipe's xp, gives the pot and bucket back, every set held. world_skill.h owes ECTO_TOKENS a worship to ectofuntus.qst's ecto_owed."""
    pot, bucket, slime = cache.obj_gameval("pot_empty"), cache.obj_gameval("bucket_empty"), cache.obj_gameval("bucket_ectoplasm")
    t.add("PRODUCE", "prayer", 1, 0, ticks=consts["ECTO_SLIME_TICKS"], row_flags=ROW_HELD_ALL, inputs=[io(bucket)], outputs=[io(slime)],
          facility_mask=facilities["slime_pool"][0], name="fill bucket of slime", source="wiki Pool of Slime; constants.tsv ECTO_SLIME_TICKS")
    ground, worshipped = set(), set()
    for page, lst in sorted(wiki.pages.items()):
        for tmpl, p in lst:
            if tmpl != "Recipe" or p.get("facilities") != "Bone grinder":
                continue
            key = f"grind {p['mat1']} -> {p['output1']}"
            mats = [res.resolve_obj(p[m]) for m in ("mat1", "mat2") if p.get(m)]
            meal = res.resolve_obj(p["output1"])
            if None in mats or meal is None:
                t.report.append(f"#\tectofuntus out of scope\t{key}\tno single cache obj for a material or {p['output1']}")
                continue
            ground.add(meal)
            auto = re.search(r"auto-grinding is (\d+) ticks", str(p.get("ticksnote", "")))
            ticks = int(auto.group(1)) if auto else consts["ECTO_GRIND_TICKS"]
            t.add("PRODUCE", "prayer", 1, 0, ticks=ticks, first_ticks=ticks if auto else consts["ECTO_GRIND_FIRST"], row_flags=ROW_HELD_ALL,
                  inputs=[io(m) for m in mats], outputs=[io(meal)], facility_mask=facilities["bone_grinder"][0], name=key,
                  source=f"wiki Recipe {page} rev {wiki.revid.get(page)}" + (f" ({p['ticksnote']})" if auto else "; constants.tsv ECTO_GRIND_FIRST, ECTO_GRIND_TICKS"))
    for page, p in wiki.recipes:
        if p.get("facilities") != "[[Ectofuntus]]" or [m["name"] for m in p.get("materials", [])] != ["Bucket of slime"]:
            continue
        meal = res.resolve_obj(page)
        if meal in worshipped:
            continue
        if meal not in ground:
            t.report.append(f"#\tectofuntus out of scope\t{page}\t{'no single cache obj' if meal is None else 'no grinder recipe makes it'}")
            continue
        worshipped.add(meal)
        t.add("PRODUCE", "prayer", int(p["skills"][0]["level"]), tenths(str(p["skills"][0]["experience"])), ticks=consts["ECTO_WORSHIP_TICKS"], first_ticks=0, row_flags=ROW_HELD_ALL,
              inputs=[io(meal), io(slime)], outputs=[io(pot), io(bucket)], facility_mask=facilities["ectofuntus"][0], name=f"worship {page}",
              source=f"wiki bucket recipe {page}; constants.tsv ECTO_WORSHIP_TICKS")


def _sourced_rows(d: str, filename: str):
    for row in _unique_rows(d, filename):
        if len(row) != 3 or not all(field.strip() for field in row):
            fail(f"{filename}: expected key, value and source, got {row!r}")
            continue
        yield row


def _value_map(d: str, filename: str) -> dict[str, str]:
    return {key: value for key, value, _ in _sourced_rows(d, filename)}


def tool_groups(text: str, tools: dict[str, list[int]], unused: set[str]) -> list[list[int]] | None:
    text = strip_links(text).lower()
    if text in ("", "none", "n/a"):
        return []
    for name in tools:
        text = text.replace(name, name.replace(" and ", " & "))
    names = {name.replace(" and ", " & "): name for name in tools}
    groups = []
    for part in re.split(r",|\band\b", text):
        alts = [a.strip(" .") for a in part.split(" or ") if a.strip(" .")]
        if not alts:
            continue
        objs = []
        for a in alts:
            a = re.sub(r"^an?\s+", "", a)
            if a not in names:
                return None
            unused.discard(names[a])
            objs.extend(tools[names[a]])
        groups.append(objs)
    return groups


def processing(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str, facilities: dict, consts: dict[str, int]) -> None:
    tools = {}
    for name, value in _value_map(d, "recipe_tools.tsv").items():
        gamevals = value.split(";")
        if "" in gamevals or len(set(gamevals)) != len(gamevals):
            fail(f"recipe_tools.tsv {name}: empty or duplicate gameval in {value!r}")
            continue
        tools[name] = [cache.obj_gameval(g) for g in gamevals]
    # The vocabulary covers the whole wiki bucket, including non-processing skills (e.g. Tinderbox).
    unused_tools = set(tools)
    groups_by_text = {}
    for _, recipe in wiki.recipes:
        text = recipe.get("tools", "")
        if text not in groups_by_text:
            groups_by_text[text] = tool_groups(text, tools, unused_tools)
    for name in sorted(unused_tools):
        fail(f"recipe_tools.tsv {name!r}: no matching wiki tool token")
    variants: dict[str, list[int]] = defaultdict(list)
    for label, conds, _ in tsv(f"{d}/cooking_variants.tsv"):
        variants[label.casefold()].append(sum(TIER_BITS[c] for c in conds.split("+")))
    fac_by_string = {}
    for name, (bit, strings, _) in facilities.items():
        for s in strings:
            if s.casefold() in fac_by_string:
                fail(f"facilities.tsv {name}: duplicate recipe facility {s!r}")
            fac_by_string[s.casefold()] = bit
    burnt_of = {r[0]: r[1] for f in ("burnt_or.tsv", "burnt.tsv") for r in tsv(f"{d}/{f}")}
    ticksnotes = {}
    for page, lst in wiki.pages.items():
        for tmpl, p in lst:
            if tmpl == "Recipe" and p.get("ticksnote"):
                ticksnotes[(strip_links(p.get("output1", page)).lower(), str(p.get("ticks", "")).strip())] = p["ticksnote"]
    stated = _value_map(d, "recipe_ticks.tsv")
    facility_fix = _value_map(d, "recipe_facilities.tsv")
    unused_ticks, unused_facilities = set(stated), set(facility_fix)
    burnt_allowed = {r[0] for r in tsv(f"{d}/recipe_burnt_allow.tsv")}
    cook_heat_mask = (facilities["fire"][0] | facilities["range"][0]
                      | facilities["range_lumbridge"][0] | facilities["range_hosidius"][0])
    # Swordfish & Cooked kyatt share the 8-tier Lobster/Monkfish/Shark/Anglerfish structure (wiki merges plain Range
    # into "Range or cooking gauntlets", giving plain Range stop-burn 81 instead of 86 and omitting 0x44/0x50/0x60).
    swordfish_kyatt_tiers = (
        (18, 292, TIER_BITS["fire"]),
        (18, 292, TIER_BITS["range"]),
        (30, 310, TIER_BITS["fire"] | TIER_BITS["gauntlets"]),
        (30, 310, TIER_BITS["range"] | TIER_BITS["gauntlets"]),
        (30, 304, TIER_BITS["hosidius5"]),
        (43, 317, TIER_BITS["hosidius10"]),
        (42, 322, TIER_BITS["hosidius5"] | TIER_BITS["gauntlets"]),
        (55, 335, TIER_BITS["hosidius10"] | TIER_BITS["gauntlets"]),
    )
    # LostCity gem.dbrow semi-precious gem cutting success curves (fail produces Crushed gem, 1633).
    semi_precious_gems = {"Opal": (128, 250), "Jade": (90, 240), "Red topaz": (100, 245)}
    crushed_gem = cache.obj_gameval("crushed_gemstone")
    craft_3t_tools = {cache.obj_gameval("needle"), cache.obj_gameval("costumeneedle"), cache.obj_gameval("hammer")}
    for page, p in wiki.recipes:
        skills = p.get("skills", [])
        if not skills or skills[0].get("name") not in PROCESSING:
            continue
        use_ticks = page in stated and not str(p.get("ticks", "")).strip()
        if use_ticks:
            p = dict(p, ticks=stated[page])
        out = p.get("output", {})
        if not isinstance(out, dict):
            t.report.append(f"#\trecipe out of scope\t{page}\toutput is not one item: {out!r}")
            continue
        key = f"{page}|{out.get('subtxt', '')}"
        ctx = f"recipe {key}"
        reason = t.exclusion("recipe", key) or t.exclusion("recipe", page)
        if reason is not None:
            t.report.append(f"#\trecipe excluded\t{key}\t{reason}")
            continue
        if norm(out.get("name", "")).startswith("burnt ") and key not in burnt_allowed:
            reason = "output is a burnt obj (deliberate burning)"
        if len(skills) > 1:
            reason = "second skill (spell or minigame row)"
        mats = p.get("materials", [])
        fac_raw = facility_fix.get(page, p.get("facilities", ""))
        fac_text = strip_links(fac_raw)
        if fac_raw in ("", "N/A"):
            fmask = 0
        elif fac_raw.casefold() in fac_by_string:
            fmask = fac_by_string[fac_raw.casefold()]
        else:
            reason = reason or f"facility '{fac_text}' not in facilities.tsv"
            fmask = 0
        timing = recipe_ticks(p, ticksnotes)
        if timing is None:
            reason = reason or f"ticks '{p.get('ticks')}' not stated on the wiki"
        groups = groups_by_text[p.get("tools", "")]
        if groups is None:
            reason = reason or f"tool '{strip_links(p.get('tools', ''))}' not in recipe_tools.tsv"
        if reason:
            t.report.append(f"#\trecipe out of scope\t{key}\t{reason}")
            continue
        skill = skills[0]
        if not str(skill.get("level", "")).isdigit():
            fail(f"{ctx}: level '{skill.get('level')}' is not a number")
            continue
        level = int(skill["level"])
        if not re.fullmatch(r"\d+(\.\d)?", str(skill.get("experience", ""))):
            t.report.append(f"#\trecipe out of scope\t{key}\txp '{skill.get('experience')}' not a number")
            continue
        xp = tenths(str(skill["experience"]))
        inputs = []
        for m in mats:
            raw_q = str(m.get("quantity", "1"))
            if m["name"] == "Thread":
                inputs.append((res.obj(m["name"], ctx), IO_FRACTION, 1, 5))
                continue
            if re.fullmatch(r"0\.\d+", raw_q):
                fail(f"{ctx}: fractional material {m['name']} {raw_q} (only thread is counted in uses)")
                continue
            q = parse_qty(raw_q)
            if q is None:
                fail(f"{ctx}: material quantity '{m.get('quantity')}'")
                continue
            inputs.append(io(res.obj(m["name"], ctx), q[0], q[1], q[2]))
        oq = parse_qty(str(out.get("quantity", "1")))
        if oq is None:
            fail(f"{ctx}: output quantity '{out.get('quantity')}'")
            continue
        outputs = [io(res.obj(out["name"], ctx), oq[0], oq[1], oq[2])]
        ticks, first, single = timing
        if skill["name"] == "Cooking":
            if (fmask & cook_heat_mask) and ticks != 4:
                ticks = first = single = 4
            elif not fmask and ticks < 2:
                ticks, first, single = 2, 2, 3
        elif skill["name"] == "Crafting" and ticks == 0:
            slow = any(o in craft_3t_tools for g in groups for o in g)
            ticks, first, single = (3, 3, 4) if slow else (2, 2, 3)
        elif skill["name"] == "Smithing":
            if page == "Mithril battleaxe" and fmask == facilities["anvil"][0]:
                ticks, first, single = 5, 5, 6
            elif page in ("Bronze bar", "Gold bar") and fmask == facilities["furnace"][0]:
                ticks, first, single = 4, 4, 5
            elif page.endswith(" cannonball") and fmask == facilities["furnace"][0] and ticks == 10:
                ticks, first, single = 8, 8, 9
        tiers, low, high, fail_obj = [], 0, 0, NONE16
        if skill["name"] == "Cooking":
            if page in ("Swordfish", "Cooked kyatt"):
                for lo, hi, cond in swordfish_kyatt_tiers:
                    tiers.append((lo, hi, NONE16, level, ticks, cond, 0))
                fmask |= facilities["fire"][0]
                fail_obj = burnt(cache, outputs[0][0], burnt_of, ctx)
            else:
                charts = [c for c in wiki.charts(page) if all(label.casefold() in variants for label, *_ in c)]
                if len(charts) > 1:
                    fail(f"{ctx}: {len(charts)} cooking charts")
                if charts:
                    for label, lo, hi, req in charts[0]:
                        for cond in variants[label.casefold()]:
                            tiers.append((lo, hi, NONE16, level, ticks, cond, 0))
                    if any(c & TIER_BITS["fire"] for c in (x[5] for x in tiers)):
                        fmask |= facilities["fire"][0]
                    fail_obj = burnt(cache, outputs[0][0], burnt_of, ctx)
        if skill["name"] == "Crafting" and page in semi_precious_gems and len(inputs) == 1:
            low, high = semi_precious_gems[page]
            fail_obj = crushed_gem
        if skill["name"] == "Smithing" and len(inputs) == 1 and norm(out["name"]) == "iron bar" and fmask == facilities["furnace"][0]:
            low = high = consts["IRON_SMELT_SUCCESS"] - 1
        note, flags = "", 0
        if skill["name"] == "Herblore" and len(mats) == 1 and norm(mats[0]["name"]).startswith("grimy "):
            ticks, first, single = consts["HERB_CLEAN_TICKS"], 0, 1
            flags = ROW_HELD_ALL
            note = "; constants.tsv HERB_CLEAN_TICKS; held op cleans all"
        elif skill["name"] == "Cooking" and fmask:
            flags = ROW_SINGLE_IN_OP
            note = "; single: OR CookingEvents.kt cookInstant (one cookable item cooks in the op)"
        if use_ticks:
            unused_ticks.discard(page)
            if ticks != int(stated[page]) or max(ticks, first, single) >= TICKS_UNKNOWN:
                fail(f"recipe_ticks.tsv {page}: {stated[page]!r} conflicts with recipe timing ({ticks}, {first}, {single})")
                continue
        unused_facilities.discard(page)
        t.add("PRODUCE", skill["name"].lower(), level, xp, ticks=ticks, first_ticks=first, single_ticks=single, row_flags=flags, low=low, high=high, tiers=tiers,
              inputs=inputs, outputs=outputs, tools=groups, facility_mask=fmask, fail_obj=fail_obj, name=key,
              source=f"wiki bucket recipe {page}" + (f"; chart {page} rev {wiki.revid.get(page)}" if tiers else "") + note)
    for page in sorted(unused_ticks):
        fail(f"recipe_ticks.tsv {page}: no generated recipe uses {stated[page]!r} for missing wiki ticks")
    for page in sorted(unused_facilities):
        fail(f"recipe_facilities.tsv {page}: no generated recipe uses facility {facility_fix[page]!r}")
    cook_mask = facilities["fire"][0] | facilities["range"][0]
    for uncooked, cooked, level, xp, ticks, source in tsv(f"{d}/cooking_lostcity.tsv"):
        t.add("PRODUCE", "cooking", int(level), tenths(xp), ticks=int(ticks), row_flags=ROW_SINGLE_IN_OP, inputs=[io(cache.obj_gameval(uncooked))],
              outputs=[io(cache.obj_gameval(cooked))], facility_mask=cook_mask, name=f"cook {uncooked}", source=f"cooking_lostcity.tsv: {source}")


def burnt(cache: Cache, cooked: int, burnt_of: dict[str, str], ctx: str) -> int:
    gameval = cache.obj[cooked][0] if cooked in cache.obj else ""
    if gameval in burnt_of:
        return cache.obj_gameval(burnt_of[gameval])
    ids = cache.obj_by_name.get(f"burnt {cache.obj[cooked][1].lower()}", []) if cooked in cache.obj else []
    if len(ids) == 1:
        return ids[0]
    fail(f"{ctx}: no burnt obj for {gameval}, add it to burnt.tsv")
    return NONE16


def load_facilities(d: str, cache: Cache) -> dict:
    out = {}
    for bit, (name, strings, matchers, op, _) in enumerate(tsv(f"{d}/facilities.tsv")):
        if name.upper() in (key.upper() for key in out):
            fail(f"facilities.tsv: duplicate facility {name!r}")
            continue
        if bit >= 16:
            fail(f"facilities.tsv {name}: too many facilities for a 16-bit mask")
        locs = []
        for m in matchers.split(";"):
            kind, _, value = m.partition(":")
            if kind not in ("name", "gameval") or not value:
                fail(f"facilities.tsv {name}: expected name: or gameval: matcher, got {m!r}")
                continue
            ids = cache.loc_by_name.get(value.lower(), []) if kind == "name" else [cache.loc_by_gameval[value]]
            locs += [i for i in ids if op == "-" or op.lower() in cache.loc_ops(i)]
        if not locs:
            fail(f"facilities.tsv {name}: no cache loc matches {matchers!r} with op {op!r}")
        out[name] = (1 << bit, [s for s in strings.split("|") if s], cache.with_parents(locs))
    return out


def num(s: str) -> bool:
    return bool(re.fullmatch(r"\d+(\.\d+)?", s.replace(",", "").strip()))


def target_ops(cache: Cache, ids: list[int], wanted: tuple[str, ...], npc: bool) -> tuple[list[int], str]:
    found = {}
    for i in ids:
        for o in (cache.npc[i][2] if npc else cache.loc[i][4]):
            if o.lower() in wanted:
                found.setdefault(i, o)
                if not npc:
                    for parent in cache.loc_parents.get(i, []):
                        found.setdefault(parent, o)
    names = sorted(set(found.values()))
    return sorted(found), names[0] if names else ""


ROW_SINGLE_IN_OP = 1
ROW_HELD_ALL = 2
COLOURED_LOGS = ("Red logs", "Green logs", "Blue logs", "Purple logs", "White logs")


def firemaking(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, consts: dict[str, int]) -> None:
    tinderbox = [cache.obj_gameval("tinderbox")]
    fire_loc = cache.loc_by_gameval["fire"]
    ashes = cache.obj_gameval("ashes")
    for page in sorted(wiki.pages):
        for p in wiki.templates(page, "Firemaking info"):
            if p.get("type") != "logs":
                continue
            level = p.get("level") or p.get("skill1lvl1")
            xp = p.get("xp") or p.get("skill1exp1")
            if not (level and xp and num(level) and num(xp)) or (p.get("tool1") and "Tinderbox" not in p["tool1"]):
                t.report.append(f"#\tfiremaking out of scope\t{page}\tno plain tinderbox level/xp")
                continue
            aux = len(t.side["fire"])
            t.side["fire"].append((fire_loc, ashes, consts["FIRE_LIFETIME_LO"], consts["FIRE_LIFETIME_HI"], consts["ASHES_TICKS"]))
            coloured = page in COLOURED_LOGS
            low, high = (consts["COLOURED_LOG_SUCCESS"],) * 2 if coloured else (consts["FIREMAKING_LOW"], consts["FIREMAKING_HIGH"])
            t.add("FIREMAKING", "firemaking", int(level), tenths(xp), ticks=consts["FIREMAKING_TICKS"],
                  first_ticks=consts["FIREMAKING_FIRST_TICKS"], low=low, high=high,
                  inputs=[io(res.obj(page, f"firemaking {page}"))], tools=[tinderbox], aux=aux, name=page,
                  source=f"wiki {page} rev {wiki.revid.get(page)} Firemaking info; constants.tsv FIREMAKING_*" + ("; COLOURED_LOG_SUCCESS" if coloured else ""))


def stun_ticks(time: str | None, std: int) -> tuple[int, str]:
    if time is None or time == "5s":
        return std, "wiki Thieving Pickpocketing standard stun (constants.tsv PICKPOCKET_STUN_TICKS)"
    ticks = parse_duration(time if time.endswith("s") else time + "s")
    return (ticks[0], f"stun timer {time}") if ticks else (0xFF, f"stun timer {time} is not a whole tick count, SKILL_NONE8")


def thieving(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str, consts: dict[str, int]) -> None:
    kinds = {"Pickpocket": ("PICKPOCKET", ("pickpocket",), True), "Stall": ("STALL", ("steal-from", "steal from"), False),
             "Chest": ("CHEST", ("search for traps", "pick-lock", "picklock"), False)}
    classes = {page: (None if cls == "-" else cls, None if damage == "-" else int(damage), source)
               for page, cls, damage, source in _unique_rows(d, "thieving_class.tsv")}
    for page in classes:
        assert wiki.templates(page, "Thieving info"), page
    chest_respawn = {page: (NONE16 if ticks == "-" else int(ticks), source)
                     for page, ticks, source in _unique_rows(d, "chest_respawn.tsv")}
    pouches = t.side["pouches"]
    pouch_of = {}
    for suffix, lo, hi, pages in tsv(f"{d}/coin_pouches.tsv"):
        obj = cache.obj_gameval("pickpocket_coin_pouch_" + suffix)
        if pouches and obj <= pouches[-1][0]:
            fail(f"coin_pouches.tsv must be ordered by unique object id: {suffix}")
        if not 0 < int(lo) <= int(hi) <= NONE16 or len(pouches) >= 255:
            fail(f"coin_pouches.tsv out of range: {suffix}")
        pouches.append((obj, int(lo), int(hi)))
        for key in pages.split(";"):
            if key in pouch_of:
                fail(f"duplicate coin pouch for {key}")
            pouch_of[key] = len(pouches)
    coins = res.obj("Coins", "pickpocket")
    pouch_objs = {obj for obj, _, _ in pouches}
    for page in sorted(wiki.pages):
        for p in wiki.templates(page, "Thieving info"):
            if p.get("type") not in kinds:
                continue
            kind, ops, npc = kinds[p["type"]]
            ctx = f"thieving {page}"
            reason = t.exclusion("thieving", page)
            if reason is not None:
                t.report.append(f"#\tthieving excluded\t{page}\t{reason}")
                continue
            if not (num(p.get("level", "")) and num(p.get("xp", ""))):
                t.report.append(f"#\tthieving out of scope\t{page}\tversioned or non-numeric level/xp")
                continue
            version = p.get("dropversion") if npc else None
            ids = wiki.infobox_ids(page, ("Infobox NPC", "Infobox Monster") if npc else ("Infobox Scenery",), version)
            ids, op = target_ops(cache, [i for i in ids if i in (cache.npc if npc else cache.loc)], ops, npc)
            if not ids:
                t.report.append(f"#\tthieving out of scope\t{page}\tno cache {'npc' if npc else 'loc'} with a {'/'.join(ops)} op")
                continue
            cls_page, cls_damage, cls_source = classes.get(page, (None, None, ""))
            cls = wiki.one(cls_page, "Thieving info") if cls_page else {}
            source = f"wiki {page} rev {wiki.revid.get(page)} Thieving info" + (f"; thieving_class.tsv: {cls_source}" if cls_source else "")
            low = high = 0
            respawn, stun, dmg_lo, dmg_hi = 0, 0, 0, 0
            if kind == "PICKPOCKET":
                charts = wiki.charts(page)
                if not charts:
                    t.report.append(f"#\tthieving out of scope\t{page}\tno success chart")
                    continue
                normal = [line for c in charts for line in c if line[0] == "Normal"] or (charts[0] if len(charts) == 1 and len(charts[0]) == 1 else [])
                if len(normal) != 1:
                    fail(f"{ctx}: no single Normal pickpocket chart line in {[[line[0] for line in c] for c in charts]}")
                    continue
                _, low, high, _ = normal[0]
                stun, stun_src = stun_ticks(p.get("time") or cls.get("time"), consts["PICKPOCKET_STUN_TICKS"])
                damage = p.get("damage") or cls.get("damage") or (str(cls_damage) if cls_damage is not None else None)
                m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", damage or "")
                dmg_lo, dmg_hi = (int(m.group(1)), int(m.group(2) or m.group(1))) if m else (0xFF, 0xFF)
                source += f"; {stun_src}" + ("" if m else "; stun damage unpublished, SKILL_NONE8")
            elif p.get("time"):
                timed = parse_duration(p["time"])
                if timed is None:
                    t.report.append(f"#\tthieving out of scope\t{page}\trespawn time '{p.get('time')}' not a tick count")
                    continue
                respawn = timed[0]
            elif page in chest_respawn:
                respawn, why = chest_respawn[page]
                source += f"; chest_respawn.tsv: {why}"
            else:
                fail(f"{ctx}: no respawn time on the page, add it to chest_respawn.tsv")
                continue
            loot_first, loot_count = loot_lines(t, wiki, res, page, "Thieving", ctx, version)
            if loot_count == 0 and cls_page:
                loot_first, loot_count = loot_lines(t, wiki, res, cls_page, "Thieving", ctx)
            if loot_count == 0:
                fail(f"{ctx}: no thieving loot on the page or its thieving_class.tsv class page")
            # Wiki loot rows usually list the contents, not the item actually received.
            pouch = 0
            if npc:
                key = f"{page}#{version}" if version else cls_page or page
                for i in range(loot_first, loot_first + loot_count):
                    obj, flags, lo, hi, n, den = t.loot[i]
                    if obj != coins and obj not in pouch_objs:
                        continue
                    if key not in pouch_of or pouch:
                        fail(f"{ctx}: expected one coin payout and a coin_pouches.tsv entry for {key}")
                        continue
                    pouch = pouch_of[key]
                    item, gp_lo, gp_hi = pouches[pouch - 1]
                    if (lo, hi) != ((gp_lo, gp_hi) if obj == coins else (1, 1)):
                        fail(f"{ctx}: payout disagrees with coin_pouches.tsv")
                    t.loot[i] = (item, flags, 1, 1, n, den)
                    source += "; coin_pouches.tsv"
            aux = len(t.side["thieve"])
            t.side["thieve"].append((loot_first, loot_count, respawn, stun, dmg_lo, dmg_hi, pouch))
            t.add(kind, "thieving", int(p["level"]), tenths(p["xp"]), ticks={"PICKPOCKET": consts["PICKPOCKET_TICKS"], "STALL": consts["STALL_DELAY"] + 1, "CHEST": consts["CHEST_DISARM_DELAY"] + 1}[kind],
                  low=low, high=high, target=ids, op=op, aux=aux, name=page, source=source)


def tanning(t: Tables, res: Resolver, d: str) -> None:
    """One TAN row per tanning.tsv line: the tanner npcs' Trade op, the hide and its price in coins in, the leather out, no xp. A
    tanner's rows stay consecutive: one npc op cascade."""
    coins = res.obj("Coins", "tanning")
    for tanner, hide, leather, price, source in tsv(f"{d}/tanning.tsv"):
        ctx = f"tanning {tanner} {hide}"
        t.add("TAN", "crafting", 1, 0, ticks=0, target=res.npcs(tanner, ctx, "trade"), op="Trade", inputs=[io(res.obj(hide, ctx)), io(coins, int(price))],
              outputs=[io(res.obj(leather, ctx))], name=f"{tanner}: {hide} -> {leather}", source=f"tanning.tsv: {source}")


def versioned_ids(wiki: Wiki, page: str) -> list[tuple[set[str], list[int]]]:
    out = []
    for p in wiki.templates(page, "Infobox Scenery"):
        for k, v in p.items():
            m = re.fullmatch(r"id(\d*)", k)
            if m:
                n = m.group(1)
                names = {p.get(f"version{n}", n).lower()} | {o.strip().lower() for o in p.get(f"options{n}", "").split(",") if n and o.strip()}
                out.append((names, [int(x) for x in re.findall(r"\b\d+\b", v) if not v.startswith("hist")]))
    return out


def agility(t: Tables, wiki: Wiki, cache: Cache, d: str) -> None:
    steps: dict[str, list[list[str]]] = defaultdict(list)
    for row in _unique_rows(d, "wiki_agility_steps.tsv", itemgetter(0, 2)):
        steps[row[0]].append(row)
    step_version = _value_map(d, "agility_step_versions.tsv")
    moves = {r[0]: r for r in _unique_rows(d, "agility_moves.tsv")}
    marks = {r[0]: r for r in _unique_rows(d, "agility_marks.tsv")}
    lap_bonus = {f"{course}#{step}": xp for course, step, xp, _ in _unique_rows(d, "agility_lap_bonus.tsv", itemgetter(0, 1))}
    move_kinds = {"WALK": 1, "JUMP": 2, "EDGE": 3}
    froms = {"agent": 0, "loc": 1, "abs": 2, "-": 0}
    sides = {"-": 0, "north": 1, "south": 2, "east": 3, "west": 4, "atsouth": 5, "atwest": 6}

    def move_fields(key: str) -> tuple:
        if key not in moves:
            return (0,) * 18
        _, mv, frm, x, y, plane, pre, post, side, arrive, anim, fail, fail_ticks, fx, fy, fplane, permille, _ = moves.pop(key)
        lo, hi = (0, 0) if fail == "-" else (int(v) for v in fail.split("/"))
        ffrom, _, fp = fplane.partition(":") if ":" in fplane else ("abs", "", fplane)
        return (move_kinds[mv], froms[frm], sides[side], int(arrive), int(x), int(y), int(plane), int(pre), int(post), int(fail_ticks),
                cache.anim_gameval(anim), lo, hi, int(fx), int(fy), froms[ffrom], int(fp), int(permille))

    for course, _ in _unique_rows(d, "agility_courses.tsv"):
        cid = len(t.side["course"])
        info = next((p for p in wiki.templates(course, "Agility info") if p.get("type") == "Completion Bonus"), {})
        named = {info[k].lower(): info.get(k[:-4] + "exp", "") for k in info if k.startswith("skill") and k.endswith("name")}
        agility_xp = info.get("xp") or named.pop("agility", "")
        bonus = tenths(agility_xp) if num(agility_xp) else 0
        others = [(SKILLS.index(n), tenths(x)) for n, x in named.items() if num(x)]
        if len(others) > 1:
            fail(f"agility {course}: completion bonus in {len(others)} skills besides Agility, SkillCourse holds one")
        bonus2 = (0, 0) if course == "Barbarian Outpost Agility Course" else (others[0] if others else (0, 0))

        first_row = len(t.rows)
        course_level = 1
        for _, revid, step, link, label, xp, can_fail in steps[course]:
            key = f"{course}#{step}"
            if key in lap_bonus:
                expected = lap_bonus.pop(key)
                if expected != xp:
                    fail(f"agility_lap_bonus.tsv {key}: xp {expected} differs from the wiki table {xp}")
                bonus, xp = tenths(xp), "0"
            reason = t.exclusion("agility", key)
            if reason is not None:
                t.report.append(f"#\tagility excluded\t{key}\t{reason}")
                continue
            page, _, anchor = link.replace("_", " ").partition("#")
            versions = versioned_ids(wiki, page)
            version = step_version.get(key, "")
            want = {anchor.lower(), label.lower(), version.lower()} - {""}
            match = [ids for names, ids in versions if names & want]
            if anchor.isdigit() and int(anchor) <= len(versions):
                match = [versions[int(anchor) - 1][1]]
            if len(versions) == 1:
                match = [versions[0][1]]
            if version.startswith("id:"):
                match = [[int(v) for v in version[3:].split(",")]]
            if len(match) != 1:
                fail(f"agility {key} {page}: {len(match)} of {len(versions)} infobox versions match {sorted(want)}, versions "
                     f"{[sorted(n) for n, _ in versions]}: name the version in agility_step_versions.tsv")
                continue
            ids = match[0]
            locs = cache.with_parents([i for i in ids if i in cache.loc])
            info = next((p for p in wiki.templates(page, "Agility info")), {})
            level = int(info["level"]) if num(info.get("level", "")) else course_level
            course_level = max(course_level, level)
            if not locs:
                fail(f"agility {key} {page}: no cache loc with an op")
                continue
            ops = sorted({o for i in locs for o in cache.loc[i][4] if o}) or [""]
            aux = len(t.side["obstacle"])
            t.side["obstacle"].append((cid, int(step), {"Yes": 1, "No": 0}.get(can_fail, 2), *move_fields(key)))
            t.add("OBSTACLE", "agility", level, tenths(xp), ticks=TICKS_UNKNOWN, target=locs, op=ops[0], aux=aux, name=f"{course} {step} {label}",
                  source=f"wiki {course} rev {revid} experience table; {page} Infobox Scenery")
        mark = (0, 0, 0, NONE16, 0)
        if course in marks:
            _, chance, penalty, tiles, _ = marks.pop(course)
            mnum, mden = (int(v) for v in chance.split("/"))
            first = len(t.dest)
            for tile in tiles.split(";"):
                x, y, plane = (int(v) for v in tile.split(","))
                t.dest.append(osrs_tile(x, y, plane))
            mark = (mnum, mden, int(penalty), first, len(t.dest) - first)
        level = t.rows[first_row]["level"] if len(t.rows) > first_row else 1
        t.side["course"].append((bonus, bonus2[1], first_row, len(t.rows) - first_row, mark[0], mark[1], mark[2], level, mark[3], mark[4], bonus2[0]))
        shared: dict[int, list[int]] = defaultdict(list)
        for r in range(first_row, len(t.rows)):
            shared[t.rows[r]["target"]].append(t.side["obstacle"][t.rows[r]["aux"]][1])
        for tg, step_list in shared.items():
            if len(step_list) > 1:
                t.report.append(f"#	agility shared target	{course}	steps {step_list} share loc ids {list(t.targets[tg])}: course progress picks the step")
    for key in moves:
        fail(f"agility_moves.tsv {key} matches no obstacle row")
    for course in marks:
        fail(f"agility_marks.tsv {course} is not a course")
    for key in lap_bonus:
        fail(f"agility_lap_bonus.tsv {key} is not a course step")


def shortcuts(t: Tables, wiki: Wiki, cache: Cache, d: str) -> None:
    """One SkillShortcut per cache loc (and its multiloc parents) of a wiki page whose Agility info is a Shortcut: xp and failxp in
    tenths, the page's first Skilling success chart line as the fail roll (0/0: it never fails), then agility_shortcut_fails.tsv's anim
    and failure. Sorted by loc; a loc on two pages keeps the first page's row."""
    rows: dict[int, list] = {}
    for page in sorted(wiki.pages):
        info = next((p for p in wiki.templates(page, "Agility info") if p.get("type") == "Shortcut"), None)
        if not info:
            continue
        charts = wiki.charts(page)
        low, high = charts[0][0][1:3] if charts and charts[0] else (0, 0)
        xp = tenths(info["xp"]) if num(info.get("xp", "")) else 0
        fail_xp = tenths(info["failxp"]) if num(info.get("failxp", "")) else 0
        for loc in cache.with_parents([i for i in wiki.infobox_ids(page, ("Infobox Scenery",)) if i in cache.loc]):
            if loc in rows:
                t.report.append(f"#\tagility shortcut\t{page}\tloc {loc} already on another page")
                continue
            rows[loc] = [loc, xp, fail_xp, low, high, NONE16, 0, 0, 0, -1, 0, 0, 0]
    for name, fail_roll, anim, ticks, tile, permille, damage, poison, fail_xp, _ in tsv(f"{d}/agility_shortcut_fails.tsv"):
        if name not in cache.loc_by_gameval:
            fail(f"agility_shortcut_fails.tsv: loc gameval {name} not in the cache")
            continue
        loc = cache.loc_by_gameval[name]
        r = rows.setdefault(loc, [loc, 0, 0, 0, 0, NONE16, 0, 0, 0, -1, 0, 0, 0])
        if fail_roll != "-":
            r[3], r[4] = (int(v) for v in fail_roll.split("/"))
        if fail_xp != "-":
            r[2] = int(fail_xp)
        r[5:9] = [cache.anim_gameval(anim), int(ticks), int(damage), int(poison)]
        if tile != "-":
            x, y, plane = (int(v) for v in tile.split(","))
            r[9:12] = [plane, x, y]
        r[12] = int(permille)
    t.side["shortcut"] = [tuple(rows[k]) for k in sorted(rows)]


def forage(t: Tables, cache: Cache, d: str) -> None:
    """forage.tsv rows: loc gameval, op name checked against the loc's (or its multiloc views') ops, objs by gameval."""
    kinds = {"CROP": 0, "FILL": 1, "MILK": 2, "HOPPER": 3, "LEVER": 4, "BIN": 5}
    flag_bits = {"arrive": 1, "onto": 2, "gloves": 4}
    children: dict[int, list[int]] = defaultdict(list)
    for child, parents in cache.loc_parents.items():
        for p in parents:
            children[p].append(child)
    for kind, loc, op, in_obj, out_obj, delay, respawn, deplete, flags, anim, _ in tsv(f"{d}/forage.tsv"):
        if loc not in cache.loc_by_gameval:
            fail(f"forage.tsv: loc {loc} not in the cache")
            continue
        lid = cache.loc_by_gameval[loc]
        slot = 6
        if op != "use":
            views = [lid] + children[lid]
            slots = {k + 1 for v in views for k, o in enumerate(cache.loc[v][4]) if o.lower() == op.lower()}
            if len(slots) != 1:
                fail(f"forage.tsv: loc {loc} op {op} is in slots {sorted(slots)} of the loc and its views")
                continue
            slot = slots.pop()
        dnum, dden = (int(v) for v in deplete.split("/"))
        bits = 0 if flags == "-" else sum(flag_bits[f] for f in flags.split(","))
        t.side["forage"].append((lid, kinds[kind], slot, bits, int(delay), dnum, dden,
                                 NONE16 if in_obj == "-" else cache.obj_gameval(in_obj), NONE16 if out_obj == "-" else cache.obj_gameval(out_obj),
                                 int(respawn), cache.anim_gameval(anim)))


def doors(t: Tables, cache: Cache, d: str) -> None:
    """doors.tsv rows by loc gameval; a closed half offers Open as op 1, an opened half Close."""
    want = {"closed": "open", "opened": "close"}
    for kind, side, state, loc, nxt, _source in tsv(f"{d}/doors.tsv"):
        ids = []
        for g in (loc, nxt):
            if g not in cache.loc_by_gameval:
                fail(f"doors.tsv: loc {g} not in the cache")
            ids.append(cache.loc_by_gameval.get(g, 0xFFFFFFFF))
        if ids[0] != 0xFFFFFFFF and cache.loc[ids[0]][4][0].lower() != want[state]:
            fail(f"doors.tsv: {loc} op 1 is {cache.loc[ids[0]][4][0]!r}, not {want[state].title()}")
        t.side["door"].append((ids[0], ids[1], {"single": 0, "double": 1, "gate": 2, "member": 3}[kind], {"-": 0, "left": 0, "right": 1}[side], state == "opened"))


def runecraft(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str) -> None:
    mults = {r[0].casefold(): [] if r[1] == "-" else [int(v) for v in r[1].split(";")] for r in tsv(f"{d}/rc_multiples.tsv")}
    for page, p in wiki.recipes:
        skills = p.get("skills", [])
        if not skills or skills[0].get("name") != "Runecraft" or len(skills) > 1:
            continue
        mats = p.get("materials", [])
        out = p.get("output", {})
        if not isinstance(out, dict) or str(out.get("name")).casefold() not in mults or len(mats) != 1 or mats[0]["name"] not in ("Rune essence", "Pure essence") or not str(p.get("ticks", "")).isdigit():
            t.report.append(f"#\trunecraft out of scope\t{page}\t{[m['name'] for m in mats]} at {p.get('facilities')}")
            continue
        ctx = f"runecraft {page} {mats[0]['name']}"
        facility = strip_links(p.get("facilities", ""))
        ids = sorted({int(i) for _, i in wiki.ids["scenery"].get(facility, [])}) or wiki.infobox_ids(facility, ("Infobox Scenery",))
        locs, op = target_ops(cache, [i for i in ids if i in cache.loc], ("craft-rune",), False)
        if not locs:
            fail(f"{ctx}: no Craft-rune loc for facility '{facility}'")
            continue
        aux = len(t.side["rc"])
        t.side["rc"].append((len(t.side["rc_mult"]), len(mults[out["name"].casefold()])))
        t.side["rc_mult"] += mults[out["name"].casefold()]
        t.add("RUNECRAFT", "runecraft", int(skills[0]["level"]), tenths(skills[0]["experience"]), ticks=int(p["ticks"]), target=locs, op=op,
              inputs=[io(res.obj(mats[0]["name"], ctx))], outputs=[io(res.obj(out["name"], ctx))], aux=aux, name=f"{out['name']} from {mats[0]['name']}",
              source=f"wiki bucket recipe {page}; rc_multiples.tsv")


def prayer(t: Tables, wiki: Wiki, cache: Cache, res: Resolver) -> None:
    for page in sorted(wiki.pages):
        for p in wiki.templates(page, "Prayer info"):
            if p.get("type") not in ("bone", "ashes") or not num(p.get("xp", "")) or not num(p.get("level", "")):
                if p.get("type") in ("bone", "ashes"):
                    t.report.append(f"#\tprayer out of scope\t{page}\tversioned or non-numeric xp")
                continue
            reason = t.exclusion("prayer", page)
            if reason is not None:
                t.report.append(f"#\tprayer excluded\t{page}\t{reason}")
                continue
            obj = res.obj(page, f"prayer {page}")
            t.add("BURY", "prayer", int(p["level"]), tenths(p["xp"]), ticks=0, inputs=[io(obj)], op="Bury" if p["type"] == "bone" else "Scatter",
                  name=page, source=f"wiki {page} rev {wiki.revid.get(page)} Prayer info")


RUNE_KEYS = {"Body", "Mind", "Air", "Water", "Earth", "Fire", "Chaos", "Death", "Blood", "Cosmic", "Nature", "Law", "Soul", "Astral", "Wrath", "Sunfire"}
BOOKS = {"Normal": 0, "Ancient": 1, "Lunar": 2, "Arceuus": 3}


HOME_TELEPORT = "Lumbridge Home Teleport"
TELE_BLOCK = "Tele Block"
CRUMBLE_UNDEAD = "Crumble Undead"


def spells(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str, consts: dict[str, int]) -> dict[str, list[int]]:
    """Infobox Spell rows (teleports with coords, utility, alchemy) and wiki bucket recipe rows cast by a spell. A recipe row
    takes the book of the item spell (enchant, superheat) with its level, xp and runes, the cast item being the first
    extra input, and that spell's row as its parent; recipe rows matching none (tablets made at a lectern, lunar recipes)
    keep book SKILL_NONE8. Teleports without TeleportLocationLine coords take spell_dests.tsv. Elemental combat spells (an Air,
    Water, Earth or Fire element and a numeric first damage value) are collected for combat_spells, the Ancient Magicks pages too
    (combat_spells appends their rows last so earlier row ids stay put). Each spellbook: its Infobox Spells in (level, name) order
    with their rows, none when out of scope (combat_spells writes them)."""
    item_spells: list[tuple[int, int, set, int, int, str, int]] = []
    curated = {page: [osrs_tile(int(x), int(y), int(plane))] for page, x, y, plane, _ in _unique_rows(d, "spell_dests.tsv")}
    curses = {page: (int(freeze), tenths(splash), source) for page, freeze, splash, source in _unique_rows(d, "curse_spells.tsv")}
    loc_spells = {page: (loc, out, element, source) for page, loc, out, element, source in _unique_rows(d, "loc_spells.tsv")}
    book: dict[str, tuple[int, int, int]] = {}
    for page in sorted(wiki.pages):
        for p in wiki.templates(page, "Infobox Spell"):
            ctx = f"spell {page}"
            if p.get("spellbook", "") in BOOKS:
                assert page not in book, page
                book[page] = (BOOKS[p["spellbook"]], int(p["level"]) if str(p.get("level", "")).isdigit() else 0, NONE16)
            if p.get("spellbook", "") == "Ancient":
                t.side["ancient_pages"].append((page, p))
                continue
            if page == TELE_BLOCK:
                t.side["tele_block"] = p
                continue
            if page == CRUMBLE_UNDEAD:
                t.side["crumble_undead"] = p
                continue
            kind = {"Teleport": 0, "Utility": 2, "Combat": 5}.get(p.get("type", ""))
            if page == HOME_TELEPORT:
                aux = len(t.side["spell"])
                t.side["spell"].append((BOOKS["Normal"], 6, 0xFF, 0, 0, len(t.dest), len(curated[page]), 0, 0, 0, 0, 0xFF, 0xFF))
                t.side["spell_parent"].append(NONE16)
                t.dest += curated[page]
                book[page] = (*book[page][:2], t.add("SPELL", "magic", 0, tenths(p["exp"]), ticks=consts["HOME_TELEPORT_LAND"], aux=aux, name=page,
                                                   source=f"wiki {page} rev {wiki.revid.get(page)} Infobox Spell; spell_dests.tsv; home_teleport.tsv"))
                continue
            damage = re.match(r"\s*(\d+)", p.get("damage", "") or "")
            if kind == 5 and page not in curses and (p.get("element") not in ELEMENTS or not damage or page.split()[-1] not in COMBAT_TIERS):
                t.report.append(f"#\tspell out of scope\t{page}\tcombat spell without an elemental tier and max hit (no handler)")
                continue
            book_id = BOOKS.get(p.get("spellbook", ""))
            speed = re.match(r"\s*(\d+)\s*(?:\[\[RuneScape clock\|)?ticks?", p.get("speed", ""))
            cost = re.fullmatch(r"\{\{RuneReq\|([^}]*)\}\}", p.get("cost", "").strip())
            if kind is None or book_id is None or not speed or not cost or not num(p.get("level", "")) or not num(p.get("exp", "")):
                t.report.append(f"#\tspell out of scope\t{page}\ttype {p.get('type')} book {p.get('spellbook')} speed '{p.get('speed')}' cost '{p.get('cost', '')[:40]}'")
                continue
            quest = strip_links(p.get("quest", "No")).strip()
            if quest not in ("", "No"):
                t.report.append(f"#\tspell out of scope\t{page}\tquest-gated ({quest}), no quest gate in the unlock list")
                continue
            runes = [kv.split("=") for kv in cost.group(1).split("|")]
            if page in loc_spells:
                loc, out, element, src = loc_spells[page]
                assert [kv for kv in runes if kv[0] not in RUNE_KEYS] == [["Orb", "1"]], (page, runes)
                aux = len(t.side["spell"])
                t.side["spell"].append((book_id, 7, 0xFF, 0, 0, len(t.dest), 0, 0, 0, 0, 0, 0xFF, ELEMENTS.index(element)))
                t.side["spell_parent"].append(NONE16)
                row = t.add("SPELL", "magic", int(p["level"]), tenths(p["exp"]), ticks=int(speed.group(1)),
                            inputs=[io(res.obj(f"{k} rune", ctx), int(v)) for k, v in runes if k in RUNE_KEYS] + [io(cache.obj_gameval("stafforb"))],
                            outputs=[io(cache.obj_gameval(out))], target=[cache.loc_by_gameval[loc]], aux=aux, name=page,
                            source=f"wiki {page} rev {wiki.revid.get(page)} Infobox Spell; loc_spells.tsv: {src}")
                book[page] = (*book[page][:2], row)
                continue
            if any(k not in RUNE_KEYS or not v.isdigit() for k, v in runes):
                t.report.append(f"#\tspell out of scope\t{page}\tcost {cost.group(1)} is not plain runes")
                continue
            dests = [osrs_tile(int(q["x"]), int(q["y"]), int(q.get("plane", "0") or 0)) for q in wiki.templates(page, "TeleportLocationLine")
                     if num(q.get("x", "")) and num(q.get("y", ""))]
            dests_from = "; TeleportLocationLine" if dests else ""
            if kind == 0 and not dests and page in curated:
                dests, dests_from = curated[page], "; spell_dests.tsv"
            if kind == 0 and not dests:
                t.report.append(f"#\tspell out of scope\t{page}\tteleport without TeleportLocationLine coords")
                continue
            if kind == 2 and page == "Telekinetic Grab":
                kind = 8
            if kind == 2 and re.search(r"enchant|superheat|alchemy", page, re.I):
                kind = {"High Level Alchemy": 3, "Low Level Alchemy": 4}.get(page, 1)
            if kind == 5:
                freeze, splash, curse_src = curses.get(page, (0, tenths(p["exp"]), ""))
                t.side["combat"].append((page, int(p["level"]), tenths(p["exp"]), int(speed.group(1)), [io(res.obj(f"{k} rune", ctx), int(v)) for k, v in runes],
                                         int(damage.group(1)), COMBAT_TIERS.index(page.split()[-1]), freeze, splash,
                                         f"wiki {page} rev {wiki.revid.get(page)} Infobox Spell" + (f"; curse_spells.tsv: {curse_src}" if curse_src else ""),
                                         ELEMENTS.index(p["element"]) if p.get("element") in ELEMENTS else 0xFF))
                continue
            if kind == 1:
                item_spells.append((int(p["level"]), tenths(p["exp"]), {(res.obj(f"{k} rune", ctx), int(v)) for k, v in runes}, book_id, int(speed.group(1)), page,
                                    len(t.rows)))
            aux = len(t.side["spell"])
            t.side["spell"].append((book_id, kind, 0xFF, 0, 0, len(t.dest), len(dests), 0, 0, 0, 0, 0xFF, 0xFF))
            t.side["spell_parent"].append(NONE16)
            t.dest += dests
            row = t.add("SPELL", "magic", int(p["level"]), tenths(p["exp"]), ticks=int(speed.group(1)),
                        inputs=[io(res.obj(f"{k} rune", ctx), int(v)) for k, v in runes], aux=aux, name=page,
                        source=f"wiki {page} rev {wiki.revid.get(page)} Infobox Spell" + dests_from)
            if page in book:
                book[page] = (*book[page][:2], row)
    for page, p in wiki.recipes:
        skills = p.get("skills", [])
        magic = [s for s in skills if s.get("name") == "Magic"]
        out = p.get("output", {})
        if not magic or not isinstance(out, dict):
            continue
        other = [s for s in skills if s.get("name") != "Magic"]
        mats = p.get("materials", [])
        ok = num(str(magic[0].get("level", ""))) and num(str(magic[0].get("experience", ""))) and str(p.get("ticks", "")).isdigit() and len(other) <= 1
        ok = ok and all(str(m.get("quantity", "")).isdigit() for m in mats) and str(out.get("quantity", "1")).isdigit()
        ok = ok and (not other or (num(str(other[0].get("experience", ""))) and num(str(other[0].get("level", "")))))
        ok = ok and str(magic[0]["level"]).isdigit() and int(magic[0]["level"]) >= 1
        if not ok or other and other[0]["name"].lower() not in SKILLS:
            t.report.append(f"#\tspell recipe out of scope\t{page}|{out.get('subtxt', '')}\tnon-numeric level/xp/ticks/quantity")
            continue
        ctx = f"spell recipe {page}"
        reason = t.exclusion("spell", page)
        if reason is not None:
            t.report.append(f"#\tspell recipe excluded\t{page}\t{reason}")
            continue
        inputs = [io(res.obj(m["name"], ctx), int(m["quantity"])) for m in mats]
        level, xp = int(magic[0]["level"]), tenths(str(magic[0]["experience"]))
        held = {(o, q) for o, _, q, _ in inputs}
        book_id, ticks, spell, parent = next(((b, sp, pg, r) for lv, x, runes, b, sp, pg, r in item_spells
                                              if lv == level and x == xp and runes <= held and len(held - runes) >= 1), (0xFF, int(p["ticks"]), None, NONE16))
        aux = len(t.side["spell"])
        t.side["spell_parent"].append(parent)
        t.side["spell"].append((book_id, 1, SKILLS.index(other[0]["name"].lower()) if other else 0xFF, int(other[0]["level"]) if other else 0,
                                tenths(str(other[0]["experience"])) if other else 0, len(t.dest), 0, 0, 0, 0, 0, 0xFF, 0xFF))
        t.add("SPELL", "magic", level, xp, ticks=ticks,
              inputs=inputs, outputs=[io(res.obj(out["name"], ctx), int(out.get("quantity", 1)))],
              aux=aux, name=f"{page}|{out.get('subtxt', '')}",
              source=f"wiki bucket recipe {page}" + (f"; ticks: wiki {spell} Infobox Spell speed (manual cast)" if spell else ""))
    t.side["book_map"] = book
    return curated


ELEMENTS = ("Air", "Water", "Earth", "Fire")
COMBAT_TIERS = ("Strike", "Bolt", "Blast", "Wave", "Surge", "Bind", "Snare", "Entangle")


def content_gaps(t: Tables, cache: Cache, d: str, consts: dict[str, int]) -> None:
    """shear.tsv (sheep -> sheared type, regrow ticks, anim), home_teleport.tsv (Lumbridge Home Teleport stages: tick, seq, spotanim,
    height) and essence_mine.tsv (teleporter npcs with the view op slot of Teleport and the portals' exit tile, the exit portal locs,
    the teleport spotanims). A teleporter with exit "spawn" exits on its single world.bin spawn tile."""
    consts["SHEARS_OBJ"] = cache.obj_gameval("shears")
    consts["WOOL_OBJ"] = cache.obj_gameval("wool")
    consts["GOLD_BAR_OBJ"], consts["GOLDSMITH_GAUNTLETS_OBJ"] = cache.obj_gameval("gold_bar"), cache.obj_gameval("gauntlets_of_goldsmithing")
    consts["CHAOS_GAUNTLETS_OBJ"] = cache.obj_gameval("gauntlets_of_chaos")
    consts["GOLD_ORE_OBJ"], consts["PERFECT_GOLD_ORE_OBJ"] = cache.obj_gameval("gold_ore"), cache.obj_gameval("perfect_gold_ore")
    for sheep, sheared, regrow, anim, _ in tsv(f"{d}/shear.tsv"):
        a, b = cache.npc_gameval(sheep), cache.npc_gameval(sheared)
        if a != NONE16 and "shear" not in cache.npc_ops(a):
            fail(f"shear.tsv: {sheep} has no Shear op")
        t.side["shear"].append((a, b, int(regrow), cache.anim_gameval(anim)))
    for tick, seq, spot, height, _ in tsv(f"{d}/home_teleport.tsv"):
        t.side["home"].append((int(tick), cache.anim_gameval(seq), cache.spot_gameval(spot), int(height)))
    assert all(a[0] < b[0] for a, b in zip(t.side["home"], t.side["home"][1:])) and t.side["home"][-1][0] < consts["HOME_TELEPORT_LAND"]
    for kind, g, a, b, c, e, _ in tsv(f"{d}/essence_mine.tsv"):
        if kind == "teleporter":
            base, view = cache.npc_gameval(g), cache.npc_gameval(a)
            ops = cache.npc_ops(view) if view != NONE16 else []
            if "teleport" not in ops:
                fail(f"essence_mine.tsv: {a} has no Teleport op")
                continue
            if b == "spawn":
                sp = cache.spawns.get(base, [])
                if len(sp) != 1:
                    t.report.append(f"#\tessence teleporter skipped\t{g}\t{len(sp)} world.bin spawns, need one for its exit")
                    continue
                exit_tile = osrs_tile(sp[0][1], sp[0][2], sp[0][3])
            else:
                exit_tile = osrs_tile(int(b), int(c), int(e))
            if not cache.spawns.get(base):
                t.report.append(f"#\tessence teleporter skipped\t{g}\tnot spawned in world.bin")
                continue
            if g == "head_wizard":
                consts["ESS_UNRECORDED_TELEPORTER"] = len(t.side["ess_tele"])
            t.side["ess_tele"].append((base, exit_tile, ops.index("teleport") + 1))
        elif kind == "portal":
            if g not in cache.loc_by_gameval or not cache.placements.get(cache.loc_by_gameval[g]):
                fail(f"essence_mine.tsv: portal {g} not placed in world.bin")
                continue
            t.side["ess_portal"].append(cache.loc_by_gameval[g])
        else:
            consts[f"ESSENCE_SPOT_{g.upper()}"] = cache.spot_gameval(g)
            consts[f"ESSENCE_SPOT_{g.upper()}_HEIGHT"] = int(a)
            consts[f"ESSENCE_SPOT_{g.upper()}_DELAY"] = int(b)


def combat_spells(t: Tables) -> None:
    """Combat spell rows (type 5), appended after every other row so earlier row ids stay put: runes as inputs, the manual cast
    speed as ticks, the first wiki damage value (the max hit while it is the highest unlocked spell of its tier, Project Rebalance
    29 May 2024), the tier (Strike .. Surge, then Bind, Snare and Entangle each a tier of their own), the freeze ticks and the xp of
    a splash (curse_spells.tsv; the Infobox xp for the elemental spells). Curse spells come after the elemental ones."""
    book = t.side["book_map"]
    for page, level, xp, ticks, runes, max_hit, tier, freeze, splash, source, element in sorted(t.side["combat"], key=lambda c: c[7] > 0):
        aux = len(t.side["spell"])
        t.side["spell"].append((0, 5, 0xFF, 0, 0, 0, 0, max_hit, tier, freeze, splash, 0xFF, element))
        t.side["spell_parent"].append(NONE16)
        row = t.add("SPELL", "magic", level, xp, ticks=ticks, inputs=runes, aux=aux, name=page, source=source)
        book[page] = (*book[page][:2], row)


ANCIENT_TABLE = "ocean/osrs/osrs_ancient_magicks.h"


def ancient_spells(t: Tables, wiki: Wiki, res: Resolver, curated: dict[str, list[int]], consts: dict[str, int]) -> None:
    """Ancient Magicks rows, appended after the combat spells: the 16 combat spells (type 5, ancient = their OsrsAncientSpell index in
    osrs_ancient_magicks.h, whose name, level and max hit must equal the Infobox; the cast gives the Infobox xp, a splash too, OpenRune
    SpellAttackManager.giveCastXp), the teleports (spell_dests.tsv: no TeleportLocationLine on their pages) and Edgeville Home
    Teleport (type 6, the Lumbridge Home Teleport stages). Then every spellbook in (level, name) order with its rows."""
    table = re.findall(r'\{"([A-Za-z ]+)", OSRS_ANCIENT_(\w+), OSRS_ANCIENT_\w+, (\d+), (\d+), \d+\}', open(ANCIENT_TABLE).read())
    assert len(table) == 16, table
    book = t.side["book_map"]
    for page, p in sorted(t.side["ancient_pages"], key=lambda e: (e[1].get("type") != "Combat", e[0])):
        ctx, src = f"spell {page}", f"wiki {page} rev {wiki.revid.get(page)} Infobox Spell"
        if p["type"] == "Teleport" and page.endswith("Home Teleport"):
            aux = len(t.side["spell"])
            t.side["spell"].append((BOOKS["Ancient"], 6, 0xFF, 0, 0, len(t.dest), len(curated[page]), 0, 0, 0, 0, 0xFF, 0xFF))
            t.side["spell_parent"].append(NONE16)
            t.dest += curated[page]
            book[page] = (*book[page][:2], t.add("SPELL", "magic", 0, tenths(p["exp"]), ticks=consts["HOME_TELEPORT_LAND"], aux=aux, name=page,
                                                 source=f"{src}; spell_dests.tsv; home_teleport.tsv"))
            continue
        runes = [kv.split("=") for kv in re.fullmatch(r"\{\{RuneReq\|([^}]*)\}\}", p["cost"].strip()).group(1).split("|")]
        inputs = [io(res.obj(f"{k} rune", ctx), int(v)) for k, v in runes]
        ticks = int(re.match(r"\s*(\d+) ticks", p["speed"]).group(1))
        aux = len(t.side["spell"])
        if p["type"] == "Combat":
            k = next(i for i, (name, *_) in enumerate(table) if name == page)
            assert (table[k][1], int(table[k][2]), int(table[k][3])) == (p["element"].upper(), int(p["level"]), int(p["damage"])), (page, table[k])
            t.side["spell"].append((BOOKS["Ancient"], 5, 0xFF, 0, 0, 0, 0, int(p["damage"]), 0xFF, 0, tenths(p["exp"]), k, 0xFF))
            src += f"; {ANCIENT_TABLE} OSRS_ANCIENT_SPELLS[{k}]"
        else:
            assert p["type"].lower() == "teleport", page
            t.side["spell"].append((BOOKS["Ancient"], 0, 0xFF, 0, 0, len(t.dest), len(curated[page]), 0, 0, 0, 0, 0xFF, 0xFF))
            t.dest += curated[page]
            src += "; spell_dests.tsv"
        t.side["spell_parent"].append(NONE16)
        book[page] = (*book[page][:2], t.add("SPELL", "magic", int(p["level"]), tenths(p["exp"]), ticks=ticks, inputs=inputs, aux=aux, name=page,
                                             source=src))


def tele_block(t: Tables, wiki: Wiki, res: Resolver, consts: dict[str, int]) -> None:
    """The Tele Block row, appended after the Ancient Magicks rows so earlier row ids stay put: a standard combat spell on a player with
    no damage and a tier of its own (SKILL_TELE_BLOCK_TIER, after COMBAT_TIERS); a splash gives the Infobox xp. Then every spellbook in
    (level, name) order with its rows."""
    p, book = t.side["tele_block"], t.side["book_map"]
    runes = [kv.split("=") for kv in re.fullmatch(r"\{\{RuneReq\|([^}]*)\}\}", p["cost"].strip()).group(1).split("|")]
    consts["TELE_BLOCK_TIER"] = len(COMBAT_TIERS)
    consts["SURGE_TIER"] = COMBAT_TIERS.index("Surge")
    aux = len(t.side["spell"])
    t.side["spell"].append((BOOKS["Normal"], 5, 0xFF, 0, 0, 0, 0, 0, len(COMBAT_TIERS), 0, tenths(p["exp"]), 0xFF, 0xFF))
    t.side["spell_parent"].append(NONE16)
    book[TELE_BLOCK] = (*book[TELE_BLOCK][:2], t.add("SPELL", "magic", int(p["level"]), tenths(p["exp"]), ticks=int(re.match(r"\s*(\d+) ticks", p["speed"]).group(1)),
                                                   inputs=[io(res.obj(f"{k} rune", f"spell {TELE_BLOCK}"), int(v)) for k, v in runes], aux=aux, name=TELE_BLOCK,
                                                   source=f"wiki {TELE_BLOCK} rev {wiki.revid.get(TELE_BLOCK)} Infobox Spell (no damage: a hit lands the block)"))
    cu = t.side["crumble_undead"]
    cu_runes = [kv.split("=") for kv in re.fullmatch(r"\{\{RuneReq\|([^}]*)\}\}", cu["cost"].strip()).group(1).split("|")]
    cu_tier = len(COMBAT_TIERS) + 1
    consts["CRUMBLE_UNDEAD_TIER"] = cu_tier
    cu_aux = len(t.side["spell"])
    cu_max = int(re.match(r"\s*(\d+)", cu["damage"]).group(1))
    t.side["spell"].append((BOOKS["Normal"], 5, 0xFF, 0, 0, 0, 0, cu_max, cu_tier, 0, tenths(cu["exp"]), 0xFF, 0xFF))
    t.side["spell_parent"].append(NONE16)
    book[CRUMBLE_UNDEAD] = (*book[CRUMBLE_UNDEAD][:2], t.add("SPELL", "magic", int(cu["level"]), tenths(cu["exp"]), ticks=int(re.match(r"\s*(\d+) ticks", cu["speed"]).group(1)),
                                                             inputs=[io(res.obj(f"{k} rune", f"spell {CRUMBLE_UNDEAD}"), int(v)) for k, v in cu_runes], aux=cu_aux, name=CRUMBLE_UNDEAD,
                                                             source=f"wiki {CRUMBLE_UNDEAD} rev {wiki.revid.get(CRUMBLE_UNDEAD)} Infobox Spell"))
    t.side["books"] = [sorted((lv, page, row) for page, (b, lv, row) in book.items() if b == k) for k in range(len(BOOKS))]


def osrs_tile(x: int, y: int, plane: int) -> int:
    return plane << 28 | x << 14 | y


YIELDS = ["LIVES", "FIXED", "LEVEL", "REGROW", "CHECK", "NONE"]
TREE_PATCHES = {"tree", "fruit_tree", "calquat", "celastrus"}
SEED_PATCHES = {"herb", "allotment", "flower", "hops", "bush", "cactus", "belladonna", "mushroom"}
GARDENER_DIRS = ["", "north", "south", "east", "west", "north-east", "north-west", "south-east", "south-west"]


def farm_payment(t: Tables, res: Resolver, page: str, text: str) -> tuple[int, int]:
    """Gardener fee from Farming info payment 'N {{plink|Item|txt=sack of item}}': a sack or basket in txt is the filled
    container (Item(10), Item(5)). (NONE16, 0) when no gardener takes one."""
    m = re.fullmatch(r"(\d+)\s*\{\{plink\|([^|}]*)(?:\|txt=([^}]*))?\}\}s?", text.strip())
    if not m:
        if text.strip().lower() not in ("no", "none") and not text.startswith("N/A"):
            t.report.append(f"#\tfarming payment not parsed\t{page}\t{text}")
        return NONE16, 0
    name, txt = m.group(2)[:1].upper() + m.group(2)[1:], (m.group(3) or "").lower()
    if "(" not in name and "sack" in txt:
        name = f"{name}(10)"
    elif "(" not in name and "basket" in txt:
        name = f"{name}(5)"
    return res.obj(name, f"farming payment {page}"), int(m.group(1))


def farming(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str) -> None:
    patches = {}
    for name, texts, locs, disease, _ in tsv(f"{d}/farming_patches.tsv"):
        ids = cache.with_parents([i for n in locs.split(";") for i in cache.loc_by_name.get(n.lower(), []) if "inspect" in cache.loc_ops(i)])
        assert ids, name
        for text in texts.split("|"):
            patches[text.lower()] = (len(patches), name, ids, 0xFF if disease == "-" else int(disease))
    patch_index = {name: i for i, name in enumerate(dict.fromkeys(v[1] for v in patches.values()))}
    override = {r[0]: int(r[1]) for r in tsv(f"{d}/farming_disease.tsv")}
    yields = {r[0]: (YIELDS.index(r[1]), int(r[2]), int(r[3]), *((int(r[4]), int(r[5])) if len(r) == 7 else (0, 0))) for r in tsv(f"{d}/farming_yield.tsv")}
    dibber, spade = cache.obj_gameval("dibber"), cache.obj_gameval("spade")
    crop_of_page: dict[str, int] = {}
    for page in sorted(wiki.pages):
        for p in wiki.templates(page, "Farming info"):
            patch = patches.get(strip_links(p.get("patch", "")).lower())
            ctx = f"farming {page}"
            stages = re.search(r"(\d+)\s*x\s*(\d+)\s*min", p.get("time", ""))
            xps = [p.get(k, "") for k in ("plantxp", "harvestxp", "checkxp")]
            if patch is None or not stages or not num(p.get("level", "")) or not all(num(x) or x.lower() == "no" for x in xps):
                t.report.append(f"#\tfarming out of scope\t{page}\tpatch '{strip_links(p.get('patch', ''))}' time '{p.get('time')}'")
                continue
            if page not in yields:
                fail(f"{ctx}: no farming_yield.tsv row")
                continue
            model, a, b, save_lo, save_hi = yields[page]
            tree = patch[1] in TREE_PATCHES
            if tree and not p.get("sapling"):
                fail(f"{ctx}: tree patch crop without a sapling")
                continue
            seeds = int(p["seedsper"]) if num(p.get("seedsper", "")) else 1
            plant_obj = res.obj(p["sapling"] if tree else p["seed"], ctx)
            crop = res.obj(p["crop"].split(",")[0], ctx) if p.get("crop") else NONE16
            plant, harvest, check = (tenths(x) if num(x) else 0 for x in xps)
            disease = override.get(page, patch[3])
            if disease == 0xFF and model != YIELDS.index("NONE"):
                fail(f"{ctx}: no disease rate (farming_disease.tsv)")
                continue
            pay_obj, pay_qty = (NONE16, 0) if YIELDS[model] == "NONE" else farm_payment(t, res, page, p.get("payment", "No"))
            produce = a if YIELDS[model] in ("FIXED", "LEVEL", "REGROW") else 0
            lo, hi = {"LIVES": (a, b), "LEVEL": (0, b), "REGROW": (save_lo, save_hi)}.get(YIELDS[model], (0, 0))
            regrow = b if YIELDS[model] == "REGROW" else 0
            aux = len(t.side["crop"])
            crop_of_page[page] = aux
            t.side["crop"].append((patch_index[patch[1]], int(stages.group(1)), int(stages.group(2)), disease, model, seeds, produce, lo, hi,
                                   regrow, crop, pay_obj, pay_qty, plant, harvest, check))
            tools = [[spade]] if tree else [[dibber]] if patch[1] in SEED_PATCHES else []
            t.add("PLANT", "farming", int(p["level"]), plant, ticks=0, target=patch[2], op="", inputs=[io(plant_obj, seeds)], tools=tools,
                  aux=aux, name=page, source=f"wiki {page} rev {wiki.revid.get(page)} Farming info; farming_patches.tsv; farming_yield.tsv")
    t.side["patch_names"] = list(patch_index)
    for flower, crops, _ in tsv(f"{d}/farming_flower_protect.tsv"):
        if flower not in crop_of_page:
            fail(f"farming_flower_protect.tsv: no crop row {flower}")
            continue
        for c in crops.split(";"):
            if c != "*" and c not in crop_of_page:
                fail(f"farming_flower_protect.tsv: no crop row {c}")
                continue
            t.side["flower_guard"].append((crop_of_page[flower], NONE16 if c == "*" else crop_of_page[c]))
    for role, g, _ in tsv(f"{d}/farming_objs.tsv"):
        t.side["farm_obj"].append((role, cache.obj_gameval(g)))
    for role, xp, kept, lives, _ in tsv(f"{d}/farming_compost.tsv"):
        t.side["compost"].append((cache.obj_gameval(f"bucket_{role.lower()}"), int(kept), int(lives), tenths(xp)))
    for npc, (_, name, ops) in sorted(cache.npc.items()):
        for k, o in enumerate(ops):
            m = re.fullmatch(r"pay(?: \(([a-z-]+)\))?", o.lower())
            if m and (m.group(1) or "") in GARDENER_DIRS:
                t.side["gardener"].append((f"{npc}u", k + 1, GARDENER_DIRS.index(m.group(1) or ""), 0))
        if name == "Tool Leprechaun":
            t.side["leprechaun"].append(npc)


HUNT_TRAPS = {"bird snare": ["hunting_ojibway_bird_snare"], "box trap": ["hunting_box_trap"],
              "butterfly net": ["hunting_butterfly_net", "ii_magic_butterfly_net"]}
NET_LINES = {"butterfly net": "hunting_butterfly_net", "magic butterfly net": "ii_magic_butterfly_net",
             "barehanded or butterfly net": "hunting_butterfly_net", "barehanded or magic butterfly net": "ii_magic_butterfly_net"}


def net_catch_obj(cache: Cache, page: str) -> int:
    """The jar a netted creature goes into: '<name> jar' (implings), else the butterfly_jar_* obj named like the creature."""
    name = re.sub(r"\s*\(hunter\)$", "", page.lower())
    jars = cache.obj_by_name.get(f"{name} jar", [])
    if len(jars) == 1:
        return jars[0]
    found = [i for i in cache.obj_by_name.get(name, []) if cache.obj[i][0].startswith("butterfly_jar")]
    if len(found) != 1:
        fail(f"hunter {page}: no single jar obj, found {found or jars}")
        return NONE16
    return found[0]


def hunter(t: Tables, wiki: Wiki, cache: Cache, res: Resolver, d: str) -> None:
    caught = {r[0]: r[1] for r in tsv(f"{d}/hunter_caught.tsv")}
    for page in sorted(wiki.pages):
        for p in wiki.templates(page, "Hunter info"):
            trap = strip_links(p.get("trap", "")).lower()
            key = next((k for k in HUNT_TRAPS if trap.startswith(k)), None)
            ctx = f"hunter {page}"
            charts = wiki.charts(page)
            if key is None or not num(p.get("level", "")) or not num(p.get("xp", "")) or not charts:
                if key:
                    t.report.append(f"#\thunter out of scope\t{page}\tno numeric level/xp or no catch chart")
                continue
            npcs = [i for i in wiki.infobox_ids(page, ("Infobox NPC", "Infobox Monster")) if i in cache.npc]
            if not npcs:
                t.report.append(f"#\thunter out of scope\t{page}\tno cache npc")
                continue
            trap_objs = [cache.obj_gameval(g) for g in HUNT_TRAPS[key]]
            lines = charts[0] if len(charts) == 1 else []
            at_level = [line for line in lines if line[3] == p["level"]]
            low = high = 0
            tiers = []
            if len(lines) == 1 or len(at_level) == 1:
                _, low, high, _ = lines[0] if len(lines) == 1 else at_level[0]
                tools = [trap_objs]
            elif lines and all(label.lower() in NET_LINES for label, *_ in lines):
                tiers = [(lo, hi, t.group([cache.obj_gameval(NET_LINES[label.lower()])]), int(p["level"]), TICKS_UNKNOWN, TIER_BITS["tool"], 0)
                         for label, lo, hi, _ in lines]
                tools = []
                if any(label.lower().startswith("barehanded") for label, *_ in lines):
                    t.report.append(f"#	hunter barehanded	{page}	barehanded catching is not modelled, the net tier of that chart line is")
            else:
                fail(f"{ctx}: no catch chart line for level {p['level']}, lines {[[line[0] for line in c] for c in charts]}")
                continue
            net = key == "butterfly net"
            if net:
                t.report.extend(f"#\thunter npc without Catch\t{page}\tnpc {i}" for i in npcs if "catch" not in cache.npc_ops(i))
                npcs = [i for i in npcs if "catch" in cache.npc_ops(i)]
                if not npcs:
                    fail(f"{ctx}: no npc with a Catch op")
                    continue
            if not net and page not in caught:
                fail(f"{ctx}: no hunter_caught.tsv loc")
                continue
            catch_obj = net_catch_obj(cache, page) if net else NONE16
            caught_loc = 0xFFFFFFFF if net else cache.loc_by_gameval[caught[page]]
            inputs = [io(res.obj(p["container"], ctx))] if p.get("container") else []
            loot_first, loot_count = loot_lines(t, wiki, res, page, "Hunter", ctx)
            aux = len(t.side["hunt"])
            t.side["hunt"].append((trap_objs[0], loot_first, loot_count, catch_obj, f"{caught_loc}u"))
            t.add("TRAP", "hunter", int(p["level"]), tenths(p["xp"]), ticks=TICKS_UNKNOWN, low=low, high=high, tiers=tiers, target=npcs,
                  op="Catch" if net else "", inputs=inputs, tools=tools, aux=aux, name=page,
                  source=f"wiki {page} rev {wiki.revid.get(page)} Hunter info and chart")
    for obj, level, set_loc, fail_loc, _ in tsv(f"{d}/hunter_traps.tsv"):
        t.side["trap"].append((cache.obj_gameval(obj), int(level), f"{cache.loc_by_gameval[set_loc]}u", f"{cache.loc_by_gameval[fail_loc]}u"))


def main() -> None:
    d, cdir, out_dir = sys.argv[1:4]
    wiki, cache = Wiki(d), Cache(cdir)
    res = Resolver(wiki, cache)
    t = Tables(d)
    TERTIARY.update((r[0], r[1]) for r in tsv(f"{d}/loot_tertiary.tsv"))
    consts = {name: int(value) for name, value, _ in _unique_rows(d, "constants.tsv")}
    tool_tiers: dict[str, dict] = defaultdict(dict)
    for cls, label, objs, level, interval, fast_den, _ in tsv(f"{d}/tool_tiers.tsv"):
        tool_tiers[cls][label] = (objs.split(";"), int(level), int(interval), int(fast_den))
    depleted = {}
    for loc, dep, _ in tsv(f"{d}/depleted.tsv"):
        if loc not in cache.loc_by_gameval:
            t.report.append(f"#\tdepleted.tsv loc not in the live cache\t{loc}")
            continue
        if dep not in cache.loc_by_gameval:
            fail(f"depleted.tsv: {loc} -> {dep}: depleted loc not in the cache")
            continue
        depleted[cache.loc_by_gameval[loc]] = cache.loc_by_gameval[dep]
    facilities = load_facilities(d, cache)
    altars = []
    for name, gamevals, percent, keep, _ in tsv(f"{d}/prayer_altars.tsv"):
        for g in gamevals.split(";"):
            altars.append((cache.loc_by_gameval[g], int(percent), int(keep)))
    pray_at = [(cache.loc_by_gameval[g], int(boost), "OSRS_QUEST_NONE" if quest == "-" else f"OSRS_QUEST_{quest}")
               for _, gamevals, boost, quest, _ in tsv(f"{d}/pray_at.tsv") for g in gamevals.split(";")]

    gathering(t, wiki, cache, res, d, tool_tiers, depleted, consts)
    for cls, skill in (("axe", "woodcutting"), ("pickaxe", "mining")):
        for _, _, group, level, *_ in tier_rows(t, cache, tool_tiers, cls, None, 0, 0, cls):
            t.side["gather_tools"].append((group, SKILLS.index(skill), level))
    fishing(t, wiki, cache, res, d, tool_tiers, consts)
    processing(t, wiki, cache, res, d, facilities, consts)
    firemaking(t, wiki, cache, res, consts)
    thieving(t, wiki, cache, res, d, consts)
    agility(t, wiki, cache, d)
    shortcuts(t, wiki, cache, d)
    forage(t, cache, d)
    doors(t, cache, d)
    consts["MARK_OF_GRACE_OBJ"] = cache.obj_gameval("grace")
    runecraft(t, wiki, cache, res, d)
    prayer(t, wiki, cache, res)
    spell_dests = spells(t, wiki, cache, res, d, consts)
    content_gaps(t, cache, d, consts)
    farming(t, wiki, cache, res, d)
    hunter(t, wiki, cache, res, d)
    combat_spells(t)
    ancient_spells(t, wiki, res, spell_dests, consts)
    tele_block(t, wiki, res, consts)
    tanning(t, res, d)
    grinding(t, wiki, cache, res, d, consts)
    ectofuntus(t, wiki, cache, res, facilities, consts)
    gates = recipe_gates(t, cache, d)
    nodes, spots = placements(t, cache)
    npc_ops = npc_op_rows(t, cache)
    ruins = rc_ruins(t, cache, res, d)
    for kind, key in t.exclusions:
        if (kind, key) not in t.used_exclusions:
            fail(f"exclude.tsv {kind} {key}: no row reaches it any more")

    if errors:
        print(f"gen_skill_data: {len(errors)} unresolved", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        sys.exit(1)
    emit(t, cache, facilities, depleted, altars, pray_at, gates, consts, nodes, spots, npc_ops, ruins, d, out_dir)


def recipe_gates(t: Tables, cache: Cache, d: str) -> list[tuple]:
    """(row, kind, unlock) for every row whose first output recipe_gates.tsv names; fails on a name no row makes."""
    out = []
    for obj, gate, _ in tsv(f"{d}/recipe_gates.tsv"):
        o = cache.obj_gameval(obj)
        rows = [i for i, r in enumerate(t.rows) if r["out_count"] and t.io[r["io_first"] + r["in_count"]][0] == o]
        if not rows:
            fail(f"recipe_gates.tsv {obj}: no row makes it")
        kind, _, unlock = gate.partition(" ")
        out += [(i, f"SKILL_GATE_{kind.upper()}", f"OSRS_QUEST_UNLOCK_{unlock}" if unlock else 0) for i in rows]
    return out


def rc_ruins(t: Tables, cache: Cache, res: Resolver, d: str) -> list[tuple]:
    """Ruins and exit portals by gameval (plus the multiloc parents world.bin places). Fails unless some ruins and some
    portal are placed, a runecraft altar is placed within 64 of the enter tile on its plane and a ruins placement within
    16 of the exit tile. Rows: (ruins loc, portal loc, talisman, enter, exit), one per placed ruins and per placed portal."""
    def placed(names: str) -> list[int]:
        ids = []
        for g in names.split(";"):
            if g not in cache.loc_by_gameval:
                fail(f"rc_ruins.tsv: loc gameval {g} not in the cache")
                continue
            ids.append(cache.loc_by_gameval[g])
        return [i for i in cache.with_parents(ids) if cache.placements.get(i)]

    def near(locs: list[int], x: int, y: int, plane: int, dmax: int) -> bool:
        return any(pl == plane and max(abs(px - x), abs(py - y)) <= dmax for i in locs for _, px, py, pl in cache.placements[i])
    altar_locs = [i for r in t.rows if KINDS[r["kind"]] == "RUNECRAFT" for i in t.targets[r["target"]] if cache.placements.get(i)]
    rows = []
    for rune, talisman, ruins_g, portal_g, ex, ey, ep, ox, oy, op_, _ in tsv(f"{d}/rc_ruins.tsv"):
        ex, ey, ep, ox, oy, op_ = (int(v) for v in (ex, ey, ep, ox, oy, op_))
        ruins, portals = placed(ruins_g), placed(portal_g)
        if not ruins or not portals or not near(altar_locs, ex, ey, ep, 64) or not near(ruins, ox, oy, op_, 16):
            fail(f"rc_ruins.tsv {rune}: placed ruins {ruins} portals {portals}, altar near enter {near(altar_locs, ex, ey, ep, 64)}, "
                 f"ruins near exit {bool(ruins) and near(ruins, ox, oy, op_, 16)}")
            continue
        tal = cache.obj_gameval(talisman)
        rows += [(r, portals[0], tal, osrs_tile(ex, ey, ep), osrs_tile(ox, oy, op_)) for r in ruins]
        rows += [(ruins[0], p, tal, osrs_tile(ex, ey, ep), osrs_tile(ox, oy, op_)) for p in portals[1:]]
    return rows


def placements(t: Tables, cache: Cache) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    nodes, spots = [], []
    for r, row in enumerate(t.rows):
        if row["target"] == NONE16:
            continue
        kind = KINDS[row["kind"]]
        npc = kind in ("GATHER_NPC", "PICKPOCKET", "TRAP")
        found = [(p, r) for i in t.targets[row["target"]] for p, *_ in (cache.spawns if npc else cache.placements).get(i, [])]
        (spots if npc else nodes).extend(found)
        t.row_report[r] += f"\t{len(found)} {'spawns' if npc else 'placements'}"
        if not found and kind in ("GATHER_LOC", "GATHER_NPC"):
            fail(f"row {r} {t.row_report[r].split(chr(9))[3]}: no world.bin {'spawn' if npc else 'placement'} for its {'npcs' if npc else 'locs'}")
    return sorted(nodes), sorted(spots)


def npc_op_rows(t: Tables, cache: Cache) -> dict[tuple[int, int], tuple[int, int]]:
    """(npc id, op slot 1..5) -> (first row, row count) of every GATHER_NPC or TAN cascade (rows of one target and op) and every
    PICKPOCKET row (count 1). A pickpocket npc op claimed by two rows (versioned wiki pages sharing npc ids) maps to
    neither: the npc is reported and stays unpickable."""
    out: dict[tuple[int, int], tuple[int, int]] = {}
    ambiguous: set[tuple[int, int]] = set()
    i = 0
    while i < len(t.rows):
        row = t.rows[i]
        if KINDS[row["kind"]] not in ("GATHER_NPC", "TAN", "PICKPOCKET") and not (KINDS[row["kind"]] == "TRAP" and row["op"]):
            i += 1
            continue
        j = i + 1
        while KINDS[row["kind"]] in ("GATHER_NPC", "TAN") and j < len(t.rows) and t.rows[j]["kind"] == row["kind"] and t.rows[j]["target"] == row["target"] and t.rows[j]["op"] == row["op"]:
            j += 1
        name = t.ops[row["op"]].lower()
        for npc in t.targets[row["target"]]:
            ops = cache.npc_ops(npc)
            if name not in ops:
                fail(f"row {i}: npc {npc} has no op {name}")
                continue
            key = (npc, ops.index(name) + 1)
            if out.get(key, (i, j - i)) != (i, j - i):
                if KINDS[row["kind"]] == "PICKPOCKET" and KINDS[t.rows[out[key][0]]["kind"]] == "PICKPOCKET":
                    t.report.append(f"#\tpickpocket ambiguous\tnpc {npc}\trows {out[key][0]} and {i} claim op {key[1]}")
                    ambiguous.add(key)
                else:
                    fail(f"npc {npc} op {key[1]} maps to rows {out[key]} and {(i, j - i)}")
            out[key] = (i, j - i)
        i = j
    return {k: v for k, v in out.items() if k not in ambiguous}


def emit_array(f, ctype: str, name: str, values: list, per_line: int = 16) -> None:
    f.write(f"static const {ctype} {name}[{max(len(values), 1)}] = {{")
    for i, v in enumerate(values or [0]):
        f.write(("\n    " if i % per_line == 0 else "") + f"{v},")
    f.write("\n};\n\n")


def emit_structs(f, ctype: str, name: str, rows: list[tuple]) -> None:
    f.write(f"static const {ctype} {name}[{max(len(rows), 1)}] = {{\n")
    for r in rows or [None]:
        f.write("    {0},\n" if r is None else "    {" + ",".join(str(v) for v in r) + "},\n")
    f.write("};\n\n")


def emit(t: Tables, cache: Cache, facilities: dict, depleted: dict[int, int], altars: list, pray_at: list, gates: list, consts: dict[str, int],
         nodes: list[tuple[int, int]], spots: list[tuple[int, int]], npc_ops: dict[tuple[int, int], tuple[int, int]], ruins: list[tuple],
         d: str, out_dir: str) -> None:
    for n, cap in ((len(t.rows), NONE16), (len(t.io), NONE16), (len(t.tiers), NONE16), (len(t.reqs), NONE16),
                   (len(t.targets), NONE16), (len(t.groups), NONE16), (len(t.loot), NONE16)):
        assert n < cap, n
    with open(f"{out_dir}/skill_tables_generated.h", "w") as f:
        f.write("/* Generated by ocean/osrs/tools/gen_skill_data.py. Do not edit. Types and contract in ocean/osrs/world/world_skill_rows.h. */\n"
                "#ifndef OSRS_SKILL_TABLES_GENERATED_H\n#define OSRS_SKILL_TABLES_GENERATED_H\n\n#include \"ocean/osrs/world/world_skill_rows.h\"\n"
                "#include \"ocean/osrs/world/gen/quests/osrs_quest_content_generated.h\"\n\n")
        f.write(f"#define SKILL_ROW_COUNT {len(t.rows)}\n#define SKILL_CACHE_HASH 0x{cache.cache_hash}ULL\n\n")
        for name, (bit, _, _) in facilities.items():
            f.write(f"#define SKILL_FACILITY_{name.upper()} 0x{bit:x}u\n")
        for name, value in consts.items():
            f.write(f"#define SKILL_{name} {value}\n")
        f.write("\n")
        emit_structs(f, "SkillRow", "SKILL_ROWS", [
            (r["kind"], r["skill"], r["level"], r["ticks"], r["first_ticks"], r["tier_count"], r["tier_first"], r["low"], r["high"],
             f"{r['xp']}u", r["target"], r["io_first"], r["in_count"], r["out_count"], r["req_count"], r["op"], r["req_first"],
             r["aux"], r["fail_obj"], r["facility"], r["single"], r["flags"]) for r in t.rows])
        emit_structs(f, "SkillIo", "SKILL_IO", [(o, fl, f"{a}u", f"{b}u") for o, fl, a, b in t.io])
        emit_structs(f, "SkillTier", "SKILL_TIERS", [(lo, hi, g, lv, iv, cond, fd) for lo, hi, g, lv, iv, cond, fd in t.tiers])
        emit_structs(f, "SkillGatherTool", "SKILL_GATHER_TOOLS", t.side["gather_tools"])
        offs, objs = [0], []
        for g in t.groups:
            objs += list(g)
            offs.append(len(objs))
        emit_array(f, "uint16_t", "SKILL_GROUP_OFF", offs)
        emit_array(f, "uint16_t", "SKILL_GROUP_OBJS", objs)
        emit_array(f, "uint16_t", "SKILL_REQS", t.reqs)
        offs, ids = [0], []
        for tg in t.targets:
            ids += list(tg)
            offs.append(len(ids))
        emit_array(f, "uint32_t", "SKILL_TARGET_OFF", [f"{v}u" for v in offs])
        emit_array(f, "uint32_t", "SKILL_TARGET_IDS", [f"{v}u" for v in ids])
        f.write("static const char* const SKILL_OP_NAMES[%d] = {%s};\n\n" % (len(t.ops), ", ".join(json.dumps(o) for o in t.ops)))
        emit_structs(f, "SkillGather", "SKILL_GATHER", [(dp, a, b, gem, ds, lo, hi, alt, f"{clue}u") for dp, a, b, gem, ds, lo, hi, alt, clue in t.side["gather"]])
        emit_structs(f, "SkillLoot", "SKILL_LOOT", [(o, fl, f"{a}u", f"{b}u", f"{n}u", f"{dn}u") for o, fl, a, b, n, dn in t.loot])
        emit_structs(f, "SkillPouch", "SKILL_POUCHES", t.side["pouches"])
        emit_structs(f, "SkillThieve", "SKILL_THIEVE", t.side["thieve"])
        emit_structs(f, "SkillObstacle", "SKILL_OBSTACLE", t.side["obstacle"])
        emit_structs(f, "SkillCourse", "SKILL_COURSES", [(f"{b}u", f"{s}u", *rest) for b, s, *rest in t.side["course"]])
        f.write(f"#define SKILL_SHORTCUT_COUNT {len(t.side['shortcut'])}\n")
        emit_structs(f, "SkillShortcut", "SKILL_SHORTCUT", t.side["shortcut"])
        emit_structs(f, "SkillForage", "SKILL_FORAGE", [(f"{r[0]}u", *r[1:]) for r in sorted(t.side["forage"])])
        emit_structs(f, "SkillDoor", "SKILL_DOORS", [(f"{r[0]}u", f"{r[1]}u", r[2], r[3], int(r[4]), 0) for r in t.side["door"]])
        emit_structs(f, "SkillRunecraft", "SKILL_RUNECRAFT", t.side["rc"])
        emit_array(f, "uint8_t", "SKILL_RC_MULT", t.side["rc_mult"])
        emit_structs(f, "SkillSpell", "SKILL_SPELL", [(b, ty, s2, l2, f"{x2}u", df, dc, mh, tr, fz, an, el, f"{sp}u") for b, ty, s2, l2, x2, df, dc, mh, tr, fz, sp, an, el in t.side["spell"]])
        f.write("/* parent spell row of a recipe spell row (the item spell cast on its first input), SKILL_NONE16 otherwise; index SkillRow.aux */\n")
        emit_array(f, "uint16_t", "SKILL_SPELL_PARENT", t.side["spell_parent"])
        slots = max(len(b) for b in t.side["books"])
        f.write("/* Each spellbook (SkillSpell.book: standard, Ancient, Lunar, Arceuus) as the wiki Infobox Spells of that book in (level, name)\n"
                " * order: the row casting it, SKILL_NONE16 when out of scope or past the book's count.\n"
                + "".join(f" * {name}: " + ", ".join(p for _, p, _ in b) + "\n" for name, b in zip(BOOKS, t.side["books"]))
                + f" */\n#define SKILL_BOOK_KINDS {len(BOOKS)}\n#define SKILL_BOOK_SLOTS {slots}\n")
        emit_array(f, "uint8_t", "SKILL_BOOK_COUNTS", [len(b) for b in t.side["books"]])
        f.write(f"static const uint16_t SKILL_BOOKS[SKILL_BOOK_KINDS][SKILL_BOOK_SLOTS] = {{\n"
                + "".join("    {" + ", ".join(str(r) for r in [r for _, _, r in b] + [NONE16] * (slots - len(b))) + "},\n" for b in t.side["books"])
                + "};\n\n")
        emit_array(f, "uint32_t", "SKILL_DEST", [f"{v}u" for v in t.dest])
        emit_structs(f, "SkillCrop", "SKILL_CROP", [(pa, st, cy, di, y, se, pr, lo, hi, rg, cr, po, pq, 0, f"{pl}u", f"{hv}u", f"{ch}u")
                                                    for pa, st, cy, di, y, se, pr, lo, hi, rg, cr, po, pq, pl, hv, ch in t.side["crop"]])
        f.write("static const char* const SKILL_PATCH_NAMES[%d] = {%s};\n\n" % (len(t.side["patch_names"]), ", ".join(json.dumps(n) for n in t.side["patch_names"])))
        for i, n in enumerate(t.side["patch_names"]):
            f.write(f"#define SKILL_PATCH_{n.upper()} {i}\n")
        for role, obj in t.side["farm_obj"]:
            f.write(f"#define SKILL_FARM_{role} {obj}\n")
        f.write("\n")
        emit_structs(f, "SkillFlowerGuard", "SKILL_FLOWER_GUARDS", t.side["flower_guard"])
        emit_structs(f, "SkillCompost", "SKILL_COMPOSTS", [(o, k, lv, f"{x}u") for o, k, lv, x in t.side["compost"]])
        emit_structs(f, "SkillGardener", "SKILL_GARDENERS", t.side["gardener"])
        emit_array(f, "uint32_t", "SKILL_LEPRECHAUNS", [f"{v}u" for v in t.side["leprechaun"]])
        emit_structs(f, "SkillHunt", "SKILL_HUNT", t.side["hunt"])
        emit_structs(f, "SkillTrap", "SKILL_TRAPS", [(o, lv, 0, s_, fl) for o, lv, s_, fl in t.side["trap"]])
        emit_structs(f, "SkillFire", "SKILL_FIRE", [(f"{a}u", b, c, d_, e) for a, b, c, d_, e in t.side["fire"]])
        emit_structs(f, "SkillAltar", "SKILL_ALTARS", [(f"{a}u", b, c) for a, b, c in altars])
        emit_structs(f, "SkillPrayAt", "SKILL_PRAY_AT", [(f"{a}u", b, q) for a, b, q in pray_at])
        f.write(f"#define SKILL_ROW_GATE_COUNT {len(gates)}\n")
        emit_structs(f, "SkillRowGate", "SKILL_ROW_GATES", gates)
        f.write("/* objs alchemy refuses: cache param 295 (OR AlchemyScript.kt isAlchable: params.no_alchemy == 0) + OSRS non-alchable overrides */\n")
        emit_array(f, "uint16_t", "SKILL_NO_ALCH_OBJS", sorted(set(cache.no_alchemy) | {9626}))
        emit_structs(f, "SkillRuins", "SKILL_RUINS", [(f"{a}u", f"{b}u", c, 0, f"{e}u", f"{x}u") for a, b, c, e, x in ruins])
        gems = [(NONE16 if g == "-" else cache.obj_gameval(g), int(w)) for g, w, _ in tsv(f"{d}/gem_table.tsv")]
        assert sum(w for _, w in gems) == 128 and not errors
        emit_structs(f, "SkillWeighted", "SKILL_GEM_TABLE", gems)
        nests = [(cache.obj_gameval(g), int(w)) for g, w, _ in tsv(f"{d}/bird_nests.tsv")]
        assert sum(w for _, w in nests) == 100 and not errors
        emit_structs(f, "SkillWeighted", "SKILL_NEST_TABLE", nests)
        emit_array(f, "uint16_t", "SKILL_NEST_EXCLUDED_LOGS", sorted(cache.obj_gameval(g) for g, _ in tsv(f"{d}/nest_excluded_logs.tsv")))
        staves = []
        for g, runes, _ in tsv(f"{d}/rune_staves.tsv"):
            r = [cache.obj_gameval(x) for x in runes.split(";")]
            assert 1 <= len(r) <= 2, g
            staves.append((cache.obj_gameval(g), r[0], r[1] if len(r) > 1 else NONE16))
        assert not errors
        emit_structs(f, "SkillStaff", "SKILL_RUNE_STAVES", sorted(staves))
        area_bits = {"mining_guild": 1, "no_fire": 2, "perfect_gold": 4}
        areas_out, verts = [], []
        for _, flags, planes, poly, _ in tsv(f"{d}/skill_areas.tsv"):
            pts = [tuple(int(v) for v in xy.split(",")) for xy in poly.split(";")]
            xs, ys = [x for x, _ in pts], [y for _, y in pts]
            areas_out.append((sum(area_bits[fl] for fl in flags.split(";")), 0xF if planes == "all" else 1 << int(planes), len(verts), len(pts),
                              min(xs), min(ys), max(xs), max(ys)))
            verts += pts
        emit_structs(f, "SkillArea", "SKILL_AREAS", areas_out)
        emit_structs(f, "SkillVertex", "SKILL_AREA_VERTS", verts)
        areas: dict[str, list[int]] = defaultdict(list)
        for area, x, y, plane, _ in tsv(f"{d}/fishing_spot_tiles.tsv"):
            areas[area].append(osrs_tile(int(x), int(y), int(plane)))
        offs, tiles = [0], []
        for area in areas.values():
            tiles += area
            offs.append(len(tiles))
        emit_array(f, "uint16_t", "SKILL_SPOT_AREA_OFF", offs)
        emit_array(f, "uint32_t", "SKILL_SPOT_TILES", [f"{v}u" for v in tiles])
        emit_structs(f, "SkillNpcOp", "SKILL_NPC_OPS", [(f"{n}u", r, c, s_) for (n, s_), (r, c) in sorted(npc_ops.items())])
        emit_structs(f, "SkillShear", "SKILL_SHEAR", [(f"{a}u", f"{b}u", r, an) for a, b, r, an in t.side["shear"]])
        emit_structs(f, "SkillHomeStage", "SKILL_HOME_STAGES", [(tk, 0, sq, sp, h) for tk, sq, sp, h in t.side["home"]])
        emit_structs(f, "SkillTeleporter", "SKILL_ESS_TELEPORTERS", [(f"{n}u", f"{x}u", f"{op}u") for n, x, op in t.side["ess_tele"]])
        emit_array(f, "uint32_t", "SKILL_ESS_PORTALS", [f"{v}u" for v in t.side["ess_portal"]])
        emit_structs(f, "SkillDepleted", "SKILL_DEPLETED", [(f"{a}u", f"{b}u") for a, b in sorted(depleted.items())])
        fac = sorted({(loc, sum(b for _, (b, _, locs) in facilities.items() if loc in locs)) for _, (_, _, locs) in facilities.items() for loc in locs})
        emit_structs(f, "SkillFacilityLoc", "SKILL_FACILITY_LOCS", [(f"{a}u", b, 0) for a, b in fac])
        f.write("#endif\n")
    with open(f"{out_dir}/skill_nodes_generated.h", "w") as f:
        f.write("/* Generated by ocean/osrs/tools/gen_skill_data.py. Do not edit. world.bin placements and npc spawns of skill row targets. */\n"
                "#ifndef OSRS_SKILL_NODES_GENERATED_H\n#define OSRS_SKILL_NODES_GENERATED_H\n\n#include \"ocean/osrs/world/world_skill_rows.h\"\n\n")
        f.write(f"#define SKILL_WORLD_CONTENT_HASH 0x{cache.world_hash}ULL\n#define SKILL_NODE_COUNT {len(nodes)}\n#define SKILL_SPOT_COUNT {len(spots)}\n\n")
        emit_structs(f, "SkillNode", "SKILL_NODES", [(f"{p}u", r, 0) for p, r in nodes])
        emit_structs(f, "SkillNode", "SKILL_SPOTS", [(f"{p}u", r, 0) for p, r in spots])
        f.write("#endif\n")
    with open(f"{out_dir}/skill_rows.tsv", "w") as f:
        f.write("# row\tkind\tskill\tname\tlevel\txp\tticks\tlow/high\ttiers\tsource\tworld targets  (generated by gen_skill_data.py)\n")
        f.write("\n".join(t.row_report) + "\n")
        f.write("# out of scope, excluded or skipped, with the reason\n")
        f.write("\n".join(t.report) + "\n")
    print(f"gen_skill_data: {len(t.rows)} rows, {len(t.io)} io, {len(t.tiers)} tiers, {len(t.groups)} tool groups, {len(t.targets)} targets, "
          f"{len(nodes)} nodes, {len(spots)} spots")


if __name__ == "__main__":
    main()
