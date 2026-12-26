# /// script
# requires-python = ">=3.10"
# ///
"""Generates ocean/osrs/world/gen/combat_data_generated.h: consumable rows by obj, weapon categories by obj and ranged objs.

Inputs (ocean/osrs/tools/combat_data/):
  FoodData.kt, PotionData.kt, PotionEffectData.kt: OpenRune-Server or-cache tables/consumables, commit db69cb0.
  weapon_categories.tsv: rsmod-data obj-enricher.toml (rev ~233) weapon_category per obj gameval, extracted with
    awk -F" = " '/^\\[\\[config\\]\\]/{o=""} /^obj = /{gsub("\\x27","",$2); o=$2} /^weapon_category = /{gsub("\\x27","",$2); print o"\\t"$2}'
  ranged_objs.tsv: written by extract-ranged (below).
Wiki values override OpenRune where the wiki states them (WIKI_FOOD_HEAL, WIKI_RANDOM_FOOD). OpenRune heal -1 rows must be
named in ANGLERFISH_FOOD or WIKI_RANDOM_FOOD.
Joined by gameval name through ocean/osrs/osrs_obj_names_generated.h. The consume op of a stage is the first iop whose verb is
Eat or Drink (ocean/osrs/world/gen/world_env_tables_generated.h); a stage without one is a container left behind.

extract-ranged OPENRUNE_DIR OSRS_DUMPS_DIR
  writes combat_data/ranged_objs.tsv. OPENRUNE_DIR: OpenRune-Server (rev 241): .data/raw-cache/server/items.toml params proj_type,
  proj_travel, proj_launch, attack_range, required_ammo, bone_weapon, ammo_recovery_rate, metallic_interference;
  .data/raw-cache/server/projectiles.toml; .data/gamevals/category.rscm. OSRS_DUMPS_DIR: osrs-dumps (rev 241) config/dump.obj (cache
  category, param 23 levelrequire, param 13 attack range, wearpos) and config/dump.spot (spotanim ids).
  Weapons: objs with a proj_type of cache category bow, crossbow, throwing_weapon, ballista or chinchompa (or a bow ranged_ammo.tsv names: the
  crystal bows, cache category chargebow), except the ones OpenRune fires through
  a weapon handler or that fire charges (EXCLUDED_WEAPONS, blowpipes) and thrown weapons without a proj_travel (OpenRune refuses
  to fire them); their needs column is the ammo category ranged_ammo.tsv names (0: the bow fires its own arrow). Ammo: quiver objs
  with a proj_travel or a ranged_extra.tsv row; needs: arrows for dragon arrows. ranged_extra.tsv sets the launch and travel spotanims
  (dump.spot names) of the objs it names over OpenRune's. Capes with an
  ammo_recovery_rate and bodies with metallic_interference (Ava's devices). Also writes combat_data/ranged_statreq.tsv: ranged weapons
  whose Ranged wield requirement exists only as the OpenRune server param statreq1 (oak to yew bows: the cache has no 434/436 pair),
  read by gen_osrs_obj_table.

Run: python3 ocean/osrs/tools/gen_world_combat_data.py [extract-ranged OPENRUNE_DIR OSRS_DUMPS_DIR] (from the repo root).
"""

import re
import sys

ROOT = "ocean/osrs"
SRC = f"{ROOT}/tools/combat_data"
OUT = f"{ROOT}/world/gen/combat_data_generated.h"

SKILLS = ["attack", "defence", "strength", "hitpoints", "ranged", "prayer", "magic", "cooking", "woodcutting", "fletching",
          "fishing", "firemaking", "crafting", "smithing", "mining", "herblore", "agility", "thieving", "slayer", "farming",
          "runecraft", "hunter", "construction", "sailing"]
VERB_EAT, VERB_DRINK = 3, 4
# Partisan (Keris partisans) shares Pickaxe's exact 4-slot stance/type table (Accurate/Stab, Aggressive/Stab,
# Aggressive/Crush, Defensive/Stab), keeping all emitted ids within WORLD_WEAPON_CATEGORIES (29).
CATEGORIES = {"Unarmed": 0, "Axe": 1, "Blunt": 2, "Bow": 3, "Claw": 4, "Crossbow": 5, "Salamander": 6, "Chinchompas": 7, "Gun": 8,
              "SlashSword": 9, "TwoHandedSword": 10, "Pickaxe": 11, "Partisan": 11, "Polearm": 12, "Polestaff": 13, "Scythe": 14,
              "Spear": 15, "Spiked": 16, "StabSword": 17, "Staff": 18, "Thrown": 19, "Whip": 20, "BladedStaff": 21, "Banner": 22,
              "GodSword": 23, "PoweredStaff": 24, "Bludgeon": 27, "Bulwark": 28}
# Combat weapons missing from rsmod rev ~233 weapon_categories.tsv, sourced from .refs/osrs-dps-calc/cdn/json/equipment.json.
EXTRA_WEAPON_CATEGORIES = {
    "white_sword": "StabSword",
    "keris_partisan": "Partisan",
    "keris_partisan_breach": "Partisan",
    "keris_partisan_corruption": "Partisan",
    "keris_partisan_sun": "Partisan",
    "venator_bow_ornament_uncharged": "Bow",
    "barrows_ahrim_weapon_ornament": "Staff",
    "barrows_ahrim_weapon_ornament_100": "Staff",
    "barrows_ahrim_weapon_ornament_75": "Staff",
    "barrows_ahrim_weapon_ornament_50": "Staff",
    "barrows_ahrim_weapon_ornament_25": "Staff",
    "twinflame_staff": "Staff",
    "soulflame_horn": "Spiked",
    "keris_partisan_amascut": "Partisan",
    "arkan_blade": "SlashSword",
    "earthbound_tecpatl": "StabSword",
    "redwood_hiking_staff": "Blunt",
    "eye_of_ayak": "PoweredStaff",
    "eye_of_ayak_uncharged": "PoweredStaff",
    "belles_folly": "StabSword",
    "camphor_blowpipe": "Thrown",
    "camphor_blowpipe_empty": "Thrown",
    "ironwood_blowpipe": "Thrown",
    "ironwood_blowpipe_empty": "Thrown",
    "rosewood_blowpipe": "Thrown",
    "rosewood_blowpipe_empty": "Thrown",
    "bow_of_faerdhinen_infinite_deadman": "Bow",
    "toxic_sotd_deadman": "BladedStaff",
    "toxic_sotd_charged_deadman": "BladedStaff",
    "infernal_tecpatl": "StabSword",
    "natures_recurve": "Bow",
    "fang_of_the_hound": "StabSword",
    "kings_barrage": "Crossbow",
    "shadowflame_quadrant": "Staff",
    "lithic_sceptre_charged": "PoweredStaff",
    "lithic_sceptre_uncharged": "PoweredStaff",
    "toxic_tots_charged_orn": "PoweredStaff",
    "toxic_tots_uncharged_orn": "PoweredStaff",
    "toxic_tots_i_charged_orn": "PoweredStaff",
    "toxic_tots_i_uncharged_orn": "PoweredStaff",
    "tots_charged_orn": "PoweredStaff",
    "tots_orn": "PoweredStaff",
    "tots_i_charged_orn": "PoweredStaff",
    "tots_i_uncharged_orn": "PoweredStaff",
    "iban_staff_orn": "Staff",
    "iban_staff_upgraded_orn": "Staff",
    "broken_iban_staff_orn": "Staff",
    "soulreaper_axe_orn": "Axe",
}
# Extra ranged rows missing from OpenRune extract-ranged (Craw's/Webweaver, Venator bow charged, Tonalztics, Atlatl dart,
# Dizana's quiver, Topaz bolts (e), Gauntlet/LMS/BH variants) merged directly into OSRS_RANGED_OBJS.
# Tuple: (obj, name, kind, category, needs, level, bone, range, recovery)
EXTRA_RANGED_OBJS = [
    (9239, "xbows_crossbow_bolts_steel_tipped_redtopaz_enchanted", "AMMO", 63, 0, 31, 0, 0, 0),
    (21207, "br_dragon_thrownaxe", "THROWN", 24, 0, 61, 0, 4, 0),
    (21938, "dragon_bolts_enchanted_topaz", "AMMO", 63, 0, 64, 0, 0, 0),
    (22550, "wild_cave_bow_charged", "BOW", 64, 0, 60, 0, 10, 0),
    (23609, "br_anma_50_reward", "CAPE", 0, 0, 0, 0, 0, 72),
    (23855, "gauntlet_ranged_t1_hm", "BOW", 64, 0, 1, 0, 10, 0),
    (23856, "gauntlet_ranged_t2_hm", "BOW", 64, 0, 1, 0, 10, 0),
    (23857, "gauntlet_ranged_t3_hm", "BOW", 64, 0, 1, 0, 10, 0),
    (23901, "gauntlet_ranged_t1", "BOW", 64, 0, 1, 0, 10, 0),
    (23902, "gauntlet_ranged_t2", "BOW", 64, 0, 1, 0, 10, 0),
    (23903, "gauntlet_ranged_t3", "BOW", 64, 0, 1, 0, 10, 0),
    (24222, "avas_assembler_trouver", "CAPE", 0, 0, 0, 0, 0, 80),
    (25916, "dragonhunter_xbow_vorkath", "CROSSBOW", 37, 63, 70, 0, 7, 0),
    (25918, "dragonhunter_xbow_kbd", "CROSSBOW", 37, 63, 70, 0, 7, 0),
    (27157, "br_dragon_knife", "THROWN", 24, 0, 60, 0, 4, 0),
    (27610, "venator_bow", "BOW", 64, 62, 80, 0, 6, 0),
    (27655, "wild_cave_webweaver_charged", "BOW", 64, 0, 70, 0, 10, 0),
    (27853, "bh_darkbow_imbue", "BOW", 64, 62, 60, 0, 10, 0),
    (27912, "morrigans_thrownaxe_bh", "THROWN", 24, 0, 78, 0, 4, 0),
    (27916, "morrigans_javelin_bh", "THROWN", 24, 0, 78, 0, 5, 0),
    (28053, "bh_xbows_crossbow_dragon_corrupted", "CROSSBOW", 37, 63, 64, 0, 7, 0),
    (28902, "skillcape_max_dizanas", "CAPE", 0, 0, 0, 0, 0, 80),
    (28906, "skillcape_max_dizanas_trouver", "CAPE", 0, 0, 0, 0, 0, 80),
    (28919, "tonalztics_of_ralos_uncharged", "THROWN", 24, 0, 75, 0, 7, 0),
    (28922, "tonalztics_of_ralos_charged", "THROWN", 24, 0, 75, 0, 7, 0),
    (28951, "dizanas_quiver_charged", "CAPE", 0, 0, 0, 0, 0, 80),
    (28953, "dizanas_quiver_charged_trouver", "CAPE", 0, 0, 0, 0, 0, 80),
    (28955, "dizanas_quiver_infinite", "CAPE", 0, 0, 0, 0, 0, 80),
    (28957, "dizanas_quiver_infinite_trouver", "CAPE", 0, 0, 0, 0, 0, 80),
    (28991, "atlatl_dart", "AMMO", 1915, 0, 0, 0, 0, 0),
    (29599, "deadman_blighted_dark_bow", "BOW", 64, 62, 60, 0, 10, 0),
    (29611, "deadman_darkbow", "BOW", 64, 62, 60, 0, 10, 0),
    (29851, "br_eclipse_atlatl", "BOW", 64, 1915, 0, 0, 5, 0),
    (29852, "br_atlatl_dart", "AMMO", 1915, 0, 0, 0, 0, 0),
    (33460, "br_xbows_crossbow_dragon", "CROSSBOW", 37, 63, 64, 0, 7, 0),
]
WIKI_FOOD_HEAL = {
    "PLAIN_PIZZA": (7, "wiki Plain pizza: 2 bites each healing for 7"),
    "MEAT_PIZZA": (8, "wiki Meat pizza: 2 bites each healing for 8"),
    "ANCHOVY_PIZZA": (9, "wiki Anchovy pizza: 2 bites each healing for 9"),
}
WIKI_RANDOM_FOOD = {"PURPLE_SWEETS": (3, 10, "wiki Purple sweets: restoring 1-3 Hitpoints and 10% run energy")}
ANGLERFISH_FOOD = {"ANGLERFISH", "BLIGHTED_ANGLERFISH"}
# Food side effects the wiki states (OpenRune keeps them in named handlers outside the tables): every bite applies them.
WIKI_FOOD_EFFECTS = {
    "SUMMER_PIE": ([("BOOST", "agility", 5), ("RUN_ENERGY", "", 10)], "wiki Energy (Tradeable items: summer pie 10%, also boosts Agility by 5)"),
    "JUG_OF_WINE": ([("DRAIN", "attack", 2)], "wiki Jug of wine: heals 11 and lowers Attack by 2"),
    "YELLOWFIN": ([("RUN_ENERGY", "", 20)], "wiki Energy (Tradeable items: yellowfin 20%)"),
    "STRANGE_FRUIT": ([("RUN_ENERGY", "", 30)], "wiki Energy (Tradeable items: strange fruit 30%)"),
    "MINT_CAKE": ([("RUN_ENERGY", "", 50)], "wiki Energy (Tradeable items: mint cake 50%)"),
    "PAPAYA_FRUIT": ([("RUN_ENERGY", "", 5)], "wiki Energy (Tradeable items: papaya fruit 5%)"),
}
RANGED_KINDS = ("BOW", "CROSSBOW", "THROWN", "BALLISTA", "CHINCHOMPA", "AMMO", "CAPE", "METAL")
WEAPON_CATEGORY_KIND = {"bow": "BOW", "crossbow": "CROSSBOW", "throwing_weapon": "THROWN", "ballista": "BALLISTA", "chinchompa": "CHINCHOMPA"}
EXCLUDED_WEAPONS = {
    "bh_darkbow_imbue": "Dark bow (bh): its own special, usable only in Daimon's Crater (wiki Dark bow (bh))",
    "venator_bow": "OpenRune VenatorBowWeapons handler (charges, bounce)",
    "toxic_blowpipe": "fires loaded darts on scale charges, no handler",
    "venator_bow_ornament": "Echo venator bow: the venator bow's charges and bounce (OpenRune VenatorBowWeapons handler)",
}
RANGED_TSV = f"{SRC}/ranged_objs.tsv"
AMMO_TSV = f"{SRC}/ranged_ammo.tsv"
EXTRA_TSV = f"{SRC}/ranged_extra.tsv"
STATREQ_TSV = f"{SRC}/ranged_statreq.tsv"
CACHE_STAT_RANGED = 4
WIKI_STATREQ = {"excalibur": (0, 20, "wiki Excalibur: it requires 20 Attack to wield")}
PROJ_FIELDS = ("startHeight", "endHeight", "delay", "angle", "lengthAdjustment", "progress", "stepMultiplier")


def extract_ranged(openrune, dumps):
    import tomllib

    server = f"{openrune}/.data/raw-cache/server"
    cats = dict(line.strip().split("=") for line in open(f"{openrune}/.data/gamevals/category.rscm") if "=" in line)
    cats = {k: int(v) for k, v in cats.items()}
    cat_name = {v: k for k, v in cats.items()}
    projanims = {p["id"]: p for p in tomllib.load(open(f"{server}/projectiles.toml", "rb"))["projectile"]}
    spot_text = open(f"{dumps}/config/dump.spot", encoding="utf-8", errors="replace").read().replace("\r", "")
    spots = {m.group(2): int(m.group(1)) for m in re.finditer(r"^// (\d+)\n\[([^\]]+)\]", spot_text, re.M)}
    cache, cur = {}, None
    for line in open(f"{dumps}/config/dump.obj", encoding="utf-8", errors="replace"):
        line = line.strip()
        m = re.fullmatch(r"\[([^\]]+)\]", line)
        if m:
            cur = cache.setdefault(m.group(1), {})
        elif cur is not None and line.startswith("category=category_"):
            cur["category"] = int(line.rsplit("_", 1)[1])
        elif cur is not None and line.startswith("wearpos="):
            cur.setdefault("wearpos", line.split("=", 1)[1])
        elif cur is not None and line.startswith("param=param_"):
            k, v = line.removeprefix("param=param_").split(",", 1)
            cur[f"param_{k}"] = v
    ids = obj_names()
    rows, skipped, statreq, unsourced = [], [], [], []
    ammo_of = {r[0]: r[1] for r in (l.rstrip("\n").split("\t") for l in open(AMMO_TSV)) if not r[0].startswith("#") and r[0] != "weapon"}
    extra = {r[0]: r[1:] for r in (l.rstrip("\n").split("\t") for l in open(EXTRA_TSV)) if not r[0].startswith("#") and r[0] != "name"}
    unused = set(extra)
    for it in tomllib.load(open(f"{server}/items.toml", "rb"))["item"]:
        name, p = it["id"].removeprefix("obj."), it.get("params", {})
        if name not in ids or name not in cache:
            continue
        c = cache[name]
        level, bone, cat = int(c.get("param_23", 0)), int(p.get("param.bone_weapon", 0)), c.get("category", 0)

        def spot(key):
            if name in extra:
                unused.discard(name)
                v = extra[name][0 if key == "param.proj_launch" else 1]
                return -1 if v == "-" else spots[v]
            return spots[p[key].removeprefix("spotanim.")] if key in p else -1

        why = f"; {extra[name][2]}" if name in extra else ""

        if "param.proj_type" in p and "param.statreq1_skill" in p and "param_434" not in c:
            assert p["param.statreq1_skill"] == "stat.ranged", name
            statreq.append((ids[name], name, CACHE_STAT_RANGED, int(p["param.statreq1_level"])))
        if "param.proj_type" in p:
            kind = WEAPON_CATEGORY_KIND.get(cat_name.get(cat, "")) or ("BOW" if name in ammo_of else None)
            if name in EXCLUDED_WEAPONS or "blowpipe" in name or not kind:
                skipped.append(f"{name}: {EXCLUDED_WEAPONS.get(name, 'fires loaded darts, no handler' if 'blowpipe' in name else 'category ' + cat_name.get(cat, str(cat)))}")
                continue
            if kind in ("THROWN", "CHINCHOMPA") and "param.proj_travel" not in p:
                skipped.append(f"{name}: no proj_travel (OpenRune attackRanged: You are unable to fire your ammunition.)")
                continue
            pa = projanims[p["param.proj_type"]]
            if kind in ("THROWN", "CHINCHOMPA"):
                needs = 0
            elif name in ammo_of:
                needs = int(ammo_of[name]) if ammo_of[name].isdigit() else cats[ammo_of[name]]
            else:
                unsourced.append(f"{name} ({kind})")
                continue
            rng = int(p.get("param.attack_range", c.get("param_13", 0)))
            rows.append((ids[name], name, kind, cat, needs, level, bone, rng, ",".join(str(pa[f]) for f in PROJ_FIELDS), spot("param.proj_launch"),
                         spot("param.proj_travel"), 0,
                         f"OpenRune items.toml {p['param.proj_type']} attack_range {rng}; osrs-dumps category {cat_name[cat]} levelrequire {level}{why}"))
        elif ("param.proj_travel" in p or name in extra) and c.get("wearpos") == "quiver":
            fits = cats["arrows"] if cat == cats["dragon_arrow"] else 0
            rows.append((ids[name], name, "AMMO", cat, fits, level, bone, 0, "-", spot("param.proj_launch"), spot("param.proj_travel"), 0,
                         f"{'OpenRune items.toml proj_travel; ' * ('param.proj_travel' in p)}osrs-dumps category {cat_name.get(cat, cat)} levelrequire {level}{why}"))
        elif "param.ammo_recovery_rate" in p:
            rows.append((ids[name], name, "CAPE", 0, 0, 0, 0, 0, "-", -1, -1, int(p["param.ammo_recovery_rate"]), "OpenRune items.toml ammo_recovery_rate"))
        elif p.get("param.metallic_interference"):
            rows.append((ids[name], name, "METAL", 0, 0, 0, 0, 0, "-", -1, -1, 0, "OpenRune items.toml metallic_interference"))
    if unsourced:
        sys.exit("gen_world_combat_data: ranged weapons missing from ranged_ammo.tsv: " + ", ".join(unsourced))
    if unused:
        sys.exit("gen_world_combat_data: ranged_extra.tsv rows that are no ranged obj: " + ", ".join(sorted(unused)))
    with open(RANGED_TSV, "w") as f:
        f.write("obj\tname\tkind\tcategory\tneeds\tlevel\tbone\trange\tproj\tlaunch\ttravel\trecovery\tsource\n")
        for r in sorted(rows):
            f.write("\t".join(map(str, r)) + "\n")
        for sk in sorted(skipped):
            f.write(f"# skipped {sk}\n")
    with open(STATREQ_TSV, "w") as f:
        f.write("# obj\tname\tcache stat\tlevel\t[source]  (weapons whose wield requirement is the OpenRune server param statreq1 only, the\n")
        f.write("# cache having no param 434/436 pair, and WIKI_STATREQ's; read by gen_osrs_obj_table)\n")
        for name, (stat, level, why) in WIKI_STATREQ.items():
            statreq.append((ids[name], name, stat, level, why))
        for r in sorted(statreq):
            f.write("\t".join(map(str, r)) + "\n")
    print(f"gen_world_combat_data extract-ranged: {len(rows)} rows, {len(skipped)} weapons skipped -> {RANGED_TSV}; {len(statreq)} requirements -> {STATREQ_TSV}")


def fail(msg):
    print(f"gen_world_combat_data: {msg}", file=sys.stderr)
    sys.exit(1)


def obj_names():
    text = open(f"{ROOT}/osrs_obj_names_generated.h").read()
    body = text[text.index("OSRS_OBJ_GAMEVAL_NAMES[] =") :]
    body = body[: body.index(";")]
    blob = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', body)).replace("\\0", "\0")
    names = blob.split("\0")[1:]
    ids = {}
    for i, n in enumerate(names):
        if n and n not in ids:
            ids[n] = i
    return ids


def obj_ops():
    text = open(f"{ROOT}/world/gen/world_env_tables_generated.h").read()
    body = text[text.index("WORLD_ENV_OBJ_OPS[") :]
    body = body[body.index("{") + 1 : body.index("}")]
    return [int(v) for v in body.replace("\n", "").split(",") if v.strip()]


def consume_op(ops, obj):
    for k in range(5):
        if (ops[obj] >> (3 * k) & 7) in (VERB_EAT, VERB_DRINK):
            return k + 1
    return 0


def enum_entries(path):
    text = open(path).read()
    out = []
    for m in re.finditer(r"^    ([A-Z0-9_]+)\(\n(.*?)\n    \),?$", text, re.S | re.M):
        fields = {}
        for f in re.finditer(r"(\w+) = (listOf\((.*?)\)|\"[^\"]*\"|-?\d+|true|false|minutes\((\d+)\)|seconds\((\d+)\))", m.group(2), re.S):
            key, val = f.group(1), f.group(2)
            if val.startswith("listOf"):
                fields[key] = [x.strip().strip('"') for x in f.group(3).split(",") if x.strip()]
            elif val.startswith('"'):
                fields[key] = val.strip('"')
            elif val in ("true", "false"):
                fields[key] = val == "true"
            elif f.group(4):
                fields[key] = int(f.group(4)) * 100
            elif f.group(5):
                fields[key] = (int(f.group(5)) * 5 + 2) // 3
            else:
                fields[key] = int(val)
        out.append((m.group(1), fields))
    return out


def resolve(ids, ref, unresolved):
    name = ref.split(".", 1)[1]
    if name not in ids:
        unresolved.append(ref)
        return None
    return ids[name]


def main():
    ids, ops = obj_names(), obj_ops()
    unresolved, skipped = [], []

    effects = {}
    for _, f in enum_entries(f"{SRC}/PotionEffectData.kt"):
        effects["dbrow.effect_" + f["key"]] = f
    eff_index, eff_rows = {}, []

    def skill_mask(names):
        m = 0
        for s in names:
            m |= 1 << SKILLS.index(s.split(".", 1)[1])
        return m

    def effect_row(ref):
        if ref in eff_index:
            return eff_index[ref]
        e = effects[ref]
        kind = e["kind"]
        row = {"kind": "", "skills": 0, "base": e.get("base", 0), "percent": e.get("percent", 0), "sub": [], "stamina": 0, "damage": 0}
        if kind == "stat_boost":
            row.update(kind="BOOST", skills=skill_mask(e["skills"]))
        elif kind == "flat_stat_boost":
            row.update(kind="BOOST", skills=skill_mask(e["skills"]), base=e["amount"], percent=0)
        elif kind == "stat_restore":
            mask = skill_mask(e["skills"]) if e.get("skills") else (1 << len(SKILLS)) - 1
            mask &= ~(1 << SKILLS.index("hitpoints"))
            if not e.get("restorePrayer"):
                mask &= ~(1 << SKILLS.index("prayer"))
            mask &= ~skill_mask(e.get("excludedSkills", []))
            row.update(kind="RESTORE", skills=mask)
        elif kind == "prayer_restore":
            row.update(kind="RESTORE", skills=1 << SKILLS.index("prayer"))
        elif kind == "run_energy":
            row.update(kind="RUN_ENERGY", base=e["amount"])
        elif kind in ("poison_cure", "venom_cure"):
            row.update(kind=kind.upper(), poison=e.get("poisonImmunity", 0), venom=e.get("venomImmunity", 0))
        elif kind == "dragonfire_protection":
            row.update(kind="ANTIFIRE", base=1 if e.get("fullProtection") else 0, stamina=e.get("duration", 0))
        elif kind == "compound":
            row.update(kind="COMPOUND", sub=[effect_row(s) for s in e["effects"]], stamina=e.get("duration", 0) if e.get("stamina") else 0)
            if e.get("curesDisease"):
                row.update(base=50, disease=e.get("duration", 0))
            if None in row["sub"]:
                return None
        elif kind == "divine":
            base = effect_row(e["baseEffect"])
            if base is None:
                return None
            row.update(kind="DIVINE", sub=[base], damage=e["damage"])
        elif kind == "handler" and e["handler"] == "saradomin_brew":
            row.update(kind="SARADOMIN_BREW")
        elif kind == "handler" and e["handler"] == "relicyms_balm":
            row.update(kind="DISEASE_CURE", base=17)
        else:
            return None
        eff_index[ref] = len(eff_rows)
        eff_rows.append(row)
        return eff_index[ref]

    rows = {}

    def add_row(obj, row, owner):
        if obj in rows:
            fail(f"obj {obj} consumed by both {rows[obj]['owner']} and {owner}")
        row["owner"] = owner
        rows[obj] = row

    for name, f in enum_entries(f"{SRC}/PotionData.kt"):
        if f.get("minigameOnly") or f.get("raidOnly"):
            skipped.append(f"potion {name}: activity only ({f.get('minigameOnly') or f.get('raidOnly')})")
            continue
        eff = effect_row(f["effect"])
        if eff is None:
            skipped.append(f"potion {name}: effect {f['effect']} not modelled")
            continue
        stages = [resolve(ids, i, unresolved) for i in f["items"]]
        empty = resolve(ids, f["empty"], unresolved)
        if None in stages or empty is None:
            skipped.append(f"potion {name}: unresolved stage")
            continue
        mix = f.get("mix", False)
        for s, obj in enumerate(stages):
            op = consume_op(ops, obj)
            if not op:
                fail(f"potion {name} stage {s} ({f['items'][s]}) has no Eat/Drink op")
            add_row(obj, {"kind": "MIX" if mix else "POTION", "op": op, "next": stages[s + 1] if s + 1 < len(stages) else empty,
                          "heal": f.get("heal", 0), "effect": eff, "eat_delay": f.get("drinkDelay", 3),
                          "attack_delay": f.get("combatDelay", 3 if mix else 0),
                          "flags": ["OSRS_CONSUMABLE_WILDERNESS_ONLY"] if f.get("wildernessOnly", False) else [], "ignored": ""}, f"potion {name}")

    foods = enum_entries(f"{SRC}/FoodData.kt")
    names = {name for name, _ in foods}
    for name in [*WIKI_FOOD_HEAL, *WIKI_RANDOM_FOOD, *ANGLERFISH_FOOD, *WIKI_FOOD_EFFECTS]:
        if name not in names:
            fail(f"wiki food {name} is not an OpenRune food row")
    for name, f in foods:
        if name in WIKI_FOOD_HEAL and WIKI_FOOD_HEAL[name][0] == f["heal"]:
            fail(f"wiki food {name}: OpenRune now agrees ({f['heal']}), drop the override")
        if f["heal"] < 0 and name not in ANGLERFISH_FOOD and name not in WIKI_RANDOM_FOOD:
            fail(f"food {name}: OpenRune heal {f['heal']} has no wiki source")
    for name, f in foods:
        heal, flags, effect = f["heal"], [], None
        if name in WIKI_FOOD_HEAL:
            heal = WIKI_FOOD_HEAL[name][0]
        if name in ANGLERFISH_FOOD:
            heal, flags = 0, ["OSRS_CONSUMABLE_HEAL_ANGLERFISH"]
        if name in WIKI_RANDOM_FOOD:
            heal, energy, _ = WIKI_RANDOM_FOOD[name]
            flags = ["OSRS_CONSUMABLE_HEAL_RANDOM"]
            effect = len(eff_rows)
            eff_rows.append({"kind": "RUN_ENERGY", "skills": 0, "base": energy, "percent": 0, "sub": [], "stamina": 0, "damage": 0})
        if name in WIKI_FOOD_EFFECTS:
            subs = []
            for kind, skill, amount in WIKI_FOOD_EFFECTS[name][0]:
                subs.append(len(eff_rows))
                eff_rows.append({"kind": kind, "skills": 1 << SKILLS.index(skill) if skill else 0, "base": amount, "percent": 0, "sub": [], "stamina": 0,
                                 "damage": 0})
            effect = subs[0]
            if len(subs) == 2:
                effect = len(eff_rows)
                eff_rows.append({"kind": "COMPOUND", "skills": 0, "base": 0, "percent": 0, "sub": subs, "stamina": 0, "damage": 0})
        if f.get("overheal", False):
            flags.append("OSRS_CONSUMABLE_OVERHEAL")
        stages = [resolve(ids, i, unresolved) for i in f["items"]]
        if None in stages:
            skipped.append(f"food {name}: unresolved stage")
            continue
        for s, obj in enumerate(stages):
            op = consume_op(ops, obj)
            if not op:
                if s != len(stages) - 1:
                    fail(f"food {name} stage {s} ({f['items'][s]}) has no Eat/Drink op")
                continue
            nxt = stages[s + 1] if s + 1 < len(stages) else None
            combo = f.get("combo", False)
            eat = f.get("eatDelay", [])
            att = f.get("combatDelay", [])
            add_row(obj, {"kind": "COMBO" if combo else "FOOD", "op": op, "next": nxt, "heal": heal, "effect": effect,
                          "eat_delay": eat[s] if s < len(eat) else 3, "attack_delay": att[s] if s < len(att) else (2 if combo else 3),
                          "flags": flags, "ignored": f.get("effect", "")}, f"food {name}")

    weapons = {}
    for line in open(f"{SRC}/weapon_categories.tsv"):
        g, cat = line.rstrip("\n").split("\t")
        if g not in ids:
            unresolved.append("obj." + g)
            continue
        weapons[ids[g]] = CATEGORIES[cat]
    for g, cat in EXTRA_WEAPON_CATEGORIES.items():
        if g not in ids:
            fail(f"EXTRA_WEAPON_CATEGORIES: unresolved gameval {g}")
        weapons.setdefault(ids[g], CATEGORIES[cat])

    if unresolved:
        print(f"gen_world_combat_data: {len(unresolved)} gamevals not in the pinned cache (rows dropped): " + " ".join(sorted(set(unresolved))),
              file=sys.stderr)
    for s in skipped:
        print(f"gen_world_combat_data: skipped {s}", file=sys.stderr)

    w = []
    w.append("/* Generated by ocean/osrs/tools/gen_world_combat_data.py from ocean/osrs/tools/combat_data (OpenRune or-cache db69cb0")
    w.append("   consumables, rsmod obj-enricher weapon_category). Do not edit. */")
    w.append("#ifndef OSRS_WORLD_COMBAT_DATA_GENERATED_H\n#define OSRS_WORLD_COMBAT_DATA_GENERATED_H\n\n#include <stdint.h>\n")
    w.append(f"#define OSRS_POTION_EFFECT_COUNT {len(eff_rows)}")
    w.append(f"#define OSRS_CONSUMABLE_COUNT {len(rows)}")
    w.append(f"#define OSRS_OBJ_PHOENIX_NECKLACE {ids['jewl_necklace_of_phoenix']}")
    w.append("static const OsrsPotionEffect OSRS_POTION_EFFECTS[OSRS_POTION_EFFECT_COUNT] = {")
    for r in eff_rows:
        sub = (r["sub"] + [0xFF, 0xFF])[:2]
        w.append(f"    {{OSRS_POTION_{r['kind']}, {r['base']}, {r['percent']}, {r['damage']}, {{{sub[0]}, {sub[1]}}}, {r['stamina']}, 0x{r['skills']:06x}u, {r.get('poison', 0)}, {r.get('venom', 0)}, {r.get('disease', 0)}}},")
    w.append("};\n")
    w.append("/* Sorted by obj. */")
    w.append("static const OsrsConsumable OSRS_CONSUMABLES[OSRS_CONSUMABLE_COUNT] = {")
    for obj in sorted(rows):
        r = rows[obj]
        nxt = 0xFFFF if r["next"] is None else r["next"]
        eff = 0xFF if r["effect"] is None else r["effect"]
        flags = " | ".join(r["flags"]) or "0"
        w.append(f"    {{{obj}, {nxt}, {r['heal']}, {r['op']}, OSRS_CONSUMABLE_{r['kind']}, {r['eat_delay']}, {r['attack_delay']}, {eff}, {flags}}},")
    w.append("};\n")
    w.append("/* Weapon category of every obj (rsmod WeaponCategory ids), 0 = unarmed or not a weapon. */")
    n = len(ops)
    vals = [weapons.get(i, 0) for i in range(n)]
    w.append(f"static const uint8_t OSRS_WEAPON_CATEGORY[{n}] = {{")
    for i in range(0, n, 40):
        w.append("    " + ",".join(str(v) for v in vals[i : i + 40]) + ",")
    w.append("};\n")
    ranged_by_obj = {}
    for l in open(RANGED_TSV).read().splitlines()[1:]:
        if l.startswith("#"):
            continue
        obj, name, kind, cat, needs, level, bone, rng, _, _, _, rec, _ = l.split("\t")
        ranged_by_obj[int(obj)] = (int(obj), name, kind, int(cat), int(needs), int(level), int(bone), int(rng), int(rec))
    for row in EXTRA_RANGED_OBJS:
        ranged_by_obj.setdefault(row[0], row)
    ranged = [ranged_by_obj[k] for k in sorted(ranged_by_obj)]
    w.append("/* Ranged objs (combat_data/ranged_objs.tsv + EXTRA_RANGED_OBJS), sorted by obj. Weapons: cache category, the ammo category they fire (0: the weapon")
    w.append("   fires itself: thrown weapons, chinchompas, the crystal bows), levelrequire (cache param 23: ammo fires from a weapon whose levelrequire reaches its own), bone")
    w.append("   flag, attack range. Quiver ammo: category, the weapon ammo category it also fits (needs: dragon arrows fit wherever arrows do,")
    w.append("   OpenRune validateArrows), levelrequire, bone flag. CAPE: Ava's device with its recovery percent. METAL: a torso whose metal")
    w.append("   stops the devices. */")
    w.append("typedef enum { " + ", ".join(f"OSRS_RANGED_{k}" for k in RANGED_KINDS) + " } OsrsRangedKind;")
    w.append("typedef struct {\n    uint16_t obj, category, needs;\n    uint8_t kind, level, bone, range, recovery;\n} OsrsRangedObj;\n")
    w.append(f"#define OSRS_RANGED_OBJ_COUNT {len(ranged)}")
    w.append("static const OsrsRangedObj OSRS_RANGED_OBJS[OSRS_RANGED_OBJ_COUNT] = {")
    for obj, name, kind, cat, needs, level, bone, rng, rec in ranged:
        w.append(f"    {{{obj}, {cat}, {needs}, OSRS_RANGED_{kind}, {level}, {bone}, {rng}, {rec}}}, /* {name} */")

    w.append("};\n\n#endif")
    open(OUT, "w").write("\n".join(w) + "\n")
    print(f"gen_world_combat_data: {len(rows)} consumable objs, {len(eff_rows)} effects, {len(weapons)} weapons, {len(skipped)} rows skipped, "
          f"{len(ranged)} ranged objs")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "extract-ranged":
    extract_ranged(sys.argv[2], sys.argv[3])
elif __name__ == "__main__":
    main()
