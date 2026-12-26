# /// script
# requires-python = ">=3.11"
# ///
"""Skilling seqs and spotanims of the open world: per-tool seqs (axes, pickaxes, fishing tools), per-product seqs and spotanims of
held recipes and item spells, per-facility seqs, and the named seqs and spotanims the skill scripts play.

extract OPENRUNE_DIR OSRS_DUMPS_DIR
  writes ocean/osrs/tools/skill_data/skill_anims.tsv.
  OPENRUNE_DIR: OpenRune-Server checkout (rev 241): .data/raw-cache/server/items.toml (skill_anim, skill_wall_anim obj params) and
  content/skills/crafting (CraftingSection.kt section seqs, pack/Crafting.kt per-recipe seqs).
  OSRS_DUMPS_DIR: Joshua-F/osrs-dumps (rev 241): symbols/{seq,obj}.sym, config/dump.spot (spotanim names).
  Rows are joined to the sim through ocean/osrs/world/gen/skill_tables_generated.h (the PRODUCE rows and their tool groups).
  Sources per row kind:
    tool: axe and pickaxe skill_anim (OpenRune params); the wall seq is skill_wall_anim, else the seq named <skill_anim>_wall
      (RuneLite AnimationID MINING_MOTHERLODE_* are those seqs). Fishing tools: the seq a cast or the first op plays and the seq
      each catch roll plays (LostCity skill_fishing scripts by method; the harpoon variants and the karambwan vessel by RuneLite
      AnimationID FISHING_*).
    facility: cooking fire and range (OpenRune CookingEvents cookAnim), furnace and anvil (OpenRune SmeltingScript,
      AnvilSmithingScript), spinning wheel, loom, potter's wheel, pottery oven (OpenRune CraftingSection), dairy churn (Void
      DairyChurn, RuneLite CHURN_MILK_SHORT).
    product (a held recipe by its output obj): crafting by the OpenRune Crafting pack recipe seq, else its section seq, else by
      the recipe tool (needle, glassblowing pipe); fletching by the cache seq naming the step (RuneLite AnimationID FLETCHING_*:
      knife cuts, bow and crossbow stringing, stock on limbs, feathers, arrow tips, bolt feathers and tips per metal, dart
      feathers per metal, gem bolt tips cut with the gem's cutting seq as LostCity bolts.dbrow); herblore human_herbing_vial,
      human_herbing_grind with a pestle and mortar, nothing for a herb's own Clean op (OpenRune herblore events); wine
      human_make_wine (OpenRune WineEvents).
    named: the seqs the skill scripts play directly (thieving, prayer, magic, runecraft, firemaking, farming, hunter).
gen
  writes ocean/osrs/world/gen/skill_anims_generated.h from the TSV.

Run from the repo root: python3 ocean/osrs/tools/gen_world_skill_anims.py extract ... && python3 ocean/osrs/tools/gen_world_skill_anims.py gen
"""

import re
import sys
import tomllib

TSV = "ocean/osrs/tools/skill_data/skill_anims.tsv"
TABLES = "ocean/osrs/world/gen/skill_tables_generated.h"
OUT = "ocean/osrs/world/gen/skill_anims_generated.h"
SPELL_KIND = re.findall(r"^    (SKILL_ROW_\w+),", re.search(r"typedef enum \{\n(.*?)\n\} SkillRowKind;", open("ocean/osrs/world/world_skill_rows.h").read(), re.S).group(1), re.M).index("SKILL_ROW_SPELL")

FISH = [
    ("net", "human_smallnet", "human_smallnet", "LostCity saltfish.rs2 attempt_fish_shrimp / fish_shrimp"),
    ("big_net", "human_largenet", "human_largenet", "LostCity memberfish.rs2"),
    ("fishing_rod", "human_fishing_casting", "human_fish_onspot", "LostCity saltfish.rs2 attempt_fish_sardine / fish_sardine"),
    ("fishingrod_pearl", "human_fishing_casting_pearl", "human_fish_onspot_pearl", "RuneLite FISHING_PEARL_ROD / _2"),
    ("fly_fishing_rod", "human_fishing_casting", "human_fish_onspot", "LostCity freshfish.rs2 attempt_fish_trout_salmon / fish_trout_salmon"),
    ("fishingrod_pearl_fly", "human_fishing_casting_pearl_fly", "human_fish_onspot_pearl_fly", "RuneLite FISHING_PEARL_FLY_ROD / _2"),
    ("oily_fishing_rod", "human_fishing_casting", "human_fish_onspot", "LostCity lavafish.rs2"),
    ("lobster_pot", "human_lobster", "human_lobster", "LostCity rarefish.rs2"),
    ("harpoon", "human_harpoon", "human_harpoon", "LostCity rarefish.rs2"),
    ("hunting_barbed_harpoon", "human_harpoon_barbed", "human_harpoon_barbed", "RuneLite FISHING_BARBTAIL_HARPOON"),
    ("dragon_harpoon", "human_harpoon_dragon", "human_harpoon_dragon", "RuneLite FISHING_DRAGON_HARPOON"),
    ("infernal_harpoon", "human_harpoon_infernal", "human_harpoon_infernal", "RuneLite FISHING_INFERNAL_HARPOON"),
    ("crystal_harpoon", "human_harpoon_crystal", "human_harpoon_crystal", "RuneLite FISHING_CRYSTAL_HARPOON"),
    ("tbwt_karambwan_vessel_loaded_with_karambwanji", "human_octopus_pot", "human_octopus_pot", "LostCity tbwt.rs2, RuneLite FISHING_KARAMBWAN"),
]

FACILITY = [
    ("SKILL_FACILITY_FIRE", "human_firecooking", "OpenRune CookingEvents cookAnim Fire"),
    ("SKILL_FACILITY_RANGE", "human_cooking", "OpenRune CookingEvents cookAnim Range"),
    ("SKILL_FACILITY_RANGE_LUMBRIDGE", "human_cooking", "OpenRune CookingEvents cookAnim Range"),
    ("SKILL_FACILITY_RANGE_HOSIDIUS", "human_cooking", "OpenRune CookingEvents cookAnim Range"),
    ("SKILL_FACILITY_FURNACE", "human_furnace", "OpenRune SmeltingScript performSmelt, CraftingSection Jewellery"),
    ("SKILL_FACILITY_ANVIL", "human_smithing", "OpenRune AnvilSmithingScript"),
    ("SKILL_FACILITY_SPINNING_WHEEL", "human_spinningwheel_90", "OpenRune CraftingConstants ANIM_SPINNING"),
    ("SKILL_FACILITY_POTTERS_WHEEL", "human_potterywheel", "OpenRune CraftingConstants ANIM_POTTERY_WHEEL"),
    ("SKILL_FACILITY_POTTERY_OVEN", "potteryoven_quick", "OpenRune CraftingConstants ANIM_POTTERY_OVEN"),
    ("SKILL_FACILITY_LOOM", "farming_useloom", "OpenRune CraftingConstants ANIM_WEAVING"),
    ("SKILL_FACILITY_DAIRY_CHURN", "player_churns_milk_short", "Void DairyChurn churn, RuneLite CHURN_MILK_SHORT"),
    ("SKILL_FACILITY_ECTOFUNTUS", "ahoy_prayer", "2009scape PhasmatysZone worship Animation 1651"),
    ("SKILL_FACILITY_BONE_GRINDER", "ahoy_bone_dump", "2009scape BoneGrinderListener FILL_ANIM 1649"),
    ("SKILL_FACILITY_SLIME_POOL", "quest_ahoy_human_filling_bucket", "2009scape EctoplasmFillPlugin Animation 4471"),
]

NAMED = [
    ("human_pickpocket", "OpenRune ThievingScript PICKPOCKET_SEQ"),
    ("human_unarmedblock", "OpenRune ThievingScript STUN_BLOCK_SEQ"),
    ("human_pickuptable", "OpenRune ThievingScript STALL_SEQ"),
    ("human_lockedchest", "LostCity trapped_chest.rs2 search"),
    ("human_openchest", "LostCity trapped_chest.rs2 loot"),
    ("human_pickupfloor", "OpenRune PrayerBuryEvents bones"),
    ("farming_ingredient_sprinkle", "OpenRune PrayerBuryEvents ashes"),
    ("human_bone_sacrifice", "OpenRune GildedAltarEvents performSacrifice"),
    ("human_pray", "LostCity altar.rs2 pray_at_altar"),
    ("human_runecraft", "OpenRune RunecraftAction"),
    ("human_createfire", "LostCity firemaking.rs2 light_logs_ground"),
    ("human_castlowlvlalchemy", "OpenRune AlchemyScript Low castingAnim 712"),
    ("human_casthighlvlalchemy", "OpenRune AlchemyScript High castingAnim 713"),
    ("human_castsuperheatitem", "cache seq name, RuneLite gameval"),
    ("human_cast_enchantring", "RuneLite MAGIC_ENCHANTING_JEWELRY"),
    ("human_enchantamuletlvl1", "RuneLite MAGIC_ENCHANTING_AMULET_1 (sapphire, opal, diamond)"),
    ("human_enchantamuletlvl2", "RuneLite MAGIC_ENCHANTING_AMULET_2 (emerald, jade, dragonstone)"),
    ("human_enchantamuletlvl3", "RuneLite MAGIC_ENCHANTING_AMULET_3 (ruby, topaz, onyx, zenyte)"),
    ("human_xbow_enchant_arrowtip", "RuneLite MAGIC_ENCHANTING_BOLTS"),
    ("human_castteleport", "OpenRune SpellTeleportScript Standard startAnim 714"),
    ("human_castteleport_reverse", "OpenRune SpellTeleportScript Standard endAnim 715"),
    ("zaros_vertical_casting", "OpenRune SpellTeleportScript TeleportStyle.Ancient startAnim (no endAnim)"),
    ("farming_raking", "cache seq name"),
    ("farming_seed_dibbing", "RuneLite FARMING_PLANT_SEED"),
    ("farming_pour_water", "RuneLite FARMING_USE_COMPOST"),
    ("farming_watering", "cache seq name"),
    ("farming_plant_cure", "RuneLite FARMING_CURE_WITH_POTION"),
    ("pruning_mid", "cache seq name (bush)"),
    ("pruning_high", "cache seq name (trees)"),
    ("human_dig", "RuneLite DIG, FARMING_HARVEST_ALLOTMENT"),
    ("picking_low", "RuneLite FARMING_HARVEST_HERB"),
    ("picking_mid", "RuneLite FARMING_HARVEST_BUSH"),
    ("picking_high", "RuneLite FARMING_HARVEST_FRUIT_TREE"),
    ("farming_pick_mushroom", "RuneLite FARMING_HARVEST_FLOWER"),
    ("human_laytrap", "RuneLite HUNTER_LAY_BOXTRAP_BIRDSNARE"),
    ("human_hunting_dismantle_net", "RuneLite HUNTER_CHECK_BIRD_SNARE"),
    ("human_butterflynet_swing", "cache seq name"),
    ("human_castchargeorb", "LostCity charge_orb.rs2 magic_spell_search_convertobj (magic_spells.dbrow convertobj)"),
]

NAMED_SPOTS = [
    ("runecrafting", 100, 0, "OpenRune RunecraftAction preCraft"),
    ("stunned_thieving", 124, 30, "OpenRune ThievingScript failPickpocket: delay(1) after the stun, one tick of 30 client cycles"),
    ("lowlvlalchemy_casting", 92, 0, "OpenRune AlchemyScript, LostCity alchemy.rs2"),
    ("highlvlalchemy_casting", 92, 0, "OpenRune AlchemyScript, LostCity alchemy.rs2"),
    ("teleport_casting", 92, 0, "OpenRune SpellTeleportScript Standard, LostCity teleport.rs2"),
    ("zaros_teleport", 0, 0, "OpenRune SpellTeleportScript TeleportStyle.Ancient spotanim, height 0"),
    ("chargewaterorb_casting", 92, 0, "LostCity charge_orb.rs2 spotanim_pl($spotanim, 92, 0) (magic_spells.dbrow convertobj)"),
    ("chargewindorb_casting", 92, 0, "LostCity charge_orb.rs2 spotanim_pl($spotanim, 92, 0) (magic_spells.dbrow convertobj)"),
    ("chargeearthorb_casting", 92, 0, "LostCity charge_orb.rs2 spotanim_pl($spotanim, 92, 0) (magic_spells.dbrow convertobj)"),
    ("chargefireorb_casting", 92, 0, "LostCity charge_orb.rs2 spotanim_pl($spotanim, 92, 0) (magic_spells.dbrow convertobj)"),
]

GEM_CUT = {"opal": "opal", "jade": "jade", "red_topaz": "redtopaz", "sapphire": "sapphire", "emerald": "emerald", "ruby": "ruby",
           "diamond": "diamond", "dragonstone": "dragonstone", "onyx": "onyx", "zenyte": "zenyte"}
METAL = {"bronze": "bronze", "iron": "iron", "silver": "silver", "blurite": "blurite", "steel": "steel", "mithril": "mithril",
         "adamantite": "adamant", "adamant": "adamant", "runite": "rune", "rune": "rune", "dragon": "dragon", "amethyst": "amethyst"}
BOW_WOOD = {"": "", "oak": "oak_", "willow": "willow_", "maple": "maple_", "yew": "yew_", "magic": "magic_"}


def symbols(path: str) -> dict[str, int]:
    out = {}
    for line in open(path, encoding="utf-8"):
        k, name = line.rstrip("\n").split("\t")[:2]
        out[name] = int(k)
    return out


def sim_rows() -> tuple[list[dict], set[int]]:
    src = open(TABLES).read()

    def body(name):
        return re.search(r"static const \w+ " + name + r"\[\d+\] = \{(.*?)\n\};", src, re.S).group(1)

    def nums(name):
        return [int(x, 0) for x in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", body(name))]

    def structs(name):
        return [[int(x, 0) for x in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", s)] for s in re.findall(r"\{([^{}]*)\}", body(name))]

    fields = ["kind", "skill", "level", "ticks", "first_ticks", "tier_count", "tier_first", "low", "high", "xp", "target", "io_first",
              "in_count", "out_count", "req_count", "op", "req_first", "aux", "fail_obj", "fac", "single_ticks", "flags"]
    io, reqs, off, objs = structs("SKILL_IO"), nums("SKILL_REQS"), nums("SKILL_GROUP_OFF"), nums("SKILL_GROUP_OBJS")
    books = [sp[0] for sp in structs("SKILL_SPELL")]
    out = []
    for r in (dict(zip(fields, s)) for s in structs("SKILL_ROWS")):
        r["ins"] = [io[r["io_first"] + i][0] for i in range(r["in_count"])]
        r["outs"] = [io[r["io_first"] + r["in_count"] + i][0] for i in range(r["out_count"])]
        r["book"] = books[r["aux"]] if r["kind"] == SPELL_KIND else None
        r["tools"] = [objs[off[g]:off[g + 1]] for g in (reqs[r["req_first"] + q] for q in range(r["req_count"]))]
        out.append(r)
    return out, set(objs)


def spot_symbols(dumps: str) -> dict[str, int]:
    return {m.group(2): int(m.group(1)) for m in re.finditer(r"^// (\d+)\n\[(\w+)\]", open(f"{dumps}/config/dump.spot").read(), re.M)}


def crafting_seqs(openrune: str) -> dict[str, tuple[str, str | None, str]]:
    base = f"{openrune}/content/skills/crafting"
    consts = dict(re.findall(r'const val (ANIM_\w+) = "seq\.(\w+)"', open(f"{base}/src/main/kotlin/org/rsmod/content/skills/crafting/util/CraftingConstants.kt").read()))
    section = {}
    enum = open(f"{base}/src/main/kotlin/org/rsmod/content/skills/crafting/CraftingSection.kt").read()
    for m in re.finditer(r'\n    (\w+)\(\n        id = "(\w+)",(.*?)\n    \)', enum, re.S):
        a = re.search(r"\n        anim = CraftingConstants\.(\w+),", m.group(3))
        section[m.group(2)] = consts[a.group(1)] if a else None
    recipes, cur = [], None
    for line in open(f"{base}/pack/src/main/kotlin/org/rsmod/content/skills/crafting/pack/Crafting.kt"):
        if m := re.search(r'section\("(\w+)"', line):
            cur = m.group(1)
        elif m := re.search(r'output\("obj\.(\w+)"', line):
            recipes.append([m.group(1), cur, None, None])
        elif m := re.search(r'column\(COL_ANIM, "seq\.(\w+)"', line):
            recipes[-1][2] = m.group(1)
        elif m := re.search(r'column\(COL_SPOTANIM, "spotanim\.(\w+)"', line):
            recipes[-1][3] = m.group(1)
    out = {}
    for obj, sec, seq, spot in recipes:
        if seq or section[sec]:
            source = f"OpenRune Crafting pack {sec}" + (" recipe seq" if seq else " section seq") + (", recipe spotanim" if spot else "")
            out.setdefault(obj, (seq or section[sec], spot, source))
    return out


ENCHANT_LEVEL = {7: 1, 27: 2, 49: 3, 57: 4, 68: 5, 87: 6, 93: 7}


def spell_seq(ins: list[str], level: int) -> tuple[str, str | None, str]:
    """Seq and spotanim (height 92: LostCity enchant.rs2, superheat.rs2) of an item spell by its target obj and Magic level."""
    item = ins[0]
    if "bolt" in item:
        return "human_xbow_enchant_arrowtip", "xbows_enchanting_tips_spot", "RuneLite MAGIC_ENCHANTING_BOLTS, cache spotanim name"
    if "cosmicrune" in ins:
        n = ENCHANT_LEVEL[level]
        if "amulet" in item or "necklace" in item:
            spot = f"enchant_amulet_lvl{n}" if n <= 3 else f"enchant_amulet2_lvl{n}" if n <= 6 else None
            for group, gems in ((1, ("sapphire", "opal", "diamond")), (2, ("emerald", "jade", "dragonstone")), (3, ("ruby", "topaz", "onyx", "zenyte"))):
                if any(g in item for g in gems):
                    return f"human_enchantamuletlvl{group}", spot, f"LostCity magic_spells.dbrow convertobj, RuneLite MAGIC_ENCHANTING_AMULET_{group}"
            sys.exit(f"enchanted amulet {item}: no gem")
        spot = "enchant_ring" if "ring" in item and "bracelet" not in item else None
        return "human_cast_enchantring", spot, "LostCity magic_spells.dbrow convertobj (rings), RuneLite MAGIC_ENCHANTING_JEWELRY"
    assert "naturerune" in ins and "firerune" in ins, ins
    return "human_castsuperheatitem", "superheatitem_casting", "LostCity superheat.rs2"


def fletch_seq(ins: list[str], out: str, tools: list[str], seqs: dict[str, int]) -> tuple[str, str] | None:
    if "knife" in tools:
        return "human_fletching", "RuneLite FLETCHING_BOW_CUTTING"
    if "chisel" in tools:
        for gem, cut in GEM_CUT.items():
            if ins == [gem]:
                return f"human_{cut}cutting", "LostCity bolts.dbrow bolt tips cut with the gem seq"
        if out.startswith("huntingbow_"):
            return "human_fletching_huntingbolts_chisel", "cache seq name"
        return None
    if "hammer" in tools:
        m = re.match(r"xbows_crossbow_unstrung_(\w+)$", out)
        if m:
            seq = next(s for s in seqs if s.startswith("xbows_fletching_") and s.endswith("_" + m.group(1)))
            return seq, "RuneLite FLETCHING_ATTACH_STOCK_TO_*_LIMBS"
        return None
    if len(ins) != 2:
        return None
    a, b = ins
    m = re.match(r"unstrung_(\w+_)?(short|long)bow$", a)
    if m and b == "bow_string" and (m.group(1) or "").rstrip("_") in BOW_WOOD:
        return f"stringing_{BOW_WOOD[(m.group(1) or '').rstrip('_')]}{m.group(2)}bow", "RuneLite FLETCHING_STRING_*"
    m = re.match(r"xbows_crossbow_unstrung_(\w+)$", a)
    if m and b == "xbows_crossbow_string":
        return f"xbows_stringing_crossbow_{m.group(1)}", "cache seq name"
    if a == "arrow_shaft" and "feather" in b:
        return "human_fletching_add_feather", "RuneLite FLETCHING_ATTACH_FEATHERS_TO_ARROWSHAFT"
    if a == "headless_arrow":
        return "human_fletching_add_arrow_tips", "RuneLite FLETCHING_ATTACH_HEADS"
    m = re.match(r"(\w+)_dart_tip$", a)
    if m and "feather" in b and m.group(1) in METAL:
        return f"human_fletching_add_dart_feathers_{METAL[m.group(1)]}", "cache seq name per dart metal"
    m = re.match(r"(?:xbows_crossbow_bolts_(\w+)|(dragon)_bolts)_unfeathered$", a)
    if m and "feather" in b:
        return f"human_fletching_add_bolt_feathers_{METAL[m.group(1) or m.group(2)]}", "cache seq name per bolt metal"
    m = re.match(r"(bolt)$|xbows_crossbow_bolts_(\w+)$|(dragon)_bolts$", a)
    if m and ("bolt_tips" in b or "bolttips" in b):
        metal = "bronze" if m.group(1) else METAL[m.group(2) or m.group(3)]
        return f"human_fletching_add_bolt_tips_{metal}", "RuneLite FLETCHING_ATTACH_BOLT_TIPS_TO_*"
    return None


def extract(openrune: str, dumps: str) -> None:
    seq_id, obj_id, spot_id = symbols(f"{dumps}/symbols/seq.sym"), symbols(f"{dumps}/symbols/obj.sym"), spot_symbols(dumps)
    obj_name = {v: k for k, v in obj_id.items()}
    rows, tool_objs = sim_rows()
    lines = ["kind\tkey\tname\tseq\tseq2\theight\tsource"]

    tools = {}
    for it in tomllib.load(open(f"{openrune}/.data/raw-cache/server/items.toml", "rb"))["item"]:
        name, p = it["id"].removeprefix("obj."), it.get("params", {})
        if "param.skill_anim" not in p or name not in obj_id or obj_id[name] not in tool_objs:
            continue
        seq = p["param.skill_anim"].removeprefix("seq.")
        wall = p.get("param.skill_wall_anim", "").removeprefix("seq.") or (seq + "_wall" if seq + "_wall" in seq_id else seq)
        how = "" if wall == seq else ", skill_wall_anim" if "param.skill_wall_anim" in p else ", <seq>_wall"
        tools[obj_id[name]] = (name, seq, wall, "OpenRune items.toml skill_anim" + how)
    for name, a, b, source in FISH:
        tools[obj_id[name]] = (name, a, b, source)
    for o in sorted(tools):
        name, a, b, source = tools[o]
        lines.append(f"tool\t{o}\t{name}\t{seq_id[a]}\t{seq_id[b]}\t0\t{source}: {a}, {b}")
    for mask, seq, source in FACILITY:
        lines.append(f"facility\t{mask}\t{mask}\t{seq_id[seq]}\t-1\t0\t{source}: {seq}")

    craft = crafting_seqs(openrune)
    products = {}
    for r in rows:
        if r["kind"] == SPELL_KIND and r["outs"] and r["book"] == 0 and r["target"] == 0xFFFF:
            seq, spot, source = spell_seq([obj_name[o] for o in r["ins"]], r["level"])
            prev = products.setdefault(r["outs"][0], (obj_name[r["outs"][0]], seq, spot, 92, source))
            if prev[1:3] != (seq, spot):
                sys.exit(f"spell product {prev[0]}: two seqs {prev[1:3]} and {seq, spot}")
            continue
        if r["kind"] != 2 or r["fac"] or not r["outs"]:
            continue
        out = obj_name[r["outs"][0]]
        ins = [obj_name[o] for o in r["ins"]]
        tool_names = [obj_name[o] for g in r["tools"] for o in g]
        got = None
        if r["skill"] == 12:
            if out in craft:
                seq, spot, source = craft[out]
                got = (seq, source, spot)
            if not got and "needle" in tool_names:
                got = ("human_leather_crafting", "OpenRune CraftingSection Needlework")
            if not got and "glassblowingpipe" in tool_names:
                got = ("human_glassblowing", "OpenRune CraftingSection Glassblowing")
        elif r["skill"] == 9:
            got = fletch_seq(ins, out, tool_names, seq_id)
        elif r["skill"] == 15 and not r["flags"] & 0x2:
            got = ("human_herbing_grind", "OpenRune CrushingEvents") if "pestle_and_mortar" in tool_names else ("human_herbing_vial", "OpenRune UnfinishedPotionsEvents, FinishedPotionsEvents")
        elif r["skill"] == 7 and out == "unfermented_wine":
            got = ("human_make_wine", "OpenRune WineEvents")
        if not got:
            continue
        spot = got[2] if len(got) > 2 else None
        prev = products.setdefault(r["outs"][0], (out, got[0], spot, 0, got[1]))
        if prev[1] != got[0]:
            sys.exit(f"product {out}: two seqs {prev[1]} and {got[0]}")
    for o in sorted(products):
        name, seq, spot, height, source = products[o]
        spot_cell = spot_id[spot] if spot else 65535
        lines.append(f"product\t{o}\t{name}\t{seq_id[seq]}\t{spot_cell}\t{height}\t{source}: {seq}" + (f", {spot}" if spot else ""))
    for seq, source in NAMED:
        lines.append(f"named\t{seq_id[seq]}\t{seq}\t{seq_id[seq]}\t-1\t0\t{source}")
    for spot, height, delay, source in NAMED_SPOTS:
        lines.append(f"spot\t{spot_id[spot]}\t{spot}\t{spot_id[spot]}\t{delay}\t{height}\t{source}")
    open(TSV, "w").write("\n".join(lines) + "\n")
    print(f"{len(tools)} tools, {len(products)} products, {len(NAMED)} named seqs, {len(NAMED_SPOTS)} named spotanims -> {TSV}")


def gen() -> None:
    lines = [l.split("\t") for l in open(TSV).read().splitlines()[1:]]
    tools = [l for l in lines if l[0] == "tool"]
    products = [l for l in lines if l[0] == "product"]
    out = [
        "/* Generated by ocean/osrs/tools/gen_world_skill_anims.py from ocean/osrs/tools/skill_data/skill_anims.tsv (OpenRune-Server",
        "   params and scripts, LostCity scripts, RuneLite AnimationID, osrs-dumps seq symbols). Do not edit. */",
        "#ifndef OSRS_WORLD_SKILL_ANIMS_GENERATED_H",
        "#define OSRS_WORLD_SKILL_ANIMS_GENERATED_H",
        "",
        "#include <stdint.h>",
        "",
        "/* A tool's seqs, sorted by obj: an axe chops with seq; a pickaxe mines with seq, a wall rock with alt; a fishing tool plays seq",
        "   when the attempt starts and alt on every catch roll. */",
        "typedef struct {",
        "    uint16_t obj, seq, alt;",
        "} SkillToolAnim;",
        "",
        "/* The seq of a held recipe or an item spell by its first output obj, sorted by obj, and the spotanim it plays (0xFFFF none) raised",
        "   by height. */",
        "typedef struct {",
        "    uint16_t obj, seq, spot;",
        "    int16_t height;",
        "} SkillProductAnim;",
        "",
        f"#define SKILL_TOOL_ANIM_COUNT {len(tools)}",
        "static const SkillToolAnim SKILL_TOOL_ANIMS[SKILL_TOOL_ANIM_COUNT] = {",
    ]
    out += [f"    {{{l[1]}, {l[3]}, {l[4]}}}, /* {l[2]} */" for l in tools]
    out += ["};", "", f"#define SKILL_PRODUCT_ANIM_COUNT {len(products)}", "static const SkillProductAnim SKILL_PRODUCT_ANIMS[SKILL_PRODUCT_ANIM_COUNT] = {"]
    out += [f"    {{{l[1]}, {l[3]}, {l[4]}, {l[5]}}}, /* {l[2]} */" for l in products]
    out += ["};", "", "/* Seq of a recipe run on a facility: obj holds the SKILL_FACILITY_* bit. */", "static const SkillProductAnim SKILL_FACILITY_ANIMS[] = {"]
    out += [f"    {{{l[1]}, {l[3]}, 0xFFFF, 0}}," for l in lines if l[0] == "facility"]
    out += ["};", ""]
    out += [f"#define SKILL_SEQ_{l[2].upper()} {l[3]}" for l in lines if l[0] == "named"]
    out += [""]
    for l in lines:
        if l[0] == "spot":
            name = f"SKILL_SPOTANIM_{l[2].upper()}"
            out += [f"#define {name} {l[3]}", f"#define {name}_HEIGHT {l[5]}", f"#define {name}_DELAY {l[4]}"]
    out += ["", "#endif", ""]
    open(OUT, "w").write("\n".join(out))
    print(f"{len(tools)} tools, {len(products)} products -> {OUT}")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(*sys.argv[2:4])
    else:
        gen()
