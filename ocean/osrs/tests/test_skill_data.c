/* Skill row tables: every index stays in its table, every obj exists in the cache obj table, every node and spot
   points at a world.bin placement or spawn of a target of its row, and wiki-cited spot values (page named per check).
   OSRS_WORLD_BIN selects the world data. */
#include <math.h>

#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/osrs_types.h"
#include "ocean/osrs/world/gen/skill_nodes_generated.h"
#include "ocean/osrs/world/gen/skill_tables_generated.h"
#include "ocean/osrs/world/world_static.h"

static int failures;
#define CHECK(c) ((c) ? (void)0 : (void)(fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c), failures++))

#define LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))

static int target_has(uint16_t target, uint32_t id) {
    for (uint32_t i = SKILL_TARGET_OFF[target]; i < SKILL_TARGET_OFF[target + 1]; i++)
        if (SKILL_TARGET_IDS[i] == id) return 1;
    return 0;
}

static int obj_present(uint16_t obj) { return obj < OSRS_OBJ_COUNT && OSRS_OBJ_FORM[obj] != OSRS_OBJ_FORM_ABSENT; }

static void test_indices(void) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        CHECK(row->kind < SKILL_ROW_KIND_COUNT);
        CHECK(row->skill < OSRS_SKILL_COUNT && row->skill != OSRS_SKILL_CONSTRUCTION && row->skill != OSRS_SKILL_SAILING);
        CHECK((row->level >= 1 || (row->kind == SKILL_ROW_SPELL && SKILL_SPELL[row->aux].type == SKILL_SPELL_HOME)) && row->level <= 99);
        CHECK(row->io_first + row->in_count + row->out_count <= LEN(SKILL_IO));
        CHECK(row->tier_first + row->tier_count <= LEN(SKILL_TIERS));
        CHECK(row->req_first + row->req_count <= LEN(SKILL_REQS));
        CHECK(row->op < LEN(SKILL_OP_NAMES));
        CHECK(row->target == SKILL_NONE16 || row->target + 1 < LEN(SKILL_TARGET_OFF));
        CHECK(row->fail_obj == SKILL_NONE16 || obj_present(row->fail_obj));
        CHECK(row->high >= row->low);
        for (int i = 0; i < row->in_count + row->out_count; i++) {
            const SkillIo* io = &SKILL_IO[row->io_first + i];
            CHECK(obj_present(io->obj));
            CHECK(io->qty_min >= 1 && io->qty_max >= io->qty_min);
        }
        for (int i = 0; i < row->req_count; i++) CHECK(SKILL_REQS[row->req_first + i] + 1 < LEN(SKILL_GROUP_OFF));
        for (int i = 0; i < row->tier_count; i++) {
            const SkillTier* t = &SKILL_TIERS[row->tier_first + i];
            CHECK(t->interval > 0);
            CHECK(t->group == SKILL_NONE16 || t->group + 1 < LEN(SKILL_GROUP_OFF));
        }
    }
    for (int g = 0; g + 1 < LEN(SKILL_GROUP_OFF); g++)
        for (int i = SKILL_GROUP_OFF[g]; i < SKILL_GROUP_OFF[g + 1]; i++) CHECK(obj_present(SKILL_GROUP_OBJS[i]));
    for (int i = 0; i < LEN(SKILL_LOOT); i++) CHECK(SKILL_LOOT[i].obj == SKILL_NONE16 || obj_present(SKILL_LOOT[i].obj));
    for (int i = 0; i < LEN(SKILL_LOOT); i++) CHECK(SKILL_LOOT[i].num >= 1 && SKILL_LOOT[i].num <= SKILL_LOOT[i].den);
}

static void test_world_join(const OsrsWorldStatic* w) {
    CHECK(osrs_world_content_hash(w) == SKILL_WORLD_CONTENT_HASH);
    CHECK(w->header->cache_hash == SKILL_CACHE_HASH);
    for (int i = 0; i < SKILL_NODE_COUNT; i++) {
        const SkillNode* n = &SKILL_NODES[i];
        CHECK(n->placement < w->loc_count);
        CHECK(i == 0 || SKILL_NODES[i - 1].placement < n->placement || (SKILL_NODES[i - 1].placement == n->placement && SKILL_NODES[i - 1].row < n->row));
        CHECK(target_has(SKILL_ROWS[n->row].target, w->loc_def_cache_id[w->locs[n->placement].def]));
    }
    for (int i = 0; i < SKILL_SPOT_COUNT; i++) {
        const SkillNode* s = &SKILL_SPOTS[i];
        CHECK(s->placement < w->npc_spawn_count);
        CHECK(target_has(SKILL_ROWS[s->row].target, w->npc_spawns[s->placement].npc));
    }
}

static int find_out(SkillRowKind kind, uint16_t obj) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == kind && SKILL_ROWS[r].out_count && SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == obj) return r;
    return -1;
}

static int find_in(SkillRowKind kind, uint16_t obj) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == kind && SKILL_ROWS[r].in_count && SKILL_IO[SKILL_ROWS[r].io_first].obj == obj) return r;
    return -1;
}

static int find_target(SkillRowKind kind, uint32_t id) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == kind && SKILL_ROWS[r].target != SKILL_NONE16 && target_has(SKILL_ROWS[r].target, id)) return r;
    return -1;
}

static int find_target_out(SkillRowKind kind, uint32_t id, uint16_t obj) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind == kind && row->target != SKILL_NONE16 && target_has(row->target, id) && row->out_count &&
            SKILL_IO[row->io_first + row->in_count].obj == obj)
            return r;
    }
    return -1;
}

typedef struct {
    const char* source;
    int row;
    int level, xp_tenths, low, high;
} Spot;

static void check_spot(const Spot* s) {
    if (s->row < 0) {
        fprintf(stderr, "FAIL spot %s: row not found\n", s->source);
        failures++;
        return;
    }
    const SkillRow* r = &SKILL_ROWS[s->row];
    if (r->level != s->level || (int)r->xp_tenths != s->xp_tenths || r->low != s->low || r->high != s->high) {
        fprintf(stderr, "FAIL spot %s: level %d xp %u low %d high %d\n", s->source, r->level, r->xp_tenths, r->low, r->high);
        failures++;
    }
}

static const SkillTier* tier_of(int row, uint16_t tool_obj, uint8_t cond) {
    const SkillRow* r = &SKILL_ROWS[row];
    for (int i = 0; i < r->tier_count; i++) {
        const SkillTier* t = &SKILL_TIERS[r->tier_first + i];
        if (t->cond != cond) continue;
        if (t->group == SKILL_NONE16) return t;
        for (int k = SKILL_GROUP_OFF[t->group]; k < SKILL_GROUP_OFF[t->group + 1]; k++)
            if (SKILL_GROUP_OBJS[k] == tool_obj) return t;
    }
    return NULL;
}

enum {
    OBJ_LOGS = 1511, OBJ_OAK_LOGS = 1521, OBJ_YEW_LOGS = 1515, OBJ_MAGIC_LOGS = 1513, OBJ_IRON_ORE = 440, OBJ_COAL = 453,
    OBJ_RUNITE_ORE = 451, OBJ_RAW_LOBSTER = 377, OBJ_LOBSTER = 379, OBJ_BURNT_LOBSTER = 381, OBJ_RAW_SHARK = 383,
    OBJ_RAW_SHRIMPS = 317, OBJ_RAW_ANCHOVIES = 321, OBJ_BONES = 526, OBJ_BIG_BONES = 532, OBJ_DRAGON_BONES = 536,
    OBJ_AIR_RUNE = 556, OBJ_FIRE_RUNE = 554, OBJ_LAW_RUNE = 563, OBJ_NATURE_RUNE = 561, OBJ_STEEL_PLATEBODY = 1119,
    OBJ_IRON_BAR = 2351, OBJ_ATTACK_POTION3 = 121, OBJ_ARROW_SHAFT = 52, OBJ_GUAM_SEED = 5291,
    OBJ_BRONZE_AXE = 1351, OBJ_DRAGON_AXE = 6739, OBJ_CRYSTAL_AXE = 23673, OBJ_HARPOON = 311, OBJ_DRAGON_HARPOON = 21028,
    OBJ_BRONZE_PICKAXE = 1265, OBJ_RUNE_PICKAXE = 1275, OBJ_DRAGON_PICKAXE = 11920, OBJ_GAUNTLETS = 775, OBJ_THREAD = 1734,
};
enum { LOC_OAK = 10820, LOC_YEW = 10822, LOC_TEA_STALL = 635, LOC_CHEST_10 = 11735, LOC_GNOME_LOG = 23145, LOC_CHAOS_ALTAR = 411 };
enum { NPC_MAN = 3106, NPC_CRIMSON_SWIFT = 5549, NPC_CAGE_HARPOON = 1510, NPC_SMALL_NET = 1514 };
enum { LOC_BAKERY_STALL = 11730, LOC_GNOME_BRANCH_UP = 23559, LOC_GNOME_BRANCH_DOWN = 23560, LOC_BARBARIAN_WALL = 1948 };
enum { NPC_ANAIRE = 9076, NPC_MASTER_FARMER = 5730, NPC_GREY_CHINCHOMPA = 2910, NPC_BLACK_CHINCHOMPA = 2912 };

static void test_wiki_spots(void) {
    int high_alch = -1, varrock = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_SPELL || SKILL_SPELL[row->aux].book == SKILL_NONE8) continue;
        if (row->level == 55 && row->ticks == 5 && row->in_count == 2) high_alch = r;
        if (row->level == 25 && SKILL_SPELL[row->aux].type == SKILL_SPELL_TELEPORT) varrock = r;
    }
    const Spot spots[] = {
        {"wiki Oak tree: level 15, 37.5 xp", find_target(SKILL_ROW_GATHER_LOC, LOC_OAK), 15, 375, 0, 0},
        {"wiki Yew tree: level 60, 175 xp", find_target(SKILL_ROW_GATHER_LOC, LOC_YEW), 60, 1750, 0, 0},
        {"wiki Tree: level 1, 25 xp", find_out(SKILL_ROW_GATHER_LOC, OBJ_LOGS), 1, 250, 0, 0},
        {"wiki Magic tree: level 75, 250 xp", find_out(SKILL_ROW_GATHER_LOC, OBJ_MAGIC_LOGS), 75, 2500, 0, 0},
        {"wiki Iron rocks: level 15, 35 xp, 96/350", find_out(SKILL_ROW_GATHER_LOC, OBJ_IRON_ORE), 15, 350, 96, 350},
        {"wiki Coal rocks: level 30, 50 xp, 16/100", find_out(SKILL_ROW_GATHER_LOC, OBJ_COAL), 30, 500, 16, 100},
        {"wiki Runite rocks: level 85, 125 xp, 1/18", find_out(SKILL_ROW_GATHER_LOC, OBJ_RUNITE_ORE), 85, 1250, 1, 18},
        {"wiki Raw lobster: level 40, 90 xp, 6/95", find_target_out(SKILL_ROW_GATHER_NPC, NPC_CAGE_HARPOON, OBJ_RAW_LOBSTER), 40, 900, 6, 95},
        {"wiki Raw shrimps: level 1, 10 xp, 48/256", find_target_out(SKILL_ROW_GATHER_NPC, NPC_SMALL_NET, OBJ_RAW_SHRIMPS), 1, 100, 48, 256},
        {"wiki Raw anchovies: level 15, 40 xp, 24/128", find_target_out(SKILL_ROW_GATHER_NPC, NPC_SMALL_NET, OBJ_RAW_ANCHOVIES), 15, 400, 24, 128},
        {"wiki Raw shark: level 76, 110 xp", find_out(SKILL_ROW_GATHER_NPC, OBJ_RAW_SHARK), 76, 1100, 0, 0},
        {"wiki Lobster: level 40, 120 xp", find_out(SKILL_ROW_PRODUCE, OBJ_LOBSTER), 40, 1200, 0, 0},
        {"wiki Steel platebody: level 48, 187.5 xp", find_out(SKILL_ROW_PRODUCE, OBJ_STEEL_PLATEBODY), 48, 1875, 0, 0},
        {"wiki Iron bar: level 15, 12.5 xp, 50% at a furnace", find_out(SKILL_ROW_PRODUCE, OBJ_IRON_BAR), 15, 125, 127, 127},
        {"wiki Attack potion: level 3, 25 xp", find_out(SKILL_ROW_PRODUCE, OBJ_ATTACK_POTION3), 3, 250, 0, 0},
        {"wiki Arrow shaft: level 1, 5 xp from logs", find_out(SKILL_ROW_PRODUCE, OBJ_ARROW_SHAFT), 1, 50, 0, 0},
        {"wiki Firemaking: logs level 1, 40 xp, 64/512", find_in(SKILL_ROW_FIREMAKING, OBJ_LOGS), 1, 400, 64, 512},
        {"wiki Firemaking: oak logs level 15, 60 xp", find_in(SKILL_ROW_FIREMAKING, OBJ_OAK_LOGS), 15, 600, 64, 512},
        {"wiki Firemaking: yew logs level 60, 202.5 xp", find_in(SKILL_ROW_FIREMAKING, OBJ_YEW_LOGS), 60, 2025, 64, 512},
        {"wiki Man: pickpocket level 1, 8 xp, 180/240", find_target(SKILL_ROW_PICKPOCKET, NPC_MAN), 1, 80, 180, 240},
        {"wiki Tea stall: level 5, 16 xp", find_target(SKILL_ROW_STALL, LOC_TEA_STALL), 5, 160, 0, 0},
        {"wiki Chest (10 coins): level 13, 7.8 xp", find_target(SKILL_ROW_CHEST, LOC_CHEST_10), 13, 78, 0, 0},
        {"wiki Gnome Stronghold Agility Course: log balance 10 xp", find_target(SKILL_ROW_OBSTACLE, LOC_GNOME_LOG), 1, 100, 0, 0},
        {"wiki Bones: 4.5 xp", find_in(SKILL_ROW_BURY, OBJ_BONES), 1, 45, 0, 0},
        {"wiki Big bones: 15 xp", find_in(SKILL_ROW_BURY, OBJ_BIG_BONES), 1, 150, 0, 0},
        {"wiki Dragon bones: 72 xp", find_in(SKILL_ROW_BURY, OBJ_DRAGON_BONES), 1, 720, 0, 0},
        {"wiki Air rune: level 1, 5 xp", find_out(SKILL_ROW_RUNECRAFT, OBJ_AIR_RUNE), 1, 50, 0, 0},
        {"wiki Nature rune: level 44, 9 xp", find_out(SKILL_ROW_RUNECRAFT, OBJ_NATURE_RUNE), 44, 90, 0, 0},
        {"wiki High Level Alchemy: level 55, 65 xp", high_alch, 55, 650, 0, 0},
        {"wiki Varrock Teleport: level 25, 35 xp", varrock, 25, 350, 0, 0},
        {"wiki Crimson swift: level 1, 34 xp, 100/420", find_target(SKILL_ROW_TRAP, NPC_CRIMSON_SWIFT), 1, 340, 100, 420},
        {"wiki Guam leaf (plant): level 9, 11 xp planting", find_in(SKILL_ROW_PLANT, OBJ_GUAM_SEED), 9, 110, 0, 0},
    };
    for (int i = 0; i < LEN(spots); i++) check_spot(&spots[i]);

    int oak = find_target(SKILL_ROW_GATHER_LOC, LOC_OAK);
    CHECK(oak >= 0);
    if (oak >= 0) {
        const SkillTier* bronze = tier_of(oak, OBJ_BRONZE_AXE, SKILL_TIER_TOOL);
        const SkillTier* crystal = tier_of(oak, OBJ_CRYSTAL_AXE, SKILL_TIER_TOOL);
        CHECK(bronze && bronze->low == 32 && bronze->high == 100 && bronze->interval == 4);
        CHECK(crystal && crystal->low == 125 && crystal->high == 400);
        const SkillGather* g = &SKILL_GATHER[SKILL_ROWS[oak].aux];
        CHECK(g->deplete == SKILL_DEPLETE_TIMER && g->despawn_ticks == 45 && g->respawn_lo == 14 && g->respawn_hi == 14);
    }
    int yew = find_target(SKILL_ROW_GATHER_LOC, LOC_YEW);
    if (yew >= 0) {
        const SkillTier* dragon = tier_of(yew, OBJ_DRAGON_AXE, SKILL_TIER_TOOL);
        CHECK(dragon && dragon->low == 15 && dragon->high == 47 && dragon->level == 61);
        CHECK(SKILL_GATHER[SKILL_ROWS[yew].aux].despawn_ticks == 190 && SKILL_GATHER[SKILL_ROWS[yew].aux].respawn_lo == 99);
    }
    int iron = find_out(SKILL_ROW_GATHER_LOC, OBJ_IRON_ORE);
    if (iron >= 0) {
        const SkillTier* bronze = tier_of(iron, OBJ_BRONZE_PICKAXE, SKILL_TIER_TOOL);
        const SkillTier* rune = tier_of(iron, OBJ_RUNE_PICKAXE, SKILL_TIER_TOOL);
        const SkillTier* dragon = tier_of(iron, OBJ_DRAGON_PICKAXE, SKILL_TIER_TOOL);
        CHECK(bronze && bronze->interval == 8 && rune && rune->interval == 3 && dragon && dragon->interval == 3 && dragon->fast_den == 6);
        const SkillGather* g = &SKILL_GATHER[SKILL_ROWS[iron].aux];
        CHECK(g->respawn_lo == 9 && g->clue_base == 741600 && g->gem_preroll == 1);
    }
    int shark = find_out(SKILL_ROW_GATHER_NPC, OBJ_RAW_SHARK);
    if (shark >= 0) {
        const SkillTier* h = tier_of(shark, OBJ_HARPOON, SKILL_TIER_TOOL);
        const SkillTier* d = tier_of(shark, OBJ_DRAGON_HARPOON, SKILL_TIER_TOOL);
        CHECK(h && h->low == 3 && h->high == 40 && d && d->low == 3 && d->high == 48);
    }
    int lobster = find_out(SKILL_ROW_PRODUCE, OBJ_LOBSTER);
    if (lobster >= 0) {
        const SkillTier* fire = tier_of(lobster, 0, SKILL_TIER_FIRE);
        const SkillTier* gauntlets = tier_of(lobster, 0, SKILL_TIER_GAUNTLETS | SKILL_TIER_RANGE);
        CHECK(fire && fire->low == 38 && fire->high == 332);
        CHECK(gauntlets && gauntlets->low == 55 && gauntlets->high == 368);
        CHECK(SKILL_ROWS[lobster].ticks == 4 && SKILL_ROWS[lobster].fail_obj == OBJ_BURNT_LOBSTER);
        CHECK(SKILL_ROWS[lobster].facility_mask & SKILL_FACILITY_FIRE && SKILL_ROWS[lobster].facility_mask & SKILL_FACILITY_RANGE);
    }
    int platebody = find_out(SKILL_ROW_PRODUCE, OBJ_STEEL_PLATEBODY);
    if (platebody >= 0) {
        CHECK(SKILL_ROWS[platebody].in_count == 1 && SKILL_IO[SKILL_ROWS[platebody].io_first].qty_min == 5);
        CHECK(SKILL_ROWS[platebody].facility_mask == SKILL_FACILITY_ANVIL && SKILL_ROWS[platebody].req_count == 1);
    }
    int shafts = find_out(SKILL_ROW_PRODUCE, OBJ_ARROW_SHAFT);
    if (shafts >= 0) {
        const SkillRow* r = &SKILL_ROWS[shafts];
        CHECK(SKILL_IO[r->io_first + r->in_count].obj == OBJ_ARROW_SHAFT && SKILL_IO[r->io_first + r->in_count].qty_min == 15);
        CHECK(r->first_ticks == 2 && r->ticks == 3);
    }
    if (high_alch >= 0) {
        const SkillRow* r = &SKILL_ROWS[high_alch];
        int nat = 0, fire = 0;
        for (int i = 0; i < r->in_count; i++) {
            const SkillIo* io = &SKILL_IO[r->io_first + i];
            nat += io->obj == OBJ_NATURE_RUNE ? (int)io->qty_min : 0;
            fire += io->obj == OBJ_FIRE_RUNE ? (int)io->qty_min : 0;
        }
        CHECK(nat == 1 && fire == 5);
    }
    if (varrock >= 0) {
        const SkillSpell* s = &SKILL_SPELL[SKILL_ROWS[varrock].aux];
        CHECK(s->dest_count >= 1 && SKILL_DEST[s->dest_first] == osrs_world_pack_tile(3213, 3424, 0));
        CHECK(SKILL_ROWS[varrock].ticks == 4);
    }
    int man = find_target(SKILL_ROW_PICKPOCKET, NPC_MAN);
    if (man >= 0) {
        const SkillThieve* t = &SKILL_THIEVE[SKILL_ROWS[man].aux];
        CHECK(t->damage_min == 1 && t->damage_max == 1 && t->stun_ticks == 8 && SKILL_ROWS[man].ticks == SKILL_PICKPOCKET_TICKS);
    }
    int guam = find_in(SKILL_ROW_PLANT, OBJ_GUAM_SEED);
    if (guam >= 0) CHECK(SKILL_CROP[SKILL_ROWS[guam].aux].stages == 4 && SKILL_CROP[SKILL_ROWS[guam].aux].cycle_minutes == 20 &&
                         SKILL_CROP[SKILL_ROWS[guam].aux].disease_128 == 27);
    for (int i = 0; i < LEN(SKILL_ALTARS); i++) CHECK(SKILL_ALTARS[i].loc != LOC_CHAOS_ALTAR || SKILL_ALTARS[i].xp_percent == 350);
    int gem_weight = 0;
    for (int i = 0; i < LEN(SKILL_GEM_TABLE); i++) gem_weight += SKILL_GEM_TABLE[i].weight;
    CHECK(gem_weight == 128 && SKILL_GEM_PREROLL_DEN == 256);
    int thread_rows = 0;
    for (int i = 0; i < LEN(SKILL_IO); i++) thread_rows += SKILL_IO[i].obj == OBJ_THREAD && SKILL_IO[i].flags == SKILL_IO_FRACTION && SKILL_IO[i].qty_max == 5;
    CHECK(thread_rows > 0);
}

static double exclusive_weight(const SkillThieve* t, int* tertiary) {
    double sum = 0;
    *tertiary = 0;
    for (int i = t->loot_first; i < t->loot_first + t->loot_count; i++) {
        const SkillLoot* l = &SKILL_LOOT[i];
        *tertiary += (l->flags & SKILL_LOOT_TERTIARY) != 0;
        if (l->num != l->den && !(l->flags & SKILL_LOOT_TERTIARY)) sum += (double)l->num / l->den;
    }
    return sum;
}

/* Every steal has loot and one exclusive table. Wiki Bakery stall: bread 1/4 + cake 13/20 + chocolate slice 1/10 = 1.
   Wiki Elf (Thieving): 128/128 main table, crystal shard and teleport seed separate, 6s stun, damage 5. Wiki Master
   Farmer: damage 3, 5s stun = the 8-tick standard. Wiki chinchompa chart: grey 6/268, black -78/228. */
static void test_thieving_hunter(void) {
    int tertiary;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_PICKPOCKET && row->kind != SKILL_ROW_STALL && row->kind != SKILL_ROW_CHEST) continue;
        const SkillThieve* t = &SKILL_THIEVE[row->aux];
        CHECK(t->loot_count > 0 && exclusive_weight(t, &tertiary) <= 1.0 + 1.0 / 256);
        CHECK(row->kind == SKILL_ROW_PICKPOCKET ? t->stun_ticks > 0 && t->damage_min <= t->damage_max : t->stun_ticks == 0);
    }
    int bakery = find_target(SKILL_ROW_STALL, LOC_BAKERY_STALL);
    CHECK(bakery >= 0);
    if (bakery >= 0) CHECK(fabs(exclusive_weight(&SKILL_THIEVE[SKILL_ROWS[bakery].aux], &tertiary) - 1.0) < 1e-9);
    int elf = find_target(SKILL_ROW_PICKPOCKET, NPC_ANAIRE);
    CHECK(elf >= 0);
    if (elf >= 0) {
        const SkillThieve* t = &SKILL_THIEVE[SKILL_ROWS[elf].aux];
        CHECK(fabs(exclusive_weight(t, &tertiary) - 1.0) < 1e-9 && tertiary == 2);
        CHECK(t->stun_ticks == 10 && t->damage_min == 5 && t->damage_max == 5);
    }
    /* The two Pollnivneach entries share a wiki page, but never a loot roll or an NPC op. */
    for (uint32_t npc = 734; npc <= 737; npc++) {
        int row = find_target(SKILL_ROW_PICKPOCKET, npc);
        CHECK(row >= 0);
        if (row < 0) continue;
        const SkillThieve* t = &SKILL_THIEVE[SKILL_ROWS[row].aux];
        CHECK(SKILL_ROWS[row].level == (npc < 736 ? 55 : 45));
        CHECK(t->loot_count == 1 && SKILL_LOOT[t->loot_first].obj == (npc < 736 ? 22532 : 22529));
        int bound = 0;
        for (int i = 0; i < LEN(SKILL_NPC_OPS); i++)
            bound += SKILL_NPC_OPS[i].npc == npc && SKILL_NPC_OPS[i].slot == 3 && SKILL_NPC_OPS[i].row == row;
        CHECK(bound == 1);
    }
    int farmer = find_target(SKILL_ROW_PICKPOCKET, NPC_MASTER_FARMER);
    CHECK(farmer >= 0);
    if (farmer >= 0) CHECK(SKILL_THIEVE[SKILL_ROWS[farmer].aux].stun_ticks == SKILL_PICKPOCKET_STUN_TICKS && SKILL_THIEVE[SKILL_ROWS[farmer].aux].damage_max == 3);
    int grey = find_target(SKILL_ROW_TRAP, NPC_GREY_CHINCHOMPA), black = find_target(SKILL_ROW_TRAP, NPC_BLACK_CHINCHOMPA);
    CHECK(grey >= 0 && black >= 0);
    if (grey >= 0) CHECK(SKILL_ROWS[grey].low == 6 && SKILL_ROWS[grey].high == 268);
    if (black >= 0) CHECK(SKILL_ROWS[black].low == -78 && SKILL_ROWS[black].high == 228);
}

static int course_of_loc(uint32_t loc, int* first, int* count) {
    for (int c = 0; c < LEN(SKILL_COURSES); c++)
        for (int r = SKILL_COURSES[c].row_first; r < SKILL_COURSES[c].row_first + SKILL_COURSES[c].row_count; r++)
            if (target_has(SKILL_ROWS[r].target, loc)) {
                *first = SKILL_COURSES[c].row_first;
                *count = SKILL_COURSES[c].row_count;
                return 1;
            }
    return 0;
}

static int step_target(int first, int count, int step) {
    for (int r = first; r < first + count; r++)
        if (SKILL_OBSTACLE[SKILL_ROWS[r].aux].step == step) return SKILL_ROWS[r].target;
    return -1;
}

/* Wiki Tree branch (Gnome Stronghold Agility Course): step 3 climbs up 23559, step 5 climbs down 23560/23561.
   Wiki Crumbling wall (Barbarian Outpost Agility Course): one loc id 1948 for steps 6, 7 and 8. */
static void test_course_targets(void) {
    int first, count;
    CHECK(course_of_loc(LOC_GNOME_BRANCH_UP, &first, &count));
    int up = step_target(first, count, 3), down = step_target(first, count, 5);
    CHECK(up >= 0 && down >= 0 && up != down && target_has(up, LOC_GNOME_BRANCH_UP) && target_has(down, LOC_GNOME_BRANCH_DOWN));
    CHECK(course_of_loc(LOC_BARBARIAN_WALL, &first, &count));
    int w6 = step_target(first, count, 6);
    CHECK(w6 >= 0 && w6 == step_target(first, count, 7) && w6 == step_target(first, count, 8));
}

/* Draynor Village Rooftop Course experience table: 5, 8, 7, 7, 10, 4, 79 xp in order. */
static void test_course_order(void) {
    static const int draynor[] = {50, 80, 70, 70, 100, 40, 790};
    int found = 0;
    for (int c = 0; c < LEN(SKILL_COURSES); c++) {
        const SkillCourse* course = &SKILL_COURSES[c];
        if (course->row_count != LEN(draynor) || SKILL_ROWS[course->row_first].xp_tenths != 50) continue;
        int ok = 1;
        for (int s = 0; s < LEN(draynor); s++) ok &= (int)SKILL_ROWS[course->row_first + s].xp_tenths == draynor[s];
        found += ok;
    }
    CHECK(found == 1);
}

int main(void) {
    OsrsWorldStatic w = osrs_world_open(osrs_world_bin_path());
    test_indices();
    test_world_join(&w);
    test_wiki_spots();
    test_course_order();
    test_thieving_hunter();
    test_course_targets();
    osrs_world_close(&w);
    printf("test_skill_data: %d rows, %d nodes, %d spots, %s\n", SKILL_ROW_COUNT, SKILL_NODE_COUNT, SKILL_SPOT_COUNT,
        failures ? "FAIL" : "PASS");
    return failures != 0;
}
