/* Skill interpreter contract on the real world.bin (OSRS_WORLD_BIN).
   Sources: wiki Skilling success rate (formula, integer form, Boosts over 99), Iron rocks (96/350, 5.4 s respawn),
   Lobster (38/332, stop burning at 74 on a fire or range), Amethyst crystals (-18/10); rsmod/OR Woodcutting.kt (attempt
   arms actionDelay + 3, roll when equal, re-arm +3 on the expired tick: a roll every 4 ticks; treeDespawnTick: swing
   credited next tick, -1 per idle tick, the despawn check reads the count before the credit), OR Mining.kt (attempt +3),
   wiki Pickaxe (bronze 8 .. rune 3, dragon 1/6 of 2), LC saltfish.rs2 (first fishing roll 4 ticks after the first op),
   wiki Tick manipulation (fishing is a 5-tick action; herb tar sets the skilling timer to 3 when it is not positive:
   3-tick fishing and 3-tick mining with an adamant pickaxe; 2-tick Fishing: a roll needs the spot op'd two ticks running),
   wiki Forestry (+1 invisible level per player at the tree up to +10), wiki Woodcutting Mechanics (oak despawn 45, respawn
   14), LC firemaking.rs2 (first roll 3 after the attempt, retries every 4, fire 100-199 ticks, ashes 2 ticks before it
   goes out for 100, push W/E/S/N), wiki Firemaking (64/512, 100% at 43), wiki Druidic Ritual (Herblore), OR
   CookingEvents.kt canUseRange (Lumbridge range needs Cook's Assistant) and cookInstant (one item, no menu), wiki Iron
   bar (50% at a furnace), wiki Arrow shaft (15 per log), cache dump.obj [logs] op4=Light, [unidentified_guam] iop1=Clean, wiki Tanner
   (prices per tanner, tanning.tsv). */
#include <math.h>

#include "ocean/osrs/tests/world_skill_fixture.h"
#include "ocean/osrs/world/world_life.h"

static int failures;
#define CHECK(c) ((c) ? (void)0 : (void)(fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c), failures++))

#define LUM_X 3222u
#define LUM_Y 3218u

static const OsrsWorldStatic* S;
static WskIndex* IX;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];
static OsrsQuestVars QV_OPEN;

static void open_gates(World* w) {
    for (uint32_t a = 0; a < w->agent_count; a++) *w->agents[a].quest = QV_OPEN;
}

/* Agents are maxed in combat so aggressive NPCs at the nodes (Al Kharid scorpions) leave them alone (wiki Aggressiveness). */
static World* mk(uint64_t seed, uint32_t agents, int open) {
    World* w = world_create(S, seed, agents);
    wsk_world_attach(w, IX);
    for (uint32_t a = 0; a < agents; a++)
        for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&w->agents[a].p, (OsrsSkill)k, 99);
    if (open) open_gates(w);
    return w;
}

static void drop(World* w) {
    wsk_world_detach(w);
    world_destroy(w);
}

static void step(World* w) {
    world_step(w, SC, IN);
    wsk_world_tick(w);
    memset(IN, 0, sizeof(IN));
}

static void give(World* w, uint32_t a, const char* name, uint32_t n) { CHECK(w_inv_add(w, a, fx_obj(name), n)); }
static void lvl(World* w, uint32_t a, OsrsSkill s, int l) { world_skill_set_level(&w->agents[a].p, s, l); }
static uint32_t held(const World* w, uint32_t a, const char* name) { return w_inv_count(w, a, fx_obj(name)); }
static int loc_live(const World* w, WorldLoc l) { return world_loc_find(w, l.tile, l.def, l.shape_angle).src != WORLD_NONE32; }

static void use_held(World* w, uint32_t a, const char* x, const char* y) {
    IN[a].inv_op = WORLD_INV_USE, IN[a].inv_slot = (uint8_t)fx_slot(w, a, fx_obj(x)), IN[a].inv_target = (uint8_t)fx_slot(w, a, fx_obj(y));
}

static void choose(uint32_t a, uint32_t index, uint32_t count) { IN[a].modal_op = 1, IN[a].modal_slot = (uint16_t)index, IN[a].modal_value = count; }

static double sigma_ok(double hits, double trials, double p, double k) {
    double sd = sqrt(trials * p * (1 - p));
    return fabs(hits - trials * p) <= k * sd + 1;
}

/* ---- pure rules ---- */

static void test_threshold(void) {
    CHECK(wsk_threshold(96, 350, 15) == 133);
    CHECK(wsk_threshold(38, 332, 73) == 255 && wsk_threshold(38, 332, 74) == 256);
    CHECK(wsk_threshold(-18, 10, 92) == 9 && wsk_threshold(-18, 10, 1) == 0);
    CHECK(wsk_threshold(64, 512, 43) == 256 && wsk_threshold(64, 512, 1) == 65);
    CHECK(wsk_threshold(127, 127, 50) == 128);
    for (int L = 1; L <= 120; L++) {
        double exact = floor(48.0 * (99 - L) / 98 + 256.0 * (L - 1) / 98 + 0.5) + 1;
        CHECK(wsk_threshold(48, 256, L) == (exact > 256 ? 256 : (int)exact));
    }
    WorldPlayer p = {0};
    p.current[OSRS_SKILL_WOODCUTTING] = 105;
    CHECK(wsk_roll_level(&p, OSRS_SKILL_WOODCUTTING, 3) == 102);
}

/* OR treeDespawnTick replayed tick by tick: the controller ticks before players, swings set lastCut. */
typedef struct {
    int exists, active;
    uint32_t last_cut, created;
} RefTree;

static int ref_swing(RefTree* t, uint32_t now) {
    if (!t->exists) {
        *t = (RefTree){1, 0, now, now};
        return 0;
    }
    t->last_cut = now;
    return t->active;
}

static void ref_tick(RefTree* t, uint32_t now) {
    if (!t->exists || t->created >= now) return;
    t->active += t->last_cut == now - 1 ? 1 : -1;
    if (t->active <= 0) t->exists = 0;
}

static void test_forestry_controller(void) {
    for (uint32_t seed = 1; seed <= 200; seed++) {
        RefTree ref = {0};
        WskTree lazy = {0};
        for (uint32_t now = 1; now < 2000; now++) {
            ref_tick(&ref, now);
            uint64_t r = world_mix64(seed * 7919u + now);
            uint32_t phase = (now / (50 + seed % 40)) & 1;
            int swing = phase ? (r & 7) == 0 : (r & 7) != 0;
            if (!swing) continue;
            int a = ref_swing(&ref, now), b = wsk_tree_advance(&lazy, now);
            CHECK(a == b);
            if (a != b) return;
        }
    }
    WskTree t = {0};
    CHECK(wsk_tree_choppers(&t, 10) == 0 && wsk_tree_choppers(&t, 10) == 0);
    CHECK(wsk_tree_choppers(&t, 11) == 1 && wsk_tree_choppers(&t, 11) == 1);
    CHECK(wsk_tree_choppers(&t, 13) == 0);
}

/* ---- woodcutting ---- */

static void test_woodcutting(void) {
    World* w = mk(11, 1, 0);
    int oak = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("oak_logs"), OSRS_OBJ_NONE);
    const SkillGather* g = &SKILL_GATHER[SKILL_ROWS[oak].aux];
    CHECK(g->deplete == SKILL_DEPLETE_TIMER && g->despawn_ticks == 45);
    lvl(w, 0, OSRS_SKILL_WOODCUTTING, 99);
    give(w, 0, "rune_axe", 1);
    WorldLoc tree = fx_nearest_node(w, 0, oak, LUM_X, LUM_Y);
    IN[0] = fx_click_loc(tree, IX->def_gather_op[tree.def]);
    step(w);
    uint32_t t0 = w->tick, fall = 0, last_roll = 0;
    int rolls = 0, spacing_ok = 1;
    for (int i = 0; i < 400 && !fall; i++) {
        step(w);
        uint32_t r = w->skill->agents[0].last_roll_tick;
        if (r == w->tick) {
            if (!rolls) CHECK(r == t0 + 3);
            if (rolls && r - last_roll != 4) spacing_ok = 0;
            last_roll = r, rolls++;
        }
        if (!loc_live(w, tree)) fall = w->tick;
        if (held(w, 0, "oak_logs") > 20) w_inv_del(w, 0, fx_obj("oak_logs"), 20);
    }
    CHECK(spacing_ok && rolls > 5);
    CHECK(fall >= t0 + 46);
    CHECK(w->skill->agents[0].last_roll_tick == fall);
    for (int i = 0; i < 13; i++) {
        step(w);
        CHECK(!loc_live(w, tree));
    }
    step(w);
    CHECK(loc_live(w, tree) && w->tick == fall + g->respawn_lo);
    printf("woodcutting: oak first roll t0+3, %d rolls 4 apart, fell at t0+%u (despawn 45), back after %u ticks\n", rolls, fall - t0, g->respawn_lo);
    drop(w);
}

/* Success per roll against the wiki curve of the best tier at a fixed level (+1 Forestry level for a solo chopper on a
   timed tree), re-clicking the nearest node while it stands; xp/h is per tick spent. */
static void gather_rate(const char* what, const char* product, const char* tool, OsrsSkill skill, int level, uint32_t x, uint32_t y) {
    World* w = mk(81, 1, 0);
    int r = fx_row(SKILL_ROW_GATHER_LOC, fx_obj(product), OSRS_OBJ_NONE);
    const SkillRow* row = &SKILL_ROWS[r];
    lvl(w, 0, skill, level);
    give(w, 0, tool, 1);
    WorldLoc node = fx_nearest_node(w, 0, r, x, y);
    int boost = SKILL_GATHER[row->aux].deplete == SKILL_DEPLETE_TIMER;
    const SkillTier* t = &SKILL_TIERS[row->tier_first + wsk_best_tier(w, 0, row, 0, level, level + boost)];
    double p = wsk_threshold(t->low, t->high, level + boost) / 256.0;
    uint32_t rolls = 0, hits = 0, ticks = 6000;
    for (uint32_t i = 0; i < ticks; i++) {
        if (w->agents[0].ix.kind == WORLD_TARGET_NONE && loc_live(w, node)) IN[0] = fx_click_loc(node, IX->def_gather_op[node.def]);
        step(w);
        lvl(w, 0, skill, level);
        rolls += w->skill->agents[0].last_roll_tick == w->tick;
        hits += held(w, 0, product);
        w_inv_del(w, 0, fx_obj(product), 28);
    }
    CHECK(rolls > 100 && sigma_ok(hits, rolls, p, 4));
    printf("%s at %d with %s: %u rolls, success %.3f vs wiki curve %.3f (%d/%d at L%d), %.0f xp/h counting respawn waits\n", what, level, tool, rolls,
           (double)hits / rolls, p, t->low, t->high, level + boost, hits * row->xp_tenths / 10.0 * 6000.0 / ticks);
    drop(w);
}

/* ---- mining ---- */

static void mine_gaps(const char* pick, int level, uint32_t expect_gap) {
    int iron = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("iron_ore"), OSRS_OBJ_NONE);
    int checked = 0, ok = 1;
    for (uint64_t seed = 1; seed < 400 && checked < 30; seed++) {
        World* w = mk(seed, 1, 1);
        lvl(w, 0, OSRS_SKILL_MINING, level);
        give(w, 0, pick, 1);
        WorldLoc rock = fx_nearest_node(w, 0, iron, 3295, 3310);
        IN[0] = fx_click_loc(rock, IX->def_gather_op[rock.def]);
        step(w);
        uint32_t t0 = w->tick, rolls[8];
        int n = 0;
        for (int i = 0; i < 40 && n < 2 && loc_live(w, rock); i++) {
            step(w);
            if (w->skill->agents[0].last_roll_tick == w->tick) rolls[n++] = w->tick;
        }
        if (n == 2) {
            if (rolls[0] != t0 + 3) ok = 0;
            if (rolls[1] - rolls[0] != expect_gap) ok = 0;
            checked++;
        }
        drop(w);
    }
    CHECK(ok && checked >= 10);
    printf("mining: %s first roll t0+%u, next %u later (%d samples)\n", pick, expect_gap - 1, expect_gap, checked);
}

static void test_mining_reclick_cadence(void) {
    int copper = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("copper_ore"), OSRS_OBJ_NONE);
    World* w = mk(19, 1, 1);
    WorldLoc r1 = fx_nearest_node(w, 0, copper, 3228, 3148), r2 = {.src = WORLD_NONE32};
    uint32_t sx = 0, sy = 0;
    for (uint32_t i = 0; i < SKILL_NODE_COUNT && !sx; i++) {
        if (SKILL_NODES[i].row != copper || SKILL_NODES[i].placement == r1.src) continue;
        WorldLoc l = fx_static_loc(S, SKILL_NODES[i].placement);
        if (fx_cheb(l.tile, osrs_world_tile_x(r1.tile), osrs_world_tile_y(r1.tile)) > 2) continue;
        int x1 = (int)osrs_world_tile_x(r1.tile), y1 = (int)osrs_world_tile_y(r1.tile);
        int x2 = (int)osrs_world_tile_x(l.tile), y2 = (int)osrs_world_tile_y(l.tile);
        for (int dx = -1; dx <= 1 && !sx; dx++)
            for (int dy = -1; dy <= 1 && !sx; dy++) {
                if (abs(dx) + abs(dy) != 1) continue;
                int x = x1 + dx, y = y1 + dy;
                if (abs(x - x2) + abs(y - y2) == 1 && !(osrs_world_walk_flags(world_flags(w, (uint32_t)x, (uint32_t)y, 0)) & COLLISION_BLOCKED))
                    sx = (uint32_t)x, sy = (uint32_t)y, r2 = l;
            }
    }
    CHECK(sx && r2.src != WORLD_NONE32);
    lvl(w, 0, OSRS_SKILL_MINING, 99);
    give(w, 0, "bronze_pickaxe", 1);
    world_agent_place(w, 0, sx, sy, 0);
    uint32_t ores[4], n = 0, prev = 0;
    for (int i = 0; i < 60 && n < 2; i++) {
        WorldLoc tgt = loc_live(w, r1) ? r1 : r2;
        if (loc_live(w, tgt)) IN[0] = fx_click_loc(tgt, IX->def_gather_op[tgt.def]);
        step(w);
        uint32_t cur = held(w, 0, "copper_ore");
        if (cur > prev) ores[n++] = w->tick, prev = cur;
    }
    CHECK(n == 2 && ores[1] - ores[0] >= 8);
    drop(w);

    w = mk(19, 1, 1);
    lvl(w, 0, OSRS_SKILL_MINING, 99);
    give(w, 0, "rune_pickaxe", 1);
    world_agent_place(w, 0, sx, sy, 0);
    n = 0, prev = 0;
    for (int i = 0; i < 40 && n < 2; i++) {
        WorldLoc tgt = loc_live(w, r1) ? r1 : r2;
        if (loc_live(w, tgt)) IN[0] = fx_click_loc(tgt, IX->def_gather_op[tgt.def]);
        step(w);
        uint32_t cur = held(w, 0, "copper_ore");
        if (cur > prev) ores[n++] = w->tick, prev = cur;
    }
    CHECK(n == 2 && ores[1] - ores[0] == 3);
    drop(w);

    /* Low-level bronze miss -> immediate swap to adjacent rock must honor bronze's 8-tick pickaxe cooldown (Mining.kt:133). */
    int miss_swaps = 0, miss_ok = 1;
    for (uint32_t seed = 101; seed < 120 && miss_swaps < 5; seed++) {
        w = mk(seed, 1, 1);
        lvl(w, 0, OSRS_SKILL_MINING, 1);
        give(w, 0, "bronze_pickaxe", 1);
        world_agent_place(w, 0, sx, sy, 0);
        uint32_t t_miss = 0, t_next = 0;
        for (int i = 0; i < 30 && !t_next; i++) {
            WorldLoc tgt = t_miss ? r2 : r1;
            if (!t_miss && i == 0) IN[0] = fx_click_loc(tgt, IX->def_gather_op[tgt.def]);
            else if (t_miss && w->tick == t_miss) IN[0] = fx_click_loc(r2, IX->def_gather_op[r2.def]);
            step(w);
            if (w->skill->agents[0].last_roll_tick != w->tick) continue;
            if (!t_miss) {
                if (held(w, 0, "copper_ore") != 0 || !loc_live(w, r1)) break;
                t_miss = w->tick;
            } else {
                t_next = w->tick;
            }
        }
        if (t_miss && t_next) {
            if (t_next - t_miss != 8) miss_ok = 0;
            miss_swaps++;
        }
        drop(w);
    }
    CHECK(miss_ok && miss_swaps >= 5);
}

static void test_mining(void) {
    mine_gaps("bronze_pickaxe", 15, 8);
    mine_gaps("adamant_pickaxe", 31, 4);
    mine_gaps("rune_pickaxe", 41, 3);
    int iron = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("iron_ore"), OSRS_OBJ_NONE);
    CHECK(SKILL_GATHER[SKILL_ROWS[iron].aux].respawn_lo == 9 && SKILL_GATHER[SKILL_ROWS[iron].aux].respawn_hi == 9);
    World* w = mk(5, 1, 0);
    lvl(w, 0, OSRS_SKILL_MINING, 99);
    give(w, 0, "rune_pickaxe", 1);
    WorldLoc rock = fx_nearest_node(w, 0, iron, 3295, 3310);
    IN[0] = fx_click_loc(rock, IX->def_gather_op[rock.def]);
    uint32_t gone = 0;
    for (int i = 0; i < 60 && !gone; i++) {
        step(w);
        if (!loc_live(w, rock)) gone = w->tick;
    }
    CHECK(gone && held(w, 0, "iron_ore") == 1);
    while (!loc_live(w, rock)) step(w);
    CHECK(w->tick == gone + 9);
    drop(w);
}

/* Amethyst depletes after 2..3 ores of the rock, however many agents mine it (OR Mining.kt deplete_mechanic 2). */
static void test_counted_rock(void) {
    int am = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("amethyst"), OSRS_OBJ_NONE);
    int ok = 1;
    for (uint64_t seed = 1; seed <= 8; seed++) {
        World* w = mk(seed, 2, 0);
        WorldLoc rock = {.src = WORLD_NONE32};
        for (uint32_t a = 0; a < 2; a++) {
            lvl(w, a, OSRS_SKILL_MINING, 99);
            give(w, a, "dragon_pickaxe", 1);
            rock = fx_nearest_node(w, a, am, 3020, 9705);
        }
        for (int i = 0; i < 4000 && loc_live(w, rock); i++) {
            for (uint32_t a = 0; a < 2; a++)
                if (w->agents[a].ix.kind == WORLD_TARGET_NONE) IN[a] = fx_click_loc(rock, IX->def_gather_op[rock.def]);
            step(w);
        }
        uint32_t ores = held(w, 0, "amethyst") + held(w, 1, "amethyst");
        ok &= !loc_live(w, rock) && ores >= 2 && ores <= 3;
        drop(w);
    }
    CHECK(ok);
    printf("amethyst: two agents on one rock deplete it after 2..3 ores together (8 seeds)\n");
}

/* 3-tick mining: herb tar on the tick after a failed roll plus a re-click: the next roll 3 ticks after the failed one
   with an adamant pickaxe (4 without). */
static void test_mining_tick_manipulation(void) {
    int iron = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("iron_ore"), OSRS_OBJ_NONE);
    int checked = 0, ok = 1;
    for (uint64_t seed = 1; seed < 400 && checked < 20; seed++) {
        World* w = mk(seed, 1, 1);
        lvl(w, 0, OSRS_SKILL_MINING, 31);
        lvl(w, 0, OSRS_SKILL_HERBLORE, 19);
        give(w, 0, "adamant_pickaxe", 1);
        give(w, 0, "guam_leaf", 1);
        give(w, 0, "swamp_tar", 15);
        give(w, 0, "pestle_and_mortar", 1);
        WorldLoc rock = fx_nearest_node(w, 0, iron, 3295, 3310);
        IN[0] = fx_click_loc(rock, IX->def_gather_op[rock.def]);
        uint32_t first = 0, second = 0;
        for (int i = 0; i < 30 && !second; i++) {
            if (first && w->tick == first) {
                use_held(w, 0, "guam_leaf", "swamp_tar");
                IN[0].click = WORLD_CLICK_LOC, IN[0].tile = rock.tile, IN[0].type = rock.def, IN[0].shape_angle = rock.shape_angle;
                IN[0].op = IX->def_gather_op[rock.def];
            }
            step(w);
            if (w->skill->agents[0].last_roll_tick != w->tick) continue;
            if (!loc_live(w, rock)) break;
            if (!first) first = w->tick;
            else second = w->tick;
        }
        if (second) {
            if (second - first != 3) ok = 0;
            if (held(w, 0, "guam_leaf") != 1 || held(w, 0, "swamp_tar") != 15) ok = 0;
            checked++;
        }
        drop(w);
    }
    CHECK(ok && checked >= 5);
    printf("mining: 3-tick with herb tar, adamant pickaxe roll gap 3 (%d samples), herb and tar kept\n", checked);
}

/* ---- fishing ---- */

typedef struct {
    int rolls, catches;
    uint32_t first_gap, max_gap, min_gap;
} FishRun;

static FishRun fish(uint64_t seed, int tar, int ticks, int level) {
    World* w = mk(seed, 1, 1);
    int salmon = fx_row(SKILL_ROW_GATHER_NPC, fx_obj("raw_salmon"), OSRS_OBJ_NONE);
    uint8_t op = fx_npc_op(salmon);
    uint32_t spot = fx_nearest_spot(S, salmon, 3239, 3244);
    lvl(w, 0, OSRS_SKILL_FISHING, level);
    lvl(w, 0, OSRS_SKILL_HERBLORE, 19);
    give(w, 0, "fly_fishing_rod", 1);
    give(w, 0, "feather", 100000);
    give(w, 0, "guam_leaf", 1);
    give(w, 0, "swamp_tar", 15);
    give(w, 0, "pestle_and_mortar", 1);
    world_agent_place(w, 0, osrs_world_tile_x(S->npc_spawns[spot].tile), osrs_world_tile_y(S->npc_spawns[spot].tile) + 3, 0);
    CHECK(fx_stand_by_npc(w, 0, spot));
    IN[0] = fx_click_npc(w, spot, op);
    step(w);
    uint32_t t0 = w->tick, last = 0;
    FishRun run = {0, 0, 0, 0, 1000};
    uint32_t feathers = held(w, 0, "feather");
    for (int i = 0; i < ticks; i++) {
        if (w->agents[0].ix.kind == WORLD_TARGET_NONE) {
            if (!fx_stand_by_npc(w, 0, spot)) break;
            IN[0] = fx_click_npc(w, spot, op);
        } else if (tar && last && w->tick == last) {
            use_held(w, 0, "guam_leaf", "swamp_tar");
            IN[0].click = WORLD_CLICK_NPC, IN[0].handle = spot, IN[0].type = (uint16_t)world_npc_spawn(w, spot)->npc, IN[0].op = op;
        }
        step(w);
        if (w->skill->agents[0].last_roll_tick == w->tick) {
            if (!run.rolls) run.first_gap = w->tick - t0;
            else {
                uint32_t gap = w->tick - last;
                if (gap > run.max_gap) run.max_gap = gap;
                if (gap < run.min_gap) run.min_gap = gap;
            }
            last = w->tick;
            run.rolls++;
        }
        run.catches += (int)(held(w, 0, "raw_salmon") + held(w, 0, "raw_trout"));
        w_inv_del(w, 0, fx_obj("raw_salmon"), 28), w_inv_del(w, 0, fx_obj("raw_trout"), 28);
    }
    CHECK(feathers - held(w, 0, "feather") == (uint32_t)run.catches);
    CHECK(held(w, 0, "guam_leaf") == 1 && held(w, 0, "swamp_tar") == 15);
    drop(w);
    return run;
}

static void test_fishing(void) {
    FishRun plain = fish(21, 0, 300, 50);
    CHECK(plain.first_gap == 4);
    CHECK(plain.min_gap == 5);
    FishRun three = fish(22, 1, 300, 50);
    CHECK(three.min_gap == 3);
    CHECK(three.rolls * 10 >= plain.rolls * 15);
    printf("fishing: first roll t0+%u, plain every %u (%d rolls / 300 ticks), herb tar every %u (%d rolls)\n", plain.first_gap, plain.min_gap,
           plain.rolls, three.min_gap, three.rolls);
    int salmon = fx_row(SKILL_ROW_GATHER_NPC, fx_obj("raw_salmon"), OSRS_OBJ_NONE);
    int trout = fx_row(SKILL_ROW_GATHER_NPC, fx_obj("raw_trout"), OSRS_OBJ_NONE);
    FishRun hour = fish(23, 0, 6000, 50);
    double ps = wsk_threshold(SKILL_ROWS[salmon].low, SKILL_ROWS[salmon].high, 50) / 256.0;
    double pt = wsk_threshold(SKILL_ROWS[trout].low, SKILL_ROWS[trout].high, 50) / 256.0;
    double p = ps + (1 - ps) * pt;
    CHECK(sigma_ok(hour.catches, hour.rolls, p, 4));
    double xp_roll = (ps * SKILL_ROWS[salmon].xp_tenths + (1 - ps) * pt * SKILL_ROWS[trout].xp_tenths) / 10.0;
    printf("fishing xp/h at 50 fly fishing: %d rolls in 6000 ticks (cycle 5 gives 1200, spot moves cost the rest), catch %.3f vs wiki-curve %.3f, "
           "%.0f xp/h at 5 ticks/roll\n", hour.rolls, (double)hour.catches / hour.rolls, p, 1200 * xp_roll);
}

/* The karambwanji spot refuses below Fishing 5, shrimp included; each karambwanji catch is floor(level / 5) + 1 fish (wiki Raw karambwanji
   catches by level), shrimp one at a time. */
static void test_karambwanji(void) {
    World* w = mk(24, 1, 1);
    int row = fx_row(SKILL_ROW_GATHER_NPC, fx_obj("tbwt_raw_karambwanji"), OSRS_OBJ_NONE);
    uint8_t op = fx_npc_op(row);
    uint32_t spot = fx_nearest_spot(S, row, 2790, 3020);
    lvl(w, 0, OSRS_SKILL_FISHING, 4);
    give(w, 0, "net", 1);
    world_agent_place(w, 0, osrs_world_tile_x(S->npc_spawns[spot].tile), osrs_world_tile_y(S->npc_spawns[spot].tile) + 3, 0);
    CHECK(fx_stand_by_npc(w, 0, spot));
    uint32_t xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_FISHING];
    IN[0] = fx_click_npc(w, spot, op);
    for (int i = 0; i < 60; i++) step(w);
    CHECK(!held(w, 0, "tbwt_raw_karambwanji") && !held(w, 0, "raw_shrimp") && w->agents[0].p.xp_tenths[OSRS_SKILL_FISHING] == xp0);
    lvl(w, 0, OSRS_SKILL_FISHING, 23);
    CHECK(fx_stand_by_npc(w, 0, spot));
    IN[0] = fx_click_npc(w, spot, op);
    int catches = 0;
    uint32_t before = 0;
    for (int i = 0; i < 600; i++) {
        if (w->agents[0].ix.kind == WORLD_TARGET_NONE) {
            if (!fx_stand_by_npc(w, 0, spot)) break;
            IN[0] = fx_click_npc(w, spot, op);
        }
        step(w);
        uint32_t now = held(w, 0, "tbwt_raw_karambwanji");
        if (now != before) CHECK(now - before == 5), catches++, before = now;
        w_inv_del(w, 0, fx_obj("raw_shrimp"), 28);
    }
    CHECK(catches > 10);
    printf("karambwanji at Fishing 23: %d catches of 5 in 600 ticks\n", catches);
    drop(w);
}

/* Spots move and stop the fisher. */
static void test_spot_moves(void) {
    World* w = mk(31, 1, 0);
    int salmon = fx_row(SKILL_ROW_GATHER_NPC, fx_obj("raw_salmon"), OSRS_OBJ_NONE);
    uint32_t spot = fx_nearest_spot(S, salmon, 3239, 3244);
    lvl(w, 0, OSRS_SKILL_FISHING, 50);
    give(w, 0, "fly_fishing_rod", 1);
    give(w, 0, "feather", 100000);
    world_agent_place(w, 0, osrs_world_tile_x(S->npc_spawns[spot].tile), osrs_world_tile_y(S->npc_spawns[spot].tile) + 3, 0);
    CHECK(fx_stand_by_npc(w, 0, spot));
    IN[0] = fx_click_npc(w, spot, fx_npc_op(salmon));
    uint16_t x0 = w->npcs[spot].x, y0 = w->npcs[spot].y;
    uint32_t moved = 0;
    for (int i = 0; i < 600 && !moved; i++) {
        step(w);
        w_inv_del(w, 0, fx_obj("raw_salmon"), 28), w_inv_del(w, 0, fx_obj("raw_trout"), 28);
        if (w->npcs[spot].x != x0 || w->npcs[spot].y != y0) moved = w->tick;
    }
    CHECK(moved >= SKILL_FISHING_SPOT_MOVE_LO && moved <= SKILL_FISHING_SPOT_MOVE_HI + 1);
    CHECK(w->agents[0].ix.kind == WORLD_TARGET_NONE);
    uint16_t x1 = w->npcs[spot].x, y1 = w->npcs[spot].y;
    for (int i = 0; i < 100; i++) step(w);
    CHECK(w->npcs[spot].x == x1 && w->npcs[spot].y == y1);
    printf("fishing spot moved at tick %u (%u,%u)->(%u,%u), fisher stopped\n", moved, x0, y0, x1, y1);
    drop(w);
}

/* ---- production ---- */

/* Raw karambwan before Tinsay's lesson cooks into poison karambwan or burns (wiki Poison karambwan); the gated thorough cook is not offered. */
static void test_poison_karambwan(void) {
    World* w = mk(43, 1, 0);
    lvl(w, 0, OSRS_SKILL_COOKING, 1);
    give(w, 0, "tbwt_raw_karambwan", 3);
    WorldLoc range = fx_nearest_facility(w, 0, SKILL_FACILITY_RANGE, SKILL_FACILITY_RANGE_LUMBRIDGE, LUM_X, LUM_Y, 160);
    int poison = fx_row(SKILL_ROW_PRODUCE, fx_obj("tbwt_poorly_cooked_karambwan"), fx_obj("tbwt_raw_karambwan"));
    IN[0] = fx_click_loc(range, WORLD_OP_USE);
    IN[0].inv_slot = 0;
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE && w->skill->agents[0].menu_n == 1 && w->skill->agents[0].menu[0] == poison);
    choose(0, 0, WSK_MAKE_ALL);
    for (int i = 0; i < 30; i++) step(w);
    CHECK(held(w, 0, "tbwt_poorly_cooked_karambwan") + held(w, 0, "tbwt_burnt_karambwan") == 3 && !held(w, 0, "tbwt_raw_karambwan"));
    printf("poison karambwan at Cooking 1: %u of 3, the rest burnt\n", held(w, 0, "tbwt_poorly_cooked_karambwan"));
    drop(w);
}

/* All three products display as "Karambwan paste", but only one can poison a spear. */
static void test_karambwan_paste(void) {
    static const char* const grinds[][2] = {
        {"tbwt_raw_karambwan", "tbwt_raw_karambwan_paste"},
        {"tbwt_poorly_cooked_karambwan", "tbwt_poisonous_karambwan_paste"},
        {"tbwt_cooked_karambwan", "tbwt_cooked_karambwan_paste"},
    };
    for (size_t i = 0; i < sizeof(grinds) / sizeof(grinds[0]); i++) {
        World* w = mk(43, 1, 0);
        give(w, 0, "pestle_and_mortar", 1);
        give(w, 0, grinds[i][0], 1);
        use_held(w, 0, "pestle_and_mortar", grinds[i][0]);
        step(w);
        CHECK(!held(w, 0, grinds[i][0]) && held(w, 0, grinds[i][1]) == 1);
        CHECK(held(w, 0, "pestle_and_mortar") == 1);
        drop(w);
    }
}

static void test_cooking(void) {
    World* w = mk(41, 1, 0);
    lvl(w, 0, OSRS_SKILL_COOKING, 1);
    give(w, 0, "raw_shrimp", 3);
    WorldLoc range = fx_nearest_facility(w, 0, SKILL_FACILITY_RANGE, SKILL_FACILITY_RANGE_LUMBRIDGE, LUM_X, LUM_Y, 160);
    int shrimp = fx_row(SKILL_ROW_PRODUCE, fx_obj("shrimp"), fx_obj("raw_shrimp"));
    IN[0] = fx_click_loc(range, WORLD_OP_USE);
    IN[0].inv_slot = 0;
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE && w->skill->agents[0].menu_n == 1 && w->skill->agents[0].menu[0] == shrimp);
    choose(0, 0, WSK_MAKE_ALL);
    step(w);
    uint32_t t0 = w->tick, done[3];
    int n = 0;
    for (int i = 0; i < 20; i++) {
        step(w);
        if (w->skill->agents[0].last_roll_tick == w->tick) done[n++] = w->tick;
    }
    CHECK(n == 3 && done[0] == t0 + SKILL_ROWS[shrimp].first_ticks && done[1] - done[0] == SKILL_ROWS[shrimp].ticks && done[2] - done[1] == SKILL_ROWS[shrimp].ticks);
    CHECK(held(w, 0, "shrimp") + held(w, 0, "burnt_shrimp") == 3 && !held(w, 0, "raw_shrimp"));
    CHECK(w->agents[0].p.xp_tenths[OSRS_SKILL_COOKING] == SKILL_ROWS[shrimp].xp_tenths * held(w, 0, "shrimp"));
    give(w, 0, "raw_shrimp", 1);
    IN[0] = fx_click_loc(range, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("raw_shrimp"));
    uint32_t cooked_before = held(w, 0, "shrimp") + held(w, 0, "burnt_shrimp");
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_NONE && w->agents[0].queue_n == 0 && !held(w, 0, "raw_shrimp"));
    CHECK(held(w, 0, "shrimp") + held(w, 0, "burnt_shrimp") == cooked_before + 1);
    give(w, 0, "raw_shrimp", 5);
    IN[0] = fx_click_loc(range, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("raw_shrimp"));
    step(w);
    choose(0, 0, WSK_MAKE_ALL);
    step(w);
    for (int i = 0; i < (int)SKILL_ROWS[shrimp].first_ticks; i++) step(w);
    CHECK(held(w, 0, "raw_shrimp") == 4);
    IN[0].click = WORLD_CLICK_WALK, IN[0].tile = osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, 0);
    for (int i = 0; i < 12; i++) step(w);
    CHECK(held(w, 0, "raw_shrimp") == 4);
    drop(w);

    w = mk(42, 1, 0);
    lvl(w, 0, OSRS_SKILL_COOKING, 40);
    WorldLoc lumb = fx_nearest_facility(w, 0, SKILL_FACILITY_RANGE_LUMBRIDGE, 0, LUM_X, LUM_Y, 64);
    give(w, 0, "raw_lobster", 2);
    IN[0] = fx_click_loc(lumb, WORLD_OP_USE);
    IN[0].inv_slot = 0;
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_NONE && w->skill->agents[0].menu_n == 0);
    for (int i = 0; i < 8; i++) step(w);
    CHECK(held(w, 0, "raw_lobster") == 2);
    open_gates(w);
    IN[0] = fx_click_loc(lumb, WORLD_OP_USE);
    IN[0].inv_slot = 0;
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE);
    choose(0, 0, WSK_MAKE_ALL);
    for (int i = 0; i < 12; i++) step(w);
    CHECK(held(w, 0, "raw_lobster") == 0);
    drop(w);

    w = mk(43, 1, 0);
    lvl(w, 0, OSRS_SKILL_COOKING, 40);
    range = fx_nearest_facility(w, 0, SKILL_FACILITY_RANGE, SKILL_FACILITY_RANGE_LUMBRIDGE | SKILL_FACILITY_RANGE_HOSIDIUS, LUM_X, LUM_Y, 160);
    int lobster = fx_row(SKILL_ROW_PRODUCE, fx_obj("lobster"), fx_obj("raw_lobster"));
    uint32_t cooked = 0, burnt = 0, start = w->tick;
    for (int batch = 0; batch < 80; batch++) {
        lvl(w, 0, OSRS_SKILL_COOKING, 40);
        give(w, 0, "raw_lobster", 27);
        IN[0] = fx_click_loc(range, WORLD_OP_USE);
        IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("raw_lobster"));
        step(w);
        choose(0, 0, WSK_MAKE_ALL);
        while (held(w, 0, "raw_lobster")) step(w);
        cooked += held(w, 0, "lobster"), burnt += held(w, 0, "burnt_lobster");
        w_inv_del(w, 0, fx_obj("lobster"), 28), w_inv_del(w, 0, fx_obj("burnt_lobster"), 28);
    }
    const SkillRow* lrow = &SKILL_ROWS[lobster];
    const SkillTier* bare = &SKILL_TIERS[lrow->tier_first + wsk_best_tier(w, 0, lrow, wsk_cook_conds(w, 0, SKILL_FACILITY_FIRE), 40, 40)];
    w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = fx_obj("gauntlets_of_cooking"), w->agents[0].worn.count[OSRS_WEARPOS_HANDS] = 1;
    const SkillTier* gl = &SKILL_TIERS[lrow->tier_first + wsk_best_tier(w, 0, lrow, wsk_cook_conds(w, 0, SKILL_FACILITY_FIRE), 40, 40)];
    CHECK(bare->low == 38 && bare->high == 332 && gl->low == 55 && gl->high == 368);
    w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = OSRS_OBJ_NONE, w->agents[0].worn.count[OSRS_WEARPOS_HANDS] = 0;
    double p = wsk_threshold(38, 332, 40) / 256.0;
    CHECK(cooked + burnt == 80 * 27 && sigma_ok(cooked, cooked + burnt, p, 4));
    double ticks = w->tick - start;
    printf("cooking: shrimps menu, first at +%u then every %u, interrupt keeps the rest; lobster at 40 on a range %.3f vs wiki 38/332 %.3f, "
           "%.0f xp/h without banking (wiki: 4 ticks per item)\n", SKILL_ROWS[shrimp].first_ticks, SKILL_ROWS[shrimp].ticks,
           (double)cooked / (cooked + burnt), p, cooked * 120.0 * 6000.0 / ticks);
    drop(w);
}

static void test_smithing(void) {
    World* w = mk(51, 1, 0);
    lvl(w, 0, OSRS_SKILL_SMITHING, 15);
    give(w, 0, "copper_ore", 5);
    give(w, 0, "tin_ore", 5);
    WorldLoc furnace = fx_nearest_facility(w, 0, SKILL_FACILITY_FURNACE, 0, 3275, 3186, 160);
    IN[0] = fx_click_loc(furnace, 1);
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE);
    choose(0, 0, WSK_MAKE_ALL);
    for (int i = 0; i < 40; i++) step(w);
    CHECK(held(w, 0, "bronze_bar") == 5 && !held(w, 0, "copper_ore") && !held(w, 0, "tin_ore"));
    give(w, 0, "iron_ore", 27 - 5);
    uint32_t xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SMITHING];
    IN[0] = fx_click_loc(furnace, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("iron_ore"));
    step(w);
    choose(0, 0, WSK_MAKE_ALL);
    for (int i = 0; i < 200; i++) step(w);
    uint32_t bars = held(w, 0, "iron_bar");
    CHECK(!held(w, 0, "iron_ore") && bars > 2 && bars < 20);
    CHECK(w->agents[0].p.xp_tenths[OSRS_SKILL_SMITHING] - xp0 == bars * 125);
    WorldLoc anvil = fx_nearest_facility(w, 0, SKILL_FACILITY_ANVIL, 0, 3188, 3426, 200);
    give(w, 0, "hammer", 1);
    IN[0] = fx_click_loc(anvil, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("bronze_bar"));
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE);
    int anvil_menu = w->skill->agents[0].menu_n;
    int dagger = fx_row(SKILL_ROW_PRODUCE, fx_obj("bronze_dagger"), OSRS_OBJ_NONE), k = -1;
    for (int i = 0; i < w->skill->agents[0].menu_n; i++)
        if (w->skill->agents[0].menu[i] == dagger) k = i;
    CHECK(k >= 0);
    choose(0, (uint32_t)k, 2);
    for (int i = 0; i < 20; i++) step(w);
    CHECK(held(w, 0, "bronze_dagger") == 2 && held(w, 0, "bronze_bar") == 3);
    int bronze = fx_row(SKILL_ROW_PRODUCE, fx_obj("bronze_bar"), OSRS_OBJ_NONE);
    CHECK(SKILL_ROWS[bronze].first_ticks == 4 && SKILL_ROWS[bronze].ticks == 4 && SKILL_ROWS[bronze].single_ticks == 5);

    w_inv_del(w, 0, fx_obj("bronze_bar"), 28);
    w_inv_del(w, 0, fx_obj("iron_bar"), 28);
    give(w, 0, "copper_ore", 1);
    give(w, 0, "tin_ore", 1);
    furnace = fx_nearest_facility(w, 0, SKILL_FACILITY_FURNACE, 0, 3275, 3186, 160);
    IN[0] = fx_click_loc(furnace, 1);
    step(w);
    uint32_t s0 = w->tick, single = 0;
    CHECK(w->agents[0].modal == WORLD_MODAL_NONE);
    for (int i = 0; i < 12 && !single; i++) {
        step(w);
        if (held(w, 0, "bronze_bar")) single = w->tick;
    }
    CHECK(single == s0 + SKILL_ROWS[bronze].single_ticks);
    printf("smithing: a single bronze bar at +%u (make-X first at +%u); bronze bars at a furnace, iron %u/22 (50%% fail, xp only on bars), anvil dagger x2 from a menu of %d\n", single - s0, SKILL_ROWS[bronze].first_ticks, bars, anvil_menu);
    lvl(w, 0, OSRS_SKILL_SMITHING, 40);
    uint32_t gold[2];
    for (int g = 0; g < 2; g++) {
        w_inv_del(w, 0, fx_obj("bronze_bar"), 28);
        if (g) w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = fx_obj("gauntlets_of_goldsmithing"), w->agents[0].worn.count[OSRS_WEARPOS_HANDS] = 1;
        give(w, 0, "gold_ore", 1);
        uint32_t g0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SMITHING];
        IN[0] = fx_click_loc(furnace, 1);
        for (int i = 0; i < 12 && !held(w, 0, "gold_bar"); i++) step(w);
        gold[g] = w->agents[0].p.xp_tenths[OSRS_SKILL_SMITHING] - g0;
        w_inv_del(w, 0, fx_obj("gold_bar"), 28);
    }
    printf("smithing: a gold bar %.1f xp, %.1f with goldsmith gauntlets (wiki 22.5, 56.2)\n", gold[0] / 10.0, gold[1] / 10.0);
    CHECK(gold[0] == 225 && gold[1] == 562);
    drop(w);
}

static void test_fletching_crafting_herblore(void) {
    World* w = mk(61, 1, 0);
    lvl(w, 0, OSRS_SKILL_FLETCHING, 99);
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    give(w, 0, "knife", 1);
    give(w, 0, "logs", 1);
    use_held(w, 0, "knife", "logs");
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE && w->skill->agents[0].menu_n > 1);
    int knife_menu = w->skill->agents[0].menu_n;
    int shaft = fx_row(SKILL_ROW_PRODUCE, fx_obj("arrow_shaft"), fx_obj("logs")), k = -1;
    for (int i = 0; i < w->skill->agents[0].menu_n; i++)
        if (w->skill->agents[0].menu[i] == shaft) k = i;
    CHECK(k >= 0);
    choose(0, (uint32_t)k, 1);
    for (int i = 0; i < 6; i++) step(w);
    CHECK(held(w, 0, "arrow_shaft") == 15 && !held(w, 0, "logs"));

    lvl(w, 0, OSRS_SKILL_CRAFTING, 20);
    give(w, 0, "chisel", 1);
    give(w, 0, "uncut_sapphire", 1);
    use_held(w, 0, "chisel", "uncut_sapphire");
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_NONE);
    for (int i = 0; i < 4; i++) step(w);
    CHECK(held(w, 0, "sapphire") == 1);

    lvl(w, 0, OSRS_SKILL_HERBLORE, 3);
    give(w, 0, "unidentified_guam", 1);
    IN[0].inv_op = WORLD_INV_OP, IN[0].inv_iop = 1, IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("unidentified_guam"));
    for (int i = 0; i < 3; i++) step(w);
    CHECK(held(w, 0, "unidentified_guam") == 1);
    open_gates(w);
    IN[0].inv_op = WORLD_INV_OP, IN[0].inv_iop = 1, IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("unidentified_guam"));
    for (int i = 0; i < 3; i++) step(w);
    CHECK(held(w, 0, "guam_leaf") == 1);
    give(w, 0, "vial_water", 1);
    use_held(w, 0, "guam_leaf", "vial_water");
    for (int i = 0; i < 4; i++) step(w);
    CHECK(held(w, 0, "guamvial") == 1 && !held(w, 0, "guam_leaf"));
    give(w, 0, "unidentified_guam", 5);
    IN[0].inv_op = WORLD_INV_OP, IN[0].inv_iop = 1, IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("unidentified_guam"));
    uint32_t cleans[5];
    int nc = 0;
    for (int i = 0; i < 20 && nc < 5; i++) {
        uint32_t before = held(w, 0, "guam_leaf");
        step(w);
        CHECK(w->agents[0].modal == WORLD_MODAL_NONE);
        if (held(w, 0, "guam_leaf") > before) cleans[nc++] = (uint32_t)i;
    }
    CHECK(nc == 5 && cleans[0] == 0 && !held(w, 0, "unidentified_guam"));
    for (int i = 1; i < nc; i++) CHECK(cleans[i] - cleans[i - 1] == SKILL_HERB_CLEAN_TICKS);
    printf("fletching: knife on logs menu of %d, arrow shafts x15; crafting: chisel on one uncut sapphire starts without a menu; "
           "herblore: Clean refused before Druidic Ritual, clean + unf after, Clean on 5 cleans all without a menu every 2 ticks\n", knife_menu);
    drop(w);
}

/** The spawn of a tanner whose Trade op leads to TAN row r's cascade, the nearest to (x, y). */
static uint32_t tanner_near(int r, int x, int y) {
    uint32_t pick = WORLD_NONE32;
    int best = 1 << 30;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        const SkillNpcOp* e = wsk_npc_op(S->npc_spawns[i].npc, fx_npc_op(r));
        int d = abs((int)osrs_world_tile_x(S->npc_spawns[i].tile) - x) + abs((int)osrs_world_tile_y(S->npc_spawns[i].tile) - y);
        if (e && r >= e->row && r < e->row + e->count && d < best) pick = i, best = d;
    }
    return pick;
}

/** Stands by tanner spawn n where it walks now and trades with it (op of row r), up to 6 ticks for the menu. */
static void trade_tanner(World* w, uint32_t n, int r) {
    CHECK(fx_stand_by_npc(w, 0, n));
    IN[0] = fx_click_npc(w, n, fx_npc_op(r));
    for (int i = 0; i < 6; i++) {
        step(w);
        if (w->agents[0].modal == WORLD_MODAL_MAKE || w->agents[0].message) break;
    }
}

/* wiki Tanner: Trade opens the tanning menu over the held hides; a make tans the whole count at once, 1 coin a leather and 3 a hard leather
   at Ellis, 2 a leather at Sbott; without the coins nothing is tanned, without a hide the menu does not open. */
/** Every SKILL_ROW_GATES row refuses with its inputs held until its unlock opens; Broader Fletching opens the broad arrow and bolt rows. */
static void test_recipe_gates(void) {
    World* w = mk(17, 1, 1);
    WorldAgent* a = &w->agents[0];
    int broader = 0;
    for (int k = 0; k < SKILL_ROW_GATE_COUNT; k++) {
        const SkillRowGate* g = &SKILL_ROW_GATES[k];
        const SkillRow* row = &SKILL_ROWS[g->row];
        osrs_obj_inv_clear(&a->inv);
        world_skill_set_level(&a->p, (OsrsSkill)row->skill, 99);
        for (int i = 0; i < row->in_count; i++) w_inv_add(w, 0, SKILL_IO[row->io_first + i].obj, SKILL_IO[row->io_first + i].qty_min);
        a->slayer.unlocks = 0;
        CHECK(wsk_refusal(w, 0, g->row, row->facility_mask) == WORLD_MSG_NOTHING_INTERESTING);
        if (g->kind != SKILL_GATE_BROADER) continue;
        a->slayer.unlocks = 1ull << WORLD_SLAYER_UNLOCK_BROADER;
        CHECK(wsk_refusal(w, 0, g->row, row->facility_mask) != WORLD_MSG_NOTHING_INTERESTING);
        broader++;
    }
    printf("  %d gated recipe rows, %d opened by Broader Fletching\n", SKILL_ROW_GATE_COUNT, broader);
    CHECK(broader >= 10);
    drop(w);
}

static void test_tanning(void) {
    World* w = mk(81, 1, 0);
    int soft = fx_row(SKILL_ROW_TAN, fx_obj("leather"), fx_obj("cow_hide")), hard = fx_row(SKILL_ROW_TAN, fx_obj("hard_leather"), fx_obj("cow_hide"));
    uint32_t ellis = tanner_near(soft, 3274, 3192);
    CHECK(ellis != WORLD_NONE32);
    trade_tanner(w, ellis, soft);
    CHECK(w->agents[0].modal == WORLD_MODAL_NONE && w->agents[0].message == WORLD_MSG_NOTHING_INTERESTING);
    give(w, 0, "cow_hide", 3);
    give(w, 0, "coins", 6);
    trade_tanner(w, ellis, soft);
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE && w->skill->agents[0].menu_n == 2);
    int k = w->skill->agents[0].menu[0] == soft ? 0 : 1;
    choose(0, (uint32_t)k, 2);
    step(w);
    CHECK(held(w, 0, "leather") == 2 && held(w, 0, "cow_hide") == 1 && held(w, 0, "coins") == 4 && w->agents[0].modal == WORLD_MODAL_NONE);
    trade_tanner(w, ellis, soft);
    choose(0, w->skill->agents[0].menu[0] == hard ? 0 : 1, WSK_MAKE_ALL);
    step(w);
    CHECK(held(w, 0, "hard_leather") == 1 && !held(w, 0, "cow_hide") && held(w, 0, "coins") == 1);
    give(w, 0, "cow_hide", 1);
    w_inv_del(w, 0, fx_obj("coins"), 1);
    trade_tanner(w, ellis, soft);
    choose(0, 0, 1);
    step(w);
    CHECK(held(w, 0, "cow_hide") == 1 && held(w, 0, "leather") == 2);
    int sbott_soft = -1;
    for (int r = soft + 1; r < SKILL_ROW_COUNT && sbott_soft < 0; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_TAN && SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == fx_obj("leather") &&
            SKILL_IO[SKILL_ROWS[r].io_first + 1].qty_min == 2)
            sbott_soft = r;
    uint32_t sbott = tanner_near(sbott_soft, 3488, 3500);
    CHECK(sbott != WORLD_NONE32);
    give(w, 0, "coins", 2);
    trade_tanner(w, sbott, sbott_soft);
    choose(0, w->skill->agents[0].menu[0] == sbott_soft ? 0 : 1, 1);
    step(w);
    CHECK(held(w, 0, "leather") == 3 && !held(w, 0, "coins"));
    printf("tanning: Ellis soft 1 gp and hard 3 gp a hide, Sbott soft 2 gp, all at once from the menu, nothing without coins or hides\n");
    drop(w);
}

static void craft_leather(World* w, int row, uint32_t count) {
    use_held(w, 0, "needle", "leather");
    step(w);
    int k = -1;
    for (int i = 0; i < w->skill->agents[0].menu_n; i++)
        if (w->skill->agents[0].menu[i] == row) k = i;
    CHECK(w->agents[0].modal == WORLD_MODAL_MAKE && k >= 0);
    choose(0, (uint32_t)k, count);
    for (int i = 0; i < 40; i++) step(w);
}

/* wiki Thread: a reel goes after 5 crafts, a use per action whatever leather it takes; the uses spent are an account var (LC perm varp
   thread_used) kept across logins. */
static void test_thread(void) {
    World* w = mk(83, 1, 0);
    lvl(w, 0, OSRS_SKILL_CRAFTING, 20);
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    give(w, 0, "needle", 1);
    give(w, 0, "thread", 2);
    give(w, 0, "leather", 12);
    int gloves = fx_row(SKILL_ROW_PRODUCE, fx_obj("leather_gloves"), fx_obj("leather"));
    craft_leather(w, gloves, 7);
    CHECK(held(w, 0, "leather_gloves") == 7 && held(w, 0, "thread") == 1 && w->agents[0].cold->thread_used == 2);
    WorldBank bank = {0};
    WorldAccount acct = world_account_snapshot(w, 0, &bank);
    w->agents[0].cold->thread_used = 0;
    world_account_login(w, 0, &acct, &bank);
    CHECK(w->agents[0].cold->thread_used == 2);
    craft_leather(w, gloves, WSK_MAKE_ALL);
    CHECK(held(w, 0, "leather_gloves") == 10 && !held(w, 0, "thread") && held(w, 0, "leather") == 2 && !w->agents[0].cold->thread_used);
    printf("thread: 7 gloves from 2 reels leave 1 reel with 2 uses spent, kept over a login; make All stops after the reel's 3 uses left\n");
    drop(w);
}

static void test_firemaking(void) {
    World* w = mk(71, 1, 0);
    lvl(w, 0, OSRS_SKILL_FIREMAKING, 50);
    uint32_t px = 0, py = 0;
    for (int r = 0; r < 20 && !px; r++)
        for (int dx = -r; dx <= r && !px; dx++)
            for (int dy = -r; dy <= r && !px; dy++) {
                uint32_t cx = LUM_X + (uint32_t)dx, cy = LUM_Y + (uint32_t)dy;
                if (fx_open(w, cx, cy, 0) && fx_open(w, cx - 1, cy, 0) && (world_step_mask(w, cx, cy, 0) & world_step_bit(-1, 0))) px = cx, py = cy;
            }
    CHECK(px != 0);
    world_agent_place(w, 0, px, py, 0);
    give(w, 0, "tinderbox", 1);
    give(w, 0, "logs", 1);
    uint32_t x = (uint32_t)w->agents[0].p.x, y = (uint32_t)w->agents[0].p.y, tile = osrs_world_pack_tile(x, y, 0);
    use_held(w, 0, "tinderbox", "logs");
    step(w);
    uint32_t t0 = w->tick;
    CHECK(!held(w, 0, "logs") && world_obj_find(w, tile, fx_obj("logs"), 0) != WORLD_NONE16);
    WorldLoc fire = {0};
    uint32_t lit = 0;
    for (int i = 0; i < 10 && !lit; i++) {
        step(w);
        WorldLoc f = world_loc_find(w, tile, IX->fire_def, IX->fire_shape_angle);
        if (f.src != WORLD_NONE32) lit = w->tick, fire = f;
    }
    CHECK(lit == t0 + 3);
    CHECK(w->agents[0].p.x == (int)x - 1 && w->agents[0].p.y == (int)y);
    CHECK(world_obj_find(w, tile, fx_obj("logs"), 0) == WORLD_NONE16);
    CHECK(w->agents[0].p.xp_tenths[OSRS_SKILL_FIREMAKING] - OSRS_XP_TENTHS_FOR_LEVEL[50] == SKILL_ROWS[wsk_fire_row(IX, fx_obj("logs"))].xp_tenths);
    world_agent_place(w, 0, x, y, 0);
    give(w, 0, "logs", 1);
    use_held(w, 0, "tinderbox", "logs");
    step(w);
    CHECK(held(w, 0, "logs") == 1);
    uint32_t out = 0, ashes = 0;
    for (int i = 0; i < 260 && !out; i++) {
        step(w);
        if (!ashes && world_obj_find(w, tile, fx_obj("ashes"), 0) != WORLD_NONE16) ashes = w->tick;
        if (world_loc_find(w, tile, fire.def, fire.shape_angle).src == WORLD_NONE32) out = w->tick;
    }
    CHECK(out >= lit + SKILL_FIRE_LIFETIME_LO && out <= lit + SKILL_FIRE_LIFETIME_HI && ashes == out - 2);
    CHECK(wsk_threshold(SKILL_ROWS[wsk_fire_row(IX, fx_obj("red_logs"))].low, SKILL_ROWS[wsk_fire_row(IX, fx_obj("red_logs"))].high, 1) == 256);
    CHECK(wsk_threshold(SKILL_ROWS[wsk_fire_row(IX, fx_obj("logs"))].low, SKILL_ROWS[wsk_fire_row(IX, fx_obj("logs"))].high, 1) == 65);
    CHECK((wsk_area_flags(2464, 3040, 0) & SKILL_AREA_NO_FIRE) && !(wsk_area_flags(2464, 3040, 1) & SKILL_AREA_NO_FIRE));
    CHECK(!wsk_area_flags((int)LUM_X, (int)LUM_Y, 0) && (wsk_area_flags(3127, 3400, 0) & SKILL_AREA_NO_FIRE));
    uint32_t jx = 0, jy = 0;
    for (uint32_t cx = 2440; cx < 2490 && !jx; cx++)
        for (uint32_t cy = 3015; cy < 3065 && !jx; cy++)
            if (fx_open(w, cx, cy, 0) && !world_tile_has_loc(w, osrs_world_pack_tile(cx, cy, 0))) jx = cx, jy = cy;
    CHECK(jx != 0);
    world_agent_place(w, 0, jx, jy, 0);
    give(w, 0, "logs", 1);
    uint32_t fm0 = w->agents[0].p.xp_tenths[OSRS_SKILL_FIREMAKING];
    use_held(w, 0, "tinderbox", "logs");
    for (int i = 0; i < 6; i++) step(w);
    CHECK(held(w, 0, "logs") == 2 && w->agents[0].p.xp_tenths[OSRS_SKILL_FIREMAKING] == fm0);
    printf("firemaking: logs dropped and lit at t0+3, pushed west, no second fire on the lit tile, fire for %u ticks, ashes at -2\n", out - lit);
    drop(w);
}

/* wiki Bird nest: 1/256 per log on non-basic trees, onto a tile next to the cutter; wiki Tree Trivia: regular trees drop
   none. Nests are counted by their despawn tick (each new one is later than the last). */
static uint32_t nests_dropped(const char* product, const char* axe, int level, uint32_t x, uint32_t y, uint32_t ticks, uint32_t* logs) {
    World* w = mk(91, 1, 0);
    int r = fx_row(SKILL_ROW_GATHER_LOC, fx_obj(product), OSRS_OBJ_NONE);
    lvl(w, 0, OSRS_SKILL_WOODCUTTING, level);
    give(w, 0, axe, 1);
    WorldLoc tree = fx_nearest_node(w, 0, r, x, y);
    uint32_t nests = 0, last = 0, adjacent = 1;
    *logs = 0;
    for (uint32_t t = 0; t < ticks; t++) {
        if (w->agents[0].ix.kind == WORLD_TARGET_NONE && loc_live(w, tree)) IN[0] = fx_click_loc(tree, IX->def_gather_op[tree.def]);
        step(w);
        *logs += held(w, 0, product);
        w_inv_del(w, 0, fx_obj(product), 28);
        for (uint32_t i = 0; i < w->obj_used; i++) {
            const WorldObj* o = &w->objs[i];
            if (!o->count || o->despawn_tick <= last) continue;
            int nest = 0;
            for (size_t k = 0; k < sizeof(SKILL_NEST_TABLE) / sizeof(SKILL_NEST_TABLE[0]); k++) nest |= o->obj == SKILL_NEST_TABLE[k].obj;
            if (!nest) continue;
            nests++, last = o->despawn_tick;
            adjacent &= fx_cheb(o->tile, (uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y) == 1 && o->owner == 0;
        }
    }
    CHECK(adjacent);
    drop(w);
    return nests;
}

static void test_nests(void) {
    uint32_t logs, regular_logs;
    uint32_t nests = nests_dropped("willow_logs", "dragon_axe", 99, 3087, 3235, 30000, &logs);
    CHECK(logs > 2000 && sigma_ok(nests, logs, 1.0 / SKILL_BIRD_NEST_DEN, 4));
    uint32_t none = nests_dropped("logs", "dragon_axe", 99, LUM_X, LUM_Y, 6000, &regular_logs);
    CHECK(regular_logs > 50 && none == 0);
    printf("bird nests: %u from %u willow logs (wiki 1/256: %.1f), %u from %u regular logs\n", nests, logs, logs / 256.0, none, regular_logs);
}

/* Ticks an iron rock with exactly the area flags `area` stays depleted after one ore (rune pickaxe, 99 Mining). */
static uint32_t iron_respawn(uint32_t area) {
    int iron = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("iron_ore"), OSRS_OBJ_NONE);
    World* w = mk(6, 1, 0);
    lvl(w, 0, OSRS_SKILL_MINING, 99);
    give(w, 0, "rune_pickaxe", 1);
    WorldLoc rock = {.src = WORLD_NONE32};
    for (uint32_t i = 0; i < SKILL_NODE_COUNT && rock.src == WORLD_NONE32; i++) {
        if (SKILL_NODES[i].row != iron) continue;
        WorldLoc l = fx_static_loc(S, SKILL_NODES[i].placement);
        uint32_t lx = osrs_world_tile_x(l.tile), ly = osrs_world_tile_y(l.tile), lp = osrs_world_tile_plane(l.tile);
        if (wsk_area_flags((int)lx, (int)ly, (int)lp) != area || !fx_stand_by_loc(w, 0, l, 0)) continue;
        if (wsk_area_flags(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == area) rock = l;
    }
    CHECK(rock.src != WORLD_NONE32);
    IN[0] = fx_click_loc(rock, IX->def_gather_op[rock.def]);
    uint32_t gone = 0;
    for (int i = 0; i < 60 && !gone; i++) {
        step(w);
        if (!loc_live(w, rock)) gone = w->tick;
    }
    CHECK(gone && held(w, 0, "iron_ore") == 1);
    while (!loc_live(w, rock)) step(w);
    uint32_t ticks = w->tick - gone;
    drop(w);
    return ticks;
}

/* wiki Mining Guild members area: invisible +7 Mining and rock respawn halved (wiki Iron rocks: 5.4 s, 2.4 s there), the
   members' area only; wiki Fire Prohibited areas: no fires anywhere in the underground Dwarven Mine and the guild. */
static void test_mining_guild(void) {
    CHECK(wsk_area_flags(3030, 9720, 0) == (SKILL_AREA_MINING_GUILD | SKILL_AREA_NO_FIRE));
    CHECK(wsk_area_flags(3040, 9740, 0) == SKILL_AREA_NO_FIRE && wsk_area_flags(3036, 9846, 0) == SKILL_AREA_NO_FIRE);
    CHECK(!(wsk_area_flags(3295, 3310, 0) & SKILL_AREA_MINING_GUILD));
    uint32_t guild = iron_respawn(SKILL_AREA_MINING_GUILD | SKILL_AREA_NO_FIRE), mine = iron_respawn(SKILL_AREA_NO_FIRE);
    CHECK(guild == 9 / SKILL_MINING_GUILD_RESPAWN_DIV && mine == 9);
    printf("mining guild: +%d invisible Mining, iron back after %u ticks in the members' area, %u in the Dwarven Mine\n", SKILL_MINING_GUILD_BOOST, guild, mine);
}

/* ---- determinism ---- */

static void test_determinism(void) {
    uint64_t h[2];
    for (int k = 0; k < 2; k++) {
        World* w = mk(99, 2, 1);
        int oak = fx_row(SKILL_ROW_GATHER_LOC, fx_obj("oak_logs"), OSRS_OBJ_NONE);
        for (uint32_t a = 0; a < 2; a++) {
            lvl(w, a, OSRS_SKILL_WOODCUTTING, 40);
            give(w, a, "rune_axe", 1);
        }
        WorldLoc tree = fx_nearest_node(w, 0, oak, LUM_X, LUM_Y);
        CHECK(fx_stand_by_loc(w, 1, tree, 1));
        for (int i = 0; i < 300; i++) {
            for (uint32_t a = 0; a < 2; a++)
                if (w->agents[a].ix.kind == WORLD_TARGET_NONE && loc_live(w, tree)) IN[a] = fx_click_loc(tree, IX->def_gather_op[tree.def]);
            step(w);
        }
        h[k] = world_hash(w) ^ wsk_hash(w);
        drop(w);
    }
    CHECK(h[0] == h[1]);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    OsrsWorldStatic s = osrs_world_open(osrs_world_bin_path());
    S = &s;
    IX = wsk_index_create(S);
    SC = world_scratch_create();
    osrs_quest_var_set(&QV_OPEN, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].var, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].min);
    osrs_quest_var_set(&QV_OPEN, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_COOKS_RANGE].var, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_COOKS_RANGE].min);
    printf("index: %u tree and counted rock slots, %u pair keys, %u facility uses, %u fishing spots (%u move over an LC area), %u gather rows with no usable loc:",
           IX->tree_count, IX->pair_n, IX->use_n, IX->spot_n, IX->moving_n, IX->disabled_n);
    for (uint32_t i = 0; i < IX->disabled_n; i++) printf(" %u", IX->disabled_rows[i]);
    printf("\ndepleted stand-ins (collision-equal opless world.bin def): %u locs whose depleted loc has no world.bin def, %u locs without a "
           "depleted.tsv row\nlit fire: cache loc %u %s\n", IX->standin_n, IX->unmapped_n, SKILL_FIRE[0].fire_loc, IX->fire_standin ? "has no world.bin def, stand-in" : "");
    if (IX->fire_standin) printf("  stand-in cache loc %u\n", IX->fire_standin);
    test_threshold();
    test_forestry_controller();
    test_woodcutting();
    gather_rate("woodcutting willow", "willow_logs", "rune_axe", OSRS_SKILL_WOODCUTTING, 45, 3087, 3235);
    gather_rate("woodcutting regular tree", "logs", "bronze_axe", OSRS_SKILL_WOODCUTTING, 1, LUM_X, LUM_Y);
    gather_rate("mining copper", "copper_ore", "bronze_pickaxe", OSRS_SKILL_MINING, 1, 3228, 3148);
    gather_rate("mining iron", "iron_ore", "rune_pickaxe", OSRS_SKILL_MINING, 60, 3295, 3310);
    test_mining();
    test_mining_reclick_cadence();
    test_counted_rock();
    test_mining_tick_manipulation();
    test_fishing();
    test_karambwanji();
    test_spot_moves();
    test_cooking();
    test_poison_karambwan();
    test_karambwan_paste();
    test_smithing();
    test_fletching_crafting_herblore();
    test_tanning();
    test_recipe_gates();
    test_thread();
    test_firemaking();
    test_nests();
    test_mining_guild();
    test_determinism();
    printf("test_world_skill: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
