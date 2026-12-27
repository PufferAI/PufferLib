/* Quest runtime playthroughs on the real world.bin: every content quest through engine inputs (talk, op, use, walk,
   take, choose) to its exact cache QP, XP and reward items. Travel between quest steps places the agent near the next
   target (routing across the map is not the quest runtime's). Items the quest sources mark `world` (gathered,
   processed, bought) are added to the inventory. Kills go through world_quest_kill, equipment through the engine's equip
   verb and Remove. The use-only locs (cauldron_of_thunder, statue_queen_waterfall_quest) are real world.bin placements
   reached by a use click. Also: one tick per auto-continued page,
   the start gate, multinpc views, determinism. Agents are maxed in combat so the aggressive NPCs of the quest dungeons
   (Waterfall, Crandor) leave them alone while the steps are placed. */
#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/world/world_quest.h"
#include "ocean/osrs/world/world_life.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_text_generated.h"
#include "ocean/osrs/osrs_obj_names_generated.h"

static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    return world_quest_target_script(w, t, trigger);
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    if (script == WORLD_SCRIPT_OPEN_BANK) { w_open_modal(w, agent, WORLD_MODAL_BANK); return; }
    if (script == WORLD_SCRIPT_OPEN_COLLECT) { w_open_modal(w, agent, WORLD_MODAL_GE); return; }
    if (script == WORLD_SCRIPT_OPEN_SHOP) { w_open_modal(w, agent, WORLD_MODAL_SHOP); return; }
    if (script == WORLD_SCRIPT_BANK_ALL) return;
    world_quest_script(w, agent, script, t, arg);
}

enum {
    NPC_THE_THING = 731, NPC_FRED = 732, NPC_GUILDMASTER = 814, NPC_DUKE = 815, NPC_ELVARG = 816, NPC_NED_ON_SHIP = 818,
    NPC_KLARENSE = 819, NPC_WORMBRAIN = 820, NPC_ORACLE = 821, NPC_OZIACH = 822, NPC_MELZAR = 823, NPC_AUBURY = 2886,
    NPC_RAT_KEY = 3969, NPC_SKELETON_KEY = 3972, NPC_GHOST_KEY = 3975, NPC_ZOMBIE_KEY = 3980, NPC_DEMON_KEY = 3982,
    NPC_ALMERA = 4181, NPC_HUDON = 4182, NPC_GOLRIE = 4183, NPC_NED = 4280, NPC_COOK = 4626, NPC_HEAD_WIZARD = 5034,
    NPC_SANFEW = 5044, NPC_KAQEMEEX = 5045, NPC_RAT = 2854, NPC_FATHER_URHNEY = 923, NPC_FATHER_AERECK = 2812, NPC_VERONICA = 3561,
    NPC_ODDENSTEIN = 3562, NPC_DORIC = 3893, NPC_HETTY = 4619, NPC_MIZGOG = 5005, NPC_JULIET = 5035, NPC_APOTHECARY = 5036, NPC_ROMEO = 5037,
    NPC_LAWRENCE = 5038, NPC_RESTLESS_GHOST = 922, NPC_BENTNOZE = 669, NPC_WARTFACE = 670, NPC_MORGAN = 3479, NPC_HARLOW = 3480,
    NPC_COUNT_DRAYNOR = 3481, NPC_SQUIRE = 4737, NPC_RELDO = 6203, NPC_THURGO = 4733, NPC_AMIK = 4771, NPC_ARIS = 11868, NPC_PRYSIN = 5083,
    NPC_ROVIN = 5085, NPC_TRAIBORN = 5081, NPC_DELRITH = 5079, NPC_FRANK = 3643, NPC_LUTHAS = 3647, NPC_WYDIN = 2890, NPC_HASSAN = 4285,
    NPC_OSMAN = 4286, NPC_LEELA = 4274, NPC_AGGIE = 4284, NPC_JOE = 11642, NPC_KELI = 11643, NPC_PRINCE_ALI = 11644,
    NPC_WARRIOR_ADVENTURER = 1158, NPC_SHAMUS = 1162, NPC_TREE_SPIRIT = 1163, NPC_CANDLE_MAKER = 3199, NPC_THRANTAX = 3518,
    NPC_LANCELOT = 3519, NPC_GAWAIN = 3520, NPC_MORDRED = 3527, NPC_LADY_OF_THE_LAKE = 3530, NPC_KING_ARTHUR = 3531, NPC_BALL_BOY = 3994,
    NPC_BONZO = 4069, NPC_AUSTRI = 4077, NPC_PIPES_SPOT = 4080, NPC_OMAD = 4244, NPC_CEDRIC = 4245,
    NPC_BOLREN = 4963, NPC_MONTAI = 4964, NPC_KHAZARD_WARLORD = 4971, NPC_TRACKER_1 = 4975, NPC_TRACKER_2 = 4976, NPC_TRACKER_3 = 4977,
    NPC_EXPERIMENT_GLOB = 3996, NPC_EXPERIMENT_SPIDER = 3997, NPC_EXPERIMENT_BEAR = 3998, NPC_EXPERIMENT_WOLF = 3999, NPC_WITCH_MOUSE = 4000,
};

enum {
    LOC_LOGRAFT = 1987, LOC_BOOKCASE = 1989, LOC_GOLRIE_CRATE = 1990, LOC_GOLRIE_GATE = 1991, LOC_TOMBSTONE = 1992,
    LOC_GLARIAL_TOMB = 1993, LOC_GLARIAL_CHEST = 1994, LOC_CROSSING_ROCK = 1996, LOC_FALLS_CRATE = 1999, LOC_BAX_DOOR_2 = 2002, LOC_CHAMPION_DOOR = 1805,
    LOC_STONEPILLAR = 2005, LOC_STATUE_QUEEN = 2006, LOC_LEDGE_DOOR = 2010, LOC_CHALICE = 2014, LOC_OVERHANGING_TREE = 2020,
    LOC_CAULDRON_OF_THUNDER = 2142, LOC_ORACLE_CHEST = 2587, LOC_MELZAR_DOOR = 2595, LOC_RED_DOOR = 2596, LOC_ORANGE_DOOR = 2597,
    LOC_YELLOW_DOOR = 2598, LOC_BLUE_DOOR = 2599, LOC_MAGENTA_DOOR = 2600, LOC_GREEN_DOOR = 2601, LOC_MAZE_CHEST = 2603,
    LOC_MAGIC_DOOR = 25115, LOC_SHIPHOLE = 25036, LOC_HETTY_CAULDRON = 2024, LOC_GHOST_COFFIN = 2145, LOC_GHOST_ALTAR = 2146, LOC_VAMP_COFFIN = 46237,
    LOC_CLOSET_DOOR = 131, LOC_ERNEST_DOOR_4TO5 = 139, LOC_ERNEST_DOOR_8TO9 = 141, LOC_ERNEST_DOOR_4TO7 = 144, LOC_ERNEST_DOOR_5TO8 = 145,
    LOC_LEVER_A = 146, LOC_LEVER_B = 147, LOC_LEVER_D = 149, LOC_LEVER_F = 151, LOC_COMPOST = 152, LOC_FOUNTAIN = 153,
    LOC_GOB_CRATE_1 = 16559, LOC_GOB_CRATE_2 = 16560, LOC_GOB_CRATE_3 = 16561, LOC_VYVIN_CUPBOARD = 2271, LOC_BK_HOLE = 2336,
    LOC_BK_DOOR_1 = 2337, LOC_BK_GRILL = 2342, LOC_DRAIN = 2843, LOC_BANANA_CRATE = 2072, LOC_WYDIN_DOOR = 2069,
    LOC_GROCERY_CRATE = 2071, LOC_PIRATE_CHEST = 2079, LOC_ALI_DOOR = 2881,
    LOC_JEWELLERS_DOOR = 59, LOC_THRANTAX_ALTAR = 61, LOC_MERLINS_CRYSTAL = 62, LOC_MERLIN_CRATE = 63, LOC_MERLIN_BEEHIVE = 68,
    LOC_DRAMEN_TREE = 1292, LOC_ZANARIS_DOOR = 2406, LOC_LEPRECHAUN_TREE = 2409, LOC_WITCH_FRONT_DOOR = 2861, LOC_WITCH_BACK_DOOR = 2862,
    LOC_WITCH_SHED_DOOR = 2863, LOC_WITCH_FOUNTAIN = 2864, LOC_SHOCK_GATE = 2865, LOC_WITCH_POT = 2867, LOC_MAGNET_CUPBOARD = 2868,
    LOC_BALLISTA = 2181, LOC_KHAZARD_CHEST = 2183, LOC_CRUMBLED_WALL = 2185,
    LOC_WITCH_MOUSEHOLE = 2870, LOC_GARLIC_PIPE = 41, LOC_HEMENSTER_GATE = 47, LOC_RED_VINE = 2013,
};

static World* W;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];
static uint32_t A;

#define TRY(x) do { if (!(x)) return 0; } while (0)

static int fail(const char* what) {
    tests_run++, tests_failed++;
    printf("  FAIL: %s (tick %u, agent %u at %d,%d,%d, message %u, quest node %u)\n", what, W->tick, A, W->agents[A].p.x, W->agents[A].p.y,
        W->agents[A].plane, W->agents[A].message, world_quest_dialog_node(W, A));
    return 0;
}

static uint16_t obj(const char* name) {
    for (int id = 0; id < OSRS_OBJ_COUNT; id++)
        if (!strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    printf("no obj %s\n", name);
    abort();
}

static WorldAgent* ag(void) { return &W->agents[A]; }

static void step(void) {
    world_step(W, SC, IN);
    memset(IN, 0, sizeof(IN));
}

static uint16_t dialog(void) { return world_quest_dialog_node(W, A); }

static int at_menu(void) { return dialog() != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[dialog()].kind == OSRS_QN_MENU; }

/* Steps until a menu waits for a choice or the agent is idle. */
static int settle(const char* what) {
    for (int t = 0; t < 3000; t++) {
        const WorldAgent* a = ag();
        if (at_menu()) return 1;
        if (a->ix.kind == WORLD_TARGET_NONE && a->delay_state == WORLD_DELAY_NONE && dialog() == OSRS_QUEST_NODE_END && a->route_i >= a->route_n)
            return 1;
        step();
        if (ag()->message == WORLD_MSG_CANT_REACH) return fail(what);
        if (ag()->message == WORLD_MSG_NOTHING_INTERESTING) return fail(what);
    }
    return fail(what);
}

static int act(const char* what) {
    if (getenv("QUEST_TRACE")) printf("    %u %s at %d,%d,%d\n", W->tick, what, ag()->p.x, ag()->p.y, ag()->plane);
    step();
    if (ag()->message == WORLD_MSG_NOTHING_INTERESTING || ag()->message == WORLD_MSG_CANT_REACH) return fail(what);
    return settle(what);
}

static void place_near(uint32_t x, uint32_t y, uint32_t plane) {
    for (int r = 1; r < 8; r++)
        for (int dx = -r; dx <= r; dx++)
            for (int dy = -r; dy <= r; dy++) {
                if ((dx < 0 ? -dx : dx) != r && (dy < 0 ? -dy : dy) != r) continue;
                uint32_t tx = x + (uint32_t)dx, ty = y + (uint32_t)dy;
                if (world_flags(W, tx, ty, plane) & OSRS_WORLD_FLOOR_BLOCKED || !world_step_mask(W, tx, ty, plane)) continue;
                world_agent_place(W, A, tx, ty, plane);
                return;
            }
    printf("no open tile near %u,%u,%u\n", x, y, plane);
    abort();
}

/** Puts the agent on the nearest free tile from which l is reachable by op (place_near can land in a pocket beside a large loc). */
static void place_op(WorldLoc l) {
    const WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .shape_angle = l.shape_angle};
    int lx = (int)osrs_world_tile_x(l.tile), ly = (int)osrs_world_tile_y(l.tile), plane = (int)osrs_world_tile_plane(l.tile);
    for (int d = 1; d < 8; d++)
        for (int dx = -d; dx <= d + 1; dx++)
            for (int dy = -d; dy <= d + 1; dy++) {
                WorldAgent probe = *ag();
                probe.p.x = lx + dx, probe.p.y = ly + dy, probe.plane = (uint8_t)plane;
                if (!world_step_mask(W, (uint32_t)probe.p.x, (uint32_t)probe.p.y, (uint32_t)plane) || !world_target_op_reach(W, &probe, &t)) continue;
                world_agent_place(W, A, (uint32_t)probe.p.x, (uint32_t)probe.p.y, (uint32_t)plane);
                return;
            }
    printf("no op tile for loc at %d,%d,%d\n", lx, ly, plane);
    abort();
}

static uint32_t spawn_of(uint16_t npc) {
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->s->npc_spawns[i].npc == npc) return i;
    printf("no spawn of npc %u\n", npc);
    abort();
}

/* Places the agent on the nearest open tile around the npc's spawn tile from which the npc's current cardinal adjacency routes. */
static void goto_npc(uint32_t i) {
    const WorldNpc* n = &W->npcs[i];
    uint32_t sx = osrs_world_tile_x(world_npc_spawn(W, i)->tile), sy = osrs_world_tile_y(world_npc_spawn(W, i)->tile);
    EncounterRouteInput r = {.target_x = n->x, .target_y = n->y, .target_size = n->size, .target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY};
    for (int k = 1; k < 8; k++)
        for (int dx = -k; dx <= k; dx++)
            for (int dy = -k; dy <= k; dy++) {
                if ((dx < 0 ? -dx : dx) != k && (dy < 0 ? -dy : dy) != k) continue;
                uint32_t tx = sx + (uint32_t)dx, ty = sy + (uint32_t)dy;
                if (world_flags(W, tx, ty, n->plane) & OSRS_WORLD_FLOOR_BLOCKED || !world_step_mask(W, tx, ty, n->plane) ||
                    encounter_entity_footprints_overlap((int)tx, (int)ty, 1, n->x, n->y, n->size))
                    continue;
                world_agent_place(W, A, tx, ty, n->plane);
                if (world_route(W, SC, ag(), r).outcome == 0) {
                    step();
                    return;
                }
            }
    printf("no tile reaches npc spawn %u\n", i);
    abort();
}

/* npc op (1..5) or, with use >= 0, inventory slot use is used on it */
static int click_npc(uint16_t npc, uint8_t op, int use, const char* what) {
    uint32_t i = spawn_of(npc);
    goto_npc(i);
    if (!world_npc_active(W, i) || W->npcs[i].plane != ag()->plane) return fail(what);
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = op};
    if (use >= 0) IN[A].op = WORLD_OP_USE, IN[A].inv_slot = (uint8_t)use;
    return act(what);
}

static int talk(uint16_t npc, const char* what) { return click_npc(npc, 1, -1, what); }

/* Talk-to an ap npc (behind bars, no route to its cardinal adjacency) from the first open tile around its spawn. */
static int talk_ap(uint16_t npc, const char* what) {
    uint32_t i = spawn_of(npc), t = world_npc_spawn(W, i)->tile;
    place_near(osrs_world_tile_x(t), osrs_world_tile_y(t), osrs_world_tile_plane(t));
    step();
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = 1};
    return act(what);
}

/* Talk-to from a chosen tile (an NPC behind furniture place_near would wall off). */
static int talk_from(uint16_t npc, uint32_t x, uint32_t y, uint32_t plane, const char* what) {
    uint32_t i = spawn_of(npc);
    world_agent_place(W, A, x, y, plane);
    step();
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = 1};
    if (getenv("QUEST_NPC_TRACE")) printf("    npc %u at %u,%u,%u mode %u\n", npc, W->npcs[i].x, W->npcs[i].y, W->npcs[i].plane, W->npcs[i].mode);
    return act(what);
}

/* The live placement of loc cache id (the base for multilocs) at exact tile, or the one nearest the agent. */
static WorldLoc find_loc(uint32_t cache_id, uint32_t tile) {
    WorldLoc best = {WORLD_NONE32, 0, 0, 0};
    uint64_t best_d = UINT64_MAX;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        const OsrsWorldLoc* l = &W->s->locs[i];
        if (W->s->loc_def_cache_id[l->def] != cache_id) continue;
        uint32_t lt = world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), l->tile);
        int64_t dx = (int64_t)osrs_world_tile_x(lt) - ag()->p.x, dy = (int64_t)osrs_world_tile_y(lt) - ag()->p.y;
        uint64_t d = (uint64_t)(dx * dx + dy * dy) + (osrs_world_tile_plane(lt) != ag()->plane ? 1ull << 40 : 0);
        if (tile ? lt == tile : d < best_d) best = (WorldLoc){i, lt, l->def, l->shape_angle}, best_d = d;
    }
    if (best.src == WORLD_NONE32) {
        printf("no placement of loc %u\n", cache_id);
        abort();
    }
    return best;
}

static EncounterRouteInput loc_route(WorldLoc l) {
    const OsrsWorldLocDef* d = &W->s->loc_defs[l.def];
    EncounterRouteInput r = {.target_x = (int)osrs_world_tile_x(l.tile), .target_y = (int)osrs_world_tile_y(l.tile), .target_size = 1,
                             .target_kind = ENCOUNTER_ROUTE_TARGET_LOC_REACH};
    r.loc = (OsrsLocReach){(int8_t)(l.shape_angle >> 2), (uint8_t)(l.shape_angle & 3), d->size_x, d->size_y, d->block_access};
    return r;
}

/* Places the agent on the nearest open tile (Chebyshev rings) from which the route to loc l succeeds. */
static void place_for_loc(WorldLoc l) {
    uint32_t x = osrs_world_tile_x(l.tile), y = osrs_world_tile_y(l.tile), plane = osrs_world_tile_plane(l.tile);
    for (int r = 0; r < 8; r++)
        for (int dx = -r; dx <= r; dx++)
            for (int dy = -r; dy <= r; dy++) {
                if ((dx < 0 ? -dx : dx) != r && (dy < 0 ? -dy : dy) != r) continue;
                uint32_t tx = x + (uint32_t)dx, ty = y + (uint32_t)dy;
                if (world_flags(W, tx, ty, plane) & OSRS_WORLD_FLOOR_BLOCKED || !world_step_mask(W, tx, ty, plane)) continue;
                world_agent_place(W, A, tx, ty, plane);
                if (world_route(W, SC, ag(), loc_route(l)).outcome == 0) return;
            }
    printf("no tile reaches loc at %u,%u,%u\n", x, y, plane);
    abort();
}

static int click_loc_at(uint32_t cache_id, uint32_t tile, uint8_t op, int use, int place, const char* what) {
    WorldLoc l = find_loc(cache_id, tile);
    if (place) place_for_loc(l), step();
    if (getenv("QUEST_TRACE")) {
        const OsrsWorldLocDef* d = &W->s->loc_defs[l.def];
        EncounterRouteResult rr = world_route(W, SC, ag(), loc_route(l));
        printf("      loc %u at %u,%u,%u shape %u angle %u size %ux%u block_access %u route outcome %d waypoints %d\n", cache_id,
            osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), osrs_world_tile_plane(l.tile), l.shape_angle >> 2, l.shape_angle & 3, d->size_x,
            d->size_y, d->block_access, rr.outcome, rr.waypoint_count);
    }
    IN[A] = (WorldInput){.tile = l.tile, .type = l.def, .click = WORLD_CLICK_LOC, .op = op, .shape_angle = l.shape_angle};
    if (use >= 0) IN[A].op = WORLD_OP_USE, IN[A].inv_slot = (uint8_t)use;
    return act(what);
}

static int slot_of(uint16_t o) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (ag()->inv.obj[i] == o) return i;
    return -1;
}

static int use_on_loc(const char* item, uint32_t cache_id, uint32_t tile, int place, const char* what) {
    int s = slot_of(obj(item));
    if (s < 0) return fail(what);
    return click_loc_at(cache_id, tile, 0, s, place, what);
}

static int op_loc(uint32_t cache_id, uint8_t op, int place, const char* what) { return click_loc_at(cache_id, 0, op, -1, place, what); }

static int choose(const char* text) {
    if (!at_menu()) return fail(text);
    const OsrsQuestNode* m = &OSRS_QUEST_NODES[dialog()];
    for (int k = 0; k < m->a; k++)
        if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], text)) {
            IN[A].modal_op = (uint8_t)(1 + k);
            return act(text);
        }
    for (int k = 0; k < m->a; k++) printf("    option: %s\n", OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text]);
    return fail(text);
}

static int held_op(const char* item, uint8_t op, const char* what) {
    int s = slot_of(obj(item));
    if (s < 0) return fail(what);
    IN[A] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)s, .inv_iop = (uint8_t)op};
    return act(what);
}

static int use_held(const char* a, const char* b, const char* what) {
    int s = slot_of(obj(a)), t = slot_of(obj(b));
    if (s < 0 || t < 0) return fail(what);
    IN[A] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = (uint8_t)s, .inv_target = (uint8_t)t};
    return act(what);
}

/* Take the agent's visible ground obj nearest to it (engine op 3). */
static int take(const char* item, const char* what) {
    uint16_t o = obj(item);
    for (uint16_t i = 0; i < W->obj_used; i++) {
        const WorldObj* g = &W->objs[i];
        if (g->obj != o || !world_obj_visible(W, g, A) || osrs_world_tile_plane(g->tile) != ag()->plane) continue;
        IN[A] = (WorldInput){.tile = g->tile, .type = o, .click = WORLD_CLICK_OBJ, .op = 3};
        TRY(act(what));
        return slot_of(o) >= 0 ? 1 : fail(what);
    }
    return fail(what);
}

static void give(const char* item, uint32_t n) {
    if (!w_inv_add(W, A, obj(item), n)) abort();
}

static int drop_all(const char* item) {
    for (int s; (s = slot_of(obj(item))) >= 0;) {
        IN[A] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = (uint8_t)s};
        step();
    }
    return 1;
}

static int kill_npc(uint16_t npc, const char* what) {
    uint32_t i = spawn_of(npc);
    goto_npc(i);
    if (!world_npc_active(W, i)) return fail(what);
    world_agent_place(W, A, W->npcs[i].x, W->npcs[i].y, W->npcs[i].plane);
    world_quest_kill(W, A, i);
    world_npc_despawn(W, i);
    return settle(what);
}

/* The agent's live owned spawn of npc (a quest spawn), or WORLD_NONE32. */
static uint32_t owned_of(uint16_t npc) {
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k] == A && W->owned[k].npc == npc) return W->s->npc_spawn_count + k;
    return WORLD_NONE32;
}

/* npc op (1..5) or, with use >= 0, inventory slot use, on the agent's owned spawn of npc where it stands. */
static int click_owned(uint16_t npc, uint8_t op, int use, const char* what) {
    uint32_t i = owned_of(npc);
    if (i == WORLD_NONE32) return fail(what);
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = op};
    if (use >= 0) IN[A].op = WORLD_OP_USE, IN[A].inv_slot = (uint8_t)use;
    return act(what);
}

/* The death owner's kill of the agent's owned spawn of npc. */
static int kill_owned(uint16_t npc, const char* what) {
    uint32_t i = owned_of(npc);
    if (i == WORLD_NONE32) return fail(what);
    world_quest_kill(W, A, i);
    world_npc_despawn(W, i);
    CHECK("owned slot freed", W->owned_by[i - W->s->npc_spawn_count] == WORLD_NO_AGENT && !world_npc_active(W, i));
    return settle(what);
}

/* Wear through the item's equip iop (engine equip verb), or Remove through WorldInput.worn. */
static int equip(const char* item, int on) {
    uint16_t o = obj(item);
    uint8_t pos = osrs_obj_equip(o)->wearpos[0];
    if (!on) {
        IN[A] = (WorldInput){.worn = (uint8_t)(1 + pos)};
        step();
        return ag()->worn.obj[pos] == OSRS_OBJ_NONE && slot_of(o) >= 0 ? 1 : fail(item);
    }
    for (uint8_t iop = 1; iop <= 5; iop++)
        if (world_iop_equips(o, iop)) {
            TRY(held_op(item, iop, item));
            return ag()->worn.obj[pos] == o ? 1 : fail(item);
        }
    return fail(item);
}

static int var_is(int quest, uint32_t value) { return osrs_quest_var_get(ag()->quest, OSRS_QUEST_DEFS[quest].progress) == value; }

typedef struct {
    uint32_t qp, xp[OSRS_SKILL_COUNT], items[8];
} Snapshot;

static Snapshot snap(int q) {
    Snapshot s = {osrs_quest_points(ag()->quest), {0}, {0}};
    memcpy(s.xp, ag()->p.xp_tenths, sizeof(s.xp));
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[q];
    for (int i = 0; i < d->reward_count; i++) s.items[i] = w_inv_count(W, A, OSRS_QUEST_REWARDS[d->reward_first + i].obj);
    return s;
}

/* Exactly the cache row's QP and XP and the wiki reward items, and the quest reads done. */
static void check_done(const char* name, int q, const Snapshot* s) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[q];
    char label[160];
    snprintf(label, sizeof(label), "%s done", name);
    CHECK(label, osrs_quest_status(ag()->quest, q) == OSRS_QUEST_DONE);
    snprintf(label, sizeof(label), "%s qp", name);
    ASSERT_INT_EQ(label, (int)(osrs_quest_points(ag()->quest) - s->qp), d->qp);
    uint32_t want[OSRS_SKILL_COUNT] = {0};
    for (int i = d->xp_first; i < d->xp_first + d->xp_count; i++) want[OSRS_QUEST_XPS[i].stat] += OSRS_QUEST_XPS[i].xp_tenths;
    for (int k = 0; k < OSRS_SKILL_COUNT; k++) {
        snprintf(label, sizeof(label), "%s xp skill %d", name, k);
        ASSERT_INT_EQ(label, (int)(ag()->p.xp_tenths[k] - s->xp[k]), (int)want[k]);
    }
    for (int i = 0; i < d->reward_count; i++) {
        const OsrsQuestItem* r = &OSRS_QUEST_REWARDS[d->reward_first + i];
        snprintf(label, sizeof(label), "%s reward obj %u", name, r->obj);
        ASSERT_INT_EQ(label, (int)(w_inv_count(W, A, r->obj) - s->items[i]), (int)r->qty);
    }
}

static int cooks_assistant(void) {
    Snapshot s = snap(OSRS_QUEST_COOKSASSISTANT);
    TRY(talk(NPC_COOK, "talk to the cook"));
    TRY(choose("What's wrong?"));
    TRY(choose("Yes."));
    TRY(choose("Actually, I know where to find this stuff."));
    CHECK("cook started", osrs_quest_status(ag()->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_IN_PROGRESS);
    give("bucket_milk", 1);
    TRY(talk(NPC_COOK, "hand the milk in"));
    CHECK("cook milk only", osrs_quest_status(ag()->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_IN_PROGRESS && !w_inv_count(W, A, obj("bucket_milk")));
    give("egg", 1), give("pot_flour", 1);
    TRY(talk(NPC_COOK, "hand the rest in"));
    check_done("cook's assistant", OSRS_QUEST_COOKSASSISTANT, &s);
    CHECK("cook-o-matic gate", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_COOKS_RANGE));
    return 1;
}

static int sheep_shearer(void) {
    Snapshot s = snap(OSRS_QUEST_SHEEPSHEARER);
    TRY(talk(NPC_FRED, "talk to fred"));
    TRY(choose("I'm looking for a quest."));
    TRY(choose("Yes."));
    CHECK("fred gives shears", slot_of(obj("shears")) >= 0);
    TRY(click_npc(NPC_THE_THING, 0, slot_of(obj("shears")), "shears on the thing"));
    give("ball_of_wool", 20);
    TRY(talk(NPC_FRED, "hand the wool in"));
    TRY(choose("I need to talk to you about shearing these sheep!"));
    check_done("sheep shearer", OSRS_QUEST_SHEEPSHEARER, &s);
    return 1;
}

static int rune_mysteries(void) {
    Snapshot s = snap(OSRS_QUEST_RUNEMYSTERIES);
    CHECK("sedridor view before", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_HEAD_WIZARD) == 11432);
    TRY(talk(NPC_DUKE, "talk to the duke"));
    TRY(choose("Have you any quests for me?"));
    TRY(choose("Yes."));
    CHECK("talisman", slot_of(obj("air_talisman")) >= 0 && var_is(OSRS_QUEST_RUNEMYSTERIES, 1));
    TRY(talk(NPC_HEAD_WIZARD, "talk to sedridor"));
    TRY(choose("Okay, here you are."));
    TRY(choose("Go ahead."));
    TRY(choose("Yes, certainly."));
    CHECK("package", slot_of(obj("research_package")) >= 0 && var_is(OSRS_QUEST_RUNEMYSTERIES, 3));
    TRY(talk(NPC_AUBURY, "talk to aubury"));
    TRY(choose("I've been sent here with a package for you."));
    TRY(choose("No, thank you."));
    CHECK("notes", slot_of(obj("research_notes")) >= 0 && var_is(OSRS_QUEST_RUNEMYSTERIES, 5));
    TRY(talk(NPC_HEAD_WIZARD, "notes to sedridor"));
    check_done("rune mysteries", OSRS_QUEST_RUNEMYSTERIES, &s);
    CHECK("sedridor view after", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_HEAD_WIZARD) == 11433);
    CHECK("essence mine gate", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ESSENCE_MINE));
    return 1;
}

static int druidic_ritual(void) {
    Snapshot s = snap(OSRS_QUEST_DRUIDICRITUAL);
    CHECK("herblore locked", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_HERBLORE));
    TRY(talk(NPC_KAQEMEEX, "talk to kaqemeex"));
    TRY(choose("I'm in search of a quest."));
    TRY(choose("Yes."));
    TRY(talk(NPC_SANFEW, "talk to sanfew"));
    TRY(choose("I've been sent to help purify the Varrock stone circle."));
    TRY(choose("Ok, I'll go do that then."));
    const char* meat[4] = {"raw_rat_meat", "raw_beef", "raw_bear_meat", "raw_chicken"};
    for (int i = 0; i < 4; i++) {
        give(meat[i], 1);
        TRY(use_on_loc(meat[i], LOC_CAULDRON_OF_THUNDER, 0, i == 0, meat[i]));
    }
    CHECK("enchanted meats", slot_of(obj("enchanted_rat_meat")) >= 0 && slot_of(obj("enchanted_chicken")) >= 0);
    TRY(talk(NPC_SANFEW, "meats to sanfew"));
    TRY(talk(NPC_KAQEMEEX, "back to kaqemeex"));
    check_done("druidic ritual", OSRS_QUEST_DRUIDICRITUAL, &s);
    CHECK("herblore gate", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_HERBLORE));
    return 1;
}

static int waterfall(void) {
    Snapshot s = snap(OSRS_QUEST_WATERFALL);
    TRY(talk(NPC_ALMERA, "talk to almera"));
    TRY(choose("Yes."));
    TRY(op_loc(LOC_LOGRAFT, 1, 1, "board the raft"));
    CHECK("raft to hudon", var_is(OSRS_QUEST_WATERFALL, 2) && ag()->p.x == 2512 && ag()->p.y == 3481);
    give("rope", 1);
    TRY(use_on_loc("rope", LOC_CROSSING_ROCK, 0, 0, "rope on the rock"));
    CHECK("on tree island", ag()->p.x == 2513 && ag()->p.y == 3468);
    TRY(use_on_loc("rope", LOC_OVERHANGING_TREE, 0, 0, "rope on the tree"));
    CHECK("ashore", ag()->p.x == 2511 && ag()->p.y == 3463);
    TRY(op_loc(LOC_BOOKCASE, 1, 1, "search the bookcase"));
    TRY(held_op("baxtorian_book_waterfall_quest", 1, "read the book"));
    CHECK("read the book", var_is(OSRS_QUEST_WATERFALL, 3));
    TRY(op_loc(LOC_GOLRIE_CRATE, 1, 1, "search golrie's crate"));
    CHECK("golrie key", slot_of(obj("golrie_key_waterfall_quest")) >= 0);
    WorldLoc gate = find_loc(LOC_GOLRIE_GATE, 0);
    world_agent_place(W, A, osrs_world_tile_x(gate.tile), osrs_world_tile_y(gate.tile) - 1, osrs_world_tile_plane(gate.tile));
    TRY(use_on_loc("golrie_key_waterfall_quest", LOC_GOLRIE_GATE, gate.tile, 0, "key on golrie's gate"));
    TRY(talk(NPC_GOLRIE, "talk to golrie"));
    CHECK("pebble", slot_of(obj("glarials_pebble_waterfall_quest")) >= 0);
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
        uint16_t o = ag()->inv.obj[i];
        if (o != OSRS_OBJ_NONE && osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, o)) drop_all(osrs_obj_gameval_name(o));
    }
    TRY(use_on_loc("glarials_pebble_waterfall_quest", LOC_TOMBSTONE, 0, 1, "pebble on the tombstone"));
    CHECK("in the tomb", var_is(OSRS_QUEST_WATERFALL, 4));
    TRY(op_loc(LOC_GLARIAL_CHEST, 1, 0, "open glarial's chest"));
    TRY(op_loc(LOC_GLARIAL_TOMB, 1, 0, "search glarial's tomb"));
    CHECK("amulet and urn", slot_of(obj("glarials_amulet_waterfall_quest")) >= 0 && slot_of(obj("glarials_urn_full_waterfall_quest")) >= 0);
    TRY(equip("glarials_amulet_waterfall_quest", 1));
    world_agent_place(W, A, 2511, 3463, 0);
    TRY(op_loc(LOC_LEDGE_DOOR, 1, 0, "open the ledge door"));
    CHECK("in the falls", var_is(OSRS_QUEST_WATERFALL, 5));
    TRY(op_loc(LOC_FALLS_CRATE, 1, 1, "search the falls crate"));
    WorldLoc door = find_loc(LOC_BAX_DOOR_2, osrs_world_pack_tile(2566, 9901, 0));
    world_agent_place(W, A, 2566, 9900, 0);
    TRY(click_loc_at(LOC_BAX_DOOR_2, door.tile, 1, -1, 0, "open the chalice room door"));
    CHECK("chalice room", var_is(OSRS_QUEST_WATERFALL, 6));
    const char* rune[3] = {"airrune", "waterrune", "earthrune"};
    for (int r = 0; r < 3; r++) give(rune[r], 6);
    static const uint32_t pillar[6][2] = {{2562, 9910}, {2562, 9912}, {2562, 9914}, {2569, 9910}, {2569, 9912}, {2569, 9914}};
    for (int p = 0; p < 6; p++)
        for (int r = 0; r < 3; r++) TRY(use_on_loc(rune[r], LOC_STONEPILLAR, osrs_world_pack_tile(pillar[p][0], pillar[p][1], 0), 0, rune[r]));
    CHECK("runes placed", !w_inv_count(W, A, obj("airrune")) && !w_inv_count(W, A, obj("earthrune")));
    TRY(equip("glarials_amulet_waterfall_quest", 0));
    TRY(use_on_loc("glarials_amulet_waterfall_quest", LOC_STATUE_QUEEN, 0, 0, "amulet on the statue"));
    CHECK("floor risen", var_is(OSRS_QUEST_WATERFALL, 8));
    memcpy(s.xp, ag()->p.xp_tenths, sizeof(s.xp));
    TRY(use_on_loc("glarials_urn_full_waterfall_quest", LOC_CHALICE, 0, 0, "urn on the chalice"));
    check_done("waterfall quest", OSRS_QUEST_WATERFALL, &s);
    return 1;
}

static int witchs_house(void) {
    Snapshot s = snap(OSRS_QUEST_WITCHSHOUSE);
    TRY(talk(NPC_BALL_BOY, "talk to the boy"));
    TRY(choose("What's the matter?"));
    TRY(choose("Ok, I'll see what I can do."));
    CHECK("witch's house started", var_is(OSRS_QUEST_WITCHSHOUSE, 1));
    TRY(op_loc(LOC_WITCH_POT, 1, 1, "look under the potted plant"));
    CHECK("door key", slot_of(obj("witches_doorkey")) >= 0);
    world_agent_place(W, A, 2899, 3473, 0);
    TRY(click_loc_at(LOC_WITCH_FRONT_DOOR, 0, 1, -1, 0, "front door with the key"));
    CHECK("inside the house", ag()->p.x == 2901 && ag()->p.y == 3473);
    give("leather_gloves", 1);
    TRY(equip("leather_gloves", 1));
    world_agent_place(W, A, 2903, 9873, 0);
    TRY(click_loc_at(LOC_SHOCK_GATE, 0, 1, -1, 0, "cellar gate in gloves"));
    CHECK("through the cellar gate", ag()->p.x == 2902);
    TRY(op_loc(LOC_MAGNET_CUPBOARD, 1, 1, "search the cupboard"));
    CHECK("magnet", var_is(OSRS_QUEST_WITCHSHOUSE, 2) && slot_of(obj("magnet")) >= 0);
    give("cheese", 1);
    TRY(use_on_loc("cheese", LOC_WITCH_MOUSEHOLE, 0, 1, "cheese on the mouse hole"));
    CHECK("a mouse runs out", owned_of(NPC_WITCH_MOUSE) != WORLD_NONE32);
    TRY(click_owned(NPC_WITCH_MOUSE, 0, slot_of(obj("magnet")), "magnet on the mouse"));
    CHECK("mouse door unlocked", var_is(OSRS_QUEST_WITCHSHOUSE, 3));
    TRY(op_loc(LOC_WITCH_BACK_DOOR, 1, 1, "open the back door"));
    TRY(op_loc(LOC_WITCH_FOUNTAIN, 2, 1, "check the fountain"));
    CHECK("shed key", slot_of(obj("witches_shedkey")) >= 0);
    world_agent_place(W, A, 2933, 3463, 0);
    TRY(use_on_loc("witches_shedkey", LOC_WITCH_SHED_DOOR, 0, 0, "shed key on the shed door"));
    CHECK("in the shed", ag()->p.x == 2934 && ag()->p.y == 3463);
    const uint16_t forms[4] = {NPC_EXPERIMENT_GLOB, NPC_EXPERIMENT_SPIDER, NPC_EXPERIMENT_BEAR, NPC_EXPERIMENT_WOLF};
    for (int f = 0; f < 4; f++) TRY(kill_owned(forms[f], "experiment form"));
    CHECK("experiment defeated", var_is(OSRS_QUEST_WITCHSHOUSE, 6) && owned_of(NPC_EXPERIMENT_WOLF) == WORLD_NONE32);
    TRY(take("ball", "take the ball"));
    TRY(op_loc(LOC_WITCH_SHED_DOOR, 1, 0, "leave the shed"));
    if (ag()->p.x != 2933) return fail("out of the shed");
    TRY(talk(NPC_BALL_BOY, "give the ball back"));
    check_done("witch's house", OSRS_QUEST_WITCHSHOUSE, &s);
    CHECK("ball handed over", slot_of(obj("ball")) < 0);
    return 1;
}

static int merlins_crystal(void) {
    Snapshot s = snap(OSRS_QUEST_MERLINSCRYSTAL);
    TRY(talk(NPC_KING_ARTHUR, "talk to king arthur"));
    TRY(choose("I want to become a Knight of the Round Table!"));
    CHECK("merlin's crystal started", var_is(OSRS_QUEST_MERLINSCRYSTAL, 1));
    TRY(talk(NPC_GAWAIN, "talk to sir gawain"));
    TRY(choose("Do you know how Merlin got trapped?"));
    TRY(choose("Thank you for the information."));
    CHECK("gawain", var_is(OSRS_QUEST_MERLINSCRYSTAL, 2));
    TRY(talk(NPC_LANCELOT, "talk to sir lancelot"));
    TRY(choose("Any ideas on how to get into Morgan Le Faye's stronghold?"));
    CHECK("lancelot", var_is(OSRS_QUEST_MERLINSCRYSTAL, 3));
    TRY(op_loc(LOC_MERLIN_CRATE, 2, 1, "hide in arhein's crate"));
    TRY(choose("Yes."));
    TRY(choose("Yes."));
    CHECK("at keep le faye", ag()->p.x == 2778 && ag()->p.y == 3401);
    TRY(kill_npc(NPC_MORDRED, "defeat sir mordred"));
    TRY(choose("Tell me how to untrap Merlin and I might."));
    CHECK("morgan le faye", var_is(OSRS_QUEST_MERLINSCRYSTAL, 4));
    TRY(choose("OK I will go do all that."));
    TRY(op_loc(LOC_THRANTAX_ALTAR, 2, 1, "check the chaos altar"));
    TRY(talk(NPC_CANDLE_MAKER, "ask for a black candle"));
    TRY(choose("Have you got any black candles?"));
    give("bucket_empty", 1);
    give("insect_repellent", 1);
    TRY(use_on_loc("insect_repellent", LOC_MERLIN_BEEHIVE, 0, 1, "repel the bees"));
    TRY(op_loc(LOC_MERLIN_BEEHIVE, 1, 0, "take wax"));
    CHECK("bucket of wax", slot_of(obj("bucket_wax")) >= 0);
    TRY(talk(NPC_CANDLE_MAKER, "trade the wax"));
    give("tinderbox", 1);
    TRY(use_held("tinderbox", "unlit_black_candle", "light the black candle"));
    CHECK("lit black candle", slot_of(obj("lit_black_candle")) >= 0);
    TRY(talk(NPC_LADY_OF_THE_LAKE, "talk to the lady of the lake"));
    TRY(choose("I seek the sword Excalibur."));
    give("bread", 1);
    world_agent_place(W, A, 3015, 3246, 0);
    TRY(click_loc_at(LOC_JEWELLERS_DOOR, 0, 1, -1, 0, "the jeweller's door"));
    TRY(choose("Yes certainly."));
    CHECK("excalibur", slot_of(obj("excalibur")) >= 0 && owned_of(3532) == WORLD_NONE32);
    give("bat_bones", 1);
    world_agent_place(W, A, 2780, 3515, 0);
    step();
    IN[A] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = (uint8_t)slot_of(obj("bat_bones"))};
    TRY(act("drop bat bones on the symbol"));
    CHECK("thrantax appears", owned_of(NPC_THRANTAX) != WORLD_NONE32);
    TRY(choose("Snarthon Candtrick Termanto"));
    CHECK("thrantax bound", var_is(OSRS_QUEST_MERLINSCRYSTAL, 5) && owned_of(NPC_THRANTAX) == WORLD_NONE32);
    TRY(use_on_loc("excalibur", LOC_MERLINS_CRYSTAL, 0, 1, "excalibur on the crystal"));
    CHECK("merlin freed", var_is(OSRS_QUEST_MERLINSCRYSTAL, 6));
    TRY(talk(NPC_KING_ARTHUR, "report to king arthur"));
    check_done("merlin's crystal", OSRS_QUEST_MERLINSCRYSTAL, &s);
    return 1;
}

static int lost_city(void) {
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 31);
    world_skill_set_level(&ag()->p, OSRS_SKILL_WOODCUTTING, 36);
    Snapshot s = snap(OSRS_QUEST_LOSTCITY);
    TRY(talk(NPC_WARRIOR_ADVENTURER, "talk to the warrior"));
    TRY(choose("What are you camped here for?"));
    TRY(choose("What makes you think it's out here?"));
    TRY(choose("If it's hidden how are you planning to find it?"));
    TRY(choose("Looks like you don't know either."));
    CHECK("lost city started", var_is(OSRS_QUEST_LOSTCITY, 1));
    give("bronze_axe", 1);
    TRY(op_loc(LOC_LEPRECHAUN_TREE, 1, 1, "chop the leprechaun's tree"));
    TRY(click_owned(NPC_SHAMUS, 1, -1, "talk to shamus"));
    TRY(choose("How does it fit in a shed then?"));
    CHECK("shamus told", var_is(OSRS_QUEST_LOSTCITY, 2) && owned_of(NPC_SHAMUS) == WORLD_NONE32);
    TRY(op_loc(LOC_DRAMEN_TREE, 1, 1, "chop the dramen tree"));
    TRY(kill_owned(NPC_TREE_SPIRIT, "defeat the tree spirit"));
    CHECK("spirit defeated", var_is(OSRS_QUEST_LOSTCITY, 3));
    TRY(op_loc(LOC_DRAMEN_TREE, 1, 1, "cut a dramen branch"));
    CHECK("branch", var_is(OSRS_QUEST_LOSTCITY, 4) && slot_of(obj("dramen_branch")) >= 0);
    give("knife", 1);
    TRY(use_held("knife", "dramen_branch", "carve the staff"));
    CHECK("staff", var_is(OSRS_QUEST_LOSTCITY, 5));
    TRY(equip("dramen_staff", 1));
    world_agent_place(W, A, 3201, 3169, 0);
    TRY(click_loc_at(LOC_ZANARIS_DOOR, 0, 1, -1, 0, "the shed door with the staff"));
    check_done("lost city", OSRS_QUEST_LOSTCITY, &s);
    CHECK("in zanaris", ag()->p.x == 2452 && ag()->p.y == 4473);
    CHECK("zanaris unlocked", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZANARIS));
    return 1;
}

static int monks_friend(void) {
    Snapshot s = snap(OSRS_QUEST_MONKSFRIEND);
    TRY(talk(NPC_OMAD, "talk to brother omad"));
    TRY(choose("Why can't you sleep, what's wrong?"));
    TRY(choose("Can I help at all?"));
    CHECK("monk's friend started", var_is(OSRS_QUEST_MONKSFRIEND, 10));
    give("childs_blanket", 1);
    TRY(talk(NPC_OMAD, "return the blanket"));
    CHECK("blanket returned", var_is(OSRS_QUEST_MONKSFRIEND, 20));
    TRY(talk(NPC_OMAD, "the party"));
    TRY(choose("Who's Brother Cedric?"));
    TRY(choose("Where should I look?"));
    CHECK("looking for cedric", var_is(OSRS_QUEST_MONKSFRIEND, 30));
    TRY(talk(NPC_CEDRIC, "find cedric"));
    CHECK("cedric wants water", var_is(OSRS_QUEST_MONKSFRIEND, 40));
    give("jug_water", 1);
    TRY(talk(NPC_CEDRIC, "water for cedric"));
    TRY(choose("Yes, I'd be happy to!"));
    CHECK("fixing the cart", var_is(OSRS_QUEST_MONKSFRIEND, 60));
    give("logs", 1);
    TRY(talk(NPC_CEDRIC, "logs for the cart"));
    CHECK("cart fixed", var_is(OSRS_QUEST_MONKSFRIEND, 70));
    TRY(talk(NPC_OMAD, "party"));
    check_done("monk's friend", OSRS_QUEST_MONKSFRIEND, &s);
    return 1;
}

static int fishing_contest(void) {
    world_skill_set_level(&ag()->p, OSRS_SKILL_FISHING, 10);
    Snapshot s = snap(OSRS_QUEST_FISHINGCONTEST);
    TRY(talk(NPC_AUSTRI, "talk to austri"));
    TRY(choose("I was just wondering what was down those stairs?"));
    TRY(choose("Why not?"));
    TRY(choose("If you were my friend I wouldn't mind."));
    TRY(choose("Well, let's be friends!"));
    TRY(choose("And how am I meant to do that?"));
    TRY(choose("Fortunately I'm alright at fishing!"));
    CHECK("fishing contest started", var_is(OSRS_QUEST_FISHINGCONTEST, 1) && slot_of(obj("fishing_competition_pass")) >= 0);
    world_agent_place(W, A, 2643, 3442, 0);
    TRY(click_loc_at(LOC_HEMENSTER_GATE, 0, 1, -1, 0, "show morris the pass"));
    CHECK("through the hemenster gate", ag()->p.x == 2642 && ag()->p.y == 3442);
    give("garlic", 1);
    world_agent_place(W, A, 2637, 3446, 0);
    TRY(use_on_loc("garlic", LOC_GARLIC_PIPE, osrs_world_pack_tile(2637, 3446, 0), 0, "garlic in the pipe"));
    give("coins", 5);
    TRY(talk(NPC_BONZO, "talk to bonzo"));
    TRY(choose("I'll enter the competition please."));
    CHECK("fishing by the pipes", var_is(OSRS_QUEST_FISHINGCONTEST, 3) && !w_inv_count(W, A, obj("coins")));
    give("spade", 1);
    for (int k = 0; k < 3; k++) TRY(op_loc(LOC_RED_VINE, 1, 1, "dig a red vine worm"));
    CHECK("three red vine worms", w_inv_count(W, A, obj("red_vine_worm")) == 3);
    give("fishing_rod", 1);
    for (int k = 0; k < 3; k++) TRY(click_npc(NPC_PIPES_SPOT, 1, -1, "fish by the pipes"));
    CHECK("won the contest", var_is(OSRS_QUEST_FISHINGCONTEST, 4) && slot_of(obj("hemenster_fishing_trophy")) >= 0 &&
                             !w_inv_count(W, A, obj("raw_giant_carp")));
    TRY(talk(NPC_AUSTRI, "the trophy to austri"));
    check_done("fishing contest", OSRS_QUEST_FISHINGCONTEST, &s);
    return 1;
}

static int tree_gnome_village(void) {
    Snapshot s = snap(OSRS_QUEST_TREEGNOMEVILLAGE);
    TRY(talk(NPC_BOLREN, "talk to king bolren"));
    TRY(choose("Can I help at all?"));
    TRY(choose("I would be glad to help."));
    CHECK("tree gnome village started, guided out", var_is(OSRS_QUEST_TREEGNOMEVILLAGE, 1) && ag()->p.x == 2504 && ag()->p.y == 3192);
    TRY(talk(NPC_MONTAI, "talk to commander montai"));
    TRY(choose("Ok, I'll gather some wood."));
    give("logs", 6);
    TRY(talk(NPC_MONTAI, "six logs to montai"));
    CHECK("logs given", var_is(OSRS_QUEST_TREEGNOMEVILLAGE, 3) && !w_inv_count(W, A, obj("logs")));
    TRY(talk(NPC_MONTAI, "montai's next phase"));
    TRY(choose("I'll try my best."));
    CHECK("finding the trackers", var_is(OSRS_QUEST_TREEGNOMEVILLAGE, 4));
    TRY(talk(NPC_TRACKER_1, "tracker 1"));
    TRY(talk(NPC_TRACKER_2, "tracker 2"));
    TRY(talk(NPC_TRACKER_3, "tracker 3"));
    TRY(op_loc(LOC_BALLISTA, 2, 1, "fire the ballista"));
    TRY(choose("0004"));
    TRY(choose("0003"));
    TRY(choose("0005"));
    CHECK("stronghold breached", var_is(OSRS_QUEST_TREEGNOMEVILLAGE, 5));
    world_agent_place(W, A, 2509, 3252, 0);
    TRY(click_loc_at(LOC_CRUMBLED_WALL, 0, 1, -1, 0, "climb the crumbled wall"));
    CHECK("over the wall", ag()->p.x == 2509 && ag()->p.y == 3255);
    world_agent_place(W, A, 2506, 3258, 1);
    TRY(op_loc(LOC_KHAZARD_CHEST, 1, 0, "open the khazard chest"));
    CHECK("orb of protection", var_is(OSRS_QUEST_TREEGNOMEVILLAGE, 6) && slot_of(obj("orb_of_protection")) >= 0);
    TRY(talk(NPC_BOLREN, "the orb to bolren"));
    TRY(choose("I will find the warlord and bring back the orbs."));
    CHECK("first orb returned", var_is(OSRS_QUEST_TREEGNOMEVILLAGE, 7) && slot_of(obj("orb_of_protection")) < 0);
    TRY(talk(NPC_KHAZARD_WARLORD, "talk to the warlord"));
    TRY(kill_owned(7622, "defeat the warlord"));
    CHECK("orbs of protection", var_is(OSRS_QUEST_TREEGNOMEVILLAGE, 8) && slot_of(obj("orbs_of_protection")) >= 0);
    TRY(talk(NPC_BOLREN, "the orbs to bolren"));
    check_done("tree gnome village", OSRS_QUEST_TREEGNOMEVILLAGE, &s);
    return 1;
}

static int grand_tree(void) {
    enum { HAZELMERE = 1422, NARNODE = 1423, GLOUGH = 1424, CHARLIE = 1428, FOREMAN = 1429, BLACK_DEMON = 1432, PILOT = 6091, ANITA = 7180,
           CUPBOARD = 2434, CHEST = 2436, SHIPYARD_GATE = 2438, TRAPDOOR = 2444 };
    Snapshot s = snap(OSRS_QUEST_GRANDTREE);
    TRY(talk(NARNODE, "talk to king narnode"));
    TRY(choose("You seem worried, what's up?"));
    TRY(choose("I'd be happy to help!"));
    CHECK("grand tree started", var_is(OSRS_QUEST_GRANDTREE, 10) && slot_of(obj("grandtree_barksample")) >= 0);
    TRY(talk_from(HAZELMERE, 2678, 3087, 1, "bark sample to hazelmere"));
    CHECK("hazelmere's scroll", var_is(OSRS_QUEST_GRANDTREE, 20) && slot_of(obj("grandtree_scroll")) >= 0);
    TRY(talk(NARNODE, "translate for narnode"));
    const char* answer[6] = {"I think so!", "None of the above.", "None of the above.", "A man came to me with the King's seal.",
                             "I gave the man Daconia rocks.", "And Daconia rocks will kill the tree!"};
    for (int k = 0; k < 6; k++) TRY(choose(answer[k]));
    CHECK("message relayed", var_is(OSRS_QUEST_GRANDTREE, 30));
    TRY(talk(GLOUGH, "warn glough"));
    TRY(talk(NARNODE, "narnode on the prisoner"));
    TRY(talk_ap(CHARLIE, "talk to charlie"));
    CHECK("prisoner heard", var_is(OSRS_QUEST_GRANDTREE, 60));
    TRY(op_loc(CUPBOARD, 1, 1, "search glough's cupboard"));
    CHECK("glough's journal", var_is(OSRS_QUEST_GRANDTREE, 70));
    TRY(talk(GLOUGH, "accuse glough"));
    CHECK("arrested and released", var_is(OSRS_QUEST_GRANDTREE, 80) && ag()->plane == 3);
    world_agent_place(W, A, 2465, 3500, 3);
    step();
    uint32_t pilot = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->s->npc_spawns[i].npc == PILOT && osrs_world_tile_plane(W->s->npc_spawns[i].tile) == 3 && osrs_world_tile_x(W->s->npc_spawns[i].tile) == 2464)
            pilot = i;
    IN[A] = (WorldInput){.handle = pilot, .click = WORLD_CLICK_NPC, .op = 3};
    TRY(act("the glider pilot"));
    TRY(choose("Take me to Karamja please!"));
    CHECK("on karamja", ag()->p.x == 2917 && ag()->p.y == 3058);
    world_agent_place(W, A, 2944, 3041, 0);
    TRY(click_loc_at(SHIPYARD_GATE, osrs_world_pack_tile(2945, 3041, 0), 1, -1, 0, "the shipyard gate"));
    const char* password[4] = {"Glough sent me.", "Ka.", "Lu.", "Min."};
    for (int k = 0; k < 4; k++) TRY(choose(password[k]));
    CHECK("in the shipyard", ag()->p.x == 2945);
    TRY(talk(FOREMAN, "talk to the foreman"));
    const char* quiz[3] = {"Sadly his wife is no longer with us!", "He loves worm holes.", "Anita."};
    for (int k = 0; k < 3; k++) TRY(choose(quiz[k]));
    CHECK("lumber order", var_is(OSRS_QUEST_GRANDTREE, 90) && slot_of(obj("grandtree_order")) >= 0);
    TRY(talk_ap(CHARLIE, "charlie's clue"));
    TRY(talk(ANITA, "talk to anita"));
    CHECK("glough's key", var_is(OSRS_QUEST_GRANDTREE, 100) && slot_of(obj("grandtree_gloughskey")) >= 0);
    world_agent_place(W, A, 2482, 3463, 1);
    TRY(use_on_loc("grandtree_gloughskey", CHEST, osrs_world_pack_tile(2482, 3462, 1), 0, "key on glough's chest"));
    CHECK("invasion plans", var_is(OSRS_QUEST_GRANDTREE, 110));
    TRY(talk(NARNODE, "plans to narnode"));
    CHECK("twigs", var_is(OSRS_QUEST_GRANDTREE, 120));
    const char* twig[4] = {"grandtree_twigt", "grandtree_twigu", "grandtree_twigz", "grandtree_twigo"};
    for (int k = 0; k < 4; k++) {
        world_agent_place(W, A, 2485 + (uint32_t)k, 3467, 2);
        step();
        IN[A] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = (uint8_t)slot_of(obj(twig[k]))};
        TRY(act(twig[k]));
    }
    CHECK("trapdoor unlocked", var_is(OSRS_QUEST_GRANDTREE, 130));
    TRY(op_loc(TRAPDOOR, 1, 1, "climb down the trapdoor"));
    TRY(kill_owned(BLACK_DEMON, "defeat the black demon"));
    CHECK("black demon defeated", var_is(OSRS_QUEST_GRANDTREE, 140));
    TRY(talk(NARNODE, "narnode after the demon"));
    CHECK("searching for daconia", var_is(OSRS_QUEST_GRANDTREE, 150));
    static const uint32_t root[15][3] = {{1985, 2456, 9886}, {1986, 2457, 9881}, {1986, 2455, 9874}, {1985, 2443, 9878}, {1986, 2439, 9881},
                                         {1986, 2444, 9893}, {1985, 2452, 9893}, {1986, 2465, 9891}, {1986, 2468, 9890}, {1985, 2467, 9896},
                                         {1985, 2473, 9897}, {1986, 2481, 9904}, {1985, 2485, 9885}, {1985, 2490, 9889}, {1986, 2467, 9872}};
    int searched = 0;
    for (int k = 0; k < 15 && slot_of(obj("grandtree_daconiarock")) < 0; k++, searched++) {
        WorldLoc l = find_loc(root[k][0], osrs_world_pack_tile(root[k][1], root[k][2], 0));
        place_op(l);
        step();
        IN[A] = (WorldInput){.tile = l.tile, .type = l.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = l.shape_angle};
        for (int t = 0; t < 40; t++) step();
    }
    CHECK("daconia rock found", slot_of(obj("grandtree_daconiarock")) >= 0 && searched >= 1);
    TRY(talk(NARNODE, "daconia to narnode"));
    check_done("the grand tree", OSRS_QUEST_GRANDTREE, &s);
    return 1;
}

/* The stat_random steps (railings, cannon parts) retry until the roll succeeds; a step that never succeeds in 60 tries fails. */
static int dwarf_cannon(void) {
    enum { LAWGOF = 5191, NULODION = 1400, LOLLK = 5190, CAVE = 2, CRATE = 1, CANNON = 15597, RAILING_1 = 15590 };
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SMITHING, 99);
    Snapshot s = snap(OSRS_QUEST_DWARFCANNON);
    TRY(talk(LAWGOF, "talk to captain lawgof"));
    TRY(choose("Yeah, I'd love to help."));
    CHECK("dwarf cannon started, six railings", var_is(OSRS_QUEST_DWARFCANNON, 1) && w_inv_count(W, A, obj("mcannonrailing1_obj")) == 6);
    for (uint32_t r = 0; r < 6; r++) {
        uint32_t held = w_inv_count(W, A, obj("mcannonrailing1_obj"));
        for (int t = 0; t < 60 && w_inv_count(W, A, obj("mcannonrailing1_obj")) == held; t++) {
            TRY(op_loc(RAILING_1 + r, 1, 1, "inspect a railing"));
            TRY(choose("Try to replace the railing."));
            ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
        }
        CHECK("railing replaced", w_inv_count(W, A, obj("mcannonrailing1_obj")) == held - 1);
    }
    TRY(talk(LAWGOF, "railings done"));
    CHECK("watch tower", var_is(OSRS_QUEST_DWARFCANNON, 2));
    world_agent_place(W, A, 2567, 3444, 2);
    step();
    TRY(take("mcannonremains", "take the dwarf remains"));
    TRY(talk(LAWGOF, "remains to lawgof"));
    CHECK("goblin cave", var_is(OSRS_QUEST_DWARFCANNON, 3));
    TRY(op_loc(CAVE, 1, 1, "enter the goblin cave"));
    CHECK("in the cave", var_is(OSRS_QUEST_DWARFCANNON, 4) && ag()->p.x == 2620 && ag()->p.y == 9797);
    TRY(op_loc(CRATE, 1, 1, "search the crate"));
    CHECK("lollk freed", var_is(OSRS_QUEST_DWARFCANNON, 5) && owned_of(LOLLK) == WORLD_NONE32);
    TRY(talk(LAWGOF, "lollk returned"));
    TRY(choose("Ok, I'll see what I can do."));
    TRY(op_loc(CANNON, 1, 1, "inspect the cannon"));
    CHECK("cannon inspected", var_is(OSRS_QUEST_DWARFCANNON, 7));
    const char* part[4] = {"Pipe", "Barrel", "Axle", "Shaft"};
    for (int k = 0; k < 4; k++) {
        uint32_t xp = ag()->p.xp_tenths[OSRS_SKILL_CRAFTING];
        for (int t = 0; t < 60 && ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] == xp; t++) {
            TRY(op_loc(CANNON, 1, 0, "inspect the cannon"));
            if (at_menu()) TRY(choose(part[k]));
        }
        CHECK("cannon part fixed", ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] == xp + 12);
    }
    TRY(op_loc(CANNON, 1, 0, "the cannon works"));
    CHECK("cannon repaired", var_is(OSRS_QUEST_DWARFCANNON, 8));
    s = snap(OSRS_QUEST_DWARFCANNON);
    TRY(talk(LAWGOF, "show lawgof the cannon"));
    TRY(choose("Ok then, just for you!"));
    TRY(talk(NULODION, "talk to nulodion"));
    CHECK("notes and mould", var_is(OSRS_QUEST_DWARFCANNON, 10));
    TRY(talk(LAWGOF, "mould and notes to lawgof"));
    check_done("dwarf cannon", OSRS_QUEST_DWARFCANNON, &s);
    return 1;
}

/* Dragon Slayer I from the chain: the agent's quest points are exactly the cache QP of the content quests it completed (nothing
   seeded), and with 32 or more it walks into the Champions' Guild and the Guildmaster starts the quest. Below 32 the start is out of
   reach organically and the test reports the shortfall. */
static int dragon_slayer_organic(void) {
    int qp = 0, done = 0;
    for (int i = 0; i < OSRS_QUEST_CONTENT_COUNT; i++) {
        int q = OSRS_QUEST_CONTENT_QUESTS[i];
        if (osrs_quest_status(ag()->quest, q) == OSRS_QUEST_DONE) qp += OSRS_QUEST_DEFS[q].qp, done++;
    }
    ASSERT_INT_EQ("chain qp is the done content quests' qp", (int)osrs_quest_points(ag()->quest), qp);
    printf("    organic chain: %d content quests done, %d qp\n", done, qp);
    if (qp < 32) {
        printf("    dragon slayer i start needs 32 qp: %d short\n", 32 - qp);
        return 1;
    }
    world_agent_place(W, A, 3191, 3363, 0);
    step();
    TRY(click_loc_at(LOC_CHAMPION_DOOR, osrs_world_pack_tile(3191, 3363, 0), 1, -1, 0, "champions guild door on chain qp"));
    CHECK("into the guild on chain qp", ag()->p.x == 3191 && ag()->p.y == 3362);
    TRY(talk(NPC_GUILDMASTER, "guildmaster on chain qp"));
    TRY(choose("Can I have a quest?"));
    TRY(choose("Yes."));
    CHECK("dragon slayer i started organically", var_is(OSRS_QUEST_DRAGONSLAYER1, 1));
    return 1;
}

/* Agent `from` drops count held `item`s where it stands; once they go public (wiki Drop: tradeables after 100 ticks), agent `to`
   stands there and takes them. The client-faithful hand-over between two cooperating agents. */
static int hand_over(uint32_t from, uint32_t to, const char* item, int count) {
    uint32_t keep = A;
    A = from;
    for (int k = 0; k < count; k++) {
        int s = slot_of(obj(item));
        if (s < 0) return fail(item);
        IN[A] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = (uint8_t)s};
        step();
    }
    uint32_t x = (uint32_t)ag()->p.x, y = (uint32_t)ag()->p.y, plane = ag()->plane;
    for (int t = 0; t < 101; t++) step();
    A = to;
    world_agent_place(W, A, x, y, plane);
    step();
    for (int k = 0; k < count; k++) TRY(take(item, item));
    A = keep;
    return 1;
}

/* Two agents, one per gang (wiki Shield of Arrav: the quest needs a partner from the other gang), through both gangs to each half,
   then the live ending (wiki Half certificate): each takes its own half to the curator for 2 tradeable half certificates, the halves
   change hands by drop and take, each agent joins one left and one right half and shows the certificate to the King. */
static int shield_of_arrav(void) {
    enum { RELDO = 6203, BARAEK = 2881, STRAVEN = 5212, KATRINE = 5210, TRAMP = 5209, BOOKCASE = 2402,
           PHOENIX_CHEST = 2403, STORE_DOOR = 2398, BLACKARM_CUPBOARD = 2400, CURATOR = 5214, KING_ROALD = 5215 };
    const uint32_t P = A, B = 3;
    A = B;
    osrs_obj_inv_clear(&ag()->inv);
    A = P;
    give("coins", 20);
    TRY(talk(RELDO, "talk to reldo"));
    TRY(choose("I'm in search of a quest."));
    CHECK("shield of arrav started", osrs_quest_status(ag()->quest, OSRS_QUEST_SHIELDOFARRAV) == OSRS_QUEST_IN_PROGRESS);
    TRY(op_loc(BOOKCASE, 1, 1, "search the bookcase"));
    TRY(held_op("the_shield_of_arrav", 1, "read the shield of arrav"));
    TRY(talk(RELDO, "reldo after the book"));
    TRY(talk(BARAEK, "talk to baraek"));
    TRY(choose("Can you tell me where I can find the Phoenix Gang?"));
    TRY(choose("Okay. Have 20 gold coins."));
    TRY(talk(STRAVEN, "talk to straven"));
    TRY(choose("I know who you are!"));
    TRY(choose("I'd like to offer you my services."));
    give("intelligence_report", 1);
    TRY(talk(STRAVEN, "the report to straven"));
    CHECK("phoenix gang joined", slot_of(obj("phoenixkey2")) >= 0);
    TRY(op_loc(PHOENIX_CHEST, 1, 1, "search the phoenix chest"));
    CHECK("half a shield (phoenix)", slot_of(obj("arravshield1")) >= 0);
    TRY(use_on_loc("phoenixkey2", STORE_DOOR, 0, 1, "key on the weapon store door"));
    world_agent_place(W, A, 3244, 3384, 1);
    step();
    for (int k = 0; k < 2; k++) {
        int held = (int)w_inv_count(W, A, obj("phoenix_crossbow"));
        for (int t = 0; t < 200 && (int)w_inv_count(W, A, obj("phoenix_crossbow")) == held; t++) {
            for (uint16_t i = 0; i < W->obj_used; i++)
                if (W->objs[i].obj == obj("phoenix_crossbow") && world_obj_visible(W, &W->objs[i], A)) {
                    TRY(take("phoenix_crossbow", "take a phoenix crossbow"));
                    break;
                }
            if ((int)w_inv_count(W, A, obj("phoenix_crossbow")) == held) step();
        }
    }
    CHECK("two phoenix crossbows", w_inv_count(W, A, obj("phoenix_crossbow")) == 2);
    TRY(hand_over(P, B, "phoenix_crossbow", 2));
    A = B;
    TRY(talk(TRAMP, "talk to charlie the tramp"));
    TRY(choose("Is there anything down this alleyway?"));
    TRY(choose("Do you think they would let me join?"));
    TRY(talk(KATRINE, "talk to katrine"));
    const char* katrine[5] = {"I've heard you're the Black Arm Gang.", "I'd rather not reveal my sources.", "I want to become a member of your gang.",
                              "Well, you can give me a try can't you?", "Ok, no problem."};
    for (int k = 0; k < 5; k++) TRY(choose(katrine[k]));
    TRY(talk(KATRINE, "crossbows to katrine"));
    CHECK("black arm gang joined", w_inv_count(W, A, obj("phoenix_crossbow")) == 0);
    TRY(op_loc(BLACKARM_CUPBOARD, 1, 1, "search the black arm cupboard"));
    CHECK("half a shield (black arm)", slot_of(obj("arravshield2")) >= 0);
    TRY(talk_from(CURATOR, 3257, 3449, 0, "black arm half to the curator"));
    CHECK("two right half certificates", w_inv_count(W, A, obj("arravcertificate_rht")) == 2 && slot_of(obj("arravshield2")) < 0);
    A = P;
    TRY(talk_from(CURATOR, 3257, 3449, 0, "phoenix half to the curator"));
    CHECK("two left half certificates", w_inv_count(W, A, obj("arravcertificate_lft")) == 2 && slot_of(obj("arravshield1")) < 0);
    TRY(hand_over(P, B, "arravcertificate_lft", 1));
    A = B;
    TRY(use_held("arravcertificate_lft", "arravcertificate_rht", "join the halves (black arm)"));
    CHECK("certificate (black arm)", w_inv_count(W, A, obj("arravcertificate")) == 1);
    TRY(hand_over(B, P, "arravcertificate_lft", 1));
    TRY(hand_over(B, P, "arravcertificate_rht", 1));
    Snapshot sb = snap(OSRS_QUEST_SHIELDOFARRAV);
    TRY(talk(KING_ROALD, "certificate to the king (black arm)"));
    check_done("shield of arrav (black arm)", OSRS_QUEST_SHIELDOFARRAV, &sb);
    A = P;
    TRY(use_held("arravcertificate_lft", "arravcertificate_rht", "join the halves (phoenix)"));
    CHECK("certificate (phoenix)", w_inv_count(W, A, obj("arravcertificate")) == 1);
    Snapshot sp = snap(OSRS_QUEST_SHIELDOFARRAV);
    TRY(talk(KING_ROALD, "certificate to the king (phoenix)"));
    check_done("shield of arrav (phoenix)", OSRS_QUEST_SHIELDOFARRAV, &sp);
    return 1;
}

static int door_with_key(const char* key, uint32_t door, uint16_t npc) {
    TRY(kill_npc(npc, key));
    TRY(take(key, key));
    return use_on_loc(key, door, 0, 0, key);
}

static int dragon_slayer(void) {
    uint32_t door = osrs_world_pack_tile(3191, 3363, 0);
    world_agent_place(W, A, 3191, 3363, 0);
    step();
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 31;
    TRY(click_loc_at(LOC_CHAMPION_DOOR, door, 1, -1, 0, "champions guild door at 31 qp"));
    CHECK("31 qp: the guild door keeps the agent out", ag()->p.x == 3191 && ag()->p.y == 3363);
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 32;
    TRY(click_loc_at(LOC_CHAMPION_DOOR, door, 1, -1, 0, "champions guild door at 32 qp"));
    CHECK("32 qp: through the guild door", ag()->p.x == 3191 && ag()->p.y == 3362);
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 0;
    TRY(click_loc_at(LOC_CHAMPION_DOOR, door, 1, -1, 0, "leave the champions guild"));
    CHECK("leaving needs no quest points", ag()->p.x == 3191 && ag()->p.y == 3363);
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 31;
    TRY(talk(NPC_GUILDMASTER, "guildmaster at 31 qp"));
    TRY(choose("Can I have a quest?"));
    TRY(choose("Yes."));
    CHECK("31 qp refuses the start", osrs_quest_status(ag()->quest, OSRS_QUEST_DRAGONSLAYER1) == OSRS_QUEST_NOT_STARTED);
    CHECK("champions guild locked", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_CHAMPIONS_GUILD));
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 32;
    CHECK("champions guild open", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_CHAMPIONS_GUILD));
    Snapshot s = snap(OSRS_QUEST_DRAGONSLAYER1);
    TRY(talk(NPC_GUILDMASTER, "guildmaster"));
    TRY(choose("Can I have a quest?"));
    TRY(choose("Yes."));
    TRY(talk(NPC_OZIACH, "oziach"));
    TRY(choose("Can you sell me a rune platebody?"));
    TRY(choose("The Guildmaster of the Champions' Guild told me."));
    TRY(choose("I thought you were going to give me a quest."));
    TRY(choose("A dragon, that sounds like fun."));
    CHECK("oziach", var_is(OSRS_QUEST_DRAGONSLAYER1, 2));
    TRY(talk(NPC_GUILDMASTER, "guildmaster again"));
    TRY(choose("I talked to Oziach..."));
    const char* pieces[3] = {"Where is Melzar's map piece?", "Where is Thalzar's map piece?", "Where is Lozar's map piece?"};
    for (int i = 0; i < 3; i++) {
        TRY(choose("Where can I find a map to Crandor?"));
        TRY(choose(pieces[i]));
    }
    TRY(choose("What kind of ship do I need?"));
    TRY(choose("Okay, I'll get going!"));
    CHECK("melzar's key", slot_of(obj("melzarkey")) >= 0);
    TRY(talk(NPC_ORACLE, "oracle"));
    TRY(choose("I seek a piece of the map to the island of Crandor."));
    const char* door_items[4] = {"silk", "lobster_pot", "bowl_unfired", "wizards_mind_bomb"};
    for (int i = 0; i < 4; i++) {
        give(door_items[i], 1);
        if (!i) world_agent_place(W, A, 3049, 9840, 0);
        TRY(use_on_loc(door_items[i], LOC_MAGIC_DOOR, 0, 0, door_items[i]));
    }
    TRY(op_loc(LOC_ORACLE_CHEST, 1, 0, "oracle chest"));
    CHECK("thalzar's piece", slot_of(obj("mappart3")) >= 0);
    WorldLoc front = find_loc(LOC_MELZAR_DOOR, 0);
    place_near(osrs_world_tile_x(front.tile), osrs_world_tile_y(front.tile), 0);
    TRY(op_loc(LOC_MELZAR_DOOR, 1, 0, "melzar's door"));
    TRY(door_with_key("redkey", LOC_RED_DOOR, NPC_RAT_KEY));
    TRY(door_with_key("orangekey", LOC_ORANGE_DOOR, NPC_GHOST_KEY));
    TRY(door_with_key("yellowkey", LOC_YELLOW_DOOR, NPC_SKELETON_KEY));
    TRY(door_with_key("bluekey", LOC_BLUE_DOOR, NPC_ZOMBIE_KEY));
    TRY(door_with_key("magentakey", LOC_MAGENTA_DOOR, NPC_MELZAR));
    TRY(door_with_key("greenkey", LOC_GREEN_DOOR, NPC_DEMON_KEY));
    TRY(op_loc(LOC_MAZE_CHEST, 1, 1, "maze chest"));
    CHECK("melzar's piece", slot_of(obj("mappart1")) >= 0);
    give("coins", 12000);
    TRY(talk(NPC_WORMBRAIN, "wormbrain"));
    TRY(choose("I believe you've got a piece of map that I need."));
    TRY(choose("I suppose I could pay you for the map piece..."));
    TRY(choose("Alright then, 10,000 it is."));
    CHECK("lozar's piece", slot_of(obj("mappart2")) >= 0 && w_inv_count(W, A, obj("coins")) == 2000);
    TRY(use_held("mappart1", "mappart2", "join the map"));
    CHECK("map", slot_of(obj("dragonmap")) >= 0 && slot_of(obj("mappart3")) < 0);
    TRY(talk(NPC_KLARENSE, "klarense"));
    TRY(choose("I'd like to buy her."));
    TRY(choose("Yep, sounds good."));
    CHECK("ship bought", var_is(OSRS_QUEST_DRAGONSLAYER1, 3) && !w_inv_count(W, A, obj("coins")));
    give("woodplank", 3), give("nails", 90), give("hammer", 1);
    for (int i = 0; i < 3; i++) TRY(op_loc(LOC_SHIPHOLE, 1, i == 0, "repair the hull"));
    CHECK("hull repaired", !w_inv_count(W, A, obj("woodplank")) && !w_inv_count(W, A, obj("nails")));
    TRY(talk(NPC_NED, "ned"));
    TRY(choose("You're a sailor? Could you take me to Crandor?"));
    CHECK("ned has the map", var_is(OSRS_QUEST_DRAGONSLAYER1, 7));
    TRY(talk(NPC_NED_ON_SHIP, "ned on the ship"));
    TRY(choose("Yep lets go!"));
    CHECK("crandor", var_is(OSRS_QUEST_DRAGONSLAYER1, 8) && ag()->p.x == 2851 && ag()->p.y == 3235);
    CHECK("elvarg seen", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_ELVARG) == 8033);
    TRY(kill_npc(NPC_ELVARG, "elvarg"));
    CHECK("elvarg slain", var_is(OSRS_QUEST_DRAGONSLAYER1, 9));
    TRY(talk(NPC_OZIACH, "oziach, dragon slain"));
    check_done("dragon slayer i", OSRS_QUEST_DRAGONSLAYER1, &s);
    CHECK("rune platebody gate", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_RUNE_PLATEBODY));
    return 1;
}

static int imp_catcher(void) {
    Snapshot s = snap(OSRS_QUEST_IMPCATCHER);
    TRY(talk(NPC_MIZGOG, "talk to mizgog"));
    TRY(choose("Give me a quest please."));
    TRY(choose("Yes."));
    CHECK("imp started", var_is(OSRS_QUEST_IMPCATCHER, 1));
    give("red_bead", 1), give("yellow_bead", 1), give("black_bead", 1);
    TRY(talk(NPC_MIZGOG, "three beads"));
    CHECK("three beads keep the quest open", var_is(OSRS_QUEST_IMPCATCHER, 1) && w_inv_count(W, A, obj("red_bead")) == 1);
    give("white_bead", 1);
    TRY(talk(NPC_MIZGOG, "four beads"));
    check_done("imp catcher", OSRS_QUEST_IMPCATCHER, &s);
    CHECK("beads taken", !w_inv_count(W, A, obj("white_bead")));
    CHECK("mizgog post view", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_MIZGOG) == 7747);
    return 1;
}

static int witchs_potion(void) {
    Snapshot s = snap(OSRS_QUEST_WITCHSPOTION);
    TRY(talk(NPC_HETTY, "talk to hetty"));
    TRY(choose("I am in search of a quest."));
    TRY(choose("Yes."));
    CHECK("hetty started", var_is(OSRS_QUEST_WITCHSPOTION, 1));
    TRY(kill_npc(NPC_RAT, "rat"));
    TRY(take("rats_tail", "take the rat's tail"));
    give("onion", 1), give("eye_of_newt", 1);
    TRY(talk(NPC_HETTY, "three ingredients"));
    CHECK("three ingredients are kept", var_is(OSRS_QUEST_WITCHSPOTION, 1) && w_inv_count(W, A, obj("onion")) == 1);
    give("burnt_meat", 1);
    TRY(talk(NPC_HETTY, "all ingredients"));
    CHECK("ingredients given", var_is(OSRS_QUEST_WITCHSPOTION, 2) && !w_inv_count(W, A, obj("rats_tail")));
    TRY(op_loc(LOC_HETTY_CAULDRON, 1, 1, "drink from the cauldron"));
    check_done("witch's potion", OSRS_QUEST_WITCHSPOTION, &s);
    return 1;
}

static int dorics_quest(void) {
    Snapshot s = snap(OSRS_QUEST_DORICS);
    TRY(talk(NPC_DORIC, "talk to doric"));
    TRY(choose("I wanted to use your anvils."));
    TRY(choose("Yes."));
    TRY(choose("Certainly, I'll be right back!"));
    CHECK("doric started with a pickaxe", var_is(OSRS_QUEST_DORICS, 10) && w_inv_count(W, A, obj("bronze_pickaxe")) == 1);
    give("clay", 6), give("copper_ore", 4), give("iron_ore", 1);
    TRY(talk(NPC_DORIC, "one iron short"));
    TRY(choose("Certainly, I'll be right back!"));
    CHECK("short hand-in keeps everything", var_is(OSRS_QUEST_DORICS, 10) && w_inv_count(W, A, obj("clay")) == 6);
    give("iron_ore", 1);
    TRY(talk(NPC_DORIC, "hand the materials in"));
    check_done("doric's quest", OSRS_QUEST_DORICS, &s);
    CHECK("materials taken", !w_inv_count(W, A, obj("clay")) && !w_inv_count(W, A, obj("iron_ore")));
    CHECK("doric's anvils", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DORICS_ANVILS));
    return 1;
}

static int romeo_juliet(void) {
    Snapshot s = snap(OSRS_QUEST_ROMEOANDJULIET);
    TRY(talk(NPC_ROMEO, "talk to romeo"));
    TRY(choose("Yes, I have seen her actually!"));
    TRY(choose("Yes."));
    TRY(choose("Ok, thanks."));
    TRY(talk(NPC_JULIET, "talk to juliet"));
    CHECK("message", var_is(OSRS_QUEST_ROMEOANDJULIET, 20) && slot_of(obj("julietmessage")) >= 0);
    TRY(talk(NPC_ROMEO, "message to romeo"));
    TRY(choose("Ok, thanks."));
    CHECK("message passed", var_is(OSRS_QUEST_ROMEOANDJULIET, 30) && slot_of(obj("julietmessage")) < 0);
    TRY(talk(NPC_LAWRENCE, "father lawrence"));
    TRY(talk(NPC_APOTHECARY, "apothecary"));
    TRY(choose("Talk about Romeo & Juliet."));
    TRY(choose("Ok, thanks."));
    CHECK("apothecary asked", var_is(OSRS_QUEST_ROMEOANDJULIET, 50));
    give("cadavaberries", 1);
    TRY(talk(NPC_APOTHECARY, "apothecary with berries"));
    TRY(choose("Talk about Romeo & Juliet."));
    CHECK("cadava potion", slot_of(obj("cadava")) >= 0 && slot_of(obj("cadavaberries")) < 0);
    TRY(talk(NPC_JULIET, "potion to juliet"));
    CHECK("juliet in the crypt", var_is(OSRS_QUEST_ROMEOANDJULIET, 60));
    TRY(talk(NPC_ROMEO, "romeo to the crypt"));
    check_done("romeo & juliet", OSRS_QUEST_ROMEOANDJULIET, &s);
    return 1;
}

/* Passes an Ernest basement door (a centrepiece crossed along its angle's axis): placed on the tile behind it, out on the tile across when
   into_across, else the reverse; checks where the agent comes out. */
static int ernest_door(uint32_t door, int into_across, const char* what) {
    WorldLoc l = find_loc(door, 0);
    int x = (int)osrs_world_tile_x(l.tile), y = (int)osrs_world_tile_y(l.tile);
    static const int across[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    int s = into_across ? 1 : -1, dx = s * across[l.shape_angle & 3][0], dy = s * across[l.shape_angle & 3][1];
    world_agent_place(W, A, (uint32_t)(x - dx), (uint32_t)(y - dy), 0);
    step();
    TRY(click_loc_at(door, l.tile, 1, -1, 0, what));
    return ag()->p.x == x + dx && ag()->p.y == y + dy ? 1 : fail(what);
}

static int ernest_the_chicken(void) {
    Snapshot s = snap(OSRS_QUEST_ERNESTTHECHICKEN);
    TRY(talk(NPC_VERONICA, "talk to veronica"));
    TRY(choose("Aha, sounds like a quest. I'll help."));
    TRY(talk(NPC_ODDENSTEIN, "talk to oddenstein"));
    TRY(choose("I'm looking for a guy called Ernest."));
    TRY(choose("Change him back this instant!"));
    CHECK("ernest is a chicken", var_is(OSRS_QUEST_ERNESTTHECHICKEN, 2));
    int hp = ag()->p.current[OSRS_SKILL_HITPOINTS];
    TRY(op_loc(LOC_FOUNTAIN, 1, 1, "fountain with piranhas"));
    CHECK("piranhas bite", ag()->p.current[OSRS_SKILL_HITPOINTS] == hp - 1 && slot_of(obj("pressure_gauge")) < 0);
    give("poison", 1), give("fish_food", 1);
    TRY(use_held("poison", "fish_food", "poison the fish food"));
    TRY(use_on_loc("poisoned_fish_food", LOC_FOUNTAIN, 0, 0, "poison the fountain"));
    TRY(op_loc(LOC_FOUNTAIN, 1, 0, "search the fountain"));
    CHECK("pressure gauge", slot_of(obj("pressure_gauge")) >= 0);
    give("spade", 1);
    world_agent_place(W, A, 3086, 3361, 0);
    step();
    TRY(use_on_loc("spade", LOC_COMPOST, 0, 0, "dig the compost"));
    CHECK("closet key", slot_of(obj("closet_key")) >= 0);
    world_agent_place(W, A, 3107, 3367, 0);
    step();
    TRY(use_on_loc("closet_key", LOC_CLOSET_DOOR, 0, 0, "unlock the closet"));
    CHECK("through the closet door", ag()->p.x == 3108 && ag()->p.y == 3367);
    TRY(take("rubber_tube", "rubber tube"));
    TRY(op_loc(LOC_LEVER_B, 1, 1, "pull lever b"));
    TRY(op_loc(LOC_LEVER_A, 1, 1, "pull lever a"));
    CHECK("a and b down open only 4to7", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, LOC_ERNEST_DOOR_4TO7) == 11450 &&
        world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, LOC_ERNEST_DOOR_4TO5) == 11449);
    TRY(ernest_door(LOC_ERNEST_DOOR_4TO7, 0, "door 4to7 with a and b down"));
    TRY(op_loc(LOC_LEVER_D, 1, 1, "pull lever d"));
    CHECK("d down closes 4to7", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, LOC_ERNEST_DOOR_4TO7) == 11449);
    TRY(ernest_door(LOC_ERNEST_DOOR_4TO5, 1, "door 4to5 with a, b and d down"));
    TRY(ernest_door(LOC_ERNEST_DOOR_5TO8, 1, "door 5to8 with c up and d down"));
    TRY(op_loc(LOC_LEVER_F, 1, 1, "pull lever f"));
    TRY(ernest_door(LOC_ERNEST_DOOR_8TO9, 1, "door 8to9 with e up and f down"));
    TRY(take("oil_can", "oil can"));
    TRY(talk(NPC_ODDENSTEIN, "parts to oddenstein"));
    check_done("ernest the chicken", OSRS_QUEST_ERNESTTHECHICKEN, &s);
    return 1;
}

static int restless_ghost(void) {
    Snapshot s = snap(OSRS_QUEST_RESTLESSGHOST);
    TRY(talk(NPC_FATHER_AERECK, "talk to father aereck"));
    TRY(choose("I'm looking for a quest!"));
    TRY(choose("Yes"));
    TRY(talk(NPC_FATHER_URHNEY, "talk to father urhney"));
    TRY(choose("Father Aereck sent me to talk to you."));
    TRY(choose("He's got a ghost haunting his graveyard."));
    CHECK("ghostspeak amulet", var_is(OSRS_QUEST_RESTLESSGHOST, 2) && slot_of(obj("amulet_of_ghostspeak")) >= 0);
    TRY(equip("amulet_of_ghostspeak", 1));
    CHECK("no ghost before the coffin opens", owned_of(NPC_RESTLESS_GHOST) == WORLD_NONE32);
    TRY(op_loc(LOC_GHOST_COFFIN, 1, 1, "open the coffin"));
    TRY(click_owned(NPC_RESTLESS_GHOST, 1, -1, "talk to the ghost"));
    TRY(choose("Yep, now tell me what the problem is."));
    CHECK("ghost wants its skull", var_is(OSRS_QUEST_RESTLESSGHOST, 3));
    TRY(op_loc(LOC_GHOST_ALTAR, 1, 1, "search the altar"));
    CHECK("ghost's skull", var_is(OSRS_QUEST_RESTLESSGHOST, 4) && slot_of(obj("ghostskull")) >= 0);
    TRY(use_on_loc("ghostskull", LOC_GHOST_COFFIN, 0, 1, "skull in the coffin"));
    check_done("the restless ghost", OSRS_QUEST_RESTLESSGHOST, &s);
    CHECK("released ghost left", owned_of(NPC_RESTLESS_GHOST) == WORLD_NONE32);
    TRY(op_loc(LOC_GHOST_COFFIN, 1, 1, "open the coffin when done"));
    CHECK("no ghost once done", owned_of(NPC_RESTLESS_GHOST) == WORLD_NONE32);
    return 1;
}

static int use_on_npc(const char* item, uint16_t npc, const char* what) {
    int s = slot_of(obj(item));
    if (s < 0) return fail(what);
    return click_npc(npc, 0, s, what);
}

static int goblin_diplomacy(void) {
    Snapshot s = snap(OSRS_QUEST_GOBLINDIPLOMACY);
    TRY(talk(NPC_BENTNOZE, "talk to the generals"));
    TRY(choose("Yes, he looks fat."));
    TRY(choose("Do you want me to pick an armour colour for you?"));
    TRY(choose("What about a different colour?"));
    TRY(choose("Yes."));
    TRY(choose("Okay, I'll be back soon."));
    CHECK("gobdip started", var_is(OSRS_QUEST_GOBLINDIPLOMACY, 1));
    TRY(op_loc(LOC_GOB_CRATE_1, 1, 1, "crate one"));
    TRY(op_loc(LOC_GOB_CRATE_2, 1, 1, "crate two"));
    TRY(op_loc(LOC_GOB_CRATE_3, 1, 1, "crate three"));
    CHECK("three goblin mails", w_inv_count(W, A, obj("goblin_armour")) == 3);
    TRY(op_loc(LOC_GOB_CRATE_1, 1, 1, "crate one again"));
    CHECK("searched crate is empty", w_inv_count(W, A, obj("goblin_armour")) == 3);
    give("reddye", 1), give("yellowdye", 1), give("bluedye", 1);
    TRY(use_held("reddye", "yellowdye", "mix orange dye"));
    TRY(use_held("orangedye", "goblin_armour", "dye orange"));
    TRY(use_held("bluedye", "goblin_armour", "dye blue"));
    TRY(use_on_npc("goblin_armour_darkblue", NPC_WARTFACE, "blue first is the wrong colour"));
    CHECK("wrong colour kept", var_is(OSRS_QUEST_GOBLINDIPLOMACY, 1) && slot_of(obj("goblin_armour_darkblue")) >= 0);
    TRY(use_on_npc("goblin_armour_orange", NPC_WARTFACE, "orange armour"));
    TRY(use_on_npc("goblin_armour_darkblue", NPC_BENTNOZE, "blue armour"));
    TRY(use_on_npc("goblin_armour", NPC_BENTNOZE, "brown armour"));
    check_done("goblin diplomacy", OSRS_QUEST_GOBLINDIPLOMACY, &s);
    return 1;
}

static int vampyre_slayer(void) {
    Snapshot s = snap(OSRS_QUEST_VAMPYRESLAYER);
    TRY(talk(NPC_MORGAN, "talk to morgan"));
    TRY(choose("Yes."));
    TRY(choose("Alright, I'll see about paying him a visit."));
    TRY(talk(NPC_HARLOW, "talk to harlow"));
    TRY(choose("I need your help dealing with a vampyre."));
    give("beer", 1);
    TRY(talk(NPC_HARLOW, "beer for harlow"));
    TRY(choose("Yes, here you go."));
    TRY(choose("I'd best get going."));
    CHECK("stake", var_is(OSRS_QUEST_VAMPYRESLAYER, 2) && slot_of(obj("stake")) >= 0);
    TRY(op_loc(LOC_VAMP_COFFIN, 1, 1, "open the coffin"));
    TRY(kill_owned(NPC_COUNT_DRAYNOR, "count without a hammer"));
    CHECK("no hammer, no kill", var_is(OSRS_QUEST_VAMPYRESLAYER, 2) && slot_of(obj("stake")) >= 0);
    give("hammer", 1);
    TRY(op_loc(LOC_VAMP_COFFIN, 1, 1, "open the coffin again"));
    TRY(kill_owned(NPC_COUNT_DRAYNOR, "count with stake and hammer"));
    check_done("vampyre slayer", OSRS_QUEST_VAMPYRESLAYER, &s);
    CHECK("stake used", slot_of(obj("stake")) < 0);
    return 1;
}

static int knights_sword(void) {
    Snapshot s = snap(OSRS_QUEST_KNIGHTSSWORD);
    TRY(talk(NPC_SQUIRE, "talk to the squire"));
    TRY(choose("And how is life as a squire?"));
    TRY(choose("I can make a new sword if you like..."));
    TRY(choose("So would these dwarves make another one?"));
    TRY(choose("Yes."));
    TRY(talk(NPC_RELDO, "talk to reldo"));
    TRY(choose("What do you know about the Imcando dwarves?"));
    CHECK("reldo", var_is(OSRS_QUEST_KNIGHTSSWORD, 2));
    give("redberry_pie", 1);
    TRY(talk(NPC_THURGO, "pie for thurgo"));
    TRY(choose("Would you like a redberry pie?"));
    TRY(talk(NPC_SQUIRE, "squire about the picture"));
    CHECK("portrait wanted", var_is(OSRS_QUEST_KNIGHTSSWORD, 4));
    TRY(op_loc(LOC_VYVIN_CUPBOARD, 1, 1, "vyvin's cupboard"));
    CHECK("portrait", slot_of(obj("knights_portrait")) >= 0);
    TRY(talk(NPC_THURGO, "portrait to thurgo"));
    give("blurite_ore", 1), give("iron_bar", 2);
    TRY(talk(NPC_THURGO, "materials to thurgo"));
    CHECK("sword made", slot_of(obj("faladian_sword")) >= 0 && !w_inv_count(W, A, obj("iron_bar")));
    TRY(talk(NPC_SQUIRE, "sword to the squire"));
    check_done("the knight's sword", OSRS_QUEST_KNIGHTSSWORD, &s);
    return 1;
}

static int black_knights_fortress(void) {
    CHECK("12 qp from the chain", osrs_quest_points(ag()->quest) >= 12);
    Snapshot s = snap(OSRS_QUEST_BLACKKNIGHTSFORTRESS);
    TRY(talk(NPC_AMIK, "talk to sir amik"));
    TRY(choose("I seek a quest!"));
    TRY(choose("I laugh in the face of danger!"));
    TRY(choose("Yes."));
    CHECK("dossier", var_is(OSRS_QUEST_BLACKKNIGHTSFORTRESS, 1) && slot_of(obj("bk_dossier")) >= 0);
    WorldLoc door = find_loc(LOC_BK_DOOR_1, 0);
    world_agent_place(W, A, osrs_world_tile_x(door.tile), osrs_world_tile_y(door.tile) - 1, 0);
    step();
    TRY(click_loc_at(LOC_BK_DOOR_1, door.tile, 1, -1, 0, "fortress door undisguised"));
    TRY(choose("Oh, sorry."));
    CHECK("guard keeps the agent out", ag()->p.y < (int)osrs_world_tile_y(door.tile) + 1);
    give("bronze_med_helm", 1), give("iron_chainbody", 1);
    TRY(equip("bronze_med_helm", 1));
    TRY(equip("iron_chainbody", 1));
    TRY(click_loc_at(LOC_BK_DOOR_1, door.tile, 1, -1, 0, "fortress door disguised"));
    CHECK("inside the fortress", ag()->p.y == (int)osrs_world_tile_y(door.tile) + 1);
    TRY(op_loc(LOC_BK_GRILL, 1, 1, "listen at the grill"));
    CHECK("overheard", var_is(OSRS_QUEST_BLACKKNIGHTSFORTRESS, 2));
    give("cabbage", 1);
    TRY(use_on_loc("cabbage", LOC_BK_HOLE, 0, 1, "cabbage down the hole"));
    CHECK("sabotaged", var_is(OSRS_QUEST_BLACKKNIGHTSFORTRESS, 3));
    TRY(talk(NPC_AMIK, "report to sir amik"));
    check_done("black knights' fortress", OSRS_QUEST_BLACKKNIGHTSFORTRESS, &s);
    return 1;
}

static int demon_slayer(void) {
    Snapshot s = snap(OSRS_QUEST_DEMONSLAYER);
    give("coins", 1);
    TRY(talk(NPC_ARIS, "talk to aris"));
    TRY(choose("Yes."));
    TRY(choose("So how did Wally kill Delrith?"));
    TRY(choose("Okay, thanks. I'll do my best to stop the demon."));
    CHECK("aris", var_is(OSRS_QUEST_DEMONSLAYER, 1) && !w_inv_count(W, A, obj("coins")));
    TRY(talk(NPC_PRYSIN, "talk to sir prysin"));
    TRY(choose("Aris said I should come and talk to you."));
    TRY(choose("I need to find Silverlight."));
    TRY(choose("Well, Aris' crystal ball seems to think otherwise."));
    TRY(choose("So give me the keys!"));
    TRY(choose("Well I'd better go key hunting."));
    CHECK("key hunt", var_is(OSRS_QUEST_DEMONSLAYER, 2));
    TRY(talk(NPC_ROVIN, "talk to rovin"));
    TRY(choose("Yes, very."));
    TRY(choose("It's not them who are going to fight the demon, it's me."));
    TRY(choose("Sir Prysin said you would give me the key."));
    TRY(choose("Why did he give you one of the keys then?"));
    CHECK("rovin's key", slot_of(obj("silverlight_key_2")) >= 0);
    uint32_t sewer = osrs_world_pack_tile(3225, 9898, 0);
    uint16_t key = obj("silverlight_key_3");
    uint16_t other = world_obj_add(W, key, 1, sewer, 0, WORLD_NONE32, WORLD_LOOT_DESPAWN_TICKS);
    give("bucket_water", 1);
    TRY(use_on_loc("bucket_water", LOC_DRAIN, 0, 1, "water down the drain"));
    world_agent_place(W, A, 3226, 9897, 0);
    step();
    TRY(take("silverlight_key_3", "key on the sewer floor"));
    CHECK("prysin's key", slot_of(key) >= 0);
    CHECK("another player's private key neither blocked the drain nor got picked up", world_obj_find(W, sewer, key, 0) == other);
    world_obj_remove(W, other);
    TRY(talk(NPC_TRAIBORN, "talk to traiborn"));
    TRY(choose("Talk about Demon Slayer."));
    TRY(choose("Well, have you got any keys knocking around?"));
    TRY(choose("I'll get the bones for you."));
    give("bones", 10);
    TRY(talk(NPC_TRAIBORN, "ten bones"));
    TRY(choose("Talk about Demon Slayer."));
    CHECK("ten bones delivered", !w_inv_count(W, A, obj("bones")) && slot_of(obj("silverlight_key_1")) < 0);
    give("bones", 15);
    TRY(talk(NPC_TRAIBORN, "last fifteen bones"));
    TRY(choose("Talk about Demon Slayer."));
    CHECK("traiborn's key", slot_of(obj("silverlight_key_1")) >= 0);
    TRY(talk(NPC_PRYSIN, "keys to prysin"));
    CHECK("silverlight", slot_of(obj("silverlight")) >= 0 && slot_of(obj("silverlight_key_1")) < 0);
    TRY(equip("silverlight", 1));
    place_near(3228, 3360, 0);
    CHECK("outside the stone circle", ag()->p.y < 3363 && owned_of(NPC_DELRITH) == WORLD_NONE32);
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3228, 3366, 0), .click = WORLD_CLICK_WALK};
    TRY(act("walk into the stone circle"));
    CHECK("delrith rises", owned_of(NPC_DELRITH) != WORLD_NONE32);
    TRY(kill_owned(NPC_DELRITH, "delrith"));
    const char* words[5] = {"Carlem", "Aber", "Camerinthum", "Purchai", "Gabindo"};
    for (int i = 0; i < 5; i++) TRY(choose(words[i]));
    check_done("demon slayer", OSRS_QUEST_DEMONSLAYER, &s);
    return 1;
}

static int pirates_treasure(void) {
    Snapshot s = snap(OSRS_QUEST_PIRATESTREASURE);
    TRY(talk(NPC_FRANK, "talk to frank"));
    TRY(choose("Yes."));
    CHECK("rum wanted", var_is(OSRS_QUEST_PIRATESTREASURE, 1));
    TRY(talk(NPC_LUTHAS, "talk to luthas"));
    TRY(choose("Could you offer me employment on your plantation?"));
    give("karamja_rum", 1), give("banana", 10);
    TRY(use_on_loc("karamja_rum", LOC_BANANA_CRATE, 0, 1, "rum in the crate"));
    TRY(op_loc(LOC_BANANA_CRATE, 2, 0, "fill the crate"));
    CHECK("crate filled", !w_inv_count(W, A, obj("banana")) && !w_inv_count(W, A, obj("karamja_rum")));
    TRY(talk(NPC_LUTHAS, "paid by luthas"));
    TRY(choose("Thank you, I'll be on my way"));
    CHECK("paid 30", w_inv_count(W, A, obj("coins")) == 30);
    give("white_apron", 1);
    TRY(talk(NPC_WYDIN, "talk to wydin"));
    TRY(choose("Can I get a job here?"));
    TRY(equip("white_apron", 1));
    WorldLoc door = find_loc(LOC_WYDIN_DOOR, 0);
    world_agent_place(W, A, osrs_world_tile_x(door.tile), osrs_world_tile_y(door.tile), 0);
    step();
    TRY(click_loc_at(LOC_WYDIN_DOOR, door.tile, 1, -1, 0, "wydin's back door"));
    CHECK("in the back room", ag()->p.x == (int)osrs_world_tile_x(door.tile) - 1);
    TRY(op_loc(LOC_GROCERY_CRATE, 1, 0, "search wydin's crate"));
    CHECK("rum back", slot_of(obj("karamja_rum")) >= 0);
    TRY(talk(NPC_FRANK, "rum to frank"));
    TRY(choose("Ok thanks, I'll go and get it."));
    CHECK("chest key", var_is(OSRS_QUEST_PIRATESTREASURE, 2) && slot_of(obj("chest_key")) >= 0);
    TRY(use_on_loc("chest_key", LOC_PIRATE_CHEST, osrs_world_pack_tile(3219, 3396, 1), 1, "open hector's chest"));
    TRY(held_op("piratemessage", 1, "read the message"));
    CHECK("message read", var_is(OSRS_QUEST_PIRATESTREASURE, 3));
    give("spade", 1);
    world_agent_place(W, A, 2999, 3383, 0);
    step();
    TRY(held_op("spade", 1, "dig in falador park"));
    check_done("pirate's treasure", OSRS_QUEST_PIRATESTREASURE, &s);
    uint32_t coins = w_inv_count(W, A, obj("coins"));
    TRY(held_op("pirate_casket", 1, "open the casket"));
    CHECK("hector's treasure", w_inv_count(W, A, obj("coins")) == coins + 450 && slot_of(obj("gold_ring")) >= 0 && slot_of(obj("emerald")) >= 0);
    return 1;
}

static int prince_ali_rescue(void) {
    Snapshot s = snap(OSRS_QUEST_PRINCEALIRESCUE);
    TRY(talk(NPC_HASSAN, "talk to hassan"));
    TRY(choose("Yes."));
    TRY(talk(NPC_OSMAN, "talk to osman"));
    TRY(choose("No. I think I know everything I need to."));
    CHECK("osman", var_is(OSRS_QUEST_PRINCEALIRESCUE, 20));
    TRY(talk(NPC_LEELA, "talk to leela"));
    TRY(choose("Don't think so. I'll go and prepare."));
    give("softclay", 1);
    TRY(talk(NPC_KELI, "talk to keli"));
    TRY(choose("Heard of you? You're famous in Gielinor!"));
    TRY(choose("What's your latest plan then?"));
    TRY(choose("How do you know someone won't try to free him?"));
    TRY(choose("Could I see the key please?"));
    TRY(choose("Could I touch the key for a moment please?"));
    CHECK("key print", slot_of(obj("keyprint")) >= 0);
    give("bronze_bar", 1);
    TRY(talk(NPC_OSMAN, "print to osman"));
    TRY(choose("I'll get going."));
    give("ball_of_wool", 3);
    TRY(talk(NPC_NED, "talk to ned"));
    TRY(choose("Could you make other things apart from rope?"));
    TRY(choose("How about some sort of wig?"));
    TRY(choose("I have them here. Please make me a wig."));
    give("yellowdye", 1);
    TRY(use_held("yellowdye", "plainwig", "dye the wig"));
    give("ashes", 1), give("pot_flour", 1), give("bucket_water", 1), give("redberries", 1);
    TRY(talk(NPC_AGGIE, "talk to aggie"));
    TRY(choose("Can you make skin paste?"));
    TRY(choose("Yes please. Mix me some skin paste."));
    CHECK("disguise", slot_of(obj("blondwig")) >= 0 && slot_of(obj("skinpaste")) >= 0);
    give("pink_skirt", 1), give("rope", 1);
    TRY(talk(NPC_LEELA, "everything to leela"));
    CHECK("prison key", var_is(OSRS_QUEST_PRINCEALIRESCUE, 30) && slot_of(obj("princeskey")) >= 0);
    give("beer", 3);
    TRY(talk(NPC_JOE, "talk to joe"));
    TRY(choose("I have some beer here. Fancy one?"));
    CHECK("joe drunk", var_is(OSRS_QUEST_PRINCEALIRESCUE, 40) && !w_inv_count(W, A, obj("beer")));
    TRY(use_on_npc("rope", NPC_KELI, "rope on keli"));
    CHECK("keli tied", var_is(OSRS_QUEST_PRINCEALIRESCUE, 50));
    WorldLoc door = find_loc(LOC_ALI_DOOR, 0);
    world_agent_place(W, A, osrs_world_tile_x(door.tile), osrs_world_tile_y(door.tile) + 1, 0);
    step();
    TRY(use_on_loc("princeskey", LOC_ALI_DOOR, door.tile, 0, "unlock the cell"));
    CHECK("in the cell", ag()->p.y == (int)osrs_world_tile_y(door.tile));
    TRY(talk(NPC_PRINCE_ALI, "talk to prince ali"));
    CHECK("prince free", var_is(OSRS_QUEST_PRINCEALIRESCUE, 100));
    TRY(talk(NPC_HASSAN, "back to hassan"));
    check_done("prince ali rescue", OSRS_QUEST_PRINCEALIRESCUE, &s);
    CHECK("toll gate", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ALKHARID_TOLL));
    return 1;
}

enum {
    NPC_RASOLO = 679, NPC_DAMIS = 682, NPC_DAMIS_TOUGHER = 683, NPC_ASGARNIA = 684, NPC_MALAK = 686, NPC_DT_BARTENDER = 687,
    NPC_ICE_TROLL_1 = 699, NPC_EBLIS_VILLAGE = 1966, NPC_EBLIS_MIRRORS = 1967, NPC_TROLL_CHILD = 1968, NPC_ICE_BLOCK_DAD = 1969,
    NPC_ICE_BLOCK_MUM = 1970, NPC_AZZANADRA = 1973, NPC_FAREED = 3456, NPC_KAMIL = 3458, NPC_DESSOUS = 3459, NPC_RUANTUN = 3461,
    NPC_TERRY = 3639, NPC_HIGH_PRIEST = 4062,
    LOC_ICEGATE = 5043, LOC_TORCH_1 = 6405, LOC_TORCH_2 = 6407, LOC_TORCH_3 = 6409, LOC_TORCH_4 = 6411, LOC_BURNT_CHEST = 6420,
    LOC_DRAYNOR_TRAPDOOR = 6434, LOC_VAMPYRE_TOMB = 6437, LOC_TROLL_CAVE = 6440, LOC_SECURE_CHEST = 6448, LOC_FAREED_GATE = 6451,
    LOC_ICE_LEDGE = 6455, LOC_ICEGATE_TOP = 6461, LOC_OBELISK_BLOOD = 6482, LOC_OBELISK_SMOKE = 6485, LOC_OBELISK_ICE = 6488,
    LOC_OBELISK_SHADOW = 6491, LOC_PYRAMID_DOOR = 6545, LOC_ZAROS_ALTAR = 6552, LOC_SHADOW_LADDER = 6560,
};

static int at_tile(int x, int y, int plane) { return ag()->p.x == x && ag()->p.y == y && ag()->plane == plane; }

/* Walks across the south edge of the area x0..x1 at row y0 from the first open tile below it: the AREA_ENTER trigger needs a walk. */
static int walk_into(int x0, int x1, int y0, int plane, const char* what) {
    for (int x = x0; x <= x1; x++) {
        if (world_flags(W, (uint32_t)x, (uint32_t)y0 - 1, (uint32_t)plane) & OSRS_WORLD_FLOOR_BLOCKED || !world_step_mask(W, (uint32_t)x, (uint32_t)y0 - 1, (uint32_t)plane))
            continue;
        world_agent_place(W, A, (uint32_t)x, (uint32_t)y0 - 1, (uint32_t)plane);
        step();
        IN[A] = (WorldInput){.tile = osrs_world_pack_tile((uint32_t)x, (uint32_t)y0 + 1, (uint32_t)plane), .click = WORLD_CLICK_WALK};
        for (int t = 0; t < 4; t++) step();
        if (ag()->p.y >= y0) return 1;
    }
    return fail(what);
}

static void dt_prereqs_done(int skip) {
    const int prereqs[6] = {OSRS_QUEST_TEMPLEOFIKOV, OSRS_QUEST_TROLLSTRONGHOLD, OSRS_QUEST_TOURISTTRAP, OSRS_QUEST_DIGSITE, OSRS_QUEST_WATERFALL,
        OSRS_QUEST_PRIESTINPERIL};
    for (int i = 0; i < 6; i++)
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[prereqs[i]].progress, prereqs[i] == skip ? 0 : OSRS_QUEST_DEFS[prereqs[i]].endstate);
}

static int dt_torches(void) {
    const uint32_t torches[4] = {LOC_TORCH_1, LOC_TORCH_2, LOC_TORCH_3, LOC_TORCH_4};
    for (int i = 0; i < 4; i++) TRY(use_on_loc("tinderbox", torches[i], 0, 1, "light a torch"));
    return 1;
}

static int desert_treasure(void) {
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 53);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 50);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 10);
    ag()->c.auto_retaliate = 0;
    dt_prereqs_done(OSRS_QUEST_PRIESTINPERIL);
    TRY(talk(NPC_ASGARNIA, "asgarnia without priest in peril"));
    CHECK("a missing prereq refuses the start", osrs_quest_status(ag()->quest, OSRS_QUEST_DESERTTREASURE) == OSRS_QUEST_NOT_STARTED && !at_menu());
    dt_prereqs_done(-1);
    TRY(talk(NPC_ASGARNIA, "asgarnia"));
    TRY(choose("Do you have any quests?"));
    TRY(choose("Yes."));
    CHECK("dt started", var_is(OSRS_QUEST_DESERTTREASURE, 1) && slot_of(obj("four_diamonds_etchings")) >= 0);
    TRY(talk(NPC_TERRY, "terry takes the etchings"));
    TRY(talk(NPC_TERRY, "terry translates"));
    CHECK("translation", var_is(OSRS_QUEST_DESERTTREASURE, 3) && slot_of(obj("four_diamonds_translation_primer")) >= 0);
    TRY(talk(NPC_ASGARNIA, "translation to asgarnia"));
    TRY(choose("Don't read book"));
    TRY(talk(NPC_ASGARNIA, "asgarnia reads"));
    TRY(choose("Help him"));
    CHECK("partners", var_is(OSRS_QUEST_DESERTTREASURE, 5));
    give("coins", 650);
    TRY(talk(NPC_DT_BARTENDER, "bartender"));
    TRY(choose("Buy a drink"));
    TRY(choose("Buy a beer"));
    CHECK("650 coins for the brew", var_is(OSRS_QUEST_DESERTTREASURE, 6) && !w_inv_count(W, A, obj("coins")) && slot_of(obj("bandit_brew")) >= 0);
    TRY(talk(NPC_DT_BARTENDER, "bartender after the drink"));
    TRY(choose("I heard about four diamonds..."));
    TRY(talk(NPC_EBLIS_VILLAGE, "eblis"));
    TRY(choose("Tell me of The four diamonds of Azzanadra"));
    TRY(choose("Yes"));
    TRY(choose("Yes, I will go get those for you."));
    CHECK("ingredients asked", var_is(OSRS_QUEST_DESERTTREASURE, 8));
    give("cert_magic_logs", 12), give("cert_steel_bar", 6), give("cert_molten_glass", 6), give("ashes", 1), give("charcoal", 1),
        give("bloodrune", 1), give("bones", 1);
    TRY(talk(NPC_EBLIS_VILLAGE, "eblis takes the ingredients"));
    CHECK("bones only by use", var_is(OSRS_QUEST_DESERTTREASURE, 8) && slot_of(obj("bones")) >= 0 && slot_of(obj("cert_magic_logs")) < 0);
    TRY(use_on_npc("bones", NPC_EBLIS_VILLAGE, "bones to eblis"));
    CHECK("mirrors", var_is(OSRS_QUEST_DESERTTREASURE, 10));
    TRY(talk(NPC_EBLIS_MIRRORS, "eblis at the mirrors"));
    CHECK("hunt", var_is(OSRS_QUEST_DESERTTREASURE, 11));

    give("tinderbox", 1);
    TRY(dt_torches());
    for (int t = 0; t < 250; t++) step();
    TRY(op_loc(LOC_BURNT_CHEST, 1, 1, "burnt chest after the torches burnt out"));
    CHECK("burnt out torches keep the chest shut", slot_of(obj("fd_firekey")) < 0);
    for (int k = 0; k < 3 && slot_of(obj("fd_firekey")) < 0; k++) {
        TRY(dt_torches());
        TRY(op_loc(LOC_BURNT_CHEST, 1, 1, "burnt chest"));
    }
    CHECK("warm key", slot_of(obj("fd_firekey")) >= 0);
    world_agent_place(W, A, 3304, 9375, 0);
    step();
    TRY(click_loc_at(LOC_FAREED_GATE, osrs_world_pack_tile(3305, 9375, 0), 1, -1, 0, "fareed's gate"));
    CHECK("through the gate", ag()->p.x == 3305 && slot_of(obj("fd_firekey")) < 0);
    TRY(kill_owned(NPC_FAREED, "fareed"));
    CHECK("smoke diamond", slot_of(obj("fd_diamond_fire")) >= 0);

    TRY(talk(NPC_RASOLO, "rasolo"));
    TRY(choose("Ask about the Diamonds of Azzanadra"));
    TRY(choose("Yes"));
    for (int i = 0; i < 400 && slot_of(obj("fd_sword_cross")) < 0; i++) {
        if (slot_of(obj("lockpick")) < 0) give("lockpick", 1);
        ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
        TRY(use_on_loc("lockpick", LOC_SECURE_CHEST, 0, i == 0, "pick the secure chest"));
    }
    CHECK("gilded cross", slot_of(obj("fd_sword_cross")) >= 0 && ag()->p.xp_tenths[OSRS_SKILL_THIEVING] >= 1500);
    TRY(talk(NPC_RASOLO, "cross to rasolo"));
    CHECK("ring of visibility", slot_of(obj("fd_ring_visibility")) >= 0);
    CHECK("ladder hidden without the ring", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, LOC_SHADOW_LADDER) != LOC_SHADOW_LADDER + 1);
    TRY(equip("fd_ring_visibility", 1));
    CHECK("ladder seen with the ring", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, LOC_SHADOW_LADDER) == LOC_SHADOW_LADDER + 1);
    TRY(op_loc(LOC_SHADOW_LADDER, 1, 1, "shadow dungeon ladder"));
    CHECK("shadow dungeon", at_tile(2630, 5071, 0));
    TRY(walk_into(2731, 2748, 5085, 0, "into damis' cave"));
    uint32_t damis = owned_of(NPC_DAMIS);
    CHECK("damis rose", damis != WORLD_NONE32);
    world_quest_kill(W, A, damis);
    world_npc_despawn(W, damis);
    TRY(kill_owned(NPC_DAMIS_TOUGHER, "damis' second form"));
    TRY(take("fd_dark_diamond", "shadow diamond"));

    TRY(talk(NPC_MALAK, "malak"));
    TRY(choose("I am looking for a special Diamond..."));
    TRY(choose("Yes"));
    TRY(choose("How can I kill Dessous?"));
    TRY(choose("Actually, I don't need to know anything."));
    TRY(click_loc_at(LOC_DRAYNOR_TRAPDOOR, osrs_world_pack_tile(3118, 3244, 0), 1, -1, 1, "draynor trapdoor"));
    CHECK("draynor sewers", at_tile(3118, 9643, 0));
    give("silver_bar", 1);
    TRY(talk(NPC_RUANTUN, "ruantun"));
    TRY(use_on_npc("fd_silver_pot", NPC_HIGH_PRIEST, "bless the pot"));
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
    TRY(talk(NPC_MALAK, "malak fills the pot"));
    CHECK("blessed blood", slot_of(obj("fd_silver_pot_blood_blessed")) >= 0);
    CHECK("malak's 5 damage (a regen tick may land after it)", ag()->p.current[OSRS_SKILL_HITPOINTS] == 94 || ag()->p.current[OSRS_SKILL_HITPOINTS] == 95);
    give("fd_crushed_garlic", 1), give("spicespot", 1);
    TRY(use_held("fd_crushed_garlic", "fd_silver_pot_blood_blessed", "garlic in the pot"));
    TRY(use_held("spicespot", "fd_silver_pot_blood_garlic_blessed", "spice in the pot"));
    TRY(use_on_loc("fd_silver_pot_blood_garlic_spiced_blessed", LOC_VAMPYRE_TOMB, 0, 1, "pot on the tomb"));
    TRY(kill_owned(NPC_DESSOUS, "dessous"));
    TRY(talk(NPC_MALAK, "malak after dessous"));
    CHECK("blood diamond, pot taken", slot_of(obj("fd_blood_diamond")) >= 0 && slot_of(obj("fd_silver_pot_blessed")) < 0);

    give("cake", 1);
    TRY(use_on_npc("cake", NPC_TROLL_CHILD, "cake to the troll child"));
    TRY(talk(NPC_TROLL_CHILD, "troll child"));
    TRY(choose("Yes"));
    WorldLoc gate = find_loc(LOC_ICEGATE, 0);
    world_agent_place(W, A, osrs_world_tile_x(gate.tile) - 1, osrs_world_tile_y(gate.tile), 0);
    step();
    TRY(click_loc_at(LOC_ICEGATE, gate.tile, 1, -1, 0, "ice gate, the child explains"));
    CHECK("explained, still outside", ag()->p.x < (int)osrs_world_tile_x(gate.tile));
    TRY(click_loc_at(LOC_ICEGATE, gate.tile, 1, -1, 0, "squeeze through the ice gate"));
    CHECK("past the ice gate", at_tile(2839, 3739, 0));
    for (int i = 0; i < 5; i++) {
        for (int k = 0; k < OSRS_SKILL_COUNT; k++)
            if (k != OSRS_SKILL_PRAYER) ag()->p.current[k] = ag()->p.base[k];
        TRY(kill_npc((uint16_t)(NPC_ICE_TROLL_1 + i), "ice troll"));
    }
    CHECK("the ice trolls killed without a death", slot_of(obj("fd_blood_diamond")) >= 0);
    TRY(op_loc(LOC_TROLL_CAVE, 1, 1, "thawed cave"));
    CHECK("in the ice cave", at_tile(2874, 3720, 0));
    TRY(walk_into(2850, 2880, 3750, 0, "toward kamil"));
    TRY(kill_owned(NPC_KAMIL, "kamil"));
    give("death_spikedboots", 1);
    TRY(equip("death_spikedboots", 1));
    TRY(click_loc_at(LOC_ICE_LEDGE, osrs_world_pack_tile(2837, 3804, 0), 1, -1, 1, "ice ledge"));
    CHECK("up the ledge", at_tile(2838, 3803, 1));
    TRY(op_loc(LOC_ICEGATE_TOP, 1, 1, "upper ice gate"));
    CHECK("upper path", at_tile(2852, 3810, 2));
    TRY(click_npc(NPC_ICE_BLOCK_DAD, 2, -1, "smash the father free"));
    TRY(click_npc(NPC_ICE_BLOCK_MUM, 2, -1, "smash the mother free"));
    CHECK("ice diamond at the gate", slot_of(obj("fd_icediamond")) >= 0 && ag()->plane == 0);

    TRY(talk(NPC_EBLIS_MIRRORS, "eblis with four diamonds"));
    TRY(use_on_loc("fd_blood_diamond", LOC_OBELISK_BLOOD, 0, 1, "blood obelisk"));
    TRY(use_on_loc("fd_diamond_fire", LOC_OBELISK_SMOKE, 0, 1, "smoke obelisk"));
    TRY(use_on_loc("fd_icediamond", LOC_OBELISK_ICE, 0, 1, "ice obelisk"));
    world_agent_place(W, A, 3233, 2900, 0);
    step();
    TRY(click_loc_at(LOC_PYRAMID_DOOR, osrs_world_pack_tile(3233, 2899, 0), 1, -1, 0, "sealed pyramid"));
    CHECK("three obelisks keep the pyramid sealed", at_tile(3233, 2900, 0));
    TRY(use_on_loc("fd_dark_diamond", LOC_OBELISK_SHADOW, 0, 1, "shadow obelisk"));
    CHECK("pyramid open", var_is(OSRS_QUEST_DESERTTREASURE, 13));
    world_agent_place(W, A, 3233, 2900, 0);
    step();
    TRY(click_loc_at(LOC_PYRAMID_DOOR, osrs_world_pack_tile(3233, 2899, 0), 1, -1, 0, "pyramid entrance"));
    CHECK("into the pyramid", at_tile(3233, 2898, 0));
    Snapshot s = snap(OSRS_QUEST_DESERTTREASURE);
    TRY(talk(NPC_AZZANADRA, "azzanadra"));
    check_done("desert treasure i", OSRS_QUEST_DESERTTREASURE, &s);
    ASSERT_INT_EQ("20,006.9 magic xp", (int)(ag()->p.xp_tenths[OSRS_SKILL_MAGIC] - s.xp[OSRS_SKILL_MAGIC]), 200069);
    CHECK("ancient magicks", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SPELLBOOK) == 1);
    ag()->p.current[OSRS_SKILL_PRAYER] = 50;
    TRY(op_loc(LOC_ZAROS_ALTAR, 1, 1, "pray at the altar"));
    CHECK("altar: standard book, prayer drained",
        osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SPELLBOOK) == 0 && ag()->p.current[OSRS_SKILL_PRAYER] == 0);
    TRY(op_loc(LOC_ZAROS_ALTAR, 1, 0, "pray at the altar again"));
    CHECK("altar: ancient again", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SPELLBOOK) == 1);
    return 1;
}

/* After a choice at tick T the first page shows at T and each continue-only page holds exactly one tick. */
static void page_cadence(void) {
    if (!talk(NPC_COOK, "cadence talk")) return;
    if (!at_menu()) return (void)fail("cadence menu");
    const OsrsQuestNode* m = &OSRS_QUEST_NODES[dialog()];
    int k = 0;
    while (k < m->a && strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], "Can I use your range?")) k++;
    uint16_t node = OSRS_QUEST_OPTIONS[m->b + k].target;
    int pages = 0;
    for (uint16_t n = node; n; n = OSRS_QUEST_NODES[n].next) pages += OSRS_QUEST_NODES[n].kind >= OSRS_QN_PAGE_NPC && OSRS_QUEST_NODES[n].kind <= OSRS_QN_PAGE_OBJBOX;
    IN[A].modal_op = (uint8_t)(1 + k);
    uint32_t t0 = W->tick + 1;
    step();
    while (dialog() != OSRS_QUEST_NODE_END) step();
    ASSERT_INT_EQ("one tick per page", (int)(W->tick - t0), pages);
    CHECK("cook range pages", pages == 6);
}

/* Jarvald's boat (quests/waterbirth.qst): before The Fremennik Trials the Talk-to view sails for 1000 coins and the first sail shows the
   quick-travel view; the island Jarvald talks back to Rellekka; after the Trials the quick-travel op sails free; the island's cave goes down to
   the dagannoth cavern and its rocky steps back up. */
static int waterbirth(void) {
    enum { JARVALD = 6535, JARVALD_ISLAND = 10407, LOC_CAVE = 8929, LOC_STEPS = 8966 };
    osrs_obj_inv_clear(&ag()->inv);
    give("coins", 1000);
    TRY(talk(JARVALD, "talk to jarvald"));
    TRY(choose("What Jarvald is doing."));
    TRY(choose("Can I come?"));
    TRY(choose("YES"));
    CHECK("sailed to waterbirth for 1000 coins", ag()->p.x == 2544 && ag()->p.y == 3761 && !w_inv_count(W, A, obj("coins")));
    TRY(talk(JARVALD_ISLAND, "island jarvald"));
    TRY(choose("I wish to return to Rellekka."));
    CHECK("back in rellekka", ag()->p.x == 2621 && ag()->p.y == 3683);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].progress, OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].endstate);
    TRY(click_npc(JARVALD, 3, -1, "quick travel"));
    CHECK("quick travel free after the trials", ag()->p.x == 2544 && ag()->p.y == 3761);
    TRY(op_loc(LOC_CAVE, 1, 1, "waterbirth cave"));
    CHECK("in the dagannoth cavern", ag()->p.x == 2442 && ag()->p.y == 10147);
    TRY(op_loc(LOC_STEPS, 1, 1, "rocky steps"));
    CHECK("out by the cave", ag()->p.x == 2521 && ag()->p.y == 3736);
    return 1;
}

static int waterbirth_and_corp(void) {
    enum { LOC_ICE_CAVE = 8930, LOC_DOOR_N = 8958, LOC_DOOR_M = 8959, LOC_DOOR_S = 8960, LOC_IRON = 10177, LOC_L1 = 10195, LOC_L4 = 10198,
           LOC_L21 = 10215, LOC_CREVICE = 53258, LOC_DK_DOWN = 3831, LOC_DK_UP = 10229, LOC_CORP_PASS = 677,
           NPC_SUP_W = 2253, NPC_SUP_N = 2256 };
    World* saved_w = W;
    uint32_t saved_a = A;
    World* w2 = world_create(saved_w->s, 77, 2);
    W = w2;
    A = 0;
    memset(IN, 0, sizeof(IN));
    for (uint32_t i = 0; i < 2; i++) {
        for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&W->agents[i].p, (OsrsSkill)k, 99);
    }

    int ok = 0;
    do {
        /* Two-pad pressure door (2-player pad): fails solo, opens when agent 1 stands on second pad. */
        W->agents[0].c.auto_retaliate = W->agents[1].c.auto_retaliate = 0;
        world_agent_place(W, 0, 2490, 10162, 0);
        world_agent_place(W, 1, 2488, 10162, 0);
        step();
        if (!op_loc(LOC_DOOR_N, 1, 0, "north pressure door solo")) break;
        CHECK("north door still closed solo", (world_flags(W, 2491, 10162, 0) & OSRS_WORLD_FLOOR_BLOCKED) != 0);
        world_agent_place(W, 1, 2490, 10164, 0);
        step();
        if (!op_loc(LOC_DOOR_N, 1, 0, "north pressure door with partner")) break;
        CHECK("north door opens with 2 agents on pads", !(world_flags(W, 2491, 10162, 0) & OSRS_WORLD_FLOOR_BLOCKED));

        /* Two-pad pressure door (Pet rock pad): solo agent drops pet rock on pad 1 and stands on pad 2. */
        world_agent_place(W, 0, 2490, 10146, 0);
        world_obj_drop_at(W, obj("vt_useless_rock"), 1, osrs_world_pack_tile(2490, 10146, 0), 0);
        world_agent_place(W, 0, 2490, 10148, 0);
        step();
        if (!op_loc(LOC_DOOR_M, 1, 0, "middle pressure door with pet rock")) break;
        CHECK("middle door opens with pet rock + agent", !(world_flags(W, 2491, 10146, 0) & OSRS_WORLD_FLOOR_BLOCKED));

        /* East side of pressure door opens unconditionally. */
        world_agent_place(W, 0, 2492, 10131, 0);
        step();
        if (!op_loc(LOC_DOOR_S, 1, 0, "south pressure door from east")) break;
        CHECK("south door opens from east", !(world_flags(W, 2491, 10130, 0) & OSRS_WORLD_FLOOR_BLOCKED));

        /* Door-supports: north path blocked from north support, Rune thrownaxe on west support knocks down all 3. */
        uint32_t sup_n = spawn_of(NPC_SUP_N), sup_w = spawn_of(NPC_SUP_W);
        world_agent_place(W, 0, 2545, 10146, 0);
        ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj("rune_thrownaxe");
        ag()->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 5;
        ag()->p.special_energy = 100;
        step();
        IN[0] = (WorldInput){.handle = sup_n, .click = WORLD_CLICK_NPC, .op = 2};
        if (!act("north support from north")) break;
        CHECK("cannot destroy own north support", (world_flags(W, 2545, 10145, 0) & OSRS_WORLD_FLOOR_BLOCKED) != 0);
        IN[0] = (WorldInput){.handle = sup_w, .click = WORLD_CLICK_NPC, .op = 2};
        if (!act("rune thrownaxe on west support")) break;
        CHECK("rune thrownaxe clears all 3 door-supports and spends 10% spec",
              ag()->p.special_energy == 90 &&
              !(world_flags(W, 2545, 10145, 0) & OSRS_WORLD_FLOOR_BLOCKED) &&
              !(world_flags(W, 2543, 10143, 0) & OSRS_WORLD_FLOOR_BLOCKED) &&
              !(world_flags(W, 2545, 10141, 0) & OSRS_WORLD_FLOOR_BLOCKED));
        ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
        ag()->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 0;

        /* Mountain ice cave entrance + central ladder + sublevel ladders + 81 Agility crevice + Kings' ladder. */
        world_agent_place(W, 0, 2544, 3741, 0);
        step();
        if (!op_loc(LOC_ICE_CAVE, 1, 0, "ice cave entrance")) break;
        CHECK("ice cave lands in central ladder room", ag()->p.x == 2545 && ag()->p.y == 10143 && ag()->plane == 0);
        if (!op_loc(LOC_IRON, 3, 0, "iron ladder down")) break;
        CHECK("sublevel 2", ag()->p.x == 1799 && ag()->p.y == 4406 && ag()->plane == 3);
        world_agent_place(W, 0, 1807, 4405, 3);
        step();
        if (!op_loc(LOC_L1, 1, 0, "ladder 1 down")) break;
        CHECK("sublevel 3", ag()->p.x == 1810 && ag()->p.y == 4405 && ag()->plane == 2);
        world_agent_place(W, 0, 1822, 4404, 2);
        step();
        if (!op_loc(LOC_L4, 1, 0, "ladder 4 up")) break;
        CHECK("giant rock crab room", ag()->p.x == 1825 && ag()->p.y == 4404 && ag()->plane == 3);
        world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 80);
        world_agent_place(W, 0, 1852, 4406, 3);
        step();
        if (!op_loc(LOC_CREVICE, 1, 0, "81 agility crevice at 80")) break;
        CHECK("crevice blocked below 81 Agility", ag()->plane == 3);
        world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 81);
        if (!op_loc(LOC_CREVICE, 1, 0, "81 agility crevice")) break;
        CHECK("through 81 agility crevice", ag()->p.x == 1862 && ag()->p.y == 4406 && ag()->plane == 1);
        world_agent_place(W, 0, 1890, 4406, 1);
        step();
        if (!op_loc(LOC_L21, 1, 0, "ladder 21 down")) break;
        CHECK("sublevel 5", ag()->p.x == 1890 && ag()->p.y == 4409 && ag()->plane == 0);
        world_agent_place(W, 0, 1912, 4367, 0);
        step();
        if (!op_loc(LOC_DK_DOWN, 1, 0, "kings ladder standard")) break;
        CHECK("inside DK standard lair", ag()->p.x == 2900 && ag()->p.y == 4449 && ag()->plane == 0);
        if (!op_loc(LOC_DK_UP, 1, 0, "kings ladder up")) break;
        CHECK("back above kings ladder", ag()->p.x == 1912 && ag()->p.y == 4367 && ag()->plane == 0);
        if (!op_loc(LOC_DK_DOWN, 2, 0, "kings ladder slayer")) break;
        CHECK("inside DK slayer lair", ag()->p.x == 2900 && ag()->p.y == 4385 && ag()->plane == 0);
        if (!op_loc(LOC_DK_UP, 1, 0, "kings ladder up from slayer")) break;
        CHECK("back above kings ladder from slayer", ag()->p.x == 1912 && ag()->p.y == 4367 && ag()->plane == 0);

        /* Corporeal Beast's Lair passage (quests/corporeal_beast.qst): foyer <-> boss chamber. */
        world_agent_place(W, 0, 2970, 4384, 2);
        step();
        if (!op_loc(LOC_CORP_PASS, 1, 0, "enter corp boss room")) break;
        CHECK("inside Corp boss room", ag()->p.x == 2974 && ag()->p.y == 4384 && ag()->plane == 2);
        if (!op_loc(LOC_CORP_PASS, 1, 0, "leave corp boss room")) break;
        CHECK("back in Corp foyer", ag()->p.x == 2970 && ag()->p.y == 4384 && ag()->plane == 2);
        ok = 1;
    } while (0);

    memset(IN, 0, sizeof(IN));
    world_destroy(w2);
    W = saved_w;
    A = saved_a;
    return ok;
}

/* God Wars strongholds (quests/godwars.qst): Bandos' big door takes a hammer and 70 Strength in and nothing out; Saradomin's first rock
   takes a rope at 70 Agility, then climbs down and back up; Graardor's door wants 40 Bandos essence, spends it, and his altar lets out;
   Armadyl's pillar is grappled across the chasm with a crossbow and a mith grapple, and back; Zamorak's ice bridge drains prayer going in. */
static int gwd_strongholds(void) {
    enum { BIG_DOOR = 26461, SARA_ROCK = 26561, SARA_BOTTOM = 26371, GRAARDOR_DOOR = 26503, BANDOS_ALTAR = 26366, BANDOS_GOBLIN = 2245,
           PILLAR = 26380, ICE_BRIDGE = 26518 };
    osrs_obj_inv_clear(&ag()->inv);
    world_agent_place(W, A, 2851, 5333, 2);
    step();
    TRY(op_loc(BIG_DOOR, 1, 0, "big door without a hammer"));
    CHECK("no hammer, still outside", ag()->p.x == 2851);
    give("hammer", 1);
    TRY(op_loc(BIG_DOOR, 1, 0, "bang the big door"));
    CHECK("in bandos' stronghold", ag()->p.x == 2850 && ag()->p.y == 5333);
    TRY(op_loc(BIG_DOOR, 1, 0, "leave the stronghold"));
    CHECK("back in the hall", ag()->p.x == 2851 && ag()->p.y == 5333);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 70);
    give("rope", 1);
    world_agent_place(W, A, 2912, 5300, 2);
    step();
    TRY(op_loc(SARA_ROCK, 1, 0, "tie a rope to the rock"));
    CHECK("rope tied", !w_inv_count(W, A, obj("rope")));
    TRY(op_loc(SARA_ROCK, 2, 0, "climb down the rock"));
    CHECK("below the rock", ag()->p.x == 2914 && ag()->p.y == 5300 && ag()->plane == 1);
    TRY(op_loc(SARA_BOTTOM, 1, 0, "climb back up"));
    CHECK("above the rock", ag()->p.x == 2912 && ag()->p.y == 5299 && ag()->plane == 2);
    world_agent_place(W, A, 2862, 5354, 2);
    step();
    TRY(op_loc(GRAARDOR_DOOR, 1, 0, "graardor's door with no essence"));
    CHECK("no essence, still outside", ag()->p.x == 2862);
    uint32_t goblin = spawn_of(BANDOS_GOBLIN);
    for (int k = 0; k < 40; k++) world_quest_npc_death(W, A, goblin);
    TRY(op_loc(GRAARDOR_DOOR, 1, 0, "graardor's door with 40 essence"));
    CHECK("in graardor's chamber", ag()->p.x == 2864 && ag()->p.y == 5354);
    TRY(op_loc(BANDOS_ALTAR, 2, 1, "the bandos altar's teleport"));
    CHECK("out by the door", ag()->p.x == 2862 && ag()->p.y == 5354);
    TRY(op_loc(GRAARDOR_DOOR, 1, 0, "graardor's door, essence spent"));
    CHECK("the 40 were spent", ag()->p.x == 2862);
    give("xbows_crossbow_bronze", 1), give("xbows_grapple_tip_bolt_mithril_rope", 1);
    TRY(equip("xbows_crossbow_bronze", 1));
    TRY(equip("xbows_grapple_tip_bolt_mithril_rope", 1));
    world_agent_place(W, A, 2872, 5279, 2);
    step();
    TRY(op_loc(PILLAR, 1, 0, "grapple across the chasm"));
    CHECK("in armadyl's eyrie", ag()->p.x == 2871 && ag()->p.y == 5269);
    TRY(op_loc(PILLAR, 1, 0, "grapple back"));
    CHECK("back in the hall", ag()->p.x == 2872 && ag()->p.y == 5279);
    world_skill_set_level(&ag()->p, OSRS_SKILL_PRAYER, 50);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    TRY(click_loc_at(ICE_BRIDGE, osrs_world_pack_tile(2885, 5333, 2), 1, -1, 1, "cross the ice bridge"));
    CHECK("in zamorak's fortress, prayer drained", ag()->p.y == 5344 && ag()->p.current[OSRS_SKILL_PRAYER] == 0);
    TRY(click_loc_at(ICE_BRIDGE, osrs_world_pack_tile(2885, 5344, 2), 1, -1, 1, "cross back"));
    CHECK("back over the river", ag()->p.y == 5333);
    return 1;
}

/* Puro-Puro (quests/puro_puro.qst): the Zanaris crop circle takes 17 Hunter to the maze's centre, magical wheat is pushed through to the
   tile across, and the centre's portal goes back to Zanaris. */
static int puro_puro(void) {
    enum { CROP_CIRCLE = 24991, PORTAL = 25014, WHEAT = 25019 };
    world_skill_set_level(&ag()->p, OSRS_SKILL_HUNTER, 16);
    world_agent_place(W, A, 2427, 4445, 0);
    step();
    TRY(op_loc(CROP_CIRCLE, 1, 0, "crop circle at 16 hunter"));
    CHECK("16 hunter stays in zanaris", ag()->p.y > 4400);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HUNTER, 17);
    TRY(op_loc(CROP_CIRCLE, 1, 0, "crop circle"));
    CHECK("in puro-puro", ag()->p.x == 2591 && ag()->p.y == 4319);
    WorldLoc wheat = find_loc(WHEAT, 0);
    place_for_loc(wheat);
    step();
    int x0 = ag()->p.x, y0 = ag()->p.y;
    TRY(click_loc_at(WHEAT, wheat.tile, 5, -1, 0, "push through the wheat"));
    int wx = (int)osrs_world_tile_x(wheat.tile), wy = (int)osrs_world_tile_y(wheat.tile);
    CHECK("across the wheat", abs(ag()->p.x - wx) + abs(ag()->p.y - wy) == 1 && abs(ag()->p.x - x0) + abs(ag()->p.y - y0) >= 2);
    world_agent_place(W, A, 2590, 4319, 0);
    step();
    TRY(op_loc(PORTAL, 1, 0, "the portal out"));
    CHECK("back in zanaris", ag()->p.x == 2427 && ag()->p.y == 4446);
    return 1;
}

/* Shades of Mort'ton (quests/shades_of_mortton.qst): serum 207 on an afflicted villager shows its cured form (changetype on a static spawn),
   for 50 ticks only; a dose on afflicted Razmire after the serum is made cures him, and he asks for five shades. */
static int shades_of_mortton(void) {
    enum { AFFLICTED = 1293, CURED = 1291, RAZMIRE = 1289, RAZMIRE_CURED = 1290 };
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHADESOFMORTTON].progress, 45);
    give("mort_serum3", 1);
    uint32_t v = spawn_of(AFFLICTED);
    TRY(click_npc(AFFLICTED, 0, slot_of(obj("mort_serum3")), "serum on a villager"));
    CHECK("the villager cured by a dose", world_npc_type(W, v) == CURED && w_inv_count(W, A, obj("mort_serum2")) == 1);
    for (int t = 0; t < 50; t++) step();
    CHECK("the villager afflicted again after 50 ticks", world_npc_type(W, v) == AFFLICTED);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHADESOFMORTTON].progress, 10);
    TRY(click_npc(RAZMIRE, 0, slot_of(obj("mort_serum2")), "serum on razmire"));
    CHECK("razmire cured, his questions open", world_npc_type(W, spawn_of(RAZMIRE)) == RAZMIRE_CURED && at_menu());
    TRY(choose("What are all these shadow creatures?"));
    TRY(choose("Yes, I'll dispatch those dark and evil creatures."));
    CHECK("his five shades taken on", var_is(OSRS_QUEST_SHADESOFMORTTON, 15));
    return 1;
}

/* The Shade catacombs (quests/shades_of_mortton.qst): the wooden doors stay shut before Razmire's word on the lair and open with it and a
   bronze key; the steel door south of the entry refuses a bronze key going in (axis: the agent on the door's own tile) and passes with a
   steel one, back out with none needed; a bronze red chest takes its key for its wiki loot and swamp paste; the bronze door by the entry
   leads out. */
static int shade_catacombs(void) {
    enum { ENTRANCE = 4132, BRONZE = 4106, STEEL = 4107, CHEST = 4111 };
    uint32_t steel = osrs_world_pack_tile(3493, 9715, 0);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_MT_LAIR, 0);
    give("shadekey_bronze_bloodred", 1);
    TRY(op_loc(ENTRANCE, 1, 1, "lair door before the word"));
    CHECK("the lair shut before razmire's word", ag()->p.y < 9000);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_MT_LAIR, 1);
    TRY(op_loc(ENTRANCE, 1, 1, "lair door"));
    CHECK("in the catacombs", ag()->p.x == 3493 && ag()->p.y == 9725);
    world_agent_place(W, A, 3493, 9715, 0);
    step();
    TRY(click_loc_at(STEEL, steel, 1, -1, 0, "steel door with a bronze key"));
    CHECK("the steel door refuses a bronze key", ag()->p.y == 9715);
    give("shadekey_steel_bloodred", 1);
    TRY(click_loc_at(STEEL, steel, 1, -1, 0, "steel door"));
    CHECK("through the steel door", ag()->p.x == 3493 && ag()->p.y == 9714);
    drop_all("shadekey_steel_bloodred");
    TRY(click_loc_at(STEEL, steel, 1, -1, 0, "steel door back"));
    CHECK("back out through the steel door keyless", ag()->p.y == 9715);
    drop_all("swamppaste");
    TRY(op_loc(CHEST, 1, 1, "bronze red chest"));
    CHECK("the bronze red chest takes its key for its loot and swamp paste",
          !w_inv_count(W, A, obj("shadekey_bronze_bloodred")) && w_inv_count(W, A, obj("swamppaste")) >= 5);
    world_agent_place(W, A, 3493, 9725, 0);
    step();
    TRY(click_loc_at(BRONZE, osrs_world_pack_tile(3493, 9726, 0), 1, -1, 0, "the way out"));
    CHECK("out of the catacombs", ag()->p.x == 3485 && ag()->p.y == 3322);
    return 1;
}

/* The Cooks' Guild door (quests/cooks_guild.qst): from the door's own tile (inside) it lets out with no hat; from outside it refuses at
   Cooking 31 and lets in at 32 with a chef's hat worn. */
static int cooks_guild(void) {
    enum { DOOR = 10045 };
    uint32_t door = osrs_world_pack_tile(3144, 3452, 0);
    WorldLoc l = find_loc(DOOR, door);
    int lx = (int)osrs_world_tile_x(l.tile), ly = (int)osrs_world_tile_y(l.tile);
    static const int out[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    int ox = lx + out[l.shape_angle & 3][0], oy = ly + out[l.shape_angle & 3][1];
    world_agent_place(W, A, (uint32_t)lx, (uint32_t)ly, 0);
    step();
    TRY(click_loc_at(DOOR, door, 1, -1, 0, "out of the guild"));
    CHECK("out of the cooks' guild hatless", ag()->p.x == ox && ag()->p.y == oy);
    world_skill_set_level(&ag()->p, OSRS_SKILL_COOKING, 31);
    give("chefs_hat", 1);
    TRY(equip("chefs_hat", 1));
    TRY(click_loc_at(DOOR, door, 1, -1, 0, "the guild at cooking 31"));
    CHECK("cooking 31 stays out", ag()->p.x == ox && ag()->p.y == oy);
    world_skill_set_level(&ag()->p, OSRS_SKILL_COOKING, 32);
    TRY(click_loc_at(DOOR, door, 1, -1, 0, "the guild"));
    CHECK("cooking 32 in a chef's hat gets in", ag()->p.x == lx && ag()->p.y == ly);
    return 1;
}

/* Shield of Arrav, Lost City, Merlin's Crystal and Dragon Slayer I done and 55 QP (wiki Heroes' Quest requirements). */
static void heroes_prereqs(void) {
    const int need[4] = {OSRS_QUEST_SHIELDOFARRAV, OSRS_QUEST_LOSTCITY, OSRS_QUEST_MERLINSCRYSTAL, OSRS_QUEST_DRAGONSLAYER1};
    for (int i = 0; i < 4; i++) osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[need[i]].progress, OSRS_QUEST_DEFS[need[i]].endstate);
    if (osrs_quest_points(ag()->quest) < 55) ag()->quest->v[OSRS_QUEST_VARP_QP] = 55;
}

/* Fights static spawn i with the agent's worn weapon from where it stands until the spawn is dead. */
static int fight(uint32_t i, const char* what) {
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = 2};
    for (int t = 0; t < 600 && W->npcs[i].mode != WORLD_NPC_DEAD; t++) {
        step();
        if (ag()->message == WORLD_MSG_CANT_REACH) return fail(what);
    }
    return W->npcs[i].mode == WORLD_NPC_DEAD ? 1 : fail(what);
}

/* Heroes' Quest with the two Shield of Arrav agents (agent 2 Phoenix, agent 3 Black Arm): both gangs' paths to Scarface Pete's
   candlesticks, Grip drawn to his drinks cabinet (again until he is in sight of the window: his walk is naive, the
   guards stand in it, and he chases out of sight), the Phoenix agent's arrows through the window, his keys
   to the Black Arm agent, a candlestick each for the armbands; the feather off a firebird the Phoenix agent kills, refused without ice
   gloves; Gerrant's slime, the oil (herblore, a world item here) on the rod; both agents done, the guild door opens. The lava eel is a
   world item (Fishing 53 at the Taverley Dungeon lava with the oily rod is skill_data/fish.tsv). */
static int heroes_quest(void) {
    enum { ACHIETTIES = 4923, STRAVEN = 5212, KATRINE = 5210, ALFONSE = 4920, CHARLIE = 4921, GRUBOR = 4916, TROBERT = 4917, GARV = 4915,
           GRIP = 4919, GERRANT = 2891, FIREBIRD = 4927, TREASURE_DOOR = 2621, SIDE_DOOR = 2622, HERO_DOOR = 2624,
           GRUBOR_DOOR = 2626, GARV_DOOR = 2627, KITCHEN_DOOR = 2628, PANEL = 2629, CHEST = 2632, CABINET = 2635 };
    const uint32_t P = 2, B = 3;
    A = 0;
    TRY(talk(ACHIETTIES, "achietties without the requirements"));
    TRY(choose("I'm a hero, may I apply to join?"));
    CHECK("55 quest points to apply", osrs_quest_status(ag()->quest, OSRS_QUEST_HEROES) == OSRS_QUEST_NOT_STARTED);
    for (uint32_t k = P; k <= B; k++) {
        A = k;
        osrs_obj_inv_clear(&ag()->inv);
        osrs_obj_worn_clear(&ag()->worn);
        heroes_prereqs();
        TRY(talk(ACHIETTIES, "achietties"));
        TRY(choose("I'm a hero, may I apply to join?"));
        TRY(choose("I'll start looking for all those things then."));
        CHECK("heroes' quest started", var_is(OSRS_QUEST_HEROES, 1));
    }
    A = P;
    TRY(talk(STRAVEN, "straven"));
    CHECK("straven sends the phoenix to alfonse", var_is(OSRS_QUEST_HEROES, 2));
    TRY(talk(ALFONSE, "alfonse"));
    TRY(choose("Do you sell Gherkins?"));
    CHECK("gherkins", var_is(OSRS_QUEST_HEROES, 3));
    world_agent_place(W, A, 2788, 3188, 0);
    step();
    TRY(click_loc_at(KITCHEN_DOOR, osrs_world_pack_tile(2788, 3189, 0), 1, -1, 0, "the kitchen door"));
    CHECK("into the kitchen", at_tile(2788, 3190, 0));
    TRY(talk(CHARLIE, "charlie"));
    TRY(choose("I'm looking for a gherkin..."));
    TRY(choose("I want to steal Scarface Pete's candlesticks."));
    CHECK("charlie's secret door", var_is(OSRS_QUEST_HEROES, 4));
    world_agent_place(W, A, 2787, 3190, 0);
    step();
    TRY(click_loc_at(PANEL, osrs_world_pack_tile(2787, 3190, 0), 1, -1, 0, "the kitchen panel"));
    CHECK("through the panel into the garden", at_tile(2786, 3190, 0));
    A = B;
    TRY(talk(KATRINE, "katrine"));
    TRY(choose("Is there any way I can get the rank of master thief?"));
    CHECK("katrine sends the black arm to brimhaven", var_is(OSRS_QUEST_HEROES, 7));
    world_agent_place(W, A, 2810, 3170, 0);
    step();
    TRY(click_loc_at(GRUBOR_DOOR, osrs_world_pack_tile(2811, 3170, 0), 1, -1, 0, "grubor's door"));
    TRY(choose("Four leaved clover."));
    TRY(click_loc_at(GRUBOR_DOOR, osrs_world_pack_tile(2811, 3170, 0), 1, -1, 0, "into the hideout"));
    CHECK("the password lets the black arm in", var_is(OSRS_QUEST_HEROES, 8) && at_tile(2811, 3170, 0));
    TRY(talk(TROBERT, "trobert"));
    TRY(choose("So can you help me get Scarface Pete's candlesticks?"));
    TRY(choose("I volunteer to undertake that mission!"));
    CHECK("hartigen's id papers", var_is(OSRS_QUEST_HEROES, 9) && slot_of(obj("id_papers")) >= 0);
    TRY(talk(GARV, "garv in plain clothes"));
    CHECK("garv wants black armour", var_is(OSRS_QUEST_HEROES, 9));
    const char* armour[3] = {"black_full_helm", "black_platebody", "black_platelegs"};
    for (int i = 0; i < 3; i++) {
        give(armour[i], 1);
        TRY(equip(armour[i], 1));
    }
    TRY(talk(GARV, "garv"));
    CHECK("garv lets hartigen in", var_is(OSRS_QUEST_HEROES, 10));
    world_agent_place(W, A, 2774, 3187, 0);
    step();
    TRY(click_loc_at(GARV_DOOR, osrs_world_pack_tile(2774, 3187, 0), 1, -1, 0, "into the mansion"));
    CHECK("in the mansion", at_tile(2774, 3188, 0));
    TRY(talk(GRIP, "grip"));
    TRY(choose("So what do my duties involve?"));
    TRY(choose("Anything I can do now?"));
    CHECK("papers to grip, his misc key", var_is(OSRS_QUEST_HEROES, 11) && slot_of(obj("misc_key")) >= 0 && slot_of(obj("id_papers")) < 0);
    TRY(hand_over(B, P, "misc_key", 1));
    A = P;
    world_agent_place(W, A, 2781, 3196, 0);
    step();
    TRY(click_loc_at(SIDE_DOOR, osrs_world_pack_tile(2781, 3197, 0), 1, -1, 0, "the side door without a key"));
    CHECK("the side door is locked", at_tile(2781, 3196, 0));
    TRY(use_on_loc("misc_key", SIDE_DOOR, osrs_world_pack_tile(2781, 3197, 0), 0, "misc key on the side door"));
    CHECK("into the windowed room", at_tile(2781, 3197, 0));
    give("shortbow", 1);
    TRY(equip("shortbow", 1));
    give("bronze_arrow", 100);
    TRY(equip("bronze_arrow", 1));
    world_agent_place(W, A, 2781, 3198, 0);
    step();
    A = B;
    uint32_t grip = spawn_of(GRIP);
    world_agent_place(W, A, 2776, 3197, 0);
    step();
#define GRIP_SEEN world_line_ray(W, 0, 2781, 3198, W->npcs[grip].x, W->npcs[grip].y, 1, 1, WORLD_RAY_SIGHT)
    for (int round = 0; round < 10 && W->npcs[grip].mode != WORLD_NPC_DEAD; round++) {
        A = B;
        for (int k = 0; k < 20 && !GRIP_SEEN; k++) {
            TRY(click_loc_at(CABINET, osrs_world_pack_tile(2775, 3196, 0), 1, -1, 0, "grip's drinks cabinet"));
            TRY(choose("He won't notice me having a quick look."));
            for (int t = 0; t < 12 && !GRIP_SEEN; t++) step();
        }
        A = P;
        world_agent_place(W, A, 2781, 3198, 0);
        IN[A] = (WorldInput){.handle = grip, .click = WORLD_CLICK_NPC, .op = 2};
        for (int t = 0; t < 120 && W->npcs[grip].mode != WORLD_NPC_DEAD && ag()->message != WORLD_MSG_CANT_REACH; t++) step();
    }
#undef GRIP_SEEN
    CHECK("grip dead through the window", W->npcs[grip].mode == WORLD_NPC_DEAD);
    CHECK("the phoenix killed grip", var_is(OSRS_QUEST_HEROES, 5));
    A = B;
    TRY(take("grip_keys", "grip's keys"));
    world_agent_place(W, A, 2763, 3197, 0);
    step();
    TRY(click_loc_at(TREASURE_DOOR, osrs_world_pack_tile(2764, 3197, 0), 1, -1, 0, "the treasure room without the key"));
    CHECK("the treasure room is locked", at_tile(2763, 3197, 0));
    TRY(use_on_loc("grip_keys", TREASURE_DOOR, osrs_world_pack_tile(2764, 3197, 0), 0, "grip's keys on the treasure door"));
    CHECK("into the treasure room", at_tile(2764, 3197, 0));
    TRY(click_loc_at(CHEST, osrs_world_pack_tile(2766, 3199, 0), 1, -1, 0, "the candlestick chest"));
    CHECK("two candlesticks", w_inv_count(W, A, obj("petecandlestick")) == 2 && var_is(OSRS_QUEST_HEROES, 12));
    for (int t = 0; t < 200 && W->npcs[grip].mode == WORLD_NPC_DEAD; t++) step();
    goto_npc(grip);
    give("shortbow", 1);
    TRY(equip("shortbow", 1));
    give("bronze_arrow", 50);
    TRY(equip("bronze_arrow", 1));
    IN[A] = (WorldInput){.handle = grip, .click = WORLD_CLICK_NPC, .op = 2};
    for (int t = 0; t < 30; t++) step();
    CHECK("the black arm can't hurt grip", W->combat.npc[grip].hp == OSRS_NPC_DEFS[W->combat.npc[grip].def].hp);
    TRY(hand_over(B, P, "petecandlestick", 1));
    TRY(talk(KATRINE, "katrine with a candlestick"));
    TRY(choose("I have a candlestick now!"));
    CHECK("black arm's armband", var_is(OSRS_QUEST_HEROES, 13) && slot_of(obj("master_thief_armband")) >= 0);
    A = P;
    TRY(talk(STRAVEN, "straven with a candlestick"));
    CHECK("phoenix armband", var_is(OSRS_QUEST_HEROES, 6) && slot_of(obj("master_thief_armband")) >= 0);
    goto_npc(spawn_of(FIREBIRD));
    TRY(fight(spawn_of(FIREBIRD), "an entrana firebird"));
    int hp = ag()->p.current[OSRS_SKILL_HITPOINTS];
    uint16_t feather = obj("hot_feather");
    for (uint16_t i = 0; i < W->obj_used; i++)
        if (W->objs[i].obj == feather && world_obj_visible(W, &W->objs[i], A)) {
            IN[A] = (WorldInput){.tile = W->objs[i].tile, .type = feather, .click = WORLD_CLICK_OBJ, .op = 3};
            break;
        }
    TRY(act("the hot feather barehanded"));
    CHECK("too hot without ice gloves", slot_of(feather) < 0 && ag()->p.current[OSRS_SKILL_HITPOINTS] < hp);
    give("ice_gloves", 1);
    TRY(equip("ice_gloves", 1));
    TRY(take("hot_feather", "the hot feather in ice gloves"));
    TRY(talk(GERRANT, "gerrant"));
    TRY(choose("I want to find out how to catch a lava eel."));
    CHECK("blamish snail slime", slot_of(obj("blamish_snail_slime")) >= 0);
    give("blamish_oil", 1);
    give("fishing_rod", 1);
    TRY(use_held("blamish_oil", "fishing_rod", "oil on the rod"));
    CHECK("oily fishing rod", slot_of(obj("oily_fishing_rod")) >= 0 && slot_of(obj("blamish_oil")) < 0 && slot_of(obj("fishing_rod")) < 0);
    give("lava_eel", 1);
    Snapshot sp = snap(OSRS_QUEST_HEROES);
    TRY(talk(ACHIETTIES, "achietties with the three items (phoenix)"));
    check_done("heroes' quest (phoenix)", OSRS_QUEST_HEROES, &sp);
    world_agent_place(W, A, 2902, 3510, 0);
    step();
    TRY(click_loc_at(HERO_DOOR, osrs_world_pack_tile(2902, 3510, 0), 1, -1, 0, "the heroes' guild door"));
    CHECK("into the heroes' guild", at_tile(2901, 3510, 0));
    A = B;
    give("hot_feather", 1);
    give("lava_eel", 1);
    Snapshot sb = snap(OSRS_QUEST_HEROES);
    TRY(talk(ACHIETTIES, "achietties with the three items (black arm)"));
    check_done("heroes' quest (black arm)", OSRS_QUEST_HEROES, &sb);
    return 1;
}

static uint32_t br_var(OsrsQuestVarRef r) { return osrs_quest_var_get(ag()->quest, r); }

/* Picks the puzzle's answer (the first picture of each, wiki Barrows/Strategies) or, wrong, any other. */
static int br_puzzle(int right) {
    static const char* const answers[4] = {"Picture 6731", "Picture 6725", "Picture 6719", "Picture 6713"};
    if (!at_menu()) return fail("barrows puzzle menu");
    const OsrsQuestNode* m = &OSRS_QUEST_NODES[dialog()];
    for (int k = 0; k < m->a; k++) {
        const char* t = OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text];
        int is = !strcmp(t, answers[0]) || !strcmp(t, answers[1]) || !strcmp(t, answers[2]) || !strcmp(t, answers[3]);
        if (is == right) return choose(t);
    }
    return fail("barrows puzzle option");
}

/* The Barrows run: a dig into Ahrim's crypt (a new run: tunnel brother, ladder corner, six locked doors), the prayer drain, Ahrim raised
   and killed, the stairs up; the tunnel brother set to Verac, his sarcophagus's hidden tunnel; the centre puzzle door answered wrong
   (the layout moves) and right; the chest's brother and loot (only coins or the killed brothers' pieces at this potential); the ladder
   back to Verac's crypt after the loot starts a new run. No auto retaliate, room b's skeletons
   gone for the puzzle: their hits would close its dialogue (a queued hit closes the modal). */
static int barrows(void) {
    enum { AHRIM = 1672, VERAC = 1677, AHRIM_SARC = 20770, VERAC_SARC = 20772, AHRIM_STAIRS = 20667, DOOR_E_R = 20685, CHEST = 20973, LADDER_A = 20674 };
    ag()->c.auto_retaliate = 0;
    osrs_obj_inv_clear(&ag()->inv);
    give("spade", 1);
    world_agent_place(W, A, 3565, 3289, 0);
    step();
    TRY(held_op("spade", 1, "dig on ahrim's mound"));
    CHECK("into ahrim's crypt", at_tile(3557, 9703, 3));
    uint32_t locked = 0;
    for (int d = 0; d < 16; d++) locked += br_var(*WBR_DOORS[d]);
    CHECK("a new run", br_var(OSRS_QUEST_VAR_BR_TUNNEL) >= 1 && br_var(OSRS_QUEST_VAR_BR_TUNNEL) <= 6 && br_var(OSRS_QUEST_VAR_BR_CORNER) >= 1 &&
          br_var(OSRS_QUEST_VAR_BR_CORNER) <= 4 && locked == 6);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_BR_TUNNEL, 6);
    ag()->p.current[OSRS_SKILL_PRAYER] = 50;
    for (int t = 0; t < 40 && ag()->p.current[OSRS_SKILL_PRAYER] == 50; t++) step();
    CHECK("8 prayer drained, no brother killed", ag()->p.current[OSRS_SKILL_PRAYER] == 42);
    TRY(op_loc(AHRIM_SARC, 1, 1, "ahrim's sarcophagus"));
    CHECK("ahrim rises", owned_of(AHRIM) != WORLD_NONE32);
    TRY(kill_owned(AHRIM, "ahrim"));
    CHECK("ahrim killed, his level the potential", br_var(OSRS_QUEST_VAR_BR_KILLED_AHRIM) == 1 && br_var(OSRS_QUEST_VAR_BR_KILLED_MONSTER) == 98);
    TRY(op_loc(AHRIM_SARC, 1, 1, "ahrim's sarcophagus again"));
    CHECK("a killed brother stays down", owned_of(AHRIM) == WORLD_NONE32);
    TRY(op_loc(AHRIM_STAIRS, 1, 1, "ahrim's stairs"));
    CHECK("up on ahrim's mound", at_tile(3565, 3289, 0));
    world_agent_place(W, A, 3557, 3297, 0);
    step();
    TRY(held_op("spade", 1, "dig on verac's mound"));
    CHECK("into verac's crypt, the same run", at_tile(3578, 9706, 3) && br_var(OSRS_QUEST_VAR_BR_KILLED_AHRIM) == 1);
    TRY(op_loc(VERAC_SARC, 1, 1, "verac's sarcophagus"));
    TRY(choose("Yeah I'm fearless!"));
    static const int arrive[4][2] = {{3534, 9711}, {3568, 9711}, {3534, 9677}, {3568, 9677}};
    uint32_t corner = br_var(OSRS_QUEST_VAR_BR_CORNER);
    CHECK("into the ladder corner, its ladder shown", at_tile(arrive[corner - 1][0], arrive[corner - 1][1], 0) &&
          br_var(OSRS_QUEST_VAR_BR_LADDER) == 1 && owned_of(VERAC) == WORLD_NONE32);
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->npcs[i].plane == 0 && W->npcs[i].x >= 3546 && W->npcs[i].x <= 3557 && W->npcs[i].y >= 9706 && W->npcs[i].y <= 9717 &&
            world_npc_targetable(&W->npcs[i]))
            world_npc_despawn(W, i);
    osrs_quest_var_set(ag()->quest, *WBR_DOORS[4], 0);
    world_agent_place(W, A, 3552, 9706, 0);
    step();
    TRY(click_loc_at(DOOR_E_R, osrs_world_pack_tile(3552, 9705, 0), 1, -1, 0, "the centre puzzle door"));
    TRY(br_puzzle(0));
    CHECK("a wrong answer moves the ladder", br_var(OSRS_QUEST_VAR_BR_CORNER) != corner && at_tile(3552, 9706, 0));
    osrs_quest_var_set(ag()->quest, *WBR_DOORS[4], 0);
    TRY(click_loc_at(DOOR_E_R, osrs_world_pack_tile(3552, 9705, 0), 1, -1, 0, "the centre puzzle door again"));
    for (int t = 0; t < 4; t++) {
            step();
    }
    TRY(br_puzzle(1));
    CHECK("solved, through the door", br_var(OSRS_QUEST_VAR_BR_SOLVED) == 1 && at_tile(3552, 9705, 0));
    TRY(click_loc_at(DOOR_E_R, osrs_world_pack_tile(3551, 9701, 0), 1, -1, 0, "into the chest room"));
    CHECK("in the chest room", ag()->p.y <= 9700);
    TRY(op_loc(CHEST, 1, 1, "open the chest"));
    CHECK("verac comes for his chest", owned_of(VERAC) != WORLD_NONE32);
    TRY(kill_owned(VERAC, "verac"));
    uint32_t coins = w_inv_count(W, A, obj("coins"));
    TRY(op_loc(CHEST, 1, 1, "search the chest"));
    int only = w_inv_count(W, A, obj("coins")) > coins;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
        uint16_t o = ag()->inv.obj[i];
        if (o == OSRS_OBJ_NONE || o == obj("coins") || o == obj("spade")) continue;
        int piece = 0;
        for (int k = 0; k < 4; k++) piece |= o == WBR_BROTHER_ITEMS[0][k] || o == WBR_BROTHER_ITEMS[5][k];
        only &= piece;
    }
    CHECK("the loot: coins or ahrim's and verac's pieces at potential 217", only && br_var(OSRS_QUEST_VAR_BR_LOOTED) == 1);
    uint32_t held = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) held += ag()->inv.obj[i] != OSRS_OBJ_NONE;
    TRY(op_loc(CHEST, 1, 1, "search the chest again"));
    uint32_t after = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) after += ag()->inv.obj[i] != OSRS_OBJ_NONE;
    CHECK("the chest is empty", after == held);
    corner = br_var(OSRS_QUEST_VAR_BR_CORNER);
    world_agent_place(W, A, (uint32_t)arrive[corner - 1][0], (uint32_t)arrive[corner - 1][1], 0);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_BR_LADDER, 1);
    step();
    TRY(op_loc(LADDER_A + corner - 1, 1, 1, "the ladder"));
    CHECK("up into verac's crypt, a new run", at_tile(3578, 9706, 3) && br_var(OSRS_QUEST_VAR_BR_LOOTED) == 0 &&
          br_var(OSRS_QUEST_VAR_BR_KILLED_AHRIM) == 0 && br_var(OSRS_QUEST_VAR_BR_KILLED_MONSTER) == 0);
    return 1;
}

/* Legends' Quest stages 1-2 on agent 1: refused at the gate without the quests, let in by a guard once eligible, Radimus's start, the
   machete, a jungle plant cut through, the three sections mapped (each tried until the Crafting roll lands) to the complete map; the map
   shown to a forester for the bullroarer, swung in the jungle until Gujuo comes, his talk to the rescue of Ungadulu. */
static int legends_stage1(void) {
    enum { GATE_L = 2391, GUARD = 3951, RADIMUS = 3953, CUPBOARD = 2885, PLANT = 2892, FORESTER = 3954, GUJUO = 3956, ROCK = 2900, DESK = 2910, FIRE = 2908, REEDS = 2944, POOL = 2942, BOOKCASE = 2911,
           LOCKGATE = 2912, BOULDER1 = 2919, BOULDER2 = 2920, BOULDER3 = 2921, STRGATE = 2922, JAGGED = 2926, MARKED = 2927, GEMROCK = 2928,
           UNGADULU = 3957, NEZIKCHENED = 3962, MGATE = 2930, WINCH = 2934, WINCH_ROPE = 2935, LEDGE0 = 2959,
           SAN_TOJALON = 3964, IRVIG_SENAY = 3965, RANALPH_DEVERE = 3966, FURNACE = 2966, EYE = 2965, RECESS = 2969, BARRIER = 2971, BOULDER = 3967,
           ECHNED = 3968, VIYELDI = 3963, WATERPOOL = 2941, SOIL = 2956, SAPLING = 2946, TREE_ADULT = 2948, TREE_FELLED = 2950,
           TREE_TRIMMED = 2952, TREE_TOTEM = 2954, EVIL_TOTEM = 2936 };
    const int need[5] = {OSRS_QUEST_FAMILYCREST, OSRS_QUEST_HEROES, OSRS_QUEST_SHILOVILLAGE, OSRS_QUEST_UNDERGROUNDPASS, OSRS_QUEST_WATERFALL};
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_agent_place(W, A, 2729, 3348, 0);
    step();
    TRY(op_loc(GATE_L, 1, 0, "the legends' guild gate"));
    TRY(choose("What is this place?"));
    TRY(choose("Can I go on the quest?"));
    if (at_menu()) TRY(choose("Ok thanks."));
    TRY(settle("refused"));
    CHECK("not eligible stays out", ag()->p.y < 3350);
    for (int i = 0; i < 5; i++) osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[need[i]].progress, OSRS_QUEST_DEFS[need[i]].endstate);
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 107;
    for (int k = 0; k < OSRS_SKILL_COUNT; k++)
        if (k != OSRS_SKILL_SAILING && ag()->p.base[k] < 60) world_skill_set_level(&ag()->p, (OsrsSkill)k, 60);
    world_agent_place(W, A, 2729, 3348, 0);
    step();
    TRY(op_loc(GATE_L, 1, 0, "the gate, eligible"));
    TRY(choose("What is this place?"));
    TRY(choose("Can I go on the quest?"));
    TRY(choose("Yes, I'd like to talk to Grand Vizier Erkle."));
    CHECK("the guard lets the agent in", at_tile(2728, 3350, 0));
    TRY(talk(RADIMUS, "radimus"));
    TRY(choose("Yes actually, what's involved?"));
    TRY(choose("Yes, it sounds great!"));
    CHECK("legends' quest started, the notes", var_is(OSRS_QUEST_LEGENDS, 1) && slot_of(obj("thkaramjamap")) >= 0);
    TRY(op_loc(CUPBOARD, 1, 1, "the machete cupboard"));
    CHECK("a machete", slot_of(obj("machette")) >= 0);
    give("rune_axe", 1);
    WorldLoc plant = find_loc(PLANT, 0);
    TRY(op_loc(PLANT, 1, 1, "a jungle plant"));
    int px = (int)osrs_world_tile_x(plant.tile), py = (int)osrs_world_tile_y(plant.tile);
    CHECK("cut through to the plant's far side", (ag()->p.x - px) * (ag()->p.x - px) + (ag()->p.y - py) * (ag()->p.y - py) <= 2 &&
          !(ag()->p.x == px && ag()->p.y == py));
    static const int section[3][2] = {{2790, 2905}, {2850, 2905}, {2920, 2905}};
    for (int k = 0; k < 3; k++) {
        place_near((uint32_t)section[k][0], (uint32_t)section[k][1], 0);
        step();
        for (int t = 0; t < 40 && slot_of(obj("thkaramjamap")) >= 0 && !var_is(OSRS_QUEST_LEGENDS, 2); t++) {
            if (slot_of(obj("papyrus")) < 0) give("papyrus", 1);
            if (slot_of(obj("charcoal")) < 0) give("charcoal", 1);
            uint32_t before = W->tally[A].quest_aux;
            TRY(held_op("thkaramjamap", 2, "map a section"));
            TRY(settle("mapping"));
            if (W->tally[A].quest_aux != before) break;
        }
    }
    CHECK("the jungle mapped", var_is(OSRS_QUEST_LEGENDS, 2) && slot_of(obj("thkaramjamapcomp")) >= 0 && slot_of(obj("thkaramjamap")) < 0);
    TRY(use_on_npc("thkaramjamapcomp", FORESTER, "the map shown to a forester"));
    TRY(choose("Yes, go ahead make a copy!"));
    CHECK("the bullroarer for a copy", var_is(OSRS_QUEST_LEGENDS, 3) && slot_of(obj("bullroarer")) >= 0);
    place_near(2850, 2905, 0);
    step();
    for (int k = 0; k < 12 && !at_menu(); k++) {
        for (int t = 0; t < 9; t++) step();
        TRY(held_op("bullroarer", 1, "swing the bullroarer"));
    }
    CHECK("gujuo answers the bullroarer", at_menu() && owned_of(GUJUO) != WORLD_NONE32);
    const char* gujuo[6] = {"I was hoping to attract the attention of a native.", "I want to develop friendly relations with your people.",
                            "Can you get your people together?", "What can we do instead then?", "How do we make the totem pole?",
                            "I will release Ungadulu..."};
    for (int k = 0; k < 6; k++) TRY(choose(gujuo[k]));
    CHECK("ungadulu's rescue accepted, gujuo gone", var_is(OSRS_QUEST_LEGENDS, 5) && owned_of(GUJUO) == WORLD_NONE32);
    TRY(op_loc(ROCK, 1, 1, "the rocks"));
    CHECK("the cave found", var_is(OSRS_QUEST_LEGENDS, 6) && at_menu());
    for (int k = 0; k < 20 && ag()->p.y < 9000; k++) {
        if (!at_menu()) TRY(op_loc(ROCK, 1, 1, "the rocks again"));
        TRY(choose("Yes, I'll crawl through, I'm very athletic."));
        TRY(settle("crawl"));
    }
    CHECK("through the crevice into the cave", at_tile(2773, 9341, 0));
    TRY(op_loc(DESK, 1, 1, "the shaman's desk"));
    CHECK("the shaman's tome", slot_of(obj("shamans_tome")) >= 0);
    world_agent_place(W, A, 2786, 9327, 0);
    step();
    TRY(click_loc_at(FIRE, osrs_world_pack_tile(2788, 9326, 0), 2, -1, 0, "investigate the flames"));
    TRY(choose("Who are you?"));
    TRY(choose("Where do I get pure water from?"));
    CHECK("ungadulu spoken", var_is(OSRS_QUEST_LEGENDS, 7));
    place_near(2850, 2905, 0);
    step();
    for (int k = 0; k < 12 && !at_menu(); k++) {
        for (int t = 0; t < 9; t++) step();
        TRY(held_op("bullroarer", 1, "the bullroarer again"));
    }
    TRY(choose("I need some pure water to douse some magic flames."));
    CHECK("gujuo tells of the pool", var_is(OSRS_QUEST_LEGENDS, 8));
    TRY(choose("What kind of a vessel?"));
    TRY(choose("Ok thanks for your help."));
    CHECK("gujuo's sketch", slot_of(obj("goldbowlpic")) >= 0);
    give("goldbowl_empty", 1);
    for (int k = 0; k < 12 && !at_menu(); k++) {
        for (int t = 0; t < 9; t++) step();
        TRY(held_op("bullroarer", 1, "the bullroarer for the bowl"));
    }
    TRY(choose("Yes, I'd like you to bless my gold bowl."));
    for (int k = 0; k < 20 && slot_of(obj("goldbowlbless_empty")) < 0 && at_menu(); k++) {
        ag()->p.current[OSRS_SKILL_PRAYER] = ag()->p.base[OSRS_SKILL_PRAYER];
        TRY(choose("Yes, I'd like to bless my gold bowl."));
    }
    CHECK("the bowl blessed", slot_of(obj("goldbowlbless_empty")) >= 0);
    while (at_menu()) TRY(choose("Ok thanks for your help."));
    give("knife", 1);
    TRY(use_on_loc("knife", REEDS, osrs_world_pack_tile(2836, 2916, 0), 1, "a reed cut"));
    CHECK("a hollow reed", slot_of(obj("reed_hollow")) >= 0);
    TRY(use_on_loc("reed_hollow", POOL, osrs_world_pack_tile(2837, 2915, 0), 1, "the reed in the pool"));
    CHECK("pure water in the blessed bowl", var_is(OSRS_QUEST_LEGENDS, 10) && slot_of(obj("goldbowlbless_pure")) >= 0);
    world_agent_place(W, A, 2787, 9326, 0);
    step();
    TRY(use_on_loc("goldbowlbless_pure", FIRE, osrs_world_pack_tile(2788, 9326, 0), 0, "pure water on the flames"));
    CHECK("through the doused flames into the octagram", at_tile(2789, 9326, 0));
    static const struct { const char* gem; int x, y; } rocks[7] = {{"opal", 2764, 9309}, {"jade", 2771, 9303}, {"red_topaz", 2772, 9295},
        {"sapphire", 2781, 9291}, {"diamond", 2774, 9287}, {"ruby", 2767, 9289}, {"emerald", 2757, 9297}};
    static const OsrsSkill trials[4] = {OSRS_SKILL_THIEVING, OSRS_SKILL_MINING, OSRS_SKILL_STRENGTH, OSRS_SKILL_AGILITY};
    for (int k = 0; k < 4; k++) ag()->p.base[trials[k]] = ag()->p.current[trials[k]] = 99;
    give("lockpick", 1), give("rune_pickaxe", 1), give("soulrune", 1), give("mindrune", 1), give("earthrune", 1), give("lawrune", 2);
    for (int k = 0; k < 7; k++) give(rocks[k].gem, 1);
    for (int k = 0; k < 6 && !at_tile(2800, 9340, 0); k++) {
        TRY(op_loc(BOOKCASE, 1, k == 0, "the bookcase"));
        TRY(choose("Yes please!"));
        TRY(settle("the crevice"));
    }
    CHECK("through the bookcase crevice", at_tile(2800, 9340, 0));
    for (int k = 0; k < 6 && ag()->p.y >= 9332; k++) TRY(click_loc_at(LOCKGATE, osrs_world_pack_tile(2810, 9332, 0), 2, -1, 0, "pick the gate's lock"));
    CHECK("through the lockpicked gate", ag()->p.y < 9332);
    static const int boulders[3][2] = {{BOULDER1, 9327}, {BOULDER2, 9323}, {BOULDER3, 9319}};
    for (int b = 0; b < 3; b++) {
        for (int k = 0; k < 6 && ag()->p.y >= boulders[b][1]; k++)
            TRY(click_loc_at((uint32_t)boulders[b][0], osrs_world_pack_tile(2809, (uint32_t)boulders[b][1], 0), 1, -1, 0, "smash a boulder"));
        CHECK("past a boulder", ag()->p.y < boulders[b][1]);
    }
    for (int k = 0; k < 6 && ag()->p.y >= 9314; k++) {
        TRY(click_loc_at(STRGATE, osrs_world_pack_tile(2810, 9314, 0), 1, -1, 0, "the strength gate"));
        TRY(choose("Yes, I'm very strong, I'll force them open."));
        TRY(settle("force the gate"));
    }
    CHECK("through the strength gate", ag()->p.y < 9314);
    TRY(click_loc_at(JAGGED, osrs_world_pack_tile(2789, 9295, 0), 1, -1, 0, "the jagged wall"));
    CHECK("over the jagged wall", at_tile(2789, 9296, 0));
    static const char* const runes[5] = {"soulrune", "mindrune", "earthrune", "lawrune", "lawrune"};
    for (int k = 0; k < 5; k++) TRY(use_on_loc(runes[k], MARKED, osrs_world_pack_tile(2779, 9305, 0), 0, runes[k]));
    TRY(choose("Yes, I'll go through!"));
    CHECK("SMELL opens the marked wall into the gem room", at_tile(2774, 9301, 0));
    for (int k = 0; k < 7; k++) TRY(use_on_loc(rocks[k].gem, GEMROCK, osrs_world_pack_tile((uint32_t)rocks[k].x, (uint32_t)rocks[k].y, 0), 0, rocks[k].gem));
    TRY(settle("the gems light the room"));
    TRY(take("book_of_binding", "the book of binding"));
    CHECK("the book of binding, the gems spent", slot_of(obj("opal")) < 0 && slot_of(obj("emerald")) < 0);
    world_agent_place(W, A, 2789, 9326, 0);
    step();
    TRY(use_on_npc("book_of_binding", UNGADULU, "the book on ungadulu"));
    CHECK("nezikchened summoned for the agent", var_is(OSRS_QUEST_LEGENDS, 11) && owned_of(NEZIKCHENED) != WORLD_NONE32);
    TRY(kill_owned(NEZIKCHENED, "nezikchened beaten"));
    CHECK("nezikchened beaten", var_is(OSRS_QUEST_LEGENDS, 12));
    TRY(talk(UNGADULU, "ungadulu freed"));
    TRY(choose("I need to collect some Yommi tree seeds for Gujuo."));
    TRY(choose("Ok, thanks..."));
    CHECK("ungadulu's yommi seeds", slot_of(obj("yommiseeds")) >= 0);
    TRY(use_held("yommiseeds", "goldbowlbless_pure", "the seeds in the pure water"));
    CHECK("the seeds germinated, the bowl emptied", var_is(OSRS_QUEST_LEGENDS, 13) && slot_of(obj("yommiseeds")) < 0 &&
          slot_of(obj("yommiseeds_germ")) >= 0 && slot_of(obj("goldbowlbless_empty")) >= 0);
    TRY(use_on_loc("knife", REEDS, osrs_world_pack_tile(2836, 2916, 0), 1, "another reed"));
    TRY(use_on_loc("reed_hollow", POOL, osrs_world_pack_tile(2837, 2915, 0), 1, "the reed in the pool again"));
    CHECK("the pool dried up", var_is(OSRS_QUEST_LEGENDS, 14) && slot_of(obj("goldbowlbless_empty")) >= 0);
    place_near(2850, 2905, 0);
    step();
    for (int k = 0; k < 12 && !at_menu(); k++) {
        for (int t = 0; t < 9; t++) step();
        TRY(held_op("bullroarer", 1, "the bullroarer for the dried pool"));
    }
    TRY(choose("The water pool has dried up and I need more water."));
    TRY(choose("Where is the source of the spring of pure water?"));
    TRY(choose("If I went, could you help me?"));
    CHECK("gujuo's bravery potion recipe", var_is(OSRS_QUEST_LEGENDS, 15));
    int water = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_SPELL && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_LOC &&
            SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == obj("water_orb"))
            water = r;
    ag()->p.base[OSRS_SKILL_MAGIC] = ag()->p.current[OSRS_SKILL_MAGIC] = 99;
    give("stafforb", 1), give("waterrune", 30), give("cosmicrune", 3), give("rope", 1);
    world_agent_place(W, A, 2763, 9311, 0);
    step();
    WorldLoc gate = find_loc(MGATE, osrs_world_pack_tile(2762, 9313, 0));
    IN[A] = (WorldInput){.tile = gate.tile, .type = gate.def, .click = WORLD_CLICK_LOC, .op = WORLD_OP_SPELL, .shape_angle = gate.shape_angle,
                         .spell = (uint16_t)(water + 1)};
    TRY(act("charge water orb on the magic gate"));
    CHECK("through the magic gate, the orb spent", at_tile(2763, 9320, 0) && slot_of(obj("stafforb")) < 0 && slot_of(obj("cosmicrune")) < 0);
    TRY(use_on_loc("rope", WINCH, osrs_world_pack_tile(2759, 9329, 0), 0, "the rope on the winch"));
    WorldLoc winch = find_loc(WINCH, osrs_world_pack_tile(2759, 9329, 0));
    WorldInput roped = {.tile = winch.tile, .type = osrs_world_def_of_cache_id(W->s, WINCH_ROPE), .click = WORLD_CLICK_LOC, .op = 1,
                        .shape_angle = winch.shape_angle};
    IN[A] = roped;
    TRY(act("climb down the winch"));
    TRY(choose("Yes, I'll shimmy down the rope into possible doom."));
    CHECK("too scared without the bravery potion", var_is(OSRS_QUEST_LEGENDS, 15) && ag()->p.y > 9000);
    give("ardrigal_sol", 1), give("snake_weed", 1);
    TRY(use_held("snake_weed", "ardrigal_sol", "the bravery potion mixed"));
    TRY(held_op("bravery_pot", 1, "drink the bravery potion"));
    TRY(choose("Yes, I'll bravely drink the bravery potion."));
    CHECK("the bravery potion drunk", slot_of(obj("bravery_pot")) < 0 && slot_of(obj("vial_empty")) >= 0);
    TRY(op_loc(WINCH, 1, 0, "search the winch for the rope"));
    IN[A] = roped;
    TRY(act("climb down the winch again"));
    TRY(choose("Yes, I'll shimmy down the rope into possible doom."));
    CHECK("down the winch into the viyeldi caves", var_is(OSRS_QUEST_LEGENDS, 16) && ag()->p.y < 5000);
    world_agent_place(W, A, 2376, 4717, 0);
    step();
    TRY(click_loc_at(LEDGE0, osrs_world_pack_tile(2377, 4717, 0), 1, -1, 0, "the rocky ledge the safe way"));
    CHECK("over the rocky ledge", at_tile(2378, 4717, 0));
    static const uint16_t heroes[3] = {SAN_TOJALON, IRVIG_SENAY, RANALPH_DEVERE};
    static const char* const sections[3] = {"heartcrystal_sectiona", "heartcrystal_sectionb", "heartcrystal_sectionc"};
    for (int k = 0; k < 3; k++) {
        world_quest_kill(W, A, spawn_of(heroes[k]));
        TRY(settle("a hero beaten"));
        CHECK("a hero's crystal piece", slot_of(obj(sections[k])) >= 0);
    }
    ag()->p.base[OSRS_SKILL_CRAFTING] = ag()->p.current[OSRS_SKILL_CRAFTING] = 99;
    for (int k = 0; k < 3; k++) TRY(use_on_loc(sections[k], FURNACE, osrs_world_pack_tile(2426, 4726, 0), 1, sections[k]));
    CHECK("the heart crystal fused", var_is(OSRS_QUEST_LEGENDS, 17) && slot_of(obj("heartcrystal")) >= 0);
    TRY(use_on_loc("heartcrystal", EYE, osrs_world_pack_tile(2410, 4715, 0), 1, "the heart on the dragon's eye"));
    CHECK("the heart glows", slot_of(obj("heartcrystal_glow")) >= 0);
    TRY(use_on_loc("heartcrystal_glow", RECESS, osrs_world_pack_tile(2422, 4691, 0), 1, "the glowing heart in the recess"));
    CHECK("the heart in the recess", var_is(OSRS_QUEST_LEGENDS, 18) && slot_of(obj("heartcrystal_glow")) < 0);
    world_agent_place(W, A, 2421, 4691, 0);
    step();
    TRY(click_loc_at(BARRIER, osrs_world_pack_tile(2421, 4690, 0), 1, -1, 0, "through the barrier"));
    CHECK("through the barrier", at_tile(2421, 4690, 0));
    TRY(click_npc(BOULDER, 1, -1, "push the boulder"));
    CHECK("echned zekin rises from the water", var_is(OSRS_QUEST_LEGENDS, 19) && owned_of(ECHNED) != WORLD_NONE32);
    TRY(choose("Who's asking?"));
    TRY(choose("What can I do about that?"));
    TRY(choose("I'll do what I must to get the water."));
    CHECK("echned's dark dagger", var_is(OSRS_QUEST_LEGENDS, 20) && slot_of(obj("deathdagger")) >= 0);
    TRY(choose("Ok, I'll do it."));
    CHECK("echned fades", owned_of(ECHNED) == WORLD_NONE32);
    place_near(2379, 4713, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(2379, 4712, 0), .type = obj("viyeldihat"), .click = WORLD_CLICK_OBJ, .op = 3};
    for (int t = 0; t < 20 && owned_of(VIYELDI) == WORLD_NONE32; t++) step();
    CHECK("viyeldi rises from his clothes", owned_of(VIYELDI) != WORLD_NONE32);
    TRY(equip("deathdagger", 1));
    IN[A] = (WorldInput){.handle = owned_of(VIYELDI), .click = WORLD_CLICK_NPC, .op = 2};
    TRY(act("attack viyeldi with the dark dagger wielded"));
    CHECK("the wielded dagger stabs viyeldi (the quest's attack op, not combat), the dagger glows",
          ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == obj("deathdaggerdone") && owned_of(VIYELDI) == WORLD_NONE32);
    TRY(click_npc(BOULDER, 1, -1, "push the boulder again"));
    CHECK("the glowing dagger to echned reveals nezikchened", owned_of(NEZIKCHENED) != WORLD_NONE32 &&
          ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
    TRY(kill_owned(NEZIKCHENED, "nezikchened beaten by the source"));
    CHECK("nezikchened beaten by the source", var_is(OSRS_QUEST_LEGENDS, 22));
    TRY(click_npc(BOULDER, 1, -1, "push the boulder aside"));
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(2373, 4692, 0), .type = osrs_world_def_of_cache_id(W->s, WATERPOOL), .click = WORLD_CLICK_LOC,
                         .op = WORLD_OP_USE, .shape_angle = 10 << 2, .inv_slot = (uint8_t)slot_of(obj("goldbowlbless_empty"))};
    TRY(act("the blessed bowl in the source"));
    CHECK("the sacred water collected", var_is(OSRS_QUEST_LEGENDS, 25) && slot_of(obj("goldbowlbless_pure")) >= 0);
    ag()->p.base[OSRS_SKILL_HERBLORE] = ag()->p.current[OSRS_SKILL_HERBLORE] = 99;
    ag()->p.base[OSRS_SKILL_WOODCUTTING] = ag()->p.current[OSRS_SKILL_WOODCUTTING] = 99;
    give("rune_axe", 1);
    const uint32_t spot = osrs_world_pack_tile(2778, 2916, 0);
    WorldLoc soil = find_loc(SOIL, spot);
    for (int k = 0; k < 3 && slot_of(obj("yommiseeds_germ")) >= 0 && !world_loc_find(W, spot, osrs_world_def_of_cache_id(W->s, SAPLING), soil.shape_angle).def; k++)
        TRY(use_on_loc("yommiseeds_germ", SOIL, spot, 1, "a germinated seed in the fertile soil"));
    static const struct { uint32_t loc; const char* item; const char* what; } tree[4] = {{SAPLING, "goldbowlbless_pure", "water the sapling"},
        {TREE_ADULT, "rune_axe", "fell the yommi tree"}, {TREE_FELLED, "rune_axe", "trim the yommi tree"}, {TREE_TRIMMED, "rune_axe", "carve the totem"}};
    for (int k = 0; k < 4; k++) {
        IN[A] = (WorldInput){.tile = spot, .type = osrs_world_def_of_cache_id(W->s, tree[k].loc), .click = WORLD_CLICK_LOC, .op = WORLD_OP_USE,
                             .shape_angle = soil.shape_angle, .inv_slot = (uint8_t)slot_of(obj(tree[k].item))};
        TRY(act(tree[k].what));
    }
    IN[A] = (WorldInput){.tile = spot, .type = osrs_world_def_of_cache_id(W->s, TREE_TOTEM), .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = soil.shape_angle};
    TRY(act("lift the totem pole"));
    CHECK("the yommi totem pole lifted", var_is(OSRS_QUEST_LEGENDS, 30) && slot_of(obj("thtotempole")) >= 0);
    static const uint16_t finals[4] = {SAN_TOJALON, IRVIG_SENAY, RANALPH_DEVERE, NEZIKCHENED};
    TRY(use_on_loc("thtotempole", EVIL_TOTEM, osrs_world_pack_tile(2793, 2908, 0), 1, "the totem on the evil totem pole"));
    for (int k = 0; k < 4; k++) {
        CHECK("the next of the dead heroes, then the demon", owned_of(finals[k]) != WORLD_NONE32);
        TRY(kill_owned(finals[k], "a final foe beaten"));
    }
    CHECK("nezikchened beaten a last time", var_is(OSRS_QUEST_LEGENDS, 35));
    TRY(use_on_loc("thtotempole", EVIL_TOTEM, osrs_world_pack_tile(2793, 2908, 0), 1, "the evil totem pole replaced"));
    CHECK("the totem replaced, gujuo comes", var_is(OSRS_QUEST_LEGENDS, 40) && owned_of(GUJUO) != WORLD_NONE32);
    IN[A] = (WorldInput){.handle = owned_of(GUJUO), .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("gujuo's gift"));
    CHECK("the gilded totem", var_is(OSRS_QUEST_LEGENDS, 45) && slot_of(obj("thtotempolegift")) >= 0);
    if (slot_of(obj("thkaramjamapcomp")) < 0) give("thkaramjamapcomp", 1);
    TRY(talk(RADIMUS, "the gilded totem and the map to radimus"));
    CHECK("radimus's guild", var_is(OSRS_QUEST_LEGENDS, 50));
    TRY(talk(RADIMUS, "radimus's training"));
    TRY(choose("Yes, I'll train now."));
    static const char* const trainings[4] = {"* Attack *", "* Defence *", "* Strength *", "* Attack *"};
    for (int k = 0; k < 4; k++) TRY(choose(trainings[k]));
    CHECK("four trainings and legends' quest done", osrs_quest_status(ag()->quest, OSRS_QUEST_LEGENDS) == OSRS_QUEST_DONE);
    return 1;
}

/* A walk click closes the dialogue and the pending continue never fires. */
/* A new life in the agent's slot (archive relog on the same tile) inherits none of the previous life's owned spawns. */
static void relog_frees_owned(void) {
    uint32_t i = world_npc_spawn_owned(W, A, NPC_THRANTAX, osrs_world_pack_tile((uint32_t)ag()->p.x + 1, (uint32_t)ag()->p.y, ag()->plane));
    CHECK("owned spawn up", world_npc_active(W, i));
    WorldBank bank;
    wb_clear(&bank);
    WorldAccount acct = world_account_snapshot(W, A, &bank);
    world_account_login(W, A, &acct, &bank);
    int held = 0;
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++) held += W->owned_by[k] == A;
    CHECK("relog leaves no slot owned by the agent", held == 0 && !world_npc_active(W, i));
}

static void walk_closes(void) {
    if (!talk(NPC_COOK, "walk-away talk")) return;
    IN[A].modal_op = 1;
    step();
    CHECK("page open", dialog() != OSRS_QUEST_NODE_END);
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile((uint32_t)ag()->p.x, (uint32_t)ag()->p.y + 1, ag()->plane), .click = WORLD_CLICK_WALK};
    step();
    step();
    step();
    CHECK("walk closed the dialogue", dialog() == OSRS_QUEST_NODE_END && ag()->modal == WORLD_MODAL_NONE);
}

/* Tai Bwo Wannai Trio: Tinsay's hand-in is one script (lostcity tbwt_tinsay_give_bananarum into tbwt_tinsay_given_bananarum, two
   p_delays): one use of the sliced banana in rum on him takes him on to the seaweed sandwich, with no second talk. */
static int tbwt_tinsay_rum(void) {
    enum { TINSAY = 6237 };
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_TAIBWOWANNAITRIO].progress, 3);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_TB_TINSAY, 2);
    osrs_obj_inv_clear(&ag()->inv);
    give("tbwt_sliced_banana_in_karamja_rum", 1);
    TRY(use_on_npc("tbwt_sliced_banana_in_karamja_rum", TINSAY, "rum on tinsay"));
    CHECK("tinsay took the rum and asks for the sandwich in one script",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TB_TINSAY) == 4 && !w_inv_count(W, A, obj("tbwt_sliced_banana_in_karamja_rum")));
    return 1;
}

/** Tribal Totem's stairs: climbed unsearched they drop the agent into the cellar for a fifth of its hitpoints plus one, searched at
    Thieving 21 they take it up. */
static int totem_stairs(void) {
    const uint32_t stairs = osrs_world_pack_tile(2631, 3322, 0);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_TRIBALTOTEM].progress, 4);
    const WorldPlayer kept = ag()->p;
    int16_t hp = kept.current[OSRS_SKILL_HITPOINTS];
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 21);
    TRY(click_loc_at(2711, stairs, 1, -1, 1, "climb the trapped stairs"));
    CHECK("the trap drops the agent in the cellar", ag()->p.x == 2640 && ag()->p.y == 9719 && ag()->plane == 0);
    CHECK("the fall costs a fifth of the hitpoints plus one", ag()->p.current[OSRS_SKILL_HITPOINTS] == hp - (hp * 20 / 100 + 1));
    TRY(click_loc_at(2711, stairs, 2, -1, 1, "search the stairs"));
    TRY(click_loc_at(2711, stairs, 1, -1, 1, "climb the searched stairs"));
    CHECK("the searched stairs take the agent up", ag()->p.x == 2631 && ag()->p.y == 3321 && ag()->plane == 1);
    ag()->p.base[OSRS_SKILL_THIEVING] = kept.base[OSRS_SKILL_THIEVING], ag()->p.current[OSRS_SKILL_THIEVING] = kept.current[OSRS_SKILL_THIEVING];
    ag()->p.xp_tenths[OSRS_SKILL_THIEVING] = kept.xp_tenths[OSRS_SKILL_THIEVING], ag()->p.current[OSRS_SKILL_HITPOINTS] = hp;
    return 1;
}

/** Sheep Herder: a prod walks the herded sheep four tiles straight away from the agent, a prod in lostcity's gate zone takes it off the
    world and shows the agent its sheep in the pen, the poisoned feed there marks it fed. */
static int sheep_herder(void) {
    enum { RED = 6179, RED_PEN = 3990 };
    static const int dir[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const __typeof__(ag()->worn) worn = ag()->worn;
    const __typeof__(ag()->inv) inv = ag()->inv;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPHERDER].progress, 2);
    osrs_obj_inv_clear(&ag()->inv);
    give("plague_jacket", 1), give("plague_trousers", 1), give("cattleprod", 1), give("poisoned_feed", 1);
    TRY(equip("plague_jacket", 1) && equip("plague_trousers", 1) && equip("cattleprod", 1));
    uint32_t i = spawn_of(RED);
    WorldNpc* n = &W->npcs[i];
    const OsrsWorldNpcSpawn* sp = world_npc_spawn(W, i);
    int sx = (int)osrs_world_tile_x(sp->tile), sy = (int)osrs_world_tile_y(sp->tile);
    world_agent_place(W, A, (uint32_t)sx, (uint32_t)sy, 0);
    step();
    n->next_roll = W->tick + 1000;
    n->last_move = W->tick;
    n->dest_x = n->x, n->dest_y = n->y;
    int k = 4, cx = 0, cy = 0;
    for (int y = sy - 6; y <= sy + 6 && k == 4; y++)
        for (int x = sx - 6; x <= sx + 6 && k == 4; x++)
            for (k = 0; k < 4; k++) {
                int open = !world_occupied(W, (uint32_t)x, (uint32_t)y, 0) &&
                           world_step_mask(W, (uint32_t)(x - dir[k][0]), (uint32_t)(y - dir[k][1]), 0) & world_step_bit(dir[k][0], dir[k][1]);
                for (int t = 0; t < 4; t++)
                    open = open && world_step_mask(W, (uint32_t)(x + t * dir[k][0]), (uint32_t)(y + t * dir[k][1]), 0) & world_step_bit(dir[k][0], dir[k][1]);
                for (uint32_t j = 0; j < W->npc_count && open; j++)
                    open = j == i || abs(W->npcs[j].x - (x + 2 * dir[k][0])) > 5 || abs(W->npcs[j].y - (y + 2 * dir[k][1])) > 5;
                if (open) {
                    cx = x, cy = y;
                    break;
                }
            }
    if (k < 4) world_npc_move_to(W, n, (uint32_t)cx, (uint32_t)cy, 0), n->dest_x = (uint16_t)cx, n->dest_y = (uint16_t)cy;
    if (k == 4) return fail("no open line of four tiles in the sheep field, 5 clear of every other npc");
    int x0 = n->x, y0 = n->y;
    world_agent_place(W, A, (uint32_t)(x0 - dir[k][0]), (uint32_t)(y0 - dir[k][1]), 0);
    step();
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("prod the red sheep"));
    int reached = n->x == x0 + 4 * dir[k][0] && n->y == y0 + 4 * dir[k][1];
    for (int t = 0; t < 6 && !reached; t++) {
        step();
        reached = n->x == x0 + 4 * dir[k][0] && n->y == y0 + 4 * dir[k][1];
    }
    CHECK("a prod walks the sheep four tiles straight away (it wanders again after)", reached);
    world_npc_move_to(W, n, 2593, 3361, 0);
    n->dest_x = 2593, n->dest_y = 3361;
    world_agent_place(W, A, 2592, 3361, 0);
    step();
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("prod the red sheep in the gate"));
    CHECK("prodded in the gate the sheep leaves for the pen", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SHEEP_A) == 1 && !world_npc_targetable(n));
    TRY(use_on_npc("poisoned_feed", RED_PEN, "feed the red sheep in the pen"));
    CHECK("the penned sheep eats the poison", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SHEEP_A) == 2);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_SHEEP_A, 0);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPHERDER].progress, 0);
    ag()->worn = worn, ag()->inv = inv;
    return 1;
}

/** Observatory Quest's dome: a wrong sign is turned away, the seen one (Libra, on the second page of the professor's menu) completes the
    quest with its law runes and the sapphire. */
static int observatory_signs(void) {
    enum { PROF_DOME = 6404 };
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_OBSERVATORY].progress, 6);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_OB_STARSIGN, 3);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_OB_SCOPELOOKED, 1);
    const __typeof__(ag()->inv) inv = ag()->inv;
    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk(PROF_DOME, "the dome professor"));
    TRY(choose("Aquarius"));
    CHECK("a wrong sign leaves the quest open", var_is(OSRS_QUEST_OBSERVATORY, 6));
    TRY(talk(PROF_DOME, "the dome professor again"));
    TRY(choose("~ next ~"));
    TRY(choose("Libra"));
    CHECK("the seen sign completes the quest with its reward", osrs_quest_status(ag()->quest, OSRS_QUEST_OBSERVATORY) == OSRS_QUEST_DONE && w_inv_count(W, A, obj("lawrune")) == 3 &&
          w_inv_count(W, A, obj("uncut_sapphire")) == 1);
    ag()->inv = inv;
    return 1;
}

/** Observatory Quest's kitchen guard: Prod takes the sleeping guard off the world and the agent's own woken Goblin guard takes its tile. */
static int observatory_guard(void) {
    enum { SLEEPING = 5368, WOKEN = 5369 };
    uint32_t i = spawn_of(SLEEPING);
    TRY(click_npc(SLEEPING, 1, -1, "prod the sleeping guard"));
    for (int t = 0; t < 3; t++) step();
    CHECK("the sleeping guard is gone", !world_npc_targetable(&W->npcs[i]));
    CHECK("the woken guard is the agent's", owned_of(WOKEN) != WORLD_NONE32);
    TRY(kill_owned(WOKEN, "kill the woken guard"));
    return 1;
}

/** The Ectofuntus's quest side: the trapdoor down to the slime caverns; a ghost disciple pays the tokens owed to a ghostspeak amulet worn
    and only woos without one (the skill rows that owe them: test_world_skill_other test_ectofuntus). */
static int ectofuntus(void) {
    enum { TRAPDOOR = 16113, DISCIPLE = 2988 };
    const uint16_t token = obj("ectotoken");
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(TRAPDOOR, 1, 1, "open the trapdoor"));
    CHECK("the trapdoor lands atop the slime caverns", ag()->p.x == 3669 && ag()->p.y == 9888 && ag()->plane == 3);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_ECTO_OWED, 10);
    TRY(talk(DISCIPLE, "talk to a disciple without an amulet"));
    CHECK("no tokens without a ghostspeak amulet", !w_inv_count(W, A, token) && osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_ECTO_OWED) == 10);
    give("amulet_of_ghostspeak", 1);
    TRY(equip("amulet_of_ghostspeak", 1));
    TRY(talk(DISCIPLE, "claim the tokens"));
    CHECK("the disciple pays the 10 tokens owed", w_inv_count(W, A, token) == 10 && !osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_ECTO_OWED));
    return 1;
}

/** Ghosts Ahoy stage 1: Velorina woos without a ghostspeak amulet and starts the quest in one; Necrovarus refuses; Velorina sends the agent
    to the old crone, who wants nettle tea, gives her porcelain cup for a bowl of it, refuses it without milk and remembers with milk,
    then gives her son's model ship. */
static int ghosts_ahoy_stage1(void) {
    enum { Q = OSRS_QUEST_GHOSTSAHOY, VELORINA = 2985, NECROVARUS = 2986, CRONE = 2996 };
    const int need[2] = {OSRS_QUEST_PRIESTINPERIL, OSRS_QUEST_RESTLESSGHOST};
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int i = 0; i < 2; i++) osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[need[i]].progress, OSRS_QUEST_DEFS[need[i]].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 25);
    world_skill_set_level(&ag()->p, OSRS_SKILL_COOKING, 20);
    TRY(talk(VELORINA, "velorina without the amulet"));
    CHECK("no start without a ghostspeak amulet", var_is(Q, 0));
    give("amulet_of_ghostspeak", 1);
    TRY(equip("amulet_of_ghostspeak", 1));
    TRY(talk(VELORINA, "velorina"));
    TRY(choose("Why, what is the matter?"));
    TRY(choose("Yes, I do. It is a very sad story."));
    TRY(choose("Yes."));
    CHECK("started", var_is(Q, 1));
    TRY(talk(NECROVARUS, "necrovarus"));
    CHECK("necrovarus refuses", var_is(Q, 2));
    TRY(talk(VELORINA, "velorina after necrovarus"));
    TRY(choose("Do you know where this woman can be found?"));
    CHECK("sent to the crone", var_is(Q, 3));
    give("bowl_nettletea", 1);
    TRY(talk(CRONE, "the crone, tea in a bowl"));
    CHECK("the crone's porcelain cup", slot_of(obj("chinacup_empty")) >= 0 && var_is(Q, 3));
    TRY(use_held("bowl_nettletea", "chinacup_empty", "the tea into the cup"));
    TRY(talk(CRONE, "the crone, tea without milk"));
    CHECK("no milk, no memory", var_is(Q, 3) && slot_of(obj("chinacup_of_nettletea")) >= 0);
    give("bucket_milk", 1);
    TRY(use_held("bucket_milk", "chinacup_of_nettletea", "milk into the cup"));
    TRY(talk(CRONE, "the crone, milky tea"));
    TRY(choose("You are doing so much for me - is there anything I can do for you?"));
    CHECK("the crone remembers and gives the model ship", var_is(Q, 4) && slot_of(obj("ahoy_toy_boat")) >= 0 && slot_of(obj("chinacup_of_nettletea_milky")) < 0);
    return 1;
}

/** The wrecked ship's mast searched until each flag part's colour (1 red .. 6 purple) is read off its page. */
static int ahoy_read_mast(int colour[3]) {
    static const char* const names[6] = {"red", "yellow", "blue", "orange", "green", "purple"};
    static const char* const parts[3] = {"The top half of the flag", "The bottom half of the flag", "The skull emblem"};
    WorldLoc mast = find_loc(16640, osrs_world_pack_tile(3619, 3543, 2));
    place_for_loc(mast);
    step();
    for (int tries = 0; tries < 60 && !(colour[0] && colour[1] && colour[2]); tries++) {
        IN[A] = (WorldInput){.tile = mast.tile, .type = mast.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = mast.shape_angle};
        for (int t = 0; t < 8; t++) {
            step();
            uint16_t n = dialog();
            if (n == OSRS_QUEST_NODE_END || OSRS_QUEST_NODES[n].kind != OSRS_QN_PAGE_MESBOX) continue;
            const char* text = OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[n]];
            if (getenv("QUEST_TRACE")) printf("      mast: %s\n", text);
            char want[48];
            for (int p = 0; p < 3; p++)
                for (int c = 0; c < 6; c++)
                    if (snprintf(want, sizeof want, "%s is coloured %s.", parts[p], names[c]) > 0 && strstr(text, want)) colour[p] = c + 1;
        }
        TRY(settle("the mast page"));
    }
    return colour[0] && colour[1] && colour[2] ? 1 : fail("the mast never showed every part");
}

/** Search op on the wrecked ship's chest opened at tile (a loc change the static placements do not hold), from where the agent stands. */
static int ahoy_search_opened(uint32_t tile, uint8_t shape_angle, const char* what) {
    IN[A] = (WorldInput){.tile = tile, .type = osrs_world_def_of_cache_id(W->s, 16119), .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = shape_angle};
    return act(what);
}

/** Ghosts Ahoy stage 2: the model ship repaired and refused with the wrong colours, the mast read, the flag dyed to match and the chest key
    from the old man; the captain's chest unlocked and opened, the rocky island's chest, the hold's chest and its giant lobster, the three
    scraps made a map, the ghost captain to Dragontooth Island, the Book of Haricanto dug up, the captain back. */
static int ghosts_ahoy_stage2(void) {
    enum { Q = OSRS_QUEST_GHOSTSAHOY, OLDMAN = 2997, CAPTAIN = 3005, LOCKED = 16116, CLOSED = 16118, LOBSTER = 2994 };
    static const char* const dyes[7] = {"", "reddye", "yellowdye", "bluedye", "orangedye", "greendye", "purpledye"};
    static const char* const parts[3] = {"Top half", "Bottom half", "Skull emblem"};
    give("silk", 1), give("needle", 1), give("thread", 1), give("knife", 1);
    TRY(held_op("ahoy_toy_boat", 1, "repair the model ship"));
    CHECK("the flag replaced, the silk and thread spent", slot_of(obj("ahoy_toy_boat_repaired")) >= 0 && slot_of(obj("silk")) < 0 && slot_of(obj("thread")) < 0);
    TRY(talk(OLDMAN, "the old man, a white flag"));
    TRY(choose("Is this your toy boat?"));
    CHECK("a white flag is not his", slot_of(obj("ahoy_chest_key")) < 0);
    int colour[3] = {0, 0, 0};
    TRY(ahoy_read_mast(colour));
    for (int p = 0; p < 3; p++) {
        give(dyes[colour[p]], 1);
        TRY(use_held(dyes[colour[p]], "ahoy_toy_boat_repaired", "dye the flag"));
        TRY(choose(parts[p]));
    }
    TRY(talk(OLDMAN, "the old man, the flag dyed"));
    TRY(choose("Is this your toy boat?"));
    CHECK("the chest key for his boat", slot_of(obj("ahoy_chest_key")) >= 0 && slot_of(obj("ahoy_toy_boat_repaired")) < 0);
    TRY(click_loc_at(LOCKED, osrs_world_pack_tile(3619, 3545, 1), 1, -1, 1, "the captain's chest, locked"));
    CHECK("locked without the key used", slot_of(obj("ahoy_map_scrap_1")) < 0);
    TRY(use_on_loc("ahoy_chest_key", LOCKED, osrs_world_pack_tile(3619, 3545, 1), 1, "unlock the captain's chest"));
    TRY(click_loc_at(LOCKED, osrs_world_pack_tile(3619, 3545, 1), 1, -1, 1, "open the captain's chest"));
    CHECK("the first map scrap", slot_of(obj("ahoy_map_scrap_1")) >= 0 && slot_of(obj("ahoy_chest_key")) < 0);
    TRY(click_loc_at(CLOSED, osrs_world_pack_tile(3606, 3564, 0), 1, -1, 1, "open the rocky island's chest"));
    TRY(ahoy_search_opened(osrs_world_pack_tile(3606, 3564, 0), find_loc(CLOSED, osrs_world_pack_tile(3606, 3564, 0)).shape_angle, "search the rocky island's chest"));
    CHECK("a map scrap on the rocky island", slot_of(obj("ahoy_map_scrap_3")) >= 0);
    const uint8_t hold = find_loc(CLOSED, osrs_world_pack_tile(3618, 3542, 0)).shape_angle;
    TRY(click_loc_at(CLOSED, osrs_world_pack_tile(3618, 3542, 0), 1, -1, 1, "open the hold's chest"));
    TRY(ahoy_search_opened(osrs_world_pack_tile(3618, 3542, 0), hold, "search the hold's chest"));
    CHECK("a giant lobster for the agent", owned_of(LOBSTER) != WORLD_NONE32 && slot_of(obj("ahoy_map_scrap_2")) < 0);
    TRY(kill_owned(LOBSTER, "kill the giant lobster"));
    TRY(ahoy_search_opened(osrs_world_pack_tile(3618, 3542, 0), hold, "search the hold's chest again"));
    CHECK("the last map scrap", slot_of(obj("ahoy_map_scrap_2")) >= 0);
    TRY(use_held("ahoy_map_scrap_1", "ahoy_map_scrap_2", "piece the map together"));
    CHECK("the treasure map", slot_of(obj("ahoy_map_complete")) >= 0 && slot_of(obj("ahoy_map_scrap_3")) < 0);
    give("ectotoken", 25);
    TRY(talk(CAPTAIN, "the ghost captain"));
    TRY(choose("Okay, here's 25 ectotokens. Let's go."));
    CHECK("sailed to Dragontooth Island", at_tile(3792, 3559, 0) && !w_inv_count(W, A, obj("ectotoken")));
    give("spade", 1);
    world_agent_place(W, A, 3803, 3531, 0);
    step();
    TRY(held_op("spade", 1, "dig off the spot"));
    CHECK("nothing off the spot", slot_of(obj("ahoy_book_of_haricanto")) < 0);
    world_agent_place(W, A, 3803, 3530, 0);
    step();
    TRY(held_op("spade", 1, "dig on the spot"));
    for (int t = 0; t < 6; t++) step();
    CHECK("the Book of Haricanto", slot_of(obj("ahoy_book_of_haricanto")) >= 0 && var_is(Q, 4));
    uint32_t back = WORLD_NONE32;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->s->npc_spawns[i].npc == CAPTAIN && osrs_world_tile_x(W->s->npc_spawns[i].tile) > 3770) back = i;
    goto_npc(back);
    IN[A] = (WorldInput){.handle = back, .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("the island's ghost captain"));
    TRY(choose("Can you take me back to Phasmatys, now?"));
    CHECK("back in Port Phasmatys", at_tile(3702, 3487, 0));
    return 1;
}

/** Whether the open menu offers option text. */
static int menu_offers(const char* text) {
    if (!at_menu()) return 0;
    const OsrsQuestNode* m = &OSRS_QUEST_NODES[dialog()];
    for (int k = 0; k < m->a; k++)
        if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], text)) return 1;
    return 0;
}

/** Ghosts Ahoy stages 3 and 4: Ak-Haranu's errand, Runedraw with Robin until he owes 100 and signs the oak longbow, the translation manual;
    the innkeeper's bedsheet dipped in slime and worn, Gravingas's petition signed by ghost villagers (bribes paid), burned by Necrovarus
    for his bone key, the tomb unlocked and the robes taken; the crone's ritual on the worn amulet, Necrovarus's joke (the charge kept)
    and his command (spent), Velorina's Ectophial and the quest done; the barrier free after it. */
static int ghosts_ahoy_stage3(void) {
    enum { Q = OSRS_QUEST_GHOSTSAHOY, AKHARANU = 2989, ROBIN = 2995, INNKEEPER = 3001, GRAVINGAS = 2987, VILLAGER = 2998, NECROVARUS = 2986,
           CRONE = 2996, VELORINA = 2985, TEMPLE_DOOR = 5244, COFFIN = 16644 };
    TRY(talk(AKHARANU, "ak-haranu"));
    TRY(choose("Okay, wait here - I'll get you your bow."));
    give("oak_longbow", 1), give("coins", 25 * 300);
    TRY(talk(ROBIN, "robin, a bow to sign"));
    int games = 0;
    for (; games < 300 && slot_of(obj("oak_longbow_signed")) < 0; games++) {
        if (!menu_offers("Yes, I'll give you a game.")) TRY(talk(ROBIN, "robin, another game"));
        TRY(choose("Yes, I'll give you a game."));
        for (int d = 0; menu_offers("Draw"); d++) TRY(choose(d < 2 ? "Draw" : "Hold"));
    }
    CHECK("robin signs the longbow once he owes 100", slot_of(obj("oak_longbow_signed")) >= 0 && slot_of(obj("oak_longbow")) < 0);
    if (getenv("QUEST_TRACE")) printf("      runedraw: %d games\n", games);
    TRY(talk(AKHARANU, "ak-haranu, the signed bow"));
    CHECK("the translation manual for the signed bow", slot_of(obj("ahoy_translation_manual")) >= 0 && slot_of(obj("oak_longbow_signed")) < 0);
    TRY(talk(INNKEEPER, "the ghost innkeeper"));
    TRY(choose("Do you have any jobs I can do?"));
    TRY(choose("Yes, I'd be delighted."));
    give("bucket_ectoplasm", 1);
    TRY(use_held("bucket_ectoplasm", "ahoy_bedsheet", "dip the bedsheet in slime"));
    CHECK("a slimy bedsheet", slot_of(obj("ahoy_bedsheetgreen")) >= 0 && slot_of(obj("bucket_empty")) >= 0);
    TRY(talk(GRAVINGAS, "gravingas"));
    TRY(choose("After hearing Velorina's story I will be happy to help out."));
    CHECK("the petition form", slot_of(obj("ahoy_petition")) >= 0);
    TRY(talk(VILLAGER, "a villager, no sheet"));
    TRY(equip("ahoy_bedsheetgreen", 1));
    give("ectotoken", 60);
    for (int k = 0; k < 80; k++) {
        TRY(talk(VILLAGER, "a villager, the sheet worn"));
        if (menu_offers("Okay, if you insist.")) TRY(choose("Okay, if you insist."));
    }
    TRY(equip("ahoy_bedsheetgreen", 0));
    TRY(talk(NECROVARUS, "the petition to necrovarus"));
    CHECK("the petition burned", slot_of(obj("ashes")) >= 0 && slot_of(obj("ahoy_petition")) < 0);
    TRY(take("ahoy_bone_key", "the bone key necrovarus dropped"));
    TRY(click_loc_at(TEMPLE_DOOR, osrs_world_pack_tile(3656, 3514, 1), 1, -1, 1, "the tomb door, locked"));
    TRY(use_on_loc("ahoy_bone_key", TEMPLE_DOOR, osrs_world_pack_tile(3656, 3514, 1), 1, "unlock the tomb"));
    CHECK("the key spent on the door", slot_of(obj("ahoy_bone_key")) < 0);
    TRY(click_loc_at(TEMPLE_DOOR, osrs_world_pack_tile(3656, 3514, 1), 1, -1, 0, "through the tomb door"));
    WorldLoc coffin = find_loc(COFFIN, osrs_world_pack_tile(3659, 3513, 1));
    TRY(click_loc_at(COFFIN, coffin.tile, 1, -1, 1, "open the coffin"));
    IN[A] = (WorldInput){.tile = coffin.tile, .type = osrs_world_def_of_cache_id(W->s, 16645), .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = coffin.shape_angle};
    TRY(act("search the coffin"));
    CHECK("the robes of necrovarus", slot_of(obj("ahoy_robes_of_necrovarus")) >= 0);
    TRY(talk(CRONE, "the crone, everything"));
    CHECK("the crone enchants the worn amulet", var_is(Q, 6) && ag()->worn.obj[osrs_obj_equip(obj("amulet_of_ghostspeak"))->wearpos[0]] == obj("amulet_of_ghostspeak_enchanted") &&
          slot_of(obj("ahoy_book_of_haricanto")) < 0 && slot_of(obj("ahoy_robes_of_necrovarus")) < 0 && slot_of(obj("ahoy_translation_manual")) < 0);
    if (at_menu()) TRY(choose("I'll go and search for those items you wanted."));
    TRY(talk(NECROVARUS, "necrovarus, the joke"));
    TRY(choose("Tell me a joke."));
    CHECK("a joke spends nothing", var_is(Q, 6) && ag()->worn.obj[osrs_obj_equip(obj("amulet_of_ghostspeak"))->wearpos[0]] == obj("amulet_of_ghostspeak_enchanted"));
    TRY(talk(NECROVARUS, "necrovarus commanded"));
    TRY(choose("Let any ghost who so wishes pass on into the next world."));
    CHECK("necrovarus commanded, the charge spent", var_is(Q, 7) && ag()->worn.obj[osrs_obj_equip(obj("amulet_of_ghostspeak"))->wearpos[0]] == obj("amulet_of_ghostspeak"));
    uint32_t qp = ag()->quest->v[OSRS_QUEST_VARP_QP];
    TRY(talk(VELORINA, "velorina, the reward"));
    CHECK("ghosts ahoy done, the ectophial", osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE && slot_of(obj("ectophial")) >= 0 && ag()->quest->v[OSRS_QUEST_VARP_QP] == qp + 2);
    return 1;
}

/** The Revenant Caves fee: 100,000 coins come out of the bank when not carried and the cavern lands in the caves; a player kill there
    owes the fee again and drops the 100,000 for the killer. */
static int revenant_fee(void) {
    enum { CAVERN = 31555 };
    const uint16_t coins = obj("coins");
    const uint32_t b = (A + 1) % W->agent_count;
    const __typeof__(ag()->inv) inv = ag()->inv;
    const __typeof__(ag()->worn) worn = ag()->worn;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    WorldBank* bank = &W->banks[A];
    wb_put(bank, coins, 100000);
    uint32_t banked = wb_count(bank, coins);
    TRY(op_loc(CAVERN, 1, 1, "enter the level 17 cavern"));
    CHECK("the fee came out of the bank and the cavern lands in the caves",
          wb_count(bank, coins) == banked - 100000 && world_in_revenant_caves((uint32_t)ag()->p.x, (uint32_t)ag()->p.y) &&
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_RC_PAID) == 1);
    uint32_t tile = osrs_world_pack_tile((uint32_t)ag()->p.x, (uint32_t)ag()->p.y, ag()->plane);
    ag()->c.last_pvp_hit = W->tick;
    world_pvp_damage_add(W, A, b, 50);
    world_death_begin(W, A);
    for (int t = 0; t < 20 && ag()->c.life != WORLD_LIFE_ALIVE; t++) step();
    int pile = 0;
    for (int i = 0; i < W->obj_used; i++) pile |= W->objs[i].obj == coins && W->objs[i].tile == tile && W->objs[i].owner == b && W->objs[i].count == 100000;
    CHECK("a player kill drops the 100,000 for the killer", pile);
    const WorldGrave* g = &W->combat.graves[A];
    int graved = 0;
    for (int i = 0; i < g->n; i++) graved |= g->obj[i] == coins && g->count[i] >= 100000;
    CHECK("the 100,000 is not in the agent's own grave", !graved);
    CHECK("the fee is owed again", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_RC_PAID) == 0);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_RC_PAID, 1);
    world_agent_place(W, A, 3222, 3218, 0);
    world_death_begin(W, A);
    for (int t = 0; t < 20 && ag()->c.life != WORLD_LIFE_ALIVE; t++) step();
    CHECK("a death outside the caves and the Wilderness leaves the fee paid", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_RC_PAID) == 1);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_RC_PAID, 0);
    ag()->inv = inv, ag()->worn = worn;
    W->combat.graves[A].n = 0;
    return 1;
}

/** Creature of Fenkenstrain: signpost start, pickled brain from Roavar, job interview (rejection and hire), upstairs bookcases and star
    amulet, clock letter, memorial push (locked then unlocked), cavern chest and gate, mausoleum graves and Ed Lestwit's grave (spade dig),
    body parts and needle+thread delivery (ritual table corpse multiloc), gardener ghost shed key, shed cupboard and canes, extended brush
    and fireplace mould, balcony door and lightning conductor repair, tower key and door, Fenkenstrain's Monster, pickpocket Dr Fenkenstrain
    for Ring of Charos and completion, post-quest multinpc swap, ring reclaim in the tower, and post-quest Experiment cave access. */
static int creature_of_fenkenstrain(void) {
    enum { Q = OSRS_QUEST_CREATUREOFFENKENSTRAIN, FENK = 2014, FENK_TOWER = 2015, MONSTER = 2016, ROLOGARTH = 2017, GARDENER = 2013,
           SIGNPOST = 5164, BOOKCASE = 5166, CLOCK = 5161, MEMORIAL = 5167, CAVERN_DOOR = 5170, CAVERN_CHEST = 5163,
           GRAVE = 5168, GRAVE_POOR = 5169, SHED_DOOR = 5174, CUPBOARD = 5156, CUPBOARD_OPEN = 5157, CANEPILE = 5158,
           FIREPLACE = 5165, BALCONY_DOOR = 5183, CONDUCTOR = 5176, TOWER_DOOR = 5172, TABLE_MULTI = 5182 };
    const int need[2] = {OSRS_QUEST_PRIESTINPERIL, OSRS_QUEST_RESTLESSGHOST};
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int i = 0; i < 2; i++) osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[need[i]].progress, OSRS_QUEST_DEFS[need[i]].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 20);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 25);
    TRY(click_loc_at(SIGNPOST, osrs_world_pack_tile(3488, 3485, 0), 1, -1, 1, "read canifis signpost"));
    TRY(choose("Yes."));
    CHECK("signpost starts quest", var_is(Q, 1));
    TRY(click_npc(FENK, 3, -1, "pickpocket fenkenstrain early"));
    CHECK("early pickpocket refused", slot_of(obj("ring_of_charos")) < 0);
    give("coins", 50);
    place_near(3492, 3474, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3492, 3474, 0), .type = obj("fenk_brain"), .click = WORLD_CLICK_OBJ, .op = 3};
    TRY(act("take pickled brain from tavern"));
    TRY(choose("I'll buy one."));
    CHECK("pickled brain bought for 50 coins", slot_of(obj("fenk_brain")) >= 0 && !w_inv_count(W, A, obj("coins")));
    TRY(talk(FENK, "fenkenstrain interview wrong answer"));
    TRY(choose("Yes."));
    TRY(choose("Stunning"));
    CHECK("wrong answer rejected", var_is(Q, 1));
    TRY(talk(FENK, "fenkenstrain interview hire"));
    TRY(choose("Yes."));
    TRY(choose("Braindead"));
    TRY(choose("Grave-digging"));
    CHECK("hired by fenkenstrain", var_is(Q, 2));
    TRY(click_loc_at(BOOKCASE, osrs_world_pack_tile(3542, 3558, 1), 1, -1, 1, "west bookcase"));
    TRY(choose("The Joy of Gravedigging"));
    CHECK("marble amulet", slot_of(obj("fenk_marble_amulet")) >= 0);
    TRY(click_loc_at(BOOKCASE, osrs_world_pack_tile(3555, 3558, 1), 1, -1, 1, "east bookcase"));
    TRY(choose("Handy Maggot Avoidance Techniques"));
    CHECK("obsidian amulet", slot_of(obj("fenk_obsidian_amulet")) >= 0);
    TRY(use_held("fenk_marble_amulet", "fenk_obsidian_amulet", "combine amulets"));
    CHECK("star amulet", slot_of(obj("fenk_star_amulet")) >= 0);
    TRY(click_loc_at(CLOCK, osrs_world_pack_tile(3540, 3545, 1), 1, -1, 1, "wind clock"));
    CHECK("rologarth letter", slot_of(obj("fenk_letter")) >= 0);
    TRY(held_op("fenk_letter", 1, "read letter"));
    TRY(click_loc_at(MEMORIAL, osrs_world_pack_tile(3578, 3527, 0), 1, -1, 1, "push memorial locked"));
    CHECK("memorial stays locked without star amulet", ag()->p.y < 9000);
    TRY(use_on_loc("fenk_star_amulet", MEMORIAL, osrs_world_pack_tile(3578, 3527, 0), 1, "fit star amulet"));
    CHECK("star amulet spent on memorial", slot_of(obj("fenk_star_amulet")) < 0);
    TRY(click_loc_at(MEMORIAL, osrs_world_pack_tile(3578, 3527, 0), 1, -1, 0, "push memorial unlocked"));
    CHECK("descended to experiment cave", at_tile(3577, 9927, 0));
    world_agent_place(W, A, 3511, 9957, 0);
    step();
    TRY(click_loc_at(CAVERN_DOOR, osrs_world_pack_tile(3510, 9957, 0), 1, -1, 0, "cavern door locked"));
    CHECK("cavern door locked without key", ag()->p.x == 3511);
    TRY(click_loc_at(CAVERN_CHEST, osrs_world_pack_tile(3500, 9967, 0), 1, -1, 1, "cavern chest key"));
    CHECK("cavern key from chest", slot_of(obj("fenk_mausoleum_key")) >= 0);
    world_agent_place(W, A, 3511, 9957, 0);
    step();
    TRY(click_loc_at(CAVERN_DOOR, osrs_world_pack_tile(3510, 9957, 0), 1, -1, 0, "unlock cavern door"));
    CHECK("passed cavern door", ag()->p.x == 3510 && slot_of(obj("fenk_mausoleum_key")) < 0);
    TRY(click_loc_at(17387, osrs_world_pack_tile(3504, 9970, 0), 1, -1, 0, "climb mausoleum ladder"));
    CHECK("climbed to mausoleum island", at_tile(3504, 3569, 0));
    give("spade", 1);
    TRY(click_loc_at(GRAVE, osrs_world_pack_tile(3502, 3576, 0), 2, -1, 1, "dig torso"));
    TRY(click_loc_at(GRAVE, osrs_world_pack_tile(3504, 3577, 0), 2, -1, 1, "dig arms"));
    TRY(click_loc_at(GRAVE, osrs_world_pack_tile(3506, 3576, 0), 2, -1, 1, "dig legs"));
    CHECK("mausoleum body parts", slot_of(obj("fenk_torso")) >= 0 && slot_of(obj("fenk_arms")) >= 0 && slot_of(obj("fenk_legs")) >= 0);
    world_agent_place(W, A, 3608, 3490, 0);
    step();
    TRY(held_op("spade", 1, "dig ed lestwit grave with spade"));
    CHECK("decapitated head from spade dig", slot_of(obj("fenk_head_empty")) >= 0);
    TRY(click_npc(FENK, 0, slot_of(obj("fenk_head_empty")), "empty head refused"));
    CHECK("empty head not taken", slot_of(obj("fenk_head_empty")) >= 0);
    TRY(use_held("fenk_brain", "fenk_head_empty", "stuff brain into head"));
    CHECK("full head", slot_of(obj("fenk_head_full")) >= 0 && slot_of(obj("fenk_brain")) < 0);
    TRY(talk(FENK, "hand over body parts"));
    TRY(choose("I have some body parts for you."));
    CHECK("all body parts delivered", var_is(Q, 3) && slot_of(obj("fenk_torso")) < 0 && slot_of(obj("fenk_arms")) < 0 &&
          slot_of(obj("fenk_legs")) < 0 && slot_of(obj("fenk_head_full")) < 0);
    give("needle", 1), give("thread", 5);
    TRY(talk(FENK, "deliver needle and thread"));
    CHECK("body sewn, corpse on table", var_is(Q, 4) && slot_of(obj("needle")) < 0 && !w_inv_count(W, A, obj("thread")) &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, TABLE_MULTI) == 5181);
    TRY(talk(GARDENER, "gardener without ghostspeak"));
    CHECK("gardener silent without amulet", slot_of(obj("fenk_shed_key")) < 0);
    give("amulet_of_ghostspeak", 1);
    TRY(equip("amulet_of_ghostspeak", 1));
    TRY(talk(GARDENER, "gardener shed key"));
    TRY(choose("Do you know where the key to the shed is?"));
    CHECK("shed key", slot_of(obj("fenk_shed_key")) >= 0);
    world_agent_place(W, A, 3548, 3565, 0);
    step();
    TRY(click_loc_at(SHED_DOOR, osrs_world_pack_tile(3548, 3565, 0), 1, -1, 0, "unlock shed door"));
    CHECK("entered shed", ag()->p.x == 3547 && slot_of(obj("fenk_shed_key")) < 0);
    WorldLoc cup = find_loc(CUPBOARD, osrs_world_pack_tile(3546, 3563, 0));
    TRY(click_loc_at(CUPBOARD, cup.tile, 1, -1, 1, "open broom cupboard"));
    IN[A] = (WorldInput){.tile = cup.tile, .type = osrs_world_def_of_cache_id(W->s, CUPBOARD_OPEN), .click = WORLD_CLICK_LOC, .op = 2, .shape_angle = cup.shape_angle};
    TRY(act("search opened cupboard"));
    CHECK("garden brush", slot_of(obj("fenk_brush0")) >= 0);
    for (int k = 0; k < 3; k++) TRY(click_loc_at(CANEPILE, osrs_world_pack_tile(3551, 3564, 0), 1, -1, 1, "take cane"));
    give("bronzecraftwire", 3);
    TRY(use_held("fenk_cane", "fenk_brush0", "extend brush 1"));
    TRY(use_held("fenk_cane", "fenk_brush1", "extend brush 2"));
    TRY(use_held("fenk_cane", "fenk_brush2", "extend brush 3"));
    CHECK("extended brush 3", slot_of(obj("fenk_brush3")) >= 0);
    TRY(use_on_loc("fenk_brush3", FIREPLACE, osrs_world_pack_tile(3544, 3555, 1), 1, "sweep west fireplace"));
    CHECK("conductor mould", slot_of(obj("fenk_lightning_mould")) >= 0);
    world_agent_place(W, A, 3549, 3543, 1);
    step();
    TRY(click_loc_at(BALCONY_DOOR, osrs_world_pack_tile(3549, 3543, 1), 1, -1, 0, "balcony door"));
    CHECK("passed balcony door", ag()->p.y == 3542);
    give("fenk_conductor", 1);
    TRY(click_loc_at(CONDUCTOR, osrs_world_pack_tile(3548, 3536, 2), 1, -1, 1, "repair lightning conductor"));
    CHECK("conductor repaired, table clear", var_is(Q, 5) && slot_of(obj("fenk_conductor")) < 0 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, TABLE_MULTI) == 5180);
    TRY(talk(FENK, "fenkenstrain tower key"));
    CHECK("tower key", var_is(Q, 6) && slot_of(obj("fenk_tower_key")) >= 0);
    world_agent_place(W, A, 3548, 3551, 1);
    step();
    TRY(click_loc_at(TOWER_DOOR, osrs_world_pack_tile(3548, 3551, 1), 1, -1, 0, "unlock tower door"));
    CHECK("passed tower door", ag()->p.y == 3552 && slot_of(obj("fenk_tower_key")) < 0);
    TRY(talk(MONSTER, "fenkenstrain's monster"));
    CHECK("monster convinced", var_is(Q, 7));
    TRY(talk(MONSTER, "monster explains ring of charos"));
    uint32_t qp = ag()->quest->v[OSRS_QUEST_VARP_QP];
    uint32_t xp = ag()->p.xp_tenths[OSRS_SKILL_THIEVING];
    TRY(click_npc(FENK, 3, -1, "pickpocket dr fenkenstrain"));
    CHECK("creature of fenkenstrain done", osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE &&
          ag()->quest->v[OSRS_QUEST_VARP_QP] == qp + 2 && ag()->p.xp_tenths[OSRS_SKILL_THIEVING] == xp + 10000 &&
          slot_of(obj("ring_of_charos")) >= 0);
    CHECK("post-quest multinpc swap", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, FENK) == OSRS_QUEST_NONE &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, FENK_TOWER) == 1269 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, ROLOGARTH) == 1271);
    TRY(talk(ROLOGARTH, "post-quest lord rologarth"));
    w_inv_del(W, A, obj("ring_of_charos"), 1);
    TRY(click_npc(FENK_TOWER, 3, -1, "reclaim ring of charos in tower"));
    CHECK("reclaimed ring of charos", slot_of(obj("ring_of_charos")) >= 0);
    TRY(click_loc_at(MEMORIAL, osrs_world_pack_tile(3578, 3527, 0), 1, -1, 1, "post-quest experiment cave entry"));
    CHECK("experiment cave stays open post-quest", at_tile(3577, 9927, 0));
    return 1;
}

static int animal_magnetism(void) {
    enum { Q = OSRS_QUEST_ANIMALMAGNETISM, AVA = 4408, WITCH = 4410, ALICE = 504, MALCOLM = 4415, CRONE = 2996, TREE = 4418, TURAEL = 13618 };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_ERNESTTHECHICKEN].progress, OSRS_QUEST_DEFS[OSRS_QUEST_ERNESTTHECHICKEN].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 18);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 19);
    world_skill_set_level(&ag()->p, OSRS_SKILL_WOODCUTTING, 35);
    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 29);
    TRY(talk(AVA, "ava below 30 ranged"));
    CHECK("ava refuses under 30 ranged", var_is(Q, 0));
    TRY(click_npc(AVA, 3, -1, "ava trade pre-quest"));
    TRY(click_npc(AVA, 4, -1, "ava devices pre-quest"));
    CHECK("pre-quest ava trade/devices stay at 0", var_is(Q, 0));

    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 30);
    TRY(talk(AVA, "start animal magnetism"));
    TRY(choose("Yes."));
    CHECK("animal magnetism started", var_is(Q, 10));

    TRY(talk(MALCOLM, "malcolm without ghostspeak"));
    CHECK("malcolm woos without ghostspeak", var_is(Q, 10));
    give("amulet_of_ghostspeak", 1);
    TRY(equip("amulet_of_ghostspeak", 1));
    TRY(talk(MALCOLM, "malcolm first"));
    CHECK("malcolm 20", var_is(Q, 20));
    TRY(talk(ALICE, "alice 20"));
    TRY(choose("I'm here about a quest."));
    CHECK("alice 30", var_is(Q, 30));
    TRY(talk(MALCOLM, "malcolm 30"));
    CHECK("malcolm 40", var_is(Q, 40));
    TRY(talk(ALICE, "alice 40"));
    TRY(choose("I'm here about a quest."));
    CHECK("alice 50", var_is(Q, 50));
    TRY(talk(MALCOLM, "malcolm 50"));
    CHECK("malcolm 60", var_is(Q, 60));
    TRY(talk(ALICE, "alice 60"));
    TRY(choose("I'm here about a quest."));
    CHECK("alice 70", var_is(Q, 70));

    TRY(talk(CRONE, "old crone post-ga menu"));
    TRY(choose("I'm here about the farmers east of here."));
    CHECK("crone took hair", var_is(Q, 73));
    TRY(talk(CRONE, "old crone amulet"));
    TRY(choose("I'm here about the farmers east of here."));
    CHECK("crone-made amulet given", var_is(Q, 76) && slot_of(obj("amulet_of_humanspeak")) >= 0);
    TRY(held_op("amulet_of_humanspeak", 2, "refuse wearing crone-made amulet"));
    CHECK("crone-made amulet not worn", ag()->worn.obj[OSRS_WEARPOS_FRONT] == obj("amulet_of_ghostspeak") && slot_of(obj("amulet_of_humanspeak")) >= 0);

    TRY(talk(MALCOLM, "give amulet to malcolm"));
    TRY(choose("Okay, you need it more than I do, I suppose."));
    CHECK("malcolm wears amulet", var_is(Q, 80) && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, MALCOLM) == 4412 && slot_of(obj("amulet_of_humanspeak")) < 0);
    TRY(talk(MALCOLM, "malcolm cutscene"));
    CHECK("malcolm catches chickens", var_is(Q, 100));

    give("ectotoken", 20);
    TRY(talk(MALCOLM, "buy two undead chickens"));
    TRY(choose("Could I buy those chickens now, then?"));
    TRY(choose("Could I buy 2 chickens?"));
    CHECK("two undead chickens bought", w_inv_count(W, A, obj("anma_chicken_sack_full")) == 2 && !w_inv_count(W, A, obj("ectotoken")));

    TRY(equip("anma_chicken_sack_full", 1));
    TRY(talk(AVA, "ava while wielding chicken"));
    TRY(choose("You can take it; it smells anyway."));
    CHECK("wielded chicken refused", var_is(Q, 100) && ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == obj("anma_chicken_sack_full"));
    TRY(equip("anma_chicken_sack_full", 0));
    TRY(talk(AVA, "give two undead chickens"));
    CHECK("ava took chickens", var_is(Q, 120) && !w_inv_count(W, A, obj("anma_chicken_sack_full")));

    TRY(talk(WITCH, "witch first"));
    CHECK("witch asks for 5 iron bars", var_is(Q, 130));
    give("iron_bar", 4);
    TRY(talk(WITCH, "witch 4 bars"));
    CHECK("witch refuses 4 bars", var_is(Q, 130));
    give("iron_bar", 1);
    TRY(talk(WITCH, "witch 5 bars"));
    CHECK("witch gives selected iron", var_is(Q, 140) && slot_of(obj("anma_iron_bar")) >= 0 && !w_inv_count(W, A, obj("iron_bar")));

    give("hammer", 1);
    TRY(use_held("hammer", "anma_iron_bar", "hammer outside mine"));
    CHECK("no magnet outside mine", slot_of(obj("anma_magnet")) < 0 && slot_of(obj("anma_iron_bar")) >= 0);
    world_agent_place(W, A, 2977, 3239, 0);
    step();
    TRY(use_held("hammer", "anma_iron_bar", "hammer facing east"));
    CHECK("no magnet facing east", slot_of(obj("anma_magnet")) < 0 && slot_of(obj("anma_iron_bar")) >= 0);
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(2977, 3240, 0), .click = WORLD_CLICK_WALK};
    TRY(act("step north in rimmington mine"));
    TRY(use_held("hammer", "anma_iron_bar", "hammer facing north"));
    CHECK("bar magnet made facing north", slot_of(obj("anma_magnet")) >= 0 && slot_of(obj("anma_iron_bar")) < 0);

    uint32_t craft0 = ag()->p.xp_tenths[OSRS_SKILL_CRAFTING];
    TRY(talk(AVA, "give magnet to ava"));
    CHECK("magnet accepted +50 crafting xp and trees choppable",
        var_is(Q, 150) && ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] - craft0 == 500 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, TREE) == 4417);

    TRY(click_npc(TREE, 1, -1, "chop undead tree without axe"));
    CHECK("no axe stays 150", var_is(Q, 150));
    give("mithril_axe", 1);
    TRY(click_npc(TREE, 1, -1, "chop undead tree with mithril axe"));
    CHECK("mithril axe bounces", var_is(Q, 160));
    TRY(talk(AVA, "ava advises turael"));
    TRY(talk(TURAEL, "turael first"));
    TRY(choose("I'm here about a quest."));
    CHECK("turael 170", var_is(Q, 170));
    give("blessedstar", 1);
    TRY(talk(TURAEL, "turael make blessed axe"));
    TRY(choose("Hello, I'm here about those trees again."));
    TRY(choose("I'd love one, thanks."));
    CHECK("blessed axe given and bed made",
        var_is(Q, 180) && slot_of(obj("anma_axe")) >= 0 && world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, 20098) == 20097);

    for (int k = 0; k < 20 && slot_of(obj("anma_wood")) < 0; k++) TRY(click_npc(TREE, 1, -1, "chop undead twigs"));
    CHECK("undead twigs chopped", slot_of(obj("anma_wood")) >= 0);

    TRY(talk(AVA, "give undead twigs"));
    CHECK("ava 190", var_is(Q, 190) && slot_of(obj("anma_wood")) < 0);
    TRY(talk(AVA, "get research notes"));
    CHECK("research notes given", var_is(Q, 200) && slot_of(obj("anma_garb_notes")) >= 0);

    TRY(held_op("anma_garb_notes", 1, "translate notes"));
    TRY(choose("Toggle switch 1"));
    TRY(choose("Toggle switch 2"));
    TRY(choose("Toggle switch 2"));
    TRY(choose("Toggle switch 3"));
    TRY(choose("Switches 4-6"));
    TRY(choose("Toggle switch 4"));
    TRY(choose("Toggle switch 6"));
    TRY(choose("Switches 7-9"));
    TRY(choose("Toggle switch 7"));
    TRY(choose("Toggle switch 8"));
    CHECK("notes translated", var_is(Q, 210) && slot_of(obj("anma_trans_notes")) >= 0 && slot_of(obj("anma_garb_notes")) < 0);

    TRY(talk(AVA, "give translated notes"));
    CHECK("pattern given", var_is(Q, 220) && slot_of(obj("anma_pattern")) >= 0);

    give("digsitebuttons", 1);
    uint32_t craft1 = ag()->p.xp_tenths[OSRS_SKILL_CRAFTING];
    TRY(held_op("digsitebuttons", 2, "polish buttons"));
    CHECK("polished buttons +5 crafting xp",
        slot_of(obj("anma_p_buttons")) >= 0 && slot_of(obj("digsitebuttons")) < 0 && ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] - craft1 == 50);

    give("hard_leather", 1);
    uint32_t craft2 = ag()->p.xp_tenths[OSRS_SKILL_CRAFTING];
    TRY(use_held("anma_pattern", "hard_leather", "make container"));
    CHECK("container crafted +50 crafting xp",
        var_is(Q, 230) && slot_of(obj("anma_container")) >= 0 && ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] - craft2 == 500);

    Snapshot s = snap(Q);
    TRY(talk(AVA, "finish animal magnetism"));
    check_done("animal magnetism", Q, &s);
    CHECK("ava's attractor rewarded and worn", slot_of(obj("anma_30_reward")) >= 0 && equip("anma_30_reward", 1));

    give("coins", 999);
    TRY(click_npc(AVA, 4, -1, "ava devices buyback"));
    TRY(choose("Buy Ava's attractor (999 coins)"));
    CHECK("replacement attractor bought", slot_of(obj("anma_30_reward")) >= 0 && !w_inv_count(W, A, obj("coins")));

    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 50);
    give("steel_arrow", 75);
    TRY(click_npc(AVA, 4, -1, "ava devices upgrade"));
    TRY(choose("Buy or upgrade to Ava's accumulator (75 steel arrows)"));
    CHECK("accumulator upgraded and worn",
        slot_of(obj("anma_50_reward")) >= 0 && !w_inv_count(W, A, obj("steel_arrow")) && equip("anma_50_reward", 1));
    return 1;
}

/** Haunted Mine: Zealot start and pickpocketed key, Agility 15 obstacle cart, cart tunnel entry, glowing fungus drop/sunlight crumble,
    points settings puzzle (sink, loop-back, solution), water valve unlock and mischievous ghost timer, lift descent soaking tinderbox and
    dousing candles, flooded lift ascent, dark vs lit level 6 stairs, possessed pickaxe spawn, Treus Dayth boss fight (pickaxe 33% prayer
    reduction, teleporting on hit, safe outside east door), Crystal-mine key, locked doors, crystal outcrop Crafting 35 check and quest
    completion (2 QP, 22,000 Strength XP), Tarn's Lair multiloc opening, post-quest crystal shortcut and key return. */
static int haunted_mine(void) {
    enum {
        Q = OSRS_QUEST_HAUNTEDMINE,
        ZEALOT = 3611, PICKAXE_STAT = 3613, PICKAXE_FIGHT = 3612, TREUS = 3616, BOSS_KEY = 3619, GHOST = 3627,
        CART_OBS = 4918, TUNNEL_IN = 4913, TUNNEL_OUT = 4920, L3_LADDER = 4967,
        FUNGUS = 4932, PUZZLE_CART = 4974, POINTS = 4949,
        LEVER_B = 4950, LEVER_A = 4951, LEVER_C = 4952, LEVER_D = 4953, LEVER_E = 4954, LEVER_I = 4955, LEVER_J = 4956,
        VALVE = 4924, LIFT_BACK = 4940, LIFT_FLOOD = 4942, DARK_STAIRS = 4971,
        DOOR_L = 4963, CRYSTAL = 4926, SHORTCUT_IN = 29332, SHORTCUT_OUT = 29333, LOTR_DOOR = 20822,
        LOTR_BLOCKED = 15834, LOTR_UNBLOCKED = 15833,
    };
    const uint32_t SOUTH_CART = osrs_world_pack_tile(2778, 4506, 0), NORTH_CART = osrs_world_pack_tile(2774, 4537, 0);
    const uint32_t WEST_STAIRS = osrs_world_pack_tile(2692, 4436, 0), EAST_STAIRS = osrs_world_pack_tile(2746, 4436, 0);
    const uint32_t LIFT_TILE = osrs_world_pack_tile(2726, 4456, 0), L6_DOOR = osrs_world_pack_tile(2773, 4450, 0);
    const uint32_t FUNGUS_TILE = osrs_world_pack_tile(2793, 4494, 0);
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 14);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 34);
    uint16_t lotr_def = osrs_world_def_of_cache_id(W->s, LOTR_DOOR);
    CHECK("Tarn's Lair entrance blocked before Haunted Mine", W->s->loc_def_cache_id[world_loc_view(W, ag(), lotr_def)] == LOTR_BLOCKED);
    TRY(click_npc(ZEALOT, 3, -1, "pickpocket before hearing of key"));
    CHECK("no key before hearing about it", slot_of(obj("hauntedmine_lift_key")) < 0);
    TRY(talk(ZEALOT, "zealot start"));
    TRY(choose("I follow the path of Saradomin."));
    TRY(choose("I come seeking challenges and quests."));
    TRY(choose("Yes."));
    TRY(choose("Is there any other way into the mines?"));
    TRY(choose("Where is the second entrance to the mines?"));
    CHECK("Haunted Mine started", var_is(Q, 1));
    TRY(click_npc(ZEALOT, 3, -1, "pickpocket zealot"));
    CHECK("Zealot's key stolen", slot_of(obj("hauntedmine_lift_key")) >= 0);
    TRY(click_npc(ZEALOT, 3, -1, "pickpocket zealot twice"));
    CHECK("no duplicate Zealot's key", w_inv_count(W, A, obj("hauntedmine_lift_key")) == 1);
    TRY(op_loc(CART_OBS, 1, 1, "obstacle cart at 14 Agility"));
    int x0 = ag()->p.x;
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 15);
    TRY(op_loc(CART_OBS, 1, 1, "obstacle cart at 15 Agility"));
    CHECK("obstacle cart climbed at 15 Agility", ag()->p.x != x0);
    TRY(op_loc(TUNNEL_IN, 1, 1, "crawl into mine"));
    CHECK("entered mine, progress 2", var_is(Q, 2) && ag()->p.y > 9000);
    TRY(op_loc(SHORTCUT_IN, 1, 1, "crystal shortcut refused before quest"));
    CHECK("crystal shortcut blocked before completion", ag()->p.y > 9000);
    TRY(op_loc(L3_LADDER, 1, 1, "climb down to level 4"));
    CHECK("level 4 reached, progress 3", var_is(Q, 3));
    TRY(click_loc_at(FUNGUS, FUNGUS_TILE, 1, -1, 1, "pick glowing fungus"));
    CHECK("glowing fungus picked", slot_of(obj("glowing_fungus")) >= 0);
    TRY(held_op("glowing_fungus", 5, "drop glowing fungus"));
    CHECK("dropped fungus crumbles", slot_of(obj("glowing_fungus")) < 0);
    TRY(click_loc_at(FUNGUS, FUNGUS_TILE, 1, -1, 1, "pick glowing fungus for sunlight test"));
    TRY(op_loc(TUNNEL_OUT, 1, 1, "exit mine with fungus"));
    CHECK("sunlight crumbles fungus to ashes", slot_of(obj("glowing_fungus")) < 0 && slot_of(obj("ashes")) >= 0);
    drop_all("ashes");
    TRY(click_loc_at(FUNGUS, FUNGUS_TILE, 1, -1, 1, "pick fungus for sink test"));
    TRY(use_on_loc("glowing_fungus", PUZZLE_CART, SOUTH_CART, 1, "put fungus in south cart"));
    CHECK("fungus placed in south cart", slot_of(obj("glowing_fungus")) < 0);
    TRY(op_loc(POINTS, 1, 1, "start cart with wrong levers"));
    TRY(choose("Start the mine cart."));
    TRY(click_loc_at(FUNGUS, FUNGUS_TILE, 1, -1, 1, "pick fungus for loop-back test"));
    TRY(use_on_loc("glowing_fungus", PUZZLE_CART, SOUTH_CART, 1, "put fungus for loop"));
    TRY(op_loc(LEVER_B, 1, 1, "pull B"));
    TRY(op_loc(LEVER_E, 1, 1, "pull E"));
    TRY(op_loc(POINTS, 1, 1, "start cart loop-back"));
    TRY(choose("Start the mine cart."));
    TRY(op_loc(LEVER_A, 1, 1, "pull A"));
    TRY(op_loc(LEVER_I, 1, 1, "pull I"));
    TRY(op_loc(POINTS, 1, 1, "start cart solved"));
    TRY(choose("Start the mine cart."));
    TRY(click_loc_at(PUZZLE_CART, NORTH_CART, 1, -1, 1, "search north cart"));
    TRY(choose("Take it."));
    CHECK("glowing fungus retrieved from north cart", slot_of(obj("glowing_fungus")) >= 0);
    TRY(op_loc(VALVE, 1, 1, "turn locked valve"));
    TRY(op_loc(LIFT_BACK, 1, 1, "lift before valve"));
    CHECK("lift inactive while valve locked", ag()->p.x > 2800);
    TRY(use_on_loc("hauntedmine_lift_key", VALVE, 0, 1, "unlock valve with zealot's key"));
    CHECK("mischievous ghost spawned", owned_of(GHOST) != WORLD_NONE32);
    for (int t = 0; t < 46; t++) step();
    TRY(op_loc(LIFT_BACK, 1, 1, "lift after ghost closed valve"));
    CHECK("ghost shut valve after 45 ticks", ag()->p.x > 2800);
    give("tinderbox", 1);
    give("lit_candle", 1);
    TRY(op_loc(VALVE, 1, 1, "re-open unlocked valve"));
    TRY(op_loc(LIFT_BACK, 1, 1, "ride lift down"));
    CHECK("lift descended, tinderbox soaked, candle doused",
          var_is(Q, 4) && ag()->p.x == 2725 && ag()->p.y == 4452 && slot_of(obj("damp_tinderbox")) >= 0 && slot_of(obj("unlit_candle")) >= 0);
    world_agent_place(W, A, 2725, 4452, 0);
    TRY(click_loc_at(LIFT_FLOOD, LIFT_TILE, 1, -1, 0, "ride flooded lift up"));
    CHECK("flooded lift returned to level 4 and dried tinderbox", ag()->p.x == 2807 && ag()->p.y == 4493 && slot_of(obj("tinderbox")) >= 0);
    TRY(op_loc(LIFT_BACK, 1, 1, "ride lift down permanently powered"));
    CHECK("lift remains powered once ridden", ag()->p.x == 2725 && ag()->p.y == 4452);
    TRY(click_npc(PICKAXE_STAT, 1, -1, "take possessed pickaxe"));
    CHECK("possessed pickaxe spawned", owned_of(PICKAXE_FIGHT) != WORLD_NONE32);
    world_npc_owned_leave(W, owned_of(PICKAXE_FIGHT));
    drop_all("glowing_fungus");
    TRY(click_loc_at(DARK_STAIRS, EAST_STAIRS, 1, -1, 1, "stairs without fungus"));
    CHECK("dark level 6 without fungus, progress 5", var_is(Q, 5) && ag()->p.x == 2730 && ag()->p.y == 4563);
    give("glowing_fungus", 1);
    TRY(click_loc_at(DARK_STAIRS, EAST_STAIRS, 1, -1, 1, "stairs with fungus"));
    CHECK("lit level 6 with fungus, progress 6", var_is(Q, 6) && ag()->p.x == 2811 && ag()->p.y == 4454);
    TRY(click_npc(BOSS_KEY, 1, -1, "take innocent-looking key"));
    CHECK("Treus Dayth spawned, progress 7", var_is(Q, 7) && owned_of(TREUS) != WORLD_NONE32);
    TRY(click_npc(BOSS_KEY, 1, -1, "key refused while fighting Treus"));
    CHECK("no key while Treus alive", slot_of(obj("hauntedmine_reward_key")) < 0);
    TRY(kill_owned(TREUS, "kill Treus Dayth"));
    CHECK("Treus Dayth defeated, progress 8", var_is(Q, 8));
    TRY(click_npc(BOSS_KEY, 1, -1, "take crystal-mine key"));
    CHECK("Crystal-mine key obtained", slot_of(obj("hauntedmine_reward_key")) >= 0);
    TRY(click_loc_at(DARK_STAIRS, WEST_STAIRS, 1, -1, 1, "west stairs lit"));
    CHECK("west crystal level reached", ag()->p.x == 2758 && ag()->p.y == 4454);
    TRY(click_loc_at(DOOR_L, L6_DOOR, 1, -1, 1, "open crystal door with key"));
    CHECK("passed crystal door", ag()->p.y == 4449 || ag()->p.y == 4450);
    TRY(op_loc(SHORTCUT_OUT, 1, 1, "exit shortcut before cutting shard"));
    CHECK("exit shortcut refused before shard cut", ag()->p.y < 5000);
    give("chisel", 1);
    TRY(op_loc(CRYSTAL, 1, 1, "cut crystal at 34 Crafting"));
    CHECK("Crafting 35 required for crystal", slot_of(obj("crystalshard_necklace_unstrung")) < 0 && !var_is(Q, 11));
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 35);
    Snapshot before = snap(Q);
    TRY(op_loc(CRYSTAL, 1, 1, "cut salve shard"));
    CHECK("Salve shard cut", slot_of(obj("crystalshard_necklace_unstrung")) >= 0);
    check_done("haunted mine", Q, &before);
    CHECK("Tarn's Lair entrance unblocked after Haunted Mine", W->s->loc_def_cache_id[world_loc_view(W, ag(), lotr_def)] == LOTR_UNBLOCKED);
    TRY(op_loc(SHORTCUT_OUT, 1, 1, "post-quest shortcut exit"));
    CHECK("post-quest shortcut exits to level 1", ag()->p.x == 3435 && ag()->p.y == 9635);
    drop_all("hauntedmine_reward_key");
    TRY(op_loc(SHORTCUT_IN, 1, 1, "post-quest shortcut enter"));
    CHECK("post-quest shortcut enters crystal room", ag()->p.x == 2800 && ag()->p.y == 4429);
    TRY(op_loc(CRYSTAL, 1, 1, "cut extra salve shard post-quest"));
    CHECK("second Salve shard cut post-quest", w_inv_count(W, A, obj("crystalshard_necklace_unstrung")) == 2);
    TRY(talk(ZEALOT, "return zealot's key"));
    TRY(choose("I've done it, I've managed to recreate the salve amulet!"));
    TRY(choose("Correction, the key that was in your possession."));
    TRY(choose("Ok, I've finished with it now anyway."));
    CHECK("Zealot's key returned post-quest", slot_of(obj("hauntedmine_lift_key")) < 0);
    return 1;
}

static int lair_of_tarn(void) {
    enum {
        Q = OSRS_QUEST_MINIQUEST_LAIROFTARNRAZORLOR,
        ODOVACAR = 8133, TARN_MUTANT = 6477, TARN_GHOST = 6476, TERROR_DOG = 6473, ARMOUR = 6438,
        BOSS_DOOR = 20539, BOSS_EXIT = 15770, TRAN_CLOSED = 15772, TRAN_OPEN = 15774, STUDY_EXIT = 16130, POST_STUDY = 16129,
        BTN1 = 20634, LOG1_PILLAR = 20547, FLOOR_TRAP = 20583, WALL_EAST = 20588, WALL_LVL1 = 20590,
    };
    const uint32_t BTN1_TILE = osrs_world_pack_tile(3138, 4595, 1);
    const uint32_t FLOOR_TILE = osrs_world_pack_tile(3167, 4549, 0);
    const uint32_t WALL_E1_TILE = osrs_world_pack_tile(3195, 4557, 0);
    const uint32_t WALL_L1_TILE = osrs_world_pack_tile(3149, 4603, 1);
    const uint32_t STUDY_EXIT_TILE = osrs_world_pack_tile(3186, 4631, 0);
    const uint32_t POST_STUDY_TILE = osrs_world_pack_tile(3149, 4659, 0);

    /* Prerequisite: Haunted Mine required (agent 0 has not done Haunted Mine). */
    uint32_t saved_a = A;
    A = 0;
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 40);
    TRY(op_loc(BOSS_DOOR, 1, 1, "enter Tarn door before Haunted Mine"));
    CHECK("Tarn door blocked before Haunted Mine", ag()->p.y < 4608 && var_is(Q, 0));
    A = saved_a;

    /* Agent 2 just completed Haunted Mine in haunted_mine(). Test unboostable Slayer 40 gate. */
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 39);
    ag()->p.current[OSRS_SKILL_SLAYER] = 44; /* boosted above 40, still rejected */
    TRY(op_loc(BOSS_DOOR, 1, 1, "enter Tarn door with boosted 39 Slayer"));
    CHECK("Slayer 40 unboostable gate", ag()->p.y < 4608 && var_is(Q, 0));
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 40);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 99);

    /* Log trap 1: without button, pillar knocks player down to 3145,4597,0 for 15 damage. */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    world_agent_place(W, A, 3144, 4595, 1);
    step();
    int hp0 = ag()->p.current[OSRS_SKILL_HITPOINTS];
    TRY(op_loc(LOG1_PILLAR, 5, 0, "jump log1 pillar without disarming"));
    CHECK("log trap knocks down and damages", ag()->p.x == 3145 && ag()->p.y == 4597 && ag()->plane == 0 && ag()->p.current[OSRS_SKILL_HITPOINTS] == hp0 - 15);
    /* Press log trap button, then cross pillar safely. */
    TRY(click_loc_at(BTN1, BTN1_TILE, 1, -1, 1, "press log1 button"));
    world_agent_place(W, A, 3144, 4595, 1);
    step();
    TRY(op_loc(LOG1_PILLAR, 5, 0, "jump log1 pillar after disarming"));
    CHECK("log trap pillar crossed after button", ag()->p.x == 3144 && ag()->p.y == 4597 && ag()->plane == 1);

    /* Floor spike trap: armed damages on step, disarmed does not. */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    hp0 = ag()->p.current[OSRS_SKILL_HITPOINTS];
    world_agent_place(W, A, 3166, 4549, 0);
    step();
    IN[A] = (WorldInput){.tile = FLOOR_TILE, .click = WORLD_CLICK_WALK};
    step();
    int dmg_floor = hp0 - ag()->p.current[OSRS_SKILL_HITPOINTS];
    CHECK("armed floor trap hits 7-8", ag()->p.x == 3167 && ag()->p.y == 4549 && dmg_floor >= 7 && dmg_floor <= 8);
    world_agent_place(W, A, 3166, 4549, 0);
    step();
    TRY(click_loc_at(FLOOR_TRAP, FLOOR_TILE, 5, -1, 0, "disarm floor trap"));
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    hp0 = ag()->p.current[OSRS_SKILL_HITPOINTS];
    IN[A] = (WorldInput){.tile = FLOOR_TILE, .click = WORLD_CLICK_WALK};
    step();
    CHECK("disarmed floor trap deals no damage", ag()->p.x == 3167 && ag()->p.y == 4549 && ag()->p.current[OSRS_SKILL_HITPOINTS] == hp0);

    /* Plane-2 trapdoor drops to plane 0 for 8 damage. */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    hp0 = ag()->p.current[OSRS_SKILL_HITPOINTS];
    world_agent_place(W, A, 3138, 4556, 2);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3139, 4556, 2), .click = WORLD_CLICK_WALK};
    step();
    CHECK("plane-2 trapdoor drops to plane 0", ag()->p.x == 3139 && ag()->p.y == 4556 && ag()->plane == 0 && ag()->p.current[OSRS_SKILL_HITPOINTS] == hp0 - 8);

    /* Plane-1 receding push wall drops to plane 0 on push tick (tick & 7 == 0). */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    world_agent_place(W, A, 3161, 4600, 1);
    while ((W->tick & 7) != 7) step();
    hp0 = ag()->p.current[OSRS_SKILL_HITPOINTS];
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3162, 4600, 1), .click = WORLD_CLICK_WALK};
    step();
    CHECK("push wall drops to plane 0", ag()->p.x == 3162 && ag()->p.y == 4598 && ag()->plane == 0 && ag()->p.current[OSRS_SKILL_HITPOINTS] == hp0 - 5);

    /* Wall spear traps (east corridor to Odovacar and level-1 hall). */
    world_agent_place(W, A, 3196, 4557, 0);
    step();
    TRY(click_loc_at(WALL_EAST, WALL_E1_TILE, 5, -1, 0, "search east spear wall"));
    CHECK("east spear wall crossed north", ag()->p.x == 3196 && ag()->p.y == 4558 && ag()->plane == 0);
    world_agent_place(W, A, 3149, 4604, 1);
    step();
    TRY(click_loc_at(WALL_LVL1, WALL_L1_TILE, 5, -1, 0, "search lvl1 spear wall"));
    CHECK("lvl1 spear wall crossed east", ag()->p.x == 3150 && ag()->p.y == 4604 && ag()->plane == 1);

    /* Odovacar dialogue. */
    TRY(talk(ODOVACAR, "talk to Odovacar"));
    TRY(choose("I'd like to access my bank account, please."));

    /* Enter Tarn's boss room: spawns Mutant Tarn (size 3) + 2 level-110 Terror dogs. */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    ag()->p.current[OSRS_SKILL_PRAYER] = ag()->p.base[OSRS_SKILL_PRAYER];
    TRY(op_loc(BOSS_DOOR, 1, 1, "enter Tarn boss chamber"));
    CHECK("in Tarn boss chamber, progress 1", var_is(Q, 1) && ag()->p.x == 3186 && ag()->p.y == 4612);
    uint32_t tarn = owned_of(TARN_MUTANT);
    CHECK("Mutant Tarn spawned (size 3)", tarn != WORLD_NONE32 && W->npcs[tarn].size == 3);
    int dogs = 0;
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k] == A && W->owned[k].npc == TERROR_DOG) dogs++;
    CHECK("two level-110 Terror dogs spawned", dogs == 2);

    /* Prayer drain in Tarn's chamber (1 every 6 ticks). */
    int pr0 = ag()->p.current[OSRS_SKILL_PRAYER];
    for (int t = 0; t < 13; t++) step();
    CHECK("Tarn chamber drains prayer", ag()->p.current[OSRS_SKILL_PRAYER] < pr0);

    /* Animated steel armour pile activates when approached during Tarn fight. */
    world_agent_place(W, A, 3184, 4617, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3185, 4617, 0), .click = WORLD_CLICK_WALK};
    step();
    CHECK("animated steel armour spawned near pile", owned_of(ARMOUR) != WORLD_NONE32);

    /* North study door blocked while Tarn is alive. */
    TRY(op_loc(TRAN_CLOSED, 1, 1, "study door blocked before Tarn death"));
    CHECK("study door blocked while Tarn alive", ag()->p.y < 4628);

    /* Exiting boss room despawns Mutant Tarn, both Terror dogs, and Animated steel armour. */
    TRY(op_loc(BOSS_EXIT, 1, 1, "exit Tarn boss room"));
    CHECK("boss exit returns outside and despawns all", ag()->p.x == 3185 && ag()->p.y == 4601 && owned_of(TARN_MUTANT) == WORLD_NONE32 &&
                                                            owned_of(TERROR_DOG) == WORLD_NONE32 && owned_of(ARMOUR) == WORLD_NONE32);

    /* Re-enter, poison Mutant Tarn, transform into Ghost Tarn in-place (size 1, undead, poison retained). */
    TRY(op_loc(BOSS_DOOR, 1, 1, "re-enter Tarn boss chamber"));
    tarn = owned_of(TARN_MUTANT);
    CHECK("Mutant Tarn respawned", tarn != WORLD_NONE32);
    W->combat.npc[tarn].toxin = WORLD_TOXIN_POISON;
    W->combat.npc[tarn].toxin_level = 6;
    W->combat.npc[tarn].hp = 0;
    world_quest_npc_death(W, A, tarn);
    TRY(settle("Mutant Tarn transforms into Ghost Tarn"));
    CHECK("Mutant Tarn transformed to Ghost Tarn (size 1, undead, hp 80, poison kept)",
          world_npc_type(W, tarn) == TARN_GHOST && W->npcs[tarn].size == 1 && W->combat.npc[tarn].hp == 80 &&
              (OSRS_NPC_DEFS[W->combat.npc[tarn].def].flags & OSRS_NPC_UNDEAD) != 0 && W->combat.npc[tarn].toxin == WORLD_TOXIN_POISON);

    /* Kill Ghost Tarn -> progress 2, north door unlocked (locchange to TRAN_OPEN), diary dropped at 3184,4634,0. */
    TRY(kill_owned(TARN_GHOST, "kill Ghost Tarn"));
    CHECK("Ghost Tarn killed, progress 2", var_is(Q, 2));
    world_agent_place(W, A, 3186, 4626, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3186, 4627, 0), .type = osrs_world_def_of_cache_id(W->s, TRAN_OPEN), .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = 10 << 2 | 3};
    TRY(act("enter Tarn study after kill"));
    CHECK("entered Tarn study room", ag()->p.x == 3186 && ag()->p.y == 4632);

    /* Take Tarn's diary -> completes miniquest (+5,000 Slayer XP). */
    Snapshot before = snap(Q);
    world_agent_place(W, A, 3184, 4635, 0);
    step();
    TRY(take("lotr_diary", "take Tarn's diary"));
    CHECK("Tarn's diary held", slot_of(obj("lotr_diary")) >= 0);
    check_done("lair of tarn razorlor", Q, &before);
    TRY(held_op("lotr_diary", 2, "read Tarn's diary"));

    /* Enchant Salve amulet -> Salve amulet (e) and Salve amulet (i) -> Salve amulet (ei). */
    give("crystalshard_necklace", 1);
    give("nzone_salve_amulet", 1);
    TRY(use_held("lotr_diary", "crystalshard_necklace", "enchant Salve amulet"));
    CHECK("Salve amulet (e) created and diary kept",
          slot_of(obj("lotr_crystalshard_necklace_upgrade")) >= 0 && slot_of(obj("lotr_diary")) >= 0);
    TRY(use_held("lotr_diary", "nzone_salve_amulet", "enchant Salve amulet (i)"));
    CHECK("Salve amulet (ei) created", slot_of(obj("nzone_salve_amulet_e")) >= 0);

    /* Exit study + boss room, re-enter door 20539 -> post-miniquest Terror Dogs chamber, reclaim lost diary. */
    TRY(click_loc_at(STUDY_EXIT, STUDY_EXIT_TILE, 1, -1, 1, "exit Tarn study"));
    CHECK("exited study to boss room", ag()->p.x == 3186 && ag()->p.y == 4626);
    TRY(op_loc(BOSS_EXIT, 1, 1, "exit boss room post-quest"));
    TRY(op_loc(BOSS_DOOR, 1, 1, "enter post-quest Terror Dogs room"));
    CHECK("post-quest door leads to Terror Dogs room", ag()->p.x == 3149 && ag()->p.y == 4644);
    drop_all("lotr_diary");
    TRY(click_loc_at(POST_STUDY, POST_STUDY_TILE, 1, -1, 1, "enter post-quest study room"));
    CHECK("entered post-quest study room", ag()->p.x == 3149 && ag()->p.y == 4664);
    world_agent_place(W, A, 3147, 4667, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3147, 4666, 0), .type = obj("lotr_diary"), .click = WORLD_CLICK_OBJ, .op = 3};
    TRY(act("reclaim Tarn's diary post-quest"));
    CHECK("Tarn's diary reclaimed", slot_of(obj("lotr_diary")) >= 0);
    return 1;
}

static int the_lost_tribe(void) {
    enum {
        Q = OSRS_QUEST_LOSTTRIBE,
        SIGMUND = 6288,
        SIGMUND_HAM = 6290,
        COOK = 4626,
        HANS = 3105,
        BOB = 10619,
        AERECK = 2812,
        DONIE = 921,
        RELDO = 6203,
        BENTNOZE = 669,
        MISTAG = 5324,
        KAZGAR = 5325,
        NARDOK = 996,
        CELLAR_WALL = 6898,
        CELLAR_BACK = 6899,
        CELLAR_RUBBLE = 6900,
        HOLE_2 = 6912,
        BOOKCASE = 6916,
        SIG_CHEST = 6910,
        HAM_CRATE = 6911,
        MARK_E = 6923,
    };
    uint32_t saved = A;
    /* Prerequisite gate: fresh agent 0 without Rune Mysteries / Goblin Diplomacy cannot start. */
    A = 0;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    TRY(talk(SIGMUND, "Sigmund before prereqs"));
    TRY(choose("Do you have any quests for me?"));
    CHECK("Lost Tribe refused before prereqs", var_is(Q, 0));

    A = saved;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 16);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 12);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 12);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 64);

    CHECK("cellar wall starts as shelves", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, CELLAR_WALL) == 6904);
    CHECK("Kazgar hidden before stage 9", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, KAZGAR) == OSRS_QUEST_NONE);
    CHECK("Sigmund in HAM hidden before stage 10", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SIGMUND_HAM) == OSRS_QUEST_NONE);

    /* Start quest with Sigmund. */
    TRY(talk(SIGMUND, "start Lost Tribe"));
    TRY(choose("Do you have any quests for me?"));
    TRY(choose("Yes."));
    CHECK("Lost Tribe stage 1", var_is(Q, 1));
    CHECK("cellar wall flips to rubble", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, CELLAR_WALL) == 6903);
    CHECK("cellar floor rubble appears", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, CELLAR_RUBBLE) == 6902);

    /* Ask Donie (non-witness) and all four possible witnesses until the rolled witness advances stage to 2. */
    TRY(talk(DONIE, "ask Donie"));
    TRY(choose("Do you know what happened in the castle cellar?"));
    CHECK("Donie does not advance stage", var_is(Q, 1));
    uint16_t witnesses[4] = {COOK, HANS, BOB, AERECK};
    const char* wopts[4] = {
        "Do you know what happened in the castle cellar?",
        "Do you know what happened in the cellar?",
        "Do you know what happened in the castle cellar?",
        "Do you know what happened in the castle cellar?",
    };
    for (int i = 0; i < 4 && var_is(Q, 1); i++) {
        TRY(talk(witnesses[i], "ask Lumbridge witness"));
        TRY(choose(wopts[i]));
    }
    CHECK("Lost Tribe stage 2 after witness", var_is(Q, 2));

    /* Report to Duke Horacio -> stage 3. */
    TRY(talk(NPC_DUKE, "tell Duke about goblin"));
    TRY(choose("I know what happened in the cellar."));
    CHECK("Lost Tribe stage 3", var_is(Q, 3));

    /* Cellar rubble mining gate: fails at Mining 16, succeeds at Mining 17 -> stage 4. */
    give("bronze_pickaxe", 1);
    uint32_t wall_tile = osrs_world_pack_tile(3219, 9618, 0);
    TRY(use_on_loc("bronze_pickaxe", CELLAR_WALL, wall_tile, 1, "mine rubble at Mining 16"));
    CHECK("rubble blocked at Mining 16", var_is(Q, 3));
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 17);
    TRY(use_on_loc("bronze_pickaxe", CELLAR_WALL, wall_tile, 1, "mine rubble at Mining 17"));
    CHECK("Lost Tribe stage 4 after mining rubble", var_is(Q, 4));
    CHECK("cellar wall flips to Hole", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, CELLAR_WALL) == 6905);

    /* Squeeze-through gate: Agility 12 refused, dark refused, Agility 13 + lit candle succeeds and drops brooch. */
    world_agent_place(W, A, 3219, 9618, 0);
    step();
    TRY(click_loc_at(CELLAR_WALL, wall_tile, 1, -1, 0, "squeeze at Agility 12"));
    CHECK("squeeze blocked at Agility 12", ag()->p.x == 3219);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 13);
    TRY(click_loc_at(CELLAR_WALL, wall_tile, 1, -1, 0, "squeeze in dark"));
    CHECK("squeeze blocked without light", ag()->p.x == 3219);
    give("unlit_candle", 1);
    give("tinderbox", 1);
    TRY(use_held("tinderbox", "unlit_candle", "light candle"));
    CHECK("candle lit", slot_of(obj("lit_candle")) >= 0);
    TRY(click_loc_at(CELLAR_WALL, wall_tile, 1, -1, 0, "squeeze with light"));
    CHECK("squeezed into tunnel", ag()->p.x == 3221 && ag()->p.y == 9618);

    /* Take brooch from 3229,9611, look at it, squeeze back out, show to Duke -> stage 5. */
    world_agent_place(W, A, 3229, 9611, 0);
    step();
    TRY(take("lost_tribe_brooch", "take brooch"));
    CHECK("holding brooch", slot_of(obj("lost_tribe_brooch")) >= 0);
    TRY(held_op("lost_tribe_brooch", 1, "look at brooch"));
    TRY(click_loc_at(MARK_E, osrs_world_pack_tile(3230, 9613, 0), 1, -1, 1, "look at east marker"));

    /* Test digging second hole (lost_tribe_hole_2 -> lost_tribe_hole_2_dug == 1). */
    TRY(use_on_loc("bronze_pickaxe", HOLE_2, osrs_world_pack_tile(3224, 9601, 0), 1, "dig hole 2"));
    CHECK("hole 2 dug", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, 6913) == OSRS_QUEST_NONE);

    /* Test ceiling trap douses candle and floor trap teleports to Swamp Caves. */
    world_agent_place(W, A, 3248, 9646, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3249, 9646, 0), .click = WORLD_CLICK_WALK};
    TRY(act("step on ceiling trap"));
    CHECK("ceiling trap douses candle", slot_of(obj("unlit_candle")) >= 0 && slot_of(obj("lit_candle")) < 0);
    TRY(use_held("tinderbox", "unlit_candle", "relight candle"));
    world_agent_place(W, A, 3237, 9622, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3238, 9622, 0), .click = WORLD_CLICK_WALK};
    TRY(act("step on floor trap"));
    CHECK("floor trap drops into Swamp Caves", ag()->p.x == 3159 && ag()->p.y == 9546);
    TRY(use_held("tinderbox", "unlit_candle", "relight candle after floor trap"));

    /* Show brooch to Duke Horacio -> stage 5. */
    TRY(talk(NPC_DUKE, "show brooch to Duke"));
    TRY(choose("I dug through the rubble..."));
    CHECK("Lost Tribe stage 5", var_is(Q, 5));

    /* Reldo + Varrock Library bookcase + read Goblin symbol book -> stage 6. */
    TRY(talk(RELDO, "ask Reldo about brooch"));
    TRY(choose("What can you tell me about this brooch?"));
    TRY(op_loc(BOOKCASE, 1, 1, "search Lost Tribe bookcase"));
    CHECK("got Goblin symbol book", slot_of(obj("lost_tribe_book")) >= 0);
    TRY(held_op("lost_tribe_book", 1, "read Goblin symbol book"));
    CHECK("Lost Tribe stage 6", var_is(Q, 6));

    /* Goblin Village Generals -> learn Goblin Bow & Salute -> stage 7. */
    TRY(talk(BENTNOZE, "ask Generals about Dorgeshuun"));
    TRY(choose("Have you ever heard of the Dorgeshuun?"));
    TRY(choose("It doesn't really matter."));
    TRY(choose("Well either way they refused to fight."));
    TRY(choose("Well I found a brooch underground..."));
    TRY(choose("Well why not show me both greetings?"));
    TRY(choose("Thanks."));
    CHECK("Lost Tribe stage 7", var_is(Q, 7));

    /* Mistag: Goblin Salute fails, Goblin Bow succeeds -> stage 8, Mistag guides out to 3232,9610. */
    TRY(talk(MISTAG, "Mistag salute"));
    TRY(choose("Perform the Goblin Salute."));
    CHECK("Goblin Salute does not advance", var_is(Q, 7));
    TRY(talk(MISTAG, "Mistag bow"));
    TRY(choose("Perform the Goblin Bow."));
    CHECK("Lost Tribe stage 8", var_is(Q, 8));
    TRY(talk(MISTAG, "Mistag show way out"));
    TRY(choose("Can you show me the way out of the mines?"));
    CHECK("Mistag guided to tunnel entrance", ag()->p.x == 3232 && ag()->p.y == 9610);

    /* Nardok refuses trade before completion. */
    TRY(talk(NARDOK, "Nardok before completion"));

    /* Report to Duke Horacio -> stage 9 (Kazgar appears, Mistag gets Follow). */
    TRY(talk(NPC_DUKE, "tell Duke about Dorgeshuun"));
    TRY(choose("I've made contact with the cave goblins..."));
    CHECK("Lost Tribe stage 9", var_is(Q, 9));
    CHECK("Kazgar visible at stage 9", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, KAZGAR) == 7300);
    CHECK("Mistag 2ops at stage 9", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, MISTAG) == 7298);

    /* Pickpocket Sigmund: blocked at Thieving 12, succeeds at Thieving 13 -> key -> chest -> HAM robes -> HAM crate -> silverware. */
    TRY(click_npc(SIGMUND, 3, -1, "pickpocket Sigmund at Thieving 12"));
    CHECK("pickpocket blocked at Thieving 12", slot_of(obj("lost_tribe_chest_key")) < 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 13);
    TRY(click_npc(SIGMUND, 3, -1, "pickpocket Sigmund at Thieving 13"));
    CHECK("stole Sigmund's key", slot_of(obj("lost_tribe_chest_key")) >= 0);
    TRY(op_loc(SIG_CHEST, 1, 1, "open Sigmund's chest"));
    CHECK("got HAM robes from chest",
          slot_of(obj("ham_shirt")) >= 0 && slot_of(obj("ham_robe")) >= 0 && slot_of(obj("ham_hood")) >= 0 &&
          slot_of(obj("lost_tribe_chest_key")) < 0);
    TRY(op_loc(HAM_CRATE, 1, 1, "search HAM hideout crate"));
    CHECK("got Lumbridge Silverware", slot_of(obj("lost_tribe_silverware")) >= 0);

    /* Return silverware to Duke Horacio -> Sigmund fired, stage 10, Peace treaty given. */
    TRY(talk(NPC_DUKE, "return silverware to Duke"));
    TRY(choose("I found the missing silverware in the HAM cave!"));
    CHECK("Lost Tribe stage 10", var_is(Q, 10));
    CHECK("got peace treaty", slot_of(obj("lost_tribe_treaty")) >= 0 && slot_of(obj("lost_tribe_silverware")) < 0);
    CHECK("Sigmund gone from Lumbridge Castle", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SIGMUND) == OSRS_QUEST_NONE);
    CHECK("Sigmund appeared in HAM Hideout", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SIGMUND_HAM) == 5323);

    /* Kazgar Follow op -> Dorgeshuun Mines; deliver treaty to Mistag -> Peace Summit -> complete! */
    TRY(click_npc(KAZGAR, 3, -1, "Follow Kazgar to mines"));
    CHECK("Kazgar guided to mines", ag()->p.x == 3319 && ag()->p.y == 9616);
    Snapshot s = snap(Q);
    TRY(talk(MISTAG, "deliver peace treaty to Mistag"));
    check_done("the lost tribe", Q, &s);
    CHECK("Peace Summit landed in Lumbridge dining room", ag()->p.x == 3207 && ag()->p.y == 3221 && ag()->plane == 0);
    CHECK("received Ring of Life", slot_of(obj("ring_of_life")) >= 0);
    CHECK("dorgeshuun_mines unlocked", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DORGESHUUN_MINES));
    CHECK("cellar floor rubble cleared", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, CELLAR_RUBBLE) == OSRS_QUEST_NONE);

    /* Post-quest: return brooch to Mistag -> mining helmet; light/extinguish at FM 65; sell silver ore; Mistag Follow; Sigmund in HAM. */
    TRY(click_npc(MISTAG, 1, slot_of(obj("lost_tribe_brooch")), "give brooch to Mistag"));
    CHECK("got mining helmet", slot_of(obj("cave_goblin_mining_helmet_unlit")) >= 0 && slot_of(obj("lost_tribe_brooch")) < 0);
    TRY(use_held("tinderbox", "cave_goblin_mining_helmet_unlit", "light helmet at FM 64"));
    CHECK("helmet blocked at FM 64", slot_of(obj("cave_goblin_mining_helmet_lit")) < 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 65);
    TRY(use_held("tinderbox", "cave_goblin_mining_helmet_unlit", "light helmet at FM 65"));
    CHECK("helmet lit at FM 65", slot_of(obj("cave_goblin_mining_helmet_lit")) >= 0);
    TRY(held_op("cave_goblin_mining_helmet_lit", 3, "extinguish mining helmet"));
    CHECK("helmet extinguished", slot_of(obj("cave_goblin_mining_helmet_unlit")) >= 0);

    give("silver_ore", 1);
    TRY(talk(MISTAG, "sell silver ore to Mistag"));
    TRY(choose("Can I sell you some ore?"));
    TRY(choose("Okay."));
    CHECK("Mistag bought silver ore for 75 gp", slot_of(obj("silver_ore")) < 0 && osrs_obj_inv_count(&ag()->inv, obj("coins")) == 75);

    TRY(click_npc(MISTAG, 3, -1, "Follow Mistag to cellar"));
    CHECK("Mistag Follow guided to cellar tunnel", ag()->p.x == 3232 && ag()->p.y == 9610);
    TRY(talk(SIGMUND_HAM, "talk to Sigmund in HAM hideout"));
    return 1;
}

static int death_to_the_dorgeshuun(void) {
    enum {
        Q = OSRS_QUEST_DEATHTOTHEDORGESHUUN,
        MISTAG = 5324,
        KAZGAR = 5325,
        DARTOG = 1996,
        ZANIK_CELLAR = 4507,
        COOK = 4626,
        BOB = 10619,
        AERECK = 2812,
        HAM_GUARD = 2536,
        JOHANHUS = 2535,
        SIGMUND_HAM = 6290,
        JIMMY = 1361,
        SR_G1 = 4522,
        SR_G2 = 4523,
        SR_G3 = 4524,
        SR_G4 = 4525,
        SR_G5 = 4526,
        DWARF = 6219,
        SIG_MELEE = 991,
        SIG_RANGED = 992,
        SIG_MAGIC = 993,
        SIG_VS_ZANIK = 994,
        MILL_GUARD = 995,
        URTAG = 2315,
        ZANIK_CITY = 3186,
        CITY_DOOR = 6919,
        HAM_TRAPDOOR = 15766,
        SR_LADDER = 15747,
        SR_CRACK = 15731,
        SR_DOOR = 15759,
        MEETING_DOOR = 13094,
        JAIL_DOOR = 5501,
        ZANIK_CORPSE = 15712,
        JUNA = 3193,
        JUNA_CORPSE = 15710,
        WEEPING_WALL = 6660,
        MILL_TRAPDOOR = 15765,
        MILL_OPEN_CRATE = 15701,
        DRILL_MACHINE = 15713,
        TUNNEL_MILL = 15764,
        TUNNEL_MINE = 15763,
        CHEST_STEEL = 15722,
        CHEST_BRONZE = 15723,
        CHEST_SILVER = 15724,
        CHEST_IRON = 15726,
    };
    static const char* const HAM_SET[7] = {"ham_shirt", "ham_robe", "ham_hood", "ham_cloak", "ham_badge", "ham_gloves", "ham_boots"};

    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 22);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 22);

    /* Dorgesh-Kaan door is locked before Death to the Dorgeshuun. */
    world_agent_place(W, A, 3317, 9602, 0);
    step();
    TRY(click_loc_at(CITY_DOOR, osrs_world_pack_tile(3317, 9601, 0), 1, -1, 0, "city door blocked pre-quest"));
    CHECK("city door blocked before quest", ag()->p.x == 3317 && ag()->p.y == 9602);
    CHECK("Zanik hidden in cellar before start", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, ZANIK_CELLAR) == OSRS_QUEST_NONE);

    /* Start Death to the Dorgeshuun via Mistag -> stage 1, Zanik appears in Lumbridge cellar. */
    TRY(talk(MISTAG, "start Death to the Dorgeshuun"));
    TRY(choose("What is this favour?"));
    TRY(choose("Yes."));
    CHECK("DTTD stage 1", var_is(Q, 1));
    CHECK("Zanik appeared in cellar", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, ZANIK_CELLAR) == 4506);

    /* Zanik refuses without 2 full sets of HAM robes. */
    TRY(talk(ZANIK_CELLAR, "talk to Zanik without robes"));
    TRY(choose("Not yet."));
    CHECK("DTTD stays stage 1 without robes", var_is(Q, 1));

    /* Give 2 full sets of HAM robes (1 worn, 1 held) -> Zanik takes 1 set -> stage 2. */
    for (int i = 0; i < 7; i++) {
        give(HAM_SET[i], 2);
        TRY(equip(HAM_SET[i], 1));
    }
    TRY(talk(ZANIK_CELLAR, "give Zanik HAM robes"));
    CHECK("DTTD stage 2 after giving robes", var_is(Q, 2));
    CHECK("one HAM set taken by Zanik", slot_of(obj("ham_shirt")) < 0 && slot_of(obj("ham_boots")) < 0);

    /* Lumbridge tour: 6 stops (sun, Duke, Aereck, Bob, Cook, goblins) -> ask Zanik -> forehead mark story -> stage 3. */
    world_agent_place(W, A, 3216, 3218, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3218, 3218, 0), .click = WORLD_CLICK_WALK};
    TRY(act("first sunshine"));
    TRY(talk(NPC_DUKE, "tour Duke"));
    TRY(talk(AERECK, "tour Father Aereck"));
    TRY(talk(BOB, "tour Bob"));
    TRY(talk(COOK, "tour Cook"));
    world_agent_place(W, A, 3240, 3226, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3243, 3226, 0), .click = WORLD_CLICK_WALK};
    TRY(act("tour goblins"));
    TRY(talk(ZANIK_CELLAR, "finish Lumbridge tour"));
    TRY(choose("Have you seen enough of Lumbridge yet?"));
    TRY(choose("Yes please!"));
    CHECK("DTTD stage 3 after tour", var_is(Q, 3));

    /* H.A.M. Hideout infiltration: talk to guard, Sigmund/Deacon, Johanhus in HAM robes -> spot hidden trapdoor -> stage 4. */
    CHECK("HAM trapdoor hidden before stage 4", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, HAM_TRAPDOOR) == 15754);
    TRY(talk(HAM_GUARD, "talk HAM guard in disguise"));
    TRY(talk(SIGMUND_HAM, "talk Sigmund in HAM hideout"));
    TRY(talk(JOHANHUS, "talk Johanhus"));
    TRY(choose("Are you planning to do anything about the cave goblins?"));
    world_agent_place(W, A, 3166, 9625, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3166, 9623, 0), .click = WORLD_CLICK_WALK};
    TRY(act("spot hidden trapdoor"));
    CHECK("DTTD stage 4 and hidden trapdoor revealed", var_is(Q, 4) && world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, HAM_TRAPDOOR) == 15755);

    /* Hidden trapdoor pick-lock gate: Thieving 22 refused, Thieving 23 succeeds -> climb down to HAM Storerooms. */
    uint32_t ham_td_tile = osrs_world_pack_tile(3166, 9622, 0);
    TRY(click_loc_at(HAM_TRAPDOOR, ham_td_tile, 2, -1, 1, "pick hidden trapdoor at Thieving 22"));
    CHECK("hidden trapdoor blocked at Thieving 22", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, HAM_TRAPDOOR) == 15755);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 23);
    TRY(click_loc_at(HAM_TRAPDOOR, ham_td_tile, 2, -1, 1, "pick hidden trapdoor at Thieving 23"));
    CHECK("hidden trapdoor opened", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, HAM_TRAPDOOR) == 15756);
    TRY(click_loc_at(HAM_TRAPDOOR, ham_td_tile, 1, -1, 1, "climb down hidden trapdoor"));
    CHECK("arrived in HAM Storerooms", ag()->p.x == 2568 && ag()->p.y == 5185);

    /* Agility 23 crack gate in HAM Storerooms. */
    world_agent_place(W, A, 2569, 5189, 0);
    step();
    TRY(click_loc_at(SR_CRACK, osrs_world_pack_tile(2569, 5190, 0), 1, -1, 0, "crack at Agility 22"));
    CHECK("crack blocked at Agility 22", ag()->p.y == 5189);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 23);
    TRY(click_loc_at(SR_CRACK, osrs_world_pack_tile(2569, 5190, 0), 1, -1, 0, "crack at Agility 23"));
    CHECK("squeezed through crack", ag()->p.y == 5190);

    /* Deal with all 5 storeroom guards and listen at the meeting room double doors -> arrested & jailed -> stage 5. */
    TRY(click_npc(SR_G1, 3, -1, "guard 1 warn"));
    TRY(click_npc(SR_G1, 3, -1, "guard 1 snipe"));
    TRY(click_npc(SR_G3, 3, -1, "guard 3 snipe"));
    TRY(click_npc(SR_G2, 3, -1, "guard 2 snipe"));
    TRY(choose("Now!"));
    TRY(click_npc(SR_G4, 3, -1, "guard 4 snipe"));
    TRY(click_npc(SR_G5, 3, -1, "guard 5 snipe"));
    TRY(click_loc_at(MEETING_DOOR, osrs_world_pack_tile(2571, 5204, 0), 1, -1, 1, "listen at meeting doors"));
    CHECK("DTTD stage 5 jailed", var_is(Q, 5) && ag()->p.x == 3184 && ag()->p.y == 9611);
    CHECK("Zanik corpse appeared outside HAM", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, ZANIK_CORPSE) == 15711);

    /* Talk to Jimmy, pick-lock jail door, inspect Zanik's corpse -> stage 6 + Zanik body. */
    TRY(talk(JIMMY, "talk Jimmy in jail"));
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 99);
    for (int i = 0; i < 16 && ag()->p.x >= 3183; i++)
        TRY(click_loc_at(JAIL_DOOR, osrs_world_pack_tile(3183, 9611, 0), 5, -1, 0, "pick-lock jail door"));
    CHECK("escaped HAM jail", ag()->p.x == 3182);
    TRY(click_loc_at(ZANIK_CORPSE, osrs_world_pack_tile(3161, 3245, 0), 1, -1, 1, "inspect Zanik corpse"));
    CHECK("DTTD stage 6 holding Zanik body", var_is(Q, 6) && slot_of(obj("dttd_dead_zanik")) >= 0);
    TRY(held_op("dttd_dead_zanik", 5, "refuse drop Zanik body"));
    CHECK("cannot drop Zanik body", slot_of(obj("dttd_dead_zanik")) >= 0);

    /* Juna in Chasm of Tears -> lay Zanik (stage 7) -> collect 20 tears -> revive Zanik (stage 8). */
    world_agent_place(W, A, 3251, 9517, 2);
    step();
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 1, -1, 0, "talk to Juna with Zanik"));
    TRY(choose("Yes."));
    CHECK("DTTD stage 7 inside Tears cavern", var_is(Q, 7) && ag()->p.x == 3256 && ag()->p.y == 9517);
    CHECK("Zanik revival loc visible at stage 7", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, JUNA_CORPSE) == 15709);
    TRY(click_loc_at(WEEPING_WALL, osrs_world_pack_tile(3258, 9514, 2), 1, -1, 1, "collect first 10 tears"));
    CHECK("still stage 7 after 10 tears", var_is(Q, 7));
    TRY(click_loc_at(WEEPING_WALL, osrs_world_pack_tile(3258, 9514, 2), 1, -1, 1, "collect 20 tears"));
    CHECK("DTTD stage 8 after Zanik revival", var_is(Q, 8) && ag()->p.x == 3251 && ag()->p.y == 9517);
    CHECK("Watermill trapdoor open at stage 8", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, MILL_TRAPDOOR) == 15753);
    CHECK("Watermill dwarf visible at stage 8", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, DWARF) == 4512);

    /* Watermill surface: dwarf, trapdoor refused without crate, hide Zanik in empty crate -> stage 9 -> descend -> stage 10. */
    TRY(talk(DWARF, "talk to watermill dwarf"));
    world_agent_place(W, A, 3230, 3285, 0);
    step();
    TRY(click_loc_at(MILL_TRAPDOOR, osrs_world_pack_tile(3230, 3286, 0), 1, -1, 0, "trapdoor without crate"));
    CHECK("trapdoor refused without crate", var_is(Q, 8) && ag()->p.y == 3285);
    TRY(click_loc_at(MILL_OPEN_CRATE, osrs_world_pack_tile(3223, 3286, 0), 1, -1, 1, "hide Zanik in shipment crate"));
    TRY(choose("I don't know, what are you thinking?"));
    TRY(choose("Good idea."));
    CHECK("DTTD stage 9 holding crate with Zanik", var_is(Q, 9) && slot_of(obj("dttd_zanik_crate")) >= 0);
    world_agent_place(W, A, 3230, 3285, 0);
    step();
    TRY(click_loc_at(MILL_TRAPDOOR, osrs_world_pack_tile(3230, 3286, 0), 1, -1, 0, "descend watermill trapdoor"));
    CHECK("DTTD stage 10 in quest watermill cellar", var_is(Q, 10) && ag()->p.x == 2023 && ag()->p.y == 5087);

    /* Enter west boss room -> Sigmund + 3 HAM Guards spawn; test prayer immunity while guards live, kill 3 guards, then kill Sigmund. */
    world_agent_place(W, A, 2017, 5089, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(2014, 5089, 0), .click = WORLD_CLICK_WALK};
    TRY(act("confront Sigmund"));
    CHECK("Sigmund and guards spawned", owned_of(SIG_MELEE) != WORLD_NONE32 && owned_of(MILL_GUARD) != WORLD_NONE32);

    /* Test Sigmund's prayer switching & immunity while guards live. */
    uint32_t sig_i = owned_of(SIG_MELEE);
    CHECK("Sigmund blocks melee while guards live", world_quest_hit(W, A, sig_i, OSRS_QUEST_HIT_MELEE, 0) == 1);
    CHECK("Sigmund blocks magic and switches prayer", world_quest_hit(W, A, sig_i, OSRS_QUEST_HIT_MAGIC, 0) == 1 &&
          world_npc_type(W, sig_i) == SIG_MAGIC);
    CHECK("Sigmund blocks ranged and switches prayer", world_quest_hit(W, A, sig_i, OSRS_QUEST_HIT_RANGED, 0) == 1 &&
          world_npc_type(W, sig_i) == SIG_RANGED);

    /* Kill all 3 H.A.M. Guards -> Sigmund switches to Protect from Missiles (SIG_VS_ZANIK). */
    for (int g = 0; g < 3; g++) TRY(kill_owned(MILL_GUARD, "kill watermill HAM guard"));
    CHECK("Sigmund switched to Protect from Missiles", owned_of(SIG_VS_ZANIK) != WORLD_NONE32);

    /* Test Protect from Missiles blocks ranged while melee and magic hit cleanly, then defeat Sigmund -> stage 11. */
    uint32_t sig2 = owned_of(SIG_VS_ZANIK);
    CHECK("Sigmund blocks ranged with Protect from Missiles", world_quest_hit(W, A, sig2, OSRS_QUEST_HIT_RANGED, 0) == 1);
    CHECK("Sigmund vulnerable to melee", world_quest_hit(W, A, sig2, OSRS_QUEST_HIT_MELEE, 0) == 0);
    CHECK("Sigmund vulnerable to magic", world_quest_hit(W, A, sig2, OSRS_QUEST_HIT_MAGIC, 0) == 0);
    TRY(kill_owned(SIG_VS_ZANIK, "defeat Sigmund"));
    CHECK("DTTD stage 11 after defeating Sigmund", var_is(Q, 11));

    /* Smash drilling machine -> stage 12 in main cellar; unblock southern tunnel -> Dorgesh-Kaan council -> complete! */
    TRY(click_loc_at(DRILL_MACHINE, osrs_world_pack_tile(1997, 5087, 0), 1, -1, 1, "smash drilling machine"));
    CHECK("DTTD stage 12 in main watermill cellar", var_is(Q, 12) && ag()->p.x == 3217 && ag()->p.y == 9695);

    osrs_obj_inv_clear(&ag()->inv);
    Snapshot s = snap(Q);
    world_agent_place(W, A, 3245, 9662, 0);
    step();
    TRY(click_loc_at(TUNNEL_MILL, osrs_world_pack_tile(3245, 9661, 0), 1, -1, 0, "unblock watermill tunnel"));
    check_done("death to the dorgeshuun", Q, &s);
    CHECK("dorgesh_kaan unlocked", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DORGESH_KAAN));
    CHECK("Zanik gave lit torch when no light held", slot_of(obj("torch_lit")) >= 0);
    CHECK("Mistag upgraded to 3ops (Watermill)", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, MISTAG) == 7299);
    CHECK("Kazgar upgraded to 3ops (Watermill)", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, KAZGAR) == 7301);
    CHECK("Dartog appeared in watermill tunnel", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, DARTOG) == 997);
    CHECK("Zanik appeared in Dorgesh-Kaan", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, ZANIK_CITY) == 2318);

    /* Post-quest: open Dorgesh-Kaan door, talk to Ur-tag & Zanik, Watermill guides & tunnel, HAM Storerooms pickpocket + chests. */
    world_agent_place(W, A, 3317, 9602, 0);
    step();
    TRY(click_loc_at(CITY_DOOR, osrs_world_pack_tile(3317, 9601, 0), 1, -1, 0, "enter Dorgesh-Kaan"));
    CHECK("entered Dorgesh-Kaan", ag()->p.x == 2747 && ag()->p.y == 5374);
    TRY(talk(URTAG, "talk Ur-tag post-quest"));
    TRY(talk(ZANIK_CITY, "talk Zanik in Dorgesh-Kaan"));

    TRY(click_npc(MISTAG, 4, -1, "Mistag Watermill guide"));
    CHECK("Mistag guided to watermill tunnel", ag()->p.x == 3245 && ag()->p.y == 9648);
    TRY(click_loc_at(TUNNEL_MINE, osrs_world_pack_tile(3245, 9649, 0), 1, -1, 0, "squeeze into watermill cellar"));
    CHECK("squeezed to watermill cellar", ag()->p.x == 3245 && ag()->p.y == 9662);
    TRY(click_loc_at(TUNNEL_MILL, osrs_world_pack_tile(3245, 9661, 0), 1, -1, 0, "squeeze back to tunnel"));
    CHECK("squeezed back to Dartog tunnel", ag()->p.x == 3245 && ag()->p.y == 9648);
    TRY(click_npc(DARTOG, 3, -1, "Dartog Mines guide"));
    CHECK("Dartog guided to mines", ag()->p.x == 3313 && ag()->p.y == 9613);
    TRY(click_npc(KAZGAR, 4, -1, "Kazgar Watermill guide"));
    CHECK("Kazgar guided to watermill tunnel", ag()->p.x == 3245 && ag()->p.y == 9648);
    TRY(click_npc(DARTOG, 4, -1, "Dartog Cellar guide"));
    CHECK("Dartog guided to cellar", ag()->p.x == 3232 && ag()->p.y == 9610);

    /* Post-quest H.A.M. Store Rooms: pickpocket guards for keys + open all 4 Small chest types. */
    osrs_obj_inv_clear(&ag()->inv);
    uint32_t thv_xp0 = ag()->p.xp_tenths[OSRS_SKILL_THIEVING];
    int got_key = 0;
    for (int k = 0; k < 40 && !got_key; k++) {
        TRY(click_npc(SR_G1, 1, -1, "pickpocket HAM storeroom guard"));
        got_key = slot_of(obj("dttd_key_1")) >= 0 || slot_of(obj("dttd_key_2")) >= 0 ||
                  slot_of(obj("dttd_key_3")) >= 0 || slot_of(obj("dttd_key_4")) >= 0;
    }
    CHECK("HAM storeroom pickpocket awards XP and keys", ag()->p.xp_tenths[OSRS_SKILL_THIEVING] > thv_xp0 && got_key);

    osrs_obj_inv_clear(&ag()->inv);
    give("dttd_key_1", 1);
    give("dttd_key_2", 1);
    give("dttd_key_3", 1);
    give("dttd_key_4", 1);
    TRY(click_loc_at(CHEST_STEEL, osrs_world_pack_tile(2573, 5193, 0), 1, -1, 1, "open steel chest"));
    TRY(click_loc_at(CHEST_BRONZE, osrs_world_pack_tile(2570, 5192, 0), 1, -1, 1, "open bronze chest"));
    TRY(click_loc_at(CHEST_SILVER, osrs_world_pack_tile(2569, 5199, 0), 1, -1, 1, "open silver chest"));
    TRY(click_loc_at(CHEST_IRON, osrs_world_pack_tile(2573, 5198, 0), 1, -1, 1, "open iron chest"));
    CHECK("all 4 HAM storeroom keys consumed for loot",
          slot_of(obj("dttd_key_1")) < 0 && slot_of(obj("dttd_key_2")) < 0 &&
          slot_of(obj("dttd_key_3")) < 0 && slot_of(obj("dttd_key_4")) < 0);
    TRY(click_loc_at(SR_LADDER, osrs_world_pack_tile(2567, 5185, 0), 1, -1, 1, "climb up HAM storeroom ladder"));
    CHECK("climbed out of HAM storerooms", ag()->p.x == 3166 && ag()->p.y == 9623);
    return 1;
}

static int roving_elves(void) {
    enum { ISLWYN = 890, MOSS_GUARDIAN = 891, ELUNED = 1116, ILFEEN = 4003, FIRE_REMAINS = 5252 };
    const int Q = OSRS_QUEST_ROVINGELVES;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 70);
    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 70);
    world_skill_set_level(&ag()->p, OSRS_SKILL_DEFENCE, 70);
    world_skill_set_level(&ag()->p, OSRS_SKILL_PRAYER, 70);

    /* Prerequisite refusal before Regicide is done. */
    TRY(talk(ISLWYN, "talk to Islwyn before Regicide"));
    CHECK("Islwyn refuses before Regicide", var_is(Q, 0));
    TRY(talk(ELUNED, "talk to Eluned before Regicide"));
    CHECK("Eluned refuses before Regicide", var_is(Q, 0));

    /* Crystal bow/shield wear gate before Roving Elves is done. */
    give("crystal_bow_2500", 1);
    give("crystal_shield_2500", 1);
    TRY(held_op("crystal_bow_2500", 2, "wield crystal bow before quest"));
    CHECK("crystal bow blocked before quest", ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && ag()->message == WORLD_MSG_QUEST_REQUIRED);
    TRY(held_op("crystal_shield_2500", 2, "wield crystal shield before quest"));
    CHECK("crystal shield blocked before quest", ag()->worn.obj[OSRS_WEARPOS_LEFT_HAND] == OSRS_OBJ_NONE && ag()->message == WORLD_MSG_QUEST_REQUIRED);
    drop_all("crystal_bow_2500");
    drop_all("crystal_shield_2500");

    /* Fire remains in Isafdar. */
    TRY(op_loc(FIRE_REMAINS, 1, 1, "search fire remains"));

    /* Grant Regicide (Waterfall Quest already completed on agent 2). */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_REGICIDE].progress, OSRS_QUEST_DEFS[OSRS_QUEST_REGICIDE].endstate);
    CHECK("prereqs done", osrs_quest_status(ag()->quest, OSRS_QUEST_REGICIDE) == OSRS_QUEST_DONE &&
                          osrs_quest_status(ag()->quest, OSRS_QUEST_WATERFALL) == OSRS_QUEST_DONE);

    /* Start quest with Islwyn, then talk to Eluned. */
    TRY(talk(ISLWYN, "talk to Islwyn to start"));
    TRY(choose("Yes."));
    CHECK("Roving Elves started (stage 1)", var_is(Q, 1));
    TRY(talk(ILFEEN, "talk to Ilfeen during quest"));
    TRY(talk(ELUNED, "talk to Eluned for ritual"));
    CHECK("Eluned gave instructions (stage 2)", var_is(Q, 2));

    /* Moss Guardian fight style is melee, and melee-miss triggers magic fallback bypassing Protect from Magic. */
    uint32_t mg = spawn_of(MOSS_GUARDIAN);
    const OsrsNpcDef* mgd = &OSRS_NPC_DEFS[W->combat.npc[mg].def];
    CHECK("Moss Guardian uses melee style", world_npc_fight_style(W, &W->npcs[mg], ag(), mgd) == ATTACK_STYLE_MELEE);
    int saw_melee_block = 0, saw_magic_pierce = 0;
    world_agent_place(W, A, W->npcs[mg].x - 1, W->npcs[mg].y, W->npcs[mg].plane);
    step();
    ag()->c.prayers_on = (1u << PRAYER_PROTECT_MELEE) | (1u << PRAYER_PROTECT_MAGIC);
    for (int tries = 0; tries < 200 && (!saw_melee_block || !saw_magic_pierce); tries++) {
        ag()->c.in_n = 0;
        ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
        world_npc_attack(W, mg, A, ATTACK_STYLE_MELEE);
        if (ag()->c.in_n == 1) {
            if (ag()->c.q->in[0].style == ATTACK_STYLE_MELEE && ag()->c.q->in[0].damage == 0) saw_melee_block = 1;
            if (ag()->c.q->in[0].style == ATTACK_STYLE_MAGIC && ag()->c.q->in[0].damage > 0) saw_magic_pierce = 1;
        }
        step();
    }
    ag()->c.prayers_on = 0;
    ag()->c.in_n = 0;
    CHECK("Moss Guardian melee blocked + magic fallback pierces Protect Magic", saw_melee_block && saw_magic_pierce);

    /* Kill Moss Guardian -> drops consecration seed, stage 3. */
    TRY(kill_npc(MOSS_GUARDIAN, "kill Moss Guardian"));
    CHECK("Moss Guardian killed (stage 3)", var_is(Q, 3));
    TRY(take("roving_old_consecration_seed", "pick up consecration seed"));
    CHECK("unenchanted consecration seed held", slot_of(obj("roving_old_consecration_seed")) >= 0);

    /* Eluned enchants consecration seed -> stage 4. */
    TRY(talk(ELUNED, "Eluned enchants seed"));
    CHECK("enchanted seed received (stage 4)", var_is(Q, 4) && slot_of(obj("roving_new_consecration_seed")) >= 0 &&
                                               slot_of(obj("roving_old_consecration_seed")) < 0);

    /* Lost enchanted seed recovery from Eluned. */
    drop_all("roving_new_consecration_seed");
    TRY(talk(ELUNED, "recover lost enchanted seed"));
    CHECK("enchanted seed recovered", slot_of(obj("roving_new_consecration_seed")) >= 0);

    /* Planting refused without spade and outside chalice room. */
    world_agent_place(W, A, 2602, 9910, 0);
    step();
    TRY(held_op("roving_new_consecration_seed", 1, "plant without spade"));
    CHECK("plant without spade refused", var_is(Q, 4) && slot_of(obj("roving_new_consecration_seed")) >= 0);
    give("spade", 1);
    world_agent_place(W, A, 2550, 3450, 0);
    step();
    TRY(held_op("roving_new_consecration_seed", 1, "plant outside chalice room"));
    CHECK("plant outside chalice room refused", var_is(Q, 4) && slot_of(obj("roving_new_consecration_seed")) >= 0);

    /* Plant in raised chalice room -> stage 5. */
    world_agent_place(W, A, 2602, 9910, 0);
    step();
    TRY(held_op("roving_new_consecration_seed", 1, "plant seed in chalice room"));
    CHECK("seed planted (stage 5)", var_is(Q, 5) && slot_of(obj("roving_new_consecration_seed")) < 0);

    /* Complete quest with Islwyn -> choose Crystal bow, +1 QP, +10,000 Strength XP, multinpc views updated. */
    Snapshot before = snap(Q);
    TRY(talk(ISLWYN, "complete Roving Elves with Islwyn"));
    TRY(choose("Shields are for wimps! Give me the bow!"));
    check_done("roving elves", Q, &before);
    CHECK("crystal bow rewarded", slot_of(obj("crystal_bow_2500")) >= 0);
    CHECK("Islwyn and Eluned multinpc views upgraded",
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, ISLWYN) == 8675 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, ELUNED) == 8767);

    /* Wield Crystal bow after quest succeeds. */
    TRY(equip("crystal_bow_2500", 1));
    TRY(equip("crystal_bow_2500", 0));

    /* Post-quest Islwyn Trade op: buy Crystal shield for 750,000 coins and wield it. */
    give("coins", 750000);
    TRY(click_npc(ISLWYN, 3, -1, "trade Islwyn"));
    TRY(choose("I'd like to buy a shield."));
    TRY(choose("Here's 750,000 coins."));
    CHECK("bought crystal shield from Islwyn", slot_of(obj("crystal_shield_2500")) >= 0 && !w_inv_count(W, A, obj("coins")));
    TRY(equip("crystal_shield_2500", 1));
    TRY(equip("crystal_shield_2500", 0));

    /* Revert crystal bow to crystal weapon seed. */
    TRY(held_op("crystal_bow_2500", 4, "revert crystal bow"));
    TRY(choose("Yes."));
    CHECK("reverted bow to crystal weapon seed", slot_of(obj("crystal_seed_old")) >= 0 && slot_of(obj("crystal_bow_2500")) < 0);

    /* Post-quest Ilfeen: get book when no seed, then enchant across 5-tier sliding scale. */
    drop_all("crystal_seed_old");
    TRY(talk(ILFEEN, "talk to Ilfeen for book"));
    TRY(choose("That sounds great."));
    CHECK("Ilfeen gave Crystal singing for beginners", slot_of(obj("roving_crystal_book")) >= 0);
    TRY(held_op("roving_crystal_book", 1, "read Crystal singing for beginners"));

    static const uint32_t bow_cost[5] = {900000, 720000, 540000, 360000, 180000};
    for (int k = 0; k < 5; k++) {
        give("crystal_seed_old", 1);
        give("coins", bow_cost[k]);
        if (k < 4) {
            TRY(talk(ILFEEN, "Ilfeen enchant via talk"));
        } else {
            CHECK("Ilfeen Enchant op unlocked at 4 chants", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, ILFEEN) == 8769);
            TRY(click_npc(ILFEEN, 3, -1, "Ilfeen Enchant op"));
        }
        TRY(choose("How much is the bow?"));
        TRY(choose("I'll take it."));
        CHECK("Ilfeen chanted crystal bow at tier price", slot_of(obj("crystal_bow_2500")) >= 0 && !w_inv_count(W, A, obj("coins")));
        drop_all("crystal_bow_2500");
    }

    /* Post-quest Eluned: enchant crystal teleport seed across 5-tier sliding scale via Enchant op. */
    static const uint32_t tp_cost[5] = {750, 600, 450, 300, 150};
    static const char* const tp_opt[5] = {"Yes - 750 coins.", "Yes - 600 coins.", "Yes - 450 coins.", "Yes - 300 coins.", "Yes - 150 coins."};
    for (int k = 0; k < 5; k++) {
        give("elf_crystal_tiny", 1);
        give("coins", tp_cost[k]);
        TRY(click_npc(ELUNED, 3, -1, "Eluned Enchant op"));
        TRY(choose(tp_opt[k]));
        CHECK("Eluned chanted teleport crystal at tier price", slot_of(obj("mourning_teleport_crystal_4")) >= 0 && !w_inv_count(W, A, obj("coins")));
        drop_all("mourning_teleport_crystal_4");
    }
    return 1;
}

static const char* myreque_quiz_answer(uint16_t node) {
    const char* title = OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[node]];
    if (!strcmp(title, "Name the only female member of the Myreque.")) return "Sani Piliu.";
    if (!strcmp(title, "Who is the youngest member of the Myreque?")) return "Ivan Strom.";
    if (!strcmp(title, "Who is the leader of the Myreque in Mort Myre?")) return "Veliaf Hurtz.";
    if (!strcmp(title, "Which member of the Myreque was originally a scholar?")) return "Polmafi Ferdygris.";
    if (!strcmp(title, "What is the name of the boatman who helps the Myreque?")) return "Cyreg Paddlehorn.";
    if (!strcmp(title, "What vampyre family rules over Morytania?")) return "Drakan.";
    return NULL;
}

static int in_search_of_the_myreque(void) {
    enum {
        Q = OSRS_QUEST_INSEARCHOFTHEMYREQUE,
        VANSTROM_MULTI = 6269, VANSTROM_VIEW = 5056, STRANGER_VIEW = 5055,
        CYREG = 5046, CURPILE = 8295, VELIAF = 9620, SANI = 8296, HAROLD = 9803,
        RADIGAD = 9626, POLMAFI = 9628, IVAN = 9630, HELLHOUND = 5054,
        BOAT_MORTTON = 6969, BOAT_HOLLOWS = 6970,
        BRIDGE_TREE = 5003, TREE_1OP = 26248, TREE_2OPS = 26249, BRIDGE_RUNG = 5002,
        DOORS_IN = 5060, DOORS_OUT = 5056, CAVE = 5046,
        FALSE_WALL = 5052, LADDER = 5054, TRAPDOOR = 5055,
    };
    uint32_t south_tree = osrs_world_pack_tile(3502, 3426, 0), north_tree = osrs_world_pack_tile(3502, 3431, 0),
             rung1 = osrs_world_pack_tile(3502, 3428, 0), rung2 = osrs_world_pack_tile(3502, 3429, 0),
             rung3 = osrs_world_pack_tile(3502, 3430, 0),
             cave_in = osrs_world_pack_tile(3492, 9823, 0), cave_out = osrs_world_pack_tile(3505, 9831, 0);
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);

    /* Start gate: Nature Spirit + Agility 25 required. */
    CHECK("Vanstrom multinpc starts as Vanstrom Klause", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, VANSTROM_MULTI) == VANSTROM_VIEW);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 24);
    TRY(talk_from(VANSTROM_MULTI, 3503, 3476, 0, "Vanstrom before Nature Spirit"));
    CHECK("cannot start without Nature Spirit", var_is(Q, 0));
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_NATURESPIRIT].progress, OSRS_QUEST_DEFS[OSRS_QUEST_NATURESPIRIT].endstate);
    TRY(talk_from(VANSTROM_MULTI, 3503, 3476, 0, "Vanstrom at 24 Agility"));
    CHECK("cannot start at 24 Agility", var_is(Q, 0));
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 25);
    TRY(talk_from(VANSTROM_MULTI, 3503, 3476, 0, "start quest with Vanstrom"));
    TRY(choose("Yes."));
    TRY(choose("I'd better be off."));
    CHECK("started In Search of the Myreque, progress 5", var_is(Q, 5));

    /* Boat blocked before giving Cyreg planks. */
    TRY(op_loc(BOAT_MORTTON, 1, 1, "board boat before persuading Cyreg"));
    CHECK("boat refused before progress 20", ag()->p.y < 3300);

    /* Cyreg requires all 6 steel weapons held. */
    TRY(talk(CYREG, "Cyreg without weapons"));
    CHECK("Cyreg refuses without weapons", var_is(Q, 5));
    give("steel_longsword", 1);
    give("steel_sword", 2);
    give("steel_dagger", 1);
    give("steel_mace", 1);
    give("steel_warhammer", 1);
    TRY(talk(CYREG, "persuade Cyreg"));
    CHECK("Cyreg refused delivery, progress 10", var_is(Q, 10));
    TRY(choose("Well, I guess they'll just die without weapons."));
    TRY(choose("Resourceful enough to get their own steel weapons?"));
    TRY(choose("If you don't tell me, their deaths are on your head!"));
    TRY(choose("What kind of a man are you to say that you don't care?"));
    CHECK("Cyreg persuaded but needs druid pouch, progress 15", var_is(Q, 15));

    /* Cyreg requires 5-charge druid pouch and takes 3 planks. */
    give("druid_pouch", 5);
    give("woodplank", 6);
    TRY(talk(CYREG, "give Cyreg 3 planks"));
    TRY(choose("Here are some planks for you."));
    CHECK("Cyreg took 3 planks, progress 20", var_is(Q, 20) && w_inv_count(W, A, obj("woodplank")) == 3);

    /* Board Swamp Boaty to the Hollows (10 coins), back to Mort'ton, and free with Ring of Charos(a). */
    give("coins", 10);
    TRY(op_loc(BOAT_MORTTON, 1, 1, "board Swamp Boaty"));
    TRY(choose("Yes. I'll pay the ten gold."));
    CHECK("arrived at the Hollows, progress 25, paid 10 gp",
          var_is(Q, 25) && ag()->p.x == 3498 && ag()->p.y == 3380 && w_inv_count(W, A, obj("coins")) == 0);
    TRY(op_loc(BOAT_HOLLOWS, 1, 1, "sail back to Mort'ton"));
    CHECK("returned to Mort'ton", ag()->p.x == 3522 && ag()->p.y == 3285);
    give("ring_of_charos_unlocked", 1);
    IN[A] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)slot_of(obj("ring_of_charos_unlocked")), .inv_iop = 2};
    TRY(act("wear Ring of Charos(a)"));
    TRY(op_loc(BOAT_MORTTON, 2, 1, "Quick-board free with Ring of Charos(a)"));
    CHECK("Quick-boarded free to the Hollows", ag()->p.x == 3498 && ag()->p.y == 3380);

    /* Rope bridge: north tree blocked before rung 3 repaired; south tree climbs onto landing; repair 3 rungs. */
    uint16_t tree_def = find_loc(BRIDGE_TREE, south_tree).def;
    CHECK("bridge tree starts as 1-op", W->s->loc_def_cache_id[world_loc_view(W, ag(), tree_def)] == TREE_1OP);
    world_agent_place(W, A, 3502, 3432, 0);
    step();
    TRY(click_loc_at(BRIDGE_TREE, north_tree, 2, -1, 0, "north tree blocked before rung 3"));
    CHECK("north tree refused while rung 3 broken", ag()->p.y == 3432);
    world_agent_place(W, A, 3502, 3425, 0);
    step();
    TRY(click_loc_at(BRIDGE_TREE, south_tree, 2, -1, 0, "climb south tree onto bridge"));
    CHECK("climbed onto bridge landing", ag()->p.x == 3502 && ag()->p.y == 3427);
    TRY(click_loc_at(BRIDGE_RUNG, rung1, 1, -1, 0, "rung 1 fails without nails/hammer"));
    CHECK("rung 1 not fixed without materials", ag()->p.y == 3427);
    give("nails", 225);
    give("hammer", 1);
    TRY(click_loc_at(BRIDGE_RUNG, rung1, 1, -1, 0, "repair rung 1"));
    CHECK("rung 1 fixed", ag()->p.y == 3428 && w_inv_count(W, A, obj("woodplank")) == 2 && w_inv_count(W, A, obj("nails")) == 150);
    TRY(click_loc_at(BRIDGE_RUNG, rung2, 1, -1, 0, "repair rung 2"));
    CHECK("rung 2 fixed", ag()->p.y == 3429 && w_inv_count(W, A, obj("woodplank")) == 1 && w_inv_count(W, A, obj("nails")) == 75);
    TRY(click_loc_at(BRIDGE_RUNG, rung3, 1, -1, 0, "repair rung 3"));
    CHECK("rung 3 fixed, tree switched to 2-op Cross-bridge",
          ag()->p.y == 3430 && w_inv_count(W, A, obj("woodplank")) == 0 && w_inv_count(W, A, obj("nails")) == 0 &&
              W->s->loc_def_cache_id[world_loc_view(W, ag(), tree_def)] == TREE_2OPS);
    TRY(click_loc_at(BRIDGE_TREE, north_tree, 2, -1, 0, "climb down north tree"));
    CHECK("landed on north bank", ag()->p.x == 3502 && ag()->p.y == 3432);
    TRY(click_loc_at(BRIDGE_TREE, north_tree, 1, -1, 0, "Cross-bridge south"));
    CHECK("Cross-bridge crossed south", ag()->p.x == 3502 && ag()->p.y == 3425);
    TRY(click_loc_at(BRIDGE_TREE, south_tree, 1, -1, 0, "Cross-bridge north"));
    CHECK("Cross-bridge crossed north", ag()->p.x == 3502 && ag()->p.y == 3432);

    /* Wooden doors locked before passing Curpile's quiz. */
    TRY(op_loc(DOORS_IN, 1, 1, "doors locked before Curpile"));
    CHECK("hillside doors locked before progress 55", ag()->p.y < 9000);

    /* Curpile Fyod: defiance hits for 3; failing quiz knocks out to Mort'ton; passing unlocks doors. */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    int hp0 = ag()->p.current[OSRS_SKILL_HITPOINTS];
    TRY(talk(CURPILE, "defy Curpile"));
    TRY(choose("I don't have to answer to you!"));
    CHECK("Curpile punched for 3 damage", ag()->p.current[OSRS_SKILL_HITPOINTS] == hp0 - 3);
    TRY(talk(CURPILE, "fail Curpile quiz"));
    TRY(choose("I've come to help the Myreque. I've brought weapons."));
    CHECK("quiz started, progress 52", var_is(Q, 52));
    for (int q = 0; q < 3; q++) TRY(choose("I don't know."));
    CHECK("failed quiz knocked out to Mort'ton", var_is(Q, 52) && ag()->p.x == 3522 && ag()->p.y == 3285);
    TRY(talk(CURPILE, "pass Curpile quiz"));
    for (int q = 0; q < 3; q++) {
        const char* ans = myreque_quiz_answer(dialog());
        CHECK("recognized quiz question", ans != NULL);
        TRY(choose(ans));
    }
    CHECK("Curpile quiz passed, progress 55", var_is(Q, 55));

    /* Enter wooden doors -> underground caverns -> hideout cave -> meet Veliaf and all 5 members. */
    TRY(op_loc(DOORS_IN, 1, 1, "enter wooden doors"));
    CHECK("entered caverns, progress 60", var_is(Q, 60) && ag()->p.x == 3500 && ag()->p.y == 9811);
    TRY(click_loc_at(CAVE, cave_in, 1, -1, 1, "enter hideout cave"));
    CHECK("entered hideout", ag()->p.x == 3505 && ag()->p.y == 9832);
    TRY(talk(SANI, "talk to Sani before Veliaf"));
    CHECK("Sani defers to Veliaf", var_is(Q, 60));
    TRY(talk(VELIAF, "meet Veliaf"));
    CHECK("met Veliaf, progress 65", var_is(Q, 65));
    TRY(talk(VELIAF, "Veliaf waits before all 5 met"));
    CHECK("Veliaf still at progress 65", var_is(Q, 65));
    TRY(talk(HAROLD, "meet Harold"));
    TRY(choose("I'll be back later."));
    TRY(talk(SANI, "meet Sani"));
    TRY(choose("I'll be back later."));
    TRY(talk(RADIGAD, "meet Radigad"));
    TRY(choose("I'll be back later."));
    TRY(talk(POLMAFI, "meet Polmafi"));
    TRY(choose("I'll be back later."));
    TRY(talk(IVAN, "meet Ivan"));
    TRY(choose("I'll be back later."));

    /* Hand over weapons -> Vanstrom ambush -> Sani & Harold hidden, Vanstrom -> Stranger, Skeleton Hellhound spawned. */
    TRY(talk(VELIAF, "deliver weapons to Veliaf"));
    TRY(choose("Let's talk about the weapons."));
    CHECK("weapons delivered, ambush done, progress 80, hound spawned",
          var_is(Q, 80) && owned_of(HELLHOUND) != WORLD_NONE32 && slot_of(obj("steel_longsword")) < 0 &&
              slot_of(obj("steel_sword")) < 0 && slot_of(obj("steel_dagger")) < 0 &&
              slot_of(obj("steel_mace")) < 0 && slot_of(obj("steel_warhammer")) < 0);
    CHECK("Sani and Harold hidden at progress 80",
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SANI) == OSRS_QUEST_NONE &&
              world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, HAROLD) == OSRS_QUEST_NONE);
    CHECK("Canifis tavern multinpc switched to Stranger",
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, VANSTROM_MULTI) == STRANGER_VIEW);

    /* Leaving hideout despawns Skeleton Hellhound; re-entering respawns it. */
    TRY(click_loc_at(CAVE, cave_out, 1, -1, 1, "exit hideout during hound fight"));
    CHECK("hound despawned on exit", ag()->p.x == 3492 && ag()->p.y == 9824 && owned_of(HELLHOUND) == WORLD_NONE32);
    TRY(click_loc_at(CAVE, cave_in, 1, -1, 1, "re-enter hideout"));
    CHECK("hound respawned on re-entry", owned_of(HELLHOUND) != WORLD_NONE32);
    TRY(kill_owned(HELLHOUND, "kill Skeleton Hellhound"));
    CHECK("Skeleton Hellhound slain, progress 85", var_is(Q, 85));

    /* Secret wall inactive before Veliaf reveals it. */
    world_agent_place(W, A, 3480, 9836, 0);
    step();
    TRY(op_loc(FALSE_WALL, 1, 0, "secret wall before Veliaf"));
    CHECK("secret wall closed before progress 90", ag()->p.y == 9836);

    /* Veliaf reveals shortcut -> search wall -> climb ladder -> talk to Stranger -> quest complete! */
    TRY(talk(VELIAF, "talk to Veliaf after hellhound"));
    TRY(choose("Okay, thanks."));
    CHECK("Veliaf revealed way out, progress 90", var_is(Q, 90));
    world_agent_place(W, A, 3480, 9836, 0);
    step();
    TRY(op_loc(FALSE_WALL, 1, 0, "search secret wall into basement"));
    CHECK("entered inn basement, progress 95", var_is(Q, 95) && ag()->p.x == 3480 && ag()->p.y == 9837);
    TRY(op_loc(LADDER, 1, 1, "climb ladder to Canifis"));
    CHECK("emerged south of Hair of the Dog, progress 97", var_is(Q, 97) && ag()->p.x == 3495 && ag()->p.y == 3465);
    TRY(op_loc(TRAPDOOR, 1, 1, "trapdoor still locked before talking to Stranger"));
    CHECK("trapdoor locked before completion", ag()->p.y < 9000);

    Snapshot before = snap(Q);
    TRY(talk_from(VANSTROM_MULTI, 3503, 3476, 0, "talk to Stranger in Hair of the Dog"));
    check_done("in search of the myreque", Q, &before);

    /* Post-quest shortcut: trapdoor -> basement -> secret wall south -> underground doors -> Hollows. */
    TRY(op_loc(TRAPDOOR, 1, 1, "open Canifis trapdoor post-quest"));
    CHECK("trapdoor opens to inn basement", ag()->p.x == 3477 && ag()->p.y == 9845);
    world_agent_place(W, A, 3480, 9837, 0);
    step();
    TRY(op_loc(FALSE_WALL, 1, 0, "search secret wall south into caverns"));
    CHECK("secret wall exits to caverns", ag()->p.x == 3480 && ag()->p.y == 9836);
    TRY(op_loc(DOORS_OUT, 1, 1, "exit underground wooden doors"));
    CHECK("underground doors exit to Hollows", ag()->p.x == 3509 && ag()->p.y == 3449);
    return 1;
}

static int the_golem(void) {
    enum {
        Q = OSRS_QUEST_GOLEM,
        GOLEM = 6277, GOLEM_BROKEN = 5134, GOLEM_DAMAGED = 5135, GOLEM_FIXED = 5136,
        ELISSA = 5138, CURATOR = 5214, PHOENIX = 5137,
        RUG_SHANTAY = 17, RUG_UZER = 21, RUG_VIEW = 20,
        STAIRS_DOWN = 6373, STAIRS_UP = 6372, MUSHROOMS = 6311,
        BOOKCASE = 6292, DISPLAY_CASE = 24626,
        STAT_A = 6303, STAT_B = 6304, STAT_C = 6305, STAT_D = 6306,
        PORTAL_DOOR = 6310, PORTAL_SEALED = 6363, PORTAL_OPEN = 6364,
        PORTAL_EXIT = 6282, THRONE = 6300,
    };
    const uint32_t T_MUSH = osrs_world_pack_tile(3495, 3088, 0);
    const uint32_t T_CASE = osrs_world_pack_tile(3257, 3453, 1);
    const uint32_t T_STAT_A = osrs_world_pack_tile(2718, 4899, 0);
    const uint32_t T_STAT_B = osrs_world_pack_tile(2718, 4896, 0);
    const uint32_t T_STAT_C = osrs_world_pack_tile(2725, 4899, 0);
    const uint32_t T_STAT_D = osrs_world_pack_tile(2725, 4896, 0);
    const uint32_t T_THRONE = osrs_world_pack_tile(2719, 4913, 2);

    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 19);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 24);
    give("clay", 1);
    give("softclay", 4);
    give("vial_empty", 2);
    give("pestle_and_mortar", 1);
    give("papyrus", 1);
    give("chisel", 1);

    /* Multinpc starts broken; softclay before start rejected; clay rejected. */
    CHECK("golem starts broken (5134)", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, GOLEM) == GOLEM_BROKEN);
    CHECK("Uzer rug merchant hidden before quest", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, RUG_UZER) == OSRS_QUEST_NONE);
    TRY(click_npc(GOLEM, 0, slot_of(obj("softclay")), "softclay on golem before start"));
    CHECK("softclay before start not consumed", w_inv_count(W, A, obj("softclay")) == 4 && var_is(Q, 0));
    TRY(click_npc(GOLEM, 0, slot_of(obj("clay")), "unsoft clay on golem"));
    CHECK("clay not consumed", w_inv_count(W, A, obj("clay")) == 1);

    /* Decline then accept quest. */
    TRY(talk(GOLEM, "talk to broken golem (decline)"));
    TRY(choose("No."));
    CHECK("declining keeps progress 0", var_is(Q, 0));
    TRY(talk(GOLEM, "talk to broken golem (accept)"));
    TRY(choose("Yes."));
    CHECK("quest started, progress 1", var_is(Q, 1));

    /* Crafting 20 gate (boostable): 19 fails, 19 boosted to 20 succeeds! */
    TRY(click_npc(GOLEM, 0, slot_of(obj("softclay")), "softclay at 19 Crafting"));
    CHECK("19 Crafting blocked", w_inv_count(W, A, obj("softclay")) == 4);
    ag()->c.clocks.boost = 0;
    ag()->p.current[OSRS_SKILL_CRAFTING] = 20;
    TRY(click_npc(GOLEM, 0, slot_of(obj("softclay")), "softclay #1 (boosted 20)"));
    CHECK("clay 1: still broken view", w_inv_count(W, A, obj("softclay")) == 3 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, GOLEM) == GOLEM_BROKEN);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 20);
    TRY(click_npc(GOLEM, 0, slot_of(obj("softclay")), "softclay #2"));
    CHECK("clay 2: damaged view (5135)", w_inv_count(W, A, obj("softclay")) == 2 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, GOLEM) == GOLEM_DAMAGED);
    TRY(click_npc(GOLEM, 0, slot_of(obj("softclay")), "softclay #3"));
    CHECK("clay 3: still damaged view", w_inv_count(W, A, obj("softclay")) == 1 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, GOLEM) == GOLEM_DAMAGED);
    TRY(click_npc(GOLEM, 0, slot_of(obj("softclay")), "softclay #4"));
    CHECK("clay 4: fixed view (5136), progress 2", w_inv_count(W, A, obj("softclay")) == 0 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, GOLEM) == GOLEM_FIXED && var_is(Q, 2));

    /* Pick black mushrooms (2 for ink + Empty test), take letter, climb down stairs, take strange implement. */
    TRY(click_loc_at(MUSHROOMS, T_MUSH, 1, -1, 1, "pick black mushroom #1"));
    TRY(click_loc_at(MUSHROOMS, T_MUSH, 1, -1, 0, "pick black mushroom #2"));
    CHECK("2 black mushrooms held", w_inv_count(W, A, obj("golem_mushroom")) == 2);
    world_agent_place(W, A, 3479, 3091, 0);
    step();
    TRY(take("golem_letter", "take golem letter"));
    CHECK("golem letter held", slot_of(obj("golem_letter")) >= 0);
    TRY(held_op("golem_letter", 1, "read golem letter"));

    TRY(op_loc(STAIRS_DOWN, 1, 1, "climb down Uzer stairs"));
    CHECK("in Uzer basement", ag()->p.x == 2721 && ag()->p.y == 4886 && ag()->plane == 0);
    world_agent_place(W, A, 2714, 4913, 0);
    step();
    TRY(take("golem_golemkey", "take strange implement"));
    CHECK("strange implement held", slot_of(obj("golem_golemkey")) >= 0);
    TRY(op_loc(PORTAL_DOOR, 1, 1, "try sealed portal door"));
    CHECK("portal sealed before statuettes", ag()->plane == 0 && world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, PORTAL_DOOR) == PORTAL_SEALED);
    TRY(op_loc(STAIRS_UP, 1, 1, "climb up Uzer stairs"));
    CHECK("back on Uzer surface", ag()->p.x == 3491 && ag()->p.y == 3090 && ag()->plane == 0);

    /* Elissa -> Exam Centre bookcase -> read Varmen's notes -> Curator Haig Halen -> pickpocket key -> Display Case. */
    TRY(talk(ELISSA, "talk to Elissa about letter"));
    TRY(choose("I found a letter in the desert with your name on."));
    TRY(op_loc(BOOKCASE, 1, 1, "search Exam Centre bookcase"));
    CHECK("Varmen's notes held", slot_of(obj("golem_notes")) >= 0);

    /* Curator ignores Golem dialogue before Varmen's notes are read. */
    TRY(talk(CURATOR, "talk to Curator before reading notes"));
    CHECK("Curator ignored before reading notes", var_is(Q, 2));

    TRY(held_op("golem_notes", 1, "read Varmen's notes"));
    TRY(talk(ELISSA, "talk to Elissa after reading notes"));
    TRY(choose("Where is the statuette that Varmen took back from Uzer?"));

    TRY(talk(CURATOR, "talk to Curator about statuette"));
    TRY(choose("I'm looking for a statuette recovered from the city of Uzer."));
    TRY(choose("I want to open a portal to the lair of an elder-demon."));
    CHECK("Curator advances progress to 3", var_is(Q, 3));

    /* Pickpocket Curator: 24 Thieving fails, 25 succeeds. */
    TRY(click_npc(CURATOR, 3, -1, "pickpocket Curator at 24 Thieving"));
    CHECK("24 Thieving blocked on Curator", slot_of(obj("golem_statuettekey")) < 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 25);
    TRY(click_npc(CURATOR, 3, -1, "pickpocket Curator at 25 Thieving"));
    CHECK("display cabinet key stolen", slot_of(obj("golem_statuettekey")) >= 0);

    /* Study and open display case upstairs; verify lost-statuette recovery via Curator. */
    TRY(click_loc_at(DISPLAY_CASE, T_CASE, 1, -1, 1, "study display case"));
    TRY(click_loc_at(DISPLAY_CASE, T_CASE, 2, -1, 0, "open display case with key"));
    CHECK("statuette retrieved", slot_of(obj("golem_statuette")) >= 0);
    drop_all("golem_statuette");
    TRY(talk(CURATOR, "talk to Curator after losing statuette"));
    TRY(choose("I'm looking for a statuette recovered from the city of Uzer."));
    TRY(choose("Well, I, er, just want it."));
    TRY(click_loc_at(DISPLAY_CASE, T_CASE, 2, -1, 1, "re-open display case for statuette"));
    CHECK("statuette reclaimed after loss", slot_of(obj("golem_statuette")) >= 0);

    /* Return to Uzer basement, place statuette in alcove D, turn all 4 statuettes north. */
    TRY(op_loc(STAIRS_DOWN, 1, 1, "descend to Uzer basement again"));
    TRY(use_on_loc("golem_statuette", STAT_D, T_STAT_D, 1, "place statuette in alcove D"));
    CHECK("statuette placed, progress 4", slot_of(obj("golem_statuette")) < 0 && var_is(Q, 4));
    TRY(click_loc_at(STAT_A, T_STAT_A, 1, -1, 1, "turn statuette A north"));
    TRY(click_loc_at(STAT_B, T_STAT_B, 1, -1, 1, "turn statuette B north"));
    TRY(click_loc_at(STAT_C, T_STAT_C, 1, -1, 1, "turn statuette C south"));
    TRY(click_loc_at(STAT_C, T_STAT_C, 1, -1, 0, "turn statuette C back north"));
    TRY(click_loc_at(STAT_D, T_STAT_D, 1, -1, 1, "turn statuette D north"));
    CHECK("portal opened, progress 5", var_is(Q, 5) && world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, PORTAL_DOOR) == PORTAL_OPEN);

    /* Enter Thammaron's throne room (plane 2), test throne gems without/with hammer, exit portal. */
    TRY(op_loc(PORTAL_DOOR, 1, 1, "enter opened portal"));
    CHECK("in Thammaron's throne room, progress 6", ag()->p.x == 2720 && ag()->p.y == 4884 && ag()->plane == 2 && var_is(Q, 6));
    TRY(use_on_loc("chisel", THRONE, T_THRONE, 1, "chisel on throne without hammer"));
    CHECK("chisel without hammer gives no gems", w_inv_count(W, A, obj("ruby")) == 0);
    give("hammer", 1);
    TRY(use_on_loc("chisel", THRONE, T_THRONE, 0, "chisel+hammer on throne"));
    CHECK("6 throne gems received", w_inv_count(W, A, obj("ruby")) == 2 && w_inv_count(W, A, obj("emerald")) == 2 && w_inv_count(W, A, obj("sapphire")) == 2);
    TRY(op_loc(PORTAL_EXIT, 1, 1, "exit throne room portal"));
    CHECK("exited back to basement", ag()->p.x == 2721 && ag()->p.y == 4911 && ag()->plane == 0);
    TRY(op_loc(STAIRS_UP, 1, 1, "climb up to surface"));

    /* Tell golem demon is dead -> progress 7. */
    TRY(talk(GOLEM, "tell golem demon is dead"));
    CHECK("progress 7 after telling golem", var_is(Q, 7));

    /* Crush mushroom -> ink (test Empty on second), grab phoenix feather (26 XP), make pen, write program. */
    TRY(use_held("pestle_and_mortar", "golem_mushroom", "crush mushroom #1"));
    TRY(use_held("pestle_and_mortar", "golem_mushroom", "crush mushroom #2"));
    CHECK("2 black dye held", w_inv_count(W, A, obj("golem_ink")) == 2);
    TRY(held_op("golem_ink", 4, "empty extra black dye"));
    CHECK("emptying black dye returns vial", w_inv_count(W, A, obj("golem_ink")) == 1 && w_inv_count(W, A, obj("vial_empty")) == 1);

    uint32_t thiev_before = ag()->p.xp_tenths[OSRS_SKILL_THIEVING];
    for (int tries = 0; tries < 30 && slot_of(obj("golem_phoenixfeather")) < 0; tries++) {
        ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
        TRY(click_npc(PHOENIX, 3, -1, "grab phoenix feather"));
    }
    CHECK("phoenix feather grabbed (+26 Thieving XP)", slot_of(obj("golem_phoenixfeather")) >= 0 && ag()->p.xp_tenths[OSRS_SKILL_THIEVING] == thiev_before + 260);

    TRY(use_held("golem_ink", "golem_phoenixfeather", "dip phoenix feather in black dye"));
    CHECK("phoenix quill pen made", slot_of(obj("golem_pen")) >= 0);
    TRY(use_held("papyrus", "golem_pen", "write golem program"));
    CHECK("golem program written", slot_of(obj("golem_program")) >= 0);

    /* Program rejected while skull closed; strange implement opens for 12 ticks then auto-closes; re-open + program completes quest! */
    TRY(click_npc(GOLEM, 0, slot_of(obj("golem_program")), "program on golem while skull closed"));
    CHECK("program rejected with skull closed", osrs_quest_status(ag()->quest, Q) != OSRS_QUEST_DONE && slot_of(obj("golem_program")) >= 0);
    TRY(click_npc(GOLEM, 0, slot_of(obj("golem_golemkey")), "open golem skull (let auto-close)"));
    for (int t = 0; t < 15; t++) step();
    TRY(click_npc(GOLEM, 0, slot_of(obj("golem_program")), "program after skull auto-closed"));
    CHECK("skull auto-closed after 12 ticks", osrs_quest_status(ag()->quest, Q) != OSRS_QUEST_DONE);

    Snapshot before = snap(Q);
    TRY(click_npc(GOLEM, 0, slot_of(obj("golem_golemkey")), "open golem skull for reprogramming"));
    TRY(click_npc(GOLEM, 0, slot_of(obj("golem_program")), "reprogram golem"));
    check_done("the golem", Q, &before);
    CHECK("strange implement kept for Shadow of the Storm", slot_of(obj("golem_golemkey")) >= 0);

    /* Post-quest Uzer magic carpet unlocked (magic_carpet_seller5 -> magic_carpet_seller4). */
    CHECK("Uzer rug merchant visible post-quest", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, RUG_UZER) == RUG_VIEW);
    give("coins", 400);
    TRY(click_npc(RUG_UZER, 3, -1, "Uzer rug merchant Travel"));
    TRY(choose("I want to travel to Shantay Pass."));
    CHECK("Uzer carpet landed at Shantay Pass", ag()->p.x == 3311 && ag()->p.y == 3109 && ag()->plane == 0);
    TRY(click_npc(RUG_SHANTAY, 3, -1, "Shantay rug merchant Travel to Uzer"));
    TRY(choose("I want to travel to Uzer."));
    CHECK("Shantay carpet landed at Uzer", ag()->p.x == 3467 && ag()->p.y == 3110 && ag()->plane == 0);
    return 1;
}

static int rd_room_at(void) {
    int x = ag()->p.x, y = ag()->p.y;
    if (x >= 2471 && x <= 2490 && y >= 4968 && y <= 4976) return 1;
    if (x >= 2446 && x <= 2460 && y >= 4975 && y <= 4983) return 2;
    if (x >= 2455 && x <= 2464 && y >= 4960 && y <= 4967) return 3;
    if (x >= 2471 && x <= 2481 && y >= 4953 && y <= 4959) return 4;
    if (x >= 2439 && x <= 2447 && y >= 4953 && y <= 4959) return 5;
    if (x >= 2467 && x <= 2479 && y >= 4936 && y <= 4944) return 6;
    if (x >= 2449 && x <= 2455 && y >= 4935 && y <= 4944) return 7;
    return 0;
}

static int rd_lock(const char* word, const char* what) {
    if (ag()->modal != WORLD_MODAL_LOCK) return fail(what);
    for (int k = 0; k < 4; k++) {
        int up = word[k] - 'A', dir = up <= 13;
        for (int c = 0; c < (dir ? up : 26 - up); c++) {
            IN[A].modal_op = (uint8_t)(1 + 2 * k + dir);
            step();
        }
    }
    IN[A].modal_op = 9;
    return act(what);
}

static int rd_solve_room(int room) {
    enum {
        NPC_TINLEY = 4683, NPC_REN = 4684, NPC_LEYE = 4682,
        LOC_R1_EXIT = 7274, LOC_FOX_L = 7275, LOC_CHICK_L = 7279, LOC_CHICK_R = 7280, LOC_GRAIN_L = 7282,
        LOC_BRIDGE_L = 7286, LOC_BRIDGE_R = 7287,
        LOC_R2_EXIT = 7302, LOC_R3_EXIT = 7317, LOC_R4_EXIT = 7320, LOC_R5_EXIT = 7323, LOC_R6_EXIT = 7326, LOC_R7_EXIT = 7354,
        LOC_BOOK_KNIFE = 7329, LOC_BURNER = 7332, LOC_SH_COPSULPH = 7334, LOC_SH_GYPSUM = 7335, LOC_SH_TIN = 7338,
        LOC_SH_COPPER = 7339, LOC_SH_WATER3 = 7340, LOC_STONE_DOOR = 7342, LOC_KEY_CHAIN = 7346, LOC_CRATE_TIN = 7347,
        LOC_CHEST_CLOSED = 7350, LOC_CHEST_OPEN = 7351,
    };
    if (room == 1) {
        TRY(op_loc(LOC_CHICK_L, 1, 1, "rd r1 pick chicken"));
        TRY(op_loc(LOC_BRIDGE_L, 1, 1, "rd r1 cross W with chicken"));
        TRY(held_op("rd_chicken", 5, "rd r1 drop chicken W"));
        TRY(op_loc(LOC_BRIDGE_R, 1, 1, "rd r1 cross E empty"));
        TRY(op_loc(LOC_FOX_L, 1, 1, "rd r1 pick fox"));
        TRY(op_loc(LOC_BRIDGE_L, 1, 1, "rd r1 cross W with fox"));
        TRY(held_op("rd_fox", 5, "rd r1 drop fox W"));
        TRY(op_loc(LOC_CHICK_R, 1, 1, "rd r1 pick chicken W"));
        TRY(op_loc(LOC_BRIDGE_R, 1, 1, "rd r1 cross E with chicken"));
        TRY(held_op("rd_chicken", 5, "rd r1 drop chicken E"));
        TRY(op_loc(LOC_GRAIN_L, 1, 1, "rd r1 pick grain"));
        TRY(op_loc(LOC_BRIDGE_L, 1, 1, "rd r1 cross W with grain"));
        TRY(held_op("rd_sack", 5, "rd r1 drop grain W"));
        TRY(op_loc(LOC_BRIDGE_R, 1, 1, "rd r1 cross E empty 2"));
        TRY(op_loc(LOC_CHICK_L, 1, 1, "rd r1 pick chicken E 2"));
        TRY(op_loc(LOC_BRIDGE_L, 1, 1, "rd r1 cross W with chicken 2"));
        TRY(held_op("rd_chicken", 5, "rd r1 drop chicken W 2"));
        return op_loc(LOC_R1_EXIT, 1, 1, "rd r1 exit");
    }
    if (room == 2) {
        int present[12] = {0};
        for (uint16_t b = 7290; b <= 7301; b++) {
            uint16_t v = world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, b);
            if (v >= 7303 && v <= 7314) present[v - 7303] = 1;
        }
        int missing = -1;
        for (int i = 0; i < 12; i++)
            if (!present[i]) missing = i;
        CHECK("rd r2 exactly one statue missing", missing >= 0);
        for (int t = 0; t < 20; t++) step();
        TRY(settle("rd r2 reveal"));
        TRY(op_loc((uint32_t)(7290 + missing), 1, 1, "rd r2 touch missing statue"));
        return op_loc(LOC_R2_EXIT, 1, 1, "rd r2 exit");
    }
    if (room == 3) {
        world_agent_place(W, A, 2461, 4966, 0);
        step();
        TRY(take("steel_warhammer", "rd r3 take steel warhammer"));
        TRY(equip("steel_warhammer", 1));
        TRY(kill_owned(NPC_LEYE, "rd r3 defeat Sir Leye with warhammer"));
        return op_loc(LOC_R3_EXIT, 1, 1, "rd r3 exit");
    }
    if (room == 4) {
        TRY(talk(NPC_TINLEY, "rd r4 talk Sir Tinley"));
        for (int t = 0; t < 18; t++) step();
        TRY(settle("rd r4 patience done"));
        return op_loc(LOC_R4_EXIT, 1, 1, "rd r4 exit");
    }
    if (room == 5) {
        TRY(talk(NPC_REN, "rd r5 talk Sir Ren"));
        const OsrsQuestNode* m = &OSRS_QUEST_NODES[dialog()];
        int opt = -1;
        for (int k = 0; k < m->a; k++)
            if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], "Can I have the clue for the door?")) opt = k;
        if (opt < 0) return fail("rd r5 clue option");
        IN[A].modal_op = (uint8_t)(1 + opt);
        step();
        uint16_t dnode = dialog();
        if (dnode == OSRS_QUEST_NODE_END || OSRS_QUEST_NODE_TEXT[dnode] == OSRS_QUEST_NONE) return fail("rd r5 clue page");
        char first = OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[dnode]][0];
        const char* word = first == 'B' ? "BITE" : first == 'T' ? "TIME" : first == 'F' ? "FISH" : first == 'M' ? "MEAT" : first == 'L' ? "LAST" : "RAIN";
        TRY(settle("rd r5 clue done"));
        TRY(op_loc(LOC_R5_EXIT, 1, 1, "rd r5 open lock"));
        TRY(rd_lock(word, "rd r5 solve lock"));
        return op_loc(LOC_R5_EXIT, 1, 1, "rd r5 exit");
    }
    if (room == 6) {
        world_agent_place(W, A, 2473, 4942, 0);
        step();
        TRY(take("rd_metal_spade", "rd r6 take spade"));
        TRY(op_loc(LOC_BOOK_KNIFE, 1, 1, "rd r6 search knife"));
        TRY(click_loc_at(LOC_CRATE_TIN, osrs_world_pack_tile(2476, 4943, 0), 1, -1, 1, "rd r6 search tin"));
        TRY(op_loc(LOC_CHEST_CLOSED, 1, 1, "rd r6 open chest"));
        world_agent_place(W, A, 2476, 4942, 0);
        step();
        IN[A] = (WorldInput){.tile = osrs_world_pack_tile(2477, 4942, 0), .type = osrs_world_def_of_cache_id(W->s, LOC_CHEST_OPEN),
                             .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = 10 << 2 | 3};
        TRY(act("rd r6 search open chest"));
        CHECK("rd r6 shears found", slot_of(obj("rd_shears")) >= 0);
        TRY(op_loc(LOC_SH_COPSULPH, 1, 1, "rd r6 shelf cupric"));
        TRY(choose("YES"));
        TRY(op_loc(LOC_SH_GYPSUM, 1, 1, "rd r6 shelf gypsum"));
        TRY(choose("YES"));
        TRY(op_loc(LOC_SH_TIN, 1, 1, "rd r6 shelf tin ore"));
        TRY(choose("YES"));
        TRY(op_loc(LOC_SH_COPPER, 1, 1, "rd r6 shelf copper ore"));
        TRY(choose("YES"));
        TRY(op_loc(LOC_SH_WATER3, 1, 1, "rd r6 shelf water"));
        TRY(choose("Take two vials."));
        TRY(use_on_loc("rd_metal_spade", LOC_BURNER, 0, 1, "rd r6 burn spade"));
        TRY(use_on_loc("rd_metal_spade_no_handle", LOC_STONE_DOOR, 0, 1, "rd r6 insert spade"));
        TRY(use_on_loc("rd_cupric_sulphate", LOC_STONE_DOOR, 0, 1, "rd r6 pour cupric"));
        TRY(use_on_loc("rd_dihydrogen_monoxide", LOC_STONE_DOOR, 0, 1, "rd r6 pour water"));
        TRY(op_loc(LOC_STONE_DOOR, 1, 1, "rd r6 pull spade"));
        TRY(use_held("rd_tin", "rd_gypsum", "rd r6 gypsum in tin"));
        TRY(use_held("rd_tin_of_crap_empty", "rd_dihydrogen_monoxide", "rd r6 water in tin"));
        TRY(use_on_loc("rd_tinfull", LOC_KEY_CHAIN, 0, 1, "rd r6 imprint key"));
        TRY(use_held("rd_keymould", "rd_tin_ore_powder", "rd r6 tin ore in mould"));
        TRY(use_held("rd_full_keymould_tin", "rd_copper_ore_powder", "rd r6 copper ore in mould"));
        TRY(use_on_loc("rd_full_keymould_unheated", LOC_BURNER, 0, 1, "rd r6 heat mould"));
        TRY(use_held("rd_full_keymould_complete", "rd_knife", "rd r6 prise bronze key"));
        TRY(op_loc(LOC_STONE_DOOR, 1, 1, "rd r6 walk through stone door"));
        return use_on_loc("rd_puzzleroom_key", LOC_R6_EXIT, 0, 0, "rd r6 unlock exit door");
    }
    if (room == 7) {
        const char* answers[] = {"0", "10", "The number of false statements here is three.", "The wolves.", "Bucket A (32 degrees)"};
        if (!at_menu()) TRY(talk(4686, "rd r7 talk Ms Hynn"));
        const OsrsQuestNode* m = &OSRS_QUEST_NODES[dialog()];
        const char* pick = NULL;
        for (int k = 0; k < m->a && !pick; k++)
            for (int a = 0; a < 5; a++)
                if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], answers[a])) pick = answers[a];
        if (!pick) return fail("rd r7 riddle answer");
        TRY(choose(pick));
        return op_loc(LOC_R7_EXIT, 1, 1, "rd r7 exit");
    }
    return fail("rd unknown room");
}

static int recruitment_drive(void) {
    enum { NPC_TIFFY = 4687, NPC_LEYE = 4682, Q = OSRS_QUEST_RECRUITMENTDRIVE };
    static const uint32_t ENTRANCE[8] = {0, 7272, 7288, 7315, 7318, 7321, 7324, 7352};
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    Snapshot s = snap(Q);

    TRY(talk(NPC_AMIK, "rd start with Sir Amik"));
    TRY(choose("Yes."));
    CHECK("rd started", var_is(Q, 1));

    give("coins", 10);
    TRY(talk(NPC_TIFFY, "rd tiffy with coins"));
    TRY(choose("Yes, let's go!"));
    CHECK("rd rejected with inventory item", rd_room_at() == 0);
    osrs_obj_inv_clear(&ag()->inv);
    give("bronze_med_helm", 1);
    TRY(equip("bronze_med_helm", 1));
    TRY(talk(NPC_TIFFY, "rd tiffy with worn helm"));
    TRY(choose("Yes, let's go!"));
    CHECK("rd rejected with worn gear", rd_room_at() == 0);
    osrs_obj_worn_clear(&ag()->worn);

    int seen = 0, tested_quit = 0, tested_blade_fail = 0;
    for (int attempt = 0; attempt < 24 && osrs_quest_status(ag()->quest, Q) != OSRS_QUEST_DONE; attempt++) {
        if (rd_room_at() == 0) {
            step();
            TRY(talk(NPC_TIFFY, "rd enter testing grounds"));
            TRY(choose("Yes, let's go!"));
            CHECK("rd entered a room", rd_room_at() >= 1 && rd_room_at() <= 7);
        }
        if (!tested_quit) {
            int r = rd_room_at();
            TRY(op_loc(ENTRANCE[r], 1, 1, "rd quit via entrance portal"));
            CHECK("rd quit returned to Falador", rd_room_at() == 0 && ag()->p.x == 2997 && ag()->p.y == 3374);
            if (r == 2) for (int t = 0; t < 18; t++) step();
            tested_quit = 1;
            continue;
        }
        for (int k = 0; k < 5 && rd_room_at() != 0; k++) {
            int r = rd_room_at();
            if (r == 3 && !tested_blade_fail) {
                world_agent_place(W, A, 2458, 4966, 0);
                step();
                TRY(take("steel_sword", "rd r3 take steel sword"));
                TRY(equip("steel_sword", 1));
                TRY(kill_owned(NPC_LEYE, "rd r3 bladed kill fails"));
                CHECK("rd bladed kill failed and stripped sword",
                      rd_room_at() == 0 && ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && slot_of(obj("steel_sword")) < 0);
                tested_blade_fail = 1;
                break;
            }
            if (k == 4 && (seen | (1 << (r - 1))) != 0x7F && attempt < 18) {
                TRY(op_loc(ENTRANCE[r], 1, 1, "rd quit before 5th to sample remaining rooms"));
                if (r == 2) for (int t = 0; t < 18; t++) step();
                break;
            }
            TRY(rd_solve_room(r));
            seen |= 1 << (r - 1);
        }
    }
    CHECK("rd all 7 rooms verified", seen == 0x7F && tested_quit && tested_blade_fail);
    check_done("recruitment drive", Q, &s);

    TRY(talk(NPC_TIFFY, "rd tiffy switch to Falador"));
    TRY(choose("Can I switch respawns please?"));
    TRY(choose("Yes, I want to respawn in Falador."));
    uint32_t rx = 0, ry = 0;
    world_respawn_tile(W, A, &rx, &ry);
    CHECK("rd Falador respawn active", rx >= 2967 && rx <= 2973 && ry >= 3339 && ry <= 3345);
    TRY(talk(NPC_TIFFY, "rd tiffy switch back to Lumbridge"));
    TRY(choose("Can I switch respawns please?"));
    TRY(choose("Yes, I want to respawn in Lumbridge."));
    world_respawn_tile(W, A, &rx, &ry);
    CHECK("rd Lumbridge respawn restored", rx >= 3218 && rx <= 3224 && ry >= 3216 && ry <= 3222);

    osrs_obj_inv_clear(&ag()->inv);
    give("basic_tk_pack_yellow", 1);
    TRY(held_op("basic_tk_pack_yellow", 1, "rd unpack initiate harness"));
    CHECK("rd harness unpacked into sallet, hauberk, cuisse",
          slot_of(obj("basic_tk_helm")) >= 0 && slot_of(obj("basic_tk_body")) >= 0 && slot_of(obj("basic_tk_legs")) >= 0);
    return 1;
}

static int zogre_flesh_eaters(void) {
    enum {
        Q = OSRS_QUEST_ZOGREFLESHEATERS,
        GRISH = 860, UGLUG = 861, GUARD = 864, BRENTLE = 880, ZAVISTIC = 881, SLASH_BASH = 882,
        BARTENDER = 1320, YANNI = 5361,
        BARRICADE = 6878, STAIRS_DOWN = 6841, STAIRS_UP = 6842, COFFIN_SPEC = 6843, LECTERN = 6846,
        BELL = 6847, CAVEDOOR_L = 6872, DRAWERS = 6875, CUPBOARD = 6876, WARDROBE = 6877,
        SITHIK_BED = 6887, SKELETON = 6893, STAND = 6897, LADDER = 16683,
    };
    const uint32_t STAIRS_TOP_DOWN = osrs_world_pack_tile(2485, 3042, 0);
    const uint32_t STAIRS_TOP_UP = osrs_world_pack_tile(2478, 9437, 2);
    const uint32_t STAIRS_BOT_DOWN = osrs_world_pack_tile(2443, 9417, 2);
    const uint32_t STAIRS_BOT_UP = osrs_world_pack_tile(2443, 9417, 0);
    const uint32_t DOOR1_TILE = osrs_world_pack_tile(2442, 9433, 2);
    const uint32_t DOOR2_TILE = osrs_world_pack_tile(2441, 9426, 2);
    const uint32_t LADDER_TILE = osrs_world_pack_tile(2597, 3107, 0);
    const uint32_t TEA_TILE = osrs_world_pack_tile(2593, 3103, 1);

    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);

    /* Prerequisites enforced: missing Jungle Potion / Big Chompy Bird Hunting refused by Grish. */
    TRY(talk(GRISH, "Grish before prerequisites"));
    TRY(choose("What do you mean sickies?"));
    TRY(choose("Can I help in any way?"));
    TRY(choose("Ok, I'll check things out then and report back."));
    TRY(choose("Yes, I'm really sure!"));
    CHECK("Grish refuses without prerequisites", var_is(Q, 0));

    /* Grant prerequisites and required levels. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_JUNGLEPOTION].progress, OSRS_QUEST_DEFS[OSRS_QUEST_JUNGLEPOTION].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_BIGCHOMPYBIRDHUNTING].progress, OSRS_QUEST_DEFS[OSRS_QUEST_BIGCHOMPYBIRDHUNTING].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HITPOINTS, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_DEFENCE, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HERBLORE, 8);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SMITHING, 4);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FLETCHING, 30);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 20);

    /* Start quest with Grish (skips straight to confirmation after warning) -> progress 2, receives supplies. */
    TRY(talk(GRISH, "start Zogre Flesh Eaters"));
    TRY(choose("Yes, I'm really sure!"));
    CHECK("ZFE started with supplies", var_is(Q, 2) && w_inv_count(W, A, obj("cooked_chompy")) == 3 && w_inv_count(W, A, obj("3dose2restore")) == 2);
    drop_all("cooked_chompy");
    drop_all("3dose2restore");

    /* Ogre Guard smashes barricade -> progress 3, climb over barricade. */
    TRY(talk(GUARD, "talk to Ogre Guard"));
    CHECK("guard smashed barricade", var_is(Q, 3));
    TRY(op_loc(BARRICADE, 1, 1, "climb over collapsed barricade"));
    CHECK("entered Jiggig past barricade", ag()->p.x > 2456);

    /* Enter Jiggig tomb, search lectern (torn page), fight Brentle Vahn -> backpack -> tankard & knife, open special coffin -> black prism. */
    TRY(click_loc_at(STAIRS_DOWN, STAIRS_TOP_DOWN, 1, -1, 1, "climb down Jiggig stairs"));
    CHECK("inside Jiggig tomb plane 2", ag()->plane == 2 && ag()->p.x == 2477 && ag()->p.y == 9437);
    TRY(op_loc(LECTERN, 1, 1, "search broken lectern"));
    CHECK("torn page found", slot_of(obj("zogre_necromantic_page")) >= 0);
    TRY(held_op("zogre_necromantic_page", 1, "read torn page"));
    TRY(op_loc(SKELETON, 1, 1, "search Brentle Vahn skeleton"));
    CHECK("Zombie Brentle Vahn spawned", owned_of(BRENTLE) != WORLD_NONE32);
    uint32_t bv = owned_of(BRENTLE);
    TRY(fight(bv, "fight Zombie Brentle Vahn"));
    for (int t = 0; t < 15 && world_npc_active(W, bv); t++) step();
    TRY(take("zogre_brentle_vahn_backpack", "take ruined backpack"));
    TRY(held_op("zogre_brentle_vahn_backpack", 1, "open ruined backpack"));
    CHECK("backpack gave tankard and knife", slot_of(obj("zogre_dragon_tankard")) >= 0 && slot_of(obj("knife")) >= 0);
    drop_all("rotten_food");

    TRY(op_loc(COFFIN_SPEC, 1, 1, "search special coffin (discover seal)"));
    TRY(use_on_loc("knife", COFFIN_SPEC, 0, 1, "cut seal with knife"));
    TRY(op_loc(COFFIN_SPEC, 1, 1, "lift special coffin lid"));
    TRY(op_loc(COFFIN_SPEC, 1, 1, "search special coffin for prism"));
    CHECK("black prism found", slot_of(obj("zogre_black_prism")) >= 0);
    TRY(click_loc_at(STAIRS_UP, STAIRS_TOP_UP, 1, -1, 1, "climb out of Jiggig tomb"));
    CHECK("exited Jiggig tomb to surface", ag()->plane == 0 && ag()->p.x == 2485 && ag()->p.y == 3045);

    /* Dragon Inn bartender -> Zavistic bell (also check dual-quest menu with Hand in the Sand active via Bert + Captain). */
    TRY(use_on_npc("zogre_dragon_tankard", BARTENDER, "show tankard to Dragon Inn bartender"));
    give("beer", 1);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 20);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 49);
    TRY(talk(5382, "start Hand in the Sand with Bert"));
    TRY(choose("Eww a hand, in the sand! Why haven't you told the authorities?"));
    TRY(choose("Yes."));
    TRY(talk(5383, "give beer to Guard Captain for Hand in the Sand"));
    TRY(op_loc(BELL, 1, 1, "ring bell with both ZFE and Hand in the Sand active"));
    CHECK("dual-quest bell menu opened", at_menu());
    TRY(choose("I'm here about the sicks...err Zogres"));

    /* Sithik Ints upstairs: snoop drawers/cupboard/wardrobe, sketch good portrait, get bartender signature. */
    TRY(click_loc_at(LADDER, LADDER_TILE, 1, -1, 1, "climb ladder to Sithik's room"));
    CHECK("upstairs in Sithik's house", ag()->plane == 1);
    TRY(op_loc(SITHIK_BED, 1, 1, "talk to Sithik Ints"));
    TRY(choose("Do you know anything about the undead ogres at Jiggig?"));
    TRY(choose("Ok, thanks."));
    TRY(op_loc(DRAWERS, 1, 1, "search Sithik's drawers (papyrus)"));
    TRY(op_loc(DRAWERS, 1, 1, "search Sithik's drawers (charcoal)"));
    TRY(op_loc(DRAWERS, 1, 1, "search Sithik's drawers (book of portraiture)"));
    TRY(op_loc(CUPBOARD, 1, 1, "search Sithik's cupboard (necromancy book)"));
    TRY(op_loc(WARDROBE, 1, 1, "search Sithik's wardrobe (H.A.M. book)"));
    CHECK("all Sithik evidence collected",
          slot_of(obj("papyrus")) >= 0 && slot_of(obj("charcoal")) >= 0 && slot_of(obj("zogre_necrobook")) >= 0 && slot_of(obj("zogre_hambook")) >= 0);
    TRY(use_held("zogre_necrobook", "zogre_necromantic_page", "match torn page to necromancy book"));
    for (int tries = 0; tries < 25 && slot_of(obj("zogre_sithik_portrait_good")) < 0; tries++) {
        if (slot_of(obj("zogre_sithik_portrait_bad")) >= 0) drop_all("zogre_sithik_portrait_bad");
        if (slot_of(obj("papyrus")) < 0) TRY(op_loc(DRAWERS, 1, 1, "get fresh papyrus"));
        TRY(use_on_loc("papyrus", SITHIK_BED, 0, 1, "sketch Sithik portrait"));
    }
    CHECK("good portrait sketched", slot_of(obj("zogre_sithik_portrait_good")) >= 0);
    TRY(use_on_npc("zogre_sithik_portrait_good", BARTENDER, "have bartender sign portrait"));
    CHECK("signed portrait obtained", slot_of(obj("zogre_sithik_portrait_signed")) >= 0);

    /* Present all evidence to Zavistic -> progress 4, strange potion. */
    TRY(op_loc(BELL, 1, 1, "ring Zavistic bell with evidence"));
    TRY(choose("I'm here about the sicks...err Zogres"));
    TRY(choose("I have some items that I'd like you to look at."));
    CHECK("Zavistic gave strange potion", var_is(Q, 4) && slot_of(obj("zogre_ogre_trans_potion")) >= 0);

    /* Pour strange potion into Sithik's cup of tea -> progress 6, climb ladder -> Sithik transforms. */
    world_agent_place(W, A, 2592, 3103, 1);
    step();
    IN[A] = (WorldInput){.tile = TEA_TILE, .type = obj("zogre_cup_of_tea_sithix"), .click = WORLD_CLICK_OBJ,
                         .op = WORLD_OP_USE, .inv_slot = (uint8_t)slot_of(obj("zogre_ogre_trans_potion"))};
    TRY(act("pour strange potion into Sithik's tea"));
    CHECK("potion poured into tea", var_is(Q, 6) && slot_of(obj("zogre_ogre_trans_potion")) < 0);
    TRY(click_loc_at(LADDER, LADDER_TILE, 1, -1, 1, "climb ladder to trigger Sithik transformation"));

    /* Confront ogre-Sithik: unlock Relicym's balm, brutal arrows, and confession -> progress 8. */
    CHECK("ZFE unlocks locked before confession",
          !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZFE_RELICYMS_BALM) &&
          !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZFE_BRUTAL_ARROWS) &&
          !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZFE_COMP_BOW));
    TRY(op_loc(SITHIK_BED, 1, 1, "confront transformed Sithik"));
    TRY(choose("How do I get rid of the disease?"));
    TRY(choose("How do I get rid of the undead ogres?"));
    TRY(choose("How do I remove the effects of the spell from the area?"));
    CHECK("Sithik confessed and unlocked balm + brutal arrows",
          var_is(Q, 8) &&
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZFE_RELICYMS_BALM) &&
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZFE_BRUTAL_ARROWS));

    /* Comp ogre bow wear gate blocked before Grish teaches it. */
    give("zogre_bow", 1);
    give("zogre_brutal_rune", 200);
    TRY(held_op("zogre_bow", 2, "try equipping comp ogre bow before unlock"));
    CHECK("comp ogre bow wear refused before Grish", ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);

    /* Talk to Grish: learn comp ogre bow and receive ogre gate key -> progress 10. */
    TRY(talk(GRISH, "report Sithik to Grish"));
    TRY(choose("I've got some information on how to kill the zogres from a distance."));
    TRY(choose("I found who's responsible for the Zogres being here."));
    CHECK("comp bow unlocked and gate key received",
          var_is(Q, 10) && world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZFE_COMP_BOW) && slot_of(obj("zogre_tomb_artefact_key")) >= 0);
    TRY(equip("zogre_bow", 1));
    TRY(equip("zogre_brutal_rune", 1));

    /* Disease pulse, Relicym's balm (3 doses for 50) and Sanfew serum (1 dose for 50 + 1500 tick immunity). */
    world_toxin_disease_agent(W, A, 50);
    CHECK("disease applied at severity 50", ag()->c.disease_level == 50);
    for (int t = 0; t < OSRS_POISON_PERIOD + 1; t++) step();
    CHECK("disease pulsed after 30 ticks", ag()->c.disease_level == 49);
    world_toxin_disease_agent(W, A, 50);
    give("relicyms_balm4", 1);
    for (int k = 0; k < 2; k++) {
        int s = slot_of(obj(k == 0 ? "relicyms_balm4" : "relicyms_balm3"));
        IN[A] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)s, .inv_iop = 1};
        step();
        for (int t = 0; t < 4; t++) step();
    }
    CHECK("2 doses of Relicym's balm leave disease active (16)", ag()->c.disease_level == 16);
    IN[A] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)slot_of(obj("relicyms_balm2")), .inv_iop = 1};
    step();
    for (int t = 0; t < 4; t++) step();
    CHECK("3rd dose of Relicym's balm cures Zogre disease", ag()->c.disease_level == 0);
    world_toxin_disease_agent(W, A, 50);
    give("sanfew_salve_4_dose", 1);
    IN[A] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)slot_of(obj("sanfew_salve_4_dose")), .inv_iop = 1};
    step();
    CHECK("Sanfew serum cures 50 disease in 1 dose and grants immunity",
          ag()->c.disease_level == 0 && ag()->c.q->disease_immune_until > W->tick + 1400);
    world_toxin_disease_agent(W, A, 75);
    CHECK("Sanfew disease immunity blocks reapplication", ag()->c.disease_level == 0);
    ag()->c.q->disease_immune_until = 0;
    drop_all("relicyms_balm1");
    drop_all("sanfew_salve_3_dose");

    /* Open Jiggig stone doors, descend to Slash Bash chamber, search stand -> Slash Bash spawns. */
    TRY(click_loc_at(STAIRS_DOWN, STAIRS_TOP_DOWN, 1, -1, 1, "descend into Jiggig tomb"));
    world_agent_place(W, A, 2442, 9433, 2);
    step();
    TRY(click_loc_at(CAVEDOOR_L, DOOR1_TILE, 1, -1, 0, "open first stone tomb door"));
    CHECK("passed first stone tomb door", ag()->p.y == 9432);
    world_agent_place(W, A, 2441, 9426, 2);
    step();
    TRY(click_loc_at(CAVEDOOR_L, DOOR2_TILE, 1, -1, 0, "open second stone tomb door"));
    CHECK("passed second stone tomb door", ag()->p.y == 9425);
    TRY(click_loc_at(STAIRS_DOWN, STAIRS_BOT_DOWN, 1, -1, 1, "descend to Slash Bash lair"));
    CHECK("inside Slash Bash lair plane 0", ag()->plane == 0 && ag()->p.x == 2442 && ag()->p.y == 9418);
    TRY(op_loc(STAND, 1, 1, "search ogre stand to summon Slash Bash"));
    CHECK("Slash Bash spawned", owned_of(SLASH_BASH) != WORLD_NONE32);

    /* Fight Slash Bash with comp ogre bow + rune brutal arrows -> progress 12, drops Ogre artefact & Ourg bones. */
    uint32_t sb = owned_of(SLASH_BASH);
    TRY(fight(sb, "fight Slash Bash with brutal arrows"));
    for (int t = 0; t < 15 && world_npc_active(W, sb); t++) step();
    CHECK("Slash Bash killed, progress 12", var_is(Q, 12));
    TRY(take("zogre_artifacts", "take Ogre artefact from Slash Bash"));
    TRY(take("zogre_ancestral_bones_ourg", "take Ourg bones from Slash Bash"));
    CHECK("received 3 Ourg bones and Ogre artefact",
          slot_of(obj("zogre_artifacts")) >= 0 && w_inv_count(W, A, obj("zogre_ancestral_bones_ourg")) == 3);
    TRY(click_loc_at(STAIRS_UP, STAIRS_BOT_UP, 1, -1, 1, "climb out of Slash Bash lair"));
    CHECK("climbed out to tomb plane 2", ag()->plane == 2 && ag()->p.x == 2446 && ag()->p.y == 9417);

    /* Complete Zogre Flesh Eaters with Grish -> 1 QP, 2,000 Fletching/Ranged/Herblore XP. */
    Snapshot before = snap(Q);
    TRY(talk(GRISH, "return Ogre artefact to Grish"));
    TRY(choose("Yeah, I have them here!"));
    check_done("zogre flesh eaters", Q, &before);

    /* Post-quest: sell Relicym's balm to Uglug Nar (650 coins) and Black prism to Yanni Salika (5,000 coins). */
    give("relicyms_balm3", 1);
    uint32_t c0 = w_inv_count(W, A, obj("coins"));
    TRY(use_on_npc("relicyms_balm3", UGLUG, "sell Relicym's balm(3) to Uglug Nar"));
    CHECK("Uglug Nar paid 650 coins for Relicym's balm(3)", w_inv_count(W, A, obj("coins")) == c0 + 650);
    TRY(use_on_npc("zogre_black_prism", YANNI, "sell black prism to Yanni Salika"));
    TRY(choose("Sure, I'll sell it."));
    CHECK("Yanni Salika paid 5,000 coins for black prism",
          w_inv_count(W, A, obj("coins")) == c0 + 5650 && slot_of(obj("zogre_black_prism")) < 0);
    return 1;
}

static int rum_deal(void) {
    enum {
        Q = OSRS_QUEST_RUMDEAL,
        PETE_MAIN = 601, PETE_ISLAND = 602, BRAINDEATH = 603, LUKE = 604, DAVEY = 605, DONNIE = 606,
        PROTESTER1 = 607, SWAB_A = 619, EVIL_SPIRIT = 625, FEVER_SPIDER = 626, BREWER6 = 632, SQUID_SPOT = 635,
        BLINDWEED = 10096, TRASHED = 10103, CONTROLS = 10104, STAGNANT = 10105,
        STAIR_UP = 10136, STAIR_DOWN = 10137, TAP = 10148,
        CUPBOARD = 10162, CUPBOARD_OPEN = 10163, LEVER = 10164, LADDER_UP = 10167, LADDER_DOWN = 10168,
        HOPPER = 10170, BARREL = 10171, GATE = 10172,
    };
    const uint32_t LAD_NW_DOWN = osrs_world_pack_tile(2139, 5105, 1);
    const uint32_t LAD_NW_UP = osrs_world_pack_tile(2139, 5105, 0);
    const uint32_t LAD_ATTIC_UP = osrs_world_pack_tile(2163, 5092, 1);
    const uint32_t LAD_ATTIC_DOWN = osrs_world_pack_tile(2163, 5092, 2);
    const uint32_t STAIR_SM_DOWN = osrs_world_pack_tile(2149, 5088, 1);
    const uint32_t STAIR_SM_UP = osrs_world_pack_tile(2149, 5088, 0);
    const uint32_t STAIR_W_DOWN = osrs_world_pack_tile(2129, 5096, 1);
    const uint32_t STAIR_W_UP = osrs_world_pack_tile(2129, 5094, 0);
    A = 0;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_HITPOINTS; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);

    /* Start gate: Pirate Pete refuses without ZFE, Priest in Peril, and Slayer 42. */
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 41);
    TRY(talk(PETE_MAIN, "Pirate Pete refuses before prereqs"));
    CHECK("Rum Deal still unstarted", var_is(Q, 0));

    /* Set prereq quests and levels (Slayer 42, Farming 40, Fishing 50, Prayer 47, Crafting 42). */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_ZOGREFLESHEATERS].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_ZOGREFLESHEATERS].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 42);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FARMING, 40);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FISHING, 50);
    world_skill_set_level(&ag()->p, OSRS_SKILL_PRAYER, 47);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 42);

    /* Start Rum Deal with Pirate Pete -> knocked out & teleported to Braindeath Island brewery. */
    TRY(talk(PETE_MAIN, "start Rum Deal with Pirate Pete"));
    TRY(choose("Yes!"));
    TRY(choose("Of course, I fear no demon!"));
    TRY(choose("Nonsense! Keep the money!"));
    CHECK("teleported to Braindeath Island at progress 2", var_is(Q, 2) && ag()->p.x == 2144 && ag()->p.y == 5108 && ag()->plane == 1);

    /* Captain Braindeath intro -> gives blindweed seed, progress 4. */
    TRY(talk(BRAINDEATH, "Captain Braindeath intro"));
    CHECK("progress 4 with blindweed seed", var_is(Q, 4) && slot_of(obj("deal_blindweed_seed")) >= 0);

    /* Basement ladder & tool cupboard -> rake, seed dibber, watering can. */
    TRY(click_loc_at(LADDER_DOWN, LAD_NW_DOWN, 1, -1, 1, "climb down NW ladder to basement"));
    CHECK("in brewery basement", ag()->plane == 0 && ag()->p.x == 2138 && ag()->p.y == 5105);
    WorldLoc cup = find_loc(CUPBOARD, 0);
    TRY(click_loc_at(CUPBOARD, cup.tile, 1, -1, 1, "open basement tool cupboard"));
    IN[A] = (WorldInput){.tile = cup.tile, .type = osrs_world_def_of_cache_id(W->s, CUPBOARD_OPEN),
                         .click = WORLD_CLICK_LOC, .op = 2, .shape_angle = cup.shape_angle};
    TRY(act("search open tool cupboard"));
    TRY(choose("All of the above!"));
    CHECK("received rake, dibber, watering can from cupboard",
          slot_of(obj("rake")) >= 0 && slot_of(obj("dibber")) >= 0 && slot_of(obj("watering_can_0")) >= 0);
    IN[A] = (WorldInput){.tile = cup.tile, .type = osrs_world_def_of_cache_id(W->s, CUPBOARD_OPEN),
                         .click = WORLD_CLICK_LOC, .op = 3, .shape_angle = cup.shape_angle};
    TRY(act("shut basement tool cupboard"));
    TRY(click_loc_at(LADDER_UP, LAD_NW_UP, 1, -1, 1, "climb back up NW ladder"));
    CHECK("back on brewery floor 1", ag()->plane == 1 && ag()->p.x == 2138 && ag()->p.y == 5105);

    /* Wooden stairs to south yard -> intimidate Zombie swab, inspect trashed patch, rake & plant Blindweed. */
    TRY(click_loc_at(STAIR_DOWN, STAIR_SM_DOWN, 1, -1, 1, "descend south-mid wooden stair"));
    CHECK("outside south yard", ag()->plane == 0 && ag()->p.x == 2152 && ag()->p.y == 5088);
    TRY(click_npc(SWAB_A, 3, -1, "intimidate Zombie swab A"));
    TRY(talk(SWAB_A, "talk to intimidated Zombie swab A"));
    TRY(op_loc(TRASHED, 2, 1, "inspect trashed blindweed patch"));
    uint32_t farm_xp0 = ag()->p.xp_tenths[OSRS_SKILL_FARMING];
    TRY(use_on_loc("rake", BLINDWEED, 0, 1, "rake Blindweed patch"));
    TRY(use_on_loc("deal_blindweed_seed", BLINDWEED, 0, 0, "plant blindweed seed"));
    CHECK("planting blindweed gave 32 Farming XP", ag()->p.xp_tenths[OSRS_SKILL_FARMING] == farm_xp0 + 120 + 320);
    for (int t = 0; t < 502; t++) step();
    TRY(op_loc(BLINDWEED, 1, 0, "pick fully grown Blindweed"));
    CHECK("harvested Blindweed (+45 Farming XP), progress 5",
          var_is(Q, 5) && slot_of(obj("deal_blindweed")) >= 0 && ag()->p.xp_tenths[OSRS_SKILL_FARMING] == farm_xp0 + 120 + 320 + 450);

    /* Show Blindweed to Braindeath (progress 6), climb attic ladder, stuff Blindweed into Hopper (progress 7). */
    TRY(click_loc_at(STAIR_UP, STAIR_SM_UP, 1, -1, 1, "climb back up south-mid stair"));
    TRY(talk(BRAINDEATH, "show Blindweed to Braindeath"));
    CHECK("progress 6", var_is(Q, 6));
    TRY(click_loc_at(LADDER_UP, LAD_ATTIC_UP, 1, -1, 1, "climb up to attic"));
    CHECK("in attic plane 2", ag()->plane == 2 && ag()->p.x == 2162 && ag()->p.y == 5092);
    TRY(use_on_loc("deal_blindweed", HOPPER, 0, 1, "stuff Blindweed into Hopper"));
    CHECK("progress 7, Blindweed consumed", var_is(Q, 7) && slot_of(obj("deal_blindweed")) < 0);
    TRY(click_loc_at(LADDER_DOWN, LAD_ATTIC_DOWN, 1, -1, 1, "climb down from attic"));

    /* Stagnant water: Braindeath (progress 8, gives bucket), west stairs, Luke's gate, Stagnant lake, Hopper (progress 10). */
    world_agent_place(W, A, 2120, 5098, 0);
    step();
    TRY(click_loc_at(GATE, 0, 1, -1, 0, "Luke blocks gate before stage 8"));
    CHECK("still south of Luke's gate at stage 7", ag()->p.y == 5098);
    TRY(talk(BRAINDEATH, "get stagnant water task from Braindeath"));
    CHECK("progress 8 with bucket", var_is(Q, 8) && slot_of(obj("bucket_empty")) >= 0);
    TRY(click_loc_at(STAIR_DOWN, STAIR_W_DOWN, 1, -1, 1, "descend west stair"));
    world_agent_place(W, A, 2120, 5098, 0);
    step();
    TRY(click_loc_at(GATE, 0, 1, -1, 0, "distract 50% Luke and pass north through gate"));
    CHECK("passed north of Luke's gate", ag()->p.y == 5099);
    TRY(use_on_loc("bucket_empty", STAGNANT, 0, 1, "fill bucket at Stagnant Lake"));
    CHECK("collected stagnant water, progress 9", var_is(Q, 9) && slot_of(obj("deal_stagnant_bucket")) >= 0);
    world_agent_place(W, A, 2120, 5099, 0);
    step();
    TRY(click_loc_at(GATE, 0, 1, -1, 0, "Luke marches player south back through gate"));
    CHECK("returned south of Luke's gate", ag()->p.y == 5098);
    TRY(click_loc_at(STAIR_UP, STAIR_W_UP, 1, -1, 1, "climb west stair back up"));
    TRY(click_loc_at(LADDER_UP, LAD_ATTIC_UP, 1, -1, 1, "climb attic ladder for water"));
    TRY(use_on_loc("deal_stagnant_bucket", HOPPER, 0, 1, "pour stagnant water into Hopper"));
    CHECK("progress 10, empty bucket returned", var_is(Q, 10) && slot_of(obj("bucket_empty")) >= 0 && slot_of(obj("deal_stagnant_bucket")) < 0);
    TRY(click_loc_at(LADDER_DOWN, LAD_ATTIC_DOWN, 1, -1, 1, "climb down from attic"));

    /* Sluglings & Pressure Barrel: Braindeath (progress 11, gives fishbowl_net), untangle/recombine, fish 5, pressurise (progress 12). */
    TRY(talk(BRAINDEATH, "get Sluglings task from Braindeath"));
    CHECK("progress 11 with fishbowl and net", var_is(Q, 11) && slot_of(obj("fishbowl_net")) >= 0);
    TRY(held_op("fishbowl_net", 2, "untangle fishbowl and net"));
    CHECK("untangled into empty fishbowl and big net", slot_of(obj("fishbowl_empty")) >= 0 && slot_of(obj("big_net")) >= 0);
    TRY(use_held("fishbowl_empty", "big_net", "recombine fishbowl and net"));
    CHECK("recombined into fishbowl_net", slot_of(obj("fishbowl_net")) >= 0);
    int caught = 0;
    while (caught < 5) {
        TRY(click_npc(SQUID_SPOT, 1, -1, "fish sea creature at Braindeath spot"));
        caught = (int)(w_inv_count(W, A, obj("deal_slugling")) + w_inv_count(W, A, obj("deal_karamthulhu")));
    }
    TRY(click_loc_at(LADDER_UP, LAD_ATTIC_UP, 1, -1, 1, "climb attic ladder for pressure barrel"));
    TRY(op_loc(LEVER, 1, 1, "pull pressure lever before 5 creatures"));
    CHECK("still progress 11 before stuffing barrel", var_is(Q, 11));
    for (int k = 0; k < 5; k++) {
        const char* item = slot_of(obj("deal_slugling")) >= 0 ? "deal_slugling" : "deal_karamthulhu";
        TRY(use_on_loc(item, BARREL, 0, 1, "stuff sea creature into pressure barrel"));
    }
    TRY(op_loc(BARREL, 2, 0, "count sea creatures in pressure barrel"));
    TRY(op_loc(LEVER, 1, 1, "pull pressure lever to pressurise 5 creatures"));
    CHECK("pressurised barrel, progress 12", var_is(Q, 12));
    TRY(click_loc_at(LADDER_DOWN, LAD_ATTIC_DOWN, 1, -1, 1, "climb down from attic"));

    /* Evil Spirit: Braindeath (progress 13, gives wrench), Brewer 6 hint, Davey Prayer 47 check & blessing, smite controls, kill Evil Spirit. */
    TRY(talk(BRAINDEATH, "slug-shock and wrench from Braindeath"));
    CHECK("progress 13 with unblessed wrench", var_is(Q, 13) && slot_of(obj("deal_wrench")) >= 0);
    TRY(talk(BREWER6, "ask sleepy brewer for priest hint"));
    ag()->p.current[OSRS_SKILL_PRAYER] = 46;
    TRY(talk(DAVEY, "Davey refuses below 47 current prayer points"));
    CHECK("wrench still unblessed at 46 prayer", slot_of(obj("deal_wrench")) >= 0 && slot_of(obj("deal_wrench_blessed")) < 0);
    ag()->p.current[OSRS_SKILL_PRAYER] = 47;
    TRY(talk(DAVEY, "Davey blesses wrench at 47 current prayer points"));
    CHECK("received Holy wrench without draining prayer",
          slot_of(obj("deal_wrench_blessed")) >= 0 && slot_of(obj("deal_wrench")) < 0 && ag()->p.current[OSRS_SKILL_PRAYER] == 47);
    TRY(use_on_loc("deal_wrench_blessed", CONTROLS, 0, 1, "smite possessed brewing controls with Holy wrench"));
    CHECK("Evil Spirit spawned", owned_of(EVIL_SPIRIT) != WORLD_NONE32);
    TRY(kill_owned(EVIL_SPIRIT, "banish Evil Spirit"));
    CHECK("Evil Spirit banished, progress 14", var_is(Q, 14));

    /* Fever Spider: Braindeath (progress 15), kill Fever Spider in basement, take body, stuff into Hopper (progress 16). */
    TRY(talk(BRAINDEATH, "get Fever Spider task from Braindeath"));
    CHECK("progress 15", var_is(Q, 15));
    TRY(kill_npc(FEVER_SPIDER, "kill Fever Spider in basement"));
    TRY(take("deal_spider_body", "take Fever spider body"));
    CHECK("holding Fever spider body", slot_of(obj("deal_spider_body")) >= 0);
    TRY(click_loc_at(LADDER_UP, LAD_ATTIC_UP, 1, -1, 1, "climb attic ladder for spider body"));
    TRY(use_on_loc("deal_spider_body", HOPPER, 0, 1, "stuff Fever spider body into Hopper"));
    CHECK("progress 16, spider body consumed", var_is(Q, 16) && slot_of(obj("deal_spider_body")) < 0);
    TRY(click_loc_at(LADDER_DOWN, LAD_ATTIC_DOWN, 1, -1, 1, "climb down from attic"));

    /* Brew swill (progress 17), fill bucket at Output Tap, give to Captain Donnie (progress 18), complete with Braindeath (progress 19). */
    TRY(talk(BRAINDEATH, "start brew sequence with Braindeath"));
    CHECK("progress 17", var_is(Q, 17));
    TRY(use_on_loc("bucket_empty", TAP, 0, 1, "fill bucket at Output Tap"));
    CHECK("holding Unsanitary swill", slot_of(obj("deal_bucket_swill")) >= 0);
    TRY(talk(DONNIE, "give Unsanitary swill to Captain Donnie"));
    CHECK("Captain Donnie drank swill, progress 18", var_is(Q, 18) && slot_of(obj("deal_bucket_swill")) < 0);
    TRY(talk(PROTESTER1, "talk to drunk Zombie protester"));
    ag()->c.disease_level = 40;
    Snapshot before = snap(Q);
    TRY(talk(BRAINDEATH, "report Rabid Jack to Captain Braindeath and complete Rum Deal"));
    check_done("rum deal", Q, &before);
    CHECK("disease cured on Rum Deal completion and Holy wrench retained",
          ag()->c.disease_level == 0 && w_inv_count(W, A, obj("deal_wrench_blessed")) == 1);

    /* Post-quest: Davey replaces dropped Holy wrench, Pirate Pete ferries both ways. */
    drop_all("deal_wrench_blessed");
    TRY(talk(DAVEY, "reclaim Holy wrench from Davey"));
    CHECK("Davey replaced Holy wrench", w_inv_count(W, A, obj("deal_wrench_blessed")) == 1);
    TRY(talk(PETE_ISLAND, "take Pirate Pete ferry to Port Phasmatys"));
    TRY(choose("Okay!"));
    CHECK("arrived at Port Phasmatys docks", ag()->p.x == 3680 && ag()->p.y == 3536 && ag()->plane == 0);
    TRY(talk(PETE_MAIN, "take Pirate Pete ferry back to Braindeath Island"));
    TRY(choose("Okay!"));
    CHECK("returned to Braindeath Island", ag()->p.x == 2162 && ag()->p.y == 5114 && ag()->plane == 1);
    return 1;
}

static int what_lies_below(void) {
    enum {
        Q = OSRS_QUEST_WHATLIESBELOW,
        RAT = 4158, SUROK = 6186, SUROK_T1 = 4159, SUROK_T2 = 4160,
        ANNA = 4162, KING_BOSS = 4163, ZAFF = 2880, KING_ROALD = 5215,
        CART = 23055, BOOKCASE = 23091, BOOKCASE2 = 23092,
        STATUE_MULTI = 23096, STATUE_CLOSED = 23057, STATUE_OPEN = 23058,
        TUNNEL_STEPS = 23074, PORTAL_IN = 23095,
        PORTAL_OUT_MULTI = 23098, PORTAL_OUT_DONE = 23093,
        CHAOS_ALTAR = 34769,
    };
    const uint32_t T_BOOKCASE = osrs_world_pack_tile(3215, 3494, 0);
    const uint32_t T_STATUE = osrs_world_pack_tile(3283, 3468, 0);
    const uint32_t T_ALTAR = osrs_world_pack_tile(2270, 4841, 0);

    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RUNEMYSTERIES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_RUNEMYSTERIES].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_RUNECRAFT, 34);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 41);

    /* Refused below 35 Runecraft. */
    TRY(talk(RAT, "talk to Rat Burgiss at 34 Runecraft"));
    CHECK("34 Runecraft refused", var_is(Q, 0));

    /* Search broken cart; start quest at 35 Runecraft (decline then accept). */
    TRY(op_loc(CART, 1, 1, "search Rat's broken cart"));
    world_skill_set_level(&ag()->p, OSRS_SKILL_RUNECRAFT, 35);
    TRY(talk(RAT, "talk to Rat Burgiss (decline)"));
    TRY(choose("Shall I get them back for you?"));
    TRY(choose("No."));
    CHECK("declining keeps progress 0", var_is(Q, 0));
    TRY(talk(RAT, "talk to Rat Burgiss (accept)"));
    TRY(choose("Shall I get them back for you?"));
    TRY(choose("Yes."));
    CHECK("started WLB, empty folder received", var_is(Q, 10) && slot_of(obj("surok_rat_emptyfolder")) >= 0);
    TRY(held_op("surok_rat_emptyfolder", 1, "read empty folder"));

    /* Kill 5 Outlaws for 5 Rat's papers and fill the folder. */
    for (uint16_t k = 0; k < 5; k++) {
        TRY(kill_npc((uint16_t)(4167 + k), "kill outlaw"));
        TRY(take("surok_paper", "take rat's paper"));
    }
    CHECK("5 rat's papers held", w_inv_count(W, A, obj("surok_paper")) == 5);
    TRY(use_held("surok_paper", "surok_rat_emptyfolder", "add paper 1 to empty folder"));
    CHECK("half folder after paper 1", slot_of(obj("surok_rat_halffolder")) >= 0 && w_inv_count(W, A, obj("surok_paper")) == 4);
    for (int k = 0; k < 4; k++) TRY(use_held("surok_paper", "surok_rat_halffolder", "add paper to half folder"));
    CHECK("full folder after 5 papers", slot_of(obj("surok_rat_fullfolder")) >= 0 && w_inv_count(W, A, obj("surok_paper")) == 0);
    TRY(held_op("surok_rat_fullfolder", 1, "read full folder"));

    /* Deliver full folder to Rat -> Rat's letter; deliver letter to Surok -> wand + diary. */
    TRY(talk(RAT, "return full folder to Rat"));
    CHECK("Rat's letter received, progress 25", var_is(Q, 25) && slot_of(obj("surok_letter1")) >= 0 && slot_of(obj("surok_rat_fullfolder")) < 0);
    TRY(held_op("surok_letter1", 1, "read Rat's letter"));
    CHECK("Surok starts in normal robes (4159)", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SUROK) == SUROK_T1);
    TRY(talk(SUROK, "deliver letter to Surok"));
    TRY(choose("Go on, then!"));
    CHECK("wand and diary received, progress 50", var_is(Q, 50) && slot_of(obj("surok_metalwand")) >= 0 && slot_of(obj("surok_diary")) >= 0 && slot_of(obj("surok_letter1")) < 0);
    TRY(held_op("surok_diary", 1, "read Sin'keth's diary"));

    /* Library bookcases -> Dagon'hai history. */
    TRY(click_loc_at(BOOKCASE, T_BOOKCASE, 1, -1, 1, "search western Surok bookcase"));
    CHECK("Dagon'hai history found", slot_of(obj("surok_tome")) >= 0);
    TRY(held_op("surok_tome", 1, "read Dagon'hai history"));
    TRY(op_loc(BOOKCASE2, 1, 1, "search eastern Surok bookcase"));

    /* Anna Jones + Statue of Saradomin + Tunnel of Chaos shortcut (42 Mining). */
    CHECK("statue starts closed (23057)", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, STATUE_MULTI) == STATUE_CLOSED);
    TRY(click_loc_at(STATUE_MULTI, T_STATUE, 1, -1, 1, "excavate without bronze pickaxe"));
    CHECK("excavate blocked without bronze pickaxe", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, STATUE_MULTI) == STATUE_CLOSED);
    TRY(talk(ANNA, "talk to Anna Jones for bronze pickaxe"));
    TRY(choose("What tunnel?"));
    CHECK("bronze pickaxe from Anna", slot_of(obj("bronze_pickaxe")) >= 0);
    TRY(click_loc_at(STATUE_MULTI, T_STATUE, 1, -1, 1, "excavate at 41 Mining"));
    CHECK("41 Mining blocked on statue", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, STATUE_MULTI) == STATUE_CLOSED);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 42);
    TRY(click_loc_at(STATUE_MULTI, T_STATUE, 1, -1, 0, "excavate at 42 Mining"));
    CHECK("statue excavated (23058)", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, STATUE_MULTI) == STATUE_OPEN);
    TRY(click_loc_at(STATUE_MULTI, T_STATUE, 1, -1, 0, "enter Tunnel of Chaos"));
    CHECK("in Tunnel of Chaos", ag()->p.x == 3179 && ag()->p.y == 5191 && ag()->plane == 0);
    TRY(op_loc(PORTAL_IN, 1, 1, "tunnel portal without talisman"));
    CHECK("portal blocked without chaos talisman", ag()->p.x == 3153 || ag()->p.y > 5000);
    give("chaos_talisman", 1);
    TRY(op_loc(PORTAL_IN, 1, 0, "tunnel portal with chaos talisman"));
    CHECK("teleported to Chaos Temple plane 1, return portal open",
          ag()->p.x == 2270 && ag()->p.y == 4836 && ag()->plane == 1 && world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, PORTAL_OUT_MULTI) == PORTAL_OUT_DONE);
    TRY(op_loc(PORTAL_OUT_MULTI, 1, 0, "return portal back to tunnel"));
    CHECK("returned to Tunnel of Chaos", ag()->p.x == 3152 && ag()->p.y == 5233 && ag()->plane == 0);
    TRY(op_loc(TUNNEL_STEPS, 1, 1, "climb tunnel steps out"));
    CHECK("exited tunnel beside statue", ag()->p.x == 3284 && ag()->p.y == 3467 && ag()->plane == 0);

    /* Chaos Altar wand infusion: <15 chaos runes fails, 15 chaos runes succeeds. */
    give("chaosrune", 14);
    TRY(use_on_loc("surok_metalwand", CHAOS_ALTAR, T_ALTAR, 1, "infuse wand with 14 chaos runes"));
    CHECK("14 chaos runes refused", slot_of(obj("surok_metalwand")) >= 0 && slot_of(obj("surok_glowingwand")) < 0);
    give("chaosrune", 1);
    TRY(use_on_loc("surok_metalwand", CHAOS_ALTAR, T_ALTAR, 0, "infuse wand with 15 chaos runes"));
    CHECK("wand infused, progress 55", var_is(Q, 55) && slot_of(obj("surok_glowingwand")) >= 0 && w_inv_count(W, A, obj("chaosrune")) == 0);

    /* Deliver infused wand + empty bowl to Surok -> Surok's letter, Surok wears Dagon'hai robes (4160). */
    TRY(talk(SUROK, "talk to Surok without bowl"));
    TRY(choose("I have the things you wanted!"));
    CHECK("missing bowl keeps progress 55", var_is(Q, 55));
    give("bowl_empty", 1);
    TRY(talk(SUROK, "deliver infused wand and bowl to Surok"));
    TRY(choose("I have the things you wanted!"));
    CHECK("Surok's letter received, progress 60, Dagon'hai robes (4160)",
          var_is(Q, 60) && slot_of(obj("surok_letter2")) >= 0 && slot_of(obj("surok_glowingwand")) < 0 && slot_of(obj("bowl_empty")) < 0 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SUROK) == SUROK_T2);

    /* Show Surok's letter to King Roald (optional Easter egg), read letter, deliver to Rat -> progress 80. */
    TRY(click_npc(KING_ROALD, 0, slot_of(obj("surok_letter2")), "use Surok's letter on King Roald"));
    TRY(held_op("surok_letter2", 1, "read Surok's letter"));
    TRY(talk(RAT, "deliver Surok's letter to Rat"));
    TRY(choose("Yes! I have a letter for you."));
    CHECK("VPSG reveal, progress 80", var_is(Q, 80) && slot_of(obj("surok_letter2")) < 0);

    /* Confront Surok before Zaff -> teleported to south Varrock. */
    TRY(talk(SUROK, "confront Surok before seeing Zaff"));
    CHECK("Surok teleports player to south Varrock", ag()->p.x == 3212 && ag()->p.y == 3376 && ag()->plane == 0);

    /* Zaff -> Beacon ring + Zaff's instructions -> progress 110. */
    TRY(talk(ZAFF, "talk to Zaff"));
    TRY(choose("Rat Burgiss sent me!"));
    CHECK("Beacon ring and instructions received, progress 110",
          var_is(Q, 110) && slot_of(obj("surok_ring")) >= 0 && slot_of(obj("surok_instructions")) >= 0);
    TRY(held_op("surok_instructions", 1, "read Zaff's instructions"));
    TRY(held_op("surok_ring", 3, "test Beacon ring near Zaff"));

    /* Confront Surok -> possessed King Roald spawns; operating ring too soon teleports back to Zaff (progress 115). */
    TRY(talk(SUROK, "arrest Surok (first attempt)"));
    TRY(choose("Bring it on!"));
    CHECK("possessed King Roald spawned, progress 120", var_is(Q, 120) && owned_of(KING_BOSS) != WORLD_NONE32);
    TRY(held_op("surok_ring", 3, "operate Beacon ring too soon"));
    CHECK("early ring withdraws to Zaff's shop, progress 115",
          var_is(Q, 115) && owned_of(KING_BOSS) == WORLD_NONE32 && ag()->p.x == 3202 && ag()->p.y == 3433 && ag()->plane == 0);

    /* Confront Surok again -> weaken King Roald until dienpc npcheal -> operate Beacon ring -> progress 140. */
    TRY(talk(SUROK, "arrest Surok (second attempt)"));
    TRY(choose("Bring it on!"));
    uint32_t king = owned_of(KING_BOSS);
    CHECK("King Roald respawned", king != WORLD_NONE32 && var_is(Q, 120));
    uint16_t prev_hp = W->combat.npc[king].hp;
    int weakened = 0;
    for (int t = 0; t < 400; t++) {
        ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
        IN[A] = (WorldInput){.handle = king, .click = WORLD_CLICK_NPC, .op = 2};
        step();
        uint16_t hp = W->combat.npc[king].hp;
        if (prev_hp < 74 && hp == 75) {
            weakened = 1;
            break;
        }
        prev_hp = hp;
    }
    CHECK("King Roald weakened without dying (dienpc npcheal)", weakened && owned_of(KING_BOSS) == king);
    TRY(held_op("surok_ring", 3, "operate Beacon ring to summon Zaff"));
    CHECK("Zaff cured King Roald and sealed Surok, progress 140", var_is(Q, 140) && owned_of(KING_BOSS) == WORLD_NONE32);
    TRY(held_op("surok_ring", 3, "operate spent Beacon ring"));

    /* Return to Rat Burgiss: decline Defence XP warning, then accept -> quest complete! */
    TRY(talk(RAT, "talk to Rat (decline Defence XP)"));
    TRY(choose("No."));
    CHECK("declining XP keeps progress 140", var_is(Q, 140));
    Snapshot before = snap(Q);
    TRY(talk(RAT, "talk to Rat (complete quest)"));
    TRY(choose("Yes, give me the experience."));
    check_done("what lies below", Q, &before);

    /* Post-quest Beacon ring reclaim from Zaff. */
    drop_all("surok_ring");
    TRY(talk(ZAFF, "reclaim Beacon ring from Zaff"));
    TRY(choose("Can I have another ring?"));
    CHECK("Beacon ring reclaimed post-quest", slot_of(obj("surok_ring")) >= 0);
    return 1;
}

static int tears_of_guthix(void) {
    enum {
        Q = OSRS_QUEST_TEARSOFGUTHIX,
        STILL = 5908,
        HOLE = 5947,
        ROCKS_DOWN = 6672,
        ROCKS_UP = 6673,
        JUNA = 3193,
        LC = 401,
        MAGIC_ROCK = 6669,
        WEEPING = 6660,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];

    /* Lamp oil still + sapphire lantern crafting & lighting. */
    give("bullseye_lantern_empty", 1), give("swamp_tar", 1), give("sapphire", 1), give("tinderbox", 1);
    TRY(use_on_loc("bullseye_lantern_empty", STILL, osrs_world_pack_tile(2937, 3210, 0), 1, "empty bullseye on empty still"));
    CHECK("empty bullseye refused on empty still", slot_of(obj("bullseye_lantern_empty")) >= 0);
    TRY(use_on_loc("swamp_tar", STILL, osrs_world_pack_tile(2937, 3210, 0), 0, "refine swamp tar"));
    TRY(use_on_loc("bullseye_lantern_empty", STILL, osrs_world_pack_tile(2937, 3210, 0), 0, "fill bullseye lantern"));
    CHECK("bullseye lantern filled with lamp oil", slot_of(obj("bullseye_lantern_unlit")) >= 0 && slot_of(obj("swamp_tar")) < 0);

    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 19);
    TRY(use_held("sapphire", "bullseye_lantern_unlit", "sapphire into bullseye at 19 Crafting"));
    CHECK("sapphire swap refused below Crafting 20", slot_of(obj("bullseye_lantern_unlit")) >= 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 20);
    TRY(use_held("sapphire", "bullseye_lantern_unlit", "sapphire into bullseye at 20 Crafting"));
    CHECK("sapphire lantern made and lens returned", slot_of(obj("tog_sapphire_lantern_unlit")) >= 0 && slot_of(obj("bullseye_lantern_lens")) >= 0);

    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 48);
    TRY(use_held("tinderbox", "tog_sapphire_lantern_unlit", "light sapphire lantern at 48 FM"));
    CHECK("sapphire lantern lighting refused below FM 49", slot_of(obj("tog_sapphire_lantern_unlit")) >= 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 49);
    TRY(use_held("tinderbox", "tog_sapphire_lantern_unlit", "light sapphire lantern at 49 FM"));
    CHECK("sapphire lantern lit", slot_of(obj("tog_sapphire_lantern_lit")) >= 0);
    TRY(held_op("tog_sapphire_lantern_lit", 1, "extinguish sapphire lantern"));
    CHECK("sapphire lantern extinguished", slot_of(obj("tog_sapphire_lantern_unlit")) >= 0);
    TRY(use_held("tinderbox", "tog_sapphire_lantern_unlit", "relight sapphire lantern"));
    CHECK("sapphire lantern relit", slot_of(obj("tog_sapphire_lantern_lit")) >= 0);

    /* Lumbridge Swamp Caves entrance: rope required once, light source required to enter. */
    give("rope", 1);
    TRY(click_loc_at(HOLE, osrs_world_pack_tile(3169, 3172, 0), 1, -1, 1, "climb down dark hole without rope"));
    CHECK("dark hole refused without rope tied", ag()->p.y < 4000);
    TRY(use_on_loc("rope", HOLE, osrs_world_pack_tile(3169, 3172, 0), 0, "tie rope on dark hole"));
    CHECK("rope consumed on dark hole", slot_of(obj("rope")) < 0);
    TRY(click_loc_at(HOLE, osrs_world_pack_tile(3169, 3172, 0), 1, -1, 0, "climb down roped dark hole with lit lantern"));
    CHECK("climbed into Lumbridge Swamp Caves", ag()->p.y > 9500);

    /* Chasm climbing rocks: 6673 bidirectional, 6672 west-to-east only. */
    world_agent_place(W, A, 3239, 9525, 2);
    step();
    TRY(click_loc_at(ROCKS_UP, osrs_world_pack_tile(3240, 9525, 2), 1, -1, 0, "climb down chasm rocks 6673"));
    CHECK("climbed east down 6673", at_tile(3241, 9525, 2));
    TRY(click_loc_at(ROCKS_UP, osrs_world_pack_tile(3240, 9525, 2), 1, -1, 0, "climb up chasm rocks 6673"));
    CHECK("climbed west up 6673", at_tile(3239, 9525, 2));
    world_agent_place(W, A, 3240, 9499, 2);
    step();
    TRY(click_loc_at(ROCKS_DOWN, osrs_world_pack_tile(3239, 9499, 2), 1, -1, 0, "try climbing up 6672"));
    CHECK("climbing up 6672 refused", at_tile(3240, 9499, 2));

    /* Low-QP agent refused by Juna. */
    A = 0;
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 1, -1, 1, "low-QP agent talks to Juna"));
    TRY(choose("Okay..."));
    CHECK("low-QP agent refused quest start", var_is(Q, 0));

    /* Eligible agent (A=2, >=43 QP) starts Tears of Guthix. */
    A = 2;
    CHECK("agent 2 has >= 43 QP", osrs_quest_points(ag()->quest) >= 43);
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 1, -1, 1, "start Tears of Guthix with Juna"));
    TRY(choose("Okay..."));
    TRY(choose("Yes."));
    CHECK("Tears of Guthix started", var_is(Q, 1) && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, LC) == 5435);

    /* Attract Light creature across the chasm from north ledge. */
    uint32_t lc_i = WORLD_NONE32;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->s->npc_spawns[i].npc == LC && W->npcs[i].plane == 2) {
            lc_i = i;
            break;
        }
    CHECK("chasm Light creature spawn present", lc_i != WORLD_NONE32);
    world_agent_place(W, A, 3227, 9526, 2);
    step();
    IN[A] = (WorldInput){.handle = lc_i, .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("attract Light creature across chasm"));
    CHECK("Light creature carried agent across chasm", at_tile(3224, 9504, 2));

    /* Mine Magical rocks (Mining 20) and chisel Stone bowl (Crafting 20). */
    give("bronze_pickaxe", 1), give("chisel", 1);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 19);
    TRY(click_loc_at(MAGIC_ROCK, osrs_world_pack_tile(3221, 9499, 2), 1, -1, 1, "mine magical rocks at 19 Mining"));
    CHECK("magical rocks refused below Mining 20", slot_of(obj("tog_stone")) < 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 20);
    TRY(click_loc_at(MAGIC_ROCK, osrs_world_pack_tile(3221, 9499, 2), 1, -1, 0, "mine magical rocks at 20 Mining"));
    CHECK("magic stone mined", slot_of(obj("tog_stone")) >= 0);

    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 19);
    TRY(use_held("chisel", "tog_stone", "carve bowl at 19 Crafting"));
    CHECK("stone bowl refused below Crafting 20", slot_of(obj("tog_bowl")) < 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 20);
    TRY(use_held("chisel", "tog_stone", "carve bowl at 20 Crafting"));
    CHECK("stone bowl crafted", slot_of(obj("tog_bowl")) >= 0 && slot_of(obj("tog_stone")) < 0);

    /* Climb down 6672 and turn in Stone bowl to Juna -> quest complete! */
    world_agent_place(W, A, 3238, 9498, 2);
    step();
    TRY(click_loc_at(ROCKS_DOWN, osrs_world_pack_tile(3239, 9498, 2), 1, -1, 0, "climb down 6672 to Juna"));
    CHECK("climbed down 6672", at_tile(3240, 9498, 2));

    Snapshot before = snap(Q);
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 1, -1, 1, "give Stone bowl to Juna"));
    check_done("tears of guthix", Q, &before);
    CHECK("Juna shows 2ops post-quest", world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, JUNA) == 28929 && slot_of(obj("tog_bowl")) < 0);

    /* Post-quest minigame: hands-full refusal, then Story entry, blue +1 / green -1, stream rotation, lowest-skill XP & cooldown. */
    give("bronze_sword", 1);
    TRY(equip("bronze_sword", 1));
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 2, -1, 0, "Juna Story with sword equipped"));
    CHECK("minigame refused when hands not free", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 0);
    TRY(equip("bronze_sword", 0));

    /* Set all eligible skills >= 20 except Hunter = level 1 (0 XP) so Hunter is strictly lowest eligible skill. */
    for (int s = 0; s < OSRS_SKILL_COUNT; s++)
        if (s != OSRS_SKILL_HUNTER && s != OSRS_SKILL_CONSTRUCTION && s != OSRS_SKILL_SAILING)
            if (ag()->p.base[s] < 20) world_skill_set_level(&ag()->p, (OsrsSkill)s, 20);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HUNTER, 1);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CONSTRUCTION, 1);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SAILING, 1);
    uint32_t hunter_before = ag()->p.xp_tenths[OSRS_SKILL_HUNTER];
    uint32_t qp_now = osrs_quest_points(ag()->quest);

    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 2, -1, 0, "enter Tears of Guthix minigame via Story"));
    CHECK("entered ToG cavern with bowl worn and timer = QP",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 1 && ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 4704 &&
              at_tile(3257, 9517, 2) && osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COUNTDOWN) == qp_now && W->tog.active == 1);

    /* Collect from Blue North wall (3258,9520,2) for 5 ticks -> tears increase. */
    TRY(click_loc_at(WEEPING, osrs_world_pack_tile(3258, 9520, 2), 1, -1, 0, "collect blue tears"));
    for (int t = 0; t < 5; t++) step();
    uint32_t after_blue = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_TEARS);
    CHECK("blue tears increased bowl count", after_blue >= 4);

    /* Collect from Green South wall (3258,9514,2) for 3 ticks -> tears decrease. */
    TRY(click_loc_at(WEEPING, osrs_world_pack_tile(3258, 9514, 2), 1, -1, 0, "collect green tears"));
    for (int t = 0; t < 3; t++) step();
    uint32_t after_green = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_TEARS);
    CHECK("green tears reduced bowl count", after_green < after_blue);

    /* Chase live blue walls until minigame ends (also verifies 16-tick stream rotation). */
    int rotated = 0;
    for (int guard = 0; guard < 500 && osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COLLECTING); guard++) {
        uint32_t w_cur = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_WALL);
        if (W->tog.wall_kind[0] != 1 || W->tog.wall_kind[6] != 2) rotated = 1;
        if (!w_cur || W->tog.wall_kind[w_cur - 1] != 1) {
            for (int i = 0; i < 9; i++)
                if (W->tog.wall_kind[i] == 1) {
                    WorldLoc wl = find_loc(WEEPING, osrs_world_pack_tile(WTOG_WALLS[i].x, WTOG_WALLS[i].y, 2));
                    IN[A] = (WorldInput){.tile = wl.tile, .type = wl.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = wl.shape_angle};
                    break;
                }
        }
        step();
    }
    uint32_t final_tears = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_TEARS);
    CHECK("minigame finished cleanly with stream rotation and bowl stripped",
          rotated && osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 0 && W->tog.active == 0 &&
              ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && at_tile(3251, 9516, 2) && final_tears > after_blue &&
              osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_MAX_TEARS) == final_tears);
    CHECK("exact lowest eligible skill XP awarded (Hunter lvl 1 -> 10.0 XP/tear, Construction/Sailing skipped)",
          ag()->p.xp_tenths[OSRS_SKILL_HUNTER] == hunter_before + final_tears * 100u && ag()->p.xp_tenths[OSRS_SKILL_CONSTRUCTION] == 0 &&
              ag()->p.xp_tenths[OSRS_SKILL_SAILING] == 0);

    /* Weekly + XP/QP cooldown gates verified. */
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 2, -1, 0, "immediate retry refused"));
    CHECK("immediate retry refused (eligible == 4)", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_ELIGIBLE) == 4 &&
                                                          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 0);
    /* Simulate 7 days passing without XP/QP gain -> refused (eligible == 3). */
    W->tick += WTOG_COOLDOWN_TICKS;
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 2, -1, 0, "after 7d without XP/QP refused"));
    CHECK("7d without 100k XP or 1 QP refused (eligible == 3)", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_ELIGIBLE) == 3);
    /* Gain 100k XP and set Hunter to level 30 -> eligible again, 60.0 XP/tear cap! */
    w_stat_advance(W, A, OSRS_SKILL_WOODCUTTING, 1000000u);
    for (int s = 0; s < OSRS_SKILL_COUNT; s++)
        if (s != OSRS_SKILL_CONSTRUCTION && s != OSRS_SKILL_SAILING && ag()->p.base[s] < 35)
            world_skill_set_level(&ag()->p, (OsrsSkill)s, 35);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HUNTER, 30);
    uint32_t h30_before = ag()->p.xp_tenths[OSRS_SKILL_HUNTER];
    uint32_t exp_per_tear = 100u + (h30_before / 10u) / 27u;
    if (exp_per_tear > 600u) exp_per_tear = 600u;
    TRY(click_loc_at(JUNA, osrs_world_pack_tile(3252, 9516, 2), 2, -1, 0, "second visit after 7d + 100k XP"));
    CHECK("second visit entered", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 1);
    for (int guard = 0; guard < 500 && osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_COLLECTING); guard++) {
        uint32_t w_cur = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_WALL);
        if (!w_cur || W->tog.wall_kind[w_cur - 1] != 1) {
            for (int i = 0; i < 9; i++)
                if (W->tog.wall_kind[i] == 1) {
                    WorldLoc wl = find_loc(WEEPING, osrs_world_pack_tile(WTOG_WALLS[i].x, WTOG_WALLS[i].y, 2));
                    IN[A] = (WorldInput){.tile = wl.tile, .type = wl.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = wl.shape_angle};
                    break;
                }
        }
        step();
    }
    uint32_t tears2 = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_TOG_TEARS);
    CHECK("second visit awarded exact level-30 per-tear XP",
          tears2 > 0 && ag()->p.xp_tenths[OSRS_SKILL_HUNTER] == h30_before + tears2 * exp_per_tear);
    return 1;
}

static int shadow_of_the_storm(void) {
    enum {
        Q = OSRS_QUEST_SHADOWOFTHESTORM,
        REEN_AK = 1984, REEN_UZER = 1985, BADDEN_UZER = 1986, DAVE_PORTAL = 1987, DAVE_PASSAGE = 913,
        GOLEM = 6277, SANDSTORM = 1988, PRYSIN = 5083,
        AGRITH_DENATH = 897, AGRITH_MATTHEW = 903, AGRITH_JENNIFER = 905, AGRITH_NAAR = 911, AGRITH_GOLEM_TR = 917,
        STAIRS_DOWN = 6373, STAIRS_UP = 6372, PORTAL_DOOR = 6310, PORTAL_EXIT = 6282, MUSHROOMS = 6311,
        KILN_1 = 10242, KILN_2 = 10243, KILN_3 = 10244, KILN_4 = 10245, RUBBLE = 10249,
    };
    const uint32_t T_KILN[4] = {
        osrs_world_pack_tile(3467, 3123, 0), osrs_world_pack_tile(3478, 3082, 0),
        osrs_world_pack_tile(3472, 3092, 0), osrs_world_pack_tile(3500, 3084, 0),
    };
    const uint32_t KILNS[4] = {KILN_1, KILN_2, KILN_3, KILN_4};
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    wb_clear(&W->banks[A]);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    ag()->c.disease_level = 0;
    ag()->c.prayers_on = 0;
    uint32_t qp0 = osrs_quest_points(ag()->quest);

    /* Prereq gate: Crafting 29 refused, Crafting 30 accepted. */
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 29);
    TRY(talk(REEN_AK, "sots Reen at Crafting 29"));
    CHECK("sots refused at Crafting 29", var_is(Q, 0));
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 30);
    TRY(talk(REEN_AK, "sots Reen start"));
    TRY(choose("Yes."));
    CHECK("sots started (stage 10) with Silverlight", var_is(Q, 10) && slot_of(obj("silverlight")) >= 0 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, BADDEN_UZER) == 895);

    /* Reclaim lost Silverlight from Father Reen. */
    drop_all("silverlight");
    TRY(talk(REEN_AK, "sots Reen reclaim Silverlight"));
    CHECK("sots Silverlight reclaimed", slot_of(obj("silverlight")) >= 0);

    /* Portal blocked by Evil Dave before infiltrating. */
    TRY(op_loc(STAIRS_DOWN, 1, 1, "sots descend Uzer stairs"));
    TRY(op_loc(PORTAL_DOOR, 1, 1, "sots portal blocked at stage 10"));
    CHECK("sots portal blocked before infiltration", ag()->plane == 0);
    TRY(op_loc(STAIRS_UP, 1, 1, "sots climb up to Uzer"));

    /* Father Badden in Uzer -> stage 20. */
    TRY(talk(BADDEN_UZER, "sots Badden stage 10"));
    TRY(choose("Reen sent me."));
    TRY(choose("So what do you want me to do?"));
    TRY(choose("How can I do that?"));
    CHECK("sots stage 20 after Badden", var_is(Q, 20));

    /* Dye desert shirt + robe with black dye and dye Silverlight with black mushroom. */
    give("golem_ink", 2);
    give("desert_shirt", 1);
    give("desert_robe", 1);
    give("blackwizhat", 1);
    TRY(op_loc(MUSHROOMS, 1, 1, "sots pick black mushroom"));
    TRY(use_held("golem_ink", "desert_shirt", "sots dye desert shirt"));
    TRY(use_held("golem_ink", "desert_robe", "sots dye desert robe"));
    CHECK("sots black desert shirt and robe dyed",
          slot_of(obj("agrith_desert_shirt_dyed")) >= 0 && slot_of(obj("agrith_desert_robe_dyed")) >= 0);
    TRY(equip("agrith_desert_shirt_dyed", 1));
    TRY(equip("agrith_desert_robe_dyed", 1));

    /* Evil Dave rejects <3 black items, then rejects shiny Silverlight, then accepts 3 black items + dyed Silverlight. */
    TRY(op_loc(STAIRS_DOWN, 1, 1, "sots descend to Evil Dave"));
    TRY(talk(DAVE_PORTAL, "sots Evil Dave 2 black items"));
    TRY(choose("I want to join your group."));
    TRY(choose("I'm evil!"));
    CHECK("sots Evil Dave rejects 2 black items", var_is(Q, 20) && ag()->plane == 0);

    TRY(equip("blackwizhat", 1));
    TRY(talk(DAVE_PORTAL, "sots Evil Dave shiny Silverlight"));
    TRY(choose("I want to join your group."));
    TRY(choose("I'm evil!"));
    CHECK("sots Evil Dave rejects shiny Silverlight", var_is(Q, 20) && ag()->plane == 0);

    TRY(use_held("golem_mushroom", "silverlight", "sots dye Silverlight"));
    CHECK("sots Silverlight dyed", slot_of(obj("agrith_silverlight_dyed")) >= 0 && slot_of(obj("silverlight")) < 0);
    TRY(talk(DAVE_PORTAL, "sots Evil Dave join cult"));
    TRY(choose("I want to join your group."));
    TRY(choose("I'm evil!"));
    TRY(choose("What do I have to do?"));
    CHECK("sots infiltrated cult (stage 40, plane 2, Reen at Uzer)",
          var_is(Q, 40) && ag()->plane == 2 && owned_of(AGRITH_DENATH) != WORLD_NONE32 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, REEN_UZER) == 893);

    /* Jennifer gives demonic sigil mould; Matthew asks about Josef -> stage 50. */
    TRY(click_owned(AGRITH_JENNIFER, 1, -1, "sots Jennifer sigil mould"));
    TRY(choose("Do you have the demonic sigil mould?"));
    CHECK("sots demonic sigil mould held", slot_of(obj("agrith_sigil_mould")) >= 0);
    TRY(click_owned(AGRITH_MATTHEW, 1, -1, "sots Matthew about Josef"));
    TRY(choose("Do you know what happened to Josef?"));
    CHECK("sots stage 50 after Matthew", var_is(Q, 50));

    /* Exit portal, climb up, ask Clay Golem about last night -> stage 60 (kilns shift to Look-in). */
    TRY(op_loc(PORTAL_EXIT, 1, 1, "sots exit portal"));
    CHECK("sots owned cult despawned on exit", ag()->plane == 0 && owned_of(AGRITH_DENATH) == WORLD_NONE32);
    TRY(op_loc(STAIRS_UP, 1, 1, "sots climb up to golem"));
    TRY(talk(GOLEM, "sots Clay Golem last night"));
    TRY(choose("Did you see anything happen last night?"));
    CHECK("sots stage 60 and kilns look-in", var_is(Q, 60) && world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, KILN_1) == 10246);

    /* Search the 4 broken kilns for Demonic tome and read it. */
    for (int k = 0; k < 4 && slot_of(obj("agrith_book")) < 0; k++)
        TRY(click_loc_at(KILNS[k], T_KILN[k], 1, -1, 1, "sots search kiln"));
    CHECK("sots Demonic tome found", slot_of(obj("agrith_book")) >= 0);
    TRY(held_op("agrith_book", 1, "sots read Demonic tome"));

    /* Re-enter throne room without black outfit -> show tome to Matthew -> stage 80. */
    TRY(equip("blackwizhat", 0));
    TRY(op_loc(STAIRS_DOWN, 1, 1, "sots descend for ritual 1"));
    TRY(op_loc(PORTAL_DOOR, 1, 1, "sots re-enter portal"));
    CHECK("sots entered throne room without black outfit", ag()->plane == 2 && owned_of(AGRITH_MATTHEW) != WORLD_NONE32);
    TRY(click_owned(AGRITH_MATTHEW, 1, -1, "sots show tome to Matthew"));
    CHECK("sots stage 80 ready for ritual 1", var_is(Q, 80));

    /* Ritual 1: wrong backwards incantation rejected; right backwards incantation banishes Denath -> stage 90. */
    give("agrith_sigil", 1);
    TRY(held_op("agrith_sigil", 1, "sots chant ritual 1 wrong"));
    const char* bad1[5] = {"Tarren", "Agrith-Naar", "Caldar", "Camerinthum", "Nahudu"};
    for (int k = 0; k < 5; k++) TRY(choose(bad1[k]));
    CHECK("sots wrong ritual 1 stays stage 80", var_is(Q, 80));

    TRY(held_op("agrith_sigil", 1, "sots chant ritual 1 right"));
    const char* r1[5] = {"Nahudu", "Camerinthum", "Caldar", "Agrith-Naar", "Tarren"};
    for (int k = 0; k < 5; k++) TRY(choose(r1[k]));
    CHECK("sots Denath vanished (stage 90, sandstorms & Eric rubble active)",
          var_is(Q, 90) && owned_of(AGRITH_DENATH) == WORLD_NONE32 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SANDSTORM) == 912 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, RUBBLE) == 10250);

    /* Pick up Denath's sigil, exit portal -> Tanya dies & drops sigil, convince Evil Dave -> Eric's sigil. */
    world_agent_place(W, A, 2720, 4900, 2);
    TRY(take("agrith_sigil", "sots take Denath's sigil"));
    TRY(op_loc(PORTAL_EXIT, 1, 1, "sots exit portal after Denath"));
    TRY(take("agrith_sigil", "sots take Tanya's sigil"));
    CHECK("sots 3 sigils held before Evil Dave", w_inv_count(W, A, obj("agrith_sigil")) == 3);
    TRY(talk(DAVE_PASSAGE, "sots convince Evil Dave in passage"));
    TRY(choose("You've got to get back to the throne room!"));
    CHECK("sots 4 sigils held and passage Dave gone",
          w_inv_count(W, A, obj("agrith_sigil")) == 4 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, DAVE_PASSAGE) == OSRS_QUEST_NONE);

    /* Rally Father Badden, Father Reen, and reprogram Clay Golem with Strange implement. */
    TRY(op_loc(STAIRS_UP, 1, 1, "sots climb up to rally troops"));
    TRY(talk(BADDEN_UZER, "sots rally Badden"));
    CHECK("sots Badden rallied (3 sigils left)",
          w_inv_count(W, A, obj("agrith_sigil")) == 3 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, BADDEN_UZER) == OSRS_QUEST_NONE);
    TRY(talk(REEN_UZER, "sots rally Reen"));
    TRY(choose("Oh, don't be so simple-minded!"));
    CHECK("sots Reen rallied (2 sigils left)",
          w_inv_count(W, A, obj("agrith_sigil")) == 2 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, REEN_UZER) == OSRS_QUEST_NONE);

    give("golem_golemkey", 1);
    TRY(talk(GOLEM, "sots ask golem to join"));
    TRY(choose("I could just reprogram you again."));
    TRY(click_npc(GOLEM, 0, slot_of(obj("golem_golemkey")), "sots remove portal scroll from golem"));
    TRY(talk(GOLEM, "sots give golem sigil"));
    CHECK("sots golem rallied and hidden outside (1 sigil left)",
          w_inv_count(W, A, obj("agrith_sigil")) == 1 && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, GOLEM) == OSRS_QUEST_NONE);

    /* Return to throne room -> all allies present -> Matthew starts ritual 2 -> chant forwards -> Agrith-Naar summoned. */
    TRY(op_loc(STAIRS_DOWN, 1, 1, "sots descend for final fight"));
    TRY(op_loc(PORTAL_DOOR, 1, 1, "sots enter portal for final fight"));
    CHECK("sots golem in throne room", owned_of(AGRITH_GOLEM_TR) != WORLD_NONE32);
    TRY(click_owned(AGRITH_MATTHEW, 1, -1, "sots Matthew ready ritual 2"));
    TRY(choose("Yes."));
    CHECK("sots stage 100 ready for ritual 2", var_is(Q, 100));

    TRY(held_op("agrith_sigil", 1, "sots chant ritual 2 wrong"));
    for (int k = 0; k < 5; k++) TRY(choose(r1[k]));
    CHECK("sots wrong ritual 2 stays stage 100", var_is(Q, 100));

    TRY(held_op("agrith_sigil", 1, "sots chant ritual 2 right"));
    for (int k = 0; k < 5; k++) TRY(choose(bad1[k]));
    uint32_t boss = owned_of(AGRITH_NAAR);
    CHECK("sots Agrith-Naar summoned (stage 110, Matthew killed)",
          var_is(Q, 110) && boss != WORLD_NONE32 && owned_of(AGRITH_MATTHEW) == WORLD_NONE32);

    /* Agrith-Naar mechanics: melee up close, magic vs Protect Melee, Telekinetic Grab pull vs Protect Magic at range. */
    const OsrsNpcDef* ad = &OSRS_NPC_DEFS[W->combat.npc[boss].def];
    world_agent_place(W, A, 2718, 4899, 2);
    ag()->c.prayers_on = 0;
    CHECK("sots Agrith-Naar uses melee up close", world_npc_fight_style(W, &W->npcs[boss], ag(), ad) == ATTACK_STYLE_MELEE);
    ag()->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    CHECK("sots Agrith-Naar switches to magic vs Protect Melee", world_npc_fight_style(W, &W->npcs[boss], ag(), ad) == ATTACK_STYLE_MAGIC);
    world_agent_place(W, A, 2720, 4893, 2);
    ag()->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    W->combat.npc[boss].action_clock = W->tick;
    world_npc_fight(W, boss);
    CHECK("sots Agrith-Naar Telekinetic Grab pulls player into melee range",
          encounter_rect_distance(ag()->p.x, ag()->p.y, 1, W->npcs[boss].x, W->npcs[boss].y, W->npcs[boss].size) == 1);
    ag()->c.prayers_on = 0;

    /* Final-blow check: without Silverlight worn, Agrith-Naar heals to 12 HP; with dyed Silverlight worn in melee range, dies -> Darklight! */
    W->combat.npc[boss].hp = 0;
    world_quest_npc_death(W, A, boss);
    CHECK("sots Agrith-Naar heals to 12 HP without Silverlight", W->combat.npc[boss].hp == 12);

    TRY(equip("agrith_silverlight_dyed", 1));
    W->combat.npc[boss].hp = 0;
    world_quest_npc_death(W, A, boss);
    CHECK("sots Agrith-Naar dies with dyed Silverlight in melee range", W->combat.npc[boss].hp == 0);

    uint32_t str_before = ag()->p.xp_tenths[OSRS_SKILL_STRENGTH];
    TRY(kill_owned(AGRITH_NAAR, "sots kill Agrith-Naar"));
    CHECK("sots Darklight forged and stage 120",
          ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == obj("darklight") && var_is(Q, 120) &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, GOLEM) == 5136 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, SANDSTORM) == OSRS_QUEST_NONE);
    TRY(choose("* Strength *"));
    CHECK("sots complete with +10,000 Strength XP and +1 QP",
          osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE &&
          osrs_quest_points(ag()->quest) == qp0 + 1 &&
          ag()->p.xp_tenths[OSRS_SKILL_STRENGTH] == str_before + 100000);

    /* Post-quest Darklight buyback from Sir Prysin (1,000 coins). */
    TRY(equip("darklight", 0));
    drop_all("darklight");
    give("coins", 1000);
    TRY(talk(PRYSIN, "sots Sir Prysin buyback Darklight"));
    TRY(choose("Yes, please."));
    CHECK("sots Darklight reclaimed from Sir Prysin for 1,000 gp",
          slot_of(obj("darklight")) >= 0 && w_inv_count(W, A, obj("coins")) == 0);
    return 1;
}

static int fairytale_i(void) {
    enum {
        Q = OSRS_QUEST_FAIRYTALE1,
        NPC_MARTIN = 5832, NPC_FRIZZY = 2684, NPC_ELSTAN = 2663, NPC_HESKEL = 2679, NPC_DREVEN = 2674, NPC_TREZNOR = 11957,
        NPC_GODFATHER_MULTI = 5850, NPC_GODFATHER = 5837, NPC_GODFATHER2 = 1840, NPC_NUFF_MULTI = 2968,
        NPC_ZANDAR = 5841, NPC_MORTIFER = 1783, NPC_NATURE_SPIRIT = 944, NPC_TANGLEFOOT = 5848,
        LOC_GROTTO_DOOR = 3516, LOC_GROVE_IN = 11999, LOC_GROVE_OUT = 12004,
    };
    static const char* const NS_ITEMS[31] = {
        "white_berries", "mortmyrepear", "mortmyrebuddingstem", "mortmyremushroom", "nature_talisman",
        "avantoe", "irit_leaf", "blue_dragon_scale", "mosquito_proboscis", "jangerberries",
        "cactus_potato", "crushed_gemstone", "snapdragon", "bucket_supercompost", "volencia_moss",
        "babydragon_bones", "uncut_diamond", "raw_cave_eel", "edible_seaweed", "oystershell",
        "charcoal", "red_vine_worm", "snail_corpse3", "red_spiders_eggs", "mort_slimey_eel",
        "grapes", "uncut_ruby", "tbwt_jogre_bones", "king_worm", "snape_grass", "lime",
    };
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    Snapshot s = snap(Q);

    TRY(talk(NPC_MARTIN, "ft1 start with Martin"));
    TRY(choose("Ask about the quest."));
    TRY(choose("Anything I can help with?"));
    TRY(choose("Yes."));
    CHECK("ft1 started", var_is(Q, 10));

    TRY(talk(NPC_FRIZZY, "ft1 gardener 1"));
    TRY(choose("Are you a member of the Group of Advanced Gardeners?"));
    TRY(talk(NPC_FRIZZY, "ft1 gardener 1 repeat does not double count"));
    TRY(choose("Are you a member of the Group of Advanced Gardeners?"));
    TRY(talk(NPC_MARTIN, "ft1 report rain theory"));
    TRY(choose("Ask about the quest."));
    CHECK("ft1 still stage 10 after 1 gardener", var_is(Q, 10));

    uint16_t rest[4] = {NPC_ELSTAN, NPC_HESKEL, NPC_DREVEN, NPC_TREZNOR};
    for (int k = 0; k < 4; k++) {
        TRY(talk(rest[k], "ft1 gardener"));
        TRY(choose("Are you a member of the Group of Advanced Gardeners?"));
    }
    TRY(talk(NPC_MARTIN, "ft1 report fairies to Martin"));
    TRY(choose("Ask about the quest."));
    CHECK("ft1 sent to Zanaris and Godfather on throne",
          var_is(Q, 20) && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_GODFATHER_MULTI) == NPC_GODFATHER);

    TRY(talk(NPC_GODFATHER_MULTI, "ft1 talk Fairy Godfather"));
    TRY(choose("Where's the Fairy Queen?"));
    CHECK("ft1 Godfather told about Nuff", var_is(Q, 30));

    TRY(talk(NPC_GODFATHER_MULTI, "ft1 Godfather busy"));
    CHECK("ft1 Godfather busy stays 30", var_is(Q, 30));

    TRY(talk(NPC_NUFF_MULTI, "ft1 talk Fairy Nuff"));
    CHECK("ft1 Nuff gave symptoms list", var_is(Q, 40) && slot_of(obj("fairy_symptoms_list")) >= 0);
    TRY(held_op("fairy_symptoms_list", 1, "ft1 read symptoms list"));

    TRY(talk(NPC_ZANDAR, "ft1 talk Zandar Horfyre"));
    CHECK("ft1 Zandar took symptoms list", var_is(Q, 50) && slot_of(obj("fairy_symptoms_list")) < 0);

    TRY(talk(NPC_MORTIFER, "ft1 talk Malignius Mortifer"));
    TRY(choose("I need help with fighting a Tanglefoot."));
    CHECK("ft1 Malignius asked for skull", var_is(Q, 50));

    give("spade", 1);
    world_agent_place(W, A, 3105, 3384, 0);
    TRY(held_op("spade", 1, "ft1 dig Draynor Manor grave"));
    CHECK("ft1 dug Draynor skull", slot_of(obj("fairy_skull")) >= 0);
    TRY(held_op("spade", 1, "ft1 second dig yields no duplicate skull"));
    CHECK("ft1 single Draynor skull", w_inv_count(W, A, obj("fairy_skull")) == 1);

    TRY(talk(NPC_MORTIFER, "ft1 give skull to Malignius"));
    TRY(choose("I was asking you about fighting a Tanglefoot..."));
    OsrsQuestVarRef item1_ref = {OSRS_QUEST_DEFS[Q].progress.varp, 7, 11};
    uint32_t i1 = osrs_quest_var_get(ag()->quest, item1_ref);
    CHECK("ft1 Malignius took skull and rolled 3 items", var_is(Q, 60) && slot_of(obj("fairy_skull")) < 0 && i1 >= 1 && i1 <= 29);

    give("amulet_of_ghostspeak", 1);
    TRY(equip("amulet_of_ghostspeak", 1));
    give("secateurs", 1);
    give(NS_ITEMS[i1 - 1], 1);
    give(NS_ITEMS[i1], 1);
    give(NS_ITEMS[i1 + 1], 1);
    TRY(op_loc(LOC_GROTTO_DOOR, 1, 1, "ft1 enter Nature Grotto"));
    CHECK("ft1 Nature Grotto p1 spawned Nature Spirit", ag()->plane == 1 && owned_of(NPC_NATURE_SPIRIT) != WORLD_NONE32);
    TRY(click_owned(NPC_NATURE_SPIRIT, 1, -1, "ft1 enchant secateurs"));
    CHECK("ft1 Magic secateurs enchanted",
          var_is(Q, 70) && slot_of(obj("fairy_enchanted_secateurs")) >= 0 && slot_of(obj("secateurs")) < 0);

    osrs_obj_inv_del(&ag()->inv, obj("fairy_enchanted_secateurs"), 1);
    give("secateurs", 1);
    give(NS_ITEMS[i1 - 1], 1);
    give(NS_ITEMS[i1], 1);
    give(NS_ITEMS[i1 + 1], 1);
    TRY(click_owned(NPC_NATURE_SPIRIT, 1, -1, "ft1 reclaim lost Magic secateurs"));
    CHECK("ft1 Magic secateurs reclaimed pre-kill", slot_of(obj("fairy_enchanted_secateurs")) >= 0);

    world_agent_place(W, A, 2400, 4379, 0);
    TRY(click_loc_at(LOC_GROVE_IN, osrs_world_pack_tile(2399, 4379, 0), 1, -1, 0, "ft1 enter Shady Grove"));
    uint32_t tf = owned_of(NPC_TANGLEFOOT);
    CHECK("ft1 inside Shady Grove with Tanglefoot", ag()->p.x == 2396 && ag()->p.y == 4379 && tf != WORLD_NONE32);
    CHECK("ft1 Tanglefoot unharmed without Magic secateurs", !world_quest_harms(W, A, tf));
    TRY(equip("fairy_enchanted_secateurs", 1));
    CHECK("ft1 Tanglefoot harmed with Magic secateurs", world_quest_harms(W, A, tf));

    TRY(kill_owned(NPC_TANGLEFOOT, "ft1 kill Tanglefoot"));
    CHECK("ft1 Tanglefoot dead", var_is(Q, 80));
    world_agent_place(W, A, 2375, 4390, 0);
    TRY(take("fairy_queen_secateurs", "ft1 take Queen's secateurs"));
    CHECK("ft1 holds Queen's secateurs", slot_of(obj("fairy_queen_secateurs")) >= 0);

    world_agent_place(W, A, 2396, 4379, 0);
    TRY(click_loc_at(LOC_GROVE_OUT, osrs_world_pack_tile(2397, 4379, 0), 1, -1, 0, "ft1 exit Shady Grove"));
    CHECK("ft1 exited Shady Grove", ag()->p.x == 2400 && ag()->p.y == 4379);

    TRY(talk(NPC_NUFF_MULTI, "ft1 optional Nuff talk before Godfather"));
    TRY(talk(NPC_GODFATHER_MULTI, "ft1 complete with Fairy Godfather"));
    check_done("fairytale i", Q, &s);
    CHECK("ft1 Godfather transitioned to fairy_godfather2 and kept Magic secateurs",
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_GODFATHER_MULTI) == NPC_GODFATHER2 &&
          ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == obj("fairy_enchanted_secateurs") &&
          slot_of(obj("fairy_queen_secateurs")) < 0);

    give("coins", 40000);
    TRY(talk(NPC_MORTIFER, "ft1 buy replacement Magic secateurs"));
    TRY(choose("About those enchanted secateurs again..."));
    TRY(choose("Can I get another set of enchanted secateurs?"));
    TRY(choose("Ok, great."));
    CHECK("ft1 Malignius sold replacement Magic secateurs",
          !w_inv_count(W, A, obj("coins")) && slot_of(obj("fairy_enchanted_secateurs")) >= 0);
    return 1;
}

/* Enter the Abyss: Wilderness Mage -> Varrock Chaos Temple Mage -> Scrying orb charged via 3 essence mine teleporters ->
   Abyssal book + Small pouch + 1,000 Runecraft XP + Abyss unlock -> Abyss teleport (skull, prayer drain, Abyssal bracelet),
   outer-ring obstacles (Passage + Mining rock), Dark Mage pouch repairs + book replacement, and inner-ring rifts. */
static int enter_the_abyss(void) {
    enum {
        Q = OSRS_QUEST_MINIQUEST_ENTERTHEABYSS,
        WILDY_MAGE = 3228,
        VARROCK_MAGE = 3229,
        DARK_MAGE = 2583,
        AIR_RIFT = 25378,
        CHAOS_RIFT = 24976,
        COSMIC_RIFT = 24974,
        DEATH_RIFT = 25035,
    };
    static const uint32_t MULTIS[12] = {26187, 26188, 26189, 26190, 26191, 26192, 26208, 26250, 26251, 26252, 26253, 26574};
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);

    /* Saradomin item blocks speaking to Wilderness Mage. */
    give("monkrobetop", 1);
    TRY(equip("monkrobetop", 1));
    TRY(talk(WILDY_MAGE, "eta wildy mage refuses Saradomin attire"));
    CHECK("eta refused with monk robe top", var_is(Q, 0) && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, VARROCK_MAGE) == OSRS_QUEST_NONE);

    /* Start miniquest with Wilderness Mage -> Varrock Chaos Temple Mage appears. */
    TRY(equip("monkrobetop", 0));
    TRY(talk(WILDY_MAGE, "eta start at wildy mage"));
    TRY(choose("Alright, I'll go."));
    CHECK("eta stage 1 and Varrock mage visible", var_is(Q, 1) && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, VARROCK_MAGE) == 2582);

    /* Varrock Mage refuses Saradomin attire, then offers Scrying orb on deal. */
    TRY(equip("monkrobetop", 1));
    TRY(talk(VARROCK_MAGE, "eta Varrock mage refuses Saradomin attire"));
    CHECK("eta Varrock mage refused god item", var_is(Q, 1));
    TRY(equip("monkrobetop", 0));
    drop_all("monkrobetop");

    TRY(talk(VARROCK_MAGE, "eta Varrock mage intro"));
    TRY(choose("Where do you get your runes from?"));
    TRY(choose("Maybe I could make it worth your while?"));
    TRY(choose("I did it so that I could then steal their secrets."));
    TRY(choose("Deal."));
    CHECK("eta stage 2 with scrying orb", var_is(Q, 2) && slot_of(obj("scrying_orb_empty")) >= 0);

    /* Lost scrying orb replacement. */
    drop_all("scrying_orb_empty");
    TRY(talk(VARROCK_MAGE, "eta replace lost scrying orb"));
    CHECK("eta lost scrying orb replaced", slot_of(obj("scrying_orb_empty")) >= 0);

    /* Charge scrying orb across 3 distinct Rune Essence Mine teleporters (duplicate teleporter does not double-count). */
    world_abyss_on_ess_tele(W, A, 0);
    world_abyss_on_ess_tele(W, A, 0);
    world_abyss_on_ess_tele(W, A, 1);
    CHECK("eta 2 distinct teleporters not full yet", slot_of(obj("scrying_orb_empty")) >= 0 && slot_of(obj("scrying_orb_full")) < 0);
    world_abyss_on_ess_tele(W, A, 4);
    CHECK("eta 3rd distinct teleporter fills scrying orb", slot_of(obj("scrying_orb_full")) >= 0 && slot_of(obj("scrying_orb_empty")) < 0);

    /* Turn in filled scrying orb -> complete miniquest, +1,000 RC XP, Abyssal book, Small pouch, Abyss unlock. */
    uint32_t rc_before = ag()->p.xp_tenths[OSRS_SKILL_RUNECRAFT];
    TRY(talk(VARROCK_MAGE, "eta turn in filled scrying orb"));
    TRY(choose("I'd better be off."));
    CHECK("eta miniquest complete with rewards and unlock",
          osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE &&
          ag()->p.xp_tenths[OSRS_SKILL_RUNECRAFT] == rc_before + 10000 &&
          slot_of(obj("rcu_instruction_book")) >= 0 &&
          slot_of(obj("rcu_pouch_small")) >= 0 &&
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ABYSS) &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, WILDY_MAGE) == 2581);

    /* Read Abyssal book and test Small pouch Fill / Empty. */
    TRY(held_op("rcu_instruction_book", 1, "eta read Abyssal book"));
    give("blankrune_high", 5);
    TRY(held_op("rcu_pouch_small", 1, "eta fill small pouch"));
    CHECK("eta small pouch filled with 3 pure essence",
          w_inv_count(W, A, obj("blankrune_high")) == 2 &&
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SMALL_ESSENCE_POUCH) == 3);
    TRY(held_op("rcu_pouch_small", 3, "eta empty small pouch"));
    CHECK("eta small pouch emptied back to 5 pure essence",
          w_inv_count(W, A, obj("blankrune_high")) == 5 &&
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SMALL_ESSENCE_POUCH) == 0);

    /* Abyss teleport: skulls for 1,000 ticks, drains Prayer to 0, clears active prayers, lands in Abyss outer ring. */
    world_skill_set_level(&ag()->p, OSRS_SKILL_PRAYER, 43);
    ag()->c.prayers = ag()->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    ag()->c.skull_until = 0;
    TRY(click_npc(WILDY_MAGE, 4, -1, "eta wildy mage Teleport"));
    uint32_t gen = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_RCU_ABYSSAL_GENERATOR);
    CHECK("eta teleported to Abyss skulled with 0 prayer",
          ag()->p.x >= 3010 && ag()->p.x <= 3070 && ag()->p.y >= 4805 && ag()->p.y <= 4860 &&
          ag()->p.current[OSRS_SKILL_PRAYER] == 0 && ag()->c.prayers == 0 &&
          ag()->c.skull_until > W->tick && gen < 12);

    /* Abyssal bracelet prevents skulling and loses 1 charge. */
    ag()->c.skull_until = 0;
    give("jewl_runerunning_bracelet_5", 1);
    TRY(equip("jewl_runerunning_bracelet_5", 1));
    TRY(click_npc(WILDY_MAGE, 4, -1, "eta bracelet teleport"));
    CHECK("eta Abyssal bracelet blocks skull and uses 1 charge",
          ag()->c.skull_until == 0 && ag()->worn.obj[OSRS_WEARPOS_HANDS] == obj("jewl_runerunning_bracelet_4"));
    TRY(equip("jewl_runerunning_bracelet_4", 0));

    /* Outer-ring Passage obstacle -> inner ring, then Mining rock obstacle -> +25 Mining XP & inner ring. */
    gen = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_RCU_ABYSSAL_GENERATOR);
    TRY(op_loc(MULTIS[(gen + 6) % 12], 1, 1, "eta Abyss passage"));
    CHECK("eta Passage entered Abyss inner ring", ag()->p.x >= 3024 && ag()->p.x <= 3054 && ag()->p.y >= 4818 && ag()->p.y <= 4846);

    osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_RCU_ABYSSAL_GENERATOR, 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 99);
    give("bronze_pickaxe", 1);
    uint32_t mine_xp0 = ag()->p.xp_tenths[OSRS_SKILL_MINING];
    TRY(op_loc(MULTIS[1], 1, 1, "eta Abyss mine rock"));
    CHECK("eta Mining rock succeeded with +25 XP into inner ring",
          ag()->p.xp_tenths[OSRS_SKILL_MINING] == mine_xp0 + 250 && ag()->p.x == 3033 && ag()->p.y == 4820);

    /* Dark Mage repairs degraded pouch and replaces lost Abyssal book. */
    give("rcu_pouch_medium_degrade", 1);
    TRY(click_npc(DARK_MAGE, 3, -1, "eta dark mage Repairs"));
    CHECK("eta dark mage repaired degraded medium pouch",
          slot_of(obj("rcu_pouch_medium")) >= 0 && slot_of(obj("rcu_pouch_medium_degrade")) < 0);
    drop_all("rcu_instruction_book");
    TRY(talk(DARK_MAGE, "eta dark mage replace book"));
    TRY(choose("I need your help with something."));
    TRY(choose("Can I have another Abyssal book?"));
    CHECK("eta dark mage replaced lost Abyssal book", slot_of(obj("rcu_instruction_book")) >= 0);

    /* Inner-ring Runecrafting rifts: Air, Chaos shortcut, Cosmic (Lost City done), Death (blocked). */
    TRY(op_loc(AIR_RIFT, 1, 1, "eta Air rift"));
    CHECK("eta Air rift landed at Air Altar", ag()->p.x == 2841 && ag()->p.y == 4830 && ag()->plane == 0);
    TRY(op_loc(CHAOS_RIFT, 1, 1, "eta Chaos rift"));
    CHECK("eta Chaos rift landed at Chaos Altar shortcut", ag()->p.x == 2269 && ag()->p.y == 4840 && ag()->plane == 0);
    TRY(op_loc(COSMIC_RIFT, 1, 1, "eta Cosmic rift"));
    CHECK("eta Cosmic rift landed at Cosmic Altar", ag()->p.x == 2142 && ag()->p.y == 4813 && ag()->plane == 0);
    TRY(op_loc(DEATH_RIFT, 1, 1, "eta Death rift blocked"));
    CHECK("eta Death rift blocked without Mourning's End Part II", ag()->p.x >= 3024 && ag()->p.x <= 3056 && ag()->p.y >= 4818 && ag()->p.y <= 4846);
    return 1;
}

/* Wanted!: Sir Tiffy -> Sir Amik (joke squire + Asgarnian Ale loop) -> Sir Tiffy crisis -> Sir Amik deputise ->
   Commorb (crafted + destroy/replace + Contact + Playback) -> Lord Daquarius (kill Black Knight) + Varrock Chaos
   Temple Mage (20 pure essence) -> Canifis + 7-stop Solus chase (random locations, Teleother Camelot, Champions'
   Guild, Flames of Zamorak non-lethal rescue, Dorgeshuun Mines, summoned level 32 Black Knight, Rune Essence Mine
   final Solus Dellagar battle) -> Solus's hat recovery & turn-in -> 1 QP, 5,000 Slayer XP, White equipment wear
   unlock, White Knight rank kill tracking, and Sir Vyvin White Knight Armoury. */
static int wanted(void) {
    enum {
        Q = OSRS_QUEST_WANTED,
        NPC_TIFFY = 4687,
        NPC_VYVIN = 4736,
        NPC_DAQUARIUS = 4929,
        VARROCK_MAGE = 3229,
        NPC_BK = 516,
        NPC_WK = 1798,
        NPC_SUMMONED_BK = 4959,
        NPC_SOLUS = 4962,
    };
    static const uint16_t RAND_LOC[16][2] = {
        {0, 0},
        {2556, 3078}, /* 1 Yanille Dragon Inn */
        {3109, 3163}, /* 2 Wizards' Tower */
        {3428, 3555}, /* 3 Slayer Tower */
        {2957, 3508}, /* 4 Goblin Village */
        {3304, 3211}, /* 5 Al Kharid Ali Morrisane */
        {2662, 3305}, /* 6 Ardougne Market */
        {2796, 3158}, /* 7 Brimhaven Pub */
        {2466, 3496}, /* 8 Grand Tree */
        {2441, 3090}, /* 9 Castle Wars */
        {2645, 3675}, /* 10 Rellekka */
        {3081, 3247}, /* 11 Draynor Village */
        {3224, 9547}, /* 12 Lumbridge Swamp Caves Giant Frogs */
        {2465, 3227}, /* 13 Shrine of Scorpius */
        {2645, 3488}, /* 14 McGrubor's Wood */
        {2925, 3162}, /* 15 Musa Point */
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    Snapshot s = snap(Q);

    /* White equipment wear gate is blocked before Wanted!. */
    give("white_platebody", 1);
    TRY(held_op("white_platebody", 2, "wanted try equip white_platebody before quest"));
    CHECK("wanted white platebody blocked before quest", ag()->worn.obj[OSRS_WEARPOS_TORSO] == OSRS_OBJ_NONE);
    drop_all("white_platebody");

    /* Start Wanted! with Sir Tiffy and hear the ruse plan -> stage 2. */
    TRY(talk(NPC_TIFFY, "wanted start with Sir Tiffy"));
    TRY(choose("Do you have any jobs for me yet?"));
    TRY(choose("Yes."));
    TRY(choose("Ask about the Wanted! Quest"));
    TRY(choose("What am I supposed to be doing again?"));
    CHECK("wanted started and plan heard (stage 2)", var_is(Q, 2));

    /* Sir Amik joke squire path + Asgarnian Ale loop -> Sir Tiffy announces crisis -> stage 4. */
    TRY(talk(NPC_AMIK, "wanted accept squire joke"));
    TRY(choose("Yes please!"));
    CHECK("wanted joke squire accepted (stage 3)", var_is(Q, 3));
    give("asgarnian_ale", 1);
    TRY(talk(NPC_AMIK, "wanted give Asgarnian ale as squire"));
    CHECK("wanted Asgarnian ale consumed in squire loop", slot_of(obj("asgarnian_ale")) < 0 && var_is(Q, 3));

    TRY(talk(NPC_TIFFY, "wanted tiffy crisis after squire joke"));
    TRY(choose("Ask about the Wanted! Quest"));
    CHECK("wanted crisis announced (stage 4)", var_is(Q, 4));

    /* Sir Amik deputises player -> stage 5. */
    TRY(talk(NPC_AMIK, "wanted Sir Amik deputises player"));
    TRY(choose("Sure, I'll help you!"));
    CHECK("wanted deputised (stage 5)", var_is(Q, 5));

    /* Craft Commorb with law rune + slayer gem + molten glass -> stage 6, test Destroy + free replacement. */
    give("lawrune", 1);
    give("slayer_gem", 1);
    give("molten_glass", 1);
    TRY(talk(NPC_TIFFY, "wanted make Commorb"));
    TRY(choose("Ask about the Wanted! Quest"));
    TRY(choose("Have One Made"));
    TRY(choose("Yes"));
    CHECK("wanted Commorb crafted (stage 6)",
          var_is(Q, 6) && slot_of(obj("wanted_crystal_ball")) >= 0 && slot_of(obj("lawrune")) < 0);

    TRY(held_op("wanted_crystal_ball", 5, "wanted destroy Commorb"));
    CHECK("wanted Commorb destroyed", slot_of(obj("wanted_crystal_ball")) < 0);
    TRY(talk(NPC_TIFFY, "wanted replace lost Commorb"));
    TRY(choose("Ask about the Wanted! Quest"));
    CHECK("wanted Commorb replaced free by Sir Tiffy", slot_of(obj("wanted_crystal_ball")) >= 0);

    /* Contact Savant -> stage 7; Playback record inside White Knights' Castle. */
    TRY(held_op("wanted_crystal_ball", 2, "wanted contact Savant"));
    TRY(choose("Current Assignment"));
    CHECK("wanted Savant briefed (stage 7)", var_is(Q, 7));

    world_agent_place(W, A, 2970, 3340, 0);
    TRY(held_op("wanted_crystal_ball", 4, "wanted playback inside castle"));
    TRY(choose("Current Assignment"));
    TRY(choose("Solus Observation Record 1"));

    /* Taverley Dungeon: Lord Daquarius refuses -> kill Black Knight -> Daquarius confesses fur hint. */
    world_agent_place(W, A, 2892, 9680, 0);
    TRY(talk(NPC_DAQUARIUS, "wanted first talk to Lord Daquarius"));
    TRY(kill_npc(NPC_BK, "wanted kill Black Knight near Daquarius"));
    CHECK("wanted Black Knight kill tracked (+1)", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_KILLS) == 1);
    TRY(talk(NPC_DAQUARIUS, "wanted Daquarius confesses fur hint"));

    /* Varrock Chaos Temple Mage: refuses Saradomin gear, rejects < 20 essence, accepts 20 pure essence -> Canifis deduced (stage 8). */
    give("monkrobetop", 1);
    TRY(equip("monkrobetop", 1));
    TRY(talk(VARROCK_MAGE, "wanted Zammy mage refuses Saradomin robe"));
    TRY(equip("monkrobetop", 0));
    drop_all("monkrobetop");

    TRY(talk(VARROCK_MAGE, "wanted ask Zammy mage about Solus"));
    TRY(choose("Solus Dellagar."));
    give("blankrune_high", 5);
    TRY(talk(VARROCK_MAGE, "wanted short essence rejected"));
    TRY(choose("Solus Dellagar."));
    CHECK("wanted short essence rejected", w_inv_count(W, A, obj("blankrune_high")) == 5 && var_is(Q, 7));

    give("blankrune_high", 15);
    TRY(talk(VARROCK_MAGE, "wanted pay 20 pure essence"));
    TRY(choose("Solus Dellagar."));
    CHECK("wanted Canifis deduced (stage 8)", var_is(Q, 8) && w_inv_count(W, A, obj("blankrune_high")) == 0);

    /* Stop 1: Canifis (negative scan elsewhere first, then briefing + scan -> step 1 + random loc 1..15). */
    world_agent_place(W, A, 3222, 3218, 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted negative scan in Lumbridge"));
    CHECK("wanted negative scan stayed at step 0", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_STEP) == 0);

    world_agent_place(W, A, 3493, 3485, 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted Canifis intro scan"));
    TRY(held_op("wanted_crystal_ball", 1, "wanted Canifis scan Solus"));
    uint32_t loc1 = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_LOC);
    CHECK("wanted Stop 1 Canifis rolled random loc",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_STEP) == 1 && loc1 >= 1 && loc1 <= 15);

    /* Stop 2: Random #1 -> Teleother Camelot + Blue cape + step 2. */
    world_agent_place(W, A, RAND_LOC[loc1][0], RAND_LOC[loc1][1], 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted Stop 2 scan"));
    CHECK("wanted Stop 2 Teleother Camelot + Blue cape",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_STEP) == 2 &&
          ag()->p.x == 2757 && ag()->p.y == 3477 && slot_of(obj("blue_cape")) >= 0);

    /* Stop 3: Champions' Guild -> Smoke Barrage + step 3 + random loc 1..15. */
    world_agent_place(W, A, 3189, 3358, 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted Stop 3 Champions' Guild scan"));
    uint32_t loc2 = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_LOC);
    CHECK("wanted Stop 3 Champions' Guild rolled random loc",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_STEP) == 3 && loc2 >= 1 && loc2 <= 15);

    /* Stop 4: Random #2 -> Flames of Zamorak non-lethal damage + rescue to Falador Castle + Bone spear + step 4. */
    int16_t hp_before = ag()->p.current[OSRS_SKILL_HITPOINTS];
    world_agent_place(W, A, RAND_LOC[loc2][0], RAND_LOC[loc2][1], 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted Stop 4 scan"));
    CHECK("wanted Stop 4 Flames of Zamorak non-lethal + rescue + Bone spear",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_STEP) == 4 &&
          ag()->p.current[OSRS_SKILL_HITPOINTS] < hp_before && ag()->p.current[OSRS_SKILL_HITPOINTS] >= 1 &&
          ag()->p.x == 2970 && ag()->p.y == 3342 && slot_of(obj("cave_goblin_bone_spear")) >= 0);

    /* Stop 5: Dorgeshuun Mines -> Woman disguise + stun + step 5 + random loc 1..15. */
    world_agent_place(W, A, 3319, 9616, 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted Stop 5 Dorgeshuun Mines scan"));
    uint32_t loc3 = osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_LOC);
    CHECK("wanted Stop 5 Dorgeshuun Mines rolled random loc",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_STEP) == 5 && loc3 >= 1 && loc3 <= 15);

    /* Stop 6: Random #3 -> summons level 32 Black Knight -> kill -> 20 noted pure essence + stage 9. */
    world_agent_place(W, A, RAND_LOC[loc3][0], RAND_LOC[loc3][1], 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted Stop 6 scan summons Black Knight"));
    CHECK("wanted Stop 6 summoned Black Knight",
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_STEP) == 6 &&
          world_quest_owned(W, A, NPC_SUMMONED_BK) != WORLD_NONE32);
    TRY(kill_owned(NPC_SUMMONED_BK, "wanted kill summoned Black Knight"));
    CHECK("wanted Stop 6 Black Knight dead -> stage 9 + noted pure essence",
          var_is(Q, 9) && w_inv_count(W, A, obj("cert_blankrune_high")) >= 20);

    /* Stop 7: Rune Essence Mine -> Savant traps Solus -> kill Solus -> stage 10 + Solus's hat + Varrock return. */
    world_agent_place(W, A, 2910, 4832, 0);
    TRY(held_op("wanted_crystal_ball", 1, "wanted Stop 7 Rune Essence Mine confrontation"));
    CHECK("wanted Solus spawned in Rune Essence Mine", world_quest_owned(W, A, NPC_SOLUS) != WORLD_NONE32);
    TRY(kill_owned(NPC_SOLUS, "wanted defeat Solus Dellagar"));
    CHECK("wanted Solus defeated -> stage 10 + Solus's hat + Varrock return",
          var_is(Q, 10) && slot_of(obj("wanted_solus_trophy")) >= 0 && ag()->p.x == 3253 && ag()->p.y == 3401);

    /* Lost Solus's hat replaced via Savant Contact. */
    drop_all("wanted_solus_trophy");
    TRY(held_op("wanted_crystal_ball", 2, "wanted recover lost Solus's hat from Savant"));
    TRY(choose("Current Assignment"));
    CHECK("wanted Savant replaced lost Solus's hat", slot_of(obj("wanted_solus_trophy")) >= 0);

    /* Turn in Solus's hat to Sir Amik -> quest complete (+1 QP, +5,000 Slayer XP, +100 White Knight kills, wear unlock). */
    TRY(talk(NPC_AMIK, "wanted turn in Solus's hat to Sir Amik"));
    check_done("wanted", Q, &s);
    CHECK("wanted rewards: White equipment unlock + 101 White Knight kills",
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_WHITE_EQUIPMENT) &&
          osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_KILLS) == 101);

    /* White equipment now wearable. */
    give("white_platebody", 1);
    TRY(equip("white_platebody", 1));
    CHECK("wanted white platebody wearable after quest", ag()->worn.obj[OSRS_WEARPOS_TORSO] == obj("white_platebody"));
    TRY(equip("white_platebody", 0));

    /* White Knight kill demotion/restoration check + Sir Vyvin refuses when demoted below 100. */
    TRY(kill_npc(NPC_WK, "wanted kill White Knight (-1 score)"));
    TRY(kill_npc(NPC_WK, "wanted kill second White Knight (-1 score -> 99)"));
    CHECK("wanted White Knight kills demoted score to 99", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_KILLS) == 99);
    TRY(talk(NPC_VYVIN, "wanted Sir Vyvin refuses when demoted below 100"));
    TRY(choose("Do you have anything to trade?"));

    TRY(kill_npc(NPC_BK, "wanted kill Black Knight back to 100"));
    CHECK("wanted Black Knight kill restored Novice (100)", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_WANTED_KILLS) == 100);
    return 1;
}

static int boss_lairs_and_wyson(void) {
    enum { WYSON = 5422, MOLE_HILL = 12202, MOLE_ROPE = 12230, KBD_IN = 1816, KBD_OUT = 1817 };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);

    /* Falador Park mole hill spade Dig -> Mole Lair (1752,5237,0) and exit rope -> (2985,3316,0). */
    give("spade", 1);
    world_agent_place(W, A, 2989, 3378, 0);
    step();
    TRY(held_op("spade", 1, "dig Falador Park mole hill with spade"));
    CHECK("spade dig on mole hill teleports into Mole Lair", at_tile(1752, 5237, 0));

    world_agent_place(W, A, 2999, 3374, 0);
    step();
    TRY(use_on_loc("spade", MOLE_HILL, osrs_world_pack_tile(2999, 3375, 0), 1, "use spade on mole hill"));
    CHECK("use spade on mole hill teleports into Mole Lair", at_tile(1752, 5237, 0));

    world_agent_place(W, A, 1752, 5137, 0);
    step();
    TRY(click_loc_at(MOLE_ROPE, osrs_world_pack_tile(1752, 5136, 0), 1, -1, 0, "climb Mole Lair exit rope"));
    CHECK("Mole Lair exit rope climbs out to Falador", at_tile(2985, 3316, 0));

    /* Wyson the gardener mole parts exchange (unnoted + noted -> 72% seed / 20% ring / 8% empty nests). */
    osrs_obj_inv_clear(&ag()->inv);
    give("mole_claw", 3);
    give("mole_skin", 2);
    give("cert_mole_claw", 10);
    give("cert_mole_skin", 10);
    TRY(talk(WYSON, "talk to Wyson with mole parts"));
    TRY(choose("Yes, I will trade the mole parts."));
    uint32_t seed_n = w_inv_count(W, A, obj("bird_nest_decentseeds_jan2019"));
    uint32_t ring_n = w_inv_count(W, A, obj("bird_nest_ring"));
    uint32_t empty_n = w_inv_count(W, A, obj("bird_nest_empty"));
    uint32_t left = w_inv_count(W, A, obj("mole_claw")) + w_inv_count(W, A, obj("mole_skin")) +
                    w_inv_count(W, A, obj("cert_mole_claw")) + w_inv_count(W, A, obj("cert_mole_skin"));
    CHECK("Wyson trades 25 unnoted+noted mole parts for 25 independently rolled bird nests",
          left == 0 && seed_n + ring_n + empty_n == 25 && (seed_n > 0) + (ring_n > 0) + (empty_n > 0) >= 2);

    /* Large noted stack caps cleanly at inventory space without dropping overflow. */
    osrs_obj_inv_clear(&ag()->inv);
    give("cert_mole_skin", 50);
    TRY(click_npc(WYSON, 0, slot_of(obj("cert_mole_skin")), "use noted mole skin on Wyson"));
    uint32_t cap_nests = w_inv_count(W, A, obj("bird_nest_decentseeds_jan2019")) + w_inv_count(W, A, obj("bird_nest_ring")) +
                         w_inv_count(W, A, obj("bird_nest_empty"));
    CHECK("Wyson noted stack fills inventory cleanly (27 nests, 23 noted skins kept)",
          cap_nests == 27 && w_inv_count(W, A, obj("cert_mole_skin")) == 23);

    /* KBD levers both ways (Wilderness lvl 42 <-> non-Wilderness multi-combat KBD Lair). */
    osrs_obj_inv_clear(&ag()->inv);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];
    world_agent_place(W, A, 3067, 10253, 0);
    step();
    CHECK("outside KBD lever is Wilderness", (osrs_world_area(W->s, (uint32_t)ag()->p.x, (uint32_t)ag()->p.y, 0) & OSRS_WORLD_AREA_WILDERNESS) != 0);
    TRY(click_loc_at(KBD_IN, osrs_world_pack_tile(3067, 10253, 0), 1, -1, 0, "pull KBD lever in"));
    uint32_t lair_area = osrs_world_area(W->s, (uint32_t)ag()->p.x, (uint32_t)ag()->p.y, 0);
    CHECK("KBD lever in teleports into non-Wilderness multi-combat KBD lair",
          at_tile(2271, 4680, 0) && (lair_area & OSRS_WORLD_AREA_MULTI) && !(lair_area & OSRS_WORLD_AREA_WILDERNESS));
    TRY(click_loc_at(KBD_OUT, osrs_world_pack_tile(2271, 4680, 0), 1, -1, 0, "pull KBD lever out"));
    CHECK("KBD lever out returns to Wilderness cavern",
          at_tile(3067, 10254, 0) && (osrs_world_area(W->s, (uint32_t)ag()->p.x, (uint32_t)ag()->p.y, 0) & OSRS_WORLD_AREA_WILDERNESS));
    return 1;
}

static int ft2_dial(uint32_t loc_id, uint32_t tile, const char* a, const char* b, const char* c, const char* what) {
    TRY(click_loc_at(loc_id, tile, 2, -1, 1, what));
    TRY(choose(a));
    TRY(choose(b));
    TRY(choose(c));
    return 1;
}

static int fairytale_ii(void) {
    enum {
        Q = OSRS_QUEST_FAIRYTALE2,
        NPC_MARTIN = 5832, NPC_GODFATHER_MULTI = 5850, NPC_NUFF_MULTI = 2968, NPC_NUFF_HIDEOUT = 2969,
        NPC_VERY_WISE = 2970, NPC_QUEEN_HIDEOUT = 2971, NPC_FIXIT = 1860, NPC_FIXIT_2OPS = 7333,
        NPC_COORD = 5835, NPC_CHEF = 5856, NPC_COW = 5842, NPC_SHEEP = 5843, NPC_GATEKEEPER = 5840,
        NPC_COSMIC = 1835, NPC_STARFLOWER = 1857, NPC_GORAK = 1834, NPC_ADVISOR = 1847, NPC_QUEEN2 = 1842,
        LOC_HOMEHUB = 29560, LOC_MINORHUB = 29495, LOC_CERT_FLOOR = 16315, LOC_SHELF_CERT = 16222,
        LOC_SHELF_EMPTY = 16216, LOC_SIGN = 16307, LOC_QUEEN_BED = 16316, LOC_QUEEN_BED2 = 16306,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 40);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FARMING, 49);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HERBLORE, 57);
    Snapshot s = snap(Q);

    /* Fairy rings are locked before Godfather gives permission. */
    give("dramen_staff", 1);
    TRY(equip("dramen_staff", 1));
    CHECK("ft2 fairy ring unlock closed before quest", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_FAIRY_RINGS));
    TRY(click_loc_at(LOC_HOMEHUB, osrs_world_pack_tile(2412, 4434, 0), 2, -1, 1, "ft2 ring before permission"));
    CHECK("ft2 ring blocked before permission", !at_menu());

    /* Talk to Martin -> stage 10 (still NOT_STARTED because unstartedstate=10). */
    TRY(talk(NPC_MARTIN, "ft2 talk Martin first"));
    TRY(choose("Ask about the quest."));
    CHECK("ft2 stage 10 still not started", var_is(Q, 10) && osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_NOT_STARTED);

    /* Re-talk immediately -> impatient, stays 10. */
    TRY(talk(NPC_MARTIN, "ft2 talk Martin early"));
    TRY(choose("Ask about the quest."));
    CHECK("ft2 early re-talk stays 10", var_is(Q, 10));

    /* Wait 500 ticks, decline once, then accept -> stage 20 (IN_PROGRESS, Nuff's grotto ransacked). */
    for (int t = 0; t < 500; t++) step();
    TRY(talk(NPC_MARTIN, "ft2 Martin decline"));
    TRY(choose("Ask about the quest."));
    TRY(choose("No."));
    CHECK("ft2 decline stays 10", var_is(Q, 10));
    TRY(talk(NPC_MARTIN, "ft2 Martin start"));
    TRY(choose("Ask about the quest."));
    TRY(choose("Yes."));
    CHECK("ft2 started stage 20 and Nuff hidden in Zanaris",
          var_is(Q, 20) && osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_IN_PROGRESS &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_NUFF_MULTI) == OSRS_QUEST_NONE);

    /* Ransacked grotto: search empty shelf, take certificate -> stage 30, lose & re-find on broken shelf. */
    TRY(click_loc_at(LOC_SHELF_EMPTY, osrs_world_pack_tile(2384, 4471, 0), 1, -1, 1, "ft2 search wrong shelf"));
    CHECK("ft2 wrong shelf gives no cert", slot_of(obj("fairytale2_nuffs_certificate")) < 0);
    TRY(click_loc_at(LOC_CERT_FLOOR, osrs_world_pack_tile(2389, 4471, 0), 1, -1, 1, "ft2 take Nuff cert"));
    CHECK("ft2 took cert and stage 30", var_is(Q, 30) && slot_of(obj("fairytale2_nuffs_certificate")) >= 0);
    osrs_obj_inv_del(&ag()->inv, obj("fairytale2_nuffs_certificate"), 1);
    TRY(click_loc_at(LOC_SHELF_CERT, osrs_world_pack_tile(2389, 4472, 0), 1, -1, 1, "ft2 recover cert from shelf"));
    CHECK("ft2 recovered cert from shelf", slot_of(obj("fairytale2_nuffs_certificate")) >= 0);

    /* Read + study certificate, NPC reactions, read Cosmic Rune Altar sign. */
    TRY(held_op("fairytale2_nuffs_certificate", 1, "ft2 read cert"));
    TRY(held_op("fairytale2_nuffs_certificate", 2, "ft2 study cert"));
    TRY(click_npc(NPC_CHEF, 0, slot_of(obj("fairytale2_nuffs_certificate")), "ft2 show cert to chef"));
    TRY(click_npc(NPC_COW, 0, slot_of(obj("fairytale2_nuffs_certificate")), "ft2 show cert to cow"));
    TRY(click_npc(NPC_SHEEP, 0, slot_of(obj("fairytale2_nuffs_certificate")), "ft2 show cert to sheep"));
    TRY(click_npc(NPC_GATEKEEPER, 0, slot_of(obj("fairytale2_nuffs_certificate")), "ft2 show cert to gatekeeper"));
    TRY(click_npc(NPC_GODFATHER_MULTI, 0, slot_of(obj("fairytale2_nuffs_certificate")), "ft2 show cert to godfather"));
    TRY(click_loc_at(LOC_SIGN, osrs_world_pack_tile(2409, 4369, 0), 1, -1, 1, "ft2 read rune temple sign"));

    /* Godfather unlocks Fairy Rings at stage 40 BEFORE any 40/49/57 skill checks. */
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 1);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FARMING, 1);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HERBLORE, 1);
    TRY(talk(NPC_GODFATHER_MULTI, "ft2 Godfather decline first"));
    TRY(choose("Where is the Fairy Queen?"));
    TRY(choose("Do you have any idea who could have done this?"));
    TRY(choose("Where could she have been taken to?"));
    TRY(choose("No, there's no chance of that happening."));
    CHECK("ft2 Godfather decline stays 30", var_is(Q, 30));
    TRY(talk(NPC_GODFATHER_MULTI, "ft2 Godfather agree"));
    TRY(choose("Oh, okay then."));
    CHECK("ft2 stage 40 unlocked Fairy Rings without skill reqs",
          var_is(Q, 40) && world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_FAIRY_RINGS));

    /* Talk to Co-ordinator and Fairy Fixit. */
    TRY(talk(NPC_COORD, "ft2 talk Co-ordinator"));
    TRY(choose("The fairy rings."));
    TRY(talk(NPC_FIXIT, "ft2 talk Fairy Fixit"));
    TRY(choose("Why are you carrying that toolbox?"));

    /* Fairy Ring checks: staff required, BIP + Zanaris return + Last-destination + unattached + quest-gated + Lunar staff. */
    osrs_obj_worn_clear(&ag()->worn);
    TRY(click_loc_at(LOC_HOMEHUB, osrs_world_pack_tile(2412, 4434, 0), 2, -1, 1, "ft2 ring without staff"));
    CHECK("ft2 ring blocked without staff", !at_menu());
    give("lunar_moonclan_liminal_staff", 1);
    TRY(equip("lunar_moonclan_liminal_staff", 1));
    TRY(ft2_dial(LOC_HOMEHUB, osrs_world_pack_tile(2412, 4434, 0), "B", "I", "P", "ft2 dial BIP with Lunar staff"));
    CHECK("ft2 BIP landed at Mort Myre island", ag()->p.x == 3410 && ag()->p.y == 3324 && ag()->plane == 0);
    TRY(click_loc_at(LOC_MINORHUB, osrs_world_pack_tile(3410, 3324, 0), 1, -1, 1, "ft2 minor ring back to Zanaris"));
    CHECK("ft2 minor ring returned to Zanaris", ag()->p.x == 2412 && ag()->p.y == 4434 && ag()->plane == 0);
    TRY(click_loc_at(LOC_HOMEHUB, osrs_world_pack_tile(2412, 4434, 0), 3, -1, 1, "ft2 Last-destination BIP"));
    CHECK("ft2 Last-destination returned to BIP", ag()->p.x == 3410 && ag()->p.y == 3324 && ag()->plane == 0);
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(3410, 3324, 0), "A", "I", "P", "ft2 unattached AIP"));
    CHECK("ft2 unattached code stays put", abs((int)ag()->p.x - 3410) <= 3 && abs((int)ag()->p.y - 3324) <= 3 && ag()->plane == 0);
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(3410, 3324, 0), "C", "L", "R", "ft2 gated CLR"));
    CHECK("ft2 gated CLR blocked without Monkey Madness I", abs((int)ag()->p.x - 3410) <= 3 && abs((int)ag()->p.y - 3324) <= 3 && ag()->plane == 0);

    /* Hideout sequence: AIR -> DLR -> DJQ -> AJS. */
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(3410, 3324, 0), "A", "I", "R", "ft2 seq AIR"));
    CHECK("ft2 AIR island", ag()->p.x == 2700 && ag()->p.y == 3247);
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2700, 3247, 0), "D", "L", "R", "ft2 seq DLR"));
    CHECK("ft2 DLR island", ag()->p.x == 2213 && ag()->p.y == 3099);
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2213, 3099, 0), "D", "J", "Q", "ft2 seq DJQ"));
    CHECK("ft2 DJQ stays at DLR", abs((int)ag()->p.x - 2213) <= 3 && abs((int)ag()->p.y - 3099) <= 3 && ag()->plane == 0);
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2213, 3099, 0), "A", "J", "S", "ft2 seq AJS to Hideout"));
    CHECK("ft2 reached Fairy Resistance Hideout", ag()->p.x == 2328 && ag()->p.y == 4426);

    /* Talk to Fairy Nuff in Hideout -> stage 45, Fairy Very Wise visible. */
    TRY(talk(NPC_NUFF_HIDEOUT, "ft2 talk Nuff in Hideout"));
    CHECK("ft2 stage 45 and Fairy Very Wise visible",
          var_is(Q, 45) && world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_VERY_WISE) == NPC_ADVISOR);

    /* Pickpocket Godfather: blocked at 39 Thieving, succeeds at 40 -> Queen's secateurs (stage 50). */
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 39);
    TRY(click_npc(NPC_GODFATHER_MULTI, 3, -1, "ft2 pickpocket Godfather too low"));
    CHECK("ft2 pickpocket blocked at 39 Thieving", var_is(Q, 45) && slot_of(obj("fairy_queen_secateurs2")) < 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 40);
    TRY(click_npc(NPC_GODFATHER_MULTI, 3, -1, "ft2 pickpocket Godfather"));
    CHECK("ft2 pickpocketed Queen's secateurs", var_is(Q, 50) && slot_of(obj("fairy_queen_secateurs2")) >= 0);

    /* Return Queen's secateurs to Fairy Nuff -> stage 70, Queen stretcher transitions to fairy2_stretcher_queen2. */
    TRY(talk(NPC_NUFF_HIDEOUT, "ft2 give secateurs to Nuff"));
    CHECK("ft2 stage 70 and stretcher updated",
          var_is(Q, 70) && slot_of(obj("fairy_queen_secateurs2")) < 0 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, LOC_QUEEN_BED) == LOC_QUEEN_BED2);

    /* Cosmic Plane (CKP): Cosmic Being + Starflower blocked at 48 Farming, picked at 49. */
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2328, 4426, 0), "C", "K", "P", "ft2 dial CKP"));
    CHECK("ft2 landed on Cosmic Plane with Starflower",
          ag()->p.x == 2075 && ag()->p.y == 4848 && owned_of(NPC_STARFLOWER) != WORLD_NONE32);
    TRY(talk(NPC_COSMIC, "ft2 talk Cosmic Being"));
    TRY(choose("I'm looking for a Star Flower."));
    world_skill_set_level(&ag()->p, OSRS_SKILL_FARMING, 48);
    TRY(click_owned(NPC_STARFLOWER, 1, -1, "ft2 pick Starflower too low"));
    CHECK("ft2 Starflower blocked at 48 Farming", slot_of(obj("fairytale2_flower_herbs")) < 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FARMING, 49);
    TRY(click_owned(NPC_STARFLOWER, 1, -1, "ft2 pick Starflower"));
    CHECK("ft2 picked Star flower", slot_of(obj("fairytale2_flower_herbs")) >= 0 && owned_of(NPC_STARFLOWER) == WORLD_NONE32);

    /* Gorak Plane (DIR): kill Gorak -> drops Gorak claws. */
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2075, 4848, 0), "D", "I", "R", "ft2 dial DIR"));
    CHECK("ft2 landed on Gorak Plane", ag()->p.x == 3038 && ag()->p.y == 5348);
    TRY(kill_npc(NPC_GORAK, "ft2 kill Gorak"));
    TRY(take("fairytale2_gorak_claws", "ft2 take Gorak claws"));
    CHECK("ft2 looted Gorak claws", slot_of(obj("fairytale2_gorak_claws")) >= 0);

    /* Cure the Fairy Queen with Magic essence(3) -> stage 90 complete, 2 QP, 3500 Herb XP, 2500 Thiev XP, Antique lamp. */
    world_skill_set_level(&ag()->p, OSRS_SKILL_HERBLORE, 57);
    give("3dosemagicess", 1);
    TRY(use_on_loc("3dosemagicess", LOC_QUEEN_BED, osrs_world_pack_tile(2351, 4457, 0), 1, "ft2 cure Fairy Queen"));
    check_done("fairytale ii", Q, &s);
    CHECK("ft2 potion decanted, Queen awake, Fixit 2-ops",
          slot_of(obj("2dosemagicess")) >= 0 && slot_of(obj("3dosemagicess")) < 0 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_QUEEN_HIDEOUT) == NPC_QUEEN2 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, NPC_FIXIT) == NPC_FIXIT_2OPS);

    /* Antique lamp: refuses skill < 30, grants 2,500 XP on skill >= 30. */
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 1);
    TRY(held_op("twocats_rewardlamp", 1, "ft2 rub lamp on low skill"));
    TRY(choose("Support"));
    TRY(choose("Slayer"));
    CHECK("ft2 lamp kept when skill < 30", slot_of(obj("twocats_rewardlamp")) >= 0);
    uint32_t att_xp = ag()->p.xp_tenths[OSRS_SKILL_ATTACK];
    TRY(held_op("twocats_rewardlamp", 1, "ft2 rub lamp on Attack"));
    TRY(choose("Combat"));
    TRY(choose("Attack"));
    CHECK("ft2 lamp granted 2500 Attack XP",
          slot_of(obj("twocats_rewardlamp")) < 0 && ag()->p.xp_tenths[OSRS_SKILL_ATTACK] == att_xp + 25000u);

    /* Post-quest: Hideout sequence works without Nuff's certificate. */
    drop_all("fairytale2_nuffs_certificate");
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2328, 4426, 0), "A", "I", "R", "ft2 post AIR"));
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2700, 3247, 0), "D", "L", "R", "ft2 post DLR"));
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2213, 3099, 0), "D", "J", "Q", "ft2 post DJQ"));
    TRY(ft2_dial(LOC_MINORHUB, osrs_world_pack_tile(2213, 3099, 0), "A", "J", "S", "ft2 post AJS"));
    CHECK("ft2 post-quest Hideout without cert", ag()->p.x == 2328 && ag()->p.y == 4426);
    return 1;
}

static int boss_lairs(void) {
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    uint8_t prev_retal = ag()->c.auto_retaliate;
    ag()->c.auto_retaliate = 0;
    ag()->c.in_n = 0;
    ag()->c.toxin = 0;
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;

    world_agent_place(W, A, 1847, 9920, 0);
    step();
    TRY(click_loc_at(34898, osrs_world_pack_tile(1847, 9919, 0), 1, -1, 0, "forthos web without blade"));
    CHECK("forthos web blocks without blade or Aranea boots", ag()->p.x == 1847 && ag()->p.y == 9920);

    give("knife", 1);
    TRY(click_loc_at(34898, osrs_world_pack_tile(1847, 9919, 0), 1, -1, 0, "forthos web slash with knife"));
    CHECK("forthos web passes with knife", ag()->p.x == 1847 && ag()->p.y == 9919);

    osrs_obj_inv_clear(&ag()->inv);
    ag()->worn.obj[OSRS_WEARPOS_FEET] = obj("aranea_boots");
    ag()->worn.count[OSRS_WEARPOS_FEET] = 1;
    TRY(click_loc_at(34898, osrs_world_pack_tile(1847, 9919, 0), 1, -1, 0, "forthos web pass back with Aranea boots"));
    CHECK("forthos web passes with Aranea boots", ag()->p.x == 1847 && ag()->p.y == 9920);

    osrs_obj_worn_clear(&ag()->worn);
    world_agent_place(W, A, 1841, 9912, 0);
    step();
    TRY(click_loc_at(34858, osrs_world_pack_tile(1841, 9912, 0), 1, -1, 0, "enter Sarachnis crypt"));
    CHECK("entered Sarachnis crypt", ag()->p.x == 1841 && ag()->p.y == 9911 && ag()->plane == 0);
    TRY(click_loc_at(34858, osrs_world_pack_tile(1841, 9912, 0), 2, -1, 0, "exit Sarachnis crypt"));
    CHECK("exited Sarachnis crypt", ag()->p.x == 1841 && ag()->p.y == 9912 && ag()->plane == 0);

    world_agent_place(W, A, 3293, 3848, 0);
    step();
    TRY(click_loc_at(47140, osrs_world_pack_tile(3291, 3849, 0), 1, -1, 0, "enter Callisto Den"));
    CHECK("entered Callisto's Den", ag()->p.x == 3359 && ag()->p.y == 10334 && ag()->plane == 0);
    world_agent_place(W, A, 3359, 10317, 0);
    step();
    TRY(click_loc_at(47122, osrs_world_pack_tile(3358, 10315, 0), 1, -1, 0, "exit Callisto Den"));
    CHECK("exited Callisto's Den", ag()->p.x == 3293 && ag()->p.y == 3848 && ag()->plane == 0);

    world_agent_place(W, A, 3116, 3675, 0);
    step();
    TRY(click_loc_at(47141, osrs_world_pack_tile(3115, 3676, 0), 1, -1, 0, "enter Artio Hunter's End"));
    CHECK("entered Hunter's End", ag()->p.x == 1759 && ag()->p.y == 11550 && ag()->plane == 0);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
    ag()->c.in_n = 0;
    world_agent_place(W, A, 1759, 11533, 0);
    step();
    TRY(click_loc_at(47122, osrs_world_pack_tile(1758, 11531, 0), 1, -1, 0, "exit Artio Hunter's End"));
    CHECK("exited Hunter's End", ag()->p.x == 3116 && ag()->p.y == 3675 && ag()->plane == 0);

    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
    ag()->c.in_n = 0;
    world_agent_place(W, A, 3322, 3793, 0);
    step();
    TRY(click_loc_at(47077, osrs_world_pack_tile(3321, 3794, 0), 1, -1, 0, "enter Venenatis Silk Chasm"));
    CHECK("entered Silk Chasm", ag()->p.x == 3423 && ag()->p.y == 10212 && ag()->plane == 2);
    world_agent_place(W, A, 3423, 10184, 2);
    step();
    TRY(click_loc_at(47000, osrs_world_pack_tile(3422, 10183, 2), 1, -1, 0, "exit Venenatis Silk Chasm"));
    CHECK("exited Silk Chasm", ag()->p.x == 3322 && ag()->p.y == 3793 && ag()->plane == 0);

    world_agent_place(W, A, 3184, 3743, 0);
    step();
    TRY(click_loc_at(47078, osrs_world_pack_tile(3183, 3744, 0), 1, -1, 0, "enter Spindel Webweaver's Den"));
    CHECK("entered Webweaver's Den", ag()->p.x == 1631 && ag()->p.y == 11556 && ag()->plane == 2);
    world_agent_place(W, A, 1631, 11528, 2);
    step();
    TRY(click_loc_at(47000, osrs_world_pack_tile(1630, 11527, 2), 1, -1, 0, "exit Spindel Webweaver's Den"));
    CHECK("exited Webweaver's Den", ag()->p.x == 3184 && ag()->p.y == 3743 && ag()->plane == 0);
    ag()->c.auto_retaliate = prev_retal;
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
    ag()->c.in_n = 0;
    return 1;
}

/* The Slug Menace: Sir Tiffy upgrades Commorb -> Commorb v2 -> Col. O'Niall -> Holgart + Brother Maledict +
   Mayor Hobb (Commorb v2 scan) -> O'Niall -> Witchaven Dungeon hidden wall, Agility shortcut, approach & scan
   Imposing Doors (Door transcription + Dead sea slug pickup + Playback recovery) -> Jorral translates Mahey'ish
   Medron / Mother Mallum -> O'Niall -> possessed Maledict -> Desk Page 1 + Lovecraft Page 2 + possessed O'Niall
   3 torn fragments -> swamp paste rejected by Savant -> Jeb ferry to Fishing Platform -> Bailey renders Dead sea
   slug into Sea slug glue -> glue fragments into Page 3 -> shape 5 blank runes -> empower at Air/Water/Earth/Fire/
   Mind altars -> place all 5 on Imposing Doors -> Slug Prince fight (ranged immune, melee kill) -> Mother Mallum
   cutscene & Savant emergency teleport to Falador Park -> Sir Tiffy completion (+1 QP, +3,500 Crafting/Runecraft/
   Thieving XP, Proselyte armour wear unlock & M/F harness unpack). */
static int slug_menace(void) {
    enum {
        Q = OSRS_QUEST_SLUGMENACE,
        NPC_TIFFY = 4687,
        NPC_ONIALL = 6242,
        NPC_HOBB = 6243,
        NPC_MALEDICT = 6244,
        NPC_LOVECRAFT = 4789,
        NPC_HOLGART = 5071,
        NPC_JEB_LAND = 6252,
        NPC_JEB_PLAT = 6241,
        NPC_BAILEY = 5066,
        NPC_JORRAL = 3490,
        NPC_PRINCE = 4797,
        LOC_DESK = 18224,
        LOC_WALL = 19124,
        LOC_CAVE_EXIT = 18412,
        LOC_SHORTCUT = 18416,
        LOC_DOORS = 18413,
        AIR_ALTAR = 34760,
        MIND_ALTAR = 34761,
        WATER_ALTAR = 34762,
        EARTH_ALTAR = 34763,
        FIRE_ALTAR = 34764,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_HUNTER; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SEASLUG].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SEASLUG].endstate);
    Snapshot s = snap(Q);

    /* Proselyte armour wear gate blocked before quest. */
    give("basic_tk_rank2_body", 1);
    TRY(held_op("basic_tk_rank2_body", 2, "smn try equip proselyte hauberk before quest"));
    CHECK("smn proselyte hauberk blocked before quest", ag()->worn.obj[OSRS_WEARPOS_TORSO] == OSRS_OBJ_NONE);
    drop_all("basic_tk_rank2_body");

    /* Start quest with Sir Tiffy Cashien holding Commorb -> upgrades to Commorb v2 (stage 1). */
    give("wanted_crystal_ball", 1);
    TRY(talk(NPC_TIFFY, "smn start with Sir Tiffy"));
    TRY(choose("Do you have any jobs for me yet?"));
    TRY(choose("Yes."));
    CHECK("smn started (stage 1) with Commorb v2", var_is(Q, 1) && slot_of(obj("slug2_crystal_ball")) >= 0 && slot_of(obj("wanted_crystal_ball")) < 0);

    /* Commorb v2 Contact & Playback. */
    TRY(held_op("slug2_crystal_ball", 2, "smn contact Savant at stage 1"));
    TRY(held_op("slug2_crystal_ball", 4, "smn playback Witchaven dossier"));
    TRY(choose("Current Assignment"));
    TRY(choose("Witchaven"));
    TRY(choose("Dossier on Witchaven"));

    /* Col. O'Niall briefing -> stage 2. */
    TRY(talk(NPC_ONIALL, "smn talk to Col. O'Niall"));
    TRY(choose("Who are the important people in Witchaven?"));
    TRY(choose("That's enough for now."));
    CHECK("smn briefed by O'Niall (stage 2)", var_is(Q, 2));

    /* Investigate Holgart, Brother Maledict, and Mayor Hobb (+ scan Hobb). */
    TRY(talk(NPC_HOLGART, "smn talk to Holgart"));
    TRY(talk(NPC_MALEDICT, "smn talk to Brother Maledict"));
    TRY(choose("That's enough for now."));
    TRY(talk(NPC_HOBB, "smn talk to Mayor Hobb"));
    TRY(choose("I'm here to relax."));
    TRY(choose("Nothing at the moment thanks."));
    world_agent_place(W, A, 2710, 3292, 0);
    TRY(held_op("slug2_crystal_ball", 1, "smn scan Mayor Hobb with Commorb v2"));

    /* Report back to Col. O'Niall -> stage 3 (investigate shrine). */
    TRY(talk(NPC_ONIALL, "smn report investigation to O'Niall"));
    CHECK("smn shrine investigation unlocked (stage 3)", var_is(Q, 3));

    /* Witchaven Dungeon hidden wall push & enter -> drops Dead sea slug at 2352,5095,0. */
    TRY(op_loc(LOC_WALL, 1, 1, "smn push hidden wall in Witchaven Dungeon"));
    TRY(op_loc(LOC_WALL, 1, 1, "smn enter hidden wall into secret section"));
    CHECK("smn entered secret dungeon section", ag()->p.x == 2323 && ag()->p.y == 5104);

    /* Agility shortcut both ways. */
    for (int k = 0; k < 10 && ag()->p.x < 2333; k++) {
        world_agent_place(W, A, 2330, 5096, 0);
        TRY(op_loc(LOC_SHORTCUT, 1, 0, "smn climb through Agility shortcut east"));
    }
    CHECK("smn shortcut crossed east", ag()->p.x == 2333 && ag()->p.y == 5096);
    for (int k = 0; k < 10 && ag()->p.x > 2330; k++) {
        world_agent_place(W, A, 2333, 5096, 0);
        TRY(op_loc(LOC_SHORTCUT, 1, 0, "smn climb through Agility shortcut west"));
    }
    CHECK("smn shortcut crossed west", ag()->p.x == 2330 && ag()->p.y == 5096);

    /* Approach Imposing Doors by walking into smn_door_north -> Savant prompts scan (stage 4), Scan -> Door transcription (stage 5). */
    world_agent_place(W, A, 2351, 5103, 0);
    IN[A] = (WorldInput){.click = WORLD_CLICK_WALK, .tile = osrs_world_pack_tile(2351, 5101, 0)};
    for (int t = 0; t < 10 && !var_is(Q, 4); t++) step();
    if (ag()->modal == WORLD_MODAL_DIALOG) TRY(act("smn Savant approach prompt"));
    CHECK("smn approached Imposing Doors (stage 4)", var_is(Q, 4));
    world_agent_place(W, A, 2351, 5095, 0);
    TRY(held_op("slug2_crystal_ball", 1, "smn scan Imposing Doors"));
    CHECK("smn scanned doors -> stage 5 + Door transcription", var_is(Q, 5) && slot_of(obj("slug2_transcript")) >= 0);

    /* Pick up Dead sea slug from 2352,5095,0. */
    TRY(take("slug2_seaslug_young", "smn pick up Dead sea slug"));
    CHECK("smn Dead sea slug held", slot_of(obj("slug2_seaslug_young")) >= 0);

    /* Test lost Door transcription recovery via Commorb v2 Playback. */
    drop_all("slug2_transcript");
    TRY(held_op("slug2_crystal_ball", 4, "smn recover Door transcription via Playback"));
    TRY(choose("Current Assignment"));
    TRY(choose("Receive Glyph Transcription"));
    CHECK("smn Door transcription recovered", slot_of(obj("slug2_transcript")) >= 0);

    /* Exit secret section via cave entrance. */
    TRY(op_loc(LOC_CAVE_EXIT, 1, 1, "smn exit secret dungeon section"));
    CHECK("smn exited secret dungeon section", ag()->p.x == 2700 && ag()->p.y == 9688);

    /* Jorral translates Door transcription -> Savant Mother Mallum briefing (stage 7). */
    TRY(talk(NPC_JORRAL, "smn talk to Jorral"));
    TRY(choose("Translations"));
    CHECK("smn Jorral + Savant briefing (stage 7)", var_is(Q, 7) && slot_of(obj("slug2_transcript")) < 0);

    /* Report Mother Mallum to O'Niall -> stage 8; possessed Maledict -> stage 9. */
    TRY(talk(NPC_ONIALL, "smn tell O'Niall about Mother Mallum"));
    CHECK("smn O'Niall sends to Maledict (stage 8)", var_is(Q, 8));
    TRY(talk(NPC_MALEDICT, "smn talk to possessed Brother Maledict"));
    CHECK("smn Maledict asks for 3 pages (stage 9)", var_is(Q, 9));

    /* Collect Page 1 (desk), Page 2 (Lovecraft), Fragments 1-3 (possessed O'Niall). */
    TRY(op_loc(LOC_DESK, 1, 1, "smn search Mayor Hobb's desk for Page 1"));
    TRY(talk(NPC_LOVECRAFT, "smn get Page 2 from Ezekial Lovecraft"));
    TRY(talk(NPC_ONIALL, "smn get 3 fragments from possessed O'Niall"));
    CHECK("smn collected pages 1, 2 and 3 fragments",
          slot_of(obj("slug2_page1")) >= 0 && slot_of(obj("slug2_page2")) >= 0 &&
              slot_of(obj("slug2_page4a")) >= 0 && slot_of(obj("slug2_page4b")) >= 0 && slot_of(obj("slug2_page4c")) >= 0);

    /* Use swamp paste on fragment -> Savant stops you (stage 10). */
    give("swamppaste", 1);
    TRY(use_held("swamppaste", "slug2_page4a", "smn try swamp paste on fragment"));
    CHECK("smn Savant rejects swamp paste (stage 10)", var_is(Q, 10));
    drop_all("swamppaste");

    /* Sail to Fishing Platform via Jeb -> Bailey makes Sea slug glue -> return via Jeb. */
    TRY(talk(NPC_JEB_LAND, "smn sail to Fishing Platform via Jeb"));
    CHECK("smn arrived at Fishing Platform", ag()->p.x == 2782 && ag()->p.y == 3273);
    TRY(talk(NPC_BAILEY, "smn Bailey cooks Dead sea slug into glue"));
    CHECK("smn received Sea slug glue", slot_of(obj("slug2_slug_paste")) >= 0 && slot_of(obj("slug2_seaslug_young")) < 0);
    TRY(talk(NPC_JEB_PLAT, "smn return to Witchaven via Jeb"));
    TRY(choose("Okay, let's go back."));
    CHECK("smn returned to Witchaven", ag()->p.x == 2722 && ag()->p.y == 3305);

    /* Glue fragments into Page 3 -> stage 11. */
    TRY(use_held("slug2_slug_paste", "slug2_page4a", "smn glue fragments into Page 3"));
    CHECK("smn Page 3 glued (stage 11)", var_is(Q, 11) && slot_of(obj("slug2_page3")) >= 0 && slot_of(obj("slug2_page4a")) < 0);

    /* Shape & empower all 5 runes at their Runecrafting altars. */
    give("chisel", 1);
    static const struct { const char* page; uint8_t op; const char* blank; const char* emp; uint32_t altar; } RUNES[5] = {
        {"slug2_page1", 2, "slug2_rune_earth_blank", "slug2_rune_earth", EARTH_ALTAR},
        {"slug2_page1", 3, "slug2_rune_air_blank", "slug2_rune_air", AIR_ALTAR},
        {"slug2_page2", 2, "slug2_rune_fire_blank", "slug2_rune_fire", FIRE_ALTAR},
        {"slug2_page2", 3, "slug2_rune_water_blank", "slug2_rune_water", WATER_ALTAR},
        {"slug2_page3", 2, "slug2_rune_mind_blank", "slug2_rune_mind", MIND_ALTAR},
    };
    for (int r = 0; r < 5; r++) {
        for (int tries = 0; tries < 20 && slot_of(obj(RUNES[r].emp)) < 0; tries++) {
            if (slot_of(obj(RUNES[r].blank)) < 0) {
                give("blankrune_high", 1);
                TRY(held_op(RUNES[r].page, RUNES[r].op, "smn shape blank rune"));
            }
            if (slot_of(obj(RUNES[r].blank)) >= 0) TRY(use_on_loc(RUNES[r].blank, RUNES[r].altar, 0, 1, "smn empower rune at altar"));
        }
        CHECK("smn empowered quest rune", slot_of(obj(RUNES[r].emp)) >= 0);
    }
    drop_all("chisel");
    drop_all("slug2_page1");
    drop_all("slug2_page2");
    drop_all("slug2_page3");

    /* Place all 5 empowered runes on Imposing Doors -> stage 12, enters lair, spawns Slug Prince. */
    world_agent_place(W, A, 2351, 5094, 0);
    for (int r = 0; r < 5; r++) TRY(use_on_loc(RUNES[r].emp, LOC_DOORS, 0, 0, "smn place empowered rune on Imposing Doors"));
    CHECK("smn doors unsealed -> stage 12 + Slug Prince spawned",
          var_is(Q, 12) && ag()->p.x == 2351 && ag()->p.y == 5091 && owned_of(NPC_PRINCE) != WORLD_NONE32);

    /* Ranged attack on Slug Prince is blocked (melee-only). */
    uint32_t prince = owned_of(NPC_PRINCE);
    int prince_hp0 = world_npc_hp(W, prince);
    give("shortbow", 1);
    give("rune_arrow", 10);
    TRY(equip("shortbow", 1));
    TRY(equip("rune_arrow", 1));
    IN[A] = (WorldInput){.handle = prince, .click = WORLD_CLICK_NPC, .op = 2};
    for (int t = 0; t < 12; t++) step();
    CHECK("smn Slug Prince immune to ranged attacks", world_npc_hp(W, prince) == prince_hp0);
    TRY(equip("shortbow", 0));
    TRY(equip("rune_arrow", 0));
    drop_all("shortbow");
    drop_all("rune_arrow");

    /* Kill Slug Prince with melee -> Mother Mallum cutscene + Savant emergency teleport to Falador Park (stage 13). */
    give("rune_scimitar", 1);
    TRY(equip("rune_scimitar", 1));
    TRY(fight(prince, "smn defeat Slug Prince with melee"));
    for (int t = 0; t < 40 && ag()->modal != WORLD_MODAL_DIALOG; t++) step();
    if (ag()->modal == WORLD_MODAL_DIALOG) TRY(act("smn Mother Mallum cutscene and emergency teleport"));
    CHECK("smn Slug Prince slain -> stage 13 + Falador Park return",
          var_is(Q, 13) && ag()->p.x == 2996 && ag()->p.y == 3375);

    /* Report to Sir Tiffy Cashien -> quest complete (+1 QP, +3,500 Crafting/Runecraft/Thieving XP, Proselyte unlock). */
    s = snap(Q);
    TRY(talk(NPC_TIFFY, "smn turn in to Sir Tiffy"));
    TRY(choose("Slug Menace."));
    check_done("slug_menace", Q, &s);
    CHECK("smn Proselyte armour unlock open", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_PROSELYTE_ARMOUR));

    /* Test Proselyte harness M & F unpack and equipping all 4 Proselyte pieces. */
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    give("basic_tk_pack_orange", 1);
    TRY(held_op("basic_tk_pack_orange", 1, "smn unpack proselyte harness m"));
    CHECK("smn harness m unpacked",
          slot_of(obj("basic_tk_rank2_helm")) >= 0 && slot_of(obj("basic_tk_rank2_body")) >= 0 && slot_of(obj("basic_tk_rank2_legs")) >= 0);
    TRY(equip("basic_tk_rank2_helm", 1));
    TRY(equip("basic_tk_rank2_body", 1));
    TRY(equip("basic_tk_rank2_legs", 1));
    CHECK("smn proselyte sallet/hauberk/cuisse equipped",
          ag()->worn.obj[OSRS_WEARPOS_HAT] == obj("basic_tk_rank2_helm") &&
              ag()->worn.obj[OSRS_WEARPOS_TORSO] == obj("basic_tk_rank2_body") &&
              ag()->worn.obj[OSRS_WEARPOS_LEGS] == obj("basic_tk_rank2_legs"));

    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    give("basic_tk_pack_female", 1);
    TRY(held_op("basic_tk_pack_female", 1, "smn unpack proselyte harness f"));
    TRY(equip("basic_tk_rank2_plateskirt", 1));
    CHECK("smn proselyte tasset equipped", ag()->worn.obj[OSRS_WEARPOS_LEGS] == obj("basic_tk_rank2_plateskirt"));
    return 1;
}

static int cabin_fever(void) {
    enum {
        Q = OSRS_QUEST_CABINFEVER,
        TEACH_PUB = 4011, TEACH_PORT_SHIP = 4013, TEACH_BATTLE = 4014,
        TEACH_MLH_PUB = 4015, TEACH_MLH_SHIP = 4016, CHARLEY = 4017, CAVEY_DAVEY = 1052,
        GANGPLANK_ON = 11209, GANGPLANK_OFF = 11210, GANGPLANK_MLH_ON = 11211, GANGPLANK_MLH_OFF = 11212,
        CANNON_MULTI = 11213, HOLE1 = 11221, HOLE2 = 11222, HOLE3 = 11223,
        CRATE = 11227, CHEST = 11230, BARREL = 11233, STORAGE = 11236,
        ENEMY_BARREL = 11237, ENEMY_FUSE = 11241, NET_DOWN = 11244, OUR_BARREL = 11245,
        REPAIR_LOCKER = 11246, REPAIR_LOCKER_OPEN = 11247, GUN_LOCKER = 11248, GUN_LOCKER_OPEN = 11249,
        SAIL = 11297, LADDER_UP = 11308, LADDER_DOWN = 11309, NET_UP = 11310,
    };
    const uint32_t LAD_OURS_UP = osrs_world_pack_tile(1815, 4836, 0);
    const uint32_t LAD_OURS_DOWN = osrs_world_pack_tile(1815, 4836, 1);
    const uint32_t LAD_ENEMY_UP = osrs_world_pack_tile(1824, 4829, 0);
    const uint32_t LAD_ENEMY_DOWN = osrs_world_pack_tile(1824, 4829, 1);
    const uint32_t NET_OURS_UP = osrs_world_pack_tile(1816, 4831, 1);
    const uint32_t NET_ENEMY_UP = osrs_world_pack_tile(1823, 4834, 1);
    const uint32_t SAIL_OURS = osrs_world_pack_tile(1816, 4830, 2);
    const uint32_t SAIL_ENEMY = osrs_world_pack_tile(1821, 4835, 2);
    A = 0;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = ag()->p.base[OSRS_SKILL_HITPOINTS];

    /* Gate: cannot board The Adventurous or start Cabin Fever without prereqs. */
    TRY(op_loc(GANGPLANK_ON, 1, 1, "gangplank blocks boarding before starting"));
    CHECK("still on Port Phasmatys dock before quest", ag()->plane == 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 41);
    TRY(talk(TEACH_PUB, "Bill Teach refuses without requirements"));
    TRY(choose("Yes, I've always wanted to be a pirate!"));
    CHECK("Cabin Fever still unstarted", var_is(Q, 0));

    /* Set prereq quests and levels (Agility 42, Crafting 45, Smithing 50, Ranged 40). */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PIRATESTREASURE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_PIRATESTREASURE].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RUMDEAL].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_RUMDEAL].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 42);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 45);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SMITHING, 50);
    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 40);

    /* Start quest with Bill Teach in Port Phasmatys pub -> progress 10. */
    TRY(talk(TEACH_PUB, "start Cabin Fever with Bill Teach"));
    TRY(choose("Yes, I've always wanted to be a pirate!"));
    TRY(choose("Yes, I am a man of my word."));
    CHECK("Cabin Fever started, progress 10", var_is(Q, 10));

    /* Board The Adventurous at Port Phasmatys east dock, talk to Bill, set sail into battle -> progress 30. */
    TRY(op_loc(GANGPLANK_ON, 1, 1, "cross gangplank onto The Adventurous"));
    CHECK("aboard The Adventurous at Port Phasmatys", ag()->plane == 1 && ag()->p.x == 3712 && ag()->p.y == 3496);
    TRY(talk(TEACH_PORT_SHIP, "set sail with Bill Teach"));
    TRY(choose("Let's go Cap'n!"));
    CHECK("in ship battle at progress 30", var_is(Q, 30) && ag()->plane == 1 && ag()->p.x == 1814 && ag()->p.y == 4835);

    /* Below deck: pick up tinderbox, take 4 ropes from Repair Locker and 1 fuse from Gun Locker. */
    TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down to bottom deck"));
    CHECK("on bottom deck of The Adventurous", ag()->plane == 0 && ag()->p.x == 1814 && ag()->p.y == 4836);
    TRY(take("tinderbox", "pick up ship tinderbox"));
    CHECK("holding ship tinderbox", slot_of(obj("tinderbox")) >= 0);

    WorldLoc rl = find_loc(REPAIR_LOCKER, 0);
    WorldLoc gl = find_loc(GUN_LOCKER, 0);
    TRY(click_loc_at(REPAIR_LOCKER, rl.tile, 1, -1, 1, "open Repair Locker"));
    for (int k = 0; k < 4; k++) {
        IN[A] = (WorldInput){.tile = rl.tile, .type = osrs_world_def_of_cache_id(W->s, REPAIR_LOCKER_OPEN),
                             .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = rl.shape_angle};
        TRY(act("search Repair Locker for rope"));
        TRY(choose("Rope"));
    }
    CHECK("took 4 ropes from Repair Locker", w_inv_count(W, A, obj("rope")) == 4);
    TRY(click_loc_at(GUN_LOCKER, gl.tile, 1, -1, 1, "open Gun Locker"));
    IN[A] = (WorldInput){.tile = gl.tile, .type = osrs_world_def_of_cache_id(W->s, GUN_LOCKER_OPEN),
                         .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = gl.shape_angle};
    TRY(act("search Gun Locker for fuse"));
    TRY(choose("Fuse"));
    CHECK("took fuse from Gun Locker", w_inv_count(W, A, obj("fever_fuse")) == 1);

    /* Climb up, climb mast net, rope-swing to enemy ship, fuse & light enemy gunpowder barrel -> progress 40. */
    TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb back to main deck"));
    TRY(click_loc_at(NET_UP, NET_OURS_UP, 1, -1, 1, "climb up our climbing net"));
    CHECK("on our yardarm plane 2", ag()->plane == 2 && ag()->p.x == 1816 && ag()->p.y == 4830);
    TRY(click_loc_at(SAIL, SAIL_OURS, WORLD_OP_USE, slot_of(obj("rope")), 0, "swing to enemy ship"));
    CHECK("landed on enemy ship deck", ag()->plane == 1 && ag()->p.x == 1824 && ag()->p.y == 4834);
    TRY(use_on_loc("fever_fuse", ENEMY_BARREL, 0, 1, "attach fuse to enemy powder barrel"));
    TRY(use_on_loc("tinderbox", ENEMY_BARREL, 0, 0, "too close on fused barrel"));
    CHECK("barrel still unfired when lit too close", var_is(Q, 30));
    TRY(use_on_loc("tinderbox", ENEMY_FUSE, 0, 1, "light end of enemy fuse"));
    CHECK("enemy cannon destroyed, progress 40", var_is(Q, 40));

    /* Swing back to The Adventurous, talk to Bill -> progress 50. */
    TRY(click_loc_at(NET_UP, NET_ENEMY_UP, 1, -1, 1, "climb enemy climbing net"));
    CHECK("on enemy yardarm plane 2", ag()->plane == 2 && ag()->p.x == 1823 && ag()->p.y == 4835);
    TRY(click_loc_at(SAIL, SAIL_ENEMY, WORLD_OP_USE, slot_of(obj("rope")), 0, "swing back to The Adventurous"));
    CHECK("back on The Adventurous", ag()->plane == 1 && ag()->p.x == 1815 && ag()->p.y == 4831);
    TRY(talk(TEACH_BATTLE, "report destroyed enemy cannon to Bill"));
    CHECK("progress 50 (repair leaks)", var_is(Q, 50));

    /* Repair all 3 hull leaks: get hammer, 30 tacks, 6 planks, 3 swamp paste from Repair Locker, patch & waterproof -> progress 60. */
    TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down to repair leaks"));
    TRY(click_loc_at(REPAIR_LOCKER, rl.tile, 1, -1, 1, "open Repair Locker for leak supplies"));
    const char* repair_picks[] = {"Hammer", "Tacks", "Tacks", "Tacks", "Repair planks", "Repair planks", "Repair planks",
                                  "Swamp paste", "Swamp paste", "Swamp paste"};
    for (int k = 0; k < 10; k++) {
        IN[A] = (WorldInput){.tile = rl.tile, .type = osrs_world_def_of_cache_id(W->s, REPAIR_LOCKER_OPEN),
                             .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = rl.shape_angle};
        TRY(act("take leak repair supplies"));
        TRY(choose(repair_picks[k]));
    }
    CHECK("holding leak repair supplies",
          w_inv_count(W, A, obj("hammer")) == 1 && w_inv_count(W, A, obj("fever_tack")) == 30 &&
              w_inv_count(W, A, obj("fever_repair_plank")) == 6 && w_inv_count(W, A, obj("swamppaste")) == 3);
    const uint32_t holes[3] = {HOLE1, HOLE2, HOLE3};
    for (int h = 0; h < 3; h++) {
        TRY(op_loc(holes[h], 1, 1, "fill hull leak with planks and tacks"));
        TRY(op_loc(holes[h], 1, 0, "waterproof hull leak with swamp paste"));
    }
    CHECK("all 3 hull leaks sealed, progress 60", var_is(Q, 60));

    /* Report leaks fixed -> progress 70, swing to enemy ship, plunder 10 loads (testing respawn), store in hold -> progress 80. */
    TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb up to report leaks fixed"));
    TRY(talk(TEACH_BATTLE, "report hull fixed to Bill"));
    CHECK("progress 70 (plunder)", var_is(Q, 70));
    TRY(click_loc_at(NET_UP, NET_OURS_UP, 1, -1, 1, "climb mast to plunder"));
    TRY(click_loc_at(SAIL, SAIL_OURS, WORLD_OP_USE, slot_of(obj("rope")), 0, "swing to enemy ship to plunder"));
    TRY(click_loc_at(LADDER_DOWN, LAD_ENEMY_DOWN, 1, -1, 1, "climb down to enemy hold"));
    TRY(op_loc(CHEST, 1, 1, "plunder enemy chest (+3)"));
    TRY(op_loc(CRATE, 1, 1, "loot enemy crate (+2)"));
    TRY(op_loc(BARREL, 1, 1, "ransack enemy barrel (+1)"));
    CHECK("looted 6 plunder on first pass", w_inv_count(W, A, obj("fever_plunder")) == 6);
    TRY(op_loc(BARREL, 1, 0, "recently ransacked barrel gives nothing"));
    CHECK("still 6 plunder while on cooldown", w_inv_count(W, A, obj("fever_plunder")) == 6);
    for (int t = 0; t < 102; t++) step();
    TRY(op_loc(CHEST, 1, 1, "plunder respawned chest (+3)"));
    TRY(op_loc(CRATE, 1, 1, "loot respawned crate (+2, surplus test)"));
    CHECK("holding 11 plunder (1 surplus)", w_inv_count(W, A, obj("fever_plunder")) == 11);
    TRY(click_loc_at(LADDER_UP, LAD_ENEMY_UP, 1, -1, 1, "climb up from enemy hold"));
    TRY(click_loc_at(NET_UP, NET_ENEMY_UP, 1, -1, 1, "climb enemy mast with plunder"));
    TRY(click_loc_at(SAIL, SAIL_ENEMY, WORLD_OP_USE, slot_of(obj("rope")), 0, "swing back with plunder"));
    TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down to store plunder"));
    TRY(op_loc(STORAGE, 2, 1, "store 10 plunder in Plunder Storage"));
    CHECK("10 plunder stored, progress 80, 1 surplus remaining", var_is(Q, 80) && w_inv_count(W, A, obj("fever_plunder")) == 1);
    TRY(op_loc(STORAGE, 1, 0, "count full plunder storage"));

    /* Talk to Bill (confiscates surplus plunder, progress 90), take Cannon barrel, repair broken cannon -> progress 100. */
    TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb up to report plunder"));
    TRY(talk(TEACH_BATTLE, "report plunder to Bill"));
    CHECK("surplus plunder confiscated, progress 90", var_is(Q, 90) && w_inv_count(W, A, obj("fever_plunder")) == 0);
    TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down for cannon barrel"));
    TRY(click_loc_at(GUN_LOCKER, gl.tile, 1, -1, 1, "open Gun Locker for cannon barrel"));
    IN[A] = (WorldInput){.tile = gl.tile, .type = osrs_world_def_of_cache_id(W->s, GUN_LOCKER_OPEN),
                         .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = gl.shape_angle};
    TRY(act("take cannon barrel from Gun Locker"));
    TRY(choose("Cannon barrel"));
    CHECK("holding cannon barrel", slot_of(obj("fever_cannon")) >= 0);
    TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb up to repair cannon"));
    TRY(op_loc(CANNON_MULTI, 1, 1, "repair broken cannon with new barrel"));
    CHECK("cannon repaired, progress 100", var_is(Q, 100) && slot_of(obj("fever_cannon")) < 0);

    /* Talk to Bill -> progress 110 (canister shot). Test inspect, empty-out, dirty cannon explosion & re-repair, then hit crew -> progress 120. */
    TRY(talk(TEACH_BATTLE, "get canister instructions from Bill"));
    CHECK("progress 110 (canister shot)", var_is(Q, 110));
    TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down for ramrod, fuses, canisters"));
    TRY(click_loc_at(GUN_LOCKER, gl.tile, 1, -1, 1, "open Gun Locker for canister gear"));
    const char* can_picks[] = {"Ramrod", "Fuse", "Fuse", "Fuse", "Fuse", "Canister", "Canister", "Canister", "Canister"};
    for (int k = 0; k < 9; k++) {
        IN[A] = (WorldInput){.tile = gl.tile, .type = osrs_world_def_of_cache_id(W->s, GUN_LOCKER_OPEN),
                             .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = gl.shape_angle};
        TRY(act("take canister supplies"));
        TRY(choose(can_picks[k]));
    }
    TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb up to fire canister"));
    /* Test steel cannonball rejection + inspect + empty-out + untamped explosion -> repair. */
    w_inv_add(W, A, obj("mcannonball"), 1);
    TRY(use_on_loc("mcannonball", CANNON_MULTI, 0, 1, "steel cannonball too big"));
    drop_all("mcannonball");
    TRY(op_loc(OUR_BARREL, 1, 1, "take gunpowder for untamped explosion test"));
    TRY(use_on_loc("fever_gunpowder", CANNON_MULTI, 0, 1, "pour gunpowder"));
    TRY(op_loc(CANNON_MULTI, 1, 0, "inspect cannon with untamped powder"));
    TRY(use_on_loc("fever_cannister", CANNON_MULTI, 0, 0, "load canister without tamping"));
    TRY(use_on_loc("fever_fuse", CANNON_MULTI, 0, 0, "attach fuse to badly loaded cannon"));
    int hp0 = ag()->p.current[OSRS_SKILL_HITPOINTS];
    TRY(op_loc(CANNON_MULTI, 1, 0, "fire badly loaded cannon -> blows up"));
    CHECK("cannon blew up and dealt 5 damage", ag()->p.current[OSRS_SKILL_HITPOINTS] == hp0 - 5);
    /* Replace blown barrel from Gun Locker. */
    TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down for replacement barrel"));
    TRY(click_loc_at(GUN_LOCKER, gl.tile, 1, -1, 1, "open Gun Locker for replacement barrel"));
    IN[A] = (WorldInput){.tile = gl.tile, .type = osrs_world_def_of_cache_id(W->s, GUN_LOCKER_OPEN),
                         .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = gl.shape_angle};
    TRY(act("take replacement barrel"));
    TRY(choose("Cannon barrel"));
    TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb up to re-repair cannon"));
    TRY(op_loc(CANNON_MULTI, 1, 1, "attach replacement cannon barrel"));
    /* Fire canister properly until hit (Ranged 40 -> ~41% per shot, replenish if needed). */
    for (int tries = 0; tries < 20 && var_is(Q, 110); tries++) {
        if (!w_inv_count(W, A, obj("fever_cannister")) || !w_inv_count(W, A, obj("fever_fuse"))) {
            TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down for more canisters/fuses"));
            TRY(click_loc_at(GUN_LOCKER, gl.tile, 1, -1, 1, "open Gun Locker"));
            for (int k = 0; k < 2; k++) {
                IN[A] = (WorldInput){.tile = gl.tile, .type = osrs_world_def_of_cache_id(W->s, GUN_LOCKER_OPEN),
                                     .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = gl.shape_angle};
                TRY(act("refill canister/fuse"));
                TRY(choose(k == 0 ? "Canister" : "Fuse"));
            }
            TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb up"));
        }
        if (tries > 0) TRY(use_on_loc("fever_cannon_prod", CANNON_MULTI, 0, 1, "clean cannon after firing"));
        TRY(op_loc(OUR_BARREL, 1, 1, "take gunpowder"));
        TRY(use_on_loc("fever_gunpowder", CANNON_MULTI, 0, 1, "pour gunpowder"));
        TRY(use_on_loc("fever_cannon_prod", CANNON_MULTI, 0, 0, "tamp gunpowder"));
        TRY(use_on_loc("fever_cannister", CANNON_MULTI, 0, 0, "load canister"));
        TRY(use_on_loc("fever_fuse", CANNON_MULTI, 0, 0, "attach fuse"));
        TRY(op_loc(CANNON_MULTI, 1, 0, "fire canister at enemy crew"));
    }
    CHECK("hit enemy crew with canister, progress 120", var_is(Q, 120));

    /* Talk to Bill -> progress 130 (sink enemy ship with 3 cannonball hits -> cutscene & complete!). */
    TRY(talk(TEACH_BATTLE, "get sinking orders from Bill"));
    CHECK("progress 130 (sink enemy ship)", var_is(Q, 130));
    Snapshot before = snap(Q);
    for (int tries = 0; tries < 30 && osrs_quest_status(ag()->quest, Q) != OSRS_QUEST_DONE; tries++) {
        if (!w_inv_count(W, A, obj("fever_cannon_ball")) || !w_inv_count(W, A, obj("fever_fuse"))) {
            TRY(click_loc_at(LADDER_DOWN, LAD_OURS_DOWN, 1, -1, 1, "climb down for cannonballs and fuses"));
            TRY(click_loc_at(GUN_LOCKER, gl.tile, 1, -1, 1, "open Gun Locker for cannonballs"));
            for (int k = 0; k < 4 && w_inv_count(W, A, obj("fever_cannon_ball")) < 4; k++) {
                IN[A] = (WorldInput){.tile = gl.tile, .type = osrs_world_def_of_cache_id(W->s, GUN_LOCKER_OPEN),
                                     .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = gl.shape_angle};
                TRY(act("take cannon ball"));
                TRY(choose("Cannon ball"));
            }
            for (int k = 0; k < 4 && w_inv_count(W, A, obj("fever_fuse")) < 4; k++) {
                IN[A] = (WorldInput){.tile = gl.tile, .type = osrs_world_def_of_cache_id(W->s, GUN_LOCKER_OPEN),
                                     .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = gl.shape_angle};
                TRY(act("take fuse"));
                TRY(choose("Fuse"));
            }
            TRY(click_loc_at(LADDER_UP, LAD_OURS_UP, 1, -1, 1, "climb up to fire cannonballs"));
        }
        TRY(use_on_loc("fever_cannon_prod", CANNON_MULTI, 0, 1, "clean cannon before cannonball shot"));
        TRY(op_loc(OUR_BARREL, 1, 1, "take gunpowder for cannonball"));
        TRY(use_on_loc("fever_gunpowder", CANNON_MULTI, 0, 1, "pour gunpowder"));
        TRY(use_on_loc("fever_cannon_prod", CANNON_MULTI, 0, 0, "tamp gunpowder"));
        TRY(use_on_loc("fever_cannon_ball", CANNON_MULTI, 0, 0, "load cannonball"));
        TRY(use_on_loc("fever_fuse", CANNON_MULTI, 0, 0, "attach fuse"));
        TRY(op_loc(CANNON_MULTI, 1, 0, "fire cannonball at enemy hull"));
    }
    check_done("cabin fever", Q, &before);
    CHECK("arrived at The Other Inn on Mos Le'Harmless with Book o' Piracy",
          ag()->plane == 0 && ag()->p.x == 3667 && ag()->p.y == 2981 && w_inv_count(W, A, obj("fever_piracy_book")) == 1);

    /* Post-quest: claim 10,000 gp once, read & replace Book o' Piracy, verify Mos Le'Harmless shop & Cavey Davey, ferry both ways. */
    uint32_t c0 = w_inv_count(W, A, obj("coins"));
    TRY(talk(TEACH_MLH_PUB, "claim 10,000 gp loot from Bill Teach"));
    CHECK("received 10,000 gp from Bill Teach", w_inv_count(W, A, obj("coins")) == c0 + 10000);
    TRY(talk(TEACH_MLH_PUB, "talking again does not duplicate 10,000 gp"));
    CHECK("10,000 gp only given once", w_inv_count(W, A, obj("coins")) == c0 + 10000);

    drop_all("fever_piracy_book");
    TRY(click_npc(CHARLEY, 3, -1, "Mos Le'Harmless shop refuses without Book o' Piracy"));
    CHECK("shop did not open without Book o' Piracy", ag()->modal == WORLD_MODAL_NONE);
    TRY(talk(TEACH_MLH_PUB, "reclaim dropped Book o' Piracy from Bill Teach"));
    CHECK("Bill Teach replaced Book o' Piracy", w_inv_count(W, A, obj("fever_piracy_book")) == 1);
    TRY(held_op("fever_piracy_book", 1, "read Book o' Piracy"));

    TRY(talk(CAVEY_DAVEY, "talk to Cavey Davey without Witchwood icon"));
    w_inv_add(W, A, obj("witchwood_icon"), 1);
    TRY(talk(CAVEY_DAVEY, "talk to Cavey Davey with Witchwood icon in inventory"));

    /* Ferry Mos Le'Harmless -> Port Phasmatys -> Mos Le'Harmless via Bill Teach Travel & Talk-to. */
    TRY(op_loc(GANGPLANK_MLH_ON, 1, 1, "board The Adventurous at Mos Le'Harmless"));
    CHECK("aboard ship at Mos Le'Harmless", ag()->plane == 1 && ag()->p.x == 3684 && ag()->p.y == 2950);
    TRY(click_npc(TEACH_MLH_SHIP, 3, -1, "Travel with Bill Teach to Port Phasmatys"));
    CHECK("sailed to Port Phasmatys", ag()->plane == 1 && ag()->p.x == 3712 && ag()->p.y == 3496);
    TRY(talk(TEACH_PORT_SHIP, "Talk-to Bill Teach at Port Phasmatys ship for lift back"));
    TRY(choose("Yes Cap'n, I'd like a lift."));
    CHECK("sailed back to Mos Le'Harmless", ag()->plane == 1 && ag()->p.x == 3684 && ag()->p.y == 2950);
    TRY(op_loc(GANGPLANK_MLH_OFF, 1, 1, "disembark onto Mos Le'Harmless"));
    CHECK("disembarked on Mos Le'Harmless dock", ag()->plane == 0 && ag()->p.x == 3684 && ag()->p.y == 2953);
    return 1;
}

static int in_aid_of_the_myreque(void) {
    const int Q = OSRS_QUEST_INAIDOFTHEMYREQUE;
    enum {
        VELIAF_OLD = 9620, POLMAFI_OLD = 9628, IVAN_OLD = 9630,
        FLORIN = 4454, RAZVAN = 4468, AUREL = 4445, CORNELIUS_PRE = 6214, CORNELIUS_BANKER = 6215,
        GADDERANKS_MULTI = 6218, VELIAF_STORE_MULTI = 4479,
        GADDERANKS_ATK = 4484, JUVE1_ATK = 4486, JUVE2_ATK = 4487, GADDERANKS_WOUNDED = 4485,
        ESCORT_JUVE1 = 4442, DREZEL = 9805, VELIAF_BURGH = 8277,
        FOOD_CHEST = 12736, INN_CLIMB = 12737, INN_WALL = 12738, INN_TRAPDOOR = 12743,
        RUBBLE_1 = 12812, RUBBLE_4 = 12815, OUTSIDE_RUBBLE = 12749, CELLAR_LADDER = 12779, PLAQUE = 12750,
        STORE_ROOF = 12751, STORE_WALL = 12752, BANK_BOOTH = 12759, BANK_WALL = 12760,
        FURNACE = 12805, SWAMP_EXIT = 12820, KEYHOLE = 12765, BOOKCASE_IV = 12767,
        TOMB_BOARDS = 12772, TOMB_ENTER = 12770, TOMB_EXIT = 12771, COFFIN = 12802, WELL = 3485,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 20);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 30);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MAGIC, 15);
    /* Ensure prerequisites Priest in Peril (post-Wolfbane = 61), Nature Spirit, In Search of the Myreque are done. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress, 61);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_NATURESPIRIT].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_NATURESPIRIT].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_INSEARCHOFTHEMYREQUE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_INSEARCHOFTHEMYREQUE].endstate);
    uint32_t qp0 = osrs_quest_points(ag()->quest);
    uint32_t att0 = ag()->p.xp_tenths[OSRS_SKILL_ATTACK];
    uint32_t str0 = ag()->p.xp_tenths[OSRS_SKILL_STRENGTH];
    uint32_t cra0 = ag()->p.xp_tenths[OSRS_SKILL_CRAFTING];
    uint32_t def0 = ag()->p.xp_tenths[OSRS_SKILL_DEFENCE];

    /* Start quest with Veliaf in Hollows hideout. */
    TRY(talk(VELIAF_OLD, "iam start with Veliaf"));
    TRY(choose("Is there anything else I can do to help the Myreque?"));
    TRY(choose("Yes, I'll go and see what I can do in Burgh de Rott."));
    CHECK("iam started, progress 20", var_is(Q, 20));

    /* Feed Florin via open food chest -> progress 40 (unlocks Burgh de Rott gates). */
    give("bread", 1);
    TRY(use_on_loc("bread", FOOD_CHEST, 0, 1, "iam donate bread"));
    CHECK("iam bread donated, progress 40", var_is(Q, 40) && slot_of(obj("bread")) < 0);
    TRY(talk(FLORIN, "iam talk Florin"));
    CHECK("iam Florin told of ruined inn, progress 60", var_is(Q, 60));

    /* Climb broken wall, clear collapsed inn wall, open trapdoor, clear 3 loads of cellar rubble, search plaque. */
    world_agent_place(W, A, 3491, 3229, 0);
    step();
    TRY(op_loc(INN_CLIMB, 1, 0, "iam climb into inn"));
    CHECK("iam climbed inside inn", ag()->p.y == 3231);
    give("rune_pickaxe", 1);
    give("spade", 1);
    give("bucket_empty", 1);
    TRY(use_on_loc("rune_pickaxe", INN_WALL, 0, 1, "iam clear collapsed wall"));
    CHECK("iam collapsed wall cleared, progress 80", var_is(Q, 80));
    TRY(op_loc(INN_TRAPDOOR, 1, 1, "iam open inn trapdoor"));
    TRY(op_loc(INN_TRAPDOOR, 1, 1, "iam descend to cellar p1"));
    CHECK("iam in cellar p1", ag()->plane == 1 && ag()->p.y > 9600);
    for (int k = 0; k < 3; k++) {
        WorldLoc r1 = world_loc_find(W, osrs_world_pack_tile(3493, 9628, 1), osrs_world_def_of_cache_id(W->s, RUBBLE_1), 10 << 2);
        CHECK("iam cellar rubble_a_1 placed", r1.src != WORLD_NONE32);
        world_agent_place(W, A, 3493, 9629, 1);
        step();
        IN[A] = (WorldInput){.tile = r1.tile, .type = r1.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = r1.shape_angle};
        TRY(act("iam mine cellar rubble"));
        WorldLoc r4 = world_loc_find(W, osrs_world_pack_tile(3493, 9628, 1), osrs_world_def_of_cache_id(W->s, RUBBLE_4), 10 << 2);
        CHECK("iam cellar rubble_a_4 after mining", r4.src != WORLD_NONE32);
        IN[A] = (WorldInput){.tile = r4.tile, .type = r4.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = r4.shape_angle};
        TRY(act("iam scoop cellar rubble"));
        CHECK("iam filled rubble bucket", slot_of(obj("burgh_rubble_bucket_1")) >= 0);
        TRY(click_loc_at(CELLAR_LADDER, osrs_world_pack_tile(3490, 9632, 1), 1, -1, 1, "iam climb up cellar ladder"));
        CHECK("iam climbed up to inn", ag()->plane == 0 && ag()->p.y == 3232);
        TRY(use_on_loc("burgh_rubble_bucket_1", OUTSIDE_RUBBLE, 0, 1, "iam empty rubble outside"));
        CHECK("iam emptied rubble bucket", slot_of(obj("bucket_empty")) >= 0);
        if (k < 2) TRY(op_loc(INN_TRAPDOOR, 1, 1, "iam re-descend cellar"));
    }
    TRY(op_loc(INN_TRAPDOOR, 1, 1, "iam descend for plaque"));
    TRY(click_loc_at(PLAQUE, osrs_world_pack_tile(3494, 9632, 1), 1, -1, 1, "iam search Ivandis plaque"));
    CHECK("iam plaque read, progress 100", var_is(Q, 100));

    /* Rebuild Aurel's general store and stock crate. */
    TRY(talk(RAZVAN, "iam Razvan store hint"));
    CHECK("iam Razvan progress 110", var_is(Q, 110));
    TRY(click_npc(AUREL, 3, -1, "iam Aurel trade refused before stock"));
    CHECK("iam Aurel shop closed before stock", ag()->modal != WORLD_MODAL_SHOP);
    TRY(talk(AUREL, "iam Aurel start repair"));
    CHECK("iam Aurel progress 120", var_is(Q, 120));
    give("woodplank", 11);
    give("nails", 44);
    give("swamppaste", 4);
    give("hammer", 1);
    TRY(op_loc(STORE_ROOF, 1, 1, "iam fix store roof"));
    TRY(click_loc_at(STORE_WALL, osrs_world_pack_tile(3517, 3238, 0), 1, -1, 1, "iam fix store wall"));
    CHECK("iam store repaired, progress 140", var_is(Q, 140));
    TRY(talk(AUREL, "iam Aurel gives crate"));
    CHECK("iam crate received, progress 160", var_is(Q, 160) && slot_of(obj("burgh_generalstore_crate")) >= 0);
    give("bronze_axe", 10);
    TRY(use_held("bronze_axe", "burgh_generalstore_crate", "iam pack axes"));
    give("tinderbox", 3);
    TRY(use_held("tinderbox", "burgh_generalstore_crate", "iam pack tinderboxes"));
    give("mackerel", 10);
    TRY(use_held("mackerel", "burgh_generalstore_crate", "iam pack mackerel"));
    TRY(talk(AUREL, "iam return filled crate"));
    CHECK("iam store stocked, progress 180", var_is(Q, 180) && slot_of(obj("burgh_generalstore_crate")) < 0);
    TRY(click_npc(AUREL, 3, -1, "iam Aurel trade open after stock"));
    CHECK("iam Aurel shop opens after stock", ag()->modal == WORLD_MODAL_SHOP);
    ag()->modal = WORLD_MODAL_NONE;

    /* Repair Burgh de Rott bank booth & wall, recruit Cornelius, test Bank & Collect modals. */
    TRY(op_loc(BANK_BOOTH, 1, 1, "iam fix bank booth"));
    TRY(click_loc_at(BANK_WALL, osrs_world_pack_tile(3491, 3211, 0), 1, -1, 1, "iam fix bank wall"));
    CHECK("iam bank repaired, progress 200", var_is(Q, 200));
    TRY(talk(CORNELIUS_PRE, "iam recruit Cornelius"));
    CHECK("iam Cornelius hired, progress 210", var_is(Q, 210));
    TRY(op_loc(BANK_BOOTH, 1, 1, "iam open Burgh de Rott Bank booth"));
    CHECK("iam Burgh de Rott Bank booth opened BANK modal", ag()->modal == WORLD_MODAL_BANK);
    ag()->modal = WORLD_MODAL_NONE;
    TRY(op_loc(BANK_BOOTH, 3, 1, "iam open Burgh de Rott Collect booth"));
    CHECK("iam Burgh de Rott Bank booth opened GE/Collect modal", ag()->modal == WORLD_MODAL_GE);
    ag()->modal = WORLD_MODAL_NONE;
    TRY(talk(CORNELIUS_BANKER, "iam talk Cornelius banker"));
    TRY(choose("I'd like to access my bank account, please."));
    CHECK("iam Cornelius opened BANK modal", ag()->modal == WORLD_MODAL_BANK);
    ag()->modal = WORLD_MODAL_NONE;

    /* Repair & light furnace -> triggers Gadderanks & Vampyre Juvinates blood tithe. */
    TRY(talk(RAZVAN, "iam Razvan furnace hint"));
    CHECK("iam furnace hint, progress 220", var_is(Q, 220));
    give("steel_bar", 2);
    give("coal", 1);
    give("tinderbox", 1);
    TRY(op_loc(FURNACE, 1, 1, "iam repair furnace with steel bars"));
    TRY(op_loc(FURNACE, 1, 1, "iam load furnace with coal"));
    TRY(op_loc(FURNACE, 1, 1, "iam light furnace"));
    CHECK("iam furnace lit & blood tithe visible, progress 230", var_is(Q, 230));

    /* Fight Gadderanks + 2 Vampyre Juvinates; verify silver weapon hit gate & Gadderhammer award. */
    CHECK("iam gadderhammer locked before defeating Gadderanks", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_IAM_GADDERHAMMER));
    TRY(talk(GADDERANKS_MULTI, "iam confront Gadderanks"));
    CHECK("iam tithe fight started, progress 240",
          var_is(Q, 240) && owned_of(GADDERANKS_ATK) != WORLD_NONE32 && owned_of(JUVE1_ATK) != WORLD_NONE32 &&
              owned_of(JUVE2_ATK) != WORLD_NONE32);
    CHECK("iam Juvinate blocks non-silver melee hit",
          world_quest_hit(W, A, owned_of(JUVE1_ATK), OSRS_QUEST_HIT_MELEE, 0) == 1);
    give("silver_sickle_blessed", 1);
    TRY(equip("silver_sickle_blessed", 1));
    CHECK("iam Juvinate allows blessed silver sickle hit",
          world_quest_hit(W, A, owned_of(JUVE1_ATK), OSRS_QUEST_HIT_MELEE, 0) == 0);
    TRY(kill_owned(GADDERANKS_ATK, "iam kill Gadderanks"));
    TRY(kill_owned(JUVE1_ATK, "iam kill Juvinate 1"));
    TRY(kill_owned(JUVE2_ATK, "iam kill Juvinate 2"));
    CHECK("iam all 3 defeated, wounded Gadderanks spawned, progress 250",
          var_is(Q, 250) && owned_of(GADDERANKS_WOUNDED) != WORLD_NONE32);
    TRY(click_owned(GADDERANKS_WOUNDED, 1, -1, "iam talk wounded Gadderanks"));
    CHECK("iam progress 260, Gadderhammer given, Guthix balance unlocked",
          var_is(Q, 260) && slot_of(obj("gadderanks_warhammer")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_IAM_GUTHIX_BALANCE) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_IAM_GADDERHAMMER));
    TRY(talk(VELIAF_STORE_MULTI, "iam talk Veliaf in store"));
    CHECK("iam Veliaf store done, progress 270", var_is(Q, 270));

    /* Relocate Myreque & escort Ivan Strom (test Escape reset, then complete Route 1). */
    TRY(talk(VELIAF_OLD, "iam Veliaf Hollows relocate"));
    CHECK("iam progress 280", var_is(Q, 280));
    TRY(talk(POLMAFI_OLD, "iam inform Polmafi"));
    CHECK("iam progress 290", var_is(Q, 290));
    TRY(talk(IVAN_OLD, "iam start Ivan escort Route 1"));
    TRY(choose("Route 1: Short path (fewer, stronger vampyres)."));
    CHECK("iam Route 1 ambush active, progress 300", var_is(Q, 300) && ag()->p.x == 2836 && ag()->p.y == 4578);
    TRY(click_loc_at(SWAMP_EXIT, osrs_world_pack_tile(2835, 4576, 0), 1, -1, 1, "iam escape Route 1"));
    CHECK("iam escaped back to hideout, progress 290", var_is(Q, 290) && ag()->p.x == 3505 && ag()->p.y == 9835);
    TRY(talk(IVAN_OLD, "iam restart Ivan escort Route 1"));
    TRY(choose("Route 1: Short path (fewer, stronger vampyres)."));
    TRY(kill_owned(ESCORT_JUVE1, "iam kill escort juvinate 1"));
    TRY(kill_owned(ESCORT_JUVE1, "iam kill escort juvinate 2"));
    CHECK("iam Ivan escorted to Paterdomus, progress 310, old hideout hidden",
          var_is(Q, 310) && ag()->p.x == 3438 && ag()->p.y == 9897 &&
              world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, VELIAF_OLD) == OSRS_QUEST_NONE);

    /* Drezel -> library keyhole -> Sleeping Seven -> Ivandis Tomb -> Rod mould -> Paterdomus well -> Veliaf finish. */
    TRY(talk(DREZEL, "iam Drezel gives library key"));
    CHECK("iam progress 330 and library key", var_is(Q, 330) && slot_of(obj("burgh_key")) >= 0);
    TRY(use_on_loc("burgh_key", KEYHOLE, 0, 1, "iam unlock library keyhole"));
    TRY(op_loc(BOOKCASE_IV, 1, 1, "iam search Ivandis bookcase"));
    CHECK("iam received The Sleeping Seven", slot_of(obj("burgh_book_sevenwarriors")) >= 0);
    TRY(held_op("burgh_book_sevenwarriors", 1, "iam read The Sleeping Seven"));
    CHECK("iam read Sleeping Seven, progress 350", var_is(Q, 350));
    TRY(op_loc(TOMB_ENTER, 1, 1, "iam tomb blocked while boarded"));
    CHECK("iam tomb blocked before unboarding", ag()->p.y < 9860);
    TRY(use_on_loc("hammer", TOMB_BOARDS, 0, 1, "iam pry boards off tomb"));
    TRY(op_loc(TOMB_ENTER, 1, 1, "iam enter Ivandis tomb"));
    CHECK("iam inside Ivandis tomb", ag()->p.x == 3491 && ag()->p.y == 9876);
    give("softclay", 1);
    TRY(use_on_loc("softclay", COFFIN, 0, 1, "iam make rod mould"));
    CHECK("iam rod mould made, progress 370", var_is(Q, 370) && slot_of(obj("burgh_rod_clay")) >= 0);
    TRY(click_loc_at(TOMB_EXIT, osrs_world_pack_tile(3491, 9877, 0), 1, -1, 1, "iam exit Ivandis tomb"));
    CHECK("iam exited Ivandis tomb", ag()->p.x == 3483 && ag()->p.y == 9832);
    give("burgh_rod_command2", 1);
    give("rope", 1);
    TRY(use_on_loc("burgh_rod_command2", WELL, 0, 1, "iam bless Silvthrill rod in well"));
    CHECK("iam Rod of Ivandis (10) forged, progress 410",
          var_is(Q, 410) && slot_of(obj("burgh_rod_command_final_10")) >= 0 && slot_of(obj("rope")) >= 0);

    /* Descend Burgh de Rott inn trapdoor to plane 0 hideout and complete quest with Veliaf. */
    TRY(op_loc(INN_TRAPDOOR, 1, 1, "iam descend to new Myreque hideout p0"));
    CHECK("iam in new Burgh cellar hideout p0", ag()->plane == 0 && ag()->p.y > 9600);
    TRY(talk(VELIAF_BURGH, "iam complete quest with Veliaf"));
    CHECK("iam complete: 2 QP, 2,000 Att/Str/Cra/Def XP",
          osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE &&
              osrs_quest_points(ag()->quest) == qp0 + 2 &&
              ag()->p.xp_tenths[OSRS_SKILL_ATTACK] == att0 + 20000 &&
              ag()->p.xp_tenths[OSRS_SKILL_STRENGTH] == str0 + 20000 &&
              ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] == cra0 + 20000 &&
              ag()->p.xp_tenths[OSRS_SKILL_DEFENCE] == def0 + 20000);
    return 1;
}

static int fremennik_isles(void) {
    enum {
        Q = OSRS_QUEST_FREMENNIKISLES,
        MORD_REL = 1900, MORD_JAT = 1940, MARIA_REL = 1883, MARIA_NEI = 1882,
        GJUKI = 1897, HRAFN = 1898, THORKEL = 1899,
        SLUG = 1895, MAWNIS = 2979, THAKKRAD = 1881, FRIDLEIF = 1880,
        HRING = 1941, FLOSI = 1942, RAUM = 1943, SKULI = 1944, KEEPA = 1945,
        MAGNUS = 1946, VANLIGGA = 1990, ERIC = 1997, BORK = 5827, KING = 5822,
        CHEST_CLOSED = 21299, CHEST_OPEN = 21300, STUMP = 21305,
        B3_S = 21310, B3_N = 21311, B4_S = 21312, B4_N = 21313, B5_S = 21314, B5_N = 21315,
        B6_N = 21316, B6_S = 21317,
        CAVE_EAST = 21584, CAVE_WEST = 21585, CAVE_MID = 21586, CORPSE_HEAD = 21622,
    };
    A = 0;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_HITPOINTS; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CONSTRUCTION, 20);
    world_skill_set_level(&ag()->p, OSRS_SKILL_WOODCUTTING, 56);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 46);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 10);

    /* Gate: Mord refuses before Fremennik Trials; Helm of Neitiznot wear-gated before completion. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].progress, 0);
    give("fris_kingly_helm", 1);
    TRY(held_op("fris_kingly_helm", 2, "try equipping Helm of Neitiznot before quest"));
    CHECK("Helm of Neitiznot blocked before quest", ag()->worn.obj[OSRS_WEARPOS_HAT] == OSRS_OBJ_NONE);
    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk(MORD_REL, "Mord refuses before Fremennik Trials"));
    CHECK("Fremennik Isles still unstarted", var_is(Q, 0));

    /* Complete prereq The Fremennik Trials, then start quest with Mord Gunnars & sail to Jatizso. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].endstate);
    TRY(talk(MARIA_REL, "Maria refuses before quest reaches Neitiznot stage"));
    TRY(talk(MORD_REL, "start Fremennik Isles with Mord Gunnars"));
    TRY(choose("Yes."));
    TRY(choose("Can you ferry me to Jatizso?"));
    CHECK("started progress 10 and landed on Jatizso", var_is(Q, 10) && ag()->p.x == 2421 && ag()->p.y == 3781);

    /* King Gjuki -> HRH Hrafn raw tuna -> assigned 7 coal (Mining 10) -> 5,000 gp reward. */
    TRY(talk(GJUKI, "meet King Gjuki and HRH Hrafn"));
    CHECK("progress 20", var_is(Q, 20));
    give("raw_tuna", 1);
    TRY(click_npc(HRAFN, 0, slot_of(obj("raw_tuna")), "feed raw tuna to HRH Hrafn"));
    CHECK("progress 30, tuna consumed", var_is(Q, 30) && slot_of(obj("raw_tuna")) < 0);
    TRY(talk(GJUKI, "King Gjuki assigns ore"));
    CHECK("progress 40", var_is(Q, 40));
    give("coal", 7);
    TRY(talk(GJUKI, "deliver 7 coal to King Gjuki"));
    CHECK("progress 50 and 5,000 coins", var_is(Q, 50) && w_inv_count(W, A, obj("coins")) == 5000);

    /* Open & search jester chest behind throne -> 4 Silly jester pieces. */
    WorldLoc chest = find_loc(CHEST_CLOSED, 0);
    TRY(click_loc_at(CHEST_CLOSED, chest.tile, 1, -1, 1, "open jester chest"));
    IN[A] = (WorldInput){.tile = chest.tile, .type = osrs_world_def_of_cache_id(W->s, CHEST_OPEN),
                         .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = chest.shape_angle};
    TRY(act("search open jester chest"));
    CHECK("received all 4 Silly jester pieces",
          slot_of(obj("frisd_jester_hat")) >= 0 && slot_of(obj("frisd_jester_top")) >= 0 &&
              slot_of(obj("frisd_jester_legs")) >= 0 && slot_of(obj("frisd_jester_boots")) >= 0);

    /* Sail Jatizso -> Rellekka -> Neitiznot. */
    TRY(click_npc(MORD_JAT, 3, -1, "quick-sail Jatizso to Rellekka"));
    CHECK("back in Rellekka", ag()->p.x == 2644 && ag()->p.y == 3709);
    TRY(click_npc(MARIA_REL, 3, -1, "quick-sail Rellekka to Neitiznot"));
    CHECK("landed on Neitiznot", ag()->p.x == 2311 && ag()->p.y == 3781);

    /* Slug Hemligssen -> equip jester costume -> Jester performance 1 -> report to Slug (+2,500 gp). */
    TRY(talk(SLUG, "meet Slug Hemligssen"));
    TRY(choose("Free stuff please."));
    CHECK("progress 60", var_is(Q, 60));
    TRY(equip("frisd_jester_hat", 1) && equip("frisd_jester_top", 1) && equip("frisd_jester_legs", 1) && equip("frisd_jester_boots", 1));
    TRY(talk(MAWNIS, "jester performance 1 for Mawnis"));
    TRY(choose("Dance"));
    TRY(choose("Juggle"));
    TRY(choose("Pie in face"));
    CHECK("progress 70 after jester performance 1", var_is(Q, 70));
    TRY(talk(SLUG, "report mission 1 to Slug"));
    TRY(choose("Yes I have."));
    TRY(choose("They will be ready in two days."));
    TRY(choose("Seventeen militia have been trained."));
    TRY(choose("There are two bridges to repair."));
    CHECK("progress 80 and +2,500 gp", var_is(Q, 80) && w_inv_count(W, A, obj("coins")) == 7500);

    /* Remove jester costume -> ropes -> split 8 arctic pine logs at Woodcutting stump -> repair bridges 3 & 4. */
    TRY(equip("frisd_jester_hat", 0) && equip("frisd_jester_top", 0) && equip("frisd_jester_legs", 0) && equip("frisd_jester_boots", 0));
    give("rope", 8);
    give("arctic_pine_log", 8);
    give("bronze_axe", 1);
    give("knife", 1);
    TRY(talk(MAWNIS, "show 8 ropes to Mawnis"));
    CHECK("progress 100 and kept ropes (+1,000 gp)", var_is(Q, 100) && w_inv_count(W, A, obj("rope")) == 8 && w_inv_count(W, A, obj("coins")) == 8500);
    uint32_t wc_xp0 = ag()->p.xp_tenths[OSRS_SKILL_WOODCUTTING];
    for (int k = 0; k < 8; k++) TRY(op_loc(STUMP, 1, k == 0, "split arctic pine log on stump"));
    CHECK("split 8 logs (+40 WC XP)", w_inv_count(W, A, obj("arctic_pine_split")) == 8 && ag()->p.xp_tenths[OSRS_SKILL_WOODCUTTING] == wc_xp0 + 400);
    TRY(talk(MAWNIS, "show 8 split logs to Mawnis"));
    CHECK("progress 110 (+1,500 gp)", var_is(Q, 110) && w_inv_count(W, A, obj("coins")) == 10000);
    TRY(op_loc(B3_S, 1, 1, "try crossing broken bridge 3"));
    CHECK("blocked by broken bridge 3", ag()->p.y < 3845);
    TRY(op_loc(B3_S, 2, 0, "repair bridge 3"));
    TRY(op_loc(B3_S, 1, 0, "cross repaired bridge 3 north"));
    CHECK("crossed repaired bridge 3", ag()->p.x == 2314 && ag()->p.y == 3848);
    TRY(op_loc(B3_N, 1, 1, "cross repaired bridge 3 south"));
    TRY(op_loc(B4_S, 2, 1, "repair bridge 4"));
    TRY(op_loc(B4_S, 1, 0, "cross repaired bridge 4 north"));
    CHECK("crossed repaired bridge 4", ag()->p.x == 2355 && ag()->p.y == 3848);
    TRY(op_loc(B5_S, 1, 1, "runite bridge 5 still locked before completion"));
    CHECK("bridge 5 blocked before completion", ag()->p.y < 3845);
    TRY(talk(MAWNIS, "report repaired bridges to Mawnis"));
    CHECK("progress 130 (+1,500 gp)", var_is(Q, 130) && w_inv_count(W, A, obj("coins")) == 11500);

    /* Window Tax & Beard Tax on Jatizso (pay Vanligga's 5,000 gp tax -> unlocks Contraband shop!). */
    TRY(talk(GJUKI, "start Window Tax round"));
    CHECK("progress 150 with empty tax bag", var_is(Q, 150) && slot_of(obj("frisd_taxbag_empty")) >= 0);
    TRY(talk_ap(MAGNUS, "banker refuses Window Tax"));
    TRY(talk(HRING, "collect Window Tax from Hring"));
    TRY(talk(SKULI, "collect Window Tax from Skuli"));
    TRY(talk(FLOSI, "collect Window Tax from Flosi"));
    TRY(talk(VANLIGGA, "pay Vanligga's Window Tax"));
    TRY(choose("I suppose I could pay the tax for you."));
    CHECK("bulging taxbag and paid 5,000 gp for Vanligga",
          slot_of(obj("frisd_taxbag_bulging")) >= 0 && w_inv_count(W, A, obj("coins")) == 6500);
    TRY(held_op("frisd_taxbag_bulging", 1, "check bulging taxbag"));
    TRY(talk(GJUKI, "deliver Window Tax -> start Beard Tax round"));
    CHECK("progress 170 with fresh empty tax bag", var_is(Q, 170) && slot_of(obj("frisd_taxbag_empty")) >= 0);
    TRY(talk(ERIC, "Eric throws a cabbage"));
    CHECK("received cabbage from Eric", slot_of(obj("cabbage")) >= 0);
    TRY(talk(RAUM, "Beard Tax from Raum"));
    TRY(talk(HRING, "Beard Tax from Hring"));
    TRY(talk(SKULI, "Beard Tax from Skuli"));
    TRY(talk(FLOSI, "Beard Tax from Flosi"));
    TRY(talk(KEEPA, "Beard Tax from Keepa"));
    TRY(talk(GJUKI, "deliver Beard Tax"));
    CHECK("progress 190", var_is(Q, 190));

    /* Jester mission 2 -> Royal decree -> Thakkrad cures yak-hide -> yak-hide armour -> Neitiznot shield -> oaths. */
    TRY(talk(SLUG, "Slug mission 2"));
    CHECK("progress 200", var_is(Q, 200));
    TRY(equip("frisd_jester_hat", 1) && equip("frisd_jester_top", 1) && equip("frisd_jester_legs", 1) && equip("frisd_jester_boots", 1));
    TRY(talk(MAWNIS, "jester performance 2 for Mawnis"));
    TRY(choose("Bow"));
    TRY(choose("Jig"));
    CHECK("progress 210", var_is(Q, 210));
    TRY(talk(SLUG, "report mission 2 to Slug"));
    TRY(choose("Yes, I am."));
    TRY(choose("They are in a secluded bay, near Etceteria."));
    TRY(choose("They will be given some potions."));
    TRY(choose("I have been helping Neitiznot."));
    CHECK("progress 220 (+2,500 gp)", var_is(Q, 220) && w_inv_count(W, A, obj("coins")) == 9000);
    TRY(talk(GJUKI, "King Gjuki gives Royal decree"));
    CHECK("progress 230 with Royal decree", var_is(Q, 230) && slot_of(obj("frisd_reciept")) >= 0);
    TRY(equip("frisd_jester_hat", 0) && equip("frisd_jester_top", 0) && equip("frisd_jester_legs", 0) && equip("frisd_jester_boots", 0));
    TRY(talk(MAWNIS, "deliver Royal decree to Mawnis"));
    CHECK("progress 240", var_is(Q, 240));
    osrs_obj_inv_clear(&ag()->inv);
    give("coins", 100000);
    give("yak_hide", 3);
    TRY(click_npc(THAKKRAD, 3, -1, "Thakkrad cures 3 yak-hides"));
    TRY(choose("Cure all my hides."));
    CHECK("3 cured yak-hides for 15 gp", w_inv_count(W, A, obj("yak_hide_cured")) == 3 && w_inv_count(W, A, obj("coins")) == 99985);
    give("yak_hide_armour_body", 1);
    give("yak_hide_armour_greaves", 1);
    TRY(talk(MAWNIS, "show yak-hide armour to Mawnis"));
    CHECK("progress 250", var_is(Q, 250));
    give("arctic_pine_log", 2);
    give("nails_bronze", 1);
    give("rope", 1);
    give("hammer", 1);
    uint32_t cr_xp0 = ag()->p.xp_tenths[OSRS_SKILL_CRAFTING];
    TRY(op_loc(STUMP, 1, 1, "craft Neitiznot shield on stump"));
    TRY(choose("Neitiznot shield"));
    CHECK("crafted Neitiznot shield (+34 Crafting XP)",
          slot_of(obj("fremmenik_round_shield")) >= 0 && ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] == cr_xp0 + 340);
    TRY(talk(MAWNIS, "show Neitiznot shield and swear oaths"));
    CHECK("progress 260 Champion of Neitiznot", var_is(Q, 260));

    /* Ice Troll Caves: blocked west/mid caves, enter east cave, Bork supplies, 10 trolls, Ice Troll King, decapitate! */
    TRY(op_loc(CAVE_MID, 1, 1, "middle cave blocked"));
    TRY(op_loc(CAVE_WEST, 1, 1, "west cave blocked before completion"));
    CHECK("still on surface plane 0", ag()->plane == 0);
    TRY(op_loc(CAVE_EAST, 1, 1, "enter eastern Ice Troll Cave"));
    CHECK("entered cave plane 1 at progress 280", var_is(Q, 280) && ag()->plane == 1 && ag()->p.x == 2394 && ag()->p.y == 10300);
    osrs_obj_inv_clear(&ag()->inv);
    give("coins", 100000);
    TRY(click_npc(BORK, 3, -1, "request tuna from Bork"));
    TRY(choose("Give me food, Bork!"));
    TRY(click_npc(BORK, 3, -1, "request strength potions from Bork"));
    TRY(choose("I need Strength potions!"));
    TRY(click_npc(BORK, 3, -1, "request prayer potions from Bork"));
    TRY(choose("I need Prayer potions!"));
    CHECK("received Bork supplies",
          w_inv_count(W, A, obj("tuna")) == 8 && w_inv_count(W, A, obj("strength4")) == 2 && w_inv_count(W, A, obj("3doseprayerrestore")) == 2);
    TRY(op_loc(B6_N, 1, 1, "bridge 6 blocked before 10 troll kills"));
    CHECK("still north of bridge 6", ag()->p.y >= 10263);

    int killed = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && killed < 10; i++) {
        uint16_t t = W->s->npc_spawns[i].npc;
        if ((t == 5823 || t == 5824 || t == 5825 || t == 5826) && world_npc_active(W, i) && W->npcs[i].plane == 1) {
            world_agent_place(W, A, W->npcs[i].x, W->npcs[i].y, 1);
            world_quest_kill(W, A, i);
            world_npc_despawn(W, i);
            TRY(settle("kill frenzied ice troll"));
            killed++;
        }
    }
    CHECK("killed 10 frenzied ice trolls -> progress 300", killed == 10 && var_is(Q, 300));
    TRY(op_loc(B6_N, 1, 1, "cross bridge 6 into Ice Troll King lair"));
    CHECK("landed in lair and Ice Troll King spawned", ag()->p.x == 2385 && ag()->p.y == 10260 && owned_of(KING) != WORLD_NONE32);
    TRY(kill_owned(KING, "slay Ice Troll King"));
    CHECK("Ice Troll King slain -> progress 320", var_is(Q, 320));
    world_agent_place(W, A, 2385, 10254, 1);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(2385, 10252, 1), .type = osrs_world_def_of_cache_id(W->s, CORPSE_HEAD),
                         .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = 10 << 2};
    TRY(act("decapitate Ice Troll King corpse"));
    CHECK("obtained Ice Troll King's decapitated head", slot_of(obj("frisr_trollkinghead")) >= 0);

    /* Hand head to Mawnis -> complete + Helm of Neitiznot + 2 x 10,000 combat XP choice! */
    Snapshot s = snap(Q);
    uint32_t att_xp0 = ag()->p.xp_tenths[OSRS_SKILL_ATTACK];
    uint32_t str_xp0 = ag()->p.xp_tenths[OSRS_SKILL_STRENGTH];
    TRY(talk(MAWNIS, "hand head to Mawnis Burowgar"));
    TRY(choose("Attack"));
    TRY(choose("Strength"));
    CHECK("2 x 10,000 combat XP claimed and Helm of Neitiznot received",
          ag()->p.xp_tenths[OSRS_SKILL_ATTACK] == att_xp0 + 100000 &&
              ag()->p.xp_tenths[OSRS_SKILL_STRENGTH] == str_xp0 + 100000 &&
              slot_of(obj("fris_kingly_helm")) >= 0);
    s.xp[OSRS_SKILL_ATTACK] += 100000;
    s.xp[OSRS_SKILL_STRENGTH] += 100000;
    check_done("the fremennik isles", Q, &s);

    /* Post-quest: equip Helm of Neitiznot, reclaim 2nd helm for 50k, cross runite bridge 5, western cave shortcut, Vanligga shop. */
    TRY(equip("fris_kingly_helm", 1));
    CHECK("Helm of Neitiznot equipped post-quest", ag()->worn.obj[OSRS_WEARPOS_HAT] == obj("fris_kingly_helm"));
    TRY(talk(MAWNIS, "reclaim second Helm of Neitiznot from crownless Mawnis"));
    TRY(choose("Have you got any more of those helms?"));
    TRY(choose("Very well, I accept."));
    CHECK("bought second Helm of Neitiznot for 50,000 gp",
          slot_of(obj("fris_kingly_helm")) >= 0 && w_inv_count(W, A, obj("coins")) == 50000);
    TRY(op_loc(B5_S, 1, 1, "cross repaired runite bridge 5 north"));
    CHECK("crossed runite bridge 5 post-quest", ag()->p.x == 2378 && ag()->p.y == 3848);
    TRY(op_loc(CAVE_WEST, 1, 1, "enter western cave shortcut post-quest"));
    CHECK("entered western cave post-quest", ag()->plane == 1 && ag()->p.x == 2420 && ag()->p.y == 10279);
    TRY(click_npc(MARIA_NEI, 3, -1, "sail Neitiznot to Rellekka post-quest"));
    CHECK("ferried Neitiznot to Rellekka", ag()->p.x == 2644 && ag()->p.y == 3710);
    return 1;
}

static uint32_t spawn_nearest(uint16_t npc, uint32_t x, uint32_t y, uint32_t plane) {
    uint32_t best = WORLD_NONE32;
    uint64_t best_d = UINT64_MAX;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        if (W->s->npc_spawns[i].npc != npc) continue;
        uint32_t t = W->s->npc_spawns[i].tile;
        if (osrs_world_tile_plane(t) != plane) continue;
        int64_t dx = (int64_t)osrs_world_tile_x(t) - (int64_t)x, dy = (int64_t)osrs_world_tile_y(t) - (int64_t)y;
        uint64_t d = (uint64_t)(dx * dx + dy * dy);
        if (d < best_d) best = i, best_d = d;
    }
    if (best == WORLD_NONE32) {
        printf("no spawn of npc %u near %u,%u,%u\n", npc, x, y, plane);
        abort();
    }
    return best;
}

static int talk_near(uint16_t npc, uint32_t x, uint32_t y, uint32_t plane, const char* what) {
    uint32_t i = spawn_nearest(npc, x, y, plane);
    goto_npc(i);
    if (!world_npc_active(W, i) || W->npcs[i].plane != ag()->plane) return fail(what);
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = 1};
    return act(what);
}

static int lunar_diplomacy(void) {
    enum {
        Q = OSRS_QUEST_LUNARDIPLOMACY,
        LOKAR = 3854, LOKAR_COVE = 9306, BRUNDT = 3926,
        BENTLEY = 3857, JACK = 6163, SHULTZ = 3859, CABIN_BOY = 6162, BURNS = 3858, LEE = 3873, DAVEY = 3860,
        ONEIROMANCER = 3835, BABA_HOUSE = 3836, BABA_YAGA = 3837,
        PAULINE = 3838, METEORA = 3839, SELENE = 3841, RIMAE = 3842,
        SUQAH = 787, ME = 785,
        DREAM_MAN = 777, DREAM_NUM = 779, DREAM_EXPERT = 780, DREAM_TREE = 781, DREAM_GUIDE = 782, DREAM_FLUKE = 783, DREAM_MIMIC = 784,
        LOC_SYM_SUPPORT = 15587, LOC_SYM_CANNON = 17015, LOC_SYM_CRATE = 17016, LOC_SYM_CHART = 17017, LOC_SYM_CHEST = 17018,
        LOC_BABA_DOOR = 16774, LOC_LUNAR_WELL = 14998, LOC_ASTRAL_ALTAR = 34771,
        LOC_AIR_ALTAR = 34760, LOC_WATER_ALTAR = 34762, LOC_EARTH_ALTAR = 34763, LOC_FIRE_ALTAR = 34764,
        LOC_MINE_DOWN = 14996, LOC_MINE_UP = 14995, LOC_STALAGMITE = 15250,
        LOC_BRAZIER = 17025, LOC_PLINTH = 16599,
        LOC_SPRING_MUSIC = 16632, LOC_SPRING_NUM = 16633, LOC_SPRING_POWER = 16634,
        LOC_SPRING_TREE = 16635, LOC_SPRING_JUMP = 16636, LOC_SPRING_DICE = 16637,
        LOC_DIE1 = 17019, LOC_DIE2 = 17020, LOC_DIE3 = 17021, LOC_DIE4 = 17022, LOC_DIE5 = 17023,
        LOC_NUM0 = 16619, LOC_NUM2 = 16621, LOC_NUM3 = 16622, LOC_NUM4 = 16623,
        LOC_NUM5 = 16624, LOC_NUM6 = 16625, LOC_NUM7 = 16626, LOC_NUM9 = 16628,
        LOC_DREAM_TREE = 16604, LOC_LOG_PILE = 15586,
        LOC_PUFF = 16638, LOC_EDGE = 16858, LOC_HURDLE = 16600,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);

    /* Start gate: Lokar refuses before Fremennik Trials & Shilo Village are done. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].progress, 0);
    TRY(talk(LOKAR, "ld Lokar gate before prereq quests"));
    CHECK("ld refused without prereq quests", var_is(Q, 0));

    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHILOVILLAGE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_SHILOVILLAGE].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MAGIC, 64);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 61);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_WOODCUTTING, 55);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 49);
    world_skill_set_level(&ag()->p, OSRS_SKILL_DEFENCE, 40);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HERBLORE, 5);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 99);
    TRY(talk(LOKAR, "ld Lokar gate Magic 64"));
    CHECK("ld refused at Magic 64", var_is(Q, 0));

    world_skill_set_level(&ag()->p, OSRS_SKILL_MAGIC, 65);
    Snapshot s = snap(Q);

    /* Part 1: Lokar -> Brundt (Seal of Passage) -> Pirates' Cove -> Lady Zay crew -> Emerald lantern -> 5 jinx symbols -> Lunar Isle. */
    TRY(talk(LOKAR, "ld start with Lokar"));
    TRY(choose("You've been away from these parts a while?"));
    TRY(choose("Why did you leave?"));
    TRY(choose("Why not, I've always wondered what the state of my innards are!"));
    CHECK("ld started (stage 10)", var_is(Q, 10));

    TRY(talk(BRUNDT, "ld Brundt Seal of Passage"));
    TRY(choose("Ask about a Seal of Passage."));
    CHECK("ld Seal of Passage received (stage 20)", var_is(Q, 20) && slot_of(obj("lunar_seal_of_passage")) >= 0);

    TRY(talk(LOKAR, "ld sail with Lokar to Pirates Cove"));
    TRY(choose("Arrr! Yar! Let's be on our way, yar!"));
    CHECK("ld arrived at Pirates Cove (stage 30, Lokar 2-op view)",
          var_is(Q, 30) && ag()->p.x == 2213 && ag()->p.y == 3794 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, LOKAR) == 3855);

    TRY(talk_near(BENTLEY, 2222, 3796, 2, "ld Bentley first sail"));
    TRY(choose("Can we sail to Lunar Isle now?"));
    CHECK("ld sailed in circle (stage 40)", var_is(Q, 40));
    TRY(talk_near(BENTLEY, 2222, 3796, 2, "ld Bentley baffled"));
    CHECK("ld stage 45", var_is(Q, 45));
    TRY(talk_near(JACK, 2222, 3788, 1, "ld Jack first"));
    CHECK("ld stage 50", var_is(Q, 50));
    TRY(talk_near(BENTLEY, 2222, 3796, 2, "ld Bentley blame nav"));
    TRY(choose("Perhaps it's the Navigator's fault?"));
    CHECK("ld stage 55", var_is(Q, 55));
    TRY(talk_near(JACK, 2222, 3788, 1, "ld Jack jinx"));
    CHECK("ld stage 60", var_is(Q, 60));
    TRY(talk_near(BENTLEY, 2222, 3796, 2, "ld Bentley ask crew"));
    CHECK("ld stage 65", var_is(Q, 65));
    TRY(talk_near(SHULTZ, 2224, 3813, 2, "ld Shultz"));
    CHECK("ld stage 70", var_is(Q, 70));
    TRY(talk_near(CABIN_BOY, 2223, 3788, 3, "ld Cabin boy deny"));
    CHECK("ld stage 75", var_is(Q, 75));
    TRY(talk_near(BURNS, 2222, 3789, 0, "ld Beefy Burns"));
    CHECK("ld stage 80", var_is(Q, 80));
    TRY(talk_near(LEE, 2226, 3791, 3, "ld Lecherous Lee"));
    CHECK("ld stage 85", var_is(Q, 85));
    TRY(talk_near(DAVEY, 2225, 3788, 2, "ld Davey-boy"));
    CHECK("ld stage 90", var_is(Q, 90));
    TRY(talk_near(CABIN_BOY, 2223, 3788, 3, "ld Cabin boy confess"));
    CHECK("ld Cabin boy gave emerald lens (stage 100)",
          var_is(Q, 100) && slot_of(obj("bullseye_lantern_lens_lunar_quest")) >= 0);

    give("bullseye_lantern_unlit", 1);
    give("tinderbox", 1);
    TRY(use_held("bullseye_lantern_lens_lunar_quest", "bullseye_lantern_unlit", "ld fit emerald lens"));
    TRY(use_held("tinderbox", "bullseye_lantern_unlit_lunar_quest", "ld light emerald lantern"));
    CHECK("ld emerald lantern lit", slot_of(obj("bullseye_lantern_lit_lunar_quest")) >= 0);

    TRY(use_on_loc("bullseye_lantern_lit_lunar_quest", LOC_SYM_SUPPORT, osrs_world_pack_tile(2224, 3793, 0), 1, "ld symbol support"));
    TRY(use_on_loc("bullseye_lantern_lit_lunar_quest", LOC_SYM_CANNON, osrs_world_pack_tile(2227, 3785, 3), 1, "ld symbol cannon"));
    TRY(use_on_loc("bullseye_lantern_lit_lunar_quest", LOC_SYM_CRATE, osrs_world_pack_tile(2226, 3790, 0), 1, "ld symbol crate"));
    TRY(use_on_loc("bullseye_lantern_lit_lunar_quest", LOC_SYM_CHART, osrs_world_pack_tile(2222, 3790, 2), 1, "ld symbol chart"));
    TRY(use_on_loc("bullseye_lantern_lit_lunar_quest", LOC_SYM_CHEST, osrs_world_pack_tile(2223, 3811, 0), 1, "ld symbol chest"));
    CHECK("ld all 5 jinx symbols cleared (stage 120)", var_is(Q, 120));

    TRY(talk_near(BENTLEY, 2222, 3796, 2, "ld Bentley sail to Lunar Isle"));
    CHECK("ld arrived on Lunar Isle (stage 125, Bentley 2-op view)",
          var_is(Q, 125) && ag()->p.x == 2137 && ag()->p.y == 3900 && ag()->plane == 2 &&
          world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, BENTLEY) == 6650);

    /* Seal of Passage guard check: without seal, Oneiromancer kicks player to Rellekka. */
    drop_all("lunar_seal_of_passage");
    TRY(talk(ONEIROMANCER, "ld Oneiromancer kick without seal"));
    CHECK("ld kicked off Lunar Isle without Seal of Passage", ag()->p.x == 2643 && ag()->p.y == 3678 && var_is(Q, 125));
    TRY(talk(BRUNDT, "ld reclaim Seal of Passage from Brundt"));
    TRY(choose("Ask about a Seal of Passage."));
    CHECK("ld Seal of Passage reclaimed", slot_of(obj("lunar_seal_of_passage")) >= 0);

    /* Part 2a: Oneiromancer -> Baba Yaga -> Waking sleep vial. */
    TRY(talk(ONEIROMANCER, "ld Oneiromancer intro"));
    CHECK("ld stage 130", var_is(Q, 130));
    TRY(click_npc(BABA_HOUSE, 1, -1, "ld enter Baba Yaga house"));
    CHECK("ld inside Baba Yaga house", ag()->p.x == 2451 && ag()->p.y == 4645);
    TRY(talk(BABA_YAGA, "ld Baba Yaga empty vial"));
    TRY(choose("The Oneiromancer told me you may be able to help..."));
    CHECK("ld empty waking sleep vial held", slot_of(obj("lunar_moonclan_liminal_vial_empty")) >= 0);
    TRY(op_loc(LOC_BABA_DOOR, 1, 1, "ld exit Baba Yaga house"));
    CHECK("ld outside Baba Yaga house", ag()->p.x == 2082 && ag()->p.y == 3926);

    TRY(use_on_loc("lunar_moonclan_liminal_vial_empty", LOC_LUNAR_WELL, osrs_world_pack_tile(2086, 3895, 0), 1, "ld fill vial at Lunar well"));
    give("guam_leaf", 1);
    give("marentill", 1);
    give("lunar_groundtooth", 1);
    uint32_t herb0 = ag()->p.xp_tenths[OSRS_SKILL_HERBLORE];
    TRY(use_held("guam_leaf", "lunar_moonclan_liminal_vial_water", "ld add guam"));
    TRY(use_held("marentill", "lunar_moonclan_liminal_guam", "ld add marrentill"));
    TRY(use_held("lunar_groundtooth", "lunar_moonclan_liminal_guammarr", "ld add ground tooth"));
    CHECK("ld waking sleep vial brewed (+252 Herblore XP)",
          slot_of(obj("lunar_moonclan_liminal_vial_full")) >= 0 && ag()->p.xp_tenths[OSRS_SKILL_HERBLORE] == herb0 + 2520);
    s.xp[OSRS_SKILL_HERBLORE] += 2520;
    TRY(talk(ONEIROMANCER, "ld turn in waking sleep vial"));
    CHECK("ld stage 140", var_is(Q, 140));

    /* Part 2b: Lunar staff at Air -> Fire -> Water -> Earth altars. */
    give("dramen_staff", 1);
    TRY(use_on_loc("dramen_staff", LOC_AIR_ALTAR, 0, 1, "ld imbue Air"));
    TRY(use_on_loc("dramen_staff_air", LOC_FIRE_ALTAR, 0, 1, "ld imbue Fire"));
    TRY(use_on_loc("dramen_staff_fire", LOC_WATER_ALTAR, 0, 1, "ld imbue Water"));
    TRY(use_on_loc("dramen_staff_water", LOC_EARTH_ALTAR, 0, 1, "ld imbue Earth"));
    CHECK("ld Lunar staff forged", slot_of(obj("lunar_moonclan_liminal_staff")) >= 0);
    TRY(talk(ONEIROMANCER, "ld turn in Lunar staff"));
    CHECK("ld stage 145", var_is(Q, 145));

    /* Part 2c: Ceremonial clothes (mine Lunar ore, Pauline cape, Meteora tiara->amulet, Rimae tan, Selene dig ring). */
    give("bronze_pickaxe", 1);
    TRY(op_loc(LOC_MINE_DOWN, 1, 1, "ld enter Lunar Mine"));
    CHECK("ld inside Lunar Mine", ag()->p.x == 2330 && ag()->p.y == 10352 && ag()->plane == 2);
    TRY(op_loc(LOC_STALAGMITE, 1, 1, "ld mine stalagmite for Lunar ore"));
    CHECK("ld Lunar ore mined", slot_of(obj("quest_lunar_magic_ore")) >= 0);
    TRY(op_loc(LOC_MINE_UP, 1, 1, "ld exit Lunar Mine"));
    CHECK("ld exited Lunar Mine", ag()->p.x == 2142 && ag()->p.y == 3943 && ag()->plane == 0);

    TRY(talk(PAULINE, "ld Pauline Polaris cape"));
    TRY(choose("Pauline"));
    TRY(choose("Jane Blud-Hagic-Maid."));
    CHECK("ld Lunar cape obtained", slot_of(obj("lunar_cape")) >= 0);

    TRY(talk(METEORA, "ld Meteora tiara request"));
    for (uint32_t i = 0; i < W->s->npc_spawn_count && slot_of(obj("lunar_tiara")) < 0; i++) {
        if (W->s->npc_spawns[i].npc < SUQAH || W->s->npc_spawns[i].npc > SUQAH + 6) continue;
        if (!world_npc_active(W, i)) continue;
        world_agent_place(W, A, W->npcs[i].x, W->npcs[i].y, W->npcs[i].plane);
        world_quest_kill(W, A, i);
        world_npc_despawn(W, i);
        TRY(settle("ld suqah kill"));
        if (world_obj_find(W, osrs_world_pack_tile(ag()->p.x, ag()->p.y, ag()->plane), obj("lunar_tiara"), A) != WORLD_NONE16)
            TRY(take("lunar_tiara", "ld take special tiara"));
        else
            step();
    }
    CHECK("ld special tiara dropped by Suqah", slot_of(obj("lunar_tiara")) >= 0);
    TRY(talk(METEORA, "ld swap tiara for Lunar amulet"));
    CHECK("ld Lunar amulet obtained", slot_of(obj("lunar_amulet")) >= 0);

    give("suqka_hide_untanned", 4);
    give("coins", 400);
    TRY(talk(RIMAE, "ld Rimae tan intro"));
    TRY(choose("You know the ceremonial clothes?"));
    TRY(choose("That seems like a fair deal."));
    CHECK("ld 4 Suqah hides tanned", w_inv_count(W, A, obj("suqka_hide")) == 4 && !w_inv_count(W, A, obj("coins")));

    TRY(talk(SELENE, "ld Selene ring riddle"));
    TRY(choose("I'm looking for a ring."));
    give("spade", 1);
    world_agent_place(W, A, 2058, 3893, 0);
    TRY(held_op("spade", 1, "ld dig Lunar ring"));
    CHECK("ld Lunar ring dug up", slot_of(obj("lunar_ring")) >= 0);

    /* Give world-crafted Lunar pieces (helm, torso, legs, gloves, boots) + hand all 8 to Oneiromancer -> stage 160. */
    drop_all("bronze_pickaxe");
    drop_all("quest_lunar_magic_ore");
    drop_all("suqka_hide");
    drop_all("spade");
    drop_all("bullseye_lantern_lit_lunar_quest");
    drop_all("bullseye_lantern_nolens");
    give("lunar_helmet", 1);
    give("lunar_torso", 1);
    give("lunar_legs", 1);
    give("lunar_gloves", 1);
    give("lunar_boots", 1);
    TRY(talk(ONEIROMANCER, "ld hand all 8 Lunar clothes to Oneiromancer"));
    CHECK("ld Oneiromancer returned full gear + kindling + vial (stage 160)",
          var_is(Q, 160) && slot_of(obj("lunar_moonclan_kindling")) >= 0 &&
          slot_of(obj("lunar_moonclan_liminal_vial_full")) >= 0 &&
          slot_of(obj("lunar_moonclan_liminal_staff")) >= 0);

    /* Part 3: Soak kindling, light brazier, equip all 9 pieces, enter Dream World -> stage 165. */
    TRY(use_held("lunar_moonclan_liminal_vial_full", "lunar_moonclan_kindling", "ld soak kindling"));
    TRY(use_on_loc("tinderbox", LOC_BRAZIER, osrs_world_pack_tile(2072, 3911, 0), 1, "ld light Ceremonial Brazier"));
    const char* gear[9] = {"lunar_helmet", "lunar_torso", "lunar_legs", "lunar_gloves", "lunar_boots",
                           "lunar_cape", "lunar_amulet", "lunar_ring", "lunar_moonclan_liminal_staff"};
    for (int k = 0; k < 9; k++) TRY(equip(gear[k], 1));
    TRY(use_on_loc("lunar_moonclan_kindling_soaked", LOC_BRAZIER, osrs_world_pack_tile(2072, 3911, 0), 1, "ld enter Dream World"));
    CHECK("ld entered Dream World (stage 165)", var_is(Q, 165) && ag()->p.x == 1760 && ag()->p.y == 5089 && ag()->plane == 2);

    TRY(talk(DREAM_MAN, "ld Ethereal Being intro"));

    /* Trial 1: Dice (20, 17, 22, 25, 26). */
    TRY(click_loc_at(LOC_SPRING_DICE, osrs_world_pack_tile(1751, 5080, 2), 1, -1, 1, "ld spring to Dice"));
    TRY(talk(DREAM_FLUKE, "ld start Dice"));
    TRY(click_loc_at(LOC_DIE4, osrs_world_pack_tile(1739, 5067, 2), 1, -1, 1, "ld roll die 4 -> 20"));
    TRY(click_loc_at(LOC_DIE5, osrs_world_pack_tile(1732, 5067, 2), 1, -1, 1, "ld roll die 5 -> 17"));
    TRY(click_loc_at(LOC_DIE1, osrs_world_pack_tile(1735, 5064, 2), 1, -1, 1, "ld roll die 1 -> 22"));
    TRY(click_loc_at(LOC_DIE2, osrs_world_pack_tile(1732, 5060, 2), 1, -1, 1, "ld roll die 2 -> 25"));
    TRY(click_loc_at(LOC_DIE3, osrs_world_pack_tile(1739, 5060, 2), 1, -1, 1, "ld roll die 3 -> 26"));
    CHECK("ld Dice complete (stage 167, back at center)", var_is(Q, 167) && ag()->p.x == 1760 && ag()->p.y == 5089);

    /* Trial 2: Numbers (4,5 -> 7,9 -> 2,0 -> 3,6). */
    TRY(click_loc_at(LOC_SPRING_NUM, osrs_world_pack_tile(1768, 5080, 2), 1, -1, 1, "ld spring to Numbers"));
    TRY(talk(DREAM_NUM, "ld start Numbers"));
    uint32_t seq[8] = {LOC_NUM4, LOC_NUM5, LOC_NUM7, LOC_NUM9, LOC_NUM2, LOC_NUM0, LOC_NUM3, LOC_NUM6};
    for (int k = 0; k < 8; k++) TRY(op_loc(seq[k], 1, 1, "ld press number"));
    CHECK("ld Numbers complete (stage 169)", var_is(Q, 169) && ag()->p.x == 1760 && ag()->p.y == 5089);

    /* Trial 3: Woodcutting (chop & deposit 20 dream logs). */
    TRY(click_loc_at(LOC_SPRING_TREE, osrs_world_pack_tile(1764, 5098, 2), 1, -1, 1, "ld spring to Trees"));
    TRY(talk(DREAM_TREE, "ld start Trees"));
    TRY(choose("Ok, let's go!"));
    CHECK("ld bronze axe lent by Perceptive", slot_of(obj("bronze_axe")) >= 0);
    for (int k = 0; k < 20; k++) TRY(op_loc(LOC_DREAM_TREE, 1, 1, "ld chop dream tree"));
    TRY(click_loc_at(LOC_LOG_PILE, osrs_world_pack_tile(1759, 5110, 2), 1, -1, 1, "ld deposit 20 dream logs"));
    CHECK("ld Woodcutting complete (stage 171)", var_is(Q, 171) && ag()->p.x == 1760 && ag()->p.y == 5089);

    /* Trial 4: Memory (false puff falls back, Path 1 crosses to south edge). */
    TRY(click_loc_at(LOC_SPRING_JUMP, osrs_world_pack_tile(1751, 5095, 2), 1, -1, 1, "ld spring to Memory"));
    TRY(talk(DREAM_GUIDE, "ld start Memory"));
    world_agent_place(W, A, 1731, 5108, 2);
    TRY(click_loc_at(LOC_PUFF, osrs_world_pack_tile(1731, 5106, 2), 1, -1, 0, "ld false puff collapses"));
    CHECK("ld false puff returned player to north platform", ag()->p.x == 1734 && ag()->p.y == 5109);
    const uint32_t path1[16][2] = {
        {1734, 5106}, {1734, 5103}, {1737, 5103}, {1740, 5103}, {1740, 5100}, {1740, 5097},
        {1740, 5094}, {1737, 5094}, {1734, 5094}, {1731, 5094}, {1731, 5091}, {1731, 5088},
        {1734, 5088}, {1737, 5088}, {1740, 5088}, {1740, 5085},
    };
    world_agent_place(W, A, 1734, 5108, 2);
    for (int k = 0; k < 16; k++)
        TRY(click_loc_at(LOC_PUFF, osrs_world_pack_tile(path1[k][0], path1[k][1], 2), 1, -1, 0, "ld jump safe puff"));
    TRY(click_loc_at(LOC_EDGE, osrs_world_pack_tile(1740, 5083, 2), 1, -1, 0, "ld jump south edge"));
    CHECK("ld Memory complete (stage 173)", var_is(Q, 173) && ag()->p.x == 1760 && ag()->p.y == 5089);

    /* Trial 5: Hurdles race. */
    TRY(click_loc_at(LOC_SPRING_POWER, osrs_world_pack_tile(1770, 5088, 2), 1, -1, 1, "ld spring to Race"));
    TRY(talk(DREAM_EXPERT, "ld start Race"));
    TRY(choose("Ok."));
    const uint32_t hurdles[4][2] = {{1786, 5085}, {1784, 5091}, {1786, 5096}, {1784, 5101}};
    for (int k = 0; k < 4; k++) {
        while (ag()->p.y <= hurdles[k][1])
            TRY(click_loc_at(LOC_HURDLE, osrs_world_pack_tile(hurdles[k][0], hurdles[k][1], 2), 1, -1, 1, "ld jump hurdle"));
    }
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(1787, 5107, 2), .click = WORLD_CLICK_WALK};
    TRY(act("ld cross race finish"));
    CHECK("ld Race complete (stage 175)", var_is(Q, 175) && ag()->p.x == 1760 && ag()->p.y == 5089);

    /* Trial 6: Mimic (5 emotes). */
    TRY(click_loc_at(LOC_SPRING_MUSIC, osrs_world_pack_tile(1765, 5079, 2), 1, -1, 1, "ld spring to Mimic"));
    TRY(talk(DREAM_MIMIC, "ld start Mimic"));
    TRY(choose("Suppose I may as well have a go."));
    const char* emotes[5] = {"Bow", "Dance", "Wave", "Jump for joy", "Cheer"};
    for (int k = 0; k < 5; k++) TRY(choose(emotes[k]));
    CHECK("ld Mimic complete (stage 177)", var_is(Q, 177) && ag()->p.x == 1760 && ag()->p.y == 5089);

    /* Final fight: Me -> wake up -> Oneiromancer -> quest complete! */
    TRY(talk(DREAM_MAN, "ld Ethereal Being ready for Me"));
    TRY(choose("Of course. I'm ready."));
    CHECK("ld in Me arena (stage 180)", var_is(Q, 180) && ag()->p.x == 1821 && ag()->p.y == 5087);
    TRY(kill_npc(ME, "ld defeat Me"));
    CHECK("ld Me defeated (stage 185, back at center)", var_is(Q, 185) && ag()->p.x == 1760 && ag()->p.y == 5089);

    TRY(talk(DREAM_MAN, "ld Ethereal Being post-Me"));
    TRY(op_loc(LOC_PLINTH, 1, 1, "ld wake up at plinth"));
    TRY(choose("Wake up and return to Lunar Isle."));
    CHECK("ld woke up on Lunar Isle", ag()->p.x == 2074 && ag()->p.y == 3911 && ag()->plane == 0);

    TRY(talk(ONEIROMANCER, "ld complete Lunar Diplomacy"));
    check_done("lunar diplomacy", Q, &s);
    CHECK("ld 50 Astral runes rewarded", w_inv_count(W, A, obj("astralrune")) == 50);

    /* Post-quest: Astral Altar toggles Lunar spellbook (0 -> 2 -> 0 -> 2) & Lunar staff opens Zanaris shed. */
    TRY(op_loc(LOC_ASTRAL_ALTAR, 2, 1, "ld Astral Altar pray -> Lunar"));
    CHECK("ld spellbook switched to Lunar (2)", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SPELLBOOK) == 2);
    TRY(op_loc(LOC_ASTRAL_ALTAR, 2, 1, "ld Astral Altar pray -> Standard"));
    CHECK("ld spellbook switched back to Standard (0)", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SPELLBOOK) == 0);
    TRY(op_loc(LOC_ASTRAL_ALTAR, 2, 1, "ld Astral Altar pray -> Lunar again"));
    CHECK("ld spellbook Lunar again", osrs_quest_var_get(ag()->quest, OSRS_QUEST_VAR_SPELLBOOK) == 2);

    /* Post-quest: Lunar staff replacement buyback (30,000 coins) & Lokar Pirates' Cove return. */
    TRY(equip("lunar_moonclan_liminal_staff", 0));
    drop_all("lunar_moonclan_liminal_staff");
    give("coins", 30000);
    TRY(talk(ONEIROMANCER, "ld Oneiromancer buy back Lunar staff"));
    TRY(choose("Could I buy back a Lunar staff?"));
    CHECK("ld Lunar staff repurchased for 30,000 gp",
          slot_of(obj("lunar_moonclan_liminal_staff")) >= 0 && !w_inv_count(W, A, obj("coins")));
    TRY(click_npc(LOKAR_COVE, 3, -1, "ld Lokar quick Rellekka"));
    CHECK("ld Lokar sailed back to Rellekka", ag()->p.x == 2620 && ag()->p.y == 3693);
    return 1;
}

static int making_history(void) {
    enum {
        Q = OSRS_QUEST_MAKINGHISTORY,
        JORRAL = 3490, ERIN = 8722, DROALAK = 6128, MELINA = 6127, BLANIN = 3496, DRON = 3495, LATHAS = 9228,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress, 0);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, 0);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);

    /* Prereq gate: Jorral refuses before Priest in Peril and The Restless Ghost. */
    TRY(talk(JORRAL, "mh Jorral blocks before prereqs"));
    CHECK("mh still unstarted before prereqs", var_is(Q, 0));

    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].endstate);
    Snapshot s = snap(Q);

    /* Start quest with Jorral at the Outpost. */
    TRY(talk(JORRAL, "mh start with Jorral"));
    TRY(choose("Tell me more."));
    TRY(choose("Ok, I'll make a stand for history!"));
    CHECK("mh started (stage 1)", var_is(Q, 1));

    /* Segment 1: Erin -> Enchanted key -> Feel -> Dig chest north of Castle Wars -> Open chest -> Journal. */
    TRY(talk(ERIN, "mh talk to Erin Silver Merchant"));
    TRY(choose("Ask about the outpost."));
    CHECK("mh received Enchanted key", slot_of(obj("makinghistory_key")) >= 0);
    give("spade", 1);
    world_agent_place(W, A, 2442, 3139, 0);
    TRY(held_op("makinghistory_key", 1, "mh Feel key steaming"));
    TRY(held_op("spade", 1, "mh Dig chest north of Castle Wars"));
    CHECK("mh dug chest", slot_of(obj("makinghistory_chest")) >= 0);
    TRY(use_held("makinghistory_key", "makinghistory_chest", "mh open chest with key"));
    CHECK("mh got Drozal's journal", slot_of(obj("makinghistory_journal")) >= 0 && slot_of(obj("makinghistory_chest")) < 0);

    /* Segment 2: Droalak & Melina in Port Phasmatys with Ghostspeak amulet + strung sapphire amulet. */
    give("amulet_of_ghostspeak", 1);
    give("strung_sapphire_amulet", 1);
    TRY(talk(DROALAK, "mh Droalak incomprehensible without amulet"));
    TRY(equip("amulet_of_ghostspeak", 1));
    TRY(talk(DROALAK, "mh Droalak asks for sapphire amulet for Melina"));
    TRY(talk(MELINA, "mh give sapphire amulet to Melina"));
    CHECK("mh Melina took sapphire amulet and faded",
          slot_of(obj("strung_sapphire_amulet")) < 0 &&
              world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, MELINA) == OSRS_QUEST_NONE);
    TRY(talk(DROALAK, "mh Droalak gives scroll"));
    CHECK("mh received Droalak's scroll", slot_of(obj("makinghistory_scroll1")) >= 0);

    /* Segment 3: Blanin & Dron quiz in Rellekka. */
    TRY(talk(BLANIN, "mh Blanin tips"));
    TRY(talk(DRON, "mh Dron quiz"));
    TRY(choose("I'm after important answers."));
    TRY(choose("Why, you're the famous warrior Dron!"));
    TRY(choose("An iron mace"));
    TRY(choose("Breakfast"));
    TRY(choose("Lunch"));
    TRY(choose("Bunnies"));
    TRY(choose("Red"));
    TRY(choose("36"));
    TRY(choose("8"));
    TRY(choose("Fifth and Fourth"));
    TRY(choose("North East side of town"));
    TRY(choose("Blanin"));
    TRY(choose("Fluffy"));
    TRY(choose("12, but what does that have to do with anything?"));

    /* Report to Jorral -> Letter to King Lathas -> King Lathas -> Letter to Jorral -> Complete! */
    TRY(talk(JORRAL, "mh report all 3 histories to Jorral"));
    CHECK("mh stage 2 with Letter to King Lathas",
          var_is(Q, 2) && slot_of(obj("makinghistory_letter1")) >= 0 && slot_of(obj("makinghistory_journal")) < 0 &&
              slot_of(obj("makinghistory_scroll1")) < 0);
    TRY(talk(LATHAS, "mh deliver letter to King Lathas"));
    CHECK("mh stage 3 with Letter to Jorral",
          var_is(Q, 3) && slot_of(obj("makinghistory_letter2")) >= 0 && slot_of(obj("makinghistory_letter1")) < 0);
    TRY(talk(JORRAL, "mh finish with Jorral"));
    check_done("making history", Q, &s);
    CHECK("mh rewards: 750 coins & Enchanted key kept",
          w_inv_count(W, A, obj("coins")) == 750 && slot_of(obj("makinghistory_key")) >= 0);

    /* Post-quest: Droalak rests in peace. */
    TRY(talk(DROALAK, "mh Droalak post-quest farewell"));
    CHECK("mh Droalak faded away post-quest", world_quest_view(ag(), OSRS_QUEST_MULTI_NPC, DROALAK) == OSRS_QUEST_NONE);
    return 1;
}

static uint32_t spawn_near_q(uint16_t npc, int x, int y, int plane) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        if (W->s->npc_spawns[i].npc != npc) continue;
        uint32_t t = W->s->npc_spawns[i].tile;
        int dx = (int)osrs_world_tile_x(t) - x, dy = (int)osrs_world_tile_y(t) - y;
        int d = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy) + ((int)osrs_world_tile_plane(t) != plane) * 4096;
        if (d < best_d) best_d = d, best = i;
    }
    if (best == WORLD_NONE32) {
        printf("no spawn of npc %u near %d,%d,%d\n", npc, x, y, plane);
        abort();
    }
    return best;
}

static uint32_t spawn_near_pt(uint16_t npc, int x, int y, int plane) {
    return spawn_near_q(npc, x, y, plane);
}

static int click_spawn_from(uint32_t i, uint8_t op, uint32_t x, uint32_t y, uint32_t plane, const char* what) {
    world_agent_place(W, A, x, y, plane);
    step();
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = op};
    return act(what);
}

static int client_of_kourend(void) {
    enum {
        Q = OSRS_QUEST_CLIENTOFKOUREND,
        VEOS_PISC = 2147, LEENZ = 6986, HORACE = 6943, JENNIFER = 305, MUNTY = 7088, REGATH = 7056,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int i = 0; i < OSRS_QUEST_INIT_COUNT; i++)
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_REFS[OSRS_QUEST_INITS[i].ref], OSRS_QUEST_INITS[i].value);
    Snapshot s = snap(Q);
    give("feather", 1);

    TRY(talk(VEOS_PISC, "ck start with Veos"));
    TRY(choose("Have you got any quests for me?"));
    TRY(choose("Yes."));
    CHECK("ck started (stage 1, enchanted scroll held)", var_is(Q, 1) && slot_of(obj("veos_scroll")) >= 0);

    TRY(use_held("feather", "veos_scroll", "ck attune feather to scroll"));
    CHECK("ck enchanted quill created", slot_of(obj("veos_quill")) >= 0 && slot_of(obj("feather")) < 0);

    TRY(talk(LEENZ, "ck Leenz (Port Piscarilius)"));
    TRY(choose("Can I ask you about Port Piscarilius?"));
    TRY(choose("What is there to do in Port Piscarilius?"));

    TRY(talk(HORACE, "ck Horace (Hosidius)"));
    TRY(choose("Can I ask you about Hosidius?"));
    TRY(choose("What is there to do in Hosidius?"));

    TRY(talk(JENNIFER, "ck Jennifer (Shayzien)"));
    TRY(choose("Can I ask you about Shayzien?"));
    TRY(choose("What is there to do in Shayzien?"));

    TRY(talk(MUNTY, "ck Munty (Lovakengj)"));
    TRY(choose("Can I ask you about Lovakengj?"));
    TRY(choose("What is there to do in Lovakengj?"));

    TRY(talk(REGATH, "ck Regath (Arceuus)"));
    TRY(choose("Can I ask you about Arceuus?"));
    TRY(choose("What is there to do in Arceuus?"));
    CHECK("ck all 5 shopkeepers visited (stage 2)", var_is(Q, 2));

    TRY(talk(VEOS_PISC, "ck return to Veos for orb"));
    TRY(choose("Let's talk about your client..."));
    CHECK("ck mysterious orb given (stage 5)",
          var_is(Q, 5) && slot_of(obj("veos_orb")) >= 0 && slot_of(obj("veos_scroll")) < 0 && slot_of(obj("veos_quill")) < 0);

    world_agent_place(W, A, 1824, 3691, 0);
    step();
    TRY(held_op("veos_orb", 1, "ck activate orb away from Dark Altar"));
    CHECK("ck orb inert away from Dark Altar", var_is(Q, 5) && slot_of(obj("veos_orb")) >= 0);

    world_agent_place(W, A, 1715, 3880, 0);
    step();
    TRY(held_op("veos_orb", 1, "ck activate orb at Dark Altar"));
    CHECK("ck orb shattered at Dark Altar (stage 6)",
          var_is(Q, 6) && slot_of(obj("veos_orb")) < 0 && slot_of(obj("broken_glass")) >= 0);

    TRY(talk(VEOS_PISC, "ck complete Client of Kourend"));
    TRY(choose("Let's talk about your client..."));
    check_done("client of kourend", Q, &s);
    CHECK("ck Kharedst's memoirs and 2 antique lamps rewarded",
          w_inv_count(W, A, obj("veos_kharedsts_memoirs")) == 1 && w_inv_count(W, A, obj("veos_lamp")) == 2);

    uint32_t att_before = ag()->p.xp_tenths[OSRS_SKILL_ATTACK];
    for (int k = 0; k < 2; k++) {
        TRY(held_op("veos_lamp", 1, "ck rub antique lamp"));
        TRY(choose("Combat"));
        TRY(choose("Attack"));
    }
    CHECK("ck 2 lamps gave 1000 Attack XP",
          w_inv_count(W, A, obj("veos_lamp")) == 0 && ag()->p.xp_tenths[OSRS_SKILL_ATTACK] == att_before + 10000u);
    return 1;
}

static int bone_voyage(void) {
    enum {
        Q = OSRS_QUEST_BONEVOYAGE,
        CURATOR = 5214, FOREMAN = 1938, SAWMILL = 3101,
        BARGE_GUARD_PORT = 7767, BARGE_GUARD_BARGE = 7768,
        LEAD_NAV = 7819, JR_NAV = 7820,
        JACK_SEAGULL = 1335, ODD_OLD_MAN = 1259, APOTHECARY = 5036,
        LOC_WC_GATEL = 28851, LOC_ROWBOAT_CAMP = 30914,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    /* Prereq gate check: Dig Site not yet done on agent 2 before seeding Dig Site done. */
    if (osrs_quest_status(ag()->quest, OSRS_QUEST_DIGSITE) != OSRS_QUEST_DONE) {
        TRY(talk_from(CURATOR, 3257, 3449, 0, "bv Curator before Dig Site"));
        TRY(choose("Have you any interesting news?"));
        CHECK("bv blocked before Dig Site", var_is(Q, 0));
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_DIGSITE].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DIGSITE].endstate);
    }
    world_skill_set_level(&ag()->p, OSRS_SKILL_WOODCUTTING, 1);
    Snapshot s = snap(Q);

    TRY(talk_from(CURATOR, 3257, 3449, 0, "bv start with Curator"));
    TRY(choose("Have you any interesting news?"));
    TRY(choose("Yes."));
    CHECK("bv started (stage 10)", var_is(Q, 10));

    TRY(talk(FOREMAN, "bv talk to Barge foreman"));
    CHECK("bv foreman asked for sawmill (stage 15)", var_is(Q, 15));

    uint32_t varrock_sawmill = spawn_near_q(SAWMILL, 3302, 3492, 0);
    TRY(click_spawn_from(varrock_sawmill, 1, 3302, 3491, 0, "bv Varrock sawmill proposal"));
    TRY(choose("I'm here on behalf of the museum archaeological team."));
    CHECK("bv sawmill proposal received", slot_of(obj("fossilquest_sawmill_proposal")) >= 0);

    world_agent_place(W, A, 1658, 3505, 0);
    step();
    TRY(click_loc_at(LOC_WC_GATEL, osrs_world_pack_tile(1657, 3505, 0), 1, -1, 0, "bv WC guild gate Berry signs"));
    CHECK("bv sawmill agreement signed by Berry (stage 20)",
          var_is(Q, 20) && slot_of(obj("fossilquest_sawmill_proposal")) < 0 && slot_of(obj("fossilquest_sawmill_agreement")) >= 0);

    TRY(click_spawn_from(varrock_sawmill, 1, 3302, 3491, 0, "bv return agreement to Varrock sawmill"));
    TRY(choose("I'm here on behalf of the museum archaeological team."));
    CHECK("bv agreement delivered (stage 22)", var_is(Q, 22) && slot_of(obj("fossilquest_sawmill_agreement")) < 0);

    TRY(talk(FOREMAN, "bv foreman barge ready"));
    CHECK("bv barge ready (stage 23)", var_is(Q, 23));

    uint32_t port_guard = spawn_near_q(BARGE_GUARD_PORT, 3362, 3446, 0);
    uint32_t barge_guard = spawn_near_q(BARGE_GUARD_BARGE, 3362, 3451, 1);
    uint32_t lead_dig = spawn_near_q(LEAD_NAV, 3363, 3454, 1);
    uint32_t jr_dig = spawn_near_q(JR_NAV, 3363, 3453, 1);
    uint32_t jr_sea = spawn_near_q(JR_NAV, 1820, 4762, 1);
    uint32_t jr_fossil = spawn_near_q(JR_NAV, 3723, 3785, 1);

    TRY(click_spawn_from(port_guard, 3, 3362, 3445, 0, "bv embark barge"));
    CHECK("bv on Digsite barge deck", ag()->p.x == 3364 && ag()->p.y == 3452 && ag()->plane == 1);

    TRY(click_spawn_from(lead_dig, 1, 3364, 3452, 1, "bv Lead Navigator curse"));
    TRY(choose("Yep, that would be me."));
    TRY(choose("I'm aware, no need to tell me about them."));
    CHECK("bv Lead Navigator told of curse (stage 25)", var_is(Q, 25));

    TRY(click_spawn_from(barge_guard, 3, 3364, 3452, 1, "bv disembark barge"));
    CHECK("bv disembarked to Digsite dock", ag()->p.x == 3362 && ag()->p.y == 3445 && ag()->plane == 0);

    TRY(talk(JACK_SEAGULL, "bv Jack Seagull at Rusty Anchor"));
    TRY(choose("Ever made any cursed voyages?"));
    CHECK("bv Jack Seagull consulted (stage 30)", var_is(Q, 30));

    TRY(click_spawn_from(port_guard, 3, 3362, 3445, 0, "bv re-embark barge"));
    TRY(click_spawn_from(lead_dig, 1, 3364, 3452, 1, "bv Lead Navigator wants potion and charm"));
    CHECK("bv Lead Navigator requests potion + charm (stage 35)", var_is(Q, 35));

    TRY(talk(ODD_OLD_MAN, "bv Odd Old Man bone charm"));
    TRY(choose("Talk about lucky charms."));
    TRY(choose("I'm making a cursed voyage."));
    CHECK("bv Bone charm obtained", slot_of(obj("fossilquest_bone_charm")) >= 0);

    give("vodka", 2);
    give("marrentillvial", 1);
    TRY(talk(APOTHECARY, "bv Apothecary Potion of Sealegs"));
    TRY(choose("Talk about something else."));
    TRY(choose("Talk about Bone Voyage."));
    CHECK("bv Potion of Sealegs brewed",
          slot_of(obj("fossilquest_potion")) >= 0 && slot_of(obj("vodka")) < 0 && slot_of(obj("marrentillvial")) < 0);

    TRY(click_spawn_from(port_guard, 3, 3362, 3445, 0, "bv embark with charm and potion"));
    TRY(click_spawn_from(lead_dig, 1, 3364, 3452, 1, "bv give Potion of Sealegs"));
    CHECK("bv Potion of Sealegs delivered", slot_of(obj("fossilquest_potion")) < 0);

    TRY(click_spawn_from(jr_dig, 1, 3364, 3452, 1, "bv give Bone charm and set sail"));
    TRY(choose("I'm ready, let's go."));
    CHECK("bv set sail to sea barge (stage 45)",
          var_is(Q, 45) && slot_of(obj("fossilquest_bone_charm")) < 0 && ag()->p.x == 1821 && ag()->p.y == 4762 && ag()->plane == 1);

    TRY(click_spawn_from(jr_sea, 1, 1821, 4762, 1, "bv steer barge at sea"));
    TRY(choose("Steer right to bring the bow back North."));
    TRY(choose("Steer left to bring the bow back North."));
    TRY(choose("Hoist full sails and hold steady!"));
    check_done("bone voyage", Q, &s);
    CHECK("bv arrived at Fossil Island barge with note book",
          ag()->p.x == 3724 && ag()->p.y == 3785 && ag()->plane == 1 && slot_of(obj("fossil_note_book")) >= 0);

    /* Post-quest transport: Fossil Island barge -> camp -> rowboat to Digsite -> Barge guard Quick-Travel back to Fossil Island. */
    TRY(click_spawn_from(jr_fossil, 3, 3724, 3785, 1, "bv Junior Navigator Travel to camp"));
    CHECK("bv rowed to Fossil Island camp", ag()->p.x == 3724 && ag()->p.y == 3807 && ag()->plane == 0);

    TRY(click_loc_at(LOC_ROWBOAT_CAMP, osrs_world_pack_tile(3723, 3805, 0), 1, -1, 0, "bv rowboat back to Digsite"));
    TRY(choose("Row to the Digsite"));
    CHECK("bv rowboat returned to Digsite", ag()->p.x == 3362 && ag()->p.y == 3445 && ag()->plane == 0);

    TRY(click_spawn_from(port_guard, 4, 3362, 3445, 0, "bv Barge guard Quick-Travel to Fossil Island"));
    CHECK("bv Quick-Travel landed at Fossil Island camp", ag()->p.x == 3724 && ag()->p.y == 3807 && ag()->plane == 0);
    return 1;
}

static int icthlarins_little_helper(void) {
    enum {
        Q = OSRS_QUEST_ICTHLARINSLITTLEHELPER,
        WANDERER = 6187, SPHINX = 4209, HIPRIEST = 6192, EMBALMER = 4202, RAETUL = 4204, CARPENTER = 4203,
        HET = 4195, POSSESSED_PRIEST = 4210, CEREMONY_PRIEST = 11603,
        LOC_GATE_N = 44036, LOC_GATE_SE = 44040, LOC_PYR_DOOR = 6614, LOC_LADDER = 6645,
        LOC_PIT_N = 6632, LOC_PIT_S = 6633, LOC_WEST_DOOR = 44059, LOC_EAST_DOOR = 44060,
        LOC_POT_LIVER = 6634, LOC_SARC = 44600,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_GERTRUDESCAT].progress, OSRS_QUEST_DEFS[OSRS_QUEST_GERTRUDESCAT].endstate);
    give("kittenobject", 1);
    give("tinderbox", 1);
    give("water_skin4", 1);
    give("willow_logs", 1);
    give("ics_little_sap_bucket", 1);
    give("slayer_bag_of_salt", 1);
    give("coins", 100);

    /* Gate blocked before completion; Wanderer starts quest and wakes player inside Sophanem. */
    TRY(click_loc_at(LOC_GATE_N, osrs_world_pack_tile(3283, 2809, 0), 1, -1, 1, "ilh gate before quest"));
    CHECK("ilh gate blocked before quest", var_is(Q, 0));

    TRY(talk(WANDERER, "ilh Wanderer start"));
    TRY(choose("Why? What's your problem with it?"));
    TRY(choose("Ok I'll get your supplies."));
    CHECK("ilh progress 1", var_is(Q, 1));

    TRY(talk(WANDERER, "ilh Wanderer supplies"));
    TRY(choose("Yes. I have them all here."));
    CHECK("ilh woke inside Sophanem (progress 2)", var_is(Q, 2) && ag()->p.x == 3294 && ag()->p.y == 2780);

    /* 1st flashback: enter pyramid, jump pit, solve west door puzzle -> progress 6. */
    TRY(op_loc(LOC_PYR_DOOR, 1, 1, "ilh enter pyramid 1"));
    CHECK("ilh inside pyramid (progress 3)", var_is(Q, 3) && ag()->p.x == 3277 && ag()->p.y == 9172);
    TRY(click_loc_at(LOC_PIT_N, osrs_world_pack_tile(3292, 9194, 0), 2, -1, 1, "ilh pit north 1"));
    CHECK("ilh crossed pit north", ag()->p.y == 9198);
    TRY(click_loc_at(LOC_WEST_DOOR, osrs_world_pack_tile(3280, 9199, 0), 1, -1, 1, "ilh west door puzzle"));
    TRY(choose("Align the tiles to unlock the door."));
    CHECK("ilh west puzzle solved (progress 6)", var_is(Q, 6) && ag()->p.y == 9198);
    TRY(click_loc_at(LOC_WEST_DOOR, osrs_world_pack_tile(3280, 9199, 0), 1, -1, 0, "ilh west door exit"));
    TRY(click_loc_at(LOC_PIT_S, osrs_world_pack_tile(3292, 9196, 0), 2, -1, 1, "ilh pit south 1"));
    TRY(op_loc(LOC_LADDER, 1, 1, "ilh pyramid exit 1"));
    CHECK("ilh exited pyramid", ag()->p.x == 3294 && ag()->p.y == 2780);

    /* Sphinx riddle -> High Priest. */
    TRY(talk(SPHINX, "ilh Sphinx riddle"));
    TRY(choose("I need help."));
    TRY(choose("Okay, that sounds fair."));
    TRY(choose("9."));
    TRY(choose("Totally positive."));
    CHECK("ilh Sphinx token (progress 8)", var_is(Q, 8) && slot_of(obj("ics_little_sphinxstatue")) >= 0);
    TRY(talk(HIPRIEST, "ilh High Priest token"));
    CHECK("ilh High Priest sends back to pyramid (progress 10)", var_is(Q, 10) && slot_of(obj("ics_little_sphinxstatue")) < 0);

    /* 2nd flashback: take jar, defeat Apparition, jump pit back & forth, return jar -> progress 15. */
    TRY(op_loc(LOC_PYR_DOOR, 1, 1, "ilh enter pyramid 2"));
    TRY(click_loc_at(LOC_PIT_N, osrs_world_pack_tile(3292, 9194, 0), 2, -1, 1, "ilh pit north 2"));
    CHECK("ilh 2nd flashback (progress 11)", var_is(Q, 11));
    TRY(click_loc_at(LOC_WEST_DOOR, osrs_world_pack_tile(3280, 9199, 0), 1, -1, 1, "ilh west door 2"));
    TRY(click_loc_at(LOC_POT_LIVER, osrs_world_pack_tile(3286, 9194, 0), 1, -1, 1, "ilh take Het jar"));
    CHECK("ilh jar held and Apparition spawned", slot_of(obj("ics_little_canopic_jar_liver")) >= 0 && owned_of(HET) != WORLD_NONE32);
    TRY(kill_owned(HET, "ilh kill Apparition"));
    CHECK("ilh Apparition killed (progress 12)", var_is(Q, 12));
    TRY(click_loc_at(LOC_WEST_DOOR, osrs_world_pack_tile(3280, 9199, 0), 1, -1, 1, "ilh west exit 2"));
    TRY(click_loc_at(LOC_PIT_S, osrs_world_pack_tile(3292, 9196, 0), 2, -1, 1, "ilh pit south 2"));
    CHECK("ilh pit south (progress 13)", var_is(Q, 13));
    TRY(click_loc_at(LOC_PIT_N, osrs_world_pack_tile(3292, 9194, 0), 2, -1, 1, "ilh pit north 3"));
    CHECK("ilh pit north (progress 14)", var_is(Q, 14));
    TRY(click_loc_at(LOC_WEST_DOOR, osrs_world_pack_tile(3280, 9199, 0), 1, -1, 1, "ilh west door 3"));
    TRY(use_on_loc("ics_little_canopic_jar_liver", LOC_SARC, osrs_world_pack_tile(3280, 9191, 0), 1, "ilh return jar"));
    CHECK("ilh jar returned (progress 15)", var_is(Q, 15) && slot_of(obj("ics_little_canopic_jar_liver")) < 0);
    TRY(click_loc_at(LOC_WEST_DOOR, osrs_world_pack_tile(3280, 9199, 0), 1, -1, 1, "ilh west exit 3"));
    TRY(click_loc_at(LOC_PIT_S, osrs_world_pack_tile(3292, 9196, 0), 2, -1, 1, "ilh pit south 3"));
    TRY(op_loc(LOC_LADDER, 1, 1, "ilh pyramid exit 2"));

    /* Ceremony prep: High Priest -> Embalmer -> Raetul -> Embalmer -> Carpenter -> progress 18. */
    TRY(talk(HIPRIEST, "ilh High Priest prep"));
    TRY(choose("Sure, no problem."));
    CHECK("ilh prep started (progress 16)", var_is(Q, 16));
    TRY(talk(EMBALMER, "ilh Embalmer intro"));
    TRY(talk(RAETUL, "ilh Raetul linen"));
    TRY(choose("Buy linen for 30 coins."));
    CHECK("ilh linen bought", slot_of(obj("ics_little_linen")) >= 0);
    TRY(talk(EMBALMER, "ilh Embalmer deliver"));
    TRY(talk(CARPENTER, "ilh Carpenter willow logs"));
    CHECK("ilh holy symbol + progress 18", var_is(Q, 18) && slot_of(obj("ics_little_holy_symbol")) >= 0);

    /* 3rd flashback: symbol on east sarcophagus, cross pit & back, kill Possessed Priest, talk ceremony Priest, finish with High Priest. */
    TRY(op_loc(LOC_PYR_DOOR, 1, 1, "ilh enter pyramid 3"));
    TRY(click_loc_at(LOC_PIT_N, osrs_world_pack_tile(3292, 9194, 0), 2, -1, 1, "ilh pit north 4"));
    TRY(click_loc_at(LOC_EAST_DOOR, osrs_world_pack_tile(3306, 9199, 0), 1, -1, 1, "ilh east door 1"));
    TRY(use_on_loc("ics_little_holy_symbol", LOC_SARC, osrs_world_pack_tile(3305, 9191, 0), 1, "ilh place holy symbol"));
    CHECK("ilh holy symbol placed (progress 20)", var_is(Q, 20) && slot_of(obj("ics_little_holy_symbol")) < 0);
    TRY(click_loc_at(LOC_EAST_DOOR, osrs_world_pack_tile(3306, 9199, 0), 1, -1, 1, "ilh east exit 1"));
    TRY(click_loc_at(LOC_PIT_S, osrs_world_pack_tile(3292, 9196, 0), 2, -1, 1, "ilh pit south 4"));
    CHECK("ilh progress 21", var_is(Q, 21));
    TRY(click_loc_at(LOC_PIT_N, osrs_world_pack_tile(3292, 9194, 0), 2, -1, 1, "ilh pit north 5"));
    CHECK("ilh progress 22", var_is(Q, 22));
    TRY(click_loc_at(LOC_EAST_DOOR, osrs_world_pack_tile(3306, 9199, 0), 1, -1, 1, "ilh east door boss"));
    CHECK("ilh Possessed Priest spawned", owned_of(POSSESSED_PRIEST) != WORLD_NONE32);
    TRY(kill_owned(POSSESSED_PRIEST, "ilh kill Possessed Priest"));
    CHECK("ilh Possessed Priest killed (progress 23)", var_is(Q, 23) && owned_of(CEREMONY_PRIEST) != WORLD_NONE32);
    uint32_t cp = owned_of(CEREMONY_PRIEST);
    IN[A] = (WorldInput){.handle = cp, .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("ilh ceremony High Priest"));
    CHECK("ilh 4th flashback done (progress 25)", var_is(Q, 25));
    TRY(click_loc_at(LOC_EAST_DOOR, osrs_world_pack_tile(3306, 9199, 0), 1, -1, 1, "ilh east exit 2"));
    TRY(click_loc_at(LOC_PIT_S, osrs_world_pack_tile(3292, 9196, 0), 2, -1, 1, "ilh pit south 5"));
    TRY(op_loc(LOC_LADDER, 1, 1, "ilh pyramid exit 3"));

    Snapshot before = snap(Q);
    TRY(talk(HIPRIEST, "ilh High Priest finish"));
    check_done("icthlarin's little helper", Q, &before);
    CHECK("ilh Catspeak amulet rewarded", slot_of(obj("ics_little_amulet_of_catspeak")) >= 0);

    /* Post-quest gates open. */
    world_agent_place(W, A, 3283, 2810, 0);
    step();
    TRY(click_loc_at(LOC_GATE_N, osrs_world_pack_tile(3283, 2809, 0), 1, -1, 0, "ilh north gate in"));
    CHECK("ilh north gate lets player in", ag()->p.y == 2808);
    world_agent_place(W, A, 3321, 2761, 0);
    step();
    TRY(click_loc_at(LOC_GATE_SE, osrs_world_pack_tile(3322, 2761, 0), 1, -1, 0, "ilh SE gate out"));
    CHECK("ilh SE gate lets player out", ag()->p.x == 3324);
    return 1;
}

static int contact_quest(void) {
    enum {
        Q = OSRS_QUEST_CONTACT,
        HIPRIEST = 6192, JEX = 3875, MAISA = 6164, OSMAN_AK = 4286, OSMAN_DESERT = 6166, OSMAN_CAVE = 11567,
        GIANT_SCARAB = 797,
        LOC_BOSS_DOWN = 20287, LOC_BOSS_UP = 20286, LOC_KALEEF = 44597,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);

    TRY(talk(HIPRIEST, "ct High Priest start"));
    TRY(choose("Sounds like a quest for me; I can't turn that down!"));
    TRY(choose("Is there any way into Menaphos from below?"));
    CHECK("ct progress 20", var_is(Q, 20));

    TRY(talk(JEX, "ct Jex"));
    TRY(choose("Better get down there."));
    CHECK("ct progress 30", var_is(Q, 30));

    TRY(click_loc_at(LOC_BOSS_DOWN, osrs_world_pack_tile(2116, 4365, 2), 1, -1, 1, "ct climb down to boss cavern"));
    CHECK("ct in scarab bottom", ag()->p.x == 2296 && ag()->p.y == 4297);
    TRY(click_loc_at(LOC_KALEEF, osrs_world_pack_tile(2284, 4315, 0), 1, -1, 1, "ct search Kaleef"));
    CHECK("ct parchment obtained (progress 40)", var_is(Q, 40) && slot_of(obj("contact_kaleef_scroll")) >= 0);
    TRY(held_op("contact_kaleef_scroll", 1, "ct read parchment"));
    CHECK("ct progress 50", var_is(Q, 50));

    TRY(talk_from(MAISA, 2263, 4317, 0, "ct talk Maisa across chasm"));
    TRY(choose("Draynor Village"));
    TRY(choose("Leela"));
    CHECK("ct Maisa quiz passed (progress 60)", var_is(Q, 60));

    TRY(talk(OSMAN_AK, "ct Osman Al Kharid"));
    TRY(choose("I want to talk to you about Sophanem"));
    TRY(choose("It would drive a wedge between the Menaphite cities."));
    CHECK("ct Osman meets outside Sophanem (progress 70)", var_is(Q, 70));

    TRY(talk(OSMAN_DESERT, "ct Osman outside Sophanem"));
    TRY(choose("I know of a secret entrance to the north."));
    CHECK("ct Osman heads into dungeon (progress 90)", var_is(Q, 90));

    /* Enter boss cavern area -> Giant Scarab spawns -> kill -> Osman in cave gives Keris -> High Priest completes. */
    world_agent_place(W, A, 2285, 4302, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(2284, 4310, 0), .click = WORLD_CLICK_WALK};
    TRY(act("ct walk into boss cave"));
    CHECK("ct Giant Scarab spawned", owned_of(GIANT_SCARAB) != WORLD_NONE32);
    TRY(kill_owned(GIANT_SCARAB, "ct kill Giant Scarab"));
    CHECK("ct Giant Scarab killed (progress 110)", var_is(Q, 110));

    TRY(talk(OSMAN_CAVE, "ct Osman in cave"));
    CHECK("ct Keris received (progress 120)", var_is(Q, 120) && slot_of(obj("contact_keris")) >= 0);

    TRY(click_loc_at(LOC_BOSS_UP, osrs_world_pack_tile(2297, 4297, 0), 1, -1, 1, "ct climb up from boss cavern"));
    CHECK("ct back in labyrinth", ag()->plane == 2);

    Snapshot before = snap(Q);
    TRY(talk(HIPRIEST, "ct High Priest complete"));
    check_done("contact!", Q, &before);
    CHECK("ct Combat lamp rewarded", slot_of(obj("contact_lantern")) >= 0);

    /* Rub Combat lamp twice for 2 x 7,000 Attack XP. */
    uint32_t att0 = ag()->p.xp_tenths[OSRS_SKILL_ATTACK];
    TRY(held_op("contact_lantern", 1, "ct rub combat lamp 1"));
    TRY(choose("Attack"));
    TRY(held_op("contact_lantern", 1, "ct rub combat lamp 2"));
    TRY(choose("Attack"));
    CHECK("ct Combat lamp gave 14,000 Attack XP and vanished",
          ag()->p.xp_tenths[OSRS_SKILL_ATTACK] == att0 + 140000 && slot_of(obj("contact_lantern")) < 0);
    return 1;
}

static int beneath_cursed_sands(void) {
    enum {
        Q = OSRS_QUEST_BENEATHCURSEDSANDS,
        JAMILA = 3892, MAISA_CAMP = 3885, MAISA_NECRO = 3886, MAISA_NARDAH = 4190, MAISA_SOPH = 4191,
        GUARD1 = 4281, HEAD_GUARD = 11529, SCARAB_MAGE = 11508, MEHHAR = 4200,
        CHAMPION = 11483, SCABARAS_PRIEST = 11480, ZAHUR = 4753, CROC = 11512,
        HIPRIEST = 6192, AKH = 11492,
        LOC_TOA = 44596, LOC_FURNACE = 2883, LOC_WELL = 6630, LOC_PILLAR = 6579, LOC_TOMB_IN = 6643,
        LOC_EMBLEM_PLQ = 20392, LOC_RIDDLE_PLQ = 20391,
        LOC_URN1 = 44587, LOC_URN2 = 44588, LOC_URN3 = 44589, LOC_URN4 = 44590,
        LOC_WALL_LEVER = 20288, LOC_KEY_URN = 44591,
        LOC_UPPER_DOOR = 43960, LOC_PRIEST_DOOR = 43963,
        LOC_STEP_STONE = 43988, LOC_LILY = 44593, LOC_CHEM = 44594,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 62);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 55);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 55);
    give("coal", 1);
    give("tinderbox", 1);
    give("spade", 1);
    give("iron_bar", 1);
    give("raw_beef", 1);

    /* Part 1: Jamila -> message -> Maisa camp -> Necropolis -> Head Menaphite Guard -> Maisa camp. */
    TRY(talk(JAMILA, "bcs Jamila start"));
    TRY(choose("What's this special item?"));
    TRY(choose("Yes."));
    CHECK("bcs progress 2 + message", var_is(Q, 2) && slot_of(obj("bcs_maisa_message")) >= 0);
    TRY(held_op("bcs_maisa_message", 1, "bcs read message"));
    CHECK("bcs progress 4", var_is(Q, 4));
    TRY(talk(MAISA_CAMP, "bcs Maisa camp to necropolis"));
    TRY(choose("Let's go."));
    CHECK("bcs at necropolis (progress 12)", var_is(Q, 12) && ag()->p.x == 3326 && ag()->p.y == 2742);
    TRY(click_loc_at(LOC_TOA, osrs_world_pack_tile(3357, 2711, 0), 1, -1, 1, "bcs inspect blocked pyramid entry"));
    CHECK("bcs inspected entry (progress 14)", var_is(Q, 14));
    TRY(talk(GUARD1, "bcs talk Menaphite Guard"));
    CHECK("bcs Head Menaphite Guard spawned (progress 16)", var_is(Q, 16) && owned_of(HEAD_GUARD) != WORLD_NONE32);
    TRY(kill_owned(HEAD_GUARD, "bcs kill Head Menaphite Guard"));
    CHECK("bcs Head Menaphite Guard killed (progress 20)", var_is(Q, 20));
    TRY(talk(MAISA_NECRO, "bcs Maisa necropolis"));
    CHECK("bcs progress 22", var_is(Q, 22));
    TRY(talk(MAISA_CAMP, "bcs Maisa camp Ullek"));
    CHECK("bcs progress 26", var_is(Q, 26));

    /* Part 2: Ruins of Ullek (furnace, well, tablet, dig chest, mould, iron emblem, pillar). */
    TRY(click_loc_at(LOC_FURNACE, osrs_world_pack_tile(3404, 2823, 0), 1, -1, 1, "bcs furnace inspect"));
    CHECK("bcs furnace inspected (28)", var_is(Q, 28));
    TRY(click_loc_at(LOC_FURNACE, osrs_world_pack_tile(3404, 2823, 0), 1, -1, 0, "bcs furnace refuel"));
    CHECK("bcs furnace refueled (30)", var_is(Q, 30));
    TRY(click_loc_at(LOC_FURNACE, osrs_world_pack_tile(3404, 2823, 0), 1, -1, 0, "bcs furnace light"));
    CHECK("bcs furnace lit (32)", var_is(Q, 32));
    TRY(click_loc_at(LOC_WELL, osrs_world_pack_tile(3400, 2828, 0), 1, -1, 1, "bcs search well"));
    CHECK("bcs tablet held", slot_of(obj("bcs_tablet")) >= 0);
    TRY(held_op("bcs_tablet", 1, "bcs read tablet"));

    world_agent_place(W, A, 3414, 2789, 0);
    step();
    TRY(held_op("spade", 1, "bcs dig Akhem chest"));
    CHECK("bcs chest unearthed", slot_of(obj("bcs_chest")) >= 0);
    TRY(held_op("bcs_chest", 1, "bcs open chest"));
    TRY(choose("1118513"));
    CHECK("bcs scarab mould held", slot_of(obj("bcs_emblem_mould")) >= 0);

    TRY(click_loc_at(LOC_FURNACE, osrs_world_pack_tile(3404, 2823, 0), 2, -1, 1, "bcs smelt scarab emblem"));
    CHECK("bcs iron scarab emblem (34)", var_is(Q, 34) && slot_of(obj("bcs_emblem")) >= 0);
    TRY(click_loc_at(LOC_PILLAR, osrs_world_pack_tile(3417, 2847, 0), 1, -1, 1, "bcs insert emblem"));
    CHECK("bcs emblem inserted (38)", var_is(Q, 38));
    TRY(click_loc_at(LOC_PILLAR, osrs_world_pack_tile(3417, 2847, 0), 1, -1, 0, "bcs rotate emblem"));
    TRY(choose("Rotate so the scarab faces downward."));
    CHECK("bcs tomb opened (40)", var_is(Q, 40));

    /* Part 3: Scabaras Dungeon (2 Scarab Mages, 2 corridor levers, 4 urns, Mehhar, key, Champion, High Priest of Scabaras). */
    TRY(click_loc_at(LOC_TOMB_IN, osrs_world_pack_tile(3408, 2847, 0), 1, -1, 1, "bcs enter tomb"));
    CHECK("bcs Scarab Mages spawned", ag()->p.x == 3445 && ag()->p.y == 9248 && ag()->plane == 2 && owned_of(SCARAB_MAGE) != WORLD_NONE32);
    TRY(kill_owned(SCARAB_MAGE, "bcs kill Scarab Mage 1"));
    TRY(kill_owned(SCARAB_MAGE, "bcs kill Scarab Mage 2"));
    CHECK("bcs both Scarab Mages killed (42)", var_is(Q, 42));

    world_agent_place(W, A, 3433, 9223, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3438, 9223, 0), .click = WORLD_CLICK_WALK};
    TRY(act("bcs pull south lever"));
    CHECK("bcs south lever pulled (44)", var_is(Q, 44));
    world_agent_place(W, A, 3433, 9273, 0);
    step();
    IN[A] = (WorldInput){.tile = osrs_world_pack_tile(3438, 9273, 0), .click = WORLD_CLICK_WALK};
    TRY(act("bcs pull north lever"));
    CHECK("bcs north lever pulled (46)", var_is(Q, 46));

    TRY(click_loc_at(LOC_EMBLEM_PLQ, osrs_world_pack_tile(3391, 9245, 0), 1, -1, 1, "bcs take 4 emblems"));
    TRY(click_loc_at(LOC_RIDDLE_PLQ, osrs_world_pack_tile(3391, 9251, 0), 1, -1, 1, "bcs read riddle"));
    TRY(click_loc_at(LOC_URN1, osrs_world_pack_tile(3394, 9245, 0), 1, -1, 1, "bcs urn 1"));
    TRY(click_loc_at(LOC_URN2, osrs_world_pack_tile(3394, 9247, 0), 1, -1, 1, "bcs urn 2"));
    TRY(click_loc_at(LOC_URN3, osrs_world_pack_tile(3394, 9249, 0), 1, -1, 1, "bcs urn 3"));
    TRY(click_loc_at(LOC_URN4, osrs_world_pack_tile(3394, 9251, 0), 1, -1, 1, "bcs urn 4"));
    TRY(click_loc_at(LOC_WALL_LEVER, osrs_world_pack_tile(3390, 9247, 0), 1, -1, 1, "bcs pull wall lever"));
    CHECK("bcs urn riddle solved (48)", var_is(Q, 48));

    TRY(talk(MEHHAR, "bcs talk Mehhar"));
    CHECK("bcs Mehhar spoken (54)", var_is(Q, 54));
    TRY(click_loc_at(LOC_KEY_URN, osrs_world_pack_tile(3368, 9248, 0), 1, -1, 1, "bcs search key urn"));
    CHECK("bcs rusty key held (58)", var_is(Q, 58) && slot_of(obj("bcs_tomb_key")) >= 0);

    world_agent_place(W, A, 3433, 9248, 2);
    step();
    TRY(click_loc_at(LOC_UPPER_DOOR, osrs_world_pack_tile(3432, 9248, 2), 1, -1, 0, "bcs unlock Champion door"));
    CHECK("bcs Champion spawned (60)", var_is(Q, 60) && owned_of(CHAMPION) != WORLD_NONE32);
    TRY(kill_owned(CHAMPION, "bcs kill Champion of Scabaras"));
    CHECK("bcs Champion killed (62)", var_is(Q, 62));

    world_agent_place(W, A, 3422, 9248, 2);
    step();
    TRY(click_loc_at(LOC_PRIEST_DOOR, osrs_world_pack_tile(3421, 9248, 2), 1, -1, 0, "bcs open Scabaras priest door"));
    TRY(talk(SCABARAS_PRIEST, "bcs free High Priest of Scabaras"));
    CHECK("bcs High Priest of Scabaras freed (68)", var_is(Q, 68));

    /* Part 4: Nardah (Zahur, crocodile, Lily of the Elid, chemistry table, cure crate). */
    TRY(talk(ZAHUR, "bcs Zahur Nardah"));
    CHECK("bcs Zahur lily step (72)", var_is(Q, 72));
    world_agent_place(W, A, 3353, 2921, 0);
    step();
    TRY(click_loc_at(LOC_STEP_STONE, osrs_world_pack_tile(3353, 2923, 0), 1, -1, 0, "bcs feed crocodile at stepping stone"));
    CHECK("bcs crocodile fed (76)", var_is(Q, 76));
    TRY(click_loc_at(LOC_LILY, osrs_world_pack_tile(3353, 2927, 0), 1, -1, 1, "bcs pick Lily of the Elid"));
    CHECK("bcs Lily picked (78)", var_is(Q, 78) && slot_of(obj("bcs_lily")) >= 0);
    TRY(talk(ZAHUR, "bcs give Lily to Zahur"));
    CHECK("bcs chemistry table active (82)", var_is(Q, 82));
    TRY(click_loc_at(LOC_CHEM, osrs_world_pack_tile(3423, 2905, 0), 1, -1, 1, "bcs chemistry table"));
    TRY(choose("Raise middle and right to max, lower right to half, then tune middle to the mark."));
    CHECK("bcs chemistry complete (84)", var_is(Q, 84));
    TRY(talk(ZAHUR, "bcs Zahur cure crate"));
    CHECK("bcs cure crate held (86)", var_is(Q, 86) && slot_of(obj("bcs_cure_crate")) >= 0);

    /* Part 5: Deliver cure crate -> Menaphite Akh -> completion + TOA unlocked. */
    TRY(talk(HIPRIEST, "bcs deliver cure crate"));
    CHECK("bcs cure delivered (92)", var_is(Q, 92) && slot_of(obj("bcs_cure_crate")) < 0);
    TRY(talk(MAISA_NECRO, "bcs Maisa Akh fight"));
    CHECK("bcs Menaphite Akh spawned (98)", var_is(Q, 98) && owned_of(AKH) != WORLD_NONE32);
    TRY(kill_owned(AKH, "bcs kill Menaphite Akh"));
    CHECK("bcs Menaphite Akh killed (102) + TOA entrance unlocked",
          var_is(Q, 102) && world_quest_view(ag(), OSRS_QUEST_MULTI_LOC, LOC_TOA) == 44010);

    Snapshot before = snap(Q);
    TRY(talk(MAISA_SOPH, "bcs complete with Maisa"));
    check_done("beneath cursed sands", Q, &before);
    CHECK("bcs Keris partisan + Circlet of water rewarded",
          slot_of(obj("keris_partisan")) >= 0 && slot_of(obj("water_circlet")) >= 0);
    (void)MAISA_NARDAH; (void)LOC_TOMB_IN; (void)LOC_STEP_STONE;
    return 1;
}

static int dream_mentor(void) {
    enum {
        Q = OSRS_QUEST_DREAMMENTOR,
        CYRISUS_CAVE = 3465, JACK_MULTI = 6126, ONEIROMANCER = 3835,
        CYRISUS_OUT = 6124, CYRISUS_BRAZIER = 6125,
        INADEQUACY = 3473, EVERLASTING = 3474, UNTOUCHABLE = 3475, ILLUSIVE = 3476,
        LOC_CAVE_WALL = 11399, LOC_LUNAR_WELL = 14998, LOC_BRAZIER = 17025, LOC_PLINTH = 11398,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    give("lunar_seal_of_passage", 1);

    /* Prereq gate: Eadgar's Ruse required before starting. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_EADGARSRUSE].progress, 0);
    TRY(click_loc_at(LOC_CAVE_WALL, osrs_world_pack_tile(2335, 10346, 2), 1, -1, 1, "dm crawl into cave"));
    CHECK("dm crawled into Cyrisus cave", ag()->p.x == 2341 && ag()->p.y == 10356 && ag()->plane == 2);
    TRY(talk(CYRISUS_CAVE, "dm refused without Eadgar's Ruse"));
    CHECK("dm blocked without Eadgar's Ruse", var_is(Q, 0));

    /* Set Eadgar's Ruse done and start Dream Mentor (A=2 already has Lunar Diplomacy done + Combat 99). */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_EADGARSRUSE].progress, OSRS_QUEST_DEFS[OSRS_QUEST_EADGARSRUSE].endstate);
    Snapshot s = snap(Q);
    TRY(talk(CYRISUS_CAVE, "dm start with Fallen Man"));
    TRY(choose("Yes."));
    CHECK("dm started (stage 2)", var_is(Q, 2));

    /* Feed 3 alternating food types through phases 1, 2, 3 (4 + 4 + 6 = 14 foods) + same-food rejection check. */
    give("shark", 7);
    give("lobster", 7);
    give("cake", 7);
    TRY(click_npc(CYRISUS_CAVE, 0, slot_of(obj("shark")), "dm feed shark 1"));
    uint32_t sharks_after1 = w_inv_count(W, A, obj("shark"));
    TRY(click_npc(CYRISUS_CAVE, 0, slot_of(obj("shark")), "dm feed same food rejected"));
    CHECK("dm same food twice in a row rejected", w_inv_count(W, A, obj("shark")) == sharks_after1);
    const char* p1[3] = {"lobster", "cake", "shark"};
    for (int k = 0; k < 3; k++) TRY(click_npc(CYRISUS_CAVE, 0, slot_of(obj(p1[k])), "dm feed phase 1"));
    TRY(talk(CYRISUS_CAVE, "dm encourage phase 1"));
    TRY(choose("Just don't worry."));
    TRY(choose("Of course."));
    CHECK("dm phase 1 done (stage 4)", var_is(Q, 4));

    const char* p2[4] = {"lobster", "cake", "shark", "lobster"};
    for (int k = 0; k < 4; k++) TRY(click_npc(CYRISUS_CAVE, 0, slot_of(obj(p2[k])), "dm feed phase 2"));
    TRY(talk(CYRISUS_CAVE, "dm encourage phase 2"));
    TRY(choose("You're doing great, Cyrisus."));
    TRY(choose("Everyone gets scared sometimes."));
    CHECK("dm phase 2 done (stage 6)", var_is(Q, 6));

    const char* p3[6] = {"cake", "shark", "lobster", "cake", "shark", "lobster"};
    for (int k = 0; k < 6; k++) TRY(click_npc(CYRISUS_CAVE, 0, slot_of(obj(p3[k])), "dm feed phase 3"));
    TRY(talk(CYRISUS_CAVE, "dm encourage phase 3"));
    TRY(choose("You can do this!"));
    TRY(choose("I'll help you get your gear back."));
    CHECK("dm phase 3 done (stage 16, Jack in Lunar bank)", var_is(Q, 16));

    /* Exit cave, talk to 'Bird's-Eye' Jack across bank booth for Cyrisus's chest -> return to Cyrisus. */
    TRY(click_loc_at(LOC_CAVE_WALL, osrs_world_pack_tile(2341, 10355, 2), 1, -1, 1, "dm crawl out of cave"));
    CHECK("dm crawled out to Lunar mine", ag()->p.x == 2335 && ag()->p.y == 10345 && ag()->plane == 2);
    TRY(talk_from(JACK_MULTI, 2099, 3919, 0, "dm talk to Bird's-Eye Jack"));
    TRY(choose("Cyrisus in the mine"));
    TRY(choose("Melee set (Dragon med helm, Ahrim's robes, Ranger boots, Abyssal whip)"));
    CHECK("dm got Cyrisus chest (stage 18)", var_is(Q, 18) && slot_of(obj("dream_chest")) >= 0);

    TRY(talk(CYRISUS_CAVE, "dm give Cyrisus chest"));
    TRY(choose("Talk about the Armament"));
    CHECK("dm armament 100 (stage 20)", var_is(Q, 20) && slot_of(obj("dream_chest")) < 0);

    /* Phase 4 feeding (6 foods -> health 100) + encourage -> Cyrisus moves outside by Oneiromancer. */
    const char* p4[6] = {"cake", "shark", "lobster", "cake", "shark", "lobster"};
    for (int k = 0; k < 6; k++) TRY(click_npc(CYRISUS_CAVE, 0, slot_of(obj(p4[k])), "dm feed phase 4"));
    TRY(talk(CYRISUS_CAVE, "dm encourage phase 4"));
    TRY(choose("You're ready to face your fears."));
    CHECK("dm ready for Oneiromancer (stage 22)", var_is(Q, 22));

    /* Oneiromancer gives Dream vial (empty) -> brew Dream potion -> light brazier -> Dreamland arena. */
    TRY(talk(ONEIROMANCER, "dm Oneiromancer Cyrisus"));
    TRY(choose("Cyrisus."));
    CHECK("dm got Dream vial empty (stage 24)", var_is(Q, 24) && slot_of(obj("dream_vial_empty")) >= 0);

    give("eadgar_goutweed_herb", 1);
    give("astralrune", 1);
    give("hammer", 1);
    give("pestle_and_mortar", 1);
    give("tinderbox", 1);
    TRY(use_on_loc("dream_vial_empty", LOC_LUNAR_WELL, 0, 1, "dm fill dream vial"));
    CHECK("dm dream vial filled", slot_of(obj("dream_vial_water")) >= 0);
    TRY(use_held("eadgar_goutweed_herb", "dream_vial_water", "dm add goutweed"));
    CHECK("dm goutweed added", slot_of(obj("dream_vial_weed")) >= 0);
    TRY(use_held("hammer", "astralrune", "dm smash astral rune"));
    CHECK("dm astral shards made", slot_of(obj("dream_astral_shards")) >= 0);
    TRY(use_held("pestle_and_mortar", "dream_astral_shards", "dm grind astral shards"));
    CHECK("dm ground astral rune made", slot_of(obj("dream_groundastral")) >= 0);
    TRY(use_held("dream_groundastral", "dream_vial_weed", "dm mix dream potion"));
    CHECK("dm Dream potion brewed", slot_of(obj("dream_vial_full")) >= 0);

    TRY(use_on_loc("tinderbox", LOC_BRAZIER, 0, 1, "dm light brazier"));
    TRY(talk(CYRISUS_BRAZIER, "dm enter Dreamland"));
    TRY(choose("Yes, let's go!"));
    CHECK("dm entered Dreamland arena with prayer drained",
          ag()->p.x == 1824 && ag()->p.y == 5162 && ag()->plane == 2 && ag()->p.current[OSRS_SKILL_PRAYER] == 0);

    /* Test lectern exit + re-entry without re-brewing potion. */
    TRY(op_loc(LOC_PLINTH, 2, 1, "dm leave Dreamland via lectern"));
    CHECK("dm exited via lectern", ag()->p.x == 2074 && ag()->p.y == 3911 && ag()->plane == 0);
    TRY(talk(CYRISUS_BRAZIER, "dm re-enter Dreamland"));
    TRY(choose("Yes, let's go!"));
    CHECK("dm re-entered Dreamland", ag()->p.x == 1824 && ag()->p.y == 5162 && ag()->plane == 2);

    /* Defeat all 4 nightmares in sequence: Inadequacy -> Everlasting -> Untouchable -> Illusive. */
    TRY(kill_npc(INADEQUACY, "dm defeat The Inadequacy"));
    CHECK("dm The Everlasting spawned", owned_of(EVERLASTING) != WORLD_NONE32);
    TRY(kill_owned(EVERLASTING, "dm defeat The Everlasting"));
    CHECK("dm The Untouchable spawned", owned_of(UNTOUCHABLE) != WORLD_NONE32);
    TRY(kill_owned(UNTOUCHABLE, "dm defeat The Untouchable"));
    CHECK("dm The Illusive spawned", owned_of(ILLUSIVE) != WORLD_NONE32);
    TRY(kill_owned(ILLUSIVE, "dm defeat The Illusive"));
    CHECK("dm all 4 nightmares defeated (stage 26, back on Lunar Isle)",
          var_is(Q, 26) && ag()->p.x == 2074 && ag()->p.y == 3911 && ag()->plane == 0);

    /* Complete Dream Mentor at Oneiromancer -> verify 2 QP, 15k HP XP, 10k Magic XP, unlock, Dreamy lamp. */
    TRY(talk(ONEIROMANCER, "dm complete at Oneiromancer"));
    TRY(choose("Cyrisus."));
    check_done("dream mentor", Q, &s);
    CHECK("dm additional Lunar spells unlocked", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DREAM_MENTOR_SPELLS));
    CHECK("dm Dreamy lamp awarded", slot_of(obj("dream_lantern")) >= 0);

    uint32_t str_xp = ag()->p.xp_tenths[OSRS_SKILL_STRENGTH];
    TRY(held_op("dream_lantern", 1, "dm rub Dreamy lamp"));
    TRY(choose("Strength"));
    CHECK("dm Dreamy lamp granted 15,000 Strength XP",
          slot_of(obj("dream_lantern")) < 0 && ag()->p.xp_tenths[OSRS_SKILL_STRENGTH] == str_xp + 150000u);
    (void)CYRISUS_OUT;
    return 1;
}

static int tail_of_two_cats(void) {
    enum {
        Q = OSRS_QUEST_TAILOFTWOCATS,
        UNFERTH = 6202, HILD = 4112, BOB = 4113, GERTRUDE = 3500, RELDO = 6203, SPHINX = 4209, APOTHECARY = 5036,
        LOC_BED = 9438, LOC_FIREPLACE = 9442, LOC_TABLE = 9435, LOC_PATCH = 9399,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);

    /* Ensure Gertrude's Cat is done so gertrude_post is shown; test prereq gate before setting ILH done. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_GERTRUDESCAT].progress, OSRS_QUEST_DEFS[OSRS_QUEST_GERTRUDESCAT].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_ICTHLARINSLITTLEHELPER].progress, 0);
    give("kittenobject", 1);
    give("ics_little_amulet_of_catspeak", 1);
    TRY(equip("ics_little_amulet_of_catspeak", 1));
    TRY(talk(UNFERTH, "tc blocked without ILH"));
    CHECK("tc blocked without Icthlarin's Little Helper", var_is(Q, 0));

    /* Mark Icthlarin's Little Helper done -> start with Unferth. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_ICTHLARINSLITTLEHELPER].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_ICTHLARINSLITTLEHELPER].endstate);
    Snapshot s = snap(Q);
    TRY(talk(UNFERTH, "tc start with Unferth"));
    TRY(choose("I'll help you."));
    CHECK("tc started (stage 5)", var_is(Q, 5));

    /* Hild enchants Catspeak amulet for 5 death runes -> Open locate. */
    give("deathrune", 5);
    TRY(talk(HILD, "tc Hild enchant Catspeak amulet"));
    TRY(choose("Enchant my Catspeak amulet."));
    CHECK("tc got Catspeak amulet(e) (stage 10)",
          var_is(Q, 10) && slot_of(obj("twocats_amuletofcatspeak")) >= 0 && !w_inv_count(W, A, obj("deathrune")));
    TRY(held_op("twocats_amuletofcatspeak", 3, "tc Open Catspeak amulet(e) locate"));
    TRY(equip("twocats_amuletofcatspeak", 1));

    /* Bob -> Gertrude -> Reldo -> Bob -> Sphinx -> Burthorpe chores. */
    TRY(talk(BOB, "tc first talk to Bob"));
    CHECK("tc Bob talked (stage 15)", var_is(Q, 15));
    TRY(talk(GERTRUDE, "tc Gertrude ask about Bob"));
    TRY(choose("Ask about Bob's parents."));
    CHECK("tc Gertrude talked (stage 20)", var_is(Q, 20));
    TRY(talk(RELDO, "tc Reldo ask about Robert the Strong"));
    TRY(choose("Ask about Robert the Strong."));
    CHECK("tc Reldo talked (stage 25)", var_is(Q, 25));
    TRY(talk(BOB, "tc second talk to Bob"));
    CHECK("tc Bob sent to Sphinx (stage 30)", var_is(Q, 30));
    TRY(talk(SPHINX, "tc Sphinx hypnotize Bob"));
    TRY(choose("Ask the Sphinx for help for Bob."));
    TRY(choose("Show me the full vision."));
    TRY(choose("Yes, teleport me to Burthorpe."));
    CHECK("tc Sphinx done & teleported to Burthorpe (stage 35)",
          var_is(Q, 35) && slot_of(obj("twocats_chores")) >= 0 && ag()->p.x == 2921 && ag()->p.y == 3558);

    /* Perform all 5 chores: bed, fireplace, table, shear Unferth, rake+plant+grow potatoes. */
    give("logs", 1);
    give("tinderbox", 1);
    give("bucket_milk", 1);
    give("chocolate_cake", 1);
    give("shears", 1);
    give("rake", 1);
    give("dibber", 1);
    give("potato_seed", 4);
    TRY(op_loc(LOC_BED, 1, 1, "tc make bed"));
    TRY(use_on_loc("logs", LOC_FIREPLACE, 0, 1, "tc logs in fireplace"));
    TRY(use_on_loc("tinderbox", LOC_FIREPLACE, 0, 1, "tc light fireplace"));
    TRY(use_on_loc("bucket_milk", LOC_TABLE, 0, 1, "tc milk on table"));
    TRY(use_on_loc("chocolate_cake", LOC_TABLE, 0, 1, "tc cake on table"));
    TRY(click_npc(UNFERTH, 0, slot_of(obj("shears")), "tc shear Unferth hair"));
    TRY(use_on_loc("rake", LOC_PATCH, osrs_world_pack_tile(2919, 3563, 0), 1, "tc rake Unferth patch"));
    TRY(use_on_loc("potato_seed", LOC_PATCH, osrs_world_pack_tile(2919, 3563, 0), 1, "tc plant 4 potato seeds"));
    for (int t = 0; t < 105; t++) step();
    TRY(talk(UNFERTH, "tc Unferth chores complete -> sick"));
    CHECK("tc Unferth all chores done (stage 40)", var_is(Q, 40));

    /* Apothecary -> Doctor's hat -> wear desert shirt/robe + hat + empty hands + vial of water -> cure Unferth. */
    TRY(talk(APOTHECARY, "tc Apothecary diagnosis"));
    TRY(choose("Talk about A Tail of Two Cats."));
    TRY(choose("Doctor's hat"));
    CHECK("tc got Doctor's hat (stage 45)", var_is(Q, 45) && slot_of(obj("twocats_doctors_hat")) >= 0);

    give("desert_shirt", 1);
    give("desert_robe", 1);
    give("vial_water", 1);
    TRY(equip("twocats_doctors_hat", 1));
    TRY(equip("desert_shirt", 1));
    TRY(equip("desert_robe", 1));
    TRY(talk(UNFERTH, "tc cure Unferth"));
    CHECK("tc Unferth cured (stage 50)", var_is(Q, 50) && slot_of(obj("vial_water")) < 0);

    /* Bob holiday cutscene -> Unferth complete -> Open Present -> 2 Antique lamps + Mouse toy -> rub lamp! */
    TRY(talk(BOB, "tc Bob holiday cutscene"));
    CHECK("tc Bob holiday done (stage 60)", var_is(Q, 60) && ag()->p.x == 2921 && ag()->p.y == 3558);
    TRY(talk(UNFERTH, "tc complete with Unferth"));
    check_done("a tail of two cats", Q, &s);
    CHECK("tc Present rewarded", slot_of(obj("twocats_present")) >= 0);

    osrs_obj_inv_clear(&ag()->inv);
    give("twocats_present", 1);
    TRY(held_op("twocats_present", 1, "tc Open Present"));
    CHECK("tc Present yielded 2 Antique lamps + Mouse toy",
          w_inv_count(W, A, obj("twocats_rewardlamp")) == 2 && slot_of(obj("twocats_mouse_toy")) >= 0);
    uint32_t def_xp = ag()->p.xp_tenths[OSRS_SKILL_DEFENCE];
    TRY(held_op("twocats_rewardlamp", 1, "tc rub Antique lamp"));
    TRY(choose("Combat"));
    TRY(choose("Defence"));
    CHECK("tc Antique lamp granted 2,500 Defence XP",
          w_inv_count(W, A, obj("twocats_rewardlamp")) == 1 && ag()->p.xp_tenths[OSRS_SKILL_DEFENCE] == def_xp + 25000u);
    return 1;
}

static int mountain_daughter(void) {
    enum {
        Q = OSRS_QUEST_MOUNTAINDAUGHTER,
        HAMAL = 1373, RAGNAR = 1374, SVIDI = 1375, JOKUL = 1376, KENDAL = 2019, BRUNDT = 3926,
        ROCKSLIDE = 5847, BOULDER = 5842, TREE = 5848, POLEROCKS = 5849, FLAT1 = 5850, FLAT2 = 5851,
        POOL = 5897, BUSH = 5856, CAVE_IN = 5857, CAVE_OUT = 5858, MOUND = 5861, MUD_LOC = 5883,
        ROCK_TENT = 5891, ANCIENT_ROCK = 5895, PASS_TREE = 5904, STUMP = 5905, HAMAL_DOOR = 5887,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_CONSTRUCTION; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    uint32_t qp0 = osrs_quest_points(ag()->quest);
    uint32_t pray0 = ag()->p.xp_tenths[OSRS_SKILL_PRAYER], att0 = ag()->p.xp_tenths[OSRS_SKILL_ATTACK];
    give("rope", 1);
    give("spade", 1);
    give("woodplank", 1);
    give("leather_gloves", 1);
    give("mdaughter_stick", 1);
    give("bronze_pickaxe", 1);
    give("bronze_axe", 1);
    give("mdaughter_rock", 5);

    world_agent_place(W, A, 2760, 3657, 0);
    TRY(op_loc(ROCKSLIDE, 1, 0, "md climb rockslide"));
    CHECK("md north of rockslide", ag()->p.y == 3660);
    world_agent_place(W, A, 2764, 3666, 0);
    TRY(use_on_loc("rope", BOULDER, 0, 0, "md rope boulder"));
    CHECK("md east of boulder", ag()->p.x == 2766);

    TRY(talk(HAMAL, "md talk Hamal start"));
    TRY(choose("Why is everyone so hostile?"));
    TRY(choose("So what are you doing up here?"));
    TRY(choose("I will search for her!"));
    CHECK("md started progress 10", var_is(Q, 10));

    TRY(click_loc_at(MUD_LOC, osrs_world_pack_tile(2806, 3662, 0), 1, -1, 1, "md dig mud"));
    CHECK("md got mud", slot_of(obj("mdaughter_mud")) >= 0);
    TRY(use_on_loc("mdaughter_mud", TREE, 0, 1, "md use mud on tall tree"));
    TRY(op_loc(TREE, 3, 1, "md climb tall tree"));
    CHECK("md climbed onto north ridge", ag()->p.y == 3685);
    world_agent_place(W, A, 2773, 3686, 0);
    TRY(use_on_loc("mdaughter_stick", POLEROCKS, 0, 0, "md pole vault"));
    CHECK("md across polerocks", ag()->p.y == 3691);
    TRY(use_on_loc("woodplank", FLAT1, 0, 0, "md plank to island"));
    CHECK("md on island", ag()->p.x == 2778);
    TRY(click_loc_at(POOL, osrs_world_pack_tile(2782, 3691, 0), 1, -1, 0, "md listen shining pool"));
    TRY(choose("Hello! Who are you?"));
    TRY(choose("So what exactly do you want from me?"));
    TRY(choose("That sounds like something I can do."));
    CHECK("md spoke to Asleif progress 20", var_is(Q, 20));
    world_agent_place(W, A, 2778, 3691, 0);
    TRY(use_on_loc("woodplank", FLAT2, 0, 0, "md plank back to shore"));
    CHECK("md back on shore", ag()->p.x == 2774);

    TRY(talk(HAMAL, "md Hamal Rellekka"));
    TRY(choose("About the people of Rellekka..."));
    TRY(talk(JOKUL, "md Jokul"));
    TRY(talk(SVIDI, "md Svidi"));
    TRY(choose("Can't I persuade you to go in there somehow?"));
    TRY(talk(BRUNDT, "md Brundt ask"));
    TRY(choose("Ask about the mountain camp."));
    TRY(choose("Did it contain vast magical powers?"));
    world_agent_place(W, A, 2799, 3666, 0);
    TRY(op_loc(ROCK_TENT, 1, 0, "md enter rock tent"));
    TRY(use_on_loc("bronze_pickaxe", ANCIENT_ROCK, 0, 1, "md split ancient rock"));
    CHECK("md got half rock", slot_of(obj("mdaughter_half_rock")) >= 0);
    TRY(talk(BRUNDT, "md Brundt give half rock"));
    TRY(choose("Ask about the mountain camp."));
    CHECK("md got safety guarantee", slot_of(obj("mdaughter_safety_guarantee")) >= 0);
    TRY(talk(SVIDI, "md give guarantee to Svidi"));
    TRY(talk(HAMAL, "md Hamal peace done"));
    TRY(choose("About the people of Rellekka..."));

    TRY(equip("leather_gloves", 1));
    TRY(op_loc(BUSH, 3, 1, "md pick white pearl"));
    CHECK("md got white pearl", slot_of(obj("mdaughter_white_pearl_fruit")) >= 0);
    TRY(held_op("mdaughter_white_pearl_fruit", 3, "md eat white pearl"));
    CHECK("md got white pearl seed", slot_of(obj("mdaughter_white_pearl_seed")) >= 0);
    TRY(talk(HAMAL, "md Hamal give white pearl seed"));
    TRY(choose("About your food supplies..."));

    world_agent_place(W, A, 2781, 3691, 0);
    TRY(click_loc_at(POOL, osrs_world_pack_tile(2782, 3691, 0), 1, -1, 0, "md pool reveal Kendal"));
    CHECK("md Kendal revealed progress 30", var_is(Q, 30));

    uint32_t t1 = osrs_world_pack_tile(2802, 3703, 0), t2 = osrs_world_pack_tile(2807, 3703, 0);
    world_agent_place(W, A, 2801, 3703, 0);
    TRY(click_loc_at(PASS_TREE, t1, 1, -1, 0, "md chop tree 1"));
    WorldLoc s1 = {.src = WORLD_NONE32};
    for (uint8_t a = 0; a < 4 && s1.src == WORLD_NONE32; a++) s1 = world_loc_find(W, t1, osrs_world_def_of_cache_id(W->s, STUMP), (uint8_t)(10 << 2 | a));
    CHECK("md tree 1 became stump", s1.src != WORLD_NONE32);
    IN[A] = (WorldInput){.tile = s1.tile, .type = s1.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = s1.shape_angle};
    TRY(act("md step over stump 1"));
    CHECK("md east of tree 1", ag()->p.x == 2803);
    world_agent_place(W, A, 2806, 3703, 0);
    TRY(click_loc_at(PASS_TREE, t2, 1, -1, 0, "md chop tree 2"));
    WorldLoc s2 = {.src = WORLD_NONE32};
    for (uint8_t a = 0; a < 4 && s2.src == WORLD_NONE32; a++) s2 = world_loc_find(W, t2, osrs_world_def_of_cache_id(W->s, STUMP), (uint8_t)(10 << 2 | a));
    CHECK("md tree 2 became stump", s2.src != WORLD_NONE32);
    IN[A] = (WorldInput){.tile = s2.tile, .type = s2.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = s2.shape_angle};
    TRY(act("md step over stump 2"));
    CHECK("md east of tree 2", ag()->p.x == 2808);

    TRY(op_loc(CAVE_IN, 1, 0, "md enter Kendal cave"));
    CHECK("md inside Kendal cave", ag()->p.y > 10000);
    TRY(talk(KENDAL, "md challenge Kendal"));
    TRY(choose("You look like a man in a bearsuit! Give me Asleif's remains!"));
    world_quest_kill(W, A, spawn_of(KENDAL));
    TRY(settle("md Kendal kill"));
    CHECK("md killed Kendal progress 50 + corpse + bearhead",
          var_is(Q, 50) && slot_of(obj("mdaughter_daughter_corpse")) >= 0 && slot_of(obj("mdaughter_bear_helmet")) >= 0);
    TRY(op_loc(CAVE_OUT, 1, 1, "md exit Kendal cave"));
    CHECK("md exited Kendal cave", ag()->p.y < 4000);

    TRY(talk(HAMAL, "md report Kendal to Hamal"));
    TRY(choose("But he's not a god!"));
    TRY(choose("I will."));
    CHECK("md progress 60", var_is(Q, 60));
    TRY(talk(RAGNAR, "md get necklace from Ragnar"));
    CHECK("md got Asleif necklace", slot_of(obj("mdaughter_necklace")) >= 0);

    world_agent_place(W, A, 2782, 3694, 0);
    TRY(held_op("mdaughter_daughter_corpse", 3, "md bury Asleif on island"));
    TRY(use_on_loc("mdaughter_rock", MOUND, 0, 0, "md build cairn"));
    CHECK("md complete, +2 QP, +2000 Prayer XP, +1000 Attack XP",
          var_is(Q, 70) && osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE && osrs_quest_points(ag()->quest) == qp0 + 2 &&
          ag()->p.xp_tenths[OSRS_SKILL_PRAYER] == pray0 + 20000 && ag()->p.xp_tenths[OSRS_SKILL_ATTACK] == att0 + 10000);
    (void)HAMAL_DOOR;
    return 1;
}

static int tower_of_life(void) {
    enum {
        Q = OSRS_QUEST_TOWEROFLIFE,
        EFFIGY = 6154, BONAFIDO = 3587, BLACKEYE = 3596, NOFINGERS = 3597, THEGUNS = 3599,
        HOM_TOP = 6155, HOM_BASE = 3588,
        PLANT = 21924, DOOR = 21814, STAIR_UP = 21871, STAIR_DN = 21872, LAD_UP = 17974, LAD_DN = 17975,
        TRAPDOOR = 21944, PRES = 21873, PIPE = 21943, CAGE = 21941,
        CR_WHEEL = 21908, CR_SHEET = 21909, CR_BALL = 21910, CR_PIPE = 21911, CR_RING = 21912,
        CR_RIVETS = 21913, CR_BAR = 21914, CR_GLUE = 21915,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_CONSTRUCTION; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    uint32_t qp0 = osrs_quest_points(ag()->quest);
    uint32_t con0 = ag()->p.xp_tenths[OSRS_SKILL_CONSTRUCTION], cra0 = ag()->p.xp_tenths[OSRS_SKILL_CRAFTING], thi0 = ag()->p.xp_tenths[OSRS_SKILL_THIEVING];
    give("beer", 1);

    TRY(talk(EFFIGY, "tol talk Effigy start"));
    TRY(choose("Sure, why not."));
    CHECK("tol started progress 2", var_is(Q, 2));

    TRY(talk(BONAFIDO, "tol talk Bonafido"));
    CHECK("tol progress 4", var_is(Q, 4));
    TRY(talk(BLACKEYE, "tol Black-eye quiz"));
    TRY(choose("Three"));
    TRY(choose("Torn curtains"));
    TRY(choose("10 clay pieces"));
    CHECK("tol got hard hat", slot_of(obj("tol_player_construction_hardhat")) >= 0);
    TRY(talk(THEGUNS, "tol give beer to The Guns"));
    CHECK("tol got shirt", slot_of(obj("tol_player_construction_shirt")) >= 0);
    TRY(op_loc(PLANT, 1, 1, "tol search plant for trousers"));
    CHECK("tol got trousers", slot_of(obj("tol_player_construction_trousers")) >= 0);
    TRY(talk(NOFINGERS, "tol talk No fingers"));
    TRY(click_npc(NOFINGERS, 3, -1, "tol pickpocket No fingers"));
    CHECK("tol got boots", slot_of(obj("tol_player_construction_boots")) >= 0);

    TRY(equip("tol_player_construction_hardhat", 1));
    TRY(equip("tol_player_construction_shirt", 1));
    TRY(equip("tol_player_construction_trousers", 1));
    TRY(equip("tol_player_construction_boots", 1));
    TRY(talk(BONAFIDO, "tol Bonafido builder test"));
    TRY(choose("Tea"));
    TRY(choose("Whistle for attention"));
    TRY(choose("Your legs are getting a bit cold"));
    TRY(choose("Carry on, it'll fix itself"));
    CHECK("tol passed builder test progress 6", var_is(Q, 6));

    world_agent_place(W, A, 2649, 3225, 0);
    TRY(op_loc(DOOR, 1, 0, "tol enter tower"));
    CHECK("tol inside tower", ag()->p.y == 3224);

    for (int i = 0; i < 4; i++) TRY(op_loc(CR_WHEEL, 1, 1, "tol wheel"));
    for (int i = 0; i < 3; i++) TRY(op_loc(CR_SHEET, 1, 1, "tol sheet"));
    for (int i = 0; i < 4; i++) TRY(op_loc(CR_BALL, 1, 1, "tol ball"));
    TRY(click_loc_at(STAIR_UP, osrs_world_pack_tile(2644, 3219, 0), 1, -1, 1, "tol stair 0->1"));
    CHECK("tol plane 1", ag()->plane == 1);
    TRY(op_loc(PRES, 1, 1, "tol fix pressure machine"));
    TRY(choose("Plug all four leaks and balance the pressure valves"));

    TRY(click_loc_at(STAIR_DN, osrs_world_pack_tile(2644, 3219, 1), 1, -1, 1, "tol stair 1->0"));
    for (int i = 0; i < 4; i++) TRY(op_loc(CR_PIPE, 1, 1, "tol pipe"));
    for (int i = 0; i < 5; i++) TRY(op_loc(CR_RING, 1, 1, "tol ring"));
    for (int i = 0; i < 6; i++) TRY(op_loc(CR_RIVETS, 1, 1, "tol rivets"));
    TRY(click_loc_at(STAIR_UP, osrs_world_pack_tile(2644, 3219, 0), 1, -1, 1, "tol stair 0->1"));
    TRY(click_loc_at(STAIR_UP, osrs_world_pack_tile(2652, 3219, 1), 1, -1, 1, "tol stair 1->2"));
    CHECK("tol plane 2", ag()->plane == 2);
    TRY(op_loc(PIPE, 1, 1, "tol fix pipe machine"));
    TRY(choose("Fit and rivet all four pipe sections into place"));

    TRY(click_loc_at(STAIR_DN, osrs_world_pack_tile(2652, 3219, 2), 1, -1, 1, "tol stair 2->1"));
    TRY(click_loc_at(STAIR_DN, osrs_world_pack_tile(2644, 3219, 1), 1, -1, 1, "tol stair 1->0"));
    for (int i = 0; i < 5; i++) TRY(op_loc(CR_BAR, 1, 1, "tol bar"));
    for (int i = 0; i < 4; i++) TRY(op_loc(CR_GLUE, 1, 1, "tol glue"));
    TRY(click_loc_at(STAIR_UP, osrs_world_pack_tile(2644, 3219, 0), 1, -1, 1, "tol stair 0->1"));
    TRY(click_loc_at(STAIR_UP, osrs_world_pack_tile(2652, 3219, 1), 1, -1, 1, "tol stair 1->2"));
    TRY(click_loc_at(LAD_UP, osrs_world_pack_tile(2647, 3221, 2), 1, -1, 1, "tol ladder 2->3"));
    CHECK("tol plane 3", ag()->plane == 3);
    TRY(op_loc(CAGE, 1, 1, "tol fix cage"));
    TRY(choose("Weld all four sides of the cage frame"));
    CHECK("tol all machines fixed progress 8", var_is(Q, 8));

    TRY(talk(EFFIGY, "tol tell Effigy machines fixed"));
    CHECK("tol progress 11", var_is(Q, 11));
    TRY(click_loc_at(LAD_UP, osrs_world_pack_tile(2647, 3221, 2), 1, -1, 1, "tol enter top floor cutscene"));
    CHECK("tol Homunculus created progress 12", var_is(Q, 12));
    TRY(talk(EFFIGY, "tol tell Effigy Homunculus broke out"));
    CHECK("tol progress 14", var_is(Q, 14));
    TRY(talk(HOM_TOP, "tol guide Homunculus"));
    TRY(choose("Guide the Homunculus toward Logic"));
    CHECK("tol convinced Homunculus progress 16", var_is(Q, 16));
    TRY(talk(EFFIGY, "tol talk Effigy basement"));
    TRY(op_loc(TRAPDOOR, 1, 1, "tol climb down trapdoor"));
    CHECK("tol in basement", ag()->p.y > 4300);
    TRY(talk(HOM_BASE, "tol talk Homunculus in basement"));
    CHECK("tol complete, +2 QP, +1000 Con / +500 Craft / +500 Thieve XP",
          var_is(Q, 18) && osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE && osrs_quest_points(ag()->quest) == qp0 + 2 &&
          ag()->p.xp_tenths[OSRS_SKILL_CONSTRUCTION] == con0 + 10000 && ag()->p.xp_tenths[OSRS_SKILL_CRAFTING] == cra0 + 5000 &&
          ag()->p.xp_tenths[OSRS_SKILL_THIEVING] == thi0 + 5000);
    TRY(click_loc_at(LAD_UP, osrs_world_pack_tile(3038, 4375, 0), 1, -1, 1, "tol climb out of basement"));
    CHECK("tol exited basement", ag()->p.y < 3300);
    (void)LAD_DN;
    return 1;
}

static int eagles_peak(void) {
    enum {
        Q = OSRS_QUEST_EAGLESPEAK,
        CHARLIE = 1495, NICK_NEST = 2023, NICK_CAMP = 2024, GUARD = 1490, ASYFF = 2887, KEBBIT = 1494,
        BOOKS = 19787, ROCKS = 19849, OUTCROP = 19790, CAVE_EXIT = 19891, FEATHERS = 19922,
        P3_IN = 19909, P3_OUT = 19906, W1 = 19976, W2 = 19977, W3 = 19978, W4 = 19979, PED3 = 19984,
        P2_IN = 19903, P2_OUT = 19900, PED2 = 19473, TR1 = 19458, TR2 = 19461, OPENING = 19456,
        P1_IN = 19897, P1_OUT = 19894, SEED_DISP = 19919, L1 = 19946, L3 = 19948, L4 = 19949,
        F4A = 19944, F4 = 19939, F3A = 19943, F3 = 19938, F2B = 19942, PED1 = 19950,
        EAGLE_GATE = 19843,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_CONSTRUCTION; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    uint32_t qp0 = osrs_quest_points(ag()->quest), hunt0 = ag()->p.xp_tenths[OSRS_SKILL_HUNTER];
    CHECK("ep box traps locked before quest", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_BOX_TRAPS));
    give("coins", 50);
    give("yellowdye", 1);
    give("swamp_tar", 1);

    TRY(talk(CHARLIE, "ep talk Charlie start"));
    TRY(choose("Ah, you sound like someone who needs a quest doing!"));
    TRY(choose("Sure. Any idea where I should start looking?"));
    CHECK("ep started progress 5", var_is(Q, 5));

    TRY(op_loc(BOOKS, 1, 1, "ep inspect books"));
    CHECK("ep got bird book progress 10", var_is(Q, 10) && slot_of(obj("hunting_book_of_birds")) >= 0);
    TRY(held_op("hunting_book_of_birds", 1, "ep read bird book"));
    CHECK("ep got metal feather", slot_of(obj("eaglepeak_metal_feather")) >= 0);
    world_agent_place(W, A, 2322, 3502, 0);
    TRY(click_loc_at(ROCKS, osrs_world_pack_tile(2322, 3501, 0), 1, -1, 0, "ep climb rocks"));
    CHECK("ep climbed rocks", ag()->p.y == 3497);
    TRY(use_on_loc("eaglepeak_metal_feather", OUTCROP, 0, 1, "ep open cave with metal feather"));
    CHECK("ep cave opened progress 15", var_is(Q, 15));
    TRY(op_loc(OUTCROP, 1, 1, "ep enter dungeon"));
    CHECK("ep inside dungeon", ag()->plane == 3 && ag()->p.y > 4900);

    world_agent_place(W, A, 2005, 4967, 3);
    step();
    IN[A] = (WorldInput){.handle = spawn_of(NICK_NEST), .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("ep shout to Nickolaus"));
    TRY(choose("The Ardougne zookeeper sent me to find you."));
    TRY(choose("Well if you gave me a ferret I could take it back for you."));
    TRY(choose("Could I help at all?"));
    CHECK("ep spoke to Nickolaus progress 20", var_is(Q, 20));
    for (int i = 0; i < 10; i++) TRY(op_loc(FEATHERS, 1, 1, "ep take eagle feather"));

    TRY(talk(ASYFF, "ep Asyff craft disguises"));
    TRY(choose("I've got the feathers and materials you requested."));
    TRY(choose("Okay, here are the materials. Eagle me up."));
    CHECK("ep got 2 eagle capes and 2 fake beaks",
          w_inv_count(W, A, obj("hunting_eagle_cape")) == 2 && w_inv_count(W, A, obj("hunting_fake_beak")) == 2);

    /* Puzzle 3: Bronze feather */
    TRY(op_loc(P3_IN, 1, 1, "ep enter puzzle 3"));
    TRY(op_loc(W1, 1, 1, "ep winch 1"));
    TRY(op_loc(W2, 1, 1, "ep winch 2"));
    TRY(op_loc(W3, 1, 1, "ep winch 3"));
    TRY(op_loc(W4, 1, 1, "ep winch 4"));
    WorldLoc p3 = world_loc_find(W, osrs_world_pack_tile(1974, 4914, 2), osrs_world_def_of_cache_id(W->s, PED3), 10 << 2);
    CHECK("ep puzzle 3 pedestal placed", p3.src != WORLD_NONE32);
    world_agent_place(W, A, 1974, 4913, 2);
    step();
    IN[A] = (WorldInput){.tile = p3.tile, .type = p3.def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = p3.shape_angle};
    TRY(act("ep take bronze feather"));
    CHECK("ep got bronze feather", slot_of(obj("eaglepeak_crystal_feather3")) >= 0);
    TRY(op_loc(P3_OUT, 1, 1, "ep exit puzzle 3"));

    /* Puzzle 2: Silver feather */
    TRY(op_loc(P2_IN, 1, 1, "ep enter puzzle 2"));
    TRY(op_loc(PED2, 1, 1, "ep inspect p2 pedestal"));
    TRY(op_loc(TR1, 1, 1, "ep inspect trail rock 1"));
    TRY(op_loc(TR2, 1, 1, "ep inspect trail rock 2"));
    TRY(op_loc(OPENING, 1, 1, "ep inspect kebbit opening"));
    uint32_t kb = world_quest_owned(W, A, KEBBIT);
    CHECK("ep kebbit spawned", kb != WORLD_NONE32);
    IN[A] = (WorldInput){.handle = kb, .click = WORLD_CLICK_NPC, .op = 3};
    TRY(act("ep threaten kebbit"));
    TRY(choose("Taunt the kebbit."));
    CHECK("ep got silver feather", slot_of(obj("eaglepeak_crystal_feather2")) >= 0);
    TRY(op_loc(P2_OUT, 1, 1, "ep exit puzzle 2"));

    /* Puzzle 1: Golden feather */
    TRY(op_loc(P1_IN, 1, 1, "ep enter puzzle 1"));
    for (int i = 0; i < 5; i++) TRY(op_loc(SEED_DISP, 1, 1, "ep take bird seed"));
    TRY(op_loc(L4, 1, 1, "ep pull lever 4"));
    TRY(use_on_loc("eaglepeak_bird_seed", F4A, 0, 1, "ep feed 4a"));
    TRY(use_on_loc("eaglepeak_bird_seed", F4, 0, 1, "ep feed 4"));
    TRY(op_loc(L3, 1, 1, "ep pull lever 3"));
    TRY(use_on_loc("eaglepeak_bird_seed", F3A, 0, 1, "ep feed 3a"));
    TRY(use_on_loc("eaglepeak_bird_seed", F3, 0, 1, "ep feed 3"));
    TRY(op_loc(L1, 1, 1, "ep pull lever 1"));
    TRY(use_on_loc("eaglepeak_bird_seed", F2B, 0, 1, "ep feed 2b"));
    TRY(op_loc(PED1, 1, 1, "ep take golden feather"));
    CHECK("ep got golden feather", slot_of(obj("eaglepeak_crystal_feather1")) >= 0);
    TRY(op_loc(P1_OUT, 1, 1, "ep exit puzzle 1"));

    /* Eagle door, disguise, rescue Nickolaus, deliver ferret */
    TRY(equip("hunting_eagle_cape", 1));
    TRY(equip("hunting_fake_beak", 1));
    world_agent_place(W, A, 2002, 4947, 3);
    TRY(use_on_loc("eaglepeak_crystal_feather1", EAGLE_GATE, 0, 0, "ep place gold feather"));
    TRY(use_on_loc("eaglepeak_crystal_feather2", EAGLE_GATE, 0, 0, "ep place silver feather"));
    TRY(use_on_loc("eaglepeak_crystal_feather3", EAGLE_GATE, 0, 0, "ep place bronze feather"));
    TRY(op_loc(EAGLE_GATE, 1, 0, "ep open eagle gate in disguise"));
    CHECK("ep inside nest past eagle guard", ag()->p.x == 2007 && ag()->p.y == 4956);

    TRY(talk(NICK_NEST, "ep give spare disguise to Nickolaus"));
    CHECK("ep freed Nickolaus progress 25", var_is(Q, 25));
    world_agent_place(W, A, 2006, 4956, 3);
    step();
    IN[A] = (WorldInput){.handle = spawn_of(GUARD), .click = WORLD_CLICK_NPC, .op = 1};
    TRY(act("ep walk south past eagle guard"));
    CHECK("ep south of eagle guard", ag()->p.y == 4953);
    TRY(op_loc(CAVE_EXIT, 1, 1, "ep exit dungeon"));
    CHECK("ep back outside Eagles Peak", ag()->plane == 0 && ag()->p.x == 2328);

    TRY(talk(NICK_CAMP, "ep talk Nickolaus at campsite"));
    TRY(choose("Well I was originally sent to find you because of a ferret."));
    TRY(choose("That sounds good to me."));
    CHECK("ep got ferret progress 35", var_is(Q, 35) && slot_of(obj("hunting_ferret")) >= 0);

    TRY(talk(CHARLIE, "ep deliver ferret to Charlie"));
    CHECK("ep complete, +2 QP, +2500 Hunter XP, box traps unlocked",
          var_is(Q, 40) && osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE && osrs_quest_points(ag()->quest) == qp0 + 2 &&
          ag()->p.xp_tenths[OSRS_SKILL_HUNTER] == hunt0 + 25000 && world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_BOX_TRAPS));
    return 1;
}

static int spirits_of_the_elid(void) {
    enum {
        Q = OSRS_QUEST_SPIRITSOFTHEELID,
        AWUSAH = 4756, GHASLOR = 4745, SHIRATTI = 4760, SPIRIT = 4739, GENIE = 4738, TARGET = 4765,
        WHITE_G = 4743, GREY_G = 4744, BLACK_G = 4742,
        CUP_CLOSED = 10384, CUP_OPEN = 10385, ROOT = 6382, CAVE_EXIT = 10417,
        ROBE_DOOR = 10427, LAKE_DOOR = 10423, W_DOOR = 10420, G_DOOR = 10421, B_DOOR = 10419,
        CH_THIEVE = 10399, CH_MINE = 10396, CREVICE = 10416, ROPE_UP = 10434, GENIE_DOOR = 10431, STATUETTE = 10389,
    };
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_CONSTRUCTION; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    uint32_t qp0 = osrs_quest_points(ag()->quest);
    uint32_t pray0 = ag()->p.xp_tenths[OSRS_SKILL_PRAYER], thi0 = ag()->p.xp_tenths[OSRS_SKILL_THIEVING], mag0 = ag()->p.xp_tenths[OSRS_SKILL_MAGIC];
    give("needle", 1);
    give("thread", 2);
    give("rope", 1);
    give("knife", 1);
    give("bronze_pickaxe", 1);
    give("lit_candle", 1);
    give("elid_key", 1);
    give("elid_shoes", 1);

    TRY(talk(AWUSAH, "elid talk Awusah start"));
    TRY(choose("What happened to the fountain?"));
    TRY(choose("I'll help you find out what caused the curse."));
    CHECK("elid started progress 10", var_is(Q, 10));

    TRY(talk(GHASLOR, "elid talk Ghaslor"));
    TRY(choose("I am trying to find out the cause of this town's curse."));
    TRY(choose("River spirits, what are they?"));
    CHECK("elid got ballad progress 20", var_is(Q, 20) && slot_of(obj("elid_ballad")) >= 0);
    TRY(talk(SHIRATTI, "elid talk Shiratti"));

    uint32_t cupt = osrs_world_pack_tile(3420, 2930, 0);
    TRY(click_loc_at(CUP_CLOSED, cupt, 1, -1, 1, "elid open robe cupboard"));
    WorldLoc cu = {.src = WORLD_NONE32};
    for (uint8_t a = 0; a < 4 && cu.src == WORLD_NONE32; a++) cu = world_loc_find(W, cupt, osrs_world_def_of_cache_id(W->s, CUP_OPEN), (uint8_t)(10 << 2 | a));
    CHECK("elid cupboard opened", cu.src != WORLD_NONE32);
    IN[A] = (WorldInput){.tile = cu.tile, .type = cu.def, .click = WORLD_CLICK_LOC, .op = 2, .shape_angle = cu.shape_angle};
    TRY(act("elid search open cupboard"));
    CHECK("elid got torn robes", slot_of(obj("elid_robetop_torn")) >= 0 && slot_of(obj("elid_robebottoms_torn")) >= 0);
    TRY(use_held("needle", "elid_robetop_torn", "elid sew top"));
    TRY(use_held("needle", "elid_robebottoms_torn", "elid sew bottoms"));
    TRY(equip("elid_robetop", 1));
    TRY(equip("elid_robebottoms", 1));

    TRY(use_on_loc("rope", ROOT, 0, 1, "elid rope on waterfall root"));
    CHECK("elid entered waterfall cave", ag()->p.y > 9500);
    world_agent_place(W, A, 3353, 9544, 0);
    TRY(use_on_loc("elid_key", ROBE_DOOR, 0, 0, "elid unlock robe door"));
    CHECK("elid passed robe door", ag()->p.y == 9545);

    /* White golem + Thieving channel */
    world_agent_place(W, A, 3365, 9543, 0);
    TRY(op_loc(W_DOOR, 1, 0, "elid spawn white golem"));
    uint32_t wg = world_quest_owned(W, A, WHITE_G);
    CHECK("elid white golem spawned", wg != WORLD_NONE32);
    world_quest_kill(W, A, wg);
    TRY(settle("elid white golem kill"));
    TRY(op_loc(W_DOOR, 1, 0, "elid enter white golem room"));
    CHECK("elid inside white room", ag()->p.y == 9541);
    TRY(op_loc(CH_THIEVE, 1, 1, "elid clear thieving channel"));
    world_agent_place(W, A, 3365, 9542, 0);
    TRY(op_loc(W_DOOR, 1, 0, "elid exit white golem room"));

    /* Grey golem + Mining channel */
    world_agent_place(W, A, 3373, 9547, 0);
    TRY(op_loc(G_DOOR, 1, 0, "elid spawn grey golem"));
    uint32_t gg = world_quest_owned(W, A, GREY_G);
    CHECK("elid grey golem spawned", gg != WORLD_NONE32);
    world_quest_kill(W, A, gg);
    TRY(settle("elid grey golem kill"));
    TRY(op_loc(G_DOOR, 1, 0, "elid enter grey golem room"));
    CHECK("elid inside grey room", ag()->p.x == 3375);
    TRY(op_loc(CH_MINE, 1, 1, "elid clear mining channel"));
    world_agent_place(W, A, 3375, 9547, 0);
    TRY(op_loc(G_DOOR, 1, 0, "elid exit grey golem room"));

    /* Black golem + Ranged channel */
    world_agent_place(W, A, 3371, 9556, 0);
    TRY(op_loc(B_DOOR, 1, 0, "elid spawn black golem"));
    uint32_t bg = world_quest_owned(W, A, BLACK_G);
    CHECK("elid black golem spawned", bg != WORLD_NONE32);
    world_quest_kill(W, A, bg);
    TRY(settle("elid black golem kill"));
    TRY(op_loc(B_DOOR, 1, 0, "elid enter black golem room"));
    CHECK("elid inside black room", ag()->p.x == 3373);
    uint32_t tg = spawn_of(TARGET);
    int placed = 0;
    for (int t = 0; t < 200 && !placed; t++) {
        WorldTarget wt = {.handle = tg, .type = TARGET, .kind = WORLD_TARGET_NPC, .op = 2, .ap_range = 10};
        for (int y = 9555; y <= 9558 && !placed; y++)
            for (int x = 3373; x <= 3375 && !placed; x++) {
                if (!world_step_mask(W, (uint32_t)x, (uint32_t)y, 0)) continue;
                WorldAgent probe = *ag();
                probe.p.x = x, probe.p.y = y, probe.plane = 0;
                if (world_target_ap_reach(W, &probe, &wt)) {
                    world_agent_place(W, A, (uint32_t)x, (uint32_t)y, 0);
                    placed = 1;
                }
            }
        if (!placed) step();
    }
    IN[A] = (WorldInput){.handle = tg, .click = WORLD_CLICK_NPC, .op = 2};
    TRY(act("elid shoot ranging target"));
    world_agent_place(W, A, 3373, 9556, 0);
    TRY(op_loc(B_DOOR, 1, 0, "elid exit black golem room"));

    world_agent_place(W, A, 3354, 9558, 0);
    TRY(op_loc(LAKE_DOOR, 1, 0, "elid open lake door"));
    CHECK("elid passed lake door", ag()->p.y == 9559);
    TRY(talk(SPIRIT, "elid talk water spirit"));
    TRY(choose("I come as an emissary from the people of Nardah."));
    TRY(choose("Is there anything they can do to get their fountain working again?"));
    CHECK("elid spoke to spirits progress 30", var_is(Q, 30));
    TRY(op_loc(CAVE_EXIT, 1, 1, "elid leave waterfall cave"));
    CHECK("elid exited waterfall cave", ag()->p.y < 3200);

    TRY(talk(AWUSAH, "elid confront Awusah"));
    CHECK("elid progress 35", var_is(Q, 35));
    TRY(use_held("knife", "elid_shoes", "elid cut shoes into sole"));
    CHECK("elid got sole", slot_of(obj("elid_sole")) >= 0);

    TRY(use_on_loc("rope", CREVICE, 0, 1, "elid climb down crevice"));
    CHECK("elid in genie cave", ag()->p.y > 9200 && ag()->p.y < 9400);
    world_agent_place(W, A, 3371, 9312, 0);
    TRY(op_loc(GENIE_DOOR, 1, 0, "elid open genie door"));
    TRY(talk(GENIE, "elid bargain with Genie"));
    TRY(choose("I'm after a statue that was thrown down here."));
    TRY(choose("Maybe I can make a deal for it?"));
    TRY(choose("Ok I agree to the deal."));
    CHECK("elid got statuette progress 50", var_is(Q, 50) && slot_of(obj("elid_statuette")) >= 0);
    TRY(op_loc(ROPE_UP, 1, 1, "elid climb out of genie cave"));
    CHECK("elid exited genie cave", ag()->p.y < 3000);

    TRY(use_on_loc("elid_statuette", STATUETTE, 0, 1, "elid place statuette on plinth"));
    CHECK("elid complete, +2 QP, +8000 Prayer / +1000 Thieving / +1000 Magic XP",
          var_is(Q, 60) && osrs_quest_status(ag()->quest, Q) == OSRS_QUEST_DONE && osrs_quest_points(ag()->quest) == qp0 + 2 &&
          ag()->p.xp_tenths[OSRS_SKILL_PRAYER] == pray0 + 80000 && ag()->p.xp_tenths[OSRS_SKILL_THIEVING] == thi0 + 10000 &&
          ag()->p.xp_tenths[OSRS_SKILL_MAGIC] == mag0 + 10000);
    return 1;
}

static int talk_from_here(uint16_t npc, int x, int y, int plane, const char* what) {
    uint32_t i = spawn_near_pt(npc, x, y, plane);
    step();
    IN[A] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = 1};
    return act(what);
}

static int monkey_madness_i(void) {
    enum {
        Q = OSRS_QUEST_MONKEYMADNESS1,
        NARNODE = 1423, GLOUGH = 1424, CARANOCK = 1460, DAERO = 2020, WAYDAR = 2021, LUMDO = 2022,
        GARKOR = 7181, ZOOKNOCK = 7193, CHILD = 5268, MINDER = 5235, ZOO_MONKEY = 5279,
        KRUK = 7175, ELDER1 = 5277, ELDER2 = 5278, DEMON = 1443,
        PANEL = 4871, MARIM_GATE = 4787, JAIL_DOOR = 4799, U_DOOR = 4710, DENT_CRATE = 4715,
        HOLE_CRATE = 4714, MOULD_CRATE = 4724, TEMPLE_TRAP = 4879, THRONE = 4771,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_GRANDTREE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_GRANDTREE].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_TREEGNOMEVILLAGE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_TREEGNOMEVILLAGE].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);
    Snapshot s = snap(Q);

    /* Dragon scimitar equip gated before MM1 completion. */
    CHECK("mm1 dragon scimitar locked before quest", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DRAGON_SCIMITAR));

    /* Start with King Narnode -> G.L.O. Caranock -> King Narnode orders -> Daero -> Hangar. */
    TRY(talk(NARNODE, "mm1 start with King Narnode"));
    TRY(choose("Yes."));
    CHECK("mm1 stage 1 with Gnome royal seal", var_is(Q, 1) && slot_of(obj("mm_gnome_royal_seal")) >= 0);
    TRY(talk(CARANOCK, "mm1 talk to G.L.O. Caranock"));
    CHECK("mm1 stage 2 after Caranock", var_is(Q, 2));
    TRY(talk(NARNODE, "mm1 report to King Narnode"));
    CHECK("mm1 stage 3 with Narnode's orders", var_is(Q, 3) && slot_of(obj("mm_narnode_orders")) >= 0);

    /* Daero in Grand Tree -> Hangar -> Reinitialisation Panel -> Daero -> Waydar -> Crash Island -> Lumdo -> Ape Atoll. */
    TRY(talk_near(DAERO, 2484, 3486, 1, "mm1 Daero in Grand Tree bar"));
    TRY(choose("Leave..."));
    TRY(choose("Who is it?"));
    CHECK("mm1 arrived in Hangar", ag()->p.x == 2392 && ag()->p.y == 9890 && ag()->plane == 0);
    TRY(click_loc_at(PANEL, osrs_world_pack_tile(2394, 9883, 0), 1, -1, 1, "mm1 operate Reinitialisation Panel"));
    TRY(choose("Align Left Wing (North-West)"));
    TRY(choose("Calibrate Rudder (Centre)"));
    TRY(choose("Engage Thruster (Full)"));
    TRY(talk_near(DAERO, 2392, 9890, 0, "mm1 talk to Daero after puzzle"));
    TRY(talk_near(WAYDAR, 2392, 9895, 0, "mm1 fly to Crash Island with Waydar"));
    TRY(choose("Yes."));
    CHECK("mm1 arrived on Crash Island", ag()->p.x == 2894 && ag()->p.y == 2726);
    TRY(talk_near(LUMDO, 2891, 2724, 0, "mm1 Lumdo refuses first time"));
    TRY(talk_near(WAYDAR, 2897, 2727, 0, "mm1 Waydar orders Lumdo"));
    TRY(choose("I cannot convince Lumdo to take us to the island."));
    TRY(talk_near(LUMDO, 2891, 2724, 0, "mm1 Lumdo rows to Ape Atoll"));
    CHECK("mm1 arrived on Ape Atoll", ag()->p.x == 2803 && ag()->p.y == 2707);

    /* Marim gate arrest -> jail escape -> Garkor -> Dentures & Mould -> Zooknock -> Temple basement -> M'speak amulet. */
    world_agent_place(W, A, 2720, 2765, 0);
    TRY(click_loc_at(MARIM_GATE, osrs_world_pack_tile(2719, 2766, 0), 1, -1, 1, "mm1 arrested at Marim gate"));
    CHECK("mm1 locked in Ape Atoll jail", ag()->p.x == 2772 && ag()->p.y == 2797);
    TRY(click_loc_at(JAIL_DOOR, osrs_world_pack_tile(2771, 2795, 0), 1, -1, 0, "mm1 pick-lock jail door"));
    CHECK("mm1 escaped jail cell", ag()->p.x == 2771 && ag()->p.y == 2794);
    TRY(talk(GARKOR, "mm1 talk to Garkor"));
    CHECK("mm1 stage 4 after Garkor", var_is(Q, 4));
    world_agent_place(W, A, 2764, 2763, 0);
    TRY(click_loc_at(U_DOOR, osrs_world_pack_tile(2764, 2764, 0), 1, -1, 1, "mm1 open warehouse door"));
    CHECK("mm1 entered U-shaped building", ag()->p.y == 2764);
    TRY(op_loc(DENT_CRATE, 1, 1, "mm1 search denture crate"));
    TRY(choose("Yes."));
    CHECK("mm1 got Monkey dentures", slot_of(obj("mm_monkey_dentures")) >= 0);
    TRY(op_loc(HOLE_CRATE, 1, 1, "mm1 drop into basement"));
    TRY(choose("Yes, I'm sure."));
    CHECK("mm1 in crate basement", ag()->p.x == 2804 && ag()->p.y == 9168);
    TRY(op_loc(MOULD_CRATE, 1, 1, "mm1 search mould crate"));
    TRY(choose("Yes."));
    CHECK("mm1 got M'amulet mould", slot_of(obj("mm_monkey_amulet_mould")) >= 0);

    give("gold_bar", 1);
    give("ball_of_wool", 1);
    TRY(talk(ZOOKNOCK, "mm1 give amulet items to Zooknock"));
    TRY(choose("Give amulet ingredients to Zooknock."));
    CHECK("mm1 got Enchanted bar & mould",
          slot_of(obj("mm_enchanted_gold_bar")) >= 0 && slot_of(obj("mm_monkey_amulet_mould")) >= 0);
    TRY(op_loc(TEMPLE_TRAP, 1, 1, "mm1 enter Temple of Marimbo basement"));
    CHECK("mm1 in Temple basement", ag()->p.x == 2808 && ag()->p.y == 9200);
    TRY(use_held("mm_monkey_amulet_mould", "mm_enchanted_gold_bar", "mm1 forge M'speak amulet"));
    TRY(use_held("ball_of_wool", "mm_amulet_of_monkey_speak_without_string", "mm1 string M'speak amulet"));
    CHECK("mm1 crafted M'speak amulet", slot_of(obj("mm_amulet_of_monkey_speak")) >= 0);

    /* Monkey Child (5 bananas -> talisman) -> Zooknock (bones + talisman -> Karamjan greegree). */
    TRY(equip("mm_amulet_of_monkey_speak", 1));
    give("banana", 5);
    TRY(talk(CHILD, "mm1 talk to Monkey Child with 5 bananas"));
    TRY(choose("Well I'll be a monkey's uncle!"));
    TRY(choose("How many bananas did Aunty want?"));
    TRY(talk(CHILD, "mm1 get Monkey talisman from Child"));
    CHECK("mm1 got Monkey talisman", slot_of(obj("mm_monkey_talisman")) >= 0);
    give("mm_normal_monkey_bones", 1);
    TRY(talk(ZOOKNOCK, "mm1 Zooknock crafts Karamjan monkey greegree"));
    CHECK("mm1 stage 5 with Karamjan monkey greegree",
          var_is(Q, 5) && slot_of(obj("mm_monkey_greegree_for_normal_monkey")) >= 0);

    /* Ardougne Zoo monkey rescue -> Garkor -> Kruk -> Elder Guard -> Awowogei -> Garkor (10th squad sigil). */
    TRY(equip("mm_monkey_greegree_for_normal_monkey", 1));
    world_agent_place(W, A, 2595, 3277, 0);
    TRY(talk_from_here(MINDER, 2595, 3277, 0, "mm1 Monkey Minder puts monkey in cage"));
    CHECK("mm1 inside Ardougne Zoo cage", ag()->p.x == 2602 && ag()->p.y == 3278);
    TRY(talk_from_here(ZOO_MONKEY, 2602, 3279, 0, "mm1 convince zoo monkey to hop in backpack"));
    CHECK("mm1 got Monkey in backpack", slot_of(obj("mm_monkey_in_backpack")) >= 0);
    TRY(equip("mm_monkey_greegree_for_normal_monkey", 0));
    world_agent_place(W, A, 2602, 3275, 0);
    TRY(talk_from_here(MINDER, 2602, 3274, 0, "mm1 Monkey Minder lets human out of cage"));
    CHECK("mm1 outside Ardougne Zoo cage", ag()->p.x == 2595 && ag()->p.y == 3277);

    TRY(equip("mm_monkey_greegree_for_normal_monkey", 1));
    TRY(talk(GARKOR, "mm1 Garkor sends to Awowogei"));
    CHECK("mm1 stage 6", var_is(Q, 6));
    world_agent_place(W, A, 2714, 2766, 0);
    TRY(op_loc(4775, 1, 0, "mm1 climb west watchtower ladder"));
    CHECK("mm1 on skybridge west", ag()->p.x == 2714 && ag()->p.y == 2766 && ag()->plane == 2);
    TRY(op_loc(4776, 1, 0, "mm1 climb down east watchtower ladder"));
    CHECK("mm1 on Kruk hill", ag()->p.x == 2728 && ag()->p.y == 2766 && ag()->plane == 0);
    TRY(talk_from_here(KRUK, 2726, 2765, 0, "mm1 Kruk grants audience"));
    TRY(op_loc(4774, 1, 0, "mm1 climb back up east watchtower ladder"));
    CHECK("mm1 on skybridge east", ag()->p.x == 2728 && ag()->p.y == 2766 && ag()->plane == 2);
    TRY(op_loc(4777, 1, 0, "mm1 climb back down west watchtower ladder"));
    CHECK("mm1 back at west watchtower ground", ag()->p.x == 2714 && ag()->p.y == 2766 && ag()->plane == 0);
    world_agent_place(W, A, 2801, 2756, 0);
    TRY(talk_from_here(ELDER2, 2801, 2757, 0, "mm1 Elder Guard allows into throne room"));
    TRY(choose("I must speak with Awowogei on a subject of great import."));
    CHECK("mm1 inside throne room", ag()->p.x == 2802 && ag()->p.y == 2761);
    TRY(op_loc(THRONE, 1, 1, "mm1 present monkey to Awowogei"));
    CHECK("mm1 Awowogei took monkey", slot_of(obj("mm_monkey_in_backpack")) < 0);
    {
        uint32_t e1 = spawn_near_pt(ELDER1, 2798, 2760, 0);
        for (int t = 0; t < 120 && (W->npcs[e1].x < 2795 || W->npcs[e1].y < 2758); t++) step();
        world_agent_place(W, A, W->npcs[e1].x + 2, W->npcs[e1].y, 0);
    }
    TRY(talk_from_here(ELDER1, 2798, 2760, 0, "mm1 Elder Guard lets out of throne room"));
    TRY(choose("I would like to leave now."));
    TRY(talk(GARKOR, "mm1 Garkor gives 10th squad sigil"));
    CHECK("mm1 stage 7 with 10th squad sigil", var_is(Q, 7) && slot_of(obj("mm_sigil")) >= 0);

    /* Wear 10th squad sigil -> Jungle Demon arena -> kill Jungle Demon -> King Narnode completion -> Daero training. */
    TRY(held_op("mm_sigil", 2, "mm1 wear 10th squad sigil to fight Jungle Demon"));
    CHECK("mm1 in Jungle Demon arena with owned Jungle Demon",
          ag()->p.x == 2715 && ag()->p.y == 9170 && ag()->plane == 1 && owned_of(DEMON) != WORLD_NONE32);
    TRY(kill_owned(DEMON, "mm1 kill Jungle Demon"));
    TRY(settle("mm1 finish demon dialogue"));
    CHECK("mm1 Jungle Demon defeated (stage 8, back at Grand Tree)",
          var_is(Q, 8) && ag()->p.x == 2465 && ag()->p.y == 3496 && ag()->plane == 0);
    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk(NARNODE, "mm1 complete Monkey Madness I with King Narnode"));
    check_done("monkey madness i", Q, &s);
    CHECK("mm1 rewards & unlocks: 10k coins, 3 diamonds, dragon scimitar unlocked",
          w_inv_count(W, A, obj("coins")) == 10000 && w_inv_count(W, A, obj("diamond")) == 3 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DRAGON_SCIMITAR));

    /* Post-quest: Daero 10th Squad combat XP training choice (once only). */
    uint32_t att0 = ag()->p.xp_tenths[OSRS_SKILL_ATTACK], def0 = ag()->p.xp_tenths[OSRS_SKILL_DEFENCE],
             str0 = ag()->p.xp_tenths[OSRS_SKILL_STRENGTH], hp0 = ag()->p.xp_tenths[OSRS_SKILL_HITPOINTS];
    TRY(talk_near(DAERO, 2484, 3486, 1, "mm1 Daero post-quest combat training"));
    TRY(choose("I'm ready for my 10th Squad training."));
    TRY(choose("Attack and Defence (35k Attack/Defence, 20k Strength/Hitpoints)"));
    CHECK("mm1 Daero training granted 35k Att/Def + 20k Str/HP XP",
          ag()->p.xp_tenths[OSRS_SKILL_ATTACK] == att0 + 350000 &&
              ag()->p.xp_tenths[OSRS_SKILL_DEFENCE] == def0 + 350000 &&
              ag()->p.xp_tenths[OSRS_SKILL_STRENGTH] == str0 + 200000 &&
              ag()->p.xp_tenths[OSRS_SKILL_HITPOINTS] == hp0 + 200000);
    return 1;
}

static int dragon_slayer_ii(void) {
    enum {
        Q = OSRS_QUEST_DRAGONSLAYER2,
        ALEC = 7950, ELLEN = 8038,
        DALLAS_MUSA = 7325, DALLAS_LAIR = 7326, DALLAS_LAB = 7492, DALLAS_FOSSIL = 7493,
        DALLAS_LITHKREN = 7495, DALLAS_DUNG = 7496,
        JARDRIC_CAMP = 7497, JARDRIC_BOAT = 7498, JARDRIC_LITHKREN = 8107,
        BOB = 4113, BOB_LUNAR = 7501, BOB_VARROCK = 7503,
        SPHINX = 4209, ONEIROMANCER = 3835, RELDO = 6203, SARAH = 8134, AVA = 4408, BRUNDT = 3926,
        TORFINN_REL = 7504, TORFINN_UNG = 7505, ROALD = 5215, AMIK = 4771, LATHAS = 9228,
        SPAWN = 8056, ROBERT = 8057, VORKATH = 8060,
        BLACK_DRAG = 8085, BRUT_RED = 8087, MITH_DRAG = 8089, ADDY_DRAG = 8090, RUNE_DRAG = 8091,
        GALVEK_FIRE = 8095, GALVEK_WATER = 8096, GALVEK_WIND = 8097, GALVEK_EARTH = 8098,
        LOC_TUNNEL = 29873, LOC_MURAL = 32203, LOC_LAB_EXIT = 32198,
        LOC_MAP = 29910, LOC_CHEST1 = 29911, LOC_CHEST2 = 29912, LOC_FUNGI = 29913, LOC_BUSH = 29914, LOC_TREE = 29915,
        LOC_ROWBOAT = 29916, LOC_LITH_BOAT = 32079,
        LOC_LITH_S1 = 32081, LOC_LITH_TRAP = 32084, LOC_LITH_SDOWN = 32080, LOC_LITH_LOWER = 32113,
        LOC_SKEL = 29871, LOC_VAULT_DOOR = 29872, LOC_VAULT_EXIT = 32132,
        LOC_LUNAR_WELL = 14998, LOC_BRAZIER = 17025, LOC_DREAM_BARRIER = 32457,
        LOC_MAZE_IN = 32479, LOC_MAZE_MID = 30730, LOC_MAZE_OUT = 32480,
        LOC_BOOKCASE = 32462,
        LOC_CRATER_IN = 31990, LOC_CRATER_OUT = 25337, LOC_LAB_IN = 31999, LOC_LEVER = 32056, LOC_UNG_CHEST = 32053,
        LOC_TOMB_IN = 32403, LOC_TOMB = 29901,
        LOC_BUST_AIVAS = 29905, LOC_BUST_CAM = 29903, LOC_BUST_ROB = 29902, LOC_BUST_TRIS = 29904,
        LOC_PLINTH_N = 29906, LOC_PLINTH_S = 29907, LOC_PLINTH_E = 29908, LOC_PLINTH_W = 29909,
        LOC_WHIRLPOOL = 25274, LOC_MITH_DOOR = 25341, LOC_MITH_EXIT = 32208, LOC_ORB = 29899,
        LOC_FORGE_UP = 32212, LOC_ANVIL = 32215,
        LOC_BATTLE = 29900, LOC_GUILD_BARRIER = 31616, LOC_GUILD_STATUE = 31626,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);

    /* Prereq gate: Alec Kincade refuses before 200 QP. */
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_LEGENDS].progress, 0);
    TRY(talk(ALEC, "ds2 Alec blocks without prereqs"));
    TRY(choose("How can I gain access to the Guild?"));
    CHECK("ds2 still unstarted before prereqs", var_is(Q, 0));

    /* Set all 7 prereq quests + cross-quest NPCs done and >= 200 QP + required stats. */
    static const int prereqs[] = {
        OSRS_QUEST_LEGENDS, OSRS_QUEST_DREAMMENTOR, OSRS_QUEST_TAILOFTWOCATS, OSRS_QUEST_ANIMALMAGNETISM,
        OSRS_QUEST_GHOSTSAHOY, OSRS_QUEST_BONEVOYAGE, OSRS_QUEST_CLIENTOFKOUREND,
        OSRS_QUEST_FREMENNIKTRIALS, OSRS_QUEST_SHIELDOFARRAV, OSRS_QUEST_BLACKKNIGHTSFORTRESS,
        OSRS_QUEST_BIOHAZARD, OSRS_QUEST_LUNARDIPLOMACY, OSRS_QUEST_ICTHLARINSLITTLEHELPER,
    };
    for (size_t i = 0; i < sizeof(prereqs) / sizeof(prereqs[0]); i++)
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[prereqs[i]].progress, OSRS_QUEST_DEFS[prereqs[i]].endstate);
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 202;
    CHECK("ds2 prereq QP >= 200", osrs_quest_points(ag()->quest) >= 200);
    ag()->p.base[OSRS_SKILL_MAGIC] = ag()->p.current[OSRS_SKILL_MAGIC] = 75;
    ag()->p.base[OSRS_SKILL_SMITHING] = ag()->p.current[OSRS_SKILL_SMITHING] = 70;
    ag()->p.base[OSRS_SKILL_MINING] = ag()->p.current[OSRS_SKILL_MINING] = 68;
    ag()->p.base[OSRS_SKILL_CRAFTING] = ag()->p.current[OSRS_SKILL_CRAFTING] = 62;
    ag()->p.base[OSRS_SKILL_AGILITY] = ag()->p.current[OSRS_SKILL_AGILITY] = 60;
    ag()->p.base[OSRS_SKILL_THIEVING] = ag()->p.current[OSRS_SKILL_THIEVING] = 60;
    ag()->p.base[OSRS_SKILL_CONSTRUCTION] = ag()->p.current[OSRS_SKILL_CONSTRUCTION] = 50;
    ag()->p.base[OSRS_SKILL_HITPOINTS] = ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
    Snapshot s = snap(Q);

    /* Act 1: Alec Kincade -> Dallas (Musa Point -> Crandor Lair -> Dragonkin Lab -> Spawn -> House on the Hill -> Map -> Jardric -> Rowboat -> Lithkren -> Aivas' diary). */
    TRY(talk(ALEC, "ds2 start with Alec Kincade"));
    TRY(choose("How can I gain access to the Guild?"));
    TRY(choose("Yes."));
    CHECK("ds2 started (stage 5)", var_is(Q, 5));

    TRY(talk(DALLAS_MUSA, "ds2 Dallas at Musa Point"));
    TRY(choose("Yes I know it well."));
    CHECK("ds2 stage 10", var_is(Q, 10));

    TRY(talk(DALLAS_LAIR, "ds2 Dallas in Crandor lair"));
    CHECK("ds2 stage 15", var_is(Q, 15));
    give("rune_pickaxe", 1);
    TRY(op_loc(LOC_TUNNEL, 1, 1, "ds2 investigate Crandor blockage"));
    CHECK("ds2 stage 16", var_is(Q, 16));
    TRY(op_loc(LOC_TUNNEL, 1, 1, "ds2 mine Crandor blockage"));
    CHECK("ds2 stage 17", var_is(Q, 17));
    TRY(op_loc(LOC_TUNNEL, 1, 1, "ds2 enter Crandor Dragonkin lab"));
    CHECK("ds2 entered Crandor lab", ag()->p.x == 2866 && ag()->p.y == 9674);

    TRY(op_loc(LOC_MURAL, 1, 1, "ds2 investigate Ancient Mural"));
    CHECK("ds2 Spawn appeared (stage 22)", var_is(Q, 22) && owned_of(SPAWN) != WORLD_NONE32);
    TRY(kill_owned(SPAWN, "ds2 defeat Spawn"));
    CHECK("ds2 Spawn killed (stage 25)", var_is(Q, 25));
    TRY(op_loc(LOC_MURAL, 1, 1, "ds2 read Ancient Mural"));
    CHECK("ds2 stage 30", var_is(Q, 30));
    TRY(talk(DALLAS_LAB, "ds2 Dallas sends to House on the Hill"));
    CHECK("ds2 stage 35", var_is(Q, 35));
    TRY(op_loc(LOC_LAB_EXIT, 1, 1, "ds2 exit Crandor lab"));

    TRY(talk(DALLAS_FOSSIL, "ds2 Dallas at House on the Hill"));
    CHECK("ds2 stage 40 (map search)", var_is(Q, 40));
    TRY(op_loc(LOC_CHEST1, 1, 1, "ds2 map chest 1"));
    TRY(op_loc(LOC_CHEST2, 1, 1, "ds2 map chest 2"));
    TRY(op_loc(LOC_FUNGI, 1, 1, "ds2 map fungi"));
    TRY(click_loc_at(LOC_BUSH, osrs_world_pack_tile(3764, 3861, 0), 1, -1, 1, "ds2 map hook briar"));
    TRY(op_loc(LOC_TREE, 1, 1, "ds2 map mushtree"));
    CHECK("ds2 all 24 map pieces collected (stage 45)", var_is(Q, 45));
    TRY(op_loc(LOC_MAP, 1, 1, "ds2 complete Dragonkin map"));
    CHECK("ds2 map solved (stage 50)", var_is(Q, 50));
    TRY(talk(DALLAS_FOSSIL, "ds2 Dallas sends to Jardric"));
    CHECK("ds2 stage 55", var_is(Q, 55));
    TRY(talk(JARDRIC_CAMP, "ds2 Jardric agrees to build rowboat"));
    CHECK("ds2 stage 60", var_is(Q, 60));

    give("plank_oak", 8);
    give("swamppaste", 10);
    give("nails", 12);
    give("hammer", 1);
    give("poh_saw", 1);
    TRY(op_loc(LOC_ROWBOAT, 1, 1, "ds2 build Lithkren rowboat"));
    CHECK("ds2 rowboat built (stage 65)", var_is(Q, 65));
    TRY(op_loc(LOC_ROWBOAT, 1, 1, "ds2 sail to Lithkren"));
    CHECK("ds2 arrived on Lithkren (stage 70)", var_is(Q, 70) && ag()->p.x == 3582 && ag()->p.y == 3973);

    TRY(talk(DALLAS_LITHKREN, "ds2 Dallas on Lithkren"));
    CHECK("ds2 stage 75", var_is(Q, 75));
    TRY(op_loc(LOC_LITH_S1, 1, 1, "ds2 climb Lithkren surface stairs"));
    TRY(op_loc(LOC_LITH_TRAP, 1, 1, "ds2 climb down Lithkren trapdoor"));
    TRY(click_loc_at(LOC_LITH_SDOWN, osrs_world_pack_tile(3554, 4003, 0), 1, -1, 1, "ds2 enter Lithkren dungeon"));
    TRY(click_loc_at(LOC_LITH_LOWER, osrs_world_pack_tile(3549, 10410, 0), 1, -1, 1, "ds2 climb lower Lithkren stairs"));
    TRY(talk(DALLAS_DUNG, "ds2 Dallas in Lithkren dungeon"));
    CHECK("ds2 stage 80", var_is(Q, 80));
    TRY(click_loc_at(LOC_SKEL, osrs_world_pack_tile(3555, 10419, 0), 1, -1, 1, "ds2 search skeleton for Aivas' diary"));
    CHECK("ds2 got Aivas' diary", slot_of(obj("lithkren_diary")) >= 0);
    TRY(held_op("lithkren_diary", 1, "ds2 read Aivas' diary"));
    TRY(talk(DALLAS_DUNG, "ds2 show diary to Dallas"));
    CHECK("ds2 stage 90 (find Bob)", var_is(Q, 90));

    /* Act 2: Bob -> Sphinx -> Oneiromancer -> Dream potion -> Brazier -> Robert the Strong. */
    osrs_obj_inv_clear(&ag()->inv);
    give("twocats_amuletofcatspeak", 1);
    TRY(equip("twocats_amuletofcatspeak", 1));
    TRY(talk(BOB, "ds2 talk to Bob"));
    CHECK("ds2 stage 95", var_is(Q, 95));
    TRY(talk(SPHINX, "ds2 talk to Sphinx"));
    CHECK("ds2 stage 100", var_is(Q, 100));
    give("lunar_seal_of_passage", 1);
    TRY(equip("lunar_seal_of_passage", 1));
    TRY(talk(ONEIROMANCER, "ds2 Oneiromancer gives Dream vial"));
    CHECK("ds2 stage 105 with Dream vial", var_is(Q, 105) && slot_of(obj("dream_vial_empty")) >= 0);

    give("eadgar_goutweed_herb", 1);
    give("astralrune", 1);
    give("hammer", 1);
    give("pestle_and_mortar", 1);
    give("tinderbox", 1);
    TRY(use_on_loc("dream_vial_empty", LOC_LUNAR_WELL, 0, 1, "ds2 fill Dream vial"));
    TRY(use_held("eadgar_goutweed_herb", "dream_vial_water", "ds2 add goutweed"));
    TRY(use_held("hammer", "astralrune", "ds2 smash astral rune"));
    TRY(use_held("pestle_and_mortar", "dream_astral_shards", "ds2 grind astral shards"));
    TRY(use_held("dream_groundastral", "dream_vial_weed", "ds2 brew Dream potion"));
    TRY(use_on_loc("tinderbox", LOC_BRAZIER, 0, 1, "ds2 light Ceremonial Brazier"));
    TRY(use_on_loc("dream_vial_full", LOC_BRAZIER, 0, 1, "ds2 pour Dream potion on brazier"));
    CHECK("ds2 entered Robert's dream (stage 110)", var_is(Q, 110) && ag()->p.x == 1823 && ag()->p.y == 5201 && ag()->plane == 2);

    TRY(click_loc_at(LOC_DREAM_BARRIER, osrs_world_pack_tile(1823, 5213, 2), 1, -1, 1, "ds2 pass dream barrier"));
    CHECK("ds2 Robert the Strong spawned", owned_of(ROBERT) != WORLD_NONE32);
    TRY(kill_owned(ROBERT, "ds2 defeat Robert the Strong"));
    CHECK("ds2 Robert defeated (stage 120)", var_is(Q, 120) && ag()->p.x == 2073 && ag()->p.y == 3912);
    TRY(talk(BOB_LUNAR, "ds2 Bob unlocks 4 key piece hunts"));
    CHECK("ds2 stage 125", var_is(Q, 125));

    /* Act 3A: Karamja key piece. */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_MAZE_IN, 1, 1, "ds2 enter Karamja temple maze"));
    CHECK("ds2 inside Karamja maze", ag()->p.x == 2847 && ag()->p.y == 9291);
    TRY(op_loc(LOC_MAZE_MID, 1, 1, "ds2 take Karamja key piece"));
    CHECK("ds2 got Karamja key piece", slot_of(obj("dragonkin_key_karam")) >= 0);
    TRY(op_loc(LOC_MAZE_MID, 1, 1, "ds2 activate Karamja plinth teleport"));
    TRY(op_loc(LOC_MAZE_OUT, 1, 1, "ds2 exit Karamja maze"));

    /* Act 3B: Morytania key piece. */
    TRY(talk(RELDO, "ds2 Reldo about Tristan"));
    TRY(choose("Ask about Tristan."));
    TRY(click_loc_at(LOC_BOOKCASE, osrs_world_pack_tile(3211, 3495, 0), 1, -1, 1, "ds2 search Varrock bookcase"));
    CHECK("ds2 got census records", slot_of(obj("ds2_tristan_book")) >= 0);
    TRY(talk(RELDO, "ds2 show census records to Reldo"));
    give("amulet_of_ghostspeak", 1);
    TRY(equip("amulet_of_ghostspeak", 1));
    TRY(talk(SARAH, "ds2 talk to Sarah in Port Phasmatys"));
    TRY(talk(AVA, "ds2 ask Ava about key piece"));
    give("glassblowingpipe", 1);
    give("dragonstone", 1);
    give("molten_glass", 2);
    give("chisel", 1);
    TRY(use_held("glassblowingpipe", "dragonstone", "ds2 craft Inert locator orb"));
    CHECK("ds2 crafted Inert locator orb", slot_of(obj("ds2_orb_inert")) >= 0);
    TRY(click_npc(AVA, 0, slot_of(obj("ds2_orb_inert")), "ds2 Ava enchants Locator orb"));
    CHECK("ds2 got Locator orb", slot_of(obj("ds2_orb")) >= 0);
    give("spade", 1);
    world_agent_place(W, A, 3485, 3425, 0);
    TRY(held_op("ds2_orb", 1, "ds2 feel Locator orb"));
    TRY(held_op("spade", 1, "ds2 dig Morytania key piece"));
    CHECK("ds2 got Morytania key piece", slot_of(obj("dragonkin_key_mory")) >= 0);

    /* Act 3C: Ungael key piece & Quest Vorkath. */
    TRY(talk(BRUNDT, "ds2 ask Brundt about Ungael"));
    TRY(choose("Ask about the dragonkin fortress."));
    CHECK("ds2 Ungael unlocked", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_UNGAEL_VORKATH));
    TRY(talk(TORFINN_REL, "ds2 Torfinn sail to Ungael"));
    TRY(choose("Yes please."));
    CHECK("ds2 arrived on Ungael", ag()->p.x == 2277 && ag()->p.y == 4035);
    world_agent_place(W, A, 2272, 4052, 0);
    TRY(op_loc(LOC_CRATER_IN, 1, 0, "ds2 climb into Vorkath crater"));
    CHECK("ds2 Quest Vorkath spawned", owned_of(VORKATH) != WORLD_NONE32);
    TRY(kill_owned(VORKATH, "ds2 defeat Quest Vorkath"));
    world_agent_place(W, A, 2272, 4075, 0);
    TRY(op_loc(LOC_CRATER_OUT, 1, 0, "ds2 climb north out of crater"));
    TRY(op_loc(LOC_LAB_IN, 1, 1, "ds2 enter Ungael lab"));
    TRY(click_loc_at(LOC_LEVER, osrs_world_pack_tile(2260, 10464, 0), 1, -1, 1, "ds2 pull Ungael lab lever"));
    TRY(op_loc(LOC_UNG_CHEST, 1, 1, "ds2 search Ungael stone chest"));
    CHECK("ds2 got Ungael key piece + Ancient key",
          slot_of(obj("dragonkin_key_frem")) >= 0 && slot_of(obj("ancient_cavern_key")) >= 0);
    TRY(talk(TORFINN_UNG, "ds2 sail back to Rellekka"));
    TRY(choose("Yes please."));

    /* Act 3D: Kourend key piece. */
    TRY(op_loc(LOC_TOMB_IN, 1, 1, "ds2 enter Kourend crypt"));
    TRY(op_loc(LOC_TOMB, 1, 1, "ds2 inspect Camorra's tomb"));
    TRY(op_loc(LOC_BUST_AIVAS, 1, 1, "ds2 take Aivas bust"));
    TRY(op_loc(LOC_BUST_CAM, 1, 1, "ds2 take Camorra bust"));
    TRY(op_loc(LOC_BUST_ROB, 1, 1, "ds2 take Robert bust"));
    TRY(op_loc(LOC_BUST_TRIS, 1, 1, "ds2 take Tristan bust"));
    TRY(click_loc_at(LOC_PLINTH_N, osrs_world_pack_tile(1503, 9941, 1), 0, slot_of(obj("ds2_bust_aivas")), 1, "ds2 place Aivas north"));
    TRY(click_loc_at(LOC_PLINTH_S, osrs_world_pack_tile(1503, 9936, 1), 0, slot_of(obj("ds2_bust_camorra")), 1, "ds2 place Camorra south"));
    TRY(click_loc_at(LOC_PLINTH_W, osrs_world_pack_tile(1501, 9938, 1), 0, slot_of(obj("ds2_bust_robert")), 1, "ds2 place Robert west"));
    TRY(click_loc_at(LOC_PLINTH_E, osrs_world_pack_tile(1506, 9938, 1), 0, slot_of(obj("ds2_bust_tristan")), 1, "ds2 place Tristan east"));
    TRY(op_loc(LOC_TOMB, 1, 1, "ds2 search Camorra's tomb for Kourend key piece"));
    CHECK("ds2 got Kourend key piece", slot_of(obj("dragonkin_key_zeah")) >= 0);

    /* Act 4: Ancient Cavern Dragon Forge -> Dragon Key -> Lithkren Vault -> Zorgoth. */
    TRY(op_loc(LOC_WHIRLPOOL, 1, 1, "ds2 dive into Ancient Cavern whirlpool"));
    CHECK("ds2 inside Ancient Cavern", ag()->p.x == 1763 && ag()->p.y == 5365 && ag()->plane == 1);
    TRY(click_loc_at(LOC_MITH_DOOR, osrs_world_pack_tile(1759, 5343, 1), 1, -1, 1, "ds2 open Mithril door"));
    give("firerune", 21);
    give("airrune", 15);
    give("bloodrune", 3);
    TRY(use_on_loc("bloodrune", LOC_ORB, 0, 1, "ds2 light 3 Dragon heads with Fire Wave"));
    TRY(op_loc(LOC_MITH_EXIT, 1, 1, "ds2 exit Mithril door"));
    TRY(click_loc_at(LOC_FORGE_UP, osrs_world_pack_tile(1744, 5323, 0), 1, -1, 1, "ds2 climb to Dragonkin anvil"));
    give("hammer", 1);
    TRY(click_loc_at(LOC_ANVIL, osrs_world_pack_tile(1747, 5286, 1), 1, -1, 1, "ds2 forge Dragon key"));
    CHECK("ds2 forged Dragon key (stage 135)", var_is(Q, 135) && slot_of(obj("dragonkin_key")) >= 0);

    TRY(op_loc(LOC_VAULT_DOOR, 1, 1, "ds2 unlock Lithkren Vault door"));
    CHECK("ds2 unlocked Lithkren Vault (stage 140)", var_is(Q, 140));
    TRY(op_loc(LOC_VAULT_DOOR, 1, 1, "ds2 enter Lithkren Vault (Zorgoth cutscene)"));
    CHECK("ds2 Zorgoth awakened Galvek (stage 150)", var_is(Q, 150));
    TRY(op_loc(LOC_VAULT_EXIT, 1, 1, "ds2 exit Lithkren Vault"));

    /* Act 5: A World United -> Fleet Assault -> Galvek 4 Phases -> Complete! */
    TRY(talk(ROALD, "ds2 warn King Roald"));
    TRY(choose("Talk about the dragon threat."));
    CHECK("ds2 stage 155", var_is(Q, 155));
    TRY(talk(AMIK, "ds2 rally Sir Amik Varze"));
    TRY(choose("Talk about the dragon threat."));
    TRY(talk(LATHAS, "ds2 rally King Lathas"));
    TRY(choose("Talk about the dragon threat."));
    TRY(talk(BRUNDT, "ds2 rally Brundt"));
    TRY(choose("Talk about the dragon threat."));
    TRY(talk(ROALD, "ds2 Council of War"));
    TRY(choose("It's a good plan."));
    CHECK("ds2 stage 161", var_is(Q, 161));
    TRY(talk(BOB_VARROCK, "ds2 talk to Bob outside dining room"));
    CHECK("ds2 stage 175 (fleet ready)", var_is(Q, 175));

    TRY(talk(TORFINN_REL, "ds2 board assault fleet"));
    TRY(choose("Board the assault fleet."));
    CHECK("ds2 on flagship deck south", ag()->p.x == 1635 && ag()->p.y == 5706 && ag()->plane == 2);

    /* Wave 1: Black dragon -> Brutal red dragon. */
    TRY(op_loc(LOC_BATTLE, 1, 0, "ds2 climb debris for Wave 1"));
    TRY(kill_owned(BLACK_DRAG, "ds2 kill Black dragon"));
    TRY(kill_owned(BRUT_RED, "ds2 kill Brutal red dragon"));
    CHECK("ds2 Wave 1 checkpoint (stage 180)", var_is(Q, 180));

    /* Wave 2: Mithril -> Adamant -> Rune dragon. */
    TRY(op_loc(LOC_BATTLE, 1, 0, "ds2 climb debris for Wave 2"));
    TRY(kill_owned(MITH_DRAG, "ds2 kill Mithril dragon"));
    TRY(kill_owned(ADDY_DRAG, "ds2 kill Adamant dragon"));
    TRY(kill_owned(RUNE_DRAG, "ds2 kill Rune dragon"));
    CHECK("ds2 Wave 2 checkpoint (stage 185)", var_is(Q, 185));

    /* Final Battle: Galvek (Fire -> Water -> Wind -> Earth + Bob's sacrifice!). */
    TRY(op_loc(LOC_BATTLE, 1, 0, "ds2 climb debris for Galvek"));
    TRY(kill_owned(GALVEK_FIRE, "ds2 defeat Galvek Phase 1 (Fire)"));
    TRY(kill_owned(GALVEK_WATER, "ds2 defeat Galvek Phase 2 (Water)"));
    TRY(kill_owned(GALVEK_WIND, "ds2 defeat Galvek Phase 3 (Wind)"));
    TRY(kill_owned(GALVEK_EARTH, "ds2 defeat Galvek Phase 4 (Earth)"));
    CHECK("ds2 Galvek defeated (stage 210, returned to Rellekka)", var_is(Q, 210) && ag()->p.x == 2640 && ag()->p.y == 3696);

    /* Complete Dragon Slayer II at Alec Kincade + verify rewards, Myths' Guild, Ellen 4x 25k XP, Ava's assembler! */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk(ALEC, "ds2 complete with Alec Kincade"));
    check_done("dragon slayer ii", Q, &s);
    CHECK("ds2 Mythical cape + unlocks granted",
          slot_of(obj("mythical_cape")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_MYTHS_GUILD) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_AVAS_ASSEMBLER));
    TRY(equip("mythical_cape", 1));
    CHECK("ds2 Mythical cape worn", ag()->worn.obj[OSRS_WEARPOS_BACK] == obj("mythical_cape"));
    world_agent_place(W, A, 2457, 2862, 0);
    TRY(click_loc_at(LOC_GUILD_BARRIER, osrs_world_pack_tile(2457, 2861, 0), 1, -1, 0, "ds2 pass Myths' Guild barrier"));
    CHECK("ds2 entered Myths' Guild", ag()->p.x == 2457 && ag()->p.y == 2858);

    uint32_t rng0 = ag()->p.xp_tenths[OSRS_SKILL_RANGED];
    for (int k = 0; k < 4; k++) {
        TRY(talk(ELLEN, "ds2 Ellen 25k combat training"));
        TRY(choose("Ranged or Magic"));
        TRY(choose("Ranged"));
    }
    CHECK("ds2 Ellen granted 4x 25k Ranged XP", ag()->p.xp_tenths[OSRS_SKILL_RANGED] == rng0 + 1000000u);

    give("anma_50_reward", 1);
    give("vorkath_head", 1);
    give("mithril_arrow", 75);
    TRY(talk(AVA, "ds2 craft Ava's assembler"));
    TRY(choose("Upgrade to Ava's assembler."));
    CHECK("ds2 Ava's assembler crafted and wearable", slot_of(obj("avas_assembler")) >= 0);
    TRY(equip("avas_assembler", 1));
    CHECK("ds2 Ava's assembler worn", ag()->worn.obj[OSRS_WEARPOS_BACK] == obj("avas_assembler"));
    (void)JARDRIC_BOAT; (void)JARDRIC_LITHKREN; (void)LOC_LITH_BOAT; (void)LOC_GUILD_STATUE;
    return 1;
}

static int fremennik_exiles(void) {
    enum {
        Q = OSRS_QUEST_FREMENNIKEXILES,
        BRUNDT = 3926, BRUNDT_SE = 7318, BRUNDT_ISLAND = 9269,
        FREYGERD = 3942, PEER = 3895, BABA_YAGA = 3837,
        HASKELL_REL = 7322, HASKELL_STONE = 9272,
        YOUNGLING = 9282, BASILISK = 9283, BASILISK_SUP = 9287,
        TYPHOR = 9296, JORMUNGAND = 9291,
        LOC_SANDPIT = 4373, LOC_ROCKS = 20091, LOC_BOXES = 20092,
        LOC_ASTRAL_ALTAR = 34771, LOC_ANVIL = 2097, LOC_FOSSEGRIMEN = 4141,
        LOC_GEYSER = 20094, LOC_CAVE = 37433, LOC_CAVE_EXIT = 37411,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);

    static const int prereqs[] = {
        OSRS_QUEST_FREMENNIKTRIALS, OSRS_QUEST_FREMENNIKISLES, OSRS_QUEST_LUNARDIPLOMACY,
        OSRS_QUEST_MOUNTAINDAUGHTER, OSRS_QUEST_HEROES,
    };
    for (size_t i = 0; i < sizeof(prereqs) / sizeof(prereqs[0]); i++)
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[prereqs[i]].progress, OSRS_QUEST_DEFS[prereqs[i]].endstate);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 65);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SMITHING, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FISHING, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_RUNECRAFT, 55);

    /* Start at Brundt -> investigate Rellekka with Freygerd. */
    TRY(talk(BRUNDT, "fe start at Brundt"));
    TRY(choose("Do you have any quests?"));
    TRY(choose("Yes."));
    CHECK("fe started (stage 10)", var_is(Q, 10));

    TRY(talk(FREYGERD, "fe talk to Freygerd"));
    CHECK("fe stage 15", var_is(Q, 15));

    give("slayer_mirror_shield", 1);
    TRY(equip("slayer_mirror_shield", 1));
    TRY(op_loc(LOC_SANDPIT, 1, 1, "fe search sandpit"));
    CHECK("fe Basilisk Youngling spawned", owned_of(YOUNGLING) != WORLD_NONE32);
    TRY(kill_owned(YOUNGLING, "fe kill Basilisk Youngling"));
    CHECK("fe got Unsealed letter", slot_of(obj("vikingexile_letter")) >= 0);
    TRY(held_op("vikingexile_letter", 1, "fe read Unsealed letter"));
    TRY(op_loc(LOC_ROCKS, 1, 1, "fe search rockslide for fang"));
    TRY(op_loc(LOC_BOXES, 1, 1, "fe search boxes for venom gland"));
    CHECK("fe got fang and venom gland", slot_of(obj("vikingexile_fang")) >= 0 && slot_of(obj("vikingexile_gland")) >= 0);

    TRY(talk(FREYGERD, "fe report clues to Freygerd"));
    CHECK("fe stage 20", var_is(Q, 20));
    TRY(talk(BRUNDT, "fe report to Brundt in Longhall"));
    CHECK("fe stage 35", var_is(Q, 35));
    TRY(talk(BRUNDT_SE, "fe meet Brundt SE of Rellekka"));
    CHECK("fe stage 50 (forge V's shield)", var_is(Q, 50));

    /* Forge V's shield: Lunar glass + V sigil (e) + Polishing rock + Fremennik shield. */
    osrs_obj_inv_clear(&ag()->inv);
    give("lunar_seal_of_passage", 1);
    give("molten_glass", 1);
    give("astralrune", 100);
    TRY(talk(BABA_YAGA, "fe Baba Yaga imbue molten glass"));
    CHECK("fe got Molten glass (i)", slot_of(obj("vikingexile_lunarglass_imbued")) >= 0);
    TRY(use_on_loc("vikingexile_lunarglass_imbued", LOC_ASTRAL_ALTAR, 0, 1, "fe infuse Lunar glass at Astral Altar"));
    CHECK("fe got Lunar glass", slot_of(obj("vikingexile_lunarglass_enchanted")) >= 0);

    give("quest_lunar_magic_bar", 3);
    give("hammer", 1);
    TRY(use_on_loc("quest_lunar_magic_bar", LOC_ANVIL, 0, 1, "fe smith V sigil"));
    CHECK("fe got V sigil", slot_of(obj("vikingexile_v_sigil_unenchanted")) >= 0);
    TRY(use_on_loc("vikingexile_v_sigil_unenchanted", LOC_FOSSEGRIMEN, 0, 1, "fe Fossegrimen enchant V sigil"));
    CHECK("fe got V sigil (e)", slot_of(obj("vikingexile_v_sigil_enchanted")) >= 0);

    give("vt_useless_rock", 1);
    give("ice_gloves", 1);
    give("fishing_rod", 1);
    TRY(use_on_loc("vt_useless_rock", LOC_GEYSER, 0, 1, "fe drop pet rock in geyser"));
    TRY(choose("It's for the good of the Province!"));
    TRY(talk(PEER, "fe ask Peer about geyser"));
    TRY(equip("ice_gloves", 1));
    TRY(op_loc(LOC_GEYSER, 1, 1, "fe fish Polishing rock from geyser"));
    CHECK("fe got Polishing rock", slot_of(obj("vikingexile_polishing_rock")) >= 0);

    give("viking_shield", 1);
    give("glassblowingpipe", 1);
    TRY(use_held("vikingexile_lunarglass_enchanted", "vikingexile_v_sigil_enchanted", "fe assemble V's shield"));
    CHECK("fe crafted V's shield (stage 60)", var_is(Q, 60) && slot_of(obj("v_shield")) >= 0);
    TRY(equip("v_shield", 1));
    CHECK("fe V's shield worn", ag()->worn.obj[OSRS_WEARPOS_LEFT_HAND] == obj("v_shield"));

    /* Show shield to Brundt -> Rellekka basilisk invasion -> Island of Stone. */
    TRY(talk(BRUNDT_SE, "fe show V's shield to Brundt"));
    CHECK("fe stage 70", var_is(Q, 70));
    give("keg_of_beer", 2);
    TRY(talk(BRUNDT, "fe start basilisk invasion"));
    CHECK("fe market basilisks spawned", owned_of(BASILISK) != WORLD_NONE32 && owned_of(BASILISK_SUP) != WORLD_NONE32);
    TRY(kill_owned(BASILISK, "fe kill market basilisk 1"));
    TRY(kill_owned(BASILISK, "fe kill market basilisk 2"));
    TRY(kill_owned(BASILISK_SUP, "fe kill monstrous basilisk"));
    CHECK("fe invasion cleared (stage 85) + Island of Stone unlocked",
          var_is(Q, 85) && world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ISLAND_OF_STONE));

    TRY(talk(HASKELL_REL, "fe sail to Island of Stone"));
    TRY(choose("Yes, take me to the Island of Stone."));
    CHECK("fe arrived on Island of Stone", ag()->p.x == 2470 && ag()->p.y == 3994);

    TRY(talk(BRUNDT_ISLAND, "fe Brundt explains rune seal"));
    TRY(op_loc(LOC_CAVE, 1, 1, "fe solve Island of Stone rune seal"));
    TRY(choose("Air - Water - Earth - Fire"));
    CHECK("fe cave seal opened (stage 95)", var_is(Q, 95));

    TRY(op_loc(LOC_CAVE, 1, 1, "fe enter Jormungand's Prison"));
    CHECK("fe inside Jormungand's Prison with Typhor", ag()->p.x == 2464 && ag()->p.y == 10412 && owned_of(TYPHOR) != WORLD_NONE32);
    TRY(kill_owned(TYPHOR, "fe defeat Typhor"));
    CHECK("fe Typhor defeated (stage 100) + Jormungand spawned", var_is(Q, 100) && owned_of(JORMUNGAND) != WORLD_NONE32);
    TRY(kill_owned(JORMUNGAND, "fe defeat The Jormungand"));
    CHECK("fe Jormungand defeated (stage 120)", var_is(Q, 120));

    TRY(op_loc(LOC_CAVE_EXIT, 1, 1, "fe exit Jormungand's Prison"));
    TRY(talk(HASKELL_STONE, "fe sail back to Rellekka"));
    TRY(choose("Yes, take me back to Rellekka."));
    CHECK("fe back in Rellekka", ag()->p.x == 2621 && ag()->p.y == 3689);

    /* Complete at Brundt -> verify exact QP/XP rewards + Neitiznot faceguard crafting! */
    Snapshot s = snap(Q);
    TRY(talk(BRUNDT, "fe complete at Brundt"));
    check_done("the fremennik exiles", Q, &s);
    CHECK("fe Jormungand's Prison unlocked", world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_JORMUNGAND_PRISON));

    osrs_obj_inv_clear(&ag()->inv);
    give("basilisk_jaw", 1);
    give("fris_kingly_helm", 1);
    TRY(use_held("basilisk_jaw", "fris_kingly_helm", "fe craft Neitiznot faceguard"));
    CHECK("fe Neitiznot faceguard crafted", slot_of(obj("neitiznot_faceguard")) >= 0);
    TRY(equip("neitiznot_faceguard", 1));
    CHECK("fe Neitiznot faceguard worn", ag()->worn.obj[OSRS_WEARPOS_HAT] == obj("neitiznot_faceguard"));
    return 1;
}

static int recipe_for_disaster(void) {
    enum {
        COOK = 4626, HUNDRED_ARIS = 4847,
        ROHAK = 6254, MUDKNUCKLES = 4850,
        MURPHY = 5607, NUNG = 4818, GIANT_CRAB = 4822,
        DORIS = 4808, EVIL_DAVE = 4806,
        RANTZ = 1470, JUBBLY_BIRD = 4863,
        WOM = 2109, EVIL_CHICKEN = 1870, BABY_BLACK_DRAGON = 1871,
        MIZARU = 2975, ILM_SNAKE = 2978,
        AGRITH = 4880, FLAMBEED = 4881, KARAMEL = 4882, DESSOURT = 4883,
        GELATINNOTH = 4884, CULINAROMANCER = 4878,
        LOC_DINING_DOOR = 12348, LOC_CHEST = 12308, LOC_COOK_RANGE = 114,
        LOC_DWARF = 12330, LOC_GOBLIN1 = 12332, LOC_PIRATE = 12337, LOC_GUIDE = 12339,
        LOC_DAVE = 12341, LOC_OGRE = 12343, LOC_VARZE = 12345, LOC_MONKEY = 12347,
        LOC_KELP = 12478, LOC_TRAPDOOR = 12266, LOC_CELLAR_STAIRS = 12265,
        LOC_CHICKEN_PORTAL = 12260, LOC_FINALE_PORTAL = 12354,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;

    /* Reset all 10 RFD subquest vars & set prereq quests + stats + 175 QP. */
    static const int rfd_all[] = {
        OSRS_QUEST_SUBQUEST_RFD_INTRO, OSRS_QUEST_SUBQUEST_RFD_DWARF, OSRS_QUEST_SUBQUEST_RFD_GOBLINS,
        OSRS_QUEST_SUBQUEST_RFD_PIRATE, OSRS_QUEST_SUBQUEST_RFD_LUMBRIDGEGUIDE, OSRS_QUEST_SUBQUEST_RFD_EVILDAVE,
        OSRS_QUEST_SUBQUEST_RFD_OGRE, OSRS_QUEST_SUBQUEST_RFD_AMIKVARZE, OSRS_QUEST_SUBQUEST_RFD_MONKEY,
    };
    for (size_t i = 0; i < sizeof(rfd_all) / sizeof(rfd_all[0]); i++)
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[rfd_all[i]].progress, 0);
    static const int prereqs[] = {
        OSRS_QUEST_COOKSASSISTANT, OSRS_QUEST_FISHINGCONTEST, OSRS_QUEST_GOBLINDIPLOMACY,
        OSRS_QUEST_BIGCHOMPYBIRDHUNTING, OSRS_QUEST_NATURESPIRIT, OSRS_QUEST_BIOHAZARD,
        OSRS_QUEST_DEMONSLAYER, OSRS_QUEST_WITCHSHOUSE, OSRS_QUEST_MURDERMYSTERY,
        OSRS_QUEST_SHADOWOFTHESTORM, OSRS_QUEST_GERTRUDESCAT, OSRS_QUEST_LEGENDS,
        OSRS_QUEST_LOSTCITY, OSRS_QUEST_MONKEYMADNESS1, OSRS_QUEST_DESERTTREASURE,
        OSRS_QUEST_HORRORFROMTHEDEEP,
    };
    for (size_t i = 0; i < sizeof(prereqs) / sizeof(prereqs[0]); i++)
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[prereqs[i]].progress, OSRS_QUEST_DEFS[prereqs[i]].endstate);
    ag()->quest->v[OSRS_QUEST_VARP_QP] = 175;
    uint32_t qp0 = osrs_quest_points(ag()->quest);
    world_skill_set_level(&ag()->p, OSRS_SKILL_COOKING, 70);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 20);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 48);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 60);

    /* 1. Another Cook's Quest (Intro, +1 QP). */
    Snapshot s_intro = snap(OSRS_QUEST_SUBQUEST_RFD_INTRO);
    TRY(talk(COOK, "rfd intro start at Cook"));
    TRY(choose("Do you have any other quests for me?"));
    TRY(choose("Yes, I'll help you."));
    CHECK("rfd intro stage 1", var_is(OSRS_QUEST_SUBQUEST_RFD_INTRO, 1));
    give("eye_of_newt", 1);
    give("greenmans_ale", 1);
    give("rotten_tomato", 1);
    give("fruit_blast", 1);
    give("ashes", 1);
    TRY(use_held("ashes", "fruit_blast", "rfd make Dirty blast"));
    TRY(talk(COOK, "rfd intro turn in"));
    TRY(choose("Do you have any other quests for me?"));
    check_done("rfd intro", OSRS_QUEST_SUBQUEST_RFD_INTRO, &s_intro);
    TRY(op_loc(LOC_DINING_DOOR, 1, 1, "rfd open dining room door for freeze cutscene"));
    CHECK("rfd dining room frozen (stage 3)", var_is(OSRS_QUEST_RECIPEFORDISASTER, 3));

    /* 2. Mountain Dwarf (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_DWARF, 1, 1, "rfd dwarf inspect"));
    give("asgarnian_ale", 4);
    give("coins", 200);
    for (int k = 0; k < 4; k++) TRY(use_held("coins", "asgarnian_ale", "rfd dwarf make Asgoldian ale"));
    TRY(talk(ROHAK, "rfd dwarf give 4 Asgoldian ales"));
    give("egg", 1);
    give("bucket_milk", 1);
    give("pot_flour", 1);
    give("bowl_water", 1);
    give("ice_gloves", 1);
    TRY(talk(ROHAK, "rfd dwarf Rohak bakes rock cake"));
    TRY(use_held("ice_gloves", "hundred_dwarf_hot_rockcake", "rfd dwarf cool rock cake"));
    Snapshot s_dwarf = snap(OSRS_QUEST_SUBQUEST_RFD_DWARF);
    TRY(use_on_loc("hundred_dwarf_cool_rockcake", LOC_DWARF, 0, 1, "rfd dwarf feed rock cake"));
    check_done("rfd dwarf", OSRS_QUEST_SUBQUEST_RFD_DWARF, &s_dwarf);

    /* 3. Wartface & Bentnoze (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_GOBLIN1, 1, 1, "rfd goblins inspect"));
    TRY(talk(MUDKNUCKLES, "rfd goblins Mudknuckles explosion"));
    give("bread", 1);
    give("bucket_water", 1);
    give("orange_slices", 1);
    give("bluedye", 1);
    give("spicespot", 1);
    give("fishing_bait", 1);
    TRY(use_held("bucket_water", "bread", "rfd goblins soggy bread"));
    TRY(use_held("bluedye", "orange_slices", "rfd goblins dyed orange"));
    TRY(use_held("spicespot", "fishing_bait", "rfd goblins spicy maggots"));
    TRY(talk(MUDKNUCKLES, "rfd goblins cook Slop of compromise"));
    Snapshot s_gob = snap(OSRS_QUEST_SUBQUEST_RFD_GOBLINS);
    TRY(use_on_loc("100goblin_compromise_mush", LOC_GOBLIN1, 0, 1, "rfd goblins feed Slop of compromise"));
    check_done("rfd goblins", OSRS_QUEST_SUBQUEST_RFD_GOBLINS, &s_gob);

    /* 4. Pirate Pete (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_PIRATE, 1, 1, "rfd pirate inspect"));
    TRY(talk(MURPHY, "rfd pirate get diving gear"));
    TRY(choose("Not right now."));
    TRY(equip("hundred_pirate_diving_helmet", 1));
    TRY(equip("hundred_pirate_diving_backpack", 1));
    TRY(talk(MURPHY, "rfd pirate dive underwater"));
    TRY(choose("Yes, take me underwater!"));
    CHECK("rfd pirate underwater", ag()->p.x == 2975 && ag()->p.y == 9515 && ag()->plane == 1);
    TRY(talk(NUNG, "rfd pirate talk to Nung"));
    TRY(op_loc(LOC_KELP, 1, 1, "rfd pirate pick kelp"));
    TRY(kill_npc(GIANT_CRAB, "rfd pirate kill Giant crab"));
    TRY(talk(NUNG, "rfd pirate surface"));
    TRY(choose("Swim back to Port Khazard."));
    osrs_obj_worn_clear(&ag()->worn);
    give("pestle_and_mortar", 1);
    give("cod", 1);
    give("knife", 1);
    give("bread", 1);
    TRY(use_held("pestle_and_mortar", "hundred_pirate_kelp", "rfd pirate grind kelp"));
    TRY(use_held("pestle_and_mortar", "hundred_pirate_giant_crab_meat", "rfd pirate grind crab meat"));
    TRY(use_held("pestle_and_mortar", "cod", "rfd pirate grind cod"));
    TRY(use_held("knife", "bread", "rfd pirate slice breadcrumbs"));
    TRY(use_held("hundred_pirate_ground_kelp", "hundred_pirate_ground_giant_crab_meat", "rfd pirate mix raw fishcake"));
    TRY(use_on_loc("hundred_pirate_raw_fishcake", LOC_COOK_RANGE, 0, 1, "rfd pirate cook fishcake"));
    Snapshot s_pirate = snap(OSRS_QUEST_SUBQUEST_RFD_PIRATE);
    TRY(use_on_loc("hundred_pirate_fishcake", LOC_PIRATE, 0, 1, "rfd pirate feed fishcake"));
    check_done("rfd pirate", OSRS_QUEST_SUBQUEST_RFD_PIRATE, &s_pirate);

    /* 5. Lumbridge Guide (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_GUIDE, 1, 1, "rfd guide inspect"));
    give("egg", 1);
    give("bucket_milk", 1);
    give("pot_flour", 1);
    give("cake_tin", 1);
    TRY(talk(NPC_TRAIBORN, "rfd guide Traiborn quiz"));
    TRY(choose("Silverlight"));
    TRY(choose("Filliman Tarlock"));
    TRY(choose("Rantz"));
    TRY(use_held("100guide_egg", "cake_tin", "rfd guide mix raw guide cake"));
    TRY(use_on_loc("100guide_guidecake_uncooked", LOC_COOK_RANGE, 0, 1, "rfd guide cook Cake of Guidance"));
    Snapshot s_guide = snap(OSRS_QUEST_SUBQUEST_RFD_LUMBRIDGEGUIDE);
    TRY(use_on_loc("100guide_guidecake", LOC_GUIDE, 0, 1, "rfd guide feed Cake of Guidance"));
    check_done("rfd lumbridge guide", OSRS_QUEST_SUBQUEST_RFD_LUMBRIDGEGUIDE, &s_guide);

    /* 6. Evil Dave (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_DAVE, 1, 1, "rfd dave inspect"));
    TRY(talk(DORIS, "rfd dave talk to Doris"));
    TRY(op_loc(LOC_TRAPDOOR, 1, 1, "rfd dave climb down cellar"));
    TRY(talk(EVIL_DAVE, "rfd dave talk to Evil Dave"));
    give("growncatobject", 1);
    give("stew", 1);
    TRY(talk(EVIL_DAVE, "rfd dave hunt Hell-Rats"));
    TRY(choose("Send my cat to hunt Hell-Rats for spices."));
    TRY(use_held("hundred_dave_spice_red_4", "stew", "rfd dave red 1"));
    TRY(use_held("hundred_dave_spice_red_4", "hundred_dave_stew", "rfd dave red 2"));
    TRY(use_held("hundred_dave_spice_orange_4", "hundred_dave_stew", "rfd dave orange 1"));
    TRY(use_held("hundred_dave_spice_brown_4", "hundred_dave_stew", "rfd dave brown 1"));
    TRY(use_held("hundred_dave_spice_brown_4", "hundred_dave_stew", "rfd dave brown 2"));
    TRY(use_held("hundred_dave_spice_yellow_4", "hundred_dave_stew", "rfd dave yellow 1"));
    TRY(talk(EVIL_DAVE, "rfd dave taste-test perfected stew"));
    TRY(op_loc(LOC_CELLAR_STAIRS, 1, 1, "rfd dave climb out of cellar"));
    Snapshot s_dave = snap(OSRS_QUEST_SUBQUEST_RFD_EVILDAVE);
    TRY(use_on_loc("hundred_dave_stew", LOC_DAVE, 0, 1, "rfd dave feed Spicy stew"));
    check_done("rfd evil dave", OSRS_QUEST_SUBQUEST_RFD_EVILDAVE, &s_dave);

    /* 7. Skrach Uglogwee (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_OGRE, 1, 1, "rfd ogre inspect"));
    TRY(talk(RANTZ, "rfd ogre talk to Rantz"));
    TRY(held_op("100_jubbly_balloon_toad_brown", 1, "rfd ogre drop balloon toad"));
    CHECK("rfd ogre Jubbly bird spawned", owned_of(JUBBLY_BIRD) != WORLD_NONE32);
    TRY(kill_owned(JUBBLY_BIRD, "rfd ogre kill Jubbly bird"));
    give("spit_iron", 1);
    give("logs", 1);
    give("tinderbox", 1);
    TRY(use_held("spit_iron", "100_jubbly_meat_raw", "rfd ogre spit-roast Jubbly"));
    Snapshot s_ogre = snap(OSRS_QUEST_SUBQUEST_RFD_OGRE);
    TRY(use_on_loc("100_jubbly_meat_cooked", LOC_OGRE, 0, 1, "rfd ogre feed Cooked jubbly"));
    check_done("rfd skrach uglogwee", OSRS_QUEST_SUBQUEST_RFD_OGRE, &s_ogre);

    /* 8. Sir Amik Varze (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_VARZE, 1, 1, "rfd amik inspect"));
    TRY(talk(WOM, "rfd amik Wise Old Man"));
    TRY(choose("Yes, teleport me to the Evil Chicken's Lair!"));
    CHECK("rfd amik Evil Chicken spawned", owned_of(EVIL_CHICKEN) != WORLD_NONE32);
    TRY(kill_owned(EVIL_CHICKEN, "rfd amik defeat Evil Chicken"));
    TRY(kill_npc(BABY_BLACK_DRAGON, "rfd amik slay Black dragon for token"));
    TRY(op_loc(LOC_CHICKEN_PORTAL, 1, 1, "rfd amik exit Evil Chicken's Lair"));
    give("bucket_milk", 1);
    give("pot_of_cream", 1);
    give("sweetcorn", 1);
    give("pestle_and_mortar", 1);
    give("spicespot", 1);
    TRY(use_held("bucket_milk", "pot_of_cream", "rfd amik mix milk & cream"));
    TRY(use_held("pestle_and_mortar", "sweetcorn", "rfd amik grind sweetcorn"));
    TRY(use_held("chickenquest_pot_cornflour", "chickenquest_milky_mixture", "rfd amik add cornflour"));
    TRY(use_held("chickenquest_evil_chicken_egg", "chickenquest_cornflour_milky_mixture", "rfd amik add egg"));
    TRY(use_held("chickenquest_vanilla_pod", "chickenquest_brulee_mixture_egg", "rfd amik add vanilla"));
    TRY(use_held("spicespot", "chickenquest_brulee_mixture", "rfd amik add spice"));
    TRY(held_op("chickenquest_dragon_coin", 1, "rfd amik flambe with Dragon token"));
    Snapshot s_amik = snap(OSRS_QUEST_SUBQUEST_RFD_AMIKVARZE);
    TRY(use_on_loc("chickenquest_brulee_mixture_supreme", LOC_VARZE, 0, 1, "rfd amik feed Brulee supreme"));
    check_done("rfd sir amik varze", OSRS_QUEST_SUBQUEST_RFD_AMIKVARZE, &s_amik);

    /* 9. King Awowogei (+1 QP). */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_MONKEY, 1, 1, "rfd monkey inspect"));
    give("mm_amulet_of_monkey_speak", 1);
    TRY(equip("mm_amulet_of_monkey_speak", 1));
    TRY(talk_ap(MIZARU, "rfd monkey Three Wise Monkeys"));
    TRY(choose("Pick a Red banana and Tchiki monkey nuts."));
    TRY(talk_ap(MIZARU, "rfd monkey travel to Crash Island snakes"));
    TRY(choose("Travel to the Crash Island snake pit."));
    TRY(kill_npc(ILM_SNAKE, "rfd monkey slay Crash Island snake"));
    give("knife", 1);
    give("pestle_and_mortar", 1);
    TRY(use_held("knife", "hundred_ilm_red_banana", "rfd monkey slice red banana"));
    TRY(use_held("pestle_and_mortar", "hundred_ilm_tchiki_monkey_nuts", "rfd monkey grind Tchiki nuts"));
    TRY(use_held("hundred_ilm_sliced_red_banana", "hundred_ilm_snake_corpse", "rfd monkey stuff snake"));
    TRY(use_on_loc("hundred_ilm_correctly_stuffed_snake", LOC_COOK_RANGE, 0, 1, "rfd monkey cook stuffed snake"));
    Snapshot s_monk = snap(OSRS_QUEST_SUBQUEST_RFD_MONKEY);
    TRY(use_on_loc("hundred_ilm_cooked_stuffed_snake", LOC_MONKEY, 0, 1, "rfd monkey feed Stuffed snake"));
    check_done("rfd king awowogei", OSRS_QUEST_SUBQUEST_RFD_MONKEY, &s_monk);

    /* 10. Culinaromancer Boss Gauntlet Finale (+1 QP -> total 10 QP!) -> Antique Lamp + Barrows Gloves! */
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    TRY(talk(HUNDRED_ARIS, "rfd finale Gypsy Aris opens portal"));
    CHECK("rfd finale portal active (stage 4)", var_is(OSRS_QUEST_SUBQUEST_RFD_FINALE, 4));
    Snapshot s_fin = snap(OSRS_QUEST_SUBQUEST_RFD_FINALE);
    TRY(op_loc(LOC_FINALE_PORTAL, 1, 1, "rfd finale enter Culinaromancer's dimension"));
    CHECK("rfd Agrith-Na-Na spawned", owned_of(AGRITH) != WORLD_NONE32);
    TRY(kill_owned(AGRITH, "rfd defeat Agrith-Na-Na"));
    CHECK("rfd Flambeed spawned", owned_of(FLAMBEED) != WORLD_NONE32);
    TRY(kill_owned(FLAMBEED, "rfd defeat Flambeed"));
    CHECK("rfd Karamel spawned", owned_of(KARAMEL) != WORLD_NONE32);
    TRY(kill_owned(KARAMEL, "rfd defeat Karamel"));
    CHECK("rfd Dessourt spawned", owned_of(DESSOURT) != WORLD_NONE32);
    TRY(kill_owned(DESSOURT, "rfd defeat Dessourt"));
    CHECK("rfd Gelatinnoth Mother spawned", owned_of(GELATINNOTH) != WORLD_NONE32);
    TRY(kill_owned(GELATINNOTH, "rfd defeat Gelatinnoth Mother"));
    CHECK("rfd Culinaromancer spawned", owned_of(CULINAROMANCER) != WORLD_NONE32);
    TRY(kill_owned(CULINAROMANCER, "rfd defeat Culinaromancer"));

    check_done("rfd finale", OSRS_QUEST_SUBQUEST_RFD_FINALE, &s_fin);
    CHECK("rfd parent quest_recipefordisaster done + total 10 QP gained",
          osrs_quest_status(ag()->quest, OSRS_QUEST_RECIPEFORDISASTER) == OSRS_QUEST_DONE &&
              osrs_quest_points(ag()->quest) == qp0 + 10u &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_BARROWS_GLOVES));

    uint32_t slay0 = ag()->p.xp_tenths[OSRS_SKILL_SLAYER];
    TRY(held_op("hundred_rewardlamp", 1, "rfd rub 20k XP Antique lamp"));
    TRY(choose("Slayer (20,000 XP)"));
    CHECK("rfd Antique lamp granted 20,000 Slayer XP", ag()->p.xp_tenths[OSRS_SKILL_SLAYER] == slay0 + 200000u);

    give("coins", 130000);
    TRY(op_loc(LOC_CHEST, 5, 1, "rfd open Culinaromancer's Chest Buy-items"));
    TRY(choose("Barrows gloves (130,000 gp)"));
    CHECK("rfd Barrows gloves purchased (id 7462)", slot_of(7462) >= 0);
    TRY(equip("hundred_gauntlets_level_10", 1));
    CHECK("rfd Barrows gloves worn", ag()->worn.obj[OSRS_WEARPOS_HANDS] == 7462);
    return 1;
}

static int mournings_end_part_i(void) {
    enum {
        Q = OSRS_QUEST_MOURNINGSENDPART1,
        ISLWYN = 890, ELUNED = 1116, ARIANWYN = 5292, OVERPASS_MOURNER = 9233,
        TEGID = 4766, ORONWEN = 1478, ESSYLLT = 9235, ELENA = 2011,
        SHEEP_RED = 6179, SHEEP_GREEN = 6180, SHEEP_BLUE = 6181, SHEEP_YELLOW = 6182,
        LOC_TREE = 8742, LOC_HQ_DOOR = 2036, LOC_TRAPDOOR = 8783, LOC_LADDER = 8785,
        LOC_GNOME_RACK = 8794, LOC_APPLE_PILE = 8809, LOC_FOOD_SACK = 37330,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);

    static const int prereqs[] = {
        OSRS_QUEST_ROVINGELVES, OSRS_QUEST_BIGCHOMPYBIRDHUNTING, OSRS_QUEST_SHEEPHERDER,
        OSRS_QUEST_PLAGUECITY, OSRS_QUEST_BIOHAZARD,
    };
    for (size_t i = 0; i < sizeof(prereqs) / sizeof(prereqs[0]); i++)
        osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[prereqs[i]].progress, OSRS_QUEST_DEFS[prereqs[i]].endstate);
    for (uint32_t i = 0; i < OSRS_QUEST_MULTI_COUNT; i++) {
        if (OSRS_QUEST_MULTIS[i].kind == OSRS_QUEST_MULTI_NPC &&
            (OSRS_QUEST_MULTIS[i].base == ELENA || OSRS_QUEST_MULTIS[i].base == ISLWYN || OSRS_QUEST_MULTIS[i].base == ELUNED))
            osrs_quest_var_set(ag()->quest, OSRS_QUEST_VAR_REFS[OSRS_QUEST_MULTIS[i].var], 1);
    }
    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 50);

    /* Start with Islwyn -> Lletya tree -> Arianwyn. */
    TRY(talk(ISLWYN, "mep1 start at Islwyn"));
    TRY(choose("Take me to Arianwyn in Lletya."));
    TRY(choose("Yes."));
    CHECK("mep1 started (stage 2)", var_is(Q, 2));

    world_agent_place(W, A, 2304, 3194, 0);
    step();
    TRY(op_loc(LOC_TREE, 1, 0, "mep1 pass Lletya tree"));
    CHECK("mep1 passed into Lletya", ag()->p.x == 2306 && ag()->p.y == 3194);

    TRY(talk(ARIANWYN, "mep1 talk to Arianwyn in Lletya"));
    CHECK("mep1 stage 3 (infiltrate Mourners)", var_is(Q, 3));

    /* Kill Arandar Mourner -> clean top with Tegid's soap -> sew trousers at Oronwen. */
    TRY(kill_npc(OVERPASS_MOURNER, "mep1 kill Arandar Mourner"));
    CHECK("mep1 got bloody top, ripped legs, boots, gloves, cloak, letter",
          slot_of(obj("mourning_bloody_mourner_top")) >= 0 && slot_of(obj("mourning_ripped_mourner_legs")) >= 0 &&
              slot_of(obj("mourning_mourner_boots")) >= 0 && slot_of(obj("mourning_mourner_gloves")) >= 0 &&
              slot_of(obj("mourning_mourner_cloak")) >= 0 && slot_of(obj("mourning_mourner_message")) >= 0);
    TRY(held_op("mourning_mourner_message", 1, "mep1 read Mourner letter"));

    TRY(talk(TEGID, "mep1 get soap from Tegid"));
    CHECK("mep1 got Tegid's soap", slot_of(obj("mourning_soap")) >= 0);
    give("bucket_water", 1);
    TRY(use_held("mourning_soap", "mourning_bloody_mourner_top", "mep1 wash bloody top"));
    CHECK("mep1 washed Mourner top", slot_of(obj("mourning_mourner_top")) >= 0);

    give("fur", 1);
    give("silk", 2);
    TRY(talk(ORONWEN, "mep1 repair trousers at Oronwen"));
    CHECK("mep1 repaired Mourner trousers", slot_of(obj("mourning_mourner_legs")) >= 0);

    /* Wear full Mourner outfit -> enter Mourner HQ basement -> talk to Essyllt -> fix toad launcher. */
    give("gasmask", 1);
    TRY(equip("gasmask", 1));
    TRY(equip("mourning_mourner_top", 1));
    TRY(equip("mourning_mourner_legs", 1));
    TRY(equip("mourning_mourner_boots", 1));
    TRY(equip("mourning_mourner_gloves", 1));
    TRY(equip("mourning_mourner_cloak", 1));

    TRY(op_loc(LOC_HQ_DOOR, 1, 1, "mep1 enter Mourner HQ"));
    TRY(op_loc(LOC_TRAPDOOR, 1, 1, "mep1 descend HQ trapdoor"));
    CHECK("mep1 in Mourner HQ basement", ag()->p.x == 2034 && ag()->p.y == 4636);

    TRY(talk(ESSYLLT, "mep1 report to Essyllt"));
    CHECK("mep1 stage 4 + broken device + tarnished key",
          var_is(Q, 4) && slot_of(obj("mourning_paint_gun_broken")) >= 0 && slot_of(obj("mourning_gnome_key")) >= 0);

    TRY(op_loc(LOC_GNOME_RACK, 1, 1, "mep1 repair device at captive gnome"));
    CHECK("mep1 got Fixed device", slot_of(obj("mourning_paint_gun")) >= 0);
    TRY(op_loc(LOC_LADDER, 1, 1, "mep1 climb back up HQ ladder"));

    /* Dye bellows -> inflate 4 toads -> load fixed device -> dye all 4 Ardougne sheep herds. */
    static const struct { const char *dye, *bellows, *toad; uint16_t sheep; } herds[4] = {
        {"reddye", "mourning_ogre_bellows_red", "mourning_bloated_toad_red", SHEEP_RED},
        {"greendye", "mourning_ogre_bellows_green", "mourning_bloated_toad_green", SHEEP_GREEN},
        {"bluedye", "mourning_ogre_bellows_blue", "mourning_bloated_toad_blue", SHEEP_BLUE},
        {"yellowdye", "mourning_ogre_bellows_yellow", "mourning_bloated_toad_yellow", SHEEP_YELLOW},
    };
    give("empty_ogre_bellows", 1);
    for (int k = 0; k < 4; k++) {
        give(herds[k].dye, 1);
        give("swamp_toad", 1);
        TRY(use_held(herds[k].dye, "empty_ogre_bellows", "mep1 dye bellows"));
        TRY(use_held(herds[k].bellows, "swamp_toad", "mep1 inflate dyed toad"));
        TRY(use_held(herds[k].toad, "mourning_paint_gun", "mep1 load toad launcher"));
        TRY(click_npc(herds[k].sheep, 0, slot_of(obj("mourning_paint_gun")), "mep1 shoot sheep herd"));
    }

    TRY(talk(ESSYLLT, "mep1 report dyed sheep to Essyllt"));
    CHECK("mep1 stage 5", var_is(Q, 5));
    TRY(talk(ARIANWYN, "mep1 report to Arianwyn"));
    CHECK("mep1 stage 6 (poison food)", var_is(Q, 6));

    /* Elena sieve + rotten apple toxin -> poison Mourner HQ food sacks -> complete at Arianwyn. */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk(ELENA, "mep1 get sieve from Elena"));
    CHECK("mep1 got sieve", slot_of(obj("mourning_sieve")) >= 0);
    TRY(op_loc(LOC_APPLE_PILE, 1, 1, "mep1 take rotten apple"));
    give("regicide_barrel_empty", 1);
    give("regicide_barrel_naphtha", 1);
    TRY(use_held("rottenapples", "regicide_barrel_empty", "mep1 mash rotten apples"));
    TRY(use_held("regicide_barrel_naphtha", "mourning_applebarrel_mush", "mep1 add naphtha"));
    TRY(use_held("mourning_sieve", "mourning_applebarrel_naphtha_mush", "mep1 sieve toxic powder"));
    CHECK("mep1 got toxic powder", slot_of(obj("mourning_apple_toxin")) >= 0);

    TRY(use_on_loc("mourning_apple_toxin", LOC_FOOD_SACK, 0, 1, "mep1 poison Mourner food sacks"));
    CHECK("mep1 food sacks poisoned (stage 7)", var_is(Q, 7));

    Snapshot before = snap(Q);
    TRY(talk(ARIANWYN, "mep1 complete at Arianwyn"));
    check_done("mourning's end part i", Q, &before);
    CHECK("mep1 teleport crystal + Lletya unlock granted",
          slot_of(obj("mourning_teleport_crystal_4")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_LLETYA_ACCESS));
    TRY(held_op("mourning_teleport_crystal_4", 1, "mep1 teleport crystal to Lletya"));
    CHECK("mep1 teleported to Lletya (3 charges left)",
          ag()->p.x == 2330 && ag()->p.y == 3171 && slot_of(obj("mourning_teleport_crystal_3")) >= 0);
    return 1;
}

static int mournings_end_part_ii(void) {
    enum {
        Q = OSRS_QUEST_MOURNINGSENDPART2,
        ARIANWYN = 5292, ELUNED = 1116, THORGEL = 6184,
        LOC_DESK = 37336, LOC_DARK_DOOR = 8789, LOC_DISPENSER = 9748,
        LOC_PILLAR = 9973, LOC_LIGHT_DOOR = 9788, LOC_OBSIDIAN = 9750, LOC_DEATH_ALTAR = 34770,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);

    /* Start at Arianwyn -> Essyllt's desk key -> enter Temple of Light. */
    TRY(talk(ARIANWYN, "mep2 start at Arianwyn"));
    TRY(choose("Yes."));
    CHECK("mep2 started (stage 10)", var_is(Q, 10));

    TRY(op_loc(LOC_DESK, 1, 1, "mep2 search Essyllt's desk"));
    CHECK("mep2 got excavation key + notes (stage 20)",
          var_is(Q, 20) && slot_of(obj("mourning_excavation_key")) >= 0 && slot_of(obj("mourning_notes")) >= 0);
    TRY(held_op("mourning_notes", 1, "mep2 read scrawled notes"));

    TRY(op_loc(LOC_DARK_DOOR, 1, 1, "mep2 enter Temple of Light"));
    CHECK("mep2 entered Temple of Light", ag()->p.x == 1882 && ag()->p.y == 4639);

    /* Pull Crystal Dispenser -> solve Mirror & Crystal Light Puzzle -> open Death Altar light door. */
    TRY(op_loc(LOC_DISPENSER, 1, 1, "mep2 collect mirrors and crystals"));
    CHECK("mep2 got mirrors and crystals",
          slot_of(obj("mourning_mirror")) >= 0 && slot_of(obj("mourning_fractured_crystal_1")) >= 0);

    TRY(op_loc(LOC_PILLAR, 1, 1, "mep2 align Yellow beam"));
    TRY(choose("Rotate mirror & align Yellow crystal"));
    TRY(op_loc(LOC_PILLAR, 1, 1, "mep2 align Cyan beam"));
    TRY(choose("Rotate mirror & align Cyan crystal"));
    TRY(op_loc(LOC_PILLAR, 1, 1, "mep2 align Fractured & Blue Death Altar beam"));
    TRY(choose("Insert Fractured & Blue crystals for Death Altar beam"));
    CHECK("mep2 Light Puzzle solved (stage 30)", var_is(Q, 30));

    /* Chip Blackened crystal -> pass illuminated White light door -> Thorgel 50-item list -> Death Talisman. */
    TRY(op_loc(LOC_OBSIDIAN, 1, 1, "mep2 chip Blackened crystal"));
    CHECK("mep2 got Blackened crystal (stage 40)", var_is(Q, 40) && slot_of(obj("mourning_crystal_sample")) >= 0);

    TRY(op_loc(LOC_LIGHT_DOOR, 1, 1, "mep2 pass white light door"));
    CHECK("mep2 entered Death Altar chamber", ag()->p.x == 1862 && ag()->p.y == 4639);

    TRY(talk(THORGEL, "mep2 get Thorgel's 50-item list"));
    CHECK("mep2 got Thorgel's list", slot_of(obj("mourning_deathalter_list")) >= 0);
    TRY(held_op("mourning_deathalter_list", 1, "mep2 read Thorgel's list"));

    give("rope", 1);
    give("bucket_water", 1);
    give("spade", 1);
    give("hammer", 1);
    give("chisel", 1);
    give("tinderbox", 1);
    TRY(talk(THORGEL, "mep2 trade supplies for Death Talisman"));
    CHECK("mep2 received Death Talisman", slot_of(obj("death_talisman")) >= 0);

    /* Eluned chants Newly made crystal -> charge at Death Altar -> restore central crystal -> complete at Arianwyn. */
    TRY(talk(ELUNED, "mep2 Eluned chants fresh crystal"));
    CHECK("mep2 got Newly made crystal", slot_of(obj("mourning_crystal_new_sample")) >= 0);

    TRY(talk(THORGEL, "mep2 enter Death Altar via Thorgel"));
    TRY(choose("Enter the Death Altar."));
    CHECK("mep2 inside Death Altar", ag()->p.x == 2205 && ag()->p.y == 4838);

    TRY(use_on_loc("mourning_crystal_new_sample", LOC_DEATH_ALTAR, 0, 1, "mep2 charge crystal at Death Altar"));
    CHECK("mep2 crystal charged", slot_of(obj("mourning_crystal_new_powered")) >= 0);

    TRY(use_on_loc("mourning_crystal_new_powered", LOC_OBSIDIAN, 0, 1, "mep2 restore Temple of Light crystal"));
    CHECK("mep2 Temple of Light sealed (stage 50)", var_is(Q, 50));

    Snapshot before = snap(Q);
    TRY(talk(ARIANWYN, "mep2 complete at Arianwyn"));
    check_done("mourning's end part ii", Q, &before);
    CHECK("mep2 Crystal trinket + Death Altar & Dark Beasts unlocks",
          slot_of(obj("mourning_crystal_trinket")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DEATH_ALTAR) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DARK_BEASTS));
    return 1;
}

static int song_of_the_elves(void) {
    enum {
        Q = OSRS_QUEST_SONGOFTHEELVES,
        EDMOND = 6204, ELENA_PRISON = 1150, LATHAS = 9228, ARIANWYN = 5292,
        ELENA_LLETYA = 3206, ARIANWYN_WF = 4536, BAXTORIAN_WF = 4009, BAXTORIAN_LLETYA = 4007,
        TRAHAEARN = 4538, AMLODD = 4541, CRWYS = 4545, HEFIN = 4548, ITHELL = 9234, MEILYR = 8912,
        ESSYLLT_COMBAT = 8950, BAXTORIAN_UPASS = 8809, SEREN = 8917, SEREN_HEALER = 8921, BAXTORIAN_GATES = 4254,
        LOC_LIB_DISP = 35076, LOC_LIB_PILLAR = 35082, LOC_LIB_EXIT = 35075, LOC_SINGING_BOWL = 36552,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);

    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_MAKINGHISTORY].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_MAKINGHISTORY].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_DRUIDICRITUAL].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_DRUIDICRITUAL].endstate);
    static const OsrsSkill req_skills[8] = {
        OSRS_SKILL_AGILITY, OSRS_SKILL_CONSTRUCTION, OSRS_SKILL_FARMING, OSRS_SKILL_HERBLORE,
        OSRS_SKILL_HUNTER, OSRS_SKILL_MINING, OSRS_SKILL_SMITHING, OSRS_SKILL_WOODCUTTING,
    };
    for (int i = 0; i < 8; i++) world_skill_set_level(&ag()->p, req_skills[i], 70);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SMITHING, 82);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 82);
    world_skill_set_level(&ag()->p, OSRS_SKILL_RANGED, 80);
    world_skill_set_level(&ag()->p, OSRS_SKILL_DEFENCE, 75);
    world_skill_set_level(&ag()->p, OSRS_SKILL_ATTACK, 80);

    /* Act 1: Edmond -> Castle Prison Elena -> Overthrow King Lathas. */
    TRY(talk(EDMOND, "sote start at Edmond"));
    TRY(choose("Yes, I'll save Elena and stop Lathas!"));
    CHECK("sote started (stage 10)", var_is(Q, 10));

    TRY(talk(ELENA_PRISON, "sote rescue Elena from prison"));
    CHECK("sote Elena freed (stage 32)", var_is(Q, 32));

    TRY(talk(LATHAS, "sote confront King Lathas"));
    CHECK("sote Lathas overthrown (stage 56)", var_is(Q, 56));

    /* Act 2: Lletya Arianwyn + Elena -> Awaken Lord Baxtorian (Clan Cadarn). */
    TRY(talk(ARIANWYN, "sote report to Arianwyn in Lletya"));
    CHECK("sote stage 60", var_is(Q, 60));

    TRY(talk(ELENA_LLETYA, "sote get Baxtorian's notes from Elena"));
    CHECK("sote got Baxtorian's notes (stage 66)", var_is(Q, 66) && slot_of(obj("sote_baxtorian_book")) >= 0);
    TRY(held_op("sote_baxtorian_book", 1, "sote read Baxtorian's notes"));

    TRY(talk(ARIANWYN_WF, "sote awaken Baxtorian at Waterfall Dungeon"));
    CHECK("sote Baxtorian awakened (stage 70)", var_is(Q, 70));

    TRY(talk(BAXTORIAN_WF, "sote speak to Lord Baxtorian"));
    CHECK("sote Clan Cadarn united (stage 74)", var_is(Q, 74));

    /* Act 3: Reunite the remaining Elven Clans (Trahaearn, Amlodd, Crwys, Hefin, Ithell, Meilyr, Iorwerth). */
    give("hammer", 1);
    give("steel_bar", 1);
    TRY(click_npc(TRAHAEARN, 1, -1, "sote awaken Lady Trahaearn"));
    TRY(talk(AMLODD, "sote recruit Lord Amlodd"));
    TRY(click_npc(CRWYS, 1, -1, "sote recruit Lord Crwys"));
    TRY(talk(HEFIN, "sote recruit Lady Hefin"));
    give("plank_oak", 1);
    give("poh_saw", 1);
    TRY(talk(ITHELL, "sote recruit Lady Ithell"));
    TRY(talk(MEILYR, "sote recruit Lady Meilyr"));

    TRY(talk(BAXTORIAN_LLETYA, "sote report all 8 clans united to Baxtorian"));
    CHECK("sote all 8 clans united (stage 124)", var_is(Q, 124));

    /* Act 4: Grand Library Light Puzzle. */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(LOC_LIB_DISP, 1, 1, "sote collect Grand Library mirrors"));
    CHECK("sote got library mirror and fractured crystal",
          slot_of(obj("sote_mirror")) >= 0 && slot_of(obj("sote_crystal_fractured")) >= 0);

    TRY(op_loc(LOC_LIB_PILLAR, 1, 1, "sote library beam 1"));
    TRY(choose("Align beam 1 (Cadarn & Crwys seals)"));
    TRY(op_loc(LOC_LIB_PILLAR, 1, 1, "sote library beam 2"));
    TRY(choose("Align beam 2 (Amlodd, Hefin, Trahaearn, Ithell & Meilyr seals)"));
    TRY(op_loc(LOC_LIB_PILLAR, 1, 1, "sote library beam 3"));
    TRY(choose("Split final beam with Fractured crystal (Iorwerth seal)"));
    CHECK("sote Grand Library solved (stage 150)", var_is(Q, 150));
    TRY(op_loc(LOC_LIB_EXIT, 1, 1, "sote exit Grand Library"));

    /* Act 5: Battle of Prifddinas (Essyllt + Fragment of Seren with pillar/healer/99%-HP nuke!). */
    TRY(talk(BAXTORIAN_LLETYA, "sote begin Battle of Prifddinas"));
    TRY(choose("I am ready — to battle!"));
    CHECK("sote Essyllt spawned (stage 160)", var_is(Q, 160) && owned_of(ESSYLLT_COMBAT) != WORLD_NONE32);

    TRY(kill_owned(ESSYLLT_COMBAT, "sote defeat Essyllt"));
    CHECK("sote Essyllt defeated (stage 175)", var_is(Q, 175));

    TRY(talk(BAXTORIAN_UPASS, "sote enter Seren's Sanctum"));
    TRY(choose("Face the Fragment of Seren!"));
    uint32_t seren_i = owned_of(SEREN);
    CHECK("sote Fragment of Seren spawned in Sanctum", seren_i != WORLD_NONE32 && ag()->p.x == 3294 && ag()->p.y == 5912);

    /* Trigger Fragment of Seren special rotation: illusions -> healing whirlwind -> 99%-HP nuke! */
    ag()->c.prayers_on = 1u << PRAYER_PROTECT_MAGIC;
    ag()->p.current[OSRS_SKILL_PRAYER] = 99;
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
    world_quest_hit(W, A, seren_i, ATTACK_STYLE_MAGIC, 0);
    step();
    world_quest_hit(W, A, seren_i, ATTACK_STYLE_MAGIC, 0);
    step();
    CHECK("sote Seren summoned healing Crystal Whirlwind", owned_of(SEREN_HEALER) != WORLD_NONE32);
    TRY(kill_owned(SEREN_HEALER, "sote shatter Crystal Whirlwind"));
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
    world_quest_hit(W, A, seren_i, ATTACK_STYLE_MAGIC, 0);
    int saw_nuke = 0;
    for (int t = 0; t < 8; t++) {
        step();
        if (ag()->p.current[OSRS_SKILL_HITPOINTS] == 1) {
            saw_nuke = 1;
            ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;
            break;
        }
    }
    CHECK("sote Seren 99%-HP nuke reduced HP to 1", saw_nuke);
    ag()->c.prayers_on = 0;
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;

    TRY(kill_owned(SEREN, "sote defeat Fragment of Seren"));
    CHECK("sote Fragment of Seren defeated (stage 190, outside Prifddinas)",
          var_is(Q, 190) && ag()->p.x == 2240 && ag()->p.y == 3263);

    /* Finale: Restore Prifddinas + verify all 4 unlocks + Singing Bowl (Crystal armour, Bowfa, Saeldor). */
    Snapshot before = snap(Q);
    TRY(talk(BAXTORIAN_GATES, "sote complete at Lord Baxtorian"));
    check_done("song of the elves", Q, &before);
    CHECK("sote Prifddinas, Singing Bowl, Zalcano, Gauntlet unlocked",
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_PRIFDDINAS) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_SINGING_BOWL) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ZALCANO) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_THE_GAUNTLET));

    /* Post-quest: Teleport crystal -> Prifddinas, Singing Bowl Crystal armour + Bowfa (c) + Saeldor! */
    osrs_obj_inv_clear(&ag()->inv);
    give("mourning_teleport_crystal_4", 1);
    TRY(held_op("mourning_teleport_crystal_4", 2, "sote teleport crystal to Prifddinas"));
    CHECK("sote teleported into Prifddinas", ag()->p.x == 3264 && ag()->p.y == 6066);

    give("prif_armour_seed", 6);
    give("prif_weapon_seed_enhanced", 2);
    give("prif_crystal_shard", 2500);
    TRY(op_loc(LOC_SINGING_BOWL, 1, 1, "sote sing Crystal helm"));
    TRY(choose("Crystal helm (1 armour seed, 50 shards)"));
    TRY(op_loc(LOC_SINGING_BOWL, 1, 1, "sote sing Crystal body"));
    TRY(choose("Crystal body (3 armour seeds, 150 shards)"));
    TRY(op_loc(LOC_SINGING_BOWL, 1, 1, "sote sing Crystal legs"));
    TRY(choose("Crystal legs (2 armour seeds, 100 shards)"));
    TRY(op_loc(LOC_SINGING_BOWL, 1, 1, "sote sing Bow of Faerdhinen"));
    TRY(choose("Bow of Faerdhinen / Corrupted"));
    TRY(choose("Sing Bow of Faerdhinen (1 enhanced seed, 100 shards)"));
    TRY(op_loc(LOC_SINGING_BOWL, 1, 1, "sote corrupt Bow of Faerdhinen"));
    TRY(choose("Bow of Faerdhinen / Corrupted"));
    TRY(choose("Corrupt Bow of Faerdhinen (2,000 shards)"));
    TRY(op_loc(LOC_SINGING_BOWL, 1, 1, "sote sing Blade of Saeldor"));
    TRY(choose("Blade of Saeldor / Corrupted"));
    TRY(choose("Sing Blade of Saeldor (1 enhanced seed, 100 shards)"));
    CHECK("sote Crystal armour + Bowfa (c) + Blade of Saeldor crafted",
          slot_of(obj("crystal_helmet")) >= 0 && slot_of(obj("crystal_chestplate")) >= 0 &&
              slot_of(obj("crystal_platelegs")) >= 0 && slot_of(obj("bow_of_faerdhinen_infinite")) >= 0 &&
              slot_of(obj("blade_of_saeldor")) >= 0);
    TRY(equip("crystal_helmet", 1));
    TRY(equip("bow_of_faerdhinen_infinite", 1));
    CHECK("sote Crystal helm and Bowfa (c) worn",
          ag()->worn.obj[OSRS_WEARPOS_HAT] == obj("crystal_helmet") &&
              ag()->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == obj("bow_of_faerdhinen_infinite"));
    return 1;
}

static int darkness_of_hallowvale(void) {
    enum {
        Q = OSRS_QUEST_DARKNESSOFHALLOWVALE,
        VELIAF_BURGH = 8277, OLD_MAN_RAL = 3772, VERTIDA = 3773,
        SAFALAAN_CASTLE = 6159, SARIUS = 6161, SAFALAAN_BASECAMP = 6160, KING_ROALD = 5215,
        BOAT_BROKEN = 12944, CHUTE_BROKEN = 12947, BOAT_WATER = 12945,
        HIDEOUT_SYMBOL = 18146, HIDEOUT_RUG = 18120, PAPYRUS_CRATE = 17987,
        PAINTING = 18126, TAPESTRY = 18125, VAMP_STATUE = 18127,
        LAB_STAIRS_DN = 18049, RUNE_CASE = 18052,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_INAIDOFTHEMYREQUE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_INAIDOFTHEMYREQUE].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_STRENGTH, 40);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MAGIC, 33);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 32);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 30);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 30);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MINING, 20);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CONSTRUCTION, 5);

    /* Act 1: Veliaf Hurtz -> repair Burgh de Rott boat & chute -> sail to Meiyerditch. */
    TRY(talk(VELIAF_BURGH, "doh start at Veliaf Hurtz"));
    TRY(choose("Yes, I'll travel to Meiyerditch and find the Myreque."));
    CHECK("doh started (stage 10)", var_is(Q, 10));

    give("hammer", 1);
    give("woodplank", 2);
    give("swamppaste", 1);
    give("nails", 10);
    TRY(op_loc(BOAT_BROKEN, 1, 1, "doh repair broken boat"));
    TRY(op_loc(CHUTE_BROKEN, 1, 1, "doh repair boat chute"));
    TRY(op_loc(BOAT_BROKEN, 1, 1, "doh push boat into water"));
    CHECK("doh boat launched (stage 30)", var_is(Q, 30));
    TRY(op_loc(BOAT_WATER, 1, 1, "doh board boat to Meiyerditch"));
    CHECK("doh sailed to Meiyerditch dock", ag()->p.x == 3604 && ag()->p.y == 3158);

    /* Act 2: Old Man Ral -> Meiyerditch hideout -> Vertida Sefalatis. */
    TRY(talk(OLD_MAN_RAL, "doh speak to Old Man Ral"));
    CHECK("doh Old Man Ral (stage 60)", var_is(Q, 60));

    TRY(op_loc(HIDEOUT_SYMBOL, 1, 1, "doh press hidden sickle symbol"));
    TRY(op_loc(HIDEOUT_RUG, 1, 1, "doh open lumpy rug trapdoor"));
    TRY(op_loc(HIDEOUT_RUG, 1, 1, "doh descend into Meiyerditch basecamp"));
    CHECK("doh inside Meiyerditch basecamp", ag()->p.x == 3627 && ag()->p.y == 9646);

    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(PAPYRUS_CRATE, 1, 1, "doh search papyrus crate"));
    CHECK("doh got charcoal and papyrus", slot_of(obj("charcoal")) >= 0 && slot_of(obj("papyrus")) >= 0);

    TRY(talk(VERTIDA, "doh speak to Vertida Sefalatis"));
    CHECK("doh Vertida sent to Safalaan (stage 110)", var_is(Q, 110));

    /* Act 3: Safalaan + Sarius Guile + 3 Castle Drakan sketches. */
    TRY(talk(SAFALAAN_CASTLE, "doh meet Safalaan outside Castle Drakan"));
    CHECK("doh Safalaan castle brief (stage 140)", var_is(Q, 140));
    TRY(talk(SARIUS, "doh speak to Sarius Guile"));
    CHECK("doh got Sarius message", slot_of(obj("myq3_sarius_message")) >= 0);

    TRY(use_held("charcoal", "papyrus", "doh castle sketch 1"));
    TRY(use_held("charcoal", "papyrus", "doh castle sketch 2"));
    TRY(use_held("charcoal", "papyrus", "doh castle sketch 3"));
    CHECK("doh completed all 3 Castle Drakan sketches",
          slot_of(obj("myq3_castle_sketch_1")) >= 0 &&
              slot_of(obj("myq3_castle_sketch_2")) >= 0 &&
              slot_of(obj("myq3_castle_sketch_3")) >= 0);

    TRY(talk(SAFALAAN_CASTLE, "doh give sketches to Safalaan"));
    CHECK("doh sketches accepted (stage 180)", var_is(Q, 180));

    /* Act 4: Secret Laboratory & Lowerniel / Vanstrom confrontation. */
    give("knife", 1);
    TRY(op_loc(PAINTING, 1, 1, "doh slash portrait"));
    TRY(op_loc(PAINTING, 1, 1, "doh take Large ornate key"));
    CHECK("doh got Large ornate key", slot_of(obj("myq3_lab_ornate_key")) >= 0);
    TRY(use_on_loc("knife", TAPESTRY, 0, 1, "doh slash tapestry"));
    TRY(op_loc(TAPESTRY, 1, 1, "doh walk through tapestry"));
    TRY(use_on_loc("myq3_lab_ornate_key", VAMP_STATUE, 0, 1, "doh unlock vampyre statue"));
    TRY(op_loc(LAB_STAIRS_DN, 1, 1, "doh descend into secret lab"));
    CHECK("doh inside secret lab", ag()->p.x == 3625 && ag()->p.y == 9692);
    TRY(op_loc(RUNE_CASE, 1, 1, "doh recover Haemalchemy vol 1"));
    CHECK("doh got Haemalchemy vol 1 (stage 220)",
          var_is(Q, 220) && slot_of(obj("myq3_haemalchemy_vol_1")) >= 0);

    TRY(talk(SAFALAAN_BASECAMP, "doh Lowerniel/Vanstrom confrontation at Safalaan"));
    CHECK("doh got sealed message for King Roald (stage 290)",
          var_is(Q, 290) && slot_of(obj("myq3_safalaan_message")) >= 0);

    /* Act 5: King Roald -> Veliaf completion -> Tome of Experience (3x 2k XP). */
    TRY(talk(KING_ROALD, "doh deliver sealed message to King Roald"));
    CHECK("doh King Roald refused (stage 300)", var_is(Q, 300));

    Snapshot before = snap(Q);
    TRY(talk(VELIAF_BURGH, "doh complete at Veliaf Hurtz"));
    check_done("darkness of hallowvale", Q, &before);
    CHECK("doh Meiyerditch unlocked & Tome of Experience (3) given",
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_MEIYERDITCH) &&
              slot_of(obj("myq3_xp_tome_3")) >= 0);

    uint32_t agi0 = ag()->p.xp_tenths[OSRS_SKILL_AGILITY];
    TRY(held_op("myq3_xp_tome_3", 1, "doh read tome ch1"));
    TRY(choose("Agility"));
    TRY(held_op("myq3_xp_tome_2", 1, "doh read tome ch2"));
    TRY(choose("Agility"));
    TRY(held_op("myq3_xp_tome_1", 1, "doh read tome ch3"));
    TRY(choose("Agility"));
    CHECK("doh Tome of Experience gave 3x 2,000 Agility XP",
          ag()->p.xp_tenths[OSRS_SKILL_AGILITY] == agi0 + 60000 &&
              slot_of(obj("myq3_xp_tome_1")) < 0);
    return 1;
}

static int a_taste_of_hope(void) {
    enum {
        Q = OSRS_QUEST_TASTEOFHOPE,
        GARTH = 8206, SAFALAAN_OLD = 6160, FLAYGIAN = 8314,
        SAFALAAN_BASEMENT = 8311, ABOMINATION = 8262,
        SAFALAAN_NEW = 8312, VELIAF_BURGH = 8277, KAEL_THEATRE = 8319,
        RANIS_P1 = 8244, RANIS_P2 = 8248,
        SERAFINA_DN = 32560, HERB_BARREL = 32564, MEAT_CRATE = 32567,
        PESTLE_CRATE = 32568, VIAL_CRATE = 32566, SERAFINA_CHEST = 32572,
        NEW_HIDEOUT_TRAP = 32577, SICKLE_CRATE = 32575, CHAIN_CRATE = 32576,
        IVANDIS_COFFIN = 12802,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 48);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 45);
    world_skill_set_level(&ag()->p, OSRS_SKILL_ATTACK, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_STRENGTH, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_DEFENCE, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HERBLORE, 40);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 38);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MAGIC, 35);

    /* Act 1: Garth -> Safalaan -> Flaygian -> Serafina's house. */
    TRY(talk(GARTH, "toh start at Garth"));
    TRY(choose("Yes, I'll check on Safalaan and the Myreque."));
    CHECK("toh started (stage 10)", var_is(Q, 10));

    TRY(talk(SAFALAAN_OLD, "toh brief at Safalaan"));
    CHECK("toh stage 30", var_is(Q, 30));
    TRY(talk(FLAYGIAN, "toh get notes from Flaygian"));
    CHECK("toh stage 75 and Flaygian notes",
          var_is(Q, 75) && slot_of(obj("myq4_flaygian_notes")) >= 0);

    /* Act 2: Serafina's basement -> brew Blood potion -> Abomination. */
    TRY(op_loc(SERAFINA_DN, 1, 1, "toh descend to Serafina's basement"));
    CHECK("toh in Serafina's basement", ag()->p.x == 3594 && ag()->p.y == 9673);
    TRY(talk(SAFALAAN_BASEMENT, "toh talk Safalaan in basement"));
    CHECK("toh stage 80", var_is(Q, 80));

    TRY(op_loc(HERB_BARREL, 1, 1, "toh get mysterious herb"));
    TRY(op_loc(MEAT_CRATE, 1, 1, "toh get mysterious meat"));
    TRY(op_loc(PESTLE_CRATE, 1, 1, "toh get pestle and mortar"));
    TRY(op_loc(VIAL_CRATE, 1, 1, "toh get vial of blood"));
    TRY(op_loc(SERAFINA_CHEST, 1, 1, "toh open Serafina chest"));
    CHECK("toh got blood potion reagents & diary",
          slot_of(obj("myq4_herb")) >= 0 && slot_of(obj("myq4_meat")) >= 0 &&
              slot_of(obj("myq4_blood_vial")) >= 0 && slot_of(obj("myq4_serafina_book")) >= 0);

    TRY(use_held("pestle_and_mortar", "myq4_meat", "toh crush mysterious meat"));
    TRY(use_held("myq4_herb", "myq4_blood_vial", "toh steep herb in blood vial"));
    TRY(use_held("myq4_meat_crushed", "myq4_potion_unfinished", "toh brew Blood potion"));
    CHECK("toh brewed Blood potion", slot_of(obj("myq4_potion")) >= 0);
    TRY(held_op("myq4_serafina_book", 1, "toh read Serafina's diary"));

    TRY(talk(SAFALAAN_BASEMENT, "toh spawn Abomination"));
    CHECK("toh Abomination spawned (stage 85)",
          var_is(Q, 85) && owned_of(ABOMINATION) != WORLD_NONE32);
    TRY(kill_owned(ABOMINATION, "toh defeat Abomination"));
    CHECK("toh Abomination killed (stage 90)", var_is(Q, 90));

    TRY(talk(SAFALAAN_BASEMENT, "toh relocate to New Hideout"));
    CHECK("toh New Hideout opened (stage 110)", var_is(Q, 110));

    /* Act 3: New Hideout -> Veliaf -> Ivandis' Tomb -> forge Ivandis Flail. */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(op_loc(NEW_HIDEOUT_TRAP, 1, 1, "toh enter New Hideout"));
    CHECK("toh inside New Hideout", ag()->p.x == 3600 && ag()->p.y == 9615);
    TRY(op_loc(SICKLE_CRATE, 1, 1, "toh take Silver sickle (b)"));
    TRY(op_loc(CHAIN_CRATE, 1, 1, "toh take silver Chain"));
    TRY(talk(VELIAF_BURGH, "toh talk Veliaf for Rod of Ivandis"));
    CHECK("toh Veliaf gave Rod of Ivandis (stage 120)",
          var_is(Q, 120) && slot_of(obj("burgh_rod_command_final_10")) >= 0);

    TRY(op_loc(IVANDIS_COFFIN, 1, 1, "toh inspect Ivandis coffin"));
    CHECK("toh learned flail binding (stage 130)", var_is(Q, 130));

    give("emerald", 1);
    give("chisel", 1);
    give("cosmicrune", 1);
    TRY(use_held("emerald", "silver_sickle_blessed", "toh craft Emerald sickle (b)"));
    TRY(use_held("cosmicrune", "silver_sickle_emerald", "toh enchant Emerald sickle (b)"));
    TRY(use_held("myq4_chain", "silver_sickle_enchanted", "toh forge Ivandis flail"));
    CHECK("toh forged Ivandis flail (stage 135) & unlocked wear",
          var_is(Q, 135) && slot_of(obj("ivandis_flail")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_IVANDIS_FLAIL));

    /* Act 4: Ranis Drakan 2-phase boss fight. */
    TRY(talk(KAEL_THEATRE, "toh start Ranis Drakan fight"));
    TRY(choose("Fight Ranis Drakan!"));
    uint32_t ranis1 = owned_of(RANIS_P1);
    CHECK("toh Ranis Drakan P1 spawned in Ver Sinhaza arena (stage 140)",
          var_is(Q, 140) && ranis1 != WORLD_NONE32 && ag()->p.x == 2075 && ag()->p.y == 4888);

    CHECK("toh Ranis blocks non-flail hit",
          world_quest_hit(W, A, ranis1, ATTACK_STYLE_MELEE, 0) == 1);
    TRY(equip("ivandis_flail", 1));
    CHECK("toh Ivandis flail pierces Ranis Drakan",
          world_quest_hit(W, A, ranis1, ATTACK_STYLE_MELEE, 0) == 0);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 80;
    world_quest_hit(W, A, ranis1, ATTACK_STYLE_MELEE, 0);
    int saw_mist = 0;
    for (int t = 0; t < 6; t++) {
        step();
        if (ag()->p.current[OSRS_SKILL_HITPOINTS] < 80) {
            saw_mist = 1;
            break;
        }
    }
    CHECK("toh Ranis Drakan blood mist special dealt damage", saw_mist);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;

    TRY(kill_owned(RANIS_P1, "toh defeat Ranis Drakan P1"));
    CHECK("toh Ranis Drakan entered enraged P2", owned_of(RANIS_P2) != WORLD_NONE32);
    TRY(kill_owned(RANIS_P2, "toh defeat Ranis Drakan P2"));
    CHECK("toh Ranis Drakan defeated (stage 155)", var_is(Q, 155));

    /* Completion: Drakan's medallion + 3x 2.5k XP Tome of Experience. */
    Snapshot before = snap(Q);
    TRY(talk(SAFALAAN_NEW, "toh complete at Safalaan Hallow"));
    check_done("a taste of hope", Q, &before);
    CHECK("toh Drakan's medallion & Tome awarded",
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DRAKANS_MEDALLION) &&
              slot_of(obj("drakans_medallion")) >= 0 && slot_of(obj("myq4_xp_tome")) >= 0);

    TRY(held_op("drakans_medallion", 2, "toh teleport to Ver Sinhaza"));
    TRY(choose("Ver Sinhaza"));
    CHECK("toh Drakan's medallion teleported to Ver Sinhaza", ag()->p.x == 3649 && ag()->p.y == 3230);

    uint32_t sl0 = ag()->p.xp_tenths[OSRS_SKILL_SLAYER];
    for (int i = 0; i < 3; i++) {
        TRY(held_op("myq4_xp_tome", 1, "toh read Tome of Experience"));
        TRY(choose("Slayer"));
    }
    CHECK("toh Tome of Experience gave 3x 2,500 Slayer XP",
          ag()->p.xp_tenths[OSRS_SKILL_SLAYER] == sl0 + 75000 &&
              slot_of(obj("myq4_xp_tome")) < 0);
    return 1;
}

static int sins_of_the_father(void) {
    enum {
        Q = OSRS_QUEST_SINSOFTHEFATHER,
        VELIAF_SLEPE = 8278, HAMELN = 9507, KROY_TALK = 9824, KROY_COMBAT = 9560,
        IVAN_PAT = 1036, POLMAFI_GY = 8289, VELIAF_GY = 9518, VANESCULA_MAUS = 8291,
        DAMIEN_TALK = 9825, DAMIEN_COMBAT = 9564, VELIAF_MANOR = 1033,
        VELIAF_GY_MEET = 9520, VANSTROM_P1 = 9569, VANSTROM_P2 = 9571, BLOODVELD = 9573,
        PLAGUE_BARREL = 39515, CRYPT_DN = 32637, KROY_TABLE_1 = 39516, KROY_TABLE_2 = 39517,
        DISGUISE_CHEST = 37986, LAB_SHELF = 38017, ARB_SHELVES = 37999,
        VALVE_SOUTH = 37998, VALVE_NORTH = 37997, BLISTERWOOD_TREE = 37989,
        SEPULCHRE_IN = 38574, SEPULCHRE_OUT = 38601,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_VAMPYRESLAYER].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_VAMPYRESLAYER].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_WOODCUTTING, 62);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FLETCHING, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 56);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_ATTACK, 80);
    world_skill_set_level(&ag()->p, OSRS_SKILL_STRENGTH, 80);
    world_skill_set_level(&ag()->p, OSRS_SKILL_DEFENCE, 75);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MAGIC, 55);

    /* Act 1: Veliaf in Slepe -> Hameln -> plague barrel -> Slepe crypt Kroy + plague tables. */
    TRY(talk(VELIAF_SLEPE, "sotf start at Veliaf in Slepe"));
    TRY(choose("Yes, I'll uncover what is happening in Slepe and face Drakan!"));
    CHECK("sotf started (stage 8)", var_is(Q, 8));

    TRY(talk(HAMELN, "sotf talk Hameln the Jester"));
    TRY(op_loc(PLAGUE_BARREL, 1, 1, "sotf inspect plague barrel"));
    CHECK("sotf barrel inspected (stage 12)", var_is(Q, 12));

    TRY(op_loc(CRYPT_DN, 1, 1, "sotf descend Slepe crypt"));
    CHECK("sotf inside Slepe crypt", ag()->p.x == 3738 && ag()->p.y == 9701 && ag()->plane == 1);
    TRY(talk(KROY_TALK, "sotf confront Kroy"));
    CHECK("sotf Kroy spawned (stage 16)", var_is(Q, 16) && owned_of(KROY_COMBAT) != WORLD_NONE32);
    TRY(kill_owned(KROY_COMBAT, "sotf defeat Kroy"));
    CHECK("sotf Kroy defeated (stage 18)", var_is(Q, 18));

    TRY(op_loc(KROY_TABLE_1, 1, 1, "sotf destroy plague table 1"));
    TRY(op_loc(KROY_TABLE_2, 1, 1, "sotf destroy plague table 2"));
    CHECK("sotf both plague tables destroyed (stage 24)", var_is(Q, 24));

    /* Act 2: Rally Myreque (Ivan, Polmafi, Veliaf) & parley with Vanescula Drakan. */
    TRY(talk(VELIAF_SLEPE, "sotf report Kroy defeated to Veliaf"));
    CHECK("sotf stage 34", var_is(Q, 34));
    TRY(talk(IVAN_PAT, "sotf summon Ivan Strom at Paterdomus"));
    CHECK("sotf Ivan rallied (stage 44)", var_is(Q, 44));
    TRY(talk(POLMAFI_GY, "sotf talk Polmafi at Icyene Graveyard"));
    TRY(talk(VELIAF_GY, "sotf rally Myreque at Icyene Graveyard"));
    CHECK("sotf Vanescula parley opened (stage 48)", var_is(Q, 48));
    TRY(talk(VANESCULA_MAUS, "sotf parley with Vanescula Drakan"));
    CHECK("sotf Darkmeyer infiltration opened (stage 60)", var_is(Q, 60));

    /* Act 3: Vyre noble disguise, Haemalchemy vol 2, Arboretum Blisterwood & Blisterwood Flail. */
    TRY(op_loc(DISGUISE_CHEST, 1, 1, "sotf take Vyre noble outfit"));
    CHECK("sotf got full Vyre noble outfit",
          slot_of(obj("vyrelord_torso")) >= 0 && slot_of(obj("vyrelord_legs")) >= 0 &&
              slot_of(obj("vyrelord_shoes")) >= 0);
    TRY(op_loc(LAB_SHELF, 1, 1, "sotf search lab shelf for Haemalchemy vol 2"));
    CHECK("sotf got Haemalchemy vol 2 (stage 66)",
          var_is(Q, 66) && slot_of(obj("myq5_haemalchemy_vol_2")) >= 0);

    TRY(equip("vyrelord_torso", 1));
    TRY(equip("vyrelord_legs", 1));
    TRY(equip("vyrelord_shoes", 1));
    TRY(op_loc(ARB_SHELVES, 1, 1, "sotf search Arboretum shelves"));
    CHECK("sotf got Arboretum note (stage 74)",
          var_is(Q, 74) && slot_of(obj("myq5_arboretum_note")) >= 0);
    TRY(op_loc(VALVE_SOUTH, 1, 1, "sotf turn south Arboretum valve"));
    TRY(op_loc(VALVE_NORTH, 1, 1, "sotf turn north Arboretum valve"));
    CHECK("sotf Arboretum puzzle solved (stage 78)", var_is(Q, 78));

    give("rune_axe", 1);
    TRY(op_loc(BLISTERWOOD_TREE, 1, 1, "sotf chop Blisterwood tree"));
    CHECK("sotf chopped Blisterwood logs (stage 80)",
          var_is(Q, 80) && slot_of(obj("blisterwood_logs")) >= 0);

    give("silver_sickle_blessed", 1);
    give("ruby", 1);
    give("chisel", 1);
    give("cosmicrune", 1);
    give("knife", 1);
    give("ivandis_flail", 1);
    TRY(use_held("ruby", "silver_sickle_blessed", "sotf craft Ruby sickle (b)"));
    TRY(use_held("cosmicrune", "silver_sickle_ruby", "sotf enchant Ruby sickle (b)"));
    TRY(use_held("knife", "blisterwood_logs", "sotf fletch Blisterwood sickle"));
    TRY(use_held("blisterwood_sickle", "ivandis_flail", "sotf forge Blisterwood flail"));
    CHECK("sotf forged Blisterwood flail (stage 82) & unlocked wear",
          var_is(Q, 82) && slot_of(obj("blisterwood_flail")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_BLISTERWOOD_FLAIL));

    /* Act 4: Damien Leucurte boss fight in Slepe Manor. */
    TRY(equip("blisterwood_flail", 1));
    TRY(talk(DAMIEN_TALK, "sotf confront Damien Leucurte"));
    CHECK("sotf Damien spawned (stage 84)", var_is(Q, 84) && owned_of(DAMIEN_COMBAT) != WORLD_NONE32);
    TRY(kill_owned(DAMIEN_COMBAT, "sotf defeat Damien Leucurte"));
    CHECK("sotf Damien defeated (stage 86)", var_is(Q, 86));
    TRY(talk(VELIAF_MANOR, "sotf talk Veliaf in Slepe Manor"));
    CHECK("sotf graveyard ambush stage 120", var_is(Q, 120));

    /* Act 5: Vanstrom Klause 2-phase final boss (Darkness, Acidic Bloodveld, Blood Orb, Lightning!). */
    TRY(talk(VELIAF_GY_MEET, "sotf start Vanstrom Klause fight"));
    TRY(choose("Confront Vanstrom Klause!"));
    uint32_t vs1 = owned_of(VANSTROM_P1);
    CHECK("sotf Vanstrom Klause P1 spawned (stage 124)", var_is(Q, 124) && vs1 != WORLD_NONE32);

    TRY(equip("blisterwood_flail", 0));
    CHECK("sotf Vanstrom blocks hits without Blisterwood flail",
          world_quest_hit(W, A, vs1, ATTACK_STYLE_MELEE, 0) == 1);
    TRY(equip("blisterwood_flail", 1));

    /* Spec 0: Darkness gaze. */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 90;
    CHECK("sotf Blisterwood flail hits Vanstrom P1",
          world_quest_hit(W, A, vs1, ATTACK_STYLE_MELEE, 0) == 0);
    int saw_darkness = 0;
    for (int t = 0; t < 6; t++) {
        step();
        if (ag()->p.current[OSRS_SKILL_HITPOINTS] < 90) {
            saw_darkness = 1;
            break;
        }
    }
    CHECK("sotf Vanstrom Darkness gaze landed", saw_darkness);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;

    /* Spec 1: Acidic Bloodveld. */
    world_quest_hit(W, A, vs1, ATTACK_STYLE_MELEE, 0);
    step();
    CHECK("sotf Vanstrom summoned Acidic Bloodveld", owned_of(BLOODVELD) != WORLD_NONE32);
    TRY(kill_owned(BLOODVELD, "sotf destroy Acidic Bloodveld"));

    /* Spec 2: Blood Orb. */
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 90;
    world_quest_hit(W, A, vs1, ATTACK_STYLE_MELEE, 0);
    int saw_orb = 0;
    for (int t = 0; t < 6; t++) {
        step();
        if (ag()->p.current[OSRS_SKILL_HITPOINTS] < 90) {
            saw_orb = 1;
            break;
        }
    }
    CHECK("sotf Vanstrom Blood Orb landed", saw_orb);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;

    /* Phase 2 transition: Lightning Phase! */
    TRY(kill_owned(VANSTROM_P1, "sotf defeat Vanstrom Klause P1"));
    uint32_t vs2 = owned_of(VANSTROM_P2);
    CHECK("sotf Vanstrom Phase 2 Lightning spawned (stage 126)", var_is(Q, 126) && vs2 != WORLD_NONE32);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 90;
    CHECK("sotf Blisterwood flail hits Vanstrom P2",
          world_quest_hit(W, A, vs2, ATTACK_STYLE_MELEE, 0) == 0);
    int saw_lightning = 0;
    for (int t = 0; t < 5; t++) {
        step();
        if (ag()->p.current[OSRS_SKILL_HITPOINTS] < 90) {
            saw_lightning = 1;
            break;
        }
    }
    CHECK("sotf Vanstrom Phase 2 Lightning landed", saw_lightning);
    ag()->p.current[OSRS_SKILL_HITPOINTS] = 99;

    TRY(kill_owned(VANSTROM_P2, "sotf defeat Vanstrom Klause P2"));
    CHECK("sotf Vanstrom Klause defeated (stage 130)", var_is(Q, 130));

    /* Finale: Completion + Tome of Experience (3x 15k XP) + Darkmeyer + Vyrewatch Sentinels + Hallowed Sepulchre! */
    Snapshot before = snap(Q);
    TRY(talk(VELIAF_GY_MEET, "sotf complete at Veliaf Hurtz"));
    check_done("sins of the father", Q, &before);
    CHECK("sotf Darkmeyer, Vyrewatch Sentinels, Hallowed Sepulchre unlocked & Tome awarded",
          world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DARKMEYER) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_VYREWATCH_SENTINELS) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_HALLOWED_SEPULCHRE) &&
              slot_of(obj("myq5_xp_tome")) >= 0);

    uint32_t wc0 = ag()->p.xp_tenths[OSRS_SKILL_WOODCUTTING];
    for (int i = 0; i < 3; i++) {
        TRY(held_op("myq5_xp_tome", 1, "sotf read Tome of Experience"));
        TRY(choose("Woodcutting"));
    }
    CHECK("sotf Tome of Experience gave 3x 15,000 Woodcutting XP",
          ag()->p.xp_tenths[OSRS_SKILL_WOODCUTTING] == wc0 + 450000 &&
              slot_of(obj("myq5_xp_tome")) < 0);

    /* Post-quest: Drakan's medallion -> Darkmeyer & Hallowed Sepulchre entry/exit. */
    give("drakans_medallion", 1);
    TRY(held_op("drakans_medallion", 2, "sotf teleport to Darkmeyer"));
    TRY(choose("Darkmeyer"));
    CHECK("sotf Drakan's medallion teleported to Darkmeyer", ag()->p.x == 3592 && ag()->p.y == 3337);
    TRY(op_loc(SEPULCHRE_IN, 1, 1, "sotf enter Hallowed Sepulchre"));
    CHECK("sotf entered Hallowed Sepulchre", ag()->p.x == 2399 && ag()->p.y == 5969);
    TRY(op_loc(SEPULCHRE_OUT, 1, 1, "sotf exit Hallowed Sepulchre"));
    CHECK("sotf exited Hallowed Sepulchre to Darkmeyer", ag()->p.x == 3654 && ag()->p.y == 3383);
    return 1;
}

static int eyes_of_glouphrie(void) {
    enum {
        Q = OSRS_QUEST_EYESOFGLOUPHRIE,
        BRIMSTAIL = 4913, NARNODE = 1423, EVIL1 = 1241, EVIL2 = 1244,
        LOC_CAVE_IN = 17209, LOC_CAVE_OUT = 17222, LOC_DRAWERS = 17232,
        LOC_SINGING_BOWL = 17239, LOC_BRIDGE_S = 17270, LOC_MACHINE_2 = 17282,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_GRANDTREE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_GRANDTREE].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_MAGIC, 46);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CONSTRUCTION, 5);
    Snapshot before = snap(Q);

    CHECK("eog crystal saw locked before quest", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_CRYSTAL_SAW));

    /* Enter Brimstail's cave, start quest, inspect Singing Bowl + drawers, restore crystal bridge. */
    TRY(click_loc_at(LOC_CAVE_IN, osrs_world_pack_tile(2403, 3418, 0), 1, -1, 1, "eog enter Brimstail cave"));
    CHECK("eog inside Brimstail cave", ag()->p.x == 2408 && ag()->p.y == 9812);
    TRY(talk(BRIMSTAIL, "eog start at Brimstail"));
    TRY(choose("Yes, I'll help investigate."));
    CHECK("eog started (stage 10)", var_is(Q, 10));

    TRY(click_loc_at(LOC_DRAWERS, osrs_world_pack_tile(2411, 9817, 0), 1, -1, 1, "eog search drawers"));
    CHECK("eog got handwritten book", slot_of(obj("eyeglo_crystal_book")) >= 0);
    TRY(held_op("eyeglo_crystal_book", 1, "eog read handwritten book"));
    world_agent_place(W, A, 2388, 9814, 0);
    TRY(click_loc_at(LOC_SINGING_BOWL, osrs_world_pack_tile(2388, 9813, 0), 1, -1, 0, "eog inspect singing bowl"));
    TRY(talk(BRIMSTAIL, "eog Brimstail restores crystal bridge"));
    CHECK("eog bridge restored (stage 20)", var_is(Q, 20));

    /* Cross crystal bridge -> unlock machine (sabotaged) -> craft Magic glue -> repair machine. */
    world_agent_place(W, A, 2388, 9814, 0);
    TRY(click_loc_at(LOC_BRIDGE_S, osrs_world_pack_tile(2388, 9815, 0), 1, -1, 0, "eog cross crystal bridge"));
    CHECK("eog crossed crystal bridge", ag()->p.x == 2388 && ag()->p.y == 9817);

    TRY(click_loc_at(LOC_MACHINE_2, osrs_world_pack_tile(2390, 9826, 0), 1, -1, 1, "eog unlock Oaknock machine"));
    CHECK("eog machine sabotaged (stage 30)", var_is(Q, 30));

    give("pestle_and_mortar", 1);
    give("mudrune", 1);
    give("ics_little_sap_bucket", 1);
    give("oak_logs", 1);
    give("maple_logs", 1);
    give("hammer", 1);
    give("poh_saw", 1);
    TRY(use_held("pestle_and_mortar", "mudrune", "eog grind mud rune"));
    TRY(use_held("eyeglo_ground_mud_runes", "ics_little_sap_bucket", "eog make magic glue"));
    CHECK("eog crafted Magic glue", slot_of(obj("eyeglo_magic_glue")) >= 0);

    TRY(click_loc_at(LOC_MACHINE_2, osrs_world_pack_tile(2390, 9826, 0), 1, -1, 1, "eog repair Oaknock machine"));
    CHECK("eog machine repaired (stage 40)", var_is(Q, 40));

    /* Solve 3-stage Oaknock token-value puzzle -> reveals Evil Creature 1 in Brimstail's cave. */
    TRY(click_loc_at(LOC_MACHINE_2, osrs_world_pack_tile(2390, 9826, 0), 1, -1, 1, "eog token puzzle stage 1"));
    TRY(choose("Green triangle (4 x 3 = 12)"));
    TRY(click_loc_at(LOC_MACHINE_2, osrs_world_pack_tile(2390, 9826, 0), 1, -1, 1, "eog token puzzle stage 2"));
    TRY(choose("Yellow pentagon (3 x 5 = 15)"));
    TRY(click_loc_at(LOC_MACHINE_2, osrs_world_pack_tile(2390, 9826, 0), 1, -1, 1, "eog token puzzle stage 3"));
    TRY(choose("Violet square (7 x 4 = 28)"));
    CHECK("eog machine activated and Evil Creature 1 spawned (stage 50)", var_is(Q, 50) && owned_of(EVIL1) != WORLD_NONE32);

    TRY(kill_owned(EVIL1, "eog slay Evil Creature 1 in cave"));
    TRY(click_loc_at(LOC_CAVE_OUT, osrs_world_pack_tile(2408, 9811, 0), 1, -1, 1, "eog exit Brimstail cave"));
    CHECK("eog exited Brimstail cave", ag()->p.x == 2403 && ag()->p.y == 3417);

    /* King Narnode reveals Evil Creature 2 in Grand Tree -> kill -> complete for Crystal saw! */
    TRY(talk_near(NARNODE, 2466, 3497, 0, "eog report to King Narnode"));
    CHECK("eog Evil Creature 2 spawned in Grand Tree", owned_of(EVIL2) != WORLD_NONE32);
    TRY(kill_owned(EVIL2, "eog slay Evil Creature 2 in Grand Tree"));
    CHECK("eog all Evil Creatures purged (stage 55)", var_is(Q, 55));

    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk_near(NARNODE, 2466, 3497, 0, "eog complete at King Narnode"));
    check_done("eyes of glouphrie", Q, &before);
    CHECK("eog Crystal saw received and unlocked",
          slot_of(obj("eyeglo_crystal_saw")) >= 0 && world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_CRYSTAL_SAW));
    TRY(held_op("eyeglo_crystal_saw", 4, "eog check Crystal saw"));
    return 1;
}

static int enlightened_journey(void) {
    enum {
        Q = OSRS_QUEST_ENLIGHTENEDJOURNEY,
        AUGUSTE = 4715, AUGUSTE_TAV = 4728,
        LOC_BASKET_ENTRANA = 19133, LOC_BASKET_TAV = 19135,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 36);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FARMING, 30);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 20);
    Snapshot before = snap(Q);

    CHECK("ej hot air balloons locked before quest", !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_HOT_AIR_BALLOONS));

    /* Start at Auguste on Entrana -> craft & launch Origami balloon. */
    TRY(talk_near(AUGUSTE, 2808, 3355, 0, "ej start at Auguste on Entrana"));
    TRY(choose("Yes, let's build a hot air balloon!"));
    CHECK("ej started (stage 20)", var_is(Q, 20));

    give("papyrus", 3);
    give("ball_of_wool", 1);
    give("unlit_candle", 1);
    TRY(use_held("papyrus", "ball_of_wool", "ej fold balloon structure"));
    TRY(use_held("unlit_candle", "zep_test_balloon_struc", "ej craft origami balloon"));
    CHECK("ej crafted Origami balloon", slot_of(obj("zep_test_balloon")) >= 0);

    TRY(talk_near(AUGUSTE, 2808, 3355, 0, "ej launch Origami balloon with Auguste"));
    CHECK("ej Origami launched (stage 60)", var_is(Q, 60));

    /* Build basket & dyed silk canvas. */
    give("willow_branch", 12);
    give("silk", 10);
    give("bowl_empty", 1);
    give("reddye", 1);
    give("yellowdye", 1);
    TRY(talk_near(AUGUSTE, 2808, 3355, 0, "ej build balloon basket and canvas"));
    CHECK("ej basket & canvas built (stage 100)", var_is(Q, 100));

    /* Fill 8 sandbags + 10 logs + tinderbox -> inflate balloon. */
    osrs_obj_inv_clear(&ag()->inv);
    give("bucket_sand", 8);
    give("sack_empty", 8);
    for (int i = 0; i < 8; i++) TRY(use_held("bucket_sand", "sack_empty", "ej fill sandbag"));
    give("logs", 10);
    give("tinderbox", 1);
    TRY(talk_near(AUGUSTE, 2808, 3355, 0, "ej load ballast and inflate balloon"));
    CHECK("ej balloon inflated (stage 140)", var_is(Q, 140));

    /* Maiden flight puzzle: Entrana -> Taverley. */
    TRY(click_loc_at(LOC_BASKET_ENTRANA, osrs_world_pack_tile(2806, 3355, 0), 1, -1, 1, "ej board Entrana balloon"));
    TRY(choose("Burn a log (Ascend)"));
    TRY(choose("Drop a sandbag (Climb high)"));
    TRY(choose("Pull red rope (Descend gently)"));
    CHECK("ej landed in Taverley (stage 180)", var_is(Q, 180) && ag()->p.x == 2937 && ag()->p.y == 3421);

    /* Complete with Auguste at Taverley + test Hot Air Balloon network flight to Gnome Stronghold. */
    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk_near(AUGUSTE_TAV, 2938, 3422, 0, "ej complete at Auguste in Taverley"));
    check_done("enlightened journey", Q, &before);
    CHECK("ej bomber gear and Hot Air Balloon network unlocked",
          slot_of(obj("zep_bomber_cap")) >= 0 && slot_of(obj("zep_bomber_jacket")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_HOT_AIR_BALLOONS));

    give("magic_logs", 1);
    TRY(click_loc_at(LOC_BASKET_TAV, osrs_world_pack_tile(2939, 3421, 0), 1, -1, 1, "ej fly Taverley -> Gnome Stronghold"));
    TRY(choose("More destinations..."));
    TRY(choose("Tree Gnome Stronghold (1 magic log)"));
    CHECK("ej balloon arrived at Gnome Stronghold", ag()->p.x == 2480 && ag()->p.y == 3457);
    return 1;
}

static int monkey_madness_ii(void) {
    enum {
        Q = OSRS_QUEST_MONKEYMADNESS2,
        NARNODE = 1423, ANITA = 7180, LE_SMITH = 6807, ZOOKNOCK_AA = 7193,
        BOAT_GUARD = 1450, GARKOR_BREACH = 1456, ZOOKNOCK_POST = 1458,
        KRUK_COMBAT = 6805, TORTURED_LAB = 7095, DEMONIC_MELEE = 7144, DEMONIC_MAGIC = 7146,
        GLOUGH_P12 = 7101, GLOUGH_P3 = 7102,
        LOC_ATTIC_UP = 28659, LOC_FIREPLACE = 28663, LOC_SECRET_GRASS = 28810,
        LOC_MONKEYBARS = 28724, LOC_KRUK_IN = 28684, LOC_KRUK_REMAINS = 28811,
        LOC_SATCHEL_CRATES = 28652, LOC_POWDER_BARREL = 28653,
        LOC_TARGET_A = 28621, LOC_TARGET_B = 28622, LOC_TARGET_C = 28623,
        LOC_TARGET_D = 28624, LOC_TARGET_E = 28625, LOC_TARGET_F = 28626,
        LOC_FENCE = 28807, LOC_CAVERN_IN = 28686, LOC_CAVERN_OUT = 28687,
        LOC_LAB_ORB = 23117, LOC_MANIACAL_HOLE = 28772, LOC_MANIACAL_ROPE = 28775,
    };
    A = 2;
    osrs_obj_inv_clear(&ag()->inv);
    osrs_obj_worn_clear(&ag()->worn);
    ag()->c.auto_retaliate = 0;
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&ag()->p, (OsrsSkill)k, 99);
    world_skill_set_level(&ag()->p, OSRS_SKILL_SLAYER, 69);
    world_skill_set_level(&ag()->p, OSRS_SKILL_CRAFTING, 70);
    world_skill_set_level(&ag()->p, OSRS_SKILL_HUNTER, 60);
    world_skill_set_level(&ag()->p, OSRS_SKILL_AGILITY, 55);
    world_skill_set_level(&ag()->p, OSRS_SKILL_THIEVING, 55);
    world_skill_set_level(&ag()->p, OSRS_SKILL_FIREMAKING, 60);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_GRANDTREE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_GRANDTREE].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_MONKEYMADNESS1].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_MONKEYMADNESS1].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_EYESOFGLOUPHRIE].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_EYESOFGLOUPHRIE].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_ENLIGHTENEDJOURNEY].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_ENLIGHTENEDJOURNEY].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_TROLLSTRONGHOLD].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_TROLLSTRONGHOLD].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[OSRS_QUEST_WATCHTOWER].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_WATCHTOWER].endstate);
    osrs_quest_var_set(ag()->quest, OSRS_QUEST_DEFS[Q].progress, 0);
    Snapshot before = snap(Q);

    CHECK("mm2 Crash Site Cavern & Demonic Gorillas locked before quest",
          !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_CRASH_SITE_CAVERN) &&
              !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DEMONIC_GORILLAS) &&
              !world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ROYAL_SEED_POD));

    /* Chapter 1: King Narnode -> Anita -> Glough's secret attic -> Mysterious note -> King Narnode. */
    TRY(talk_near(NARNODE, 2466, 3497, 0, "mm2 start at King Narnode"));
    TRY(choose("Yes, I'll stop Glough once and for all!"));
    CHECK("mm2 started (stage 5)", var_is(Q, 5));

    TRY(talk_near(ANITA, 2390, 3514, 1, "mm2 talk to Anita"));
    CHECK("mm2 Anita revealed attic (stage 10)", var_is(Q, 10));

    TRY(click_loc_at(LOC_ATTIC_UP, osrs_world_pack_tile(2484, 3465, 2), 1, -1, 1, "mm2 climb into Glough attic"));
    CHECK("mm2 inside Glough secret attic", ag()->p.x == 2485 && ag()->p.y == 3464 && ag()->plane == 3);
    TRY(click_loc_at(LOC_FIREPLACE, osrs_world_pack_tile(2487, 3467, 3), 1, -1, 1, "mm2 investigate Glough fireplace"));
    CHECK("mm2 got Mysterious note", slot_of(obj("mm2_mysterious_note")) >= 0);
    TRY(held_op("mm2_mysterious_note", 1, "mm2 decode Mysterious note"));
    CHECK("mm2 decoded note (stage 15)", var_is(Q, 15) && slot_of(obj("mm2_translated_note")) >= 0);

    TRY(talk_near(NARNODE, 2466, 3497, 0, "mm2 report cipher to King Narnode"));
    CHECK("mm2 sent to Ape Atoll (stage 20)", var_is(Q, 20));

    /* Chapter 2: Assistant Le Smith -> Kruk's Dungeon (Agility route) -> Kruk boss -> Kruk's greegree. */
    TRY(talk_near(LE_SMITH, 2750, 2797, 2, "mm2 confront Assistant Le Smith"));
    CHECK("mm2 tracking Kruk (stage 30)", var_is(Q, 30));

    TRY(click_loc_at(LOC_SECRET_GRASS, osrs_world_pack_tile(2714, 2788, 0), 1, -1, 1, "mm2 enter Kruk dungeon"));
    CHECK("mm2 inside Kruk dungeon (stage 35)", var_is(Q, 35) && ag()->p.x == 2510 && ag()->p.y == 9171);

    TRY(click_loc_at(LOC_MONKEYBARS, osrs_world_pack_tile(2504, 9190, 1), 1, -1, 1, "mm2 swing Agility monkeybars"));
    CHECK("mm2 cleared Agility route (stage 40)", var_is(Q, 40) && ag()->p.x == 2504 && ag()->p.y == 9203);

    TRY(click_loc_at(LOC_KRUK_IN, osrs_world_pack_tile(2516, 9210, 1), 1, -1, 1, "mm2 enter Kruk boss chamber"));
    CHECK("mm2 Kruk boss spawned", owned_of(KRUK_COMBAT) != WORLD_NONE32);
    TRY(kill_owned(KRUK_COMBAT, "mm2 defeat Captain Kruk"));
    CHECK("mm2 Kruk defeated (stage 45)", var_is(Q, 45));

    TRY(click_loc_at(LOC_KRUK_REMAINS, osrs_world_pack_tile(2535, 9210, 1), 1, -1, 1, "mm2 take Kruk paw"));
    CHECK("mm2 recovered Kruk's paw (stage 50)", var_is(Q, 50) && slot_of(obj("mm2_kruk_remains")) >= 0);

    give("mm_monkey_talisman", 1);
    TRY(use_on_npc("mm2_kruk_remains", ZOOKNOCK_AA, "mm2 Zooknock crafts Kruk greegree"));
    CHECK("mm2 crafted Kruk monkey greegree (stage 71)", var_is(Q, 71) && slot_of(obj("mm2_kruk_greegree")) >= 0);

    /* Chapter 3: Airship Platform sabotage (6 satchel charges!). */
    TRY(equip("mm2_kruk_greegree", 1));
    TRY(talk_near(BOAT_GUARD, 2693, 2784, 0, "mm2 board boat as Kruk"));
    TRY(choose("Yes, take me to the Airship Platform."));
    CHECK("mm2 arrived on Airship Platform (stage 75)", var_is(Q, 75) && ag()->p.x == 2066 && ag()->p.y == 5404);

    osrs_obj_inv_clear(&ag()->inv);
    give("tinderbox", 1);
    for (int i = 0; i < 6; i++)
        TRY(click_loc_at(LOC_SATCHEL_CRATES, osrs_world_pack_tile(2097, 5405, 1), 1, -1, 1, "mm2 take satchel"));
    for (int i = 0; i < 6; i++)
        TRY(click_loc_at(LOC_POWDER_BARREL, osrs_world_pack_tile(2089, 5431, 1), 1, -1, 1, "mm2 fill satchel"));
    CHECK("mm2 filled 6 explosive satchels", slot_of(obj("mm2_explosives_satchel_full")) >= 0);

    TRY(click_loc_at(LOC_TARGET_A, osrs_world_pack_tile(2075, 5396, 1), 1, -1, 1, "mm2 sabotage target A"));
    TRY(click_loc_at(LOC_TARGET_B, osrs_world_pack_tile(2090, 5418, 1), 1, -1, 1, "mm2 sabotage target B"));
    TRY(click_loc_at(LOC_TARGET_C, osrs_world_pack_tile(2081, 5430, 2), 1, -1, 1, "mm2 sabotage target C"));
    TRY(click_loc_at(LOC_TARGET_D, osrs_world_pack_tile(2097, 5412, 2), 1, -1, 1, "mm2 sabotage target D"));
    TRY(click_loc_at(LOC_TARGET_E, osrs_world_pack_tile(2069, 5421, 3), 1, -1, 1, "mm2 sabotage target E"));
    TRY(click_loc_at(LOC_TARGET_F, osrs_world_pack_tile(2096, 5393, 3), 1, -1, 1, "mm2 sabotage target F"));
    CHECK("mm2 Airship Platform destroyed (stage 130)", var_is(Q, 130) && ag()->p.x == 2694 && ag()->p.y == 2784);

    TRY(talk_near(NARNODE, 2466, 3497, 0, "mm2 report Airship destruction to Narnode"));
    CHECK("mm2 Garkor breach staged (stage 140)", var_is(Q, 140));

    /* Chapter 4: Breach Stronghold fence -> Glough's Lab (2 Tortured + 2 Demonic Gorillas) -> 3-phase Glough boss! */
    TRY(talk_near(GARKOR_BREACH, 2434, 3519, 0, "mm2 Garkor breaches northern fence"));
    CHECK("mm2 fence breached (stage 145)", var_is(Q, 145));

    world_agent_place(W, A, 2435, 3519, 0);
    TRY(click_loc_at(LOC_FENCE, osrs_world_pack_tile(2435, 3520, 0), 1, -1, 0, "mm2 pass through breached fence"));
    CHECK("mm2 reached Crash Site", ag()->p.x == 1987 && ag()->p.y == 5569);

    TRY(click_loc_at(LOC_CAVERN_IN, osrs_world_pack_tile(2026, 5612, 0), 1, -1, 1, "mm2 storm Glough laboratory"));
    CHECK("mm2 inside Glough lab with Tortured Gorilla (stage 150)",
          var_is(Q, 150) && owned_of(TORTURED_LAB) != WORLD_NONE32);
    TRY(kill_owned(TORTURED_LAB, "mm2 defeat Tortured Gorilla 1"));
    TRY(kill_owned(TORTURED_LAB, "mm2 defeat Tortured Gorilla 2"));
    CHECK("mm2 Demonic Gorilla 1 spawned (stage 155)", var_is(Q, 155) && owned_of(DEMONIC_MELEE) != WORLD_NONE32);
    TRY(kill_owned(DEMONIC_MELEE, "mm2 defeat Demonic Gorilla 1"));
    CHECK("mm2 Demonic Gorilla 2 spawned", owned_of(DEMONIC_MAGIC) != WORLD_NONE32);
    TRY(kill_owned(DEMONIC_MAGIC, "mm2 defeat Demonic Gorilla 2"));
    CHECK("mm2 all lab gorillas defeated (stage 165)", var_is(Q, 165));

    TRY(click_loc_at(LOC_LAB_ORB, osrs_world_pack_tile(2207, 5488, 0), 1, -1, 1, "mm2 tamper Zenyte Mutagen Device"));
    CHECK("mm2 Glough Phase 1 spawned (stage 170)", var_is(Q, 170) && owned_of(GLOUGH_P12) != WORLD_NONE32);
    TRY(kill_owned(GLOUGH_P12, "mm2 defeat Glough Phase 1"));
    CHECK("mm2 Glough Phase 2 spawned (stage 172)", var_is(Q, 172) && owned_of(GLOUGH_P12) != WORLD_NONE32);
    TRY(kill_owned(GLOUGH_P12, "mm2 defeat Glough Phase 2"));
    CHECK("mm2 Glough Phase 3 spawned (stage 175)", var_is(Q, 175) && owned_of(GLOUGH_P3) != WORLD_NONE32);
    TRY(kill_owned(GLOUGH_P3, "mm2 defeat Glough Phase 3"));
    CHECK("mm2 Glough vanquished (stage 180, outside Cavern)",
          var_is(Q, 180) && ag()->p.x == 2026 && ag()->p.y == 5611);

    /* Epilogue: Zooknock -> King Narnode completion -> Royal seed pod + Crash Site Cavern + Maniacal Monkeys! */
    TRY(talk_near(ZOOKNOCK_POST, 2026, 5610, 0, "mm2 debrief with Zooknock"));
    CHECK("mm2 ready for Narnode reward (stage 190)", var_is(Q, 190));

    osrs_obj_inv_clear(&ag()->inv);
    TRY(talk_near(NARNODE, 2466, 3497, 0, "mm2 complete at King Narnode"));
    check_done("monkey madness ii", Q, &before);
    CHECK("mm2 Royal seed pod received and all 4 unlocks open",
          slot_of(obj("mm2_royal_seed_pod")) >= 0 &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_CRASH_SITE_CAVERN) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_DEMONIC_GORILLAS) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_MANIACAL_MONKEYS) &&
              world_quest_unlock_open(W, A, OSRS_QUEST_UNLOCK_ROYAL_SEED_POD));

    /* Post-quest: Royal seed pod unlimited teleport, Crash Site Cavern Demonic Gorillas, Maniacal Monkeys, 2x 50k combat XP! */
    TRY(click_loc_at(LOC_CAVERN_IN, osrs_world_pack_tile(2026, 5612, 0), 1, -1, 1, "mm2 enter Crash Site Cavern"));
    CHECK("mm2 inside Crash Site Cavern (Demonic Gorillas)", ag()->p.x == 2129 && ag()->p.y == 5648);
    TRY(held_op("mm2_royal_seed_pod", 1, "mm2 commune Royal seed pod"));
    CHECK("mm2 Royal seed pod teleported to Grand Tree",
          ag()->p.x == 2465 && ag()->p.y == 3495 && slot_of(obj("mm2_royal_seed_pod")) >= 0);

    TRY(click_loc_at(LOC_MANIACAL_HOLE, osrs_world_pack_tile(2509, 9159, 1), 1, -1, 1, "mm2 enter Maniacal Monkeys"));
    CHECK("mm2 inside Maniacal Monkey caverns", ag()->p.x == 2315 && ag()->p.y == 9158);
    TRY(click_loc_at(LOC_MANIACAL_ROPE, osrs_world_pack_tile(2316, 9159, 1), 1, -1, 1, "mm2 exit Maniacal Monkeys"));

    uint32_t str_xp0 = ag()->p.xp_tenths[OSRS_SKILL_STRENGTH];
    TRY(talk_near(NARNODE, 2466, 3497, 0, "mm2 claim 10th Squad combat training 1"));
    TRY(choose("Attack or Strength"));
    TRY(choose("Strength"));
    CHECK("mm2 50k Strength XP training granted", ag()->p.xp_tenths[OSRS_SKILL_STRENGTH] == str_xp0 + 500000);
    return 1;
}

static uint64_t run_all(const OsrsWorldStatic* s, uint64_t seed, int verbose) {
    W = world_create(s, seed, 4);
    A = 2;
    for (uint32_t i = 0; i < W->agent_count; i++) {
        world_agent_place(W, i, 3222, 3218 + i, 0);
        for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&W->agents[i].p, (OsrsSkill)k, 99);
    }
    int (*quest[])(void) = {cooks_assistant, sheep_shearer, rune_mysteries, druidic_ritual, waterfall, imp_catcher, witchs_potion,
        dorics_quest, romeo_juliet, ernest_the_chicken, restless_ghost, goblin_diplomacy, vampyre_slayer, knights_sword, black_knights_fortress,
        demon_slayer, pirates_treasure, prince_ali_rescue, witchs_house, merlins_crystal, lost_city, monks_friend, fishing_contest,
        tree_gnome_village, grand_tree, dwarf_cannon, shield_of_arrav, dragon_slayer_organic, dragon_slayer, desert_treasure};
    const char* names[] = {"cook's assistant", "sheep shearer", "rune mysteries", "druidic ritual", "waterfall", "imp catcher",
        "witch's potion", "doric's quest", "romeo & juliet", "ernest the chicken", "the restless ghost", "goblin diplomacy", "vampyre slayer",
        "the knight's sword", "black knights' fortress", "demon slayer", "pirate's treasure", "prince ali rescue", "witch's house",
        "merlin's crystal", "lost city", "monk's friend", "fishing contest", "tree gnome village", "the grand tree", "dwarf cannon",
        "shield of arrav", "ds1 from the chain", "dragon slayer i", "desert treasure i"};
    _Static_assert(sizeof(quest) / sizeof(quest[0]) == sizeof(names) / sizeof(names[0]), "one name per quest");
    for (int i = 0; i < (int)(sizeof(quest) / sizeof(quest[0])); i++) {
        if (quest[i] == dragon_slayer) A = 1;
        if (quest[i] == desert_treasure) A = 3;
        osrs_obj_inv_clear(&ag()->inv);
        osrs_obj_worn_clear(&ag()->worn);
        uint32_t t0 = W->tick;
        int done = quest[i]();
        if (verbose) printf("%-20s %s in %u ticks, qp %u\n", names[i], done ? "played" : "STOPPED", W->tick - t0, osrs_quest_points(ag()->quest));
    }
    A = 2;
    page_cadence();
    walk_closes();
    relog_frees_owned();
    CHECK("waterbirth played", waterbirth());
    CHECK("waterbirth dungeon and corp passage played", waterbirth_and_corp());
    CHECK("tai bwo wannai trio tinsay rum", tbwt_tinsay_rum());
    CHECK("tribal totem stairs", totem_stairs());
    CHECK("sheep herder prod", sheep_herder());
    CHECK("observatory signs", observatory_signs());
    CHECK("observatory guard", observatory_guard());
    CHECK("gwd strongholds played", gwd_strongholds());
    CHECK("puro-puro played", puro_puro());
    CHECK("shades of mort'ton played", shades_of_mortton());
    CHECK("shade catacombs played", shade_catacombs());
    CHECK("cooks' guild played", cooks_guild());
    CHECK("heroes' quest played", heroes_quest());
    A = 2;
    CHECK("barrows played", barrows());
    A = 1;
    CHECK("legends' quest stage 1 played", legends_stage1());
    A = 2;
    CHECK("revenant caves fee", revenant_fee());
    CHECK("ectofuntus", ectofuntus());
    CHECK("ghosts ahoy stage 1 played", ghosts_ahoy_stage1());
    CHECK("ghosts ahoy stage 2 played", ghosts_ahoy_stage2());
    CHECK("ghosts ahoy stages 3 and 4 played", ghosts_ahoy_stage3());
    CHECK("creature of fenkenstrain played", creature_of_fenkenstrain());
    CHECK("animal magnetism played", animal_magnetism());
    CHECK("haunted mine played", haunted_mine());
    CHECK("lair of tarn razorlor played", lair_of_tarn());
    CHECK("the lost tribe played", the_lost_tribe());
    CHECK("death to the dorgeshuun played", death_to_the_dorgeshuun());
    CHECK("roving elves played", roving_elves());
    CHECK("in search of the myreque played", in_search_of_the_myreque());
    CHECK("the golem played", the_golem());
    CHECK("recruitment drive played", recruitment_drive());
    CHECK("zogre flesh eaters played", zogre_flesh_eaters());
    CHECK("rum deal played", rum_deal());
    CHECK("what lies below played", what_lies_below());
    CHECK("tears of guthix played", tears_of_guthix());
    CHECK("shadow of the storm played", shadow_of_the_storm());
    A = 2;
    CHECK("fairytale i played", fairytale_i());
    A = 2;
    CHECK("enter the abyss played", enter_the_abyss());
    CHECK("wanted played", wanted());
    CHECK("boss lairs and wyson played", boss_lairs_and_wyson());
    A = 2;
    CHECK("fairytale ii played", fairytale_ii());
    CHECK("boss lairs played", boss_lairs());
    A = 2;
    CHECK("the slug menace played", slug_menace());
    CHECK("cabin fever played", cabin_fever());
    A = 2;
    CHECK("in aid of the myreque played", in_aid_of_the_myreque());
    CHECK("the fremennik isles played", fremennik_isles());
    A = 2;
    CHECK("lunar diplomacy played", lunar_diplomacy());
    A = 2;
    CHECK("client of kourend played", client_of_kourend());
    A = 2;
    CHECK("bone voyage played", bone_voyage());
    A = 2;
    CHECK("icthlarin's little helper played", icthlarins_little_helper());
    CHECK("contact! played", contact_quest());
    CHECK("beneath cursed sands played", beneath_cursed_sands());
    A = 2;
    CHECK("dream mentor played", dream_mentor());
    A = 2;
    CHECK("a tail of two cats played", tail_of_two_cats());
    A = 2;
    CHECK("mountain daughter played", mountain_daughter());
    CHECK("tower of life played", tower_of_life());
    CHECK("eagles' peak played", eagles_peak());
    CHECK("spirits of the elid played", spirits_of_the_elid());
    A = 2;
    CHECK("making history played", making_history());
    A = 2;
    CHECK("monkey madness i played", monkey_madness_i());
    A = 2;
    CHECK("dragon slayer ii played", dragon_slayer_ii());
    A = 2;
    CHECK("the fremennik exiles played", fremennik_exiles());
    A = 2;
    CHECK("recipe for disaster (all 10 subquests + Barrows gloves) played", recipe_for_disaster());
    A = 2;
    CHECK("mourning's end part i played", mournings_end_part_i());
    A = 2;
    CHECK("mourning's end part ii played", mournings_end_part_ii());
    A = 2;
    CHECK("song of the elves (Prifddinas + Singing Bowl) played", song_of_the_elves());
    A = 2;
    CHECK("darkness of hallowvale played", darkness_of_hallowvale());
    A = 2;
    CHECK("a taste of hope (Ivandis Flail + Ranis Drakan + Drakan's Medallion) played", a_taste_of_hope());
    A = 2;
    CHECK("sins of the father (Blisterwood Flail + Vanstrom Klause + Darkmeyer + Hallowed Sepulchre) played", sins_of_the_father());
    A = 2;
    CHECK("the eyes of glouphrie (Crystal saw) played", eyes_of_glouphrie());
    A = 2;
    CHECK("enlightened journey (Hot air balloons) played", enlightened_journey());
    A = 2;
    CHECK("monkey madness ii (Crash Site Cavern + Royal seed pod) played", monkey_madness_ii());
    uint64_t h = world_hash(W);
    world_destroy(W);
    return h;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    OsrsWorldStatic s = osrs_world_open(osrs_world_bin_path());
    SC = world_scratch_create();
    uint64_t seed = getenv("QUEST_SEED") ? strtoull(getenv("QUEST_SEED"), NULL, 10) : 7;
    uint64_t a = run_all(&s, seed, 1);
    uint64_t b = run_all(&s, seed, 0);
    CHECK("same seed, same world hash", a == b);
    world_scratch_destroy(SC);
    printf("%d/%d checks passed\n", tests_passed, tests_run);
    return tests_failed ? 1 : 0;
}
