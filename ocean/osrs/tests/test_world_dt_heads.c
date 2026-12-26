/* Desert Treasure I end to end through the osrs_world env's action heads (each class checked against the mask, decoded by wobs_decode,
   stepped by puf_step), from the six prerequisite quests set done. Setup only places the agent, gives items, sets levels and the
   prerequisites, and refills every stat but Prayer (the Ice Path chill drains them). Every quest action is a head class chosen from the observation: Talk-to and loc ops
   are PRIMARY entity op classes, dialogue options IFACE window classes, item uses an INV Use selection then the entity's op-1 class (or
   the other INV slot), kills the NPC attack class on the ice trolls and Surge spells on the SPELL head on the four quest bosses (Water
   on Fareed and Fire on Kamil, the only elements that hurt them; Fire on Damis and Dessous, whose owned-only types have no Attack class), ground items the PRIMARY obj class, the ring and boots the EQUIP head, the walks into Damis' cave and Kamil's ice cave
   PRIMARY walk classes. Ends with Azzanadra (3 QP, 20,006.9 Magic xp, the Ancient spellbook, obs byte 64) and the pyramid altar
   swapping the book to standard (byte 0, Prayer 0) and back. */
#include <stdarg.h>

#include "ocean/osrs/tests/world_env_fixture.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_text_generated.h"

static int fails, checks;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        checks++;                                               \
        if (!(cond)) {                                          \
            fails++;                                            \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                       \
            fputc('\n', stderr);                                \
        }                                                       \
    } while (0)

#define TRY(e_)                                                                         \
    do {                                                                               \
        if (!(e_)) {                                                                    \
            fails++, checks++;                                                         \
            fprintf(stderr, "FAIL %s:%d %s (tick %u, at %d,%d,%d)\n", __FILE__, __LINE__, #e_, W->tick, AG->p.x, AG->p.y, AG->plane); \
            return 0;                                                                  \
        }                                                                              \
    } while (0)

enum {
    NPC_RASOLO = 679, NPC_DAMIS = 682, NPC_DAMIS_TOUGHER = 683, NPC_ASGARNIA = 684, NPC_MALAK = 686, NPC_BARTENDER = 687, NPC_ICE_TROLL_1 = 699,
    NPC_EBLIS_VILLAGE = 1966, NPC_EBLIS_MIRRORS = 1967, NPC_TROLL_CHILD = 1968, NPC_ICE_BLOCK_DAD = 1969, NPC_ICE_BLOCK_MUM = 1970,
    NPC_AZZANADRA = 1973, NPC_FAREED = 3456, NPC_KAMIL = 3458, NPC_DESSOUS = 3459, NPC_RUANTUN = 3461, NPC_TERRY = 3639, NPC_HIGH_PRIEST = 4062,
    LOC_ICEGATE = 5043, LOC_TORCH_1 = 6405, LOC_TORCH_2 = 6407, LOC_TORCH_3 = 6409, LOC_TORCH_4 = 6411, LOC_BURNT_CHEST = 6420,
    LOC_DRAYNOR_TRAPDOOR = 6434, LOC_VAMPYRE_TOMB = 6437, LOC_TROLL_CAVE = 6440, LOC_SECURE_CHEST = 6448, LOC_FAREED_GATE = 6451,
    LOC_ICE_LEDGE = 6455, LOC_ICEGATE_TOP = 6461, LOC_OBELISK_BLOOD = 6482, LOC_OBELISK_SMOKE = 6485, LOC_OBELISK_ICE = 6488,
    LOC_OBELISK_SHADOW = 6491, LOC_PYRAMID_DOOR = 6545, LOC_ZAROS_ALTAR = 6552, LOC_SHADOW_LADDER = 6560,
};

static Env* E;
static World* W;
static WorldAgent* AG;
static const WobsAgent* OA;
static int act[WHEAD_N];
static int illegal;

static const unsigned char* mask(void) { return E->agents[0].action_mask; }
static const uint8_t* obs(void) { return E->agents[0].observations; }

static uint16_t obj(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (!strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    fprintf(stderr, "no obj %s\n", name);
    world_abort("dt heads: no obj of that name");
    return OSRS_OBJ_NONE;
}

static uint32_t held(const char* name) { return osrs_obj_inv_count(&AG->inv, obj(name)); }

static void tick(void) {
    for (int s = 0; s < OSRS_SKILL_COUNT; s++)
        if (s != OSRS_SKILL_PRAYER) AG->p.current[s] = AG->p.base[s];
    for (int h = 0; h < WHEAD_N; h++) {
        if (!mask()[WMASK_AT[h] + act[h]]) {
            illegal++;
            fprintf(stderr, "tick %u head %d class %d is masked\n", W->tick, h, act[h]);
            act[h] = 0;
        }
        E->agents[0].actions[h] = (float)act[h];
    }
    puf_step(E);
    memset(act, 0, sizeof(act));
}

static void ticks(int n) {
    for (int t = 0; t < n; t++) tick();
}

static int var_is(uint32_t value) { return osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE].progress) == value; }

static int at_tile(int x, int y, int plane) { return AG->p.x == x && AG->p.y == y && AG->plane == plane; }

static int inv_slot(uint16_t o) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (AG->inv.obj[i] == o) return i;
    return -1;
}

/** Setup: adds n of name, then a tick so the mask sees it. */
static void give(const char* name, uint32_t n) {
    if (!osrs_obj_inv_add(&AG->inv, obj(name), n)) world_abort("dt heads: kit does not fit");
    tick();
}

/* ---- placement (setup) ---- */

static uint32_t loc_tile(uint32_t i) { return world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile); }

/** The static placement of loc cache id nearest (x, y, plane), or the exact tile when tile is set. */
static WorldLoc find_loc(uint32_t cache_id, uint32_t tile) {
    WorldLoc best = {WORLD_NONE32, 0, 0, 0};
    int64_t best_d = INT64_MAX;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        const OsrsWorldLoc* l = &W->s->locs[i];
        if (W->s->loc_def_cache_id[l->def] != cache_id) continue;
        uint32_t t = loc_tile(i);
        int64_t dx = (int64_t)osrs_world_tile_x(t) - AG->p.x, dy = (int64_t)osrs_world_tile_y(t) - AG->p.y;
        int64_t d = dx * dx + dy * dy + ((int)osrs_world_tile_plane(t) != AG->plane ? (int64_t)1 << 40 : 0);
        if (tile ? t == tile : d < best_d) best = (WorldLoc){i, t, l->def, l->shape_angle}, best_d = d;
    }
    if (best.src == WORLD_NONE32) world_abort("dt heads: no placement of the loc");
    return best;
}

static void place(int x, int y, int plane) {
    world_agent_place(W, 0, (uint32_t)x, (uint32_t)y, (uint32_t)plane);
    tick();
}

/** Puts the agent on a free tile within 1..3 of l from which l is reachable by op. */
static int place_by_loc(WorldLoc l) {
    const WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .shape_angle = l.shape_angle};
    int lx = (int)osrs_world_tile_x(l.tile), ly = (int)osrs_world_tile_y(l.tile), plane = (int)osrs_world_tile_plane(l.tile);
    for (int d = 1; d <= 3; d++)
        for (int dx = -d; dx <= d + 1; dx++)
            for (int dy = -d; dy <= d + 1; dy++) {
                int x = lx + dx, y = ly + dy;
                if (!world_step_mask(W, (uint32_t)x, (uint32_t)y, (uint32_t)plane)) continue;
                WorldAgent probe = *AG;
                probe.p.x = x, probe.p.y = y, probe.plane = (uint8_t)plane;
                if (!world_target_op_reach(W, &probe, &t)) continue;
                place(x, y, plane);
                return 1;
            }
    return 0;
}

static uint32_t spawn_of(uint16_t npc) {
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->s->npc_spawns[i].npc == npc) return i;
    world_abort("dt heads: no spawn of the npc");
    return WORLD_NONE32;
}

static uint32_t owned_of(uint16_t npc) {
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k] == 0 && W->owned[k].npc == npc) return W->s->npc_spawn_count + k;
    return WORLD_NONE32;
}

/** Puts the agent on a free tile from which npc spawn i is reachable (setup). */
static void place_by_npc(uint32_t i) {
    const WorldNpc* n = &W->npcs[i];
    const WorldTarget t = {.handle = i, .type = world_npc_type(W, i), .kind = WORLD_TARGET_NPC};
    for (int d = 1; d <= 4; d++)
        for (int dx = -d; dx <= d + n->size - 1; dx++)
            for (int dy = -d; dy <= d + n->size - 1; dy++) {
                int x = n->x + dx, y = n->y + dy;
                if (!world_step_mask(W, (uint32_t)x, (uint32_t)y, n->plane)) continue;
                WorldAgent probe = *AG;
                probe.p.x = x, probe.p.y = y, probe.plane = n->plane;
                if (!world_target_op_reach(W, &probe, &t)) continue;
                place(x, y, n->plane);
                return;
            }
    world_abort("dt heads: no tile reaches the npc");
}

/* ---- classes from the observation ---- */

static int loc_class(WorldLoc l, int op) {
    for (int k = 0; k < OA->n_loc; k++)
        if (OA->loc[k].tile == l.tile && OA->loc[k].def == l.def) {
            int c = WACT_LOC + k * WOBS_OPS + op - 1;
            return mask()[WMASK_PRIMARY + c] ? c : 0;
        }
    return 0;
}

static void loc_debug(const char* what, WorldLoc l) {
    int slot = -1;
    for (int k = 0; k < OA->n_loc; k++)
        if (OA->loc[k].tile == l.tile && OA->loc[k].def == l.def) slot = k;
    printf("  [%s] loc def %u (cache %u, use %u, owned ops 0x%x) at %u,%u,%u: slot %d of %u, agent at %d,%d,%d, selection %d\n", what, l.def,
           W->s->loc_def_cache_id[l.def], E->obs->st->loc_use[l.def], E->obs->st->loc_ops[l.def], osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile),
           osrs_world_tile_plane(l.tile), slot, OA->n_loc, AG->p.x, AG->p.y, AG->plane, OA->sel);
}

static int npc_class(uint32_t i, int op) {
    for (int k = 0; k < OA->n_npc; k++)
        if (OA->npc[k].idx == i) {
            int c = WACT_NPC + k * WOBS_OPS + op - 1;
            return mask()[WMASK_PRIMARY + c] ? c : 0;
        }
    return 0;
}

static int obj_take_class(uint16_t o) {
    for (int k = 0; k < OA->n_obj; k++)
        for (int op = 1; op <= WOBS_OPS && OA->obj[k].obj == o; op++)
            if (mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + op - 1]) return WACT_OBJ + k * WOBS_OPS + op - 1;
    return 0;
}

/** Ticks until owned npc appears (the death owner runs the quest kill hook after the death delay). */
static uint32_t wait_owned(uint16_t npc) {
    for (int t = 0; t < 30 && owned_of(npc) == WORLD_NONE32; t++) tick();
    return owned_of(npc);
}

static int wait_held(const char* name) {
    for (int t = 0; t < 30 && !held(name); t++) tick();
    return held(name) != 0;
}

static int idle(void) {
    return AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state == WORLD_DELAY_NONE && AG->route_i >= AG->route_n &&
           world_quest_dialog_node(W, 0) == OSRS_QUEST_NODE_END && AG->modal != WORLD_MODAL_DIALOG;
}

/** Steps until idle; at a dialogue menu picks the first listed option not used yet that the menu shows (IFACE window class), options
    being consumed in order. 0 at a menu without one. */
static int settle(const char* const* options, int n) {
    int next = 0;
    for (int t = 0; t < 600; t++) {
        uint16_t node = world_quest_dialog_node(W, 0);
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            int pick = -1;
            for (int o = next; o < n && pick < 0; o++)
                for (int k = 0; k < m->a && pick < 0; k++)
                    if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], options[o])) pick = k, next = o + 1;
            if (pick < 0 || !mask()[WMASK_IFACE + WIF_WIN + pick]) {
                printf("  dialogue menu without a listed option:");
                for (int k = 0; k < m->a; k++) printf(" [%s]", OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text]);
                printf("\n");
                return 0;
            }
            act[WHEAD_IFACE] = WIF_WIN + pick;
        } else if (idle()) {
            return 1;
        }
        tick();
    }
    return 0;
}

/** Clicks PRIMARY class c, then settles through the options. */
static int click(int c, const char* const* options, int n) {
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    return settle(options, n);
}

static int talk(uint16_t npc, const char* const* options, int n) {
    uint32_t i = spawn_of(npc);
    place_by_npc(i);
    int c = npc_class(i, 1);
    if (!c) printf("  talk to npc %u (spawn %u): no Talk-to class, %u npc slots\n", npc, i, OA->n_npc);
    return click(c, options, n);
}

static int op_loc(WorldLoc l, int op, int do_place, const char* const* options, int n) {
    if (do_place && !place_by_loc(l)) return 0;
    int c = loc_class(l, op);
    if (!c) loc_debug("no op class", l);
    return click(c, options, n);
}

/** Selects o through INV Use (one tick); 0 when its Use class is masked. */
static int select_item(uint16_t o) {
    int s = inv_slot(o);
    if (s < 0 || !mask()[WMASK_INV + WACT_INV_USE + s]) return 0;
    act[WHEAD_INV] = WACT_INV_USE + s;
    tick();
    return OA->sel == WOBS_SEL_ITEM;
}

static int use_held(const char* a, const char* b) {
    if (!select_item(obj(a))) return 0;
    int s = inv_slot(obj(b));
    if (s < 0 || !mask()[WMASK_INV + WACT_INV_USE + s]) return 0;
    act[WHEAD_INV] = WACT_INV_USE + s;
    tick();
    return settle(NULL, 0);
}

static int use_on_loc(const char* item, WorldLoc l, int do_place) {
    if (do_place && !place_by_loc(l)) return 0;
    if (!select_item(obj(item))) return 0;
    int c = loc_class(l, 1);
    if (!c) loc_debug("no use class", l);
    return click(c, NULL, 0);
}

static int use_on_npc(const char* item, uint16_t npc) {
    uint32_t i = spawn_of(npc);
    place_by_npc(i);
    if (!select_item(obj(item))) return 0;
    return click(npc_class(i, 1), NULL, 0);
}

static int equip(const char* name) {
    tick();
    int s = inv_slot(obj(name));
    act[WHEAD_EQUIP] = s >= 0 && mask()[WMASK_EQUIP + 1 + s] ? 1 + s : 0;
    tick();
    for (int k = 0; k < OSRS_WORN_SLOTS; k++)
        if (AG->worn.obj[k] == obj(name)) return 1;
    return 0;
}

static int take(const char* name) {
    uint32_t before = held(name);
    for (int t = 0; t < 4 && held(name) == before; t++) {
        click(obj_take_class(obj(name)), NULL, 0);
        tick();
    }
    return held(name) == before + 1;
}

/** Walk class to the tile (dx, dy) from the agent. */
static int walk(int dx, int dy) {
    int c = WACT_WALK + (dx + WOBS_GRID_R) * WOBS_GRID + dy + WOBS_GRID_R;
    if (!mask()[WMASK_PRIMARY + c]) return 0;
    return click(c, NULL, 0);
}

/** Walks two tiles north across the south edge (row y0) of an area from the first open tile below it. */
static int walk_into(int x0, int x1, int y0, int plane) {
    for (int x = x0; x <= x1; x++) {
        if (!world_step_mask(W, (uint32_t)x, (uint32_t)y0 - 1, (uint32_t)plane) || !world_step_mask(W, (uint32_t)x, (uint32_t)y0 + 1, (uint32_t)plane))
            continue;
        place(x, y0 - 1, plane);
        if (walk(0, 2) && AG->p.y >= y0) return 1;
    }
    return 0;
}

/** Attack class on static spawn i each time the interaction ended, until the agent's kill count moves (auto retaliate is off; the spawn
    respawns at once, so it is not watched for absence). */
static int kill_npc(uint32_t i) {
    uint32_t kills = W->tally[0].kills;
    for (int t = 0; t < 1000 && W->tally[0].kills == kills; t++) {
        if (AG->ix.kind == WORLD_TARGET_NONE && W->npcs[i].mode != WORLD_NPC_DYING) act[WHEAD_PRIMARY] = npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op);
        tick();
    }
    return W->tally[0].kills == kills + 1;
}

/** Standard-book SPELL class (0-based) of the Surge of element. */
static int surge_class(SkillSpellElement element) {
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++) {
        const SkillSpell* s = &SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].aux];
        if (s->type == SKILL_SPELL_COMBAT && s->tier == 4 && s->element == element) return k;
    }
    world_abort("dt heads: no surge of that element");
    return -1;
}

/** Casts SPELL class k (selection, then the NPC's op-1 class) on spawn i until it dies. */
static int cast_kill(int k, uint32_t i) {
    uint32_t kills = W->tally[0].kills;
    for (int n = 0; n < 200 && world_npc_active(W, i) && W->npcs[i].mode != WORLD_NPC_DYING; n++) {
        for (int t = 0; t < 12 && !(AG->action_delay <= W->tick && mask()[WMASK_SPELL + 1 + k]); t++) tick();
        if (!world_npc_active(W, i) || !mask()[WMASK_SPELL + 1 + k]) break;
        act[WHEAD_SPELL] = k + 1;
        tick();
        act[WHEAD_PRIMARY] = npc_class(i, 1);
        if (!act[WHEAD_PRIMARY]) printf("  cast %d on %u: no class under the selection\n", k, i);
        tick();
        for (int t = 0; t < 8 && AG->c.out_n; t++) tick();
    }
    for (int t = 0; t < 30 && world_npc_active(W, i); t++) tick();
    return !world_npc_active(W, i) && W->tally[0].kills > kills;
}

static void prereqs(int skip) {
    const int q[6] = {OSRS_QUEST_TEMPLEOFIKOV, OSRS_QUEST_TROLLSTRONGHOLD, OSRS_QUEST_TOURISTTRAP, OSRS_QUEST_DIGSITE, OSRS_QUEST_WATERFALL,
        OSRS_QUEST_PRIESTINPERIL};
    for (int i = 0; i < 6; i++) osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[q[i]].progress, q[i] == skip ? 0 : OSRS_QUEST_DEFS[q[i]].endstate);
}

#define OPTS(...) (const char* const[]){__VA_ARGS__}, (int)(sizeof((const char* const[]){__VA_ARGS__}) / sizeof(const char*))

static int start(void) {
    prereqs(OSRS_QUEST_PRIESTINPERIL);
    TRY(talk(NPC_ASGARNIA, NULL, 0));
    CHECK(osrs_quest_status(AG->quest, OSRS_QUEST_DESERTTREASURE) == OSRS_QUEST_NOT_STARTED, "a missing prerequisite refuses the start");
    prereqs(-1);
    TRY(talk(NPC_ASGARNIA, OPTS("Do you have any quests?", "Yes.")));
    TRY(var_is(1) && held("four_diamonds_etchings"));
    TRY(talk(NPC_TERRY, NULL, 0));
    TRY(talk(NPC_TERRY, NULL, 0));
    TRY(var_is(3) && held("four_diamonds_translation_primer"));
    TRY(talk(NPC_ASGARNIA, OPTS("Don't read book")));
    TRY(talk(NPC_ASGARNIA, OPTS("Help him")));
    TRY(var_is(5));
    give("coins", 650);
    TRY(talk(NPC_BARTENDER, OPTS("Buy a drink", "Buy a beer")));
    TRY(var_is(6) && held("bandit_brew") && !held("coins"));
    TRY(talk(NPC_BARTENDER, OPTS("I heard about four diamonds...")));
    TRY(talk(NPC_EBLIS_VILLAGE, OPTS("Tell me of The four diamonds of Azzanadra", "Yes", "Yes, I will go get those for you.")));
    TRY(var_is(8));
    give("cert_magic_logs", 12), give("cert_steel_bar", 6), give("cert_molten_glass", 6), give("ashes", 1), give("charcoal", 1), give("bloodrune", 1),
        give("bones", 1);
    TRY(talk(NPC_EBLIS_VILLAGE, NULL, 0));
    TRY(use_on_npc("bones", NPC_EBLIS_VILLAGE));
    TRY(var_is(10));
    TRY(talk(NPC_EBLIS_MIRRORS, NULL, 0));
    TRY(var_is(11));
    return 1;
}

static int smoke(void) {
    give("tinderbox", 1);
    const uint32_t torches[4] = {LOC_TORCH_1, LOC_TORCH_2, LOC_TORCH_3, LOC_TORCH_4};
    for (int i = 0; i < 4; i++) TRY(use_on_loc("tinderbox", find_loc(torches[i], 0), 1));
    WorldLoc chest = find_loc(LOC_BURNT_CHEST, 0);
    TRY(op_loc(chest, 1, 1, NULL, 0));
    TRY(held("fd_firekey"));
    place(3304, 9375, 0);
    TRY(op_loc(find_loc(LOC_FAREED_GATE, osrs_world_pack_tile(3305, 9375, 0)), 1, 0, NULL, 0));
    TRY(AG->p.x == 3305 && !held("fd_firekey"));
    uint32_t fareed = wait_owned(NPC_FAREED);
    TRY(fareed != WORLD_NONE32);
    TRY(cast_kill(surge_class(SKILL_ELEMENT_WATER), fareed));
    TRY(wait_held("fd_diamond_fire"));
    return 1;
}

static int shadow(void) {
    TRY(talk(NPC_RASOLO, OPTS("Ask about the Diamonds of Azzanadra", "Yes")));
    world_skill_set_level(&AG->p, OSRS_SKILL_THIEVING, 99);
    WorldLoc chest = find_loc(LOC_SECURE_CHEST, 0);
    for (int i = 0; i < 300 && !held("fd_sword_cross"); i++) {
        if (!held("lockpick")) give("lockpick", 1);
        TRY(use_on_loc("lockpick", chest, i == 0));
    }
    TRY(held("fd_sword_cross"));
    TRY(talk(NPC_RASOLO, NULL, 0));
    TRY(held("fd_ring_visibility"));
    TRY(equip("fd_ring_visibility"));
    TRY(op_loc(find_loc(LOC_SHADOW_LADDER, 0), 1, 1, NULL, 0));
    TRY(at_tile(2630, 5071, 0));
    TRY(walk_into(2731, 2748, 5085, 0));
    uint32_t damis = wait_owned(NPC_DAMIS);
    TRY(damis != WORLD_NONE32 && cast_kill(surge_class(SKILL_ELEMENT_FIRE), damis));
    uint32_t tougher = wait_owned(NPC_DAMIS_TOUGHER);
    TRY(tougher != WORLD_NONE32 && cast_kill(surge_class(SKILL_ELEMENT_FIRE), tougher));
    ticks(10);
    TRY(take("fd_dark_diamond"));
    return 1;
}

static int blood(void) {
    TRY(talk(NPC_MALAK, OPTS("I am looking for a special Diamond...", "Yes", "How can I kill Dessous?", "Actually, I don't need to know anything.")));
    WorldLoc trap = find_loc(LOC_DRAYNOR_TRAPDOOR, osrs_world_pack_tile(3118, 3244, 0));
    TRY(op_loc(trap, 1, 1, NULL, 0));
    TRY(at_tile(3118, 9643, 0));
    act[WHEAD_PRIMARY] = WACT_WALK + (WOBS_GRID_R - 1) * WOBS_GRID + WOBS_GRID_R;
    tick();
    tick();
    TRY(at_tile(3117, 9643, 0));
    give("silver_bar", 1);
    TRY(talk(NPC_RUANTUN, NULL, 0));
    TRY(held("fd_silver_pot"));
    TRY(use_on_npc("fd_silver_pot", NPC_HIGH_PRIEST));
    TRY(held("fd_silver_pot_blessed"));
    TRY(talk(NPC_MALAK, NULL, 0));
    TRY(held("fd_silver_pot_blood_blessed"));
    give("garlic", 1), give("pestle_and_mortar", 1), give("spicespot", 1);
    TRY(use_held("pestle_and_mortar", "garlic"));
    TRY(use_held("fd_crushed_garlic", "fd_silver_pot_blood_blessed"));
    TRY(use_held("spicespot", "fd_silver_pot_blood_garlic_blessed"));
    TRY(use_on_loc("fd_silver_pot_blood_garlic_spiced_blessed", find_loc(LOC_VAMPYRE_TOMB, 0), 1));
    uint32_t dessous = wait_owned(NPC_DESSOUS);
    TRY(dessous != WORLD_NONE32 && cast_kill(surge_class(SKILL_ELEMENT_FIRE), dessous));
    ticks(10);
    TRY(talk(NPC_MALAK, NULL, 0));
    TRY(held("fd_blood_diamond"));
    return 1;
}

static int ice(void) {
    give("cake", 1);
    TRY(use_on_npc("cake", NPC_TROLL_CHILD));
    TRY(talk(NPC_TROLL_CHILD, OPTS("Yes")));
    WorldLoc gate = find_loc(LOC_ICEGATE, 0);
    place((int)osrs_world_tile_x(gate.tile) - 1, (int)osrs_world_tile_y(gate.tile), 0);
    TRY(op_loc(gate, 1, 0, NULL, 0));
    TRY(op_loc(gate, 1, 0, NULL, 0));
    TRY(at_tile(2839, 3739, 0));
    for (int k = 0; k < 5; k++) {
        uint32_t i = spawn_of((uint16_t)(NPC_ICE_TROLL_1 + k));
        place_by_npc(i);
        TRY(kill_npc(i));
    }
    ticks(10);
    WorldLoc cave = find_loc(LOC_TROLL_CAVE, 0);
    TRY(op_loc(cave, 1, 1, NULL, 0));
    TRY(at_tile(2874, 3720, 0));
    place(2881, 3757, 0);
    TRY(walk(-1, 0) && at_tile(2880, 3757, 0));
    uint32_t kamil = wait_owned(NPC_KAMIL);
    TRY(kamil != WORLD_NONE32);
    ticks(5);
    TRY(owned_of(NPC_KAMIL) == kamil);
    place(2862, 3756, 0);
    TRY(cast_kill(surge_class(SKILL_ELEMENT_FIRE), kamil));
    ticks(10);
    give("death_spikedboots", 1);
    TRY(equip("death_spikedboots"));
    TRY(op_loc(find_loc(LOC_ICE_LEDGE, osrs_world_pack_tile(2837, 3804, 0)), 1, 1, NULL, 0));
    TRY(at_tile(2838, 3803, 1));
    TRY(op_loc(find_loc(LOC_ICEGATE_TOP, 0), 1, 1, NULL, 0));
    TRY(at_tile(2852, 3810, 2));
    uint32_t dad = spawn_of(NPC_ICE_BLOCK_DAD), mum = spawn_of(NPC_ICE_BLOCK_MUM);
    place_by_npc(dad);
    TRY(click(npc_class(dad, 2), NULL, 0));
    place_by_npc(mum);
    TRY(click(npc_class(mum, 2), NULL, 0));
    TRY(held("fd_icediamond") && AG->plane == 0);
    return 1;
}

static int pyramid(void) {
    TRY(talk(NPC_EBLIS_MIRRORS, NULL, 0));
    TRY(use_on_loc("fd_blood_diamond", find_loc(LOC_OBELISK_BLOOD, 0), 1));
    TRY(use_on_loc("fd_diamond_fire", find_loc(LOC_OBELISK_SMOKE, 0), 1));
    TRY(use_on_loc("fd_icediamond", find_loc(LOC_OBELISK_ICE, 0), 1));
    WorldLoc door = find_loc(LOC_PYRAMID_DOOR, osrs_world_pack_tile(3233, 2899, 0));
    place(3233, 2900, 0);
    TRY(op_loc(door, 1, 0, NULL, 0));
    CHECK(at_tile(3233, 2900, 0), "three obelisks keep the pyramid sealed");
    TRY(use_on_loc("fd_dark_diamond", find_loc(LOC_OBELISK_SHADOW, 0), 1));
    TRY(var_is(13));
    place(3233, 2900, 0);
    TRY(op_loc(door, 1, 0, NULL, 0));
    CHECK(at_tile(3233, 2898, 0), "the pyramid entrance opens with four obelisks");
    uint32_t qp = osrs_quest_points(AG->quest), magic = AG->p.xp_tenths[OSRS_SKILL_MAGIC];
    TRY(talk(NPC_AZZANADRA, NULL, 0));
    tick();
    CHECK(osrs_quest_status(AG->quest, OSRS_QUEST_DESERTTREASURE) == OSRS_QUEST_DONE, "Desert Treasure I done");
    CHECK(osrs_quest_points(AG->quest) - qp == 3, "3 quest points (+%u)", osrs_quest_points(AG->quest) - qp);
    CHECK(AG->p.xp_tenths[OSRS_SKILL_MAGIC] - magic == 200069, "20,006.9 Magic xp (+%u tenths)", AG->p.xp_tenths[OSRS_SKILL_MAGIC] - magic);
    CHECK(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SPELLBOOK) == 1 && obs()[WOBS_SIDE_BOOK] == 64, "Ancient Magicks: varbit 1, obs byte %d",
          obs()[WOBS_SIDE_BOOK]);
    AG->p.current[OSRS_SKILL_PRAYER] = 50;
    WorldLoc altar = find_loc(LOC_ZAROS_ALTAR, 0);
    TRY(op_loc(altar, 1, 1, NULL, 0));
    tick();
    CHECK(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SPELLBOOK) == 0 && obs()[WOBS_SIDE_BOOK] == 0 && AG->p.current[OSRS_SKILL_PRAYER] == 0,
          "the altar swaps to the standard book (byte %d) and drains Prayer (%d)", obs()[WOBS_SIDE_BOOK], AG->p.current[OSRS_SKILL_PRAYER]);
    TRY(op_loc(altar, 1, 0, NULL, 0));
    tick();
    CHECK(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SPELLBOOK) == 1 && obs()[WOBS_SIDE_BOOK] == 64, "the altar swaps back to Ancient Magicks");
    return 1;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = &v.envs[0], W = E->world, AG = &W->agents[0], OA = &E->obs->agents[0];
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&AG->p, (OsrsSkill)k, 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_THIEVING, 53);
    world_skill_set_level(&AG->p, OSRS_SKILL_FIREMAKING, 50);
    world_skill_set_level(&AG->p, OSRS_SKILL_SLAYER, 10);
    osrs_obj_inv_clear(&AG->inv);
    AG->c.auto_retaliate = 0;
    const char* runes[] = {"waterrune", "airrune", "firerune", "wrathrune"};
    for (size_t r = 0; r < sizeof(runes) / sizeof(runes[0]); r++) give(runes[r], 10000);
    tick();

    int (*part[])(void) = {start, smoke, shadow, blood, ice, pyramid};
    const char* names[] = {"start", "smoke diamond", "shadow diamond", "blood diamond", "ice diamond", "pyramid"};
    for (int p = 0; p < 6; p++) {
        uint32_t t0 = W->tick;
        int ok = part[p]();
        printf("%-15s %s in %u ticks, progress %u\n", names[p], ok ? "played" : "STOPPED", W->tick - t0,
               osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE].progress));
        if (!ok) break;
    }
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
