/* Heads-driven test fixture: one osrs_world env agent stepped through its action heads (every class checked against the mask, decoded by
   wobs_decode, stepped by puf_step), setup placement next to targets, and classes picked from the observation. Include once per test. */
#ifndef OSRS_WORLD_HEADS_FIXTURE_H
#define OSRS_WORLD_HEADS_FIXTURE_H

#include <stdarg.h>

#include "ocean/osrs/tests/world_env_fixture.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_text_generated.h"

static OSRS_THREAD_LOCAL int fails, checks;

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

/* Thread-local so independent envs can be driven from parallel threads. AI is the driven agent (AG, OA its sim and obs records), every
   other agent sends noops; tick_hook runs after every step. */
static OSRS_THREAD_LOCAL Env* E;
static OSRS_THREAD_LOCAL World* W;
static OSRS_THREAD_LOCAL WorldAgent* AG;
static OSRS_THREAD_LOCAL const WobsAgent* OA;
static OSRS_THREAD_LOCAL int AI;
static OSRS_THREAD_LOCAL int act[WHEAD_N];
static OSRS_THREAD_LOCAL int illegal;
static OSRS_THREAD_LOCAL void (*tick_hook)(void);

static void tick(void);

static const unsigned char* mask_now(void) { return E->agents[AI].action_mask; }

/** Wait up to 50 ticks for server actions. Resolve slots only after this returns: the observation may have changed. */
static const unsigned char* mask(void) {
    for (int t = 0; t < 50 && AG->delay_state == WORLD_DELAY_ACTIVE; t++) tick();
    return mask_now();
}
static const uint8_t* obs(void) { return E->agents[AI].observations; }

/** Drives agent i from the next tick on. */
static void drive(int i) { AI = i, AG = &W->agents[i], OA = &E->obs->agents[i]; }

/** Bind a fresh world without taking the script's first tick. The caller owns the vector. */
static WenvVec heads_world(int agents, const char* const* over, int n_over) {
    WenvVec v = wenv_make(1, agents, 1, over, n_over);
    E = &v.envs[0], W = E->world;
    drive(0);
    return v;
}

static WenvVec heads_solo(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    return heads_world(1, over, 2);
}

static uint16_t obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    fprintf(stderr, "no obj %s\n", name);
    world_abort("heads fixture: no obj of that name");
    return OSRS_OBJ_NONE;
}

static uint32_t held(uint16_t obj) { return osrs_obj_inv_count(&AG->inv, obj); }
static uint32_t xp(OsrsSkill s) { return AG->p.xp_tenths[s]; }

static void tick(void) {
    for (int h = 0; h < WHEAD_N; h++) {
        if (act[h] < 0 || act[h] >= WENV_ACT_SIZES[h] || !mask_now()[WMASK_AT[h] + act[h]]) {
            illegal++;
            fprintf(stderr, "tick %u head %d class %d is masked\n", W->tick, h, act[h]);
            act[h] = 0;
        }
        E->agents[AI].actions[h] = (float)act[h];
    }
    puf_step(E);
    memset(E->agents[AI].actions, 0, sizeof(float) * WHEAD_N);
    memset(act, 0, sizeof(act));
    if (tick_hook) tick_hook();
}

static void ticks(int n) {
    for (int t = 0; t < n; t++) tick();
}

#define UNTIL(cond, n)                               \
    do {                                             \
        for (int t_ = 0; t_ < (n) && !(cond); t_++) tick(); \
    } while (0)

static int cheb(int ax, int ay, int bx, int by) {
    int dx = abs(ax - bx), dy = abs(ay - by);
    return dx > dy ? dx : dy;
}

static int inv_slot(uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (AG->inv.obj[i] == obj) return i;
    return -1;
}

static void take_all(uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (AG->inv.obj[i] == obj) AG->inv.obj[i] = OSRS_OBJ_NONE, AG->inv.count[i] = 0, AG->inv.rev = osrs_rev_next(AG->inv.rev);
}

/* ---- placement next to a resource (setup only: the click that follows is the agent's) ---- */

static uint32_t loc_tile(uint32_t i) { return world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile); }

static WorldLoc static_loc(uint32_t i) { return (WorldLoc){i, loc_tile(i), W->s->locs[i].def, W->s->locs[i].shape_angle}; }

/** Static placement nearest (x, y) on plane whose def passes pred, src WORLD_NONE32 for none. */
static WorldLoc nearest_loc(int x, int y, int plane, int (*pred)(uint32_t i, uint16_t def)) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        uint32_t t = loc_tile(i);
        int d = cheb((int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), x, y);
        if ((int)osrs_world_tile_plane(t) != plane || d >= best_d || !pred(i, W->s->locs[i].def)) continue;
        best = static_loc(i), best_d = d;
    }
    return best;
}

/** Expand the search box in x-major order. Only the first reachable tile moves the agent and advances the observation. */
static int place_for_op(const WorldTarget* t, WorldRect box, uint8_t plane, int radius) {
    WorldAgent probe = *AG;
    probe.plane = plane;
    for (int d = 1; d <= radius; d++)
        for (int x = box.x - d; x < box.x + box.w + d; x++)
            for (int y = box.y - d; y < box.y + box.h + d; y++) {
                if (!world_step_mask(W, (uint32_t)x, (uint32_t)y, plane)) continue;
                probe.p.x = x, probe.p.y = y;
                if (!world_target_op_reach(W, &probe, t)) continue;
                world_agent_place(W, (uint32_t)AI, (uint32_t)x, (uint32_t)y, plane);
                tick();
                return 1;
            }
    return 0;
}

static int place_by_loc(WorldLoc l, int r) {
    const WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .shape_angle = l.shape_angle};
    /* Search around the anchor and its +1 neighbours, independent of the loc's actual footprint. */
    WorldRect box = {(int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile), 2, 2};
    return place_for_op(&t, box, (uint8_t)osrs_world_tile_plane(l.tile), r);
}

static void place_at(int x, int y, int plane) {
    for (int d = 0; d < 6; d++)
        for (int dx = -d; dx <= d; dx++)
            for (int dy = -d; dy <= d; dy++)
                if (world_step_mask(W, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane)) {
                    world_agent_place(W, (uint32_t)AI, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane);
                    tick();
                    return;
                }
    world_abort("heads fixture: no walkable tile near the placement");
}

/* ---- classes from the observation ---- */

static int loc_k(uint32_t tile, uint16_t def) {
    for (int k = 0; k < OA->n_loc; k++)
        if (OA->loc[k].tile == tile && OA->loc[k].def == def) return k;
    return -1;
}

/** PRIMARY class of op on the loc slot showing (tile, def), 0 when it is not in a slot or the mask refuses the op. */
static int loc_class(WorldLoc l, int op) {
    if (op < 1 || op > WOBS_OPS) return 0;
    const uint8_t* m = mask() + WMASK_PRIMARY;
    for (int k = 0; k < OA->n_loc; k++) {
        int c = WACT_LOC + k * WOBS_OPS + op - 1;
        if (OA->loc[k].tile == l.tile && OA->loc[k].def == l.def && m[c]) return c;
    }
    return 0;
}

/** The first allowed op class of the loc slot showing (tile, def), 0 for none. */
static int loc_any_class(WorldLoc l) {
    for (int op = 1; op <= WOBS_OPS; op++) {
        int c = loc_class(l, op);
        if (c) return c;
    }
    return 0;
}

/** Why a loc is or is not in the slots: its client ops, owned ops, slot. */
static void loc_debug(const char* what, WorldLoc l) {
    uint16_t shown = osrs_world_loc_shown(W->s, l.def);
    uint8_t shows = 0;
    for (int op = 0; op < WOBS_OPS && shown != WORLD_NONE16; op++) shows |= (uint8_t)((wtab_kind(WORLD_ENV_LOC[shown], op) != 0) << op);
    printf("  [%s] loc def %u (cache %u, shown %u, use %u) at %u,%u,%u: client ops 0x%x, owned ops 0x%x, slot %d of %u, agent at %d,%d,%d\n", what, l.def,
           W->s->loc_def_cache_id[l.def], shown, E->obs->st->loc_use[l.def], osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), osrs_world_tile_plane(l.tile),
           shows, E->obs->st->loc_ops[l.def], loc_k(l.tile, l.def), OA->n_loc, AG->p.x, AG->p.y, AG->plane);
}

static int npc_class_in(const uint8_t* m, uint32_t spawn, int op) {
    for (int k = 0; k < OA->n_npc; k++) {
        int c = WACT_NPC + k * WOBS_OPS + op - 1;
        if (OA->npc[k].idx == spawn && m[WMASK_PRIMARY + c]) return c;
    }
    return 0;
}

static int npc_class(uint32_t spawn, int op) {
    if (op < 1 || op > WOBS_OPS) return 0;
    return npc_class_in(mask(), spawn, op);
}

static int obj_take_class(uint16_t obj) {
    const uint8_t* m = mask() + WMASK_PRIMARY;
    for (int k = 0; k < OA->n_obj; k++) {
        int c = WACT_OBJ + k * WOBS_OPS + 2; /* Ground op 3 is Take, not Light or Use. */
        if (OA->obj[k].obj == obj && m[c]) return c;
    }
    return 0;
}

/** First visible copy with this action. Use on the selected slot is Cancel, never an item target. */
static int inv_action_slot(uint16_t obj, const uint8_t* slots, int stride) {
    for (int k = 0; k < WOBS_INV; k++) {
        const uint8_t* r = obs() + WOBS_INV_AT + k * WOBS_INV_BYTES;
        if (slots[k * stride] && !r[3] && r[0] + 256 * r[1] == obj + 1) return k;
    }
    return -1;
}

static int clear_item_selection(void) {
    if (OA->sel != WOBS_SEL_ITEM) return 1;
    int c = WACT_INV_USE + OA->sel_slot;
    if (!mask_now()[WMASK_INV + c]) return 0;
    act[WHEAD_INV] = c;
    tick();
    return OA->sel == WOBS_SEL_NONE;
}

/** INV class of iop on the slot holding obj, 0 when masked. A selected item masks every iop, so its Use is clicked again first (one tick). */
static int inv_class(uint16_t obj, int iop) {
    if (iop < 1 || iop > WOBS_OPS || !clear_item_selection()) return 0;
    int s = inv_action_slot(obj, mask() + WMASK_INV + iop, WOBS_OPS);
    return s < 0 ? 0 : s * WOBS_OPS + iop;
}

static int inv_click(uint16_t obj, int iop) {
    int c = inv_class(obj, iop);
    if (!c) return 0;
    act[WHEAD_INV] = c;
    tick();
    return 1;
}

/** Selects obj through INV Use (one tick); never target it with a previous item or spell. */
static int select_item(uint16_t obj) {
    const uint8_t* use = mask() + WMASK_INV + WACT_INV_USE;
    if (OA->sel != WOBS_SEL_NONE) return 0;
    int s = inv_action_slot(obj, use, 1);
    if (s < 0) return 0;
    act[WHEAD_INV] = WACT_INV_USE + s;
    tick();
    return OA->sel == WOBS_SEL_ITEM && OA->sel_slot == s && OA->sel_obj == obj;
}

/** Uses obj on a distinct held target (one tick each). */
static int use_on_item(uint16_t obj, uint16_t on) {
    if (!select_item(obj)) return 0;
    int s = inv_action_slot(on, mask() + WMASK_INV + WACT_INV_USE, 1);
    if (s < 0 || OA->sel != WOBS_SEL_ITEM || OA->sel_obj != obj) return 0;
    act[WHEAD_INV] = WACT_INV_USE + s;
    tick();
    return 1;
}

/** Uses obj on loc l (select, then the loc slot's op 1 class under the selection). */
static int use_on_loc(uint16_t obj, WorldLoc l) {
    if (!select_item(obj)) return 0;
    int c = loc_class(l, 1);
    if (!c || OA->sel != WOBS_SEL_ITEM || OA->sel_obj != obj) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    return 1;
}

/** Selects obj and clicks the npc's op 1. The caller checks the resulting interaction. */
static int use_on_npc(uint16_t obj, uint32_t spawn) {
    if (!select_item(obj)) return 0;
    int c = npc_class(spawn, 1);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    return 1;
}

static int find_window_slot(uint16_t obj, int clickable) {
    for (int k = 0; k < WOBS_WIN; k++) {
        const uint8_t* r = obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
        if (r[0] + 256 * r[1] == obj + 1 && (!clickable || mask_now()[WMASK_IFACE + WIF_WIN + k])) return k;
    }
    return -1;
}

/** Visible even on read-only pages, such as a quest's item gift. */
static int window_slot(uint16_t obj) { return find_window_slot(obj, 0); }

/** Make-X: the window slot showing product, COUNT amt. */
static int make(uint16_t product, int amt) {
    if (amt < 0 || amt >= WE_AMT_COUNT) return 0;
    UNTIL(AG->modal == WORLD_MODAL_MAKE, 10);
    const uint8_t* m = mask();
    if (AG->modal != WORLD_MODAL_MAKE || !m[WMASK_COUNT + amt + 1]) return 0;
    int k = find_window_slot(product, 1);
    if (k < 0) return 0;
    act[WHEAD_IFACE] = WIF_WIN + k;
    act[WHEAD_COUNT] = amt + 1;
    tick();
    return 1;
}

/* ---- per-skill evidence ---- */

typedef struct {
    const char* skill;
    int works;
    char note[256];
} Row;

static OSRS_THREAD_LOCAL Row rows[48];
static OSRS_THREAD_LOCAL int n_rows;

static void report(const char* skill, int works, const char* fmt, ...) {
    Row* r = &rows[n_rows++];
    r->skill = skill, r->works = works;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(r->note, sizeof(r->note), fmt, ap);
    va_end(ap);
    CHECK(works, "%s: %s", skill, r->note);
}

/** Seq the sim started on the agent at or after tick since (0 when none). */
static uint16_t anim_since(uint32_t since) { return AG->cold->anim_tick >= since ? AG->cold->anim : 0; }

static uint32_t nearest_npc_named(int x, int y, const char* name, int (*ok)(uint32_t spawn)) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const WorldNpc* n = &W->npcs[i];
        int d = cheb(n->x, n->y, x, y);
        if (n->plane || d >= best_d || !world_npc_targetable(n)) continue;
        uint16_t def = W->combat.npc[i].def;
        if ((def == WORLD_NONE16 || strcmp(OSRS_NPC_DEF_NAMES[def][0], name)) && (!ok || !ok(i))) continue;
        best = i, best_d = d;
    }
    return best;
}

static OSRS_THREAD_LOCAL int shots, far_shots;

/** Attack class clicks on spawn i (each time the interaction ended) until it dies or n ticks pass; counts the agent's ranged shots and
    the ones fired from more than a tile away. */
static int kill_npc(uint32_t i, int n) {
    uint32_t kills = W->tally[AI].kills;
    for (int t = 0; t < n && W->tally[AI].kills == kills; t++) {
        if (AG->ix.kind == WORLD_TARGET_NONE) act[WHEAD_PRIMARY] = npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op);
        tick();
        for (int e = 0; e < W->combat_event_n; e++) {
            const WorldCombatEvent* ev = &W->combat_events[e];
            if (ev->kind != WORLD_EVENT_ATTACK || ev->src != (uint32_t)AI || ev->swing != WORLD_SWING_RANGED) continue;
            shots++;
            far_shots += encounter_dist_to_npc(AG->p.x, AG->p.y, W->npcs[i].x, W->npcs[i].y, W->npcs[i].size) > 1;
        }
    }
    return W->tally[AI].kills == kills + 1;
}

/** Equips obj from the inventory through the EQUIP head (after a tick, so the mask has seen it); 1 when it is worn after. */
static int equip(uint16_t obj) {
    tick();
    int s = inv_action_slot(obj, mask() + WMASK_EQUIP + 1, 1);
    if (s < 0) return 0;
    act[WHEAD_EQUIP] = 1 + s;
    tick();
    for (int k = 0; k < OSRS_WORN_SLOTS; k++)
        if (AG->worn.obj[k] == obj) return 1;
    return 0;
}

static uint32_t spawn_of(uint16_t npc) {
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->s->npc_spawns[i].npc == npc) return i;
    world_abort("heads fixture: npc not spawned");
    return WORLD_NONE32;
}

/** Puts the agent on a free tile from which npc spawn i is reachable by op (setup, as place_by_loc). */
static void place_by_npc(uint32_t i) {
    const WorldNpc* n = &W->npcs[i];
    const WorldTarget t = {.handle = i, .type = world_npc_type(W, i), .kind = WORLD_TARGET_NPC};
    if (!place_for_op(&t, world_target_rect(W, &t), n->plane, 3)) place_at(n->x, n->y, n->plane);
}

/** Talk-to (or op) npc spawn i through its class until a dialogue opens. */
static int talk(uint32_t i, int op) {
    if (AG->modal == WORLD_MODAL_DIALOG || OA->sel != WOBS_SEL_NONE) return 0;
    place_by_npc(i);
    for (int attempt = 0; attempt < 4 && AG->modal != WORLD_MODAL_DIALOG; attempt++) {
        int c = npc_class(i, op);
        if (!c) {
            ticks(2);
            continue;
        }
        act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(AG->modal == WORLD_MODAL_DIALOG || AG->ix.kind == WORLD_TARGET_NONE, 30);
        if (AG->modal == WORLD_MODAL_DIALOG) return 1;
    }
    printf("  talk to spawn %u (npc %u) op %d at %d,%d,%d: no dialogue from click\n", i, W->s->npc_spawns[i].npc, op, W->npcs[i].x,
           W->npcs[i].y, W->npcs[i].plane);
    return 0;
}

static int quest_menu(void) {
    const uint8_t* h = obs() + WOBS_MH_AT + WOBS_MH_A;
    return AG->modal == WORLD_MODAL_DIALOG && h[1] == 255 && h[2] == OSRS_QN_MENU * 32;
}

/** Queue the first preferred answer displayed on an enabled quest menu button. */
static int pick_option(const char* const* options, int n) {
    const uint8_t* choices = mask() + WMASK_IFACE + WIF_WIN;
    if (!quest_menu()) return 0;
    int count = obs()[WOBS_MH_AT + WOBS_MH_A];
    for (int o = 0; o < n; o++)
        for (int k = 0; k < count; k++) {
            if (!choices[k]) continue;
            const uint8_t* r = obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
            unsigned text = r[4] + 256u * r[5];
            if (!text || text > sizeof(OSRS_QUEST_STRINGS) / sizeof(OSRS_QUEST_STRINGS[0])) world_abort("invalid dialogue option text");
            if (!strcmp(OSRS_QUEST_STRINGS[text - 1], options[o])) {
                act[WHEAD_IFACE] = WIF_WIN + k;
                return 1;
            }
        }
    return 0;
}

/** Pages auto-continue; at a menu picks the first option listed in options (IFACE window class). 1 when the dialogue closed. */
static int dialog(const char* const* options, int n) {
    for (int t = 0; t < 200; t++) {
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node == OSRS_QUEST_NODE_END && AG->modal == WORLD_MODAL_NONE) return 1;
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            if (!pick_option(options, n)) {
                printf("  dialogue menu without a listed option:");
                for (int k = 0; k < m->a; k++) printf(" [%s]", OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text]);
                printf("\n");
                return 0;
            }
        }
        tick();
    }
    return 0;
}

static int near_xy(int x, int y, int plane, int r) { return AG->plane == plane && cheb(AG->p.x, AG->p.y, x, y) <= r; }


#endif
