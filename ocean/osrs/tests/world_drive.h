/* Scripted play of one osrs_world agent through its action heads only (world_heads_fixture.h: every class checked against the mask, no
   placement, no state writes): long-distance travel over the engine's travel graph (world_reach_graph.h), banks, shops, the GE, trades,
   fights. Scripts read sim state to decide, act through classes. A goal runs in its own env under a tick budget; dv_fail records why it
   stopped. Thread-local, so goals run in parallel threads. */
#ifndef OSRS_WORLD_DRIVE_H
#define OSRS_WORLD_DRIVE_H

#include <setjmp.h>

#include "ocean/osrs/tests/world_heads_fixture.h"
#include "ocean/osrs/tests/world_ge_fixture.h"
#include "ocean/osrs_world/world_bot.h"

static World* RG_W;
static WorldAgent* RG_AG;
#define W RG_W
#define AG RG_AG
#include "ocean/osrs/tests/world_reach_graph.h"
#undef W
#undef AG

/* ---- goal state ---- */

static uint16_t COINS;
static WbotStatic* DV_BS;
static OSRS_THREAD_LOCAL jmp_buf dv_jmp;
static OSRS_THREAD_LOCAL uint32_t dv_t0, dv_budget;
static OSRS_THREAD_LOCAL char dv_why[256];
static OSRS_THREAD_LOCAL int dv_trace;
static OSRS_THREAD_LOCAL const char* dv_where;

/** Records why the goal stopped (the last call wins) and returns 0. */
static int dv_fail(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(dv_why, sizeof(dv_why), fmt, ap);
    va_end(ap);
    if (dv_trace) printf("  [t=%u at %d,%d,%d] fail: %s\n", W->tick - dv_t0, AG->p.x, AG->p.y, AG->plane, dv_why);
    return 0;
}

static void dv_note(const char* fmt, ...) {
    if (!dv_trace) return;
    va_list ap;
    va_start(ap, fmt);
    printf("  [t=%u at %d,%d,%d] ", W->tick - dv_t0, AG->p.x, AG->p.y, AG->plane);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}

static OSRS_THREAD_LOCAL uint32_t dv_deaths_seen[WORLD_MAX_AGENTS];

static OSRS_THREAD_LOCAL int dv_last_x, dv_last_y, dv_last_food;

static void dv_budget_hook(void) {
    if (dv_trace && W->tally[AI].deaths != dv_deaths_seen[AI]) {
        dv_deaths_seen[AI] = W->tally[AI].deaths;
        uint32_t k = AG->c.aggr_npc;
        printf("  [t=%u agent %u] died at %d,%d with %d food; last attacker spawn %u npc %u\n", W->tick - dv_t0, AI, dv_last_x, dv_last_y, dv_last_food, k,
               k < W->s->npc_spawn_count ? W->s->npc_spawns[k].npc : 0);
    }
    if (dv_trace && AG->c.life == WORLD_LIFE_ALIVE) {
        dv_last_x = AG->p.x, dv_last_y = AG->p.y, dv_last_food = 0;
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) dv_last_food += mask_now()[WMASK_EAT + 1 + i];
    }
    if (dv_trace && (W->tick - dv_t0) % 20000 == 0)
        printf("  [t=%u at %d,%d,%d] att %d str %d def %d hp %d/%d thieving %d, coins %u, %d free slots, last in %s\n", W->tick - dv_t0, AG->p.x, AG->p.y, AG->plane,
               AG->p.base[OSRS_SKILL_ATTACK], AG->p.base[OSRS_SKILL_STRENGTH], AG->p.base[OSRS_SKILL_DEFENCE], AG->p.current[OSRS_SKILL_HITPOINTS],
               AG->p.base[OSRS_SKILL_HITPOINTS], AG->p.base[OSRS_SKILL_THIEVING], osrs_obj_inv_count(&AG->inv, WORLD_ENV_COINS), osrs_obj_inv_free_slots(&AG->inv), dv_where);
    if (W->tick - dv_t0 > dv_budget) {
        snprintf(dv_why + strlen(dv_why), sizeof(dv_why) - strlen(dv_why), "%sout of budget (%u ticks)", dv_why[0] ? "; " : "", dv_budget);
        longjmp(dv_jmp, 1);
    }
}

#define DV_TRY(x)                \
    do {                         \
        if (!(x)) return 0;      \
    } while (0)

static uint32_t coins(void) { return held(COINS); }

static int busy(void) { return AG->route_i < AG->route_n || AG->delay_state != WORLD_DELAY_NONE || AG->ix.kind != WORLD_TARGET_NONE; }

/* Edible objs upkeep never eats this goal (quest ingredients: onions, cabbages, pies). */
static OSRS_THREAD_LOCAL uint16_t dv_no_eat[8];
static OSRS_THREAD_LOCAL int dv_n_no_eat;
/* The prayer upkeep keeps on, -1 for none. */
static OSRS_THREAD_LOCAL int dv_prayer = -1;

static int dv_eat_never(uint16_t obj) {
    for (int k = 0; k < dv_n_no_eat; k++)
        if (dv_no_eat[k] == obj) return 1;
    return 0;
}

static uint32_t attacker(void);

/** The inventory slot of food upkeep may eat this goal, -1 for none. */
static int edible_slot(void) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (mask()[WMASK_EAT + 1 + i] && !dv_eat_never(AG->inv.obj[i])) return i;
    return -1;
}

/** Run on above 30% energy, dv_prayer on (a prayer or super restore drunk below 10 points), a super or stat restore drunk when a combat
    skill is drained 9 levels (the Ice Path chill), eat at half Hitpoints or at the max hit of the npc
    attacking: SIDE, DRINK and EAT classes added to this tick's act. */
static void upkeep(void) {
    WbotView v;
    wbot_view(&v, obs());
    if (!v.run_on && v.run_pct >= 30 && mask()[WMASK_SIDE + WACT_SIDE_RUN]) act[WHEAD_SIDE] = WACT_SIDE_RUN;
    if (dv_prayer >= 0 && !act[WHEAD_SIDE] && !(AG->c.prayers & OSRS_PRAYER_BIT(dv_prayer)) && mask()[WMASK_SIDE + WACT_SIDE_PRAYER + dv_prayer])
        act[WHEAD_SIDE] = WACT_SIDE_PRAYER + dv_prayer;
    static const OsrsSkill FIGHT[5] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};
    static const char* const RESTORE[3] = {"prayerrestore", "2restore", "statrestore"};
    int pray = dv_prayer >= 0 && AG->p.current[OSRS_SKILL_PRAYER] < 10, drained = 0;
    for (int k = 0; k < 5; k++) drained |= AG->p.current[FIGHT[k]] + 8 < AG->p.base[FIGHT[k]];
    for (int n = 0; n < 12; n++) {
        if (n / 4 == 0 ? !pray : n / 4 == 1 ? !pray && !drained : !drained) continue;
        char name[32];
        snprintf(name, sizeof(name), "%ddose%s", n % 4 + 1, RESTORE[n / 4]);
        int s = inv_action_slot(obj_named(name), mask() + WMASK_DRINK + 1, 1);
        if (s >= 0) act[WHEAD_DRINK] = 1 + s;
    }
    uint32_t a = attacker();
    int low = AG->p.base[OSRS_SKILL_HITPOINTS] / 2, hit = a == WORLD_NONE32 ? 0 : OSRS_NPC_DEFS[W->combat.npc[a].def].max_hit;
    int food = edible_slot();
    int eat_at = hit > low ? hit : low;
    if (eat_at >= AG->p.base[OSRS_SKILL_HITPOINTS]) eat_at = AG->p.base[OSRS_SKILL_HITPOINTS] - 1;
    if (AG->p.current[OSRS_SKILL_HITPOINTS] <= eat_at && food >= 0) act[WHEAD_EAT] = 1 + food;
}

static void wait_idle(int n) { UNTIL(!busy() && AG->modal != WORLD_MODAL_DIALOG, n); }

/** Auto retaliate on or off through its SIDE button (a fresh account has it on; off lets travel run past aggressive NPCs). */
static void retaliate(int on) {
    if ((obs()[WOBS_SIDE_RETALIATE] != 255) == on || !mask()[WMASK_SIDE + WACT_SIDE_RETALIATE]) return;
    act[WHEAD_SIDE] = WACT_SIDE_RETALIATE;
    tick();
}

/* ---- travel: super components (static components joined by doors) and the non-door engine edges between them ---- */

/* The Wilderness Ditch's Cross locs: the long ditch, and its eastern stretch whose far side (3329,3523) is still level 0. */
#define DV_LOC_WILDERNESS_DITCH(loc) ((loc) == 23271u || (loc) == 50652u)
#define DV_EDGE_COST 8
#define DV_FARE_TILES 30

static uint32_t *nv_super, *nv_first, *nv_by_from, nv_n_super;
/* Per edge: its has obj (a held requirement) is sold in a shop, so a route may take it after buying one (go). */
static uint8_t* nv_buy;

static uint32_t nv_find(uint32_t c) {
    while (nv_super[c] != c) c = nv_super[c] = nv_super[nv_super[c]];
    return c;
}

static int nv_cmp(const void* a, const void* b) {
    uint32_t ia = *(const uint32_t*)a, ib = *(const uint32_t*)b;
    uint32_t x = nv_super[edges[ia].from], y = nv_super[edges[ib].from];
    return x != y ? (x < y ? -1 : 1) : ia < ib ? -1 : ia > ib;
}

/** Builds the travel graph on w (agent 0 is moved and restored). Once per process, before any goal thread (drive_setup). */
static void nav_build(World* w) {
    RG_W = w, RG_AG = &w->agents[0], M = &w->reach->baked;
    WorldAgent saved = *RG_AG;
    build();
    *RG_AG = saved;
    nv_n_super = rg_components() + 1;
    nv_super = (uint32_t*)malloc(sizeof(uint32_t) * nv_n_super);
    for (uint32_t c = 0; c < nv_n_super; c++) nv_super[c] = c;
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_edges; i++)
        if (edges[i].kind == RE_DOOR) {
            uint32_t a = nv_find(edges[i].from), b = nv_find(edges[i].to);
            if (a != b) nv_super[a] = b;
        }
    for (uint32_t c = 0; c < nv_n_super; c++) nv_super[c] = nv_find(c);
    nv_by_from = (uint32_t*)malloc(sizeof(uint32_t) * n_edges);
    for (uint32_t i = 0; i < n_edges; i++)
        if (edges[i].kind != RE_DOOR && nv_super[edges[i].from] != nv_super[edges[i].to]) nv_by_from[n++] = i;
    qsort(nv_by_from, n, sizeof(uint32_t), nv_cmp);
    nv_first = (uint32_t*)calloc((size_t)nv_n_super + 1, sizeof(uint32_t));
    for (uint32_t k = 0; k < n; k++) nv_first[nv_super[edges[nv_by_from[k]].from] + 1]++;
    for (uint32_t c = 0; c < nv_n_super; c++) nv_first[c + 1] += nv_first[c];
    nv_buy = (uint8_t*)calloc(n_edges, 1);
    for (uint32_t k = 0; k < n_edges; k++)
        for (uint32_t r = 0; edges[k].has != OSRS_OBJ_NONE && r < sizeof(WS_ROWS) / sizeof(WS_ROWS[0]) && !nv_buy[k]; r++)
            nv_buy[k] = WS_ROWS[r].obj == edges[k].has && WS_ROWS[r].stock > 0;
    printf("travel graph: %u components, %u edges, %u between door-joined components\n", rg_components(), n_edges, n);
}

static uint32_t tile_of(int x, int y, int plane) { return osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane); }
static int tx(uint32_t t) { return (int)osrs_world_tile_x(t); }
static int ty(uint32_t t) { return (int)osrs_world_tile_y(t); }
static int tp(uint32_t t) { return (int)osrs_world_tile_plane(t); }
static int tile_cheb(uint32_t a, uint32_t b) { return cheb(tx(a), ty(a), tx(b), ty(b)) + (tp(a) != tp(b)) * 4096; }

/* Per thread: Dijkstra over arrivals (edge k: at edges[k].dest), banned edges of this goal, the Wilderness switch. */
static OSRS_THREAD_LOCAL uint32_t *nv_dist, *nv_prev;
typedef struct {
    uint32_t d, c;
} NvItem;

static OSRS_THREAD_LOCAL NvItem* nv_heap;
static OSRS_THREAD_LOCAL uint32_t nv_heap_n, nv_heap_cap;
#define DV_BANNED 64
static OSRS_THREAD_LOCAL uint32_t nv_banned[DV_BANNED], nv_n_banned;
static OSRS_THREAD_LOCAL int nv_wilderness, nv_explain, nv_fares_free;

static void nv_push(uint32_t d, uint32_t c) {
    if (nv_heap_n == nv_heap_cap) nv_heap = (NvItem*)realloc(nv_heap, sizeof(NvItem) * (nv_heap_cap = nv_heap_cap ? nv_heap_cap * 2 : 65536));
    uint32_t i = nv_heap_n++;
    for (; i && nv_heap[(i - 1) / 2].d > d; i = (i - 1) / 2) nv_heap[i] = nv_heap[(i - 1) / 2];
    nv_heap[i] = (NvItem){d, c};
}

static NvItem nv_pop(void) {
    NvItem top = nv_heap[0], last = nv_heap[--nv_heap_n];
    uint32_t i = 0;
    for (uint32_t k; (k = 2 * i + 1) < nv_heap_n; i = k) {
        if (k + 1 < nv_heap_n && nv_heap[k + 1].d < nv_heap[k].d) k++;
        if (nv_heap[k].d >= last.d) break;
        nv_heap[i] = nv_heap[k];
    }
    nv_heap[i] = last;
    return top;
}

/** A loc or npc quest edge whose handler reaches its move without a menu or a condition other than holding the edge's obj (a fare):
    one click takes it while that obj is held (coins: both ways of the 30-coin Karamja fare, so the agent is never stranded). */
/* Menu options that accept a crossing's danger warning: a route takes them like a plain step. */
static const char* const DV_CONSENT[] = {"Yeah, that poster doesn't scare me!"};
#define DV_N_CONSENT (int)(sizeof(DV_CONSENT) / sizeof(DV_CONSENT[0]))

static void deselect(void);
static void close_modal(void);

/** The menu option of node m that DV_CONSENT accepts, -1 for none. */
static int nv_consent(const OsrsQuestNode* m) {
    for (int k = 0; k < m->a; k++)
        for (int j = 0; j < DV_N_CONSENT; j++)
            if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], DV_CONSENT[j])) return k;
    return -1;
}

/** 1 when the handler from node n, run from tile at, moves the agent with no menu on the way, 2 when a DV_CONSENT warning is on some way,
    else 0: past HAS branches (has taken), area checks as at decides them, either side of a carried-weight or loc-side check. */
static int nv_plain_from(uint16_t n, uint16_t has, uint32_t at, int steps) {
    for (; n != OSRS_QUEST_NODE_END && steps < 64; steps++) {
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[n];
        if (x->kind == OSRS_QN_BRANCH && x->a == OSRS_QC_IN_AREA) {
            n = world_quest_in_area(&OSRS_QUEST_AREAS[x->b], tx(at), ty(at), tp(at)) ? x->alt : x->next;
            continue;
        }
        if (x->kind == OSRS_QN_BRANCH && (x->a == OSRS_QC_WEIGHT_GE || x->a == OSRS_QC_LOC_SIDE || x->a == OSRS_QC_LOC_AXIS)) {
            int a = nv_plain_from(x->next, has, at, steps + 1), b = nv_plain_from(x->alt, has, at, steps + 1);
            return a && b ? (a > b ? a : b) : a | b;
        }
        if (x->kind == OSRS_QN_MENU && nv_consent(x) >= 0) return nv_plain_from(OSRS_QUEST_OPTIONS[x->b + nv_consent(x)].target, has, at, steps + 1) ? 2 : 0;
        if (x->kind == OSRS_QN_MENU || x->kind == OSRS_QN_LOCK || (x->kind == OSRS_QN_BRANCH && x->a != OSRS_QC_HAS)) return 0;
        if (x->kind == OSRS_QN_EFFECT && (x->a == OSRS_QE_TELEPORT || x->a == OSRS_QE_TELEPORT_REL || x->a == OSRS_QE_PASS_LOC || x->a == OSRS_QE_TRAVERSE)) return 1;
        n = x->kind == OSRS_QN_BRANCH && x->b == has ? x->alt : x->next;
    }
    return 0;
}

/** 0 when a click does not take edge e, 2 when it takes it past a danger warning, else 1. */
static int nv_takes(const REdge* e) {
    if (e->kind == RE_TRAVERSE || e->kind == RE_SHORTCUT) return 1;
    return e->kind == RE_QUEST_LOC || e->kind == RE_QUEST_NPC || e->kind == RE_QUEST_AREA ? nv_plain_from(e->entry, e->has, e->at, 0) : 0;
}

/* nv_takes of every edge, cached for the searches. */
static OSRS_THREAD_LOCAL uint8_t* nv_take;

static void nv_alloc(void) {
    if (nv_dist) return;
    nv_dist = (uint32_t*)malloc(sizeof(uint32_t) * n_edges);
    nv_prev = (uint32_t*)malloc(sizeof(uint32_t) * n_edges);
    nv_take = (uint8_t*)malloc(n_edges);
    for (uint32_t k = 0; k < n_edges; k++) nv_take[k] = (uint8_t)nv_takes(&edges[k]);
}

/** The coins npc travel edge k charges, 0 for any other edge. */
static uint32_t nv_fare(uint32_t k) {
    const REdge* e = &edges[k];
    return e->kind == RE_TRAVERSE && e->t.kind == WORLD_TARGET_NPC ? WORLD_ENV_NPC_TRAVEL_OPT[world_npc_travel(e->t.handle, e->t.op)->first + e->entry].fare
                                                                   : 0;
}

/** Cost of taking edge k: DV_EDGE_COST for what the engine executes (plus an npc travel's fare, DV_FARE_TILES a coin), 2000 past a danger
    warning (the desert: only a goal there crosses); with nv_explain also quest edges (50) and world.bin edges the engine does not take
    (1000). */
static uint32_t nv_edge_cost(uint32_t k) {
    const REdge* e = &edges[k];
    uint32_t fare = nv_fare(k) * DV_FARE_TILES;
    return nv_take[k] == 2 ? 2000 : nv_take[k] ? DV_EDGE_COST + fare : e->kind == RE_DATA ? 1000 : 50;
}

static OSRS_THREAD_LOCAL uint32_t nv_plan, *nv_open_plan, *nv_node_mark, nv_node_gen;
static OSRS_THREAD_LOCAL uint8_t* nv_open;
static OSRS_THREAD_LOCAL uint16_t nv_stack[4096], nv_wrote[256];

/** Whether quest edge k's handler, run from its entry with the agent's quest vars as they are now, can reach the edge's move: a branch on a
    var the handler never writes takes only the side the var gives, every other branch, menu and lock takes both; once per plan. */
static int nv_quest_open(uint32_t k) {
    if (!nv_open) nv_open_plan = (uint32_t*)calloc(n_edges, sizeof(uint32_t)), nv_open = (uint8_t*)calloc(n_edges, 1),
                  nv_node_mark = (uint32_t*)calloc(OSRS_QUEST_NODE_COUNT, sizeof(uint32_t));
    if (nv_open_plan[k] == nv_plan) return nv_open[k];
    const REdge* e = &edges[k];
    int n_wrote = 0, open = 0;
    for (int pass = 0; pass < 2 && !open; pass++) {
        int sp = 0;
        nv_stack[sp++] = e->entry, nv_node_gen++;
        while (sp && !open) {
            uint16_t n = nv_stack[--sp];
            if (n == OSRS_QUEST_NODE_END || nv_node_mark[n] == nv_node_gen) continue;
            nv_node_mark[n] = nv_node_gen;
            const OsrsQuestNode* x = &OSRS_QUEST_NODES[n];
            open = pass && n == e->move;
            if (sp + 5 > 4096) world_abort("nv_quest_open: handler stack over 4096");
            if (x->kind == OSRS_QN_MENU) {
                for (int j = 0; j < x->a; j++) nv_stack[sp++] = OSRS_QUEST_OPTIONS[x->b + j].target;
                continue;
            }
            if (x->kind == OSRS_QN_EFFECT && !pass && (x->a == OSRS_QE_SET_VAR || x->a == OSRS_QE_ADD_VAR || x->a == OSRS_QE_ROLL)) {
                if (n_wrote == 256) world_abort("nv_quest_open: a handler writes over 256 vars");
                nv_wrote[n_wrote++] = x->b;
            }
            int side = -1;
            if (pass && x->kind == OSRS_QN_BRANCH && (x->a == OSRS_QC_VAR_EQ || x->a == OSRS_QC_VAR_GE)) {
                side = world_quest_cond(W, (uint32_t)AI, x, &e->t);
                for (int i = 0; i < n_wrote && side >= 0; i++) side = nv_wrote[i] == x->b ? -1 : side;
            }
            if (x->kind == OSRS_QN_END) continue;
            if (side != 1) nv_stack[sp++] = x->next;
            if (side != 0 && (x->kind == OSRS_QN_BRANCH || x->kind == OSRS_QN_LOCK || (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_QUEUE)))
                nv_stack[sp++] = x->alt;
        }
    }
    nv_open_plan[k] = nv_plan, nv_open[k] = (uint8_t)open;
    return open;
}

/* nv_explain: 0 the engine edges and plain quest edges, 1 every edge (to explain a missing route), 2 every quest loc edge and every use of a
   held obj on a loc (a key on its door) as well. */
static int nv_usable(uint32_t k) {
    const REdge* e = &edges[k];
    if (e->kind == RE_QUEST_LOC && (e->ref == 29495 || e->ref == 29560)) return 0;
    if (nv_explain != 1 && !nv_take[k] &&
        !(nv_explain == 2 && (e->kind == RE_QUEST_LOC || (e->kind == RE_QUEST_USE && e->t.kind == WORLD_TARGET_LOC && held(e->t.use_obj)))))
        return 0;
    if (nv_take[k] && e->has != OSRS_OBJ_NONE && held(e->has) < (e->has == COINS ? 60u : 1u) && !nv_buy[k]) return 0;
    if (e->lacks != OSRS_OBJ_NONE && held(e->lacks)) return 0;
    if (!nv_fares_free && nv_fare(k) > held(COINS)) return 0;
    if (e->move != OSRS_QUEST_NODE_END && !nv_quest_open(k)) return 0;
    for (uint32_t i = 0; i < nv_n_banned; i++) {
        const REdge* b = &edges[nv_banned[i]];
        if (nv_banned[i] == k || (b->kind == e->kind && b->ref == e->ref && b->entry == e->entry && b->t.op == e->t.op &&
                                  b->t.tile == e->t.tile && b->t.handle == e->t.handle && b->t.use_obj == e->t.use_obj &&
                                  nv_super[b->from] == nv_super[e->from]))
            return 0;
    }
    if (!nv_wilderness && (DV_LOC_WILDERNESS_DITCH(e->ref) || (osrs_world_area(W->s, tx(e->dest), ty(e->dest), tp(e->dest)) & OSRS_WORLD_AREA_WILDY_LEVEL)))
        return 0;
    if (e->view != OSRS_QUEST_NONE &&
        world_quest_view(AG, e->t.kind == WORLD_TARGET_NPC ? OSRS_QUEST_MULTI_NPC : OSRS_QUEST_MULTI_LOC, (uint16_t)e->ref) != e->view)
        return 0;
    if (e->kind != RE_TRAVERSE) return 1;
    if (world_req_unmet(AG, e->req)) return 0;
    if (!e->transport || e->t.kind != WORLD_TARGET_LOC) return 1;
    const OsrsWorldEdge* pick = world_traverse_pick(W, &e->t, world_loc_view(W, AG, e->t.type), tx(e->at), ty(e->at), tp(e->at), AG);
    return pick == &W->s->edges[e->transport - 1];
}

static uint32_t nv_comp_here(void) { return comp_near(tile_of(AG->p.x, AG->p.y, AG->plane), 1); }

static OSRS_THREAD_LOCAL int nv_goal_r = 3;

/** Edges (graph indices) from the agent to any component within nv_goal_r of goal (3 unless go() narrows it to its radius): walk
    distance by Chebyshev inside a super component plus each edge's cost. Returns the path length, -1 when no path, *cost the estimate. */
static int nav_route(uint32_t goal, uint32_t* path, int cap, uint32_t* cost) {
    nv_alloc();
    nv_plan++;
    uint32_t here = nv_comp_here(), gs[16];
    int ng = 0;
    for (int d = 0; d <= nv_goal_r; d++)
        for (int dx = -d; dx <= d; dx++)
            for (int dy = -d; dy <= d; dy++) {
                uint32_t c = comp(tile_of(tx(goal) + dx, ty(goal) + dy, tp(goal))), dup = 0;
                for (int i = 0; i < ng; i++) dup |= gs[i] == nv_super[c];
                if (c && !dup && ng < 16) gs[ng++] = nv_super[c];
            }
    if (!here || !ng) return -1;
    uint32_t start = nv_super[here], pos = tile_of(AG->p.x, AG->p.y, AG->plane);
    for (uint32_t k = 0; k < n_edges; k++) nv_dist[k] = UINT32_MAX;
    uint32_t best = UINT32_MAX, best_end = WORLD_NONE32;
    for (int i = 0; i < ng; i++)
        if (gs[i] == start) best = (uint32_t)tile_cheb(pos, goal);
    nv_heap_n = 0;
    for (uint32_t j = nv_first[start]; j < nv_first[start + 1]; j++) {
        uint32_t k = nv_by_from[j], d = (uint32_t)tile_cheb(pos, edges[k].at) + nv_edge_cost(k);
        if (!nv_usable(k) || d >= nv_dist[k]) continue;
        nv_dist[k] = d, nv_prev[k] = WORLD_NONE32;
        nv_push(d, k);
    }
    while (nv_heap_n) {
        NvItem h = nv_pop();
        if (h.d != nv_dist[h.c] || h.d >= best) continue;
        const REdge* e = &edges[h.c];
        uint32_t s = nv_super[e->to];
        for (int i = 0; i < ng; i++)
            if (s == gs[i] && h.d + (uint32_t)tile_cheb(e->dest, goal) < best) best = h.d + (uint32_t)tile_cheb(e->dest, goal), best_end = h.c;
        for (uint32_t j = nv_first[s]; j < nv_first[s + 1]; j++) {
            uint32_t k = nv_by_from[j], d = h.d + (uint32_t)tile_cheb(e->dest, edges[k].at) + nv_edge_cost(k);
            if (d >= nv_dist[k] || d >= best || !nv_usable(k)) continue;
            nv_dist[k] = d, nv_prev[k] = h.c;
            nv_push(d, k);
        }
    }
    if (best == UINT32_MAX) return -1;
    *cost = best;
    int n = 0;
    for (uint32_t k = best_end; k != WORLD_NONE32; k = nv_prev[k]) n++;
    if (n > cap) world_abort("world_drive: route longer than its buffer");
    int i = n;
    for (uint32_t k = best_end; k != WORLD_NONE32; k = nv_prev[k]) path[--i] = k;
    return n;
}

static void nav_costs_pass(const uint32_t* goals, int n, uint32_t* costs) {
    nv_alloc();
    nv_plan++;
    uint32_t here = nv_comp_here(), gs[32][16];
    int ng[32];
    if (n > 32) world_abort("world_drive: nav_costs takes at most 32 goals");
    for (int i = 0; i < n; i++) {
        costs[i] = UINT32_MAX, ng[i] = 0;
        for (int d = 0; d <= nv_goal_r; d++)
            for (int dx = -d; dx <= d; dx++)
                for (int dy = -d; dy <= d; dy++) {
                    uint32_t c = comp(tile_of(tx(goals[i]) + dx, ty(goals[i]) + dy, tp(goals[i]))), dup = 0;
                    for (int g = 0; g < ng[i]; g++) dup |= gs[i][g] == nv_super[c];
                    if (c && !dup && ng[i] < 16) gs[i][ng[i]++] = nv_super[c];
                }
    }
    if (!here) return;
    uint32_t start = nv_super[here], pos = tile_of(AG->p.x, AG->p.y, AG->plane);
    for (uint32_t k = 0; k < n_edges; k++) nv_dist[k] = UINT32_MAX;
    for (int i = 0; i < n; i++)
        for (int g = 0; g < ng[i]; g++)
            if (gs[i][g] == start) costs[i] = (uint32_t)tile_cheb(pos, goals[i]);
    nv_heap_n = 0;
    for (uint32_t j = nv_first[start]; j < nv_first[start + 1]; j++) {
        uint32_t k = nv_by_from[j], d = (uint32_t)tile_cheb(pos, edges[k].at) + nv_edge_cost(k);
        if (!nv_usable(k) || d >= nv_dist[k]) continue;
        nv_dist[k] = d;
        nv_push(d, k);
    }
    while (nv_heap_n) {
        NvItem h = nv_pop();
        uint32_t bound = 0;
        for (int i = 0; i < n; i++)
            if (ng[i] && costs[i] > bound) bound = costs[i];
        if (h.d >= bound) break;
        if (h.d != nv_dist[h.c]) continue;
        const REdge* e = &edges[h.c];
        uint32_t s = nv_super[e->to];
        for (int i = 0; i < n; i++)
            for (int g = 0; g < ng[i]; g++)
                if (s == gs[i][g] && h.d + (uint32_t)tile_cheb(e->dest, goals[i]) < costs[i]) costs[i] = h.d + (uint32_t)tile_cheb(e->dest, goals[i]);
        for (uint32_t j = nv_first[s]; j < nv_first[s + 1]; j++) {
            uint32_t k = nv_by_from[j], d = h.d + (uint32_t)tile_cheb(e->dest, edges[k].at) + nv_edge_cost(k);
            if (d >= nv_dist[k] || d >= bound || !nv_usable(k)) continue;
            nv_dist[k] = d;
            nv_push(d, k);
        }
    }
}

/** Nonzero: nav_costs also searches quest edges for the goals the engine edges miss (slayer tasks past the Shantay gate or Paterdomus). */
static OSRS_THREAD_LOCAL int nv_quest_costs;

/** nav_route's cost estimate to each of n goals (UINT32_MAX for no path), arrival within nv_goal_r of each: one search over the engine
    edges, a second with quest edges as well when the first reaches none of them (a room whose only door is quest-owned), with
    nv_quest_costs for every goal the first misses. */
/** Nonzero (pick_prey only): nav_costs may lift the route bans when no goal is reachable; go() bans an edge while it buys that edge's item,
    so a search under a purchase must keep them. */
static OSRS_THREAD_LOCAL int nv_may_lift;

static void nav_costs(const uint32_t* goals, int n, uint32_t* costs) {
    for (int lifted = 0;; lifted = 1) {
        nav_costs_pass(goals, n, costs);
        int miss = 0, all = 1;
        for (int i = 0; i < n; i++) miss |= costs[i] == UINT32_MAX, all &= costs[i] == UINT32_MAX;
        if (nv_quest_costs ? miss : all) {
            uint32_t q[32];
            nv_explain = 2, nav_costs_pass(goals, n, q), nv_explain = 0;
            for (int i = 0; i < n; i++)
                if (costs[i] == UINT32_MAX) costs[i] = q[i], all &= q[i] == UINT32_MAX;
        }
        if (!all || lifted || !nv_n_banned || !nv_may_lift) return;
        dv_note("no goal reachable with %u route edges banned: bans lifted", nv_n_banned);
        nv_n_banned = 0;
    }
}

/** nav_route over the engine edges, else with quest edges as well. */
static int nav_any(uint32_t goal, uint32_t* path, int cap, uint32_t* cost) {
    int n = nav_route(goal, path, cap, cost);
    if (n < 0) nv_explain = 2, n = nav_route(goal, path, cap, cost), nv_explain = 0;
    return n;
}

/* ---- walking inside a super component: travel e2e's cost field over world.bin step masks, door and gate tiles passable ---- */

/* walk_field's distances over the box (dv_bx, dv_by, dv_bw, dv_bh) of plane dv_plane. */
static OSRS_THREAD_LOCAL int dv_bx, dv_by, dv_bw, dv_bh;
static OSRS_THREAD_LOCAL uint32_t* dv_dist;
static OSRS_THREAD_LOCAL uint8_t *dv_door, *dv_cost;
/* Nonzero: go() targets only this component around its goal (an npc seen across a wall is reached from its own side). */
static OSRS_THREAD_LOCAL uint32_t dv_seed_comp;
static OSRS_THREAD_LOCAL int dv_plane;

static int dv_at_goal(int x, int y, int plane, int r) {
    return AG->plane == plane && cheb(AG->p.x, AG->p.y, x, y) <= r && (!dv_seed_comp || comp(tile_of(AG->p.x, AG->p.y, plane)) == dv_seed_comp);
}

static int fidx(int x, int y) { return x < dv_bx || y < dv_by || x >= dv_bx + dv_bw || y >= dv_by + dv_bh ? -1 : (x - dv_bx) * dv_bh + (y - dv_by); }

static uint32_t dv_d(int x, int y) {
    int i = fidx(x, y);
    return i < 0 ? WBOT_INF : dv_dist[i];
}

/** The field's step from (x, y) by (dx, dy): the world.bin step mask inside one baked component (any component out of the agent's own
    tile), the live mask where a loc change opened a step the bake closes, or straight through a door or gate tile. */
static int field_open(int x, int y, int dx, int dy) {
    int i = fidx(x, y), j = fidx(x + dx, y + dy);
    if (i < 0 || j < 0) return 0;
    uint8_t bit = world_step_bit(dx, dy), stat = osrs_world_step(W->s, (uint32_t)x, (uint32_t)y, (uint32_t)dv_plane) & bit;
    uint32_t ci = comp(tile_of(x, y, dv_plane)), cj = comp(tile_of(x + dx, y + dy, dv_plane));
    int here = x == AG->p.x && y == AG->p.y;
    if (stat && cj && (ci == cj || here)) return 1;
    int side = dx < 0 ? 0 : dy > 0 ? 1 : dx > 0 ? 2 : 3;
    return (!stat && (world_step_mask(W, (uint32_t)x, (uint32_t)y, (uint32_t)dv_plane) & bit)) ||
           ((dv_door[i] >> side & 1 || dv_door[j] >> ((side + 2) & 3) & 1) && osrs_world_step(W->s, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)dv_plane) &&
            (!dx || !dy));
}

/* Dial's buckets of walk_field, grown on demand. */
static OSRS_THREAD_LOCAL uint32_t* dv_bucket[WBOT_DANGER_COST + 1];
static OSRS_THREAD_LOCAL uint32_t dv_bucket_cap[WBOT_DANGER_COST + 1];

static void dv_push(uint32_t k, uint32_t* qn, uint32_t i) {
    if (qn[k] == dv_bucket_cap[k])
        dv_bucket[k] = (uint32_t*)realloc(dv_bucket[k], sizeof(uint32_t) * (dv_bucket_cap[k] = dv_bucket_cap[k] ? dv_bucket_cap[k] * 2 : 4096));
    dv_bucket[k][qn[k]++] = i;
}

/** Cost field from the goal (within r of (gx, gy) on plane) over the box around the agent and goal grown by margin, steps by field_open; a
    tile in the hunt reach of an aggressive plane-0 spawn of at least half the agent's combat level costs WBOT_DANGER_COST. */
static void walk_field(int gx, int gy, int plane, int r, int margin) {
    const OsrsWorldStatic* s = W->s;
    const uint16_t* door_row = W->skill->other->ix->def_door;
    dv_plane = plane;
    dv_bx = (AG->p.x < gx ? AG->p.x : gx) - margin, dv_by = (AG->p.y < gy ? AG->p.y : gy) - margin;
    dv_bw = abs(AG->p.x - gx) + 2 * margin + 1, dv_bh = abs(AG->p.y - gy) + 2 * margin + 1;
    size_t n = (size_t)dv_bw * dv_bh;
    dv_dist = (uint32_t*)realloc(dv_dist, n * sizeof(uint32_t));
    dv_door = (uint8_t*)realloc(dv_door, n);
    memset(dv_door, 0, n);
    for (size_t i = 0; i < n; i++) dv_dist[i] = WBOT_INF;
    for (int zx = dv_bx & ~7; zx < dv_bx + dv_bw; zx += 8)
        for (int zy = dv_by & ~7; zy < dv_by + dv_bh; zy += 8) {
            if (zx < 0 || zy < 0) continue;
            uint32_t count;
            const OsrsWorldLoc* locs = osrs_world_zone_locs(s, osrs_world_zone(s, (uint32_t)zx, (uint32_t)zy, (uint32_t)plane), &count);
            for (uint32_t i = 0; i < count; i++) {
                int k = fidx(zx + (locs[i].tile >> 3), zy + (locs[i].tile & 7));
                if (door_row[locs[i].def] != WORLD_NONE16 && k >= 0) dv_door[k] |= (uint8_t)((locs[i].shape_angle >> 2) == 0 ? 1 << (locs[i].shape_angle & 3) : 0x0f);
            }
        }
    dv_cost = (uint8_t*)realloc(dv_cost, n);
    memset(dv_cost, 1, n);
    int me = world_combat_level(&AG->p);
    for (uint32_t k = 0; k < DV_BS->n_aggro && !plane; k++) {
        const Wsite* a = &DV_BS->aggro[k];
        if (a->pad * 2 < me || a->x + a->aux < dv_bx || a->y + a->aux < dv_by || a->x - a->aux >= dv_bx + dv_bw || a->y - a->aux >= dv_by + dv_bh) continue;
        for (int x = a->x - a->aux; x <= a->x + a->aux; x++)
            for (int y = a->y - a->aux; y <= a->y + a->aux; y++)
                if (fidx(x, y) >= 0) dv_cost[fidx(x, y)] = WBOT_DANGER_COST;
    }
    uint32_t** q = dv_bucket;
    uint32_t qn[WBOT_DANGER_COST + 1] = {0};
    uint32_t mine = nv_super[nv_comp_here()];
    int need_near = !dv_seed_comp;
    for (int x = gx - r; x <= gx + r; x++)
        for (int y = gy - r; y <= gy + r; y++)
            if ((osrs_world_step(s, (uint32_t)x, (uint32_t)y, (uint32_t)plane) || world_step_mask(W, (uint32_t)x, (uint32_t)y, (uint32_t)plane)) && fidx(x, y) >= 0 &&
                (!dv_seed_comp || comp(tile_of(x, y, plane)) == dv_seed_comp)) {
                uint32_t i = (uint32_t)fidx(x, y);
                dv_dist[i] = 0, dv_push(0, qn, i);
                if (need_near && nv_super[comp(tile_of(x, y, plane))] == mine) need_near = 0;
            }
    /* A nearby seed can guide the walk up to a blocked destination, but only dv_at_goal accepts arrival. */
    for (int x = gx - 3; x <= gx + 3 && need_near; x++)
        for (int y = gy - 3; y <= gy + 3; y++)
            if (fidx(x, y) >= 0 && comp(tile_of(x, y, plane)) && nv_super[comp(tile_of(x, y, plane))] == mine) dv_dist[fidx(x, y)] = 0, dv_push(0, qn, (uint32_t)fidx(x, y));
    for (uint32_t d = 0, empty = 0; empty <= WBOT_DANGER_COST; d++) {
        uint32_t bk = d % (WBOT_DANGER_COST + 1), m = qn[bk];
        uint32_t* cur = q[bk];
        qn[bk] = 0;
        empty = m ? 0 : empty + 1;
        for (uint32_t e = 0; e < m; e++) {
            uint32_t i = cur[e];
            if (dv_dist[i] != d) continue;
            int x = dv_bx + (int)(i / (uint32_t)dv_bh), y = dv_by + (int)(i % (uint32_t)dv_bh);
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++) {
                    int j = fidx(x + dx, y + dy);
                    if ((!dx && !dy) || j < 0 || d + dv_cost[j] >= dv_dist[j] || !field_open(x + dx, y + dy, -dx, -dy)) continue;
                    dv_dist[j] = d + dv_cost[j];
                    dv_push(dv_dist[j] % (WBOT_DANGER_COST + 1), qn, (uint32_t)j);
                }
        }
    }
}

/** Debug: every loc within 6 of (x, y, plane) with its client ops, + where some owner binds the op. */
static void print_locs(int x, int y, int plane) {
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        uint32_t t = loc_tile(i);
        const OsrsWorldLocDef* d = &W->s->loc_defs[W->s->locs[i].def];
        if (tp(t) != plane || cheb(tx(t), ty(t), x, y) > 6 || !d->op[0]) continue;
        printf("    loc %u at %d,%d,%d shape %u:", W->s->loc_def_cache_id[W->s->locs[i].def], tx(t), ty(t), tp(t), W->s->locs[i].shape_angle >> 2);
        for (uint8_t op = 1; op <= 5; op++) {
            WorldTarget g = {.tile = t, .type = W->s->locs[i].def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = W->s->locs[i].shape_angle};
            if (d->op[op - 1]) printf(" %s%s(script %u ap %u)", world_target_script(W, &g, WORLD_TRIGGER_OP) ? "+" : "-", osrs_world_op_name(W->s, d->op[op - 1]),
                                      world_target_script(W, &g, WORLD_TRIGGER_OP), world_target_script(W, &g, WORLD_TRIGGER_AP));
        }
        WorldTarget g = {.tile = t, .type = W->s->locs[i].def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = W->s->locs[i].shape_angle};
        uint32_t at[512];
        WorldAgent saved = *RG_AG;
        int n = reach_tiles(&g, 0, at);
        *RG_AG = saved;
        uint32_t ne = 0;
        for (uint32_t k = 0; k < n_edges; k++) ne += edges[k].t.tile == t && edges[k].t.type == W->s->locs[i].def;
        for (uint32_t k = 0; k < n_edges; k++)
            if (edges[k].t.tile == t && edges[k].t.type == W->s->locs[i].def)
                printf("      edge %s op %u at %d,%d,%d -> %d,%d,%d comps %u->%u req %u unmet %d\n", RE_NAME[edges[k].kind], edges[k].t.op, tx(edges[k].at), ty(edges[k].at),
                       tp(edges[k].at), tx(edges[k].dest), ty(edges[k].dest), tp(edges[k].dest), edges[k].from, edges[k].to, edges[k].req,
                       edges[k].kind == RE_TRAVERSE ? world_req_unmet(AG, edges[k].req) : 0);
        printf("  edges %u, hidden %d,", ne, world_loc_hidden(W, i));
        for (uint32_t e = W->s->locs[i].edge_first; e < (uint32_t)W->s->locs[i].edge_first + W->s->locs[i].edge_count; e++)
            printf(" [%s '%s' -> %d,%d,%d req '%s']", SOURCE_NAME[W->s->edges[e].source], osrs_world_op_name(W->s, W->s->edges[e].op), tx(W->s->edges[e].dest),
                   ty(W->s->edges[e].dest), tp(W->s->edges[e].dest), W->s->edges[e].req ? osrs_world_edge_req(W->s, &W->s->edges[e]) : "");
        printf(" op tiles:");
        for (int k = 0; k < n && k < 12; k++) printf(" %d,%d(c%u)", tx(at[k]), ty(at[k]), comp(at[k]));
        printf("\n");
    }
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint32_t t = W->s->npc_spawns[i].tile;
        if (tp(t) == plane && cheb(tx(t), ty(t), x, y) <= 6) printf("    npc %u at %d,%d,%d wander %u\n", W->s->npc_spawns[i].npc, tx(t), ty(t), tp(t), W->s->npc_spawns[i].wander);
    }
}

/** PRIMARY class of op 1 on a closed door or gate in a loc slot at tile (x, y), 0 for none. */
static int door_at(int x, int y) {
    const uint8_t* m = mask() + WMASK_PRIMARY;
    const uint16_t* door_row = W->skill->other->ix->def_door;
    for (int k = 0; k < OA->n_loc; k++) {
        uint16_t r = door_row[OA->loc[k].def];
        int c = WACT_LOC + k * WOBS_OPS;
        if (r != WORLD_NONE16 && SKILL_DOORS[r].state == SKILL_DOOR_CLOSED && tx(OA->loc[k].tile) == x && ty(OA->loc[k].tile) == y && m[c])
            return c;
    }
    return 0;
}

/** Walks to within r of (x, y, plane) along the field's descent: each click walks to the furthest tile of the descent within view
    whose walk class is legal, stopping before a step the static map closes (a door or gate on the way: its class is clicked when the
    agent stands at it), a selection left live dropped first (it masks the door classes). A dialogue with no DV_CONSENT option is walked away
    from after 20 ticks. */
static int walk_to(int x, int y, int plane, int r) {
    dv_where = "walk_to";
    if (AG->plane != plane) return dv_fail("walk to %d,%d,%d from plane %d", x, y, plane, AG->plane);
    if (AG->modal != WORLD_MODAL_NONE && AG->modal != WORLD_MODAL_DIALOG) close_modal();
    if (!clear_item_selection()) return dv_fail("cannot cancel the selected item");
    deselect();
    walk_field(x, y, plane, r, 40);
    if (dv_d(AG->p.x, AG->p.y) == WBOT_INF) walk_field(x, y, plane, r, 320);
    if (dv_d(AG->p.x, AG->p.y) == WBOT_INF) walk_field(x, y, plane, r, 900);
    uint32_t record = WBOT_INF, record_tick = W->tick, deaths = W->tally[AI].deaths;
    for (int idle = 0;;) {
        if (dv_at_goal(x, y, plane, r)) return 1;
        if (W->tally[AI].deaths != deaths) {
            UNTIL(AG->c.life == WORLD_LIFE_ALIVE && AG->delay_state == WORLD_DELAY_NONE, 50);
            return dv_fail("died walking to %d,%d,%d", x, y, plane);
        }
        if (AG->plane != plane) return dv_fail("walk to %d,%d,%d left the plane", x, y, plane);
        uint32_t here = dv_d(AG->p.x, AG->p.y);
        if (here < record) record = here, record_tick = W->tick;
        if (W->tick - record_tick > (record == WBOT_INF ? 60u : 300u)) {
            if (dv_trace) print_locs(AG->p.x, AG->p.y, AG->plane);
            return dv_fail("walk to %d,%d,%d made no progress at %d,%d (field %u, modal %u, delay %u)", x, y, plane, AG->p.x, AG->p.y, here, AG->modal,
                           AG->delay_state);
        }
        if ((busy() || AG->modal == WORLD_MODAL_DIALOG) && idle < 20) {
            idle++;
            if (AG->modal == WORLD_MODAL_DIALOG) pick_option(DV_CONSENT, DV_N_CONSENT);
            upkeep();
            tick();
            continue;
        }
        idle = 0;
        if (here == WBOT_INF) {
            int c = 0;
            uint32_t best = WBOT_INF;
            for (int k = WACT_WALK; k < WACT_FAR; k++) {
                int dx = (k - WACT_WALK) / WOBS_GRID - WOBS_GRID_R, dy = (k - WACT_WALK) % WOBS_GRID - WOBS_GRID_R;
                uint32_t d = dv_d(AG->p.x + dx, AG->p.y + dy);
                if (d == WBOT_INF) d = 0x80000000u + (uint32_t)cheb(AG->p.x + dx, AG->p.y + dy, x, y);
                if ((dx || dy) && mask()[WMASK_PRIMARY + k] && d < best) best = d, c = k;
            }
            if (!c) return dv_fail("walk to %d,%d,%d: the field does not reach %d,%d and no walk class is legal", x, y, plane, AG->p.x, AG->p.y);
            act[WHEAD_PRIMARY] = c;
            upkeep();
            tick();
            continue;
        }
        int px = AG->p.x, py = AG->p.y, c = 0, n = 0, path[64][2];
        for (int k = 0; k < 64 && dv_d(px, py) > 0; k++) {
            int nx = 0, ny = 0, found = 0;
            for (int dx = -1; dx <= 1 && !found; dx++)
                for (int dy = -1; dy <= 1 && !found; dy++)
                    if ((dx || dy) && dv_d(px + dx, py + dy) + dv_cost[fidx(px, py)] == dv_d(px, py) && field_open(px, py, dx, dy))
                        nx = px + dx, ny = py + dy, found = 1;
            if (!found || cheb(nx, ny, AG->p.x, AG->p.y) > WOBS_GRID_R) break;
            if (!(world_step_mask(W, (uint32_t)px, (uint32_t)py, (uint32_t)plane) & world_step_bit(nx - px, ny - py))) {
                for (int d = 0; d <= 1 && !n && !c; d++)
                    for (int dx = -d; dx <= d && !c; dx++)
                        for (int dy = -d; dy <= d && !c; dy++) c = door_at(px + dx, py + dy) ? door_at(px + dx, py + dy) : door_at(nx + dx, ny + dy);
                if (n || c) break;
            }
            px = nx, py = ny, path[n][0] = px, path[n][1] = py, n++;
        }
        for (int k = n - 1; k >= 0 && !c; k--) {
            int cl = WACT_WALK + (path[k][0] - AG->p.x + WOBS_GRID_R) * WOBS_GRID + path[k][1] - AG->p.y + WOBS_GRID_R;
            if (mask()[WMASK_PRIMARY + cl]) c = cl;
        }
        for (int d = 0; d <= 1 && !c && n; d++)
            for (int dx = -d; dx <= d && !c; dx++)
                for (int dy = -d; dy <= d && !c; dy++) c = door_at(path[0][0] + dx, path[0][1] + dy);
        for (int d = 0; d <= 2 && !c; d++)
            for (int dx = -d; dx <= d && !c; dx++)
                for (int dy = -d; dy <= d && !c; dy++) c = door_at(AG->p.x + dx, AG->p.y + dy);
        uint32_t lowest = here;
        for (int k = WACT_WALK; k < WACT_FAR && !c; k++) {
            int dx = (k - WACT_WALK) / WOBS_GRID - WOBS_GRID_R, dy = (k - WACT_WALK) % WOBS_GRID - WOBS_GRID_R;
            if (mask()[WMASK_PRIMARY + k] && dv_d(AG->p.x + dx, AG->p.y + dy) < lowest) lowest = dv_d(AG->p.x + dx, AG->p.y + dy);
        }
        for (int k = WACT_WALK; k < WACT_FAR && !c && lowest < here; k++) {
            int dx = (k - WACT_WALK) / WOBS_GRID - WOBS_GRID_R, dy = (k - WACT_WALK) % WOBS_GRID - WOBS_GRID_R;
            if (mask()[WMASK_PRIMARY + k] && dv_d(AG->p.x + dx, AG->p.y + dy) == lowest) c = k;
        }
        act[WHEAD_PRIMARY] = c;
        upkeep();
        tick();
    }
}

/** The npc spawn that attacked the agent within the last OSRS_PJ_TICKS_NPC ticks and can still be fought, WORLD_NONE32 for none. */
static uint32_t attacker(void) {
    uint32_t a = AG->c.aggr_npc;
    return AG->c.pvn_last && AG->c.pvn_last + OSRS_PJ_TICKS_NPC > W->tick && a < W->s->npc_spawn_count + WORLD_OWNED_NPCS && world_npc_targetable(&W->npcs[a])
               ? a
               : WORLD_NONE32;
}

static int fight(uint32_t i, int max_ticks);

/** Takes graph edge k from where the agent stands: its target's op class, a menu option naming the way when one opens, then the landing;
    an attacker that broke the crossing off (a retaliation closes its dialogue: the Shantay guards hunt low levels) is fought first and the
    crossing clicked again, up to three tries; an agility shortcut whose roll failed (SKILL_SHORTCUT) is clicked again after upkeep, up to
    twelve tries. */
static int take_edge(uint32_t k) {
    for (int attempt = 0;; attempt++) {
        const REdge* e = &edges[k];
        WorldLoc l = {0, e->t.tile, e->t.type, e->t.shape_angle};
        uint32_t before = tile_of(AG->p.x, AG->p.y, AG->plane);
        int c = 0, npc = e->t.kind == WORLD_TARGET_NPC, use = e->kind == RE_QUEST_USE;
        if (use && !select_item(e->t.use_obj)) return dv_fail("cannot select %s for edge loc %u", osrs_obj_gameval_name(e->t.use_obj), e->ref);
        if (e->kind == RE_QUEST_AREA) {
            int cl = WACT_WALK + (tx(e->at) - AG->p.x + WOBS_GRID_R) * WOBS_GRID + ty(e->at) - AG->p.y + WOBS_GRID_R;
            c = mask()[WMASK_PRIMARY + cl] ? cl : 0;
        }
        for (int i = 0; i < 4 && !c && e->kind != RE_QUEST_AREA && !(c = npc ? npc_class(e->t.handle, e->t.op) : loc_class(l, use ? 1 : e->t.op)); i++) tick();
        if (!c) return dv_fail("edge %s %s %u op %u at %d,%d,%d: class masked or not in view", RE_NAME[e->kind], npc ? "npc" : "loc", e->ref, e->t.op, tx(e->at),
                               ty(e->at), tp(e->at));
        act[WHEAD_PRIMARY] = c;
        tick();
        for (int t = 0; t < 40; t++) {
            uint32_t now = tile_of(AG->p.x, AG->p.y, AG->plane);
            if (npc && e->kind == RE_TRAVERSE ? tile_cheb(now, e->dest) <= 2 : tile_cheb(now, before) > 2 || (now != before && tile_cheb(now, e->dest) <= 1))
                return 1;
            if (AG->modal == WORLD_MODAL_DIALOG && AG->cold->modal_script == WORLD_SCRIPT_NPC_TRAVEL) act[WHEAD_IFACE] = WIF_WIN + e->entry;
            else if (AG->modal == WORLD_MODAL_DIALOG) {
                const char* way[] = {tp(e->dest) > tp(before) ? "Climb-up." : "Climb-down.", tp(e->dest) > tp(before) ? "Climb up." : "Climb down.",
                                     tp(e->dest) > tp(before) ? "Go up the stairs." : "Go down the stairs.", "Yes."};
                if (!pick_option(way, 4)) pick_option(DV_CONSENT, DV_N_CONSENT);
            }
            tick();
        }
        uint32_t a = attacker();
        if (attempt < 2 && a != WORLD_NONE32) {
            dv_note("npc spawn %u broke off edge %s %u: fighting it first", a, RE_NAME[e->kind], e->ref);
            DV_TRY(fight(a, 600));
            continue;
        }
        if (attempt < 12 && !npc && world_shortcut((uint16_t)W->s->loc_def_cache_id[e->t.type])) {
            dv_note("shortcut loc %u failed its roll: again", e->ref);
            for (int t = 0; t < 4; t++) upkeep(), tick();
            continue;
        }
        return dv_fail("edge %s loc %u op %u at %d,%d,%d did not move the agent (message %u, modal %u, holds %s %u)", RE_NAME[e->kind], e->ref, e->t.op,
                       tx(e->t.tile), ty(e->t.tile), tp(e->t.tile), AG->message, AG->modal, e->has == OSRS_OBJ_NONE ? "-" : osrs_obj_gameval_name(e->has),
                       e->has == OSRS_OBJ_NONE ? 0 : held(e->has));
    }
}

/** dv_fail for an unreachable goal, naming the quest and world.bin edges a route needs that the engine graph lacks. */
static int no_route(uint32_t goal) {
    uint32_t path[256], cost;
    char buf[200] = "";
    nv_explain = 1;
    int n = nav_route(goal, path, 256, &cost);
    nv_explain = 0;
    for (int i = 0; i < n && strlen(buf) < 150; i++) {
        const REdge* e = &edges[path[i]];
        if (nv_takes(e)) continue;
        if (e->kind == RE_DATA) {
            const OsrsWorldEdge* g = &W->s->edges[e->ref];
            snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), " [%s '%s' at %d,%d,%d]", SOURCE_NAME[g->source], osrs_world_op_name(W->s, g->op), tx(e->at),
                     ty(e->at), tp(e->at));
        } else
            snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), " [%s %u at %d,%d,%d]", RE_NAME[e->kind], e->ref, tx(e->at), ty(e->at), tp(e->at));
    }
    return dv_fail("no route from %d,%d,%d to %d,%d,%d;%s", AG->p.x, AG->p.y, AG->plane, tx(goal), ty(goal), tp(goal), n < 0 ? " not even over data edges" : buf);
}

static int get(uint16_t obj, uint32_t n);
static int earn(uint32_t n);
static int home_teleport(void);
static int dv_stranded(void);

/** Travels to within r of (x, y, plane): plans over the travel graph, buys a shop-sold item an edge needs (the edge banned while buying, and
    for good when the purchase fails), walks each leg, takes each edge; an edge that fails is banned and the route replanned. */
static int go(int x, int y, int plane, int r) {
    dv_where = "go";
    if (AG->modal != WORLD_MODAL_NONE && AG->modal != WORLD_MODAL_DIALOG) close_modal();
    uint32_t goal = tile_of(x, y, plane), path[256], cost;
    for (int attempt = 0; attempt < 12; attempt++) {
        if (dv_at_goal(x, y, plane, r)) return 1;
        nv_goal_r = dv_seed_comp ? 0 : r < 1 ? !comp(goal) : r > 3 ? 3 : r;
        int n = nav_any(goal, path, 256, &cost);
        if (n < 0 && !dv_seed_comp) nv_goal_r = 3, n = nav_any(goal, path, 256, &cost);
        if (n < 0) {
            nv_fares_free = 1;
            int m = nav_route(goal, path, 256, &cost);
            nv_fares_free = 0;
            uint32_t fares = 0;
            for (int i = 0; i < m; i++) fares += nv_fare(path[i]);
            if (fares) {
                dv_note("route to %d,%d,%d needs %u coins of fares: earning them", x, y, plane, fares);
                DV_TRY(earn(fares + 50));
                continue;
            }
        }
        if (n < 0 && dv_stranded() && home_teleport()) continue;
        int lost = n < 0 && !no_route(goal);
        nv_goal_r = 3;
        if (lost) return 0;
        dv_note("route to %d,%d,%d: %d edges, cost %u", x, y, plane, n, cost);
        for (int i = 0; i < n && dv_trace; i++)
            printf("    %s %u op %u at %d,%d,%d -> %d,%d,%d\n", RE_NAME[edges[path[i]].kind], edges[path[i]].ref, edges[path[i]].t.op, tx(edges[path[i]].at),
                   ty(edges[path[i]].at), tp(edges[path[i]].at), tx(edges[path[i]].dest), ty(edges[path[i]].dest), tp(edges[path[i]].dest));
        int buy = -1;
        for (int i = 0; i < n && buy < 0; i++)
            if (nv_buy[path[i]] && !held(edges[path[i]].has)) buy = i;
        if (buy >= 0 && nv_n_banned < DV_BANNED) {
            uint32_t k = path[buy];
            dv_note("route needs a %s: buying one", osrs_obj_gameval_name(edges[k].has));
            nv_banned[nv_n_banned++] = k;
            if (get(edges[k].has, 1))
                for (uint32_t i = 0; i < nv_n_banned; i++)
                    if (nv_banned[i] == k) nv_banned[i] = nv_banned[--nv_n_banned];
            dv_why[0] = 0;
            continue;
        }
        int ok = 1;
        uint32_t deaths = W->tally[AI].deaths, seed = dv_seed_comp;
        dv_seed_comp = 0;
        for (int i = 0; i < n && ok; i++) {
            const REdge* e = &edges[path[i]];
            ok = walk_to(tx(e->at), ty(e->at), tp(e->at), e->kind == RE_QUEST_AREA) && take_edge(path[i]);
            if (!ok && nv_n_banned < DV_BANNED && W->tally[AI].deaths == deaths) nv_banned[nv_n_banned++] = path[i];
        }
        dv_seed_comp = seed;
        if (ok && walk_to(x, y, plane, r)) return 1;
        if (ok && W->tally[AI].deaths == deaths) return dv_why[0] ? 0 : dv_fail("go to %d,%d,%d: the walk after the route stopped short", x, y, plane);
    }
    return dv_why[0] ? 0 : dv_fail("go to %d,%d,%d: 12 routes broke", x, y, plane);
}

/* ---- finding things ---- */

/** Static spawn of npc (or of a multinpc showing npc) nearest (x, y, plane). */
static uint32_t spawn_near(uint32_t npc, int x, int y, int plane) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint32_t t = W->s->npc_spawns[i].tile;
        const OsrsQuestMulti* m = world_quest_multi(OSRS_QUEST_MULTI_NPC, W->s->npc_spawns[i].npc);
        int shows = W->s->npc_spawns[i].npc == npc, d = cheb(tx(t), ty(t), x, y) + (tp(t) != plane) * 4096;
        for (int j = 0; m && j < m->count; j++) shows |= OSRS_QUEST_MULTI_TYPES[m->first + j] == npc;
        if (shows && d < best_d) best = i, best_d = d;
    }
    if (best == WORLD_NONE32) world_abort("world_drive: npc not spawned");
    return best;
}

/** Static placement of loc cache id nearest (x, y, plane). */
static WorldLoc loc_near(uint32_t cache, int x, int y, int plane) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        uint32_t t = loc_tile(i);
        int d = cheb(tx(t), ty(t), x, y) + (tp(t) != plane) * 4096;
        if (W->s->loc_def_cache_id[W->s->locs[i].def] == cache && d < best_d) best = static_loc(i), best_d = d;
    }
    if (best.src == WORLD_NONE32) world_abort("world_drive: loc not placed");
    return best;
}

/** The op other than not_op of the quest trigger of kind on type, 0 for none. */
static int trigger_op(int kind, uint32_t type, int not_op) {
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++) {
        const OsrsQuestTrigger* q = &OSRS_QUEST_TRIGGERS[i];
        int op = q->op & ~OSRS_QUEST_OP_AP;
        if (q->kind == kind && q->type == type && op != not_op) return op;
    }
    return 0;
}

/** The tile beside npc spawn i from which its op reaches it (world_target_op_reach), cheapest by travel (engine edges, else quest edges
    too: the Guildmaster behind the Champions' Guild's 32 QP door); when none and its op 1 has an ap
    quest script, the nearest ring's cheapest tile its ap reaches it from (Wormbrain talks through his cell bars); WORLD_NONE32 for none. */
static uint32_t npc_reach_tile(uint32_t i) {
    const WorldNpc* n = &W->npcs[i];
    WorldTarget t = {.handle = i, .type = world_npc_type(W, i), .kind = WORLD_TARGET_NPC, .op = 1, .ap_range = WORLD_DEFAULT_AP_RANGE};
    WorldRect r = world_target_rect(W, &t);
    uint32_t best = WORLD_NONE32, best_c = UINT32_MAX, path[256], cost;
    WorldAgent probe = *AG;
    nv_goal_r = 0;
    for (int x = r.x - 1; x <= r.x + r.w; x++)
        for (int y = r.y - 1; y <= r.y + r.h; y++) {
            uint32_t tile = tile_of(x, y, n->plane);
            probe.p.x = x, probe.p.y = y, probe.plane = n->plane;
            if (comp(tile) && world_target_op_reach(W, &probe, &t) && nav_any(tile, path, 256, &cost) >= 0 && cost < best_c) best = tile, best_c = cost;
        }
    for (int d = 1; best == WORLD_NONE32 && d <= WORLD_DEFAULT_AP_RANGE && world_quest_owns(world_target_script(W, &t, WORLD_TRIGGER_AP)); d++)
        for (int x = r.x - d; x < r.x + r.w + d; x++)
            for (int y = r.y - d; y < r.y + r.h + d; y++) {
                if (x > r.x - d && x < r.x + r.w + d - 1 && y > r.y - d && y < r.y + r.h + d - 1) continue;
                uint32_t tile = tile_of(x, y, n->plane);
                probe.p.x = x, probe.p.y = y, probe.plane = n->plane;
                if (comp(tile) && world_target_ap_reach(W, &probe, &t) && nav_any(tile, path, 256, &cost) >= 0 && cost < best_c) best = tile, best_c = cost;
            }
    nv_goal_r = 3;
    return best;
}

/** Prefer an op or quest approach tile. Otherwise get close enough to try a click (including across counters).
    The caller must check the chosen op's effect: proximity alone does not establish reach. */
static int go_npc(uint32_t i) {
    for (int k = 0; k < 4; k++) {
        const WorldNpc* n = &W->npcs[i];
        WorldTarget here = {.handle = i, .type = world_npc_type(W, i), .kind = WORLD_TARGET_NPC, .op = 1};
        if (!dv_seed_comp && AG->plane == n->plane && world_target_op_reach(W, AG, &here)) return 1;
        uint32_t t = dv_seed_comp ? WORLD_NONE32 : npc_reach_tile(i);
        if (dv_seed_comp) {
            dv_seed_comp = comp(tile_of(n->x, n->y, n->plane));
            int ok = go(n->x, n->y, n->plane, 1);
            dv_seed_comp = 0;
            if (!ok) return 0;
        } else if (t != WORLD_NONE32 && go(tx(t), ty(t), tp(t), 0)) {
            return 1;
        } else if (!go(n->x, n->y, n->plane, 1) && !go(n->x, n->y, n->plane, 3)) {
            return dv_why[0] ? 0 : dv_fail("npc spawn %u: no go reached it", i);
        }
        if (AG->plane == n->plane && cheb(AG->p.x, AG->p.y, n->x, n->y) <= 6) return 1;
    }
    return dv_fail("npc spawn %u keeps moving away", i);
}

/** After a Can't reach: the agent walks to another free side of npc i (a shut door or a wall stood between them). */
static void npc_other_side(uint32_t i) {
    const WorldNpc* n = &W->npcs[i];
    for (int k = 0; k < 4; k++) {
        int cx = n->x + (k == 0) - (k == 1), cy = n->y + (k == 2) - (k == 3);
        if ((cx != AG->p.x || cy != AG->p.y) && osrs_world_step(W->s, (uint32_t)cx, (uint32_t)cy, (uint32_t)n->plane) && go(cx, cy, n->plane, 0)) return;
    }
}

static int qvar(int q) { return (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[q].progress); }
static int qdone(int q) { return osrs_quest_status(AG->quest, q) == OSRS_QUEST_DONE; }

/* ---- dialogue and ops ---- */

/** Runs the open dialogue through options (pages auto-continue, a script delay resumes it). 1 when it closed. */
static int converse(const char* const* options, int n) {
    for (int t = 0; t < 400; t++) {
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node == OSRS_QUEST_NODE_END && AG->modal != WORLD_MODAL_DIALOG && AG->delay_state != WORLD_DELAY_ACTIVE) return 1;
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU && !pick_option(options, n)) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            char buf[200] = "";
            for (int k = 0; k < m->a && strlen(buf) < 150; k++)
                snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), "[%s]", OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text]);
            return dv_fail("dialogue menu without a listed option: %s", buf);
        }
        tick();
    }
    return dv_fail("dialogue never closed");
}

static int click(int c) {
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    upkeep();
    tick();
    return 1;
}

/** Waits after a click until a modal opens or the agent has stood idle for 3 ticks (at most 80 ticks), upkeep each tick. */
static void dv_settle(void) {
    for (int t = 0, idle = 0; t < 80 && AG->modal == WORLD_MODAL_NONE && idle < 3; t++) {
        idle = busy() ? 0 : idle + 1;
        upkeep();
        tick();
    }
}

/** op on npc spawn i through its PRIMARY class (travelling to it first), then the dialogue through options. */
static int npc_op(uint32_t i, int op, const char* const* opts, int n) {
    for (int attempt = 0; attempt < 3; attempt++) {
        dv_seed_comp = attempt > 0 && comp(tile_of(W->npcs[i].x, W->npcs[i].y, W->npcs[i].plane));
        DV_TRY(go_npc(i));
        int c = npc_class(i, op);
        for (int k = 0; k < 8 && !c; k++) tick(), c = npc_class(i, op);
        if (!click(c)) return dv_fail("npc %u (spawn %u) op %d: class masked or not in view", W->s->npc_spawns[i].npc, i, op);
        int x0 = AG->p.x, y0 = AG->p.y, p0 = AG->plane;
        UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE) || (AG->modal != WORLD_MODAL_NONE && AG->modal != WORLD_MODAL_DIALOG), 80);
        if (AG->modal == WORLD_MODAL_DIALOG) return converse(opts, n);
        const WorldNpc* m = &W->npcs[i];
        int stranded = AG->plane == p0 && cheb(AG->p.x, AG->p.y, x0, y0) < 40 && encounter_dist_to_npc(AG->p.x, AG->p.y, m->x, m->y, m->size) > 1;
        dv_note("npc %u op %d opened no dialogue (message %u, modal %u)%s", W->s->npc_spawns[i].npc, op, AG->message, AG->modal, stranded ? ", not reached" : "");
        if (AG->message != WORLD_MSG_CANT_REACH && !stranded) return n > 1 ? dv_fail("npc %u op %d opened no dialogue", W->s->npc_spawns[i].npc, op) : 1;
        npc_other_side(i);
    }
    return dv_fail("npc %u (spawn %u) never reached", W->s->npc_spawns[i].npc, i);
}

/** The tile beside loc l on side of its tile (SKILL_SIDE_ANY: any) from which op reaches it that travel over the engine edges reaches
    cheapest (a room's wall between a near tile and the loc does not count), WORLD_NONE32 for none. */
static uint32_t loc_op_tile(WorldLoc l, int op, uint8_t side) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = (uint8_t)op, .shape_angle = l.shape_angle};
    WorldRect r = world_target_rect(W, &t);
    uint32_t best = WORLD_NONE32, best_c = UINT32_MAX, path[256], cost;
    WorldAgent* probe = (WorldAgent*)malloc(sizeof(WorldAgent));
    *probe = *AG;
    for (int x = r.x - 1; x <= r.x + r.w; x++)
        for (int y = r.y - 1; y <= r.y + r.h; y++) {
            uint32_t tile = tile_of(x, y, tp(l.tile));
            probe->p.x = x, probe->p.y = y, probe->plane = (uint8_t)tp(l.tile);
            if (!comp(tile) || world_tile_has_centrepiece(W, tile) || !world_target_op_reach(W, probe, &t) || !wso_side_ok(side, x, y, tx(l.tile), ty(l.tile)))
                continue;
            if (AG->plane == tp(l.tile) && AG->p.x == x && AG->p.y == y) best = tile, best_c = 0;
            nv_goal_r = 0;
            if (best_c && nav_route(tile, path, 256, &cost) >= 0 && cost < best_c) best = tile, best_c = cost;
            nv_goal_r = 3;
        }
    free(probe);
    return best;
}

/** Travels onto loc_op_tile of loc l, else within 1 of it. */
static int go_loc(WorldLoc l, int op) {
    uint32_t best = loc_op_tile(l, op, SKILL_SIDE_ANY);
    if (best == WORLD_NONE32) return go(tx(l.tile), ty(l.tile), tp(l.tile), 1) || go(tx(l.tile), ty(l.tile), tp(l.tile), 2);
    return go(tx(best), ty(best), tp(best), 0);
}

/** op on loc l (travelling next to it first), then the dialogue through options. */
static int loc_op(WorldLoc l, int op, const char* const* opts, int n) {
    for (int life = 0; life < 3; life++) {
        uint32_t deaths = W->tally[AI].deaths;
        DV_TRY(go_loc(l, op));
        int c = loc_class(l, op);
        for (int k = 0; k < 4 && !c; k++) tick(), c = loc_class(l, op);
        if (!click(c)) return dv_fail("loc %u op %d at %d,%d,%d: class masked or not in view", W->s->loc_def_cache_id[l.def], op, tx(l.tile), ty(l.tile), tp(l.tile));
        dv_settle();
        if (W->tally[AI].deaths == deaths) return AG->modal == WORLD_MODAL_DIALOG ? converse(opts, n) : 1;
        UNTIL(AG->c.life == WORLD_LIFE_ALIVE && AG->delay_state == WORLD_DELAY_NONE, 50);
    }
    return dv_fail("died at loc %u three times", W->s->loc_def_cache_id[l.def]);
}

#define OPTS(...) (const char* const[]){"-", ##__VA_ARGS__}, (int)(sizeof((const char* const[]){"-", ##__VA_ARGS__}) / sizeof(const char*))
#define NPC_OP(i, op, ...) npc_op(i, op, OPTS(__VA_ARGS__))
#define LOC_OP(l, op, ...) loc_op(l, op, OPTS(__VA_ARGS__))

/** Talk-to npc spawn i, then the dialogue taking opts in order, one per menu. */
static int talk_seq(uint32_t i, const char* const* opts, int n) {
    DV_TRY(go_npc(i));
    wait_idle(20);
    if (!click(npc_class(i, 1))) return dv_fail("Talk-to npc spawn %u masked", i);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 40);
    int next = 1;
    for (int t = 0; t < 400; t++) {
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node == OSRS_QUEST_NODE_END && AG->modal != WORLD_MODAL_DIALOG) return next == n ? 1 : dv_fail("dialogue closed before [%s]", opts[next]);
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            if (next >= n || !pick_option(opts + next, 1)) return dv_fail("menu without [%s]", next < n ? opts[next] : "-");
            next++;
        }
        tick();
    }
    return dv_fail("dialogue never closed");
}

#define TALK_SEQ(i, ...) talk_seq(i, OPTS(__VA_ARGS__))

/** Use Close, or finish the mandatory first-loss questions and leave. */
static void close_modal(void) {
    if (AG->modal == WORLD_MODAL_NONE) return;
    for (int t = 0; t < 4 && AG->modal != WORLD_MODAL_NONE; t++) {
        const uint8_t* m = mask();
        if (m[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]) act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
        else wbot_office_intro(obs(), m, act);
        tick();
    }
    ticks(2);
}

/** iop (1..5) on the held obj through INV. */
static int inv_op(uint16_t obj, int iop) {
    return inv_click(obj, iop) || dv_fail(held(obj) ? "%s iop %d masked" : "%s not held for iop %d", osrs_obj_gameval_name(obj), iop);
}

/** The iop whose verb kind the env table lists for obj, 0 for none. */
static int obj_verb_iop(uint16_t obj, int verb) {
    for (int iop = 1; iop <= WOBS_OPS; iop++)
        if (wtab_kind(WORLD_ENV_OBJ_OPS[obj], iop - 1) == verb) return iop;
    return 0;
}

static int drop(uint16_t obj) {
    int iop = obj_verb_iop(obj, WORLD_ENV_OBJ_VERB_DROP);
    return iop ? inv_op(obj, iop) : dv_fail("%s has no Drop", osrs_obj_gameval_name(obj));
}

/** The worn obj at wearpos taken off through the equipment tab. */
static int remove_worn(int wearpos) {
    int k = 0;
    while (WORLD_GEAR_WEARPOS[k] != wearpos) k++;
    if (!mask()[WMASK_EQUIP + WACT_SLOT + k]) return dv_fail("Remove masked");
    act[WHEAD_EQUIP] = WACT_SLOT + k;
    tick();
    return 1;
}

/** Every weapon or armour the Entrana monks refuse, dropped. */
static int disarm(void) {
    for (int k = 0; k < NUM_GEAR_SLOTS; k++) {
        if (!world_armed_obj(AG->worn.obj[WORLD_GEAR_WEARPOS[k]])) continue;
        tick();
        DV_TRY(remove_worn(WORLD_GEAR_WEARPOS[k]));
    }
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (world_armed_obj(AG->inv.obj[s])) {
            DV_TRY(drop(AG->inv.obj[s]));
            tick();
        }
    return 1;
}

/* ---- combat ---- */

/* Npc spawns pick_prey leaves out for the rest of the goal: fight landed no attack on them in 60 ticks (a fence between them and no
   side reached), or earn_hides' fights on them kept failing. */
static OSRS_THREAD_LOCAL uint32_t dv_unattackable[32], dv_n_unattackable;

/** Attacks spawn i (re-clicking whenever the interaction ends) until it dies, walking to it first (go_npc opens the doors and gates on
    the way) when it is out of view or in another baked walk component (a fenced field), eating below half Hitpoints, fighting first an
    npc attacking the agent once more ticks than its attack speed plus 1 pass without the agent's own attack. A weapon refused for
    want of ammo is taken off and the fight goes on unarmed, a slayer finisher held (ice cooler on a lizard) is used once its hitpoints
    are down to the finisher's threshold. */
static int fight(uint32_t i, int max_ticks) {
    dv_where = "fight";
    uint32_t kills = W->tally[AI].kills, deaths = W->tally[AI].deaths;
    int no_class = 0, gone = 0, idle = 0;
    const WorldNpc* n = &W->npcs[i];
    if ((!world_npc_active(W, i) || n->plane != AG->plane || cheb(AG->p.x, AG->p.y, n->x, n->y) > 6 ||
         osrs_world_reach_comp(&W->reach->baked, W->s, (uint32_t)AG->p.x, (uint32_t)AG->p.y, AG->plane) !=
             osrs_world_reach_comp(&W->reach->baked, W->s, n->x, n->y, n->plane)) &&
        !go_npc(i))
        return 0;
    for (int t = 0; t < max_ticks; t++) {
        if (W->tally[AI].kills != kills && (!world_npc_targetable(&W->npcs[i]) || !world_npc_active(W, i))) return 1;
        kills = W->tally[AI].kills;
        for (int e = 0; e < W->combat_event_n; e++) idle *= !(W->combat_events[e].kind == WORLD_EVENT_ATTACK && W->combat_events[e].src == (uint32_t)AI);
        if (++idle > 60) {
            dv_unattackable[dv_n_unattackable++ % 32] = i;
            return dv_fail("no attack on npc spawn %u (npc %u at %d,%d,%d) for 60 ticks: attack class %d, interaction %u, message %u", i, world_npc_type(W, i),
                           W->npcs[i].x, W->npcs[i].y, W->npcs[i].plane, npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op), AG->ix.kind, AG->message);
        }
        if ((idle == 20 || idle == 40) && AG->message == WORLD_MSG_CANT_REACH) npc_other_side(i);
        else if ((idle == 20 || idle == 40) && encounter_dist_to_npc(AG->p.x, AG->p.y, W->npcs[i].x, W->npcs[i].y, W->npcs[i].size) > 1) DV_TRY(go_npc(i));
        if (W->tally[AI].deaths != deaths) return dv_fail("died fighting npc spawn %u", i);
        uint32_t aggr = attacker();
        WorldWorn worn = world_worn(AG);
        if (idle > (int)world_attack_speed(&worn, world_style(AG)) + 1 && aggr != WORLD_NONE32 && aggr != i) {
            dv_note("npc spawn %u attacks the agent in single combat: fighting it first", aggr);
            fight(aggr, max_ticks);
            dv_why[0] = 0, idle = 0;
            continue;
        }
        int edible = 0;
        for (int k = 0; k < OSRS_INVENTORY_SIZE; k++) edible |= mask()[WMASK_EAT + 1 + k];
        if (!edible && AG->p.current[OSRS_SKILL_HITPOINTS] * 4 <= AG->p.base[OSRS_SKILL_HITPOINTS]) {
            int fx = AG->p.x + (AG->p.x >= W->npcs[i].x ? 14 : -14), fy = AG->p.y + (AG->p.y >= W->npcs[i].y ? 14 : -14);
            walk_to(fx, fy, AG->plane, 6);
            return dv_fail("fled from npc spawn %u at %d hitpoints", i, AG->p.current[OSRS_SKILL_HITPOINTS]);
        }
        if (!world_npc_targetable(&W->npcs[i])) {
            if (++gone > 12) return dv_fail("target gone");
            upkeep();
            tick();
            continue;
        }
        uint8_t fin = W->combat.npc[i].def == WORLD_NONE16 ? 0 : WORLD_SLAYER_DEF_FINISH[W->combat.npc[i].def];
        if (fin && W->combat.npc[i].hp <= WORLD_SLAYER_FINISHERS[fin].threshold && !world_slayer_finishing(W, AI, i))
            for (int k = WORLD_SLAYER_FINISHERS[fin].first; k < WORLD_SLAYER_FINISHERS[fin].first + WORLD_SLAYER_FINISHERS[fin].count; k++)
                if (held(WORLD_SLAYER_FINISH_OBJS[k].obj) && select_item(WORLD_SLAYER_FINISH_OBJS[k].obj)) {
                    click(npc_class(i, 1));
                    break;
                }
        if (AG->message == WORLD_MSG_TOOL_REQUIRED && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != OSRS_OBJ_NONE) {
            dv_note("no ammo for the %s: fighting on unarmed", osrs_obj_gameval_name(AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND]));
            DV_TRY(remove_worn(OSRS_WEARPOS_RIGHT_HAND));
        }
        if (AG->ix.kind == WORLD_TARGET_NONE && W->combat.npc[i].def != WORLD_NONE16) {
            int c = npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op);
            if (c) act[WHEAD_PRIMARY] = c, no_class = 0;
            else if (++no_class > 8 && !go_npc(i)) return 0;
        }
        upkeep();
        tick();
        if (dv_trace && t % 100 == 50) {
            int swings = 0;
            for (int e = 0; e < W->combat_event_n; e++) swings += W->combat_events[e].src == (uint32_t)AI;
            dv_note("fighting spawn %u: hp %d prayer %d att %d str %d, hands %s quiver %s x%u, events by me %d, npc hp %d, ix %u/%u, message %u, "
                    "anim %u", i,
                    AG->p.current[OSRS_SKILL_HITPOINTS], AG->p.current[OSRS_SKILL_PRAYER], AG->p.current[OSRS_SKILL_ATTACK],
                    AG->p.current[OSRS_SKILL_STRENGTH],
                    AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE ? "-" : osrs_obj_gameval_name(AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND]),
                    AG->worn.obj[OSRS_WEARPOS_QUIVER] == OSRS_OBJ_NONE ? "-" : osrs_obj_gameval_name(AG->worn.obj[OSRS_WEARPOS_QUIVER]),
                    AG->worn.count[OSRS_WEARPOS_QUIVER], swings, W->combat.npc[i].hp, AG->ix.kind, AG->ix.handle, AG->message, AG->cold->anim);
        }
    }
    return dv_fail("kill of npc %u spawn %u took more than %d ticks (npc hp %d at %d,%d mode %u, agent ix %u handle %u, class %d, message %u)", W->s->npc_spawns[i].npc, i, max_ticks,
                   W->combat.npc[i].hp, W->npcs[i].x, W->npcs[i].y, W->npcs[i].mode, AG->ix.kind, AG->ix.handle,
                   npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op), AG->message);
}

/* ---- bank ---- */


/** The site of kind nearest the agent by travel cost among the 8 nearest reachable ones (plane 0 sites), NULL for none. Nearness is
    Chebyshev from the agent's surface tile (an underground y of 6400 or more mirrors the surface 6400 south: the Draynor sewers' nearest
    banks were TzHaar's). */
static OSRS_THREAD_LOCAL int dv_sort_x, dv_sort_y;

static int site_cmp(const void* a, const void* b) {
    const Wsite *x = *(const Wsite* const*)a, *y = *(const Wsite* const*)b;
    int dx = cheb(x->x, x->y, dv_sort_x, dv_sort_y), dy = cheb(y->x, y->y, dv_sort_x, dv_sort_y);
    return dx < dy ? -1 : dx > dy;
}

/* Sites whose class never opened their modal this goal (a guild's bank or range behind a requirement), with every site of the same building:
   sites within 8 tiles. */
#define DV_SITES_BANNED 16
static OSRS_THREAD_LOCAL const Wsite* dv_sites_banned[DV_SITES_BANNED];
static OSRS_THREAD_LOCAL uint32_t dv_n_sites_banned;

static void dv_ban_site(const Wsite* s) {
    if (dv_n_sites_banned < DV_SITES_BANNED) dv_sites_banned[dv_n_sites_banned++] = s;
}

static int dv_site_banned(const Wsite* s) {
    for (uint32_t k = 0; k < dv_n_sites_banned; k++)
        if (abs(dv_sites_banned[k]->x - s->x) <= 8 && abs(dv_sites_banned[k]->y - s->y) <= 8) return 1;
    return 0;
}

static const Wsite* nearest_site(WsiteKind kind) {
    const Wsite* best = NULL;
    uint32_t best_c = UINT32_MAX, path[256], cost;
    const Wsite** cand = (const Wsite**)malloc(sizeof(Wsite*) * DV_BS->n_sites);
    int nc = 0;
    for (uint32_t i = 0; i < DV_BS->n_sites; i++)
        if (DV_BS->sites[i].kind == kind && !DV_BS->sites[i].plane && !dv_site_banned(&DV_BS->sites[i])) cand[nc++] = &DV_BS->sites[i];
    dv_sort_x = AG->p.x, dv_sort_y = AG->p.y >= 6400 ? AG->p.y - 6400 : AG->p.y;
    qsort(cand, (size_t)nc, sizeof(cand[0]), site_cmp);
    for (int mode = 0; mode <= 2 && !best; mode += 2)
        for (int j = 0, reached = 0; j < nc && reached < 8; j++) {
            nv_explain = mode;
            int n = nav_route(tile_of(cand[j]->x, cand[j]->y, 0), path, 256, &cost);
            nv_explain = 0;
            if (n >= 0 && reached++ >= 0 && cost < best_c) best_c = cost, best = cand[j];
        }
    free(cand);
    return best;
}

/** Up to 6 clicks of site s's bank, GE or shop class from beside it; 0 only when travel to it fails. */
static int open_site(const Wsite* s, WsiteKind kind, int modal) {
    if (AG->modal != WORLD_MODAL_NONE && AG->modal != WORLD_MODAL_DIALOG && AG->modal != modal) close_modal();
    for (int attempt = 0; attempt < 6 && AG->modal != modal; attempt++) {
        DV_TRY(go(s->x, s->y, 0, 3));
        int c = kind == WSITE_BANK ? wbot_loc_class(DV_BS, obs(), mask(), 0, 1) : 0;
        if (!c) c = wbot_npc_class(DV_BS, obs(), mask(), kind == WSITE_BANK ? WE_ROLE_BANK : kind == WSITE_GE ? WE_ROLE_EXCHANGE : WE_ROLE_SHOP, WBOT_ANY_GENERAL);
        if (!c) {
            ticks(3);
            continue;
        }
        click(c);
        UNTIL(AG->modal == modal || (!busy() && AG->modal == WORLD_MODAL_NONE), 60);
    }
    return 1;
}

/** Opens the modal of the nearest site of kind; a site not reached or whose class never opens it is left out of nearest_site for the
    goal and the next one tried. */
static int open_service(WsiteKind kind, int modal) {
    for (int site = 0; site < 4 && AG->modal != modal; site++) {
        const Wsite* s = nearest_site(kind);
        if (!s) {
            int n = 0;
            for (uint32_t i = 0; i < DV_BS->n_sites; i++) n += DV_BS->sites[i].kind == kind && !DV_BS->sites[i].plane;
            return dv_fail("no reachable site of kind %d (%d sites)", kind, n);
        }
        if (!open_site(s, kind, modal)) dv_note("site at %d,%d not reached: %s", s->x, s->y, dv_why);
        if (AG->modal != modal) dv_ban_site(s);
    }
    return AG->modal == modal ? 1 : dv_fail("service modal %d never opened at four sites", modal);
}

static int open_bank(void) { return AG->modal == WORLD_MODAL_BANK || open_service(WSITE_BANK, WORLD_MODAL_BANK); }

/** In the bank: the window slot showing obj (paging down as needed), -1 when not found. */
static int bank_slot(uint16_t obj) {
    for (int page = 0; page < 20; page++) {
        int k = window_slot(obj);
        if (k >= 0) return k;
        if (!mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_DOWN]) break;
        act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_PAGE_DOWN;
        tick();
    }
    for (int page = 0; page < 20 && mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_UP]; page++) act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_PAGE_UP, tick();
    return window_slot(obj);
}

static int bank_withdraw(uint16_t obj, int amt) {
    DV_TRY(open_bank());
    int k = bank_slot(obj);
    if (k < 0 || !mask()[WMASK_IFACE + WIF_WIN + k] || !mask()[WMASK_COUNT + amt + 1]) return dv_fail("bank has no %s to withdraw", osrs_obj_gameval_name(obj));
    act[WHEAD_IFACE] = WIF_WIN + k, act[WHEAD_COUNT] = amt + 1;
    tick();
    return 1;
}

static int bank_deposit(uint16_t obj, int amt) {
    DV_TRY(open_bank());
    const uint8_t* m = mask();
    int s = inv_action_slot(obj, m + WMASK_IFACE + WIF_INV, 1);
    if (s < 0 || !m[WMASK_COUNT + amt + 1]) return dv_fail("%s cannot be deposited", osrs_obj_gameval_name(obj));
    act[WHEAD_IFACE] = WIF_INV + s, act[WHEAD_COUNT] = amt + 1;
    tick();
    return 1;
}

/** Withdraws n of obj in COUNT amounts (largest first). */
static int bank_withdraw_n(uint16_t obj, uint32_t n) {
    uint32_t want = held(obj) + n;
    for (int a = WE_AMT_1M; a >= WE_AMT_1 && held(obj) < want; a--)
        while (held(obj) + WE_AMOUNT_UNITS[a] <= want) {
            uint32_t before = held(obj);
            DV_TRY(bank_withdraw(obj, a));
            if (held(obj) == before) return dv_fail("withdrew no %s", osrs_obj_gameval_name(obj));
        }
    return 1;
}

/** Deposits every held obj keep refuses (keep NULL: everything). */
static int bank_all_but(int (*keep)(uint16_t obj)) {
    DV_TRY(open_bank());
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        uint16_t o = AG->inv.obj[s];
        if (o == OSRS_OBJ_NONE || (keep && keep(o))) continue;
        if (AG->modal != WORLD_MODAL_BANK) {
            DV_TRY(open_bank());
            s = -1;
            continue;
        }
        if (!mask()[WMASK_IFACE + WIF_INV + s]) return dv_fail("%s cannot be deposited", osrs_obj_gameval_name(o));
        act[WHEAD_IFACE] = WIF_INV + s, act[WHEAD_COUNT] = WE_AMT_ALL + 1;
        tick();
        s = -1;
    }
    return 1;
}

/** The bank's count of obj (sim state). */
static uint32_t banked(uint16_t obj) { return wb_count(&E->econ.banks[AI], obj); }

/* ---- shops ---- */

/** Shop keeper spawn (and its shop op) nearest by travel cost whose shop stocks obj (at least need of it, or the most any shop
    stocks; not in the desert heat for water that evaporates there), or takes it when sells; never a shop op a quest handler owns (the
    Fremennik shops refuse before the trials). */
static uint32_t shop_with(uint16_t obj, uint8_t* op, int sells, uint32_t need) {
    uint32_t best = WORLD_NONE32, best_c = UINT32_MAX, path[256], cost, most = 0;
    int evaporates = 0;
    for (int e = 0; e < WORLD_ENV_EVAPORATE_COUNT; e++) evaporates |= WORLD_ENV_EVAPORATE[e][0] == obj;
    for (uint32_t r = 0; r < WS_ROW_COUNT; r++)
        if (WS_ROWS[r].obj == obj && WS_ROWS[r].stock > (int32_t)most) most = (uint32_t)WS_ROWS[r].stock;
    if (need > most) need = most;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
        if (cheb(tx(sp->tile), ty(sp->tile), AG->p.x, AG->p.y) + (tp(sp->tile) != AG->plane) * 200 > (best_c == UINT32_MAX ? 100000 : (int)best_c)) continue;
        if (!sells && evaporates && world_desert_hot(tx(sp->tile), ty(sp->tile), tp(sp->tile))) continue;
        for (uint8_t k = 1; k <= 5; k++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, sp->npc, k);
            if (!b || b->role != WE_ROLE_SHOP ||
                osrs_quest_trigger_entry(OSRS_QT_OPNPC, sp->npc, OSRS_QUEST_NONE, k, OSRS_QUEST_ANY_TILE) != OSRS_QUEST_NODE_END)
                continue;
            const WsShop* s = &WS_SHOPS[b->shop];
            int has = sells && (s->flags & WS_SHOP_GENERAL);
            for (uint32_t r = s->first_row; r < s->first_row + s->n_rows; r++) has |= WS_ROWS[r].obj == obj && (sells || (WS_ROWS[r].stock > 0 && (uint32_t)WS_ROWS[r].stock >= need));
            if (has && nav_any(sp->tile, path, 256, &cost) >= 0 && cost < best_c) best = i, best_c = cost, *op = k;
        }
    }
    return best;
}

static int open_shop(uint32_t keeper, uint8_t op) {
    for (int attempt = 0; attempt < 4 && AG->modal != WORLD_MODAL_SHOP; attempt++) {
        DV_TRY(go_npc(keeper));
        int c = npc_class(keeper, op);
        if (!c) {
            ticks(2);
            continue;
        }
        click(c);
        UNTIL(AG->modal == WORLD_MODAL_SHOP || (!busy() && AG->modal == WORLD_MODAL_NONE), 60);
        if (AG->message == WORLD_MSG_CANT_REACH) npc_other_side(keeper);
        if (AG->modal == WORLD_MODAL_DIALOG) converse(OPTS("Yes please.", "Yes.", "Let's trade.", "What do you have for sale?", "I'd like to trade."));
    }
    return AG->modal == WORLD_MODAL_SHOP ? 1 : dv_fail("shop of npc %u never opened", W->s->npc_spawns[keeper].npc);
}

static int shop_line(uint16_t obj) {
    mask();
    return AG->modal == WORLD_MODAL_SHOP ? find_window_slot(obj, 1) : -1;
}

static const int DV_SHOP_AMT[] = {WE_AMT_50, WE_AMT_10, WE_AMT_5, WE_AMT_1};
static const uint32_t DV_SHOP_UNITS[] = {50, 10, 5, 1};

/** Buys up to n of obj at the nearest shop that stocks it. */
static int shop_buy(uint16_t obj, uint32_t n) {
    dv_where = "shop_buy";
    uint8_t op = 0;
    uint32_t keeper = shop_with(obj, &op, 0, n);
    if (keeper == WORLD_NONE32) return dv_fail("no reachable shop stocks %s", osrs_obj_gameval_name(obj));
    DV_TRY(open_shop(keeper, op));
    uint32_t want = held(obj) + n;
    for (int guard = 0; guard < 200 && held(obj) < want; guard++) {
        int k = shop_line(obj);
        if (k < 0) break;
        int a;
        for (a = 0; a < 3 && DV_SHOP_UNITS[a] > want - held(obj); a++) {}
        uint32_t before = held(obj);
        act[WHEAD_IFACE] = WIF_WIN + k, act[WHEAD_COUNT] = DV_SHOP_AMT[a] + 1;
        tick();
        if (held(obj) == before) break;
    }
    close_modal();
    return held(obj) >= want ? 1 : dv_fail("bought %s short: %u of %u (coins %u)", osrs_obj_gameval_name(obj), held(obj), want, coins());
}

/** Sells n of obj (all held when n is 0) at the nearest shop that takes it. */
static int shop_sell(uint16_t obj, uint32_t n) {
    uint8_t op = 0;
    uint32_t keeper = shop_with(obj, &op, 1, 0);
    if (keeper == WORLD_NONE32) return dv_fail("no reachable shop takes %s", osrs_obj_gameval_name(obj));
    DV_TRY(open_shop(keeper, op));
    uint32_t keep = n ? held(obj) - n : 0;
    for (int guard = 0; guard < 200 && held(obj) > keep; guard++) {
        int s = inv_action_slot(obj, mask() + WMASK_IFACE + WIF_INV, 1), a = 0;
        if (s < 0) break;
        for (a = 0; a < 3 && DV_SHOP_UNITS[a] > held(obj) - keep; a++) {}
        uint32_t before = held(obj);
        act[WHEAD_IFACE] = WIF_INV + s, act[WHEAD_COUNT] = DV_SHOP_AMT[a] + 1;
        tick();
        if (held(obj) == before) break;
    }
    close_modal();
    return held(obj) <= keep ? 1 : dv_fail("sold %s short: %u left", osrs_obj_gameval_name(obj), held(obj));
}

/* ---- Grand Exchange ---- */

static int open_ge(void) { return AG->modal == WORLD_MODAL_GE || open_service(WSITE_GE, WORLD_MODAL_GE); }

static int ge_btn(int b, int amt) {
    if (!mask()[WMASK_IFACE + WIF_BTN + b] || (amt >= 0 && !mask()[WMASK_COUNT + amt + 1])) return 0;
    act[WHEAD_IFACE] = WIF_BTN + b;
    if (amt >= 0) act[WHEAD_COUNT] = amt + 1;
    tick();
    return 1;
}

/** Collects every finished offer into the inventory (or the bank), waiting up to wait ticks for the open offers to fill. */
static int ge_collect(int wait, int to_bank) {
    dv_where = "ge_collect";
    for (int t = 0; t < wait; t++) {
        int open = 0;
        for (int s = 0; s < WOBS_GE; s++) open |= wbot_rec_id(obs() + WOBS_GE_AT + s * WOBS_GE_BYTES) != 0;
        if (!open) return 1;
        int done = 0;
        if (!to_bank)
            for (int s = 0; s < WOBS_GE && !done; s++) {
                int c = WIF_GE + s * WOBS_GE_OPS + WOBS_GE_COLLECT_ITEMS;
                if (mask()[WMASK_IFACE + c]) act[WHEAD_IFACE] = c, tick(), done = 1;
            }
        if (!done && !ge_btn(to_bank ? WOBS_BTN_GE_COLLECT_BANK : WOBS_BTN_GE_COLLECT_INV, -1)) tick();
    }
    return dv_fail("GE offer still open after %d ticks", wait);
}

/** The GE quantity n through the COUNT amounts: Set to the largest amount within n, then Add amounts down to it (n 0: All). */
static int ge_qty(uint32_t n) {
    if (!n) return ge_btn(WOBS_BTN_GE_QTY, WE_AMT_ALL);
    uint32_t sum = 0;
    for (int a = WE_AMT_1M; a >= WE_AMT_1; a--)
        while (sum + WE_AMOUNT_UNITS[a] <= n) {
            if (!ge_btn(sum ? WOBS_BTN_GE_QTY_ADD : WOBS_BTN_GE_QTY, a)) return 0;
            sum += WE_AMOUNT_UNITS[a];
        }
    return 1;
}

/** Test counterparty's unit price, independent of the GE's last player trade. */
static uint32_t dv_ge_price(uint16_t item, int sell) {
    uint32_t price = sell ? WM_ITEMS[item].bid : WM_ITEMS[item].ask;
    return price ? price : wm_guide_price(item);
}

/** Start at a COUNT price no higher than the target, then raise a buy until it crosses.
    Check the player's funds and stock before committing the counterparty's escrow. */
static int ge_prepare(uint16_t obj, uint32_t n, int sell, uint32_t price) {
    dv_where = "ge_prepare";
    DV_TRY(open_ge());
    if (sell) {
        int s = inv_action_slot(obj, mask() + WMASK_IFACE + WIF_INV, 1);
        if (s < 0) return dv_fail("GE refuses to offer %s", osrs_obj_gameval_name(obj));
        act[WHEAD_IFACE] = WIF_INV + s;
        tick();
    } else {
        int slot = 0;
        while (slot < WOBS_GE && !mask()[WMASK_IFACE + WIF_GE + slot * WOBS_GE_OPS + WOBS_GE_BUY]) slot++;
        if (slot == WOBS_GE) return dv_fail("no free GE buy slot");
        act[WHEAD_IFACE] = WIF_GE + slot * WOBS_GE_OPS + WOBS_GE_BUY;
        tick();
        int letter = wobs_letter(obj);
        if (!ge_btn(WOBS_BTN_LETTER + letter, -1)) return dv_fail("GE search letter %d masked", letter);
        int k;
        while ((k = window_slot(obj)) < 0)
            if (!ge_btn(WOBS_BTN_PAGE_DOWN, -1)) return dv_fail("%s not in the GE search", osrs_obj_gameval_name(obj));
        if (!mask()[WMASK_IFACE + WIF_WIN + k]) return dv_fail("GE buy masked for %s", osrs_obj_gameval_name(obj));
        act[WHEAD_IFACE] = WIF_WIN + k;
        tick();
    }
    if (!ge_qty(n)) return dv_fail("GE quantity %u masked", n);
    const WeAgent* setup = &E->econ.agents[AI];
    if (setup->setup_price != price) {
        int amt = WE_AMT_1M;
        while (amt > WE_AMT_1 && WE_AMOUNT_UNITS[amt] > price) amt--;
        if (!ge_btn(WOBS_BTN_GE_PRICE, amt)) return dv_fail("GE price entry masked");
        while (!sell && setup->setup_price < price)
            if (!ge_btn(WOBS_BTN_GE_PRICE_UP, -1)) return dv_fail("GE price step masked");
    }
    if (sell && setup->setup_qty > we_held_both(&AG->inv, obj)) return dv_fail("GE sale exceeds stock of %s", osrs_obj_gameval_name(obj));
    return mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM] ? 1 : dv_fail("GE confirm masked for %s (coins %u)", osrs_obj_gameval_name(obj), coins());
}

static int ge_confirm(void) {
    const WeAgent* setup = &E->econ.agents[AI];
    uint16_t obj = setup->setup_obj;
    uint32_t qty = setup->setup_qty, slot = setup->setup_slot;
    int sell = setup->setup_side == WM_SELL;
    if (!ge_btn(WOBS_BTN_GE_CONFIRM, -1)) return dv_fail("GE confirmation interrupted");
    const WmSlot* order = wm_slot(&E->econ.ge, AI, slot);
    if (order->state != (sell ? WM_SLOT_SELL : WM_SLOT_BUY) || order->item != wm_item_of_obj(obj) || order->qty != qty)
        return dv_fail("GE failed to post %u %s (message %u)", qty, osrs_obj_gameval_name(obj), setup->message);
    return 1;
}

/** The fixture player posts first. The driven player buys n or sells n (0: all), and both collect through the GE. */
static int ge_offer(uint16_t obj, uint32_t n, int sell, int to_bank) {
    uint16_t item = wm_item_of_obj(obj);
    if (item == WM_NO_ITEM) return dv_fail("%s is not GE tradeable", osrs_obj_gameval_name(obj));
    uint32_t price = dv_ge_price(item, sell);
    DV_TRY(ge_prepare(obj, n, sell, price));
    uint32_t qty = E->econ.agents[AI].setup_qty;
    seed_ge_offer(E, 0, sell ? WM_BUY : WM_SELL, obj, qty, price);
    tick(); /* The resting order sets the price, even when the player's bid rounded up. */
    DV_TRY(ge_confirm());
    DV_TRY(ge_collect(WM_LIMIT_WINDOW_TICKS + 4, to_bank));
    uint32_t peer = (uint32_t)E->num_agents - 1;
    const WmSlot* order = wm_slot(&E->econ.ge, peer, 0);
    if (order->done != qty) return dv_fail("GE counterparty filled %u of %u %s", order->done, qty, osrs_obj_gameval_name(obj));
    we_ge_op(&E->econ, W, peer, &(WeButton){WE_GE_COLLECT, 0, WE_COLLECT_BANK});
    return order->state == WM_SLOT_EMPTY ? 1 : dv_fail("GE counterparty could not bank collection");
}

/* ---- money and items ---- */

/** Waits out low Hitpoints without food: idles (natural regen) until Hitpoints are back to 80%, walking off any npc that attacks
    meanwhile (an aggressive one wanders back), at most 12 times. */
static void rest(void) {
    if (AG->p.current[OSRS_SKILL_HITPOINTS] * 2 > AG->p.base[OSRS_SKILL_HITPOINTS] || edible_slot() >= 0) return;
    dv_note("resting at %d hitpoints", AG->p.current[OSRS_SKILL_HITPOINTS]);
    for (int t = 0, k = 0; t < 4000 && AG->p.current[OSRS_SKILL_HITPOINTS] * 5 < AG->p.base[OSRS_SKILL_HITPOINTS] * 4; t++) {
        uint32_t a = attacker();
        if (a != WORLD_NONE32 && k < 12) {
            const WorldNpc* n = &W->npcs[a];
            dv_note("walking off attacking npc spawn %u to rest", a);
            walk_to(AG->p.x + (AG->p.x >= n->x ? 14 : -14), AG->p.y + (AG->p.y >= n->y ? 14 : -14), AG->plane, 6);
            dv_why[0] = 0;
            k++;
            continue;
        }
        tick();
    }
}

/** The op of npc spawn i that pickpockets coins at the agent's Thieving level, its row's level in *level; 0 for none. */
static int pickpocket_op(uint32_t i, int* level) {
    for (uint8_t k = 1; k <= 5; k++) {
        const SkillNpcOp* e = wsk_npc_op(W->s->npc_spawns[i].npc, k);
        if (!e) continue;
        const SkillRow* r = &SKILL_ROWS[e->row];
        if (r->kind != SKILL_ROW_PICKPOCKET || r->level > AG->p.current[OSRS_SKILL_THIEVING]) continue;
        const SkillThieve* th = &SKILL_THIEVE[r->aux];
        if (th->pouch && W->skill->other->ix->row_on[e->row]) {
            *level = r->level;
            return k;
        }
    }
    return 0;
}

/* Marks pickpocket_until could not walk to this goal. */
static OSRS_THREAD_LOCAL uint32_t dv_bad_marks[16], dv_n_bad_marks;

/* Npc types the agent died working or walking to: every spawn of the type is left out for the goal. */
static OSRS_THREAD_LOCAL uint32_t dv_deadly[8], dv_n_deadly;

static int dv_bad_mark(uint32_t i) {
    for (uint32_t k = 0; k < dv_n_bad_marks && k < 16; k++)
        if (dv_bad_marks[k] == i) return 1;
    for (uint32_t k = 0; k < dv_n_deadly && k < 8; k++)
        if (dv_deadly[k] == W->s->npc_spawns[i].npc) return 1;
    return 0;
}

static void dv_mark_deadly(uint32_t mark) {
    dv_note("died working or walking to npc %u: its type left out", W->s->npc_spawns[mark].npc);
    dv_deadly[dv_n_deadly++ % 8] = W->s->npc_spawns[mark].npc;
}

/** The mark for earn: the highest-level coin pickpocket the agent may attempt, nearest by travel among the 8 nearest of that level. */
static int prey_cmp(const void* a, const void* b);

/** Of n spawns in cand, the nearest by travel: Chebyshev order, 32 per search, until the next batch is farther than the best route
    (Chebyshev never exceeds the travel estimate). Sorts cand. WORLD_NONE32 when none is reachable. */
/* Arrival radius of nearest_spawn's routes: 0 (the spawn's own component) for melee, which must stand beside its prey; 3 for casters. */
static OSRS_THREAD_LOCAL int dv_prey_r = 3;

static uint32_t nearest_spawn(uint32_t* cand, int n) {
    uint32_t best = WORLD_NONE32, best_c = UINT32_MAX;
    dv_sort_x = AG->p.x, dv_sort_y = AG->p.y >= 6400 ? AG->p.y - 6400 : AG->p.y;
    qsort(cand, (size_t)n, sizeof(uint32_t), prey_cmp);
    for (int b = 0; b < n && (uint32_t)cheb(W->npcs[cand[b]].x, W->npcs[cand[b]].y, AG->p.x, AG->p.y) < best_c; b += 32) {
        uint32_t goals[32], costs[32];
        int m = n - b < 32 ? n - b : 32;
        for (int j = 0; j < m; j++) goals[j] = tile_of(W->npcs[cand[b + j]].x, W->npcs[cand[b + j]].y, 0);
        nv_goal_r = dv_prey_r;
        nav_costs(goals, m, costs);
        nv_goal_r = 3;
        for (int j = 0; j < m; j++)
            if (costs[j] < best_c) best_c = costs[j], best = cand[b + j];
    }
    return best;
}

/** The mark for earn: the highest-level coin pickpocket the agent may attempt outside the Wilderness and the desert heat that some route
    reaches (a lower level when none does), nearest by travel. */
static uint32_t pick_mark(void) {
    uint32_t* cand = (uint32_t*)malloc(sizeof(uint32_t) * W->s->npc_spawn_count), best = WORLD_NONE32;
    for (int ceil = 1000; best == WORLD_NONE32;) {
        int top = -1, lv, nc = 0;
        for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
            const WorldNpc* n = &W->npcs[i];
            if (!world_npc_targetable(n) || !pickpocket_op(i, &lv) || lv >= ceil || n->plane || dv_bad_mark(i) ||
                (osrs_world_area(W->s, n->x, n->y, 0) & OSRS_WORLD_AREA_WILDERNESS) || world_desert_hot(n->x, n->y, 0))
                continue;
            if (lv > top) top = lv, nc = 0;
            if (lv == top) cand[nc++] = i;
        }
        if (top < 0) break;
        best = nearest_spawn(cand, nc);
        ceil = top;
    }
    free(cand);
    return best;
}

static uint32_t pick_prey(int lo, int hi, int (*ok)(uint32_t spawn));
static int take(uint16_t obj, int wait);

static int is_cow(uint32_t i) { return !strcmp(OSRS_NPC_DEF_NAMES[W->combat.npc[i].def][0], "Cow"); }

/** Holds at least n coins by killing cows and selling their hides on the GE (each sale once the hides held cover the rest or the
    inventory is full), a cow whose fights keep failing past a transient block (20 tries, or 2 over 100 ticks, no fight landing between) joining
    dv_unattackable. */
static int earn_hides(uint32_t n) {
    dv_where = "earn_hides";
    uint16_t hide = obj_named("cow_hide"), item = wm_item_of_obj(hide);
    uint32_t bid = dv_ge_price(item, 1), net = bid - wm_tax(bid, WM_ITEMS[item].flags);
    uint32_t failing = WORLD_NONE32, fails = 0, since = 0;
    while (coins() < n) {
        if (held(hide) && (!osrs_obj_inv_free_slots(&AG->inv) || held(hide) * net + coins() >= n)) {
            dv_note("selling %u cow hides for %u coins", held(hide), n);
            DV_TRY(ge_offer(hide, 0, 1, 0));
            close_modal();
            continue;
        }
        rest();
        dv_prey_r = 0;
        uint32_t cow = pick_prey(1, 5, is_cow);
        dv_prey_r = 3;
        if (cow == WORLD_NONE32) return dv_fail("no cow to kill");
        if (cow != failing) failing = cow, fails = 0, since = W->tick;
        if (fight(cow, 600)) {
            take(hide, 15);
            failing = WORLD_NONE32;
        } else if (++fails >= 20 || (fails >= 2 && W->tick - since > 100)) {
            dv_note("skipping cow spawn %u after %u failed fights over %u ticks", cow, fails, W->tick - since);
            dv_unattackable[dv_n_unattackable++ % 32] = cow, failing = WORLD_NONE32;
        }
        dv_why[0] = 0;
    }
    return 1;
}

/** Every held obj not in had (other than coins) dropped: the loot a loop picked up, the caller's pack restored. */
static int dv_drop_new(const uint16_t* had) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
        uint16_t o = AG->inv.obj[i];
        int kept = o == OSRS_OBJ_NONE || o == COINS;
        for (int k = 0; k < OSRS_INVENTORY_SIZE && !kept; k++) kept = had[k] == o;
        if (!kept) DV_TRY(drop(o));
    }
    return 1;
}

/** SPELL class of the standard book spell of type at level (any level for -1), 0 for none. */
static int book_class(int type, int level) {
    for (int b = 0; b < WOBS_SPELLS; b++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][b];
        if (r != SKILL_NONE16 && SKILL_SPELL[SKILL_ROWS[r].aux].type == type && (level < 0 || SKILL_ROWS[r].level == level)) return b + 1;
    }
    return 0;
}

/** Lumbridge Home Teleport cast, its cooldown waited out first, and the landing waited out (out of a dead end). */
static int home_teleport(void) {
    wait_idle(20);
    int k = book_class(SKILL_SPELL_HOME, -1);
    UNTIL(k && mask()[WMASK_SPELL + k], SKILL_HOME_TELEPORT_COOLDOWN + 100);
    if (!k || !mask()[WMASK_SPELL + k]) return dv_fail("Home Teleport class %d masked", k);
    act[WHEAD_SPELL] = k;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, 3222, 3218) <= 10 && AG->plane == 0, 60);
    return cheb(AG->p.x, AG->p.y, 3222, 3218) <= 10 ? 1 : dv_fail("Home Teleport left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

/** No route leads from the agent to the Lumbridge spawn (a one-way edge left it somewhere). */
static int dv_stranded(void) {
    uint32_t path[256], cost;
    return nav_any(tile_of(3222, 3218, 0), path, 256, &cost) < 0;
}

/** Pickpockets until done(): the best coin mark the Thieving level allows (re-picked when the level rises or the mark is gone; Home
    Teleport first when no mark is in reach and the agent is stranded), resting at low Hitpoints, never at Hitpoints the mark's max stun hit
    takes to 0 (eats first, else rests to full: world_bot wbot_pickpocket's guard). */
static int dv_pickpocket_until(int (*done)(void)) {
    if (done()) return 1;
    uint16_t had[OSRS_INVENTORY_SIZE];
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) had[i] = AG->inv.obj[i];
    uint32_t mark = WORLD_NONE32;
    int lv = 0, at_level = -1, home = 0;
    uint32_t seen = 0, last = W->tick, deaths = W->tally[AI].deaths;
    for (;;) {
        /* Let the pending roll award its XP and pouch before checking the inventory or the goal. */
        mask();
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
            uint16_t obj = AG->inv.obj[i];
            if (obj == OSRS_OBJ_NONE || !wso_coin_pouch(obj)) continue;
            DV_TRY(inv_op(obj, 1));
            if (held(obj)) return dv_fail("Open-all left %s in inventory", osrs_obj_gameval_name(obj));
        }
        if (done()) break;
        if (!osrs_obj_inv_free_slots(&AG->inv)) DV_TRY(dv_drop_new(had));
        uint32_t before = W->tick;
        rest();
        if (W->tick != before) last = W->tick;
        if (W->tally[AI].deaths != deaths) {
            deaths = W->tally[AI].deaths;
            if (mark != WORLD_NONE32) dv_mark_deadly(mark);
            mark = WORLD_NONE32;
        }
        if (mark == WORLD_NONE32 || !world_npc_targetable(&W->npcs[mark]) || at_level != AG->p.base[OSRS_SKILL_THIEVING]) {
            mark = pick_mark(), last = W->tick;
            if (mark == WORLD_NONE32 && !home && dv_stranded()) {
                DV_TRY(home_teleport());
                home = 1;
                continue;
            }
            if (mark == WORLD_NONE32) return dv_fail("no mark to pickpocket at Thieving %d", AG->p.base[OSRS_SKILL_THIEVING]);
            at_level = AG->p.base[OSRS_SKILL_THIEVING];
            dv_note("pickpocketing npc %u", W->s->npc_spawns[mark].npc);
        }
        if (cheb(W->npcs[mark].x, W->npcs[mark].y, AG->p.x, AG->p.y) > 6 && !go_npc(mark)) {
            if (W->tally[AI].deaths != deaths) deaths = W->tally[AI].deaths, dv_mark_deadly(mark);
            dv_bad_marks[dv_n_bad_marks++ % 16] = mark, mark = WORLD_NONE32, dv_why[0] = 0;
            continue;
        }
        uint32_t progress = AG->p.xp_tenths[OSRS_SKILL_THIEVING] + AG->frozen_until;
        if (progress != seen) seen = progress, last = W->tick;
        if (W->tick - last > 60) {
            dv_note("mark %u gave nothing in 60 ticks: ix %u/%u, delay %u, frozen %d, class %d, dist %d, message %u", mark, AG->ix.kind, AG->ix.handle, AG->delay_state, (int)AG->frozen_until - (int)W->tick, npc_class(mark, pickpocket_op(mark, &lv)), cheb(W->npcs[mark].x, W->npcs[mark].y, AG->p.x, AG->p.y), AG->message);
            dv_bad_marks[dv_n_bad_marks++ % 16] = mark, mark = WORLD_NONE32, last = W->tick;
            continue;
        }
        int op = pickpocket_op(mark, &lv), food = edible_slot();
        if (AG->p.current[OSRS_SKILL_HITPOINTS] <= SKILL_THIEVE[SKILL_ROWS[wsk_npc_op(W->s->npc_spawns[mark].npc, (uint8_t)op)->row].aux].damage_max) {
            if (food >= 0) act[WHEAD_EAT] = 1 + food;
            else {
                dv_note("resting to full before a mark whose stun hit could kill");
                UNTIL(AG->p.current[OSRS_SKILL_HITPOINTS] >= AG->p.base[OSRS_SKILL_HITPOINTS], 4000);
                continue;
            }
        } else if (AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state != WORLD_DELAY_ACTIVE && W->tick >= AG->frozen_until)
            act[WHEAD_PRIMARY] = npc_class(mark, op);
        if (dv_trace && W->tick % 500 == 0)
            dv_note("pickpocket: coins %u, thieving xp %u, mark at %d,%d, class %d, ix %u, message %u", coins(), AG->p.xp_tenths[OSRS_SKILL_THIEVING],
                    W->npcs[mark].x, W->npcs[mark].y, act[WHEAD_PRIMARY], AG->ix.kind, AG->message);
        upkeep();
        tick();
    }
    return dv_drop_new(had);
}

/** dv_pickpocket_until with the food held kept uneaten (bought for what the coins are for). */
static int pickpocket_until(int (*done)(void)) {
    int n0 = dv_n_no_eat;
    for (int i = 0; i < OSRS_INVENTORY_SIZE && dv_n_no_eat < 8; i++)
        if (mask()[WMASK_EAT + 1 + i] && !dv_eat_never(AG->inv.obj[i])) dv_no_eat[dv_n_no_eat++] = AG->inv.obj[i];
    int r = dv_pickpocket_until(done);
    dv_n_no_eat = n0;
    return r;
}

static OSRS_THREAD_LOCAL uint32_t dv_coins_wanted;
static int dv_has_coins(void) { return coins() >= dv_coins_wanted; }

/** Holds at least n coins: the inventory, then the bank, then cow hides sold on the GE for more than 300 below Thieving 25 or without food
    upkeep may eat, else pickpocketing (the best mark the Thieving level allows, resting at low Hitpoints). A full inventory is banked, all
    but the coins. */
static int dv_is_coins(uint16_t o) { return o == COINS; }

static int earn(uint32_t n) {
    dv_where = "earn";
    if (coins() >= n) return 1;
    if (banked(COINS)) {
        DV_TRY(bank_withdraw(COINS, WE_AMT_ALL));
        close_modal();
    }
    if (!osrs_obj_inv_free_slots(&AG->inv)) {
        DV_TRY(bank_all_but(dv_is_coins));
        close_modal();
    }
    if (n > coins() + 300 && (AG->p.base[OSRS_SKILL_THIEVING] < 25 || edible_slot() < 0)) return earn_hides(n);
    uint32_t outer = dv_coins_wanted;
    dv_coins_wanted = n;
    dv_note("earning %u coins (%u held)", n, coins());
    int r = pickpocket_until(dv_has_coins);
    dv_coins_wanted = outer;
    return r;
}

/** Allow one 5% price step above the offer and leave ten coins for travel. */
static int earn_ge(uint32_t unit, uint32_t qty) {
    uint64_t budget = wm_buy_escrow(unit + unit / 20, qty) + 10;
    if (budget > OSRS_OBJ_STACK_LIMIT) return dv_fail("GE budget exceeds carried GP limit");
    return earn((uint32_t)budget);
}

/** Shop price of one obj at the cheapest shop line that stocks it (default stock), UINT32_MAX for none. */
static uint32_t shop_price(uint16_t obj) {
    uint32_t best = UINT32_MAX;
    for (uint32_t r = 0; r < sizeof(WS_ROWS) / sizeof(WS_ROWS[0]); r++)
        if (WS_ROWS[r].obj == obj && WS_ROWS[r].stock > 0 && ws_row_buy_price(&WS_ROWS[r], WS_ROWS[r].stock) < best)
            best = ws_row_buy_price(&WS_ROWS[r], WS_ROWS[r].stock);
    return best;
}

/** Nearest live ground spawn of obj by travel, WORLD_NONE32 for none. */
static uint32_t ground_spawn(uint16_t obj) {
    uint32_t best = WORLD_NONE32, best_c = UINT32_MAX, path[256], cost;
    for (uint32_t i = 0; i < W->s->obj_spawn_count; i++)
        if (W->s->obj_spawns[i].obj == obj) {
            int n = nav_any(W->s->obj_spawns[i].tile, path, 256, &cost);
            if (n >= 0 && cost < best_c) best_c = cost, best = i;
        }
    return best;
}

/** The npc attacking the agent this tick (within 3 ticks) when the agent can beat it (combat level at most its own + 10), fought until it
    dies; 0 when nothing attacks. */
static int defend(void) {
    uint32_t aggr = AG->c.aggr_npc;
    if (!AG->c.pvn_last || AG->c.pvn_last + 3 < W->tick || aggr >= W->s->npc_spawn_count + WORLD_OWNED_NPCS || !world_npc_targetable(&W->npcs[aggr]) ||
        W->combat.npc[aggr].def == WORLD_NONE16 || !world_slayer_wounds(AG, W->combat.npc[aggr].def) ||
        OSRS_NPC_DEFS[W->combat.npc[aggr].def].combat_level > world_combat_level(&AG->p) + 10)
        return 0;
    dv_note("defending against npc spawn %u", aggr);
    int ok = fight(aggr, 1500);
    dv_why[0] = 0;
    return ok;
}

/** Drop a selected spell with a step to a neighbouring tile. */
static void deselect(void) {
    for (int k = WACT_WALK; k < WACT_FAR && obs()[WOBS_SEL_AT] == 255; k++)
        if (mask()[WMASK_PRIMARY + k] && cheb((k - WACT_WALK) / WOBS_GRID, (k - WACT_WALK) % WOBS_GRID, WOBS_GRID_R, WOBS_GRID_R) == 1)
            act[WHEAD_PRIMARY] = k, tick();
}

/** Whether getting n of obj needs room the inventory lacks (a stackable none of which is held and no free slot, or more of an unstackable
    than the free slots). */
static int dv_cramped(uint16_t obj, uint32_t n) {
    uint32_t free = (uint32_t)osrs_obj_inv_free_slots(&AG->inv);
    return osrs_obj_has(obj, OSRS_OBJ_STACKABLE) ? !held(obj) && !free : n - held(obj) > free && n - held(obj) < OSRS_INVENTORY_SIZE;
}

/** Takes obj from the ground in view (PRIMARY take class), waiting up to wait ticks for it to appear; an attacker is fought back (defend)
    only while nothing shows after 8 ticks (a boss's drop lands as its death ends). A selection left live is dropped first. */
static int take(uint16_t obj, int wait) {
    uint32_t before = held(obj);
    int seen = 0;
    if (dv_cramped(obj, 1)) return dv_fail("no room to take the %s", osrs_obj_gameval_name(obj));
    if (!clear_item_selection()) return dv_fail("cannot cancel the selected item");
    deselect();
    for (int t = 0; t < wait && held(obj) == before; t++) {
        int c = obj_take_class(obj);
        if (!c && t >= 8 && defend()) continue;
        seen |= c != 0;
        if (c && AG->ix.kind != WORLD_TARGET_OBJ && AG->delay_state == WORLD_DELAY_NONE) act[WHEAD_PRIMARY] = c;
        if (c && t % 16 == 15)
            for (int k = 0; k < OA->n_obj; k++)
                if (OA->obj[k].obj == obj) walk_to(tx(OA->obj[k].tile), ty(OA->obj[k].tile), tp(OA->obj[k].tile), 0);
        upkeep();
        tick();
    }
    return held(obj) > before ? 1 : dv_fail("%s %s", seen ? "could not take the" : "no", osrs_obj_gameval_name(obj));
}

/** Inventory slots dv_make_room can free: empty or holding a tradeable obj other than coins. */
static uint32_t dv_roomy_slots(void) {
    uint32_t n = 0;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        n += AG->inv.obj[s] == OSRS_OBJ_NONE || (AG->inv.obj[s] != COINS && osrs_obj_has(AG->inv.obj[s], OSRS_OBJ_TRADEABLE));
    return n;
}

/** The current errand: the objs of the get() calls run with no tick between them (nested ones included), which dv_make_room never banks. */
static OSRS_THREAD_LOCAL uint16_t dv_errand[OSRS_INVENTORY_SIZE];
static OSRS_THREAD_LOCAL uint32_t dv_errand_n, dv_errand_tick, dv_errand_depth;

static int dv_in_errand(uint16_t o) {
    if (!dv_errand_depth && W->tick != dv_errand_tick) return 0;
    for (uint32_t k = 0; k < dv_errand_n; k++)
        if (dv_errand[k] == o) return 1;
    return 0;
}

/** Banks held objs, tradeable ones first, never coins, obj or the current errand's, until n of obj fit (a quest's untradeable key items
    only when no tradeable makes room). */
static int dv_make_room(uint16_t obj, uint32_t n) {
    for (int untradeable = 0; untradeable < 2 && dv_cramped(obj, n); untradeable++)
        for (int s = 0; s < OSRS_INVENTORY_SIZE && dv_cramped(obj, n); s++) {
            uint16_t o = AG->inv.obj[s];
            if (o == OSRS_OBJ_NONE || o == COINS || o == obj || dv_in_errand(o) || !osrs_obj_has(o, OSRS_OBJ_TRADEABLE) != untradeable) continue;
            DV_TRY(bank_deposit(o, WE_AMT_ALL));
        }
    close_modal();
    return dv_cramped(obj, n) ? dv_fail("no room for %u %s", n, osrs_obj_gameval_name(obj)) : 1;
}

static int dv_get(uint16_t obj, uint32_t n) {
    dv_where = "get";
    if (held(obj) >= n) return 1;
    if (banked(obj)) {
        if (dv_cramped(obj, n)) DV_TRY(dv_make_room(obj, n));
        DV_TRY(bank_withdraw(obj, held(obj) + banked(obj) >= n && n - held(obj) <= 1 ? WE_AMT_1 : WE_AMT_ALL));
        close_modal();
        if (held(obj) >= n) return 1;
        if (banked(obj)) return dv_fail("withdrew %u of %u %s, %u left in the bank (%d free slots)", held(obj), n, osrs_obj_gameval_name(obj), banked(obj),
                                        osrs_obj_inv_free_slots(&AG->inv));
    }
    if (dv_cramped(obj, n)) DV_TRY(dv_make_room(obj, n));
    uint32_t want = n - held(obj), price = shop_price(obj);
    uint16_t item = wm_item_of_obj(obj);
    uint32_t ge = item == WM_NO_ITEM ? UINT32_MAX : dv_ge_price(item, 0);
    dv_note("get %u %s: shop %u, GE estimate %u", want, osrs_obj_gameval_name(obj), price, ge);
    uint8_t op;
    if (price != UINT32_MAX && price <= ge && shop_with(obj, &op, 0, want) == WORLD_NONE32 && dv_stranded()) DV_TRY(home_teleport());
    if (price != UINT32_MAX && price <= ge && shop_with(obj, &op, 0, want) != WORLD_NONE32) {
        for (int round = 0; held(obj) < n && round < 6; round++) {
            DV_TRY(earn(price * (n - held(obj)) * 3 / 2 + 20));
            if (!shop_buy(obj, n - held(obj)) && coins() >= price) ticks(200);
            dv_why[0] = 0;
        }
        if (held(obj) >= n) return 1;
        if (ge == UINT32_MAX) return dv_fail("%s: holding %u of %u after the shop", osrs_obj_gameval_name(obj), held(obj), n);
        dv_why[0] = 0, want = n - held(obj);
    }
    int fits = osrs_obj_has(obj, OSRS_OBJ_STACKABLE) || want <= (uint32_t)osrs_obj_inv_free_slots(&AG->inv);
    uint32_t goal = fits ? n : banked(obj) + want;
    if (ge != UINT32_MAX && (fits ? held(obj) : banked(obj)) < goal) {
        DV_TRY(open_ge());
        close_modal();
    }
    for (int round = 0; ge != UINT32_MAX && round < 6 && (fits ? held(obj) : banked(obj)) < goal; round++) {
        uint32_t rest = goal - (fits ? held(obj) : banked(obj));
        DV_TRY(earn_ge(ge, rest));
        DV_TRY(ge_offer(obj, rest, 0, !fits));
        close_modal();
    }
    if (ge != UINT32_MAX) return (fits ? held(obj) : banked(obj)) >= goal ? 1 : dv_fail("GE bought %u of %u %s", held(obj), n, osrs_obj_gameval_name(obj));
    if (held(obj) >= n) return 1;
    uint32_t sp = ground_spawn(obj);
    if (sp != WORLD_NONE32) {
        uint32_t t = W->s->obj_spawns[sp].tile;
        dv_note("get %s: ground spawn at %d,%d,%d (respawn %u)", osrs_obj_gameval_name(obj), tx(t), ty(t), tp(t), W->s->obj_spawns[sp].respawn_ticks);
        while (held(obj) < n) {
            DV_TRY(go(tx(t), ty(t), tp(t), 1));
            DV_TRY(take(obj, W->s->obj_spawns[sp].respawn_ticks + 20));
        }
        return 1;
    }
    return dv_fail("no shop, ground spawn or GE line for %s", osrs_obj_gameval_name(obj));
}

/** Holds at least n of obj: the inventory, the bank (room made first, dv_make_room), a reachable shop when no dearer than the GE (Home
    Teleport first when none is reachable and the agent is stranded; six rounds of earning and buying, a restock waited out when the coins
    were there), the GE (an unstackable buy that does not fit the inventory goes to the bank), a ground spawn; coins earned as needed. */
static int get(uint16_t obj, uint32_t n) {
    if (!dv_errand_depth && W->tick != dv_errand_tick) dv_errand_n = 0;
    if (!dv_in_errand(obj)) {
        if (dv_errand_n == OSRS_INVENTORY_SIZE) return dv_fail("an errand of more than %d objs", OSRS_INVENTORY_SIZE);
        dv_errand[dv_errand_n++] = obj;
    }
    dv_errand_depth++;
    int r = dv_get(obj, n);
    dv_errand_depth--;
    dv_errand_tick = W->tick;
    return r;
}

/* ---- combat training ---- */

/** Wears obj from the inventory through the EQUIP head. */
static int wear(uint16_t obj) {
    int s;
    for (int t = 0; (s = inv_action_slot(obj, mask() + WMASK_EQUIP + 1, 1)) < 0 && t < 10; t++) tick();
    if (s < 0)
        return dv_fail("cannot wear %s (slot %d, modal %u, %d free)", osrs_obj_gameval_name(obj), inv_slot(obj), AG->modal, osrs_obj_inv_free_slots(&AG->inv));
    act[WHEAD_EQUIP] = 1 + s;
    tick();
    return AG->worn.obj[osrs_obj_equip(obj)->wearpos[0]] == obj ? 1 : dv_fail("%s not worn (message %u)", osrs_obj_gameval_name(obj), AG->message);
}

/** SIDE stance class k (0..3) when the wielded weapon's tab has it. */
static int stance(int k) {
    if (world_autocast(AG) == WORLD_NONE16 && world_stance_slot(AG) == k) return 1;
    if (!mask()[WMASK_SIDE + WACT_SIDE_STYLE + k]) return 0;
    act[WHEAD_SIDE] = WACT_SIDE_STYLE + k;
    tick();
    return 1;
}

static int prey_cmp(const void* a, const void* b) {
    const WorldNpc *x = &W->npcs[*(const uint32_t*)a], *y = &W->npcs[*(const uint32_t*)b];
    int dx = cheb(x->x, x->y, dv_sort_x, dv_sort_y), dy = cheb(y->x, y->y, dv_sort_x, dv_sort_y);
    return dx < dy ? -1 : dx > dy;
}

/** The attackable plane-0 spawn outside the Wilderness with a combat level in [lo, hi] (and ok) nearest by travel. */
static uint32_t pick_prey(int lo, int hi, int (*ok)(uint32_t spawn)) {
    uint32_t* cand = (uint32_t*)malloc(sizeof(uint32_t) * W->s->npc_spawn_count);
    int nc = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const WorldNpc* n = &W->npcs[i];
        uint16_t def = W->combat.npc[i].def;
        if (n->plane || def == WORLD_NONE16 || !world_npc_targetable(n) || !OSRS_NPC_DEFS[def].attack_op) continue;
        int lv = OSRS_NPC_DEFS[def].combat_level;
        if (lv < lo || lv > hi || (osrs_world_area(W->s, n->x, n->y, 0) & OSRS_WORLD_AREA_WILDERNESS) || (ok && !ok(i))) continue;
        int skip = 0;
        for (uint32_t k = 0; k < dv_n_unattackable && k < 32; k++) skip |= dv_unattackable[k] == i;
        if (!skip) cand[nc++] = i;
    }
    nv_may_lift = 1;
    uint32_t best = nearest_spawn(cand, nc);
    nv_may_lift = 0;
    free(cand);
    return best;
}

/** The driver's process-wide state on w: coins, the bot site tables, the travel graph. Once, before any goal thread. */
static void drive_setup(World* w) {
    COINS = obj_named("coins");
    DV_BS = wbot_static_create(w->s, w->skill->ix, w->skill->other->ix);
    nav_build(w);
}

/* ---- the goal runner ---- */

/* gap: NULL when the goal must be achieved, else why it is not today (root cause, why it stays unfixed): the gate fails when a goal
   without a gap fails or a goal with one is achieved. */
typedef struct {
    const char* name;
    int (*run)(void);
    uint32_t budget;
    int agents;
    const char* gap;
} Goal;

typedef struct {
    int achieved;
    uint32_t ticks, deaths;
    char why[256];
} GoalResult;

/** Reserve the last account for GE orders, separate from every scripted quest or trade partner. */
static WenvVec drive_world(int players) {
    char seed[48];
    const char* over[3] = {"env.life_ticks=1000000000", "env.score_world_every=0"};
    int n_over = 2;
    if (getenv("ACHIEVE_SEED")) snprintf(seed, sizeof(seed), "env.seed=%s", getenv("ACHIEVE_SEED")), over[n_over++] = seed;
    return heads_world(players + 1, over, n_over);
}

/** Runs goal g in a world of its own. Driver state is per process: the caller runs each goal in a fresh fork. */
static GoalResult goal_run(const Goal* g) {
    GoalResult r = {0};
    drive_world(g->agents);
    tick();
    dv_t0 = W->tick, dv_budget = g->budget;
    tick_hook = dv_budget_hook;
    if (!g->run) snprintf(dv_why, sizeof(dv_why), "not written");
    else if (!setjmp(dv_jmp)) r.achieved = g->run();
    tick_hook = NULL;
    drive(0);
    r.ticks = W->tick - dv_t0;
    r.deaths = W->tally[0].deaths;
    if (!r.achieved && !dv_why[0]) snprintf(dv_why, sizeof(dv_why), "script returned 0 (last in %s)", dv_where);
    memcpy(r.why, dv_why, sizeof(r.why));
    return r;
}

#endif
