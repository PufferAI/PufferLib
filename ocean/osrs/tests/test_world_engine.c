/* World engine contract on the real world.bin (OSRS_WORLD_BIN).
   Sources: rsmod engine/interact Interactions.kt (static targets op only post-move and only without moving, ap pre-move),
   api/game-process PlayerInteractionProcessor.kt (reroute, can't reach), NpcWanderModeProcessor.kt (wander roll
   randomBoolean(8) every tick incl. mid-walk, RESPAWN_IDLE_REQUIREMENT 500), PlayerIdShuffleProcess.kt (SHUFFLE_INTERVAL
   100..150), RouteFinding.kt (128 window), Woodcutting.kt (actionDelay = clock + 3, roll when equal: one roll per 4 ticks),
   content/generic doors DoorConfigs.kt DURATION 500 (= LostCity doors.rs2 loc_del(500), wiki Door 300 s);
   LostCity engine Player.ts (tryInteract(stepsTaken == 0), processQueues: strong closes modal, weak cleared by
   closeModal, canAccess, validateTarget changetype), PlayerOps.ts (P_ARRIVEDELAY lastMovement >= tick, P_DELAY tick+1+n),
   OpHeldHandler.ts / MoveClickHandler.ts (delayed players drop clicks, clearPendingAction), World.ts addObj (stack merge);
   wiki Drop (tradeables private 100 ticks then public, despawn 300 ticks, untradeables never public, Wilderness drops
   visible to others immediately);
   ARCHITECTURE.md dormancy default (wake at spawn after >= 500 dormant ticks). */
#include <pthread.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ocean/osrs/tests/world_engine_fixture.h"
#include "ocean/osrs/tests/osrs_test_check.h"

#define LUM_X 3222u
#define LUM_Y 3218u
#define VAR_X 3212u
#define VAR_Y 3424u

static const OsrsWorldStatic* S;
static const OsrsWorldReach* R;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];

static void step(World* w) {
    world_step(w, SC, IN);
    memset(IN, 0, sizeof(IN));
}

static void steps(World* w, int n) {
    for (int i = 0; i < n; i++) step(w);
}

static int cheb(int ax, int ay, int bx, int by) {
    int dx = ax > bx ? ax - bx : bx - ax, dy = ay > by ? ay - by : by - ay;
    return dx > dy ? dx : dy;
}

static WorldTarget loc_target(WorldLoc l, uint8_t op) {
    return (WorldTarget){.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle,
                         .ap_range = WORLD_DEFAULT_AP_RANGE};
}

static WorldInput click_loc(WorldLoc l, uint8_t op) {
    return (WorldInput){.tile = l.tile, .type = l.def, .click = WORLD_CLICK_LOC, .op = op, .shape_angle = l.shape_angle};
}

static WorldInput click_walk(uint32_t x, uint32_t y, uint32_t plane) {
    return (WorldInput){.tile = osrs_world_pack_tile(x, y, plane), .click = WORLD_CLICK_WALK};
}

typedef int (*LocFilter)(const World*, WorldLoc);

/* Nearest-first live loc around (cx, cy) on plane 0 passing ok. */
static WorldLoc find_loc(const World* w, uint32_t cx, uint32_t cy, int radius, LocFilter ok, int skip) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (int zx = -(radius / 8 + 1); zx <= radius / 8 + 1; zx++)
        for (int zy = -(radius / 8 + 1); zy <= radius / 8 + 1; zy++) {
            WorldLoc locs[256];
            int n = world_zone_locs(w, osrs_world_zone(S, cx + (uint32_t)(zx * 8), cy + (uint32_t)(zy * 8), 0), locs, 256);
            for (int i = 0; i < n; i++) {
                int d = cheb((int)osrs_world_tile_x(locs[i].tile), (int)osrs_world_tile_y(locs[i].tile), (int)cx, (int)cy);
                if (d > radius || !ok(w, locs[i])) continue;
                if (skip-- > 0) continue;
                if (d < best_d) best = locs[i], best_d = d;
            }
        }
    return best;
}

static int scenery_1x1(const World* w, WorldLoc l) {
    const OsrsWorldLocDef* d = &w->s->loc_defs[l.def];
    uint32_t x = osrs_world_tile_x(l.tile), y = osrs_world_tile_y(l.tile);
    int open = 0;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++) open += (dx || dy) && fix_open(w, x + (uint32_t)dx, y + (uint32_t)dy, 0);
    return (l.shape_angle >> 2) == 10 && d->size_x == 1 && d->size_y == 1 && d->op[0] && d->blockwalk && !d->block_access && open == 8;
}

/* accept(): a size-1 agent standing on (x, y) routes to the loc's reach. */
static int reaches(const World* w, uint32_t x, uint32_t y, const void* ctx) {
    const WorldLoc* l = (const WorldLoc*)ctx;
    const OsrsWorldLocDef* d = &w->s->loc_defs[l->def];
    WorldAgent probe;
    memset(&probe, 0, sizeof(probe));
    probe.p.x = (int)x, probe.p.y = (int)y;
    EncounterRouteInput in = {.target_x = (int)osrs_world_tile_x(l->tile), .target_y = (int)osrs_world_tile_y(l->tile), .target_size = 1,
                              .target_kind = ENCOUNTER_ROUTE_TARGET_LOC_REACH,
                              .loc = {(int8_t)(l->shape_angle >> 2), (uint8_t)(l->shape_angle & 3), d->size_x, d->size_y, d->block_access}};
    return world_route(w, SC, &probe, in).outcome == ROUTE_REACHED_TARGET;
}

/* An open tile at Chebyshev distance lo..hi from (x, y) that accept() likes, scanning rings outward. */
static int find_tile(const World* w, uint32_t x, uint32_t y, int lo, int hi, int (*accept)(const World*, uint32_t, uint32_t, const void*),
                     const void* ctx, uint32_t* ox, uint32_t* oy) {
    for (int d = lo; d <= hi; d++)
        for (int dx = -d; dx <= d; dx++)
            for (int dy = -d; dy <= d; dy++) {
                if (cheb(dx, dy, 0, 0) != d) continue;
                uint32_t tx = x + (uint32_t)dx, ty = y + (uint32_t)dy;
                if (!fix_open(w, tx, ty, 0) || (accept && !accept(w, tx, ty, ctx))) continue;
                *ox = tx, *oy = ty;
                return 1;
            }
    return 0;
}

static World* fresh(uint64_t seed, uint32_t agents) {
    World* w = world_create(S, seed, agents);
    fix_tables(S);
    fix_log_n = 0;
    fix_log_on = 1;
    return w;
}

static void test_op_after_arrival(void) {
    printf("op after arrival (static target ops post-move only without moving)\n");
    World* w = fresh(1, 1);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    CHECK("found scenery near Lumbridge", l.src != WORLD_NONE32);
    fix_op[(size_t)l.def * 5] = S_LOG;
    uint32_t x, y;
    CHECK("found start tile", find_tile(w, osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), 5, 7, reaches, &l, &x, &y));
    world_agent_place(w, 0, x, y, 0);
    steps(w, 2);
    IN[0] = click_loc(l, 1);
    WorldTarget t = loc_target(l, 1);
    uint32_t last_move = WORLD_NONE32;
    int reach_on_last_move = 0, moved_on_op = -1;
    for (int i = 0; i < 40 && !fix_count(S_LOG, 0); i++) {
        uint32_t tick = w->tick + 1;
        step(w);
        if (w->agents[0].steps_taken) {
            last_move = tick;
            reach_on_last_move = world_target_op_reach(w, &w->agents[0], &t);
        }
        if (fix_count(S_LOG, 0)) moved_on_op = w->agents[0].steps_taken;
    }
    CHECK("op fired", fix_count(S_LOG, 0) == 1);
    CHECK("agent walked", last_move != WORLD_NONE32);
    CHECK("arrival tick already in op reach", reach_on_last_move);
    ASSERT_INT_EQ("op one tick after the arrival step", (int)fix_first_tick(S_LOG, 0), (int)last_move + 1);
    ASSERT_INT_EQ("no movement on the op tick", moved_on_op, 0);
    CHECK("interaction cleared after op", w->agents[0].ix.kind == WORLD_TARGET_NONE);

    /* Use is not a sixth loc op: it must not run the next definition's first op or approach script. */
    if (l.def + 1u >= S->loc_def_count) world_abort("fixture: expected scenery with a following loc definition");
    fix_op[(size_t)(l.def + 1) * 5] = fix_ap[(size_t)(l.def + 1) * 5] = S_DEPLETE;
    CHECK("holding logs", w_inv_add(w, 0, FIX_LOGS, 1));
    IN[0] = click_loc(l, WORLD_OP_USE);
    step(w);
    CHECK("unbound use reports nothing interesting", w->agents[0].message == WORLD_MSG_NOTHING_INTERESTING);
    CHECK("use leaves the scenery intact", world_loc_find(w, l.tile, l.def, l.shape_angle).src != WORLD_NONE32);
    world_destroy(w);
}

typedef struct {
    WorldTarget t;
    WorldLoc l;
} ApCtx;

static int ap_tile(const World* w, uint32_t x, uint32_t y, const void* ctx) {
    WorldAgent probe;
    memset(&probe, 0, sizeof(probe));
    probe.p.x = (int)x, probe.p.y = (int)y;
    return world_target_ap_reach(w, &probe, &((const ApCtx*)ctx)->t) && reaches(w, x, y, &((const ApCtx*)ctx)->l);
}

static void test_ap(void) {
    printf("ap scripts run pre-move from ap range, engine ap falls back to op\n");
    World* w = fresh(2, 1);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    fix_op[(size_t)l.def * 5] = S_LOG;
    fix_ap[(size_t)l.def * 5] = S_AP;
    ApCtx ctx = {loc_target(l, 1), l};
    uint32_t x, y;
    CHECK("found ap tile", find_tile(w, osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), 3, 6, ap_tile, &ctx, &x, &y));
    world_agent_place(w, 0, x, y, 0);
    steps(w, 2);
    uint32_t t0 = w->tick + 1;
    IN[0] = click_loc(l, 1);
    step(w);
    ASSERT_INT_EQ("ap ran on the click tick", (int)fix_first_tick(S_AP, 0), (int)t0);
    CHECK("op did not run", fix_count(S_LOG, 0) == 0);
    CHECK("ap ran without moving", w->agents[0].p.x == (int)x && w->agents[0].p.y == (int)y && !w->agents[0].steps_taken);
    CHECK("interaction completed", w->agents[0].ix.kind == WORLD_TARGET_NONE);

    fix_ap[(size_t)l.def * 5] = WORLD_SCRIPT_NONE;
    steps(w, 2);
    IN[0] = click_loc(l, 1);
    step(w);
    CHECK("engine ap switched the interaction to op range", w->agents[0].ix.kind == WORLD_TARGET_LOC && w->agents[0].ix.ap_range == -1);
    for (int i = 0; i < 30 && !fix_count(S_LOG, 0); i++) step(w);
    CHECK("op ran after walking up", fix_count(S_LOG, 0) == 1);
    world_destroy(w);
}

static void test_aprange_cant_reach(void) {
    printf("an ap script that only calls p_aprange: walk the route out, then \"I can't reach that\" (rsmod postMovementInteraction)\n");
    World* w = fresh(13, 1);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    fix_ap[(size_t)l.def * 5] = S_AP_KEEP;
    ApCtx ctx = {loc_target(l, 1), l};
    uint32_t x, y;
    CHECK("found ap tile", find_tile(w, osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), 3, 6, ap_tile, &ctx, &x, &y));
    world_agent_place(w, 0, x, y, 0);
    steps(w, 2);
    IN[0] = click_loc(l, 1);
    int cant = 0;
    for (int i = 0; i < 40 && !cant; i++) {
        step(w);
        cant = w->agents[0].message == WORLD_MSG_CANT_REACH;
    }
    CHECK("can't reach message", cant);
    CHECK("interaction cleared", w->agents[0].ix.kind == WORLD_TARGET_NONE);
    CHECK("ap script ran", fix_count(S_AP_KEEP, 0) > 0);
    world_destroy(w);
}

static void test_cant_reach(void) {
    printf("unreachable loc: walk to the fallback tile, then \"I can't reach that\" and the interaction ends\n");
    World* w = fresh(3, 1);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    fix_op[(size_t)l.def * 5] = S_LOG;
    uint32_t lx = osrs_world_tile_x(l.tile), ly = osrs_world_tile_y(l.tile), ring[8];
    int nring = 0;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
            if (dx || dy) ring[nring++] = world_loc_add(w, l.def, osrs_world_pack_tile(lx + (uint32_t)dx, ly + (uint32_t)dy, 0), 10 << 2, 0);
    uint32_t x, y;
    CHECK("found start tile", find_tile(w, lx, ly, 5, 7, NULL, NULL, &x, &y));
    world_agent_place(w, 0, x, y, 0);
    IN[0] = click_loc(l, 1);
    step(w);
    CHECK("interaction set", w->agents[0].ix.kind == WORLD_TARGET_LOC || w->agents[0].message == WORLD_MSG_CANT_REACH);
    int cant = w->agents[0].message == WORLD_MSG_CANT_REACH;
    for (int i = 0; i < 40 && w->agents[0].ix.kind != WORLD_TARGET_NONE; i++) {
        step(w);
        cant |= w->agents[0].message == WORLD_MSG_CANT_REACH;
    }
    CHECK("can't reach message", cant);
    CHECK("interaction cleared", w->agents[0].ix.kind == WORLD_TARGET_NONE);
    CHECK("op never ran", fix_count(S_LOG, 0) == 0);
    for (int i = 0; i < nring; i++) world_loc_revert(w, (uint16_t)(ring[i] & ~WORLD_LOC_DELTA_BIT));
    uint32_t overlays = 0;
    for (uint32_t i = 0; i < S->slot_count * 4; i++) overlays += w->region_overlays[i];
    ASSERT_INT_EQ("collision edits undone free every overlay", (int)overlays, 0);
    world_destroy(w);
}

static void test_interrupts_queues_timers(void) {
    printf("interrupts, queues, timers, delays\n");
    World* w = fresh(4, 1);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    fix_op[(size_t)l.def * 5] = S_LOG;
    uint32_t x, y;
    CHECK("found start tile", find_tile(w, osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), 6, 8, reaches, &l, &x, &y));
    world_agent_place(w, 0, x, y, 0);
    WorldAgent* a = &w->agents[0];

    IN[0] = click_loc(l, 1);
    step(w);
    CHECK("interaction set", a->ix.kind == WORLD_TARGET_LOC);
    IN[0] = click_walk(x, y, 0);
    step(w);
    CHECK("walk click clears the interaction", a->ix.kind == WORLD_TARGET_NONE);

    w_inv_add(w, 0, FIX_LOGS, 1);
    IN[0] = click_loc(l, 1);
    step(w);
    w_open_modal(w, 0, WORLD_MODAL_BANK);
    uint32_t drop_tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, 0);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = 0};
    step(w);
    CHECK("inventory op clears the interaction", a->ix.kind == WORLD_TARGET_NONE);
    CHECK("inventory op closes the modal", a->modal == WORLD_MODAL_NONE);
    CHECK("dropped obj on the tile it was dropped from", world_obj_find(w, drop_tile, FIX_LOGS, 0) != WORLD_NONE16);

    fix_log_n = 0;
    w_open_modal(w, 0, WORLD_MODAL_BANK);
    w_queue(w, 0, WORLD_QUEUE_WEAK, S_Q_WEAK, 0, 0);
    w_queue(w, 0, WORLD_QUEUE_NORMAL, S_Q_NORMAL, 0, 0);
    step(w);
    CHECK("modal blocks normal and weak queues", a->queue_n == 2 && fix_log_n == 0);
    IN[0] = click_walk((uint32_t)a->p.x, (uint32_t)a->p.y, 0);
    step(w);
    CHECK("click closes the modal and drops the weak queue", fix_count(S_Q_NORMAL, 0) == 1 && fix_count(S_Q_WEAK, 0) == 0 && a->queue_n == 0);

    fix_log_n = 0;
    w_open_modal(w, 0, WORLD_MODAL_BANK);
    w_queue(w, 0, WORLD_QUEUE_NORMAL, S_Q_NORMAL, 0, 0);
    w_queue(w, 0, WORLD_QUEUE_STRONG, S_Q_STRONG, 0, 0);
    step(w);
    CHECK("strong queue closes the modal and both run", a->modal == WORLD_MODAL_NONE && fix_count(S_Q_STRONG, 0) == 1 && fix_count(S_Q_NORMAL, 0) == 1);

    fix_log_n = 0;
    WorldTarget none = {.kind = WORLD_TARGET_NONE};
    uint32_t t0 = w->tick;
    w_delay(w, 0, 3, WORLD_SCRIPT_NONE, &none, 0);
    w_queue(w, 0, WORLD_QUEUE_SOFT, S_Q_SOFT, 0, 0);
    w_queue(w, 0, WORLD_QUEUE_NORMAL, S_Q_NORMAL, 0, 0);
    IN[0] = click_walk((uint32_t)a->p.x + 3, (uint32_t)a->p.y, 0);
    step(w);
    CHECK("soft queue runs while delayed", fix_first_tick(S_Q_SOFT, 0) == t0 + 1);
    CHECK("normal queue waits while delayed", fix_count(S_Q_NORMAL, 0) == 0);
    CHECK("delayed agent drops clicks", a->route_n == 0);
    steps(w, 4);
    ASSERT_INT_EQ("p_delay(3) at the end of tick t resumes at t + 4", (int)fix_first_tick(S_Q_NORMAL, 0), (int)t0 + 4);

    fix_log_n = 0;
    t0 = w->tick;
    w_timer_set(w, 0, WORLD_TIMER_NORMAL, S_TIMER, 5);
    w_timer_set(w, 0, WORLD_TIMER_SOFT, S_TIMER_SOFT, 5);
    steps(w, 6);
    w_open_modal(w, 0, WORLD_MODAL_BANK);
    steps(w, 5);
    CHECK("normal timer fires at +5 then pauses in a modal", fix_count(S_TIMER, 0) == 1 && fix_first_tick(S_TIMER, 0) == t0 + 5);
    CHECK("soft timer keeps firing in a modal", fix_count(S_TIMER_SOFT, 0) == 2);
    world_destroy(w);
}

static void test_arrive_delay(void) {
    printf("search: op -> p_arrivedelay -> p_delay(2) -> loc_change for 10 ticks\n");
    World* w = fresh(5, 2);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    fix_op[(size_t)l.def * 5] = S_SEARCH;
    uint32_t lx = osrs_world_tile_x(l.tile), ly = osrs_world_tile_y(l.tile), x, y;
    CHECK("found start tile", find_tile(w, lx, ly, 5, 7, reaches, &l, &x, &y));
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, lx + 1, ly, 0);
    steps(w, 3);
    IN[0] = click_loc(l, 1);
    for (int i = 0; i < 40 && !fix_count(S_SEARCH_DONE, 0); i++) step(w);
    uint32_t t = fix_first_tick(S_SEARCH, 0);
    ASSERT_INT_EQ("arrive delay resumes the next tick", (int)fix_first_tick(S_SEARCH_ARRIVED, 0), (int)t + 1);
    ASSERT_INT_EQ("p_delay(2) after it resumes 3 ticks later", (int)fix_first_tick(S_SEARCH_DONE, 0), (int)t + 4);
    CHECK("loc gone after the change", world_loc_find(w, l.tile, l.def, l.shape_angle).src == WORLD_NONE32);
    while (w->tick < t + 13) step(w);
    CHECK("still gone before the revert tick", world_loc_find(w, l.tile, l.def, l.shape_angle).src == WORLD_NONE32);
    step(w);
    CHECK("loc back 10 ticks after the change", world_loc_find(w, l.tile, l.def, l.shape_angle).src == l.src);

    fix_log_n = 0;
    uint32_t t0 = w->tick + 1;
    IN[1] = click_loc(l, 1);
    for (int i = 0; i < 10; i++) step(w);
    CHECK("already adjacent: op on the click tick", fix_first_tick(S_SEARCH, 1) == t0);
    CHECK("no arrive delay without movement", fix_count(S_SEARCH_ARRIVED, 1) == 0);
    ASSERT_INT_EQ("delay chain from the click tick", (int)fix_first_tick(S_SEARCH_DONE, 1), (int)t0 + 3);
    world_destroy(w);
}

static int closed_door(const World* w, WorldLoc l) {
    const OsrsWorldLocDef* d = &w->s->loc_defs[l.def];
    if ((l.shape_angle >> 2) != 0 || !fix_def_op(w->s, l.def, "Open") || !d->blockwalk) return 0;
    static const int dx[4] = {-1, 0, 1, 0}, dy[4] = {0, 1, 0, -1};
    uint32_t a = l.shape_angle & 3, x = osrs_world_tile_x(l.tile), y = osrs_world_tile_y(l.tile);
    return fix_open(w, x, y, 0) && fix_open(w, x + (uint32_t)dx[a], y + (uint32_t)dy[a], 0) &&
        !(world_step_mask(w, x, y, 0) & world_step_bit(dx[a], dy[a]));
}

static uint32_t overlay_total(const World* w) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < S->slot_count * 4; i++) n += w->region_overlays[i];
    return n;
}

static void test_door(void) {
    printf("door: open swaps geometry through the collision delta, reverts after 500 ticks, close reverts at once\n");
    World* w = fresh(6, 1);
    fix_bind_bench(S);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 60, closed_door, 0);
    CHECK("found a closed door near Lumbridge", l.src != WORLD_NONE32);
    static const int dx[4] = {-1, 0, 1, 0}, dy[4] = {0, 1, 0, -1};
    uint32_t a = l.shape_angle & 3, x = osrs_world_tile_x(l.tile), y = osrs_world_tile_y(l.tile);
    uint32_t nx = x + (uint32_t)dx[a], ny = y + (uint32_t)dy[a];
    world_agent_place(w, 0, x, y, 0);
    steps(w, 2);
    uint32_t t0 = w->tick + 1;
    IN[0] = click_loc(l, (uint8_t)fix_def_op(S, l.def, "Open"));
    step(w);
    CHECK("door op ran on the click tick", fix_first_tick(S_DOOR_OPEN, 0) == t0);
    CHECK("closed door gone", world_loc_find(w, l.tile, l.def, l.shape_angle).src == WORLD_NONE32);
    CHECK("step through the doorway open", world_step_mask(w, x, y, 0) & world_step_bit(dx[a], dy[a]));
    CHECK("collision overlay in use", overlay_total(w) > 0);
    EncounterRouteResult r = world_route(w, SC, &w->agents[0], (EncounterRouteInput){
        .target_x = (int)nx, .target_y = (int)ny, .target_size = 1, .target_kind = ENCOUNTER_ROUTE_TARGET_TILE});
    CHECK("route walks through the open doorway", r.outcome == ROUTE_REACHED_TARGET && r.distance == 1);
    while (w->tick < t0 + 499) step(w);
    CHECK("open until tick +500", world_step_mask(w, x, y, 0) & world_step_bit(dx[a], dy[a]));
    step(w);
    CHECK("closed again at tick +500", !(world_step_mask(w, x, y, 0) & world_step_bit(dx[a], dy[a])));
    CHECK("static door back", world_loc_find(w, l.tile, l.def, l.shape_angle).src == l.src);
    ASSERT_INT_EQ("revert frees every overlay", (int)overlay_total(w), 0);

    IN[0] = click_loc(l, (uint8_t)fix_def_op(S, l.def, "Open"));
    step(w);
    uint32_t open_tile = world_door_tile(l.tile, l.shape_angle, WORLD_DOOR_OPEN);
    WorldLoc o = world_loc_find(w, open_tile, fix_pair[l.def], world_door_shape_angle(l.shape_angle, WORLD_DOOR_OPEN));
    CHECK("open door stands at the rsmod translation", o.src != WORLD_NONE32 && (o.src & WORLD_LOC_DELTA_BIT));
    IN[0] = click_loc(o, (uint8_t)fix_def_op(S, o.def, "Close"));
    for (int i = 0; i < 10 && !fix_count(S_DOOR_CLOSE, 0); i++) step(w);
    CHECK("close ran", fix_count(S_DOOR_CLOSE, 0) == 1);
    CHECK("closing restores the static door at once", world_loc_find(w, l.tile, l.def, l.shape_angle).src == l.src);
    ASSERT_INT_EQ("and frees every overlay", (int)overlay_total(w), 0);
    world_destroy(w);
}

static void test_ground_items(void) {
    printf("ground items: wiki Drop visibility and despawn, stack merge, take\n");
    World* w = fresh(7, 2);
    uint32_t x, y;
    find_tile(w, LUM_X, LUM_Y, 0, 4, NULL, NULL, &x, &y);
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x, y, 0);
    uint32_t tile = osrs_world_pack_tile(x, y, 0);
    uint16_t untradeable = WORLD_NONE16;
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT && untradeable == WORLD_NONE16; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !osrs_obj_has(id, OSRS_OBJ_TRADEABLE) && !osrs_obj_has(id, OSRS_OBJ_STACKABLE)) untradeable = (uint16_t)id;
    CHECK("logs tradeable", osrs_obj_has(FIX_LOGS, OSRS_OBJ_TRADEABLE));
    w_inv_add(w, 0, FIX_LOGS, 1);
    w_inv_add(w, 0, untradeable, 1);
    uint32_t t0 = w->tick + 1;
    IN[0] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = 0};
    step(w);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = 1};
    step(w);
    CHECK("dropper sees its drop", world_obj_find(w, tile, FIX_LOGS, 0) != WORLD_NONE16);
    CHECK("other agent does not", world_obj_find(w, tile, FIX_LOGS, 1) == WORLD_NONE16);
    IN[1] = (WorldInput){.tile = tile, .type = FIX_LOGS, .click = WORLD_CLICK_OBJ, .op = 3};
    step(w);
    CHECK("click on an invisible obj is ignored", w->agents[1].ix.kind == WORLD_TARGET_NONE);
    while (w->tick < t0 + 99) step(w);
    CHECK("private until tick +100", world_obj_find(w, tile, FIX_LOGS, 1) == WORLD_NONE16);
    step(w);
    CHECK("public from tick +100", world_obj_find(w, tile, FIX_LOGS, 1) != WORLD_NONE16);
    CHECK("untradeable stays private", world_obj_find(w, tile, untradeable, 1) == WORLD_NONE16);
    while (w->tick < t0 + 299) step(w);
    CHECK("present until tick +300", world_obj_find(w, tile, FIX_LOGS, 0) != WORLD_NONE16);
    step(w);
    CHECK("despawned at tick +300", world_obj_find(w, tile, FIX_LOGS, 0) == WORLD_NONE16);
    CHECK("untradeable never became public", world_obj_find(w, tile, untradeable, 1) == WORLD_NONE16);
    step(w);
    CHECK("untradeable despawned a tick after", world_obj_find(w, tile, untradeable, 0) == WORLD_NONE16);

    w_inv_add(w, 0, 995, 100);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = 0};
    step(w);
    w_inv_add(w, 0, 995, 50);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = 0};
    step(w);
    uint16_t c = world_obj_find(w, tile, 995, 0);
    CHECK("stackables merge into one ground stack", c != WORLD_NONE16 && w->objs[c].count == 150);
    IN[0] = (WorldInput){.tile = tile, .type = 995, .click = WORLD_CLICK_OBJ, .op = 3};
    step(w);
    CHECK("take moves the stack into the inventory", w_inv_count(w, 0, 995) == 150 && world_obj_find(w, tile, 995, 0) == WORLD_NONE16);
    world_destroy(w);
}

static int wild_open(const World* w, uint32_t x, uint32_t y, const void* ctx) {
    (void)ctx;
    return (osrs_world_area(w->s, x, y, 0) & OSRS_WORLD_AREA_WILDERNESS) != 0;
}

static void test_wilderness_drop(void) {
    printf("Wilderness drops: tradeables public at once, untradeables stay private (wiki Drop)\n");
    World* w = fresh(14, 2);
    uint32_t x, y;
    CHECK("found a Wilderness tile", find_tile(w, 3093, 3600, 0, 6, wild_open, NULL, &x, &y));
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x, y, 0);
    uint32_t tile = osrs_world_pack_tile(x, y, 0);
    uint16_t untradeable = WORLD_NONE16;
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT && untradeable == WORLD_NONE16; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !osrs_obj_has(id, OSRS_OBJ_TRADEABLE) && !osrs_obj_has(id, OSRS_OBJ_STACKABLE)) untradeable = (uint16_t)id;
    w_inv_add(w, 0, FIX_LOGS, 1);
    w_inv_add(w, 0, untradeable, 1);
    uint32_t t0 = w->tick + 1;
    IN[0] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = 0};
    step(w);
    CHECK("tradeable visible to the other agent on the drop tick", world_obj_find(w, tile, FIX_LOGS, 1) != WORLD_NONE16);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_DROP, .inv_slot = 1};
    step(w);
    CHECK("dropper sees its untradeable", world_obj_find(w, tile, untradeable, 0) != WORLD_NONE16);
    while (w->tick < t0 + 299) {
        step(w);
        if (world_obj_find(w, tile, untradeable, 1) != WORLD_NONE16) break;
    }
    CHECK("untradeable never public", world_obj_find(w, tile, untradeable, 1) == WORLD_NONE16 && w->tick == t0 + 299);
    step(w);
    CHECK("tradeable despawned at tick +300", world_obj_find(w, tile, FIX_LOGS, 0) == WORLD_NONE16);
    world_destroy(w);
}

static void test_pid_contention(void) {
    printf("two agents op one deplete loc in one tick: the earlier PID wins, the other's target is gone\n");
    World* w = fresh(8, 2);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    fix_op[(size_t)l.def * 5] = S_DEPLETE;
    uint32_t lx = osrs_world_tile_x(l.tile), ly = osrs_world_tile_y(l.tile);
    world_agent_place(w, 0, lx - 1, ly, 0);
    world_agent_place(w, 1, lx + 1, ly, 0);
    steps(w, 3);
    while (w->tick + 1 >= w->next_pid_shuffle) step(w);
    uint32_t first = 0;
    for (uint32_t k = 0; k < w->agent_count; k++)
        if (w->pid_order[k] < 2) {
            first = w->pid_order[k];
            break;
        }
    IN[0] = click_loc(l, 1);
    IN[1] = click_loc(l, 1);
    step(w);
    CHECK("exactly one op ran", fix_count(S_DEPLETE, 0) + fix_count(S_DEPLETE, 1) == 1);
    CHECK("the earlier PID ran it", fix_count(S_DEPLETE, first) == 1);
    CHECK("the later agent's interaction is gone", w->agents[1 - first].ix.kind == WORLD_TARGET_NONE);
    world_destroy(w);
}

static void test_action_clock(void) {
    printf("chop on the shared action clock: rolls every 4 ticks from the first op + 3\n");
    World* w = fresh(9, 1);
    WorldLoc l = find_loc(w, LUM_X, LUM_Y, 30, scenery_1x1, 0);
    fix_op[(size_t)l.def * 5] = S_CHOP;
    world_agent_place(w, 0, osrs_world_tile_x(l.tile) - 1, osrs_world_tile_y(l.tile), 0);
    steps(w, 2);
    uint32_t t0 = w->tick + 1;
    IN[0] = click_loc(l, 1);
    steps(w, 22);
    uint32_t rolls[8];
    int n = 0;
    for (int i = 0; i < fix_log_n && n < 8; i++)
        if (fix_log[i].script == 0xFFFF) rolls[n++] = fix_log[i].tick;
    ASSERT_INT_EQ("five rolls in 22 ticks", n, 5);
    for (int i = 0; i < n; i++) ASSERT_INT_EQ("roll tick", (int)rolls[i], (int)(t0 + 3 + 4 * (uint32_t)i));
    ASSERT_INT_EQ("chop re-ops every tick", fix_count(S_CHOP, 0), 22);
    CHECK("logs and xp move together", w_inv_count(w, 0, FIX_LOGS) * 250 == w->agents[0].p.xp_tenths[OSRS_SKILL_WOODCUTTING]);
    world_destroy(w);
}

static void test_run(void) {
    printf("run moves two tiles per tick, walk one\n");
    World* w = fresh(10, 1);
    uint32_t x = 0, y = 0;
    for (uint32_t cx = LUM_X - 10; cx < LUM_X + 10 && !x; cx++)
        for (uint32_t cy = LUM_Y - 10; cy < LUM_Y + 10 && !x; cy++) {
            int ok = 1;
            for (uint32_t k = 0; k < 6; k++) ok &= (world_step_mask(w, cx + k, cy, 0) & world_step_bit(1, 0)) != 0;
            if (ok) x = cx, y = cy;
        }
    CHECK("found 6 open tiles in a row", x != 0);
    world_agent_place(w, 0, x, y, 0);
    IN[0] = click_walk(x + 6, y, 0);
    step(w);
    ASSERT_INT_EQ("walk 1", w->agents[0].p.x - (int)x, 1);
    IN[0] = (WorldInput){.if_op = WORLD_IF_RUN_ON};
    step(w);
    ASSERT_INT_EQ("run 2", w->agents[0].p.x - (int)x, 3);
    world_destroy(w);
}

static int free_ring(const World* w, uint32_t x, uint32_t y, const void* ctx) {
    (void)ctx;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
            if (world_occupied(w, x + (uint32_t)dx, y + (uint32_t)dy, 0)) return 0;
    return 1;
}

static void test_npcs(void) {
    printf("NPCs: wander 1/8 per tick incl. mid-walk within range, dormancy wake rule, respawn, stuck reset\n");
    World* w = fresh(11, 1);
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    uint32_t active = 0, rolls = 0, ticks = 0, out_of_range = 0;
    double expected = 0;
    WorldNpc before[4096];
    uint32_t idx[4096];
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (world_npc_active(w, i) && active < 4096) idx[active++] = i;
    printf("  %u NPCs awake around the agent\n", active);
    CHECK("NPCs around Lumbridge are awake", active > 5);
    for (int t = 0; t < 2000; t++) {
        for (uint32_t k = 0; k < active; k++) before[k] = w->npcs[idx[k]];
        step(w);
        for (uint32_t k = 0; k < active; k++) {
            const WorldNpc* n = &w->npcs[idx[k]];
            const OsrsWorldNpcSpawn* s = &S->npc_spawns[idx[k]];
            if (!s->wander) continue;
            uint32_t span = 2u * s->wander + 1;
            ticks++;
            rolls += n->dest_x != before[k].dest_x || n->dest_y != before[k].dest_y;
            expected += (1.0 / 8.0) * (1.0 - 1.0 / ((double)span * span));
            out_of_range += cheb(n->x, n->y, (int)osrs_world_tile_x(s->tile), (int)osrs_world_tile_y(s->tile)) > s->wander;
        }
    }
    printf("  wander retargets %u over %u NPC-ticks, expected %.0f\n", rolls, ticks, expected);
    CHECK("wander retarget rate matches 1/8 per tick", rolls > expected * 0.9 && rolls < expected * 1.1);
    ASSERT_INT_EQ("NPCs stay in wander range", (int)out_of_range, 0);

    uint32_t probe = idx[0];
    for (uint32_t k = 0; k < active; k++)
        if (S->npc_spawns[idx[k]].wander && w->npcs[idx[k]].size == 1 && (w->npcs[idx[k]].x != osrs_world_tile_x(S->npc_spawns[idx[k]].tile) ||
                                             w->npcs[idx[k]].y != osrs_world_tile_y(S->npc_spawns[idx[k]].tile))) {
            probe = idx[k];
            break;
        }
    WorldNpc parked = w->npcs[probe];
    world_agent_place(w, 0, VAR_X, VAR_Y + 400, 0);
    CHECK("away from the agent the NPC sleeps", !world_npc_active(w, probe));
    steps(w, 100);
    CHECK("dormant NPCs do not move", w->npcs[probe].x == parked.x && w->npcs[probe].y == parked.y);
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    CHECK("woken after 100 ticks: where it was", world_npc_active(w, probe) && w->npcs[probe].x == parked.x && w->npcs[probe].y == parked.y);
    for (int t = 0; t < 400 && w->npcs[probe].x == osrs_world_tile_x(S->npc_spawns[probe].tile) &&
                    w->npcs[probe].y == osrs_world_tile_y(S->npc_spawns[probe].tile); t++)
        step(w);
    CHECK("probe wandered off spawn", w->npcs[probe].x != osrs_world_tile_x(S->npc_spawns[probe].tile) ||
                                          w->npcs[probe].y != osrs_world_tile_y(S->npc_spawns[probe].tile));
    world_agent_place(w, 0, VAR_X, VAR_Y + 400, 0);
    steps(w, 500);
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    CHECK("woken after 500 ticks: at spawn", w->npcs[probe].x == osrs_world_tile_x(S->npc_spawns[probe].tile) &&
                                                 w->npcs[probe].y == osrs_world_tile_y(S->npc_spawns[probe].tile));

    uint32_t t0 = w->tick;
    world_npc_despawn(w, probe);
    world_agent_place(w, 0, VAR_X, VAR_Y + 400, 0);
    steps(w, S->npc_spawns[probe].respawn_ticks + 5);
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    CHECK("dead while dormant", w->npcs[probe].mode == WORLD_NPC_DEAD);
    step(w);
    CHECK("respawned on the first awake turn past its absolute respawn tick",
          w->npcs[probe].mode == WORLD_NPC_WANDER && w->tick > t0 + S->npc_spawns[probe].respawn_ticks);

    WorldNpc* n = &w->npcs[probe];
    uint32_t sx = osrs_world_tile_x(S->npc_spawns[probe].tile), sy = osrs_world_tile_y(S->npc_spawns[probe].tile);
    uint32_t px, py;
    CHECK("found a stuck tile", find_tile(w, sx, sy, 2, 4, free_ring, NULL, &px, &py));
    world_npc_move_to(w, n, px, py, 0);
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
            if (dx || dy) world_occupy(w, px + (uint32_t)dx, py + (uint32_t)dy, 0, 1, 1, 1);
    n->last_move = w->tick;
    uint32_t t1 = w->tick;
    while (w->tick < t1 + 499) step(w);
    CHECK("boxed in for 499 ticks: still there", n->x == px && n->y == py);
    step(w);
    CHECK("500 ticks without moving off spawn: home", n->x == sx && n->y == sy);
    world_npc_retreat(w, probe);
    step(w);
    CHECK("retreat ordered on the spawn tile ends at once", n->mode == WORLD_NPC_WANDER);
    world_destroy(w);
}

static void test_npc_roaming(void) {
    printf("NPCs: a static npc out of its spawn zone's watch reach ticks while an agent watches it\n");
    World* w = fresh(13, 1);
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    uint32_t i = WORLD_NONE32;
    for (uint32_t k = 0; k < S->npc_spawn_count && i == WORLD_NONE32; k++)
        if (world_npc_active(w, k) && S->npc_spawns[k].wander && w->npcs[k].size == 1 && w->npcs[k].mode == WORLD_NPC_WANDER) i = k;
    CHECK("a wandering npc awake around Lumbridge", i != WORLD_NONE32);
    WorldNpc* n = &w->npcs[i];
    uint32_t sx = osrs_world_tile_x(S->npc_spawns[i].tile), sy = osrs_world_tile_y(S->npc_spawns[i].tile);
    uint32_t spawn_zone = osrs_world_zone(S, sx, sy, 0);
    world_npc_move_to(w, n, sx + 40, sy, 0);
    n->dest_x = n->x, n->dest_y = n->y;
    world_agent_place(w, 0, sx + 41, sy, 0);
    step(w);
    CHECK("its spawn zone is out of the agent's watch", !world_zone_watched(w, spawn_zone));
    CHECK("five zones out, the agent beside it: listed and awake", world_npc_roams(w, i) && world_npc_active(w, i));
    world_agent_place(w, 0, VAR_X, VAR_Y + 400, 0);
    step(w);
    CHECK("neither zone watched: asleep and still listed", world_npc_roams(w, i) && !world_npc_active(w, i));
    world_agent_place(w, 0, sx + 41, sy, 0);
    step(w);
    CHECK("watched again where it stands: awake", world_npc_active(w, i));
    world_agent_place(w, 0, LUM_X, LUM_Y, 0);
    world_npc_move_to(w, n, sx + 1, sy, 0);
    n->dest_x = n->x, n->dest_y = n->y;
    step(w);
    CHECK("back in reach with its spawn zone watched: off the list, awake", !world_npc_roams(w, i) && world_npc_active(w, i) && w->roam_n == 0);
    world_destroy(w);
}

static void test_pid_shuffle(void) {
    printf("PID shuffle every 100..150 ticks\n");
    World* w = fresh(12, 8);
    uint32_t last = 0, shuffles = 0, bad = 0;
    for (int t = 0; t < 3000; t++) {
        uint32_t next = w->next_pid_shuffle;
        step(w);
        if (w->next_pid_shuffle != next) {
            if (shuffles && (w->tick - last < 100 || w->tick - last > 150)) bad++;
            last = w->tick;
            shuffles++;
        }
    }
    CHECK("shuffled", shuffles >= 20);
    ASSERT_INT_EQ("intervals in 100..150", (int)bad, 0);
    world_destroy(w);
}

/* ---- determinism ---- */

static void run_policy(World* w, WorldScratch* sc, int ticks) {
    WorldInput in[WORLD_MAX_AGENTS];
    for (int t = 0; t < ticks; t++) {
        for (uint32_t i = 0; i < w->agent_count; i++) fix_policy(w, i, 0, &in[i]);
        world_step(w, sc, in);
    }
}

static World* policy_world(uint64_t seed) {
    World* w = world_create(S, seed, 32);
    fix_spawn(w, 0, 16, LUM_X, LUM_Y, 0);
    fix_spawn(w, 16, 16, VAR_X, VAR_Y, 0);
    return w;
}

typedef struct {
    World** worlds;
    int first, count, stride, ticks;
} ThreadJob;

static void* thread_main(void* arg) {
    ThreadJob* j = (ThreadJob*)arg;
    WorldScratch* sc = world_scratch_create();
    for (int t = 0; t < j->ticks; t++)
        for (int i = j->first; i < j->count; i += j->stride) {
            World* w = j->worlds[i];
            WorldInput in[WORLD_MAX_AGENTS];
            for (uint32_t a = 0; a < w->agent_count; a++) fix_policy(w, a, 0, &in[a]);
            world_step(w, sc, in);
        }
    world_scratch_destroy(sc);
    return NULL;
}

static void run_threads(World** worlds, int n, int threads, int ticks) {
    pthread_t tid[16];
    ThreadJob jobs[16];
    for (int k = 0; k < threads; k++) {
        jobs[k] = (ThreadJob){worlds, k, n, threads, ticks};
        pthread_create(&tid[k], NULL, thread_main, &jobs[k]);
    }
    for (int k = 0; k < threads; k++) pthread_join(tid[k], NULL);
}

static void test_determinism(void) {
    printf("determinism: same seed same hash, any thread count\n");
    fix_bind_bench(S);
    fix_log_on = 0;
    uint64_t solves = SC->solves;
    World* a = policy_world(77);
    World* b = policy_world(77);
    World* c = policy_world(78);
    run_policy(a, SC, 1500);
    WorldScratch* other = world_scratch_create();
    run_policy(b, other, 1500);
    run_policy(c, SC, 1500);
    world_scratch_destroy(other);
    CHECK("same seed, same hash", world_hash(a) == world_hash(b));
    CHECK("different seed, different hash", world_hash(a) != world_hash(c));
    printf("  %llu route solves in 3000 world-ticks\n", (unsigned long long)(SC->solves - solves));
    CHECK("agents did something", SC->solves - solves > 1000);
    world_destroy(a), world_destroy(b), world_destroy(c);

    enum { N = 12 };
    World* one[N];
    World* many[N];
    for (int i = 0; i < N; i++) one[i] = policy_world(100 + (uint64_t)i), many[i] = policy_world(100 + (uint64_t)i);
    run_threads(one, N, 1, 400);
    run_threads(many, N, 5, 400);
    int same = 0;
    for (int i = 0; i < N; i++) same += world_hash(one[i]) == world_hash(many[i]);
    ASSERT_INT_EQ("1 thread vs 5 threads: every world hash equal", same, N);
    for (int i = 0; i < N; i++) world_destroy(one[i]), world_destroy(many[i]);
}

static int aborts(void (*fn)(void)) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        freopen("/dev/null", "w", stderr);
        fn();
        _exit(0);
    }
    int status;
    waitpid(pid, &status, 0);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void overflow_objs(void) {
    World* w = world_create(S, 1, 1);
    for (int i = 0; i <= WORLD_OBJ_CAP; i++) world_obj_add(w, FIX_LOGS, 1, osrs_world_pack_tile(LUM_X, LUM_Y, 0), 0, 100, 300);
}

static void overflow_queue(void) {
    World* w = world_create(S, 1, 1);
    for (int i = 0; i <= WORLD_QUEUE_CAP; i++) w_queue(w, 0, WORLD_QUEUE_NORMAL, S_Q_NORMAL, 5, 0);
}

static void overflow_overlays(void) {
    World* w = world_create(S, 1, 1);
    for (uint32_t i = 0; i <= WORLD_OVERLAY_CAP; i++) world_overlay_get(w, osrs_world_zone(S, LUM_X - 68 + i % 17 * 8, LUM_Y - 68 + i / 17 * 8, 0));
}

static void overflow_zone_locs(void) {
    World* w = world_create(S, 1, 1);
    WorldLoc one[1];
    world_zone_locs(w, osrs_world_zone(S, LUM_X, LUM_Y, 0), one, 1);
}

static void test_crowded_event_wheel(void) {
    World* w = world_create(S, 1, WORLD_MEGA_MAX_AGENTS);
    uint32_t tile = osrs_world_pack_tile(LUM_X, LUM_Y, 0);
    uint16_t first = world_obj_add(w, FIX_LOGS, 1, tile, 0, 100, 300);
    /* Pickups release the object, not its pending timer. Cross 16 bits with only a few live objects. */
    for (uint32_t tick = 0; tick < 256; tick++) {
        w->tick = tick;
        for (int j = 0; j < 256; j++) {
            uint16_t i = world_obj_add(w, FIX_LOGS, 1, tile, 0, 100, 300);
            world_obj_remove(w, i);
        }
    }
    uint16_t later = world_obj_add(w, FIX_LOGS, 1, tile, 0, 0, 300 + WORLD_WHEEL_SLOTS - w->tick);
    uint16_t last = world_obj_add(w, FIX_LOGS, 1, tile, 0, 0, 300 - w->tick);
    w->tick = 300;
    world_events_fire(w);
    CHECK("simultaneous despawns across the old index limit fire in insertion order",
          w->obj_free == last && w->objs[last].next == first && w->objs[first].obj == OSRS_OBJ_NONE);
    uint16_t reused = world_obj_add(w, FIX_LOGS, 1, tile, 0, 0, 1);
    w->tick++;
    world_events_fire(w);
    CHECK("recycled high event index fires on the next tick", w->objs[reused].obj == OSRS_OBJ_NONE);
    for (w->tick++; w->tick < 300 + WORLD_WHEEL_SLOTS; w->tick++) world_events_fire(w);
    CHECK("an old generation and earlier wheel lap leave the replacement alone", w->objs[later].obj == FIX_LOGS);
    world_events_fire(w);
    CHECK("later lap expires its own item", w->objs[later].obj == OSRS_OBJ_NONE);
    world_destroy(w);
}

static void test_overflow(void) {
    printf("capacity overflow aborts\n");
    CHECK("ground obj pool overflow aborts", aborts(overflow_objs));
    CHECK("agent queue overflow aborts", aborts(overflow_queue));
    CHECK("collision overlay overflow aborts", aborts(overflow_overlays));
    CHECK("zone loc read past cap aborts", aborts(overflow_zone_locs));
    fix_bind_bench(S);
    uint16_t wall = WORLD_NONE16;
    for (uint32_t d = 0; d < S->loc_def_count && wall == WORLD_NONE16; d++)
        if (fix_pair[d] != WORLD_NONE16) wall = fix_pair[d];
    World* w = world_create(S, 1, 1);
    w->reach = R;
    int walls = 0;
    for (int dx = -40; dx <= 40 && walls < 8; dx++)
        for (int dy = -40; dy <= 40 && walls < 8; dy++) {
            uint32_t x = LUM_X + (uint32_t)dx, y = LUM_Y + (uint32_t)dy;
            uint32_t c0 = osrs_world_reach_comp(&R->stripped, S, x, y, 0), c1 = osrs_world_reach_comp(&R->stripped, S, x, y + 1, 0);
            if (!(world_static_flag_line(S, osrs_world_zone(S, x, y, 0))[osrs_world_zone_tile(x, y)] & OSRS_WORLD_WALL_NORTH) || !c0 || !c1 || c0 == c1) continue;
            uint32_t src = world_loc_add(w, wall, osrs_world_pack_tile(x, y, 0), 0 << 2 | 1, 0);
            world_loc_revert(w, (uint16_t)(src & ~WORLD_LOC_DELTA_BIT));
            walls++;
            CHECK("reverting a wall added over a baked wall keeps the baked wall", world_flags(w, x, y, 0) & OSRS_WORLD_WALL_NORTH);
        }
    CHECK("walls between stripped components tried", walls > 0);
    ASSERT_INT_EQ("and no overlay left", (int)overlay_total(w), 0);
    world_destroy(w);
}

/* rsmod LineValidator: a loc or wall that blocks walking but not projectiles (a counter, a fence: blockrange=no) breaks the line of
   walk and keeps the line of sight, its projectile-blocking form breaks both. */
static void test_line_of_walk(void) {
    printf("line of walk\n");
    World* w = world_create(S, 1, 1);
    uint32_t x0 = LUM_X - 40, y = LUM_Y;
    for (int clear = 0; !clear; x0++) {
        clear = 1;
        for (uint32_t x = x0; x <= x0 + 4 && clear; x++) clear = !world_flags(w, x, y, 0);
    }
    x0--;
    uint32_t m = x0 + 2;
    int sight, walk;
#define LINES() (sight = world_line_of_sight(w, 0, (int)x0, (int)y, (int)x0 + 4, (int)y, 1, 1), \
                 walk = world_line_ray(w, 0, (int)x0, (int)y, (int)x0 + 4, (int)y, 1, 1, WORLD_RAY_WALK))
    LINES();
    CHECK("open ground: sight and walk", sight && walk);
    static const uint32_t blockers[4] = {OSRS_WORLD_LOC, OSRS_WORLD_WALL_WEST, OSRS_WORLD_LOC | OSRS_WORLD_LOC_PROJ_BLOCKER,
                                         OSRS_WORLD_WALL_WEST | OSRS_WORLD_WALL_WEST << OSRS_WORLD_WALL_PROJ_SHIFT};
    for (int b = 0; b < 4; b++) {
        world_overlay_get(w, osrs_world_zone(S, m, y, 0))->flags[osrs_world_zone_tile(m, y)] = blockers[b];
        LINES();
        CHECK(b < 2 ? "a walk-only blocker: sight, no walk" : "a projectile blocker: neither", b < 2 ? sight && !walk : !sight && !walk);
    }
#undef LINES
    world_destroy(w);
}

static void test_collision_round_trip(void) {
    printf("delete then restore every loc around Lumbridge and Varrock: collision back to static, no overlay left\n");
    World* w = world_create(S, 1, 1);
    uint32_t changed = 0, centers[2][2] = {{LUM_X, LUM_Y}, {VAR_X, VAR_Y}};
    for (int c = 0; c < 2; c++)
        for (int zx = -6; zx <= 6; zx++)
            for (int zy = -6; zy <= 6; zy++) {
                uint32_t zone = osrs_world_zone(S, centers[c][0] + (uint32_t)(zx * 8), centers[c][1] + (uint32_t)(zy * 8), 0);
                WorldLoc locs[256];
                int n = world_zone_locs(w, zone, locs, 256);
                for (int i = 0; i < n; i++) {
                    if (locs[i].src & WORLD_LOC_DELTA_BIT) continue;
                    world_loc_change(w, locs[i].src, WORLD_NONE16, locs[i].tile, locs[i].shape_angle, 0);
                    WorldLoc gone = world_loc_find(w, locs[i].tile, locs[i].def, locs[i].shape_angle);
                    CHECK("deleted loc is not findable", gone.src == WORLD_NONE32);
                    WorldLoc d = {.src = WORLD_NONE32};
                    const WorldZone* z = world_zone_find(w, zone);
                    for (uint16_t k = z->loc_head; k != WORLD_NONE16; k = w->loc_deltas[k].next)
                        if (w->loc_deltas[k].hidden == locs[i].src) d.src = WORLD_LOC_DELTA_BIT | k;
                    world_loc_change(w, d.src, locs[i].def, locs[i].tile, locs[i].shape_angle, 0);
                    changed++;
                }
            }
    printf("  %u locs round-tripped\n", changed);
    CHECK("many locs", changed > 200);
    ASSERT_INT_EQ("no overlay left", (int)overlay_total(w), 0);
    int extra = 0;
    for (uint32_t r = 0; r < S->slot_count * 4; r++) extra += w->region_extra[r];
    ASSERT_INT_EQ("no region steps past the baked map", extra, 0);
    ASSERT_INT_EQ("no zone entry left", (int)w->zone_count, 0);
    world_destroy(w);
}

static void test_stripped_superset(void) {
    printf("door open/close and loc add/revert round trips leave the collision map as baked\n");
    World* w = world_create(S, 1, 1);
    w->reach = R;
    fix_bind_bench(S);
    uint16_t block = WORLD_NONE16;
    for (uint32_t i = 0; i < S->loc_count && block == WORLD_NONE16; i++)
        if (osrs_world_loc_shape(&S->locs[i]) == 10 && S->loc_defs[S->locs[i].def].blockwalk && S->loc_defs[S->locs[i].def].size_x == 1 &&
            S->loc_defs[S->locs[i].def].size_y == 1)
            block = S->locs[i].def;
    int doors = 0, adds = 0, extra_seen = 0;
    uint32_t centers[2][2] = {{LUM_X, LUM_Y}, {VAR_X, VAR_Y}}, door_overlays = 0;
    for (int phase = 0; phase < 2; phase++)
    for (int c = 0; c < 2; c++)
        for (int zx = -6; zx <= 6; zx++)
            for (int zy = -6; zy <= 6; zy++) {
                uint32_t zone = osrs_world_zone(S, centers[c][0] + (uint32_t)(zx * 8), centers[c][1] + (uint32_t)(zy * 8), 0);
                WorldLoc locs[256];
                int n = world_zone_locs(w, zone, locs, 256);
                for (int i = 0; i < n && phase == 0; i++) {
                    if ((locs[i].src & WORLD_LOC_DELTA_BIT) || fix_pair[locs[i].def] == WORLD_NONE16) continue;
                    WorldLoc l = locs[i];
                    uint32_t open_tile = world_door_tile(l.tile, l.shape_angle, WORLD_DOOR_OPEN);
                    uint8_t open_sa = world_door_shape_angle(l.shape_angle, WORLD_DOOR_OPEN);
                    world_loc_change(w, l.src, fix_pair[l.def], open_tile, open_sa, 0);
                    for (uint32_t r = 0; r < S->slot_count * 4; r++) extra_seen += w->region_extra[r] != 0;
                    WorldLoc o = world_loc_find(w, open_tile, fix_pair[l.def], open_sa);
                    world_loc_change(w, o.src, l.def, l.tile, l.shape_angle, 0);
                    doors++;
                }
                if (phase == 0 && c == 1 && zx == 6 && zy == 6) door_overlays = overlay_total(w);
                for (uint32_t t = 0; t < 64 && block != WORLD_NONE16 && phase == 1; t += 7) {
                    uint32_t tile = world_zone_tile_packed(S, zone, t);
                    uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile);
                    if (!fix_open(w, x, y, 0) || world_flags(w, x, y, 0)) continue;
                    uint32_t src = world_loc_add(w, block, tile, 10 << 2, 0);
                    world_loc_revert(w, (uint16_t)(src & ~WORLD_LOC_DELTA_BIT));
                    adds++;
                }
            }
    printf("  %d doors opened and closed (%d region-ticks with extra steps), %d blocking locs added and reverted, %u overlays left by doors\n",
           doors, extra_seen, adds, door_overlays);
    CHECK("doors round-tripped", doors > 20);
    CHECK("opened doors stepped past the baked map", extra_seen > 0);
    CHECK("adds round-tripped", adds > 100);
    ASSERT_INT_EQ("doors leave no overlay", (int)door_overlays, 0);
    ASSERT_INT_EQ("adds leave no overlay", (int)overlay_total(w), 0);
    world_destroy(w);
}

/* Reference route: the whole rsmod window gathered tile by tile (steps, flags, floor blocks), solved with no components and
   a fresh grid revision, so no cached field or skipped flood can answer. */
static EncounterRouteResult ref_route(const World* w, WorldScratch* ref, uint32_t sx, uint32_t sy, EncounterRouteInput in) {
    const int size = OSRS_ROUTE_WINDOW_MAX;
    uint32_t ox = sx - (uint32_t)size / 2, oy = sy - (uint32_t)size / 2;
    for (int lx = 0; lx < size; lx++)
        for (int ly = 0; ly < size; ly++) {
            int i = lx * size + ly;
            uint32_t f = world_flags(w, ox + (uint32_t)lx, oy + (uint32_t)ly, 0);
            uint8_t m = world_step_mask(w, ox + (uint32_t)lx, oy + (uint32_t)ly, 0);
            if (lx == 0) m &= (uint8_t)~0x29u;
            if (lx == size - 1) m &= (uint8_t)~0x94u;
            if (ly == 0) m &= (uint8_t)~0x07u;
            if (ly == size - 1) m &= (uint8_t)~0xE0u;
            ref->step1[0][i] = m, ref->flags[i] = f, ref->blocked[i] = (f & OSRS_WORLD_FLOOR_BLOCKED) != 0;
        }
    ref->grid = (OsrsStepGrid){.origin_x = (int)ox, .origin_y = (int)oy, .width = size, .height = size, .tile_count = size * size,
                               .max_footprint_size = 1, .revision = ++ref->window_keys[0], .flags = ref->flags,
                               .footprint_blocked = {ref->blocked}, .step_masks = {ref->step1[0]}};
    osrs_step_grid_require_clipped(&ref->grid);
    in.grid = &ref->grid, in.source_x = (int)sx, in.source_y = (int)sy, in.actor_size = 1;
    in.cost_policy = ENCOUNTER_ROUTE_COST_OSRS, in.result_detail = ENCOUNTER_ROUTE_RESULT_FULL, in.movement_mode = ENCOUNTER_ROUTE_MOVEMENT_WALK;
    return osrs_route_solve(&in, ref->route);
}

static int same_route(const EncounterRouteResult* a, const EncounterRouteResult* b) {
    int same = a->outcome == b->outcome && a->distance == b->distance && a->waypoint_count == b->waypoint_count &&
               a->destination_x == b->destination_x && a->destination_y == b->destination_y && a->first_dx == b->first_dx &&
               a->first_dy == b->first_dy;
    for (int i = 0; same && i < a->waypoint_count; i++) same = a->waypoint_x[i] == b->waypoint_x[i] && a->waypoint_y[i] == b->waypoint_y[i];
    return same;
}

static void test_route_exact(void) {
    printf("world routes (cached source fields, component shortcut, patched flags) equal fresh full-window routes\n");
    World* w = world_create(S, 1, 1);
    WorldScratch* ref = world_scratch_create();
    uint32_t centers[2][2] = {{LUM_X, LUM_Y}, {VAR_X, VAR_Y}};
    uint32_t src[40][2];
    int n_src = 0;
    for (int k = 0; n_src < 40; k++) {
        uint32_t sx = centers[k & 1][0] - 20 + world_rng_below(world_rng(5, (uint32_t)k, 0, 1), 41);
        uint32_t sy = centers[k & 1][1] - 20 + world_rng_below(world_rng(5, (uint32_t)k, 1, 1), 41);
        if (fix_open(w, sx, sy, 0)) src[n_src][0] = sx, src[n_src][1] = sy, n_src++;
    }
    int compared = 0, mismatched = 0, outcomes[4] = {0}, kinds[3] = {0}, edits = 0;
    for (int pass = 0; pass < 2; pass++) {
        w->reach = pass ? NULL : R;
        for (int k = 0; k < 2400; k++) {
            if (k == 1200) {
                for (int zx = -2; zx <= 2; zx++)
                    for (int zy = -2; zy <= 2; zy++) {
                        WorldLoc locs[256];
                        int n = world_zone_locs(w, osrs_world_zone(S, LUM_X + (uint32_t)(zx * 8), LUM_Y + (uint32_t)(zy * 8), 0), locs, 256);
                        for (int i = 0; i < n; i += 3)
                            if (!(locs[i].src & WORLD_LOC_DELTA_BIT)) world_loc_change(w, locs[i].src, WORLD_NONE16, locs[i].tile, locs[i].shape_angle, 0), edits++;
                    }
            }
            uint32_t sx = src[k % n_src][0], sy = src[k % n_src][1];
            WorldAgent probe;
            memset(&probe, 0, sizeof(probe));
            probe.p.x = (int)sx, probe.p.y = (int)sy;
            uint64_t r = world_rng(7, (uint32_t)k, (uint32_t)pass, 2);
            uint32_t tx = sx - 25 + world_rng_below(world_rng(7, (uint32_t)k, 3, 2), 51), ty = sy - 25 + world_rng_below(world_rng(7, (uint32_t)k, 4, 2), 51);
            EncounterRouteInput in = {.target_x = (int)tx, .target_y = (int)ty, .target_size = 1, .target_kind = ENCOUNTER_ROUTE_TARGET_TILE};
            int kind = (int)world_rng_below(r, 3);
            if (kind == 1) {
                WorldLoc locs[1024];
                int n = 0;
                for (int zx = -2; zx <= 2; zx++)
                    for (int zy = -2; zy <= 2; zy++)
                        n += world_zone_locs(w, osrs_world_zone(S, sx + (uint32_t)(zx * 8), sy + (uint32_t)(zy * 8), 0), locs + n, 1024 - n);
                if (!n) continue;
                WorldLoc l = locs[world_rng_below(world_mix64(r), (uint32_t)n)];
                const OsrsWorldLocDef* d = &S->loc_defs[l.def];
                in.target_x = (int)osrs_world_tile_x(l.tile), in.target_y = (int)osrs_world_tile_y(l.tile);
                in.target_kind = ENCOUNTER_ROUTE_TARGET_LOC_REACH;
                in.loc = (OsrsLocReach){(int8_t)(l.shape_angle >> 2), (uint8_t)(l.shape_angle & 3), d->size_x, d->size_y, d->block_access};
            } else if (kind == 2) {
                in.target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY;
                in.target_size = 1 + (int)world_rng_below(world_mix64(r + 1), 3);
            }
            EncounterRouteResult a = world_route(w, SC, &probe, in);
            EncounterRouteResult b = ref_route(w, ref, sx, sy, in);
            compared++, kinds[kind]++;
            outcomes[a.outcome]++;
            if (!same_route(&a, &b)) {
                if (mismatched < 5)
                    printf("  mismatch: pass %d kind %d src (%u,%u) target (%d,%d) outcome %d/%d distance %d/%d dest (%d,%d)/(%d,%d)\n", pass, kind,
                           sx, sy, in.target_x, in.target_y, a.outcome, b.outcome, a.distance, b.distance, a.destination_x, a.destination_y,
                           b.destination_x, b.destination_y);
                mismatched++;
            }
        }
    }
    printf("  %d routes (tile %d, loc %d, entity %d): reached %d, fallback %d, unreachable %d, invalid %d; %d locs deleted mid-run; "
           "%llu window gathers, %llu field builds\n",
           compared, kinds[0], kinds[1], kinds[2], outcomes[ROUTE_REACHED_TARGET], outcomes[ROUTE_REACHED_FALLBACK], outcomes[ROUTE_UNREACHABLE],
           outcomes[ROUTE_INVALID_INPUT], edits, (unsigned long long)(SC->gather_cols / 128), (unsigned long long)SC->route->field_builds);
    CHECK("compared every kind", kinds[0] > 1000 && kinds[1] > 1000 && kinds[2] > 1000);
    CHECK("reached and fallback both common", outcomes[ROUTE_REACHED_TARGET] > 500 && outcomes[ROUTE_REACHED_FALLBACK] > 300);
    CHECK("locs deleted", edits > 20);
    ASSERT_INT_EQ("every route identical", mismatched, 0);
    world_scratch_destroy(ref);
    world_destroy(w);
}

static void test_reach_superset(void) {
    printf("static components: every tile a route reaches lies in the source's component, baked and stripped\n");
    World* w = world_create(S, 2, 1);
    int checked = 0, outside = 0;
    for (int k = 0; k < 400; k++) {
        uint32_t sx = (k & 1 ? LUM_X : VAR_X) - 30 + world_rng_below(world_rng(9, (uint32_t)k, 0, 1), 61);
        uint32_t sy = (k & 1 ? LUM_Y : VAR_Y) - 30 + world_rng_below(world_rng(9, (uint32_t)k, 1, 1), 61);
        uint32_t tx = sx - 30 + world_rng_below(world_rng(9, (uint32_t)k, 2, 1), 61), ty = sy - 30 + world_rng_below(world_rng(9, (uint32_t)k, 3, 1), 61);
        if (!fix_open(w, sx, sy, 0)) continue;
        WorldAgent probe;
        memset(&probe, 0, sizeof(probe));
        probe.p.x = (int)sx, probe.p.y = (int)sy;
        EncounterRouteResult r = world_route(w, SC, &probe, (EncounterRouteInput){.target_x = (int)tx, .target_y = (int)ty, .target_size = 1,
                                                                             .target_kind = ENCOUNTER_ROUTE_TARGET_TILE});
        if (r.outcome != ROUTE_REACHED_TARGET && r.outcome != ROUTE_REACHED_FALLBACK) continue;
        checked++;
        outside += !osrs_world_reach_maybe(&R->baked, S, sx, sy, (uint32_t)r.destination_x, (uint32_t)r.destination_y, 0);
        outside += !osrs_world_reach_maybe(&R->stripped, S, sx, sy, (uint32_t)r.destination_x, (uint32_t)r.destination_y, 0);
    }
    printf("  %d routes checked\n", checked);
    CHECK("checked enough", checked > 200);
    ASSERT_INT_EQ("no route leaves the source's component", outside, 0);
    world_destroy(w);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    static OsrsWorldStatic s;
    s = osrs_world_open(osrs_world_bin_path());
    S = &s;
    SC = world_scratch_create();
    OsrsWorldReach* reach = osrs_world_reach_create(S);
    R = reach;
    printf("reach: baked %u components %u mixed zones, stripped %u components %u mixed zones\n", reach->baked.comp_count,
           reach->baked.line_count, reach->stripped.comp_count, reach->stripped.line_count);
    printf("sizeof World %zu, WorldAgent %zu, WorldScratch %zu, world route scratch %zu\n", sizeof(World), sizeof(WorldAgent),
           sizeof(WorldScratch), SC->route->bytes);
    test_op_after_arrival();
    test_ap();
    test_cant_reach();
    test_aprange_cant_reach();
    test_interrupts_queues_timers();
    test_arrive_delay();
    test_door();
    test_ground_items();
    test_wilderness_drop();
    test_pid_contention();
    test_action_clock();
    test_run();
    test_npcs();
    test_npc_roaming();
    test_pid_shuffle();
    test_line_of_walk();
    test_collision_round_trip();
    test_stripped_superset();
    test_route_exact();
    test_reach_superset();
    test_crowded_event_wheel();
    test_overflow();
    test_determinism();
    world_scratch_destroy(SC);
    osrs_world_reach_free(reach);
    return osrs_test_summary();
}
