/* Test content for the world engine: a script table over loc ops, the scripts the engine tests and bench drive
   (door, search with arrive delay, rsmod-shaped chop on the shared action clock, ap probes, queue/timer probes, deplete),
   and a counter-based random agent policy (walk within 15 tiles, op a loc within 15 tiles, drop when full). */
#ifndef OSRS_WORLD_ENGINE_FIXTURE_H
#define OSRS_WORLD_ENGINE_FIXTURE_H

#include "ocean/osrs/world/world_engine.h"

enum {
    S_DOOR_OPEN = WORLD_SCRIPT_CONTENT_FIRST,
    S_DOOR_CLOSE,
    S_SEARCH,
    S_SEARCH_ARRIVED,
    S_SEARCH_DONE,
    S_CHOP,
    S_AP,
    S_LOG,
    S_DEPLETE,
    S_Q_NORMAL,
    S_Q_STRONG,
    S_Q_WEAK,
    S_Q_SOFT,
    S_TIMER,
    S_TIMER_SOFT,
    S_AP_KEEP,
};

#define FIX_LOGS 1511u
#define FIX_LOG_CAP 65536

typedef struct {
    uint32_t tick;
    uint16_t script;
    uint8_t agent, pad;
} FixLog;

static uint16_t* fix_op;
static uint16_t* fix_ap;
static uint16_t* fix_pair;
static int fix_log_on;
static int fix_log_n;
static FixLog fix_log[FIX_LOG_CAP];

static void fix_tables(const OsrsWorldStatic* s) {
    free(fix_op), free(fix_ap), free(fix_pair);
    fix_op = (uint16_t*)calloc((size_t)s->loc_def_count * 5, sizeof(uint16_t));
    fix_ap = (uint16_t*)calloc((size_t)s->loc_def_count * 5, sizeof(uint16_t));
    fix_pair = (uint16_t*)malloc((size_t)s->loc_def_count * sizeof(uint16_t));
    for (uint32_t i = 0; i < s->loc_def_count; i++) fix_pair[i] = WORLD_NONE16;
}

static int fix_def_op(const OsrsWorldStatic* s, uint16_t def, const char* name) {
    for (int k = 0; k < 5; k++)
        if (s->loc_defs[def].op[k] && !strcmp(osrs_world_op_name(s, s->loc_defs[def].op[k]), name)) return k + 1;
    return 0;
}

static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    (void)w;
    if (t->kind != WORLD_TARGET_LOC || !t->op || t->op >= WORLD_OP_USE) return WORLD_SCRIPT_NONE;
    return (trigger == WORLD_TRIGGER_OP ? fix_op : fix_ap)[(size_t)t->type * 5 + t->op - 1];
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    (void)arg;
    if (fix_log_on && fix_log_n < FIX_LOG_CAP) fix_log[fix_log_n++] = (FixLog){w->tick, script, (uint8_t)agent, 0};
    switch (script) {
        case S_DOOR_OPEN:
            w_loc_change(w, t, fix_pair[t->type], world_door_tile(t->tile, t->shape_angle, WORLD_DOOR_OPEN),
                         world_door_shape_angle(t->shape_angle, WORLD_DOOR_OPEN), 500);
            return;
        case S_DOOR_CLOSE: {
            WorldLoc cur = world_loc_find(w, t->tile, t->type, t->shape_angle);
            const WorldLocDelta* d = &w->loc_deltas[cur.src & ~WORLD_LOC_DELTA_BIT];
            uint16_t closed = (cur.src & WORLD_LOC_DELTA_BIT) && d->hidden != WORLD_NONE32 ? w->s->locs[d->hidden].def : fix_pair[t->type];
            w_loc_change(w, t, closed, world_door_tile(t->tile, t->shape_angle, WORLD_DOOR_CLOSE),
                         world_door_shape_angle(t->shape_angle, WORLD_DOOR_CLOSE), 500);
            return;
        }
        case S_SEARCH:
            if (w_arrive_delay(w, agent, S_SEARCH_ARRIVED, t, 0)) return;
            w_delay(w, agent, 2, S_SEARCH_DONE, t, 0);
            return;
        case S_SEARCH_ARRIVED: w_delay(w, agent, 2, S_SEARCH_DONE, t, 0); return;
        case S_SEARCH_DONE:
        case S_DEPLETE: w_loc_change(w, t, WORLD_NONE16, t->tile, t->shape_angle, 10); return;
        case S_CHOP: {
            if (!osrs_obj_inv_free_slots(&w->agents[agent].inv)) {
                w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
                return;
            }
            WorldActionClock c = w_action_clock(w, agent);
            if (c == WORLD_ACTION_EXPIRED) w_set_action_delay(w, agent, 3);
            if (c == WORLD_ACTION_DUE && w_random(w, agent, 0, 256) < 128) {
                w_inv_add(w, agent, FIX_LOGS, 1);
                w_stat_advance(w, agent, OSRS_SKILL_WOODCUTTING, 250);
            }
            if (c == WORLD_ACTION_DUE && fix_log_on && fix_log_n < FIX_LOG_CAP) fix_log[fix_log_n++] = (FixLog){w->tick, 0xFFFF, (uint8_t)agent, 0};
            w_reop(w, agent, t, t->op);
            return;
        }
        case S_AP_KEEP: w_aprange(w, agent, WORLD_DEFAULT_AP_RANGE); return;
        default: return;
    }
}

static int fix_count(uint16_t script, uint32_t agent) {
    int n = 0;
    for (int i = 0; i < fix_log_n; i++) n += fix_log[i].script == script && fix_log[i].agent == agent;
    return n;
}

static uint32_t fix_first_tick(uint16_t script, uint32_t agent) {
    for (int i = 0; i < fix_log_n; i++)
        if (fix_log[i].script == script && fix_log[i].agent == agent) return fix_log[i].tick;
    return WORLD_NONE32;
}

/* ---- random policy ---- */

static int fix_open(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    return world_step_mask(w, x, y, plane) != 0 && !(world_flags(w, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED);
}

/** Every loc op of the static map runs S_CHOP, wall locs with Open run S_DOOR_OPEN paired with the first Close def. */
static void fix_bind_bench(const OsrsWorldStatic* s) {
    fix_tables(s);
    uint16_t close_def = WORLD_NONE16;
    for (uint32_t i = 0; i < s->loc_count && close_def == WORLD_NONE16; i++) {
        uint16_t d = s->locs[i].def;
        if (osrs_world_loc_shape(&s->locs[i]) == 0 && fix_def_op(s, d, "Close") && s->loc_defs[d].blockwalk) close_def = d;
    }
    for (uint32_t d = 0; d < s->loc_def_count; d++)
        for (int k = 0; k < 5; k++)
            if (s->loc_defs[d].op[k]) fix_op[(size_t)d * 5 + (size_t)k] = S_CHOP;
    for (uint32_t i = 0; i < s->loc_count; i++) {
        uint16_t d = s->locs[i].def;
        uint32_t shape = osrs_world_loc_shape(&s->locs[i]);
        int open = fix_def_op(s, d, "Open");
        if ((shape == 0 || shape == 9) && open && s->loc_defs[d].blockwalk && close_def != WORLD_NONE16) {
            fix_op[(size_t)d * 5 + (size_t)open - 1] = S_DOOR_OPEN;
            fix_pair[d] = close_def;
        }
    }
    if (close_def != WORLD_NONE16) fix_op[(size_t)close_def * 5 + (size_t)fix_def_op(s, close_def, "Close") - 1] = S_DOOR_CLOSE;
}

/** Idle agents: 1 in 4 ticks either walk to a tile within 15 or op a random loc within 15 (5x5 zones). Full: drop a slot. */
/** click_period 0: click on 1 in 4 idle ticks. click_period k > 0: click on 1 in k ticks whatever the agent is doing. */
static void fix_policy(const World* w, uint32_t agent, uint32_t click_period, WorldInput* in) {
    const WorldAgent* a = &w->agents[agent];
    memset(in, 0, sizeof(*in));
    uint64_t r = world_rng(w->seed ^ 0xB0B0, w->tick, agent, 99);
    if (!osrs_obj_inv_free_slots(&a->inv)) {
        in->inv_op = WORLD_INV_DROP, in->inv_slot = (uint8_t)world_rng_below(r, OSRS_INVENTORY_SIZE);
        return;
    }
    int idle = a->ix.kind == WORLD_TARGET_NONE && a->route_i >= a->route_n && a->delay_state == WORLD_DELAY_NONE;
    if (click_period ? world_rng_below(world_rng(w->seed ^ 0xB0B0, w->tick, agent, 93), click_period) != 0 : !idle || (r & 3)) return;
    uint32_t x = (uint32_t)a->p.x, y = (uint32_t)a->p.y;
    if (r >> 8 & 1) {
        in->click = WORLD_CLICK_WALK;
        in->tile = osrs_world_pack_tile(x - 15 + world_rng_below(world_rng(w->seed, w->tick, agent, 96), 31),
                                        y - 15 + world_rng_below(world_rng(w->seed, w->tick, agent, 95), 31), a->plane);
        return;
    }
    WorldLoc locs[4096];
    int n = 0;
    for (int zx = -2; zx <= 2; zx++)
        for (int zy = -2; zy <= 2; zy++)
            n += world_zone_locs(w, osrs_world_zone(w->s, x + (uint32_t)(zx * 8), y + (uint32_t)(zy * 8), a->plane), locs + n, 4096 - n);
    if (!n) return;
    WorldLoc l = locs[world_rng_below(world_rng(w->seed, w->tick, agent, 98), (uint32_t)n)];
    int op = 0;
    for (int k = 0; k < 5 && !op; k++) op = w->s->loc_defs[l.def].op[k] ? k + 1 : 0;
    if (!op) return;
    in->click = WORLD_CLICK_LOC, in->tile = l.tile, in->type = l.def, in->shape_angle = l.shape_angle, in->op = (uint8_t)op;
}

/** Places agents on open tiles near (x, y), spread by a counter hash. */
static void fix_spawn(World* w, uint32_t first, uint32_t count, uint32_t x, uint32_t y, uint32_t plane) {
    for (uint32_t i = first; i < first + count; i++)
        for (uint32_t k = 0;; k++) {
            uint32_t tx = x - 8 + world_rng_below(world_rng(w->seed, k, i, 97), 17), ty = y - 8 + world_rng_below(world_rng(w->seed, k, i, 94), 17);
            if (!fix_open(w, tx, ty, plane)) continue;
            world_agent_place(w, i, tx, ty, plane);
            break;
        }
}

#endif
