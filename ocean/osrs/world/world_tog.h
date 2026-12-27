#pragma once

#include "ocean/osrs/world/world_engine.h"

/* Tears of Guthix minigame (wiki Tears of Guthix (minigame)): 9 weeping walls in the Chasm of Tears cavern (3 blue, 3 green, 3 absent),
   each stream staying 15 ticks (9.0s) and moving in GGGBBB order to a random empty wall; timer = 1 tick per QP; +1 tear/tick on blue, -1 on
   green (floored at 0); on exit, lowest eligible skill gets tears * min(60, 10 + 0.1 * floor(xp / 27)) XP, then a 7-day (1,008,000-tick)
   and 1 QP or 100,000 total XP gate applies before the next visit. */

enum { WTOG_CHECK, WTOG_START, WTOG_COLLECT };
enum { WTOG_BOWL = 4704, WTOG_STREAM_TICKS = 15, WTOG_COOLDOWN_TICKS = 1008000, WTOG_XP10_REQ = 10000 };

#define WTOG_RNG 0x7600u

static const struct {
    uint16_t x, y;
    uint8_t rot, left;
} WTOG_WALLS[9] = {
    {3257, 9520, 3, 1}, {3258, 9520, 3, 0}, {3259, 9520, 3, 1},
    {3261, 9518, 0, 0}, {3261, 9517, 0, 1}, {3261, 9516, 0, 0},
    {3259, 9514, 1, 0}, {3258, 9514, 1, 1}, {3257, 9514, 1, 0},
};

/* OSRS tie-break order (Nov 2025, Mod Ash). */
static const OsrsSkill WTOG_SKILL_ORDER[OSRS_SKILL_COUNT] = {
    OSRS_SKILL_ATTACK,      OSRS_SKILL_STRENGTH,     OSRS_SKILL_RANGED,      OSRS_SKILL_MAGIC,
    OSRS_SKILL_DEFENCE,     OSRS_SKILL_HITPOINTS,    OSRS_SKILL_PRAYER,      OSRS_SKILL_AGILITY,
    OSRS_SKILL_HERBLORE,    OSRS_SKILL_THIEVING,     OSRS_SKILL_CRAFTING,    OSRS_SKILL_RUNECRAFT,
    OSRS_SKILL_MINING,      OSRS_SKILL_SMITHING,     OSRS_SKILL_FISHING,     OSRS_SKILL_COOKING,
    OSRS_SKILL_FIREMAKING,  OSRS_SKILL_WOODCUTTING,  OSRS_SKILL_FLETCHING,   OSRS_SKILL_SLAYER,
    OSRS_SKILL_FARMING,     OSRS_SKILL_CONSTRUCTION, OSRS_SKILL_HUNTER,      OSRS_SKILL_SAILING,
};

static inline uint32_t wtog_get(const World* w, uint32_t agent, OsrsQuestVarRef r) { return osrs_quest_var_get(w->agents[agent].quest, r); }
static inline void wtog_set(World* w, uint32_t agent, OsrsQuestVarRef r, uint32_t v) { osrs_quest_var_set(w->agents[agent].quest, r, v); }

static inline uint32_t wtog_wall_cid(int left, uint8_t kind) {
    if (kind == 1) return left ? 6665u : 6661u;
    if (kind == 2) return left ? 6666u : 6662u;
    return left ? 6667u : 6663u;
}

static inline int wtog_cavern_at(int x, int y, uint8_t plane) {
    return plane == 2 && x >= 3253 && x <= 3260 && y >= 9515 && y <= 9519;
}

static inline int wtog_in_cavern(const WorldAgent* a) {
    return wtog_cavern_at(a->p.x, a->p.y, a->plane);
}

static inline uint32_t wtog_pack_pos(const WorldAgent* a) {
    return (uint32_t)((a->p.x - 3253) | ((a->p.y - 9515) << 3));
}

static inline uint32_t wtog_total_xp10(const WorldAgent* a) {
    uint64_t sum = 0;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) sum += a->p.xp_tenths[s];
    sum /= 100u;
    return sum > UINT32_MAX ? UINT32_MAX : (uint32_t)sum;
}

static inline void wtog_set_wall(World* w, uint32_t idx, uint8_t new_kind) {
    uint32_t tile = osrs_world_pack_tile(WTOG_WALLS[idx].x, WTOG_WALLS[idx].y, 2);
    uint8_t sa = (uint8_t)(4u << 2 | WTOG_WALLS[idx].rot);
    uint16_t old_def = osrs_world_def_of_cache_id(w->s, wtog_wall_cid(WTOG_WALLS[idx].left, w->tog.wall_kind[idx]));
    uint16_t new_def = osrs_world_def_of_cache_id(w->s, wtog_wall_cid(WTOG_WALLS[idx].left, new_kind));
    WorldLoc l = world_loc_find(w, tile, old_def, sa);
    if (l.src == WORLD_NONE32) world_abort("tog weeping wall missing");
    world_loc_change(w, l.src, new_def, tile, sa, 0);
    w->tog.wall_kind[idx] = new_kind;
}

static inline void wtog_streams_ensure(World* w) {
    if (!w->tog.init) {
        w->tog.stream_wall[0] = 6, w->tog.stream_wall[1] = 7, w->tog.stream_wall[2] = 8;
        w->tog.stream_wall[3] = 0, w->tog.stream_wall[4] = 1, w->tog.stream_wall[5] = 2;
        for (int i = 0; i < 3; i++) w->tog.wall_kind[i] = 1, w->tog.wall_kind[i + 3] = 0, w->tog.wall_kind[i + 6] = 2;
        w->tog.init = 1;
    }
    if (!w->tog.active)
        for (uint32_t s = 0; s < 6; s++) w->tog.next_move[s] = w->tick + WTOG_STREAM_TICKS + s;
}

static inline void wtog_streams_step(World* w) {
    for (uint32_t s = 0; s < 6; s++) {
        if (w->tick < w->tog.next_move[s]) continue;
        uint8_t empty[9];
        uint32_t n = 0;
        for (uint32_t i = 0; i < 9; i++)
            if (w->tog.wall_kind[i] == 0) empty[n++] = (uint8_t)i;
        if (n != 3) world_abort("tog stream invariant broken");
        uint8_t dst = empty[w_random(w, 0, WTOG_RNG + s, 3)], old = w->tog.stream_wall[s];
        wtog_set_wall(w, old, 0);
        wtog_set_wall(w, dst, s < 3 ? 2 : 1);
        w->tog.stream_wall[s] = dst;
        w->tog.next_move[s] = w->tick + WTOG_STREAM_TICKS;
    }
}

static inline int wtog_skill_eligible(const World* w, uint32_t agent, OsrsSkill sk) {
    const OsrsQuestVars* q = w->agents[agent].quest;
    if (sk == OSRS_SKILL_RUNECRAFT) return osrs_quest_status(q, OSRS_QUEST_RUNEMYSTERIES) == OSRS_QUEST_DONE;
    if (sk == OSRS_SKILL_HERBLORE) return osrs_quest_status(q, OSRS_QUEST_DRUIDICRITUAL) == OSRS_QUEST_DONE;
    if (sk == OSRS_SKILL_CONSTRUCTION) return osrs_quest_gate_open(q, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_POH_OWNED]);
    if (sk == OSRS_SKILL_SAILING) return osrs_quest_status(q, OSRS_QUEST_PANDEMONIUM) == OSRS_QUEST_DONE;
    return 1;
}

static inline OsrsSkill wtog_lowest_skill(const World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    OsrsSkill best = OSRS_SKILL_ATTACK;
    uint32_t best_xp = UINT32_MAX;
    for (int i = 0; i < OSRS_SKILL_COUNT; i++) {
        OsrsSkill sk = WTOG_SKILL_ORDER[i];
        if (!wtog_skill_eligible(w, agent, sk)) continue;
        if (a->p.xp_tenths[sk] < best_xp) best_xp = a->p.xp_tenths[sk], best = sk;
    }
    return best;
}

static inline void wtog_strip_bowl(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WTOG_BOWL) {
        a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
        a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 0;
        a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 0;
        a->worn.rev = osrs_rev_next(a->worn.rev);
    }
    w_inv_del(w, agent, WTOG_BOWL, OSRS_INVENTORY_SIZE);
}

static inline void wtog_check(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != OSRS_OBJ_NONE || a->worn.obj[OSRS_WEARPOS_LEFT_HAND] != OSRS_OBJ_NONE) {
        wtog_set(w, agent, OSRS_QUEST_VAR_TOG_ELIGIBLE, 1);
        return;
    }
    uint32_t played = wtog_get(w, agent, OSRS_QUEST_VAR_TOG_PLAYED_AT);
    if (!played) {
        wtog_set(w, agent, OSRS_QUEST_VAR_TOG_ELIGIBLE, 0);
        return;
    }
    int time_ok = (w->tick + 1 - played) >= WTOG_COOLDOWN_TICKS;
    int qp_ok = osrs_quest_points(a->quest) >= wtog_get(w, agent, OSRS_QUEST_VAR_TOG_QP_PREV) + 1;
    int xp_ok = wtog_total_xp10(a) >= wtog_get(w, agent, OSRS_QUEST_VAR_TOG_LAST_XP) + WTOG_XP10_REQ;
    int prog_ok = qp_ok || xp_ok;
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_ELIGIBLE, time_ok && prog_ok ? 0 : !time_ok && !prog_ok ? 4 : !time_ok ? 2 : 3);
}

static inline void wtog_start(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (wtog_get(w, agent, OSRS_QUEST_VAR_TOG_COLLECTING)) return;
    wtog_streams_ensure(w);
    w->tog.active++;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WTOG_BOWL;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 0;
    a->worn.rev = osrs_rev_next(a->worn.rev);
    uint32_t qp = osrs_quest_points(a->quest);
    if (qp < 1) qp = 1;
    if (qp > 1023) qp = 1023;
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_COLLECTING, 1);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_TEARS, 0);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_COUNTDOWN, qp);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_WALL, 0);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_POS, 0);
    w_teleport(w, agent, osrs_world_pack_tile(3257, 9517, 2));
}

static inline void wtog_collect(World* w, uint32_t agent, const WorldTarget* t) {
    const WorldAgent* a = &w->agents[agent];
    if (!wtog_in_cavern(a)) return;
    uint32_t x = osrs_world_tile_x(t->tile), y = osrs_world_tile_y(t->tile);
    for (uint32_t i = 0; i < 9; i++)
        if (WTOG_WALLS[i].x == x && WTOG_WALLS[i].y == y) {
            wtog_set(w, agent, OSRS_QUEST_VAR_TOG_WALL, i + 1);
            wtog_set(w, agent, OSRS_QUEST_VAR_TOG_POS, wtog_pack_pos(a));
            return;
        }
    world_abort("tog collect unknown weeping wall");
}

static inline void wtog_stop_collecting(World* w, uint32_t agent) {
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_COLLECTING, 0);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_WALL, 0);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_POS, 0);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_COUNTDOWN, 0);
    if (w->tog.active > 0) w->tog.active--;
}

static inline void wtog_abandon(World* w, uint32_t agent) {
    wtog_strip_bowl(w, agent);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_TEARS, 0);
    wtog_stop_collecting(w, agent);
}

static inline void world_tog_on_teleport(World* w, uint32_t agent, uint16_t x, uint16_t y, uint8_t plane) {
    if (wtog_get(w, agent, OSRS_QUEST_VAR_TOG_COLLECTING) && !wtog_cavern_at(x, y, plane)) wtog_abandon(w, agent);
}

static inline void wtog_finish(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    wtog_strip_bowl(w, agent);
    uint32_t tears = wtog_get(w, agent, OSRS_QUEST_VAR_TOG_TEARS);
    if (tears) {
        if (tears > wtog_get(w, agent, OSRS_QUEST_VAR_TOG_MAX_TEARS)) wtog_set(w, agent, OSRS_QUEST_VAR_TOG_MAX_TEARS, tears);
        OsrsSkill sk = wtog_lowest_skill(w, agent);
        uint32_t per_tear = 100u + (a->p.xp_tenths[sk] / 10u) / 27u;
        if (per_tear > 600u) per_tear = 600u;
        w_stat_advance(w, agent, sk, tears * per_tear);
    }
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_PLAYED_AT, w->tick + 1);
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_QP_PREV, osrs_quest_points(a->quest));
    wtog_set(w, agent, OSRS_QUEST_VAR_TOG_LAST_XP, wtog_total_xp10(a));
    wtog_stop_collecting(w, agent);
    w_teleport(w, agent, osrs_world_pack_tile(3251, 9516, 2));
}

static inline void world_tog_tick(World* w) {
    wtog_streams_step(w);
    for (uint32_t agent = 0; agent < w->agent_count; agent++) {
        if (!wtog_get(w, agent, OSRS_QUEST_VAR_TOG_COLLECTING)) continue;
        WorldAgent* a = &w->agents[agent];
        if (!a->placed || !wtog_in_cavern(a)) {
            wtog_strip_bowl(w, agent);
            wtog_stop_collecting(w, agent);
            continue;
        }
        uint32_t wall = wtog_get(w, agent, OSRS_QUEST_VAR_TOG_WALL);
        if (wall) {
            uint8_t kind = w->tog.wall_kind[wall - 1];
            if (wtog_pack_pos(a) != wtog_get(w, agent, OSRS_QUEST_VAR_TOG_POS) || kind == 0) {
                wtog_set(w, agent, OSRS_QUEST_VAR_TOG_WALL, 0);
            } else {
                uint32_t tears = wtog_get(w, agent, OSRS_QUEST_VAR_TOG_TEARS);
                if (kind == 1 && tears < 511) wtog_set(w, agent, OSRS_QUEST_VAR_TOG_TEARS, tears + 1);
                else if (kind == 2 && tears > 0) wtog_set(w, agent, OSRS_QUEST_VAR_TOG_TEARS, tears - 1);
            }
        }
        uint32_t cd = wtog_get(w, agent, OSRS_QUEST_VAR_TOG_COUNTDOWN);
        if (cd <= 1) wtog_finish(w, agent);
        else wtog_set(w, agent, OSRS_QUEST_VAR_TOG_COUNTDOWN, cd - 1);
    }
}

static inline void world_tog_agent_logout(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    int collecting = wtog_get(w, agent, OSRS_QUEST_VAR_TOG_COLLECTING) != 0;
    if (!collecting && !wtog_in_cavern(a) && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != WTOG_BOWL) return;
    if (collecting) wtog_abandon(w, agent);
    else wtog_strip_bowl(w, agent);
    if (a->placed && wtog_in_cavern(a)) w_teleport(w, agent, osrs_world_pack_tile(3251, 9516, 2));
}

/** QE_TOG effect: WTOG_CHECK eligibility into tog_eligible, WTOG_START enters the cavern, WTOG_COLLECT starts collecting from wall t. */
static inline void world_tog(World* w, uint32_t agent, const WorldTarget* t, int action) {
    switch (action) {
        case WTOG_CHECK: wtog_check(w, agent); return;
        case WTOG_START: wtog_start(w, agent); return;
        case WTOG_COLLECT: wtog_collect(w, agent, t); return;
    }
    world_abort("unknown tog action");
}
