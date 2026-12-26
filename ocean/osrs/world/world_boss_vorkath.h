#ifndef OSRS_WORLD_BOSS_VORKATH_H
#define OSRS_WORLD_BOSS_VORKATH_H

#include "ocean/osrs/world/world_boss_common.h"

/* Solo instanced Vorkath encounter (OSRS Wiki Vorkath, Vorkath/Strategies, Dragonfire; RuneC v5.0 vorkath.toml).
   Per-agent instance state is allocated lazily on first entry past the Ice Chunks (loc 31990) and freed in world_destroy.
   Zero memory or CPU cost when no agent is in an instance (w->combat.vorkath_n == 0). */

enum {
    WORLD_VORKATH_ARENA_X0 = 2261,
    WORLD_VORKATH_ARENA_X1 = 2283,
    WORLD_VORKATH_ARENA_Y0 = 4054,
    WORLD_VORKATH_ARENA_Y1 = 4076,
    WORLD_VORKATH_SPAWN_X = 2269,
    WORLD_VORKATH_SPAWN_Y = 4062,
    WORLD_VORKATH_RELLEKKA_X = 2640,
    WORLD_VORKATH_RELLEKKA_Y = 3697,
    WORLD_VORKATH_UNGAEL_X = 2277,
    WORLD_VORKATH_UNGAEL_Y = 4034,
    WORLD_VORKATH_ICE_X = 2272,
    WORLD_VORKATH_ICE_OUT_Y = 4052,
    WORLD_VORKATH_ICE_IN_Y = 4054,
    WORLD_VORKATH_WAKE_TICKS = 5,
    WORLD_VORKATH_MELEE_MAX = 32,
    WORLD_VORKATH_MAGIC_MAX = 30,
    WORLD_VORKATH_RANGED_MAX = 32,
    WORLD_VORKATH_FIREBALL_MAX = 121,
    WORLD_VORKATH_FIREBALL_ADJ_MAX = 60,
    WORLD_VORKATH_FIREBALL_DELAY = 4,
    WORLD_VORKATH_POOLS = 36,
    WORLD_VORKATH_POOL_RADIUS = 6,
    WORLD_VORKATH_POOL_DELAY = 2,
    WORLD_VORKATH_POOL_TICKS = 30,
    WORLD_VORKATH_POOL_MAX = 10,
    WORLD_VORKATH_STRIKES = 4,
    WORLD_VORKATH_ACID_STRIKES = 25,
    WORLD_VORKATH_STRIKE_DELAY = 2,
    WORLD_VORKATH_STRIKE_MIN = 25,
    WORLD_VORKATH_STRIKE_MAX = 41,
    WORLD_VORKATH_SPAWN_DIST = 10,
    WORLD_VORKATH_SPAWN_DELAY = 3,
    WORLD_VORKATH_SPAWN_EXPLODE_MAX = 60,
    WORLD_VORKATH_RECLAIM_FEE = 100000,
    WORLD_RNG_VORKATH = 0x10400,
};

typedef enum {
    WORLD_VORKATH_ASLEEP = 0,
    WORLD_VORKATH_WAKING,
    WORLD_VORKATH_AWAKE,
    WORLD_VORKATH_RESPAWNING,
} WorldVorkathState;

typedef enum {
    WORLD_VORKATH_PHASE_NORMAL = 0,
    WORLD_VORKATH_PHASE_ACID,
    WORLD_VORKATH_PHASE_SPAWN,
} WorldVorkathPhase;

typedef enum {
    WORLD_VORKATH_ATK_NONE = 0,
    WORLD_VORKATH_ATK_MELEE,
    WORLD_VORKATH_ATK_MAGIC,
    WORLD_VORKATH_ATK_RANGED,
    WORLD_VORKATH_ATK_DRAGONFIRE,
    WORLD_VORKATH_ATK_VENOM,
    WORLD_VORKATH_ATK_PINK,
    WORLD_VORKATH_ATK_FIREBALL,
    WORLD_VORKATH_ATK_ACID,
    WORLD_VORKATH_ATK_SPAWN,
} WorldVorkathAttack;

typedef struct {
    uint32_t active_tick, expire_tick;
    uint16_t x, y;
} WorldVorkathPool;

typedef struct {
    uint32_t tick;
    uint16_t x, y;
} WorldVorkathStrike;

struct WorldVorkathInstance {
    uint32_t boss_npc, spawn_npc, wake_tick, fb_tick, spawn_land_tick, pink_tick, venom_tick;
    uint16_t fb_x, fb_y, spawn_x, spawn_y;
    uint8_t active, state, phase, attack_count, next_special, strikes_left, pool_n, strike_n;
    uint8_t fb_active, spawn_in_flight, last_attack, pad;
    WorldVorkathPool pools[WORLD_VORKATH_POOLS];
    WorldVorkathStrike strikes[WORLD_VORKATH_STRIKES];
};

static inline int world_vorkath_in_arena(const WorldAgent* a) {
    return a->plane == 0 && a->p.x >= WORLD_VORKATH_ARENA_X0 && a->p.x <= WORLD_VORKATH_ARENA_X1 &&
           a->p.y >= WORLD_VORKATH_ARENA_Y0 && a->p.y <= WORLD_VORKATH_ARENA_Y1;
}

static inline int world_vorkath_require_ds2(World* w, uint32_t agent, const WorldTarget* t) {
    OsrsQuestStatus status = osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_DRAGONSLAYER2);
    if (status == OSRS_QUEST_DONE) return 1;
    if (status == OSRS_QUEST_IN_PROGRESS) world_content_script(w, agent, WORLD_SCRIPT_QUEST, t, 0);
    else w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
    return 0;
}

static inline int world_vorkath_arena_open(const World* w, uint32_t x, uint32_t y) {
    if (x < WORLD_VORKATH_ARENA_X0 || x > WORLD_VORKATH_ARENA_X1 || y < WORLD_VORKATH_ARENA_Y0 || y > WORLD_VORKATH_ARENA_Y1) return 0;
    if (x >= WORLD_VORKATH_SPAWN_X && x < WORLD_VORKATH_SPAWN_X + 7 && y >= WORLD_VORKATH_SPAWN_Y && y < WORLD_VORKATH_SPAWN_Y + 7) return 0;
    return !(world_flags(w, x, y, 0) & OSRS_WORLD_FLOOR_BLOCKED) && world_step_mask(w, x, y, 0) != 0;
}

/** OSRS Wiki Dragonfire table for Vorkath (normal max 80/50, coloured venom/pink 5 lower). */
static inline int world_vorkath_dragonfire_max(const WorldAgent* a, uint32_t tick, int resisted, int coloured) {
    static const uint8_t BURNT[3][4] = {{80, 20, 30, 20}, {70, 10, 20, 10}, {60, 0, 10, 0}};
    static const uint8_t RESIST[3][4] = {{50, 20, 30, 20}, {40, 10, 20, 10}, {30, 0, 10, 0}};
    int shield = world_antifire_shield(a);
    int prot = osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MAGIC;
    int potion = tick < a->c.q->super_antifire_until ? 2 : tick < a->c.q->antifire_until ? 1 : 0;
    int col = (shield ? 1 : 0) + (prot ? 2 : 0);
    int max = resisted ? RESIST[potion][col] : BURNT[potion][col];
    if (coloured) max = max > 5 ? max - 5 : 0;
    return max;
}

static inline uint32_t world_vorkath_spawn_sleeping(World* w, uint32_t agent) {
    return world_boss_spawn_npc_ex(w, agent, WBOSS_VORKATH, WORLD_NPC_VORKATH_SLEEPING,
                                   WORLD_VORKATH_SPAWN_X, WORLD_VORKATH_SPAWN_Y, 0,
                                   0, 0, WBOSS_SPAWN_INSTANCED | WBOSS_SPAWN_USE_DEF);
}

static inline void world_vorkath_clear_phase(World* w, uint32_t agent, WorldVorkathInstance* v) {
    world_boss_clear_instance_npc(w, &v->spawn_npc);
    if (v->phase == WORLD_VORKATH_PHASE_SPAWN) {
        w->agents[agent].frozen_until = 0;
        w->agents[agent].c.q->freezer = 0;
    }
    v->phase = WORLD_VORKATH_PHASE_NORMAL;
    v->strikes_left = 0;
    v->pool_n = 0;
    v->strike_n = 0;
    v->fb_active = 0;
    v->spawn_in_flight = 0;
    v->pink_tick = 0;
    v->venom_tick = 0;
}

__attribute__((cold, noinline)) static void world_vorkath_enter(World* w, uint32_t agent) {
    if (!w->combat.vorkath) {
        uint32_t n = w->agent_count ? w->agent_count : 1;
        w->combat.vorkath = (WorldVorkathInstance*)calloc(n, sizeof(WorldVorkathInstance));
        if (!w->combat.vorkath) world_abort("world vorkath allocation failed");
    }
    WorldVorkathInstance* v = &w->combat.vorkath[agent];
    if (v->active) return;
    memset(v, 0, sizeof(*v));
    v->active = 1;
    v->state = WORLD_VORKATH_ASLEEP;
    v->phase = WORLD_VORKATH_PHASE_NORMAL;
    v->boss_npc = world_vorkath_spawn_sleeping(w, agent);
    v->spawn_npc = WORLD_NONE32;
    w->combat.vorkath_n++;
}

__attribute__((cold, noinline)) static void world_vorkath_leave(World* w, uint32_t agent) {
    if (!w->combat.vorkath || !w->combat.vorkath[agent].active) return;
    WorldVorkathInstance* v = &w->combat.vorkath[agent];
    world_vorkath_clear_phase(w, agent, v);
    world_boss_clear_instance_npc(w, &v->boss_npc);
    world_boss_clear_instance_drops(w, agent, WORLD_VORKATH_ARENA_X0, WORLD_VORKATH_ARENA_X1,
                                    WORLD_VORKATH_ARENA_Y0, WORLD_VORKATH_ARENA_Y1);
    memset(v, 0, sizeof(*v));
    v->boss_npc = v->spawn_npc = WORLD_NONE32;
    w->combat.vorkath_n--;
}

__attribute__((cold, noinline)) static void world_vorkath_boat(World* w, uint32_t agent, const WorldTarget* t) {
    if (!world_vorkath_require_ds2(w, agent, t)) return;
    WorldAgent* a = &w->agents[agent];
    if (t->kind == WORLD_TARGET_NPC && t->op == 4) {
        world_retrieval_reclaim(w, agent, WORLD_RETRIEVAL_VORKATH);
        return;
    }
    int to_ungael = (t->kind == WORLD_TARGET_LOC && w->s->loc_def_cache_id[t->type] == WORLD_LOC_UNGAEL_BOAT_RELLEKKA) ||
                    (t->kind == WORLD_TARGET_NPC && t->type == WORLD_NPC_TORFINN_RELLEKKA);
    a->cold->force_dest = to_ungael ? osrs_world_pack_tile(WORLD_VORKATH_UNGAEL_X, WORLD_VORKATH_UNGAEL_Y, 0)
                              : osrs_world_pack_tile(WORLD_VORKATH_RELLEKKA_X, WORLD_VORKATH_RELLEKKA_Y, 0);
    w_delay(w, agent, WORLD_SAIL_TICKS - 1, WORLD_SCRIPT_TRAVERSE_LAND, t, 0);
}

__attribute__((cold, noinline)) static void world_vorkath_ice_chunks(World* w, uint32_t agent, const WorldTarget* t) {
    if (!world_vorkath_require_ds2(w, agent, t)) return;
    WorldAgent* a = &w->agents[agent];
    if (a->p.y <= 4053) {
        w_teleport(w, agent, osrs_world_pack_tile(WORLD_VORKATH_ICE_X, WORLD_VORKATH_ICE_IN_Y, 0));
        world_vorkath_enter(w, agent);
    } else {
        world_vorkath_leave(w, agent);
        w_teleport(w, agent, osrs_world_pack_tile(WORLD_VORKATH_ICE_X, WORLD_VORKATH_ICE_OUT_Y, 0));
    }
}

__attribute__((cold, noinline)) static void world_vorkath_poke(World* w, uint32_t agent, const WorldTarget* t) {
    if (!w->combat.vorkath || !w->combat.vorkath[agent].active) return;
    WorldVorkathInstance* v = &w->combat.vorkath[agent];
    if (v->state != WORLD_VORKATH_ASLEEP || t->handle != v->boss_npc) return;
    v->state = WORLD_VORKATH_WAKING;
    v->wake_tick = w->tick + WORLD_VORKATH_WAKE_TICKS;
}

__attribute__((cold, noinline)) static int world_vorkath_damage_mod(const World* w, uint32_t i, int damage) {
    if (!damage || !w->combat.vorkath) return damage;
    uint32_t owner = world_npc_owner(w, i);
    if (owner == WORLD_NO_AGENT) return damage;
    const WorldVorkathInstance* v = &w->combat.vorkath[owner];
    if (!v->active || i != v->boss_npc) return damage;
    if (v->phase == WORLD_VORKATH_PHASE_SPAWN) return 0;
    if (v->phase == WORLD_VORKATH_PHASE_ACID) return damage / 2;
    return damage;
}

/** Walkable perimeter tile around Vorkath's 7x7 footprint facing hero so instanced loot is always reachable. */
__attribute__((cold, noinline)) static uint32_t world_vorkath_drop_tile(const World* w, uint32_t i, uint32_t hero) {
    (void)i;
    const WorldAgent* a = &w->agents[hero];
    int x0 = WORLD_VORKATH_SPAWN_X, y0 = WORLD_VORKATH_SPAWN_Y, x1 = x0 + 6, y1 = y0 + 6;
    int tx = a->p.x < x0 ? x0 - 1 : a->p.x > x1 ? x1 + 1 : a->p.x;
    int ty = a->p.y < y0 ? y0 - 1 : a->p.y > y1 ? y1 + 1 : a->p.y;
    if (tx >= x0 && tx <= x1 && ty >= y0 && ty <= y1) ty = y0 - 1;
    if (world_vorkath_arena_open(w, (uint32_t)tx, (uint32_t)ty)) return osrs_world_pack_tile((uint32_t)tx, (uint32_t)ty, 0);
    return osrs_world_pack_tile(WORLD_VORKATH_SPAWN_X + 3, WORLD_VORKATH_SPAWN_Y - 1, 0);
}

static inline void world_vorkath_wake_finish(World* w, uint32_t agent, WorldVorkathInstance* v) {
    uint32_t i = v->boss_npc;
    uint32_t k = i - w->s->npc_spawn_count;
    w->owned[k].npc = WORLD_NPC_VORKATH_AWAKE;
    w->owned[k].move = OSRS_WORLD_MOVE_NOMOVE;
    WorldNpcCombat* c = &w->combat.npc[i];
    uint16_t def = (uint16_t)osrs_npc_def_index(WORLD_NPC_VORKATH_AWAKE);
    c->def = def;
    c->hp = OSRS_NPC_DEFS[def].hp;
    c->hp_tick = w->tick;
    c->def_drain = c->att_drain = 0;
    c->toxin = 0, c->toxin_level = 0;
    c->flags = (uint8_t)(world_npc_combat_flags(&OSRS_NPC_DEFS[def]) & ~WORLD_NPC_HUNTS);
    c->target = agent;
    c->aggr_agent = WORLD_NO_AGENT;
    c->action_clock = w->tick;
    world_npc_show(w, i, WORLD_NPC_VORKATH_AWAKE);
    w->npcs[i].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, i);
    v->state = WORLD_VORKATH_AWAKE;
    v->phase = WORLD_VORKATH_PHASE_NORMAL;
    v->attack_count = 0;
    v->next_special = (uint8_t)world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_VORKATH), 2);
}

static inline void world_vorkath_start_acid(World* w, uint32_t agent, WorldVorkathInstance* v, uint32_t* st) {
    const WorldAgent* a = &w->agents[agent];
    v->phase = WORLD_VORKATH_PHASE_ACID;
    v->last_attack = WORLD_VORKATH_ATK_ACID;
    v->strikes_left = WORLD_VORKATH_ACID_STRIKES;
    v->pool_n = 0;
    v->strike_n = 0;
    uint32_t act = w->tick + WORLD_VORKATH_POOL_DELAY;
    uint32_t exp = act + WORLD_VORKATH_POOL_TICKS;
    if (world_vorkath_arena_open(w, (uint32_t)a->p.x, (uint32_t)a->p.y))
        v->pools[v->pool_n++] = (WorldVorkathPool){act, exp, (uint16_t)a->p.x, (uint16_t)a->p.y};
    for (int tries = 0; v->pool_n < WORLD_VORKATH_POOLS && tries < WORLD_VORKATH_POOLS * 12; tries++) {
        int tx, ty;
        if (tries < WORLD_VORKATH_POOLS * 8) {
            int ox = (int)encounter_rand_int(st, WORLD_VORKATH_POOL_RADIUS * 2 + 1) - WORLD_VORKATH_POOL_RADIUS;
            int oy = (int)encounter_rand_int(st, WORLD_VORKATH_POOL_RADIUS * 2 + 1) - WORLD_VORKATH_POOL_RADIUS;
            tx = a->p.x + ox, ty = a->p.y + oy;
        } else {
            tx = WORLD_VORKATH_ARENA_X0 + (int)encounter_rand_int(st, WORLD_VORKATH_ARENA_X1 - WORLD_VORKATH_ARENA_X0 + 1);
            ty = WORLD_VORKATH_ARENA_Y0 + (int)encounter_rand_int(st, WORLD_VORKATH_ARENA_Y1 - WORLD_VORKATH_ARENA_Y0 + 1);
        }
        if (!world_vorkath_arena_open(w, (uint32_t)tx, (uint32_t)ty)) continue;
        int dup = 0;
        for (uint8_t p = 0; p < v->pool_n; p++)
            if (v->pools[p].x == (uint16_t)tx && v->pools[p].y == (uint16_t)ty) { dup = 1; break; }
        if (dup) continue;
        v->pools[v->pool_n++] = (WorldVorkathPool){act, exp, (uint16_t)tx, (uint16_t)ty};
    }
}

static inline void world_vorkath_start_spawn(World* w, uint32_t agent, WorldVorkathInstance* v, uint32_t* st) {
    WorldAgent* a = &w->agents[agent];
    v->phase = WORLD_VORKATH_PHASE_SPAWN;
    v->last_attack = WORLD_VORKATH_ATK_SPAWN;
    a->frozen_until = w->tick + 25u;
    a->c.q->freezer = 0;
    a->route_n = a->route_i = 0;
    a->c.pvn_last = 0;
    uint16_t cand[8 * WORLD_VORKATH_SPAWN_DIST][2];
    int n = 0;
    for (int d = WORLD_VORKATH_SPAWN_DIST; d >= 2 && !n; d--) {
        for (int i = 0; i < 8 * d; i++) {
            int side = i / (2 * d), t = i % (2 * d);
            int x = a->p.x + (side == 0 ? t - d : side == 1 ? d : side == 2 ? d - t : -d);
            int y = a->p.y + (side == 0 ? -d : side == 1 ? t - d : side == 2 ? d : d - t);
            if (!world_vorkath_arena_open(w, (uint32_t)x, (uint32_t)y)) continue;
            cand[n][0] = (uint16_t)x, cand[n][1] = (uint16_t)y;
            n++;
        }
    }
    if (!n) {
        v->phase = WORLD_VORKATH_PHASE_NORMAL;
        a->frozen_until = 0;
        return;
    }
    int pick = (int)encounter_rand_int(st, n);
    v->spawn_x = cand[pick][0];
    v->spawn_y = cand[pick][1];
    v->spawn_in_flight = 1;
    v->spawn_land_tick = w->tick + WORLD_VORKATH_SPAWN_DELAY;
}

__attribute__((cold, noinline)) static void world_vorkath_tick(World* w) {
    if (!w->combat.vorkath) return;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        WorldVorkathInstance* v = &w->combat.vorkath[k];
        if (!v->active) continue;
        WorldAgent* a = &w->agents[k];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_vorkath_in_arena(a)) {
            world_vorkath_leave(w, k);
            continue;
        }
        if (v->state == WORLD_VORKATH_WAKING && w->tick >= v->wake_tick) {
            world_vorkath_wake_finish(w, k, v);
        } else if (v->state == WORLD_VORKATH_RESPAWNING && w->tick >= v->wake_tick) {
            v->boss_npc = world_vorkath_spawn_sleeping(w, k);
            v->state = WORLD_VORKATH_ASLEEP;
            v->phase = WORLD_VORKATH_PHASE_NORMAL;
        }
        if (v->fb_active && w->tick >= v->fb_tick) {
            v->fb_active = 0;
            int d = world_cheb(a->p.x, a->p.y, (int)v->fb_x, (int)v->fb_y);
            if (d <= 1 && v->boss_npc != WORLD_NONE32 && v->state == WORLD_VORKATH_AWAKE) {
                uint32_t st = world_combat_seed(w, k, WORLD_RNG_VORKATH + 1);
                int max = d == 0 ? WORLD_VORKATH_FIREBALL_MAX : WORLD_VORKATH_FIREBALL_ADJ_MAX;
                int dmg = 1 + (int)encounter_rand_int(&st, max);
                int hp = a->p.current[OSRS_SKILL_HITPOINTS];
                if (dmg > hp) dmg = hp;
                world_npc_hit_in(a, v->boss_npc, w->tick, dmg, ATTACK_STYLE_NONE, 0);
            }
        }
        for (uint8_t p = 0; p < v->pool_n;) {
            if (w->tick >= v->pools[p].expire_tick) v->pools[p] = v->pools[--v->pool_n];
            else p++;
        }
        for (uint8_t s = 0; s < v->strike_n;) {
            if (w->tick < v->strikes[s].tick) { s++; continue; }
            WorldVorkathStrike st_hit = v->strikes[s];
            v->strikes[s] = v->strikes[--v->strike_n];
            if (a->p.x == (int)st_hit.x && a->p.y == (int)st_hit.y && v->boss_npc != WORLD_NONE32 && v->state == WORLD_VORKATH_AWAKE) {
                uint32_t st = world_combat_seed(w, k, WORLD_RNG_VORKATH + 2 + s);
                int dmg = WORLD_VORKATH_STRIKE_MIN + (int)encounter_rand_int(&st, WORLD_VORKATH_STRIKE_MAX - WORLD_VORKATH_STRIKE_MIN + 1);
                int hp = a->p.current[OSRS_SKILL_HITPOINTS];
                if (dmg > hp) dmg = hp;
                world_npc_hit_in(a, v->boss_npc, w->tick, dmg, ATTACK_STYLE_NONE, 0);
            }
        }
        if (v->phase == WORLD_VORKATH_PHASE_ACID && v->state == WORLD_VORKATH_AWAKE) {
            if (v->strikes_left > 0) {
                if (v->strike_n < WORLD_VORKATH_STRIKES)
                    v->strikes[v->strike_n++] = (WorldVorkathStrike){w->tick + WORLD_VORKATH_STRIKE_DELAY, (uint16_t)a->p.x, (uint16_t)a->p.y};
                v->strikes_left--;
            }
            if (v->strikes_left == 0) {
                v->phase = WORLD_VORKATH_PHASE_NORMAL;
                if (v->boss_npc != WORLD_NONE32)
                    w->combat.npc[v->boss_npc].action_clock = w->tick + OSRS_NPC_DEFS[w->combat.npc[v->boss_npc].def].attack_speed;
            }
        }
        if (v->phase == WORLD_VORKATH_PHASE_SPAWN && v->state == WORLD_VORKATH_AWAKE) {
            if (a->frozen_until < w->tick + 2u) a->frozen_until = w->tick + 2u;
            a->c.q->freezer = 0;
            if (v->spawn_in_flight && w->tick >= v->spawn_land_tick) {
                v->spawn_in_flight = 0;
                uint32_t sn = world_boss_spawn_npc_ex(w, k, WBOSS_VORKATH, WORLD_NPC_ZOMBIFIED_SPAWN,
                                                      v->spawn_x, v->spawn_y, 0,
                                                      0, 0, WBOSS_SPAWN_INSTANCED | WBOSS_SPAWN_USE_DEF);
                w->owned[sn - w->s->npc_spawn_count].move = OSRS_WORLD_MOVE_PASSTHRU;
                v->spawn_npc = sn;
            }
        }
    }
}

__attribute__((cold, noinline)) static void world_vorkath_fight(World* w, uint32_t i) {
    uint32_t agent = world_npc_owner(w, i);
    if (agent == WORLD_NO_AGENT || !w->combat.vorkath) return;
    WorldVorkathInstance* v = &w->combat.vorkath[agent];
    if (!v->active || v->state != WORLD_VORKATH_AWAKE || i != v->boss_npc) return;
    WorldNpcCombat* c = &w->combat.npc[i];
    if (v->phase != WORLD_VORKATH_PHASE_NORMAL || w->tick < c->action_clock) return;
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    WorldAgent* a = &w->agents[agent];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_vorkath_in_arena(a)) return;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_VORKATH + 16);
    if (v->attack_count >= 6) {
        v->attack_count = 0;
        uint8_t sp = v->next_special;
        v->next_special ^= 1;
        if (sp == 0) world_vorkath_start_acid(w, agent, v, &st);
        else world_vorkath_start_spawn(w, agent, v, &st);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, w->tick + WORLD_VORKATH_STRIKE_DELAY, WORLD_CUE_SPECIAL);
        c->action_clock = w->tick + d->attack_speed;
        return;
    }
    v->attack_count++;
    int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    int adj = dist <= 1;
    int roll = (int)encounter_rand_int(&st, adj ? 13 : 11);
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    world_charge_combat(w, agent);
    WorldWorn worn = world_worn(a);
    uint32_t land = w->tick + 1;
    uint8_t atk_cue;
    if (adj && roll < 2) {
        atk_cue = WORLD_CUE_MELEE;
        v->last_attack = WORLD_VORKATH_ATK_MELEE;
        int att = osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
        int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, MELEE_STYLE_SLASH), WORLD_VORKATH_MELEE_MAX, &st);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MELEE).frozen_damage;
        if (dmg > hp) dmg = hp;
        world_npc_hit_in(a, i, land, dmg, ATTACK_STYLE_MELEE, 0);
    } else {
        int r = adj ? roll - 2 : roll;
        int magic_w = adj ? 4 : 3;
        int range_w = adj ? 3 : 4;
        if (r < magic_w) {
            atk_cue = WORLD_CUE_MAGIC;
            v->last_attack = WORLD_VORKATH_ATK_MAGIC;
            int att = osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic);
            int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0), WORLD_VORKATH_MAGIC_MAX, &st);
            dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MAGIC).frozen_damage;
            if (dmg > hp) dmg = hp;
            land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
            world_npc_hit_in_cue(a, i, land, dmg, ATTACK_STYLE_MAGIC, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
        } else if (r < magic_w + range_w) {
            atk_cue = WORLD_CUE_RANGED;
            v->last_attack = WORLD_VORKATH_ATK_RANGED;
            int att = osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
            int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_RANGED, 0), WORLD_VORKATH_RANGED_MAX, &st);
            dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_RANGED).frozen_damage;
            if (dmg > hp) dmg = hp;
            land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_RANGED);
            world_npc_hit_in_cue(a, i, land, dmg, ATTACK_STYLE_RANGED, 0, land > w->tick ? WORLD_CUE_RANGED : WORLD_CUE_NONE);
        } else if (r < magic_w + range_w + 3) {
            int kind = r - (magic_w + range_w);
            int coloured = kind > 0;
            atk_cue = coloured ? WORLD_CUE_SPECIAL : WORLD_CUE_MAGIC;
            v->last_attack = (uint8_t)(kind == 0 ? WORLD_VORKATH_ATK_DRAGONFIRE : kind == 1 ? WORLD_VORKATH_ATK_VENOM : WORLD_VORKATH_ATK_PINK);
            int acc = 0;
            int att = osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic);
            (void)encounter_npc_roll_attack_ex(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0), 1, 0, &st, &acc);
            int max = world_vorkath_dragonfire_max(a, w->tick, !acc, coloured);
            int dmg = max ? (int)encounter_rand_int(&st, max + 1) : 0;
            if (dmg > hp) dmg = hp;
            land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
            world_npc_hit_in_cue(a, i, land, dmg, ATTACK_STYLE_MAGIC, 0, land > w->tick ? atk_cue : WORLD_CUE_NONE);
            if (kind == 1) v->venom_tick = land;
            else if (kind == 2) v->pink_tick = land;
        } else {
            atk_cue = WORLD_CUE_SPECIAL;
            v->last_attack = WORLD_VORKATH_ATK_FIREBALL;
            v->fb_active = 1;
            v->fb_tick = w->tick + WORLD_VORKATH_FIREBALL_DELAY;
            v->fb_x = (uint16_t)a->p.x;
            v->fb_y = (uint16_t)a->p.y;
            land = v->fb_tick;
        }
    }
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
    c->action_clock = w->tick + d->attack_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
}

__attribute__((cold, noinline)) static void world_vorkath_spawn_turn(World* w, uint32_t i) {
    uint32_t agent = world_npc_owner(w, i);
    if (agent == WORLD_NO_AGENT || !w->combat.vorkath || !w->combat.vorkath[agent].active) {
        world_boss_despawn_npc(w, i, 1);
        return;
    }
    WorldVorkathInstance* v = &w->combat.vorkath[agent];
    WorldAgent* a = &w->agents[agent];
    WorldNpc* n = &w->npcs[i];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_vorkath_in_arena(a)) {
        world_vorkath_leave(w, agent);
        return;
    }
    if (world_cheb(n->x, n->y, a->p.x, a->p.y) <= 1) {
        uint16_t cur_hp = world_npc_hp(w, i);
        uint16_t base_hp = OSRS_NPC_DEFS[w->combat.npc[i].def].hp;
        int max = base_hp ? (WORLD_VORKATH_SPAWN_EXPLODE_MAX * (int)cur_hp) / (int)base_hp : 0;
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_VORKATH + 32);
        int dmg = max > 0 ? 1 + (int)encounter_rand_int(&st, max) : 0;
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        uint32_t src = v->boss_npc != WORLD_NONE32 ? v->boss_npc : i;
        if (dmg > 0) world_npc_hit_in(a, src, w->tick, dmg, ATTACK_STYLE_NONE, 0);
        v->spawn_npc = WORLD_NONE32;
        v->phase = WORLD_VORKATH_PHASE_NORMAL;
        a->frozen_until = 0;
        a->c.q->freezer = 0;
        if (v->boss_npc != WORLD_NONE32)
            w->combat.npc[v->boss_npc].action_clock = w->tick + OSRS_NPC_DEFS[w->combat.npc[v->boss_npc].def].attack_speed;
        world_boss_despawn_npc(w, i, 1);
        return;
    }
    world_boss_step_toward(w, i, a->p.x, a->p.y, 1, 0);
}

__attribute__((cold, noinline)) static void world_vorkath_agent_turn(World* w, uint32_t agent) {
    if (!w->combat.vorkath || !w->combat.vorkath[agent].active) return;
    WorldVorkathInstance* v = &w->combat.vorkath[agent];
    WorldAgent* a = &w->agents[agent];
    if (v->pink_tick && w->tick >= v->pink_tick) {
        v->pink_tick = 0;
        world_prayers_set(a, 0);
        a->c.prayers_on = 0;
    }
    if (v->venom_tick && w->tick >= v->venom_tick) {
        v->venom_tick = 0;
        world_toxin_venom_agent(w, agent);
    }
    if (!a->p.current[OSRS_SKILL_HITPOINTS]) return;
    for (uint8_t p = 0; p < v->pool_n; p++) {
        if (w->tick < v->pools[p].active_tick || w->tick >= v->pools[p].expire_tick) continue;
        if (a->p.x != (int)v->pools[p].x || a->p.y != (int)v->pools[p].y) continue;
        uint32_t st = world_combat_seed(w, agent, WORLD_RNG_VORKATH + 48 + p);
        int dmg = 1 + (int)encounter_rand_int(&st, WORLD_VORKATH_POOL_MAX);
        int awake = v->boss_npc != WORLD_NONE32 && v->state == WORLD_VORKATH_AWAKE;
        int dealt = world_boss_damage_agent(w, agent, dmg, awake ? v->boss_npc : WORLD_NONE32, awake);
        if (awake && dealt > 0)
            world_boss_heal_npc(w, v->boss_npc, dealt, OSRS_NPC_DEFS[w->combat.npc[v->boss_npc].def].hp);
        break;
    }
}

__attribute__((cold, noinline)) static void world_vorkath_npc_dying(World* w, uint32_t i) {
    if (!w->combat.vorkath) return;
    uint32_t owner = world_npc_owner(w, i);
    if (owner == WORLD_NO_AGENT || !w->combat.vorkath[owner].active) return;
    WorldVorkathInstance* v = &w->combat.vorkath[owner];
    if (i == v->spawn_npc) {
        v->spawn_npc = WORLD_NONE32;
        v->phase = WORLD_VORKATH_PHASE_NORMAL;
        w->agents[owner].frozen_until = 0;
        w->agents[owner].c.q->freezer = 0;
        if (v->boss_npc != WORLD_NONE32)
            w->combat.npc[v->boss_npc].action_clock = w->tick + OSRS_NPC_DEFS[w->combat.npc[v->boss_npc].def].attack_speed;
    } else if (i == v->boss_npc) {
        world_vorkath_clear_phase(w, owner, v);
    }
}

__attribute__((cold, noinline)) static void world_vorkath_npc_die(World* w, uint32_t i, uint32_t owner) {
    if (!w->combat.vorkath || owner >= w->agent_count) return;
    WorldVorkathInstance* v = &w->combat.vorkath[owner];
    if (!v->active || v->boss_npc != i) return;
    v->boss_npc = WORLD_NONE32;
    v->state = WORLD_VORKATH_RESPAWNING;
    v->wake_tick = w->tick + 1;
}

__attribute__((cold, noinline)) static int world_vorkath_on_agent_death(World* w, uint32_t agent, uint32_t* grave_tile) {
    (void)grave_tile;
    if (!world_vorkath_in_arena(&w->agents[agent])) return 0;
    world_vorkath_leave(w, agent);
    world_retrieval_store(w, agent, WORLD_RETRIEVAL_VORKATH, WORLD_VORKATH_RECLAIM_FEE);
    return 1;
}

__attribute__((cold, noinline)) static void world_vorkath_agent_logout(World* w, uint32_t agent) {
    if (!w->combat.vorkath || !w->combat.vorkath[agent].active) return;
    world_vorkath_leave(w, agent);
    const WorldAgent* a = &w->agents[agent];
    if (a->placed && world_vorkath_in_arena(a))
        world_agent_place(w, agent, WORLD_VORKATH_ICE_X, WORLD_VORKATH_ICE_OUT_Y, 0);
}

__attribute__((cold, noinline)) static uint64_t world_vorkath_hash(const World* w, uint64_t h) {
    if (!w->combat.vorkath) return h;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        const WorldVorkathInstance* v = &w->combat.vorkath[k];
        if (!v->active) continue;
        h = osrs_world_fnv(h, &k, sizeof(k));
        h = osrs_world_fnv(h, v, sizeof(*v));
    }
    return h;
}

#endif
