#ifndef OSRS_WORLD_BOSS_ZULRAH_H
#define OSRS_WORLD_BOSS_ZULRAH_H

#include "ocean/osrs/encounters/zulrah_core.h"
#include "ocean/osrs/world/world_boss_common.h"

/* Solo instanced Zulrah encounter (OSRS Wiki Zulrah, Zulrah/Strategies; canonical 4 rotations from zulrah_core.h).
   Per-agent instance state is allocated lazily on first Sacrificial boat entry (loc 10068, Regicide required) and freed in world_destroy.
   Zero memory or CPU cost when no agent is in an instance (w->combat.zulrah_n == 0). */

enum {
    WORLD_ZULRAH_ORIGIN_X = ZUL_CORE_SCENE_ORIGIN_X,
    WORLD_ZULRAH_ORIGIN_Y = ZUL_CORE_SCENE_ORIGIN_Y,
    WORLD_ZULRAH_ARENA_X0 = ZUL_CORE_SCENE_ORIGIN_X,
    WORLD_ZULRAH_ARENA_X1 = ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_ARENA_SIZE - 1,
    WORLD_ZULRAH_ARENA_Y0 = ZUL_CORE_SCENE_ORIGIN_Y,
    WORLD_ZULRAH_ARENA_Y1 = ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_ARENA_SIZE - 1,
    WORLD_ZULRAH_START_X = ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_PLAYER_START_X,
    WORLD_ZULRAH_START_Y = ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_PLAYER_START_Y,
    WORLD_ZULRAH_EXIT_X = ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_PLAYER_START_X + 1,
    WORLD_ZULRAH_EXIT_Y = ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_PLAYER_START_Y,
    WORLD_ZULRAH_DOCK_X = 2212,
    WORLD_ZULRAH_DOCK_Y = 3056,
    WORLD_ZULRAH_TELE_X = 2199,
    WORLD_ZULRAH_TELE_Y = 3056,
    WORLD_ZULRAH_ATTACK_SPEED = 3,
    WORLD_ZULRAH_MELEE_MIN = 20,
    WORLD_ZULRAH_MELEE_MAX = 30,
    WORLD_ZULRAH_FEE_KC = 50,
    WORLD_ZULRAH_RETRIEVAL_FEE = 100000,
    WORLD_RNG_ZULRAH = 0x10500,
};

typedef enum {
    WORLD_ZULRAH_POS_NORTH = ZUL_CORE_POS_NORTH,
    WORLD_ZULRAH_POS_SOUTH = ZUL_CORE_POS_SOUTH,
    WORLD_ZULRAH_POS_EAST  = ZUL_CORE_POS_EAST,
    WORLD_ZULRAH_POS_WEST  = ZUL_CORE_POS_WEST,
} WorldZulrahPos;

typedef enum {
    WORLD_ZULRAH_FORM_GREEN = ZUL_CORE_FORM_GREEN,
    WORLD_ZULRAH_FORM_RED   = ZUL_CORE_FORM_RED,
    WORLD_ZULRAH_FORM_BLUE  = ZUL_CORE_FORM_BLUE,
} WorldZulrahForm;

typedef enum {
    WORLD_ZULRAH_ALIVE = 0,
    WORLD_ZULRAH_DEAD,
} WorldZulrahState;

typedef enum {
    WORLD_ZULRAH_ATK_NONE = 0,
    WORLD_ZULRAH_ATK_RANGED,
    WORLD_ZULRAH_ATK_MAGIC,
    WORLD_ZULRAH_ATK_MELEE,
    WORLD_ZULRAH_ATK_CLOUD,
    WORLD_ZULRAH_ATK_SNAKELING,
} WorldZulrahAttack;

typedef struct {
    uint16_t x, y;
    uint8_t active, ticks_remaining;
} WorldZulrahCloud;

typedef struct {
    uint16_t x, y;
    uint8_t delay, pad;
} WorldZulrahPendingCloud;

struct WorldZulrahInstance {
    uint32_t boss_npc, exit_npc, venom_tick;
    uint32_t snakeling_npc[ZUL_CORE_MAX_SNAKELINGS];
    uint8_t snakeling_lifespan[ZUL_CORE_MAX_SNAKELINGS];
    uint8_t snakeling_cd[ZUL_CORE_MAX_SNAKELINGS];
    uint16_t melee_x, melee_y, melee_x2, melee_y2;
    uint8_t active, state, rotation, phase_index, form, pos;
    uint8_t action_index, action_progress, action_timer, jad_is_magic_next;
    uint8_t phase_timer, surface_timer, is_diving, melee_pending, melee_stare_timer;
    uint8_t last_attack, jad_attacks, jad_last_magic, pad;
    WorldZulrahCloud clouds[ZUL_CORE_MAX_CLOUDS];
    WorldZulrahPendingCloud pending_clouds[ZUL_CORE_MAX_PENDING_CLOUDS];
    uint32_t kc;
};

#define WORLD_ZULRAH_ROT_LEN ZUL_CORE_ROT_LENGTHS

static const uint16_t WORLD_ZULRAH_POSITIONS[ZUL_CORE_NUM_POSITIONS][2] = {
    {ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_POSITIONS[0][0], ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_POSITIONS[0][1]},
    {ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_POSITIONS[1][0], ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_POSITIONS[1][1]},
    {ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_POSITIONS[2][0], ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_POSITIONS[2][1]},
    {ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_POSITIONS[3][0], ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_POSITIONS[3][1]},
};

static const uint16_t WORLD_ZULRAH_FORM_NPC[3] = {
    WORLD_NPC_ZULRAH_GREEN,
    WORLD_NPC_ZULRAH_RED,
    WORLD_NPC_ZULRAH_BLUE,
};

static inline int world_zulrah_in_arena(const WorldAgent* a) {
    return a->plane == 0 && a->p.x >= WORLD_ZULRAH_ARENA_X0 && a->p.x <= WORLD_ZULRAH_ARENA_X1 &&
           a->p.y >= WORLD_ZULRAH_ARENA_Y0 && a->p.y <= WORLD_ZULRAH_ARENA_Y1;
}

static inline int world_zulrah_regicide_done(const WorldAgent* a) {
    return osrs_quest_status(a->quest, OSRS_QUEST_REGICIDE) == OSRS_QUEST_DONE;
}

static inline int world_zulrah_tile_open(const World* w, uint32_t x, uint32_t y) {
    if (x < WORLD_ZULRAH_ARENA_X0 || x > WORLD_ZULRAH_ARENA_X1 || y < WORLD_ZULRAH_ARENA_Y0 || y > WORLD_ZULRAH_ARENA_Y1) return 0;
    return !(world_flags(w, x, y, 0) & OSRS_WORLD_FLOOR_BLOCKED) && world_step_mask(w, x, y, 0) != 0;
}

static inline int world_zulrah_cloud_fits(const World* w, int x, int y) {
    for (int dx = 0; dx < ZUL_CORE_CLOUD_SIZE; dx++)
        for (int dy = 0; dy < ZUL_CORE_CLOUD_SIZE; dy++)
            if (!world_zulrah_tile_open(w, (uint32_t)(x + dx), (uint32_t)(y + dy))) return 0;
    return 1;
}

static inline int world_zulrah_cloud_hits_safe(int x, int y, uint8_t stand, uint8_t stall) {
    int lx = x - ZUL_CORE_SCENE_ORIGIN_X, ly = y - ZUL_CORE_SCENE_ORIGIN_Y;
    if (stand < ZUL_CORE_NUM_STAND_LOCATIONS &&
        zul_core_cloud_overlaps_safe_center(lx, ly, ZUL_CORE_STAND_COORDS[stand][0], ZUL_CORE_STAND_COORDS[stand][1]))
        return 1;
    if (stall < ZUL_CORE_NUM_STAND_LOCATIONS &&
        zul_core_cloud_overlaps_safe_center(lx, ly, ZUL_CORE_STAND_COORDS[stall][0], ZUL_CORE_STAND_COORDS[stall][1]))
        return 1;
    return 0;
}

static inline int world_zulrah_action_interval(uint8_t type) {
    switch ((ZulCoreActionType)type) {
        case ZUL_CORE_ACT_RANGED:
        case ZUL_CORE_ACT_MAGIC_RANGED:
        case ZUL_CORE_ACT_JAD_RM:
        case ZUL_CORE_ACT_JAD_MR: return WORLD_ZULRAH_ATTACK_SPEED;
        case ZUL_CORE_ACT_MELEE: return ZUL_CORE_MELEE_INTERVAL;
        case ZUL_CORE_ACT_CLOUDS:
        case ZUL_CORE_ACT_SNAKELINGS:
        case ZUL_CORE_ACT_SNAKECLOUD_ALT:
        case ZUL_CORE_ACT_CLOUDSNAKE_ALT: return ZUL_CORE_SPAWN_INTERVAL;
        default: world_abort("zulrah unknown action type");
    }
    return 1;
}

static inline void world_zulrah_init_slots(WorldZulrahInstance* z) {
    z->boss_npc = z->exit_npc = WORLD_NONE32;
    for (int s = 0; s < ZUL_CORE_MAX_SNAKELINGS; s++) z->snakeling_npc[s] = WORLD_NONE32;
}

static inline WorldZulrahInstance* world_zulrah_ensure(World* w, uint32_t agent) {
    if (!w->combat.zulrah) {
        uint32_t n = w->agent_count ? w->agent_count : 1;
        w->combat.zulrah = (WorldZulrahInstance*)calloc(n, sizeof(WorldZulrahInstance));
        if (!w->combat.zulrah) world_abort("world zulrah allocation failed");
        for (uint32_t a = 0; a < n; a++) world_zulrah_init_slots(&w->combat.zulrah[a]);
    }
    return &w->combat.zulrah[agent];
}

static inline void world_zulrah_clear_encounter(WorldZulrahInstance* z) {
    uint32_t kc = z->kc;
    memset(z, 0, sizeof(*z));
    world_zulrah_init_slots(z);
    z->kc = kc;
}

static inline void world_zulrah_forget_snakeling(WorldZulrahInstance* z, int slot) {
    z->snakeling_npc[slot] = WORLD_NONE32;
    z->snakeling_lifespan[slot] = 0;
    z->snakeling_cd[slot] = 0;
}

static inline void world_zulrah_clear_adds(World* w, WorldZulrahInstance* z) {
    for (int s = 0; s < ZUL_CORE_MAX_SNAKELINGS; s++) {
        if (z->snakeling_npc[s] != WORLD_NONE32) {
            uint32_t sn = z->snakeling_npc[s];
            world_zulrah_forget_snakeling(z, s);
            if (world_npc_active(w, sn)) world_boss_despawn_npc(w, sn, 1);
        }
    }
    memset(z->clouds, 0, sizeof(z->clouds));
    memset(z->pending_clouds, 0, sizeof(z->pending_clouds));
    z->melee_pending = 0;
    z->melee_stare_timer = 0;
    z->venom_tick = 0;
}

static inline void world_zulrah_enter_phase(World* w, uint32_t agent, WorldZulrahInstance* z, int initial) {
    const ZulCorePhase* ph = &ZUL_CORE_ROTATIONS[z->rotation][z->phase_index];
    z->form = ph->form;
    z->pos = ph->position;
    z->is_diving = 0;
    uint16_t npc_id = WORLD_ZULRAH_FORM_NPC[ph->form];
    uint16_t px = WORLD_ZULRAH_POSITIONS[ph->position][0];
    uint16_t py = WORLD_ZULRAH_POSITIONS[ph->position][1];
    uint32_t i = z->boss_npc;
    uint32_t k = i - w->s->npc_spawn_count;
    w->owned[k].npc = npc_id;
    w->owned[k].move = OSRS_WORLD_MOVE_NOMOVE;
    WorldNpcCombat* c = &w->combat.npc[i];
    uint16_t def = (uint16_t)osrs_npc_def_index(npc_id);
    c->def = def;
    c->flags = (uint8_t)(world_npc_combat_flags(&OSRS_NPC_DEFS[def]) & ~WORLD_NPC_HUNTS);
    c->target = agent;
    c->aggr_agent = WORLD_NO_AGENT;
    world_npc_show(w, i, npc_id);
    WorldNpc* n = &w->npcs[i];
    if (n->x != px || n->y != py) world_boss_move_npc(w, i, px, py, 1);
    n->mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, i);
    int surface = initial ? ZUL_CORE_SURFACE_TICKS_INITIAL : ZUL_CORE_SURFACE_TICKS;
    z->surface_timer = (uint8_t)surface;
    z->phase_timer = ph->phase_ticks;
    int action_ticks = 0;
    for (int j = 0; j < ZUL_CORE_MAX_PHASE_ACTIONS && ph->actions[j].type != ZUL_CORE_ACT_END; j++)
        action_ticks += (int)ph->actions[j].count * world_zulrah_action_interval(ph->actions[j].type);
    int avail = (int)ph->phase_ticks - surface - ZUL_CORE_DIVE_PHASE_TICKS - action_ticks;
    z->action_index = 0;
    z->action_progress = 0;
    z->action_timer = (uint8_t)(avail > 1 ? avail : 1);
    uint8_t first = ph->actions[0].type;
    if (zul_core_is_jad_action(first)) z->jad_is_magic_next = (uint8_t)zul_core_jad_starts_magic(first);
}

__attribute__((cold, noinline)) static void world_zulrah_enter(World* w, uint32_t agent) {
    WorldZulrahInstance* z = world_zulrah_ensure(w, agent);
    if (z->active) return;
    world_zulrah_clear_encounter(z);
    z->active = 1;
    z->state = WORLD_ZULRAH_ALIVE;
    z->rotation = (uint8_t)world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_ZULRAH), ZUL_CORE_NUM_ROTATIONS);
    z->phase_index = 0;
    z->boss_npc = world_boss_spawn_npc_ex(
        w, agent, WBOSS_ZULRAH, WORLD_NPC_ZULRAH_GREEN,
        WORLD_ZULRAH_POSITIONS[WORLD_ZULRAH_POS_NORTH][0],
        WORLD_ZULRAH_POSITIONS[WORLD_ZULRAH_POS_NORTH][1],
        0, 0, 0, WBOSS_SPAWN_INSTANCED | WBOSS_SPAWN_USE_DEF);
    world_zulrah_enter_phase(w, agent, z, 1);
    w->combat.zulrah_n++;
}

__attribute__((cold, noinline)) static void world_zulrah_leave(World* w, uint32_t agent) {
    if (!w->combat.zulrah || !w->combat.zulrah[agent].active) return;
    WorldZulrahInstance* z = &w->combat.zulrah[agent];
    world_zulrah_clear_adds(w, z);
    world_boss_clear_instance_npc(w, &z->boss_npc);
    world_boss_clear_instance_npc(w, &z->exit_npc);
    world_boss_clear_instance_drops(w, agent, WORLD_ZULRAH_ARENA_X0, WORLD_ZULRAH_ARENA_X1,
                                    WORLD_ZULRAH_ARENA_Y0, WORLD_ZULRAH_ARENA_Y1);
    world_zulrah_clear_encounter(z);
    w->combat.zulrah_n--;
}

__attribute__((cold, noinline)) static void world_zulrah_script(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (t->kind == WORLD_TARGET_HELD && t->type == WORLD_OBJ_ZUL_ANDRA_TELEPORT) {
        if (world_teleblocked(a, w->tick)) {
            w_message(w, agent, WORLD_MSG_CANT_NOW);
            return;
        }
        if (t->handle < OSRS_INVENTORY_SIZE && a->inv.obj[t->handle] == WORLD_OBJ_ZUL_ANDRA_TELEPORT && a->inv.count[t->handle] > 0) {
            if (--a->inv.count[t->handle] == 0) a->inv.obj[t->handle] = OSRS_OBJ_NONE;
            a->inv.rev = osrs_rev_next(a->inv.rev);
        } else if (!w_inv_del(w, agent, WORLD_OBJ_ZUL_ANDRA_TELEPORT, 1)) {
            return;
        }
        world_zulrah_leave(w, agent);
        w_teleport(w, agent, osrs_world_pack_tile(WORLD_ZULRAH_TELE_X, WORLD_ZULRAH_TELE_Y, 0));
        return;
    }
    if (t->kind == WORLD_TARGET_NPC && t->type == WORLD_NPC_ZULRAH_PRIESTESS) {
        if (w->combat.zulrah && w->combat.zulrah[agent].active && t->handle == w->combat.zulrah[agent].exit_npc) {
            world_zulrah_leave(w, agent);
            w_teleport(w, agent, osrs_world_pack_tile(WORLD_ZULRAH_DOCK_X, WORLD_ZULRAH_DOCK_Y, 0));
            return;
        }
        if (t->op == 3) {
            world_retrieval_reclaim(w, agent, WORLD_RETRIEVAL_ZULRAH);
            return;
        }
    } else if (t->kind != WORLD_TARGET_LOC || w->s->loc_def_cache_id[t->type] != WORLD_LOC_ZULRAH_BOAT) {
        return;
    }
    if (!world_zulrah_regicide_done(a)) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return;
    }
    w_teleport(w, agent, osrs_world_pack_tile(WORLD_ZULRAH_START_X, WORLD_ZULRAH_START_Y, 0));
    world_zulrah_enter(w, agent);
}

__attribute__((cold, noinline)) static int world_zulrah_is_diving(const World* w, uint32_t i) {
    if (!w->combat.zulrah) return 0;
    uint32_t owner = world_npc_owner(w, i);
    if (owner == WORLD_NO_AGENT) return 0;
    const WorldZulrahInstance* z = &w->combat.zulrah[owner];
    return z->active && i == z->boss_npc && z->is_diving;
}

/** OSRS Zulrah 50-damage hard cap: any hit exceeding 50 is rerolled uniformly in 45..50 (zulrah_core.h). */
__attribute__((cold, noinline)) static int world_zulrah_damage_mod(const World* w, uint32_t i, int damage, int hit_idx) {
    if (!damage || !w->combat.zulrah) return damage;
    uint32_t owner = world_npc_owner(w, i);
    if (owner == WORLD_NO_AGENT) return damage;
    const WorldZulrahInstance* z = &w->combat.zulrah[owner];
    if (!z->active || i != z->boss_npc) return damage;
    if (z->is_diving) return 0;
    if (damage <= ZUL_CORE_DAMAGE_CAP) return damage;
    uint64_t r = world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, (uint32_t)(WORLD_RNG_ZULRAH + 60 + hit_idx));
    return zul_core_cap_damage(damage, (uint32_t)r);
}

/** Walkable island tile for private Zulrah loot (Zulrah sits in water; OSRS spawns loot on the shrine under the player). */
__attribute__((cold, noinline)) static uint32_t world_zulrah_drop_tile(const World* w, uint32_t i, uint32_t hero) {
    (void)i;
    const WorldAgent* a = &w->agents[hero];
    if (world_zulrah_tile_open(w, (uint32_t)a->p.x, (uint32_t)a->p.y))
        return osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, 0);
    return osrs_world_pack_tile(WORLD_ZULRAH_START_X, WORLD_ZULRAH_START_Y, 0);
}

static inline void world_zulrah_attack_proj(World* w, uint32_t agent, WorldZulrahInstance* z, int is_magic, uint32_t* st) {
    uint32_t i = z->boss_npc;
    const WorldNpc* n = &w->npcs[i];
    WorldAgent* a = &w->agents[agent];
    uint16_t def = (uint16_t)osrs_npc_def_index(is_magic ? WORLD_NPC_ZULRAH_BLUE : WORLD_NPC_ZULRAH_GREEN);
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[def];
    int max_hit = OSRS_NPC_DEFS[def].max_hit;
    world_charge_combat(w, agent);
    WorldWorn worn = world_worn(a);
    int style = is_magic ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
    int att = is_magic ? osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic)
                       : osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
    int def_roll = world_player_def_roll(a, &worn, style, 0);
    int did_hit = 0;
    int dmg = encounter_npc_roll_attack_ex(att, def_roll, max_hit, 0, st, &did_hit);
    dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), (AttackStyle)style).frozen_damage;
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;
    int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(
        dist, 0, is_magic ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : ENCOUNTER_PROJECTILE_DELAY_RANGED);
    uint8_t atk_cue = world_style_cue(style);
    world_npc_hit_in_cue(a, i, land, dmg, style, 0, land > w->tick ? atk_cue : WORLD_CUE_NONE);
    if ((is_magic || did_hit) && encounter_rand_int(st, 4) == 0 && !z->venom_tick) z->venom_tick = land;
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
    z->last_attack = is_magic ? WORLD_ZULRAH_ATK_MAGIC : WORLD_ZULRAH_ATK_RANGED;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
}

static inline int world_zulrah_pick_cloud(const World* w, const WorldZulrahInstance* z, uint8_t stand, uint8_t stall, uint32_t* st, uint16_t* ox, uint16_t* oy) {
    for (int tries = 0; tries < 100; tries++) {
        int x = WORLD_ZULRAH_ORIGIN_X + ZUL_CORE_PLATFORM_MIN +
                (int)encounter_rand_int(st, ZUL_CORE_PLATFORM_MAX - ZUL_CORE_PLATFORM_MIN + 1);
        int y = WORLD_ZULRAH_ORIGIN_Y + ZUL_CORE_PLATFORM_MIN +
                (int)encounter_rand_int(st, ZUL_CORE_PLATFORM_MAX - ZUL_CORE_PLATFORM_MIN + 1);
        if (!world_zulrah_cloud_fits(w, x, y)) continue;
        if (world_zulrah_cloud_hits_safe(x, y, stand, stall)) continue;
        int overlap = 0;
        for (int j = 0; j < ZUL_CORE_MAX_CLOUDS && !overlap; j++)
            if (z->clouds[j].active && abs((int)z->clouds[j].x - x) < ZUL_CORE_CLOUD_SIZE && abs((int)z->clouds[j].y - y) < ZUL_CORE_CLOUD_SIZE)
                overlap = 1;
        for (int j = 0; j < ZUL_CORE_MAX_PENDING_CLOUDS && !overlap; j++)
            if (z->pending_clouds[j].delay > 0 && abs((int)z->pending_clouds[j].x - x) < ZUL_CORE_CLOUD_SIZE &&
                abs((int)z->pending_clouds[j].y - y) < ZUL_CORE_CLOUD_SIZE)
                overlap = 1;
        if (overlap) continue;
        *ox = (uint16_t)x;
        *oy = (uint16_t)y;
        return 1;
    }
    return 0;
}

static inline void world_zulrah_queue_cloud(WorldZulrahInstance* z, uint16_t x, uint16_t y, uint8_t delay) {
    for (int i = 0; i < ZUL_CORE_MAX_PENDING_CLOUDS; i++) {
        if (z->pending_clouds[i].delay == 0) {
            z->pending_clouds[i].x = x;
            z->pending_clouds[i].y = y;
            z->pending_clouds[i].delay = delay;
            return;
        }
    }
}

static inline void world_zulrah_spawn_clouds(const World* w, WorldZulrahInstance* z, uint32_t* st) {
    const ZulCorePhase* ph = &ZUL_CORE_ROTATIONS[z->rotation][z->phase_index];
    uint16_t x, y;
    if (world_zulrah_pick_cloud(w, z, ph->stand, ph->stall, st, &x, &y))
        world_zulrah_queue_cloud(z, x, y, ZUL_CORE_CLOUD_FLIGHT_1);
    if (world_zulrah_pick_cloud(w, z, ph->stand, ph->stall, st, &x, &y))
        world_zulrah_queue_cloud(z, x, y, ZUL_CORE_CLOUD_FLIGHT_2);
    z->last_attack = WORLD_ZULRAH_ATK_CLOUD;
}

static inline void world_zulrah_spawn_snakeling(World* w, uint32_t agent, WorldZulrahInstance* z, uint32_t* st) {
    int slot = -1;
    for (int s = 0; s < ZUL_CORE_MAX_SNAKELINGS; s++)
        if (z->snakeling_npc[s] == WORLD_NONE32) { slot = s; break; }
    if (slot < 0) return;
    int order[ZUL_CORE_NUM_SNAKELING_POSITIONS] = {0, 1, 2, 3, 4};
    encounter_shuffle(order, ZUL_CORE_NUM_SNAKELING_POSITIONS, st);
    const WorldAgent* a = &w->agents[agent];
    uint16_t sx = (uint16_t)a->p.x, sy = (uint16_t)a->p.y;
    for (int k = 0; k < ZUL_CORE_NUM_SNAKELING_POSITIONS; k++) {
        uint16_t cx = (uint16_t)(ZUL_CORE_SCENE_ORIGIN_X + ZUL_CORE_SNAKELING_POSITIONS[order[k]][0]);
        uint16_t cy = (uint16_t)(ZUL_CORE_SCENE_ORIGIN_Y + ZUL_CORE_SNAKELING_POSITIONS[order[k]][1]);
        if (world_zulrah_tile_open(w, cx, cy) && !(cx == (uint16_t)a->p.x && cy == (uint16_t)a->p.y)) {
            sx = cx;
            sy = cy;
            break;
        }
    }
    int is_magic = (int)encounter_rand_int(st, 2);
    uint16_t nid = is_magic ? WORLD_NPC_SNAKELING_MAGIC : WORLD_NPC_SNAKELING_MELEE;
    uint32_t sn = world_boss_spawn_npc_ex(
        w, agent, WBOSS_ZULRAH, nid, sx, sy, 0, 0, 0,
        WBOSS_SPAWN_INSTANCED | WBOSS_SPAWN_USE_DEF);
    w->owned[sn - w->s->npc_spawn_count].move = OSRS_WORLD_MOVE_PASSTHRU;
    z->snakeling_npc[slot] = sn;
    z->snakeling_lifespan[slot] = ZUL_CORE_SNAKELING_LIFESPAN;
    z->snakeling_cd[slot] = ZUL_CORE_SNAKELING_SPEED;
    z->last_attack = WORLD_ZULRAH_ATK_SNAKELING;
}

static inline void world_zulrah_start_melee(const World* w, uint32_t agent, WorldZulrahInstance* z) {
    const WorldAgent* a = &w->agents[agent];
    const WorldNpc* n = &w->npcs[z->boss_npc];
    int px = a->p.x, py = a->p.y;
    int cx = (int)n->x + 2, cy = (int)n->y + 2;
    int sx = px, sy = py;
    if (abs(px - cx) >= abs(py - cy)) sy = py + (py >= cy ? -1 : 1);
    else sx = px + (px >= cx ? -1 : 1);
    if (!world_zulrah_tile_open(w, (uint32_t)sx, (uint32_t)sy)) {
        if (abs(px - cx) >= abs(py - cy)) sy = py + (py >= cy ? 1 : -1);
        else sx = px + (px >= cx ? 1 : -1);
    }
    if (!world_zulrah_tile_open(w, (uint32_t)sx, (uint32_t)sy)) sx = px, sy = py;
    z->melee_x = (uint16_t)px;
    z->melee_y = (uint16_t)py;
    z->melee_x2 = (uint16_t)sx;
    z->melee_y2 = (uint16_t)sy;
    z->melee_pending = 1;
    z->melee_stare_timer = ZUL_CORE_MELEE_STARE_TICKS;
    z->last_attack = WORLD_ZULRAH_ATK_MELEE;
}

static inline void world_zulrah_fire_action(World* w, uint32_t agent, WorldZulrahInstance* z, uint8_t type, uint32_t* st) {
    switch ((ZulCoreActionType)type) {
        case ZUL_CORE_ACT_RANGED: world_zulrah_attack_proj(w, agent, z, 0, st); break;
        case ZUL_CORE_ACT_MAGIC_RANGED: world_zulrah_attack_proj(w, agent, z, encounter_rand_int(st, 4) < 3, st); break;
        case ZUL_CORE_ACT_MELEE:
            world_zulrah_start_melee(w, agent, z);
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | z->boss_npc, agent, WORLD_SWING_NPC, 0, 0,
                                           w->tick + ZUL_CORE_MELEE_STARE_TICKS, WORLD_CUE_MELEE);
            break;
        case ZUL_CORE_ACT_JAD_RM:
        case ZUL_CORE_ACT_JAD_MR: {
            uint8_t is_mag = z->jad_is_magic_next;
            world_zulrah_attack_proj(w, agent, z, is_mag, st);
            z->jad_attacks++;
            z->jad_last_magic = is_mag;
            z->jad_is_magic_next = (uint8_t)zul_core_jad_next_is_magic(is_mag);
            break;
        }
        case ZUL_CORE_ACT_CLOUDS: world_zulrah_spawn_clouds(w, z, st); break;
        case ZUL_CORE_ACT_SNAKELINGS: world_zulrah_spawn_snakeling(w, agent, z, st); break;
        case ZUL_CORE_ACT_SNAKECLOUD_ALT:
            if ((z->action_progress & 1u) == 0) world_zulrah_spawn_snakeling(w, agent, z, st);
            else world_zulrah_spawn_clouds(w, z, st);
            break;
        case ZUL_CORE_ACT_CLOUDSNAKE_ALT:
            if ((z->action_progress & 1u) == 0) world_zulrah_spawn_clouds(w, z, st);
            else world_zulrah_spawn_snakeling(w, agent, z, st);
            break;
        default: break;
    }
}

__attribute__((cold, noinline)) static void world_zulrah_tick(World* w) {
    if (!w->combat.zulrah) return;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        WorldZulrahInstance* z = &w->combat.zulrah[k];
        if (!z->active) continue;
        WorldAgent* a = &w->agents[k];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_zulrah_in_arena(a)) {
            world_zulrah_leave(w, k);
            continue;
        }
        if (z->state != WORLD_ZULRAH_ALIVE || z->boss_npc == WORLD_NONE32) continue;
        if (w->npcs[z->boss_npc].mode == WORLD_NPC_DYING) continue;

        /* Resolve pending melee tail swipe after stare ticks: 5-tick stun via w_delay (no freeze immunity, interrupts actions). */
        if (z->melee_pending) {
            if (--z->melee_stare_timer == 0) {
                z->melee_pending = 0;
                int safespot = (a->p.y == WORLD_ZULRAH_ORIGIN_Y + 11) &&
                               (a->p.x == WORLD_ZULRAH_ORIGIN_X + 7 || a->p.x == WORLD_ZULRAH_ORIGIN_X + 17);
                int hit_zone = ((a->p.x == (int)z->melee_x && a->p.y == (int)z->melee_y) ||
                                (a->p.x == (int)z->melee_x2 && a->p.y == (int)z->melee_y2));
                if (hit_zone && !safespot) {
                    uint32_t st = world_combat_seed(w, k, WORLD_RNG_ZULRAH + 2);
                    int dmg = WORLD_ZULRAH_MELEE_MIN + (int)encounter_rand_int(&st, WORLD_ZULRAH_MELEE_MAX - WORLD_ZULRAH_MELEE_MIN + 1);
                    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
                    if (dmg > hp) dmg = hp;
                    world_npc_hit_in(a, z->boss_npc, w->tick, dmg, ATTACK_STYLE_MELEE, 0);
                    a->ix.kind = WORLD_TARGET_NONE;
                    a->route_n = a->route_i = 0;
                    w_delay(w, k, ZUL_CORE_MELEE_STUN_TICKS - 1, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
                }
            }
        }

        /* Tick pending venom clouds into active 3x3 clouds. */
        for (int p = 0; p < ZUL_CORE_MAX_PENDING_CLOUDS; p++) {
            if (z->pending_clouds[p].delay == 0) continue;
            if (--z->pending_clouds[p].delay == 0) {
                for (int c = 0; c < ZUL_CORE_MAX_CLOUDS; c++) {
                    if (!z->clouds[c].active) {
                        z->clouds[c].x = z->pending_clouds[p].x;
                        z->clouds[c].y = z->pending_clouds[p].y;
                        z->clouds[c].active = 1;
                        z->clouds[c].ticks_remaining = ZUL_CORE_CLOUD_DURATION;
                        break;
                    }
                }
            }
        }

        /* Advance Zulrah phase state machine. */
        if (z->phase_timer > 0) z->phase_timer--;
        if (z->phase_timer == 0) {
            z->phase_index++;
            if (z->phase_index >= ZUL_CORE_ROT_LENGTHS[z->rotation]) {
                uint64_t r = world_rng(w->seed, w->tick, k, WORLD_RNG_ZULRAH + 4);
                z->rotation = (uint8_t)world_rng_below(r, ZUL_CORE_NUM_ROTATIONS);
                z->phase_index = 1;
            }
            world_zulrah_enter_phase(w, k, z, 0);
            continue;
        }
        if (z->phase_timer <= ZUL_CORE_DIVE_PHASE_TICKS && !z->is_diving) {
            z->is_diving = 1;
            if (a->ix.kind == WORLD_TARGET_NPC && a->ix.handle == z->boss_npc) a->ix.kind = WORLD_TARGET_NONE;
        }
        if (z->is_diving) continue;
        if (z->surface_timer > 0) {
            z->surface_timer--;
            continue;
        }

        const ZulCorePhase* ph = &ZUL_CORE_ROTATIONS[z->rotation][z->phase_index];
        const ZulCoreAction* act = &ph->actions[z->action_index];
        if (act->type == ZUL_CORE_ACT_END) continue;
        if (z->action_timer > 0) z->action_timer--;
        if (z->action_timer > 0) continue;

        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | z->boss_npc, WORLD_RNG_ZULRAH + 16);
        world_zulrah_fire_action(w, k, z, act->type, &st);
        z->action_progress++;
        if (z->action_progress >= act->count) {
            z->action_index++;
            z->action_progress = 0;
            const ZulCoreAction* next = &ph->actions[z->action_index];
            if (next->type != ZUL_CORE_ACT_END) {
                if (zul_core_is_jad_action(next->type))
                    z->jad_is_magic_next = (uint8_t)zul_core_jad_starts_magic(next->type);
                z->action_timer = (uint8_t)world_zulrah_action_interval(next->type);
            }
        } else {
            z->action_timer = (uint8_t)world_zulrah_action_interval(act->type);
        }
    }
}

__attribute__((cold, noinline)) static void world_zulrah_snakeling_turn(World* w, uint32_t i) {
    uint32_t agent = world_npc_owner(w, i);
    if (agent == WORLD_NO_AGENT || !w->combat.zulrah || !w->combat.zulrah[agent].active) {
        world_boss_despawn_npc(w, i, 1);
        return;
    }
    WorldZulrahInstance* z = &w->combat.zulrah[agent];
    WorldAgent* a = &w->agents[agent];
    WorldNpc* n = &w->npcs[i];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_zulrah_in_arena(a)) {
        world_zulrah_leave(w, agent);
        return;
    }
    int slot = -1;
    for (int s = 0; s < ZUL_CORE_MAX_SNAKELINGS; s++)
        if (z->snakeling_npc[s] == i) { slot = s; break; }
    if (slot < 0) {
        world_boss_despawn_npc(w, i, 1);
        return;
    }
    if (z->snakeling_lifespan[slot] <= 1) {
        world_zulrah_forget_snakeling(z, slot);
        world_boss_despawn_npc(w, i, 1);
        return;
    }
    z->snakeling_lifespan[slot]--;

    int is_magic = OSRS_NPC_DEFS[w->combat.npc[i].def].npc_id == WORLD_NPC_SNAKELING_MAGIC;
    int dist = world_cheb(n->x, n->y, a->p.x, a->p.y);
    int range = is_magic ? 10 : 1;
    if (dist > range || (is_magic && !world_line_of_sight(w, 0, n->x, n->y, a->p.x, a->p.y, 1, 1)))
        world_boss_step_toward(w, i, a->p.x, a->p.y, 1, 0);
    if (z->snakeling_cd[slot] > 0) {
        z->snakeling_cd[slot]--;
        return;
    }
    dist = world_cheb(n->x, n->y, a->p.x, a->p.y);
    if (dist > range) return;
    z->snakeling_cd[slot] = ZUL_CORE_SNAKELING_SPEED;

    const WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_ZULRAH + 32);
    AttackStyle style = is_magic ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_MELEE;
    int att_lvl = is_magic ? nc->magic_level : nc->att_level;
    int att_bon = is_magic ? nc->att_bonus_magic : nc->att_bonus_melee;
    int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bon, style, MELEE_STYLE_STAB, OSRS_NPC_DEFS[c->def].max_hit, 0, &st);
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;
    uint32_t land = is_magic ? w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC) : w->tick + 1;
    uint8_t atk_cue = world_style_cue((int)style);
    world_npc_hit_in_cue(a, i, land, dmg, (int)style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
}

__attribute__((cold, noinline)) static void world_zulrah_agent_turn(World* w, uint32_t agent) {
    if (!w->combat.zulrah || !w->combat.zulrah[agent].active) return;
    WorldZulrahInstance* z = &w->combat.zulrah[agent];
    WorldAgent* a = &w->agents[agent];
    if (z->venom_tick && w->tick >= z->venom_tick) {
        z->venom_tick = 0;
        world_toxin_venom_agent(w, agent);
    }
    if (!a->p.current[OSRS_SKILL_HITPOINTS]) return;
    int damaged = 0;
    for (int c = 0; c < ZUL_CORE_MAX_CLOUDS; c++) {
        if (!z->clouds[c].active) continue;
        if (--z->clouds[c].ticks_remaining == 0) {
            z->clouds[c].active = 0;
            continue;
        }
        if (!damaged && zul_core_tile_in_cloud(a->p.x, a->p.y, z->clouds[c].x, z->clouds[c].y)) {
            damaged = 1;
            uint32_t st = world_combat_seed(w, agent, WORLD_RNG_ZULRAH + 48 + (uint32_t)c);
            int dmg = ZUL_CORE_CLOUD_DAMAGE_MIN +
                      (int)encounter_rand_int(&st, ZUL_CORE_CLOUD_DAMAGE_MAX - ZUL_CORE_CLOUD_DAMAGE_MIN + 1);
            world_toxin_venom_agent(w, agent);
            world_boss_damage_agent(w, agent, dmg, z->boss_npc, z->boss_npc != WORLD_NONE32);
        }
    }
}

__attribute__((cold, noinline)) static void world_zulrah_npc_dying(World* w, uint32_t i) {
    if (!w->combat.zulrah) return;
    uint32_t owner = world_npc_owner(w, i);
    if (owner == WORLD_NO_AGENT || !w->combat.zulrah[owner].active) return;
    WorldZulrahInstance* z = &w->combat.zulrah[owner];
    if (i == z->boss_npc) {
        world_zulrah_clear_adds(w, z);
        return;
    }
    for (int s = 0; s < ZUL_CORE_MAX_SNAKELINGS; s++) {
        if (z->snakeling_npc[s] == i) {
            world_zulrah_forget_snakeling(z, s);
            return;
        }
    }
}

__attribute__((cold, noinline)) static void world_zulrah_npc_die(World* w, uint32_t i, uint32_t owner) {
    if (!w->combat.zulrah || owner >= w->agent_count) return;
    WorldZulrahInstance* z = &w->combat.zulrah[owner];
    if (!z->active || z->boss_npc != i) return;
    z->boss_npc = WORLD_NONE32;
    z->state = WORLD_ZULRAH_DEAD;
    z->kc++;
    z->exit_npc = world_boss_spawn_npc_ex(
        w, owner, WBOSS_ZULRAH, WORLD_NPC_ZULRAH_PRIESTESS,
        WORLD_ZULRAH_EXIT_X, WORLD_ZULRAH_EXIT_Y, 0, 0, 0,
        WBOSS_SPAWN_INSTANCED | WBOSS_SPAWN_USE_DEF);
}

__attribute__((cold, noinline)) static int world_zulrah_on_agent_death(World* w, uint32_t agent, uint32_t* grave_tile) {
    (void)grave_tile;
    if (!world_zulrah_in_arena(&w->agents[agent])) return 0;
    world_zulrah_leave(w, agent);
    int charge = w->combat.zulrah && w->combat.zulrah[agent].kc >= WORLD_ZULRAH_FEE_KC;
    world_retrieval_store(w, agent, WORLD_RETRIEVAL_ZULRAH, charge ? WORLD_ZULRAH_RETRIEVAL_FEE : 0);
    return 1;
}

__attribute__((cold, noinline)) static void world_zulrah_agent_logout(World* w, uint32_t agent) {
    if (!w->combat.zulrah || !w->combat.zulrah[agent].active) return;
    world_zulrah_leave(w, agent);
    const WorldAgent* a = &w->agents[agent];
    if (a->placed && world_zulrah_in_arena(a))
        world_agent_place(w, agent, WORLD_ZULRAH_DOCK_X, WORLD_ZULRAH_DOCK_Y, 0);
}

__attribute__((cold, noinline)) static uint64_t world_zulrah_hash(const World* w, uint64_t h) {
    if (!w->combat.zulrah) return h;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        const WorldZulrahInstance* z = &w->combat.zulrah[k];
        if (!z->active && !z->kc) continue;
        h = osrs_world_fnv(h, &k, sizeof(k));
        h = osrs_world_fnv(h, z, sizeof(*z));
    }
    return h;
}

#endif
