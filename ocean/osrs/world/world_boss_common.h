#ifndef OSRS_WORLD_BOSS_COMMON_H
#define OSRS_WORLD_BOSS_COMMON_H

#include "ocean/osrs/world/world_combat.h"

/* ============================================================================
   Shared primitives for world boss, raid, and minigame subsystems.
   Included immediately after world_combat.h in world_engine.h.
   Zero static mutable state; all operations preserve world determinism.
   ============================================================================ */

/* ---- Spawn / Despawn ---- */

enum {
    WBOSS_SPAWN_INSTANCED    = 1u << 0, /* Private/solo instance: skip world_occupy to prevent cross-agent collision */
    WBOSS_SPAWN_ALLOW_CUSTOM = 1u << 1, /* Allow synthetic npc_id >= OSRS_NPC_ID_LIMIT (custom combat only) */
    WBOSS_SPAWN_USE_DEF      = 1u << 2, /* Initialize from OSRS_NPC_DEFS via world_npc_init */
};

/** Spawns an owned NPC belonging to a boss/raid/minigame subsystem.
    Validates owner_agent, kind, size, and npc_id (< OSRS_NPC_ID_LIMIT unless WBOSS_SPAWN_ALLOW_CUSTOM).
    Updates world_occupy ONLY when !(flags & WBOSS_SPAWN_INSTANCED). Returns the world NPC index. */
static inline uint32_t world_boss_spawn_npc_ex(World* w, uint32_t owner_agent, WorldBossKind kind,
                                               uint16_t npc_id, int x, int y, uint8_t plane,
                                               uint8_t size, uint16_t max_hp, uint32_t flags) {
    if (owner_agent == WORLD_NO_AGENT) world_abort("world_boss_spawn_npc: owner_agent is WORLD_NO_AGENT");
    if (kind == WBOSS_NONE || kind >= WBOSS_COUNT) world_abort("world_boss_spawn_npc: invalid WorldBossKind");
    if (flags & WBOSS_SPAWN_USE_DEF) {
        if (npc_id >= OSRS_NPC_ID_LIMIT) world_abort("world_boss_spawn_npc: def npc_id out of range");
    } else {
        if (!(flags & WBOSS_SPAWN_ALLOW_CUSTOM) && npc_id >= OSRS_NPC_ID_LIMIT)
            world_abort("world_boss_spawn_npc: npc_id out of range");
        if (size == 0) world_abort("world_boss_spawn_npc: size must be >= 1");
    }

    uint32_t k = 0;
    while (k < w->owned_cap && w->owned_by[k] != WORLD_NO_AGENT) k++;
    if (k == w->owned_cap) world_abort("world_boss_spawn_npc: owned npc slots full");

    uint32_t i = w->s->npc_spawn_count + k;
    OsrsWorldNpcSpawn* sp = &w->owned[k];
    memset(sp, 0, sizeof(*sp));
    sp->tile = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, plane);
    sp->npc = npc_id;
    sp->move = OSRS_WORLD_MOVE_NOMOVE;
    w->owned_by[k] = owner_agent;
    w->owned_until[k] = WORLD_NONE32;
    w->owned_superior[k] = 0;
    w->owned_kind[k] = (uint8_t)kind;

    WorldNpc* n = &w->npcs[i];
    WorldNpcCombat* c = &w->combat.npc[i];
    memset(n, 0, sizeof(*n));
    n->last_move = w->tick;
    n->next_roll = WORLD_NONE32;
    n->mode = WORLD_NPC_WANDER;
    if (flags & WBOSS_SPAWN_USE_DEF) {
        world_npc_init(w, i);
        if (max_hp > 0) c->hp = max_hp;
        if (size > 0) n->size = size;
        c->flags &= (uint8_t)~WORLD_NPC_HUNTS;
        if (c->flags & WORLD_NPC_CAN_ATTACK) {
            c->target = owner_agent;
            n->mode = WORLD_NPC_COMBAT;
        }
    } else {
        n->x = n->dest_x = (uint16_t)x;
        n->y = n->dest_y = (uint16_t)y;
        n->plane = plane;
        n->size = size;
        n->flags = WORLD_NPC_SCRIPTED;
        w->npc_type[i] = npc_id;
        w->npc_revert[i] = 0;

        memset(c, 0, sizeof(*c));
        c->hp_tick = w->tick;
        c->target = c->aggr_agent = WORLD_NO_AGENT;
        c->def = c->hero = WORLD_NONE16;
        c->hp = max_hp;

        world_npc_wake_unlink(w, i);
        w->npc_turn_active[i >> 6] &= ~(1ull << (i & 63));
        w->npc_walled_sleep[i >> 6] &= ~(1ull << (i & 63));
        world_npc_damaged_clear(w, i);
    }
    world_npc_active_set(w, i);
    world_npc_combat_activate(w, i);
    if (flags & WBOSS_SPAWN_USE_DEF) world_npc_turn_wake(w, i);
    if (!(flags & WBOSS_SPAWN_INSTANCED)) {
        if (flags & WBOSS_SPAWN_USE_DEF) world_occupy(w, n->x, n->y, n->plane, n->size, 1, 1);
        else world_occupy(w, (uint32_t)x, (uint32_t)y, plane, size, 1, 1);
    }
    return i;
}

static inline uint32_t world_boss_spawn_npc(World* w, uint32_t owner_agent, WorldBossKind kind,
                                            uint16_t npc_id, int x, int y, uint8_t plane,
                                            uint8_t size, uint16_t max_hp, int is_instanced) {
    return world_boss_spawn_npc_ex(w, owner_agent, kind, npc_id, x, y, plane, size, max_hp,
                                   is_instanced ? WBOSS_SPAWN_INSTANCED : 0u);
}

/** Despawns an owned boss/raid/minigame NPC and releases its owned slot.
    Clears occupancy ONLY when !is_instanced (and not already DEAD), clears all bitsets,
    resets owned_kind to WBOSS_NONE, releases hero tracking, and drops agent interactions targeting it. */
static inline void world_boss_despawn_npc(World* w, uint32_t npc_idx, int is_instanced) {
    if (npc_idx < w->s->npc_spawn_count || npc_idx >= w->npc_count)
        world_abort("world_boss_despawn_npc: invalid owned npc_idx");
    uint32_t k = npc_idx - w->s->npc_spawn_count;
    if (w->owned_by[k] == WORLD_NO_AGENT) return;

    WorldNpc* n = &w->npcs[npc_idx];
    if (!is_instanced && n->mode != WORLD_NPC_DEAD)
        world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
    n->mode = WORLD_NPC_DEAD;

    world_npc_wake_unlink(w, npc_idx);
    world_npc_active_clear(w, npc_idx);
    w->npc_combat_active[npc_idx >> 6] &= ~(1ull << (npc_idx & 63));
    w->npc_turn_active[npc_idx >> 6] &= ~(1ull << (npc_idx & 63));
    w->npc_walled_sleep[npc_idx >> 6] &= ~(1ull << (npc_idx & 63));
    world_npc_damaged_clear(w, npc_idx);

    world_hero_release(w, npc_idx);
    w->combat.npc[npc_idx].target = WORLD_NO_AGENT;
    w->combat.npc[npc_idx].aggr_agent = WORLD_NO_AGENT;

    uint32_t owner = w->owned_by[k];
    if (owner < w->agent_count && w->agents[owner].c.aggr_npc == npc_idx && w->agents[owner].c.pvn_last)
        w->agents[owner].c.pvn_last = 0;

    w->owned_by[k] = WORLD_NO_AGENT;
    w->owned_until[k] = WORLD_NONE32;
    w->owned_superior[k] = 0;
    w->owned_kind[k] = WBOSS_NONE;

    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (w->agents[a].ix.kind == WORLD_TARGET_NPC && w->agents[a].ix.handle == npc_idx)
            w->agents[a].ix.kind = WORLD_TARGET_NONE;
    }
}

static inline void world_boss_clear_instance_npc(World* w, uint32_t* slot) {
    uint32_t i = *slot;
    if (i == WORLD_NONE32) return;
    *slot = WORLD_NONE32;
    if (world_npc_active(w, i)) world_boss_despawn_npc(w, i, 1);
}

/* ---- Direct Damage, Healing, and Loot ---- */

/** Canonical direct hazard/special damage to an agent.
    Clamps HP via world_damage_player, optionally emits WORLD_EVENT_HIT, triggers Phoenix necklace /
    Redemption / Ring of Life, and begins normal death (world_death_begin) if HP hits 0.
    Returns actual clamped damage dealt. */
static inline int world_boss_damage_agent(World* w, uint32_t agent, int dmg, uint32_t src_npc, int emit_event) {
    WorldAgent* a = &w->agents[agent];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) return 0;
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg < 0) dmg = 0;
    if (dmg > hp) dmg = hp;
    world_damage_player(&a->p, dmg);
    if (emit_event) {
        uint32_t src = src_npc == WORLD_NONE32 ? agent : (WORLD_ENTITY_NPC | src_npc);
        world_combat_event(w, WORLD_EVENT_HIT, src, agent, dmg, WORLD_SWING_NPC, 0, 0);
    }
    if (dmg > 0) {
        world_phoenix(w, agent);
        world_redemption(a);
        world_worn_low_hp(w, agent);
        if (a->p.current[OSRS_SKILL_HITPOINTS] == 0 && a->c.life == WORLD_LIFE_ALIVE)
            world_death_begin_from(w, agent, src_npc == WORLD_NONE32 ? WORLD_DEATH_OTHER : WORLD_DEATH_NPC);
    }
    return dmg;
}

/** Scripted hits that count actual HP lost. The encounter owns credit, phase changes and death. */
static inline int world_boss_damage_npc(World* w, uint32_t i, int damage) {
    WorldNpcCombat* c = &w->combat.npc[i];
    int dealt = damage < (int)c->hp ? damage : (int)c->hp;
    c->hp = (uint16_t)(c->hp - dealt);
    if (dealt > 0) world_npc_damaged_set(w, i);
    return dealt;
}

static inline int world_boss_land_weapon_hit(World* w, uint32_t agent, uint32_t i, int damage) {
    int dealt = world_boss_damage_npc(w, i, damage);
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
    return dealt;
}

/** Heals a live NPC, clamping HP safely to max_hp without resurrecting dead/dying NPCs. */
static inline void world_boss_heal_npc(World* w, uint32_t npc_idx, int heal, int max_hp) {
    if (heal <= 0 || max_hp <= 0 || npc_idx >= w->npc_count) return;
    if (!world_npc_targetable(&w->npcs[npc_idx])) return;
    WorldNpcCombat* c = &w->combat.npc[npc_idx];
    if (c->hp == 0) return;
    uint32_t nhp = (uint32_t)c->hp + (uint32_t)heal;
    uint32_t cap = (uint32_t)max_hp;
    c->hp = (uint16_t)(nhp > cap ? cap : nhp);
    if (c->def != WORLD_NONE16) world_npc_damaged_sync(w, npc_idx);
}

/** Gives loot to agent: adds to inventory if to_inv_first and space permits, else drops at tile.
    Untradeable items receive public_delay = WORLD_NONE32 so they never reveal to other agents. */
static inline void world_boss_loot_drop_at(World* w, uint32_t agent, uint16_t obj, uint32_t count,
                                           uint32_t tile, int to_inv_first) {
    if (!count || obj == OSRS_OBJ_NONE) return;
    if (to_inv_first && agent < w->agent_count && w_inv_add(w, agent, obj, count)) return;
    uint32_t pub = (obj == WORLD_OBJ_COINS || osrs_obj_has(obj, OSRS_OBJ_TRADEABLE))
                       ? WORLD_LOOT_REVEAL_TICKS
                       : WORLD_NONE32;
    world_obj_add(w, obj, count, tile, agent, pub, WORLD_LOOT_DESPAWN_TICKS);
}

static inline void world_boss_clear_instance_drops(World* w, uint32_t agent, uint32_t x0, uint32_t x1,
                                                    uint32_t y0, uint32_t y1) {
    /* Ascending removal order determines which object slots get reused first. */
    for (uint16_t idx = 0; idx < w->obj_used; idx++) {
        const WorldObj* o = &w->objs[idx];
        if (o->obj == OSRS_OBJ_NONE || o->owner != agent || o->spawn != WORLD_NONE16) continue;
        uint32_t x = osrs_world_tile_x(o->tile), y = osrs_world_tile_y(o->tile);
        if (osrs_world_tile_plane(o->tile) == 0 && x >= x0 && x <= x1 && y >= y0 && y <= y1)
            world_obj_remove(w, idx);
    }
}

/* ---- NPC Movement & Collision ---- */

/** Moves an NPC directly to (nx, ny) on its current plane, updating occupancy only when !is_instanced. */
static inline void world_boss_move_npc(World* w, uint32_t npc_idx, int nx, int ny, int is_instanced) {
    WorldNpc* n = &w->npcs[npc_idx];
    if (!is_instanced) world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
    n->x = n->dest_x = (uint16_t)nx;
    n->y = n->dest_y = (uint16_t)ny;
    n->last_move = w->tick;
    if (!is_instanced) world_occupy(w, n->x, n->y, n->plane, n->size, 1, 1);
}

static inline int world_boss_tile_open(const World* w, int x, int y, uint8_t plane) {
    if (x < 0 || y < 0) return 0;
    return !(world_flags(w, (uint32_t)x, (uint32_t)y, plane) & OSRS_WORLD_FLOOR_BLOCKED);
}

/** Canonical greedy 1-tile NPC step toward (tx, ty): diagonal with X then Y cardinal fallback.
    Checks live world_flags (OSRS_WORLD_FLOOR_BLOCKED + directional walls) unless ignore_coll is set.
    Respects WORLD_NPC_FROZEN. Updates world_occupy ONLY when !is_instanced. Returns 1 if moved. */
static inline int world_boss_step_toward(World* w, uint32_t npc_idx, int tx, int ty,
                                         int is_instanced, int ignore_coll) {
    WorldNpc* n = &w->npcs[npc_idx];
    if ((n->flags & WORLD_NPC_FROZEN) != 0) {
        if (w->tick < w->combat.npc[npc_idx].frozen_until) return 0;
        n->flags &= (uint8_t)~WORLD_NPC_FROZEN;
    }
    int dx = (tx > (int)n->x) - (tx < (int)n->x);
    int dy = (ty > (int)n->y) - (ty < (int)n->y);
    if (!dx && !dy) return 0;
    int cand[3][2] = {{dx, dy}, {dx, 0}, {0, dy}};
    for (int k = 0; k < 3; k++) {
        int sx = cand[k][0], sy = cand[k][1];
        if (!sx && !sy) continue;
        int nx = (int)n->x + sx, ny = (int)n->y + sy;
        if (nx < 0 || ny < 0) continue;
        if (!ignore_coll && !world_npc_step_clear(w, n, OSRS_WORLD_MOVE_NORMAL, sx, sy)) continue;
        world_boss_move_npc(w, npc_idx, nx, ny, is_instanced);
        return 1;
    }
    return 0;
}

/* ---- Dynamic Tile Blocking & Loc Delta Tracking ---- */

#define WBOSS_TILE_BLOCKS_MAX 128
#define WBOSS_LOC_TRACK_MAX 64

typedef struct {
    uint16_t x, y;
    uint8_t plane, room, active, pad;
} WorldBossTileBlock;

typedef struct {
    WorldBossTileBlock items[WBOSS_TILE_BLOCKS_MAX];
    int n;
} WorldBossTileBlocks;

/** Adds or removes a dynamic OSRS_WORLD_FLOOR_BLOCKED overlay on (x, y, plane) tagged with room. */
static inline void world_boss_tile_block_set(World* w, WorldBossTileBlocks* tb, int room,
                                             int x, int y, uint32_t plane, int blocked) {
    int idx = -1;
    for (int i = 0; i < tb->n; i++) {
        if (tb->items[i].x == (uint16_t)x && tb->items[i].y == (uint16_t)y && tb->items[i].plane == (uint8_t)plane) {
            idx = i;
            break;
        }
    }
    if (blocked) {
        if (idx >= 0) return;
        if (tb->n == WBOSS_TILE_BLOCKS_MAX) world_abort("world_boss_tile_block_set: block table full");
        WorldBossTileBlock blk;
        memset(&blk, 0, sizeof(blk));
        blk.x = (uint16_t)x;
        blk.y = (uint16_t)y;
        blk.plane = (uint8_t)plane;
        blk.room = (uint8_t)room;
        blk.active = 1;
        tb->items[tb->n++] = blk;
    } else {
        if (idx < 0) return;
        tb->items[idx] = tb->items[--tb->n];
        memset(&tb->items[tb->n], 0, sizeof(tb->items[tb->n]));
    }
    uint32_t zone = osrs_world_zone(w->s, (uint32_t)x, (uint32_t)y, plane);
    uint32_t zt = osrs_world_zone_tile((uint32_t)x, (uint32_t)y);
    uint32_t base = world_static_flag_line(w->s, zone)[zt];
    uint32_t want = blocked ? (base | OSRS_WORLD_FLOOR_BLOCKED) : base;
    if (want == world_flags(w, (uint32_t)x, (uint32_t)y, plane)) return;
    world_overlay_get(w, zone)->flags[zt] = want;
    WorldZoneSet set = {.n = 0};
    world_zone_set_add_around(&set, (uint32_t)x, (uint32_t)y);
    for (int i = 0; i < set.n; i++) world_zone_restep(w, set.x[i], set.y[i], plane);
    for (int i = 0; i < set.n; i++)
        world_overlay_release_if_static(w, osrs_world_zone(w->s, set.x[i], set.y[i], plane));
}

/** Clears all tracked dynamic tile blocks for room (or all rooms when room < 0). */
static inline void world_boss_tile_block_clear(World* w, WorldBossTileBlocks* tb, int room) {
    for (int i = tb->n - 1; i >= 0; i--) {
        if (room < 0 || tb->items[i].room == (uint8_t)room) {
            world_boss_tile_block_set(w, tb, tb->items[i].room, tb->items[i].x, tb->items[i].y, tb->items[i].plane, 0);
        }
    }
}

typedef struct {
    uint32_t srcs[WBOSS_LOC_TRACK_MAX];
    int n;
} WorldBossLocTrack;

/** Adds a dynamic loc delta by cache_id and tracks its src handle for clean revert. */
static inline uint32_t world_boss_loc_track_add(World* w, WorldBossLocTrack* lt, uint32_t cache_id,
                                                int x, int y, uint32_t plane, uint8_t shape, uint8_t rot) {
    uint16_t def = osrs_world_def_of_cache_id(w->s, cache_id);
    if (def == OSRS_WORLD_NONE16) world_abort("world_boss_loc_track_add: missing loc def");
    if (lt->n == WBOSS_LOC_TRACK_MAX) world_abort("world_boss_loc_track_add: loc delta limit reached");
    uint32_t src = world_loc_add(w, def, osrs_world_pack_tile((uint32_t)x, (uint32_t)y, plane),
                                 (uint8_t)((shape << 2) | (rot & 3u)), 0);
    lt->srcs[lt->n++] = src;
    return src;
}

/** Reverts a single tracked loc handle and zeroes *src. */
static inline void world_boss_loc_track_revert_one(World* w, WorldBossLocTrack* lt, uint32_t* src) {
    if (!src || !*src) return;
    uint32_t target = *src;
    *src = 0;
    uint16_t d = (uint16_t)(target & ~WORLD_LOC_DELTA_BIT);
    if (d < w->loc_delta_used && w->loc_deltas[d].tile != WORLD_NONE32) world_loc_revert(w, d);
    for (int i = 0; i < lt->n; i++) {
        if (lt->srcs[i] == target) {
            lt->srcs[i] = lt->srcs[--lt->n];
            lt->srcs[lt->n] = 0;
            break;
        }
    }
}

/** Reverts all tracked loc deltas in lt (e.g. on raid/instance teardown). */
static inline void world_boss_loc_track_revert(World* w, WorldBossLocTrack* lt) {
    while (lt->n > 0) {
        uint32_t src = lt->srcs[--lt->n];
        lt->srcs[lt->n] = 0;
        uint16_t d = (uint16_t)(src & ~WORLD_LOC_DELTA_BIT);
        if (d < w->loc_delta_used && w->loc_deltas[d].tile != WORLD_NONE32) world_loc_revert(w, d);
    }
}

/* ---- NPC vs Player Accuracy & Protection Prayer Mitigation ---- */

/** Canonical NPC-vs-player accuracy roll + overhead protection prayer mitigation.
    Uses active-at-tick-start prayers (a->c.prayers_on): 0 damage when prayed and pray_pierce_pct <= 0,
    else dmg * pray_pierce_pct / 100. Advances *st when rolling. */
static inline int world_boss_npc_roll_hit_agent(const World* w, uint32_t agent, int att_lvl, int att_bonus,
                                                AttackStyle style, int melee_type, int max_hit,
                                                int pray_pierce_pct, uint32_t* st) {
    const WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE || max_hit <= 0) return 0;
    OverheadPrayer over = osrs_prayer_overhead(a->c.prayers_on);
    int prayed = encounter_prayer_correct_for_style(over, style);
    if (prayed && pray_pierce_pct <= 0) return 0;
    int att_roll = osrs_npc_attack_roll(att_lvl, att_bonus);
    WorldWorn worn = world_worn(a);
    int def_roll = world_player_def_roll(a, &worn, (int)style, melee_type);
    int dmg = encounter_npc_roll_attack(att_roll, def_roll, max_hit, st);
    if (prayed) {
        if (pray_pierce_pct > 100) pray_pierce_pct = 100;
        dmg = dmg * pray_pierce_pct / 100;
    }
    return dmg;
}

/* ---- Safe Death ---- */

/** Clean safe-death reset: restores all stats, run/special energy, clears prayers and combat state,
    places agent at (rx, ry, rplane) with anim reset, returns 1 for world_death_respawn interceptors. */
static inline int world_boss_safe_death_reset(World* w, uint32_t agent, uint16_t rx, uint16_t ry, uint8_t rplane) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) a->p.current[s] = a->p.base[s];
    a->p.run_energy = OSRS_RUN_ENERGY_FULL;
    a->p.special_energy = 100;
    a->p.item_effect_state.special_regen_ticks = 0;
    a->p.prayer_drain_counter = 0;
    world_prayers_set(a, 0);
    a->c.prayers = a->c.prayers_new = a->c.prayers_on = 0;
    a->p.prayer = PRAYER_NONE;
    a->p.offensive_prayer = OFFENSIVE_PRAYER_NONE;
    world_death_clear_combat(w, agent);
    world_agent_place(w, agent, rx, ry, rplane);
    w_anim(w, agent, WORLD_ANIM_RESET);
    a->c.tol_r1 = a->c.tol_r2 = osrs_world_pack_tile(rx, ry, rplane);
    a->c.tol_start = w->tick;
    a->c.life = WORLD_LIFE_ALIVE;
    world_agent_hunt_sync(w, agent);
    return 1;
}

/* world_create fixes owned_cap for the world's lifetime. DT2 and midgame hash
   their full power-of-two maps, including unused WORLD_NONE16 entries. */
static inline uint32_t world_boss_hashed_map_capacity(const World* w) {
    uint32_t cap = WORLD_OWNED_NPCS;
    while (cap < w->owned_cap) {
        if (cap > UINT32_MAX / 2u) world_abort("boss owned map capacity overflow");
        cap *= 2u;
    }
    return cap;
}

/* Private wave encounters map each owned index to a slot in its owner's instance. */
static inline uint8_t world_boss_instance_slot(const World* w, uint32_t i, const uint8_t* map,
                                                uint32_t agent_cap, uint32_t* owner) {
    uint32_t k = i - w->s->npc_spawn_count;
    if (k >= w->owned_cap || map[k] == UINT8_MAX || w->owned_by[k] >= agent_cap) return UINT8_MAX;
    *owner = w->owned_by[k];
    return map[k];
}

#endif
