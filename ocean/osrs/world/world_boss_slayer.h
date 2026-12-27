#ifndef OSRS_WORLD_BOSS_SLAYER_H
#define OSRS_WORLD_BOSS_SLAYER_H

#include "ocean/osrs/world/world_boss_common.h"

/* The 5 OSRS Slayer Bosses: Kraken, Abyssal Sire, Cerberus, Thermonuclear Smoke Devil, Alchemical Hydra.
   Lazily allocated in w->combat.slayer_boss on first interaction; zero cost when w->combat.slayer_boss_n == 0. */

enum {
    WORLD_NPC_KRAKEN_AWAKE = 494,
    WORLD_NPC_KRAKEN_WHIRLPOOL = 496,
    WORLD_NPC_KRAKEN_TENT_WHIRL = 5534,
    WORLD_NPC_KRAKEN_TENTACLE = 5535,

    WORLD_NPC_SIRE_SLEEPING = 5886,
    WORLD_NPC_SIRE_STUNNED = 5887,
    WORLD_NPC_SIRE_P1_AWAKE = 5888,
    WORLD_NPC_SIRE_P2 = 5889,
    WORLD_NPC_SIRE_P3 = 5890,
    WORLD_NPC_SIRE_P3B = 5891,
    WORLD_NPC_SIRE_RESP = 5914,
    WORLD_NPC_SIRE_SPAWN = 5916,
    WORLD_NPC_SIRE_SCION = 5918,

    WORLD_NPC_CERB_AWAKE = 5862,
    WORLD_NPC_CERB_SLEEPING = 5863,
    WORLD_NPC_CERB_SOUL_RANGED = 5867,
    WORLD_NPC_CERB_SOUL_MAGIC = 5868,
    WORLD_NPC_CERB_SOUL_MELEE = 5869,

    WORLD_NPC_THERMY = 499,

    WORLD_NPC_HYDRA_RETRIEVAL = 8608,
    WORLD_NPC_HYDRA_POISON = 8615,
    WORLD_NPC_HYDRA_LIGHTNING = 8619,
    WORLD_NPC_HYDRA_FLAME = 8620,
    WORLD_NPC_HYDRA_ENRAGED = 8621,

    WORLD_LOC_KRAKEN_CREVICE_IN = 537,
    WORLD_LOC_KRAKEN_CREVICE_OUT = 538,
    WORLD_LOC_SIRE_FONT_1 = 27056,
    WORLD_LOC_SIRE_FONT_2 = 27057,
    WORLD_LOC_HYDRA_DOOR_1 = 34553,
    WORLD_LOC_HYDRA_DOOR_2 = 34554,

    WORLD_OBJ_FISHING_EXPLOSIVE = 6664,
    WORLD_OBJ_TRIDENT_FULL = 11905,
    WORLD_OBJ_KRAKEN_TENTACLE = 12004,
    WORLD_OBJ_JAR_OF_DIRT = 12007,
    WORLD_OBJ_PET_KRAKEN = 12655,

    WORLD_OBJ_UNSIRED = 13273,
    WORLD_OBJ_BLUDGEON_CLAW = 13274,
    WORLD_OBJ_BLUDGEON_SPINE = 13275,
    WORLD_OBJ_BLUDGEON_AXON = 13276,
    WORLD_OBJ_ABYSSAL_DAGGER = 13265,
    WORLD_OBJ_ABYSSAL_HEAD = 7979,
    WORLD_OBJ_ABYSSAL_WHIP = 4151,
    WORLD_OBJ_JAR_OF_MIASMA = 13277,
    WORLD_OBJ_ABYSSAL_ORPHAN = 13262,

    WORLD_OBJ_PRIMORDIAL_CRYSTAL = 13231,
    WORLD_OBJ_PEGASIAN_CRYSTAL = 13229,
    WORLD_OBJ_ETERNAL_CRYSTAL = 13227,
    WORLD_OBJ_SMOULDERING_STONE = 13233,
    WORLD_OBJ_JAR_OF_SOULS = 13245,
    WORLD_OBJ_HELLPUPPY = 13247,
    WORLD_OBJ_INFERNAL_ASHES = 25778,
    WORLD_OBJ_SPECTRAL_SHIELD = 12821,

    WORLD_OBJ_THERMY_DCHAIN_BUG = 2513,
    WORLD_OBJ_DRAGON_CHAINBODY = 3140,

    WORLD_SLAYER_TASK_CID_HELLHOUNDS = 31,
    WORLD_SLAYER_TASK_CID_ABYSSAL = 42,
    WORLD_SLAYER_TASK_CID_KRAKEN = 92,
    WORLD_SLAYER_TASK_CID_SMOKE = 95,
    WORLD_SLAYER_TASK_CID_HYDRAS = 113,

    WORLD_SB_SIRE_CHAMBERS = 4,
    WORLD_SB_CERB_CHAMBERS = 3,
    WORLD_SB_MAX_POOLS = 8,
    WORLD_SB_MAX_BOLTS = 4,
    WORLD_SB_MAX_SPAWNS = 6,
    WORLD_SB_MAX_FLAME = 24,
    WORLD_SB_HYDRA_X0 = 1356,
    WORLD_SB_HYDRA_X1 = 1377,
    WORLD_SB_HYDRA_Y0 = 10257,
    WORLD_SB_HYDRA_Y1 = 10278,
    WORLD_SB_HYDRA_SPAWN_X = 1364,
    WORLD_SB_HYDRA_SPAWN_Y = 10265,
    WORLD_SB_HYDRA_LOOT_DESPAWN = 18000,

    WORLD_RNG_SLAYER_BOSS = 0x10500,
};

typedef enum {
    WORLD_SB_NONE = 0,
    WORLD_SB_KRAKEN,
    WORLD_SB_SIRE,
    WORLD_SB_CERBERUS,
    WORLD_SB_THERMY,
    WORLD_SB_HYDRA,
} WorldSlayerBossKind;

typedef struct {
    uint32_t active_tick, expire_tick;
    uint16_t x, y;
} WorldSbPool;

typedef struct {
    uint32_t expire_tick;
    uint16_t x, y;
    uint8_t active, pad;
} WorldSbBolt;

typedef struct {
    uint32_t boss_idx;
    uint32_t tent_idx[4];
    uint32_t target_agent;
    uint32_t respawn_tick;
    uint32_t boss_atk_tick;
    uint32_t tent_atk_tick[4];
    uint8_t init, awake, tent_awake[4], pad[2];
} WorldSbKraken;

typedef struct {
    uint32_t sire_idx;
    uint32_t resp_idx[4];
    uint32_t spawn_idx[WORLD_SB_MAX_SPAWNS];
    uint32_t spawn_mature_tick[WORLD_SB_MAX_SPAWNS];
    uint32_t spawn_atk_tick[WORLD_SB_MAX_SPAWNS];
    uint32_t target_agent;
    uint32_t stun_until;
    uint32_t explode_tick;
    uint16_t home_x, home_y;
    uint16_t explode_x, explode_y;
    uint8_t init, phase, spawn_n, pool_n, explode_armed, p3_spawn_cd, pad[2];
    WorldSbPool pools[WORLD_SB_MAX_POOLS];
} WorldSbSire;

typedef struct {
    uint32_t boss_idx;
    uint32_t soul_idx[3];
    uint32_t target_agent;
    uint32_t atk_tick;
    uint32_t respawn_tick;
    uint32_t combo_tick[2];
    uint32_t soul_tick[3];
    uint32_t last_soul_dmg, last_soul_drain;
    uint16_t home_x, home_y;
    uint8_t init, awake, attack_count, combo_pending, souls_active, pool_n, pad[2];
    uint8_t soul_style[3], soul_done[3], pad2[2];
    WorldSbPool pools[WORLD_SB_MAX_POOLS];
} WorldSbCerb;

typedef struct {
    uint32_t boss_npc;
    uint32_t respawn_tick;
    uint32_t vent_tick;
    uint32_t flame_end_tick;
    uint32_t flame_trail_tick;
    uint16_t flame_x[WORLD_SB_MAX_FLAME];
    uint16_t flame_y[WORLD_SB_MAX_FLAME];
    uint8_t active, phase, dr_active, empowered, cur_style, style_count, phase_attacks, total_attacks;
    uint8_t pool_n, bolt_n, flame_n, last_special;
    WorldSbPool pools[WORLD_SB_MAX_POOLS];
    WorldSbBolt bolts[WORLD_SB_MAX_BOLTS];
} WorldSbHydra;

struct WorldSlayerBosses {
    WorldSbKraken kraken;
    WorldSbSire sire[WORLD_SB_SIRE_CHAMBERS];
    WorldSbCerb cerb[WORLD_SB_CERB_CHAMBERS];
    uint32_t hydra_cap;
    uint32_t pad;
};

static inline WorldSbHydra* world_sb_hydras(WorldSlayerBosses* sb) { return (WorldSbHydra*)(sb + 1); }
static inline const WorldSbHydra* world_sb_hydras_c(const WorldSlayerBosses* sb) { return (const WorldSbHydra*)(sb + 1); }

/* Custom OsrsNpcCombat profiles for bosses/minions not in OSRS_NPC_DEFS. */
static const OsrsNpcCombat WORLD_SB_COMBAT_KRAKEN = {
    1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 130, 300, 300, 300, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat WORLD_SB_COMBAT_TENTACLE = {
    1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -15, 270, 270, 270, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat WORLD_SB_COMBAT_CERB = {
    220, 220, 100, 220, 220, 50, 0, 50, 0, 50, 0, 50, 100, 25, 65, 100, 100, 100, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat WORLD_SB_COMBAT_SIRE_P3B = {
    180, 136, 250, 200, 1, 65, 0, 0, 0, 0, 0, 20, 30, 25, -40, 30, 30, 30, 125, 0, 0xFF, 0
};
static const OsrsNpcCombat WORLD_SB_COMBAT_SIRE_SPAWN = {
    40, 40, 30, 1, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat WORLD_SB_COMBAT_SIRE_SCION = {
    120, 120, 80, 1, 120, 0, 0, 0, 0, 0, 0, 20, 20, 20, 20, 20, 20, 20, 0, 0, 0xFF, 0
};

/* Hydra Chemical Vent tiles: 0 Red (SE, weakens Poison P0), 1 Green (NE, weakens Lightning P1), 2 Blue (NW, weakens Flame P2). */
static const uint16_t WORLD_SB_HYDRA_VENTS[3][2] = {
    {1371, 10263},
    {1371, 10272},
    {1362, 10272},
};

/* ---- helpers ---- */

static inline int world_slayer_boss_owned_npc(uint16_t npc) {
    return npc == WORLD_NPC_HYDRA_POISON || npc == WORLD_NPC_SIRE_SPAWN || npc == WORLD_NPC_SIRE_SCION ||
           npc == WORLD_NPC_CERB_SOUL_RANGED || npc == WORLD_NPC_CERB_SOUL_MAGIC || npc == WORLD_NPC_CERB_SOUL_MELEE;
}

static inline int world_sb_has_task(const WorldAgent* a, WorldSlayerBossKind kind) {
    if (!a->slayer.count || !a->slayer.task) return 0;
    if (kind == WORLD_SB_KRAKEN && a->slayer.task == WORLD_SLAYER_TASK_CAVE_KRAKEN) return 1;
    if (a->slayer.task >= WORLD_SLAYER_TASK_COUNT) return 0;
    uint16_t cid = WORLD_SLAYER_TASKS[a->slayer.task].cache_id;
    switch (kind) {
        case WORLD_SB_KRAKEN: return cid == WORLD_SLAYER_TASK_CID_KRAKEN;
        case WORLD_SB_SIRE: return cid == WORLD_SLAYER_TASK_CID_ABYSSAL;
        case WORLD_SB_CERBERUS: return cid == WORLD_SLAYER_TASK_CID_HELLHOUNDS;
        case WORLD_SB_THERMY: return cid == WORLD_SLAYER_TASK_CID_SMOKE;
        case WORLD_SB_HYDRA: return cid == WORLD_SLAYER_TASK_CID_HYDRAS;
        default: return 0;
    }
}

static inline int world_sb_req_level(WorldSlayerBossKind kind) {
    switch (kind) {
        case WORLD_SB_KRAKEN: return 87;
        case WORLD_SB_SIRE: return 85;
        case WORLD_SB_CERBERUS: return 91;
        case WORLD_SB_THERMY: return 93;
        case WORLD_SB_HYDRA: return 95;
        default: return 1;
    }
}

static inline int world_sb_gate_check(const WorldAgent* a, WorldSlayerBossKind kind) {
    return a->p.current[OSRS_SKILL_SLAYER] >= world_sb_req_level(kind) && world_sb_has_task(a, kind);
}

static inline int world_sb_gate_msg(World* w, uint32_t agent, WorldSlayerBossKind kind) {
    const WorldAgent* a = &w->agents[agent];
    if (a->p.current[OSRS_SKILL_SLAYER] < world_sb_req_level(kind)) {
        w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
        return 0;
    }
    if (!world_sb_has_task(a, kind)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return 1;
}

static inline WorldSlayerBossKind world_sb_kind_of_npc_id(uint16_t nid) {
    switch (nid) {
        case WORLD_NPC_KRAKEN_AWAKE:
        case WORLD_NPC_KRAKEN_WHIRLPOOL:
        case WORLD_NPC_KRAKEN_TENT_WHIRL:
        case WORLD_NPC_KRAKEN_TENTACLE:
            return WORLD_SB_KRAKEN;
        case WORLD_NPC_SIRE_SLEEPING:
        case WORLD_NPC_SIRE_STUNNED:
        case WORLD_NPC_SIRE_P1_AWAKE:
        case WORLD_NPC_SIRE_P2:
        case WORLD_NPC_SIRE_P3:
        case WORLD_NPC_SIRE_P3B:
        case WORLD_NPC_SIRE_RESP:
        case WORLD_NPC_SIRE_SPAWN:
        case WORLD_NPC_SIRE_SCION:
            return WORLD_SB_SIRE;
        case WORLD_NPC_CERB_AWAKE:
        case WORLD_NPC_CERB_SLEEPING:
        case WORLD_NPC_CERB_SOUL_RANGED:
        case WORLD_NPC_CERB_SOUL_MAGIC:
        case WORLD_NPC_CERB_SOUL_MELEE:
            return WORLD_SB_CERBERUS;
        case WORLD_NPC_THERMY:
            return WORLD_SB_THERMY;
        case WORLD_NPC_HYDRA_POISON:
        case WORLD_NPC_HYDRA_LIGHTNING:
        case WORLD_NPC_HYDRA_FLAME:
        case WORLD_NPC_HYDRA_ENRAGED:
            return WORLD_SB_HYDRA;
        default:
            return WORLD_SB_NONE;
    }
}

static inline int world_slayer_boss_owns_npc(const World* w, uint32_t i) {
    if (!w->combat.slayer_boss_n) return 0;
    uint16_t nid = world_npc_type(w, i);
    return nid == WORLD_NPC_KRAKEN_AWAKE || nid == WORLD_NPC_KRAKEN_WHIRLPOOL || nid == WORLD_NPC_KRAKEN_TENT_WHIRL ||
           nid == WORLD_NPC_KRAKEN_TENTACLE || nid == WORLD_NPC_CERB_AWAKE || nid == WORLD_NPC_CERB_SLEEPING ||
           nid == WORLD_NPC_CERB_SOUL_RANGED || nid == WORLD_NPC_CERB_SOUL_MAGIC || nid == WORLD_NPC_CERB_SOUL_MELEE ||
           nid == WORLD_NPC_SIRE_SPAWN || nid == WORLD_NPC_SIRE_SCION;
}

static inline int world_sb_is_def_boss(uint16_t nid) {
    return nid == WORLD_NPC_SIRE_SLEEPING || nid == WORLD_NPC_SIRE_RESP || nid == WORLD_NPC_THERMY || nid == WORLD_NPC_HYDRA_POISON;
}

static inline int world_sb_is_custom_static_npc(const World* w, uint32_t i) {
    uint16_t nid = world_npc_type(w, i);
    return nid == WORLD_NPC_KRAKEN_AWAKE || nid == WORLD_NPC_KRAKEN_WHIRLPOOL || nid == WORLD_NPC_KRAKEN_TENT_WHIRL ||
           nid == WORLD_NPC_KRAKEN_TENTACLE || nid == WORLD_NPC_CERB_AWAKE || nid == WORLD_NPC_CERB_SLEEPING;
}

static inline void world_sb_award_custom_slayer_kill(World* w, uint32_t agent, uint32_t npc_idx,
                                                     WorldSlayerBossKind kind, uint32_t xp_tenths, uint32_t drop_tile) {
    WorldSlayer* s = &w->agents[agent].slayer;
    if (!world_sb_has_task(&w->agents[agent], kind)) return;
    const WorldNpc* n = &w->npcs[npc_idx];
    int wild = s->master && WORLD_SLAYER_MASTERS[s->master - 1].kind == WORLD_SLAYER_WILDERNESS;
    if ((wild && !(osrs_world_area(w->s, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDERNESS)) ||
        !world_slayer_in_area(w, s, npc_idx))
        return;
    w_stat_advance(w, agent, OSRS_SKILL_SLAYER, xp_tenths);
    if (s->master && WORLD_SLAYER_MASTERS[s->master - 1].kind == WORLD_SLAYER_KONAR) {
        uint16_t def = w->combat.npc[npc_idx].def;
        int drop_key;
        if (def != WORLD_NONE16) {
            drop_key = world_slayer_key_drops(w, agent, def, 0);
        } else {
            int L = kind == WORLD_SB_KRAKEN ? 291 : kind == WORLD_SB_CERBERUS ? 318 : 100;
            uint32_t denom = L < 100 ? (uint32_t)(100 + (100 - L) * (100 - L) / 5) : (uint32_t)(120 - (L < 350 ? L : 350) / 5);
            int slayer_req = world_sb_req_level(kind) > 1;
            drop_key = w_random(w, agent, WORLD_RNG_SLAYER_KEY, denom * (slayer_req ? 5u : 1u)) < (slayer_req ? 6u : 1u);
        }
        if (drop_key) world_boss_loot_drop_at(w, agent, WORLD_SLAYER_KEY_OBJ, 1, drop_tile, 0);
    }
    if (--s->count) return;
    uint16_t* streak = wild ? &s->wild_streak : &s->streak;
    (*streak)++;
    if (s->master) {
        uint32_t points = s->points + world_slayer_points(WORLD_SLAYER_MASTERS[s->master - 1].points, *streak);
        s->points = points < WORLD_SLAYER_MAX_POINTS ? points : WORLD_SLAYER_MAX_POINTS;
    }
    s->task = s->master = s->area = 0;
}

static inline int world_sb_hydra_in_arena(const WorldAgent* a) {
    return a->plane == 0 && a->p.x >= WORLD_SB_HYDRA_X0 && a->p.x <= WORLD_SB_HYDRA_X1 &&
           a->p.y >= WORLD_SB_HYDRA_Y0 && a->p.y <= WORLD_SB_HYDRA_Y1;
}

static inline int world_sb_hydra_open(const World* w, uint32_t x, uint32_t y) {
    if (x < WORLD_SB_HYDRA_X0 || x > WORLD_SB_HYDRA_X1 || y < WORLD_SB_HYDRA_Y0 || y > WORLD_SB_HYDRA_Y1) return 0;
    return !(world_flags(w, x, y, 0) & OSRS_WORLD_FLOOR_BLOCKED);
}

static inline int world_sb_kraken_in_cove(const WorldAgent* a) {
    return a->plane == 0 && a->p.x >= 2268 && a->p.x <= 2292 && a->p.y >= 10021 && a->p.y <= 10044;
}

__attribute__((cold, noinline)) static WorldSlayerBosses* world_sb_ensure(World* w) {
    if (w->combat.slayer_boss) return w->combat.slayer_boss;
    uint32_t n = w->agent_count ? w->agent_count : 1;
    WorldSlayerBosses* sb = (WorldSlayerBosses*)calloc(1, sizeof(WorldSlayerBosses) + (size_t)n * sizeof(WorldSbHydra));
    if (!sb) world_abort("world slayer boss allocation failed");
    sb->hydra_cap = n;
    WorldSbHydra* hy = world_sb_hydras(sb);
    for (uint32_t k = 0; k < n; k++) hy[k].boss_npc = WORLD_NONE32;
    sb->kraken.boss_idx = WORLD_NONE32;
    sb->kraken.target_agent = WORLD_NO_AGENT;
    for (int k = 0; k < 4; k++) sb->kraken.tent_idx[k] = WORLD_NONE32;
    for (int c = 0; c < WORLD_SB_SIRE_CHAMBERS; c++) {
        sb->sire[c].sire_idx = WORLD_NONE32;
        sb->sire[c].target_agent = WORLD_NO_AGENT;
        for (int k = 0; k < 4; k++) sb->sire[c].resp_idx[k] = WORLD_NONE32;
        for (int k = 0; k < WORLD_SB_MAX_SPAWNS; k++) sb->sire[c].spawn_idx[k] = WORLD_NONE32;
    }
    for (int c = 0; c < WORLD_SB_CERB_CHAMBERS; c++) {
        sb->cerb[c].boss_idx = WORLD_NONE32;
        sb->cerb[c].target_agent = WORLD_NO_AGENT;
        for (int k = 0; k < 3; k++) sb->cerb[c].soul_idx[k] = WORLD_NONE32;
    }
    w->combat.slayer_boss = sb;
    w->combat.slayer_boss_n = 1;
    return sb;
}

/* ---- Kraken ---- */

static inline void world_sb_kraken_init(World* w, WorldSbKraken* kr) {
    if (kr->init) return;
    kr->init = 1;
    int tn = 0;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        uint16_t id = w->s->npc_spawns[i].npc;
        if (id == WORLD_NPC_KRAKEN_WHIRLPOOL) {
            kr->boss_idx = i;
            w->npcs[i].size = 4;
            w->npcs[i].flags |= WORLD_NPC_SCRIPTED;
        } else if (id == WORLD_NPC_KRAKEN_TENT_WHIRL && tn < 4) {
            kr->tent_idx[tn++] = i;
            w->npcs[i].size = 2;
            w->npcs[i].flags |= WORLD_NPC_SCRIPTED;
        }
    }
}

static inline void world_sb_kraken_reset(World* w, WorldSbKraken* kr) {
    kr->awake = 0;
    kr->target_agent = WORLD_NO_AGENT;
    if (kr->boss_idx != WORLD_NONE32) {
        uint32_t bi = kr->boss_idx;
        w->npc_type[bi] = WORLD_NPC_KRAKEN_WHIRLPOOL;
        w->npcs[bi].flags &= (uint8_t)~WORLD_NPC_CHANGED;
        w->npcs[bi].mode = WORLD_NPC_WANDER;
        w->combat.npc[bi].hp = 255;
        w->combat.npc[bi].target = WORLD_NO_AGENT;
        world_npc_active_set(w, bi);
        world_hero_release(w, bi);
    }
    for (int k = 0; k < 4; k++) {
        kr->tent_awake[k] = 0;
        if (kr->tent_idx[k] != WORLD_NONE32) {
            uint32_t ti = kr->tent_idx[k];
            w->npc_type[ti] = WORLD_NPC_KRAKEN_TENT_WHIRL;
            w->npcs[ti].flags &= (uint8_t)~WORLD_NPC_CHANGED;
            w->npcs[ti].mode = WORLD_NPC_WANDER;
            w->combat.npc[ti].hp = 120;
            w->combat.npc[ti].target = WORLD_NO_AGENT;
            world_hero_release(w, ti);
        }
    }
}

static inline void world_sb_kraken_wake_tent(World* w, WorldSbKraken* kr, int k, uint32_t agent) {
    uint32_t ti = kr->tent_idx[k];
    if (ti == WORLD_NONE32 || kr->tent_awake[k]) return;
    kr->tent_awake[k] = 1;
    kr->target_agent = agent;
    kr->tent_atk_tick[k] = w->tick + 4u;
    world_npc_show(w, ti, WORLD_NPC_KRAKEN_TENTACLE);
    w->npcs[ti].mode = WORLD_NPC_COMBAT;
    w->combat.npc[ti].hp = 120;
    w->combat.npc[ti].target = agent;
    world_npc_active_set(w, ti);
    world_npc_combat_activate(w, ti);
}

static inline void world_sb_kraken_wake_boss(World* w, WorldSbKraken* kr, uint32_t agent) {
    uint32_t bi = kr->boss_idx;
    if (bi == WORLD_NONE32 || kr->awake) return;
    kr->awake = 1;
    kr->target_agent = agent;
    kr->boss_atk_tick = w->tick + 4u;
    world_npc_show(w, bi, WORLD_NPC_KRAKEN_AWAKE);
    w->npcs[bi].mode = WORLD_NPC_COMBAT;
    w->combat.npc[bi].hp = 255;
    w->combat.npc[bi].target = agent;
    world_npc_active_set(w, bi);
    world_npc_combat_activate(w, bi);
}

static inline int world_sb_kraken_roll_loot(uint64_t seed, uint32_t tick, uint32_t bi, WorldDrop* out) {
    int n = 0;
    uint64_t r0 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS);
    uint64_t r1 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 1);
    uint64_t r2 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 2);
    uint64_t r3 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 3);
    if (!world_rng_below(r0, 400)) {
        out[n].obj = WORLD_OBJ_KRAKEN_TENTACLE;
        out[n++].count = 1;
    } else if (!world_rng_below(r1, 512)) {
        out[n].obj = WORLD_OBJ_TRIDENT_FULL;
        out[n++].count = 1;
    } else {
        static const uint16_t MAIN_OBJ[10] = {995, 385, 1392, 560, 562, 555, 1127, 2364, 1403, 565};
        static const uint32_t MAIN_QTY[10] = {15000, 5, 10, 150, 250, 400, 1, 2, 1, 60};
        uint32_t pick = world_rng_below(r1, 10);
        out[n].obj = MAIN_OBJ[pick];
        out[n++].count = MAIN_QTY[pick];
    }
    if (!world_rng_below(r2, 1000)) {
        out[n].obj = WORLD_OBJ_JAR_OF_DIRT;
        out[n++].count = 1;
    }
    if (!world_rng_below(r3, 3000)) {
        out[n].obj = WORLD_OBJ_PET_KRAKEN;
        out[n++].count = 1;
    }
    return n;
}

static inline uint32_t world_sb_kraken_drop_loot(World* w, uint32_t hero, uint32_t bi) {
    const WorldAgent* a = &w->agents[hero];
    uint32_t tile = world_sb_kraken_in_cove(a) ? osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, 0)
                                               : osrs_world_pack_tile(2280, 10031, 0);
    WorldDrop drops[4];
    int n = world_sb_kraken_roll_loot(w->seed, w->tick, bi, drops);
    for (int k = 0; k < n; k++) world_boss_loot_drop_at(w, hero, drops[k].obj, drops[k].count, tile, 0);
    return tile;
}

static inline void world_sb_kraken_tick(World* w, WorldSbKraken* kr) {
    if (!kr->init) return;
    if (kr->respawn_tick && w->tick >= kr->respawn_tick) {
        kr->respawn_tick = 0;
        world_sb_kraken_reset(w, kr);
        return;
    }
    if (!kr->awake && !(kr->tent_awake[0] | kr->tent_awake[1] | kr->tent_awake[2] | kr->tent_awake[3])) return;
    if (kr->target_agent == WORLD_NO_AGENT || !w->agents[kr->target_agent].placed ||
        w->agents[kr->target_agent].c.life != WORLD_LIFE_ALIVE || !world_sb_kraken_in_cove(&w->agents[kr->target_agent])) {
        world_sb_kraken_reset(w, kr);
        return;
    }
    uint32_t ag = kr->target_agent;
    WorldAgent* a = &w->agents[ag];
    WorldWorn worn = world_worn(a);
    int def_roll = world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0);
    if (kr->awake && kr->boss_idx != WORLD_NONE32 && w->tick >= kr->boss_atk_tick) {
        kr->boss_atk_tick = w->tick + 4u;
        uint32_t bi = kr->boss_idx;
        const WorldNpc* n = &w->npcs[bi];
        int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 10);
        int att_roll = osrs_npc_attack_roll(150, 0);
        int dmg = encounter_npc_roll_attack(att_roll, def_roll, 28, &st);
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
        world_npc_hit_in_cue(a, bi, land, dmg, ATTACK_STYLE_NONE, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, ag, WORLD_SWING_NPC, 0, 0, land, WORLD_CUE_MAGIC);
        a->c.pvn_last = w->tick;
        a->c.aggr_npc = bi;
    }
    for (int k = 0; k < 4; k++) {
        uint32_t ti = kr->tent_idx[k];
        if (!kr->tent_awake[k] || ti == WORLD_NONE32 || w->npcs[ti].mode == WORLD_NPC_DEAD || w->tick < kr->tent_atk_tick[k]) continue;
        kr->tent_atk_tick[k] = w->tick + 4u;
        const WorldNpc* n = &w->npcs[ti];
        int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | ti, WORLD_RNG_SLAYER_BOSS + 11 + (uint32_t)k);
        int att_roll = osrs_npc_attack_roll(80, 0);
        int dmg = encounter_npc_roll_attack(att_roll, def_roll, 2, &st);
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
        world_npc_hit_in_cue(a, ti, land, dmg, ATTACK_STYLE_NONE, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
    }
}

/* ---- Abyssal Sire ---- */

static inline int world_sb_sire_chamber_of(const World* w, uint32_t x, uint32_t y) {
    (void)w;
    int east = x >= 3040;
    int north = y >= 4815;
    return north ? (east ? 1 : 0) : (east ? 3 : 2);
}

static inline void world_sb_sire_init_chamber(World* w, WorldSlayerBosses* sb, int c) {
    WorldSbSire* s = &sb->sire[c];
    if (s->init) return;
    s->init = 1;
    int rn = 0;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        uint16_t id = w->s->npc_spawns[i].npc;
        if (id != WORLD_NPC_SIRE_SLEEPING && id != WORLD_NPC_SIRE_RESP) continue;
        uint32_t sx = osrs_world_tile_x(w->s->npc_spawns[i].tile);
        uint32_t sy = osrs_world_tile_y(w->s->npc_spawns[i].tile);
        if (world_sb_sire_chamber_of(w, sx, sy) != c) continue;
        if (id == WORLD_NPC_SIRE_SLEEPING) {
            s->sire_idx = i;
            s->home_x = (uint16_t)sx;
            s->home_y = (uint16_t)sy;
        } else if (rn < 4) {
            s->resp_idx[rn++] = i;
        }
    }
}

static inline int world_sb_sire_resp_alive(const World* w, const WorldSbSire* s) {
    int alive = 0;
    for (int k = 0; k < 4; k++) {
        uint32_t ri = s->resp_idx[k];
        if (ri != WORLD_NONE32 && w->npcs[ri].mode != WORLD_NPC_DEAD && w->npcs[ri].mode != WORLD_NPC_DYING) alive++;
    }
    return alive;
}

static inline void world_sb_sire_clear_spawns(World* w, WorldSbSire* s) {
    for (uint8_t k = 0; k < s->spawn_n; k++) {
        uint32_t si = s->spawn_idx[k];
        if (si != WORLD_NONE32 && world_npc_active(w, si)) world_boss_despawn_npc(w, si, 0);
        s->spawn_idx[k] = WORLD_NONE32;
    }
    s->spawn_n = 0;
    s->pool_n = 0;
    s->explode_armed = 0;
}

static inline void world_sb_sire_spawn_minion(World* w, WorldSbSire* s, uint32_t agent, uint16_t x, uint16_t y) {
    if (s->spawn_n >= WORLD_SB_MAX_SPAWNS) return;
    uint32_t i = world_boss_spawn_npc(w, agent, WBOSS_SLAYER, WORLD_NPC_SIRE_SPAWN, x, y, 0, 1, 15, 0);
    w->owned[i - w->s->npc_spawn_count].move = OSRS_WORLD_MOVE_PASSTHRU;
    w->npcs[i].mode = WORLD_NPC_COMBAT;
    w->combat.npc[i].target = agent;
    uint8_t idx = s->spawn_n++;
    s->spawn_idx[idx] = i;
    s->spawn_mature_tick[idx] = w->tick + 20u;
    s->spawn_atk_tick[idx] = w->tick + 4u;
}

static inline void world_sb_sire_add_pool(World* w, WorldSbSire* s, uint16_t x, uint16_t y) {
    if (s->pool_n >= WORLD_SB_MAX_POOLS) return;
    WorldSbPool p;
    p.active_tick = w->tick + 2u;
    p.expire_tick = w->tick + 8u;
    p.x = x;
    p.y = y;
    s->pools[s->pool_n++] = p;
}

static inline void world_sb_sire_enter_phase2(World* w, WorldSbSire* s) {
    s->phase = 2;
    s->stun_until = 0;
    uint32_t si = s->sire_idx;
    if (si == WORLD_NONE32) return;
    world_npc_show(w, si, WORLD_NPC_SIRE_P2);
    WorldNpc* n = &w->npcs[si];
    uint32_t ny = s->home_y > 8 ? (uint32_t)s->home_y - 8u : (uint32_t)s->home_y;
    world_npc_move_to(w, n, s->home_x, ny, 0);
    w->combat.npc[si].action_clock = w->tick + 4u;
    if (s->target_agent != WORLD_NO_AGENT) {
        w->combat.npc[si].target = s->target_agent;
        n->mode = WORLD_NPC_COMBAT;
        world_npc_combat_activate(w, si);
    }
}

static inline void world_sb_sire_enter_phase3(World* w, WorldSbSire* s) {
    if (s->phase >= 3) return;
    s->phase = 3;
    s->p3_spawn_cd = 6;
    uint32_t si = s->sire_idx;
    world_npc_show(w, si, WORLD_NPC_SIRE_P3);
    WorldNpc* n = &w->npcs[si];
    uint32_t ny = s->home_y > 14 ? (uint32_t)s->home_y - 14u : (uint32_t)s->home_y;
    world_npc_move_to(w, n, s->home_x, ny, 0);
    if (s->target_agent != WORLD_NO_AGENT) {
        world_sb_sire_spawn_minion(w, s, s->target_agent, (uint16_t)(n->x + 1), (uint16_t)(n->y - 1));
        world_sb_sire_spawn_minion(w, s, s->target_agent, (uint16_t)(n->x + 4), (uint16_t)(n->y - 1));
    }
}

static inline void world_sb_sire_enter_phase3b(World* w, WorldSbSire* s) {
    if (s->phase >= 4) return;
    s->phase = 4;
    uint32_t si = s->sire_idx;
    /* Morph to 5891 (Phase 3B); world_slayer_boss_npc_combat applies P3B defence drop
       (stab 20, slash 30, crush 25, magic -40, ranged 30). */
    world_npc_show(w, si, WORLD_NPC_SIRE_P3B);
    const WorldNpc* n = &w->npcs[si];
    s->explode_armed = 1;
    s->explode_tick = w->tick + 4u;
    s->explode_x = (uint16_t)(n->x + 2);
    s->explode_y = (uint16_t)(n->y - 1);
    if (s->target_agent != WORLD_NO_AGENT) {
        uint32_t ag = s->target_agent;
        if (w->agents[ag].placed && w->agents[ag].c.life == WORLD_LIFE_ALIVE)
            w_teleport(w, ag, osrs_world_pack_tile(s->explode_x, s->explode_y, 0));
        world_sb_sire_spawn_minion(w, s, ag, (uint16_t)(n->x + 1), (uint16_t)(n->y - 2));
        world_sb_sire_spawn_minion(w, s, ag, (uint16_t)(n->x + 4), (uint16_t)(n->y - 2));
    }
}

static inline void world_sb_sire_reset(World* w, WorldSbSire* s) {
    world_sb_sire_clear_spawns(w, s);
    s->phase = 0;
    s->stun_until = 0;
    s->target_agent = WORLD_NO_AGENT;
    if (s->sire_idx != WORLD_NONE32) {
        uint32_t si = s->sire_idx;
        w->npc_type[si] = WORLD_NPC_SIRE_SLEEPING;
        w->npcs[si].flags &= (uint8_t)~WORLD_NPC_CHANGED;
        if (w->npcs[si].mode != WORLD_NPC_DEAD) world_npc_move_to(w, &w->npcs[si], s->home_x, s->home_y, 0);
    }
    for (int k = 0; k < 4; k++) {
        uint32_t ri = s->resp_idx[k];
        if (ri == WORLD_NONE32) continue;
        if (w->npcs[ri].mode == WORLD_NPC_DEAD || w->npcs[ri].mode == WORLD_NPC_DYING) {
            w->npcs[ri].mode = WORLD_NPC_WANDER;
            w->npcs[ri].respawn_tick = 0;
            world_occupy(w, w->npcs[ri].x, w->npcs[ri].y, 0, w->npcs[ri].size, 1, 1);
        }
        w->combat.npc[ri].hp = OSRS_NPC_DEFS[w->combat.npc[ri].def].hp;
        world_npc_active_set(w, ri);
    }
}

static inline void world_sb_sire_tick(World* w, WorldSbSire* s) {
    if (!s->init || s->sire_idx == WORLD_NONE32) return;
    if (s->phase == 1 && s->stun_until && w->tick >= s->stun_until) {
        s->stun_until = 0;
        if (world_sb_sire_resp_alive(w, s) > 0) {
            s->phase = 0;
            world_npc_show(w, s->sire_idx, WORLD_NPC_SIRE_SLEEPING);
        }
    }
    for (uint8_t p = 0; p < s->pool_n;) {
        if (w->tick >= s->pools[p].expire_tick) s->pools[p] = s->pools[--s->pool_n];
        else p++;
    }
    if (s->explode_armed && w->tick >= s->explode_tick) {
        s->explode_armed = 0;
        if (s->target_agent != WORLD_NO_AGENT) {
            const WorldAgent* a = &w->agents[s->target_agent];
            const WorldNpc* n = &w->npcs[s->sire_idx];
            int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
            if (dist <= 2) {
                uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | s->sire_idx, WORLD_RNG_SLAYER_BOSS + 40);
                int max_d = dist <= 1 ? 72 : 36;
                int dmg = 20 + (int)encounter_rand_int(&st, max_d - 19);
                world_boss_damage_agent(w, s->target_agent, dmg, s->sire_idx, 1);
            }
        }
    }
    for (uint8_t k = 0; k < s->spawn_n;) {
        uint32_t si = s->spawn_idx[k];
        if (si == WORLD_NONE32 || w->npcs[si].mode == WORLD_NPC_DEAD || !world_npc_active(w, si)) {
            s->spawn_n--;
            s->spawn_idx[k] = s->spawn_idx[s->spawn_n];
            s->spawn_mature_tick[k] = s->spawn_mature_tick[s->spawn_n];
            s->spawn_atk_tick[k] = s->spawn_atk_tick[s->spawn_n];
            continue;
        }
        if (world_npc_type(w, si) == WORLD_NPC_SIRE_SPAWN && w->tick >= s->spawn_mature_tick[k]) {
            world_npc_show(w, si, WORLD_NPC_SIRE_SCION);
            w->combat.npc[si].hp = 50;
        }
        uint32_t ag = s->target_agent;
        if (ag != WORLD_NO_AGENT && w->agents[ag].placed && w->agents[ag].c.life == WORLD_LIFE_ALIVE) {
            WorldNpc* sn = &w->npcs[si];
            WorldAgent* a = &w->agents[ag];
            if (world_cheb(sn->x, sn->y, a->p.x, a->p.y) > 1)
                world_boss_step_toward(w, si, a->p.x, a->p.y, 0, 0);
            if (w->tick >= s->spawn_atk_tick[k]) {
                s->spawn_atk_tick[k] = w->tick + 4u;
                int is_scion = world_npc_type(w, si) == WORLD_NPC_SIRE_SCION;
                uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | si, WORLD_RNG_SLAYER_BOSS + 50 + k);
                WorldWorn worn = world_worn(a);
                int att = osrs_npc_attack_roll(is_scion ? 120 : 40, 0);
                int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, MELEE_STYLE_SLASH), is_scion ? 15 : 6, &st);
                dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MELEE).frozen_damage;
                int hp = a->p.current[OSRS_SKILL_HITPOINTS];
                if (dmg > hp) dmg = hp;
                world_npc_hit_in(a, si, w->tick + 1u, dmg, ATTACK_STYLE_MELEE, 0);
            }
        }
        k++;
    }
}

static inline void world_sb_sire_fight(World* w, uint32_t i) {
    WorldSlayerBosses* sb = world_sb_ensure(w);
    const WorldNpc* n = &w->npcs[i];
    int cid = world_sb_sire_chamber_of(w, n->x, n->y);
    world_sb_sire_init_chamber(w, sb, cid);
    WorldSbSire* s = &sb->sire[cid];
    WorldNpcCombat* c = &w->combat.npc[i];
    if (s->phase < 2 || w->tick < c->action_clock) return;
    uint32_t ag = c->target != WORLD_NO_AGENT ? c->target : s->target_agent;
    if (ag == WORLD_NO_AGENT || !w->agents[ag].placed || w->agents[ag].c.life != WORLD_LIFE_ALIVE) return;
    s->target_agent = ag;
    WorldAgent* a = &w->agents[ag];
    const OsrsNpcCombat* nc = s->phase >= 4 ? &WORLD_SB_COMBAT_SIRE_P3B : &OSRS_NPC_COMBAT[c->def];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_SLAYER_BOSS + 60);
    int dmg = world_boss_npc_roll_hit_agent(w, ag, world_npc_att_level(c), nc->att_bonus_melee,
                                            ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, 66, 60, &st);
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;
    world_npc_hit_in(a, i, w->tick + 1u, dmg, ATTACK_STYLE_MELEE, 0);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, ag, WORLD_SWING_NPC, 0, 0, w->tick + 1u, WORLD_CUE_MELEE);
    if (encounter_rand_int(&st, 3) == 0) world_sb_sire_add_pool(w, s, (uint16_t)a->p.x, (uint16_t)a->p.y);
    if (s->phase >= 3 && s->spawn_n < WORLD_SB_MAX_SPAWNS) {
        if (s->p3_spawn_cd == 0) {
            world_sb_sire_spawn_minion(w, s, ag, (uint16_t)(n->x + 2), (uint16_t)(n->y - 1));
            s->p3_spawn_cd = 2;
        } else {
            s->p3_spawn_cd--;
        }
    }
    c->action_clock = w->tick + OSRS_NPC_DEFS[c->def].attack_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
}

static inline uint16_t world_sb_next_bludgeon_piece(const World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    static const uint16_t PIECES[3] = {WORLD_OBJ_BLUDGEON_CLAW, WORLD_OBJ_BLUDGEON_SPINE, WORLD_OBJ_BLUDGEON_AXON};
    uint32_t best_c = 0xFFFFFFFFu;
    uint16_t best_o = PIECES[0];
    for (int k = 0; k < 3; k++) {
        uint32_t cnt = osrs_obj_inv_count(&a->inv, PIECES[k]);
        if (w->banks) {
            for (uint16_t b = 0; b < w->banks[agent].used; b++)
                if (w->banks[agent].obj[b] == PIECES[k]) cnt += w->banks[agent].count[b];
        }
        if (cnt < best_c) best_c = cnt, best_o = PIECES[k];
    }
    return best_o;
}

static inline void world_sb_font_offer(World* w, uint32_t agent) {
    if (!w_inv_del(w, agent, WORLD_OBJ_UNSIRED, 1)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    uint32_t r = w_random(w, agent, WORLD_RNG_SLAYER_BOSS + 70, 128);
    uint16_t reward;
    if (r < 62) reward = world_sb_next_bludgeon_piece(w, agent);
    else if (r < 88) reward = WORLD_OBJ_ABYSSAL_DAGGER;
    else if (r < 101) reward = WORLD_OBJ_JAR_OF_MIASMA;
    else if (r < 113) reward = WORLD_OBJ_ABYSSAL_WHIP;
    else if (r < 123) reward = WORLD_OBJ_ABYSSAL_HEAD;
    else reward = WORLD_OBJ_ABYSSAL_ORPHAN;
    w_give(w, agent, reward, 1);
}

/* ---- Cerberus ---- */

static inline int world_sb_cerb_chamber_of(uint32_t x, uint32_t y) {
    if (y >= 1280) return 1; /* North */
    return x >= 1330 ? 2 : 0; /* East : West */
}

static inline int world_sb_cerb_in_chamber(const WorldAgent* a, const WorldSbCerb* cb) {
    return a->plane == 0 && a->p.x >= (int)cb->home_x - 10 && a->p.x <= (int)cb->home_x + 14 &&
           a->p.y >= (int)cb->home_y - 24 && a->p.y <= (int)cb->home_y + 12;
}

static inline void world_sb_cerb_init(World* w, WorldSlayerBosses* sb, int c) {
    WorldSbCerb* cb = &sb->cerb[c];
    if (cb->init) return;
    cb->init = 1;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        if (w->s->npc_spawns[i].npc != WORLD_NPC_CERB_SLEEPING) continue;
        uint32_t sx = osrs_world_tile_x(w->s->npc_spawns[i].tile);
        uint32_t sy = osrs_world_tile_y(w->s->npc_spawns[i].tile);
        if (world_sb_cerb_chamber_of(sx, sy) != c) continue;
        cb->boss_idx = i;
        cb->home_x = (uint16_t)sx;
        cb->home_y = (uint16_t)sy;
        w->npcs[i].size = 5;
        w->npcs[i].flags |= WORLD_NPC_SCRIPTED;
        w->combat.npc[i].hp = 600;
        break;
    }
}

static inline void world_sb_cerb_clear_souls(World* w, WorldSbCerb* cb) {
    for (int k = 0; k < 3; k++) {
        uint32_t si = cb->soul_idx[k];
        if (si != WORLD_NONE32 && world_npc_active(w, si)) world_boss_despawn_npc(w, si, 0);
        cb->soul_idx[k] = WORLD_NONE32;
        cb->soul_done[k] = 0;
    }
    cb->souls_active = 0;
}

static inline void world_sb_cerb_reset(World* w, WorldSbCerb* cb) {
    world_sb_cerb_clear_souls(w, cb);
    cb->awake = 0;
    cb->attack_count = 0;
    cb->combo_pending = 0;
    cb->pool_n = 0;
    cb->target_agent = WORLD_NO_AGENT;
    if (cb->boss_idx != WORLD_NONE32) {
        uint32_t bi = cb->boss_idx;
        w->npc_type[bi] = WORLD_NPC_CERB_SLEEPING;
        w->npcs[bi].flags &= (uint8_t)~WORLD_NPC_CHANGED;
        w->npcs[bi].mode = WORLD_NPC_WANDER;
        w->combat.npc[bi].hp = 600;
        w->combat.npc[bi].target = WORLD_NO_AGENT;
        world_npc_active_set(w, bi);
        world_hero_release(w, bi);
    }
}

static inline void world_sb_cerb_wake(World* w, WorldSbCerb* cb, uint32_t agent) {
    if (cb->awake || cb->boss_idx == WORLD_NONE32) return;
    uint32_t bi = cb->boss_idx;
    cb->awake = 1;
    cb->target_agent = agent;
    cb->attack_count = 0;
    cb->atk_tick = w->tick + 1u;
    world_npc_show(w, bi, WORLD_NPC_CERB_AWAKE);
    w->npcs[bi].mode = WORLD_NPC_COMBAT;
    w->combat.npc[bi].hp = 600;
    w->combat.npc[bi].target = agent;
    world_npc_active_set(w, bi);
    world_npc_combat_activate(w, bi);
}

static inline void world_sb_cerb_throw_attack(World* w, uint32_t bi, uint32_t ag, int style, uint32_t* st) {
    WorldAgent* a = &w->agents[ag];
    const WorldNpc* n = &w->npcs[bi];
    WorldWorn worn = world_worn(a);
    int att = osrs_npc_attack_roll(220, 50);
    int def = world_player_def_roll(a, &worn, style, style == ATTACK_STYLE_MELEE ? MELEE_STYLE_SLASH : 0);
    int dmg = encounter_npc_roll_attack(att, def, 23, st);
    dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), style).frozen_damage;
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;
    int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    uint32_t land = style == ATTACK_STYLE_MELEE ? w->tick + 1u
                  : w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0,
                        style == ATTACK_STYLE_MAGIC ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : ENCOUNTER_PROJECTILE_DELAY_RANGED);
    uint8_t atk_cue = world_style_cue(style);
    world_npc_hit_in_cue(a, bi, land, dmg, style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, ag, WORLD_SWING_NPC, 0, 0, land, atk_cue);
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = bi;
}

static inline void world_sb_cerb_summon_souls(World* w, WorldSbCerb* cb, uint32_t ag, uint32_t* st) {
    static const uint8_t PERMS[6][3] = {
        {ATTACK_STYLE_RANGED, ATTACK_STYLE_MAGIC, ATTACK_STYLE_MELEE},
        {ATTACK_STYLE_RANGED, ATTACK_STYLE_MELEE, ATTACK_STYLE_MAGIC},
        {ATTACK_STYLE_MAGIC, ATTACK_STYLE_RANGED, ATTACK_STYLE_MELEE},
        {ATTACK_STYLE_MAGIC, ATTACK_STYLE_MELEE, ATTACK_STYLE_RANGED},
        {ATTACK_STYLE_MELEE, ATTACK_STYLE_RANGED, ATTACK_STYLE_MAGIC},
        {ATTACK_STYLE_MELEE, ATTACK_STYLE_MAGIC, ATTACK_STYLE_RANGED},
    };
    world_sb_cerb_clear_souls(w, cb);
    int p = (int)encounter_rand_int(st, 6);
    cb->souls_active = 1;
    for (int k = 0; k < 3; k++) {
        uint8_t style = PERMS[p][k];
        cb->soul_style[k] = style;
        cb->soul_done[k] = 0;
        cb->soul_tick[k] = w->tick + 6u + (uint32_t)(k * 2);
        uint16_t snpc = style == ATTACK_STYLE_RANGED ? WORLD_NPC_CERB_SOUL_RANGED
                      : style == ATTACK_STYLE_MAGIC ? WORLD_NPC_CERB_SOUL_MAGIC : WORLD_NPC_CERB_SOUL_MELEE;
        uint32_t si = world_boss_spawn_npc(w, ag, WBOSS_SLAYER, snpc, cb->home_x + 1 + k, cb->home_y + 6, 0, 1, 1, 0);
        cb->soul_idx[k] = si;
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | si, ag, WORLD_SWING_NPC, 0, 0, cb->soul_tick[k], world_style_cue(style));
    }
}

static inline void world_sb_cerb_spawn_lava(World* w, WorldSbCerb* cb, uint32_t ag, uint32_t* st) {
    const WorldAgent* a = &w->agents[ag];
    cb->pool_n = 0;
    WorldSbPool p;
    p.active_tick = w->tick + 2u;
    p.expire_tick = w->tick + 12u;
    p.x = (uint16_t)a->p.x;
    p.y = (uint16_t)a->p.y;
    cb->pools[cb->pool_n++] = p;
    for (int k = 0; k < 2 && cb->pool_n < WORLD_SB_MAX_POOLS; k++) {
        int ox = (int)encounter_rand_int(st, 7) - 3;
        int oy = (int)encounter_rand_int(st, 7) - 3;
        if (!ox && !oy) ox = 2;
        p.x = (uint16_t)(a->p.x + ox);
        p.y = (uint16_t)(a->p.y + oy);
        cb->pools[cb->pool_n++] = p;
    }
}

static inline int world_sb_cerb_roll_loot(uint64_t seed, uint32_t tick, uint32_t bi, WorldDrop* out) {
    int n = 0;
    out[n].obj = WORLD_OBJ_INFERNAL_ASHES;
    out[n++].count = 1;
    uint64_t r0 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 100);
    uint64_t r1 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 101);
    uint64_t r2 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 102);
    uint64_t r3 = world_rng(seed, tick, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 103);
    if (!world_rng_below(r0, 128)) {
        static const uint16_t CRYSTALS[4] = {
            WORLD_OBJ_PRIMORDIAL_CRYSTAL, WORLD_OBJ_PEGASIAN_CRYSTAL, WORLD_OBJ_ETERNAL_CRYSTAL, WORLD_OBJ_SMOULDERING_STONE
        };
        out[n].obj = CRYSTALS[world_rng_below(r1, 4)];
        out[n++].count = 1;
    } else {
        static const uint16_t MAIN_OBJ[8] = {1127, 1319, 1373, 554, 560, 565, 566, 995};
        static const uint32_t MAIN_QTY[8] = {1, 1, 1, 300, 100, 60, 100, 15000};
        uint32_t pick = world_rng_below(r1, 8);
        out[n].obj = MAIN_OBJ[pick];
        out[n++].count = MAIN_QTY[pick];
    }
    if (!world_rng_below(r2, 2000)) {
        out[n].obj = WORLD_OBJ_JAR_OF_SOULS;
        out[n++].count = 1;
    }
    if (!world_rng_below(r3, 3000)) {
        out[n].obj = WORLD_OBJ_HELLPUPPY;
        out[n++].count = 1;
    }
    return n;
}

static inline uint32_t world_sb_cerb_drop_loot(World* w, uint32_t hero, uint32_t bi) {
    const WorldNpc* n = &w->npcs[bi];
    uint32_t tile = osrs_world_pack_tile(n->x + 2, n->y - 1, 0);
    WorldDrop drops[5];
    int cnt = world_sb_cerb_roll_loot(w->seed, w->tick, bi, drops);
    for (int k = 0; k < cnt; k++) world_boss_loot_drop_at(w, hero, drops[k].obj, drops[k].count, tile, 0);
    return tile;
}

static inline void world_sb_cerb_tick(World* w, WorldSbCerb* cb) {
    if (!cb->init) return;
    if (cb->respawn_tick && w->tick >= cb->respawn_tick) {
        cb->respawn_tick = 0;
        world_sb_cerb_reset(w, cb);
        return;
    }
    for (uint8_t p = 0; p < cb->pool_n;) {
        if (w->tick >= cb->pools[p].expire_tick) cb->pools[p] = cb->pools[--cb->pool_n];
        else p++;
    }
    if (!cb->awake || cb->boss_idx == WORLD_NONE32) return;
    uint32_t ag = cb->target_agent;
    if (ag == WORLD_NO_AGENT || !w->agents[ag].placed || w->agents[ag].c.life != WORLD_LIFE_ALIVE ||
        !world_sb_cerb_in_chamber(&w->agents[ag], cb)) {
        world_sb_cerb_reset(w, cb);
        return;
    }
    uint32_t bi = cb->boss_idx;
    if (cb->combo_pending) {
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 110);
        if ((cb->combo_pending & 1u) && w->tick >= cb->combo_tick[0]) {
            cb->combo_pending &= (uint8_t)~1u;
            world_sb_cerb_throw_attack(w, bi, ag, ATTACK_STYLE_RANGED, &st);
        }
        if ((cb->combo_pending & 2u) && w->tick >= cb->combo_tick[1]) {
            cb->combo_pending &= (uint8_t)~2u;
            world_sb_cerb_throw_attack(w, bi, ag, ATTACK_STYLE_MELEE, &st);
        }
    }
    if (cb->souls_active) {
        int all_done = 1;
        WorldAgent* a = &w->agents[ag];
        for (int k = 0; k < 3; k++) {
            if (cb->soul_done[k]) continue;
            if (w->tick < cb->soul_tick[k]) {
                all_done = 0;
                continue;
            }
            cb->soul_done[k] = 1;
            OverheadPrayer over = osrs_prayer_overhead(a->c.prayers_on);
            if (encounter_prayer_correct_for_style(over, cb->soul_style[k])) {
                int spectral = a->worn.obj[OSRS_WEARPOS_LEFT_HAND] == WORLD_OBJ_SPECTRAL_SHIELD;
                int drain = spectral ? 15 : 30;
                int cur = a->p.current[OSRS_SKILL_PRAYER];
                int actual = cur < drain ? cur : drain;
                a->p.current[OSRS_SKILL_PRAYER] = (int16_t)(cur - actual);
                cb->last_soul_drain += (uint32_t)actual;
                if (!a->p.current[OSRS_SKILL_PRAYER]) {
                    world_prayers_set(a, 0);
                    a->c.prayers_on = 0;
                }
            } else {
                cb->last_soul_dmg += 30u;
                world_boss_damage_agent(w, ag, 30, bi, 1);
            }
        }
        if (all_done) world_sb_cerb_clear_souls(w, cb);
    }
    if (w->tick < cb->atk_tick) return;
    cb->attack_count++;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, WORLD_RNG_SLAYER_BOSS + 120);
    uint16_t hp = w->combat.npc[bi].hp;
    if (cb->attack_count == 1 || (cb->attack_count - 1) % 10 == 0) {
        world_sb_cerb_throw_attack(w, bi, ag, ATTACK_STYLE_MAGIC, &st);
        cb->combo_pending = 3;
        cb->combo_tick[0] = w->tick + 2u;
        cb->combo_tick[1] = w->tick + 4u;
        cb->atk_tick = w->tick + 6u;
    } else if (hp < 400 && cb->attack_count % 7 == 0 && !cb->souls_active) {
        world_sb_cerb_summon_souls(w, cb, ag, &st);
        cb->atk_tick = w->tick + 6u;
    } else if (hp < 200 && cb->attack_count % 5 == 0) {
        world_sb_cerb_spawn_lava(w, cb, ag, &st);
        cb->atk_tick = w->tick + 6u;
    } else {
        const WorldNpc* n = &w->npcs[bi];
        int dist = encounter_rect_distance(n->x, n->y, n->size, w->agents[ag].p.x, w->agents[ag].p.y, 1);
        int r = (int)encounter_rand_int(&st, dist <= 1 ? 3 : 2);
        int style = r == 0 ? ATTACK_STYLE_MAGIC : r == 1 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MELEE;
        world_sb_cerb_throw_attack(w, bi, ag, style, &st);
        cb->atk_tick = w->tick + 6u;
    }
}

/* ---- Thermonuclear Smoke Devil ---- */

static inline int world_sb_has_facemask(const WorldAgent* a) {
    uint16_t head = a->worn.obj[OSRS_WEARPOS_HAT];
    return head == WORLD_OBJ_FACEMASK || world_slayer_in(WORLD_SLAYER_HELM_OBJS, WORLD_SLAYER_HELM_OBJS_COUNT, head);
}

static inline void world_sb_thermy_fight(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (w->tick < c->action_clock) return;
    uint32_t ag = c->target;
    if (ag == WORLD_NO_AGENT) {
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    WorldAgent* a = &w->agents[ag];
    const WorldNpc* n = &w->npcs[i];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != n->plane) {
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    if (dist > d->attack_range) {
        world_boss_step_toward(w, i, a->p.x, a->p.y, 0, 0);
        c->action_clock = w->tick + 1u;
        return;
    }
    world_charge_combat(w, ag);
    WorldWorn worn = world_worn(a);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_SLAYER_BOSS + 150);
    int safe = world_sb_has_facemask(a);
    int dmg;
    if (!safe) {
        (void)world_slayer_npc_rule(a, i, c->def, w->tick);
        dmg = 5 + (int)encounter_rand_int(&st, 14); /* 5..18 guaranteed smoke damage piercing prayer */
    } else {
        int att = osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
        int def = world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0);
        dmg = encounter_npc_roll_attack(att, def, 8, &st);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MAGIC).frozen_damage;
    }
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;
    uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
    world_npc_hit_in_cue(a, i, land, dmg, ATTACK_STYLE_NONE, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, ag, WORLD_SWING_NPC, 0, 0, land, WORLD_CUE_MAGIC);
    c->action_clock = w->tick + d->attack_speed; /* rapid 2-tick speed */
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = w->tick + 1u;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
}

/* ---- Alchemical Hydra (Solo Instanced) ---- */

static inline uint32_t world_sb_hydra_spawn_boss(World* w, uint32_t agent) {
    uint32_t i = world_boss_spawn_npc_ex(w, agent, WBOSS_SLAYER, WORLD_NPC_HYDRA_POISON,
                                         WORLD_SB_HYDRA_SPAWN_X, WORLD_SB_HYDRA_SPAWN_Y, 0,
                                         0, 0, WBOSS_SPAWN_INSTANCED | WBOSS_SPAWN_USE_DEF);
    w->owned[i - w->s->npc_spawn_count].move = OSRS_WORLD_MOVE_PASSTHRU;
    WorldNpcCombat* c = &w->combat.npc[i];
    c->target = agent;
    c->action_clock = w->tick + 4u;
    w->npcs[i].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, i);
    return i;
}

__attribute__((cold, noinline)) static void world_sb_hydra_enter(World* w, uint32_t agent) {
    WorldSlayerBosses* sb = world_sb_ensure(w);
    WorldSbHydra* h = &world_sb_hydras(sb)[agent];
    if (h->active) return;
    memset(h, 0, sizeof(*h));
    h->active = 1;
    h->phase = 0;
    h->dr_active = 1;
    h->empowered = 0;
    h->cur_style = (uint8_t)(world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_SLAYER_BOSS + 200), 2) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED);
    h->vent_tick = w->tick + 5u;
    h->boss_npc = world_sb_hydra_spawn_boss(w, agent);
}

__attribute__((cold, noinline)) static void world_sb_hydra_leave(World* w, uint32_t agent) {
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (!sb || agent >= sb->hydra_cap) return;
    WorldSbHydra* h = &world_sb_hydras(sb)[agent];
    if (!h->active) return;
    world_boss_clear_instance_npc(w, &h->boss_npc);
    world_boss_clear_instance_drops(w, agent, WORLD_SB_HYDRA_X0, WORLD_SB_HYDRA_X1,
                                    WORLD_SB_HYDRA_Y0, WORLD_SB_HYDRA_Y1);
    memset(h, 0, sizeof(*h));
    h->boss_npc = WORLD_NONE32;
}

static inline void world_sb_hydra_start_poison(World* w, uint32_t agent, WorldSbHydra* h, uint32_t* st) {
    const WorldAgent* a = &w->agents[agent];
    h->last_special = 1;
    h->pool_n = 0;
    WorldSbPool p;
    p.active_tick = w->tick + 2u;
    p.expire_tick = w->tick + 12u;
    p.x = (uint16_t)a->p.x;
    p.y = (uint16_t)a->p.y;
    h->pools[h->pool_n++] = p;
    for (int k = 0; k < 4 && h->pool_n < WORLD_SB_MAX_POOLS; k++) {
        int tx = a->p.x + (int)encounter_rand_int(st, 7) - 3;
        int ty = a->p.y + (int)encounter_rand_int(st, 7) - 3;
        if (!world_sb_hydra_open(w, (uint32_t)tx, (uint32_t)ty)) continue;
        p.x = (uint16_t)tx;
        p.y = (uint16_t)ty;
        h->pools[h->pool_n++] = p;
    }
}

static inline void world_sb_hydra_start_lightning(World* w, uint32_t agent, WorldSbHydra* h) {
    static const int8_t OFF[4][2] = {{-4, -4}, {4, -4}, {-4, 4}, {4, 4}};
    const WorldAgent* a = &w->agents[agent];
    h->last_special = 2;
    h->bolt_n = 0;
    for (int k = 0; k < WORLD_SB_MAX_BOLTS; k++) {
        int bx = a->p.x + OFF[k][0];
        int by = a->p.y + OFF[k][1];
        if (bx < WORLD_SB_HYDRA_X0) bx = WORLD_SB_HYDRA_X0;
        if (bx > WORLD_SB_HYDRA_X1) bx = WORLD_SB_HYDRA_X1;
        if (by < WORLD_SB_HYDRA_Y0) by = WORLD_SB_HYDRA_Y0;
        if (by > WORLD_SB_HYDRA_Y1) by = WORLD_SB_HYDRA_Y1;
        WorldSbBolt b;
        b.expire_tick = w->tick + 8u;
        b.x = (uint16_t)bx;
        b.y = (uint16_t)by;
        b.active = 1;
        b.pad = 0;
        h->bolts[h->bolt_n++] = b;
    }
}

static inline void world_sb_hydra_start_flame(World* w, uint32_t agent, WorldSbHydra* h) {
    const WorldAgent* a = &w->agents[agent];
    h->last_special = 3;
    h->flame_n = 0;
    h->flame_end_tick = w->tick + 12u;
    h->flame_trail_tick = w->tick + 2u;
    if (h->boss_npc != WORLD_NONE32)
        world_boss_move_npc(w, h->boss_npc, WORLD_SB_HYDRA_SPAWN_X, WORLD_SB_HYDRA_SPAWN_Y, 1);
    /* Two flame corridor walls flanking the player's current line. */
    for (int d = -3; d <= 3 && h->flame_n + 2 <= WORLD_SB_MAX_FLAME; d++) {
        int wx1 = a->p.x + d, wy1 = a->p.y - 2;
        int wx2 = a->p.x + d, wy2 = a->p.y + 2;
        if (world_sb_hydra_open(w, (uint32_t)wx1, (uint32_t)wy1))
            h->flame_x[h->flame_n] = (uint16_t)wx1, h->flame_y[h->flame_n] = (uint16_t)wy1, h->flame_n++;
        if (world_sb_hydra_open(w, (uint32_t)wx2, (uint32_t)wy2))
            h->flame_x[h->flame_n] = (uint16_t)wx2, h->flame_y[h->flame_n] = (uint16_t)wy2, h->flame_n++;
    }
}

static inline void world_sb_hydra_check_phase(World* w, WorldSbHydra* h, uint16_t hp) {
    uint8_t next = hp <= 275 ? 3 : hp <= 550 ? 2 : hp <= 825 ? 1 : 0;
    if (next <= h->phase) return;
    h->phase = next;
    h->phase_attacks = 0;
    h->empowered = 0;
    h->pool_n = 0;
    h->bolt_n = 0;
    h->flame_n = 0;
    h->flame_end_tick = 0;
    if (next == 3) {
        h->dr_active = 0;
        h->cur_style = (uint8_t)(h->cur_style == ATTACK_STYLE_MAGIC ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC);
        h->style_count = 0;
    } else {
        h->dr_active = 1;
    }
    if (h->boss_npc != WORLD_NONE32) {
        uint16_t form = next == 1 ? WORLD_NPC_HYDRA_LIGHTNING : next == 2 ? WORLD_NPC_HYDRA_FLAME : WORLD_NPC_HYDRA_ENRAGED;
        world_npc_show(w, h->boss_npc, form);
    }
}

static inline void world_sb_hydra_tick(World* w, uint32_t agent, WorldSbHydra* h) {
    WorldAgent* a = &w->agents[agent];
    if (!a->placed || !world_sb_hydra_in_arena(a)) {
        world_sb_hydra_leave(w, agent);
        return;
    }
    if (a->c.life == WORLD_LIFE_DYING) return; /* Respawn settles the loss before teardown. */
    if (h->respawn_tick && w->tick >= h->respawn_tick) {
        h->respawn_tick = 0;
        h->phase = 0;
        h->dr_active = 1;
        h->empowered = 0;
        h->style_count = 0;
        h->phase_attacks = 0;
        h->total_attacks = 0;
        h->pool_n = h->bolt_n = h->flame_n = 0;
        h->vent_tick = w->tick + 5u;
        h->boss_npc = world_sb_hydra_spawn_boss(w, agent);
        return;
    }
    if (h->boss_npc == WORLD_NONE32) return;
    /* Chemical vents spray every 8 ticks. */
    if (w->tick >= h->vent_tick) {
        h->vent_tick = w->tick + 8u;
        const WorldNpc* n = &w->npcs[h->boss_npc];
        for (int v = 0; v < 3; v++) {
            uint16_t vx = WORLD_SB_HYDRA_VENTS[v][0], vy = WORLD_SB_HYDRA_VENTS[v][1];
            if (a->p.x == (int)vx && a->p.y == (int)vy) {
                uint32_t st = world_combat_seed(w, agent, WORLD_RNG_SLAYER_BOSS + 210 + (uint32_t)v);
                world_boss_damage_agent(w, agent, 10 + (int)encounter_rand_int(&st, 11), h->boss_npc, 1);
            }
            if (h->phase < 3 && vx >= n->x && vx < n->x + n->size && vy >= n->y && vy < n->y + n->size) {
                if (v == (int)h->phase) {
                    h->dr_active = 0;
                    h->empowered = 0;
                } else {
                    h->empowered = 1;
                }
            }
        }
    }
    /* Expire poison pools. */
    for (uint8_t p = 0; p < h->pool_n;) {
        if (w->tick >= h->pools[p].expire_tick) h->pools[p] = h->pools[--h->pool_n];
        else p++;
    }
    /* Step chasing lightning bolts 1 tile/tick toward player. */
    for (uint8_t b = 0; b < h->bolt_n;) {
        if (!h->bolts[b].active || w->tick >= h->bolts[b].expire_tick) {
            h->bolts[b] = h->bolts[--h->bolt_n];
            continue;
        }
        int dx = (a->p.x > (int)h->bolts[b].x) - (a->p.x < (int)h->bolts[b].x);
        int dy = (a->p.y > (int)h->bolts[b].y) - (a->p.y < (int)h->bolts[b].y);
        h->bolts[b].x = (uint16_t)((int)h->bolts[b].x + dx);
        h->bolts[b].y = (uint16_t)((int)h->bolts[b].y + dy);
        if ((int)h->bolts[b].x == a->p.x && (int)h->bolts[b].y == a->p.y) {
            uint32_t st = world_combat_seed(w, agent, WORLD_RNG_SLAYER_BOSS + 220 + b);
            world_boss_damage_agent(w, agent, 15 + (int)encounter_rand_int(&st, 6), h->boss_npc, 1);
            a->frozen_until = w->tick + 3u;
            a->c.q->freezer = 0;
            h->bolts[b] = h->bolts[--h->bolt_n];
            continue;
        }
        b++;
    }
    /* Flame wall expiry + chasing flame trail. */
    if (h->flame_end_tick && w->tick >= h->flame_end_tick) {
        h->flame_end_tick = 0;
        h->flame_n = 0;
    } else if (h->flame_end_tick && w->tick >= h->flame_trail_tick && h->flame_n < WORLD_SB_MAX_FLAME) {
        h->flame_trail_tick = w->tick + 2u;
        h->flame_x[h->flame_n] = (uint16_t)a->p.x;
        h->flame_y[h->flame_n] = (uint16_t)a->p.y;
        h->flame_n++;
    }
}

static inline void world_sb_hydra_fight(World* w, uint32_t i) {
    uint32_t agent = world_npc_owner(w, i);
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (agent == WORLD_NO_AGENT || !sb || agent >= sb->hydra_cap) return;
    WorldSbHydra* h = &world_sb_hydras(sb)[agent];
    if (!h->active || i != h->boss_npc) return;
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldAgent* a = &w->agents[agent];
    WorldNpc* n = &w->npcs[i];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_sb_hydra_in_arena(a)) return;
    /* Lure movement: Hydra steps toward the player when dist > 3 so players can pull it over chemical vents. */
    int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    if (dist > 3) {
        int cx = (int)n->x + n->size / 2, cy = (int)n->y + n->size / 2;
        int dx = (a->p.x > cx) - (a->p.x < cx);
        int dy = (a->p.y > cy) - (a->p.y < cy);
        int nx = (int)n->x + dx, ny = (int)n->y + dy;
        if (nx >= WORLD_SB_HYDRA_X0 && nx + n->size - 1 <= WORLD_SB_HYDRA_X1 &&
            ny >= WORLD_SB_HYDRA_Y0 && ny + n->size - 1 <= WORLD_SB_HYDRA_Y1)
            world_boss_move_npc(w, i, nx, ny, 1);
    }
    if (w->tick < c->action_clock) return;
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    uint32_t atk_speed = h->phase == 3 ? 4u : (uint32_t)d->attack_speed;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_SLAYER_BOSS + 230);
    h->phase_attacks++;
    h->total_attacks++;
    int do_special = (h->phase < 3 && (h->phase_attacks == 3 || (h->phase_attacks > 3 && (h->phase_attacks - 3) % 9 == 0))) ||
                     (h->phase == 3 && (h->phase_attacks == 4 || (h->phase_attacks > 4 && (h->phase_attacks - 4) % 9 == 0)));
    if (do_special) {
        if (h->phase == 0 || h->phase == 3) world_sb_hydra_start_poison(w, agent, h, &st);
        else if (h->phase == 1) world_sb_hydra_start_lightning(w, agent, h);
        else world_sb_hydra_start_flame(w, agent, h);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, w->tick + 2u, WORLD_CUE_SPECIAL);
        c->action_clock = w->tick + atk_speed;
        return;
    }
    int style = (int)h->cur_style;
    int max_hit = h->phase == 3 ? 26 : 17;
    if (h->empowered) max_hit = max_hit * 3 / 2;
    world_charge_combat(w, agent);
    WorldWorn worn = world_worn(a);
    int att = style == ATTACK_STYLE_MAGIC ? osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic)
                                          : osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
    int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, style, 0), max_hit, &st);
    dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), style).frozen_damage;
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;
    dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0,
                        style == ATTACK_STYLE_MAGIC ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : ENCOUNTER_PROJECTILE_DELAY_RANGED);
    uint8_t atk_cue = world_style_cue(style);
    world_npc_hit_in_cue(a, i, land, dmg, style, 0, land > w->tick ? atk_cue : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
    if (h->phase == 3) {
        h->cur_style = (uint8_t)(style == ATTACK_STYLE_MAGIC ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC);
    } else {
        h->style_count++;
        if (h->style_count >= 3) {
            h->style_count = 0;
            h->cur_style = (uint8_t)(style == ATTACK_STYLE_MAGIC ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC);
        }
    }
    c->action_clock = w->tick + atk_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = w->tick + 1u;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
}

/* ---- Public hooks called from world_combat.h / world_engine.h ---- */

__attribute__((cold, noinline)) static const OsrsNpcCombat* world_slayer_boss_npc_combat(const World* w, uint32_t i) {
    uint16_t nid = world_npc_type(w, i);
    switch (nid) {
        case WORLD_NPC_KRAKEN_AWAKE:
        case WORLD_NPC_KRAKEN_WHIRLPOOL: return &WORLD_SB_COMBAT_KRAKEN;
        case WORLD_NPC_KRAKEN_TENTACLE:
        case WORLD_NPC_KRAKEN_TENT_WHIRL: return &WORLD_SB_COMBAT_TENTACLE;
        case WORLD_NPC_CERB_AWAKE:
        case WORLD_NPC_CERB_SLEEPING: return &WORLD_SB_COMBAT_CERB;
        case WORLD_NPC_SIRE_P3B: return &WORLD_SB_COMBAT_SIRE_P3B;
        case WORLD_NPC_SIRE_SCION: return &WORLD_SB_COMBAT_SIRE_SCION;
        default: return &WORLD_SB_COMBAT_SIRE_SPAWN;
    }
}

__attribute__((cold, noinline)) static uint8_t world_slayer_boss_attack_op(const World* w, uint32_t i) {
    uint16_t nid = world_npc_type(w, i);
    if (nid == WORLD_NPC_KRAKEN_AWAKE || nid == WORLD_NPC_KRAKEN_TENTACLE ||
        nid == WORLD_NPC_CERB_AWAKE || nid == WORLD_NPC_CERB_SLEEPING ||
        nid == WORLD_NPC_SIRE_SPAWN || nid == WORLD_NPC_SIRE_SCION)
        return 2u;
    return 0u;
}

__attribute__((cold, noinline)) static int world_slayer_boss_attackable(const World* w, uint32_t agent, uint32_t i) {
    uint16_t nid = world_npc_type(w, i);
    WorldSlayerBossKind kind = world_sb_kind_of_npc_id(nid);
    if (kind == WORLD_SB_NONE) return 1;
    const WorldAgent* a = &w->agents[agent];
    if (!world_sb_gate_check(a, kind)) return 0;
    if (nid == WORLD_NPC_KRAKEN_WHIRLPOOL || nid == WORLD_NPC_KRAKEN_TENT_WHIRL) return 0;
    if (nid == WORLD_NPC_CERB_SOUL_RANGED || nid == WORLD_NPC_CERB_SOUL_MAGIC || nid == WORLD_NPC_CERB_SOUL_MELEE) return 0;
    if (nid == WORLD_NPC_SIRE_RESP) {
        const WorldSlayerBosses* sb = w->combat.slayer_boss;
        if (!sb) return 0;
        int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
        return sb->sire[cid].init && sb->sire[cid].phase == 1 && w->tick < sb->sire[cid].stun_until;
    }
    return 1;
}

__attribute__((cold, noinline)) static void world_slayer_boss_on_engage(World* w, uint32_t agent, uint32_t i) {
    uint16_t nid = world_npc_type(w, i);
    if (nid == WORLD_NPC_CERB_SLEEPING) {
        WorldSlayerBosses* sb = world_sb_ensure(w);
        int cid = world_sb_cerb_chamber_of(w->npcs[i].x, w->npcs[i].y);
        world_sb_cerb_init(w, sb, cid);
        world_sb_cerb_wake(w, &sb->cerb[cid], agent);
    } else if (nid == WORLD_NPC_SIRE_SLEEPING) {
        WorldSlayerBosses* sb = world_sb_ensure(w);
        int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
        world_sb_sire_init_chamber(w, sb, cid);
        sb->sire[cid].target_agent = agent;
    }
}

__attribute__((cold, noinline)) static void world_slayer_boss_refuse_msg(World* w, uint32_t agent, uint32_t i) {
    uint16_t nid = world_npc_type(w, i);
    WorldSlayerBossKind kind = world_sb_kind_of_npc_id(nid);
    if (kind == WORLD_SB_NONE) return;
    if (!world_sb_gate_msg(w, agent, kind)) return;
    w_message(w, agent, WORLD_MSG_CANT_NOW);
}

__attribute__((cold, noinline)) static int world_slayer_boss_boost(const World* w, const WorldAgent* a, uint32_t i) {
    WorldSlayerBossKind kind = world_sb_kind_of_npc_id(world_npc_type(w, i));
    if (kind == WORLD_SB_NONE || !world_sb_has_task(a, kind)) return 0;
    uint16_t head = a->worn.obj[OSRS_WEARPOS_HAT];
    if (!world_slayer_in(WORLD_SLAYER_MASK_OBJS, WORLD_SLAYER_MASK_OBJS_COUNT, head)) return 0;
    return 1 + world_slayer_in(WORLD_SLAYER_IMBUED_OBJS, WORLD_SLAYER_IMBUED_OBJS_COUNT, head);
}

__attribute__((cold, noinline)) static int world_slayer_boss_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage) {
    uint16_t nid = world_npc_type(w, i);
    if (nid == WORLD_NPC_KRAKEN_AWAKE || nid == WORLD_NPC_KRAKEN_TENTACLE) {
        if (style == ATTACK_STYLE_MELEE) {
            w_message(w, agent, WORLD_MSG_CANT_NOW);
            return 0;
        }
        return damage;
    }
    if (nid == WORLD_NPC_CERB_SLEEPING) {
        WorldSlayerBosses* sb = world_sb_ensure(w);
        int cid = world_sb_cerb_chamber_of(w->npcs[i].x, w->npcs[i].y);
        world_sb_cerb_init(w, sb, cid);
        world_sb_cerb_wake(w, &sb->cerb[cid], agent);
        return damage;
    }
    if (nid == WORLD_NPC_SIRE_SLEEPING || nid == WORLD_NPC_SIRE_STUNNED || nid == WORLD_NPC_SIRE_P1_AWAKE) {
        WorldSlayerBosses* sb = world_sb_ensure(w);
        int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
        world_sb_sire_init_chamber(w, sb, cid);
        if (sb->sire[cid].phase < 2) return 0;
        return damage;
    }
    if (nid == WORLD_NPC_HYDRA_POISON || nid == WORLD_NPC_HYDRA_LIGHTNING || nid == WORLD_NPC_HYDRA_FLAME) {
        uint32_t owner = world_npc_owner(w, i);
        WorldSlayerBosses* sb = w->combat.slayer_boss;
        if (owner != WORLD_NO_AGENT && sb && owner < sb->hydra_cap) {
            const WorldSbHydra* h = &world_sb_hydras_c(sb)[owner];
            if (h->active && h->dr_active) return damage / 4;
        }
    }
    return damage;
}

__attribute__((cold, noinline)) static void world_slayer_boss_on_shadow_spell(World* w, uint32_t agent, uint32_t i) {
    uint16_t nid = world_npc_type(w, i);
    if (nid != WORLD_NPC_SIRE_SLEEPING && nid != WORLD_NPC_SIRE_P1_AWAKE && nid != WORLD_NPC_SIRE_STUNNED) return;
    WorldSlayerBosses* sb = world_sb_ensure(w);
    int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
    world_sb_sire_init_chamber(w, sb, cid);
    WorldSbSire* s = &sb->sire[cid];
    if (s->phase >= 2) return;
    s->phase = 1;
    s->target_agent = agent;
    s->stun_until = w->tick + 50u; /* 30 seconds */
    world_npc_show(w, i, WORLD_NPC_SIRE_STUNNED);
    world_npc_combat_activate(w, i);
}

__attribute__((cold, noinline)) static void world_slayer_boss_land_hit(World* w, uint32_t agent, const WorldHitOut* hit) {
    uint32_t i = hit->target;
    int damage = hit->damage;
    WorldNpcCombat* c = &w->combat.npc[i];
    uint16_t nid = world_npc_type(w, i);
    uint16_t hp = c->hp;
    c->hp = (uint16_t)(damage < (int)hp ? hp - damage : 0);
    world_hero_land(w, agent, hit, hp, c->hp);
    if (damage > 0) world_npc_damaged_set(w, i);
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, damage, WORLD_SWING_WEAPON, 0, 0);
    if (c->hp > 0) return;
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (nid == WORLD_NPC_KRAKEN_AWAKE) {
        WorldSbKraken* kr = &sb->kraken;
        uint32_t hero = world_hero(w, i);
        if (hero == WORLD_NO_AGENT) hero = agent;
        uint32_t ktile = world_sb_kraken_drop_loot(w, hero, i);
        w->tally[hero].kills++;
        world_sb_award_custom_slayer_kill(w, hero, i, WORLD_SB_KRAKEN, 2550u, ktile);
        world_hero_release(w, i);
        kr->awake = 0;
        kr->respawn_tick = w->tick + 15u;
        w->npcs[i].mode = WORLD_NPC_DEAD;
        world_npc_active_clear(w, i);
        for (int k = 0; k < 4; k++) {
            kr->tent_awake[k] = 0;
            uint32_t ti = kr->tent_idx[k];
            if (ti != WORLD_NONE32) {
                w->npc_type[ti] = WORLD_NPC_KRAKEN_TENT_WHIRL;
                w->npcs[ti].flags &= (uint8_t)~WORLD_NPC_CHANGED;
                w->npcs[ti].mode = WORLD_NPC_WANDER;
            }
        }
    } else if (nid == WORLD_NPC_KRAKEN_TENTACLE) {
        w->npcs[i].mode = WORLD_NPC_DEAD;
        world_hero_release(w, i);
        for (int k = 0; k < 4; k++)
            if (sb && sb->kraken.tent_idx[k] == i) sb->kraken.tent_awake[k] = 0;
    } else if (nid == WORLD_NPC_CERB_AWAKE || nid == WORLD_NPC_CERB_SLEEPING) {
        int cid = world_sb_cerb_chamber_of(w->npcs[i].x, w->npcs[i].y);
        WorldSbCerb* cb = &sb->cerb[cid];
        uint32_t hero = world_hero(w, i);
        if (hero == WORLD_NO_AGENT) hero = agent;
        world_sb_cerb_clear_souls(w, cb);
        uint32_t ctile = world_sb_cerb_drop_loot(w, hero, i);
        w->tally[hero].kills++;
        world_sb_award_custom_slayer_kill(w, hero, i, WORLD_SB_CERBERUS, 6900u, ctile);
        world_hero_release(w, i);
        cb->awake = 0;
        cb->pool_n = 0;
        cb->combo_pending = 0;
        cb->respawn_tick = w->tick + 14u;
        w->npcs[i].mode = WORLD_NPC_DEAD;
        world_npc_active_clear(w, i);
    } else if (nid == WORLD_NPC_SIRE_SPAWN || nid == WORLD_NPC_SIRE_SCION) {
        world_boss_despawn_npc(w, i, 0);
    }
}

__attribute__((cold, noinline)) static void world_slayer_boss_on_hit(World* w, uint32_t agent, uint32_t i, uint16_t old_hp, uint16_t new_hp) {
    (void)old_hp;
    if (!new_hp || w->combat.npc[i].def == WORLD_NONE16) return;
    uint16_t base_id = OSRS_NPC_DEFS[w->combat.npc[i].def].npc_id;
    if (base_id == WORLD_NPC_SIRE_SLEEPING) {
        WorldSlayerBosses* sb = w->combat.slayer_boss;
        if (!sb) return;
        int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
        WorldSbSire* s = &sb->sire[cid];
        if (!s->init || s->phase < 2) return;
        s->target_agent = agent;
        if (new_hp <= 148 && s->phase < 4) world_sb_sire_enter_phase3b(w, s);
        else if (new_hp <= 212 && s->phase < 3) world_sb_sire_enter_phase3(w, s);
    } else if (base_id == WORLD_NPC_HYDRA_POISON) {
        uint32_t owner = world_npc_owner(w, i);
        WorldSlayerBosses* sb = w->combat.slayer_boss;
        if (owner != WORLD_NO_AGENT && sb && owner < sb->hydra_cap && world_sb_hydras(sb)[owner].active)
            world_sb_hydra_check_phase(w, &world_sb_hydras(sb)[owner], new_hp);
    }
}

__attribute__((cold, noinline)) static void world_slayer_boss_npc_dying(World* w, uint32_t i) {
    if (w->combat.npc[i].def == WORLD_NONE16) return;
    uint16_t base_id = OSRS_NPC_DEFS[w->combat.npc[i].def].npc_id;
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (!sb) return;
    if (base_id == WORLD_NPC_SIRE_RESP) {
        int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
        WorldSbSire* s = &sb->sire[cid];
        if (s->init && s->phase == 1 && world_sb_sire_resp_alive(w, s) == 0)
            world_sb_sire_enter_phase2(w, s);
    } else if (base_id == WORLD_NPC_SIRE_SLEEPING) {
        int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
        world_sb_sire_clear_spawns(w, &sb->sire[cid]);
    } else if (base_id == WORLD_NPC_HYDRA_POISON) {
        uint32_t owner = world_npc_owner(w, i);
        if (owner != WORLD_NO_AGENT && owner < sb->hydra_cap && world_sb_hydras(sb)[owner].active) {
            WorldSbHydra* h = &world_sb_hydras(sb)[owner];
            h->pool_n = h->bolt_n = h->flame_n = 0;
            h->flame_end_tick = 0;
        }
    }
}

__attribute__((cold, noinline)) static void world_slayer_boss_npc_die(World* w, uint32_t i, uint32_t owner) {
    if (w->combat.npc[i].def == WORLD_NONE16) return;
    uint16_t base_id = OSRS_NPC_DEFS[w->combat.npc[i].def].npc_id;
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (!sb) return;
    if (base_id == WORLD_NPC_SIRE_SLEEPING) {
        int cid = world_sb_sire_chamber_of(w, w->npcs[i].x, w->npcs[i].y);
        world_sb_sire_reset(w, &sb->sire[cid]);
    } else if (base_id == WORLD_NPC_HYDRA_POISON && owner < sb->hydra_cap) {
        WorldSbHydra* h = &world_sb_hydras(sb)[owner];
        if (!h->active || h->boss_npc != i) return;
        h->boss_npc = WORLD_NONE32;
        h->respawn_tick = w->tick + 15u;
    }
}

__attribute__((cold, noinline)) static uint32_t world_slayer_boss_drop_tile(const World* w, uint32_t i, uint32_t hero) {
    (void)i;
    const WorldAgent* a = &w->agents[hero];
    if (world_sb_hydra_in_arena(a)) return osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, 0);
    return osrs_world_pack_tile(WORLD_SB_HYDRA_SPAWN_X, WORLD_SB_HYDRA_SPAWN_Y - 1, 0);
}

__attribute__((cold, noinline)) static int world_slayer_boss_fight(World* w, uint32_t i, uint16_t npc_id) {
    switch (npc_id) {
        case WORLD_NPC_SIRE_SLEEPING: world_sb_sire_fight(w, i); return 1;
        case WORLD_NPC_THERMY: world_sb_thermy_fight(w, i); return 1;
        case WORLD_NPC_HYDRA_POISON: world_sb_hydra_fight(w, i); return 1;
        default: return 0;
    }
}

__attribute__((cold, noinline)) static void world_slayer_boss_tick(World* w) {
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (!sb) return;
    if (sb->kraken.init) world_sb_kraken_tick(w, &sb->kraken);
    for (int c = 0; c < WORLD_SB_SIRE_CHAMBERS; c++)
        if (sb->sire[c].init) world_sb_sire_tick(w, &sb->sire[c]);
    for (int c = 0; c < WORLD_SB_CERB_CHAMBERS; c++)
        if (sb->cerb[c].init) world_sb_cerb_tick(w, &sb->cerb[c]);
    WorldSbHydra* hy = world_sb_hydras(sb);
    for (uint32_t k = 0; k < sb->hydra_cap; k++)
        if (hy[k].active) world_sb_hydra_tick(w, k, &hy[k]);
}

__attribute__((cold, noinline)) static void world_slayer_boss_agent_turn(World* w, uint32_t agent) {
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (!sb) return;
    WorldAgent* a = &w->agents[agent];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !a->p.current[OSRS_SKILL_HITPOINTS]) return;
    /* Sire miasma poison pools. */
    for (int c = 0; c < WORLD_SB_SIRE_CHAMBERS; c++) {
        const WorldSbSire* s = &sb->sire[c];
        if (!s->init || !s->pool_n) continue;
        for (uint8_t p = 0; p < s->pool_n; p++) {
            if (w->tick < s->pools[p].active_tick || w->tick >= s->pools[p].expire_tick) continue;
            int d = world_cheb(a->p.x, a->p.y, (int)s->pools[p].x, (int)s->pools[p].y);
            if (d > 1) continue;
            uint32_t st = world_combat_seed(w, agent, WORLD_RNG_SLAYER_BOSS + 300 + p);
            int dmg = d == 0 ? 10 + (int)encounter_rand_int(&st, 21) : 2 + (int)encounter_rand_int(&st, 5);
            world_boss_damage_agent(w, agent, dmg, s->sire_idx, 1);
            world_toxin_poison_agent(w, agent, osrs_poison_severity(8));
            break;
        }
    }
    /* Cerberus lava pools (10-15 dmg/tick on tile, 5-7 adj, 0 if moved >= 2 tiles). */
    for (int c = 0; c < WORLD_SB_CERB_CHAMBERS; c++) {
        const WorldSbCerb* cb = &sb->cerb[c];
        if (!cb->init || !cb->pool_n) continue;
        for (uint8_t p = 0; p < cb->pool_n; p++) {
            if (w->tick < cb->pools[p].active_tick || w->tick >= cb->pools[p].expire_tick) continue;
            int d = world_cheb(a->p.x, a->p.y, (int)cb->pools[p].x, (int)cb->pools[p].y);
            if (d > 1) continue;
            uint32_t st = world_combat_seed(w, agent, WORLD_RNG_SLAYER_BOSS + 320 + p);
            int dmg = d == 0 ? 10 + (int)encounter_rand_int(&st, 6) : 5 + (int)encounter_rand_int(&st, 3);
            world_boss_damage_agent(w, agent, dmg, cb->boss_idx, 1);
            break;
        }
    }
    /* Hydra poison pools & flame walls. */
    if (agent < sb->hydra_cap && world_sb_hydras_c(sb)[agent].active) {
        const WorldSbHydra* h = &world_sb_hydras_c(sb)[agent];
        for (uint8_t p = 0; p < h->pool_n; p++) {
            if (w->tick < h->pools[p].active_tick || w->tick >= h->pools[p].expire_tick) continue;
            if (a->p.x != (int)h->pools[p].x || a->p.y != (int)h->pools[p].y) continue;
            uint32_t st = world_combat_seed(w, agent, WORLD_RNG_SLAYER_BOSS + 340 + p);
            world_boss_damage_agent(w, agent, 4 + (int)encounter_rand_int(&st, 9), h->boss_npc, 1);
            world_toxin_poison_agent(w, agent, osrs_poison_severity(8));
            break;
        }
        for (uint8_t f = 0; f < h->flame_n; f++) {
            if (a->p.x != (int)h->flame_x[f] || a->p.y != (int)h->flame_y[f]) continue;
            uint32_t st = world_combat_seed(w, agent, WORLD_RNG_SLAYER_BOSS + 360 + f);
            world_boss_damage_agent(w, agent, 10 + (int)encounter_rand_int(&st, 11), h->boss_npc, 1);
            break;
        }
    }
}

__attribute__((cold, noinline)) static int world_slayer_boss_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (t->kind == WORLD_TARGET_LOC && trigger == WORLD_TRIGGER_OP) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if ((cid == WORLD_LOC_KRAKEN_CREVICE_IN || cid == WORLD_LOC_KRAKEN_CREVICE_OUT) && (t->op == 1 || t->op == 2))
            return 1;
        if ((cid == WORLD_LOC_SIRE_FONT_1 || cid == WORLD_LOC_SIRE_FONT_2) &&
            ((t->op == WORLD_OP_USE && t->use_obj == WORLD_OBJ_UNSIRED) || t->op == 1))
            return 1;
        if ((cid == WORLD_LOC_HYDRA_DOOR_1 || cid == WORLD_LOC_HYDRA_DOOR_2) && (t->op == 1 || t->op == 2))
            return 1;
    }
    if (t->kind == WORLD_TARGET_NPC) {
        uint16_t nid = world_npc_type(w, t->handle);
        if (nid == WORLD_NPC_HYDRA_RETRIEVAL && trigger == WORLD_TRIGGER_OP && t->op == 3) return 1;
        if ((nid == WORLD_NPC_KRAKEN_WHIRLPOOL || nid == WORLD_NPC_KRAKEN_TENT_WHIRL) && t->op == 1) return 1;
        if (nid == WORLD_NPC_KRAKEN_WHIRLPOOL && t->op == WORLD_OP_USE && t->use_obj == WORLD_OBJ_FISHING_EXPLOSIVE) return 1;
    }
    return 0;
}

__attribute__((cold, noinline)) static void world_slayer_boss_script(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == WORLD_LOC_KRAKEN_CREVICE_IN) {
            if (!world_sb_gate_msg(w, agent, WORLD_SB_KRAKEN)) return;
            w_teleport(w, agent, osrs_world_pack_tile(2280, 10022, 0));
            return;
        }
        if (cid == WORLD_LOC_KRAKEN_CREVICE_OUT) {
            w_teleport(w, agent, osrs_world_pack_tile(2280, 10016, 0));
            return;
        }
        if (cid == WORLD_LOC_SIRE_FONT_1 || cid == WORLD_LOC_SIRE_FONT_2) {
            world_sb_font_offer(w, agent);
            return;
        }
        if (cid == WORLD_LOC_HYDRA_DOOR_1 || cid == WORLD_LOC_HYDRA_DOOR_2) {
            if (a->p.x <= 1355) {
                if (!world_sb_gate_msg(w, agent, WORLD_SB_HYDRA)) return;
                w_teleport(w, agent, osrs_world_pack_tile(1356, 10259, 0));
                world_sb_hydra_enter(w, agent);
            } else {
                world_sb_hydra_leave(w, agent);
                w_teleport(w, agent, osrs_world_pack_tile(1355, 10259, 0));
            }
            return;
        }
    }
    if (t->kind == WORLD_TARGET_NPC) {
        uint16_t nid = world_npc_type(w, t->handle);
        if (nid == WORLD_NPC_HYDRA_RETRIEVAL && t->op == 3) {
            world_retrieval_reclaim(w, agent, WORLD_RETRIEVAL_HYDRA);
            return;
        }
        if (w_ap_far(w, agent, t, 10)) return;
        if (nid != WORLD_NPC_KRAKEN_WHIRLPOOL && nid != WORLD_NPC_KRAKEN_TENT_WHIRL) return;
        if (!world_sb_gate_msg(w, agent, WORLD_SB_KRAKEN)) return;
        WorldSlayerBosses* sb = world_sb_ensure(w);
        WorldSbKraken* kr = &sb->kraken;
        world_sb_kraken_init(w, kr);
        if (nid == WORLD_NPC_KRAKEN_WHIRLPOOL && t->op == WORLD_OP_USE && t->use_obj == WORLD_OBJ_FISHING_EXPLOSIVE) {
            if (!w_inv_del(w, agent, WORLD_OBJ_FISHING_EXPLOSIVE, 1)) return;
            for (int k = 0; k < 4; k++) world_sb_kraken_wake_tent(w, kr, k, agent);
            world_sb_kraken_wake_boss(w, kr, agent);
            return;
        }
        if (nid == WORLD_NPC_KRAKEN_TENT_WHIRL) {
            for (int k = 0; k < 4; k++)
                if (kr->tent_idx[k] == t->handle) world_sb_kraken_wake_tent(w, kr, k, agent);
            return;
        }
        if (nid == WORLD_NPC_KRAKEN_WHIRLPOOL) {
            int all = kr->tent_awake[0] && kr->tent_awake[1] && kr->tent_awake[2] && kr->tent_awake[3];
            if (!all) {
                w_message(w, agent, WORLD_MSG_CANT_NOW);
                return;
            }
            world_sb_kraken_wake_boss(w, kr, agent);
        }
    }
}

__attribute__((cold, noinline)) static int world_slayer_boss_on_agent_death(World* w, uint32_t agent, uint32_t* grave_tile) {
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    const WorldAgent* a = &w->agents[agent];
    int hydra = 0;
    if (agent < sb->hydra_cap && world_sb_hydras(sb)[agent].active) {
        hydra = world_sb_hydra_in_arena(a);
        if (hydra) world_retrieval_store(w, agent, WORLD_RETRIEVAL_HYDRA, 100000);
        world_sb_hydra_leave(w, agent);
    }

    int in_kraken = world_sb_kraken_in_cove(a);
    int had_kraken = sb->kraken.init && sb->kraken.target_agent == agent;
    if (had_kraken) world_sb_kraken_reset(w, &sb->kraken);

    int in_sire = a->plane == 0 && a->p.x >= 2955 && a->p.x <= 3130 && a->p.y >= 4740 && a->p.y <= 4865;
    int had_sire = 0;
    for (int c = 0; c < WORLD_SB_SIRE_CHAMBERS; c++) {
        if (sb->sire[c].init && sb->sire[c].target_agent == agent) {
            world_sb_sire_reset(w, &sb->sire[c]);
            had_sire = 1;
        }
    }
    for (int c = 0; c < WORLD_SB_CERB_CHAMBERS; c++) {
        if (sb->cerb[c].init && sb->cerb[c].target_agent == agent)
            world_sb_cerb_reset(w, &sb->cerb[c]);
    }

    if (in_kraken || had_kraken) *grave_tile = osrs_world_pack_tile(2280, 10016, 0);
    else if (in_sire || had_sire) *grave_tile = osrs_world_pack_tile(3038, 4776, 0);
    return hydra;
}

__attribute__((cold, noinline)) static void world_slayer_boss_agent_logout(World* w, uint32_t agent) {
    WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (!sb) return;
    if (sb->kraken.target_agent == agent) sb->kraken.target_agent = WORLD_NO_AGENT;
    for (int c = 0; c < WORLD_SB_SIRE_CHAMBERS; c++)
        if (sb->sire[c].target_agent == agent) sb->sire[c].target_agent = WORLD_NO_AGENT;
    for (int c = 0; c < WORLD_SB_CERB_CHAMBERS; c++)
        if (sb->cerb[c].target_agent == agent) sb->cerb[c].target_agent = WORLD_NO_AGENT;
    if (agent < sb->hydra_cap && world_sb_hydras(sb)[agent].active) {
        world_sb_hydra_leave(w, agent);
        if (world_sb_hydra_in_arena(&w->agents[agent])) world_agent_place(w, agent, 1355, 10259, 0);
    }
}

__attribute__((cold, noinline)) static uint64_t world_slayer_boss_hash(const World* w, uint64_t h) {
    const WorldSlayerBosses* sb = w->combat.slayer_boss;
    if (!sb) return h;
    h = osrs_world_fnv(h, &sb->kraken, sizeof(sb->kraken));
    h = osrs_world_fnv(h, sb->sire, sizeof(sb->sire));
    h = osrs_world_fnv(h, sb->cerb, sizeof(sb->cerb));
    const WorldSbHydra* hy = world_sb_hydras_c(sb);
    for (uint32_t k = 0; k < sb->hydra_cap; k++) {
        if (!hy[k].active) continue;
        h = osrs_world_fnv(h, &k, sizeof(k));
        h = osrs_world_fnv(h, &hy[k], sizeof(hy[k]));
    }
    return h;
}

#endif
