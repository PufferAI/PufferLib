#pragma once

/* Chambers of Xeric instanced raid layer (OSRS Wiki + RuneC v5 reference).
   Lazily allocated on World.cox when an agent enters Mount Quidamortem (loc 29777);
   zero memory and near-zero branch cost for non-raid worlds. Supports 1..COX_MAX_PARTY agents. */

#define COX_MAX_PARTY 8
#define COX_MAX_NPCS 32
#define COX_MAX_HAZARDS 48
#define COX_STORAGE_SLOTS 32
#define COX_LOOT_SLOTS 4
#define COX_NO_SLOT 0xFFu
#define COX_RNG_BASE 0xC000u
#define COX_MAX_PERSONAL_POINTS 131071

typedef enum {
    COX_ROOM_START = 0,
    COX_ROOM_TIGHTROPE,
    COX_ROOM_CRABS,
    COX_ROOM_SHAMANS,
    COX_ROOM_MUTTADILES,
    COX_ROOM_TEKTON,
    COX_ROOM_FARMING,
    COX_ROOM_END,
    COX_ROOM_OLM,
    COX_ROOM_COUNT,
} CoxRoomId;

enum {
    COX_LOC_ENTRANCE = 29777,
    COX_LOC_EXIT_STEPS = 29778,
    COX_LOC_PASSAGE = 29789,
    COX_LOC_TIGHTROPE = 29750,
    COX_LOC_KEYSTONE = 29751,
    COX_LOC_HAMMER = 29711,
    COX_LOC_BRONZE_AXE = 31862,
    COX_LOC_HOLE_OLM = 29735,
    COX_LOC_ROPE_OLM = 29996,
    COX_LOC_BARRIER = 29879,
    COX_LOC_STORAGE_TINY = 29769,
    COX_LOC_STORAGE_SMALL = 29770,
    COX_LOC_STORAGE_MEDIUM = 29779,
    COX_LOC_STORAGE_LARGE = 29780,
    COX_LOC_STORAGE_UNIT = 30107,
    COX_LOC_OLD_TOOLS = 29771,
    COX_LOC_GOURD_TREE = 29772,
    COX_LOC_WEEDS = 29773,
    COX_LOC_HERB_PATCH = 29765,
    COX_LOC_GEYSER = 29878,
    COX_LOC_ENERGY_WELL = 30066,
    COX_LOC_SAPLING = 29763,
    COX_LOC_REWARD_CHEST = 30028,
};

enum {
    COX_OBJ_GOURD_EMPTY = 20800,
    COX_OBJ_GOURD_WATER = 20801,
    COX_OBJ_KEYSTONE = 20884,
    COX_OBJ_GRIMY_NOXIFER = 20901,
    COX_OBJ_NOXIFER = 20902,
    COX_OBJ_SEED_NOXIFER = 20903,
    COX_OBJ_GRIMY_GOLPAR = 20904,
    COX_OBJ_GOLPAR = 20905,
    COX_OBJ_SEED_GOLPAR = 20906,
    COX_OBJ_GRIMY_BUCHU = 20907,
    COX_OBJ_BUCHU = 20908,
    COX_OBJ_SEED_BUCHU = 20909,
    COX_OBJ_STINKHORN = 20910,
    COX_OBJ_JUICE = 20911,
    COX_OBJ_CICELY = 20912,
    COX_OBJ_POTION_BASE = 20913,
    COX_OBJ_POTION_END = 20996,
    COX_OBJ_PLANK = 21036,
    COX_OBJ_HAMMER = 2347,
    COX_OBJ_BRONZE_AXE = 1351,
    COX_OBJ_RAKE = 5341,
    COX_OBJ_SPADE = 952,
    COX_OBJ_DIBBER = 5343,
    COX_OBJ_BIG_BONES = 532,
};

enum {
    COX_LINE_ELDER = 0,
    COX_LINE_TWISTED = 1,
    COX_LINE_KODAI = 2,
    COX_LINE_REVITALISATION = 3,
    COX_LINE_PRAYER_ENHANCE = 4,
    COX_LINE_XERICS_AID = 5,
    COX_LINE_OVERLOAD = 6,
};

enum {
    COX_NPC_TEK_WAIT = 7540,
    COX_NPC_TEK_WALK = 7541,
    COX_NPC_TEK_FIGHT = 7542,
    COX_NPC_TEK_WALK_ENR = 7543,
    COX_NPC_TEK_FIGHT_ENR = 7544,
    COX_NPC_TEK_ANVIL = 7545,
    COX_NPC_OLM_MAGE_SPAWN = 7550,
    COX_NPC_OLM_HEAD_SPAWN = 7551,
    COX_NPC_OLM_MELEE_SPAWN = 7552,
    COX_NPC_OLM_MAGE = 7553,
    COX_NPC_OLM_HEAD = 7554,
    COX_NPC_OLM_MELEE = 7555,
    COX_NPC_OLM_FIRE = 7558,
    COX_NPC_RANGER = 7559,
    COX_NPC_MAGE = 7560,
    COX_NPC_MUTT_SUB = 7561,
    COX_NPC_MUTT_SMALL = 7562,
    COX_NPC_MUTT_LARGE = 7563,
    COX_NPC_SHAMAN_A = 7573,
    COX_NPC_SHAMAN_B = 7574,
    COX_NPC_SHAMAN_SPAWN = 6768,
    COX_NPC_CRAB_DIM = 7576,
    COX_NPC_CRAB_RED = 7577,
    COX_NPC_CRAB_GREEN = 7578,
    COX_NPC_CRAB_BLUE = 7579,
    COX_NPC_ORB_WHITE = 7580,
};

enum {
    COX_ACT_NONE = 0,
    COX_ACT_ROPE,
    COX_ACT_MEAT_TREE,
    COX_ACT_PICK,
    COX_ACT_RAKE,
};

enum {
    COX_HAZ_NONE = 0,
    COX_HAZ_STRIKE = 1,
    COX_HAZ_POOL = 2,
    COX_HAZ_POISON = 1u << 0,
    COX_HAZ_PRAYER_HALVES = 1u << 1,
};

enum {
    COX_OLM_WAIT = 0,
    COX_OLM_RISING,
    COX_OLM_ACTIVE,
    COX_OLM_SINKING,
    COX_OLM_SHOWER,
    COX_OLM_DONE,
};

enum {
    COX_OLM_PWR_ACID = 0,
    COX_OLM_PWR_FLAME = 1,
    COX_OLM_PWR_CRYSTAL = 2,
};

enum {
    COX_OLM_STEP_BASIC1 = 0,
    COX_OLM_STEP_NULL = 1,
    COX_OLM_STEP_BASIC2 = 2,
    COX_OLM_STEP_SPECIAL = 3,
};

enum {
    COX_OLM_SPEC_BURST = 0,
    COX_OLM_SPEC_LIGHTNING = 1,
    COX_OLM_SPEC_TELEPORT = 2,
    COX_OLM_SPEC_HEAL = 3,
};

enum {
    COX_OLM_VIEW_SOUTH = 0,
    COX_OLM_VIEW_MIDDLE = 1,
    COX_OLM_VIEW_NORTH = 2,
};

enum {
    COX_OLM_ATK_ACID_SPRAY = 0,
    COX_OLM_ATK_ACID_DRIP,
    COX_OLM_ATK_DEEP_BURN,
    COX_OLM_ATK_FIRE_WALL,
    COX_OLM_ATK_FALLING_CRYSTALS,
    COX_OLM_ATK_CRYSTAL_BOMBS,
    COX_OLM_ATK_SIPHON,
    COX_OLM_ATK_COUNT,
};

enum {
    COX_TEK_WAIT = 0,
    COX_TEK_RISE,
    COX_TEK_APPROACH,
    COX_TEK_FIGHT,
    COX_TEK_RETURN,
    COX_TEK_ANVIL,
};

enum {
    COX_MUTT_SMALL = 0,
    COX_MUTT_EMERGING,
    COX_MUTT_LARGE,
};

enum {
    COX_CLR_WHITE = 0,
    COX_CLR_RED = 1,
    COX_CLR_GREEN = 2,
    COX_CLR_BLUE = 3,
    COX_CLR_NONE = 4,
};

enum {
    COX_STATS_MAGIC_DEF = 1u << 0,
    COX_STATS_MAX_FORMULA = 1u << 1,
};

typedef struct {
    int16_t hp, att, str, def, mag, rng;
    int16_t att_bonus[5];
    int16_t def_bonus[5];
    int16_t max_hit, max_bonus;
    uint8_t size, speed, style, flags;
} CoxStats;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id;
    uint16_t max_hp, max_hit;
    uint8_t room, role, attackable, untargetable;
    uint8_t speed, style, last_hit_style, active;
    OsrsNpcCombat combat;
} WorldCoxNpc;

typedef struct {
    uint8_t kind, radius, style, flags;
    int16_t x, y;
    uint8_t plane;
    uint32_t land_tick, expire_tick;
    uint16_t min, max, edge_min, edge_max;
    uint32_t source;
} CoxHazard;

typedef struct {
    uint16_t agent;
    uint8_t looted, loot_n, received_unique, pad;
    int32_t points;
    uint32_t overload_until, overload_next_boost, overload_next_dmg;
    uint8_t overload_tier, overload_hits_left;
    uint32_t enhance_until, enhance_next_pulse;
    uint16_t enhance_interval;
    uint8_t act_kind, act_param;
    int8_t act_dx, act_dy;
    uint16_t act_x, act_y;
    uint32_t act_next_tick;
    uint32_t drip_until;
    int16_t drip_x, drip_y;
    uint8_t burn_hits;
    uint32_t next_burn;
    uint32_t teleport_tick;
    int16_t portal_x, portal_y;
    uint32_t sphere_tick;
    uint8_t sphere_style;
    uint16_t loot_obj[COX_LOOT_SLOTS];
    uint32_t loot_qty[COX_LOOT_SLOTS];
    uint16_t priv_obj[COX_STORAGE_SLOTS];
    uint32_t priv_qty[COX_STORAGE_SLOTS];
} CoxMember;

typedef struct {
    uint8_t dispelled;
    uint8_t engaged[4];
    uint32_t next_shot[4];
    uint32_t barrier_src;
} CoxRopeState;

typedef struct {
    uint8_t lit[4];
    uint8_t lit_count, open;
    int8_t orb_dir, orb_colour;
    uint32_t next_orb, orb_born, open_tick;
    uint8_t crab_colour[3];
    uint32_t crab_colour_until[3], crab_rooted_until[3], crab_next_swing[3];
} CoxCrabsState;

typedef struct {
    uint8_t started, dead[2];
    uint32_t next_attack[2], jump_land[2], spawn_ready, open_tick;
    int16_t jump_x[2], jump_y[2];
    uint32_t minion_fuse[6];
} CoxShamansState;

typedef struct {
    uint8_t phase, started, tree_down, large_style, large_run;
    uint8_t meals[2], bites[2], to_tree[2];
    uint32_t next_attack[2], next_sweep, emerge_tick, tree_walk_start[2];
    int32_t tree_hp;
    uint32_t tree_loc_src;
} CoxMuttState;

typedef struct {
    uint8_t phase, repaired, enraged;
    uint32_t phase_tick, next_swing, session_end, enrage_end;
    uint32_t next_heal, next_spark, anvil_end;
} CoxTektonState;

typedef struct {
    uint8_t herb[2], stage[2], picks_left[2];
    uint32_t planted_tick[2];
    uint8_t last_weed_seed;
} CoxFarmState;

typedef struct {
    uint8_t stage, phase, claw_phases, west;
    uint8_t power, powers_used, facing, step, special, owed_basic, auto_style;
    uint16_t used_attacks;
    uint8_t melee_down, mage_down, siphon_cooldown;
    uint32_t next_step, stage_tick, claw_down_tick;
    uint32_t clench_until, null_tick, heal_until;
    uint32_t wall_tick;
    int16_t wall_y;
    uint8_t crystals_left;
    uint32_t next_crystal;
    uint32_t burst_tick;
    int16_t burst_x, burst_y;
    struct { int16_t x, y; int8_t dy; uint8_t live; } bolt[6];
    uint32_t siphon_tick;
    int16_t pool_x[2], pool_y[2];
    uint32_t next_shower;
    uint32_t chest_loc_src;
} CoxOlmState;

typedef struct WorldCox {
    uint8_t in_raid, started, reached_olm, olm_dead, olm_exit_cleared, storage_tier;
    uint8_t party_n, room_spawned[COX_ROOM_COUNT], room_complete[COX_ROOM_COUNT];
    int32_t scale_combat, scale_hp, total_points;
    uint32_t start_tick, finish_tick, rng_seq;
    CoxMember party[COX_MAX_PARTY];
    WorldCoxNpc npcs[COX_MAX_NPCS];
    CoxHazard hazards[COX_MAX_HAZARDS];
    WorldBossLocTrack locs;
    uint16_t shared_obj[COX_STORAGE_SLOTS];
    uint32_t shared_qty[COX_STORAGE_SLOTS];
    CoxRopeState rope;
    CoxCrabsState crabs;
    CoxShamansState shamans;
    CoxMuttState mutt;
    CoxTektonState tekton;
    CoxFarmState farm;
    CoxOlmState olm;
    uint32_t owned_cap;
    uint8_t owned_map[];
} WorldCox;

typedef struct {
    int16_t x0, y0, size;
    uint8_t plane;
    int16_t entry_x, entry_y;
} CoxRoomGeom;

static const CoxRoomGeom COX_ROOMS[COX_ROOM_COUNT] = {
    [COX_ROOM_START]      = {3296, 5184, 32, 0, 3298, 5188},
    [COX_ROOM_TIGHTROPE]  = {3296, 5344, 32, 1, 3311, 5346},
    [COX_ROOM_CRABS]      = {3296, 5344, 32, 2, 3311, 5346},
    [COX_ROOM_SHAMANS]    = {3296, 5248, 32, 0, 3311, 5250},
    [COX_ROOM_MUTTADILES] = {3296, 5312, 32, 1, 3311, 5314},
    [COX_ROOM_TEKTON]     = {3296, 5280, 32, 1, 3311, 5282},
    [COX_ROOM_FARMING]    = {3296, 5440, 32, 0, 3311, 5442},
    [COX_ROOM_END]        = {3296, 5152, 32, 0, 3315, 5162},
    [COX_ROOM_OLM]        = {3200, 5696, 64, 0, 3232, 5721},
};

#define COX_EXIT_X 1233
#define COX_EXIT_Y 3571
#define COX_OLM_MIN_X 3228
#define COX_OLM_MAX_X 3237
#define COX_OLM_MIN_Y 5730
#define COX_OLM_MAX_Y 5748
#define COX_OLM_BARRIER_Y 5729
#define COX_OLM_CHEST_X 3233
#define COX_OLM_CHEST_Y 5751
#define COX_ROPE_X0 3314
#define COX_ROPE_X1 3322
#define COX_ROPE_Y 5367
#define COX_ROPE_BARRIER_X 3309
#define COX_ROPE_BARRIER_Y 5368
#define COX_CRABS_RELIEF_X 3317
#define COX_CRABS_RELIEF_Y 5364
#define COX_MUTT_TREE_X 3301
#define COX_MUTT_TREE_Y 5320
#define COX_TEK_WORK_X 3307
#define COX_TEK_WORK_Y 5294
#define COX_FARM_EXIT_X 3311
#define COX_FARM_EXIT_Y 5470

static const int16_t COX_CRAB_CRYSTAL_XY[4][2] = {{3311, 5356}, {3305, 5356}, {3306, 5361}, {3320, 5360}};
static const uint8_t COX_CRAB_CRYSTAL_NEED[4] = {COX_CLR_WHITE, COX_CLR_RED, COX_CLR_GREEN, COX_CLR_BLUE};
static const int8_t COX_DIR4[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
static const int16_t COX_FARM_PATCH_XY[2][2] = {{3316, 5449}, {3317, 5449}};

static const CoxStats COX_STAT_RANGER = {120, 1, 1, 155, 155, 210, {0, 0, 0, 120, 0}, {0, 0, 0, 0, 0}, 34, 0, 1, 4, ATTACK_STYLE_RANGED, COX_STATS_MAGIC_DEF};
static const CoxStats COX_STAT_MAGE = {120, 1, 1, 155, 210, 1, {0, 0, 0, 0, 120}, {0, 0, 0, 0, 0}, 16, 0, 1, 4, ATTACK_STYLE_MAGIC, 0};
static const CoxStats COX_STAT_CRAB = {100, 150, 150, 1, 1, 1, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, 12, 0, 1, 4, ATTACK_STYLE_MELEE, 0};
static const CoxStats COX_STAT_SHAMAN = {190, 130, 130, 210, 130, 130, {58, 58, 58, 56, 0}, {102, 160, 150, 0, 160}, 25, 49, 3, 4, ATTACK_STYLE_RANGED, COX_STATS_MAX_FORMULA};
static const CoxStats COX_STAT_MUTT_SMALL = {250, 150, 150, 138, 1, 150, {71, 71, 71, 83, 0}, {-5, 72, 50, 0, 60}, 30, 56, 3, 4, ATTACK_STYLE_RANGED, COX_STATS_MAX_FORMULA};
static const CoxStats COX_STAT_MUTT_LARGE = {250, 250, 250, 220, 250, 250, {88, 88, 88, 82, 0}, {-5, 82, 60, 0, 75}, 45, 47, 5, 4, ATTACK_STYLE_RANGED, COX_STATS_MAX_FORMULA};
static const CoxStats COX_STAT_TEKTON = {300, 390, 390, 205, 205, 1, {64, 64, 64, 0, 0}, {155, 165, 105, 0, 0}, 52, 20, 4, 3, ATTACK_STYLE_MELEE, COX_STATS_MAGIC_DEF | COX_STATS_MAX_FORMULA};
static const CoxStats COX_STAT_OLM_HEAD = {800, 250, 250, 150, 250, 250, {0, 0, 0, 60, 60}, {200, 200, 200, 50, 200}, 27, 0, 5, 4, ATTACK_STYLE_MAGIC, 0};
static const CoxStats COX_STAT_OLM_MELEE = {600, 250, 250, 175, 175, 250, {0, 0, 0, 0, 0}, {50, 50, 50, 200, 200}, 0, 0, 5, 4, ATTACK_STYLE_NONE, COX_STATS_MAGIC_DEF};
static const CoxStats COX_STAT_OLM_MAGE = {600, 250, 250, 175, 87, 250, {0, 0, 0, 0, 0}, {200, 200, 200, 200, 50}, 0, 0, 5, 4, ATTACK_STYLE_NONE, COX_STATS_MAGIC_DEF};

/* ---- helpers & party lookup ---- */

static inline int cox_clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline int cox_isqrt(int v) {
    int r = 0;
    while ((r + 1) * (r + 1) <= v) r++;
    return r;
}

static inline uint32_t cox_rand(World* w, uint32_t bound) {
    WorldCox* c = w->cox;
    uint32_t seq = c->rng_seq++;
    return world_rng_below(world_rng(w->seed, w->tick, seq, COX_RNG_BASE + (seq & 0xFFu)), bound);
}

static inline int cox_npc_max_hit(int level, int bonus) { return ((level + 9) * (bonus + 64) + 320) / 640; }

static inline int cox_member_idx(const WorldCox* c, uint32_t agent) {
    for (int i = 0; i < c->party_n; i++)
        if (c->party[i].agent == agent) return i;
    return -1;
}

static inline int world_cox_has_agent(const World* w, uint32_t agent) {
    return w->cox && cox_member_idx(w->cox, agent) >= 0;
}

static inline int world_cox_owns_npc(const World* w, uint32_t i) {
    if (!w->cox || i < w->s->npc_spawn_count || i >= w->npc_count) return 0;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < w->cox->owned_cap && w->cox->owned_map[k] != COX_NO_SLOT;
}

static inline WorldCoxNpc* cox_npc_of(World* w, uint32_t i) {
    uint8_t slot = w->cox->owned_map[i - w->s->npc_spawn_count];
    return slot == COX_NO_SLOT ? NULL : &w->cox->npcs[slot];
}

static inline const WorldCoxNpc* cox_npc_of_c(const World* w, uint32_t i) {
    uint8_t slot = w->cox->owned_map[i - w->s->npc_spawn_count];
    return slot == COX_NO_SLOT ? NULL : &w->cox->npcs[slot];
}

static inline int cox_in_room(int room, int x, int y, uint32_t plane) {
    const CoxRoomGeom* g = &COX_ROOMS[room];
    return plane == g->plane && x >= g->x0 && x < g->x0 + g->size && y >= g->y0 && y < g->y0 + g->size;
}

static inline int cox_room_at(int x, int y, uint32_t plane) {
    for (int r = 0; r < COX_ROOM_COUNT; r++)
        if (cox_in_room(r, x, y, plane)) return r;
    return -1;
}

static inline int cox_member_alive_in(const WorldAgent* a, int room) {
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) return 0;
    /* Olm's room also contains the approach and reward chest. */
    if (room == COX_ROOM_OLM)
        return a->plane == 0 && a->p.x >= COX_OLM_MIN_X && a->p.x <= COX_OLM_MAX_X &&
               a->p.y >= COX_OLM_MIN_Y && a->p.y <= COX_OLM_MAX_Y;
    return cox_in_room(room, a->p.x, a->p.y, a->plane);
}

static inline int cox_tile_walkable(const World* w, int x, int y, uint32_t plane) {
    return !(world_flags(w, (uint32_t)x, (uint32_t)y, plane) & OSRS_WORLD_FLOOR_BLOCKED);
}

static inline int cox_raid_item(uint16_t obj) {
    return (obj >= 20799 && obj <= 20801) || (obj >= 20853 && obj <= 20996 && obj != 20886 && obj != 20888 && obj != 20890 && obj != 20893 &&
                                              obj != 20895 && obj != 20897 && obj != 20899) ||
           obj == COX_OBJ_PLANK || (obj >= 25754 && obj <= 25765);
}

static inline int cox_has_any_tool(const WorldAgent* a, const uint16_t* ids, int n) {
    for (int i = 0; i < n; i++) {
        if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == ids[i]) return 1;
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
            if (a->inv.obj[s] == ids[i]) return 1;
    }
    return 0;
}

static inline void cox_add_points(WorldCox* c, uint32_t agent, int32_t pts) {
    if (!c->started || pts <= 0) return;
    int m = cox_member_idx(c, agent);
    if (m < 0) return;
    int32_t room_left = COX_MAX_PERSONAL_POINTS - c->party[m].points;
    if (room_left <= 0) return;
    if (pts > room_left) pts = room_left;
    c->party[m].points += pts;
    c->total_points += pts;
}

static inline uint32_t cox_first_member_in(const World* w, int room) {
    const WorldCox* c = w->cox;
    for (int m = 0; m < c->party_n; m++) {
        uint32_t ag = c->party[m].agent;
        if (cox_member_alive_in(&w->agents[ag], room)) return ag;
    }
    return WORLD_NO_AGENT;
}

static inline uint32_t cox_nearest_member(const World* w, int room, int x, int y, int size, int* out_dist) {
    const WorldCox* c = w->cox;
    uint32_t best = WORLD_NO_AGENT;
    int best_d = 1 << 20;
    for (int m = 0; m < c->party_n; m++) {
        uint32_t ag = c->party[m].agent;
        const WorldAgent* a = &w->agents[ag];
        if (!cox_member_alive_in(a, room)) continue;
        int d = encounter_rect_distance(x, y, size, a->p.x, a->p.y, 1);
        if (d < best_d) best_d = d, best = ag;
    }
    if (out_dist) *out_dist = best_d;
    return best;
}

/* ---- Olm exit crystal collision ---- */

static inline void cox_set_olm_exit_open(World* w, int open) {
    WorldZoneSet set = {.n = 0};
    for (uint32_t x = 3232; x <= 3233; x++)
        for (uint32_t y = 5749; y <= 5750; y++) {
            uint32_t zone = osrs_world_zone(w->s, x, y, 0);
            uint32_t zt = osrs_world_zone_tile(x, y);
            uint32_t base = world_static_flag_line(w->s, zone)[zt];
            uint32_t want = open ? (base & ~OSRS_WORLD_FLOOR_BLOCKED) : base;
            if (want == world_flags(w, x, y, 0)) continue;
            world_overlay_get(w, zone)->flags[zt] = want;
            world_zone_set_add_around(&set, x, y);
        }
    for (int i = 0; i < set.n; i++) world_zone_restep(w, set.x[i], set.y[i], 0);
    for (int i = 0; i < set.n; i++) world_overlay_release_if_static(w, osrs_world_zone(w->s, set.x[i], set.y[i], 0));
    w->cox->olm_exit_cleared = (uint8_t)open;
}

/* ---- CoX NPC spawning, scaling, removal ---- */

static inline void cox_apply_scale(const WorldCox* c, const CoxStats* base, int is_olm, int olm_head, WorldCoxNpc* out) {
    int n = c->party_n > 0 ? c->party_n : 1;
    int cb = c->scale_combat, h = c->scale_hp;
    int off_mul = 100 + 7 * cox_isqrt(n - 1) + (n - 1);
    int def_mul = 100 + cox_isqrt(n - 1) + 7 * (n - 1) / 10;
    int hp;
    if (is_olm) {
        int s = n - 3 * (n / 8);
        hp = olm_head ? 400 * s + 400 : 300 * s + 300;
    } else {
        hp = base->hp * cb / 126;
        hp += hp * (n / 2);
        hp = cox_clamp(hp, 50, 30000);
    }
    int16_t lv[5] = {base->att, base->def, base->str, base->rng, base->mag};
    int16_t sc[5];
    for (int i = 0; i < 5; i++) {
        if (lv[i] <= 1) { sc[i] = 1; continue; }
        int defensive = i == 1 || (i == 4 && (base->flags & COX_STATS_MAGIC_DEF));
        int v = lv[i] * h / 99;
        v = v * (defensive ? def_mul : off_mul) / 100;
        sc[i] = (int16_t)cox_clamp(v, 50, defensive ? 20000 : 5000);
    }
    out->max_hp = (uint16_t)hp;
    out->combat = (OsrsNpcCombat){
        .att_level = sc[0], .str_level = sc[2], .def_level = sc[1], .magic_level = sc[4], .ranged_level = sc[3],
        .att_bonus_melee = base->att_bonus[0], .att_bonus_magic = base->att_bonus[4], .att_bonus_ranged = base->att_bonus[3],
        .def_stab = base->def_bonus[0], .def_slash = base->def_bonus[1], .def_crush = base->def_bonus[2],
        .def_magic = base->def_bonus[4], .def_light = base->def_bonus[3], .def_standard = base->def_bonus[3], .def_heavy = base->def_bonus[3],
        .weak_element = 0xFF,
    };
    out->max_hit = (uint16_t)base->max_hit;
    if (base->flags & COX_STATS_MAX_FORMULA) {
        int lv_atk = base->style == ATTACK_STYLE_RANGED ? sc[3] : base->style == ATTACK_STYLE_MAGIC ? sc[4] : sc[2];
        out->max_hit = (uint16_t)cox_npc_max_hit(lv_atk, base->max_bonus);
    }
    out->speed = base->speed;
    out->style = base->style;
}

static inline WorldCoxNpc* cox_spawn_npc(World* w, int room, int role, uint16_t npc_id, int x, int y, uint32_t plane,
                                         const CoxStats* stats, int attackable, int is_olm, int olm_head) {
    WorldCox* c = w->cox;
    int slot = -1;
    for (int s = 0; s < COX_MAX_NPCS; s++)
        if (!c->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("cox_spawn_npc: cox npc slots full");

    WorldCoxNpc* cn = &c->npcs[slot];
    memset(cn, 0, sizeof(*cn));
    cn->npc_id = npc_id, cn->room = (uint8_t)room, cn->role = (uint8_t)role;
    cn->attackable = (uint8_t)attackable, cn->active = 1;
    if (stats) cox_apply_scale(c, stats, is_olm, olm_head, cn);
    else cn->max_hp = 1;

    uint8_t sz = stats ? stats->size : 1;
    uint32_t i = world_boss_spawn_npc(w, c->party[0].agent, WBOSS_COX, npc_id, x, y, (uint8_t)plane, sz, cn->max_hp, 0);
    cn->world_idx = i;
    c->owned_map[i - w->s->npc_spawn_count] = (uint8_t)slot;
    return cn;
}

static inline void cox_despawn_npc(World* w, WorldCoxNpc* cn) {
    if (!cn || !cn->active) return;
    uint32_t i = cn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, 0);
    w->cox->owned_map[k] = COX_NO_SLOT;
    cn->active = 0;
}

static inline WorldCoxNpc* cox_find_npc(World* w, int room, int role) {
    WorldCox* c = w->cox;
    for (int s = 0; s < COX_MAX_NPCS; s++)
        if (c->npcs[s].active && c->npcs[s].room == room && c->npcs[s].role == role) return &c->npcs[s];
    return NULL;
}

static inline void cox_npc_set_form(World* w, WorldCoxNpc* cn, uint16_t npc_id) {
    cn->npc_id = npc_id;
    w->npc_type[cn->world_idx] = npc_id;
}

/* ---- combat hooks called from world_combat.h ---- */

static inline const OsrsNpcCombat* world_cox_npc_combat(const World* w, uint32_t i) {
    const WorldCoxNpc* cn = cox_npc_of_c(w, i);
    return &cn->combat;
}

static inline int world_cox_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    const WorldCoxNpc* cn = cox_npc_of_c(w, i);
    return cn && cn->active && cn->attackable && !cn->untargetable && world_cox_has_agent(w, agent);
}

static inline uint8_t world_cox_npc_attack_op(const World* w, uint32_t i) {
    const WorldCoxNpc* cn = cox_npc_of_c(w, i);
    return cn && cn->active && cn->attackable && !cn->untargetable ? 2u : 0u;
}

static inline int world_cox_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage) {
    (void)agent;
    WorldCoxNpc* cn = cox_npc_of(w, i);
    if (!cn) return damage;
    cn->last_hit_style = (uint8_t)style;
    WorldCox* c = w->cox;
    switch (cn->room) {
        case COX_ROOM_CRABS:
            return 0;
        case COX_ROOM_TEKTON:
            if (c->tekton.phase == COX_TEK_ANVIL || style == ATTACK_STYLE_RANGED) return 0;
            return style == ATTACK_STYLE_MAGIC ? damage / 5 : damage;
        case COX_ROOM_OLM:
            if (cn->role == 1) return style == ATTACK_STYLE_RANGED ? damage : damage / 3;
            if (cn->role == 3) return style == ATTACK_STYLE_MAGIC ? damage : damage / 3;
            if (cn->role == 2) {
                if (w->tick < c->olm.clench_until) return 0;
                return style == ATTACK_STYLE_MELEE ? damage : damage / 3;
            }
            return 0;
        default:
            return damage;
    }
}

static inline void cox_npc_attack_agent(World* w, WorldCoxNpc* cn, uint32_t agent, int style, int melee_type, int max_hit,
                                        uint32_t delay, int protected_pct) {
    WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE) return;
    int att_lv = style == ATTACK_STYLE_RANGED ? cn->combat.ranged_level : style == ATTACK_STYLE_MAGIC ? cn->combat.magic_level : cn->combat.att_level;
    int att_b = style == ATTACK_STYLE_RANGED ? cn->combat.att_bonus_ranged : style == ATTACK_STYLE_MAGIC ? cn->combat.att_bonus_magic : cn->combat.att_bonus_melee;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | cn->world_idx, COX_RNG_BASE + agent);
    int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lv, att_b, (AttackStyle)style, melee_type, max_hit, protected_pct, &st);
    uint32_t land = w->tick + (delay ? delay : 1u);
    uint8_t atk_cue = world_style_cue(style);
    world_npc_hit_in_cue(a, cn->world_idx, land, dmg, style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | cn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
}

static inline void cox_add_hazard(World* w, const CoxHazard* hz) {
    WorldCox* c = w->cox;
    for (int i = 0; i < COX_MAX_HAZARDS; i++) {
        if (c->hazards[i].kind) continue;
        c->hazards[i] = *hz;
        return;
    }
}

static inline void cox_tick_hazards(World* w) {
    WorldCox* c = w->cox;
    for (int i = 0; i < COX_MAX_HAZARDS; i++) {
        CoxHazard* h = &c->hazards[i];
        if (!h->kind) continue;
        int live = w->tick >= h->land_tick && (h->kind == COX_HAZ_STRIKE ? w->tick == h->land_tick : w->tick < h->expire_tick);
        if (live) {
            for (int m = 0; m < c->party_n; m++) {
                uint32_t ag = c->party[m].agent;
                WorldAgent* a = &w->agents[ag];
                if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != h->plane) continue;
                int d = world_cheb(a->p.x, a->p.y, h->x, h->y);
                if (d > h->radius) continue;
                int lo = d > 0 && h->edge_max ? h->edge_min : h->min;
                int hi = d > 0 && h->edge_max ? h->edge_max : h->max;
                int dmg = lo + (hi > lo ? (int)cox_rand(w, (uint32_t)(hi - lo + 1)) : 0);
                if (h->flags & COX_HAZ_PRAYER_HALVES) {
                    int pr = (h->style == ATTACK_STYLE_RANGED && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES))) ||
                             (h->style == ATTACK_STYLE_MAGIC && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC))) ||
                             (h->style == ATTACK_STYLE_MELEE && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MELEE)));
                    if (pr) dmg /= 2;
                }
                int dealt = world_boss_damage_agent(w, ag, dmg, h->source, 1);
                if (dealt > 0 && (h->flags & COX_HAZ_POISON))
                    world_toxin_poison_agent(w, ag, dealt > 6 ? 6 : 2);
            }
        }
        if (h->kind == COX_HAZ_STRIKE ? w->tick >= h->land_tick : w->tick + 1 >= h->expire_tick) memset(h, 0, sizeof(*h));
    }
}

/* ---- CoX Ancient Chest real OSRS Wiki drop table ---- */

static inline void cox_roll_ancient_chest(World* w) {
    static const struct { uint16_t obj; uint8_t weight; } UNIQUES[12] = {
        {21034, 20}, {21079, 20}, {21000, 4}, {21012, 4}, {21015, 3}, {21018, 3},
        {21021, 3},  {21024, 3},  {13652, 3}, {21003, 2}, {21043, 2}, {20997, 2},
    };
    static const struct { uint16_t obj; uint16_t div; uint16_t cap; } STD[30] = {
        {560, 36, 3640},   {565, 32, 4095},   {566, 20, 6553},   {11212, 202, 648}, {7937, 2, 65535},
        {454, 20, 6553},   {443, 20, 6553},   {445, 44, 2978},   {448, 32, 4095},   {450, 167, 789},
        {452, 2016, 65},   {208, 800, 163},   {3050, 525, 249},  {210, 162, 809},   {212, 324, 404},
        {214, 384, 341},   {3052, 1340, 97},  {216, 334, 392},   {2486, 249, 526},  {218, 200, 655},
        {220, 824, 159},   {1624, 189, 693},  {1622, 142, 923},  {1620, 250, 524},  {1618, 514, 255},
        {8781, 100, 1310}, {8783, 240, 546},  {13422, 24, 5461}, {13574, 54, 2427}, {13391, 28, 4681},
    };
    WorldCox* c = w->cox;
    for (int m = 0; m < c->party_n; m++) c->party[m].loot_n = c->party[m].received_unique = 0;
    int32_t rem = c->total_points;
    for (int r = 0; r < 3 && rem > 0; r++) {
        int32_t chunk = rem > 570000 ? 570000 : rem;
        rem -= chunk;
        if ((int32_t)cox_rand(w, 867500) >= chunk) continue;
        int32_t elig_pts = 0;
        for (int m = 0; m < c->party_n; m++)
            if (!c->party[m].received_unique && c->party[m].points > 0) elig_pts += c->party[m].points;
        if (elig_pts <= 0) break;
        int32_t pick = (int32_t)cox_rand(w, (uint32_t)elig_pts);
        int who = -1;
        for (int m = 0; m < c->party_n; m++) {
            if (c->party[m].received_unique || c->party[m].points <= 0) continue;
            if (pick < c->party[m].points) { who = m; break; }
            pick -= c->party[m].points;
        }
        if (who < 0) continue;
        uint32_t wroll = cox_rand(w, 69), acc = 0;
        uint16_t item = UNIQUES[0].obj;
        for (int u = 0; u < 12; u++) {
            acc += UNIQUES[u].weight;
            if (wroll < acc) { item = UNIQUES[u].obj; break; }
        }
        CoxMember* pm = &c->party[who];
        pm->received_unique = 1;
        pm->loot_obj[pm->loot_n] = item;
        pm->loot_qty[pm->loot_n] = 1;
        pm->loot_n++;
    }
    for (int m = 0; m < c->party_n; m++) {
        CoxMember* pm = &c->party[m];
        if (pm->received_unique || pm->points <= 0) continue;
        for (int roll = 0; roll < 2; roll++) {
            uint32_t idx = cox_rand(w, 30);
            uint32_t qty = (uint32_t)(pm->points / STD[idx].div);
            if (qty < 1) qty = 1;
            if (qty > STD[idx].cap) qty = STD[idx].cap;
            pm->loot_obj[pm->loot_n] = STD[idx].obj;
            pm->loot_qty[pm->loot_n] = qty;
            pm->loot_n++;
        }
    }
}

/* ---- Room setups ---- */

static inline void cox_enter_room(World* w, int room) {
    WorldCox* c = w->cox;
    if (c->room_spawned[room] || c->room_complete[room]) return;
    c->room_spawned[room] = 1;
    const CoxRoomGeom* g = &COX_ROOMS[room];
    switch (room) {
        case COX_ROOM_TIGHTROPE: {
            static const int8_t post[4][2] = {{20, 26}, {22, 26}, {21, 19}, {23, 19}};
            for (int i = 0; i < 4; i++)
                cox_spawn_npc(w, room, i + 1, i < 2 ? COX_NPC_RANGER : COX_NPC_MAGE, g->x0 + post[i][0], g->y0 + post[i][1], g->plane,
                              i < 2 ? &COX_STAT_RANGER : &COX_STAT_MAGE, 1, 0, 0);
            c->rope.barrier_src = world_boss_loc_track_add(w, &c->locs, COX_LOC_BARRIER, COX_ROPE_BARRIER_X, COX_ROPE_BARRIER_Y, g->plane, 10, 1);
            break;
        }
        case COX_ROOM_CRABS: {
            static const int8_t at[3][2] = {{10, 14}, {15, 9}, {17, 17}};
            for (int i = 0; i < 3; i++) {
                cox_spawn_npc(w, room, 2 + i, COX_NPC_CRAB_DIM, g->x0 + at[i][0], g->y0 + at[i][1], g->plane, &COX_STAT_CRAB, 1, 0, 0);
                c->crabs.crab_colour[i] = COX_CLR_NONE;
            }
            c->crabs.orb_colour = COX_CLR_NONE;
            c->crabs.next_orb = w->tick + 5;
            break;
        }
        case COX_ROOM_SHAMANS: {
            cox_spawn_npc(w, room, 1, COX_NPC_SHAMAN_A, g->x0 + 11, g->y0 + 16, g->plane, &COX_STAT_SHAMAN, 1, 0, 0);
            cox_spawn_npc(w, room, 2, COX_NPC_SHAMAN_B, g->x0 + 19, g->y0 + 16, g->plane, &COX_STAT_SHAMAN, 1, 0, 0);
            break;
        }
        case COX_ROOM_MUTTADILES: {
            int total_wc = 0;
            for (int m = 0; m < c->party_n; m++) total_wc += w->agents[c->party[m].agent].p.base[OSRS_SKILL_WOODCUTTING];
            c->mutt.tree_hp = total_wc * 5 < 100 ? 100 : total_wc * 5;
            c->mutt.tree_loc_src = world_boss_loc_track_add(w, &c->locs, COX_LOC_SAPLING, COX_MUTT_TREE_X, COX_MUTT_TREE_Y, g->plane, 10, 0);
            cox_spawn_npc(w, room, 1, COX_NPC_MUTT_SMALL, g->x0 + 15, g->y0 + 5, g->plane, &COX_STAT_MUTT_SMALL, 1, 0, 0);
            WorldCoxNpc* large = cox_spawn_npc(w, room, 2, COX_NPC_MUTT_SUB, g->x0 + 18, g->y0 + 18, g->plane, &COX_STAT_MUTT_LARGE, 1, 0, 0);
            large->untargetable = 1;
            break;
        }
        case COX_ROOM_TEKTON: {
            cox_spawn_npc(w, room, 1, COX_NPC_TEK_WAIT, COX_TEK_WORK_X, COX_TEK_WORK_Y, g->plane, &COX_STAT_TEKTON, 1, 0, 0);
            break;
        }
        case COX_ROOM_FARMING: {
            world_boss_loc_track_add(w, &c->locs, COX_LOC_PASSAGE, COX_FARM_EXIT_X, COX_FARM_EXIT_Y, g->plane, 10, 1);
            c->room_complete[COX_ROOM_FARMING] = 1;
            break;
        }
        case COX_ROOM_OLM: {
            if (!c->olm.claw_phases) {
                c->olm.claw_phases = (uint8_t)(3 + c->party_n / 8);
                c->olm.auto_style = ATTACK_STYLE_MAGIC;
                c->olm.facing = COX_OLM_VIEW_MIDDLE;
            }
            break;
        }
        default: break;
    }
}

/* ---- Olm helpers ---- */

static inline int cox_olm_final(const CoxOlmState* o) { return o->phase > o->claw_phases; }
static inline int cox_olm_penultimate(const CoxOlmState* o) { return o->phase == o->claw_phases; }

static inline void cox_olm_wall_xy(int west, int role, int* x, int* y) {
    if (role == 1) { *x = west ? 3223 : 3238; *y = 5738; }
    else { int south = (role == 2) != west; *x = west ? 3223 : 3238; *y = south ? 5733 : 5743; }
}

static inline int cox_olm_in_view(int view, int y) {
    return view == COX_OLM_VIEW_SOUTH ? (y >= 5730 && y <= 5740) : view == COX_OLM_VIEW_MIDDLE ? (y >= 5735 && y <= 5745) : (y >= 5740 && y <= 5748);
}

static inline void cox_olm_rise(World* w) {
    WorldCox* c = w->cox;
    CoxOlmState* o = &c->olm;
    o->stage = COX_OLM_RISING;
    o->stage_tick = w->tick;
    o->melee_down = o->mage_down = 0;
    o->used_attacks = 0;
    o->special = COX_OLM_SPEC_BURST;
    o->step = COX_OLM_STEP_BASIC1;
    o->clench_until = o->heal_until = o->claw_down_tick = 0;
    if (!cox_olm_final(o)) {
        if ((o->powers_used & 7u) == 7u) o->powers_used = 0;
        int opts[3], n = 0;
        for (int p = 0; p < 3; p++)
            if (!(o->powers_used & (1u << p))) opts[n++] = p;
        o->power = (uint8_t)opts[cox_rand(w, (uint32_t)n)];
        o->powers_used |= (uint8_t)(1u << o->power);
    }
    int x, y;
    cox_olm_wall_xy(o->west, 1, &x, &y);
    WorldCoxNpc* head = cox_find_npc(w, COX_ROOM_OLM, 1);
    if (!head) {
        head = cox_spawn_npc(w, COX_ROOM_OLM, 1, COX_NPC_OLM_HEAD_SPAWN, x, y, 0, &COX_STAT_OLM_HEAD, 1, 1, 1);
    } else {
        world_boss_move_npc(w, head->world_idx, x, y, 0);
        cox_npc_set_form(w, head, COX_NPC_OLM_HEAD_SPAWN);
    }
    head->untargetable = 1;
    head->max_hit = (uint16_t)(COX_STAT_OLM_HEAD.max_hit + (cox_olm_penultimate(o) ? 1 : 0) + (cox_olm_final(o) ? 2 : 0));
    if (cox_olm_final(o)) return;
    for (int k = 0; k < 2; k++) {
        int role = k ? 3 : 2;
        WorldCoxNpc* old = cox_find_npc(w, COX_ROOM_OLM, role);
        if (old) cox_despawn_npc(w, old);
        cox_olm_wall_xy(o->west, role, &x, &y);
        WorldCoxNpc* claw = cox_spawn_npc(w, COX_ROOM_OLM, role, k ? COX_NPC_OLM_MAGE_SPAWN : COX_NPC_OLM_MELEE_SPAWN,
                                          x, y, 0, k ? &COX_STAT_OLM_MAGE : &COX_STAT_OLM_MELEE, 1, 1, 0);
        claw->untargetable = 1;
    }
}

static inline void cox_olm_acid_pool(World* w, uint32_t src, int x, int y, uint32_t ticks) {
    CoxHazard hz = {.kind = COX_HAZ_POOL, .radius = 0, .style = ATTACK_STYLE_NONE, .flags = COX_HAZ_POISON,
                    .x = (int16_t)x, .y = (int16_t)y, .plane = 0, .land_tick = w->tick + 2, .expire_tick = w->tick + 2 + ticks,
                    .min = 3, .max = 6, .source = src};
    cox_add_hazard(w, &hz);
}

static inline void cox_olm_auto(World* w, WorldCoxNpc* head, uint32_t agent) {
    WorldCox* c = w->cox;
    CoxOlmState* o = &c->olm;
    int m = cox_member_idx(c, agent);
    WorldAgent* a = &w->agents[agent];
    if (m >= 0 && !c->party[m].sphere_tick && cox_rand(w, 6) == 0) {
        static const uint8_t st[3] = {ATTACK_STYLE_MELEE, ATTACK_STYLE_RANGED, ATTACK_STYLE_MAGIC};
        c->party[m].sphere_style = st[cox_rand(w, 3)];
        c->party[m].sphere_tick = w->tick + 6;
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | head->world_idx, agent, WORLD_SWING_NPC, 0, 0,
                                       c->party[m].sphere_tick, world_style_cue(c->party[m].sphere_style));
        uint32_t prot = (1u << OSRS_PRAYER_PROTECT_FROM_MELEE) | (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES) | (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
        if ((a->c.prayers | a->c.prayers_on) & prot) {
            world_prayers_set(a, a->c.prayers & ~prot);
            a->c.prayers_on &= ~prot;
        }
        return;
    }
    cox_npc_attack_agent(w, head, agent, o->auto_style, MELEE_STYLE_CRUSH, head->max_hit, 3, 22);
    if (cox_rand(w, 5) == 0) o->auto_style = o->auto_style == ATTACK_STYLE_RANGED ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
}

static inline int cox_olm_atk_avail(const CoxOlmState* o, int atk) {
    if (cox_olm_final(o)) return atk != COX_OLM_ATK_SIPHON || !o->siphon_cooldown;
    int all = cox_olm_penultimate(o);
    if (atk == COX_OLM_ATK_ACID_SPRAY || atk == COX_OLM_ATK_ACID_DRIP) return all || o->power == COX_OLM_PWR_ACID;
    if (atk == COX_OLM_ATK_DEEP_BURN || atk == COX_OLM_ATK_FIRE_WALL) return all || o->power == COX_OLM_PWR_FLAME;
    if (atk == COX_OLM_ATK_FALLING_CRYSTALS || atk == COX_OLM_ATK_CRYSTAL_BOMBS) return all || o->power == COX_OLM_PWR_CRYSTAL;
    return 0;
}

static inline void cox_olm_power_attack(World* w, WorldCoxNpc* head, uint32_t target_ag) {
    WorldCox* c = w->cox;
    CoxOlmState* o = &c->olm;
    int opts[COX_OLM_ATK_COUNT], n = 0;
    for (int a = 0; a < COX_OLM_ATK_COUNT; a++)
        if (cox_olm_atk_avail(o, a) && !(o->used_attacks & (1u << a))) opts[n++] = a;
    if (!n) {
        o->used_attacks = 0;
        for (int a = 0; a < COX_OLM_ATK_COUNT; a++)
            if (cox_olm_atk_avail(o, a)) opts[n++] = a;
    }
    if (!n) { cox_olm_auto(w, head, target_ag); return; }
    int atk = opts[cox_rand(w, (uint32_t)n)];
    o->used_attacks |= (uint16_t)(1u << atk);
    int m = cox_member_idx(c, target_ag);
    const WorldAgent* ta = &w->agents[target_ag];
    switch (atk) {
        case COX_OLM_ATK_ACID_SPRAY: {
            int pools = 7 + (int)cox_rand(w, 4);
            for (int i = 0; i < pools; i++)
                cox_olm_acid_pool(w, head->world_idx, COX_OLM_MIN_X + (int)cox_rand(w, 10), COX_OLM_MIN_Y + (int)cox_rand(w, 19), 24);
            break;
        }
        case COX_OLM_ATK_ACID_DRIP:
            if (m >= 0) c->party[m].drip_until = w->tick + 20, c->party[m].drip_x = (int16_t)ta->p.x, c->party[m].drip_y = (int16_t)ta->p.y;
            break;
        case COX_OLM_ATK_DEEP_BURN:
            if (m >= 0) c->party[m].burn_hits = 6, c->party[m].next_burn = w->tick + 3;
            break;
        case COX_OLM_ATK_FIRE_WALL: {
            int y = ta->p.y;
            if (y - 1 >= COX_OLM_MIN_Y && y + 1 <= COX_OLM_MAX_Y) {
                o->wall_tick = w->tick + 8;
                o->wall_y = (int16_t)y;
                for (int f = 0; f < 4; f++) {
                    WorldCoxNpc* old = cox_find_npc(w, COX_ROOM_OLM, 10 + f);
                    if (old) cox_despawn_npc(w, old);
                    int fx = cox_clamp(ta->p.x + (f & 1 ? 1 : -1), COX_OLM_MIN_X, COX_OLM_MAX_X);
                    int fy = y + (f < 2 ? -1 : 1);
                    cox_spawn_npc(w, COX_ROOM_OLM, 10 + f, COX_NPC_OLM_FIRE, fx, fy, 0, NULL, 0, 0, 0);
                }
            }
            break;
        }
        case COX_OLM_ATK_FALLING_CRYSTALS:
            o->crystals_left = 11;
            o->next_crystal = w->tick;
            break;
        case COX_OLM_ATK_CRYSTAL_BOMBS:
            for (int i = 0; i < 2; i++) {
                CoxHazard hz = {.kind = COX_HAZ_STRIKE, .radius = 3, .style = ATTACK_STYLE_NONE,
                                .x = (int16_t)(COX_OLM_MIN_X + (int)cox_rand(w, 10)), .y = (int16_t)(COX_OLM_MIN_Y + (int)cox_rand(w, 19)),
                                .plane = 0, .land_tick = w->tick + 8, .min = 60, .max = 60, .edge_min = 15, .edge_max = 45, .source = head->world_idx};
                cox_add_hazard(w, &hz);
            }
            break;
        case COX_OLM_ATK_SIPHON:
            for (int i = 0; i < 2; i++)
                o->pool_x[i] = (int16_t)(COX_OLM_MIN_X + (int)cox_rand(w, 10)), o->pool_y[i] = (int16_t)(COX_OLM_MIN_Y + (int)cox_rand(w, 19));
            o->siphon_tick = w->tick + 8;
            o->siphon_cooldown = 10;
            break;
    }
}

static inline void cox_olm_special(World* w, uint32_t target_ag) {
    WorldCox* c = w->cox;
    CoxOlmState* o = &c->olm;
    int kind = o->special, cnt = cox_olm_penultimate(o) ? 4 : 3;
    o->special = (uint8_t)((o->special + 1) % cnt);
    const WorldAgent* ta = &w->agents[target_ag];
    switch (kind) {
        case COX_OLM_SPEC_BURST:
            o->burst_tick = w->tick + 3;
            o->burst_x = (int16_t)ta->p.x, o->burst_y = (int16_t)ta->p.y;
            break;
        case COX_OLM_SPEC_LIGHTNING: {
            int bolts = cox_olm_penultimate(o) ? 5 : 4;
            uint8_t used[10] = {0};
            for (int i = 0; i < bolts; i++) {
                int col;
                do col = (int)cox_rand(w, 10); while (used[col]);
                used[col] = 1;
                int north = (int)cox_rand(w, 2);
                o->bolt[i].x = (int16_t)(COX_OLM_MIN_X + col);
                o->bolt[i].y = (int16_t)(north ? COX_OLM_MAX_Y : COX_OLM_MIN_Y);
                o->bolt[i].dy = (int8_t)(north ? -1 : 1);
                o->bolt[i].live = 1;
            }
            break;
        }
        case COX_OLM_SPEC_TELEPORT: {
            int m = cox_member_idx(c, target_ag);
            if (m >= 0) {
                c->party[m].portal_x = (int16_t)(COX_OLM_MIN_X + (int)cox_rand(w, 10));
                c->party[m].portal_y = (int16_t)(COX_OLM_MIN_Y + (int)cox_rand(w, 19));
                c->party[m].teleport_tick = w->tick + 8;
            }
            break;
        }
        default:
            o->heal_until = w->tick + 16;
            break;
    }
}

static inline void cox_olm_tick_mechanics(World* w, WorldCoxNpc* head) {
    WorldCox* c = w->cox;
    CoxOlmState* o = &c->olm;
    uint32_t now = w->tick;
    for (int m = 0; m < c->party_n; m++) {
        CoxMember* pm = &c->party[m];
        uint32_t ag = pm->agent;
        WorldAgent* a = &w->agents[ag];
        if (!cox_member_alive_in(a, COX_ROOM_OLM)) continue;
        if (pm->sphere_tick && now >= pm->sphere_tick) {
            pm->sphere_tick = 0;
            int pr = (pm->sphere_style == ATTACK_STYLE_MELEE && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MELEE))) ||
                     (pm->sphere_style == ATTACK_STYLE_RANGED && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES))) ||
                     (pm->sphere_style == ATTACK_STYLE_MAGIC && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC)));
            if (pr) {
                a->p.current[OSRS_SKILL_PRAYER] /= 2;
            } else {
                world_boss_damage_agent(w, ag, a->p.current[OSRS_SKILL_HITPOINTS] / 2, head ? head->world_idx : WORLD_NONE32, 1);
            }
        }
        if (pm->drip_until) {
            if (now >= pm->drip_until) pm->drip_until = 0;
            else if (a->p.x != pm->drip_x || a->p.y != pm->drip_y) {
                cox_olm_acid_pool(w, head ? head->world_idx : WORLD_NONE32, pm->drip_x, pm->drip_y, 16);
                pm->drip_x = (int16_t)a->p.x, pm->drip_y = (int16_t)a->p.y;
            } else world_boss_damage_agent(w, ag, 3 + (int)cox_rand(w, 4), WORLD_NONE32, 1);
        }
        if (pm->burn_hits && now >= pm->next_burn) {
            pm->burn_hits--, pm->next_burn = now + 8;
            world_boss_damage_agent(w, ag, 5, WORLD_NONE32, 1);
            static const OsrsSkill sk[5] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};
            for (int i = 0; i < 5; i++) a->p.current[sk[i]] = (int16_t)(a->p.current[sk[i]] > 2 ? a->p.current[sk[i]] - 2 : 1);
        }
        if (pm->teleport_tick && now >= pm->teleport_tick) {
            pm->teleport_tick = 0;
            if (a->p.x != pm->portal_x || a->p.y != pm->portal_y) {
                int d = world_cheb(a->p.x, a->p.y, pm->portal_x, pm->portal_y);
                world_agent_place(w, ag, (uint32_t)pm->portal_x, (uint32_t)pm->portal_y, 0);
                world_boss_damage_agent(w, ag, 1 + 43 * d / 10, WORLD_NONE32, 1);
            }
        }
    }
    if (o->wall_tick && now >= o->wall_tick) {
        o->wall_tick = 0;
        for (int m = 0; m < c->party_n; m++) {
            uint32_t ag = c->party[m].agent;
            const WorldAgent* a = &w->agents[ag];
            if (cox_member_alive_in(a, COX_ROOM_OLM) && a->p.y == o->wall_y)
                world_boss_damage_agent(w, ag, 50 + (int)cox_rand(w, 16), head ? head->world_idx : WORLD_NONE32, 1);
        }
        for (int f = 0; f < 4; f++) {
            WorldCoxNpc* fire = cox_find_npc(w, COX_ROOM_OLM, 10 + f);
            if (fire) cox_despawn_npc(w, fire);
        }
    }
    if (o->crystals_left && now >= o->next_crystal) {
        o->crystals_left--, o->next_crystal = now + 2;
        for (int m = 0; m < c->party_n; m++) {
            const WorldAgent* a = &w->agents[c->party[m].agent];
            if (!cox_member_alive_in(a, COX_ROOM_OLM)) continue;
            CoxHazard hz = {.kind = COX_HAZ_STRIKE, .radius = 0, .style = ATTACK_STYLE_NONE, .x = (int16_t)a->p.x, .y = (int16_t)a->p.y,
                            .plane = 0, .land_tick = now + 2, .min = 15, .max = 20, .source = head ? head->world_idx : WORLD_NONE32};
            cox_add_hazard(w, &hz);
        }
    }
    for (int i = 0; i < 6; i++) {
        if (!o->bolt[i].live) continue;
        for (int m = 0; m < c->party_n; m++) {
            uint32_t ag = c->party[m].agent;
            WorldAgent* a = &w->agents[ag];
            if (a->placed && a->c.life == WORLD_LIFE_ALIVE && a->p.x == o->bolt[i].x && a->p.y == o->bolt[i].y && a->plane == 0) {
                world_boss_damage_agent(w, ag, 10 + (int)cox_rand(w, 11), WORLD_NONE32, 1);
                uint32_t prot = (1u << OSRS_PRAYER_PROTECT_FROM_MELEE) | (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES) |
                                (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
                world_prayers_set(a, a->c.prayers & ~prot);
                a->c.prayers_on &= ~prot;
                world_freeze(now, 3, &a->frozen_until, &a->c.q->freeze_immune_until);
                o->bolt[i].live = 0;
                break;
            }
        }
        if (!o->bolt[i].live) continue;
        o->bolt[i].y = (int16_t)(o->bolt[i].y + o->bolt[i].dy);
        if (o->bolt[i].y < COX_OLM_MIN_Y || o->bolt[i].y > COX_OLM_MAX_Y) o->bolt[i].live = 0;
    }
    if (o->burst_tick && now >= o->burst_tick) {
        o->burst_tick = 0;
        for (int m = 0; m < c->party_n; m++) {
            uint32_t ag = c->party[m].agent;
            WorldAgent* a = &w->agents[ag];
            if (a->placed && a->c.life == WORLD_LIFE_ALIVE && a->p.x == o->burst_x && a->p.y == o->burst_y && a->plane == 0) {
                world_boss_damage_agent(w, ag, 30, WORLD_NONE32, 1);
                int nx = a->p.x + (a->p.x < 3233 ? 1 : -1);
                if (cox_tile_walkable(w, nx, a->p.y, 0)) world_agent_place(w, ag, (uint32_t)nx, (uint32_t)a->p.y, 0);
            }
        }
    }
    if (o->siphon_tick && now >= o->siphon_tick) {
        o->siphon_tick = 0;
        for (int m = 0; m < c->party_n; m++) {
            uint32_t ag = c->party[m].agent;
            const WorldAgent* a = &w->agents[ag];
            if (!cox_member_alive_in(a, COX_ROOM_OLM)) continue;
            int safe = (a->p.x == o->pool_x[0] && a->p.y == o->pool_y[0]) || (a->p.x == o->pool_x[1] && a->p.y == o->pool_y[1]);
            if (!safe && head) {
                int dmg = 1 + (int)cox_rand(w, 18);
                world_boss_damage_agent(w, ag, dmg, head->world_idx, 1);
                world_boss_heal_npc(w, head->world_idx, 5 * dmg, head->max_hp);
            }
        }
    }
}

/* ---- Hit & Death callbacks for CoX NPCs ---- */

static inline void cox_crab_set_colour(World* w, int idx, uint8_t clr, uint32_t ticks) {
    static const uint16_t ids[5] = {COX_NPC_CRAB_DIM, COX_NPC_CRAB_RED, COX_NPC_CRAB_GREEN, COX_NPC_CRAB_BLUE, COX_NPC_CRAB_DIM};
    WorldCox* c = w->cox;
    c->crabs.crab_colour[idx] = clr;
    c->crabs.crab_colour_until[idx] = clr == COX_CLR_NONE ? 0 : w->tick + ticks;
    WorldCoxNpc* crab = cox_find_npc(w, COX_ROOM_CRABS, 2 + idx);
    if (crab) cox_npc_set_form(w, crab, ids[clr == COX_CLR_NONE ? 0 : clr]);
}

static inline void world_cox_on_npc_died(World* w, WorldCoxNpc* cn) {
    WorldCox* c = w->cox;
    WorldNpc* n = &w->npcs[cn->world_idx];
    uint32_t tile = osrs_world_pack_tile(n->x, n->y, n->plane);
    int room = cn->room, role = cn->role;
    cox_despawn_npc(w, cn);
    switch (room) {
        case COX_ROOM_SHAMANS: {
            if (role >= 1 && role <= 2) {
                c->shamans.dead[role - 1] = 1;
                static const uint16_t seeds[3] = {COX_OBJ_SEED_GOLPAR, COX_OBJ_SEED_BUCHU, COX_OBJ_SEED_NOXIFER};
                world_obj_add(w, seeds[cox_rand(w, 3)], 5 + cox_rand(w, 6), tile, WORLD_NO_OWNER, 0, 3000);
                if (c->shamans.dead[0] && c->shamans.dead[1]) c->shamans.open_tick = w->tick + 6;
            }
            break;
        }
        case COX_ROOM_MUTTADILES: {
            if (role == 1) {
                world_obj_add(w, COX_OBJ_BIG_BONES, 1, tile, WORLD_NO_OWNER, 0, 3000);
                world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_OVERLOAD * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
                world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_PRAYER_ENHANCE * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
                world_obj_add(w, COX_OBJ_STINKHORN, 1 + cox_rand(w, 3), tile, WORLD_NO_OWNER, 0, 3000);
                c->mutt.phase = COX_MUTT_EMERGING;
                c->mutt.emerge_tick = w->tick + 8;
            } else if (role == 2) {
                world_obj_add(w, COX_OBJ_BIG_BONES, 1, tile, WORLD_NO_OWNER, 0, 3000);
                world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_OVERLOAD * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
                world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_XERICS_AID * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
                world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_REVITALISATION * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
                world_boss_loc_track_revert_one(w, &c->locs, &c->mutt.tree_loc_src);
                c->room_complete[COX_ROOM_MUTTADILES] = 1;
            }
            break;
        }
        case COX_ROOM_TEKTON: {
            world_obj_add(w, COX_OBJ_STINKHORN, 5, tile, WORLD_NO_OWNER, 0, 3000);
            world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_OVERLOAD * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
            world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_OVERLOAD * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
            world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_PRAYER_ENHANCE * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
            world_obj_add(w, COX_OBJ_POTION_BASE + COX_LINE_REVITALISATION * 12 + 2 * 4 + 3, 1, tile, WORLD_NO_OWNER, 0, 3000);
            c->room_complete[COX_ROOM_TEKTON] = 1;
            break;
        }
        case COX_ROOM_OLM: {
            CoxOlmState* o = &c->olm;
            if (role == 2 || role == 3) {
                if (role == 2) o->melee_down = 1;
                if (role == 3) o->mage_down = 1, o->clench_until = 0;
                if (!o->claw_down_tick) o->claw_down_tick = w->tick;
                if (o->melee_down && o->mage_down) o->stage = COX_OLM_SINKING, o->stage_tick = w->tick;
            } else if (role == 1 && cox_olm_final(o)) {
                o->stage = COX_OLM_DONE;
                c->olm_dead = 1;
                c->finish_tick = w->tick;
                c->room_complete[COX_ROOM_OLM] = 1;
                memset(c->hazards, 0, sizeof(c->hazards));
                cox_set_olm_exit_open(w, 1);
                o->chest_loc_src = world_boss_loc_track_add(w, &c->locs, COX_LOC_REWARD_CHEST, COX_OLM_CHEST_X, COX_OLM_CHEST_Y, 0, 10, 0);
                cox_roll_ancient_chest(w);
            }
            break;
        }
        default: break;
    }
}

static inline void world_cox_land_hit(World* w, uint32_t agent, uint32_t i, int damage) {
    WorldCoxNpc* cn = cox_npc_of(w, i);
    if (!cn || !cn->active) return;
    WorldCox* c = w->cox;
    WorldNpcCombat* nc = &w->combat.npc[i];
    if (damage > nc->hp) damage = nc->hp;
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, damage, WORLD_SWING_WEAPON, 0, 0);
    if (damage > 0) cox_add_points(c, agent, damage * 5 * c->scale_combat / 126);

    if (cn->room == COX_ROOM_TIGHTROPE && cn->role >= 1 && cn->role <= 4) {
        int g = cn->role - 1;
        if (!c->rope.engaged[g]) c->rope.engaged[g] = 1, c->rope.next_shot[g] = w->tick + 2;
    } else if (cn->room == COX_ROOM_CRABS && cn->role >= 2 && cn->role <= 4) {
        uint8_t clr = cn->last_hit_style == ATTACK_STYLE_RANGED ? COX_CLR_GREEN : cn->last_hit_style == ATTACK_STYLE_MAGIC ? COX_CLR_BLUE : COX_CLR_RED;
        cox_crab_set_colour(w, cn->role - 2, clr, 5 + cox_rand(w, 10));
        return;
    } else if (cn->room == COX_ROOM_OLM && cn->role == 2 && c->olm.stage == COX_OLM_ACTIVE) {
        if (w->tick < c->olm.heal_until) {
            world_boss_heal_npc(w, i, 2 * damage, cn->max_hp);
            return;
        }
        if (!cox_olm_penultimate(&c->olm) && !c->olm.mage_down && damage * 20 >= cn->max_hp &&
            c->olm.null_tick && w->tick <= c->olm.null_tick + 8 && w->tick >= c->olm.clench_until) {
            c->olm.clench_until = w->tick + 45;
        }
    }
    nc->hp = (uint16_t)(nc->hp - damage);
    if (damage > 0) world_npc_damaged_set(w, i);
    if (!nc->hp) world_cox_on_npc_died(w, cn);
}

/* ---- Room ticks ---- */

static inline void cox_tick_tightrope(World* w) {
    WorldCox* c = w->cox;
    if (c->room_complete[COX_ROOM_TIGHTROPE]) return;
    for (int g = 0; g < 4; g++) {
        WorldCoxNpc* guard = cox_find_npc(w, COX_ROOM_TIGHTROPE, g + 1);
        if (!guard || !c->rope.engaged[g] || w->tick < c->rope.next_shot[g]) continue;
        int dist;
        uint32_t ag = cox_nearest_member(w, COX_ROOM_TIGHTROPE, w->npcs[guard->world_idx].x, w->npcs[guard->world_idx].y, 1, &dist);
        if (ag == WORLD_NO_AGENT || dist > 10) continue;
        uint32_t delay = (uint32_t)((46 + (g < 2 ? 5 : 10) * dist) / 30);
        cox_npc_attack_agent(w, guard, ag, g < 2 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC, 0, guard->max_hit, delay, 50);
        c->rope.next_shot[g] = w->tick + 4;
    }
}

static inline void cox_orb_end(World* w, WorldCoxNpc* orb) {
    if (orb) cox_despawn_npc(w, orb);
    w->cox->crabs.orb_colour = COX_CLR_NONE;
    w->cox->crabs.next_orb = w->tick + 1;
}

static inline void cox_tick_crabs(World* w) {
    WorldCox* c = w->cox;
    CoxCrabsState* s = &c->crabs;
    if (s->open_tick && w->tick >= s->open_tick && !s->open) {
        s->open = 1;
        WorldCoxNpc* orb = cox_find_npc(w, COX_ROOM_CRABS, 1);
        if (orb) cox_despawn_npc(w, orb);
        c->room_complete[COX_ROOM_CRABS] = 1;
    }
    if (c->room_complete[COX_ROOM_CRABS] || s->lit_count == 4) return;
    WorldCoxNpc* orb = cox_find_npc(w, COX_ROOM_CRABS, 1);
    if (!orb && w->tick >= s->next_orb) {
        /* Relief at (3317, 5364, 2) opens south onto (3317, 5363, 2), heading South (dir=2). */
        orb = cox_spawn_npc(w, COX_ROOM_CRABS, 1, COX_NPC_ORB_WHITE, COX_CRABS_RELIEF_X, COX_CRABS_RELIEF_Y - 1, 2, NULL, 0, 0, 0);
        orb->untargetable = 1;
        s->orb_dir = 2;
        s->orb_colour = COX_CLR_WHITE;
        s->orb_born = w->tick;
    } else if (orb && w->tick > s->orb_born) {
        WorldNpc* on = &w->npcs[orb->world_idx];
        int nx = on->x + COX_DIR4[s->orb_dir][0], ny = on->y + COX_DIR4[s->orb_dir][1];
        int done = 0;
        for (int i = 0; i < 4; i++) {
            if (s->lit[i] || COX_CRAB_CRYSTAL_XY[i][0] != nx || COX_CRAB_CRYSTAL_XY[i][1] != ny) continue;
            if (s->orb_colour == COX_CRAB_CRYSTAL_NEED[i]) {
                s->lit[i] = 1;
                s->lit_count++;
                for (int m = 0; m < c->party_n; m++) cox_add_points(c, c->party[m].agent, 500 / c->party_n);
                if (s->lit_count == 4) {
                    for (int k = 0; k < 3; k++) {
                        WorldCoxNpc* cb = cox_find_npc(w, COX_ROOM_CRABS, 2 + k);
                        if (cb) cox_despawn_npc(w, cb);
                    }
                    s->open_tick = w->tick + 7;
                }
            }
            cox_orb_end(w, orb);
            done = 1;
            break;
        }
        for (int k = 0; !done && k < 3; k++) {
            WorldCoxNpc* cb = cox_find_npc(w, COX_ROOM_CRABS, 2 + k);
            if (!cb) continue;
            const WorldNpc* cn = &w->npcs[cb->world_idx];
            if (cn->x != nx || cn->y != ny) continue;
            int clr = s->crab_colour[k];
            if (clr != COX_CLR_NONE && s->orb_colour != COX_CLR_WHITE && s->orb_colour != clr) {
                cox_orb_end(w, orb);
                done = 1;
                break;
            }
            if (s->orb_colour == COX_CLR_WHITE && clr != COX_CLR_NONE) {
                s->orb_colour = (int8_t)clr;
                cox_npc_set_form(w, orb, (uint16_t)(COX_NPC_ORB_WHITE + clr));
            }
            s->orb_dir = (int8_t)((s->orb_dir + 1) & 3);
            done = 1;
        }
        for (int m = 0; !done && m < c->party_n; m++) {
            uint32_t ag = c->party[m].agent;
            const WorldAgent* a = &w->agents[ag];
            if (a->placed && a->c.life == WORLD_LIFE_ALIVE && a->plane == 2 && a->p.x == nx && a->p.y == ny) {
                world_boss_damage_agent(w, ag, 22, WORLD_NONE32, 1);
                cox_orb_end(w, orb);
                done = 1;
            }
        }
        if (!done) {
            if (!cox_tile_walkable(w, nx, ny, 2)) cox_orb_end(w, orb);
            else world_boss_move_npc(w, orb->world_idx, nx, ny, 0);
        }
    }
    for (int k = 0; k < 3; k++) {
        WorldCoxNpc* cb = cox_find_npc(w, COX_ROOM_CRABS, 2 + k);
        if (!cb) continue;
        w->combat.npc[cb->world_idx].hp = cb->max_hp;
        if (s->crab_colour[k] != COX_CLR_NONE && w->tick >= s->crab_colour_until[k]) cox_crab_set_colour(w, k, COX_CLR_NONE, 0);
        int dist;
        WorldNpc* cn = &w->npcs[cb->world_idx];
        uint32_t ag = cox_nearest_member(w, COX_ROOM_CRABS, cn->x, cn->y, 1, &dist);
        if (ag == WORLD_NO_AGENT) continue;
        if (dist <= 1 && w->tick >= s->crab_next_swing[k]) {
            cox_npc_attack_agent(w, cb, ag, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, cb->max_hit, 1, 0);
            s->crab_next_swing[k] = w->tick + 4;
        } else if (w->tick >= s->crab_rooted_until[k] && dist <= 3 && dist > 1) {
            world_boss_step_toward(w, cb->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
        }
    }
}

static inline void cox_tick_shamans(World* w) {
    WorldCox* c = w->cox;
    CoxShamansState* s = &c->shamans;
    if (c->room_complete[COX_ROOM_SHAMANS]) return;
    if (s->open_tick) {
        if (w->tick >= s->open_tick) {
            for (int m = 0; m < 6; m++) {
                WorldCoxNpc* mn = cox_find_npc(w, COX_ROOM_SHAMANS, 3 + m);
                if (mn) cox_despawn_npc(w, mn);
            }
            c->room_complete[COX_ROOM_SHAMANS] = 1;
        }
        return;
    }
    uint32_t any_ag = cox_first_member_in(w, COX_ROOM_SHAMANS);
    if (any_ag == WORLD_NO_AGENT) return;
    if (!s->started) {
        s->started = 1;
        s->next_attack[0] = w->tick + 2;
        s->next_attack[1] = w->tick + 4;
        s->spawn_ready = w->tick + 10;
    }
    for (int i = 0; i < 2; i++) {
        WorldCoxNpc* sh = cox_find_npc(w, COX_ROOM_SHAMANS, 1 + i);
        if (!sh) continue;
        WorldNpc* sn = &w->npcs[sh->world_idx];
        if (s->jump_land[i]) {
            if (w->tick >= s->jump_land[i]) {
                s->jump_land[i] = 0;
                world_boss_move_npc(w, sh->world_idx, s->jump_x[i], s->jump_y[i], 0);
                sh->untargetable = 0;
            }
            continue;
        }
        int dist;
        uint32_t ag = cox_nearest_member(w, COX_ROOM_SHAMANS, sn->x, sn->y, sn->size, &dist);
        if (ag == WORLD_NO_AGENT) continue;
        const WorldAgent* a = &w->agents[ag];
        if (dist > 8 || !world_line_of_sight(w, 0, a->p.x, a->p.y, sn->x, sn->y, sn->size, sn->size)) {
            world_boss_step_toward(w, sh->world_idx, a->p.x, a->p.y, 0, 0);
            continue;
        }
        if (w->tick < s->next_attack[i]) continue;
        int adj = dist <= 1;
        uint32_t roll = cox_rand(w, adj ? 7 : 6);
        if (roll == 4) {
            CoxHazard hz = {.kind = COX_HAZ_STRIKE, .radius = 2, .style = ATTACK_STYLE_NONE,
                            .flags = cox_rand(w, 4) == 0 ? COX_HAZ_POISON : 0, .x = (int16_t)a->p.x, .y = (int16_t)a->p.y,
                            .plane = 0, .land_tick = w->tick + 3, .min = 20, .max = 35, .source = sh->world_idx};
            cox_add_hazard(w, &hz);
            s->next_attack[i] = w->tick + 4;
        } else if (roll == 5) {
            int jx = a->p.x - 1, jy = a->p.y - 1, ok = 1;
            for (int tx = 0; tx < 3 && ok; tx++)
                for (int ty = 0; ty < 3 && ok; ty++) ok = cox_tile_walkable(w, jx + tx, jy + ty, 0);
            if (!ok) {
                cox_npc_attack_agent(w, sh, ag, ATTACK_STYLE_RANGED, 0, sh->max_hit, 2, 0);
                s->next_attack[i] = w->tick + 4;
            } else {
                s->jump_land[i] = w->tick + 4;
                s->jump_x[i] = (int16_t)jx, s->jump_y[i] = (int16_t)jy;
                sh->untargetable = 1;
                CoxHazard hz = {.kind = COX_HAZ_STRIKE, .radius = 1, .style = ATTACK_STYLE_NONE, .x = (int16_t)a->p.x, .y = (int16_t)a->p.y,
                                .plane = 0, .land_tick = w->tick + 5, .min = 20, .max = 25, .source = WORLD_NONE32};
                cox_add_hazard(w, &hz);
                s->next_attack[i] = w->tick + 8;
            }
        } else if (roll == 6) {
            cox_npc_attack_agent(w, sh, ag, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, cox_npc_max_hit(sh->combat.str_level, 52), 1, 0);
            s->next_attack[i] = w->tick + 4;
        } else {
            cox_npc_attack_agent(w, sh, ag, ATTACK_STYLE_RANGED, 0, sh->max_hit, 2, 0);
            s->next_attack[i] = w->tick + 4;
        }
    }
    if (w->tick >= s->spawn_ready && cox_rand(w, 61) == 0) {
        const WorldAgent* a = &w->agents[any_ag];
        static const int8_t off[3][2] = {{0, 0}, {-1, 0}, {1, 0}};
        int placed = 0;
        for (int m = 0; m < 6 && placed < 3; m++) {
            if (cox_find_npc(w, COX_ROOM_SHAMANS, 3 + m)) continue;
            int sx = a->p.x + off[placed][0], sy = a->p.y + off[placed][1];
            if (!cox_tile_walkable(w, sx, sy, 0)) sx = a->p.x, sy = a->p.y;
            cox_spawn_npc(w, COX_ROOM_SHAMANS, 3 + m, COX_NPC_SHAMAN_SPAWN, sx, sy, 0, NULL, 0, 0, 0);
            s->minion_fuse[m] = w->tick + 10 + cox_rand(w, 11) + (uint32_t)placed;
            placed++;
        }
        s->spawn_ready = w->tick + 33;
    }
    for (int m = 0; m < 6; m++) {
        WorldCoxNpc* mn = cox_find_npc(w, COX_ROOM_SHAMANS, 3 + m);
        if (!mn) continue;
        WorldNpc* nn = &w->npcs[mn->world_idx];
        if (w->tick >= s->minion_fuse[m]) {
            CoxHazard hz = {.kind = COX_HAZ_STRIKE, .radius = 2, .style = ATTACK_STYLE_NONE, .x = (int16_t)nn->x, .y = (int16_t)nn->y,
                            .plane = 0, .land_tick = w->tick, .min = 5, .max = 10, .source = WORLD_NONE32};
            cox_add_hazard(w, &hz);
            cox_despawn_npc(w, mn);
        } else {
            int d;
            uint32_t ag = cox_nearest_member(w, COX_ROOM_SHAMANS, nn->x, nn->y, 1, &d);
            if (ag != WORLD_NO_AGENT && d > 1) world_boss_step_toward(w, mn->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
        }
    }
}

static inline int cox_mutt_heal(World* w, int idx, WorldCoxNpc* m) {
    CoxMuttState* s = &w->cox->mutt;
    if (s->tree_down || s->meals[idx] >= 3) return 0;
    WorldNpcCombat* nc = &w->combat.npc[m->world_idx];
    if (!s->to_tree[idx]) {
        if (nc->hp * 2 >= m->max_hp) return 0;
        s->to_tree[idx] = 1, s->bites[idx] = 0, s->tree_walk_start[idx] = w->tick;
    }
    WorldNpc* n = &w->npcs[m->world_idx];
    if (encounter_rect_distance(n->x, n->y, n->size, COX_MUTT_TREE_X, COX_MUTT_TREE_Y, 2) <= 2) {
        world_boss_heal_npc(w, m->world_idx, m->max_hp * 15 / 100, m->max_hp);
        if (++s->bites[idx] >= 3) s->to_tree[idx] = 0, s->meals[idx]++;
        return 1;
    }
    if (w->tick > s->tree_walk_start[idx] + 25) {
        s->to_tree[idx] = 0, s->meals[idx]++;
        return 0;
    }
    world_boss_step_toward(w, m->world_idx, COX_MUTT_TREE_X + 2, COX_MUTT_TREE_Y + 2, 0, 0);
    return 1;
}

static inline void cox_tick_muttadiles(World* w) {
    WorldCox* c = w->cox;
    CoxMuttState* s = &c->mutt;
    if (c->room_complete[COX_ROOM_MUTTADILES]) return;
    int here = cox_first_member_in(w, COX_ROOM_MUTTADILES) != WORLD_NO_AGENT;
    if (!s->started) {
        if (!here) return;
        s->started = 1;
        s->next_attack[0] = w->tick + 2;
        s->next_sweep = w->tick + 6;
    }
    if (s->phase == COX_MUTT_SMALL) {
        WorldCoxNpc* sm = cox_find_npc(w, COX_ROOM_MUTTADILES, 1);
        WorldCoxNpc* lg = cox_find_npc(w, COX_ROOM_MUTTADILES, 2);
        if (sm && here && !cox_mutt_heal(w, 0, sm)) {
            int dist;
            WorldNpc* sn = &w->npcs[sm->world_idx];
            uint32_t ag = cox_nearest_member(w, COX_ROOM_MUTTADILES, sn->x, sn->y, sn->size, &dist);
            if (ag != WORLD_NO_AGENT) {
                if (dist > 7) world_boss_step_toward(w, sm->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
                else if (w->tick >= s->next_attack[0]) {
                    if (dist <= 1 && cox_rand(w, 10) < 9)
                        cox_npc_attack_agent(w, sm, ag, ATTACK_STYLE_MELEE, MELEE_STYLE_STAB, cox_npc_max_hit(sm->combat.str_level, 48), 1, 0);
                    else
                        cox_npc_attack_agent(w, sm, ag, ATTACK_STYLE_RANGED, 0, sm->max_hit, 2, 50);
                    s->next_attack[0] = w->tick + 4;
                }
            }
        }
        if (lg && here && w->tick >= s->next_sweep) {
            s->next_sweep = w->tick + 6;
            for (int m = 0; m < c->party_n; m++) {
                uint32_t ag = c->party[m].agent;
                const WorldAgent* a = &w->agents[ag];
                if (cox_member_alive_in(a, COX_ROOM_MUTTADILES) && cox_rand(w, 3) == 0)
                    cox_npc_attack_agent(w, lg, ag, ATTACK_STYLE_MAGIC, 0, cox_npc_max_hit(lg->combat.magic_level, -8), 3, 50);
            }
        }
        return;
    }
    WorldCoxNpc* lg = cox_find_npc(w, COX_ROOM_MUTTADILES, 2);
    if (!lg) return;
    if (s->phase == COX_MUTT_EMERGING) {
        if (w->tick >= s->emerge_tick) {
            world_boss_move_npc(w, lg->world_idx, 3296 + 13, 5312 + 18, 0);
            cox_npc_set_form(w, lg, COX_NPC_MUTT_LARGE);
            lg->untargetable = 0;
            s->phase = COX_MUTT_LARGE;
            s->next_attack[1] = w->tick;
        }
        return;
    }
    if (!here || cox_mutt_heal(w, 1, lg)) return;
    int dist;
    WorldNpc* ln = &w->npcs[lg->world_idx];
    uint32_t ag = cox_nearest_member(w, COX_ROOM_MUTTADILES, ln->x, ln->y, ln->size, &dist);
    if (ag == WORLD_NO_AGENT) return;
    if (dist > 8) { world_boss_step_toward(w, lg->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0); return; }
    if (w->tick < s->next_attack[1]) return;
    s->next_attack[1] = w->tick + 4;
    if (dist <= 1) {
        int mh = cox_npc_max_hit(lg->combat.str_level, 55);
        if (cox_rand(w, 4) == 0) cox_npc_attack_agent(w, lg, ag, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, mh * 3 / 2, 1, 50);
        else cox_npc_attack_agent(w, lg, ag, ATTACK_STYLE_MELEE, MELEE_STYLE_STAB, mh, 1, 50);
        return;
    }
    if (s->large_run >= 3 && cox_rand(w, 2) == 0) s->large_style ^= 1, s->large_run = 0;
    s->large_run++;
    if (s->large_style) cox_npc_attack_agent(w, lg, ag, ATTACK_STYLE_MAGIC, 0, cox_npc_max_hit(lg->combat.magic_level, -8), 3, 50);
    else cox_npc_attack_agent(w, lg, ag, ATTACK_STYLE_RANGED, 0, lg->max_hit, 2, 50);
}

static inline void cox_tekton_bonuses(WorldCoxNpc* tek, int enraged) {
    tek->combat.def_stab = enraged ? 280 : 155;
    tek->combat.def_slash = enraged ? 290 : 165;
    tek->combat.def_crush = enraged ? 180 : 105;
    tek->max_hit = (uint16_t)cox_npc_max_hit(tek->combat.str_level, enraged ? 30 : 20);
}

static inline void cox_tick_tekton(World* w) {
    WorldCox* c = w->cox;
    CoxTektonState* s = &c->tekton;
    WorldCoxNpc* tek = cox_find_npc(w, COX_ROOM_TEKTON, 1);
    if (!tek || c->room_complete[COX_ROOM_TEKTON]) return;
    WorldNpc* tn = &w->npcs[tek->world_idx];
    int dist;
    uint32_t ag = cox_nearest_member(w, COX_ROOM_TEKTON, tn->x, tn->y, tn->size, &dist);
    switch (s->phase) {
        case COX_TEK_WAIT:
            if (ag != WORLD_NO_AGENT && dist <= 4) s->phase = COX_TEK_RISE, s->phase_tick = w->tick;
            break;
        case COX_TEK_RISE:
            if (w->tick >= s->phase_tick + 4) cox_npc_set_form(w, tek, COX_NPC_TEK_WALK), s->phase = COX_TEK_APPROACH;
            break;
        case COX_TEK_APPROACH:
            if (ag != WORLD_NO_AGENT && dist <= 1) {
                cox_npc_set_form(w, tek, s->enraged ? COX_NPC_TEK_FIGHT_ENR : COX_NPC_TEK_FIGHT);
                s->next_swing = w->tick + (s->repaired ? 2 : 3);
                s->session_end = w->tick + (s->repaired ? 47 : 27);
                if (s->enraged) s->enrage_end = w->tick + 17;
                s->phase = COX_TEK_FIGHT;
            } else if (ag != WORLD_NO_AGENT) {
                world_boss_step_toward(w, tek->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
            }
            break;
        case COX_TEK_FIGHT:
            if (s->enraged && w->tick >= s->enrage_end) {
                s->enraged = 0;
                cox_tekton_bonuses(tek, 0);
                cox_npc_set_form(w, tek, COX_NPC_TEK_FIGHT);
            }
            if (w->tick < s->next_swing) break;
            if (w->tick >= s->session_end || ag == WORLD_NO_AGENT || dist > 1) {
                cox_npc_set_form(w, tek, s->enraged ? COX_NPC_TEK_WALK_ENR : COX_NPC_TEK_WALK);
                s->phase = COX_TEK_RETURN;
                break;
            }
            {
                static const int mt[3] = {MELEE_STYLE_STAB, MELEE_STYLE_SLASH, MELEE_STYLE_CRUSH};
                uint32_t k = cox_rand(w, 3);
                cox_npc_attack_agent(w, tek, ag, ATTACK_STYLE_MELEE, mt[k], tek->max_hit, k == 1 ? 2 : 1, 50);
                s->next_swing = w->tick + 3;
            }
            break;
        case COX_TEK_RETURN:
            if (tn->x == COX_TEK_WORK_X && tn->y == COX_TEK_WORK_Y) {
                cox_npc_set_form(w, tek, COX_NPC_TEK_ANVIL);
                s->phase = COX_TEK_ANVIL;
                s->repaired = 1;
                s->anvil_end = w->tick + 15 + cox_rand(w, 7);
                s->next_heal = w->tick + 3;
                s->next_spark = w->tick + 1 + cox_rand(w, 4);
            } else {
                world_boss_step_toward(w, tek->world_idx, COX_TEK_WORK_X, COX_TEK_WORK_Y, 0, 0);
            }
            break;
        case COX_TEK_ANVIL:
            if (w->tick >= s->next_heal) {
                world_boss_heal_npc(w, tek->world_idx, tek->max_hp / 100 + 1, tek->max_hp);
                s->next_heal = w->tick + 3;
            }
            if (w->tick >= s->next_spark) {
                for (int m = 0; m < c->party_n; m++) {
                    const WorldAgent* a = &w->agents[c->party[m].agent];
                    if (!cox_member_alive_in(a, COX_ROOM_TEKTON)) continue;
                    int d = encounter_rect_distance(tn->x, tn->y, tn->size, a->p.x, a->p.y, 1);
                    CoxHazard hz = {.kind = COX_HAZ_STRIKE, .radius = 1, .style = ATTACK_STYLE_NONE, .x = (int16_t)a->p.x, .y = (int16_t)a->p.y,
                                    .plane = 1, .land_tick = w->tick + (uint32_t)((60 + 5 * d + 15) / 30 + 1), .min = 10, .max = 20, .source = tek->world_idx};
                    cox_add_hazard(w, &hz);
                }
                s->next_spark = w->tick + 4;
            }
            if (w->tick >= s->anvil_end) {
                s->enraged = 1;
                cox_tekton_bonuses(tek, 1);
                cox_npc_set_form(w, tek, COX_NPC_TEK_WALK_ENR);
                s->phase = COX_TEK_APPROACH;
            }
            break;
    }
}

static inline void cox_tick_olm(World* w) {
    WorldCox* c = w->cox;
    CoxOlmState* o = &c->olm;
    uint32_t now = w->tick;
    WorldCoxNpc* head = cox_find_npc(w, COX_ROOM_OLM, 1);
    switch (o->stage) {
        case COX_OLM_WAIT:
        case COX_OLM_DONE:
            return;
        case COX_OLM_RISING:
            if (now >= o->stage_tick + 5) {
                if (head) cox_npc_set_form(w, head, COX_NPC_OLM_HEAD), head->untargetable = (uint8_t)!cox_olm_final(o);
                WorldCoxNpc* melee = cox_find_npc(w, COX_ROOM_OLM, 2);
                WorldCoxNpc* mage = cox_find_npc(w, COX_ROOM_OLM, 3);
                if (melee && !cox_olm_final(o)) cox_npc_set_form(w, melee, COX_NPC_OLM_MELEE), melee->untargetable = 0;
                if (mage && !cox_olm_final(o)) cox_npc_set_form(w, mage, COX_NPC_OLM_MAGE), mage->untargetable = 0;
                o->stage = COX_OLM_ACTIVE;
                o->next_step = now + (o->phase == 1 ? 4 : 8);
            }
            return;
        case COX_OLM_ACTIVE:
            if (!head) return;
            cox_olm_tick_mechanics(w, head);
            if (now >= o->next_step) {
                o->next_step = now + 4;
                int step = o->step;
                o->step = (uint8_t)((o->step + 1) & 3);
                if (step == COX_OLM_STEP_NULL) o->null_tick = now;
                uint32_t target_ag = WORLD_NO_AGENT, fallback_ag = WORLD_NO_AGENT;
                for (int m = 0; m < c->party_n; m++) {
                    uint32_t ag = c->party[m].agent;
                    const WorldAgent* a = &w->agents[ag];
                    if (!cox_member_alive_in(a, COX_ROOM_OLM)) continue;
                    if (fallback_ag == WORLD_NO_AGENT) fallback_ag = ag;
                    if (cox_olm_in_view(o->facing, a->p.y)) { target_ag = ag; break; }
                }
                if (target_ag == WORLD_NO_AGENT) {
                    if (fallback_ag != WORLD_NO_AGENT) {
                        int y = w->agents[fallback_ag].p.y;
                        o->facing = (uint8_t)(cox_olm_in_view(COX_OLM_VIEW_MIDDLE, y) ? COX_OLM_VIEW_MIDDLE
                                            : cox_olm_in_view(COX_OLM_VIEW_SOUTH, y)  ? COX_OLM_VIEW_SOUTH
                                                                                      : COX_OLM_VIEW_NORTH);
                    }
                    if (step == COX_OLM_STEP_BASIC1 || step == COX_OLM_STEP_BASIC2) o->owed_basic = 1;
                    if (step == COX_OLM_STEP_SPECIAL && !cox_olm_final(o))
                        o->special = (uint8_t)((o->special + 1) % (cox_olm_penultimate(o) ? 4 : 3));
                } else {
                    if (o->siphon_cooldown) o->siphon_cooldown--;
                    if (step == COX_OLM_STEP_BASIC1 || step == COX_OLM_STEP_BASIC2 || o->owed_basic) {
                        if (cox_rand(w, cox_olm_final(o) ? 2 : 3) == 0) cox_olm_power_attack(w, head, target_ag);
                        else cox_olm_auto(w, head, target_ag);
                        o->owed_basic = 0;
                    }
                    if (step == COX_OLM_STEP_SPECIAL && !cox_olm_final(o)) {
                        WorldCoxNpc* claw = cox_find_npc(w, COX_ROOM_OLM, 2);
                        if (claw && !o->melee_down && now >= o->clench_until) cox_olm_special(w, target_ag);
                        else o->special = (uint8_t)((o->special + 1) % (cox_olm_penultimate(o) ? 4 : 3));
                    }
                }
            }
            if (cox_olm_penultimate(o) && o->claw_down_tick && !(o->melee_down && o->mage_down) && now >= o->claw_down_tick + 50) {
                int role = o->melee_down ? 2 : 3, x, y;
                cox_olm_wall_xy(o->west, role, &x, &y);
                cox_spawn_npc(w, COX_ROOM_OLM, role, role == 2 ? COX_NPC_OLM_MELEE : COX_NPC_OLM_MAGE, x, y, 0,
                              role == 2 ? &COX_STAT_OLM_MELEE : &COX_STAT_OLM_MAGE, 1, 1, 0);
                if (role == 2) o->melee_down = 0; else o->mage_down = 0;
                o->claw_down_tick = 0;
            }
            return;
        case COX_OLM_SINKING:
            cox_olm_tick_mechanics(w, head);
            if (now >= o->stage_tick + 4) {
                if (head) cox_npc_set_form(w, head, COX_NPC_OLM_HEAD_SPAWN), head->untargetable = 1;
                o->stage = COX_OLM_SHOWER;
                o->stage_tick = now;
                o->next_shower = now + 6;
            }
            return;
        case COX_OLM_SHOWER:
            cox_olm_tick_mechanics(w, head);
            if (now <= o->stage_tick + 34 && now >= o->next_shower) {
                o->next_shower = now + 4;
                CoxHazard hz = {.kind = COX_HAZ_STRIKE, .radius = 1, .style = ATTACK_STYLE_NONE,
                                .x = (int16_t)(COX_OLM_MIN_X + (int)cox_rand(w, 10)), .y = (int16_t)(COX_OLM_MIN_Y + (int)cox_rand(w, 19)),
                                .plane = 0, .land_tick = now + 2, .min = 16, .max = 25, .edge_min = 10, .edge_max = 16,
                                .source = head ? head->world_idx : WORLD_NONE32};
                cox_add_hazard(w, &hz);
                for (int m = 0; m < c->party_n; m++) {
                    const WorldAgent* a = &w->agents[c->party[m].agent];
                    if (!cox_member_alive_in(a, COX_ROOM_OLM)) continue;
                    hz.x = (int16_t)a->p.x, hz.y = (int16_t)a->p.y, hz.land_tick = now + 4;
                    cox_add_hazard(w, &hz);
                }
            }
            if (now >= o->stage_tick + 34) {
                o->phase++;
                if (!cox_olm_final(o)) o->west ^= 1;
                cox_olm_rise(w);
            }
            return;
    }
}

/* ---- Raid potion effects & skilling actions ---- */

static inline void cox_overload_boost(WorldAgent* a, uint8_t tier) {
    static const int flat[3] = {4, 5, 6}, pct[3] = {10, 13, 16};
    static const OsrsSkill sk[5] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};
    for (int i = 0; i < 5; i++) {
        int base = a->p.base[sk[i]];
        int want = base + flat[tier] + base * pct[tier] / 100;
        if (a->p.current[sk[i]] < want) a->p.current[sk[i]] = (int16_t)want;
    }
}

static inline void cox_tick_member_effects(World* w) {
    WorldCox* c = w->cox;
    /* Herb patches grow 1 stage every 13 ticks (4 stages = 52 ticks). */
    for (int p = 0; p < 2; p++) {
        if (!c->farm.herb[p] || c->farm.stage[p] >= 4) continue;
        uint32_t st = (w->tick - c->farm.planted_tick[p]) / 13u;
        c->farm.stage[p] = (uint8_t)(st > 4 ? 4 : st);
    }
    for (int m = 0; m < c->party_n; m++) {
        CoxMember* pm = &c->party[m];
        uint32_t ag = pm->agent;
        WorldAgent* a = &w->agents[ag];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) continue;
        if (pm->overload_hits_left && w->tick >= pm->overload_next_dmg) {
            world_boss_damage_agent(w, ag, 10, WORLD_NONE32, 1);
            pm->overload_hits_left--;
            pm->overload_next_dmg = w->tick + 2;
        }
        if (pm->overload_until) {
            if (w->tick >= pm->overload_until) {
                pm->overload_until = 0;
                world_restore_stat(&a->p, OSRS_SKILL_HITPOINTS, 50, 0);
            } else if (w->tick >= pm->overload_next_boost) {
                cox_overload_boost(a, pm->overload_tier);
                pm->overload_next_boost = w->tick + 25;
            }
        }
        if (pm->enhance_until) {
            if (w->tick >= pm->enhance_until) pm->enhance_until = 0;
            else if (w->tick >= pm->enhance_next_pulse) {
                if (a->p.current[OSRS_SKILL_PRAYER] < a->p.base[OSRS_SKILL_PRAYER]) a->p.current[OSRS_SKILL_PRAYER]++;
                pm->enhance_next_pulse = w->tick + pm->enhance_interval;
            }
        }
        if (!pm->act_kind || w->tick < pm->act_next_tick) continue;
        switch (pm->act_kind) {
            case COX_ACT_ROPE: {
                int k = pm->act_param;
                int nx = pm->act_x + pm->act_dx * (k + 1), ny = COX_ROPE_Y;
                world_agent_place(w, ag, (uint32_t)nx, (uint32_t)ny, 1);
                if (k == 0) {
                    for (int g = 0; g < 4; g++)
                        if (!c->rope.engaged[g]) c->rope.engaged[g] = 1, c->rope.next_shot[g] = w->tick + 1;
                }
                if (k >= COX_ROPE_X1 - COX_ROPE_X0) {
                    pm->act_kind = COX_ACT_NONE;
                    w_stat_advance(w, ag, OSRS_SKILL_AGILITY, 200);
                } else {
                    pm->act_param = (uint8_t)(k + 1), pm->act_next_tick = w->tick + 1;
                }
                break;
            }
            case COX_ACT_MEAT_TREE: {
                if (c->mutt.tree_down || cox_room_at(a->p.x, a->p.y, a->plane) != COX_ROOM_MUTTADILES) {
                    pm->act_kind = COX_ACT_NONE;
                    break;
                }
                pm->act_next_tick = w->tick + 5;
                int wc = a->p.current[OSRS_SKILL_WOODCUTTING];
                if ((int)cox_rand(w, 100) < 20 + 58 * (wc - 1) / 98) {
                    int dmg = wc / 2 - 7 + (int)cox_rand(w, 11);
                    if (dmg < 1) dmg = 1;
                    c->mutt.tree_hp -= dmg;
                    w_stat_advance(w, ag, OSRS_SKILL_WOODCUTTING, 450);
                    cox_add_points(c, ag, 3);
                    if (c->mutt.tree_hp <= 0) {
                        c->mutt.tree_down = 1;
                        world_boss_loc_track_revert_one(w, &c->locs, &c->mutt.tree_loc_src);
                        pm->act_kind = COX_ACT_NONE;
                    }
                }
                break;
            }
            case COX_ACT_PICK: {
                int pi = pm->act_param;
                if (pi >= 2 || !c->farm.herb[pi] || c->farm.stage[pi] < 4) { pm->act_kind = COX_ACT_NONE; break; }
                static const uint16_t grimy[4] = {0, COX_OBJ_GRIMY_NOXIFER, COX_OBJ_GRIMY_GOLPAR, COX_OBJ_GRIMY_BUCHU};
                static const uint32_t hxp[4] = {0, 300, 100, 150};
                w_give(w, ag, grimy[c->farm.herb[pi]], 1);
                w_stat_advance(w, ag, OSRS_SKILL_FARMING, hxp[c->farm.herb[pi]]);
                pm->act_next_tick = w->tick + 2;
                if (--c->farm.picks_left[pi] == 0) c->farm.herb[pi] = c->farm.stage[pi] = 0, pm->act_kind = COX_ACT_NONE;
                break;
            }
            case COX_ACT_RAKE: {
                static const uint16_t seeds[3] = {COX_OBJ_SEED_GOLPAR, COX_OBJ_SEED_BUCHU, COX_OBJ_SEED_NOXIFER};
                uint32_t k = cox_rand(w, 2);
                if (k >= c->farm.last_weed_seed) k++;
                c->farm.last_weed_seed = (uint8_t)k;
                w_give(w, ag, seeds[k], 1 + cox_rand(w, 3));
                w_stat_advance(w, ag, OSRS_SKILL_FARMING, 40);
                pm->act_kind = COX_ACT_NONE;
                break;
            }
            default: pm->act_kind = COX_ACT_NONE; break;
        }
    }
}

/* ---- Storage helpers (Private & Shared) ---- */

static inline int world_cox_storage_deposit(World* w, uint32_t agent, int shared, uint16_t obj, uint32_t qty) {
    WorldCox* c = w->cox;
    if (!c || !qty) return 0;
    int m = cox_member_idx(c, agent);
    if (m < 0 || w_inv_count(w, agent, obj) < qty) return 0;
    uint16_t* so = shared ? c->shared_obj : c->party[m].priv_obj;
    uint32_t* sq = shared ? c->shared_qty : c->party[m].priv_qty;
    int empty = -1;
    for (int i = 0; i < COX_STORAGE_SLOTS; i++) {
        if (so[i] == obj) { w_inv_del(w, agent, obj, qty); sq[i] += qty; return 1; }
        if (empty < 0 && so[i] == 0) empty = i;
    }
    if (empty < 0) return 0;
    w_inv_del(w, agent, obj, qty);
    so[empty] = obj, sq[empty] = qty;
    return 1;
}

static inline int world_cox_storage_withdraw(World* w, uint32_t agent, int shared, uint16_t obj, uint32_t qty) {
    WorldCox* c = w->cox;
    if (!c || !qty) return 0;
    int m = cox_member_idx(c, agent);
    if (m < 0) return 0;
    uint16_t* so = shared ? c->shared_obj : c->party[m].priv_obj;
    uint32_t* sq = shared ? c->shared_qty : c->party[m].priv_qty;
    for (int i = 0; i < COX_STORAGE_SLOTS; i++) {
        if (so[i] != obj || sq[i] < qty) continue;
        if (!osrs_obj_inv_add(&w->agents[agent].inv, obj, qty)) return 0;
        sq[i] -= qty;
        if (!sq[i]) so[i] = 0;
        return 1;
    }
    return 0;
}

/* ---- Raid lifecycle: enter, start, death, leave, teardown ---- */

static inline void cox_purge_raid_items(World* w, uint32_t agent, int drop) {
    WorldAgent* a = &w->agents[agent];
    uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
        uint16_t o = a->inv.obj[i];
        if (o == OSRS_OBJ_NONE || !cox_raid_item(o)) continue;
        if (drop) world_obj_add(w, o, a->inv.count[i], tile, agent, 0, 3000);
        a->inv.obj[i] = OSRS_OBJ_NONE, a->inv.count[i] = 0, a->inv.vars[i] = 0, a->inv.rev = osrs_rev_next(a->inv.rev);
    }
}

static inline void world_cox_teardown(World* w) {
    WorldCox* c = w->cox;
    if (!c) return;
    for (int s = 0; s < COX_MAX_NPCS; s++)
        if (c->npcs[s].active) cox_despawn_npc(w, &c->npcs[s]);
    world_boss_loc_track_revert(w, &c->locs);
    if (c->olm_exit_cleared) cox_set_olm_exit_open(w, 0);
    free(c);
    w->cox = NULL;
}

static inline void cox_enter_lobby(World* w, uint32_t agent) {
    if (!w->cox) {
        uint32_t oc = w->owned_cap ? w->owned_cap : WORLD_OWNED_NPCS;
        WorldCox* c = (WorldCox*)calloc(1, sizeof(WorldCox) + oc);
        if (!c) world_abort("cox allocation failed");
        c->owned_cap = oc;
        memset(c->owned_map, COX_NO_SLOT, oc);
        c->in_raid = 1;
        c->room_complete[COX_ROOM_START] = 1;
        c->room_complete[COX_ROOM_END] = 1;
        w->cox = c;
    }
    WorldCox* c = w->cox;
    if (cox_member_idx(c, agent) < 0) {
        if (c->started || c->party_n >= COX_MAX_PARTY) return;
        CoxMember* pm = &c->party[c->party_n++];
        memset(pm, 0, sizeof(*pm));
        pm->agent = (uint16_t)agent;
    }
    world_agent_place(w, agent, (uint32_t)COX_ROOMS[COX_ROOM_START].entry_x, (uint32_t)COX_ROOMS[COX_ROOM_START].entry_y, 0);
    w->agents[agent].p.run_energy = OSRS_RUN_ENERGY_FULL;
}

static inline void cox_start_raid(World* w) {
    WorldCox* c = w->cox;
    if (c->started) return;
    c->started = 1;
    c->start_tick = w->tick;
    int max_cb = 60, max_hp = 10;
    for (int m = 0; m < c->party_n; m++) {
        const WorldAgent* a = &w->agents[c->party[m].agent];
        int cb = world_combat_level(&a->p);
        int hp = a->p.base[OSRS_SKILL_HITPOINTS];
        if (cb > max_cb) max_cb = cb;
        if (hp > max_hp) max_hp = hp;
    }
    c->scale_combat = cox_clamp(max_cb, 60, 126);
    c->scale_hp = cox_clamp(55 + 44 * max_hp / 99, 55, 99);
}

static inline void cox_remove_member(World* w, uint32_t agent, int teleport_exit) {
    WorldCox* c = w->cox;
    if (!c) return;
    int m = cox_member_idx(c, agent);
    if (m < 0) return;
    cox_purge_raid_items(w, agent, 0);
    if (teleport_exit) {
        world_agent_place(w, agent, COX_EXIT_X, COX_EXIT_Y, 0);
        w->agents[agent].p.run_energy = OSRS_RUN_ENERGY_FULL;
    }
    c->total_points -= c->party[m].points;
    if (c->total_points < 0) c->total_points = 0;
    c->party[m] = c->party[--c->party_n];
    if (c->party_n == 0) world_cox_teardown(w);
}

static inline void cox_leave_raid(World* w, uint32_t agent) {
    cox_remove_member(w, agent, 1);
}

static inline int world_cox_on_agent_death(World* w, uint32_t agent) {
    WorldCox* c = w->cox;
    if (!c) return 0;
    int m = cox_member_idx(c, agent);
    if (m < 0) return 0;
    WorldAgent* a = &w->agents[agent];
    if (cox_room_at(a->p.x, a->p.y, a->plane) < 0) {
        cox_remove_member(w, agent, 0);
        return 0;
    }
    cox_purge_raid_items(w, agent, 1);
    int32_t lost = c->party[m].points * 40 / 100;
    c->party[m].points -= lost;
    c->total_points -= lost;
    c->party[m].act_kind = COX_ACT_NONE;
    c->party[m].overload_until = c->party[m].overload_hits_left = 0;
    c->party[m].enhance_until = c->party[m].drip_until = c->party[m].burn_hits = 0;
    c->party[m].teleport_tick = c->party[m].sphere_tick = 0;
    int rx = c->reached_olm ? 3308 : COX_ROOMS[COX_ROOM_START].entry_x;
    int ry = c->reached_olm ? 5173 : COX_ROOMS[COX_ROOM_START].entry_y;
    return world_boss_safe_death_reset(w, agent, (uint16_t)rx, (uint16_t)ry, 0);
}

static inline void world_cox_agent_logout(World* w, uint32_t agent) {
    if (w->cox) cox_leave_raid(w, agent);
}

/* ---- Main raid tick & hash ---- */

static inline void world_cox_tick(World* w) {
    WorldCox* c = w->cox;
    if (!c || !c->in_raid) return;
    for (int m = 0; m < c->party_n; m++) {
        const WorldAgent* a = &w->agents[c->party[m].agent];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) continue;
        int r = cox_room_at(a->p.x, a->p.y, a->plane);
        if (r >= 0) cox_enter_room(w, r);
    }
    if (c->started) {
        if (c->room_spawned[COX_ROOM_TIGHTROPE]) cox_tick_tightrope(w);
        if (c->room_spawned[COX_ROOM_CRABS]) cox_tick_crabs(w);
        if (c->room_spawned[COX_ROOM_SHAMANS]) cox_tick_shamans(w);
        if (c->room_spawned[COX_ROOM_MUTTADILES]) cox_tick_muttadiles(w);
        if (c->room_spawned[COX_ROOM_TEKTON]) cox_tick_tekton(w);
        if (c->room_spawned[COX_ROOM_OLM]) cox_tick_olm(w);
    }
    cox_tick_hazards(w);
    cox_tick_member_effects(w);
}

static inline uint64_t world_cox_hash(const World* w, uint64_t h) {
    return osrs_world_fnv(h, w->cox, sizeof(WorldCox) + w->cox->owned_cap);
}

/* ---- Herblore, potions & target script dispatch ---- */

static inline int cox_is_potion(uint16_t obj) {
    return obj >= COX_OBJ_POTION_BASE && obj <= COX_OBJ_POTION_END;
}

static inline int cox_potion_member(const World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    int m = w->cox ? cox_member_idx(w->cox, agent) : -1;
    return m >= 0 && cox_room_at(a->p.x, a->p.y, a->plane) >= 0 ? m : -1;
}

static inline int cox_potion_hp_ok(const WorldPlayer* p, uint16_t obj) {
    return (obj - COX_OBJ_POTION_BASE) / 12 != COX_LINE_OVERLOAD || p->current[OSRS_SKILL_HITPOINTS] > 50;
}

static inline void cox_drink_potion(World* w, uint32_t agent, uint8_t slot, uint16_t obj) {
    WorldAgent* a = &w->agents[agent];
    int m = cox_potion_member(w, agent);
    if (m < 0) {
        if (slot < OSRS_INVENTORY_SIZE && a->inv.obj[slot] == obj) {
            a->inv.obj[slot] = OSRS_OBJ_NONE;
            a->inv.count[slot] = 0;
            a->inv.vars[slot] = 0;
            a->inv.rev = osrs_rev_next(a->inv.rev);
        }
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    if (slot >= OSRS_INVENTORY_SIZE || a->inv.obj[slot] != obj) return;
    if (!cox_potion_hp_ok(&a->p, obj) || !world_start_potion(&a->p, WORLD_RAID_DRINK_DELAY)) return;
    int off = obj - COX_OBJ_POTION_BASE;
    int line = off / 12, tier = (off % 12) / 4, dose = (off % 4) + 1;
    w_inv_consume(&a->inv, slot, dose > 1 ? (uint16_t)(obj - 1) : COX_OBJ_GOURD_EMPTY);
    static const int flat[3] = {4, 5, 6}, pct[3] = {10, 13, 16};
    switch (line) {
        case COX_LINE_ELDER: {
            static const OsrsSkill sk[3] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE};
            for (int i = 0; i < 3; i++) {
                int b = a->p.base[sk[i]], v = b + flat[tier] + b * pct[tier] / 100;
                if (a->p.current[sk[i]] < v) a->p.current[sk[i]] = (int16_t)v;
            }
            break;
        }
        case COX_LINE_TWISTED: {
            int b = a->p.base[OSRS_SKILL_RANGED], v = b + flat[tier] + b * pct[tier] / 100;
            if (a->p.current[OSRS_SKILL_RANGED] < v) a->p.current[OSRS_SKILL_RANGED] = (int16_t)v;
            break;
        }
        case COX_LINE_KODAI: {
            int b = a->p.base[OSRS_SKILL_MAGIC], v = b + flat[tier] + b * pct[tier] / 100;
            if (a->p.current[OSRS_SKILL_MAGIC] < v) a->p.current[OSRS_SKILL_MAGIC] = (int16_t)v;
            break;
        }
        case COX_LINE_XERICS_AID: {
            static const int hp_p[3] = {10, 13, 15}, hp_f[3] = {2, 4, 5};
            world_boost_stat(&a->p, OSRS_SKILL_HITPOINTS, hp_f[tier], hp_p[tier]);
            int bd = a->p.base[OSRS_SKILL_DEFENCE], dcap = bd + bd * (10 + 5 * tier) / 100 + 2 + tier;
            if (a->p.current[OSRS_SKILL_DEFENCE] < dcap) a->p.current[OSRS_SKILL_DEFENCE] = (int16_t)dcap;
            static const OsrsSkill dr[4] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};
            for (int i = 0; i < 4; i++) {
                int v = a->p.current[dr[i]] - a->p.current[dr[i]] / 10 - 2;
                a->p.current[dr[i]] = (int16_t)(v < 1 ? 1 : v);
            }
            break;
        }
        case COX_LINE_REVITALISATION: {
            static const int pr_p[3] = {20, 25, 30}, pr_f[3] = {6, 8, 10};
            for (int s = 0; s < OSRS_SKILL_COUNT; s++)
                if (s != OSRS_SKILL_HITPOINTS) world_restore_stat(&a->p, s, pr_f[tier], pr_p[tier]);
            break;
        }
        case COX_LINE_PRAYER_ENHANCE: {
            int pulses = a->p.base[OSRS_SKILL_PRAYER] / 2 + 31 - 8 * (2 - tier);
            if (pulses < 1) pulses = 1;
            int iv = cox_clamp(500 / pulses, 1, 63);
            CoxMember* pm = &w->cox->party[m];
            pm->enhance_interval = (uint16_t)iv;
            pm->enhance_until = w->tick + (uint32_t)(pulses * iv);
            pm->enhance_next_pulse = w->tick + (uint32_t)iv;
            break;
        }
        case COX_LINE_OVERLOAD: {
            CoxMember* pm = &w->cox->party[m];
            int active = pm->overload_until > w->tick;
            pm->overload_tier = (uint8_t)tier;
            pm->overload_until = w->tick + 500;
            pm->overload_next_boost = w->tick + 25;
            if (!active) pm->overload_hits_left = 5, pm->overload_next_dmg = w->tick + 1;
            cox_overload_boost(a, (uint8_t)tier);
            break;
        }
    }
}

static inline int cox_mix_potion(World* w, uint32_t agent, uint16_t herb) {
    static const struct { uint16_t herb, sec; uint8_t line; uint8_t lv[3]; uint16_t xp[3]; } REC[7] = {
        {COX_OBJ_GOLPAR, COX_OBJ_STINKHORN, COX_LINE_ELDER, {47, 59, 70}, {65, 100, 130}},
        {COX_OBJ_GOLPAR, COX_OBJ_CICELY, COX_LINE_TWISTED, {47, 59, 70}, {65, 100, 130}},
        {COX_OBJ_GOLPAR, COX_OBJ_JUICE, COX_LINE_KODAI, {47, 59, 70}, {65, 100, 130}},
        {COX_OBJ_BUCHU, COX_OBJ_STINKHORN, COX_LINE_REVITALISATION, {52, 65, 78}, {135, 200, 265}},
        {COX_OBJ_BUCHU, COX_OBJ_CICELY, COX_LINE_PRAYER_ENHANCE, {52, 65, 78}, {135, 200, 265}},
        {COX_OBJ_BUCHU, COX_OBJ_JUICE, COX_LINE_XERICS_AID, {52, 65, 78}, {135, 200, 265}},
        {COX_OBJ_NOXIFER, 0, COX_LINE_OVERLOAD, {60, 75, 90}, {335, 500, 665}},
    };
    const WorldAgent* a = &w->agents[agent];
    if (!w_inv_count(w, agent, COX_OBJ_GOURD_WATER) || !w_inv_count(w, agent, herb)) return 0;
    int lv = a->p.current[OSRS_SKILL_HERBLORE];
    for (int i = 0; i < 7; i++) {
        if (REC[i].herb != herb) continue;
        int tier = lv >= REC[i].lv[2] ? 2 : lv >= REC[i].lv[1] ? 1 : lv >= REC[i].lv[0] ? 0 : -1;
        if (tier < 0) continue;
        if (REC[i].sec) {
            if (!w_inv_count(w, agent, REC[i].sec)) continue;
            w_inv_del(w, agent, herb, 1);
            w_inv_del(w, agent, COX_OBJ_GOURD_WATER, 1);
            w_inv_del(w, agent, REC[i].sec, 1);
        } else {
            int t0 = -1, t1 = -1, t2 = -1;
            for (int t = 2; t >= 0; t--) {
                if (t0 < 0 && w_inv_count(w, agent, (uint16_t)(COX_OBJ_POTION_BASE + COX_LINE_ELDER * 12 + t * 4 + 3))) t0 = t;
                if (t1 < 0 && w_inv_count(w, agent, (uint16_t)(COX_OBJ_POTION_BASE + COX_LINE_TWISTED * 12 + t * 4 + 3))) t1 = t;
                if (t2 < 0 && w_inv_count(w, agent, (uint16_t)(COX_OBJ_POTION_BASE + COX_LINE_KODAI * 12 + t * 4 + 3))) t2 = t;
            }
            if (t0 < 0 || t1 < 0 || t2 < 0) continue;
            int min_t = t0 < t1 ? (t0 < t2 ? t0 : t2) : (t1 < t2 ? t1 : t2);
            if (min_t < tier) tier = min_t;
            w_inv_del(w, agent, herb, 1);
            w_inv_del(w, agent, COX_OBJ_GOURD_WATER, 1);
            w_inv_del(w, agent, (uint16_t)(COX_OBJ_POTION_BASE + COX_LINE_ELDER * 12 + t0 * 4 + 3), 1);
            w_inv_del(w, agent, (uint16_t)(COX_OBJ_POTION_BASE + COX_LINE_TWISTED * 12 + t1 * 4 + 3), 1);
            w_inv_del(w, agent, (uint16_t)(COX_OBJ_POTION_BASE + COX_LINE_KODAI * 12 + t2 * 4 + 3), 1);
        }
        w_give(w, agent, (uint16_t)(COX_OBJ_POTION_BASE + REC[i].line * 12 + tier * 4 + 3), 1);
        w_stat_advance(w, agent, OSRS_SKILL_HERBLORE, REC[i].xp[tier]);
        return 1;
    }
    return 0;
}

static inline uint16_t world_cox_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC && t->op == 1 && w->s->loc_def_cache_id[t->type] == COX_LOC_ENTRANCE) return WORLD_SCRIPT_COX;
    if (t->kind == WORLD_TARGET_HELD && t->op == 1 && cox_is_potion(t->type))
        return WORLD_SCRIPT_COX;
    if (__builtin_expect(w->cox == NULL, 1)) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        switch (cid) {
            case COX_LOC_EXIT_STEPS: case COX_LOC_PASSAGE: case COX_LOC_TIGHTROPE: case COX_LOC_KEYSTONE:
            case COX_LOC_HAMMER: case COX_LOC_BRONZE_AXE: case COX_LOC_HOLE_OLM: case COX_LOC_ROPE_OLM:
            case COX_LOC_BARRIER: case COX_LOC_STORAGE_TINY: case COX_LOC_STORAGE_SMALL:
            case COX_LOC_STORAGE_MEDIUM: case COX_LOC_STORAGE_LARGE: case COX_LOC_STORAGE_UNIT:
            case COX_LOC_OLD_TOOLS: case COX_LOC_GOURD_TREE: case COX_LOC_WEEDS: case COX_LOC_HERB_PATCH:
            case COX_LOC_GEYSER: case COX_LOC_ENERGY_WELL: case COX_LOC_SAPLING:
            case COX_LOC_REWARD_CHEST:
                if (t->tile == OSRS_QUEST_ANY_TILE || cox_room_at((int)osrs_world_tile_x(t->tile), (int)osrs_world_tile_y(t->tile), osrs_world_tile_plane(t->tile)) >= 0)
                    return WORLD_SCRIPT_COX;
                break;
        }
    } else if (t->kind == WORLD_TARGET_NPC && world_cox_owns_npc(w, t->handle)) {
        const WorldCoxNpc* cn = cox_npc_of_c(w, t->handle);
        if (cn->room == COX_ROOM_CRABS && cn->role >= 2 && cn->role <= 4 && t->op == 3) return WORLD_SCRIPT_COX;
        if (cn->room == COX_ROOM_OLM && cn->npc_id == COX_NPC_OLM_FIRE && (t->op == 1 || t->op == WORLD_OP_USE)) return WORLD_SCRIPT_COX;
    } else if (t->kind == WORLD_TARGET_HELD) {
        if (t->op == 1 && (t->type == COX_OBJ_GRIMY_NOXIFER || t->type == COX_OBJ_GRIMY_GOLPAR || t->type == COX_OBJ_GRIMY_BUCHU))
            return WORLD_SCRIPT_COX;
        if (t->op == WORLD_OP_USE &&
            ((t->use_obj == COX_OBJ_GOURD_WATER && (t->type == COX_OBJ_NOXIFER || t->type == COX_OBJ_GOLPAR || t->type == COX_OBJ_BUCHU)) ||
             (t->type == COX_OBJ_GOURD_WATER && (t->use_obj == COX_OBJ_NOXIFER || t->use_obj == COX_OBJ_GOLPAR || t->use_obj == COX_OBJ_BUCHU))))
            return WORLD_SCRIPT_COX;
    }
    return WORLD_SCRIPT_NONE;
}

static inline void world_cox_script(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (t->kind == WORLD_TARGET_LOC && w->s->loc_def_cache_id[t->type] == COX_LOC_ENTRANCE) {
        cox_enter_lobby(w, agent);
        return;
    }
    if (t->kind == WORLD_TARGET_HELD && t->op == 1 && cox_is_potion(t->type)) {
        cox_drink_potion(w, agent, (uint8_t)t->handle, t->type);
        return;
    }
    WorldCox* c = w->cox;
    if (!c) return;
    int m = cox_member_idx(c, agent);
    if (m < 0) return;
    CoxMember* pm = &c->party[m];

    if (t->kind == WORLD_TARGET_HELD) {
        if (t->op == 1 && (t->type == COX_OBJ_GRIMY_NOXIFER || t->type == COX_OBJ_GRIMY_GOLPAR || t->type == COX_OBJ_GRIMY_BUCHU)) {
            int req = t->type == COX_OBJ_GRIMY_GOLPAR ? 47 : t->type == COX_OBJ_GRIMY_BUCHU ? 52 : 60;
            uint32_t xp = t->type == COX_OBJ_GRIMY_GOLPAR ? 10 : t->type == COX_OBJ_GRIMY_BUCHU ? 20 : 30;
            if (a->p.current[OSRS_SKILL_HERBLORE] < req) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
            a->inv.obj[t->handle] = (uint16_t)(t->type + 1);
            a->inv.rev = osrs_rev_next(a->inv.rev);
            w_stat_advance(w, agent, OSRS_SKILL_HERBLORE, xp);
            return;
        }
        if (t->op == WORLD_OP_USE) {
            uint16_t herb = t->use_obj == COX_OBJ_GOURD_WATER ? t->type : t->use_obj;
            cox_mix_potion(w, agent, herb);
        }
        return;
    }

    if (t->kind == WORLD_TARGET_NPC && world_cox_owns_npc(w, t->handle)) {
        WorldCoxNpc* cn = cox_npc_of(w, t->handle);
        if (cn->room == COX_ROOM_CRABS && cn->role >= 2 && cn->role <= 4) {
            static const uint16_t blunt[5] = {COX_OBJ_HAMMER, 13576, 21003, 4153, 24225};
            if (!cox_has_any_tool(a, blunt, 5)) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
            int idx = cn->role - 2;
            c->crabs.crab_rooted_until[idx] = w->tick + 50 + cox_rand(w, 11);
            cox_crab_set_colour(w, idx, COX_CLR_RED, 50);
            return;
        }
        if (cn->room == COX_ROOM_OLM && cn->npc_id == COX_NPC_OLM_FIRE) {
            if (!w_inv_count(w, agent, COX_OBJ_GOURD_WATER)) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
            w_inv_del(w, agent, COX_OBJ_GOURD_WATER, 1);
            w_give(w, agent, COX_OBJ_GOURD_EMPTY, 1);
            cox_despawn_npc(w, cn);
        }
        return;
    }

    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    int lx = (int)osrs_world_tile_x(t->tile), ly = (int)osrs_world_tile_y(t->tile);
    uint32_t lp = osrs_world_tile_plane(t->tile);
    int room = cox_room_at(lx, ly, lp);

    /* The passage can also consume the keystone and dispel the barrier. */
    if (room == COX_ROOM_TIGHTROPE && (cid == COX_LOC_BARRIER || cid == COX_LOC_PASSAGE) && !c->rope.dispelled) {
        if (!w_inv_count(w, agent, COX_OBJ_KEYSTONE)) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
        w_inv_del(w, agent, COX_OBJ_KEYSTONE, 1);
        c->rope.dispelled = 1;
        world_boss_loc_track_revert_one(w, &c->locs, &c->rope.barrier_src);
        for (int g = 0; g < 4; g++) {
            WorldCoxNpc* guard = cox_find_npc(w, room, g + 1);
            if (guard) cox_despawn_npc(w, guard);
        }
        cox_add_points(c, agent, 2000);
        c->room_complete[room] = 1;
    }

    switch (cid) {
        case COX_LOC_EXIT_STEPS:
            cox_leave_raid(w, agent);
            return;
        case COX_LOC_ENERGY_WELL:
            a->p.run_energy = OSRS_RUN_ENERGY_FULL;
            return;
        case COX_LOC_KEYSTONE:
            if (!w_inv_count(w, agent, COX_OBJ_KEYSTONE)) w_give(w, agent, COX_OBJ_KEYSTONE, 1);
            return;
        case COX_LOC_HAMMER:
            if (!w_inv_count(w, agent, COX_OBJ_HAMMER)) w_give(w, agent, COX_OBJ_HAMMER, 1);
            return;
        case COX_LOC_BRONZE_AXE:
            if (!w_inv_count(w, agent, COX_OBJ_BRONZE_AXE)) w_give(w, agent, COX_OBJ_BRONZE_AXE, 1);
            return;
        case COX_LOC_OLD_TOOLS: {
            static const uint16_t tools[3] = {COX_OBJ_RAKE, COX_OBJ_SPADE, COX_OBJ_DIBBER};
            int lo = t->op >= 2 && t->op <= 4 ? t->op - 2 : 0, hi = t->op >= 2 && t->op <= 4 ? t->op - 2 : 2;
            for (int k = lo; k <= hi; k++)
                if (!w_inv_count(w, agent, tools[k])) w_give(w, agent, tools[k], 1);
            return;
        }
        case COX_LOC_GOURD_TREE: {
            int n = t->op == 2 ? osrs_obj_inv_free_slots(&a->inv) : 1;
            for (int i = 0; i < n; i++) w_give(w, agent, COX_OBJ_GOURD_EMPTY, 1);
            return;
        }
        case COX_LOC_GEYSER: {
            for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
                if (a->inv.obj[i] == COX_OBJ_GOURD_EMPTY) a->inv.obj[i] = COX_OBJ_GOURD_WATER, a->inv.rev = osrs_rev_next(a->inv.rev);
            return;
        }
        case COX_LOC_WEEDS:
            if (!w_inv_count(w, agent, COX_OBJ_RAKE)) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
            pm->act_kind = COX_ACT_RAKE, pm->act_next_tick = w->tick + 2;
            return;
        case COX_LOC_HERB_PATCH: {
            int pi = lx == COX_FARM_PATCH_XY[0][0] && ly == COX_FARM_PATCH_XY[0][1] ? 0
                   : lx == COX_FARM_PATCH_XY[1][0] && ly == COX_FARM_PATCH_XY[1][1] ? 1 : -1;
            if (pi < 0) return;
            if (t->op == WORLD_OP_USE) {
                uint8_t h = t->use_obj == COX_OBJ_SEED_NOXIFER ? 1 : t->use_obj == COX_OBJ_SEED_GOLPAR ? 2 : t->use_obj == COX_OBJ_SEED_BUCHU ? 3 : 0;
                if (!h || c->farm.herb[pi]) return;
                static const int req[4] = {0, 55, 27, 39};
                static const uint32_t pxp[4] = {0, 120, 40, 60};
                if (!w_inv_count(w, agent, COX_OBJ_DIBBER)) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
                if (a->p.current[OSRS_SKILL_FARMING] < req[h]) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
                w_inv_del(w, agent, t->use_obj, 1);
                c->farm.herb[pi] = h, c->farm.stage[pi] = 0, c->farm.planted_tick[pi] = w->tick;
                c->farm.picks_left[pi] = (uint8_t)(3 + a->p.current[OSRS_SKILL_FARMING] / 33);
                w_stat_advance(w, agent, OSRS_SKILL_FARMING, pxp[h]);
            } else if (c->farm.herb[pi] && c->farm.stage[pi] >= 4) {
                pm->act_kind = COX_ACT_PICK, pm->act_param = (uint8_t)pi, pm->act_next_tick = w->tick + 1;
            }
            return;
        }
        case COX_LOC_STORAGE_TINY:
        case COX_LOC_STORAGE_SMALL:
        case COX_LOC_STORAGE_MEDIUM:
        case COX_LOC_STORAGE_LARGE:
        case COX_LOC_STORAGE_UNIT: {
            if (t->op == 2 && c->storage_tier < 4) {
                static const int req[5] = {0, 30, 60, 90, 99};
                static const uint16_t hms[3] = {COX_OBJ_HAMMER, 13576, 21003};
                int next = c->storage_tier + 1;
                if (a->p.current[OSRS_SKILL_CONSTRUCTION] < req[next]) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
                if (!cox_has_any_tool(a, hms, 3) || w_inv_count(w, agent, COX_OBJ_PLANK) < 2) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
                w_inv_del(w, agent, COX_OBJ_PLANK, 2);
                c->storage_tier = (uint8_t)next;
                w_stat_advance(w, agent, OSRS_SKILL_CONSTRUCTION, 1500);
                cox_add_points(c, agent, 100);
                return;
            }
            int shared = c->storage_tier > 0 ? 1 : 0;
            if (t->op == WORLD_OP_USE && t->use_obj != OSRS_OBJ_NONE) {
                uint32_t qty = (t->use_slot < OSRS_INVENTORY_SIZE && a->inv.obj[t->use_slot] == t->use_obj)
                                   ? a->inv.count[t->use_slot] : 1u;
                if (qty) world_cox_storage_deposit(w, agent, shared, t->use_obj, qty);
                return;
            }
            if (t->op == 1) {
                int withdrew = 0;
                for (int pass = 0; pass < 2 && !withdrew; pass++) {
                    int use_shared = pass == 0 ? shared : !shared;
                    const uint16_t* so = use_shared ? c->shared_obj : pm->priv_obj;
                    const uint32_t* sq = use_shared ? c->shared_qty : pm->priv_qty;
                    for (int i = 0; i < COX_STORAGE_SLOTS; i++) {
                        if (!so[i] || !sq[i]) continue;
                        uint16_t obj = so[i];
                        uint32_t qty = sq[i];
                        uint32_t take = qty;
                        if (!osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
                            uint32_t free_s = (uint32_t)osrs_obj_inv_free_slots(&a->inv);
                            if (!free_s) break;
                            if (take > free_s) take = free_s;
                        }
                        if (world_cox_storage_withdraw(w, agent, use_shared, obj, take)) withdrew = 1;
                    }
                }
                if (!withdrew) {
                    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
                        uint16_t obj = a->inv.obj[i];
                        uint32_t qty = a->inv.count[i];
                        if (obj == OSRS_OBJ_NONE || !qty || obj == COX_OBJ_KEYSTONE || !cox_raid_item(obj)) continue;
                        world_cox_storage_deposit(w, agent, shared, obj, qty);
                    }
                }
            }
            return;
        }
        case COX_LOC_TIGHTROPE: {
            if (pm->act_kind == COX_ACT_ROPE) return;
            int from_west = lx == COX_ROPE_X0;
            pm->act_kind = COX_ACT_ROPE;
            pm->act_x = (uint16_t)(from_west ? COX_ROPE_X0 : COX_ROPE_X1);
            pm->act_dx = (int8_t)(from_west ? 1 : -1);
            pm->act_param = 0;
            pm->act_next_tick = w->tick + 2;
            return;
        }
        case COX_LOC_SAPLING: {
            if (room != COX_ROOM_MUTTADILES || c->mutt.tree_down) return;
            static const uint16_t axes[] = {1351, 1349, 1353, 1361, 1355, 1357, 1359, 6739, 13241, 23673};
            if (!cox_has_any_tool(a, axes, 10)) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
            pm->act_kind = COX_ACT_MEAT_TREE, pm->act_next_tick = w->tick + 1;
            return;
        }
        case COX_LOC_BARRIER: {
            if (room == COX_ROOM_OLM) {
                if (a->p.y > COX_OLM_BARRIER_Y) {
                    if (!c->olm_dead) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
                    world_agent_place(w, agent, (uint32_t)a->p.x, COX_OLM_BARRIER_Y - 1, 0);
                    return;
                }
                int nx = cox_clamp(a->p.x, 3231, 3234);
                world_agent_place(w, agent, (uint32_t)nx, COX_OLM_BARRIER_Y + 1, 0);
                cox_enter_room(w, COX_ROOM_OLM);
                if (c->olm.stage == COX_OLM_WAIT && !c->olm_dead) {
                    c->olm.phase = 1;
                    c->olm.west = (uint8_t)cox_rand(w, 2);
                    cox_olm_rise(w);
                }
            }
            return;
        }
        case COX_LOC_PASSAGE: {
            if (room == COX_ROOM_START) cox_start_raid(w);
            if (room == COX_ROOM_END) {
                world_agent_place(w, agent, COX_FARM_EXIT_X, COX_FARM_EXIT_Y - 1, 0);
                return;
            }
            if (room < 0 || room >= COX_ROOM_END || !c->room_complete[room]) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
            int next_r = room + 1;
            const CoxRoomGeom* next = &COX_ROOMS[next_r];
            world_agent_place(w, agent, (uint32_t)next->entry_x, (uint32_t)next->entry_y, next->plane);
            cox_enter_room(w, next_r);
            return;
        }
        case COX_LOC_HOLE_OLM:
            if (!c->started || room != COX_ROOM_END) return;
            c->reached_olm = 1;
            world_agent_place(w, agent, (uint32_t)COX_ROOMS[COX_ROOM_OLM].entry_x, (uint32_t)COX_ROOMS[COX_ROOM_OLM].entry_y, 0);
            cox_enter_room(w, COX_ROOM_OLM);
            return;
        case COX_LOC_ROPE_OLM:
            if (room != COX_ROOM_OLM) return;
            world_agent_place(w, agent, 3308, 5173, 0);
            return;
        case COX_LOC_REWARD_CHEST:
            if (room == COX_ROOM_OLM && c->olm_dead && lx == COX_OLM_CHEST_X && ly == COX_OLM_CHEST_Y) {
                if (pm->looted) return;
                pm->looted = 1;
                for (int k = 0; k < pm->loot_n; k++) w_give(w, agent, pm->loot_obj[k], pm->loot_qty[k]);
            }
            return;
    }
}
