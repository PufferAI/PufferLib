#pragma once

/* Theatre of Blood instanced raid layer (OSRS Wiki + RuneC v5 reference).
   Lazily allocated on World.tob when an agent enters Ver Sinhaza Theatre entrance (loc 32653)
   after Priest in Peril; zero memory and near-zero branch cost for non-raid worlds.
   Supports 1..5 party members with authentic 75%/87.5%/100% HP scaling, all 6 bosses,
   supply chests, and Monumental Treasure Room purple/pet/standard reward rolls. */

#define TOB_MAX_PARTY 5
#define TOB_MAX_NPCS 48
#define TOB_MAX_HAZARDS 96
#define TOB_LOOT_SLOTS 8
#define TOB_NO_SLOT 0xFFu
#define TOB_SQUARE 64
#define TOB_RNG_BASE 0x70B0u
#define TOB_WIPE_RETRIEVAL_FEE_GP 100000u

#define TOB_LOBBY_X 3665
#define TOB_LOBBY_Y 3219
#define TOB_LOBBY_EXIT_X 3676
#define TOB_LOBBY_EXIT_Y 3219

typedef enum {
    TOB_MAIDEN = 0,
    TOB_BLOAT,
    TOB_NYLOCAS,
    TOB_SOTETSEG,
    TOB_XARPUS,
    TOB_VERZIK,
    TOB_VAULT,
    TOB_ROOM_COUNT,
} TobRoomId;

/* Verified cache loc IDs present in world-ld4.bin. */
enum {
    TOB_LOC_ENTRANCE = 32653,
    TOB_LOC_NOTICE_BOARD = 32655,
    TOB_LOC_GRAVESTONE = 32656,
    TOB_LOC_SKELETON_WEAPON = 32741,
    TOB_LOC_SKELETON_EMPTY = 32742,
    TOB_LOC_XARPUS_EXIT = 32751,
    TOB_LOC_BARRIER = 32755,
    TOB_LOC_VAULT_STAIRS = 32995,
    TOB_LOC_VAULT_CRYSTAL = 32996,
    TOB_LOC_REWARD_CHEST = 33016,
    TOB_LOC_SHADOW_EXIT = 33037,
    TOB_LOC_WALKWAY_EXIT = 33113,
};

/* Authentic Theatre of Blood NPC IDs (osrs-dumps npc.sym). */
enum {
    TOB_NPC_XARPUS_STATIC = 8338,
    TOB_NPC_XARPUS_FEEDING = 8339,
    TOB_NPC_XARPUS_COMBAT = 8340,
    TOB_NPC_XARPUS_DEATH = 8341,
    TOB_NPC_NYLO_MELEE = 8342,
    TOB_NPC_NYLO_RANGED = 8343,
    TOB_NPC_NYLO_MAGIC = 8344,
    TOB_NPC_NYLO_BIG_MELEE = 8345,
    TOB_NPC_NYLO_BIG_RANGED = 8346,
    TOB_NPC_NYLO_BIG_MAGIC = 8347,
    TOB_NPC_VASILIAS_SPAWN = 8354,
    TOB_NPC_VASILIAS_MELEE = 8355,
    TOB_NPC_VASILIAS_MAGIC = 8356,
    TOB_NPC_VASILIAS_RANGED = 8357,
    TOB_NPC_NYLO_PILLAR = 8358,
    TOB_NPC_BLOAT = 8359,
    TOB_NPC_MAIDEN_100 = 8360,
    TOB_NPC_MAIDEN_70 = 8361,
    TOB_NPC_MAIDEN_50 = 8362,
    TOB_NPC_MAIDEN_30 = 8363,
    TOB_NPC_MAIDEN_MATOMENOS = 8366,
    TOB_NPC_MAIDEN_BLOOD_SPAWN = 8367,
    TOB_NPC_VERZIK_INIT = 8369,
    TOB_NPC_VERZIK_P1 = 8370,
    TOB_NPC_VERZIK_P2 = 8372,
    TOB_NPC_VERZIK_P3 = 8374,
    TOB_NPC_VERZIK_WEB = 8376,
    TOB_NPC_VERZIK_PILLAR = 8379,
    TOB_NPC_VERZIK_NYLO_MELEE = 8381,
    TOB_NPC_VERZIK_NYLO_RANGED = 8382,
    TOB_NPC_VERZIK_NYLO_MAGIC = 8383,
    TOB_NPC_VERZIK_ATHANATOS = 8384,
    TOB_NPC_VERZIK_MATOMENOS = 8385,
    TOB_NPC_VERZIK_TORNADO = 8386,
    TOB_NPC_SOTETSEG_IDLE = 8387,
    TOB_NPC_SOTETSEG_COMBAT = 8388,
};

/* Verified OSRS item IDs for ToB Dawnbringer, supplies, purples, pet, and standard drops. */
enum {
    TOB_OBJ_DAWNBRINGER = 22516,
    /* Supplies */
    TOB_OBJ_BREW_4 = 6685,
    TOB_OBJ_RESTORE_4 = 3024,
    TOB_OBJ_STAMINA_4 = 12625,
    TOB_OBJ_SEA_TURTLE = 397,
    TOB_OBJ_MANTA_RAY = 391,
    TOB_OBJ_TUNA_POTATO = 7060,
    /* Purples & Pet */
    TOB_OBJ_AVERNIC_HILT = 22477,
    TOB_OBJ_JUSTICIAR_FACE = 22326,
    TOB_OBJ_JUSTICIAR_CHEST = 22327,
    TOB_OBJ_JUSTICIAR_LEGS = 22328,
    TOB_OBJ_GHRAZI_RAPIER = 22324,
    TOB_OBJ_SANGUINESTI = 22481,
    TOB_OBJ_SCYTHE_UNCHARGED = 22486,
    TOB_OBJ_LIL_ZIK = 22473,
    /* Standard loot */
    TOB_OBJ_VIAL_OF_BLOOD = 22446,
    TOB_OBJ_BLOOD_RUNE = 565,
    TOB_OBJ_DEATH_RUNE = 560,
    TOB_OBJ_COAL = 453,
    TOB_OBJ_GOLD_ORE = 444,
    TOB_OBJ_ADAMANTITE_ORE = 449,
    TOB_OBJ_RUNITE_ORE = 451,
    TOB_OBJ_BATTLESTAFF = 1391,
    TOB_OBJ_RUNE_PLATEBODY = 1127,
    TOB_OBJ_RANARR_SEED = 5295,
    TOB_OBJ_SNAPDRAGON_SEED = 5300,
    TOB_OBJ_TORSTOL_SEED = 5304,
};

enum {
    TOB_ROOM_ENTERED = 1u << 0,
    TOB_ROOM_STARTED = 1u << 1,
    TOB_ROOM_COMPLETE = 1u << 2,
};

enum {
    TOB_HAZ_NONE = 0,
    TOB_HAZ_BLOOD_SPLAT = 1,
    TOB_HAZ_BLOAT_FLY = 2,
    TOB_HAZ_VERZIK_BOMB = 3,
};

/* Base OSRS Normal Mode 5-player monster stats (osrs-dps-calc monsters.json). */
typedef struct {
    int16_t hp, att, str, def, mag, rng;
    int16_t att_melee, att_ranged, att_magic;
    int16_t def_stab, def_slash, def_crush, def_ranged, def_magic;
    uint8_t size;
} TobStats;

static const TobStats TOB_STAT_MAIDEN      = {3500, 350, 350, 200, 350, 350,   0,   0, 300,   0,   0,   0,   0,   0, 6};
static const TobStats TOB_STAT_MATOMENOS_M = { 100, 100, 100, 100, 100, 100,   0,   0,   0,   0,   0,   0,   0,   0, 2};
static const TobStats TOB_STAT_BLOOD_SPAWN = { 120,   1,   1,   0,   0,   1,   0,   0,   0,   0,   0,   0,   0,   0, 1};
static const TobStats TOB_STAT_BLOAT       = {2000, 250, 340, 100, 150, 180, 150, 180,   0,  40,  20,  40, 800, 600, 5};
static const TobStats TOB_STAT_NYLO_SMALL  = {  11, 200, 160,   1,   1, 200,   0,   0, 500,   0,   0,   0,   0,   0, 1};
static const TobStats TOB_STAT_NYLO_BIG    = {  22, 250, 230,  20,  20, 250,   0,   0, 500,   0,   0,   0,   0,   0, 2};
static const TobStats TOB_STAT_NYLO_PILLAR = { 100,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0, 2};
static const TobStats TOB_STAT_VASILIAS    = {2500, 400, 350,  50,  50, 350,   0,   0, 600,   0,   0,   0,   0,   0, 4};
static const TobStats TOB_STAT_SOTETSEG    = {4000, 250, 250, 200, 250, 250,   0, -10, -10,  70,  70,  70, 150,  30, 5};
static const TobStats TOB_STAT_XARPUS      = {5000,   1,   1, 250, 220, 100,   0,   0,   0,   0,   0,   0, 160,   0, 5};
static const TobStats TOB_STAT_VERZIK_P1   = {2000, 400, 400,  20, 400, 400,   0,  80,  80,  20,  20,  20,  20,  20, 5};
static const TobStats TOB_STAT_VERZIK_P2   = {3500, 400, 400, 200, 400, 400,   0,  80,  80, 100,  60, 100, 250,  70, 3};
static const TobStats TOB_STAT_VERZIK_P3   = {3500, 400, 400, 150, 300, 300,  80,  80,  80,  70,  30,  70, 230, 100, 7};
static const TobStats TOB_STAT_VERZIK_PIL  = {1200,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0, 3};
static const TobStats TOB_STAT_VERZIK_WEB  = {  10,   1,   1,   1,   1,   1,   0,   0,   0,-100,-100,-100,-100,-100, 1};
static const TobStats TOB_STAT_ATHANATOS   = { 180,   1,   1,  50,  50,   1,   0,   0,   0,   0,   0,   0,   0,   0, 3};
static const TobStats TOB_STAT_MATOMENOS_V = { 200,   1,   1,  50,  50,   1,   0,   0,   0,   0,   0,   0,   0,   0, 2};

typedef struct {
    uint8_t mx, my, plane;
    int16_t land_x, land_y;
    int16_t fight_x, fight_y;
    int16_t cage_x, cage_y;
} TobRoomGeom;

static const TobRoomGeom TOB_ROOMS[TOB_ROOM_COUNT] = {
    [TOB_MAIDEN]   = {49, 69, 0, 3187, 4446, 3184, 4446, 3187, 4446},
    [TOB_BLOAT]    = {51, 69, 0, 3318, 4448, 3303, 4447, 3318, 4448},
    [TOB_NYLOCAS]  = {51, 66, 0, 3295, 4257, 3295, 4253, 3295, 4257},
    [TOB_SOTETSEG] = {51, 67, 0, 3279, 4304, 3279, 4309, 3279, 4304},
    [TOB_XARPUS]   = {49, 68, 1, 3170, 4376, 3170, 4381, 3170, 4376},
    [TOB_VERZIK]   = {49, 67, 0, 3168, 4305, 3168, 4305, 3155, 4304},
    [TOB_VAULT]    = {50, 67, 0, 3237, 4307, 3237, 4307, 3237, 4307},
};

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id, max_hp;
    uint8_t room, role, aux, attackable, untargetable, active;
    uint32_t freeze_until, spawn_tick, next_tick;
    OsrsNpcCombat combat;
} WorldTobNpc;

typedef struct {
    uint8_t kind, radius, room;
    int16_t x, y;
    uint8_t plane;
    uint32_t land_tick, expire_tick;
    uint16_t min_dmg, max_dmg;
} TobHazard;

typedef struct {
    uint16_t agent;
    uint8_t dead, deaths, looted, loot_n, received_unique, received_pet;
    int32_t points;
    int32_t supply_pts;
    int32_t room_dmg;
    uint32_t stun_until, prayer_disable_until, root_until;
    uint16_t loot_obj[TOB_LOOT_SLOTS];
    uint32_t loot_qty[TOB_LOOT_SLOTS];
} TobMember;

/* ---- Room States ---- */

typedef struct {
    uint8_t boss_slot, phase, max_hit_bonus, blood_spawns;
    uint32_t next_attack;
    uint32_t splat_heals, crab_heals;
} TobMaidenState;

typedef struct {
    uint8_t boss_slot, dir, sleeping, speed_up;
    int8_t corner;
    uint32_t awake_ticks, sleep_until, next_flies, next_step;
    uint32_t stomp_hits, los_hits;
} TobBloatState;

typedef struct {
    uint8_t boss_slot, boss_spawned, boss_style, waves_spawned, waves_total;
    uint8_t pillar_slots[4];
    uint32_t next_wave, next_style_switch, next_boss_attack;
    uint32_t reflect_hits, explosions;
} TobNyloState;

typedef struct {
    uint8_t boss_slot, phase, attack_count, orb_magic, maze_active, maze_chosen;
    int8_t storm_row, maze_cols[15];
    uint8_t maze_lit[15];
    uint32_t next_attack, death_ball_land, next_storm;
    uint8_t death_ball_target;
    uint32_t death_balls_shared, mazes_cleared;
} TobSotetsegState;

typedef struct {
    uint8_t boss_slot, phase, exhumed_spawned, stare_quad;
    uint32_t next_exhumed, next_attack, next_stare;
    struct { uint8_t active; int16_t x, y; uint32_t expire, next_heal; } exhumed[4];
    uint8_t acid[15][15];
    uint32_t exhumed_blocked, screech_counters, acid_tiles;
} TobXarpusState;

typedef struct {
    uint8_t boss_slot, phase, specials_idx, basic_count, enraged, reds_spawned;
    uint8_t pillar_slots[4];
    uint8_t tank_member;
    uint32_t next_attack, blast_tick;
    uint32_t zap_land_tick;
    uint8_t zap_target;
    uint32_t green_land_tick;
    uint8_t green_target;
    uint8_t webs_left;
    uint32_t next_web_tick;
    uint8_t yellow_active, yellow_n;
    int16_t yellow_x[TOB_MAX_PARTY], yellow_y[TOB_MAX_PARTY];
    uint32_t yellow_detonate_tick;
    uint8_t tornado_slots[TOB_MAX_PARTY];
    uint32_t next_p2_adds, next_red_heal;
    uint32_t exit_door_src;
    uint32_t pillar_blocks, bounce_hits, web_roots, yellow_saves, tornado_heals, dawnbringer_specs;
} TobVerzikState;

typedef struct WorldTob {
    uint8_t in_raid, started, current_room, party_n, loot_rolled, purple_winner, rooms_cleared, dawnbringer_taken;
    uint8_t room_flags[TOB_ROOM_COUNT];
    uint32_t room_started_tick[TOB_ROOM_COUNT];
    uint32_t timer_start, rng_seq;
    WorldBossLocTrack locs;
    uint32_t supply_chest1_src, supply_chest2_src;
    TobMember party[TOB_MAX_PARTY];
    WorldTobNpc npcs[TOB_MAX_NPCS];
    TobHazard hazards[TOB_MAX_HAZARDS];
    WorldBossTileBlocks blocks;
    TobMaidenState maiden;
    TobBloatState bloat;
    TobNyloState nylo;
    TobSotetsegState sote;
    TobXarpusState xarpus;
    TobVerzikState verzik;
    uint32_t owned_cap;
    uint8_t owned_map[];
} WorldTob;

static inline WorldTob* tob_alloc(World* w) {
    uint32_t oc = w->owned_cap ? w->owned_cap : WORLD_OWNED_NPCS;
    WorldTob* t = (WorldTob*)calloc(1, sizeof(WorldTob) + oc);
    if (!t) world_abort("tob_alloc: out of memory");
    t->owned_cap = oc;
    memset(t->owned_map, TOB_NO_SLOT, oc);
    return t;
}

/* ---- Supply Shop Table ---- */

typedef struct {
    uint16_t obj;
    uint8_t cost;
} TobSupplyDef;

static const TobSupplyDef TOB_SUPPLIES[6] = {
    {TOB_OBJ_BREW_4, 3},
    {TOB_OBJ_RESTORE_4, 3},
    {TOB_OBJ_STAMINA_4, 1},
    {TOB_OBJ_SEA_TURTLE, 1},
    {TOB_OBJ_MANTA_RAY, 2},
    {TOB_OBJ_TUNA_POTATO, 2},
};

/* ---- Utility & Scaling Helpers ---- */

static inline int tob_clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int tob_sign(int v) { return v > 0 ? 1 : v < 0 ? -1 : 0; }

/* Authentic OSRS ToB party HP scaling: 1..3 players = 75%, 4 players = 87.5%, 5 players = 100%. */
static inline int tob_scale_hp(const WorldTob* t, int base_5p) {
    int hp = t->party_n <= 3 ? (base_5p * 3) / 4 : t->party_n == 4 ? (base_5p * 7) / 8 : base_5p;
    return hp > 0 ? hp : 1;
}

static inline int tob_room_at(int x, int y, uint32_t plane) {
    int mx = x >> 6, my = y >> 6;
    if (mx == 52 && my == 67 && plane == 3) return TOB_SOTETSEG;
    for (int r = 0; r < TOB_ROOM_COUNT; r++)
        if (TOB_ROOMS[r].mx == mx && TOB_ROOMS[r].my == my && TOB_ROOMS[r].plane == plane) return r;
    return -1;
}

static inline int tob_rand(World* w, int bound) {
    if (bound <= 1) return 0;
    uint64_t r = world_rng(w->seed, w->tick, ++w->tob->rng_seq, TOB_RNG_BASE);
    return (int)world_rng_below(r, (uint64_t)bound);
}

static inline int tob_member_idx(const WorldTob* t, uint32_t agent) {
    for (int i = 0; i < t->party_n; i++)
        if (t->party[i].agent == agent) return i;
    return -1;
}

static inline int world_tob_has_agent(const World* w, uint32_t agent) {
    return w->tob && tob_member_idx(w->tob, agent) >= 0;
}

static inline int world_tob_owns_npc(const World* w, uint32_t i) {
    if (!w->tob || i < w->s->npc_spawn_count || i >= w->npc_count) return 0;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < w->tob->owned_cap && w->tob->owned_map[k] != TOB_NO_SLOT;
}

static inline WorldTobNpc* tob_npc_of(World* w, uint32_t i) {
    uint8_t slot = w->tob->owned_map[i - w->s->npc_spawn_count];
    return slot == TOB_NO_SLOT ? NULL : &w->tob->npcs[slot];
}

static inline const WorldTobNpc* tob_npc_of_c(const World* w, uint32_t i) {
    uint8_t slot = w->tob->owned_map[i - w->s->npc_spawn_count];
    return slot == TOB_NO_SLOT ? NULL : &w->tob->npcs[slot];
}

static inline int tob_tile_walkable(const World* w, int x, int y, uint32_t plane) {
    return !(world_flags(w, (uint32_t)x, (uint32_t)y, plane) & OSRS_WORLD_FLOOR_BLOCKED);
}

/* ---- NPC Spawn / Despawn & Combat Helpers ---- */

static inline uint8_t tob_spawn_npc(World* w, int room, uint8_t role, uint16_t npc_id, int x, int y,
                                    const TobStats* stats, int attackable, int scale_hp) {
    WorldTob* t = w->tob;
    int slot = -1;
    for (int s = 0; s < TOB_MAX_NPCS; s++) if (!t->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("tob_spawn_npc: tob npc slots full");

    WorldTobNpc* tn = &t->npcs[slot];
    memset(tn, 0, sizeof(*tn));
    tn->npc_id = npc_id;
    tn->room = (uint8_t)room;
    tn->role = role;
    tn->attackable = (uint8_t)attackable;
    tn->active = 1;
    tn->spawn_tick = w->tick;
    if (stats) {
        tn->max_hp = (uint16_t)(scale_hp ? tob_scale_hp(t, stats->hp) : stats->hp);
        tn->combat = (OsrsNpcCombat){
            .att_level = stats->att,
            .str_level = stats->str,
            .def_level = stats->def,
            .magic_level = stats->mag,
            .ranged_level = stats->rng,
            .att_bonus_melee = stats->att_melee,
            .att_bonus_magic = stats->att_magic,
            .att_bonus_ranged = stats->att_ranged,
            .def_stab = stats->def_stab,
            .def_slash = stats->def_slash,
            .def_crush = stats->def_crush,
            .def_magic = stats->def_magic,
            .def_light = stats->def_ranged,
            .def_standard = stats->def_ranged,
            .def_heavy = stats->def_ranged,
            .weak_element = 0xFF,
        };
    } else {
        tn->max_hp = 1;
    }

    uint8_t sz = stats ? stats->size : 1;
    uint32_t i = world_boss_spawn_npc(w, t->party[0].agent, WBOSS_TOB, npc_id, x, y, TOB_ROOMS[room].plane, sz, tn->max_hp, 0);
    tn->world_idx = i;
    t->owned_map[i - w->s->npc_spawn_count] = (uint8_t)slot;
    return (uint8_t)slot;
}

static inline void tob_despawn_slot(World* w, uint8_t slot) {
    WorldTob* t = w->tob;
    if (slot >= TOB_MAX_NPCS || !t->npcs[slot].active) return;
    WorldTobNpc* tn = &t->npcs[slot];
    uint32_t i = tn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, 0);
    t->owned_map[k] = TOB_NO_SLOT;
    tn->active = 0;
}

static inline void tob_despawn_room_npcs(World* w, int room) {
    WorldTob* t = w->tob;
    for (int s = 0; s < TOB_MAX_NPCS; s++)
        if (t->npcs[s].active && (room < 0 || t->npcs[s].room == room)) tob_despawn_slot(w, (uint8_t)s);
}

static inline WorldTobNpc* tob_find_npc(World* w, int room, uint8_t role) {
    WorldTob* t = w->tob;
    for (int s = 0; s < TOB_MAX_NPCS; s++)
        if (t->npcs[s].active && t->npcs[s].room == room && t->npcs[s].role == role) return &t->npcs[s];
    return NULL;
}

static inline void tob_npc_set_form(World* w, WorldTobNpc* tn, uint16_t npc_id) {
    if (!tn || !tn->active) return;
    tn->npc_id = npc_id;
    w->npc_type[tn->world_idx] = npc_id;
}

static inline int tob_member_alive_in(const World* w, int m, int room) {
    const WorldTob* t = w->tob;
    if (m < 0 || m >= t->party_n || t->party[m].dead) return 0;
    const WorldAgent* a = &w->agents[t->party[m].agent];
    return a->placed && a->c.life == WORLD_LIFE_ALIVE && tob_room_at(a->p.x, a->p.y, a->plane) == room;
}

static inline uint32_t tob_nearest_member(const World* w, int room, int x, int y, int size, int* out_dist) {
    const WorldTob* t = w->tob;
    uint32_t best = WORLD_NO_AGENT;
    int best_d = 1 << 20;
    for (int m = 0; m < t->party_n; m++) {
        if (!tob_member_alive_in(w, m, room)) continue;
        uint32_t ag = t->party[m].agent;
        const WorldAgent* a = &w->agents[ag];
        int d = encounter_rect_distance(x, y, size, a->p.x, a->p.y, 1);
        if (d < best_d) best_d = d, best = ag;
    }
    if (out_dist) *out_dist = best_d;
    return best;
}

static inline int tob_agent_praying(const World* w, uint32_t agent, int style) {
    const WorldTob* t = w->tob;
    int m = tob_member_idx(t, agent);
    if (m >= 0 && w->tick < t->party[m].prayer_disable_until) return 0;
    const WorldAgent* a = &w->agents[agent];
    return (style == ATTACK_STYLE_MELEE && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MELEE))) ||
           (style == ATTACK_STYLE_RANGED && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES))) ||
           (style == ATTACK_STYLE_MAGIC && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC)));
}

static inline void tob_apply_stun(World* w, int m, uint32_t ticks) {
    WorldTob* t = w->tob;
    uint32_t ag = t->party[m].agent;
    WorldAgent* a = &w->agents[ag];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) return;
    uint32_t until = w->tick + ticks;
    if (until > t->party[m].stun_until) t->party[m].stun_until = until;
    a->ix.kind = WORLD_TARGET_NONE;
    a->route_n = a->route_i = 0;
    if (a->delay_state != WORLD_DELAY_ACTIVE ||
        (a->cold->resume_script == WORLD_SCRIPT_NONE && a->delayed_until < until))
        w_delay(w, ag, ticks > 0 ? ticks - 1u : 0u, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
}

static inline void tob_npc_attack_agent(World* w, WorldTobNpc* tn, uint32_t agent, int style, int max_hit, uint32_t delay, int protected_pct) {
    WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE) return;
    int att_lv = style == ATTACK_STYLE_RANGED ? tn->combat.ranged_level : style == ATTACK_STYLE_MAGIC ? tn->combat.magic_level : tn->combat.att_level;
    int att_b = style == ATTACK_STYLE_RANGED ? tn->combat.att_bonus_ranged : style == ATTACK_STYLE_MAGIC ? tn->combat.att_bonus_magic : tn->combat.att_bonus_melee;
    int m = tob_member_idx(w->tob, agent);
    int pierce = (m >= 0 && w->tick < w->tob->party[m].prayer_disable_until) ? 100 : protected_pct;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | tn->world_idx, TOB_RNG_BASE + agent);
    int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lv, att_b, (AttackStyle)style, 0, max_hit, pierce, &st);
    uint32_t land = w->tick + (delay ? delay : 1u);
    uint8_t atk_cue = world_style_cue(style);
    world_npc_hit_in_cue(a, tn->world_idx, land, dmg, style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | tn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
}

static inline void tob_add_hazard(WorldTob* t, uint8_t kind, uint8_t room, int x, int y, uint8_t plane,
                                  uint8_t radius, uint32_t land, uint32_t expire, uint16_t min_d, uint16_t max_d) {
    for (int i = 0; i < TOB_MAX_HAZARDS; i++) {
        if (t->hazards[i].kind) continue;
        t->hazards[i] = (TobHazard){.kind = kind, .radius = radius, .room = room, .x = (int16_t)x, .y = (int16_t)y,
                                    .plane = plane, .land_tick = land, .expire_tick = expire, .min_dmg = min_d, .max_dmg = max_d};
        return;
    }
}

static inline void tob_clear_room_hazards(WorldTob* t, int room) {
    for (int i = 0; i < TOB_MAX_HAZARDS; i++)
        if (t->hazards[i].kind && (room < 0 || t->hazards[i].room == room)) t->hazards[i].kind = 0;
}

static inline void tob_strip_dawnbringer(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (a->inv.obj[s] == TOB_OBJ_DAWNBRINGER) a->inv.obj[s] = OSRS_OBJ_NONE, a->inv.count[s] = 0, a->inv.rev = osrs_rev_next(a->inv.rev);
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == TOB_OBJ_DAWNBRINGER) {
        a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
        a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 0;
        a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 0;
        a->worn.rev = osrs_rev_next(a->worn.rev);
        world_spec_bar_check(a);
    }
}

/* Forward declarations for lifecycle & rooms. */
static inline void tob_enter_room(World* w, int room);
static inline void tob_start_room(World* w, int room);
static inline void tob_complete_room(World* w, int room);
static inline void tob_land_party(World* w, int room);
static inline void tob_roll_vault_loot(World* w);
static inline void tob_teardown(World* w);
static inline void tob_full_wipe(World* w);

/* ============================================================================
   ROOM 1: THE MAIDEN OF SUGADINTI
   ============================================================================ */

static inline void tob_maiden_enter(World* w) {
    WorldTob* t = w->tob;
    memset(&t->maiden, 0, sizeof(t->maiden));
    t->maiden.boss_slot = tob_spawn_npc(w, TOB_MAIDEN, 1, TOB_NPC_MAIDEN_100, 3162, 4444, &TOB_STAT_MAIDEN, 1, 1);
}

static inline void tob_maiden_start(World* w) {
    w->tob->maiden.next_attack = w->tick + 4;
}

static inline void tob_maiden_spawn_crabs(World* w, int phase) {
    WorldTob* t = w->tob;
    int count = t->party_n * 2;
    if (count > 10) count = 10;
    static const int16_t SPAWNS[10][2] = {
        {3174, 4456}, {3174, 4437}, {3178, 4456}, {3178, 4437}, {3182, 4456},
        {3182, 4437}, {3170, 4456}, {3170, 4437}, {3180, 4452}, {3180, 4441},
    };
    for (int k = 0; k < count; k++) {
        uint8_t s = tob_spawn_npc(w, TOB_MAIDEN, 2, TOB_NPC_MAIDEN_MATOMENOS, SPAWNS[k][0], SPAWNS[k][1], &TOB_STAT_MATOMENOS_M, 1, 1);
        t->npcs[s].aux = (uint8_t)phase;
        t->npcs[s].next_tick = w->tick + 2;
    }
}

static inline uint32_t tob_maiden_tank(const World* w) {
    const WorldTob* t = w->tob;
    uint32_t best = WORLD_NO_AGENT;
    int best_d = 1 << 20, best_def = -1;
    for (int m = 0; m < t->party_n; m++) {
        if (!tob_member_alive_in(w, m, TOB_MAIDEN)) continue;
        uint32_t ag = t->party[m].agent;
        const WorldAgent* a = &w->agents[ag];
        int d = encounter_rect_distance(3162, 4444, 6, a->p.x, a->p.y, 1);
        WorldWorn worn = world_worn(a);
        int def_sum = worn.b[OSRS_OBJ_BONUS_DEFENCE_STAB] + worn.b[OSRS_OBJ_BONUS_DEFENCE_SLASH] + worn.b[OSRS_OBJ_BONUS_DEFENCE_CRUSH];
        if (d < best_d || (d == best_d && def_sum > best_def)) best_d = d, best_def = def_sum, best = ag;
    }
    return best;
}

static inline void tob_maiden_tick(World* w) {
    WorldTob* t = w->tob;
    TobMaidenState* s = &t->maiden;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    if (!boss->active) return;
    int hp = w->combat.npc[boss->world_idx].hp;

    /* 70% / 50% / 30% Nylocas Matomenos phase spawns */
    if (s->phase < 1 && hp * 10 <= boss->max_hp * 7) {
        s->phase = 1;
        tob_npc_set_form(w, boss, TOB_NPC_MAIDEN_70);
        tob_maiden_spawn_crabs(w, 1);
    } else if (s->phase < 2 && hp * 10 <= boss->max_hp * 5) {
        s->phase = 2;
        tob_npc_set_form(w, boss, TOB_NPC_MAIDEN_50);
        tob_maiden_spawn_crabs(w, 2);
    } else if (s->phase < 3 && hp * 10 <= boss->max_hp * 3) {
        s->phase = 3;
        tob_npc_set_form(w, boss, TOB_NPC_MAIDEN_30);
        tob_maiden_spawn_crabs(w, 3);
    }

    /* Maiden tornado attack + blood splats every 10 ticks */
    if (w->tick >= s->next_attack) {
        s->next_attack = w->tick + 10;
        uint32_t tank = tob_maiden_tank(w);
        if (tank != WORLD_NO_AGENT)
            tob_npc_attack_agent(w, boss, tank, ATTACK_STYLE_MAGIC, 36 + s->max_hit_bonus, 3, 0);
        for (int m = 0; m < t->party_n; m++) {
            if (!tob_member_alive_in(w, m, TOB_MAIDEN)) continue;
            WorldAgent* a = &w->agents[t->party[m].agent];
            tob_add_hazard(t, TOB_HAZ_BLOOD_SPLAT, TOB_MAIDEN, a->p.x, a->p.y, 0, 0, w->tick + 2, w->tick + 12, 10, 20);
            if (s->blood_spawns < 4 && tob_rand(w, 3) == 0) {
                uint8_t bs = tob_spawn_npc(w, TOB_MAIDEN, 3, TOB_NPC_MAIDEN_BLOOD_SPAWN, a->p.x, a->p.y, &TOB_STAT_BLOOD_SPAWN, 1, 0);
                t->npcs[bs].next_tick = w->tick + 2;
                s->blood_spawns++;
            }
        }
    }

    /* Tick Nylocas Matomenos crabs walking toward Maiden and Blood Spawns leaving trails */
    for (int i = 0; i < TOB_MAX_NPCS; i++) {
        WorldTobNpc* tn = &t->npcs[i];
        if (!tn->active || tn->room != TOB_MAIDEN) continue;
        if (tn->role == 2 && w->tick >= tn->next_tick) {
            tn->next_tick = w->tick + 2;
            if (w->tick < tn->freeze_until) continue;
            WorldNpc* n = &w->npcs[tn->world_idx];
            if (encounter_rect_distance(n->x, n->y, n->size, 3162, 4444, 6) <= 1) {
                int chp = w->combat.npc[tn->world_idx].hp;
                world_boss_heal_npc(w, boss->world_idx, chp * 2, boss->max_hp);
                s->max_hit_bonus += 2;
                s->crab_heals++;
                tob_despawn_slot(w, (uint8_t)i);
            } else {
                world_boss_step_toward(w, tn->world_idx, 3165, 4446, 0, 0);
            }
        } else if (tn->role == 3 && w->tick >= tn->next_tick) {
            tn->next_tick = w->tick + 2;
            WorldNpc* n = &w->npcs[tn->world_idx];
            tob_add_hazard(t, TOB_HAZ_BLOOD_SPLAT, TOB_MAIDEN, n->x, n->y, 0, 0, w->tick, w->tick + 10, 10, 20);
            int nx = tob_clamp((int)n->x + tob_rand(w, 3) - 1, 3169, 3183);
            int ny = tob_clamp((int)n->y + tob_rand(w, 3) - 1, 4436, 4457);
            if (tob_tile_walkable(w, nx, ny, 0)) world_boss_move_npc(w, tn->world_idx, nx, ny, 0);
        }
    }
}

/* ============================================================================
   ROOM 2: PESTILENT BLOAT
   ============================================================================ */

/* 4 corners of Bloat's 5x5 perimeter walk around central pillar (3293..3298, 4445..4450). */
static const int16_t TOB_BLOAT_CORNERS[4][2] = {
    {3288, 4440}, /* SW */
    {3288, 4451}, /* NW */
    {3299, 4451}, /* NE */
    {3299, 4440}, /* SE */
};

/* Returns 1 if central pillar (3293..3298, 4445..4450) does NOT block LOS between Bloat and (px,py). */
static inline int tob_bloat_has_los(int bx, int by, int px, int py) {
    int bx0 = bx, bx1 = bx + 4, by0 = by, by1 = by + 4;
    int same_west = px <= 3292 && bx0 <= 3292;
    int same_east = px >= 3299 && bx1 >= 3299;
    int same_south = py <= 4444 && by0 <= 4444;
    int same_north = py >= 4451 && by1 >= 4451;
    return same_west || same_east || same_south || same_north;
}

static inline void tob_bloat_enter(World* w) {
    WorldTob* t = w->tob;
    memset(&t->bloat, 0, sizeof(t->bloat));
    t->bloat.boss_slot = tob_spawn_npc(w, TOB_BLOAT, 1, TOB_NPC_BLOAT, 3288, 4440, &TOB_STAT_BLOAT, 1, 1);
    t->bloat.dir = 1;
    t->bloat.corner = 1;
}

static inline void tob_bloat_start(World* w) {
    TobBloatState* s = &w->tob->bloat;
    s->awake_ticks = 0;
    s->sleeping = 0;
    s->next_step = w->tick + 1;
    s->next_flies = w->tick + 4;
}

static inline void tob_bloat_tick(World* w) {
    WorldTob* t = w->tob;
    TobBloatState* s = &t->bloat;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    if (!boss->active) return;
    WorldNpc* bn = &w->npcs[boss->world_idx];

    if (s->sleeping) {
        if (w->tick >= s->sleep_until) {
            /* Wake-up stomp! */
            s->sleeping = 0;
            s->awake_ticks = 0;
            if (tob_rand(w, 3) == 0) s->dir = (uint8_t)!s->dir;
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_BLOAT)) continue;
                WorldAgent* a = &w->agents[t->party[m].agent];
                if (a->p.x < 3288 || a->p.x > 3303) continue;
                int d = encounter_rect_distance(bn->x, bn->y, 5, a->p.x, a->p.y, 1);
                if (d <= 2) {
                    s->stomp_hits++;
                    world_boss_damage_agent(w, t->party[m].agent, 40 + tob_rand(w, 41), boss->world_idx, 1);
                    if (!w->tob) return;
                }
            }
        }
        return;
    }

    /* Awake: step around central pillar */
    s->awake_ticks++;
    if (s->awake_ticks >= 32) {
        s->sleeping = 1;
        s->sleep_until = w->tick + 16;
        return;
    }
    int steps = s->speed_up ? 2 : 1;
    for (int st = 0; st < steps; st++) {
        int tx = TOB_BLOAT_CORNERS[s->corner][0], ty = TOB_BLOAT_CORNERS[s->corner][1];
        if ((int)bn->x == tx && (int)bn->y == ty) {
            s->corner = (int8_t)((s->corner + (s->dir ? 1 : 3)) & 3);
            tx = TOB_BLOAT_CORNERS[s->corner][0], ty = TOB_BLOAT_CORNERS[s->corner][1];
        }
        world_boss_move_npc(w, boss->world_idx, (int)bn->x + tob_sign(tx - (int)bn->x), (int)bn->y + tob_sign(ty - (int)bn->y), 0);
    }

    /* LOS Flies + contact Stomp while walking */
    for (int m = 0; m < t->party_n; m++) {
        if (!tob_member_alive_in(w, m, TOB_BLOAT)) continue;
        uint32_t ag = t->party[m].agent;
        WorldAgent* a = &w->agents[ag];
        if (a->p.x < 3288 || a->p.x > 3303 || a->p.y < 4440 || a->p.y > 4455) continue;
        int d = encounter_rect_distance(bn->x, bn->y, 5, a->p.x, a->p.y, 1);
        if (d == 0) {
            s->stomp_hits++;
            world_boss_damage_agent(w, ag, 40 + tob_rand(w, 41), boss->world_idx, 1);
            if (!w->tob) return;
        } else if (tob_bloat_has_los(bn->x, bn->y, a->p.x, a->p.y)) {
            int dmg = 10 + tob_rand(w, 11);
            if (tob_agent_praying(w, ag, ATTACK_STYLE_RANGED)) dmg /= 2;
            s->los_hits++;
            world_boss_damage_agent(w, ag, dmg, boss->world_idx, 1);
            if (!w->tob) return;
        }
    }

    /* Falling ceiling flesh/flies every 4 ticks */
    if (w->tick >= s->next_flies) {
        s->next_flies = w->tick + 4;
        for (int k = 0; k < 6; k++) {
            int fx = 3288 + tob_rand(w, 16);
            int fy = 4440 + tob_rand(w, 16);
            if (fx >= 3293 && fx <= 3298 && fy >= 4445 && fy <= 4450) continue;
            tob_add_hazard(t, TOB_HAZ_BLOAT_FLY, TOB_BLOAT, fx, fy, 0, 0, w->tick + 3, w->tick + 3, 25, 50);
        }
    }
}

/* ============================================================================
   ROOM 3: NYLOCAS VASILIAS
   ============================================================================ */

static const int16_t TOB_NYLO_PILLAR_POS[4][2] = {
    {3290, 4243}, {3290, 4253}, {3300, 4243}, {3300, 4253},
};

static inline uint8_t tob_nylo_style_of_id(uint16_t id) {
    if (id == TOB_NPC_NYLO_MELEE || id == TOB_NPC_NYLO_BIG_MELEE || id == TOB_NPC_VASILIAS_MELEE) return ATTACK_STYLE_MELEE;
    if (id == TOB_NPC_NYLO_RANGED || id == TOB_NPC_NYLO_BIG_RANGED || id == TOB_NPC_VASILIAS_RANGED) return ATTACK_STYLE_RANGED;
    return ATTACK_STYLE_MAGIC;
}

static inline void tob_nylo_enter(World* w) {
    WorldTob* t = w->tob;
    memset(&t->nylo, 0, sizeof(t->nylo));
    t->nylo.boss_slot = TOB_NO_SLOT;
    t->nylo.waves_total = 6;
    for (int p = 0; p < 4; p++)
        t->nylo.pillar_slots[p] = tob_spawn_npc(w, TOB_NYLOCAS, 3, TOB_NPC_NYLO_PILLAR, TOB_NYLO_PILLAR_POS[p][0], TOB_NYLO_PILLAR_POS[p][1],
                                                &TOB_STAT_NYLO_PILLAR, 0, 0);
}

static inline void tob_nylo_start(World* w) {
    w->tob->nylo.next_wave = w->tick + 2;
}

static inline void tob_nylo_spawn_wave(World* w, int wave) {
    static const int16_t LANES[3][2] = {{3290, 4248}, {3295, 4243}, {3301, 4248}};
    static const uint16_t SMALL_IDS[3] = {TOB_NPC_NYLO_MELEE, TOB_NPC_NYLO_RANGED, TOB_NPC_NYLO_MAGIC};
    static const uint16_t BIG_IDS[3] = {TOB_NPC_NYLO_BIG_MELEE, TOB_NPC_NYLO_BIG_RANGED, TOB_NPC_NYLO_BIG_MAGIC};
    for (int k = 0; k < 3; k++) {
        int style = (wave + k) % 3;
        int big = (wave >= 3 && k == 1);
        uint16_t id = big ? BIG_IDS[style] : SMALL_IDS[style];
        uint8_t sl = tob_spawn_npc(w, TOB_NYLOCAS, 2, id, LANES[k][0], LANES[k][1], big ? &TOB_STAT_NYLO_BIG : &TOB_STAT_NYLO_SMALL, 1, 0);
        w->tob->npcs[sl].aux = (uint8_t)(big ? 1 : 0);
        w->tob->npcs[sl].next_tick = w->tick + 3;
    }
}

static inline void tob_nylo_tick(World* w) {
    WorldTob* t = w->tob;
    TobNyloState* s = &t->nylo;

    /* Check if all 4 pillars collapsed -> party wipe */
    int pillars_up = 0;
    for (int p = 0; p < 4; p++)
        if (s->pillar_slots[p] != TOB_NO_SLOT && t->npcs[s->pillar_slots[p]].active) pillars_up++;
    if (!s->boss_spawned && pillars_up == 0) {
        tob_full_wipe(w);
        return;
    }

    /* Wave phase */
    if (!s->boss_spawned) {
        if (s->waves_spawned < s->waves_total && w->tick >= s->next_wave) {
            tob_nylo_spawn_wave(w, s->waves_spawned);
            s->waves_spawned++;
            s->next_wave = w->tick + 12;
        }
        int alive_adds = 0;
        for (int i = 0; i < TOB_MAX_NPCS; i++) {
            WorldTobNpc* tn = &t->npcs[i];
            if (!tn->active || tn->room != TOB_NYLOCAS || tn->role != 2) continue;
            alive_adds++;
            WorldNpc* n = &w->npcs[tn->world_idx];
            /* Explode if alive >= 35 ticks */
            if (w->tick - tn->spawn_tick >= 35) {
                s->explosions++;
                for (int m = 0; m < t->party_n; m++) {
                    if (!tob_member_alive_in(w, m, TOB_NYLOCAS)) continue;
                    WorldAgent* a = &w->agents[t->party[m].agent];
                    if (encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1) <= 2) {
                        world_boss_damage_agent(w, t->party[m].agent, 15 + tob_rand(w, 16), tn->world_idx, 1);
                        if (!w->tob) return;
                    }
                }
                for (int p = 0; p < 4; p++) {
                    if (s->pillar_slots[p] == TOB_NO_SLOT || !t->npcs[s->pillar_slots[p]].active) continue;
                    WorldTobNpc* pil = &t->npcs[s->pillar_slots[p]];
                    WorldNpcCombat* pc = &w->combat.npc[pil->world_idx];
                    pc->hp = pc->hp > 12 ? (uint16_t)(pc->hp - 12) : 0;
                    if (!pc->hp) tob_despawn_slot(w, s->pillar_slots[p]), s->pillar_slots[p] = TOB_NO_SLOT;
                    break;
                }
                tob_despawn_slot(w, (uint8_t)i);
                continue;
            }
            /* Step toward nearest pillar or attack */
            if (w->tick >= tn->next_tick) {
                tn->next_tick = w->tick + 3;
                int target_p = -1, best_d = 1 << 20;
                for (int p = 0; p < 4; p++) {
                    if (s->pillar_slots[p] == TOB_NO_SLOT || !t->npcs[s->pillar_slots[p]].active) continue;
                    int d = encounter_rect_distance(n->x, n->y, n->size, TOB_NYLO_PILLAR_POS[p][0], TOB_NYLO_PILLAR_POS[p][1], 2);
                    if (d < best_d) best_d = d, target_p = p;
                }
                if (target_p >= 0) {
                    if (best_d <= 1) {
                        WorldTobNpc* pil = &t->npcs[s->pillar_slots[target_p]];
                        WorldNpcCombat* pc = &w->combat.npc[pil->world_idx];
                        int dmg = tn->aux ? 5 : 2;
                        pc->hp = pc->hp > dmg ? (uint16_t)(pc->hp - dmg) : 0;
                        if (!pc->hp) tob_despawn_slot(w, s->pillar_slots[target_p]), s->pillar_slots[target_p] = TOB_NO_SLOT;
                    } else {
                        world_boss_step_toward(w, tn->world_idx, TOB_NYLO_PILLAR_POS[target_p][0], TOB_NYLO_PILLAR_POS[target_p][1], 0, 0);
                    }
                }
            }
        }
        if (s->waves_spawned >= s->waves_total && alive_adds == 0) {
            s->boss_spawned = 1;
            s->boss_style = ATTACK_STYLE_MELEE;
            s->boss_slot = tob_spawn_npc(w, TOB_NYLOCAS, 1, TOB_NPC_VASILIAS_MELEE, 3294, 4247, &TOB_STAT_VASILIAS, 1, 1);
            s->next_style_switch = w->tick + 10;
            s->next_boss_attack = w->tick + 4;
        }
        return;
    }

    /* Boss phase: Nylocas Vasilias switches style every 10 ticks */
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    if (!boss->active) return;
    if (w->tick >= s->next_style_switch) {
        s->next_style_switch = w->tick + 10;
        s->boss_style = (uint8_t)((s->boss_style + 1) % 3);
        uint16_t fid = s->boss_style == ATTACK_STYLE_MELEE ? TOB_NPC_VASILIAS_MELEE :
                       s->boss_style == ATTACK_STYLE_RANGED ? TOB_NPC_VASILIAS_RANGED : TOB_NPC_VASILIAS_MAGIC;
        tob_npc_set_form(w, boss, fid);
    }
    if (w->tick >= s->next_boss_attack) {
        s->next_boss_attack = w->tick + 4;
        uint32_t ag = tob_nearest_member(w, TOB_NYLOCAS, 3294, 4247, 4, NULL);
        if (ag != WORLD_NO_AGENT) tob_npc_attack_agent(w, boss, ag, s->boss_style, 70, 2, 0);
    }
}

/* ============================================================================
   ROOM 4: SOTETSEG
   ============================================================================ */

/* Public query for Sotetseg Shadow Realm maze safe tile (x,y in overworld OR shadow realm). */
static inline int world_tob_sotetseg_safe_tile(const World* w, int x, int y) {
    if (!w->tob || !w->tob->sote.maze_active) return 0;
    int row = y - 4310;
    if (row < 0 || row >= 15) return 0;
    int col = x >= 3354 ? x - 3354 : x - 3273;
    if (col < 0 || col >= 14) return 0;
    return w->tob->sote.maze_cols[row] == col;
}

static inline void tob_sote_enter(World* w) {
    WorldTob* t = w->tob;
    memset(&t->sote, 0, sizeof(t->sote));
    t->sote.boss_slot = tob_spawn_npc(w, TOB_SOTETSEG, 1, TOB_NPC_SOTETSEG_COMBAT, 3277, 4329, &TOB_STAT_SOTETSEG, 1, 1);
}

static inline void tob_sote_start(World* w) {
    w->tob->sote.next_attack = w->tick + 5;
}

static inline void tob_sote_start_maze(World* w) {
    WorldTob* t = w->tob;
    TobSotetsegState* s = &t->sote;
    s->maze_active = 1;
    s->storm_row = -2;
    s->next_storm = w->tick + 6;
    memset(s->maze_lit, 0, sizeof(s->maze_lit));
    /* Generate a contiguous 1-tile winding safe path across rows 0..14 (cols 0..13) */
    int col = 1 + tob_rand(w, 12);
    for (int r = 0; r < 15; r++) {
        s->maze_cols[r] = (int8_t)col;
        if (r < 14) {
            int step = tob_rand(w, 3) - 1;
            col = tob_clamp(col + step, 1, 12);
        }
    }
    /* Pick a living party member for the Shadow Realm */
    int chosen = 0;
    for (int m = 0; m < t->party_n; m++) if (tob_member_alive_in(w, m, TOB_SOTETSEG)) { chosen = m; break; }
    s->maze_chosen = (uint8_t)chosen;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    boss->untargetable = 1;
    /* Place chosen in Shadow Realm (plane 3) and teammates at south edge of overworld maze */
    for (int m = 0; m < t->party_n; m++) {
        if (!tob_member_alive_in(w, m, TOB_SOTETSEG)) continue;
        if (m == chosen)
            world_agent_place(w, t->party[m].agent, (uint32_t)(3354 + s->maze_cols[0]), 4310, 3);
        else
            world_agent_place(w, t->party[m].agent, (uint32_t)(3273 + s->maze_cols[0]), 4309, 0);
    }
}

static inline void tob_sote_end_maze(World* w) {
    WorldTob* t = w->tob;
    TobSotetsegState* s = &t->sote;
    if (!s->maze_active) return;
    s->maze_active = 0;
    s->mazes_cleared++;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    boss->untargetable = 0;
    uint32_t chosen_ag = t->party[s->maze_chosen].agent;
    if (!t->party[s->maze_chosen].dead && w->agents[chosen_ag].plane == 3)
        world_agent_place(w, chosen_ag, 3279, 4326, 0);
}

static inline void tob_sote_moved(World* w, uint32_t agent) {
    WorldTob* t = w->tob;
    TobSotetsegState* s = &t->sote;
    if (!s->maze_active) return;
    WorldAgent* a = &w->agents[agent];
    int row = (int)a->p.y - 4310;
    if (a->plane == 3) {
        if (a->p.y >= 4324) { tob_sote_end_maze(w); return; }
        if (row >= 0 && row < 15) {
            if (world_tob_sotetseg_safe_tile(w, a->p.x, a->p.y)) s->maze_lit[row] = 1;
            else world_boss_damage_agent(w, agent, 15 + tob_rand(w, 11), WORLD_NONE32, 1);
        }
    } else if (a->plane == 0 && row >= 0 && row < 15) {
        if (!world_tob_sotetseg_safe_tile(w, a->p.x, a->p.y))
            world_boss_damage_agent(w, agent, 15 + tob_rand(w, 11), WORLD_NONE32, 1);
    }
}

static inline void tob_sote_tick(World* w) {
    WorldTob* t = w->tob;
    TobSotetsegState* s = &t->sote;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    if (!boss->active) return;
    int hp = w->combat.npc[boss->world_idx].hp;

    /* 66% and 33% Shadow Realm Maze triggers */
    if (!s->maze_active) {
        if (s->phase < 1 && hp * 3 <= boss->max_hp * 2) { s->phase = 1; tob_sote_start_maze(w); return; }
        if (s->phase < 2 && hp * 3 <= boss->max_hp)     { s->phase = 2; tob_sote_start_maze(w); return; }
    } else {
        /* Shadow storm advances every 3 ticks */
        if (w->tick >= s->next_storm) {
            s->next_storm = w->tick + 3;
            s->storm_row++;
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_SOTETSEG)) continue;
                WorldAgent* a = &w->agents[t->party[m].agent];
                if ((a->plane == 0 || a->plane == 3) && (int)a->p.y - 4310 <= s->storm_row && a->p.y < 4325) {
                    world_boss_damage_agent(w, t->party[m].agent, 25 + tob_rand(w, 16), WORLD_NONE32, 1);
                    if (!w->tob) return;
                }
            }
            if (s->storm_row >= 15) tob_sote_end_maze(w);
        }
        return;
    }

    /* Red Death Ball detonation (shared stack split across teammates within 1 tile!) */
    if (s->death_ball_land && w->tick >= s->death_ball_land) {
        s->death_ball_land = 0;
        uint32_t tgt = t->party[s->death_ball_target].agent;
        if (!t->party[s->death_ball_target].dead) {
            WorldAgent* ta = &w->agents[tgt];
            int stack[TOB_MAX_PARTY], sn = 0;
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_SOTETSEG)) continue;
                WorldAgent* ma = &w->agents[t->party[m].agent];
                if (abs((int)ma->p.x - (int)ta->p.x) <= 1 && abs((int)ma->p.y - (int)ta->p.y) <= 1) stack[sn++] = m;
            }
            if (sn > 0) {
                int total = 70 + 15 * t->party_n;
                int each = total / sn;
                if (sn > 1) s->death_balls_shared++;
                for (int k = 0; k < sn; k++) {
                    world_boss_damage_agent(w, t->party[stack[k]].agent, each, boss->world_idx, 1);
                    if (!w->tob) return;
                }
            }
        }
    }

    /* Primary attacks every 5 ticks (Magic red / Ranged grey orbs that bounce + disable prayers, Death Ball every 10th) */
    if (w->tick >= s->next_attack) {
        s->next_attack = w->tick + 5;
        s->attack_count++;
        uint32_t tank = tob_nearest_member(w, TOB_SOTETSEG, 3277, 4329, 5, NULL);
        if (tank == WORLD_NO_AGENT) return;
        if (s->attack_count % 10 == 0) {
            int m = tob_member_idx(t, tank);
            s->death_ball_target = (uint8_t)(m >= 0 ? m : 0);
            s->death_ball_land = w->tick + 6;
            return;
        }
        int style = s->orb_magic ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
        s->orb_magic = (uint8_t)!s->orb_magic;
        tob_npc_attack_agent(w, boss, tank, style, 50, 3, 0);
        /* Split/bounce to all other living teammates */
        int bounce_style = style == ATTACK_STYLE_MAGIC ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC;
        for (int m = 0; m < t->party_n; m++) {
            if (!tob_member_alive_in(w, m, TOB_SOTETSEG)) continue;
            uint32_t ag = t->party[m].agent;
            if (ag != tank) tob_npc_attack_agent(w, boss, ag, bounce_style, 45, 5, 0);
        }
    }
}

/* ============================================================================
   ROOM 5: XARPUS
   ============================================================================ */

static inline int tob_xarpus_quadrant(int x, int y) {
    /* Centered on Xarpus center (3170, 4387): 0=NE, 1=SE, 2=SW, 3=NW */
    if (x >= 3170 && y >= 4387) return 0;
    if (x >= 3170 && y < 4387)  return 1;
    if (x < 3170 && y < 4387)   return 2;
    return 3;
}

static inline void tob_xarpus_enter(World* w) {
    WorldTob* t = w->tob;
    memset(&t->xarpus, 0, sizeof(t->xarpus));
    t->xarpus.boss_slot = tob_spawn_npc(w, TOB_XARPUS, 1, TOB_NPC_XARPUS_FEEDING, 3168, 4385, &TOB_STAT_XARPUS, 0, 1);
    WorldTobNpc* boss = &t->npcs[t->xarpus.boss_slot];
    w->combat.npc[boss->world_idx].hp = (uint16_t)(boss->max_hp * 3 / 4);
    if (!t->supply_chest2_src)
        t->supply_chest2_src = world_boss_loc_track_add(w, &t->locs, TOB_LOC_REWARD_CHEST, 3171, 4377, 1, 10, 0);
}

static inline void tob_xarpus_start(World* w) {
    TobXarpusState* s = &w->tob->xarpus;
    s->phase = 1;
    s->next_exhumed = w->tick + 2;
}

static inline void tob_xarpus_tick(World* w) {
    WorldTob* t = w->tob;
    TobXarpusState* s = &t->xarpus;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    if (!boss->active) return;

    /* P1: Exhumed Skeletons */
    if (s->phase == 1) {
        if (s->exhumed_spawned < 12 && w->tick >= s->next_exhumed) {
            s->next_exhumed = w->tick + 4;
            for (int e = 0; e < 4; e++) {
                if (s->exhumed[e].active) continue;
                int ex, ey;
                do {
                    ex = 3163 + tob_rand(w, 15);
                    ey = 4380 + tob_rand(w, 15);
                } while (ex >= 3168 && ex <= 3172 && ey >= 4385 && ey <= 4389);
                s->exhumed[e].active = 1;
                s->exhumed[e].x = (int16_t)ex;
                s->exhumed[e].y = (int16_t)ey;
                s->exhumed[e].expire = w->tick + 8;
                s->exhumed[e].next_heal = w->tick + 2;
                s->exhumed_spawned++;
                break;
            }
        }
        int any_ex = 0;
        for (int e = 0; e < 4; e++) {
            if (!s->exhumed[e].active) continue;
            if (w->tick >= s->exhumed[e].expire) { s->exhumed[e].active = 0; continue; }
            any_ex = 1;
            if (w->tick >= s->exhumed[e].next_heal) {
                s->exhumed[e].next_heal = w->tick + 2;
                int blocked = 0;
                for (int m = 0; m < t->party_n; m++) {
                    if (!tob_member_alive_in(w, m, TOB_XARPUS)) continue;
                    WorldAgent* a = &w->agents[t->party[m].agent];
                    if ((int)a->p.x == s->exhumed[e].x && (int)a->p.y == s->exhumed[e].y) { blocked = 1; break; }
                }
                if (blocked) s->exhumed_blocked++;
                else world_boss_heal_npc(w, boss->world_idx, 8, boss->max_hp);
            }
        }
        if (s->exhumed_spawned >= 12 && !any_ex) {
            s->phase = 2;
            boss->attackable = 1;
            tob_npc_set_form(w, boss, TOB_NPC_XARPUS_COMBAT);
            s->next_attack = w->tick + 4;
        }
        return;
    }

    /* Check P3 Screech threshold (<= 22.5% HP) */
    int hp = w->combat.npc[boss->world_idx].hp;
    if (s->phase == 2 && hp * 40 <= boss->max_hp * 9) {
        s->phase = 3;
        s->stare_quad = (uint8_t)tob_rand(w, 4);
        s->next_stare = w->tick + 8;
    }

    /* P2: Permanent Acid Spit every 4 ticks */
    if (s->phase == 2 && w->tick >= s->next_attack) {
        s->next_attack = w->tick + 4;
        for (int m = 0; m < t->party_n; m++) {
            if (!tob_member_alive_in(w, m, TOB_XARPUS)) continue;
            WorldAgent* a = &w->agents[t->party[m].agent];
            int ax = (int)a->p.x - 3163, ay = (int)a->p.y - 4380;
            if (ax >= 0 && ax < 15 && ay >= 0 && ay < 15 && !s->acid[ax][ay]) {
                s->acid[ax][ay] = 1;
                s->acid_tiles++;
            }
        }
    }

    /* P3: Screech rotates stare quadrant every 8 ticks */
    if (s->phase == 3 && w->tick >= s->next_stare) {
        s->next_stare = w->tick + 8;
        s->stare_quad = (uint8_t)((s->stare_quad + 1 + tob_rand(w, 3)) & 3);
    }

    /* Acid floor damage + poison */
    for (int m = 0; m < t->party_n; m++) {
        if (!tob_member_alive_in(w, m, TOB_XARPUS)) continue;
        uint32_t ag = t->party[m].agent;
        WorldAgent* a = &w->agents[ag];
        int ax = (int)a->p.x - 3163, ay = (int)a->p.y - 4380;
        if (ax >= 0 && ax < 15 && ay >= 0 && ay < 15 && s->acid[ax][ay]) {
            world_toxin_poison_agent(w, ag, 24);
            world_boss_damage_agent(w, ag, 6 + tob_rand(w, 5), boss->world_idx, 1);
            if (!w->tob) return;
        }
    }
}

/* ============================================================================
   ROOM 6: VERZIK VITUR (P1, P2, P3)
   ============================================================================ */

static const int16_t TOB_VERZIK_PILLARS[4][2] = {
    {3160, 4307}, /* SW */
    {3160, 4315}, /* NW */
    {3174, 4307}, /* SE */
    {3174, 4315}, /* NE */
};

/* Returns index of intact pillar shielding (px,py) from Verzik P1 at (3168, 4320), or -1 if exposed. */
static inline int tob_verzik_shield_pillar(const WorldTob* t, int px, int py) {
    for (int p = 0; p < 4; p++) {
        if (t->verzik.pillar_slots[p] == TOB_NO_SLOT || !t->npcs[t->verzik.pillar_slots[p]].active) continue;
        int lx = TOB_VERZIK_PILLARS[p][0], ly = TOB_VERZIK_PILLARS[p][1];
        /* Pillar is 3x3 at lx..lx+2, ly..ly+2. Player behind pillar (south or further away along X) is shielded. */
        int behind_y = (py < ly && px >= lx - 1 && px <= lx + 3);
        int behind_x = (lx < 3168 ? (px < lx && py >= ly - 1 && py <= ly + 3) : (px > lx + 2 && py >= ly - 1 && py <= ly + 3));
        if (behind_y || behind_x) return p;
    }
    return -1;
}

static inline void tob_verzik_set_pillar_blocks(World* w, int p, int blocked) {
    int lx = TOB_VERZIK_PILLARS[p][0], ly = TOB_VERZIK_PILLARS[p][1];
    for (int dx = 0; dx < 3; dx++)
        for (int dy = 0; dy < 3; dy++)
            world_boss_tile_block_set(w, &w->tob->blocks, TOB_VERZIK, lx + dx, ly + dy, 0, blocked);
}

static inline void tob_verzik_enter(World* w) {
    WorldTob* t = w->tob;
    memset(&t->verzik, 0, sizeof(t->verzik));
    t->verzik.boss_slot = tob_spawn_npc(w, TOB_VERZIK, 1, TOB_NPC_VERZIK_INIT, 3166, 4318, &TOB_STAT_VERZIK_P1, 0, 1);
    for (int p = 0; p < 4; p++) {
        t->verzik.pillar_slots[p] = tob_spawn_npc(w, TOB_VERZIK, 4, TOB_NPC_VERZIK_PILLAR,
                                                  TOB_VERZIK_PILLARS[p][0], TOB_VERZIK_PILLARS[p][1], &TOB_STAT_VERZIK_PIL, 0, 0);
        tob_verzik_set_pillar_blocks(w, p, 1);
    }
    for (int m = 0; m < TOB_MAX_PARTY; m++) t->verzik.tornado_slots[m] = TOB_NO_SLOT;
}

static inline void tob_verzik_start_p1(World* w) {
    WorldTob* t = w->tob;
    TobVerzikState* s = &t->verzik;
    s->phase = 1;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    boss->attackable = 1;
    tob_npc_set_form(w, boss, TOB_NPC_VERZIK_P1);
    s->blast_tick = w->tick + 14;
}

static inline void tob_verzik_begin_p2(World* w) {
    WorldTob* t = w->tob;
    TobVerzikState* s = &t->verzik;
    s->phase = 2;
    for (int m = 0; m < t->party_n; m++) tob_strip_dawnbringer(w, t->party[m].agent);
    for (int p = 0; p < 4; p++) {
        if (s->pillar_slots[p] != TOB_NO_SLOT) {
            tob_despawn_slot(w, s->pillar_slots[p]);
            s->pillar_slots[p] = TOB_NO_SLOT;
            tob_verzik_set_pillar_blocks(w, p, 0);
        }
    }
    tob_despawn_slot(w, s->boss_slot);
    s->boss_slot = tob_spawn_npc(w, TOB_VERZIK, 1, TOB_NPC_VERZIK_P2, 3167, 4311, &TOB_STAT_VERZIK_P2, 1, 1);
    s->next_attack = w->tick + 4;
    s->next_p2_adds = w->tick + 16;
    s->next_red_heal = w->tick + 4;
    s->basic_count = 0;
}

static inline void tob_verzik_begin_p3(World* w) {
    WorldTob* t = w->tob;
    TobVerzikState* s = &t->verzik;
    s->phase = 3;
    /* Clear P2 adds */
    for (int i = 0; i < TOB_MAX_NPCS; i++)
        if (t->npcs[i].active && t->npcs[i].room == TOB_VERZIK && t->npcs[i].role != 1) tob_despawn_slot(w, (uint8_t)i);
    tob_despawn_slot(w, s->boss_slot);
    s->boss_slot = tob_spawn_npc(w, TOB_VERZIK, 1, TOB_NPC_VERZIK_P3, 3165, 4309, &TOB_STAT_VERZIK_P3, 1, 1);
    s->next_attack = w->tick + 7;
    s->basic_count = 0;
    s->specials_idx = 0;
    s->tank_member = 0;
}

static inline void tob_verzik_tick(World* w) {
    WorldTob* t = w->tob;
    TobVerzikState* s = &t->verzik;
    WorldTobNpc* boss = &t->npcs[s->boss_slot];
    if (!boss->active) return;
    WorldNpc* bn = &w->npcs[boss->world_idx];

    /* ---- P1: 137-max pillar blast every 14 ticks ---- */
    if (s->phase == 1) {
        if (w->tick >= s->blast_tick) {
            s->blast_tick = w->tick + 14;
            uint8_t pillar_hit[4] = {0, 0, 0, 0};
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                uint32_t ag = t->party[m].agent;
                WorldAgent* a = &w->agents[ag];
                int pil = tob_verzik_shield_pillar(t, a->p.x, a->p.y);
                if (pil >= 0) {
                    pillar_hit[pil] = 1;
                    s->pillar_blocks++;
                } else {
                    world_boss_damage_agent(w, ag, 60 + tob_rand(w, 78), boss->world_idx, 1); /* up to 137! */
                    if (!w->tob) return;
                }
            }
            for (int p = 0; p < 4; p++) {
                if (!pillar_hit[p] || s->pillar_slots[p] == TOB_NO_SLOT) continue;
                WorldTobNpc* pn = &t->npcs[s->pillar_slots[p]];
                WorldNpcCombat* pc = &w->combat.npc[pn->world_idx];
                pc->hp = pc->hp > 70 ? (uint16_t)(pc->hp - 70) : 0;
                if (!pc->hp) {
                    /* Pillar collapses! Rubble AoE to adjacent players */
                    for (int m = 0; m < t->party_n; m++) {
                        if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                        WorldAgent* a = &w->agents[t->party[m].agent];
                        if (encounter_rect_distance(TOB_VERZIK_PILLARS[p][0], TOB_VERZIK_PILLARS[p][1], 3, a->p.x, a->p.y, 1) <= 1) {
                            world_boss_damage_agent(w, t->party[m].agent, 40 + tob_rand(w, 21), WORLD_NONE32, 1);
                            if (!w->tob) return;
                        }
                    }
                    tob_despawn_slot(w, s->pillar_slots[p]);
                    s->pillar_slots[p] = TOB_NO_SLOT;
                    tob_verzik_set_pillar_blocks(w, p, 0);
                }
            }
        }
        return;
    }

    /* ---- P2: Bounce, Cabbages, Electric Zap Ball, Crabs/Athanatos, 35% Red Nylos ---- */
    if (s->phase == 2) {
        int hp = w->combat.npc[boss->world_idx].hp;
        /* 35% Red Nylocas Matomenos healing phase */
        if (!s->reds_spawned && hp * 100 <= boss->max_hp * 35) {
            s->reds_spawned = 1;
            tob_spawn_npc(w, TOB_VERZIK, 6, TOB_NPC_VERZIK_MATOMENOS, 3161, 4312, &TOB_STAT_MATOMENOS_V, 1, 1);
            tob_spawn_npc(w, TOB_VERZIK, 6, TOB_NPC_VERZIK_MATOMENOS, 3174, 4312, &TOB_STAT_MATOMENOS_V, 1, 1);
        }

        /* Zap ball resolution */
        if (s->zap_land_tick && w->tick >= s->zap_land_tick) {
            s->zap_land_tick = 0;
            if (!t->party[s->zap_target].dead) {
                WorldAgent* ta = &w->agents[t->party[s->zap_target].agent];
                int passed = 0;
                for (int m = 0; m < t->party_n; m++) {
                    if (m == s->zap_target || !tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                    WorldAgent* oa = &w->agents[t->party[m].agent];
                    if (abs((int)oa->p.x - (int)ta->p.x) <= 2 && abs((int)oa->p.y - (int)ta->p.y) <= 2) { passed = 1; break; }
                }
                world_boss_damage_agent(w, t->party[s->zap_target].agent, passed ? 10 : (45 + tob_rand(w, 21)), boss->world_idx, 1);
                if (!w->tob) return;
            }
        }

        /* Every 4 ticks: melee bounce check + ranged cabbages or zap ball */
        if (w->tick >= s->next_attack) {
            s->next_attack = w->tick + 4;
            s->basic_count++;
            int bounced = 0;
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                uint32_t ag = t->party[m].agent;
                WorldAgent* a = &w->agents[ag];
                if (encounter_rect_distance(bn->x, bn->y, 3, a->p.x, a->p.y, 1) <= 1) {
                    int kx = tob_clamp((int)a->p.x + tob_sign((int)a->p.x - ((int)bn->x + 1)) * 3, 3155, 3181);
                    int ky = tob_clamp((int)a->p.y + tob_sign((int)a->p.y - ((int)bn->y + 1)) * 3, 4304, 4321);
                    if (kx == a->p.x && ky == a->p.y) ky = tob_clamp((int)a->p.y - 3, 4304, 4321);
                    world_agent_place(w, ag, (uint32_t)kx, (uint32_t)ky, 0);
                    tob_apply_stun(w, m, 2);
                    s->bounce_hits++;
                    bounced = 1;
                    world_boss_damage_agent(w, ag, 25 + tob_rand(w, 21), boss->world_idx, 1);
                    if (!w->tob) return;
                }
            }
            if (!bounced) {
                if (s->basic_count % 4 == 0) {
                    uint32_t tgt = tob_nearest_member(w, TOB_VERZIK, bn->x, bn->y, 3, NULL);
                    int mi = tgt != WORLD_NO_AGENT ? tob_member_idx(t, tgt) : -1;
                    if (mi >= 0) { s->zap_target = (uint8_t)mi; s->zap_land_tick = w->tick + 3; }
                } else {
                    for (int m = 0; m < t->party_n; m++) {
                        if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                        WorldAgent* a = &w->agents[t->party[m].agent];
                        tob_add_hazard(t, TOB_HAZ_VERZIK_BOMB, TOB_VERZIK, a->p.x, a->p.y, 0, 0, w->tick + 3, w->tick + 3, 30, 47);
                    }
                }
            }
        }

        /* Spawn exploding crabs + Athanatos healer every 16 ticks */
        if (w->tick >= s->next_p2_adds) {
            s->next_p2_adds = w->tick + 16;
            static const uint16_t CIDS[3] = {TOB_NPC_VERZIK_NYLO_MELEE, TOB_NPC_VERZIK_NYLO_RANGED, TOB_NPC_VERZIK_NYLO_MAGIC};
            uint8_t cs = tob_spawn_npc(w, TOB_VERZIK, 2, CIDS[tob_rand(w, 3)], 3162 + tob_rand(w, 12), 4306, &TOB_STAT_NYLO_SMALL, 1, 0);
            t->npcs[cs].next_tick = w->tick + 2;
            if (!tob_find_npc(w, TOB_VERZIK, 5))
                tob_spawn_npc(w, TOB_VERZIK, 5, TOB_NPC_VERZIK_ATHANATOS, 3172, 4316, &TOB_STAT_ATHANATOS, 1, 1);
        }

        /* Healer adds (Athanatos role 5, Red Nylos role 6) + exploding crabs (role 2) */
        if (w->tick >= s->next_red_heal) {
            s->next_red_heal = w->tick + 4;
            for (int i = 0; i < TOB_MAX_NPCS; i++) {
                WorldTobNpc* tn = &t->npcs[i];
                if (!tn->active || tn->room != TOB_VERZIK) continue;
                if (tn->role == 5) world_boss_heal_npc(w, boss->world_idx, 10, boss->max_hp);
                else if (tn->role == 6) world_boss_heal_npc(w, boss->world_idx, 15, boss->max_hp);
            }
        }
        for (int i = 0; i < TOB_MAX_NPCS; i++) {
            WorldTobNpc* tn = &t->npcs[i];
            if (!tn->active || tn->room != TOB_VERZIK || tn->role != 2 || w->tick < tn->next_tick) continue;
            tn->next_tick = w->tick + 2;
            WorldNpc* cn = &w->npcs[tn->world_idx];
            int dist = 99;
            uint32_t ag = tob_nearest_member(w, TOB_VERZIK, cn->x, cn->y, 1, &dist);
            if (ag != WORLD_NO_AGENT) {
                if (dist <= 1) {
                    tob_despawn_slot(w, (uint8_t)i);
                    world_boss_damage_agent(w, ag, 30 + tob_rand(w, 21), WORLD_NONE32, 1);
                    if (!w->tob) return;
                } else {
                    world_boss_step_toward(w, tn->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
                }
            }
        }
        return;
    }

    /* ---- P3: Spider Verzik — Tank Switching, Webs, Yellow Pools, Green Ball, 20% Tornadoes ---- */
    if (s->phase == 3) {
        int hp = w->combat.npc[boss->world_idx].hp;
        /* 20% Enrage Tornadoes (1 tracking tornado per living member!) */
        if (!s->enraged && hp * 5 <= boss->max_hp) {
            s->enraged = 1;
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                int tx = 3156 + m * 5, ty = 4320;
                uint8_t ts = tob_spawn_npc(w, TOB_VERZIK, 7, TOB_NPC_VERZIK_TORNADO, tx, ty, NULL, 0, 0);
                t->npcs[ts].aux = (uint8_t)m;
                s->tornado_slots[m] = ts;
            }
        }

        /* Tick tracking tornadoes */
        if (s->enraged) {
            for (int m = 0; m < t->party_n; m++) {
                uint8_t ts = s->tornado_slots[m];
                if (ts == TOB_NO_SLOT || !t->npcs[ts].active) continue;
                if (!tob_member_alive_in(w, m, TOB_VERZIK)) { tob_despawn_slot(w, ts); s->tornado_slots[m] = TOB_NO_SLOT; continue; }
                WorldTobNpc* tor = &t->npcs[ts];
                WorldNpc* tn = &w->npcs[tor->world_idx];
                WorldAgent* a = &w->agents[t->party[m].agent];
                world_boss_step_toward(w, tor->world_idx, a->p.x, a->p.y, 0, 1);
                if (tn->x == a->p.x && tn->y == a->p.y) {
                    int dmg = a->p.current[OSRS_SKILL_HITPOINTS] / 2;
                    if (dmg < 15) dmg = 15;
                    world_boss_heal_npc(w, boss->world_idx, dmg * 3, boss->max_hp);
                    s->tornado_heals++;
                    world_boss_damage_agent(w, t->party[m].agent, dmg, tor->world_idx, 1);
                    if (!w->tob) return;
                }
            }
        }

        /* Yellow Safe Pools detonation */
        if (s->yellow_active && w->tick >= s->yellow_detonate_tick) {
            s->yellow_active = 0;
            uint8_t pool_count[TOB_MAX_PARTY] = {0};
            int8_t in_pool[TOB_MAX_PARTY];
            for (int m = 0; m < t->party_n; m++) {
                in_pool[m] = -1;
                if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                WorldAgent* a = &w->agents[t->party[m].agent];
                for (int y = 0; y < s->yellow_n; y++)
                    if (a->p.x == s->yellow_x[y] && a->p.y == s->yellow_y[y]) { in_pool[m] = (int8_t)y; pool_count[y]++; break; }
            }
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                if (in_pool[m] >= 0 && pool_count[in_pool[m]] == 1) s->yellow_saves++;
                else {
                    world_boss_damage_agent(w, t->party[m].agent, 65 + tob_rand(w, 21), boss->world_idx, 1);
                    if (!w->tob) return;
                }
            }
        }

        /* Green Ball resolution (bounce to teammate = 10 dmg, unbounced = 74 dmg) */
        if (s->green_land_tick && w->tick >= s->green_land_tick) {
            s->green_land_tick = 0;
            if (!t->party[s->green_target].dead) {
                WorldAgent* ta = &w->agents[t->party[s->green_target].agent];
                int bounced = 0;
                for (int m = 0; m < t->party_n; m++) {
                    if (m == s->green_target || !tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                    WorldAgent* oa = &w->agents[t->party[m].agent];
                    if (abs((int)oa->p.x - (int)ta->p.x) <= 2 && abs((int)oa->p.y - (int)ta->p.y) <= 2) { bounced = 1; break; }
                }
                world_boss_damage_agent(w, t->party[s->green_target].agent, bounced ? 10 : 74, boss->world_idx, 1);
                if (!w->tob) return;
            }
        }

        /* Web Running spinning */
        if (s->webs_left > 0 && w->tick >= s->next_web_tick) {
            s->next_web_tick = w->tick + 1;
            s->webs_left--;
            for (int m = 0; m < t->party_n; m++) {
                if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                WorldAgent* a = &w->agents[t->party[m].agent];
                /* Only spawn web if slots permit */
                int used = 0;
                for (int i = 0; i < TOB_MAX_NPCS; i++) if (t->npcs[i].active) used++;
                if (used < TOB_MAX_NPCS - 4) {
                    tob_spawn_npc(w, TOB_VERZIK, 8, TOB_NPC_VERZIK_WEB, a->p.x, a->p.y, &TOB_STAT_VERZIK_WEB, 1, 0);
                    uint32_t r_until = w->tick + 5;
                    t->party[m].root_until = r_until;
                    if (a->frozen_until < r_until) {
                        a->frozen_until = r_until;
                        a->c.q->freezer = 0;
                    }
                    a->route_n = a->route_i = 0;
                    s->web_roots++;
                    world_boss_damage_agent(w, t->party[m].agent, 20 + tob_rand(w, 16), boss->world_idx, 1);
                    if (!w->tob) return;
                }
            }
            return;
        }

        /* Pick/chase tank */
        if (!tob_member_alive_in(w, s->tank_member, TOB_VERZIK)) {
            uint32_t nearest = tob_nearest_member(w, TOB_VERZIK, bn->x, bn->y, 7, NULL);
            int mi = nearest != WORLD_NO_AGENT ? tob_member_idx(t, nearest) : -1;
            if (mi >= 0) s->tank_member = (uint8_t)mi;
        }
        if (tob_member_alive_in(w, s->tank_member, TOB_VERZIK)) {
            WorldAgent* ta = &w->agents[t->party[s->tank_member].agent];
            if (encounter_rect_distance(bn->x, bn->y, 7, ta->p.x, ta->p.y, 1) > 1)
                world_boss_step_toward(w, boss->world_idx, tob_clamp((int)ta->p.x - 3, 3155, 3175), tob_clamp((int)ta->p.y - 3, 4304, 4315), 0, 0);
        }

        /* Attacks & Special rotation every 7 ticks (5 ticks while enraged) */
        if (w->tick >= s->next_attack) {
            s->next_attack = w->tick + (s->enraged ? 5u : 7u);
            s->basic_count++;
            if (s->basic_count % 4 == 0) {
                int spec = s->specials_idx++ % 4;
                /* Tank swap on special */
                for (int k = 1; k <= t->party_n; k++) {
                    int nm = (s->tank_member + k) % t->party_n;
                    if (tob_member_alive_in(w, nm, TOB_VERZIK)) { s->tank_member = (uint8_t)nm; break; }
                }
                if (spec == 0) {
                    /* Crabs */
                    static const uint16_t CIDS[3] = {TOB_NPC_VERZIK_NYLO_MELEE, TOB_NPC_VERZIK_NYLO_RANGED, TOB_NPC_VERZIK_NYLO_MAGIC};
                    uint8_t cs = tob_spawn_npc(w, TOB_VERZIK, 2, CIDS[tob_rand(w, 3)], 3168, 4305, &TOB_STAT_NYLO_SMALL, 1, 0);
                    t->npcs[cs].next_tick = w->tick + 2;
                } else if (spec == 1) {
                    /* Web Running */
                    world_boss_move_npc(w, boss->world_idx, 3165, 4309, 0);
                    s->webs_left = 4;
                    s->next_web_tick = w->tick + 2;
                } else if (spec == 2) {
                    /* Yellow Safe Pools (1 per living member) */
                    s->yellow_active = 1;
                    s->yellow_n = 0;
                    s->yellow_detonate_tick = w->tick + 6;
                    for (int m = 0; m < t->party_n; m++) {
                        if (!tob_member_alive_in(w, m, TOB_VERZIK)) continue;
                        s->yellow_x[s->yellow_n] = (int16_t)(3158 + s->yellow_n * 4);
                        s->yellow_y[s->yellow_n] = (int16_t)(4306 + (s->yellow_n & 1) * 4);
                        s->yellow_n++;
                    }
                } else {
                    /* Green Ball */
                    s->green_target = s->tank_member;
                    s->green_land_tick = w->tick + 4;
                }
                return;
            }
            /* Standard P3 attacks */
            if (tob_member_alive_in(w, s->tank_member, TOB_VERZIK)) {
                uint32_t tank = t->party[s->tank_member].agent;
                WorldAgent* ta = &w->agents[tank];
                int d = encounter_rect_distance(bn->x, bn->y, 7, ta->p.x, ta->p.y, 1);
                int r = tob_rand(w, 3);
                if (d <= 1 && r == 0) {
                    tob_npc_attack_agent(w, boss, tank, ATTACK_STYLE_MELEE, 63, 1, 50);
                } else {
                    int st = r == 1 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC;
                    for (int m = 0; m < t->party_n; m++)
                        if (tob_member_alive_in(w, m, TOB_VERZIK))
                            tob_npc_attack_agent(w, boss, t->party[m].agent, st, 51, 3, 50);
                }
            }
        }
    }
}

/* ============================================================================
   HAZARDS TICK, COMBAT HOOKS & MONUMENTAL TREASURE VAULT LOOT
   ============================================================================ */

static inline void tob_tick_hazards(World* w) {
    WorldTob* t = w->tob;
    for (int i = 0; i < TOB_MAX_HAZARDS; i++) {
        TobHazard* h = &t->hazards[i];
        if (!h->kind) continue;
        int live = w->tick >= h->land_tick && (h->kind == TOB_HAZ_BLOOD_SPLAT ? w->tick <= h->expire_tick : w->tick == h->land_tick);
        if (live) {
            for (int m = 0; m < t->party_n; m++) {
                if (t->party[m].dead) continue;
                uint32_t ag = t->party[m].agent;
                WorldAgent* a = &w->agents[ag];
                if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != h->plane) continue;
                if (abs((int)a->p.x - (int)h->x) <= h->radius && abs((int)a->p.y - (int)h->y) <= h->radius) {
                    int dmg = h->min_dmg + tob_rand(w, (int)h->max_dmg - (int)h->min_dmg + 1);
                    if (h->kind == TOB_HAZ_BLOOD_SPLAT && h->room == TOB_MAIDEN) {
                        WorldTobNpc* mb = &t->npcs[t->maiden.boss_slot];
                        if (mb->active) world_boss_heal_npc(w, mb->world_idx, dmg, mb->max_hp), t->maiden.splat_heals++;
                        int dr = dmg / 2;
                        a->p.current[OSRS_SKILL_PRAYER] = (int16_t)(a->p.current[OSRS_SKILL_PRAYER] > dr ? a->p.current[OSRS_SKILL_PRAYER] - dr : 0);
                    } else if (h->kind == TOB_HAZ_BLOAT_FLY) {
                        tob_apply_stun(w, m, 2);
                    }
                    world_boss_damage_agent(w, ag, dmg, WORLD_NONE32, 1);
                    if (!w->tob) return;
                }
            }
        }
        if ((h->kind == TOB_HAZ_BLOOD_SPLAT && w->tick >= h->expire_tick) ||
            (h->kind != TOB_HAZ_BLOOD_SPLAT && w->tick >= h->land_tick))
            h->kind = 0;
    }
}

/* ---- Supply Chest Purchase Helper ---- */

static inline int world_tob_buy_supply(World* w, uint32_t agent, int supply_idx) {
    WorldTob* t = w->tob;
    if (!t || supply_idx < 0 || supply_idx >= 6) return 0;
    int m = tob_member_idx(t, agent);
    if (m < 0 || t->party[m].supply_pts < TOB_SUPPLIES[supply_idx].cost) return 0;
    int free_slots = 0;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) if (w->agents[agent].inv.obj[s] == OSRS_OBJ_NONE) free_slots++;
    if (!free_slots) return 0;
    t->party[m].supply_pts -= TOB_SUPPLIES[supply_idx].cost;
    w_give(w, agent, TOB_SUPPLIES[supply_idx].obj, 1);
    return 1;
}

/* ---- Authentic Monumental Reward Vault Loot Table ---- */

static inline uint16_t tob_roll_purple_obj(uint64_t r) {
    /* Authentic OSRS ToB unique weights (sum = 19):
       Avernic hilt 8, Justiciar x3 = 2 each, Ghrazi rapier 2, Sanguinesti staff 2, Scythe of vitur 1. */
    int v = (int)world_rng_below(r, 19);
    if (v < 8)  return TOB_OBJ_AVERNIC_HILT;
    if (v < 10) return TOB_OBJ_JUSTICIAR_FACE;
    if (v < 12) return TOB_OBJ_JUSTICIAR_CHEST;
    if (v < 14) return TOB_OBJ_JUSTICIAR_LEGS;
    if (v < 16) return TOB_OBJ_GHRAZI_RAPIER;
    if (v < 18) return TOB_OBJ_SANGUINESTI;
    return TOB_OBJ_SCYTHE_UNCHARGED;
}

static inline void tob_roll_standard_drop(World* w, uint16_t* out_obj, uint32_t* out_qty) {
    static const struct { uint16_t obj; uint16_t lo, hi; } STD[12] = {
        {TOB_OBJ_VIAL_OF_BLOOD, 50, 60},
        {TOB_OBJ_BLOOD_RUNE, 500, 600},
        {TOB_OBJ_DEATH_RUNE, 500, 600},
        {TOB_OBJ_COAL, 500, 600},
        {TOB_OBJ_GOLD_ORE, 300, 360},
        {TOB_OBJ_ADAMANTITE_ORE, 130, 156},
        {TOB_OBJ_RUNITE_ORE, 60, 72},
        {TOB_OBJ_BATTLESTAFF, 15, 18},
        {TOB_OBJ_RUNE_PLATEBODY, 4, 4},
        {TOB_OBJ_RANARR_SEED, 8, 12},
        {TOB_OBJ_SNAPDRAGON_SEED, 8, 12},
        {TOB_OBJ_TORSTOL_SEED, 8, 12},
    };
    int k = tob_rand(w, 12);
    *out_obj = STD[k].obj;
    *out_qty = (uint32_t)(STD[k].lo + tob_rand(w, (int)STD[k].hi - (int)STD[k].lo + 1));
}

/* Pure deterministic purple chance in basis points (10000 = 100%). Base deathless = 1/9.1 = 1099 bps. */
static inline int tob_purple_chance_bps(int total_points, int max_points) {
    if (total_points <= 0 || max_points <= 0) return 0;
    int bps = (int)((int64_t)1099 * total_points / max_points);
    return tob_clamp(bps, 0, 1099);
}

static inline void tob_roll_vault_loot(World* w) {
    WorldTob* t = w->tob;
    if (t->loot_rolled) return;
    t->loot_rolled = 1;
    t->purple_winner = TOB_NO_SLOT;

    int total_pts = 0;
    int max_pts = 18 * t->party_n + 14;
    for (int m = 0; m < t->party_n; m++) {
        int32_t p = t->party[m].points - 4 * (int32_t)t->party[m].deaths;
        t->party[m].points = p > 0 ? p : 0;
        total_pts += t->party[m].points;
    }

    int bps = tob_purple_chance_bps(total_pts, max_pts);
    if (total_pts > 0 && tob_rand(w, 10000) < bps) {
        int pick = tob_rand(w, total_pts), acc = 0, winner = 0;
        for (int m = 0; m < t->party_n; m++) {
            acc += t->party[m].points;
            if (pick < acc) { winner = m; break; }
        }
        t->purple_winner = (uint8_t)winner;
        TobMember* pm = &t->party[winner];
        pm->received_unique = 1;
        uint64_t r = world_rng(w->seed, w->tick, ++t->rng_seq, TOB_RNG_BASE);
        pm->loot_obj[pm->loot_n] = tob_roll_purple_obj(r);
        pm->loot_qty[pm->loot_n++] = 1;
    }

    /* Non-purple players get 3 standard rolls; surviving points scale 1/650 Lil' Zik pet roll */
    for (int m = 0; m < t->party_n; m++) {
        TobMember* pm = &t->party[m];
        if (!pm->received_unique) {
            for (int r = 0; r < 3 && pm->loot_n < TOB_LOOT_SLOTS; r++) {
                uint16_t obj = 0;
                uint32_t qty = 0;
                tob_roll_standard_drop(w, &obj, &qty);
                pm->loot_obj[pm->loot_n] = obj;
                pm->loot_qty[pm->loot_n++] = qty;
            }
        }
        if (pm->points > 0 && total_pts > 0 && max_pts > 0 &&
            tob_rand(w, 650 * max_pts) < total_pts && pm->loot_n < TOB_LOOT_SLOTS) {
            pm->received_pet = 1;
            pm->loot_obj[pm->loot_n] = TOB_OBJ_LIL_ZIK;
            pm->loot_qty[pm->loot_n++] = 1;
        }
    }
}

/* ---- World Combat Bridge Hooks ---- */

static inline const OsrsNpcCombat* world_tob_npc_combat(const World* w, uint32_t i) {
    const WorldTobNpc* tn = tob_npc_of_c(w, i);
    return &tn->combat;
}

static inline int world_tob_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    const WorldTob* t = w->tob;
    int m = tob_member_idx(t, agent);
    if (m < 0 || t->party[m].dead) return 0;
    const WorldTobNpc* tn = tob_npc_of_c(w, i);
    return tn && tn->active && tn->attackable && !tn->untargetable;
}

static inline uint8_t world_tob_npc_attack_op(const World* w, uint32_t i) {
    const WorldTobNpc* tn = tob_npc_of_c(w, i);
    return tn && tn->active && tn->attackable && !tn->untargetable ? 2u : 0u;
}

static inline int world_tob_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit) {
    WorldTob* t = w->tob;
    WorldTobNpc* tn = tob_npc_of(w, i);
    if (!tn || !tn->active) return 0;
    WorldAgent* a = &w->agents[agent];

    /* Bloat awake damage reduction (takes full damage only while sleeping!) */
    if (tn->room == TOB_BLOAT && tn->role == 1 && !t->bloat.sleeping) {
        return damage / 2;
    }

    /* Nylocas wave strict style immunity + Vasilias boss style reflection */
    if (tn->room == TOB_NYLOCAS) {
        uint8_t req = tob_nylo_style_of_id(tn->npc_id);
        if (tn->role == 2) {
            if (style != req) return 0;
            return damage > 0 ? damage : (max_hit > 0 ? 1 : 0);
        }
        if (tn->role == 1 && style != req) {
            int refl = damage > 0 ? damage : 15;
            world_boss_heal_npc(w, i, refl, tn->max_hp);
            world_boss_damage_agent(w, agent, refl, i, 1);
            t->nylo.reflect_hits++;
            return 0;
        }
    }

    /* Xarpus P3 Screech: attacking from the quadrant Xarpus is staring at triggers lethal retaliation! */
    if (tn->room == TOB_XARPUS && tn->role == 1 && t->xarpus.phase == 3) {
        if (tob_xarpus_quadrant(a->p.x, a->p.y) == t->xarpus.stare_quad) {
            world_boss_damage_agent(w, agent, 50 + tob_rand(w, 16), i, 1);
            t->xarpus.screech_counters++;
        }
    }

    /* Verzik P1 shield: non-Dawnbringer capped at 10 (melee) / 3 (ranged/magic); Dawnbringer bypasses & Pulsate spec hits 75..150! */
    if (tn->room == TOB_VERZIK && tn->role == 1 && t->verzik.phase == 1) {
        uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
        if (wpn == TOB_OBJ_DAWNBRINGER) {
            if (a->c.spec_obj == TOB_OBJ_DAWNBRINGER && a->p.special_energy >= 35) {
                a->p.special_energy -= 35;
                a->c.spec_obj = OSRS_OBJ_NONE;
                t->verzik.dawnbringer_specs++;
                return 75 + tob_rand(w, 76);
            }
            return damage > 0 ? damage : 15 + tob_rand(w, 21);
        }
        int cap = style == ATTACK_STYLE_MELEE ? 10 : 3;
        return damage > cap ? cap : damage;
    }

    /* Verzik webs die immediately on hit */
    if (tn->room == TOB_VERZIK && tn->role == 8) return 10;

    return damage;
}

static inline void world_tob_land_hit(World* w, uint32_t agent, uint32_t i, int damage, uint8_t freeze, uint8_t poison) {
    WorldTob* t = w->tob;
    WorldTobNpc* tn = tob_npc_of(w, i);
    if (!tn || !tn->active) return;
    WorldNpcCombat* nc = &w->combat.npc[i];

    /* Ice freeze works on Maiden Nylocas Matomenos crabs! */
    if (tn->room == TOB_MAIDEN && tn->role == 2 && freeze > 0)
        tn->freeze_until = w->tick + freeze;

    /* Poisoned/venomed hit instantly destroys Verzik P2 Athanatos purple healer! */
    if (tn->room == TOB_VERZIK && tn->role == 5) {
        int sev = 0;
        if (poison > 0 || world_toxin_weapon(&w->agents[agent], &sev) != WORLD_CHARGE_TOXIN_NONE || world_toxin_helm(&w->agents[agent]))
            damage = nc->hp;
    }

    int dealt = damage < (int)nc->hp ? damage : (int)nc->hp;
    if (dealt < 0) dealt = 0;
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
    nc->hp = (uint16_t)((int)nc->hp - dealt);
    if (dealt > 0) world_npc_damaged_set(w, i);
    int m = tob_member_idx(t, agent);
    if (m >= 0) t->party[m].room_dmg += dealt;

    if (nc->hp > 0) return;

    /* Handle NPC death */
    if (tn->room == TOB_MAIDEN) {
        if (tn->role == 1) {
            tob_despawn_room_npcs(w, TOB_MAIDEN);
            tob_clear_room_hazards(t, TOB_MAIDEN);
            tob_complete_room(w, TOB_MAIDEN);
        } else {
            if (tn->role == 3 && t->maiden.blood_spawns > 0) t->maiden.blood_spawns--;
            tob_despawn_slot(w, (uint8_t)(tn - t->npcs));
        }
        return;
    }
    if (tn->room == TOB_BLOAT && tn->role == 1) {
        tob_despawn_room_npcs(w, TOB_BLOAT);
        tob_clear_room_hazards(t, TOB_BLOAT);
        if (!t->supply_chest1_src)
            t->supply_chest1_src = world_boss_loc_track_add(w, &t->locs, TOB_LOC_REWARD_CHEST, 3274, 4449, 0, 10, 0);
        tob_complete_room(w, TOB_BLOAT);
        return;
    }
    if (tn->room == TOB_NYLOCAS) {
        if (tn->role == 1) {
            tob_despawn_room_npcs(w, TOB_NYLOCAS);
            tob_complete_room(w, TOB_NYLOCAS);
        } else if (tn->role == 2) {
            /* Big Nylocas splits into 2 smalls on death! */
            int big = tn->aux;
            WorldNpc ncopy = w->npcs[tn->world_idx];
            uint8_t slot = (uint8_t)(tn - t->npcs);
            tob_despawn_slot(w, slot);
            if (big) {
                static const uint16_t SIDS[3] = {TOB_NPC_NYLO_MELEE, TOB_NPC_NYLO_RANGED, TOB_NPC_NYLO_MAGIC};
                for (int k = 0; k < 2; k++) {
                    uint8_t sl = tob_spawn_npc(w, TOB_NYLOCAS, 2, SIDS[tob_rand(w, 3)], ncopy.x, ncopy.y, &TOB_STAT_NYLO_SMALL, 1, 0);
                    t->npcs[sl].next_tick = w->tick + 3;
                }
            }
        }
        return;
    }
    if (tn->room == TOB_SOTETSEG && tn->role == 1) {
        tob_sote_end_maze(w);
        tob_despawn_room_npcs(w, TOB_SOTETSEG);
        tob_complete_room(w, TOB_SOTETSEG);
        return;
    }
    if (tn->room == TOB_XARPUS && tn->role == 1) {
        tob_despawn_room_npcs(w, TOB_XARPUS);
        tob_complete_room(w, TOB_XARPUS);
        return;
    }
    if (tn->room == TOB_VERZIK) {
        if (tn->role == 1) {
            if (t->verzik.phase == 1) { tob_verzik_begin_p2(w); return; }
            if (t->verzik.phase == 2) { tob_verzik_begin_p3(w); return; }
            if (t->verzik.phase == 3) {
                tob_despawn_room_npcs(w, TOB_VERZIK);
                tob_clear_room_hazards(t, TOB_VERZIK);
                world_boss_tile_block_clear(w, &t->blocks, TOB_VERZIK);
                t->verzik.exit_door_src = world_boss_loc_track_add(w, &t->locs, TOB_LOC_XARPUS_EXIT, 3168, 4322, 0, 10, 0);
                tob_complete_room(w, TOB_VERZIK);
                return;
            }
        }
        if (tn->role == 8) {
            WorldNpc* wn = &w->npcs[tn->world_idx];
            for (int k = 0; k < t->party_n; k++) {
                WorldAgent* pa = &w->agents[t->party[k].agent];
                if (pa->p.x == wn->x && pa->p.y == wn->y && pa->plane == wn->plane) {
                    t->party[k].root_until = 0;
                    pa->frozen_until = 0;
                    pa->c.q->freezer = 0;
                }
            }
        }
        tob_despawn_slot(w, (uint8_t)(tn - t->npcs));
    }
}

static inline void world_tob_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage) {
    WorldTob* t = w->tob;
    WorldTobNpc* tn = tob_npc_of(w, source);
    if (!tn || !tn->active) return;
    /* Sotetseg unprayed orb disables protection prayers for 5 ticks! */
    if (tn->room == TOB_SOTETSEG && tn->role == 1 && damage > 0) {
        int m = tob_member_idx(t, agent);
        if (m >= 0) {
            t->party[m].prayer_disable_until = w->tick + 5;
            uint32_t prot = (1u << OSRS_PRAYER_PROTECT_FROM_MELEE) |
                            (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES) |
                            (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
            WorldAgent* a = &w->agents[agent];
            world_prayers_set(a, a->c.prayers & ~prot);
            a->c.prayers_on &= ~prot;
        }
    }
}

/* ============================================================================
   RAID LIFECYCLE, DEATH/SPECTATE/WIPE, MOVEMENT, DISPATCH & HASH
   ============================================================================ */

static inline void tob_revive_party(World* w, int room) {
    WorldTob* t = w->tob;
    for (int m = 0; m < t->party_n; m++) {
        uint32_t ag = t->party[m].agent;
        WorldAgent* a = &w->agents[ag];
        if (t->party[m].dead || a->c.life != WORLD_LIFE_ALIVE) {
            t->party[m].dead = 0;
            a->c.life = WORLD_LIFE_ALIVE;
            a->delay_state = WORLD_DELAY_NONE;
            world_agent_place(w, ag, (uint32_t)TOB_ROOMS[room].fight_x, (uint32_t)TOB_ROOMS[room].fight_y, TOB_ROOMS[room].plane);
        }
        a->p.current[OSRS_SKILL_HITPOINTS] = a->p.base[OSRS_SKILL_HITPOINTS];
        a->p.current[OSRS_SKILL_PRAYER] = a->p.base[OSRS_SKILL_PRAYER];
        a->p.run_energy = 10000;
        a->p.special_energy = 100;
        a->c.toxin = a->c.toxin_level = 0;
        a->frozen_until = 0;
        a->c.q->freezer = 0;
        t->party[m].stun_until = t->party[m].prayer_disable_until = t->party[m].root_until = 0;
    }
}

static inline void tob_enter_room(World* w, int room) {
    WorldTob* t = w->tob;
    t->current_room = (uint8_t)room;
    if (t->room_flags[room] & TOB_ROOM_ENTERED) return;
    t->room_flags[room] |= TOB_ROOM_ENTERED;
    switch (room) {
        case TOB_MAIDEN:   tob_maiden_enter(w); break;
        case TOB_BLOAT:    tob_bloat_enter(w); break;
        case TOB_NYLOCAS:  tob_nylo_enter(w); break;
        case TOB_SOTETSEG: tob_sote_enter(w); break;
        case TOB_XARPUS:   tob_xarpus_enter(w); break;
        case TOB_VERZIK:   tob_verzik_enter(w); break;
        case TOB_VAULT:    tob_roll_vault_loot(w); break;
        default: break;
    }
}

static inline void tob_start_room(World* w, int room) {
    WorldTob* t = w->tob;
    if (t->room_flags[room] & (TOB_ROOM_STARTED | TOB_ROOM_COMPLETE)) return;
    t->room_flags[room] |= TOB_ROOM_STARTED;
    t->room_started_tick[room] = w->tick;
    for (int m = 0; m < t->party_n; m++) t->party[m].room_dmg = 0;
    switch (room) {
        case TOB_MAIDEN:   tob_maiden_start(w); break;
        case TOB_BLOAT:    tob_bloat_start(w); break;
        case TOB_NYLOCAS:  tob_nylo_start(w); break;
        case TOB_SOTETSEG: tob_sote_start(w); break;
        case TOB_XARPUS:   tob_xarpus_start(w); break;
        case TOB_VERZIK:   tob_verzik_start_p1(w); break;
        default: break;
    }
}

static inline void tob_complete_room(World* w, int room) {
    WorldTob* t = w->tob;
    if (t->room_flags[room] & TOB_ROOM_COMPLETE) return;
    t->room_flags[room] |= TOB_ROOM_COMPLETE;
    t->rooms_cleared++;

    static const int8_t MVP_BONUS[6] = {2, 2, 1, 1, 2, 6};
    int mvp = 0;
    for (int m = 1; m < t->party_n; m++)
        if (t->party[m].room_dmg > t->party[mvp].room_dmg) mvp = m;

    for (int m = 0; m < t->party_n; m++) {
        if (t->party[m].dead) continue;
        t->party[m].points += 3;
        t->party[m].supply_pts += 30;
    }
    if (room < 6) {
        t->party[mvp].points += MVP_BONUS[room];
        t->party[mvp].supply_pts += 10;
    }
    tob_revive_party(w, room);
}

static inline void tob_land_party(World* w, int room) {
    WorldTob* t = w->tob;
    tob_enter_room(w, room);
    for (int m = 0; m < t->party_n; m++) {
        world_agent_place(w, t->party[m].agent, (uint32_t)TOB_ROOMS[room].land_x,
                          (uint32_t)TOB_ROOMS[room].land_y, TOB_ROOMS[room].plane);
    }
}

/* Detach before death processing, but keep the party available until retrieval is settled. */
static inline WorldTob* tob_detach(World* w) {
    WorldTob* t = w->tob;
    if (!t) return NULL;
    tob_despawn_room_npcs(w, -1);
    world_boss_tile_block_clear(w, &t->blocks, -1);
    world_boss_loc_track_revert(w, &t->locs);
    for (int m = 0; m < t->party_n; m++) {
        uint32_t ag = t->party[m].agent;
        tob_strip_dawnbringer(w, ag);
        world_agent_place(w, ag, TOB_LOBBY_EXIT_X, TOB_LOBBY_EXIT_Y, 0);
        w->agents[ag].p.current[OSRS_SKILL_HITPOINTS] = w->agents[ag].p.base[OSRS_SKILL_HITPOINTS];
        w->agents[ag].p.current[OSRS_SKILL_PRAYER] = w->agents[ag].p.base[OSRS_SKILL_PRAYER];
        w->agents[ag].c.life = WORLD_LIFE_ALIVE;
    }
    w->tob = NULL;
    return t;
}

static inline void tob_teardown(World* w) {
    free(tob_detach(w));
}

static inline void tob_full_wipe(World* w) {
    WorldTob* t = tob_detach(w);
    if (!t) return;
    for (int m = 0; m < t->party_n; m++) {
        uint32_t ag = t->party[m].agent;
        world_retrieval_store(w, ag, WORLD_RETRIEVAL_TOB, TOB_WIPE_RETRIEVAL_FEE_GP);
        world_boss_safe_death_reset(w, ag, TOB_LOBBY_EXIT_X, TOB_LOBBY_EXIT_Y, 0);
    }
    free(t);
}

static inline void tob_remove_member(World* w, int m, int teleport_exit) {
    WorldTob* t = w->tob;
    uint32_t agent = t->party[m].agent;
    tob_strip_dawnbringer(w, agent);
    if (teleport_exit) world_agent_place(w, agent, TOB_LOBBY_EXIT_X, TOB_LOBBY_EXIT_Y, 0);
    uint8_t last = --t->party_n;
    t->party[m] = t->party[last];
    if (t->purple_winner == (uint8_t)m) t->purple_winner = TOB_NO_SLOT;
    else if (t->purple_winner == last) t->purple_winner = (uint8_t)m;
    if (t->party_n == 0) tob_teardown(w);
}

static inline int world_tob_on_agent_death(World* w, uint32_t agent) {
    WorldTob* t = w->tob;
    if (!t) return 0;
    int m = tob_member_idx(t, agent);
    if (m < 0) return 0;
    WorldAgent* a = &w->agents[agent];
    if (tob_room_at(a->p.x, a->p.y, a->plane) < 0) {
        tob_remove_member(w, m, 0);
        return 0;
    }
    t->party[m].deaths++;
    t->party[m].dead = 1;

    int alive = 0;
    for (int k = 0; k < t->party_n; k++) if (!t->party[k].dead) alive++;
    if (alive > 0) {
        /* Place dead teammate in spectator cage until room clear */
        int room = t->current_room;
        return world_boss_safe_death_reset(w, agent, (uint16_t)TOB_ROOMS[room].cage_x,
                                           (uint16_t)TOB_ROOMS[room].cage_y, TOB_ROOMS[room].plane);
    }
    /* Full party wipe: unsafe death with 100,000 gp Ver Sinhaza chest retrieval fee */
    tob_full_wipe(w);
    return 1;
}

static inline void tob_enter_lobby(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (osrs_quest_status(a->quest, OSRS_QUEST_PRIESTINPERIL) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    if (!w->tob) {
        w->tob = tob_alloc(w);
        w->tob->in_raid = 1;
        w->tob->purple_winner = TOB_NO_SLOT;
        w->tob->timer_start = w->tick;
    }
    WorldTob* t = w->tob;
    if (tob_member_idx(t, agent) < 0) {
        if (t->started || t->party_n >= TOB_MAX_PARTY) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
        t->party[t->party_n++].agent = (uint16_t)agent;
    }
    a->p.run_energy = 10000;
    world_agent_place(w, agent, (uint32_t)TOB_ROOMS[TOB_MAIDEN].land_x, (uint32_t)TOB_ROOMS[TOB_MAIDEN].land_y, 0);
    tob_enter_room(w, TOB_MAIDEN);
}

static inline void world_tob_moved(World* w, uint32_t agent, int x0, int y0) {
    (void)x0;
    (void)y0;
    WorldTob* t = w->tob;
    int m = tob_member_idx(t, agent);
    if (m < 0 || t->party[m].dead) return;
    if (t->current_room == TOB_SOTETSEG) tob_sote_moved(w, agent);
}

static inline uint16_t world_tob_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC && t->op == 1) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == TOB_LOC_ENTRANCE || cid == TOB_LOC_NOTICE_BOARD || cid == TOB_LOC_GRAVESTONE)
            return WORLD_SCRIPT_TOB;
    }
    if (__builtin_expect(w->tob == NULL, 1)) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == TOB_LOC_BARRIER || cid == TOB_LOC_WALKWAY_EXIT || cid == TOB_LOC_XARPUS_EXIT ||
            cid == TOB_LOC_SKELETON_WEAPON || cid == TOB_LOC_SHADOW_EXIT || cid == TOB_LOC_REWARD_CHEST ||
            cid == TOB_LOC_VAULT_CRYSTAL) {
            if (t->tile == OSRS_QUEST_ANY_TILE ||
                tob_room_at((int)osrs_world_tile_x(t->tile), (int)osrs_world_tile_y(t->tile), osrs_world_tile_plane(t->tile)) >= 0)
                return WORLD_SCRIPT_TOB;
        }
    } else if (t->kind == WORLD_TARGET_NPC && world_tob_owns_npc(w, t->handle)) {
        const WorldTobNpc* tn = tob_npc_of_c(w, t->handle);
        if (tn->npc_id == TOB_NPC_VERZIK_INIT && t->op == 1) return WORLD_SCRIPT_TOB;
    }
    return WORLD_SCRIPT_NONE;
}

static inline void world_tob_script(World* w, uint32_t agent, const WorldTarget* t) {
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == TOB_LOC_GRAVESTONE && t->op == 1) {
            world_retrieval_reclaim(w, agent, WORLD_RETRIEVAL_TOB);
            return;
        }
        if (cid == TOB_LOC_ENTRANCE || cid == TOB_LOC_NOTICE_BOARD) {
            tob_enter_lobby(w, agent);
            return;
        }
    }
    WorldTob* r = w->tob;
    if (!r) return;
    int m = tob_member_idx(r, agent);
    if (m < 0) return;

    if (t->kind == WORLD_TARGET_NPC && world_tob_owns_npc(w, t->handle)) {
        WorldTobNpc* tn = tob_npc_of(w, t->handle);
        if (tn->npc_id == TOB_NPC_VERZIK_INIT) { tob_start_room(w, TOB_VERZIK); return; }
        return;
    }

    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    int lx = (int)osrs_world_tile_x(t->tile), ly = (int)osrs_world_tile_y(t->tile);
    uint32_t lp = osrs_world_tile_plane(t->tile);
    int room = tob_room_at(lx, ly, lp);

    /* Room Barriers (32755) */
    if (cid == TOB_LOC_BARRIER && room >= 0) {
        if (room == TOB_BLOAT && lx == 3287) {
            /* Bloat west exit barrier -> west vestibule with Supply Chest 1 */
            if (!(r->room_flags[TOB_BLOAT] & TOB_ROOM_COMPLETE)) return;
            for (int k = 0; k < r->party_n; k++) world_agent_place(w, r->party[k].agent, 3275, 4447, 0);
            return;
        }
        if (room == TOB_XARPUS && ly == 4395) {
            /* Xarpus north exit barrier -> Dawnbringer skeleton vestibule */
            if (!(r->room_flags[TOB_XARPUS] & TOB_ROOM_COMPLETE)) return;
            for (int k = 0; k < r->party_n; k++) world_agent_place(w, r->party[k].agent, 3170, 4397, 1);
            return;
        }
        if (r->room_flags[room] & TOB_ROOM_STARTED) return;
        r->started = 1;
        /* Rescale Maiden HP if additional party members joined before starting */
        if (room == TOB_MAIDEN && r->npcs[r->maiden.boss_slot].active) {
            WorldTobNpc* mb = &r->npcs[r->maiden.boss_slot];
            mb->max_hp = (uint16_t)tob_scale_hp(r, TOB_STAT_MAIDEN.hp);
            w->combat.npc[mb->world_idx].hp = mb->max_hp;
        }
        for (int k = 0; k < r->party_n; k++)
            world_agent_place(w, r->party[k].agent, (uint32_t)TOB_ROOMS[room].fight_x,
                              (uint32_t)TOB_ROOMS[room].fight_y, TOB_ROOMS[room].plane);
        tob_start_room(w, room);
        return;
    }

    /* Rooms follow raid order. Walkways (33113) give way to doors (32751) at Xarpus. */
    if ((cid == TOB_LOC_WALKWAY_EXIT && room >= TOB_MAIDEN && room <= TOB_SOTETSEG) ||
        (cid == TOB_LOC_XARPUS_EXIT && (room == TOB_XARPUS || room == TOB_VERZIK))) {
        if (r->room_flags[room] & TOB_ROOM_COMPLETE) tob_land_party(w, room + 1);
        return;
    }

    /* Sotetseg Shadow Realm exit portal (33037) */
    if (cid == TOB_LOC_SHADOW_EXIT && room == TOB_SOTETSEG) {
        tob_sote_end_maze(w);
        return;
    }

    /* Dawnbringer Skeleton (32741) in Xarpus north vestibule */
    if (cid == TOB_LOC_SKELETON_WEAPON && room == TOB_XARPUS) {
        if (!r->dawnbringer_taken) {
            r->dawnbringer_taken = 1;
            w_give(w, agent, TOB_OBJ_DAWNBRINGER, 1);
        }
        return;
    }

    /* Supply Chests (Bloat west vestibule & Xarpus south vestibule) OR Monumental Reward Vault Chests (33016) */
    if (cid == TOB_LOC_REWARD_CHEST) {
        if (room == TOB_BLOAT || room == TOB_XARPUS) {
            world_tob_buy_supply(w, agent, 0); /* Saradomin brew (4) */
            world_tob_buy_supply(w, agent, 1); /* Super restore (4) */
            world_tob_buy_supply(w, agent, 2); /* Stamina potion (4) */
            world_tob_buy_supply(w, agent, 4); /* Manta ray */
            return;
        }
        if (room == TOB_VAULT) {
            TobMember* pm = &r->party[m];
            if (pm->looted) return;
            pm->looted = 1;
            for (int k = 0; k < pm->loot_n; k++) w_give(w, agent, pm->loot_obj[k], pm->loot_qty[k]);
            return;
        }
    }

    /* Monumental Treasure Vault Teleport Crystal (32996) -> cleanly finish raid */
    if (cid == TOB_LOC_VAULT_CRYSTAL && room == TOB_VAULT) {
        tob_teardown(w);
        return;
    }
}

static inline void world_tob_tick(World* w) {
    WorldTob* t = w->tob;
    if (!t || !t->in_raid) return;
    uint32_t prot = (1u << OSRS_PRAYER_PROTECT_FROM_MELEE) |
                    (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES) |
                    (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
    for (int m = 0; m < t->party_n; m++) {
        if (t->party[m].dead) continue;
        WorldAgent* a = &w->agents[t->party[m].agent];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) continue;
        if (w->tick < t->party[m].stun_until) {
            a->ix.kind = WORLD_TARGET_NONE;
            a->route_n = a->route_i = 0;
        }
        if (w->tick < t->party[m].prayer_disable_until) {
            if ((a->c.prayers | a->c.prayers_on) & prot) {
                world_prayers_set(a, a->c.prayers & ~prot);
                a->c.prayers_on &= ~prot;
            }
        }
    }
    uint8_t flags = t->room_flags[t->current_room];
    if ((flags & TOB_ROOM_STARTED) && !(flags & TOB_ROOM_COMPLETE)) {
        switch (t->current_room) {
            case TOB_MAIDEN:   tob_maiden_tick(w); break;
            case TOB_BLOAT:    tob_bloat_tick(w); break;
            case TOB_NYLOCAS:  tob_nylo_tick(w); break;
            case TOB_SOTETSEG: tob_sote_tick(w); break;
            case TOB_XARPUS:   tob_xarpus_tick(w); break;
            case TOB_VERZIK:   tob_verzik_tick(w); break;
            default: break;
        }
    }
    if (w->tob) tob_tick_hazards(w);
}

static inline void world_tob_agent_logout(World* w, uint32_t agent) {
    WorldTob* t = w->tob;
    if (!t) return;
    int m = tob_member_idx(t, agent);
    if (m >= 0) tob_remove_member(w, m, 1);
}

static inline uint64_t world_tob_hash(const World* w, uint64_t h) {
    return osrs_world_fnv(h, w->tob, sizeof(WorldTob) + w->tob->owned_cap);
}
