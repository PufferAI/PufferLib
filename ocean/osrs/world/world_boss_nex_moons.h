#ifndef OSRS_WORLD_BOSS_NEX_MOONS_H
#define OSRS_WORLD_BOSS_NEX_MOONS_H

#include "ocean/osrs/world/world_boss_common.h"

/* Nex (God Wars Ancient Prison, multi-agent world boss) and Perilous Moons
   (Blood Moon, Blue Moon, Eclipse Moon + Lunar Chest).
   Allocated lazily on w->nex_moons only when an agent enters or interacts;
   zero memory or CPU overhead when inactive. */

enum {
    NM_MAX_NPCS = 32,
    NM_NO_SLOT = 0xFF,
    NM_RNG_BASE = 0x10900,

    /* Nex NPC cache IDs */
    NM_NPC_NEX = 11278,
    NM_NPC_NEX_SPAWNING = 11279,
    NM_NPC_NEX_SOULSPLIT = 11280,
    NM_NPC_NEX_DEFLECT = 11281,
    NM_NPC_NEX_DYING = 11282,
    NM_NPC_FUMUS = 11283,
    NM_NPC_UMBRA = 11284,
    NM_NPC_CRUOR = 11285,
    NM_NPC_GLACIES = 11286,
    NM_NPC_ZAROS_WARRIOR = 11290,
    NM_NPC_ZAROS_RANGER = 11291,
    NM_NPC_ZAROS_MAGE = 11292,
    NM_NPC_ZAROS_REAVER = 11293,
    NM_NPC_BLOOD_REAVER = 11294,
    NM_NPC_STALAGMITE = 11299,

    /* Nex loc cache IDs */
    NM_LOC_NEX_INNER_DOOR = 42934,
    NM_LOC_NEX_BARRIER_FIRST = 42937,
    NM_LOC_NEX_BARRIER_LAST = 42940,
    NM_LOC_NEX_BARRIER_MULTI = 42967,
    NM_LOC_NEX_ALTAR = 42965,
    NM_LOC_NEX_RETRIEVAL = 42854,

    /* Nex arena geometry (plane 0, verified on world-ld4.bin) */
    NM_NEX_X0 = 2910,
    NM_NEX_X1 = 2938,
    NM_NEX_Y0 = 5190,
    NM_NEX_Y1 = 5216,
    NM_NEX_ENTRY_X = 2910,
    NM_NEX_ENTRY_Y = 5203,
    NM_NEX_EXIT_X = 2908,
    NM_NEX_EXIT_Y = 5203,
    NM_NEX_SPAWN_X = 2924,
    NM_NEX_SPAWN_Y = 5202,
    NM_NEX_KC_REQ = 40,
    NM_NEX_MAX_HP = 3400,
    NM_NEX_MAGE_HP = 500,
    NM_NEX_REAVER_HP = 150,
    NM_NEX_STALAGMITE_HP = 15,
    NM_NEX_ALTAR_CD = 1000,
    NM_NEX_RESPAWN_TICKS = 40,
    NM_NEX_WRATH_TICKS = 4,

    /* Ancient ceremonial robes (bypass 40 KC) */
    NM_OBJ_CEREM_TOP = 26221,
    NM_OBJ_CEREM_LEGS = 26223,
    NM_OBJ_CEREM_MASK = 26225,
    NM_OBJ_CEREM_GLOVES = 26227,
    NM_OBJ_CEREM_BOOTS = 26229,

    /* Nex unique & signature drops */
    NM_OBJ_BIG_BONES = 532,
    NM_OBJ_TORVA_HELM_DMG = 26376,
    NM_OBJ_TORVA_BODY_DMG = 26378,
    NM_OBJ_TORVA_LEGS_DMG = 26380,
    NM_OBJ_ZARYTE_VAMBS = 26235,
    NM_OBJ_NIHIL_HORN = 26372,
    NM_OBJ_ANCIENT_HILT = 26370,
    NM_OBJ_NIHIL_SHARD = 26231,
    NM_OBJ_NEXLING = 26348,

    /* Perilous Moons NPCs & locs */
    NM_NPC_BLOOD_MOON = 13011,
    NM_NPC_ECLIPSE_MOON = 13012,
    NM_NPC_BLUE_MOON = 13013,
    NM_NPC_ECLIPSE_CLONE = 13019,
    NM_NPC_MOON_SHIELD = 13020,
    NM_NPC_BLOOD_JAGUAR = 13021,
    NM_NPC_FROZEN_WEAPONS = 13025,

    NM_LOC_MOON_BLOOD_STATUE = 51372,
    NM_LOC_MOON_BLUE_STATUE = 51373,
    NM_LOC_MOON_ECLIPSE_STATUE = 51374,
    NM_LOC_MOON_ESCAPE_1 = 53003,
    NM_LOC_MOON_ESCAPE_2 = 53004,
    NM_LOC_LUNAR_CHEST_CLOSED = 51346,
    NM_LOC_LUNAR_CHEST_OPEN = 51347,

    NM_MOON_MAX_HP = 500,
    NM_MOON_RESPAWN_TICKS = 15,
};

typedef enum {
    NM_ROLE_NONE = 0,
    NM_ROLE_NEX_BOSS,
    NM_ROLE_NEX_MAGE,
    NM_ROLE_NEX_REAVER,
    NM_ROLE_NEX_STALAGMITE,
    NM_ROLE_MOON_BOSS,
    NM_ROLE_MOON_JAGUAR,
    NM_ROLE_MOON_ICICLE,
    NM_ROLE_MOON_CLONE,
    NM_ROLE_MOON_SHIELD,
} NmNpcRole;

typedef enum {
    NM_NEX_SMOKE = 0,
    NM_NEX_SHADOW = 1,
    NM_NEX_BLOOD = 2,
    NM_NEX_ICE = 3,
    NM_NEX_ZAROS = 4,
    NM_NEX_WRATH = 5,
    NM_NEX_RESPAWN = 6,
} NmNexPhase;

typedef enum {
    NM_NEX_OH_NONE = 0,
    NM_NEX_OH_SOULSPLIT = 1,
    NM_NEX_OH_DEFLECT_MELEE = 2,
} NmNexOverhead;

typedef enum {
    NM_MOON_BLOOD = 0,
    NM_MOON_BLUE = 1,
    NM_MOON_ECLIPSE = 2,
    NM_MOON_COUNT = 3,
} NmMoonId;

typedef enum {
    NM_MOON_NORMAL = 0,
    NM_MOON_SP1 = 1, /* Blood Rain / Weapon Freeze / Clone Parry */
    NM_MOON_SP2 = 2, /* Blood Jaguars / Frost Storm Braziers / Searing Sun Orb */
    NM_MOON_RESPAWN = 3,
} NmMoonPhase;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id, max_hp;
    uint8_t role, sub_idx, attackable, active;
    OsrsNpcCombat stats;
} NmNpc;

typedef struct {
    uint8_t active, phase, mage_vuln, mage_dead;
    uint8_t overhead, overhead_attacks, attack_count, special_toggle;
    uint8_t boss_slot, mage_slot[4], reaver_slot[3], stalagmite_slot;
    uint8_t dash_active, dash_dir, smash_n, sac_active;
    uint8_t contain_active, prison_active, pad0, pad1;
    uint32_t action_clock, respawn_tick, wrath_tick, shadow_drain_tick;
    uint32_t mage_clock[4], reaver_clock[3];
    uint32_t dash_tick, smash_tick, siphon_end_tick, sac_tick, contain_tick, prison_tick;
    uint32_t sac_agent, prison_agent;
    uint16_t dash_x, dash_y, contain_x, contain_y, prison_x, prison_y;
    uint16_t smash_x[16], smash_y[16];
    uint32_t dmg[WORLD_MEGA_MAX_AGENTS];
    uint16_t zaros_kc[WORLD_MEGA_MAX_AGENTS];
    uint32_t altar_cd[WORLD_MEGA_MAX_AGENTS];
    uint32_t cough_until[WORLD_MEGA_MAX_AGENTS], cough_next[WORLD_MEGA_MAX_AGENTS];
    uint8_t in_nex[WORLD_MEGA_MAX_AGENTS];
    uint32_t kills, mvp_last, chokes, dashes, smashes, siphons, sacrifices;
    uint32_t containments, prisons, prisons_broken, wraths, uniques_dropped;
    uint32_t siphon_healed, soulsplit_healed, deflect_reflected, cough_spreads;
} NmNex;

typedef struct {
    uint8_t active, moon_id, phase, boss_is_static;
    uint8_t boss_slot, helper_slot, attack_count, next_special;
    uint8_t circle_idx, circle_attacks, pool_n, spike_n;
    uint8_t brazier_lit[2], clone_step, clone_dir;
    uint8_t clone_parried, shield_step, pad0, pad1;
    uint32_t boss_npc, action_clock, phase_end_tick, sub_tick, respawn_tick, jag_clock;
    uint32_t frozen_agent, frozen_vars, clone_agent;
    uint16_t frozen_weapon, circle_x, circle_y, jag_safe_x, jag_safe_y;
    uint16_t clone_x, clone_y, shield_x, shield_y;
    uint16_t pool_x[8], pool_y[8], spike_x[6], spike_y[6];
    uint16_t tornado_x[4], tornado_y[4];
    int8_t tornado_dx[4], tornado_dy[4];
    uint32_t kills, boss_healed, circle_hits, outside_hits;
    uint32_t jaguars_killed, icicles_shattered, braziers_cleared;
    uint32_t clones_parried, rays_reflected, rays_hit;
} NmMoon;

struct WorldNexMoons {
    NmNpc npcs[NM_MAX_NPCS];
    uint32_t static_moon_idx[NM_MOON_COUNT];
    NmNex nex;
    NmMoon moons[NM_MOON_COUNT];
    uint8_t in_moon[WORLD_MEGA_MAX_AGENTS];
    uint8_t moons_killed_mask[WORLD_MEGA_MAX_AGENTS];
    uint16_t moons_log_mask[WORLD_MEGA_MAX_AGENTS];
    uint8_t moon_chill[WORLD_MEGA_MAX_AGENTS];
    uint8_t moon_curse[WORLD_MEGA_MAX_AGENTS];
    uint8_t moon_chip[WORLD_MEGA_MAX_AGENTS];
    uint32_t moon_tick_cd[WORLD_MEGA_MAX_AGENTS];
    uint32_t moon_dmg[NM_MOON_COUNT][WORLD_MEGA_MAX_AGENTS];
    uint32_t lunar_chests_opened, lunar_uniques_dropped;
    uint32_t owned_cap;
    uint8_t owned_map[];
};

static const uint16_t NM_NEX_MAGE_NPC[4] = {NM_NPC_FUMUS, NM_NPC_UMBRA, NM_NPC_CRUOR, NM_NPC_GLACIES};
static const uint16_t NM_NEX_MAGE_POS[4][2] = {{2914, 5215}, {2936, 5215}, {2936, 5191}, {2914, 5191}};
static const uint16_t NM_NEX_PHASE_HP[4] = {2720, 2040, 1360, 680};

typedef struct {
    uint16_t npc_id, boss_x, boss_y, x0, y0, x1, y1, entry_x, entry_y, exit_x, exit_y;
    int8_t flat_armour;
} NmMoonArena;

static const NmMoonArena NM_MOON_ARENAS[NM_MOON_COUNT] = {
    {NM_NPC_BLOOD_MOON, 1392, 9632, 1381, 9622, 1407, 9642, 1404, 9632, 1413, 9632, -2},
    {NM_NPC_BLUE_MOON, 1440, 9680, 1429, 9668, 1453, 9691, 1440, 9668, 1440, 9658, -5},
    {NM_NPC_ECLIPSE_MOON, 1488, 9632, 1474, 9622, 1500, 9642, 1476, 9632, 1466, 9632, 6},
};

static const uint16_t NM_BLUE_BRAZIER[2][2] = {{1432, 9680}, {1450, 9680}};

static const uint16_t NM_LUNAR_UNIQUES[NM_MOON_COUNT][4] = {
    {29028, 29022, 29025, 28997}, /* Blood Moon helm, chestplate, tassets, Dual macuahuitl */
    {29019, 29013, 29016, 28988}, /* Blue Moon helm, chestplate, tassets, Blue Moon spear */
    {29010, 29004, 29007, 29000}, /* Eclipse Moon helm, chestplate, tassets, Eclipse atlatl */
};

static const OsrsNpcCombat NM_STATS_NEX = {
    .att_level = 315, .str_level = 200, .def_level = 260, .magic_level = 230, .ranged_level = 350,
    .att_bonus_melee = 200, .str_bonus_melee = 20, .att_bonus_magic = 100, .magic_damage_pct = 22,
    .att_bonus_ranged = 150, .str_bonus_ranged = 5,
    .def_stab = 40, .def_slash = 140, .def_crush = 60, .def_magic = 300,
    .def_light = 190, .def_standard = 190, .def_heavy = 150,
    .xp_bonus_tenths = 1000, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat NM_STATS_MAGE = {
    .att_level = 1, .str_level = 1, .def_level = 200, .magic_level = 200, .ranged_level = 1,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 25,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 25, .def_slash = 100, .def_crush = 100, .def_magic = 150,
    .def_light = 50, .def_standard = 50, .def_heavy = 50,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat NM_STATS_REAVER = {
    .att_level = 1, .str_level = 1, .def_level = 100, .magic_level = 190, .ranged_level = 1,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 20, .def_slash = 80, .def_crush = 120, .def_magic = 300,
    .def_light = 55, .def_standard = 55, .def_heavy = 55,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat NM_STATS_TRIVIAL = {
    .att_level = 1, .str_level = 1, .def_level = 1, .magic_level = 1, .ranged_level = 1,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = -50, .def_slash = -50, .def_crush = -50, .def_magic = -50,
    .def_light = -50, .def_standard = -50, .def_heavy = -50,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat NM_STATS_JAGUAR = {
    .att_level = 60, .str_level = 60, .def_level = 10, .magic_level = 1, .ranged_level = 1,
    .att_bonus_melee = 20, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 0, .def_slash = 0, .def_crush = 0, .def_magic = 0,
    .def_light = 0, .def_standard = 0, .def_heavy = 0,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

/* ---- lazy allocation & NPC ownership ---- */

__attribute__((cold, noinline)) static struct WorldNexMoons* nm_ensure(World* w) {
    if (w->nex_moons) return w->nex_moons;
    uint32_t oc = w->owned_cap ? w->owned_cap : WORLD_OWNED_NPCS;
    struct WorldNexMoons* nm = (struct WorldNexMoons*)calloc(1, sizeof(*nm) + oc);
    if (!nm) world_abort("world_nex_moons allocation failed");
    nm->owned_cap = oc;
    memset(nm->owned_map, NM_NO_SLOT, oc);
    nm->nex.boss_slot = NM_NO_SLOT;
    nm->nex.stalagmite_slot = NM_NO_SLOT;
    for (int i = 0; i < 4; i++) nm->nex.mage_slot[i] = NM_NO_SLOT;
    for (int i = 0; i < 3; i++) nm->nex.reaver_slot[i] = NM_NO_SLOT;
    nm->nex.mvp_last = WORLD_NO_AGENT;
    nm->nex.sac_agent = WORLD_NO_AGENT;
    nm->nex.prison_agent = WORLD_NO_AGENT;
    for (int m = 0; m < NM_MOON_COUNT; m++) {
        nm->static_moon_idx[m] = WORLD_NONE32;
        nm->moons[m].moon_id = (uint8_t)m;
        nm->moons[m].boss_slot = NM_NO_SLOT;
        nm->moons[m].helper_slot = NM_NO_SLOT;
        nm->moons[m].boss_npc = WORLD_NONE32;
        nm->moons[m].frozen_agent = WORLD_NO_AGENT;
        nm->moons[m].clone_agent = WORLD_NO_AGENT;
    }
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        uint16_t nid = w->s->npc_spawns[i].npc;
        if (nid == NM_NPC_BLOOD_MOON) nm->static_moon_idx[NM_MOON_BLOOD] = i;
        else if (nid == NM_NPC_BLUE_MOON) nm->static_moon_idx[NM_MOON_BLUE] = i;
        else if (nid == NM_NPC_ECLIPSE_MOON) nm->static_moon_idx[NM_MOON_ECLIPSE] = i;
    }
    w->nex_moons = nm;
    return nm;
}

static inline int nm_in_nex_arena(const WorldAgent* a) {
    return a->plane == 0 && a->p.x >= NM_NEX_X0 && a->p.x <= NM_NEX_X1 && a->p.y >= NM_NEX_Y0 && a->p.y <= NM_NEX_Y1;
}

static inline int nm_moon_at_pos(int x, int y, uint8_t plane) {
    if (plane != 0) return -1;
    for (int m = 0; m < NM_MOON_COUNT; m++) {
        const NmMoonArena* ar = &NM_MOON_ARENAS[m];
        if (x >= ar->x0 && x <= ar->x1 && y >= ar->y0 && y <= ar->y1) return m;
    }
    return -1;
}

static inline int nm_moon_by_npc(uint16_t npc_id) {
    if (npc_id == NM_NPC_BLOOD_MOON) return NM_MOON_BLOOD;
    if (npc_id == NM_NPC_BLUE_MOON) return NM_MOON_BLUE;
    if (npc_id == NM_NPC_ECLIPSE_MOON) return NM_MOON_ECLIPSE;
    return -1;
}

static inline uint8_t nm_slot_of(const struct WorldNexMoons* nm, const World* w, uint32_t i) {
    if (i < w->s->npc_spawn_count) return NM_NO_SLOT;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < nm->owned_cap ? nm->owned_map[k] : NM_NO_SLOT;
}

static inline int nm_static_moon_of(const struct WorldNexMoons* nm, uint32_t i) {
    for (int m = 0; m < NM_MOON_COUNT; m++)
        if (nm->moons[m].active && nm->moons[m].boss_is_static && nm->moons[m].boss_npc == i) return m;
    return -1;
}

static inline int world_nex_moons_owns_npc(const World* w, uint32_t i) {
    const struct WorldNexMoons* nm = w->nex_moons;
    if (!nm) return 0;
    if (i >= w->s->npc_spawn_count) return nm_slot_of(nm, w, i) != NM_NO_SLOT;
    return nm_static_moon_of(nm, i) >= 0;
}

static inline int world_nex_moons_has_agent(const World* w, uint32_t agent) {
    const struct WorldNexMoons* nm = w->nex_moons;
    if (!nm || agent >= w->agent_count) return 0;
    return nm->nex.in_nex[agent] || nm->in_moon[agent] != 0;
}

static inline uint8_t nm_spawn_npc(World* w, uint32_t owner_agent, uint8_t role, uint8_t sub_idx, uint16_t npc_id,
                                   int x, int y, uint8_t sz, uint16_t max_hp, const OsrsNpcCombat* stats, int attackable) {
    struct WorldNexMoons* nm = w->nex_moons;
    int slot = -1;
    for (int s = 0; s < NM_MAX_NPCS; s++)
        if (!nm->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("nm_spawn_npc: nm npc slots full");

    uint32_t i = world_boss_spawn_npc(w, owner_agent, WBOSS_NEX_MOONS, npc_id, x, y, 0, sz, max_hp, 0);
    uint32_t k = i - w->s->npc_spawn_count;
    if (k >= nm->owned_cap) world_abort("nm_spawn_npc: owned_map capacity exceeded");

    NmNpc* nn = &nm->npcs[slot];
    memset(nn, 0, sizeof(*nn));
    nn->world_idx = i;
    nn->npc_id = npc_id;
    nn->max_hp = max_hp;
    nn->role = role;
    nn->sub_idx = sub_idx;
    nn->attackable = (uint8_t)attackable;
    nn->active = 1;
    nn->stats = stats ? *stats : NM_STATS_TRIVIAL;

    nm->owned_map[k] = (uint8_t)slot;
    return (uint8_t)slot;
}

static inline void nm_despawn_slot(World* w, uint8_t slot) {
    struct WorldNexMoons* nm = w->nex_moons;
    if (slot >= NM_MAX_NPCS || !nm->npcs[slot].active) return;
    NmNpc* nn = &nm->npcs[slot];
    uint32_t i = nn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, 0);
    if (k < nm->owned_cap) nm->owned_map[k] = NM_NO_SLOT;
    nn->active = 0;
}

static inline void nm_clear_slot(World* w, uint8_t* slot) {
    if (*slot == NM_NO_SLOT) return;
    nm_despawn_slot(w, *slot);
    *slot = NM_NO_SLOT;
}

static inline void nm_drain_stat(WorldAgent* a, int skill, int amt, int floor_lvl) {
    int cur = a->p.current[skill] - amt;
    if (cur < floor_lvl) cur = floor_lvl;
    a->p.current[skill] = cur;
}

/* ============================================================================
   NEX — ANCIENT PRISON MULTI-AGENT WORLD BOSS
   ============================================================================ */

static inline int nm_has_ancient_ceremonial(const WorldAgent* a) {
    return a->worn.obj[OSRS_WEARPOS_TORSO] == NM_OBJ_CEREM_TOP &&
           a->worn.obj[OSRS_WEARPOS_LEGS] == NM_OBJ_CEREM_LEGS &&
           a->worn.obj[OSRS_WEARPOS_HAT] == NM_OBJ_CEREM_MASK &&
           a->worn.obj[OSRS_WEARPOS_HANDS] == NM_OBJ_CEREM_GLOVES &&
           a->worn.obj[OSRS_WEARPOS_FEET] == NM_OBJ_CEREM_BOOTS;
}

static inline int nm_nex_targetable(const World* w, const NmNex* nx, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    return nx->in_nex[agent] && a->placed && a->c.life == WORLD_LIFE_ALIVE && nm_in_nex_arena(a);
}

static inline uint32_t nm_nex_first_agent(const World* w, const NmNex* nx) {
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (nm_nex_targetable(w, nx, a)) return a;
    return WORLD_NO_AGENT;
}

static inline void nm_nex_clear_prison(World* w, NmNex* nx) {
    nx->prison_active = 0;
    nx->prison_agent = WORLD_NO_AGENT;
    nm_clear_slot(w, &nx->stalagmite_slot);
}

static inline void nm_nex_clear_agent(World* w, NmNex* nx, uint32_t agent) {
    nx->in_nex[agent] = 0;
    nx->cough_until[agent] = 0;
    if (nx->sac_active && nx->sac_agent == agent) nx->sac_active = 0, nx->sac_agent = WORLD_NO_AGENT;
    if (nx->prison_active && nx->prison_agent == agent) nm_nex_clear_prison(w, nx);
}

static inline void nm_nex_despawn_npcs(World* w, NmNex* nx) {
    nx->dash_active = 0;
    nx->smash_n = 0;
    nx->siphon_end_tick = 0;
    nx->sac_active = 0;
    nx->sac_agent = WORLD_NO_AGENT;
    nx->contain_active = 0;
    nm_nex_clear_prison(w, nx);
    for (int r = 0; r < 3; r++) nm_clear_slot(w, &nx->reaver_slot[r]);
    nm_clear_slot(w, &nx->boss_slot);
    for (int m = 0; m < 4; m++) nm_clear_slot(w, &nx->mage_slot[m]);
}

static inline void nm_nex_despawn_all(World* w, NmNex* nx) {
    nm_nex_despawn_npcs(w, nx);
    nx->active = 0;
}

static inline void nm_nex_spawn_encounter(World* w, uint32_t owner_agent) {
    struct WorldNexMoons* nm = w->nex_moons;
    NmNex* nx = &nm->nex;
    nm_nex_despawn_all(w, nx);
    memset(nx->dmg, 0, sizeof(nx->dmg));
    nx->active = 1;
    nx->phase = NM_NEX_SMOKE;
    nx->mage_vuln = 0;
    nx->mage_dead = 0;
    nx->overhead = NM_NEX_OH_NONE;
    nx->overhead_attacks = 0;
    nx->attack_count = 0;
    nx->special_toggle = 0;
    nx->boss_slot = nm_spawn_npc(w, owner_agent, NM_ROLE_NEX_BOSS, 0, NM_NPC_NEX,
                                 NM_NEX_SPAWN_X, NM_NEX_SPAWN_Y, 3, NM_NEX_MAX_HP, &NM_STATS_NEX, 1);
    for (int m = 0; m < 4; m++) {
        nx->mage_slot[m] = nm_spawn_npc(w, owner_agent, NM_ROLE_NEX_MAGE, (uint8_t)m, NM_NEX_MAGE_NPC[m],
                                        NM_NEX_MAGE_POS[m][0], NM_NEX_MAGE_POS[m][1], 1, NM_NEX_MAGE_HP, &NM_STATS_MAGE, 0);
        nx->mage_clock[m] = w->tick + 5;
    }
    nx->action_clock = w->tick + 4;
    nx->shadow_drain_tick = w->tick + 4;
}

static inline void world_nex_add_kc(World* w, uint32_t agent, uint16_t delta) {
    struct WorldNexMoons* nm = nm_ensure(w);
    uint32_t kc = (uint32_t)nm->nex.zaros_kc[agent] + delta;
    nm->nex.zaros_kc[agent] = (uint16_t)(kc > 65535u ? 65535u : kc);
}

static inline void world_nex_moons_on_zaros_kill(World* w, uint32_t hero, uint16_t npc_id) {
    uint16_t add = npc_id == NM_NPC_ZAROS_MAGE ? 5u
                 : (npc_id == NM_NPC_ZAROS_REAVER || npc_id == NM_NPC_BLOOD_REAVER) ? 3u
                 : (npc_id == NM_NPC_ZAROS_WARRIOR || npc_id == NM_NPC_ZAROS_RANGER) ? 2u
                 : 1u;
    world_nex_add_kc(w, hero, add);
}

__attribute__((cold, noinline)) static int world_nex_enter(World* w, uint32_t agent) {
    struct WorldNexMoons* nm = nm_ensure(w);
    WorldAgent* a = &w->agents[agent];
    int ceremonial = nm_has_ancient_ceremonial(a);
    if (!ceremonial && nm->nex.zaros_kc[agent] < NM_NEX_KC_REQ) return 0;
    if (!ceremonial) nm->nex.zaros_kc[agent] -= NM_NEX_KC_REQ;
    w_teleport(w, agent, osrs_world_pack_tile(NM_NEX_ENTRY_X, NM_NEX_ENTRY_Y, 0));
    nm->nex.in_nex[agent] = 1;
    nm->nex.cough_until[agent] = 0;
    if (!nm->nex.active) nm_nex_spawn_encounter(w, agent);
    return 1;
}

__attribute__((cold, noinline)) static void world_nex_leave(World* w, uint32_t agent) {
    if (!w->nex_moons) return;
    NmNex* nx = &w->nex_moons->nex;
    nm_nex_clear_agent(w, nx, agent);
    w_teleport(w, agent, osrs_world_pack_tile(NM_NEX_EXIT_X, NM_NEX_EXIT_Y, 0));
    if (nm_nex_first_agent(w, nx) == WORLD_NO_AGENT && nx->active) nm_nex_despawn_all(w, nx);
}

static inline uint32_t nm_nex_pick_target(const World* w, const NmNex* nx, uint32_t* st) {
    uint32_t list[WORLD_MEGA_MAX_AGENTS];
    uint32_t n = 0;
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (nm_nex_targetable(w, nx, a)) list[n++] = a;
    if (!n) return WORLD_NO_AGENT;
    return list[encounter_rand_int(st, (int)n)];
}

/* OSRS Wiki Nex contribution-scaled + MVP drop table */
__attribute__((cold, noinline)) static void nm_nex_roll_loot(World* w, NmNex* nx, uint32_t drop_tile) {
    uint32_t total_dmg = 0, mvp = WORLD_NO_AGENT, best_dmg = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!nx->dmg[a]) continue;
        total_dmg += nx->dmg[a];
        if (nx->dmg[a] > best_dmg) best_dmg = nx->dmg[a], mvp = a;
    }
    if (!total_dmg || mvp == WORLD_NO_AGENT) return;
    nx->mvp_last = mvp;
    world_boss_loot_drop_at(w, mvp, NM_OBJ_BIG_BONES, 1, drop_tile, 0);

    static const struct { uint16_t obj; uint32_t min_q, max_q; uint8_t noted; } COMMON[14] = {
        {565, 84, 876, 0},     /* Blood rune */
        {560, 85, 986, 0},     /* Death rune */
        {566, 86, 592, 0},     /* Soul rune */
        {556, 123, 2500, 0},   /* Air rune */
        {555, 193, 2500, 0},   /* Water rune */
        {554, 120, 2500, 0},   /* Fire rune */
        {21930, 12, 283, 0},   /* Dragon bolts (unf) */
        {9245, 11, 29, 0},     /* Onyx bolts (e) */
        {573, 6, 100, 1},      /* Air orb (noted) */
        {453, 23, 800, 1},     /* Coal (noted) */
        {451, 2, 30, 1},       /* Runite ore (noted) */
        {1617, 3, 64, 1},      /* Uncut diamond (noted) */
        {245, 4, 64, 1},       /* Wine of Zamorak (noted) */
        {995, 8539, 26748, 0}, /* Coins */
    };
    static const uint16_t UNIQUES[12] = {
        NM_OBJ_ZARYTE_VAMBS, NM_OBJ_ZARYTE_VAMBS, NM_OBJ_ZARYTE_VAMBS,
        NM_OBJ_TORVA_HELM_DMG, NM_OBJ_TORVA_HELM_DMG,
        NM_OBJ_TORVA_BODY_DMG, NM_OBJ_TORVA_BODY_DMG,
        NM_OBJ_TORVA_LEGS_DMG, NM_OBJ_TORVA_LEGS_DMG,
        NM_OBJ_NIHIL_HORN, NM_OBJ_NIHIL_HORN,
        NM_OBJ_ANCIENT_HILT,
    };

    for (uint32_t a = 0; a < w->agent_count; a++) {
        uint32_t d = nx->dmg[a];
        if (!d) continue;
        int is_mvp = (a == mvp);
        uint32_t st = world_combat_seed(w, a, NM_RNG_BASE + 1 + nx->kills * 7u);
        uint64_t mult = is_mvp ? 110ull : 100ull;

        /* Unique roll: effective 1/43 total kill chance split by contribution, +10% MVP */
        uint64_t u_den = 4300ull * (uint64_t)total_dmg;
        uint64_t u_num = mult * (uint64_t)d;
        uint64_t u_roll = world_rng_below(world_rng(w->seed, w->tick, a, NM_RNG_BASE + 200u + nx->kills), u_den);
        if (u_roll < u_num) {
            uint16_t uobj = UNIQUES[encounter_rand_int(&st, 12)];
            world_boss_loot_drop_at(w, a, uobj, 1, drop_tile, 0);
            nx->uniques_dropped++;
        } else {
            int pick = (int)encounter_rand_int(&st, 17);
            if (pick < 14) {
                uint32_t span = COMMON[pick].max_q - COMMON[pick].min_q + 1u;
                uint32_t q = COMMON[pick].min_q + encounter_rand_int(&st, (int)span);
                q = (uint32_t)((uint64_t)q * (uint64_t)d * mult / ((uint64_t)total_dmg * 100ull));
                if (!q) q = 1;
                uint16_t oid = COMMON[pick].noted ? osrs_obj_cert_link(COMMON[pick].obj) : COMMON[pick].obj;
                world_boss_loot_drop_at(w, a, oid, q, drop_tile, 0);
            } else if (pick == 14) {
                uint32_t sh = 80u + encounter_rand_int(&st, 16);
                sh = (uint32_t)((uint64_t)sh * (uint64_t)d * mult / ((uint64_t)total_dmg * 100ull));
                if (!sh) sh = 1;
                world_boss_loot_drop_at(w, a, NM_OBJ_NIHIL_SHARD, sh, drop_tile, 0);
            } else if (pick == 15) {
                uint32_t q1 = (uint32_t)((10ull * d * mult) / ((uint64_t)total_dmg * 100ull));
                uint32_t q2 = (uint32_t)((3ull * d * mult) / ((uint64_t)total_dmg * 100ull));
                world_boss_loot_drop_at(w, a, 385, q1 ? q1 : 1, drop_tile, 0);
                world_boss_loot_drop_at(w, a, 2434, q2 ? q2 : 1, drop_tile, 0);
            } else {
                uint32_t q1 = (uint32_t)(((1u + encounter_rand_int(&st, 10)) * (uint64_t)d * mult) / ((uint64_t)total_dmg * 100ull));
                uint32_t q2 = (uint32_t)(((1u + encounter_rand_int(&st, 5)) * (uint64_t)d * mult) / ((uint64_t)total_dmg * 100ull));
                world_boss_loot_drop_at(w, a, 6685, q1 ? q1 : 1, drop_tile, 0);
                world_boss_loot_drop_at(w, a, 3024, q2 ? q2 : 1, drop_tile, 0);
            }
        }
        /* Nexling pet: 1/500 scaled by contribution (+10% MVP); untradeable so never reveals publicly */
        uint64_t p_den = 50000ull * (uint64_t)total_dmg;
        uint64_t p_roll = world_rng_below(world_rng(w->seed, w->tick, a, NM_RNG_BASE + 400u + nx->kills), p_den);
        if (p_roll < u_num) world_boss_loot_drop_at(w, a, NM_OBJ_NEXLING, 1, drop_tile, 1);
    }
}

static inline void nm_nex_check_phase_advance(World* w, NmNex* nx) {
    if (nx->boss_slot == NM_NO_SLOT || nx->phase >= NM_NEX_ZAROS) return;
    uint32_t bi = w->nex_moons->npcs[nx->boss_slot].world_idx;
    uint16_t hp = w->combat.npc[bi].hp;
    int m = (int)nx->phase;
    if (hp <= NM_NEX_PHASE_HP[m] && !(nx->mage_dead & (1u << m)) && !nx->mage_vuln) {
        nx->mage_vuln = 1;
        if (nx->mage_slot[m] != NM_NO_SLOT) w->nex_moons->npcs[nx->mage_slot[m]].attackable = 1;
    }
}

static inline void nm_nex_on_mage_dead(World* w, NmNex* nx, int m) {
    nx->mage_dead |= (uint8_t)(1u << m);
    nm_clear_slot(w, &nx->mage_slot[m]);
    if ((int)nx->phase == m) {
        nx->mage_vuln = 0;
        nx->phase = (uint8_t)(m + 1);
        nx->attack_count = 0;
        nx->special_toggle = 0;
        if (nx->phase == NM_NEX_ZAROS && nx->boss_slot != NM_NO_SLOT) {
            uint32_t bi = w->nex_moons->npcs[nx->boss_slot].world_idx;
            nx->overhead = NM_NEX_OH_SOULSPLIT;
            nx->overhead_attacks = 0;
            world_npc_show(w, bi, NM_NPC_NEX_SOULSPLIT);
        }
    }
}

static inline void nm_nex_start_special(World* w, NmNex* nx, uint32_t bi, uint32_t target, uint32_t* st) {
    const WorldNpc* bn = &w->npcs[bi];
    WorldAgent* ta = &w->agents[target];
    if (nx->phase == NM_NEX_SMOKE) {
        if ((nx->special_toggle++ & 1) == 0) {
            /* Choke: coughing virus */
            nx->cough_until[target] = w->tick + 12u;
            nx->cough_next[target] = w->tick + 4u;
            nx->chokes++;
        } else {
            /* Smoke Dash across cardinal corridor */
            nx->dash_active = 1;
            nx->dash_dir = (uint8_t)encounter_rand_int(st, 4);
            nx->dash_tick = w->tick + 3u;
            nx->dash_x = bn->x;
            nx->dash_y = bn->y;
            nx->dashes++;
        }
    } else if (nx->phase == NM_NEX_SHADOW) {
        /* Shadow Smash under all players in arena */
        nx->smash_n = 0;
        for (uint32_t a = 0; a < w->agent_count && nx->smash_n < 16; a++) {
            if (!nm_nex_targetable(w, nx, a)) continue;
            nx->smash_x[nx->smash_n] = (uint16_t)w->agents[a].p.x;
            nx->smash_y[nx->smash_n] = (uint16_t)w->agents[a].p.y;
            nx->smash_n++;
        }
        nx->smash_tick = w->tick + 3u;
        nx->smashes++;
    } else if (nx->phase == NM_NEX_BLOOD) {
        if ((nx->special_toggle++ & 1) == 0) {
            /* Blood Siphon: 5 ticks damage->heal + sacrifice old reavers + spawn up to 3 Blood Reavers */
            for (int r = 0; r < 3; r++) {
                if (nx->reaver_slot[r] != NM_NO_SLOT && w->nex_moons->npcs[nx->reaver_slot[r]].active) {
                    uint32_t ri = w->nex_moons->npcs[nx->reaver_slot[r]].world_idx;
                    int heal = w->combat.npc[ri].hp;
                    world_boss_heal_npc(w, bi, heal, NM_NEX_MAX_HP);
                    nx->siphon_healed += (uint32_t)heal;
                    nm_clear_slot(w, &nx->reaver_slot[r]);
                }
            }
            static const int8_t ROFF[3][2] = {{-3, 0}, {4, 0}, {0, 4}};
            for (int r = 0; r < 3; r++) {
                int rx = (int)bn->x + ROFF[r][0], ry = (int)bn->y + ROFF[r][1];
                if (!world_boss_tile_open(w, rx, ry, 0)) rx = NM_NEX_SPAWN_X, ry = NM_NEX_SPAWN_Y - 2;
                nx->reaver_slot[r] = nm_spawn_npc(w, target, NM_ROLE_NEX_REAVER, (uint8_t)r, NM_NPC_BLOOD_REAVER,
                                                  rx, ry, 2, NM_NEX_REAVER_HP, &NM_STATS_REAVER, 1);
                nx->reaver_clock[r] = w->tick + 5u;
            }
            nx->siphon_end_tick = w->tick + 5u;
            nx->siphons++;
        } else {
            /* Blood Sacrifice: mark target red, must move 7+ tiles from Nex in 4t */
            nx->sac_active = 1;
            nx->sac_agent = target;
            nx->sac_tick = w->tick + 4u;
            nx->sacrifices++;
        }
    } else if (nx->phase == NM_NEX_ICE) {
        if ((nx->special_toggle++ & 1) == 0) {
            /* Containment: 3x3 ring around Nex after 3 ticks */
            nx->contain_active = 1;
            nx->contain_tick = w->tick + 3u;
            nx->contain_x = bn->x;
            nx->contain_y = bn->y;
            nx->containments++;
        } else {
            /* Ice Prison: freeze target + spawn smashable stalagmite */
            nm_clear_slot(w, &nx->stalagmite_slot);
            nx->prison_active = 1;
            nx->prison_agent = target;
            nx->prison_tick = w->tick + 6u;
            nx->prison_x = (uint16_t)ta->p.x;
            nx->prison_y = (uint16_t)ta->p.y;
            ta->frozen_until = w->tick + 6u;
            ta->c.q->freezer = 0;
            ta->route_n = ta->route_i = 0;
            int sx = ta->p.x + 1, sy = ta->p.y;
            if (!world_boss_tile_open(w, sx, sy, 0)) sx = ta->p.x - 1;
            if (!world_boss_tile_open(w, sx, sy, 0)) sx = ta->p.x, sy = ta->p.y + 1;
            if (!world_boss_tile_open(w, sx, sy, 0)) sx = ta->p.x, sy = ta->p.y;
            nx->stalagmite_slot = nm_spawn_npc(w, target, NM_ROLE_NEX_STALAGMITE, 0, NM_NPC_STALAGMITE,
                                               sx, sy, 1, NM_NEX_STALAGMITE_HP, &NM_STATS_TRIVIAL, 1);
            nx->prisons++;
        }
    }
}

static inline void nm_nex_boss_attack(World* w, NmNex* nx, uint32_t bi, uint32_t target, uint32_t* st) {
    WorldNpc* bn = &w->npcs[bi];
    WorldAgent* a = &w->agents[target];
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    WorldWorn worn = world_worn(a);
    uint32_t land = w->tick + 1u;

    if (nx->phase == NM_NEX_ZAROS) {
        nx->overhead_attacks++;
        if (nx->overhead_attacks >= 5) {
            nx->overhead_attacks = 0;
            nx->overhead = (uint8_t)(nx->overhead == NM_NEX_OH_SOULSPLIT ? NM_NEX_OH_DEFLECT_MELEE : NM_NEX_OH_SOULSPLIT);
            world_npc_show(w, bi, nx->overhead == NM_NEX_OH_SOULSPLIT ? NM_NPC_NEX_SOULSPLIT : NM_NPC_NEX_DEFLECT);
        }
    }

    int use_melee = (dist <= 1) && (encounter_rand_int(st, 2) == 0);
    uint8_t atk_cue;
    if (use_melee) {
        atk_cue = WORLD_CUE_MELEE;
        int att = osrs_npc_attack_roll(NM_STATS_NEX.att_level, NM_STATS_NEX.att_bonus_melee);
        int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH), 27, st);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MELEE).frozen_damage;
        world_npc_hit_in(a, bi, land, dmg, ATTACK_STYLE_MELEE, 0);
    } else if (nx->phase == NM_NEX_SHADOW) {
        /* Shadow Shots: Ranged, stronger at close range */
        atk_cue = WORLD_CUE_RANGED;
        int max_hit = dist <= 2 ? 60 : dist <= 5 ? 45 : 30;
        int att = osrs_npc_attack_roll(NM_STATS_NEX.ranged_level, NM_STATS_NEX.att_bonus_ranged);
        int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_RANGED, 0), max_hit, st);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_RANGED).frozen_damage;
        land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_RANGED);
        world_npc_hit_in_cue(a, bi, land, dmg, ATTACK_STYLE_RANGED, 0, land > w->tick ? WORLD_CUE_RANGED : WORLD_CUE_NONE);
    } else {
        /* Phase elemental magic: Smoke Rush (poison), Blood Barrage (heals 25%), Ice Barrage (freeze), Zaros Magic */
        atk_cue = WORLD_CUE_MAGIC;
        int att = osrs_npc_attack_roll(NM_STATS_NEX.magic_level, NM_STATS_NEX.att_bonus_magic);
        int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0), 33, st);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MAGIC).frozen_damage;
        land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
        uint8_t freeze = (nx->phase == NM_NEX_ICE && dmg > 0) ? 16u : 0u;
        uint8_t mvis = land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE;
        world_npc_hit_in_cue(a, bi, land, dmg, ATTACK_STYLE_MAGIC, freeze, mvis);
        if (nx->phase == NM_NEX_SMOKE && dmg > 0) world_toxin_poison_agent(w, target, 8);
        /* AoE splash onto players within 1 tile of primary target */
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (k == target || !nx->in_nex[k]) continue;
            WorldAgent* oa = &w->agents[k];
            if (!oa->placed || oa->c.life != WORLD_LIFE_ALIVE || !nm_in_nex_arena(oa)) continue;
            if (world_cheb(oa->p.x, oa->p.y, a->p.x, a->p.y) > 1) continue;
            WorldWorn ow = world_worn(oa);
            int odmg = encounter_npc_roll_attack(att, world_player_def_roll(oa, &ow, ATTACK_STYLE_MAGIC, 0), 33, st);
            odmg = encounter_resolve_protect_at_throw(odmg, osrs_prayer_overhead(oa->c.prayers_on), ATTACK_STYLE_MAGIC).frozen_damage;
            world_npc_hit_in_cue(oa, bi, land, odmg, ATTACK_STYLE_MAGIC, freeze, mvis);
        }
    }
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, target, WORLD_SWING_NPC, 0, 0, land, atk_cue);
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = bi;
    a->c.retal_tick = w->tick + 1u;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = bi;
}

static inline int nm_nex_alive(const World* w, const NmNex* nx, uint32_t agent) {
    return nx->in_nex[agent] && w->agents[agent].c.life == WORLD_LIFE_ALIVE;
}

__attribute__((cold, noinline)) static void nm_nex_tick(World* w, struct WorldNexMoons* nm) {
    NmNex* nx = &nm->nex;
    if (!nx->active) return;

    /* Sync in_nex membership */
    int alive_n = 0;
    uint32_t first_agent = WORLD_NO_AGENT;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!nx->in_nex[a]) continue;
        WorldAgent* ag = &w->agents[a];
        if (!ag->placed || !nm_in_nex_arena(ag)) {
            nx->in_nex[a] = 0;
            nx->cough_until[a] = 0;
            continue;
        }
        /* Keep membership until respawn settles the loss, but exclude dying agents from hazards. */
        if (ag->c.life == WORLD_LIFE_DYING) continue;
        if (first_agent == WORLD_NO_AGENT) first_agent = a;
        alive_n++;
    }
    if (!alive_n) {
        nm_nex_despawn_all(w, nx);
        return;
    }

    if (nx->phase == NM_NEX_RESPAWN) {
        if (w->tick >= nx->respawn_tick) nm_nex_spawn_encounter(w, first_agent);
        return;
    }

    if (nx->boss_slot == NM_NO_SLOT) return;
    uint32_t bi = nm->npcs[nx->boss_slot].world_idx;

    /* Wrath death explosion after 4 ticks */
    if (nx->phase == NM_NEX_WRATH) {
        if (w->tick >= nx->wrath_tick) {
            WorldNpc* bn = &w->npcs[bi];
            uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, NM_RNG_BASE + 55);
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (!nm_nex_alive(w, nx, a)) continue;
                WorldAgent* ag = &w->agents[a];
                if (encounter_rect_distance(bn->x, bn->y, bn->size, ag->p.x, ag->p.y, 1) <= 2) {
                    int dmg = 10 + (int)encounter_rand_int(&st, 31);
                    world_boss_damage_agent(w, a, dmg, bi, 1);
                }
            }
            nx->wraths++;
            nx->kills++;
            uint32_t drop_tile = osrs_world_pack_tile(NM_NEX_SPAWN_X, NM_NEX_SPAWN_Y, 0);
            nm_nex_roll_loot(w, nx, drop_tile);
            nm_nex_despawn_npcs(w, nx);
            nx->phase = NM_NEX_RESPAWN;
            nx->respawn_tick = w->tick + NM_NEX_RESPAWN_TICKS;
        }
        return;
    }

    /* Choke (coughing virus): drains stats & spreads to adjacent players */
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!nm_nex_alive(w, nx, a) || !nx->cough_until[a]) continue;
        if (w->tick >= nx->cough_until[a]) { nx->cough_until[a] = 0; continue; }
        if (w->tick >= nx->cough_next[a]) {
            nx->cough_next[a] = w->tick + 4u;
            WorldAgent* ag = &w->agents[a];
            nm_drain_stat(ag, OSRS_SKILL_ATTACK, 2, 1);
            nm_drain_stat(ag, OSRS_SKILL_STRENGTH, 2, 1);
            nm_drain_stat(ag, OSRS_SKILL_DEFENCE, 2, 1);
            nm_drain_stat(ag, OSRS_SKILL_RANGED, 2, 1);
            nm_drain_stat(ag, OSRS_SKILL_MAGIC, 2, 1);
            nm_drain_stat(ag, OSRS_SKILL_PRAYER, 2, 0);
            for (uint32_t b = 0; b < w->agent_count; b++) {
                if (b == a || !nm_nex_alive(w, nx, b) || nx->cough_until[b] > w->tick) continue;
                if (world_cheb(ag->p.x, ag->p.y, w->agents[b].p.x, w->agents[b].p.y) <= 1) {
                    nx->cough_until[b] = w->tick + 12u;
                    nx->cough_next[b] = w->tick + 4u;
                    nx->cough_spreads++;
                }
            }
        }
    }

    /* Shadow Phase passive prayer drain aura */
    if (nx->phase == NM_NEX_SHADOW && w->tick >= nx->shadow_drain_tick) {
        nx->shadow_drain_tick = w->tick + 4u;
        WorldNpc* bn = &w->npcs[bi];
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!nm_nex_alive(w, nx, a)) continue;
            WorldAgent* ag = &w->agents[a];
            if (encounter_rect_distance(bn->x, bn->y, bn->size, ag->p.x, ag->p.y, 1) <= 2)
                nm_drain_stat(ag, OSRS_SKILL_PRAYER, 2, 0);
        }
    }

    /* Smoke Dash resolution */
    if (nx->dash_active && w->tick >= nx->dash_tick) {
        nx->dash_active = 0;
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, NM_RNG_BASE + 20);
        int horiz = (nx->dash_dir == 1 || nx->dash_dir == 3);
        int knock_dx = horiz ? 0 : 2;
        int knock_dy = horiz ? 2 : 0;
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!nm_nex_alive(w, nx, a)) continue;
            WorldAgent* ag = &w->agents[a];
            int in_lane = horiz ? (ag->p.y >= 5201 && ag->p.y <= 5205) : (ag->p.x >= 2923 && ag->p.x <= 2927);
            if (!in_lane) continue;
            int dmg = 20 + (int)encounter_rand_int(&st, 31);
            world_boss_damage_agent(w, a, dmg, bi, 1);
            int kx = ag->p.x + knock_dx, ky = ag->p.y + knock_dy;
            if (!world_boss_tile_open(w, kx, ky, 0)) kx = ag->p.x - knock_dx, ky = ag->p.y - knock_dy;
            if (world_boss_tile_open(w, kx, ky, 0) && ag->c.life == WORLD_LIFE_ALIVE)
                world_agent_place(w, a, (uint32_t)kx, (uint32_t)ky, 0);
        }
    }

    /* Shadow Smash resolution */
    if (nx->smash_n && w->tick >= nx->smash_tick) {
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, NM_RNG_BASE + 21);
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!nm_nex_alive(w, nx, a)) continue;
            WorldAgent* ag = &w->agents[a];
            for (uint8_t s = 0; s < nx->smash_n; s++) {
                if (ag->p.x == (int)nx->smash_x[s] && ag->p.y == (int)nx->smash_y[s]) {
                    int dmg = 25 + (int)encounter_rand_int(&st, 26);
                    world_boss_damage_agent(w, a, dmg, bi, 1);
                    break;
                }
            }
        }
        nx->smash_n = 0;
    }

    /* Blood Sacrifice resolution */
    if (nx->sac_active && w->tick >= nx->sac_tick) {
        nx->sac_active = 0;
        uint32_t sa = nx->sac_agent;
        nx->sac_agent = WORLD_NO_AGENT;
        if (sa != WORLD_NO_AGENT && nm_nex_alive(w, nx, sa)) {
            WorldNpc* bn = &w->npcs[bi];
            WorldAgent* ag = &w->agents[sa];
            int dist = encounter_rect_distance(bn->x, bn->y, bn->size, ag->p.x, ag->p.y, 1);
            if (dist < 7) {
                uint32_t st = world_combat_seed(w, sa, NM_RNG_BASE + 22);
                int dmg = 30 + (int)encounter_rand_int(&st, 21);
                world_boss_damage_agent(w, sa, dmg, bi, 1);
                world_boss_heal_npc(w, bi, dmg, NM_NEX_MAX_HP);
                nm_drain_stat(ag, OSRS_SKILL_PRAYER, ag->p.current[OSRS_SKILL_PRAYER] / 3, 0);
            }
        }
    }

    /* Containment resolution */
    if (nx->contain_active && w->tick >= nx->contain_tick) {
        nx->contain_active = 0;
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, NM_RNG_BASE + 23);
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!nm_nex_alive(w, nx, a)) continue;
            WorldAgent* ag = &w->agents[a];
            if (encounter_rect_distance(nx->contain_x, nx->contain_y, 3, ag->p.x, ag->p.y, 1) <= 2) {
                int dmg = 30 + (int)encounter_rand_int(&st, 31);
                world_prayers_set(ag, 0);
                ag->c.prayers_on = 0;
                world_boss_damage_agent(w, a, dmg, bi, 1);
            }
        }
    }

    /* Ice Prison resolution (if stalagmite was not smashed by teammates) */
    if (nx->prison_active && w->tick >= nx->prison_tick) {
        uint32_t pa = nx->prison_agent;
        nm_nex_clear_prison(w, nx);
        if (pa != WORLD_NO_AGENT && nm_nex_alive(w, nx, pa)) {
            WorldAgent* ag = &w->agents[pa];
            uint32_t st = world_combat_seed(w, pa, NM_RNG_BASE + 24);
            int prot_mage = osrs_prayer_overhead(ag->c.prayers_on) == PRAYER_PROTECT_MAGIC;
            int max_d = prot_mage ? 37 : 75;
            int min_d = prot_mage ? 20 : 40;
            int dmg = min_d + (int)encounter_rand_int(&st, max_d - min_d + 1);
            world_boss_damage_agent(w, pa, dmg, bi, 1);
        }
    }

    /* Nex attack / special cadence (paused while kneeling in Blood Siphon) */
    if (w->tick >= nx->action_clock && w->tick >= nx->siphon_end_tick) {
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, NM_RNG_BASE + 30);
        uint32_t target = nm_nex_pick_target(w, nx, &st);
        if (target != WORLD_NO_AGENT) {
            if (nx->phase < NM_NEX_ZAROS && nx->attack_count >= 4) {
                nx->attack_count = 0;
                nm_nex_start_special(w, nx, bi, target, &st);
            } else {
                nx->attack_count++;
                nm_nex_boss_attack(w, nx, bi, target, &st);
            }
            nx->action_clock = w->tick + 4u;
        }
    }

    /* Active vulnerable Ancient Mage attacks */
    if (nx->mage_vuln && nx->phase < NM_NEX_ZAROS) {
        int m = (int)nx->phase;
        uint8_t ms = nx->mage_slot[m];
        if (ms != NM_NO_SLOT && nm->npcs[ms].active && w->tick >= nx->mage_clock[m]) {
            uint32_t mi = nm->npcs[ms].world_idx;
            uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | mi, NM_RNG_BASE + 40 + (uint32_t)m);
            uint32_t target = nm_nex_pick_target(w, nx, &st);
            if (target != WORLD_NO_AGENT) {
                WorldAgent* a = &w->agents[target];
                WorldWorn worn = world_worn(a);
                int att = osrs_npc_attack_roll(NM_STATS_MAGE.magic_level, NM_STATS_MAGE.att_bonus_magic);
                int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0), 29, &st);
                dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MAGIC).frozen_damage;
                int dist = world_cheb(w->npcs[mi].x, w->npcs[mi].y, a->p.x, a->p.y);
                uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
                world_npc_hit_in_cue(a, mi, land, dmg, ATTACK_STYLE_MAGIC, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
                world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | mi, target, WORLD_SWING_NPC, 0, 0, land, WORLD_CUE_MAGIC);
                nx->mage_clock[m] = w->tick + 5u;
            }
        }
    }

    /* Blood Reaver attacks */
    for (int r = 0; r < 3; r++) {
        uint8_t rs = nx->reaver_slot[r];
        if (rs == NM_NO_SLOT || !nm->npcs[rs].active || w->tick < nx->reaver_clock[r]) continue;
        uint32_t ri = nm->npcs[rs].world_idx;
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | ri, NM_RNG_BASE + 50 + (uint32_t)r);
        uint32_t target = nm_nex_pick_target(w, nx, &st);
        if (target == WORLD_NO_AGENT) continue;
        WorldAgent* a = &w->agents[target];
        WorldWorn worn = world_worn(a);
        int att = osrs_npc_attack_roll(NM_STATS_REAVER.magic_level, 0);
        int dmg = encounter_npc_roll_attack(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0), 20, &st);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MAGIC).frozen_damage;
        world_npc_hit_in_cue(a, ri, w->tick + 2u, dmg, ATTACK_STYLE_MAGIC, 0, WORLD_CUE_MAGIC);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | ri, target, WORLD_SWING_NPC, 0, 0, w->tick + 2u, WORLD_CUE_MAGIC);
        nx->reaver_clock[r] = w->tick + 5u;
    }
}

/* ============================================================================
   PERILOUS MOONS — BLOOD MOON, BLUE MOON, ECLIPSE MOON + LUNAR CHEST
   ============================================================================ */

/* 8 highlighted-circle centers around each 5x5 Moon boss (SW bx,by -> footprint bx..bx+4, by..by+4) */
static inline void nm_moon_circle_pos(int moon_id, uint8_t idx, uint16_t* cx, uint16_t* cy) {
    static const int8_t OFF[8][2] = {{2, -1}, {-1, -1}, {-1, 2}, {-1, 5}, {2, 5}, {5, 5}, {5, 2}, {5, -1}};
    const NmMoonArena* ar = &NM_MOON_ARENAS[moon_id];
    *cx = (uint16_t)((int)ar->boss_x + OFF[idx & 7][0]);
    *cy = (uint16_t)((int)ar->boss_y + OFF[idx & 7][1]);
}

static inline int nm_moon_in_circle(const NmMoon* mo, const WorldAgent* a) {
    return world_cheb(a->p.x, a->p.y, (int)mo->circle_x, (int)mo->circle_y) <= 1;
}

static inline void nm_moon_restore_weapon(World* w, NmMoon* mo) {
    if (mo->frozen_agent == WORLD_NO_AGENT || mo->frozen_weapon == OSRS_OBJ_NONE) return;
    uint32_t agent = mo->frozen_agent;
    WorldAgent* a = &w->agents[agent];
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) {
        a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = mo->frozen_weapon;
        a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
        a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = mo->frozen_vars;
        a->worn.rev = osrs_rev_next(a->worn.rev);
    } else {
        int placed = 0;
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
            if (a->inv.obj[s] == OSRS_OBJ_NONE) {
                a->inv.obj[s] = mo->frozen_weapon;
                a->inv.count[s] = 1;
                a->inv.vars[s] = mo->frozen_vars;
                a->inv.rev = osrs_rev_next(a->inv.rev);
                placed = 1;
                break;
            }
        }
        if (!placed) w_give(w, agent, mo->frozen_weapon, 1);
    }
    mo->frozen_agent = WORLD_NO_AGENT;
    mo->frozen_weapon = OSRS_OBJ_NONE;
    mo->frozen_vars = 0;
}

static inline void nm_moon_clear_special(World* w, NmMoon* mo) {
    nm_moon_restore_weapon(w, mo);
    nm_clear_slot(w, &mo->helper_slot);
    if (mo->clone_agent != WORLD_NO_AGENT) {
        w->agents[mo->clone_agent].frozen_until = 0;
        if (mo->moon_id == NM_MOON_ECLIPSE && mo->boss_npc != WORLD_NONE32) {
            const NmMoonArena* ar = &NM_MOON_ARENAS[NM_MOON_ECLIPSE];
            world_agent_place(w, mo->clone_agent, ar->boss_x + 2u, ar->boss_y - 1u, 0);
            world_occupy(w, ar->boss_x, ar->boss_y, 0, 5, 1, 1);
        }
        mo->clone_agent = WORLD_NO_AGENT;
    }
    mo->pool_n = 0;
    mo->spike_n = 0;
    mo->brazier_lit[0] = mo->brazier_lit[1] = 1;
    mo->phase = NM_MOON_NORMAL;
}

static inline void nm_moon_finish_special(World* w, NmMoon* mo) {
    nm_moon_clear_special(w, mo);
    mo->action_clock = w->tick + 4u;
}

static inline uint32_t nm_moon_first_agent(const World* w, const struct WorldNexMoons* nm, int moon_id) {
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (nm->in_moon[a] == (uint8_t)(moon_id + 1) && w->agents[a].placed && w->agents[a].c.life == WORLD_LIFE_ALIVE &&
            nm_moon_at_pos(w->agents[a].p.x, w->agents[a].p.y, w->agents[a].plane) == moon_id)
            return a;
    return WORLD_NO_AGENT;
}

static inline void nm_moon_activate_boss(World* w, struct WorldNexMoons* nm, int moon_id, uint32_t owner_agent) {
    NmMoon* mo = &nm->moons[moon_id];
    const NmMoonArena* ar = &NM_MOON_ARENAS[moon_id];
    nm_moon_clear_special(w, mo);
    memset(nm->moon_dmg[moon_id], 0, sizeof(nm->moon_dmg[moon_id]));
    mo->active = 1;
    mo->phase = NM_MOON_NORMAL;
    mo->attack_count = 0;
    mo->next_special = 0;
    mo->circle_idx = 0;
    mo->circle_attacks = 0;
    nm_moon_circle_pos(moon_id, 0, &mo->circle_x, &mo->circle_y);

    uint32_t si = nm->static_moon_idx[moon_id];
    if (si != WORLD_NONE32) {
        mo->boss_is_static = 1;
        mo->boss_slot = NM_NO_SLOT;
        mo->boss_npc = si;
        WorldNpc* n = &w->npcs[si];
        n->x = n->dest_x = ar->boss_x;
        n->y = n->dest_y = ar->boss_y;
        n->plane = 0;
        n->mode = WORLD_NPC_WANDER;
        world_npc_active_set(w, si);
        world_npc_combat_activate(w, si);
        w->combat.npc[si].hp = NM_MOON_MAX_HP;
        w->combat.npc[si].hp_tick = w->tick;
        w->combat.npc[si].def_drain = w->combat.npc[si].att_drain = 0;
    } else {
        OsrsNpcCombat ms = {
            .att_level = 258, .str_level = 100, .def_level = 60, .magic_level = 100, .ranged_level = 1,
            .att_bonus_melee = 100, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
            .att_bonus_ranged = 0, .str_bonus_ranged = 0,
            .def_stab = (int16_t)(moon_id == NM_MOON_ECLIPSE ? 0 : 100),
            .def_slash = (int16_t)(moon_id == NM_MOON_BLOOD ? 0 : 100),
            .def_crush = (int16_t)(moon_id == NM_MOON_BLUE ? 0 : 100),
            .def_magic = 500, .def_light = 500, .def_standard = 500, .def_heavy = 500,
            .xp_bonus_tenths = 175, .max_hit_dragonfire = 0, .weak_element = 0, .weak_pct = 15,
        };
        mo->boss_is_static = 0;
        mo->boss_slot = nm_spawn_npc(w, owner_agent, NM_ROLE_MOON_BOSS, (uint8_t)moon_id, ar->npc_id,
                                     ar->boss_x, ar->boss_y, 5, NM_MOON_MAX_HP, &ms, 1);
        mo->boss_npc = nm->npcs[mo->boss_slot].world_idx;
    }
    mo->action_clock = w->tick + 6u;
}

static inline void nm_moon_deactivate(World* w, struct WorldNexMoons* nm, int moon_id) {
    NmMoon* mo = &nm->moons[moon_id];
    if (!mo->active) return;
    nm_moon_clear_special(w, mo);
    if (!mo->boss_is_static) {
        nm_clear_slot(w, &mo->boss_slot);
    } else if (mo->boss_npc != WORLD_NONE32) {
        w->combat.npc[mo->boss_npc].hp = NM_MOON_MAX_HP;
    }
    mo->active = 0;
}

static inline int nm_perilous_moons_done(const WorldAgent* a) {
    return osrs_quest_status(a->quest, OSRS_QUEST_PERILOUSMOONS) == OSRS_QUEST_DONE;
}

__attribute__((cold, noinline)) static void world_moons_enter(World* w, uint32_t agent, int moon_id) {
    if (moon_id < 0 || moon_id >= NM_MOON_COUNT) return;
    if (!nm_perilous_moons_done(&w->agents[agent])) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return;
    }
    struct WorldNexMoons* nm = nm_ensure(w);
    const NmMoonArena* ar = &NM_MOON_ARENAS[moon_id];
    w_teleport(w, agent, osrs_world_pack_tile(ar->entry_x, ar->entry_y, 0));
    nm->in_moon[agent] = (uint8_t)(moon_id + 1);
    nm->moon_chill[agent] = 0;
    nm->moon_curse[agent] = 0;
    nm->moon_chip[agent] = 0;
    nm->moon_tick_cd[agent] = w->tick + 2u;
    if (!nm->moons[moon_id].active) nm_moon_activate_boss(w, nm, moon_id, agent);
}

__attribute__((cold, noinline)) static void world_moons_leave(World* w, uint32_t agent) {
    if (!w->nex_moons) return;
    struct WorldNexMoons* nm = w->nex_moons;
    uint8_t m1 = nm->in_moon[agent];
    if (!m1) return;
    int m = (int)m1 - 1;
    NmMoon* mo = &nm->moons[m];
    if (mo->frozen_agent == agent) nm_moon_restore_weapon(w, mo);
    if (mo->clone_agent == agent) w->agents[agent].frozen_until = 0, mo->clone_agent = WORLD_NO_AGENT;
    nm->in_moon[agent] = 0;
    nm->moon_chill[agent] = 0;
    nm->moon_curse[agent] = 0;
    nm->moon_chip[agent] = 0;
    const NmMoonArena* ar = &NM_MOON_ARENAS[m];
    w_teleport(w, agent, osrs_world_pack_tile(ar->exit_x, ar->exit_y, 0));
    if (nm_moon_first_agent(w, nm, m) == WORLD_NO_AGENT) nm_moon_deactivate(w, nm, m);
}

/* Eclipse Clone parry counterattack: immediate guaranteed-accuracy melee hit (flat armour 4) */
static inline int nm_eclipse_do_parry(World* w, struct WorldNexMoons* nm, NmMoon* mo, uint32_t agent) {
    if (mo->moon_id != NM_MOON_ECLIPSE || mo->phase != NM_MOON_SP1 || mo->clone_parried) return 0;
    mo->clone_parried = 1;
    mo->clones_parried++;
    nm_clear_slot(w, &mo->helper_slot);
    WorldAgent* a = &w->agents[agent];
    /* Only melee weapons counterattack during Clone Parry (OSRS Wiki Eclipse Moon) */
    if (world_ranged_weapon(a) != NULL || world_powered_staff(a) != NULL) return 1;
    WorldWorn worn = world_worn(a);
    WorldStyle style = world_style(a);
    WorldGearRollMod gm = world_gear_melee_mod(w, a, worn.b, style.stance, style.type, w->combat.npc[mo->boss_npc].def, 5, 0, 1, mo->boss_npc);
    uint32_t st = world_combat_seed(w, agent, NM_RNG_BASE + 90 + mo->clone_step);
    int raw = gm.max_hit > 0 ? 1 + (int)encounter_rand_int(&st, gm.max_hit) : 1;
    int dmg = raw > 4 ? raw - 4 : 1; /* Clone phase flat armour = 4 */
    uint32_t bi = mo->boss_npc;
    int dealt = world_boss_damage_npc(w, bi, dmg);
    nm->moon_dmg[NM_MOON_ECLIPSE][agent] += (uint32_t)dealt;
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | bi, dealt, WORLD_SWING_WEAPON, 0, 0);
    return 1;
}

static inline int world_moons_parry_clone(World* w, uint32_t agent, int dir) {
    if (!w->nex_moons) return 0;
    struct WorldNexMoons* nm = w->nex_moons;
    NmMoon* mo = &nm->moons[NM_MOON_ECLIPSE];
    if (!mo->active || mo->phase != NM_MOON_SP1 || mo->clone_parried || dir != (int)mo->clone_dir) return 0;
    return nm_eclipse_do_parry(w, nm, mo, agent);
}

static inline void nm_moon_on_boss_killed(World* w, struct WorldNexMoons* nm, int moon_id) {
    NmMoon* mo = &nm->moons[moon_id];
    nm_moon_clear_special(w, mo);
    mo->kills++;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (nm->moon_dmg[moon_id][a] > 0 || nm->in_moon[a] == (uint8_t)(moon_id + 1)) {
            nm->moons_killed_mask[a] |= (uint8_t)(1u << moon_id);
        }
    }
    if (!mo->boss_is_static) {
        nm_clear_slot(w, &mo->boss_slot);
    } else if (mo->boss_npc != WORLD_NONE32) {
        w->npcs[mo->boss_npc].mode = WORLD_NPC_DEAD;
        w->npc_combat_active[mo->boss_npc >> 6] &= ~(1ull << (mo->boss_npc & 63));
    }
    mo->phase = NM_MOON_RESPAWN;
    mo->respawn_tick = w->tick + NM_MOON_RESPAWN_TICKS;
}

static inline void nm_moon_spawn_clone(World* w, NmMoon* mo, uint32_t agent, uint32_t* st) {
    nm_clear_slot(w, &mo->helper_slot);
    static const int8_t CPOS[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    mo->clone_dir = (uint8_t)encounter_rand_int(st, 4);
    mo->clone_parried = 0;
    int cx = 1490 + CPOS[mo->clone_dir][0], cy = 9634 + CPOS[mo->clone_dir][1];
    mo->clone_x = (uint16_t)cx;
    mo->clone_y = (uint16_t)cy;
    mo->helper_slot = nm_spawn_npc(w, agent, NM_ROLE_MOON_CLONE, NM_MOON_ECLIPSE, NM_NPC_ECLIPSE_CLONE,
                                   cx, cy, 1, 50, &NM_STATS_TRIVIAL, 1);
}

static inline void nm_moon_start_special(World* w, NmMoon* mo, uint32_t target, uint32_t* st) {
    int m = (int)mo->moon_id;
    const NmMoonArena* ar = &NM_MOON_ARENAS[m];
    WorldAgent* a = &w->agents[target];
    uint8_t sp = mo->next_special;
    mo->next_special ^= 1;

    if (m == NM_MOON_BLOOD) {
        if (sp == 0) {
            /* Blood Rain (18 ticks): pools refresh every 4t */
            mo->phase = NM_MOON_SP1;
            mo->phase_end_tick = w->tick + 18u;
            mo->sub_tick = w->tick + 2u;
            mo->pool_n = 0;
            mo->pool_x[mo->pool_n] = (uint16_t)a->p.x;
            mo->pool_y[mo->pool_n++] = (uint16_t)a->p.y;
            for (int p = 0; p < 5 && mo->pool_n < 8; p++) {
                int px = ar->boss_x - 3 + (int)encounter_rand_int(st, 11);
                int py = ar->boss_y - 3 + (int)encounter_rand_int(st, 11);
                if (world_boss_tile_open(w, px, py, 0)) mo->pool_x[mo->pool_n] = (uint16_t)px, mo->pool_y[mo->pool_n++] = (uint16_t)py;
            }
        } else {
            /* Blood Jaguar (24 ticks) */
            mo->phase = NM_MOON_SP2;
            mo->phase_end_tick = w->tick + 24u;
            mo->jag_clock = w->tick + 4u;
            int jx = 1394, jy = 9628;
            if (!world_boss_tile_open(w, jx, jy, 0)) jx = 1390, jy = 9632;
            mo->jag_safe_x = (uint16_t)jx;
            mo->jag_safe_y = (uint16_t)(jy - 1);
            mo->helper_slot = nm_spawn_npc(w, target, NM_ROLE_MOON_JAGUAR, NM_MOON_BLOOD, NM_NPC_BLOOD_JAGUAR,
                                           jx, jy, 2, 100, &NM_STATS_JAGUAR, 1);
        }
    } else if (m == NM_MOON_BLUE) {
        if (sp == 0) {
            /* Weapon Freeze + Icicle Shatter (20 ticks) */
            mo->phase = NM_MOON_SP1;
            mo->phase_end_tick = w->tick + 20u;
            mo->sub_tick = w->tick + 4u;
            uint16_t wep = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
            if (wep != OSRS_OBJ_NONE) {
                mo->frozen_agent = target;
                mo->frozen_weapon = wep;
                mo->frozen_vars = a->worn.vars[OSRS_WEARPOS_RIGHT_HAND];
                a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
                a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 0;
                a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 0;
                a->worn.rev = osrs_rev_next(a->worn.rev);
            }
            int ix = 1442, iy = 9676;
            mo->helper_slot = nm_spawn_npc(w, target, NM_ROLE_MOON_ICICLE, NM_MOON_BLUE, NM_NPC_FROZEN_WEAPONS,
                                           ix, iy, 1, 30, &NM_STATS_TRIVIAL, 1);
            mo->spike_n = 1;
            mo->spike_x[0] = (uint16_t)a->p.x;
            mo->spike_y[0] = (uint16_t)a->p.y;
        } else {
            /* Frost Storm: extinguish 2 braziers + spawn 4 moving tornadoes (24 ticks) */
            mo->phase = NM_MOON_SP2;
            mo->phase_end_tick = w->tick + 24u;
            mo->sub_tick = w->tick + 5u;
            mo->brazier_lit[0] = 0;
            mo->brazier_lit[1] = 0;
            static const uint16_t TINIT[4][2] = {{1436, 9676}, {1446, 9676}, {1436, 9684}, {1446, 9684}};
            static const int8_t TDIR[4][2] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
            for (int t = 0; t < 4; t++) {
                mo->tornado_x[t] = TINIT[t][0];
                mo->tornado_y[t] = TINIT[t][1];
                mo->tornado_dx[t] = TDIR[t][0];
                mo->tornado_dy[t] = TDIR[t][1];
            }
        }
    } else {
        if (sp == 0) {
            /* Eclipse Clone Parry: 5 clones, 3 ticks each = 15 ticks */
            mo->phase = NM_MOON_SP1;
            mo->phase_end_tick = w->tick + 15u;
            mo->sub_tick = w->tick + 3u;
            mo->clone_step = 0;
            mo->clone_agent = target;
            world_occupy(w, ar->boss_x, ar->boss_y, 0, 5, 1, 0);
            world_agent_place(w, target, 1490, 9634, 0);
            a->frozen_until = w->tick + 15u;
            a->route_n = a->route_i = 0;
            nm_moon_spawn_clone(w, mo, target, st);
        } else {
            /* Searing Sun Orb + Moon Shield Walk (20 ticks) */
            mo->phase = NM_MOON_SP2;
            mo->phase_end_tick = w->tick + 20u;
            mo->sub_tick = w->tick + 2u;
            mo->shield_step = 0;
            nm_moon_circle_pos(NM_MOON_ECLIPSE, 0, &mo->shield_x, &mo->shield_y);
            mo->helper_slot = nm_spawn_npc(w, target, NM_ROLE_MOON_SHIELD, NM_MOON_ECLIPSE, NM_NPC_MOON_SHIELD,
                                           mo->shield_x, mo->shield_y, 2, 100, &NM_STATS_TRIVIAL, 0);
            world_agent_place(w, target, mo->shield_x, mo->shield_y, 0);
        }
    }
}

static inline void nm_moon_standard_attack(World* w, struct WorldNexMoons* nm, NmMoon* mo, uint32_t target, uint32_t* st) {
    WorldAgent* a = &w->agents[target];
    WorldWorn worn = world_worn(a);
    int att = osrs_npc_attack_roll(258, 100);
    int melee_style = mo->moon_id == NM_MOON_BLOOD ? MELEE_STYLE_SLASH
                    : mo->moon_id == NM_MOON_BLUE  ? MELEE_STYLE_CRUSH
                                                   : MELEE_STYLE_STAB;
    int def = world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, melee_style);
    static const int MAXH[3] = {4, 8, 20};
    int hits[3] = {0, 0, 0};
    int total_dmg = 0;
    /* Authentic 3-hit cascade: missing any hit causes remaining hits in stack to miss */
    for (int h = 0; h < 3; h++) {
        int acc = 0;
        int d = encounter_npc_roll_attack_ex(att, def, MAXH[h], 0, st, &acc);
        if (!acc) break;
        hits[h] = d;
        total_dmg += d;
    }
    if (total_dmg > 0) {
        world_boss_damage_agent(w, target, total_dmg, mo->boss_npc, 1);
        if (mo->moon_id == NM_MOON_BLOOD) {
            /* Blood Moon curselife: 1x hit1, 2x hit2, 5x hit3 (min 30, cap 50 on hit3) */
            int heal = hits[0] + 2 * hits[1];
            if (hits[2] > 0) {
                int h3 = 5 * hits[2];
                if (h3 < 30) h3 = 30;
                if (h3 > 50) h3 = 50;
                heal += h3;
            }
            world_boss_heal_npc(w, mo->boss_npc, heal, NM_MOON_MAX_HP);
            mo->boss_healed += (uint32_t)heal;
        } else if (mo->moon_id == NM_MOON_BLUE) {
            /* Blue Moon Chill stacks (up to 10; 10 -> frostbite skips next attack) */
            uint8_t add = (uint8_t)(hits[2] > 0 ? 3 : hits[1] > 0 ? 2 : 1);
            uint8_t nc = (uint8_t)(nm->moon_chill[target] + add);
            if (nc >= 10) {
                nm->moon_chill[target] = 0;
                w_set_action_delay(w, target, 4u);
            } else {
                nm->moon_chill[target] = nc;
            }
        } else {
            /* Eclipse Moon Curse Shield stacks (up to 5) */
            uint8_t add = (uint8_t)(hits[1] > 0 ? 2 : 1);
            uint8_t nc = (uint8_t)(nm->moon_curse[target] + add);
            nm->moon_curse[target] = nc > 5 ? 5 : nc;
        }
    }
    mo->circle_attacks++;
    if (mo->circle_attacks >= 2) {
        mo->circle_attacks = 0;
        mo->circle_idx = (uint8_t)((mo->circle_idx + 1) & 7);
        nm_moon_circle_pos(mo->moon_id, mo->circle_idx, &mo->circle_x, &mo->circle_y);
    }
}

__attribute__((cold, noinline)) static void nm_moon_tick_one(World* w, struct WorldNexMoons* nm, int m) {
    NmMoon* mo = &nm->moons[m];
    if (!mo->active) return;

    uint32_t first_agent = WORLD_NO_AGENT;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (nm->in_moon[a] != (uint8_t)(m + 1)) continue;
        WorldAgent* ag = &w->agents[a];
        if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE || nm_moon_at_pos(ag->p.x, ag->p.y, ag->plane) != m) {
            if (mo->frozen_agent == a) nm_moon_restore_weapon(w, mo);
            if (mo->clone_agent == a) ag->frozen_until = 0, mo->clone_agent = WORLD_NO_AGENT;
            nm->in_moon[a] = 0;
            nm->moon_chill[a] = 0;
            nm->moon_curse[a] = 0;
            nm->moon_chip[a] = 0;
            continue;
        }
        if (first_agent == WORLD_NO_AGENT) first_agent = a;
    }
    if (first_agent == WORLD_NO_AGENT) {
        nm_moon_deactivate(w, nm, m);
        return;
    }

    if (mo->phase == NM_MOON_RESPAWN) {
        if (w->tick >= mo->respawn_tick) nm_moon_activate_boss(w, nm, m, first_agent);
        return;
    }

    if (w->combat.npc[mo->boss_npc].hp == 0) {
        nm_moon_on_boss_killed(w, nm, m);
        return;
    }

    /* Per-agent Highlighted Circle chip / Chill decay / Curse burn */
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (nm->in_moon[a] != (uint8_t)(m + 1) || w->tick < nm->moon_tick_cd[a]) continue;
        nm->moon_tick_cd[a] = w->tick + 2u;
        WorldAgent* ag = &w->agents[a];
        if (mo->phase == NM_MOON_NORMAL) {
            if (nm_moon_in_circle(mo, ag)) {
                nm->moon_chip[a] = 0;
                if (m == NM_MOON_BLUE && nm->moon_chill[a] > 0 && ((w->tick >> 1) & 1)) nm->moon_chill[a]--;
                if (m == NM_MOON_ECLIPSE && nm->moon_curse[a] > 0 && ((w->tick >> 1) & 1)) nm->moon_curse[a]--;
            } else {
                if (nm->moon_chip[a] < 4) nm->moon_chip[a]++;
                world_boss_damage_agent(w, a, nm->moon_chip[a], mo->boss_npc, 1);
            }
        }
        if (m == NM_MOON_ECLIPSE && nm->moon_curse[a] > 0 && ((w->tick >> 1) & 1)) {
            world_boss_damage_agent(w, a, 1 + (nm->moon_curse[a] >= 3 ? 1 : 0), mo->boss_npc, 1);
        }
    }

    /* Special phase ticks */
    if (mo->phase != NM_MOON_NORMAL) {
        if (w->tick >= mo->phase_end_tick) {
            nm_moon_finish_special(w, mo);
            return;
        }
        if (m == NM_MOON_BLOOD && mo->phase == NM_MOON_SP1) {
            /* Blood Rain pools */
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (nm->in_moon[a] != (uint8_t)(m + 1)) continue;
                WorldAgent* ag = &w->agents[a];
                for (uint8_t p = 0; p < mo->pool_n; p++) {
                    if (ag->p.x == (int)mo->pool_x[p] && ag->p.y == (int)mo->pool_y[p]) {
                        uint32_t st = world_combat_seed(w, a, NM_RNG_BASE + 70 + p);
                        int dmg = 4 + (int)encounter_rand_int(&st, 7);
                        world_boss_damage_agent(w, a, dmg, mo->boss_npc, 1);
                        world_boss_heal_npc(w, mo->boss_npc, 3 * dmg, NM_MOON_MAX_HP);
                        mo->boss_healed += (uint32_t)(3 * dmg);
                        break;
                    }
                }
            }
            if (w->tick >= mo->sub_tick) {
                mo->sub_tick = w->tick + 4u;
                uint32_t st = world_combat_seed(w, first_agent, NM_RNG_BASE + 71);
                const NmMoonArena* ar = &NM_MOON_ARENAS[NM_MOON_BLOOD];
                mo->pool_n = 0;
                mo->pool_x[mo->pool_n] = (uint16_t)w->agents[first_agent].p.x;
                mo->pool_y[mo->pool_n++] = (uint16_t)w->agents[first_agent].p.y;
                for (int p = 0; p < 5 && mo->pool_n < 8; p++) {
                    int px = ar->boss_x - 3 + (int)encounter_rand_int(&st, 11);
                    int py = ar->boss_y - 3 + (int)encounter_rand_int(&st, 11);
                    if (world_boss_tile_open(w, px, py, 0)) mo->pool_x[mo->pool_n] = (uint16_t)px, mo->pool_y[mo->pool_n++] = (uint16_t)py;
                }
            }
        } else if (m == NM_MOON_BLOOD && mo->phase == NM_MOON_SP2) {
            /* Blood Jaguar lunges every 4 ticks */
            if (mo->helper_slot == NM_NO_SLOT) {
                nm_moon_finish_special(w, mo);
                return;
            }
            if (w->tick >= mo->jag_clock) {
                mo->jag_clock = w->tick + 4u;
                uint32_t ji = nm->npcs[mo->helper_slot].world_idx;
                for (uint32_t a = 0; a < w->agent_count; a++) {
                    if (nm->in_moon[a] != (uint8_t)(m + 1)) continue;
                    WorldAgent* ag = &w->agents[a];
                    if (world_cheb(ag->p.x, ag->p.y, w->npcs[ji].x, w->npcs[ji].y) <= 2 &&
                        (ag->p.x != (int)mo->jag_safe_x || ag->p.y != (int)mo->jag_safe_y)) {
                        uint32_t st = world_combat_seed(w, a, NM_RNG_BASE + 72);
                        int dmg = 5 + (int)encounter_rand_int(&st, 8);
                        world_boss_damage_agent(w, a, dmg, ji, 1);
                        world_boss_heal_npc(w, mo->boss_npc, 3 * dmg, NM_MOON_MAX_HP);
                        mo->boss_healed += (uint32_t)(3 * dmg);
                    }
                }
            }
        } else if (m == NM_MOON_BLUE && mo->phase == NM_MOON_SP1) {
            /* Weapon Freeze + Icicle Shatter + floor spikes */
            if (mo->helper_slot == NM_NO_SLOT) {
                nm_moon_finish_special(w, mo);
                return;
            }
            if (w->tick >= mo->sub_tick) {
                mo->sub_tick = w->tick + 4u;
                for (uint32_t a = 0; a < w->agent_count; a++) {
                    if (nm->in_moon[a] != (uint8_t)(m + 1)) continue;
                    WorldAgent* ag = &w->agents[a];
                    if (mo->spike_n && ag->p.x == (int)mo->spike_x[0] && ag->p.y == (int)mo->spike_y[0])
                        world_boss_damage_agent(w, a, 6, mo->boss_npc, 1);
                }
                mo->spike_x[0] = (uint16_t)w->agents[first_agent].p.x;
                mo->spike_y[0] = (uint16_t)w->agents[first_agent].p.y;
                mo->spike_n = 1;
            }
        } else if (m == NM_MOON_BLUE && mo->phase == NM_MOON_SP2) {
            /* Frost Storm: braziers + moving tornadoes */
            for (int t = 0; t < 4; t++) {
                int nx_t = (int)mo->tornado_x[t] + mo->tornado_dx[t];
                int ny_t = (int)mo->tornado_y[t] + mo->tornado_dy[t];
                if (nx_t < 1433 || nx_t > 1449 || ny_t < 9672 || ny_t > 9688 || !world_boss_tile_open(w, nx_t, ny_t, 0)) {
                    mo->tornado_dx[t] = (int8_t)-mo->tornado_dx[t];
                    mo->tornado_dy[t] = (int8_t)-mo->tornado_dy[t];
                } else {
                    mo->tornado_x[t] = (uint16_t)nx_t;
                    mo->tornado_y[t] = (uint16_t)ny_t;
                }
            }
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (nm->in_moon[a] != (uint8_t)(m + 1)) continue;
                WorldAgent* ag = &w->agents[a];
                for (int b = 0; b < 2; b++) {
                    if (!mo->brazier_lit[b] && world_cheb(ag->p.x, ag->p.y, NM_BLUE_BRAZIER[b][0], NM_BLUE_BRAZIER[b][1]) <= 1)
                        mo->brazier_lit[b] = 1;
                }
                for (int t = 0; t < 4; t++) {
                    if (ag->p.x == (int)mo->tornado_x[t] && ag->p.y == (int)mo->tornado_y[t]) {
                        world_boss_damage_agent(w, a, 6, mo->boss_npc, 1);
                        break;
                    }
                }
            }
            if (mo->brazier_lit[0] && mo->brazier_lit[1]) {
                mo->braziers_cleared++;
                for (uint32_t a = 0; a < w->agent_count; a++)
                    if (nm->in_moon[a] == (uint8_t)(m + 1)) nm->moon_chill[a] /= 2;
                nm_moon_finish_special(w, mo);
                return;
            }
            if (w->tick >= mo->sub_tick) {
                mo->sub_tick = w->tick + 5u;
                int unlit = (!mo->brazier_lit[0] ? 1 : 0) + (!mo->brazier_lit[1] ? 1 : 0);
                world_boss_heal_npc(w, mo->boss_npc, 10 * unlit, NM_MOON_MAX_HP);
                mo->boss_healed += (uint32_t)(10 * unlit);
            }
        } else if (m == NM_MOON_ECLIPSE && mo->phase == NM_MOON_SP1) {
            /* Eclipse Clone Parry: check if player clicked/aimed toward clone, else resolve every 3 ticks */
            if (w->tick >= mo->sub_tick) {
                if (!mo->clone_parried && mo->clone_agent != WORLD_NO_AGENT) {
                    uint32_t st = world_combat_seed(w, mo->clone_agent, NM_RNG_BASE + 80 + mo->clone_step);
                    int dmg = 10 + (int)encounter_rand_int(&st, 11);
                    world_boss_damage_agent(w, mo->clone_agent, dmg, mo->boss_npc, 1);
                }
                mo->clone_step++;
                if (mo->clone_step >= 5 || w->combat.npc[mo->boss_npc].hp == 0) {
                    if (w->combat.npc[mo->boss_npc].hp == 0) nm_moon_on_boss_killed(w, nm, NM_MOON_ECLIPSE);
                    else nm_moon_finish_special(w, mo);
                    return;
                }
                mo->sub_tick = w->tick + 3u;
                uint32_t st = world_combat_seed(w, first_agent, NM_RNG_BASE + 85 + mo->clone_step);
                nm_moon_spawn_clone(w, mo, mo->clone_agent != WORLD_NO_AGENT ? mo->clone_agent : first_agent, &st);
            }
        } else if (m == NM_MOON_ECLIPSE && mo->phase == NM_MOON_SP2) {
            /* Searing Sun Orb + Moon Shield Walk */
            if (w->tick >= mo->sub_tick) {
                mo->sub_tick = w->tick + 2u;
                for (uint32_t a = 0; a < w->agent_count; a++) {
                    if (nm->in_moon[a] != (uint8_t)(m + 1)) continue;
                    WorldAgent* ag = &w->agents[a];
                    if (world_cheb(ag->p.x, ag->p.y, (int)mo->shield_x, (int)mo->shield_y) <= 2) {
                        /* Blocked by Moon Shield: reflects damage onto Eclipse Moon (min 1 HP) */
                        uint32_t st = world_combat_seed(w, a, NM_RNG_BASE + 95 + mo->shield_step);
                        int refl = 8 + (int)encounter_rand_int(&st, 7);
                        WorldNpcCombat* bc = &w->combat.npc[mo->boss_npc];
                        if (bc->hp > 1) {
                            int dealt = refl < bc->hp - 1 ? refl : bc->hp - 1;
                            bc->hp = (uint16_t)(bc->hp - dealt);
    if (dealt > 0) world_npc_damaged_set(w, (uint32_t)(bc - w->combat.npc));
                            nm->moon_dmg[NM_MOON_ECLIPSE][a] += (uint32_t)dealt;
                        }
                        mo->rays_reflected++;
                    } else {
                        world_boss_damage_agent(w, a, 6, mo->boss_npc, 1);
                        uint8_t nc = (uint8_t)(nm->moon_curse[a] + 2);
                        nm->moon_curse[a] = nc > 5 ? 5 : nc;
                        mo->rays_hit++;
                    }
                }
                mo->shield_step = (uint8_t)((mo->shield_step + 1) & 7);
                nm_moon_circle_pos(NM_MOON_ECLIPSE, mo->shield_step, &mo->shield_x, &mo->shield_y);
                if (mo->helper_slot != NM_NO_SLOT) {
                    uint32_t si = nm->npcs[mo->helper_slot].world_idx;
                    world_boss_move_npc(w, si, mo->shield_x, mo->shield_y, 0);
                }
            }
        }
        return;
    }

    /* Standard Moon attack cadence (6 standard attacks then alternating special) */
    if (w->tick >= mo->action_clock) {
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | mo->boss_npc, NM_RNG_BASE + 60 + (uint32_t)m);
        if (mo->attack_count >= 6) {
            mo->attack_count = 0;
            nm_moon_start_special(w, mo, first_agent, &st);
        } else {
            mo->attack_count++;
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (nm->in_moon[a] != (uint8_t)(m + 1)) continue;
                nm_moon_standard_attack(w, nm, mo, a, &st);
            }
            mo->action_clock = w->tick + 6u;
        }
    }
}

/* Lunar Chest: 1..3 Moons -> independent 1/56 unique roll per Moon (~1/19 at 3 Moons) with
   per-set duplicate protection, else 1 / 3 / 6 standard rolls (OSRS Wiki Lunar Chest). */
__attribute__((cold, noinline)) static int world_moons_claim_chest(World* w, uint32_t agent) {
    struct WorldNexMoons* nm = nm_ensure(w);
    uint8_t mask = nm->moons_killed_mask[agent];
    if (!mask) return 0;
    int killed = (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1);
    int got_unique = 0;
    uint32_t chest_n = nm->lunar_chests_opened++;

    for (int m = 0; m < NM_MOON_COUNT; m++) {
        if (!(mask & (1u << m))) continue;
        uint32_t r = (uint32_t)world_rng_below(world_rng(w->seed, w->tick, agent, NM_RNG_BASE + 500u + chest_n * 8u + (uint32_t)m), 56u);
        if (r == 0) {
            uint16_t set_bits = (uint16_t)((nm->moons_log_mask[agent] >> (m * 4)) & 0xFu);
            int cands[4], cn = 0;
            if (set_bits != 0xFu) {
                for (int p = 0; p < 4; p++)
                    if (!(set_bits & (1u << p))) cands[cn++] = p;
            } else {
                for (int p = 0; p < 4; p++) cands[cn++] = p;
            }
            int pick = cands[(int)world_rng_below(world_rng(w->seed, w->tick, agent, NM_RNG_BASE + 600u + chest_n * 8u + (uint32_t)m), (uint64_t)cn)];
            const WorldAgent* ag = &w->agents[agent];
            uint32_t atile = osrs_world_pack_tile((uint32_t)ag->p.x, (uint32_t)ag->p.y, ag->plane);
            world_boss_loot_drop_at(w, agent, NM_LUNAR_UNIQUES[m][pick], 1, atile, 1);
            nm->moons_log_mask[agent] |= (uint16_t)(1u << (m * 4 + pick));
            nm->lunar_uniques_dropped++;
            got_unique = 1;
        }
    }

    if (!got_unique) {
        static const struct { uint16_t obj; uint16_t min_q, max_q; uint8_t weight, noted; } STD[12] = {
            {28991, 72, 120, 5, 0},  /* Atlatl dart */
            {29381, 160, 179, 2, 0}, /* Blessed bone shards */
            {28899, 42, 54, 1, 1},   /* Wyrmling bones (noted) */
            {29378, 6, 12, 3, 1},    /* Sun-kissed bones (noted) */
            {1939, 79, 119, 4, 0},   /* Swamp tar */
            {571, 30, 45, 2, 1},     /* Water orb (noted) */
            {6034, 6, 12, 3, 1},     /* Supercompost (noted) */
            {1761, 15, 25, 3, 1},    /* Soft clay (noted) */
            {205, 12, 18, 3, 1},     /* Grimy harralander (noted) */
            {209, 12, 18, 1, 1},     /* Grimy irit leaf (noted) */
            {5314, 1, 2, 2, 0},      /* Maple seed */
            {5315, 1, 1, 1, 0},      /* Yew seed */
        };
        int rolls = killed == 1 ? 1 : killed == 2 ? 3 : 6;
        uint32_t st = world_combat_seed(w, agent, NM_RNG_BASE + 700u + chest_n * 16u);
        for (int rl = 0; rl < rolls; rl++) {
            int wroll = (int)encounter_rand_int(&st, 30);
            int acc = 0, pick = 0;
            for (int i = 0; i < 12; i++) {
                acc += STD[i].weight;
                if (wroll < acc) { pick = i; break; }
            }
            uint32_t q = STD[pick].min_q + encounter_rand_int(&st, (int)(STD[pick].max_q - STD[pick].min_q + 1u));
            uint16_t oid = STD[pick].noted ? osrs_obj_cert_link(STD[pick].obj) : STD[pick].obj;
            const WorldAgent* ag = &w->agents[agent];
            uint32_t atile = osrs_world_pack_tile((uint32_t)ag->p.x, (uint32_t)ag->p.y, ag->plane);
            world_boss_loot_drop_at(w, agent, oid, q, atile, 1);
        }
    }
    nm->moons_killed_mask[agent] = 0;
    return 1;
}

/* ============================================================================
   ENGINE & COMBAT HOOKS
   ============================================================================ */

static inline const OsrsNpcCombat* world_nex_moons_npc_combat(const World* w, uint32_t i) {
    const struct WorldNexMoons* nm = w->nex_moons;
    uint8_t slot = nm_slot_of(nm, w, i);
    if (slot == NM_NO_SLOT) world_abort("world_nex_moons_npc_combat: unowned npc");
    return &nm->npcs[slot].stats;
}

static inline uint8_t world_nex_moons_npc_attack_op(const World* w, uint32_t i) {
    const struct WorldNexMoons* nm = w->nex_moons;
    if (i < w->s->npc_spawn_count) return 2;
    uint8_t slot = nm_slot_of(nm, w, i);
    return (slot != NM_NO_SLOT && nm->npcs[slot].attackable) ? 2 : 0;
}

static inline int world_nex_moons_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    (void)agent;
    const struct WorldNexMoons* nm = w->nex_moons;
    int sm = nm_static_moon_of(nm, i);
    if (sm >= 0) return nm->moons[sm].phase == NM_MOON_NORMAL;
    uint8_t slot = nm_slot_of(nm, w, i);
    if (slot == NM_NO_SLOT || !nm->npcs[slot].active) return 0;
    const NmNpc* nn = &nm->npcs[slot];
    if (nn->role == NM_ROLE_NEX_BOSS) return nm->nex.phase < NM_NEX_WRATH;
    if (nn->role == NM_ROLE_MOON_BOSS) return nm->moons[nn->sub_idx].phase == NM_MOON_NORMAL;
    return nn->attackable;
}

static inline uint32_t world_nex_moons_attack_delay_extra(const World* w, uint32_t agent) {
    const struct WorldNexMoons* nm = w->nex_moons;
    if (!nm || nm->in_moon[agent] != NM_MOON_BLUE + 1) return 0;
    return (uint32_t)(nm->moon_chill[agent] / 3);
}

static inline int nm_moon_modify_boss_hit(struct WorldNexMoons* nm, const World* w, uint32_t agent, int moon_id, int damage) {
    NmMoon* mo = &nm->moons[moon_id];
    if (mo->phase != NM_MOON_NORMAL) return 0;
    if (damage > 0) {
        damage -= NM_MOON_ARENAS[moon_id].flat_armour;
        if (damage < 1) damage = 1;
        if (nm_moon_in_circle(mo, &w->agents[agent])) {
            damage = (damage * 6) / 5;
            mo->circle_hits++;
        } else {
            damage = damage / 2;
            mo->outside_hits++;
        }
        if (moon_id == NM_MOON_ECLIPSE && nm->moon_curse[agent] > 0) {
            damage = damage * (20 - nm->moon_curse[agent]) / 20;
            if (damage < 1) damage = 1;
        }
    }
    return damage;
}

static inline int world_nex_moons_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit) {
    (void)max_hit;
    struct WorldNexMoons* nm = w->nex_moons;
    int sm = nm_static_moon_of(nm, i);
    if (sm >= 0) return nm_moon_modify_boss_hit(nm, w, agent, sm, damage);

    uint8_t slot = nm_slot_of(nm, w, i);
    if (slot == NM_NO_SLOT) return damage;
    NmNpc* nn = &nm->npcs[slot];
    if (nn->role == NM_ROLE_NEX_BOSS) {
        NmNex* nx = &nm->nex;
        if (nx->phase >= NM_NEX_WRATH) return 0;
        if (nx->phase == NM_NEX_ZAROS && nx->overhead == NM_NEX_OH_DEFLECT_MELEE && style == ATTACK_STYLE_MELEE && damage > 0) {
            int refl = damage / 2;
            if (refl < 1) refl = 1;
            world_boss_damage_agent(w, agent, refl, i, 1);
            nx->deflect_reflected += (uint32_t)refl;
            damage = (damage * 3) / 5;
        }
        return damage;
    }
    if (nn->role == NM_ROLE_NEX_MAGE) {
        if (!nn->attackable) return 0;
        return damage > 0 ? damage + 2 : 0; /* Flat armour -2 */
    }
    if (nn->role == NM_ROLE_NEX_STALAGMITE || nn->role == NM_ROLE_MOON_ICICLE) {
        return damage < 15 ? 15 : damage; /* Smashable ice: guaranteed heavy hit */
    }
    if (nn->role == NM_ROLE_MOON_CLONE) {
        nm_eclipse_do_parry(w, nm, &nm->moons[NM_MOON_ECLIPSE], agent);
        return 0;
    }
    if (nn->role == NM_ROLE_MOON_BOSS) return nm_moon_modify_boss_hit(nm, w, agent, nn->sub_idx, damage);
    return damage;
}

static inline void world_nex_moons_land_hit(World* w, uint32_t agent, uint32_t i, int damage) {
    struct WorldNexMoons* nm = w->nex_moons;
    int sm = nm_static_moon_of(nm, i);
    if (sm >= 0) {
        NmMoon* mo = &nm->moons[sm];
        if (mo->phase != NM_MOON_NORMAL) return;
        int dealt = world_boss_damage_npc(w, i, damage);
        nm->moon_dmg[sm][agent] += (uint32_t)dealt;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
        if (!w->combat.npc[i].hp) nm_moon_on_boss_killed(w, nm, sm);
        return;
    }

    uint8_t slot = nm_slot_of(nm, w, i);
    if (slot == NM_NO_SLOT || !nm->npcs[slot].active) return;
    NmNpc* nn = &nm->npcs[slot];
    WorldNpcCombat* c = &w->combat.npc[i];

    if (nn->role == NM_ROLE_NEX_BOSS) {
        NmNex* nx = &nm->nex;
        if (nx->phase >= NM_NEX_WRATH) return;
        /* Blood Siphon: all damage heals Nex instead */
        if (w->tick < nx->siphon_end_tick && damage > 0) {
            world_boss_heal_npc(w, i, damage, NM_NEX_MAX_HP);
            nx->siphon_healed += (uint32_t)damage;
            world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, 0, WORLD_SWING_WEAPON, 0, 0);
            return;
        }
        uint16_t floor_hp = (nx->phase < NM_NEX_ZAROS && !(nx->mage_dead & (1u << nx->phase))) ? NM_NEX_PHASE_HP[nx->phase] : 0;
        uint16_t avail = c->hp > floor_hp ? (uint16_t)(c->hp - floor_hp) : 0;
        int dealt = damage < (int)avail ? damage : (int)avail;
        c->hp = (uint16_t)(c->hp - dealt);
        if (dealt > 0) world_npc_damaged_set(w, i);
        nx->dmg[agent] += (uint32_t)dealt;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
        nm_nex_check_phase_advance(w, nx);
        if (!c->hp && nx->phase == NM_NEX_ZAROS) {
            nx->phase = NM_NEX_WRATH;
            nx->wrath_tick = w->tick + NM_NEX_WRATH_TICKS;
            world_npc_show(w, i, NM_NPC_NEX_DYING);
        }
        return;
    }

    if (nn->role == NM_ROLE_NEX_MAGE) {
        if (!nn->attackable) return;
        int dealt = world_boss_damage_npc(w, i, damage);
        nm->nex.dmg[agent] += (uint32_t)dealt;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
        if (!c->hp) nm_nex_on_mage_dead(w, &nm->nex, nn->sub_idx);
        return;
    }

    if (nn->role == NM_ROLE_NEX_REAVER) {
        world_boss_land_weapon_hit(w, agent, i, damage);
        if (!c->hp) {
            int r = nn->sub_idx;
            nm_despawn_slot(w, slot);
            nm->nex.reaver_slot[r] = NM_NO_SLOT;
        }
        return;
    }

    if (nn->role == NM_ROLE_NEX_STALAGMITE) {
        world_boss_land_weapon_hit(w, agent, i, damage);
        if (!c->hp) {
            NmNex* nx = &nm->nex;
            if (nx->prison_agent != WORLD_NO_AGENT) w->agents[nx->prison_agent].frozen_until = 0;
            nx->prison_active = 0;
            nx->prison_agent = WORLD_NO_AGENT;
            nx->prisons_broken++;
            nm_despawn_slot(w, slot);
            nx->stalagmite_slot = NM_NO_SLOT;
        }
        return;
    }

    if (nn->role == NM_ROLE_MOON_JAGUAR) {
        int dealt = world_boss_land_weapon_hit(w, agent, i, damage);
        if (dealt > 0) world_gear_agent_heal(&w->agents[agent], dealt, 0);
        if (!c->hp) {
            NmMoon* mo = &nm->moons[NM_MOON_BLOOD];
            mo->jaguars_killed++;
            nm_despawn_slot(w, slot);
            mo->helper_slot = NM_NO_SLOT;
        }
        return;
    }

    if (nn->role == NM_ROLE_MOON_ICICLE) {
        world_boss_land_weapon_hit(w, agent, i, damage);
        if (!c->hp) {
            NmMoon* mo = &nm->moons[NM_MOON_BLUE];
            mo->icicles_shattered++;
            nm_moon_restore_weapon(w, mo);
            nm_despawn_slot(w, slot);
            mo->helper_slot = NM_NO_SLOT;
        }
        return;
    }

    if (nn->role == NM_ROLE_MOON_BOSS) {
        int m = nn->sub_idx;
        int dealt = world_boss_damage_npc(w, i, damage);
        nm->moon_dmg[m][agent] += (uint32_t)dealt;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
        if (!c->hp) nm_moon_on_boss_killed(w, nm, m);
    }
}

static inline void world_nex_moons_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage) {
    if (damage <= 0) return;
    struct WorldNexMoons* nm = w->nex_moons;
    uint8_t slot = nm_slot_of(nm, w, source);
    if (slot == NM_NO_SLOT) return;
    NmNpc* nn = &nm->npcs[slot];
    if (nn->role != NM_ROLE_NEX_BOSS) return;
    NmNex* nx = &nm->nex;
    if (nx->phase == NM_NEX_BLOOD) {
        world_boss_heal_npc(w, source, damage / 4, NM_NEX_MAX_HP);
    } else if (nx->phase == NM_NEX_ZAROS) {
        if (nx->overhead == NM_NEX_OH_SOULSPLIT) {
            world_boss_heal_npc(w, source, damage, NM_NEX_MAX_HP);
            nx->soulsplit_healed += (uint32_t)damage;
        }
        /* Turmoil stat drain on hit */
        WorldAgent* a = &w->agents[agent];
        nm_drain_stat(a, OSRS_SKILL_ATTACK, 2, 1);
        nm_drain_stat(a, OSRS_SKILL_STRENGTH, 2, 1);
        nm_drain_stat(a, OSRS_SKILL_DEFENCE, 2, 1);
    }
}

static inline int world_nex_moons_on_agent_death(World* w, uint32_t agent) {
    struct WorldNexMoons* nm = w->nex_moons;
    int nex = nm->nex.in_nex[agent] && nm_in_nex_arena(&w->agents[agent]);
    if (nex) world_retrieval_store(w, agent, WORLD_RETRIEVAL_NEX, 100000);
    nm_nex_clear_agent(w, &nm->nex, agent);
    if (nm->in_moon[agent]) {
        int m = (int)nm->in_moon[agent] - 1;
        NmMoon* mo = &nm->moons[m];
        if (mo->frozen_agent == agent) nm_moon_restore_weapon(w, mo);
        if (mo->clone_agent == agent) mo->clone_agent = WORLD_NO_AGENT;
        nm->in_moon[agent] = 0;
        nm->moon_chill[agent] = 0;
        nm->moon_curse[agent] = 0;
        nm->moon_chip[agent] = 0;
    }
    return nex;
}

static inline uint16_t world_nex_moons_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == NM_LOC_NEX_RETRIEVAL && t->op == 1) return WORLD_SCRIPT_NEX_MOONS;
        if (cid == NM_LOC_NEX_BARRIER_MULTI || (cid >= NM_LOC_NEX_BARRIER_FIRST && cid <= NM_LOC_NEX_BARRIER_LAST) ||
            cid == NM_LOC_NEX_ALTAR || cid == NM_LOC_MOON_BLOOD_STATUE || cid == NM_LOC_MOON_BLUE_STATUE ||
            cid == NM_LOC_MOON_ECLIPSE_STATUE || cid == NM_LOC_MOON_ESCAPE_1 || cid == NM_LOC_MOON_ESCAPE_2 ||
            cid == NM_LOC_LUNAR_CHEST_CLOSED || cid == NM_LOC_LUNAR_CHEST_OPEN)
            return WORLD_SCRIPT_NEX_MOONS;
    }
    return WORLD_SCRIPT_NONE;
}

__attribute__((cold, noinline)) static void world_nex_moons_script(World* w, uint32_t agent, const WorldTarget* t) {
    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    WorldAgent* a = &w->agents[agent];
    if (cid == NM_LOC_NEX_BARRIER_MULTI || (cid >= NM_LOC_NEX_BARRIER_FIRST && cid <= NM_LOC_NEX_BARRIER_LAST)) {
        if (a->p.x < NM_NEX_X0) (void)world_nex_enter(w, agent);
        else world_nex_leave(w, agent);
    } else if (cid == NM_LOC_NEX_RETRIEVAL && t->op == 1) {
        world_retrieval_reclaim(w, agent, WORLD_RETRIEVAL_NEX);
    } else if (cid == NM_LOC_NEX_ALTAR) {
        struct WorldNexMoons* nm = nm_ensure(w);
        if (t->op == 2) {
            world_nex_leave(w, agent);
        } else if (w->tick >= nm->nex.altar_cd[agent]) {
            a->p.current[OSRS_SKILL_PRAYER] = a->p.base[OSRS_SKILL_PRAYER];
            nm->nex.altar_cd[agent] = w->tick + NM_NEX_ALTAR_CD;
        }
    } else if (cid == NM_LOC_MOON_BLOOD_STATUE) {
        world_moons_enter(w, agent, NM_MOON_BLOOD);
    } else if (cid == NM_LOC_MOON_BLUE_STATUE) {
        world_moons_enter(w, agent, NM_MOON_BLUE);
    } else if (cid == NM_LOC_MOON_ECLIPSE_STATUE) {
        world_moons_enter(w, agent, NM_MOON_ECLIPSE);
    } else if (cid == NM_LOC_MOON_ESCAPE_1 || cid == NM_LOC_MOON_ESCAPE_2) {
        world_moons_leave(w, agent);
    } else if (cid == NM_LOC_LUNAR_CHEST_CLOSED || cid == NM_LOC_LUNAR_CHEST_OPEN) {
        (void)world_moons_claim_chest(w, agent);
    }
}

__attribute__((cold, noinline)) static void world_nex_moons_agent_logout(World* w, uint32_t agent) {
    struct WorldNexMoons* nm = w->nex_moons;
    if (!nm) return;
    for (int m = 0; m < NM_MOON_COUNT; m++) {
        NmMoon* mo = &nm->moons[m];
        if (mo->frozen_agent == agent) nm_moon_restore_weapon(w, mo);
        if (mo->clone_agent == agent) mo->clone_agent = WORLD_NO_AGENT;
        nm->moon_dmg[m][agent] = 0;
    }
    if (nm->in_moon[agent]) world_moons_leave(w, agent);
    if (nm->nex.in_nex[agent]) world_nex_leave(w, agent);
    if (nm->nex.sac_agent == agent) nm->nex.sac_agent = WORLD_NO_AGENT, nm->nex.sac_active = 0;
    if (nm->nex.prison_agent == agent) nm->nex.prison_agent = WORLD_NO_AGENT, nm->nex.prison_active = 0;
    nm->nex.dmg[agent] = 0;
    nm->nex.zaros_kc[agent] = 0;
    nm->nex.altar_cd[agent] = 0;
    nm->nex.cough_until[agent] = 0;
    nm->nex.cough_next[agent] = 0;
    nm->nex.in_nex[agent] = 0;
    nm->in_moon[agent] = 0;
    nm->moons_killed_mask[agent] = 0;
    nm->moons_log_mask[agent] = 0;
    nm->moon_chill[agent] = 0;
    nm->moon_curse[agent] = 0;
    nm->moon_chip[agent] = 0;
    nm->moon_tick_cd[agent] = 0;
}

__attribute__((cold, noinline)) static void world_nex_moons_tick(World* w) {
    struct WorldNexMoons* nm = w->nex_moons;
    if (!nm) return;
    nm_nex_tick(w, nm);
    for (int m = 0; m < NM_MOON_COUNT; m++) nm_moon_tick_one(w, nm, m);
}

__attribute__((cold, noinline)) static uint64_t world_nex_moons_hash(const World* w, uint64_t h) {
    const struct WorldNexMoons* nm = w->nex_moons;
    if (!nm) return h;
    h = osrs_world_fnv(h, nm, sizeof(*nm) + nm->owned_cap);
    return h;
}

#endif
