#ifndef OSRS_WORLD_BOSS_SKILLING_H
#define OSRS_WORLD_BOSS_SKILLING_H

/* OSRS Skilling Bosses: Wintertodt (50+ FM), Tempoross (35+ Fishing), Zalcano (70+ Mining/Smithing/RC).
   Multi-agent cooperative encounters lazily allocated on w->skilling_boss; zero overhead when inactive. */

enum {
    SKB_MAX_NPCS = 32,
    SKB_NO_SLOT = 0xFF,
    SKB_RNG_BASE = 0x10B00,

    /* ---- Wintertodt constants (plane 0, verified on world-ld4.bin) ---- */
    WT_FM_REQ = 50,
    WT_X0 = 1608,
    WT_X1 = 1652,
    WT_Y0 = 3968,
    WT_Y1 = 4032,
    WT_ENTRY_X = 1630,
    WT_ENTRY_Y = 3970,
    WT_EXIT_X = 1630,
    WT_EXIT_Y = 3962,
    WT_ENERGY_MAX = 10000,
    WT_PYRO_MAX_HP = 24,
    WT_INTERMISSION_TICKS = 20,
    WT_COLD_PERIOD = 12,
    WT_BREAK_PERIOD = 30,
    WT_SNOW_PERIOD = 16,
    WT_SNOW_WARN = 3,
    WT_MAX_SNOW = 8,
    WT_CRATE_Q_MAX = 8,

    /* Wintertodt loc cache IDs */
    WT_LOC_ROOTS = 29311,
    WT_LOC_BRAZIER = 29312,
    WT_LOC_HERB_ROOTS = 29315,
    WT_LOC_CRATE_HAMMER = 29316,
    WT_LOC_CRATE_KNIFE = 29317,
    WT_LOC_CRATE_AXE = 29318,
    WT_LOC_CRATE_TINDER = 29319,
    WT_LOC_CRATE_VIAL = 29320,
    WT_LOC_DOORS = 29322,

    /* Wintertodt NPC cache IDs */
    WT_NPC_PYRO = 7371,
    WT_NPC_PYRO_DOWN = 7372,

    /* Wintertodt item IDs */
    WT_OBJ_ROOT = 20695,
    WT_OBJ_KINDLING = 20696,
    WT_OBJ_REJUV_UNF = 20697,
    WT_OBJ_HERB = 20698,
    WT_OBJ_REJUV_4 = 20699,
    WT_OBJ_REJUV_3 = 20700,
    WT_OBJ_REJUV_2 = 20701,
    WT_OBJ_REJUV_1 = 20702,
    WT_OBJ_CRATE = 20703,
    WT_OBJ_PYRO_GARB = 20704,
    WT_OBJ_PYRO_ROBE = 20706,
    WT_OBJ_PYRO_HOOD = 20708,
    WT_OBJ_PYRO_BOOTS = 20710,
    WT_OBJ_WARM_GLOVES = 20712,
    WT_OBJ_TOME_FIRE_EMPTY = 20716,
    WT_OBJ_BURNT_PAGE = 20718,
    WT_OBJ_BRUMA_TORCH = 20720,
    WT_OBJ_DRAGON_AXE = 6739,
    WT_OBJ_PHOENIX = 20693,

    /* Common tools */
    SKB_OBJ_TINDERBOX = 590,
    SKB_OBJ_KNIFE = 946,
    SKB_OBJ_ROPE = 954,
    SKB_OBJ_HAMMER = 2347,
    SKB_OBJ_BRONZE_AXE = 1351,
    SKB_OBJ_BRONZE_PICK = 1265,
    SKB_OBJ_HARPOON = 311,
    SKB_OBJ_BUCKET = 1925,
    SKB_OBJ_BUCKET_WATER = 1929,

    /* ---- Tempoross constants (plane 0, verified on world-ld4.bin) ---- */
    TEMP_FISH_REQ = 35,
    TEMP_COVE_X = 3137,
    TEMP_COVE_Y = 2840,
    TEMP_ISLAND_X0 = 3022,
    TEMP_ISLAND_X1 = 3068,
    TEMP_ISLAND_Y0 = 2820,
    TEMP_ISLAND_Y1 = 2880,
    TEMP_WEST_SPAWN_X = 3037,
    TEMP_WEST_SPAWN_Y = 2848,
    TEMP_EAST_SPAWN_X = 3057,
    TEMP_EAST_SPAWN_Y = 2848,
    TEMP_ESSENCE_MAX = 200,
    TEMP_ENERGY_MAX = 100,
    TEMP_STORM_MAX = 100,
    TEMP_VULN_TICKS = 24,
    TEMP_WAVE_PERIOD = 45,
    TEMP_WAVE_WARN = 5,
    TEMP_FIRE_PERIOD = 28,
    TEMP_MAX_FIRES = 4,

    /* Tempoross loc cache IDs */
    TEMP_LOC_HAMMERS = 40964,
    TEMP_LOC_ROPES = 40965,
    TEMP_LOC_BUCKETS = 40966,
    TEMP_LOC_HARPOONS = 40967,
    TEMP_LOC_PUMP = 41000,
    TEMP_LOC_PUMP_DOCK = 41004,
    TEMP_LOC_SHRINE = 41236,
    TEMP_LOC_FERRY = 41305,
    TEMP_LOC_MAST_W = 41352,
    TEMP_LOC_MAST_E = 41353,
    TEMP_LOC_TOTEM_N = 41354,
    TEMP_LOC_TOTEM_S = 41355,
    TEMP_LOC_REWARD_POOL = 41356,

    /* Tempoross NPC cache IDs */
    TEMP_NPC_SPOT = 10568,
    TEMP_NPC_SPOT_DOUBLE = 10569,
    TEMP_NPC_POOL_INACTIVE = 10570,
    TEMP_NPC_POOL_ACTIVE = 10571,
    TEMP_NPC_BOSS = 10574,
    TEMP_NPC_BOSS_ENRAGED = 10575,
    TEMP_NPC_AMMO_0 = 10576,
    TEMP_NPC_AMMO_1 = 10577,
    TEMP_NPC_AMMO_2 = 10578,
    TEMP_NPC_AMMO_3 = 10579,
    TEMP_NPC_FIRE = 8643, /* Authentic Fire (Tempoross Cove) NPC; 10580 is Lightning cloud */

    /* Tempoross item IDs */
    TEMP_OBJ_RAW_FISH = 25564,
    TEMP_OBJ_COOKED_FISH = 25565,
    TEMP_OBJ_CRYS_FISH = 25566,
    TEMP_OBJ_BIG_FISH = 25559,
    TEMP_OBJ_TOME_WATER_EMPTY = 25576,
    TEMP_OBJ_SOAKED_PAGE = 25578,
    TEMP_OBJ_TACKLE_BOX = 25580,
    TEMP_OBJ_FISH_BARREL = 25582,
    TEMP_OBJ_SPIRIT_FLAKES = 25588,
    TEMP_OBJ_CASKET = 25590,
    TEMP_OBJ_TINY_TEMPOR = 25602,
    TEMP_OBJ_DRAGON_HARPOON = 21028,

    /* ---- Zalcano constants (plane 0, verified on world-ld4.bin) ---- */
    ZALC_SKILL_REQ = 70,
    ZALC_X0 = 3022,
    ZALC_X1 = 3045,
    ZALC_Y0 = 6037,
    ZALC_Y1 = 6061,
    ZALC_ENTRY_X = 3033,
    ZALC_ENTRY_Y = 6060,
    ZALC_LOBBY_X = 3033,
    ZALC_LOBBY_Y = 6064,
    ZALC_PRIF_EXIT_X = 3282,
    ZALC_PRIF_EXIT_Y = 6059,
    ZALC_MAX_HP = 1000,
    ZALC_SHIELD_BASE = 300,
    ZALC_GOLEM_HP = 60,
    ZALC_DOWN_TICKS = 24,
    ZALC_RESPAWN_TICKS = 20,
    ZALC_ROCK_ROTATE = 28,
    ZALC_BOULDER_PERIOD = 12,
    ZALC_BOULDER_WARN = 3,
    ZALC_SYMBOL_PERIOD = 24,
    ZALC_MAX_BOULDERS = 8,

    /* Zalcano loc cache IDs */
    ZALC_LOC_ROCK_GLOW = 36192,
    ZALC_LOC_ROCK_DULL = 36194,
    ZALC_LOC_FURNACE = 36195,
    ZALC_LOC_ALTAR = 36196,
    ZALC_LOC_EXIT_PAD = 36197,
    ZALC_LOC_ENTER_PAD = 36198,
    ZALC_LOC_BARRIER = 36201,

    /* Zalcano NPC IDs (< OSRS_NPC_ID_LIMIT) */
    ZALC_NPC_BOSS = 9049,
    ZALC_NPC_DOWNED = 9050,
    ZALC_NPC_GOLEM = 9051,
    ZALC_NPC_ROCK_GLOW = 11783, /* Valid NPC ID proxy for glowing tephra rock (loc 36192) */
    ZALC_NPC_ROCK_DULL = 11782, /* Valid NPC ID proxy for depleted tephra rock (loc 36194) */

    /* Zalcano item IDs */
    ZALC_OBJ_TEPHRA = 23905,
    ZALC_OBJ_REFINED = 23906,
    ZALC_OBJ_IMBUED = 23907,
    ZALC_OBJ_SHARD = 23908,
    ZALC_OBJ_TOOL_SEED = 23953,
    ZALC_OBJ_CRYSTAL_SHARD = 23962,
    ZALC_OBJ_SMOLCANO = 23760,
    ZALC_OBJ_UNCUT_ONYX = 6571,
    ZALC_OBJ_ONYX_TIPS = 9194,
};

typedef enum {
    SKB_ROLE_NONE = 0,
    SKB_ROLE_TEMP_BOSS,
    SKB_ROLE_TEMP_POOL,
    SKB_ROLE_TEMP_AMMO,
    SKB_ROLE_TEMP_SPOT,
    SKB_ROLE_TEMP_FIRE,
    SKB_ROLE_ZALC_ROCK,
    SKB_ROLE_ZALC_GOLEM,
} SkbNpcRole;

typedef enum {
    WT_BRAZIER_UNLIT = 0,
    WT_BRAZIER_LIT = 1,
    WT_BRAZIER_BROKEN = 2,
} WtBrazierState;

typedef enum {
    TEMP_PHASE_IDLE = 0,
    TEMP_PHASE_ACTIVE = 1,
    TEMP_PHASE_VULNERABLE = 2,
} TempPhase;

typedef enum {
    ZALC_PHASE_IDLE = 0,
    ZALC_PHASE_SHIELDED = 1,
    ZALC_PHASE_DOWNED = 2,
    ZALC_PHASE_RESPAWN = 3,
} ZalcPhase;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id, max_hp;
    uint8_t role, sub_idx, attackable, active;
} SkbNpc;

typedef struct {
    uint8_t active, intermission, pad0, pad1;
    uint16_t energy;
    uint32_t intermission_end, cold_tick, break_tick, snow_tick;
    uint8_t brazier[4];
    uint8_t pyro_hp[4];
    uint32_t pyro_static_idx[4];
    uint16_t snow_x[WT_MAX_SNOW], snow_y[WT_MAX_SNOW];
    uint32_t snow_due[WT_MAX_SNOW];
    uint8_t snow_n;
    uint8_t in_wt[WORLD_MEGA_MAX_AGENTS];
    uint32_t points[WORLD_MEGA_MAX_AGENTS];
    uint16_t crate_rolls[WORLD_MEGA_MAX_AGENTS];
    uint8_t crate_q[WORLD_MEGA_MAX_AGENTS][WT_CRATE_Q_MAX];
    uint8_t crate_q_head[WORLD_MEGA_MAX_AGENTS];
    uint8_t crate_q_n[WORLD_MEGA_MAX_AGENTS];
    uint8_t pyro_mask[WORLD_MEGA_MAX_AGENTS];
    uint32_t action_cd[WORLD_MEGA_MAX_AGENTS];
    uint32_t rounds_won, crates_awarded, crates_opened, uniques_dropped;
    uint32_t braziers_lit, braziers_broken, braziers_repaired, pyros_healed;
    uint32_t roots_chopped, kindling_fletched, roots_fed, kindling_fed;
    uint32_t snowfalls_hit, snowfalls_dodged, cold_hits;
} SkbWintertodt;

typedef struct {
    uint8_t active, phase, double_spot, wave_warn;
    uint8_t boss_slot, pool_slot, spot_slot[4], ammo_slot[4], fire_slot[TEMP_MAX_FIRES];
    uint16_t essence, energy, storm;
    uint16_t ammo_raw[4], ammo_cooked[4];
    uint16_t fire_x[TEMP_MAX_FIRES], fire_y[TEMP_MAX_FIRES];
    uint32_t vuln_end, wave_tick, wave_due, fire_tick, cannon_tick, spot_shift_tick, storm_tick;
    uint8_t in_temp[WORLD_MEGA_MAX_AGENTS];
    uint8_t tethered[WORLD_MEGA_MAX_AGENTS];
    uint16_t tether_x[WORLD_MEGA_MAX_AGENTS], tether_y[WORLD_MEGA_MAX_AGENTS];
    uint32_t points[WORLD_MEGA_MAX_AGENTS];
    uint16_t permits[WORLD_MEGA_MAX_AGENTS];
    uint32_t action_cd[WORLD_MEGA_MAX_AGENTS];
    uint32_t rounds_won, wipes, permits_awarded, rewards_claimed, uniques_dropped;
    uint32_t fish_caught, double_catches, fish_cooked, cannon_shots, pool_hits;
    uint32_t waves_survived, waves_swept, fires_spawned, fires_doused;
} SkbTempoross;

typedef struct {
    uint8_t active, phase, glowing_rock, golem_slot;
    uint8_t rock_slot[4];
    uint8_t boulder_n, pad0, pad1;
    uint16_t hp, shield, shield_max;
    uint32_t boss_static_idx;
    uint32_t down_end, respawn_end, rock_tick, boulder_tick, symbol_tick, golem_tick, orange_tick;
    uint16_t boulder_x[ZALC_MAX_BOULDERS], boulder_y[ZALC_MAX_BOULDERS];
    uint32_t boulder_due[ZALC_MAX_BOULDERS];
    uint16_t blue_x[2], blue_y[2], orange_x[2], orange_y[2];
    uint8_t in_zalc[WORLD_MEGA_MAX_AGENTS];
    uint32_t shield_dmg[WORLD_MEGA_MAX_AGENTS];
    uint32_t hp_dmg[WORLD_MEGA_MAX_AGENTS];
    uint32_t action_cd[WORLD_MEGA_MAX_AGENTS];
    uint32_t kills, mvp_last, uniques_dropped;
    uint32_t tephra_mined, tephra_refined, tephra_imbued, tephra_thrown;
    uint32_t blue_boosted_throws, orange_ticks_hit, boulders_dodged, boulders_hit;
    uint32_t golems_spawned, golems_smashed, golems_healed, boss_mines;
} SkbZalcano;

struct WorldSkillingBoss {
    SkbNpc npcs[SKB_MAX_NPCS];
    SkbWintertodt wt;
    SkbTempoross temp;
    SkbZalcano zalc;
    uint32_t owned_cap;
    uint8_t owned_map[];
};

static const uint16_t WT_BRAZIER_POS[4][2] = {{1620, 3997}, {1620, 4015}, {1638, 3997}, {1638, 4015}};
static const uint16_t WT_PYRO_POS[4][2] = {{1619, 3996}, {1619, 4018}, {1641, 3996}, {1641, 4018}};
static const uint16_t WT_PYRO_SET[4] = {WT_OBJ_PYRO_HOOD, WT_OBJ_PYRO_GARB, WT_OBJ_PYRO_ROBE, WT_OBJ_PYRO_BOOTS};

static const uint16_t TEMP_AMMO_POS[4][2] = {{3037, 2846}, {3037, 2851}, {3057, 2846}, {3057, 2851}};
static const uint16_t TEMP_SPOT_POS[4][2] = {{3035, 2832}, {3041, 2830}, {3036, 2870}, {3042, 2870}};
static const uint16_t TEMP_FIRE_CAND[6][2] = {{3039, 2834}, {3041, 2836}, {3037, 2848}, {3040, 2869}, {3043, 2865}, {3056, 2849}};

static const uint16_t ZALC_ROCK_POS[4][2] = {{3025, 6056}, {3042, 6056}, {3025, 6043}, {3042, 6043}};
static const uint16_t ZALC_SYM_CAND[8][2] = {{3028, 6055}, {3038, 6055}, {3027, 6049}, {3040, 6049},
                                             {3028, 6044}, {3038, 6044}, {3033, 6056}, {3033, 6042}};

static const OsrsNpcCombat SKB_STATS_GOLEM = {
    .att_level = 1, .str_level = 1, .def_level = 1, .magic_level = 1, .ranged_level = 1,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = -40, .def_slash = -40, .def_crush = -40, .def_magic = -40,
    .def_light = -40, .def_standard = -40, .def_heavy = -40,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

/* ---- shared helpers ---- */

static inline uint32_t skb_rand(const World* w, uint32_t entity, uint32_t sub, uint32_t bound) {
    return world_rng_below(world_rng(w->seed, w->tick, entity, SKB_RNG_BASE + sub), bound);
}

static inline void skb_give_noted(World* w, uint32_t agent, uint16_t obj, uint32_t qty) {
    uint16_t cert = osrs_obj_cert_link(obj);
    uint16_t out = (qty > 1 && cert != OSRS_OBJ_NONE && !osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) ? cert : obj;
    w_give(w, agent, out, qty);
}

static inline int skb_harpoon_tier(const WorldAgent* a) {
    static const uint16_t HARPS[] = {23762, 21031, 21028, 10129, 311};
    for (int i = 0; i < 5; i++)
        if (w_has_obj(a, HARPS[i])) return 5 - i;
    return 0;
}

static inline int skb_pickaxe_tier(const WorldAgent* a) {
    static const uint16_t PICKS[] = {23680, 13243, 11920, 1275, 1271, 1273, 1269, 1267, 1265};
    for (int i = 0; i < 9; i++)
        if (w_has_obj(a, PICKS[i])) return 9 - i;
    return 0;
}

typedef struct { uint16_t first, last; } SkbItemRange;
static const SkbItemRange WT_ROUND_ITEMS = {WT_OBJ_ROOT, WT_OBJ_REJUV_1};
static const SkbItemRange TEMP_ROUND_ITEMS = {TEMP_OBJ_RAW_FISH, TEMP_OBJ_CRYS_FISH};
static const SkbItemRange ZALC_ROUND_ITEMS = {ZALC_OBJ_TEPHRA, ZALC_OBJ_IMBUED};

static inline void skb_strip_inventory(World* w, uint32_t agent, SkbItemRange items) {
    for (uint16_t id = items.first; id <= items.last; id++) w_inv_del(w, agent, id, UINT32_MAX);
}

static inline void skb_strip_items(World* w, uint32_t agent, SkbItemRange items) {
    skb_strip_inventory(w, agent, items);
    OsrsObjWorn* worn = &w->agents[agent].worn;
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) {
        if (worn->obj[s] < items.first || worn->obj[s] > items.last) continue;
        worn->obj[s] = OSRS_OBJ_NONE, worn->count[s] = 0, worn->vars[s] = 0;
        worn->rev = osrs_rev_next(worn->rev);
    }
}

/* ---- lazy allocation & NPC ownership ---- */

__attribute__((cold, noinline)) static struct WorldSkillingBoss* skb_ensure(World* w) {
    if (w->skilling_boss) return w->skilling_boss;
    uint32_t oc = w->owned_cap ? w->owned_cap : WORLD_OWNED_NPCS;
    struct WorldSkillingBoss* sb = (struct WorldSkillingBoss*)calloc(1, sizeof(*sb) + oc);
    if (!sb) world_abort("world_skilling_boss allocation failed");
    sb->owned_cap = oc;
    memset(sb->owned_map, SKB_NO_SLOT, oc);

    for (int i = 0; i < 4; i++) {
        sb->wt.pyro_static_idx[i] = WORLD_NONE32;
        sb->wt.pyro_hp[i] = WT_PYRO_MAX_HP;
        sb->temp.spot_slot[i] = SKB_NO_SLOT;
        sb->temp.ammo_slot[i] = SKB_NO_SLOT;
        sb->zalc.rock_slot[i] = SKB_NO_SLOT;
    }
    for (int i = 0; i < TEMP_MAX_FIRES; i++) sb->temp.fire_slot[i] = SKB_NO_SLOT;
    sb->temp.boss_slot = SKB_NO_SLOT;
    sb->temp.pool_slot = SKB_NO_SLOT;
    sb->zalc.golem_slot = SKB_NO_SLOT;
    sb->zalc.boss_static_idx = WORLD_NONE32;
    sb->zalc.mvp_last = WORLD_NO_AGENT;

    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        uint16_t nid = w->s->npc_spawns[i].npc;
        int nx = (int)osrs_world_tile_x(w->s->npc_spawns[i].tile);
        int ny = (int)osrs_world_tile_y(w->s->npc_spawns[i].tile);
        if (nid == WT_NPC_PYRO) {
            for (int b = 0; b < 4; b++)
                if (world_cheb(nx, ny, WT_PYRO_POS[b][0], WT_PYRO_POS[b][1]) <= 2) sb->wt.pyro_static_idx[b] = i;
        } else if (nid == ZALC_NPC_BOSS && nx >= ZALC_X0 && nx <= ZALC_X1 && ny >= ZALC_Y0 && ny <= ZALC_Y1) {
            sb->zalc.boss_static_idx = i;
        }
    }
    w->skilling_boss = sb;
    return sb;
}

static inline uint8_t skb_slot_of(const struct WorldSkillingBoss* sb, const World* w, uint32_t i) {
    if (i < w->s->npc_spawn_count) return SKB_NO_SLOT;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < sb->owned_cap ? sb->owned_map[k] : SKB_NO_SLOT;
}

static inline int world_skilling_boss_owns_npc(const World* w, uint32_t i) {
    const struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return 0;
    if (i >= w->s->npc_spawn_count) return skb_slot_of(sb, w, i) != SKB_NO_SLOT;
    if (sb->zalc.active && sb->zalc.boss_static_idx == i) return 1;
    if (sb->wt.active) {
        for (int b = 0; b < 4; b++)
            if (sb->wt.pyro_static_idx[b] == i) return 1;
    }
    return 0;
}

static inline int world_skilling_boss_has_agent(const World* w, uint32_t agent) {
    const struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb || agent >= w->agent_count) return 0;
    return sb->wt.in_wt[agent] || sb->temp.in_temp[agent] || sb->zalc.in_zalc[agent];
}

static inline uint8_t skb_spawn_npc(World* w, uint32_t owner_agent, uint8_t role, uint8_t sub_idx, uint16_t npc_id,
                                    int x, int y, uint8_t sz, uint16_t max_hp, int attackable) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    int slot = -1;
    for (int s = 0; s < SKB_MAX_NPCS; s++)
        if (!sb->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("skb_spawn_npc: skb npc slots full");

    uint32_t i = world_boss_spawn_npc(w, owner_agent, WBOSS_SKILLING, npc_id, x, y, 0, sz, max_hp, 0);
    uint32_t k = i - w->s->npc_spawn_count;

    SkbNpc* sn = &sb->npcs[slot];
    sn->world_idx = i;
    sn->npc_id = npc_id;
    sn->max_hp = max_hp;
    sn->role = role;
    sn->sub_idx = sub_idx;
    sn->attackable = (uint8_t)attackable;
    sn->active = 1;
    sb->owned_map[k] = (uint8_t)slot;
    return (uint8_t)slot;
}

static inline void skb_despawn_slot(World* w, uint8_t slot) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (slot >= SKB_MAX_NPCS || !sb->npcs[slot].active) return;
    SkbNpc* sn = &sb->npcs[slot];
    uint32_t i = sn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, 0);
    sb->owned_map[k] = SKB_NO_SLOT;
    sn->active = 0;
}

/* ========================================================================
   1. WINTERTODT (50+ Firemaking, multi-agent cooperative)
   ======================================================================== */

static inline int world_wt_warm_count(const WorldAgent* a) {
    int warm = 0;
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) {
        uint16_t id = a->worn.obj[s];
        if (id == OSRS_OBJ_NONE) continue;
        if (id == WT_OBJ_PYRO_GARB || id == WT_OBJ_PYRO_ROBE || id == WT_OBJ_PYRO_HOOD ||
            id == WT_OBJ_PYRO_BOOTS || id == WT_OBJ_WARM_GLOVES || id == WT_OBJ_BRUMA_TORCH ||
            id == 6570 /* Fire cape */ || id == 21295 /* Infernal cape */ || id == 6568 /* Obsidian cape */ ||
            id == 1050 /* Santa hat */ || (id >= 19689 && id <= 19697) /* Clue hunter */) {
            warm++;
            if (warm == 4) break;
        }
    }
    return warm;
}

static inline int wt_lit_count(const SkbWintertodt* wt) {
    int n = 0;
    for (int b = 0; b < 4; b++)
        if (wt->brazier[b] == WT_BRAZIER_LIT && wt->pyro_hp[b] > 0) n++;
    return n;
}

static inline int wt_cold_damage(const WorldAgent* a, int lit_braziers, int mult) {
    int warm = world_wt_warm_count(a);
    int lit = lit_braziers > 3 ? 3 : lit_braziers;
    int fm = a->p.base[OSRS_SKILL_FIREMAKING];
    if (fm < 1) fm = 1;
    int max_hp = a->p.base[OSRS_SKILL_HITPOINTS];
    int factor = 16 - warm - 2 * lit;
    if (factor < 2) factor = 2;
    int dmg = (factor * (max_hp + 1)) / fm;
    if (dmg < 1) dmg = 1;
    return dmg * mult;
}

static inline int wt_brazier_at(int x, int y) {
    int best = 0, best_d = 9999;
    for (int b = 0; b < 4; b++) {
        int d = world_cheb(x, y, WT_BRAZIER_POS[b][0], WT_BRAZIER_POS[b][1]);
        if (d < best_d) best_d = d, best = b;
    }
    return best;
}

static inline void wt_reset_round(World* w, SkbWintertodt* wt) {
    wt->energy = WT_ENERGY_MAX;
    wt->intermission = 0;
    wt->snow_n = 0;
    wt->cold_tick = w->tick + WT_COLD_PERIOD;
    wt->break_tick = w->tick + WT_BREAK_PERIOD;
    wt->snow_tick = w->tick + WT_SNOW_PERIOD;
    for (int b = 0; b < 4; b++) {
        wt->brazier[b] = WT_BRAZIER_UNLIT;
        wt->pyro_hp[b] = WT_PYRO_MAX_HP;
        if (wt->pyro_static_idx[b] != WORLD_NONE32) {
            uint32_t pi = wt->pyro_static_idx[b];
            w->npc_type[pi] = WT_NPC_PYRO;
            w->npcs[pi].flags &= (uint8_t)~WORLD_NPC_CHANGED;
        }
    }
    for (uint32_t a = 0; a < w->agent_count; a++) wt->points[a] = 0;
}

static inline int wt_in_arena(int x, int y, uint8_t plane) {
    return plane == 0 && x >= WT_X0 && x <= WT_X1 && y >= WT_Y0 && y <= WT_Y1;
}

static inline void wt_clear_player(World* w, uint32_t agent) {
    SkbWintertodt* wt = &w->skilling_boss->wt;
    wt->in_wt[agent] = 0;
    wt->points[agent] = 0;
    skb_strip_items(w, agent, WT_ROUND_ITEMS);
}

static inline int world_wt_enter(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_FIREMAKING] < WT_FM_REQ) {
        w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
        return 0;
    }
    struct WorldSkillingBoss* sb = skb_ensure(w);
    SkbWintertodt* wt = &sb->wt;
    if (!wt->active) {
        wt->active = 1;
        wt_reset_round(w, wt);
    }
    wt->in_wt[agent] = 1;
    w_teleport(w, agent, osrs_world_pack_tile(WT_ENTRY_X, WT_ENTRY_Y, 0));
    return 1;
}

static inline void world_wt_leave(World* w, uint32_t agent) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    wt_clear_player(w, agent);
    w_teleport(w, agent, osrs_world_pack_tile(WT_EXIT_X, WT_EXIT_Y, 0));
}

static inline void wt_complete_round(World* w, SkbWintertodt* wt) {
    wt->rounds_won++;
    wt->intermission = 1;
    wt->intermission_end = w->tick + WT_INTERMISSION_TICKS;
    wt->snow_n = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!wt->in_wt[a] || !w->agents[a].placed || w->agents[a].c.life != WORLD_LIFE_ALIVE) continue;
        uint32_t pts = wt->points[a];
        if (pts >= 500) {
            uint32_t fm = (uint32_t)w->agents[a].p.base[OSRS_SKILL_FIREMAKING];
            w_stat_advance(w, a, OSRS_SKILL_FIREMAKING, 1000u * fm);
            uint32_t rolls = 2u + (pts - 500u) / 500u;
            uint32_t rem = (pts - 500u) % 500u;
            if (rem && skb_rand(w, a, 1, 500) < rem) rolls++;
            uint32_t clamped = rolls > 28u ? 28u : rolls;
            int slot = osrs_obj_inv_put(&w->agents[a].inv, WT_OBJ_CRATE, clamped);
            if (slot < 0) {
                world_boss_loot_drop_at(w, a, WT_OBJ_CRATE, 1,
                                        osrs_world_pack_tile((uint32_t)w->agents[a].p.x, (uint32_t)w->agents[a].p.y, w->agents[a].plane), 0);
                if (wt->crate_q_n[a] < WT_CRATE_Q_MAX) {
                    wt->crate_q[a][(wt->crate_q_head[a] + wt->crate_q_n[a]) & (WT_CRATE_Q_MAX - 1)] = (uint8_t)clamped;
                    wt->crate_q_n[a]++;
                }
            }
            wt->crate_rolls[a] = (uint16_t)clamped;
            wt->crates_awarded++;
        }
        skb_strip_items(w, a, WT_ROUND_ITEMS);
        wt->points[a] = 0;
    }
}

__attribute__((cold, noinline)) static int world_wt_open_crate_slot(World* w, uint32_t agent, int inv_slot) {
    WorldAgent* a = &w->agents[agent];
    int slot = -1;
    if (inv_slot >= 0 && inv_slot < OSRS_INVENTORY_SIZE && a->inv.obj[inv_slot] == WT_OBJ_CRATE) {
        slot = inv_slot;
    } else {
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
            if (a->inv.obj[s] == WT_OBJ_CRATE) { slot = s; break; }
        }
    }
    if (slot < 0) return 0;
    struct WorldSkillingBoss* sb = skb_ensure(w);
    SkbWintertodt* wt = &sb->wt;
    uint32_t slot_rolls = a->inv.vars[slot];
    a->inv.obj[slot] = OSRS_OBJ_NONE;
    a->inv.count[slot] = 0;
    a->inv.vars[slot] = 0;
    a->inv.rev = osrs_rev_next(a->inv.rev);

    uint32_t rolls = 2u;
    if (slot_rolls >= 2u) {
        rolls = slot_rolls > 28u ? 28u : slot_rolls;
    } else if (wt->crate_q_n[agent] > 0) {
        uint8_t qv = wt->crate_q[agent][wt->crate_q_head[agent]];
        wt->crate_q_head[agent] = (uint8_t)((wt->crate_q_head[agent] + 1u) & (WT_CRATE_Q_MAX - 1u));
        wt->crate_q_n[agent]--;
        rolls = qv >= 2u ? qv : 2u;
    } else if (wt->crate_rolls[agent] >= 2u) {
        rolls = wt->crate_rolls[agent] > 28u ? 28u : wt->crate_rolls[agent];
        wt->crate_rolls[agent] = 0;
    }
    wt->crates_opened++;

    static const uint16_t HERBS[] = {207, 3051, 219};
    static const uint16_t SEEDS[] = {5295, 5300, 5304, 5315, 5316};
    static const uint16_t ORES[] = {453, 444, 447, 449, 451};
    static const uint16_t LOGS[] = {1515, 1513};
    static const uint16_t GEMS[] = {1623, 1621, 1619, 1617};

    for (uint32_t r = 0; r < rolls; r++) {
        uint32_t sub = 10u + r * 4u;
        if (skb_rand(w, agent, sub, 5000) == 0) {
            w_give(w, agent, WT_OBJ_PHOENIX, 1);
            wt->uniques_dropped++;
            continue;
        }
        if (skb_rand(w, agent, sub + 1, 10000) == 0) {
            w_give(w, agent, WT_OBJ_DRAGON_AXE, 1);
            wt->uniques_dropped++;
            continue;
        }
        if (skb_rand(w, agent, sub + 2, 1000) == 0) {
            w_give(w, agent, WT_OBJ_TOME_FIRE_EMPTY, 1);
            wt->uniques_dropped++;
            continue;
        }
        uint32_t u = skb_rand(w, agent, sub + 3, 150);
        if (u == 0) {
            int piece = -1;
            for (int p = 0; p < 4; p++)
                if (!(wt->pyro_mask[agent] & (1u << p))) { piece = p; break; }
            if (piece < 0) piece = (int)skb_rand(w, agent, sub + 100, 4);
            wt->pyro_mask[agent] |= (uint8_t)(1u << piece);
            w_give(w, agent, WT_PYRO_SET[piece], 1);
            wt->uniques_dropped++;
            continue;
        }
        if (u == 1) {
            w_give(w, agent, WT_OBJ_WARM_GLOVES, 1);
            wt->uniques_dropped++;
            continue;
        }
        if (u == 2) {
            w_give(w, agent, WT_OBJ_BRUMA_TORCH, 1);
            wt->uniques_dropped++;
            continue;
        }
        if (u <= 5) {
            uint32_t qty = 5u + skb_rand(w, agent, sub + 101, 25);
            w_give(w, agent, WT_OBJ_BURNT_PAGE, qty);
            wt->uniques_dropped++;
            continue;
        }
        uint32_t cat = skb_rand(w, agent, sub + 102, 6);
        if (cat == 0) skb_give_noted(w, agent, HERBS[skb_rand(w, agent, sub + 103, 3)], 2u + skb_rand(w, agent, sub + 104, 4));
        else if (cat == 1) w_give(w, agent, SEEDS[skb_rand(w, agent, sub + 103, 5)], 1u + skb_rand(w, agent, sub + 104, 3));
        else if (cat == 2) skb_give_noted(w, agent, ORES[skb_rand(w, agent, sub + 103, 5)], 4u + skb_rand(w, agent, sub + 104, 8));
        else if (cat == 3) skb_give_noted(w, agent, LOGS[skb_rand(w, agent, sub + 103, 2)], 5u + skb_rand(w, agent, sub + 104, 10));
        else if (cat == 4) skb_give_noted(w, agent, GEMS[skb_rand(w, agent, sub + 103, 4)], 1u + skb_rand(w, agent, sub + 104, 4));
        else w_give(w, agent, WORLD_OBJ_COINS, 2000u + skb_rand(w, agent, sub + 103, 4000));
    }
    return (int)rolls;
}

static inline int world_wt_open_crate(World* w, uint32_t agent) {
    return world_wt_open_crate_slot(w, agent, -1);
}

static inline void wt_tick(World* w, SkbWintertodt* wt) {
    if (!wt->active) return;
    int any = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!wt->in_wt[a]) continue;
        WorldAgent* ag = &w->agents[a];
        if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE || !wt_in_arena(ag->p.x, ag->p.y, ag->plane)) {
            wt->in_wt[a] = 0;
            continue;
        }
        any = 1;
    }
    if (!any) {
        wt->active = 0;
        return;
    }
    if (wt->intermission) {
        if (w->tick >= wt->intermission_end) wt_reset_round(w, wt);
        return;
    }

    /* Passive energy drain from lit braziers */
    int lit = wt_lit_count(wt);
    if (lit > 0) {
        uint16_t drain = (uint16_t)(lit * 3);
        wt->energy = wt->energy > drain ? (uint16_t)(wt->energy - drain) : 0;
        if (wt->energy == 0) {
            wt_complete_round(w, wt);
            return;
        }
    }

    /* Resolve telegraphed snowfalls */
    uint8_t keep = 0;
    for (uint8_t s = 0; s < wt->snow_n; s++) {
        if (w->tick >= wt->snow_due[s]) {
            int hit_any = 0;
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (!wt->in_wt[a]) continue;
                WorldAgent* ag = &w->agents[a];
                if (world_cheb(ag->p.x, ag->p.y, wt->snow_x[s], wt->snow_y[s]) <= 1) {
                    world_boss_damage_agent(w, a, wt_cold_damage(ag, lit, 3), WORLD_NONE32, 1);
                    wt->snowfalls_hit++;
                    hit_any = 1;
                }
            }
            if (!hit_any) wt->snowfalls_dodged++;
        } else {
            wt->snow_x[keep] = wt->snow_x[s];
            wt->snow_y[keep] = wt->snow_y[s];
            wt->snow_due[keep] = wt->snow_due[s];
            keep++;
        }
    }
    wt->snow_n = keep;

    /* Ambient cold damage */
    if (w->tick >= wt->cold_tick) {
        wt->cold_tick = w->tick + WT_COLD_PERIOD;
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!wt->in_wt[a]) continue;
            if (skb_rand(w, a, 200, 3) == 0) {
                world_boss_damage_agent(w, a, wt_cold_damage(&w->agents[a], lit, 1), WORLD_NONE32, 1);
                wt->cold_hits++;
            }
        }
    }

    /* Periodic snowfall telegraph */
    if (w->tick >= wt->snow_tick) {
        wt->snow_tick = w->tick + WT_SNOW_PERIOD;
        uint32_t cands[WORLD_MEGA_MAX_AGENTS];
        uint32_t cn = 0;
        for (uint32_t a = 0; a < w->agent_count; a++)
            if (wt->in_wt[a]) cands[cn++] = a;
        if (cn && wt->snow_n < WT_MAX_SNOW) {
            uint32_t pick = cands[skb_rand(w, cn, 201, cn)];
            wt->snow_x[wt->snow_n] = (uint16_t)w->agents[pick].p.x;
            wt->snow_y[wt->snow_n] = (uint16_t)w->agents[pick].p.y;
            wt->snow_due[wt->snow_n] = w->tick + WT_SNOW_WARN;
            wt->snow_n++;
        }
    }

    /* Periodic brazier break / explosion */
    if (w->tick >= wt->break_tick) {
        wt->break_tick = w->tick + WT_BREAK_PERIOD;
        int lit_idx[4], ln = 0;
        for (int b = 0; b < 4; b++)
            if (wt->brazier[b] == WT_BRAZIER_LIT) lit_idx[ln++] = b;
        if (ln > 0) {
            int b = lit_idx[skb_rand(w, (uint32_t)ln, 202, (uint32_t)ln)];
            wt->brazier[b] = WT_BRAZIER_BROKEN;
            wt->braziers_broken++;
            if (wt->pyro_hp[b] > 8) wt->pyro_hp[b] -= 8;
            else {
                wt->pyro_hp[b] = 0;
                if (wt->pyro_static_idx[b] != WORLD_NONE32) {
                    uint32_t pi = wt->pyro_static_idx[b];
                    w->npc_type[pi] = WT_NPC_PYRO_DOWN;
                    w->npcs[pi].flags |= WORLD_NPC_CHANGED;
                }
            }
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (!wt->in_wt[a]) continue;
                WorldAgent* ag = &w->agents[a];
                if (world_cheb(ag->p.x, ag->p.y, WT_BRAZIER_POS[b][0] + 1, WT_BRAZIER_POS[b][1] + 1) <= 3)
                    world_boss_damage_agent(w, a, wt_cold_damage(ag, lit, 2), WORLD_NONE32, 1);
            }
        }
    }
}

static inline void wt_handle_brazier(World* w, uint32_t agent, const WorldTarget* t) {
    struct WorldSkillingBoss* sb = skb_ensure(w);
    SkbWintertodt* wt = &sb->wt;
    if (!wt->active || !wt->in_wt[agent] || wt->intermission) return;
    if (w->tick < wt->action_cd[agent]) return;
    WorldAgent* a = &w->agents[agent];
    int b = wt_brazier_at((int)osrs_world_tile_x(t->tile), (int)osrs_world_tile_y(t->tile));

    if (wt->brazier[b] == WT_BRAZIER_BROKEN) {
        if (!w_has_obj(a, SKB_OBJ_HAMMER)) {
            w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
            return;
        }
        wt->brazier[b] = WT_BRAZIER_UNLIT;
        wt->braziers_repaired++;
        wt->points[agent] += 25;
        w_stat_advance(w, agent, OSRS_SKILL_CONSTRUCTION, 40u * (uint32_t)a->p.base[OSRS_SKILL_CONSTRUCTION]);
        wt->action_cd[agent] = w->tick + 3;
        return;
    }
    if (wt->pyro_hp[b] == 0) return;

    if (wt->brazier[b] == WT_BRAZIER_UNLIT) {
        if (!w_has_obj(a, SKB_OBJ_TINDERBOX) && !w_has_obj(a, WT_OBJ_BRUMA_TORCH)) {
            w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
            return;
        }
        wt->brazier[b] = WT_BRAZIER_LIT;
        wt->braziers_lit++;
        wt->points[agent] += 25;
        w_stat_advance(w, agent, OSRS_SKILL_FIREMAKING, 60u * (uint32_t)a->p.base[OSRS_SKILL_FIREMAKING]);
        wt->action_cd[agent] = w->tick + 3;
        return;
    }

    uint32_t fm = (uint32_t)a->p.base[OSRS_SKILL_FIREMAKING];
    if (osrs_obj_inv_count(&a->inv, WT_OBJ_KINDLING) > 0) {
        w_inv_del(w, agent, WT_OBJ_KINDLING, 1);
        wt->points[agent] += 25;
        wt->kindling_fed++;
        w_stat_advance(w, agent, OSRS_SKILL_FIREMAKING, 38u * fm);
        wt->energy = wt->energy > 80 ? (uint16_t)(wt->energy - 80) : 0;
        wt->action_cd[agent] = w->tick + 3;
    } else if (osrs_obj_inv_count(&a->inv, WT_OBJ_ROOT) > 0) {
        w_inv_del(w, agent, WT_OBJ_ROOT, 1);
        wt->points[agent] += 10;
        wt->roots_fed++;
        w_stat_advance(w, agent, OSRS_SKILL_FIREMAKING, 30u * fm);
        wt->energy = wt->energy > 50 ? (uint16_t)(wt->energy - 50) : 0;
        wt->action_cd[agent] = w->tick + 3;
    }
    if (wt->energy == 0) wt_complete_round(w, wt);
}

static inline void wt_handle_pyro_heal(World* w, uint32_t agent, uint32_t npc_idx) {
    struct WorldSkillingBoss* sb = skb_ensure(w);
    SkbWintertodt* wt = &sb->wt;
    int b = -1;
    for (int k = 0; k < 4; k++)
        if (wt->pyro_static_idx[k] == npc_idx) { b = k; break; }
    if (b < 0) return;
    WorldAgent* a = &w->agents[agent];
    uint16_t pot = OSRS_OBJ_NONE;
    for (uint16_t id = WT_OBJ_REJUV_1; id >= WT_OBJ_REJUV_4; id--)
        if (osrs_obj_inv_count(&a->inv, id) > 0) { pot = id; break; }
    if (pot == OSRS_OBJ_NONE) return;
    w_inv_del(w, agent, pot, 1);
    if (pot < WT_OBJ_REJUV_1) w_give(w, agent, (uint16_t)(pot + 1), 1);
    uint8_t nhp = (uint8_t)(wt->pyro_hp[b] + 8);
    wt->pyro_hp[b] = nhp > WT_PYRO_MAX_HP ? WT_PYRO_MAX_HP : nhp;
    w->npc_type[npc_idx] = WT_NPC_PYRO;
    w->npcs[npc_idx].flags &= (uint8_t)~WORLD_NPC_CHANGED;
    wt->points[agent] += 30;
    wt->pyros_healed++;
}

/* ========================================================================
   2. TEMPOROSS (35+ Fishing, multi-agent cooperative)
   ======================================================================== */

static inline int temp_in_arena(int x, int y, uint8_t plane) {
    return plane == 0 && x >= TEMP_ISLAND_X0 && x <= TEMP_ISLAND_X1 && y >= TEMP_ISLAND_Y0 && y <= TEMP_ISLAND_Y1;
}

static inline void temp_clear_player(World* w, SkbTempoross* tp, uint32_t agent) {
    tp->in_temp[agent] = 0;
    tp->tethered[agent] = 0;
    tp->tether_x[agent] = tp->tether_y[agent] = 0;
    tp->points[agent] = 0;
    skb_strip_items(w, agent, TEMP_ROUND_ITEMS);
}

static inline void temp_despawn_all(World* w, SkbTempoross* tp) {
    if (tp->boss_slot != SKB_NO_SLOT) skb_despawn_slot(w, tp->boss_slot), tp->boss_slot = SKB_NO_SLOT;
    if (tp->pool_slot != SKB_NO_SLOT) skb_despawn_slot(w, tp->pool_slot), tp->pool_slot = SKB_NO_SLOT;
    for (int i = 0; i < 4; i++) {
        if (tp->spot_slot[i] != SKB_NO_SLOT) skb_despawn_slot(w, tp->spot_slot[i]), tp->spot_slot[i] = SKB_NO_SLOT;
        if (tp->ammo_slot[i] != SKB_NO_SLOT) skb_despawn_slot(w, tp->ammo_slot[i]), tp->ammo_slot[i] = SKB_NO_SLOT;
    }
    for (int i = 0; i < TEMP_MAX_FIRES; i++)
        if (tp->fire_slot[i] != SKB_NO_SLOT) skb_despawn_slot(w, tp->fire_slot[i]), tp->fire_slot[i] = SKB_NO_SLOT;
}

static inline void temp_start_round(World* w, SkbTempoross* tp, uint32_t owner_agent) {
    temp_despawn_all(w, tp);
    tp->active = 1;
    tp->phase = TEMP_PHASE_ACTIVE;
    tp->essence = TEMP_ESSENCE_MAX;
    tp->energy = TEMP_ENERGY_MAX;
    tp->storm = 0;
    tp->wave_warn = 0;
    tp->double_spot = 0;
    tp->wave_tick = w->tick + TEMP_WAVE_PERIOD;
    tp->fire_tick = w->tick + TEMP_FIRE_PERIOD;
    tp->cannon_tick = w->tick + 2;
    tp->spot_shift_tick = w->tick + 25;
    tp->storm_tick = w->tick + 3;
    for (int i = 0; i < 4; i++) tp->ammo_raw[i] = tp->ammo_cooked[i] = 0;

    tp->boss_slot = skb_spawn_npc(w, owner_agent, SKB_ROLE_TEMP_BOSS, 0, TEMP_NPC_BOSS, 3043, 2845, 9, 100, 0);
    tp->pool_slot = skb_spawn_npc(w, owner_agent, SKB_ROLE_TEMP_POOL, 0, TEMP_NPC_POOL_INACTIVE, 3045, 2843, 3, 100, 0);
    for (int i = 0; i < 4; i++) {
        uint16_t spot_id = (i == 0) ? TEMP_NPC_SPOT_DOUBLE : TEMP_NPC_SPOT;
        tp->spot_slot[i] = skb_spawn_npc(w, owner_agent, SKB_ROLE_TEMP_SPOT, (uint8_t)i, spot_id,
                                         TEMP_SPOT_POS[i][0], TEMP_SPOT_POS[i][1], 1, 10, 0);
        tp->ammo_slot[i] = skb_spawn_npc(w, owner_agent, SKB_ROLE_TEMP_AMMO, (uint8_t)i, (uint16_t)(TEMP_NPC_AMMO_0 + i),
                                         TEMP_AMMO_POS[i][0], TEMP_AMMO_POS[i][1], 1, 10, 0);
    }
}

static inline int world_temp_enter(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_FISHING] < TEMP_FISH_REQ) {
        w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
        return 0;
    }
    struct WorldSkillingBoss* sb = skb_ensure(w);
    SkbTempoross* tp = &sb->temp;
    if (!tp->active) temp_start_round(w, tp, agent);
    tp->in_temp[agent] = 1;
    tp->tethered[agent] = 0;
    tp->tether_x[agent] = tp->tether_y[agent] = 0;
    tp->points[agent] = 0;
    int east = (agent & 1u) != 0;
    w_teleport(w, agent, osrs_world_pack_tile(east ? TEMP_EAST_SPAWN_X : TEMP_WEST_SPAWN_X,
                                              east ? TEMP_EAST_SPAWN_Y : TEMP_WEST_SPAWN_Y, 0));
    return 1;
}

static inline void world_temp_leave(World* w, uint32_t agent) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    temp_clear_player(w, &sb->temp, agent);
    w_teleport(w, agent, osrs_world_pack_tile(TEMP_COVE_X, TEMP_COVE_Y, 0));
}

static inline void temp_finish_round(World* w, SkbTempoross* tp, int won) {
    if (won) tp->rounds_won++;
    else tp->wipes++;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!tp->in_temp[a]) continue;
        if (won && w->agents[a].placed && w->agents[a].c.life == WORLD_LIFE_ALIVE) {
            uint32_t fl = (uint32_t)w->agents[a].p.base[OSRS_SKILL_FISHING];
            w_stat_advance(w, a, OSRS_SKILL_FISHING, 1000u * fl);
            uint32_t pts = tp->points[a];
            if (pts >= 2000) {
                uint32_t perms = 1u + (pts - 2000u) / 700u;
                uint32_t rem = (pts - 2000u) % 700u;
                if (rem && skb_rand(w, a, 300, 700) < rem) perms++;
                tp->permits[a] = (uint16_t)(tp->permits[a] + perms);
                tp->permits_awarded += perms;
            }
        }
        temp_clear_player(w, tp, a);
        if (w->agents[a].placed) w_teleport(w, a, osrs_world_pack_tile(TEMP_COVE_X, TEMP_COVE_Y, 0));
    }
    temp_despawn_all(w, tp);
    tp->active = 0;
    tp->phase = TEMP_PHASE_IDLE;
}

__attribute__((cold, noinline)) static int world_temp_claim_reward(World* w, uint32_t agent) {
    struct WorldSkillingBoss* sb = skb_ensure(w);
    SkbTempoross* tp = &sb->temp;
    if (tp->permits[agent] == 0) return 0;
    tp->permits[agent]--;
    tp->rewards_claimed++;

    static const uint16_t FISH[] = {363, 383, 395, 389};
    static const uint16_t PLANKS[] = {960, 8778, 8782};

    uint32_t sub = 400u + (tp->rewards_claimed & 0xFFu) * 4u;
    if (skb_rand(w, agent, sub, 8000) == 0) {
        w_give(w, agent, TEMP_OBJ_TINY_TEMPOR, 1);
        tp->uniques_dropped++;
        return 1;
    }
    if (skb_rand(w, agent, sub + 1, 8000) == 0) {
        w_give(w, agent, TEMP_OBJ_DRAGON_HARPOON, 1);
        tp->uniques_dropped++;
        return 1;
    }
    if (skb_rand(w, agent, sub + 2, 1600) == 0) {
        w_give(w, agent, TEMP_OBJ_TOME_WATER_EMPTY, 1);
        tp->uniques_dropped++;
        return 1;
    }
    uint32_t u = skb_rand(w, agent, sub + 3, 400);
    if (u == 0) {
        w_give(w, agent, TEMP_OBJ_FISH_BARREL, 1);
        tp->uniques_dropped++;
        return 1;
    }
    if (u == 1) {
        w_give(w, agent, TEMP_OBJ_TACKLE_BOX, 1);
        tp->uniques_dropped++;
        return 1;
    }
    if (u >= 2 && u <= 9) {
        w_give(w, agent, TEMP_OBJ_SOAKED_PAGE, 5u + skb_rand(w, agent, sub + 20, 25));
        tp->uniques_dropped++;
        return 1;
    }
    if (u >= 10 && u <= 109) {
        w_give(w, agent, TEMP_OBJ_SPIRIT_FLAKES, 32u + skb_rand(w, agent, sub + 21, 33));
        return 1;
    }
    if (u >= 110 && u <= 129) {
        w_give(w, agent, TEMP_OBJ_CASKET, 1);
        return 1;
    }
    uint32_t cat = skb_rand(w, agent, sub + 22, 3);
    if (cat == 0) skb_give_noted(w, agent, FISH[skb_rand(w, agent, sub + 23, 4)], 10u + skb_rand(w, agent, sub + 24, 15));
    else if (cat == 1) skb_give_noted(w, agent, PLANKS[skb_rand(w, agent, sub + 23, 3)], 10u + skb_rand(w, agent, sub + 24, 15));
    else skb_give_noted(w, agent, 401 /* Seaweed */, 15u + skb_rand(w, agent, sub + 23, 20));
    return 1;
}

static inline void temp_open_casket(World* w, uint32_t agent) {
    if (osrs_obj_inv_count(&w->agents[agent].inv, TEMP_OBJ_CASKET) == 0) return;
    w_inv_del(w, agent, TEMP_OBJ_CASKET, 1);
    w_give(w, agent, WORLD_OBJ_COINS, 3000u + skb_rand(w, agent, 490, 7000));
}

static inline void temp_tick(World* w, struct WorldSkillingBoss* sb) {
    SkbTempoross* tp = &sb->temp;
    if (!tp->active) return;

    int any = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!tp->in_temp[a]) continue;
        WorldAgent* ag = &w->agents[a];
        if (!ag->placed || !temp_in_arena(ag->p.x, ag->p.y, ag->plane)) {
            tp->in_temp[a] = 0;
            tp->tethered[a] = 0;
            tp->tether_x[a] = tp->tether_y[a] = 0;
            continue;
        }
        /* Walking/moving away from the mast/totem immediately breaks tether. */
        if (tp->tethered[a] && (ag->p.x != tp->tether_x[a] || ag->p.y != tp->tether_y[a])) {
            tp->tethered[a] = 0;
            tp->tether_x[a] = tp->tether_y[a] = 0;
        }
        any = 1;
    }
    if (!any) {
        temp_despawn_all(w, tp);
        tp->active = 0;
        tp->phase = TEMP_PHASE_IDLE;
        return;
    }

    /* Rotate double-fish spot */
    if (w->tick >= tp->spot_shift_tick) {
        tp->spot_shift_tick = w->tick + 25;
        uint8_t prev = tp->double_spot;
        uint8_t next = (uint8_t)((prev + 1u + skb_rand(w, prev, 310, 3)) & 3u);
        tp->double_spot = next;
        if (tp->spot_slot[prev] != SKB_NO_SLOT) {
            uint32_t idx = sb->npcs[tp->spot_slot[prev]].world_idx;
            sb->npcs[tp->spot_slot[prev]].npc_id = TEMP_NPC_SPOT;
            w->npc_type[idx] = TEMP_NPC_SPOT;
        }
        if (tp->spot_slot[next] != SKB_NO_SLOT) {
            uint32_t idx = sb->npcs[tp->spot_slot[next]].world_idx;
            sb->npcs[tp->spot_slot[next]].npc_id = TEMP_NPC_SPOT_DOUBLE;
            w->npc_type[idx] = TEMP_NPC_SPOT_DOUBLE;
        }
    }

    /* Vulnerable phase: Spirit Pool open, storm paused */
    if (tp->phase == TEMP_PHASE_VULNERABLE) {
        if (w->tick >= tp->vuln_end) {
            tp->phase = TEMP_PHASE_ACTIVE;
            tp->energy = TEMP_ENERGY_MAX;
            if (tp->pool_slot != SKB_NO_SLOT) {
                uint32_t pi = sb->npcs[tp->pool_slot].world_idx;
                sb->npcs[tp->pool_slot].npc_id = TEMP_NPC_POOL_INACTIVE;
                w->npc_type[pi] = TEMP_NPC_POOL_INACTIVE;
            }
            if (tp->boss_slot != SKB_NO_SLOT) {
                uint32_t bi = sb->npcs[tp->boss_slot].world_idx;
                sb->npcs[tp->boss_slot].npc_id = TEMP_NPC_BOSS;
                w->npc_type[bi] = TEMP_NPC_BOSS;
            }
        }
        return;
    }

    /* Active phase: cannons auto-fire loaded harpoonfish */
    if (w->tick >= tp->cannon_tick) {
        tp->cannon_tick = w->tick + 2;
        for (int c = 0; c < 4 && tp->energy > 0; c++) {
            uint16_t dmg = 0;
            if (tp->ammo_cooked[c] > 0) tp->ammo_cooked[c]--, dmg = 5;
            else if (tp->ammo_raw[c] > 0) tp->ammo_raw[c]--, dmg = 3;
            if (dmg) {
                tp->cannon_shots++;
                tp->energy = tp->energy > dmg ? (uint16_t)(tp->energy - dmg) : 0;
                if (tp->storm > 0) tp->storm--;
            }
        }
        if (tp->energy == 0) {
            tp->phase = TEMP_PHASE_VULNERABLE;
            tp->vuln_end = w->tick + TEMP_VULN_TICKS;
            tp->wave_warn = 0;
            if (tp->pool_slot != SKB_NO_SLOT) {
                uint32_t pi = sb->npcs[tp->pool_slot].world_idx;
                sb->npcs[tp->pool_slot].npc_id = TEMP_NPC_POOL_ACTIVE;
                w->npc_type[pi] = TEMP_NPC_POOL_ACTIVE;
            }
            if (tp->boss_slot != SKB_NO_SLOT) {
                uint32_t bi = sb->npcs[tp->boss_slot].world_idx;
                sb->npcs[tp->boss_slot].npc_id = TEMP_NPC_BOSS_ENRAGED;
                w->npc_type[bi] = TEMP_NPC_BOSS_ENRAGED;
            }
            return;
        }
    }

    /* Count active fire clouds */
    int active_fires = 0;
    for (int f = 0; f < TEMP_MAX_FIRES; f++)
        if (tp->fire_slot[f] != SKB_NO_SLOT) active_fires++;

    /* Spawn fire clouds */
    if (w->tick >= tp->fire_tick) {
        tp->fire_tick = w->tick + TEMP_FIRE_PERIOD;
        for (int f = 0; f < TEMP_MAX_FIRES; f++) {
            if (tp->fire_slot[f] != SKB_NO_SLOT) continue;
            uint32_t ci = skb_rand(w, (uint32_t)f, 311, 6);
            uint32_t owner = 0;
            for (uint32_t a = 0; a < w->agent_count; a++)
                if (tp->in_temp[a]) { owner = a; break; }
            tp->fire_x[f] = TEMP_FIRE_CAND[ci][0];
            tp->fire_y[f] = TEMP_FIRE_CAND[ci][1];
            tp->fire_slot[f] = skb_spawn_npc(w, owner, SKB_ROLE_TEMP_FIRE, (uint8_t)f, TEMP_NPC_FIRE,
                                             tp->fire_x[f], tp->fire_y[f], 1, 10, 0);
            tp->fires_spawned++;
            active_fires++;
            break;
        }
    }

    /* Tidal wave telegraph & impact */
    if (!tp->wave_warn && w->tick >= tp->wave_tick) {
        tp->wave_warn = 1;
        tp->wave_due = w->tick + TEMP_WAVE_WARN;
    } else if (tp->wave_warn && w->tick >= tp->wave_due) {
        tp->wave_warn = 0;
        tp->wave_tick = w->tick + TEMP_WAVE_PERIOD;
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!tp->in_temp[a]) continue;
            if (tp->tethered[a]) {
                tp->waves_survived++;
                tp->tethered[a] = 0;
                tp->tether_x[a] = tp->tether_y[a] = 0;
            } else {
                tp->waves_swept++;
                uint32_t lost = 0;
                uint32_t r = osrs_obj_inv_count(&w->agents[a].inv, TEMP_OBJ_RAW_FISH);
                if (r) { uint32_t take = r > 4 ? 4 : r; w_inv_del(w, a, TEMP_OBJ_RAW_FISH, take); lost += take; }
                uint32_t ck = osrs_obj_inv_count(&w->agents[a].inv, TEMP_OBJ_COOKED_FISH);
                if (ck && lost < 4) { uint32_t take = ck > (4 - lost) ? (4 - lost) : ck; w_inv_del(w, a, TEMP_OBJ_COOKED_FISH, take); lost += take; }
                if (lost < 4 && osrs_obj_inv_count(&w->agents[a].inv, SKB_OBJ_BUCKET) > 0) w_inv_del(w, a, SKB_OBJ_BUCKET, 1);
                if (lost < 4 && osrs_obj_inv_count(&w->agents[a].inv, SKB_OBJ_ROPE) > 0) w_inv_del(w, a, SKB_OBJ_ROPE, 1);
                tp->action_cd[a] = w->tick + 3;
            }
        }
    }

    /* Storm Intensity rise -> 100% = wipe */
    if (w->tick >= tp->storm_tick) {
        tp->storm_tick = w->tick + 3;
        uint16_t inc = (uint16_t)(1 + active_fires);
        tp->storm = (uint16_t)(tp->storm + inc);
        if (tp->storm >= TEMP_STORM_MAX) {
            tp->storm = TEMP_STORM_MAX;
            temp_finish_round(w, tp, 0);
        }
    }
}

static inline void temp_handle_npc(World* w, uint32_t agent, uint8_t slot) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    SkbTempoross* tp = &sb->temp;
    if (!tp->active || !tp->in_temp[agent] || w->tick < tp->action_cd[agent]) return;
    SkbNpc* sn = &sb->npcs[slot];
    WorldAgent* a = &w->agents[agent];
    tp->tethered[agent] = 0;
    tp->tether_x[agent] = tp->tether_y[agent] = 0;

    if (sn->role == SKB_ROLE_TEMP_SPOT) {
        int tier = skb_harpoon_tier(a);
        int barb = (a->p.base[OSRS_SKILL_FISHING] >= 55 && a->p.base[OSRS_SKILL_STRENGTH] >= 35);
        if (!tier && !barb) {
            w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
            return;
        }
        int dbl = (sn->npc_id == TEMP_NPC_SPOT_DOUBLE);
        uint32_t qty = dbl ? 2u : 1u;
        if (!w_inv_add(w, agent, TEMP_OBJ_RAW_FISH, qty)) {
            w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
            return;
        }
        tp->fish_caught += qty;
        if (dbl) tp->double_catches++;
        tp->points[agent] += 5u * qty;
        w_stat_advance(w, agent, OSRS_SKILL_FISHING, 300u * qty);
        tp->action_cd[agent] = w->tick + (tier >= 3 ? 2u : 3u);
    } else if (sn->role == SKB_ROLE_TEMP_AMMO) {
        int c = sn->sub_idx;
        uint32_t ck = osrs_obj_inv_count(&a->inv, TEMP_OBJ_COOKED_FISH);
        uint32_t rw = osrs_obj_inv_count(&a->inv, TEMP_OBJ_RAW_FISH);
        if (ck > 0) {
            uint32_t n = ck > 4 ? 4 : ck;
            w_inv_del(w, agent, TEMP_OBJ_COOKED_FISH, n);
            tp->ammo_cooked[c] = (uint16_t)(tp->ammo_cooked[c] + n);
            tp->points[agent] += 65u * n;
            tp->action_cd[agent] = w->tick + 2;
        } else if (rw > 0) {
            uint32_t n = rw > 4 ? 4 : rw;
            w_inv_del(w, agent, TEMP_OBJ_RAW_FISH, n);
            tp->ammo_raw[c] = (uint16_t)(tp->ammo_raw[c] + n);
            tp->points[agent] += 20u * n;
            tp->action_cd[agent] = w->tick + 2;
        }
    } else if (sn->role == SKB_ROLE_TEMP_POOL) {
        if (tp->phase != TEMP_PHASE_VULNERABLE || sn->npc_id != TEMP_NPC_POOL_ACTIVE) return;
        int tier = skb_harpoon_tier(a);
        uint16_t dmg = (uint16_t)(4 + (tier >= 3 ? 2 : tier > 0 ? 1 : 0));
        tp->essence = tp->essence > dmg ? (uint16_t)(tp->essence - dmg) : 0;
        tp->pool_hits++;
        tp->points[agent] += 65;
        w_stat_advance(w, agent, OSRS_SKILL_FISHING, 200u);
        tp->action_cd[agent] = w->tick + 2;
        if (tp->essence == 0) temp_finish_round(w, tp, 1);
    } else if (sn->role == SKB_ROLE_TEMP_FIRE) {
        if (osrs_obj_inv_count(&a->inv, SKB_OBJ_BUCKET_WATER) == 0) {
            w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
            return;
        }
        w_inv_del(w, agent, SKB_OBJ_BUCKET_WATER, 1);
        w_give(w, agent, SKB_OBJ_BUCKET, 1);
        uint8_t f = sn->sub_idx;
        skb_despawn_slot(w, slot);
        tp->fire_slot[f] = SKB_NO_SLOT;
        tp->points[agent] += 40;
        tp->fires_doused++;
        tp->action_cd[agent] = w->tick + 2;
    }
}

/* ========================================================================
   3. ZALCANO (70+ Mining / Smithing / Runecraft, multi-agent cooperative)
   ======================================================================== */

static inline int zalc_in_arena(int x, int y, uint8_t plane) {
    return plane == 0 && x >= ZALC_X0 && x <= ZALC_X1 && y >= ZALC_Y0 && y <= ZALC_Y1;
}

static inline void zalc_clear_player(World* w, uint32_t agent) {
    w->skilling_boss->zalc.in_zalc[agent] = 0;
    skb_strip_items(w, agent, ZALC_ROUND_ITEMS);
}

static inline int zalc_on_symbol(const uint16_t sx[2], const uint16_t sy[2], int x, int y) {
    for (int i = 0; i < 2; i++)
        if (sx[i] && world_cheb(x, y, sx[i], sy[i]) <= 1) return 1;
    return 0;
}

static inline void zalc_set_glowing(World* w, struct WorldSkillingBoss* sb, uint8_t idx) {
    SkbZalcano* z = &sb->zalc;
    z->glowing_rock = idx;
    for (int r = 0; r < 4; r++) {
        if (z->rock_slot[r] == SKB_NO_SLOT) continue;
        uint16_t nid = (r == idx) ? ZALC_NPC_ROCK_GLOW : ZALC_NPC_ROCK_DULL;
        sb->npcs[z->rock_slot[r]].npc_id = nid;
        w->npc_type[sb->npcs[z->rock_slot[r]].world_idx] = nid;
    }
}

static inline void zalc_place_symbols(World* w, SkbZalcano* z) {
    uint32_t base = skb_rand(w, z->kills + 1u, 600, 8);
    for (int i = 0; i < 2; i++) {
        uint32_t b = (base + (uint32_t)i * 2u) & 7u;
        uint32_t o = (base + (uint32_t)i * 2u + 1u) & 7u;
        z->blue_x[i] = ZALC_SYM_CAND[b][0];
        z->blue_y[i] = ZALC_SYM_CAND[b][1];
        z->orange_x[i] = ZALC_SYM_CAND[o][0];
        z->orange_y[i] = ZALC_SYM_CAND[o][1];
    }
}

static inline void zalc_start_fight(World* w, struct WorldSkillingBoss* sb, uint32_t owner_agent) {
    SkbZalcano* z = &sb->zalc;
    int players = 0;
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (z->in_zalc[a]) players++;
    if (players < 1) players = 1;

    z->active = 1;
    z->phase = ZALC_PHASE_SHIELDED;
    z->hp = ZALC_MAX_HP;
    z->shield_max = (uint16_t)(ZALC_SHIELD_BASE + 100 * (players - 1));
    z->shield = z->shield_max;
    z->boulder_n = 0;
    z->rock_tick = w->tick + ZALC_ROCK_ROTATE;
    z->boulder_tick = w->tick + ZALC_BOULDER_PERIOD;
    z->symbol_tick = w->tick + ZALC_SYMBOL_PERIOD;
    z->golem_tick = w->tick + 18;
    z->orange_tick = w->tick + 2;

    if (z->boss_static_idx != WORLD_NONE32) {
        w->npc_type[z->boss_static_idx] = ZALC_NPC_BOSS;
        w->npcs[z->boss_static_idx].flags |= WORLD_NPC_SCRIPTED;
        w->npcs[z->boss_static_idx].flags &= (uint8_t)~WORLD_NPC_CHANGED;
        w->npcs[z->boss_static_idx].mode = WORLD_NPC_WANDER;
        world_npc_active_set(w, z->boss_static_idx);
    }
    for (int r = 0; r < 4; r++) {
        if (z->rock_slot[r] == SKB_NO_SLOT) {
            z->rock_slot[r] = skb_spawn_npc(w, owner_agent, SKB_ROLE_ZALC_ROCK, (uint8_t)r, ZALC_NPC_ROCK_DULL,
                                            ZALC_ROCK_POS[r][0], ZALC_ROCK_POS[r][1], 1, 10, 0);
        }
    }
    if (z->golem_slot != SKB_NO_SLOT) skb_despawn_slot(w, z->golem_slot), z->golem_slot = SKB_NO_SLOT;
    zalc_set_glowing(w, sb, (uint8_t)skb_rand(w, owner_agent, 601, 4));
    zalc_place_symbols(w, z);
    for (uint32_t a = 0; a < w->agent_count; a++) z->shield_dmg[a] = z->hp_dmg[a] = 0;
}

static inline int world_zalc_enter(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_MINING] < ZALC_SKILL_REQ || a->p.base[OSRS_SKILL_SMITHING] < ZALC_SKILL_REQ ||
        a->p.base[OSRS_SKILL_RUNECRAFT] < ZALC_SKILL_REQ) {
        w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
        return 0;
    }
    if (osrs_quest_status(a->quest, OSRS_QUEST_SONGOFTHEELVES) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return 0;
    }
    struct WorldSkillingBoss* sb = skb_ensure(w);
    SkbZalcano* z = &sb->zalc;
    int was_in = z->in_zalc[agent];
    z->in_zalc[agent] = 1;
    w_teleport(w, agent, osrs_world_pack_tile(ZALC_ENTRY_X, ZALC_ENTRY_Y, 0));
    if (!z->active) zalc_start_fight(w, sb, agent);
    else if (!was_in && z->phase == ZALC_PHASE_SHIELDED && z->shield == z->shield_max) {
        z->shield_max = (uint16_t)(z->shield_max + 100);
        z->shield = z->shield_max;
    }
    return 1;
}

static inline void world_zalc_leave(World* w, uint32_t agent) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    zalc_clear_player(w, agent);
    w_teleport(w, agent, osrs_world_pack_tile(ZALC_LOBBY_X, ZALC_LOBBY_Y, 0));
}

__attribute__((cold, noinline)) static void zalc_on_kill(World* w, struct WorldSkillingBoss* sb) {
    SkbZalcano* z = &sb->zalc;
    z->kills++;
    z->phase = ZALC_PHASE_RESPAWN;
    z->respawn_end = w->tick + ZALC_RESPAWN_TICKS;
    z->boulder_n = 0;
    if (z->golem_slot != SKB_NO_SLOT) skb_despawn_slot(w, z->golem_slot), z->golem_slot = SKB_NO_SLOT;
    if (z->boss_static_idx != WORLD_NONE32) {
        w->npc_type[z->boss_static_idx] = ZALC_NPC_BOSS;
        w->npcs[z->boss_static_idx].flags &= (uint8_t)~WORLD_NPC_CHANGED;
    }

    /* Determine MVP and team contribution totals (OSRS: P_M = H + 2*S, P_T = min(H,400) + 2*min(S,300)). */
    uint32_t mvp = WORLD_NO_AGENT, best_pm = 0, total_pm = 0, total_pt = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!z->in_zalc[a] || !w->agents[a].placed || w->agents[a].c.life != WORLD_LIFE_ALIVE) continue;
        uint32_t pm = z->hp_dmg[a] + 2u * z->shield_dmg[a];
        if (pm > best_pm) best_pm = pm, mvp = a;
        total_pm += pm;
        if (z->shield_dmg[a] >= 5u && z->shield_dmg[a] + z->hp_dmg[a] >= 31u) {
            uint32_t ch = z->hp_dmg[a] > 400u ? 400u : z->hp_dmg[a];
            uint32_t cs = z->shield_dmg[a] > 300u ? 300u : z->shield_dmg[a];
            total_pt += ch + 2u * cs;
        }
    }
    z->mvp_last = mvp;

    /* Shared per-kill 1/200 unique table: 39/8000 Crystal tool seed, 1/8000 Uncut onyx, weighted by P_T. */
    uint32_t kill_sub = 700u + (z->kills & 0xFFu) * 8u;
    if (total_pt > 0) {
        uint32_t uroll = skb_rand(w, z->kills, kill_sub + 1u, 8000u);
        if (uroll < 40u) {
            uint32_t pick = skb_rand(w, z->kills, kill_sub + 4u, total_pt);
            uint32_t acc = 0;
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (!z->in_zalc[a] || !w->agents[a].placed || w->agents[a].c.life != WORLD_LIFE_ALIVE) continue;
                if (z->shield_dmg[a] < 5u || z->shield_dmg[a] + z->hp_dmg[a] < 31u) continue;
                uint32_t ch = z->hp_dmg[a] > 400u ? 400u : z->hp_dmg[a];
                uint32_t cs = z->shield_dmg[a] > 300u ? 300u : z->shield_dmg[a];
                acc += ch + 2u * cs;
                if (pick < acc) {
                    w_give(w, a, uroll < 39u ? ZALC_OBJ_TOOL_SEED : ZALC_OBJ_UNCUT_ONYX, 1);
                    z->uniques_dropped++;
                    break;
                }
            }
        }
    }

    /* OSRS zalcano standard table (36 total weight): ores/bars/runes/gems/essence scaled by contribution share. */
    static const struct {
        uint16_t obj, min_qty, max_qty;
        uint8_t weight, noted;
    } ZALC_LOOT[20] = {
        {565, 64, 480, 1, 0},     /* Blood rune */
        {564, 295, 926, 1, 0},    /* Cosmic rune */
        {560, 201, 1046, 1, 0},   /* Death rune */
        {563, 166, 790, 1, 0},    /* Law rune */
        {566, 47, 392, 1, 0},     /* Soul rune */
        {561, 120, 937, 1, 0},    /* Nature rune */
        {442, 86, 800, 3, 1},     /* Silver ore */
        {453, 169, 1052, 1, 1},   /* Coal */
        {447, 56, 469, 2, 1},     /* Mithril ore */
        {449, 51, 343, 2, 1},     /* Adamantite ore */
        {451, 3, 31, 2, 1},       /* Runite ore */
        {444, 86, 756, 3, 1},     /* Gold ore */
        {2353, 16, 699, 3, 1},    /* Steel bar */
        {2359, 53, 501, 3, 1},    /* Mithril bar */
        {2361, 13, 111, 2, 1},    /* Adamantite bar */
        {2363, 3, 27, 2, 1},      /* Runite bar */
        {1617, 2, 21, 2, 1},      /* Uncut diamond */
        {1631, 1, 12, 2, 1},      /* Uncut dragonstone */
        {ZALC_OBJ_ONYX_TIPS, 4, 45, 2, 0}, /* Onyx bolt tips */
        {7936, 784, 5500, 1, 1},  /* Pure essence */
    };

    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!z->in_zalc[a] || !w->agents[a].placed || w->agents[a].c.life != WORLD_LIFE_ALIVE) continue;
        if (z->shield_dmg[a] < 5u) {
            skb_strip_items(w, a, ZALC_ROUND_ITEMS);
            continue;
        }
        uint32_t combined = z->shield_dmg[a] + z->hp_dmg[a];
        int unique_elig = (combined >= 31u);
        int is_mvp = (a == mvp);
        uint32_t sub = kill_sub;

        /* Guaranteed Crystal shards: 1 drop-eligible, 2 unique-eligible, 3 MVP */
        w_give(w, a, ZALC_OBJ_CRYSTAL_SHARD, is_mvp ? 3u : unique_elig ? 2u : 1u);

        if (unique_elig) {
            uint32_t ch = z->hp_dmg[a] > 400u ? 400u : z->hp_dmg[a];
            uint32_t cs = z->shield_dmg[a] > 300u ? 300u : z->shield_dmg[a];
            uint32_t pt = ch + 2u * cs; /* 0..1000 */
            /* Zalcano shard: 1/750 (1000 pts) to 1/1500 (0 pts) */
            uint32_t shard_denom = 1500u - (750u * pt) / 1000u;
            if (skb_rand(w, a, sub + 2u, shard_denom) == 0) {
                w_give(w, a, ZALC_OBJ_SHARD, 1);
                z->uniques_dropped++;
            }
            /* Smolcano pet: static 1/2250 */
            if (skb_rand(w, a, sub + 3u, 2250u) == 0) {
                w_give(w, a, ZALC_OBJ_SMOLCANO, 1);
                z->uniques_dropped++;
            }
        }

        /* 2 contribution-scaled resource rolls (+10% rounded up for MVP) */
        uint32_t pm = z->hp_dmg[a] + 2u * z->shield_dmg[a];
        uint32_t share_bp = total_pm ? (pm * 1000u) / total_pm : 1000u;
        uint32_t abs_bp = pm >= 1000u ? 1000u : pm;
        uint32_t scale_bp = share_bp < abs_bp ? share_bp : abs_bp;
        if (scale_bp < 150u) scale_bp = 150u;

        for (int r = 0; r < 2; r++) {
            uint32_t rs = sub + 20u + (uint32_t)r * 4u;
            uint32_t wroll = skb_rand(w, a, rs, 36u);
            uint32_t wacc = 0;
            int idx = 19;
            for (int e = 0; e < 20; e++) {
                wacc += ZALC_LOOT[e].weight;
                if (wroll < wacc) { idx = e; break; }
            }
            uint32_t lo = ZALC_LOOT[idx].min_qty;
            uint32_t hi = ZALC_LOOT[idx].max_qty;
            uint32_t target = lo + ((hi - lo) * scale_bp) / 1000u;
            uint32_t spread = target > lo ? (target - lo) / 4u : 0u;
            uint32_t qty = spread ? (target - spread + skb_rand(w, a, rs + 1u, spread + 1u)) : target;
            if (is_mvp) qty = (qty * 11u + 9u) / 10u;
            if (qty < 1u) qty = 1u;
            if (ZALC_LOOT[idx].noted) skb_give_noted(w, a, ZALC_LOOT[idx].obj, qty);
            else w_give(w, a, ZALC_LOOT[idx].obj, qty);
        }
        skb_strip_items(w, a, ZALC_ROUND_ITEMS);
    }
}

static inline void zalc_damage_golem(World* w, struct WorldSkillingBoss* sb, uint32_t agent, int dmg) {
    SkbZalcano* z = &sb->zalc;
    if (z->golem_slot == SKB_NO_SLOT) return;
    uint32_t gi = sb->npcs[z->golem_slot].world_idx;
    world_boss_land_weapon_hit(w, agent, gi, dmg);
    if (!w->combat.npc[gi].hp) {
        skb_despawn_slot(w, z->golem_slot);
        z->golem_slot = SKB_NO_SLOT;
        z->golems_smashed++;
        z->shield_dmg[agent] += 30;
        w_give(w, agent, ZALC_OBJ_TEPHRA, 3);
    }
}

static inline void zalc_tick(World* w, struct WorldSkillingBoss* sb) {
    SkbZalcano* z = &sb->zalc;
    if (!z->active) return;

    int any = 0;
    uint32_t first_agent = WORLD_NO_AGENT;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!z->in_zalc[a]) continue;
        WorldAgent* ag = &w->agents[a];
        if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE || !zalc_in_arena(ag->p.x, ag->p.y, ag->plane)) {
            z->in_zalc[a] = 0;
            continue;
        }
        if (first_agent == WORLD_NO_AGENT) first_agent = a;
        any = 1;
    }
    if (!any) {
        for (int r = 0; r < 4; r++)
            if (z->rock_slot[r] != SKB_NO_SLOT) skb_despawn_slot(w, z->rock_slot[r]), z->rock_slot[r] = SKB_NO_SLOT;
        if (z->golem_slot != SKB_NO_SLOT) skb_despawn_slot(w, z->golem_slot), z->golem_slot = SKB_NO_SLOT;
        z->active = 0;
        z->phase = ZALC_PHASE_IDLE;
        return;
    }

    if (z->phase == ZALC_PHASE_RESPAWN) {
        if (w->tick >= z->respawn_end) zalc_start_fight(w, sb, first_agent);
        return;
    }

    if (z->phase == ZALC_PHASE_DOWNED) {
        if (w->tick >= z->down_end) {
            z->phase = ZALC_PHASE_SHIELDED;
            z->shield = z->shield_max;
            z->golem_tick = w->tick + 16;
            if (z->boss_static_idx != WORLD_NONE32) {
                w->npc_type[z->boss_static_idx] = ZALC_NPC_BOSS;
                w->npcs[z->boss_static_idx].flags &= (uint8_t)~WORLD_NPC_CHANGED;
            }
            zalc_place_symbols(w, z);
        }
        return;
    }

    /* Rotate glowing tephra rock */
    if (w->tick >= z->rock_tick) {
        z->rock_tick = w->tick + ZALC_ROCK_ROTATE;
        uint8_t prev = z->glowing_rock;
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!z->in_zalc[a]) continue;
            if (world_cheb(w->agents[a].p.x, w->agents[a].p.y, ZALC_ROCK_POS[prev][0], ZALC_ROCK_POS[prev][1]) <= 2)
                world_boss_damage_agent(w, a, 12, WORLD_NONE32, 1);
        }
        uint8_t next = (uint8_t)((prev + 1u + skb_rand(w, prev, 610, 3)) & 3u);
        zalc_set_glowing(w, sb, next);
    }

    /* Rotate blue/orange symbols */
    if (w->tick >= z->symbol_tick) {
        z->symbol_tick = w->tick + ZALC_SYMBOL_PERIOD;
        zalc_place_symbols(w, z);
    }

    /* Orange symbol damage + run energy drain */
    if (w->tick >= z->orange_tick) {
        z->orange_tick = w->tick + 2;
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!z->in_zalc[a]) continue;
            WorldAgent* ag = &w->agents[a];
            if (zalc_on_symbol(z->orange_x, z->orange_y, ag->p.x, ag->p.y)) {
                int dmg = 3 + (int)skb_rand(w, a, 611, 4);
                world_boss_damage_agent(w, a, dmg, WORLD_NONE32, 1);
                int re = ag->p.run_energy - 300;
                ag->p.run_energy = (int16_t)(re < 0 ? 0 : re);
                z->orange_ticks_hit++;
            }
        }
    }

    /* Resolve telegraphed falling boulders */
    uint8_t keep = 0;
    for (uint8_t b = 0; b < z->boulder_n; b++) {
        if (w->tick >= z->boulder_due[b]) {
            int hit_any = 0;
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (!z->in_zalc[a]) continue;
                WorldAgent* ag = &w->agents[a];
                if (world_cheb(ag->p.x, ag->p.y, z->boulder_x[b], z->boulder_y[b]) <= 1) {
                    world_boss_damage_agent(w, a, 15 + (int)skb_rand(w, a, 612 + b, 16), WORLD_NONE32, 1);
                    z->boulders_hit++;
                    hit_any = 1;
                }
            }
            if (!hit_any) z->boulders_dodged++;
        } else {
            z->boulder_x[keep] = z->boulder_x[b];
            z->boulder_y[keep] = z->boulder_y[b];
            z->boulder_due[keep] = z->boulder_due[b];
            keep++;
        }
    }
    z->boulder_n = keep;

    /* Telegraph new falling boulders */
    if (w->tick >= z->boulder_tick) {
        z->boulder_tick = w->tick + ZALC_BOULDER_PERIOD;
        for (uint32_t a = 0; a < w->agent_count && z->boulder_n < ZALC_MAX_BOULDERS; a++) {
            if (!z->in_zalc[a]) continue;
            z->boulder_x[z->boulder_n] = (uint16_t)w->agents[a].p.x;
            z->boulder_y[z->boulder_n] = (uint16_t)w->agents[a].p.y;
            z->boulder_due[z->boulder_n] = w->tick + ZALC_BOULDER_WARN;
            z->boulder_n++;
        }
    }

    /* Spawn & march Tephra Golem */
    if (z->golem_slot == SKB_NO_SLOT && w->tick >= z->golem_tick) {
        z->golem_tick = w->tick + 40;
        z->golem_slot = skb_spawn_npc(w, first_agent, SKB_ROLE_ZALC_GOLEM, 0, ZALC_NPC_GOLEM, 3033, 6039, 1, ZALC_GOLEM_HP, 1);
        z->golems_spawned++;
    } else if (z->golem_slot != SKB_NO_SLOT && (w->tick & 1u) == 0) {
        uint32_t gi = sb->npcs[z->golem_slot].world_idx;
        WorldNpc* gn = &w->npcs[gi];
        int tx = 3033, ty = 6050;
        if (world_cheb(gn->x, gn->y, tx, ty) <= 3) {
            uint16_t ns = (uint16_t)(z->shield + 60);
            z->shield = ns > z->shield_max ? z->shield_max : ns;
            z->golems_healed++;
            skb_despawn_slot(w, z->golem_slot);
            z->golem_slot = SKB_NO_SLOT;
        } else {
            world_boss_step_toward(w, gi, tx, ty, 0, 0);
        }
    }
}

static inline void zalc_mine_rock(World* w, struct WorldSkillingBoss* sb, uint32_t agent, uint8_t rock_idx) {
    SkbZalcano* z = &sb->zalc;
    if (!z->active || !z->in_zalc[agent] || w->tick < z->action_cd[agent]) return;
    if (rock_idx != z->glowing_rock) return;
    WorldAgent* a = &w->agents[agent];
    if (!skb_pickaxe_tier(a)) {
        w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
        return;
    }
    uint32_t added = 0;
    for (int k = 0; k < 2; k++)
        if (w_inv_add(w, agent, ZALC_OBJ_TEPHRA, 1)) added++;
    if (!added) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    w_stat_advance(w, agent, OSRS_SKILL_MINING, 120u * added);
    z->tephra_mined += added;
    z->action_cd[agent] = w->tick + 2;
}

static inline void zalc_handle_boss_click(World* w, uint32_t agent) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    SkbZalcano* z = &sb->zalc;
    if (!z->active || !z->in_zalc[agent] || w->tick < z->action_cd[agent]) return;
    WorldAgent* a = &w->agents[agent];

    if (z->phase == ZALC_PHASE_SHIELDED) {
        if (!w_has_obj(a, ZALC_OBJ_IMBUED)) return;
        if (osrs_obj_inv_count(&a->inv, ZALC_OBJ_IMBUED) > 0) w_inv_del(w, agent, ZALC_OBJ_IMBUED, 1);
        else {
            if (a->worn.count[OSRS_WEARPOS_RIGHT_HAND] > 1) a->worn.count[OSRS_WEARPOS_RIGHT_HAND]--;
            else a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 0;
            a->worn.rev = osrs_rev_next(a->worn.rev);
        }
        int dmg = 12 + (int)skb_rand(w, agent, 630, 11);
        if (zalc_on_symbol(z->blue_x, z->blue_y, a->p.x, a->p.y)) {
            dmg = (dmg * 3) / 2;
            z->blue_boosted_throws++;
        }
        z->tephra_thrown++;
        int dealt = dmg < (int)z->shield ? dmg : (int)z->shield;
        z->shield = (uint16_t)(z->shield - dealt);
        z->shield_dmg[agent] += (uint32_t)dealt;
        z->action_cd[agent] = w->tick + 3;
        if (z->shield == 0) {
            z->phase = ZALC_PHASE_DOWNED;
            z->down_end = w->tick + ZALC_DOWN_TICKS;
            if (z->boss_static_idx != WORLD_NONE32) {
                w->npc_type[z->boss_static_idx] = ZALC_NPC_DOWNED;
                w->npcs[z->boss_static_idx].flags |= WORLD_NPC_CHANGED;
            }
        }
    } else if (z->phase == ZALC_PHASE_DOWNED) {
        int tier = skb_pickaxe_tier(a);
        if (!tier) {
            w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
            return;
        }
        int dmg = 16 + tier * 2 + (int)skb_rand(w, agent, 631, 12);
        int dealt = dmg < (int)z->hp ? dmg : (int)z->hp;
        z->hp = (uint16_t)(z->hp - dealt);
        z->hp_dmg[agent] += (uint32_t)dealt;
        z->boss_mines++;
        w_stat_advance(w, agent, OSRS_SKILL_MINING, 300u);
        z->action_cd[agent] = w->tick + 3;
        if (z->hp == 0) zalc_on_kill(w, sb);
    }
}

/* ========================================================================
   ENGINE / COMBAT / DEATH / HASH HOOKS
   ======================================================================== */

static inline const OsrsNpcCombat* world_skilling_boss_npc_combat(const World* w, uint32_t i) {
    (void)w, (void)i;
    return &SKB_STATS_GOLEM;
}

static inline int world_skilling_boss_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    const struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return 0;
    uint8_t slot = skb_slot_of(sb, w, i);
    if (slot == SKB_NO_SLOT) return 0;
    return sb->npcs[slot].active && sb->npcs[slot].attackable && sb->zalc.in_zalc[agent];
}

static inline uint8_t world_skilling_boss_npc_attack_op(const World* w, uint32_t i) {
    const struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return 0;
    uint8_t slot = skb_slot_of(sb, w, i);
    if (slot == SKB_NO_SLOT) return 0;
    return sb->npcs[slot].attackable ? 1u : 0u;
}

static inline void world_skilling_boss_land_hit(World* w, uint32_t agent, uint32_t i, int damage) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    uint8_t slot = skb_slot_of(sb, w, i);
    if (slot == SKB_NO_SLOT || sb->npcs[slot].role != SKB_ROLE_ZALC_GOLEM) return;
    zalc_damage_golem(w, sb, agent, damage);
}

static inline void world_skilling_boss_on_agent_death(World* w, uint32_t agent) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    if (sb->wt.in_wt[agent]) wt_clear_player(w, agent);
    if (sb->temp.in_temp[agent]) temp_clear_player(w, &sb->temp, agent);
    if (sb->zalc.in_zalc[agent]) zalc_clear_player(w, agent);
}

/* Teleporting out strips only inventory supplies, not worn items or round scores. */
static inline void world_skilling_boss_on_teleport(World* w, uint32_t agent, uint16_t x, uint16_t y, uint8_t plane) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (sb->wt.in_wt[agent] && !wt_in_arena(x, y, plane)) {
        sb->wt.in_wt[agent] = 0;
        skb_strip_inventory(w, agent, WT_ROUND_ITEMS);
    }
    if (sb->temp.in_temp[agent] && !temp_in_arena(x, y, plane)) {
        sb->temp.in_temp[agent] = 0;
        sb->temp.tethered[agent] = 0;
        skb_strip_inventory(w, agent, TEMP_ROUND_ITEMS);
    }
    if (sb->zalc.in_zalc[agent] && !zalc_in_arena(x, y, plane)) sb->zalc.in_zalc[agent] = 0;
}

static inline uint16_t world_skilling_boss_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (t->kind == WORLD_TARGET_LOC) {
        if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid < WT_LOC_ROOTS) return WORLD_SCRIPT_NONE;
        if ((cid >= WT_LOC_ROOTS && cid <= WT_LOC_DOORS) ||
            (cid >= TEMP_LOC_HAMMERS && cid <= TEMP_LOC_HARPOONS) ||
            cid == TEMP_LOC_PUMP || cid == TEMP_LOC_PUMP_DOCK || cid == TEMP_LOC_SHRINE ||
            cid == TEMP_LOC_FERRY || (cid >= TEMP_LOC_MAST_W && cid <= TEMP_LOC_REWARD_POOL) ||
            cid == ZALC_LOC_ROCK_GLOW || cid == ZALC_LOC_ROCK_DULL ||
            cid == ZALC_LOC_FURNACE || cid == ZALC_LOC_ALTAR || cid == ZALC_LOC_EXIT_PAD ||
            cid == ZALC_LOC_ENTER_PAD || cid == ZALC_LOC_BARRIER)
            return WORLD_SCRIPT_SKILLING_BOSS;
        return WORLD_SCRIPT_NONE;
    }
    if (t->kind == WORLD_TARGET_HELD) {
        if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
        if (t->type == WT_OBJ_CRATE && t->op == 1) return WORLD_SCRIPT_SKILLING_BOSS;
        if (t->type == TEMP_OBJ_CASKET && t->op == 1) return WORLD_SCRIPT_SKILLING_BOSS;
        if (t->op == WORLD_OP_USE) {
            if ((t->type == WT_OBJ_ROOT && t->use_obj == SKB_OBJ_KNIFE) ||
                (t->type == SKB_OBJ_KNIFE && t->use_obj == WT_OBJ_ROOT) ||
                (t->type == WT_OBJ_REJUV_UNF && t->use_obj == WT_OBJ_HERB) ||
                (t->type == WT_OBJ_HERB && t->use_obj == WT_OBJ_REJUV_UNF))
                return WORLD_SCRIPT_SKILLING_BOSS;
        }
        return WORLD_SCRIPT_NONE;
    }
    if (t->kind == WORLD_TARGET_NPC && __builtin_expect(w->skilling_boss != NULL, 0)) {
        const struct WorldSkillingBoss* sb = w->skilling_boss;
        if (t->handle < w->s->npc_spawn_count) {
            if (trigger == WORLD_TRIGGER_OP && sb->wt.active) {
                for (int b = 0; b < 4; b++)
                    if (sb->wt.pyro_static_idx[b] == t->handle) return WORLD_SCRIPT_SKILLING_BOSS;
            }
            if (sb->zalc.active && sb->zalc.boss_static_idx == t->handle) {
                if (sb->zalc.phase == ZALC_PHASE_SHIELDED) return WORLD_SCRIPT_SKILLING_BOSS;
                if (trigger == WORLD_TRIGGER_OP) return WORLD_SCRIPT_SKILLING_BOSS;
            }
            return WORLD_SCRIPT_NONE;
        }
        uint8_t slot = skb_slot_of(sb, w, t->handle);
        if (slot == SKB_NO_SLOT || !sb->npcs[slot].active) return WORLD_SCRIPT_NONE;
        uint8_t role = sb->npcs[slot].role;
        if (role == SKB_ROLE_ZALC_GOLEM) {
            if (t->op == WORLD_OP_USE && t->use_obj == ZALC_OBJ_IMBUED) return WORLD_SCRIPT_SKILLING_BOSS;
            return WORLD_SCRIPT_NONE;
        }
        if (trigger == WORLD_TRIGGER_OP) return WORLD_SCRIPT_SKILLING_BOSS;
    }
    return WORLD_SCRIPT_NONE;
}

__attribute__((cold, noinline)) static void world_skilling_boss_script(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];

    if (t->kind == WORLD_TARGET_HELD) {
        if (t->type == WT_OBJ_CRATE) {
            int slot = t->handle < OSRS_INVENTORY_SIZE ? (int)t->handle : -1;
            (void)world_wt_open_crate_slot(w, agent, slot);
            return;
        }
        if (t->type == TEMP_OBJ_CASKET) {
            temp_open_casket(w, agent);
            return;
        }
        if ((t->type == WT_OBJ_ROOT && t->use_obj == SKB_OBJ_KNIFE) ||
            (t->type == SKB_OBJ_KNIFE && t->use_obj == WT_OBJ_ROOT)) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (w->tick < sb->wt.action_cd[agent]) return;
            if (osrs_obj_inv_count(&a->inv, WT_OBJ_ROOT) > 0 && osrs_obj_inv_count(&a->inv, SKB_OBJ_KNIFE) > 0) {
                w_inv_del(w, agent, WT_OBJ_ROOT, 1);
                w_give(w, agent, WT_OBJ_KINDLING, 1);
                w_stat_advance(w, agent, OSRS_SKILL_FLETCHING, 6u * (uint32_t)a->p.base[OSRS_SKILL_FLETCHING]);
                sb->wt.kindling_fletched++;
                sb->wt.action_cd[agent] = w->tick + 3u;
            }
            return;
        }
        if ((t->type == WT_OBJ_REJUV_UNF && t->use_obj == WT_OBJ_HERB) ||
            (t->type == WT_OBJ_HERB && t->use_obj == WT_OBJ_REJUV_UNF)) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (w->tick < sb->wt.action_cd[agent]) return;
            if (osrs_obj_inv_count(&a->inv, WT_OBJ_REJUV_UNF) > 0 && osrs_obj_inv_count(&a->inv, WT_OBJ_HERB) > 0) {
                w_inv_del(w, agent, WT_OBJ_REJUV_UNF, 1);
                w_inv_del(w, agent, WT_OBJ_HERB, 1);
                w_give(w, agent, WT_OBJ_REJUV_4, 1);
                w_stat_advance(w, agent, OSRS_SKILL_HERBLORE, 10u * (uint32_t)a->p.base[OSRS_SKILL_HERBLORE]);
                sb->wt.action_cd[agent] = w->tick + 3u;
            }
            return;
        }
        return;
    }

    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        /* Wintertodt locs */
        if (cid == WT_LOC_DOORS) {
            if (a->p.y < WT_Y0) (void)world_wt_enter(w, agent);
            else world_wt_leave(w, agent);
            return;
        }
        if (cid == WT_LOC_BRAZIER) {
            wt_handle_brazier(w, agent, t);
            return;
        }
        if (cid == WT_LOC_ROOTS) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (!sb->wt.in_wt[agent] || w->tick < sb->wt.action_cd[agent]) return;
            if (!w_require_gather_tool(w, agent, OSRS_SKILL_WOODCUTTING)) return;
            if (!w_inv_add(w, agent, WT_OBJ_ROOT, 1)) {
                w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
                return;
            }
            w_stat_advance(w, agent, OSRS_SKILL_WOODCUTTING, 3u * (uint32_t)a->p.base[OSRS_SKILL_WOODCUTTING]);
            sb->wt.roots_chopped++;
            sb->wt.action_cd[agent] = w->tick + 3;
            return;
        }
        if (cid == WT_LOC_HERB_ROOTS) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (!sb->wt.in_wt[agent] || w->tick < sb->wt.action_cd[agent]) return;
            if (!w_inv_add(w, agent, WT_OBJ_HERB, 1)) {
                w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
                return;
            }
            sb->wt.action_cd[agent] = w->tick + 3u;
            return;
        }
        if (cid == WT_LOC_CRATE_HAMMER) { w_inv_add(w, agent, SKB_OBJ_HAMMER, 1); return; }
        if (cid == WT_LOC_CRATE_KNIFE) { w_inv_add(w, agent, SKB_OBJ_KNIFE, 1); return; }
        if (cid == WT_LOC_CRATE_AXE) { w_inv_add(w, agent, SKB_OBJ_BRONZE_AXE, 1); return; }
        if (cid == WT_LOC_CRATE_TINDER) { w_inv_add(w, agent, SKB_OBJ_TINDERBOX, 1); return; }
        if (cid == WT_LOC_CRATE_VIAL) {
            uint32_t q = t->op == 3 ? 10u : t->op == 2 ? 5u : 1u;
            for (uint32_t k = 0; k < q; k++)
                if (!w_inv_add(w, agent, WT_OBJ_REJUV_UNF, 1)) break;
            return;
        }

        /* Tempoross locs */
        if (cid == TEMP_LOC_FERRY) {
            (void)world_temp_enter(w, agent);
            return;
        }
        if (cid == TEMP_LOC_REWARD_POOL) {
            (void)world_temp_claim_reward(w, agent);
            return;
        }
        if (cid == TEMP_LOC_HAMMERS) { w_inv_add(w, agent, SKB_OBJ_HAMMER, 1); return; }
        if (cid == TEMP_LOC_ROPES) { w_inv_add(w, agent, SKB_OBJ_ROPE, 1); return; }
        if (cid == TEMP_LOC_HARPOONS) { w_inv_add(w, agent, SKB_OBJ_HARPOON, 1); return; }
        if (cid == TEMP_LOC_BUCKETS) {
            uint32_t q = t->op == 3 ? 10u : t->op == 2 ? 5u : 1u;
            for (uint32_t k = 0; k < q; k++)
                if (!w_inv_add(w, agent, SKB_OBJ_BUCKET, 1)) break;
            return;
        }
        if (cid == TEMP_LOC_PUMP || cid == TEMP_LOC_PUMP_DOCK) {
            uint32_t n = osrs_obj_inv_count(&a->inv, SKB_OBJ_BUCKET);
            if (n > 0) {
                w_inv_del(w, agent, SKB_OBJ_BUCKET, n);
                for (uint32_t k = 0; k < n; k++) w_inv_add(w, agent, SKB_OBJ_BUCKET_WATER, 1);
            }
            return;
        }
        if (cid == TEMP_LOC_SHRINE) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (!sb->temp.in_temp[agent]) return;
            sb->temp.tethered[agent] = 0;
            sb->temp.tether_x[agent] = sb->temp.tether_y[agent] = 0;
            if (w->tick < sb->temp.action_cd[agent]) return;
            if (osrs_obj_inv_count(&a->inv, TEMP_OBJ_RAW_FISH) > 0) {
                w_inv_del(w, agent, TEMP_OBJ_RAW_FISH, 1);
                w_inv_add(w, agent, TEMP_OBJ_COOKED_FISH, 1);
                w_stat_advance(w, agent, OSRS_SKILL_COOKING, 100u);
                sb->temp.points[agent] += 10;
                sb->temp.fish_cooked++;
                sb->temp.action_cd[agent] = w->tick + 2;
            }
            return;
        }
        if (cid == TEMP_LOC_MAST_W || cid == TEMP_LOC_MAST_E || cid == TEMP_LOC_TOTEM_N || cid == TEMP_LOC_TOTEM_S) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (!sb->temp.in_temp[agent]) return;
            if (!w_has_obj(a, SKB_OBJ_ROPE)) {
                w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
                return;
            }
            sb->temp.tethered[agent] = 1;
            sb->temp.tether_x[agent] = (uint16_t)a->p.x;
            sb->temp.tether_y[agent] = (uint16_t)a->p.y;
            return;
        }

        /* Zalcano locs */
        if (cid == ZALC_LOC_BARRIER) {
            if (a->p.y > ZALC_Y1) (void)world_zalc_enter(w, agent);
            else world_zalc_leave(w, agent);
            return;
        }
        if (cid == ZALC_LOC_EXIT_PAD) {
            w_teleport(w, agent, osrs_world_pack_tile(ZALC_PRIF_EXIT_X, ZALC_PRIF_EXIT_Y, 0));
            return;
        }
        if (cid == ZALC_LOC_ENTER_PAD) {
            if (osrs_quest_status(a->quest, OSRS_QUEST_SONGOFTHEELVES) != OSRS_QUEST_DONE) {
                w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
                return;
            }
            w_teleport(w, agent, osrs_world_pack_tile(ZALC_LOBBY_X, ZALC_LOBBY_Y, 0));
            return;
        }
        if (cid == ZALC_LOC_ROCK_GLOW || cid == ZALC_LOC_ROCK_DULL) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            int tx = (int)osrs_world_tile_x(t->tile), ty = (int)osrs_world_tile_y(t->tile);
            uint8_t best = 0;
            int best_d = 9999;
            for (uint8_t r = 0; r < 4; r++) {
                int d = world_cheb(tx, ty, ZALC_ROCK_POS[r][0], ZALC_ROCK_POS[r][1]);
                if (d < best_d) best_d = d, best = r;
            }
            if (best_d <= 3) zalc_mine_rock(w, sb, agent, best);
            return;
        }
        if (cid == ZALC_LOC_FURNACE) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (!sb->zalc.in_zalc[agent] || w->tick < sb->zalc.action_cd[agent]) return;
            uint32_t n = osrs_obj_inv_count(&a->inv, ZALC_OBJ_TEPHRA);
            if (n > 0) {
                uint32_t batch = n > 4 ? 4 : n;
                w_inv_del(w, agent, ZALC_OBJ_TEPHRA, batch);
                for (uint32_t k = 0; k < batch; k++) w_inv_add(w, agent, ZALC_OBJ_REFINED, 1);
                w_stat_advance(w, agent, OSRS_SKILL_SMITHING, 120u * batch);
                sb->zalc.tephra_refined += batch;
                sb->zalc.action_cd[agent] = w->tick + 2;
            }
            return;
        }
        if (cid == ZALC_LOC_ALTAR) {
            struct WorldSkillingBoss* sb = skb_ensure(w);
            if (!sb->zalc.in_zalc[agent] || w->tick < sb->zalc.action_cd[agent]) return;
            uint32_t n = osrs_obj_inv_count(&a->inv, ZALC_OBJ_REFINED);
            if (n > 0) {
                w_inv_del(w, agent, ZALC_OBJ_REFINED, n);
                w_give(w, agent, ZALC_OBJ_IMBUED, n);
                w_stat_advance(w, agent, OSRS_SKILL_RUNECRAFT, 100u * n);
                sb->zalc.tephra_imbued += n;
                sb->zalc.action_cd[agent] = w->tick + 2;
            }
            return;
        }
        return;
    }

    if (t->kind == WORLD_TARGET_NPC && w->skilling_boss) {
        struct WorldSkillingBoss* sb = w->skilling_boss;
        if (t->handle < w->s->npc_spawn_count) {
            if (sb->zalc.active && sb->zalc.boss_static_idx == t->handle) {
                zalc_handle_boss_click(w, agent);
                return;
            }
            wt_handle_pyro_heal(w, agent, t->handle);
            return;
        }
        uint8_t slot = skb_slot_of(sb, w, t->handle);
        if (slot == SKB_NO_SLOT || !sb->npcs[slot].active) return;
        uint8_t role = sb->npcs[slot].role;
        if (role == SKB_ROLE_TEMP_SPOT || role == SKB_ROLE_TEMP_AMMO ||
            role == SKB_ROLE_TEMP_POOL || role == SKB_ROLE_TEMP_FIRE) {
            temp_handle_npc(w, agent, slot);
        } else if (role == SKB_ROLE_ZALC_ROCK) {
            zalc_mine_rock(w, sb, agent, sb->npcs[slot].sub_idx);
        } else if (role == SKB_ROLE_ZALC_GOLEM) {
            if (osrs_obj_inv_count(&a->inv, ZALC_OBJ_IMBUED) > 0) {
                w_inv_del(w, agent, ZALC_OBJ_IMBUED, 1);
                int dmg = 20 + (int)skb_rand(w, agent, 640, 11);
                zalc_damage_golem(w, sb, agent, dmg);
            }
        }
    }
}

__attribute__((cold, noinline)) static void world_skilling_boss_tick(World* w) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    wt_tick(w, &sb->wt);
    temp_tick(w, sb);
    zalc_tick(w, sb);
}

__attribute__((cold, noinline)) static void world_skilling_boss_agent_logout(World* w, uint32_t agent) {
    struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return;
    if (sb->wt.in_wt[agent]) world_wt_leave(w, agent);
    if (sb->temp.in_temp[agent]) world_temp_leave(w, agent);
    if (sb->zalc.in_zalc[agent]) world_zalc_leave(w, agent);
    sb->wt.points[agent] = 0;
    sb->wt.crate_rolls[agent] = 0;
    sb->wt.crate_q_head[agent] = 0;
    sb->wt.crate_q_n[agent] = 0;
    memset(sb->wt.crate_q[agent], 0, sizeof(sb->wt.crate_q[agent]));
    sb->wt.pyro_mask[agent] = 0;
    sb->wt.action_cd[agent] = 0;
    sb->temp.tethered[agent] = 0;
    sb->temp.tether_x[agent] = sb->temp.tether_y[agent] = 0;
    sb->temp.points[agent] = 0;
    sb->temp.permits[agent] = 0;
    sb->temp.action_cd[agent] = 0;
    sb->zalc.shield_dmg[agent] = 0;
    sb->zalc.hp_dmg[agent] = 0;
    sb->zalc.action_cd[agent] = 0;
}

__attribute__((cold, noinline)) static uint64_t world_skilling_boss_hash(const World* w, uint64_t h) {
    const struct WorldSkillingBoss* sb = w->skilling_boss;
    if (!sb) return h;
    h = osrs_world_fnv(h, sb, sizeof(*sb) + sb->owned_cap);
    return h;
}

#endif
