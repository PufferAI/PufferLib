#ifndef OSRS_WORLD_BOSS_GAUNTLET_COLO_H
#define OSRS_WORLD_BOSS_GAUNTLET_COLO_H

#include "ocean/osrs/osrs_monsters_generated.h"
#include "ocean/osrs/encounters/colosseum/colosseum_core.h"
#include "ocean/osrs/world/world_boss_common.h"

/* Solo instanced Fortis Colosseum (12 waves -> Sol Heredit -> Dizana's Quiver) and
   The Gauntlet / Corrupted Gauntlet (timed prep + crafting + Crystalline/Corrupted Hunllef ->
   Enhanced crystal weapon seed / Crystal armour seed).
   Lazily allocated on World.gauntlet_colo on first entrance; zero memory and near-zero branch
   cost when w->gauntlet_colo == NULL. */

#define GC_MAX_NPCS 32
#define GC_MAX_TORNADOES 4
#define GC_MAX_CHEST_SLOTS 16
#define GC_MAX_POOLS 32
#define GC_MAX_BEAMS 24
#define GC_MAX_VOL_BLASTS 8
#define GC_MAX_SKYFALLS 8
#define GC_MAX_MANTI_ORBS 12
#define GC_NO_SLOT 0xFFu
#define GC_RNG_BASE 0x9C00u

enum {
    /* Fortis Colosseum static locs & NPCs (world-ld4.bin) */
    GC_LOC_COLO_OUTSIDE = 50749,
    GC_LOC_COLO_LOBBY_EXIT = 50750,
    GC_LOC_COLO_ENTER = 50751,
    GC_NPC_COLO_GLORIA = 12809,

    /* Gauntlet static locs & NPCs (world-ld4.bin) */
    GC_LOC_GAUNTLET_ENTER = 37340,
    GC_LOC_GAUNTLET_CHEST = 37341,
    GC_NPC_GAUNTLET_BRYN = 9020,

    GC_LOC_G_BOWL = 36063,
    GC_LOC_G_TOOLS = 36074,
    GC_LOC_G_RANGE = 36077,
    GC_LOC_G_PUMP = 36078,
    GC_LOC_G_EXIT = 36062,
    GC_LOC_G_BARRIER = 37339,
    GC_LOC_G_NODE1 = 36101,
    GC_LOC_G_NODE2 = 36102,

    GC_LOC_CG_BOWL = 35966,
    GC_LOC_CG_TOOLS = 35977,
    GC_LOC_CG_RANGE = 35980,
    GC_LOC_CG_PUMP = 35981,
    GC_LOC_CG_EXIT = 35965,
    GC_LOC_CG_BARRIER = 37337,
    GC_LOC_CG_NODE1 = 35998,
    GC_LOC_CG_NODE2 = 35999,
};

enum {
    /* Colosseum rewards */
    GC_OBJ_DIZANAS_QUIVER = 28947,
    GC_OBJ_SUNFIRE_SPLINTERS = 28924,
    GC_OBJ_SUNFIRE_HELM = 28933,
    GC_OBJ_SUNFIRE_BODY = 28936,
    GC_OBJ_SUNFIRE_LEGS = 28939,
    GC_OBJ_ECHO_CRYSTAL = 28942,
    GC_OBJ_TONALZTICS = 28919,
    GC_OBJ_SMOL_HEREDIT = 28960,

    /* Gauntlet rewards */
    GC_OBJ_ENH_WEAPON_SEED = 25859,
    GC_OBJ_ARMOUR_SEED = 23956,
    GC_OBJ_WEAPON_SEED = 4207,
    GC_OBJ_CRYSTAL_SHARD = 23962,
    GC_OBJ_YOUNGLLEF = 23757,

    /* Shared filler loot */
    GC_OBJ_COINS = 995,
    GC_OBJ_DEATH_RUNE = 560,
    GC_OBJ_BLOOD_RUNE = 565,
    GC_OBJ_RUNE_PLATELEGS = 1079,
    GC_OBJ_DRAGON_HALBERD = 3204,
    GC_OBJ_UNCUT_RUBY = 1619,
    GC_OBJ_UNCUT_DIAMOND = 1617,
    GC_OBJ_ONYX_BOLTS_E = 9245,

    /* Normal Gauntlet prep items */
    GC_OBJ_G_SCEPTRE = 23861,
    GC_OBJ_G_AXE = 23862,
    GC_OBJ_G_PICKAXE = 23863,
    GC_OBJ_G_HARPOON = 23864,
    GC_OBJ_G_PESTLE = 23865,
    GC_OBJ_G_SHARDS = 23866,
    GC_OBJ_G_DUST = 23867,
    GC_OBJ_G_SPIKE = 23868,
    GC_OBJ_G_BOWSTRING = 23869,
    GC_OBJ_G_ORB = 23870,
    GC_OBJ_G_FRAME = 23871,
    GC_OBJ_G_RAW_FISH = 23872,
    GC_OBJ_G_FISH = 23874,
    GC_OBJ_G_GRYM = 23875,
    GC_OBJ_G_LINUM = 23876,
    GC_OBJ_G_ORE = 23877,
    GC_OBJ_G_BARK = 23878,
    GC_OBJ_G_VIAL = 23879,
    GC_OBJ_G_WATER_VIAL = 23880,
    GC_OBJ_G_GRYM_UNF = 23881,
    GC_OBJ_G_EGNIOL_1 = 23882,
    GC_OBJ_G_EGNIOL_2 = 23883,
    GC_OBJ_G_EGNIOL_3 = 23884,
    GC_OBJ_G_EGNIOL_4 = 23885,
    GC_OBJ_G_HELM_T1 = 23886,
    GC_OBJ_G_HELM_T2 = 23887,
    GC_OBJ_G_HELM_T3 = 23888,
    GC_OBJ_G_BODY_T1 = 23889,
    GC_OBJ_G_BODY_T2 = 23890,
    GC_OBJ_G_BODY_T3 = 23891,
    GC_OBJ_G_LEGS_T1 = 23892,
    GC_OBJ_G_LEGS_T2 = 23893,
    GC_OBJ_G_LEGS_T3 = 23894,
    GC_OBJ_G_HALB_T1 = 23895,
    GC_OBJ_G_HALB_T2 = 23896,
    GC_OBJ_G_HALB_T3 = 23897,
    GC_OBJ_G_STAFF_T1 = 23898,
    GC_OBJ_G_STAFF_T2 = 23899,
    GC_OBJ_G_STAFF_T3 = 23900,
    GC_OBJ_G_BOW_T1 = 23901,
    GC_OBJ_G_BOW_T2 = 23902,
    GC_OBJ_G_BOW_T3 = 23903,
    GC_OBJ_G_TELE = 23904,
    GC_OBJ_G_COMBO_FISH = 25960,

    /* Corrupted Gauntlet prep items */
    GC_OBJ_CG_SCEPTRE = 23820,
    GC_OBJ_CG_AXE = 23821,
    GC_OBJ_CG_PICKAXE = 23822,
    GC_OBJ_CG_HARPOON = 23823,
    GC_OBJ_CG_SHARDS = 23824,
    GC_OBJ_CG_DUST = 23830,
    GC_OBJ_CG_SPIKE = 23831,
    GC_OBJ_CG_BOWSTRING = 23832,
    GC_OBJ_CG_ORB = 23833,
    GC_OBJ_CG_FRAME = 23834,
    GC_OBJ_CG_GRYM = 23835,
    GC_OBJ_CG_LINUM = 23836,
    GC_OBJ_CG_ORE = 23837,
    GC_OBJ_CG_BARK = 23838,
    GC_OBJ_CG_VIAL = 23839,
    GC_OBJ_CG_HELM_T1 = 23840,
    GC_OBJ_CG_HELM_T2 = 23841,
    GC_OBJ_CG_HELM_T3 = 23842,
    GC_OBJ_CG_BODY_T1 = 23843,
    GC_OBJ_CG_BODY_T2 = 23844,
    GC_OBJ_CG_BODY_T3 = 23845,
    GC_OBJ_CG_LEGS_T1 = 23846,
    GC_OBJ_CG_LEGS_T2 = 23847,
    GC_OBJ_CG_LEGS_T3 = 23848,
    GC_OBJ_CG_HALB_T1 = 23849,
    GC_OBJ_CG_HALB_T2 = 23850,
    GC_OBJ_CG_HALB_T3 = 23851,
    GC_OBJ_CG_STAFF_T1 = 23852,
    GC_OBJ_CG_STAFF_T2 = 23853,
    GC_OBJ_CG_STAFF_T3 = 23854,
    GC_OBJ_CG_BOW_T1 = 23855,
    GC_OBJ_CG_BOW_T2 = 23856,
    GC_OBJ_CG_BOW_T3 = 23857,
    GC_OBJ_CG_TELE = 23858,
    GC_OBJ_CG_COMBO_FISH = 25958,
};

enum {
    /* Fortis Colosseum geometry (matches world-ld4.bin and encounter_colosseum_model.inc) */
    GC_COLO_OUT_X = 1795,
    GC_COLO_OUT_Y = 3106,
    GC_COLO_LOBBY_IN_X = 1798,
    GC_COLO_LOBBY_IN_Y = 9506,
    GC_COLO_LOBBY_EXIT_X = 1808,
    GC_COLO_LOBBY_EXIT_Y = 9506,
    GC_COLO_OX = COLO_CORE_SCENE_ORIGIN_X,
    GC_COLO_OY = COLO_CORE_SCENE_ORIGIN_Y,
    GC_COLO_START_X = COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_PLAYER_START_X,
    GC_COLO_START_Y = COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_PLAYER_START_Y,
    GC_COLO_BOSS_MIN_X = COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_BOSS_ARENA_MIN_X,
    GC_COLO_BOSS_MAX_X = COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_BOSS_ARENA_MAX_X,
    GC_COLO_BOSS_MIN_Y = COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_BOSS_ARENA_MIN_Y,
    GC_COLO_BOSS_MAX_Y = COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_BOSS_ARENA_MAX_Y,
    GC_COLO_BOSS_PLAYER_X = COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_BOSS_PLAYER_START_X,
    GC_COLO_BOSS_PLAYER_Y = COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_BOSS_PLAYER_START_Y,
    GC_COLO_SOL_X = COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_SOL_SPAWN_X,
    GC_COLO_SOL_Y = COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_SOL_SPAWN_Y,
    GC_COLO_WAVES = COLO_CORE_NUM_WAVES,
    GC_COLO_REINF_TICKS = COLO_CORE_REINFORCEMENT_TICKS,
    GC_COLO_WAVE_DELAY = COLO_CORE_WAVE_SPAWN_DELAY_TICKS,
    GC_COLO_BOSS_DELAY = COLO_CORE_BOSS_SPAWN_DELAY_TICKS,

    /* Gauntlet geometry (matches world-ld4.bin) */
    GC_G_LOBBY_X = 3032,
    GC_G_LOBBY_Y = 6125,
    GC_G_PLANE = 1,
    GC_G_NORM_OX = 1856,
    GC_G_CG_OX = 1920,
    GC_G_OY = 5632,
    GC_G_START_RX = 3,
    GC_G_START_RY = 2,
    GC_G_BOSS_RX = 3,
    GC_G_BOSS_RY = 3,
    GC_G_PREP_TICKS_NORM = 1000, /* 10m00s */
    GC_G_PREP_TICKS_CG = 750,    /* 7m30s */
};

typedef enum {
    GC_MODE_NONE = 0,
    GC_MODE_COLO = 1,
    GC_MODE_GAUNTLET = 2,
    GC_MODE_CG = 3,
} GcMode;

typedef enum {
    GC_MODAL_NONE = 0,
    GC_MODAL_COLO_DRAFT = 1,
    GC_MODAL_COLO_CLAIM = 2,
    GC_MODAL_SINGING_BOWL = 3,
} GcModalKind;

typedef enum {
    GC_MOD_BEES        = COLO_CORE_MOD_BEES,
    GC_MOD_BLASPHEMY   = COLO_CORE_MOD_BLASPHEMY,
    GC_MOD_DOOM        = COLO_CORE_MOD_DOOM,
    GC_MOD_DYNAMIC_DUO = COLO_CORE_MOD_DYNAMIC_DUO,
    GC_MOD_FRAILTY     = COLO_CORE_MOD_FRAILTY,
    GC_MOD_MANTIMAYHEM = COLO_CORE_MOD_MANTIMAYHEM,
    GC_MOD_MYOPIA      = COLO_CORE_MOD_MYOPIA,
    GC_MOD_REENTRY     = COLO_CORE_MOD_REENTRY,
    GC_MOD_RED_FLAG    = COLO_CORE_MOD_RED_FLAG,
    GC_MOD_RELENTLESS  = COLO_CORE_MOD_RELENTLESS,
    GC_MOD_SOLARFLARE  = COLO_CORE_MOD_SOLARFLARE,
    GC_MOD_QUARTET     = COLO_CORE_MOD_QUARTET,
    GC_MOD_TOTEMIC     = COLO_CORE_MOD_TOTEMIC,
    GC_MOD_VOLATILITY  = COLO_CORE_MOD_VOLATILITY,
    GC_MOD_COUNT       = COLO_CORE_NUM_MODIFIERS,
} GcColoMod;

typedef enum {
    /* Colosseum NPCs */
    GC_MOB_BERSERKER = 0,
    GC_MOB_ARCHER,
    GC_MOB_SEER,
    GC_MOB_SHAMAN,
    GC_MOB_JAGUAR,
    GC_MOB_JAVELIN,
    GC_MOB_SHOCKWAVE,
    GC_MOB_MINOTAUR,
    GC_MOB_MANTICORE,
    GC_MOB_SOL,
    GC_MOB_TOTEM,
    GC_MOB_BEES,
    /* Gauntlet combat NPCs */
    GC_MOB_G_RAT,
    GC_MOB_G_SPIDER,
    GC_MOB_G_BAT,
    GC_MOB_G_UNICORN,
    GC_MOB_G_SCORPION,
    GC_MOB_G_WOLF,
    GC_MOB_G_BEAR,
    GC_MOB_G_DRAGON,
    GC_MOB_G_DARK_BEAST,
    GC_MOB_G_HUNLLEF,
    /* Gauntlet interactive resource spots */
    GC_MOB_RES_ORE,
    GC_MOB_RES_BARK,
    GC_MOB_RES_LINUM,
    GC_MOB_RES_GRYM,
    GC_MOB_RES_FISH,
    GC_MOB_COUNT,
} GcMobKind;

typedef enum {
    GC_SOL_AOE_NONE    = COLO_CORE_SOL_AOE_NONE,
    GC_SOL_AOE_SPEAR1  = COLO_CORE_SOL_AOE_SPEAR1,
    GC_SOL_AOE_SPEAR2  = COLO_CORE_SOL_AOE_SPEAR2,
    GC_SOL_AOE_SHIELD1 = COLO_CORE_SOL_AOE_SHIELD1,
    GC_SOL_AOE_SHIELD2 = COLO_CORE_SOL_AOE_SHIELD2,
} GcSolAoe;

typedef enum {
    GC_BOWL_VIAL = 1,
    GC_BOWL_TELE = 2,
    GC_BOWL_HELM_T1 = 3,
    GC_BOWL_BODY_T1 = 4,
    GC_BOWL_LEGS_T1 = 5,
    GC_BOWL_HELM_T2 = 6,
    GC_BOWL_BODY_T2 = 7,
    GC_BOWL_LEGS_T2 = 8,
    GC_BOWL_HELM_T3 = 9,
    GC_BOWL_BODY_T3 = 10,
    GC_BOWL_LEGS_T3 = 11,
    GC_BOWL_BOW_T1 = 12,
    GC_BOWL_STAFF_T1 = 13,
    GC_BOWL_HALB_T1 = 14,
    GC_BOWL_BOW_T2 = 15,
    GC_BOWL_STAFF_T2 = 16,
    GC_BOWL_HALB_T2 = 17,
    GC_BOWL_BOW_T3 = 18,
    GC_BOWL_STAFF_T3 = 19,
    GC_BOWL_HALB_T3 = 20,
} GcBowlRecipeId;

typedef struct {
    uint16_t out;
    uint16_t base_item;
    uint16_t extra_item;
    uint16_t need_sh;
    uint8_t need_res;
} GcBowlRecipe;

typedef struct {
    uint16_t npc_id;
    uint16_t hp;
    int16_t att, str, def, mag, rng;
    int16_t att_melee, str_melee, att_mag, att_rng, str_rng;
    int16_t def_stab, def_slash, def_crush, def_mag, def_rng;
    uint16_t max_hit;
    uint8_t size, speed, range, style, can_melee, can_move, weakness_style;
} GcMobSpec;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id;
    uint16_t max_hp, max_hit, totem_respawn;
    uint8_t active, kind, attackable, size, speed, range, style, can_melee, can_move, weakness_style;
    uint8_t attack_timer, stun_timer, aux_timer, attack_count;
    uint8_t charges, owner_slot, manti_phase, manti_step;
    uint8_t manti_orbs[3], totem_triggered;
    OsrsNpcCombat combat;
} WorldGcNpc;

typedef struct {
    uint16_t obj;
    uint16_t pad;
    uint32_t qty;
} WorldGcLoot;

typedef struct {
    int16_t x, y;
    uint8_t active, permanent;
} WorldGcPool;

typedef struct {
    int16_t x, y;
    uint8_t active, ticks_left, size, tier;
    uint8_t leaves_pool, permanent_pool;
    uint16_t max_hit;
} WorldGcDelayedAoe;

typedef struct {
    uint8_t active, style, apply_venom, pad;
    uint16_t dmg;
    uint32_t src_world_idx, land_tick;
} WorldGcMantiOrb;

typedef struct {
    int16_t x, y;
    int8_t dir;
    uint8_t active, edge, move_timer, firing_freeze;
} WorldGcSolCrystal;

typedef struct {
    int16_t x, y;
    uint8_t active, ticks_left;
} WorldGcTornado;

typedef struct {
    uint8_t active, phase, boss_slot, force_spear;
    uint8_t last_kind, last_variant, special_cd, immobile_ticks, attack_delay;
    uint8_t aoe_kind, aoe_age;
    int8_t aoe_dx, aoe_dy;
    int16_t aoe_x, aoe_y;
    uint8_t parry_left, parry_land[3], parry_dmg[3], overhead_hist[8];
    uint8_t grapple_active, grapple_slot, grapple_timer, grapple_outcome;
    uint8_t grapple_had_item, next_max_hit, next_max_ticks, crystal_count;
    int16_t laser_cd;
    uint8_t enrage_pool_timer, pad;
    WorldGcSolCrystal crystals[4];
} WorldGcSol;

typedef struct {
    uint8_t started, boss_slot, phase, attack_style;
    uint8_t attacks_left, prot_style, player_hits_on_style, tornado_cd;
    uint16_t prep_ticks_left;
    uint16_t room_discovered_mask;
    uint8_t demi_placed_mask;
    uint8_t lava_timer, lava_warn_ticks, lava_active_ticks, lava_pattern;
    uint8_t pad[3];
    uint32_t pray_disable_tick;
    uint64_t lava_warn[3];
    uint64_t lava_active[3];
    WorldGcTornado tornadoes[GC_MAX_TORNADOES];
} WorldGcGauntlet;

typedef struct {
    uint8_t mode, modal_kind, wave, wave_pending;
    uint8_t reinf_spawned, wave_ticks_lo;
    uint16_t wave_ticks, sol_totem_timer;
    uint32_t wave_spawn_tick, rng_seq;
    uint32_t colo_waves, colo_clears, gauntlet_clears, cg_clears;
    uint8_t gauntlet_reward_ready, gauntlet_reward_cg;
    uint8_t doom_stacks, bee_respawn[3];
    uint16_t mod_mask;
    uint8_t mod_tier[GC_MOD_COUNT];
    int8_t draft_opt[3];
    uint8_t solar_step[4], solar_timer[4], solar_pause[4];
    uint8_t chest_n, pool_n;
    WorldGcLoot chest[GC_MAX_CHEST_SLOTS];
    WorldGcPool pools[GC_MAX_POOLS];
    WorldGcDelayedAoe beams[GC_MAX_BEAMS];
    WorldGcDelayedAoe vol_blasts[GC_MAX_VOL_BLASTS];
    WorldGcDelayedAoe skyfalls[GC_MAX_SKYFALLS];
    WorldGcMantiOrb manti_orbs[GC_MAX_MANTI_ORBS];
    WorldGcSol sol;
    WorldGcGauntlet gauntlet;
    WorldGcNpc npcs[GC_MAX_NPCS];
} WorldGcInst;

typedef struct WorldGauntletColo {
    uint32_t agent_cap;
    uint32_t active_n;
    uint8_t* owned_map;
    WorldGcInst inst[] __attribute__((aligned(16)));
} WorldGauntletColo;

#define GC_COLO_MOD_MAX_TIER COLO_CORE_MOD_MAX_TIER

static const int16_t GC_COLO_PILLAR_XY[COLO_CORE_NUM_PILLARS][2] = {
    {COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_PILLARS[0][0], COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_PILLARS[0][1]},
    {COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_PILLARS[1][0], COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_PILLARS[1][1]},
    {COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_PILLARS[2][0], COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_PILLARS[2][1]},
    {COLO_CORE_SCENE_ORIGIN_X + COLO_CORE_PILLARS[3][0], COLO_CORE_SCENE_ORIGIN_Y + COLO_CORE_PILLARS[3][1]},
};

static inline GcMobSpec gc_mob_spec(uint8_t kind, int corrupted) {
    switch (kind) {
        case GC_MOB_BERSERKER:
            return (GcMobSpec){12816, 48, 110, 110, 80, 110, 110, 150, 90, 0, 0, 0, 50, 50, 50, 0, 75, 29, 1, 6, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_MAGIC};
        case GC_MOB_ARCHER:
            return (GcMobSpec){12814, 50, 110, 110, 80, 110, 110, 150, 0, 0, 150, 10, 0, 0, 0, 75, 50, 14, 1, 6, 1, ATTACK_STYLE_RANGED, 0, 1, ATTACK_STYLE_MELEE};
        case GC_MOB_SEER:
            return (GcMobSpec){12815, 50, 110, 110, 80, 110, 110, 0, 0, 150, 0, 0, 50, 50, 50, 30, 0, 12, 1, 6, 1, ATTACK_STYLE_MAGIC, 0, 1, ATTACK_STYLE_RANGED};
        case GC_MOB_SHAMAN:
            return (GcMobSpec){12811, 125, 100, 90, 90, 220, 160, 0, 0, 50, 0, 0, 30, 30, 30, 15, 50, 28, 1, 5, 10, ATTACK_STYLE_MAGIC, 0, 1, ATTACK_STYLE_NONE};
        case GC_MOB_JAGUAR:
            return (GcMobSpec){12810, 125, 200, 330, 125, 100, 160, 0, 25, 0, 0, 0, 30, 30, 30, 15, 45, 47, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_JAVELIN:
            return (GcMobSpec){12817, 225, 200, 300, 190, 225, 360, 0, 0, 0, 25, 20, 15, 15, 15, 20, 30, 48, 3, 5, 15, ATTACK_STYLE_RANGED, 0, 1, ATTACK_STYLE_NONE};
        case GC_MOB_SHOCKWAVE:
            return (GcMobSpec){12819, 125, 120, 190, 150, 350, 220, 0, 0, 55, 0, 0, 15, 15, 15, 5, 35, 56, 3, 5, 15, ATTACK_STYLE_MAGIC, 0, 1, ATTACK_STYLE_NONE};
        case GC_MOB_MINOTAUR:
            return (GcMobSpec){12812, 225, 300, 360, 190, 250, 120, 15, 64, 0, 0, 0, 0, 0, 0, 0, 12, 74, 3, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_MANTICORE:
            return (GcMobSpec){12818, 250, 300, 300, 250, 300, 350, 0, 0, 0, 0, 0, 0, 0, 0, 10, 25, 36, 3, 10, 15, ATTACK_STYLE_RANGED, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_SOL:
            return (GcMobSpec){12821, 1500, 350, 400, 200, 300, 350, 250, 5, 0, 150, 5, 65, 5, 30, 750, 825, 44, 5, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_TOTEM:
            return (GcMobSpec){12825, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, ATTACK_STYLE_NONE, 0, 0, ATTACK_STYLE_NONE};
        case GC_MOB_BEES:
            return (GcMobSpec){12823, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 2, 0, 1, ATTACK_STYLE_NONE, 0, 1, ATTACK_STYLE_NONE};
        /* Gauntlet mobs (wiki exact Normal / Corrupted stats) */
        case GC_MOB_G_RAT:
            return corrupted ? (GcMobSpec){9040, 18, 30, 30, 20, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9026, 14, 20, 20, 15, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_SPIDER:
            return corrupted ? (GcMobSpec){9041, 18, 30, 30, 20, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 1, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9027, 14, 20, 20, 15, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_BAT:
            return corrupted ? (GcMobSpec){9042, 20, 36, 36, 22, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9028, 15, 25, 25, 15, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_UNICORN:
            return corrupted ? (GcMobSpec){9043, 45, 76, 76, 62, 1, 1, 15, 15, 0, 0, 0, 10, 10, 10, 10, 10, 12, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9029, 34, 52, 52, 42, 1, 1, 10, 10, 0, 0, 0, 5, 5, 5, 5, 5, 9, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_SCORPION:
            return corrupted ? (GcMobSpec){9044, 50, 76, 76, 62, 1, 1, 15, 15, 0, 0, 0, 10, 10, 10, 10, 10, 13, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9030, 38, 52, 52, 42, 1, 1, 10, 10, 0, 0, 0, 5, 5, 5, 5, 5, 10, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_WOLF:
            return corrupted ? (GcMobSpec){9045, 52, 82, 82, 62, 1, 1, 20, 20, 0, 0, 0, 10, 10, 10, 10, 10, 14, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9031, 40, 58, 58, 42, 1, 1, 15, 15, 0, 0, 0, 5, 5, 5, 5, 5, 11, 2, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_BEAR:
            return corrupted ? (GcMobSpec){9046, 100, 142, 142, 122, 1, 1, 30, 30, 0, 0, 0, 20, 20, 20, 20, 20, 48, 3, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9032, 100, 92, 92, 82, 1, 1, 20, 20, 0, 0, 0, 10, 10, 10, 10, 10, 28, 3, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_DRAGON:
            return corrupted ? (GcMobSpec){9047, 100, 142, 142, 122, 142, 1, 30, 30, 30, 0, 0, 20, 20, 20, 20, 20, 48, 4, 5, 10, ATTACK_STYLE_MAGIC, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9033, 100, 92, 92, 82, 92, 1, 20, 20, 20, 0, 0, 10, 10, 10, 10, 10, 28, 4, 5, 10, ATTACK_STYLE_MAGIC, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_DARK_BEAST:
            return corrupted ? (GcMobSpec){9048, 100, 142, 142, 122, 1, 142, 30, 30, 0, 30, 30, 20, 20, 20, 20, 20, 48, 3, 5, 10, ATTACK_STYLE_RANGED, 1, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9034, 100, 92, 92, 82, 1, 92, 20, 20, 0, 20, 20, 10, 10, 10, 10, 10, 28, 3, 5, 10, ATTACK_STYLE_RANGED, 1, 1, ATTACK_STYLE_NONE};
        case GC_MOB_G_HUNLLEF:
            return corrupted ? (GcMobSpec){9035, 1000, 240, 240, 240, 240, 240, 76, 76, 76, 76, 76, 20, 20, 20, 20, 20, 68, 5, 5, 15, ATTACK_STYLE_RANGED, 0, 1, ATTACK_STYLE_NONE}
                             : (GcMobSpec){9021, 600, 240, 240, 240, 240, 240, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 48, 5, 5, 15, ATTACK_STYLE_RANGED, 0, 1, ATTACK_STYLE_NONE};
        case GC_MOB_RES_ORE:
            return (GcMobSpec){9050, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, ATTACK_STYLE_NONE, 0, 0, ATTACK_STYLE_NONE};
        case GC_MOB_RES_BARK:
            return (GcMobSpec){9051, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, ATTACK_STYLE_NONE, 0, 0, ATTACK_STYLE_NONE};
        case GC_MOB_RES_LINUM:
            return (GcMobSpec){9052, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, ATTACK_STYLE_NONE, 0, 0, ATTACK_STYLE_NONE};
        case GC_MOB_RES_GRYM:
            return (GcMobSpec){9053, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, ATTACK_STYLE_NONE, 0, 0, ATTACK_STYLE_NONE};
        case GC_MOB_RES_FISH:
            return (GcMobSpec){1517, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, ATTACK_STYLE_NONE, 0, 0, ATTACK_STYLE_NONE};
        default:
            return (GcMobSpec){12816, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 5, 1, ATTACK_STYLE_MELEE, 1, 1, ATTACK_STYLE_NONE};
    }
}

/* ---- lazy allocation & ownership ---- */

static inline WorldGauntletColo* gc_ensure(World* w) {
    if (w->gauntlet_colo) return w->gauntlet_colo;
    uint32_t ac = w->agent_count ? w->agent_count : 1u;
    size_t bytes = sizeof(WorldGauntletColo) + ac * sizeof(WorldGcInst);
    WorldGauntletColo* gc = (WorldGauntletColo*)calloc(1, bytes + w->owned_cap);
    if (!gc) world_abort("world gauntlet_colo allocation failed");
    gc->agent_cap = ac;
    gc->owned_map = (uint8_t*)gc + bytes;
    memset(gc->owned_map, GC_NO_SLOT, w->owned_cap);
    for (uint32_t a = 0; a < ac; a++) {
        gc->inst[a].sol.boss_slot = GC_NO_SLOT;
        gc->inst[a].gauntlet.boss_slot = GC_NO_SLOT;
    }
    w->gauntlet_colo = gc;
    return gc;
}

static inline void world_gc_destroy(WorldGauntletColo* gc) {
    free(gc);
}

static inline const WorldGcInst* world_gc_inst(const World* w, uint32_t agent) {
    if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap) return NULL;
    return &w->gauntlet_colo->inst[agent];
}

static inline int world_gc_owns_npc(const World* w, uint32_t i) {
    if (!w->gauntlet_colo || i < w->s->npc_spawn_count || i >= w->npc_count) return 0;
    uint32_t k = i - w->s->npc_spawn_count;
    return w->gauntlet_colo->owned_map[k] != GC_NO_SLOT;
}

static inline int world_gc_has_agent(const World* w, uint32_t agent) {
    return w->gauntlet_colo && agent < w->gauntlet_colo->agent_cap && w->gauntlet_colo->inst[agent].mode != GC_MODE_NONE;
}

static inline WorldGcNpc* gc_npc_of(const World* w, uint32_t i, uint32_t* out_agent, uint8_t* out_slot) {
    WorldGauntletColo* gc = w->gauntlet_colo;
    uint32_t ag;
    uint8_t slot = world_boss_instance_slot(w, i, gc->owned_map, gc->agent_cap, &ag);
    if (slot == GC_NO_SLOT) return NULL;
    if (out_agent) *out_agent = ag;
    if (out_slot) *out_slot = slot;
    return &gc->inst[ag].npcs[slot];
}

static inline uint32_t gc_rand(const World* w, uint32_t agent, WorldGcInst* inst, uint32_t bound) {
    uint32_t seq = inst->rng_seq++;
    return world_rng_below(world_rng(w->seed, w->tick, (agent << 16) ^ seq, GC_RNG_BASE + (seq & 0xFFu)), bound);
}

static inline int gc_mod_tier(const WorldGcInst* inst, uint8_t mod) {
    return (inst->mod_mask & (1u << mod)) ? inst->mod_tier[mod] : 0;
}

static inline int gc_is_resource_kind(uint8_t kind) {
    return kind >= GC_MOB_RES_ORE && kind <= GC_MOB_RES_FISH;
}

static inline int gc_is_gauntlet_obj(uint16_t obj) {
    return (obj >= 23820 && obj <= 23904) || (obj >= 25958 && obj <= 25961);
}

static inline int gc_gauntlet_ox(uint8_t mode) {
    return mode == GC_MODE_CG ? GC_G_CG_OX : GC_G_NORM_OX;
}

/* ---- collision, LoS & helpers ---- */

static inline int gc_tile_walkable(const World* w, const WorldGcInst* inst, int x, int y, int size, uint8_t plane) {
    if (inst->mode == GC_MODE_COLO) {
        if (inst->wave == GC_COLO_WAVES && inst->sol.active) {
            if (x < GC_COLO_BOSS_MIN_X + 1 || x + size - 1 > GC_COLO_BOSS_MAX_X - 1 ||
                y < GC_COLO_BOSS_MIN_Y + 1 || y + size - 1 > GC_COLO_BOSS_MAX_Y - 1)
                return 0;
        } else {
            if (x < GC_COLO_OX || x + size - 1 > GC_COLO_OX + 33 || y < GC_COLO_OY || y + size - 1 > GC_COLO_OY + 33) return 0;
        }
    } else {
        int ox = gc_gauntlet_ox(inst->mode);
        if (x < ox || x + size - 1 > ox + 63 || y < GC_G_OY || y + size - 1 > GC_G_OY + 63) return 0;
        if (inst->gauntlet.started) {
            int bx0 = ox + GC_G_BOSS_RX * 16 + 2, by0 = GC_G_OY + GC_G_BOSS_RY * 16 + 2;
            if (x < bx0 || x + size - 1 > bx0 + 11 || y < by0 || y + size - 1 > by0 + 11) return 0;
        }
    }
    for (int dx = 0; dx < size; dx++)
        for (int dy = 0; dy < size; dy++)
            if ((world_flags(w, (uint32_t)(x + dx), (uint32_t)(y + dy), plane) & OSRS_WORLD_FLOOR_BLOCKED) != 0)
                return 0;
    return 1;
}

static inline int gc_npc_collides_peer(const World* w, const WorldGcInst* inst, uint8_t self_slot, int x, int y, int size) {
    for (uint8_t s = 0; s < GC_MAX_NPCS; s++) {
        if (s == self_slot || !inst->npcs[s].active || gc_is_resource_kind(inst->npcs[s].kind)) continue;
        if (inst->npcs[s].kind == GC_MOB_BEES || inst->npcs[s].kind == GC_MOB_TOTEM) continue;
        const WorldNpc* m = &w->npcs[inst->npcs[s].world_idx];
        if (los_aabb_overlap(x, y, size, m->x, m->y, m->size)) return 1;
    }
    return 0;
}

static inline int gc_los_clear(const World* w, uint8_t plane, int ax, int ay, int asz, int tx, int ty, int tsz, int range) {
    int dist = encounter_rect_distance(ax, ay, asz, tx, ty, tsz);
    if (dist == 0 || dist > range) return 0;
    if (range == 1) return dist == 1;
    return world_line_of_sight(w, plane, ax + asz / 2, ay + asz / 2, tx, ty, tsz, tsz);
}

static inline int world_gc_player_los(const World* w, const WorldAgent* a, uint32_t i) {
    const WorldNpc* n = &w->npcs[i];
    return world_line_of_sight(w, a->plane, a->p.x, a->p.y, n->x, n->y, n->size, n->size);
}

static inline int world_gc_attack_range(const World* w, uint32_t agent, int range) {
    if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap) return range;
    const WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    if (inst->mode != GC_MODE_COLO || range <= 1) return range;
    return colo_core_myopia_range(range, gc_mod_tier(inst, GC_MOD_MYOPIA));
}

/* ---- spawn / despawn ---- */

static inline uint8_t gc_spawn_npc(World* w, uint32_t agent, uint8_t kind, int x, int y, uint8_t plane) {
    WorldGauntletColo* gc = w->gauntlet_colo;
    WorldGcInst* inst = &gc->inst[agent];
    uint8_t slot = GC_NO_SLOT;
    for (uint8_t s = 0; s < GC_MAX_NPCS; s++)
        if (!inst->npcs[s].active) { slot = s; break; }
    if (slot == GC_NO_SLOT) world_abort("gc_spawn_npc: gc npc slots full");

    int corrupted = inst->mode == GC_MODE_CG;
    GcMobSpec sp = gc_mob_spec(kind, corrupted);
    uint32_t i = world_boss_spawn_npc_ex(w, agent, WBOSS_GAUNTLET_COLO, sp.npc_id, x, y, plane, sp.size, sp.hp, WBOSS_SPAWN_INSTANCED);
    uint32_t k = i - w->s->npc_spawn_count;
    w->npcs[i].mode = WORLD_NPC_COMBAT;
    w->combat.npc[i].target = agent;

    WorldGcNpc* gn = &inst->npcs[slot];
    memset(gn, 0, sizeof(*gn));
    gn->world_idx = i;
    gn->npc_id = sp.npc_id;
    gn->max_hp = sp.hp;
    gn->max_hit = sp.max_hit;
    gn->active = 1;
    gn->kind = kind;
    gn->attackable = (uint8_t)(!gc_is_resource_kind(kind));
    gn->size = sp.size;
    gn->speed = sp.speed;
    gn->range = sp.range;
    gn->style = sp.style;
    gn->can_melee = sp.can_melee;
    gn->can_move = sp.can_move;
    gn->weakness_style = sp.weakness_style;
    gn->attack_timer = sp.speed;
    gn->owner_slot = GC_NO_SLOT;
    gn->charges = kind == GC_MOB_RES_FISH ? 4u : (gc_is_resource_kind(kind) ? 3u : 0u);
    if (kind == GC_MOB_MANTICORE) {
        gn->manti_phase = 0;
        gn->stun_timer = COLO_CORE_MANTICORE_ACTIVATION_TICKS;
    } else if (colo_core_type_is_warbander(kind)) {
        gn->attack_timer = (uint8_t)colo_core_warband_window_offset(kind);
    }
    gn->combat = (OsrsNpcCombat){
        .att_level = sp.att, .str_level = sp.str, .def_level = sp.def, .magic_level = sp.mag, .ranged_level = sp.rng,
        .att_bonus_melee = sp.att_melee, .str_bonus_melee = sp.str_melee,
        .att_bonus_magic = sp.att_mag, .att_bonus_ranged = sp.att_rng, .str_bonus_ranged = sp.str_rng,
        .def_stab = sp.def_stab, .def_slash = sp.def_slash, .def_crush = sp.def_crush,
        .def_magic = sp.def_mag, .def_light = sp.def_rng, .def_standard = sp.def_rng, .def_heavy = sp.def_rng,
        .weak_element = 0xFF,
    };
    gc->owned_map[k] = slot;
    return slot;
}

static inline void gc_despawn_slot(World* w, uint32_t agent, uint8_t slot) {
    WorldGauntletColo* gc = w->gauntlet_colo;
    WorldGcInst* inst = &gc->inst[agent];
    WorldGcNpc* gn = &inst->npcs[slot];
    if (!gn->active) return;
    uint32_t i = gn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    if (k < w->owned_cap) gc->owned_map[k] = GC_NO_SLOT;
    world_boss_despawn_npc(w, i, 1);
    gn->active = 0;
    if (inst->sol.boss_slot == slot) inst->sol.boss_slot = GC_NO_SLOT;
    if (inst->gauntlet.boss_slot == slot) inst->gauntlet.boss_slot = GC_NO_SLOT;
}

static inline void gc_clear_npcs_ex(World* w, uint32_t agent, int clear_permanent_pools) {
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    for (uint8_t s = 0; s < GC_MAX_NPCS; s++)
        if (inst->npcs[s].active) gc_despawn_slot(w, agent, s);
    memset(inst->beams, 0, sizeof(inst->beams));
    memset(inst->vol_blasts, 0, sizeof(inst->vol_blasts));
    memset(inst->skyfalls, 0, sizeof(inst->skyfalls));
    memset(inst->manti_orbs, 0, sizeof(inst->manti_orbs));
    if (clear_permanent_pools) {
        memset(inst->pools, 0, sizeof(inst->pools));
        inst->pool_n = 0;
    } else {
        uint8_t out = 0;
        for (uint8_t i = 0; i < inst->pool_n; i++) {
            if (inst->pools[i].active && inst->pools[i].permanent)
                inst->pools[out++] = inst->pools[i];
        }
        for (uint8_t i = out; i < inst->pool_n; i++)
            memset(&inst->pools[i], 0, sizeof(inst->pools[i]));
        inst->pool_n = out;
    }
}

static inline void gc_clear_npcs(World* w, uint32_t agent) {
    gc_clear_npcs_ex(w, agent, 1);
}

static inline void gc_strip_gauntlet_items(WorldAgent* a) {
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (a->inv.obj[s] != OSRS_OBJ_NONE && gc_is_gauntlet_obj(a->inv.obj[s])) {
            a->inv.obj[s] = OSRS_OBJ_NONE;
            a->inv.count[s] = 0;
            a->inv.rev = osrs_rev_next(a->inv.rev);
        }
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (a->worn.obj[s] != OSRS_OBJ_NONE && gc_is_gauntlet_obj(a->worn.obj[s])) {
            a->worn.obj[s] = OSRS_OBJ_NONE;
            a->worn.count[s] = 0;
            a->worn.rev = osrs_rev_next(a->worn.rev);
        }
}

static inline void gc_step_toward(World* w, const WorldGcInst* inst, uint8_t slot, int tx, int ty, int tsz, uint8_t plane) {
    const WorldGcNpc* gn = &inst->npcs[slot];
    WorldNpc* n = &w->npcs[gn->world_idx];
    int dx = tx > (int)n->x ? 1 : tx < (int)n->x ? -1 : 0;
    int dy = ty > (int)n->y ? 1 : ty < (int)n->y ? -1 : 0;
    int try_xy[3][2] = {{(int)n->x + dx, (int)n->y + dy}, {(int)n->x + dx, (int)n->y}, {(int)n->x, (int)n->y + dy}};
    for (int c = 0; c < 3; c++) {
        int nx = try_xy[c][0], ny = try_xy[c][1];
        if (nx == (int)n->x && ny == (int)n->y) continue;
        if (los_aabb_overlap(nx, ny, gn->size, tx, ty, tsz)) continue;
        if (!gc_tile_walkable(w, inst, nx, ny, gn->size, plane)) continue;
        if (gc_npc_collides_peer(w, inst, slot, nx, ny, gn->size)) continue;
        world_boss_move_npc(w, gn->world_idx, nx, ny, 1);
        return;
    }
}

/* ---- Colosseum loot chest & modifiers ---- */

static inline void gc_colo_chest_add(WorldGcInst* inst, uint16_t obj, uint32_t qty) {
    if (!qty) return;
    for (uint8_t i = 0; i < inst->chest_n; i++) {
        if (inst->chest[i].obj == obj) {
            inst->chest[i].qty += qty;
            return;
        }
    }
    if (inst->chest_n < GC_MAX_CHEST_SLOTS) {
        inst->chest[inst->chest_n++] = (WorldGcLoot){obj, 0, qty};
    }
}

static inline void gc_colo_roll_wave_loot(World* w, uint32_t agent, WorldGcInst* inst, uint8_t completed_wave) {
    /* Escalating Sunfire splinters + uniques (Echo crystal W3+, Sunfire fanatic W4+, Tonalztics W7+, Dizana's quiver W12). */
    uint32_t splinters = 60u + (uint32_t)completed_wave * (uint32_t)completed_wave * 8u + gc_rand(w, agent, inst, 40u);
    gc_colo_chest_add(inst, GC_OBJ_SUNFIRE_SPLINTERS, splinters);

    if (completed_wave >= 3 && gc_rand(w, agent, inst, completed_wave >= 10 ? 12u : 30u) == 0)
        gc_colo_chest_add(inst, GC_OBJ_ECHO_CRYSTAL, 1);
    if (completed_wave >= 4 && gc_rand(w, agent, inst, completed_wave >= 10 ? 10u : 28u) == 0) {
        uint16_t sunfire[3] = {GC_OBJ_SUNFIRE_HELM, GC_OBJ_SUNFIRE_BODY, GC_OBJ_SUNFIRE_LEGS};
        gc_colo_chest_add(inst, sunfire[gc_rand(w, agent, inst, 3)], 1);
    }
    if (completed_wave >= 7 && gc_rand(w, agent, inst, completed_wave == 12 ? 25u : 60u) == 0)
        gc_colo_chest_add(inst, GC_OBJ_TONALZTICS, 1);

    /* Standard loot roll */
    uint32_t r = gc_rand(w, agent, inst, 4);
    if (r == 0) gc_colo_chest_add(inst, GC_OBJ_COINS, 20000u * completed_wave);
    else if (r == 1) gc_colo_chest_add(inst, GC_OBJ_DEATH_RUNE, 100u * completed_wave);
    else if (r == 2) gc_colo_chest_add(inst, GC_OBJ_BLOOD_RUNE, 80u * completed_wave);
    else gc_colo_chest_add(inst, GC_OBJ_ONYX_BOLTS_E, 15u * completed_wave);

    if (completed_wave == GC_COLO_WAVES) {
        gc_colo_chest_add(inst, GC_OBJ_DIZANAS_QUIVER, 1);
        if (gc_rand(w, agent, inst, 200) == 0)
            gc_colo_chest_add(inst, GC_OBJ_SMOL_HEREDIT, 1);
    }
}

static inline void gc_colo_open_draft(World* w, uint32_t agent, WorldGcInst* inst, uint8_t next_wave_idx) {
    inst->draft_opt[0] = inst->draft_opt[1] = inst->draft_opt[2] = -1;
    if (next_wave_idx == 0) {
        int8_t first[COLO_CORE_MODIFIER_DRAFT_OPTIONS];
        for (int i = 0; i < COLO_CORE_MODIFIER_DRAFT_OPTIONS; i++)
            first[i] = (int8_t)COLO_CORE_FIRST_DRAFT_OPTIONS[i];
        for (int i = COLO_CORE_MODIFIER_DRAFT_OPTIONS - 1; i > 0; i--) {
            uint32_t j = gc_rand(w, agent, inst, (uint32_t)(i + 1));
            int8_t tmp = first[i];
            first[i] = first[j];
            first[j] = tmp;
        }
        for (int i = 0; i < COLO_CORE_MODIFIER_DRAFT_OPTIONS; i++) inst->draft_opt[i] = first[i];
    } else {
        uint8_t pool[GC_MOD_COUNT];
        uint8_t wt[GC_MOD_COUNT];
        int pn = 0, total = 0;
        for (uint8_t m = 0; m < GC_MOD_COUNT; m++) {
            if (!colo_core_mod_eligible(m, inst->mod_tier[m], next_wave_idx)) continue;
            pool[pn] = m;
            uint8_t wv = (inst->mod_mask & (1u << m)) && inst->mod_tier[m] < COLO_CORE_MOD_MAX_TIER[m]
                             ? COLO_CORE_DRAFT_UPGRADE_WEIGHT : 1u;
            wt[pn] = wv;
            total += wv;
            pn++;
        }
        for (int o = 0; o < COLO_CORE_MODIFIER_DRAFT_OPTIONS && pn > 0; o++) {
            int roll = (int)gc_rand(w, agent, inst, (uint32_t)total);
            int pick = 0;
            while (roll >= wt[pick]) roll -= wt[pick++];
            inst->draft_opt[o] = (int8_t)pool[pick];
            total -= wt[pick];
            pool[pick] = pool[pn - 1];
            wt[pick] = wt[pn - 1];
            pn--;
        }
    }
    inst->modal_kind = GC_MODAL_COLO_DRAFT;
    w_pause(w, agent, WORLD_MODAL_DIALOG, WORLD_SCRIPT_GAUNTLET_COLO, &WORLD_NO_TARGET, 0);
}

static inline void gc_colo_apply_frailty_clamp(WorldAgent* a, const WorldGcInst* inst) {
    int tier = gc_mod_tier(inst, GC_MOD_FRAILTY);
    if (!tier) return;
    int max_hp = colo_core_frailty_max_hp(a->p.base[OSRS_SKILL_HITPOINTS], tier);
    if (a->p.current[OSRS_SKILL_HITPOINTS] > max_hp) a->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)max_hp;
}

static inline void gc_colo_on_player_damaged(World* w, uint32_t agent, WorldGcInst* inst, int damage) {
    if (damage <= 0 || inst->mode != GC_MODE_COLO) return;
    WorldAgent* a = &w->agents[agent];
    int blas = gc_mod_tier(inst, GC_MOD_BLASPHEMY);
    if (blas > 0 && a->p.current[OSRS_SKILL_PRAYER] > 0) {
        int drain = colo_core_blasphemy_drain(damage, blas);
        a->p.current[OSRS_SKILL_PRAYER] = (int16_t)(a->p.current[OSRS_SKILL_PRAYER] > drain ? a->p.current[OSRS_SKILL_PRAYER] - drain : 0);
        if (a->p.current[OSRS_SKILL_PRAYER] == 0) {
            world_prayers_set(a, 0);
            a->c.prayers_on = 0;
        }
    }
    int doom = gc_mod_tier(inst, GC_MOD_DOOM);
    if (doom > 0) {
        if (inst->doom_stacks < 255) inst->doom_stacks++;
        if (colo_core_doom_is_lethal(doom, inst->doom_stacks) && a->c.life == WORLD_LIFE_ALIVE) {
            world_boss_damage_agent(w, agent, a->p.current[OSRS_SKILL_HITPOINTS], WORLD_NONE32, 1);
        }
    }
}

static inline void gc_colo_deal_typeless(World* w, uint32_t agent, WorldGcInst* inst, int dmg) {
    if (dmg <= 0) return;
    int applied = world_boss_damage_agent(w, agent, dmg, WORLD_NONE32, 1);
    gc_colo_on_player_damaged(w, agent, inst, applied);
}

static inline void gc_colo_add_pool(WorldGcInst* inst, int x, int y, uint8_t permanent) {
    for (uint8_t i = 0; i < inst->pool_n; i++) {
        if (inst->pools[i].active && inst->pools[i].x == x && inst->pools[i].y == y) {
            if (permanent) inst->pools[i].permanent = 1;
            return;
        }
    }
    uint8_t slot = inst->pool_n < GC_MAX_POOLS ? inst->pool_n++ : (uint8_t)(inst->rng_seq % GC_MAX_POOLS);
    inst->pools[slot] = (WorldGcPool){(int16_t)x, (int16_t)y, 1, permanent};
}

static inline int gc_colo_pool_at(const WorldGcInst* inst, int x, int y) {
    for (uint8_t i = 0; i < inst->pool_n; i++)
        if (inst->pools[i].active && inst->pools[i].x == x && inst->pools[i].y == y) return 1;
    return 0;
}

static inline void gc_colo_cleanup(World* w, uint32_t agent) {
    WorldGauntletColo* gc = w->gauntlet_colo;
    WorldGcInst* inst = &gc->inst[agent];
    if (inst->mode != GC_MODE_COLO) return;
    gc_clear_npcs_ex(w, agent, 1);
    w_close_modal(w, agent);
    inst->mode = GC_MODE_NONE;
    inst->modal_kind = GC_MODAL_NONE;
    inst->wave = 0;
    inst->wave_pending = 0;
    inst->chest_n = 0;
    inst->mod_mask = 0;
    inst->doom_stacks = 0;
    inst->sol_totem_timer = 0;
    memset(inst->mod_tier, 0, sizeof(inst->mod_tier));
    memset(&inst->sol, 0, sizeof(inst->sol));
    inst->sol.boss_slot = GC_NO_SLOT;
    if (gc->active_n) gc->active_n--;
}

static inline void gc_colo_finish(World* w, uint32_t agent, int claim_loot) {
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    if (inst->mode != GC_MODE_COLO) return;

    WorldGcLoot saved[GC_MAX_CHEST_SLOTS];
    uint8_t saved_n = claim_loot ? inst->chest_n : 0;
    if (saved_n) memcpy(saved, inst->chest, saved_n * sizeof(WorldGcLoot));

    gc_colo_cleanup(w, agent);

    uint32_t out_tile = osrs_world_pack_tile(GC_COLO_LOBBY_EXIT_X, GC_COLO_LOBBY_EXIT_Y, 0);
    world_death_clear_combat(w, agent);
    world_agent_place(w, agent, GC_COLO_LOBBY_EXIT_X, GC_COLO_LOBBY_EXIT_Y, 0);
    w_anim(w, agent, WORLD_ANIM_RESET);

    for (uint8_t i = 0; i < saved_n; i++)
        world_boss_loot_drop_at(w, agent, saved[i].obj, saved[i].qty, out_tile, 1);
}

/* ---- Colosseum wave spawning ---- */

static inline void gc_colo_pick_spawn(World* w, uint32_t agent, WorldGcInst* inst, uint8_t kind, int* out_x, int* out_y) {
    GcMobSpec sp = gc_mob_spec(kind, 0);
    const WorldAgent* a = &w->agents[agent];
    if (kind == GC_MOB_SOL) {
        *out_x = GC_COLO_SOL_X;
        *out_y = GC_COLO_SOL_Y;
        return;
    }
    if (colo_core_type_is_warbander(kind)) {
        int bw = COLO_CORE_WARBAND_BOX_MAX_X - COLO_CORE_WARBAND_BOX_MIN_X + 1;
        int bh = COLO_CORE_WARBAND_BOX_MAX_Y - COLO_CORE_WARBAND_BOX_MIN_Y + 1;
        for (int tries = 0; tries < 24; tries++) {
            int x = GC_COLO_OX + COLO_CORE_WARBAND_BOX_MIN_X + (int)gc_rand(w, agent, inst, (uint32_t)bw);
            int y = GC_COLO_OY + COLO_CORE_WARBAND_BOX_MIN_Y + (int)gc_rand(w, agent, inst, (uint32_t)bh);
            if (gc_tile_walkable(w, inst, x, y, 1, 0) && !gc_npc_collides_peer(w, inst, GC_NO_SLOT, x, y, 1)) {
                *out_x = x;
                *out_y = y;
                return;
            }
        }
    }
    for (int tries = 0; tries < 32; tries++) {
        uint32_t idx = gc_rand(w, agent, inst, COLO_CORE_NUM_SPAWN_ANCHORS);
        int x = GC_COLO_OX + COLO_CORE_SPAWN_ANCHORS[idx][0];
        int y = GC_COLO_OY + COLO_CORE_SPAWN_ANCHORS[idx][1];
        if (encounter_rect_distance(x, y, sp.size, a->p.x, a->p.y, 1) < 3 && tries < 20) continue;
        if (gc_tile_walkable(w, inst, x, y, sp.size, 0) && !gc_npc_collides_peer(w, inst, GC_NO_SLOT, x, y, sp.size)) {
            *out_x = x;
            *out_y = y;
            return;
        }
    }
    *out_x = GC_COLO_OX + 16;
    *out_y = GC_COLO_OY + 19;
}

static inline void gc_colo_spawn_totem_for(World* w, uint32_t agent, WorldGcInst* inst, uint8_t owner_slot) {
    if (!gc_mod_tier(inst, GC_MOD_TOTEMIC)) return;
    const WorldNpc* mn = &w->npcs[inst->npcs[owner_slot].world_idx];
    int tx = (int)mn->x, ty = (int)mn->y - 1;
    if (!gc_tile_walkable(w, inst, tx, ty, 1, 0)) tx = (int)mn->x + mn->size, ty = (int)mn->y;
    if (!gc_tile_walkable(w, inst, tx, ty, 1, 0)) tx = GC_COLO_OX + 16, ty = GC_COLO_OY + 16;
    uint8_t ts = gc_spawn_npc(w, agent, GC_MOB_TOTEM, tx, ty, 0);
    inst->npcs[ts].owner_slot = owner_slot;
    inst->npcs[ts].aux_timer = COLO_CORE_TOTEM_SPAWN_HEAL_DELAY;
}

static inline void gc_colo_spawn_wave(World* w, uint32_t agent, WorldGcInst* inst, uint8_t wave_num) {
    gc_clear_npcs_ex(w, agent, 0);
    inst->wave = wave_num;
    inst->wave_pending = 0;
    inst->reinf_spawned = 0;
    inst->wave_ticks = 0;
    inst->doom_stacks = 0; /* COLO_CORE_DOOM_RESET_PER_WAVE: reset Doom stacks at every wave start */
    inst->sol_totem_timer = 0;
    memset(&inst->sol, 0, sizeof(inst->sol));
    inst->sol.boss_slot = GC_NO_SLOT;

    const ColoCoreWaveDef* wd = &COLO_CORE_WAVES[wave_num - 1];
    if (wave_num == GC_COLO_WAVES) {
        /* Sol Heredit boss arena */
        world_agent_place(w, agent, GC_COLO_BOSS_PLAYER_X, GC_COLO_BOSS_PLAYER_Y, 0);
        inst->sol.active = 1;
        inst->sol.force_spear = 1;
        inst->sol.laser_cd = COLO_CORE_SOL_CRYSTAL_COOLDOWN_MIN;
        inst->sol.boss_slot = gc_spawn_npc(w, agent, GC_MOB_SOL, GC_COLO_SOL_X, GC_COLO_SOL_Y, 0);
    } else {
        for (int m = 0; m < wd->count; m++) {
            int sx, sy;
            gc_colo_pick_spawn(w, agent, inst, wd->types[m], &sx, &sy);
            gc_spawn_npc(w, agent, wd->types[m], sx, sy, 0);
        }
        if (gc_mod_tier(inst, GC_MOD_QUARTET)) {
            uint8_t extra[3] = {GC_MOB_BERSERKER, GC_MOB_ARCHER, GC_MOB_SEER};
            uint8_t ek = extra[gc_rand(w, agent, inst, 3)];
            int sx, sy;
            gc_colo_pick_spawn(w, agent, inst, ek, &sx, &sy);
            gc_spawn_npc(w, agent, ek, sx, sy, 0);
        }
        if (gc_mod_tier(inst, GC_MOD_RED_FLAG) && wd->reinforce_count > 0 && wd->reinforce[0] == GC_MOB_MINOTAUR) {
            int sx, sy;
            gc_colo_pick_spawn(w, agent, inst, GC_MOB_MINOTAUR, &sx, &sy);
            gc_spawn_npc(w, agent, GC_MOB_MINOTAUR, sx, sy, 0);
            inst->reinf_spawned = 1;
        }
    }

    int bees = gc_mod_tier(inst, GC_MOD_BEES);
    for (int b = 0; b < bees; b++) {
        int bx = GC_COLO_OX + 15 + b * 2, by = GC_COLO_OY + 24;
        if (!gc_tile_walkable(w, inst, bx, by, 2, 0)) bx = GC_COLO_OX + 16, by = GC_COLO_OY + 16;
        uint8_t bs = gc_spawn_npc(w, agent, GC_MOB_BEES, bx, by, 0);
        inst->npcs[bs].aux_timer = COLO_CORE_BEE_MOVE_INTERVAL;
        inst->bee_respawn[b] = 0;
    }
    int sf_tier = gc_mod_tier(inst, GC_MOD_SOLARFLARE);
    if (sf_tier > 0) {
        for (int p = 0; p < COLO_CORE_NUM_PILLARS; p++) {
            inst->solar_step[p] = (uint8_t)((p * 4) & 15);
            inst->solar_timer[p] = (uint8_t)colo_core_solarflare_move_interval(sf_tier);
            inst->solar_pause[p] = 0;
        }
    }
}

static inline void world_gc_enter_colosseum(World* w, uint32_t agent) {
    WorldGauntletColo* gc = gc_ensure(w);
    WorldGcInst* inst = &gc->inst[agent];
    if (inst->mode != GC_MODE_NONE) return;
    memset(inst->mod_tier, 0, sizeof(inst->mod_tier));
    inst->mode = GC_MODE_COLO;
    inst->wave = 0;
    inst->wave_pending = 0;
    inst->chest_n = 0;
    inst->mod_mask = 0;
    inst->doom_stacks = 0;
    inst->pool_n = 0;
    inst->sol.active = 0;
    inst->sol.boss_slot = GC_NO_SLOT;
    gc->active_n++;
    world_death_clear_combat(w, agent);
    world_agent_place(w, agent, GC_COLO_START_X, GC_COLO_START_Y, 0);
    gc_colo_open_draft(w, agent, inst, 0);
}

/* ---- Sol Heredit mechanics (delegated to colosseum_core.h) ---- */

static inline int gc_sol_aoe_hazard(const WorldGcSol* sol, int x, int y) {
    return colo_core_sol_aoe_tile_is_hazard(sol->aoe_kind, sol->aoe_x, sol->aoe_y, sol->aoe_dx, sol->aoe_dy, x, y);
}

static inline uint8_t gc_sol_grapple_wearpos(uint8_t slot) {
    static const uint8_t MAP[COLO_CORE_NUM_GRAPPLE_SLOTS] = {
        OSRS_WEARPOS_TORSO, OSRS_WEARPOS_BACK, OSRS_WEARPOS_HANDS, OSRS_WEARPOS_LEGS, OSRS_WEARPOS_FEET,
    };
    return MAP[slot < COLO_CORE_NUM_GRAPPLE_SLOTS ? slot : 0];
}

static inline void gc_sol_drop_beam(WorldGcInst* inst, int x, int y) {
    for (int i = 0; i < GC_MAX_BEAMS; i++) {
        if (inst->beams[i].active) continue;
        inst->beams[i] = (WorldGcDelayedAoe){(int16_t)x, (int16_t)y, 1, COLO_CORE_SOL_BEAM_TO_POOL_TICKS, 0, 0, 1, 0, 0};
        return;
    }
}

static inline void gc_sol_enter_phase(World* w, uint32_t agent, WorldGcInst* inst, uint8_t new_phase) {
    WorldGcSol* sol = &inst->sol;
    const WorldAgent* a = &w->agents[agent];
    sol->phase = new_phase;
    /* Drop 6 molten beams around player */
    gc_sol_drop_beam(inst, a->p.x, a->p.y);
    for (int k = 1; k < COLO_CORE_SOL_BEAM_COUNT; k++) {
        int bx = a->p.x + (int)gc_rand(w, agent, inst, 2 * COLO_CORE_SOL_BEAM_SPREAD + 1) - COLO_CORE_SOL_BEAM_SPREAD;
        int by = a->p.y + (int)gc_rand(w, agent, inst, 2 * COLO_CORE_SOL_BEAM_SPREAD + 1) - COLO_CORE_SOL_BEAM_SPREAD;
        if (bx > GC_COLO_BOSS_MIN_X && bx < GC_COLO_BOSS_MAX_X && by > GC_COLO_BOSS_MIN_Y && by < GC_COLO_BOSS_MAX_Y)
            gc_sol_drop_beam(inst, bx, by);
    }
    /* Phases 1..4 each spawn 1 Golden Beam Crystal patrolling a boss arena edge */
    if (new_phase >= 1 && new_phase <= 4 && sol->crystal_count < COLO_CORE_SOL_MAX_CRYSTALS) {
        uint8_t edge = sol->crystal_count++;
        WorldGcSolCrystal* c = &sol->crystals[edge];
        c->active = 1;
        c->edge = edge;
        int lo = (edge == 0 || edge == 2) ? GC_COLO_BOSS_MIN_X + 2 : GC_COLO_BOSS_MIN_Y + 2;
        int hi = (edge == 0 || edge == 2) ? GC_COLO_BOSS_MAX_X - 2 : GC_COLO_BOSS_MAX_Y - 2;
        int along = lo + (int)gc_rand(w, agent, inst, (uint32_t)(hi - lo + 1));
        if (edge == 0) { c->x = (int16_t)along; c->y = GC_COLO_BOSS_MAX_Y - 1; }
        else if (edge == 1) { c->x = GC_COLO_BOSS_MAX_X - 1; c->y = (int16_t)along; }
        else if (edge == 2) { c->x = (int16_t)along; c->y = GC_COLO_BOSS_MIN_Y + 1; }
        else { c->x = GC_COLO_BOSS_MIN_X + 1; c->y = (int16_t)along; }
        c->dir = gc_rand(w, agent, inst, 2) ? 1 : -1;
        c->move_timer = COLO_CORE_SOL_CRYSTAL_MOVE_TICKS_SPAWN;
        c->firing_freeze = 0;
    }
    if (new_phase >= 5) {
        sol->laser_cd = COLO_CORE_SOL_CRYSTAL_COOLDOWN_ENRAGE;
        sol->enrage_pool_timer = COLO_CORE_SOL_MOLTEN_INTERVAL;
        /* P5 Enrage opening burst: spawn 5 open molten pools around player */
        for (int k = 0; k < COLO_CORE_SOL_ENRAGE_OPEN_POOLS; k++) {
            int bx = a->p.x + (int)gc_rand(w, agent, inst, 2 * COLO_CORE_SOL_ENRAGE_POOL_SPREAD + 1) - COLO_CORE_SOL_ENRAGE_POOL_SPREAD;
            int by = a->p.y + (int)gc_rand(w, agent, inst, 2 * COLO_CORE_SOL_ENRAGE_POOL_SPREAD + 1) - COLO_CORE_SOL_ENRAGE_POOL_SPREAD;
            if (bx > GC_COLO_BOSS_MIN_X && bx < GC_COLO_BOSS_MAX_X && by > GC_COLO_BOSS_MIN_Y && by < GC_COLO_BOSS_MAX_Y)
                gc_sol_drop_beam(inst, bx, by);
        }
    }
}

static inline void gc_sol_tick(World* w, uint32_t agent, WorldGcInst* inst) {
    WorldGcSol* sol = &inst->sol;
    if (!sol->active || sol->boss_slot == GC_NO_SLOT || !inst->npcs[sol->boss_slot].active) return;
    WorldAgent* a = &w->agents[agent];
    WorldGcNpc* bn = &inst->npcs[sol->boss_slot];
    WorldNpc* boss = &w->npcs[bn->world_idx];
    uint16_t hp = w->combat.npc[bn->world_idx].hp;

    OverheadPrayer ov = osrs_prayer_overhead(a->c.prayers_on);
    sol->overhead_hist[w->tick & (COLO_CORE_SOL_PRAYER_HISTORY - 1u)] =
        (uint8_t)(ov == PRAYER_PROTECT_MELEE || ov == PRAYER_PROTECT_RANGED || ov == PRAYER_PROTECT_MAGIC);

    uint8_t target_phase = (uint8_t)colo_core_sol_phase_for_hp((int)hp);
    if (target_phase > sol->phase) {
        while (sol->phase < target_phase) gc_sol_enter_phase(w, agent, inst, (uint8_t)(sol->phase + 1));
        sol->immobile_ticks = COLO_CORE_SOL_TRANSITION_FREEZE;
        sol->force_spear = 1;
    }

    if (sol->next_max_ticks > 0 && --sol->next_max_ticks == 0) sol->next_max_hit = 0;
    sol->laser_cd--;

    /* Tick Spear/Shield AOE */
    if (sol->aoe_kind != GC_SOL_AOE_NONE) {
        sol->aoe_age++;
        if (sol->aoe_age == COLO_CORE_SOL_AOE_DAMAGE_AGE &&
            (sol->aoe_kind == GC_SOL_AOE_SPEAR1 || sol->aoe_kind == GC_SOL_AOE_SPEAR2)) {
            int dx, dy;
            colo_core_sol_aoe_direction(a->p.x, a->p.y, sol->aoe_x, sol->aoe_y, &dx, &dy);
            sol->aoe_dx = (int8_t)dx;
            sol->aoe_dy = (int8_t)dy;
        }
        if (sol->aoe_age == COLO_CORE_SOL_AOE_DAMAGE_AGE && gc_sol_aoe_hazard(sol, a->p.x, a->p.y))
            gc_colo_deal_typeless(w, agent, inst,
                COLO_CORE_SOL_SLAM_MIN_HIT + (int)gc_rand(w, agent, inst, COLO_CORE_SOL_SLAM_RAND));
        if (sol->aoe_age >= COLO_CORE_SOL_AOE_LIFETIME) sol->aoe_kind = GC_SOL_AOE_NONE;
    }

    /* Tick Golden Beam Crystals & Lasers */
    for (uint8_t c = 0; c < sol->crystal_count; c++) {
        WorldGcSolCrystal* cr = &sol->crystals[c];
        if (!cr->active) continue;
        if (cr->firing_freeze == 0 && cr->move_timer == 0) {
            int lo = (cr->edge == 0 || cr->edge == 2) ? GC_COLO_BOSS_MIN_X + 2 : GC_COLO_BOSS_MIN_Y + 2;
            int hi = (cr->edge == 0 || cr->edge == 2) ? GC_COLO_BOSS_MAX_X - 2 : GC_COLO_BOSS_MAX_Y - 2;
            int16_t* along = (cr->edge == 0 || cr->edge == 2) ? &cr->x : &cr->y;
            *along = (int16_t)(*along + cr->dir);
            if (*along <= lo || *along >= hi) cr->dir = (int8_t)-cr->dir;
            cr->move_timer = COLO_CORE_SOL_CRYSTAL_MOVE_TICKS;
        }
        if (cr->firing_freeze == COLO_CORE_SOL_LASER_DAMAGE_FREEZE) {
            int hit = (cr->edge == 0 || cr->edge == 2) ? (a->p.x == cr->x) : (a->p.y == cr->y);
            if (hit) gc_colo_deal_typeless(w, agent, inst,
                COLO_CORE_SOL_LASER_MIN_HIT + (int)gc_rand(w, agent, inst, COLO_CORE_SOL_LASER_RAND));
        }
        if (cr->move_timer > 0) cr->move_timer--;
        if (cr->firing_freeze > 0) cr->firing_freeze--;
    }

    /* Enrage molten beams */
    if (sol->phase >= 5) {
        if (sol->enrage_pool_timer > 0) sol->enrage_pool_timer--;
        if (sol->enrage_pool_timer == 0) {
            int bx = a->p.x + (int)gc_rand(w, agent, inst, 2 * COLO_CORE_SOL_BEAM_SPREAD + 1) - COLO_CORE_SOL_BEAM_SPREAD;
            int by = a->p.y + (int)gc_rand(w, agent, inst, 2 * COLO_CORE_SOL_BEAM_SPREAD + 1) - COLO_CORE_SOL_BEAM_SPREAD;
            if (bx > GC_COLO_BOSS_MIN_X && bx < GC_COLO_BOSS_MAX_X && by > GC_COLO_BOSS_MIN_Y && by < GC_COLO_BOSS_MAX_Y)
                gc_sol_drop_beam(inst, bx, by);
            sol->enrage_pool_timer = COLO_CORE_SOL_MOLTEN_INTERVAL;
        }
    }

    /* Tick Triple Parry hits */
    if (sol->parry_left > 0) {
        for (int h = 0; h < COLO_CORE_SOL_PARRY_HITS; h++) {
            if (sol->parry_land[h] == 0) continue;
            if (--sol->parry_land[h] > 0) continue;
            sol->parry_left--;
            int early = 0;
            for (int k = 1; k <= COLO_CORE_SOL_PARRY_LOOKBACK[h]; k++)
                if (sol->overhead_hist[(w->tick - (uint32_t)k) & (COLO_CORE_SOL_PRAYER_HISTORY - 1u)]) early = 1;
            int blocked = !early && ov == PRAYER_PROTECT_MELEE;
            if (!blocked) gc_colo_deal_typeless(w, agent, inst, sol->parry_dmg[h]);
            uint32_t ov_mask = (1u << OSRS_PRAYER_PROTECT_FROM_MELEE) |
                               (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES) |
                               (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
            world_prayers_set(a, a->c.prayers & ~ov_mask);
            a->c.prayers_on &= ~ov_mask;
        }
    }

    /* Tick Grapple parry check via canonical colo_core_sol_grapple_parry_triggered (NO empty-slot free parry!) */
    if (sol->grapple_active) {
        uint8_t wp = gc_sol_grapple_wearpos(sol->grapple_slot);
        int has_now = a->worn.obj[wp] != OSRS_OBJ_NONE;
        if (colo_core_sol_grapple_parry_triggered(sol->grapple_had_item, has_now, 0)) {
            int outcome = colo_core_sol_grapple_parry_outcome(sol->grapple_timer);
            sol->grapple_active = 0;
            sol->grapple_outcome = (uint8_t)outcome;
            if (outcome == COLO_CORE_GRAPPLE_OUTCOME_PERFECT) {
                sol->next_max_hit = 1;
                sol->next_max_ticks = COLO_CORE_SOL_PERFECT_MAX_TICKS;
            }
        } else if (sol->grapple_timer > 0) {
            sol->grapple_timer--;
            if (sol->grapple_timer == 0) {
                gc_colo_deal_typeless(w, agent, inst,
                    COLO_CORE_SOL_SLAM_MIN_HIT + (int)gc_rand(w, agent, inst, COLO_CORE_SOL_SLAM_RAND));
                sol->grapple_active = 0;
                sol->grapple_outcome = COLO_CORE_GRAPPLE_OUTCOME_FAILED;
            }
        }
    }

    /* Attack selection & execution */
    if (sol->immobile_ticks > 0) sol->immobile_ticks--;
    if (sol->attack_delay > 0) sol->attack_delay--;
    if (sol->immobile_ticks == 0 && sol->attack_delay == 0 &&
        encounter_rect_distance(a->p.x, a->p.y, 1, boss->x, boss->y, 5) == 1) {
        uint8_t kind = COLO_CORE_SOL_ATTACK_SPEAR;
        if (sol->force_spear) {
            sol->force_spear = 0;
            if (sol->special_cd > 0) sol->special_cd--;
            kind = COLO_CORE_SOL_ATTACK_SPEAR;
        } else {
            uint8_t pool[6] = {COLO_CORE_SOL_ATTACK_SPEAR, COLO_CORE_SOL_ATTACK_SPEAR,
                               COLO_CORE_SOL_ATTACK_SHIELD, COLO_CORE_SOL_ATTACK_SHIELD, 0, 0};
            uint8_t pn = 4;
            if (sol->special_cd == 0) {
                if (sol->phase >= 1) pool[pn++] = COLO_CORE_SOL_ATTACK_TRIPLE;
                if (sol->phase >= 2) pool[pn++] = COLO_CORE_SOL_ATTACK_GRAPPLE;
            }
            kind = pool[gc_rand(w, agent, inst, pn)];
            if (kind == COLO_CORE_SOL_ATTACK_TRIPLE || kind == COLO_CORE_SOL_ATTACK_GRAPPLE)
                sol->special_cd = COLO_CORE_SOL_SPECIAL_COOLDOWN;
            else if (sol->special_cd > 0)
                sol->special_cd--;
        }
        uint8_t variant = (sol->last_kind == kind && sol->last_variant == 1) ? 2 : 1;
        sol->last_kind = kind;
        sol->last_variant = variant;
        if (kind == COLO_CORE_SOL_ATTACK_SPEAR || kind == COLO_CORE_SOL_ATTACK_SHIELD) {
            sol->aoe_kind = kind == COLO_CORE_SOL_ATTACK_SPEAR
                                ? (variant == 1 ? GC_SOL_AOE_SPEAR1 : GC_SOL_AOE_SPEAR2)
                                : (variant == 1 ? GC_SOL_AOE_SHIELD1 : GC_SOL_AOE_SHIELD2);
            sol->aoe_age = 0;
            sol->aoe_x = (int16_t)boss->x;
            sol->aoe_y = (int16_t)boss->y;
            sol->aoe_dx = 0;
            sol->aoe_dy = 0;
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bn->world_idx, agent, WORLD_SWING_NPC, 0, 0,
                                           w->tick + COLO_CORE_SOL_AOE_DAMAGE_AGE, WORLD_CUE_SPECIAL);
        } else if (kind == COLO_CORE_SOL_ATTACK_TRIPLE) {
            int low = sol->phase >= 3;
            uint8_t gap3 = low ? COLO_CORE_SOL_TP_HIT3_GAP_LOW : COLO_CORE_SOL_TP_HIT_GAP;
            const int* dmgs = low ? COLO_CORE_SOL_PARRY_DMG_LONG : COLO_CORE_SOL_PARRY_DMG_SHORT;
            sol->parry_land[0] = COLO_CORE_SOL_TP_HIT_GAP;
            sol->parry_land[1] = 2 * COLO_CORE_SOL_TP_HIT_GAP;
            sol->parry_land[2] = (uint8_t)(2 * COLO_CORE_SOL_TP_HIT_GAP + gap3);
            for (int h = 0; h < COLO_CORE_SOL_PARRY_HITS; h++) sol->parry_dmg[h] = (uint8_t)dmgs[h];
            sol->parry_left = COLO_CORE_SOL_PARRY_HITS;
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bn->world_idx, agent, WORLD_SWING_NPC, 0, 0,
                                           w->tick + COLO_CORE_SOL_TP_HIT_GAP, WORLD_CUE_MELEE);
        } else {
            sol->grapple_active = 1;
            sol->grapple_slot = (uint8_t)gc_rand(w, agent, inst, COLO_CORE_NUM_GRAPPLE_SLOTS);
            sol->grapple_timer = COLO_CORE_SOL_GRAPPLE_WINDOW;
            sol->grapple_outcome = COLO_CORE_GRAPPLE_OUTCOME_NONE;
            sol->grapple_had_item = a->worn.obj[gc_sol_grapple_wearpos(sol->grapple_slot)] != OSRS_OBJ_NONE;
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bn->world_idx, agent, WORLD_SWING_NPC, 0, 0,
                                           w->tick + COLO_CORE_SOL_GRAPPLE_WINDOW, WORLD_CUE_SPECIAL);
        }
        sol->immobile_ticks = (uint8_t)colo_core_sol_attack_freeze(kind, sol->phase);
        sol->attack_delay = (uint8_t)colo_core_sol_attack_delay(kind, sol->phase);
        if (sol->crystal_count > 0 && sol->laser_cd < 0) {
            for (uint8_t c = 0; c < sol->crystal_count; c++)
                if (sol->crystals[c].active) sol->crystals[c].firing_freeze = COLO_CORE_SOL_LASER_FREEZE;
            sol->laser_cd = sol->phase >= 5
                ? COLO_CORE_SOL_CRYSTAL_COOLDOWN_ENRAGE
                : (int16_t)(COLO_CORE_SOL_CRYSTAL_COOLDOWN_MIN + gc_rand(w, agent, inst, COLO_CORE_SOL_CRYSTAL_COOLDOWN_RAND));
        }
    }

    if (sol->immobile_ticks == 0 && encounter_rect_distance(a->p.x, a->p.y, 1, boss->x, boss->y, 5) > 1)
        gc_step_toward(w, inst, sol->boss_slot, a->p.x, a->p.y, 1, 0);
}

/* ---- Colosseum per-tick wave simulation ---- */

static inline int gc_colo_roll_npc_hit(const World* w, uint32_t agent, const WorldGcNpc* gn,
                                       AttackStyle style, int max_hit, int rel_tier, uint32_t* st) {
    int att_lvl = style == ATTACK_STYLE_MELEE ? gn->combat.att_level
                : style == ATTACK_STYLE_MAGIC ? gn->combat.magic_level : gn->combat.ranged_level;
    int att_bon = style == ATTACK_STYLE_MELEE ? gn->combat.att_bonus_melee
                : style == ATTACK_STYLE_MAGIC ? gn->combat.att_bonus_magic : gn->combat.att_bonus_ranged;
    if (rel_tier == 0)
        return world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bon, style, MELEE_STYLE_CRUSH, max_hit, 0, st);
    const WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE || max_hit <= 0) return 0;
    if (encounter_prayer_correct_for_style(osrs_prayer_overhead(a->c.prayers_on), style)) return 0;
    if (colo_core_relentless_forces_hit(rel_tier))
        return 1 + (int)encounter_rand_int(st, (uint32_t)max_hit);
    int att = osrs_npc_attack_roll(att_lvl, att_bon);
    WorldWorn worn = world_worn(a);
    int def = world_player_def_roll(a, &worn, (int)style, MELEE_STYLE_CRUSH);
    def = (def * (100 - COLO_CORE_RELENTLESS_DEF_BYPASS_PCT[rel_tier])) / 100;
    return encounter_npc_roll_attack(att, def, max_hit, st);
}

static inline void gc_colo_tick(World* w, uint32_t agent, WorldGcInst* inst) {
    WorldAgent* a = &w->agents[agent];
    gc_colo_apply_frailty_clamp(a, inst);

    if (inst->modal_kind != GC_MODAL_NONE) return;
    if (inst->wave_pending) {
        if (w->tick >= inst->wave_spawn_tick)
            gc_colo_spawn_wave(w, agent, inst, (uint8_t)(inst->wave + 1));
        return;
    }

    inst->wave_ticks++;

    /* Reinforcements at tick 66 (doubled under Dynamic Duo) */
    if (inst->wave >= 1 && inst->wave < GC_COLO_WAVES && !inst->reinf_spawned && inst->wave_ticks >= GC_COLO_REINF_TICKS) {
        inst->reinf_spawned = 1;
        const ColoCoreWaveDef* wd = &COLO_CORE_WAVES[inst->wave - 1];
        int copies = gc_mod_tier(inst, GC_MOD_DYNAMIC_DUO) ? 2 : 1;
        for (int c = 0; c < copies; c++) {
            for (int r = 0; r < wd->reinforce_count; r++) {
                int sx, sy;
                gc_colo_pick_spawn(w, agent, inst, wd->reinforce[r], &sx, &sy);
                gc_spawn_npc(w, agent, wd->reinforce[r], sx, sy, 0);
            }
        }
    }

    /* Molten sand pools damage */
    if (gc_colo_pool_at(inst, a->p.x, a->p.y))
        gc_colo_deal_typeless(w, agent, inst,
            COLO_CORE_MOLTEN_SAND_MIN_HIT + (int)gc_rand(w, agent, inst, COLO_CORE_MOLTEN_SAND_RAND));

    /* Pending beams -> molten pools */
    for (int i = 0; i < GC_MAX_BEAMS; i++) {
        if (!inst->beams[i].active) continue;
        if (--inst->beams[i].ticks_left == 0) {
            gc_colo_add_pool(inst, inst->beams[i].x, inst->beams[i].y, 0);
            inst->beams[i].active = 0;
        }
    }

    /* Volatility explosions: flat 25 dmg, footprint reach 1/2/2, T3 pool ONLY */
    for (int i = 0; i < GC_MAX_VOL_BLASTS; i++) {
        WorldGcDelayedAoe* vb = &inst->vol_blasts[i];
        if (!vb->active) continue;
        if (--vb->ticks_left == 0) {
            if (colo_core_volatility_tile_in_blast(vb->x, vb->y, vb->size, vb->tier, a->p.x, a->p.y))
                gc_colo_deal_typeless(w, agent, inst, COLO_CORE_VOLATILITY_DMG);
            if (vb->leaves_pool)
                gc_colo_add_pool(inst, vb->x + vb->size / 2, vb->y + vb->size / 2, vb->permanent_pool);
            vb->active = 0;
        }
    }

    /* Javelin Skyfalls + Reentry (1/2/3 pools; T2/T3 permanent across waves) */
    for (int i = 0; i < GC_MAX_SKYFALLS; i++) {
        WorldGcDelayedAoe* sf = &inst->skyfalls[i];
        if (!sf->active) continue;
        if (--sf->ticks_left == 0) {
            if (a->p.x == sf->x && a->p.y == sf->y)
                gc_colo_deal_typeless(w, agent, inst, 1 + (int)gc_rand(w, agent, inst, sf->max_hit));
            int reentry = gc_mod_tier(inst, GC_MOD_REENTRY);
            int pools = colo_core_reentry_pool_count(reentry);
            if (pools > 0) {
                uint8_t perm = (uint8_t)colo_core_reentry_pools_permanent(reentry);
                gc_colo_add_pool(inst, sf->x, sf->y, perm);
                for (int p = 1; p < pools; p++) {
                    int ex = sf->x + COLO_CORE_REENTRY_EXTRA_OFFSETS[p - 1][0];
                    int ey = sf->y + COLO_CORE_REENTRY_EXTRA_OFFSETS[p - 1][1];
                    if (gc_tile_walkable(w, inst, ex, ey, 1, 0))
                        gc_colo_add_pool(inst, ex, ey, perm);
                }
            }
            sf->active = 0;
        }
    }

    /* Manticore queued orbs (accuracy + prayer already resolved on throw tick!) */
    for (int i = 0; i < GC_MAX_MANTI_ORBS; i++) {
        WorldGcMantiOrb* o = &inst->manti_orbs[i];
        if (!o->active || w->tick < o->land_tick) continue;
        o->active = 0;
        if (o->dmg > 0) {
            int applied = world_boss_damage_agent(w, agent, o->dmg, o->src_world_idx, 1);
            gc_colo_on_player_damaged(w, agent, inst, applied);
            if (o->apply_venom) world_toxin_venom_agent(w, agent);
        }
    }

    /* Solarflare orbs: active on ALL waves including Wave 12; T3 disables overhead prayers on contact */
    int sf_tier = gc_mod_tier(inst, GC_MOD_SOLARFLARE);
    if (sf_tier > 0) {
        int is_boss = inst->wave == GC_COLO_WAVES;
        for (int p = 0; p < COLO_CORE_NUM_PILLARS; p++) {
            if (inst->solar_pause[p] > 0) {
                inst->solar_pause[p]--;
            } else if (--inst->solar_timer[p] == 0) {
                inst->solar_step[p] = (uint8_t)((inst->solar_step[p] + 1) & (COLO_CORE_SOLARFLARE_RING_STEPS - 1));
                inst->solar_timer[p] = (uint8_t)colo_core_solarflare_move_interval(sf_tier);
                if (colo_core_solarflare_step_is_corner(inst->solar_step[p]))
                    inst->solar_pause[p] = (uint8_t)colo_core_solarflare_corner_pause(sf_tier);
            }
            int lx, ly;
            colo_core_solarflare_tile(is_boss,
                                      COLO_CORE_BOSS_ARENA_MIN_X, COLO_CORE_BOSS_ARENA_MIN_Y,
                                      COLO_CORE_BOSS_ARENA_MAX_X, COLO_CORE_BOSS_ARENA_MAX_Y,
                                      p, inst->solar_step[p], &lx, &ly);
            if (a->p.x == GC_COLO_OX + lx && a->p.y == GC_COLO_OY + ly) {
                gc_colo_deal_typeless(w, agent, inst, 1 + (int)gc_rand(w, agent, inst, (uint32_t)colo_core_solarflare_max_hit(sf_tier)));
                if (colo_core_solarflare_disables_prayer(sf_tier)) {
                    uint32_t ov_mask = (1u << OSRS_PRAYER_PROTECT_FROM_MELEE) |
                                       (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES) |
                                       (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
                    world_prayers_set(a, a->c.prayers & ~ov_mask);
                    a->c.prayers_on &= ~ov_mask;
                }
            }
        }
    }

    /* Bee swarm respawns */
    int bees_tier = gc_mod_tier(inst, GC_MOD_BEES);
    for (int b = 0; b < bees_tier; b++) {
        if (inst->bee_respawn[b] > 0 && --inst->bee_respawn[b] == 0) {
            int bx = GC_COLO_OX + 16, by = GC_COLO_OY + 16;
            uint8_t bs = gc_spawn_npc(w, agent, GC_MOB_BEES, bx, by, 0);
            inst->npcs[bs].aux_timer = COLO_CORE_BEE_MOVE_INTERVAL;
        }
    }

    /* Totemic Sol Heredit 200t extra totem timer */
    if (inst->sol_totem_timer > 0) {
        if (--inst->sol_totem_timer == 0 && inst->sol.boss_slot < GC_MAX_NPCS && inst->npcs[inst->sol.boss_slot].active) {
            gc_colo_spawn_totem_for(w, agent, inst, inst->sol.boss_slot);
            inst->sol_totem_timer = COLO_CORE_TOTEM_SOL_EXTRA_INTERVAL;
        }
    }

    if (inst->wave == GC_COLO_WAVES) {
        gc_sol_tick(w, agent, inst);
    }

    /* Tick wave NPCs (non-Sol) */
    int rel_tier = gc_mod_tier(inst, GC_MOD_RELENTLESS);
    int rel_bonus = colo_core_relentless_max_hit_bonus(rel_tier);
    for (uint8_t s = 0; s < GC_MAX_NPCS; s++) {
        WorldGcNpc* gn = &inst->npcs[s];
        if (!gn->active) continue;

        /* Totemic 200t respawn check on any live mob (including Sol) */
        if (gn->totem_respawn > 0 && --gn->totem_respawn == 0)
            gc_colo_spawn_totem_for(w, agent, inst, s);

        if (gn->kind == GC_MOB_SOL) continue;
        WorldNpc* n = &w->npcs[gn->world_idx];

        /* Healing Totem: heals owner every 7t */
        if (gn->kind == GC_MOB_TOTEM) {
            if (gn->aux_timer > 0) gn->aux_timer--;
            if (gn->aux_timer == 0) {
                gn->aux_timer = COLO_CORE_TOTEM_HEAL_INTERVAL;
                if (gn->owner_slot < GC_MAX_NPCS && inst->npcs[gn->owner_slot].active) {
                    WorldGcNpc* own = &inst->npcs[gn->owner_slot];
                    int heal = colo_core_totem_heal_amount(own->kind == GC_MOB_SOL, own->max_hp);
                    world_boss_heal_npc(w, own->world_idx, heal, own->max_hp);
                }
            }
            continue;
        }

        /* Bee Swarm: moves every 12t, contact damages + poisons */
        if (gn->kind == GC_MOB_BEES) {
            if (los_aabb_overlap(a->p.x, a->p.y, 1, n->x, n->y, 2)) {
                gc_colo_deal_typeless(w, agent, inst,
                    COLO_CORE_BEE_MIN_DAMAGE + (int)gc_rand(w, agent, inst, COLO_CORE_BEE_MAX_DAMAGE - COLO_CORE_BEE_MIN_DAMAGE + 1));
                world_toxin_poison_agent(w, agent, COLO_CORE_POISON_BEE_CONTACT_SEVERITY);
            }
            if (gn->aux_timer > 0) gn->aux_timer--;
            if (gn->aux_timer == 0) {
                gc_step_toward(w, inst, s, a->p.x, a->p.y, 1, 0);
                gn->aux_timer = COLO_CORE_BEE_MOVE_INTERVAL;
            }
            continue;
        }

        if (gn->stun_timer > 0) { gn->stun_timer--; continue; }
        if (gn->attack_timer > 0) gn->attack_timer--;

        int has_los = gc_los_clear(w, 0, n->x, n->y, n->size, a->p.x, a->p.y, 1, gn->range);
        if (!has_los && gn->can_move) {
            int steps = colo_core_type_is_warbander(gn->kind) ? COLO_CORE_WARBAND_SPEED : 1;
            for (int stp = 0; stp < steps && !has_los; stp++) {
                gc_step_toward(w, inst, s, a->p.x, a->p.y, 1, 0);
                has_los = gc_los_clear(w, 0, n->x, n->y, n->size, a->p.x, a->p.y, 1, gn->range);
            }
        }

        /* Minotaur: target lowest-HP non-Minotaur ally < 75% HP within 7 tiles with LoS and heal to full HP */
        if (gn->kind == GC_MOB_MINOTAUR && !has_los && gn->attack_timer == 0) {
            int mcx = (int)n->x + 1, mcy = (int)n->y + 1;
            int best = -1;
            for (uint8_t m = 0; m < GC_MAX_NPCS; m++) {
                if (m == s || !inst->npcs[m].active) continue;
                uint8_t mk = inst->npcs[m].kind;
                if (mk == GC_MOB_MINOTAUR || mk == GC_MOB_TOTEM || mk == GC_MOB_BEES) continue;
                WorldNpcCombat* mc = &w->combat.npc[inst->npcs[m].world_idx];
                if (!colo_core_minotaur_should_heal((int)mc->hp, (int)inst->npcs[m].max_hp)) continue;
                const WorldNpc* mn = &w->npcs[inst->npcs[m].world_idx];
                int ocx = (int)mn->x + mn->size / 2, ocy = (int)mn->y + mn->size / 2;
                if (world_cheb(mcx, mcy, ocx, ocy) > COLO_CORE_MINOTAUR_HEAL_RANGE) continue;
                if (!world_line_of_sight(w, 0, mcx, mcy, ocx, ocy, 1, 1)) continue;
                if (best < 0 || colo_core_minotaur_is_lower_hp_ratio(
                                    (int)mc->hp, (int)inst->npcs[m].max_hp,
                                    (int)w->combat.npc[inst->npcs[best].world_idx].hp,
                                    (int)inst->npcs[best].max_hp))
                    best = m;
            }
            if (best >= 0) {
                world_boss_heal_npc(w, inst->npcs[best].world_idx, inst->npcs[best].max_hp, inst->npcs[best].max_hp);
                gn->attack_timer = gn->speed;
            }
            continue;
        }

        if (!has_los) continue;

        /* Manticore: 3-step volley (2 orbs/tick under Mantimayhem I+), prayer check on THROW tick, accuracy roll, peer stagger */
        if (gn->kind == GC_MOB_MANTICORE) {
            int mm = gc_mod_tier(inst, GC_MOD_MANTIMAYHEM);
            if (gn->manti_phase == 0) {
                AttackStyle pat[3];
                colo_core_manticore_default_pattern(gc_rand(w, agent, inst, 2) == 0, pat);
                for (int k = 0; k < 3; k++) gn->manti_orbs[k] = (uint8_t)pat[k];
                if (mm >= COLO_CORE_MANTICORE_SHUFFLE_TIER) {
                    for (int k = 2; k > 0; k--) {
                        uint32_t j = gc_rand(w, agent, inst, (uint32_t)(k + 1));
                        uint8_t t = gn->manti_orbs[k];
                        gn->manti_orbs[k] = gn->manti_orbs[j];
                        gn->manti_orbs[j] = t;
                    }
                }
                gn->manti_phase = 1;
                gn->manti_step = 0;
                gn->attack_timer = COLO_CORE_MANTICORE_CHARGE_TICKS;
                continue;
            }
            if (gn->manti_step == 0 && gn->attack_timer > 0) continue;

            /* Stagger ready peer Manticores when starting a volley */
            if (gn->manti_step == 0) {
                for (uint8_t p = 0; p < GC_MAX_NPCS; p++) {
                    if (p == s || !inst->npcs[p].active || inst->npcs[p].kind != GC_MOB_MANTICORE) continue;
                    WorldGcNpc* peer = &inst->npcs[p];
                    if (peer->stun_timer > 0) continue;
                    int initial_ready = (peer->manti_phase == 1 && peer->attack_timer == 0);
                    int repeat_ready = (peer->manti_phase == 2 && peer->attack_timer <= 1 && peer->manti_step == 0);
                    if (!initial_ready && !repeat_ready) continue;
                    const WorldNpc* pn = &w->npcs[peer->world_idx];
                    if (!gc_los_clear(w, 0, pn->x, pn->y, pn->size, a->p.x, a->p.y, 1, peer->range)) continue;
                    peer->attack_timer = (uint8_t)colo_core_manticore_stagger_ticks(initial_ready);
                }
                gn->manti_phase = 2;
            }

            AttackStyle ost = (AttackStyle)gn->manti_orbs[gn->manti_step];
            int omh = colo_core_manticore_orb_max_hit(ost) + rel_bonus;
            int shots = colo_core_manticore_orbs_per_tick(mm);
            for (int shot = 0; shot < shots; shot++) {
                uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | gn->world_idx,
                                                GC_RNG_BASE + 0x20u + ((uint32_t)gn->manti_step << 2) + (uint32_t)shot);
                int dmg = gc_colo_roll_npc_hit(w, agent, gn, ost, omh, rel_tier, &st);
                for (int q = 0; q < GC_MAX_MANTI_ORBS; q++) {
                    if (inst->manti_orbs[q].active) continue;
                    inst->manti_orbs[q] = (WorldGcMantiOrb){
                        1, (uint8_t)ost, (uint8_t)(mm >= COLO_CORE_MANTICORE_VENOM_TIER), 0,
                        (uint16_t)dmg, gn->world_idx, w->tick + COLO_CORE_MANTICORE_ORB_HIT_DELAY};
                    break;
                }
            }
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | gn->world_idx, agent, WORLD_SWING_NPC, 0, 0,
                                           w->tick + COLO_CORE_MANTICORE_ORB_HIT_DELAY, world_style_cue((int)ost));
            gn->manti_step++;
            if (gn->manti_step >= COLO_CORE_MANTICORE_ORB_COUNT) {
                gn->manti_step = 0;
                gn->attack_timer = COLO_CORE_MANTICORE_ATTACK_SPEED - 2;
            }
            continue;
        }

        if (gn->attack_timer > 0) continue;

        /* Fremennik Warband: align attacks to canonical staggered 6t offsets (Berserker=+1, Seer=+2, Archer=+3 mod 6) */
        if (colo_core_type_is_warbander(gn->kind)) {
            int wait = colo_core_warband_wait_ticks(gn->kind, (int)inst->wave_ticks);
            if (wait > 0) {
                gn->attack_timer = (uint8_t)wait;
                continue;
            }
        }

        /* Javelin Colossus Skyfall every 5th attack (COLO_CORE_SKYFALL_EVERY) */
        if (gn->kind == GC_MOB_JAVELIN && colo_core_javelin_is_skyfall(++gn->attack_count)) {
            for (int q = 0; q < GC_MAX_SKYFALLS; q++) {
                if (inst->skyfalls[q].active) continue;
                inst->skyfalls[q] = (WorldGcDelayedAoe){
                    (int16_t)a->p.x, (int16_t)a->p.y, 1, COLO_CORE_SKYFALL_DELAY, 1, 0,
                    (uint8_t)(gc_mod_tier(inst, GC_MOD_REENTRY) > 0), 0, COLO_CORE_SKYFALL_MAX_HIT};
                break;
            }
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | gn->world_idx, agent, WORLD_SWING_NPC, 0, 0,
                                           w->tick + COLO_CORE_SKYFALL_DELAY, WORLD_CUE_SPECIAL);
            gn->attack_timer = gn->speed;
            continue;
        }

        /* Standard wave NPC attack (Jaguar Warrior hits 3 times per cycle, NO self-heal) */
        int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
        AttackStyle style = (AttackStyle)gn->style;
        int mh = (int)gn->max_hit + rel_bonus;
        int hits = gn->kind == GC_MOB_JAGUAR ? COLO_CORE_JAGUAR_HITS : 1;
        uint32_t delay = style == ATTACK_STYLE_MELEE ? 1u
                       : (uint32_t)encounter_projectile_base_hit_delay(dist, 0,
                             style == ATTACK_STYLE_MAGIC ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : ENCOUNTER_PROJECTILE_DELAY_RANGED);
        for (int h = 0; h < hits; h++) {
            uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | gn->world_idx, GC_RNG_BASE + 0x40u + s + (uint32_t)(h * 32));
            int dmg = gc_colo_roll_npc_hit(w, agent, gn, style, mh, rel_tier, &st);
            int hp = a->p.current[OSRS_SKILL_HITPOINTS];
            if (dmg > hp) dmg = hp;
            uint32_t land = w->tick + delay;
            uint8_t atk_cue = world_style_cue((int)style);
            world_npc_hit_in_cue(a, gn->world_idx, land, dmg, (uint8_t)style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | gn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
        }
        a->c.pvn_last = w->tick;
        a->c.aggr_npc = gn->world_idx;
        a->c.retal_tick = w->tick + 1;
        a->c.retal_kind = WORLD_HIT_NPC;
        a->c.retal_source = gn->world_idx;
        gn->attack_timer = colo_core_type_is_warbander(gn->kind) ? COLO_CORE_WARBAND_CYCLE_TICKS : gn->speed;
    }
}

/* ---- Gauntlet dungeon discovery, crafting & Hunllef ---- */

static inline int gc_gauntlet_armour_tier(const WorldAgent* a) {
    /* Effective full-set armour tier (0..3); partial pieces take minimum tier across helm/body/legs. */
    uint16_t h = a->worn.obj[OSRS_WEARPOS_HAT];
    uint16_t b = a->worn.obj[OSRS_WEARPOS_TORSO];
    uint16_t l = a->worn.obj[OSRS_WEARPOS_LEGS];
    int th = (h == GC_OBJ_G_HELM_T3 || h == GC_OBJ_CG_HELM_T3) ? 3
           : (h == GC_OBJ_G_HELM_T2 || h == GC_OBJ_CG_HELM_T2) ? 2
           : (h == GC_OBJ_G_HELM_T1 || h == GC_OBJ_CG_HELM_T1) ? 1 : 0;
    int tb = (b == GC_OBJ_G_BODY_T3 || b == GC_OBJ_CG_BODY_T3) ? 3
           : (b == GC_OBJ_G_BODY_T2 || b == GC_OBJ_CG_BODY_T2) ? 2
           : (b == GC_OBJ_G_BODY_T1 || b == GC_OBJ_CG_BODY_T1) ? 1 : 0;
    int tl = (l == GC_OBJ_G_LEGS_T3 || l == GC_OBJ_CG_LEGS_T3) ? 3
           : (l == GC_OBJ_G_LEGS_T2 || l == GC_OBJ_CG_LEGS_T2) ? 2
           : (l == GC_OBJ_G_LEGS_T1 || l == GC_OBJ_CG_LEGS_T1) ? 1 : 0;
    int m = th < tb ? th : tb;
    return m < tl ? m : tl;
}

static inline int gc_gauntlet_room_walkable_tile(const World* w, const WorldGcInst* inst, int rx, int ry, int size, int off_seed, int* ox, int* oy) {
    int bx = gc_gauntlet_ox(inst->mode) + rx * 16;
    int by = GC_G_OY + ry * 16;
    int span = 14 - size;
    if (span < 1) return 0;
    int total = span * span;
    int start = off_seed >= 0 ? (off_seed % total) : 0;
    for (int t = 0; t < total; t++) {
        int idx = (start + t) % total;
        int x = bx + 1 + (idx % span), y = by + 1 + (idx / span);
        if (gc_tile_walkable(w, inst, x, y, size, GC_G_PLANE) && !gc_npc_collides_peer(w, inst, GC_NO_SLOT, x, y, size)) {
            *ox = x;
            *oy = y;
            return 1;
        }
    }
    return 0;
}

static inline void gc_gauntlet_discover_room(World* w, uint32_t agent, WorldGcInst* inst, int rx, int ry) {
    if (rx < 0 || rx >= 4 || ry < 0 || ry >= 4) return;
    if ((rx == GC_G_START_RX && ry == GC_G_START_RY) || (rx == GC_G_BOSS_RX && ry == GC_G_BOSS_RY)) return;
    uint16_t bit = (uint16_t)(1u << (ry * 4 + rx));
    if (inst->gauntlet.room_discovered_mask & bit) return;
    inst->gauntlet.room_discovered_mask |= bit;

    /* Count active NPCs so we never overflow GC_MAX_NPCS when exploring many rooms */
    int used = 0;
    for (uint8_t s = 0; s < GC_MAX_NPCS; s++) used += inst->npcs[s].active;
    if (used > GC_MAX_NPCS - 4) return;

    int is_outer = (rx == 0 || ry == 0 || (rx == 1 && ry == 3));
    if (is_outer) {
        /* Guarantee all 3 Demi-Bosses (Bear, Dragon, Dark Beast) on outer ring rooms */
        uint8_t demi = GC_MOB_G_BEAR;
        if (!(inst->gauntlet.demi_placed_mask & 1u)) { demi = GC_MOB_G_BEAR; inst->gauntlet.demi_placed_mask |= 1u; }
        else if (!(inst->gauntlet.demi_placed_mask & 2u)) { demi = GC_MOB_G_DRAGON; inst->gauntlet.demi_placed_mask |= 2u; }
        else if (!(inst->gauntlet.demi_placed_mask & 4u)) { demi = GC_MOB_G_DARK_BEAST; inst->gauntlet.demi_placed_mask |= 4u; }
        else {
            uint8_t dm[3] = {GC_MOB_G_BEAR, GC_MOB_G_DRAGON, GC_MOB_G_DARK_BEAST};
            demi = dm[gc_rand(w, agent, inst, 3)];
        }
        int sx, sy;
        GcMobSpec sp = gc_mob_spec(demi, inst->mode == GC_MODE_CG);
        if (gc_gauntlet_room_walkable_tile(w, inst, rx, ry, sp.size, rx * 7 + ry * 13, &sx, &sy))
            gc_spawn_npc(w, agent, demi, sx, sy, GC_G_PLANE);
        /* Also 1 fishing spot or grym root */
        uint8_t rk = (rx + ry) & 1 ? GC_MOB_RES_FISH : GC_MOB_RES_GRYM;
        if (gc_gauntlet_room_walkable_tile(w, inst, rx, ry, 1, rx * 11 + ry * 5 + 3, &sx, &sy))
            gc_spawn_npc(w, agent, rk, sx, sy, GC_G_PLANE);
    } else {
        /* Inner room: 1 weak/medium monster + 2-3 resource spots (covering ore, bark, linum, grym, fish cleanly) */
        static const uint8_t MOBS[6] = {GC_MOB_G_RAT, GC_MOB_G_SPIDER, GC_MOB_G_BAT, GC_MOB_G_UNICORN, GC_MOB_G_SCORPION, GC_MOB_G_WOLF};
        uint8_t mk = MOBS[(rx * 3 + ry * 2) % 6];
        int sx, sy;
        GcMobSpec sp = gc_mob_spec(mk, inst->mode == GC_MODE_CG);
        if (gc_gauntlet_room_walkable_tile(w, inst, rx, ry, sp.size, rx * 5 + ry * 11, &sx, &sy))
            gc_spawn_npc(w, agent, mk, sx, sy, GC_G_PLANE);
        /* Deterministic resource distribution across inner rooms so R(2,2) + R(3,1) cover all 5 resource types! */
        uint8_t res[3];
        int rn = 3;
        if (rx == 2 && ry == 2) { res[0] = GC_MOB_RES_ORE; res[1] = GC_MOB_RES_BARK; res[2] = GC_MOB_RES_LINUM; }
        else if (rx == 3 && ry == 1) { res[0] = GC_MOB_RES_GRYM; res[1] = GC_MOB_RES_FISH; res[2] = GC_MOB_RES_ORE; }
        else {
            uint8_t all[5] = {GC_MOB_RES_ORE, GC_MOB_RES_BARK, GC_MOB_RES_LINUM, GC_MOB_RES_GRYM, GC_MOB_RES_FISH};
            res[0] = all[(rx + ry * 2) % 5];
            res[1] = all[(rx + ry * 2 + 1) % 5];
            res[2] = all[(rx + ry * 2 + 2) % 5];
        }
        for (int k = 0; k < rn; k++) {
            if (gc_gauntlet_room_walkable_tile(w, inst, rx, ry, 1, k * 17 + rx * 3 + ry * 7, &sx, &sy))
                gc_spawn_npc(w, agent, res[k], sx, sy, GC_G_PLANE);
        }
    }
}

static inline void gc_hunllef_set_overhead(World* w, WorldGcInst* inst, uint8_t prot_style) {
    inst->gauntlet.prot_style = prot_style;
    if (inst->gauntlet.boss_slot == GC_NO_SLOT || !inst->npcs[inst->gauntlet.boss_slot].active) return;
    uint32_t wi = inst->npcs[inst->gauntlet.boss_slot].world_idx;
    uint16_t base_id = inst->mode == GC_MODE_CG ? 9035u : 9021u;
    uint16_t nid = prot_style == ATTACK_STYLE_MELEE ? base_id : prot_style == ATTACK_STYLE_RANGED ? (uint16_t)(base_id + 1u) : (uint16_t)(base_id + 2u);
    w->npc_type[wi] = nid;
    inst->npcs[inst->gauntlet.boss_slot].npc_id = nid;
}

static inline void gc_hunllef_start_boss(World* w, uint32_t agent, WorldGcInst* inst) {
    if (inst->gauntlet.started) return;
    gc_clear_npcs(w, agent);
    w_close_modal(w, agent);
    inst->modal_kind = GC_MODAL_NONE;
    inst->gauntlet.started = 1;
    inst->gauntlet.phase = 1;
    inst->gauntlet.attack_style = ATTACK_STYLE_RANGED;
    inst->gauntlet.attacks_left = 4;
    inst->gauntlet.player_hits_on_style = 0;
    inst->gauntlet.lava_timer = inst->mode == GC_MODE_CG ? 12 : 16;
    inst->gauntlet.lava_warn_ticks = 0;
    inst->gauntlet.lava_active_ticks = 0;
    memset(inst->gauntlet.lava_warn, 0, sizeof(inst->gauntlet.lava_warn));
    memset(inst->gauntlet.lava_active, 0, sizeof(inst->gauntlet.lava_active));
    memset(inst->gauntlet.tornadoes, 0, sizeof(inst->gauntlet.tornadoes));

    int ox = gc_gauntlet_ox(inst->mode);
    int px = ox + GC_G_BOSS_RX * 16 + 7;
    int py = GC_G_OY + GC_G_BOSS_RY * 16 + 3;
    int hx = ox + GC_G_BOSS_RX * 16 + 5;
    int hy = GC_G_OY + GC_G_BOSS_RY * 16 + 7;
    world_agent_place(w, agent, (uint32_t)px, (uint32_t)py, GC_G_PLANE);
    inst->gauntlet.boss_slot = gc_spawn_npc(w, agent, GC_MOB_G_HUNLLEF, hx, hy, GC_G_PLANE);
    uint8_t styles[3] = {ATTACK_STYLE_MELEE, ATTACK_STYLE_RANGED, ATTACK_STYLE_MAGIC};
    gc_hunllef_set_overhead(w, inst, styles[gc_rand(w, agent, inst, 3)]);
}

static inline void gc_lava_set(uint64_t bits[3], int lx, int ly) {
    if (lx < 0 || lx >= 12 || ly < 0 || ly >= 12) return;
    int idx = ly * 12 + lx;
    bits[idx >> 6] |= 1ull << (idx & 63);
}

static inline int gc_lava_get(const uint64_t bits[3], int lx, int ly) {
    if (lx < 0 || lx >= 12 || ly < 0 || ly >= 12) return 0;
    int idx = ly * 12 + lx;
    return (bits[idx >> 6] >> (idx & 63)) & 1;
}

static inline void gc_hunllef_build_lava(World* w, uint32_t agent, WorldGcInst* inst) {
    WorldGcGauntlet* g = &inst->gauntlet;
    memset(g->lava_warn, 0, sizeof(g->lava_warn));
    uint32_t pat = gc_rand(w, agent, inst, 4);
    g->lava_pattern = (uint8_t)pat;
    if (g->phase == 1) {
        /* 2 opposite 6x6 quadrants */
        int qx = (pat & 1) ? 0 : 6, qy = (pat & 2) ? 0 : 6;
        for (int dx = 0; dx < 6; dx++)
            for (int dy = 0; dy < 6; dy++) {
                gc_lava_set(g->lava_warn, qx + dx, qy + dy);
                gc_lava_set(g->lava_warn, (6 - qx) + dx, (6 - qy) + dy);
            }
    } else if (g->phase == 2) {
        /* Outer border OR inner cross */
        if (pat & 1) {
            for (int x = 0; x < 12; x++)
                for (int y = 0; y < 12; y++)
                    if (x < 2 || x > 9 || y < 2 || y > 9) gc_lava_set(g->lava_warn, x, y);
        } else {
            for (int x = 3; x < 9; x++)
                for (int y = 3; y < 9; y++) gc_lava_set(g->lava_warn, x, y);
        }
    } else {
        /* Phase 3: classic Gauntlet P3 safe-island patterns (3x3 corner safe zones or center diamond safe) */
        if (pat == 0) {
            for (int x = 0; x < 12; x++)
                for (int y = 0; y < 12; y++)
                    if (!((x >= 2 && x <= 4 && y >= 2 && y <= 4) || (x >= 7 && x <= 9 && y >= 7 && y <= 9)))
                        gc_lava_set(g->lava_warn, x, y);
        } else if (pat == 1) {
            for (int x = 0; x < 12; x++)
                for (int y = 0; y < 12; y++)
                    if (!((x >= 2 && x <= 4 && y >= 7 && y <= 9) || (x >= 7 && x <= 9 && y >= 2 && y <= 4)))
                        gc_lava_set(g->lava_warn, x, y);
        } else {
            for (int x = 0; x < 12; x++)
                for (int y = 0; y < 12; y++)
                    if (x < 2 || x > 9 || y < 2 || y > 9 || (x >= 5 && x <= 6 && y >= 5 && y <= 6))
                        gc_lava_set(g->lava_warn, x, y);
        }
    }
    g->lava_warn_ticks = inst->mode == GC_MODE_CG ? 3 : 5;
}

static inline void gc_hunllef_spawn_tornadoes(WorldGcInst* inst) {
    WorldGcGauntlet* g = &inst->gauntlet;
    int ox = gc_gauntlet_ox(inst->mode) + GC_G_BOSS_RX * 16 + 2;
    int oy = GC_G_OY + GC_G_BOSS_RY * 16 + 2;
    int count = g->phase == 1 ? 2 : g->phase == 2 ? 3 : (inst->mode == GC_MODE_CG ? 4 : 3);
    static const int8_t CORNERS[4][2] = {{1, 1}, {10, 1}, {1, 10}, {10, 10}};
    for (int t = 0; t < GC_MAX_TORNADOES; t++) {
        if (t < count) {
            g->tornadoes[t] = (WorldGcTornado){(int16_t)(ox + CORNERS[t][0]), (int16_t)(oy + CORNERS[t][1]), 1, 20};
        } else {
            g->tornadoes[t].active = 0;
        }
    }
}

static inline void gc_gauntlet_finish(World* w, uint32_t agent, int won) {
    WorldGauntletColo* gc = w->gauntlet_colo;
    WorldGcInst* inst = &gc->inst[agent];
    if (inst->mode != GC_MODE_GAUNTLET && inst->mode != GC_MODE_CG) return;

    int was_cg = inst->mode == GC_MODE_CG;
    gc_clear_npcs(w, agent);
    w_close_modal(w, agent);
    inst->modal_kind = GC_MODAL_NONE;
    inst->mode = GC_MODE_NONE;
    memset(&inst->gauntlet, 0, sizeof(inst->gauntlet));
    inst->gauntlet.boss_slot = GC_NO_SLOT;
    if (gc->active_n) gc->active_n--;

    if (won) {
        if (was_cg) inst->cg_clears++;
        else inst->gauntlet_clears++;
        inst->gauntlet_reward_ready = 1;
        inst->gauntlet_reward_cg = (uint8_t)was_cg;
    } else {
        inst->gauntlet_reward_ready = 2; /* consolation chest */
        inst->gauntlet_reward_cg = (uint8_t)was_cg;
    }

    WorldAgent* a = &w->agents[agent];
    gc_strip_gauntlet_items(a);
    world_death_clear_combat(w, agent);
    world_agent_place(w, agent, GC_G_LOBBY_X, GC_G_LOBBY_Y, GC_G_PLANE);
    w_anim(w, agent, WORLD_ANIM_RESET);
}

static inline void gc_gauntlet_open_chest(World* w, uint32_t agent, WorldGcInst* inst) {
    if (!inst->gauntlet_reward_ready) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    uint8_t kind = inst->gauntlet_reward_ready;
    int cg = inst->gauntlet_reward_cg;
    inst->gauntlet_reward_ready = 0;
    uint32_t tile = osrs_world_pack_tile(GC_G_LOBBY_X, GC_G_LOBBY_Y, GC_G_PLANE);

    if (kind == 2) {
        /* Consolation loot */
        world_boss_loot_drop_at(w, agent, GC_OBJ_CRYSTAL_SHARD, 1u + gc_rand(w, agent, inst, 3), tile, 1);
        world_boss_loot_drop_at(w, agent, GC_OBJ_COINS, 5000u + gc_rand(w, agent, inst, 10000), tile, 1);
        return;
    }

    /* Full Gauntlet / Corrupted Gauntlet reward chest */
    uint32_t shards = (cg ? 5u : 3u) + gc_rand(w, agent, inst, 5);
    world_boss_loot_drop_at(w, agent, GC_OBJ_CRYSTAL_SHARD, shards, tile, 1);

    int rolls = cg ? 3 : 2;
    for (int r = 0; r < rolls; r++) {
        uint32_t pick = gc_rand(w, agent, inst, 5);
        if (pick == 0) world_boss_loot_drop_at(w, agent, GC_OBJ_COINS, (cg ? 40000u : 20000u) + gc_rand(w, agent, inst, 30000), tile, 1);
        else if (pick == 1) world_boss_loot_drop_at(w, agent, GC_OBJ_DEATH_RUNE, cg ? 200u : 120u, tile, 1);
        else if (pick == 2) world_boss_loot_drop_at(w, agent, GC_OBJ_BLOOD_RUNE, cg ? 180u : 100u, tile, 1);
        else if (pick == 3) world_boss_loot_drop_at(w, agent, GC_OBJ_RUNE_PLATELEGS, cg ? 3u : 2u, tile, 1);
        else world_boss_loot_drop_at(w, agent, GC_OBJ_UNCUT_DIAMOND, cg ? 12u : 6u, tile, 1);
    }

    /* Unique table rolls: Enhanced crystal weapon seed, Crystal armour seed, Crystal weapon seed, Youngllef */
    if (gc_rand(w, agent, inst, cg ? 400u : 2000u) == 0)
        world_boss_loot_drop_at(w, agent, GC_OBJ_ENH_WEAPON_SEED, 1, tile, 1);
    if (gc_rand(w, agent, inst, cg ? 50u : 120u) == 0)
        world_boss_loot_drop_at(w, agent, GC_OBJ_ARMOUR_SEED, 1, tile, 1);
    if (gc_rand(w, agent, inst, cg ? 50u : 120u) == 0)
        world_boss_loot_drop_at(w, agent, GC_OBJ_WEAPON_SEED, 1, tile, 1);
    if (gc_rand(w, agent, inst, cg ? 800u : 2000u) == 0)
        world_boss_loot_drop_at(w, agent, GC_OBJ_YOUNGLLEF, 1, tile, 1);
}

static inline void world_gc_enter_gauntlet(World* w, uint32_t agent, int corrupted) {
    WorldAgent* a = &w->agents[agent];
    if (osrs_quest_status(a->quest, OSRS_QUEST_SONGOFTHEELVES) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return;
    }
    WorldGauntletColo* gc = gc_ensure(w);
    WorldGcInst* inst = &gc->inst[agent];
    if (inst->mode != GC_MODE_NONE) return;
    if (corrupted && inst->gauntlet_clears == 0) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    /* Must enter with completely empty inventory and equipment */
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (a->inv.obj[s] != OSRS_OBJ_NONE) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (a->worn.obj[s] != OSRS_OBJ_NONE) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }

    inst->mode = corrupted ? GC_MODE_CG : GC_MODE_GAUNTLET;
    inst->modal_kind = GC_MODAL_NONE;
    memset(&inst->gauntlet, 0, sizeof(inst->gauntlet));
    inst->gauntlet.boss_slot = GC_NO_SLOT;
    inst->gauntlet.prep_ticks_left = corrupted ? GC_G_PREP_TICKS_CG : GC_G_PREP_TICKS_NORM;
    gc->active_n++;

    /* Restore stats & give starter tools */
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) a->p.current[s] = a->p.base[s];
    a->p.run_energy = OSRS_RUN_ENERGY_FULL;
    world_prayers_set(a, 0);
    world_death_clear_combat(w, agent);

    osrs_obj_inv_add(&a->inv, corrupted ? GC_OBJ_CG_SCEPTRE : GC_OBJ_G_SCEPTRE, 1);
    osrs_obj_inv_add(&a->inv, corrupted ? GC_OBJ_CG_AXE : GC_OBJ_G_AXE, 1);
    osrs_obj_inv_add(&a->inv, corrupted ? GC_OBJ_CG_PICKAXE : GC_OBJ_G_PICKAXE, 1);
    osrs_obj_inv_add(&a->inv, corrupted ? GC_OBJ_CG_HARPOON : GC_OBJ_G_HARPOON, 1);
    osrs_obj_inv_add(&a->inv, GC_OBJ_G_PESTLE, 1);
    osrs_obj_inv_add(&a->inv, corrupted ? GC_OBJ_CG_TELE : GC_OBJ_G_TELE, 1);

    int ox = gc_gauntlet_ox(inst->mode);
    world_agent_place(w, agent, (uint32_t)(ox + GC_G_START_RX * 16 + 7), (uint32_t)(GC_G_OY + GC_G_START_RY * 16 + 8), GC_G_PLANE);
}

static inline void gc_gauntlet_tick(World* w, uint32_t agent, WorldGcInst* inst) {
    WorldAgent* a = &w->agents[agent];
    WorldGcGauntlet* g = &inst->gauntlet;
    int cg = inst->mode == GC_MODE_CG;
    int ox = gc_gauntlet_ox(inst->mode);

    if (!g->started) {
        /* Auto-discover whichever room the player walks into */
        int rx = (a->p.x - ox) / 16;
        int ry = (a->p.y - GC_G_OY) / 16;
        gc_gauntlet_discover_room(w, agent, inst, rx, ry);

        /* Prep countdown timer: auto-teleports to Hunllef at 0 */
        if (g->prep_ticks_left > 0 && --g->prep_ticks_left == 0) {
            gc_hunllef_start_boss(w, agent, inst);
            return;
        }

        /* Tick prep monsters in player's current room */
        for (uint8_t s = 0; s < GC_MAX_NPCS; s++) {
            WorldGcNpc* gn = &inst->npcs[s];
            if (!gn->active || gc_is_resource_kind(gn->kind)) continue;
            WorldNpc* n = &w->npcs[gn->world_idx];
            int nrx = ((int)n->x - ox) / 16, nry = ((int)n->y - GC_G_OY) / 16;
            if (nrx != rx || nry != ry) continue; /* only aggro/fight in same room */
            if (gn->attack_timer > 0) gn->attack_timer--;
            int has_los = gc_los_clear(w, GC_G_PLANE, n->x, n->y, n->size, a->p.x, a->p.y, 1, gn->range);
            if (!has_los && gn->can_move) {
                gc_step_toward(w, inst, s, a->p.x, a->p.y, 1, GC_G_PLANE);
                has_los = gc_los_clear(w, GC_G_PLANE, n->x, n->y, n->size, a->p.x, a->p.y, 1, gn->range);
            }
            if (!has_los || gn->attack_timer > 0) continue;
            int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
            AttackStyle style = (gn->can_melee && dist <= 1) ? ATTACK_STYLE_MELEE : (AttackStyle)gn->style;
            int att_lvl = style == ATTACK_STYLE_MELEE ? gn->combat.att_level
                        : style == ATTACK_STYLE_MAGIC ? gn->combat.magic_level : gn->combat.ranged_level;
            int att_bon = style == ATTACK_STYLE_MELEE ? gn->combat.att_bonus_melee
                        : style == ATTACK_STYLE_MAGIC ? gn->combat.att_bonus_magic : gn->combat.att_bonus_ranged;
            uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | gn->world_idx, GC_RNG_BASE + 0x90u + s);
            int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bon, style, MELEE_STYLE_CRUSH, (int)gn->max_hit, 0, &st);
            int hp = a->p.current[OSRS_SKILL_HITPOINTS];
            if (dmg > hp) dmg = hp;
            uint32_t delay = style == ATTACK_STYLE_MELEE ? 1u : 2u;
            uint32_t land = w->tick + delay;
            uint8_t atk_cue = world_style_cue((int)style);
            world_npc_hit_in_cue(a, gn->world_idx, land, dmg, (uint8_t)style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | gn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
            gn->attack_timer = gn->speed;
        }
        return;
    }

    /* ---- Hunllef Boss Room tick ---- */
    if (g->boss_slot == GC_NO_SLOT || !inst->npcs[g->boss_slot].active) return;
    WorldGcNpc* hn = &inst->npcs[g->boss_slot];
    WorldNpc* boss = &w->npcs[hn->world_idx];
    uint16_t bhp = w->combat.npc[hn->world_idx].hp;
    int armor_tier = gc_gauntlet_armour_tier(a);

    /* Deferred prayer-disable purple orb impact (triggers on land tick, NOT throw tick) */
    if (g->pray_disable_tick && w->tick >= g->pray_disable_tick) {
        g->pray_disable_tick = 0;
        world_prayers_set(a, 0);
        a->c.prayers_on = 0;
    }

    /* Update 3 HP phases (>66%, 33..66%, <=33%) */
    uint8_t new_phase = (bhp * 3u > (uint32_t)hn->max_hp * 2u) ? 1u : (bhp * 3u > (uint32_t)hn->max_hp) ? 2u : 3u;
    if (new_phase > g->phase) g->phase = new_phase;

    /* Floor lava cycle */
    int bx0 = ox + GC_G_BOSS_RX * 16 + 2;
    int by0 = GC_G_OY + GC_G_BOSS_RY * 16 + 2;
    if (g->lava_warn_ticks > 0) {
        if (--g->lava_warn_ticks == 0) {
            memcpy(g->lava_active, g->lava_warn, sizeof(g->lava_active));
            memset(g->lava_warn, 0, sizeof(g->lava_warn));
            g->lava_active_ticks = g->phase == 3 ? 8 : g->phase == 2 ? 10 : 12;
        }
    } else if (g->lava_active_ticks > 0) {
        if (gc_lava_get(g->lava_active, a->p.x - bx0, a->p.y - by0)) {
            int dmg = 10 + (int)gc_rand(w, agent, inst, 11);
            world_boss_damage_agent(w, agent, dmg, hn->world_idx, 1);
        }
        if (--g->lava_active_ticks == 0) {
            memset(g->lava_active, 0, sizeof(g->lava_active));
            g->lava_timer = g->phase == 3 ? (cg ? 4 : 6) : g->phase == 2 ? (cg ? 7 : 10) : (cg ? 10 : 14);
        }
    } else {
        if (g->lava_timer > 0) g->lava_timer--;
        if (g->lava_timer == 0) gc_hunllef_build_lava(w, agent, inst);
    }

    /* Chasing Tornadoes */
    for (int t = 0; t < GC_MAX_TORNADOES; t++) {
        WorldGcTornado* tor = &g->tornadoes[t];
        if (!tor->active) continue;
        int dx = a->p.x > tor->x ? 1 : a->p.x < tor->x ? -1 : 0;
        int dy = a->p.y > tor->y ? 1 : a->p.y < tor->y ? -1 : 0;
        tor->x = (int16_t)(tor->x + dx);
        tor->y = (int16_t)(tor->y + dy);
        if (tor->x == a->p.x && tor->y == a->p.y) {
            int lo = cg ? (10 - armor_tier) : (7 - armor_tier);
            int hi = cg ? (25 - armor_tier * 3) : (15 - armor_tier * 2);
            if (lo < 1) lo = 1;
            if (hi < lo) hi = lo;
            int dmg = lo + (int)gc_rand(w, agent, inst, (uint32_t)(hi - lo + 1));
            world_boss_damage_agent(w, agent, dmg, hn->world_idx, 1);
        }
        if (--tor->ticks_left == 0) tor->active = 0;
    }

    if (g->tornado_cd > 0) g->tornado_cd--;

    /* Hunllef attack cycle (5 ticks; 4 attacks per Ranged/Magic style) */
    if (hn->attack_timer > 0) {
        hn->attack_timer--;
        return;
    }

    /* Stomp if player is underneath 5x5 footprint */
    if (los_aabb_overlap(a->p.x, a->p.y, 1, boss->x, boss->y, 5)) {
        int mh = cg ? 68 : 48;
        int dmg = 1 + (int)gc_rand(w, agent, inst, (uint32_t)mh);
        world_boss_damage_agent(w, agent, dmg, hn->world_idx, 1);
        hn->attack_timer = hn->speed;
        return;
    }

    /* Tornado summon counts as 1 of the 4 attacks */
    int any_tor = 0;
    for (int t = 0; t < GC_MAX_TORNADOES; t++) any_tor |= g->tornadoes[t].active;
    if (!any_tor && g->tornado_cd == 0 && gc_rand(w, agent, inst, 3) == 0) {
        gc_hunllef_spawn_tornadoes(inst);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | hn->world_idx, agent, WORLD_SWING_NPC, 0, 0, w->tick, WORLD_CUE_SPECIAL);
        g->tornado_cd = 25;
        if (--g->attacks_left == 0) {
            g->attack_style = g->attack_style == ATTACK_STYLE_RANGED ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
            g->attacks_left = 4;
        }
        hn->attack_timer = hn->speed;
        return;
    }

    /* Ranged or Magic attack (with Prayer-Disable purple orb in Magic phase) */
    AttackStyle style = (AttackStyle)g->attack_style;
    int disable_pray = (style == ATTACK_STYLE_MAGIC) && (g->attacks_left == 2 || gc_rand(w, agent, inst, 4) == 0);
    OverheadPrayer ov = osrs_prayer_overhead(a->c.prayers_on);
    int prayed = (style == ATTACK_STYLE_RANGED && ov == PRAYER_PROTECT_RANGED) ||
                 (style == ATTACK_STYLE_MAGIC && ov == PRAYER_PROTECT_MAGIC);

    /* Wiki exact Hunllef max hits vs Armour Tier 0/1/2/3 */
    static const uint8_t MH_NORM_OFF[4] = {48, 38, 32, 24};
    static const uint8_t MH_NORM_ON[4] = {10, 8, 7, 5};
    static const uint8_t MH_CG_OFF[4] = {68, 53, 45, 34};
    static const uint8_t MH_CG_ON[4] = {16, 13, 10, 8};
    int mh = cg ? (prayed ? MH_CG_ON[armor_tier] : MH_CG_OFF[armor_tier])
                : (prayed ? MH_NORM_ON[armor_tier] : MH_NORM_OFF[armor_tier]);

    int att_lvl = style == ATTACK_STYLE_MAGIC ? hn->combat.magic_level : hn->combat.ranged_level;
    int att_bon = style == ATTACK_STYLE_MAGIC ? hn->combat.att_bonus_magic : hn->combat.att_bonus_ranged;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | hn->world_idx, GC_RNG_BASE + 0xC0u);
    int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bon, style, MELEE_STYLE_CRUSH, mh, 100, &st);
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;

    int dist = encounter_rect_distance(boss->x, boss->y, 5, a->p.x, a->p.y, 1);
    uint32_t delay = (uint32_t)encounter_projectile_base_hit_delay(dist, 0,
        style == ATTACK_STYLE_MAGIC ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : ENCOUNTER_PROJECTILE_DELAY_RANGED);
    uint32_t land = w->tick + delay;
    uint8_t atk_cue = disable_pray ? WORLD_CUE_SPECIAL : world_style_cue((int)style);
    world_npc_hit_in_cue(a, hn->world_idx, land, dmg, (uint8_t)style, 0, land > w->tick ? atk_cue : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | hn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
    if (disable_pray) g->pray_disable_tick = land;

    a->c.pvn_last = w->tick;
    a->c.aggr_npc = hn->world_idx;
    a->c.retal_tick = w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = hn->world_idx;

    if (--g->attacks_left == 0) {
        g->attack_style = g->attack_style == ATTACK_STYLE_RANGED ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
        g->attacks_left = 4;
    }
    hn->attack_timer = hn->speed;
}

/* ---- Singing Bowl crafting ---- */

static inline int gc_inv_or_worn_has(const WorldAgent* a, uint16_t obj) {
    if (osrs_obj_inv_count(&a->inv, obj) > 0) return 1;
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (a->worn.obj[s] == obj) return 1;
    return 0;
}

static inline int gc_inv_or_worn_take(WorldAgent* a, uint16_t obj) {
    if (osrs_obj_inv_count(&a->inv, obj) > 0) {
        osrs_obj_inv_del(&a->inv, obj, 1);
        return 1;
    }
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) {
        if (a->worn.obj[s] == obj) {
            a->worn.obj[s] = OSRS_OBJ_NONE;
            a->worn.count[s] = 0;
            a->worn.rev = osrs_rev_next(a->worn.rev);
            return 1;
        }
    }
    return 0;
}

typedef struct {
    uint16_t g_out, cg_out;
    uint16_t g_base, cg_base;
    uint16_t g_extra, cg_extra;
    uint16_t need_sh;
    uint8_t need_res;
} GcBowlRecipeDef;

static const GcBowlRecipeDef GC_BOWL_RECIPES[GC_BOWL_HALB_T3] = {
    {GC_OBJ_G_VIAL,    GC_OBJ_CG_VIAL,    OSRS_OBJ_NONE,   OSRS_OBJ_NONE,    OSRS_OBJ_NONE,      OSRS_OBJ_NONE,       10, 0},
    {GC_OBJ_G_TELE,    GC_OBJ_CG_TELE,    OSRS_OBJ_NONE,   OSRS_OBJ_NONE,    OSRS_OBJ_NONE,      OSRS_OBJ_NONE,       40, 0},
    {GC_OBJ_G_HELM_T1, GC_OBJ_CG_HELM_T1, OSRS_OBJ_NONE,   OSRS_OBJ_NONE,    OSRS_OBJ_NONE,      OSRS_OBJ_NONE,       40, 1},
    {GC_OBJ_G_BODY_T1, GC_OBJ_CG_BODY_T1, OSRS_OBJ_NONE,   OSRS_OBJ_NONE,    OSRS_OBJ_NONE,      OSRS_OBJ_NONE,       40, 1},
    {GC_OBJ_G_LEGS_T1, GC_OBJ_CG_LEGS_T1, OSRS_OBJ_NONE,   OSRS_OBJ_NONE,    OSRS_OBJ_NONE,      OSRS_OBJ_NONE,       40, 1},
    {GC_OBJ_G_HELM_T2, GC_OBJ_CG_HELM_T2, GC_OBJ_G_HELM_T1, GC_OBJ_CG_HELM_T1, OSRS_OBJ_NONE,    OSRS_OBJ_NONE,       60, 1},
    {GC_OBJ_G_BODY_T2, GC_OBJ_CG_BODY_T2, GC_OBJ_G_BODY_T1, GC_OBJ_CG_BODY_T1, OSRS_OBJ_NONE,    OSRS_OBJ_NONE,       60, 2},
    {GC_OBJ_G_LEGS_T2, GC_OBJ_CG_LEGS_T2, GC_OBJ_G_LEGS_T1, GC_OBJ_CG_LEGS_T1, OSRS_OBJ_NONE,    OSRS_OBJ_NONE,       60, 1},
    {GC_OBJ_G_HELM_T3, GC_OBJ_CG_HELM_T3, GC_OBJ_G_HELM_T2, GC_OBJ_CG_HELM_T2, OSRS_OBJ_NONE,    OSRS_OBJ_NONE,       80, 2},
    {GC_OBJ_G_BODY_T3, GC_OBJ_CG_BODY_T3, GC_OBJ_G_BODY_T2, GC_OBJ_CG_BODY_T2, OSRS_OBJ_NONE,    OSRS_OBJ_NONE,       80, 2},
    {GC_OBJ_G_LEGS_T3, GC_OBJ_CG_LEGS_T3, GC_OBJ_G_LEGS_T2, GC_OBJ_CG_LEGS_T2, OSRS_OBJ_NONE,    OSRS_OBJ_NONE,       80, 2},
    {GC_OBJ_G_BOW_T1,  GC_OBJ_CG_BOW_T1,  OSRS_OBJ_NONE,   OSRS_OBJ_NONE,    GC_OBJ_G_FRAME,     GC_OBJ_CG_FRAME,     20, 0},
    {GC_OBJ_G_STAFF_T1, GC_OBJ_CG_STAFF_T1, OSRS_OBJ_NONE, OSRS_OBJ_NONE,    GC_OBJ_G_FRAME,     GC_OBJ_CG_FRAME,     20, 0},
    {GC_OBJ_G_HALB_T1, GC_OBJ_CG_HALB_T1, OSRS_OBJ_NONE,   OSRS_OBJ_NONE,    GC_OBJ_G_FRAME,     GC_OBJ_CG_FRAME,     20, 0},
    {GC_OBJ_G_BOW_T2,  GC_OBJ_CG_BOW_T2,  GC_OBJ_G_BOW_T1, GC_OBJ_CG_BOW_T1, OSRS_OBJ_NONE,      OSRS_OBJ_NONE,       60, 0},
    {GC_OBJ_G_STAFF_T2, GC_OBJ_CG_STAFF_T2, GC_OBJ_G_STAFF_T1, GC_OBJ_CG_STAFF_T1, OSRS_OBJ_NONE, OSRS_OBJ_NONE,      60, 0},
    {GC_OBJ_G_HALB_T2, GC_OBJ_CG_HALB_T2, GC_OBJ_G_HALB_T1, GC_OBJ_CG_HALB_T1, OSRS_OBJ_NONE,    OSRS_OBJ_NONE,       60, 0},
    {GC_OBJ_G_BOW_T3,  GC_OBJ_CG_BOW_T3,  GC_OBJ_G_BOW_T2, GC_OBJ_CG_BOW_T2, GC_OBJ_G_BOWSTRING, GC_OBJ_CG_BOWSTRING,  0, 0},
    {GC_OBJ_G_STAFF_T3, GC_OBJ_CG_STAFF_T3, GC_OBJ_G_STAFF_T2, GC_OBJ_CG_STAFF_T2, GC_OBJ_G_ORB, GC_OBJ_CG_ORB,        0, 0},
    {GC_OBJ_G_HALB_T3, GC_OBJ_CG_HALB_T3, GC_OBJ_G_HALB_T2, GC_OBJ_CG_HALB_T2, GC_OBJ_G_SPIKE,   GC_OBJ_CG_SPIKE,      0, 0},
};
#ifdef __cplusplus
static_assert(sizeof(GC_BOWL_RECIPES) / sizeof(GC_BOWL_RECIPES[0]) == GC_BOWL_HALB_T3, "one row per GC_BOWL_* recipe");
#else
_Static_assert(sizeof(GC_BOWL_RECIPES) / sizeof(GC_BOWL_RECIPES[0]) == GC_BOWL_HALB_T3, "one row per GC_BOWL_* recipe");
#endif

static inline int gc_bowl_recipe(int cg, uint8_t r, GcBowlRecipe* out) {
    if (r < GC_BOWL_VIAL || r > GC_BOWL_HALB_T3) return 0;
    const GcBowlRecipeDef* d = &GC_BOWL_RECIPES[r - 1];
    out->out = cg ? d->cg_out : d->g_out;
    out->base_item = cg ? d->cg_base : d->g_base;
    out->extra_item = cg ? d->cg_extra : d->g_extra;
    out->need_sh = d->need_sh;
    out->need_res = d->need_res;
    return 1;
}

static inline int gc_bowl_can_craft_recipe(const WorldAgent* a, int cg, const GcBowlRecipe* rec) {
    if (rec->need_sh && osrs_obj_inv_count(&a->inv, cg ? GC_OBJ_CG_SHARDS : GC_OBJ_G_SHARDS) < rec->need_sh) return 0;
    if (rec->need_res && (osrs_obj_inv_count(&a->inv, cg ? GC_OBJ_CG_ORE : GC_OBJ_G_ORE) < rec->need_res ||
                          osrs_obj_inv_count(&a->inv, cg ? GC_OBJ_CG_BARK : GC_OBJ_G_BARK) < rec->need_res ||
                          osrs_obj_inv_count(&a->inv, cg ? GC_OBJ_CG_LINUM : GC_OBJ_G_LINUM) < rec->need_res))
        return 0;
    if (rec->base_item != OSRS_OBJ_NONE && !gc_inv_or_worn_has(a, rec->base_item)) return 0;
    if (rec->extra_item != OSRS_OBJ_NONE && osrs_obj_inv_count(&a->inv, rec->extra_item) < 1) return 0;
    return 1;
}

static inline int gc_bowl_can_craft(const WorldAgent* a, int cg, uint8_t r) {
    GcBowlRecipe rec;
    return gc_bowl_recipe(cg, r, &rec) && gc_bowl_can_craft_recipe(a, cg, &rec);
}

static inline void gc_singing_bowl_craft(World* w, uint32_t agent, WorldGcInst* inst, uint8_t recipe) {
    WorldAgent* a = &w->agents[agent];
    int cg = inst->mode == GC_MODE_CG;
    GcBowlRecipe rec;
    if (!gc_bowl_recipe(cg, recipe, &rec)) return;
    if (!gc_bowl_can_craft_recipe(a, cg, &rec)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }

    if (rec.need_sh) osrs_obj_inv_del(&a->inv, cg ? GC_OBJ_CG_SHARDS : GC_OBJ_G_SHARDS, rec.need_sh);
    if (rec.need_res) {
        osrs_obj_inv_del(&a->inv, cg ? GC_OBJ_CG_ORE : GC_OBJ_G_ORE, rec.need_res);
        osrs_obj_inv_del(&a->inv, cg ? GC_OBJ_CG_BARK : GC_OBJ_G_BARK, rec.need_res);
        osrs_obj_inv_del(&a->inv, cg ? GC_OBJ_CG_LINUM : GC_OBJ_G_LINUM, rec.need_res);
    }
    if (rec.base_item != OSRS_OBJ_NONE) gc_inv_or_worn_take(a, rec.base_item);
    if (rec.extra_item != OSRS_OBJ_NONE) osrs_obj_inv_del(&a->inv, rec.extra_item, 1);

    uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    world_boss_loot_drop_at(w, agent, rec.out, 1, tile, 1);
    w_stat_advance(w, agent, OSRS_SKILL_CRAFTING, 400);
}

/* ---- combat hooks (called from world_combat.h) ---- */

static inline const OsrsNpcCombat* world_gc_npc_combat(const World* w, uint32_t i) {
    const WorldGcNpc* gn = gc_npc_of(w, i, NULL, NULL);
    return &gn->combat;
}

static inline uint8_t world_gc_npc_attack_op(const World* w, uint32_t i) {
    const WorldGcNpc* gn = gc_npc_of(w, i, NULL, NULL);
    return gn && gn->active && gn->attackable ? 2u : 0u;
}

static inline int world_gc_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    uint32_t owner = WORLD_NO_AGENT;
    const WorldGcNpc* gn = gc_npc_of(w, i, &owner, NULL);
    return gn && gn->active && gn->attackable && owner == agent;
}

static inline int world_gc_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit) {
    uint32_t owner = WORLD_NO_AGENT;
    WorldGcNpc* gn = gc_npc_of(w, i, &owner, NULL);
    if (!gn || !gn->active || owner != agent) return damage;
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];

    /* Fremennik Warband: weakness style always deals guaranteed max hit */
    if (colo_core_warband_is_weakness(gn->kind, (AttackStyle)style)) {
        return max_hit > damage ? max_hit : damage;
    }

    /* Sol Heredit Perfect Grapple Parry: next attack guaranteed max hit */
    if (gn->kind == GC_MOB_SOL && inst->sol.next_max_hit) {
        inst->sol.next_max_hit = 0;
        inst->sol.next_max_ticks = 0;
        return max_hit > damage ? max_hit : damage;
    }

    /* Hunllef Protection Overhead: blocks matching style; switches every 6 non-protected attacks */
    if (gn->kind == GC_MOB_G_HUNLLEF) {
        if (style == (int)inst->gauntlet.prot_style) return 0;
        if (style == ATTACK_STYLE_MELEE || style == ATTACK_STYLE_RANGED || style == ATTACK_STYLE_MAGIC) {
            if (++inst->gauntlet.player_hits_on_style >= 6) {
                inst->gauntlet.player_hits_on_style = 0;
                gc_hunllef_set_overhead(w, inst, (uint8_t)style);
            }
        }
    }

    return damage;
}

static inline void gc_on_npc_death(World* w, uint32_t agent, uint8_t slot) {
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    WorldGcNpc* gn = &inst->npcs[slot];
    if (!gn->active) return;
    uint8_t kind = gn->kind;
    WorldNpc ncopy = w->npcs[gn->world_idx];

    if (inst->mode == GC_MODE_COLO) {
        uint8_t totem_owner = gn->owner_slot;
        /* Volatility explosion queued on wave mob death: T3 pool ONLY, footprint reach 1/2/2, flat 25 dmg */
        int vol = gc_mod_tier(inst, GC_MOD_VOLATILITY);
        if (vol > 0 && kind != GC_MOB_TOTEM && kind != GC_MOB_BEES && kind != GC_MOB_SOL) {
            for (int q = 0; q < GC_MAX_VOL_BLASTS; q++) {
                if (inst->vol_blasts[q].active) continue;
                uint8_t drops = (uint8_t)colo_core_volatility_drops_pool(vol);
                inst->vol_blasts[q] = (WorldGcDelayedAoe){
                    (int16_t)ncopy.x, (int16_t)ncopy.y, 1, 2, ncopy.size, (uint8_t)vol,
                    drops, drops, COLO_CORE_VOLATILITY_DMG};
                break;
            }
        }
        /* Schedule Bee Swarm respawn */
        if (kind == GC_MOB_BEES) {
            for (int b = 0; b < COLO_CORE_MAX_BEE_SWARMS; b++)
                if (inst->bee_respawn[b] == 0) { inst->bee_respawn[b] = COLO_CORE_BEE_RESPAWN_TICKS; break; }
        }
        /* Schedule Totemic 200t respawn on totem owner if still alive */
        if (kind == GC_MOB_TOTEM && totem_owner < GC_MAX_NPCS && inst->npcs[totem_owner].active) {
            inst->npcs[totem_owner].totem_respawn = COLO_CORE_TOTEM_RESPAWN_TICKS;
        }
        gc_despawn_slot(w, agent, slot);

        if (kind == GC_MOB_SOL) {
            inst->colo_waves++;
            inst->colo_clears++;
            gc_colo_roll_wave_loot(w, agent, inst, GC_COLO_WAVES);
            gc_clear_npcs_ex(w, agent, 1);
            inst->modal_kind = GC_MODAL_COLO_CLAIM;
            w_pause(w, agent, WORLD_MODAL_DIALOG, WORLD_SCRIPT_GAUNTLET_COLO, &WORLD_NO_TARGET, 0);
            return;
        }

        /* Check if all real wave mobs (excluding totems/bees) are dead */
        if (kind != GC_MOB_TOTEM && kind != GC_MOB_BEES) {
            int alive = 0;
            for (uint8_t s = 0; s < GC_MAX_NPCS; s++) {
                if (!inst->npcs[s].active) continue;
                uint8_t k = inst->npcs[s].kind;
                if (k != GC_MOB_TOTEM && k != GC_MOB_BEES) alive++;
            }
            if (alive == 0) {
                inst->colo_waves++;
                gc_clear_npcs_ex(w, agent, 0);
                gc_colo_roll_wave_loot(w, agent, inst, inst->wave);
                gc_colo_open_draft(w, agent, inst, inst->wave);
            }
        }
        return;
    }

    /* Gauntlet / Corrupted Gauntlet mob death */
    int cg = inst->mode == GC_MODE_CG;
    uint32_t tile = osrs_world_pack_tile(ncopy.x, ncopy.y, GC_G_PLANE);
    gc_despawn_slot(w, agent, slot);

    if (kind == GC_MOB_G_HUNLLEF) {
        gc_gauntlet_finish(w, agent, 1);
        return;
    }

    uint16_t sh = cg ? GC_OBJ_CG_SHARDS : GC_OBJ_G_SHARDS;
    uint16_t frame = cg ? GC_OBJ_CG_FRAME : GC_OBJ_G_FRAME;
    if (kind == GC_MOB_G_BEAR) {
        world_boss_loot_drop_at(w, agent, cg ? GC_OBJ_CG_SPIKE : GC_OBJ_G_SPIKE, 1, tile, 1);
        world_boss_loot_drop_at(w, agent, frame, 1, tile, 1);
        world_boss_loot_drop_at(w, agent, sh, 50, tile, 1);
    } else if (kind == GC_MOB_G_DRAGON) {
        world_boss_loot_drop_at(w, agent, cg ? GC_OBJ_CG_ORB : GC_OBJ_G_ORB, 1, tile, 1);
        world_boss_loot_drop_at(w, agent, frame, 1, tile, 1);
        world_boss_loot_drop_at(w, agent, sh, 50, tile, 1);
    } else if (kind == GC_MOB_G_DARK_BEAST) {
        world_boss_loot_drop_at(w, agent, cg ? GC_OBJ_CG_BOWSTRING : GC_OBJ_G_BOWSTRING, 1, tile, 1);
        world_boss_loot_drop_at(w, agent, frame, 1, tile, 1);
        world_boss_loot_drop_at(w, agent, sh, 50, tile, 1);
    } else if (kind >= GC_MOB_G_RAT && kind <= GC_MOB_G_WOLF) {
        world_boss_loot_drop_at(w, agent, frame, 1, tile, 1);
        world_boss_loot_drop_at(w, agent, sh, kind >= GC_MOB_G_UNICORN ? 40u : 25u, tile, 1);
    }
}

static inline void world_gc_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit) {
    uint32_t owner = WORLD_NO_AGENT;
    uint8_t slot = GC_NO_SLOT;
    WorldGcNpc* gn = gc_npc_of(w, i, &owner, &slot);
    if (!gn || !gn->active || owner != agent) return;

    WorldNpcCombat* c = &w->combat.npc[i];
    int dmg = hit->damage;
    int before = c->hp;
    c->hp = dmg >= before ? 0 : (uint16_t)(before - dmg);
    if (dmg > 0) world_npc_damaged_set(w, i);
    c->hp_tick = w->tick;
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dmg, WORLD_SWING_WEAPON, 0, 0);
    if (hit->ancient) world_blood_heal(&w->agents[agent], hit);
    if (c->hp == 0) {
        gc_on_npc_death(w, agent, slot);
        return;
    }

    /* Totemic: triggers at <= 50% HP on ANY non-hazard Colosseum mob (including Sol) */
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    if (inst->mode == GC_MODE_COLO && gc_mod_tier(inst, GC_MOD_TOTEMIC) && !gn->totem_triggered &&
        gn->kind != GC_MOB_TOTEM && gn->kind != GC_MOB_BEES &&
        colo_core_totemic_should_trigger((int)c->hp, (int)gn->max_hp)) {
        gn->totem_triggered = 1;
        gc_colo_spawn_totem_for(w, agent, inst, slot);
        if (gn->kind == GC_MOB_SOL) inst->sol_totem_timer = COLO_CORE_TOTEM_SOL_EXTRA_INTERVAL;
    }
}

static inline void world_gc_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage) {
    if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap || damage <= 0) return;
    (void)source;
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    if (inst->mode == GC_MODE_COLO) gc_colo_on_player_damaged(w, agent, inst, damage);
}

/* ---- world tick, death & hash ---- */

static inline void world_gc_tick(World* w) {
    WorldGauntletColo* gc = w->gauntlet_colo;
    if (!gc || !gc->active_n) return;
    for (uint32_t a = 0; a < gc->agent_cap; a++) {
        uint8_t m = gc->inst[a].mode;
        if (m == GC_MODE_COLO) gc_colo_tick(w, a, &gc->inst[a]);
        else if (m == GC_MODE_GAUNTLET || m == GC_MODE_CG) gc_gauntlet_tick(w, a, &gc->inst[a]);
    }
}

static inline int gc_in_gauntlet(const WorldAgent* a, uint8_t mode) {
    if (a->plane != GC_G_PLANE) return 0;
    int ox = gc_gauntlet_ox(mode);
    return a->p.x >= ox && a->p.x < ox + 64 && a->p.y >= GC_G_OY && a->p.y < GC_G_OY + 64;
}

/* Easter & Varlamore Updates: 100 completed waves across runs, not 100 attempts. */
static inline int world_gc_grave_discount(const World* w, uint32_t agent) {
    const WorldGcInst* inst = world_gc_inst(w, agent);
    if (!inst || inst->mode != GC_MODE_COLO || inst->colo_waves >= 100) return 0;
    const WorldAgent* a = &w->agents[agent];
    return a->plane == 0 && a->p.x >= GC_COLO_OX && a->p.x < GC_COLO_OX + COLO_CORE_ARENA_WIDTH &&
           a->p.y >= GC_COLO_OY && a->p.y < GC_COLO_OY + COLO_CORE_ARENA_HEIGHT;
}

static inline int world_gc_on_agent_death(World* w, uint32_t agent) {
    if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap) return 0;
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    if (inst->mode == GC_MODE_NONE) return 0;
    if (inst->mode == GC_MODE_COLO) {
        /* Fortis Colosseum is a DANGEROUS death: forfeit chest, clean up instance,
           place agent at lobby entrance so world_death_respawn sets grave outside, return 0. */
        gc_colo_cleanup(w, agent);
        world_agent_place(w, agent, GC_COLO_LOBBY_EXIT_X, GC_COLO_LOBBY_EXIT_Y, 0);
        return 0;
    }
    /* Gauntlet / CG: SAFE death ONLY when actually inside the Gauntlet dungeon */
    if (!gc_in_gauntlet(&w->agents[agent], inst->mode)) {
        gc_clear_npcs_ex(w, agent, 1);
        w_close_modal(w, agent);
        inst->modal_kind = GC_MODAL_NONE;
        inst->mode = GC_MODE_NONE;
        memset(&inst->gauntlet, 0, sizeof(inst->gauntlet));
        inst->gauntlet.boss_slot = GC_NO_SLOT;
        if (w->gauntlet_colo->active_n) w->gauntlet_colo->active_n--;
        gc_strip_gauntlet_items(&w->agents[agent]);
        return 0;
    }
    gc_gauntlet_finish(w, agent, 0);
    return world_boss_safe_death_reset(w, agent, GC_G_LOBBY_X, GC_G_LOBBY_Y, GC_G_PLANE);
}

static inline uint64_t world_gc_hash(const World* w, uint64_t h) {
    const WorldGauntletColo* gc = w->gauntlet_colo;
    h = osrs_world_fnv(h, &gc->active_n, sizeof(gc->active_n));
    for (uint32_t a = 0; a < gc->agent_cap; a++) {
        const WorldGcInst* inst = &gc->inst[a];
        if (inst->mode == GC_MODE_NONE && !inst->colo_waves && !inst->colo_clears && !inst->gauntlet_clears &&
            !inst->cg_clears && !inst->gauntlet_reward_ready)
            continue;
        h = osrs_world_fnv(h, &a, sizeof(a));
        h = osrs_world_fnv(h, inst, sizeof(*inst));
    }
    return h;
}

/* ---- script target & dispatch ---- */

static inline uint16_t world_gc_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if ((cid == GC_LOC_COLO_OUTSIDE || cid == GC_LOC_COLO_LOBBY_EXIT || cid == GC_LOC_COLO_ENTER) && t->op == 1)
            return WORLD_SCRIPT_GAUNTLET_COLO;
        if (cid == GC_LOC_GAUNTLET_ENTER && (t->op == 1 || t->op == 2))
            return WORLD_SCRIPT_GAUNTLET_COLO;
        if (cid == GC_LOC_GAUNTLET_CHEST && t->op == 1)
            return WORLD_SCRIPT_GAUNTLET_COLO;
        if (__builtin_expect(w->gauntlet_colo != NULL, 0)) {
            if (cid == GC_LOC_G_BOWL || cid == GC_LOC_CG_BOWL || cid == GC_LOC_G_TOOLS || cid == GC_LOC_CG_TOOLS ||
                cid == GC_LOC_G_RANGE || cid == GC_LOC_CG_RANGE || cid == GC_LOC_G_PUMP || cid == GC_LOC_CG_PUMP ||
                cid == GC_LOC_G_EXIT || cid == GC_LOC_CG_EXIT || cid == GC_LOC_G_BARRIER || cid == GC_LOC_CG_BARRIER ||
                cid == GC_LOC_G_NODE1 || cid == GC_LOC_G_NODE2 || cid == GC_LOC_CG_NODE1 || cid == GC_LOC_CG_NODE2)
                return WORLD_SCRIPT_GAUNTLET_COLO;
        }
    } else if (t->kind == WORLD_TARGET_NPC) {
        if (__builtin_expect(w->gauntlet_colo != NULL, 0)) {
            const WorldGcNpc* gn = gc_npc_of(w, t->handle, NULL, NULL);
            if (gn && gn->active && gc_is_resource_kind(gn->kind) && t->op == 1)
                return WORLD_SCRIPT_GAUNTLET_COLO;
        }
    } else if (t->kind == WORLD_TARGET_HELD && __builtin_expect(w->gauntlet_colo != NULL, 0)) {
        uint16_t o = t->type;
        if (t->op == 1 && (o == GC_OBJ_G_EGNIOL_1 || o == GC_OBJ_G_EGNIOL_2 || o == GC_OBJ_G_EGNIOL_3 || o == GC_OBJ_G_EGNIOL_4 ||
                           o == GC_OBJ_G_TELE || o == GC_OBJ_CG_TELE))
            return WORLD_SCRIPT_GAUNTLET_COLO;
        if (t->op == WORLD_OP_USE) {
            uint16_t u = t->use_obj;
            if ((o == GC_OBJ_G_SHARDS && u == GC_OBJ_G_PESTLE) || (u == GC_OBJ_G_SHARDS && o == GC_OBJ_G_PESTLE) ||
                (o == GC_OBJ_CG_SHARDS && u == GC_OBJ_G_PESTLE) || (u == GC_OBJ_CG_SHARDS && o == GC_OBJ_G_PESTLE) ||
                (o == GC_OBJ_G_WATER_VIAL && (u == GC_OBJ_G_GRYM || u == GC_OBJ_CG_GRYM)) ||
                (u == GC_OBJ_G_WATER_VIAL && (o == GC_OBJ_G_GRYM || o == GC_OBJ_CG_GRYM)) ||
                (o == GC_OBJ_G_GRYM_UNF && (u == GC_OBJ_G_DUST || u == GC_OBJ_CG_DUST)) ||
                (u == GC_OBJ_G_GRYM_UNF && (o == GC_OBJ_G_DUST || o == GC_OBJ_CG_DUST)) ||
                (o == GC_OBJ_G_FISH && (u == GC_OBJ_G_SHARDS || u == GC_OBJ_CG_SHARDS)) ||
                (u == GC_OBJ_G_FISH && (o == GC_OBJ_G_SHARDS || o == GC_OBJ_CG_SHARDS)))
                return WORLD_SCRIPT_GAUNTLET_COLO;
        }
    }
    return WORLD_SCRIPT_NONE;
}

static inline void world_gc_script(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];

    /* Modal responses (Colosseum draft/claim, Gauntlet Singing Bowl) */
    if (t->kind == WORLD_TARGET_IF) {
        if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap) return;
        WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
        uint8_t mk = inst->modal_kind;
        if (mk == GC_MODAL_COLO_DRAFT) {
            w_close_modal(w, agent);
            inst->modal_kind = GC_MODAL_NONE;
            if (t->op == 4) {
                gc_colo_finish(w, agent, 1);
                return;
            }
            if (t->op >= 1 && t->op <= 3) {
                int8_t mod = inst->draft_opt[t->op - 1];
                if (mod >= 0 && mod < GC_MOD_COUNT) {
                    inst->mod_mask |= (uint16_t)(1u << (uint8_t)mod);
                    if (inst->mod_tier[mod] < GC_COLO_MOD_MAX_TIER[mod]) inst->mod_tier[mod]++;
                    if (mod == GC_MOD_FRAILTY) gc_colo_apply_frailty_clamp(a, inst);
                }
                inst->wave_pending = 1;
                inst->wave_spawn_tick = w->tick + (uint32_t)colo_core_wave_entry_delay_ticks(inst->wave);
            }
            return;
        }
        if (mk == GC_MODAL_COLO_CLAIM) {
            w_close_modal(w, agent);
            inst->modal_kind = GC_MODAL_NONE;
            gc_colo_finish(w, agent, 1);
            return;
        }
        if (mk == GC_MODAL_SINGING_BOWL) {
            w_close_modal(w, agent);
            inst->modal_kind = GC_MODAL_NONE;
            gc_singing_bowl_craft(w, agent, inst, t->op);
            return;
        }
        return;
    }

    /* Held items inside Gauntlet (Egniol potion, Teleport crystal, herblore/crushing/combo fish) */
    if (t->kind == WORLD_TARGET_HELD) {
        if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap) return;
        WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
        if (inst->mode != GC_MODE_GAUNTLET && inst->mode != GC_MODE_CG) return;
        int cg = inst->mode == GC_MODE_CG;
        uint16_t o = t->type;
        if (t->op == 1) {
            if (o == GC_OBJ_G_TELE || o == GC_OBJ_CG_TELE) {
                if (inst->gauntlet.started) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
                osrs_obj_inv_del(&a->inv, o, 1);
                int ox = gc_gauntlet_ox(inst->mode);
                world_agent_place(w, agent, (uint32_t)(ox + GC_G_START_RX * 16 + 7), (uint32_t)(GC_G_OY + GC_G_START_RY * 16 + 8), GC_G_PLANE);
                return;
            }
            if (o >= GC_OBJ_G_EGNIOL_1 && o <= GC_OBJ_G_EGNIOL_4) {
                if (a->p.potion_timer > 0) return;
                int base_p = a->p.base[OSRS_SKILL_PRAYER];
                int restore = 7 + (base_p * 25) / 100;
                int np = a->p.current[OSRS_SKILL_PRAYER] + restore;
                a->p.current[OSRS_SKILL_PRAYER] = (int16_t)(np > base_p ? base_p : np);
                int nr = a->p.run_energy + 4000;
                a->p.run_energy = nr > OSRS_RUN_ENERGY_FULL ? OSRS_RUN_ENERGY_FULL : nr;
                if (w->tick + 200u > a->stamina_until) a->stamina_until = w->tick + 200u;
                a->p.potion_timer = 3;
                uint16_t next = o == GC_OBJ_G_EGNIOL_4 ? GC_OBJ_G_EGNIOL_3
                              : o == GC_OBJ_G_EGNIOL_3 ? GC_OBJ_G_EGNIOL_2
                              : o == GC_OBJ_G_EGNIOL_2 ? GC_OBJ_G_EGNIOL_1
                                                       : (cg ? GC_OBJ_CG_VIAL : GC_OBJ_G_VIAL);
                a->inv.obj[t->handle] = next;
                a->inv.count[t->handle] = 1;
                a->inv.rev = osrs_rev_next(a->inv.rev);
                return;
            }
        }
        if (t->op == WORLD_OP_USE) {
            uint16_t u = t->use_obj;
            uint16_t sh = cg ? GC_OBJ_CG_SHARDS : GC_OBJ_G_SHARDS;
            uint16_t dust = cg ? GC_OBJ_CG_DUST : GC_OBJ_G_DUST;
            uint16_t grym = cg ? GC_OBJ_CG_GRYM : GC_OBJ_G_GRYM;
            uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
            if ((o == sh && u == GC_OBJ_G_PESTLE) || (u == sh && o == GC_OBJ_G_PESTLE)) {
                uint32_t have = osrs_obj_inv_count(&a->inv, sh);
                uint32_t take = have >= 10 ? 10 : have;
                if (take > 0) {
                    osrs_obj_inv_del(&a->inv, sh, take);
                    world_boss_loot_drop_at(w, agent, dust, take, tile, 1);
                }
                return;
            }
            if ((o == GC_OBJ_G_WATER_VIAL && u == grym) || (u == GC_OBJ_G_WATER_VIAL && o == grym)) {
                osrs_obj_inv_del(&a->inv, GC_OBJ_G_WATER_VIAL, 1);
                osrs_obj_inv_del(&a->inv, grym, 1);
                world_boss_loot_drop_at(w, agent, GC_OBJ_G_GRYM_UNF, 1, tile, 1);
                return;
            }
            if ((o == GC_OBJ_G_GRYM_UNF && u == dust) || (u == GC_OBJ_G_GRYM_UNF && o == dust)) {
                if (osrs_obj_inv_count(&a->inv, dust) < 10) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
                osrs_obj_inv_del(&a->inv, GC_OBJ_G_GRYM_UNF, 1);
                osrs_obj_inv_del(&a->inv, dust, 10);
                world_boss_loot_drop_at(w, agent, GC_OBJ_G_EGNIOL_3, 1, tile, 1);
                w_stat_advance(w, agent, OSRS_SKILL_HERBLORE, 300);
                return;
            }
            if ((o == GC_OBJ_G_FISH && u == sh) || (u == GC_OBJ_G_FISH && o == sh)) {
                if (osrs_obj_inv_count(&a->inv, sh) < 10) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
                osrs_obj_inv_del(&a->inv, GC_OBJ_G_FISH, 1);
                osrs_obj_inv_del(&a->inv, sh, 10);
                world_boss_loot_drop_at(w, agent, cg ? GC_OBJ_CG_COMBO_FISH : GC_OBJ_G_COMBO_FISH, 1, tile, 1);
                return;
            }
        }
        return;
    }

    /* Gauntlet resource spot gathering (owned NPC op 1) */
    if (t->kind == WORLD_TARGET_NPC) {
        uint32_t owner = WORLD_NO_AGENT;
        uint8_t slot = GC_NO_SLOT;
        WorldGcNpc* gn = gc_npc_of(w, t->handle, &owner, &slot);
        if (!gn || !gn->active || owner != agent || !gc_is_resource_kind(gn->kind)) return;
        WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
        int cg = inst->mode == GC_MODE_CG;
        uint16_t item = gn->kind == GC_MOB_RES_ORE ? (cg ? GC_OBJ_CG_ORE : GC_OBJ_G_ORE)
                      : gn->kind == GC_MOB_RES_BARK ? (cg ? GC_OBJ_CG_BARK : GC_OBJ_G_BARK)
                      : gn->kind == GC_MOB_RES_LINUM ? (cg ? GC_OBJ_CG_LINUM : GC_OBJ_G_LINUM)
                      : gn->kind == GC_MOB_RES_GRYM ? (cg ? GC_OBJ_CG_GRYM : GC_OBJ_G_GRYM)
                                                    : GC_OBJ_G_RAW_FISH;
        OsrsSkill skill = gn->kind == GC_MOB_RES_ORE ? OSRS_SKILL_MINING
                        : gn->kind == GC_MOB_RES_BARK ? OSRS_SKILL_WOODCUTTING
                        : gn->kind == GC_MOB_RES_LINUM ? OSRS_SKILL_FARMING
                        : gn->kind == GC_MOB_RES_GRYM ? OSRS_SKILL_FARMING
                                                      : OSRS_SKILL_FISHING;
        if (!osrs_obj_inv_add(&a->inv, item, 1)) { w_message(w, agent, WORLD_MSG_INVENTORY_FULL); return; }
        osrs_obj_inv_add(&a->inv, cg ? GC_OBJ_CG_SHARDS : GC_OBJ_G_SHARDS, 10);
        w_stat_advance(w, agent, skill, 150);
        if (--gn->charges == 0) gc_despawn_slot(w, agent, slot);
        return;
    }

    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];

    /* Fortis Colosseum lobby & entrance */
    if (cid == GC_LOC_COLO_OUTSIDE) {
        world_agent_place(w, agent, GC_COLO_LOBBY_IN_X, GC_COLO_LOBBY_IN_Y, 0);
        return;
    }
    if (cid == GC_LOC_COLO_LOBBY_EXIT) {
        world_agent_place(w, agent, GC_COLO_OUT_X, GC_COLO_OUT_Y, 0);
        return;
    }
    if (cid == GC_LOC_COLO_ENTER) {
        world_gc_enter_colosseum(w, agent);
        return;
    }

    /* Gauntlet Lobby portal & Reward Chest */
    if (cid == GC_LOC_GAUNTLET_ENTER) {
        world_gc_enter_gauntlet(w, agent, t->op == 2);
        return;
    }
    if (cid == GC_LOC_GAUNTLET_CHEST) {
        WorldGauntletColo* gc = gc_ensure(w);
        gc_gauntlet_open_chest(w, agent, &gc->inst[agent]);
        return;
    }

    /* Inside Gauntlet stations & doors */
    if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap) return;
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    if (inst->mode != GC_MODE_GAUNTLET && inst->mode != GC_MODE_CG) return;
    int cg = inst->mode == GC_MODE_CG;

    if (cid == GC_LOC_G_BOWL || cid == GC_LOC_CG_BOWL) {
        inst->modal_kind = GC_MODAL_SINGING_BOWL;
        w_pause(w, agent, WORLD_MODAL_DIALOG, WORLD_SCRIPT_GAUNTLET_COLO, t, 0);
    } else if (cid == GC_LOC_G_RANGE || cid == GC_LOC_CG_RANGE) {
        uint32_t raw = osrs_obj_inv_count(&a->inv, GC_OBJ_G_RAW_FISH);
        if (raw == 0) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
        osrs_obj_inv_del(&a->inv, GC_OBJ_G_RAW_FISH, raw);
        uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, GC_G_PLANE);
        world_boss_loot_drop_at(w, agent, GC_OBJ_G_FISH, raw, tile, 1);
        w_stat_advance(w, agent, OSRS_SKILL_COOKING, (int32_t)(raw * 200u));
    } else if (cid == GC_LOC_G_PUMP || cid == GC_LOC_CG_PUMP) {
        uint16_t ev = cg ? GC_OBJ_CG_VIAL : GC_OBJ_G_VIAL;
        uint32_t n = osrs_obj_inv_count(&a->inv, ev);
        if (n == 0) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
        osrs_obj_inv_del(&a->inv, ev, n);
        uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, GC_G_PLANE);
        world_boss_loot_drop_at(w, agent, GC_OBJ_G_WATER_VIAL, n, tile, 1);
    } else if (cid == GC_LOC_G_TOOLS || cid == GC_LOC_CG_TOOLS) {
        uint16_t tools[5] = {
            cg ? GC_OBJ_CG_SCEPTRE : GC_OBJ_G_SCEPTRE,
            cg ? GC_OBJ_CG_AXE : GC_OBJ_G_AXE,
            cg ? GC_OBJ_CG_PICKAXE : GC_OBJ_G_PICKAXE,
            cg ? GC_OBJ_CG_HARPOON : GC_OBJ_G_HARPOON,
            GC_OBJ_G_PESTLE,
        };
        for (int k = 0; k < 5; k++)
            if (!gc_inv_or_worn_has(a, tools[k])) osrs_obj_inv_add(&a->inv, tools[k], 1);
    } else if (cid == GC_LOC_G_EXIT || cid == GC_LOC_CG_EXIT) {
        gc_gauntlet_finish(w, agent, 0);
    } else if (cid == GC_LOC_G_BARRIER || cid == GC_LOC_CG_BARRIER) {
        if (!inst->gauntlet.started) gc_hunllef_start_boss(w, agent, inst);
        else gc_gauntlet_finish(w, agent, 0);
    } else if (cid == GC_LOC_G_NODE1 || cid == GC_LOC_G_NODE2 || cid == GC_LOC_CG_NODE1 || cid == GC_LOC_CG_NODE2) {
        int ox = gc_gauntlet_ox(inst->mode);
        int lx = (int)osrs_world_tile_x(t->tile), ly = (int)osrs_world_tile_y(t->tile);
        int cur_rx = (a->p.x - ox) / 16, cur_ry = (a->p.y - GC_G_OY) / 16;
        int nrx = cur_rx, nry = cur_ry;
        int modx = (lx - ox) & 15, mody = (ly - GC_G_OY) & 15;
        if (modx <= 1) nrx = cur_rx - 1;
        else if (modx >= 14) nrx = cur_rx + 1;
        else if (mody <= 1) nry = cur_ry - 1;
        else if (mody >= 14) nry = cur_ry + 1;
        if (nrx >= 0 && nrx < 4 && nry >= 0 && nry < 4 && !(nrx == GC_G_BOSS_RX && nry == GC_G_BOSS_RY)) {
            gc_gauntlet_discover_room(w, agent, inst, nrx, nry);
            int dest_x = ox + nrx * 16 + 7, dest_y = GC_G_OY + nry * 16 + 7;
            if (!gc_tile_walkable(w, inst, dest_x, dest_y, 1, GC_G_PLANE))
                gc_gauntlet_room_walkable_tile(w, inst, nrx, nry, 1, 0, &dest_x, &dest_y);
            world_agent_place(w, agent, (uint32_t)dest_x, (uint32_t)dest_y, GC_G_PLANE);
        }
    }
}

__attribute__((cold, noinline)) static void world_gc_agent_logout(World* w, uint32_t agent) {
    WorldGauntletColo* gc = w->gauntlet_colo;
    if (!gc || agent >= gc->agent_cap) return;
    WorldGcInst* inst = &gc->inst[agent];
    if (inst->mode == GC_MODE_COLO) gc_colo_finish(w, agent, 0);
    else if (inst->mode == GC_MODE_GAUNTLET || inst->mode == GC_MODE_CG) gc_gauntlet_finish(w, agent, 0);
    uint32_t waves = inst->colo_waves;
    memset(inst, 0, sizeof(*inst));
    inst->colo_waves = waves;
    inst->sol.boss_slot = GC_NO_SLOT;
    inst->gauntlet.boss_slot = GC_NO_SLOT;
}

#endif
