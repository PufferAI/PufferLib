#ifndef OSRS_COLOSSEUM_CORE_H
#define OSRS_COLOSSEUM_CORE_H

#include <stdint.h>
#include <stdlib.h>
#include "ocean/osrs/osrs_types.h"

/*
 * Canonical Fortis Colosseum constants, wave tables, modifier rules, and
 * mob / Sol Heredit stateless helpers shared by both encounter_colosseum
 * (standalone RL encounter) and world_boss_gauntlet_colo.h (world instance).
 * Pure C11 header with zero world dependencies and no static mutable state.
 */

/* ---- Arena geometry & wave timing ---- */

#define COLO_CORE_SCENE_ORIGIN_X         1808
#define COLO_CORE_SCENE_ORIGIN_Y         3090
#define COLO_CORE_ARENA_MIN_X            0
#define COLO_CORE_ARENA_MAX_X            33
#define COLO_CORE_ARENA_MIN_Y            0
#define COLO_CORE_ARENA_MAX_Y            33
#define COLO_CORE_ARENA_WIDTH            (COLO_CORE_ARENA_MAX_X - COLO_CORE_ARENA_MIN_X + 1)
#define COLO_CORE_ARENA_HEIGHT           (COLO_CORE_ARENA_MAX_Y - COLO_CORE_ARENA_MIN_Y + 1)

#define COLO_CORE_PLAYER_START_X         7
#define COLO_CORE_PLAYER_START_Y         18

#define COLO_CORE_BOSS_ARENA_MIN_X       9
#define COLO_CORE_BOSS_ARENA_MIN_Y       9
#define COLO_CORE_BOSS_ARENA_MAX_X       24
#define COLO_CORE_BOSS_ARENA_MAX_Y       24
#define COLO_CORE_BOSS_ARENA_SIZE        (COLO_CORE_BOSS_ARENA_MAX_X - COLO_CORE_BOSS_ARENA_MIN_X + 1)

#define COLO_CORE_BOSS_PLAYER_START_X    16
#define COLO_CORE_BOSS_PLAYER_START_Y    10
#define COLO_CORE_SOL_SPAWN_X            16
#define COLO_CORE_SOL_SPAWN_Y            19

#define COLO_CORE_NUM_WAVES              12
#define COLO_CORE_WAVE_BOSS              (COLO_CORE_NUM_WAVES - 1)
#define COLO_CORE_WAVE_SPAWN_DELAY_TICKS 5
#define COLO_CORE_BOSS_SPAWN_DELAY_TICKS 11
#define COLO_CORE_REINFORCEMENT_TICKS    66

#define COLO_CORE_NUM_PILLARS            4
#define COLO_CORE_PILLAR_SIZE            3
static const int COLO_CORE_PILLARS[COLO_CORE_NUM_PILLARS][2] = {
    { 8, 8 }, { 23, 8 }, { 8, 23 }, { 23, 23 },
};

#define COLO_CORE_NUM_SPAWN_ANCHORS      13
#define COLO_CORE_SPAWN_ZONE_SIZE        3
static const int COLO_CORE_SPAWN_ANCHORS[COLO_CORE_NUM_SPAWN_ANCHORS][2] = {
    { 3, 14 }, { 9, 16 }, { 3, 19 }, { 13, 19 }, { 16, 20 }, { 19, 19 }, { 17, 24 },
    { 13, 13 }, { 19, 13 }, { 16, 9 }, { 24, 17 }, { 28, 19 }, { 28, 14 },
};

static inline int colo_core_wave_entry_delay_ticks(int target_wave_0idx) {
    return target_wave_0idx == COLO_CORE_WAVE_BOSS
        ? COLO_CORE_BOSS_SPAWN_DELAY_TICKS
        : COLO_CORE_WAVE_SPAWN_DELAY_TICKS;
}

/* ---- Canonical NPC types & wave definitions ---- */

typedef enum {
    COLO_CORE_NPC_BERSERKER = 0,
    COLO_CORE_NPC_ARCHER,
    COLO_CORE_NPC_SEER,
    COLO_CORE_NPC_SERPENT_SHAMAN,
    COLO_CORE_NPC_JAGUAR_WARRIOR,
    COLO_CORE_NPC_JAVELIN_COLOSSUS,
    COLO_CORE_NPC_SHOCKWAVE_COLOSSUS,
    COLO_CORE_NPC_MINOTAUR,
    COLO_CORE_NPC_MANTICORE,
    COLO_CORE_NPC_SOL_HEREDIT,
    COLO_CORE_NPC_HEALING_TOTEM,
    COLO_CORE_NPC_BEE_SWARM,
    COLO_CORE_NUM_NPC_TYPES
} ColoCoreNpcType;

static const int COLO_CORE_NPC_DEF_IDS[COLO_CORE_NUM_NPC_TYPES] = {
    12816, /* Fremennik berserker */
    12814, /* Fremennik archer */
    12815, /* Fremennik seer */
    12811, /* Serpent shaman */
    12810, /* Jaguar warrior */
    12817, /* Javelin Colossus */
    12819, /* Shockwave Colossus */
    12812, /* Minotaur */
    12818, /* Manticore */
    12821, /* Sol Heredit */
    12825, /* Healing totem */
    12823, /* Bee swarm */
};

#define COLO_CORE_MAX_NPCS_PER_WAVE      10
#define COLO_CORE_MAX_REINFORCE_PER_WAVE 2

typedef struct {
    uint8_t types[COLO_CORE_MAX_NPCS_PER_WAVE];
    int count;
    uint8_t reinforce[COLO_CORE_MAX_REINFORCE_PER_WAVE];
    int reinforce_count;
} ColoCoreWaveDef;

static const ColoCoreWaveDef COLO_CORE_WAVES[COLO_CORE_NUM_WAVES] = {
    /* Wave 1 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_SERPENT_SHAMAN }, 4, { COLO_CORE_NPC_JAGUAR_WARRIOR }, 1 },
    /* Wave 2 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_SERPENT_SHAMAN, COLO_CORE_NPC_JAVELIN_COLOSSUS }, 5, { COLO_CORE_NPC_JAGUAR_WARRIOR }, 1 },
    /* Wave 3 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_SERPENT_SHAMAN, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_JAVELIN_COLOSSUS }, 6, { COLO_CORE_NPC_JAGUAR_WARRIOR }, 1 },
    /* Wave 4 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_SERPENT_SHAMAN, COLO_CORE_NPC_MANTICORE }, 5, { COLO_CORE_NPC_JAGUAR_WARRIOR, COLO_CORE_NPC_SERPENT_SHAMAN }, 2 },
    /* Wave 5 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_SERPENT_SHAMAN, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_MANTICORE }, 6, { COLO_CORE_NPC_JAGUAR_WARRIOR, COLO_CORE_NPC_SERPENT_SHAMAN }, 2 },
    /* Wave 6 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_SERPENT_SHAMAN, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_MANTICORE }, 7, { COLO_CORE_NPC_JAGUAR_WARRIOR, COLO_CORE_NPC_SERPENT_SHAMAN }, 2 },
    /* Wave 7 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_MANTICORE, COLO_CORE_NPC_SHOCKWAVE_COLOSSUS }, 6, { COLO_CORE_NPC_MINOTAUR }, 1 },
    /* Wave 8 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_MANTICORE, COLO_CORE_NPC_SHOCKWAVE_COLOSSUS }, 7, { COLO_CORE_NPC_MINOTAUR }, 1 },
    /* Wave 9 */  { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_MANTICORE, COLO_CORE_NPC_MANTICORE }, 6, { COLO_CORE_NPC_MINOTAUR }, 1 },
    /* Wave 10 */ { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_MANTICORE, COLO_CORE_NPC_MANTICORE }, 7, { COLO_CORE_NPC_MINOTAUR, COLO_CORE_NPC_SERPENT_SHAMAN }, 2 },
    /* Wave 11 */ { { COLO_CORE_NPC_BERSERKER, COLO_CORE_NPC_ARCHER, COLO_CORE_NPC_SEER, COLO_CORE_NPC_JAVELIN_COLOSSUS, COLO_CORE_NPC_MANTICORE, COLO_CORE_NPC_MANTICORE, COLO_CORE_NPC_SHOCKWAVE_COLOSSUS }, 7, { COLO_CORE_NPC_MINOTAUR, COLO_CORE_NPC_SERPENT_SHAMAN }, 2 },
    /* Wave 12 */ { { COLO_CORE_NPC_SOL_HEREDIT }, 1, { 0 }, 0 },
};

/* ---- Fremennik Warband rules ---- */

#define COLO_CORE_WARBAND_BOX_MIN_X      12
#define COLO_CORE_WARBAND_BOX_MIN_Y      15
#define COLO_CORE_WARBAND_BOX_MAX_X      18
#define COLO_CORE_WARBAND_BOX_MAX_Y      21
#define COLO_CORE_WARBAND_CYCLE_TICKS    6
#define COLO_CORE_WARBAND_SPEED          2

static inline int colo_core_type_is_warbander(int npc_type) {
    return npc_type == COLO_CORE_NPC_BERSERKER ||
           npc_type == COLO_CORE_NPC_ARCHER ||
           npc_type == COLO_CORE_NPC_SEER;
}

/* Canonical 6-tick warband cycle offsets (Berserker=+1, Seer=+2, Archer=+3 mod 6). */
static inline int colo_core_warband_window_offset(int npc_type) {
    switch (npc_type) {
        case COLO_CORE_NPC_BERSERKER: return 1;
        case COLO_CORE_NPC_SEER:      return 2;
        case COLO_CORE_NPC_ARCHER:    return 3;
        default:                      return -1;
    }
}

static inline int colo_core_warband_wait_ticks(int npc_type, int cycle_phase) {
    int offset = colo_core_warband_window_offset(npc_type);
    if (offset < 0) abort();
    int p = cycle_phase % COLO_CORE_WARBAND_CYCLE_TICKS;
    if (p < 0) p += COLO_CORE_WARBAND_CYCLE_TICKS;
    return (offset - p + COLO_CORE_WARBAND_CYCLE_TICKS) % COLO_CORE_WARBAND_CYCLE_TICKS;
}

/* Combat triangle weakness that guarantees a max hit against the Fremennik Warband. */
static inline AttackStyle colo_core_npc_weakness_style(int npc_type) {
    switch (npc_type) {
        case COLO_CORE_NPC_BERSERKER: return ATTACK_STYLE_MAGIC;
        case COLO_CORE_NPC_ARCHER:    return ATTACK_STYLE_MELEE;
        case COLO_CORE_NPC_SEER:      return ATTACK_STYLE_RANGED;
        default:                      return ATTACK_STYLE_NONE;
    }
}

static inline int colo_core_warband_is_weakness(int npc_type, AttackStyle player_style) {
    AttackStyle weak = colo_core_npc_weakness_style(npc_type);
    return weak != ATTACK_STYLE_NONE && weak == player_style;
}

/* ---- Jaguar Warrior rules ---- */

#define COLO_CORE_JAGUAR_HITS            3
#define COLO_CORE_JAGUAR_SELF_HEAL       0

/* ---- Manticore rules ---- */

#define COLO_CORE_MANTICORE_ORB_COUNT          3
#define COLO_CORE_MANTICORE_MAX_HIT_RANGED     36
#define COLO_CORE_MANTICORE_MAX_HIT_MAGIC      31
#define COLO_CORE_MANTICORE_MAX_HIT_MELEE      31
#define COLO_CORE_MANTICORE_STAGGER_TICKS      5
#define COLO_CORE_MANTICORE_ACTIVATION_TICKS   7
#define COLO_CORE_MANTICORE_CHARGE_TICKS       10
#define COLO_CORE_MANTICORE_ARM_ANIMATION_TICKS 3
#define COLO_CORE_MANTICORE_ORB_HIT_DELAY      1
#define COLO_CORE_MANTICORE_ATTACK_SPEED       10
#define COLO_CORE_MANTICORE_PRAYER_ON_THROW    1
#define COLO_CORE_MANTICORE_DOUBLE_ORB_TIER    1
#define COLO_CORE_MANTICORE_VENOM_TIER         2
#define COLO_CORE_MANTICORE_SHUFFLE_TIER       3

static inline int colo_core_manticore_orbs_per_tick(int mantimayhem_tier) {
    return mantimayhem_tier >= COLO_CORE_MANTICORE_DOUBLE_ORB_TIER ? 2 : 1;
}

static inline int colo_core_manticore_orb_max_hit(AttackStyle style) {
    if (style == ATTACK_STYLE_RANGED) return COLO_CORE_MANTICORE_MAX_HIT_RANGED;
    if (style == ATTACK_STYLE_MAGIC)  return COLO_CORE_MANTICORE_MAX_HIT_MAGIC;
    return COLO_CORE_MANTICORE_MAX_HIT_MELEE;
}

/* Peer stagger delay applied when another Manticore begins firing a volley. */
static inline int colo_core_manticore_stagger_ticks(int is_initial_ready) {
    return is_initial_ready
        ? COLO_CORE_MANTICORE_STAGGER_TICKS
        : (COLO_CORE_MANTICORE_STAGGER_TICKS + 1);
}

static inline void colo_core_manticore_default_pattern(int magic_first, AttackStyle out[3]) {
    if (magic_first) {
        out[0] = ATTACK_STYLE_MAGIC;
        out[1] = ATTACK_STYLE_RANGED;
    } else {
        out[0] = ATTACK_STYLE_RANGED;
        out[1] = ATTACK_STYLE_MAGIC;
    }
    out[2] = ATTACK_STYLE_MELEE;
}

/* ---- Minotaur healing rules ---- */

#define COLO_CORE_MINOTAUR_HEAL_RANGE          7

/* Targets lowest-HP non-Minotaur ally below 75% HP with LoS and heals it to full HP. */
static inline int colo_core_minotaur_should_heal(int hp, int max_hp) {
    return max_hp > 0 && hp > 0 && hp * 4 < max_hp * 3;
}

static inline int colo_core_minotaur_is_lower_hp_ratio(
    int hp_a, int max_hp_a, int hp_b, int max_hp_b
) {
    return (int64_t)hp_a * (int64_t)max_hp_b < (int64_t)hp_b * (int64_t)max_hp_a;
}

/* ---- Javelin Colossus Skyfall rules ---- */

#define COLO_CORE_SKYFALL_EVERY                5
#define COLO_CORE_SKYFALL_DELAY                6
#define COLO_CORE_SKYFALL_MAX_HIT              40

static inline int colo_core_javelin_is_skyfall(int attack_count) {
    return attack_count > 0 && (attack_count % COLO_CORE_SKYFALL_EVERY) == 0;
}

/* ---- Modifiers: tables & exact rules ---- */

typedef enum {
    COLO_CORE_MOD_BEES = 0,
    COLO_CORE_MOD_BLASPHEMY,
    COLO_CORE_MOD_DOOM,
    COLO_CORE_MOD_DYNAMIC_DUO,
    COLO_CORE_MOD_FRAILTY,
    COLO_CORE_MOD_MANTIMAYHEM,
    COLO_CORE_MOD_MYOPIA,
    COLO_CORE_MOD_REENTRY,
    COLO_CORE_MOD_RED_FLAG,
    COLO_CORE_MOD_RELENTLESS,
    COLO_CORE_MOD_SOLARFLARE,
    COLO_CORE_MOD_QUARTET,
    COLO_CORE_MOD_TOTEMIC,
    COLO_CORE_MOD_VOLATILITY,
    COLO_CORE_NUM_MODIFIERS
} ColoCoreModifier;

#define COLO_CORE_MODIFIER_DRAFT_OPTIONS       3
#define COLO_CORE_RFDD_FIRST_DRAFT_WAVE        6
#define COLO_CORE_DRAFT_UPGRADE_WEIGHT         2

static const uint8_t COLO_CORE_MOD_MAX_TIER[COLO_CORE_NUM_MODIFIERS] = {
    3, /* BEES */
    3, /* BLASPHEMY */
    3, /* DOOM */
    1, /* DYNAMIC_DUO */
    3, /* FRAILTY */
    3, /* MANTIMAYHEM */
    3, /* MYOPIA */
    3, /* REENTRY */
    1, /* RED_FLAG */
    3, /* RELENTLESS */
    3, /* SOLARFLARE */
    1, /* QUARTET */
    1, /* TOTEMIC */
    3, /* VOLATILITY */
};

static const uint8_t COLO_CORE_MOD_PRE_BOSS_ONLY[COLO_CORE_NUM_MODIFIERS] = {
    0, 0, 0, 1,
    0, 1, 0, 1,
    1, 0, 0, 0,
    0, 0,
};

static const int COLO_CORE_FIRST_DRAFT_OPTIONS[COLO_CORE_MODIFIER_DRAFT_OPTIONS] = {
    COLO_CORE_MOD_RELENTLESS,
    COLO_CORE_MOD_BLASPHEMY,
    COLO_CORE_MOD_FRAILTY,
};

static inline int colo_core_mod_eligible(int mod, int current_tier, int next_wave_0idx) {
    if (mod < 0 || mod >= COLO_CORE_NUM_MODIFIERS) return 0;
    if (current_tier >= COLO_CORE_MOD_MAX_TIER[mod]) return 0;
    if (COLO_CORE_MOD_PRE_BOSS_ONLY[mod] && next_wave_0idx >= COLO_CORE_WAVE_BOSS) return 0;
    if ((mod == COLO_CORE_MOD_RED_FLAG || mod == COLO_CORE_MOD_DYNAMIC_DUO) &&
        next_wave_0idx < COLO_CORE_RFDD_FIRST_DRAFT_WAVE) return 0;
    return 1;
}

/* Doom: resets to 0 at every wave start. */
#define COLO_CORE_DOOM_RESET_PER_WAVE          1
static const int COLO_CORE_DOOM_CAP[4] = { 0, 15, 10, 5 };

static inline int colo_core_doom_cap(int tier) {
    return (tier >= 1 && tier <= 3) ? COLO_CORE_DOOM_CAP[tier] : 0;
}

static inline int colo_core_doom_is_lethal(int tier, int stacks) {
    int cap = colo_core_doom_cap(tier);
    return cap > 0 && stacks >= cap;
}

/* Relentless */
static const int COLO_CORE_RELENTLESS_DEF_BYPASS_PCT[4] = { 0, 33, 66, 100 };
static const int COLO_CORE_RELENTLESS_MAX_HIT_BONUS[4]  = { 0, 1, 3, 6 };

static inline int colo_core_relentless_def_level(int def_level, int tier) {
    if (tier < 0 || tier > 3) abort();
    if (tier == 0) return def_level;
    return (def_level * (100 - COLO_CORE_RELENTLESS_DEF_BYPASS_PCT[tier])) / 100;
}

static inline int colo_core_relentless_max_hit_bonus(int tier) {
    if (tier < 0 || tier > 3) abort();
    return COLO_CORE_RELENTLESS_MAX_HIT_BONUS[tier];
}

static inline int colo_core_relentless_forces_hit(int tier) {
    return tier >= 3 ? 1 : 0;
}

/* Blasphemy */
static const int COLO_CORE_BLASPHEMY_DRAIN_PCT[4] = { 0, 20, 40, 60 };

static inline int colo_core_blasphemy_drain(int damage, int tier) {
    if (tier < 0 || tier > 3) abort();
    if (damage <= 0 || tier == 0) return 0;
    return (damage * COLO_CORE_BLASPHEMY_DRAIN_PCT[tier]) / 100;
}

/* Frailty */
static const int COLO_CORE_FRAILTY_HP_CUT_PCT[4] = { 0, 10, 20, 40 };

static inline int colo_core_frailty_max_hp(int base_hp, int tier) {
    if (tier < 0 || tier > 3) abort();
    int max_hp = base_hp - (base_hp * COLO_CORE_FRAILTY_HP_CUT_PCT[tier]) / 100;
    return max_hp < 1 ? 1 : max_hp;
}

/* Myopia */
static const int COLO_CORE_MYOPIA_RANGE_CUT[4] = { 0, 2, 4, 6 };

static inline int colo_core_myopia_range(int base_range, int tier) {
    if (tier < 0 || tier > 3) abort();
    int r = base_range - COLO_CORE_MYOPIA_RANGE_CUT[tier];
    return r < 1 ? 1 : r;
}

/* Reentry: 1/2/3 pools by tier; tier >= 2 persists across waves. */
#define COLO_CORE_REENTRY_PERMANENT_TIER       2
#define COLO_CORE_REENTRY_MOLTEN_MAX_HIT       15
#define COLO_CORE_REENTRY_MOLTEN_BURN_INTERVAL 2

static const int COLO_CORE_REENTRY_EXTRA_OFFSETS[2][2] = {
    { -1, -1 }, /* T2+: SW */
    { -1,  0 }, /* T3:  W */
};

static inline int colo_core_reentry_pool_count(int tier) {
    if (tier <= 0) return 0;
    return tier >= 3 ? 3 : tier;
}

static inline int colo_core_reentry_pools_permanent(int tier) {
    return tier >= COLO_CORE_REENTRY_PERMANENT_TIER ? 1 : 0;
}

/* Volatility: flat 25 dmg, footprint reach 1/2/2 for T1/T2/T3, drops pool at tier >= 3 only. */
#define COLO_CORE_VOLATILITY_DMG               25
#define COLO_CORE_VOLATILITY_POOL_TIER         3

static inline int colo_core_volatility_reach(int tier) {
    if (tier <= 0) return 0;
    return tier >= 2 ? 2 : 1;
}

static inline int colo_core_volatility_drops_pool(int tier) {
    return tier >= COLO_CORE_VOLATILITY_POOL_TIER ? 1 : 0;
}

static inline int colo_core_volatility_tile_in_blast(
    int npc_x, int npc_y, int npc_size, int tier, int tile_x, int tile_y
) {
    int reach = colo_core_volatility_reach(tier);
    if (reach <= 0) return 0;
    return tile_x >= npc_x - reach && tile_x < npc_x + npc_size + reach &&
           tile_y >= npc_y - reach && tile_y < npc_y + npc_size + reach;
}

/* Totemic: triggers on any non-hazard mob <= 50% HP, 200t respawn, Sol 200t extra spawns. */
#define COLO_CORE_TOTEM_HEAL_PCT               30
#define COLO_CORE_TOTEM_HEAL_INTERVAL          7
#define COLO_CORE_TOTEM_SPAWN_HEAL_DELAY       5
#define COLO_CORE_TOTEM_PROJECTILE_TICKS       2
#define COLO_CORE_TOTEM_RESPAWN_TICKS          200
#define COLO_CORE_TOTEM_SOL_HEAL               75
#define COLO_CORE_TOTEM_SOL_EXTRA_INTERVAL     200

static inline int colo_core_totemic_should_trigger(int hp, int max_hp) {
    return max_hp > 0 && hp > 0 && hp * 2 <= max_hp;
}

static inline int colo_core_totem_heal_amount(int is_sol, int owner_max_hp) {
    return is_sol
        ? COLO_CORE_TOTEM_SOL_HEAL
        : (owner_max_hp * COLO_CORE_TOTEM_HEAL_PCT) / 100;
}

/* Solarflare: active on all waves including Wave 12; T3 disables overhead prayers on contact. */
#define COLO_CORE_SOLARFLARE_ACTIVE_ON_BOSS    1
#define COLO_CORE_SOLARFLARE_RING_STEPS        16
#define COLO_CORE_SOLARFLARE_MOVE_INTERVAL     2
#define COLO_CORE_SOLARFLARE_MOVE_INTERVAL_T3  1
#define COLO_CORE_SOLARFLARE_CORNER_PAUSE      7
#define COLO_CORE_SOLARFLARE_CORNER_PAUSE_T3   2
#define COLO_CORE_SOLARFLARE_MAX_HIT_T1        12
#define COLO_CORE_SOLARFLARE_MAX_HIT_T2        18
#define COLO_CORE_SOLARFLARE_MAX_HIT_T3        24
#define COLO_CORE_SOLARFLARE_DISABLE_PRAYER_TIER 3

static const int COLO_CORE_SOLARFLARE_MAX_HIT[4] = {
    0,
    COLO_CORE_SOLARFLARE_MAX_HIT_T1,
    COLO_CORE_SOLARFLARE_MAX_HIT_T2,
    COLO_CORE_SOLARFLARE_MAX_HIT_T3,
};

static inline int colo_core_solarflare_max_hit(int tier) {
    if (tier >= 3) return COLO_CORE_SOLARFLARE_MAX_HIT_T3;
    if (tier == 2) return COLO_CORE_SOLARFLARE_MAX_HIT_T2;
    if (tier == 1) return COLO_CORE_SOLARFLARE_MAX_HIT_T1;
    return 0;
}

static inline int colo_core_solarflare_disables_prayer(int tier) {
    return tier >= COLO_CORE_SOLARFLARE_DISABLE_PRAYER_TIER ? 1 : 0;
}

static inline int colo_core_solarflare_move_interval(int tier) {
    return tier >= 3
        ? COLO_CORE_SOLARFLARE_MOVE_INTERVAL_T3
        : COLO_CORE_SOLARFLARE_MOVE_INTERVAL;
}

static inline int colo_core_solarflare_corner_pause(int tier) {
    if (tier == 1) return COLO_CORE_SOLARFLARE_CORNER_PAUSE;
    if (tier >= 3) return COLO_CORE_SOLARFLARE_CORNER_PAUSE_T3;
    return 0;
}

static inline int colo_core_solarflare_step_is_corner(int step) {
    return (step & 3) == 0;
}

static inline void colo_core_solarflare_ring_tile(
    int pillar_x, int pillar_y, int step, int* out_x, int* out_y
) {
    if (step < 4) {
        *out_x = pillar_x - 1 + step;
        *out_y = pillar_y - 1;
    } else if (step < 8) {
        *out_x = pillar_x + COLO_CORE_PILLAR_SIZE;
        *out_y = pillar_y - 1 + (step - 4);
    } else if (step < 12) {
        *out_x = pillar_x + COLO_CORE_PILLAR_SIZE - (step - 8);
        *out_y = pillar_y + COLO_CORE_PILLAR_SIZE;
    } else {
        *out_x = pillar_x - 1;
        *out_y = pillar_y + COLO_CORE_PILLAR_SIZE - (step - 12);
    }
}

/* Arena-local Solarflare orb tile for pillar_index (0..3) and ring step (0..15).
   For world-space coordinates, add COLO_CORE_SCENE_ORIGIN_X/Y to the outputs (or
   pass world-space boss_min/max and add origin only when !is_boss_wave). */
static inline void colo_core_solarflare_tile(
    int is_boss_wave,
    int boss_min_x, int boss_min_y,
    int boss_max_x, int boss_max_y,
    int pillar_index, int step,
    int* out_x, int* out_y
) {
    int px, py;
    if (is_boss_wave) {
        px = (pillar_index & 1) ? boss_max_x - 5 : boss_min_x + 3;
        py = (pillar_index & 2) ? boss_max_y - 5 : boss_min_y + 3;
    } else {
        px = COLO_CORE_PILLARS[pillar_index][0];
        py = COLO_CORE_PILLARS[pillar_index][1];
    }
    colo_core_solarflare_ring_tile(px, py, step, out_x, out_y);
}

/* Bees, Venom, Poison */
#define COLO_CORE_MAX_BEE_SWARMS               3
#define COLO_CORE_BEE_MOVE_INTERVAL            12
#define COLO_CORE_BEE_MIN_DAMAGE               15
#define COLO_CORE_BEE_MAX_DAMAGE               20
#define COLO_CORE_BEE_RESPAWN_TICKS            50

#define COLO_CORE_VENOM_START                  6
#define COLO_CORE_VENOM_STEP                   2
#define COLO_CORE_VENOM_CAP                    20
#define COLO_CORE_VENOM_INTERVAL               30

#define COLO_CORE_POISON_BEE_CONTACT_SEVERITY  5
#define COLO_CORE_POISON_INTERVAL              30

/* ---- Sol Heredit rules ---- */

typedef enum {
    COLO_CORE_SOL_AOE_NONE = 0,
    COLO_CORE_SOL_AOE_SPEAR1,
    COLO_CORE_SOL_AOE_SPEAR2,
    COLO_CORE_SOL_AOE_SHIELD1,
    COLO_CORE_SOL_AOE_SHIELD2,
} ColoCoreSolAoe;

typedef enum {
    COLO_CORE_SOL_ATTACK_NONE = 0,
    COLO_CORE_SOL_ATTACK_SPEAR,
    COLO_CORE_SOL_ATTACK_SHIELD,
    COLO_CORE_SOL_ATTACK_TRIPLE,
    COLO_CORE_SOL_ATTACK_GRAPPLE,
} ColoCoreSolAttack;

typedef enum {
    COLO_CORE_GRAPPLE_BODY = 0,
    COLO_CORE_GRAPPLE_BACK,
    COLO_CORE_GRAPPLE_HANDS,
    COLO_CORE_GRAPPLE_LEGS,
    COLO_CORE_GRAPPLE_FEET,
    COLO_CORE_NUM_GRAPPLE_SLOTS
} ColoCoreGrappleSlot;

typedef enum {
    COLO_CORE_GRAPPLE_OUTCOME_NONE = 0,
    COLO_CORE_GRAPPLE_OUTCOME_DEFENDED,
    COLO_CORE_GRAPPLE_OUTCOME_PERFECT,
    COLO_CORE_GRAPPLE_OUTCOME_FAILED,
} ColoCoreGrappleOutcome;

#define COLO_CORE_SOL_HP_MAX                   1500
#define COLO_CORE_SOL_NUM_PHASES               6
#define COLO_CORE_SOL_PARRY_HITS               3
#define COLO_CORE_SOL_PRAYER_HISTORY           8
#define COLO_CORE_SOL_MAX_CRYSTALS             4

#define COLO_CORE_SOL_SPEAR_DELAY              7
#define COLO_CORE_SOL_SPEAR_DELAY_FAST         6
#define COLO_CORE_SOL_SHIELD_DELAY             6
#define COLO_CORE_SOL_SHIELD_DELAY_FAST        5
#define COLO_CORE_SOL_TRIPLE_DELAY             12
#define COLO_CORE_SOL_TRIPLE_DELAY_MID         11
#define COLO_CORE_SOL_GRAPPLE_DELAY            7
#define COLO_CORE_SOL_SPECIAL_COOLDOWN         2

#define COLO_CORE_SOL_SPEAR_FREEZE             6
#define COLO_CORE_SOL_SHIELD_FREEZE            4
#define COLO_CORE_SOL_GRAPPLE_FREEZE           5
#define COLO_CORE_SOL_TRANSITION_FREEZE        5

#define COLO_CORE_SOL_SLAM_MIN_HIT             20
#define COLO_CORE_SOL_SLAM_RAND                25

#define COLO_CORE_SOL_AOE_DAMAGE_AGE           2
#define COLO_CORE_SOL_AOE_LIFETIME             3

#define COLO_CORE_SOL_SPEAR_LINE_LEN           7
#define COLO_CORE_SOL_SHIELD1_RING             4
#define COLO_CORE_SOL_SHIELD2_RING             5

#define COLO_CORE_SOL_GRAPPLE_WINDOW           4
#define COLO_CORE_SOL_PERFECT_MAX_TICKS        5

#define COLO_CORE_SOL_TP_HIT_GAP               3
#define COLO_CORE_SOL_TP_HIT3_GAP_LOW          4

#define COLO_CORE_SOL_CRYSTAL_MOVE_TICKS_SPAWN 4
#define COLO_CORE_SOL_CRYSTAL_MOVE_TICKS       2
#define COLO_CORE_SOL_CRYSTAL_COOLDOWN_MIN     25
#define COLO_CORE_SOL_CRYSTAL_COOLDOWN_RAND    10
#define COLO_CORE_SOL_CRYSTAL_COOLDOWN_ENRAGE  12
#define COLO_CORE_SOL_LASER_FREEZE             9
#define COLO_CORE_SOL_LASER_BEAM_SHOW_MAX      6
#define COLO_CORE_SOL_LASER_BEAM_SHOW_MIN      2
#define COLO_CORE_SOL_LASER_DAMAGE_FREEZE      3
#define COLO_CORE_SOL_LASER_MIN_HIT            60
#define COLO_CORE_SOL_LASER_RAND               16

#define COLO_CORE_SOL_BEAM_COUNT               6
#define COLO_CORE_SOL_BEAM_TO_POOL_TICKS       3
#define COLO_CORE_SOL_BEAM_SPREAD              4
#define COLO_CORE_SOL_ENRAGE_OPEN_POOLS        5
#define COLO_CORE_SOL_ENRAGE_POOL_SPREAD       4
#define COLO_CORE_SOL_MOLTEN_INTERVAL          3

#define COLO_CORE_MOLTEN_SAND_MIN_HIT          6
#define COLO_CORE_MOLTEN_SAND_RAND             3

static const int COLO_CORE_SOL_PARRY_LOOKBACK[COLO_CORE_SOL_PARRY_HITS] = { 3, 2, 2 };
static const int COLO_CORE_SOL_PARRY_DMG_SHORT[COLO_CORE_SOL_PARRY_HITS] = { 15, 25, 35 };
static const int COLO_CORE_SOL_PARRY_DMG_LONG[COLO_CORE_SOL_PARRY_HITS]  = { 15, 30, 45 };

static inline int colo_core_sol_phase_for_hp(int hp) {
    int max = COLO_CORE_SOL_HP_MAX;
    if (hp > (max * 90) / 100) return 0;
    if (hp > (max * 75) / 100) return 1;
    if (hp > (max * 50) / 100) return 2;
    if (hp > (max * 25) / 100) return 3;
    if (hp > (max * 10) / 100) return 4;
    return 5;
}

static inline int colo_core_sol_attack_delay(int kind, int phase) {
    switch (kind) {
        case COLO_CORE_SOL_ATTACK_SPEAR:
            return phase < 2 ? COLO_CORE_SOL_SPEAR_DELAY : COLO_CORE_SOL_SPEAR_DELAY_FAST;
        case COLO_CORE_SOL_ATTACK_SHIELD:
            return phase < 2 ? COLO_CORE_SOL_SHIELD_DELAY : COLO_CORE_SOL_SHIELD_DELAY_FAST;
        case COLO_CORE_SOL_ATTACK_TRIPLE:
            return phase == 2 ? COLO_CORE_SOL_TRIPLE_DELAY_MID : COLO_CORE_SOL_TRIPLE_DELAY;
        case COLO_CORE_SOL_ATTACK_GRAPPLE:
            return COLO_CORE_SOL_GRAPPLE_DELAY;
        default:
            abort();
    }
}

static inline int colo_core_sol_attack_freeze(int kind, int phase) {
    switch (kind) {
        case COLO_CORE_SOL_ATTACK_SPEAR:   return COLO_CORE_SOL_SPEAR_FREEZE;
        case COLO_CORE_SOL_ATTACK_SHIELD:  return COLO_CORE_SOL_SHIELD_FREEZE;
        case COLO_CORE_SOL_ATTACK_GRAPPLE: return COLO_CORE_SOL_GRAPPLE_FREEZE;
        case COLO_CORE_SOL_ATTACK_TRIPLE:
            return 2 * COLO_CORE_SOL_TP_HIT_GAP +
                   (phase >= 3 ? COLO_CORE_SOL_TP_HIT3_GAP_LOW : COLO_CORE_SOL_TP_HIT_GAP);
        default:
            abort();
    }
}

static inline void colo_core_sol_aoe_direction(
    int px, int py, int anchor_x, int anchor_y, int* dx, int* dy
) {
    int closest_x = px, closest_y = py;
    if (closest_x < anchor_x) closest_x = anchor_x;
    if (closest_x > anchor_x + 4) closest_x = anchor_x + 4;
    if (closest_y < anchor_y) closest_y = anchor_y;
    if (closest_y > anchor_y + 4) closest_y = anchor_y + 4;
    int ox = px - closest_x;
    int oy = py - closest_y;
    *dx = ox > 0 ? 1 : ox < 0 ? -1 : 0;
    *dy = oy > 0 ? 1 : oy < 0 ? -1 : 0;
    if (*dx == 0 && *dy == 0) {
        *dx = -1;
        *dy = -1;
    }
}

static inline int colo_core_sol_aoe_tile_is_hazard(
    int aoe_attack,
    int aoe_x, int aoe_y,
    int aoe_dir_x, int aoe_dir_y,
    int x, int y
) {
    int cx = aoe_x + 2, cy = aoe_y + 2;

    if (aoe_attack == COLO_CORE_SOL_AOE_SHIELD1 ||
        aoe_attack == COLO_CORE_SOL_AOE_SHIELD2) {
        int dx = abs(x - cx), dy = abs(y - cy);
        int cheb = dx > dy ? dx : dy;
        int ring = aoe_attack == COLO_CORE_SOL_AOE_SHIELD1
            ? COLO_CORE_SOL_SHIELD1_RING
            : COLO_CORE_SOL_SHIELD2_RING;
        return cheb != ring;
    }
    if (aoe_attack != COLO_CORE_SOL_AOE_SPEAR1 &&
        aoe_attack != COLO_CORE_SOL_AOE_SPEAR2) {
        return 0;
    }

    int dx, dy;
    if (aoe_dir_x != 0 || aoe_dir_y != 0) {
        dx = aoe_dir_x;
        dy = aoe_dir_y;
    } else {
        colo_core_sol_aoe_direction(x, y, aoe_x, aoe_y, &dx, &dy);
    }

    if (dx != 0 && dy != 0) {
        int u = (x - (cx + 2 * dx)) * dx;
        int v = (y - (cy + 2 * dy)) * dy;
        if (aoe_attack == COLO_CORE_SOL_AOE_SPEAR1) {
            if (abs(x - cx) <= 2 && abs(y - cy) <= 2) return 1;
            if (u == v - 1 && v >= 1 && v <= 1 + COLO_CORE_SOL_SPEAR_LINE_LEN) return 1;
            if (v == u - 1 && u >= 1 && u <= 1 + COLO_CORE_SOL_SPEAR_LINE_LEN) return 1;
            return 0;
        }
        if (abs(x - cx) <= 3 && abs(y - cy) <= 3) return 1;
        if (u == v && u >= 2 && u <= 2 + COLO_CORE_SOL_SPEAR_LINE_LEN) return 1;
        if (v == u + 3 && u >= -1 && u <= -1 + COLO_CORE_SOL_SPEAR_LINE_LEN) return 1;
        if (u == v + 3 && v >= -1 && v <= -1 + COLO_CORE_SOL_SPEAR_LINE_LEN) return 1;
        return 0;
    }

    int forward = dx != 0 ? (x - cx) * dx : (y - cy) * dy;
    int lateral = dx != 0 ? (y - cy) : (x - cx);
    if (aoe_attack == COLO_CORE_SOL_AOE_SPEAR1) {
        if (lateral >= -2 && lateral <= 2 &&
            forward >= -2 && forward <= 3) return 1;
        if (forward >= 4 && forward <= 4 + COLO_CORE_SOL_SPEAR_LINE_LEN)
            return lateral == -1 || lateral == 1;
        return 0;
    }
    if (lateral >= -3 && lateral <= 3 &&
        forward >= -3 && forward <= 3) return 1;
    if (forward >= 4 && forward <= 4 + COLO_CORE_SOL_SPEAR_LINE_LEN)
        return lateral == -2 || lateral == 0 || lateral == 2;
    return 0;
}

/* Grapple parry requires an explicit unequip transition (worn at start -> unequipped now)
   or an explicit parry action; an initially empty equipment slot NEVER auto-parries. */
static inline int colo_core_sol_grapple_parry_triggered(
    int had_item_at_start, int has_item_now, int explicit_parry_action
) {
    if (explicit_parry_action) return 1;
    return had_item_at_start && !has_item_now;
}

static inline int colo_core_sol_grapple_parry_outcome(int grapple_timer) {
    return grapple_timer <= 1
        ? COLO_CORE_GRAPPLE_OUTCOME_PERFECT
        : COLO_CORE_GRAPPLE_OUTCOME_DEFENDED;
}

#endif /* OSRS_COLOSSEUM_CORE_H */
