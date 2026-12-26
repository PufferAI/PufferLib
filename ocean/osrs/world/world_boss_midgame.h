#ifndef OSRS_WORLD_BOSS_MIDGAME_H
#define OSRS_WORLD_BOSS_MIDGAME_H

/* Midgame & Modern PvM Bosses Pack: Scurrius (solo/group), Obor, Bryophyta, Skotizo,
   Phantom Muspah, Amoxliatl, Demonic Gorillas, and Tormented Demons.
   Lazily allocated on w->midgame_boss on first entry/interaction; zero overhead when NULL. */

enum {
    MIDGAME_MAX_NPCS = 255,
    MIDGAME_MAX_SOLO = 16,
    MIDGAME_NO_SLOT = 0xFF,
    MIDGAME_RNG_BASE = 0x10C00,
    MIDGAME_SPELL_LESSER_CORRUPTION = 0xFF01,
    MIDGAME_SPELL_GREATER_CORRUPTION = 0xFF02,
    MIDGAME_BUTTON_CORRUPTION = 9500,
    MIDGAME_OBJ_BLOOD_RUNE = 565,
    MIDGAME_OBJ_SOUL_RUNE = 566,
    MIDGAME_MUSPAH_SPIKE_MAX = 32,
    MIDGAME_MUSPAH_HSPIKE_LIFE = 34,
    MIDGAME_MUSPAH_BLAST_DELAY = 11,
    MIDGAME_MUSPAH_TELE_TICKS = 20,
    MIDGAME_MUSPAH_SHIELD_TRIG_HP = 127,

    /* Rev 241 verified NPC IDs */
    MIDGAME_NPC_SCURRIUS_PUB = 7221,
    MIDGAME_NPC_SCURRIUS_PRIV = 7222,
    MIDGAME_NPC_SCURRIUS_RAT = 7223,

    MIDGAME_NPC_OBOR = 7416,
    MIDGAME_NPC_BRYOPHYTA = 8195,
    MIDGAME_NPC_GROWTHLING = 8194,

    MIDGAME_NPC_SKOTIZO = 7286,
    MIDGAME_NPC_SKOTIZO_SPAWN = 7287,
    MIDGAME_NPC_SKOTIZO_ALTAR_N = 7288,
    MIDGAME_NPC_SKOTIZO_ALTAR_E = 7290,
    MIDGAME_NPC_SKOTIZO_ALTAR_S = 7292,
    MIDGAME_NPC_SKOTIZO_ALTAR_W = 7294,
    MIDGAME_NPC_SKOTIZO_ANKOU = 7296,

    MIDGAME_NPC_MUSPAH_RANGED = 12077,
    MIDGAME_NPC_MUSPAH_MELEE = 12078,
    MIDGAME_NPC_MUSPAH_SHIELD = 12079,
    MIDGAME_NPC_MUSPAH_FINAL = 12080,
    MIDGAME_NPC_MUSPAH_TELEPORT = 12082,

    MIDGAME_NPC_AMOXLIATL = 13685,
    MIDGAME_NPC_AMOX_ICE = 13688,

    MIDGAME_NPC_DG_MELEE = 7144,
    MIDGAME_NPC_DG_RANGED = 7145,
    MIDGAME_NPC_DG_MAGIC = 7146,

    MIDGAME_NPC_TD_SHIELD = 13599,
    MIDGAME_NPC_TD_UNSHIELDED = 13600,

    /* Rev 241 verified LOC cache IDs on world-ld4.bin */
    MIDGAME_LOC_SCURRIUS_BARS = 14203,
    MIDGAME_LOC_SCURRIUS_EXIT = 14204,
    MIDGAME_LOC_SCURRIUS_FOOD_1 = 14205,
    MIDGAME_LOC_SCURRIUS_FOOD_2 = 14206,

    MIDGAME_LOC_OBOR_GATE_R = 29486,
    MIDGAME_LOC_OBOR_GATE_L = 29487,
    MIDGAME_LOC_OBOR_EXIT_R = 29488,
    MIDGAME_LOC_OBOR_EXIT_L = 29489,
    MIDGAME_LOC_OBOR_ROCKS = 29491,

    MIDGAME_LOC_BRYO_GATE = 32534,
    MIDGAME_LOC_BRYO_EXIT = 32535,
    MIDGAME_LOC_BRYO_LOGS = 32536,

    MIDGAME_LOC_SKOTIZO_ALTAR = 28900,
    MIDGAME_LOC_SKOTIZO_PORTAL = 28925,

    MIDGAME_LOC_MUSPAH_ENTRY = 46596,
    MIDGAME_LOC_MUSPAH_EXIT = 46598,
    MIDGAME_LOC_MUSPAH_ESCAPE = 46599,

    MIDGAME_LOC_AMOX_EXIT = 54282,
    MIDGAME_LOC_AMOX_TABLET = 54277,

    MIDGAME_LOC_DG_ROPE = 28687,
    MIDGAME_LOC_TD_HOLE = 53637,

    /* Verified walkable arena bounds (plane 0 on world-ld4.bin) */
    MIDGAME_SCURR_X0 = 3288, MIDGAME_SCURR_X1 = 3307, MIDGAME_SCURR_Y0 = 9859, MIDGAME_SCURR_Y1 = 9876,
    MIDGAME_SCURR_ENTRY_X = 3291, MIDGAME_SCURR_ENTRY_Y = 9867,
    MIDGAME_SCURR_EXIT_X = 3281, MIDGAME_SCURR_EXIT_Y = 9867,
    MIDGAME_SCURR_BOSS_X = 3298, MIDGAME_SCURR_BOSS_Y = 9866,
    MIDGAME_SCURR_PUB_MAX_HP = 1500,
    MIDGAME_SCURR_PRIV_MAX_HP = 500,
    MIDGAME_SCURR_MAX_HP = 500,

    MIDGAME_OBOR_X0 = 3085, MIDGAME_OBOR_X1 = 3100, MIDGAME_OBOR_Y0 = 9797, MIDGAME_OBOR_Y1 = 9816,
    MIDGAME_OBOR_ENTRY_X = 3091, MIDGAME_OBOR_ENTRY_Y = 9804,
    MIDGAME_OBOR_EXIT_X = 3096, MIDGAME_OBOR_EXIT_Y = 9832,
    MIDGAME_OBOR_BOSS_X = 3094, MIDGAME_OBOR_BOSS_Y = 9800,
    MIDGAME_OBOR_MAX_HP = 120,

    MIDGAME_BRYO_X0 = 3212, MIDGAME_BRYO_X1 = 3230, MIDGAME_BRYO_Y0 = 9926, MIDGAME_BRYO_Y1 = 9942,
    MIDGAME_BRYO_ENTRY_X = 3215, MIDGAME_BRYO_ENTRY_Y = 9935,
    MIDGAME_BRYO_EXIT_X = 3174, MIDGAME_BRYO_EXIT_Y = 9900,
    MIDGAME_BRYO_BOSS_X = 3220, MIDGAME_BRYO_BOSS_Y = 9933,
    MIDGAME_BRYO_MAX_HP = 115,

    MIDGAME_SKOT_X0 = 2257, MIDGAME_SKOT_X1 = 2287, MIDGAME_SKOT_Y0 = 5650, MIDGAME_SKOT_Y1 = 5677,
    MIDGAME_SKOT_ENTRY_X = 2272, MIDGAME_SKOT_ENTRY_Y = 5654,
    MIDGAME_SKOT_EXIT_X = 1665, MIDGAME_SKOT_EXIT_Y = 10048,
    MIDGAME_SKOT_BOSS_X = 2270, MIDGAME_SKOT_BOSS_Y = 5662,
    MIDGAME_SKOT_MAX_HP = 450,

    MIDGAME_MUSPAH_X0 = 2835, MIDGAME_MUSPAH_X1 = 2859, MIDGAME_MUSPAH_Y0 = 4247, MIDGAME_MUSPAH_Y1 = 4268,
    MIDGAME_MUSPAH_ENTRY_X = 2856, MIDGAME_MUSPAH_ENTRY_Y = 4258,
    MIDGAME_MUSPAH_EXIT_X = 2902, MIDGAME_MUSPAH_EXIT_Y = 10337,
    MIDGAME_MUSPAH_BOSS_X = 2845, MIDGAME_MUSPAH_BOSS_Y = 4256,
    MIDGAME_MUSPAH_MAX_HP = 850,
    MIDGAME_MUSPAH_SHIELD_HP = 75,

    MIDGAME_AMOX_X0 = 1359, MIDGAME_AMOX_X1 = 1380, MIDGAME_AMOX_Y0 = 4505, MIDGAME_AMOX_Y1 = 4517,
    MIDGAME_AMOX_ENTRY_X = 1371, MIDGAME_AMOX_ENTRY_Y = 4511,
    MIDGAME_AMOX_EXIT_X = 1379, MIDGAME_AMOX_EXIT_Y = 4511,
    MIDGAME_AMOX_BOSS_X = 1362, MIDGAME_AMOX_BOSS_Y = 4510,
    MIDGAME_AMOX_MAX_HP = 520,

    MIDGAME_DG_X0 = 2070, MIDGAME_DG_X1 = 2160, MIDGAME_DG_Y0 = 5638, MIDGAME_DG_Y1 = 5690,
    MIDGAME_DG_ENTRY_X = 2113, MIDGAME_DG_ENTRY_Y = 5651,
    MIDGAME_DG_EXIT_X = 2129, MIDGAME_DG_EXIT_Y = 5648,
    MIDGAME_DG_BOSS_X = 2110, MIDGAME_DG_BOSS_Y = 5651,
    MIDGAME_DG_MAX_HP = 380,

    MIDGAME_TD_X0 = 4025, MIDGAME_TD_X1 = 4085, MIDGAME_TD_Y0 = 4415, MIDGAME_TD_Y1 = 4467,
    MIDGAME_TD_ENTRY_X = 4058, MIDGAME_TD_ENTRY_Y = 4437,
    MIDGAME_TD_EXIT_X = 4061, MIDGAME_TD_EXIT_Y = 4465,
    MIDGAME_TD_BOSS_X = 4054, MIDGAME_TD_BOSS_Y = 4436,
    MIDGAME_TD_MAX_HP = 600,

    /* Rev 241 verified OBJ IDs */
    MIDGAME_OBJ_BIG_BONES = 532,
    MIDGAME_OBJ_MALICIOUS_ASHES = 25772,
    MIDGAME_OBJ_INFERNAL_ASHES = 25778,

    MIDGAME_OBJ_SCURRIUS_SPINE = 28798,
    MIDGAME_OBJ_BONE_MACE = 28792,
    MIDGAME_OBJ_PET_SCURRY = 28801,

    MIDGAME_OBJ_GIANT_KEY = 20754,
    MIDGAME_OBJ_HILL_GIANT_CLUB = 20756,
    MIDGAME_OBJ_MOSSY_KEY = 22374,
    MIDGAME_OBJ_BRYO_ESSENCE = 22372,
    MIDGAME_OBJ_SECATEURS = 5329,
    MIDGAME_OBJ_MAGIC_SECATEURS = 7409,
    MIDGAME_OBJ_BRONZE_AXE = 1351,

    MIDGAME_OBJ_DARK_TOTEM = 19685,
    MIDGAME_OBJ_ANCIENT_SHARD = 19677,
    MIDGAME_OBJ_DARK_CLAW = 21275,
    MIDGAME_OBJ_UNCUT_ONYX = 6571,
    MIDGAME_OBJ_JAR_OF_DARKNESS = 19701,
    MIDGAME_OBJ_PET_SKOTOS = 21273,

    MIDGAME_OBJ_ANCIENT_ESSENCE = 27616,
    MIDGAME_OBJ_VENATOR_SHARD = 27614,
    MIDGAME_OBJ_ANCIENT_ICON = 27627,
    MIDGAME_OBJ_FROZEN_CACHE = 27622,
    MIDGAME_OBJ_CHARGED_ICE = 27643,
    MIDGAME_OBJ_PET_MUPHIN = 27590,

    MIDGAME_OBJ_FROZEN_TEAR = 29895,
    MIDGAME_OBJ_GLACIAL_TEMOTLI = 29889,
    MIDGAME_OBJ_PENDANT_OF_ATES = 29893,
    MIDGAME_OBJ_PET_MOXI = 30154,

    MIDGAME_OBJ_ZENYTE_SHARD = 19529,
    MIDGAME_OBJ_BALLISTA_LIMBS = 19592,
    MIDGAME_OBJ_BALLISTA_SPRING = 19601,
    MIDGAME_OBJ_LIGHT_FRAME = 19586,
    MIDGAME_OBJ_HEAVY_FRAME = 19589,
    MIDGAME_OBJ_MONKEY_TAIL = 19610,

    MIDGAME_OBJ_TORMENTED_SYNAPSE = 29580,
    MIDGAME_OBJ_BURNING_CLAW = 29574,
    MIDGAME_OBJ_BURNING_CLAWS = 29577,

    MIDGAME_OBJ_CLUE_BEGINNER = 23182,
    MIDGAME_OBJ_CLUE_MEDIUM = 2801,
    MIDGAME_OBJ_CLUE_HARD = 2722,
    MIDGAME_OBJ_CLUE_ELITE = 12073,
};

typedef enum {
    MIDGAME_BOSS_SCURRIUS = 0,
    MIDGAME_BOSS_OBOR = 1,
    MIDGAME_BOSS_BRYOPHYTA = 2,
    MIDGAME_BOSS_SKOTIZO = 3,
    MIDGAME_BOSS_MUSPAH = 4,
    MIDGAME_BOSS_AMOXLIATL = 5,
    MIDGAME_BOSS_DEMONIC_GORILLA = 6,
    MIDGAME_BOSS_TORMENTED_DEMON = 7,
    MIDGAME_BOSS_COUNT = 8,
} MidgameBossKind;

typedef enum {
    MIDGAME_ROLE_NONE = 0,
    MIDGAME_ROLE_SCURRIUS_BOSS,
    MIDGAME_ROLE_SCURRIUS_RAT,
    MIDGAME_ROLE_OBOR_BOSS,
    MIDGAME_ROLE_BRYO_BOSS,
    MIDGAME_ROLE_BRYO_GROWTHLING,
    MIDGAME_ROLE_SKOTIZO_BOSS,
    MIDGAME_ROLE_SKOTIZO_ALTAR,
    MIDGAME_ROLE_SKOTIZO_SPAWN,
    MIDGAME_ROLE_SKOTIZO_ANKOU,
    MIDGAME_ROLE_MUSPAH_BOSS,
    MIDGAME_ROLE_AMOX_BOSS,
    MIDGAME_ROLE_AMOX_ICE,
    MIDGAME_ROLE_DG_BOSS,
    MIDGAME_ROLE_TD_BOSS,
} MidgameNpcRole;

typedef enum {
    MUSPAH_PHASE_RANGED = 0,
    MUSPAH_PHASE_MELEE = 1,
    MUSPAH_PHASE_TELEPORT = 2,
    MUSPAH_PHASE_SHIELD = 3,
    MUSPAH_PHASE_FINAL = 4,
} MidgameMuspahPhase;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id, max_hp;
    uint8_t role, sub_idx, inst_slot, attackable, active, is_shared_scurr;
    uint8_t last_hit_style, last_hit_flags;
    OsrsNpcCombat stats;
} MidgameNpc;

typedef struct {
    uint32_t land_tick;
    uint8_t style, max_hit, active, corrupt;
} MidgameProj;

typedef struct {
    uint8_t active, is_private, boss_slot, rat_slot[4];
    uint8_t attack_count, food_phase_mask, rock_n;
    uint32_t action_clock, rock_tick, respawn_tick, rat_atk_clock[4];
    uint16_t rock_x[3], rock_y[3];
    MidgameProj proj[4];
    uint32_t dmg[WORLD_MEGA_MAX_AGENTS];
    uint32_t food_cd_until[WORLD_MEGA_MAX_AGENTS];
    uint8_t in_lair[WORLD_MEGA_MAX_AGENTS];
    uint32_t kills, rocks_fired, rocks_hit, rocks_dodged, rats_spawned, food_heals;
    uint32_t proj_blocked, proj_hit, spines_dropped;
} MidgameScurriusState;

typedef struct {
    uint8_t active, boss_kind, solo_idx;
    uint32_t agent;
    uint8_t boss_slot, helper_slot[4];
    uint32_t action_clock, respawn_tick, kill_start_tick;

    MidgameScurriusState scurr;

    /* Obor */
    uint8_t obor_atk_count;
    uint32_t obor_knockbacks, obor_ranged_slams;

    /* Bryophyta */
    uint8_t bryo_spawn_mask, bryo_growth_alive;
    uint32_t bryo_growths_spawned, bryo_immune_hits;

    /* Skotizo */
    uint8_t skot_altar_alive_mask, skot_spawns_done, skot_ankou_slot, skot_spawn_slot;
    uint32_t skot_altar_clock, skot_minion_clock[4];
    uint32_t skot_altars_awakened, skot_altars_oneshot, skot_spawns_summoned;

    /* Phantom Muspah */
    uint8_t muspah_phase, muspah_prev_form, muspah_tele_done, muspah_shield_done;
    uint8_t muspah_spike_n, muspah_corrupt_ticks;
    uint8_t muspah_hspike_life[4], muspah_hspike_spawn_left, muspah_blast_active;
    uint16_t muspah_phase_dmg, muspah_shield;
    uint16_t muspah_spike_x[MIDGAME_MUSPAH_SPIKE_MAX], muspah_spike_y[MIDGAME_MUSPAH_SPIKE_MAX];
    uint16_t muspah_hspike_x[4], muspah_hspike_y[4];
    uint32_t muspah_phase_clock, muspah_tele_end, muspah_tele_move_clock, muspah_corrupt_clock;
    uint32_t muspah_hspike_next_spawn, muspah_blast_tick;
    MidgameProj muspah_proj[4];
    uint32_t muspah_switches, muspah_spikes_hit, muspah_tele_phases;
    uint32_t muspah_shield_smite_dmg, muspah_shield_sapphire_procs, muspah_shield_corrupt_dmg;
    uint32_t muspah_blasts_fired, muspah_blasts_hit, muspah_blasts_blocked;

    /* Amoxliatl */
    uint8_t amox_atk_count, amox_ice_alive, amox_icicle_active;
    uint16_t amox_icicle_x, amox_icicle_y;
    uint32_t amox_ice_fuse_tick, amox_icicle_tick;
    uint32_t amox_blocks_spawned, amox_blocks_shattered, amox_blocks_detonated;
    uint32_t amox_icicles_fired, amox_icicles_hit, amox_icicles_dodged;

    /* Demonic Gorillas */
    uint8_t dg_protect_style, dg_atk_style, dg_zero_count, dg_nonmelee_count;
    uint8_t dg_boulder_active;
    uint16_t dg_dmg_taken, dg_boulder_x, dg_boulder_y;
    uint32_t dg_boulder_tick;
    uint32_t dg_prayer_switches, dg_style_switches, dg_boulders_fired, dg_boulders_hit, dg_boulders_dodged;

    /* Tormented Demons */
    uint8_t td_protect_style, td_atk_style, td_shield_active, td_atk_count;
    uint8_t td_bomb_n, td_punish_used;
    uint16_t td_dmg_taken, td_bomb_x[3], td_bomb_y[3];
    uint32_t td_punish_until, td_bomb_tick;
    uint32_t td_prayer_switches, td_style_switches, td_shield_drops, td_punish_hits;
    uint32_t td_bombs_fired, td_bombs_hit, td_bombs_dodged;
} MidgameSoloInstance;

struct WorldMidgameBoss {
    MidgameNpc npcs[MIDGAME_MAX_NPCS];
    MidgameScurriusState scurr_pub;
    MidgameSoloInstance solo[MIDGAME_MAX_SOLO];
    uint8_t solo_of[WORLD_MEGA_MAX_AGENTS];
    uint8_t static_hidden_mask;
    uint32_t kc[MIDGAME_BOSS_COUNT][WORLD_MEGA_MAX_AGENTS];
    uint32_t kills[MIDGAME_BOSS_COUNT];
    uint32_t uniques_dropped[MIDGAME_BOSS_COUNT];
    uint32_t pets_dropped[MIDGAME_BOSS_COUNT];
    uint32_t owned_cap;
    /* Keep the hashed prefix aligned as it was with a separately allocated map. */
    uint16_t owned_map[] __attribute__((aligned(__alignof__(uint16_t*))));
};

/* Skotizo 4 Awakened Altar coordinates (N, E, S, W inside [2257..2287, 5650..5677]) */
static const uint16_t MIDGAME_SKOT_ALTAR_POS[4][2] = {
    {2272, 5675},
    {2285, 5663},
    {2272, 5651},
    {2259, 5663},
};
static const uint16_t MIDGAME_SKOT_ALTAR_NPC[4] = {
    MIDGAME_NPC_SKOTIZO_ALTAR_N,
    MIDGAME_NPC_SKOTIZO_ALTAR_E,
    MIDGAME_NPC_SKOTIZO_ALTAR_S,
    MIDGAME_NPC_SKOTIZO_ALTAR_W,
};

/* Authentic OSRS Wiki combat stats */
static const OsrsNpcCombat MIDGAME_STATS_TRIVIAL = {
    1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, -100, -100, -100, -100, -100, -100, -100, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_SCURRIUS_PUB = {
    150, 110, 100, 110, 110, 0, 0, 0, 0, 0, 0, 20, 20, 20, 20, 20, 20, 20, 150, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_SCURRIUS_PRIV = {
    150, 110, 60, 110, 110, 0, 0, 0, 0, 0, 0, 20, 20, 20, 20, 20, 20, 20, 150, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_SCURRIUS_RAT = {
    30, 30, 10, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_OBOR = {
    60, 120, 60, 1, 60, 60, 20, 0, 0, 60, 0, 40, 45, 50, 20, 20, 20, 20, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_BRYOPHYTA = {
    70, 70, 100, 100, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_SKOTIZO = {
    240, 280, 200, 280, 1, 80, 0, 80, 0, 0, 0, 80, 80, 80, 130, 130, 130, 130, 100, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_SKOTIZO_MINION = {
    70, 70, 50, 1, 1, 0, 0, 0, 0, 0, 0, 10, 10, 10, 10, 10, 10, 10, 0, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_MUSPAH_RANGED = {
    200, 200, 200, 180, 200, 0, 0, 150, 0, 150, 0, 160, 160, 160, 437, 45, 45, 45, 250, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_MUSPAH_MELEE = {
    220, 220, 165, 145, 1, 140, 0, 0, 0, 0, 0, 160, 160, 160, 25, 220, 220, 220, 250, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_MUSPAH_FINAL = {
    200, 200, 170, 180, 200, 0, 0, 160, 0, 160, 0, 140, 140, 140, 437, 50, 50, 50, 250, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_AMOXLIATL = {
    1, 1, 80, 180, 1, 0, 0, 60, 0, 0, 0, 40, 40, 40, 120, 120, 120, 120, 100, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_DG = {
    205, 195, 200, 195, 195, 43, 43, 43, 0, 43, 0, 0, 0, 0, 50, 0, 0, 0, 100, 0, 0xFF, 0
};
static const OsrsNpcCombat MIDGAME_STATS_TD = {
    220, 220, 150, 220, 220, 60, 0, 60, 0, 60, 0, 75, 175, 68, 5, 150, 150, 150, 150, 0, 0xFF, 0
};

/* ---- lazy alloc, ownership & shared helpers ---- */

static inline void midgame_scurr_init(MidgameScurriusState* ss, int is_private) {
    memset(ss, 0, sizeof(*ss));
    ss->is_private = (uint8_t)is_private;
    ss->boss_slot = MIDGAME_NO_SLOT;
    for (int i = 0; i < 4; i++) ss->rat_slot[i] = MIDGAME_NO_SLOT;
}

__attribute__((cold, noinline)) static struct WorldMidgameBoss* midgame_ensure(World* w) {
    if (w->midgame_boss) return w->midgame_boss;
    uint32_t oc = world_boss_hashed_map_capacity(w);
    struct WorldMidgameBoss* mb = (struct WorldMidgameBoss*)calloc(1, sizeof(*mb) + oc * sizeof(*mb->owned_map));
    if (!mb) world_abort("world_midgame_boss allocation failed");
    mb->owned_cap = oc;
    memset(mb->owned_map, 0xff, oc * sizeof(*mb->owned_map));
    memset(mb->solo_of, MIDGAME_NO_SLOT, sizeof(mb->solo_of));
    midgame_scurr_init(&mb->scurr_pub, 0);
    for (int s = 0; s < MIDGAME_MAX_SOLO; s++) {
        mb->solo[s].solo_idx = (uint8_t)s;
        mb->solo[s].agent = WORLD_NO_AGENT;
        mb->solo[s].boss_slot = MIDGAME_NO_SLOT;
        mb->solo[s].skot_ankou_slot = MIDGAME_NO_SLOT;
        mb->solo[s].skot_spawn_slot = MIDGAME_NO_SLOT;
        for (int i = 0; i < 4; i++) mb->solo[s].helper_slot[i] = MIDGAME_NO_SLOT;
        midgame_scurr_init(&mb->solo[s].scurr, 1);
    }
    w->midgame_boss = mb;
    return mb;
}

static inline void world_midgame_destroy(World* w) {
    if (!w || !w->midgame_boss) return;
    free(w->midgame_boss);
    w->midgame_boss = NULL;
}

static inline uint8_t midgame_slot_of(const struct WorldMidgameBoss* mb, const World* w, uint32_t i) {
    if (i < w->s->npc_spawn_count) return MIDGAME_NO_SLOT;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < mb->owned_cap && mb->owned_map[k] != WORLD_NONE16 ? (uint8_t)mb->owned_map[k] : MIDGAME_NO_SLOT;
}

static inline int world_midgame_owns_npc(const World* w, uint32_t i) {
    const struct WorldMidgameBoss* mb = w->midgame_boss;
    return mb && midgame_slot_of(mb, w, i) != MIDGAME_NO_SLOT;
}

static inline int world_midgame_can_target(const World* w, uint32_t agent, uint32_t i) {
    const struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb || agent >= w->agent_count) return 0;
    uint8_t slot = midgame_slot_of(mb, w, i);
    if (slot == MIDGAME_NO_SLOT || !mb->npcs[slot].active) return 0;
    if (mb->npcs[slot].is_shared_scurr) return mb->scurr_pub.in_lair[agent] != 0;
    return w->owned_by[i - w->s->npc_spawn_count] == agent;
}

static inline int midgame_in_arena(const WorldAgent* a, uint8_t boss_kind) {
    if (a->plane != 0) return 0;
    switch (boss_kind) {
        case MIDGAME_BOSS_SCURRIUS: return a->p.x >= MIDGAME_SCURR_X0 && a->p.x <= MIDGAME_SCURR_X1 && a->p.y >= MIDGAME_SCURR_Y0 && a->p.y <= MIDGAME_SCURR_Y1;
        case MIDGAME_BOSS_OBOR: return a->p.x >= MIDGAME_OBOR_X0 && a->p.x <= MIDGAME_OBOR_X1 && a->p.y >= MIDGAME_OBOR_Y0 && a->p.y <= MIDGAME_OBOR_Y1;
        case MIDGAME_BOSS_BRYOPHYTA: return a->p.x >= MIDGAME_BRYO_X0 && a->p.x <= MIDGAME_BRYO_X1 && a->p.y >= MIDGAME_BRYO_Y0 && a->p.y <= MIDGAME_BRYO_Y1;
        case MIDGAME_BOSS_SKOTIZO: return a->p.x >= MIDGAME_SKOT_X0 && a->p.x <= MIDGAME_SKOT_X1 && a->p.y >= MIDGAME_SKOT_Y0 && a->p.y <= MIDGAME_SKOT_Y1;
        case MIDGAME_BOSS_MUSPAH: return a->p.x >= MIDGAME_MUSPAH_X0 && a->p.x <= MIDGAME_MUSPAH_X1 && a->p.y >= MIDGAME_MUSPAH_Y0 && a->p.y <= MIDGAME_MUSPAH_Y1;
        case MIDGAME_BOSS_AMOXLIATL: return a->p.x >= MIDGAME_AMOX_X0 && a->p.x <= MIDGAME_AMOX_X1 && a->p.y >= MIDGAME_AMOX_Y0 && a->p.y <= MIDGAME_AMOX_Y1;
        case MIDGAME_BOSS_DEMONIC_GORILLA: return a->p.x >= MIDGAME_DG_X0 && a->p.x <= MIDGAME_DG_X1 && a->p.y >= MIDGAME_DG_Y0 && a->p.y <= MIDGAME_DG_Y1;
        case MIDGAME_BOSS_TORMENTED_DEMON: return a->p.x >= MIDGAME_TD_X0 && a->p.x <= MIDGAME_TD_X1 && a->p.y >= MIDGAME_TD_Y0 && a->p.y <= MIDGAME_TD_Y1;
        default: return 0;
    }
}

static inline void midgame_hide_static_boss(World* w, uint8_t bit, uint16_t npc_id) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (mb->static_hidden_mask & (1u << bit)) return;
    mb->static_hidden_mask |= (uint8_t)(1u << bit);
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        if (w->s->npc_spawns[i].npc != npc_id) continue;
        WorldNpc* n = &w->npcs[i];
        if (n->mode != WORLD_NPC_DEAD) {
            world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
            n->mode = WORLD_NPC_DEAD;
            n->respawn_tick = WORLD_NONE32;
            world_npc_active_clear(w, i);
            w->npc_combat_active[i >> 6] &= ~(1ull << (i & 63));
            w->npc_turn_active[i >> 6] &= ~(1ull << (i & 63));
        }
    }
}

static inline uint8_t midgame_spawn_npc(World* w, uint32_t owner_agent, uint8_t role, uint8_t sub_idx, uint8_t inst_slot,
                                        int is_shared_scurr, uint16_t npc_id, int x, int y, uint8_t plane, uint8_t sz,
                                        uint16_t max_hp, const OsrsNpcCombat* stats, int attackable) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    int slot = -1;
    for (int s = 0; s < MIDGAME_MAX_NPCS; s++)
        if (!mb->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("midgame_spawn_npc: midgame npc slots full");

    int is_instanced = !is_shared_scurr;
    uint32_t i = world_boss_spawn_npc(w, owner_agent, WBOSS_MIDGAME, npc_id, x, y, plane, sz, max_hp, is_instanced);
    uint32_t k = i - w->s->npc_spawn_count;

    MidgameNpc* nn = &mb->npcs[slot];
    memset(nn, 0, sizeof(*nn));
    nn->world_idx = i;
    nn->npc_id = npc_id;
    nn->max_hp = max_hp;
    nn->role = role;
    nn->sub_idx = sub_idx;
    nn->inst_slot = inst_slot;
    nn->is_shared_scurr = (uint8_t)is_shared_scurr;
    nn->attackable = (uint8_t)attackable;
    nn->active = 1;
    nn->stats = stats ? *stats : MIDGAME_STATS_TRIVIAL;

    mb->owned_map[k] = (uint16_t)slot;
    return (uint8_t)slot;
}

static inline void midgame_despawn_slot(World* w, uint8_t slot) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (slot >= MIDGAME_MAX_NPCS || !mb->npcs[slot].active) return;
    MidgameNpc* nn = &mb->npcs[slot];
    uint32_t i = nn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, !nn->is_shared_scurr);
    if (k < mb->owned_cap) mb->owned_map[k] = WORLD_NONE16;
    nn->active = 0;
}

/** Demonbane damage bonus percent: +60% Silverlight/Darklight, +70% Arclight/Emberlight/Scorching bow/Purging staff. */
static inline int midgame_demonbane_pct(const WorldAgent* a) {
    uint16_t wep = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    WorldGearFamily fam = world_gear_fam(a, OSRS_WEARPOS_RIGHT_HAND);
    if (fam == WGF_ARCLIGHT || fam == WGF_EMBERLIGHT || fam == WGF_SCORCHING_BOW || fam == WGF_PURGING_STAFF ||
        wep == WORLD_OBJ_ARCLIGHT || wep == WORLD_OBJ_EMBERLIGHT)
        return 70;
    if (fam == WGF_SILVERLIGHT || wep == WORLD_OBJ_SILVERLIGHT || wep == WORLD_OBJ_SILVERLIGHT_DYED ||
        wep == WORLD_OBJ_DARKLIGHT)
        return 60;
    return 0;
}

static inline int midgame_is_demonbane_weapon(const WorldAgent* a) {
    return midgame_demonbane_pct(a) > 0;
}

static inline int midgame_is_arclight_or_emberlight(const WorldAgent* a) {
    WorldGearFamily fam = world_gear_fam(a, OSRS_WEARPOS_RIGHT_HAND);
    return fam == WGF_ARCLIGHT || fam == WGF_EMBERLIGHT;
}

static inline int midgame_is_rat_bone_weapon(const WorldAgent* a) {
    return (world_gear_row(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND])->flags & WGF_F_RAT_BONE) != 0;
}

static inline int midgame_is_axe_or_secateurs_obj(uint16_t obj) {
    if (obj == MIDGAME_OBJ_SECATEURS || obj == MIDGAME_OBJ_MAGIC_SECATEURS) return 1;
    /* Bronze..Rune, Dragon, Infernal, Crystal, 3rd age axes */
    return obj == 1349 || obj == 1351 || obj == 1353 || obj == 1355 || obj == 1357 || obj == 1359 ||
           obj == 1361 || obj == 6739 || obj == 13241 || obj == 20011 || obj == 23673 || obj == 25378;
}

static inline int midgame_agent_has_growthling_tool(const WorldAgent* a) {
    if (midgame_is_axe_or_secateurs_obj(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND])) return 1;
    for (int i = 0; i < (int)(sizeof(a->inv.obj) / sizeof(a->inv.obj[0])); i++)
        if (a->inv.count[i] && midgame_is_axe_or_secateurs_obj(a->inv.obj[i])) return 1;
    return 0;
}

static inline int midgame_consume_inv_item(World* w, uint32_t agent, uint16_t obj) {
    if (w_inv_count(w, agent, obj) == 0) return 0;
    w_inv_del(w, agent, obj, 1);
    return 1;
}

static inline OverheadPrayer midgame_req_prayer(uint8_t style) {
    if (style == ATTACK_STYLE_RANGED) return PRAYER_PROTECT_RANGED;
    if (style == ATTACK_STYLE_MAGIC) return PRAYER_PROTECT_MAGIC;
    return PRAYER_PROTECT_MELEE;
}

static inline uint16_t midgame_dg_id_for_protect(uint8_t style) {
    if (style == ATTACK_STYLE_RANGED) return MIDGAME_NPC_DG_RANGED;
    if (style == ATTACK_STYLE_MAGIC) return MIDGAME_NPC_DG_MAGIC;
    return MIDGAME_NPC_DG_MELEE;
}

/* ============================================================================
   SCURRIUS (SOLO PRIVATE INSTANCE & GROUP PUBLIC LAIR)
   ============================================================================ */

static inline uint32_t midgame_scurr_first_agent(const World* w, const MidgameScurriusState* ss, uint32_t solo_agent) {
    if (ss->is_private) {
        if (solo_agent < w->agent_count && w->agents[solo_agent].placed &&
            w->agents[solo_agent].c.life == WORLD_LIFE_ALIVE && midgame_in_arena(&w->agents[solo_agent], MIDGAME_BOSS_SCURRIUS))
            return solo_agent;
        return WORLD_NO_AGENT;
    }
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (ss->in_lair[a] && w->agents[a].placed && w->agents[a].c.life == WORLD_LIFE_ALIVE &&
            midgame_in_arena(&w->agents[a], MIDGAME_BOSS_SCURRIUS))
            return a;
    return WORLD_NO_AGENT;
}

static inline void midgame_scurr_despawn(World* w, MidgameScurriusState* ss) {
    if (ss->boss_slot != MIDGAME_NO_SLOT) midgame_despawn_slot(w, ss->boss_slot), ss->boss_slot = MIDGAME_NO_SLOT;
    for (int i = 0; i < 4; i++)
        if (ss->rat_slot[i] != MIDGAME_NO_SLOT) midgame_despawn_slot(w, ss->rat_slot[i]), ss->rat_slot[i] = MIDGAME_NO_SLOT;
    ss->rock_n = 0;
    for (int i = 0; i < 4; i++) ss->proj[i].active = 0;
    ss->active = 0;
}

static inline void midgame_scurr_spawn(World* w, MidgameScurriusState* ss, uint32_t owner, uint8_t inst_slot) {
    int shared = !ss->is_private;
    midgame_scurr_despawn(w, ss);
    memset(ss->dmg, 0, sizeof(ss->dmg));
    ss->active = 1;
    ss->attack_count = 0;
    ss->food_phase_mask = 0;
    ss->rock_n = 0;
    uint16_t nid = (uint16_t)(ss->is_private ? MIDGAME_NPC_SCURRIUS_PRIV : MIDGAME_NPC_SCURRIUS_PUB);
    uint16_t max_hp = (uint16_t)(ss->is_private ? MIDGAME_SCURR_PRIV_MAX_HP : MIDGAME_SCURR_PUB_MAX_HP);
    const OsrsNpcCombat* stats = ss->is_private ? &MIDGAME_STATS_SCURRIUS_PRIV : &MIDGAME_STATS_SCURRIUS_PUB;
    ss->boss_slot = midgame_spawn_npc(w, owner, MIDGAME_ROLE_SCURRIUS_BOSS, 0, inst_slot, shared, nid,
                                      MIDGAME_SCURR_BOSS_X, MIDGAME_SCURR_BOSS_Y, 0, 3, max_hp, stats, 1);
    ss->action_clock = w->tick + 4u;
}

static inline void midgame_scurr_spawn_rats(World* w, MidgameScurriusState* ss, uint32_t owner, uint8_t inst_slot) {
    static const int16_t RAT_POS[4][2] = {{3294, 9863}, {3302, 9863}, {3294, 9871}, {3302, 9871}};
    int shared = !ss->is_private;
    for (int i = 0; i < 3; i++) {
        if (ss->rat_slot[i] != MIDGAME_NO_SLOT) continue;
        ss->rat_slot[i] = midgame_spawn_npc(w, owner, MIDGAME_ROLE_SCURRIUS_RAT, (uint8_t)i, inst_slot, shared,
                                            MIDGAME_NPC_SCURRIUS_RAT, RAT_POS[i][0], RAT_POS[i][1], 0, 2,
                                            15, &MIDGAME_STATS_SCURRIUS_RAT, 1);
        ss->rat_atk_clock[i] = w->tick + 4u;
        ss->rats_spawned++;
    }
}

__attribute__((cold, noinline)) static void midgame_scurr_roll_loot(World* w, MidgameScurriusState* ss, uint32_t solo_agent, uint32_t tile) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t mvp = solo_agent;
    if (!ss->is_private) {
        uint32_t best = 0;
        mvp = WORLD_NO_AGENT;
        for (uint32_t a = 0; a < w->agent_count; a++)
            if (ss->dmg[a] > best) best = ss->dmg[a], mvp = a;
        if (mvp == WORLD_NO_AGENT) mvp = midgame_scurr_first_agent(w, ss, WORLD_NO_AGENT);
    }
    if (mvp == WORLD_NO_AGENT) return;

    ss->kills++;
    mb->kills[MIDGAME_BOSS_SCURRIUS]++;
    mb->kc[MIDGAME_BOSS_SCURRIUS][mvp]++;

    uint64_t r0 = world_rng(w->seed, w->tick, mvp, MIDGAME_RNG_BASE + 1);
    uint64_t r1 = world_rng(w->seed, w->tick, mvp, MIDGAME_RNG_BASE + 2);
    uint64_t r2 = world_rng(w->seed, w->tick, mvp, MIDGAME_RNG_BASE + 3);
    uint64_t r3 = world_rng(w->seed, w->tick, mvp, MIDGAME_RNG_BASE + 4);

    world_boss_loot_drop_at(w, mvp, MIDGAME_OBJ_BIG_BONES, 1, tile, 0);
    if (!world_rng_below(r0, 33)) {
        world_boss_loot_drop_at(w, mvp, MIDGAME_OBJ_SCURRIUS_SPINE, 1, tile, 0);
        ss->spines_dropped++;
        mb->uniques_dropped[MIDGAME_BOSS_SCURRIUS]++;
    }
    if (!world_rng_below(r1, 3000)) {
        world_boss_loot_drop_at(w, mvp, MIDGAME_OBJ_PET_SCURRY, 1, tile, 0);
        mb->pets_dropped[MIDGAME_BOSS_SCURRIUS]++;
    }
    if (!world_rng_below(r2, 25)) world_boss_loot_drop_at(w, mvp, MIDGAME_OBJ_CLUE_MEDIUM, 1, tile, 0);

    static const uint16_t LOOT_OBJ[10] = {995, 1147, 1163, 1185, 1113, 1373, 562, 560, 563, 385};
    static const uint32_t LOOT_QTY[10] = {5000, 1, 1, 1, 1, 1, 100, 50, 25, 2};
    uint32_t pick = world_rng_below(r3, 10);
    world_boss_loot_drop_at(w, mvp, LOOT_OBJ[pick], LOOT_QTY[pick], tile, 0);
}

static inline int world_scurrius_eat_food_pile(World* w, uint32_t agent) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb || agent >= w->agent_count) return 0;
    WorldAgent* a = &w->agents[agent];
    if (!midgame_in_arena(a, MIDGAME_BOSS_SCURRIUS)) return 0;
    MidgameScurriusState* ss = NULL;
    if (mb->solo_of[agent] != MIDGAME_NO_SLOT && mb->solo[mb->solo_of[agent]].boss_kind == MIDGAME_BOSS_SCURRIUS)
        ss = &mb->solo[mb->solo_of[agent]].scurr;
    else if (mb->scurr_pub.in_lair[agent])
        ss = &mb->scurr_pub;
    if (!ss || w->tick < ss->food_cd_until[agent]) return 0;
    world_gear_agent_heal(a, 20, 0);
    ss->food_cd_until[agent] = w->tick + 10u;
    ss->food_heals++;
    return 1;
}

static inline void midgame_scurr_tick_state(World* w, MidgameScurriusState* ss, uint32_t solo_agent, uint8_t inst_slot) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t target = midgame_scurr_first_agent(w, ss, solo_agent);
    if (target == WORLD_NO_AGENT) {
        if (!ss->is_private && ss->active) midgame_scurr_despawn(w, ss);
        return;
    }
    if (ss->boss_slot == MIDGAME_NO_SLOT) {
        if (ss->respawn_tick && w->tick >= ss->respawn_tick) {
            ss->respawn_tick = 0;
            midgame_scurr_spawn(w, ss, target, inst_slot);
        }
        return;
    }

    const MidgameNpc* bnn = &mb->npcs[ss->boss_slot];
    uint32_t bi = bnn->world_idx;
    uint16_t max_hp = bnn->max_hp;
    WorldAgent* a = &w->agents[target];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 10);

    /* Resolve in-flight telegraphed Ranged/Magic projectiles (prayer checked ON IMPACT, accuracy vs Defence!) */
    for (int k = 0; k < 4; k++) {
        if (!ss->proj[k].active || w->tick < ss->proj[k].land_tick) continue;
        ss->proj[k].active = 0;
        OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
        if (oh == midgame_req_prayer(ss->proj[k].style)) {
            ss->proj_blocked++;
        } else {
            int att_lvl = ss->proj[k].style == ATTACK_STYLE_RANGED ? bnn->stats.ranged_level : bnn->stats.magic_level;
            int dmg = world_boss_npc_roll_hit_agent(w, target, att_lvl, 0, (AttackStyle)ss->proj[k].style, 0,
                                                    ss->proj[k].max_hit, 0, &st);
            world_boss_damage_agent(w, target, dmg, bi, 1);
            ss->proj_hit++;
        }
    }

    /* Resolve Falling Ceiling Rocks (1-tile dodge) */
    if (ss->rock_n && w->tick >= ss->rock_tick) {
        int hit = 0;
        for (uint8_t r = 0; r < ss->rock_n; r++)
            if (a->p.x == (int)ss->rock_x[r] && a->p.y == (int)ss->rock_y[r]) { hit = 1; break; }
        if (hit) {
            world_boss_damage_agent(w, target, 15 + (int)encounter_rand_int(&st, 8), bi, 1);
            ss->rocks_hit++;
        } else {
            ss->rocks_dodged++;
        }
        ss->rock_n = 0;
    }

    /* Giant Rat adds attack */
    for (int r = 0; r < 4; r++) {
        if (ss->rat_slot[r] == MIDGAME_NO_SLOT || !mb->npcs[ss->rat_slot[r]].active) continue;
        if (w->tick < ss->rat_atk_clock[r]) continue;
        ss->rat_atk_clock[r] = w->tick + 4u;
        uint32_t ri = mb->npcs[ss->rat_slot[r]].world_idx;
        if (osrs_prayer_overhead(a->c.prayers_on) != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, target, MIDGAME_STATS_SCURRIUS_RAT.att_level, 0,
                                                    ATTACK_STYLE_MELEE, MELEE_STYLE_STAB, 4, 0, &st);
            world_boss_damage_agent(w, target, dmg, ri, 1);
        }
    }

    /* HP threshold Food Pile heal + Giant Rat spawns (80% and 30% HP) */
    uint16_t hp = w->combat.npc[bi].hp;
    if (!(ss->food_phase_mask & 1u) && hp <= (max_hp * 4u) / 5u) {
        ss->food_phase_mask |= 1u;
        world_boss_heal_npc(w, bi, 15, max_hp);
        midgame_scurr_spawn_rats(w, ss, target, inst_slot);
    } else if (!(ss->food_phase_mask & 2u) && hp <= (max_hp * 3u) / 10u) {
        ss->food_phase_mask |= 2u;
        world_boss_heal_npc(w, bi, 15, max_hp);
        midgame_scurr_spawn_rats(w, ss, target, inst_slot);
    }

    if (w->tick < ss->action_clock) return;
    ss->action_clock = w->tick + 4u;
    ss->attack_count++;

    /* Every 3rd attack: Falling Ceiling Rocks (3t telegraph, 1-tile dodge) */
    if ((ss->attack_count % 3u) == 0u) {
        ss->rock_n = 3;
        ss->rock_x[0] = (uint16_t)a->p.x;       ss->rock_y[0] = (uint16_t)a->p.y;
        ss->rock_x[1] = (uint16_t)(a->p.x + 2); ss->rock_y[1] = (uint16_t)a->p.y;
        ss->rock_x[2] = (uint16_t)a->p.x;       ss->rock_y[2] = (uint16_t)(a->p.y + 2);
        ss->rock_tick = w->tick + 3u;
        ss->rocks_fired++;
    }

    /* Alternating telegraphed Ranged/Magic projectiles + Melee when adjacent */
    const WorldNpc* bn = &w->npcs[bi];
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    uint8_t style;
    if (dist <= 1 && (ss->attack_count % 3u) == 1u) {
        style = ATTACK_STYLE_MELEE;
        if (osrs_prayer_overhead(a->c.prayers_on) != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, target, bnn->stats.att_level, 0,
                                                    ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, 24, 0, &st);
            world_boss_damage_agent(w, target, dmg, bi, 1);
        }
    } else {
        style = (uint8_t)((ss->attack_count & 1u) ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC);
        for (int k = 0; k < 4; k++) {
            if (!ss->proj[k].active) {
                ss->proj[k].land_tick = w->tick + 2u;
                ss->proj[k].style = style;
                ss->proj[k].max_hit = 19;
                ss->proj[k].active = 1;
                ss->proj[k].corrupt = 0;
                break;
            }
        }
    }
}

/* ============================================================================
   SOLO BOSS LIFECYCLE & LOOT TABLES
   ============================================================================ */

static inline void midgame_solo_despawn_npcs(World* w, MidgameSoloInstance* si) {
    if (si->boss_kind == MIDGAME_BOSS_SCURRIUS) {
        midgame_scurr_despawn(w, &si->scurr);
        si->boss_slot = MIDGAME_NO_SLOT;
        return;
    }
    if (si->boss_slot != MIDGAME_NO_SLOT) midgame_despawn_slot(w, si->boss_slot), si->boss_slot = MIDGAME_NO_SLOT;
    for (int i = 0; i < 4; i++)
        if (si->helper_slot[i] != MIDGAME_NO_SLOT) midgame_despawn_slot(w, si->helper_slot[i]), si->helper_slot[i] = MIDGAME_NO_SLOT;
    if (si->skot_ankou_slot != MIDGAME_NO_SLOT) midgame_despawn_slot(w, si->skot_ankou_slot), si->skot_ankou_slot = MIDGAME_NO_SLOT;
    if (si->skot_spawn_slot != MIDGAME_NO_SLOT) midgame_despawn_slot(w, si->skot_spawn_slot), si->skot_spawn_slot = MIDGAME_NO_SLOT;
}

static inline void midgame_solo_spawn_boss(World* w, MidgameSoloInstance* si) {
    midgame_solo_despawn_npcs(w, si);
    si->kill_start_tick = w->tick;
    if (si->boss_kind == MIDGAME_BOSS_SCURRIUS) {
        midgame_scurr_spawn(w, &si->scurr, si->agent, si->solo_idx);
        si->boss_slot = si->scurr.boss_slot;
        return;
    }
    switch (si->boss_kind) {
        case MIDGAME_BOSS_OBOR:
            si->obor_atk_count = 0;
            si->boss_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_OBOR_BOSS, 0, si->solo_idx, 0,
                                              MIDGAME_NPC_OBOR, MIDGAME_OBOR_BOSS_X, MIDGAME_OBOR_BOSS_Y, 0, 2,
                                              MIDGAME_OBOR_MAX_HP, &MIDGAME_STATS_OBOR, 1);
            si->action_clock = w->tick + 6u;
            break;
        case MIDGAME_BOSS_BRYOPHYTA:
            midgame_hide_static_boss(w, 0, MIDGAME_NPC_BRYOPHYTA);
            si->bryo_spawn_mask = 0;
            si->bryo_growth_alive = 0;
            si->boss_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_BRYO_BOSS, 0, si->solo_idx, 0,
                                              MIDGAME_NPC_BRYOPHYTA, MIDGAME_BRYO_BOSS_X, MIDGAME_BRYO_BOSS_Y, 0, 3,
                                              MIDGAME_BRYO_MAX_HP, &MIDGAME_STATS_BRYOPHYTA, 1);
            si->action_clock = w->tick + 6u;
            break;
        case MIDGAME_BOSS_SKOTIZO:
            midgame_hide_static_boss(w, 1, MIDGAME_NPC_SKOTIZO);
            si->skot_altar_alive_mask = 0;
            si->skot_spawns_done = 0;
            si->boss_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_SKOTIZO_BOSS, 0, si->solo_idx, 0,
                                              MIDGAME_NPC_SKOTIZO, MIDGAME_SKOT_BOSS_X, MIDGAME_SKOT_BOSS_Y, 0, 5,
                                              MIDGAME_SKOT_MAX_HP, &MIDGAME_STATS_SKOTIZO, 1);
            si->action_clock = w->tick + 6u;
            si->skot_altar_clock = w->tick + 6u;
            break;
        case MIDGAME_BOSS_MUSPAH:
            si->muspah_phase = MUSPAH_PHASE_RANGED;
            si->muspah_prev_form = MUSPAH_PHASE_RANGED;
            si->muspah_tele_done = 0;
            si->muspah_shield_done = 0;
            si->muspah_spike_n = 0;
            si->muspah_corrupt_ticks = 0;
            si->muspah_phase_dmg = 0;
            si->muspah_shield = 0;
            si->muspah_hspike_spawn_left = 0;
            si->muspah_blast_active = 0;
            memset(si->muspah_hspike_life, 0, sizeof(si->muspah_hspike_life));
            for (int k = 0; k < 4; k++) si->muspah_proj[k].active = 0;
            si->boss_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_MUSPAH_BOSS, 0, si->solo_idx, 0,
                                              MIDGAME_NPC_MUSPAH_RANGED, MIDGAME_MUSPAH_BOSS_X, MIDGAME_MUSPAH_BOSS_Y, 0, 5,
                                              MIDGAME_MUSPAH_MAX_HP, &MIDGAME_STATS_MUSPAH_RANGED, 1);
            si->action_clock = w->tick + 6u;
            si->muspah_phase_clock = w->tick + 15u;
            break;
        case MIDGAME_BOSS_AMOXLIATL:
            midgame_hide_static_boss(w, 2, MIDGAME_NPC_AMOXLIATL);
            si->amox_atk_count = 0;
            si->amox_ice_alive = 0;
            si->amox_icicle_active = 0;
            si->boss_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_AMOX_BOSS, 0, si->solo_idx, 0,
                                              MIDGAME_NPC_AMOXLIATL, MIDGAME_AMOX_BOSS_X, MIDGAME_AMOX_BOSS_Y, 0, 3,
                                              MIDGAME_AMOX_MAX_HP, &MIDGAME_STATS_AMOXLIATL, 1);
            si->action_clock = w->tick + 8u;
            break;
        case MIDGAME_BOSS_DEMONIC_GORILLA:
            si->dg_protect_style = ATTACK_STYLE_MELEE;
            si->dg_atk_style = ATTACK_STYLE_MELEE;
            si->dg_zero_count = 0;
            si->dg_nonmelee_count = 0;
            si->dg_dmg_taken = 0;
            si->dg_boulder_active = 0;
            si->boss_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_DG_BOSS, 0, si->solo_idx, 0,
                                              MIDGAME_NPC_DG_MELEE, MIDGAME_DG_BOSS_X, MIDGAME_DG_BOSS_Y, 0, 2,
                                              MIDGAME_DG_MAX_HP, &MIDGAME_STATS_DG, 1);
            si->action_clock = w->tick + 5u;
            break;
        case MIDGAME_BOSS_TORMENTED_DEMON:
            si->td_protect_style = ATTACK_STYLE_MELEE;
            si->td_atk_style = ATTACK_STYLE_MELEE;
            si->td_shield_active = 1;
            si->td_atk_count = 0;
            si->td_dmg_taken = 0;
            si->td_bomb_n = 0;
            si->td_punish_until = 0;
            si->td_punish_used = 0;
            si->boss_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_TD_BOSS, 0, si->solo_idx, 0,
                                              MIDGAME_NPC_TD_SHIELD, MIDGAME_TD_BOSS_X, MIDGAME_TD_BOSS_Y, 0, 3,
                                              MIDGAME_TD_MAX_HP, &MIDGAME_STATS_TD, 1);
            si->action_clock = w->tick + 5u;
            break;
        default: break;
    }
}

static inline void world_midgame_solo_leave(World* w, uint32_t agent, int teleport_out) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb || agent >= w->agent_count) return;
    uint8_t s = mb->solo_of[agent];
    if (s == MIDGAME_NO_SLOT) return;
    MidgameSoloInstance* si = &mb->solo[s];
    uint8_t kind = si->boss_kind;
    midgame_solo_despawn_npcs(w, si);
    si->active = 0;
    si->agent = WORLD_NO_AGENT;
    mb->solo_of[agent] = MIDGAME_NO_SLOT;
    if (teleport_out) {
        uint32_t ex = MIDGAME_SCURR_EXIT_X, ey = MIDGAME_SCURR_EXIT_Y;
        switch (kind) {
            case MIDGAME_BOSS_OBOR: ex = MIDGAME_OBOR_EXIT_X, ey = MIDGAME_OBOR_EXIT_Y; break;
            case MIDGAME_BOSS_BRYOPHYTA: ex = MIDGAME_BRYO_EXIT_X, ey = MIDGAME_BRYO_EXIT_Y; break;
            case MIDGAME_BOSS_SKOTIZO: ex = MIDGAME_SKOT_EXIT_X, ey = MIDGAME_SKOT_EXIT_Y; break;
            case MIDGAME_BOSS_MUSPAH: ex = MIDGAME_MUSPAH_EXIT_X, ey = MIDGAME_MUSPAH_EXIT_Y; break;
            case MIDGAME_BOSS_AMOXLIATL: ex = MIDGAME_AMOX_EXIT_X, ey = MIDGAME_AMOX_EXIT_Y; break;
            case MIDGAME_BOSS_DEMONIC_GORILLA: ex = MIDGAME_DG_EXIT_X, ey = MIDGAME_DG_EXIT_Y; break;
            case MIDGAME_BOSS_TORMENTED_DEMON: ex = MIDGAME_TD_EXIT_X, ey = MIDGAME_TD_EXIT_Y; break;
            default: break;
        }
        w_teleport(w, agent, osrs_world_pack_tile(ex, ey, 0));
    }
}

static inline int midgame_solo_enter(World* w, uint32_t agent, uint8_t boss_kind, uint32_t ex, uint32_t ey) {
    if (agent >= w->agent_count) return 0;
    struct WorldMidgameBoss* mb = midgame_ensure(w);
    if (mb->solo_of[agent] != MIDGAME_NO_SLOT) world_midgame_solo_leave(w, agent, 0);
    int slot = -1;
    for (int s = 0; s < MIDGAME_MAX_SOLO; s++)
        if (!mb->solo[s].active) { slot = s; break; }
    if (slot < 0) return 0;
    MidgameSoloInstance* si = &mb->solo[slot];
    memset(si, 0, sizeof(*si));
    si->active = 1;
    si->boss_kind = boss_kind;
    si->solo_idx = (uint8_t)slot;
    si->agent = agent;
    si->boss_slot = MIDGAME_NO_SLOT;
    si->skot_ankou_slot = MIDGAME_NO_SLOT;
    si->skot_spawn_slot = MIDGAME_NO_SLOT;
    for (int i = 0; i < 4; i++) si->helper_slot[i] = MIDGAME_NO_SLOT;
    midgame_scurr_init(&si->scurr, 1);
    mb->solo_of[agent] = (uint8_t)slot;
    w_teleport(w, agent, osrs_world_pack_tile(ex, ey, 0));
    midgame_solo_spawn_boss(w, si);
    return 1;
}

/* Public entry helpers for all 7 encounters */
static inline int world_scurrius_enter(World* w, uint32_t agent, int is_private) {
    if (is_private) return midgame_solo_enter(w, agent, MIDGAME_BOSS_SCURRIUS, MIDGAME_SCURR_ENTRY_X, MIDGAME_SCURR_ENTRY_Y);
    if (agent >= w->agent_count) return 0;
    struct WorldMidgameBoss* mb = midgame_ensure(w);
    if (mb->solo_of[agent] != MIDGAME_NO_SLOT) world_midgame_solo_leave(w, agent, 0);
    mb->scurr_pub.in_lair[agent] = 1;
    w_teleport(w, agent, osrs_world_pack_tile(MIDGAME_SCURR_ENTRY_X, MIDGAME_SCURR_ENTRY_Y, 0));
    if (!mb->scurr_pub.active) midgame_scurr_spawn(w, &mb->scurr_pub, agent, MIDGAME_NO_SLOT);
    return 1;
}

static inline void world_scurrius_leave_public(World* w, uint32_t agent, int teleport_out) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb || agent >= w->agent_count || !mb->scurr_pub.in_lair[agent]) return;
    mb->scurr_pub.in_lair[agent] = 0;
    if (teleport_out) w_teleport(w, agent, osrs_world_pack_tile(MIDGAME_SCURR_EXIT_X, MIDGAME_SCURR_EXIT_Y, 0));
    if (midgame_scurr_first_agent(w, &mb->scurr_pub, WORLD_NO_AGENT) == WORLD_NO_AGENT && mb->scurr_pub.active)
        midgame_scurr_despawn(w, &mb->scurr_pub);
}

static inline int world_obor_enter(World* w, uint32_t agent) {
    if (agent >= w->agent_count) return 0;
    if (!midgame_consume_inv_item(w, agent, MIDGAME_OBJ_GIANT_KEY)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return midgame_solo_enter(w, agent, MIDGAME_BOSS_OBOR, MIDGAME_OBOR_ENTRY_X, MIDGAME_OBOR_ENTRY_Y);
}

static inline int world_bryophyta_enter(World* w, uint32_t agent) {
    if (agent >= w->agent_count) return 0;
    if (!midgame_consume_inv_item(w, agent, MIDGAME_OBJ_MOSSY_KEY)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return midgame_solo_enter(w, agent, MIDGAME_BOSS_BRYOPHYTA, MIDGAME_BRYO_ENTRY_X, MIDGAME_BRYO_ENTRY_Y);
}

static inline int world_skotizo_enter(World* w, uint32_t agent) {
    if (agent >= w->agent_count) return 0;
    if (!midgame_consume_inv_item(w, agent, MIDGAME_OBJ_DARK_TOTEM)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return midgame_solo_enter(w, agent, MIDGAME_BOSS_SKOTIZO, MIDGAME_SKOT_ENTRY_X, MIDGAME_SKOT_ENTRY_Y);
}

static inline int world_muspah_enter(World* w, uint32_t agent) {
    if (agent >= w->agent_count) return 0;
    if (osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_SECRETSOFTHENORTH) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return midgame_solo_enter(w, agent, MIDGAME_BOSS_MUSPAH, MIDGAME_MUSPAH_ENTRY_X, MIDGAME_MUSPAH_ENTRY_Y);
}

static inline int world_muspah_apply_corruption(World* w, uint32_t agent) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb || agent >= w->agent_count || mb->solo_of[agent] == MIDGAME_NO_SLOT) return 0;
    MidgameSoloInstance* si = &mb->solo[mb->solo_of[agent]];
    if (si->boss_kind != MIDGAME_BOSS_MUSPAH || si->muspah_phase != MUSPAH_PHASE_SHIELD) return 0;
    si->muspah_corrupt_ticks = 4;
    si->muspah_corrupt_clock = w->tick + 1u;
    return 1;
}

static inline int world_amoxliatl_enter(World* w, uint32_t agent) {
    if (agent >= w->agent_count) return 0;
    if (osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_HEARTOFDARKNESS) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return midgame_solo_enter(w, agent, MIDGAME_BOSS_AMOXLIATL, MIDGAME_AMOX_ENTRY_X, MIDGAME_AMOX_ENTRY_Y);
}

static inline int world_demonic_gorilla_enter(World* w, uint32_t agent) {
    if (agent >= w->agent_count) return 0;
    if (osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_MONKEYMADNESS2) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return midgame_solo_enter(w, agent, MIDGAME_BOSS_DEMONIC_GORILLA, MIDGAME_DG_ENTRY_X, MIDGAME_DG_ENTRY_Y);
}

static inline int world_tormented_demon_enter(World* w, uint32_t agent) {
    if (agent >= w->agent_count) return 0;
    if (osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_WHILEGUTHIXSLEEPS) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    return midgame_solo_enter(w, agent, MIDGAME_BOSS_TORMENTED_DEMON, MIDGAME_TD_ENTRY_X, MIDGAME_TD_ENTRY_Y);
}

__attribute__((cold, noinline)) static void midgame_roll_solo_loot(World* w, MidgameSoloInstance* si, uint32_t tile) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t ag = si->agent;
    uint8_t bk = si->boss_kind;
    mb->kills[bk]++;
    mb->kc[bk][ag]++;

    uint64_t r0 = world_rng(w->seed, w->tick, ag, MIDGAME_RNG_BASE + 100 + bk * 10u);
    uint64_t r1 = world_rng(w->seed, w->tick, ag, MIDGAME_RNG_BASE + 101 + bk * 10u);
    uint64_t r2 = world_rng(w->seed, w->tick, ag, MIDGAME_RNG_BASE + 102 + bk * 10u);
    uint64_t r3 = world_rng(w->seed, w->tick, ag, MIDGAME_RNG_BASE + 103 + bk * 10u);
    uint64_t r4 = world_rng(w->seed, w->tick, ag, MIDGAME_RNG_BASE + 104 + bk * 10u);

    switch (bk) {
        case MIDGAME_BOSS_OBOR: {
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_BIG_BONES, 1, tile, 0);
            if (!world_rng_below(r0, 118)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_HILL_GIANT_CLUB, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else {
                static const uint16_t O[8] = {1147, 1163, 1303, 1373, 1201, 1079, 560, 995};
                static const uint32_t Q[8] = {1, 1, 1, 1, 1, 1, 50, 15000};
                uint32_t p = world_rng_below(r1, 8);
                world_boss_loot_drop_at(w, ag, O[p], Q[p], tile, 0);
            }
            if (!world_rng_below(r2, 16)) world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_CLUE_BEGINNER, 1, tile, 0);
            break;
        }
        case MIDGAME_BOSS_BRYOPHYTA: {
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_BIG_BONES, 1, tile, 0);
            if (!world_rng_below(r0, 118)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_BRYO_ESSENCE, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else {
                static const uint16_t O[8] = {1303, 1147, 1113, 1079, 561, 563, 560, 995};
                static const uint32_t Q[8] = {1, 1, 1, 1, 100, 100, 100, 10000};
                uint32_t p = world_rng_below(r1, 8);
                world_boss_loot_drop_at(w, ag, O[p], Q[p], tile, 0);
            }
            if (!world_rng_below(r2, 16)) world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_CLUE_BEGINNER, 1, tile, 0);
            break;
        }
        case MIDGAME_BOSS_SKOTIZO: {
            /* 100% Infernal ashes, 100% Ancient shards (1..5), 100% Hard Clue! */
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_INFERNAL_ASHES, 1, tile, 0);
            uint32_t sr = world_rng_below(r0, 100);
            uint32_t shards = sr < 5 ? 5u : sr < 15 ? 4u : sr < 30 ? 3u : sr < 55 ? 2u : 1u;
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_ANCIENT_SHARD, shards, tile, 0);
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_CLUE_HARD, 1, tile, 0);
            if (!world_rng_below(r1, 25)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_DARK_CLAW, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            }
            if (!world_rng_below(r2, 1000)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_UNCUT_ONYX, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            }
            if (!world_rng_below(r3, 200)) world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_JAR_OF_DARKNESS, 1, tile, 0);
            if (!world_rng_below(r4, 65)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_PET_SKOTOS, 1, tile, 0);
                mb->pets_dropped[bk]++;
            }
            static const uint16_t O[8] = {452, 566, 560, 565, 1128, 1202, 1632, 1392};
            static const uint32_t Q[8] = {40, 450, 500, 450, 3, 3, 10, 25};
            uint32_t p = world_rng_below(r1 >> 16, 8);
            world_boss_loot_drop_at(w, ag, O[p], Q[p], tile, 0);
            break;
        }
        case MIDGAME_BOSS_MUSPAH: {
            uint32_t ess = 540u + world_rng_below(r0, 1461);
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_ANCIENT_ESSENCE, ess, tile, 0);
            if (!world_rng_below(r1, 100)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_VENATOR_SHARD, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            }
            if (!world_rng_below(r2, 50)) world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_ANCIENT_ICON, 1, tile, 0);
            if (!world_rng_below(r3, 25)) world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_FROZEN_CACHE, 1, tile, 0);
            if (w->tick >= si->kill_start_tick && (w->tick - si->kill_start_tick) < 300u)
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_CHARGED_ICE, 1, tile, 0);
            if (!world_rng_below(r4, 2500)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_PET_MUPHIN, 1, tile, 0);
                mb->pets_dropped[bk]++;
            }
            /* Authentic Muspah double loot rolls */
            static const uint16_t O[10] = {4585, 4087, 1202, 454, 445, 450, 452, 2, 566, 385};
            static const uint32_t Q[10] = {1, 1, 3, 180, 180, 25, 18, 500, 450, 4};
            uint32_t p0 = world_rng_below(r0 >> 20, 10);
            uint32_t p1 = world_rng_below(r2 >> 20, 10);
            world_boss_loot_drop_at(w, ag, O[p0], Q[p0], tile, 0);
            world_boss_loot_drop_at(w, ag, O[p1], Q[p1], tile, 0);
            break;
        }
        case MIDGAME_BOSS_AMOXLIATL: {
            uint32_t tears = 40u + world_rng_below(r0, 41);
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_FROZEN_TEAR, tears, tile, 0);
            if (!world_rng_below(r1, 100)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_GLACIAL_TEMOTLI, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            }
            if (!world_rng_below(r2, 25)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_PENDANT_OF_ATES, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            }
            if (!world_rng_below(r3, 3000)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_PET_MOXI, 1, tile, 0);
                mb->pets_dropped[bk]++;
            }
            static const uint16_t O[8] = {555, 560, 565, 566, 450, 452, 454, 995};
            static const uint32_t Q[8] = {400, 100, 80, 60, 15, 3, 75, 10000};
            uint32_t p = world_rng_below(r4, 8);
            world_boss_loot_drop_at(w, ag, O[p], Q[p], tile, 0);
            break;
        }
        case MIDGAME_BOSS_DEMONIC_GORILLA: {
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_MALICIOUS_ASHES, 1, tile, 0);
            if (!world_rng_below(r0, 300)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_ZENYTE_SHARD, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else if (!world_rng_below(r1, 500)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_BALLISTA_LIMBS, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else if (!world_rng_below(r2, 500)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_BALLISTA_SPRING, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else if (!world_rng_below(r3, 750)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_LIGHT_FRAME, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else if (!world_rng_below(r4, 1500)) {
                uint16_t rare = (r4 & 1u) ? MIDGAME_OBJ_HEAVY_FRAME : MIDGAME_OBJ_MONKEY_TAIL;
                world_boss_loot_drop_at(w, ag, rare, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else {
                static const uint16_t O[8] = {1079, 1093, 1113, 4587, 563, 560, 9144, 995};
                static const uint32_t Q[8] = {1, 1, 1, 1, 60, 60, 125, 10000};
                uint32_t p = world_rng_below(r1 >> 16, 8);
                world_boss_loot_drop_at(w, ag, O[p], Q[p], tile, 0);
            }
            if (!world_rng_below(r0 >> 20, 100)) world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_CLUE_HARD, 1, tile, 0);
            break;
        }
        case MIDGAME_BOSS_TORMENTED_DEMON: {
            world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_INFERNAL_ASHES, 1, tile, 0);
            if (!world_rng_below(r0, 500)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_TORMENTED_SYNAPSE, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else if (!world_rng_below(r1, 500)) {
                world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_BURNING_CLAW, 1, tile, 0);
                mb->uniques_dropped[bk]++;
            } else {
                static const uint16_t O[8] = {1127, 1201, 1215, 1392, 566, 562, 560, 995};
                static const uint32_t Q[8] = {1, 1, 1, 3, 125, 250, 100, 15000};
                uint32_t p = world_rng_below(r2, 8);
                world_boss_loot_drop_at(w, ag, O[p], Q[p], tile, 0);
            }
            if (!world_rng_below(r3, 128)) world_boss_loot_drop_at(w, ag, MIDGAME_OBJ_CLUE_ELITE, 1, tile, 0);
            break;
        }
        default: break;
    }
}

/* ============================================================================
   PER-BOSS TICK LOGIC
   ============================================================================ */

static inline void midgame_obor_tick(World* w, MidgameSoloInstance* si) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t bi = mb->npcs[si->boss_slot].world_idx;
    if (w->tick < si->action_clock) return;
    si->action_clock = w->tick + 6u;
    si->obor_atk_count++;
    WorldAgent* a = &w->agents[si->agent];
    const WorldNpc* bn = &w->npcs[bi];
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 20);
    OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);

    if (dist <= 1 && (si->obor_atk_count % 3u) == 0u) {
        /* Knockback stomp: push player up to 2 tiles away + 2t stun */
        int dx = (a->p.x > bn->x) - (a->p.x < bn->x);
        int dy = (a->p.y > bn->y) - (a->p.y < bn->y);
        if (!dx && !dy) dy = 1;
        int nx = a->p.x, ny = a->p.y;
        for (int step = 0; step < 2; step++) {
            int tx = nx + dx, ty = ny + dy;
            if (tx >= MIDGAME_OBOR_X0 && tx <= MIDGAME_OBOR_X1 && ty >= MIDGAME_OBOR_Y0 && ty <= MIDGAME_OBOR_Y1 &&
                world_boss_tile_open(w, tx, ty, 0))
                nx = tx, ny = ty;
        }
        if (nx != a->p.x || ny != a->p.y) w_teleport(w, si->agent, osrs_world_pack_tile((uint32_t)nx, (uint32_t)ny, 0));
        a->frozen_until = w->tick + 2u;
        si->obor_knockbacks++;
        if (oh != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_OBOR.att_level,
                                                    MIDGAME_STATS_OBOR.att_bonus_melee, ATTACK_STYLE_MELEE,
                                                    MELEE_STYLE_CRUSH, 26, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
        }
    } else if (dist > 1 || (si->obor_atk_count % 2u) == 0u) {
        /* Ranged ground slam */
        si->obor_ranged_slams++;
        if (oh != PRAYER_PROTECT_RANGED) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_OBOR.ranged_level,
                                                    MIDGAME_STATS_OBOR.att_bonus_ranged, ATTACK_STYLE_RANGED, 0, 26, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
        }
    } else {
        if (oh != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_OBOR.att_level,
                                                    MIDGAME_STATS_OBOR.att_bonus_melee, ATTACK_STYLE_MELEE,
                                                    MELEE_STYLE_CRUSH, 22, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
        }
    }
}

static inline void midgame_bryo_spawn_growthlings(World* w, MidgameSoloInstance* si) {
    static const int16_t GPOS[3][2] = {{3217, 9931}, {3223, 9931}, {3220, 9937}};
    for (int g = 0; g < 3; g++) {
        if (si->helper_slot[g] != MIDGAME_NO_SLOT) continue;
        si->helper_slot[g] = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_BRYO_GROWTHLING, (uint8_t)g, si->solo_idx, 0,
                                               MIDGAME_NPC_GROWTHLING, GPOS[g][0], GPOS[g][1], 0, 1,
                                               20, &MIDGAME_STATS_TRIVIAL, 1);
        si->bryo_growth_alive++;
        si->bryo_growths_spawned++;
    }
}

static inline void midgame_bryo_tick(World* w, MidgameSoloInstance* si) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t bi = mb->npcs[si->boss_slot].world_idx;
    uint16_t hp = w->combat.npc[bi].hp;
    if (!(si->bryo_spawn_mask & 1u) && hp <= (MIDGAME_BRYO_MAX_HP * 7u) / 10u) {
        si->bryo_spawn_mask |= 1u;
        midgame_bryo_spawn_growthlings(w, si);
    } else if (!(si->bryo_spawn_mask & 2u) && si->bryo_growth_alive == 0 && hp <= (MIDGAME_BRYO_MAX_HP * 35u) / 100u) {
        si->bryo_spawn_mask |= 2u;
        midgame_bryo_spawn_growthlings(w, si);
    }

    if (w->tick < si->action_clock) return;
    si->action_clock = w->tick + 6u;
    WorldAgent* a = &w->agents[si->agent];
    const WorldNpc* bn = &w->npcs[bi];
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 30);
    OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);

    if (dist <= 1 && encounter_rand_int(&st, 2) == 0) {
        if (oh != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_BRYOPHYTA.att_level, 0,
                                                    ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, 16, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
        }
    } else {
        if (oh != PRAYER_PROTECT_MAGIC) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_BRYOPHYTA.magic_level, 0,
                                                    ATTACK_STYLE_MAGIC, 0, 16, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
            if (dmg > 0) world_toxin_poison_agent(w, si->agent, 8);
        }
    }
}

static inline int midgame_skot_active_altars(const MidgameSoloInstance* si) {
    int n = 0;
    for (int k = 0; k < 4; k++)
        if (si->skot_altar_alive_mask & (1u << k)) n++;
    return n;
}

static inline void midgame_skot_tick(World* w, MidgameSoloInstance* si) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t bi = mb->npcs[si->boss_slot].world_idx;
    WorldAgent* a = &w->agents[si->agent];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 40);

    /* Periodically awaken an inactive altar */
    if (w->tick >= si->skot_altar_clock) {
        si->skot_altar_clock = w->tick + 12u;
        for (int k = 0; k < 4; k++) {
            if (si->skot_altar_alive_mask & (1u << k)) continue;
            si->helper_slot[k] = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_SKOTIZO_ALTAR, (uint8_t)k, si->solo_idx, 0,
                                                   MIDGAME_SKOT_ALTAR_NPC[k], MIDGAME_SKOT_ALTAR_POS[k][0], MIDGAME_SKOT_ALTAR_POS[k][1],
                                                   0, 1, 100, &MIDGAME_STATS_TRIVIAL, 1);
            si->skot_altar_alive_mask |= (uint8_t)(1u << k);
            si->skot_altars_awakened++;
            break;
        }
    }

    /* Below 50% HP: summon Dark Ankou + Reanimated Demon Spawn (dedicated slots, never collide with altars!) */
    if (!si->skot_spawns_done && w->combat.npc[bi].hp <= MIDGAME_SKOT_MAX_HP / 2u) {
        si->skot_spawns_done = 1;
        si->skot_ankou_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_SKOTIZO_ANKOU, 0, si->solo_idx, 0,
                                                MIDGAME_NPC_SKOTIZO_ANKOU, MIDGAME_SKOT_BOSS_X - 3, MIDGAME_SKOT_BOSS_Y - 2,
                                                0, 1, 60, &MIDGAME_STATS_SKOTIZO_MINION, 1);
        si->skot_minion_clock[0] = w->tick + 4u;
        si->skot_spawns_summoned++;
        si->skot_spawn_slot = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_SKOTIZO_SPAWN, 0, si->solo_idx, 0,
                                                MIDGAME_NPC_SKOTIZO_SPAWN, MIDGAME_SKOT_BOSS_X + 5, MIDGAME_SKOT_BOSS_Y - 2,
                                                0, 1, 60, &MIDGAME_STATS_SKOTIZO_MINION, 1);
        si->skot_minion_clock[1] = w->tick + 4u;
        si->skot_spawns_summoned++;
    }

    /* Minions attack (accuracy vs player Defence) */
    if (si->skot_ankou_slot != MIDGAME_NO_SLOT && mb->npcs[si->skot_ankou_slot].active && w->tick >= si->skot_minion_clock[0]) {
        si->skot_minion_clock[0] = w->tick + 4u;
        if (osrs_prayer_overhead(a->c.prayers_on) != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_SKOTIZO_MINION.att_level, 0,
                                                    ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, 14, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, mb->npcs[si->skot_ankou_slot].world_idx, 1);
        }
    }
    if (si->skot_spawn_slot != MIDGAME_NO_SLOT && mb->npcs[si->skot_spawn_slot].active && w->tick >= si->skot_minion_clock[1]) {
        si->skot_minion_clock[1] = w->tick + 4u;
        if (osrs_prayer_overhead(a->c.prayers_on) != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_SKOTIZO_MINION.att_level, 0,
                                                    ATTACK_STYLE_MELEE, MELEE_STYLE_SLASH, 14, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, mb->npcs[si->skot_spawn_slot].world_idx, 1);
        }
    }

    if (w->tick < si->action_clock) return;
    si->action_clock = w->tick + 6u;
    const WorldNpc* bn = &w->npcs[bi];
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
    if (dist <= 1 && encounter_rand_int(&st, 2) == 0) {
        if (oh != PRAYER_PROTECT_MELEE) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_SKOTIZO.att_level,
                                                    MIDGAME_STATS_SKOTIZO.att_bonus_melee, ATTACK_STYLE_MELEE,
                                                    MELEE_STYLE_SLASH, 38, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
        }
    } else {
        if (oh != PRAYER_PROTECT_MAGIC) {
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_SKOTIZO.magic_level,
                                                    MIDGAME_STATS_SKOTIZO.att_bonus_magic, ATTACK_STYLE_MAGIC, 0, 38, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
        }
    }
}

static inline int midgame_muspah_has_spike(const MidgameSoloInstance* si, int x, int y) {
    for (uint8_t k = 0; k < si->muspah_spike_n; k++)
        if ((int)si->muspah_spike_x[k] == x && (int)si->muspah_spike_y[k] == y) return 1;
    return 0;
}

static inline void midgame_muspah_add_spike(MidgameSoloInstance* si, uint16_t x, uint16_t y) {
    if (si->muspah_spike_n >= MIDGAME_MUSPAH_SPIKE_MAX) return;
    if (midgame_muspah_has_spike(si, (int)x, (int)y)) return;
    si->muspah_spike_x[si->muspah_spike_n] = x;
    si->muspah_spike_y[si->muspah_spike_n] = y;
    si->muspah_spike_n++;
}

/** True when any static spike provides blast cover between Muspah's center and player (outer 16 tiles of 5x5 ok, inner 3x3 excluded). */
static inline int midgame_muspah_is_covered(const WorldNpc* bn, const MidgameSoloInstance* si, int px, int py) {
    int bx = (int)bn->x + 2, by = (int)bn->y + 2;
    int vx = px - bx, vy = py - by;
    int64_t v_sq = (int64_t)vx * vx + (int64_t)vy * vy;
    if (v_sq == 0) return 0;
    for (uint8_t k = 0; k < si->muspah_spike_n; k++) {
        int sx = (int)si->muspah_spike_x[k], sy = (int)si->muspah_spike_y[k];
        if (sx >= (int)bn->x + 1 && sx <= (int)bn->x + 3 && sy >= (int)bn->y + 1 && sy <= (int)bn->y + 3) continue;
        int ux = sx - bx, uy = sy - by;
        int64_t u_sq = (int64_t)ux * ux + (int64_t)uy * uy;
        if (u_sq == 0 || u_sq >= v_sq) continue;
        int64_t dot = (int64_t)ux * vx + (int64_t)uy * vy;
        int64_t past = (int64_t)(px - sx) * ux + (int64_t)(py - sy) * uy;
        int64_t cross = (int64_t)ux * vy - (int64_t)uy * vx;
        if (dot > 0 && past > 0 && cross * cross <= v_sq) return 1;
    }
    return 0;
}

static inline void midgame_muspah_start_homing_wave(World* w, MidgameSoloInstance* si) {
    si->muspah_hspike_spawn_left = 4;
    si->muspah_hspike_next_spawn = w->tick + 3u;
}

static inline void midgame_muspah_set_form(World* w, MidgameSoloInstance* si, uint8_t phase) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    MidgameNpc* nn = &mb->npcs[si->boss_slot];
    uint32_t bi = nn->world_idx;
    uint32_t ok = bi - w->s->npc_spawn_count;
    si->muspah_phase = phase;
    si->muspah_phase_dmg = 0;
    si->muspah_phase_clock = w->tick + 15u;
    w->owned[ok].move = (phase == MUSPAH_PHASE_MELEE) ? OSRS_WORLD_MOVE_NORMAL : OSRS_WORLD_MOVE_NOMOVE;
    if (phase == MUSPAH_PHASE_RANGED) {
        nn->stats = MIDGAME_STATS_MUSPAH_RANGED;
        nn->attackable = 1;
        world_npc_show(w, bi, MIDGAME_NPC_MUSPAH_RANGED);
    } else if (phase == MUSPAH_PHASE_MELEE) {
        nn->stats = MIDGAME_STATS_MUSPAH_MELEE;
        nn->attackable = 1;
        world_npc_show(w, bi, MIDGAME_NPC_MUSPAH_MELEE);
    } else if (phase == MUSPAH_PHASE_TELEPORT) {
        /* Authentic OSRS: Teleport/lightning form (12082) stays attackable for 20 ticks with Ranged stats */
        nn->stats = MIDGAME_STATS_MUSPAH_RANGED;
        nn->attackable = 1;
        si->muspah_tele_end = w->tick + MIDGAME_MUSPAH_TELE_TICKS;
        si->muspah_tele_move_clock = w->tick + 4u;
        si->muspah_tele_phases++;
        midgame_muspah_start_homing_wave(w, si);
        world_npc_show(w, bi, MIDGAME_NPC_MUSPAH_TELEPORT);
    } else if (phase == MUSPAH_PHASE_SHIELD) {
        nn->stats = MIDGAME_STATS_MUSPAH_RANGED;
        nn->attackable = 1;
        si->muspah_shield = MIDGAME_MUSPAH_SHIELD_HP;
        /* Guarantee cover spike exists + telegraph 11-tick corruption blast shockwave */
        const WorldNpc* bn = &w->npcs[bi];
        if (si->muspah_spike_n == 0) midgame_muspah_add_spike(si, (uint16_t)(bn->x + 5), (uint16_t)(bn->y + 2));
        si->muspah_blast_active = 1;
        si->muspah_blast_tick = w->tick + MIDGAME_MUSPAH_BLAST_DELAY;
        si->muspah_blasts_fired++;
        midgame_muspah_start_homing_wave(w, si);
        world_npc_show(w, bi, MIDGAME_NPC_MUSPAH_SHIELD);
    } else {
        nn->stats = MIDGAME_STATS_MUSPAH_FINAL;
        nn->attackable = 1;
        world_npc_show(w, bi, MIDGAME_NPC_MUSPAH_FINAL);
    }
}

static inline void midgame_muspah_tick(World* w, MidgameSoloInstance* si) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    const MidgameNpc* bnn = &mb->npcs[si->boss_slot];
    uint32_t bi = bnn->world_idx;
    WorldNpc* bn = &w->npcs[bi];
    WorldAgent* a = &w->agents[si->agent];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 50);

    /* Corruption DoT against Prayer Shield */
    if (si->muspah_phase == MUSPAH_PHASE_SHIELD && si->muspah_corrupt_ticks > 0 && w->tick >= si->muspah_corrupt_clock) {
        si->muspah_corrupt_clock = w->tick + 4u;
        si->muspah_corrupt_ticks--;
        uint16_t d = si->muspah_shield < 5u ? si->muspah_shield : 5u;
        si->muspah_shield = (uint16_t)(si->muspah_shield - d);
        si->muspah_shield_corrupt_dmg += d;
        if (si->muspah_shield == 0) midgame_muspah_set_form(w, si, MUSPAH_PHASE_FINAL);
    }

    /* Spawn 4 homing spikes on consecutive ticks (+3t from wave start, 34t lifetime) */
    if (si->muspah_hspike_spawn_left > 0 && w->tick >= si->muspah_hspike_next_spawn) {
        static const int8_t HS_OFF[4][2] = {{-1, 2}, {5, 2}, {2, -1}, {2, 5}};
        int idx = 4 - (int)si->muspah_hspike_spawn_left;
        si->muspah_hspike_spawn_left--;
        si->muspah_hspike_next_spawn = w->tick + 1u;
        int sx = (int)bn->x + HS_OFF[idx][0];
        int sy = (int)bn->y + HS_OFF[idx][1];
        if (sx < MIDGAME_MUSPAH_X0 + 1) sx = MIDGAME_MUSPAH_X0 + 1;
        if (sx > MIDGAME_MUSPAH_X1 - 1) sx = MIDGAME_MUSPAH_X1 - 1;
        if (sy < MIDGAME_MUSPAH_Y0 + 1) sy = MIDGAME_MUSPAH_Y0 + 1;
        if (sy > MIDGAME_MUSPAH_Y1 - 1) sy = MIDGAME_MUSPAH_Y1 - 1;
        si->muspah_hspike_x[idx] = (uint16_t)sx;
        si->muspah_hspike_y[idx] = (uint16_t)sy;
        si->muspah_hspike_life[idx] = MIDGAME_MUSPAH_HSPIKE_LIFE;
    }

    /* Advance active homing spikes: 1 tile every 2 ticks, cardinal greedy toward player; solidify at 0 */
    int spike_hit = 0;
    for (int h = 0; h < 4; h++) {
        if (!si->muspah_hspike_life[h]) continue;
        if ((si->muspah_hspike_life[h] & 1u) == 0u) {
            int hx = (int)si->muspah_hspike_x[h], hy = (int)si->muspah_hspike_y[h];
            int dx = a->p.x - hx, dy = a->p.y - hy;
            int sx = 0, sy = 0;
            if (dx != 0 || dy != 0) {
                if (abs(dx) >= abs(dy)) sx = dx > 0 ? 1 : -1;
                else sy = dy > 0 ? 1 : -1;
            }
            int nx = hx + sx, ny = hy + sy;
            if ((sx || sy) && nx >= MIDGAME_MUSPAH_X0 && nx <= MIDGAME_MUSPAH_X1 &&
                ny >= MIDGAME_MUSPAH_Y0 && ny <= MIDGAME_MUSPAH_Y1 &&
                world_boss_tile_open(w, nx, ny, 0) && !midgame_muspah_has_spike(si, nx, ny)) {
                si->muspah_hspike_x[h] = (uint16_t)nx;
                si->muspah_hspike_y[h] = (uint16_t)ny;
            }
        }
        if (a->p.x == (int)si->muspah_hspike_x[h] && a->p.y == (int)si->muspah_hspike_y[h]) spike_hit = 1;
        if (--si->muspah_hspike_life[h] == 0)
            midgame_muspah_add_spike(si, si->muspah_hspike_x[h], si->muspah_hspike_y[h]);
    }

    /* Static spike tile damage check */
    if (!spike_hit) {
        for (uint8_t k = 0; k < si->muspah_spike_n; k++) {
            if (a->p.x == (int)si->muspah_spike_x[k] && a->p.y == (int)si->muspah_spike_y[k]) {
                spike_hit = 1;
                break;
            }
        }
    }
    if (spike_hit) {
        world_boss_damage_agent(w, si->agent, 14 + (int)encounter_rand_int(&st, 7), bi, 1);
        si->muspah_spikes_hit++;
    }

    /* Resolve 11-tick Corruption Blast shockwave (max 80, hide behind spikes!) */
    if (si->muspah_blast_active && w->tick >= si->muspah_blast_tick) {
        si->muspah_blast_active = 0;
        if (midgame_muspah_is_covered(bn, si, a->p.x, a->p.y)) {
            si->muspah_blasts_blocked++;
        } else {
            int dmg = 1 + (int)encounter_rand_int(&st, 80);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
            si->muspah_blasts_hit++;
        }
    }

    /* Resolve in-flight Muspah projectiles (prayer checked ON IMPACT: +2t Ranged max 61, +4t Magic max 72) */
    for (int k = 0; k < 4; k++) {
        if (!si->muspah_proj[k].active || w->tick < si->muspah_proj[k].land_tick) continue;
        si->muspah_proj[k].active = 0;
        uint8_t sty = si->muspah_proj[k].style;
        OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
        if (oh != midgame_req_prayer(sty)) {
            int att_lvl = sty == ATTACK_STYLE_MAGIC ? bnn->stats.magic_level : bnn->stats.ranged_level;
            int att_bonus = sty == ATTACK_STYLE_MAGIC ? bnn->stats.att_bonus_magic : bnn->stats.att_bonus_ranged;
            int dmg = world_boss_npc_roll_hit_agent(w, si->agent, att_lvl, att_bonus, (AttackStyle)sty, 0,
                                                    si->muspah_proj[k].max_hit, 0, &st);
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
            if (si->muspah_phase == MUSPAH_PHASE_SHIELD && dmg > 0 && si->muspah_shield < MIDGAME_MUSPAH_SHIELD_HP) {
                /* Soul Split heals Prayer Shield on unprayed hits */
                uint16_t heal = (uint16_t)(dmg / 2);
                uint32_t ns = (uint32_t)si->muspah_shield + heal;
                si->muspah_shield = (uint16_t)(ns > MIDGAME_MUSPAH_SHIELD_HP ? MIDGAME_MUSPAH_SHIELD_HP : ns);
            }
        }
    }

    /* Teleport phase progression (20 ticks, attackable, teleports around arena every 4t) */
    if (si->muspah_phase == MUSPAH_PHASE_TELEPORT) {
        if (w->tick >= si->muspah_tele_end) {
            midgame_muspah_set_form(w, si, si->muspah_prev_form == MUSPAH_PHASE_RANGED ? MUSPAH_PHASE_MELEE : MUSPAH_PHASE_RANGED);
            midgame_muspah_add_spike(si, (uint16_t)a->p.x, (uint16_t)a->p.y);
            si->muspah_switches++;
        } else if (w->tick >= si->muspah_tele_move_clock) {
            si->muspah_tele_move_clock = w->tick + 4u;
            int tx = MIDGAME_MUSPAH_X0 + 2 + (int)encounter_rand_int(&st, MIDGAME_MUSPAH_X1 - MIDGAME_MUSPAH_X0 - 8);
            int ty = MIDGAME_MUSPAH_Y0 + 2 + (int)encounter_rand_int(&st, MIDGAME_MUSPAH_Y1 - MIDGAME_MUSPAH_Y0 - 8);
            if (world_boss_tile_open(w, tx, ty, 0)) world_boss_move_npc(w, bi, tx, ty, 1);
        }
        return;
    }

    /* Periodic Ranged <-> Melee form switch before Shield phase */
    if ((si->muspah_phase == MUSPAH_PHASE_RANGED || si->muspah_phase == MUSPAH_PHASE_MELEE) &&
        w->tick >= si->muspah_phase_clock) {
        midgame_muspah_add_spike(si, (uint16_t)a->p.x, (uint16_t)a->p.y);
        midgame_muspah_set_form(w, si, si->muspah_phase == MUSPAH_PHASE_RANGED ? MUSPAH_PHASE_MELEE : MUSPAH_PHASE_RANGED);
        si->muspah_switches++;
    }

    /* Melee form chases player via world_boss_step_toward; chase immunity deals 0 dmg when closing gap >= 2 tiles */
    int dist_before = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    if (si->muspah_phase == MUSPAH_PHASE_MELEE && dist_before > 1) {
        world_boss_step_toward(w, bi, a->p.x, a->p.y, 1, 0);
    }

    if (w->tick < si->action_clock) return;
    /* Cadence: Ranged 6t; Melee, Shield, Final 5t */
    uint32_t cadence = (si->muspah_phase == MUSPAH_PHASE_RANGED) ? 6u : 5u;

    if (si->muspah_phase == MUSPAH_PHASE_MELEE) {
        int dist_after = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
        if (dist_after <= 1) {
            si->action_clock = w->tick + cadence;
            if (dist_before >= 2) {
                /* Authentic OSRS chase immunity: closing a >=2 tile gap on the attack tick deals 0 damage */
                world_boss_damage_agent(w, si->agent, 0, bi, 1);
            } else {
                int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_MUSPAH_MELEE.att_level,
                                                        MIDGAME_STATS_MUSPAH_MELEE.att_bonus_melee, ATTACK_STYLE_MELEE,
                                                        MELEE_STYLE_CRUSH, 68, 25, &st);
                world_boss_damage_agent(w, si->agent, dmg, bi, 1);
            }
        }
        return;
    }

    si->action_clock = w->tick + cadence;
    /* Ranged / Shield / Final forms fire telegraphed Ranged (+2t, max 61) or Magic special (+4t, max 72) */
    uint8_t sty = (uint8_t)(encounter_rand_int(&st, 3) == 0 ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED);
    for (int k = 0; k < 4; k++) {
        if (!si->muspah_proj[k].active) {
            si->muspah_proj[k].land_tick = w->tick + (sty == ATTACK_STYLE_MAGIC ? 4u : 2u);
            si->muspah_proj[k].style = sty;
            si->muspah_proj[k].max_hit = (uint8_t)(sty == ATTACK_STYLE_MAGIC ? 72 : 61);
            si->muspah_proj[k].active = 1;
            si->muspah_proj[k].corrupt = (uint8_t)(sty == ATTACK_STYLE_MAGIC);
            break;
        }
    }
    if (si->muspah_phase == MUSPAH_PHASE_FINAL) {
        /* Growing spikes in Post-Shield phase */
        midgame_muspah_add_spike(si, (uint16_t)a->p.x, (uint16_t)a->p.y);
    }
}

static inline void midgame_amox_tick(World* w, MidgameSoloInstance* si) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t bi = mb->npcs[si->boss_slot].world_idx;
    WorldAgent* a = &w->agents[si->agent];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 60);

    /* Falling Icicle resolution (1-tile dodge) */
    if (si->amox_icicle_active && w->tick >= si->amox_icicle_tick) {
        si->amox_icicle_active = 0;
        if (a->p.x == (int)si->amox_icicle_x && a->p.y == (int)si->amox_icicle_y) {
            world_boss_damage_agent(w, si->agent, 16 + (int)encounter_rand_int(&st, 9), bi, 1);
            si->amox_icicles_hit++;
        } else {
            si->amox_icicles_dodged++;
        }
    }

    /* Unstable Ice Block detonation fuse */
    if (si->amox_ice_alive > 0 && w->tick >= si->amox_ice_fuse_tick) {
        int survived = 0;
        for (int k = 0; k < 3; k++) {
            if (si->helper_slot[k] == MIDGAME_NO_SLOT || !mb->npcs[si->helper_slot[k]].active) continue;
            survived++;
            midgame_despawn_slot(w, si->helper_slot[k]);
            si->helper_slot[k] = MIDGAME_NO_SLOT;
        }
        si->amox_ice_alive = 0;
        if (survived > 0) {
            si->amox_blocks_detonated += (uint32_t)survived;
            world_boss_damage_agent(w, si->agent, survived * 22, bi, 1);
            world_boss_heal_npc(w, bi, survived * 15, MIDGAME_AMOX_MAX_HP);
        }
    }

    if (w->tick < si->action_clock) return;
    si->action_clock = w->tick + 8u; /* Authentic Amoxliatl attack speed: 8 ticks */
    si->amox_atk_count++;

    /* Every 4th attack: spawn 3 Unstable Ice Blocks (10t fuse) */
    if ((si->amox_atk_count % 4u) == 0u && si->amox_ice_alive == 0) {
        static const int16_t IPOS[3][2] = {{1366, 4510}, {1368, 4512}, {1366, 4513}};
        for (int k = 0; k < 3; k++) {
            si->helper_slot[k] = midgame_spawn_npc(w, si->agent, MIDGAME_ROLE_AMOX_ICE, (uint8_t)k, si->solo_idx, 0,
                                                   MIDGAME_NPC_AMOX_ICE, IPOS[k][0], IPOS[k][1], 0, 1,
                                                   10, &MIDGAME_STATS_TRIVIAL, 1);
            si->amox_ice_alive++;
            si->amox_blocks_spawned++;
        }
        si->amox_ice_fuse_tick = w->tick + 10u;
    }

    /* Every 2nd attack: Falling Icicle telegraph (2t) */
    if ((si->amox_atk_count % 2u) == 0u) {
        si->amox_icicle_active = 1;
        si->amox_icicle_x = (uint16_t)a->p.x;
        si->amox_icicle_y = (uint16_t)a->p.y;
        si->amox_icicle_tick = w->tick + 2u;
        si->amox_icicles_fired++;
    }

    /* Standard Magic attack (accuracy vs player Defence) */
    if (osrs_prayer_overhead(a->c.prayers_on) != PRAYER_PROTECT_MAGIC) {
        int dmg = world_boss_npc_roll_hit_agent(w, si->agent, MIDGAME_STATS_AMOXLIATL.magic_level,
                                                MIDGAME_STATS_AMOXLIATL.att_bonus_magic, ATTACK_STYLE_MAGIC, 0, 25, 0, &st);
        world_boss_damage_agent(w, si->agent, dmg, bi, 1);
    }
}

static inline void midgame_dg_tick(World* w, MidgameSoloInstance* si) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t bi = mb->npcs[si->boss_slot].world_idx;
    const WorldNpc* bn = &w->npcs[bi];
    WorldAgent* a = &w->agents[si->agent];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 70);

    /* Boulder drop resolution (1-tile dodge) */
    if (si->dg_boulder_active && w->tick >= si->dg_boulder_tick) {
        si->dg_boulder_active = 0;
        if (a->p.x == (int)si->dg_boulder_x && a->p.y == (int)si->dg_boulder_y) {
            int dmg = a->p.current[OSRS_SKILL_HITPOINTS] / 3;
            if (dmg < 15) dmg = 15;
            if (dmg > 33) dmg = 33;
            world_boss_damage_agent(w, si->agent, dmg, bi, 1);
            si->dg_boulders_hit++;
        } else {
            si->dg_boulders_dodged++;
        }
    }

    /* Chase into melee range when using Melee style */
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    if (si->dg_atk_style == ATTACK_STYLE_MELEE && dist > 1) {
        world_boss_step_toward(w, bi, a->p.x, a->p.y, 1, 0);
        dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    }

    if (w->tick < si->action_clock) return;

    /* Melee attack strictly requires dist <= 1 */
    if (si->dg_atk_style == ATTACK_STYLE_MELEE && dist > 1) return;
    si->action_clock = w->tick + 5u;

    /* Non-melee boulder drop every 3rd ranged/magic attack */
    if (si->dg_atk_style != ATTACK_STYLE_MELEE) {
        si->dg_nonmelee_count++;
        if ((si->dg_nonmelee_count % 3u) == 0u && !si->dg_boulder_active) {
            si->dg_boulder_active = 1;
            si->dg_boulder_x = (uint16_t)a->p.x;
            si->dg_boulder_y = (uint16_t)a->p.y;
            si->dg_boulder_tick = w->tick + 3u;
            si->dg_boulders_fired++;
            return;
        }
    }

    int att_lvl = si->dg_atk_style == ATTACK_STYLE_MELEE ? MIDGAME_STATS_DG.att_level
                : si->dg_atk_style == ATTACK_STYLE_RANGED ? MIDGAME_STATS_DG.ranged_level
                                                          : MIDGAME_STATS_DG.magic_level;
    int att_bonus = si->dg_atk_style == ATTACK_STYLE_MELEE ? MIDGAME_STATS_DG.att_bonus_melee
                  : si->dg_atk_style == ATTACK_STYLE_RANGED ? MIDGAME_STATS_DG.att_bonus_ranged
                                                            : MIDGAME_STATS_DG.att_bonus_magic;
    int dmg = world_boss_npc_roll_hit_agent(w, si->agent, att_lvl, att_bonus, (AttackStyle)si->dg_atk_style,
                                            MELEE_STYLE_CRUSH, 30, 0, &st);
    if (dmg > 0) {
        world_boss_damage_agent(w, si->agent, dmg, bi, 1);
        si->dg_zero_count = 0;
    } else {
        /* Authentic Demonic Gorilla 3-miss style switch! */
        si->dg_zero_count++;
        if (si->dg_zero_count >= 3u) {
            si->dg_zero_count = 0;
            uint8_t next = (uint8_t)((si->dg_atk_style + 1u + (uint8_t)encounter_rand_int(&st, 2)) % 3u);
            si->dg_atk_style = next;
            si->dg_style_switches++;
        }
    }
}

static inline void midgame_td_tick(World* w, MidgameSoloInstance* si) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint32_t bi = mb->npcs[si->boss_slot].world_idx;
    const WorldNpc* bn = &w->npcs[bi];
    WorldAgent* a = &w->agents[si->agent];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, MIDGAME_RNG_BASE + 80);

    /* Re-raise Fire Shield when punish window ends */
    if (!si->td_shield_active && w->tick > si->td_punish_until) {
        si->td_shield_active = 1;
        si->td_punish_used = 0;
        world_npc_show(w, bi, MIDGAME_NPC_TD_SHIELD);
    }

    /* Resolve Fire-Bomb AoE */
    if (si->td_bomb_n && w->tick >= si->td_bomb_tick) {
        int hit = 0;
        for (uint8_t k = 0; k < si->td_bomb_n; k++)
            if (a->p.x == (int)si->td_bomb_x[k] && a->p.y == (int)si->td_bomb_y[k]) { hit = 1; break; }
        if (hit) {
            world_boss_damage_agent(w, si->agent, 22 + (int)encounter_rand_int(&st, 14), bi, 1);
            si->td_bombs_hit++;
        } else {
            si->td_bombs_dodged++;
        }
        si->td_bomb_n = 0;
    }

    /* Chase into melee range when using Melee style */
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    if (si->td_atk_style == ATTACK_STYLE_MELEE && dist > 1) {
        world_boss_step_toward(w, bi, a->p.x, a->p.y, 1, 0);
        dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    }

    if (w->tick < si->action_clock) return;

    /* Every 5th attack: Bind + Fire-Bomb AoE + drop Fire Shield (100% accuracy punish window!) + style switch */
    if (((si->td_atk_count + 1u) % 5u) == 0u) {
        si->action_clock = w->tick + 5u;
        si->td_atk_count++;
        a->frozen_until = w->tick + 2u;
        si->td_bomb_n = 3;
        si->td_bomb_x[0] = (uint16_t)a->p.x;       si->td_bomb_y[0] = (uint16_t)a->p.y;
        si->td_bomb_x[1] = (uint16_t)(a->p.x + 1); si->td_bomb_y[1] = (uint16_t)(a->p.y + 1);
        si->td_bomb_x[2] = (uint16_t)(a->p.x - 1); si->td_bomb_y[2] = (uint16_t)(a->p.y - 1);
        si->td_bomb_tick = w->tick + 3u;
        si->td_bombs_fired++;

        si->td_shield_active = 0;
        si->td_punish_used = 0;
        si->td_punish_until = w->tick + 8u;
        si->td_shield_drops++;
        world_npc_show(w, bi, MIDGAME_NPC_TD_UNSHIELDED);

        si->td_atk_style = (uint8_t)((si->td_atk_style + 1u + (uint8_t)encounter_rand_int(&st, 2)) % 3u);
        si->td_style_switches++;
        return;
    }

    /* Standard Melee attack strictly requires dist <= 1 */
    if (si->td_atk_style == ATTACK_STYLE_MELEE && dist > 1) return;
    si->action_clock = w->tick + 5u;
    si->td_atk_count++;

    OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
    if (oh != midgame_req_prayer(si->td_atk_style)) {
        int att_lvl = si->td_atk_style == ATTACK_STYLE_MELEE ? MIDGAME_STATS_TD.att_level
                    : si->td_atk_style == ATTACK_STYLE_RANGED ? MIDGAME_STATS_TD.ranged_level
                                                              : MIDGAME_STATS_TD.magic_level;
        int att_bonus = si->td_atk_style == ATTACK_STYLE_MELEE ? MIDGAME_STATS_TD.att_bonus_melee
                      : si->td_atk_style == ATTACK_STYLE_RANGED ? MIDGAME_STATS_TD.att_bonus_ranged
                                                                : MIDGAME_STATS_TD.att_bonus_magic;
        int dmg = world_boss_npc_roll_hit_agent(w, si->agent, att_lvl, att_bonus, (AttackStyle)si->td_atk_style,
                                                MELEE_STYLE_CRUSH, 31, 0, &st);
        world_boss_damage_agent(w, si->agent, dmg, bi, 1);
    }
}

/* ============================================================================
   ENGINE & COMBAT HOOKS
   ============================================================================ */

static inline const OsrsNpcCombat* world_midgame_npc_combat(const World* w, uint32_t i) {
    const struct WorldMidgameBoss* mb = w->midgame_boss;
    uint8_t slot = midgame_slot_of(mb, w, i);
    if (slot == MIDGAME_NO_SLOT) world_abort("world_midgame_npc_combat: unowned npc");
    return &mb->npcs[slot].stats;
}

static inline uint8_t world_midgame_npc_attack_op(const World* w, uint32_t i) {
    const struct WorldMidgameBoss* mb = w->midgame_boss;
    uint8_t slot = midgame_slot_of(mb, w, i);
    return (slot != MIDGAME_NO_SLOT && mb->npcs[slot].attackable) ? 2 : 0;
}

static inline int world_midgame_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    const struct WorldMidgameBoss* mb = w->midgame_boss;
    uint8_t slot = midgame_slot_of(mb, w, i);
    if (slot == MIDGAME_NO_SLOT || !mb->npcs[slot].active || !mb->npcs[slot].attackable) return 0;
    return world_midgame_can_target(w, agent, i);
}

static inline int world_midgame_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint8_t slot = midgame_slot_of(mb, w, i);
    if (slot == MIDGAME_NO_SLOT || !mb->npcs[slot].active) return damage;
    MidgameNpc* nn = &mb->npcs[slot];
    const WorldAgent* a = &w->agents[agent];
    nn->last_hit_style = (uint8_t)style;
    nn->last_hit_flags = 0;

    if (nn->role == MIDGAME_ROLE_SCURRIUS_BOSS) {
        if (midgame_is_rat_bone_weapon(a) && damage > 0) return damage + 10;
        return damage;
    }
    if (nn->role == MIDGAME_ROLE_SCURRIUS_RAT) {
        if (midgame_is_rat_bone_weapon(a)) return 15;
        return damage;
    }
    if (nn->role == MIDGAME_ROLE_BRYO_BOSS && nn->inst_slot < MIDGAME_MAX_SOLO) {
        MidgameSoloInstance* si = &mb->solo[nn->inst_slot];
        if (si->bryo_growth_alive > 0) {
            si->bryo_immune_hits++;
            return 0;
        }
        return damage;
    }
    if (nn->role == MIDGAME_ROLE_SKOTIZO_ALTAR && nn->inst_slot < MIDGAME_MAX_SOLO) {
        if (midgame_is_arclight_or_emberlight(a)) {
            mb->solo[nn->inst_slot].skot_altars_oneshot++;
            return 100;
        }
        return damage;
    }
    if (nn->role == MIDGAME_ROLE_SKOTIZO_BOSS && nn->inst_slot < MIDGAME_MAX_SOLO) {
        int d = damage;
        int db_pct = midgame_demonbane_pct(a);
        if (db_pct > 0 && d > 0) d = (d * (100 + db_pct)) / 100;
        int active = midgame_skot_active_altars(&mb->solo[nn->inst_slot]);
        static const int SCALE[5] = {100, 80, 60, 40, 25};
        return (d * SCALE[active < 5 ? active : 4]) / 100;
    }
    if (nn->role == MIDGAME_ROLE_MUSPAH_BOSS && nn->inst_slot < MIDGAME_MAX_SOLO) {
        MidgameSoloInstance* si = &mb->solo[nn->inst_slot];
        if (si->muspah_phase == MUSPAH_PHASE_SHIELD) {
            if (a->c.prayers_on & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE)) nn->last_hit_flags |= 1u;
            if (style == ATTACK_STYLE_RANGED && world_gear_fam(a, OSRS_WEARPOS_QUIVER) == WGF_SAPPHIRE_BOLTS_E)
                nn->last_hit_flags |= 2u;
        }
        return damage;
    }
    if (nn->role == MIDGAME_ROLE_AMOX_BOSS) {
        /* Authentic Amoxliatl flat armour -2: +2 bonus damage on positive hits */
        return damage > 0 ? damage + 2 : 0;
    }
    if (nn->role == MIDGAME_ROLE_AMOX_ICE) {
        if (style == ATTACK_STYLE_MELEE) return 10;
        return damage;
    }
    if (nn->role == MIDGAME_ROLE_DG_BOSS && nn->inst_slot < MIDGAME_MAX_SOLO) {
        MidgameSoloInstance* si = &mb->solo[nn->inst_slot];
        if (style == (int)si->dg_protect_style) return 0;
        int db_pct = midgame_demonbane_pct(a);
        if (db_pct > 0 && damage > 0) return (damage * (100 + db_pct)) / 100;
        return damage;
    }
    if (nn->role == MIDGAME_ROLE_TD_BOSS && nn->inst_slot < MIDGAME_MAX_SOLO) {
        MidgameSoloInstance* si = &mb->solo[nn->inst_slot];
        if (style == (int)si->td_protect_style) return 0;
        int db_pct = midgame_demonbane_pct(a);
        if (!si->td_shield_active && w->tick <= si->td_punish_until && !si->td_punish_used) {
            /* 100% accuracy punish window when Fire Shield drops! */
            si->td_punish_used = 1;
            si->td_punish_hits++;
            int floor_d = max_hit / 2;
            if (floor_d < 10) floor_d = 10;
            int d = damage < floor_d ? floor_d : damage;
            d = (d * 5) / 4;
            if (db_pct > 0) d = (d * (100 + db_pct)) / 100;
            return d;
        }
        if (si->td_shield_active) {
            if (db_pct > 0) return damage > 0 ? (damage * (100 + db_pct)) / 100 : 0;
            return (damage * 4) / 5;
        }
        return (db_pct > 0 && damage > 0) ? (damage * (100 + db_pct)) / 100 : damage;
    }
    return damage;
}

static inline void world_midgame_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    uint8_t slot = midgame_slot_of(mb, w, i);
    if (slot == MIDGAME_NO_SLOT || !mb->npcs[slot].active) return;
    MidgameNpc* nn = &mb->npcs[slot];
    WorldNpcCombat* c = &w->combat.npc[i];
    int damage = hit->damage;

    if (nn->role == MIDGAME_ROLE_SCURRIUS_BOSS) {
        MidgameScurriusState* ss = nn->is_shared_scurr ? &mb->scurr_pub : &mb->solo[nn->inst_slot].scurr;
        int dealt = world_boss_damage_npc(w, i, damage);
        ss->dmg[agent] += (uint32_t)dealt;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
        if (!c->hp) {
            uint32_t tile = osrs_world_pack_tile((uint32_t)w->agents[agent].p.x, (uint32_t)w->agents[agent].p.y, 0);
            midgame_scurr_roll_loot(w, ss, nn->is_shared_scurr ? WORLD_NO_AGENT : mb->solo[nn->inst_slot].agent, tile);
            midgame_scurr_despawn(w, ss);
            ss->active = 1;
            ss->respawn_tick = w->tick + 12u;
            if (!nn->is_shared_scurr) mb->solo[nn->inst_slot].boss_slot = MIDGAME_NO_SLOT, mb->solo[nn->inst_slot].respawn_tick = w->tick + 12u;
        }
        return;
    }
    if (nn->role == MIDGAME_ROLE_SCURRIUS_RAT) {
        MidgameScurriusState* ss = nn->is_shared_scurr ? &mb->scurr_pub : &mb->solo[nn->inst_slot].scurr;
        world_boss_land_weapon_hit(w, agent, i, damage);
        if (!c->hp) {
            int sub = nn->sub_idx;
            midgame_despawn_slot(w, slot);
            ss->rat_slot[sub] = MIDGAME_NO_SLOT;
        }
        return;
    }

    if (nn->inst_slot >= MIDGAME_MAX_SOLO) return;
    MidgameSoloInstance* si = &mb->solo[nn->inst_slot];
    if (nn->role == MIDGAME_ROLE_BRYO_GROWTHLING || nn->role == MIDGAME_ROLE_SKOTIZO_ALTAR ||
        nn->role == MIDGAME_ROLE_AMOX_ICE) {
        if (nn->role == MIDGAME_ROLE_BRYO_GROWTHLING && !midgame_agent_has_growthling_tool(&w->agents[agent]) &&
            damage >= (int)c->hp)
            damage = (int)c->hp > 1 ? (int)c->hp - 1 : 0;
        world_boss_land_weapon_hit(w, agent, i, damage);
        if (c->hp) return;
        int role = nn->role, sub = nn->sub_idx;
        midgame_despawn_slot(w, slot);
        si->helper_slot[sub] = MIDGAME_NO_SLOT;
        if (role == MIDGAME_ROLE_BRYO_GROWTHLING) {
            if (si->bryo_growth_alive > 0) si->bryo_growth_alive--;
        } else if (role == MIDGAME_ROLE_SKOTIZO_ALTAR) {
            si->skot_altar_alive_mask &= (uint8_t)~(1u << sub);
        } else {
            if (si->amox_ice_alive > 0) si->amox_ice_alive--;
            si->amox_blocks_shattered++;
        }
        return;
    }
    if (nn->role == MIDGAME_ROLE_SKOTIZO_SPAWN || nn->role == MIDGAME_ROLE_SKOTIZO_ANKOU) {
        world_boss_land_weapon_hit(w, agent, i, damage);
        if (!c->hp) {
            int is_ankou = (nn->role == MIDGAME_ROLE_SKOTIZO_ANKOU);
            midgame_despawn_slot(w, slot);
            if (is_ankou) si->skot_ankou_slot = MIDGAME_NO_SLOT;
            else si->skot_spawn_slot = MIDGAME_NO_SLOT;
        }
        return;
    }

    /* Phantom Muspah Prayer Shield & Phase transitions */
    if (nn->role == MIDGAME_ROLE_MUSPAH_BOSS) {
        if (si->muspah_phase == MUSPAH_PHASE_SHIELD) {
            uint16_t shield_dmg = 0;
            if ((nn->last_hit_flags & 1u) && damage > 0) {
                uint16_t sm = (uint16_t)(damage / 4);
                if (sm < 1u) sm = 1u;
                shield_dmg = (uint16_t)(shield_dmg + sm);
                si->muspah_shield_smite_dmg += sm;
            }
            if (nn->last_hit_flags & 2u) {
                uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, MIDGAME_RNG_BASE + 55);
                if (encounter_rand_int(&st, 4) == 0) {
                    shield_dmg = (uint16_t)(shield_dmg + 25u);
                    si->muspah_shield_sapphire_procs++;
                }
            }
            if (shield_dmg > si->muspah_shield) shield_dmg = si->muspah_shield;
            si->muspah_shield = (uint16_t)(si->muspah_shield - shield_dmg);
            world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, shield_dmg, WORLD_SWING_WEAPON, 0, 0);
            if (si->muspah_shield == 0) midgame_muspah_set_form(w, si, MUSPAH_PHASE_FINAL);
            return;
        }
        int dealt = damage < (int)c->hp ? damage : (int)c->hp;
        if (!si->muspah_shield_done && (int)c->hp - dealt < (MIDGAME_MUSPAH_SHIELD_TRIG_HP - 1) &&
            c->hp >= MIDGAME_MUSPAH_SHIELD_TRIG_HP) {
            dealt = (int)c->hp - (MIDGAME_MUSPAH_SHIELD_TRIG_HP - 1);
        }
        c->hp = (uint16_t)(c->hp - dealt);
        if (dealt > 0) world_npc_damaged_set(w, i);
        /* Damage dealt during Teleport phase reduces HP without counting toward next form swap */
        if (si->muspah_phase != MUSPAH_PHASE_TELEPORT)
            si->muspah_phase_dmg = (uint16_t)(si->muspah_phase_dmg + dealt);
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);

        if (!si->muspah_shield_done && c->hp < MIDGAME_MUSPAH_SHIELD_TRIG_HP) {
            si->muspah_shield_done = 1;
            midgame_muspah_set_form(w, si, MUSPAH_PHASE_SHIELD);
            return;
        }
        if (!si->muspah_tele_done && c->hp <= 550u) {
            si->muspah_tele_done = 1;
            si->muspah_prev_form = si->muspah_phase;
            midgame_muspah_set_form(w, si, MUSPAH_PHASE_TELEPORT);
            return;
        }
        if ((si->muspah_phase == MUSPAH_PHASE_RANGED || si->muspah_phase == MUSPAH_PHASE_MELEE) &&
            si->muspah_phase_dmg >= 100u) {
            midgame_muspah_add_spike(si, (uint16_t)w->agents[agent].p.x, (uint16_t)w->agents[agent].p.y);
            midgame_muspah_set_form(w, si, si->muspah_phase == MUSPAH_PHASE_RANGED ? MUSPAH_PHASE_MELEE : MUSPAH_PHASE_RANGED);
            si->muspah_switches++;
            return;
        }
        if (!c->hp) {
            uint32_t tile = osrs_world_pack_tile((uint32_t)w->agents[agent].p.x, (uint32_t)w->agents[agent].p.y, 0);
            midgame_roll_solo_loot(w, si, tile);
            midgame_solo_despawn_npcs(w, si);
            si->respawn_tick = w->tick + 12u;
        }
        return;
    }

    /* Standard solo boss hit (Obor, Bryophyta, Skotizo, Amoxliatl, Demonic Gorilla, Tormented Demon) */
    int dealt = world_boss_land_weapon_hit(w, agent, i, damage);

    if (nn->role == MIDGAME_ROLE_DG_BOSS && dealt > 0 && c->hp > 0) {
        si->dg_dmg_taken = (uint16_t)(si->dg_dmg_taken + dealt);
        if (si->dg_dmg_taken >= 50u) {
            si->dg_dmg_taken = 0;
            si->dg_protect_style = nn->last_hit_style;
            si->dg_prayer_switches++;
            world_npc_show(w, i, midgame_dg_id_for_protect(si->dg_protect_style));
        }
    } else if (nn->role == MIDGAME_ROLE_TD_BOSS && dealt > 0 && c->hp > 0) {
        si->td_dmg_taken = (uint16_t)(si->td_dmg_taken + dealt);
        if (si->td_dmg_taken >= 150u) {
            si->td_dmg_taken = 0;
            si->td_protect_style = nn->last_hit_style;
            si->td_prayer_switches++;
        }
    }

    if (!c->hp) {
        uint32_t tile = osrs_world_pack_tile((uint32_t)w->agents[agent].p.x, (uint32_t)w->agents[agent].p.y, 0);
        midgame_roll_solo_loot(w, si, tile);
        midgame_solo_despawn_npcs(w, si);
        /* Obor, Bryophyta, and Skotizo are 1-key/1-totem single-kill instances: never respawn boss! */
        if (si->boss_kind != MIDGAME_BOSS_OBOR &&
            si->boss_kind != MIDGAME_BOSS_BRYOPHYTA &&
            si->boss_kind != MIDGAME_BOSS_SKOTIZO)
            si->respawn_tick = w->tick + 12u;
    }
}

/** Redirects instanced/keyed arena death graves outside the arena so gravestones are never stranded.
    Works whether called before or after world_midgame_on_agent_death. */
static inline int world_midgame_grave_tile(const World* w, uint32_t agent, uint32_t* grave_tile) {
    if (!w || !grave_tile || agent >= w->agent_count) return 0;
    const WorldAgent* a = &w->agents[agent];
    const struct WorldMidgameBoss* mb = w->midgame_boss;
    int kind = -1;
    if (mb && mb->solo_of[agent] != MIDGAME_NO_SLOT) {
        kind = (int)mb->solo[mb->solo_of[agent]].boss_kind;
    } else if (mb && mb->scurr_pub.in_lair[agent]) {
        kind = MIDGAME_BOSS_SCURRIUS;
    } else {
        for (int k = 0; k < MIDGAME_BOSS_COUNT; k++)
            if (midgame_in_arena(a, (uint8_t)k)) { kind = k; break; }
    }
    if (kind < 0) return 0;
    switch (kind) {
        case MIDGAME_BOSS_SCURRIUS: *grave_tile = osrs_world_pack_tile(MIDGAME_SCURR_EXIT_X, MIDGAME_SCURR_EXIT_Y, 0); return 1;
        case MIDGAME_BOSS_OBOR: *grave_tile = osrs_world_pack_tile(MIDGAME_OBOR_EXIT_X, MIDGAME_OBOR_EXIT_Y, 0); return 1;
        case MIDGAME_BOSS_BRYOPHYTA: *grave_tile = osrs_world_pack_tile(MIDGAME_BRYO_EXIT_X, MIDGAME_BRYO_EXIT_Y, 0); return 1;
        case MIDGAME_BOSS_SKOTIZO: *grave_tile = osrs_world_pack_tile(MIDGAME_SKOT_EXIT_X, MIDGAME_SKOT_EXIT_Y, 0); return 1;
        case MIDGAME_BOSS_MUSPAH: *grave_tile = osrs_world_pack_tile(MIDGAME_MUSPAH_EXIT_X, MIDGAME_MUSPAH_EXIT_Y, 0); return 1;
        case MIDGAME_BOSS_AMOXLIATL: *grave_tile = osrs_world_pack_tile(MIDGAME_AMOX_EXIT_X, MIDGAME_AMOX_EXIT_Y, 0); return 1;
        case MIDGAME_BOSS_DEMONIC_GORILLA: *grave_tile = osrs_world_pack_tile(MIDGAME_DG_EXIT_X, MIDGAME_DG_EXIT_Y, 0); return 1;
        case MIDGAME_BOSS_TORMENTED_DEMON: *grave_tile = osrs_world_pack_tile(MIDGAME_TD_EXIT_X, MIDGAME_TD_EXIT_Y, 0); return 1;
        default: return 0;
    }
}

static inline void world_midgame_on_agent_death(World* w, uint32_t agent) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb) return;
    if (mb->scurr_pub.in_lair[agent]) world_scurrius_leave_public(w, agent, 0);
    if (mb->solo_of[agent] != MIDGAME_NO_SLOT) world_midgame_solo_leave(w, agent, 0);
}

static inline int midgame_cast_corruption(World* w, uint32_t agent, int greater) {
    WorldAgent* a = &w->agents[agent];
    int req_lvl = greater ? 85 : 64;
    uint32_t req_soul = greater ? 3u : 2u;
    if (a->p.current[OSRS_SKILL_MAGIC] < req_lvl) {
        w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
        return 0;
    }
    if (w_inv_count(w, agent, MIDGAME_OBJ_BLOOD_RUNE) < 1u || w_inv_count(w, agent, MIDGAME_OBJ_SOUL_RUNE) < req_soul) {
        w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
        return 0;
    }
    if (!world_muspah_apply_corruption(w, agent)) return 0;
    w_inv_del(w, agent, MIDGAME_OBJ_BLOOD_RUNE, 1u);
    w_inv_del(w, agent, MIDGAME_OBJ_SOUL_RUNE, req_soul);
    return 1;
}

static inline uint16_t world_midgame_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    /* Arceuus Lesser/Greater Corruption cast on Phantom Muspah (works at OP or AP spell range) */
    if (t->kind == WORLD_TARGET_NPC && __builtin_expect(w->midgame_boss != NULL, 0) &&
        t->op == WORLD_OP_SPELL &&
        (t->use_obj == MIDGAME_SPELL_LESSER_CORRUPTION || t->use_obj == MIDGAME_SPELL_GREATER_CORRUPTION) &&
        world_midgame_owns_npc(w, t->handle))
        return WORLD_SCRIPT_MIDGAME_BOSS;
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_IF && t->type == WORLD_MODAL_NONE && t->handle == MIDGAME_BUTTON_CORRUPTION &&
        __builtin_expect(w->midgame_boss != NULL, 0))
        return WORLD_SCRIPT_MIDGAME_BOSS;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == MIDGAME_LOC_SCURRIUS_BARS || cid == MIDGAME_LOC_SCURRIUS_EXIT ||
            cid == MIDGAME_LOC_SCURRIUS_FOOD_1 || cid == MIDGAME_LOC_SCURRIUS_FOOD_2 ||
            cid == MIDGAME_LOC_OBOR_GATE_R || cid == MIDGAME_LOC_OBOR_GATE_L ||
            cid == MIDGAME_LOC_OBOR_EXIT_R || cid == MIDGAME_LOC_OBOR_EXIT_L || cid == MIDGAME_LOC_OBOR_ROCKS ||
            cid == MIDGAME_LOC_BRYO_GATE || cid == MIDGAME_LOC_BRYO_EXIT || cid == MIDGAME_LOC_BRYO_LOGS ||
            cid == MIDGAME_LOC_SKOTIZO_ALTAR || cid == MIDGAME_LOC_SKOTIZO_PORTAL ||
            cid == MIDGAME_LOC_MUSPAH_ENTRY || cid == MIDGAME_LOC_MUSPAH_EXIT || cid == MIDGAME_LOC_MUSPAH_ESCAPE ||
            cid == MIDGAME_LOC_AMOX_EXIT || cid == MIDGAME_LOC_AMOX_TABLET ||
            cid == MIDGAME_LOC_DG_ROPE || cid == MIDGAME_LOC_TD_HOLE)
            return WORLD_SCRIPT_MIDGAME_BOSS;
    }
    if (t->kind == WORLD_TARGET_NPC && __builtin_expect(w->midgame_boss != NULL, 0) &&
        t->op == WORLD_OP_USE &&
        (midgame_is_axe_or_secateurs_obj(t->use_obj) || t->use_obj == MIDGAME_OBJ_SOUL_RUNE) &&
        world_midgame_owns_npc(w, t->handle))
        return WORLD_SCRIPT_MIDGAME_BOSS;
    return WORLD_SCRIPT_NONE;
}

__attribute__((cold, noinline)) static void world_midgame_script(World* w, uint32_t agent, const WorldTarget* t) {
    if (t->kind == WORLD_TARGET_IF && t->type == WORLD_MODAL_NONE && t->handle == MIDGAME_BUTTON_CORRUPTION) {
        int greater = w->agents[agent].p.current[OSRS_SKILL_MAGIC] >= 85 && w_inv_count(w, agent, MIDGAME_OBJ_SOUL_RUNE) >= 3u;
        (void)midgame_cast_corruption(w, agent, greater);
        return;
    }
    if (t->kind == WORLD_TARGET_NPC && t->op == WORLD_OP_SPELL) {
        if (t->use_obj == MIDGAME_SPELL_GREATER_CORRUPTION) (void)midgame_cast_corruption(w, agent, 1);
        else if (t->use_obj == MIDGAME_SPELL_LESSER_CORRUPTION) (void)midgame_cast_corruption(w, agent, 0);
        return;
    }
    if (t->kind == WORLD_TARGET_NPC && t->op == WORLD_OP_USE) {
        struct WorldMidgameBoss* mb = w->midgame_boss;
        uint8_t slot = mb ? midgame_slot_of(mb, w, t->handle) : MIDGAME_NO_SLOT;
        if (slot != MIDGAME_NO_SLOT && mb->npcs[slot].active) {
            if (mb->npcs[slot].role == MIDGAME_ROLE_MUSPAH_BOSS && t->use_obj == MIDGAME_OBJ_SOUL_RUNE) {
                int greater = w->agents[agent].p.current[OSRS_SKILL_MAGIC] >= 85 && w_inv_count(w, agent, MIDGAME_OBJ_SOUL_RUNE) >= 3u;
                (void)midgame_cast_corruption(w, agent, greater);
                return;
            }
            /* Using secateurs/axe directly on a 1 HP Growthling kills it cleanly */
            if (mb->npcs[slot].role == MIDGAME_ROLE_BRYO_GROWTHLING && w->combat.npc[t->handle].hp <= 1u) {
                MidgameSoloInstance* si = &mb->solo[mb->npcs[slot].inst_slot];
                int sub = mb->npcs[slot].sub_idx;
                midgame_despawn_slot(w, slot);
                si->helper_slot[sub] = MIDGAME_NO_SLOT;
                if (si->bryo_growth_alive > 0) si->bryo_growth_alive--;
            }
        }
        return;
    }
    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    if (cid == MIDGAME_LOC_SCURRIUS_BARS) {
        (void)world_scurrius_enter(w, agent, t->op == 2 ? 1 : 0);
    } else if (cid == MIDGAME_LOC_SCURRIUS_EXIT) {
        if (w->midgame_boss && w->midgame_boss->solo_of[agent] != MIDGAME_NO_SLOT) world_midgame_solo_leave(w, agent, 1);
        else world_scurrius_leave_public(w, agent, 1);
    } else if (cid == MIDGAME_LOC_SCURRIUS_FOOD_1 || cid == MIDGAME_LOC_SCURRIUS_FOOD_2) {
        (void)world_scurrius_eat_food_pile(w, agent);
    } else if (cid == MIDGAME_LOC_OBOR_GATE_R || cid == MIDGAME_LOC_OBOR_GATE_L) {
        (void)world_obor_enter(w, agent);
    } else if (cid == MIDGAME_LOC_OBOR_EXIT_R || cid == MIDGAME_LOC_OBOR_EXIT_L) {
        world_midgame_solo_leave(w, agent, 1);
    } else if (cid == MIDGAME_LOC_OBOR_ROCKS) {
        const WorldAgent* a = &w->agents[agent];
        if (a->p.y >= 9806) w_teleport(w, agent, osrs_world_pack_tile(MIDGAME_OBOR_ENTRY_X, MIDGAME_OBOR_ENTRY_Y, 0));
        else w_teleport(w, agent, osrs_world_pack_tile(3091, 9807, 0));
    } else if (cid == MIDGAME_LOC_BRYO_GATE) {
        (void)world_bryophyta_enter(w, agent);
    } else if (cid == MIDGAME_LOC_BRYO_EXIT) {
        world_midgame_solo_leave(w, agent, 1);
    } else if (cid == MIDGAME_LOC_BRYO_LOGS) {
        if (!midgame_agent_has_growthling_tool(&w->agents[agent]))
            w_inv_add(w, agent, MIDGAME_OBJ_BRONZE_AXE, 1);
    } else if (cid == MIDGAME_LOC_SKOTIZO_ALTAR) {
        (void)world_skotizo_enter(w, agent);
    } else if (cid == MIDGAME_LOC_SKOTIZO_PORTAL) {
        world_midgame_solo_leave(w, agent, 1);
    } else if (cid == MIDGAME_LOC_MUSPAH_ENTRY) {
        (void)world_muspah_enter(w, agent);
    } else if (cid == MIDGAME_LOC_MUSPAH_EXIT || cid == MIDGAME_LOC_MUSPAH_ESCAPE) {
        world_midgame_solo_leave(w, agent, 1);
    } else if (cid == MIDGAME_LOC_AMOX_EXIT) {
        world_midgame_solo_leave(w, agent, 1);
    } else if (cid == MIDGAME_LOC_AMOX_TABLET) {
        (void)world_amoxliatl_enter(w, agent);
    } else if (cid == MIDGAME_LOC_DG_ROPE) {
        if (w->midgame_boss && w->midgame_boss->solo_of[agent] != MIDGAME_NO_SLOT) world_midgame_solo_leave(w, agent, 1);
        else (void)world_demonic_gorilla_enter(w, agent);
    } else if (cid == MIDGAME_LOC_TD_HOLE) {
        if (w->midgame_boss && w->midgame_boss->solo_of[agent] != MIDGAME_NO_SLOT) world_midgame_solo_leave(w, agent, 1);
        else (void)world_tormented_demon_enter(w, agent);
    }
}

__attribute__((cold, noinline)) static void world_midgame_tick(World* w) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb) return;
    if (mb->scurr_pub.active) midgame_scurr_tick_state(w, &mb->scurr_pub, WORLD_NO_AGENT, MIDGAME_NO_SLOT);
    for (int s = 0; s < MIDGAME_MAX_SOLO; s++) {
        MidgameSoloInstance* si = &mb->solo[s];
        if (!si->active) continue;
        WorldAgent* a = &w->agents[si->agent];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !midgame_in_arena(a, si->boss_kind)) {
            world_midgame_solo_leave(w, si->agent, 0);
            continue;
        }
        if (si->boss_kind == MIDGAME_BOSS_SCURRIUS) {
            midgame_scurr_tick_state(w, &si->scurr, si->agent, (uint8_t)s);
            si->boss_slot = si->scurr.boss_slot;
            continue;
        }
        if (si->boss_slot == MIDGAME_NO_SLOT) {
            if (si->respawn_tick && w->tick >= si->respawn_tick) {
                si->respawn_tick = 0;
                midgame_solo_spawn_boss(w, si);
            }
            continue;
        }
        switch (si->boss_kind) {
            case MIDGAME_BOSS_OBOR: midgame_obor_tick(w, si); break;
            case MIDGAME_BOSS_BRYOPHYTA: midgame_bryo_tick(w, si); break;
            case MIDGAME_BOSS_SKOTIZO: midgame_skot_tick(w, si); break;
            case MIDGAME_BOSS_MUSPAH: midgame_muspah_tick(w, si); break;
            case MIDGAME_BOSS_AMOXLIATL: midgame_amox_tick(w, si); break;
            case MIDGAME_BOSS_DEMONIC_GORILLA: midgame_dg_tick(w, si); break;
            case MIDGAME_BOSS_TORMENTED_DEMON: midgame_td_tick(w, si); break;
            default: break;
        }
    }
}

__attribute__((cold, noinline)) static void world_midgame_agent_logout(World* w, uint32_t agent) {
    struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb) return;
    if (mb->scurr_pub.in_lair[agent]) world_scurrius_leave_public(w, agent, 1);
    if (mb->solo_of[agent] != MIDGAME_NO_SLOT) world_midgame_solo_leave(w, agent, 1);
    mb->scurr_pub.dmg[agent] = 0;
    mb->scurr_pub.food_cd_until[agent] = 0;
    for (int b = 0; b < MIDGAME_BOSS_COUNT; b++) mb->kc[b][agent] = 0;
}

__attribute__((cold, noinline)) static uint64_t world_midgame_hash(const World* w, uint64_t h) {
    const struct WorldMidgameBoss* mb = w->midgame_boss;
    if (!mb) return h;
    return osrs_world_fnv(h, mb, offsetof(struct WorldMidgameBoss, owned_map) + mb->owned_cap * sizeof(*mb->owned_map));
}

#endif
