#ifndef OSRS_WORLD_BOSS_DT2_NIGHTMARE_H
#define OSRS_WORLD_BOSS_DT2_NIGHTMARE_H

/* The Nightmare (multi-agent), Phosani's Nightmare (solo instanced), and the 4 Desert Treasure II
   Forgotten Bosses (Vardorvis, Duke Sucellus, The Leviathan, The Whisperer, all solo instanced).
   Lazily allocated on w->dt2_nm on first entry/interaction; zero overhead when w->dt2_nm == NULL. */

enum {
    DT2_MAX_NPCS = 255,
    DT2_MAX_SOLO = 16,
    DT2_NO_SLOT = 0xFF,
    DT2_RNG_BASE = 0x10B00,
    DT2_BUTTON_VARD_TENDRIL = 9400,
    DT2_LEV_STUNNED_DAMAGE_CAP = 10,

    /* Nightmare & Phosani NPC IDs (rev 241) */
    DT2_NPC_NM_P1 = 9425,
    DT2_NPC_NM_P2 = 9426,
    DT2_NPC_NM_P3 = 9427,
    DT2_NPC_NM_WEAK_P1 = 9428,
    DT2_NPC_NM_WEAK_P2 = 9429,
    DT2_NPC_NM_WEAK_P3 = 9430,
    DT2_NPC_NM_BLAST = 9431,
    DT2_NPC_NM_DYING = 9433,
    DT2_NPC_NM_SHURA = 9459,
    DT2_NPC_NM_ENTRY = 9460,

    DT2_NPC_PHOSANI_P1 = 9416,
    DT2_NPC_PHOSANI_P2 = 9417,
    DT2_NPC_PHOSANI_P3 = 9418,
    DT2_NPC_PHOSANI_P4 = 11153,
    DT2_NPC_PHOSANI_P5 = 11154,
    DT2_NPC_PHOSANI_WEAK_P1 = 9419,
    DT2_NPC_PHOSANI_WEAK_P2 = 9420,
    DT2_NPC_PHOSANI_WEAK_P3 = 9421,
    DT2_NPC_PHOSANI_WEAK_P4 = 11155,
    DT2_NPC_PHOSANI_BLAST = 9422,
    DT2_NPC_PHOSANI_DYING = 9424,
    DT2_NPC_PHOSANI_SISTER = 9473,

    DT2_NPC_TOTEM_DORMANT_0 = 9434,
    DT2_NPC_TOTEM_READY_0 = 9435,
    DT2_NPC_TOTEM_CHARGED_0 = 9436,
    DT2_NPC_TOTEM_DORMANT_1 = 9437,
    DT2_NPC_TOTEM_READY_1 = 9438,
    DT2_NPC_TOTEM_CHARGED_1 = 9439,
    DT2_NPC_TOTEM_DORMANT_2 = 9440,
    DT2_NPC_TOTEM_READY_2 = 9441,
    DT2_NPC_TOTEM_CHARGED_2 = 9442,
    DT2_NPC_TOTEM_DORMANT_3 = 9443,
    DT2_NPC_TOTEM_READY_3 = 9444,
    DT2_NPC_TOTEM_CHARGED_3 = 9445,

    DT2_NPC_NM_SLEEPWALKER = 9446,
    DT2_NPC_PHOSANI_SLEEPWALKER = 9470,
    DT2_NPC_NM_PARASITE = 9452,
    DT2_NPC_NM_PARASITE_WEAK = 9453,
    DT2_NPC_PHOSANI_PARASITE = 9468,
    DT2_NPC_PHOSANI_PARASITE_WEAK = 9469,
    DT2_NPC_NM_HUSK_MAGIC = 9454,
    DT2_NPC_NM_HUSK_RANGED = 9455,
    DT2_NPC_PHOSANI_HUSK_MAGIC = 9466,
    DT2_NPC_PHOSANI_HUSK_RANGED = 9467,

    /* DT2 Boss NPC IDs (rev 241) */
    DT2_NPC_VARDORVIS = 12223,
    DT2_NPC_VARDORVIS_HEAD = 12226,
    DT2_NPC_VARDORVIS_AXE = 12227,
    DT2_NPC_DUKE_ASLEEP = 12167,
    DT2_NPC_DUKE_AWAKE = 12191,
    DT2_NPC_LEVIATHAN = 12214,
    DT2_NPC_LEVIATHAN_PATHFINDER = 12220,
    DT2_NPC_WHISPERER = 12204,
    DT2_NPC_WHISPERER_GHOST = 12212,

    /* Arena entry/exit & prep locs (rev 241) */
    DT2_LOC_NM_BARRIER = 37730,
    DT2_LOC_PHOSANI_PORTAL = 29710,
    DT2_LOC_VARDORVIS_ENTRY = 49495,
    DT2_LOC_DUKE_GATE = 49138,
    DT2_LOC_DUKE_SALT = 47522,
    DT2_LOC_DUKE_MUSCA_1 = 47524,
    DT2_LOC_DUKE_ARDER_1 = 47528,
    DT2_LOC_DUKE_MUSCA_2 = 47532,
    DT2_LOC_DUKE_ARDER_2 = 47534,
    DT2_LOC_DUKE_VAT_EMPTY = 47536,
    DT2_LOC_DUKE_VAT_BREWING = 47537,
    DT2_LOC_DUKE_VAT_READY = 47539,
    DT2_LOC_LEVIATHAN_BOAT = 49213,
    DT2_LOC_LEVIATHAN_CLIMB = 47593,
    DT2_LOC_LEVIATHAN_EXIT = 47594,
    DT2_LOC_WHISPERER_ENTRY = 49488,
    DT2_LOC_WHISPERER_TELE = 49481,

    /* Nightmare & Phosani arena (Slepe Sisterhood Sanctuary, plane 3) */
    DT2_NM_PLANE = 3,
    DT2_NM_X0 = 3861,
    DT2_NM_X1 = 3883,
    DT2_NM_Y0 = 9940,
    DT2_NM_Y1 = 9962,
    DT2_NM_CX = 3872,
    DT2_NM_CY = 9951,
    DT2_NM_BOSS_X = 3870,
    DT2_NM_BOSS_Y = 9949,
    DT2_NM_ENTRY_X = 3872,
    DT2_NM_ENTRY_Y = 9942,
    DT2_NM_LOBBY_X = 3808,
    DT2_NM_LOBBY_Y = 9755,
    DT2_NM_LOBBY_PLANE = 1,
    DT2_NM_RETRIEVAL_FEE = 60000,
    DT2_NM_MAX_HP = 2400,
    DT2_NM_PHASE_SHIELD = 2000,
    DT2_NM_TOTEM_CHARGE = 300,
    DT2_PHOSANI_MAX_HP = 3200,
    DT2_PHOSANI_PHASE_SHIELD = 400,
    DT2_PHOSANI_TOTEM_CHARGE = 200,

    /* Vardorvis arena (The Stranglewood, plane 0) */
    DT2_VARD_X0 = 1120,
    DT2_VARD_X1 = 1138,
    DT2_VARD_Y0 = 3409,
    DT2_VARD_Y1 = 3427,
    DT2_VARD_CX = 1129,
    DT2_VARD_CY = 3418,
    DT2_VARD_BOSS_X = 1128,
    DT2_VARD_BOSS_Y = 3417,
    DT2_VARD_ENTRY_X = 1129,
    DT2_VARD_ENTRY_Y = 3410,
    DT2_VARD_EXIT_X = 1117,
    DT2_VARD_EXIT_Y = 3428,
    DT2_VARD_MAX_HP = 700,

    /* Duke Sucellus arena (Weiss Asylum / Ghorrock Prison, plane 0) */
    DT2_DUKE_X0 = 3029,
    DT2_DUKE_X1 = 3049,
    DT2_DUKE_Y0 = 6435,
    DT2_DUKE_Y1 = 6458,
    DT2_DUKE_BOSS_X = 3036,
    DT2_DUKE_BOSS_Y = 6452,
    DT2_DUKE_ENTRY_X = 3039,
    DT2_DUKE_ENTRY_Y = 6435,
    DT2_DUKE_EXIT_X = 3039,
    DT2_DUKE_EXIT_Y = 6431,
    DT2_DUKE_MAX_HP = 485,

    /* Leviathan arena (The Scar, plane 0) */
    DT2_LEV_X0 = 2070,
    DT2_LEV_X1 = 2091,
    DT2_LEV_Y0 = 6363,
    DT2_LEV_Y1 = 6381,
    DT2_LEV_BOSS_X = 2078,
    DT2_LEV_BOSS_Y = 6369,
    DT2_LEV_ENTRY_X = 2073,
    DT2_LEV_ENTRY_Y = 6372,
    DT2_LEV_EXIT_X = 2068,
    DT2_LEV_EXIT_Y = 6368,
    DT2_LEV_MAX_HP = 900,

    /* Whisperer arena (Lassar Undercity, plane 0) */
    DT2_WHISP_X0 = 2643,
    DT2_WHISP_X1 = 2669,
    DT2_WHISP_Y0 = 6353,
    DT2_WHISP_Y1 = 6394,
    DT2_WHISP_CX = 2656,
    DT2_WHISP_CY = 6368,
    DT2_WHISP_BOSS_X = 2655,
    DT2_WHISP_BOSS_Y = 6367,
    DT2_WHISP_ENTRY_X = 2656,
    DT2_WHISP_ENTRY_Y = 6384,
    DT2_WHISP_EXIT_X = 2654,
    DT2_WHISP_EXIT_Y = 6420,
    DT2_WHISP_MAX_HP = 900,

    /* Rev 241 verified Nightmare item IDs */
    DT2_OBJ_INQ_MACE = 24417,
    DT2_OBJ_INQ_HELM = 24419,
    DT2_OBJ_INQ_BODY = 24420,
    DT2_OBJ_INQ_SKIRT = 24421,
    DT2_OBJ_NM_STAFF = 24422,
    DT2_OBJ_HARM_ORB = 24511,
    DT2_OBJ_VOL_ORB = 24514,
    DT2_OBJ_ELD_ORB = 24517,
    DT2_OBJ_SLEPEY_TAB = 25837,
    DT2_OBJ_PARASITIC_EGG = 25838,
    DT2_OBJ_NM_PET = 24491,
    DT2_OBJ_SANFEW_4 = 10925,
    DT2_OBJ_SANFEW_3 = 10927,
    DT2_OBJ_SANFEW_2 = 10929,
    DT2_OBJ_SANFEW_1 = 10931,
    DT2_OBJ_RELICYM_4 = 4842,
    DT2_OBJ_RELICYM_3 = 4844,
    DT2_OBJ_RELICYM_2 = 4846,
    DT2_OBJ_RELICYM_1 = 4848,

    /* Rev 241 verified DT2 item IDs */
    DT2_OBJ_ULTOR_VESTIGE = 28285,
    DT2_OBJ_MAGUS_VESTIGE = 28281,
    DT2_OBJ_VENATOR_VESTIGE = 28283,
    DT2_OBJ_BELLATOR_VESTIGE = 28279,
    DT2_OBJ_AXE_HEAD = 28319,
    DT2_OBJ_EYE_OF_DUKE = 28321,
    DT2_OBJ_SIRENS_STAFF = 28323,
    DT2_OBJ_LEVIATHAN_LURE = 28325,
    DT2_OBJ_VIRTUS_MASK = 26241,
    DT2_OBJ_VIRTUS_TOP = 26243,
    DT2_OBJ_VIRTUS_LEGS = 26245,
    DT2_OBJ_CHROMIUM_INGOT = 28276,
    DT2_OBJ_AWAKENERS_ORB = 28334,
    DT2_OBJ_PET_BUTCH = 28248,
    DT2_OBJ_PET_BARON = 28250,
    DT2_OBJ_PET_LILVIATHAN = 28252,
    DT2_OBJ_PET_WISP = 28246,
    DT2_OBJ_BLOOD_QUARTZ = 28268,
    DT2_OBJ_ICE_QUARTZ = 28270,
    DT2_OBJ_SHADOW_QUARTZ = 28272,
    DT2_OBJ_SMOKE_QUARTZ = 28274,

    /* Duke prep & Whisperer items (rev 241) */
    DT2_OBJ_MUSCA_MUSH = 28341,
    DT2_OBJ_MUSCA_POWDER = 28342,
    DT2_OBJ_ARDER_MUSH = 28345,
    DT2_OBJ_ARDER_POWDER = 28346,
    DT2_OBJ_SALAX_SALT = 28349,
    DT2_OBJ_DUKE_POTION = 28351,
    DT2_OBJ_BLACKSTONE_FRAG = 28357,
};

typedef enum {
    DT2_BOSS_VARDORVIS = 0,
    DT2_BOSS_DUKE = 1,
    DT2_BOSS_LEVIATHAN = 2,
    DT2_BOSS_WHISPERER = 3,
    DT2_BOSS_PHOSANI = 4,
    DT2_BOSS_COUNT = 5,
} Dt2SoloBoss;

typedef enum {
    DT2_ROLE_NONE = 0,
    DT2_ROLE_NM_BOSS,
    DT2_ROLE_NM_TOTEM,
    DT2_ROLE_NM_SLEEPWALKER,
    DT2_ROLE_NM_PARASITE,
    DT2_ROLE_NM_HUSK,
    DT2_ROLE_VARD_BOSS,
    DT2_ROLE_DUKE_BOSS,
    DT2_ROLE_LEV_BOSS,
    DT2_ROLE_LEV_PATHFINDER,
    DT2_ROLE_WHISP_BOSS,
    DT2_ROLE_WHISP_GHOST,
} Dt2NpcRole;

typedef enum {
    DT2_NM_STAGE_SHIELD = 0,
    DT2_NM_STAGE_TOTEMS = 1,
    DT2_NM_STAGE_SLEEPWALKERS = 2,
    DT2_NM_STAGE_FINAL_BURN = 3,
    DT2_NM_STAGE_RESPAWN = 4,
} Dt2NmStage;

typedef enum {
    DT2_DUKE_PREP_ARDER = 0,
    DT2_DUKE_PREP_MUSCA = 1,
    DT2_DUKE_PREP_SALT = 2,
    DT2_DUKE_PREP_BREW = 3,
    DT2_DUKE_PREP_FEED = 4,
} Dt2DukePrepOp;

typedef enum {
    DT2_WHISP_SP_NONE = 0,
    DT2_WHISP_SP_PILLARS = 1,
    DT2_WHISP_SP_GHOSTS = 2,
    DT2_WHISP_SP_ORBS = 3,
} Dt2WhispSpecial;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id, max_hp;
    uint8_t role, sub_idx, inst_slot, attackable, active, is_shared_nm;
    OsrsNpcCombat stats;
} Dt2NmNpc;

/* Shared Nightmare / Phosani fight state (used for both multi-agent Nightmare and solo Phosani). */
typedef struct {
    uint8_t active, is_phosani, phase, max_phases, stage;
    uint8_t boss_slot, totem_slot[4], walker_slot[4], husk_slot[2], parasite_slot;
    uint8_t attack_count, special_idx, curse_attacks, claw_n, spore_n;
    uint8_t flower_active, flower_safe_quad, surge_active, surge_axis;
    uint8_t walkers_alive, walkers_absorbed, parasite_cured, parasite_pending;
    uint16_t shield, shield_max, totem_charge[4], totem_max;
    uint16_t claw_x[8], claw_y[8], spore_x[6], spore_y[6];
    uint16_t surge_line;
    uint32_t action_clock, claw_tick, flower_end_tick, surge_tick, blast_tick, respawn_tick;
    uint32_t parasite_tick, parasite_agent, husk_agent, spore_debuff_until[WORLD_MEGA_MAX_AGENTS];
    uint32_t dmg[WORLD_MEGA_MAX_AGENTS];
    uint8_t in_nm[WORLD_MEGA_MAX_AGENTS];
    uint32_t kills, mvp_last, claws_fired, husks_spawned, flowers_fired, curses_fired;
    uint32_t parasites_spawned, parasites_cured, spores_hit, surges_fired;
    uint32_t sleepwalkers_killed, sleepwalkers_absorbed, blasts_fired, totems_blasted;
    uint32_t uniques_dropped, orbs_dropped;
} Dt2NightmareState;

typedef struct {
    int16_t x, y;
    int8_t dx, dy;
    uint8_t active, tele_ticks, steps_left;
} Dt2VardAxe;

typedef struct {
    uint32_t land_tick;
    uint8_t style, active;
} Dt2Orb;

typedef struct {
    uint8_t active, boss_kind, solo_idx;
    uint32_t agent;
    uint8_t boss_slot, helper_slot[4];
    uint32_t action_clock, respawn_tick;

    /* Phosani's Nightmare reuses full Nightmare state */
    Dt2NightmareState phosani;

    /* Vardorvis */
    uint8_t vard_atk_count, vard_head_active, vard_head_style, vard_bleed_stacks;
    uint8_t vard_tendril_active, vard_axe_n;
    uint32_t vard_head_tick, vard_bleed_tick, vard_tendril_tick;
    Dt2VardAxe vard_axes[3];
    uint32_t vard_axes_spawned, vard_axes_hit, vard_heads_fired, vard_prayers_disabled;
    uint32_t vard_tendrils_triggered, vard_bleed_dmg, vard_healed;

    /* Duke Sucellus */
    uint8_t duke_awake, duke_potions_fed, duke_atk_count, duke_enraged;
    uint8_t duke_gaze_active, duke_vent_n;
    uint32_t duke_gaze_tick, duke_vent_end_tick;
    uint16_t duke_vent_x[4], duke_vent_y[4];
    uint32_t duke_slams, duke_gazes, duke_gaze_hits, duke_gaze_dodged, duke_vent_hits;

    /* Leviathan */
    uint8_t lev_volley_tier, lev_volley_left, lev_stunned, lev_enraged;
    uint8_t lev_weak_side, lev_spec_toggle, lev_lightning_left, lev_boulder_n;
    uint8_t lev_pf_wp, lev_pf_step_cd;
    uint32_t lev_stun_end_tick, lev_orb_next_tick, lev_boulder_tick;
    uint16_t lev_light_x, lev_light_y, lev_boulder_x[4], lev_boulder_y[4];
    Dt2Orb lev_orbs[8];
    uint32_t lev_orbs_fired, lev_orbs_blocked, lev_orbs_hit, lev_stuns, lev_weakspot_hits;
    uint32_t lev_lightning_hits, lev_boulder_hits, lev_pf_buff_hits, lev_pf_pierce_hits;

    /* Whisperer */
    int16_t whisp_sanity;
    uint8_t whisp_shadow_realm, whisp_enraged, whisp_volley_left, whisp_enrage_pair;
    uint8_t whisp_tent_n, whisp_special, whisp_sp_done_mask, whisp_pillar_best;
    uint8_t whisp_orb_n, whisp_ghost_alive;
    uint16_t whisp_tent_x[4], whisp_tent_y[4];
    uint16_t whisp_pillar_x[3], whisp_pillar_y[3], whisp_pillar_hp[3];
    uint16_t whisp_orb_x[4], whisp_orb_y[4];
    uint8_t whisp_orb_good[4], whisp_orb_used[4];
    uint32_t whisp_tent_tick, whisp_sp_tick;
    Dt2Orb whisp_orbs[6];
    uint32_t whisp_volleys, whisp_tent_hits, whisp_insanity_hits, whisp_shadow_toggles;
    uint32_t whisp_pillars_passed, whisp_ghosts_killed, whisp_orbs_collected;
} Dt2SoloInstance;

struct WorldDt2Nm {
    Dt2NmNpc npcs[DT2_MAX_NPCS];
    Dt2NightmareState nm;
    Dt2SoloInstance solo[DT2_MAX_SOLO];
    uint8_t solo_of[WORLD_MEGA_MAX_AGENTS];
    uint8_t vestige_rolls[4][WORLD_MEGA_MAX_AGENTS];
    uint32_t dt2_kc[4][WORLD_MEGA_MAX_AGENTS];
    uint32_t nm_kc[WORLD_MEGA_MAX_AGENTS];
    uint32_t phosani_kc[WORLD_MEGA_MAX_AGENTS];
    uint32_t dt2_kills[4], dt2_vestiges_dropped[4], dt2_axe_pieces_dropped[4];
    uint32_t dt2_virtus_dropped, dt2_ingots_dropped, dt2_orbs_dropped, dt2_pets_dropped;
    uint32_t owned_cap;
    /* Keep the hashed prefix aligned as it was with a separately allocated map. */
    uint16_t owned_map[] __attribute__((aligned(__alignof__(uint16_t*))));
};

static const uint16_t DT2_TOTEM_POS[4][2] = {
    {3863, 9942}, /* SW */
    {3879, 9942}, /* SE */
    {3863, 9958}, /* NW */
    {3879, 9958}, /* NE */
};

static const uint16_t DT2_TOTEM_NPC_DORMANT[4] = {9434, 9437, 9440, 9443};
static const uint16_t DT2_TOTEM_NPC_READY[4] = {9435, 9438, 9441, 9444};
static const uint16_t DT2_TOTEM_NPC_CHARGED[4] = {9436, 9439, 9442, 9445};

static const uint16_t DT2_WALKER_SPAWN[4][2] = {
    {3863, 9951}, {3881, 9951}, {3872, 9942}, {3872, 9960},
};

/* 8 perimeter waypoints clockwise around Leviathan's water pit */
static const uint16_t DT2_LEV_PF_WP[8][2] = {
    {2074, 6379}, {2081, 6379}, {2088, 6379}, {2088, 6372},
    {2088, 6365}, {2081, 6365}, {2074, 6365}, {2074, 6372},
};

/* 8 Vardorvis octagonal edge spawn points + crossing directions */
static const int16_t DT2_VARD_AXE_EDGE[8][4] = {
    {1121, 3418, 2, 0},   {1137, 3418, -2, 0}, {1129, 3410, 0, 2},   {1129, 3426, 0, -2},
    {1122, 3411, 2, 2},   {1136, 3425, -2, -2}, {1122, 3425, 2, -2}, {1136, 3411, -2, 2},
};

/* Authentic OSRS Wiki combat stats (verified against osrs-dps-calc monsters.json) */
static const OsrsNpcCombat DT2_STATS_NIGHTMARE = {
    .att_level = 150, .str_level = 150, .def_level = 150, .magic_level = 150, .ranged_level = 150,
    .att_bonus_melee = 140, .str_bonus_melee = 128, .att_bonus_magic = 140, .magic_damage_pct = 64,
    .att_bonus_ranged = 140, .str_bonus_ranged = 64,
    .def_stab = 120, .def_slash = 180, .def_crush = 40, .def_magic = 600,
    .def_light = 600, .def_standard = 600, .def_heavy = 600,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_PHOSANI = {
    .att_level = 150, .str_level = 150, .def_level = 150, .magic_level = 150, .ranged_level = 150,
    .att_bonus_melee = 220, .str_bonus_melee = 274, .att_bonus_magic = 220, .magic_damage_pct = 162,
    .att_bonus_ranged = 220, .str_bonus_ranged = 162,
    .def_stab = 120, .def_slash = 180, .def_crush = 40, .def_magic = 600,
    .def_light = 600, .def_standard = 600, .def_heavy = 600,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_TOTEM = {
    .att_level = 1, .str_level = 1, .def_level = 0, .magic_level = 1, .ranged_level = 1,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 0, .def_slash = 0, .def_crush = 0, .def_magic = 0,
    .def_light = 0, .def_standard = 0, .def_heavy = 0,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_TRIVIAL = {
    .att_level = 1, .str_level = 1, .def_level = 0, .magic_level = 1, .ranged_level = 1,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = -100, .def_slash = -100, .def_crush = -100, .def_magic = -100,
    .def_light = -100, .def_standard = -100, .def_heavy = -100,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_PARASITE = {
    .att_level = 1, .str_level = 1, .def_level = 60, .magic_level = 60, .ranged_level = 60,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 20, .magic_damage_pct = 46,
    .att_bonus_ranged = 20, .str_bonus_ranged = 46,
    .def_stab = 60, .def_slash = 80, .def_crush = 20, .def_magic = 120,
    .def_light = 120, .def_standard = 120, .def_heavy = 120,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_HUSK = {
    .att_level = 1, .str_level = 1, .def_level = 20, .magic_level = 80, .ranged_level = 80,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 20, .def_slash = 20, .def_crush = 20, .def_magic = 80,
    .def_light = 80, .def_standard = 80, .def_heavy = 80,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_VARDORVIS = {
    .att_level = 280, .str_level = 270, .def_level = 215, .magic_level = 215, .ranged_level = 1,
    .att_bonus_melee = 190, .str_bonus_melee = 10, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 215, .def_slash = 65, .def_crush = 85, .def_magic = 580,
    .def_light = 580, .def_standard = 580, .def_heavy = 580,
    .xp_bonus_tenths = 200, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_DUKE = {
    .att_level = 300, .str_level = 345, .def_level = 275, .magic_level = 310, .ranged_level = 1,
    .att_bonus_melee = 200, .str_bonus_melee = 38, .att_bonus_magic = 150, .magic_damage_pct = 32,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 255, .def_slash = 45, .def_crush = 190, .def_magic = 440,
    .def_light = 320, .def_standard = 320, .def_heavy = 320,
    .xp_bonus_tenths = 250, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_LEVIATHAN = {
    .att_level = 300, .str_level = 360, .def_level = 250, .magic_level = 160, .ranged_level = 160,
    .att_bonus_melee = 200, .str_bonus_melee = 22, .att_bonus_magic = 160, .magic_damage_pct = 58,
    .att_bonus_ranged = 300, .str_bonus_ranged = 26,
    .def_stab = 260, .def_slash = 190, .def_crush = 230, .def_magic = 280,
    .def_light = 50, .def_standard = 50, .def_heavy = 25,
    .xp_bonus_tenths = 250, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat DT2_STATS_WHISPERER = {
    .att_level = 280, .str_level = 280, .def_level = 250, .magic_level = 180, .ranged_level = 180,
    .att_bonus_melee = 140, .str_bonus_melee = 30, .att_bonus_magic = 190, .magic_damage_pct = 58,
    .att_bonus_ranged = 160, .str_bonus_ranged = 70,
    .def_stab = 180, .def_slash = 300, .def_crush = 220, .def_magic = 10,
    .def_light = 300, .def_standard = 300, .def_heavy = 300,
    .xp_bonus_tenths = 250, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

/* ---- lazy allocation & NPC ownership ---- */

static inline void dt2_nm_state_init(Dt2NightmareState* ns, int is_phosani) {
    memset(ns, 0, sizeof(*ns));
    ns->is_phosani = (uint8_t)is_phosani;
    ns->max_phases = (uint8_t)(is_phosani ? 5 : 3);
    ns->boss_slot = DT2_NO_SLOT;
    ns->parasite_slot = DT2_NO_SLOT;
    for (int i = 0; i < 4; i++) ns->totem_slot[i] = DT2_NO_SLOT, ns->walker_slot[i] = DT2_NO_SLOT;
    for (int i = 0; i < 2; i++) ns->husk_slot[i] = DT2_NO_SLOT;
    ns->mvp_last = WORLD_NO_AGENT;
    ns->parasite_agent = WORLD_NO_AGENT;
    ns->husk_agent = WORLD_NO_AGENT;
}

__attribute__((cold, noinline)) static struct WorldDt2Nm* dt2_ensure(World* w) {
    if (w->dt2_nm) return w->dt2_nm;
    uint32_t oc = world_boss_hashed_map_capacity(w);
    struct WorldDt2Nm* dt = (struct WorldDt2Nm*)calloc(1, sizeof(*dt) + oc * sizeof(*dt->owned_map));
    if (!dt) world_abort("world_dt2_nm allocation failed");
    dt->owned_cap = oc;
    memset(dt->owned_map, 0xff, oc * sizeof(*dt->owned_map));
    memset(dt->solo_of, DT2_NO_SLOT, sizeof(dt->solo_of));
    dt2_nm_state_init(&dt->nm, 0);
    for (int s = 0; s < DT2_MAX_SOLO; s++) {
        dt->solo[s].solo_idx = (uint8_t)s;
        dt->solo[s].agent = WORLD_NO_AGENT;
        dt->solo[s].boss_slot = DT2_NO_SLOT;
        for (int i = 0; i < 4; i++) dt->solo[s].helper_slot[i] = DT2_NO_SLOT;
        dt2_nm_state_init(&dt->solo[s].phosani, 1);
    }
    w->dt2_nm = dt;
    return dt;
}

static inline void world_dt2_nm_destroy(World* w) {
    if (!w || !w->dt2_nm) return;
    free(w->dt2_nm);
    w->dt2_nm = NULL;
}

static inline uint8_t dt2_slot_of(const struct WorldDt2Nm* dt, const World* w, uint32_t i) {
    if (i < w->s->npc_spawn_count) return DT2_NO_SLOT;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < dt->owned_cap && dt->owned_map[k] != WORLD_NONE16 ? (uint8_t)dt->owned_map[k] : DT2_NO_SLOT;
}

static inline int world_dt2_nm_owns_npc(const World* w, uint32_t i) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    return dt && dt2_slot_of(dt, w, i) != DT2_NO_SLOT;
}

static inline int world_dt2_nm_can_target(const World* w, uint32_t agent, uint32_t i) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt || agent >= w->agent_count) return 0;
    uint8_t slot = dt2_slot_of(dt, w, i);
    if (slot == DT2_NO_SLOT || !dt->npcs[slot].active) return 0;
    if (dt->npcs[slot].is_shared_nm) return dt->nm.in_nm[agent] != 0;
    return w->owned_by[i - w->s->npc_spawn_count] == agent;
}

static inline int dt2_in_nm_arena(const WorldAgent* a) {
    return a->plane == DT2_NM_PLANE && a->p.x >= DT2_NM_X0 && a->p.x <= DT2_NM_X1 && a->p.y >= DT2_NM_Y0 && a->p.y <= DT2_NM_Y1;
}

static inline int dt2_in_boss_arena(const WorldAgent* a, uint8_t boss_kind) {
    if (boss_kind == DT2_BOSS_PHOSANI) return dt2_in_nm_arena(a);
    if (a->plane != 0) return 0;
    switch (boss_kind) {
        case DT2_BOSS_VARDORVIS: return a->p.x >= DT2_VARD_X0 && a->p.x <= DT2_VARD_X1 && a->p.y >= DT2_VARD_Y0 && a->p.y <= DT2_VARD_Y1;
        case DT2_BOSS_DUKE: return a->p.x >= DT2_DUKE_X0 && a->p.x <= DT2_DUKE_X1 && a->p.y >= DT2_DUKE_Y0 && a->p.y <= DT2_DUKE_Y1;
        case DT2_BOSS_LEVIATHAN: return a->p.x >= DT2_LEV_X0 && a->p.x <= DT2_LEV_X1 && a->p.y >= DT2_LEV_Y0 && a->p.y <= DT2_LEV_Y1;
        case DT2_BOSS_WHISPERER: return a->p.x >= DT2_WHISP_X0 && a->p.x <= DT2_WHISP_X1 && a->p.y >= DT2_WHISP_Y0 && a->p.y <= DT2_WHISP_Y1;
        default: return 0;
    }
}

static inline uint8_t dt2_spawn_npc(World* w, uint32_t owner_agent, uint8_t role, uint8_t sub_idx, uint8_t inst_slot,
                                    int is_shared_nm, uint16_t npc_id, int x, int y, uint8_t plane, uint8_t sz,
                                    uint16_t max_hp, const OsrsNpcCombat* stats, int attackable) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    int slot = -1;
    for (int s = 0; s < DT2_MAX_NPCS; s++)
        if (!dt->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("dt2_spawn_npc: dt2 npc slots full");

    int is_instanced = !is_shared_nm;
    uint32_t i = world_boss_spawn_npc(w, owner_agent, WBOSS_DT2_NM, npc_id, x, y, plane, sz, max_hp, is_instanced);
    uint32_t k = i - w->s->npc_spawn_count;

    Dt2NmNpc* nn = &dt->npcs[slot];
    memset(nn, 0, sizeof(*nn));
    nn->world_idx = i;
    nn->npc_id = npc_id;
    nn->max_hp = max_hp;
    nn->role = role;
    nn->sub_idx = sub_idx;
    nn->inst_slot = inst_slot;
    nn->is_shared_nm = (uint8_t)is_shared_nm;
    nn->attackable = (uint8_t)attackable;
    nn->active = 1;
    nn->stats = stats ? *stats : DT2_STATS_TRIVIAL;

    dt->owned_map[k] = (uint16_t)slot;
    return (uint8_t)slot;
}

static inline void dt2_despawn_slot(World* w, uint8_t slot) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    if (slot >= DT2_MAX_NPCS || !dt->npcs[slot].active) return;
    Dt2NmNpc* nn = &dt->npcs[slot];
    uint32_t i = nn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, !nn->is_shared_nm);
    if (k < dt->owned_cap) dt->owned_map[k] = WORLD_NONE16;
    nn->active = 0;
}

/* ============================================================================
   THE NIGHTMARE (MULTI-AGENT) & PHOSANI'S NIGHTMARE (SOLO INSTANCED)
   ============================================================================ */

static inline OverheadPrayer dt2_nm_effective_overhead(const Dt2NightmareState* ns, const WorldAgent* a) {
    OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
    if (!ns->curse_attacks) return oh;
    /* OSRS Wiki Nightmare Curse: Magic -> Missiles, Missiles -> Melee, Melee -> Magic */
    if (oh == PRAYER_PROTECT_MAGIC) return PRAYER_PROTECT_RANGED;
    if (oh == PRAYER_PROTECT_RANGED) return PRAYER_PROTECT_MELEE;
    if (oh == PRAYER_PROTECT_MELEE) return PRAYER_PROTECT_MAGIC;
    return oh;
}

static inline uint16_t dt2_nm_boss_id(int is_phosani, uint8_t phase, int weak) {
    if (!is_phosani) {
        static const uint16_t NORM[3] = {DT2_NPC_NM_P1, DT2_NPC_NM_P2, DT2_NPC_NM_P3};
        static const uint16_t WEAK[3] = {DT2_NPC_NM_WEAK_P1, DT2_NPC_NM_WEAK_P2, DT2_NPC_NM_WEAK_P3};
        return weak ? WEAK[phase < 3 ? phase : 2] : NORM[phase < 3 ? phase : 2];
    }
    static const uint16_t PNORM[5] = {DT2_NPC_PHOSANI_P1, DT2_NPC_PHOSANI_P2, DT2_NPC_PHOSANI_P3, DT2_NPC_PHOSANI_P4, DT2_NPC_PHOSANI_P5};
    static const uint16_t PWEAK[4] = {DT2_NPC_PHOSANI_WEAK_P1, DT2_NPC_PHOSANI_WEAK_P2, DT2_NPC_PHOSANI_WEAK_P3, DT2_NPC_PHOSANI_WEAK_P4};
    return weak ? PWEAK[phase < 4 ? phase : 3] : PNORM[phase < 5 ? phase : 4];
}

static inline uint32_t dt2_nm_first_agent(const World* w, const Dt2NightmareState* ns, uint32_t solo_agent) {
    if (ns->is_phosani) {
        if (solo_agent < w->agent_count && w->agents[solo_agent].placed &&
            w->agents[solo_agent].c.life == WORLD_LIFE_ALIVE && dt2_in_nm_arena(&w->agents[solo_agent]))
            return solo_agent;
        return WORLD_NO_AGENT;
    }
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (ns->in_nm[a] && w->agents[a].placed && w->agents[a].c.life == WORLD_LIFE_ALIVE && dt2_in_nm_arena(&w->agents[a]))
            return a;
    return WORLD_NO_AGENT;
}

static inline uint32_t dt2_nm_player_count(const World* w, const Dt2NightmareState* ns, uint32_t solo_agent) {
    if (ns->is_phosani) return dt2_nm_first_agent(w, ns, solo_agent) != WORLD_NO_AGENT ? 1u : 0u;
    uint32_t n = 0;
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (ns->in_nm[a] && w->agents[a].placed && w->agents[a].c.life == WORLD_LIFE_ALIVE && dt2_in_nm_arena(&w->agents[a])) n++;
    return n;
}

static inline void dt2_nm_clear_adds(World* w, Dt2NightmareState* ns) {
    for (int i = 0; i < 4; i++) {
        if (ns->walker_slot[i] != DT2_NO_SLOT) dt2_despawn_slot(w, ns->walker_slot[i]), ns->walker_slot[i] = DT2_NO_SLOT;
    }
    for (int i = 0; i < 2; i++) {
        if (ns->husk_slot[i] != DT2_NO_SLOT) dt2_despawn_slot(w, ns->husk_slot[i]), ns->husk_slot[i] = DT2_NO_SLOT;
    }
    if (ns->parasite_slot != DT2_NO_SLOT) dt2_despawn_slot(w, ns->parasite_slot), ns->parasite_slot = DT2_NO_SLOT;
    if (ns->husk_agent != WORLD_NO_AGENT && ns->husk_agent < w->agent_count) w->agents[ns->husk_agent].frozen_until = 0;
    ns->husk_agent = WORLD_NO_AGENT;
    ns->parasite_pending = 0;
    ns->parasite_cured = 0;
    ns->parasite_agent = WORLD_NO_AGENT;
    ns->claw_n = 0;
    ns->spore_n = 0;
    ns->flower_active = 0;
    ns->surge_active = 0;
    ns->walkers_alive = 0;
}

static inline void dt2_nm_despawn_all(World* w, Dt2NightmareState* ns) {
    dt2_nm_clear_adds(w, ns);
    if (ns->boss_slot != DT2_NO_SLOT) dt2_despawn_slot(w, ns->boss_slot), ns->boss_slot = DT2_NO_SLOT;
    for (int i = 0; i < 4; i++)
        if (ns->totem_slot[i] != DT2_NO_SLOT) dt2_despawn_slot(w, ns->totem_slot[i]), ns->totem_slot[i] = DT2_NO_SLOT;
    ns->active = 0;
}

static inline void dt2_nm_start_phase(World* w, Dt2NightmareState* ns, uint8_t phase) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    ns->phase = phase;
    ns->attack_count = 0;
    ns->special_idx = 0;
    ns->curse_attacks = 0;
    uint32_t bi = dt->npcs[ns->boss_slot].world_idx;
    if (ns->is_phosani && phase == 4) {
        /* Phosani Phase 5: final direct 200 HP burn (no shield/totems) */
        ns->stage = DT2_NM_STAGE_FINAL_BURN;
        ns->shield = 0;
        dt->npcs[ns->boss_slot].attackable = 1;
        world_npc_show(w, bi, DT2_NPC_PHOSANI_P5);
    } else {
        ns->stage = DT2_NM_STAGE_SHIELD;
        ns->shield_max = (uint16_t)(ns->is_phosani ? DT2_PHOSANI_PHASE_SHIELD : DT2_NM_PHASE_SHIELD);
        ns->shield = ns->shield_max;
        dt->npcs[ns->boss_slot].attackable = 1;
        world_npc_show(w, bi, dt2_nm_boss_id(ns->is_phosani, phase, 0));
    }
    for (int t = 0; t < 4; t++) {
        ns->totem_charge[t] = 0;
        if (ns->totem_slot[t] != DT2_NO_SLOT) {
            dt->npcs[ns->totem_slot[t]].attackable = 0;
            world_npc_show(w, dt->npcs[ns->totem_slot[t]].world_idx, DT2_TOTEM_NPC_DORMANT[t]);
        }
    }
    ns->action_clock = w->tick + (ns->is_phosani ? 5u : 6u);
}

static inline void dt2_nm_spawn_encounter(World* w, Dt2NightmareState* ns, uint32_t owner_agent, uint8_t inst_slot) {
    int shared = !ns->is_phosani;
    dt2_nm_despawn_all(w, ns);
    memset(ns->dmg, 0, sizeof(ns->dmg));
    ns->active = 1;
    ns->totem_max = (uint16_t)(ns->is_phosani ? DT2_PHOSANI_TOTEM_CHARGE : DT2_NM_TOTEM_CHARGE);
    uint16_t max_hp = (uint16_t)(ns->is_phosani ? DT2_PHOSANI_MAX_HP : DT2_NM_MAX_HP);
    const OsrsNpcCombat* stats = ns->is_phosani ? &DT2_STATS_PHOSANI : &DT2_STATS_NIGHTMARE;
    ns->boss_slot = dt2_spawn_npc(w, owner_agent, DT2_ROLE_NM_BOSS, 0, inst_slot, shared,
                                  dt2_nm_boss_id(ns->is_phosani, 0, 0), DT2_NM_BOSS_X, DT2_NM_BOSS_Y, DT2_NM_PLANE, 5,
                                  max_hp, stats, 1);
    for (int t = 0; t < 4; t++) {
        ns->totem_slot[t] = dt2_spawn_npc(w, owner_agent, DT2_ROLE_NM_TOTEM, (uint8_t)t, inst_slot, shared,
                                          DT2_TOTEM_NPC_DORMANT[t], DT2_TOTEM_POS[t][0], DT2_TOTEM_POS[t][1], DT2_NM_PLANE, 3,
                                          ns->totem_max, &DT2_STATS_TOTEM, 0);
    }
    dt2_nm_start_phase(w, ns, 0);
}

static inline void dt2_nm_enter_totem_stage(World* w, Dt2NightmareState* ns) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    ns->stage = DT2_NM_STAGE_TOTEMS;
    dt->npcs[ns->boss_slot].attackable = 0;
    world_npc_show(w, dt->npcs[ns->boss_slot].world_idx, dt2_nm_boss_id(ns->is_phosani, ns->phase, 1));
    for (int t = 0; t < 4; t++) {
        ns->totem_charge[t] = 0;
        if (ns->totem_slot[t] != DT2_NO_SLOT) {
            uint32_t ti = dt->npcs[ns->totem_slot[t]].world_idx;
            dt->npcs[ns->totem_slot[t]].attackable = 1;
            w->combat.npc[ti].hp = ns->totem_max;
            world_npc_show(w, ti, DT2_TOTEM_NPC_READY[t]);
        }
    }
}

__attribute__((cold, noinline)) static void dt2_nm_roll_loot(World* w, Dt2NightmareState* ns, uint32_t solo_agent, uint32_t drop_tile) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t total_dmg = 0, mvp = WORLD_NO_AGENT, best = 0;
    if (ns->is_phosani) {
        mvp = solo_agent;
        total_dmg = ns->dmg[solo_agent] ? ns->dmg[solo_agent] : 1u;
    } else {
        for (uint32_t a = 0; a < w->agent_count; a++) {
            if (!ns->dmg[a]) continue;
            total_dmg += ns->dmg[a];
            if (ns->dmg[a] > best) best = ns->dmg[a], mvp = a;
        }
    }
    if (!total_dmg || mvp == WORLD_NO_AGENT) return;
    ns->mvp_last = mvp;
    world_boss_loot_drop_at(w, mvp, 526, 1, drop_tile, 0); /* Bones */

    static const uint16_t ORB_UNIQUES[3] = {DT2_OBJ_HARM_ORB, DT2_OBJ_VOL_ORB, DT2_OBJ_ELD_ORB};
    static const struct { uint16_t obj; uint32_t min_q, max_q; } COMMON[8] = {
        {565, 80, 260},   /* Blood rune */
        {560, 80, 240},   /* Death rune */
        {564, 100, 320},  /* Cosmic rune */
        {385, 4, 15},     /* Shark */
        {10925, 1, 3},    /* Sanfew serum(4) */
        {2434, 2, 6},     /* Prayer potion(4) */
        {365, 6, 18},     /* Bass */
        {995, 15000, 45000},
    };

    uint32_t a0 = ns->is_phosani ? solo_agent : 0u;
    uint32_t a1 = ns->is_phosani ? solo_agent + 1u : w->agent_count;
    for (uint32_t a = a0; a < a1; a++) {
        uint32_t d = ns->is_phosani ? total_dmg : ns->dmg[a];
        if (!d) continue;
        if (ns->is_phosani) dt->phosani_kc[a]++;
        else dt->nm_kc[a]++;

        int is_mvp = (a == mvp);
        uint32_t st = world_combat_seed(w, a, DT2_RNG_BASE + 1 + ns->kills * 13u + (ns->is_phosani ? 500u : 0u));
        uint64_t mult = ns->is_phosani ? 100ull : (is_mvp ? 105ull : 100ull);
        uint64_t u_num = mult * (uint64_t)d;

        /* Authentic weighted equipment unique table:
           Nightmare: Staff 1/300, Armour 1/600 each, Mace 1/750 -> total 29/3000 (weights 10,5,5,5,4 / 29).
           Phosani: Staff 69/35000, Mace 31/35000, Armour 1/700 each -> total 250/35000 = 1/140 (weights 69,31,50,50,50 / 250). */
        uint64_t eq_den = (ns->is_phosani ? 14000ull : 300000ull) * (uint64_t)total_dmg;
        uint64_t eq_num = ns->is_phosani ? u_num : 29ull * u_num;
        if (world_rng_below(world_rng(w->seed, w->tick, a, DT2_RNG_BASE + 100u + ns->kills), eq_den) < eq_num) {
            uint16_t uniq;
            if (ns->is_phosani) {
                int r = (int)encounter_rand_int(&st, 250);
                uniq = r < 69    ? DT2_OBJ_NM_STAFF
                     : r < 100   ? DT2_OBJ_INQ_MACE
                     : r < 150   ? DT2_OBJ_INQ_HELM
                     : r < 200   ? DT2_OBJ_INQ_BODY
                                 : DT2_OBJ_INQ_SKIRT;
            } else {
                int r = (int)encounter_rand_int(&st, 29);
                uniq = r < 10  ? DT2_OBJ_NM_STAFF
                     : r < 15  ? DT2_OBJ_INQ_HELM
                     : r < 20  ? DT2_OBJ_INQ_BODY
                     : r < 25  ? DT2_OBJ_INQ_SKIRT
                               : DT2_OBJ_INQ_MACE;
            }
            world_boss_loot_drop_at(w, a, uniq, 1, drop_tile, 0);
            ns->uniques_dropped++;
        } else {
            int pick = (int)encounter_rand_int(&st, 8);
            uint32_t q = COMMON[pick].min_q + encounter_rand_int(&st, (int)(COMMON[pick].max_q - COMMON[pick].min_q + 1u));
            q = (uint32_t)((uint64_t)q * (uint64_t)d * mult / ((uint64_t)total_dmg * 100ull));
            world_boss_loot_drop_at(w, a, COMMON[pick].obj, q ? q : 1u, drop_tile, 0);
        }

        /* Independent Nightmare Orb roll (1/600 Nightmare, 1/533 Phosani) */
        uint64_t orb_den = (ns->is_phosani ? 53300ull : 60000ull) * (uint64_t)total_dmg;
        if (world_rng_below(world_rng(w->seed, w->tick, a, DT2_RNG_BASE + 200u + ns->kills), orb_den) < u_num) {
            world_boss_loot_drop_at(w, a, ORB_UNIQUES[encounter_rand_int(&st, 3)], 1, drop_tile, 0);
            ns->orbs_dropped++;
        }

        /* Phosani tertiary drops: Slepey tablet (1/25, guaranteed at 100 KC) + Parasitic egg (1/200) */
        if (ns->is_phosani) {
            if (dt->phosani_kc[a] == 100u ||
                world_rng_below(world_rng(w->seed, w->tick, a, DT2_RNG_BASE + 250u + ns->kills), 25u) == 0u)
                world_boss_loot_drop_at(w, a, DT2_OBJ_SLEPEY_TAB, 1, drop_tile, 0);
            if (world_rng_below(world_rng(w->seed, w->tick, a, DT2_RNG_BASE + 260u + ns->kills), 200u) == 0u)
                world_boss_loot_drop_at(w, a, DT2_OBJ_PARASITIC_EGG, 1, drop_tile, 0);
        }

        /* Little nightmare pet (1/800 MVP / 1/1400 Phosani) */
        uint32_t pet_den = ns->is_phosani ? 1400u : (is_mvp ? 800u : 4000u);
        if (world_rng_below(world_rng(w->seed, w->tick, a, DT2_RNG_BASE + 300u + ns->kills), pet_den) == 0u)
            w_give(w, a, DT2_OBJ_NM_PET, 1);
    }
}

static inline void dt2_nm_on_killed(World* w, Dt2NightmareState* ns, uint32_t solo_agent) {
    uint32_t drop_tile = osrs_world_pack_tile(DT2_NM_CX, DT2_NM_CY - 3, DT2_NM_PLANE);
    ns->kills++;
    dt2_nm_roll_loot(w, ns, solo_agent, drop_tile);
    dt2_nm_despawn_all(w, ns);
    ns->active = 1;
    ns->stage = DT2_NM_STAGE_RESPAWN;
    ns->respawn_tick = w->tick + 25u;
}

static inline void dt2_nm_spawn_sleepwalkers(World* w, Dt2NightmareState* ns, uint32_t owner_agent, uint8_t inst_slot) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    ns->stage = DT2_NM_STAGE_SLEEPWALKERS;
    ns->walkers_alive = 0;
    ns->walkers_absorbed = 0;
    dt->npcs[ns->boss_slot].attackable = 0;
    world_npc_show(w, dt->npcs[ns->boss_slot].world_idx, ns->is_phosani ? DT2_NPC_PHOSANI_BLAST : DT2_NPC_NM_BLAST);
    uint32_t cnt = ns->is_phosani ? (uint32_t)(ns->phase + 1u) : dt2_nm_player_count(w, ns, owner_agent) + 1u;
    if (cnt > 4u) cnt = 4u;
    if (cnt < 1u) cnt = 1u;
    uint16_t wid = ns->is_phosani ? DT2_NPC_PHOSANI_SLEEPWALKER : DT2_NPC_NM_SLEEPWALKER;
    for (uint32_t s = 0; s < cnt; s++) {
        ns->walker_slot[s] = dt2_spawn_npc(w, owner_agent, DT2_ROLE_NM_SLEEPWALKER, (uint8_t)s, inst_slot,
                                           !ns->is_phosani, wid, DT2_WALKER_SPAWN[s][0], DT2_WALKER_SPAWN[s][1],
                                           DT2_NM_PLANE, 1, 10, &DT2_STATS_TRIVIAL, 1);
        ns->walkers_alive++;
    }
    ns->blast_tick = w->tick + 16u;
}

static inline void dt2_nm_check_totems_complete(World* w, Dt2NightmareState* ns, uint32_t owner_agent, uint8_t inst_slot) {
    for (int t = 0; t < 4; t++)
        if (ns->totem_charge[t] < ns->totem_max) return;

    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t bi = dt->npcs[ns->boss_slot].world_idx;
    uint16_t blast_dmg = (uint16_t)(ns->is_phosani ? 750u : 800u);
    WorldNpcCombat* bc = &w->combat.npc[bi];
    bc->hp = bc->hp > blast_dmg ? (uint16_t)(bc->hp - blast_dmg) : 0u;
    if (blast_dmg > 0) world_npc_damaged_set(w, (uint32_t)(bc - w->combat.npc));
    ns->totems_blasted++;
    for (int t = 0; t < 4; t++) {
        if (ns->totem_slot[t] != DT2_NO_SLOT) dt->npcs[ns->totem_slot[t]].attackable = 0;
    }

    if (!ns->is_phosani && (ns->phase + 1u >= ns->max_phases || bc->hp == 0)) {
        dt2_nm_on_killed(w, ns, owner_agent);
        return;
    }
    /* Between phases: spawn Sleepwalkers before next phase! */
    dt2_nm_spawn_sleepwalkers(w, ns, owner_agent, inst_slot);
}

static inline void dt2_nm_fire_special(World* w, Dt2NightmareState* ns, uint32_t target, uint32_t bi, uint8_t inst_slot, uint32_t* st) {
    WorldAgent* ta = &w->agents[target];
    uint8_t ph = ns->phase;
    uint8_t which = ns->special_idx++;

    if ((which % 3u) == 0u) {
        /* Grasping Claws (all phases): shadow tile under target + 4 arena tiles */
        ns->claw_n = 0;
        ns->claw_x[ns->claw_n] = (uint16_t)ta->p.x;
        ns->claw_y[ns->claw_n++] = (uint16_t)ta->p.y;
        for (int k = 0; k < 4 && ns->claw_n < 8; k++) {
            int cx = DT2_NM_CX - 6 + (int)encounter_rand_int(st, 13);
            int cy = DT2_NM_CY - 6 + (int)encounter_rand_int(st, 13);
            if (world_boss_tile_open(w, cx, cy, DT2_NM_PLANE)) {
                ns->claw_x[ns->claw_n] = (uint16_t)cx;
                ns->claw_y[ns->claw_n++] = (uint16_t)cy;
            }
        }
        ns->claw_tick = w->tick + (ns->is_phosani ? 2u : 3u);
        ns->claws_fired++;
        return;
    }

    if (ph == 0 || (ns->is_phosani && ph == 3)) {
        if ((which & 1u) == 1u) {
            /* Husks: spawn paired Magic + Ranged husks around target & immobilize */
            for (int h = 0; h < 2; h++) {
                if (ns->husk_slot[h] != DT2_NO_SLOT) dt2_despawn_slot(w, ns->husk_slot[h]), ns->husk_slot[h] = DT2_NO_SLOT;
            }
            int hx0 = ta->p.x > DT2_NM_X0 + 1 ? ta->p.x - 1 : ta->p.x + 1;
            int hx1 = ta->p.x < DT2_NM_X1 - 1 ? ta->p.x + 1 : ta->p.x - 1;
            uint16_t id0 = ns->is_phosani ? DT2_NPC_PHOSANI_HUSK_MAGIC : DT2_NPC_NM_HUSK_MAGIC;
            uint16_t id1 = ns->is_phosani ? DT2_NPC_PHOSANI_HUSK_RANGED : DT2_NPC_NM_HUSK_RANGED;
            ns->husk_slot[0] = dt2_spawn_npc(w, target, DT2_ROLE_NM_HUSK, 0, inst_slot, !ns->is_phosani,
                                             id0, hx0, ta->p.y, DT2_NM_PLANE, 1, 20, &DT2_STATS_HUSK, 1);
            ns->husk_slot[1] = dt2_spawn_npc(w, target, DT2_ROLE_NM_HUSK, 1, inst_slot, !ns->is_phosani,
                                             id1, hx1, ta->p.y, DT2_NM_PLANE, 1, 20, &DT2_STATS_HUSK, 1);
            ns->husk_agent = target;
            ta->frozen_until = w->tick + 20u;
            ta->route_n = ta->route_i = 0;
            ns->husks_spawned++;
        } else {
            /* Flower Power / Corpse Flowers: 1 safe quadrant (0=SW, 1=SE, 2=NW, 3=NE) */
            ns->flower_active = 1;
            ns->flower_safe_quad = (uint8_t)encounter_rand_int(st, 4);
            ns->flower_end_tick = w->tick + 12u;
            ns->flowers_fired++;
        }
    } else if (ph == 1) {
        if ((which & 1u) == 1u) {
            /* Curse: shuffle Protect prayers for 5 Nightmare attacks */
            ns->curse_attacks = 5;
            ns->curses_fired++;
        } else if (!ns->parasite_pending && ns->parasite_slot == DT2_NO_SLOT) {
            /* Parasites: impregnate target, burst in 18 ticks unless cured by Sanfew/Relicym */
            ns->parasite_pending = 1;
            ns->parasite_cured = 0;
            ns->parasite_agent = target;
            ns->parasite_tick = w->tick + 18u;
            ns->parasites_spawned++;
        }
    } else {
        if ((which & 1u) == 1u) {
            /* Infectious Spores */
            ns->spore_n = 0;
            ns->spore_x[ns->spore_n] = (uint16_t)ta->p.x;
            ns->spore_y[ns->spore_n++] = (uint16_t)ta->p.y;
            for (int k = 0; k < 3 && ns->spore_n < 6; k++) {
                int sx = DT2_NM_CX - 6 + (int)encounter_rand_int(st, 13);
                int sy = DT2_NM_CY - 6 + (int)encounter_rand_int(st, 13);
                if (world_boss_tile_open(w, sx, sy, DT2_NM_PLANE)) {
                    ns->spore_x[ns->spore_n] = (uint16_t)sx;
                    ns->spore_y[ns->spore_n++] = (uint16_t)sy;
                }
            }
        } else {
            /* Surge dash across cardinal lane */
            (void)bi;
            ns->surge_active = 1;
            ns->surge_axis = (uint8_t)(encounter_rand_int(st, 2));
            ns->surge_line = (uint16_t)(ns->surge_axis ? ta->p.y : ta->p.x);
            ns->surge_tick = w->tick + 3u;
            ns->surges_fired++;
        }
    }
}

static inline void dt2_nm_standard_attack(World* w, Dt2NightmareState* ns, uint32_t bi, uint32_t solo_agent, uint32_t* st) {
    const WorldNpc* bn = &w->npcs[bi];
    const OsrsNpcCombat* bs = ns->is_phosani ? &DT2_STATS_PHOSANI : &DT2_STATS_NIGHTMARE;
    int style_roll = (int)encounter_rand_int(st, 3); /* 0=melee, 1=ranged, 2=magic */
    AttackStyle base_style = style_roll == 0 ? ATTACK_STYLE_MELEE : style_roll == 1 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC;

    uint32_t a0 = ns->is_phosani ? solo_agent : 0u;
    uint32_t a1 = ns->is_phosani ? solo_agent + 1u : w->agent_count;
    for (uint32_t a = a0; a < a1; a++) {
        if (!ns->is_phosani && !ns->in_nm[a]) continue;
        WorldAgent* ag = &w->agents[a];
        if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE || !dt2_in_nm_arena(ag)) continue;
        AttackStyle astyle = base_style;
        int dist = encounter_rect_distance(bn->x, bn->y, bn->size, ag->p.x, ag->p.y, 1);
        if (astyle == ATTACK_STYLE_MELEE && dist > 1) astyle = ATTACK_STYLE_MAGIC;
        OverheadPrayer req = astyle == ATTACK_STYLE_MELEE ? PRAYER_PROTECT_MELEE
                           : astyle == ATTACK_STYLE_RANGED ? PRAYER_PROTECT_RANGED
                                                           : PRAYER_PROTECT_MAGIC;
        int max_hit = ns->is_phosani ? (astyle == ATTACK_STYLE_MELEE ? 64 : 54) : (astyle == ATTACK_STYLE_MELEE ? 40 : 35);
        int att_lvl = astyle == ATTACK_STYLE_MELEE ? bs->att_level : astyle == ATTACK_STYLE_RANGED ? bs->ranged_level : bs->magic_level;
        int att_bonus = astyle == ATTACK_STYLE_MELEE ? bs->att_bonus_melee
                      : astyle == ATTACK_STYLE_RANGED ? bs->att_bonus_ranged
                                                      : bs->att_bonus_magic;
        int dmg;
        if (ns->curse_attacks > 0) {
            OverheadPrayer eff = dt2_nm_effective_overhead(ns, ag);
            if (eff == req && ns->is_phosani) {
                dmg = 0;
            } else {
                dmg = world_boss_npc_roll_hit_agent(w, a, att_lvl, att_bonus, astyle, MELEE_STYLE_SLASH, max_hit, 100, st);
                if (eff == req) dmg = dmg / 5;
            }
        } else {
            dmg = world_boss_npc_roll_hit_agent(w, a, att_lvl, att_bonus, astyle, MELEE_STYLE_SLASH, max_hit,
                                                ns->is_phosani ? 0 : 20, st);
        }
        uint32_t land = w->tick + (astyle == ATTACK_STYLE_MELEE ? 1u : 2u);
        uint8_t atk_cue = world_style_cue((int)astyle);
        world_npc_hit_in_cue(ag, bi, land, dmg, astyle, 0, (astyle != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, a, WORLD_SWING_NPC, 0, 0, land, atk_cue);
        ag->c.pvn_last = w->tick;
        ag->c.aggr_npc = bi;
    }
    if (ns->curse_attacks > 0) ns->curse_attacks--;
}

static inline void dt2_nm_tick_state(World* w, Dt2NightmareState* ns, uint32_t solo_agent, uint8_t inst_slot) {
    if (!ns->active) return;
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t first = dt2_nm_first_agent(w, ns, solo_agent);
    if (first == WORLD_NO_AGENT) {
        if (ns->boss_slot != DT2_NO_SLOT) dt2_nm_despawn_all(w, ns);
        return;
    }
    if (ns->stage == DT2_NM_STAGE_RESPAWN) {
        if (w->tick >= ns->respawn_tick) dt2_nm_spawn_encounter(w, ns, first, inst_slot);
        return;
    }
    if (ns->boss_slot == DT2_NO_SLOT) return;
    uint32_t bi = dt->npcs[ns->boss_slot].world_idx;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, DT2_RNG_BASE + 16u + (ns->is_phosani ? 1000u : 0u));

    /* Resolve Grasping Claws */
    if (ns->claw_n && w->tick >= ns->claw_tick) {
        uint32_t a0 = ns->is_phosani ? solo_agent : 0u, a1 = ns->is_phosani ? solo_agent + 1u : w->agent_count;
        for (uint32_t a = a0; a < a1; a++) {
            if (!ns->is_phosani && !ns->in_nm[a]) continue;
            WorldAgent* ag = &w->agents[a];
            if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE || !dt2_in_nm_arena(ag)) continue;
            for (uint8_t c = 0; c < ns->claw_n; c++) {
                if (ag->p.x == (int)ns->claw_x[c] && ag->p.y == (int)ns->claw_y[c]) {
                    world_boss_damage_agent(w, a, 35 + (int)encounter_rand_int(&st, 16), bi, 1);
                    break;
                }
            }
        }
        ns->claw_n = 0;
    }

    /* Resolve Flower Power quadrant DoT */
    if (ns->flower_active) {
        if (w->tick >= ns->flower_end_tick) {
            ns->flower_active = 0;
        } else if ((w->tick & 1u) == 0u) {
            uint32_t a0 = ns->is_phosani ? solo_agent : 0u, a1 = ns->is_phosani ? solo_agent + 1u : w->agent_count;
            for (uint32_t a = a0; a < a1; a++) {
                if (!ns->is_phosani && !ns->in_nm[a]) continue;
                WorldAgent* ag = &w->agents[a];
                if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE || !dt2_in_nm_arena(ag)) continue;
                uint8_t quad = (uint8_t)((ag->p.x >= DT2_NM_CX ? 1u : 0u) | (ag->p.y >= DT2_NM_CY ? 2u : 0u));
                if (quad != ns->flower_safe_quad) {
                    world_boss_damage_agent(w, a, 20, bi, 1);
                    if (ns->stage == DT2_NM_STAGE_SHIELD) {
                        uint32_t s2 = (uint32_t)ns->shield + 40u;
                        ns->shield = (uint16_t)(s2 > ns->shield_max ? ns->shield_max : s2);
                    }
                }
            }
        }
    }

    /* Resolve Surge dash */
    if (ns->surge_active && w->tick >= ns->surge_tick) {
        ns->surge_active = 0;
        uint32_t a0 = ns->is_phosani ? solo_agent : 0u, a1 = ns->is_phosani ? solo_agent + 1u : w->agent_count;
        for (uint32_t a = a0; a < a1; a++) {
            if (!ns->is_phosani && !ns->in_nm[a]) continue;
            WorldAgent* ag = &w->agents[a];
            if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE || !dt2_in_nm_arena(ag)) continue;
            int hit = ns->surge_axis ? (abs(ag->p.y - (int)ns->surge_line) <= 1) : (abs(ag->p.x - (int)ns->surge_line) <= 1);
            if (hit) world_boss_damage_agent(w, a, 45 + (int)encounter_rand_int(&st, 16), bi, 1);
        }
    }

    /* Check Infectious Spores proximity */
    if (ns->spore_n) {
        uint32_t a0 = ns->is_phosani ? solo_agent : 0u, a1 = ns->is_phosani ? solo_agent + 1u : w->agent_count;
        for (uint8_t sp = 0; sp < ns->spore_n;) {
            int triggered = 0;
            for (uint32_t a = a0; a < a1; a++) {
                if (!ns->is_phosani && !ns->in_nm[a]) continue;
                WorldAgent* ag = &w->agents[a];
                if (!ag->placed || ag->c.life != WORLD_LIFE_ALIVE) continue;
                if (world_cheb(ag->p.x, ag->p.y, (int)ns->spore_x[sp], (int)ns->spore_y[sp]) <= 1) {
                    triggered = 1;
                    ns->spore_debuff_until[a] = w->tick + 10u;
                    ag->move_speed = WORLD_MOVE_WALK;
                    ns->spores_hit++;
                }
            }
            if (triggered) {
                ns->spore_x[sp] = ns->spore_x[ns->spore_n - 1];
                ns->spore_y[sp] = ns->spore_y[--ns->spore_n];
            } else {
                sp++;
            }
        }
    }

    /* Parasite incubation burst & live parasite healing */
    if (ns->parasite_pending && w->tick >= ns->parasite_tick) {
        ns->parasite_pending = 0;
        uint32_t pa = ns->parasite_agent;
        if (pa < w->agent_count && w->agents[pa].placed && w->agents[pa].c.life == WORLD_LIFE_ALIVE) {
            int dmg = ns->parasite_cured ? (10 + (int)encounter_rand_int(&st, 11)) : (50 + (int)encounter_rand_int(&st, 21));
            world_boss_damage_agent(w, pa, dmg, bi, 1);
            uint16_t pid = ns->is_phosani ? (ns->parasite_cured ? DT2_NPC_PHOSANI_PARASITE_WEAK : DT2_NPC_PHOSANI_PARASITE)
                                          : (ns->parasite_cured ? DT2_NPC_NM_PARASITE_WEAK : DT2_NPC_NM_PARASITE);
            uint16_t php = (uint16_t)(ns->parasite_cured ? 40 : 80);
            int px = w->agents[pa].p.x + 1, py = w->agents[pa].p.y;
            if (!world_boss_tile_open(w, px, py, DT2_NM_PLANE)) px = w->agents[pa].p.x - 1;
            ns->parasite_slot = dt2_spawn_npc(w, pa, DT2_ROLE_NM_PARASITE, 0, inst_slot, !ns->is_phosani,
                                              pid, px, py, DT2_NM_PLANE, 1, php, &DT2_STATS_PARASITE, 1);
        }
    }
    if (ns->parasite_slot != DT2_NO_SLOT && (w->tick % 4u) == 0u) {
        if (ns->stage == DT2_NM_STAGE_SHIELD) {
            uint32_t s2 = (uint32_t)ns->shield + 35u;
            ns->shield = (uint16_t)(s2 > ns->shield_max ? ns->shield_max : s2);
        } else if (ns->stage == DT2_NM_STAGE_TOTEMS) {
            for (int t = 0; t < 4; t++)
                if (ns->totem_charge[t] > 0 && ns->totem_charge[t] < ns->totem_max) {
                    ns->totem_charge[t] = ns->totem_charge[t] > 20 ? (uint16_t)(ns->totem_charge[t] - 20) : 0;
                    break;
                }
        }
    }

    /* Sleepwalkers converging on Nightmare + Power Blast */
    if (ns->stage == DT2_NM_STAGE_SLEEPWALKERS) {
        for (int s = 0; s < 4; s++) {
            uint8_t ws = ns->walker_slot[s];
            if (ws == DT2_NO_SLOT || !dt->npcs[ws].active) continue;
            uint32_t wi = dt->npcs[ws].world_idx;
            WorldNpc* wn = &w->npcs[wi];
            int dist = encounter_rect_distance(wn->x, wn->y, 1, DT2_NM_BOSS_X, DT2_NM_BOSS_Y, 5);
            if (dist <= 1) {
                dt2_despawn_slot(w, ws);
                ns->walker_slot[s] = DT2_NO_SLOT;
                if (ns->walkers_alive > 0) ns->walkers_alive--;
                ns->walkers_absorbed++;
            } else {
                world_boss_step_toward(w, wi, DT2_NM_CX, DT2_NM_CY, ns->is_phosani, 0);
            }
        }
        if (ns->walkers_alive == 0 || w->tick >= ns->blast_tick) {
            for (int s = 0; s < 4; s++) {
                if (ns->walker_slot[s] != DT2_NO_SLOT) {
                    dt2_despawn_slot(w, ns->walker_slot[s]);
                    ns->walker_slot[s] = DT2_NO_SLOT;
                    ns->walkers_absorbed++;
                }
            }
            ns->walkers_alive = 0;
            int blast = 10 + (int)ns->walkers_absorbed * (ns->is_phosani ? 25 : 20);
            uint32_t a0 = ns->is_phosani ? solo_agent : 0u, a1 = ns->is_phosani ? solo_agent + 1u : w->agent_count;
            for (uint32_t a = a0; a < a1; a++) {
                if (!ns->is_phosani && !ns->in_nm[a]) continue;
                world_boss_damage_agent(w, a, blast, bi, 1);
            }
            ns->blasts_fired++;
            dt2_nm_start_phase(w, ns, (uint8_t)(ns->phase + 1u));
        }
        return;
    }

    /* Nightmare / Phosani attack cycle */
    if ((ns->stage == DT2_NM_STAGE_SHIELD || ns->stage == DT2_NM_STAGE_FINAL_BURN) && w->tick >= ns->action_clock) {
        ns->attack_count++;
        if (ns->stage == DT2_NM_STAGE_SHIELD && (ns->attack_count % 3u) == 0u) {
            dt2_nm_fire_special(w, ns, first, bi, inst_slot, &st);
        } else {
            dt2_nm_standard_attack(w, ns, bi, solo_agent, &st);
        }
        ns->action_clock = w->tick + (ns->stage == DT2_NM_STAGE_FINAL_BURN ? 4u : ns->is_phosani ? 5u : 6u);
    }
}

__attribute__((cold, noinline)) static int world_nightmare_enter(World* w, uint32_t agent) {
    struct WorldDt2Nm* dt = dt2_ensure(w);
    w_teleport(w, agent, osrs_world_pack_tile(DT2_NM_ENTRY_X, DT2_NM_ENTRY_Y, DT2_NM_PLANE));
    dt->nm.in_nm[agent] = 1;
    if (!dt->nm.active) dt2_nm_spawn_encounter(w, &dt->nm, agent, DT2_NO_SLOT);
    return 1;
}

__attribute__((cold, noinline)) static void world_nightmare_leave(World* w, uint32_t agent) {
    if (!w->dt2_nm) return;
    Dt2NightmareState* ns = &w->dt2_nm->nm;
    ns->in_nm[agent] = 0;
    if (ns->husk_agent == agent) w->agents[agent].frozen_until = 0, ns->husk_agent = WORLD_NO_AGENT;
    w_teleport(w, agent, osrs_world_pack_tile(DT2_NM_LOBBY_X, DT2_NM_LOBBY_Y, DT2_NM_LOBBY_PLANE));
    if (dt2_nm_first_agent(w, ns, WORLD_NO_AGENT) == WORLD_NO_AGENT && ns->active) dt2_nm_despawn_all(w, ns);
}

/* ============================================================================
   DT2 SHARED 3-INVISIBLE-ROLL VESTIGE LOOT TABLE
   ============================================================================ */

__attribute__((cold, noinline)) static void dt2_roll_boss_loot(World* w, uint8_t boss_kind, uint32_t agent, uint32_t drop_tile) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    dt->dt2_kc[boss_kind][agent]++;
    dt->dt2_kills[boss_kind]++;
    uint32_t kc = dt->dt2_kc[boss_kind][agent];
    uint32_t st = world_combat_seed(w, agent, DT2_RNG_BASE + 2000u + boss_kind * 1000u + kc * 17u);

    static const uint16_t VESTIGE_ID[4] = {
        DT2_OBJ_ULTOR_VESTIGE, DT2_OBJ_MAGUS_VESTIGE, DT2_OBJ_VENATOR_VESTIGE, DT2_OBJ_BELLATOR_VESTIGE,
    };
    static const uint16_t AXE_ID[4] = {
        DT2_OBJ_AXE_HEAD, DT2_OBJ_EYE_OF_DUKE, DT2_OBJ_LEVIATHAN_LURE, DT2_OBJ_SIRENS_STAFF,
    };
    static const uint16_t QUARTZ_ID[4] = {
        DT2_OBJ_BLOOD_QUARTZ, DT2_OBJ_ICE_QUARTZ, DT2_OBJ_SMOKE_QUARTZ, DT2_OBJ_SHADOW_QUARTZ,
    };
    static const uint16_t PET_ID[4] = {
        DT2_OBJ_PET_BUTCH, DT2_OBJ_PET_BARON, DT2_OBJ_PET_LILVIATHAN, DT2_OBJ_PET_WISP,
    };
    static const uint32_t UNIQUE_DEN[4] = {136u, 90u, 96u, 64u};
    static const uint32_t ORB_DEN[4] = {81u, 48u, 48u, 34u};
    static const uint32_t PET_DEN[4] = {3000u, 2500u, 2500u, 2000u};
    static const uint16_t VIRTUS[3] = {DT2_OBJ_VIRTUS_MASK, DT2_OBJ_VIRTUS_TOP, DT2_OBJ_VIRTUS_LEGS};
    static const struct { uint16_t obj; uint32_t min_q, max_q; } COMMON[6] = {
        {565, 100, 300},  /* Blood rune */
        {566, 80, 220},   /* Soul rune */
        {385, 3, 6},      /* Shark */
        {2434, 1, 3},     /* Prayer potion(4) */
        {451, 5, 15},     /* Runite ore */
        {995, 25000, 60000},
    };

    /* Authentic OSRS DT2 unique table (8 weighted slots: 3 Vestige, 3 Chromium ingot, 1 Axe piece, 1 Virtus) */
    int dropped_unique = 0;
    if (world_rng_below(world_rng(w->seed, w->tick, agent, DT2_RNG_BASE + 3000u + kc), UNIQUE_DEN[boss_kind]) == 0u) {
        int slot = (int)encounter_rand_int(&st, 8);
        if (slot < 3) {
            /* Authentic 3-invisible-roll Vestige drop mechanic (0 -> 1 -> 2 -> drop!) */
            dt->vestige_rolls[boss_kind][agent]++;
            if (dt->vestige_rolls[boss_kind][agent] >= 3) {
                dt->vestige_rolls[boss_kind][agent] = 0;
                world_boss_loot_drop_at(w, agent, VESTIGE_ID[boss_kind], 1, drop_tile, 0);
                dt->dt2_vestiges_dropped[boss_kind]++;
                dropped_unique = 1;
            }
        } else if (slot < 6) {
            world_boss_loot_drop_at(w, agent, DT2_OBJ_CHROMIUM_INGOT, 1, drop_tile, 0);
            dt->dt2_ingots_dropped++;
            dropped_unique = 1;
        } else if (slot == 6) {
            world_boss_loot_drop_at(w, agent, AXE_ID[boss_kind], 1, drop_tile, 0);
            dt->dt2_axe_pieces_dropped[boss_kind]++;
            dropped_unique = 1;
        } else {
            world_boss_loot_drop_at(w, agent, VIRTUS[encounter_rand_int(&st, 3)], 1, drop_tile, 0);
            dt->dt2_virtus_dropped++;
            dropped_unique = 1;
        }
    }

    if (!dropped_unique) {
        int pick = (int)encounter_rand_int(&st, 6);
        uint32_t q = COMMON[pick].min_q + encounter_rand_int(&st, (int)(COMMON[pick].max_q - COMMON[pick].min_q + 1u));
        world_boss_loot_drop_at(w, agent, COMMON[pick].obj, q, drop_tile, 0);
    }

    /* Secondary/Tertiary rolls: Awakener's orb, Quartz, Pet */
    if (world_rng_below(world_rng(w->seed, w->tick, agent, DT2_RNG_BASE + 3100u + kc), ORB_DEN[boss_kind]) == 0u) {
        world_boss_loot_drop_at(w, agent, DT2_OBJ_AWAKENERS_ORB, 1, drop_tile, 0);
        dt->dt2_orbs_dropped++;
    }
    if (world_rng_below(world_rng(w->seed, w->tick, agent, DT2_RNG_BASE + 3200u + kc), 200u) == 0u)
        world_boss_loot_drop_at(w, agent, QUARTZ_ID[boss_kind], 1, drop_tile, 0);
    if (world_rng_below(world_rng(w->seed, w->tick, agent, DT2_RNG_BASE + 3300u + kc), PET_DEN[boss_kind]) == 0u) {
        w_give(w, agent, PET_ID[boss_kind], 1);
        dt->dt2_pets_dropped++;
    }
}

/* ============================================================================
   SOLO INSTANCE MANAGEMENT (PHOSANI + 4 DT2 BOSSES)
   ============================================================================ */

static inline void dt2_solo_despawn_npcs(World* w, Dt2SoloInstance* si) {
    if (si->boss_kind == DT2_BOSS_PHOSANI) {
        dt2_nm_despawn_all(w, &si->phosani);
        return;
    }
    if (si->boss_slot != DT2_NO_SLOT) dt2_despawn_slot(w, si->boss_slot), si->boss_slot = DT2_NO_SLOT;
    for (int i = 0; i < 4; i++)
        if (si->helper_slot[i] != DT2_NO_SLOT) dt2_despawn_slot(w, si->helper_slot[i]), si->helper_slot[i] = DT2_NO_SLOT;
}

static inline void dt2_solo_spawn_boss(World* w, Dt2SoloInstance* si) {
    dt2_solo_despawn_npcs(w, si);
    uint32_t agent = si->agent;
    uint8_t idx = si->solo_idx;
    if (si->boss_kind == DT2_BOSS_PHOSANI) {
        dt2_nm_spawn_encounter(w, &si->phosani, agent, idx);
        return;
    }
    if (si->boss_kind == DT2_BOSS_VARDORVIS) {
        si->boss_slot = dt2_spawn_npc(w, agent, DT2_ROLE_VARD_BOSS, 0, idx, 0, DT2_NPC_VARDORVIS,
                                      DT2_VARD_BOSS_X, DT2_VARD_BOSS_Y, 0, 2, DT2_VARD_MAX_HP, &DT2_STATS_VARDORVIS, 1);
        si->vard_atk_count = 0;
        si->vard_head_active = 0;
        si->vard_bleed_stacks = 0;
        si->vard_tendril_active = 0;
        si->vard_axe_n = 0;
        memset(si->vard_axes, 0, sizeof(si->vard_axes));
        si->action_clock = w->tick + 5u;
    } else if (si->boss_kind == DT2_BOSS_DUKE) {
        si->boss_slot = dt2_spawn_npc(w, agent, DT2_ROLE_DUKE_BOSS, 0, idx, 0, DT2_NPC_DUKE_ASLEEP,
                                      DT2_DUKE_BOSS_X, DT2_DUKE_BOSS_Y, 0, 7, DT2_DUKE_MAX_HP, &DT2_STATS_DUKE, 0);
        si->duke_awake = 0;
        si->duke_potions_fed = 0;
        si->duke_atk_count = 0;
        si->duke_enraged = 0;
        si->duke_gaze_active = 0;
        si->duke_vent_n = 0;
        si->action_clock = w->tick + 6u;
    } else if (si->boss_kind == DT2_BOSS_LEVIATHAN) {
        si->boss_slot = dt2_spawn_npc(w, agent, DT2_ROLE_LEV_BOSS, 0, idx, 0, DT2_NPC_LEVIATHAN,
                                      DT2_LEV_BOSS_X, DT2_LEV_BOSS_Y, 0, 7, DT2_LEV_MAX_HP, &DT2_STATS_LEVIATHAN, 1);
        si->lev_volley_tier = 0;
        si->lev_volley_left = 4;
        si->lev_stunned = 0;
        si->lev_enraged = 0;
        si->lev_lightning_left = 0;
        si->lev_boulder_n = 0;
        memset(si->lev_orbs, 0, sizeof(si->lev_orbs));
        si->lev_orb_next_tick = w->tick + 3u;
        si->action_clock = w->tick + 3u;
    } else if (si->boss_kind == DT2_BOSS_WHISPERER) {
        si->boss_slot = dt2_spawn_npc(w, agent, DT2_ROLE_WHISP_BOSS, 0, idx, 0, DT2_NPC_WHISPERER,
                                      DT2_WHISP_BOSS_X, DT2_WHISP_BOSS_Y, 0, 3, DT2_WHISP_MAX_HP, &DT2_STATS_WHISPERER, 1);
        si->whisp_sanity = 100;
        si->whisp_shadow_realm = 0;
        si->whisp_enraged = 0;
        si->whisp_volley_left = 3;
        si->whisp_enrage_pair = 0;
        si->whisp_tent_n = 0;
        si->whisp_special = DT2_WHISP_SP_NONE;
        si->whisp_sp_done_mask = 0;
        si->whisp_orb_n = 0;
        si->whisp_ghost_alive = 0;
        memset(si->whisp_orbs, 0, sizeof(si->whisp_orbs));
        si->action_clock = w->tick + 4u;
    }
}

__attribute__((cold, noinline)) static void world_dt2_solo_leave(World* w, uint32_t agent, int teleport_out) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt || agent >= w->agent_count) return;
    uint8_t s = dt->solo_of[agent];
    if (s == DT2_NO_SLOT) return;
    Dt2SoloInstance* si = &dt->solo[s];
    uint8_t bk = si->boss_kind;
    dt2_solo_despawn_npcs(w, si);
    w->agents[agent].frozen_until = 0;
    si->active = 0;
    si->agent = WORLD_NO_AGENT;
    dt->solo_of[agent] = DT2_NO_SLOT;
    if (!teleport_out) return;
    if (bk == DT2_BOSS_PHOSANI) w_teleport(w, agent, osrs_world_pack_tile(DT2_NM_LOBBY_X, DT2_NM_LOBBY_Y, DT2_NM_LOBBY_PLANE));
    else if (bk == DT2_BOSS_VARDORVIS) w_teleport(w, agent, osrs_world_pack_tile(DT2_VARD_EXIT_X, DT2_VARD_EXIT_Y, 0));
    else if (bk == DT2_BOSS_DUKE) w_teleport(w, agent, osrs_world_pack_tile(DT2_DUKE_EXIT_X, DT2_DUKE_EXIT_Y, 0));
    else if (bk == DT2_BOSS_LEVIATHAN) w_teleport(w, agent, osrs_world_pack_tile(DT2_LEV_EXIT_X, DT2_LEV_EXIT_Y, 0));
    else if (bk == DT2_BOSS_WHISPERER) w_teleport(w, agent, osrs_world_pack_tile(DT2_WHISP_EXIT_X, DT2_WHISP_EXIT_Y, 0));
}

__attribute__((cold, noinline)) static Dt2SoloInstance* world_dt2_solo_enter(World* w, uint32_t agent, Dt2SoloBoss boss_kind) {
    if (boss_kind != DT2_BOSS_PHOSANI &&
        osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_DESERTTREASURE2) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return NULL;
    }
    struct WorldDt2Nm* dt = dt2_ensure(w);
    if (dt->solo_of[agent] != DT2_NO_SLOT) world_dt2_solo_leave(w, agent, 0);
    int s = -1;
    for (int i = 0; i < DT2_MAX_SOLO; i++)
        if (!dt->solo[i].active) { s = i; break; }
    if (s < 0) { w_message(w, agent, WORLD_MSG_CANT_NOW); return NULL; }

    Dt2SoloInstance* si = &dt->solo[s];
    memset(si, 0, sizeof(*si));
    si->solo_idx = (uint8_t)s;
    si->active = 1;
    si->boss_kind = (uint8_t)boss_kind;
    si->agent = agent;
    si->boss_slot = DT2_NO_SLOT;
    for (int i = 0; i < 4; i++) si->helper_slot[i] = DT2_NO_SLOT;
    dt2_nm_state_init(&si->phosani, 1);
    dt->solo_of[agent] = (uint8_t)s;

    if (boss_kind == DT2_BOSS_PHOSANI) {
        w_teleport(w, agent, osrs_world_pack_tile(DT2_NM_ENTRY_X, DT2_NM_ENTRY_Y, DT2_NM_PLANE));
    } else if (boss_kind == DT2_BOSS_VARDORVIS) {
        w_teleport(w, agent, osrs_world_pack_tile(DT2_VARD_ENTRY_X, DT2_VARD_ENTRY_Y, 0));
    } else if (boss_kind == DT2_BOSS_DUKE) {
        w_teleport(w, agent, osrs_world_pack_tile(DT2_DUKE_ENTRY_X, DT2_DUKE_ENTRY_Y, 0));
    } else if (boss_kind == DT2_BOSS_LEVIATHAN) {
        w_teleport(w, agent, osrs_world_pack_tile(DT2_LEV_ENTRY_X, DT2_LEV_ENTRY_Y, 0));
    } else if (boss_kind == DT2_BOSS_WHISPERER) {
        w_teleport(w, agent, osrs_world_pack_tile(DT2_WHISP_ENTRY_X, DT2_WHISP_ENTRY_Y, 0));
        if (!osrs_obj_inv_count(&w->agents[agent].inv, DT2_OBJ_BLACKSTONE_FRAG))
            w_give(w, agent, DT2_OBJ_BLACKSTONE_FRAG, 1);
    }
    dt2_solo_spawn_boss(w, si);
    return si;
}

static inline Dt2SoloInstance* world_phosani_enter(World* w, uint32_t agent) { return world_dt2_solo_enter(w, agent, DT2_BOSS_PHOSANI); }
static inline Dt2SoloInstance* world_vardorvis_enter(World* w, uint32_t agent) { return world_dt2_solo_enter(w, agent, DT2_BOSS_VARDORVIS); }
static inline Dt2SoloInstance* world_duke_enter(World* w, uint32_t agent) { return world_dt2_solo_enter(w, agent, DT2_BOSS_DUKE); }
static inline Dt2SoloInstance* world_leviathan_enter(World* w, uint32_t agent) { return world_dt2_solo_enter(w, agent, DT2_BOSS_LEVIATHAN); }
static inline Dt2SoloInstance* world_whisperer_enter(World* w, uint32_t agent) { return world_dt2_solo_enter(w, agent, DT2_BOSS_WHISPERER); }

/* ============================================================================
   VARDORVIS TICK & MECHANICS
   ============================================================================ */

static inline void world_vardorvis_pop_tendril(World* w, uint32_t agent) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt || dt->solo_of[agent] == DT2_NO_SLOT) return;
    Dt2SoloInstance* si = &dt->solo[dt->solo_of[agent]];
    if (!si->active || si->boss_kind != DT2_BOSS_VARDORVIS || !si->vard_tendril_active) return;
    si->vard_tendril_active = 0;
    w->agents[agent].frozen_until = 0;
}

static inline void dt2_vard_tick(World* w, Dt2SoloInstance* si) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t agent = si->agent;
    WorldAgent* a = &w->agents[agent];
    if (si->boss_slot == DT2_NO_SLOT) return;
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    uint16_t hp = w->combat.npc[bi].hp;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, DT2_RNG_BASE + 4000u);

    /* Dynamic Defence scaling: 215 at full HP -> 145 at low HP */
    dt->npcs[si->boss_slot].stats.def_level = (uint16_t)(145u + (70u * hp) / DT2_VARD_MAX_HP);
    dt->npcs[si->boss_slot].stats.str_level = (uint16_t)(360u - (90u * hp) / DT2_VARD_MAX_HP);

    /* Swinging Spinning Axes: move 2 tiles/tick across octagonal arena */
    for (int k = 0; k < 3; k++) {
        Dt2VardAxe* ax = &si->vard_axes[k];
        if (!ax->active) continue;
        if (ax->tele_ticks > 0) {
            ax->tele_ticks--;
            continue;
        }
        ax->x = (int16_t)(ax->x + ax->dx);
        ax->y = (int16_t)(ax->y + ax->dy);
        if (world_cheb(a->p.x, a->p.y, ax->x, ax->y) <= 1) {
            world_boss_damage_agent(w, agent, 25, bi, 1);
            si->vard_axes_hit++;
            if (si->vard_bleed_stacks < 5) si->vard_bleed_stacks = (uint8_t)(si->vard_bleed_stacks + 3);
            si->vard_bleed_tick = w->tick + 2u;
        }
        if (--ax->steps_left == 0) ax->active = 0;
    }

    /* Bleed DoT + Vardorvis heal */
    if (si->vard_bleed_stacks > 0 && w->tick >= si->vard_bleed_tick) {
        si->vard_bleed_stacks--;
        si->vard_bleed_tick = w->tick + 2u;
        world_boss_damage_agent(w, agent, 5, bi, 1);
        world_boss_heal_npc(w, bi, 5, DT2_VARD_MAX_HP);
        si->vard_bleed_dmg += 5;
        si->vard_healed += 5;
    }

    /* Strangled Head Gaze projectile landing */
    if (si->vard_head_active && w->tick >= si->vard_head_tick) {
        si->vard_head_active = 0;
        OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
        OverheadPrayer req = si->vard_head_style == ATTACK_STYLE_RANGED ? PRAYER_PROTECT_RANGED : PRAYER_PROTECT_MAGIC;
        if (oh != req) {
            int dmg = world_boss_npc_roll_hit_agent(w, agent, DT2_STATS_VARDORVIS.att_level, DT2_STATS_VARDORVIS.att_bonus_melee,
                                                    (AttackStyle)si->vard_head_style, 0, 35, 0, &st);
            world_boss_damage_agent(w, agent, dmg, bi, 1);
            world_prayers_set(a, 0);
            a->c.prayers_on = 0;
            si->vard_prayers_disabled++;
        }
    }

    /* Strangled Tendrils resolve if not escaped */
    if (si->vard_tendril_active && w->tick >= si->vard_tendril_tick) {
        si->vard_tendril_active = 0;
        a->frozen_until = 0;
        world_boss_damage_agent(w, agent, 30, bi, 1);
        world_boss_heal_npc(w, bi, 30, DT2_VARD_MAX_HP);
        si->vard_healed += 30;
    }

    /* Main melee attack + escalating speed (5t -> 4t <=66% -> 3t <=33%) + specials */
    if (w->tick < si->action_clock) return;
    uint32_t speed = hp <= 233 ? 3u : hp <= 466 ? 4u : 5u;
    int max_hit = hp <= 233 ? 50 : hp <= 466 ? 44 : 38;
    si->vard_atk_count++;

    /* Melee hit (accuracy roll vs player Defence, 25% chip through melee prayer, full + boss heal if unprayed) */
    OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
    int dmg = world_boss_npc_roll_hit_agent(w, agent, DT2_STATS_VARDORVIS.att_level, DT2_STATS_VARDORVIS.att_bonus_melee,
                                            ATTACK_STYLE_MELEE, MELEE_STYLE_SLASH, max_hit, 25, &st);
    world_npc_hit_in(a, bi, w->tick + 1u, dmg, ATTACK_STYLE_MELEE, 0);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, w->tick + 1u, WORLD_CUE_MELEE);
    if (oh != PRAYER_PROTECT_MELEE && dmg > 0) {
        int h = dmg / 2;
        world_boss_heal_npc(w, bi, h, DT2_VARD_MAX_HP);
        si->vard_healed += (uint32_t)h;
    }

    /* Every 2nd attack: spawn 2 axes (>66% HP) or 3 axes (<=66% HP) */
    if ((si->vard_atk_count % 2u) == 0u) {
        int want = hp <= 466 ? 3 : 2;
        int base = (int)encounter_rand_int(&st, 8);
        for (int k = 0; k < want; k++) {
            int e = (base + k * 2) & 7;
            si->vard_axes[k] = (Dt2VardAxe){
                .x = DT2_VARD_AXE_EDGE[e][0], .y = DT2_VARD_AXE_EDGE[e][1],
                .dx = (int8_t)DT2_VARD_AXE_EDGE[e][2], .dy = (int8_t)DT2_VARD_AXE_EDGE[e][3],
                .active = 1, .tele_ticks = 2, .steps_left = 8,
            };
            si->vard_axes_spawned++;
        }
        si->vard_axe_n = (uint8_t)want;
    }

    /* Every 3rd attack: Strangled Head Gaze (Ranged, or alternating Ranged/Magic below 33% HP) */
    if ((si->vard_atk_count % 3u) == 0u && !si->vard_head_active) {
        si->vard_head_active = 1;
        si->vard_head_style = (uint8_t)((hp <= 233 && (si->vard_heads_fired & 1u)) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED);
        si->vard_head_tick = w->tick + 3u;
        si->vard_heads_fired++;
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, si->vard_head_tick, world_style_cue(si->vard_head_style));
    }

    /* Every 5th attack: Strangled Tendrils capture */
    if ((si->vard_atk_count % 5u) == 0u && !si->vard_tendril_active) {
        si->vard_tendril_active = 1;
        si->vard_tendril_tick = w->tick + 5u;
        a->frozen_until = w->tick + 6u;
        a->route_n = a->route_i = 0;
        si->vard_tendrils_triggered++;
    }

    si->action_clock = w->tick + speed;
}

/* ============================================================================
   DUKE SUCELLUS PREP PHASE & BOSS FIGHT
   ============================================================================ */

static inline int dt2_duke_behind_pillar(const WorldAgent* a) {
    /* Verified against world-ld4.bin: side corridors x<=3032 / x>=3046 or pillar alcoves x<=3035 / x>=3043 */
    return a->p.x <= 3035 || a->p.x >= 3043 || a->p.y <= 6436;
}

__attribute__((cold, noinline)) static int world_duke_prep_action(World* w, uint32_t agent, Dt2DukePrepOp op) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt || dt->solo_of[agent] == DT2_NO_SLOT) return 0;
    Dt2SoloInstance* si = &dt->solo[dt->solo_of[agent]];
    if (!si->active || si->boss_kind != DT2_BOSS_DUKE || si->duke_awake) return 0;
    WorldAgent* a = &w->agents[agent];

    if (op == DT2_DUKE_PREP_ARDER) {
        w_give(w, agent, DT2_OBJ_ARDER_MUSH, 1);
        w_inv_del(w, agent, DT2_OBJ_ARDER_MUSH, 1);
        w_give(w, agent, DT2_OBJ_ARDER_POWDER, 1);
        return 1;
    }
    if (op == DT2_DUKE_PREP_MUSCA) {
        w_give(w, agent, DT2_OBJ_MUSCA_MUSH, 1);
        w_inv_del(w, agent, DT2_OBJ_MUSCA_MUSH, 1);
        w_give(w, agent, DT2_OBJ_MUSCA_POWDER, 1);
        return 1;
    }
    if (op == DT2_DUKE_PREP_SALT) {
        w_give(w, agent, DT2_OBJ_SALAX_SALT, 6);
        return 1;
    }
    if (op == DT2_DUKE_PREP_BREW) {
        if (!osrs_obj_inv_count(&a->inv, DT2_OBJ_ARDER_POWDER) ||
            !osrs_obj_inv_count(&a->inv, DT2_OBJ_MUSCA_POWDER) ||
            osrs_obj_inv_count(&a->inv, DT2_OBJ_SALAX_SALT) < 6u)
            return 0;
        w_inv_del(w, agent, DT2_OBJ_ARDER_POWDER, 1);
        w_inv_del(w, agent, DT2_OBJ_MUSCA_POWDER, 1);
        w_inv_del(w, agent, DT2_OBJ_SALAX_SALT, 6);
        w_give(w, agent, DT2_OBJ_DUKE_POTION, 1);
        return 1;
    }
    if (op == DT2_DUKE_PREP_FEED) {
        if (!osrs_obj_inv_count(&a->inv, DT2_OBJ_DUKE_POTION)) return 0;
        w_inv_del(w, agent, DT2_OBJ_DUKE_POTION, 1);
        si->duke_potions_fed++;
        if (si->duke_potions_fed >= 2 && si->boss_slot != DT2_NO_SLOT) {
            si->duke_awake = 1;
            uint32_t bi = dt->npcs[si->boss_slot].world_idx;
            dt->npcs[si->boss_slot].npc_id = DT2_NPC_DUKE_AWAKE;
            dt->npcs[si->boss_slot].attackable = 1;
            world_npc_show(w, bi, DT2_NPC_DUKE_AWAKE);
            si->action_clock = w->tick + 5u;
        }
        return 1;
    }
    return 0;
}

static inline void dt2_duke_tick(World* w, Dt2SoloInstance* si) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t agent = si->agent;
    WorldAgent* a = &w->agents[agent];
    if (si->boss_slot == DT2_NO_SLOT) return;
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    uint16_t hp = w->combat.npc[bi].hp;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, DT2_RNG_BASE + 5000u);

    /* Active Acid Vents damage */
    if (si->duke_vent_n) {
        if (w->tick >= si->duke_vent_end_tick) {
            si->duke_vent_n = 0;
        } else {
            for (uint8_t v = 0; v < si->duke_vent_n; v++) {
                if (a->p.x == (int)si->duke_vent_x[v] && a->p.y == (int)si->duke_vent_y[v]) {
                    world_boss_damage_agent(w, agent, 16, bi, 1);
                    si->duke_vent_hits++;
                    break;
                }
            }
        }
    }

    /* Eye Gaze Beam resolution (during prep AND fight: hide behind pillars!) */
    if (si->duke_gaze_active && w->tick >= si->duke_gaze_tick) {
        si->duke_gaze_active = 0;
        if (dt2_duke_behind_pillar(a)) {
            si->duke_gaze_dodged++;
        } else {
            world_boss_damage_agent(w, agent, 60 + (int)encounter_rand_int(&st, 26), bi, 1);
            si->duke_gaze_hits++;
        }
    }

    /* Prep phase hazards (periodic gaze + hallway vents) */
    if (!si->duke_awake) {
        if (w->tick >= si->action_clock) {
            si->duke_gaze_active = 1;
            si->duke_gaze_tick = w->tick + 3u;
            si->duke_gazes++;
            si->duke_vent_n = 2;
            si->duke_vent_x[0] = 3031; si->duke_vent_y[0] = 6444;
            si->duke_vent_x[1] = 3047; si->duke_vent_y[1] = 6444;
            si->duke_vent_end_tick = w->tick + 5u;
            si->action_clock = w->tick + 8u;
        }
        return;
    }

    /* Enrage below 25% HP (<= 121 HP): 5-tick -> 4-tick cycle */
    if (hp <= DT2_DUKE_MAX_HP / 4u && !si->duke_enraged) si->duke_enraged = 1;
    if (w->tick < si->action_clock) return;

    si->duke_atk_count++;
    uint32_t speed = si->duke_enraged ? 4u : 5u;

    /* Every 5th attack: Extremity Eye Gaze Beam (3-tick telegraph, hide behind pillar!) */
    if ((si->duke_atk_count % 5u) == 0u) {
        si->duke_gaze_active = 1;
        si->duke_gaze_tick = w->tick + 3u;
        si->duke_gazes++;
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, si->duke_gaze_tick, WORLD_CUE_SPECIAL);
        si->action_clock = w->tick + speed;
        return;
    }

    /* Every 3rd attack: spawn Acid Vents along melee row (y=6450..6451) */
    if ((si->duke_atk_count % 3u) == 0u) {
        si->duke_vent_n = 2;
        si->duke_vent_x[0] = (uint16_t)(3037 + encounter_rand_int(&st, 3));
        si->duke_vent_y[0] = 6451;
        si->duke_vent_x[1] = (uint16_t)(3040 + encounter_rand_int(&st, 3));
        si->duke_vent_y[1] = 6450;
        si->duke_vent_end_tick = w->tick + 6u;
    }

    /* Melee slam if player is in front center row, else Magic icicle spike (accuracy vs player Defence) */
    if (a->p.y >= 6449 && !dt2_duke_behind_pillar(a)) {
        int dmg = world_boss_npc_roll_hit_agent(w, agent, DT2_STATS_DUKE.att_level, DT2_STATS_DUKE.att_bonus_melee,
                                                ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, 48, 25, &st);
        world_npc_hit_in(a, bi, w->tick + 1u, dmg, ATTACK_STYLE_MELEE, 0);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, w->tick + 1u, WORLD_CUE_MELEE);
        si->duke_slams++;
    } else if (!dt2_duke_behind_pillar(a)) {
        int dmg = world_boss_npc_roll_hit_agent(w, agent, DT2_STATS_DUKE.magic_level, DT2_STATS_DUKE.att_bonus_magic,
                                                ATTACK_STYLE_MAGIC, 0, 36, 25, &st);
        world_npc_hit_in_cue(a, bi, w->tick + 2u, dmg, ATTACK_STYLE_MAGIC, 0, WORLD_CUE_MAGIC);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, w->tick + 2u, WORLD_CUE_MAGIC);
    }
    si->action_clock = w->tick + speed;
}

/* ============================================================================
   THE LEVIATHAN TICK & MECHANICS
   ============================================================================ */

static inline int dt2_lev_in_pathfinder(const World* w, const Dt2SoloInstance* si) {
    if (!si->lev_enraged || si->helper_slot[0] == DT2_NO_SLOT) return 0;
    const Dt2NmNpc* pf = &w->dt2_nm->npcs[si->helper_slot[0]];
    if (!pf->active) return 0;
    const WorldNpc* pn = &w->npcs[pf->world_idx];
    const WorldAgent* a = &w->agents[si->agent];
    return world_cheb(a->p.x, a->p.y, pn->x, pn->y) <= 2;
}

static inline int dt2_lev_at_weakspot(const Dt2SoloInstance* si, const WorldAgent* a) {
    /* Weakspot is opposite side of Leviathan's 7x7 pit (center 2081, 6372) */
    if (!si->lev_stunned) return 0;
    if (si->lev_weak_side == 0) return a->p.x <= 2076; /* West */
    if (si->lev_weak_side == 1) return a->p.x >= 2086; /* East */
    if (si->lev_weak_side == 2) return a->p.y <= 6367; /* South */
    return a->p.y >= 6377;                             /* North */
}

static inline void dt2_lev_on_shadow_stun(World* w, Dt2SoloInstance* si) {
    WorldAgent* a = &w->agents[si->agent];
    si->lev_stunned = 1;
    si->lev_stun_end_tick = w->tick + 10u;
    si->lev_volley_tier = 0;
    si->lev_volley_left = 4;
    memset(si->lev_orbs, 0, sizeof(si->lev_orbs));
    /* Place weakspot on the opposite side of Leviathan from the player */
    int dx = a->p.x - 2081, dy = a->p.y - 6372;
    if (abs(dx) >= abs(dy)) si->lev_weak_side = (uint8_t)(dx < 0 ? 1 : 0);
    else si->lev_weak_side = (uint8_t)(dy < 0 ? 3 : 2);
    si->lev_stuns++;
}

static inline void dt2_lev_tick(World* w, Dt2SoloInstance* si) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t agent = si->agent;
    WorldAgent* a = &w->agents[agent];
    if (si->boss_slot == DT2_NO_SLOT) return;
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    uint16_t hp = w->combat.npc[bi].hp;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, DT2_RNG_BASE + 6000u);

    /* 20% HP Enrage (<= 180 HP): spawn moving Abyssal Pathfinder (5x5 safe aura) */
    if (hp <= 180 && !si->lev_enraged) {
        si->lev_enraged = 1;
        si->lev_stunned = 0;
        si->lev_pf_wp = 0;
        si->lev_pf_step_cd = 2;
        si->helper_slot[0] = dt2_spawn_npc(w, agent, DT2_ROLE_LEV_PATHFINDER, 0, si->solo_idx, 0,
                                           DT2_NPC_LEVIATHAN_PATHFINDER, DT2_LEV_PF_WP[0][0], DT2_LEV_PF_WP[0][1],
                                           0, 1, 100, &DT2_STATS_TRIVIAL, 0);
    }

    /* Move Abyssal Pathfinder clockwise around arena perimeter */
    if (si->lev_enraged && si->helper_slot[0] != DT2_NO_SLOT && dt->npcs[si->helper_slot[0]].active) {
        uint32_t pi = dt->npcs[si->helper_slot[0]].world_idx;
        WorldNpc* pn = &w->npcs[pi];
        if (si->lev_pf_step_cd > 0) {
            si->lev_pf_step_cd--;
        } else {
            si->lev_pf_step_cd = 1;
            int tx = DT2_LEV_PF_WP[si->lev_pf_wp][0], ty = DT2_LEV_PF_WP[si->lev_pf_wp][1];
            if ((int)pn->x == tx && (int)pn->y == ty) {
                si->lev_pf_wp = (uint8_t)((si->lev_pf_wp + 1u) & 7u);
                tx = DT2_LEV_PF_WP[si->lev_pf_wp][0];
                ty = DT2_LEV_PF_WP[si->lev_pf_wp][1];
            }
            world_boss_step_toward(w, pi, tx, ty, 1, 1);
        }
    }

    /* Resolve in-flight 3-style orbs (PRAY ON IMPACT! Accuracy rolled vs player Defence, max 48 rng/mag, 50 melee) */
    int in_pf = dt2_lev_in_pathfinder(w, si);
    for (int k = 0; k < 8; k++) {
        if (!si->lev_orbs[k].active || w->tick < si->lev_orbs[k].land_tick) continue;
        si->lev_orbs[k].active = 0;
        uint8_t sty = si->lev_orbs[k].style;
        OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
        OverheadPrayer req = sty == ATTACK_STYLE_RANGED ? PRAYER_PROTECT_RANGED
                           : sty == ATTACK_STYLE_MAGIC ? PRAYER_PROTECT_MAGIC
                                                       : PRAYER_PROTECT_MELEE;
        int att_lvl = sty == ATTACK_STYLE_MELEE ? DT2_STATS_LEVIATHAN.att_level
                    : sty == ATTACK_STYLE_RANGED ? DT2_STATS_LEVIATHAN.ranged_level
                                                 : DT2_STATS_LEVIATHAN.magic_level;
        int att_bonus = sty == ATTACK_STYLE_MELEE ? DT2_STATS_LEVIATHAN.att_bonus_melee
                      : sty == ATTACK_STYLE_RANGED ? DT2_STATS_LEVIATHAN.att_bonus_ranged
                                                   : DT2_STATS_LEVIATHAN.att_bonus_magic;
        int max_hit = sty == ATTACK_STYLE_MELEE ? 50 : 48;
        if (si->lev_enraged && !in_pf) {
            /* Outside Abyssal Pathfinder aura: attacks pierce prayer */
            int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bonus, (AttackStyle)sty, MELEE_STYLE_CRUSH,
                                                    max_hit, 100, &st);
            world_boss_damage_agent(w, agent, dmg, bi, 1);
            si->lev_pf_pierce_hits++;
        } else if (oh == req) {
            si->lev_orbs_blocked++;
        } else {
            int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bonus, (AttackStyle)sty, MELEE_STYLE_CRUSH,
                                                    max_hit, 0, &st);
            world_boss_damage_agent(w, agent, dmg, bi, 1);
            si->lev_orbs_hit++;
        }
    }

    /* Resolve Lightning Chase (strikes previous tick's tile) */
    if (si->lev_lightning_left > 0) {
        if (a->p.x == (int)si->lev_light_x && a->p.y == (int)si->lev_light_y) {
            world_boss_damage_agent(w, agent, 25, bi, 1);
            si->lev_lightning_hits++;
        }
        si->lev_light_x = (uint16_t)a->p.x;
        si->lev_light_y = (uint16_t)a->p.y;
        si->lev_lightning_left--;
    }

    /* Resolve Boulder Drop (Debris Fall) */
    if (si->lev_boulder_n && w->tick >= si->lev_boulder_tick) {
        for (uint8_t b = 0; b < si->lev_boulder_n; b++) {
            if (a->p.x == (int)si->lev_boulder_x[b] && a->p.y == (int)si->lev_boulder_y[b]) {
                world_boss_damage_agent(w, agent, 25, bi, 1);
                si->lev_boulder_hits++;
                break;
            }
        }
        si->lev_boulder_n = 0;
    }

    /* Stun window (after Shadow spell) -> triggers Lightning or Boulder special on wake */
    if (si->lev_stunned) {
        if (w->tick >= si->lev_stun_end_tick) {
            si->lev_stunned = 0;
            if ((si->lev_spec_toggle++ & 1u) == 0u) {
                si->lev_lightning_left = 5;
                si->lev_light_x = (uint16_t)a->p.x;
                si->lev_light_y = (uint16_t)a->p.y;
            } else {
                si->lev_boulder_n = 3;
                si->lev_boulder_x[0] = (uint16_t)a->p.x;
                si->lev_boulder_y[0] = (uint16_t)a->p.y;
                si->lev_boulder_x[1] = (uint16_t)(a->p.x + 1);
                si->lev_boulder_y[1] = (uint16_t)a->p.y;
                si->lev_boulder_x[2] = (uint16_t)a->p.x;
                si->lev_boulder_y[2] = (uint16_t)(a->p.y + 1);
                si->lev_boulder_tick = w->tick + 2u;
            }
            si->lev_orb_next_tick = w->tick + 4u;
        }
        return;
    }

    /* Accelerating 3-style Orb Volleys */
    if (w->tick < si->lev_orb_next_tick) return;
    int slot = -1;
    for (int k = 0; k < 8; k++)
        if (!si->lev_orbs[k].active) { slot = k; break; }
    if (slot >= 0) {
        uint8_t sty = si->lev_enraged
                          ? (uint8_t)((si->lev_orbs_fired & 1u) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED)
                          : (uint8_t)(encounter_rand_int(&st, 3) == 0 ? ATTACK_STYLE_RANGED
                                      : encounter_rand_int(&st, 2) == 0 ? ATTACK_STYLE_MAGIC
                                                                        : ATTACK_STYLE_MELEE);
        si->lev_orbs[slot] = (Dt2Orb){.land_tick = w->tick + 3u, .style = sty, .active = 1};
        si->lev_orbs_fired++;
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, w->tick + 3u, world_style_cue(sty));
    }
    if (si->lev_enraged) {
        si->lev_orb_next_tick = w->tick + 2u;
        return;
    }
    if (si->lev_volley_left > 0) si->lev_volley_left--;
    if (si->lev_volley_left == 0) {
        if (si->lev_volley_tier < 4) si->lev_volley_tier++;
        si->lev_volley_left = (uint8_t)(4u + si->lev_volley_tier);
        si->lev_orb_next_tick = w->tick + 4u; /* Brief pause between volleys */
    } else {
        uint32_t cad = si->lev_volley_tier == 0 ? 3u : si->lev_volley_tier <= 2 ? 2u : 1u;
        si->lev_orb_next_tick = w->tick + cad;
    }
}

/* ============================================================================
   THE WHISPERER TICK & MECHANICS (SANITY, SHADOW REALM, TENTACLES, SPECIALS)
   ============================================================================ */

static inline void dt2_whisp_drain_sanity(World* w, Dt2SoloInstance* si, uint32_t bi, int amt) {
    si->whisp_sanity = (int16_t)(si->whisp_sanity - amt);
    if (si->whisp_sanity <= 0) {
        si->whisp_sanity = 0;
        world_boss_damage_agent(w, si->agent, 45, bi, 1);
        si->whisp_insanity_hits++;
    }
}

static inline void dt2_whisp_gain_sanity(Dt2SoloInstance* si, int amt) {
    si->whisp_sanity = (int16_t)(si->whisp_sanity + amt);
    if (si->whisp_sanity > 100) si->whisp_sanity = 100;
}

__attribute__((cold, noinline)) static int world_whisperer_toggle_shadow(World* w, uint32_t agent) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt || dt->solo_of[agent] == DT2_NO_SLOT) return 0;
    Dt2SoloInstance* si = &dt->solo[dt->solo_of[agent]];
    if (!si->active || si->boss_kind != DT2_BOSS_WHISPERER || si->whisp_enraged) return 0;
    si->whisp_shadow_realm ^= 1u;
    si->whisp_shadow_toggles++;
    return 1;
}

static inline void dt2_whisp_start_special(World* w, Dt2SoloInstance* si, uint8_t sp, uint32_t* st) {
    si->whisp_special = sp;
    if (sp == DT2_WHISP_SP_PILLARS) {
        /* 3 Soul Pillars with distinct HP; player enters Shadow Realm & hides behind highest-HP pillar */
        si->whisp_pillar_x[0] = 2650; si->whisp_pillar_y[0] = 6368; si->whisp_pillar_hp[0] = 40;
        si->whisp_pillar_x[1] = 2656; si->whisp_pillar_y[1] = 6376; si->whisp_pillar_hp[1] = 100;
        si->whisp_pillar_x[2] = 2662; si->whisp_pillar_y[2] = 6368; si->whisp_pillar_hp[2] = 60;
        si->whisp_pillar_best = 1;
        si->whisp_sp_tick = w->tick + 6u;
    } else if (sp == DT2_WHISP_SP_GHOSTS) {
        /* 4 Vita/Sanitas Ghosts visible/killable in Shadow Realm */
        static const uint16_t GPOS[4][2] = {{2651, 6372}, {2661, 6372}, {2651, 6364}, {2661, 6364}};
        si->whisp_ghost_alive = 0;
        for (int g = 0; g < 4; g++) {
            if (si->helper_slot[g] != DT2_NO_SLOT) dt2_despawn_slot(w, si->helper_slot[g]);
            si->helper_slot[g] = dt2_spawn_npc(w, si->agent, DT2_ROLE_WHISP_GHOST, (uint8_t)g, si->solo_idx, 0,
                                               DT2_NPC_WHISPERER_GHOST, GPOS[g][0], GPOS[g][1], 0, 1, 10, &DT2_STATS_TRIVIAL, 1);
            si->whisp_ghost_alive++;
        }
        si->whisp_sp_tick = w->tick + 12u;
    } else if (sp == DT2_WHISP_SP_ORBS) {
        /* Green (safe/sanity) and Blue (danger) Orb tiles visible in Shadow Realm */
        si->whisp_orb_n = 4;
        static const uint16_t OPOS[4][2] = {{2654, 6372}, {2658, 6372}, {2654, 6364}, {2658, 6364}};
        for (int k = 0; k < 4; k++) {
            si->whisp_orb_x[k] = OPOS[k][0];
            si->whisp_orb_y[k] = OPOS[k][1];
            si->whisp_orb_good[k] = (uint8_t)(k < 2 ? 1 : 0);
            si->whisp_orb_used[k] = 0;
        }
        (void)st;
        si->whisp_sp_tick = w->tick + 10u;
    }
}

static inline void dt2_whisp_tick(World* w, Dt2SoloInstance* si) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t agent = si->agent;
    WorldAgent* a = &w->agents[agent];
    if (si->boss_slot == DT2_NO_SLOT) return;
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    uint16_t hp = w->combat.npc[bi].hp;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | bi, DT2_RNG_BASE + 7000u);

    /* Shadow Realm passive sanity drain (-2/tick) */
    if (si->whisp_shadow_realm) dt2_whisp_drain_sanity(w, si, bi, si->whisp_enraged ? 1 : 2);
    if (a->c.life != WORLD_LIFE_ALIVE) return;

    /* Authentic HP-threshold specials: 80% Orbs (720), 55% Ghosts (495), 30% Pillars (270), Enrage at 140 HP */
    if (hp <= 720 && !(si->whisp_sp_done_mask & 1u) && si->whisp_special == DT2_WHISP_SP_NONE) {
        si->whisp_sp_done_mask |= 1u;
        dt2_whisp_start_special(w, si, DT2_WHISP_SP_ORBS, &st);
    } else if (hp <= 495 && !(si->whisp_sp_done_mask & 2u) && si->whisp_special == DT2_WHISP_SP_NONE) {
        si->whisp_sp_done_mask |= 2u;
        dt2_whisp_start_special(w, si, DT2_WHISP_SP_GHOSTS, &st);
    } else if (hp <= 270 && !(si->whisp_sp_done_mask & 4u) && si->whisp_special == DT2_WHISP_SP_NONE) {
        si->whisp_sp_done_mask |= 4u;
        dt2_whisp_start_special(w, si, DT2_WHISP_SP_PILLARS, &st);
    } else if (hp <= 140 && !si->whisp_enraged) {
        si->whisp_enraged = 1;
        si->whisp_shadow_realm = 1;
        si->whisp_special = DT2_WHISP_SP_NONE;
        si->action_clock = w->tick + 2u;
    }

    /* Resolve active Shadow Realm specials */
    if (si->whisp_special == DT2_WHISP_SP_PILLARS && w->tick >= si->whisp_sp_tick) {
        si->whisp_special = DT2_WHISP_SP_NONE;
        uint8_t b = si->whisp_pillar_best;
        if (world_cheb(a->p.x, a->p.y, si->whisp_pillar_x[b], si->whisp_pillar_y[b]) <= 1) {
            si->whisp_pillars_passed++;
        } else {
            world_boss_damage_agent(w, agent, 50, bi, 1);
            dt2_whisp_drain_sanity(w, si, bi, 25);
        }
    } else if (si->whisp_special == DT2_WHISP_SP_GHOSTS) {
        if (si->whisp_ghost_alive == 0 || w->tick >= si->whisp_sp_tick) {
            for (int g = 0; g < 4; g++) {
                if (si->helper_slot[g] != DT2_NO_SLOT && dt->npcs[si->helper_slot[g]].active) {
                    dt2_despawn_slot(w, si->helper_slot[g]);
                    si->helper_slot[g] = DT2_NO_SLOT;
                    world_boss_heal_npc(w, bi, 30, DT2_WHISP_MAX_HP);
                }
            }
            si->whisp_ghost_alive = 0;
            si->whisp_special = DT2_WHISP_SP_NONE;
        }
    } else if (si->whisp_special == DT2_WHISP_SP_ORBS) {
        if (si->whisp_shadow_realm) {
            for (uint8_t k = 0; k < si->whisp_orb_n; k++) {
                if (si->whisp_orb_used[k]) continue;
                if (a->p.x == (int)si->whisp_orb_x[k] && a->p.y == (int)si->whisp_orb_y[k]) {
                    si->whisp_orb_used[k] = 1;
                    if (si->whisp_orb_good[k]) dt2_whisp_gain_sanity(si, 10), si->whisp_orbs_collected++;
                    else dt2_whisp_drain_sanity(w, si, bi, 15);
                }
            }
        }
        if (w->tick >= si->whisp_sp_tick) {
            for (uint8_t k = 0; k < si->whisp_orb_n; k++)
                if (si->whisp_orb_good[k] && !si->whisp_orb_used[k]) world_boss_damage_agent(w, agent, 20, bi, 1);
            si->whisp_orb_n = 0;
            si->whisp_special = DT2_WHISP_SP_NONE;
        }
    }

    /* Resolve in-flight projectiles (pray on impact, accuracy vs player Defence) */
    for (int k = 0; k < 6; k++) {
        if (!si->whisp_orbs[k].active || w->tick < si->whisp_orbs[k].land_tick) continue;
        si->whisp_orbs[k].active = 0;
        uint8_t sty = si->whisp_orbs[k].style;
        OverheadPrayer oh = osrs_prayer_overhead(a->c.prayers_on);
        OverheadPrayer req = sty == ATTACK_STYLE_RANGED ? PRAYER_PROTECT_RANGED
                           : sty == ATTACK_STYLE_MAGIC ? PRAYER_PROTECT_MAGIC
                                                       : PRAYER_PROTECT_MELEE;
        if (oh != req) {
            int att_lvl = sty == ATTACK_STYLE_MELEE ? DT2_STATS_WHISPERER.att_level
                        : sty == ATTACK_STYLE_RANGED ? DT2_STATS_WHISPERER.ranged_level
                                                     : DT2_STATS_WHISPERER.magic_level;
            int att_bonus = sty == ATTACK_STYLE_MELEE ? DT2_STATS_WHISPERER.att_bonus_melee
                          : sty == ATTACK_STYLE_RANGED ? DT2_STATS_WHISPERER.att_bonus_ranged
                                                       : DT2_STATS_WHISPERER.att_bonus_magic;
            int max_hit = sty == ATTACK_STYLE_MELEE ? 32 : 30;
            int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bonus, (AttackStyle)sty, MELEE_STYLE_SLASH,
                                                    max_hit, 0, &st);
            world_boss_damage_agent(w, agent, dmg, bi, 1);
            dt2_whisp_drain_sanity(w, si, bi, 15);
        }
    }

    /* Resolve Tentacle eruption (dodge after every volley / during enrage) */
    if (si->whisp_tent_n && w->tick >= si->whisp_tent_tick) {
        for (uint8_t t = 0; t < si->whisp_tent_n; t++) {
            if (a->p.x == (int)si->whisp_tent_x[t] && a->p.y == (int)si->whisp_tent_y[t]) {
                world_boss_damage_agent(w, agent, 20, bi, 1);
                dt2_whisp_drain_sanity(w, si, bi, 15);
                si->whisp_tent_hits++;
                break;
            }
        }
        si->whisp_tent_n = 0;
    }

    /* Volleys & Enrage attack cadence */
    if (si->whisp_special != DT2_WHISP_SP_NONE || w->tick < si->action_clock) return;
    int slot = -1;
    for (int k = 0; k < 6; k++)
        if (!si->whisp_orbs[k].active) { slot = k; break; }

    if (si->whisp_enraged) {
        /* 15% HP Enrage: rapid alternating 2x Ranged / 2x Magic + tentacles every 2t */
        uint8_t sty = (uint8_t)(((si->whisp_enrage_pair++ >> 1) & 1u) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED);
        if (slot >= 0) {
            si->whisp_orbs[slot] = (Dt2Orb){.land_tick = w->tick + 2u, .style = sty, .active = 1};
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, w->tick + 2u, world_style_cue(sty));
        }
        si->whisp_tent_n = 1;
        si->whisp_tent_x[0] = (uint16_t)a->p.x;
        si->whisp_tent_y[0] = (uint16_t)a->p.y;
        si->whisp_tent_tick = w->tick + 2u;
        si->action_clock = w->tick + 2u;
        return;
    }

    const WorldNpc* bn = &w->npcs[bi];
    int dist = encounter_rect_distance(bn->x, bn->y, bn->size, a->p.x, a->p.y, 1);
    uint8_t sty = (uint8_t)(dist <= 1 ? ATTACK_STYLE_MELEE
                            : (encounter_rand_int(&st, 2) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED));
    if (slot >= 0) {
        si->whisp_orbs[slot] = (Dt2Orb){.land_tick = w->tick + 2u, .style = sty, .active = 1};
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | bi, agent, WORLD_SWING_NPC, 0, 0, w->tick + 2u, world_style_cue(sty));
    }
    si->whisp_volley_left--;
    if (si->whisp_volley_left == 0) {
        /* Tentacle dodge after every 3-hit volley */
        si->whisp_volleys++;
        si->whisp_volley_left = 3;
        si->whisp_tent_n = 3;
        si->whisp_tent_x[0] = (uint16_t)a->p.x;     si->whisp_tent_y[0] = (uint16_t)a->p.y;
        si->whisp_tent_x[1] = (uint16_t)(a->p.x+1); si->whisp_tent_y[1] = (uint16_t)(a->p.y+1);
        si->whisp_tent_x[2] = (uint16_t)(a->p.x-1); si->whisp_tent_y[2] = (uint16_t)(a->p.y-1);
        si->whisp_tent_tick = w->tick + 2u;
        si->action_clock = w->tick + 5u;
    } else {
        si->action_clock = w->tick + 1u;
    }
}

/* ============================================================================
   ENGINE & COMBAT HOOKS
   ============================================================================ */

static inline const OsrsNpcCombat* world_dt2_nm_npc_combat(const World* w, uint32_t i) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    uint8_t slot = dt2_slot_of(dt, w, i);
    if (slot == DT2_NO_SLOT) world_abort("world_dt2_nm_npc_combat: unowned npc");
    return &dt->npcs[slot].stats;
}

static inline uint8_t world_dt2_nm_npc_attack_op(const World* w, uint32_t i) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    uint8_t slot = dt2_slot_of(dt, w, i);
    return (slot != DT2_NO_SLOT && dt->npcs[slot].attackable) ? 2 : 0;
}

static inline int world_dt2_nm_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    uint8_t slot = dt2_slot_of(dt, w, i);
    if (slot == DT2_NO_SLOT || !dt->npcs[slot].active || !dt->npcs[slot].attackable) return 0;
    return world_dt2_nm_can_target(w, agent, i);
}

static inline int world_dt2_nm_is_leviathan(const World* w, uint32_t i) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt) return 0;
    uint8_t slot = dt2_slot_of(dt, w, i);
    return slot != DT2_NO_SLOT && dt->npcs[slot].active && dt->npcs[slot].role == DT2_ROLE_LEV_BOSS;
}

static inline uint32_t world_dt2_nm_attack_delay_extra(const World* w, uint32_t agent) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt) return 0;
    if (dt->nm.in_nm[agent] && w->tick < dt->nm.spore_debuff_until[agent]) return 1u;
    uint8_t s = dt->solo_of[agent];
    if (s != DT2_NO_SLOT && dt->solo[s].boss_kind == DT2_BOSS_PHOSANI && w->tick < dt->solo[s].phosani.spore_debuff_until[agent])
        return 1u;
    return 0;
}

static inline void world_dt2_nm_on_consume(World* w, uint32_t agent, uint16_t obj) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt) return;
    int is_cure = (obj == DT2_OBJ_SANFEW_4 || obj == DT2_OBJ_SANFEW_3 || obj == DT2_OBJ_SANFEW_2 || obj == DT2_OBJ_SANFEW_1 ||
                   obj == DT2_OBJ_RELICYM_4 || obj == DT2_OBJ_RELICYM_3 || obj == DT2_OBJ_RELICYM_2 || obj == DT2_OBJ_RELICYM_1);
    if (!is_cure) return;
    if (dt->nm.parasite_pending && dt->nm.parasite_agent == agent && !dt->nm.parasite_cured) {
        dt->nm.parasite_cured = 1;
        dt->nm.parasites_cured++;
    }
    uint8_t s = dt->solo_of[agent];
    if (s != DT2_NO_SLOT && dt->solo[s].boss_kind == DT2_BOSS_PHOSANI) {
        Dt2NightmareState* ps = &dt->solo[s].phosani;
        if (ps->parasite_pending && ps->parasite_agent == agent && !ps->parasite_cured) {
            ps->parasite_cured = 1;
            ps->parasites_cured++;
        }
    }
}

static inline int world_dt2_nm_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint8_t slot = dt2_slot_of(dt, w, i);
    if (slot == DT2_NO_SLOT || !dt->npcs[slot].active) return damage;
    const Dt2NmNpc* nn = &dt->npcs[slot];

    if (nn->role == DT2_ROLE_NM_TOTEM) {
        /* Authentic OSRS Wiki: Magic attacks deal DOUBLE charge to Nightmare Totems! */
        if (style == ATTACK_STYLE_MAGIC) return damage > 0 ? damage * 2 : (max_hit > 0 ? max_hit : 20);
        return damage;
    }
    if (nn->role == DT2_ROLE_NM_SLEEPWALKER || nn->role == DT2_ROLE_WHISP_GHOST) {
        return damage < 10 ? 10 : damage; /* Guaranteed one-shot on 10 HP sleepwalkers / ghosts */
    }
    if (nn->role == DT2_ROLE_LEV_BOSS && nn->inst_slot < DT2_MAX_SOLO) {
        Dt2SoloInstance* si = &dt->solo[nn->inst_slot];
        if (si->lev_stunned) {
            if (dt2_lev_at_weakspot(si, &w->agents[agent])) {
                si->lev_weakspot_hits++;
                int floor_d = max_hit / 4;
                int boosted = (damage * 3) / 2;
                return boosted > floor_d ? boosted : (floor_d > 1 ? floor_d : 1);
            }
            return damage > DT2_LEV_STUNNED_DAMAGE_CAP ? DT2_LEV_STUNNED_DAMAGE_CAP : damage;
        }
        if (si->lev_enraged) {
            if (dt2_lev_in_pathfinder(w, si)) {
                si->lev_pf_buff_hits++;
                int floor_d = max_hit / 5;
                if (floor_d < 1) floor_d = 1;
                return damage < floor_d ? floor_d : damage;
            }
            return damage / 2;
        }
    }
    return damage;
}

static inline void world_dt2_nm_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint8_t slot = dt2_slot_of(dt, w, i);
    if (slot == DT2_NO_SLOT || !dt->npcs[slot].active) return;
    Dt2NmNpc* nn = &dt->npcs[slot];
    WorldNpcCombat* c = &w->combat.npc[i];
    int damage = hit->damage;

    /* Shadow spell stuns The Leviathan! */
    if (nn->role == DT2_ROLE_LEV_BOSS && hit->ancient &&
        OSRS_ANCIENT_SPELLS[hit->ancient - 1].element == OSRS_ANCIENT_SHADOW && nn->inst_slot < DT2_MAX_SOLO) {
        Dt2SoloInstance* si = &dt->solo[nn->inst_slot];
        if (!si->lev_enraged && !si->lev_stunned) dt2_lev_on_shadow_stun(w, si);
    }

    if (nn->role == DT2_ROLE_NM_BOSS) {
        Dt2NightmareState* ns = nn->is_shared_nm ? &dt->nm : &dt->solo[nn->inst_slot].phosani;
        if (ns->stage == DT2_NM_STAGE_SHIELD) {
            int dealt = damage < (int)ns->shield ? damage : (int)ns->shield;
            ns->shield = (uint16_t)(ns->shield - dealt);
            ns->dmg[agent] += (uint32_t)dealt;
            world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
            if (ns->shield == 0) dt2_nm_enter_totem_stage(w, ns);
            return;
        }
        if (ns->stage == DT2_NM_STAGE_FINAL_BURN) {
            int dealt = world_boss_damage_npc(w, i, damage);
            ns->dmg[agent] += (uint32_t)dealt;
            world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
            if (!c->hp) dt2_nm_on_killed(w, ns, nn->is_shared_nm ? WORLD_NO_AGENT : dt->solo[nn->inst_slot].agent);
            return;
        }
        return;
    }

    if (nn->role == DT2_ROLE_NM_TOTEM) {
        Dt2NightmareState* ns = nn->is_shared_nm ? &dt->nm : &dt->solo[nn->inst_slot].phosani;
        if (ns->stage != DT2_NM_STAGE_TOTEMS) return;
        int t = nn->sub_idx;
        int rem = (int)ns->totem_max - (int)ns->totem_charge[t];
        int add = damage < rem ? damage : rem;
        ns->totem_charge[t] = (uint16_t)(ns->totem_charge[t] + add);
        ns->dmg[agent] += (uint32_t)add;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, add, WORLD_SWING_WEAPON, 0, 0);
        if (ns->totem_charge[t] >= ns->totem_max) {
            nn->attackable = 0;
            world_npc_show(w, i, DT2_TOTEM_NPC_CHARGED[t]);
            uint32_t owner = nn->is_shared_nm ? agent : dt->solo[nn->inst_slot].agent;
            dt2_nm_check_totems_complete(w, ns, owner, nn->inst_slot);
        }
        return;
    }

    if (nn->role == DT2_ROLE_NM_SLEEPWALKER || nn->role == DT2_ROLE_NM_PARASITE || nn->role == DT2_ROLE_NM_HUSK) {
        world_boss_land_weapon_hit(w, agent, i, damage);
        if (c->hp) return;
        Dt2NightmareState* ns = nn->is_shared_nm ? &dt->nm : &dt->solo[nn->inst_slot].phosani;
        int role = nn->role, sub = nn->sub_idx;
        dt2_despawn_slot(w, slot);
        if (role == DT2_ROLE_NM_SLEEPWALKER) {
            ns->walker_slot[sub] = DT2_NO_SLOT;
            if (ns->walkers_alive > 0) ns->walkers_alive--;
            ns->sleepwalkers_killed++;
        } else if (role == DT2_ROLE_NM_PARASITE) {
            ns->parasite_slot = DT2_NO_SLOT;
        } else {
            ns->husk_slot[sub] = DT2_NO_SLOT;
            if (ns->husk_slot[0] == DT2_NO_SLOT && ns->husk_slot[1] == DT2_NO_SLOT && ns->husk_agent != WORLD_NO_AGENT) {
                w->agents[ns->husk_agent].frozen_until = 0;
                ns->husk_agent = WORLD_NO_AGENT;
            }
        }
        return;
    }

    if (nn->inst_slot >= DT2_MAX_SOLO) return;
    Dt2SoloInstance* si = &dt->solo[nn->inst_slot];
    world_boss_land_weapon_hit(w, agent, i, damage);
    if (c->hp) return;
    if (nn->role == DT2_ROLE_WHISP_GHOST) {
        int sub = nn->sub_idx;
        dt2_despawn_slot(w, slot);
        si->helper_slot[sub] = DT2_NO_SLOT;
        if (si->whisp_ghost_alive > 0) si->whisp_ghost_alive--;
        si->whisp_ghosts_killed++;
        /* Vita heals HP + sanity; Sanitas restores +20 sanity */
        if ((sub & 1) == 0) world_gear_agent_heal(&w->agents[agent], 15, 0), dt2_whisp_gain_sanity(si, 10);
        else dt2_whisp_gain_sanity(si, 20);
        return;
    }

    /* Main 4 DT2 bosses */
    uint32_t drop_tile = osrs_world_pack_tile((uint32_t)w->agents[agent].p.x, (uint32_t)w->agents[agent].p.y, 0);
    if (si->boss_kind == DT2_BOSS_WHISPERER) si->whisp_sanity = 100, si->whisp_shadow_realm = 0;
    dt2_roll_boss_loot(w, si->boss_kind, agent, drop_tile);
    dt2_solo_despawn_npcs(w, si);
    si->respawn_tick = w->tick + 12u;
}

static inline void world_dt2_nm_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage) {
    (void)w;
    (void)agent;
    (void)source;
    (void)damage;
}

/* Desert Treasure II - The Fallen Empire: the first five kills are counted per post-quest boss. */
static inline int world_dt2_grave_discount(const World* w, uint32_t agent) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt || dt->solo_of[agent] == DT2_NO_SLOT) return 0;
    const Dt2SoloInstance* si = &dt->solo[dt->solo_of[agent]];
    return si->boss_kind <= DT2_BOSS_WHISPERER && dt->dt2_kc[si->boss_kind][agent] < 5 &&
           dt2_in_boss_arena(&w->agents[agent], si->boss_kind);
}

/** Redirects the four DT2 bosses' graves outside their instances. */
static inline int world_dt2_nm_grave_tile(const World* w, uint32_t agent, uint32_t* grave_tile) {
    if (!w || !grave_tile || agent >= w->agent_count) return 0;
    const WorldAgent* a = &w->agents[agent];
    const struct WorldDt2Nm* dt = w->dt2_nm;
    if (dt && dt->solo_of[agent] != DT2_NO_SLOT) {
        uint8_t bk = dt->solo[dt->solo_of[agent]].boss_kind;
        if (bk == DT2_BOSS_VARDORVIS) { *grave_tile = osrs_world_pack_tile(DT2_VARD_EXIT_X, DT2_VARD_EXIT_Y, 0); return 1; }
        if (bk == DT2_BOSS_DUKE) { *grave_tile = osrs_world_pack_tile(DT2_DUKE_EXIT_X, DT2_DUKE_EXIT_Y, 0); return 1; }
        if (bk == DT2_BOSS_LEVIATHAN) { *grave_tile = osrs_world_pack_tile(DT2_LEV_EXIT_X, DT2_LEV_EXIT_Y, 0); return 1; }
        if (bk == DT2_BOSS_WHISPERER) { *grave_tile = osrs_world_pack_tile(DT2_WHISP_EXIT_X, DT2_WHISP_EXIT_Y, 0); return 1; }
    }
    if (dt2_in_boss_arena(a, DT2_BOSS_VARDORVIS)) { *grave_tile = osrs_world_pack_tile(DT2_VARD_EXIT_X, DT2_VARD_EXIT_Y, 0); return 1; }
    if (dt2_in_boss_arena(a, DT2_BOSS_DUKE)) { *grave_tile = osrs_world_pack_tile(DT2_DUKE_EXIT_X, DT2_DUKE_EXIT_Y, 0); return 1; }
    if (dt2_in_boss_arena(a, DT2_BOSS_LEVIATHAN)) { *grave_tile = osrs_world_pack_tile(DT2_LEV_EXIT_X, DT2_LEV_EXIT_Y, 0); return 1; }
    if (dt2_in_boss_arena(a, DT2_BOSS_WHISPERER)) { *grave_tile = osrs_world_pack_tile(DT2_WHISP_EXIT_X, DT2_WHISP_EXIT_Y, 0); return 1; }
    return 0;
}

static inline int world_dt2_nm_on_agent_death(World* w, uint32_t agent) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint8_t solo = dt->solo_of[agent], service = WORLD_RETRIEVAL_NONE;
    /* The shared boss can despawn while its last participant is still dying. */
    if (dt2_in_nm_arena(&w->agents[agent])) {
        if (solo != DT2_NO_SLOT && dt->solo[solo].boss_kind == DT2_BOSS_PHOSANI) service = WORLD_RETRIEVAL_PHOSANI;
        else if (dt->nm.in_nm[agent]) service = WORLD_RETRIEVAL_NIGHTMARE;
        if (service != WORLD_RETRIEVAL_NONE) world_retrieval_store(w, agent, service, DT2_NM_RETRIEVAL_FEE);
    }
    if (dt->nm.in_nm[agent]) {
        dt->nm.in_nm[agent] = 0;
        if (dt->nm.husk_agent == agent) dt->nm.husk_agent = WORLD_NO_AGENT;
        if (dt2_nm_first_agent(w, &dt->nm, WORLD_NO_AGENT) == WORLD_NO_AGENT && dt->nm.active)
            dt2_nm_despawn_all(w, &dt->nm);
    }
    if (solo != DT2_NO_SLOT) world_dt2_solo_leave(w, agent, 0);
    return service != WORLD_RETRIEVAL_NONE;
}

static inline uint16_t world_dt2_nm_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (t->kind == WORLD_TARGET_NPC && __builtin_expect(w->dt2_nm != NULL, 0) && world_dt2_nm_owns_npc(w, t->handle)) {
        const struct WorldDt2Nm* dt = w->dt2_nm;
        uint8_t slot = dt2_slot_of(dt, w, t->handle);
        if (slot != DT2_NO_SLOT && dt->npcs[slot].active) {
            const Dt2NmNpc* nn = &dt->npcs[slot];
            /* Vardorvis Strangled Tendrils: clicking op 1 or 3 pops tendrils even while frozen (OP or AP) */
            if (nn->role == DT2_ROLE_VARD_BOSS && (t->op == 1 || t->op == 3) &&
                nn->inst_slot < DT2_MAX_SOLO && dt->solo[nn->inst_slot].vard_tendril_active)
                return WORLD_SCRIPT_DT2_NIGHTMARE;
            /* Duke Sucellus asleep: Feed op 1 or Use Duke potion */
            if (trigger == WORLD_TRIGGER_OP && nn->role == DT2_ROLE_DUKE_BOSS &&
                nn->inst_slot < DT2_MAX_SOLO && !dt->solo[nn->inst_slot].duke_awake &&
                ((t->op == WORLD_OP_USE && t->use_obj == DT2_OBJ_DUKE_POTION) || t->op == 1))
                return WORLD_SCRIPT_DT2_NIGHTMARE;
        }
    }
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_IF && t->type == WORLD_MODAL_NONE && t->handle == DT2_BUTTON_VARD_TENDRIL &&
        __builtin_expect(w->dt2_nm != NULL, 0))
        return WORLD_SCRIPT_DT2_NIGHTMARE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == DT2_LOC_NM_BARRIER || cid == DT2_LOC_PHOSANI_PORTAL || cid == DT2_LOC_VARDORVIS_ENTRY ||
            cid == DT2_LOC_DUKE_GATE || cid == DT2_LOC_DUKE_ARDER_1 || cid == DT2_LOC_DUKE_ARDER_2 ||
            cid == DT2_LOC_DUKE_MUSCA_1 || cid == DT2_LOC_DUKE_MUSCA_2 || cid == DT2_LOC_DUKE_SALT ||
            cid == DT2_LOC_DUKE_VAT_EMPTY || cid == DT2_LOC_DUKE_VAT_BREWING || cid == DT2_LOC_DUKE_VAT_READY ||
            cid == DT2_LOC_LEVIATHAN_BOAT || cid == DT2_LOC_LEVIATHAN_CLIMB ||
            cid == DT2_LOC_LEVIATHAN_EXIT || cid == DT2_LOC_WHISPERER_ENTRY || cid == DT2_LOC_WHISPERER_TELE)
            return WORLD_SCRIPT_DT2_NIGHTMARE;
    }
    if (t->kind == WORLD_TARGET_NPC) {
        if (t->type == DT2_NPC_NM_ENTRY || t->type == DT2_NPC_PHOSANI_SISTER || (t->type == DT2_NPC_NM_SHURA && t->op == 3))
            return WORLD_SCRIPT_DT2_NIGHTMARE;
    }
    if (t->kind == WORLD_TARGET_HELD && t->type == DT2_OBJ_BLACKSTONE_FRAG && t->op == 1)
        return WORLD_SCRIPT_DT2_NIGHTMARE;
    return WORLD_SCRIPT_NONE;
}

__attribute__((cold, noinline)) static void world_dt2_nm_script(World* w, uint32_t agent, const WorldTarget* t) {
    if (t->kind == WORLD_TARGET_IF && t->type == WORLD_MODAL_NONE && t->handle == DT2_BUTTON_VARD_TENDRIL) {
        world_vardorvis_pop_tendril(w, agent);
        return;
    }
    if (t->kind == WORLD_TARGET_HELD && t->type == DT2_OBJ_BLACKSTONE_FRAG) {
        (void)world_whisperer_toggle_shadow(w, agent);
        return;
    }
    if (t->kind == WORLD_TARGET_NPC) {
        if (t->op == 3 && (t->type == DT2_NPC_NM_SHURA || t->type == DT2_NPC_PHOSANI_SISTER)) {
            world_retrieval_reclaim(w, agent, t->type == DT2_NPC_NM_SHURA ? WORLD_RETRIEVAL_NIGHTMARE : WORLD_RETRIEVAL_PHOSANI);
        } else if (t->type == DT2_NPC_NM_ENTRY) {
            (void)world_nightmare_enter(w, agent);
        } else if (t->type == DT2_NPC_PHOSANI_SISTER) {
            (void)world_phosani_enter(w, agent);
        } else if (w->dt2_nm && world_dt2_nm_owns_npc(w, t->handle)) {
            uint8_t slot = dt2_slot_of(w->dt2_nm, w, t->handle);
            if (slot != DT2_NO_SLOT && w->dt2_nm->npcs[slot].active) {
                uint8_t role = w->dt2_nm->npcs[slot].role;
                if (role == DT2_ROLE_VARD_BOSS && (t->op == 1 || t->op == 3))
                    world_vardorvis_pop_tendril(w, agent);
                else if (role == DT2_ROLE_DUKE_BOSS &&
                         ((t->op == WORLD_OP_USE && t->use_obj == DT2_OBJ_DUKE_POTION) || t->op == 1))
                    (void)world_duke_prep_action(w, agent, DT2_DUKE_PREP_FEED);
            }
        }
        return;
    }
    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    const WorldAgent* a = &w->agents[agent];
    if (cid == DT2_LOC_NM_BARRIER) {
        if (w->dt2_nm && w->dt2_nm->solo_of[agent] != DT2_NO_SLOT) world_dt2_solo_leave(w, agent, 1);
        else world_nightmare_leave(w, agent);
    } else if (cid == DT2_LOC_PHOSANI_PORTAL) {
        (void)world_phosani_enter(w, agent);
    } else if (cid == DT2_LOC_VARDORVIS_ENTRY) {
        if (w->dt2_nm && w->dt2_nm->solo_of[agent] != DT2_NO_SLOT) world_dt2_solo_leave(w, agent, 1);
        else (void)world_vardorvis_enter(w, agent);
    } else if (cid == DT2_LOC_DUKE_GATE) {
        if (a->p.y < DT2_DUKE_Y0) (void)world_duke_enter(w, agent);
        else world_dt2_solo_leave(w, agent, 1);
    } else if (cid == DT2_LOC_DUKE_ARDER_1 || cid == DT2_LOC_DUKE_ARDER_2) {
        (void)world_duke_prep_action(w, agent, DT2_DUKE_PREP_ARDER);
    } else if (cid == DT2_LOC_DUKE_MUSCA_1 || cid == DT2_LOC_DUKE_MUSCA_2) {
        (void)world_duke_prep_action(w, agent, DT2_DUKE_PREP_MUSCA);
    } else if (cid == DT2_LOC_DUKE_SALT) {
        (void)world_duke_prep_action(w, agent, DT2_DUKE_PREP_SALT);
    } else if (cid == DT2_LOC_DUKE_VAT_EMPTY || cid == DT2_LOC_DUKE_VAT_BREWING || cid == DT2_LOC_DUKE_VAT_READY) {
        (void)world_duke_prep_action(w, agent, DT2_DUKE_PREP_BREW);
    } else if (cid == DT2_LOC_LEVIATHAN_BOAT || cid == DT2_LOC_LEVIATHAN_CLIMB) {
        (void)world_leviathan_enter(w, agent);
    } else if (cid == DT2_LOC_LEVIATHAN_EXIT) {
        world_dt2_solo_leave(w, agent, 1);
    } else if (cid == DT2_LOC_WHISPERER_ENTRY || cid == DT2_LOC_WHISPERER_TELE) {
        if (a->p.y > DT2_WHISP_Y1) (void)world_whisperer_enter(w, agent);
        else world_dt2_solo_leave(w, agent, 1);
    }
}

__attribute__((cold, noinline)) static void world_dt2_nm_tick(World* w) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt) return;
    if (dt->nm.active) dt2_nm_tick_state(w, &dt->nm, WORLD_NO_AGENT, DT2_NO_SLOT);
    for (int s = 0; s < DT2_MAX_SOLO; s++) {
        Dt2SoloInstance* si = &dt->solo[s];
        if (!si->active) continue;
        WorldAgent* a = &w->agents[si->agent];
        if (!a->placed || !dt2_in_boss_arena(a, si->boss_kind)) {
            world_dt2_solo_leave(w, si->agent, 0);
            continue;
        }
        /* Respawn needs the instance to price the grave before removing it. */
        if (a->c.life == WORLD_LIFE_DYING) continue;
        if (si->boss_kind == DT2_BOSS_PHOSANI) {
            dt2_nm_tick_state(w, &si->phosani, si->agent, (uint8_t)s);
            continue;
        }
        if (si->boss_slot == DT2_NO_SLOT) {
            if (si->respawn_tick && w->tick >= si->respawn_tick) {
                si->respawn_tick = 0;
                dt2_solo_spawn_boss(w, si);
            }
            continue;
        }
        if (si->boss_kind == DT2_BOSS_VARDORVIS) dt2_vard_tick(w, si);
        else if (si->boss_kind == DT2_BOSS_DUKE) dt2_duke_tick(w, si);
        else if (si->boss_kind == DT2_BOSS_LEVIATHAN) dt2_lev_tick(w, si);
        else if (si->boss_kind == DT2_BOSS_WHISPERER) dt2_whisp_tick(w, si);
    }
}

__attribute__((cold, noinline)) static void world_dt2_nm_agent_logout(World* w, uint32_t agent) {
    struct WorldDt2Nm* dn = w->dt2_nm;
    if (!dn) return;
    if (dn->nm.in_nm[agent]) world_nightmare_leave(w, agent);
    if (dn->nm.parasite_agent == agent) dn->nm.parasite_agent = WORLD_NO_AGENT;
    if (dn->nm.husk_agent == agent) dn->nm.husk_agent = WORLD_NO_AGENT;
    if (dn->solo_of[agent] != DT2_NO_SLOT) world_dt2_solo_leave(w, agent, 1);
    dn->nm.dmg[agent] = 0;
    dn->nm.spore_debuff_until[agent] = 0;
    dn->nm_kc[agent] = 0;
    dn->phosani_kc[agent] = 0;
    for (int b = 0; b < 4; b++) dn->vestige_rolls[b][agent] = 0;
}

__attribute__((cold, noinline)) static uint64_t world_dt2_nm_hash(const World* w, uint64_t h) {
    const struct WorldDt2Nm* dt = w->dt2_nm;
    if (!dt) return h;
    return osrs_world_fnv(h, dt, offsetof(struct WorldDt2Nm, owned_map) + dt->owned_cap * sizeof(*dt->owned_map));
}

#endif
