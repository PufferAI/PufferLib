#ifndef OSRS_WORLD_MINIGAMES_BIS_H
#define OSRS_WORLD_MINIGAMES_BIS_H

/* OSRS BiS Progression Minigames & Activities:
   1. Warriors' Guild (Animated Armour -> Cyclopes -> Bronze..Dragon Defender 12954)
   2. Pest Control (Novice/Intermediate/Veteran -> 4 Portals + Void Knight -> Void & Elite Void)
   3. Mage Arena I & II (Kolodion 5-form -> God Capes/Spells; Zachariah/Derwen/Porazdir -> Imbued Capes)
   4. Barbarian Assault (Waves 1..10 + Penance Queen Omega Egg chain -> Fighter Torso 10551 & Penance gear)
   Lazily allocated on w->minigames_bis; zero overhead when inactive. */

enum {
    MBI_MAX_NPCS = 48,
    MBI_NO_SLOT = 0xFF,
    MBI_RNG_BASE = 0x10C00,

    /* ---- 1. Warriors' Guild (verified on world-ld4.bin) ---- */
    WG_OBJ_TOKENS = 8851,
    WG_OBJ_BRONZE_DEF = 8844,
    WG_OBJ_IRON_DEF = 8845,
    WG_OBJ_STEEL_DEF = 8846,
    WG_OBJ_BLACK_DEF = 8847,
    WG_OBJ_MITHRIL_DEF = 8848,
    WG_OBJ_ADAMANT_DEF = 8849,
    WG_OBJ_RUNE_DEF = 8850,
    WG_OBJ_DRAGON_DEF = 12954,

    WG_LOC_ANIMATOR = 23955,
    WG_LOC_DOOR_CYCLOPS_L = 24306,
    WG_LOC_DOOR_CYCLOPS_R = 24309,
    WG_LOC_DOOR_BASEMENT = 10043,

    WG_NPC_KAMFREENA = 2461,
    WG_NPC_LORELAI = 2135,
    WG_NPC_ANIM_BRONZE = 2450,
    WG_NPC_CYCLOPS_F2_MIN = 2463,
    WG_NPC_CYCLOPS_F2_MAX = 2468,
    WG_NPC_CYCLOPS_BASE_MIN = 2137,
    WG_NPC_CYCLOPS_BASE_MAX = 2142,

    WG_ANIM_SPAWN_X = 2851,
    WG_ANIM_SPAWN_Y = 3538,
    WG_F2_LOBBY_X = 2844,
    WG_F2_LOBBY_Y = 3539,
    WG_F2_INSIDE_X = 2847,
    WG_F2_INSIDE_Y = 3541,
    WG_BASE_LOBBY_X = 2907,
    WG_BASE_LOBBY_Y = 9970,
    WG_BASE_INSIDE_X = 2912,
    WG_BASE_INSIDE_Y = 9968,
    WG_TOKEN_MIN_ENTRY = 100,
    WG_TOKEN_DRAIN_TICKS = 100,
    WG_TOKEN_DRAIN_AMT = 10,

    /* ---- 2. Pest Control (verified on world-ld4.bin) ---- */
    PC_BOAT_NOVICE = 0,
    PC_BOAT_INTERMEDIATE = 1,
    PC_BOAT_VETERAN = 2,
    PC_WAIT_TICKS = 20,
    PC_TIME_LIMIT_TICKS = 2000,
    PC_MIN_ACTIVITY_DMG = 50,
    PC_SPAWN_PERIOD = 16,
    PC_SPINNER_HEAL_PERIOD = 6,
    PC_SPINNER_HEAL_AMT = 20,
    PC_PORTAL_DEATH_VK_HEAL = 50,
    PC_MAX_PESTS = 12,
    PC_MAX_REPAIRED_BARRICADES = 16,
    PC_BARRICADE_CD_TICKS = 4,
    PC_OBJ_HAMMER = 2347,
    PC_OBJ_LOGS = 1511,

    PC_OUTPOST_X = 2657,
    PC_OUTPOST_Y = 2639,
    PC_LAND_X = 2657,
    PC_LAND_Y = 2612,
    PC_VK_X = 2655,
    PC_VK_Y = 2592,

    PC_LOC_GANGPLANK_NOV = 14315,
    PC_LOC_LADDER_NOV = 14314,
    PC_LOC_GANGPLANK_INT = 25631,
    PC_LOC_LADDER_INT = 25629,
    PC_LOC_GANGPLANK_VET = 25632,
    PC_LOC_LADDER_VET = 25630,
    PC_LOC_BARRICADE_MIN = 14227,
    PC_LOC_BARRICADE_MAX = 14232,

    PC_NPC_VK_ACTIVE = 2950,
    PC_NPC_VK_SHOP_MIN = 1755,
    PC_NPC_VK_SHOP_MAX = 1758,
    PC_NPC_VK_ELITE = 5513,
    PC_NPC_SPLATTER = 1690,
    PC_NPC_SHIFTER = 1696,
    PC_NPC_SPINNER = 1710,
    PC_NPC_TORCHER = 1716,
    PC_NPC_DEFILER = 1726,
    PC_NPC_BRAWLER = 1735,

    PC_OBJ_VOID_TOP = 8839,
    PC_OBJ_VOID_ROBE = 8840,
    PC_OBJ_VOID_MACE = 8841,
    PC_OBJ_VOID_GLOVES = 8842,
    PC_OBJ_VOID_MAGE_HELM = 11663,
    PC_OBJ_VOID_RANGER_HELM = 11664,
    PC_OBJ_VOID_MELEE_HELM = 11665,
    PC_OBJ_ELITE_TOP = 13072,
    PC_OBJ_ELITE_ROBE = 13073,

    /* ---- 3. Mage Arena I & II (verified on world-ld4.bin) ---- */
    MA_GOD_SARADOMIN = 0,
    MA_GOD_GUTHIX = 1,
    MA_GOD_ZAMORAK = 2,
    MA1_MAGIC_REQ = 60,
    MA2_MAGIC_REQ = 75,
    MA_CHARGE_MAGIC_REQ = 80,
    MA_CHARGE_DURATION = 700,
    MA_UNLOCK_CASTS = 100,
    MA2_BOSS_MAX_HP = 320,
    MA_MAX_SOLO = 16,

    MA_BANK_X = 2539,
    MA_BANK_Y = 4716,
    MA_CAVERN_X = 2507,
    MA_CAVERN_Y = 4720,
    MA_ARENA_X = 3105,
    MA_ARENA_Y = 3933,
    MA_KOL_SPAWN_X = 3105,
    MA_KOL_SPAWN_Y = 3937,

    MA_LOC_POOL = 2878,
    MA_LOC_STATUE_SARA = 2873,
    MA_LOC_STATUE_ZAM = 2874,
    MA_LOC_STATUE_GUTH = 2875,

    MA_NPC_KOLODION = 1603,
    MA_NPC_KOL_HUMAN = 1605,
    MA_NPC_KOL_OGRE = 1606,
    MA_NPC_KOL_SPIDER = 1607,
    MA_NPC_KOL_ETHEREAL = 1608,
    MA_NPC_KOL_DEMON = 1609,
    MA_NPC_ZACHARIAH = 7858,
    MA_NPC_DERWEN = 7859,
    MA_NPC_PORAZDIR = 7860,
    MA_NPC_DERWEN_HEALER = 7514,

    MA_OBJ_SARA_CAPE = 2412,
    MA_OBJ_GUTH_CAPE = 2413,
    MA_OBJ_ZAM_CAPE = 2414,
    MA_OBJ_SARA_STAFF = 2415,
    MA_OBJ_GUTH_STAFF = 2416,
    MA_OBJ_ZAM_STAFF = 2417,
    MA_OBJ_IMBUED_SARA = 21791,
    MA_OBJ_IMBUED_GUTH = 21793,
    MA_OBJ_IMBUED_ZAM = 21795,
    MA_OBJ_HEART_SARA = 21797,
    MA_OBJ_HEART_GUTH = 21798,
    MA_OBJ_HEART_ZAM = 21799,
    MA_OBJ_SYMBOL = 21800,
    MA_OBJ_BLOOD_RUNE = 565,
    MA_OBJ_FIRE_RUNE = 554,
    MA_OBJ_AIR_RUNE = 556,

    /* ---- 4. Barbarian Assault (verified on world-ld4.bin) ---- */
    BA_ROLE_ATTACKER = 0,
    BA_ROLE_DEFENDER = 1,
    BA_ROLE_COLLECTOR = 2,
    BA_ROLE_HEALER = 3,
    BA_MAX_PARTY = 5,
    BA_MAX_MOBS = 16,
    BA_CALL_TICKS = 50,
    BA_QUEEN_MAX_HP = 250,

    BA_OUTPOST_X = 2532,
    BA_OUTPOST_Y = 3574,
    BA_LOBBY_X = 2589,
    BA_LOBBY_Y = 5264,
    BA_WAVE_SPAWN_X = 1886,
    BA_WAVE_SPAWN_Y = 5456,
    BA_QUEEN_SPAWN_X = 1886,
    BA_QUEEN_SPAWN_Y = 5392,
    BA_QUEEN_BOSS_X = 1886,
    BA_QUEEN_BOSS_Y = 5412,

    BA_LOC_ENTRANCE = 20226,
    BA_LOC_EXIT_LOBBY = 20227,
    BA_LOC_DOOR_01 = 20199,
    BA_LOC_DOOR_10 = 20208,
    BA_LOC_GAME_ENTER = 20193,
    BA_LOC_GAME_EXIT = 20194,
    BA_LOC_CANNON = 20133,
    BA_LOC_HOPPER = 20267,
    BA_LOC_SPRING = 20150,
    BA_LOC_DISP_ATT = 20241,
    BA_LOC_DISP_DEF = 20242,
    BA_LOC_DISP_HEAL = 20243,
    BA_LOC_DISP_COL = 21250,
    BA_LOC_HORN = 20247,
    BA_LOC_CRATER_LAVA = 20232,
    BA_LOC_CRATER_LAVA_BIG = 20234,
    BA_LOC_CRATER_POISON = 20233,
    BA_LOC_CRATER_POISON_BIG = 20235,
    BA_LOC_MUSHROOM = 20250,

    BA_NPC_CONNAD = 1656,
    BA_NPC_FIGHTER_LV1 = 5739,
    BA_NPC_RUNNER_LV1 = 5748,
    BA_NPC_RANGER_LV1 = 5757,
    BA_NPC_HEALER_LV1 = 5766,
    BA_NPC_QUEEN = 5775,

    BA_OBJ_EGG_GREEN = 10531,
    BA_OBJ_EGG_RED = 10532,
    BA_OBJ_EGG_BLUE = 10533,
    BA_OBJ_EGG_YELLOW = 10534,
    BA_OBJ_EGG_POISON = 10535,
    BA_OBJ_EGG_SPIKED = 10536,
    BA_OBJ_BAIT_TOFU = 10513,
    BA_OBJ_BAIT_CRACKERS = 10514,
    BA_OBJ_BAIT_WORMS = 10515,
    BA_OBJ_EGG_OMEGA = 10537,
    BA_OBJ_POISON_TOFU = 10539,
    BA_OBJ_POISON_WORMS = 10540,
    BA_OBJ_POISON_MEAT = 10541,
    BA_OBJ_HEALER_VIAL = 10542,
    BA_OBJ_HEALER_HAT = 10547,
    BA_OBJ_FIGHTER_HAT = 10548,
    BA_OBJ_RUNNER_HAT = 10549,
    BA_OBJ_RANGER_HAT = 10550,
    BA_OBJ_FIGHTER_TORSO = 10551,
    BA_OBJ_RUNNER_BOOTS = 10552,
    BA_OBJ_PENANCE_GLOVES = 10553,
    BA_OBJ_PENANCE_SKIRT = 10555,
    BA_OBJ_GRANITE_BODY = 10564,
    BA_OBJ_PENANCE_PET = 12703,
};

typedef enum {
    MBI_ROLE_NONE = 0,
    MBI_ROLE_WG_ARMOUR,
    MBI_ROLE_PC_VK,
    MBI_ROLE_PC_PORTAL,
    MBI_ROLE_PC_SPINNER,
    MBI_ROLE_PC_BRAWLER,
    MBI_ROLE_PC_SHIFTER,
    MBI_ROLE_PC_SPLATTER,
    MBI_ROLE_PC_TORCHER,
    MBI_ROLE_PC_DEFILER,
    MBI_ROLE_MA1_KOLODION,
    MBI_ROLE_MA2_BOSS,
    MBI_ROLE_MA2_HEALER,
    MBI_ROLE_BA_FIGHTER,
    MBI_ROLE_BA_RANGER,
    MBI_ROLE_BA_RUNNER,
    MBI_ROLE_BA_HEALER,
    MBI_ROLE_BA_QUEEN,
} MbiNpcRole;

typedef enum {
    PC_SHOP_VOID_TOP = 0,
    PC_SHOP_VOID_ROBE,
    PC_SHOP_VOID_GLOVES,
    PC_SHOP_VOID_MACE,
    PC_SHOP_MELEE_HELM,
    PC_SHOP_RANGER_HELM,
    PC_SHOP_MAGE_HELM,
    PC_SHOP_ELITE_TOP,
    PC_SHOP_ELITE_ROBE,
    PC_SHOP_COUNT,
} PcShopItem;

typedef enum {
    BA_SHOP_FIGHTER_TORSO = 0,
    BA_SHOP_PENANCE_SKIRT,
    BA_SHOP_FIGHTER_HAT,
    BA_SHOP_RANGER_HAT,
    BA_SHOP_RUNNER_HAT,
    BA_SHOP_HEALER_HAT,
    BA_SHOP_PENANCE_GLOVES,
    BA_SHOP_RUNNER_BOOTS,
    BA_SHOP_GRANITE_BODY,
    BA_SHOP_COUNT,
} BaShopItem;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id, max_hp, aux;
    uint8_t role, sub_idx, attackable, active, shared, pad0;
    uint32_t next_act_tick;
    uint8_t poison_ticks;
    uint8_t poison_dmg;
    OsrsNpcCombat stats;
} MbiNpc;

typedef struct {
    uint8_t in_room[WORLD_MEGA_MAX_AGENTS]; /* 0=out, 1=F2 cyclopes, 2=basement cyclopes */
    uint8_t anim_slot[WORLD_MEGA_MAX_AGENTS];
    uint8_t anim_tier[WORLD_MEGA_MAX_AGENTS];
    uint8_t best_def[WORLD_MEGA_MAX_AGENTS]; /* 0=none, 1=bronze..7=rune, 8=dragon */
    uint8_t f2_target[WORLD_MEGA_MAX_AGENTS]; /* 1..7 */
    uint32_t drain_tick[WORLD_MEGA_MAX_AGENTS];
    uint32_t anim_kills, tokens_awarded, tokens_drained, cyclops_kills, defenders_dropped, dragon_defenders_dropped;
} MbiWarriorsGuild;

typedef struct {
    uint8_t active, boat, shields_dropped, pad0;
    uint8_t vk_slot, portal_slot[4], portal_shielded[4], portal_alive[4], shield_order[4];
    uint8_t pest_slot[PC_MAX_PESTS];
    uint32_t start_tick, next_shield_tick, next_spawn_tick, lander_launch_tick[3];
    uint32_t repaired_barricade_tile[PC_MAX_REPAIRED_BARRICADES];
    uint8_t repaired_barricade_n, pad1, pad2, pad3;
    uint8_t in_lander[WORLD_MEGA_MAX_AGENTS]; /* 0=none, 1=novice, 2=inter, 3=vet */
    uint8_t in_game[WORLD_MEGA_MAX_AGENTS];
    uint16_t damage[WORLD_MEGA_MAX_AGENTS];
    uint32_t barricade_cd[WORLD_MEGA_MAX_AGENTS];
    uint32_t points[WORLD_MEGA_MAX_AGENTS];
    uint32_t rounds_won, rounds_lost, portals_destroyed, spinners_killed, spinner_heals, splatter_booms, points_awarded, shop_buys;
} MbiPestControl;

typedef struct {
    uint32_t agent;
    uint8_t active, is_ma2, god, kol_form;
    uint8_t boss_slot, healer_slot, energy_active, pad0;
    uint16_t energy_x, energy_y;
    uint32_t energy_due, special_tick;
} MbiMaSolo;

typedef struct {
    MbiMaSolo solo[MA_MAX_SOLO];
    uint8_t solo_of[WORLD_MEGA_MAX_AGENTS];
    uint8_t ma1_done[WORLD_MEGA_MAX_AGENTS];
    uint8_t ma2_started[WORLD_MEGA_MAX_AGENTS];
    uint8_t ma2_done[WORLD_MEGA_MAX_AGENTS];
    uint8_t god_spell_mask[WORLD_MEGA_MAX_AGENTS]; /* bit 0=Sara, 1=Guthix, 2=Zamorak */
    uint8_t god_spell_casts[WORLD_MEGA_MAX_AGENTS][3]; /* Arena casts toward 100-cast outside-arena unlock */
    uint8_t ma2_boss_done[WORLD_MEGA_MAX_AGENTS];  /* bit 0=Zachariah, 1=Derwen, 2=Porazdir */
    uint8_t ma2_target_god[WORLD_MEGA_MAX_AGENTS];
    uint16_t ma2_last_dist[WORLD_MEGA_MAX_AGENTS];
    uint32_t charge_until[WORLD_MEGA_MAX_AGENTS];
    uint32_t ma1_completions, ma2_completions, kolodion_forms_killed, ma2_bosses_killed;
    uint32_t capes_claimed, capes_imbued, god_spells_cast, energy_dodged, energy_hit, healers_killed;
} MbiMageArena;

typedef struct {
    uint8_t active, wave, solo_mode, party_n;
    uint16_t party[BA_MAX_PARTY];
    uint8_t party_role[BA_MAX_PARTY];
    uint8_t call_att, call_def, call_col, call_heal;
    uint8_t queen_slot, mob_slot[BA_MAX_MOBS];
    uint8_t hopper_normal, hopper_omega;
    uint32_t call_tick, wave_start_tick, queen_egg_tick;
    uint8_t in_game[WORLD_MEGA_MAX_AGENTS];
    uint16_t waves_cleared_mask[WORLD_MEGA_MAX_AGENTS]; /* bits 0..8 for Waves 1..9 */
    uint8_t wave_unlocked[WORLD_MEGA_MAX_AGENTS];       /* highest wave unlocked (1..10) */
    uint16_t wrong_calls[WORLD_MEGA_MAX_AGENTS];
    uint32_t points[WORLD_MEGA_MAX_AGENTS][4]; /* Att, Def, Col, Heal */
    uint32_t queen_kills[WORLD_MEGA_MAX_AGENTS];
    uint32_t high_gambles[WORLD_MEGA_MAX_AGENTS];
    uint32_t waves_cleared, penance_killed, runners_baited, healers_poisoned, omega_eggs_made, omega_cannon_hits;
    uint32_t shop_buys, pets_dropped, att_wrong_hits;
} MbiBarbAssault;

struct WorldMinigamesBis {
    MbiNpc npcs[MBI_MAX_NPCS];
    MbiWarriorsGuild wg;
    MbiPestControl pc;
    MbiMageArena ma;
    MbiBarbAssault ba;
    uint32_t owned_cap;
    uint8_t owned_map[];
};

/* ---- Static OSRS tables ---- */

static const uint16_t WG_ARMOUR_SET[7][3] = {
    {1155, 1117, 1075}, /* Bronze: full helm, platebody, platelegs */
    {1153, 1115, 1067}, /* Iron */
    {1157, 1119, 1069}, /* Steel */
    {1165, 1125, 1077}, /* Black */
    {1159, 1121, 1071}, /* Mithril */
    {1161, 1123, 1073}, /* Adamant */
    {1163, 1127, 1079}, /* Rune */
};
static const uint16_t WG_ANIM_HP[7] = {10, 20, 40, 60, 80, 99, 120};
static const uint16_t WG_ANIM_TOKENS[7] = {5, 10, 15, 20, 25, 30, 40};
static const uint16_t WG_ANIM_LVL[7] = {10, 20, 40, 60, 80, 99, 120};
static const uint16_t WG_DEFENDERS[8] = {
    WG_OBJ_BRONZE_DEF, WG_OBJ_IRON_DEF, WG_OBJ_STEEL_DEF, WG_OBJ_BLACK_DEF,
    WG_OBJ_MITHRIL_DEF, WG_OBJ_ADAMANT_DEF, WG_OBJ_RUNE_DEF, WG_OBJ_DRAGON_DEF,
};

static const uint16_t PC_PORTAL_POS[4][2] = {
    {2627, 2591}, /* West Purple */
    {2679, 2588}, /* East Blue */
    {2668, 2570}, /* SE Yellow */
    {2644, 2569}, /* SW Red */
};
static const uint16_t PC_PORTAL_SHIELD_NPC[4] = {1743, 1744, 1745, 1746};
static const uint16_t PC_PORTAL_OPEN_NPC[4] = {1739, 1740, 1741, 1742};
static const uint8_t PC_BOAT_CB_REQ[3] = {40, 70, 100};
static const uint8_t PC_BOAT_REWARD[3] = {3, 4, 5};
static const uint16_t PC_BOAT_VK_HP[3] = {200, 250, 250};
static const uint16_t PC_BOAT_PORTAL_HP[3] = {200, 250, 250};

static const uint16_t MA_KOL_NPC[5] = {MA_NPC_KOL_HUMAN, MA_NPC_KOL_OGRE, MA_NPC_KOL_SPIDER, MA_NPC_KOL_ETHEREAL, MA_NPC_KOL_DEMON};
static const uint16_t MA_KOL_HP[5] = {3, 65, 78, 82, 107};
static const uint16_t MA_GOD_CAPE[3] = {MA_OBJ_SARA_CAPE, MA_OBJ_GUTH_CAPE, MA_OBJ_ZAM_CAPE};
static const uint16_t MA_GOD_STAFF[3] = {MA_OBJ_SARA_STAFF, MA_OBJ_GUTH_STAFF, MA_OBJ_ZAM_STAFF};
static const uint16_t MA_IMBUED_CAPE[3] = {MA_OBJ_IMBUED_SARA, MA_OBJ_IMBUED_GUTH, MA_OBJ_IMBUED_ZAM};
static const uint16_t MA_DEMON_HEART[3] = {MA_OBJ_HEART_SARA, MA_OBJ_HEART_GUTH, MA_OBJ_HEART_ZAM};
static const uint16_t MA2_BOSS_NPC[3] = {MA_NPC_ZACHARIAH, MA_NPC_DERWEN, MA_NPC_PORAZDIR};
static const uint16_t MA2_BOSS_POS[3][2] = {
    {3290, 3890}, /* Justiciar Zachariah: Demonic Ruins */
    {3228, 3790}, /* Derwen: Chaos Altar / Lava Dragon */
    {3105, 3850}, /* Porazdir: Lava Maze */
};

static const OsrsNpcCombat MBI_STATS_SOFT = {
    .att_level = 30, .str_level = 30, .def_level = 20, .magic_level = 30, .ranged_level = 30,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 0, .def_slash = 0, .def_crush = 0, .def_magic = 0,
    .def_light = 0, .def_standard = 0, .def_heavy = 0,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

static const OsrsNpcCombat MBI_STATS_PORTAL = {
    .att_level = 1, .str_level = 1, .def_level = 120, .magic_level = 1, .ranged_level = 1,
    .att_bonus_melee = 0, .str_bonus_melee = 0, .att_bonus_magic = 0, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 100, .def_slash = 100, .def_crush = 100, .def_magic = 100,
    .def_light = 100, .def_standard = 100, .def_heavy = 100,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

/* Per-portal OSRS style weaknesses: Purple=Ranged, Blue=Magic, Yellow=Stab/Slash, Red=Crush */
static const OsrsNpcCombat MBI_STATS_PC_PORTAL[4] = {
    {.att_level = 1, .str_level = 1, .def_level = 120, .magic_level = 1, .ranged_level = 1,
     .def_stab = 100, .def_slash = 100, .def_crush = 100, .def_magic = 100,
     .def_light = 0, .def_standard = 0, .def_heavy = 0, .weak_element = 0xFF},
    {.att_level = 1, .str_level = 1, .def_level = 120, .magic_level = 1, .ranged_level = 1,
     .def_stab = 100, .def_slash = 100, .def_crush = 100, .def_magic = 0,
     .def_light = 100, .def_standard = 100, .def_heavy = 100, .weak_element = 0xFF},
    {.att_level = 1, .str_level = 1, .def_level = 120, .magic_level = 1, .ranged_level = 1,
     .def_stab = 0, .def_slash = 0, .def_crush = 100, .def_magic = 100,
     .def_light = 100, .def_standard = 100, .def_heavy = 100, .weak_element = 0xFF},
    {.att_level = 1, .str_level = 1, .def_level = 120, .magic_level = 1, .ranged_level = 1,
     .def_stab = 100, .def_slash = 100, .def_crush = 0, .def_magic = 100,
     .def_light = 100, .def_standard = 100, .def_heavy = 100, .weak_element = 0xFF},
};

static const OsrsNpcCombat MBI_STATS_MA2_BOSS = {
    .att_level = 160, .str_level = 160, .def_level = 100, .magic_level = 180, .ranged_level = 1,
    .att_bonus_melee = 40, .str_bonus_melee = 40, .att_bonus_magic = 60, .magic_damage_pct = 0,
    .att_bonus_ranged = 0, .str_bonus_ranged = 0,
    .def_stab = 200, .def_slash = 200, .def_crush = 200, .def_magic = -60,
    .def_light = 200, .def_standard = 200, .def_heavy = 200,
    .xp_bonus_tenths = 0, .max_hit_dragonfire = 0, .weak_element = 0xFF, .weak_pct = 0,
};

/* ---- Shared helpers ---- */

static inline uint32_t mbi_rand(const World* w, uint32_t entity, uint32_t sub, uint32_t bound) {
    return world_rng_below(world_rng(w->seed, w->tick, entity, MBI_RNG_BASE + sub), bound);
}

static inline int mbi_owns_obj_anywhere(const World* w, uint32_t agent, uint16_t obj) {
    if (w_has_obj(&w->agents[agent], obj)) return 1;
    if (w->banks && wb_count(&w->banks[agent], obj) > 0) return 1;
    return 0;
}
/* ---- Lazy allocation & owned NPC management ---- */

__attribute__((cold, noinline)) static struct WorldMinigamesBis* mbi_ensure(World* w) {
    if (w->minigames_bis) return w->minigames_bis;
    uint32_t oc = w->owned_cap ? w->owned_cap : WORLD_OWNED_NPCS;
    struct WorldMinigamesBis* m = (struct WorldMinigamesBis*)calloc(1, sizeof(*m) + oc);
    if (!m) world_abort("world_minigames_bis allocation failed");
    m->owned_cap = oc;
    memset(m->owned_map, MBI_NO_SLOT, oc);
    memset(m->wg.anim_slot, MBI_NO_SLOT, sizeof(m->wg.anim_slot));
    m->pc.vk_slot = MBI_NO_SLOT;
    for (int i = 0; i < 4; i++) m->pc.portal_slot[i] = MBI_NO_SLOT;
    for (int i = 0; i < PC_MAX_PESTS; i++) m->pc.pest_slot[i] = MBI_NO_SLOT;
    memset(m->ma.solo_of, MBI_NO_SLOT, sizeof(m->ma.solo_of));
    for (int i = 0; i < MA_MAX_SOLO; i++) {
        m->ma.solo[i].agent = WORLD_NO_AGENT;
        m->ma.solo[i].boss_slot = MBI_NO_SLOT;
        m->ma.solo[i].healer_slot = MBI_NO_SLOT;
    }
    m->ba.queen_slot = MBI_NO_SLOT;
    for (int i = 0; i < BA_MAX_MOBS; i++) m->ba.mob_slot[i] = MBI_NO_SLOT;
    w->minigames_bis = m;
    return m;
}

static inline uint8_t mbi_slot_of(const struct WorldMinigamesBis* m, const World* w, uint32_t i) {
    if (i < w->s->npc_spawn_count) return MBI_NO_SLOT;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < m->owned_cap ? m->owned_map[k] : MBI_NO_SLOT;
}

static inline int world_minigames_bis_owns_npc(const World* w, uint32_t i) {
    const struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || i < w->s->npc_spawn_count) return 0;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < m->owned_cap && m->owned_map[k] != MBI_NO_SLOT;
}

static inline int world_minigames_bis_can_target(const World* w, uint32_t agent, uint32_t i) {
    const struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || agent >= w->agent_count) return 0;
    uint8_t slot = mbi_slot_of(m, w, i);
    if (slot == MBI_NO_SLOT || !m->npcs[slot].active) return 0;
    if (m->npcs[slot].shared) return 1;
    return w->owned_by[i - w->s->npc_spawn_count] == agent;
}

static inline uint8_t mbi_spawn_npc(World* w, uint32_t owner_agent, uint8_t role, uint8_t sub_idx, uint16_t aux, int shared,
                                    uint16_t npc_id, int x, int y, uint8_t plane, uint8_t sz, uint16_t max_hp,
                                    const OsrsNpcCombat* stats, int attackable) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    int slot = -1;
    for (int s = 0; s < MBI_MAX_NPCS; s++)
        if (!m->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("mbi_spawn_npc: mbi npc slots full");

    uint32_t i = world_boss_spawn_npc(w, owner_agent, WBOSS_MINIGAMES_BIS, npc_id, x, y, plane, sz, max_hp, !shared);
    uint32_t k = i - w->s->npc_spawn_count;

    MbiNpc* nn = &m->npcs[slot];
    memset(nn, 0, sizeof(*nn));
    nn->world_idx = i;
    nn->npc_id = npc_id;
    nn->max_hp = max_hp;
    nn->role = role;
    nn->sub_idx = sub_idx;
    nn->aux = aux;
    nn->attackable = (uint8_t)attackable;
    nn->active = 1;
    nn->shared = (uint8_t)shared;
    nn->next_act_tick = w->tick + 4u;
    nn->stats = stats ? *stats : MBI_STATS_SOFT;
    m->owned_map[k] = (uint8_t)slot;
    return (uint8_t)slot;
}

static inline void mbi_despawn_slot(World* w, uint8_t slot) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (slot >= MBI_MAX_NPCS || !m->npcs[slot].active) return;
    MbiNpc* nn = &m->npcs[slot];
    uint32_t i = nn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, !nn->shared);
    m->owned_map[k] = MBI_NO_SLOT;
    nn->active = 0;
}

/* ============================================================================
   1. WARRIORS' GUILD (Animated Armour -> Cyclopes -> Bronze..Dragon Defender)
   ============================================================================ */

static inline int world_wg_meets_req(const WorldAgent* a) {
    int att = a->p.base[OSRS_SKILL_ATTACK];
    int str = a->p.base[OSRS_SKILL_STRENGTH];
    return att + str >= 130 || att >= 99 || str >= 99;
}

static inline uint8_t wg_best_defender_held(const WorldAgent* a, uint8_t prev_best) {
    uint8_t best = prev_best;
    for (int t = 7; t >= 0; t--) {
        if (w_has_obj(a, WG_DEFENDERS[t])) {
            if ((uint8_t)(t + 1) > best) best = (uint8_t)(t + 1);
            break;
        }
    }
    return best;
}

static inline int wg_find_armour_tier(const WorldAgent* a, uint16_t hint_obj) {
    if (hint_obj != OSRS_OBJ_NONE) {
        for (int t = 0; t < 7; t++) {
            if (hint_obj == WG_ARMOUR_SET[t][0] || hint_obj == WG_ARMOUR_SET[t][1] || hint_obj == WG_ARMOUR_SET[t][2]) {
                if (osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[t][0]) > 0 &&
                    osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[t][1]) > 0 &&
                    osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[t][2]) > 0)
                    return t;
                return -1;
            }
        }
    }
    for (int t = 6; t >= 0; t--) {
        if (osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[t][0]) > 0 &&
            osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[t][1]) > 0 &&
            osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[t][2]) > 0)
            return t;
    }
    return -1;
}

/** Animate an armour set (tier 0..6, or -1 for highest held set) on the Magical Animator. Returns owned NPC idx or WORLD_NONE32. */
static inline uint32_t world_wg_animate(World* w, uint32_t agent, int tier) {
    WorldAgent* a = &w->agents[agent];
    if (!world_wg_meets_req(a)) return WORLD_NONE32;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (m->wg.anim_slot[agent] != MBI_NO_SLOT && m->npcs[m->wg.anim_slot[agent]].active) return WORLD_NONE32;
    if (tier < 0) tier = wg_find_armour_tier(a, OSRS_OBJ_NONE);
    if (tier < 0 || tier > 6) return WORLD_NONE32;
    if (osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[tier][0]) == 0 ||
        osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[tier][1]) == 0 ||
        osrs_obj_inv_count(&a->inv, WG_ARMOUR_SET[tier][2]) == 0)
        return WORLD_NONE32;
    w_inv_del(w, agent, WG_ARMOUR_SET[tier][0], 1);
    w_inv_del(w, agent, WG_ARMOUR_SET[tier][1], 1);
    w_inv_del(w, agent, WG_ARMOUR_SET[tier][2], 1);

    OsrsNpcCombat st = MBI_STATS_SOFT;
    st.att_level = WG_ANIM_LVL[tier];
    st.str_level = WG_ANIM_LVL[tier];
    st.def_level = WG_ANIM_LVL[tier];
    st.def_stab = 50;
    st.def_slash = 25;
    st.def_crush = 19;
    st.def_magic = 400;
    st.def_light = 400;
    st.def_standard = 400;
    st.def_heavy = 400;
    uint8_t slot = mbi_spawn_npc(w, agent, MBI_ROLE_WG_ARMOUR, (uint8_t)tier, (uint16_t)agent, 0,
                                 (uint16_t)(WG_NPC_ANIM_BRONZE + tier), WG_ANIM_SPAWN_X, WG_ANIM_SPAWN_Y, 0, 1,
                                 WG_ANIM_HP[tier], &st, 1);
    m->wg.anim_slot[agent] = slot;
    m->wg.anim_tier[agent] = (uint8_t)tier;
    return m->npcs[slot].world_idx;
}

static inline void world_wg_show_defender(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = mbi_ensure(w);
    WorldAgent* a = &w->agents[agent];
    m->wg.best_def[agent] = wg_best_defender_held(a, m->wg.best_def[agent]);
    uint8_t next = (uint8_t)(m->wg.best_def[agent] + 1u);
    if (next > 7u) next = 7u;
    m->wg.f2_target[agent] = next;
}

static inline int wg_in_cyclops_room(const WorldAgent* a, uint8_t rm) {
    if (rm == 1u) {
        if (a->plane != 2u || a->p.x < 2837 || a->p.x > 2876 || a->p.y < 3534 || a->p.y > 3556) return 0;
        if (a->p.x <= 2846 && a->p.y <= 3542) return 0; /* F2 lobby outside Cyclops door */
        return 1;
    }
    if (rm == 2u) {
        return a->plane == 0u && a->p.x >= 2912 && a->p.x <= 2941 && a->p.y >= 9955 && a->p.y <= 9976;
    }
    return 0;
}

/** Enter F2 (basement=0) or Basement (basement=1) Cyclops room. Deducts 10 tokens on entry. Returns 1 on entry. */
static inline int world_wg_enter_cyclops(World* w, uint32_t agent, int basement) {
    WorldAgent* a = &w->agents[agent];
    if (!world_wg_meets_req(a)) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (osrs_obj_inv_count(&a->inv, WG_OBJ_TOKENS) < WG_TOKEN_MIN_ENTRY) return 0;
    m->wg.best_def[agent] = wg_best_defender_held(a, m->wg.best_def[agent]);
    if (basement) {
        if (m->wg.best_def[agent] < 7u) return 0; /* Requires Rune or Dragon defender */
        w_inv_del(w, agent, WG_OBJ_TOKENS, WG_TOKEN_DRAIN_AMT);
        m->wg.tokens_drained += WG_TOKEN_DRAIN_AMT;
        m->wg.in_room[agent] = 2;
        m->wg.drain_tick[agent] = w->tick + WG_TOKEN_DRAIN_TICKS;
        w_teleport(w, agent, osrs_world_pack_tile(WG_BASE_INSIDE_X, WG_BASE_INSIDE_Y, 0));
    } else {
        uint8_t next = (uint8_t)(m->wg.best_def[agent] + 1u);
        if (next > 7u) next = 7u;
        w_inv_del(w, agent, WG_OBJ_TOKENS, WG_TOKEN_DRAIN_AMT);
        m->wg.tokens_drained += WG_TOKEN_DRAIN_AMT;
        m->wg.f2_target[agent] = next;
        m->wg.in_room[agent] = 1;
        m->wg.drain_tick[agent] = w->tick + WG_TOKEN_DRAIN_TICKS;
        w_teleport(w, agent, osrs_world_pack_tile(WG_F2_INSIDE_X, WG_F2_INSIDE_Y, 2));
    }
    return 1;
}

static inline void world_wg_leave_cyclops(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->wg.in_room[agent]) return;
    uint8_t rm = m->wg.in_room[agent];
    m->wg.in_room[agent] = 0;
    if (rm == 2) w_teleport(w, agent, osrs_world_pack_tile(WG_BASE_LOBBY_X, WG_BASE_LOBBY_Y, 0));
    else w_teleport(w, agent, osrs_world_pack_tile(WG_F2_LOBBY_X, WG_F2_LOBBY_Y, 2));
}

__attribute__((cold, noinline)) static void world_minigames_bis_on_cyclops_kill(World* w, uint32_t hero, uint32_t i, uint16_t npc_id) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || hero >= w->agent_count) return;
    int is_base = (npc_id >= WG_NPC_CYCLOPS_BASE_MIN && npc_id <= WG_NPC_CYCLOPS_BASE_MAX);
    int is_f2 = (npc_id >= WG_NPC_CYCLOPS_F2_MIN && npc_id <= WG_NPC_CYCLOPS_F2_MAX);
    if (!is_base && !is_f2) return;
    m->wg.cyclops_kills++;
    const WorldNpc* n = &w->npcs[i];
    uint32_t tile = osrs_world_pack_tile(n->x, n->y, n->plane);
    if (is_base) {
        if (m->wg.best_def[hero] < 7u) return;
        if (mbi_rand(w, hero, 101u + i, 100u) == 0u) {
            world_obj_add(w, WG_OBJ_DRAGON_DEF, 1, tile, hero, WORLD_NONE32, WORLD_LOOT_DESPAWN_TICKS);
            m->wg.best_def[hero] = 8u;
            m->wg.defenders_dropped++;
            m->wg.dragon_defenders_dropped++;
        }
    } else {
        uint8_t tgt = m->wg.f2_target[hero];
        if (tgt < 1u) tgt = 1u;
        if (tgt > 7u) tgt = 7u;
        if (mbi_rand(w, hero, 151u + i, 50u) == 0u) {
            world_obj_add(w, WG_DEFENDERS[tgt - 1u], 1, tile, hero, WORLD_NONE32, WORLD_LOOT_DESPAWN_TICKS);
            if (tgt > m->wg.best_def[hero]) m->wg.best_def[hero] = tgt;
            m->wg.defenders_dropped++;
        }
    }
}

static inline void wg_clear_armour(World* w, uint32_t agent) {
    MbiWarriorsGuild* wg = &w->minigames_bis->wg;
    if (wg->anim_slot[agent] == MBI_NO_SLOT) return;
    mbi_despawn_slot(w, wg->anim_slot[agent]);
    wg->anim_slot[agent] = MBI_NO_SLOT;
}

static inline void wg_tick(World* w, struct WorldMinigamesBis* m) {
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!w->agents[a].placed) continue;
        if (m->wg.in_room[a]) {
            if (!wg_in_cyclops_room(&w->agents[a], m->wg.in_room[a])) {
                m->wg.in_room[a] = 0;
            } else if (w->tick >= m->wg.drain_tick[a]) {
                m->wg.drain_tick[a] = w->tick + WG_TOKEN_DRAIN_TICKS;
                if (osrs_obj_inv_count(&w->agents[a].inv, WG_OBJ_TOKENS) >= WG_TOKEN_DRAIN_AMT) {
                    w_inv_del(w, a, WG_OBJ_TOKENS, WG_TOKEN_DRAIN_AMT);
                    m->wg.tokens_drained += WG_TOKEN_DRAIN_AMT;
                } else {
                    world_wg_leave_cyclops(w, a);
                }
            }
        }
        uint8_t slot = m->wg.anim_slot[a];
        if (slot != MBI_NO_SLOT && m->npcs[slot].active) {
            MbiNpc* nn = &m->npcs[slot];
            uint32_t ni = nn->world_idx;
            WorldAgent* ag = &w->agents[a];
            if (ag->plane != 0 || world_cheb(ag->p.x, ag->p.y, w->npcs[ni].x, w->npcs[ni].y) > 20) {
                wg_clear_armour(w, a);
                continue;
            }
            int dist = world_cheb(ag->p.x, ag->p.y, w->npcs[ni].x, w->npcs[ni].y);
            if (dist > 1) world_boss_step_toward(w, ni, ag->p.x, ag->p.y, !nn->shared, 0);
            if (dist <= 1 && w->tick >= nn->next_act_tick) {
                nn->next_act_tick = w->tick + 4u;
                int max_hit = 2 + (int)nn->sub_idx * 2;
                int dmg = (osrs_prayer_overhead(ag->c.prayers_on) == PRAYER_PROTECT_MELEE) ? 0
                                                                                         : (int)mbi_rand(w, a, 12u + slot, (uint32_t)(max_hit + 1));
                world_boss_damage_agent(w, a, dmg, ni, 1);
            }
        }
    }
}

/* ============================================================================
   2. PEST CONTROL (Novice/Intermediate/Veteran + Void Knight Exchange)
   ============================================================================ */

static inline int pc_in_arena(const WorldAgent* a) {
    return a->plane == 0u && a->p.x >= 2620 && a->p.x <= 2690 && a->p.y >= 2560 && a->p.y <= 2624;
}

static inline int world_pc_board_lander(World* w, uint32_t agent, uint8_t boat) {
    if (boat > PC_BOAT_VETERAN) return 0;
    WorldAgent* a = &w->agents[agent];
    if (world_combat_level(&a->p) < PC_BOAT_CB_REQ[boat]) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (m->pc.in_game[agent]) return 0;
    m->pc.in_lander[agent] = (uint8_t)(boat + 1u);
    if (!m->pc.lander_launch_tick[boat]) m->pc.lander_launch_tick[boat] = w->tick + PC_WAIT_TICKS;
    static const uint16_t BOAT_POS[3][2] = {{2661, 2639}, {2640, 2644}, {2634, 2653}};
    w_teleport(w, agent, osrs_world_pack_tile(BOAT_POS[boat][0], BOAT_POS[boat][1], 0));
    return 1;
}

static inline void world_pc_leave_lander(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->pc.in_lander[agent]) return;
    m->pc.in_lander[agent] = 0;
    w_teleport(w, agent, osrs_world_pack_tile(PC_OUTPOST_X, PC_OUTPOST_Y, 0));
}

static inline void pc_drop_next_shield(World* w, struct WorldMinigamesBis* m) {
    MbiPestControl* pc = &m->pc;
    if (pc->shields_dropped >= 4u) return;
    uint8_t p = pc->shield_order[pc->shields_dropped++];
    if (!pc->portal_alive[p]) return;
    pc->portal_shielded[p] = 0;
    uint8_t slot = pc->portal_slot[p];
    if (slot != MBI_NO_SLOT && m->npcs[slot].active) {
        m->npcs[slot].npc_id = PC_PORTAL_OPEN_NPC[p];
        world_npc_show(w, m->npcs[slot].world_idx, PC_PORTAL_OPEN_NPC[p]);
    }
    pc->next_shield_tick = w->tick + 50u;
}

static inline int world_pc_start(World* w, uint8_t boat) {
    if (boat > PC_BOAT_VETERAN) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    MbiPestControl* pc = &m->pc;
    if (pc->active) return 0;
    uint32_t first_agent = WORLD_NO_AGENT;
    int count = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (pc->in_lander[a] == (uint8_t)(boat + 1u)) {
            if (first_agent == WORLD_NO_AGENT) first_agent = a;
            pc->in_lander[a] = 0;
            pc->in_game[a] = 1;
            pc->damage[a] = 0;
            w_teleport(w, a, osrs_world_pack_tile(PC_LAND_X, PC_LAND_Y, 0));
            count++;
        }
    }
    if (!count) return 0;
    pc->active = 1;
    pc->boat = boat;
    pc->shields_dropped = 0;
    pc->start_tick = w->tick;
    pc->lander_launch_tick[boat] = 0;

    /* Deterministic shield-drop order permutation */
    uint8_t ord[4] = {0, 1, 2, 3};
    for (int i = 3; i > 0; i--) {
        uint32_t j = mbi_rand(w, first_agent, 200u + (uint32_t)i, (uint32_t)(i + 1));
        uint8_t tmp = ord[i];
        ord[i] = ord[j];
        ord[j] = tmp;
    }
    for (int i = 0; i < 4; i++) pc->shield_order[i] = ord[i];

    pc->repaired_barricade_n = 0;
    pc->vk_slot = mbi_spawn_npc(w, first_agent, MBI_ROLE_PC_VK, 0, boat, 1, PC_NPC_VK_ACTIVE,
                                PC_VK_X, PC_VK_Y, 0, 1, PC_BOAT_VK_HP[boat], &MBI_STATS_SOFT, 0);
    for (int p = 0; p < 4; p++) {
        pc->portal_alive[p] = 1;
        pc->portal_shielded[p] = 1;
        pc->portal_slot[p] = mbi_spawn_npc(w, first_agent, MBI_ROLE_PC_PORTAL, (uint8_t)p, boat, 1,
                                           PC_PORTAL_SHIELD_NPC[p], PC_PORTAL_POS[p][0], PC_PORTAL_POS[p][1], 0, 3,
                                           PC_BOAT_PORTAL_HP[boat], &MBI_STATS_PC_PORTAL[p], 1);
    }
    for (int i = 0; i < PC_MAX_PESTS; i++) pc->pest_slot[i] = MBI_NO_SLOT;
    pc->next_shield_tick = w->tick + 25u;
    pc->next_spawn_tick = w->tick + PC_SPAWN_PERIOD;
    return count;
}

static inline void pc_finish(World* w, struct WorldMinigamesBis* m, int won) {
    MbiPestControl* pc = &m->pc;
    if (pc->vk_slot != MBI_NO_SLOT) { mbi_despawn_slot(w, pc->vk_slot); pc->vk_slot = MBI_NO_SLOT; }
    for (int p = 0; p < 4; p++) {
        if (pc->portal_slot[p] != MBI_NO_SLOT) { mbi_despawn_slot(w, pc->portal_slot[p]); pc->portal_slot[p] = MBI_NO_SLOT; }
        pc->portal_alive[p] = 0;
    }
    for (int i = 0; i < PC_MAX_PESTS; i++) {
        if (pc->pest_slot[i] != MBI_NO_SLOT) { mbi_despawn_slot(w, pc->pest_slot[i]); pc->pest_slot[i] = MBI_NO_SLOT; }
    }
    if (won) pc->rounds_won++;
    else pc->rounds_lost++;
    uint32_t pts = PC_BOAT_REWARD[pc->boat];
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!pc->in_game[a]) continue;
        pc->in_game[a] = 0;
        if (won && pc->damage[a] >= PC_MIN_ACTIVITY_DMG) {
            pc->points[a] += pts;
            pc->points_awarded += pts;
            uint32_t coins = (uint32_t)world_combat_level(&w->agents[a].p) * 10u;
            w_give(w, a, 995u, coins);
        }
        w_teleport(w, a, osrs_world_pack_tile(PC_OUTPOST_X, PC_OUTPOST_Y, 0));
    }
    pc->active = 0;
}

static inline void pc_finish_if_empty(World* w, struct WorldMinigamesBis* m) {
    if (!m->pc.active) return;
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (m->pc.in_game[a]) return;
    pc_finish(w, m, 0);
}

static inline void pc_spawn_pest(World* w, struct WorldMinigamesBis* m, int portal_idx) {
    MbiPestControl* pc = &m->pc;
    int free_i = -1;
    for (int i = 0; i < PC_MAX_PESTS; i++)
        if (pc->pest_slot[i] == MBI_NO_SLOT || !m->npcs[pc->pest_slot[i]].active) { free_i = i; break; }
    if (free_i < 0) return;

    uint32_t owner = WORLD_NO_AGENT;
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (pc->in_game[a]) { owner = a; break; }
    if (owner == WORLD_NO_AGENT) return;

    uint32_t roll = mbi_rand(w, owner, 220u + (uint32_t)portal_idx + (uint32_t)free_i, 6u);
    static const uint8_t ROLES[6] = {
        MBI_ROLE_PC_SPINNER, MBI_ROLE_PC_BRAWLER, MBI_ROLE_PC_SHIFTER,
        MBI_ROLE_PC_SPLATTER, MBI_ROLE_PC_TORCHER, MBI_ROLE_PC_DEFILER,
    };
    static const uint16_t NIDS[6] = {
        PC_NPC_SPINNER, PC_NPC_BRAWLER, PC_NPC_SHIFTER,
        PC_NPC_SPLATTER, PC_NPC_TORCHER, PC_NPC_DEFILER,
    };
    static const uint16_t HPS[6] = {40, 85, 45, 35, 40, 40};
    int sx = (int)PC_PORTAL_POS[portal_idx][0];
    int sy = (int)PC_PORTAL_POS[portal_idx][1];
    if (ROLES[roll] == MBI_ROLE_PC_SHIFTER) { sx = PC_VK_X + 2; sy = PC_VK_Y; }
    uint16_t hp = (uint16_t)(HPS[roll] + (uint16_t)pc->boat * 15u);
    pc->pest_slot[free_i] = mbi_spawn_npc(w, owner, ROLES[roll], (uint8_t)portal_idx, (uint8_t)free_i, 1,
                                          NIDS[roll], sx, sy, 0, 1, hp, &MBI_STATS_SOFT, 1);
}

static inline void pc_tick(World* w, struct WorldMinigamesBis* m) {
    MbiPestControl* pc = &m->pc;
    if (!pc->active) {
        for (uint8_t b = 0; b < 3; b++) {
            if (pc->lander_launch_tick[b] && w->tick >= pc->lander_launch_tick[b]) {
                pc->lander_launch_tick[b] = 0;
                if (world_pc_start(w, b)) break;
            }
        }
        return;
    }

    int any_agent = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!pc->in_game[a]) continue;
        if (!w->agents[a].placed || (w->agents[a].c.life == WORLD_LIFE_ALIVE && !pc_in_arena(&w->agents[a]))) {
            pc->in_game[a] = 0;
            continue;
        }
        any_agent = 1;
    }
    if (!any_agent || w->tick >= pc->start_tick + PC_TIME_LIMIT_TICKS) {
        pc_finish(w, m, 0);
        return;
    }

    /* Drop shields sequentially (and accelerate if no open alive portal remains) */
    int open_alive = 0, total_alive = 0;
    for (int p = 0; p < 4; p++) {
        if (pc->portal_alive[p]) {
            total_alive++;
            if (!pc->portal_shielded[p]) open_alive++;
        }
    }
    if (!total_alive) {
        pc_finish(w, m, 1);
        return;
    }
    if (pc->shields_dropped < 4u && (w->tick >= pc->next_shield_tick || (pc->shields_dropped > 0 && !open_alive)))
        pc_drop_next_shield(w, m);

    /* Periodic pest spawns from alive portals */
    if (w->tick >= pc->next_spawn_tick) {
        pc->next_spawn_tick = w->tick + PC_SPAWN_PERIOD;
        int p = (int)mbi_rand(w, 0, 240u, 4u);
        for (int k = 0; k < 4; k++) {
            int idx = (p + k) & 3;
            if (pc->portal_alive[idx]) { pc_spawn_pest(w, m, idx); break; }
        }
    }

    /* Pest AI: Spinners heal parent portal, others attack Void Knight / players */
    uint32_t vk_i = m->npcs[pc->vk_slot].world_idx;
    for (int s = 0; s < PC_MAX_PESTS; s++) {
        uint8_t slot = pc->pest_slot[s];
        if (slot == MBI_NO_SLOT || !m->npcs[slot].active) continue;
        MbiNpc* nn = &m->npcs[slot];
        uint32_t ni = nn->world_idx;
        if (nn->role == MBI_ROLE_PC_SPINNER) {
            if (w->tick >= nn->next_act_tick) {
                nn->next_act_tick = w->tick + PC_SPINNER_HEAL_PERIOD;
                uint8_t p = nn->sub_idx;
                if (p < 4u && pc->portal_alive[p]) {
                    uint8_t pslot = pc->portal_slot[p];
                    uint32_t pi = m->npcs[pslot].world_idx;
                    uint16_t hp = w->combat.npc[pi].hp;
                    uint16_t mx = m->npcs[pslot].max_hp;
                    if (hp < mx) {
                        world_boss_heal_npc(w, pi, PC_SPINNER_HEAL_AMT, mx);
                        pc->spinner_heals++;
                    }
                }
            }
            continue;
        }
        int dist_vk = world_cheb(w->npcs[ni].x, w->npcs[ni].y, PC_VK_X, PC_VK_Y);
        int range = (nn->role == MBI_ROLE_PC_TORCHER || nn->role == MBI_ROLE_PC_DEFILER) ? 5 : 1;
        if (dist_vk > range) world_boss_step_toward(w, ni, PC_VK_X, PC_VK_Y, !nn->shared, 0);
        if (dist_vk <= range && w->tick >= nn->next_act_tick) {
            nn->next_act_tick = w->tick + 5u;
            int dmg = 1 + (int)mbi_rand(w, ni, 260u + (uint32_t)s, 4u + (uint32_t)pc->boat * 2u);
            if (w->combat.npc[vk_i].hp > (uint16_t)dmg) w->combat.npc[vk_i].hp = (uint16_t)(w->combat.npc[vk_i].hp - (uint16_t)dmg);
            else {
                w->combat.npc[vk_i].hp = 0;
                pc_finish(w, m, 0);
                return;
            }
        }
    }
}

/** Purchase Void Knight / Elite Void gear with Commendation points. Returns 1 on success. */
static inline int world_pc_buy(World* w, uint32_t agent, PcShopItem item) {
    if ((unsigned)item >= PC_SHOP_COUNT) return 0;
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_ATTACK] < 42 || a->p.base[OSRS_SKILL_STRENGTH] < 42 ||
        a->p.base[OSRS_SKILL_DEFENCE] < 42 || a->p.base[OSRS_SKILL_HITPOINTS] < 42 ||
        a->p.base[OSRS_SKILL_RANGED] < 42 || a->p.base[OSRS_SKILL_MAGIC] < 42 ||
        a->p.base[OSRS_SKILL_PRAYER] < 22)
        return 0;
    static const uint16_t COST[PC_SHOP_COUNT] = {250, 250, 150, 250, 200, 200, 200, 200, 200};
    static const uint16_t OBJ[PC_SHOP_COUNT] = {
        PC_OBJ_VOID_TOP, PC_OBJ_VOID_ROBE, PC_OBJ_VOID_GLOVES, PC_OBJ_VOID_MACE,
        PC_OBJ_VOID_MELEE_HELM, PC_OBJ_VOID_RANGER_HELM, PC_OBJ_VOID_MAGE_HELM,
        PC_OBJ_ELITE_TOP, PC_OBJ_ELITE_ROBE,
    };
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (m->pc.points[agent] < COST[item]) return 0;
    if (item == PC_SHOP_ELITE_TOP) {
        if (osrs_obj_inv_count(&a->inv, PC_OBJ_VOID_TOP) == 0) return 0;
        w_inv_del(w, agent, PC_OBJ_VOID_TOP, 1);
    } else if (item == PC_SHOP_ELITE_ROBE) {
        if (osrs_obj_inv_count(&a->inv, PC_OBJ_VOID_ROBE) == 0) return 0;
        w_inv_del(w, agent, PC_OBJ_VOID_ROBE, 1);
    }
    if (!w_inv_add(w, agent, OBJ[item], 1)) return 0;
    m->pc.points[agent] -= COST[item];
    m->pc.shop_buys++;
    return 1;
}

/* ============================================================================
   3. MAGE ARENA I & II (Kolodion 5-form -> God Capes; Zachariah/Derwen/Porazdir -> Imbued Capes)
   ============================================================================ */

static inline MbiMaSolo* ma_alloc_solo(struct WorldMinigamesBis* m, uint32_t agent) {
    if (m->ma.solo_of[agent] != MBI_NO_SLOT) return &m->ma.solo[m->ma.solo_of[agent]];
    for (int s = 0; s < MA_MAX_SOLO; s++) {
        if (!m->ma.solo[s].active) {
            memset(&m->ma.solo[s], 0, sizeof(m->ma.solo[s]));
            m->ma.solo[s].active = 1;
            m->ma.solo[s].agent = agent;
            m->ma.solo[s].boss_slot = MBI_NO_SLOT;
            m->ma.solo[s].healer_slot = MBI_NO_SLOT;
            m->ma.solo_of[agent] = (uint8_t)s;
            return &m->ma.solo[s];
        }
    }
    return NULL;
}

static inline void ma_clear_solo(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || m->ma.solo_of[agent] == MBI_NO_SLOT) return;
    MbiMaSolo* so = &m->ma.solo[m->ma.solo_of[agent]];
    if (so->boss_slot != MBI_NO_SLOT) mbi_despawn_slot(w, so->boss_slot);
    if (so->healer_slot != MBI_NO_SLOT) mbi_despawn_slot(w, so->healer_slot);
    so->active = 0;
    so->boss_slot = MBI_NO_SLOT;
    so->healer_slot = MBI_NO_SLOT;
    so->agent = WORLD_NO_AGENT;
    m->ma.solo_of[agent] = MBI_NO_SLOT;
}

static inline int ma_in_arena(const WorldAgent* a) {
    return a->plane == 0u && a->p.x >= 3088 && a->p.x <= 3120 && a->p.y >= 3918 && a->p.y <= 3948;
}

static inline int ma1_is_forbidden_gear(uint16_t obj) {
    if (obj == OSRS_OBJ_NONE) return 0;
    const OsrsObjEquip* eq = osrs_obj_equip(obj);
    if (!eq) return 0;
    uint8_t wp = eq->wearpos[0];
    if (wp == OSRS_WEARPOS_QUIVER) return 1;
    if (wp == OSRS_WEARPOS_RIGHT_HAND) {
        uint8_t cat = obj == 31113u ? 24u : OSRS_WEAPON_CATEGORY[obj];
        if (cat == WORLD_CATEGORY_STAFF || cat == 24u || world_gear_extra_powered_base(obj, 99, NULL) > 0) return 0;
        return 1; /* Melee / ranged weapon forbidden */
    }
    if (wp == OSRS_WEARPOS_RING || wp == OSRS_WEARPOS_FRONT) {
        return eq->bonus[OSRS_OBJ_BONUS_MELEE_STRENGTH] > 0 || eq->bonus[OSRS_OBJ_BONUS_RANGED_STRENGTH] > 0;
    }
    /* Armour / shield / cape: allow magic robes/staves only, forbid melee/ranged armour */
    if (eq->bonus[OSRS_OBJ_BONUS_MELEE_STRENGTH] > 0 || eq->bonus[OSRS_OBJ_BONUS_RANGED_STRENGTH] > 0) return 1;
    if (eq->bonus[OSRS_OBJ_BONUS_ATTACK_MAGIC] <= 0 && eq->bonus[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS] <= 0) return 1;
    return 0;
}

static inline int ma1_has_forbidden_gear(const WorldAgent* a) {
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (ma1_is_forbidden_gear(a->worn.obj[s])) return 1;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (ma1_is_forbidden_gear(a->inv.obj[s])) return 1;
    return 0;
}

/** Start Mage Arena I 5-form Kolodion battle (60+ Magic, no melee/ranged weapons or armour). Returns Kolodion Form 1 world NPC idx or WORLD_NONE32. */
static inline uint32_t world_ma1_start(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_MAGIC] < MA1_MAGIC_REQ || (w->minigames_bis && w->minigames_bis->ma.ma1_done[agent])) return WORLD_NONE32;
    if (ma1_has_forbidden_gear(a)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return WORLD_NONE32;
    }
    struct WorldMinigamesBis* m = mbi_ensure(w);
    ma_clear_solo(w, agent);
    MbiMaSolo* so = ma_alloc_solo(m, agent);
    if (!so) return WORLD_NONE32;
    so->is_ma2 = 0;
    so->kol_form = 0;
    w_teleport(w, agent, osrs_world_pack_tile(MA_ARENA_X, MA_ARENA_Y, 0));
    so->boss_slot = mbi_spawn_npc(w, agent, MBI_ROLE_MA1_KOLODION, 0, m->ma.solo_of[agent], 0,
                                  MA_KOL_NPC[0], MA_KOL_SPAWN_X, MA_KOL_SPAWN_Y, 0, 1, MA_KOL_HP[0], &MBI_STATS_SOFT, 1);
    return m->npcs[so->boss_slot].world_idx;
}

/** Pray at a God Statue (0=Saradomin, 1=Guthix, 2=Zamorak) to claim God Cape + Staff and unlock its God Spell.
    Enforces OSRS God Cape exclusivity (cannot claim a second god's cape while owning another). */
static inline int world_ma1_claim_god(World* w, uint32_t agent, uint8_t god) {
    if (god > MA_GOD_ZAMORAK) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (!m->ma.ma1_done[agent]) return 0;
    for (int g = 0; g < 3; g++) {
        if (g != (int)god && (mbi_owns_obj_anywhere(w, agent, MA_GOD_CAPE[g]) || mbi_owns_obj_anywhere(w, agent, MA_IMBUED_CAPE[g]))) {
            w_message(w, agent, WORLD_MSG_CANT_NOW);
            return 0;
        }
    }
    if (!mbi_owns_obj_anywhere(w, agent, MA_GOD_CAPE[god])) w_give(w, agent, MA_GOD_CAPE[god], 1);
    if (!mbi_owns_obj_anywhere(w, agent, MA_GOD_STAFF[god])) w_give(w, agent, MA_GOD_STAFF[god], 1);
    m->ma.god_spell_mask[agent] |= (uint8_t)(1u << god);
    m->ma.capes_claimed++;
    return 1;
}

/** Cast Charge (80+ Magic): boosts God Spell max hit from 20 to 30 for 700 ticks. */
static inline int world_ma_charge(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_MAGIC] < MA_CHARGE_MAGIC_REQ) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (!m->ma.ma1_done[agent]) return 0;
    m->ma.charge_until[agent] = w->tick + MA_CHARGE_DURATION;
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, 1800u);
    return 1;
}

/** Start Mage Arena II (75+ Magic, MA1 complete): gives Enchanted symbol (21800). */
static inline int world_ma2_start(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_MAGIC] < MA2_MAGIC_REQ) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (!m->ma.ma1_done[agent]) return 0;
    m->ma.ma2_started[agent] = 1;
    if (!w_has_obj(a, MA_OBJ_SYMBOL)) w_give(w, agent, MA_OBJ_SYMBOL, 1);
    return 1;
}

/** Activate Enchanted symbol (21800): locates next unbeaten MA2 demon (or explicit god 0..2), deals minor heat dmg, spawns demon when within 12 tiles. Returns spawned NPC idx or WORLD_NONE32. */
static inline uint32_t world_ma2_activate_symbol(World* w, uint32_t agent, int force_god) {
    struct WorldMinigamesBis* m = mbi_ensure(w);
    WorldAgent* a = &w->agents[agent];
    if (!m->ma.ma2_started[agent] || !w_has_obj(a, MA_OBJ_SYMBOL)) return WORLD_NONE32;
    int god = force_god;
    if (god < 0 || god > 2) {
        god = -1;
        for (int g = 0; g < 3; g++) {
            if (!(m->ma.ma2_boss_done[agent] & (1u << g)) && !w_has_obj(a, MA_DEMON_HEART[g])) {
                god = g;
                break;
            }
        }
        if (god < 0) {
            for (int g = 0; g < 3; g++) {
                if (world_cheb(a->p.x, a->p.y, (int)MA2_BOSS_POS[g][0], (int)MA2_BOSS_POS[g][1]) <= 12) {
                    god = g;
                    break;
                }
            }
        }
        if (god < 0) god = (int)m->ma.ma2_target_god[agent];
    }
    m->ma.ma2_target_god[agent] = (uint8_t)god;
    int tx = (int)MA2_BOSS_POS[god][0], ty = (int)MA2_BOSS_POS[god][1];
    int dist = world_cheb(a->p.x, a->p.y, tx, ty);
    m->ma.ma2_last_dist[agent] = (uint16_t)(dist > 65535 ? 65535 : dist);

    /* Authentic non-lethal heat recoil (3..10 damage, always leaves >= 1 HP) */
    int recoil = 3 + (int)mbi_rand(w, agent, 310u, 8u);
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (hp > 1) {
        if (recoil >= hp) recoil = hp - 1;
        world_boss_damage_agent(w, agent, recoil, WORLD_NONE32, 1);
    }

    if (dist > 12 || a->plane != 0) return WORLD_NONE32;
    if (m->ma.solo_of[agent] != MBI_NO_SLOT) {
        MbiMaSolo* cur = &m->ma.solo[m->ma.solo_of[agent]];
        if (cur->active && cur->is_ma2 && cur->god == (uint8_t)god && cur->boss_slot != MBI_NO_SLOT && m->npcs[cur->boss_slot].active)
            return m->npcs[cur->boss_slot].world_idx;
    }
    ma_clear_solo(w, agent);
    MbiMaSolo* so = ma_alloc_solo(m, agent);
    if (!so) return WORLD_NONE32;
    so->is_ma2 = 1;
    so->god = (uint8_t)god;
    so->special_tick = w->tick + 12u;
    so->boss_slot = mbi_spawn_npc(w, agent, MBI_ROLE_MA2_BOSS, (uint8_t)god, m->ma.solo_of[agent], 0,
                                  MA2_BOSS_NPC[god], tx, ty, 0, 3, MA2_BOSS_MAX_HP, &MBI_STATS_MA2_BOSS, 1);
    return m->npcs[so->boss_slot].world_idx;
}

/** Cast matching God Spell (Saradomin Strike / Claws of Guthix / Flames of Zamorak) on npc_idx using authentic runes.
    Tracks 100 casts inside Mage Arena before unlocking outside-arena casting. Returns 1 if cast. */
static inline int world_ma_cast_god_spell(World* w, uint32_t agent, uint32_t npc_idx) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.base[OSRS_SKILL_MAGIC] < MA1_MAGIC_REQ || a->action_delay > w->tick) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    int god = (wpn == MA_OBJ_SARA_STAFF) ? 0 : (wpn == MA_OBJ_GUTH_STAFF) ? 1 : (wpn == MA_OBJ_ZAM_STAFF) ? 2 : -1;
    if (god < 0 || !(m->ma.god_spell_mask[agent] & (1u << god))) return 0;
    int in_arena = ma_in_arena(a);
    if (!in_arena && m->ma.god_spell_casts[agent][god] < MA_UNLOCK_CASTS) return 0;
    static const uint8_t FIRE_REQ[3] = {2, 1, 4};
    static const uint8_t AIR_REQ[3] = {4, 4, 1};
    if (osrs_obj_inv_count(&a->inv, MA_OBJ_BLOOD_RUNE) < 2u ||
        osrs_obj_inv_count(&a->inv, MA_OBJ_FIRE_RUNE) < FIRE_REQ[god] ||
        osrs_obj_inv_count(&a->inv, MA_OBJ_AIR_RUNE) < AIR_REQ[god])
        return 0;
    if (npc_idx >= w->npc_count || !world_npc_active(w, npc_idx)) return 0;
    if (world_cheb(a->p.x, a->p.y, w->npcs[npc_idx].x, w->npcs[npc_idx].y) > 10) return 0;

    w_inv_del(w, agent, MA_OBJ_BLOOD_RUNE, 2u);
    w_inv_del(w, agent, MA_OBJ_FIRE_RUNE, FIRE_REQ[god]);
    w_inv_del(w, agent, MA_OBJ_AIR_RUNE, AIR_REQ[god]);
    if (in_arena && m->ma.god_spell_casts[agent][god] < MA_UNLOCK_CASTS)
        m->ma.god_spell_casts[agent][god]++;
    int charged = (w->tick < m->ma.charge_until[agent]);
    int max_hit = charged ? 30 : 20;
    int dmg = 1 + (int)mbi_rand(w, agent, 330u + (uint32_t)god, (uint32_t)max_hit);
    /* Check MA2 boss god-matching rule */
    if (world_minigames_bis_owns_npc(w, npc_idx)) {
        uint8_t slot = mbi_slot_of(m, w, npc_idx);
        if (slot != MBI_NO_SLOT && m->npcs[slot].role == MBI_ROLE_MA2_BOSS && m->npcs[slot].sub_idx != (uint8_t)god)
            dmg = 0;
    }
    WorldHitOut* h = world_out_hit(w, agent, WORLD_HIT_NPC, npc_idx, w->tick + 2u, dmg);
    (void)h;
    w_set_action_delay(w, agent, 5u);
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, (uint32_t)(610 + dmg * 20));
    w_stat_advance(w, agent, OSRS_SKILL_HITPOINTS, (uint32_t)(dmg * 13));
    m->ma.god_spells_cast++;
    return 1;
}

/** Combat hook for Wave B4 / world_combat.h: casts the wielded God Staff's God Spell when unlocked and runed.
    Returns 1 if cast (caller skips standard attack), 0 otherwise. */
static inline int world_minigames_bis_try_god_spell(World* w, uint32_t agent, uint32_t npc_idx) {
    const WorldAgent* a = &w->agents[agent];
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (wpn != MA_OBJ_SARA_STAFF && wpn != MA_OBJ_GUTH_STAFF && wpn != MA_OBJ_ZAM_STAFF) return 0;
    return world_ma_cast_god_spell(w, agent, npc_idx);
}

/** Turn in MA2 demon heart(s) + God Cape to Kolodion -> Imbued God Cape (21791/21793/21795).
    First completion consumes all 3 hearts; every subsequent imbued cape requires its matching demon heart. */
static inline int world_ma2_imbue_cape(World* w, uint32_t agent, uint8_t god) {
    if (god > MA_GOD_ZAMORAK) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    WorldAgent* a = &w->agents[agent];
    if (!m->ma.ma2_started[agent]) return 0;
    if (osrs_obj_inv_count(&a->inv, MA_GOD_CAPE[god]) == 0) return 0;
    if (!m->ma.ma2_done[agent]) {
        if (osrs_obj_inv_count(&a->inv, MA_OBJ_HEART_SARA) == 0 ||
            osrs_obj_inv_count(&a->inv, MA_OBJ_HEART_GUTH) == 0 ||
            osrs_obj_inv_count(&a->inv, MA_OBJ_HEART_ZAM) == 0)
            return 0;
        w_inv_del(w, agent, MA_OBJ_HEART_SARA, 1);
        w_inv_del(w, agent, MA_OBJ_HEART_GUTH, 1);
        w_inv_del(w, agent, MA_OBJ_HEART_ZAM, 1);
        m->ma.ma2_done[agent] = 1;
        m->ma.ma2_completions++;
    } else {
        if (osrs_obj_inv_count(&a->inv, MA_DEMON_HEART[god]) == 0) return 0;
        w_inv_del(w, agent, MA_DEMON_HEART[god], 1);
    }
    w_inv_del(w, agent, MA_GOD_CAPE[god], 1);
    w_give(w, agent, MA_IMBUED_CAPE[god], 1);
    m->ma.capes_imbued++;
    return 1;
}

static inline void ma_tick(World* w, struct WorldMinigamesBis* m) {
    for (int s = 0; s < MA_MAX_SOLO; s++) {
        MbiMaSolo* so = &m->ma.solo[s];
        if (!so->active || so->boss_slot == MBI_NO_SLOT || !m->npcs[so->boss_slot].active) continue;
        uint32_t agent = so->agent;
        WorldAgent* a = &w->agents[agent];
        MbiNpc* boss = &m->npcs[so->boss_slot];
        uint32_t bi = boss->world_idx;
        if (!a->placed || a->plane != 0 || world_cheb(a->p.x, a->p.y, w->npcs[bi].x, w->npcs[bi].y) > 24) {
            ma_clear_solo(w, agent);
            continue;
        }
        /* Porazdir delayed energy ball resolution */
        if (so->energy_active && w->tick >= so->energy_due) {
            so->energy_active = 0;
            if (world_cheb(a->p.x, a->p.y, so->energy_x, so->energy_y) <= 1) {
                int dmg = 20 + (int)mbi_rand(w, agent, 340u, 19u);
                world_boss_damage_agent(w, agent, dmg, bi, 1);
                m->ma.energy_hit++;
            } else {
                m->ma.energy_dodged++;
            }
        }
        /* Derwen healer ticks */
        if (so->healer_slot != MBI_NO_SLOT && m->npcs[so->healer_slot].active) {
            MbiNpc* hl = &m->npcs[so->healer_slot];
            if (w->tick >= hl->next_act_tick) {
                hl->next_act_tick = w->tick + 6u;
                world_boss_heal_npc(w, bi, 15, boss->max_hp);
            }
        }
        /* Boss attacks */
        if (w->tick >= boss->next_act_tick) {
            boss->next_act_tick = w->tick + 5u;
            int max_hit = so->is_ma2 ? 32 : 20;
            int prot = (osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MAGIC);
            int dmg = (int)mbi_rand(w, agent, 350u + (uint32_t)s, (uint32_t)(max_hit + 1));
            if (prot) dmg = so->is_ma2 ? dmg / 2 : 0;
            world_boss_damage_agent(w, agent, dmg, bi, 1);
        }
        /* MA2 boss special mechanics */
        if (so->is_ma2 && w->tick >= so->special_tick) {
            so->special_tick = w->tick + 28u;
            if (so->god == MA_GOD_GUTHIX && (so->healer_slot == MBI_NO_SLOT || !m->npcs[so->healer_slot].active)) {
                so->healer_slot = mbi_spawn_npc(w, agent, MBI_ROLE_MA2_HEALER, 0, (uint8_t)s, 0,
                                                MA_NPC_DERWEN_HEALER, (int)w->npcs[bi].x + 2, (int)w->npcs[bi].y, 0, 1, 15,
                                                &MBI_STATS_SOFT, 1);
            } else if (so->god == MA_GOD_ZAMORAK && !so->energy_active) {
                so->energy_active = 1;
                so->energy_x = (uint16_t)a->p.x;
                so->energy_y = (uint16_t)a->p.y;
                so->energy_due = w->tick + 4u;
            }
        }
    }
}

/* ============================================================================
   4. BARBARIAN ASSAULT (Waves 1..10 + Penance Queen Omega Egg Chain -> Fighter Torso)
   ============================================================================ */

static inline void ba_rotate_calls(World* w, struct WorldMinigamesBis* m) {
    MbiBarbAssault* ba = &m->ba;
    ba->call_att = (uint8_t)mbi_rand(w, ba->wave, 401u, 4u);
    ba->call_def = (uint8_t)mbi_rand(w, ba->wave, 402u, 3u);
    ba->call_col = (uint8_t)mbi_rand(w, ba->wave, 403u, 3u);
    ba->call_heal = (uint8_t)mbi_rand(w, ba->wave, 404u, 3u);
    ba->call_tick = w->tick + BA_CALL_TICKS;
}

static inline void ba_despawn_all(World* w, struct WorldMinigamesBis* m) {
    MbiBarbAssault* ba = &m->ba;
    if (ba->queen_slot != MBI_NO_SLOT) { mbi_despawn_slot(w, ba->queen_slot); ba->queen_slot = MBI_NO_SLOT; }
    for (int i = 0; i < BA_MAX_MOBS; i++) {
        if (ba->mob_slot[i] != MBI_NO_SLOT) { mbi_despawn_slot(w, ba->mob_slot[i]); ba->mob_slot[i] = MBI_NO_SLOT; }
    }
}

static inline void ba_spawn_wave(World* w, struct WorldMinigamesBis* m, uint8_t wave) {
    MbiBarbAssault* ba = &m->ba;
    ba_despawn_all(w, m);
    ba->wave = wave;
    ba->hopper_normal = 0;
    ba->hopper_omega = 0;
    ba->wave_start_tick = w->tick;
    ba->queen_egg_tick = w->tick + 4u;
    ba_rotate_calls(w, m);

    uint32_t owner = ba->party[0];
    int sx = (wave == 10u) ? BA_QUEEN_SPAWN_X : BA_WAVE_SPAWN_X;
    int sy = (wave == 10u) ? BA_QUEEN_SPAWN_Y : BA_WAVE_SPAWN_Y;
    for (uint8_t p = 0; p < ba->party_n; p++) {
        w_teleport(w, ba->party[p], osrs_world_pack_tile((uint32_t)sx, (uint32_t)sy, 0));
    }

    int lv = wave <= 9u ? (int)(wave - 1u) : 8;
    int my = (wave == 10u) ? 5416 : 5480;
    static const int MX[4] = {1879, 1884, 1889, 1892};
    uint16_t hp_base = (uint16_t)(20 + wave * 6);

    /* Spawn 1 of each Penance type per wave (plus extra Fighter/Healer on higher waves) */
    int n_mobs = 0;
    ba->mob_slot[n_mobs++] = mbi_spawn_npc(w, owner, MBI_ROLE_BA_FIGHTER, (uint8_t)lv, 0, 1,
                                           (uint16_t)(BA_NPC_FIGHTER_LV1 + lv), MX[0], my, 0, 1, hp_base, &MBI_STATS_SOFT, 1);
    ba->mob_slot[n_mobs++] = mbi_spawn_npc(w, owner, MBI_ROLE_BA_RANGER, (uint8_t)lv, 0, 1,
                                           (uint16_t)(BA_NPC_RANGER_LV1 + lv), MX[1], my, 0, 1, hp_base, &MBI_STATS_SOFT, 1);
    for (uint8_t p = 0; p < ba->party_n; p++) ba->wrong_calls[ba->party[p]] = 0;
    ba->mob_slot[n_mobs++] = mbi_spawn_npc(w, owner, MBI_ROLE_BA_RUNNER, (uint8_t)lv, 0, 1,
                                           (uint16_t)(BA_NPC_RUNNER_LV1 + lv), MX[2], my, 0, 1, (uint16_t)(15 + wave * 3), &MBI_STATS_SOFT, 0);
    ba->mob_slot[n_mobs++] = mbi_spawn_npc(w, owner, MBI_ROLE_BA_HEALER, (uint8_t)lv, 0, 1,
                                           (uint16_t)(BA_NPC_HEALER_LV1 + lv), MX[3], my, 0, 1, (uint16_t)(20 + wave * 4), &MBI_STATS_SOFT, 1);
    if (wave >= 5u && wave < 10u) {
        ba->mob_slot[n_mobs++] = mbi_spawn_npc(w, owner, MBI_ROLE_BA_FIGHTER, (uint8_t)lv, 1, 1,
                                               (uint16_t)(BA_NPC_FIGHTER_LV1 + lv), MX[0] + 1, my - 2, 0, 1, hp_base, &MBI_STATS_SOFT, 1);
    }
    if (wave == 10u) {
        ba->queen_slot = mbi_spawn_npc(w, owner, MBI_ROLE_BA_QUEEN, 0, 0, 1, BA_NPC_QUEEN,
                                       BA_QUEEN_BOSS_X, BA_QUEEN_BOSS_Y, 0, 4, BA_QUEEN_MAX_HP, &MBI_STATS_PORTAL, 1);
    }
}

static inline int ba_in_arena(const WorldAgent* a) {
    return a->plane == 0u && a->p.x >= 1856 && a->p.x <= 1920 && a->p.y >= 5376 && a->p.y <= 5504;
}

static inline int ba_att_style_matches(const WorldAgent* a, int style, uint8_t call_att) {
    WorldStyle ws = world_style(a);
    if (style == ATTACK_STYLE_MELEE) {
        if (call_att == 0u) return ws.stance == FIGHT_STYLE_ACCURATE;
        if (call_att == 1u) return ws.stance == FIGHT_STYLE_AGGRESSIVE;
        if (call_att == 2u) return ws.stance == FIGHT_STYLE_CONTROLLED;
        return ws.stance == FIGHT_STYLE_DEFENSIVE;
    }
    if (style == ATTACK_STYLE_RANGED) {
        if (call_att == 0u) return ws.stance == FIGHT_STYLE_ACCURATE;
        if (call_att == 3u) return ws.stance == FIGHT_STYLE_LONGRANGE;
        return ws.stance == FIGHT_STYLE_RAPID;
    }
    if (call_att == 3u) return ws.stance == FIGHT_STYLE_DEFENSIVE_AUTOCAST;
    return 1;
}

/** Start Barbarian Assault for a 1-5 player party (party_n == 1 enters solo training mode).
    Starting above Wave 1 requires all prior waves cleared (Wave 10 requires Waves 1-9 cleared). */
static inline int world_ba_start(World* w, const uint32_t* agents, const uint8_t* roles, uint8_t party_n, uint8_t start_wave) {
    if (!party_n || party_n > BA_MAX_PARTY || start_wave < 1u || start_wave > 10u) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    MbiBarbAssault* ba = &m->ba;
    if (ba->active) return 0;
    if (start_wave > 1u) {
        uint32_t leader = agents[0];
        uint16_t need_mask = (uint16_t)((1u << (start_wave - 1u)) - 1u);
        if ((ba->waves_cleared_mask[leader] & need_mask) != need_mask || ba->wave_unlocked[leader] < start_wave) {
            w_message(w, leader, WORLD_MSG_CANT_NOW);
            return 0;
        }
    }
    ba->active = 1;
    ba->solo_mode = (party_n == 1u) ? 1u : 0u;
    ba->party_n = party_n;
    for (uint8_t p = 0; p < party_n; p++) {
        ba->party[p] = (uint16_t)agents[p];
        ba->party_role[p] = roles ? (roles[p] & 3u) : (p & 3u);
        ba->in_game[agents[p]] = 1;
        ba->wrong_calls[agents[p]] = 0;
    }
    ba_spawn_wave(w, m, start_wave);
    return 1;
}

static inline void ba_finish(World* w, struct WorldMinigamesBis* m, int queen_killed) {
    MbiBarbAssault* ba = &m->ba;
    ba_despawn_all(w, m);
    for (uint8_t p = 0; p < ba->party_n; p++) {
        uint32_t a = ba->party[p];
        ba->in_game[a] = 0;
        if (queen_killed) {
            ba->queen_kills[a]++;
            uint32_t pen = (uint32_t)ba->wrong_calls[a] * 3u;
            uint32_t award = 80u > pen ? 80u - pen : 0u;
            ba->points[a][ba->party_role[p]] += award;
            ba->waves_cleared_mask[a] = 0;
            ba->wave_unlocked[a] = 1u;
        }
        ba->wrong_calls[a] = 0;
        w_teleport(w, a, osrs_world_pack_tile(BA_OUTPOST_X, BA_OUTPOST_Y, 0));
    }
    ba->active = 0;
    ba->party_n = 0;
}

static inline void ba_check_wave_clear(World* w, struct WorldMinigamesBis* m) {
    MbiBarbAssault* ba = &m->ba;
    if (!ba->active) return;
    if (ba->wave == 10u) {
        if (ba->queen_slot == MBI_NO_SLOT || !m->npcs[ba->queen_slot].active) {
            ba->waves_cleared++;
            ba_finish(w, m, 1);
        }
        return;
    }
    for (int i = 0; i < BA_MAX_MOBS; i++)
        if (ba->mob_slot[i] != MBI_NO_SLOT && m->npcs[ba->mob_slot[i]].active) return;

    /* Wave 1..9 cleared: award Honour points ONLY for assigned role (minus wrong-call penalties) & unlock next wave */
    uint32_t pts = 16u + (uint32_t)ba->wave * 4u;
    for (uint8_t p = 0; p < ba->party_n; p++) {
        uint32_t a = ba->party[p];
        uint32_t pen = (uint32_t)ba->wrong_calls[a] * 3u;
        uint32_t award = pts > pen ? pts - pen : 0u;
        ba->points[a][ba->party_role[p]] += award;
        ba->wrong_calls[a] = 0;
        ba->waves_cleared_mask[a] |= (uint16_t)(1u << (ba->wave - 1u));
        if (ba->wave_unlocked[a] < ba->wave + 1u) ba->wave_unlocked[a] = (uint8_t)(ba->wave + 1u);
    }
    ba->waves_cleared++;
    ba_spawn_wave(w, m, (uint8_t)(ba->wave + 1u));
}

/** Healer poisons a Penance Healer using matching poisoned food (10539..10541). */
static inline int world_ba_poison_healer(World* w, uint32_t agent, uint32_t npc_idx, uint16_t food_obj) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->ba.active || !m->ba.in_game[agent]) return 0;
    uint8_t slot = mbi_slot_of(m, w, npc_idx);
    if (slot == MBI_NO_SLOT || !m->npcs[slot].active || m->npcs[slot].role != MBI_ROLE_BA_HEALER) return 0;
    if (food_obj < BA_OBJ_POISON_TOFU || food_obj > BA_OBJ_POISON_MEAT) return 0;
    if (osrs_obj_inv_count(&w->agents[agent].inv, food_obj) == 0) return 0;
    w_inv_del(w, agent, food_obj, 1);
    uint16_t want = (uint16_t)(BA_OBJ_POISON_TOFU + m->ba.call_heal);
    int match = (food_obj == want);
    m->npcs[slot].poison_ticks = match ? 6u : 2u;
    m->npcs[slot].poison_dmg = match ? 8u : 2u;
    if (match) m->ba.healers_poisoned++;
    return 1;
}

/** Defender baits and traps a Penance Runner using explicit Defender bait food matching call_def (10513..10515). */
static inline int world_ba_trap_runner_with_bait(World* w, uint32_t agent, uint32_t npc_idx, uint16_t bait_obj) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->ba.active || !m->ba.in_game[agent]) return 0;
    uint8_t slot = mbi_slot_of(m, w, npc_idx);
    if (slot == MBI_NO_SLOT || !m->npcs[slot].active || m->npcs[slot].role != MBI_ROLE_BA_RUNNER) return 0;
    if (bait_obj < BA_OBJ_BAIT_TOFU || bait_obj > BA_OBJ_BAIT_WORMS) return 0;
    if (osrs_obj_inv_count(&w->agents[agent].inv, bait_obj) == 0) return 0;
    w_inv_del(w, agent, bait_obj, 1);
    uint16_t want = (uint16_t)(BA_OBJ_BAIT_TOFU + m->ba.call_def);
    if (bait_obj != want) {
        m->ba.wrong_calls[agent]++;
        return 0;
    }
    mbi_despawn_slot(w, slot);
    for (int i = 0; i < BA_MAX_MOBS; i++)
        if (m->ba.mob_slot[i] == slot) m->ba.mob_slot[i] = MBI_NO_SLOT;
    m->ba.runners_baited++;
    m->ba.penance_killed++;
    ba_check_wave_clear(w, m);
    return 1;
}

/** Defender baits and traps a Penance Runner (requires call_def matching bait in inventory). */
static inline int world_ba_trap_runner(World* w, uint32_t agent, uint32_t npc_idx) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->ba.active || !m->ba.in_game[agent]) return 0;
    uint16_t want = (uint16_t)(BA_OBJ_BAIT_TOFU + m->ba.call_def);
    if (osrs_obj_inv_count(&w->agents[agent].inv, want) > 0)
        return world_ba_trap_runner_with_bait(w, agent, npc_idx, want);
    for (uint16_t b = BA_OBJ_BAIT_TOFU; b <= BA_OBJ_BAIT_WORMS; b++) {
        if (osrs_obj_inv_count(&w->agents[agent].inv, b) > 0)
            return world_ba_trap_runner_with_bait(w, agent, npc_idx, b);
    }
    w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
    return 0;
}

/** Wave 10 Omega Egg chain step: Yellow(10534) -> Poisoned(10535) -> Spiked(10536) -> Omega(10537). */
static inline int world_ba_omega_step(World* w, uint32_t agent, uint8_t step_idx) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->ba.active || !m->ba.in_game[agent] || m->ba.wave != 10u) return 0;
    WorldAgent* a = &w->agents[agent];
    if (step_idx == 0) { /* Pick up Yellow Egg */
        return w_inv_add(w, agent, BA_OBJ_EGG_YELLOW, 1);
    } else if (step_idx == 1) { /* Poison Crater: Yellow -> Poisoned */
        if (osrs_obj_inv_count(&a->inv, BA_OBJ_EGG_YELLOW) == 0) return 0;
        w_inv_del(w, agent, BA_OBJ_EGG_YELLOW, 1);
        return w_inv_add(w, agent, BA_OBJ_EGG_POISON, 1);
    } else if (step_idx == 2) { /* Petrified Mushroom spikes: Poisoned -> Spiked */
        if (osrs_obj_inv_count(&a->inv, BA_OBJ_EGG_POISON) == 0) return 0;
        w_inv_del(w, agent, BA_OBJ_EGG_POISON, 1);
        return w_inv_add(w, agent, BA_OBJ_EGG_SPIKED, 1);
    } else if (step_idx == 3) { /* Lava Crater: Spiked -> Omega Egg */
        if (osrs_obj_inv_count(&a->inv, BA_OBJ_EGG_SPIKED) == 0) return 0;
        w_inv_del(w, agent, BA_OBJ_EGG_SPIKED, 1);
        if (w_inv_add(w, agent, BA_OBJ_EGG_OMEGA, 1)) {
            m->ba.omega_eggs_made++;
            return 1;
        }
    }
    return 0;
}

/** Load eggs into Egg Hopper (20267) and fire Egg Cannon (20133). */
static inline int world_ba_load_hopper(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->ba.active || !m->ba.in_game[agent]) return 0;
    WorldAgent* a = &w->agents[agent];
    int loaded = 0;
    uint32_t om = osrs_obj_inv_count(&a->inv, BA_OBJ_EGG_OMEGA);
    if (om > 0) {
        w_inv_del(w, agent, BA_OBJ_EGG_OMEGA, om);
        m->ba.hopper_omega = (uint8_t)(m->ba.hopper_omega + (om > 20u ? 20u : om));
        loaded += (int)om;
    }
    for (uint16_t e = BA_OBJ_EGG_GREEN; e <= BA_OBJ_EGG_BLUE; e++) {
        uint32_t c = osrs_obj_inv_count(&a->inv, e);
        if (c > 0) {
            w_inv_del(w, agent, e, c);
            m->ba.hopper_normal = (uint8_t)(m->ba.hopper_normal + (c > 20u ? 20u : c));
            loaded += (int)c;
        }
    }
    return loaded;
}

static inline int world_ba_fire_cannon(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !m->ba.active || !m->ba.in_game[agent]) return 0;
    MbiBarbAssault* ba = &m->ba;
    if (ba->hopper_omega > 0 && ba->wave == 10u && ba->queen_slot != MBI_NO_SLOT && m->npcs[ba->queen_slot].active) {
        ba->hopper_omega--;
        uint32_t qi = m->npcs[ba->queen_slot].world_idx;
        int dmg = 55 + (int)mbi_rand(w, agent, 430u, 26u);
        ba->omega_cannon_hits++;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | qi, dmg, WORLD_SWING_WEAPON, 0, 0);
        if (w->combat.npc[qi].hp > (uint16_t)dmg) {
            w->combat.npc[qi].hp = (uint16_t)(w->combat.npc[qi].hp - (uint16_t)dmg);
        } else {
            w->combat.npc[qi].hp = 0;
            mbi_despawn_slot(w, ba->queen_slot);
            ba->queen_slot = MBI_NO_SLOT;
            ba_check_wave_clear(w, m);
        }
        return dmg;
    }
    if (ba->hopper_normal > 0) {
        ba->hopper_normal--;
        for (int i = 0; i < BA_MAX_MOBS; i++) {
            uint8_t slot = ba->mob_slot[i];
            if (slot == MBI_NO_SLOT || !m->npcs[slot].active) continue;
            uint32_t mi = m->npcs[slot].world_idx;
            int dmg = 15 + (int)mbi_rand(w, agent, 440u + (uint32_t)i, 16u);
            if (w->combat.npc[mi].hp > (uint16_t)dmg) {
                w->combat.npc[mi].hp = (uint16_t)(w->combat.npc[mi].hp - (uint16_t)dmg);
            } else {
                w->combat.npc[mi].hp = 0;
                mbi_despawn_slot(w, slot);
                ba->mob_slot[i] = MBI_NO_SLOT;
                ba->penance_killed++;
                ba_check_wave_clear(w, m);
            }
            return dmg;
        }
    }
    return 0;
}

static inline void ba_remove_party_slot(MbiBarbAssault* ba, int p) {
    ba->party_n--;
    ba->party[p] = ba->party[ba->party_n];
    ba->party_role[p] = ba->party_role[ba->party_n];
}

static inline void ba_remove_member(World* w, struct WorldMinigamesBis* m, uint32_t agent) {
    MbiBarbAssault* ba = &m->ba;
    for (uint8_t p = 0; p < ba->party_n; p++) {
        if (ba->party[p] != (uint16_t)agent) continue;
        ba_remove_party_slot(ba, p);
        break;
    }
    if (ba->active && !ba->party_n) ba_finish(w, m, 0);
}

static inline void ba_tick(World* w, struct WorldMinigamesBis* m) {
    MbiBarbAssault* ba = &m->ba;
    if (!ba->active) return;
    for (int p = (int)ba->party_n - 1; p >= 0; p--) {
        uint32_t a = ba->party[p];
        if (!w->agents[a].placed || (w->agents[a].c.life == WORLD_LIFE_ALIVE && !ba_in_arena(&w->agents[a]))) {
            ba->in_game[a] = 0;
            ba_remove_party_slot(ba, p);
        }
    }
    if (ba->party_n == 0) {
        ba_finish(w, m, 0);
        return;
    }
    if (w->tick >= ba->call_tick) ba_rotate_calls(w, m);

    for (int i = 0; i < BA_MAX_MOBS; i++) {
        uint8_t slot = ba->mob_slot[i];
        if (slot == MBI_NO_SLOT || !m->npcs[slot].active) continue;
        MbiNpc* nn = &m->npcs[slot];
        uint32_t ni = nn->world_idx;
        /* Poison damage on Penance Healers */
        if (nn->poison_ticks > 0 && (w->tick % 4u) == 0u) {
            nn->poison_ticks--;
            uint16_t pd = nn->poison_dmg;
            if (w->combat.npc[ni].hp > pd) {
                w->combat.npc[ni].hp = (uint16_t)(w->combat.npc[ni].hp - pd);
            } else {
                w->combat.npc[ni].hp = 0;
                mbi_despawn_slot(w, slot);
                ba->mob_slot[i] = MBI_NO_SLOT;
                ba->penance_killed++;
                ba_check_wave_clear(w, m);
                continue;
            }
        }
        /* Penance Fighters/Rangers attack party member */
        if ((nn->role == MBI_ROLE_BA_FIGHTER || nn->role == MBI_ROLE_BA_RANGER) && w->tick >= nn->next_act_tick) {
            nn->next_act_tick = w->tick + 5u;
            uint32_t tgt = ba->party[mbi_rand(w, ni, 450u, ba->party_n)];
            int dmg = (int)mbi_rand(w, ni, 451u, 3u + (uint32_t)ba->wave);
            world_boss_damage_agent(w, tgt, dmg, ni, 1);
        }
    }
    if (ba->wave == 10u && ba->queen_slot != MBI_NO_SLOT && m->npcs[ba->queen_slot].active) {
        MbiNpc* q = &m->npcs[ba->queen_slot];
        if (w->tick >= q->next_act_tick) {
            q->next_act_tick = w->tick + 6u;
            for (uint8_t p = 0; p < ba->party_n; p++) {
                int dmg = (int)mbi_rand(w, ba->party[p], 460u + p, 12u);
                world_boss_damage_agent(w, ba->party[p], dmg, q->world_idx, 1);
            }
        }
    }
}

/** Purchase Barbarian Assault rewards from Commander Connad (1656). */
static inline int world_ba_buy(World* w, uint32_t agent, BaShopItem item) {
    if ((unsigned)item >= BA_SHOP_COUNT) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    static const uint16_t COST[BA_SHOP_COUNT] = {375, 375, 275, 275, 275, 275, 150, 100, 0};
    static const uint8_t NEED_QUEEN[BA_SHOP_COUNT] = {1, 1, 1, 1, 1, 1, 0, 0, 1};
    static const uint16_t OBJ[BA_SHOP_COUNT] = {
        BA_OBJ_FIGHTER_TORSO, BA_OBJ_PENANCE_SKIRT, BA_OBJ_FIGHTER_HAT, BA_OBJ_RANGER_HAT,
        BA_OBJ_RUNNER_HAT, BA_OBJ_HEALER_HAT, BA_OBJ_PENANCE_GLOVES, BA_OBJ_RUNNER_BOOTS, BA_OBJ_GRANITE_BODY,
    };
    if (NEED_QUEEN[item] && m->ba.queen_kills[agent] == 0) return 0;
    if (item == BA_SHOP_GRANITE_BODY) {
        if (osrs_obj_inv_count(&w->agents[agent].inv, 995u) < 95000u) return 0;
        if (!w_inv_add(w, agent, OBJ[item], 1)) return 0;
        w_inv_del(w, agent, 995u, 95000u);
        m->ba.shop_buys++;
        return 1;
    }
    for (int r = 0; r < 4; r++)
        if (m->ba.points[agent][r] < COST[item]) return 0;
    if (!w_inv_add(w, agent, OBJ[item], 1)) return 0;
    for (int r = 0; r < 4; r++) m->ba.points[agent][r] -= COST[item];
    m->ba.shop_buys++;
    return 1;
}

/** High Gamble (500 Honour points in chosen role): rolls loot + 1/1000 Penance Pet (12703). Returns item ID won or 0. */
static inline uint16_t world_ba_high_gamble(World* w, uint32_t agent, uint8_t role) {
    if (role > 3u) return 0;
    struct WorldMinigamesBis* m = mbi_ensure(w);
    if (m->ba.points[agent][role] < 500u) return 0;
    m->ba.points[agent][role] -= 500u;
    m->ba.high_gambles[agent]++;
    if (mbi_rand(w, agent, 480u + m->ba.high_gambles[agent], 1000u) == 0u) {
        w_give(w, agent, BA_OBJ_PENANCE_PET, 1);
        m->ba.pets_dropped++;
        return BA_OBJ_PENANCE_PET;
    }
    static const uint16_t LOOT[5] = {1149, 3122, 1127, 1079, 995}; /* Dragon med helm, Granite shield, Rune platebody/legs, Coins */
    uint32_t pick = mbi_rand(w, agent, 481u + m->ba.high_gambles[agent], 5u);
    uint32_t qty = pick == 4u ? 25000u : 1u;
    w_give(w, agent, LOOT[pick], qty);
    return LOOT[pick];
}

/* ============================================================================
   ENGINE / COMBAT / DEATH HOOKS
   ============================================================================ */

static inline const OsrsNpcCombat* world_minigames_bis_npc_combat(const World* w, uint32_t i) {
    const struct WorldMinigamesBis* m = w->minigames_bis;
    uint8_t slot = mbi_slot_of(m, w, i);
    return slot != MBI_NO_SLOT ? &m->npcs[slot].stats : &MBI_STATS_SOFT;
}

static inline int world_minigames_bis_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    const struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m || !world_minigames_bis_can_target(w, agent, i)) return 0;
    uint8_t slot = mbi_slot_of(m, w, i);
    return slot != MBI_NO_SLOT && m->npcs[slot].active && m->npcs[slot].attackable;
}

static inline uint8_t world_minigames_bis_npc_attack_op(const World* w, uint32_t i) {
    const struct WorldMinigamesBis* m = w->minigames_bis;
    uint8_t slot = mbi_slot_of(m, w, i);
    return (slot != MBI_NO_SLOT && m->npcs[slot].attackable) ? 2u : 0u;
}

static inline int world_minigames_bis_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit) {
    (void)max_hit;
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m) return damage;
    uint8_t slot = mbi_slot_of(m, w, i);
    if (slot == MBI_NO_SLOT || !m->npcs[slot].active) return damage;
    MbiNpc* nn = &m->npcs[slot];
    if (nn->role == MBI_ROLE_PC_PORTAL) {
        if (m->pc.portal_shielded[nn->sub_idx]) return 0;
        return damage;
    }
    if (nn->role == MBI_ROLE_MA1_KOLODION) {
        return style == ATTACK_STYLE_MAGIC ? damage : 0;
    }
    if (nn->role == MBI_ROLE_MA2_BOSS) {
        /* MA2 demons can ONLY be damaged by their matching God Spell (world_ma_cast_god_spell),
           never by standard combat spells/powered staves even while holding a God Staff. */
        return 0;
    }
    if (nn->role == MBI_ROLE_BA_QUEEN || nn->role == MBI_ROLE_BA_RUNNER || nn->role == MBI_ROLE_BA_HEALER) {
        return 0; /* Queen: Omega Eggs; Runner: Defender trap; Healer: Poisoned food */
    }
    if (nn->role == MBI_ROLE_BA_FIGHTER || nn->role == MBI_ROLE_BA_RANGER) {
        if (!ba_att_style_matches(&w->agents[agent], style, m->ba.call_att)) {
            m->ba.wrong_calls[agent]++;
            m->ba.att_wrong_hits++;
            return damage / 4;
        }
    }
    return damage;
}

__attribute__((cold, noinline)) static void world_minigames_bis_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m) return;
    uint8_t slot = mbi_slot_of(m, w, i);
    if (slot == MBI_NO_SLOT || !m->npcs[slot].active) return;
    MbiNpc* nn = &m->npcs[slot];
    int dmg = hit->damage;
    if (nn->role == MBI_ROLE_PC_PORTAL && m->pc.portal_shielded[nn->sub_idx]) dmg = 0;
    if (nn->role == MBI_ROLE_BA_QUEEN || nn->role == MBI_ROLE_BA_RUNNER || nn->role == MBI_ROLE_BA_HEALER) dmg = 0;

    world_combat_event_hit(w, agent, WORLD_ENTITY_NPC | i, dmg, WORLD_SWING_WEAPON, 0);
    if (dmg <= 0) return;

    /* Track PC damage for 50-damage activity requirement */
    if (nn->role >= MBI_ROLE_PC_PORTAL && nn->role <= MBI_ROLE_PC_DEFILER) {
        uint32_t nd = (uint32_t)m->pc.damage[agent] + (uint32_t)dmg;
        m->pc.damage[agent] = (uint16_t)(nd > 65535u ? 65535u : nd);
    }

    uint16_t hp = w->combat.npc[i].hp;
    if (hp > (uint16_t)dmg) {
        w->combat.npc[i].hp = (uint16_t)(hp - (uint16_t)dmg);
        return;
    }
    w->combat.npc[i].hp = 0;

    /* Handle owned NPC death by role */
    uint8_t role = nn->role, sub = nn->sub_idx;
    uint16_t aux = nn->aux;
    int nx = (int)w->npcs[i].x, ny = (int)w->npcs[i].y;

    if (role == MBI_ROLE_WG_ARMOUR) {
        mbi_despawn_slot(w, slot);
        m->wg.anim_slot[aux] = MBI_NO_SLOT;
        m->wg.anim_kills++;
        w_give(w, aux, WG_ARMOUR_SET[sub][0], 1);
        w_give(w, aux, WG_ARMOUR_SET[sub][1], 1);
        w_give(w, aux, WG_ARMOUR_SET[sub][2], 1);
        w_give(w, aux, WG_OBJ_TOKENS, WG_ANIM_TOKENS[sub]);
        m->wg.tokens_awarded += WG_ANIM_TOKENS[sub];
        return;
    }

    if (role == MBI_ROLE_PC_PORTAL) {
        mbi_despawn_slot(w, slot);
        m->pc.portal_slot[sub] = MBI_NO_SLOT;
        m->pc.portal_alive[sub] = 0;
        m->pc.portals_destroyed++;
        /* Heal Void Knight by 50 HP on portal kill */
        if (m->pc.vk_slot != MBI_NO_SLOT && m->npcs[m->pc.vk_slot].active) {
            uint32_t vi = m->npcs[m->pc.vk_slot].world_idx;
            world_boss_heal_npc(w, vi, PC_PORTAL_DEATH_VK_HEAL, m->npcs[m->pc.vk_slot].max_hp);
        }
        int any_alive = 0;
        for (int p = 0; p < 4; p++)
            if (m->pc.portal_alive[p]) any_alive = 1;
        if (!any_alive) pc_finish(w, m, 1);
        return;
    }

    if (role >= MBI_ROLE_PC_SPINNER && role <= MBI_ROLE_PC_DEFILER) {
        if (role == MBI_ROLE_PC_SPINNER) m->pc.spinners_killed++;
        if (role == MBI_ROLE_PC_SPLATTER) {
            m->pc.splatter_booms++;
            /* Splatter detonation damages nearby barricades so they can be legitimately repaired again. */
            for (int bi = (int)m->pc.repaired_barricade_n - 1; bi >= 0; bi--) {
                int bx = (int)osrs_world_tile_x(m->pc.repaired_barricade_tile[bi]);
                int by = (int)osrs_world_tile_y(m->pc.repaired_barricade_tile[bi]);
                if (world_cheb(bx, by, nx, ny) <= 2) {
                    m->pc.repaired_barricade_tile[bi] = m->pc.repaired_barricade_tile[--m->pc.repaired_barricade_n];
                }
            }
            for (uint32_t a = 0; a < w->agent_count; a++) {
                if (m->pc.in_game[a] && world_cheb(w->agents[a].p.x, w->agents[a].p.y, nx, ny) <= 1) {
                    world_boss_damage_agent(w, a, 5 + (int)mbi_rand(w, a, 270u, 11u), i, 1);
                }
            }
        }
        mbi_despawn_slot(w, slot);
        if (aux < PC_MAX_PESTS) m->pc.pest_slot[aux] = MBI_NO_SLOT;
        return;
    }

    if (role == MBI_ROLE_MA1_KOLODION) {
        MbiMaSolo* so = &m->ma.solo[aux];
        m->ma.kolodion_forms_killed++;
        mbi_despawn_slot(w, slot);
        so->boss_slot = MBI_NO_SLOT;
        if (so->kol_form < 4u) {
            so->kol_form++;
            so->boss_slot = mbi_spawn_npc(w, so->agent, MBI_ROLE_MA1_KOLODION, so->kol_form, aux, 0,
                                          MA_KOL_NPC[so->kol_form], MA_KOL_SPAWN_X, MA_KOL_SPAWN_Y, 0, 1,
                                          MA_KOL_HP[so->kol_form], &MBI_STATS_SOFT, 1);
        } else {
            uint32_t ag = so->agent;
            m->ma.ma1_done[ag] = 1;
            m->ma.ma1_completions++;
            ma_clear_solo(w, ag);
            w_teleport(w, ag, osrs_world_pack_tile(MA_BANK_X, MA_BANK_Y, 0));
        }
        return;
    }

    if (role == MBI_ROLE_MA2_BOSS) {
        MbiMaSolo* so = &m->ma.solo[aux];
        uint32_t ag = so->agent;
        uint8_t god = so->god;
        m->ma.ma2_bosses_killed++;
        m->ma.ma2_boss_done[ag] |= (uint8_t)(1u << god);
        w_give(w, ag, MA_DEMON_HEART[god], 1);
        ma_clear_solo(w, ag);
        return;
    }

    if (role == MBI_ROLE_MA2_HEALER) {
        MbiMaSolo* so = &m->ma.solo[aux];
        m->ma.healers_killed++;
        mbi_despawn_slot(w, slot);
        so->healer_slot = MBI_NO_SLOT;
        return;
    }

    if (role >= MBI_ROLE_BA_FIGHTER && role <= MBI_ROLE_BA_HEALER) {
        mbi_despawn_slot(w, slot);
        for (int k = 0; k < BA_MAX_MOBS; k++)
            if (m->ba.mob_slot[k] == slot) m->ba.mob_slot[k] = MBI_NO_SLOT;
        m->ba.penance_killed++;
        ba_check_wave_clear(w, m);
    }
}

static inline int pc_exchange_npc(uint16_t npc) {
    return (npc >= PC_NPC_VK_SHOP_MIN && npc <= PC_NPC_VK_SHOP_MAX) || npc == PC_NPC_VK_ELITE;
}

static inline PcShopItem pc_elite_upgrade(uint16_t obj) {
    if (obj == PC_OBJ_VOID_TOP) return PC_SHOP_ELITE_TOP;
    if (obj == PC_OBJ_VOID_ROBE) return PC_SHOP_ELITE_ROBE;
    return PC_SHOP_COUNT;
}

static inline int ma_turn_in_god(uint16_t obj) {
    for (int g = 0; g < 3; g++)
        if (obj == MA_GOD_CAPE[g] || obj == MA_DEMON_HEART[g]) return g;
    return -1;
}

static inline uint16_t world_minigames_bis_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == WG_LOC_ANIMATOR || cid == WG_LOC_DOOR_BASEMENT) return WORLD_SCRIPT_MINIGAMES_BIS;
        if ((cid == WG_LOC_DOOR_CYCLOPS_L || cid == WG_LOC_DOOR_CYCLOPS_R) && osrs_world_tile_plane(t->tile) == 2u)
            return WORLD_SCRIPT_MINIGAMES_BIS;
        if (cid == PC_LOC_GANGPLANK_NOV || cid == PC_LOC_LADDER_NOV ||
            cid == PC_LOC_GANGPLANK_INT || cid == PC_LOC_LADDER_INT ||
            cid == PC_LOC_GANGPLANK_VET || cid == PC_LOC_LADDER_VET)
            return WORLD_SCRIPT_MINIGAMES_BIS;
        if (w->minigames_bis && cid >= PC_LOC_BARRICADE_MIN && cid <= PC_LOC_BARRICADE_MAX)
            return WORLD_SCRIPT_MINIGAMES_BIS;
        if (cid == MA_LOC_POOL || (t->op == 1 && (cid == MA_LOC_STATUE_SARA || cid == MA_LOC_STATUE_GUTH || cid == MA_LOC_STATUE_ZAM)))
            return WORLD_SCRIPT_MINIGAMES_BIS;
        if (cid == BA_LOC_ENTRANCE || cid == BA_LOC_EXIT_LOBBY ||
            (cid >= BA_LOC_DOOR_01 && cid <= BA_LOC_DOOR_10) ||
            cid == BA_LOC_GAME_ENTER || cid == BA_LOC_GAME_EXIT ||
            cid == BA_LOC_CANNON || cid == BA_LOC_HOPPER || cid == BA_LOC_SPRING ||
            cid == BA_LOC_DISP_ATT || cid == BA_LOC_DISP_DEF || cid == BA_LOC_DISP_HEAL || cid == BA_LOC_DISP_COL ||
            cid == BA_LOC_HORN || cid == BA_LOC_MUSHROOM ||
            (cid >= BA_LOC_CRATER_LAVA && cid <= BA_LOC_CRATER_POISON_BIG))
            return WORLD_SCRIPT_MINIGAMES_BIS;
        return WORLD_SCRIPT_NONE;
    }
    if (t->kind == WORLD_TARGET_HELD) {
        if (t->type == MA_OBJ_SYMBOL && t->op == 1) return WORLD_SCRIPT_MINIGAMES_BIS;
        if ((t->type == MA_OBJ_SARA_STAFF || t->type == MA_OBJ_GUTH_STAFF || t->type == MA_OBJ_ZAM_STAFF) &&
            (t->op == 3 || (t->op == WORLD_OP_USE && t->use_obj == MA_OBJ_BLOOD_RUNE)))
            return WORLD_SCRIPT_MINIGAMES_BIS;
        return WORLD_SCRIPT_NONE;
    }
    if (t->kind == WORLD_TARGET_WORN) {
        if ((t->type == MA_OBJ_SARA_STAFF || t->type == MA_OBJ_GUTH_STAFF || t->type == MA_OBJ_ZAM_STAFF) && t->op == 2)
            return WORLD_SCRIPT_MINIGAMES_BIS;
        return WORLD_SCRIPT_NONE;
    }
    if (t->kind == WORLD_TARGET_NPC) {
        /* Resolve turn-ins before the generic NPC interactions can claim them. */
        if (t->op == WORLD_OP_USE) {
            if (ma_turn_in_god(t->use_obj) >= 0) return t->type == MA_NPC_KOLODION ? WORLD_SCRIPT_MINIGAMES_BIS : WORLD_SCRIPT_NONE;
            if (pc_elite_upgrade(t->use_obj) != PC_SHOP_COUNT) return pc_exchange_npc(t->type) ? WORLD_SCRIPT_MINIGAMES_BIS : WORLD_SCRIPT_NONE;
        }
        if (t->type == WG_NPC_KAMFREENA || t->type == WG_NPC_LORELAI) return WORLD_SCRIPT_MINIGAMES_BIS;
        if (pc_exchange_npc(t->type)) return t->op == WORLD_OP_USE ? WORLD_SCRIPT_NONE : WORLD_SCRIPT_MINIGAMES_BIS;
        if (t->type == BA_NPC_CONNAD) return WORLD_SCRIPT_MINIGAMES_BIS;
        if (t->type == MA_NPC_KOLODION) return WORLD_SCRIPT_NONE;
        if (t->op == WORLD_OP_USE &&
            (t->use_obj == MA_OBJ_SARA_STAFF || t->use_obj == MA_OBJ_GUTH_STAFF || t->use_obj == MA_OBJ_ZAM_STAFF))
            return WORLD_SCRIPT_MINIGAMES_BIS;
        if (w->minigames_bis && world_minigames_bis_owns_npc(w, t->handle)) {
            uint8_t slot = mbi_slot_of(w->minigames_bis, w, t->handle);
            if (slot != MBI_NO_SLOT) {
                uint8_t r = w->minigames_bis->npcs[slot].role;
                if (r == MBI_ROLE_BA_HEALER && t->op == WORLD_OP_USE) return WORLD_SCRIPT_MINIGAMES_BIS;
                if (r == MBI_ROLE_BA_RUNNER && (t->op == 1 || t->op == WORLD_OP_USE)) return WORLD_SCRIPT_MINIGAMES_BIS;
                if ((r == MBI_ROLE_MA2_BOSS || r == MBI_ROLE_MA1_KOLODION) && t->op == 3) return WORLD_SCRIPT_MINIGAMES_BIS;
            }
        }
    }
    return WORLD_SCRIPT_NONE;
}

__attribute__((cold, noinline)) static void world_minigames_bis_script(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (t->kind == WORLD_TARGET_HELD) {
        if (t->type == MA_OBJ_SYMBOL) {
            (void)world_ma2_activate_symbol(w, agent, -1);
            return;
        }
        if (t->type == MA_OBJ_SARA_STAFF || t->type == MA_OBJ_GUTH_STAFF || t->type == MA_OBJ_ZAM_STAFF) {
            (void)world_ma_charge(w, agent);
            return;
        }
        return;
    }
    if (t->kind == WORLD_TARGET_WORN) {
        if (t->type == MA_OBJ_SARA_STAFF || t->type == MA_OBJ_GUTH_STAFF || t->type == MA_OBJ_ZAM_STAFF)
            (void)world_ma_charge(w, agent);
        return;
    }
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        /* Warriors' Guild */
        if (cid == WG_LOC_ANIMATOR) {
            int tier = wg_find_armour_tier(a, t->op == WORLD_OP_USE ? t->use_obj : OSRS_OBJ_NONE);
            (void)world_wg_animate(w, agent, tier);
            return;
        }
        if ((cid == WG_LOC_DOOR_CYCLOPS_L || cid == WG_LOC_DOOR_CYCLOPS_R) && osrs_world_tile_plane(t->tile) == 2u) {
            struct WorldMinigamesBis* m = mbi_ensure(w);
            if (m->wg.in_room[agent] == 1u) world_wg_leave_cyclops(w, agent);
            else (void)world_wg_enter_cyclops(w, agent, 0);
            return;
        }
        if (cid == WG_LOC_DOOR_BASEMENT) {
            struct WorldMinigamesBis* m = mbi_ensure(w);
            if (m->wg.in_room[agent] == 2u) world_wg_leave_cyclops(w, agent);
            else (void)world_wg_enter_cyclops(w, agent, 1);
            return;
        }
        /* Pest Control */
        if (cid == PC_LOC_GANGPLANK_NOV) { (void)world_pc_board_lander(w, agent, PC_BOAT_NOVICE); return; }
        if (cid == PC_LOC_GANGPLANK_INT) { (void)world_pc_board_lander(w, agent, PC_BOAT_INTERMEDIATE); return; }
        if (cid == PC_LOC_GANGPLANK_VET) { (void)world_pc_board_lander(w, agent, PC_BOAT_VETERAN); return; }
        if (cid == PC_LOC_LADDER_NOV || cid == PC_LOC_LADDER_INT || cid == PC_LOC_LADDER_VET) {
            world_pc_leave_lander(w, agent);
            return;
        }
        if (cid >= PC_LOC_BARRICADE_MIN && cid <= PC_LOC_BARRICADE_MAX && w->minigames_bis && w->minigames_bis->pc.in_game[agent]) {
            MbiPestControl* pc = &w->minigames_bis->pc;
            if (w->tick < pc->barricade_cd[agent]) return;
            if (!w_has_obj(a, PC_OBJ_HAMMER) || osrs_obj_inv_count(&a->inv, PC_OBJ_LOGS) == 0) {
                w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
                return;
            }
            for (uint8_t bi = 0; bi < pc->repaired_barricade_n; bi++) {
                if (pc->repaired_barricade_tile[bi] == t->tile) return; /* Already repaired */
            }
            w_inv_del(w, agent, PC_OBJ_LOGS, 1);
            if (pc->repaired_barricade_n < PC_MAX_REPAIRED_BARRICADES)
                pc->repaired_barricade_tile[pc->repaired_barricade_n++] = t->tile;
            pc->barricade_cd[agent] = w->tick + PC_BARRICADE_CD_TICKS;
            pc->damage[agent] += 5u;
            return;
        }
        /* Mage Arena */
        if (cid == MA_LOC_POOL) {
            struct WorldMinigamesBis* m = mbi_ensure(w);
            if (!m->ma.ma1_done[agent]) return;
            if (a->p.x > 2525) w_teleport(w, agent, osrs_world_pack_tile(MA_CAVERN_X, MA_CAVERN_Y, 0));
            else w_teleport(w, agent, osrs_world_pack_tile(MA_BANK_X, MA_BANK_Y, 0));
            return;
        }
        if (cid == MA_LOC_STATUE_SARA) { (void)world_ma1_claim_god(w, agent, MA_GOD_SARADOMIN); return; }
        if (cid == MA_LOC_STATUE_GUTH) { (void)world_ma1_claim_god(w, agent, MA_GOD_GUTHIX); return; }
        if (cid == MA_LOC_STATUE_ZAM) { (void)world_ma1_claim_god(w, agent, MA_GOD_ZAMORAK); return; }
        /* Barbarian Assault */
        if (cid == BA_LOC_ENTRANCE) { w_teleport(w, agent, osrs_world_pack_tile(BA_LOBBY_X, BA_LOBBY_Y, 0)); return; }
        if (cid == BA_LOC_EXIT_LOBBY) { w_teleport(w, agent, osrs_world_pack_tile(BA_OUTPOST_X, BA_OUTPOST_Y, 0)); return; }
        if ((cid >= BA_LOC_DOOR_01 && cid <= BA_LOC_DOOR_10) || cid == BA_LOC_GAME_ENTER) {
            uint8_t wave = (cid >= BA_LOC_DOOR_01 && cid <= BA_LOC_DOOR_10) ? (uint8_t)(cid - BA_LOC_DOOR_01 + 1u) : 1u;
            uint8_t role = BA_ROLE_ATTACKER;
            (void)world_ba_start(w, &agent, &role, 1u, wave);
            return;
        }
        if (cid == BA_LOC_GAME_EXIT && w->minigames_bis && w->minigames_bis->ba.in_game[agent]) {
            ba_finish(w, w->minigames_bis, 0);
            return;
        }
        if (cid == BA_LOC_DISP_DEF) {
            w_give(w, agent, BA_OBJ_BAIT_TOFU, 2);
            w_give(w, agent, BA_OBJ_BAIT_CRACKERS, 2);
            w_give(w, agent, BA_OBJ_BAIT_WORMS, 2);
            return;
        }
        if (cid == BA_LOC_DISP_HEAL) {
            w_give(w, agent, BA_OBJ_POISON_TOFU, 2);
            w_give(w, agent, BA_OBJ_POISON_WORMS, 2);
            w_give(w, agent, BA_OBJ_POISON_MEAT, 2);
            if (!w_has_obj(a, BA_OBJ_HEALER_VIAL)) w_give(w, agent, BA_OBJ_HEALER_VIAL, 1);
            return;
        }
        if (cid == BA_LOC_DISP_COL) {
            struct WorldMinigamesBis* m = mbi_ensure(w);
            if (m->ba.active && m->ba.wave == 10u) (void)world_ba_omega_step(w, agent, 0);
            else w_give(w, agent, (uint16_t)(BA_OBJ_EGG_GREEN + m->ba.call_col), 2);
            return;
        }
        if (cid == BA_LOC_SPRING) {
            if (!w_has_obj(a, BA_OBJ_HEALER_VIAL)) w_give(w, agent, BA_OBJ_HEALER_VIAL, 1);
            a->p.current[OSRS_SKILL_HITPOINTS] = a->p.base[OSRS_SKILL_HITPOINTS];
            return;
        }
        if (cid == BA_LOC_CRATER_POISON || cid == BA_LOC_CRATER_POISON_BIG) { (void)world_ba_omega_step(w, agent, 1); return; }
        if (cid == BA_LOC_MUSHROOM) { (void)world_ba_omega_step(w, agent, 2); return; }
        if (cid == BA_LOC_CRATER_LAVA || cid == BA_LOC_CRATER_LAVA_BIG) { (void)world_ba_omega_step(w, agent, 3); return; }
        if (cid == BA_LOC_HOPPER) { (void)world_ba_load_hopper(w, agent); return; }
        if (cid == BA_LOC_CANNON) { (void)world_ba_fire_cannon(w, agent); return; }
        return;
    }
    if (t->kind == WORLD_TARGET_NPC) {
        if (t->type == WG_NPC_KAMFREENA || t->type == WG_NPC_LORELAI) {
            world_wg_show_defender(w, agent);
            return;
        }
        if (t->op == WORLD_OP_USE && pc_exchange_npc(t->type)) {
            (void)world_pc_buy(w, agent, pc_elite_upgrade(t->use_obj));
            return;
        }
        if (t->type == PC_NPC_VK_ELITE) {
            if (osrs_obj_inv_count(&a->inv, PC_OBJ_VOID_TOP) > 0 && world_pc_buy(w, agent, PC_SHOP_ELITE_TOP)) return;
            if (osrs_obj_inv_count(&a->inv, PC_OBJ_VOID_ROBE) > 0) (void)world_pc_buy(w, agent, PC_SHOP_ELITE_ROBE);
            return;
        }
        if (t->type >= PC_NPC_VK_SHOP_MIN && t->type <= PC_NPC_VK_SHOP_MAX) {
            static const PcShopItem PC_PRIO[7] = {
                PC_SHOP_VOID_TOP, PC_SHOP_VOID_ROBE, PC_SHOP_VOID_GLOVES,
                PC_SHOP_RANGER_HELM, PC_SHOP_MELEE_HELM, PC_SHOP_MAGE_HELM, PC_SHOP_VOID_MACE,
            };
            static const uint16_t PC_PRIO_OBJ[7] = {
                PC_OBJ_VOID_TOP, PC_OBJ_VOID_ROBE, PC_OBJ_VOID_GLOVES,
                PC_OBJ_VOID_RANGER_HELM, PC_OBJ_VOID_MELEE_HELM, PC_OBJ_VOID_MAGE_HELM, PC_OBJ_VOID_MACE,
            };
            for (int k = 0; k < 7; k++) {
                if (!mbi_owns_obj_anywhere(w, agent, PC_PRIO_OBJ[k]) && world_pc_buy(w, agent, PC_PRIO[k])) return;
            }
            if (world_pc_buy(w, agent, PC_SHOP_ELITE_TOP)) return;
            (void)world_pc_buy(w, agent, PC_SHOP_ELITE_ROBE);
            return;
        }
        if (t->type == BA_NPC_CONNAD) {
            struct WorldMinigamesBis* m = mbi_ensure(w);
            uint8_t best_role = 0;
            for (uint8_t r = 1; r < 4; r++)
                if (m->ba.points[agent][r] > m->ba.points[agent][best_role]) best_role = r;
            if (t->op == 3 || t->op == 4) {
                (void)world_ba_high_gamble(w, agent, best_role);
                return;
            }
            static const BaShopItem BA_PRIO[BA_SHOP_COUNT] = {
                BA_SHOP_FIGHTER_TORSO, BA_SHOP_FIGHTER_HAT, BA_SHOP_RANGER_HAT,
                BA_SHOP_HEALER_HAT, BA_SHOP_RUNNER_HAT, BA_SHOP_PENANCE_SKIRT,
                BA_SHOP_PENANCE_GLOVES, BA_SHOP_RUNNER_BOOTS, BA_SHOP_GRANITE_BODY,
            };
            static const uint16_t BA_PRIO_OBJ[BA_SHOP_COUNT] = {
                BA_OBJ_FIGHTER_TORSO, BA_OBJ_FIGHTER_HAT, BA_OBJ_RANGER_HAT,
                BA_OBJ_HEALER_HAT, BA_OBJ_RUNNER_HAT, BA_OBJ_PENANCE_SKIRT,
                BA_OBJ_PENANCE_GLOVES, BA_OBJ_RUNNER_BOOTS, BA_OBJ_GRANITE_BODY,
            };
            for (int k = 0; k < BA_SHOP_COUNT; k++) {
                if (!mbi_owns_obj_anywhere(w, agent, BA_PRIO_OBJ[k]) && world_ba_buy(w, agent, BA_PRIO[k])) return;
            }
            (void)world_ba_high_gamble(w, agent, best_role);
            return;
        }
        if (t->type == MA_NPC_KOLODION) {
            if (!mbi_ensure(w)->ma.ma2_started[agent]) (void)world_ma2_start(w, agent);
            else (void)world_ma2_imbue_cape(w, agent, (uint8_t)ma_turn_in_god(t->use_obj));
            return;
        }
        if (t->op == WORLD_OP_USE &&
            (t->use_obj == MA_OBJ_SARA_STAFF || t->use_obj == MA_OBJ_GUTH_STAFF || t->use_obj == MA_OBJ_ZAM_STAFF)) {
            (void)world_ma_cast_god_spell(w, agent, t->handle);
            return;
        }
        if (w->minigames_bis && world_minigames_bis_owns_npc(w, t->handle)) {
            uint8_t slot = mbi_slot_of(w->minigames_bis, w, t->handle);
            if (slot != MBI_NO_SLOT) {
                uint8_t r = w->minigames_bis->npcs[slot].role;
                if (r == MBI_ROLE_BA_HEALER && t->op == WORLD_OP_USE) (void)world_ba_poison_healer(w, agent, t->handle, t->use_obj);
                else if (r == MBI_ROLE_BA_RUNNER && t->op == WORLD_OP_USE) (void)world_ba_trap_runner_with_bait(w, agent, t->handle, t->use_obj);
                else if (r == MBI_ROLE_BA_RUNNER) (void)world_ba_trap_runner(w, agent, t->handle);
                else if ((r == MBI_ROLE_MA2_BOSS || r == MBI_ROLE_MA1_KOLODION) && t->op == 3)
                    (void)world_ma_cast_god_spell(w, agent, t->handle);
            }
        }
    }
}

/* Teleport bounds differ from the live arena checks used by ticks and deaths. */
static inline void world_minigames_bis_on_teleport(World* w, uint32_t agent, uint16_t x, uint16_t y, uint8_t plane) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    uint8_t room = m->wg.in_room[agent];
    if ((room == 1 && !(plane == 2 && x >= 2838 && x <= 2876 && y >= 3534 && y <= 3556)) ||
        (room == 2 && !(plane == 0 && x >= 2905 && x <= 2940 && y >= 9957 && y <= 9974))) {
        m->wg.in_room[agent] = 0;
        m->wg.drain_tick[agent] = 0;
    }
    if (m->pc.in_lander[agent] && !(plane == 0 && x >= 2630 && x <= 2670 && y >= 2630 && y <= 2660))
        m->pc.in_lander[agent] = 0;
    if (m->pc.in_game[agent] && !(plane == 0 && x >= 2624 && x <= 2688 && y >= 2560 && y <= 2623)) {
        m->pc.in_game[agent] = 0;
        pc_finish_if_empty(w, m);
    }
    if (m->ma.solo_of[agent] != MBI_NO_SLOT) {
        const MbiMaSolo* so = &m->ma.solo[m->ma.solo_of[agent]];
        if (plane != 0 || (so->is_ma2 ? world_cheb(x, y, MA2_BOSS_POS[so->god][0], MA2_BOSS_POS[so->god][1]) > 40
                                      : x < 3090 || x > 3120 || y < 3920 || y > 3948))
            ma_clear_solo(w, agent);
    }
    if (m->ba.in_game[agent] && !(plane == 0 && x >= 1850 && x <= 1925 && y >= 5360 && y <= 5505)) {
        m->ba.in_game[agent] = 0;
        ba_remove_member(w, m, agent);
    }
}

__attribute__((cold, noinline)) static int world_minigames_bis_on_agent_death(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m) return 0;
    wg_clear_armour(w, agent);
    m->wg.in_room[agent] = 0;
    ma_clear_solo(w, agent);

    /* Safe minigame death in Pest Control ONLY when actually inside the PC island arena */
    if (m->pc.in_game[agent]) {
        if (pc_in_arena(&w->agents[agent])) {
            w->agents[agent].ix.kind = WORLD_TARGET_NONE;
            return world_boss_safe_death_reset(w, agent, PC_LAND_X, PC_LAND_Y, 0);
        }
        m->pc.in_game[agent] = 0;
    }
    /* Safe minigame death in Barbarian Assault ONLY when actually inside the BA arena */
    if (m->ba.in_game[agent]) {
        if (ba_in_arena(&w->agents[agent])) {
            w->agents[agent].ix.kind = WORLD_TARGET_NONE;
            ba_finish(w, m, 0);
            return world_boss_safe_death_reset(w, agent, BA_OUTPOST_X, BA_OUTPOST_Y, 0);
        }
        m->ba.in_game[agent] = 0;
        ba_remove_member(w, m, agent);
    }
    return 0;
}

__attribute__((cold, noinline)) static void world_minigames_bis_tick(World* w) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m) return;
    wg_tick(w, m);
    pc_tick(w, m);
    ma_tick(w, m);
    ba_tick(w, m);
}

__attribute__((cold, noinline)) static void world_minigames_bis_agent_logout(World* w, uint32_t agent) {
    struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m) return;
    wg_clear_armour(w, agent);
    world_wg_leave_cyclops(w, agent);
    m->wg.anim_tier[agent] = 0;
    m->wg.best_def[agent] = 0;
    m->wg.f2_target[agent] = 0;
    m->wg.drain_tick[agent] = 0;
    world_pc_leave_lander(w, agent);
    if (m->pc.in_game[agent]) {
        m->pc.in_game[agent] = 0;
        world_agent_place(w, agent, PC_LAND_X, PC_LAND_Y, 0);
        pc_finish_if_empty(w, m);
    }
    m->pc.damage[agent] = 0;
    m->pc.barricade_cd[agent] = 0;
    m->pc.points[agent] = 0;
    ma_clear_solo(w, agent);
    m->ma.ma1_done[agent] = 0;
    m->ma.ma2_started[agent] = 0;
    m->ma.ma2_done[agent] = 0;
    m->ma.god_spell_mask[agent] = 0;
    m->ma.god_spell_casts[agent][0] = m->ma.god_spell_casts[agent][1] = m->ma.god_spell_casts[agent][2] = 0;
    m->ma.ma2_boss_done[agent] = 0;
    m->ma.ma2_target_god[agent] = 0;
    m->ma.ma2_last_dist[agent] = 0;
    m->ma.charge_until[agent] = 0;
    if (m->ba.in_game[agent]) {
        m->ba.in_game[agent] = 0;
        world_agent_place(w, agent, BA_LOBBY_X, BA_LOBBY_Y, 0);
        ba_remove_member(w, m, agent);
    }
    for (int r = 0; r < 4; r++) m->ba.points[agent][r] = 0;
    m->ba.waves_cleared_mask[agent] = 0;
    m->ba.wave_unlocked[agent] = 0;
    m->ba.wrong_calls[agent] = 0;
    m->ba.queen_kills[agent] = 0;
    m->ba.high_gambles[agent] = 0;
}

__attribute__((cold, noinline)) static uint64_t world_minigames_bis_hash(const World* w, uint64_t h) {
    const struct WorldMinigamesBis* m = w->minigames_bis;
    if (!m) return h;
    return osrs_world_fnv(h, m, sizeof(*m) + m->owned_cap);
}

#endif
