#pragma once

/* Tombs of Amascut instanced raid layer (OSRS Wiki + RuneC v5 reference).
   Lazily allocated on World.toa when an agent enters the Necropolis lobby entrance (loc 46089)
   after completing Beneath Cursed Sands; zero memory and near-zero branch cost for non-raid worlds.
   Supports 1..TOA_MAX_PARTY agents with OSRS raid level (0..500, default 150) & invocation scaling. */

#define TOA_MAX_PARTY 8
#define TOA_MAX_NPCS 48
#define TOA_MAX_HAZARDS 64
#define TOA_LOOT_SLOTS 8
#define TOA_NO_SLOT 0xFFu
#define TOA_SQUARE 64
#define TOA_RNG_BASE 0x70A0u

#define TOA_LOBBY_X 3359
#define TOA_LOBBY_Y 9113

typedef enum {
    TOA_NEXUS = 0,
    TOA_CRONDIS,
    TOA_ZEBAK,
    TOA_SCABARAS,
    TOA_KEPHRI,
    TOA_HET,
    TOA_AKKHA,
    TOA_APMEKEN,
    TOA_BABA,
    TOA_WARDENS,
    TOA_WARDENS_CORE,
    TOA_VAULT,
    TOA_ROOM_COUNT,
} ToaRoomId;

typedef enum {
    TOA_PATH_SCABARAS = 0,
    TOA_PATH_HET,
    TOA_PATH_CRONDIS,
    TOA_PATH_APMEKEN,
    TOA_PATH_COUNT,
    TOA_NO_PATH = 0xFF,
} ToaPath;

/* Invocation indices (bit (index - 1) in WorldToa.invocations). */
enum {
    TOA_INV_TRY_AGAIN = 1,
    TOA_INV_PERSISTENCE = 2,
    TOA_INV_SOFTCORE_RUN = 3,
    TOA_INV_HARDCORE_RUN = 4,
    TOA_INV_WALK_FOR_IT = 5,
    TOA_INV_NEED_SOME_HELP = 9,
    TOA_INV_WALK_THE_PATH = 12,
    TOA_INV_PATHSEEKER = 13,
    TOA_INV_QUIET_PRAYERS = 16,
    TOA_INV_DEADLY_PRAYERS = 17,
    TOA_INV_ON_A_DIET = 18,
    TOA_INV_DEHYDRATION = 19,
    TOA_INV_OVERLY_DRAINING = 20,
    TOA_INV_LIVELY_LARVAE = 21,
    TOA_INV_AERIAL_ASSAULT = 25,
    TOA_INV_UPSET_STOMACH = 29,
    TOA_INV_KEEP_BACK = 31,
    TOA_INV_JUNGLE_JAPES = 36,
    TOA_INV_BOULDERDASH = 38,
    TOA_INV_ANCIENT_HASTE = 39,
    TOA_INV_INSANITY = 44,
};

#define TOA_INV_BIT(idx) (1ull << ((idx) - 1))

/* Verified cache loc IDs present in world-ld4.bin. */
enum {
    TOA_LOC_RETRIEVAL_CHEST = 46078,
    TOA_LOC_LOBBY_ENTRY = 46089,
    TOA_LOC_LOBBY_BOARD = 46068,
    TOA_LOC_EXIT = 45128,
    TOA_LOC_EXIT_CRONDIS = 45453,
    TOA_LOC_EXIT_ZEBAK = 45543,
    TOA_LOC_EXIT_KEPHRI = 45144,
    TOA_LOC_EXIT_AKKHA = 46055,
    TOA_LOC_EXIT_BABA = 45844,
    TOA_LOC_EXIT_WARDENS = 45129,
    TOA_LOC_PATH_BARRIER = 45135,
    TOA_LOC_DOOR_SCABARAS = 46155,
    TOA_LOC_DOOR_APMEKEN = 46158,
    TOA_LOC_DOOR_CRONDIS = 46161,
    TOA_LOC_DOOR_HET = 46164,
    TOA_LOC_CONT_CRONDIS = 45397,
    TOA_LOC_CONT_SCABARAS = 45337,
    TOA_LOC_CONT_HET = 45131,
    TOA_LOC_CONT_APMEKEN = 45500,
    TOA_LOC_CRYS_ZEBAK = 45506,
    TOA_LOC_CRYS_KEPHRI = 45505,
    TOA_LOC_CRYS_AKKHA = 45866,
    TOA_LOC_CRYS_BABA = 45754,
    TOA_LOC_CRYS_WARDENS = 45579,
    TOA_LOC_WATERFALL = 45398,
    TOA_LOC_SCAB_HOLE = 45343,
    TOA_LOC_SCAB_STONE = 45396,
    TOA_LOC_APM_PILLAR = 45494,
    TOA_LOC_APM_HAMMERS = 45497,
    TOA_LOC_APM_POTIONS = 45498,
    TOA_LOC_HET_STATUE = 45468,
    TOA_LOC_VAULT_SARCOPHAGUS = 46220,
    TOA_LOC_VAULT_SEARCH = 44984,
    TOA_LOC_VAULT_CHEST_1 = 46215,
    TOA_LOC_VAULT_CHEST_2 = 46216,
    TOA_LOC_VAULT_CHEST_3 = 46217,
    TOA_LOC_VAULT_CHEST_4 = 46218,
    TOA_LOC_VAULT_CHEST_5 = 46219,
    TOA_LOC_VAULT_CHEST_6 = 44545,
    TOA_LOC_VAULT_CHEST_7 = 44547,
    TOA_LOC_VAULT_CHEST_8 = 29994,
};

/* ToA NPC IDs. */
enum {
    TOA_NPC_OSMUMTEN = 11689,
    TOA_NPC_OSMUMTEN_VAULT = 11693,
    TOA_NPC_HELPFUL_SPIRIT = 11694,
    TOA_NPC_SCARAB = 11697,
    TOA_NPC_OBELISK_PUZ = 11698,
    TOA_NPC_OBELISK_PUZ_LIT = 11699,
    TOA_NPC_PALM = 11700,
    TOA_NPC_CROCODILE = 11705,
    TOA_NPC_SEAL = 11706,
    TOA_NPC_SEAL_WEAK = 11707,
    TOA_NPC_MIRROR = 11708,
    TOA_NPC_BRAWLER = 11709,
    TOA_NPC_THROWER = 11710,
    TOA_NPC_MAGE = 11711,
    TOA_NPC_BRAWLER_L = 11712,
    TOA_NPC_THROWER_L = 11713,
    TOA_NPC_MAGE_L = 11714,
    TOA_NPC_SHAMAN = 11715,
    TOA_NPC_VOLATILE = 11716,
    TOA_NPC_CURSED = 11717,
    TOA_NPC_THRALL = 11718,
    TOA_NPC_KEPHRI = 11719,
    TOA_NPC_KEPHRI_STUNNED = 11720,
    TOA_NPC_KEPHRI_ENRAGED = 11721,
    TOA_NPC_KEPHRI_DEAD = 11722,
    TOA_NPC_SWARM = 11723,
    TOA_NPC_SOLDIER = 11724,
    TOA_NPC_SPITTING = 11725,
    TOA_NPC_ARCANE = 11726,
    TOA_NPC_AGILE = 11727,
    TOA_NPC_EGG_EXPLODE = 11728,
    TOA_NPC_EGG_HATCH = 11729,
    TOA_NPC_ZEBAK = 11730,
    TOA_NPC_TAIL = 11731,
    TOA_NPC_ZEBAK_ENRAGED = 11732,
    TOA_NPC_ZEBAK_DEAD = 11733,
    TOA_NPC_TAIL_DEAD = 11734,
    TOA_NPC_JUG = 11735,
    TOA_NPC_JUG_ROLLING = 11736,
    TOA_NPC_BOULDER_Z = 11737,
    TOA_NPC_ELIDINIS_P1_INACTIVE = 11746,
    TOA_NPC_TUMEKEN_P1_INACTIVE = 11747,
    TOA_NPC_ELIDINIS_P1 = 11748,
    TOA_NPC_TUMEKEN_P1 = 11749,
    TOA_NPC_OBELISK_INACTIVE = 11750,
    TOA_NPC_OBELISK = 11751,
    TOA_NPC_OBELISK_P2 = 11752,
    TOA_NPC_ELIDINIS_MAGE = 11753,
    TOA_NPC_ELIDINIS_RANGE = 11754,
    TOA_NPC_ELIDINIS_EXPOSED = 11755,
    TOA_NPC_TUMEKEN_MAGE = 11756,
    TOA_NPC_TUMEKEN_RANGE = 11757,
    TOA_NPC_TUMEKEN_EXPOSED = 11758,
    TOA_NPC_ELIDINIS_P3_INACTIVE = 11759,
    TOA_NPC_TUMEKEN_P3_INACTIVE = 11760,
    TOA_NPC_ELIDINIS_P3 = 11761,
    TOA_NPC_TUMEKEN_P3 = 11762,
    TOA_NPC_ELIDINIS_CHARGING = 11763,
    TOA_NPC_TUMEKEN_CHARGING = 11764,
    TOA_NPC_CORE_TUMEKEN = 11770,
    TOA_NPC_CORE_ELIDINIS = 11771,
    TOA_NPC_SIPHON = 11772,
    TOA_NPC_SIPHON_RED = 11773,
    TOA_NPC_PHANTOM_ZEBAK = 11774,
    TOA_NPC_PHANTOM_BABA = 11775,
    TOA_NPC_PHANTOM_KEPHRI = 11776,
    TOA_NPC_PHANTOM_AKKHA = 11777,
    TOA_NPC_BABA = 11778,
    TOA_NPC_BABA_COFFIN = 11779,
    TOA_NPC_BABA_DIGGING = 11780,
    TOA_NPC_BABOON_B = 11781,
    TOA_NPC_BOULDER_WEAK = 11783,
    TOA_NPC_RUBBLE = 11784,
    TOA_NPC_RUBBLE_HALF = 11785,
    TOA_NPC_AKKHA_WAITING = 11789,
    TOA_NPC_AKKHA_MELEE = 11790,
    TOA_NPC_AKKHA_RANGE = 11791,
    TOA_NPC_AKKHA_MAGE = 11792,
    TOA_NPC_AKKHA_ENRAGE_SPAWN = 11793,
    TOA_NPC_AKKHA_ENRAGE_INIT = 11794,
    TOA_NPC_AKKHA_ENRAGE = 11795,
    TOA_NPC_SHADOW = 11797,
    TOA_NPC_SHADOW_ENRAGE = 11798,
    TOA_NPC_SCAB_BUTTON = 11695,
    TOA_NPC_SCAB_TABLET = 11696,
};

/* ToA item IDs (supplies, puzzle items, uniques, tertiaries). */
enum {
    TOA_OBJ_CONTAINER = 27295,
    TOA_OBJ_MIRROR = 27296,
    TOA_OBJ_POTION = 27297,
    TOA_OBJ_HAMMER = 2347,
    TOA_OBJ_BRONZE_PICK = 1265,
    TOA_OBJ_NECTAR_4 = 27315,
    TOA_OBJ_NECTAR_3 = 27317,
    TOA_OBJ_NECTAR_2 = 27319,
    TOA_OBJ_NECTAR_1 = 27321,
    TOA_OBJ_SILK_2 = 27323,
    TOA_OBJ_SILK_1 = 27325,
    TOA_OBJ_TEARS_4 = 27327,
    TOA_OBJ_TEARS_3 = 27329,
    TOA_OBJ_TEARS_2 = 27331,
    TOA_OBJ_TEARS_1 = 27333,
    TOA_OBJ_SCARAB_2 = 27335,
    TOA_OBJ_SCARAB_1 = 27337,
    TOA_OBJ_ADRENALINE_2 = 27339,
    TOA_OBJ_ADRENALINE_1 = 27341,
    TOA_OBJ_SALTS_2 = 27343,
    TOA_OBJ_SALTS_1 = 27345,
    TOA_OBJ_AMBROSIA_2 = 27347,
    TOA_OBJ_AMBROSIA_1 = 27349,
    /* Uniques */
    TOA_OBJ_FANG = 26219,
    TOA_OBJ_LIGHTBEARER = 25975,
    TOA_OBJ_WARD = 25985,
    TOA_OBJ_MASORI_MASK = 27226,
    TOA_OBJ_MASORI_BODY = 27229,
    TOA_OBJ_MASORI_CHAPS = 27232,
    TOA_OBJ_SHADOW = 27277,
    /* Tertiaries */
    TOA_OBJ_THREAD = 27279,
    TOA_OBJ_JEWEL_SUN = 27289,
    TOA_OBJ_JEWEL_BREACH = 27283,
    TOA_OBJ_JEWEL_BLACK = 27285,
    TOA_OBJ_LILY = 27272,
};

enum {
    TOA_ROOM_ENTERED = 1u << 0,
    TOA_ROOM_STARTED = 1u << 1,
    TOA_ROOM_COMPLETE = 1u << 2,
};

enum {
    TOA_HAZ_NONE = 0,
    TOA_HAZ_STRIKE = 1,
    TOA_HAZ_POOL = 2,
};

typedef struct {
    uint8_t mx, my, plane, path, boss;
    int8_t land_x0, land_x1, land_y0, land_y1;
} ToaRoomGeom;

static const ToaRoomGeom TOA_ROOMS[TOA_ROOM_COUNT] = {
    [TOA_NEXUS]        = {55, 80, 0, TOA_NO_PATH,      0, 30, 30, 41, 41},
    [TOA_CRONDIS]      = {61, 82, 0, TOA_PATH_CRONDIS, 0, 49, 50, 31, 33},
    [TOA_ZEBAK]        = {61, 84, 0, TOA_PATH_CRONDIS, 1, 53, 55, 31, 33},
    [TOA_SCABARAS]     = {55, 82, 0, TOA_PATH_SCABARAS,0,  2,  3, 31, 33},
    [TOA_KEPHRI]       = {55, 84, 0, TOA_PATH_SCABARAS,1, 14, 15, 31, 33},
    [TOA_HET]          = {57, 82, 0, TOA_PATH_HET,     0, 49, 50, 31, 33},
    [TOA_AKKHA]        = {57, 84, 1, TOA_PATH_HET,     1, 48, 50, 30, 32},
    [TOA_APMEKEN]      = {59, 82, 0, TOA_PATH_APMEKEN, 0, 16, 17, 31, 33},
    [TOA_BABA]         = {59, 84, 0, TOA_PATH_APMEKEN, 1, 15, 17, 31, 33},
    [TOA_WARDENS]      = {59, 80, 1, TOA_NO_PATH,      1, 31, 33, 56, 57},
    [TOA_WARDENS_CORE] = {61, 80, 1, TOA_NO_PATH,      1, 31, 33, 41, 42},
    [TOA_VAULT]        = {57, 80, 0, TOA_NO_PATH,      0, 31, 33, 49, 50},
};

typedef struct {
    uint32_t door, continue_loc, crystal;
    uint8_t challenge, boss;
    int8_t crystal_x, crystal_y, osmumten_x, osmumten_y;
} ToaPathDef;

static const ToaPathDef TOA_PATHS[TOA_PATH_COUNT] = {
    [TOA_PATH_SCABARAS] = {TOA_LOC_DOOR_SCABARAS, TOA_LOC_CONT_SCABARAS, TOA_LOC_CRYS_KEPHRI, TOA_SCABARAS, TOA_KEPHRI, 25, 32, 38, 32},
    [TOA_PATH_HET]      = {TOA_LOC_DOOR_HET,      TOA_LOC_CONT_HET,      TOA_LOC_CRYS_AKKHA,  TOA_HET,      TOA_AKKHA,  41, 32, 25, 31},
    [TOA_PATH_CRONDIS]  = {TOA_LOC_DOOR_CRONDIS,  TOA_LOC_CONT_CRONDIS,  TOA_LOC_CRYS_ZEBAK,  TOA_CRONDIS,  TOA_ZEBAK,  37, 32, 24, 32},
    [TOA_PATH_APMEKEN]  = {TOA_LOC_DOOR_APMEKEN,  TOA_LOC_CONT_APMEKEN,  TOA_LOC_CRYS_BABA,   TOA_APMEKEN,  TOA_BABA,   24, 32, 41, 32},
};

/* Base OSRS monster stats from osrs-dps-calc / RuneC v5. */
typedef struct {
    int16_t hp, att, str, def, mag, rng;
    int16_t att_melee, att_ranged, att_magic;
    int16_t def_stab, def_slash, def_crush, def_ranged, def_magic;
    uint8_t size;
} ToaStats;

static const ToaStats TOA_STAT_CROC       = { 30, 150,  60, 100,  30,   1,   0,   0,   0, 150, 350, 350, 150,   5, 2};
static const ToaStats TOA_STAT_ZEBAK      = {580, 250, 140,  70, 100, 120, 160, 220, 215, 160, 160, 260, 110, 200, 9};
static const ToaStats TOA_STAT_SCARAB     = { 12,  20,  32,  28,   1,  50,   0, 150,   0,   0,   0,   0,   0,   0, 1};
static const ToaStats TOA_STAT_KEPHRI     = {150,   1,   1,  80, 125,   1,   0,   0, 125,  60, 300, 100, 300, 200, 5};
static const ToaStats TOA_STAT_SWARM      = { 10,   1,   1,   1,   1,   1,   0,   0,   0,-100,-100,-100,-100,-100, 1};
static const ToaStats TOA_STAT_EGG        = { 35,   1,   1,   1,   1,   1,   0,   0,   0,-100,-100,-100,-100,-100, 1};
static const ToaStats TOA_STAT_AGILE      = { 30,  60,  20,   5,  30,  40,   0, 150, 150,   0,   0,   0,   0,   0, 1};
static const ToaStats TOA_STAT_SPITTING   = { 40,   1,  80,  80, 100,  95,   0, 350, 250,  15, 250,  30, 125, 250, 3};
static const ToaStats TOA_STAT_SOLDIER    = { 40,  75,  80,  80, 100,  95, 100, 350, 250,  15, 250,  30, 250, -15, 3};
static const ToaStats TOA_STAT_ARCANE     = { 40,  75,  80,  80, 100,  95,   0, 350, 250,  15, 250,  30,  50,  75, 3};
static const ToaStats TOA_STAT_BABA       = {380, 150, 160,  80, 100,   1,   0,   0,   0,  80, 160, 240, 200, 280, 5};
static const ToaStats TOA_STAT_BABOON_B   = { 10,   1,   1,  50,  50,  80,   0,  80,   0,  10,  50,  50,  50,  50, 1};
static const ToaStats TOA_STAT_BOULDER_W  = { 25,   1,   1,   1,   1,   1,   0,   0,   0,-100,-100,-100,-100,-100, 3};
static const ToaStats TOA_STAT_SEAL       = {130,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0, 3};
static const ToaStats TOA_STAT_AKKHA      = {400, 100, 140,  80, 100, 100, 115, 115, 115,  60, 120, 120,  60,  10, 3};
static const ToaStats TOA_STAT_SHADOW     = { 70, 100, 140,  30, 100, 100, 115, 115, 115,  60, 120, 120,  60,  10, 3};
static const ToaStats TOA_STAT_OBELISK    = {260, 200, 150, 100, 100, 100,   0,   0,   0,  70,  70,  70,  20,  50, 3};
static const ToaStats TOA_STAT_WARDEN_P2  = {140, 300, 150, 100, 190, 190,   0, 225, 225,  70,  70,  70,  70, -30, 5};
static const ToaStats TOA_STAT_CORE       = {1000,  1,   1,   1,   1,   1,   0,   0,   0,-100,-100,-100,-100,-100, 3};
static const ToaStats TOA_STAT_WARDEN_P3  = {880, 150, 150, 150, 150, 150,   0, 300, 230,  40,  40,  20,  20,  20, 5};
static const ToaStats TOA_STAT_SIPHON     = {  1,   1,   1,   1,   1,   1,   0,   0,   0,-100,-100,-100,-100,-100, 1};

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id, max_hp;
    uint8_t room, role, aux, attackable, untargetable, force_max, last_hit_style, scaled, active;
    OsrsNpcCombat combat;
} WorldToaNpc;

typedef struct {
    uint8_t kind, radius, room;
    int16_t x, y;
    uint8_t plane;
    uint32_t land_tick, expire_tick;
    uint16_t min_dmg, max_dmg;
} ToaHazard;

typedef struct {
    uint16_t agent;
    uint8_t ghost, spirit_claims, looted, loot_n, received_unique, pad;
    int32_t points;
    uint16_t water_carried;
    uint8_t mining_seal;
    uint32_t mining_next;
    uint32_t salts_until, salts_next;
    uint32_t adrenaline_until;
    uint32_t silk_until, silk_next;
    uint32_t scarab_until, scarab_next;
    uint32_t cross_at, cross2_at;
    int16_t cross_x, cross_y, cross2_x, cross2_y;
    uint32_t spear_safe_until, beam_safe_until;
    uint8_t venom_ticks;
    uint16_t loot_obj[TOA_LOOT_SLOTS];
    uint32_t loot_qty[TOA_LOOT_SLOTS];
} ToaMember;

/* ---- Room States ---- */

typedef struct {
    int32_t water, water_goal;
    uint8_t stage;
    uint32_t start_tick, next_orbs, next_wave;
    uint32_t source_full_at[4];
    uint32_t container_back_at[2];
    struct { uint8_t lane, north, mask; uint32_t orb_tick; } ends[2][4];
    struct { uint8_t slot, wall, step, active; uint32_t next_move, next_bite; } crocs[8];
} ToaCrondisState;

typedef struct {
    uint32_t next_attack, lob_land, hop_tick, tail_tick, roar_tick, dead_at;
    uint32_t wave_tick[3];
    uint8_t basics_left, boulder_next, poison_lobs, boulder_lobs, enraged, lob_boulders, waves_north;
    uint8_t land_n, jug_n, boulder_n, hop_n, blood_active;
    int8_t land_x[24], land_y[24];
    int8_t jug_x[10], jug_y[10];
    int8_t boulder_x[3], boulder_y[3];
    int8_t hop_x[64], hop_y[64];
    uint32_t blood_land_tick;
    int8_t blood_x, blood_y;
    struct { int8_t x, y; uint8_t live; } pools[96];
    struct { uint8_t slot; int8_t dx, dy; uint8_t active; } jugs[16];
    uint8_t boulder_slots[4];
    struct { uint8_t active, north; int8_t y, gap_x, gap_w; } waves[3];
    uint32_t hit_tick[TOA_MAX_PARTY];
    uint16_t hit_damage[TOA_MAX_PARTY];
} ToaZebakState;

typedef struct {
    uint8_t kind, done, lit, target, sum;
    uint32_t counted;
    int8_t seq[5], shown, progress;
    uint32_t show_at;
    int8_t order[5], next_ob;
    uint8_t ob_slots[6];
    uint32_t flash_until[6], next_rocks;
} ToaScabPad;

typedef struct {
    ToaScabPad pads[4];
    int8_t memory[2][9];
    uint16_t matched;
    int8_t open[2];
    uint32_t answer_at, complete_at, start_tick, next_scarabs;
    uint8_t scarab_slots[8];
    uint32_t scarab_attack[8];
} ToaScabarasState;

typedef struct {
    uint8_t phase, breaks, radials_left, next_is_eggs, egg_layout, swarms_out, swarm_point, arcane_rings, arcane_post;
    int32_t pool, body, heals;
    uint32_t start_tick, next_cast, release_at, strike_at, line_at, land_at, eggs_land_at, stun_end, next_swarm, next_bomber, dead_at;
    uint32_t spit_attack, soldier_attack, soldier_heal, arcane_ring;
    uint8_t spitting_slot, soldier_slot, arcane_slot;
    uint8_t line_n, dung_n;
    int8_t line_x[16], line_y[16];
    int8_t dung_x[96], dung_y[96];
    struct { uint8_t slot, active; uint32_t rose; } swarms[16];
    struct { uint8_t slot, hatch, active; uint32_t landed; } eggs[12];
    struct { uint8_t slot, active; uint32_t next_attack; } agile[12];
    struct { uint32_t land; int8_t x, y; uint8_t radius, kind; } blasts[24];
} ToaKephriState;

typedef struct {
    uint32_t start_tick, last_wave, next_sight, sight_due;
    uint8_t waves_out, sight, fixed;
    struct { uint8_t slot, kind, large, wave, active; int8_t last_x, last_y; uint32_t next_attack, fuse_at; } baboons[32];
    struct { int8_t x, y; uint32_t until; } venom[48];
} ToaApmekenState;

typedef struct {
    uint32_t start_tick, next_turn, leap_at, scream_at, up_at, next_volley, boulders_at, rocks_land, shock_land, throw_land, next_summon, next_whack, dead_at;
    int8_t turn_index, weak_lane, rock_x, rock_y, rubble_x[2], rubble_y[2], shock_x, shock_y, goer_coffin;
    uint8_t under, digs, digging, volleys, shock_large, summoning, goer_chosen, goer_slot;
    uint8_t whacks[8];
    uint32_t opens_at[8], fire_at[8];
    uint32_t knock_hit[TOA_MAX_PARTY], slip_at[TOA_MAX_PARTY];
    struct { uint8_t slot, active; int8_t x, y; } rubble[8];
    struct { uint8_t active, weak, weak_slot, lane, struck; int8_t x; uint32_t gone; } boulders[20];
    struct { uint8_t slot, active, throws; uint32_t next_throw; } baboons[8];
    struct { int8_t x, y; uint8_t live; uint32_t stepped_at; } peels[16];
    struct { uint32_t land; int8_t x, y; } skulls[24];
} ToaBabaState;

typedef struct {
    uint32_t rise, next_beam, struck_at, reseal_at, next_orbs, dead_at;
    struct { uint8_t slot, rot, active; int8_t x, y; } mirrors[3];
    struct { uint8_t active; int8_t x, y, dir; uint32_t gone; } orbs[16];
} ToaHetState;

typedef struct {
    uint8_t phase, style, swings, next_memory, thresholds, shadows_up, spent, told_immune, slam_quadrants;
    uint8_t glow_n, waves, wave_quadrant_hits, final_hits;
    int8_t killable, open, corner;
    int8_t glows[6];
    int32_t max_hp, charge;
    uint32_t next_swing, shadows_at, charge_hold, slam_at, memory_cast, next_wave, back_at, wave_hit_at;
    uint32_t trail_from, trail_until, final_at, next_unstable, dead_at;
    uint8_t shadow_slots[4];
    struct { uint8_t active, unstable, strike; int8_t x, y, dx, dy; uint32_t gone; } orbs[48];
} ToaAkkhaState;

typedef struct {
    uint8_t phase, survivor, since_special, magic_form, divine_type, skulls_out, core_slot;
    uint8_t shot_next[2];
    int8_t core_x, core_y, entomb_x, entomb_y;
    int32_t charge[2], gained[2], health, health_max, shield_max;
    uint32_t start_tick, next_orb, break_at, wake, next_attack, kneel_at, back_at, stand_at;
    uint32_t divine_at, entomb_at, obelisk_open, skulls_until, next_skull, end_at;
    uint32_t rest_until[2], pyramids_at[2], pyramids_end[2], shot_at[2];
    struct { uint8_t active; int8_t side, step, dz, x, y; } orbs[24];
    struct { uint32_t land; int8_t x, y; } skulls[12];
} ToaWardensState;

typedef struct {
    uint8_t phase, elidinis, slam_kind, landing_kind, charges, siphon_n, phantom_n, zebak_magic, akkha_step, bolt_tick, bolt_n;
    int8_t row;
    int32_t pool;
    uint32_t start_tick, next_slam, slam_land, charge_at, siphons_at, siphons_until, reversed_at;
    uint32_t enraged_at, next_row, next_bolts, dead_at, vault_crystal_src;
    struct { uint8_t slot, red, active; } siphons[7];
    uint8_t phantom_slots[2];
    uint32_t phantom_next[2], phantom_hit[2];
    int32_t phantom_damage[2];
    int8_t phantom_tile[2][2];
    struct { int8_t x, y; } bolts[24];
} ToaCoreState;

typedef struct WorldToa {
    uint8_t in_raid, started, current_room, paths_done, party_n, loot_rolled, purple_winner;
    int16_t raid_level;
    uint64_t invocations;
    int8_t attempts_left;
    uint8_t path_level[TOA_PATH_COUNT];
    uint8_t room_flags[TOA_ROOM_COUNT];
    uint32_t room_started_tick[TOA_ROOM_COUNT];
    uint32_t room_ticks_total, timer_start, rng_seq, respawn_tick, travel_tick;
    int16_t travel_x, travel_y;
    uint8_t travel_plane, travel_room;
    WorldBossLocTrack loc_track;
    uint32_t nexus_wardens_crys_src;
    ToaMember party[TOA_MAX_PARTY];
    WorldToaNpc npcs[TOA_MAX_NPCS];
    ToaHazard hazards[TOA_MAX_HAZARDS];
    WorldBossTileBlocks blocks;
    ToaCrondisState crondis;
    ToaZebakState zebak;
    ToaScabarasState scabaras;
    ToaKephriState kephri;
    ToaApmekenState apmeken;
    ToaBabaState baba;
    ToaHetState het;
    ToaAkkhaState akkha;
    ToaWardensState wardens;
    ToaCoreState core;
    uint32_t owned_cap;
    uint8_t owned_map[];
} WorldToa;

static inline WorldToa* toa_alloc(World* w) {
    uint32_t oc = w->owned_cap ? w->owned_cap : WORLD_OWNED_NPCS;
    WorldToa* t = (WorldToa*)calloc(1, sizeof(WorldToa) + oc);
    if (!t) world_abort("toa_alloc: out of memory");
    t->owned_cap = oc;
    memset(t->owned_map, TOA_NO_SLOT, oc);
    return t;
}

/* ---- Utility & Scaling Helpers ---- */

static inline int toa_clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int toa_sign(int v) { return v > 0 ? 1 : v < 0 ? -1 : 0; }
static inline int toa_room_x(int room, int lx) { return TOA_ROOMS[room].mx * TOA_SQUARE + lx; }
static inline int toa_room_y(int room, int ly) { return TOA_ROOMS[room].my * TOA_SQUARE + ly; }
static inline int toa_lx(int room, int x) { return x - TOA_ROOMS[room].mx * TOA_SQUARE; }
static inline int toa_ly(int room, int y) { return y - TOA_ROOMS[room].my * TOA_SQUARE; }

static inline int toa_room_at(int x, int y, uint32_t plane) {
    int mx = x >> 6, my = y >> 6;
    for (int r = 0; r < TOA_ROOM_COUNT; r++)
        if (TOA_ROOMS[r].mx == mx && TOA_ROOMS[r].my == my && TOA_ROOMS[r].plane == plane) return r;
    return -1;
}

static inline int toa_rand(World* w, int bound) {
    if (bound <= 1) return 0;
    uint64_t r = world_rng(w->seed, w->tick, ++w->toa->rng_seq, TOA_RNG_BASE);
    return (int)world_rng_below(r, (uint64_t)bound);
}

static inline int toa_inv(const WorldToa* t, int idx) {
    return t && idx >= 1 && idx <= 64 && ((t->invocations >> (idx - 1)) & 1ull);
}

static inline int toa_member_idx(const WorldToa* t, uint32_t agent) {
    for (int i = 0; i < t->party_n; i++)
        if (t->party[i].agent == agent) return i;
    return -1;
}

static inline int world_toa_has_agent(const World* w, uint32_t agent) {
    return w->toa && toa_member_idx(w->toa, agent) >= 0;
}

static inline int world_toa_owns_npc(const World* w, uint32_t i) {
    if (!w->toa || i < w->s->npc_spawn_count || i >= w->npc_count) return 0;
    uint32_t k = i - w->s->npc_spawn_count;
    return k < w->toa->owned_cap && w->toa->owned_map[k] != TOA_NO_SLOT;
}

static inline WorldToaNpc* toa_npc_of(World* w, uint32_t i) {
    uint8_t slot = w->toa->owned_map[i - w->s->npc_spawn_count];
    return slot == TOA_NO_SLOT ? NULL : &w->toa->npcs[slot];
}

static inline const WorldToaNpc* toa_npc_of_c(const World* w, uint32_t i) {
    uint8_t slot = w->toa->owned_map[i - w->s->npc_spawn_count];
    return slot == TOA_NO_SLOT ? NULL : &w->toa->npcs[slot];
}

static inline int toa_path_level(const WorldToa* t, int room) {
    uint8_t p = TOA_ROOMS[room].path;
    return p != TOA_NO_PATH ? t->path_level[p] : 0;
}

static inline int toa_raid_factor(const WorldToa* t) {
    return 1000 + (t->raid_level / 5) * 20;
}

static inline int toa_path_factor(const WorldToa* t, int room) {
    int lv = toa_path_level(t, room);
    return lv > 0 ? 1080 + (lv - 1) * 50 : 1000;
}

static inline int toa_party_hp_factor(const WorldToa* t) {
    static const int16_t F[8] = {1000, 1900, 2800, 3400, 4000, 4600, 5200, 5800};
    return F[toa_clamp(t->party_n - 1, 0, 7)];
}

static inline int toa_damage_factor(const WorldToa* t, int room) {
    int rf = toa_raid_factor(t);
    if (rf > 2500) rf = 2500;
    return rf * toa_path_factor(t, room) / 1000;
}

static inline int toa_scaled_dmg(const WorldToa* t, int room, int base) {
    int v = base * toa_damage_factor(t, room) / 1000;
    return v > 1 ? v : 1;
}

static inline int toa_hitpoints(const WorldToa* t, int room, int base, int scale_party) {
    int64_t hp = (int64_t)base * toa_raid_factor(t) / 1000 * toa_path_factor(t, room) / 1000;
    if (scale_party) hp = hp * toa_party_hp_factor(t) / 1000;
    if (hp > 300) hp = (hp + 5) / 10 * 10;
    else if (hp >= 100) hp = (hp + 2) / 5 * 5;
    return hp > 0 ? (int)hp : 1;
}

static inline int toa_scaled_level(int level, int factor) {
    if (level <= 1) return level;
    int v = (level + 9) * factor / 1000 - 9;
    return v > 1 ? v : 1;
}

static inline int toa_tile_walkable(const World* w, int x, int y, uint32_t plane) {
    return !(world_flags(w, (uint32_t)x, (uint32_t)y, plane) & OSRS_WORLD_FLOOR_BLOCKED);
}

static inline void toa_add_points(WorldToa* t, uint32_t agent, int32_t pts) {
    if (pts <= 0) return;
    int m = toa_member_idx(t, agent);
    if (m >= 0) t->party[m].points += pts;
}

/* Default RL 150 invocation set matching RuneC v5 verified config. */
static inline uint64_t toa_default_invocations(void) {
    return TOA_INV_BIT(TOA_INV_PERSISTENCE) | TOA_INV_BIT(TOA_INV_WALK_FOR_IT) |
           TOA_INV_BIT(TOA_INV_NEED_SOME_HELP) | TOA_INV_BIT(TOA_INV_PATHSEEKER) |
           TOA_INV_BIT(TOA_INV_DEADLY_PRAYERS) | TOA_INV_BIT(TOA_INV_OVERLY_DRAINING) |
           TOA_INV_BIT(TOA_INV_LIVELY_LARVAE) | TOA_INV_BIT(TOA_INV_AERIAL_ASSAULT) |
           TOA_INV_BIT(TOA_INV_UPSET_STOMACH) | TOA_INV_BIT(TOA_INV_KEEP_BACK) |
           TOA_INV_BIT(TOA_INV_JUNGLE_JAPES) | TOA_INV_BIT(TOA_INV_BOULDERDASH) |
           TOA_INV_BIT(TOA_INV_ANCIENT_HASTE);
}

static inline int toa_attempts_for(uint64_t invs) {
    if (invs & TOA_INV_BIT(TOA_INV_HARDCORE_RUN)) return 0;
    if (invs & TOA_INV_BIT(TOA_INV_SOFTCORE_RUN)) return 2;
    if (invs & TOA_INV_BIT(TOA_INV_PERSISTENCE)) return 5;
    if (invs & TOA_INV_BIT(TOA_INV_TRY_AGAIN)) return 10;
    return -1;
}

/* ---- ToA NPC Stats, Defence Floors, Spawning & Despawn ---- */

static inline int toa_is_kephri_overlord(uint16_t npc_id) {
    return npc_id == TOA_NPC_SOLDIER || npc_id == TOA_NPC_SPITTING || npc_id == TOA_NPC_ARCANE;
}

static inline void toa_apply_stats(const WorldToa* t, int room, const ToaStats* base, int scaled, int scale_party, WorldToaNpc* out) {
    int rf = scaled ? toa_raid_factor(t) : 1000;
    int hp = scaled ? toa_hitpoints(t, room, base->hp, scale_party) : base->hp;
    out->max_hp = (uint16_t)hp;
    out->scaled = (uint8_t)(scaled != 0);
    /* Keep base def_level unmutated so flat drains (BGS/Bone dagger) work accurately;
       raid-level defence scaling applies to the defence roll via world_toa_def_roll_scale. */
    out->combat = (OsrsNpcCombat){
        .att_level = (int16_t)toa_scaled_level(base->att, rf),
        .str_level = (int16_t)toa_scaled_level(base->str, rf),
        .def_level = base->def,
        .magic_level = (int16_t)toa_scaled_level(base->mag, rf),
        .ranged_level = (int16_t)toa_scaled_level(base->rng, rf),
        .att_bonus_melee = base->att_melee,
        .att_bonus_magic = base->att_magic,
        .att_bonus_ranged = base->att_ranged,
        .def_stab = base->def_stab,
        .def_slash = base->def_slash,
        .def_crush = base->def_crush,
        .def_magic = base->def_magic,
        .def_light = base->def_ranged,
        .def_standard = base->def_ranged,
        .def_heavy = base->def_ranged,
        .weak_element = 0xFF,
    };
}

/** Returns the OSRS ToA defence-roll multiplier numerator over 250 (250 + raid_level for scaled
    ToA NPCs; 250 for unscaled NPCs and Kephri Overlords: Soldier, Spitting, Arcane). */
static inline int world_toa_def_roll_scale(const World* w, uint32_t i) {
    if (!w->toa || !world_toa_owns_npc(w, i)) return 250;
    const WorldToaNpc* tn = toa_npc_of_c(w, i);
    if (!tn || !tn->active || !tn->scaled || toa_is_kephri_overlord(tn->npc_id)) return 250;
    return 250 + (w->toa->raid_level > 0 ? w->toa->raid_level : 0);
}

/** Returns the OSRS ToA boss defence-drain floor (Zebak 50, Kephri 60, Ba-Ba 60, Akkha 70,
    Obelisk 60, Wardens P3 120; 0 for other NPCs). */
static inline int world_toa_def_floor(const World* w, uint32_t i) {
    if (!w->toa || !world_toa_owns_npc(w, i)) return 0;
    const WorldToaNpc* tn = toa_npc_of_c(w, i);
    if (!tn || !tn->active) return 0;
    if (tn->room == TOA_ZEBAK && tn->role == 1) return 50;
    if (tn->room == TOA_KEPHRI && tn->role == 1) return 60;
    if (tn->room == TOA_BABA && tn->role == 1) return 60;
    if (tn->room == TOA_AKKHA && tn->role == 1) return 70;
    if (tn->room == TOA_WARDENS && tn->role == 3) return 60;
    if (tn->room == TOA_WARDENS_CORE && tn->role == 1) return 120;
    return 0;
}

static inline void world_toa_clamp_def_drain(World* w, uint32_t i) {
    int floor = world_toa_def_floor(w, i);
    if (floor <= 0) return;
    const WorldToaNpc* tn = toa_npc_of_c(w, i);
    int max_drain = tn->combat.def_level > floor ? tn->combat.def_level - floor : 0;
    if (w->combat.npc[i].def_drain > (uint16_t)max_drain)
        w->combat.npc[i].def_drain = (uint16_t)max_drain;
}

static inline uint8_t toa_spawn_npc(World* w, int room, uint8_t role, uint16_t npc_id, int x, int y,
                                    const ToaStats* stats, int attackable, int scaled, int scale_party) {
    WorldToa* t = w->toa;
    int slot = -1;
    for (int s = 0; s < TOA_MAX_NPCS; s++) if (!t->npcs[s].active) { slot = s; break; }
    if (slot < 0) world_abort("toa_spawn_npc: toa npc slots full");

    WorldToaNpc* tn = &t->npcs[slot];
    memset(tn, 0, sizeof(*tn));
    tn->npc_id = npc_id;
    tn->room = (uint8_t)room;
    tn->role = role;
    tn->attackable = (uint8_t)attackable;
    tn->active = 1;
    uint8_t sz = stats ? stats->size : 1;
    if (stats) toa_apply_stats(t, room, stats, scaled, scale_party, tn);
    else tn->max_hp = 1;

    uint32_t i = world_boss_spawn_npc(w, t->party[0].agent, WBOSS_TOA, npc_id, x, y,
                                      TOA_ROOMS[room].plane, sz, tn->max_hp, 0);
    tn->world_idx = i;
    t->owned_map[i - w->s->npc_spawn_count] = (uint8_t)slot;
    return (uint8_t)slot;
}

static inline void toa_despawn_slot(World* w, uint8_t slot) {
    WorldToa* t = w->toa;
    if (slot >= TOA_MAX_NPCS || !t->npcs[slot].active) return;
    WorldToaNpc* tn = &t->npcs[slot];
    uint32_t i = tn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    world_boss_despawn_npc(w, i, 0);
    t->owned_map[k] = TOA_NO_SLOT;
    tn->active = 0;
}

static inline void toa_despawn_room_npcs(World* w, int room) {
    WorldToa* t = w->toa;
    for (int s = 0; s < TOA_MAX_NPCS; s++)
        if (t->npcs[s].active && (room < 0 || t->npcs[s].room == room)) toa_despawn_slot(w, (uint8_t)s);
}

static inline WorldToaNpc* toa_find_npc(World* w, int room, uint8_t role) {
    WorldToa* t = w->toa;
    for (int s = 0; s < TOA_MAX_NPCS; s++)
        if (t->npcs[s].active && t->npcs[s].room == room && t->npcs[s].role == role) return &t->npcs[s];
    return NULL;
}

static inline void toa_npc_set_form(World* w, WorldToaNpc* tn, uint16_t npc_id) {
    if (!tn || !tn->active) return;
    tn->npc_id = npc_id;
    w->npc_type[tn->world_idx] = npc_id;
}

static inline void toa_stop_attackers_of(World* w, uint32_t npc_idx) {
    for (uint32_t a = 0; a < w->agent_count; a++)
        if (w->agents[a].ix.kind == WORLD_TARGET_NPC && w->agents[a].ix.handle == npc_idx)
            w->agents[a].ix.kind = WORLD_TARGET_NONE;
}

static inline uint32_t toa_nearest_member(const World* w, int room, int x, int y, int size, int* out_dist) {
    const WorldToa* t = w->toa;
    uint32_t best = WORLD_NO_AGENT;
    int best_d = 1 << 20;
    for (int m = 0; m < t->party_n; m++) {
        if (t->party[m].ghost) continue;
        uint32_t ag = t->party[m].agent;
        const WorldAgent* a = &w->agents[ag];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) continue;
        if (toa_room_at(a->p.x, a->p.y, a->plane) != room) continue;
        int d = encounter_rect_distance(x, y, size, a->p.x, a->p.y, 1);
        if (d < best_d) best_d = d, best = ag;
    }
    if (out_dist) *out_dist = best_d;
    return best;
}

/* ---- Damage, Deadly Prayers, Quiet Prayers, Hazards ---- */

static inline void toa_deadly_prayers(World* w, uint32_t agent, int damage) {
    if (damage < 5 || !toa_inv(w->toa, TOA_INV_DEADLY_PRAYERS)) return;
    WorldPlayer* p = &w->agents[agent].p;
    int drain = damage / 5;
    p->current[OSRS_SKILL_PRAYER] = (int16_t)(p->current[OSRS_SKILL_PRAYER] > drain ? p->current[OSRS_SKILL_PRAYER] - drain : 0);
}

static inline void toa_hit_agent_direct(World* w, uint32_t agent, int dmg) {
    if (dmg <= 0) return;
    int dealt = world_boss_damage_agent(w, agent, dmg, WORLD_NONE32, 1);
    if (dealt > 0) toa_deadly_prayers(w, agent, dealt);
}

static inline void toa_npc_attack_agent(World* w, WorldToaNpc* tn, uint32_t agent, int style, int max_hit, uint32_t delay, int protected_pct) {
    WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE) return;
    int att_lv = style == ATTACK_STYLE_RANGED ? tn->combat.ranged_level : style == ATTACK_STYLE_MAGIC ? tn->combat.magic_level : tn->combat.att_level;
    int att_b = style == ATTACK_STYLE_RANGED ? tn->combat.att_bonus_ranged : style == ATTACK_STYLE_MAGIC ? tn->combat.att_bonus_magic : tn->combat.att_bonus_melee;
    int pct = protected_pct;
    if (toa_inv(w->toa, TOA_INV_QUIET_PRAYERS)) pct += 10;
    if (pct > 100) pct = 100;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | tn->world_idx, TOA_RNG_BASE + agent);
    int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lv, att_b, (AttackStyle)style, 0, max_hit, pct, &st);
    uint32_t land = w->tick + (delay ? delay : 1u);
    uint8_t atk_cue = world_style_cue(style);
    world_npc_hit_in_cue(a, tn->world_idx, land, dmg, style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | tn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
}

static inline void toa_add_hazard(WorldToa* t, uint8_t kind, uint8_t room, int x, int y, uint8_t plane,
                                  uint8_t radius, uint32_t land, uint32_t expire, uint16_t min_d, uint16_t max_d) {
    for (int i = 0; i < TOA_MAX_HAZARDS; i++) {
        if (t->hazards[i].kind) continue;
        t->hazards[i] = (ToaHazard){.kind = kind, .radius = radius, .room = room, .x = (int16_t)x, .y = (int16_t)y,
                                    .plane = plane, .land_tick = land, .expire_tick = expire, .min_dmg = min_d, .max_dmg = max_d};
        return;
    }
}

static inline void toa_tick_hazards(World* w) {
    WorldToa* t = w->toa;
    for (int i = 0; i < TOA_MAX_HAZARDS; i++) {
        ToaHazard* h = &t->hazards[i];
        if (!h->kind) continue;
        int live = w->tick >= h->land_tick && (h->kind == TOA_HAZ_STRIKE ? w->tick == h->land_tick : w->tick <= h->expire_tick);
        if (live) {
            for (int m = 0; m < t->party_n; m++) {
                if (t->party[m].ghost) continue;
                uint32_t ag = t->party[m].agent;
                WorldAgent* a = &w->agents[ag];
                if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != h->plane) continue;
                int dx = abs((int)a->p.x - (int)h->x), dy = abs((int)a->p.y - (int)h->y);
                if (dx <= h->radius && dy <= h->radius) {
                    int dmg = h->min_dmg + toa_rand(w, (int)h->max_dmg - (int)h->min_dmg + 1);
                    toa_hit_agent_direct(w, ag, dmg);
                }
            }
        }
        if ((h->kind == TOA_HAZ_STRIKE && w->tick >= h->land_tick) || (h->kind == TOA_HAZ_POOL && w->tick >= h->expire_tick))
            h->kind = 0;
    }
}

/* ---- Helpful Spirit & ToA Supplies ---- */

static inline int toa_is_supply_item(uint16_t obj) {
    return obj == TOA_OBJ_NECTAR_4 || obj == TOA_OBJ_NECTAR_3 || obj == TOA_OBJ_NECTAR_2 || obj == TOA_OBJ_NECTAR_1 ||
           obj == TOA_OBJ_SILK_2 || obj == TOA_OBJ_SILK_1 ||
           obj == TOA_OBJ_TEARS_4 || obj == TOA_OBJ_TEARS_3 || obj == TOA_OBJ_TEARS_2 || obj == TOA_OBJ_TEARS_1 ||
           obj == TOA_OBJ_SCARAB_2 || obj == TOA_OBJ_SCARAB_1 ||
           obj == TOA_OBJ_ADRENALINE_2 || obj == TOA_OBJ_ADRENALINE_1 ||
           obj == TOA_OBJ_SALTS_2 || obj == TOA_OBJ_SALTS_1 ||
           obj == TOA_OBJ_AMBROSIA_2 || obj == TOA_OBJ_AMBROSIA_1;
}

static inline int toa_is_raid_only_item(uint16_t obj) {
    return toa_is_supply_item(obj) || obj == TOA_OBJ_CONTAINER || obj == TOA_OBJ_MIRROR || obj == TOA_OBJ_POTION;
}

static inline void toa_strip_raid_items(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (a->inv.obj[s] != OSRS_OBJ_NONE && toa_is_raid_only_item(a->inv.obj[s]))
            a->inv.obj[s] = OSRS_OBJ_NONE, a->inv.count[s] = 0, a->inv.rev = osrs_rev_next(a->inv.rev);
}

static inline void toa_apply_salts_boost(WorldAgent* a) {
    static const OsrsSkill S[5] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};
    for (int k = 0; k < 5; k++) {
        int base = a->p.base[S[k]];
        int boost = base + 11 + base * 16 / 100;
        if (a->p.current[S[k]] < boost) a->p.current[S[k]] = (int16_t)boost;
    }
}

static inline void toa_consume_supply(World* w, uint32_t agent, uint8_t slot, uint16_t obj) {
    WorldToa* t = w->toa;
    int m = toa_member_idx(t, agent);
    if (m < 0) return;
    ToaMember* pm = &t->party[m];
    WorldAgent* a = &w->agents[agent];
    WorldPlayer* p = &a->p;
    if (!world_start_potion(p, WORLD_RAID_DRINK_DELAY)) return;
    int dehyd = toa_inv(t, TOA_INV_DEHYDRATION);
    uint16_t next = OSRS_OBJ_NONE;
    if (obj == TOA_OBJ_AMBROSIA_2 || obj == TOA_OBJ_AMBROSIA_1) {
        next = obj == TOA_OBJ_AMBROSIA_2 ? TOA_OBJ_AMBROSIA_1 : OSRS_OBJ_NONE;
        if (!dehyd) {
            int top_hp = p->base[OSRS_SKILL_HITPOINTS] * 125 / 100 + 2;
            if (p->current[OSRS_SKILL_HITPOINTS] < top_hp) p->current[OSRS_SKILL_HITPOINTS] = (int16_t)top_hp;
        }
        int top_pr = p->base[OSRS_SKILL_PRAYER] * 120 / 100;
        if (p->current[OSRS_SKILL_PRAYER] < top_pr) p->current[OSRS_SKILL_PRAYER] = (int16_t)top_pr;
        for (int sk = 0; sk < OSRS_SKILL_COUNT; sk++)
            if (sk != OSRS_SKILL_HITPOINTS && p->current[sk] < p->base[sk]) p->current[sk] = p->base[sk];
        a->c.toxin = a->c.toxin_level = 0;
    } else if (obj == TOA_OBJ_NECTAR_4 || obj == TOA_OBJ_NECTAR_3 || obj == TOA_OBJ_NECTAR_2 || obj == TOA_OBJ_NECTAR_1) {
        next = obj == TOA_OBJ_NECTAR_1 ? OSRS_OBJ_NONE : (uint16_t)(obj + 2);
        if (!dehyd) world_boost_stat(p, OSRS_SKILL_HITPOINTS, 2, 15);
        int def_b = p->base[OSRS_SKILL_DEFENCE] * 20 / 100 + 2;
        if (p->current[OSRS_SKILL_DEFENCE] < p->base[OSRS_SKILL_DEFENCE] + def_b)
            p->current[OSRS_SKILL_DEFENCE] = (int16_t)(p->base[OSRS_SKILL_DEFENCE] + def_b);
        static const OsrsSkill D[4] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};
        for (int k = 0; k < 4; k++) {
            int dr = p->current[D[k]] * 10 / 100 + 2;
            p->current[D[k]] = (int16_t)(p->current[D[k]] > dr + 1 ? p->current[D[k]] - dr : 1);
        }
    } else if (obj == TOA_OBJ_TEARS_4 || obj == TOA_OBJ_TEARS_3 || obj == TOA_OBJ_TEARS_2 || obj == TOA_OBJ_TEARS_1) {
        next = obj == TOA_OBJ_TEARS_1 ? OSRS_OBJ_NONE : (uint16_t)(obj + 2);
        for (int sk = 0; sk < OSRS_SKILL_COUNT; sk++)
            if (sk != OSRS_SKILL_HITPOINTS) world_restore_stat(p, sk, 8, 25);
    } else if (obj == TOA_OBJ_SALTS_2 || obj == TOA_OBJ_SALTS_1) {
        next = obj == TOA_OBJ_SALTS_2 ? TOA_OBJ_SALTS_1 : OSRS_OBJ_NONE;
        toa_apply_salts_boost(a);
        pm->salts_until = w->tick + 800;
        pm->salts_next = w->tick + 15;
    } else if (obj == TOA_OBJ_ADRENALINE_2 || obj == TOA_OBJ_ADRENALINE_1) {
        next = obj == TOA_OBJ_ADRENALINE_2 ? TOA_OBJ_ADRENALINE_1 : OSRS_OBJ_NONE;
        pm->adrenaline_until = w->tick + 250;
    } else if (obj == TOA_OBJ_SILK_2 || obj == TOA_OBJ_SILK_1) {
        next = obj == TOA_OBJ_SILK_2 ? TOA_OBJ_SILK_1 : OSRS_OBJ_NONE;
        if (!dehyd) { pm->silk_until = w->tick + 100; pm->silk_next = w->tick + 5; }
    } else if (obj == TOA_OBJ_SCARAB_2 || obj == TOA_OBJ_SCARAB_1) {
        next = obj == TOA_OBJ_SCARAB_2 ? TOA_OBJ_SCARAB_1 : OSRS_OBJ_NONE;
        pm->scarab_until = w->tick + 40;
        pm->scarab_next = w->tick + 4;
    }
    w_inv_consume(&a->inv, slot, next);
}

static inline void toa_tick_member_buffs(World* w) {
    WorldToa* t = w->toa;
    for (int m = 0; m < t->party_n; m++) {
        ToaMember* pm = &t->party[m];
        uint32_t ag = pm->agent;
        WorldAgent* a = &w->agents[ag];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) continue;
        if (pm->salts_until) {
            if (w->tick >= pm->salts_until) pm->salts_until = pm->salts_next = 0;
            else if (w->tick >= pm->salts_next) { toa_apply_salts_boost(a); pm->salts_next = w->tick + 15; }
        }
        if (pm->adrenaline_until && w->tick >= pm->adrenaline_until) pm->adrenaline_until = 0;
        if (pm->silk_until) {
            if (w->tick >= pm->silk_until) pm->silk_until = pm->silk_next = 0;
            else if (w->tick >= pm->silk_next) {
                world_restore_stat(&a->p, OSRS_SKILL_HITPOINTS, 5, 0);
                pm->silk_next = w->tick + 5;
            }
        }
        if (pm->scarab_until) {
            if (w->tick >= pm->scarab_until) pm->scarab_until = pm->scarab_next = 0;
            else if (w->tick >= pm->scarab_next) {
                world_restore_stat(&a->p, OSRS_SKILL_PRAYER, 7, 0);
                pm->scarab_next = w->tick + 4;
            }
        }
        if (pm->cross_at && w->tick >= pm->cross_at) {
            pm->cross_at = 0;
            world_agent_place(w, ag, (uint32_t)pm->cross_x, (uint32_t)pm->cross_y, 0);
        }
        if (pm->cross2_at && w->tick >= pm->cross2_at) {
            pm->cross2_at = 0;
            world_agent_place(w, ag, (uint32_t)pm->cross2_x, (uint32_t)pm->cross2_y, 0);
        }
    }
}

static inline int toa_spirit_stage(const WorldToa* t) {
    int n = __builtin_popcount(t->paths_done);
    return n >= 4 ? 2 : n >= 2 ? 1 : 0;
}

static inline void toa_update_nexus(World* w) {
    WorldToa* t = w->toa;
    int stage = toa_spirit_stage(t);
    int any_claim = 0;
    if (stage) {
        for (int m = 0; m < t->party_n; m++)
            if (!(t->party[m].spirit_claims & (1u << (stage - 1)))) any_claim = 1;
    }
    WorldToaNpc* sp = toa_find_npc(w, TOA_NEXUS, 1);
    if (any_claim && !sp)
        toa_spawn_npc(w, TOA_NEXUS, 1, TOA_NPC_HELPFUL_SPIRIT, toa_room_x(TOA_NEXUS, 32), toa_room_y(TOA_NEXUS, 41), NULL, 0, 0, 0);
    else if (!any_claim && sp)
        toa_despawn_slot(w, (uint8_t)(sp - t->npcs));

    if (t->paths_done == ((1u << TOA_PATH_COUNT) - 1u)) {
        if (!toa_find_npc(w, TOA_NEXUS, 2))
            toa_spawn_npc(w, TOA_NEXUS, 2, TOA_NPC_OSMUMTEN, toa_room_x(TOA_NEXUS, 32), toa_room_y(TOA_NEXUS, 22), NULL, 0, 0, 0);
        if (!t->nexus_wardens_crys_src)
            t->nexus_wardens_crys_src = world_boss_loc_track_add(w, &t->loc_track, TOA_LOC_CRYS_WARDENS, toa_room_x(TOA_NEXUS, 30), toa_room_y(TOA_NEXUS, 20), 0, 10, 0);
    }
}

/* Helpful Spirit op 1 = Power, op 2 = Life, op 3 = Chaos. */
static inline void toa_claim_spirit(World* w, uint32_t agent, uint8_t op) {
    WorldToa* t = w->toa;
    int stage = toa_spirit_stage(t);
    int m = toa_member_idx(t, agent);
    if (!stage || m < 0) return;
    uint8_t bit = (uint8_t)(1u << (stage - 1));
    if (t->party[m].spirit_claims & bit) return;
    int help = toa_inv(t, TOA_INV_NEED_SOME_HELP);
    int bundle = op == 2 ? 1 : op == 3 ? 2 : 0; /* 0 Power, 1 Life, 2 Chaos */
    if (bundle == 0) { /* Power */
        w_give(w, agent, TOA_OBJ_SALTS_2, help ? (uint32_t)(1 + toa_rand(w, 2)) : 2u);
        w_give(w, agent, TOA_OBJ_ADRENALINE_2, 1);
        if (!help) w_give(w, agent, TOA_OBJ_AMBROSIA_1, 1);
    } else if (bundle == 1) { /* Life */
        w_give(w, agent, TOA_OBJ_NECTAR_4, help ? 3u : 4u);
        w_give(w, agent, TOA_OBJ_TEARS_4, help ? 3u : 4u);
        w_give(w, agent, TOA_OBJ_AMBROSIA_2, help ? 1u : 2u);
        w_give(w, agent, TOA_OBJ_SILK_2, 1);
        w_give(w, agent, TOA_OBJ_SCARAB_2, 1);
    } else { /* Chaos */
        w_give(w, agent, TOA_OBJ_NECTAR_4, help ? 2u : 3u);
        w_give(w, agent, TOA_OBJ_TEARS_4, 2);
        w_give(w, agent, TOA_OBJ_SALTS_2, 1);
        w_give(w, agent, TOA_OBJ_ADRENALINE_2, 1);
        w_give(w, agent, TOA_OBJ_AMBROSIA_1, 1);
    }
    t->party[m].spirit_claims |= bit;
    toa_update_nexus(w);
}

/* Forward declarations for room ops & lifecycle. */
static inline void toa_enter_room(World* w, int room);
static inline void toa_start_room(World* w, int room);
static inline void toa_complete_room(World* w, int room);
static inline void toa_land_party(World* w, int room);
static inline void toa_wardens_core_begin(World* w, int elidinis_survived);
static inline void toa_roll_vault_loot(World* w);
static inline void toa_teardown(World* w);

/* ============================================================================
   PATH 1: CRONDIS (WATERING PALM) & ZEBAK
   ============================================================================ */

static const struct { int8_t x, y, phase; } TOA_CRONDIS_TRAPS[40] = {
    {21, 10, 2}, {21, 12, 1}, {21, 14, 1}, {21, 16, 0}, {21, 18, 0},
    {21, 45, 0}, {21, 47, 2}, {21, 49, 4}, {21, 51, 6}, {21, 53, 8},
    {28, 11, 2}, {28, 13, 2}, {28, 15, 1}, {28, 17, 1}, {28, 19, 0},
    {28, 46, 0}, {28, 48, 2}, {28, 50, 4}, {28, 52, 6}, {28, 54, 8},
    {35, 10, 1}, {35, 12, 2}, {35, 14, 3}, {35, 16, 4}, {35, 18, 5},
    {35, 45, 2}, {35, 47, 5}, {35, 49, 8}, {35, 51, 1}, {35, 53, 4},
    {42, 11, 5}, {42, 13, 4}, {42, 15, 3}, {42, 17, 2}, {42, 19, 1},
    {42, 46, 2}, {42, 48, 5}, {42, 50, 8}, {42, 52, 1}, {42, 54, 4},
};
static const int8_t TOA_CRONDIS_SRC_XY[4][2] = {{22, 2}, {36, 2}, {22, 58}, {36, 58}};
static const int8_t TOA_CRONDIS_CONT_XY[2][2] = {{30, 25}, {34, 39}};
static const struct { int8_t x, y, dx, dy; } TOA_CROC_WALLS[4] = {{21, 37, 1, -1}, {21, 26, 1, 1}, {42, 26, -1, 1}, {42, 37, -1, -1}};
static const int8_t TOA_CRONDIS_LANE_X[2] = {23, 37};

static inline void toa_crondis_set_palm_stage(World* w) {
    ToaCrondisState* s = &w->toa->crondis;
    int stage = 1 + (int)(4 * s->water / (s->water_goal > 0 ? s->water_goal : 175));
    if (stage > 5) stage = 5;
    if (stage == s->stage) return;
    s->stage = (uint8_t)stage;
    WorldToaNpc* palm = toa_find_npc(w, TOA_CRONDIS, 1);
    if (palm) toa_npc_set_form(w, palm, (uint16_t)(TOA_NPC_PALM + stage - 1));
}

static inline void toa_crondis_enter(World* w) {
    ToaCrondisState* s = &w->toa->crondis;
    memset(s, 0, sizeof(*s));
    s->stage = 1;
    s->water_goal = 175 + 75 * (w->toa->party_n - 1);
    ToaStats palm_st = {.hp = 1, .size = 5};
    toa_spawn_npc(w, TOA_CRONDIS, 1, TOA_NPC_PALM, toa_room_x(TOA_CRONDIS, 30), toa_room_y(TOA_CRONDIS, 30), &palm_st, 0, 0, 0);
    for (int i = 0; i < 2; i++) {
        uint32_t tile = osrs_world_pack_tile((uint32_t)toa_room_x(TOA_CRONDIS, TOA_CRONDIS_CONT_XY[i][0]),
                                             (uint32_t)toa_room_y(TOA_CRONDIS, TOA_CRONDIS_CONT_XY[i][1]), 0);
        world_obj_add(w, TOA_OBJ_CONTAINER, 1, tile, WORLD_NO_AGENT, 0, 10000);
    }
}

static inline void toa_crondis_start(World* w) {
    ToaCrondisState* s = &w->toa->crondis;
    s->start_tick = w->tick;
    s->next_orbs = w->tick + 1;
    s->next_wave = w->tick + 46;
}

static inline void toa_crondis_trap_hit(World* w, uint32_t agent) {
    WorldToa* t = w->toa;
    int m = toa_member_idx(t, agent);
    int dmg = (4 + toa_rand(w, 4)) * toa_damage_factor(t, TOA_CRONDIS) / 1000;
    toa_hit_agent_direct(w, agent, dmg > 1 ? dmg : 1);
    WorldPlayer* p = &w->agents[agent].p;
    p->current[OSRS_SKILL_DEFENCE] = (int16_t)(p->current[OSRS_SKILL_DEFENCE] > 6 ? p->current[OSRS_SKILL_DEFENCE] - 6 : 1);
    p->current[OSRS_SKILL_AGILITY] = (int16_t)(p->current[OSRS_SKILL_AGILITY] > 3 ? p->current[OSRS_SKILL_AGILITY] - 3 : 1);
    if (m >= 0 && t->party[m].water_carried > 0 && w_inv_count(w, agent, TOA_OBJ_CONTAINER))
        t->party[m].water_carried /= 2;
}

static inline int toa_crondis_spear_hot(const ToaCrondisState* s, uint32_t tick, int x, int y) {
    for (int i = 0; i < 40; i++) {
        if (TOA_CRONDIS_TRAPS[i].y != y) continue;
        int ax = TOA_CRONDIS_TRAPS[i].x;
        int sx = ax == 21 ? 23 : ax == 28 ? 25 : ax == 35 ? 37 : 39;
        if (x < sx || x > sx + 2) continue;
        uint32_t first = s->start_tick + 3 + (uint32_t)TOA_CRONDIS_TRAPS[i].phase;
        if (tick < first) continue;
        uint32_t c = (tick - first) % 10u;
        if (c >= 4 && c <= 6) return 1;
    }
    return 0;
}

static inline int toa_crondis_beam_hot(const ToaCrondisState* s, uint32_t tick, int x, int y) {
    for (int e = 0; e < 8; e++) {
        uint8_t mask = s->ends[e / 4][e % 4].mask;
        if (!mask) continue;
        int lane = s->ends[e / 4][e % 4].lane, north = s->ends[e / 4][e % 4].north;
        int col = x - TOA_CRONDIS_LANE_X[lane];
        if (col < 0 || col > 4 || !(mask & (1u << col))) continue;
        int row = north ? 54 - y : y - 10;
        if (row < 0 || row > 9) continue;
        if (tick == s->ends[e / 4][e % 4].orb_tick + 4u + (uint32_t)((row + 1) / 3)) return 1;
    }
    return 0;
}

static inline void toa_crondis_fill(World* w, uint32_t agent, int lx, int ly) {
    WorldToa* t = w->toa;
    int m = toa_member_idx(t, agent);
    if (m < 0 || !w_inv_count(w, agent, TOA_OBJ_CONTAINER)) return;
    int src = -1;
    for (int i = 0; i < 4; i++)
        if (abs(lx - TOA_CRONDIS_SRC_XY[i][0]) <= 7 && abs(ly - TOA_CRONDIS_SRC_XY[i][1]) <= 5) { src = i; break; }
    if (src < 0 || (t->crondis.source_full_at[src] && w->tick < t->crondis.source_full_at[src])) return;
    t->party[m].water_carried = 100;
    t->crondis.source_full_at[src] = w->tick + 14;
}

static inline void toa_crondis_pour(World* w, uint32_t agent) {
    WorldToa* t = w->toa;
    ToaCrondisState* s = &t->crondis;
    if (!(t->room_flags[TOA_CRONDIS] & TOA_ROOM_STARTED) || (t->room_flags[TOA_CRONDIS] & TOA_ROOM_COMPLETE)) return;
    int m = toa_member_idx(t, agent);
    if (m < 0 || !t->party[m].water_carried || !w_inv_count(w, agent, TOA_OBJ_CONTAINER)) return;
    int amt = t->party[m].water_carried;
    t->party[m].water_carried = 0;
    s->water += amt;
    toa_add_points(t, agent, amt * 3);
    if (s->water > s->water_goal) s->water = s->water_goal;
    toa_crondis_set_palm_stage(w);
    if (s->water >= s->water_goal) {
        for (int i = 0; i < 8; i++)
            if (s->crocs[i].active) { toa_despawn_slot(w, s->crocs[i].slot); s->crocs[i].active = 0; }
        toa_complete_room(w, TOA_CRONDIS);
    }
}

static inline void toa_crondis_tick(World* w) {
    WorldToa* t = w->toa;
    ToaCrondisState* s = &t->crondis;
    if (w->tick >= s->next_orbs) {
        static const uint8_t MASKS[8] = {0x0E, 0x15, 0x0D, 0x16, 0x0C, 0x06, 0x05, 0x14};
        s->next_orbs = w->tick + 5;
        memcpy(s->ends[1], s->ends[0], sizeof(s->ends[0]));
        for (int e = 0; e < 4; e++) {
            s->ends[0][e].lane = (uint8_t)(e & 1);
            s->ends[0][e].north = (uint8_t)(e >> 1);
            s->ends[0][e].mask = MASKS[toa_rand(w, 8)];
            s->ends[0][e].orb_tick = w->tick;
        }
    }
    for (int m = 0; m < t->party_n; m++) {
        ToaMember* pm = &t->party[m];
        if (pm->ghost) continue;
        WorldAgent* a = &w->agents[pm->agent];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_CRONDIS) continue;
        int lx = toa_lx(TOA_CRONDIS, a->p.x), ly = toa_ly(TOA_CRONDIS, a->p.y);
        if (w->tick > pm->spear_safe_until && toa_crondis_spear_hot(s, w->tick, lx, ly)) {
            toa_crondis_trap_hit(w, pm->agent);
            pm->spear_safe_until = w->tick + 2;
        }
        if (w->tick > pm->beam_safe_until && toa_crondis_beam_hot(s, w->tick, lx, ly)) {
            toa_crondis_trap_hit(w, pm->agent);
            pm->beam_safe_until = w->tick + 2;
        }
    }
    if (w->tick >= s->next_wave) {
        s->next_wave += 46;
        for (int c = 0; c < 8; c++) {
            if (s->crocs[c].active) continue;
            int wall = toa_rand(w, 4);
            uint8_t slot = toa_spawn_npc(w, TOA_CRONDIS, 2, TOA_NPC_CROCODILE,
                                         toa_room_x(TOA_CRONDIS, TOA_CROC_WALLS[wall].x),
                                         toa_room_y(TOA_CRONDIS, TOA_CROC_WALLS[wall].y),
                                         &TOA_STAT_CROC, 1, 0, 0);
            s->crocs[c].slot = slot, s->crocs[c].wall = (uint8_t)wall, s->crocs[c].step = 0;
            s->crocs[c].active = 1, s->crocs[c].next_move = w->tick + 5;
            break;
        }
    }
    for (int c = 0; c < 8; c++) {
        if (!s->crocs[c].active) continue;
        WorldToaNpc* croc = &t->npcs[s->crocs[c].slot];
        if (!croc->active) { s->crocs[c].active = 0; continue; }
        if (s->crocs[c].step < 7 && w->tick >= s->crocs[c].next_move) {
            WorldNpc* n = &w->npcs[croc->world_idx];
            int dx = TOA_CROC_WALLS[s->crocs[c].wall].dx;
            int dy = s->crocs[c].step < 4 ? 0 : TOA_CROC_WALLS[s->crocs[c].wall].dy;
            world_boss_move_npc(w, croc->world_idx, (int)n->x + dx, (int)n->y + dy, 0);
            s->crocs[c].step++;
            s->crocs[c].next_move = w->tick + 2;
            if (s->crocs[c].step == 7) s->crocs[c].next_bite = w->tick + 3;
        } else if (s->crocs[c].step == 7 && w->tick >= s->crocs[c].next_bite) {
            int bite = (3 + toa_rand(w, 3)) * toa_damage_factor(t, TOA_CRONDIS) / 1000;
            s->water = s->water > bite ? s->water - bite : 0;
            toa_crondis_set_palm_stage(w);
            s->crocs[c].next_bite = w->tick + 7;
        }
    }
}

/* ---- Zebak ---- */

static inline int toa_zebak_on_island(int x, int y) { return x >= 23 && x <= 38 && y >= 22 && y <= 42; }

static inline int toa_zebak_pool_idx(const ToaZebakState* s, int x, int y) {
    for (int i = 0; i < 96; i++) if (s->pools[i].live && s->pools[i].x == x && s->pools[i].y == y) return i;
    return -1;
}

static inline void toa_zebak_add_pool(ToaZebakState* s, int x, int y) {
    if (!toa_zebak_on_island(x, y) || toa_zebak_pool_idx(s, x, y) >= 0) return;
    for (int i = 0; i < 96; i++)
        if (!s->pools[i].live) { s->pools[i].x = (int8_t)x, s->pools[i].y = (int8_t)y, s->pools[i].live = 1; return; }
}

static inline void toa_zebak_clear_pool(ToaZebakState* s, int x, int y) {
    int idx = toa_zebak_pool_idx(s, x, y);
    if (idx >= 0) s->pools[idx].live = 0;
}

static inline void toa_zebak_break_jug(World* w, int j) {
    WorldToa* t = w->toa;
    ToaZebakState* s = &t->zebak;
    if (!s->jugs[j].active) return;
    WorldToaNpc* jug = &t->npcs[s->jugs[j].slot];
    if (jug->active) {
        int lx = toa_lx(TOA_ZEBAK, w->npcs[jug->world_idx].x), ly = toa_ly(TOA_ZEBAK, w->npcs[jug->world_idx].y);
        int r = toa_inv(t, TOA_INV_UPSET_STOMACH) ? 1 : 2;
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++) toa_zebak_clear_pool(s, lx + dx, ly + dy);
        toa_despawn_slot(w, s->jugs[j].slot);
    }
    s->jugs[j].active = 0;
}

static inline void toa_zebak_enter(World* w) {
    ToaZebakState* s = &w->toa->zebak;
    memset(s, 0, sizeof(*s));
    for (int b = 0; b < 4; b++) s->boulder_slots[b] = TOA_NO_SLOT;
    toa_spawn_npc(w, TOA_ZEBAK, 1, TOA_NPC_ZEBAK, toa_room_x(TOA_ZEBAK, 14), toa_room_y(TOA_ZEBAK, 28), &TOA_STAT_ZEBAK, 1, 1, 1);
    ToaStats tail_st = {.hp = 1, .size = 5};
    toa_spawn_npc(w, TOA_ZEBAK, 2, TOA_NPC_TAIL, toa_room_x(TOA_ZEBAK, 5), toa_room_y(TOA_ZEBAK, 27), &tail_st, 0, 0, 0);
}

static inline void toa_zebak_start(World* w) {
    ToaZebakState* s = &w->toa->zebak;
    s->next_attack = w->tick + 8 + (uint32_t)toa_rand(w, 4);
    s->basics_left = (uint8_t)(3 + toa_rand(w, 2));
    s->boulder_next = 0;
}

static inline void toa_zebak_jug_op(World* w, uint32_t agent, uint8_t slot, uint8_t op) {
    ToaZebakState* s = &w->toa->zebak;
    int j = -1;
    for (int i = 0; i < 16; i++) if (s->jugs[i].active && s->jugs[i].slot == slot) { j = i; break; }
    if (j < 0) return;
    if (op == 4 || op == 2) { toa_zebak_break_jug(w, j); return; }
    WorldNpc* n = &w->npcs[w->toa->npcs[slot].world_idx];
    WorldAgent* a = &w->agents[agent];
    int dx = toa_sign((int)n->x - (int)a->p.x), dy = toa_sign((int)n->y - (int)a->p.y);
    if (op == 3) dx = -dx, dy = -dy; /* Pull */
    if (dx && dy) dy = 0;
    s->jugs[j].dx = (int8_t)dx, s->jugs[j].dy = (int8_t)dy;
    toa_npc_set_form(w, &w->toa->npcs[slot], TOA_NPC_JUG_ROLLING);
}

static inline void toa_zebak_tick(World* w) {
    WorldToa* t = w->toa;
    ToaZebakState* s = &t->zebak;
    if (s->dead_at) {
        if (w->tick == s->dead_at) {
            WorldToaNpc* tail = toa_find_npc(w, TOA_ZEBAK, 2);
            if (tail) toa_despawn_slot(w, (uint8_t)(tail - t->npcs));
            toa_complete_room(w, TOA_ZEBAK);
        }
        return;
    }
    WorldToaNpc* zebak = toa_find_npc(w, TOA_ZEBAK, 1);
    if (!zebak) return;
    uint16_t hp = w->combat.npc[zebak->world_idx].hp;
    if (!s->enraged && hp * 4 <= zebak->max_hp) {
        s->enraged = 1;
        toa_npc_set_form(w, zebak, TOA_NPC_ZEBAK_ENRAGED);
        s->next_attack = w->tick;
    }
    for (int m = 0; m < t->party_n; m++) {
        if (s->hit_tick[m] && w->tick >= s->hit_tick[m]) {
            s->hit_tick[m] = 0;
            toa_hit_agent_direct(w, t->party[m].agent, s->hit_damage[m]);
        }
    }
    /* Blood magic AoE resolution */
    if (s->blood_land_tick && w->tick >= s->blood_land_tick) {
        s->blood_land_tick = 0;
        int heal_total = 0;
        for (int m = 0; m < t->party_n; m++) {
            if (t->party[m].ghost) continue;
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_ZEBAK) continue;
            int lx = toa_lx(TOA_ZEBAK, a->p.x), ly = toa_ly(TOA_ZEBAK, a->p.y);
            if (abs(lx - s->blood_x) <= 1 && abs(ly - s->blood_y) <= 1) {
                int dmg = 1 + toa_rand(w, toa_scaled_dmg(t, TOA_ZEBAK, 14));
                toa_hit_agent_direct(w, t->party[m].agent, dmg);
                heal_total += dmg;
            }
        }
        if (heal_total > 0) world_boss_heal_npc(w, zebak->world_idx, heal_total, zebak->max_hp);
    }
    /* Next attack / special */
    if (w->tick >= s->next_attack) {
        if (s->roar_tick && w->tick >= s->roar_tick) {
            s->next_attack = s->roar_tick + 11;
        } else if (s->basics_left > 0 || s->roar_tick) {
            if (s->basics_left > 0) s->basics_left--;
            int roll = toa_rand(w, 5);
            if (roll == 0 && !s->blood_land_tick) {
                uint32_t target = toa_nearest_member(w, TOA_ZEBAK, toa_room_x(TOA_ZEBAK, 14), toa_room_y(TOA_ZEBAK, 28), 9, NULL);
                if (target != WORLD_NO_AGENT) {
                    s->blood_x = (int8_t)toa_lx(TOA_ZEBAK, w->agents[target].p.x);
                    s->blood_y = (int8_t)toa_ly(TOA_ZEBAK, w->agents[target].p.y);
                    s->blood_land_tick = w->tick + 5;
                }
            } else {
                int style = (roll & 1) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
                int max_h = toa_scaled_dmg(t, TOA_ZEBAK, 16);
                for (int m = 0; m < t->party_n; m++) {
                    if (t->party[m].ghost) continue;
                    WorldAgent* a = &w->agents[t->party[m].agent];
                    if (a->placed && a->c.life == WORLD_LIFE_ALIVE && toa_room_at(a->p.x, a->p.y, a->plane) == TOA_ZEBAK)
                        toa_npc_attack_agent(w, zebak, t->party[m].agent, style, max_h, 8, 0);
                }
            }
            s->next_attack = w->tick + (s->enraged ? 4u : 7u);
        } else if (s->boulder_next) {
            static const int8_t BJ[7][2] = {{25, 27}, {25, 38}, {32, 30}, {34, 38}, {35, 31}, {36, 32}, {36, 33}};
            s->lob_land = w->tick + 5;
            s->lob_boulders = 1;
            s->land_n = 0;
            for (int i = 0; i < (s->boulder_lobs == 0 ? 6 : 8); i++) {
                s->land_x[s->land_n] = (int8_t)(23 + toa_rand(w, 16));
                s->land_y[s->land_n++] = (int8_t)(22 + toa_rand(w, 21));
            }
            s->jug_n = 7;
            for (int i = 0; i < 7; i++) s->jug_x[i] = BJ[i][0], s->jug_y[i] = BJ[i][1];
            s->boulder_n = (uint8_t)(2 + toa_rand(w, 2));
            for (int i = 0; i < s->boulder_n; i++) {
                s->boulder_x[i] = (int8_t)((s->boulder_lobs == 0 ? 23 : 28) + toa_rand(w, 3));
                s->boulder_y[i] = (int8_t)(29 + toa_rand(w, 7));
            }
            s->boulder_lobs++;
            s->roar_tick = w->tick + 31;
            s->next_attack = w->tick + 10;
        } else {
            static const int8_t PJ[5][2] = {{26, 32}, {27, 32}, {30, 25}, {31, 26}, {33, 38}};
            s->lob_land = w->tick + 5;
            s->lob_boulders = 0;
            s->land_n = 0;
            for (int i = 0; i < (s->poison_lobs == 0 ? 10 : 16); i++) {
                s->land_x[s->land_n] = (int8_t)(23 + toa_rand(w, 16));
                s->land_y[s->land_n++] = (int8_t)(22 + toa_rand(w, 21));
            }
            s->jug_n = 5;
            for (int i = 0; i < 5; i++) s->jug_x[i] = PJ[i][0], s->jug_y[i] = PJ[i][1];
            s->boulder_n = 0;
            s->poison_lobs++;
            s->tail_tick = w->tick + 5;
            for (int wv = 0; wv < 3; wv++) s->wave_tick[wv] = s->tail_tick + 9u + 7u * (uint32_t)wv;
            s->waves_north = (uint8_t)(s->poison_lobs % 2 == 0);
            s->boulder_next = 1;
            s->basics_left = (uint8_t)(5 + toa_rand(w, 2));
            s->next_attack = w->tick + 15;
        }
    }
    /* Lob landing */
    if (s->lob_land && w->tick >= s->lob_land) {
        s->lob_land = 0;
        s->hop_n = 0;
        int upset = toa_inv(t, TOA_INV_UPSET_STOMACH);
        for (int i = 0; i < s->land_n; i++) {
            toa_zebak_add_pool(s, s->land_x[i], s->land_y[i]);
            int want = upset ? 6 : 4, reach = upset ? 2 : 1;
            for (int k = 0; k < want && s->hop_n < 64; k++) {
                int hx = s->land_x[i] - reach + toa_rand(w, 2 * reach + 1);
                int hy = s->land_y[i] - reach + toa_rand(w, 2 * reach + 1);
                if (toa_zebak_on_island(hx, hy)) s->hop_x[s->hop_n] = (int8_t)hx, s->hop_y[s->hop_n++] = (int8_t)hy;
            }
        }
        s->hop_tick = w->tick + 1;
        for (int i = 0; i < s->jug_n; i++) {
            for (int j = 0; j < 16; j++) {
                if (s->jugs[j].active) continue;
                uint8_t sl = toa_spawn_npc(w, TOA_ZEBAK, 3, TOA_NPC_JUG, toa_room_x(TOA_ZEBAK, s->jug_x[i]),
                                           toa_room_y(TOA_ZEBAK, s->jug_y[i]), NULL, 1, 0, 0);
                s->jugs[j].slot = sl, s->jugs[j].dx = s->jugs[j].dy = 0, s->jugs[j].active = 1;
                break;
            }
        }
        for (int i = 0; i < s->boulder_n; i++) {
            for (int b = 0; b < 4; b++) {
                if (s->boulder_slots[b] != TOA_NO_SLOT) continue;
                s->boulder_slots[b] = toa_spawn_npc(w, TOA_ZEBAK, 4, TOA_NPC_BOULDER_Z,
                                                    toa_room_x(TOA_ZEBAK, s->boulder_x[i]),
                                                    toa_room_y(TOA_ZEBAK, s->boulder_y[i]), NULL, 0, 0, 0);
                break;
            }
        }
    }
    if (s->hop_tick && w->tick >= s->hop_tick) {
        s->hop_tick = 0;
        for (int i = 0; i < s->hop_n; i++) toa_zebak_add_pool(s, s->hop_x[i], s->hop_y[i]);
        s->hop_n = 0;
    }
    /* Tidal waves */
    for (int wv = 0; wv < 3; wv++) {
        if (s->wave_tick[wv] && w->tick == s->wave_tick[wv]) {
            s->wave_tick[wv] = 0;
            s->waves[wv].active = 1;
            s->waves[wv].north = s->waves_north;
            s->waves[wv].y = (int8_t)(s->waves_north ? 43 : 21);
            s->waves[wv].gap_w = (int8_t)(toa_rand(w, 4) == 0 ? 3 : 2);
            s->waves[wv].gap_x = (int8_t)(19 + toa_rand(w, 22 - s->waves[wv].gap_w));
        }
        if (!s->waves[wv].active) continue;
        int step = s->waves[wv].north ? -1 : 1;
        int ny = s->waves[wv].y + step;
        if (ny < 19 || ny > 45) { s->waves[wv].active = 0; continue; }
        s->waves[wv].y = (int8_t)ny;
        for (int x = 19; x <= 39; x++) {
            if (x >= s->waves[wv].gap_x && x < s->waves[wv].gap_x + s->waves[wv].gap_w) continue;
            toa_zebak_clear_pool(s, x, ny);
            for (int j = 0; j < 16; j++) {
                if (!s->jugs[j].active) continue;
                WorldToaNpc* jug = &t->npcs[s->jugs[j].slot];
                if (!jug->active) continue;
                WorldNpc* n = &w->npcs[jug->world_idx];
                if (toa_lx(TOA_ZEBAK, n->x) == x && toa_ly(TOA_ZEBAK, n->y) == ny) {
                    if (toa_zebak_on_island(x, ny + step)) world_boss_move_npc(w, jug->world_idx, n->x, toa_room_y(TOA_ZEBAK, ny + step), 0);
                    else toa_zebak_break_jug(w, j);
                }
            }
        }
        for (int m = 0; m < t->party_n; m++) {
            if (t->party[m].ghost || s->hit_tick[m]) continue;
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_ZEBAK) continue;
            int px = toa_lx(TOA_ZEBAK, a->p.x), py = toa_ly(TOA_ZEBAK, a->p.y);
            if (py == ny && px >= 19 && px <= 39 && !(px >= s->waves[wv].gap_x && px < s->waves[wv].gap_x + s->waves[wv].gap_w)) {
                int ty = toa_clamp(py + 3 * step, 22, 42);
                world_agent_place(w, t->party[m].agent, (uint32_t)a->p.x, (uint32_t)toa_room_y(TOA_ZEBAK, ty), 0);
                s->hit_tick[m] = w->tick + 1;
                s->hit_damage[m] = (uint16_t)toa_scaled_dmg(t, TOA_ZEBAK, 6 + toa_rand(w, 5));
            }
        }
    }
    /* Rolling jugs */
    for (int j = 0; j < 16; j++) {
        if (!s->jugs[j].active || (!s->jugs[j].dx && !s->jugs[j].dy)) continue;
        WorldToaNpc* jug = &t->npcs[s->jugs[j].slot];
        if (!jug->active) { s->jugs[j].active = 0; continue; }
        int nx = toa_lx(TOA_ZEBAK, w->npcs[jug->world_idx].x) + s->jugs[j].dx;
        int ny = toa_ly(TOA_ZEBAK, w->npcs[jug->world_idx].y) + s->jugs[j].dy;
        if (!toa_zebak_on_island(nx, ny) || !toa_tile_walkable(w, toa_room_x(TOA_ZEBAK, nx), toa_room_y(TOA_ZEBAK, ny), 0)) {
            s->jugs[j].dx = s->jugs[j].dy = 0;
            toa_npc_set_form(w, jug, TOA_NPC_JUG);
        } else {
            world_boss_move_npc(w, jug->world_idx, toa_room_x(TOA_ZEBAK, nx), toa_room_y(TOA_ZEBAK, ny), 0);
        }
    }
    /* Roar sweeps */
    if (s->roar_tick) {
        uint32_t r = s->roar_tick;
        if (w->tick == r) {
            s->basics_left = (uint8_t)(3 + toa_rand(w, 2));
            s->boulder_next = 0;
            s->next_attack = r + 11;
        }
        if (w->tick == r + 3 || w->tick == r + 5 || w->tick == r + 7) {
            for (int m = 0; m < t->party_n; m++) {
                if (t->party[m].ghost || s->hit_tick[m]) continue;
                WorldAgent* a = &w->agents[t->party[m].agent];
                if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_ZEBAK) continue;
                int px = toa_lx(TOA_ZEBAK, a->p.x), py = toa_ly(TOA_ZEBAK, a->p.y);
                int safe = 0;
                for (int b = 0; b < 4; b++) {
                    if (s->boulder_slots[b] == TOA_NO_SLOT || !t->npcs[s->boulder_slots[b]].active) continue;
                    WorldNpc* bn = &w->npcs[t->npcs[s->boulder_slots[b]].world_idx];
                    int bx = toa_lx(TOA_ZEBAK, bn->x), by = toa_ly(TOA_ZEBAK, bn->y);
                    if (py == by && px > bx && px <= bx + 3) { safe = 1; break; }
                }
                if (!safe) {
                    s->hit_tick[m] = w->tick + 1;
                    s->hit_damage[m] = (uint16_t)toa_scaled_dmg(t, TOA_ZEBAK, 20);
                }
            }
        }
        if (w->tick == r + 5) for (int j = 0; j < 16; j++) toa_zebak_break_jug(w, j);
        if (w->tick >= r + 12) {
            for (int b = 0; b < 4; b++) {
                if (s->boulder_slots[b] != TOA_NO_SLOT) toa_despawn_slot(w, s->boulder_slots[b]);
                s->boulder_slots[b] = TOA_NO_SLOT;
            }
            s->roar_tick = 0;
        }
    }
    /* Poison pool tick */
    for (int m = 0; m < t->party_n; m++) {
        if (t->party[m].ghost) continue;
        WorldAgent* a = &w->agents[t->party[m].agent];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_ZEBAK) continue;
        if (toa_zebak_pool_idx(s, toa_lx(TOA_ZEBAK, a->p.x), toa_ly(TOA_ZEBAK, a->p.y)) >= 0) {
            int mx = 12 * (toa_damage_factor(t, TOA_ZEBAK) - 1000) / 1000 + 1;
            toa_hit_agent_direct(w, t->party[m].agent, 1 + toa_rand(w, mx > 1 ? mx : 1));
        }
    }
}

/* ============================================================================
   PATH 2: SCABARAS (4 PAD PUZZLES + MEMORY) & KEPHRI
   ============================================================================ */

static const struct { int8_t x, z, gx, gz, entry; } TOA_SCAB_PADS[4] = {
    {20, 24, 29, 38, -1},
    {20, 36, 29, 26, -1},
    {37, 24, 44, 38,  1},
    {37, 36, 44, 26,  0},
};
static const int8_t TOA_SCAB_RING[8][2] = {{0, 4}, {2, 4}, {4, 4}, {4, 2}, {4, 0}, {2, 0}, {0, 0}, {0, 2}};
static const uint8_t TOA_SCAB_NUMS[5][5] = {{1, 9, 5, 4, 3}, {6, 2, 7, 2, 4}, {8, 6, 3, 8, 5}, {7, 6, 4, 1, 1}, {9, 3, 7, 2, 9}};
static const int8_t TOA_SCAB_DIAMOND[9][2] = {{0, 2}, {1, 1}, {1, 3}, {2, 0}, {2, 2}, {2, 4}, {3, 1}, {3, 3}, {4, 2}};
static const int8_t TOA_SCAB_OBELISKS[6][2] = {{0, -1}, {2, -1}, {4, -1}, {0, 5}, {2, 5}, {4, 5}};

static inline int toa_scab_pad_at(int x, int z) {
    for (int p = 0; p < 4; p++)
        if (x >= TOA_SCAB_PADS[p].x && x <= TOA_SCAB_PADS[p].x + 4 && z >= TOA_SCAB_PADS[p].z - 1 && z <= TOA_SCAB_PADS[p].z + 5)
            return p;
    return -1;
}

static inline int toa_scab_pad_active(const ToaScabarasState* s, int p) {
    int e = TOA_SCAB_PADS[p].entry;
    return e < 0 || s->pads[e].done;
}

static inline void toa_scab_solve_pad(World* w, int pad) {
    ToaScabarasState* s = &w->toa->scabaras;
    if (s->pads[pad].done) return;
    s->pads[pad].done = 1;
    s->pads[pad].next_rocks = 0;
    world_boss_tile_block_set(w, &w->toa->blocks, TOA_SCABARAS, toa_room_x(TOA_SCABARAS, TOA_SCAB_PADS[pad].gx),
                              toa_room_y(TOA_SCABARAS, TOA_SCAB_PADS[pad].gz), 0, 0);
}

static inline void toa_scab_enter(World* w) {
    WorldToa* t = w->toa;
    ToaScabarasState* s = &t->scabaras;
    memset(s, 0, sizeof(*s));
    for (int i = 0; i < 8; i++) s->scarab_slots[i] = TOA_NO_SLOT;
    int kinds[4] = {0, 1, 2, 3}; /* 0 lights, 1 addition, 2 simon, 3 obelisks */
    for (int i = 3; i > 0; i--) { int j = toa_rand(w, i + 1); int tmp = kinds[i]; kinds[i] = kinds[j]; kinds[j] = tmp; }
    for (int p = 0; p < 4; p++) {
        ToaScabPad* pd = &s->pads[p];
        pd->kind = (uint8_t)kinds[p];
        pd->shown = -1;
        for (int i = 0; i < 6; i++) pd->ob_slots[i] = TOA_NO_SLOT;
        world_boss_tile_block_set(w, &w->toa->blocks, TOA_SCABARAS, toa_room_x(TOA_SCABARAS, TOA_SCAB_PADS[p].gx),
                                  toa_room_y(TOA_SCABARAS, TOA_SCAB_PADS[p].gz), 0, 1);
        if (pd->kind == 0) { /* Lights-out */
            int want = 2 + toa_rand(w, 5);
            while (__builtin_popcount(pd->lit) < want) pd->lit |= (uint8_t)(1u << toa_rand(w, 8));
        } else if (pd->kind == 1) { /* Addition */
            pd->target = (uint8_t)(20 + toa_rand(w, 26));
            toa_spawn_npc(w, TOA_SCABARAS, (uint8_t)(32 + p), TOA_NPC_SCAB_TABLET,
                          toa_room_x(TOA_SCABARAS, TOA_SCAB_PADS[p].x - 2),
                          toa_room_y(TOA_SCABARAS, TOA_SCAB_PADS[p].z + 4), NULL, 0, 0, 0);
        } else if (pd->kind == 2) { /* Simon-says */
            toa_spawn_npc(w, TOA_SCABARAS, (uint8_t)(32 + p), TOA_NPC_SCAB_BUTTON,
                          toa_room_x(TOA_SCABARAS, TOA_SCAB_PADS[p].x - 2),
                          toa_room_y(TOA_SCABARAS, TOA_SCAB_PADS[p].z + 4), NULL, 0, 0, 0);
        } else { /* Obelisks */
            int pool[5] = {0, 1, 3, 4, 5};
            for (int i = 4; i > 0; i--) { int j = toa_rand(w, i + 1); int tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp; }
            for (int i = 0; i < 5; i++) pd->order[i] = (int8_t)pool[i];
            for (int i = 0; i < 6; i++) {
                uint8_t sl = toa_spawn_npc(w, TOA_SCABARAS, (uint8_t)(64 + p * 8 + i),
                                           i == 2 ? TOA_NPC_OBELISK_PUZ_LIT : TOA_NPC_OBELISK_PUZ,
                                           toa_room_x(TOA_SCABARAS, TOA_SCAB_PADS[p].x + TOA_SCAB_OBELISKS[i][0]),
                                           toa_room_y(TOA_SCABARAS, TOA_SCAB_PADS[p].z + TOA_SCAB_OBELISKS[i][1]),
                                           NULL, 1, 0, 0);
                pd->ob_slots[i] = sl;
            }
        }
    }
    for (int z = 24; z <= 40; z++) world_boss_tile_block_set(w, &t->blocks, TOA_SCABARAS, toa_room_x(TOA_SCABARAS, 55), toa_room_y(TOA_SCABARAS, z), 0, 1);
    for (int b = 0; b < 2; b++) {
        for (int i = 0; i < 9; i++) s->memory[b][i] = (int8_t)(i + 1);
        for (int i = 8; i > 0; i--) { int j = toa_rand(w, i + 1); int8_t tmp = s->memory[b][i]; s->memory[b][i] = s->memory[b][j]; s->memory[b][j] = tmp; }
    }
    s->open[0] = s->open[1] = -1;
    int pre = 0;
    while (pre < 4) {
        int n = 1 + toa_rand(w, 9);
        if (s->matched & (1u << n)) continue;
        s->matched |= (uint16_t)(1u << n);
        pre++;
    }
}

static inline void toa_scab_start(World* w) {
    ToaScabarasState* s = &w->toa->scabaras;
    s->start_tick = w->tick;
    s->next_scarabs = w->tick + 33;
}

static inline void toa_scab_simon_push(World* w, int pad) {
    ToaScabPad* pd = &w->toa->scabaras.pads[pad];
    if (pd->kind != 2 || pd->done || !toa_scab_pad_active(&w->toa->scabaras, pad)) return;
    uint16_t used = 0;
    for (int i = 0; i < 5; i++) {
        int p;
        do { p = toa_rand(w, 9); } while (used & (1u << p));
        used |= (uint16_t)(1u << p);
        pd->seq[i] = (int8_t)p;
    }
    pd->shown = 0;
    pd->progress = 0;
    pd->show_at = w->tick + 1;
}

static inline void toa_scab_obelisk_hit(World* w, int pad, int idx) {
    ToaScabPad* pd = &w->toa->scabaras.pads[pad];
    if (pd->done || idx == 2 || !toa_scab_pad_active(&w->toa->scabaras, pad)) return;
    if (!pd->next_rocks) pd->next_rocks = w->tick + 1;
    if (pd->order[pd->next_ob] == idx && !pd->flash_until[idx]) {
        toa_npc_set_form(w, &w->toa->npcs[pd->ob_slots[idx]], TOA_NPC_OBELISK_PUZ_LIT);
        if (++pd->next_ob == 5) toa_scab_solve_pad(w, pad);
        return;
    }
    for (int k = 0; k < pd->next_ob; k++)
        toa_npc_set_form(w, &w->toa->npcs[pd->ob_slots[pd->order[k]]], TOA_NPC_OBELISK_PUZ);
    pd->next_ob = 0;
    toa_npc_set_form(w, &w->toa->npcs[pd->ob_slots[idx]], TOA_NPC_OBELISK_PUZ_LIT);
    pd->flash_until[idx] = w->tick + 2;
}

static inline void toa_scab_step(World* w, uint32_t agent, int x, int z) {
    WorldToa* t = w->toa;
    ToaScabarasState* s = &t->scabaras;
    if (!(t->room_flags[TOA_SCABARAS] & TOA_ROOM_STARTED) || (t->room_flags[TOA_SCABARAS] & TOA_ROOM_COMPLETE)) return;
    int pad = toa_scab_pad_at(x, z);
    if (pad >= 0 && !s->pads[pad].done && toa_scab_pad_active(s, pad)) {
        ToaScabPad* pd = &s->pads[pad];
        if (pd->kind == 0) { /* Lights-out */
            for (int k = 0; k < 8; k++) {
                if (TOA_SCAB_PADS[pad].x + TOA_SCAB_RING[k][0] == x && TOA_SCAB_PADS[pad].z + TOA_SCAB_RING[k][1] == z) {
                    uint8_t mask = (uint8_t)((1u << k) | (1u << ((k + 1) % 8)) | (1u << ((k + 7) % 8)));
                    pd->lit ^= mask;
                    if (pd->lit == 0xFF) toa_scab_solve_pad(w, pad);
                    break;
                }
            }
        } else if (pd->kind == 1) { /* Addition */
            int c = x - TOA_SCAB_PADS[pad].x, r = z - TOA_SCAB_PADS[pad].z;
            if (c >= 0 && c <= 4 && r >= 0 && r <= 4) {
                uint32_t bit = 1u << (r * 5 + c);
                if (!(pd->counted & bit)) {
                    pd->counted |= bit;
                    pd->sum = (uint8_t)(pd->sum + TOA_SCAB_NUMS[r][c]);
                    if (pd->sum == pd->target) toa_scab_solve_pad(w, pad);
                    else if (pd->sum > pd->target) {
                        toa_hit_agent_direct(w, agent, toa_scaled_dmg(t, TOA_SCABARAS, 4 + toa_rand(w, 2)));
                        pd->counted = 0, pd->sum = 0;
                    }
                }
            }
        } else if (pd->kind == 2 && pd->shown > 5 && pd->progress >= 0) { /* Simon */
            for (int i = 0; i < 9; i++) {
                if (TOA_SCAB_PADS[pad].x + TOA_SCAB_DIAMOND[i][0] == x && TOA_SCAB_PADS[pad].z + TOA_SCAB_DIAMOND[i][1] == z) {
                    if (pd->seq[pd->progress] != i) {
                        pd->progress = -1, pd->shown = -1;
                        toa_hit_agent_direct(w, agent, toa_scaled_dmg(t, TOA_SCABARAS, 4 + toa_rand(w, 2)));
                    } else if (++pd->progress >= 5) {
                        toa_scab_solve_pad(w, pad);
                    }
                    break;
                }
            }
        }
    }
    /* Memory plates: x in {49,51,53}, board 0 z in {24,26,28}, board 1 z in {36,38,40} */
    if (x >= 49 && x <= 53 && ((x - 49) & 1) == 0 && !s->answer_at) {
        for (int b = 0; b < 2; b++) {
            int z0 = b ? 36 : 24;
            if (z >= z0 && z <= z0 + 4 && ((z - z0) & 1) == 0) {
                int plate = ((z - z0) / 2) * 3 + (x - 49) / 2;
                int num = s->memory[b][plate];
                if (!(s->matched & (1u << num)) && s->open[b] != plate) {
                    s->open[b] = (int8_t)plate;
                    if (s->open[0] >= 0 && s->open[1] >= 0) s->answer_at = w->tick + 1;
                }
            }
        }
    }
}

static inline void toa_scab_tick(World* w) {
    WorldToa* t = w->toa;
    ToaScabarasState* s = &t->scabaras;
    if (s->complete_at && w->tick >= s->complete_at) {
        s->complete_at = 0;
        for (int i = 0; i < 8; i++)
            if (s->scarab_slots[i] != TOA_NO_SLOT) { toa_despawn_slot(w, s->scarab_slots[i]); s->scarab_slots[i] = TOA_NO_SLOT; }
        toa_complete_room(w, TOA_SCABARAS);
        return;
    }
    for (int p = 0; p < 4; p++) {
        ToaScabPad* pd = &s->pads[p];
        if (pd->kind == 2 && pd->shown >= 0 && pd->shown <= 5 && w->tick >= pd->show_at) {
            pd->shown++;
            pd->show_at = w->tick + 1;
        }
        if (pd->kind == 3) {
            for (int i = 0; i < 6; i++) {
                if (pd->flash_until[i] && w->tick >= pd->flash_until[i]) {
                    pd->flash_until[i] = 0;
                    int lit = 0;
                    for (int k = 0; k < pd->next_ob; k++) if (pd->order[k] == i) lit = 1;
                    if (!lit) toa_npc_set_form(w, &t->npcs[pd->ob_slots[i]], TOA_NPC_OBELISK_PUZ);
                }
            }
            if (!pd->done && pd->next_rocks && w->tick >= pd->next_rocks) {
                pd->next_rocks = w->tick + 6u + (uint32_t)toa_rand(w, 3);
                int dmg = toa_scaled_dmg(t, TOA_SCABARAS, 5);
                for (int k = 0; k < 7; k++)
                    toa_add_hazard(t, TOA_HAZ_STRIKE, TOA_SCABARAS, toa_room_x(TOA_SCABARAS, TOA_SCAB_PADS[p].x + toa_rand(w, 5)),
                                   toa_room_y(TOA_SCABARAS, TOA_SCAB_PADS[p].z - 1 + toa_rand(w, 7)), 0, 0,
                                   w->tick + 2, w->tick + 2, (uint16_t)(dmg * 4 / 5), (uint16_t)dmg);
            }
        }
    }
    if (s->answer_at && w->tick >= s->answer_at) {
        s->answer_at = 0;
        int n0 = s->memory[0][s->open[0]], n1 = s->memory[1][s->open[1]];
        if (n0 == n1) s->matched |= (uint16_t)(1u << n0);
        s->open[0] = s->open[1] = -1;
        if (s->matched == 0x3FEu) {
            for (int z = 24; z <= 40; z++) world_boss_tile_block_set(w, &t->blocks, TOA_SCABARAS, toa_room_x(TOA_SCABARAS, 55), toa_room_y(TOA_SCABARAS, z), 0, 0);
            s->complete_at = w->tick + 1;
        }
    }
    if (w->tick >= s->next_scarabs) {
        s->next_scarabs = w->tick + 27;
        int alive = 0;
        for (int i = 0; i < 8; i++)
            if (s->scarab_slots[i] != TOA_NO_SLOT && t->npcs[s->scarab_slots[i]].active) alive++;
            else s->scarab_slots[i] = TOA_NO_SLOT;
        int east = s->pads[0].done && s->pads[1].done && s->pads[2].done && s->pads[3].done;
        for (int k = 0; k < 2 && alive < 2 * t->party_n && alive < 8; k++) {
            int slot = -1;
            for (int i = 0; i < 8; i++) if (s->scarab_slots[i] == TOA_NO_SLOT) { slot = i; break; }
            if (slot < 0) break;
            int x = east ? 30 + toa_rand(w, 3) : 13 + toa_rand(w, 3);
            int z = ((k & 1) ? 37 : 25) + toa_rand(w, 3);
            s->scarab_slots[slot] = toa_spawn_npc(w, TOA_SCABARAS, 1, TOA_NPC_SCARAB,
                                                  toa_room_x(TOA_SCABARAS, x), toa_room_y(TOA_SCABARAS, z),
                                                  &TOA_STAT_SCARAB, 1, 1, 0);
            s->scarab_attack[slot] = w->tick + 1;
            alive++;
        }
    }
    for (int i = 0; i < 8; i++) {
        if (s->scarab_slots[i] == TOA_NO_SLOT) continue;
        WorldToaNpc* sc = &t->npcs[s->scarab_slots[i]];
        if (!sc->active) { s->scarab_slots[i] = TOA_NO_SLOT; continue; }
        WorldNpc* n = &w->npcs[sc->world_idx];
        int d = 0;
        uint32_t ag = toa_nearest_member(w, TOA_SCABARAS, n->x, n->y, n->size, &d);
        if (ag == WORLD_NO_AGENT) continue;
        if (d > 8) { world_boss_step_toward(w, sc->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0); continue; }
        if (w->tick >= s->scarab_attack[i]) {
            toa_npc_attack_agent(w, sc, ag, ATTACK_STYLE_RANGED, 8, 2, 0);
            s->scarab_attack[i] = w->tick + 4;
        }
    }
}

/* ---- Kephri ---- */

static const int8_t TOA_KEPHRI_SWARMS[8][2] = {{23, 28}, {23, 34}, {27, 40}, {33, 40}, {39, 34}, {39, 28}, {33, 24}, {27, 24}};
static const int8_t TOA_KEPHRI_ARCANE[4][2] = {{36, 25}, {24, 37}, {30, 25}, {36, 37}};
static const int8_t TOA_KEPHRI_EGGS[2][12][2] = {
    {{-4, -4}, {0, -5}, {4, -4}, {-5, 0}, {5, 0}, {-4, 4}, {0, 5}, {4, 4}, {-6, -2}, {6, 2}, {-2, 6}, {2, -6}},
    {{-5, -2}, {-2, -5}, {2, -5}, {5, -2}, {5, 2}, {2, 5}, {-2, 5}, {-5, 2}, {-7, 0}, {7, 0}, {0, 7}, {0, -7}},
};

static inline void toa_kephri_add_blast(ToaKephriState* s, int x, int y, uint8_t r, uint8_t kind, uint32_t land) {
    for (int i = 0; i < 24; i++)
        if (!s->blasts[i].land) { s->blasts[i].land = land, s->blasts[i].x = (int8_t)x, s->blasts[i].y = (int8_t)y, s->blasts[i].radius = r, s->blasts[i].kind = kind; return; }
}

static inline void toa_kephri_enter(World* w) {
    ToaKephriState* s = &w->toa->kephri;
    memset(s, 0, sizeof(*s));
    s->spitting_slot = s->soldier_slot = s->arcane_slot = TOA_NO_SLOT;
}

static inline void toa_kephri_start(World* w) {
    WorldToa* t = w->toa;
    ToaKephriState* s = &t->kephri;
    memset(s, 0, sizeof(*s));
    s->spitting_slot = s->soldier_slot = s->arcane_slot = TOA_NO_SLOT;
    s->start_tick = w->tick;
    s->body = toa_hitpoints(t, TOA_KEPHRI, 80, 1);
    s->next_cast = w->tick + 6;
    s->radials_left = 3;
    uint8_t sl = toa_spawn_npc(w, TOA_KEPHRI, 1, TOA_NPC_KEPHRI, toa_room_x(TOA_KEPHRI, 29), toa_room_y(TOA_KEPHRI, 30),
                               &TOA_STAT_KEPHRI, 1, 1, 1);
    s->pool = t->npcs[sl].max_hp;
}

static inline void toa_kephri_dung_throw(World* w) {
    WorldToa* t = w->toa;
    ToaKephriState* s = &t->kephri;
    uint32_t ag = toa_nearest_member(w, TOA_KEPHRI, toa_room_x(TOA_KEPHRI, 31), toa_room_y(TOA_KEPHRI, 32), 1, NULL);
    if (ag == WORLD_NO_AGENT) return;
    int px = toa_lx(TOA_KEPHRI, w->agents[ag].p.x), py = toa_ly(TOA_KEPHRI, w->agents[ag].p.y);
    int sx = toa_sign(px - 31), sy = toa_sign(py - 32);
    if (!sx && !sy) sx = -1;
    int tx = px, ty = py;
    while (tx + sx >= 23 && tx + sx <= 39 && ty + sy >= 24 && ty + sy <= 40) tx += sx, ty += sy;
    world_agent_place(w, ag, (uint32_t)toa_room_x(TOA_KEPHRI, tx), (uint32_t)toa_room_y(TOA_KEPHRI, ty), 0);
    /* Build dung line from ring 3 out toward (tx, ty) */
    s->line_n = 0;
    int cx = 31 + 3 * sx, cy = 32 + 3 * sy;
    for (int k = 0; k < 12 && s->line_n < 16 && (cx != tx || cy != ty); k++) {
        if (cx >= 23 && cx <= 39 && cy >= 24 && cy <= 40 && !(cx >= 29 && cx < 34 && cy >= 30 && cy < 35))
            s->line_x[s->line_n] = (int8_t)cx, s->line_y[s->line_n++] = (int8_t)cy;
        if (cx != tx) cx += toa_sign(tx - cx);
        if (cy != ty) cy += toa_sign(ty - cy);
    }
    s->land_at = w->tick + 4;
}

static inline void toa_kephri_break_shield(World* w, WorldToaNpc* k) {
    WorldToa* t = w->toa;
    ToaKephriState* s = &t->kephri;
    s->breaks++;
    toa_stop_attackers_of(w, k->world_idx);
    if (s->breaks < 3) {
        s->phase = 1; /* STUN */
        toa_npc_set_form(w, k, TOA_NPC_KEPHRI_STUNNED);
        k->untargetable = 1;
        w->combat.npc[k->world_idx].hp = 1;
        s->heals = 0;
        s->stun_end = w->tick + (s->breaks == 1 ? 54u : 51u);
        s->next_swarm = w->tick + 5;
        s->swarms_out = 0;
        s->next_bomber = w->tick + 5;
        s->release_at = s->strike_at = 0;
        if (s->breaks == 1) {
            s->spitting_slot = toa_spawn_npc(w, TOA_KEPHRI, 5, TOA_NPC_SPITTING, toa_room_x(TOA_KEPHRI, 36), toa_room_y(TOA_KEPHRI, 37), &TOA_STAT_SPITTING, 1, 1, 1);
            s->spit_attack = w->tick + 5;
        } else {
            s->soldier_slot = toa_spawn_npc(w, TOA_KEPHRI, 6, TOA_NPC_SOLDIER, toa_room_x(TOA_KEPHRI, 36), toa_room_y(TOA_KEPHRI, 31), &TOA_STAT_SOLDIER, 1, 1, 1);
            s->soldier_attack = w->tick + 2, s->soldier_heal = w->tick + 4;
            s->arcane_slot = toa_spawn_npc(w, TOA_KEPHRI, 7, TOA_NPC_ARCANE, toa_room_x(TOA_KEPHRI, TOA_KEPHRI_ARCANE[0][0]), toa_room_y(TOA_KEPHRI, TOA_KEPHRI_ARCANE[0][1]), &TOA_STAT_ARCANE, 1, 1, 1);
            s->arcane_post = 0, s->arcane_rings = 0, s->arcane_ring = w->tick + 5;
        }
        return;
    }
    /* Third break: enraged body phase! */
    s->phase = 2; /* ENRAGED */
    toa_npc_set_form(w, k, TOA_NPC_KEPHRI_ENRAGED);
    k->max_hp = (uint16_t)s->body;
    w->combat.npc[k->world_idx].hp = (uint16_t)s->body;
    toa_kephri_dung_throw(w);
    s->next_cast = w->tick + 8;
    s->radials_left = 2;
}

static inline void toa_kephri_tick(World* w) {
    WorldToa* t = w->toa;
    ToaKephriState* s = &t->kephri;
    WorldToaNpc* k = toa_find_npc(w, TOA_KEPHRI, 1);
    if (!k) return;
    if (s->phase == 3) { /* DEAD */
        if (w->tick < s->dead_at) return;
        toa_despawn_room_npcs(w, TOA_KEPHRI);
        world_boss_tile_block_clear(w, &t->blocks, TOA_KEPHRI);
        toa_complete_room(w, TOA_KEPHRI);
        return;
    }
    /* Blasts */
    for (int i = 0; i < 24; i++) {
        if (!s->blasts[i].land || w->tick < s->blasts[i].land) continue;
        for (int m = 0; m < t->party_n; m++) {
            if (t->party[m].ghost) continue;
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_KEPHRI) continue;
            int dx = abs(toa_lx(TOA_KEPHRI, a->p.x) - s->blasts[i].x);
            int dy = abs(toa_ly(TOA_KEPHRI, a->p.y) - s->blasts[i].y);
            if (dx <= s->blasts[i].radius && dy <= s->blasts[i].radius) {
                int dmg = 1 + toa_rand(w, toa_scaled_dmg(t, TOA_KEPHRI, s->blasts[i].kind == 3 ? 10 : 24));
                if (s->blasts[i].kind != 3 && (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC))) dmg = dmg * 34 / 100;
                toa_hit_agent_direct(w, t->party[m].agent, dmg);
            }
        }
        s->blasts[i].land = 0;
    }
    /* Dung line landing */
    if (s->land_at && w->tick >= s->land_at) {
        s->land_at = 0;
        for (int i = 0; i < s->line_n && s->dung_n < 96; i++) {
            int dx = s->line_x[i], dy = s->line_y[i];
            s->dung_x[s->dung_n] = (int8_t)dx, s->dung_y[s->dung_n++] = (int8_t)dy;
            world_boss_tile_block_set(w, &t->blocks, TOA_KEPHRI, toa_room_x(TOA_KEPHRI, dx), toa_room_y(TOA_KEPHRI, dy), 0, 1);
            for (int m = 0; m < t->party_n; m++) {
                WorldAgent* a = &w->agents[t->party[m].agent];
                if (a->placed && toa_lx(TOA_KEPHRI, a->p.x) == dx && toa_ly(TOA_KEPHRI, a->p.y) == dy)
                    toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_KEPHRI, 8));
            }
        }
    }
    /* Eggs landing & ticking */
    if (s->eggs_land_at && w->tick >= s->eggs_land_at) {
        s->eggs_land_at = 0;
        int hatch = toa_inv(t, TOA_INV_LIVELY_LARVAE) ? 3 + toa_rand(w, 4) : 2;
        uint8_t is_h[12] = {0};
        for (int n = 0; n < hatch; n++) { int idx = toa_rand(w, 12); while (is_h[idx]) idx = (idx + 1) % 12; is_h[idx] = 1; }
        for (int i = 0; i < 12; i++) {
            if (s->eggs[i].active) continue;
            int ex = 31 + TOA_KEPHRI_EGGS[s->egg_layout][i][0], ey = 32 + TOA_KEPHRI_EGGS[s->egg_layout][i][1];
            uint8_t sl = toa_spawn_npc(w, TOA_KEPHRI, 3, is_h[i] ? TOA_NPC_EGG_HATCH : TOA_NPC_EGG_EXPLODE,
                                       toa_room_x(TOA_KEPHRI, ex), toa_room_y(TOA_KEPHRI, ey), &TOA_STAT_EGG, 1, 0, 0);
            t->npcs[sl].force_max = 1;
            s->eggs[i].slot = sl, s->eggs[i].hatch = is_h[i], s->eggs[i].landed = w->tick, s->eggs[i].active = 1;
        }
    }
    for (int i = 0; i < 12; i++) {
        if (!s->eggs[i].active) continue;
        WorldToaNpc* e = &t->npcs[s->eggs[i].slot];
        if (!e->active) { s->eggs[i].active = 0; continue; }
        if (w->tick >= s->eggs[i].landed + 15) {
            int ex = toa_lx(TOA_KEPHRI, w->npcs[e->world_idx].x), ey = toa_ly(TOA_KEPHRI, w->npcs[e->world_idx].y);
            if (s->eggs[i].hatch) {
                for (int j = 0; j < 12; j++) {
                    if (s->agile[j].active) continue;
                    s->agile[j].slot = toa_spawn_npc(w, TOA_KEPHRI, 4, TOA_NPC_AGILE, toa_room_x(TOA_KEPHRI, ex), toa_room_y(TOA_KEPHRI, ey), &TOA_STAT_AGILE, 1, 0, 0);
                    s->agile[j].next_attack = w->tick + 4, s->agile[j].active = 1;
                    break;
                }
            } else {
                toa_kephri_add_blast(s, ex, ey, 1, 3, w->tick);
            }
            toa_despawn_slot(w, s->eggs[i].slot);
            s->eggs[i].active = 0;
        }
    }
    /* Agile scarabs */
    for (int i = 0; i < 12; i++) {
        if (!s->agile[i].active) continue;
        WorldToaNpc* ag_n = &t->npcs[s->agile[i].slot];
        if (!ag_n->active) { s->agile[i].active = 0; continue; }
        WorldNpc* n = &w->npcs[ag_n->world_idx];
        int d = 0;
        uint32_t target = toa_nearest_member(w, TOA_KEPHRI, n->x, n->y, 1, &d);
        if (target != WORLD_NO_AGENT && d <= 10 && w->tick >= s->agile[i].next_attack) {
            toa_npc_attack_agent(w, ag_n, target, ATTACK_STYLE_RANGED, 5, 2, 0);
            s->agile[i].next_attack = w->tick + 4;
        }
    }
    /* Guardians: Spitting, Soldier, Arcane */
    if (s->spitting_slot != TOA_NO_SLOT && t->npcs[s->spitting_slot].active) {
        WorldToaNpc* sp = &t->npcs[s->spitting_slot];
        int d = 0;
        uint32_t ag = toa_nearest_member(w, TOA_KEPHRI, w->npcs[sp->world_idx].x, w->npcs[sp->world_idx].y, 3, &d);
        if (ag != WORLD_NO_AGENT && d <= 12 && w->tick >= s->spit_attack) {
            toa_npc_attack_agent(w, sp, ag, ATTACK_STYLE_RANGED, toa_scaled_dmg(t, TOA_KEPHRI, 10), 2, 20);
            s->spit_attack = w->tick + 3;
        }
    } else s->spitting_slot = TOA_NO_SLOT;
    if (s->soldier_slot != TOA_NO_SLOT && t->npcs[s->soldier_slot].active) {
        WorldToaNpc* sol = &t->npcs[s->soldier_slot];
        int d = 0;
        uint32_t ag = toa_nearest_member(w, TOA_KEPHRI, w->npcs[sol->world_idx].x, w->npcs[sol->world_idx].y, 3, &d);
        if (ag != WORLD_NO_AGENT) {
            if (d > 1) world_boss_step_toward(w, sol->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
            else if (w->tick >= s->soldier_attack) {
                toa_npc_attack_agent(w, sol, ag, ATTACK_STYLE_MELEE, toa_scaled_dmg(t, TOA_KEPHRI, 17), 1, 0);
                s->soldier_attack = w->tick + 7;
            }
        }
        if (w->tick >= s->soldier_heal) {
            s->soldier_heal = w->tick + 4;
            if (s->phase == 1) s->heals += 6;
            else {
                int top = s->phase == 2 ? s->body : s->pool * 115 / 100;
                world_boss_heal_npc(w, k->world_idx, 6, top);
            }
        }
    } else s->soldier_slot = TOA_NO_SLOT;
    if (s->arcane_slot != TOA_NO_SLOT && t->npcs[s->arcane_slot].active) {
        WorldToaNpc* arc = &t->npcs[s->arcane_slot];
        if (w->tick >= s->arcane_ring) {
            s->arcane_ring = w->tick + 3;
            if (++s->arcane_rings >= 8) {
                for (int m = 0; m < t->party_n; m++) {
                    if (t->party[m].ghost) continue;
                    WorldAgent* a = &w->agents[t->party[m].agent];
                    if (a->placed && toa_room_at(a->p.x, a->p.y, a->plane) == TOA_KEPHRI) {
                        int dmg = 1 + toa_rand(w, 65);
                        if (a->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC)) dmg = dmg * 34 / 100;
                        toa_hit_agent_direct(w, t->party[m].agent, dmg);
                    }
                }
                s->arcane_rings = 0;
                s->arcane_post = (uint8_t)((s->arcane_post + 1) % 4);
                world_boss_move_npc(w, arc->world_idx, toa_room_x(TOA_KEPHRI, TOA_KEPHRI_ARCANE[s->arcane_post][0]),
                                    toa_room_y(TOA_KEPHRI, TOA_KEPHRI_ARCANE[s->arcane_post][1]), 0);
                s->arcane_ring = w->tick + 5;
            }
        }
    } else s->arcane_slot = TOA_NO_SLOT;

    /* Stun phase: swarms & bombers */
    if (s->phase == 1) {
        if (w->tick >= s->next_swarm && w->tick + 3 < s->stun_end) {
            s->swarm_point = (uint8_t)((s->swarm_point + 1 + toa_rand(w, 2)) % 8);
            for (int i = 0; i < 16; i++) {
                if (s->swarms[i].active) continue;
                s->swarms[i].slot = toa_spawn_npc(w, TOA_KEPHRI, 2, TOA_NPC_SWARM,
                                                  toa_room_x(TOA_KEPHRI, TOA_KEPHRI_SWARMS[s->swarm_point][0]),
                                                  toa_room_y(TOA_KEPHRI, TOA_KEPHRI_SWARMS[s->swarm_point][1]),
                                                  &TOA_STAT_SWARM, 1, 0, 0);
                s->swarms[i].rose = w->tick, s->swarms[i].active = 1;
                break;
            }
            s->swarms_out++;
            s->next_swarm = w->tick + (s->swarms_out < 4 ? 4u : s->swarms_out < 8 ? 3u : 2u);
        }
        for (int i = 0; i < 16; i++) {
            if (!s->swarms[i].active) continue;
            WorldToaNpc* sw = &t->npcs[s->swarms[i].slot];
            if (!sw->active) { s->swarms[i].active = 0; continue; }
            uint32_t age = w->tick - s->swarms[i].rose;
            if (age >= 10) {
                s->heals += s->pool * 11 / 100;
                toa_despawn_slot(w, s->swarms[i].slot);
                s->swarms[i].active = 0;
            } else if (age >= 3) {
                world_boss_step_toward(w, sw->world_idx, toa_room_x(TOA_KEPHRI, 31), toa_room_y(TOA_KEPHRI, 32), 0, 1);
            }
        }
        if (s->next_bomber && w->tick >= s->next_bomber) {
            s->next_bomber = w->tick + 12;
            uint32_t ag = toa_nearest_member(w, TOA_KEPHRI, toa_room_x(TOA_KEPHRI, 31), toa_room_y(TOA_KEPHRI, 32), 5, NULL);
            if (ag != WORLD_NO_AGENT)
                toa_kephri_add_blast(s, toa_lx(TOA_KEPHRI, w->agents[ag].p.x), toa_ly(TOA_KEPHRI, w->agents[ag].p.y),
                                     toa_inv(t, TOA_INV_AERIAL_ASSAULT) ? 1 : 0, 2, w->tick + 4);
        }
        if (w->tick >= s->stun_end) {
            for (int i = 0; i < 16; i++)
                if (s->swarms[i].active) { toa_despawn_slot(w, s->swarms[i].slot); s->swarms[i].active = 0; }
            s->phase = 0;
            toa_npc_set_form(w, k, TOA_NPC_KEPHRI);
            k->untargetable = 0;
            int sh = 1 + s->heals, cap = s->pool * 115 / 100;
            w->combat.npc[k->world_idx].hp = (uint16_t)(sh > cap ? cap : sh);
            s->next_cast = w->tick + 7;
            s->radials_left = 4;
        }
        return;
    }
    /* Active Kephri casts: fireballs / dung / eggs */
    if (s->release_at && w->tick >= s->release_at) {
        s->release_at = 0;
        int lv = toa_path_level(t, TOA_KEPHRI);
        uint32_t fl = lv >= 3 ? 2u : lv == 2 ? 3u : 4u;
        uint8_t r = toa_inv(t, TOA_INV_AERIAL_ASSAULT) ? 1 : 0;
        for (int m = 0; m < t->party_n; m++) {
            if (t->party[m].ghost) continue;
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (a->placed && toa_room_at(a->p.x, a->p.y, a->plane) == TOA_KEPHRI)
                toa_kephri_add_blast(s, toa_lx(TOA_KEPHRI, a->p.x), toa_ly(TOA_KEPHRI, a->p.y), r, 1, w->tick + fl);
        }
    }
    if (s->strike_at && w->tick >= s->strike_at) {
        s->strike_at = 0;
        toa_kephri_dung_throw(w);
    }
    if (w->tick >= s->next_cast) {
        if (s->radials_left > 0) {
            s->radials_left--;
            s->release_at = w->tick + 3;
            s->next_cast = w->tick + 6;
        } else {
            int live_ag = 0;
            for (int i = 0; i < 12; i++) if (s->agile[i].active) live_ag++;
            s->radials_left = s->phase == 2 ? 2 : 5;
            if (s->next_is_eggs && live_ag <= 4) {
                s->egg_layout = (uint8_t)toa_rand(w, 2);
                s->eggs_land_at = w->tick + 4;
                s->next_is_eggs = 0;
                s->next_cast = w->tick + 6;
            } else {
                s->strike_at = w->tick + 5;
                s->next_is_eggs = 1;
                s->next_cast = s->strike_at + 8;
            }
        }
    }
}

/* ============================================================================
   PATH 3: APMEKEN (BABOON WAVES) & BA-BA
   ============================================================================ */

static const struct { uint16_t sm, lg; int8_t hp_s, hp_l, max_s, max_l, reach, rate, style, counter; } TOA_BAB_KINDS[7] = {
    /* 0 Brawler  */ {TOA_NPC_BRAWLER, TOA_NPC_BRAWLER_L, 25, 30, 5, 7, 1, 4, ATTACK_STYLE_MELEE,  ATTACK_STYLE_MAGIC},
    /* 1 Thrower  */ {TOA_NPC_THROWER, TOA_NPC_THROWER_L, 30, 35, 5, 7, 5, 4, ATTACK_STYLE_RANGED, ATTACK_STYLE_MELEE},
    /* 2 Mage     */ {TOA_NPC_MAGE,    TOA_NPC_MAGE_L,    20, 25, 5, 7, 5, 4, ATTACK_STYLE_MAGIC,  ATTACK_STYLE_RANGED},
    /* 3 Shaman   */ {TOA_NPC_SHAMAN,  TOA_NPC_SHAMAN,    16, 16, 7, 7, 7, 8, ATTACK_STYLE_MAGIC,  ATTACK_STYLE_RANGED},
    /* 4 Thrall   */ {TOA_NPC_THRALL,  TOA_NPC_THRALL,     2,  2, 5, 5, 1, 4, ATTACK_STYLE_MELEE,  ATTACK_STYLE_NONE},
    /* 5 Volatile */ {TOA_NPC_VOLATILE,TOA_NPC_VOLATILE,   8,  8, 0, 0, 1, 0, ATTACK_STYLE_NONE,   ATTACK_STYLE_RANGED},
    /* 6 Cursed   */ {TOA_NPC_CURSED,  TOA_NPC_CURSED,    10, 10, 0, 0, 0, 0, ATTACK_STYLE_NONE,   ATTACK_STYLE_RANGED},
};
static const int8_t TOA_APM_WAVES[8][6] = {
    {0, 0, 3, -1, -1, -1},
    {1, 1, 5, -1, -1, -1},
    {2, 2, 6, -1, -1, -1},
    {51, 51, 6, 5, 100, -1},
    {52, 52, 5, 3, 100, -1},
    {50, 50, 3, 6, 100, -1},
    {50, 51, 3, 6, 6, -1},
    {3, 5, 5, 100, 100, -1},
};
static const int8_t TOA_APM_HOLES[6][2] = {{24, 24}, {32, 24}, {40, 24}, {24, 40}, {32, 40}, {40, 40}};
static const int8_t TOA_APM_VENTS[4][2] = {{24, 28}, {24, 36}, {40, 28}, {40, 36}};

static inline void toa_apm_spawn_baboon(World* w, int kind, int large, int lx, int ly, int wave) {
    WorldToa* t = w->toa;
    ToaApmekenState* s = &t->apmeken;
    int slot = -1;
    for (int i = 0; i < 32; i++) if (!s->baboons[i].active) { slot = i; break; }
    if (slot < 0) return;
    ToaStats st = {.hp = (int16_t)(kind == 4 ? 2 * toa_raid_factor(t) / 1000 : (large ? TOA_BAB_KINDS[kind].hp_l : TOA_BAB_KINDS[kind].hp_s)),
                   .att = (int16_t)(large ? 60 : 40), .str = (int16_t)(large ? 60 : 40), .def = (int16_t)(large ? 20 : 12), .mag = 40, .rng = 40,
                   .att_melee = 20, .att_ranged = 20, .att_magic = 20, .size = 1};
    int ctr = TOA_BAB_KINDS[kind].counter;
    st.def_stab = st.def_slash = st.def_crush = st.def_ranged = st.def_magic = ctr == ATTACK_STYLE_NONE ? 0 : 900;
    if (ctr == ATTACK_STYLE_MAGIC) st.def_magic = -60;
    else if (ctr == ATTACK_STYLE_RANGED) st.def_ranged = -50;
    else if (ctr == ATTACK_STYLE_MELEE) st.def_stab = st.def_slash = st.def_crush = -50;
    uint16_t nid = large ? TOA_BAB_KINDS[kind].lg : TOA_BAB_KINDS[kind].sm;
    uint8_t ns = toa_spawn_npc(w, TOA_APMEKEN, 1, nid, toa_room_x(TOA_APMEKEN, lx), toa_room_y(TOA_APMEKEN, ly), &st, 1, 0, 0);
    t->npcs[ns].aux = (uint8_t)slot;
    s->baboons[slot].slot = ns, s->baboons[slot].kind = (uint8_t)kind, s->baboons[slot].large = (uint8_t)large;
    s->baboons[slot].wave = (uint8_t)wave, s->baboons[slot].active = 1;
    s->baboons[slot].last_x = (int8_t)lx, s->baboons[slot].last_y = (int8_t)ly;
    s->baboons[slot].next_attack = w->tick + 2, s->baboons[slot].fuse_at = 0;
}

static inline void toa_apm_spawn_wave(World* w) {
    ToaApmekenState* s = &w->toa->apmeken;
    if (s->waves_out >= 8) return;
    uint8_t used[6] = {0};
    for (int i = 0; i < 6 && TOA_APM_WAVES[s->waves_out][i] >= 0; i++) {
        int v = TOA_APM_WAVES[s->waves_out][i], large = 0, kind = v;
        if (v == 100) { static const int8_t R[3] = {3, 5, 6}; kind = R[toa_rand(w, 3)]; }
        else if (v >= 50) { kind = v - 50; large = 1; }
        int h = toa_rand(w, 6);
        for (int k = 0; k < 6 && used[h]; k++) h = (h + 1) % 6;
        used[h] = 1;
        toa_apm_spawn_baboon(w, kind, large, TOA_APM_HOLES[h][0], TOA_APM_HOLES[h][1], 1);
    }
    s->waves_out++;
    s->last_wave = w->tick;
}

static inline void toa_apm_enter(World* w) { memset(&w->toa->apmeken, 0, sizeof(ToaApmekenState)); }
static inline void toa_apm_start(World* w) {
    ToaApmekenState* s = &w->toa->apmeken;
    s->start_tick = w->tick;
    s->next_sight = w->tick + 30;
}

static inline void toa_apm_fix_sight(World* w, uint32_t agent, uint8_t fault) {
    ToaApmekenState* s = &w->toa->apmeken;
    if (s->sight == fault && !s->fixed) { s->fixed = 1; toa_add_points(w->toa, agent, 250); return; }
    if (s->sight != fault) toa_hit_agent_direct(w, agent, 20);
}

static inline void toa_apm_tick(World* w) {
    WorldToa* t = w->toa;
    ToaApmekenState* s = &t->apmeken;
    /* Waves */
    int live_wave = 0, live_any = 0, thralls = 0;
    for (int i = 0; i < 32; i++) {
        if (!s->baboons[i].active) continue;
        if (!t->npcs[s->baboons[i].slot].active) { s->baboons[i].active = 0; continue; }
        live_any++;
        if (s->baboons[i].wave) live_wave++;
        if (s->baboons[i].kind == 4) thralls++;
    }
    if (s->waves_out == 0 && w->tick >= s->start_tick + 16) toa_apm_spawn_wave(w);
    else if (s->waves_out > 0 && s->waves_out < 8 && w->tick >= s->last_wave + 4 && live_wave <= (s->waves_out == 7 ? 3 : 2))
        toa_apm_spawn_wave(w);
    if (s->waves_out == 8 && live_any == 0) {
        s->sight = 0;
        memset(s->venom, 0, sizeof(s->venom));
        toa_complete_room(w, TOA_APMEKEN);
        return;
    }
    /* Baboons */
    for (int i = 0; i < 32; i++) {
        if (!s->baboons[i].active) continue;
        WorldToaNpc* bn = &t->npcs[s->baboons[i].slot];
        WorldNpc* n = &w->npcs[bn->world_idx];
        int kind = s->baboons[i].kind;
        int d = 0;
        uint32_t ag = toa_nearest_member(w, TOA_APMEKEN, n->x, n->y, 1, &d);
        if (kind == 6) { /* Cursed leaves venom */
            int lx = toa_lx(TOA_APMEKEN, n->x), ly = toa_ly(TOA_APMEKEN, n->y);
            if (lx != s->baboons[i].last_x || ly != s->baboons[i].last_y) {
                for (int v = 0; v < 48; v++)
                    if (!s->venom[v].until) { s->venom[v].x = s->baboons[i].last_x, s->venom[v].y = s->baboons[i].last_y, s->venom[v].until = w->tick + 30; break; }
                s->baboons[i].last_x = (int8_t)lx, s->baboons[i].last_y = (int8_t)ly;
            }
            world_boss_step_toward(w, bn->world_idx, toa_room_x(TOA_APMEKEN, 22 + toa_rand(w, 21)), toa_room_y(TOA_APMEKEN, 22 + toa_rand(w, 21)), 0, 0);
            continue;
        }
        if (kind == 5) { /* Volatile */
            if (s->baboons[i].fuse_at) {
                if (w->tick >= s->baboons[i].fuse_at) {
                    int left = w->combat.npc[bn->world_idx].hp;
                    for (int m = 0; m < t->party_n; m++) {
                        WorldAgent* a = &w->agents[t->party[m].agent];
                        if (!t->party[m].ghost && a->placed && abs((int)a->p.x - (int)n->x) <= 1 && abs((int)a->p.y - (int)n->y) <= 1)
                            toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_APMEKEN, left + 4));
                    }
                    toa_despawn_slot(w, s->baboons[i].slot);
                    s->baboons[i].active = 0;
                }
            } else if (ag != WORLD_NO_AGENT) {
                if (d <= 1) s->baboons[i].fuse_at = w->tick + 4;
                else world_boss_step_toward(w, bn->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
            }
            continue;
        }
        if (ag == WORLD_NO_AGENT) continue;
        int reach = TOA_BAB_KINDS[kind].reach;
        if (d > reach) world_boss_step_toward(w, bn->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
        else if (w->tick >= s->baboons[i].next_attack) {
            if (kind == 3 && thralls < 4) {
                toa_apm_spawn_baboon(w, 4, 0, toa_lx(TOA_APMEKEN, n->x), toa_ly(TOA_APMEKEN, n->y), 0);
                thralls++;
            } else {
                int mx = toa_scaled_dmg(t, TOA_APMEKEN, s->baboons[i].large ? TOA_BAB_KINDS[kind].max_l : TOA_BAB_KINDS[kind].max_s);
                toa_npc_attack_agent(w, bn, ag, TOA_BAB_KINDS[kind].style, mx, TOA_BAB_KINDS[kind].style == ATTACK_STYLE_MELEE ? 1 : 3, 0);
            }
            s->baboons[i].next_attack = w->tick + (uint32_t)TOA_BAB_KINDS[kind].rate;
        }
    }
    /* Venom pools */
    for (int v = 0; v < 48; v++) if (s->venom[v].until && w->tick >= s->venom[v].until) s->venom[v].until = 0;
    for (int m = 0; m < t->party_n; m++) {
        ToaMember* pm = &t->party[m];
        if (pm->ghost) continue;
        WorldAgent* a = &w->agents[pm->agent];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_APMEKEN) { pm->venom_ticks = 0; continue; }
        int lx = toa_lx(TOA_APMEKEN, a->p.x), ly = toa_ly(TOA_APMEKEN, a->p.y), in_v = 0;
        for (int v = 0; v < 48; v++) if (s->venom[v].until && s->venom[v].x == lx && s->venom[v].y == ly) { in_v = 1; break; }
        if (!in_v) { pm->venom_ticks = 0; continue; }
        toa_hit_agent_direct(w, pm->agent, 6 + 2 * (pm->venom_ticks < 5 ? pm->venom_ticks : 5));
        if (pm->venom_ticks < 5) pm->venom_ticks++;
    }
    /* Apmeken's Sight */
    if (s->sight && w->tick >= s->sight_due) {
        if (!s->fixed)
            for (int m = 0; m < t->party_n; m++)
                if (!t->party[m].ghost && toa_room_at(w->agents[t->party[m].agent].p.x, w->agents[t->party[m].agent].p.y, w->agents[t->party[m].agent].plane) == TOA_APMEKEN)
                    toa_hit_agent_direct(w, t->party[m].agent, 20);
        s->sight = 0;
    }
    if (w->tick >= s->next_sight) {
        s->sight = (uint8_t)(toa_rand(w, 2) ? 2 : 1); /* 1 fumes, 2 roof */
        s->sight_due = w->tick + 20;
        s->fixed = 0;
        s->next_sight = w->tick + (uint32_t)(50 - 2 * (s->waves_out / 2));
    }
}

/* ---- Ba-Ba ---- */

static const int8_t TOA_BABA_COFFINS[8][2] = {{27, 24}, {32, 24}, {37, 24}, {42, 24}, {27, 40}, {32, 40}, {37, 40}, {42, 40}};
static const uint8_t TOA_BABA_CYCLE[5] = {1, 2, 0, 3, 0}; /* 0 swing, 1 rocks, 2 shockwave, 3 throw */

static inline void toa_baba_remove_rubble(World* w, int idx) {
    ToaBabaState* s = &w->toa->baba;
    if (!s->rubble[idx].active) return;
    toa_despawn_slot(w, s->rubble[idx].slot);
    for (int dx = 0; dx < 3; dx++)
        for (int dy = 0; dy < 3; dy++)
            world_boss_tile_block_set(w, &w->toa->blocks, TOA_BABA, toa_room_x(TOA_BABA, s->rubble[idx].x + dx), toa_room_y(TOA_BABA, s->rubble[idx].y + dy), 0, 0);
    s->rubble[idx].active = 0;
}

static inline void toa_baba_enter(World* w) {
    memset(&w->toa->baba, 0, sizeof(ToaBabaState));
    w->toa->baba.goer_slot = TOA_NO_SLOT;
}

static inline void toa_baba_start(World* w) {
    ToaBabaState* s = &w->toa->baba;
    memset(s, 0, sizeof(*s));
    s->goer_slot = TOA_NO_SLOT;
    s->start_tick = w->tick;
    s->turn_index = -1;
    s->next_turn = w->tick + 6;
    s->rubble_x[0] = s->rubble_x[1] = -1;
    toa_spawn_npc(w, TOA_BABA, 1, TOA_NPC_BABA, toa_room_x(TOA_BABA, 39), toa_room_y(TOA_BABA, 30), &TOA_STAT_BABA, 1, 1, 1);
}

static inline void toa_baba_tick(World* w) {
    WorldToa* t = w->toa;
    ToaBabaState* s = &t->baba;
    if (s->dead_at) {
        if (w->tick >= s->dead_at) {
            s->dead_at = 0;
            toa_despawn_room_npcs(w, TOA_BABA);
            world_boss_tile_block_clear(w, &t->blocks, TOA_BABA);
            toa_complete_room(w, TOA_BABA);
        }
        return;
    }
    WorldToaNpc* baba = toa_find_npc(w, TOA_BABA, 1);
    if (!baba) return;
    uint16_t bhp = w->combat.npc[baba->world_idx].hp;

    for (int m = 0; m < t->party_n; m++) {
        if (s->knock_hit[m] && w->tick >= s->knock_hit[m]) { s->knock_hit[m] = 0; toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_BABA, 14)); }
        if (s->slip_at[m] && w->tick >= s->slip_at[m]) { s->slip_at[m] = 0; toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_BABA, 10)); }
    }
    /* Falling rocks + rubble landing */
    if (s->rocks_land && w->tick >= s->rocks_land) {
        s->rocks_land = 0;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && a->placed && toa_lx(TOA_BABA, a->p.x) == s->rock_x && toa_ly(TOA_BABA, a->p.y) == s->rock_y)
                toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_BABA, 10));
        }
        for (int i = 0; i < 2; i++) {
            int rx = s->rubble_x[i], ry = s->rubble_y[i];
            if (rx < 0) continue;
            for (int r = 0; r < 8; r++) {
                if (s->rubble[r].active) continue;
                ToaStats rst = {.hp = 10, .size = 3};
                s->rubble[r].slot = toa_spawn_npc(w, TOA_BABA, 2, TOA_NPC_RUBBLE, toa_room_x(TOA_BABA, rx), toa_room_y(TOA_BABA, ry), &rst, 0, 0, 0);
                s->rubble[r].x = (int8_t)rx, s->rubble[r].y = (int8_t)ry, s->rubble[r].active = 1;
                for (int dx = 0; dx < 3; dx++)
                    for (int dy = 0; dy < 3; dy++)
                        world_boss_tile_block_set(w, &t->blocks, TOA_BABA, toa_room_x(TOA_BABA, rx + dx), toa_room_y(TOA_BABA, ry + dy), 0, 1);
                break;
            }
        }
    }
    /* Shockwave */
    if (s->shock_land && w->tick >= s->shock_land) {
        s->shock_land = 0;
        int rad = s->shock_large ? 2 : 1;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (t->party[m].ghost || !a->placed || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_BABA) continue;
            int adx = abs(toa_lx(TOA_BABA, a->p.x) - s->shock_x), ady = abs(toa_ly(TOA_BABA, a->p.y) - s->shock_y);
            if ((adx <= rad && ady <= rad) || (adx == rad + 1 && ady == 0) || (adx == 0 && ady == rad + 1)) {
                int d = adx > ady ? adx : ady;
                toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_BABA, 20) * (10 - d) / 10);
            }
        }
    }
    /* Boulder throw (rubble shields to 1/8, closed coffin/baboon halves) */
    if (s->throw_land && w->tick >= s->throw_land) {
        s->throw_land = 0;
        int dmg = toa_scaled_dmg(t, TOA_BABA, 22);
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (t->party[m].ghost || !a->placed || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_BABA) continue;
            int px = toa_lx(TOA_BABA, a->p.x), py = toa_ly(TOA_BABA, a->p.y), hit_d = dmg;
            for (int r = 0; r < 8; r++) {
                if (!s->rubble[r].active) continue;
                if (encounter_rect_distance(s->rubble[r].x, s->rubble[r].y, 3, px, py, 1) == 1) {
                    toa_baba_remove_rubble(w, r);
                    hit_d = dmg / 8;
                    break;
                }
            }
            if (hit_d == dmg) {
                for (int c = 0; c < 8; c++)
                    if (!s->fire_at[c] && encounter_rect_distance(TOA_BABA_COFFINS[c][0], TOA_BABA_COFFINS[c][1], 1, px, py, 1) == 1)
                        { hit_d = dmg / 2; break; }
            }
            toa_hit_agent_direct(w, t->party[m].agent, hit_d);
        }
    }
    /* Rolling boulders */
    for (int b = 0; b < 20; b++) {
        if (!s->boulders[b].active) continue;
        if (s->boulders[b].weak && (s->boulders[b].weak_slot == TOA_NO_SLOT || !t->npcs[s->boulders[b].weak_slot].active)) {
            s->boulders[b].active = 0;
            continue;
        }
        if (w->tick >= s->boulders[b].gone) {
            if (s->boulders[b].weak && s->boulders[b].weak_slot != TOA_NO_SLOT) toa_despawn_slot(w, s->boulders[b].weak_slot);
            s->boulders[b].active = 0;
            continue;
        }
        if (s->boulders[b].x > 22) s->boulders[b].x--;
        int bx = s->boulders[b].x, by = 25 + 3 * s->boulders[b].lane;
        if (s->boulders[b].weak && s->boulders[b].weak_slot != TOA_NO_SLOT)
            world_boss_move_npc(w, t->npcs[s->boulders[b].weak_slot].world_idx, toa_room_x(TOA_BABA, bx), toa_room_y(TOA_BABA, by), 0);
        for (int m = 0; m < t->party_n; m++) {
            if (t->party[m].ghost || s->boulders[b].struck) continue;
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || toa_room_at(a->p.x, a->p.y, a->plane) != TOA_BABA) continue;
            int px = toa_lx(TOA_BABA, a->p.x), py = toa_ly(TOA_BABA, a->p.y);
            if (px >= bx && px <= bx + 1 && py >= by && py <= by + 2) {
                s->boulders[b].struck = 1;
                int tx = px - 6 < 22 ? 22 : px - 6;
                world_agent_place(w, t->party[m].agent, (uint32_t)toa_room_x(TOA_BABA, tx), (uint32_t)a->p.y, 0);
                s->knock_hit[m] = w->tick + 1;
            }
        }
    }
    /* Baboon summons & Sarcophagi */
    if (!s->summoning && bhp * 4 <= baba->max_hp * 3) { s->summoning = 1; s->next_summon = w->tick; }
    if (s->summoning && w->tick >= s->next_summon) {
        s->next_summon = w->tick + 200u + (uint32_t)toa_rand(w, 40);
        WorldNpc* bn = &w->npcs[baba->world_idx];
        int bx = toa_lx(TOA_BABA, bn->x), by = toa_ly(TOA_BABA, bn->y);
        for (int k = 0; k < 2; k++) {
            for (int i = 0; i < 8; i++) {
                if (s->baboons[i].active) continue;
                int sx = toa_clamp(bx - 1 + k * 2, 22, 42), sy = toa_clamp(by + toa_rand(w, 5), 25, 39);
                uint8_t sl = toa_spawn_npc(w, TOA_BABA, 4, TOA_NPC_BABOON_B, toa_room_x(TOA_BABA, sx), toa_room_y(TOA_BABA, sy), &TOA_STAT_BABOON_B, 1, 0, 0);
                t->npcs[sl].force_max = 1;
                s->baboons[i].slot = sl, s->baboons[i].throws = 0, s->baboons[i].next_throw = w->tick + 4, s->baboons[i].active = 1;
                break;
            }
        }
        s->goer_chosen = 0;
    }
    for (int i = 0; i < 8; i++) {
        if (!s->baboons[i].active) continue;
        WorldToaNpc* ba = &t->npcs[s->baboons[i].slot];
        if (!ba->active) { if (s->goer_slot == s->baboons[i].slot) s->goer_slot = TOA_NO_SLOT; s->baboons[i].active = 0; continue; }
        if (s->goer_slot == s->baboons[i].slot) {
            int c = s->goer_coffin, cx = TOA_BABA_COFFINS[c][0], cy = TOA_BABA_COFFINS[c][1], ty = cy < 32 ? cy + 1 : cy - 1;
            WorldNpc* n = &w->npcs[ba->world_idx];
            if (toa_lx(TOA_BABA, n->x) != cx || toa_ly(TOA_BABA, n->y) != ty)
                world_boss_step_toward(w, ba->world_idx, toa_room_x(TOA_BABA, cx), toa_room_y(TOA_BABA, ty), 0, 0);
            else if (w->tick >= s->next_whack) {
                s->next_whack = w->tick + 4;
                if (++s->whacks[c] >= 3) { s->opens_at[c] = w->tick + 2; s->goer_slot = TOA_NO_SLOT; }
            }
            continue;
        }
        if (w->tick >= s->baboons[i].next_throw) {
            uint32_t ag = toa_nearest_member(w, TOA_BABA, w->npcs[ba->world_idx].x, w->npcs[ba->world_idx].y, 1, NULL);
            if (ag != WORLD_NO_AGENT) toa_npc_attack_agent(w, ba, ag, ATTACK_STYLE_RANGED, toa_scaled_dmg(t, TOA_BABA, 8), 3, 0);
            s->baboons[i].next_throw = w->tick + 3;
            if (++s->baboons[i].throws >= 3 && !s->goer_chosen) {
                s->goer_chosen = 1;
                for (int c = 0; c < 8; c++) if (!s->fire_at[c] && !s->opens_at[c]) { s->goer_slot = s->baboons[i].slot; s->goer_coffin = (int8_t)c; break; }
            }
        }
    }
    for (int c = 0; c < 8; c++) {
        if (s->opens_at[c] && w->tick >= s->opens_at[c]) { s->opens_at[c] = 0; s->fire_at[c] = w->tick + 5; }
        if (!s->fire_at[c] || w->tick < s->fire_at[c]) continue;
        s->fire_at[c] = w->tick + 3;
        int ahead = TOA_BABA_COFFINS[c][1] < 32 ? 1 : -1;
        for (int k = 0; k < 2; k++)
            for (int sk = 0; sk < 24; sk++)
                if (!s->skulls[sk].land) {
                    s->skulls[sk].land = w->tick + 3;
                    s->skulls[sk].x = (int8_t)(TOA_BABA_COFFINS[c][0] - 2 + toa_rand(w, 5));
                    s->skulls[sk].y = (int8_t)(TOA_BABA_COFFINS[c][1] + ahead * (1 + toa_rand(w, 4)));
                    break;
                }
    }
    for (int sk = 0; sk < 24; sk++) {
        if (!s->skulls[sk].land || w->tick < s->skulls[sk].land) continue;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && a->placed && toa_lx(TOA_BABA, a->p.x) == s->skulls[sk].x && toa_ly(TOA_BABA, a->p.y) == s->skulls[sk].y)
                toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_BABA, 8));
        }
        s->skulls[sk].land = 0;
    }
    /* Banana peels (Jungle Japes) */
    for (int p = 0; p < 16; p++) {
        if (!s->peels[p].live) continue;
        if (s->peels[p].stepped_at && w->tick > s->peels[p].stepped_at) { s->peels[p].live = 0; continue; }
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && !s->slip_at[m] && a->placed && toa_lx(TOA_BABA, a->p.x) == s->peels[p].x && toa_ly(TOA_BABA, a->p.y) == s->peels[p].y) {
                s->peels[p].stepped_at = w->tick;
                s->slip_at[m] = w->tick + 2;
            }
        }
    }
    /* Dig phases at 66% and 33% HP */
    if (s->digging) {
        if (s->scream_at && w->tick >= s->scream_at) {
            s->scream_at = 0;
            toa_npc_set_form(w, baba, TOA_NPC_BABA_DIGGING);
            baba->untargetable = 1;
            for (int m = 0; m < t->party_n; m++) {
                WorldAgent* a = &w->agents[t->party[m].agent];
                if (!t->party[m].ghost && a->placed && toa_room_at(a->p.x, a->p.y, a->plane) == TOA_BABA)
                    world_agent_place(w, t->party[m].agent, (uint32_t)toa_room_x(TOA_BABA, 22),
                                      (uint32_t)toa_room_y(TOA_BABA, toa_clamp(toa_ly(TOA_BABA, a->p.y), 25, 39)), 0);
            }
        }
        if (s->boulders_at && w->tick >= s->boulders_at) {
            s->boulders_at = 0;
            for (int lane = 0; lane < 5; lane++) {
                int sl = -1;
                for (int b = 0; b < 20; b++) if (!s->boulders[b].active) { sl = b; break; }
                if (sl < 0) break;
                int weak = lane == s->weak_lane;
                uint8_t wsl = TOA_NO_SLOT;
                if (weak) {
                    wsl = toa_spawn_npc(w, TOA_BABA, 3, TOA_NPC_BOULDER_WEAK, toa_room_x(TOA_BABA, 37),
                                        toa_room_y(TOA_BABA, 25 + 3 * lane), &TOA_STAT_BOULDER_W, 1, 0, 0);
                    t->npcs[wsl].force_max = 1;
                }
                s->boulders[sl].active = 1, s->boulders[sl].weak = (uint8_t)weak, s->boulders[sl].weak_slot = wsl;
                s->boulders[sl].lane = (uint8_t)lane, s->boulders[sl].x = 37, s->boulders[sl].struck = 0, s->boulders[sl].gone = w->tick + 16;
            }
        }
        if (s->volleys < 7 && w->tick >= s->next_volley) {
            s->weak_lane = s->volleys == 0 ? (int8_t)(1 + toa_rand(w, 3)) : (int8_t)toa_clamp(s->weak_lane - 2 + toa_rand(w, 5), 0, 4);
            s->volleys++;
            s->next_volley = w->tick + (toa_inv(t, TOA_INV_BOULDERDASH) ? 6u : 8u);
            s->boulders_at = w->tick + 2;
        }
        if (w->tick >= s->up_at) {
            s->digging = 0;
            baba->untargetable = 0;
            toa_npc_set_form(w, baba, s->digs >= 2 ? TOA_NPC_BABA_COFFIN : TOA_NPC_BABA);
            s->next_turn = w->tick + 6;
        }
        return;
    }
    if (s->leap_at) {
        if (w->tick >= s->leap_at) {
            s->leap_at = 0;
            world_boss_move_npc(w, baba->world_idx, toa_room_x(TOA_BABA, 39), toa_room_y(TOA_BABA, 30), 0);
            s->digging = 1, s->scream_at = w->tick + 2, s->next_volley = w->tick + 4;
            s->up_at = w->tick + (toa_inv(t, TOA_INV_BOULDERDASH) ? 46u : 60u);
            s->volleys = 0, s->boulders_at = 0;
        }
        return;
    }
    if (s->digs < 2 && bhp * 100 <= baba->max_hp * (s->digs == 0 ? 66 : 33)) {
        s->digs++;
        s->leap_at = w->tick + 2;
        for (int r = 0; r < 8; r++) toa_baba_remove_rubble(w, r);
        return;
    }
    if (w->tick < s->start_tick + 6) return;
    int d = 0;
    WorldNpc* bn = &w->npcs[baba->world_idx];
    uint32_t ag = toa_nearest_member(w, TOA_BABA, bn->x, bn->y, 5, &d);
    if (ag == WORLD_NO_AGENT) return;
    if (d > 1) {
        world_boss_step_toward(w, baba->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
        world_boss_step_toward(w, baba->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
    }
    if (d == 0) {
        if (++s->under >= 2 && !s->shock_land) {
            s->under = 0, s->shock_large = 1;
            s->shock_x = (int8_t)(toa_lx(TOA_BABA, bn->x) + 2), s->shock_y = (int8_t)(toa_ly(TOA_BABA, bn->y) + 2);
            s->shock_land = w->tick + 2;
        }
    } else s->under = 0;
    if (w->tick < s->next_turn) return;
    int turn = s->turn_index < 0 ? 0 : TOA_BABA_CYCLE[s->turn_index % 5];
    s->turn_index++;
    s->next_turn = w->tick + 6;
    if (turn == 0 && d <= 1) {
        toa_npc_attack_agent(w, baba, ag, ATTACK_STYLE_MELEE, toa_scaled_dmg(t, TOA_BABA, 24), 1, 0);
    } else if (turn == 1) {
        s->rock_x = (int8_t)toa_lx(TOA_BABA, w->agents[ag].p.x), s->rock_y = (int8_t)toa_ly(TOA_BABA, w->agents[ag].p.y);
        s->rubble_x[0] = (int8_t)(24 + toa_rand(w, 6)), s->rubble_y[0] = (int8_t)(26 + toa_rand(w, 5));
        s->rubble_x[1] = (int8_t)(30 + toa_rand(w, 6)), s->rubble_y[1] = (int8_t)(32 + toa_rand(w, 5));
        s->rocks_land = w->tick + (toa_path_level(t, TOA_BABA) >= 2 ? 4u : 6u);
    } else if (turn == 2) {
        s->shock_large = 0;
        s->shock_x = (int8_t)toa_lx(TOA_BABA, w->agents[ag].p.x), s->shock_y = (int8_t)toa_ly(TOA_BABA, w->agents[ag].p.y);
        s->shock_land = w->tick + 3;
    } else if (turn == 3) {
        s->throw_land = w->tick + (baba->npc_id == TOA_NPC_BABA_COFFIN ? 6u : 7u);
    }
}

/* ============================================================================
   PATH 4: HET (BEAM MIRROR PUZZLE + CORE MINING) & AKKHA
   ============================================================================ */

static const int8_t TOA_HET_DIR[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}}; /* N E S W */
static const int8_t TOA_HET_REFLECT[4][4] = {
    {-1, 0, 3, -1}, /* rot 0: NW */
    {-1, -1, 1, 0}, /* rot 1: NE */
    {1, -1, -1, 2}, /* rot 2: SE */
    {3, 2, -1, -1}, /* rot 3: SW */
};
static const int8_t TOA_HET_MIRROR_START[3][3] = {{39, 27, 0}, {39, 37, 0}, {37, 32, 0}};

static inline int toa_het_pick_tier(const WorldAgent* a) {
    static const struct { uint16_t id; int8_t tier; } P[14] = {
        {1265, -1}, {1267, -1}, {1269, -1}, {12297, -1}, {1273, -1}, {1271, -1},
        {1275, 0}, {11920, 1}, {12797, 1}, {23677, 1}, {25376, 1}, {20014, 1}, {13243, 1}, {23680, 1},
    };
    int best = -2;
    for (int i = 0; i < 14; i++) {
        int has = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == P[i].id;
        for (int s = 0; s < OSRS_INVENTORY_SIZE && !has; s++) if (a->inv.obj[s] == P[i].id) has = 1;
        if (has && P[i].tier > best) best = P[i].tier;
    }
    return best;
}

static inline int toa_het_mirror_at(const ToaHetState* s, int lx, int ly) {
    for (int i = 0; i < 3; i++) if (s->mirrors[i].active && s->mirrors[i].x == lx && s->mirrors[i].y == ly) return i;
    return -1;
}

static inline void toa_het_enter(World* w) {
    WorldToa* t = w->toa;
    ToaHetState* s = &t->het;
    memset(s, 0, sizeof(*s));
    ToaStats seal_st = TOA_STAT_SEAL;
    seal_st.hp = (int16_t)(130 + 95 * (t->party_n - 1));
    toa_spawn_npc(w, TOA_HET, 1, TOA_NPC_SEAL, toa_room_x(TOA_HET, 31), toa_room_y(TOA_HET, 31), &seal_st, 0, 0, 0);
    for (int i = 0; i < 3; i++) {
        uint8_t sl = toa_spawn_npc(w, TOA_HET, (uint8_t)(10 + i), TOA_NPC_MIRROR,
                                   toa_room_x(TOA_HET, TOA_HET_MIRROR_START[i][0]),
                                   toa_room_y(TOA_HET, TOA_HET_MIRROR_START[i][1]), NULL, 0, 0, 0);
        s->mirrors[i].slot = sl, s->mirrors[i].x = TOA_HET_MIRROR_START[i][0], s->mirrors[i].y = TOA_HET_MIRROR_START[i][1];
        s->mirrors[i].rot = (uint8_t)TOA_HET_MIRROR_START[i][2], s->mirrors[i].active = 1;
    }
}

static inline void toa_het_start(World* w) {
    ToaHetState* s = &w->toa->het;
    s->rise = w->tick;
    s->next_beam = w->tick + 10;
    s->next_orbs = w->tick + 11;
}

static inline void toa_het_mirror_op(World* w, uint32_t agent, int idx, uint8_t op) {
    ToaHetState* s = &w->toa->het;
    if (idx < 0 || idx >= 3 || !s->mirrors[idx].active) return;
    if (op == 1) { /* Pick-up */
        w_give(w, agent, TOA_OBJ_MIRROR, 1);
        toa_despawn_slot(w, s->mirrors[idx].slot);
        s->mirrors[idx].active = 0;
    } else if (op == 2) { /* Rotate CW */
        s->mirrors[idx].rot = (uint8_t)((s->mirrors[idx].rot + 1) & 3);
    } else if (op == 3) { /* Rotate CCW */
        s->mirrors[idx].rot = (uint8_t)((s->mirrors[idx].rot + 3) & 3);
    } else if (op == 4) { /* Push */
        WorldAgent* a = &w->agents[agent];
        int dx = toa_sign(toa_room_x(TOA_HET, s->mirrors[idx].x) - (int)a->p.x);
        int dy = toa_sign(toa_room_y(TOA_HET, s->mirrors[idx].y) - (int)a->p.y);
        if (dx && dy) dy = 0;
        int nx = s->mirrors[idx].x + dx, ny = s->mirrors[idx].y + dy;
        if (nx >= 15 && nx <= 41 && ny >= 22 && ny <= 42 && toa_het_mirror_at(s, nx, ny) < 0 &&
            toa_tile_walkable(w, toa_room_x(TOA_HET, nx), toa_room_y(TOA_HET, ny), 0)) {
            s->mirrors[idx].x = (int8_t)nx, s->mirrors[idx].y = (int8_t)ny;
            world_boss_move_npc(w, w->toa->npcs[s->mirrors[idx].slot].world_idx, toa_room_x(TOA_HET, nx), toa_room_y(TOA_HET, ny), 0);
        }
    }
}

static inline void toa_het_place_mirror(World* w, uint32_t agent, int lx, int ly, uint8_t rot) {
    ToaHetState* s = &w->toa->het;
    if (lx < 15 || lx > 41 || ly < 22 || ly > 42 || toa_het_mirror_at(s, lx, ly) >= 0) return;
    if (!w_inv_count(w, agent, TOA_OBJ_MIRROR)) return;
    int idx = -1;
    for (int i = 0; i < 3; i++) if (!s->mirrors[i].active) { idx = i; break; }
    if (idx < 0) return;
    w_inv_del(w, agent, TOA_OBJ_MIRROR, 1);
    uint8_t sl = toa_spawn_npc(w, TOA_HET, (uint8_t)(10 + idx), TOA_NPC_MIRROR, toa_room_x(TOA_HET, lx), toa_room_y(TOA_HET, ly), NULL, 0, 0, 0);
    s->mirrors[idx].slot = sl, s->mirrors[idx].x = (int8_t)lx, s->mirrors[idx].y = (int8_t)ly, s->mirrors[idx].rot = (uint8_t)(rot & 3), s->mirrors[idx].active = 1;
}

static inline void toa_het_fire_beam(World* w) {
    WorldToa* t = w->toa;
    ToaHetState* s = &t->het;
    WorldToaNpc* seal = toa_find_npc(w, TOA_HET, 1);
    int x = 27, y = 32, dir = 3; /* west from caster (28,31) */
    for (int steps = 0; steps < 96; steps++) {
        if (x >= 34 && x <= 36 && y >= 31 && y <= 33) { /* Target shielded statue! */
            s->struck_at = w->tick;
            s->reseal_at = w->tick + 24;
            if (seal) toa_npc_set_form(w, seal, TOA_NPC_SEAL_WEAK);
            for (int m = 0; m < t->party_n; m++) {
                uint32_t held = w_inv_count(w, t->party[m].agent, TOA_OBJ_MIRROR);
                if (held) w_inv_del(w, t->party[m].agent, TOA_OBJ_MIRROR, held);
            }
            return;
        }
        if (x < 15 || x > 41 || y < 22 || y > 42 || (x >= 31 && x <= 33 && y >= 31 && y <= 33) || (x >= 28 && x <= 30 && y >= 31 && y <= 33))
            return;
        int mi = toa_het_mirror_at(s, x, y);
        if (mi >= 0) {
            int turn = TOA_HET_REFLECT[s->mirrors[mi].rot & 3][dir];
            if (turn < 0) return;
            dir = turn;
        } else if (!toa_tile_walkable(w, toa_room_x(TOA_HET, x), toa_room_y(TOA_HET, y), 0)) {
            return;
        }
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && a->placed && toa_lx(TOA_HET, a->p.x) == x && toa_ly(TOA_HET, a->p.y) == y)
                toa_hit_agent_direct(w, t->party[m].agent, 1 + toa_rand(w, toa_scaled_dmg(t, TOA_HET, 5)));
        }
        x += TOA_HET_DIR[dir][0], y += TOA_HET_DIR[dir][1];
    }
}

static inline void toa_het_tick(World* w) {
    WorldToa* t = w->toa;
    ToaHetState* s = &t->het;
    if (s->dead_at) {
        if (w->tick >= s->dead_at) { s->dead_at = 0; toa_despawn_room_npcs(w, TOA_HET); toa_complete_room(w, TOA_HET); }
        return;
    }
    WorldToaNpc* seal = toa_find_npc(w, TOA_HET, 1);
    if (!seal) return;
    /* Orbs of darkness */
    if (w->tick >= s->next_orbs) {
        s->next_orbs = w->tick + 7;
        for (int n = 0; n < 2; n++) {
            for (int i = 0; i < 16; i++) {
                if (s->orbs[i].active) continue;
                int d = toa_rand(w, 4);
                int ox = d == 1 ? 16 : d == 3 ? 40 : 18 + toa_rand(w, 20);
                int oy = d == 0 ? 23 : d == 2 ? 41 : 24 + toa_rand(w, 16);
                s->orbs[i].active = 1, s->orbs[i].x = (int8_t)ox, s->orbs[i].y = (int8_t)oy, s->orbs[i].dir = (int8_t)d, s->orbs[i].gone = w->tick + 12;
                break;
            }
        }
    }
    for (int i = 0; i < 16; i++) {
        if (!s->orbs[i].active) continue;
        int hit = 0;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && a->placed && toa_lx(TOA_HET, a->p.x) == s->orbs[i].x && toa_ly(TOA_HET, a->p.y) == s->orbs[i].y) {
                toa_hit_agent_direct(w, t->party[m].agent, 1 + toa_rand(w, toa_scaled_dmg(t, TOA_HET, 10)));
                hit = 1;
            }
        }
        int nx = s->orbs[i].x + TOA_HET_DIR[s->orbs[i].dir][0], ny = s->orbs[i].y + TOA_HET_DIR[s->orbs[i].dir][1];
        if (hit || w->tick >= s->orbs[i].gone || nx < 15 || nx > 41 || ny < 22 || ny > 42 || toa_het_mirror_at(s, nx, ny) >= 0)
            s->orbs[i].active = 0;
        else
            s->orbs[i].x = (int8_t)nx, s->orbs[i].y = (int8_t)ny;
    }
    /* Mining the weakened seal */
    for (int m = 0; m < t->party_n; m++) {
        ToaMember* pm = &t->party[m];
        if (!pm->mining_seal) continue;
        WorldAgent* a = &w->agents[pm->agent];
        int tier = toa_het_pick_tier(a);
        if (!s->struck_at || tier < -1 || encounter_rect_distance(w->npcs[seal->world_idx].x, w->npcs[seal->world_idx].y, 3, a->p.x, a->p.y, 1) > 1) {
            pm->mining_seal = 0;
            continue;
        }
        if (w->tick < pm->mining_next) continue;
        pm->mining_next = w->tick + 3;
        int lv = a->p.current[OSRS_SKILL_MINING];
        int dmg = (lv < 85 ? 8 : lv < 100 ? 15 : 17) + (tier > 0 ? 2 : tier < 0 ? -3 : 0) + toa_rand(w, 3);
        uint16_t hp = w->combat.npc[seal->world_idx].hp;
        toa_add_points(t, pm->agent, dmg * 2);
        if (hp <= dmg) {
            w->combat.npc[seal->world_idx].hp = 0;
            toa_despawn_slot(w, (uint8_t)(seal - t->npcs));
            pm->mining_seal = 0;
            s->dead_at = w->tick + 1;
            return;
        }
        w->combat.npc[seal->world_idx].hp = (uint16_t)(hp - dmg);
    }
    if (s->struck_at) {
        if (w->tick >= s->reseal_at) {
            s->struck_at = 0;
            toa_npc_set_form(w, seal, TOA_NPC_SEAL);
            s->rise = w->tick + 2;
            s->next_beam = s->rise + 10;
        }
        return;
    }
    if (w->tick >= s->next_beam) { s->next_beam = w->tick + 9; toa_het_fire_beam(w); }
}

/* ---- Akkha ---- */

static const uint16_t TOA_AKKHA_FORMS[3] = {TOA_NPC_AKKHA_MELEE, TOA_NPC_AKKHA_RANGE, TOA_NPC_AKKHA_MAGE};
static const int8_t TOA_AKKHA_SHADOWS[4][2] = {{26, 36}, {37, 36}, {37, 25}, {26, 25}};
static const int TOA_AKKHA_THRESH[4] = {80, 60, 40, 20};

static inline int toa_akkha_quadrant(int lx, int ly) {
    int west = lx <= 32, north = ly > 31;
    return north ? (west ? 0 : 1) : (west ? 3 : 2); /* 0 NW, 1 NE, 2 SE, 3 SW */
}

static inline void toa_akkha_enter(World* w) {
    ToaAkkhaState* s = &w->toa->akkha;
    memset(s, 0, sizeof(*s));
    for (int q = 0; q < 4; q++) s->shadow_slots[q] = TOA_NO_SLOT;
    uint8_t sl = toa_spawn_npc(w, TOA_AKKHA, 1, TOA_NPC_AKKHA_WAITING, toa_room_x(TOA_AKKHA, 25), toa_room_y(TOA_AKKHA, 31), &TOA_STAT_AKKHA, 1, 1, 1);
    w->toa->npcs[sl].untargetable = 1;
    s->max_hp = w->toa->npcs[sl].max_hp;
}

static inline void toa_akkha_start(World* w) {
    ToaAkkhaState* s = &w->toa->akkha;
    WorldToaNpc* a = toa_find_npc(w, TOA_AKKHA, 1);
    if (!a) return;
    s->max_hp = a->max_hp;
    s->style = 0; /* Melee */
    s->swings = 0, s->next_memory = 0, s->killable = -1, s->open = -1;
    toa_npc_set_form(w, a, TOA_NPC_AKKHA_MELEE);
    a->untargetable = 0;
    s->next_swing = w->tick + 6;
}

static inline void toa_akkha_raise_shadows(World* w) {
    WorldToa* t = w->toa;
    ToaAkkhaState* s = &t->akkha;
    s->shadows_at = 0;
    for (int q = 0; q < 4; q++) {
        if (s->shadow_slots[q] != TOA_NO_SLOT && t->npcs[s->shadow_slots[q]].active) {
            w->combat.npc[t->npcs[s->shadow_slots[q]].world_idx].hp = t->npcs[s->shadow_slots[q]].max_hp;
            continue;
        }
        uint8_t sl = toa_spawn_npc(w, TOA_AKKHA, 2, TOA_NPC_SHADOW,
                                   toa_room_x(TOA_AKKHA, TOA_AKKHA_SHADOWS[q][0]),
                                   toa_room_y(TOA_AKKHA, TOA_AKKHA_SHADOWS[q][1]), &TOA_STAT_SHADOW, 1, 1, 1);
        t->npcs[sl].aux = (uint8_t)q;
        s->shadow_slots[q] = sl;
    }
    int choices[4], n = 0;
    for (int q = 0; q < 4; q++) if (!(s->spent & (1u << q))) choices[n++] = q;
    s->killable = (int8_t)(n ? choices[toa_rand(w, n)] : -1);
    s->open = -1;
    s->shadows_up = 1, s->charge = 0, s->charge_hold = 0;
}

static inline void toa_akkha_begin_final(World* w, WorldToaNpc* a) {
    ToaAkkhaState* s = &w->toa->akkha;
    s->phase = 2; /* FINAL_INTRO */
    s->final_at = w->tick;
    for (int q = 0; q < 4; q++) {
        if (s->shadow_slots[q] != TOA_NO_SLOT) toa_despawn_slot(w, s->shadow_slots[q]);
        s->shadow_slots[q] = TOA_NO_SLOT;
    }
    s->shadows_up = 0, s->slam_at = 0;
    toa_npc_set_form(w, a, TOA_NPC_AKKHA_ENRAGE_SPAWN);
    w->combat.npc[a->world_idx].hp = 1;
    a->untargetable = 1;
}

static inline void toa_akkha_swap_corner(World* w, WorldToaNpc* a) {
    WorldToa* t = w->toa;
    ToaAkkhaState* s = &t->akkha;
    int choices[4], n = 0;
    for (int q = 0; q < 4; q++) if (q != s->corner && s->shadow_slots[q] != TOA_NO_SLOT) choices[n++] = q;
    if (!n) return;
    int q = choices[toa_rand(w, n)];
    world_boss_move_npc(w, a->world_idx, toa_room_x(TOA_AKKHA, TOA_AKKHA_SHADOWS[q][0]), toa_room_y(TOA_AKKHA, TOA_AKKHA_SHADOWS[q][1]), 0);
    uint8_t sh_sl = s->shadow_slots[q];
    if (sh_sl != TOA_NO_SLOT && t->npcs[sh_sl].active)
        world_boss_move_npc(w, t->npcs[sh_sl].world_idx, toa_room_x(TOA_AKKHA, TOA_AKKHA_SHADOWS[s->corner][0]), toa_room_y(TOA_AKKHA, TOA_AKKHA_SHADOWS[s->corner][1]), 0);
    s->shadow_slots[s->corner] = sh_sl;
    s->shadow_slots[q] = TOA_NO_SLOT;
    s->corner = (int8_t)q;
    s->final_hits = 0;
}

static inline void toa_akkha_tick(World* w) {
    WorldToa* t = w->toa;
    ToaAkkhaState* s = &t->akkha;
    WorldToaNpc* a = toa_find_npc(w, TOA_AKKHA, 1);
    if (!a) return;
    if (s->phase == 4) { /* DEAD */
        if (w->tick < s->dead_at) return;
        toa_despawn_room_npcs(w, TOA_AKKHA);
        toa_complete_room(w, TOA_AKKHA);
        return;
    }
    /* Orbs (trailing & unstable cum-phase orbs) */
    for (int i = 0; i < 48; i++) {
        if (!s->orbs[i].active) continue;
        if (!s->orbs[i].unstable) {
            int hit = 0;
            if (w->tick > s->orbs[i].gone - 7) {
                for (int m = 0; m < t->party_n; m++) {
                    WorldAgent* ag = &w->agents[t->party[m].agent];
                    if (!t->party[m].ghost && ag->placed && toa_lx(TOA_AKKHA, ag->p.x) == s->orbs[i].x && toa_ly(TOA_AKKHA, ag->p.y) == s->orbs[i].y) {
                        toa_hit_agent_direct(w, t->party[m].agent, 1 + toa_rand(w, toa_scaled_dmg(t, TOA_AKKHA, 30)));
                        hit = 1;
                    }
                }
            }
            if (hit || w->tick >= s->orbs[i].gone) s->orbs[i].active = 0;
            continue;
        }
        int nx = s->orbs[i].x + s->orbs[i].dx, ny = s->orbs[i].y + s->orbs[i].dy;
        if (w->tick >= s->orbs[i].gone || nx < 21 || nx > 44 || ny < 20 || ny > 43) { s->orbs[i].active = 0; continue; }
        s->orbs[i].x = (int8_t)nx, s->orbs[i].y = (int8_t)ny;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* ag = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && ag->placed && toa_lx(TOA_AKKHA, ag->p.x) == nx && toa_ly(TOA_AKKHA, ag->p.y) == ny) {
                int dmg = 1 + toa_rand(w, toa_scaled_dmg(t, TOA_AKKHA, 14));
                if (t->raid_level < 300 && (ag->c.prayers_on & (1u << OSRS_PRAYER_PROTECT_FROM_MAGIC))) dmg = dmg * 3 / 4;
                if (dmg > 25) dmg = 25;
                toa_hit_agent_direct(w, t->party[m].agent, dmg);
                s->orbs[i].active = 0;
                break;
            }
        }
    }
    /* Final stand intro */
    if (s->phase == 2) {
        if (w->tick == s->final_at + 2) {
            w->combat.npc[a->world_idx].hp = (uint16_t)(s->max_hp * 20 / 100);
            toa_npc_set_form(w, a, TOA_NPC_AKKHA_ENRAGE_INIT);
        }
        if (w->tick >= s->final_at + 5) {
            s->corner = (int8_t)toa_rand(w, 4);
            for (int q = 0; q < 4; q++) {
                int x = toa_room_x(TOA_AKKHA, TOA_AKKHA_SHADOWS[q][0]), y = toa_room_y(TOA_AKKHA, TOA_AKKHA_SHADOWS[q][1]);
                if (q == s->corner) {
                    world_boss_move_npc(w, a->world_idx, x, y, 0);
                    toa_npc_set_form(w, a, TOA_NPC_AKKHA_ENRAGE);
                    a->untargetable = 0;
                } else {
                    uint8_t sl = toa_spawn_npc(w, TOA_AKKHA, 2, TOA_NPC_SHADOW_ENRAGE, x, y, &TOA_STAT_SHADOW, 0, 0, 0);
                    t->npcs[sl].untargetable = 1;
                    s->shadow_slots[q] = sl;
                }
            }
            s->phase = 3; /* FINAL */
            s->final_hits = 0;
            s->next_unstable = w->tick + 2;
        }
        return;
    }
    /* Final stand orb waves */
    if (s->phase == 3) {
        if (w->tick >= s->next_unstable) {
            s->next_unstable = w->tick + 3;
            int n = 5 + toa_rand(w, 4);
            for (int k = 0; k < n; k++) {
                for (int i = 0; i < 48; i++) {
                    if (s->orbs[i].active) continue;
                    int q = k < 4 ? k : toa_rand(w, 4);
                    int west = q == 0 || q == 3, north = q == 0 || q == 1;
                    int ox, oy, dx = 0, dy = 0;
                    if (toa_rand(w, 2)) { ox = west ? 22 : 43; oy = north ? 32 + toa_rand(w, 10) : 22 + toa_rand(w, 10); dx = west ? 1 : -1; }
                    else { oy = north ? 42 : 21; ox = west ? 23 + toa_rand(w, 10) : 33 + toa_rand(w, 10); dy = north ? -1 : 1; }
                    s->orbs[i].active = 1, s->orbs[i].unstable = 1, s->orbs[i].x = (int8_t)ox, s->orbs[i].y = (int8_t)oy;
                    s->orbs[i].dx = (int8_t)dx, s->orbs[i].dy = (int8_t)dy, s->orbs[i].gone = w->tick + 24;
                    break;
                }
            }
        }
        return;
    }
    if (s->shadows_at && w->tick >= s->shadows_at) toa_akkha_raise_shadows(w);
    /* Hourglass shadow slam */
    if (s->slam_at && w->tick >= s->slam_at) {
        s->slam_at = 0;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* ag = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && ag->placed && (s->slam_quadrants & (1u << toa_akkha_quadrant(toa_lx(TOA_AKKHA, ag->p.x), toa_ly(TOA_AKKHA, ag->p.y)))))
                toa_hit_agent_direct(w, t->party[m].agent, 1 + toa_rand(w, toa_scaled_dmg(t, TOA_AKKHA, 30)));
        }
    }
    if (s->shadows_up && s->phase == 0) {
        if (s->charge_hold) { if (w->tick >= s->charge_hold) { s->charge_hold = 0; s->charge = 1; } }
        else if (++s->charge >= 50) {
            s->slam_quadrants = 0;
            for (int q = 0; q < 4; q++)
                if (s->shadow_slots[q] != TOA_NO_SLOT && t->npcs[s->shadow_slots[q]].active) s->slam_quadrants |= (uint8_t)(1u << q);
            s->slam_at = w->tick + 1, s->charge_hold = w->tick + 4;
        }
    }
    if (s->trail_until && w->tick >= s->trail_until) s->trail_until = 0;
    /* Memory Blast Simon-Says */
    if (s->phase == 1) {
        uint32_t c = s->memory_cast;
        if (s->wave_hit_at && w->tick >= s->wave_hit_at) {
            s->wave_hit_at = 0;
            for (int m = 0; m < t->party_n; m++) {
                WorldAgent* ag = &w->agents[t->party[m].agent];
                if (!t->party[m].ghost && ag->placed && (s->wave_quadrant_hits & (1u << toa_akkha_quadrant(toa_lx(TOA_AKKHA, ag->p.x), toa_ly(TOA_AKKHA, ag->p.y)))))
                    toa_hit_agent_direct(w, t->party[m].agent, 1 + toa_rand(w, toa_scaled_dmg(t, TOA_AKKHA, 30)));
            }
        }
        if (w->tick == c + 4) a->untargetable = 1;
        if (w->tick >= c + 4 && s->glow_n < 4 && ((w->tick - (c + 4)) & 1u) == 0) {
            int q = s->glow_n == 0 ? toa_rand(w, 4) : (s->glows[s->glow_n - 1] + (toa_rand(w, 2) ? 1 : 3)) % 4;
            s->glows[s->glow_n++] = (int8_t)q;
            if (s->glow_n == 4) s->next_wave = w->tick + 2;
        }
        if (s->next_wave && w->tick >= s->next_wave && s->waves < 4) {
            int safe = s->glows[s->waves++];
            s->wave_quadrant_hits = (uint8_t)(0xFu & ~(1u << safe));
            s->wave_hit_at = w->tick + 1;
            s->next_wave = w->tick + 4;
            if (s->waves == 4) s->back_at = w->tick + 2;
        }
        if (s->back_at && w->tick >= s->back_at) {
            s->back_at = s->next_wave = 0;
            world_boss_move_npc(w, a->world_idx, toa_room_x(TOA_AKKHA, 31 + toa_rand(w, 2)), toa_room_y(TOA_AKKHA, 30 + toa_rand(w, 2)), 0);
            a->untargetable = 0;
            s->phase = 0;
            s->next_swing = w->tick + 6;
        }
        return;
    }
    /* Normal phase chase & 7-swing cycle */
    WorldNpc* an = &w->npcs[a->world_idx];
    int d = 0;
    uint32_t ag = toa_nearest_member(w, TOA_AKKHA, an->x, an->y, 3, &d);
    if (ag == WORLD_NO_AGENT) return;
    if (d > 1) world_boss_step_toward(w, a->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
    if (w->tick < s->next_swing) return;
    if (s->swings >= 7) {
        s->style = (uint8_t)((s->style + 1) % 3);
        s->swings = 0;
        toa_npc_set_form(w, a, TOA_AKKHA_FORMS[s->style]);
        if (s->next_memory) {
            s->phase = 1, s->memory_cast = w->tick, s->glow_n = s->waves = 0, s->next_wave = s->back_at = 0;
        } else {
            s->trail_from = w->tick + 2, s->trail_until = w->tick + 22;
        }
        s->next_memory = !s->next_memory;
        s->next_swing = w->tick + 6;
        return;
    }
    static const int ST[3] = {ATTACK_STYLE_MELEE, ATTACK_STYLE_RANGED, ATTACK_STYLE_MAGIC};
    int atk_style = ST[s->style];
    if (toa_inv(t, TOA_INV_KEEP_BACK) && d <= 1 && s->style != 0) atk_style = ATTACK_STYLE_MELEE;
    if (atk_style == ATTACK_STYLE_MELEE && d > 1) return;
    toa_npc_attack_agent(w, a, ag, atk_style, toa_scaled_dmg(t, TOA_AKKHA, 30), atk_style == ATTACK_STYLE_MELEE ? 1 : 3,
                         atk_style == ATTACK_STYLE_MELEE ? 25 : 15);
    s->swings++;
    s->next_swing = w->tick + 6;
}

/* ============================================================================
   THE WARDENS: PHASE 1 & PHASE 2 (m59_80, plane 1)
   ============================================================================ */

static inline int toa_wardens_under_pyramid(int which, int lx, int ly) {
    if (lx < 22 || ly < 21) return 0;
    int i = (lx - 22) / 3, j = (ly - 21) / 3;
    if (i > 6 || j > 8 || (((i + j) & 1) != (which == 0))) return 0;
    int px = 22 + 3 * i, py = 21 + 3 * j;
    return !(px + 1 >= 31 && px + 1 < 34 && py + 1 >= 33 && py + 1 < 36);
}

static inline void toa_wardens_enter(World* w) {
    ToaWardensState* s = &w->toa->wardens;
    memset(s, 0, sizeof(*s));
    s->core_slot = TOA_NO_SLOT;
    uint8_t e = toa_spawn_npc(w, TOA_WARDENS, 1, TOA_NPC_ELIDINIS_P1_INACTIVE, toa_room_x(TOA_WARDENS, 16), toa_room_y(TOA_WARDENS, 32), &TOA_STAT_WARDEN_P2, 1, 0, 0);
    uint8_t tm = toa_spawn_npc(w, TOA_WARDENS, 2, TOA_NPC_TUMEKEN_P1_INACTIVE, toa_room_x(TOA_WARDENS, 44), toa_room_y(TOA_WARDENS, 32), &TOA_STAT_WARDEN_P2, 1, 0, 0);
    uint8_t ob = toa_spawn_npc(w, TOA_WARDENS, 3, TOA_NPC_OBELISK_INACTIVE, toa_room_x(TOA_WARDENS, 31), toa_room_y(TOA_WARDENS, 33), &TOA_STAT_OBELISK, 1, 1, 1);
    w->toa->npcs[e].untargetable = w->toa->npcs[tm].untargetable = w->toa->npcs[ob].untargetable = 1;
}

static inline void toa_wardens_start(World* w) {
    ToaWardensState* s = &w->toa->wardens;
    s->phase = 1; /* PHASE_ONE */
    s->start_tick = w->tick;
    s->next_orb = w->tick + 2;
    WorldToaNpc* e = toa_find_npc(w, TOA_WARDENS, 1);
    WorldToaNpc* tm = toa_find_npc(w, TOA_WARDENS, 2);
    WorldToaNpc* ob = toa_find_npc(w, TOA_WARDENS, 3);
    if (e) { toa_npc_set_form(w, e, TOA_NPC_ELIDINIS_P1); e->untargetable = 1; }
    if (tm) { toa_npc_set_form(w, tm, TOA_NPC_TUMEKEN_P1); tm->untargetable = 1; }
    if (ob) { toa_npc_set_form(w, ob, TOA_NPC_OBELISK); ob->untargetable = 0; }
}

static inline uint16_t toa_wardens_p2_form(const ToaWardensState* s) {
    if (s->survivor == 0) return s->magic_form ? TOA_NPC_ELIDINIS_MAGE : TOA_NPC_ELIDINIS_RANGE;
    return s->magic_form ? TOA_NPC_TUMEKEN_MAGE : TOA_NPC_TUMEKEN_RANGE;
}

static inline void toa_wardens_wake_survivor(World* w) {
    WorldToa* t = w->toa;
    ToaWardensState* s = &t->wardens;
    memset(s->orbs, 0, sizeof(s->orbs));
    s->survivor = (uint8_t)(s->gained[0] > s->gained[1] ? 0 : 1); /* 0 Elidinis, 1 Tumeken */
    int fallen = 1 - s->survivor;
    WorldToaNpc* dead = toa_find_npc(w, TOA_WARDENS, (uint8_t)(fallen + 1));
    if (dead) {
        toa_npc_set_form(w, dead, fallen == 0 ? TOA_NPC_ELIDINIS_P3_INACTIVE : TOA_NPC_TUMEKEN_P3_INACTIVE);
        dead->untargetable = 1;
    }
    WorldToaNpc* surv = toa_find_npc(w, TOA_WARDENS, (uint8_t)(s->survivor + 1));
    s->magic_form = (uint8_t)(s->survivor == 0);
    s->shield_max = toa_hitpoints(t, TOA_WARDENS, 140, 1);
    s->health_max = s->health = ((4500 * (1000 + t->raid_level) / 1000 * toa_party_hp_factor(t) / 1000) + 5) / 10 * 10;
    if (surv) {
        toa_apply_stats(t, TOA_WARDENS, &TOA_STAT_WARDEN_P2, 1, 1, surv);
        toa_npc_set_form(w, surv, toa_wardens_p2_form(s));
        surv->max_hp = (uint16_t)s->shield_max;
        w->combat.npc[surv->world_idx].hp = (uint16_t)s->shield_max;
        surv->untargetable = 0;
    }
    s->phase = 3; /* PHASE_TWO */
    s->wake = w->tick;
    s->next_attack = w->tick + 23;
    s->obelisk_open = w->tick + 37;
    s->since_special = 0;
}

static inline void toa_wardens_kneel(World* w, WorldToaNpc* surv) {
    WorldToa* t = w->toa;
    ToaWardensState* s = &t->wardens;
    s->phase = 4; /* PHASE_DOWN */
    s->kneel_at = w->tick;
    s->back_at = s->stand_at = 0;
    surv->untargetable = 1;
    toa_stop_attackers_of(w, surv->world_idx);
    s->skulls_until = 0;
    memset(s->skulls, 0, sizeof(s->skulls));
    WorldNpc* wn = &w->npcs[surv->world_idx];
    int mx = toa_lx(TOA_WARDENS, wn->x) + 2, my = toa_ly(TOA_WARDENS, wn->y) + 2;
    uint32_t ag = toa_nearest_member(w, TOA_WARDENS, wn->x, wn->y, 5, NULL);
    int dx = ag != WORLD_NO_AGENT ? toa_sign(toa_lx(TOA_WARDENS, w->agents[ag].p.x) - mx) : 1;
    int dy = ag != WORLD_NO_AGENT ? toa_sign(toa_ly(TOA_WARDENS, w->agents[ag].p.y) - my) : 0;
    if (!dx && !dy) dx = 1;
    s->core_x = (int8_t)toa_clamp(mx + 3 * dx, 22, 41);
    s->core_y = (int8_t)toa_clamp(my + 3 * dy, 23, 44);
}

static inline void toa_wardens_tick(World* w) {
    WorldToa* t = w->toa;
    ToaWardensState* s = &t->wardens;
    int haste = toa_inv(t, TOA_INV_ANCIENT_HASTE);

    if (s->phase == 1 || s->phase == 2) { /* P1 & Break */
        if (s->phase == 1 && w->tick >= s->next_orb) {
            s->next_orb = w->tick + 2;
            for (int side = 0; side < 2; side++) {
                int x0 = side == 0 ? 29 : 35, gap = side == 0 ? 30 : 34, blocked = 0;
                for (int m = 0; m < t->party_n; m++) {
                    WorldAgent* a = &w->agents[t->party[m].agent];
                    if (!t->party[m].ghost && a->placed && toa_ly(TOA_WARDENS, a->p.y) == 34 &&
                        (toa_lx(TOA_WARDENS, a->p.x) == x0 || toa_lx(TOA_WARDENS, a->p.x) == gap)) {
                        toa_hit_agent_direct(w, t->party[m].agent, 3);
                        blocked = 1;
                        break;
                    }
                }
                if (blocked) continue;
                for (int i = 0; i < 24; i++) {
                    if (s->orbs[i].active) continue;
                    s->orbs[i].active = 1, s->orbs[i].side = (int8_t)side, s->orbs[i].step = 0;
                    s->orbs[i].dz = (int8_t)(toa_rand(w, 3) - 1), s->orbs[i].x = (int8_t)x0, s->orbs[i].y = 34;
                    break;
                }
            }
        }
        for (int i = 0; i < 24; i++) {
            if (!s->orbs[i].active) continue;
            if (s->orbs[i].step >= 8) {
                int side = s->orbs[i].side;
                if (w->tick >= s->rest_until[side]) {
                    int gain = haste ? 6 : 4;
                    s->charge[side] += gain, s->gained[side] += gain;
                }
                s->orbs[i].active = 0;
            } else {
                s->orbs[i].step++;
                s->orbs[i].x += s->orbs[i].side == 0 ? -1 : 1;
                if (s->orbs[i].step <= 2) s->orbs[i].y += s->orbs[i].dz;
            }
        }
        for (int side = 0; side < 2; side++) {
            if (s->pyramids_at[side] && w->tick >= s->pyramids_at[side]) {
                for (int m = 0; m < t->party_n; m++) {
                    WorldAgent* a = &w->agents[t->party[m].agent];
                    if (!t->party[m].ghost && a->placed && toa_wardens_under_pyramid(side, toa_lx(TOA_WARDENS, a->p.x), toa_ly(TOA_WARDENS, a->p.y)))
                        toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_WARDENS, 11) + toa_rand(w, 3));
                }
                if (w->tick >= s->pyramids_end[side]) s->pyramids_at[side] = 0;
            }
            if (s->shot_at[side] && w->tick >= s->shot_at[side]) {
                s->shot_at[side] = 0;
                int dmg = 30 / (t->party_n > 0 ? t->party_n : 1);
                for (int m = 0; m < t->party_n; m++)
                    if (!t->party[m].ghost && w->agents[t->party[m].agent].placed)
                        toa_hit_agent_direct(w, t->party[m].agent, dmg > 5 ? dmg : 5);
            }
        }
        if (s->phase == 1 && w->tick >= s->start_tick + 4) {
            for (int side = 0; side < 2; side++) {
                if (w->tick >= s->rest_until[side]) {
                    int g = haste ? 3 : 2;
                    s->charge[side] += g, s->gained[side] += g;
                }
                if (s->charge[side] >= 125) {
                    s->charge[side] -= 125;
                    s->rest_until[side] = w->tick + 4;
                    if (!s->shot_next[side]) { s->pyramids_at[side] = w->tick + 6; s->pyramids_end[side] = w->tick + 10; }
                    else s->shot_at[side] = w->tick + 17;
                    s->shot_next[side] = !s->shot_next[side];
                }
            }
        }
        if (s->phase == 2 && w->tick >= s->break_at + 2) toa_wardens_wake_survivor(w);
        return;
    }
    if (s->phase == 5) { /* PHASE_END -> hand over to P3 Core room */
        if (w->tick >= s->end_at + 10) {
            s->phase = 0;
            toa_wardens_core_begin(w, s->survivor == 0);
        }
        return;
    }
    WorldToaNpc* surv = toa_find_npc(w, TOA_WARDENS, (uint8_t)(s->survivor + 1));
    if (!surv) return;
    /* P2 Specials */
    if (s->divine_at && w->tick >= s->divine_at) {
        s->divine_at = 0;
        static const uint32_t PR[3] = {1u << OSRS_PRAYER_PROTECT_FROM_MAGIC, 1u << OSRS_PRAYER_PROTECT_FROM_MELEE, 1u << OSRS_PRAYER_PROTECT_FROM_MISSILES};
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && a->placed && !(a->c.prayers_on & PR[s->divine_type]))
                toa_hit_agent_direct(w, t->party[m].agent, 1 + toa_rand(w, toa_scaled_dmg(t, TOA_WARDENS, 22)));
        }
    }
    if (s->entomb_at && w->tick >= s->entomb_at) {
        s->entomb_at = 0;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (!t->party[m].ghost && a->placed && toa_lx(TOA_WARDENS, a->p.x) == s->entomb_x && toa_ly(TOA_WARDENS, a->p.y) == s->entomb_y)
                a->frozen_until = w->tick + 6;
        }
    }
    /* Obelisk windmill/skull blasts (7x7 minus cardinals) */
    if (s->phase == 4) {
        if (s->obelisk_open) s->obelisk_open++;
    } else if (s->obelisk_open && w->tick >= s->obelisk_open && !s->skulls_until) {
        s->obelisk_open = 0, s->skulls_until = w->tick + 21, s->next_skull = w->tick + 1, s->skulls_out = 0;
    }
    if (s->skulls_until) {
        if (s->skulls_out < 10 && w->tick >= s->next_skull) {
            s->next_skull = w->tick + 2;
            s->skulls_out++;
            for (int i = 0; i < 12; i++)
                if (!s->skulls[i].land) { s->skulls[i].land = w->tick + 5, s->skulls[i].x = (int8_t)(22 + toa_rand(w, 21)), s->skulls[i].y = (int8_t)(24 + toa_rand(w, 21)); break; }
        }
        if (w->tick >= s->skulls_until) { s->skulls_until = 0; s->obelisk_open = w->tick + 33; }
    }
    for (int i = 0; i < 12; i++) {
        if (!s->skulls[i].land || w->tick < s->skulls[i].land) continue;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (t->party[m].ghost || !a->placed) continue;
            int dx = abs(toa_lx(TOA_WARDENS, a->p.x) - s->skulls[i].x), dy = abs(toa_ly(TOA_WARDENS, a->p.y) - s->skulls[i].y);
            int card = (dx == 0 || dy == 0) && dx + dy > 0;
            if (dx <= 3 && dy <= 3 && !card) toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_WARDENS, 13) + toa_rand(w, 3));
        }
        s->skulls[i].land = 0;
    }
    /* Kneel & Core Ejection */
    if (s->phase == 4) {
        if (w->tick == s->kneel_at + 5) {
            toa_npc_set_form(w, surv, s->survivor == 0 ? TOA_NPC_ELIDINIS_EXPOSED : TOA_NPC_TUMEKEN_EXPOSED);
        }
        if (w->tick == s->kneel_at + 7) {
            uint8_t csl = toa_spawn_npc(w, TOA_WARDENS, 5, s->survivor == 0 ? TOA_NPC_CORE_ELIDINIS : TOA_NPC_CORE_TUMEKEN,
                                        toa_room_x(TOA_WARDENS, s->core_x), toa_room_y(TOA_WARDENS, s->core_y), &TOA_STAT_CORE, 1, 0, 0);
            t->npcs[csl].force_max = 1;
            s->core_slot = csl;
            int band = s->health * 3 > s->health_max * 2 ? 21 : s->health * 3 > s->health_max ? 29 : 37;
            s->back_at = w->tick + 1u + (uint32_t)band;
        }
        if (s->back_at && w->tick >= s->back_at) {
            s->back_at = 0;
            if (s->core_slot != TOA_NO_SLOT) toa_despawn_slot(w, s->core_slot);
            s->core_slot = TOA_NO_SLOT;
            s->stand_at = w->tick + 3;
        }
        if (s->stand_at && w->tick >= s->stand_at) {
            s->stand_at = 0;
            s->magic_form = !s->magic_form;
            toa_npc_set_form(w, surv, toa_wardens_p2_form(s));
            w->combat.npc[surv->world_idx].hp = (uint16_t)s->shield_max;
            surv->untargetable = 0;
            s->phase = 3;
            s->next_attack = w->tick + 4;
        }
        return;
    }
    /* P2 Walk out & combat */
    if (w->tick >= s->wake + 14 && w->tick < s->wake + 19) {
        WorldNpc* wn = &w->npcs[surv->world_idx];
        world_boss_move_npc(w, surv->world_idx, (int)wn->x + (s->survivor == 0 ? 1 : -1), wn->y, 0);
        return;
    }
    if (w->tick < s->wake + 19) return;
    int d = 0;
    WorldNpc* wn = &w->npcs[surv->world_idx];
    uint32_t ag = toa_nearest_member(w, TOA_WARDENS, wn->x, wn->y, 5, &d);
    if (ag == WORLD_NO_AGENT) return;
    if (s->survivor == 1 ? d > 1 : d > 4) world_boss_step_toward(w, surv->world_idx, w->agents[ag].p.x, w->agents[ag].p.y, 0, 0);
    if (w->tick < s->next_attack) return;
    s->next_attack = w->tick + (s->survivor == 0 ? 7u : 8u);
    if (s->since_special >= 4 && (s->health * 100 <= s->health_max * 55 || toa_rand(w, 10) < 3 || s->since_special >= 8)) {
        s->since_special = 0;
        if (s->health * 100 <= s->health_max * 55) {
            s->entomb_x = (int8_t)toa_lx(TOA_WARDENS, w->agents[ag].p.x);
            s->entomb_y = (int8_t)toa_ly(TOA_WARDENS, w->agents[ag].p.y);
            s->entomb_at = w->tick + 6;
        } else {
            s->divine_type = (uint8_t)toa_rand(w, 3);
            for (int m = 0; m < t->party_n; m++)
                w->agents[t->party[m].agent].c.prayers_on &= ~((1u << OSRS_PRAYER_PROTECT_FROM_MAGIC) | (1u << OSRS_PRAYER_PROTECT_FROM_MISSILES) | (1u << OSRS_PRAYER_PROTECT_FROM_MELEE));
            s->divine_at = w->tick + 6;
        }
        return;
    }
    s->since_special++;
    if (d <= 1) toa_npc_attack_agent(w, surv, ag, ATTACK_STYLE_MELEE, toa_scaled_dmg(t, TOA_WARDENS, 20), 1, 0);
    else {
        int style = toa_rand(w, 2) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
        toa_npc_attack_agent(w, surv, ag, style, toa_scaled_dmg(t, TOA_WARDENS, 20), 5, 10);
    }
}

/* ============================================================================
   THE WARDENS: PHASE 3 & ENRAGE (m61_80, plane 1)
   ============================================================================ */

static const int8_t TOA_CORE_SIPHONS[7][2] = {{26, 43}, {38, 43}, {29, 39}, {35, 39}, {32, 44}, {24, 44}, {40, 44}};
static const int TOA_CORE_CHARGES[4] = {80, 60, 40, 20};

static inline int toa_core_row_x0(int y) { return y >= 43 ? 22 : 22 + (43 - y); }
static inline int toa_core_row_x1(int y) { return y >= 43 ? 42 : 42 - (43 - y); }
static inline int toa_core_on_floor(int x, int y) { return y >= 37 && y <= 45 && x >= toa_core_row_x0(y) && x <= toa_core_row_x1(y); }
static inline int toa_core_slam_hits(int kind, int x) { return kind == 0 ? x >= 33 : kind == 1 ? x <= 31 : (x <= 30 || x >= 34); }

static inline void toa_wardens_core_begin(World* w, int elidinis_survived) {
    WorldToa* t = w->toa;
    t->room_flags[TOA_WARDENS] |= TOA_ROOM_COMPLETE;
    toa_despawn_room_npcs(w, TOA_WARDENS);
    ToaCoreState* s = &t->core;
    memset(s, 0, sizeof(*s));
    s->elidinis = (uint8_t)(!elidinis_survived);
    s->phantom_slots[0] = s->phantom_slots[1] = TOA_NO_SLOT;
    for (int i = 0; i < 7; i++) s->siphons[i].slot = TOA_NO_SLOT;
    t->current_room = TOA_WARDENS_CORE;
    t->room_flags[TOA_WARDENS_CORE] = TOA_ROOM_ENTERED | TOA_ROOM_STARTED;
    t->room_started_tick[TOA_WARDENS_CORE] = t->room_started_tick[TOA_WARDENS];
    for (int m = 0; m < t->party_n; m++) {
        t->party[m].ghost = 0;
        world_agent_place(w, t->party[m].agent, (uint32_t)toa_room_x(TOA_WARDENS_CORE, 31 + toa_rand(w, 3)),
                          (uint32_t)toa_room_y(TOA_WARDENS_CORE, 41 + toa_rand(w, 2)), 1);
    }
    s->phase = 1; /* PHASE_THREE */
    s->start_tick = w->tick;
    uint8_t wsl = toa_spawn_npc(w, TOA_WARDENS_CORE, 1, s->elidinis ? TOA_NPC_ELIDINIS_P3 : TOA_NPC_TUMEKEN_P3,
                                toa_room_x(TOA_WARDENS_CORE, 30), toa_room_y(TOA_WARDENS_CORE, 32), &TOA_STAT_WARDEN_P3, 1, 1, 1);
    s->pool = t->npcs[wsl].max_hp;
    s->next_slam = w->tick + 6;
    s->slam_kind = 0;
}

static inline void toa_core_clear_siphons(World* w) {
    ToaCoreState* s = &w->toa->core;
    for (int i = 0; i < 7; i++) {
        if (s->siphons[i].active) toa_despawn_slot(w, s->siphons[i].slot);
        s->siphons[i].active = s->siphons[i].red = 0;
        s->siphons[i].slot = TOA_NO_SLOT;
    }
}

static inline void toa_core_begin_enrage(World* w, WorldToaNpc* wn) {
    WorldToa* t = w->toa;
    ToaCoreState* s = &t->core;
    s->phase = 3; /* PHASE_ENRAGE */
    s->enraged_at = w->tick;
    toa_core_clear_siphons(w);
    s->siphons_at = s->siphons_until = s->reversed_at = 0;
    toa_npc_set_form(w, wn, s->elidinis ? TOA_NPC_ELIDINIS_P3 : TOA_NPC_TUMEKEN_P3);
    wn->combat.def_level = 180;
    world_toa_clamp_def_drain(w, wn->world_idx);
    world_boss_heal_npc(w, wn->world_idx, s->pool / 5, wn->max_hp);
    s->next_row = w->tick + 6;
    s->row = 45;
    s->next_bolts = w->tick + 5;
    for (int i = 0; i < s->phantom_n; i++) s->phantom_next[i] = w->tick + 5;
}

static inline void toa_core_tick(World* w) {
    WorldToa* t = w->toa;
    ToaCoreState* s = &t->core;
    if (s->phase == 4) { /* PHASE_DEAD */
        if (s->dead_at && w->tick >= s->dead_at + 4) {
            s->dead_at = 0;
            if (!s->vault_crystal_src)
                s->vault_crystal_src = world_boss_loc_track_add(w, &t->loc_track, TOA_LOC_CRYS_WARDENS, toa_room_x(TOA_WARDENS_CORE, 32), toa_room_y(TOA_WARDENS_CORE, 38), 1, 10, 0);
            toa_spawn_npc(w, TOA_WARDENS_CORE, 4, TOA_NPC_OSMUMTEN, toa_room_x(TOA_WARDENS_CORE, 32), toa_room_y(TOA_WARDENS_CORE, 39), NULL, 0, 0, 0);
        }
        return;
    }
    if (t->room_flags[TOA_WARDENS_CORE] & TOA_ROOM_COMPLETE) return;
    WorldToaNpc* wn = toa_find_npc(w, TOA_WARDENS_CORE, 1);
    if (!wn) return;
    int insanity = toa_inv(t, TOA_INV_INSANITY);

    /* Slam landing */
    if (s->slam_land && w->tick >= s->slam_land) {
        s->slam_land = 0;
        int top = 18 * toa_raid_factor(t) / 1000;
        for (int m = 0; m < t->party_n; m++) {
            WorldAgent* a = &w->agents[t->party[m].agent];
            if (t->party[m].ghost || !a->placed) continue;
            int px = toa_lx(TOA_WARDENS_CORE, a->p.x), py = toa_ly(TOA_WARDENS_CORE, a->p.y);
            if (toa_core_on_floor(px, py) && toa_core_slam_hits(s->landing_kind, px))
                toa_hit_agent_direct(w, t->party[m].agent, top / 2 + toa_rand(w, top - top / 2 + 1));
        }
    }
    /* Phantoms */
    uint32_t pgap = s->phase == 3 ? 5u : 8u;
    for (int i = 0; i < s->phantom_n; i++) {
        if (s->phantom_hit[i] && w->tick >= s->phantom_hit[i]) {
            s->phantom_hit[i] = 0;
            for (int m = 0; m < t->party_n; m++) {
                WorldAgent* a = &w->agents[t->party[m].agent];
                if (!t->party[m].ghost && a->placed && abs(toa_lx(TOA_WARDENS_CORE, a->p.x) - s->phantom_tile[i][0]) <= 1 &&
                    abs(toa_ly(TOA_WARDENS_CORE, a->p.y) - s->phantom_tile[i][1]) <= 1)
                    toa_hit_agent_direct(w, t->party[m].agent, s->phantom_damage[i]);
            }
        }
        if (s->phantom_slots[i] == TOA_NO_SLOT || w->tick < s->phantom_next[i]) continue;
        s->phantom_next[i] = w->tick + pgap;
        WorldToaNpc* ph = &t->npcs[s->phantom_slots[i]];
        uint16_t id = ph->npc_id;
        uint32_t ag = toa_nearest_member(w, TOA_WARDENS_CORE, toa_room_x(TOA_WARDENS_CORE, 32), toa_room_y(TOA_WARDENS_CORE, 40), 1, NULL);
        if (ag == WORLD_NO_AGENT) continue;
        if (id == TOA_NPC_PHANTOM_ZEBAK || id == TOA_NPC_PHANTOM_AKKHA) {
            int magic = id == TOA_NPC_PHANTOM_ZEBAK ? s->zebak_magic : ((s->akkha_step / 4) & 1);
            if (id == TOA_NPC_PHANTOM_ZEBAK && toa_rand(w, 3) == 0) s->zebak_magic = !s->zebak_magic;
            if (id == TOA_NPC_PHANTOM_AKKHA && (s->akkha_step++ % 4) == 3) continue;
            toa_npc_attack_agent(w, ph, ag, magic ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED, toa_scaled_dmg(t, TOA_WARDENS_CORE, 16), 7, 0);
        } else {
            s->phantom_tile[i][0] = (int8_t)toa_lx(TOA_WARDENS_CORE, w->agents[ag].p.x);
            s->phantom_tile[i][1] = (int8_t)toa_ly(TOA_WARDENS_CORE, w->agents[ag].p.y);
            s->phantom_hit[i] = w->tick + (id == TOA_NPC_PHANTOM_BABA ? 6u : 7u);
            s->phantom_damage[i] = 1 + toa_rand(w, toa_scaled_dmg(t, TOA_WARDENS_CORE, id == TOA_NPC_PHANTOM_BABA ? 10 : 24));
        }
    }
    /* Charge / Skulls phase */
    if (s->phase == 2) {
        if (w->tick == s->charge_at + 2 && (s->charges == 2 || s->charges == 3) && s->phantom_n < 2) {
            int idx = s->phantom_n++;
            uint16_t pid = s->elidinis ? (idx == 0 ? TOA_NPC_PHANTOM_AKKHA : TOA_NPC_PHANTOM_KEPHRI)
                                       : (idx == 0 ? TOA_NPC_PHANTOM_ZEBAK : TOA_NPC_PHANTOM_BABA);
            uint8_t psl = toa_spawn_npc(w, TOA_WARDENS_CORE, 3, pid, toa_room_x(TOA_WARDENS_CORE, idx == 0 ? 39 : 21),
                                        toa_room_y(TOA_WARDENS_CORE, 33), &TOA_STAT_ZEBAK, 0, 1, 0);
            t->npcs[psl].untargetable = 1;
            s->phantom_slots[idx] = psl;
            s->phantom_next[idx] = w->tick + 8;
            if (idx == 0) s->zebak_magic = 1;
        }
        if (s->siphons_at && w->tick >= s->siphons_at) {
            s->siphons_at = 0;
            s->siphons_until = w->tick + (insanity ? 12u : 18u);
            for (int i = 0; i < s->siphon_n; i++) {
                uint8_t ssl = toa_spawn_npc(w, TOA_WARDENS_CORE, 2, TOA_NPC_SIPHON,
                                            toa_room_x(TOA_WARDENS_CORE, TOA_CORE_SIPHONS[i][0]),
                                            toa_room_y(TOA_WARDENS_CORE, TOA_CORE_SIPHONS[i][1]), &TOA_STAT_SIPHON, 1, 0, 0);
                t->npcs[ssl].aux = (uint8_t)i;
                s->siphons[i].slot = ssl, s->siphons[i].red = 0, s->siphons[i].active = 1;
            }
        }
        if (s->reversed_at && w->tick >= s->reversed_at) {
            int hit = ((s->pool / 20) + 5) / 10 * 10;
            if (hit < 50) hit = 50;
            uint16_t hp = w->combat.npc[wn->world_idx].hp;
            w->combat.npc[wn->world_idx].hp = hp > hit ? (uint16_t)(hp - hit) : 1u;
            s->phase = 1, s->siphons_until = s->reversed_at = 0;
            toa_npc_set_form(w, wn, s->elidinis ? TOA_NPC_ELIDINIS_P3 : TOA_NPC_TUMEKEN_P3);
            s->slam_kind = 0, s->next_slam = w->tick + 9;
            return;
        }
        if (s->siphons_until && w->tick >= s->siphons_until) {
            int left = 0;
            for (int i = 0; i < s->siphon_n; i++) if (s->siphons[i].active && !s->siphons[i].red) left++;
            toa_core_clear_siphons(w);
            if (left) {
                int dmg = toa_scaled_dmg(t, TOA_WARDENS_CORE, 30) * left;
                for (int m = 0; m < t->party_n; m++)
                    if (!t->party[m].ghost && w->agents[t->party[m].agent].placed)
                        toa_hit_agent_direct(w, t->party[m].agent, dmg);
            }
            s->phase = 1, s->siphons_until = 0;
            toa_npc_set_form(w, wn, s->elidinis ? TOA_NPC_ELIDINIS_P3 : TOA_NPC_TUMEKEN_P3);
            s->slam_kind = 0, s->next_slam = w->tick + 9;
        }
        return;
    }
    /* Enrage: row-collapse & lightning */
    if (s->phase == 3) {
        if (w->tick >= s->next_row && s->row >= 40) {
            int y = s->row;
            for (int m = 0; m < t->party_n; m++) {
                WorldAgent* a = &w->agents[t->party[m].agent];
                if (t->party[m].ghost || !a->placed) continue;
                int px = toa_lx(TOA_WARDENS_CORE, a->p.x), py = toa_ly(TOA_WARDENS_CORE, a->p.y);
                if (py == y && px >= toa_core_row_x0(y) && px <= toa_core_row_x1(y)) {
                    world_agent_place(w, t->party[m].agent, (uint32_t)toa_room_x(TOA_WARDENS_CORE, toa_clamp(px - 1, 28, 36)),
                                      (uint32_t)toa_room_y(TOA_WARDENS_CORE, y - 1), 1);
                    toa_hit_agent_direct(w, t->party[m].agent, toa_scaled_dmg(t, TOA_WARDENS_CORE, 11) + toa_rand(w, 3));
                }
            }
            for (int x = toa_core_row_x0(y); x <= toa_core_row_x1(y); x++)
                world_boss_tile_block_set(w, &t->blocks, TOA_WARDENS_CORE, toa_room_x(TOA_WARDENS_CORE, x), toa_room_y(TOA_WARDENS_CORE, y), 1, 1);
            s->row--;
            s->next_row = w->tick + (insanity ? 12u : 18u);
        }
        if (w->tick >= s->next_bolts) {
            int bt = s->bolt_tick++;
            if (bt == 0) {
                s->bolt_n = 0;
                for (int i = 0; i < 9 && s->bolt_n < 24; i++) {
                    int y = 37 + toa_rand(w, s->row - 36);
                    int x = toa_core_row_x0(y) + toa_rand(w, toa_core_row_x1(y) - toa_core_row_x0(y) + 1);
                    s->bolts[s->bolt_n].x = (int8_t)x, s->bolts[s->bolt_n++].y = (int8_t)y;
                }
            }
            if (bt >= 3) {
                int top = 18 * toa_raid_factor(t) / 1000;
                for (int m = 0; m < t->party_n; m++) {
                    WorldAgent* a = &w->agents[t->party[m].agent];
                    if (t->party[m].ghost || !a->placed) continue;
                    int px = toa_lx(TOA_WARDENS_CORE, a->p.x), py = toa_ly(TOA_WARDENS_CORE, a->p.y), hit = 0;
                    for (int i = 0; i < s->bolt_n; i++) if (s->bolts[i].x == px && s->bolts[i].y == py) { hit = 1; break; }
                    if (hit) toa_hit_agent_direct(w, t->party[m].agent, top / 3 + toa_rand(w, top - top / 3 + 1));
                }
            }
            for (int i = 0; i < s->bolt_n; i++) s->bolts[i].x += (int8_t)(toa_rand(w, 3) - 1), s->bolts[i].y += (int8_t)(toa_rand(w, 3) - 1);
            if (s->bolt_tick >= 6) { s->bolt_tick = 0; s->next_bolts = w->tick + 1; }
        }
        return;
    }
    /* P3 slams & charge triggers */
    uint16_t hp = w->combat.npc[wn->world_idx].hp;
    if (w->tick + 1 >= s->next_slam && s->charges < 4 && (int32_t)hp * 100 <= s->pool * TOA_CORE_CHARGES[s->charges]) {
        s->phase = 2; /* PHASE_CHARGE */
        toa_npc_set_form(w, wn, s->elidinis ? TOA_NPC_ELIDINIS_CHARGING : TOA_NPC_TUMEKEN_CHARGING);
        s->charge_at = w->tick, s->siphons_at = w->tick + 6, s->siphon_n = (uint8_t)(4 + s->charges);
        s->charges++;
        return;
    }
    if (w->tick >= s->next_slam) {
        s->landing_kind = s->slam_kind;
        s->slam_land = w->tick + (s->slam_kind == 2 ? (insanity ? 4u : 5u) : (insanity ? 2u : 3u));
        s->slam_kind = (uint8_t)((s->slam_kind + 1) % 3);
        int low = (int32_t)hp * 2 < s->pool;
        s->next_slam = w->tick + (insanity ? (low ? 4u : 5u) : (low ? 6u : 7u));
    }
}

/* ============================================================================
   OSMUMTEN'S BURIAL CHAMBER (REWARD VAULT) & LOOT TABLE
   ============================================================================ */

/* Exact OSRS ToA purple weights (total 24): Fang 7, Lightbearer 7, Ward 3, Masori 2/2/2, Shadow 1. */
static const struct { uint16_t obj; uint8_t weight; } TOA_UNIQUES[7] = {
    {TOA_OBJ_FANG, 7}, {TOA_OBJ_LIGHTBEARER, 7}, {TOA_OBJ_WARD, 3},
    {TOA_OBJ_MASORI_MASK, 2}, {TOA_OBJ_MASORI_BODY, 2}, {TOA_OBJ_MASORI_CHAPS, 2}, {TOA_OBJ_SHADOW, 1},
};

static const struct { uint16_t obj; uint16_t divisor; } TOA_STD_LOOT[16] = {
    {995, 1}, {560, 20}, {562, 15}, {566, 40}, {565, 30}, {11232, 60}, {1149, 4000}, {445, 50},
    {454, 40}, {5300, 1200}, {5295, 1200}, {5304, 1500}, {5296, 600}, {TOA_OBJ_LILY, 180}, {390, 90}, {1392, 600},
};

static inline void toa_member_add_loot(ToaMember* pm, uint16_t obj, uint32_t qty) {
    if (pm->loot_n >= TOA_LOOT_SLOTS || qty == 0) return;
    pm->loot_obj[pm->loot_n] = obj;
    pm->loot_qty[pm->loot_n++] = qty;
}

static inline uint16_t toa_roll_unique_item(World* w) {
    int total = 0;
    for (int i = 0; i < 7; i++) total += TOA_UNIQUES[i].weight;
    int r = toa_rand(w, total);
    for (int i = 0; i < 7; i++) { if (r < TOA_UNIQUES[i].weight) return TOA_UNIQUES[i].obj; r -= TOA_UNIQUES[i].weight; }
    return TOA_UNIQUES[0].obj;
}

static inline void toa_roll_vault_loot(World* w) {
    WorldToa* t = w->toa;
    if (t->loot_rolled) return;
    t->loot_rolled = 1;
    t->purple_winner = TOA_NO_SLOT;
    int64_t raw_pts = 0;
    for (int m = 0; m < t->party_n; m++) raw_pts += t->party[m].points > 0 ? t->party[m].points : 0;
    int64_t total_pts = raw_pts > 64000 ? 64000 : raw_pts;
    int rl = t->raid_level;
    int x = (rl > 400 ? 400 : rl) + (rl > 400 ? (rl - 400) / 3 : 0);
    int denom = 10500 - 20 * x;
    if (denom < 1000) denom = 1000;
    /* Purple chance in basis points (0..5500 = 0..55.00%), capped at 64,000 effective points. */
    int64_t bps = total_pts * 100 / denom;
    if (bps > 5500) bps = 5500;
    if (total_pts > 0 && toa_rand(w, 10000) < (int)bps) {
        uint16_t item = toa_roll_unique_item(w);
        /* Entry mode (rl < 150): Fang & Lightbearer stay full rate; Ward/Masori/Shadow have 1/50 penalty. */
        if (rl < 150 && item != TOA_OBJ_FANG && item != TOA_OBJ_LIGHTBEARER && toa_rand(w, 50) != 0)
            item = OSRS_OBJ_NONE;
        if (item != OSRS_OBJ_NONE) {
            int64_t pick = (int64_t)world_rng_below(world_rng(w->seed, w->tick, ++t->rng_seq, TOA_RNG_BASE), (uint64_t)raw_pts);
            int win = 0;
            for (int m = 0; m < t->party_n; m++) {
                int32_t pts = t->party[m].points > 0 ? t->party[m].points : 0;
                if (pick < pts) { win = m; break; }
                pick -= pts;
            }
            t->purple_winner = (uint8_t)win;
            t->party[win].received_unique = 1;
            toa_member_add_loot(&t->party[win], item, 1);
        }
    }
    /* Standard loot (3 rolls for non-purple members) + independent tertiary rolls for all. */
    for (int m = 0; m < t->party_n; m++) {
        ToaMember* pm = &t->party[m];
        int32_t pts = pm->points > 1500 ? pm->points : 1500;
        if (!pm->received_unique) {
            for (int r = 0; r < 3; r++) {
                int idx = toa_rand(w, 16);
                uint32_t qty = (uint32_t)(pts / TOA_STD_LOOT[idx].divisor);
                if (qty < 1) qty = 1;
                toa_member_add_loot(pm, TOA_STD_LOOT[idx].obj, qty);
            }
        }
        /* Tertiary: Thread of Elidinis (1/10) and Keris Jewels (1/60 each) */
        if (toa_rand(w, 10) == 0) toa_member_add_loot(pm, TOA_OBJ_THREAD, 1);
        static const uint16_t JEWELS[3] = {TOA_OBJ_JEWEL_SUN, TOA_OBJ_JEWEL_BREACH, TOA_OBJ_JEWEL_BLACK};
        for (int j = 0; j < 3; j++) if (toa_rand(w, 60) == 0) toa_member_add_loot(pm, JEWELS[j], 1);
    }
}

/* ============================================================================
   COMBAT HOOKS (CALLED FROM world_combat.h)
   ============================================================================ */

static inline const OsrsNpcCombat* world_toa_npc_combat(const World* w, uint32_t i) {
    return &toa_npc_of_c(w, i)->combat;
}

static inline int world_toa_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    const WorldToaNpc* tn = toa_npc_of_c(w, i);
    return tn && tn->active && tn->attackable && !tn->untargetable && world_toa_has_agent(w, agent);
}

static inline uint8_t world_toa_npc_attack_op(const World* w, uint32_t i) {
    const WorldToaNpc* tn = toa_npc_of_c(w, i);
    return tn && tn->active && tn->attackable && !tn->untargetable ? 2u : 0u;
}

static inline int world_toa_spec_cost(const World* w, uint32_t agent, int cost) {
    const WorldToa* t = w->toa;
    int m = toa_member_idx(t, agent);
    if (m < 0) return cost;
    if (toa_inv(t, TOA_INV_OVERLY_DRAINING)) return 100;
    if (t->party[m].adrenaline_until > w->tick) return (cost + 1) / 2;
    return cost;
}

static inline int world_toa_blocks_consume(const World* w, uint32_t agent, uint8_t kind) {
    const WorldToa* t = w->toa;
    if (toa_member_idx(t, agent) < 0) return 0;
    return kind != OSRS_CONSUMABLE_POTION && toa_inv(t, TOA_INV_ON_A_DIET);
}

static inline void world_toa_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage) {
    (void)source;
    toa_deadly_prayers(w, agent, damage);
}

static inline int world_toa_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit) {
    WorldToaNpc* tn = toa_npc_of(w, i);
    if (!tn) return damage;
    tn->last_hit_style = (uint8_t)style;
    WorldToa* t = w->toa;
    if (tn->force_max) return max_hit > 0 ? max_hit : damage;
    switch (tn->room) {
        case TOA_SCABARAS:
            if (tn->role >= 64) return 0; /* Puzzle obelisk */
            return damage;
        case TOA_KEPHRI:
            if (tn->role == 1 && t->kephri.phase == 1) return 0; /* Stunned */
            return damage;
        case TOA_AKKHA: {
            ToaAkkhaState* s = &t->akkha;
            if (tn->role == 2) return (int)tn->aux == s->killable ? damage : 0;
            if (tn->role == 1) {
                if (s->phase == 2 || s->phase == 4) return 0;
                if (s->phase == 3) return style == ATTACK_STYLE_MELEE ? damage : 0;
                /* Overhead protection against current attacking style */
                static const int PR_ST[3] = {ATTACK_STYLE_MELEE, ATTACK_STYLE_RANGED, ATTACK_STYLE_MAGIC};
                if (style == PR_ST[s->style]) return 0;
                if (s->shadows_up && s->charge > 0) s->charge--;
                WorldNpc* an = &w->npcs[tn->world_idx];
                int guarded = s->shadows_at || (s->shadows_up && (s->open < 0 || toa_akkha_quadrant(toa_lx(TOA_AKKHA, an->x) + 1, toa_ly(TOA_AKKHA, an->y) + 1) != s->open));
                return guarded ? 0 : damage;
            }
            return damage;
        }
        case TOA_WARDENS: {
            ToaWardensState* s = &t->wardens;
            if (tn->role == 5) return max_hit > 0 ? max_hit : damage; /* Core takes max hit */
            if ((tn->role == 1 || tn->role == 2) && s->phase == 3) {
                int ok = s->magic_form ? (style == ATTACK_STYLE_MAGIC) : (style == ATTACK_STYLE_RANGED);
                if (!ok) return 0;
                int lo = max_hit / 2;
                return damage < lo ? lo : damage;
            }
            if (tn->role == 1 || tn->role == 2) return 0;
            return damage;
        }
        case TOA_WARDENS_CORE: {
            ToaCoreState* s = &t->core;
            if (tn->role == 2) {
                if (style != ATTACK_STYLE_MELEE || s->siphons[tn->aux].red) return 0;
                w_set_action_delay(w, agent, 1);
                return damage > 0 ? damage : 1;
            }
            if (tn->role == 1 && s->phase == 4) return 0;
            return damage;
        }
        default:
            return damage;
    }
}

static inline void world_toa_land_hit(World* w, uint32_t agent, uint32_t i, int damage) {
    WorldToaNpc* tn = toa_npc_of(w, i);
    if (!tn || !tn->active) return;
    if (damage < 0) damage = 0;
    world_toa_clamp_def_drain(w, i);
    WorldToa* t = w->toa;
    WorldNpcCombat* c = &w->combat.npc[i];

    /* Special non-HP hits first */
    if (tn->room == TOA_SCABARAS && tn->role >= 64) {
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, damage, WORLD_SWING_WEAPON, 0, 0);
        int r = tn->role - 64;
        toa_scab_obelisk_hit(w, r / 8, r % 8);
        return;
    }
    if (tn->room == TOA_ZEBAK && tn->role == 3) {
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, damage, WORLD_SWING_WEAPON, 0, 0);
        for (int j = 0; j < 16; j++)
            if (t->zebak.jugs[j].active && t->zebak.jugs[j].slot == (uint8_t)(tn - t->npcs)) { toa_zebak_break_jug(w, j); return; }
        return;
    }
    if (tn->room == TOA_WARDENS && tn->role == 5 && t->wardens.phase == 4) {
        /* Core takes 5x damage directly to Warden's P2 health pool */
        ToaWardensState* s = &t->wardens;
        int d5 = damage * 5;
        int dealt_core = d5 < s->health ? d5 : s->health;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt_core, WORLD_SWING_WEAPON, 0, 0);
        toa_add_points(t, agent, damage * 2);
        s->health = s->health > d5 ? s->health - d5 : 0;
        if (s->health == 0) {
            toa_despawn_slot(w, s->core_slot);
            s->core_slot = TOA_NO_SLOT;
            s->phase = 5; /* PHASE_END */
            s->end_at = w->tick;
            s->back_at = s->stand_at = 0;
        }
        return;
    }
    if (tn->room == TOA_WARDENS_CORE && tn->role == 2) {
        /* Disarm blue Energy Siphon with melee */
        ToaCoreState* s = &t->core;
        int idx = tn->aux;
        if (tn->last_hit_style != ATTACK_STYLE_MELEE || s->siphons[idx].red) return;
        world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, damage, WORLD_SWING_WEAPON, 0, 0);
        s->siphons[idx].red = 1;
        toa_npc_set_form(w, tn, TOA_NPC_SIPHON_RED);
        tn->untargetable = 1;
        toa_add_points(t, agent, 50);
        int all = 1;
        for (int k = 0; k < s->siphon_n; k++) if (s->siphons[k].active && !s->siphons[k].red) all = 0;
        if (all) { toa_core_clear_siphons(w); s->siphons_until = 0; s->reversed_at = w->tick + 2; }
        return;
    }

    int dealt = damage < (int)c->hp ? damage : (int)c->hp;
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dealt, WORLD_SWING_WEAPON, 0, 0);
    if (dealt > 0) {
        int mult = (tn->room == TOA_WARDENS_CORE && tn->role == 1) ? 25 : (tn->room == TOA_WARDENS && tn->role == 3) ? 15 : 10;
        toa_add_points(t, agent, dealt * mult / 10);
    }
    c->hp = (uint16_t)(c->hp > (uint16_t)damage ? c->hp - (uint16_t)damage : 0u);
    if (damage > 0) world_npc_damaged_set(w, i);

    /* Boss phase thresholds & death transitions */
    if (tn->room == TOA_ZEBAK && tn->role == 1) {
        if (c->hp == 0 && !t->zebak.dead_at) {
            t->zebak.dead_at = w->tick + 2;
            toa_stop_attackers_of(w, i);
            toa_despawn_slot(w, (uint8_t)(tn - t->npcs));
        }
        return;
    }
    if (tn->room == TOA_KEPHRI && tn->role == 1) {
        if (c->hp == 0) {
            if (t->kephri.phase == 0) { c->hp = 1; toa_kephri_break_shield(w, tn); }
            else if (t->kephri.phase == 2) { c->hp = 1; t->kephri.phase = 3; t->kephri.dead_at = w->tick + 2; toa_stop_attackers_of(w, i); }
        }
        return;
    }
    if (tn->room == TOA_BABA && tn->role == 1) {
        if (c->hp == 0 && !t->baba.dead_at) { c->hp = 1; t->baba.dead_at = w->tick + 2; toa_stop_attackers_of(w, i); }
        return;
    }
    if (tn->room == TOA_BABA && tn->role == 4 && c->hp == 0) {
        if (toa_inv(t, TOA_INV_JUNGLE_JAPES)) {
            int bx = toa_lx(TOA_BABA, w->npcs[i].x), by = toa_ly(TOA_BABA, w->npcs[i].y);
            for (int k = 0; k < 2; k++)
                for (int p = 0; p < 16; p++)
                    if (!t->baba.peels[p].live) { t->baba.peels[p].live = 1, t->baba.peels[p].x = (int8_t)bx, t->baba.peels[p].y = (int8_t)(by + k), t->baba.peels[p].stepped_at = 0; break; }
        }
        toa_despawn_slot(w, (uint8_t)(tn - t->npcs));
        return;
    }
    if (tn->room == TOA_AKKHA) {
        ToaAkkhaState* s = &t->akkha;
        if (tn->role == 2 && c->hp == 0) {
            int q = tn->aux;
            s->spent |= (uint8_t)(1u << q);
            s->open = (int8_t)q;
            s->shadow_slots[q] = TOA_NO_SLOT;
            toa_despawn_slot(w, (uint8_t)(tn - t->npcs));
            return;
        }
        if (tn->role == 1) {
            if (s->phase == 3) {
                if (c->hp == 0) {
                    c->hp = 1;
                    tn->untargetable = 1;
                    toa_stop_attackers_of(w, i);
                    s->phase = 4, s->dead_at = w->tick + 2;
                    return;
                }
                if (damage > 0 && ++s->final_hits >= (uint8_t)(3 + (t->party_n - 1))) toa_akkha_swap_corner(w, tn);
                return;
            }
            if (s->thresholds < 4) {
                int line = s->max_hp * TOA_AKKHA_THRESH[s->thresholds] / 100;
                if ((int)c->hp <= line) {
                    c->hp = (uint16_t)line;
                    s->thresholds++;
                    s->shadows_at = w->tick + 1;
                    s->shadows_up = 0;
                    return;
                }
            }
            if (c->hp == 0) { c->hp = 1; toa_akkha_begin_final(w, tn); }
            return;
        }
    }
    if (tn->room == TOA_WARDENS) {
        ToaWardensState* s = &t->wardens;
        if (tn->role == 3 && s->phase == 1 && c->hp == 0) {
            c->hp = 1;
            s->phase = 2; /* PHASE_BREAK */
            s->break_at = w->tick + 1;
            toa_npc_set_form(w, tn, TOA_NPC_OBELISK_P2);
            tn->untargetable = 1;
            toa_stop_attackers_of(w, i);
            return;
        }
        if ((tn->role == 1 || tn->role == 2) && s->phase == 3 && c->hp == 0) {
            c->hp = 1;
            toa_wardens_kneel(w, tn);
            return;
        }
    }
    if (tn->room == TOA_WARDENS_CORE && tn->role == 1) {
        ToaCoreState* s = &t->core;
        if (s->phase != 3 && (int32_t)c->hp * 100 <= s->pool * 5) {
            if (c->hp == 0) c->hp = 1;
            toa_core_begin_enrage(w, tn);
            return;
        }
        if (c->hp == 0) {
            c->hp = 1;
            toa_stop_attackers_of(w, i);
            s->phase = 4, s->dead_at = w->tick;
            for (int p = 0; p < 2; p++) if (s->phantom_slots[p] != TOA_NO_SLOT) { toa_despawn_slot(w, s->phantom_slots[p]); s->phantom_slots[p] = TOA_NO_SLOT; }
            toa_despawn_slot(w, (uint8_t)(tn - t->npcs));
            toa_complete_room(w, TOA_WARDENS_CORE);
            toa_roll_vault_loot(w);
        }
        return;
    }
    /* Generic add death */
    if (c->hp == 0) toa_despawn_slot(w, (uint8_t)(tn - t->npcs));
}

/* ============================================================================
   RAID LIFECYCLE, DEATH/WIPE, MOVEMENT, DISPATCH & HASH
   ============================================================================ */

static inline void toa_refill_party(World* w) {
    WorldToa* t = w->toa;
    for (int m = 0; m < t->party_n; m++) {
        t->party[m].ghost = 0;
        WorldAgent* a = &w->agents[t->party[m].agent];
        a->p.current[OSRS_SKILL_HITPOINTS] = a->p.base[OSRS_SKILL_HITPOINTS];
        a->p.current[OSRS_SKILL_PRAYER] = a->p.base[OSRS_SKILL_PRAYER];
        a->p.run_energy = 10000;
        a->p.special_energy = 100;
        a->c.toxin = a->c.toxin_level = 0;
    }
}

static inline void toa_enter_room(World* w, int room) {
    WorldToa* t = w->toa;
    t->current_room = (uint8_t)room;
    if (t->room_flags[room] & TOA_ROOM_ENTERED) return;
    t->room_flags[room] |= TOA_ROOM_ENTERED;
    switch (room) {
        case TOA_NEXUS:        toa_update_nexus(w); break;
        case TOA_CRONDIS:      toa_crondis_enter(w); break;
        case TOA_ZEBAK:        toa_zebak_enter(w); break;
        case TOA_SCABARAS:     toa_scab_enter(w); break;
        case TOA_KEPHRI:       toa_kephri_enter(w); break;
        case TOA_APMEKEN:      toa_apm_enter(w); break;
        case TOA_BABA:         toa_baba_enter(w); break;
        case TOA_HET:          toa_het_enter(w); break;
        case TOA_AKKHA:        toa_akkha_enter(w); break;
        case TOA_WARDENS:      toa_wardens_enter(w); break;
        case TOA_WARDENS_CORE: toa_wardens_core_begin(w, !t->core.elidinis); break;
        case TOA_VAULT:
            toa_roll_vault_loot(w);
            toa_spawn_npc(w, TOA_VAULT, 1, TOA_NPC_OSMUMTEN_VAULT, toa_room_x(TOA_VAULT, 32), toa_room_y(TOA_VAULT, 23), NULL, 0, 0, 0);
            break;
        default: break;
    }
}

static inline void toa_start_room(World* w, int room) {
    WorldToa* t = w->toa;
    if (t->room_flags[room] & (TOA_ROOM_STARTED | TOA_ROOM_COMPLETE)) return;
    t->room_flags[room] |= TOA_ROOM_STARTED;
    t->room_started_tick[room] = w->tick;
    switch (room) {
        case TOA_CRONDIS:  toa_crondis_start(w); break;
        case TOA_ZEBAK:    toa_zebak_start(w); break;
        case TOA_SCABARAS: toa_scab_start(w); break;
        case TOA_KEPHRI:   toa_kephri_start(w); break;
        case TOA_APMEKEN:  toa_apm_start(w); break;
        case TOA_BABA:     toa_baba_start(w); break;
        case TOA_HET:      toa_het_start(w); break;
        case TOA_AKKHA:    toa_akkha_start(w); break;
        case TOA_WARDENS:  toa_wardens_start(w); break;
        default: break;
    }
}

static inline void toa_complete_room(World* w, int room) {
    WorldToa* t = w->toa;
    if (t->room_flags[room] & TOA_ROOM_COMPLETE) return;
    t->room_flags[room] |= TOA_ROOM_COMPLETE;
    t->room_ticks_total += w->tick - t->room_started_tick[room];
    uint8_t p = TOA_ROOMS[room].path;
    int points = TOA_ROOMS[room].boss ? 1500 : 500;
    for (int m = 0; m < t->party_n; m++) t->party[m].points += points;
    if (TOA_ROOMS[room].boss && p != TOA_NO_PATH) {
        t->paths_done |= (uint8_t)(1u << p);
        /* Walk the Path levels up 1..2 remaining paths when a path finishes. */
        if (toa_inv(t, TOA_INV_WALK_THE_PATH)) {
            int rem[4], n = 0;
            for (int k = 0; k < TOA_PATH_COUNT; k++) if (!(t->paths_done & (1u << k))) rem[n++] = k;
            if (n > 0) t->path_level[rem[toa_rand(w, n)]]++;
        }
        toa_spawn_npc(w, room, 9, TOA_NPC_OSMUMTEN, toa_room_x(room, TOA_PATHS[p].osmumten_x),
                      toa_room_y(room, TOA_PATHS[p].osmumten_y), NULL, 0, 0, 0);
        toa_refill_party(w);
    }
}

static inline void toa_land_party(World* w, int room) {
    WorldToa* t = w->toa;
    const ToaRoomGeom* g = &TOA_ROOMS[room];
    toa_enter_room(w, room);
    for (int m = 0; m < t->party_n; m++) {
        int lx = g->land_x0 + toa_rand(w, g->land_x1 - g->land_x0 + 1);
        int ly = g->land_y0 + toa_rand(w, g->land_y1 - g->land_y0 + 1);
        world_agent_place(w, t->party[m].agent, (uint32_t)toa_room_x(room, lx), (uint32_t)toa_room_y(room, ly), g->plane);
    }
}

static inline void toa_reset_room(World* w, int room) {
    WorldToa* t = w->toa;
    toa_despawn_room_npcs(w, room);
    world_boss_tile_block_clear(w, &t->blocks, room);
    for (int i = 0; i < TOA_MAX_HAZARDS; i++) if (t->hazards[i].room == room) t->hazards[i].kind = 0;
    t->room_flags[room] = 0;
    if (room == TOA_WARDENS_CORE) world_boss_loc_track_revert_one(w, &t->loc_track, &t->core.vault_crystal_src);
}

/* Detach before death processing, but keep the party available until retrieval is settled. */
static inline WorldToa* toa_detach(World* w) {
    WorldToa* t = w->toa;
    if (!t) return NULL;
    toa_despawn_room_npcs(w, -1);
    world_boss_tile_block_clear(w, &t->blocks, -1);
    world_boss_loc_track_revert(w, &t->loc_track);
    for (int m = 0; m < t->party_n; m++) {
        uint32_t ag = t->party[m].agent;
        toa_strip_raid_items(w, ag);
        world_agent_place(w, ag, TOA_LOBBY_X, TOA_LOBBY_Y, 0);
        w->agents[ag].p.current[OSRS_SKILL_HITPOINTS] = w->agents[ag].p.base[OSRS_SKILL_HITPOINTS];
        w->agents[ag].p.current[OSRS_SKILL_PRAYER] = w->agents[ag].p.base[OSRS_SKILL_PRAYER];
        w->agents[ag].c.life = WORLD_LIFE_ALIVE;
    }
    w->toa = NULL;
    return t;
}

static inline void toa_teardown(World* w) {
    free(toa_detach(w));
}

static inline void toa_leave_party_in_place(World* w, int m) {
    WorldToa* t = w->toa;
    uint32_t ag = t->party[m].agent;
    toa_strip_raid_items(w, ag);
    uint8_t last = --t->party_n;
    t->party[m] = t->party[last];
    if (t->purple_winner == (uint8_t)m) t->purple_winner = TOA_NO_SLOT;
    else if (t->purple_winner == last) t->purple_winner = (uint8_t)m;
    if (t->party_n == 0) toa_teardown(w);
}

static inline int world_toa_on_agent_death(World* w, uint32_t agent) {
    WorldToa* t = w->toa;
    if (!t) return 0;
    int m = toa_member_idx(t, agent);
    if (m < 0) return 0;
    WorldAgent* a = &w->agents[agent];
    /* Global safe-death guard: agents dying outside ToA rooms leave the raid and suffer normal death. */
    if (toa_room_at(a->p.x, a->p.y, a->plane) < 0) {
        toa_leave_party_in_place(w, m);
        return 0;
    }
    int32_t pts = t->party[m].points;
    int32_t pen = pts / 5;
    if (pen < 1000) pen = 1000;
    t->party[m].points = pts > pen ? pts - pen : 0; /* -max(1000, 20%) personal points on death */
    t->party[m].ghost = 1;

    int alive = 0;
    for (int k = 0; k < t->party_n; k++) if (!t->party[k].ghost) alive++;
    if (alive > 0) {
        const ToaRoomGeom* g = &TOA_ROOMS[t->current_room];
        return world_boss_safe_death_reset(w, agent, (uint16_t)toa_room_x(t->current_room, g->land_x0),
                                           (uint16_t)toa_room_y(t->current_room, g->land_y0), g->plane);
    }
    /* Full party wipe */
    if (t->attempts_left == 0) {
        t = toa_detach(w);
        for (int k = 0; k < t->party_n; k++) {
            uint32_t ag = t->party[k].agent;
            world_retrieval_store(w, ag, WORLD_RETRIEVAL_TOA, 0);
            world_boss_safe_death_reset(w, ag, TOA_LOBBY_X, TOA_LOBBY_Y, 0);
        }
        free(t);
        return 1;
    }
    if (t->attempts_left > 0) t->attempts_left--;
    int room = t->current_room;
    if (room != TOA_NEXUS && room != TOA_VAULT) toa_reset_room(w, room);
    const ToaRoomGeom* g = &TOA_ROOMS[room];
    world_boss_safe_death_reset(w, agent, (uint16_t)toa_room_x(room, g->land_x0),
                                (uint16_t)toa_room_y(room, g->land_y0), g->plane);
    toa_refill_party(w);
    toa_land_party(w, room);
    return 1;
}

/* Public helper to configure raid level (0..500) and invocations before starting first path. */
static inline void world_toa_configure(World* w, int raid_level, uint64_t invocations) {
    WorldToa* t = w->toa;
    if (!t) return;
    if (t->started) return;
    t->raid_level = (int16_t)toa_clamp(raid_level, 0, 500);
    t->invocations = invocations;
    t->attempts_left = (int8_t)toa_attempts_for(invocations);
    int pl = toa_inv(t, TOA_INV_PATHSEEKER) ? 1 : 0;
    for (int p = 0; p < TOA_PATH_COUNT; p++) t->path_level[p] = (uint8_t)pl;
}

/* Beneath Cursed Sands gates both the board and entry. Only entry joins the party. */
static inline WorldToa* toa_open_lobby(World* w, uint32_t agent) {
    if (osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_BENEATHCURSEDSANDS) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return NULL;
    }
    if (!w->toa) {
        w->toa = toa_alloc(w);
        w->toa->purple_winner = TOA_NO_SLOT;
        world_toa_configure(w, 150, toa_default_invocations());
    }
    return w->toa;
}

static inline void toa_configure_lobby_board(World* w, uint32_t agent, uint8_t op) {
    WorldToa* t = toa_open_lobby(w, agent);
    if (!t) return;
    if (t->started) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    static const int PRESET_RL[5] = {0, 150, 300, 400, 500};
    uint64_t def_invs = toa_default_invocations();
    uint64_t exp_invs = (def_invs & ~TOA_INV_BIT(TOA_INV_PERSISTENCE)) |
                        TOA_INV_BIT(TOA_INV_SOFTCORE_RUN) | TOA_INV_BIT(TOA_INV_WALK_THE_PATH) |
                        TOA_INV_BIT(TOA_INV_INSANITY);
    uint64_t inv400 = exp_invs | TOA_INV_BIT(TOA_INV_QUIET_PRAYERS) |
                      TOA_INV_BIT(TOA_INV_ON_A_DIET) | TOA_INV_BIT(TOA_INV_DEHYDRATION);
    uint64_t inv500 = (inv400 & ~TOA_INV_BIT(TOA_INV_SOFTCORE_RUN)) | TOA_INV_BIT(TOA_INV_HARDCORE_RUN);
    const uint64_t PRESET_INV[5] = {0ull, def_invs, exp_invs, inv400, inv500};

    int idx;
    if (op == 1) {
        idx = 0;
        for (int k = 0; k < 5; k++) {
            if (t->raid_level < PRESET_RL[k]) { idx = k; break; }
            if (t->raid_level == PRESET_RL[k]) { idx = (k + 1) % 5; break; }
        }
    } else if (op == 2) idx = 0;
    else if (op == 3) idx = 1;
    else if (op == 4) idx = 2;
    else idx = 4;
    world_toa_configure(w, PRESET_RL[idx], PRESET_INV[idx]);
}

static inline void toa_enter_lobby(World* w, uint32_t agent) {
    WorldToa* t = toa_open_lobby(w, agent);
    if (!t) return;
    WorldAgent* a = &w->agents[agent];
    t->in_raid = 1;
    if (toa_member_idx(t, agent) < 0) {
        if (t->started || t->party_n >= TOA_MAX_PARTY) { w_message(w, agent, WORLD_MSG_CANT_NOW); return; }
        t->party[t->party_n++].agent = (uint16_t)agent;
    }
    a->p.run_energy = 10000;
    world_agent_place(w, agent, (uint32_t)toa_room_x(TOA_NEXUS, 30), (uint32_t)toa_room_y(TOA_NEXUS, 41), 0);
    toa_enter_room(w, TOA_NEXUS);
}

static inline void world_toa_moved(World* w, uint32_t agent, int x0, int y0) {
    WorldToa* t = w->toa;
    int m = toa_member_idx(t, agent);
    if (m < 0 || t->party[m].ghost) return;
    WorldAgent* a = &w->agents[agent];
    int room = toa_room_at(a->p.x, a->p.y, a->plane);
    if (room == TOA_SCABARAS) {
        toa_scab_step(w, agent, toa_lx(TOA_SCABARAS, a->p.x), toa_ly(TOA_SCABARAS, a->p.y));
    } else if (room == TOA_AKKHA && t->akkha.trail_until && w->tick >= t->akkha.trail_from && w->tick < t->akkha.trail_until) {
        for (int i = 0; i < 48; i++)
            if (!t->akkha.orbs[i].active) {
                t->akkha.orbs[i].active = 1, t->akkha.orbs[i].unstable = 0;
                t->akkha.orbs[i].x = (int8_t)toa_lx(TOA_AKKHA, x0), t->akkha.orbs[i].y = (int8_t)toa_ly(TOA_AKKHA, y0);
                t->akkha.orbs[i].gone = w->tick + 7;
                break;
            }
    }
}

static inline int toa_is_vault_chest(uint32_t cid) {
    return cid == TOA_LOC_VAULT_SARCOPHAGUS || cid == TOA_LOC_VAULT_SEARCH ||
           (cid >= TOA_LOC_VAULT_CHEST_1 && cid <= TOA_LOC_VAULT_CHEST_5) ||
           cid == TOA_LOC_VAULT_CHEST_6 || cid == TOA_LOC_VAULT_CHEST_7 || cid == TOA_LOC_VAULT_CHEST_8;
}

static inline uint16_t world_toa_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid0 = w->s->loc_def_cache_id[t->type];
        if ((cid0 == TOA_LOC_LOBBY_ENTRY || cid0 == TOA_LOC_RETRIEVAL_CHEST) && t->op == 1)
            return WORLD_SCRIPT_TOA;
        if (cid0 == TOA_LOC_LOBBY_BOARD && t->op >= 1 && t->op <= 5) return WORLD_SCRIPT_TOA;
    }
    if (t->kind == WORLD_TARGET_HELD && t->op == 1 && toa_is_supply_item(t->type)) return WORLD_SCRIPT_TOA;
    if (__builtin_expect(w->toa == NULL, 1)) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == TOA_LOC_EXIT || cid == TOA_LOC_EXIT_CRONDIS || cid == TOA_LOC_EXIT_ZEBAK || cid == TOA_LOC_EXIT_KEPHRI ||
            cid == TOA_LOC_EXIT_AKKHA || cid == TOA_LOC_EXIT_BABA || cid == TOA_LOC_EXIT_WARDENS || cid == TOA_LOC_PATH_BARRIER ||
            cid == TOA_LOC_DOOR_SCABARAS || cid == TOA_LOC_DOOR_APMEKEN || cid == TOA_LOC_DOOR_CRONDIS || cid == TOA_LOC_DOOR_HET ||
            cid == TOA_LOC_CONT_CRONDIS || cid == TOA_LOC_CONT_SCABARAS || cid == TOA_LOC_CONT_HET || cid == TOA_LOC_CONT_APMEKEN ||
            cid == TOA_LOC_CRYS_ZEBAK || cid == TOA_LOC_CRYS_KEPHRI || cid == TOA_LOC_CRYS_AKKHA || cid == TOA_LOC_CRYS_BABA ||
            cid == TOA_LOC_CRYS_WARDENS || cid == TOA_LOC_WATERFALL || cid == TOA_LOC_SCAB_HOLE || cid == TOA_LOC_SCAB_STONE ||
            cid == TOA_LOC_APM_PILLAR || cid == TOA_LOC_APM_HAMMERS || cid == TOA_LOC_APM_POTIONS || cid == TOA_LOC_HET_STATUE ||
            toa_is_vault_chest(cid)) {
            if (t->tile == OSRS_QUEST_ANY_TILE || toa_room_at((int)osrs_world_tile_x(t->tile), (int)osrs_world_tile_y(t->tile), osrs_world_tile_plane(t->tile)) >= 0)
                return WORLD_SCRIPT_TOA;
        }
    } else if (t->kind == WORLD_TARGET_NPC && world_toa_owns_npc(w, t->handle)) {
        const WorldToaNpc* tn = toa_npc_of_c(w, t->handle);
        if (tn->npc_id == TOA_NPC_HELPFUL_SPIRIT || tn->npc_id == TOA_NPC_OSMUMTEN || tn->npc_id == TOA_NPC_OSMUMTEN_VAULT) return WORLD_SCRIPT_TOA;
        if (tn->room == TOA_CRONDIS && tn->role == 1) return WORLD_SCRIPT_TOA;
        if (tn->room == TOA_ZEBAK && tn->role == 3 && t->op != 2) return WORLD_SCRIPT_TOA;
        if (tn->room == TOA_SCABARAS && tn->role >= 32 && tn->role < 64) return WORLD_SCRIPT_TOA;
        if (tn->room == TOA_HET && (tn->role == 1 || (tn->role >= 10 && tn->role <= 12))) return WORLD_SCRIPT_TOA;
    } else if (t->kind == WORLD_TARGET_HELD) {
        if (t->op == 1 && (t->type == TOA_OBJ_POTION || t->type == TOA_OBJ_MIRROR))
            return WORLD_SCRIPT_TOA;
    }
    return WORLD_SCRIPT_NONE;
}

static inline void world_toa_script(World* w, uint32_t agent, const WorldTarget* t) {
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid0 = w->s->loc_def_cache_id[t->type];
        if (cid0 == TOA_LOC_RETRIEVAL_CHEST && t->op == 1) {
            world_retrieval_reclaim(w, agent, WORLD_RETRIEVAL_TOA);
            return;
        }
        if (cid0 == TOA_LOC_LOBBY_ENTRY) { toa_enter_lobby(w, agent); return; }
        if (cid0 == TOA_LOC_LOBBY_BOARD) { toa_configure_lobby_board(w, agent, t->op); return; }
    }
    WorldToa* r = w->toa;
    if (!r) return;
    int m = toa_member_idx(r, agent);
    if (m < 0) return;
    WorldAgent* a = &w->agents[agent];

    if (t->kind == WORLD_TARGET_HELD) {
        if (toa_is_supply_item(t->type)) { toa_consume_supply(w, agent, (uint8_t)t->handle, t->type); return; }
        if (t->type == TOA_OBJ_POTION && toa_room_at(a->p.x, a->p.y, a->plane) == TOA_APMEKEN) {
            int lx = toa_lx(TOA_APMEKEN, a->p.x), ly = toa_ly(TOA_APMEKEN, a->p.y), on_v = 0;
            for (int v = 0; v < 4; v++) if (lx == TOA_APM_VENTS[v][0] && ly == TOA_APM_VENTS[v][1]) on_v = 1;
            if (on_v) toa_apm_fix_sight(w, agent, 1);
            return;
        }
        if (t->type == TOA_OBJ_MIRROR && toa_room_at(a->p.x, a->p.y, a->plane) == TOA_HET) {
            toa_het_place_mirror(w, agent, toa_lx(TOA_HET, a->p.x), toa_ly(TOA_HET, a->p.y) - 1, 0);
            return;
        }
        return;
    }

    if (t->kind == WORLD_TARGET_NPC && world_toa_owns_npc(w, t->handle)) {
        WorldToaNpc* tn = toa_npc_of(w, t->handle);
        if (tn->npc_id == TOA_NPC_HELPFUL_SPIRIT) { toa_claim_spirit(w, agent, t->op); return; }
        if (tn->npc_id == TOA_NPC_OSMUMTEN_VAULT) { toa_teardown(w); return; }
        if (tn->npc_id == TOA_NPC_OSMUMTEN) {
            if (tn->room == TOA_NEXUS && r->paths_done == ((1u << TOA_PATH_COUNT) - 1u)) { toa_land_party(w, TOA_WARDENS); return; }
            if (tn->room == TOA_WARDENS_CORE) { toa_land_party(w, TOA_VAULT); return; }
            toa_land_party(w, TOA_NEXUS);
            toa_update_nexus(w);
            return;
        }
        if (tn->room == TOA_CRONDIS && tn->role == 1) { toa_crondis_pour(w, agent); return; }
        if (tn->room == TOA_ZEBAK && tn->role == 3) { toa_zebak_jug_op(w, agent, (uint8_t)(tn - r->npcs), t->op); return; }
        if (tn->room == TOA_SCABARAS && tn->role >= 32 && tn->role < 64) { toa_scab_simon_push(w, tn->role - 32); return; }
        if (tn->room == TOA_HET && tn->role == 1) {
            if (r->het.struck_at && toa_het_pick_tier(a) >= -1) { r->party[m].mining_seal = 1; r->party[m].mining_next = w->tick + 1; }
            return;
        }
        if (tn->room == TOA_HET && tn->role >= 10 && tn->role <= 12) { toa_het_mirror_op(w, agent, tn->role - 10, t->op); return; }
        return;
    }

    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    int lx = (int)osrs_world_tile_x(t->tile), ly = (int)osrs_world_tile_y(t->tile);
    uint32_t lp = osrs_world_tile_plane(t->tile);
    int room = toa_room_at(lx, ly, lp);

    /* Exits abandon raid cleanly */
    if (cid == TOA_LOC_EXIT || cid == TOA_LOC_EXIT_CRONDIS || cid == TOA_LOC_EXIT_ZEBAK || cid == TOA_LOC_EXIT_KEPHRI ||
        cid == TOA_LOC_EXIT_AKKHA || cid == TOA_LOC_EXIT_BABA || cid == TOA_LOC_EXIT_WARDENS) {
        toa_teardown(w);
        return;
    }
    /* Nexus path doors */
    for (int p = 0; p < TOA_PATH_COUNT; p++) {
        if (cid == TOA_PATHS[p].door && room == TOA_NEXUS) {
            if (r->paths_done & (1u << p)) return;
            r->started = 1;
            if (!r->timer_start) r->timer_start = w->tick;
            toa_land_party(w, TOA_PATHS[p].challenge);
            return;
        }
        if (cid == TOA_PATHS[p].continue_loc && room == TOA_PATHS[p].challenge) {
            if (!(r->room_flags[TOA_PATHS[p].challenge] & TOA_ROOM_COMPLETE)) return;
            toa_land_party(w, TOA_PATHS[p].boss);
            return;
        }
        if (cid == TOA_PATHS[p].crystal && room == TOA_PATHS[p].boss) {
            if (r->room_flags[TOA_PATHS[p].boss] & TOA_ROOM_COMPLETE) return;
            for (int k = 0; k < r->party_n; k++)
                world_agent_place(w, r->party[k].agent, (uint32_t)toa_room_x(room, TOA_PATHS[p].crystal_x),
                                  (uint32_t)toa_room_y(room, TOA_PATHS[p].crystal_y), TOA_ROOMS[room].plane);
            toa_start_room(w, room);
            return;
        }
    }
    /* Wardens crystals (Nexus -> Wardens, Wardens P1 start, Wardens Core -> Vault) */
    if (cid == TOA_LOC_CRYS_WARDENS) {
        if (room == TOA_NEXUS && r->paths_done == ((1u << TOA_PATH_COUNT) - 1u)) { toa_land_party(w, TOA_WARDENS); return; }
        if (room == TOA_WARDENS && !(r->room_flags[TOA_WARDENS] & TOA_ROOM_COMPLETE)) {
            for (int k = 0; k < r->party_n; k++)
                world_agent_place(w, r->party[k].agent, (uint32_t)toa_room_x(TOA_WARDENS, 32), (uint32_t)toa_room_y(TOA_WARDENS, 46), 1);
            toa_start_room(w, TOA_WARDENS);
            return;
        }
        if (room == TOA_WARDENS_CORE && (r->room_flags[TOA_WARDENS_CORE] & TOA_ROOM_COMPLETE)) { toa_land_party(w, TOA_VAULT); return; }
        return;
    }
    /* Path barrier */
    if (cid == TOA_LOC_PATH_BARRIER && room >= 0) {
        int dx = lx > a->p.x ? 2 : lx < a->p.x ? -2 : 0;
        int dy = dx == 0 ? (ly > a->p.y ? 2 : -2) : 0;
        if (r->room_flags[room] & TOA_ROOM_COMPLETE) {
            world_agent_place(w, agent, (uint32_t)(a->p.x + dx), (uint32_t)(a->p.y + dy), a->plane);
            return;
        }
        if (r->room_flags[room] & TOA_ROOM_STARTED) return;
        for (int k = 0; k < r->party_n; k++)
            world_agent_place(w, r->party[k].agent, (uint32_t)(lx + (dx > 0 ? 1 : dx < 0 ? -1 : 0)),
                              (uint32_t)(ly + (dy > 0 ? 1 : dy < 0 ? -1 : 0)), a->plane);
        toa_start_room(w, room);
        return;
    }
    /* Challenge room static locs */
    if (cid == TOA_LOC_WATERFALL && room == TOA_CRONDIS) { toa_crondis_fill(w, agent, toa_lx(TOA_CRONDIS, lx), toa_ly(TOA_CRONDIS, ly)); return; }
    if (cid == TOA_LOC_SCAB_HOLE && room == TOA_SCABARAS) {
        int south = toa_ly(TOA_SCABARAS, ly) == 29;
        r->party[m].cross_at = w->tick + 2;
        r->party[m].cross_x = (int16_t)toa_room_x(TOA_SCABARAS, 28);
        r->party[m].cross_y = (int16_t)toa_room_y(TOA_SCABARAS, south ? 36 : 28);
        return;
    }
    if (cid == TOA_LOC_SCAB_STONE && room == TOA_SCABARAS) {
        int north = toa_ly(TOA_SCABARAS, a->p.y) < 32;
        world_agent_place(w, agent, (uint32_t)toa_room_x(TOA_SCABARAS, 40), (uint32_t)toa_room_y(TOA_SCABARAS, 32), 0);
        r->party[m].cross2_at = w->tick + 2;
        r->party[m].cross2_x = (int16_t)toa_room_x(TOA_SCABARAS, 40);
        r->party[m].cross2_y = (int16_t)toa_room_y(TOA_SCABARAS, north ? 35 : 29);
        return;
    }
    if (cid == TOA_LOC_APM_POTIONS && room == TOA_APMEKEN) { w_give(w, agent, TOA_OBJ_POTION, 1); return; }
    if (cid == TOA_LOC_APM_HAMMERS && room == TOA_APMEKEN) { if (!w_inv_count(w, agent, TOA_OBJ_HAMMER)) w_give(w, agent, TOA_OBJ_HAMMER, 1); return; }
    if (cid == TOA_LOC_APM_PILLAR && room == TOA_APMEKEN) { if (w_inv_count(w, agent, TOA_OBJ_HAMMER)) toa_apm_fix_sight(w, agent, 2); return; }
    if (cid == TOA_LOC_HET_STATUE && room == TOA_HET) { if (toa_het_pick_tier(a) < -1) w_give(w, agent, TOA_OBJ_BRONZE_PICK, 1); return; }
    /* Vault Sarcophagus / Chests */
    if (room == TOA_VAULT && toa_is_vault_chest(cid)) {
        ToaMember* pm = &r->party[m];
        if (pm->looted) return;
        pm->looted = 1;
        for (int k = 0; k < pm->loot_n; k++) w_give(w, agent, pm->loot_obj[k], pm->loot_qty[k]);
        return;
    }
}

static inline void world_toa_tick(World* w) {
    WorldToa* t = w->toa;
    if (!t || !t->in_raid) return;
    for (int s = 0; s < TOA_MAX_NPCS; s++)
        if (t->npcs[s].active && t->npcs[s].room == t->current_room)
            world_toa_clamp_def_drain(w, t->npcs[s].world_idx);
    toa_tick_member_buffs(w);
    int room = t->current_room;
    uint8_t flags = t->room_flags[room];
    /* Zebak and the Core handle their own death timers, including the delayed vault exit. */
    if ((flags & TOA_ROOM_STARTED) && (!(flags & TOA_ROOM_COMPLETE) || room == TOA_ZEBAK || room == TOA_WARDENS_CORE)) {
        switch (room) {
            case TOA_CRONDIS:      toa_crondis_tick(w); break;
            case TOA_ZEBAK:        toa_zebak_tick(w); break;
            case TOA_SCABARAS:     toa_scab_tick(w); break;
            case TOA_KEPHRI:       toa_kephri_tick(w); break;
            case TOA_APMEKEN:      toa_apm_tick(w); break;
            case TOA_BABA:         toa_baba_tick(w); break;
            case TOA_HET:          toa_het_tick(w); break;
            case TOA_AKKHA:        toa_akkha_tick(w); break;
            case TOA_WARDENS:      toa_wardens_tick(w); break;
            case TOA_WARDENS_CORE: toa_core_tick(w); break;
            default: break;
        }
    }
    toa_tick_hazards(w);
}

static inline void world_toa_agent_logout(World* w, uint32_t agent) {
    WorldToa* t = w->toa;
    if (!t) return;
    int m = toa_member_idx(t, agent);
    if (m < 0) return;
    world_agent_place(w, agent, TOA_LOBBY_X, TOA_LOBBY_Y, 0);
    toa_leave_party_in_place(w, m);
}

static inline uint64_t world_toa_hash(const World* w, uint64_t h) {
    return osrs_world_fnv(h, w->toa, sizeof(WorldToa) + w->toa->owned_cap);
}
