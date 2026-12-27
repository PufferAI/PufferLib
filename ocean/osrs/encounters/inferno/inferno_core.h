#ifndef OSRS_INFERNO_CORE_H
#define OSRS_INFERNO_CORE_H

#include "../../osrs_collision.h"
#include <stdint.h>

/* ============================================================================
 * Canonical Inferno constants, wave/spawn/pillar tables, and stateless
 * geometry & timing helpers shared by encounter_inferno and world_boss_tzhaar.
 * Pure C11 header — zero world dependencies, zero mutable static state.
 * ============================================================================ */

/* Arena origin (OSRS world coordinates) and local scene bounds. */
#define INF_CORE_SCENE_ORIGIN_X         2246
#define INF_CORE_SCENE_ORIGIN_Y         5315
#define INF_CORE_ARENA_MIN_X            11
#define INF_CORE_ARENA_MAX_X            39
#define INF_CORE_ARENA_MIN_Y            14
#define INF_CORE_ARENA_MAX_Y            43

#define INF_CORE_PLAYER_START_X         25
#define INF_CORE_PLAYER_START_Y         16
#define INF_CORE_ZUK_PLAYER_START_X     25
#define INF_CORE_ZUK_PLAYER_START_Y     42
#define INF_CORE_ZUK_X                  22
#define INF_CORE_ZUK_Y                  49
#define INF_CORE_ZUK_SHIELD_X           23
#define INF_CORE_ZUK_SHIELD_Y           44

/* Pillars (3x3 footprints, 255 HP, collapse AoE damage). */
#define INF_CORE_NUM_PILLARS                3
#define INF_CORE_PILLAR_SIZE                3
#define INF_CORE_PILLAR_HP                  255
#define INF_CORE_PILLAR_COLLAPSE_PLAYER_DMG 49
#define INF_CORE_PILLAR_COLLAPSE_NPC_DMG    12

static const int INF_CORE_PILLAR_COORDS[INF_CORE_NUM_PILLARS][2] = {
    { 21, 20 },
    { 11, 34 },
    { 28, 36 },
};

/* Wave spawn positions (local arena coordinates). */
#define INF_CORE_NUM_SPAWN_TILES        9
static const int INF_CORE_SPAWN_TILES[INF_CORE_NUM_SPAWN_TILES][2] = {
    {12, 38}, {33, 38}, {14, 32}, {34, 31}, {27, 26},
    {16, 20}, {34, 18}, {12, 15}, {26, 15},
};

#define INF_CORE_NIBBLER_SPAWN_X        20
#define INF_CORE_NIBBLER_SPAWN_Y        31

/* Boss & add spawn coordinates (local arena coordinates). */
#define INF_CORE_W67_PLAYER_X           18
#define INF_CORE_W67_PLAYER_Y           32
#define INF_CORE_W67_JAD_X              23
#define INF_CORE_W67_JAD_Y              30
#define INF_CORE_W68_PLAYER_X           25
#define INF_CORE_W68_PLAYER_Y           30

static const int INF_CORE_W68_JAD_COORDS[3][2] = {
    {18, 33},
    {28, 33},
    {23, 22},
};

#define INF_CORE_ZUK_JAD_X              24
#define INF_CORE_ZUK_JAD_Y              32
#define INF_CORE_ZUK_JAD_STUN           7
#define INF_CORE_ZUK_SET_MAGER_X        20
#define INF_CORE_ZUK_SET_MAGER_Y        36
#define INF_CORE_ZUK_SET_MAGER_STUN     7
#define INF_CORE_ZUK_SET_RANGER_X       29
#define INF_CORE_ZUK_SET_RANGER_Y       36
#define INF_CORE_ZUK_SET_RANGER_STUN    9

#define INF_CORE_ZUK_HEALER_COUNT       4
static const int INF_CORE_ZUK_HEALER_COORDS[INF_CORE_ZUK_HEALER_COUNT][2] = {
    {16, 48}, {20, 48}, {30, 48}, {34, 48},
};

/* Canonical Inferno NPC combat & timing parameters. */
#define INF_CORE_ZUK_MAX_HIT                148
#define INF_CORE_ZUK_HIT_DELAY              4
#define INF_CORE_ZUK_VISUAL_DELAY           2
#define INF_CORE_ZUK_ENRAGED_ATTACK_SPEED   7
#define INF_CORE_ZUK_SHIELD_MIN_X           10
#define INF_CORE_ZUK_SHIELD_MAX_X           36
#define INF_CORE_ZUK_SHIELD_TURN_MIN_X      11
#define INF_CORE_ZUK_SHIELD_TURN_MAX_X      35
#define INF_CORE_ZUK_SHIELD_CORNER_PAUSE    4
#define INF_CORE_ZUK_SHIELD_SAFE_MIN_Y      41
#define INF_CORE_ZUK_PAUSE_HP               600
#define INF_CORE_ZUK_JAD_HP                 480
#define INF_CORE_ZUK_JAD_TIMER_BONUS        175
#define INF_CORE_ZUK_HEALERS_HP             240
#define INF_CORE_ZUK_INITIAL_SET_TIMER      72
#define INF_CORE_ZUK_SET_INTERVAL           350

/* JalTok-Jad: prayer checked 4 ticks after attack start, reduce_delay = 3 so
   total impact equals max(4, base projectile delay); never re-spawns healers
   after reaching full HP. */
#define INF_CORE_JAD_PRAYER_CHECK_DELAY             4
#define INF_CORE_JAD_REDUCE_DELAY                   3
#define INF_CORE_JAD_ATTACK_SPEED_SINGLE            8
#define INF_CORE_JAD_ATTACK_SPEED_TRIPLE            9
#define INF_CORE_JAD_HEALERS_SINGLE                 5
#define INF_CORE_JAD_HEALERS_TRIPLE_OR_ZUK          3
#define INF_CORE_JAD_RESPAWNS_HEALERS_AT_FULL_HP    0

/* Jal-Xil (Ranger) & Jal-Zek (Mager) projectile timing. */
#define INF_CORE_RANGER_EXTRA_HIT_DELAY     2
#define INF_CORE_RANGER_REDUCE_DELAY        (-INF_CORE_RANGER_EXTRA_HIT_DELAY)
#define INF_CORE_RANGER_VISUAL_DELAY        3
#define INF_CORE_MAGER_VISUAL_DELAY         2

/* Healers (Yt-HurKot & Jal-MejJak). */
#define INF_CORE_HEALER_HEAL_DELAY          3
#define INF_CORE_JAD_HEALER_HEAL_CAP        20
#define INF_CORE_ZUK_HEALER_HEAL_CAP        25
#define INF_CORE_ZUK_HEALER_SPARK_MIN_DMG   5
#define INF_CORE_ZUK_HEALER_SPARK_RANGE     6
#define INF_CORE_ZUK_HEALER_SPARK_DELAY     3

/* Jal-Ak (Blob): 3-tick half-cycle prayer read, 6-tick full attack cycle. */
#define INF_CORE_BLOB_HALF_CYCLE_TICKS      3
#define INF_CORE_BLOB_ATTACK_CYCLE_TICKS    6
#define INF_CORE_BLOB_SPLIT_ATTACK_TIMER    4

/* Jal-Nib (Nibbler): 0..4 pillar damage roll. */
#define INF_CORE_NIBBLER_MAX_HIT            4
#define INF_CORE_NIBBLER_DMG_ROLL           (INF_CORE_NIBBLER_MAX_HIT + 1)

/* Jal-MejRah (Bat): 300 run energy drain, 1/2 chance to drain combat stats. */
#define INF_CORE_BAT_RUN_ENERGY_DRAIN       300
#define INF_CORE_BAT_STAT_DRAIN_CHANCE_DENOM 2

/* Jal-ImKot (Meleer): dig after 38t (1/10) or 50t (guaranteed), 6t delay. */
#define INF_CORE_MELEER_DIG_MIN_TICKS       38
#define INF_CORE_MELEER_DIG_CHANCE_DENOM    10
#define INF_CORE_MELEER_DIG_MAX_TICKS       50
#define INF_CORE_MELEER_DIG_FREEZE_TICKS    6
#define INF_CORE_MELEER_DIG_STUN_TICKS      2
#define INF_CORE_MELEER_DIG_ATTACK_DELAY    6

/* Jal-Zek (Mager): revive 1/10 chance, 8-tick cooldown, half max HP. */
#define INF_CORE_MAGER_REVIVE_CHANCE_DENOM  10
#define INF_CORE_MAGER_REVIVE_COOLDOWN      8
#define INF_CORE_MAGER_REVIVE_HP_DIVISOR    2

/* Canonical Inferno NPC type enum & 69-wave composition table. */
#define INF_CORE_NUM_WAVES                  69
#define INF_CORE_WAVE_ZUK                   (INF_CORE_NUM_WAVES - 1)
#define INF_CORE_MAX_NPCS_PER_WAVE          9

typedef enum {
    INF_CORE_NPC_NIBBLER    = 0,
    INF_CORE_NPC_BAT        = 1,
    INF_CORE_NPC_BLOB       = 2,
    INF_CORE_NPC_BLOB_MELEE = 3,
    INF_CORE_NPC_BLOB_RANGE = 4,
    INF_CORE_NPC_BLOB_MAGE  = 5,
    INF_CORE_NPC_MELEER     = 6,
    INF_CORE_NPC_RANGER     = 7,
    INF_CORE_NPC_MAGER      = 8,
    INF_CORE_NPC_JAD        = 9,
    INF_CORE_NPC_ZUK        = 10,
    INF_CORE_NPC_HEALER_JAD = 11,
    INF_CORE_NPC_HEALER_ZUK = 12,
    INF_CORE_NPC_ZUK_SHIELD = 13,
    INF_CORE_NUM_NPC_TYPES  = 14
} InfCoreNpcType;

typedef struct {
    uint8_t types[INF_CORE_MAX_NPCS_PER_WAVE];
    int count;
} InfCoreWaveDef;

#define INF_W_N  INF_CORE_NPC_NIBBLER
#define INF_W_B  INF_CORE_NPC_BAT
#define INF_W_BL INF_CORE_NPC_BLOB
#define INF_W_M  INF_CORE_NPC_MELEER
#define INF_W_R  INF_CORE_NPC_RANGER
#define INF_W_MA INF_CORE_NPC_MAGER
#define INF_W_J  INF_CORE_NPC_JAD
#define INF_W_Z  INF_CORE_NPC_ZUK
#define INF_W_DEF(...) \
    { .types = { __VA_ARGS__ }, .count = (int)sizeof((uint8_t[]){ __VA_ARGS__ }) }

static const InfCoreWaveDef INF_CORE_WAVES[INF_CORE_NUM_WAVES] = {
    [0]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B),
    [1]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B),
    [2]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N),
    [3]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL),
    [4]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL),
    [5]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL),
    [6]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL),
    [7]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N),

    [8]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M),
    [9]  = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_M),
    [10] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_M),
    [11] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_M),
    [12] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL, INF_W_M),
    [13] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL, INF_W_M),
    [14] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL, INF_W_M),
    [15] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M, INF_W_M),
    [16] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N),

    [17] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_R),
    [18] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_R),
    [19] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_R),
    [20] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_R),
    [21] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL, INF_W_R),
    [22] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL, INF_W_R),
    [23] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL, INF_W_R),
    [24] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M, INF_W_R),
    [25] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_M, INF_W_R),
    [26] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_M, INF_W_R),
    [27] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_M, INF_W_R),
    [28] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL, INF_W_M, INF_W_R),
    [29] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL, INF_W_M, INF_W_R),
    [30] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL, INF_W_M, INF_W_R),
    [31] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M, INF_W_M, INF_W_R),
    [32] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_R, INF_W_R),
    [33] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N, INF_W_N),

    [34] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_MA),
    [35] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_MA),
    [36] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_MA),
    [37] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_MA),
    [38] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL, INF_W_MA),
    [39] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL, INF_W_MA),
    [40] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL, INF_W_MA),
    [41] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M, INF_W_MA),
    [42] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_M, INF_W_MA),
    [43] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_M, INF_W_MA),
    [44] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_M, INF_W_MA),
    [45] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL, INF_W_M, INF_W_MA),
    [46] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL, INF_W_M, INF_W_MA),
    [47] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL, INF_W_M, INF_W_MA),
    [48] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M, INF_W_M, INF_W_MA),
    [49] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_R, INF_W_MA),
    [50] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_R, INF_W_MA),
    [51] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_R, INF_W_MA),
    [52] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_R, INF_W_MA),
    [53] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL, INF_W_R, INF_W_MA),
    [54] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL, INF_W_R, INF_W_MA),
    [55] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL, INF_W_R, INF_W_MA),
    [56] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M, INF_W_R, INF_W_MA),
    [57] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_M, INF_W_R, INF_W_MA),
    [58] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_M, INF_W_R, INF_W_MA),
    [59] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_M, INF_W_R, INF_W_MA),
    [60] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_BL, INF_W_M, INF_W_R, INF_W_MA),
    [61] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_B, INF_W_B, INF_W_BL, INF_W_M, INF_W_R, INF_W_MA),
    [62] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_BL, INF_W_BL, INF_W_M, INF_W_R, INF_W_MA),
    [63] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_M, INF_W_M, INF_W_R, INF_W_MA),
    [64] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_R, INF_W_R, INF_W_MA),
    [65] = INF_W_DEF(INF_W_N, INF_W_N, INF_W_N, INF_W_MA, INF_W_MA),

    [66] = INF_W_DEF(INF_W_J),
    [67] = INF_W_DEF(INF_W_J, INF_W_J, INF_W_J),
    [68] = INF_W_DEF(INF_W_Z),
};

#undef INF_W_N
#undef INF_W_B
#undef INF_W_BL
#undef INF_W_M
#undef INF_W_R
#undef INF_W_MA
#undef INF_W_J
#undef INF_W_Z
#undef INF_W_DEF

/* ============================================================================
 * Pure stateless geometry & timing helpers
 * ============================================================================ */

/** True iff tile (x, y) lies inside any alive 3x3 Inferno pillar footprint. */
static inline int inf_core_tile_in_pillar(
    int x,
    int y,
    const int px[INF_CORE_NUM_PILLARS],
    const int py[INF_CORE_NUM_PILLARS],
    const uint8_t alive[INF_CORE_NUM_PILLARS]
) {
    for (int i = 0; i < INF_CORE_NUM_PILLARS; i++) {
        if (!alive[i]) continue;
        if (x >= px[i] && x < px[i] + INF_CORE_PILLAR_SIZE &&
            y >= py[i] && y < py[i] + INF_CORE_PILLAR_SIZE) {
            return 1;
        }
    }
    return 0;
}

/** True iff a size x size footprint at (x, y) overlaps any alive 3x3 pillar. */
static inline int inf_core_footprint_in_pillar(
    int x,
    int y,
    int size,
    const int px[INF_CORE_NUM_PILLARS],
    const int py[INF_CORE_NUM_PILLARS],
    const uint8_t alive[INF_CORE_NUM_PILLARS]
) {
    for (int i = 0; i < INF_CORE_NUM_PILLARS; i++) {
        if (!alive[i]) continue;
        if (los_aabb_overlap(x, y, size, px[i], py[i], INF_CORE_PILLAR_SIZE)) {
            return 1;
        }
    }
    return 0;
}

/** True iff tile (x, y) is within 1 tile (including corners) of a 3x3 pillar. */
static inline int inf_core_tile_adjacent_to_pillar(
    int x,
    int y,
    int pillar_x,
    int pillar_y
) {
    int dx = x - pillar_x;
    int dy = y - pillar_y;
    return dx >= -1 && dx <= INF_CORE_PILLAR_SIZE &&
        dy >= -1 && dy <= INF_CORE_PILLAR_SIZE;
}

/** Closest occupied tile of a multi-tile entity at (nx, ny, nsize) to (px, py). */
static inline void inf_core_closest_npc_tile(
    int px,
    int py,
    int nx,
    int ny,
    int nsize,
    int* out_x,
    int* out_y
) {
    int max_x = nx + nsize - 1;
    int max_y = ny + nsize - 1;
    *out_x = px < nx ? nx : (px > max_x ? max_x : px);
    *out_y = py < ny ? ny : (py > max_y ? max_y : py);
}

/** True ONLY on cardinal contact (dx + dy == 1) with an NPC footprint; NO diagonals. */
static inline int inf_core_cardinal_adjacent(
    int px,
    int py,
    int nx,
    int ny,
    int nsize
) {
    int cx, cy;
    inf_core_closest_npc_tile(px, py, nx, ny, nsize, &cx, &cy);
    int dx = px - cx;
    if (dx < 0) dx = -dx;
    int dy = py - cy;
    if (dy < 0) dy = -dy;
    return dx + dy == 1;
}

typedef struct {
    const int* px;
    const int* py;
    const uint8_t* alive;
} InfCorePillarLosCtx;

static inline uint32_t inf_core_pillar_los_flags(void* ctx, int x, int y) {
    const InfCorePillarLosCtx* p = (const InfCorePillarLosCtx*)ctx;
    return inf_core_tile_in_pillar(x, y, p->px, p->py, p->alive)
        ? LOS_FULL_MASK
        : 0u;
}

/** Exact closest-tile OSRS line-of-sight occlusion check against live pillars. */
static inline int inf_core_pillar_blocks_los(
    int ax,
    int ay,
    int asz,
    int tx,
    int ty,
    int tsz,
    const int px[INF_CORE_NUM_PILLARS],
    const int py[INF_CORE_NUM_PILLARS],
    const uint8_t alive[INF_CORE_NUM_PILLARS]
) {
    if (!alive[0] && !alive[1] && !alive[2]) return 0;

    int a_px, a_py;
    int t_px, t_py;
    inf_core_closest_npc_tile(tx, ty, ax, ay, asz, &a_px, &a_py);
    inf_core_closest_npc_tile(ax, ay, tx, ty, tsz, &t_px, &t_py);

    if (inf_core_tile_in_pillar(a_px, a_py, px, py, alive) ||
        inf_core_tile_in_pillar(t_px, t_py, px, py, alive)) {
        return 1;
    }
    if (a_px == t_px && a_py == t_py) return 0;

    InfCorePillarLosCtx ctx = { px, py, alive };
    return !los_has_line_of_sight_with_flags(
        inf_core_pillar_los_flags,
        &ctx,
        a_px,
        a_py,
        t_px,
        t_py,
        1,
        0);
}

/** Advance Zuk's Ancestral Glyph shield by one tick within inclusive X bounds
    [min_x, max_x] (local arena [10, 36], turning past 11/35 with a 4-tick
    corner pause in both normal and enraged phases). Returns 1 if the shield
    stepped this tick, 0 if it spent the tick paused. */
static inline int inf_core_zuk_shield_step(
    int* x,
    int* dir,
    int* pause_ticks,
    int min_x,
    int max_x
) {
    if (*pause_ticks > 0) {
        (*pause_ticks)--;
        return 0;
    }
    *x += *dir;
    if (*x <= min_x) {
        *x = min_x;
        *pause_ticks = INF_CORE_ZUK_SHIELD_CORNER_PAUSE;
        *dir = 1;
    } else if (*x >= max_x) {
        *x = max_x;
        *pause_ticks = INF_CORE_ZUK_SHIELD_CORNER_PAUSE;
        *dir = -1;
    }
    return 1;
}

/** True iff player stands behind the Ancestral Glyph safe column and north of safe_min_y. */
static inline int inf_core_player_behind_shield(
    int player_x,
    int player_y,
    int shield_x,
    int shield_size,
    int safe_min_y
) {
    return player_x >= shield_x &&
        player_x < shield_x + shield_size &&
        player_y >= safe_min_y;
}

/** JalTok-Jad attack speed in ticks for 0-based wave index (wave 68 = 9t, else 8t). */
static inline int inf_core_jad_attack_speed(int wave_zero_based) {
    return wave_zero_based == 67
        ? INF_CORE_JAD_ATTACK_SPEED_TRIPLE
        : INF_CORE_JAD_ATTACK_SPEED_SINGLE;
}

/** JalTok-Jad healer spawn count for 0-based wave index (wave 67 = 5, triple/Zuk = 3). */
static inline int inf_core_jad_healer_count(int wave_zero_based) {
    return wave_zero_based == 66
        ? INF_CORE_JAD_HEALERS_SINGLE
        : INF_CORE_JAD_HEALERS_TRIPLE_OR_ZUK;
}

#endif /* OSRS_INFERNO_CORE_H */
