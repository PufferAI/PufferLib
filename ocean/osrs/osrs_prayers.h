/* The 32 prayers of the wiki Prayer list table, in its order: level, drain effect, conflict groups and level multipliers.
   Sources: wiki Prayer (Prayers list: levels, effects, drain effects; Conflicting prayers), the drain itself is
   encounter_drain_prayer_points in osrs_encounter.h. */
#ifndef OSRS_PRAYERS_H
#define OSRS_PRAYERS_H

#include <stddef.h>
#include <stdint.h>

#include "osrs_types.h"

typedef enum {
    OSRS_PRAYER_THICK_SKIN,
    OSRS_PRAYER_BURST_OF_STRENGTH,
    OSRS_PRAYER_CLARITY_OF_THOUGHT,
    OSRS_PRAYER_SHARP_EYE,
    OSRS_PRAYER_MYSTIC_WILL,
    OSRS_PRAYER_ROCK_SKIN,
    OSRS_PRAYER_SUPERHUMAN_STRENGTH,
    OSRS_PRAYER_IMPROVED_REFLEXES,
    OSRS_PRAYER_RAPID_RESTORE,
    OSRS_PRAYER_RAPID_HEAL,
    OSRS_PRAYER_PROTECT_ITEM,
    OSRS_PRAYER_HAWK_EYE,
    OSRS_PRAYER_MYSTIC_LORE,
    OSRS_PRAYER_STEEL_SKIN,
    OSRS_PRAYER_ULTIMATE_STRENGTH,
    OSRS_PRAYER_INCREDIBLE_REFLEXES,
    OSRS_PRAYER_PROTECT_FROM_MAGIC,
    OSRS_PRAYER_PROTECT_FROM_MISSILES,
    OSRS_PRAYER_PROTECT_FROM_MELEE,
    OSRS_PRAYER_EAGLE_EYE,
    OSRS_PRAYER_MYSTIC_MIGHT,
    OSRS_PRAYER_RETRIBUTION,
    OSRS_PRAYER_REDEMPTION,
    OSRS_PRAYER_SMITE,
    OSRS_PRAYER_PRESERVE,
    OSRS_PRAYER_CHIVALRY,
    OSRS_PRAYER_DEADEYE,
    OSRS_PRAYER_MYSTIC_VIGOUR,
    OSRS_PRAYER_PIETY,
    OSRS_PRAYER_RIGOUR,
    OSRS_PRAYER_AUGURY,
    OSRS_PRAYER_ZEAL,
    OSRS_PRAYER_COUNT,
} OsrsPrayer;

/* Conflict groups: enabling a prayer turns off every active prayer sharing a group with it. Ranged and magic prayers sit in both
   offence groups, the Chivalry tier in all three, Deadeye and Mystic Vigour boost Defence without the Defence group. */
enum { OSRS_PRAYER_GROUP_DEF = 1, OSRS_PRAYER_GROUP_STR = 2, OSRS_PRAYER_GROUP_ATT = 4, OSRS_PRAYER_GROUP_OVERHEAD = 8 };

/* unlock: Chivalry and Piety need the Knight Waves, Preserve, Rigour and Augury the Chambers of Xeric scrolls, Deadeye and Mystic
   Vigour the Royal Titans scrolls, Zeal the horn of bran. */
typedef struct {
    uint8_t level, drain, groups, unlock;
    uint8_t att, str, def, rng, rng_str, mag, magic_dmg_tenths;
} OsrsPrayerDef;

#define OSRS_PRAYER_OFF (OSRS_PRAYER_GROUP_STR | OSRS_PRAYER_GROUP_ATT)
#define OSRS_PRAYER_ALL3 (OSRS_PRAYER_GROUP_DEF | OSRS_PRAYER_GROUP_STR | OSRS_PRAYER_GROUP_ATT)

static const OsrsPrayerDef OSRS_PRAYER_DEFS[OSRS_PRAYER_COUNT] = {
    {1, 1, OSRS_PRAYER_GROUP_DEF, 0, 0, 0, 5, 0, 0, 0, 0},
    {4, 1, OSRS_PRAYER_GROUP_STR, 0, 0, 5, 0, 0, 0, 0, 0},
    {7, 1, OSRS_PRAYER_GROUP_ATT, 0, 5, 0, 0, 0, 0, 0, 0},
    {8, 1, OSRS_PRAYER_OFF, 0, 0, 0, 0, 5, 5, 0, 0},
    {9, 1, OSRS_PRAYER_OFF, 0, 0, 0, 0, 0, 0, 5, 0},
    {10, 6, OSRS_PRAYER_GROUP_DEF, 0, 0, 0, 10, 0, 0, 0, 0},
    {13, 6, OSRS_PRAYER_GROUP_STR, 0, 0, 10, 0, 0, 0, 0, 0},
    {16, 6, OSRS_PRAYER_GROUP_ATT, 0, 10, 0, 0, 0, 0, 0, 0},
    {19, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {22, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {25, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {26, 6, OSRS_PRAYER_OFF, 0, 0, 0, 0, 10, 10, 0, 0},
    {27, 6, OSRS_PRAYER_OFF, 0, 0, 0, 0, 0, 0, 10, 10},
    {28, 12, OSRS_PRAYER_GROUP_DEF, 0, 0, 0, 15, 0, 0, 0, 0},
    {31, 12, OSRS_PRAYER_GROUP_STR, 0, 0, 15, 0, 0, 0, 0, 0},
    {34, 12, OSRS_PRAYER_GROUP_ATT, 0, 15, 0, 0, 0, 0, 0, 0},
    {37, 12, OSRS_PRAYER_GROUP_OVERHEAD, 0, 0, 0, 0, 0, 0, 0, 0},
    {40, 12, OSRS_PRAYER_GROUP_OVERHEAD, 0, 0, 0, 0, 0, 0, 0, 0},
    {43, 12, OSRS_PRAYER_GROUP_OVERHEAD, 0, 0, 0, 0, 0, 0, 0, 0},
    {44, 12, OSRS_PRAYER_OFF, 0, 0, 0, 0, 15, 15, 0, 0},
    {45, 12, OSRS_PRAYER_OFF, 0, 0, 0, 0, 0, 0, 15, 20},
    {46, 3, OSRS_PRAYER_GROUP_OVERHEAD, 0, 0, 0, 0, 0, 0, 0, 0},
    {49, 6, OSRS_PRAYER_GROUP_OVERHEAD, 0, 0, 0, 0, 0, 0, 0, 0},
    {52, 18, OSRS_PRAYER_GROUP_OVERHEAD, 0, 0, 0, 0, 0, 0, 0, 0},
    {55, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0},
    {60, 24, OSRS_PRAYER_ALL3, 1, 15, 18, 20, 0, 0, 0, 0},
    {62, 12, OSRS_PRAYER_OFF, 1, 0, 0, 5, 18, 18, 0, 0},
    {63, 12, OSRS_PRAYER_OFF, 1, 0, 0, 5, 0, 0, 18, 30},
    {70, 24, OSRS_PRAYER_ALL3, 1, 20, 23, 25, 0, 0, 0, 0},
    {74, 24, OSRS_PRAYER_ALL3, 1, 0, 0, 25, 20, 23, 0, 0},
    {77, 24, OSRS_PRAYER_ALL3, 1, 0, 0, 25, 0, 0, 25, 40},
    {84, 24, OSRS_PRAYER_ALL3, 1, 25, 28, 25, 0, 0, 0, 0},
};


#define OSRS_PRAYER_BIT(p) (1u << (p))

/** The active set after clicking prayer p: off when on, else on with every conflicting active prayer off. */
static inline uint32_t osrs_prayer_toggle(uint32_t active, OsrsPrayer p) {
    if (active & OSRS_PRAYER_BIT(p)) return active & ~OSRS_PRAYER_BIT(p);
    uint8_t g = OSRS_PRAYER_DEFS[p].groups;
    for (int q = 0; q < OSRS_PRAYER_COUNT; q++)
        if (OSRS_PRAYER_DEFS[q].groups & g) active &= ~OSRS_PRAYER_BIT(q);
    return active | OSRS_PRAYER_BIT(p);
}

/** Summed drain effect of a set (wiki Prayer drain mechanics). */
static inline int osrs_prayer_drain_effect(uint32_t active) {
    int total = 0;
    for (; active; active &= active - 1) total += OSRS_PRAYER_DEFS[__builtin_ctz(active)].drain;
    return total;
}

/** Highest multiplier percent of one stat column (offset of att..mag in OsrsPrayerDef) over a set: the conflict groups leave at
    most one prayer per stat on. */
static inline int osrs_prayer_pct(uint32_t active, size_t column) {
    int best = 0;
    for (; active; active &= active - 1) {
        int v = ((const uint8_t*)&OSRS_PRAYER_DEFS[__builtin_ctz(active)])[column];
        if (v > best) best = v;
    }
    return best;
}

#define OSRS_PRAYER_PCT(active, field) osrs_prayer_pct((active), offsetof(OsrsPrayerDef, field))

/** A level under a prayer of pct percent: floor(level * (100 + pct) / 100) (wiki Maximum melee hit: effective level). */
static inline int osrs_prayer_level(int level, int pct) { return level * (100 + pct) / 100; }

/** The shared overhead of a set: the protection, Smite or Redemption overhead the combat owners read (Retribution has none). */
static inline OverheadPrayer osrs_prayer_overhead(uint32_t active) {
    if (active & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC)) return PRAYER_PROTECT_MAGIC;
    if (active & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES)) return PRAYER_PROTECT_RANGED;
    if (active & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE)) return PRAYER_PROTECT_MELEE;
    if (active & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE)) return PRAYER_SMITE;
    if (active & OSRS_PRAYER_BIT(OSRS_PRAYER_REDEMPTION)) return PRAYER_REDEMPTION;
    return PRAYER_NONE;
}

#endif
