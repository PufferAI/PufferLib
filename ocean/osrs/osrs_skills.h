#ifndef OSRS_SKILLS_H
#define OSRS_SKILLS_H

#include <assert.h>
#include <stdint.h>

#include "osrs_types.h"
#include "osrs_xp_table_generated.h"

#define OSRS_XP_TENTHS_MAX 2000000000u

/** Level 1..99 reached with xp_tenths of experience. */
static inline int osrs_level_for_xp_tenths(uint32_t xp_tenths) {
    int lo = 1, hi = OSRS_MAX_SKILL_LEVEL;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (xp_tenths >= OSRS_XP_TENTHS_FOR_LEVEL[mid]) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

static inline void osrs_skill_set_level_raw(int16_t* base, int16_t* current, uint32_t* xp_tenths, OsrsSkill s, int level) {
    assert(level >= 1 && level <= OSRS_MAX_SKILL_LEVEL);
    base[s] = (int16_t)level;
    current[s] = (int16_t)level;
    xp_tenths[s] = OSRS_XP_TENTHS_FOR_LEVEL[level];
}

static inline int osrs_skill_add_xp_raw(int16_t* base, int16_t* current, uint32_t* xp_tenths, OsrsSkill s, uint32_t add) {
    uint32_t room = OSRS_XP_TENTHS_MAX - xp_tenths[s];
    xp_tenths[s] += add < room ? add : room;
    int before = base[s];
    int after = before;
    while (after < OSRS_MAX_SKILL_LEVEL && xp_tenths[s] >= OSRS_XP_TENTHS_FOR_LEVEL[after + 1]) after++;
    int gained = after - before;
    base[s] = (int16_t)after;
    if (current[s] <= before) current[s] += (int16_t)gained;
    return gained;
}

static inline int osrs_total_level_raw(const int16_t* base) {
    int total = 0;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) total += base[s];
    return total;
}

static inline int osrs_combat_level_raw(const int16_t* base) {
    int melee = base[OSRS_SKILL_ATTACK] + base[OSRS_SKILL_STRENGTH];
    int range = base[OSRS_SKILL_RANGED] * 3 / 2;
    int mage = base[OSRS_SKILL_MAGIC] * 3 / 2;
    int best = melee > range ? melee : range;
    if (mage > best) best = mage;
    int b = base[OSRS_SKILL_DEFENCE] + base[OSRS_SKILL_HITPOINTS] + base[OSRS_SKILL_PRAYER] / 2;
    return (10 * b + 13 * best) / 40;
}

#endif
