#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../osrs_encounter.h"
#include "../world/world_state.h"

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d CHECK(%s)\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

static WorldPlayer fresh_account(void) {
    WorldPlayer p;
    memset(&p, 0, sizeof(p));
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&p, (OsrsSkill)s, 1);
    world_skill_set_level(&p, OSRS_SKILL_HITPOINTS, 10);
    return p;
}

/* W:Experience: 83 for level 2, 83+91 for 3, 1,154 for 10, 101,333 for 50, 6,517,253 for 92, 13,034,431 for 99. */
static void test_xp_table_wiki_values(void) {
    CHECK(OSRS_XP_TENTHS_FOR_LEVEL[1] == 0);
    CHECK(OSRS_XP_TENTHS_FOR_LEVEL[2] == 830);
    CHECK(OSRS_XP_TENTHS_FOR_LEVEL[3] == 1740);
    CHECK(OSRS_XP_TENTHS_FOR_LEVEL[10] == 11540);
    CHECK(OSRS_XP_TENTHS_FOR_LEVEL[50] == 1013330);
    CHECK(OSRS_XP_TENTHS_FOR_LEVEL[92] == 65172530);
    CHECK(OSRS_XP_TENTHS_FOR_LEVEL[99] == 130344310);
    for (int level = 2; level <= OSRS_MAX_SKILL_LEVEL; level++) {
        CHECK(OSRS_XP_TENTHS_FOR_LEVEL[level] > OSRS_XP_TENTHS_FOR_LEVEL[level - 1]);
        CHECK(osrs_level_for_xp_tenths(OSRS_XP_TENTHS_FOR_LEVEL[level]) == level);
        CHECK(osrs_level_for_xp_tenths(OSRS_XP_TENTHS_FOR_LEVEL[level] - 1) == level - 1);
    }
    CHECK(osrs_level_for_xp_tenths(OSRS_XP_TENTHS_MAX) == 99);
}

/* Level-up keeps a boost, carries a drain along, moves an unboosted level with base (lostcity-engine-ts WorldPlayer.addXp). 200M cap: W:Experience. */
static void test_add_xp(void) {
    WorldPlayer p = fresh_account();
    CHECK(world_skill_add_xp(&p, OSRS_SKILL_WOODCUTTING, 829) == 0);
    CHECK(p.base[OSRS_SKILL_WOODCUTTING] == 1);
    CHECK(world_skill_add_xp(&p, OSRS_SKILL_WOODCUTTING, 1) == 1);
    CHECK(p.base[OSRS_SKILL_WOODCUTTING] == 2 && p.current[OSRS_SKILL_WOODCUTTING] == 2);

    CHECK(world_skill_add_xp(&p, OSRS_SKILL_MINING, OSRS_XP_TENTHS_FOR_LEVEL[10]) == 9);
    CHECK(p.base[OSRS_SKILL_MINING] == 10 && p.current[OSRS_SKILL_MINING] == 10);

    p.current[OSRS_SKILL_HITPOINTS] = 4;
    CHECK(world_skill_add_xp(&p, OSRS_SKILL_HITPOINTS, OSRS_XP_TENTHS_FOR_LEVEL[12] - OSRS_XP_TENTHS_FOR_LEVEL[10]) == 2);
    CHECK(p.base[OSRS_SKILL_HITPOINTS] == 12 && p.current[OSRS_SKILL_HITPOINTS] == 6);

    p.current[OSRS_SKILL_FISHING] = 4;
    CHECK(world_skill_add_xp(&p, OSRS_SKILL_FISHING, OSRS_XP_TENTHS_FOR_LEVEL[3]) == 2);
    CHECK(p.base[OSRS_SKILL_FISHING] == 3 && p.current[OSRS_SKILL_FISHING] == 4);

    world_skill_set_level(&p, OSRS_SKILL_COOKING, 99);
    CHECK(world_skill_add_xp(&p, OSRS_SKILL_COOKING, OSRS_XP_TENTHS_MAX) == 0);
    CHECK(p.xp_tenths[OSRS_SKILL_COOKING] == OSRS_XP_TENTHS_MAX && p.base[OSRS_SKILL_COOKING] == 99);
    CHECK(world_skill_add_xp(&p, OSRS_SKILL_COOKING, 10) == 0);
    CHECK(p.xp_tenths[OSRS_SKILL_COOKING] == OSRS_XP_TENTHS_MAX);
}

/* W:Combat level: new accounts 3, maxed 126, magic-based tops out at 109, worked example Base = 37.75 for Hp 60 Def 70 Pray 43. */
static void test_levels(void) {
    WorldPlayer p = fresh_account();
    CHECK(world_combat_level(&p) == 3);
    CHECK(world_total_level(&p) == 33);

    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&p, (OsrsSkill)s, 99);
    CHECK(world_combat_level(&p) == 126);
    CHECK(world_total_level(&p) == 99 * OSRS_SKILL_COUNT);

    world_skill_set_level(&p, OSRS_SKILL_ATTACK, 1);
    world_skill_set_level(&p, OSRS_SKILL_STRENGTH, 1);
    world_skill_set_level(&p, OSRS_SKILL_RANGED, 1);
    CHECK(world_combat_level(&p) == 109);

    world_skill_set_level(&p, OSRS_SKILL_HITPOINTS, 60);
    world_skill_set_level(&p, OSRS_SKILL_DEFENCE, 70);
    world_skill_set_level(&p, OSRS_SKILL_PRAYER, 43);
    world_skill_set_level(&p, OSRS_SKILL_MAGIC, 1);
    world_skill_set_level(&p, OSRS_SKILL_RANGED, 1);
    world_skill_set_level(&p, OSRS_SKILL_ATTACK, 40);
    world_skill_set_level(&p, OSRS_SKILL_STRENGTH, 40);
    CHECK(world_combat_level(&p) == 63);
}

/* Boost, restore and heal clocks run independently; prayer never drifts. */
static void test_stat_clocks(void) {
    WorldPlayer p = fresh_account();
    world_skill_set_level(&p, OSRS_SKILL_MINING, 60);
    world_skill_set_level(&p, OSRS_SKILL_AGILITY, 60);
    world_skill_set_level(&p, OSRS_SKILL_PRAYER, 60);
    world_skill_set_level(&p, OSRS_SKILL_ATTACK, 60);
    p.current[OSRS_SKILL_MINING] = 63;
    p.current[OSRS_SKILL_AGILITY] = 58;
    p.current[OSRS_SKILL_PRAYER] = 30;
    p.current[OSRS_SKILL_ATTACK] = 65;
    p.current[OSRS_SKILL_HITPOINTS] = 8;
    EncounterStatClocks c = {0, 40, 0};
    for (int t = 0; t < 60; t++) encounter_tick_stat_clocks_raw(p.base, p.current, &c, 100, 100, 50);
    CHECK(p.current[OSRS_SKILL_MINING] == 63 && p.current[OSRS_SKILL_AGILITY] == 59);
    CHECK(p.current[OSRS_SKILL_ATTACK] == 65 && p.current[OSRS_SKILL_HITPOINTS] == 9);
    for (int t = 0; t < 40; t++) encounter_tick_stat_clocks_raw(p.base, p.current, &c, 100, 100, 50);
    CHECK(p.current[OSRS_SKILL_ATTACK] == 64 && p.current[OSRS_SKILL_MINING] == 62 && p.current[OSRS_SKILL_HITPOINTS] == 10);
    for (int t = 0; t < 400; t++) encounter_tick_stat_clocks_raw(p.base, p.current, &c, 100, 100, 50);
    CHECK(p.current[OSRS_SKILL_ATTACK] == 60 && p.current[OSRS_SKILL_MINING] == 60);
    CHECK(p.current[OSRS_SKILL_AGILITY] == 60 && p.current[OSRS_SKILL_PRAYER] == 30);
}

int main(void) {
    test_xp_table_wiki_values();
    test_add_xp();
    test_levels();
    test_stat_clocks();
    printf("test_osrs_skills: ok\n");
    return 0;
}
