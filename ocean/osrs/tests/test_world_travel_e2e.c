/* Travel to the Desert Treasure I regions through the osrs_world env's action heads (world_drive.h: every class checked against the
   mask, travel over the engine's travel graph with walks along a cost field over world.bin, doors opened on a click), each leg from a
   fresh agent at the Lumbridge spawn, every transport a click. Setup levels the agent to 99, supplies coins and waterskins for the desert
   and food for the Wilderness; the Morytania leg starts with Priest in Peril done. No placement after the spawn.
   - desert: Lumbridge to the Shantay Pass, a pass bought with Buy-pass (5 coins), the gate, the Shantay rug merchant's Travel to
     Pollnivneach (200 coins, 63 ticks), a walk to the Jaldraocht pyramid door
   - Entrana: Lumbridge to the Port Sarim monk, Take-boat refused while a weapon or armour is carried, accepted once they are dropped,
     the High Priest's church on Entrana, back with the Entrana monk
   - Morytania: Lumbridge to the Paterdomus trapdoor, the mausoleum gates, Drezel's warning, the holy barrier, a walk to Canifis
   - Wilderness GWD: Lumbridge across the ditch to the level 28 cave, the boulder refused at 59 Strength and moved at 99 (+5.5) both
     ways (its cache size 2 pins it in its corridor), the jutting wall refused at 59 Agility and passed at 99 (+5.5), the south hallway
     crevice to the Bandosian camp, a walk to the Armadylean camp, its crevice up to the west hallway and back down, the Bandosian crevice
     up, the wall back, the exit crevice beside the cave */
#include "ocean/osrs/tests/world_drive.h"

static void fresh(WenvVec* v) {
    *v = heads_solo();
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&AG->p, (OsrsSkill)s, 99);
    tick();
    printf("  fixture at %d,%d,%d (skills set to 99)\n", AG->p.x, AG->p.y, AG->plane);
}

static uint16_t fare_obj;
static uint32_t fare_before, fare_paid_at, fare_landed_at;

/** Ticks of the fare's payment and of the landing below y 3020. */
static void fare_watch(void) {
    if (!fare_paid_at && held(fare_obj) < fare_before) fare_paid_at = W->tick;
    if (!fare_landed_at && AG->p.y < 3020) fare_landed_at = W->tick;
}

static void desert(void) {
    WenvVec v;
    fresh(&v);
    uint16_t coins = obj_named("coins"), pass = obj_named("shantay_pass");
    osrs_obj_inv_add(&AG->inv, coins, 1000);
    osrs_obj_inv_add(&AG->inv, obj_named("water_skin4"), 1);
    osrs_obj_inv_add(&AG->inv, obj_named("water_skin4"), 1);
    int ok = go(3304, 3121, 0, 2);
    uint32_t shantay = spawn_near(4642, 3304, 3124, 0);
    ok &= NPC_OP(shantay, trigger_op(OSRS_QT_OPNPC, 4642, 1));
    UNTIL(held(pass), 20);
    report("Shantay Pass", ok && held(pass) == 1 && held(coins) == 995, "walked from Lumbridge, Buy-pass: 1 pass for 5 coins (%u held)", held(coins));
    WorldLoc gate = loc_near(4031, 3304, 3116, 0);
    ok &= LOC_OP(gate, trigger_op(OSRS_QT_OPLOC, 4031, 0), "Yeah, that poster doesn't scare me!");
    UNTIL(AG->p.y <= 3115, 10);
    report("Shantay gate", ok && AG->p.y <= 3115 && !held(pass), "the gate takes the pass and lets the agent into the desert at %d,%d", AG->p.x, AG->p.y);
    ok &= go(3310, 3110, 0, 2);
    uint32_t rug = spawn_near(17, 3311, 3109, 0);
    uint32_t before = held(coins);
    fare_obj = coins, fare_before = before, tick_hook = fare_watch;
    ok &= NPC_OP(rug, trigger_op(OSRS_QT_OPNPC, 17, 1), "I want to travel to Pollnivneach.");
    UNTIL(AG->p.y < 3020, 120);
    tick_hook = NULL;
    uint32_t ride = fare_landed_at - fare_paid_at;
    report("magic carpet", ok && AG->p.x == 3350 && AG->p.y == 3001 && held(coins) == before - 200 && ride >= 62 && ride <= 64,
           "Travel to Pollnivneach: %u coins, %u ticks (wiki 63), landed %d,%d", before - held(coins), ride, AG->p.x, AG->p.y);
    ok &= go(3233, 2901, 0, 1);
    WorldLoc door = loc_near(6545, 3233, 2899, 0);
    int door_class = loc_class(door, trigger_op(OSRS_QT_OPLOC, 6545, 0)) != 0;
    report("Jaldraocht pyramid", ok && door_class, "walked from Pollnivneach to %d,%d, the door's Open class is legal, %u ticks in all, %d HP", AG->p.x, AG->p.y, W->tick,
           AG->p.current[OSRS_SKILL_HITPOINTS]);
    wenv_free(&v);
}

static void entrana(void) {
    WenvVec v;
    fresh(&v);
    uint32_t armed = 0;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) armed += world_armed_obj(AG->inv.obj[s]);
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) armed += world_armed_obj(AG->worn.obj[s]);
    int ok = go(3046, 3234, 0, 2);
    uint32_t monk = spawn_near(1165, 3047, 3235, 0);
    int boat = trigger_op(OSRS_QT_OPNPC, 1165, 1);
    ok &= NPC_OP(monk, boat);
    ticks(8);
    report("Entrana search refuses", ok && armed && AG->p.x > 3000, "Take-boat with %u weapons or armour from the starting kit: refused, still at %d,%d", armed, AG->p.x,
           AG->p.y);
    ok &= disarm();
    ok &= NPC_OP(monk, boat);
    UNTIL(AG->p.x < 2900, 20);
    report("Entrana ferry", ok && AG->p.x == 2834 && AG->p.y == 3335, "disarmed, Take-boat: on the Entrana dock at %d,%d", AG->p.x, AG->p.y);
    ok &= go(2851, 3347, 0, 3);
    report("Entrana church", ok, "walked to the High Priest's church at %d,%d", AG->p.x, AG->p.y);
    ok &= go(2834, 3337, 0, 2);
    ok &= NPC_OP(spawn_near(1168, 2834, 3335, 0), 1, "Yes, I'm ready to go.");
    UNTIL(AG->p.x > 3000, 20);
    report("Entrana return", ok && AG->p.x == 3048 && AG->p.y == 3234, "Talk-to the Entrana monk: back on the Port Sarim dock at %d,%d", AG->p.x, AG->p.y);
    wenv_free(&v);
}

static void morytania(void) {
    WenvVec v;
    fresh(&v);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].endstate);
    int ok = go(3405, 3506, 0, 1);
    ok &= LOC_OP(loc_near(1579, 3405, 3507, 0), trigger_op(OSRS_QT_OPLOC, 1579, 0));
    UNTIL(AG->p.y > 9000, 10);
    report("Paterdomus trapdoor", ok && AG->p.y > 9000, "walked from Lumbridge, down the trapdoor to %d,%d", AG->p.x, AG->p.y);
    ok &= go(3405, 9896, 0, 1);
    ok &= LOC_OP(loc_near(3444, 3405, 9895, 0), trigger_op(OSRS_QT_OPLOC, 3444, 0));
    ok &= go(3431, 9897, 0, 1);
    ok &= LOC_OP(loc_near(3445, 3431, 9897, 0), trigger_op(OSRS_QT_OPLOC, 3445, 0));
    uint32_t drezel = spawn_near(9636, 3436, 9897, 0);
    ok &= go(W->npcs[drezel].x, W->npcs[drezel].y, 0, 3);
    ok &= NPC_OP(drezel, 1);
    uint32_t warned = osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress);
    ok &= go(3440, 9887, 0, 1);
    ok &= LOC_OP(loc_near(3443, 3440, 9886, 0), trigger_op(OSRS_QT_OPLOC, 3443, 0));
    UNTIL(AG->p.y < 9000, 10);
    report("holy barrier", ok && warned == 61 && AG->p.x == 3423 && AG->p.y == 3485, "the mausoleum gates, Drezel's warning (progress %u), through the barrier to %d,%d",
           warned, AG->p.x, AG->p.y);
    ok &= go(3494, 3486, 0, 3);
    report("Canifis", ok, "walked into Canifis at %d,%d, %u ticks in all", AG->p.x, AG->p.y, W->tick);
    wenv_free(&v);
}

static int at(int x, int y, int plane) { return AG->plane == plane && AG->p.x == x && AG->p.y == y; }

static uint32_t xp_of(OsrsSkill s) { return AG->p.xp_tenths[s]; }

/** Clicks class c (an obstacle op the agent stands next to) and waits n ticks: no route, so a refused op leaves the agent where it is. */
static void click_wait(int c, int n) {
    act[WHEAD_PRIMARY] = c;
    tick();
    ticks(n);
}

static void wilderness_gwd(void) {
    WenvVec v;
    fresh(&v);
    nv_wilderness = 1;
    CHECK(osrs_obj_inv_add(&AG->inv, obj_named("shark"), 8), "carry food for the return through both camps");
    retaliate(0);
    int ok = LOC_OP(loc_near(26766, 3016, 3738, 0), trigger_op(OSRS_QT_OPLOC, 26766, 0));
    UNTIL(AG->plane == 3, 20);
    report("Wilderness GWD cave", ok && at(3065, 10159, 3), "across the ditch from Lumbridge, Enter: the entry cave at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
    uint32_t boulder = spawn_near(6621, 3053, 10165, 3);
    int move = trigger_op(OSRS_QT_OPNPC, 6621, 0);
    ok &= go(3055, 10165, 3, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_STRENGTH, 59);
    click_wait(npc_class(boulder, move), 3);
    int blocked = at(3055, 10165, 3);
    world_skill_set_level(&AG->p, OSRS_SKILL_STRENGTH, 99);
    uint32_t sxp = xp_of(OSRS_SKILL_STRENGTH);
    click_wait(npc_class(boulder, move), 3);
    int west = at(3052, 10165, 3) && xp_of(OSRS_SKILL_STRENGTH) - sxp == 55;
    click_wait(npc_class(boulder, move), 3);
    report("GWD boulder", ok && blocked && west && at(3055, 10165, 3),
           "Move refused at 59 Strength, at 99 into the west hallway (+5.5 Strength xp, %d) and back east to %d,%d", west, AG->p.x, AG->p.y);
    WorldLoc wall = loc_near(26768, 3066, 10148, 3);
    ok &= go(3066, 10149, 3, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 59);
    click_wait(loc_class(wall, 1), 3);
    int held_back = at(3066, 10149, 3);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 99);
    uint32_t xp0 = xp_of(OSRS_SKILL_AGILITY);
    click_wait(loc_class(wall, 1), 3);
    report("GWD jutting wall", ok && held_back && at(3066, 10147, 3) && xp_of(OSRS_SKILL_AGILITY) - xp0 == 55,
           "Pass refused at 59 Agility, at 99 into the south hallway (%d,%d), +%.1f Agility xp", AG->p.x, AG->p.y, (xp_of(OSRS_SKILL_AGILITY) - xp0) / 10.0);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MISSILES;
    ok &= LOC_OP(loc_near(26767, 3066, 10142, 3), 1);
    UNTIL(!AG->plane, 10);
    int bandos = at(3062, 10130, 0);
    ok &= LOC_OP(loc_near(26769, 3035, 10158, 0), 1);
    UNTIL(AG->plane == 3, 10);
    int hallway = at(3050, 10165, 3);
    ok &= LOC_OP(loc_near(26767, 3049, 10165, 3), 1);
    UNTIL(!AG->plane, 10);
    report("GWD camps", ok && bandos && hallway && at(3034, 10158, 0),
           "the south hallway crevice down to the Bandosian camp (%d), a walk to the Armadylean camp, its crevice up to the west hallway (%d) and back down to %d,%d,%d",
           bandos, hallway, AG->p.x, AG->p.y, AG->plane);
    ok &= LOC_OP(loc_near(26769, 3062, 10131, 0), 1);
    UNTIL(AG->plane == 3, 10);
    int up = at(3066, 10143, 3);
    ok &= go(3066, 10147, 3, 0);
    click_wait(loc_class(wall, 1), 3);
    ok &= up && at(3066, 10149, 3);
    ok &= LOC_OP(loc_near(26767, 3065, 10160, 3), 1);
    UNTIL(!AG->plane, 10);
    report("GWD exit", ok && at(3017, 3740, 0), "the Bandosian crevice up, back past the wall, the exit crevice to %d,%d,%d beside the cave", AG->p.x, AG->p.y, AG->plane);
    dv_prayer = -1;
    nv_wilderness = 0;
    wenv_free(&v);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec base = heads_solo();
    drive_setup(W);
    printf("desert\n");
    desert();
    printf("entrana\n");
    entrana();
    printf("morytania\n");
    morytania();
    printf("wilderness gwd\n");
    wilderness_gwd();
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-24s %-5s evidence\n", "leg", "works");
    for (int i = 0; i < n_rows; i++) printf("%-24s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    free(dv_dist);
    wenv_free(&base);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
