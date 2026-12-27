#include "ocean/osrs/tests/world_heads_fixture.h"

static const uint8_t EMPTY[8] = {0};

static void test_production(void) {
    uint16_t knife = obj_named("knife"), logs = obj_named("logs"), shaft = obj_named("arrow_shaft");
    const uint8_t* job = obs() + WOBS_JOB_AT;
    world_skill_set_level(&AG->p, OSRS_SKILL_FLETCHING, 10);
    CHECK(osrs_obj_inv_add(&AG->inv, knife, 1) && osrs_obj_inv_add(&AG->inv, logs, 4), "fletching inputs fit");
    tick();
    CHECK(use_on_item(knife, logs), "knife on logs opens Make-X");
    int k = window_slot(shaft);
    CHECK(k >= 0 && AG->modal == WORLD_MODAL_MAKE, "arrow shafts offered");
    if (k < 0 || AG->modal != WORLD_MODAL_MAKE) return;
    int row = W->skill->agents[0].menu[k];
    CHECK(make(shaft, WE_AMT_ALL), "queue all four logs");
    CHECK(job[0] == 255 && job[1] == (OSRS_SKILL_FLETCHING + 1) * (255 / OSRS_SKILL_COUNT) &&
              job[2] + 256 * job[3] == shaft + 1 && job[4] == wobs_log8(4),
          "Make-All resolves the zero count to actions covered by inputs, not number of output shafts");
    UNTIL(held(logs) < 4, 10);
    uint32_t cycle = wsk_job_cycle(&SKILL_ROWS[row]);
    CHECK(held(logs) == 3 && job[4] == wobs_log8(3) && job[5] == cycle * 32 && !job[6] && job[7] == wobs_log8(3 * cycle),
          "first completion updates the count and rearms a full cycle");
    tick();
    CHECK(job[4] == wobs_log8(3) && job[5] == (cycle - 1) * 32 && job[6] > 0 && job[7] == wobs_log8(3 * cycle - 1),
          "countdown and progress advance without an inventory revision");
    UNTIL(!held(logs), 30);
    CHECK(held(shaft) && !obs()[WOBS_EXT_SKILL_JOB] && !memcmp(job, EMPTY, 8), "job cleared on final output");

    CHECK(osrs_obj_inv_add(&AG->inv, logs, 8), "fresh logs fit");
    tick();
    CHECK(use_on_item(knife, logs) && make(shaft, WE_AMT_5), "queue five actions through the quantity head");
    CHECK(job[0] == 128 && job[4] == wobs_log8(5), "finite job shows requested actions, not all available logs");
    UNTIL(held(logs) == 3, 30);
    CHECK(held(logs) == 3 && !memcmp(job, EMPTY, 8), "finite job clears with inputs left over");
    uint32_t before = held(shaft);
    CHECK(use_on_item(knife, logs) && make(shaft, WE_AMT_1), "select Make-1 with three logs left");
    ticks(12);
    CHECK(held(logs) == 2 && held(shaft) == before + 15 && !memcmp(job, EMPTY, 8), "Make-1 stops after one batch of shafts");
    osrs_obj_inv_clear(&AG->inv);
}

static void test_gear(void) {
    const uint8_t* gear = obs() + WOBS_GEAR_AT;
    uint16_t sword = obj_named("rune_scimitar"), plate = obj_named("iron_platebody");
    world_skill_set_level(&AG->p, OSRS_SKILL_ATTACK, 1);
    CHECK(osrs_obj_inv_add(&AG->inv, sword, 1) && osrs_obj_inv_add(&AG->inv, plate, 1), "equipment fits");
    tick();
    CHECK(!gear[0] && !gear[1] && !gear[2] && gear[3] == 128, "level-gated weapon is not a usable alternative; armour is");
    world_skill_set_level(&AG->p, OSRS_SKILL_ATTACK, 40);
    tick();
    CHECK(gear[2] == 85, "base level alone unlocks the held melee weapon");
    CHECK(equip(plate) && equip(sword), "wear armour and wield weapon");
    CHECK(gear[0] == 85 && gear[1] == 255 && !gear[2] && gear[3] == 255, "worn melee weapon and armour replace inventory cues");
    osrs_obj_worn_clear(&AG->worn);
    tick();
    CHECK(!memcmp(gear, EMPTY, 8), "removing equipment clears the entire empty kit");
}

static void test_ammunition(void) {
    const uint8_t* gear = obs() + WOBS_GEAR_AT;
    uint16_t bow = obj_named("shortbow"), arrow = obj_named("bronze_arrow");
    CHECK(osrs_obj_inv_add(&AG->inv, bow, 1) && osrs_obj_inv_add(&AG->inv, obj_named("bolt"), 7) &&
              osrs_obj_inv_add(&AG->inv, obj_named("rune_arrow"), 9), "bow and incompatible ammunition fit");
    tick();
    CHECK(gear[2] == 170 && !gear[5], "neither bolts nor high-tier arrows supply the held shortbow");
    take_all(bow);
    CHECK(osrs_obj_inv_add(&AG->inv, obj_named("bronze_sword"), 1) && osrs_obj_inv_add(&AG->inv, bow, 1) &&
              osrs_obj_inv_add(&AG->inv, arrow, 1), "carry a melee weapon ahead of the bow and a single compatible arrow");
    tick();
    CHECK(gear[2] == 85 && gear[5] == wobs_log8(1), "an earlier melee weapon does not hide ammunition for the held bow");
    CHECK(equip(bow), "wield shortbow");
    CHECK(gear[0] == 170 && !gear[1] && !gear[4] && gear[5] == wobs_log8(1), "an arrow in the bag does not supply an attack");
    CHECK(equip(arrow), "equip the last arrow");
    CHECK(gear[1] == 255 && gear[4] == wobs_log8(1) && !gear[5], "arrow moves into the quiver and enables attacks");
    if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != bow || AG->worn.obj[OSRS_WEARPOS_QUIVER] != arrow) return;
    world_ranged_spend(W, 0, world_ranged_weapon(AG));
    tick();
    CHECK(!gear[1] && !gear[4] && !gear[5], "last shot invalidates loaded count and readiness without changing inventory");
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
}

static void test_charges_and_spells(void) {
    const uint8_t* gear = obs() + WOBS_GEAR_AT;
    uint16_t dart = obj_named("bronze_dart");
    world_skill_set_level(&AG->p, OSRS_SKILL_RANGED, 99);
    CHECK(osrs_obj_inv_add(&AG->inv, obj_named("bronze_sword"), 1) &&
              osrs_obj_inv_put(&AG->inv, WORLD_BLOWPIPE_OBJ, world_bp_vars(world_bp_dart_type(dart), 5, 1)) >= 0 &&
              osrs_obj_inv_add(&AG->inv, dart, 3), "carry a sword before a loaded blowpipe and spare darts");
    tick();
    CHECK(gear[2] == 85 && gear[4] == wobs_log8(1) && gear[5] == wobs_log8(3),
          "a carried blowpipe reads the ranged slot's scales, not the first weapon's charges");
    CHECK(equip(WORLD_BLOWPIPE_OBJ), "wear loaded blowpipe");
    CHECK(gear[1] == 255 && gear[4] == wobs_log8(1) && gear[5] == wobs_log8(3), "blowpipe supply is limited by scales");
    AG->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = world_bp_vars(world_bp_dart_type(dart), 5, 0);
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    tick();
    CHECK(!gear[1] && !gear[4], "losing the final scale disables attacks without changing weapon identity");

    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    uint16_t staff = obj_named("staff_of_air"), mind = obj_named("mindrune");
    CHECK(osrs_obj_inv_add(&AG->inv, staff, 1) && osrs_obj_inv_add(&AG->inv, mind, 1) && equip(staff), "equip an air staff");
    act[WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
    tick();
    for (int k = 0; k < WOBS_SPELLS; k++) {
        uint16_t row = SKILL_BOOKS[SKILL_BOOK_STANDARD][k];
        if (row != SKILL_NONE16 && SKILL_ROWS[row].level == 1 && SKILL_SPELL[SKILL_ROWS[row].aux].type == SKILL_SPELL_COMBAT)
            act[WHEAD_SPELL] = 1 + k;
    }
    tick();
    CHECK(obs()[WOBS_SIDE_AUTOCAST] && gear[0] == 255 && gear[1] == 255, "Wind Strike is supplied by the staff and mind rune");
    take_all(mind);
    tick();
    CHECK(!gear[1], "the staff alone cannot supply the autocast");
    AG->c.autocast = WORLD_CAST_MANUAL;
    tick();
    CHECK(gear[1] == 255, "switching to a staff strike restores readiness without changing gear");
    osrs_obj_worn_clear(&AG->worn);
}

static void test_healing(void) {
    const uint8_t* gear = obs() + WOBS_GEAR_AT;
    uint16_t shrimp = obj_named("shrimp");
    CHECK(osrs_obj_inv_add(&AG->inv, shrimp, 2) && osrs_obj_inv_add(&AG->inv, obj_named("raw_shrimp"), 1), "food fits");
    AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
    tick();
    int stock = wobs_log8(2 * world_consumable(shrimp)->heal);
    CHECK(gear[6] == stock && !gear[7], "only cooked food contributes to stock; no eat at full HP");
    AG->p.current[OSRS_SKILL_HITPOINTS] = 2;
    tick();
    CHECK(gear[6] == stock && gear[7] == 255, "injury opens healing without an inventory change");
    act[WHEAD_EAT] = 1 + inv_slot(shrimp);
    tick();
    CHECK(held(shrimp) == 1 && gear[6] == wobs_log8(world_consumable(shrimp)->heal) && !gear[7], "cooldown closes the remaining bite");
    UNTIL(AG->p.food_timer == 0, 10);
    CHECK(gear[7] == 255, "healing reopens on the unchanged-inventory cooldown tick");
    take_all(shrimp);
    tick();
    CHECK(!gear[6] && !gear[7], "raw food alone leaves neither healing nor readiness");
}

static void test_on_a_diet(void) {
    const uint8_t* gear = obs() + WOBS_GEAR_AT;
    const OsrsQuestDef* quest = &OSRS_QUEST_DEFS[OSRS_QUEST_BENEATHCURSEDSANDS];
    osrs_quest_var_set(AG->quest, quest->progress, quest->endstate);
    toa_enter_lobby(W, 0);
    osrs_obj_inv_clear(&AG->inv);
    CHECK(osrs_obj_inv_add(&AG->inv, 315, 1) && osrs_obj_inv_add(&AG->inv, 1993, 1), "carry shrimp and wine");
    AG->p.current[OSRS_SKILL_HITPOINTS] = 2;
    world_toa_configure(W, 0, 0);
    tick();
    CHECK(gear[7] && mask()[WMASK_EAT + 1] && mask()[WMASK_DRINK + 2], "food and wine ready before enabling On a Diet");
    uint8_t stock = gear[6];
    world_toa_configure(W, 400, TOA_INV_BIT(TOA_INV_ON_A_DIET));
    tick();
    CHECK(stock && gear[6] == stock && !gear[7] && !mask()[WMASK_EAT + 1] && !mask()[WMASK_DRINK + 2],
          "On a Diet blocks food and wine without changing healing stock");
    CHECK(osrs_obj_inv_add(&AG->inv, 6685, 1), "carry Saradomin brew");
    tick();
    CHECK(gear[7] && mask()[WMASK_DRINK + 3], "a potion still heals on a diet");
    act[WHEAD_DRINK] = 3;
    tick();
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] > 2 && !gear[7], "brew heals, then the potion clock closes the last legal heal");
    toa_teardown(W);
}

int main(void) {
    const char* over[] = {"env.life_ticks=10000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = &v.envs[0], W = E->world;
    drive(0);
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    test_production();
    test_gear();
    test_ammunition();
    test_charges_and_spells();
    test_healing();
    test_on_a_diet();
    CHECK(!illegal, "no masked actions sent");
    printf("test_world_v17_features: %d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails ? 1 : 0;
}
