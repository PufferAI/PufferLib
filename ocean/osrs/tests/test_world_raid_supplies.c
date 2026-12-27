#include "ocean/osrs/tests/world_heads_fixture.h"

static int drink_class(uint16_t obj) {
    return 1 + inv_action_slot(obj, mask() + WMASK_DRINK + 1, 1);
}

static void drink(uint16_t obj) {
    act[WHEAD_DRINK] = drink_class(obj);
    CHECK(act[WHEAD_DRINK], "Drink available for %u", obj);
    tick();
}

static void test_chambers(void) {
    WenvVec v = heads_solo();
    const uint16_t aid = COX_OBJ_POTION_BASE + COX_LINE_XERICS_AID * 12;
    const uint16_t overload = COX_OBJ_POTION_BASE + COX_LINE_OVERLOAD * 12 + 11;
    osrs_obj_inv_clear(&AG->inv);
    CHECK(w_inv_add(W, AI, aid + 11, 1) && w_inv_add(W, AI, aid, 1) && w_inv_add(W, AI, overload, 1), "carry raid potions");
    AG->p.base[OSRS_SKILL_HITPOINTS] = 99;
    AG->p.current[OSRS_SKILL_HITPOINTS] = 50;
    tick();
    CHECK(!drink_class(aid), "no Chambers drinks outside the raid");
    cox_enter_lobby(W, AI);
    tick();
    CHECK(drink_class(aid) && !drink_class(overload) && held(overload), "Overload alone refused at 50 HP");
    AG->p.current[OSRS_SKILL_HITPOINTS] = 51;
    tick();
    drink(overload);
    CHECK(held(overload - 1) && !drink_class(aid) && W->cox->party[0].overload_until > W->tick, "51 HP starts Overload and spends one dose");
    ticks(12);
    AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
    drink(aid + 11);
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] == 118 && held(aid + 10), "strong Aid overheals");
    ticks(2);
    drink(aid);
    CHECK(held(COX_OBJ_GOURD_EMPTY) && AG->p.current[OSRS_SKILL_HITPOINTS] == 118, "last weak Aid returns a gourd without removing overheal");
    W->cox->party[0].overload_until = W->tick + 1;
    tick();
    CHECK(!W->cox->party[0].overload_until && AG->p.current[OSRS_SKILL_HITPOINTS] == 118, "Overload expiry cannot damage an overhealed player");
    wenv_free(&v);
}

static void test_tombs(void) {
    WenvVec v = heads_solo();
    const OsrsQuestDef* quest = &OSRS_QUEST_DEFS[OSRS_QUEST_BENEATHCURSEDSANDS];
    osrs_quest_var_set(AG->quest, quest->progress, quest->endstate);
    osrs_obj_inv_clear(&AG->inv);
    const uint16_t brew = 6685;
    const uint16_t items[] = {TOA_OBJ_AMBROSIA_1, TOA_OBJ_NECTAR_4, TOA_OBJ_TEARS_4, TOA_OBJ_SILK_2, TOA_OBJ_SCARAB_2, TOA_OBJ_SALTS_2, brew};
    for (size_t i = 0; i < sizeof(items) / sizeof(items[0]); i++) CHECK(w_inv_add(W, AI, items[i], 1), "carry %u", items[i]);
    AG->p.base[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_PRAYER] = 99;
    AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.current[OSRS_SKILL_PRAYER] = 20;
    tick();
    CHECK(!drink_class(TOA_OBJ_NECTAR_4) && !inv_class(TOA_OBJ_SALTS_2, 1), "no supplies before entry");
    toa_enter_lobby(W, AI);
    tick();
    CHECK(drink_class(TOA_OBJ_NECTAR_4) && inv_class(TOA_OBJ_SALTS_2, 1), "entry opens Drink and inventory supplies without an inventory change");
    drink(brew);
    CHECK(!drink_class(TOA_OBJ_NECTAR_4) && !inv_class(TOA_OBJ_SALTS_2, 1), "ordinary potion blocks both supply verbs");
    tick();
    CHECK(!drink_class(TOA_OBJ_NECTAR_4) && held(TOA_OBJ_NECTAR_4), "second tick still blocked");
    tick();
    drink(TOA_OBJ_NECTAR_4);
    CHECK(held(TOA_OBJ_NECTAR_3) && AG->p.current[OSRS_SKILL_HITPOINTS] == 52 && !drink_class(6687), "Nectar heals, spends one dose and blocks brew");
    ticks(2);
    drink(TOA_OBJ_AMBROSIA_1);
    CHECK(!held(TOA_OBJ_AMBROSIA_1) && AG->p.current[OSRS_SKILL_HITPOINTS] == 125 && AG->p.current[OSRS_SKILL_PRAYER] == 118, "Ambrosia boosts both stats");
    ticks(2);
    drink(TOA_OBJ_NECTAR_3);
    ticks(2);
    drink(TOA_OBJ_TEARS_4);
    CHECK(held(TOA_OBJ_NECTAR_2) && held(TOA_OBJ_TEARS_3) && AG->p.current[OSRS_SKILL_HITPOINTS] == 125 && AG->p.current[OSRS_SKILL_PRAYER] == 118,
          "weaker doses cannot remove Ambrosia boosts");
    ticks(2);
    CHECK(inv_click(TOA_OBJ_SILK_2, 1) && held(TOA_OBJ_SILK_1) && !drink_class(TOA_OBJ_TEARS_3), "silk uses INV and starts the potion clock");
    ticks(2);
    CHECK(inv_click(TOA_OBJ_SCARAB_2, 1) && held(TOA_OBJ_SCARAB_1), "scarab uses INV");
    ticks(5);
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] == 125 && AG->p.current[OSRS_SKILL_PRAYER] == 118, "timed restores preserve boosts");
    AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.current[OSRS_SKILL_PRAYER] = 20;
    ticks(5);
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] == 25 && AG->p.current[OSRS_SKILL_PRAYER] == 27, "timed restores still heal drained stats");
    wenv_free(&v);
}

int main(void) {
    test_chambers();
    test_tombs();
    CHECK(!illegal, "only legal actions submitted");
    printf("raid supplies: %d checks, %d failures\n", checks, fails);
    return fails != 0;
}
