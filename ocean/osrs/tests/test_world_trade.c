/* Two-screen trade (wiki Trading): any offer change clears both accepts, both accepts move screen 1 to screen 2 only with room on both
 * sides (Alter TradeSession "You don't have enough inventory space"), both accepts on screen 2 complete, decline closes. */

#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/world/world_trade.h"

static uint16_t obj_named(const char* gameval) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (strcmp(osrs_obj_gameval_name((uint16_t)id), gameval) == 0) return (uint16_t)id;
    fprintf(stderr, "no obj %s\n", gameval);
    abort();
}

static void inv_fill(OsrsObjInventory* inv, uint32_t used, uint16_t obj) {
    osrs_obj_inv_clear(inv);
    if (!osrs_obj_inv_add(inv, obj, used)) abort();
}

int main(void) {
    uint16_t coins = obj_named("coins"), lobster = obj_named("lobster"), axe = obj_named("steel_axe");
    OsrsObjInventory a = {0}, b = {0};
    inv_fill(&a, 10, axe);
    inv_fill(&b, 10, axe);
    WtSession t;
    wt_open(&t);
    wt_offer(&t, 0, lobster, 3);
    wt_offer(&t, 1, coins, 500);
    wt_offer(&t, 1, coins, 250);
    CHECK("non-stackables take one stack each, coins merge", t.n[0] == 3 && t.n[1] == 1 && t.offer[1][0].qty == 750);
    CHECK("first accept waits", wt_accept(&t, 0, &a, &b) == WT_WAIT);
    wt_offer(&t, 1, coins, 1);
    CHECK("an offer change clears both accepts", t.accepted == 0);
    wt_accept(&t, 0, &a, &b);
    CHECK("removing an item clears both accepts", wt_remove(&t, 0, 2, 1) == 1 && t.accepted == 0 && t.n[0] == 2);
    wt_accept(&t, 1, &a, &b);
    CHECK("both accepts on screen 1 open screen 2", wt_accept(&t, 0, &a, &b) == WT_TO_SCREEN2 && t.stage == WT_SCREEN2);
    CHECK("screen 2 needs both accepts again", wt_accept(&t, 1, &a, &b) == WT_WAIT);
    CHECK("both accepts on screen 2 complete", wt_accept(&t, 0, &a, &b) == WT_COMPLETE && t.stage == WT_CLOSED);

    inv_fill(&a, 27, axe);
    wt_open(&t);
    wt_offer(&t, 1, lobster, 2);
    wt_accept(&t, 0, &a, &b);
    CHECK("no room for two lobsters with one free slot", wt_accept(&t, 1, &a, &b) == WT_NO_SPACE && t.stage == WT_SCREEN1);
    wt_remove(&t, 1, 0, 1);
    wt_accept(&t, 0, &a, &b);
    CHECK("one lobster fits", wt_accept(&t, 1, &a, &b) == WT_TO_SCREEN2);
    wt_decline(&t);
    CHECK("decline closes the trade", t.stage == WT_CLOSED);

    inv_fill(&a, 28, axe);
    a.obj[5] = coins, a.count[5] = 100;
    wt_open(&t);
    wt_offer(&t, 1, coins, 1000);
    wt_accept(&t, 0, &a, &b);
    CHECK("coins merge into a held stack with no free slot", wt_accept(&t, 1, &a, &b) == WT_TO_SCREEN2);
    wt_decline(&t);
    a.count[5] = OSRS_OBJ_STACK_LIMIT - 10;
    wt_open(&t);
    wt_offer(&t, 1, coins, 11);
    wt_accept(&t, 0, &a, &b);
    CHECK("a merge past 2147483647 does not fit", wt_accept(&t, 1, &a, &b) == WT_NO_SPACE);
    CHECK("failed acceptance keeps the offer but clears both accepts", !t.accepted && t.offer[1][0].qty == 11);
    CHECK("taking back one coin leaves an exact-fit offer", wt_remove(&t, 1, 0, 1) == 1 && t.n[1] == 1 && t.offer[1][0].qty == 10);
    CHECK("an exact fit still needs both accepts", wt_accept(&t, 1, &a, &b) == WT_WAIT &&
          wt_accept(&t, 0, &a, &b) == WT_TO_SCREEN2);
    a.count[5]++;
    CHECK("final acceptance rechecks the receiving stack before closing",
          wt_accept(&t, 0, &a, &b) == WT_WAIT && wt_accept(&t, 1, &a, &b) == WT_NO_SPACE &&
          t.stage == WT_SCREEN2 && !t.accepted && t.offer[1][0].qty == 10);
    printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_failed ? 1 : 0;
}
