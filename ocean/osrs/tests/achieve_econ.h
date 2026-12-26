/* Achievability goals: bank, shops, GE, player trade, money. Included by test_world_achieve.c after world_drive.h. */

static int goal_bank(void) {
    uint16_t dagger = obj_named("bronze_dagger");
    DV_TRY(bank_deposit(dagger, WE_AMT_ALL));
    DV_TRY(bank_withdraw(COINS, WE_AMT_ALL));
    close_modal();
    return banked(dagger) == 1 && coins() >= 25 ? 1 : dv_fail("bank: dagger banked %u, coins held %u", banked(dagger), coins());
}

static int goal_shop_sell(void) {
    uint32_t before = coins();
    DV_TRY(shop_sell(obj_named("bronze_sword"), 1));
    return coins() > before ? 1 : dv_fail("sold for nothing");
}

static int goal_shop_buy(void) {
    DV_TRY(bank_withdraw(COINS, WE_AMT_ALL));
    close_modal();
    DV_TRY(shop_buy(obj_named("hammer"), 1));
    return 1;
}

static int ge_submit(uint16_t obj, uint32_t n, int sell, uint32_t price) {
    return ge_prepare(obj, n, sell, price) && ge_confirm();
}

static int goal_ge_sell(void) {
    uint16_t air = obj_named("airrune");
    uint32_t qty = held(air);
    drive(1);
    DV_TRY(earn_ge(5, qty));
    DV_TRY(ge_prepare(air, qty, 0, 5));
    uint32_t runes = held(air), buyer = coins();
    DV_TRY(ge_confirm());
    drive(0);
    DV_TRY(ge_prepare(air, 0, 1, 1));
    if (held(air) != qty) return dv_fail("GE seller arrived with %u of %u air runes", held(air), qty);
    uint32_t seller = coins();
    DV_TRY(ge_confirm());
    DV_TRY(ge_collect(10, 0));
    if (coins() != seller + 5 * qty || held(air)) return dv_fail("GE sale: air runes %u -> %u, coins %u -> %u", qty, held(air), seller, coins());
    close_modal();
    drive(1);
    DV_TRY(ge_collect(10, 0));
    if (held(air) != runes + qty || coins() != buyer - 5 * qty)
        return dv_fail("GE buyer: air runes %u -> %u, coins %u -> %u", runes, held(air), buyer, coins());
    drive(0);
    return 1;
}

static int goal_ge_buy(void) {
    uint16_t feather = obj_named("feather");
    drive(1);
    DV_TRY(earn(25));
    DV_TRY(shop_buy(feather, 5));
    uint32_t seller = coins(), stock = held(feather);
    DV_TRY(ge_submit(feather, 5, 1, 5));
    drive(0);
    DV_TRY(earn(100));
    DV_TRY(open_ge());
    uint32_t buyer = coins(), before = held(feather);
    DV_TRY(ge_submit(feather, 5, 0, 10));
    DV_TRY(ge_collect(10, 0));
    close_modal();
    if (held(feather) != before + 5 || coins() != buyer - 25)
        return dv_fail("GE buy: feathers %u -> %u, coins %u -> %u", before, held(feather), buyer, coins());
    drive(1);
    DV_TRY(ge_collect(10, 0));
    if (coins() != seller + 25 || held(feather) != stock - 5) return dv_fail("GE seller did not exchange 5 feathers for 25 coins");
    drive(0);
    return 1;
}

/** Agent 0 offers its bronze dagger to agent 1, both accept both screens. */
static int goal_trade(void) {
    uint16_t dagger = obj_named("bronze_dagger");
    for (int side = 0; side < 2; side++) {
        drive(side);
        int c = 0;
        for (int k = 0; k < OA->n_player && !c; k++)
            if (OA->player[k] == 1 - side && mask()[WMASK_PRIMARY + WACT_PLAYER + k * WOBS_PLAYER_OPS + 1]) c = WACT_PLAYER + k * WOBS_PLAYER_OPS + 1;
        if (!c) return dv_fail("agent %d: no Trade-with class", side);
        click(c);
        drive(1 - side);
        ticks(3);
    }
    drive(0);
    UNTIL(AG->modal == WORLD_MODAL_TRADE, 20);
    if (AG->modal != WORLD_MODAL_TRADE || W->agents[1].modal != WORLD_MODAL_TRADE) return dv_fail("trade never opened (modals %u %u)", AG->modal, W->agents[1].modal);
    int s = inv_slot(dagger);
    if (s < 0 || !mask()[WMASK_IFACE + WIF_INV + s]) return dv_fail("dagger offer masked");
    act[WHEAD_IFACE] = WIF_INV + s, act[WHEAD_COUNT] = WE_AMT_1 + 1;
    tick();
    for (int screen = 0; screen < 2; screen++)
        for (int side = 0; side < 2; side++) {
            drive(side);
            if (!mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_ACCEPT]) return dv_fail("agent %d accept masked on screen %d", side, screen + 1);
            act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_TRADE_ACCEPT;
            tick();
        }
    drive(0);
    ticks(2);
    return !held(dagger) && osrs_obj_inv_count(&W->agents[1].inv, dagger) == 2 ? 1 : dv_fail("trade did not swap the dagger");
}

static int goal_earn_200(void) { return earn(200); }

static const Goal ACHIEVE_ECON[] = {
    {"bank deposit and withdraw", goal_bank, 3000, 1, NULL},
    {"shop sell", goal_shop_sell, 3000, 1, NULL},
    {"shop buy (hammer)", goal_shop_buy, 4000, 1, NULL},
    {"GE sell (air runes)", goal_ge_sell, 8000, 2, NULL},
    {"GE buy (feathers)", goal_ge_buy, 10000, 2, NULL},
    {"player trade", goal_trade, 500, 2, NULL},
    {"earn 200 coins (pickpocket)", goal_earn_200, 20000, 1, NULL},
};
