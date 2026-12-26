/* Modal action identity and independent IFACE/COUNT legality, including competing inputs in one world tick. */
#include "ocean/osrs/tests/world_env_fixture.h"
#include "ocean/osrs/tests/osrs_test_check.h"

enum { IRON_ORE = 440, COAL_ORE = 453, LOBSTER = 379 };

static void step(Env* e) {
    puf_step(e);
    for (int a = 0; a < e->num_agents; a++) memset(e->agents[a].actions, 0, WHEAD_N * sizeof(float));
}

static int buy_button(const Agent* a, uint16_t obj) {
    for (int k = 0; k < WOBS_WIN; k++) {
        const uint8_t* r = a->observations + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
        if (r[0] + 256 * r[1] == obj + 1 && a->action_mask[WMASK_IFACE + WIF_WIN + k]) return WIF_WIN + k;
    }
    world_abort("missing buyable shop item");
    return 0;
}

static uint16_t open_shop(Env* e) {
    World* w = e->world;
    ws_world_reset(&e->econ.shops);
    uint16_t shop = 0;
    while (shop < WS_SHOP_COUNT && strcmp(WS_SHOP_NAMES[shop], "Lumbridge General Store")) shop++;
    if (shop == WS_SHOP_COUNT || ws_row_of(shop, IRON_ORE) != WS_NIL || ws_row_of(shop, COAL_ORE) != WS_NIL)
        world_abort("need a general store with iron and coal off the stock list");
    for (int a = 0; a < 2; a++) {
        e->econ.agents[a].shop = shop;
        w_open_modal(w, a, WORLD_MODAL_SHOP);
        world_set_add(&e->econ.shop_open, a);
        osrs_obj_inv_clear(&w->agents[a].inv);
    }
    return shop;
}

static void test_buy_identity(Env* e) {
    World* w = e->world;
    WsWorld* shops = &e->econ.shops;
    uint16_t shop = open_shop(e);
    w->next_pid_shuffle = w->tick + 3;
    w->pid_order[0] = 0, w->pid_order[1] = 1;
    OsrsObjInventory* seller = &w->agents[0].inv;
    OsrsObjInventory* buyer = &w->agents[1].inv;
    if (!osrs_obj_inv_add(seller, COAL_ORE, 1) || !osrs_obj_inv_add(seller, WE_OBJ_COINS, 1000) ||
        !osrs_obj_inv_add(buyer, WE_OBJ_COINS, 1000) || !ws_sell(shops, shop, IRON_ORE, 1, w->tick).units)
        world_abort("could not seed competing shop actions");
    world_env_observe(e, 0);
    world_env_observe(e, 1);
    e->agents[0].actions[WHEAD_IFACE] = WIF_INV;
    e->agents[1].actions[WHEAD_IFACE] = buy_button(&e->agents[1], IRON_ORE);
    step(e);
    uint32_t price = ws_extra_buy_price(&WS_SHOPS[shop], osrs_obj_value(IRON_ORE), 1);
    CHECK("a preceding coal sale cannot redirect an iron purchase", osrs_obj_inv_count(buyer, IRON_ORE) == 1 &&
          !osrs_obj_inv_count(buyer, COAL_ORE) && osrs_obj_inv_count(buyer, WE_OBJ_COINS) == 1000 - price &&
          !osrs_obj_inv_count(seller, COAL_ORE) && !ws_find(shops, shop, IRON_ORE));

    /* Both buyers clicked the last coal. Another line appears even before decode. */
    for (int a = 0; a < 2; a++) e->agents[a].actions[WHEAD_IFACE] = buy_button(&e->agents[a], COAL_ORE);
    if (!ws_sell(shops, shop, LOBSTER, 1, w->tick).units) world_abort("could not insert another shop line");
    step(e);
    CHECK("first buyer gets observed coal; stale second purchase does not charge or substitute", osrs_obj_inv_count(seller, COAL_ORE) == 1 &&
          !osrs_obj_inv_count(buyer, COAL_ORE) && !osrs_obj_inv_count(buyer, LOBSTER) && osrs_obj_inv_count(buyer, WE_OBJ_COINS) == 1000 - price &&
          e->econ.agents[1].message == WE_MSG_SHOP_EMPTY && ws_find(shops, shop, LOBSTER));
}

static void test_shop_expiry(Env* e) {
    World* w = e->world;
    WsWorld* shops = &e->econ.shops;
    uint16_t shop = open_shop(e);
    OsrsObjInventory* inv = &w->agents[0].inv;
    const uint8_t* mask = e->agents[0].action_mask;
    w->tick = WS_NON_STOCK_DECAY_TICKS - 1;
    if (!osrs_obj_inv_add(inv, IRON_ORE, 1) || !ws_sell(shops, shop, COAL_ORE, 1, w->tick).units ||
        ws_sell(shops, shop, LOBSTER, 2, w->tick).units != 2) world_abort("could not seed shop expiry");
    uint32_t held = WS_SHOPS[shop].n_rows + 2;
    for (uint16_t obj = 0; obj < OSRS_OBJ_COUNT && held < WS_INV_SIZE; obj++) {
        if (OSRS_OBJ_FORM[obj] != OSRS_OBJ_FORM_NORMAL || !osrs_obj_has(obj, OSRS_OBJ_TRADEABLE) ||
            we_cash_obj(obj) || obj == IRON_ORE || obj == COAL_ORE || obj == LOBSTER || ws_row_of(shop, obj) != WS_NIL) continue;
        if (ws_sell(shops, shop, obj, 2, w->tick).units != 2) world_abort("could not fill general store");
        held++;
    }
    world_env_observe(e, 0);
    CHECK("full shop refuses a new line before decay", held == WS_INV_SIZE && !mask[WMASK_IFACE + WIF_INV] &&
          !ws_quote_sale(shops, shop, IRON_ORE, w->tick, NULL));

    w->tick++;
    uint64_t before = world_econ_hash(&e->econ);
    uint16_t free_head = shops->free_head;
    WsView preview[WE_SHOP_LINES], settled[WE_SHOP_LINES];
    uint32_t n = ws_lines_at(shops, shop, w->tick, preview, WE_SHOP_LINES);
    uint32_t price, lobster_price;
    if (!ws_quote_sale(shops, shop, IRON_ORE, w->tick, &price)) world_abort("expired coal did not free a slot");
    if (!ws_quote_sale(shops, shop, LOBSTER, w->tick, &lobster_price)) world_abort("shop refused a surviving line");
    world_env_observe(e, 0);
    CHECK("decay opens the sell action without settling the shop", n == WS_INV_SIZE - 1 && mask[WMASK_IFACE + WIF_INV] &&
          before == world_econ_hash(&e->econ) && free_head == shops->free_head);
    uint32_t m = ws_view(shops, shop, w->tick, settled, WE_SHOP_LINES);
    int same = n == m;
    for (uint32_t i = 0; same && i < n; i++)
        same = preview[i].obj == settled[i].obj && preview[i].count == settled[i].count &&
               preview[i].buy_price == settled[i].buy_price && preview[i].sell_price == settled[i].sell_price;
    CHECK("settlement drops only coal and preserves projected order, counts and prices", same && !ws_find(shops, shop, COAL_ORE));
    WeButton sale = {WE_SHOP_SELL, 0, WE_AMT_1};
    world_econ_modal(&e->econ, w, 0, &sale);
    CHECK("the projected sale fills the freed slot at the quoted price", !osrs_obj_inv_count(inv, IRON_ORE) &&
          osrs_obj_inv_count(inv, WE_OBJ_COINS) == price && ws_find(shops, shop, IRON_ORE));
    WsDeal resale = ws_sell(shops, shop, LOBSTER, 1, w->tick);
    CHECK("the surviving line pays its post-decay quote", resale.units == 1 && resale.coins == lobster_price);
}

static void test_full_sale(Env* e) {
    World* w = e->world;
    OsrsObjInventory* inv = &w->agents[0].inv;
    const uint8_t* m = e->agents[0].action_mask;
    uint16_t notes = osrs_obj_cert_link(IRON_ORE);
    open_shop(e);
    if (!osrs_obj_inv_add(inv, notes, 51)) world_abort("could not add ore notes");
    for (int i = 1; i < WOBS_INV; i++)
        if (osrs_obj_inv_put(inv, WORLD_BLOWPIPE_OBJ, world_bp_vars(0, 0, i)) < 0) world_abort("could not fill inventory");
    world_env_observe(e, 0);
    CHECK("no batch can clear 51 notes without a currency slot", !m[WMASK_IFACE + WIF_INV] && !m[WMASK_COUNT + WE_AMT_50 + 1]);
    osrs_obj_inv_del(inv, notes, 45);
    world_env_observe(e, 0);
    CHECK("full-stack sale remains reachable, partial batch does not", m[WMASK_IFACE + WIF_INV] && !m[WMASK_COUNT + WE_AMT_5 + 1] &&
          m[WMASK_COUNT + WE_AMT_10 + 1]);
    WeButton partial = {WE_SHOP_SELL, 0, WE_AMT_5};
    world_econ_modal(&e->econ, w, 0, &partial);
    CHECK("raw partial sale leaves stock and inventory unchanged", e->econ.agents[0].message == WE_MSG_INV_FULL &&
          osrs_obj_inv_count(inv, notes) == 6 && !ws_find(&e->econ.shops, e->econ.agents[0].shop, IRON_ORE));
    e->agents[0].actions[WHEAD_IFACE] = WIF_INV;
    e->agents[0].actions[WHEAD_COUNT] = WE_AMT_10 + 1;
    step(e);
    CHECK("selling the whole stack pays into the vacated slot", !osrs_obj_inv_count(inv, notes) && osrs_obj_inv_count(inv, WE_OBJ_COINS) > 0);
    osrs_obj_inv_del(inv, WORLD_BLOWPIPE_OBJ, 1);
    if (!osrs_obj_inv_add(inv, notes, 51)) world_abort("could not restore note stack");
    world_env_observe(e, 0);
    e->agents[0].actions[WHEAD_IFACE] = WIF_INV + 1;
    e->agents[0].actions[WHEAD_COUNT] = WE_AMT_1 + 1;
    step(e);
    CHECK("partial sale with a currency stack works in full inventory", osrs_obj_inv_count(inv, notes) == 50 && !osrs_obj_inv_free_slots(inv));
}

static void test_sale_payout(Env* e) {
    World* w = e->world;
    uint16_t shop = open_shop(e);
    OsrsObjInventory* inv = &w->agents[0].inv;
    const uint8_t* m = e->agents[0].action_mask;
    uint16_t notes = osrs_obj_cert_link(IRON_ORE);
    uint32_t first = ws_extra_sell_price(&WS_SHOPS[shop], osrs_obj_value(IRON_ORE), 0);
    uint32_t total = first;
    for (int i = 1; i < 5; i++) total += ws_extra_sell_price(&WS_SHOPS[shop], osrs_obj_value(IRON_ORE), i);
    if (!osrs_obj_inv_add(inv, notes, 5) || !osrs_obj_inv_add(inv, WE_OBJ_COINS, OSRS_OBJ_STACK_LIMIT - first + 1))
        world_abort("could not seed sale near max cash");
    for (int i = 2; i < WOBS_INV; i++)
        if (osrs_obj_inv_put(inv, WORLD_BLOWPIPE_OBJ, world_bp_vars(0, 0, i)) < 0) world_abort("could not fill inventory");
    world_env_observe(e, 0);
    CHECK("no sale fits when the first payout exceeds max cash", !m[WMASK_IFACE + WIF_INV] && !m[WMASK_COUNT + WE_AMT_1 + 1]);
    we_inv_debit(inv, WE_OBJ_COINS, total - first);
    world_env_observe(e, 0);
    CHECK("only Sell-1 fits one coin short of the batch payout", m[WMASK_IFACE + WIF_INV] && m[WMASK_COUNT + WE_AMT_1 + 1] &&
          !m[WMASK_COUNT + WE_AMT_5 + 1]);
    WeButton sale = {WE_SHOP_SELL, 0, WE_AMT_5};
    world_econ_modal(&e->econ, w, 0, &sale);
    CHECK("rejected sale changes neither inventory nor stock", e->econ.agents[0].message == WE_MSG_INV_FULL &&
          osrs_obj_inv_count(inv, notes) == 5 && osrs_obj_inv_count(inv, WE_OBJ_COINS) == OSRS_OBJ_STACK_LIMIT - total + 1 &&
          !ws_find(&e->econ.shops, shop, IRON_ORE));
    we_inv_debit(inv, WE_OBJ_COINS, 1);
    world_env_observe(e, 0);
    CHECK("exact batch payout fits", m[WMASK_IFACE + WIF_INV] && m[WMASK_COUNT + WE_AMT_5 + 1]);
    e->agents[0].actions[WHEAD_IFACE] = WIF_INV;
    e->agents[0].actions[WHEAD_COUNT] = WE_AMT_5 + 1;
    step(e);
    const WsLive* line = ws_find(&e->econ.shops, shop, IRON_ORE);
    CHECK("five notes sell at successive stock prices up to max cash", !osrs_obj_inv_count(inv, notes) &&
          osrs_obj_inv_count(inv, WE_OBJ_COINS) == OSRS_OBJ_STACK_LIMIT && line && line->count == 5);
}

static void test_bank(Env* e) {
    World* w = e->world;
    WorldBank* bank = &e->econ.banks[0];
    OsrsObjInventory* inv = &w->agents[0].inv;
    const uint8_t* m = e->agents[0].action_mask;
    w_open_modal(w, 0, WORLD_MODAL_BANK);
    wb_clear(bank);
    osrs_obj_inv_clear(inv);
    if (!osrs_obj_inv_add(inv, LOBSTER, WOBS_INV) || wb_put(bank, LOBSTER, 1) != WB_OK || wb_put(bank, IRON_ORE, 1) != WB_OK)
        world_abort("could not seed bank");
    wb_take(bank, 0, 1, 1);
    world_env_observe(e, 0);
    CHECK("full inventory permits releasing a placeholder but not withdrawing iron", m[WMASK_IFACE + WIF_WIN] && !m[WMASK_IFACE + WIF_WIN + 1]);
    uint32_t rev = inv->rev, moves = w->tally[0].bank_moves;
    e->agents[0].actions[WHEAD_IFACE] = WIF_WIN;
    step(e);
    CHECK("releasing shifts the bank without a transfer", bank->used == 1 && bank->obj[0] == IRON_ORE && inv->rev == rev && w->tally[0].bank_moves == moves);
    osrs_obj_inv_clear(inv);
    osrs_obj_worn_clear(&w->agents[0].worn);
    WeButton bulk = {WE_BANK_DEPOSIT_INV, 0, 0};
    world_econ_modal(&e->econ, w, 0, &bulk);
    bulk.op = WE_BANK_DEPOSIT_WORN;
    world_econ_modal(&e->econ, w, 0, &bulk);
    CHECK("empty bulk deposits are not transfers", w->tally[0].bank_moves == moves);
    for (int i = 1; i <= 2; i++)
        if (osrs_obj_inv_put(inv, WORLD_BLOWPIPE_OBJ, world_bp_vars(0, 0, i)) < 0) world_abort("could not add charged items");
    world_env_observe(e, 0);
    CHECK("separate charged items and a singleton cannot supply all-but-one", !m[WMASK_COUNT + 1 + WE_AMT_ALL_BUT_ONE]);
    if (wb_put(bank, WE_OBJ_COINS, 10) != WB_OK || !osrs_obj_inv_add(inv, WE_OBJ_COINS, 1)) world_abort("could not seed cash stacks");
    world_env_observe(e, 0);
    e->agents[0].actions[WHEAD_IFACE] = WIF_INV;
    e->agents[0].actions[WHEAD_COUNT] = WE_AMT_ALL_BUT_ONE + 1;
    step(e);
    CHECK("mixed sources do not turn all-but-one into a charged deposit", inv->obj[0] == WORLD_BLOWPIPE_OBJ && bank->used == 2);
    e->agents[0].actions[WHEAD_IFACE] = WIF_WIN + 1;
    e->agents[0].actions[WHEAD_COUNT] = WE_AMT_ALL_BUT_ONE + 1;
    step(e);
    CHECK("withdrawal into a held stack counts exactly once", bank->coins_count == 1 && osrs_obj_inv_count(inv, WE_OBJ_COINS) == 10 && w->tally[0].bank_moves == moves + 1);
}

static void test_trade(Env* e) {
    World* w = e->world;
    WorldEcon* econ = &e->econ;
    const uint8_t* m = e->agents[0].action_mask;
    int trade = WMASK_PRIMARY + WACT_PLAYER + 1;
    for (int a = 0; a < 2; a++) {
        w_close_modal(w, a);
        osrs_obj_inv_clear(&w->agents[a].inv);
        world_agent_place(w, a, 3222 + a, 3218, 0);
    }
    w_open_modal(w, 1, WORLD_MODAL_BANK);
    wobs_index(w, e->obs);
    world_env_observe(e, 0);
    we_trade_with(econ, w, 0, 1);
    CHECK("busy partner refuses requests", !m[trade] && !world_set_has(&econ->agents[1].trade_requests, 0) && econ->agents[0].message == WE_MSG_BUSY);
    w_close_modal(w, 1);
    w->agents[1].delay_state = WORLD_DELAY_ACTIVE;
    wobs_index(w, e->obs);
    world_env_observe(e, 0);
    CHECK("delayed partner is unavailable", !m[trade]);
    w->agents[1].delay_state = WORLD_DELAY_NONE;
    wobs_index(w, e->obs);
    world_env_observe(e, 0);
    CHECK("idle partner is available", m[trade]);
    we_trade_with(econ, w, 0, 1);
    world_env_observe(e, 0);
    world_env_observe(e, 1);
    we_trade_with(econ, w, 0, 1);
    CHECK("only the recipient can answer the pending request", !m[trade] && e->agents[1].action_mask[trade] && econ->agents[0].message == WE_MSG_BUSY);
    we_trade_with(econ, w, 1, 0);
    world_env_observe(e, 0);
    CHECK("empty trade has no quantity actions", w->agents[0].modal == WORLD_MODAL_TRADE && !m[WMASK_COUNT + 1]);
    if (!osrs_obj_inv_add(&w->agents[0].inv, IRON_ORE, 2)) world_abort("could not seed trade");
    world_env_observe(e, 0);
    e->agents[0].actions[WHEAD_IFACE] = WIF_INV;
    e->agents[0].actions[WHEAD_COUNT] = WE_AMT_ALL_BUT_ONE + 1;
    step(e);
    CHECK("two loose ore can offer all-but-one, singleton offer and inventory cannot", we_session(econ, 0)->n[0] == 1 &&
          osrs_obj_inv_count(&w->agents[0].inv, IRON_ORE) == 1 && !m[WMASK_COUNT + WE_AMT_ALL_BUT_ONE + 1]);
}

int main(void) {
    const char* over[] = {"env.seed=1703", "env.life_ticks=1000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 2, 1, over, 3);
    test_buy_identity(v.envs);
    test_full_sale(v.envs);
    test_sale_payout(v.envs);
    test_bank(v.envs);
    test_trade(v.envs);
    test_shop_expiry(v.envs);
    wenv_free(&v);
    return osrs_test_summary();
}
