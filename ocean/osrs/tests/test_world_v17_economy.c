/* Player settlement, cost basis and account turnover through the trainer's world fixture. */
#include "ocean/osrs/tests/world_env_fixture.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

enum { ORE = 440, HAMMER = 2347, BAR = 2349 };

static uint16_t slot_of(const World* w, uint32_t a, uint16_t obj) {
    for (uint16_t i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (w->agents[a].inv.obj[i] == obj) return i;
    world_abort("test item missing");
    return 0;
}

static void ge(Env* env, uint32_t a, WeOp op, uint16_t slot, uint32_t value) {
    WeButton button = {(uint8_t)op, slot, value};
    we_ge_op(&env->econ, env->world, a, &button);
}

static void order(Env* env, uint32_t a, WmSide side, uint16_t obj, uint32_t qty, uint32_t price) {
    if (side == WM_BUY) {
        uint16_t slot = 0;
        while (slot < WM_SLOTS && wm_slot(&env->econ.ge, a, slot)->state != WM_SLOT_EMPTY) slot++;
        ge(env, a, WE_GE_OPEN_BUY, slot, 0);
        ge(env, a, WE_GE_SEARCH, 0, obj);
    } else ge(env, a, WE_GE_OPEN_SELL, slot_of(env->world, a, obj), 0);
    ge(env, a, WE_GE_QTY, 0, qty);
    ge(env, a, WE_GE_PRICE, 0, price);
    ge(env, a, WE_GE_CONFIRM, 0, 0);
}

static void settle(WenvVec* v) {
    wenv_step(v); /* clear */
    wenv_step(v); /* deliver */
}

static void endow(Env* env) {
    for (int i = 0; i < env->num_agents; i++) {
        OsrsObjInventory* inv = &env->world->agents[i].inv;
        osrs_obj_inv_clear(inv);
        CHECK(osrs_obj_inv_add(inv, WE_OBJ_COINS, 10000));
    }
}

static void click(WenvVec* v, int a, int head, int action, int amount) {
    Agent* p = &v->envs->agents[a];
    CHECK(p->action_mask[WMASK_AT[head] + action] && p->action_mask[WMASK_COUNT + amount + 1]);
    p->actions[head] = (float)action;
    p->actions[WHEAD_COUNT] = (float)(amount + 1);
    wenv_step(v);
    p->actions[head] = p->actions[WHEAD_COUNT] = 0;
}

static void test_bank_note_limit(WenvVec* v) {
    Env* env = v->envs;
    WorldBank* bank = &env->econ.banks[0];
    OsrsObjInventory* inv = &env->world->agents[0].inv;
    const uint8_t* mask = env->agents[0].action_mask + WMASK_IFACE;
    uint16_t note = osrs_obj_cert_link(ORE);
    wb_clear(bank);
    osrs_obj_inv_clear(inv);
    CHECK(wb_put(bank, ORE, 4) == WB_OK);
    CHECK(osrs_obj_inv_add(inv, BAR, WOBS_INV - 1) && osrs_obj_inv_add(inv, note, OSRS_OBJ_STACK_LIMIT - 1));
    w_open_modal(env->world, 0, WORLD_MODAL_BANK);
    wenv_step(v);
    CHECK(!mask[WIF_WIN]);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_NOTE, -1);
    click(v, 0, WHEAD_IFACE, WIF_WIN, WE_AMT_ALL_BUT_ONE);
    CHECK(osrs_obj_inv_count(inv, note) == OSRS_OBJ_STACK_LIMIT && wb_count(bank, ORE) == 3);
    CHECK(env->econ.agents[0].message == WE_MSG_INV_FULL && !mask[WIF_WIN]);
}

static void open_exchange(WenvVec* v, int a) {
    Env* env = v->envs;
    World* w = env->world;
    WobsAgent* oa = &env->obs->agents[a];
    int action = 0;
    for (int k = 0; k < oa->n_npc && !action; k++) {
        for (int op = 1; op <= WOBS_OPS; op++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, world_npc_type(w, oa->npc[k].idx), op);
            int c = WACT_NPC + k * WOBS_OPS + op - 1;
            if (b && b->role == WE_ROLE_EXCHANGE && env->agents[a].action_mask[WMASK_PRIMARY + c]) {
                action = c;
                break;
            }
        }
    }
    CHECK(action);
    click(v, a, WHEAD_PRIMARY, action, -1);
    for (int t = 0; t < 30 && w->agents[a].modal == WORLD_MODAL_NONE; t++) wenv_step(v);
    CHECK(w->agents[a].modal == WORLD_MODAL_GE && env->econ.agents[a].ge_view == WE_GE_VIEW_OFFERS);
}

static void search_ore(WenvVec* v) {
    const Agent* a = &v->envs->agents[0];
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_BUY, -1);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_LETTER + wobs_letter(ORE), -1);
    for (;;) {
        for (int k = 0; k < WOBS_WIN; k++) {
            const uint8_t* r = a->observations + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
            if (r[0] + 256 * r[1] == ORE + 1) {
                click(v, 0, WHEAD_IFACE, WIF_WIN + k, -1);
                return;
            }
        }
        click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_PAGE_DOWN, -1);
    }
}

/* Both sides start outside the GE with no price history. The buyer has enough tokens
   but no space for change until a bank slot is freed. */
static void test_click_market(WenvVec* v) {
    Env* env = v->envs;
    World* w = env->world;
    WorldTally* y = w->tally;
    WorldBank* bank = &env->econ.banks[0];
    OsrsObjInventory *buyer = &w->agents[0].inv, *seller = &w->agents[1].inv;
    const uint8_t* mask = env->agents[0].action_mask + WMASK_IFACE;
    const uint8_t* obs = env->agents[0].observations;
    const WmSlot *bid = wm_slot(&env->econ.ge, 0, 0), *ask = wm_slot(&env->econ.ge, 1, 0);
    for (int a = 0; a < 2; a++) {
        osrs_obj_inv_clear(&w->agents[a].inv);
        wb_clear(&env->econ.banks[a]);
        world_agent_place(w, a, 3164 + a, 3487, 0);
    }
    CHECK(osrs_obj_inv_add(seller, ORE, 1) && osrs_obj_inv_add(seller, osrs_obj_cert_link(ORE), 1));
    CHECK(osrs_obj_inv_add(buyer, WE_OBJ_PLATINUM, 2) && osrs_obj_inv_add(buyer, BAR, WOBS_INV - 1));
    for (uint16_t o = 0; o < OSRS_OBJ_COUNT && bank->used < WB_CAPACITY; o++)
        if (OSRS_OBJ_FORM[o] == OSRS_OBJ_FORM_NORMAL && !osrs_obj_has(o, OSRS_OBJ_NO_BANK) && !we_cash_obj(o) && o != ORE)
            CHECK(wb_put(bank, o, 1) == WB_OK);
    CHECK(bank->used == WB_CAPACITY);
    wenv_step(v);
    open_exchange(v, 1);
    CHECK(!env->agents[1].action_mask[WMASK_IFACE + WIF_GE + WOBS_GE_BUY]);
    click(v, 1, WHEAD_IFACE, WIF_INV + slot_of(w, 1, ORE), -1);
    CHECK(!env->agents[1].action_mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM]);
    click(v, 1, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_PRICE, WE_AMT_50);
    click(v, 1, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_CONFIRM, -1);
    CHECK(y[1].ge_offers == 1 && ask->qty == 2 && !we_held_both(seller, ORE));
    open_exchange(v, 0);
    search_ore(v);
    CHECK(!ask->done && !mask[WIF_BTN + WOBS_BTN_GE_PRICE_GUIDE] && !mask[WIF_BTN + WOBS_BTN_GE_CONFIRM]);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_PRICE, WE_AMT_ALL_BUT_ONE);
    CHECK(env->econ.agents[0].setup_price == 100000000 && !mask[WIF_BTN + WOBS_BTN_GE_CONFIRM]);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_QTY, WE_AMT_5);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_PRICE, WE_AMT_100);
    CHECK(!mask[WIF_BTN + WOBS_BTN_GE_CONFIRM] && !y[0].ge_offers && we_inv_cash(buyer) == 2000);
    wb_take(bank, bank->used - 1, 1, 0);
    wenv_step(v);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_CONFIRM, -1);
    CHECK(y[0].ge_offers == 1 && we_inv_cash(buyer) == 1000 && bank->coins_count == 500);
    CHECK(!bid->done && !y[0].ge_spent && !obs[WOBS_GE_AT + 5]);
    wenv_step(v);
    CHECK(bid->done == 2 && bid->collect_coins == 100 && obs[WOBS_GE_AT + 5] && mask[WIF_GE + WOBS_GE_ABORT]);
    CHECK(y[0].ge_spent == 100 && y[1].ge_proceeds == 98 && y[1].ge_tax == 2 && !y[1].coins_ge);
    CHECK(y[0].ge_units_bought == 2 && y[1].ge_units_sold == 2);
    CHECK(!mask[WIF_GE + WOBS_GE_COLLECT_ITEMS] && !mask[WIF_GE + WOBS_GE_COLLECT_NOTES]);
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_ABORT, -1);
    CHECK(bid->collect_coins == 400 && !wm_active_offer_count(env->market));
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_COLLECT_BANK, -1);
    CHECK(bank->coins_count == 900 && bid->collect_items == 2 && !bid->collect_coins && !y[0].coins_ge);
    CHECK(!mask[WIF_GE + WOBS_GE_COLLECT_BANK] && !mask[WIF_BTN + WOBS_BTN_GE_COLLECT_BANK]);
    click(v, 1, WHEAD_IFACE, WIF_GE + WOBS_GE_COLLECT_ITEMS, -1);
    CHECK(y[1].coins_ge == 98 && we_inv_cash(seller) == 98);
    CHECK(osrs_obj_inv_del(buyer, BAR, 1) == 1);
    wenv_step(v);
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_COLLECT_ITEMS, -1);
    CHECK(bid->collect_items == 1 && osrs_obj_inv_count(buyer, ORE) == 1 && !mask[WIF_GE + WOBS_GE_COLLECT_ITEMS]);
    CHECK(osrs_obj_inv_del(buyer, BAR, 1) == 1);
    wenv_step(v);
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_COLLECT_NOTES, -1);
    CHECK(osrs_obj_inv_count(buyer, osrs_obj_cert_link(ORE)) == 1 && bid->state == WM_SLOT_EMPTY && !obs[WOBS_GE_AT + 5]);

    /* Collect-all puts the two notes in the last slot before attempting the refund. */
    osrs_obj_inv_clear(buyer);
    CHECK(osrs_obj_inv_add(buyer, BAR, WOBS_INV - 1) && osrs_obj_inv_add(seller, ORE, 2));
    order(env, 1, WM_SELL, ORE, 2, 50);
    settle(v);
    order(env, 0, WM_BUY, ORE, 2, 100);
    settle(v);
    CHECK(bid->collect_items == 2 && bid->collect_coins == 100);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_COLLECT_INV, -1);
    CHECK(osrs_obj_inv_count(buyer, osrs_obj_cert_link(ORE)) == 2 && !bid->collect_items && bid->collect_coins == 100);
    CHECK(env->econ.agents[0].message == WE_MSG_INV_FULL && !mask[WIF_BTN + WOBS_BTN_GE_COLLECT_INV]);
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_COLLECT_BANK, -1);
    CHECK(bid->state == WM_SLOT_EMPTY && bank->coins_count == 800);
}

static void test_large_refund(WenvVec* v) {
    Env* env = v->envs;
    WorldBank* bank = &env->econ.banks[0];
    OsrsObjInventory* inv = &env->world->agents[0].inv;
    const WmSlot* bid = wm_slot(&env->econ.ge, 0, 0);
    wb_clear(bank);
    osrs_obj_inv_clear(inv);
    CHECK(wb_put(bank, WE_OBJ_PLATINUM, 1500000000) == WB_OK);
    CHECK(osrs_obj_inv_add(inv, WE_OBJ_PLATINUM, 1500000000));
    uint64_t cash = we_inv_cash(inv) + we_bank_cash(bank);
    world_agent_place(env->world, 0, 3164, 3487, 0);
    wenv_step(v);
    open_exchange(v, 0);
    search_ore(v);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_PRICE, WE_AMT_ALL);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_QTY, WE_AMT_100K);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_QTY_ADD, WE_AMT_100K);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_QTY_ADD, WE_AMT_100K);
    click(v, 0, WHEAD_IFACE, WIF_BTN + WOBS_BTN_GE_CONFIRM, -1);
    CHECK(bid->price == 10000000 && bid->qty == 300000 && !we_inv_cash(inv) && !we_bank_cash(bank));
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_ABORT, -1);
    CHECK(bid->collect_coins == cash);
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_COLLECT_BANK, -1);
    CHECK(bank->plat_count == OSRS_OBJ_STACK_LIMIT && bid->collect_coins == cash - we_bank_cash(bank));
    CHECK(!env->agents[0].action_mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_BANK]);
    click(v, 0, WHEAD_IFACE, WIF_GE + WOBS_GE_COLLECT_ITEMS, -1);
    CHECK(bid->state == WM_SLOT_EMPTY && we_bank_cash(bank) + we_inv_cash(inv) == cash);
    CHECK(!env->world->tally[0].ge_spent && !env->world->tally[0].coins_ge);
}

static void test_fills(WenvVec* v) {
    Env* env = v->envs;
    World* w = env->world;
    WorldTally* y = w->tally;
    OsrsObjInventory* inv = &w->agents[0].inv;
    endow(env);
    CHECK(osrs_obj_inv_add(&w->agents[1].inv, ORE, 3));
    order(env, 1, WM_SELL, ORE, 2, 101);
    settle(v);
    CHECK(!wm_slot(&env->econ.ge, 1, 0)->done);
    ge(env, 0, WE_GE_OPEN_BUY, 0, 0);
    ge(env, 0, WE_GE_SEARCH, 0, ORE);
    CHECK(!env->econ.agents[0].setup_price); /* A pending offer is not public price history. */
    ge(env, 0, WE_GE_BACK, 0, 0);
    order(env, 0, WM_BUY, ORE, 5, 150);
    CHECK(!y[0].ge_spent && !y[1].ge_proceeds);
    settle(v);
    CHECK(y[0].ge_spent == 202 && !y[0].realized_profit);
    CHECK(y[0].ge_units_bought == 2 && y[1].ge_units_sold == 2);
    ge(env, 2, WE_GE_OPEN_BUY, 0, 0);
    ge(env, 2, WE_GE_SEARCH, 0, ORE);
    CHECK(env->econ.agents[2].setup_price == 101); /* Resting price, not the incoming 150 gp limit. */
    ge(env, 2, WE_GE_BACK, 0, 0);
    CHECK(y[1].ge_proceeds == 198 && y[1].ge_tax == 4 && !y[1].coins_ge && !y[1].realized_profit);
    CHECK(wm_slot(&env->econ.ge, 0, 0)->collect_coins == 98);
    ge(env, 0, WE_GE_ABORT, 0, 0);
    ge(env, 0, WE_GE_COLLECT, 0, WE_COLLECT_NOTES);
    CHECK(we_inv_cash(inv) == 9798 && y[0].ge_spent == 202 && !y[0].coins_ge && !y[0].ge_proceeds);
    ge(env, 1, WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK);
    CHECK(y[1].coins_ge == 198 && y[1].ge_proceeds == 198);

    /* A second buy creates a fractional average. The sale includes an extra unit of unknown origin. */
    order(env, 1, WM_SELL, ORE, 1, 103);
    order(env, 0, WM_BUY, ORE, 1, 103);
    settle(v);
    ge(env, 0, WE_GE_COLLECT_ALL, 0, WE_COLLECT_ITEMS);
    CHECK(y[0].ge_spent == 305 && osrs_obj_inv_add(inv, ORE, 1));
    order(env, 2, WM_BUY, ORE, 1, 199);
    order(env, 2, WM_BUY, ORE, 1, 200);
    settle(v);
    order(env, 0, WM_SELL, ORE, 4, 100);
    settle(v);
    CHECK(y[0].ge_proceeds == 392 && y[0].ge_tax == 7 && y[0].realized_profit == 392 - 203);
    ge(env, 0, WE_GE_ABORT, 0, 0);
    ge(env, 0, WE_GE_COLLECT, 0, WE_COLLECT_ITEMS);
    CHECK(osrs_obj_inv_count(inv, ORE) == 2 && y[0].coins_ge == 392);
    order(env, 0, WM_SELL, ORE, 2, 60);
    order(env, 2, WM_BUY, ORE, 2, 60);
    settle(v);
    ge(env, 0, WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK);
    ge(env, 0, WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK);
    CHECK(y[0].ge_proceeds == 510 && y[0].coins_ge == 510 && y[0].ge_tax == 9);
    CHECK(y[0].realized_profit == 392 + 59 - 305 && y[2].ge_spent == 519);
    CHECK(y[0].ge_units_bought == 3 && y[1].ge_units_sold == 3 && y[0].ge_units_sold == 4 && y[2].ge_units_bought == 4);
    CHECK(!wm_active_offer_count(env->market));
}

static void test_retirement(WenvVec* v) {
    Env* env = v->envs;
    World* w = env->world;
    WorldEcon* e = &env->econ;
    endow(env);
    uint16_t shop = 0;
    while (shop < WS_SHOP_COUNT && strcmp(WS_SHOP_NAMES[shop], "Lumbridge General Store")) shop++;
    CHECK(shop < WS_SHOP_COUNT);
    e->agents[0].shop = shop;
    WeButton buy = {WE_SHOP_BUY, HAMMER, WE_AMT_5};
    we_shop_op(e, w, 0, &buy);
    uint64_t cost = 10000 - we_inv_cash(&w->agents[0].inv);
    CHECK(cost && w->tally[0].shop_spent == cost && !w->tally[0].coins_shop && !w->tally[0].realized_profit);
    CHECK(osrs_obj_inv_count(&w->agents[0].inv, HAMMER) == 5);
    order(env, 0, WM_SELL, HAMMER, 4, 203);
    order(env, 1, WM_BUY, HAMMER, 4, 203);
    order(env, 0, WM_BUY, ORE, 1, 100);
    wenv_step(v);
    CHECK(wm_active_offer_count(env->market) == 1);
    env->life[0].retire_tick = w->tick + 1;
    wenv_step(v);
    CHECK(v->term[0] && !v->term[1] && env->life[0].spawn_tick == w->tick);
    CHECK(env->log.shop_spent == cost && env->log.ge_proceeds == 812 && env->log.realized_profit == 812 - cost * 4 / 5);
    CHECK(!w->tally[0].ge_proceeds && !w->tally[0].realized_profit && !w->tally[0].shop_spent);
    CHECK(!wm_active_offer_count(env->market) && !e->ge_mask[0]);
    for (uint32_t i = 0; i < WM_SLOTS; i++) CHECK(wm_slot(&e->ge, 0, i)->state == WM_SLOT_EMPTY);
    ge(env, 0, WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK);
    WorldAccount fresh = world_account_fresh();
    CHECK(!w->tally[0].ge_collects && !we_inv_cash(&w->agents[0].inv) && we_bank_cash(&e->banks[0]) == we_bank_cash(&fresh.bank));
    CHECK(!osrs_obj_inv_count(&w->agents[0].inv, HAMMER) && !wb_count(&e->banks[0], HAMMER));
    ge(env, 1, WE_GE_COLLECT_ALL, 0, WE_COLLECT_ITEMS);
    CHECK(osrs_obj_inv_count(&w->agents[1].inv, HAMMER) == 4);

    /* The unsold hammer's basis must not attach to newly acquired stock. */
    CHECK(osrs_obj_inv_add(&w->agents[0].inv, HAMMER, 1));
    order(env, 0, WM_SELL, HAMMER, 1, 203);
    order(env, 1, WM_BUY, HAMMER, 1, 203);
    settle(v);
    CHECK(w->tally[0].ge_proceeds == 203 && !w->tally[0].realized_profit);
}

static void trade(Env* env, uint32_t a, WeOp op, uint16_t obj, WeAmount amount) {
    uint16_t slot = op == WE_TRADE_OFFER ? slot_of(env->world, a, obj) : 0;
    WeButton button = {(uint8_t)op, slot, (uint32_t)amount};
    we_trade_op(&env->econ, env->world, a, &button);
}

static void accept_both(Env* env) {
    for (int screen = 0; screen < 2; screen++)
        for (int a = 0; a < 2; a++) trade(env, a, WE_TRADE_ACCEPT, 0, WE_AMT_1);
}

static void test_trades(WenvVec* v) {
    Env* env = v->envs;
    World* w = env->world;
    WorldEcon* e = &env->econ;
    WorldTally* y = w->tally;
    endow(env);
    we_trade_open(e, w, 0, 1);
    accept_both(env);
    CHECK(y[0].empty_trades == 1 && y[1].empty_trades == 1 && !y[0].trades && !y[1].trades);
    we_trade_open(e, w, 1, 0);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_10);
    trade(env, 1, WE_TRADE_DECLINE, 0, WE_AMT_1);
    CHECK(!y[0].trade_gp_out && !y[1].trades && y[1].empty_trades == 1);

    CHECK(osrs_obj_inv_add(&w->agents[0].inv, WE_OBJ_PLATINUM, 1));
    we_trade_open(e, w, 0, 1);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_5);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_PLATINUM, WE_AMT_ALL);
    accept_both(env);
    CHECK(y[0].trades == 1 && y[1].trades == 1 && y[0].trade_gifts == 1 && y[1].trade_gifts == 1);
    CHECK(y[0].trade_gp_out == 1005 && y[1].trade_gp_in == 1005 && !y[1].realized_profit);

    CHECK(osrs_obj_inv_add(&w->agents[1].inv, ORE, 2));
    we_trade_open(e, w, 1, 0);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_100);
    trade(env, 1, WE_TRADE_OFFER, ORE, WE_AMT_ALL);
    accept_both(env);
    CHECK(y[1].trades == 2 && y[1].trade_gifts == 1 && y[0].trade_gp_out == 1105 && !y[1].realized_profit);
    CHECK(osrs_obj_inv_add(&w->agents[0].inv, BAR, 1));
    order(env, 0, WM_SELL, BAR, 1, 500);
    order(env, 2, WM_BUY, BAR, 1, 500);
    settle(v);
    CHECK(y[0].ge_proceeds == 490 && !y[0].realized_profit);
    we_trade_open(e, w, 0, 1);
    trade(env, 1, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_100);
    trade(env, 0, WE_TRADE_OFFER, ORE, WE_AMT_1);
    accept_both(env);
    CHECK(y[0].realized_profit == 50 && y[0].trade_gp_in == 100 && y[1].trade_gp_out == 100);
    /* A consumed unit must not reappear as basis for a subsequently mined unit. */
    CHECK(osrs_obj_inv_del(&w->agents[0].inv, ORE, 1) == 1);
    wenv_step(v);
    CHECK(osrs_obj_inv_add(&w->agents[0].inv, ORE, 1));
    order(env, 0, WM_SELL, ORE, 1, 200);
    order(env, 2, WM_BUY, ORE, 1, 200);
    settle(v);
    CHECK(y[0].ge_proceeds == 686 && y[0].realized_profit == 50);
    /* One known-cost ore and an unpriced bar are not a 1000 GP ore sale. */
    CHECK(osrs_obj_inv_add(&w->agents[1].inv, BAR, 1));
    we_trade_open(e, w, 1, 0);
    trade(env, 1, WE_TRADE_OFFER, ORE, WE_AMT_ALL);
    trade(env, 1, WE_TRADE_OFFER, BAR, WE_AMT_ALL);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_1K);
    accept_both(env);
    CHECK(y[1].trade_gp_in == 2105 && !y[1].realized_profit);
    order(env, 0, WM_SELL, ORE, 1, 500);
    order(env, 2, WM_BUY, ORE, 1, 500);
    settle(v);
    CHECK(y[0].ge_proceeds == 1176 && y[0].realized_profit == 50);
}

static void test_net_transfers(WenvVec* v) {
    Env* env = v->envs;
    World* w = env->world;
    WorldEcon* e = &env->econ;
    WorldTally* y = w->tally;
    endow(env);
    CHECK(osrs_obj_inv_add(&w->agents[0].inv, ORE, 2));
    CHECK(osrs_obj_inv_add(&w->agents[1].inv, ORE, 2));
    we_trade_open(e, w, 0, 1);
    wenv_step(v);
    for (int a = 0; a < 2; a++) {
        if (a) click(v, a, WHEAD_IFACE, WIF_INV + slot_of(w, a, WE_OBJ_COINS), WE_AMT_5);
        click(v, a, WHEAD_IFACE, WIF_INV + slot_of(w, a, ORE), WE_AMT_ALL);
        if (!a) click(v, a, WHEAD_IFACE, WIF_INV + slot_of(w, a, WE_OBJ_COINS), WE_AMT_5);
    }
    for (int screen = 0; screen < 2; screen++)
        for (int a = 0; a < 2; a++) click(v, a, WHEAD_IFACE, WIF_BTN + WOBS_BTN_TRADE_ACCEPT, -1);
    for (int a = 0; a < 2; a++) {
        CHECK(y[a].neutral_trades == 1 && !y[a].empty_trades && !y[a].trades && !y[a].trade_gp_in && !y[a].trade_gp_out);
        CHECK(!env->life[a].has_trade && !env->life[a].has_gift && we_inv_cash(&w->agents[a].inv) == 10000);
        CHECK(osrs_obj_inv_count(&w->agents[a].inv, ORE) == 2);
    }

    /* Two ores for one plus 100 gp less 10 gp change: exactly one ore bought for 90 gp. */
    we_trade_open(e, w, 1, 0);
    trade(env, 1, WE_TRADE_OFFER, ORE, WE_AMT_ALL);
    trade(env, 0, WE_TRADE_OFFER, ORE, WE_AMT_1);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_100);
    trade(env, 1, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_10);
    accept_both(env);
    CHECK(y[0].trades == 1 && !y[0].trade_gifts && y[0].trade_gp_out == 90 && y[1].trade_gp_in == 90);
    CHECK(osrs_obj_inv_count(&w->agents[0].inv, ORE) == 3 && we_inv_cash(&w->agents[0].inv) == 9910);
    we_trade_open(e, w, 0, 1);
    for (int a = 0; a < 2; a++) trade(env, a, WE_TRADE_OFFER, ORE, WE_AMT_1);
    accept_both(env);
    CHECK(y[0].neutral_trades == 2 && y[0].trades == 1);

    /* A note service changes the form but doesn't dispose of a purchased unit. */
    uint16_t note = osrs_obj_cert_link(ORE);
    CHECK(osrs_obj_inv_add(&w->agents[1].inv, note, 1));
    we_trade_open(e, w, 1, 0);
    trade(env, 0, WE_TRADE_OFFER, ORE, WE_AMT_1);
    trade(env, 1, WE_TRADE_OFFER, note, WE_AMT_1);
    accept_both(env);
    CHECK(y[0].trades == 2 && !y[0].trade_gifts && osrs_obj_inv_count(&w->agents[0].inv, note) == 1);
    we_trade_open(e, w, 0, 1);
    trade(env, 0, WE_TRADE_OFFER, note, WE_AMT_1);
    trade(env, 1, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_100);
    accept_both(env);
    CHECK(y[0].realized_profit == 10 && y[1].trades == 3 && !y[1].trade_gifts);

    we_trade_open(e, w, 0, 1);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_10);
    trade(env, 1, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_5);
    accept_both(env);
    CHECK(y[0].trade_gifts == 1 && y[1].trade_gifts == 1 && y[0].trade_gp_out == 95 && y[1].trade_gp_in == 95);
    CHECK(osrs_obj_inv_add(&w->agents[1].inv, WE_OBJ_PLATINUM, 1));
    we_trade_open(e, w, 0, 1);
    trade(env, 0, WE_TRADE_OFFER, WE_OBJ_COINS, WE_AMT_1K);
    trade(env, 1, WE_TRADE_OFFER, WE_OBJ_PLATINUM, WE_AMT_1);
    accept_both(env);
    CHECK(y[0].trades == 5 && y[0].trade_gifts == 1 && y[0].trade_gp_out == 1095 && y[0].trade_gp_in == 1100);
    CHECK(osrs_obj_inv_count(&w->agents[0].inv, WE_OBJ_PLATINUM) == 1);
}

static void test_self_cross(void) {
    WorldMarket* m = wm_market_create(1, 2, 7);
    WmWorld w;
    wm_world_init(&w, m, 0);
    uint16_t ore = wm_item_of_obj(ORE);
    uint32_t limit = wm_limit_allowance(m, 0, ore, 1);
    wm_place(&w, 0, 0, WM_SELL, ore, 95, 1);
    wm_place(&w, 1, 0, WM_SELL, ore, 100, limit);
    wm_place(&w, 1, 1, WM_BUY, ore, 90, 1);
    wm_clear(m, 1);
    wm_place(&w, 0, 1, WM_BUY, ore, 110, limit + 1);
    wm_clear(m, 2);
    wm_world_apply_inbox(&w);
    const WmSlot* buy = wm_slot(&w, 0, 1);
    CHECK(!wm_slot(&w, 0, 0)->done && buy->done == limit && buy->collect_coins == 10ull * limit);
    CHECK(wm_slot(&w, 1, 0)->done == limit && !wm_limit_allowance(m, 0, ore, 2));
    wm_place(&w, 0, 2, WM_SELL, ore, 90, 1);
    wm_clear(m, 3);
    wm_world_apply_inbox(&w);
    CHECK(wm_slot(&w, 1, 1)->done == 1 && wm_slot(&w, 0, 2)->done == 1 && !m->n_retry);
    /* A limit reset must skip the buyer's own best ask, not block the next eligible seller. */
    wm_place(&w, 1, 2, WM_SELL, ore, 105, 1);
    wm_clear(m, 4);
    wm_world_apply_inbox(&w);
    CHECK(m->n_retry == 1 && buy->done == limit && !wm_slot(&w, 1, 2)->done);
    wm_clear(m, WM_LIMIT_WINDOW_TICKS + 2);
    wm_world_apply_inbox(&w);
    CHECK(!wm_slot(&w, 0, 0)->done && wm_slot(&w, 1, 2)->done == 1 && buy->done == limit + 1);
    CHECK(buy->collect_coins == 10ull * limit && wm_active_offer_count(m) == 1 && !m->n_retry);
    wm_world_free(&w);
    wm_market_free(m);
}

/* Exercise the trainer's masks, lifecycle and settlement above the small-world index range. */
static void test_dense_market(void) {
    enum { N = WORLD_MEGA_MAX_AGENTS, buyer = N - 1, seller = 255 };
    const char* over[] = {"env.score_world_every=1", "env.score_agents=2048", "env.score_ticks=6"};
    WenvVec v = wenv_make(1, N, 4, over, 3);
    Env* env = v.envs;
    World* w = env->world;
    CHECK(osrs_obj_inv_add(&w->agents[buyer].inv, WE_OBJ_COINS, 500000));
    CHECK(osrs_obj_inv_add(&w->agents[seller].inv, ORE, 1));
    order(env, buyer, WM_BUY, ORE, 1, 500000);
    settle(&v);
    CHECK(!w->tally[buyer].ge_units_bought && wm_active_offer_count(env->market) == 1);
    order(env, seller, WM_SELL, ORE, 1, 1);
    settle(&v);
    CHECK(w->tally[buyer].ge_spent == 500000 && w->tally[seller].ge_proceeds + w->tally[seller].ge_tax == 500000);
    CHECK(!w->tally[buyer & 255].ge_spent && !wm_active_offer_count(env->market));
    CHECK(we_ge_default_price(env->market, wm_item_of_obj(ORE)) == 500000);
    wenv_step(&v);
    wenv_step(&v);
    CHECK(env->log.scored == N && v.term[buyer] && env->log.eval.ge_units_sold == 1 && env->log.eval.ge_units_bought == 1);
    CHECK(!we_ge_default_price(env->market, wm_item_of_obj(ORE)) && !wm_active_offer_count(env->market));
    wenv_free(&v);
}

int main(void) {
    test_self_cross();
    const char* over[] = {"env.life_ticks=1000"};
    WenvVec v = wenv_make(1, 3, 1, over, 1);
    test_click_market(&v);
    puf_reset(v.envs);
    test_large_refund(&v);
    puf_reset(v.envs);
    test_net_transfers(&v);
    puf_reset(v.envs);
    test_fills(&v);
    puf_reset(v.envs);
    CHECK(!we_ge_default_price(v.envs->market, wm_item_of_obj(ORE)));
    test_retirement(&v);
    puf_reset(v.envs);
    test_trades(&v);
    puf_reset(v.envs);
    test_bank_note_limit(&v);
    wenv_free(&v);
    test_dense_market();
    puts("PASS test_world_v17_economy");
    return 0;
}
