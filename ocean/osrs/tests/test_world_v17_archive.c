/* A partial GE fill belongs to the retiring buyer, never to the fresh account in the same slot. */
#include "ocean/osrs/tests/world_env_fixture.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

enum { IRON_ORE = 440, LOBSTER = 379, BUY_SLOT = WM_SLOTS - 1 };

static void button(Env* env, uint32_t agent, WeOp op, uint16_t slot, uint32_t value) {
    WeButton b = {(uint8_t)op, slot, value};
    world_econ_modal(&env->econ, env->world, agent, &b);
}

static void test_partial_fill(int collect_before_retirement) {
    const char* over[] = {"env.life_ticks=100", "env.score_world_every=0", "env.wealth_levels=0", "env.w_level=0.5", "env.ge_levels=1"};
    WenvVec v = wenv_make(1, 2, 1, over, 5);
    Env* env = v.envs;
    World* w = env->world;
    WorldEcon* e = &env->econ;
    WorldBank* bank = &e->banks[0];
    OsrsObjInventory* inv = &w->agents[0].inv;
    WorldTarget target = WORLD_NO_TARGET;
    const uint16_t item = wm_item_of_obj(IRON_ORE);
    const uint32_t allowance = wm_limit_allowance(env->market, 0, item, w->tick);
    const uint64_t fresh = world_env_wealth(env, 0);
    const uint64_t fresh_cash = we_bank_cash(bank);
    const int fresh_slots = osrs_obj_inv_free_slots(inv);
    wb_clear(bank);
    CHECK(wb_put(bank, LOBSTER, 1) == WB_OK);
    for (uint32_t i = 0; i < WM_ITEM_COUNT && bank->used < WB_CAPACITY; i++) {
        uint16_t obj = WM_ITEMS[i].obj;
        if (obj == IRON_ORE || obj == LOBSTER || we_cash_obj(obj) || osrs_obj_has(obj, OSRS_OBJ_NO_BANK)) continue;
        CHECK(wb_put(bank, obj, 1) == WB_OK);
    }
    CHECK(bank->used == WB_CAPACITY && !we_bank_cash(bank) && !wb_count(bank, IRON_ORE));
    osrs_obj_inv_clear(inv);
    CHECK(osrs_obj_inv_add(inv, WE_OBJ_COINS, 100));
    world_econ_script(e, w, 0, WE_SCRIPT_EXCHANGE, &target);
    button(env, 0, WE_GE_OPEN_BUY, BUY_SLOT, 0);
    button(env, 0, WE_GE_SEARCH, 0, IRON_ORE);
    CHECK(e->agents[0].setup_price == 0);
    button(env, 0, WE_GE_PRICE, 0, 50);
    button(env, 0, WE_GE_QTY, 0, 2);
    button(env, 0, WE_GE_CONFIRM, 0, 0);
    CHECK(osrs_obj_inv_add(inv, LOBSTER, OSRS_INVENTORY_SIZE));
    CHECK(!osrs_obj_inv_free_slots(inv));
    const uint64_t wealth = world_env_wealth(env, 0) - 50 + wm_liquidation_value(IRON_ORE);

    osrs_obj_inv_clear(&w->agents[1].inv);
    CHECK(osrs_obj_inv_add(&w->agents[1].inv, IRON_ORE, 1));
    world_econ_script(e, w, 1, WE_SCRIPT_EXCHANGE, &target);
    button(env, 1, WE_GE_OPEN_SELL, 0, 0);
    CHECK(e->agents[1].setup_price == 0);
    button(env, 1, WE_GE_PRICE, 0, 50);
    button(env, 1, WE_GE_CONFIRM, 0, 0);
    wenv_step(&v);
    CHECK(wm_active_offer_count(env->market) == 1 && we_ge_default_price(env->market, item) == 50);
    CHECK(!v.rew[0] && !v.rew[1]);
    CHECK(wm_limit_allowance(env->market, 0, item, w->tick) == allowance - 1);
    const WmSlot* slot = wm_slot(&e->ge, 0, BUY_SLOT);
    if (collect_before_retirement) {
        wenv_step(&v);
        CHECK(w->tally[0].ge_units_bought == 1 && world_env_wealth(env, 0) == wealth);
        CHECK(v.rew[0] == 0.5f && v.rew[1] == v.rew[0]);
        CHECK(slot->state == WM_SLOT_BUY && slot->done == 1 && slot->qty == 2 && slot->collect_items == 1);
        button(env, 0, WE_GE_ABORT, BUY_SLOT, 0);
        CHECK(slot->qty == slot->done && slot->collect_coins == 50);
        button(env, 0, WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK);
        CHECK(slot->collect_items == 1 && slot->collect_coins == 50);

        /* Only the ore fits. Repeating Collect All after making bank space must refund exactly once. */
        CHECK(wb_deposit(bank, inv, 0, 1) == WB_OK);
        world_econ_script(e, w, 0, WORLD_SCRIPT_OPEN_COLLECT, &target);
        button(env, 0, WE_GE_COLLECT, BUY_SLOT, WE_COLLECT_ITEMS);
        CHECK(osrs_obj_inv_count(inv, IRON_ORE) == 1 && !we_inv_cash(inv));
        CHECK(!slot->collect_items && slot->collect_coins == 50 && e->ge_mask[0] == (1u << BUY_SLOT));
        CHECK(wb_deposit(bank, inv, 1, 1) == WB_OK);
        CHECK(wb_withdraw(bank, inv, bank->used - 1, 1, 0, 0) == WB_OK);
        CHECK(bank->used == WB_CAPACITY - 1 && !osrs_obj_inv_free_slots(inv));
        button(env, 0, WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK);
        button(env, 0, WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK);
        CHECK(!e->ge_mask[0] && slot->state == WM_SLOT_EMPTY && we_bank_cash(bank) == 50);
        CHECK(wb_deposit(bank, inv, 2, 1) == WB_OK);
        CHECK(wb_withdraw(bank, inv, wb_find(bank, WE_OBJ_COINS), 50, 0, 0) == WB_OK);
        CHECK(!we_bank_cash(bank) && we_inv_cash(inv) == 50);
        CHECK(!wb_count(bank, IRON_ORE) && osrs_obj_inv_count(inv, IRON_ORE) == 1);
        CHECK(world_env_wealth(env, 0) == wealth);
    }

    /* With no manual collection, the fill lands on the retirement tick with both containers full. */
    env->life[0].retire_tick = w->tick + 1;
    wenv_step(&v);
    CHECK(v.term[0] && !v.term[1] && env->log.wealth_end == (float)wealth);
    CHECK(v.rew[0] == (collect_before_retirement ? 0 : 0.5f) && v.rew[1] == v.rew[0]);
    CHECK(env->log.episode_return == 0.5f);
    CHECK(!wm_active_offer_count(env->market) && wm_limit_allowance(env->market, 0, item, w->tick) == allowance);
    CHECK(!e->ge_mask[0] && slot->state == WM_SLOT_EMPTY && !v.obs[WOBS_GE_AT + BUY_SLOT * WOBS_GE_BYTES + 2]);
    CHECK(!w->tally[0].ge_units_bought && !env->life[0].ret && env->life[0].marks.wealth == fresh);
    CHECK(world_env_wealth(env, 0) == fresh && we_bank_cash(bank) == fresh_cash && osrs_obj_inv_free_slots(inv) == fresh_slots);
    CHECK(!wb_count(bank, IRON_ORE) && !osrs_obj_inv_count(inv, IRON_ORE));
    CHECK(w->tally[1].ge_units_sold == 1);
    button(env, 1, WE_GE_COLLECT_ALL, 0, WE_COLLECT_ITEMS);
    CHECK(!e->ge_mask[1] && we_inv_cash(&w->agents[1].inv) == 50 - wm_tax(50, WM_ITEMS[item].flags));
    wenv_step(&v);
    CHECK(!v.term[0] && !v.rew[0] && !v.rew[1] && world_env_wealth(env, 0) == fresh);
    wenv_free(&v);
}

int main(void) {
    test_partial_fill(0);
    test_partial_fill(1);
    puts("PASS test_world_v17_archive");
    return 0;
}
