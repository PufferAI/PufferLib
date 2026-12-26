#include "ocean/osrs/tests/world_bot_fixture.h"

/* Reject an unrelated buy even when affordable, and a desired item beyond the player's budget. */
static void test_reject_offer(WenvVec* v, const WbotStatic* bs, uint16_t obj, uint32_t price, int can_confirm) {
    Env* e = &v->envs[0];
    World* w = e->world;
    WorldAgent* a = &w->agents[0];
    assert(osrs_obj_inv_add(&a->inv, WORLD_ENV_COINS, 2000));
    a->modal = WORLD_MODAL_GE;
    we_ge_op(&e->econ, w, 0, &(WeButton){WE_GE_OPEN_BUY, 0, 0});
    we_ge_op(&e->econ, w, 0, &(WeButton){WE_GE_SEARCH, 0, obj});
    we_ge_op(&e->econ, w, 0, &(WeButton){WE_GE_PRICE, 0, price});
    wenv_bot_refresh(e);
    assert(!!v->mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM] == can_confirm);
    WbotState b;
    wbot_init(bs, &b, WBOT_HERBLORE);
    wenv_bot_act(e, 0, bs, &b);
    assert(v->act[WHEAD_IFACE] == WIF_BTN + WOBS_BTN_GE_BACK);
    wenv_step(v);
    assert(e->econ.agents[0].setup_slot == WE_NONE8 && !w->tally[0].ge_offers);
    if (!can_confirm) {
        wenv_bot_act(e, 0, bs, &b);
        assert(v->act[WHEAD_IFACE] == WIF_BTN + WOBS_BTN_CLOSE);
        wenv_step(v);
        assert(a->modal == WORLD_MODAL_NONE && !w->tally[0].ge_offers);
    }
}

static void test_unfilled_offer(WenvVec* v, const WbotStatic* bs) {
    Env* e = &v->envs[0];
    World* w = e->world;
    WorldAgent* a = &w->agents[0];
    uint16_t logs = bs->tree_out[2];
    osrs_obj_inv_clear(&a->inv);
    assert(osrs_obj_inv_add(&a->inv, bs->seller[0].obj, 1));
    assert(osrs_obj_inv_add(&a->inv, logs, 1));
    a->modal = WORLD_MODAL_GE;
    wenv_bot_refresh(e);
    WbotState b;
    wbot_init(bs, &b, WBOT_GE_TRADE);
    wenv_bot_act(e, 0, bs, &b);
    assert(v->act[WHEAD_IFACE] == WIF_INV + 1);
    wenv_step(v);
    assert(e->econ.agents[0].setup_price == 0);
    wenv_bot_act(e, 0, bs, &b);
    assert(v->act[WHEAD_IFACE] == WIF_BTN + WOBS_BTN_GE_PRICE);
    wenv_step(v);
    assert(e->econ.agents[0].setup_price > 0 && e->econ.agents[0].setup_price <= (uint32_t)osrs_obj_value(logs));
    wenv_bot_act(e, 0, bs, &b);
    assert(v->act[WHEAD_IFACE] == WIF_BTN + WOBS_BTN_GE_CONFIRM);
    wenv_step(v);
    assert(!osrs_obj_inv_count(&a->inv, logs));
    for (int t = 0; t <= WBOT_GE_WAIT + 2 && !w->tally[0].ge_collects; t++) {
        wenv_bot_act(e, 0, bs, &b);
        wenv_step(v);
    }
    assert(w->tally[0].ge_offers == 1 && w->tally[0].ge_collects == 1 && !w->tally[0].ge_units_sold);
    assert(osrs_obj_inv_count(&a->inv, logs) == 1 && !w->tally[0].coins_ge);
    wenv_bot_act(e, 0, bs, &b);
    assert(v->act[WHEAD_IFACE] == WIF_BTN + WOBS_BTN_CLOSE);
    wenv_step(v);
    assert(a->modal == WORLD_MODAL_NONE);
}

static void test_prerequisites(WenvVec* v, const WbotStatic* bs) {
    Env* e = &v->envs[0];
    World* w = e->world;
    WbotState bots[5];
    WorldAgent* a = &w->agents[0];
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_DRUIDICRITUAL];
    osrs_quest_var_set(a->quest, d->progress, d->endstate);
    uint32_t reward = OSRS_QUEST_XPS[d->xp_first].xp_tenths;
    w_stat_advance(w, 0, OSRS_SKILL_HERBLORE, reward);
    osrs_obj_inv_clear(&a->inv);
    assert(osrs_obj_inv_add(&a->inv, bs->grimy_guam, 1));
    wbot_init(bs, &bots[0], WBOT_HERBLORE);

    /* Wool already in inventory needs neither a GE trip nor a pair of shears. */
    osrs_obj_inv_clear(&w->agents[1].inv);
    assert(osrs_obj_inv_add(&w->agents[1].inv, bs->wool, 1));
    wbot_init(bs, &bots[1], WBOT_CRAFT);

    /* A melee player holding a bow without ammo must switch out of Ranged. */
    WorldAgent* melee = &w->agents[2];
    melee->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = bs->shortbow;
    melee->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    melee->worn.rev = osrs_rev_next(melee->worn.rev);
    wbot_init(bs, &bots[2], WBOT_SLAYER);

    /* Start a smith with a ready bar, hammer and no pickaxe. */
    osrs_obj_inv_clear(&w->agents[3].inv);
    assert(osrs_obj_inv_add(&w->agents[3].inv, bs->bar, 1));
    assert(osrs_obj_inv_add(&w->agents[3].inv, wbot_obj_named("hammer"), 1));
    wbot_init(bs, &bots[3], WBOT_SMITH);

    /* Resume the Cook after a partial hand-in without rebuying the egg. */
    WorldAgent* cook = &w->agents[4];
    osrs_quest_var_set(cook->quest, OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress, 1);
    osrs_quest_var_set(cook->quest, OSRS_QUEST_VAR_COOK_EGG, 1);
    osrs_obj_inv_clear(&cook->inv);
    assert(osrs_obj_inv_add(&cook->inv, WOBS_MILK, 1));
    assert(osrs_obj_inv_add(&cook->inv, WOBS_FLOUR, 1));
    wbot_init(bs, &bots[4], WBOT_QUEST);
    bots[4].quest_start = 3;
    assert(WBOT_QUEST_LIST[bots[4].quest_start] == OSRS_QUEST_COOKSASSISTANT);

    wenv_bot_refresh(e);
    int spun = 0;
    for (int tick = 0; tick < 800; tick++) {
        for (uint32_t i = 0; i < 5; i++) wenv_bot_act(e, i, bs, &bots[i]);
        if (!tick) {
            assert(e->agents[0].actions[WHEAD_INV]);
            assert(e->agents[2].actions[WHEAD_EQUIP] == WACT_SLOT + GEAR_SLOT_WEAPON);
        }
        wenv_step(v);
        if (!tick) assert(melee->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
        spun |= osrs_obj_inv_count(&w->agents[1].inv, bs->ball) != 0;
        if (a->p.xp_tenths[OSRS_SKILL_HERBLORE] > reward && spun && w->agents[3].p.xp_tenths[OSRS_SKILL_SMITHING] &&
            osrs_quest_status(cook->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_DONE) break;
    }
    assert(a->p.xp_tenths[OSRS_SKILL_HERBLORE] > reward);
    assert(spun && w->agents[1].p.xp_tenths[OSRS_SKILL_CRAFTING]);
    assert(w->agents[3].p.xp_tenths[OSRS_SKILL_SMITHING] && !osrs_obj_inv_count(&w->agents[3].inv, bs->bar));
    assert(osrs_quest_status(cook->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_DONE);
}

int main(void) {
    const char* over[] = {"env.seed=1703", "env.life_ticks=10000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 5, 1, over, 3);
    WbotStatic* bs = wenv_bot_static();
    test_reject_offer(&v, bs, WOBS_EGG, 1, 1);
    puf_reset(&v.envs[0]);
    test_reject_offer(&v, bs, bs->grimy_guam, WM_MAX_PRICE, 0);
    puf_reset(&v.envs[0]);
    test_unfilled_offer(&v, bs);
    puf_reset(&v.envs[0]);
    test_prerequisites(&v, bs);
    wbot_static_free(bs);
    wenv_free(&v);
    puts("PASS test_world_v17_teachers");
    return 0;
}
