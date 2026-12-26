/* Scripted travel, GE-funded combat, skilling, score isolation and idle telemetry. */
#include "ocean/osrs/tests/world_bot_fixture.h"
#include "ocean/osrs/tests/world_ge_fixture.h"

static const char* const script_config[] = {"env.life_ticks=10000", "env.score_world_every=0"};

static void test_alkharid_detour(WenvVec* v, const WbotStatic* bs) {
    Env* e = &v->envs[0];
    World* w = e->world;
    WbotState bots[WBOT_KINDS];
    uint32_t xp0[WBOT_KINDS][OSRS_SKILL_COUNT];
    for (int k = 0; k < WBOT_KINDS; k++) {
        w_teleport(w, (uint32_t)k, osrs_world_pack_tile(3293, 3180, 0));
        wbot_init(bs, &bots[k], (WbotKind)k);
        memcpy(xp0[k], w->agents[k].p.xp_tenths, sizeof(xp0[k]));
    }
    wenv_bot_refresh(e);
    uint32_t blind = 0;
    for (int t = 0; t < 4000; t++) {
        for (int k = 0; k < WBOT_KINDS; k++) {
            wenv_bot_act(e, (uint32_t)k, bs, &bots[k]);
            blind += bots[k].blind != 0;
        }
        wenv_step(v);
    }
    int deadlocked = 0;
    for (int k = 0; k < WBOT_KINDS; k++) {
        const WorldAgent* a = &w->agents[k];
        int s0 = WBOT_KIND_SKILLS[k][0], s1 = WBOT_KIND_SKILLS[k][1];
        int gained = k == WBOT_QUEST ? w->tally[k].quests_done > 0 : (a->p.xp_tenths[s0] > xp0[k][s0] || a->p.xp_tenths[s1] > xp0[k][s1]);
        if (!gained && wbot_cheb(a->p.x, a->p.y, 3293, 3180) < 40) deadlocked++;
    }
    assert(deadlocked == 0 && blind == 0);
    printf("PASS test_alkharid_detour\n");
}

static void step_bot_until(WenvVec* v, const WbotStatic* bs, WbotState* b, uint32_t max_ticks, int (*done)(const WorldAgent*, const WbotStatic*),
                           uint32_t* blind_out) {
    World* w = v->envs[0].world;
    uint32_t blind = 0;
    for (uint32_t t = 0; t < max_ticks; t++) {
        if (done(&w->agents[0], bs)) break;
        wenv_bot_act(&v->envs[0], 0, bs, b);
        blind += b->blind != 0;
        wenv_step(v);
    }
    *blind_out = blind;
}

static int done_plane0(const WorldAgent* a, const WbotStatic* bs) { (void)bs; return a->plane == 0; }
static int done_on_exit(const WorldAgent* a, const WbotStatic* bs) {
    return a->plane == 0 && wbot_field_dist(&bs->exit, a->p.x, a->p.y, 0) != WBOT_INF;
}
static int done_north_shantay(const WorldAgent* a, const WbotStatic* bs) { (void)bs; return a->plane == 0 && a->p.y >= 3117; }
static int done_surface(const WorldAgent* a, const WbotStatic* bs) { (void)bs; return a->plane == 0 && a->p.y < 6400; }

static void test_universal_exits(const WbotStatic* bs) {
    WenvVec v = wenv_make(1, 1, 1, script_config, 2);
    WbotState b;
    uint32_t blind = 0;

    /* 1. Woodcutter starting inside a POH. */
    World* w = v.envs[0].world;
    OsrsQuestGate poh_gate = OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_POH_OWNED];
    osrs_quest_var_set(w->agents[0].quest, poh_gate.var, poh_gate.min);
    WorldTarget poh_t = {.op = 3};
    wcn_enter(w, 0, &poh_t);
    assert(w->agents[0].plane == WCN_PLANE && wcn_house_of(w->s, (uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y) == 0);
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    step_bot_until(&v, bs, &b, 100, done_plane0, &blind);
    assert(done_plane0(&w->agents[0], bs) && blind == 0);

    /* 2. Karamja exit via Customs Officer (30+ gp) */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    osrs_obj_inv_add(&w->agents[0].inv, WORLD_ENV_COINS, 100);
    w_teleport(w, 0, osrs_world_pack_tile(2954, 3146, 0));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    step_bot_until(&v, bs, &b, 200, done_on_exit, &blind);
    assert(done_on_exit(&w->agents[0], bs) && blind == 0);

    /* 3. Karamja exit with < 30 gp via Lumbridge Home Teleport */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    w_teleport(w, 0, osrs_world_pack_tile(2954, 3146, 0));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    step_bot_until(&v, bs, &b, 100, done_on_exit, &blind);
    assert(done_on_exit(&w->agents[0], bs) && blind == 0);

    /* 4. Desert south of bs->exit (Crimson Swifts) -> north through Shantay Pass */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    for (int i = 0; i < 4; i++) osrs_obj_inv_add(&w->agents[0].inv, bs->waterskin4, 1);
    w_teleport(w, 0, osrs_world_pack_tile(3439, 2794, 0));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    step_bot_until(&v, bs, &b, 700, done_north_shantay, &blind);
    assert(done_north_shantay(&w->agents[0], bs) && blind == 0);

    /* 5. Agility rooftop (Draynor plane 3) -> plane 0 */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    w_teleport(w, 0, osrs_world_pack_tile(3102, 3279, 3));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    step_bot_until(&v, bs, &b, 200, done_plane0, &blind);
    assert(done_plane0(&w->agents[0], bs) && blind == 0);

    /* 6. Taverley Dungeon -> surface */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    w_teleport(w, 0, osrs_world_pack_tile(2885, 9794, 0));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    step_bot_until(&v, bs, &b, 100, done_surface, &blind);
    assert(done_surface(&w->agents[0], bs) && blind == 0);

    wenv_free(&v);
    printf("PASS test_universal_exits\n");
}

static void test_ge_funded_combat(const WbotStatic* bs) {
    /* A player on another world escrows the GP for both players' spare bronze pickaxes. */
    WenvVec v = wenv_make(2, 2, 1, script_config, 2);
    seed_ge_offer(&v.envs[1], 0, WM_BUY, wbot_obj_named("bronze_pickaxe"), 2, 3000);
    WbotState bots[2];
    wbot_init(bs, &bots[0], WBOT_MAGIC);
    wbot_init(bs, &bots[1], WBOT_RANGED);
    uint32_t rest[2] = {0}, blind = 0;
    for (int t = 0; t < 6000; t++) {
        for (int i = 0; i < 2; i++) {
            wenv_bot_act(&v.envs[0], (uint32_t)i, bs, &bots[i]);
            if (bots[i].doing && strstr(bots[i].doing, "rest")) rest[i]++;
            blind += bots[i].blind != 0;
        }
        wenv_step(&v);
    }
    World* w = v.envs[0].world;
    assert(w->tally[0].ge_units_sold && w->tally[1].ge_units_sold && v.envs[1].world->tally[1].ge_units_bought == 2);
    assert(osrs_level_for_xp_tenths(w->agents[0].p.xp_tenths[OSRS_SKILL_MAGIC]) >= 3);
    assert(osrs_level_for_xp_tenths(w->agents[1].p.xp_tenths[OSRS_SKILL_RANGED]) >= 3);
    assert(rest[0] < 300 && rest[1] < 300 && blind == 0);
    wenv_free(&v);
    printf("PASS test_ge_funded_combat\n");
}

static void test_score_isolation_and_rollover(void) {
    /* 1. Market isolation: train worlds share a market, score worlds get isolated markets with zero cross-fill from train */
    const char* over[] = {"env.score_world_every=3", "env.score_agents=2", "env.score_ticks=40", "env.life_ticks=40"};
    WenvVec v = wenv_make(3, 4, 2, over, 4);
    assert(v.n_envs == 4 && v.envs[0].kind == WENV_TRAIN && v.envs[1].kind == WENV_TRAIN && v.envs[2].kind == WENV_SCORE && v.envs[3].kind == WENV_SCORE);
    assert(v.envs[0].market == v.envs[1].market);
    assert(v.envs[0].market != v.envs[2].market && v.envs[2].market != v.envs[3].market);

    /* Positive control: train[0] SELL matches train[1] BUY; negative control: score[2] BUY gets 0 fill */
    const uint16_t logs = 1511;
    seed_ge_offer(&v.envs[0], 0, WM_SELL, logs, 5, 100);
    seed_ge_offer(&v.envs[2], 0, WM_BUY, logs, 5, 100);
    wenv_step(&v);
    wenv_step(&v);
    assert(wm_slot(&v.envs[0].econ.ge, 3, 0)->done == 0);
    assert(wm_slot(&v.envs[2].econ.ge, 1, 0)->done == 0);
    seed_ge_offer(&v.envs[1], 0, WM_BUY, logs, 5, 100);
    wenv_step(&v);
    wenv_step(&v);
    assert(wm_slot(&v.envs[0].econ.ge, 3, 0)->done == 5 && wm_slot(&v.envs[1].econ.ge, 3, 0)->done == 5);
    assert(wm_slot(&v.envs[2].econ.ge, 1, 0)->done == 0);

    /* 2. Score guard + rollover order:
       - WENV_TRAIN life of exactly score_ticks (40) must NOT increment log.scored
       - WENV_SCORE rollover must clean dynamic objs, graves/offices (and values), shops, AND market BEFORE world_env_spawn */
    World* sw = v.envs[2].world;
    world_obj_drop_at(sw, WORLD_ENV_COINS, 777, osrs_world_pack_tile(3222, 3218, 0), 0);
    sw->combat.has_grave = 1;
    sw->combat.graves[0].n = 1;
    sw->combat.graves[0].value = 12345;
    ws_buy(&v.envs[2].econ.shops, 0, WS_ROWS[WS_SHOPS[0].first_row].obj, 1, 100000, sw->tick);
    for (int t = 0; t < 42; t++) wenv_step(&v);
    assert(v.envs[0].log.n >= 4.0f && v.envs[0].log.scored == 0.0f && v.envs[0].log.score == 0.0f);
    assert(v.envs[2].log.scored >= 2.0f);
    int dyn_after = 0;
    for (uint16_t i = 0; i < sw->obj_cap; i++) dyn_after += sw->objs[i].obj != OSRS_OBJ_NONE && sw->objs[i].spawn == WORLD_NONE16;
    assert(dyn_after == 0 && !sw->combat.has_grave && sw->combat.graves[0].value == 0 && v.envs[2].econ.shops.head[0] == WS_NIL);
    assert(wm_slot(&v.envs[2].econ.ge, 1, 0)->state == WM_SLOT_EMPTY);
    /* New score life's start wealth must equal clean fresh wealth (not polluted by stale grave value) */
    uint64_t expected_fresh = world_env_wealth(&v.envs[2], 0);
    assert(v.envs[2].life[0].marks.wealth == expected_fresh);
    wenv_free(&v);
    printf("PASS test_score_isolation_and_rollover\n");
}

static void test_truly_idle_telemetry(void) {
    /* World 0: stands completely still -> truly_idle == episode_length, idle_share == 1.0
       World 1: walks with noop ticks while routing -> act[WTEL_IDLE] > truly_idle, idle_share < 1.0 */
    const char* over[] = {"env.score_world_every=0", "env.life_ticks=20"};
    WenvVec v = wenv_make(2, 1, 1, over, 2);
    for (int t = 0; t < 20; t++) {
        memset(v.act, 0, sizeof(float) * (size_t)v.n_agents * NUM_ATNS);
        if (t == 0) {
            /* Issue a far walk click in world 1 so it routes for several ticks while taking all-heads-0 */
            const uint8_t* m1 = v.mask + WMASK_SIZE + WMASK_PRIMARY;
            for (int c = WACT_FAR + WOBS_FAR - 1; c >= WACT_FAR; c--)
                if (m1[c]) { v.act[NUM_ATNS + WHEAD_PRIMARY] = (float)c; break; }
            assert(v.act[NUM_ATNS + WHEAD_PRIMARY] > 0.0f);
        }
        wenv_step(&v);
    }
    const Log* l0 = &v.envs[0].log;
    const Log* l1 = &v.envs[1].log;
    assert(l0->n == 1.0f && l0->act[WTEL_IDLE] == 20.0f && l0->truly_idle == 20.0f && l0->idle_share == 1.0f);
    assert(l1->n == 1.0f && l1->act[WTEL_IDLE] == 19.0f && l1->truly_idle < l1->act[WTEL_IDLE] && l1->idle_share < 0.9f);
    wenv_free(&v);
    printf("PASS test_truly_idle_telemetry\n");
}

static void test_scripted_skills(const WbotStatic* bs) {
    WenvVec v = wenv_make(1, 3, 1, script_config, 2);
    World* w = v.envs[0].world;
    WbotState bots[3];
    wbot_init(bs, &bots[0], WBOT_FISH_COOK);
    wbot_init(bs, &bots[1], WBOT_SPIN);
    wbot_init(bs, &bots[2], WBOT_FARMING);
    for (int t = 0; t < 1500; t++) {
        for (uint32_t i = 0; i < 3; i++) wenv_bot_act(&v.envs[0], i, bs, &bots[i]);
        wenv_step(&v);
    }
    assert(w->agents[0].p.xp_tenths[OSRS_SKILL_COOKING] > 0);
    assert(w->agents[1].p.xp_tenths[OSRS_SKILL_CRAFTING] > 0);
    assert(w->agents[2].p.xp_tenths[OSRS_SKILL_FARMING] > 0);

    wenv_free(&v);
    printf("PASS test_scripted_skills\n");
}

int main(void) {
    WenvVec v = wenv_make(1, WBOT_KINDS, 1, script_config, 2);
    WbotStatic* bs = wenv_bot_static();
    test_alkharid_detour(&v, bs);
    wenv_free(&v);
    test_universal_exits(bs);
    test_ge_funded_combat(bs);
    test_scripted_skills(bs);
    wbot_static_free(bs);
    test_score_isolation_and_rollover();
    test_truly_idle_telemetry();
    printf("ALL test_world_v6_bc PASSED\n");
    return 0;
}
