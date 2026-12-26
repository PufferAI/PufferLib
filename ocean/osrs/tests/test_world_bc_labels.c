/* Standalone script actions, policy control across life boundaries and score-world cleanup. */
#include "ocean/osrs/tests/world_bot_fixture.h"

static void test_policy_actions_across_respawn(void) {
    const char* over[] = {"env.life_ticks=2", "env.score_world_every=2", "env.score_agents=2", "env.score_ticks=2"};
    WenvVec v = wenv_make(2, 2, 2, over, 4);
    assert(v.envs[0].kind == WENV_TRAIN && v.envs[1].kind == WENV_SCORE);
    for (int life = 0; life < 2; life++) {
        /* Both players can enable run. Only the player who submits the click should do so. */
        for (int i = 0; i < v.n_envs; i++) {
            Env* e = &v.envs[i];
            for (int a = 0; a < 2; a++) e->world->agents[a].move_speed = WORLD_MOVE_WALK;
            wenv_bot_refresh(e);
            for (int a = 0; a < 2; a++) assert(e->agents[a].action_mask[WMASK_SIDE + WACT_SIDE_RUN]);
            e->agents[life].actions[WHEAD_SIDE] = WACT_SIDE_RUN;
        }
        wenv_step(&v);
        for (int i = 0; i < v.n_envs; i++) {
            Env* e = &v.envs[i];
            assert(e->world->agents[life].move_speed == WORLD_MOVE_RUN);
            assert(e->world->agents[1 - life].move_speed == WORLD_MOVE_WALK);
            assert(e->tel[1 - life].truly_idle == 1);
            e->agents[life].actions[WHEAD_SIDE] = 0;
        }
        wenv_step(&v);
        for (int a = 0; a < v.n_agents; a++) assert(v.term[a] == 1.0f);
    }
    wenv_free(&v);
}

static void test_script_actions(void) {
    const char* over[] = {"env.life_ticks=4000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, WBOT_KINDS, 1, over, 2);
    Env* e = &v.envs[0];
    WbotStatic* bs = wenv_bot_static();
    WbotState bots[WBOT_KINDS];
    for (int k = 0; k < WBOT_KINDS; k++) wbot_init(bs, &bots[k], (WbotKind)k);
    int primary = 0, iface = 0;
    for (int tick = 0; tick < 3000; tick++) {
        for (int k = 0; k < WBOT_KINDS; k++) {
            wenv_bot_act(e, (uint32_t)k, bs, &bots[k]);
            primary |= e->agents[k].actions[WHEAD_PRIMARY] != 0;
            iface |= e->agents[k].actions[WHEAD_IFACE] != 0;
        }
        wenv_step(&v);
    }
    assert(primary && iface);
    const WorldAgent* a = e->world->agents;
    assert(a[WBOT_WOODCUT].p.xp_tenths[OSRS_SKILL_WOODCUTTING]);
    assert(a[WBOT_FISH_COOK].p.xp_tenths[OSRS_SKILL_FISHING]);
    assert(a[WBOT_MINE_SMELT].p.xp_tenths[OSRS_SKILL_MINING]);
    assert(a[WBOT_FIREMAKE].p.xp_tenths[OSRS_SKILL_FIREMAKING]);
    assert(a[WBOT_THIEVE].p.xp_tenths[OSRS_SKILL_THIEVING]);
    assert(a[WBOT_FLETCH].p.xp_tenths[OSRS_SKILL_FLETCHING]);

    /* A player who finished all the scripted quests has no further quest interaction. */
    puf_reset(e);
    for (int q = 0; q < WBOT_QUESTS; q++) {
        const OsrsQuestDef* d = &OSRS_QUEST_DEFS[WBOT_QUEST_LIST[q]];
        osrs_quest_var_set(e->world->agents[0].quest, d->progress, d->endstate);
    }
    wenv_bot_refresh(e);
    wbot_init(bs, &bots[0], WBOT_QUEST);
    wenv_bot_act(e, 0, bs, &bots[0]);
    assert(bots[0].blind && !v.act[WHEAD_PRIMARY] && !v.act[WHEAD_IFACE]);
    wbot_static_free(bs);
    wenv_free(&v);
}

static void test_score_rollover(void) {
    const char* os[] = {"env.score_ticks=50", "env.score_world_every=1", "env.score_agents=4"};
    WenvVec vs = wenv_make(1, 4, 1, os, 3);
    Env* se = &vs.envs[0];
    assert(se->kind == WENV_SCORE);
    World* w = se->world;
    world_obj_drop_at(w, WORLD_ENV_COINS, 999, osrs_world_pack_tile(3222, 3218, 0), 0);
    w->combat.has_grave = 1, w->combat.has_office = 1;
    ws_buy(&se->econ.shops, 0, WS_ROWS[WS_SHOPS[0].first_row].obj, 1, 100000, w->tick);
    assert(se->econ.shops.head[0] != WS_NIL);
    for (int t = 0; t < 55; t++) wenv_step(&vs);
    int dyn_after = 0;
    for (uint16_t i = 0; i < w->obj_cap; i++) dyn_after += w->objs[i].obj != OSRS_OBJ_NONE && w->objs[i].spawn == WORLD_NONE16;
    assert(dyn_after == 0 && !w->combat.has_grave && !w->combat.has_office && se->econ.shops.head[0] == WS_NIL);
    wenv_free(&vs);
}

int main(void) {
    test_policy_actions_across_respawn();
    test_score_rollover();
    test_script_actions();
    printf("test_world_bc_labels: PASS\n");
    return 0;
}
