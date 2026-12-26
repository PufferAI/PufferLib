/* Retirement rewards, policy execution, shared-world masks and quest progress. */
#include "ocean/osrs/tests/world_env_fixture.h"

static void add_five_valuable_items(World* w, uint32_t agent) {
    /* 5 rune pieces + 500k coins: 3 highest-value pieces kept, rest (~550k+ gp) drop to grave. */
    static const uint16_t objs[5] = {1333, 1127, 1079, 1163, 1185};
    for (int i = 0; i < 5; i++) {
        assert(world_obj_value(objs[i], 0) > 10000);
        assert(osrs_obj_inv_add(&w->agents[agent].inv, objs[i], 1));
    }
    assert(osrs_obj_inv_add(&w->agents[agent].inv, WORLD_ENV_COINS, 500000));
}

/* Retiring during the death delay must settle the loss before logging and replacing the account. */
static void test_retire_while_dying_wealth_drop(uint32_t delay, const char* penalty) {
    const char* ov[] = {"env.seed=801", "env.score_world_every=0", "env.life_ticks=500", "env.exclude_grave_wealth=1",
                        "env.wealth_levels=1", "env.w_level=0.03125", "env.wealth_w0=1000", "env.explore_levels=0",
                        "env.death_streak_mult=0", penalty};
    WenvVec v = wenv_make(1, 1, 1, ov, sizeof(ov) / sizeof(*ov));
    Env* e = v.envs;
    World* w = e->world;
    WorldAgent* a = w->agents;
    WorldLife* l = e->life;
    uint64_t fresh = l->marks.wealth;
    add_five_valuable_items(w, 0);
    wenv_step(&v);
    uint64_t before = l->marks.wealth;
    assert(before > 500000);
    double gain = world_life_wealth_term(before, e->cfg.wealth_w0) - l->start_log_wealth;
    assert(v.rew[0] == (float)(e->cfg.w_level * gain) && l->ret == v.rew[0]);
    double paid = l->ret;

    uint32_t inv[OSRS_INVENTORY_SIZE], worn[OSRS_WORN_SLOTS];
    world_death_kept(a, WORLD_KEPT_ITEMS, WORLD_KEEP_PVM, inv, worn);
    uint64_t kept = e->econ.banks[0].value + world_econ_container_value(a->inv.obj, inv, a->inv.vars, OSRS_INVENTORY_SIZE)
                    + world_econ_container_value(a->worn.obj, worn, a->worn.vars, OSRS_WORN_SLOTS);
    assert(fresh < kept && kept < before);
    double end = world_life_wealth_term(kept, e->cfg.wealth_w0);
    double delta = end - l->start_log_wealth;
    double raw = e->cfg.w_level * (end - world_life_wealth_term(before, e->cfg.wealth_w0) - e->cfg.death_penalty);
    world_death_begin(w, 0);
    assert(a->c.life == WORLD_LIFE_DYING);
    l->retire_tick = w->tick + delay;
    if (delay == 2) {
        wenv_step(&v);
        assert(a->c.life == WORLD_LIFE_DYING && !v.term[0] && l->marks.wealth == before);
        assert(v.rew[0] == 0 && l->ret == paid);
    }
    wenv_step(&v);
    assert(v.term[0] && e->log.n == 1 && e->log.deaths == 1);
    assert(e->log.wealth_end == (float)kept && fabs(e->log.d_log_wealth - delta) < 1e-5);
    assert(v.rew[0] == (float)raw);
    assert(e->log.episode_return == (float)(paid + v.rew[0]));
    assert(l->ret == 0 && l->marks.wealth == fresh && a->c.life == WORLD_LIFE_ALIVE);
    wenv_free(&v);
}

/* Same loss for three accounts: paid, free below the KC threshold, and one coin short. */
static void test_retrieval_wealth(const char* exclude) {
    const char* ov[] = {"env.score_world_every=0", "env.life_ticks=100", "env.explore_levels=0", "env.death_penalty=0",
                        "env.wealth_levels=1", "env.w_level=0.03125", exclude};
    WenvVec v = wenv_make(1, 3, 1, ov, sizeof(ov) / sizeof(*ov));
    Env* e = v.envs;
    World* w = e->world;
    const uint32_t fee = WORLD_ZULRAH_RETRIEVAL_FEE;
    const uint32_t cash[] = {fee, 0, fee - 1};
    const uint32_t loaded = world_bp_vars(1, 100, 1000);
    const uint16_t body = 4893; /* Dharok's platebody 75 */
    uint64_t gear = world_obj_value(WORLD_BLOWPIPE_OBJ, loaded) + world_obj_value(body, 600);
    uint64_t fresh = e->life[0].marks.wealth;
    assert(gear > fee);
    for (int i = 0; i < 3; i++) {
        WorldAgent* a = &w->agents[i];
        a->cold->death_intro = 0;
        osrs_obj_inv_clear(&a->inv);
        osrs_obj_worn_clear(&a->worn);
        wb_clear(&w->banks[i]);
        if (cash[i]) assert(wb_put(&w->banks[i], WORLD_OBJ_COINS, cash[i]) == WB_OK);
        assert(osrs_obj_inv_put(&a->inv, WORLD_BLOWPIPE_OBJ, loaded) >= 0);
        assert(osrs_obj_inv_put(&a->inv, body, 600) >= 0);
        world_zulrah_ensure(w, i)->kc = WORLD_ZULRAH_FEE_KC - (i == 1);
        world_agent_place(w, i, WORLD_ZULRAH_START_X, WORLD_ZULRAH_START_Y, 0);
    }
    wenv_step(&v);
    double earned[3];
    for (int i = 0; i < 3; i++) {
        assert(e->life[i].marks.wealth == gear + cash[i]);
        earned[i] = e->life[i].ret;
        w->agents[i].c.skull_until = w->tick + 100;
        world_death_begin(w, i);
    }
    for (int t = 0; t < WORLD_DEATH_FALL_DELAY + WORLD_DEATH_RESPAWN_DELAY + 2; t++) wenv_step(&v);
    assert(w->combat.retrieval);
    for (int i = 0; i < 3; i++) {
        const WorldRetrieval* r = &w->combat.retrieval[i];
        uint32_t due = i == 1 ? 0 : fee;
        uint64_t net = gear + cash[i] - due;
        assert(w->agents[i].c.life == WORLD_LIFE_ALIVE && r->service == WORLD_RETRIEVAL_ZULRAH && r->fee == due);
        assert(world_econ_available_wealth(&e->econ, w, i) == cash[i] && world_econ_wealth(&e->econ, w, i) == net);
        assert(e->life[i].marks.wealth == (e->cfg.exclude_grave_wealth ? cash[i] : net));
        assert(world_retrieval_reclaim(w, i, WORLD_RETRIEVAL_ZULRAH) == (i != 2));
        assert(w->tally[i].retrieval_fees == (i == 0 ? fee : 0));
        assert(world_econ_wealth(&e->econ, w, i) == net);
    }
    wenv_step(&v);
    for (int i = 0; i < 2; i++) {
        const OsrsObjInventory* inv = &w->agents[i].inv;
        assert(!w->combat.retrieval[i].n && !wb_count(&w->banks[i], WORLD_OBJ_COINS));
        assert(e->life[i].marks.wealth == gear);
        assert(i ? e->life[i].ret == earned[i] : e->life[i].ret < earned[i]);
        if (!e->cfg.exclude_grave_wealth) assert(v.rew[i] == 0);
        int pipe = 0, armour = 0;
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
            pipe += inv->obj[s] == WORLD_BLOWPIPE_OBJ && inv->vars[s] == loaded;
            armour += inv->obj[s] == body && inv->vars[s] == 600;
        }
        assert(pipe == 1 && armour == 1);
    }
    assert(w->combat.retrieval[2].n && wb_count(&w->banks[2], WORLD_OBJ_COINS) == fee - 1 && !v.rew[2]);
    for (int i = 0; i < 3; i++) e->life[i].retire_tick = w->tick + 1;
    wenv_step(&v);
    Dict out = {0};
    puf_log(&e->log, &out);
    assert(dict_get(&out, "score") == 0 && !dict_find(&out, "eval_retrieval_fees"));
    assert(dict_get(&out, "retrieval_fees") == (float)fee / 3 && dict_get(&out, "deaths") == 1);
    for (int i = 0; i < 3; i++)
        assert(v.term[i] && !w->tally[i].retrieval_fees && !w->combat.retrieval[i].n && e->life[i].marks.wealth == fresh);
    dict_clear(&out);
    wenv_free(&v);
}

static void test_world_env_v8_sanity(void) {
    /* Load production config/osrs_world.ini directly and verify score world + train worlds */
    const char* ov[] = {"env.seed=804", "env.score_world_every=8", "env.score_agents=1",
                        "env.score_ticks=40", "env.life_ticks=40"};
    WenvVec v = wenv_make(8, 1, 4, ov, 5);
    assert(v.envs[7].kind == WENV_SCORE);
    for (uint32_t t = 0; t < 120; t++) {
        if (t == 38) {
            /* Kill score-world agent right before score_ticks retirement */
            add_five_valuable_items(v.envs[7].world, 0);
            world_death_begin(v.envs[7].world, 0);
        }
        wenv_policy(&v, 809, t, 0.8);
        wenv_step(&v);
        for (int a = 0; a < v.n_agents; a++) assert(isfinite(v.rew[a]));
    }
    assert(v.envs[7].log.scored == 3 && v.envs[7].log.deaths >= 1);
    wenv_free(&v);
    printf("PASS test_world_env_v8_sanity\n");
}

static void test_shared_world_masks(void) {
    const char* ov[] = {"env.seed=901", "env.score_world_every=8", "env.score_agents=8",
                        "env.score_ticks=40", "env.life_ticks=40"};
    WenvVec v = wenv_make(8, 8, 4, ov, sizeof(ov) / sizeof(*ov));
    assert(v.n_envs == 8);
    assert(v.envs[0].kind == WENV_TRAIN && v.envs[7].kind == WENV_SCORE);
    for (uint32_t t = 0; t < 80; t++) {
        wenv_policy(&v, 902, t, 0.85);
        wenv_step(&v);
        for (int a = 0; a < v.n_agents; a++) assert(fabsf(v.rew[a]) < 1.0f);
    }
    assert(v.envs[7].log.scored == 16);
    /* Verify Follow/Trade spam masking + Follow/Trade do not trigger prayer_combat_ok in safe zones. */
    Env* e0 = &v.envs[0];
    World* w0 = e0->world;
    world_agent_place(w0, 0, 3222, 3218, 0);
    world_agent_place(w0, 1, 3224, 3218, 0);
    for (uint32_t i = 0; i < 2; i++) {
        w0->agents[i].ix.kind = WORLD_TARGET_NONE;
        w0->agents[i].modal = WORLD_MODAL_NONE;
        w0->agents[i].delay_state = WORLD_DELAY_NONE;
        w0->agents[i].c.life = WORLD_LIFE_ALIVE;
        memset(&e0->econ.agents[i].trade_requests, 0, sizeof(e0->econ.agents[i].trade_requests));
        wobs_invalidate(e0->obs, i);
    }
    wobs_index(w0, e0->obs);
    world_env_observe(e0, 0);
    world_env_observe(e0, 1);
    const WobsAgent* oa0 = &e0->obs->agents[0];
    const WobsAgent* oa1 = &e0->obs->agents[1];
    int k01 = -1, k10 = -1;
    for (int k = 0; k < oa0->n_player; k++) if (oa0->player[k] == 1) k01 = k;
    for (int k = 0; k < oa1->n_player; k++) if (oa1->player[k] == 0) k10 = k;
    assert(k01 >= 0 && k10 >= 0);
    assert(e0->agents[0].action_mask[WMASK_PRIMARY + WACT_PLAYER + k01 * WOBS_PLAYER_OPS + 1] == 1);
    assert(e0->agents[0].action_mask[WMASK_PRIMARY + WACT_PLAYER + k01 * WOBS_PLAYER_OPS + 2] == 1);
    /* Agent 0 follows agent 1: redundant Follow for 0->1 and mutual Follow for 1->0 are masked, prayer_combat_ok stays 0. */
    w0->agents[0].ix = (WorldTarget){.handle = 1, .kind = WORLD_TARGET_PLAYER, .op = WORLD_PLAYER_FOLLOW_OP};
    wobs_index(w0, e0->obs);
    world_env_observe(e0, 0);
    world_env_observe(e0, 1);
    assert(e0->agents[0].action_mask[WMASK_PRIMARY + WACT_PLAYER + k01 * WOBS_PLAYER_OPS + 2] == 0);
    assert(e0->agents[1].action_mask[WMASK_PRIMARY + WACT_PLAYER + k10 * WOBS_PLAYER_OPS + 2] == 0);
    assert(e0->agents[0].observations[WOBS_EXT_FLAGS + 3] == 0);
    /* Agent 0 has active Trade request to agent 1: Trade re-click for 0->1 masked, 1->0 still open to accept. */
    w0->agents[0].ix.kind = WORLD_TARGET_NONE;
    world_set_add(&e0->econ.agents[1].trade_requests, 0);
    wobs_index(w0, e0->obs);
    world_env_observe(e0, 0);
    world_env_observe(e0, 1);
    assert(e0->agents[0].action_mask[WMASK_PRIMARY + WACT_PLAYER + k01 * WOBS_PLAYER_OPS + 1] == 0);
    assert(e0->agents[1].action_mask[WMASK_PRIMARY + WACT_PLAYER + k10 * WOBS_PLAYER_OPS + 1] == 1);
    assert(e0->agents[0].observations[WOBS_EXT_FLAGS + 3] == 0);
    wenv_free(&v);
    printf("PASS test_shared_world_masks\n");
}

static void test_quest_milestones_and_seen_hash(void) {
    const OsrsQuestDef* q = &OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER];
    WorldLifeConfig cfg = {.w_level = 10, .quest_step_levels = 0.25};
    OsrsQuestVars qv = {0};
    WorldLife l = {0};
    world_life_quest_init(&l, &qv);
    assert(world_life_quest_milestones(&cfg, &l, &qv) == 0);
    osrs_quest_var_set(&qv, q->progress, 1);
    assert(world_life_quest_milestones(&cfg, &l, &qv) == 0 && l.quest_advances == 1);

    /* Each new intermediate high pays once, including the ninth and later. */
    for (uint32_t stage = 2; stage < q->endstate; stage++) {
        osrs_quest_var_set(&qv, q->progress, stage);
        assert(world_life_quest_milestones(&cfg, &l, &qv) == 2.5);
        osrs_quest_var_set(&qv, q->progress, stage - 1);
        assert(world_life_quest_milestones(&cfg, &l, &qv) == 0);
        osrs_quest_var_set(&qv, q->progress, stage);
        assert(world_life_quest_milestones(&cfg, &l, &qv) == 0 && l.quest_advances == stage);
    }
    osrs_quest_var_set(&qv, q->progress, q->endstate);
    assert(world_life_quest_milestones(&cfg, &l, &qv) == 0 && l.quest_advances == q->endstate);
    osrs_quest_var_set(&qv, q->progress, 1);
    world_life_quest_init(&l, &qv);
    osrs_quest_var_set(&qv, q->progress, q->endstate);
    assert(world_life_quest_milestones(&cfg, &l, &qv) == 0 && l.quest_advances == 1);

    /* Seen-chunk hash distribution for east-west travel at fixed Y */
    WorldLife ls;
    memset(&ls, 0, sizeof(ls));
    for (int i = 0; i < 64; i++) {
        uint32_t k = world_chunk_key(2000 + i * 16, 3200, 0);
        assert(world_seen_add(&ls, k) == 1);
        assert(world_seen_add(&ls, k) == 0);
    }
    assert(ls.n_seen == 64);
    for (int i = 0; i < 64; i++) assert(world_seen_has(&ls, world_chunk_key(2000 + i * 16, 3200, 0)) == 1);
    assert(world_seen_has(&ls, world_chunk_key(2000 + 64 * 16, 3200, 0)) == 0);
    int max_run = 0, cur_run = 0;
    for (int i = 0; i < WORLD_SEEN_CAP * 2; i++) {
        if (ls.seen[i % WORLD_SEEN_CAP]) {
            if (++cur_run > max_run) max_run = cur_run;
        } else {
            cur_run = 0;
        }
    }
    int qmask = 0;
    for (int i = 0; i < WORLD_SEEN_CAP; i++)
        if (ls.seen[i]) qmask |= 1 << (i / (WORLD_SEEN_CAP / 4));
    assert(max_run < 16);
    assert(qmask == 0xF);
    free(ls.seen);
    printf("PASS test_quest_milestones_and_seen_hash (max_run=%d)\n", max_run);
}

static void test_policy_trade_modal(void) {
    const char* ov[] = {"env.seed=905", "env.score_world_every=0", "env.life_ticks=100"};
    WenvVec v = wenv_make(1, 2, 1, ov, 3);
    Env* e = &v.envs[0];
    World* w = e->world;
    world_agent_place(w, 0, 3222, 3218, 0);
    world_agent_place(w, 1, 3223, 3218, 0);
    for (uint32_t i = 0; i < 2; i++) {
        w->agents[i].modal = WORLD_MODAL_NONE;
        w->agents[i].delay_state = WORLD_DELAY_NONE;
        w->agents[i].c.life = WORLD_LIFE_ALIVE;
        wobs_invalidate(e->obs, i);
    }
    we_trade_open(&e->econ, w, 0, 1);
    wobs_index(w, e->obs);
    world_env_observe(e, 0);
    world_env_observe(e, 1);
    wenv_step(&v);
    assert(w->agents[0].modal == WORLD_MODAL_TRADE && w->agents[1].modal == WORLD_MODAL_TRADE);
    assert(e->agents[1].action_mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_DECLINE]);
    e->agents[1].actions[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_TRADE_DECLINE;
    wenv_step(&v);
    assert(w->agents[0].modal == WORLD_MODAL_NONE && w->agents[1].modal == WORLD_MODAL_NONE);
    wenv_free(&v);
}

/* All slots share a policy and gain the same XP. Only slots that clicked should toggle auto-retaliate. */
static void test_policy_actions_and_rewards(void) {
    const char* ov[] = {"env.score_world_every=2", "env.score_agents=8",
                        "env.score_ticks=3", "env.life_ticks=3", "env.w_level=0.75", "env.breadth_levels=0.5"};
    WenvVec v = wenv_make(2, 8, 1, ov, sizeof(ov) / sizeof(*ov));
    assert(v.n_envs == 2 && v.envs[0].kind == WENV_TRAIN && v.envs[1].kind == WENV_SCORE);
    const int skill_byte = WOBS_SKILLS + OSRS_SKILL_WOODCUTTING * WOBS_SKILL_BYTES;
    int initial = v.envs[0].world->agents[0].c.auto_retaliate;
    double paid = 0;
    for (int tick = 0; tick < 3; tick++) {
        for (int i = 0; i < v.n_envs; i++) {
            Env* e = &v.envs[i];
            for (int a = 0; a < 8; a++) {
                Agent* slot = &e->agents[a];
                assert(slot->policy == 0);
                int click = tick == (a & 1);
                assert(!click || slot->action_mask[WMASK_SIDE + WACT_SIDE_RETALIATE]);
                slot->actions[WHEAD_SIDE] = click ? WACT_SIDE_RETALIATE : 0;
                if (tick < 2) {
                    uint32_t gain = OSRS_XP_TENTHS_FOR_LEVEL[tick + 2] - OSRS_XP_TENTHS_FOR_LEVEL[tick + 1];
                    assert(w_stat_advance(e->world, (uint32_t)a, OSRS_SKILL_WOODCUTTING, gain) == 1);
                }
            }
        }
        wenv_step(&v);
        /* The first level gets breadth credit. The second does not. No carry into retirement. */
        float reward = tick == 0 ? 1.0f : tick == 1 ? 0.75f : 0;
        paid += reward;
        for (int i = 0; i < v.n_envs; i++) {
            Env* e = &v.envs[i];
            for (int a = 0; a < 8; a++) {
                const Agent* slot = &e->agents[a];
                const WorldAgent* player = &e->world->agents[a];
                int level = tick == 2 ? 1 : tick + 2;
                assert(slot->policy == 0 && slot->rewards[0] == reward && slot->terminals[0] == (tick == 2));
                assert(player->p.xp_tenths[OSRS_SKILL_WOODCUTTING] == OSRS_XP_TENTHS_FOR_LEVEL[level]);
                assert(slot->observations[skill_byte] == level - 1);
                assert(e->life[a].ret == (tick == 2 ? 0 : paid));
                assert(player->c.auto_retaliate == (initial ^ (tick < 2 && tick >= (a & 1))));
            }
        }
    }
    assert(v.envs[0].log.scored == 0 && v.envs[1].log.scored == 8 && v.envs[1].log.score == 16);
    Dict out = {0};
    puf_log(&v.envs[0].log, &out);
    assert(fabs(dict_get(&out, "episode_return") - paid) < 1e-6);
    assert(fabs(dict_get(&out, "mean_abs_raw_reward") - 1.875 / 3.0) < 1e-6);
    assert(fabs(dict_get(&out, "reward_clip_fraction") - 1.0 / 3.0) < 1e-6);
    assert(!dict_find(&out, "score"));
    assert(dict_get(&out, "d_total_level") == 2);
    assert(dict_get(&out, "skills") == 1 && dict_get(&out, "dom_xp_share") == 1);
    dict_clear(&out);
    wenv_free(&v);
}

/* Same XP, same starting level, different payout schedule. Include the terminal step. */
static void test_xp_payouts(void) {
    const char* ov[] = {"env.life_ticks=200", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 3, 1, ov, 2);
    Env* e = v.envs;
    World* w = e->world;
    double lump = 0, split = 0;
    for (int tick = 1; tick <= 200; tick++) {
        w_stat_advance(w, 1, OSRS_SKILL_THIEVING, 500);
        if (tick == 200) {
            w_stat_advance(w, 0, OSRS_SKILL_THIEVING, 100000);
            for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&w->agents[2].p, s, OSRS_MAX_SKILL_LEVEL);
        }
        wenv_step(&v);
        assert(v.term[0] == (tick == 200) && v.term[1] == (tick == 200));
        assert(v.rew[1] > 0 && (tick == 200 || v.rew[0] == 0));
        lump += v.rew[0];
        split += v.rew[1];
    }
    const double scale = e->cfg.w_level;
    assert(lump > 0 && fabs(lump - split) < 1e-6 * lump);
    assert(fabs(lump / scale - (world_life_fine_level(100000) - 1)) < 1e-5);
    assert(e->log.clipped_ticks == 0 && v.rew[2] > 0 && v.rew[2] < 1);
    assert(fabs(v.rew[2] / scale - (OSRS_MAX_SKILL_LEVEL * OSRS_SKILL_COUNT - 33)) < 1e-3);
    wenv_step(&v);
    assert(!v.rew[0] && !v.rew[1] && !v.rew[2]);
    wenv_free(&v);
}

static void test_fixed_evaluation(void) {
    const char* ov[] = {"env.score_world_every=1", "env.score_agents=8", "env.score_ticks=2", "env.life_ticks=1"};
    WenvVec v = wenv_make(2, 8, 1, ov, sizeof(ov) / sizeof(*ov));
    assert(v.n_envs == 2);
    wenv_step(&v);
    for (int i = 0; i < v.n_envs; i++) {
        Env* e = &v.envs[i];
        assert(e->kind == WENV_SCORE && !e->log.n);
        for (int a = 0; a < 8; a++) assert(e->agents[a].policy == 0 && !e->agents[a].terminals[0]);
    }
    wenv_step(&v);
    for (int i = 0; i < v.n_envs; i++) assert(v.envs[i].log.scored == 8 && v.envs[i].log.episode_length == 16);
    wenv_free(&v);
}

int main(void) {
    test_retire_while_dying_wealth_drop(2, "env.death_penalty=0");
    test_retire_while_dying_wealth_drop(1, "env.death_penalty=0.38");
    test_retrieval_wealth("env.exclude_grave_wealth=1");
    test_retrieval_wealth("env.exclude_grave_wealth=0");
    test_world_env_v8_sanity();
    test_shared_world_masks();
    test_quest_milestones_and_seen_hash();
    test_policy_trade_modal();
    test_policy_actions_and_rewards();
    test_xp_payouts();
    test_fixed_evaluation();
    puts("ALL test_world_v8_env PASSED");
    return 0;
}
