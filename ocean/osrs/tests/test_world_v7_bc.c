/* Native buffer regressions:
   - puf_step determinism (1T vs 4T vs 32T) with active cross-world GE offers, GE modals & retirements
   - Bot fixes: wbot_buy & wbot_shop_buy full-inv (non-stackable waterskin4), wbot_flee food guard, wbot_runes & wbot_agility plane 1/2 unstick
   - truly_idle excludes WORLD_DELAY_ACTIVE, queued jobs (queue_n > 0), and action_delay stuns/cooldowns */
#include "ocean/osrs/tests/world_bot_fixture.h"
#include "ocean/osrs/tests/world_ge_fixture.h"
#include <pthread.h>

/* Each trainer buffer has its own pthread and OpenMP team. Play through a retirement with
   enough agents for route presolving and more workers than worlds, then compare to serial play. */
static void* play_buffer(void* arg) {
    WenvVec* v = (WenvVec*)arg;
    for (uint32_t t = 0; t < 12; t++) {
        wenv_policy(v, 702, t, 0.6);
        for (int i = 0; i < v->n_envs; i++) {
            Env* env = &v->envs[i];
            Agent* peer = &env->agents[env->num_agents - 1];
            memset(peer->actions, 0, NUM_ATNS * sizeof(float));
        }
        wenv_step(v);
        if (t == 2) {
            for (int i = 0; i < v->n_envs; i++) {
                Env* e = &v->envs[i];
                assert(wm_slot(&e->econ.ge, e->num_agents - 1, 0)->done == 3);
            }
        }
        if (t == 6) {
            for (int i = 0; i < v->n_agents; i++) assert(v->term[i]);
        }
    }
    return NULL;
}

static void test_buffer_teams(void) {
    const char* ov[] = {"env.seed=703", "env.life_ticks=7"};
    uint64_t io[2], sim[2][4];
    for (int parallel = 0; parallel < 2; parallel++) {
        int starts[2], counts[2];
        WenvVec v = wenv_make_buffers(4, 96, parallel ? 9 : 1, 2, starts, counts, ov, 2);
        assert(starts[0] == 0 && starts[1] == 2 && counts[0] == 2 && counts[1] == 2);
        assert(v.envs[0].market != v.envs[2].market);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < i; j++) assert(v.envs[i].seed != v.envs[j].seed);
            seed_ge_offer(&v.envs[i], 0, (i & 1) ? WM_BUY : WM_SELL, 1511, 3, 100);
        }
        WenvVec teams[2];
        for (int b = 0; b < 2; b++) {
            int offset = b * v.n_agents / 2;
            teams[b] = (WenvVec){.envs = v.envs + starts[b], .n_envs = counts[b], .n_agents = v.n_agents / 2,
                                 .threads = v.threads, .act = v.act + offset * NUM_ATNS, .term = v.term + offset,
                                 .mask = v.mask + offset * WMASK_SIZE};
        }
        if (parallel) {
            pthread_t thread;
            if (pthread_create(&thread, NULL, play_buffer, &teams[1])) world_abort("cannot start second buffer");
            play_buffer(&teams[0]);
            if (pthread_join(thread, NULL)) world_abort("cannot join second buffer");
        } else {
            play_buffer(&teams[0]);
            play_buffer(&teams[1]);
        }
        io[parallel] = wenv_hash(&v);
        for (int e = 0; e < 4; e++) sim[parallel][e] = wenv_world_hash(v.envs[e].world);
        wenv_free(&v);
    }
    assert(io[0] == io[1] && !memcmp(sim[0], sim[1], sizeof(sim[0])));
}

static void test_vec_step_1barrier_determinism_ge(void) {
    const char* ov_open[] = {"env.seed=701", "env.score_world_every=8", "env.score_agents=2", "env.score_ticks=50", "env.life_ticks=50"};
    WenvVec v1 = wenv_make(32, 2, 1, ov_open, 5);
    WenvVec v4 = wenv_make(32, 2, 4, ov_open, 5);
    WenvVec v32 = wenv_make(32, 2, 32, ov_open, 5);
    const uint16_t logs = 1511, oak = 1521;

    WenvVec* vecs[3] = {&v1, &v4, &v32};
    for (uint32_t t = 0; t < 80; t++) {
        for (int vi = 0; vi < 3; vi++) {
            WenvVec* vv = vecs[vi];
            wenv_policy(vv, 707, t, 0.85);
            for (int i = 0; i < 8; i++) {
                Env* e = &vv->envs[i];
                if (e->kind != WENV_TRAIN) continue;
                /* The first player acts randomly; the second leaves the funded orders in place. */
                memset(e->agents[1].actions, 0, NUM_ATNS * sizeof(float));
                if (t == 5 || t == 25 || t == 55)
                    seed_ge_offer(e, t == 25 ? 1 : 0, (i & 1) ? WM_BUY : WM_SELL, (i & 2) ? oak : logs, 3, (i & 1) ? 200 : 10);
            }
            wenv_step(vv);
            /* The first pair must fill on each round, including after both accounts retire. */
            if (t == 7 || t == 27 || t == 57)
                for (int i = 0; i < 2; i++) assert(wm_slot(&vv->envs[i].econ.ge, 1, t == 27 ? 1 : 0)->done == 3);
        }
    }
    assert(wenv_hash(&v1) == wenv_hash(&v4));
    assert(wenv_hash(&v1) == wenv_hash(&v32));
    for (int e = 0; e < v1.n_envs; e++) {
        uint64_t h1 = wenv_world_hash(v1.envs[e].world);
        assert(h1 == wenv_world_hash(v4.envs[e].world));
        assert(h1 == wenv_world_hash(v32.envs[e].world));
    }
    wenv_free(&v1);
    wenv_free(&v4);
    wenv_free(&v32);

    /* Cross-world GE clearing with the GE modal open during obs */
    const char* ov_l2l[] = {"env.seed=702", "env.score_world_every=0", "env.life_ticks=50"};
    WenvVec l1 = wenv_make(8, 2, 1, ov_l2l, 3);
    WenvVec l4 = wenv_make(8, 2, 4, ov_l2l, 3);
    WenvVec l8 = wenv_make(8, 2, 8, ov_l2l, 3);
    WenvVec* lvecs[3] = {&l1, &l4, &l8};
    for (int vi = 0; vi < 3; vi++) {
        for (int e = 0; e < 8; e++) {
            Env* env = &lvecs[vi]->envs[e];
            env->world->agents[1].modal = WORLD_MODAL_GE;
            seed_ge_offer(env, 0, (e & 1) ? WM_BUY : WM_SELL, logs, 5, 100);
        }
    }
    for (int t = 0; t < 5; t++) {
        memset(l1.act, 0, sizeof(float) * (size_t)l1.n_agents * NUM_ATNS);
        memset(l4.act, 0, sizeof(float) * (size_t)l4.n_agents * NUM_ATNS);
        memset(l8.act, 0, sizeof(float) * (size_t)l8.n_agents * NUM_ATNS);
        wenv_step(&l1);
        wenv_step(&l4);
        wenv_step(&l8);
    }
    for (int e = 0; e < 8; e++) {
        assert(wm_slot(&l1.envs[e].econ.ge, 1, 0)->done == 5);
        assert(wenv_world_hash(l1.envs[e].world) == wenv_world_hash(l4.envs[e].world));
        assert(wenv_world_hash(l1.envs[e].world) == wenv_world_hash(l8.envs[e].world));
    }
    assert(wenv_hash(&l1) == wenv_hash(&l4) && wenv_hash(&l1) == wenv_hash(&l8));
    wenv_free(&l1);
    wenv_free(&l4);
    wenv_free(&l8);
    printf("PASS test_vec_step_1barrier_determinism_ge\n");
}

static void step_single_bot(WenvVec* v, const WbotStatic* bs, WbotState* b) {
    wenv_bot_act(&v->envs[0], 0, bs, b);
    wenv_step(v);
}

static void test_wbot_buy_and_shop_buy_full_inv(void) {
    const char* ov[] = {"env.seed=704", "env.score_world_every=0", "env.life_ticks=1000"};
    WenvVec v = wenv_make(1, 1, 1, ov, 3);
    WbotStatic* bs = wenv_bot_static();
    WbotState b;

    /* 1. wbot_buy with 28/28 full inv next to Bob's Brilliant Axes: drops junk and buys bronze axe */
    World* w = v.envs[0].world;
    WorldAgent* a = &w->agents[0];
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = OSRS_OBJ_NONE, a->inv.count[i] = 0;
    a->inv.obj[0] = WORLD_ENV_COINS, a->inv.count[0] = 200;
    for (int i = 1; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = 1511, a->inv.count[i] = 1;
    a->inv.rev = osrs_rev_next(a->inv.rev);
    w_teleport(w, 0, osrs_world_pack_tile(3232, 3203, 0));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    int bought = 0;
    for (int t = 0; t < 40; t++) {
        step_single_bot(&v, bs, &b);
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
            if (a->inv.obj[i] != OSRS_OBJ_NONE && (bs->obj[a->inv.obj[i]] & WBOT_OBJ_AXE)) bought = 1;
        if (bought) break;
    }
    assert(bought && w->tally[0].opens[WORLD_MODAL_SHOP] <= 2);

    /* 2. wbot_buy when ALREADY in WORLD_MODAL_SHOP with full inv closes shop instead of clicking primary */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    a = &w->agents[0];
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = OSRS_OBJ_NONE, a->inv.count[i] = 0;
    a->inv.obj[0] = WORLD_ENV_COINS, a->inv.count[0] = 200;
    for (int i = 1; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = 1511, a->inv.count[i] = 1;
    a->inv.rev = osrs_rev_next(a->inv.rev);
    w_teleport(w, 0, osrs_world_pack_tile(3232, 3203, 0));
    a->modal = WORLD_MODAL_SHOP;
    v.envs[0].econ.agents[0].shop = bs->seller[0].shop;
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_WOODCUT);
    wenv_bot_act(&v.envs[0], 0, bs, &b);
    assert(v.act[WHEAD_PRIMARY] == 0 && v.act[WHEAD_IFACE] == WIF_BTN + WOBS_BTN_CLOSE);
    wenv_step(&v);
    assert(a->modal == WORLD_MODAL_NONE);

    /* 3. wbot_shop_buy for non-stackable waterskin4 with 28/28 full inv already holding 1 waterskin4 */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    a = &w->agents[0];
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = OSRS_OBJ_NONE, a->inv.count[i] = 0;
    a->inv.obj[0] = WORLD_ENV_COINS, a->inv.count[0] = 500;
    a->inv.obj[1] = bs->shantay_pass, a->inv.count[1] = 1;
    a->inv.obj[2] = bs->waterskin4, a->inv.count[2] = 1;
    for (int i = 3; i < 7; i++) a->inv.obj[i] = wbot_obj_named("shrimp"), a->inv.count[i] = 1;
    for (int i = 7; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = 1511, a->inv.count[i] = 1;
    a->inv.rev = osrs_rev_next(a->inv.rev);
    w_teleport(w, 0, osrs_world_pack_tile(3304, 3124, 0));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_HUNTER);
    int skins = 0;
    for (int t = 0; t < 80; t++) {
        step_single_bot(&v, bs, &b);
        skins = 0;
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) skins += a->inv.obj[i] == bs->waterskin4;
        if (skins >= 5) break;
    }
    assert(skins >= 5 && osrs_obj_inv_count(&a->inv, bs->shantay_pass) >= 1);

    wbot_static_free(bs);
    wenv_free(&v);
    printf("PASS test_wbot_buy_and_shop_buy_full_inv\n");
}

static void test_wbot_flee_and_plane1_unstick(void) {
    const char* ov[] = {"env.seed=705", "env.score_world_every=0", "env.life_ticks=1000"};
    WenvVec v = wenv_make(1, 1, 1, ov, 3);
    WbotStatic* bs = wenv_bot_static();
    WbotState b;

    /* 1. wbot_flee must NOT flee at > half HP when holding food, MUST flee with 0 food */
    World* w = v.envs[0].world;
    WorldAgent* a = &w->agents[0];
    w_teleport(w, 0, osrs_world_pack_tile(2884, 9820, 0));
    /* Find a nearby Skeleton (high combat level) in Taverley Dungeon */
    uint32_t skel = WORLD_NONE32;
    for (uint32_t i = 0; i < w->npc_count; i++) {
        const WorldNpc* n = &w->npcs[i];
        if (n->mode == WORLD_NPC_DYING || n->plane != 0) continue;
        uint16_t nid = world_npc_spawn(w, i)->npc;
        if (wbot_cheb(n->x, n->y, 2884, 9820) <= 10 && osrs_npc_has_def(nid) && OSRS_NPC_DEFS[osrs_npc_def_index(nid)].combat_level >= 15) {
            skel = i;
            break;
        }
    }
    assert(skel != WORLD_NONE32);
    w_teleport(w, 0, osrs_world_pack_tile((uint32_t)w->npcs[skel].x, (uint32_t)w->npcs[skel].y, 0));
    w->npcs[skel].mode = WORLD_NPC_COMBAT;
    w->combat.npc[skel].target = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = OSRS_OBJ_NONE, a->inv.count[i] = 0;
    for (int i = 0; i < 6; i++) a->inv.obj[i] = wbot_obj_named("shrimp"), a->inv.count[i] = 1;
    a->inv.rev = osrs_rev_next(a->inv.rev);
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_HERBLORE);
    wenv_bot_act(&v.envs[0], 0, bs, &b);
    assert(!b.fleeing);
    /* Remove all food -> must flee */
    for (int i = 0; i < 6; i++) a->inv.obj[i] = OSRS_OBJ_NONE, a->inv.count[i] = 0;
    a->inv.rev = osrs_rev_next(a->inv.rev);
    wenv_bot_refresh(&v.envs[0]);
    wenv_bot_act(&v.envs[0], 0, bs, &b);
    assert(b.fleeing);

    /* 2. wbot_runes on Lumbridge Castle plane 1 descends to plane 0 instead of deadlocking */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    a = &w->agents[0];
    w_teleport(w, 0, osrs_world_pack_tile(3210, 3224, 1));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_RUNES);
    for (int t = 0; t < 100 && a->plane != 0; t++) step_single_bot(&v, bs, &b);
    assert(a->plane == 0);

    /* 3. wbot_agility on Lumbridge Castle plane 1 descends to plane 0, while Draynor roof stays agility: roof */
    puf_reset(&v.envs[0]);
    w = v.envs[0].world;
    a = &w->agents[0];
    w_teleport(w, 0, osrs_world_pack_tile(3210, 3224, 1));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_AGILITY);
    for (int t = 0; t < 100 && a->plane != 0; t++) step_single_bot(&v, bs, &b);
    assert(a->plane == 0);

    w_teleport(w, 0, osrs_world_pack_tile(3102, 3279, 3));
    wenv_bot_refresh(&v.envs[0]);
    wbot_init(bs, &b, WBOT_AGILITY);
    wenv_bot_act(&v.envs[0], 0, bs, &b);
    assert(b.doing && !strcmp(b.doing, "agility: roof"));

    wbot_static_free(bs);
    wenv_free(&v);
    printf("PASS test_wbot_flee_and_plane1_unstick\n");
}

static void test_truly_idle_excludes_delays_and_queues(void) {
    const char* ov[] = {"env.seed=706", "env.score_world_every=0", "env.life_ticks=200"};
    WenvVec v = wenv_make(1, 1, 1, ov, 3);
    Env* e = &v.envs[0];
    World* w = e->world;
    memset(v.act, 0, sizeof(float) * NUM_ATNS);

    /* 1. WORLD_DELAY_ACTIVE (10 ticks) -> 0 truly_idle during delay */
    uint32_t before = e->tel[0].truly_idle;
    w_delay(w, 0, 9, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
    for (int t = 0; t < 10; t++) wenv_step(&v);
    assert(e->tel[0].truly_idle == before);

    /* 2. Queued skill job (queue_n > 0 for 8 ticks) -> 0 truly_idle while queued */
    before = e->tel[0].truly_idle;
    w_queue_at(w, 0, WORLD_QUEUE_WEAK, WSO_S_WAIT, w->tick + 8, 0);
    assert(w->agents[0].queue_n == 1);
    for (int t = 0; t < 7; t++) wenv_step(&v);
    assert(e->tel[0].truly_idle == before);
    wenv_step(&v); /* tick where queue fires */

    /* 3. Thieving stun / action_delay (8 ticks) -> 0 truly_idle while action_delay > tick + 1 */
    before = e->tel[0].truly_idle;
    w_set_action_delay(w, 0, 8);
    for (int t = 0; t < 7; t++) wenv_step(&v);
    assert(e->tel[0].truly_idle == before);
    /* Next tick action_delay == next_tick -> expires, counts as truly_idle on noop */
    wenv_step(&v);
    assert(e->tel[0].truly_idle == before + 1);

    /* 4. Normal free standing still -> increments truly_idle every tick */
    before = e->tel[0].truly_idle;
    for (int t = 0; t < 5; t++) wenv_step(&v);
    assert(e->tel[0].truly_idle == before + 5);

    wenv_free(&v);
    printf("PASS test_truly_idle_excludes_delays_and_queues\n");
}

int main(void) {
    test_vec_step_1barrier_determinism_ge();
    test_buffer_teams();
    test_wbot_buy_and_shop_buy_full_inv();
    test_wbot_flee_and_plane1_unstick();
    test_truly_idle_excludes_delays_and_queues();
    printf("ALL test_world_v7_bc PASSED\n");
    return 0;
}
