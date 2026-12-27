/* Exploration reward, policy memory, telemetry and death penalties across life boundaries. */
#include "ocean/osrs/tests/world_heads_fixture.h"

static void reward(Env* e, double raw) {
    double before = e->life[0].ret, abs_before = e->tel[0].abs_raw_reward;
    world_env_reward(e, 0);
    assert(fabs(e->tel[0].abs_raw_reward - abs_before - fabs(raw)) < 1e-7);
    double expected = fmax(-1.0, fmin(1.0, raw));
    assert(e->agents[0].rewards[0] == (float)expected);
    assert(fabs((e->life[0].ret - before) - expected) < 1e-7);
}

static void visit(Env* e, uint32_t x, uint32_t y, double raw) {
    e->world->tick++;
    world_agent_place(e->world, 0, x, y, 0);
    reward(e, raw);
}

static void death(Env* e, uint32_t tick, double raw) {
    e->world->tick = tick;
    e->world->tally[0].deaths++;
    reward(e, raw);
}

static void first_events(Env* e) {
    World* w = e->world;
    WorldAgent* a = w->agents;
    WorldTally* y = w->tally;
    const OsrsQuestVarRef xm = OSRS_QUEST_DEFS[OSRS_QUEST_XMARKSTHESPOT].progress;
    assert(e->life->ret == 0 && a->p.base[OSRS_SKILL_MINING] == 1 && osrs_quest_var_get(a->quest, xm) == 0);
    assert(!y->trades && !y->trade_gifts && !y->ge_units_bought);
    w->tick++;
    osrs_quest_var_set(a->quest, xm, 1);
    y->quest_steps++;
    y->empty_trades++;
    reward(e, 0);

    w->tick++;
    world_skill_add_xp(&a->p, OSRS_SKILL_MINING, OSRS_XP_TENTHS_FOR_LEVEL[2]);
    osrs_quest_var_set(a->quest, xm, 2);
    y->quest_steps++;
    y->ge_units_bought++;
    y->trades += 2;
    y->trade_gifts++;
    y->deaths++;
    world_agent_place(w, 0, a->p.x, a->p.y + 16, 0);
    reward(e, 1 + 0.5 + 0.375 + 1 + 2 + 4 - 0.125 + 0.25);
    w->tick++;
    reward(e, 0);

    /* A simultaneous loss brings the level gain back below the clamp. */
    w->tick++;
    world_skill_set_level(&a->p, OSRS_SKILL_MINING, 3);
    world_skill_add_xp(&a->p, OSRS_SKILL_MINING, (OSRS_XP_TENTHS_FOR_LEVEL[4] - OSRS_XP_TENTHS_FOR_LEVEL[3]) / 5);
    y->deaths++;
    reward(e, 1.2 - 0.25);
}

/* Stress the actual Protein ranges, even allowing mutually exclusive events to coincide. */
static void sweep_reward_budget(void) {
    Ini ini = {0};
    puf_ini_load_env(&ini, "osrs_world", 0, NULL);
    for (int i = 0; i < ini.num_sections; i++) {
        Dict* section = &ini.sections[i];
        if (strncmp(section->name, "sweep.env.", 10)) continue;
        double anchor = puf_ini_get(&ini, "env", section->name + 10);
        double lo = dict_get(section, "min"), hi = dict_get(section, "max");
        assert(lo < hi && lo <= anchor && anchor <= hi);
        const char* bound = !strcmp(section->name, "sweep.env.wealth_w0") ? "min" : "max";
        puf_ini_put(&ini, section->name + 6, dict_get_str(section, bound));
    }
    Env env = {0};
    world_env_configure(&env, puf_ini_section(&ini, "env", 0));
    puf_ini_free(&ini);
    const WorldLifeConfig* c = &env.cfg;
    WorldLife life = {0};
    uint32_t xp[OSRS_SKILL_COUNT];
    for (int i = 0; i < OSRS_SKILL_COUNT; i++) xp[i] = OSRS_XP_TENTHS_FOR_LEVEL[OSRS_MAX_SKILL_LEVEL];
    double gain = world_life_reward(c, &life.marks, xp, OSRS_QUEST_QP_MAX, UINT64_MAX);
    WorldTally events = {.ge_units_bought = 1, .trades = 2, .trade_gifts = 1};
    gain += world_life_social_reward(c, &life, &events);
    gain += c->w_level * (c->explore_levels + OSRS_QUEST_CONTENT_COUNT * c->quest_step_levels);
    double loss = world_life_reward(c, &life.marks, xp, OSRS_QUEST_QP_MAX, 0);
    double streak = c->death_penalty * (1 + c->death_streak_mult * (WORLD_DEATH_WINDOW - 1));
    assert(loss < 0 && streak > c->death_penalty && c->death_penalty > 0);
    loss -= c->w_level * streak;
    assert(gain > 0 && (float)gain < 1.0f);
    assert(loss < 0 && (float)loss > -1.0f);
    printf("Protein single-tick reward bounds: [%.8f, %.8f]\n", loss, gain);
}

/* A player acting before a newly arrived leader must see the same last step as one acting after. */
static void follow_at_login(void) {
    const char* ov[] = {"env.score_world_every=0", "env.life_ticks=2"};
    WenvVec v = wenv_make(1, 2, 1, ov, 2);
    Env* e = v.envs;
    World* w = e->world;
    w->next_pid_shuffle = 100;
    for (int first = 0; first < 2; first++) {
        uint32_t f = w->pid_order[first];
        const WobsAgent* oa = &e->obs->agents[f];
        assert(oa->n_player == 1 && oa->player[0] == 1 - f);
        assert(e->agents[f].action_mask[WMASK_PRIMARY + WACT_PLAYER + 2]);
        e->agents[f].actions[WHEAD_PRIMARY] = WACT_PLAYER + 2;
        wenv_step(&v);
        e->agents[f].actions[WHEAD_PRIMARY] = 0;
        const WorldAgent* a = &w->agents[f];
        assert(a->ix.kind == WORLD_TARGET_PLAYER && a->ix.op == WORLD_PLAYER_FOLLOW_OP);
        assert(a->p.x == WORLD_ENV_SPAWN_X - 1 && a->p.y == WORLD_ENV_SPAWN_Y);
        wenv_step(&v);
        assert(v.term[0] && v.term[1]);
    }
    wenv_free(&v);
}

/* A lossless death leaves the introduction pending. An unfinished visit belongs to the account, not its slot. */
static void first_loss_retirement(void) {
    enum { WHIP = 4151 };
    const char* ov[] = {"env.score_world_every=0", "env.life_ticks=100"};
    WenvVec v = wenv_make(1, 1, 1, ov, 2);
    Env* e = v.envs;
    World* w = e->world;
    WorldAgent* a = w->agents;
    const WorldGrave* g = w->combat.graves;
    osrs_obj_inv_clear(&a->inv);
    world_npc_hit_in(a, 0, w->tick + 1, a->p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0);
    for (int i = 0; i < 7; i++) wenv_step(&v);
    assert(!g->n && !a->modal && a->cold->death_intro == WORLD_DEATH_INTRO_PENDING);

    if (!w_inv_add(w, 0, WHIP, 4)) world_abort("test: whips do not fit");
    world_npc_hit_in(a, 0, w->tick + 1, a->p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0);
    for (int i = 0; i < 7; i++) wenv_step(&v);
    assert(g->n == 1 && world_death_intro_active(a) && a->cold->death_intro == WORLD_DEATH_INTRO_TOPICS);
    v.act[WHEAD_IFACE] = WIF_WIN + 2;
    wenv_step(&v);
    v.act[WHEAD_IFACE] = 0;
    for (uint32_t i = 0; i <= WORLD_GRAVE_IDLE_TICKS; i++) wenv_step(&v);
    assert(g->expire_tick - w->tick == WORLD_GRAVE_TICKS && !g->paid && world_grave_fee(g, NULL) > 0);
    assert(a->cold->death_intro == 3 && !v.mask[WMASK_IFACE + WIF_WIN + 2]);

    a->cold->dodgy_used = 9;
    WorldAccount saved = world_account_snapshot(w, 0, e->econ.banks);
    e->life[0].retire_tick = w->tick + 1;
    wenv_step(&v);
    assert(v.term[0] && !g->n && !a->modal && !a->cold->dodgy_used && a->cold->death_intro == WORLD_DEATH_INTRO_PENDING);
    world_account_login(w, 0, &saved, e->econ.banks);
    assert(world_death_intro_active(a) && a->cold->death_intro == 3 && a->cold->dodgy_used == 9);
    wenv_step(&v);
    const int remaining[] = {1, 0, 3};
    for (int i = 0; i < 3; i++) {
        assert(v.mask[WMASK_IFACE + WIF_WIN + remaining[i]]);
        v.act[WHEAD_IFACE] = WIF_WIN + remaining[i];
        wenv_step(&v);
    }
    v.act[WHEAD_IFACE] = 0;
    assert(!a->modal && !a->cold->death_intro);
    saved = world_account_snapshot(w, 0, e->econ.banks);
    world_account_login(w, 0, &saved, e->econ.banks);
    if (!w_inv_add(w, 0, WHIP, 1)) world_abort("test: whip does not fit");
    world_npc_hit_in(a, 0, w->tick + 1, a->p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0);
    for (int i = 0; i < 7; i++) wenv_step(&v);
    assert(g->n == 1 && !a->modal && !a->cold->death_intro && world_grave_fee(g, NULL) > 0);
    wenv_free(&v);
}

/* A second death with nothing to lose preserves the partial claim. Only retirement wipes the slot. */
static void grave_retirement(void) {
    enum { WHIP = 4151, LOGS = 1511 };
    const char* ov[] = {"env.score_world_every=0", "env.life_ticks=100"};
    WenvVec v = wenv_make(1, 2, 1, ov, 2);
    Env* e = v.envs;
    World* w = e->world;
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    WorldOffice* o = w->combat.offices;
    const WorldTally* y = &w->tally[0];
    uint32_t fee = world_grave_fee_item(world_death_value(WHIP));
    assert(fee > 0);
    a->cold->death_intro = 0; /* Returning account, ready to claim immediately. */
    w->combat.has_office = 1;
    o[0].coffer = 2 * fee;
    o[1].coffer = 12345;
    osrs_obj_inv_clear(&a->inv);
    if (!w_inv_add(w, 0, WHIP, 5)) world_abort("test: whips do not fit");
    world_npc_hit_in(a, 0, w->tick + 1, a->p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0);
    for (int i = 0; i < 7; i++) wenv_step(&v);
    uint32_t start = w->tick;
    assert(g->n == 2 && g->started_tick == start && o[0].coffer == 2 * fee && y->grave_chargeable == 1);
    world_agent_place(w, 0, osrs_world_tile_x(g->tile), osrs_world_tile_y(g->tile), 0);
    if (!w_inv_add(w, 0, LOGS, 24)) world_abort("test: logs do not fit");
    wenv_step(&v);
    assert(v.obs[WOBS_SELF_GRAVE] && v.mask[WMASK_PRIMARY + WACT_GRAVE]);
    v.act[WHEAD_PRIMARY] = WACT_GRAVE;
    wenv_step(&v);
    v.act[WHEAD_PRIMARY] = 0;
    assert(w_inv_count(w, 0, WHIP) == 4 && g->n == 1 && g->paid == fee && g->inv_slot[0]);
    assert(!o[0].n && o[0].coffer == fee && y->grave_fees == fee && y->coffer_spent == fee);

    osrs_obj_inv_clear(&a->inv);
    world_npc_hit_in(a, 0, w->tick + 1, a->p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0);
    for (int i = 0; i < 7; i++) wenv_step(&v);
    assert(y->deaths == 2 && y->grave_chargeable == 1 && g->n == 1 && g->paid == fee && o[0].coffer == fee);
    assert(g->started_tick == start && g->expire_tick == start + WORLD_GRAVE_TICKS);

    e->life[0].retire_tick = w->tick + 1;
    wenv_step(&v);
    assert(v.term[0] && !v.term[1] && o[1].coffer == 12345);
    assert(!g->n && !g->value && !g->paid && !g->started_tick && !g->expire_tick && !g->inv_slot[0] && !o[0].coffer);
    assert(!v.obs[WOBS_SELF_GRAVE] && !v.mask[WMASK_PRIMARY + WACT_GRAVE] && a->c.input_tick == w->tick);
    assert(!y->grave_chargeable && !y->grave_fees && !y->coffer_spent && !y->office_fees && !y->grave_expiries && !y->grave_transfers);
    Dict out = {0};
    puf_log(&e->log, &out);
    assert(dict_get(&out, "grave_chargeable") == 1 && dict_get(&out, "grave_fees") == fee && dict_get(&out, "coffer_spent") == fee);
    assert(!dict_get(&out, "office_fees") && !dict_get(&out, "grave_expiries") && !dict_get(&out, "grave_transfers"));
    dict_clear(&out);
    wenv_free(&v);
}

static void collect_from_chest(WorldLoc chest) {
    act[WHEAD_PRIMARY] = loc_class(chest, 1);
    assert(act[WHEAD_PRIMARY]);
    tick();
    UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 5);
    assert(!illegal && AG->ix.kind == WORLD_TARGET_NONE);
}

/* One coin short must leave even a full bag untouched. On payment the held stack frees a slot;
   the chest's own coins cover the rest, and the second visit owes nothing. */
static void retrieval_in_parts(Env* e) {
    enum { WHIP = 4151, LOGS = 1511 };
    puf_reset(e);
    E = e, W = e->world;
    drive(0);
    WorldOffice* o = W->combat.offices;
    WorldBank* bank = W->banks;
    const WorldTally* tally = W->tally;
    uint32_t fee = 2 * world_grave_fee_item(world_death_value(WHIP));
    assert(fee > 300);
    wb_clear(bank);
    osrs_obj_inv_clear(&AG->inv);
    if (!w_inv_add(W, 0, WHIP, 4) || !w_inv_add(W, 0, WORLD_OBJ_COINS, fee - 300)) world_abort("test: chest setup");
    AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WHIP;
    AG->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    world_retrieval_store(W, 0, WORLD_RETRIEVAL_TOA, 0);
    const WorldRetrieval* r = W->combat.retrieval;
    assert(held(WHIP) == 3 && !held(WORLD_OBJ_COINS) && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
    assert(r && r->n == 3 && r->fee == fee && r->value == 2 * world_obj_value(WHIP, 0) - 300);

    W->combat.has_office = 1;
    o->coffer = 100;
    if (!w_inv_add(W, 0, LOGS, 24) || !w_inv_add(W, 0, WORLD_OBJ_COINS, 100) || wb_put(bank, WORLD_OBJ_COINS, 99) != WB_OK)
        world_abort("test: mixed payment setup");
    place_at(3366, 9115, 0);
    WorldLoc chest = world_quest_loc_near(W, AG, TOA_LOC_RETRIEVAL_CHEST, 5);
    if (chest.src == WORLD_NONE32 || !place_by_loc(chest, 3)) world_abort("test: missing reachable retrieval chest");
    collect_from_chest(chest);
    assert(r->n == 3 && r->fee == fee && held(WHIP) == 3 && !tally->retrieval_fees && !tally->coffer_spent);
    assert(o->coffer == 100 && held(WORLD_OBJ_COINS) == 100 && wb_count(bank, WORLD_OBJ_COINS) == 99);

    if (wb_put(bank, WORLD_OBJ_COINS, 1) != WB_OK) world_abort("test: bank top-up");
    collect_from_chest(chest);
    assert(!o->coffer && !held(WORLD_OBJ_COINS) && !wb_count(bank, WORLD_OBJ_COINS));
    assert(held(WHIP) == 4 && r->n == 1 && !r->fee && r->value == world_obj_value(WHIP, 0));

    if (w_inv_del(W, 0, LOGS, 1) != 1) world_abort("test: free one slot");
    collect_from_chest(chest);
    assert(held(WHIP) == 5 && !r->n && !r->value && tally->retrieval_fees == fee && tally->coffer_spent == 100);
}

/* Three NPC deaths after a player hit: exactly 30 seconds, one tick late, and a
   qualifying hit whose attacker retires during the victim's death animation. */
static void pvp_loot_window(void) {
    enum { LOGS = 1511 };
    const char* ov[] = {"env.score_world_every=0", "env.life_ticks=100"};
    WenvVec v = wenv_make(1, 5, 1, ov, 2);
    Env* e = v.envs;
    World* w = e->world;
    for (uint32_t i = 2; i <= 4; i++) {
        WorldAgent* a = &w->agents[i];
        osrs_obj_inv_clear(&a->inv);
        if (!w_inv_add(w, i, LOGS, 4)) world_abort("test: logs do not fit");
        world_out_hit(w, i == 4 ? 1 : 0, WORLD_HIT_PLAYER, i, w->tick + 1, 1);
    }
    wenv_step(&v);
    uint32_t tile = osrs_world_pack_tile(w->agents[2].p.x, w->agents[2].p.y, w->agents[2].plane);
    for (int i = 2; i <= 4; i++)
        world_npc_hit_in(&w->agents[i], 0, w->tick + 50 + (i == 3), 10, ATTACK_STYLE_MELEE, 0);
    for (int i = 0; i < 50; i++) wenv_step(&v);
    assert(w->tally[2].deaths_npc && !w->tally[3].deaths && w->tally[4].deaths_npc);
    e->life[1].retire_tick = w->tick + 1;
    wenv_step(&v);
    assert(v.term[1] && w->tally[3].deaths_npc);
    for (int i = 0; i < WORLD_DEATH_FALL_DELAY + WORLD_DEATH_RESPAWN_DELAY + 2; i++) wenv_step(&v);
    assert(w->tally[0].pks == 1 && !w->tally[1].pks);
    assert(!w->combat.graves[2].n && world_obj_find(w, tile, LOGS, 0) != WORLD_NONE16 && world_obj_find(w, tile, LOGS, 1) == WORLD_NONE16);
    assert(w->combat.graves[3].n == 1 && w->combat.graves[3].obj[0] == LOGS);
    assert(w->combat.graves[4].n == 1 && w->combat.graves[4].obj[0] == LOGS);
    wenv_free(&v);
}

static void freezer_retirement(void) {
    const char* ov[] = {"env.score_world_every=0", "env.life_ticks=100"};
    WenvVec v = wenv_make(1, 3, 1, ov, 2);
    Env* e = v.envs;
    World* w = e->world;
    world_agent_place(w, 0, 3154, 3924, 0);
    for (int i = 1; i < 3; i++) world_agent_place(w, i, 3155, 3924, 0);
    wenv_step(&v);
    world_agent_freeze(w, 1, 8, 0);
    world_agent_freeze(w, 2, 1, 0);
    e->life[0].retire_tick = w->tick + 2;
    wenv_step(&v);
    int west = WACT_WALK + (WOBS_GRID_R - 1) * WOBS_GRID + WOBS_GRID_R;
    assert(e->agents[1].action_mask[WMASK_PRIMARY + west]);
    e->agents[1].actions[WHEAD_PRIMARY] = west;
    wenv_step(&v);
    e->agents[1].actions[WHEAD_PRIMARY] = 0;
    assert(v.term[0] && !v.term[1] && w->agents[1].p.x == 3155);
    assert(w->agents[1].c.q->freeze_immune_until == w->tick + OSRS_FREEZE_IMMUNE_TICKS);
    assert(w->agents[2].c.q->freeze_immune_until == w->tick - 1 + OSRS_FREEZE_IMMUNE_TICKS);
    wenv_step(&v);
    assert(w->agents[1].p.x == 3154);
    wenv_free(&v);
}

/* Retire the target of an engaged Man while he is dying or asleep. In neither case
   can he switch to the new account in the same slot. A surviving contributor gets the kill. */
static void npc_retirement(int sleeping) {
    const char* ov[] = {"env.seed=50", "env.score_world_every=0", "env.life_ticks=1000"};
    WenvVec v = wenv_make(1, 2, 1, ov, 3);
    Env* e = v.envs;
    World* w = e->world;
    for (int i = 0; i < 2; i++) world_agent_place(w, i, 3276, 3187, 0);
    wenv_step(&v);
    const WobsAgent* oa = &e->obs->agents[0];
    int k = 0;
    while (k < oa->n_npc) {
        const WorldNpc* n = &w->npcs[oa->npc[k].idx];
        if (n->x == 3277 && n->y == 3187 && world_npc_attack_op(w, oa->npc[k].idx)) break;
        k++;
    }
    assert(k < oa->n_npc);
    uint32_t npc = oa->npc[k].idx;
    int attack = WACT_NPC + k * WOBS_OPS + world_npc_attack_op(w, npc) - 1;
    assert(v.mask[WMASK_PRIMARY + attack]);
    v.act[WHEAD_PRIMARY] = attack;
    wenv_step(&v);
    v.act[WHEAD_PRIMARY] = 0;
    wenv_step(&v);
    assert(w->combat.npc[npc].target == 0);
    if (sleeping) {
        for (int i = 0; i < 2; i++) world_agent_place(w, i, 3154, 3924, 0);
        assert(!world_npc_active(w, npc));
    } else {
        world_out_hit(w, 1, WORLD_HIT_NPC, npc, w->tick + 1, world_npc_hp(w, npc));
    }
    e->life[0].retire_tick = w->tick + 1;
    wenv_step(&v);
    assert(v.term[0] && !v.term[1]);
    if (sleeping) {
        world_agent_place(w, 0, 3276, 3187, 0);
        wenv_step(&v);
        assert(w->combat.npc[npc].target == WORLD_NO_AGENT && w->npcs[npc].mode == WORLD_NPC_WANDER);
    } else {
        assert(w->npcs[npc].mode == WORLD_NPC_DYING);
        world_agent_place(w, 1, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y, 0);
        assert(!world_npc_active(w, npc));
        for (uint32_t t = 0; t < WORLD_NPC_WAKE_HOME_TICKS; t++) wenv_step(&v);
        world_agent_place(w, 1, 3276, 3187, 0);
        wenv_step(&v);
        assert(w->npcs[npc].mode == WORLD_NPC_DEAD && w->tally[1].kills == 1 && !w->tally[0].kills);
    }
    wenv_free(&v);
}

/* The retiring victim's Retribution can kill its attacker during forced respawn.
   Neither the terminal rewards nor kill credit may depend on the slot order. */
static void terminal_retribution(uint32_t victim, const char* penalty, float expected) {
    const char* ov[] = {"env.seed=810", "env.score_world_every=1", "env.score_agents=2", "env.score_ticks=3",
                        "env.w_level=1", "env.explore_levels=0", "env.wealth_levels=0", penalty};
    WenvVec v = wenv_make(1, 2, 1, ov, sizeof(ov) / sizeof(*ov));
    Env* e = v.envs;
    World* w = e->world;
    uint32_t attacker = 1 - victim;
    world_agent_place(w, victim, 3154, 3924, 0);
    world_agent_place(w, attacker, 3155, 3924, 0);
    world_skill_set_level(&w->agents[victim].p, OSRS_SKILL_PRAYER, 99);
    wenv_step(&v);
    int prayer = WACT_SIDE_PRAYER + OSRS_PRAYER_RETRIBUTION;
    assert(world_can_attack_player(w, victim, attacker) && e->agents[victim].action_mask[WMASK_SIDE + prayer]);
    e->agents[victim].actions[WHEAD_SIDE] = prayer;
    wenv_step(&v);
    e->agents[victim].actions[WHEAD_SIDE] = 0;
    assert(w->agents[victim].c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_RETRIBUTION));
    w->agents[attacker].p.current[OSRS_SKILL_HITPOINTS] = 1;
    world_out_hit(w, attacker, WORLD_HIT_PLAYER, victim, w->tick + 1, w->agents[victim].p.current[OSRS_SKILL_HITPOINTS]);
    wenv_step(&v);
    assert(v.term[0] && v.term[1] && v.rew[0] == expected && v.rew[1] == expected);
    assert(e->log.eval.deaths == 2 && e->log.eval.deaths_pvp == 2 && e->log.pks >= 1);
    Dict out = {0};
    puf_log(&e->log, &out);
    assert(e->log.scored == 2 && dict_get(&out, "score") == 49); /* 98 Prayer levels and one zero. */
    dict_clear(&out);
    wenv_step(&v);
    assert(!v.term[0] && !v.term[1] && !v.rew[0] && !v.rew[1]);
    wenv_free(&v);
}

int main(void) {
    sweep_reward_budget();
    follow_at_login();
    first_loss_retirement();
    grave_retirement();
    pvp_loot_window();
    freezer_retirement();
    npc_retirement(0);
    npc_retirement(1);
    terminal_retribution(0, "env.death_penalty=0.25", -0.25f);
    terminal_retribution(1, "env.death_penalty=1", -1.0f);
    const char* ov[] = {"env.score_world_every=0", "env.life_ticks=5000",
                        "env.w_level=1", "env.wealth_levels=0", "env.explore_levels=0.25",
                        "env.breadth_levels=0.5", "env.quest_step_levels=0.375", "env.qp_levels=0",
                        "env.ge_levels=1", "env.trade_levels=2", "env.cooperation_levels=4",
                        "env.death_penalty=0.125", "env.death_streak_mult=1"};
    WenvVec v = wenv_make(1, 1, 1, ov, sizeof(ov) / sizeof(*ov));
    Env* e = v.envs;
    WorldLife* l = e->life;
    int x = e->world->agents[0].p.x, y = e->world->agents[0].p.y;
    uint8_t* seen = v.obs + WOBS_SELF_SEEN;

    /* Leave the four neighbors untouched until after the budget runs out. Spawn is unique but unpaid. */
    assert(l->n_seen == 1 && l->ret == 0);
    for (int i = 0; i < 384; i++)
        visit(e, x + (i % 16 - 8) * 16, y + (i / 16 + 2) * 16, i < 383 ? 0.25f : 0.0f);
    visit(e, x, y + 16, 0);
    visit(e, x, y, 0);
    visit(e, x, y + 16, 0);
    visit(e, x, y, 0);
    assert(l->n_seen == 386 && l->ret == 383 * 0.25);
    wobs_index(e->world, e->obs);
    for (int pass = 0; pass < 2; pass++) {
        memset(seen, 17, 4);
        world_env_observe(e, 0);
        assert(seen[0] == 255 && !seen[1] && !seen[2] && !seen[3]);
    }

    death(e, 500, -0.125f);
    death(e, 900, -0.250f);
    death(e, 1100, -0.250f); /* 500 expires despite two short gaps. */
    death(e, 1499, -0.375f); /* 900 and 1100 still count. */
    death(e, 2099, -0.125f);
    world_env_retire(e, 0);
    assert(e->log.chunks == 386);
    world_env_spawn(e, 0);
    wobs_index(e->world, e->obs);
    world_env_observe(e, 0);
    assert(l->n_seen == 1 && !seen[0] && !seen[1] && !seen[2] && !seen[3]);
    death(e, 2100, -0.125f);
    visit(e, x, y + 16, 0.25f);
    puf_reset(e);
    assert(l->n_seen == 1 && !seen[0] && !seen[1] && !seen[2] && !seen[3]);
    visit(e, x, y + 16, 0.25f);
    puf_reset(e);
    first_events(e);
    e->world->tick = l->spawn_tick + 4999;
    assert(!world_env_reward(e, 0));
    e->world->tick++;
    assert(world_env_reward(e, 0));
    world_env_retire(e, 0);
    world_env_spawn(e, 0);
    first_events(e);
    retrieval_in_parts(e);
    wenv_free(&v);
    puts("PASS test_world_v17_life");
    return 0;
}
