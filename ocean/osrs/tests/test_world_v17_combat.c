/* Decision-time gear/food opportunities and the source of the fatal hit, not the loot recipient. */
#include "ocean/osrs/tests/world_env_fixture.h"

#define CHECK(cond) do { if (!(cond)) world_abort("test_world_v17_combat: " #cond); } while (0)

static void refresh(Env* e, uint32_t agent) {
    wobs_invalidate(e->obs, agent);
    world_env_observe(e, agent);
}

static void gear_and_food(WenvVec* v) {
    Env* e = v->envs;
    World* w = e->world;
    WorldAgent* a = &w->agents[0];
    const WorldTally* t = &w->tally[0];
    world_skill_set_level(&a->p, OSRS_SKILL_HITPOINTS, 30);
    a->p.current[OSRS_SKILL_HITPOINTS] = 10;
    CHECK(w_inv_add(w, 0, 315, 1));  /* Shrimps */
    CHECK(w_inv_add(w, 0, 1333, 1)); /* Rune scimitar: Attack too low. */
    a->p.food_timer = 1;
    refresh(e, 0);
    world_held_op(w, 0, 0, 1, OSRS_OBJ_NONE, 0);
    CHECK(a->inv.obj[0] == 315 && !t->low_hp_eats);

    /* Wine heals on the food clock but its verb is Drink. */
    WorldAgent* drinker = &w->agents[7];
    drinker->p.current[OSRS_SKILL_HITPOINTS] = 1;
    CHECK(w_inv_add(w, 7, 1993, 1));
    refresh(e, 7);
    CHECK(e->agents[7].action_mask[WMASK_DRINK + 1]);
    e->agents[7].actions[WHEAD_DRINK] = 1;
    wenv_step(v);
    e->agents[7].actions[WHEAD_DRINK] = 0;
    CHECK(drinker->p.current[OSRS_SKILL_HITPOINTS] > 1 && w->tally[7].low_hp_ticks == 1);
    CHECK(!w->tally[7].low_hp_food_ticks && !w->tally[7].low_hp_eat_ready_ticks && !w->tally[7].low_hp_eats);
    CHECK(t->low_hp_ticks == 1 && t->low_hp_food_ticks == 1 && !t->low_hp_eat_ready_ticks);
    CHECK(!t->unarmed_weapon_ready_ticks && !t->armed_ticks && !t->armored_ticks);

    CHECK(w_inv_add(w, 0, 1277, 1)); /* Bronze sword */
    refresh(e, 0);
    CHECK(v->mask[WMASK_EAT + 1] && v->mask[WMASK_EQUIP + 3]);
    v->act[WHEAD_EAT] = 1;
    v->act[WHEAD_EQUIP] = 3;
    wenv_step(v);
    CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 13 && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 1277);
    CHECK(t->unarmed_weapon_ready_ticks == 1 && !t->armed_ticks);
    CHECK(t->low_hp_ticks == 2 && t->low_hp_food_ticks == 2 && t->low_hp_eat_ready_ticks == 1 && t->low_hp_eats == 1);

    /* The regular food is still blocked; the second slot is on the independent combo clock. */
    a->p.current[OSRS_SKILL_HITPOINTS] = 9;
    osrs_obj_inv_clear(&a->inv);
    CHECK(w_inv_add(w, 0, 13441, 1)); /* Anglerfish can overheal at respawn. */
    CHECK(w_inv_add(w, 0, 3144, 1)); /* Cooked karambwan */
    CHECK(w_inv_add(w, 0, 1155, 1)); /* Bronze full helm */
    refresh(e, 0);
    CHECK(!v->mask[WMASK_EAT + 1] && v->mask[WMASK_EAT + 2] && v->mask[WMASK_EQUIP + 3]);
    v->act[WHEAD_EAT] = 2;
    v->act[WHEAD_EQUIP] = 3;
    wenv_step(v);
    CHECK(t->low_hp_ticks == 3 && t->low_hp_food_ticks == 3 && t->low_hp_eat_ready_ticks == 2 && t->low_hp_eats == 2);
    CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 27 && t->armed_ticks == 1 && !t->armored_ticks);
    memset(v->act, 0, sizeof(float) * NUM_ATNS);
    world_npc_hit_in(a, 0, w->tick + 1, 27, ATTACK_STYLE_MELEE, 0);
    wenv_step(v);
    CHECK(t->armed_ticks == 2 && t->armored_ticks == 1 && t->low_hp_ticks == 3);
    CHECK(a->c.life == WORLD_LIFE_DYING);
    for (int i = 0; i < WORLD_DEATH_FALL_DELAY + WORLD_DEATH_RESPAWN_DELAY + 2; i++) wenv_step(v);
    CHECK(a->c.life == WORLD_LIFE_ALIVE && v->mask[WMASK_EAT + 1]);
    CHECK(!v->obs[WOBS_SELF_POTION_TIMER] && !a->p.karambwan_timer);
    v->act[WHEAD_EAT] = 1;
    wenv_step(v);
    v->act[WHEAD_EAT] = 0;
    CHECK(a->p.current[OSRS_SKILL_HITPOINTS] > a->p.base[OSRS_SKILL_HITPOINTS] && !w_inv_count(w, 0, 13441));
}

static void fatal_sources(WenvVec* v) {
    World* w = v->envs->world;
    WorldTally* t = w->tally;
    for (uint32_t i = 1; i <= 6; i++) {
        w->agents[i].p.current[OSRS_SKILL_HITPOINTS] = 3;
        world_out_hit(w, 0, WORLD_HIT_PLAYER, i, w->tick + 1, 1);
    }
    wenv_step(v);
    for (uint32_t i = 1; i <= 6; i++) CHECK(world_pvp_killer(w, i) == 0 && !t[i].deaths);

    /* Same two queues, different fatal hit. Later damage to an already-zero player cannot take credit. */
    world_npc_hit_in(&w->agents[1], 0, w->tick + 1, 2, ATTACK_STYLE_MELEE, 0);
    world_npc_hit_in(&w->agents[2], 0, w->tick + 1, 1, ATTACK_STYLE_MELEE, 0);
    for (uint32_t i = 1; i <= 2; i++) world_out_hit(w, 0, WORLD_HIT_PLAYER, i, w->tick + 1, 2);
    w_delay(w, 3, SKILL_PICKPOCKET_HIT_DELAY, WSO_S_STUN_HIT, &WORLD_NO_TARGET, 5);
    world_npc_hit_in(&w->agents[4], 0, w->tick + 1, 1, ATTACK_STYLE_MELEE, 0);
    world_toxin_poison_agent(w, 4, 20);
    CHECK(world_boss_damage_agent(w, 5, 5, 0, 0) == 2);
    CHECK(world_boss_damage_agent(w, 5, 5, 0, 0) == 0);
    world_skill_other_script(w, 6, WSO_S_STUN_HIT, &WORLD_NO_TARGET, 1);
    w_self_hit(w, 6, 1);
    wenv_step(v);
    CHECK(t[1].deaths_npc == 1 && t[2].deaths_pvp == 1 && t[3].deaths == 0);
    CHECK(t[4].deaths_other == 1 && t[5].deaths_npc == 1 && t[6].deaths_other == 1);
    uint32_t dying_low_ticks = t[1].low_hp_ticks;
    const uint8_t* hits = v->envs->agents[3].observations + WOBS_EXT_HITS;
    CHECK(!hits[0] && !hits[1]);
    wenv_step(v);
    CHECK(t[3].deaths_pickpocket == 1 && t[1].low_hp_ticks == dying_low_ticks);
    CHECK(hits[0] == wobs_log8_u64(v->envs->obs->st, 2) && hits[1] == 170 && !hits[2] && !hits[3]);
    wenv_step(v);
    CHECK(!hits[0] && !hits[1] && !hits[2] && !hits[3]);
    for (uint32_t i = 1; i <= 6; i++) {
        CHECK(t[i].deaths == 1);
        CHECK(t[i].deaths_npc + t[i].deaths_pvp + t[i].deaths_pickpocket + t[i].deaths_other == 1);
    }
}

static uint32_t man_spawn(const World* w) {
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        const WorldNpc* n = &w->npcs[i];
        if (n->x == 3277 && n->y == 3187 && n->plane == 0 && world_npc_attack_op(w, i)) return i;
    }
    world_abort("test_world_v17_combat: missing Man");
    return WORLD_NONE32;
}

static void pickpocket_deaths(void) {
    const char* over[] = {"env.seed=50", "env.score_world_every=0", "env.life_ticks=500000",
                          "env.w_level=1", "env.wealth_levels=0", "env.explore_levels=0",
                          "env.death_penalty=0.125", "env.death_streak_mult=1"};
    WenvVec v = wenv_make(1, 1, 1, over, sizeof(over) / sizeof(*over));
    World* w = v.envs->world;
    WorldAgent* a = w->agents;
    const WorldTally* t = w->tally;
    const WobsAgent* oa = v.envs->obs->agents;
    uint32_t npc = man_spawn(w);
    w->npcs[npc].flags |= WORLD_NPC_SCRIPTED; /* Hold the target still across both visits. */
    WorldTarget target = {.handle = npc, .type = world_npc_type(w, npc), .kind = WORLD_TARGET_NPC, .op = 1};
    while (target.op <= WOBS_OPS && world_target_script(w, &target, WORLD_TRIGGER_OP) != WSO_S_PICK) target.op++;
    CHECK(target.op <= WOBS_OPS);
    osrs_obj_inv_clear(&a->inv);
    CHECK(w_inv_add(w, 0, 315, 1));
    world_skill_set_level(&a->p, OSRS_SKILL_THIEVING, 2);
    uint32_t xp = a->p.xp_tenths[OSRS_SKILL_THIEVING];
    CHECK(xp > 0);
    uint32_t first = 0;
    for (uint32_t death = 1; death <= 2; death++) {
        world_agent_place(w, 0, 3276, 3187, 0);
        a->p.current[OSRS_SKILL_HITPOINTS] = 1;
        wenv_step(&v);
        int k = 0;
        while (k < oa->n_npc && oa->npc[k].idx != npc) k++;
        CHECK(k < oa->n_npc);
        int pick = WACT_NPC + k * WOBS_OPS + target.op - 1;
        CHECK(v.mask[WMASK_PRIMARY + pick] && v.mask[WMASK_EAT + 1]);
        v.act[WHEAD_PRIMARY] = pick;
        wenv_step(&v);
        v.act[WHEAD_PRIMARY] = 0;
        CHECK(v.obs[WOBS_SELF_DELAY] && !v.mask[WMASK_EAT + 1] && t->pick_rolls == death - 1);
        CHECK(!v.rew[0] && !v.term[0] && t->deaths == death - 1);

        /* Choose the top byte roll for the scheduled attempt, without reproducing the success threshold. */
        while (world_rng_below(world_rng(w->seed, a->delayed_until, 0, WORLD_RNG_CONTENT + WSO_RNG_ROLL),
                               UINT8_MAX + 1u) != UINT8_MAX) w->seed++;
        wenv_step(&v);
        CHECK(t->pick_rolls == death && !t->pick_successes);
        for (int i = 0; i <= SKILL_PICKPOCKET_HIT_DELAY; i++) {
            CHECK(v.obs[WOBS_SELF_DELAY] && !v.mask[WMASK_EAT + 1] && a->p.current[OSRS_SKILL_HITPOINTS] == 1);
            CHECK(t->deaths == death - 1 && !v.rew[0] && !v.term[0]);
            wenv_step(&v);
        }
        CHECK(a->c.life == WORLD_LIFE_DYING && t->deaths == death && t->deaths_pickpocket == death);
        if (death == 1) first = w->tick;
        CHECK(w->tick - first < WORLD_DEATH_WINDOW && !v.term[0]);
        CHECK(v.rew[0] == (death == 1 ? -0.125f : -0.25f));
        while (a->c.life == WORLD_LIFE_DYING) {
            CHECK(w->tick - first < WORLD_DEATH_WINDOW);
            wenv_step(&v);
            CHECK(!v.rew[0] && !v.term[0] && t->deaths == death);
        }
        CHECK(a->c.life == WORLD_LIFE_ALIVE && a->p.current[OSRS_SKILL_HITPOINTS] == a->p.base[OSRS_SKILL_HITPOINTS]);
        CHECK(a->p.xp_tenths[OSRS_SKILL_THIEVING] == xp);
    }
    wenv_free(&v);
}

/* Four legal melee swings on a 7 HP Man, in landing order: 3, 1, 4, 5.
   The first and third each take 3 HP. The last attack never lands. */
static void contested_drop(void) {
    const char* over[] = {"env.seed=50", "env.score_world_every=0", "env.life_ticks=500000"};
    WenvVec v = wenv_make(1, 32, 1, over, 3);
    Env* e = v.envs;
    World* w = e->world;
    uint32_t npc = man_spawn(w);
    CHECK(world_npc_hp(w, npc) == 7);
    for (int a = 0; a < v.n_agents; a++) {
        world_skill_set_level(&w->agents[a].p, OSRS_SKILL_ATTACK, 40);
        world_skill_set_level(&w->agents[a].p, OSRS_SKILL_STRENGTH, 40);
        world_agent_place(w, a, 3276, 3187, 0);
    }
    wenv_step(&v);
    const int attackers[] = {25, 19, 22, 2};
    for (int j = 0; j < 4; j++) {
        int a = attackers[j];
        const WobsAgent* oa = &e->obs->agents[a];
        int k = 0;
        while (k < oa->n_npc && oa->npc[k].idx != npc) k++;
        CHECK(k < oa->n_npc);
        int attack = WACT_NPC + k * WOBS_OPS + world_npc_attack_op(w, npc) - 1;
        CHECK(e->agents[a].action_mask[WMASK_PRIMARY + attack]);
        e->agents[a].actions[WHEAD_PRIMARY] = attack;
    }
    wenv_step(&v);
    CHECK(world_hero(w, npc) == WORLD_NO_AGENT);
    memset(v.act, 0, (size_t)v.n_agents * NUM_ATNS * sizeof(float));
    wenv_step(&v);
    CHECK(world_hero(w, npc) == 25 && w->npcs[npc].mode == WORLD_NPC_DYING);
    for (int i = 0; i < 5; i++) wenv_step(&v);
    for (int a = 0; a < v.n_agents; a++) CHECK(w->tally[a].kills == (a == 25));
    int drops = 0;
    for (uint32_t k = 0; k < w->obj_used; k++) {
        const WorldObj* obj = &w->objs[k];
        if (obj->obj == OSRS_OBJ_NONE || obj->owner == WORLD_NO_OWNER) continue;
        CHECK(obj->owner == 25);
        drops++;
    }
    CHECK(drops > 0);
    wenv_free(&v);
}

static void crowded_hits(void) {
    WenvVec v = wenv_make(1, 2048, 1, NULL, 0);
    Env* e = v.envs;
    World* w = e->world;
    for (int a = 0; a < v.n_agents; a++) {
        world_combat_event_landing_cue(w, a, WORLD_ENTITY_NPC, WORLD_SWING_RANGED, 0, 0, w->tick + 2, WORLD_CUE_RANGED);
        w_self_hit(w, a, 1);
    }
    wobs_index(w, e->obs);
    for (int a = 0; a < v.n_agents; a++) {
        world_env_observe(e, a);
        const uint8_t* hits = e->agents[a].observations + WOBS_EXT_HITS;
        CHECK(hits[0] == wobs_log8_u64(e->obs->st, 1) && hits[1] == 170 && !hits[2] && !hits[3]);
    }
    wenv_free(&v);
}

int main(void) {
    const char* over[] = {"env.life_ticks=100", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 8, 1, over, 2);
    for (int i = 0; i < v.n_agents; i++) {
        WorldAgent* a = &v.envs->world->agents[i];
        a->c.auto_retaliate = 0;
        osrs_obj_inv_clear(&a->inv);
        osrs_obj_worn_clear(&a->worn);
    }
    wobs_index(v.envs->world, v.envs->obs);
    gear_and_food(&v);
    fatal_sources(&v);
    wenv_free(&v);
    pickpocket_deaths();
    contested_drop();
    crowded_hits();
    puts("v17 combat telemetry passed");
    return 0;
}
