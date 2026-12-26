#ifndef OSRS_WORLD_BOT_FIXTURE_H
#define OSRS_WORLD_BOT_FIXTURE_H

#include "ocean/osrs/tests/world_env_fixture.h"
#include "ocean/osrs_world/world_bot.h"

/* Build after wenv_make has loaded the map and skill indices. */
static inline WbotStatic* wenv_bot_static(void) {
    WbotStatic* bs = wbot_static_create(&world_env_static, world_env_content.skill, world_env_content.other);
    wbot_fields_create(bs);
    return bs;
}

/* Refresh inputs after a test changes positions, inventories or interfaces. */
static inline void wenv_bot_refresh(Env* e) {
    for (int a = 0; a < e->num_agents; a++) wobs_invalidate(e->obs, (uint32_t)a);
    wobs_index(e->world, e->obs);
    for (int a = 0; a < e->num_agents; a++) world_env_observe(e, (uint32_t)a);
}

/* Scripts use the same action buffer as any other policy. The test owns their memory. */
static inline void wenv_bot_act(Env* e, uint32_t a, const WbotStatic* bs, WbotState* bot) {
    Agent* agent = &e->agents[a];
    int act[WHEAD_N];
    wbot_act(bs, bot, e->world, a, agent->observations, agent->action_mask, act);
    for (int h = 0; h < WHEAD_N; h++) {
        assert((unsigned)act[h] < (unsigned)WENV_ACT_SIZES[h]);
        assert(agent->action_mask[WMASK_AT[h] + act[h]]);
        agent->actions[h] = (float)act[h];
    }
}

#endif
