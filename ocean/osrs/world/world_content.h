#ifndef OSRS_WORLD_CONTENT_H
#define OSRS_WORLD_CONTENT_H

#include "world_skill_other.h"
#include "world_life.h"
#include "world_slayer.h"

/* One index per static map. Each attached world owns only its mutable state. */
typedef struct {
    WskIndex* skill;
    WsoIndex* other;
    WcnIndex* construction;
} WorldContentIndex;

static inline WorldContentIndex world_content_index_create(const OsrsWorldStatic* s) {
    world_econ_check_static(s);
    WorldContentIndex ix;
    ix.skill = wsk_index_create(s);
    ix.other = wso_index_create(s);
    ix.construction = wcn_index_create(s);
    return ix;
}

static inline void world_content_index_destroy(WorldContentIndex* ix) {
    wcn_index_destroy(ix->construction);
    wso_index_destroy(ix->other);
    wsk_index_destroy(ix->skill);
}

static inline void world_content_attach(World* w, const WorldContentIndex* ix) {
    wsk_world_attach(w, ix->skill);
    wso_world_attach(w, ix->other);
    wcn_world_attach(w, ix->construction);
}

static inline void world_content_detach(World* w) {
    wcn_world_detach(w);
    wso_world_detach(w);
    wsk_world_detach(w);
}

static inline void world_content_login(World* w, uint32_t agent, const WorldAccount* acct) {
    world_econ_agent_init(w->econ, agent);
    /* Only a replacement needs to clear the previous account's references. */
    if (w->agents[agent].placed) world_account_vacate(w, agent);
    world_account_enter(w, agent, acct, &w->econ->banks[agent]);
    wcn_agent_login(w, agent, &acct->house);
}

/* After world_step, before rewards or observation. */
static inline void world_content_tick(World* w) {
    wsk_world_tick(w);
    wcn_world_tick(w);
}

/* A quest can explicitly yield the click. Resume at the next owner, without rebinding the quest. */
static inline uint16_t world_content_bind_normal(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    uint16_t s = world_skill_target_script(w, t, trigger);
    if (!s) s = world_skill_other_target_script(w, t, trigger);
    if (!s) s = world_construction_target_script(w, t, trigger);
    if (!s) s = world_slayer_target_script(w, t, trigger);
    if (!s) s = world_econ_target_script(t, trigger);
    return s;
}

/* The trainer and agent viewer resolve the same targets, in priority order.
   Bind only by target and trigger. Check mutable player state when running the script. */
static inline uint16_t world_content_bind(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    uint16_t quest = world_quest_target_script(w, t, trigger);
    return quest ? quest : world_content_bind_normal(w, t, trigger);
}

static inline void world_content_run(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    if (world_quest_owns(script)) {
        if (world_quest_script(w, agent, script, t, arg)) return;
        WorldTrigger trigger = script == WORLD_SCRIPT_QUEST_AP ? WORLD_TRIGGER_AP : WORLD_TRIGGER_OP;
        script = world_content_bind_normal(w, t, trigger);
        if (!script) {
            w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
            return;
        }
    }
    if (world_skill_owns(script)) world_skill_script(w, agent, script, t, arg);
    else if (world_skill_other_owns(script)) world_skill_other_script(w, agent, script, t, arg);
    else if (world_construction_owns(script)) world_construction_script(w, agent, script, t, arg);
    else if (world_slayer_owns(script)) world_slayer_script(w, agent, script, t);
    else if (world_econ_owns(script)) world_econ_script(w->econ, w, agent, script, t);
    else {
        fprintf(stderr, "world: content script %u has no owner\n", script);
        abort();
    }
}

#endif
