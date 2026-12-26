#ifndef OSRS_WORLD_RAID_FIXTURE_H
#define OSRS_WORLD_RAID_FIXTURE_H

#include "ocean/osrs/tests/world_boss_fixture.h"

static uint16_t expected_script;

static void raid_fixture_open(uint16_t script) {
    boss_fixture_open();
    expected_script = script;
}

static int raid_fixture_close(void) {
    boss_fixture_close();
    return osrs_test_summary();
}

static inline void unlock_quest(World* w, uint32_t agent, int quest) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[quest];
    osrs_quest_var_set(w->agents[agent].quest, d->progress, d->endstate);
}

static void restore_raid_vitals(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->p.current[OSRS_SKILL_HITPOINTS] = a->p.base[OSRS_SKILL_HITPOINTS];
    a->p.current[OSRS_SKILL_PRAYER] = a->p.base[OSRS_SKILL_PRAYER];
    a->c.toxin = a->c.toxin_level = 0;
}

static void equip_weapon(World* w, uint32_t agent, uint16_t weapon, uint16_t ammo, uint32_t ammo_n) {
    uint32_t charges = (weapon == 12899 || weapon == 22323 || weapon == 27275) ? 2500 : 0;
    equip_charged_weapon(w, agent, weapon, charges, ammo, ammo_n);
}

static inline int inv_slot_of(const World* w, uint32_t agent, uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (w->agents[agent].inv.obj[i] == obj) return i;
    return -1;
}

static inline void attack_if_needed(const World* w, uint32_t agent, uint32_t npc_idx) {
    if (w->agents[agent].ix.kind != WORLD_TARGET_NPC || w->agents[agent].ix.handle != npc_idx)
        attack_npc(agent, npc_idx);
}

static void run_raid_op(World* w, uint32_t agent, WorldTarget t) {
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == expected_script);
    world_run_script(w, agent, sc, &t, 0);
}

static void run_loc_direct(World* w, uint32_t agent, WorldLoc l, uint8_t op, uint16_t use_obj, uint8_t use_slot) {
    run_raid_op(w, agent, (WorldTarget){.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op,
                                      .shape_angle = l.shape_angle, .use_obj = use_obj, .use_slot = use_slot});
}

static inline void run_loc(World* w, uint32_t agent, WorldLoc l, uint8_t op) {
    run_loc_direct(w, agent, l, op, 0, 0);
}

static inline void run_npc_op(World* w, uint32_t agent, uint32_t handle, uint16_t npc_id, uint8_t op) {
    run_raid_op(w, agent, (WorldTarget){.handle = handle, .type = npc_id, .kind = WORLD_TARGET_NPC, .op = op});
}

#endif
