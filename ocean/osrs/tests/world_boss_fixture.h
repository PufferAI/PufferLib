#ifndef OSRS_WORLD_BOSS_FIXTURE_H
#define OSRS_WORLD_BOSS_FIXTURE_H

#include "ocean/osrs/tests/world_engine_only.h"
#include "ocean/osrs/tests/osrs_test_check.h"
#define C(cond) CHECK(#cond, cond)

static OsrsWorldStatic boss_map;
static const OsrsWorldStatic* const S = &boss_map;
static WorldScratch* boss_scratch;
static WorldInput IN[WORLD_MAX_AGENTS];

static void boss_fixture_open(void) {
    boss_map = osrs_world_open(osrs_world_bin_path());
    boss_scratch = world_scratch_create();
}

static void boss_fixture_close(void) {
    world_scratch_destroy(boss_scratch);
    osrs_world_close(&boss_map);
}

static void step(World* w) {
    world_step(w, boss_scratch, IN);
    memset(IN, 0, sizeof(IN));
}

static inline void step_n(World* w, int n) {
    for (int i = 0; i < n; i++) step(w);
}

static inline void world_spawn(World* w, uint32_t agent, uint32_t tile) {
    world_agent_place(w, agent, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile));
}

static inline void max_agent(World* w, uint32_t agent) {
    WorldPlayer* p = &w->agents[agent].p;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(p, (OsrsSkill)s, 99);
}

static inline void max_combat_stats(World* w, uint32_t agent) {
    WorldPlayer* p = &w->agents[agent].p;
    world_skill_set_level(p, OSRS_SKILL_ATTACK, 99);
    world_skill_set_level(p, OSRS_SKILL_STRENGTH, 99);
    world_skill_set_level(p, OSRS_SKILL_DEFENCE, 99);
    world_skill_set_level(p, OSRS_SKILL_HITPOINTS, 99);
    world_skill_set_level(p, OSRS_SKILL_RANGED, 99);
    world_skill_set_level(p, OSRS_SKILL_PRAYER, 99);
    world_skill_set_level(p, OSRS_SKILL_MAGIC, 99);
}

static inline void heal_agent(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) a->p.current[s] = a->p.base[s];
    a->c.toxin = a->c.toxin_level = 0;
    a->frozen_until = 0;
}

static inline void refill_skills_and_energy(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) a->p.current[s] = a->p.base[s];
    a->p.run_energy = 10000;
}

static inline void set_prayer(World* w, uint32_t agent, OsrsPrayer p) {
    uint32_t bits = p < OSRS_PRAYER_COUNT ? OSRS_PRAYER_BIT(p) : 0u;
    world_prayers_set(&w->agents[agent], bits);
    w->agents[agent].c.prayers_on = bits;
}

static inline void equip_charged_weapon(World* w, uint32_t agent, uint16_t weapon, uint32_t charges,
                                        uint16_t ammo, uint32_t ammo_n) {
    WorldAgent* a = &w->agents[agent];
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = weapon;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = weapon == OSRS_OBJ_NONE ? 0 : 1;
    a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = weapon == OSRS_OBJ_NONE ? 0 : charges;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = ammo;
    a->worn.count[OSRS_WEARPOS_QUIVER] = ammo == OSRS_OBJ_NONE ? 0 : ammo_n;
    a->worn.vars[OSRS_WEARPOS_QUIVER] = 0;
    a->c.stances = 0;
    world_spec_bar_check(a);
}

static inline void equip_gear(World* w, uint32_t agent, uint16_t weapon, uint16_t ammo, uint32_t ammo_n) {
    equip_charged_weapon(w, agent, weapon, 10000, ammo, ammo_n);
}

static inline uint32_t require_static_npc(uint16_t npc_id) {
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == npc_id) return i;
    fprintf(stderr, "missing static npc %u\n", npc_id);
    abort();
}

static inline uint16_t require_loc_def(const World* w, uint32_t cache_id) {
    uint16_t def = osrs_world_def_of_cache_id(w->s, cache_id);
    if (def == OSRS_WORLD_NONE16) {
        fprintf(stderr, "missing loc def %u\n", cache_id);
        abort();
    }
    return def;
}

/* Static map placement, independent of any live loc changes. */
static inline WorldInput click_loc_cid(const World* w, uint32_t x, uint32_t y, uint32_t plane, uint32_t cache_id, uint8_t op) {
    uint16_t def = require_loc_def(w, cache_id);
    uint32_t zone = osrs_world_zone(w->s, x, y, plane);
    uint32_t cnt = 0;
    const OsrsWorldLoc* locs = osrs_world_zone_locs(w->s, zone, &cnt);
    for (uint32_t k = 0; k < cnt; k++) {
        uint32_t lx = (x & ~7u) + (locs[k].tile >> 3);
        uint32_t ly = (y & ~7u) + (locs[k].tile & 7);
        if (lx == x && ly == y && locs[k].def == def)
            return (WorldInput){.tile = osrs_world_pack_tile(x, y, plane), .type = def, .shape_angle = locs[k].shape_angle,
                                .click = WORLD_CLICK_LOC, .op = op};
    }
    fprintf(stderr, "click_loc_cid: loc %u not at (%u,%u,%u)\n", cache_id, x, y, plane);
    abort();
}

static inline WorldLoc find_loc_plane(const World* w, uint32_t cache_id, int x0, int y0, int x1, int y1, uint32_t plane) {
    uint16_t def = require_loc_def(w, cache_id);
    WorldLoc buf[128];
    for (int zx = x0 >> 3; zx <= x1 >> 3; zx++)
        for (int zy = y0 >> 3; zy <= y1 >> 3; zy++) {
            uint32_t zone = osrs_world_zone(w->s, (uint32_t)(zx << 3), (uint32_t)(zy << 3), plane);
            if (zone == WORLD_NONE32) continue;
            int n = world_zone_locs(w, zone, buf, 128);
            for (int i = 0; i < n; i++) {
                if (buf[i].def != def) continue;
                int lx = (int)osrs_world_tile_x(buf[i].tile), ly = (int)osrs_world_tile_y(buf[i].tile);
                if (lx >= x0 && lx <= x1 && ly >= y0 && ly <= y1) return buf[i];
            }
        }
    return (WorldLoc){.src = WORLD_NONE32};
}

static inline WorldLoc find_loc(const World* w, uint32_t cache_id, int x0, int y0, int x1, int y1) {
    return find_loc_plane(w, cache_id, x0, y0, x1, y1, 0);
}

static inline void attack_npc(uint32_t agent, uint32_t npc_idx) {
    IN[agent] = (WorldInput){.click = WORLD_CLICK_NPC, .handle = npc_idx, .op = 2};
}

static inline uint32_t count_ground_obj(const World* w, uint32_t owner, uint16_t obj) {
    uint32_t tot = 0;
    for (uint16_t i = 0; i < w->obj_used; i++)
        if (w->objs[i].obj == obj && w->objs[i].owner == owner) tot += w->objs[i].count;
    return tot;
}

static inline void clear_ground_objs(World* w) {
    for (uint16_t i = 0; i < w->obj_used; i++)
        if (w->objs[i].obj != OSRS_OBJ_NONE && w->objs[i].spawn == WORLD_NONE16) world_obj_remove(w, i);
}

#endif
