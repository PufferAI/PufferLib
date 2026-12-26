#pragma once

#include "ocean/osrs/world/world_drops.h"

/* Shades of Mort'ton's engine parts. The Flamtaer temple (lostcity game_mortton flamtaer_temple.rs2, mortton_shades.rs2): the build is the world's
   (lostcity %current_temple_build and %current_temple_aggro, world vars), the resource pool, sanctity and its drain each agent's
   (shades_of_mortton.qst exports mt_resources, mt_sanctity, mt_drain_on, mt_drain_since, mt_action_delay, mt_repaired). */

enum { WMT_SYNC, WMT_REPAIR, WMT_KILL, WMT_CHEST };
enum { WMT_WALL = 4068, WMT_CORNER = 4079, WMT_ALTAR_NOFIRE = 4091, WMT_ALTAR_BROKEN = 4092 };
enum { WMT_PLANK = 960, WMT_PASTE = 1941, WMT_BRICK = 3420, WMT_FLAMTAER_HAMMER = 3678, WMT_COINS = 995 };
enum { WMT_CHEST_FIRST = 4111, WMT_CHEST_GOLD = 41212 };

#define WMT_RNG_CHEST 0x7300u

#define WMT_ALTAR_X 3506
#define WMT_ALTAR_Y 3316

static inline uint32_t wmt_get(const World* w, uint32_t agent, OsrsQuestVarRef r) { return osrs_quest_var_get(w->agents[agent].quest, r); }
static inline void wmt_set(World* w, uint32_t agent, OsrsQuestVarRef r, uint32_t v) { osrs_quest_var_set(w->agents[agent].quest, r, v); }

/** lostcity [timer,sanctity_drain]: once started, 30 sanctity every 100 ticks (never below 0), applied up to now. */
static inline void wmt_drain(World* w, uint32_t agent) {
    if (!wmt_get(w, agent, OSRS_QUEST_VAR_MT_DRAIN_ON)) return;
    uint32_t since = wmt_get(w, agent, OSRS_QUEST_VAR_MT_DRAIN_SINCE), k = (w->tick - since) / 100, s = wmt_get(w, agent, OSRS_QUEST_VAR_MT_SANCTITY);
    wmt_set(w, agent, OSRS_QUEST_VAR_MT_SANCTITY, s > 30 * k ? s - 30 * k : 0);
    wmt_set(w, agent, OSRS_QUEST_VAR_MT_DRAIN_SINCE, since + 100 * k);
}

static inline void wmt_drain_start(World* w, uint32_t agent) {
    if (wmt_get(w, agent, OSRS_QUEST_VAR_MT_DRAIN_ON)) return;
    wmt_set(w, agent, OSRS_QUEST_VAR_MT_DRAIN_ON, 1);
    wmt_set(w, agent, OSRS_QUEST_VAR_MT_DRAIN_SINCE, w->tick);
}

/** The level (0 base .. 10 whole) of temple wall or corner cache id c, -1 for another loc. */
static inline int wmt_wall_level(uint32_t c) {
    if (c >= WMT_WALL && c <= WMT_WALL + 10) return (int)(c - WMT_WALL);
    if (c >= WMT_CORNER && c <= WMT_CORNER + 10) return (int)(c - WMT_CORNER);
    return -1;
}

/** The live loc of cache id c at tile, any wall or centrepiece shape and angle, src WORLD_NONE32 for none. */
static inline WorldLoc wmt_loc_at(const World* w, uint32_t tile, uint32_t c) {
    uint16_t def = osrs_world_def_of_cache_id(w->s, c);
    for (uint8_t sa = 0; sa < 23 << 2; sa++) {
        WorldLoc l = world_loc_find(w, tile, def, sa);
        if (l.src != WORLD_NONE32) return l;
    }
    return (WorldLoc){.src = WORLD_NONE32};
}

/** lostcity [queue,update_flamtaer_overlay] %temple_repaired_p: 30 for the first whole wall and 5 for each other in the altar's zone,
    else the build / 150 up to 25. */
static inline uint32_t wmt_repaired(const World* w) {
    uint32_t whole = 0, x0 = WMT_ALTAR_X & ~7u, y0 = WMT_ALTAR_Y & ~7u;
    for (uint32_t y = y0; y < y0 + 8; y++)
        for (uint32_t x = x0; x < x0 + 8; x++)
            whole += (wmt_loc_at(w, osrs_world_pack_tile(x, y, 0), WMT_WALL + 10).src != WORLD_NONE32) +
                     (wmt_loc_at(w, osrs_world_pack_tile(x, y, 0), WMT_CORNER + 10).src != WORLD_NONE32);
    if (whole) return 30 + 5 * (whole - 1);
    return w->temple_build / 150 < 25 ? w->temple_build / 150 : 25;
}

/** lostcity [label,try_build_temple] on the wall t: the held plank, five swamp paste and limestone brick into the pool (+800, under 15000);
    at 100% repaired the broken altar shows unbroken for 99 ticks; a Crafting roll (130/210, a held Flamtaer hammer +40 invisible levels)
    spends 7 to (Crafting + bonus + 2) / 2 of the pool for 5 build each (under 17000), as much sanctity (under 100%) and 1 xp per 2; the wall
    up one stage for 9000 ticks once the build passes its stage (t follows it). 0 when the pool is under 100 after the materials. */
static inline int wmt_try_build(World* w, uint32_t agent, WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    wmt_set(w, agent, OSRS_QUEST_VAR_MT_ACTION_DELAY, w->tick + 4);
    uint32_t pool = wmt_get(w, agent, OSRS_QUEST_VAR_MT_RESOURCES);
    if (w_inv_count(w, agent, WMT_PLANK) && w_inv_count(w, agent, WMT_PASTE) >= 5 && w_inv_count(w, agent, WMT_BRICK) && pool < 15000) {
        w_inv_del(w, agent, WMT_PASTE, 5), w_inv_del(w, agent, WMT_BRICK, 1), w_inv_del(w, agent, WMT_PLANK, 1);
        wmt_set(w, agent, OSRS_QUEST_VAR_MT_RESOURCES, pool += 800);
    }
    if (pool < 100) return 0;
    uint32_t repaired = wmt_repaired(w);
    wmt_set(w, agent, OSRS_QUEST_VAR_MT_REPAIRED, repaired);
    if (repaired == 100) {
        WorldLoc altar = wmt_loc_at(w, osrs_world_pack_tile(WMT_ALTAR_X, WMT_ALTAR_Y, 0), WMT_ALTAR_BROKEN);
        if (altar.src != WORLD_NONE32) world_loc_change(w, altar.src, osrs_world_def_of_cache_id(w->s, WMT_ALTAR_NOFIRE), altar.tile, altar.shape_angle, 99);
    }
    int bonus = w_inv_count(w, agent, WMT_FLAMTAER_HAMMER) ? 40 : 0, level = a->p.current[OSRS_SKILL_CRAFTING] < 99 ? a->p.current[OSRS_SKILL_CRAFTING] : 99;
    int low = 130 + 80 * bonus / 98, high = 210 + 80 * bonus / 98;
    int hit = (int)w_random(w, agent, WORLD_QUEST_RNG_STAT + OSRS_SKILL_CRAFTING, 256) < low * (99 - level) / 98 + high * (level - 1) / 98 + 1;
    uint32_t amount = hit ? 7 + w_random(w, agent, WORLD_QUEST_RNG_ROLL, (uint32_t)(a->p.current[OSRS_SKILL_CRAFTING] + bonus + 2) / 2 - 6) : 0;
    wmt_drain(w, agent);
    wmt_drain_start(w, agent);
    wmt_set(w, agent, OSRS_QUEST_VAR_MT_RESOURCES, pool - amount);
    if (w->temple_build < 17000) w->temple_build = (uint16_t)(w->temple_build + 5 * amount);
    w->temple_aggro = (uint8_t)(w->temple_aggro + 1 < 5 ? 5 : w->temple_aggro + 1 > 10 ? 10 : w->temple_aggro + 1);
    uint32_t sanctity = wmt_get(w, agent, OSRS_QUEST_VAR_MT_SANCTITY);
    if (sanctity < 3000) wmt_set(w, agent, OSRS_QUEST_VAR_MT_SANCTITY, sanctity + amount);
    w_stat_advance(w, agent, OSRS_SKILL_CRAFTING, (int)(amount / 2 * 10));
    uint32_t c = w->s->loc_def_cache_id[t->type];
    int wall = wmt_wall_level(c);
    if (wall >= 0 && wall < 10 && w->temple_build > 300 + 400 * (uint32_t)wall) {
        WorldLoc l = world_loc_find(w, t->tile, t->type, t->shape_angle);
        t->type = osrs_world_def_of_cache_id(w->s, c + 1);
        world_loc_change(w, l.src, t->type, l.tile, l.shape_angle, 9000);
    }
    return 1;
}

/** lostcity [oploc1/oploc3,_category_226] after its checks: a try every fourth tick (%action_delay), the wall opped again while the
    pool lasts (lostcity p_oploc(3) to its hidden op, which the cache does not carry: here Repair again, its checks rerun). */
static inline void wmt_repair(World* w, uint32_t agent, const WorldTarget* t) {
    WorldTarget at = *t;
    uint32_t delay = wmt_get(w, agent, OSRS_QUEST_VAR_MT_ACTION_DELAY);
    if (delay < w->tick) wmt_set(w, agent, OSRS_QUEST_VAR_MT_ACTION_DELAY, w->tick + 3);
    else if (delay == w->tick && !wmt_try_build(w, agent, &at)) return;
    w_reop(w, agent, &at, 1);
}

/** A Shade catacombs chest t opened (wiki <Metal> Chest (<colour>), the 2021 tables): its drop table into the inventory (onto the floor
    when full), then coins of a third of a roll over the loot's value, swamp paste not counted (wiki Shades of Mort'ton (minigame) Coin
    amounts: bronze 400-600, steel 900-1100, black 1500-2000, silver 3600-7000, gold 4500-9500). */
static inline void wmt_chest(World* w, uint32_t agent, const WorldTarget* t) {
    static const uint32_t lo[5] = {400, 900, 1500, 3600, 4500}, hi[5] = {600, 1100, 2000, 7000, 9500};
    uint32_t c = w->s->loc_def_cache_id[t->type], chest = c >= WMT_CHEST_GOLD ? 20 + c - WMT_CHEST_GOLD : c - WMT_CHEST_FIRST, metal = chest / 5;
    WorldDrop drops[8];
    WorldDropRng r = {w->seed, w->tick, agent, WMT_RNG_CHEST, 0};
    int k = world_drop_table(OSRS_DROP_TABLE_SHADE_CHESTS + chest, (WorldDropWhere){0}, &r, drops, 0, 8, 0);
    uint32_t value = 0;
    for (int j = 0; j < k; j++) {
        if (drops[j].obj != WMT_PASTE) value += (uint32_t)osrs_obj_value(drops[j].obj) * drops[j].count;
        w_give(w, agent, drops[j].obj, drops[j].count);
    }
    uint32_t roll = lo[metal] + w_random(w, agent, WORLD_QUEST_RNG_ROLL, hi[metal] - lo[metal] + 1);
    if (roll >= value + 3) w_give(w, agent, WMT_COINS, (roll - value) / 3);
}

/** QE_TEMPLE effect: WMT_SYNC applies the drain, WMT_REPAIR repairs the wall t, WMT_KILL is a shade killed in the temple's zone
    (lostcity level1_shade_death: 60 sanctity under 100%, the drain started), WMT_CHEST opens the chest t. */
static inline void world_mortton_temple(World* w, uint32_t agent, const WorldTarget* t, int action) {
    wmt_drain(w, agent);
    if (action == WMT_REPAIR) wmt_repair(w, agent, t);
    if (action == WMT_CHEST) wmt_chest(w, agent, t);
    if (action != WMT_KILL) return;
    uint32_t sanctity = wmt_get(w, agent, OSRS_QUEST_VAR_MT_SANCTITY);
    if (sanctity < 3000) wmt_set(w, agent, OSRS_QUEST_VAR_MT_SANCTITY, sanctity + 60);
    wmt_drain_start(w, agent);
}
