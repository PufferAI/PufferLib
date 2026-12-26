#pragma once

#include "ocean/osrs/world/world_engine.h"

/* Enter the Abyss and Abyss Runecrafting (wiki Enter the Abyss, Abyss, Scrying orb, Essence pouch):
   scrying orb charging across the 5 Rune Essence Mine teleporters (world_skill_other.h hook), Wilderness Mage
   teleport (10-minute skull unless wearing an Abyssal bracelet, Prayer drained to 0, 12-configuration obstacle
   generator rcu_abyssal_generator), 6 outer-ring obstacles with (level + 1)% success and 25 XP, Dark Mage pouch
   repairs, and Small/Medium/Large/Giant essence pouch Fill/Check/Empty on cache varbits. */

enum {
    WAB_TELEPORT,
    WAB_MINE,
    WAB_CHOP,
    WAB_BURN,
    WAB_EYES,
    WAB_GAP,
    WAB_PASS,
    WAB_REPAIR,
    WAB_FILL,
    WAB_CHECK,
    WAB_EMPTY,
};

enum {
    WAB_S_OBS_ROLL = 0x1180,
    WAB_S_OBS_LAND = 0x1181,
};

enum {
    WAB_TINDERBOX = 590,
    WAB_RUNE_ESS = 1436,
    WAB_PURE_ESS = 7936,
    WAB_SCRYING_FULL = 5518,
    WAB_SCRYING_EMPTY = 5519,
    WAB_POUCH_SMALL = 5509,
    WAB_POUCH_MED = 5510,
    WAB_POUCH_MED_DEG = 5511,
    WAB_POUCH_LARGE = 5512,
    WAB_POUCH_LARGE_DEG = 5513,
    WAB_POUCH_GIANT = 5514,
    WAB_POUCH_GIANT_DEG = 5515,
    WAB_POUCH_COL = 26784,
    WAB_POUCH_COL_DEG = 26786,
    WAB_BRACELET_5 = 11095,
    WAB_BRACELET_1 = 11103,
    WAB_SKULL_TICKS = 1000,
    WAB_OBS_XP = 250,
};

#define WAB_RNG_GEN 0x7700u
#define WAB_RNG_OBS 0x7710u

/* 12 outer-ring obstacle multilocs (rcu_outer_multi1..12), verified outer spawn and inner landing tiles. */
static const struct {
    uint16_t ox, oy, sx, sy, ix, iy;
} WAB_OBS[12] = {
    {3043, 4809, 3041, 4808, 3042, 4819},
    {3029, 4810, 3030, 4809, 3033, 4820},
    {3021, 4818, 3020, 4819, 3028, 4824},
    {3017, 4834, 3016, 4835, 3025, 4834},
    {3018, 4845, 3017, 4846, 3028, 4841},
    {3025, 4852, 3026, 4854, 3032, 4843},
    {3037, 4854, 3038, 4856, 3038, 4844},
    {3049, 4849, 3050, 4851, 3047, 4843},
    {3063, 4834, 3063, 4835, 3052, 4836},
    {3062, 4828, 3064, 4829, 3052, 4829},
    {3061, 4817, 3063, 4818, 3050, 4823},
    {3053, 4809, 3054, 4808, 3047, 4820},
};

/** Charges the scrying orb when teleporting to the Rune Essence Mine from teleporter row 0..4 (SKILL_ESS_TELEPORTERS order). */
static inline void world_abyss_on_ess_tele(World* w, uint32_t agent, int teleporter) {
    WorldAgent* a = &w->agents[agent];
    if (osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_ABYSSAL_MINIQUEST) != 2) return;
    if (!w_inv_count(w, agent, WAB_SCRYING_EMPTY)) return;
    const OsrsQuestVarRef spots[5] = {
        OSRS_QUEST_VAR_RCU_ESSENCESPOT_AUBURY,
        OSRS_QUEST_VAR_RCU_ESSENCESPOT_WIZARDSTOWER,
        OSRS_QUEST_VAR_RCU_ESSENCESPOT_WIZARDSGUILD,
        OSRS_QUEST_VAR_RCU_ESSENCESPOT_BRIMSTAIL,
        OSRS_QUEST_VAR_RCU_ESSENCESPOT_CROMPERTY,
    };
    if (teleporter < 0 || teleporter >= 5) world_abort("abyss: unknown essence mine teleporter");
    osrs_quest_var_set(a->quest, spots[teleporter], 1);
    int n = 0;
    for (int i = 0; i < 5; i++) n += osrs_quest_var_get(a->quest, spots[i]) != 0;
    if (n < 3) return;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (a->inv.obj[i] == WAB_SCRYING_EMPTY) {
            a->inv.obj[i] = WAB_SCRYING_FULL;
            a->inv.rev = osrs_rev_next(a->inv.rev);
            return;
        }
}

static inline void wab_teleport(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (world_teleblocked(a, w->tick)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    uint16_t hands = a->worn.obj[OSRS_WEARPOS_HANDS];
    if (hands >= WAB_BRACELET_5 && hands <= WAB_BRACELET_1 && ((hands - WAB_BRACELET_5) & 1) == 0) {
        if (hands == WAB_BRACELET_1) {
            a->worn.obj[OSRS_WEARPOS_HANDS] = OSRS_OBJ_NONE;
            a->worn.count[OSRS_WEARPOS_HANDS] = 0;
            a->worn.vars[OSRS_WEARPOS_HANDS] = 0;
        } else {
            a->worn.obj[OSRS_WEARPOS_HANDS] = (uint16_t)(hands + 2);
        }
        a->worn.rev = osrs_rev_next(a->worn.rev);
    } else if (a->c.skull_until < w->tick + WAB_SKULL_TICKS) {
        a->c.skull_until = w->tick + WAB_SKULL_TICKS;
    }
    a->p.current[OSRS_SKILL_PRAYER] = 0;
    a->c.prayers = a->c.prayers_new = a->c.prayers_on = 0;
    a->p.prayer = PRAYER_NONE;
    uint32_t k = w_random(w, agent, WAB_RNG_GEN, 12);
    osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_RCU_ABYSSAL_GENERATOR, k);
    w_teleport(w, agent, osrs_world_pack_tile(WAB_OBS[k].sx, WAB_OBS[k].sy, 0));
}

static inline OsrsSkill wab_obs_skill(int action) {
    return action == WAB_MINE ? OSRS_SKILL_MINING
         : action == WAB_CHOP ? OSRS_SKILL_WOODCUTTING
         : action == WAB_BURN ? OSRS_SKILL_FIREMAKING
         : action == WAB_EYES ? OSRS_SKILL_THIEVING
                              : OSRS_SKILL_AGILITY;
}

static inline void wab_obstacle_roll(World* w, uint32_t agent, const WorldTarget* t, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    int action = arg >> 8;
    int lvl = a->p.current[wab_obs_skill(action)];
    uint32_t chance = lvl < 0 ? 1u : (uint32_t)(lvl + 1);
    if (chance > 100u) chance = 100u;
    if (w_random(w, agent, WAB_RNG_OBS + (uint32_t)action, 100) >= chance) return;
    w_delay(w, agent, 3, WAB_S_OBS_LAND, t, arg);
}

static inline void wab_obstacle_land(World* w, uint32_t agent, int32_t arg) {
    int action = arg >> 8, idx = arg & 0xFF;
    w_stat_advance(w, agent, wab_obs_skill(action), WAB_OBS_XP);
    w_teleport(w, agent, osrs_world_pack_tile(WAB_OBS[idx].ix, WAB_OBS[idx].iy, 0));
}

static inline void wab_obstacle(World* w, uint32_t agent, const WorldTarget* t, int action) {
    WorldAgent* a = &w->agents[agent];
    int tx = (int)osrs_world_tile_x(t->tile), ty = (int)osrs_world_tile_y(t->tile);
    int idx = 0, best = 0x7FFFFFFF;
    for (int i = 0; i < 12; i++) {
        int dx = tx - (int)WAB_OBS[i].ox, dy = ty - (int)WAB_OBS[i].oy;
        int d2 = dx * dx + dy * dy;
        if (d2 < best) best = d2, idx = i;
    }
    if (action == WAB_PASS) {
        w_teleport(w, agent, osrs_world_pack_tile(WAB_OBS[idx].ix, WAB_OBS[idx].iy, 0));
        return;
    }
    if (action == WAB_MINE || action == WAB_CHOP) {
        if (!w_require_gather_tool(w, agent, wab_obs_skill(action))) return;
    } else if (action == WAB_BURN) {
        if (!w_inv_count(w, agent, WAB_TINDERBOX)) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
    }
    a->route_n = a->route_i = 0;
    w_delay(w, agent, 2, WAB_S_OBS_ROLL, t, (int32_t)((action << 8) | idx));
}

static inline void wab_repair(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    uint32_t repaired = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
        uint16_t o = a->inv.obj[i];
        if (o == WAB_POUCH_MED_DEG) a->inv.obj[i] = WAB_POUCH_MED, a->inv.vars[i] = 0, repaired = 1;
        else if (o == WAB_POUCH_LARGE_DEG) a->inv.obj[i] = WAB_POUCH_LARGE, a->inv.vars[i] = 0, repaired = 1;
        else if (o == WAB_POUCH_GIANT_DEG) a->inv.obj[i] = WAB_POUCH_GIANT, a->inv.vars[i] = 0, repaired = 1;
        else if (o == WAB_POUCH_COL_DEG) a->inv.obj[i] = WAB_POUCH_COL, a->inv.vars[i] = 0, repaired = 1;
    }
    if (repaired) a->inv.rev = osrs_rev_next(a->inv.rev);
    osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_ETA_REPAIRED, repaired);
}

static const OsrsQuestVarRef WAB_COL_ESSENCE_POUCH = {174, 12, 17};
static const OsrsQuestVarRef WAB_COL_ESSENCE_POUCH_TYPE = {174, 18, 20};

static inline void wab_pouch(World* w, uint32_t agent, const WorldTarget* t, int action) {
    WorldAgent* a = &w->agents[agent];
    int base_rc = a->p.base[OSRS_SKILL_RUNECRAFT];
    uint32_t cap = 0, max_fills = 0;
    uint16_t deg_obj = OSRS_OBJ_NONE;
    int req = 1;
    OsrsQuestVarRef cv, tv;
    switch (t->type) {
        case WAB_POUCH_SMALL: cap = 3; req = 1; cv = OSRS_QUEST_VAR_SMALL_ESSENCE_POUCH; tv = OSRS_QUEST_VAR_SMALL_ESSENCE_POUCH_TYPE; break;
        case WAB_POUCH_MED: cap = 6; req = 25; max_fills = 45; deg_obj = WAB_POUCH_MED_DEG; cv = OSRS_QUEST_VAR_MEDIUM_ESSENCE_POUCH; tv = OSRS_QUEST_VAR_MEDIUM_ESSENCE_POUCH_TYPE; break;
        case WAB_POUCH_MED_DEG: cap = 3; req = 25; cv = OSRS_QUEST_VAR_MEDIUM_ESSENCE_POUCH; tv = OSRS_QUEST_VAR_MEDIUM_ESSENCE_POUCH_TYPE; break;
        case WAB_POUCH_LARGE: cap = 9; req = 50; max_fills = 29; deg_obj = WAB_POUCH_LARGE_DEG; cv = OSRS_QUEST_VAR_LARGE_ESSENCE_POUCH; tv = OSRS_QUEST_VAR_LARGE_ESSENCE_POUCH_TYPE; break;
        case WAB_POUCH_LARGE_DEG: cap = 7; req = 50; cv = OSRS_QUEST_VAR_LARGE_ESSENCE_POUCH; tv = OSRS_QUEST_VAR_LARGE_ESSENCE_POUCH_TYPE; break;
        case WAB_POUCH_GIANT: cap = 12; req = 75; max_fills = 11; deg_obj = WAB_POUCH_GIANT_DEG; cv = OSRS_QUEST_VAR_GIANT_ESSENCE_POUCH; tv = OSRS_QUEST_VAR_GIANT_ESSENCE_POUCH_TYPE; break;
        case WAB_POUCH_GIANT_DEG: cap = 9; req = 75; cv = OSRS_QUEST_VAR_GIANT_ESSENCE_POUCH; tv = OSRS_QUEST_VAR_GIANT_ESSENCE_POUCH_TYPE; break;
        case WAB_POUCH_COL:
            cap = base_rc >= 85 ? 40u : base_rc >= 75 ? 27u : base_rc >= 50 ? 16u : 8u;
            req = 25;
            max_fills = 8;
            deg_obj = WAB_POUCH_COL_DEG;
            cv = WAB_COL_ESSENCE_POUCH;
            tv = WAB_COL_ESSENCE_POUCH_TYPE;
            break;
        case WAB_POUCH_COL_DEG:
            cap = base_rc >= 85 ? 35u : base_rc >= 75 ? 22u : base_rc >= 50 ? 11u : 3u;
            req = 25;
            cv = WAB_COL_ESSENCE_POUCH;
            tv = WAB_COL_ESSENCE_POUCH_TYPE;
            break;
        default: world_abort("abyss: unknown pouch obj"); return;
    }
    if (action == WAB_CHECK) return;
    uint32_t cur = osrs_quest_var_get(a->quest, cv);
    uint32_t kind = osrs_quest_var_get(a->quest, tv);
    if (action == WAB_FILL) {
        if (base_rc < req) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
        if (cur >= cap) return;
        uint16_t ess = kind == 1 ? WAB_RUNE_ESS : kind == 2 ? WAB_PURE_ESS : w_inv_count(w, agent, WAB_PURE_ESS) ? WAB_PURE_ESS : WAB_RUNE_ESS;
        uint32_t take = w_inv_count(w, agent, ess);
        if (!take) return;
        if (take > cap - cur) take = cap - cur;
        w_inv_del(w, agent, ess, take);
        osrs_quest_var_set(a->quest, cv, cur + take);
        osrs_quest_var_set(a->quest, tv, ess == WAB_PURE_ESS ? 2u : 1u);
        if (max_fills && t->handle < OSRS_INVENTORY_SIZE && a->inv.obj[t->handle] == t->type) {
            if (++a->inv.vars[t->handle] >= max_fills) {
                a->inv.obj[t->handle] = deg_obj;
                a->inv.vars[t->handle] = 0;
            }
            a->inv.rev = osrs_rev_next(a->inv.rev);
        }
        return;
    }
    if (!cur) return;
    uint32_t free_slots = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) free_slots += a->inv.obj[i] == OSRS_OBJ_NONE;
    if (!free_slots) { w_message(w, agent, WORLD_MSG_INVENTORY_FULL); return; }
    uint32_t out = cur < free_slots ? cur : free_slots;
    uint16_t ess = kind == 1 ? WAB_RUNE_ESS : WAB_PURE_ESS;
    w_inv_add(w, agent, ess, out);
    osrs_quest_var_set(a->quest, cv, cur - out);
    if (cur == out) osrs_quest_var_set(a->quest, tv, 0);
}

/** OSRS_QE_ABYSS effect handler. */
static inline void world_abyss(World* w, uint32_t agent, const WorldTarget* t, int action) {
    switch (action) {
        case WAB_TELEPORT: wab_teleport(w, agent); return;
        case WAB_MINE:
        case WAB_CHOP:
        case WAB_BURN:
        case WAB_EYES:
        case WAB_GAP:
        case WAB_PASS: wab_obstacle(w, agent, t, action); return;
        case WAB_REPAIR: wab_repair(w, agent); return;
        case WAB_FILL:
        case WAB_CHECK:
        case WAB_EMPTY: wab_pouch(w, agent, t, action); return;
    }
    world_abort("unknown abyss action");
}
