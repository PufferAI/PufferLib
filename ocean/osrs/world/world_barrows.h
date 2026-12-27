#pragma once

#include "ocean/osrs/world/world_engine.h"

/* The Barrows' engine parts (wiki Barrows, Barrows/Strategies, Chest (Barrows), Module:Barrows calculator; cache varbits barrows_killed_*,
   barrows_killed_monster, barrows_door_a..p). A run: the tunnel brother (barrows_old_entrance 1..6), the ladder corner (br_corner 1..4, rooms
   a c g i), the locked doors, the brothers killed and the reward potential's kill sum, all the agent's (barrows.qst exports them). */

enum { WBR_KILL, WBR_DOOR, WBR_CHEST, WBR_RESET, WBR_LAYOUT, WBR_LADDER, WBR_CHEST_OPEN };

#define WBR_RNG 0x7500u

static const uint16_t WBR_BROTHER_NPC[6] = {1672, 1673, 1674, 1675, 1676, 1677};
static const uint16_t WBR_BROTHER_ITEMS[6][4] = {{4708, 4712, 4714, 4710}, {4716, 4720, 4722, 4718}, {4724, 4728, 4730, 4726},
                                                 {4732, 4736, 4738, 4734}, {4745, 4749, 4751, 4747}, {4753, 4757, 4759, 4755}};
static const OsrsQuestVarRef* const WBR_KILLED[6] = {&OSRS_QUEST_VAR_BR_KILLED_AHRIM, &OSRS_QUEST_VAR_BR_KILLED_DHAROK, &OSRS_QUEST_VAR_BR_KILLED_GUTHAN,
                                                     &OSRS_QUEST_VAR_BR_KILLED_KARIL, &OSRS_QUEST_VAR_BR_KILLED_TORAG, &OSRS_QUEST_VAR_BR_KILLED_VERAC};
static const OsrsQuestVarRef* const WBR_DOORS[16] = {&OSRS_QUEST_VAR_BR_DOOR_A, &OSRS_QUEST_VAR_BR_DOOR_B, &OSRS_QUEST_VAR_BR_DOOR_C, &OSRS_QUEST_VAR_BR_DOOR_D,
                                                     &OSRS_QUEST_VAR_BR_DOOR_E, &OSRS_QUEST_VAR_BR_DOOR_F, &OSRS_QUEST_VAR_BR_DOOR_G, &OSRS_QUEST_VAR_BR_DOOR_H,
                                                     &OSRS_QUEST_VAR_BR_DOOR_I, &OSRS_QUEST_VAR_BR_DOOR_J, &OSRS_QUEST_VAR_BR_DOOR_K, &OSRS_QUEST_VAR_BR_DOOR_L,
                                                     &OSRS_QUEST_VAR_BR_DOOR_M, &OSRS_QUEST_VAR_BR_DOOR_N, &OSRS_QUEST_VAR_BR_DOOR_O, &OSRS_QUEST_VAR_BR_DOOR_P};
/* Each corner room's 4 doors (a NW, c NE, g SW, i SE; door letters a..p as 0..15) and the centre room's (e, i, j, l). */
static const uint8_t WBR_CORNER_DOORS[4][4] = {{0, 1, 2, 3}, {0, 5, 6, 7}, {1, 10, 13, 15}, {7, 12, 14, 15}};
static const uint8_t WBR_CENTRE_DOORS[4] = {4, 8, 9, 11};
/* The corner rooms' bounds (x0, y0, x1, y1, plane 0), between their door edges. */
static const uint16_t WBR_CORNER_ROOM[4][4] = {{3529, 9706, 3540, 9717}, {3563, 9706, 3574, 9717}, {3529, 9672, 3540, 9683}, {3563, 9672, 3574, 9683}};
/* Door spawns (wiki Barrows/Strategies): skeletons (barrows_skeleton_unarmed, _unarmed2, _armed, _armed2), bloodworm, crypt rat. */
static const uint16_t WBR_SKELETONS[4] = {1685, 1686, 1687, 1688};
enum { WBR_BLOODWORM = 1678, WBR_CRYPT_RAT = 1679, WBR_ROOM_FULL = 11, WBR_ROOM_RADIUS = 8, WBR_POTENTIAL_CAP = 1000 };

static inline uint32_t wbr_get(const World* w, uint32_t agent, const OsrsQuestVarRef* r) { return osrs_quest_var_get(w->agents[agent].quest, *r); }
static inline void wbr_set(World* w, uint32_t agent, const OsrsQuestVarRef* r, uint32_t v) { osrs_quest_var_set(w->agents[agent].quest, *r, v); }

static inline uint32_t wbr_killed_count(const World* w, uint32_t agent) {
    uint32_t n = 0;
    for (int b = 0; b < 6; b++) n += wbr_get(w, agent, WBR_KILLED[b]);
    return n;
}

/** The brother of npc type, -1 for another npc. */
static inline int wbr_brother(uint16_t npc) {
    for (int b = 0; b < 6; b++)
        if (WBR_BROTHER_NPC[b] == npc) return b;
    return -1;
}

/** A new tunnel layout: a ladder corner other than the current one, one open door of that corner room's four and one of the centre's
    (the emulators' shared rule, wiki Barrows/Strategies "not all of the doors in these tunnels can be opened"). */
static inline void wbr_layout(World* w, uint32_t agent) {
    uint32_t was = wbr_get(w, agent, &OSRS_QUEST_VAR_BR_CORNER), corner = w_random(w, agent, WBR_RNG, was ? 3 : 4);
    if (was && corner >= was - 1) corner++;
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_CORNER, corner + 1);
    for (int d = 0; d < 16; d++) wbr_set(w, agent, WBR_DOORS[d], 0);
    uint32_t open_corner = w_random(w, agent, WBR_RNG + 1, 4), open_centre = w_random(w, agent, WBR_RNG + 2, 4);
    for (uint32_t k = 0; k < 4; k++) {
        wbr_set(w, agent, WBR_DOORS[WBR_CORNER_DOORS[corner][k]], k != open_corner);
        wbr_set(w, agent, WBR_DOORS[WBR_CENTRE_DOORS[k]], k != open_centre);
    }
}

/** A new run (wiki Barrows/Strategies: after looting and leaving, the brothers are back, the tunnel crypt and the doors re-rolled). */
static inline void wbr_reset(World* w, uint32_t agent) {
    for (int b = 0; b < 6; b++) wbr_set(w, agent, WBR_KILLED[b], 0);
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_KILLED_MONSTER, 0);
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_LOOTED, 0);
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_SOLVED, 0);
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_TUNNEL, 1 + w_random(w, agent, WBR_RNG + 3, 6));
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_CORNER, 0);
    wbr_layout(w, agent);
}

/** The ladder shows in the active corner room only (one cache varbit drives all four placeholders). */
static inline void wbr_ladder(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    const uint16_t* r = WBR_CORNER_ROOM[wbr_get(w, agent, &OSRS_QUEST_VAR_BR_CORNER) - 1];
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_LADDER, a->plane == 0 && a->p.x >= r[0] && a->p.y >= r[1] && a->p.x <= r[2] && a->p.y <= r[3]);
}

static inline int wbr_owned(const World* w, uint32_t agent, uint16_t npc) {
    for (uint32_t k = 0; k < w->owned_cap; k++)
        if (w->owned_by[k] == agent && w->owned[k].npc == npc) return 1;
    return 0;
}

/** A brother the agent has not killed this run and has not out, uniform, or -1. */
static inline int wbr_unkilled(const World* w, uint32_t agent, uint32_t purpose) {
    int left[6], n = 0;
    for (int b = 0; b < 6; b++)
        if (!wbr_get(w, agent, WBR_KILLED[b]) && !wbr_owned(w, agent, WBR_BROTHER_NPC[b])) left[n++] = b;
    return n ? left[w_random(w, agent, purpose, (uint32_t)n)] : -1;
}

static inline int wbr_slot_free(const World* w) {
    for (uint32_t k = 0; k < w->owned_cap; k++)
        if (w->owned_by[k] == WORLD_NO_AGENT) return 1;
    return 0;
}

/** A door opened (wiki Barrows/Strategies): before looting a brother not yet killed 12/128, a skeleton 52/128, a bloodworm 32/128, a
    crypt rat 32/128, none when the room already holds WBR_ROOM_FULL enemies; after looting always an unkilled brother. On the agent's tile. */
static inline void wbr_door(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    uint32_t near = 0;
    for (uint32_t i = 0; i < w->npc_count; i++) {
        const WorldNpc* n = &w->npcs[i];
        near += (i < w->s->npc_spawn_count || w->owned_by[i - w->s->npc_spawn_count] != WORLD_NO_AGENT) && world_npc_targetable(n) &&
                n->plane == a->plane && abs((int)n->x - a->p.x) <= WBR_ROOM_RADIUS && abs((int)n->y - a->p.y) <= WBR_ROOM_RADIUS;
    }
    if (near >= WBR_ROOM_FULL || !wbr_slot_free(w)) return;
    uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane), roll = w_random(w, agent, WBR_RNG + 4, 128);
    int bro = wbr_get(w, agent, &OSRS_QUEST_VAR_BR_LOOTED) || roll < 12 ? wbr_unkilled(w, agent, WBR_RNG + 5) : -1;
    if (bro >= 0) world_npc_spawn_owned(w, agent, WBR_BROTHER_NPC[bro], tile);
    else if (wbr_get(w, agent, &OSRS_QUEST_VAR_BR_LOOTED) || roll < 12) return;
    else if (roll < 64) world_npc_spawn_owned(w, agent, WBR_SKELETONS[w_random(w, agent, WBR_RNG + 6, 4)], tile);
    else world_npc_spawn_owned(w, agent, roll < 96 ? WBR_BLOODWORM : WBR_CRYPT_RAT, tile);
}

/** A kill in the run (wiki Chest (Barrows) Reward potential): its combat level onto the sum, capped at WBR_POTENTIAL_CAP, a brother marked. */
static inline void wbr_kill(World* w, uint32_t agent, const WorldTarget* t) {
    uint32_t s = wbr_get(w, agent, &OSRS_QUEST_VAR_BR_KILLED_MONSTER) + OSRS_NPC_DEFS[w->combat.npc[t->handle].def].combat_level;
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_KILLED_MONSTER, s < WBR_POTENTIAL_CAP ? s : WBR_POTENTIAL_CAP);
    int b = wbr_brother(t->type);
    if (b >= 0) wbr_set(w, agent, WBR_KILLED[b], 1);
}

/** The chest opened (wiki Chest (Barrows)): the tunnel brother, not yet killed and not out, appears on the agent. */
static inline void wbr_chest_open(World* w, uint32_t agent) {
    uint32_t tun = wbr_get(w, agent, &OSRS_QUEST_VAR_BR_TUNNEL);
    if (tun < 1 || tun > 6) return;
    uint32_t b = tun - 1;
    if (wbr_get(w, agent, WBR_KILLED[b]) || wbr_owned(w, agent, WBR_BROTHER_NPC[b]) || !wbr_slot_free(w)) return;
    const WorldAgent* a = &w->agents[agent];
    world_npc_spawn_owned(w, agent, WBR_BROTHER_NPC[b], osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane));
}

/** The chest searched (wiki Chest (Barrows), Module:Barrows calculator): reward potential R = S + 2N, 1 + N rolls; each roll first a
    1/(450 - 58N) chance (N >= 1) of a piece drawn without replacement from the killed brothers' 12..24, else r uniform in 1..R into the
    main bands, quantities floor((r - 1) / divisor) (coins 2r, the calculator's). Nothing without a kill. */
static inline void wbr_chest(World* w, uint32_t agent) {
    static const struct { uint16_t obj, first; uint8_t div2; } bands[9] = {{995, 1, 0}, {558, 381, 3}, {562, 506, 9}, {560, 631, 18}, {565, 756, 40},
                                                                         {4740, 881, 50}, {987, 1006, 0}, {985, 1009, 0}, {1149, 1012, 0}};
    uint32_t n = wbr_killed_count(w, agent), s = wbr_get(w, agent, &OSRS_QUEST_VAR_BR_KILLED_MONSTER), potential = s + 2 * n;
    if (!potential) return;
    uint16_t pool[24];
    uint32_t pool_n = 0;
    for (int b = 0; b < 6; b++)
        if (wbr_get(w, agent, WBR_KILLED[b]))
            for (int k = 0; k < 4; k++) pool[pool_n++] = WBR_BROTHER_ITEMS[b][k];
    for (uint32_t roll = 0; roll <= n; roll++) {
        uint32_t p = WBR_RNG + 16 + 4 * roll;
        if (n && pool_n && !w_random(w, agent, p, 450 - 58 * n)) {
            uint32_t k = w_random(w, agent, p + 1, pool_n);
            w_give(w, agent, pool[k], 1);
            pool[k] = pool[--pool_n];
            continue;
        }
        uint32_t r = 1 + w_random(w, agent, p + 2, potential);
        int band = 0;
        while (band < 8 && r >= bands[band + 1].first) band++;
        uint32_t qty = band == 0 ? 2 * r : bands[band].div2 ? (r - 1) * 2 / bands[band].div2 : 1;
        w_give(w, agent, bands[band].obj, qty);
    }
    wbr_set(w, agent, &OSRS_QUEST_VAR_BR_LOOTED, 1);
}

/** QE_BARROWS effect: action on the trigger t. */
static inline void world_barrows(World* w, uint32_t agent, const WorldTarget* t, int action) {
    switch (action) {
        case WBR_KILL: wbr_kill(w, agent, t); return;
        case WBR_DOOR: wbr_door(w, agent); return;
        case WBR_CHEST: wbr_chest(w, agent); return;
        case WBR_RESET: wbr_reset(w, agent); return;
        case WBR_LAYOUT: wbr_layout(w, agent); return;
        case WBR_LADDER: wbr_ladder(w, agent); return;
        case WBR_CHEST_OPEN: wbr_chest_open(w, agent); return;
    }
    world_abort("unknown barrows action");
}
