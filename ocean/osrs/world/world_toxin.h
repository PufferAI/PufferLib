#ifndef OSRS_WORLD_TOXIN_H
#define OSRS_WORLD_TOXIN_H

/* Poison and venom on agents and NPCs (wiki Poison, Venom; OpenRune PlayerPoison, PlayerVenom, NpcPoison, ToxinImmunity). An actor runs
   one toxin: poison at severity toxin_level, or venom after toxin_level pulses, pulsing every OSRS_POISON_PERIOD ticks at toxin_tick.
   The shared numbers are osrs_poison.h's. */

#include "ocean/osrs/osrs_consumables.h"
#include "ocean/osrs/osrs_poison.h"
#include "ocean/osrs/world/world_engine.h"
#include "ocean/osrs/world/world_charges.h"
#include "ocean/osrs/world/gen/combat_data_generated.h"

typedef enum { WORLD_TOXIN_NONE, WORLD_TOXIN_POISON, WORLD_TOXIN_VENOM } WorldToxin;

/* wiki Poison: a venom-immune monster that poison reaches takes venom as poison of severity 26. */
#define WORLD_VENOM_AS_POISON_SEVERITY 26

/** wiki Serpentine helm: the charged helm worn makes its wearer immune to poison and venom. */
static inline int world_toxin_helm(const WorldAgent* a) {
    uint16_t h = a->worn.obj[OSRS_WEARPOS_HAT];
    return h == WORLD_SERPENTINE_HELM_OBJ || h == 13197 || h == 13199;
}

/** Poisons the agent at severity (OpenRune PlayerPoison.applyPoison): never while envenomed, immune or wearing the helm, nor over a harder
    poison; its first pulse is due at once. */
static inline void world_toxin_poison_agent(World* w, uint32_t agent, int severity) {
    WorldCombatAgent* c = &w->agents[agent].c;
    if (c->toxin == WORLD_TOXIN_VENOM || w->tick < c->q->poison_immune_until || world_toxin_helm(&w->agents[agent]) ||
        (c->toxin == WORLD_TOXIN_POISON && !osrs_poison_overrides(c->toxin_level, severity)))
        return;
    c->toxin = WORLD_TOXIN_POISON, c->toxin_level = (uint16_t)severity, c->q->toxin_tick = w->tick;
}

/** Envenoms the agent (OpenRune PlayerVenom.applyVenom): never while venom immune, wearing the helm or already envenomed; it replaces a
    poison and first pulses a period later (wiki Venom: 6 after 18 seconds). */
static inline void world_toxin_venom_agent(World* w, uint32_t agent) {
    WorldCombatAgent* c = &w->agents[agent].c;
    if (c->toxin == WORLD_TOXIN_VENOM || w->tick < c->q->venom_immune_until || world_toxin_helm(&w->agents[agent])) return;
    c->toxin = WORLD_TOXIN_VENOM, c->toxin_level = 0, c->q->toxin_tick = w->tick + OSRS_POISON_PERIOD;
}

/** Inflicts disease at severity on agent unless immune or under a harder disease (wiki Disease: pulses every 30 ticks, severity drops 1/pulse). */
static inline void world_toxin_disease_agent(World* w, uint32_t agent, int severity) {
    WorldCombatAgent* c = &w->agents[agent].c;
    if (w->tick < c->q->disease_immune_until || severity < c->disease_level) return;
    c->disease_level = (uint16_t)severity;
    c->q->disease_tick = w->tick + OSRS_POISON_PERIOD;
}

/** Poisons NPC i at severity (OpenRune NpcPoison.tryPoison): never a poison-immune NPC, an envenomed one (wiki Venom, 24 April 2024) or
    over a harder poison; its first pulse comes with the NPC's next turn. */
static inline void world_toxin_poison_npc(World* w, uint32_t i, int severity) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (c->def == WORLD_NONE16 || (OSRS_NPC_DEFS[c->def].flags & OSRS_NPC_IMMUNE_POISON) || c->toxin == WORLD_TOXIN_VENOM ||
        (c->toxin == WORLD_TOXIN_POISON && !osrs_poison_overrides(c->toxin_level, severity)))
        return;
    c->toxin = WORLD_TOXIN_POISON, c->toxin_level = (uint16_t)severity, c->toxin_tick = w->tick + 1;
}

/** Envenoms NPC i: a venom-immune NPC is poisoned at WORLD_VENOM_AS_POISON_SEVERITY instead (wiki Poison), an envenomed one keeps its
    venom. */
static inline void world_toxin_venom_npc(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (c->def == WORLD_NONE16) return;
    if (OSRS_NPC_DEFS[c->def].flags & OSRS_NPC_IMMUNE_VENOM) {
        world_toxin_poison_npc(w, i, WORLD_VENOM_AS_POISON_SEVERITY);
        return;
    }
    if (c->toxin == WORLD_TOXIN_VENOM) return;
    c->toxin = WORLD_TOXIN_VENOM, c->toxin_level = 0, c->toxin_tick = w->tick + OSRS_POISON_PERIOD;
}

/** One pulse of the toxin at level: its damage, and the toxin after it (a poison weakens by one severity and wears off at 0, venom counts
    the pulse). The next pulse is a period later. */
static inline int world_toxin_pulse(uint8_t* toxin, uint16_t* level, uint32_t* due, uint32_t tick) {
    *due = tick + OSRS_POISON_PERIOD;
    if (*toxin == WORLD_TOXIN_VENOM) return osrs_venom_damage((*level)++);
    int damage = osrs_poison_damage(*level);
    if (!--*level) *toxin = WORLD_TOXIN_NONE;
    return damage;
}

/** Potion effect row's cures on the agent (OpenRune PotionEffectService poison_cure and venom_cure): an antipoison only turns a venom into
    poison of its last pulse's damage (pulsing a period later), else it cures poison and grants its immunities; an anti-venom cures both
    and grants them; a compound applies its parts. */
static inline void world_toxin_cure(World* w, WorldCombatAgent* c, int row) {
    const OsrsPotionEffect* e = &OSRS_POTION_EFFECTS[row];
    if (e->kind == OSRS_POTION_COMPOUND || e->kind == OSRS_POTION_DIVINE) {
        for (int k = 0; k < 2 && e->sub[k] != 0xFF; k++) world_toxin_cure(w, c, e->sub[k]);
        if (e->disease_ticks) {
            c->disease_level = 0;
            if (w->tick + e->disease_ticks > c->q->disease_immune_until) c->q->disease_immune_until = w->tick + e->disease_ticks;
        }
        return;
    }
    if (e->kind == OSRS_POTION_DISEASE_CURE) {
        c->disease_level = c->disease_level > e->base ? (uint16_t)(c->disease_level - e->base) : 0;
        if (w->tick + e->disease_ticks > c->q->disease_immune_until) c->q->disease_immune_until = w->tick + e->disease_ticks;
        return;
    }
    if (e->kind != OSRS_POTION_POISON_CURE && e->kind != OSRS_POTION_VENOM_CURE) return;
    if (e->kind == OSRS_POTION_POISON_CURE && c->toxin == WORLD_TOXIN_VENOM) {
        c->toxin = WORLD_TOXIN_POISON, c->toxin_level = (uint16_t)osrs_venom_poison_severity(c->toxin_level), c->q->toxin_tick = w->tick + OSRS_POISON_PERIOD;
        return;
    }
    c->toxin = WORLD_TOXIN_NONE;
    if (w->tick + e->poison_ticks > c->q->poison_immune_until) c->q->poison_immune_until = w->tick + e->poison_ticks;
    if (w->tick + e->venom_ticks > c->q->venom_immune_until) c->q->venom_immune_until = w->tick + e->venom_ticks;
}

/* Compact sorted lookup of standard poisoned (p)/(p+)/(p++)/(kp) melee weapons and ranged weapons/ammo.
   kind bits: [1:0] tier 1=(p), 2=(p+), 3=(p++)/(kp); bit 2 = ranged (1/8 chance, initial dmg 2/3/4 vs melee 1/4, initial dmg 4/5/6). */
typedef struct {
    uint16_t obj;
    uint8_t kind;
} WorldPoisonObj;

static const WorldPoisonObj WORLD_POISON_OBJS[] = {
    {812, 5}, {813, 5}, {814, 5}, {815, 5}, {816, 5}, {817, 5}, {818, 5}, {831, 5}, {832, 5}, {833, 5},
    {834, 5}, {835, 5}, {836, 5}, {870, 5}, {871, 5}, {872, 5}, {873, 5}, {874, 5}, {875, 5}, {876, 5},
    {878, 5}, {883, 5}, {885, 5}, {887, 5}, {889, 5}, {891, 5}, {893, 5}, {1219, 1}, {1221, 1}, {1223, 1},
    {1225, 1}, {1227, 1}, {1229, 1}, {1231, 1}, {1233, 1}, {1235, 1}, {1251, 1}, {1253, 1}, {1255, 1}, {1257, 1},
    {1259, 1}, {1261, 1}, {1263, 1}, {3094, 5}, {3170, 3}, {3171, 3}, {3172, 3}, {3173, 3}, {3174, 3}, {3175, 3},
    {3176, 3}, {4582, 1}, {4584, 3}, {5616, 6}, {5617, 6}, {5618, 6}, {5619, 6}, {5620, 6}, {5621, 6}, {5622, 7},
    {5623, 7}, {5624, 7}, {5625, 7}, {5626, 7}, {5627, 7}, {5628, 6}, {5629, 6}, {5630, 6}, {5631, 6}, {5632, 6},
    {5633, 6}, {5634, 6}, {5635, 7}, {5636, 7}, {5637, 7}, {5638, 7}, {5639, 7}, {5640, 7}, {5641, 7}, {5642, 6},
    {5643, 6}, {5644, 6}, {5645, 6}, {5646, 6}, {5647, 6}, {5648, 7}, {5649, 7}, {5650, 7}, {5651, 7}, {5652, 7},
    {5653, 7}, {5654, 6}, {5655, 6}, {5656, 6}, {5657, 6}, {5658, 6}, {5659, 6}, {5660, 6}, {5661, 7}, {5662, 7},
    {5663, 7}, {5664, 7}, {5665, 7}, {5666, 7}, {5667, 7}, {5668, 2}, {5670, 2}, {5672, 2}, {5674, 2}, {5676, 2},
    {5678, 2}, {5680, 2}, {5682, 2}, {5684, 2}, {5686, 3}, {5688, 3}, {5690, 3}, {5692, 3}, {5694, 3}, {5696, 3},
    {5698, 3}, {5700, 3}, {5702, 3}, {5704, 2}, {5706, 2}, {5708, 2}, {5710, 2}, {5712, 2}, {5714, 2}, {5716, 2},
    {5718, 3}, {5720, 3}, {5722, 3}, {5724, 3}, {5726, 3}, {5728, 3}, {5730, 3}, {5734, 2}, {5736, 3}, {6061, 6},
    {6062, 7}, {6593, 1}, {6595, 2}, {6597, 3}, {8874, 1}, {8876, 2}, {8878, 3}, {9286, 5}, {9287, 5}, {9288, 5},
    {9289, 5}, {9290, 5}, {9291, 5}, {9292, 5}, {9293, 6}, {9294, 6}, {9295, 6}, {9296, 6}, {9297, 6}, {9298, 6},
    {9299, 6}, {9300, 7}, {9301, 7}, {9302, 7}, {9303, 7}, {9304, 7}, {9305, 7}, {9306, 7}, {10582, 1}, {10583, 2},
    {10584, 3}, {11227, 5}, {11228, 6}, {11229, 7}, {11231, 5}, {11233, 6}, {11234, 7}, {11379, 1}, {11381, 3}, {11382, 2},
    {11384, 3}, {11386, 1}, {11388, 3}, {11389, 2}, {11391, 3}, {11393, 1}, {11395, 3}, {11396, 2}, {11398, 3}, {11400, 1},
    {11402, 3}, {11403, 2}, {11405, 3}, {11407, 1}, {11409, 3}, {11410, 2}, {11412, 3}, {11414, 1}, {11416, 3}, {11417, 2},
    {11419, 3}, {13267, 1}, {13269, 2}, {13271, 3}, {19486, 5}, {19488, 6}, {19490, 7}, {21320, 5}, {21322, 6}, {21324, 7},
    {21332, 5}, {21334, 6}, {21336, 7}, {21924, 5}, {21926, 6}, {21928, 7}, {22734, 1}, {22737, 2}, {22740, 3}, {22743, 3},
    {22806, 5}, {22808, 6}, {22810, 7}, {25851, 5}, {25855, 6}, {25857, 7}, {27863, 1}, {27865, 2}, {27867, 3}, {28021, 1},
    {28023, 2}, {28025, 3}, {28043, 1}, {28045, 2}, {28047, 3},
};

#define WORLD_POISON_OBJ_COUNT ((int)(sizeof(WORLD_POISON_OBJS) / sizeof(WORLD_POISON_OBJS[0])))

static inline uint8_t world_poison_obj_kind(uint16_t obj) {
    if (obj == OSRS_OBJ_NONE) return 0;
    int lo = 0, hi = WORLD_POISON_OBJ_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (WORLD_POISON_OBJS[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < WORLD_POISON_OBJ_COUNT && WORLD_POISON_OBJS[lo].obj == obj ? WORLD_POISON_OBJS[lo].kind : 0;
}

/** Toxin of the wielded weapon (charged venom/poison or standard (p)/(p+)/(p++)/(kp)), plus poisoned quiver ammo when
    `check_quiver` is set (ranged attacks firing quiver ammo). Sets `*is_ranged_poison = 1` for 1/8-chance ranged poison. */
static inline WorldChargeToxin world_toxin_weapon_ex(const WorldAgent* a, int check_quiver, int* severity, int* is_ranged_poison) {
    *is_ranged_poison = 0;
    uint16_t obj = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (obj != OSRS_OBJ_NONE) {
        const WorldChargeObj* c = world_charge_obj(obj);
        if (c && c->form != WORLD_CHARGE_FORM_UNCHARGED && world_charge_row(c)->toxin != WORLD_CHARGE_TOXIN_NONE) {
            *severity = world_charge_row(c)->severity;
            return (WorldChargeToxin)world_charge_row(c)->toxin;
        }
        uint8_t pk = world_poison_obj_kind(obj);
        if (pk) {
            int tier = pk & 3, ranged = pk >> 2;
            *is_ranged_poison = ranged;
            *severity = osrs_poison_severity((ranged ? 1 : 3) + tier);
            return WORLD_CHARGE_TOXIN_POISON;
        }
    }
    if (check_quiver) {
        uint8_t qk = world_poison_obj_kind(a->worn.obj[OSRS_WEARPOS_QUIVER]);
        if (qk) {
            int tier = qk & 3;
            *is_ranged_poison = 1;
            *severity = osrs_poison_severity(1 + tier);
            return WORLD_CHARGE_TOXIN_POISON;
        }
    }
    return WORLD_CHARGE_TOXIN_NONE;
}

/** The toxin of the wielded weapon (WorldChargeToxin), with its poison severity. */
static inline WorldChargeToxin world_toxin_weapon(const WorldAgent* a, int* severity) {
    int ranged_p = 0;
    return world_toxin_weapon_ex(a, 0, severity, &ranged_p);
}

/** What the agent's hit of damage on NPC i inflicts, roll uniform in [0, 24) (wiki Venom, Poison, Serpentine helm): nothing for no
    damage; venom weapon 1/4 (100% with Serpentine helm); melee poison 1/4 (1/2 venom with helm); ranged/ammo poison 1/8 (1/4 venom
    with helm); any other weapon 1/6 venom with the helm. */
static inline void world_toxin_hit_npc_ex(World* w, uint32_t agent, uint32_t i, int damage, uint32_t roll, int check_quiver) {
    if (damage <= 0) return;
    const WorldAgent* a = &w->agents[agent];
    int severity = 0, ranged_p = 0, helm = world_toxin_helm(a);
    WorldChargeToxin t = world_toxin_weapon_ex(a, check_quiver, &severity, &ranged_p);
    if (t == WORLD_CHARGE_TOXIN_VENOM) {
        if (helm || roll < 6) world_toxin_venom_npc(w, i);
    } else if (t == WORLD_CHARGE_TOXIN_POISON) {
        if (helm) {
            if (roll < (ranged_p ? 6u : 12u)) world_toxin_venom_npc(w, i);
        } else if (roll < (ranged_p ? 3u : 6u)) {
            world_toxin_poison_npc(w, i, severity);
        }
    } else if (helm && roll < 4) {
        world_toxin_venom_npc(w, i);
    }
}

static inline void world_toxin_hit_npc(World* w, uint32_t agent, uint32_t i, int damage, uint32_t roll) {
    world_toxin_hit_npc_ex(w, agent, i, damage, roll, 0);
}

/** What the agent's hit of damage on player target inflicts, roll in [0, 24): venom 1/4, melee poison 1/4, ranged/ammo poison 1/8
    (Serpentine helm's venom effect works on monsters only). */
static inline void world_toxin_hit_player_ex(World* w, uint32_t agent, uint32_t target, int damage, uint32_t roll, int check_quiver) {
    if (damage <= 0) return;
    int severity = 0, ranged_p = 0;
    WorldChargeToxin t = world_toxin_weapon_ex(&w->agents[agent], check_quiver, &severity, &ranged_p);
    if (t == WORLD_CHARGE_TOXIN_VENOM && roll < 6) world_toxin_venom_agent(w, target);
    else if (t == WORLD_CHARGE_TOXIN_POISON && roll < (ranged_p ? 3u : 6u)) world_toxin_poison_agent(w, target, severity);
}

static inline void world_toxin_hit_player(World* w, uint32_t agent, uint32_t target, int damage, uint32_t roll) {
    world_toxin_hit_player_ex(w, agent, target, damage, roll, 0);
}


#endif
