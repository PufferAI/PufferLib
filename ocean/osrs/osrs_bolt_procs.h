#ifndef OSRS_BOLT_PROCS_H
#define OSRS_BOLT_PROCS_H

#include "osrs_combat.h"
#include "osrs_items.h"

typedef struct {
    int proc_triggered;
    int modified_damage;
} BoltProcResult;

static inline BoltProcResult osrs_resolve_bolt_proc(
    int bolt_item_idx, int base_damage, int hit_accurate,
    int max_hit, int ranged_level, int target_current_hp,
    int is_zcb_spec, uint32_t* rng_state
) {
    BoltProcResult r = { 0, base_damage };

    switch (bolt_item_idx) {

    case ITEM_DIAMOND_BOLTS_E:
    case ITEM_DIAMOND_DRAGON_BOLTS_E: {
        if (!hit_accurate && !is_zcb_spec) break;
        if (is_zcb_spec || encounter_roll_ratio_u16(rng_state, 11, 100)) {
            int effect_max = max_hit * (is_zcb_spec ? 126 : 115) / 100;
            r.proc_triggered = 1;
            r.modified_damage = encounter_rand_int(rng_state, effect_max + 1);
        }
        break;
    }

    case ITEM_OPAL_DRAGON_BOLTS: {
        if (is_zcb_spec || encounter_roll_ratio_u16(rng_state, 11, 200)) {
            int bonus = ranged_level / (is_zcb_spec ? 9 : 10);
            r.proc_triggered = 1;
            r.modified_damage = base_damage + bonus;
        }
        break;
    }

    case ITEM_RUBY_DRAGON_BOLTS_E: {
        if (!hit_accurate) break;
        if (is_zcb_spec || encounter_roll_ratio_u16(rng_state, 33, 500)) {
            int cap = is_zcb_spec ? 110 : 100;
            int effect_dmg = target_current_hp * (is_zcb_spec ? 22 : 20) / 100;
            if (effect_dmg > cap) effect_dmg = cap;
            r.proc_triggered = 1;
            r.modified_damage = effect_dmg;
        }
        break;
    }

    default:
        break;
    }

    return r;
}

typedef enum {
    OSRS_BOLT_NONE = 0,
    OSRS_BOLT_OPAL,
    OSRS_BOLT_JADE,
    OSRS_BOLT_PEARL,
    OSRS_BOLT_TOPAZ,
    OSRS_BOLT_SAPPHIRE,
    OSRS_BOLT_EMERALD,
    OSRS_BOLT_RUBY,
    OSRS_BOLT_DIAMOND,
    OSRS_BOLT_DRAGONSTONE,
    OSRS_BOLT_ONYX,
} OsrsBoltType;

enum {
    OSRS_BOLT_TGT_FIERY  = 1u << 0,
    OSRS_BOLT_TGT_DRAGON = 1u << 1,
    OSRS_BOLT_TGT_UNDEAD = 1u << 2,
};

typedef struct {
    int proc_triggered;
    int modified_damage;
    int attacker_hp_cost;
    int heal;
    int freeze;
    int poison;
    int prayer_drain;
    int prayer_restore;
    int magic_drain;
} OsrsBoltProcAllResult;

/** Unified enchanted bolt proc resolver covering all 10 enchanted bolt types (regular and dragon), Zaryte crossbow passive,
    Armadyl crossbow double-rate spec (`acb_spec`), ZCB guaranteed Evoke (`guaranteed`), and consistent Kandarin Hard Diary
    +10% activation scaling (`kandarin_diary`). Leaves `osrs_resolve_bolt_proc` untouched for encounter goldens. */
static inline OsrsBoltProcAllResult osrs_resolve_bolt_proc_all(
    OsrsBoltType bolt_type, int base_damage, int hit_accurate, int max_hit,
    int ranged_level, int target_current_hp, int attacker_current_hp,
    uint32_t target_flags, int zcb_weapon, int acb_spec, int guaranteed,
    int vs_npc, int kandarin_diary, uint32_t* rng_state
) {
    OsrsBoltProcAllResult r = {0, base_damage, 0, 0, 0, 0, 0, 0, 0};
    int permille = 0;
    switch (bolt_type) {
        case OSRS_BOLT_OPAL:        permille = 50; break;
        case OSRS_BOLT_JADE:        permille = 60; break;
        case OSRS_BOLT_PEARL:       permille = 60; break;
        case OSRS_BOLT_TOPAZ:       permille = vs_npc ? 0 : 40; break;
        case OSRS_BOLT_SAPPHIRE:    permille = vs_npc ? 0 : 50; break;
        case OSRS_BOLT_EMERALD:     permille = vs_npc ? 550 : 540; break;
        case OSRS_BOLT_RUBY:        permille = vs_npc ? 60 : 110; break;
        case OSRS_BOLT_DIAMOND:     permille = vs_npc ? 100 : 50; break;
        case OSRS_BOLT_DRAGONSTONE: permille = 60; break;
        case OSRS_BOLT_ONYX:        permille = vs_npc ? 110 : 100; break;
        default:                    return r;
    }
    if (!permille) return r;
    if (kandarin_diary) permille = permille * 11 / 10;
    if (acb_spec) permille *= 2;
    if (guaranteed ? !hit_accurate : !encounter_roll_ratio_u16(rng_state, (uint64_t)permille, 1000)) return r;

    switch (bolt_type) {
        case OSRS_BOLT_OPAL:
            r.proc_triggered = 1;
            r.modified_damage = base_damage + ranged_level / (zcb_weapon ? 9 : 10);
            break;
        case OSRS_BOLT_JADE:
            r.proc_triggered = 1;
            r.freeze = 8;
            break;
        case OSRS_BOLT_PEARL: {
            int div = (target_flags & OSRS_BOLT_TGT_FIERY) ? 15 : 20;
            r.proc_triggered = 1;
            r.modified_damage = base_damage + ranged_level / (zcb_weapon ? div - 2 : div);
            break;
        }
        case OSRS_BOLT_TOPAZ:
            if (!hit_accurate) break;
            r.proc_triggered = 1;
            r.magic_drain = 1;
            break;
        case OSRS_BOLT_SAPPHIRE:
            if (!hit_accurate) break;
            r.proc_triggered = 1;
            r.prayer_drain = ranged_level / 20;
            if (r.prayer_drain < 1) r.prayer_drain = 1;
            r.prayer_restore = r.prayer_drain / 2;
            if (r.prayer_restore < 1) r.prayer_restore = 1;
            break;
        case OSRS_BOLT_EMERALD:
            if (!hit_accurate) break;
            r.proc_triggered = 1;
            r.poison = 25;
            break;
        case OSRS_BOLT_RUBY: {
            int cost = attacker_current_hp / 10;
            if (cost < 1) break;
            int cap = zcb_weapon ? 110 : 100;
            int dmg = target_current_hp * (zcb_weapon ? 22 : 20) / 100;
            if (dmg > cap) dmg = cap;
            r.proc_triggered = 1;
            r.modified_damage = dmg;
            r.attacker_hp_cost = cost;
            break;
        }
        case OSRS_BOLT_DIAMOND: {
            int eff_max = max_hit * (zcb_weapon ? 126 : 115) / 100;
            r.proc_triggered = 1;
            r.modified_damage = encounter_rand_int(rng_state, eff_max + 1);
            break;
        }
        case OSRS_BOLT_DRAGONSTONE:
            if (!hit_accurate || (target_flags & (OSRS_BOLT_TGT_FIERY | OSRS_BOLT_TGT_DRAGON))) break;
            r.proc_triggered = 1;
            r.modified_damage = base_damage + ranged_level * 2 / (zcb_weapon ? 9 : 10);
            break;
        case OSRS_BOLT_ONYX: {
            if (!hit_accurate || (target_flags & OSRS_BOLT_TGT_UNDEAD)) break;
            int eff_max = max_hit * (zcb_weapon ? 132 : 120) / 100;
            r.proc_triggered = 1;
            r.modified_damage = encounter_rand_int(rng_state, eff_max + 1);
            r.heal = r.modified_damage / 4;
            break;
        }
        default:
            break;
    }
    return r;
}

#endif
