#ifndef OSRS_SPECIAL_ATTACKS_H
#define OSRS_SPECIAL_ATTACKS_H

#include <assert.h>

#include "osrs_combat.h"
#include "osrs_items.h"

#define BLOWPIPE_SPEC_ACC_MULT  2
#define BLOWPIPE_SPEC_DMG_NUM   3
#define BLOWPIPE_SPEC_DMG_DEN   2
#define BLOWPIPE_SPEC_HEAL_PCT  50
#define BLOWPIPE_SPEC_COST      50

static inline int osrs_voidwaker_min_hit(int max_hit) { return max_hit / 2; }
static inline int osrs_voidwaker_max_hit(int max_hit) { return max_hit * 3 / 2; }

/* Saradomin sword, Saradomin's Lightning (wiki Saradomin_sword, Special attack): 100% energy, the melee hit deals 10% more damage (max hit * 11/10) and
 * adds 1-16 Magic damage. The accuracy roll uses the attack bonus of the current stance against the target's Slash defence; when the melee hit misses the
 * Magic hit fails too. The Magic part always splashes on a player praying Protect from Magic (Mod Ash, 19 April 2020): perform_attack zeroes it there.
 * damage[0] is the melee hit, damage[1] the Magic hit; the Magic hit rolls no accuracy of its own. */
#define OSRS_SARADOMIN_LIGHTNING_COST 100
#define OSRS_SARADOMIN_LIGHTNING_MAGIC_MAX 16

/** Blowpipe special: accuracy and damage roll only; the caller applies the heal. */
static inline int osrs_blowpipe_spec_resolve(
    int base_att_roll, int base_max_hit,
    int target_def_level, int target_ranged_def_bonus,
    uint32_t* rng_state
) {
    int att_roll = base_att_roll * BLOWPIPE_SPEC_ACC_MULT;
    int def_roll = (target_def_level + 9) * (target_ranged_def_bonus + 64);
    int spec_max = base_max_hit * BLOWPIPE_SPEC_DMG_NUM / BLOWPIPE_SPEC_DMG_DEN;
    if (encounter_roll_hit_chance(rng_state, att_roll, def_roll))
        return encounter_rand_int(rng_state, spec_max + 1);
    return 0;
}

enum {
    OSRS_SPEC_F_MAGIC_HIT       = 1 << 0,
    OSRS_SPEC_F_BLOOD_SACRIFICE = 1 << 1,
    OSRS_SPEC_F_SPLASH_MULTI    = 1 << 2,
    OSRS_SPEC_F_SEVER_PRAYER    = 1 << 3,
    OSRS_SPEC_F_PIERCE_MELEE    = 1 << 4,
    OSRS_SPEC_F_WRATH_MARK      = 1 << 5,
    OSRS_SPEC_F_SPEAR_IMMUNE    = 1 << 6,
    OSRS_SPEC_F_ENERGY_STEAL    = 1 << 7,
    OSRS_SPEC_F_DOUBLE_ACC      = 1 << 8,
    OSRS_SPEC_F_NO_BOLT_PROC    = 1 << 9,
    OSRS_SPEC_F_ARMADYL_EYE     = 1 << 10,
    OSRS_SPEC_F_EVOKE           = 1 << 11,
    OSRS_SPEC_F_CHAINHIT        = 1 << 12,
    OSRS_SPEC_F_LIQUIFY_BOOST   = 1 << 13,
    OSRS_SPEC_F_DRAIN_OFFENSIVE = 1 << 14,
    OSRS_SPEC_F_CONDEMN_DRAIN   = 1 << 15,
};

typedef struct {
    int num_hits;
    int damage[4];
    int total_damage;
    int heal;
    int def_drain;
    int magic_def_drain;
    int prayer_restore;
    int freeze_ticks;
    int spec_cost;
    int attack_speed_override;  /* 0 = use weapon speed */
    int landed;                 /* the accuracy roll passed (set by the specials whose follow-up needs it: Zaryte crossbow) */
    int def_drain_magic_hits;   /* the caller lowers Defence by an eighth of the target's Magic level this many times (Tonalztics of Ralos) */
    int burn;
    int att_drain;
    int str_drain;
    int magic_drain;
    int poison_severity;
    int self_hp_cost;
    int speed_delta;
    int speed_cut;
    int prayer_overcap;
    int flags;
} SpecResult;

/** Spec energy cost by weapon item index. The Soulreaper axe consumes stacks instead of energy. */
static inline int osrs_spec_cost(int weapon_item_idx) {
    switch (weapon_item_idx) {
        case ITEM_AGS:                  return 50;
        case ITEM_DRAGON_CLAWS:         return 50;
        case ITEM_STATIUS_WARHAMMER:    return 35;
        case ITEM_BGS:                  return 50;
        case ITEM_ZGS:                  return 50;
        case ITEM_SGS:                  return 50;
        case ITEM_ANCIENT_GS:           return 50;
        case ITEM_VESTAS:               return 25;
        case ITEM_VESTAS_BLIGHTED:      return 25;
        case ITEM_ABYSSAL_DAGGER_BH:    return 35;
        case ITEM_ABYSSAL_DAGGER_BH_P_PLUS_PLUS: return 35;
        case ITEM_DRAGON_MACE_BH:       return 15;
        case ITEM_VOIDWAKER:            return 50;
        case ITEM_GRANITE_MAUL:         return 50;
        case ITEM_GRANITE_MAUL_ORNATE:  return 50;
        case ITEM_DRAGON_DAGGER:        return 25;
        case ITEM_ELDER_MAUL:           return 50;
        case ITEM_DRAGON_WARHAMMER:     return 50;
        case ITEM_TONALZTICS_OF_RALOS:  return 50;
        case ITEM_TOXIC_BLOWPIPE:       return 50;
        case ITEM_MAGIC_SHORTBOW_I:     return 50;
        case ITEM_DARK_BOW:             return 55;
        case ITEM_ZARYTE_CROSSBOW:      return 75;
        case ITEM_HEAVY_BALLISTA:       return 65;
        case ITEM_MORRIGANS_JAVELIN:    return 50;
        case ITEM_ARMADYL_CROSSBOW:    return 50;
        case ITEM_VOLATILE_STAFF:       return 55;
        case ITEM_EYE_OF_AYAK:          return 50;
        case ITEM_SARADOMIN_SWORD:      return OSRS_SARADOMIN_LIGHTNING_COST;
        default:                        return 0;
    }
}
/** Division (wiki, since 22 July 2026): 50% more accuracy, two throws of 0..75% of the max hit, each throw that deals damage lowers Defence by an
    eighth of the target's Magic level. With magic_level > 0 the second roll goes against the lowered Defence (NPCs); def_level and def_bonus
    are the target's Defence level and the ranged defence bonus the throw rolls against. */
static inline SpecResult osrs_tonalztics_division(int att_roll, int max_hit, int def_roll, int def_level, int magic_level, int def_bonus, uint32_t* rng_state) {
    SpecResult r = {0};
    r.spec_cost = 50;
    r.num_hits = 2;
    int spec_att = att_roll * 3 / 2;
    for (int i = 0; i < 2; i++) {
        if (!encounter_roll_hit_chance(rng_state, spec_att, def_roll)) continue;
        r.damage[i] = encounter_rand_int(rng_state, max_hit * 3 / 4 + 1);
        if (r.damage[i] == 0) continue;
        r.def_drain_magic_hits++;
        if (magic_level > 0) {
            def_level = def_level > magic_level / 8 ? def_level - magic_level / 8 : 0;
            def_roll = osrs_npc_def_roll(def_level, def_bonus);
        }
    }
    r.total_damage = r.damage[0] + r.damage[1];
    return r;
}

typedef enum { OSRS_DARK_BOW_DARKNESS, OSRS_DARK_BOW_DRAGON } OsrsDarkBowSpec;

/** Dark bow special, 55% (wiki Dark bow): two arrows with independent accuracy. Descent of Darkness 130% damage, at least 5 per arrow;
    Descent of Dragons (dragon arrows) 150%, at least 8. A missed arrow deals the minimum; a landed one rolls up to the boosted max
    and is held to 48 (news 3 March 2016: capped at 48 per arrow; Mod Ash 31 October 2022: rolls above 48 reduce to 48). */
static inline SpecResult osrs_dark_bow_spec(int att_roll, int max_hit, int def_roll, OsrsDarkBowSpec spec, uint32_t* rng_state) {
    SpecResult r = {0};
    int spec_max = spec == OSRS_DARK_BOW_DRAGON ? max_hit * 3 / 2 : max_hit * 13 / 10, min = spec == OSRS_DARK_BOW_DRAGON ? 8 : 5;
    r.spec_cost = 55;
    r.num_hits = 2;
    for (int i = 0; i < 2; i++) {
        int dmg = encounter_roll_hit_chance(rng_state, att_roll, def_roll) ? encounter_rand_int(rng_state, spec_max + 1) : min;
        r.damage[i] = dmg < min ? min : dmg > 48 ? 48 : dmg;
    }
    r.total_damage = r.damage[0] + r.damage[1];
    return r;
}

/** Resolve a special attack by weapon item index. */
static inline SpecResult osrs_resolve_spec(
    int weapon_item_idx, int att_roll, int max_hit,
    int def_roll, int target_def_level, uint32_t* rng_state
) {
    SpecResult r = {0};

    switch (weapon_item_idx) {

    case ITEM_AGS: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 11 / 8;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_DRAGON_CLAWS: {
        r.spec_cost = 50;
        r.num_hits = 4;

        int roll1 = encounter_roll_hit_chance(rng_state, att_roll, def_roll);
        int roll2 = encounter_roll_hit_chance(rng_state, att_roll, def_roll);
        int roll3 = encounter_roll_hit_chance(rng_state, att_roll, def_roll);
        int roll4 = encounter_roll_hit_chance(rng_state, att_roll, def_roll);

        if (roll1) {
            int low = max_hit;
            int high = max_hit + low - 1;
            int total = low + encounter_rand_int(rng_state, high - low + 1);
            r.damage[0] = total / 2;
            r.damage[1] = total / 4;
            r.damage[2] = total / 8;
            r.damage[3] = total / 8 + 1;
        } else if (roll2) {
            int low = max_hit * 3 / 4;
            int high = max_hit + low - 1;
            int total = low + encounter_rand_int(rng_state, high - low + 1);
            r.damage[0] = total / 2;
            r.damage[1] = total / 4;
            r.damage[2] = total / 4 + 1;
            r.damage[3] = 0;
        } else if (roll3) {
            int low = max_hit / 2;
            int high = max_hit + low - 1;
            int total = low + encounter_rand_int(rng_state, high - low + 1);
            r.damage[0] = total / 2;
            r.damage[1] = total / 2 + 1;
            r.damage[2] = 0;
            r.damage[3] = 0;
        } else if (roll4) {
            int low = max_hit / 4;
            int high = max_hit + low - 1;
            int total = low + encounter_rand_int(rng_state, high - low + 1);
            r.damage[0] = total + 1;
            r.damage[1] = 0;
            r.damage[2] = 0;
            r.damage[3] = 0;
        } else {
            if (encounter_rand_int(rng_state, 3) < 2) {
                r.damage[0] = 1; r.damage[1] = 1;
            }
            r.damage[2] = 0; r.damage[3] = 0;
        }
        r.total_damage = r.damage[0] + r.damage[1] + r.damage[2] + r.damage[3];
        break;
    }

    case ITEM_STATIUS_WARHAMMER: {
        int spec_att = att_roll * 5 / 4;
        int spec_max = max_hit * 5 / 4;
        r.spec_cost = 35;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            r.def_drain = target_def_level * 30 / 100;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_BGS: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 121 / 100;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            r.def_drain = r.damage[0];
        }
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_ZGS: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 11 / 10;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            if (r.damage[0] > 0) r.freeze_ticks = 32;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_SGS: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 11 / 10;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        r.total_damage = r.damage[0];
        if (r.total_damage > 0) {
            r.heal = r.total_damage / 2;
            if (r.heal < 10) r.heal = 10;
            r.prayer_restore = r.total_damage / 4;
            if (r.prayer_restore < 5) r.prayer_restore = 5;
        }
        break;
    }

    /* ancient godsword blood-prison delayed damage is NOT modeled here; the pvp
       layer approximates it with its own delayed hit */
    case ITEM_ANCIENT_GS: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 11 / 10;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_VESTAS_BLIGHTED:
    case ITEM_VESTAS: {
        int vls_max = max_hit * 6 / 5;
        int vls_min = max_hit / 5;
        int reduced_def = def_roll / 4;
        r.spec_cost = 25;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, reduced_def))
            r.damage[0] = vls_min + encounter_rand_int(rng_state, vls_max - vls_min + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_VOIDWAKER: {
        int vw_min = max_hit / 2;
        int vw_max = max_hit * 3 / 2;
        int reduced_def = def_roll / 4;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, reduced_def))
            r.damage[0] = vw_min + encounter_rand_int(rng_state, vw_max - vw_min + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_GRANITE_MAUL_ORNATE:
    case ITEM_GRANITE_MAUL: {
        r.spec_cost = osrs_spec_cost(weapon_item_idx);
        r.num_hits = 1;
        r.attack_speed_override = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_DRAGON_DAGGER: {
        int spec_att = att_roll * 23 / 20;
        int spec_max = max_hit * 23 / 20;
        r.spec_cost = 25;
        r.num_hits = 2;
        for (int i = 0; i < 2; i++) {
            if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
                r.damage[i] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }
    /* OSRS Wiki: Abyssal dagger (bh), Dragon mace (bh).
       The caller supplies slash/crush defence respectively. */
    case ITEM_ABYSSAL_DAGGER_BH_P_PLUS_PLUS:
    case ITEM_ABYSSAL_DAGGER_BH: {
        int spec_att = att_roll * 5 / 4;
        int spec_max = max_hit * 19 / 20;
        r.spec_cost = 35;
        r.num_hits = 2;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            r.damage[1] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case ITEM_DRAGON_MACE_BH: {
        int spec_att = att_roll * 5 / 4;
        int spec_max = max_hit * 3 / 2;
        r.spec_cost = 15;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll * 3 / 5))
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_SARADOMIN_SWORD: {
        r.spec_cost = OSRS_SARADOMIN_LIGHTNING_COST;
        r.num_hits = 2;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit * 11 / 10 + 1);
            r.damage[1] = 1 + encounter_rand_int(rng_state, OSRS_SARADOMIN_LIGHTNING_MAGIC_MAX);
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }


    case ITEM_ELDER_MAUL: {
        int spec_att = att_roll * 5 / 4;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            r.def_drain = target_def_level * 35 / 100;
        }
        r.total_damage = r.damage[0];
        break;
    }

    /* Smash (wiki Dragon_warhammer): unboosted accuracy, 50% more damage, a landed hit lowers Defence by 30%. */
    case ITEM_DRAGON_WARHAMMER: {
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.damage[0] = encounter_rand_int(rng_state, max_hit * 3 / 2 + 1);
            r.def_drain = target_def_level * 30 / 100;
        }
        r.total_damage = r.damage[0];
        break;
    }

    /* Division (wiki Tonalztics_of_Ralos): two throws at 50% more accuracy, each landed throw lowers Defence by 10% of the target's Magic level. */
    case ITEM_TONALZTICS_OF_RALOS:
        /* Against a player the second roll keeps the first roll's Defence (Mod Ash); NPCs use osrs_resolve_spec_npc. */
        r = osrs_tonalztics_division(att_roll, max_hit, def_roll, 0, 0, 0, rng_state);
        break;

    case ITEM_TOXIC_BLOWPIPE: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 3 / 2;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        r.total_damage = r.damage[0];
        r.heal = r.total_damage / 2;
        break;
    }

    case ITEM_MAGIC_SHORTBOW_I: {
        int spec_att = att_roll * 10 / 7;
        r.spec_cost = 50;
        r.num_hits = 2;
        for (int i = 0; i < 2; i++) {
            if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
                r.damage[i] = encounter_rand_int(rng_state, max_hit + 1);
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case ITEM_DARK_BOW: {
        int spec_max = max_hit * 3 / 2;
        if (spec_max > 48) spec_max = 48;
        r.spec_cost = 55;
        r.num_hits = 2;
        for (int i = 0; i < 2; i++) {
            if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
                int dmg = encounter_rand_int(rng_state, spec_max + 1);
                r.damage[i] = dmg < 8 ? 8 : dmg;
            } else {
                r.damage[i] = 8;
            }
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case ITEM_HEAVY_BALLISTA: {
        int spec_att = att_roll * 5 / 4;
        int spec_max = max_hit * 5 / 4;
        r.spec_cost = 65;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        r.total_damage = r.damage[0];
        break;
    }

    /* the ZCB guaranteed bolt proc is NOT rolled here: the caller must pass
       is_zcb_spec=1 to osrs_resolve_bolt_proc after this */
    case ITEM_ZARYTE_CROSSBOW: {
        int spec_att = att_roll * 2;
        r.spec_cost = 75;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    /* approximation: modeled VLS-like; the real javelin is an initial hit plus a
       bleed, which the pvp layer adds separately */
    case ITEM_MORRIGANS_JAVELIN: {
        int morr_max = max_hit * 6 / 5;
        int morr_min = max_hit / 5;
        int reduced_def = def_roll / 4;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, reduced_def))
            r.damage[0] = morr_min + encounter_rand_int(rng_state, morr_max - morr_min + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_ARMADYL_CROSSBOW: {
        int spec_att = att_roll * 2;
        r.spec_cost = 50;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
        r.total_damage = r.damage[0];
        break;
    }

    /* volatile max hit scales with magic level; the sim assumes 99 magic = 58 */
    case ITEM_VOLATILE_STAFF: {
        int spec_att = att_roll * 3 / 2;
        int vol_max = 58;
        r.spec_cost = 55;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll))
            r.damage[0] = encounter_rand_int(rng_state, vol_max + 1);
        r.total_damage = r.damage[0];
        break;
    }

    case ITEM_EYE_OF_AYAK: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 13 / 10;
        r.spec_cost = 50;
        r.num_hits = 1;
        r.attack_speed_override = 5;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            r.magic_def_drain = r.damage[0];
        }
        r.total_damage = r.damage[0];
        break;
    }

    default:
        break;
    }

    return r;
}

/** Rewrite an already-resolved special attack to the weapon's deterministic
    best outcome (guaranteed-max path). */
static inline void osrs_spec_result_force_max(
    SpecResult* r, int weapon_item_idx, int max_hit, int target_def_level
) {
    assert(r != NULL);
    SpecResult forced = {0};
    forced.spec_cost = osrs_spec_cost(weapon_item_idx);

    switch (weapon_item_idx) {
    case ITEM_AGS:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 11 / 8;
        break;

    case ITEM_DRAGON_CLAWS: {
        int total = 2 * max_hit - 1;
        forced.num_hits = 4;
        forced.damage[0] = total / 2;
        forced.damage[1] = total / 4;
        forced.damage[2] = total / 8;
        forced.damage[3] = total / 8 + 1;
        break;
    }

    case ITEM_STATIUS_WARHAMMER:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 5 / 4;
        forced.def_drain = target_def_level * 30 / 100;
        break;

    case ITEM_BGS:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 121 / 100;
        forced.def_drain = forced.damage[0];
        break;

    case ITEM_ZGS:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 11 / 10;
        if (forced.damage[0] > 0) forced.freeze_ticks = 32;
        break;

    case ITEM_SGS:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 11 / 10;
        if (forced.damage[0] > 0) {
            forced.heal = forced.damage[0] / 2;
            if (forced.heal < 10) forced.heal = 10;
            forced.prayer_restore = forced.damage[0] / 4;
            if (forced.prayer_restore < 5) forced.prayer_restore = 5;
        }
        break;

    case ITEM_ANCIENT_GS:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 11 / 10;
        break;

    case ITEM_VESTAS:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 6 / 5;
        break;

    case ITEM_VOIDWAKER:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 3 / 2;
        break;

    case ITEM_GRANITE_MAUL:
        forced.num_hits = 1;
        forced.damage[0] = max_hit;
        forced.attack_speed_override = 1;
        break;

    case ITEM_DRAGON_DAGGER: {
        int spec_max = max_hit * 23 / 20;
        forced.num_hits = 2;
        forced.damage[0] = spec_max;
        forced.damage[1] = spec_max;
        break;
    }

    case ITEM_ELDER_MAUL:
        forced.num_hits = 1;
        forced.damage[0] = max_hit;
        forced.def_drain = target_def_level * 35 / 100;
        break;

    case ITEM_TOXIC_BLOWPIPE:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 3 / 2;
        forced.heal = forced.damage[0] / 2;
        break;

    case ITEM_MAGIC_SHORTBOW_I:
        forced.num_hits = 2;
        forced.damage[0] = max_hit;
        forced.damage[1] = max_hit;
        break;

    case ITEM_DARK_BOW: {
        int spec_max = max_hit * 3 / 2;
        if (spec_max > 48) spec_max = 48;
        if (spec_max < 8) spec_max = 8;
        forced.num_hits = 2;
        forced.damage[0] = spec_max;
        forced.damage[1] = spec_max;
        break;
    }

    case ITEM_HEAVY_BALLISTA:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 5 / 4;
        break;

    case ITEM_ZARYTE_CROSSBOW:
        forced.num_hits = 1;
        forced.damage[0] = max_hit;
        break;

    case ITEM_MORRIGANS_JAVELIN:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 6 / 5;
        break;

    case ITEM_ARMADYL_CROSSBOW:
        forced.num_hits = 1;
        forced.damage[0] = max_hit;
        break;

    case ITEM_VOLATILE_STAFF:
        forced.num_hits = 1;
        forced.damage[0] = 58;
        break;

    case ITEM_EYE_OF_AYAK:
        forced.num_hits = 1;
        forced.damage[0] = max_hit * 13 / 10;
        forced.magic_def_drain = forced.damage[0];
        forced.attack_speed_override = 5;
        break;

    default:
        assert(!"osrs_spec_result_force_max called for a non-special weapon");
        break;
    }

    for (int i = 0; i < forced.num_hits && i < 4; i++)
        forced.total_damage += forced.damage[i];
    *r = forced;
}

/** What a spec's accuracy roll is made of, mirroring the multipliers inside osrs_resolve_spec: the attack roll becomes att_roll * att_num / att_den, the
    defence roll def_roll * def_num / def_den; `certain` specs roll nothing (Voidwaker). For melee specs `attack_type` / `defence_type` are the
    MeleeBonusType the roll reads (-1: the best bonus of the loadout / the same as the attack type), matching MELEE_SPEC_BONUS_TYPES and the defence
    overrides of perform_attack; -1 and -1 for ranged and magic specs. */
typedef struct { int att_num, att_den, def_num, def_den, certain, attack_type, defence_type; } OsrsSpecAccuracy;

static inline OsrsSpecAccuracy osrs_spec_accuracy(int weapon_item_idx) {
    OsrsSpecAccuracy a = {1, 1, 1, 1, 0, -1, -1};
    switch (weapon_item_idx) {
        case ITEM_AGS: case ITEM_BGS: case ITEM_ZGS: case ITEM_SGS: case ITEM_ANCIENT_GS:
            a.att_num = 2; a.attack_type = MELEE_BONUS_SLASH; break;
        case ITEM_DRAGON_CLAWS: a.attack_type = MELEE_BONUS_SLASH; break;
        case ITEM_STATIUS_WARHAMMER: a.att_num = 5; a.att_den = 4; a.attack_type = MELEE_BONUS_CRUSH; break;
        case ITEM_DRAGON_WARHAMMER: a.attack_type = MELEE_BONUS_CRUSH; break;
        case ITEM_TONALZTICS_OF_RALOS: a.att_num = 3; a.att_den = 2; break;
        case ITEM_VESTAS: case ITEM_VESTAS_BLIGHTED: a.def_den = 4; a.attack_type = MELEE_BONUS_SLASH; a.defence_type = MELEE_BONUS_STAB; break;
        case ITEM_VOIDWAKER: a.certain = 1; a.attack_type = MELEE_BONUS_SLASH; break;
        case ITEM_GRANITE_MAUL: case ITEM_GRANITE_MAUL_ORNATE: a.attack_type = MELEE_BONUS_CRUSH; break;
        case ITEM_DRAGON_DAGGER: a.att_num = 23; a.att_den = 20; a.attack_type = MELEE_BONUS_STAB; break;
        case ITEM_ABYSSAL_DAGGER_BH: case ITEM_ABYSSAL_DAGGER_BH_P_PLUS_PLUS: a.att_num = 5; a.att_den = 4; a.defence_type = MELEE_BONUS_SLASH; break;
        case ITEM_DRAGON_MACE_BH: a.att_num = 5; a.att_den = 4; a.def_num = 3; a.def_den = 5; a.defence_type = MELEE_BONUS_CRUSH; break;
        case ITEM_SARADOMIN_SWORD: a.defence_type = MELEE_BONUS_SLASH; break;
        case ITEM_ELDER_MAUL: a.att_num = 5; a.att_den = 4; a.attack_type = MELEE_BONUS_SLASH; break; /* the sim reads MELEE_SPEC_BONUS_TYPES[NONE] for it */
        case ITEM_TOXIC_BLOWPIPE: case ITEM_ZARYTE_CROSSBOW: case ITEM_ARMADYL_CROSSBOW: case ITEM_EYE_OF_AYAK: a.att_num = 2; break;
        case ITEM_MAGIC_SHORTBOW_I: a.att_num = 10; a.att_den = 7; break;
        case ITEM_HEAVY_BALLISTA: a.att_num = 5; a.att_den = 4; break;
        case ITEM_MORRIGANS_JAVELIN: a.def_den = 4; break;
        case ITEM_VOLATILE_STAFF: a.att_num = 3; a.att_den = 2; break;
        case ITEM_DARK_BOW: break;
        default: assert(!"osrs_spec_accuracy called for a non-special weapon");
    }
    return a;
}

/* ---- Soulreaper axe (wiki Soulreaper_axe, state of 22 July 2026).
 * Soul stacks: every attack made with the axe, hit or miss, adds one after its damage is rolled (cap 5). Each stack is +6% on the Strength level, additive with the
 * prayer multiplier (Piety 1.23 and 5 stacks: 1.53). A stack decays every 50 ticks without an attack with the axe; stacks stay when the weapon is switched
 * and do nothing for other weapons. Gaining stacks costs no hitpoints now.
 * Behead (special, no energy): consumes every stack; the strength bonus of the stacks is consumed first, then the swing gets +12% accuracy and +6% maximum and
 * minimum damage per stack consumed, against the defence of the style in use (slash here). Not modelled: the healing a decayed stack gave in 2024 (the wiki
 * leaves it unsaid after the 2026 change). Whether the minimum is 6% per stack of the unboosted maximum or of the boosted one is not stated: the unboosted is used. */
enum { OSRS_SOUL_STACKS_MAX = 5, OSRS_SOUL_DECAY_TICKS = 50 };

static inline int osrs_behead_max(int base_max_hit, int stacks) { return base_max_hit * (100 + 6 * stacks) / 100; }
static inline int osrs_behead_min(int base_max_hit, int stacks) { return base_max_hit * 6 * stacks / 100; }

/** Behead: `att_roll` is the plain slash attack roll, `base_max_hit` the max hit with the stacks' strength bonus consumed. */
static inline SpecResult osrs_resolve_behead(int att_roll, int base_max_hit, int def_roll, int stacks, uint32_t* rng_state) {
    SpecResult r = {0};
    r.num_hits = 1;
    int spec_att = att_roll * (100 + 12 * stacks) / 100;
    if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
        int lo = osrs_behead_min(base_max_hit, stacks), hi = osrs_behead_max(base_max_hit, stacks);
        r.landed = 1;
        r.damage[0] = lo + encounter_rand_int(rng_state, hi - lo + 1);
    }
    r.total_damage = r.damage[0];
    return r;
}

typedef enum {
    OSRS_SPEC_NONE = 0,
    OSRS_SPEC_THE_JUDGEMENT,
    OSRS_SPEC_WARSTRIKE,
    OSRS_SPEC_HEALING_BLADE,
    OSRS_SPEC_ICE_CLEAVE,
    OSRS_SPEC_BLOOD_SACRIFICE,
    OSRS_SPEC_SLICE_AND_DICE,
    OSRS_SPEC_BURNING_BARRAGE,
    OSRS_SPEC_SMASH_STATIUS,
    OSRS_SPEC_SMASH_DWH,
    OSRS_SPEC_PULVERIZE,
    OSRS_SPEC_FEINT,
    OSRS_SPEC_DISRUPT,
    OSRS_SPEC_QUICK_SMASH,
    OSRS_SPEC_QUICK_SMASH_ORNATE,
    OSRS_SPEC_PUNCTURE,
    OSRS_SPEC_ABYSSAL_PUNCTURE,
    OSRS_SPEC_ABYSSAL_PUNCTURE_BH,
    OSRS_SPEC_SHATTER,
    OSRS_SPEC_SHATTER_BH,
    OSRS_SPEC_CLEAVE,
    OSRS_SPEC_CLEAVE_BH,
    OSRS_SPEC_SEVER,
    OSRS_SPEC_WILD_STAB,
    OSRS_SPEC_SHOVE,
    OSRS_SPEC_SWEEP,
    OSRS_SPEC_POWERSTAB,
    OSRS_SPEC_ENERGY_DRAIN,
    OSRS_SPEC_BINDING_TENTACLE,
    OSRS_SPEC_PENANCE,
    OSRS_SPEC_SUNDER,
    OSRS_SPEC_SUNDER_BH,
    OSRS_SPEC_BACKSTAB,
    OSRS_SPEC_SNIPE,
    OSRS_SPEC_SHIELD_BASH,
    OSRS_SPEC_SARADOMINS_LIGHTNING,
    OSRS_SPEC_SARADOMINS_BLESSED_LIGHTNING,
    OSRS_SPEC_FAVOUR_OF_THE_WAR_GOD,
    OSRS_SPEC_HAMMER_BLOW,
    OSRS_SPEC_IMPALE,
    OSRS_SPEC_UNLEASH,
    OSRS_SPEC_WEAKEN,
    OSRS_SPEC_WEAKEN_EMBERLIGHT,
    OSRS_SPEC_EVISCERATE,
    OSRS_SPEC_BEAR_DOWN,
    OSRS_SPEC_BEHEAD,
    OSRS_SPEC_BLOOD_INFUSION,
    OSRS_SPEC_BREAK_SHACKLES,
    OSRS_SPEC_SPEAR_WALL,
    OSRS_SPEC_SPEAR_WALL_BH,
    OSRS_SPEC_FLAMES_OF_RALOS,
    OSRS_SPEC_WRATH_OF_AMASCUT,
    OSRS_SPEC_LIQUIFY,
    OSRS_SPEC_TOXIC_SIPHON,
    OSRS_SPEC_SNAPSHOT,
    OSRS_SPEC_SNAPSHOT_MSB,
    OSRS_SPEC_DESCENT_OF_DARKNESS,
    OSRS_SPEC_CONCENTRATED_SHOT,
    OSRS_SPEC_EVOKE,
    OSRS_SPEC_ARMADYL_EYE,
    OSRS_SPEC_PHANTOM_STRIKE,
    OSRS_SPEC_DIVISION,
    OSRS_SPEC_SCORCHING_SHACKLES,
    OSRS_SPEC_SWARM,
    OSRS_SPEC_ANNIHILATE,
    OSRS_SPEC_DUALITY,
    OSRS_SPEC_MOMENTUM_THROW,
    OSRS_SPEC_POWERSHOT,
    OSRS_SPEC_SOULSHOT,
    OSRS_SPEC_CHAINHIT,
    OSRS_SPEC_ECLIPSE,
    OSRS_SPEC_HAMSTRING,
    OSRS_SPEC_HAMSTRING_BH,
    OSRS_SPEC_IMMOLATE,
    OSRS_SPEC_INVOCATE,
    OSRS_SPEC_CONDEMN,
    OSRS_SPEC_SOUL_REND,
    OSRS_SPEC_SCATTER_ASHES,
    OSRS_SPEC_RAMPAGE,
    OSRS_SPEC_SANCTUARY,
    OSRS_SPEC_POWER_OF_DEATH,
    OSRS_SPEC_VIRULENCE,
    OSRS_SPEC_LUMBER_UP,
    OSRS_SPEC_ROCK_KNOCKER,
    OSRS_SPEC_FISHSTABBER,
    OSRS_SPEC_TUMEKENS_LIGHT,
    OSRS_SPEC_COUNT
} OsrsSpecKind;

typedef struct {
    int target_def_level;
    int target_base_att;
    int target_base_str;
    int target_base_def;
    int target_magic_level;
    int target_def_bonus;
    int target_size;
    int target_is_demon;
    int target_bound_ticks;
    int target_burn;
    int target_undamaged;
    int target_in_multi;
    int attacker_missing_prayer;
    int attacker_hp;
    int attacker_magic_level;
    int attacker_ranged_level;
    int attacker_spec_energy;
    int attacker_soul_stacks;
    int ammo_ranged_str;
    int magic_dmg_tenths;
    int is_dragon_arrows;
} OsrsSpecContext;

static inline int osrs_spec_kind_cost(OsrsSpecKind kind) {
    switch (kind) {
        case OSRS_SPEC_NONE:
        case OSRS_SPEC_BEHEAD:              return 0;
        case OSRS_SPEC_UNLEASH:             return 5;
        case OSRS_SPEC_CHAINHIT:            return 10;
        case OSRS_SPEC_SHATTER_BH:
        case OSRS_SPEC_CLEAVE_BH:           return 15;
        case OSRS_SPEC_FEINT:
        case OSRS_SPEC_PUNCTURE:
        case OSRS_SPEC_ABYSSAL_PUNCTURE:
        case OSRS_SPEC_SHATTER:
        case OSRS_SPEC_CLEAVE:
        case OSRS_SPEC_SHOVE:
        case OSRS_SPEC_IMPALE:
        case OSRS_SPEC_EVISCERATE:
        case OSRS_SPEC_BLOOD_INFUSION:
        case OSRS_SPEC_SCORCHING_SHACKLES:
        case OSRS_SPEC_DUALITY:
        case OSRS_SPEC_MOMENTUM_THROW:
        case OSRS_SPEC_HAMSTRING:
        case OSRS_SPEC_SCATTER_ASHES:       return 25;
        case OSRS_SPEC_SWEEP:
        case OSRS_SPEC_FLAMES_OF_RALOS:     return 30;
        case OSRS_SPEC_BURNING_BARRAGE:
        case OSRS_SPEC_SMASH_STATIUS:
        case OSRS_SPEC_ABYSSAL_PUNCTURE_BH:
        case OSRS_SPEC_POWERSHOT:           return 35;
        case OSRS_SPEC_WILD_STAB:           return 40;
        case OSRS_SPEC_THE_JUDGEMENT:
        case OSRS_SPEC_WARSTRIKE:
        case OSRS_SPEC_HEALING_BLADE:
        case OSRS_SPEC_ICE_CLEAVE:
        case OSRS_SPEC_BLOOD_SACRIFICE:
        case OSRS_SPEC_SLICE_AND_DICE:
        case OSRS_SPEC_SMASH_DWH:
        case OSRS_SPEC_PULVERIZE:
        case OSRS_SPEC_DISRUPT:
        case OSRS_SPEC_QUICK_SMASH_ORNATE:
        case OSRS_SPEC_ENERGY_DRAIN:
        case OSRS_SPEC_BINDING_TENTACLE:
        case OSRS_SPEC_PENANCE:
        case OSRS_SPEC_SUNDER:
        case OSRS_SPEC_SUNDER_BH:
        case OSRS_SPEC_SHIELD_BASH:
        case OSRS_SPEC_WEAKEN:
        case OSRS_SPEC_WEAKEN_EMBERLIGHT:
        case OSRS_SPEC_BEAR_DOWN:
        case OSRS_SPEC_BREAK_SHACKLES:
        case OSRS_SPEC_SPEAR_WALL:
        case OSRS_SPEC_SPEAR_WALL_BH:
        case OSRS_SPEC_TOXIC_SIPHON:
        case OSRS_SPEC_SNAPSHOT:
        case OSRS_SPEC_ARMADYL_EYE:
        case OSRS_SPEC_PHANTOM_STRIKE:
        case OSRS_SPEC_DIVISION:
        case OSRS_SPEC_SWARM:
        case OSRS_SPEC_ECLIPSE:
        case OSRS_SPEC_HAMSTRING_BH:
        case OSRS_SPEC_CONDEMN:
        case OSRS_SPEC_SOUL_REND:
        case OSRS_SPEC_VIRULENCE:           return 50;
        case OSRS_SPEC_SEVER:
        case OSRS_SPEC_SNAPSHOT_MSB:
        case OSRS_SPEC_DESCENT_OF_DARKNESS:
        case OSRS_SPEC_IMMOLATE:
        case OSRS_SPEC_INVOCATE:            return 55;
        case OSRS_SPEC_QUICK_SMASH:
        case OSRS_SPEC_POWERSTAB:
        case OSRS_SPEC_HAMMER_BLOW:
        case OSRS_SPEC_ANNIHILATE:          return 60;
        case OSRS_SPEC_SARADOMINS_BLESSED_LIGHTNING:
        case OSRS_SPEC_CONCENTRATED_SHOT:   return 65;
        case OSRS_SPEC_BACKSTAB:
        case OSRS_SPEC_SNIPE:
        case OSRS_SPEC_WRATH_OF_AMASCUT:
        case OSRS_SPEC_LIQUIFY:
        case OSRS_SPEC_EVOKE:
        case OSRS_SPEC_TUMEKENS_LIGHT:      return 75;
        case OSRS_SPEC_SARADOMINS_LIGHTNING:
        case OSRS_SPEC_FAVOUR_OF_THE_WAR_GOD:
        case OSRS_SPEC_SOULSHOT:
        case OSRS_SPEC_RAMPAGE:
        case OSRS_SPEC_SANCTUARY:
        case OSRS_SPEC_POWER_OF_DEATH:
        case OSRS_SPEC_LUMBER_UP:
        case OSRS_SPEC_ROCK_KNOCKER:
        case OSRS_SPEC_FISHSTABBER:         return 100;
        default:                            return 0;
    }
}

static inline int osrs_spec_kind_is_instant(OsrsSpecKind kind) {
    return kind == OSRS_SPEC_QUICK_SMASH || kind == OSRS_SPEC_QUICK_SMASH_ORNATE || kind == OSRS_SPEC_MOMENTUM_THROW;
}

static inline int osrs_spec_kind_is_magic(OsrsSpecKind kind) {
    switch (kind) {
        case OSRS_SPEC_IMMOLATE:
        case OSRS_SPEC_INVOCATE:
        case OSRS_SPEC_CONDEMN:
        case OSRS_SPEC_SOUL_REND:
        case OSRS_SPEC_SCATTER_ASHES:
            return 1;
        default:
            return 0;
    }
}

static inline OsrsSpecAccuracy osrs_spec_kind_accuracy(OsrsSpecKind kind) {
    OsrsSpecAccuracy a = {1, 1, 1, 1, 0, -1, -1};
    switch (kind) {
        case OSRS_SPEC_THE_JUDGEMENT:
        case OSRS_SPEC_WARSTRIKE:
        case OSRS_SPEC_HEALING_BLADE:
        case OSRS_SPEC_ICE_CLEAVE:
        case OSRS_SPEC_BLOOD_SACRIFICE:
        case OSRS_SPEC_BEAR_DOWN:
            a.att_num = 2; a.attack_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_SLICE_AND_DICE:
        case OSRS_SPEC_SWEEP:
        case OSRS_SPEC_CLEAVE:
            a.attack_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_CLEAVE_BH:
        case OSRS_SPEC_SEVER:
        case OSRS_SPEC_ENERGY_DRAIN:
            a.att_num = 5; a.att_den = 4; a.attack_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_FLAMES_OF_RALOS:
            a.att_num = 3; a.att_den = 2; a.attack_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_SMASH_STATIUS:
        case OSRS_SPEC_SHATTER:
        case OSRS_SPEC_PULVERIZE:
            a.att_num = 5; a.att_den = 4; a.attack_type = MELEE_BONUS_CRUSH; break;
        case OSRS_SPEC_SHATTER_BH:
            a.att_num = 5; a.att_den = 4; a.def_num = 3; a.def_den = 5; a.defence_type = MELEE_BONUS_CRUSH; break;
        case OSRS_SPEC_SHIELD_BASH:
            a.att_num = 6; a.att_den = 5; a.attack_type = MELEE_BONUS_CRUSH; break;
        case OSRS_SPEC_SMASH_DWH:
        case OSRS_SPEC_QUICK_SMASH:
        case OSRS_SPEC_QUICK_SMASH_ORNATE:
        case OSRS_SPEC_FAVOUR_OF_THE_WAR_GOD:
            a.attack_type = MELEE_BONUS_CRUSH; break;
        case OSRS_SPEC_FEINT:
            a.def_den = 4; a.attack_type = MELEE_BONUS_SLASH; a.defence_type = MELEE_BONUS_STAB; break;
        case OSRS_SPEC_DISRUPT:
            a.certain = 1; a.attack_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_PUNCTURE:
            a.att_num = 23; a.att_den = 20; a.attack_type = MELEE_BONUS_STAB; a.defence_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_ABYSSAL_PUNCTURE:
        case OSRS_SPEC_ABYSSAL_PUNCTURE_BH:
            a.att_num = 5; a.att_den = 4; a.defence_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_WILD_STAB:
            a.att_num = 5; a.att_den = 4; a.attack_type = MELEE_BONUS_STAB; break;
        case OSRS_SPEC_WEAKEN:
        case OSRS_SPEC_WEAKEN_EMBERLIGHT:
        case OSRS_SPEC_UNLEASH:
            a.defence_type = MELEE_BONUS_STAB; break;
        case OSRS_SPEC_EVISCERATE:
            a.att_num = 3; a.att_den = 2; a.attack_type = MELEE_BONUS_STAB; break;
        case OSRS_SPEC_SARADOMINS_LIGHTNING:
            a.defence_type = MELEE_BONUS_SLASH; break;
        case OSRS_SPEC_SUNDER:
        case OSRS_SPEC_SUNDER_BH:
        case OSRS_SPEC_WRATH_OF_AMASCUT:
        case OSRS_SPEC_LIQUIFY:
        case OSRS_SPEC_TOXIC_SIPHON:
        case OSRS_SPEC_EVOKE:
        case OSRS_SPEC_ARMADYL_EYE:
        case OSRS_SPEC_SWARM:
        case OSRS_SPEC_SOUL_REND:
            a.att_num = 2; break;
        case OSRS_SPEC_HAMMER_BLOW:
        case OSRS_SPEC_DIVISION:
        case OSRS_SPEC_IMMOLATE:
        case OSRS_SPEC_CONDEMN:
        case OSRS_SPEC_ECLIPSE:
        case OSRS_SPEC_HAMSTRING_BH:
            a.att_num = 3; a.att_den = 2; break;
        case OSRS_SPEC_SNAPSHOT:
        case OSRS_SPEC_SNAPSHOT_MSB:
            a.att_num = 10; a.att_den = 7; break;
        case OSRS_SPEC_CONCENTRATED_SHOT:
        case OSRS_SPEC_MOMENTUM_THROW:
            a.att_num = 5; a.att_den = 4; break;
        case OSRS_SPEC_PHANTOM_STRIKE:
            a.def_den = 4; break;
        case OSRS_SPEC_POWERSHOT:
        case OSRS_SPEC_SOULSHOT:
            a.certain = 1; break;
        default:
            break;
    }
    return a;
}

static inline int osrs_ranged_sure_max(int ranged_level, int ammo_ranged_str) {
    return ((ranged_level + 10) * (ammo_ranged_str + 64) + 320) / 640;
}

/** Resolve any OSRS special attack by OsrsSpecKind; delegates existing ITEM_* specials cleanly to the canonical implementations. */
static inline SpecResult osrs_resolve_spec_kind(
    OsrsSpecKind kind, int att_roll, int max_hit, int def_roll,
    const OsrsSpecContext* ctx, uint32_t* rng_state
) {
    SpecResult r = {0};
    int def_lvl = ctx ? ctx->target_def_level : 0;
    r.spec_cost = osrs_spec_kind_cost(kind);

    switch (kind) {
    case OSRS_SPEC_THE_JUDGEMENT:   return osrs_resolve_spec(ITEM_AGS, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_WARSTRIKE:       return osrs_resolve_spec(ITEM_BGS, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_HEALING_BLADE:   return osrs_resolve_spec(ITEM_SGS, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_ICE_CLEAVE:      return osrs_resolve_spec(ITEM_ZGS, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_BLOOD_SACRIFICE: {
        r = osrs_resolve_spec(ITEM_ANCIENT_GS, att_roll, max_hit, def_roll, def_lvl, rng_state);
        if (r.total_damage > 0) { r.landed = 1; r.flags |= OSRS_SPEC_F_BLOOD_SACRIFICE; }
        return r;
    }
    case OSRS_SPEC_SLICE_AND_DICE:  return osrs_resolve_spec(ITEM_DRAGON_CLAWS, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_SMASH_STATIUS:   return osrs_resolve_spec(ITEM_STATIUS_WARHAMMER, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_SMASH_DWH:       return osrs_resolve_spec(ITEM_DRAGON_WARHAMMER, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_PULVERIZE:       return osrs_resolve_spec(ITEM_ELDER_MAUL, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_FEINT:           return osrs_resolve_spec(ITEM_VESTAS, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_DISRUPT: {
        int vw_min = osrs_voidwaker_min_hit(max_hit);
        int vw_max = osrs_voidwaker_max_hit(max_hit);
        r.spec_cost = 50;
        r.num_hits = 1;
        r.damage[0] = vw_min + encounter_rand_int(rng_state, vw_max - vw_min + 1);
        r.total_damage = r.damage[0];
        r.landed = 1; r.flags |= OSRS_SPEC_F_MAGIC_HIT;
        return r;
    }
    case OSRS_SPEC_QUICK_SMASH:
        r = osrs_resolve_spec(ITEM_GRANITE_MAUL, att_roll, max_hit, def_roll, def_lvl, rng_state);
        r.spec_cost = osrs_spec_kind_cost(kind);
        return r;
    case OSRS_SPEC_QUICK_SMASH_ORNATE: return osrs_resolve_spec(ITEM_GRANITE_MAUL_ORNATE, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_PUNCTURE:           return osrs_resolve_spec(ITEM_DRAGON_DAGGER, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_ABYSSAL_PUNCTURE_BH: return osrs_resolve_spec(ITEM_ABYSSAL_DAGGER_BH, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_SHATTER_BH:         return osrs_resolve_spec(ITEM_DRAGON_MACE_BH, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_SARADOMINS_LIGHTNING: return osrs_resolve_spec(ITEM_SARADOMIN_SWORD, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_TOXIC_SIPHON:       return osrs_resolve_spec(ITEM_TOXIC_BLOWPIPE, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_SNAPSHOT:           return osrs_resolve_spec(ITEM_MAGIC_SHORTBOW_I, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_CONCENTRATED_SHOT: {
        r = osrs_resolve_spec(ITEM_HEAVY_BALLISTA, att_roll, max_hit, def_roll, def_lvl, rng_state);
        return r;
    }
    case OSRS_SPEC_EVOKE: {
        r = osrs_resolve_spec(ITEM_ZARYTE_CROSSBOW, att_roll, max_hit, def_roll, def_lvl, rng_state);
        r.flags |= OSRS_SPEC_F_EVOKE;
        return r;
    }
    case OSRS_SPEC_ARMADYL_EYE: {
        r = osrs_resolve_spec(ITEM_ARMADYL_CROSSBOW, att_roll, max_hit, def_roll, def_lvl, rng_state);
        if (r.total_damage > 0) r.landed = 1;
        r.flags |= OSRS_SPEC_F_ARMADYL_EYE;
        return r;
    }
    case OSRS_SPEC_PHANTOM_STRIKE: return osrs_resolve_spec(ITEM_MORRIGANS_JAVELIN, att_roll, max_hit, def_roll, def_lvl, rng_state);
    case OSRS_SPEC_DESCENT_OF_DARKNESS:
        return osrs_dark_bow_spec(att_roll, max_hit, def_roll, (ctx && ctx->is_dragon_arrows) ? OSRS_DARK_BOW_DRAGON : OSRS_DARK_BOW_DARKNESS, rng_state);
    case OSRS_SPEC_DIVISION:
        return osrs_tonalztics_division(att_roll, max_hit, def_roll, def_lvl,
            ctx ? ctx->target_magic_level : 0, ctx ? ctx->target_def_bonus : 0, rng_state);
    case OSRS_SPEC_BEHEAD:
        return osrs_resolve_behead(att_roll, max_hit, def_roll, ctx ? ctx->attacker_soul_stacks : 0, rng_state);
    case OSRS_SPEC_SOUL_REND:
        return osrs_resolve_spec(ITEM_EYE_OF_AYAK, att_roll, max_hit, def_roll, def_lvl, rng_state);

    case OSRS_SPEC_BURNING_BARRAGE: {
        r.num_hits = 3;
        int first = -1;
        for (int i = 0; i < 3 && first < 0; i++)
            if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) first = i;
        if (first < 0) {
            int outcome = encounter_rand_int(rng_state, 5);
            int chips = outcome == 0 ? 0 : outcome <= 2 ? 1 : 2;
            for (int i = 0; i < 3; i++) r.damage[i] = i < chips ? 1 : 0;
        } else {
            r.landed = 1;
            int low = max_hit * (3 - first) / 4;
            int high = max_hit + low;
            int dmg = low + encounter_rand_int(rng_state, high - low + 1);
            if (first == 0) {
                r.damage[0] = dmg / 2; r.damage[1] = dmg / 4; r.damage[2] = dmg / 4;
            } else if (first == 1) {
                r.damage[0] = dmg / 2 > 1 ? dmg / 2 - 1 : 0;
                r.damage[1] = r.damage[0];
                r.damage[2] = 2;
            } else {
                r.damage[0] = dmg > 2 ? dmg - 2 : 0;
                r.damage[1] = 1; r.damage[2] = 1;
            }
            for (int i = 0; i < 3; i++)
                if (encounter_rand_int(rng_state, 100) < 15 * (first + 1)) r.burn += 10;
        }
        r.total_damage = r.damage[0] + r.damage[1] + r.damage[2];
        break;
    }

    case OSRS_SPEC_ABYSSAL_PUNCTURE: {
        int spec_att = att_roll * 5 / 4;
        int spec_max = max_hit * 17 / 20;
        r.num_hits = 2;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            r.damage[1] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case OSRS_SPEC_SHATTER: {
        int spec_att = att_roll * 5 / 4;
        int spec_max = max_hit * 3 / 2;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_CLEAVE:
    case OSRS_SPEC_CLEAVE_BH: {
        int spec_att = kind == OSRS_SPEC_CLEAVE_BH ? att_roll * 5 / 4 : att_roll;
        int spec_max = max_hit * 5 / 4;
        r.num_hits = 1;
        if (kind == OSRS_SPEC_CLEAVE_BH) r.speed_delta = -1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SEVER: {
        int spec_att = att_roll * 5 / 4;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            r.flags |= OSRS_SPEC_F_SEVER_PRAYER;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_WILD_STAB: {
        int spec_att = att_roll * 5 / 4;
        int spec_max = max_hit * 5 / 4;
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_PIERCE_MELEE;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SHOVE: {
        r.num_hits = 1;
        r.landed = 1;
        r.freeze_ticks = 5;
        r.speed_delta = 1;
        break;
    }

    case OSRS_SPEC_SWEEP: {
        int spec_max = max_hit * 11 / 10;
        int big = ctx && ctx->target_size > 1;
        r.num_hits = big ? 2 : 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        if (big) {
            if (encounter_roll_hit_chance(rng_state, att_roll * 3 / 4, def_roll)) {
                r.landed = 1;
                r.damage[1] = encounter_rand_int(rng_state, spec_max + 1);
            }
        } else {
            r.flags |= OSRS_SPEC_F_SPLASH_MULTI;
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case OSRS_SPEC_POWERSTAB: {
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_SPLASH_MULTI;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_ENERGY_DRAIN: {
        int spec_att = att_roll * 5 / 4;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            r.flags |= OSRS_SPEC_F_ENERGY_STEAL;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_BINDING_TENTACLE: {
        r.num_hits = 1;
        r.freeze_ticks = 8;
        if (encounter_rand_int(rng_state, 2) == 0) r.poison_severity = 20;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_PENANCE: {
        int missing = ctx && ctx->attacker_missing_prayer > 0 ? ctx->attacker_missing_prayer : 0;
        int spec_max = max_hit * (200 + missing) / 200;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SUNDER:
    case OSRS_SPEC_SUNDER_BH: {
        int spec_att = att_roll * 2;
        int spec_max = kind == OSRS_SPEC_SUNDER_BH ? max_hit * 5 / 4 : max_hit * 11 / 10;
        r.num_hits = 1;
        if (kind == OSRS_SPEC_SUNDER_BH) r.speed_delta = -2;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            if (r.damage[0] > 0) r.def_drain = r.damage[0] / 10;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_BACKSTAB:
    case OSRS_SPEC_SNIPE: {
        r.num_hits = 1;
        int hit = (ctx && ctx->target_undamaged) ? 1 : encounter_roll_hit_chance(rng_state, att_roll, def_roll);
        if (hit) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            if (r.damage[0] > 0) r.def_drain = r.damage[0];
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SHIELD_BASH: {
        int spec_att = att_roll * 6 / 5;
        int multi = ctx && ctx->target_in_multi;
        r.num_hits = multi ? 2 : 1;
        r.flags |= OSRS_SPEC_F_SPLASH_MULTI;
        for (int k = 0; k < r.num_hits; k++) {
            if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
                r.landed = 1;
                r.damage[k] = encounter_rand_int(rng_state, max_hit + 1);
            }
        }
        if (r.landed) r.flags |= OSRS_SPEC_F_DRAIN_OFFENSIVE;
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case OSRS_SPEC_SARADOMINS_BLESSED_LIGHTNING: {
        int spec_max = max_hit * 5 / 4;
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_MAGIC_HIT;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_FAVOUR_OF_THE_WAR_GOD: {
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            r.prayer_restore = r.damage[0];
            r.prayer_overcap = 1;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_HAMMER_BLOW: {
        int spec_att = att_roll * 3 / 2;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1) + 5;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_IMPALE: {
        int spec_max = max_hit * 11 / 10;
        r.num_hits = 1;
        r.speed_delta = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_UNLEASH: {
        int energy = ctx ? ctx->attacker_spec_energy : 5;
        int steps = energy / 5;
        if (steps < 1) steps = 1;
        r.spec_cost = steps * 5;
        int spec_att = att_roll * (100 + 5 * steps) / 100;
        int spec_max = max_hit * (200 + 5 * steps) / 200;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_WEAKEN:
    case OSRS_SPEC_WEAKEN_EMBERLIGHT: {
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            int demon = ctx && ctx->target_is_demon;
            int pct = kind == OSRS_SPEC_WEAKEN_EMBERLIGHT && demon ? 15 : demon ? 10 : 5;
            int ba = ctx ? ctx->target_base_att : def_lvl;
            int bs = ctx ? ctx->target_base_str : def_lvl;
            int bd = ctx ? ctx->target_base_def : def_lvl;
            r.att_drain = ba * pct / 100 + 1;
            r.str_drain = bs * pct / 100 + 1;
            r.def_drain = bd * pct / 100 + 1;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_EVISCERATE: {
        int spec_att = att_roll * 3 / 2;
        int lo = max_hit * 3 / 20;
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_DOUBLE_ACC;
        if (encounter_roll_hit_chance_double(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = lo + encounter_rand_int(rng_state, max_hit - lo + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_BEAR_DOWN: {
        int spec_att = att_roll * 2;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            if (r.damage[0] > 0) r.burn = 20;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_BLOOD_INFUSION: {
        int lo = max_hit / 4;
        int hi = max_hit + lo;
        int m1 = hi / 2, m2 = hi - m1;
        int lo1 = lo / 2, lo2 = lo - lo1;
        r.num_hits = 2;
        if (ctx && ctx->attacker_hp / 4 >= 1) r.self_hp_cost = ctx->attacker_hp / 4;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = lo1 + encounter_rand_int(rng_state, m1 > lo1 ? m1 - lo1 + 1 : 1);
        }
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[1] = lo2 + encounter_rand_int(rng_state, m2 > lo2 ? m2 - lo2 + 1 : 1);
        }
        if (r.landed) r.speed_cut = 1;
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case OSRS_SPEC_BREAK_SHACKLES: {
        int bound = ctx && ctx->target_bound_ticks > 0 ? ctx->target_bound_ticks : 0;
        int spec_att = (int)((int64_t)att_roll * (1000 + 15 * bound) / 1000);
        int dmg_bonus = 15 * bound;
        if (dmg_bonus > 1125) dmg_bonus = 1125;
        int spec_max = max_hit * (1000 + dmg_bonus) / 1000;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SPEAR_WALL:
    case OSRS_SPEC_SPEAR_WALL_BH: {
        int bh = kind == OSRS_SPEC_SPEAR_WALL_BH;
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_SPEAR_IMMUNE | OSRS_SPEC_F_SPLASH_MULTI;
        if (bh) r.speed_delta = -1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            int d = encounter_rand_int(rng_state, max_hit + 1);
            r.damage[0] = bh ? d : d / 2;
            if (bh) {
                r.num_hits = 2;
                r.damage[1] = d * (50 + encounter_rand_int(rng_state, 26)) / 100;
            }
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case OSRS_SPEC_FLAMES_OF_RALOS: {
        int spec_att = att_roll * 3 / 2;
        int spec_max = max_hit * 3 / 2;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            if (r.damage[0] > 0) r.burn = 10;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_WRATH_OF_AMASCUT: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit * 5 / 4;
        r.num_hits = 1;
        r.attack_speed_override = 8;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            r.flags |= OSRS_SPEC_F_WRATH_MARK;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_LIQUIFY: {
        int spec_att = att_roll * 2;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            if (r.damage[0] > 0) r.flags |= OSRS_SPEC_F_LIQUIFY_BOOST;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SNAPSHOT_MSB: {
        int spec_att = att_roll * 10 / 7;
        r.num_hits = 2;
        for (int i = 0; i < 2; i++) {
            if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
                r.landed = 1;
                r.damage[i] = encounter_rand_int(rng_state, max_hit + 1);
            }
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case OSRS_SPEC_SCORCHING_SHACKLES: {
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
            if (ctx && ctx->target_is_demon) {
                r.freeze_ticks = 20;
                r.burn = 5;
            } else {
                r.burn = 1;
            }
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SWARM: {
        int spec_att = att_roll * 2;
        int spec_max = max_hit - max_hit * 6 / 10;
        r.num_hits = 4;
        for (int i = 0; i < 4; i++) {
            if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
                r.landed = 1;
                r.damage[i] = encounter_rand_int(rng_state, spec_max + 1);
                if (encounter_rand_int(rng_state, 4) == 0) r.poison_severity = 20;
            }
        }
        r.total_damage = r.damage[0] + r.damage[1] + r.damage[2] + r.damage[3];
        break;
    }

    case OSRS_SPEC_ANNIHILATE: {
        int spec_max = max_hit * 6 / 5;
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_NO_BOLT_PROC | OSRS_SPEC_F_SPLASH_MULTI;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_DUALITY: {
        r.num_hits = 2;
        for (int i = 0; i < 2; i++) {
            if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
                r.landed = 1;
                r.damage[i] = encounter_rand_int(rng_state, max_hit + 1);
            }
        }
        r.total_damage = r.damage[0] + r.damage[1];
        break;
    }

    case OSRS_SPEC_MOMENTUM_THROW: {
        int spec_att = att_roll * 5 / 4;
        r.num_hits = 1;
        r.attack_speed_override = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_POWERSHOT:
    case OSRS_SPEC_SOULSHOT: {
        int sure_max = ctx ? osrs_ranged_sure_max(ctx->attacker_ranged_level, ctx->ammo_ranged_str) : max_hit;
        if (sure_max < 1) sure_max = 1;
        r.num_hits = 1;
        r.landed = 1;
        r.damage[0] = 1 + encounter_rand_int(rng_state, sure_max);
        r.total_damage = r.damage[0];
        if (kind == OSRS_SPEC_SOULSHOT) r.magic_drain = r.damage[0];
        break;
    }

    case OSRS_SPEC_CHAINHIT: {
        int sure_max = ctx ? osrs_ranged_sure_max(ctx->attacker_ranged_level, ctx->ammo_ranged_str) : max_hit;
        r.num_hits = 1;
        r.speed_delta = 1;
        r.flags |= OSRS_SPEC_F_CHAINHIT;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, sure_max + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_ECLIPSE: {
        int burned = ctx && ctx->target_burn > 0 ? (ctx->target_burn < 50 ? ctx->target_burn : 50) : 0;
        int spec_att = att_roll * 3 / 2;
        int lo = burned / 2;
        int hi = max_hit + burned;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = hi > lo ? lo + encounter_rand_int(rng_state, hi - lo + 1) : lo;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_HAMSTRING:
    case OSRS_SPEC_HAMSTRING_BH: {
        int bh = kind == OSRS_SPEC_HAMSTRING_BH;
        int spec_att = bh ? att_roll * 3 / 2 : att_roll;
        int lo = max_hit * (bh ? 50 : 20) / 100;
        int hi = max_hit * (bh ? 150 : 120) / 100;
        r.num_hits = 1;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = hi > lo ? lo + encounter_rand_int(rng_state, hi - lo + 1) : lo;
            r.speed_cut = 1;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_IMMOLATE:
    case OSRS_SPEC_INVOCATE: {
        int lvl = ctx && ctx->attacker_magic_level > 0 ? ctx->attacker_magic_level : 99;
        int top = kind == OSRS_SPEC_IMMOLATE ? 58 : 44;
        int base = (99 + top * lvl) / 99;
        if (base > top) base = top;
        int spec_max = ctx ? base * (1000 + ctx->magic_dmg_tenths) / 1000 : base;
        int spec_att = kind == OSRS_SPEC_IMMOLATE ? att_roll * 3 / 2 : att_roll;
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_MAGIC_HIT;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            if (kind == OSRS_SPEC_INVOCATE && r.damage[0] > 0) {
                r.prayer_restore = r.damage[0] / 2;
                r.prayer_overcap = 2;
            }
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_CONDEMN: {
        int spec_att = att_roll * 3 / 2;
        int spec_max = max_hit * 3 / 2;
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_MAGIC_HIT;
        if (encounter_roll_hit_chance(rng_state, spec_att, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, spec_max + 1);
            r.flags |= OSRS_SPEC_F_CONDEMN_DRAIN;
        }
        r.total_damage = r.damage[0];
        break;
    }

    case OSRS_SPEC_SCATTER_ASHES: {
        r.num_hits = 1;
        r.flags |= OSRS_SPEC_F_MAGIC_HIT;
        if (encounter_roll_hit_chance(rng_state, att_roll, def_roll)) {
            r.landed = 1;
            r.damage[0] = encounter_rand_int(rng_state, max_hit + 1);
        }
        r.total_damage = r.damage[0];
        break;
    }

    default:
        break;
    }
    return r;
}

#endif /* OSRS_SPECIAL_ATTACKS_H */
