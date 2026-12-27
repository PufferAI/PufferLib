#ifndef OSRS_ANCIENT_MAGICKS_H
#define OSRS_ANCIENT_MAGICKS_H

#include <stdint.h>

/* The 16 Ancient Magicks combat spells (wiki Ancient Magicks, Smoke/Shadow/Blood/Ice spells; OpenRune AncientSpell.kt and
   AncientSpellEffects.kt). effect: smoke poison severity, shadow Attack drain percent of base, blood heal percent of the damage
   rolled, ice freeze ticks (5 ticks of immunity follow). Burst and barrage hit up to OSRS_ANCIENT_AOE_TARGETS in the 3x3 around the
   target's south-west tile in multi-way combat. A smoke hit poisons with chance 1 in OSRS_ANCIENT_SMOKE_POISON_CHANCE; a shadow hit
   drains only an undrained Attack. */
typedef enum { OSRS_ANCIENT_SMOKE, OSRS_ANCIENT_SHADOW, OSRS_ANCIENT_BLOOD, OSRS_ANCIENT_ICE } OsrsAncientElement;
typedef enum { OSRS_ANCIENT_RUSH, OSRS_ANCIENT_BURST, OSRS_ANCIENT_BLITZ, OSRS_ANCIENT_BARRAGE } OsrsAncientTier;

typedef enum {
    OSRS_SMOKE_RUSH, OSRS_SHADOW_RUSH, OSRS_BLOOD_RUSH, OSRS_ICE_RUSH,
    OSRS_SMOKE_BURST, OSRS_SHADOW_BURST, OSRS_BLOOD_BURST, OSRS_ICE_BURST,
    OSRS_SMOKE_BLITZ, OSRS_SHADOW_BLITZ, OSRS_BLOOD_BLITZ, OSRS_ICE_BLITZ,
    OSRS_SMOKE_BARRAGE, OSRS_SHADOW_BARRAGE, OSRS_BLOOD_BARRAGE, OSRS_ICE_BARRAGE,
    OSRS_ANCIENT_SPELL_COUNT
} OsrsAncientSpell;

typedef struct {
    const char* name;
    uint8_t element, tier, level, max_hit, effect;
} OsrsAncientSpellDef;

static const OsrsAncientSpellDef OSRS_ANCIENT_SPELLS[OSRS_ANCIENT_SPELL_COUNT] = {
    {"Smoke Rush", OSRS_ANCIENT_SMOKE, OSRS_ANCIENT_RUSH, 50, 13, 10},
    {"Shadow Rush", OSRS_ANCIENT_SHADOW, OSRS_ANCIENT_RUSH, 52, 14, 10},
    {"Blood Rush", OSRS_ANCIENT_BLOOD, OSRS_ANCIENT_RUSH, 56, 15, 25},
    {"Ice Rush", OSRS_ANCIENT_ICE, OSRS_ANCIENT_RUSH, 58, 16, 8},
    {"Smoke Burst", OSRS_ANCIENT_SMOKE, OSRS_ANCIENT_BURST, 62, 17, 10},
    {"Shadow Burst", OSRS_ANCIENT_SHADOW, OSRS_ANCIENT_BURST, 64, 18, 10},
    {"Blood Burst", OSRS_ANCIENT_BLOOD, OSRS_ANCIENT_BURST, 68, 21, 25},
    {"Ice Burst", OSRS_ANCIENT_ICE, OSRS_ANCIENT_BURST, 70, 22, 16},
    {"Smoke Blitz", OSRS_ANCIENT_SMOKE, OSRS_ANCIENT_BLITZ, 74, 23, 20},
    {"Shadow Blitz", OSRS_ANCIENT_SHADOW, OSRS_ANCIENT_BLITZ, 76, 24, 15},
    {"Blood Blitz", OSRS_ANCIENT_BLOOD, OSRS_ANCIENT_BLITZ, 80, 25, 25},
    {"Ice Blitz", OSRS_ANCIENT_ICE, OSRS_ANCIENT_BLITZ, 82, 26, 24},
    {"Smoke Barrage", OSRS_ANCIENT_SMOKE, OSRS_ANCIENT_BARRAGE, 86, 27, 20},
    {"Shadow Barrage", OSRS_ANCIENT_SHADOW, OSRS_ANCIENT_BARRAGE, 88, 28, 15},
    {"Blood Barrage", OSRS_ANCIENT_BLOOD, OSRS_ANCIENT_BARRAGE, 92, 29, 25},
    {"Ice Barrage", OSRS_ANCIENT_ICE, OSRS_ANCIENT_BARRAGE, 94, 30, 32},
};

#define OSRS_ANCIENT_AOE_TARGETS 9
#define OSRS_ANCIENT_SMOKE_POISON_CHANCE 8

static inline OsrsAncientSpell osrs_ancient_spell(OsrsAncientElement element, OsrsAncientTier tier) {
    return (OsrsAncientSpell)(tier * 4 + element);
}

static inline int osrs_ancient_multi(OsrsAncientSpell s) {
    return OSRS_ANCIENT_SPELLS[s].tier == OSRS_ANCIENT_BURST || OSRS_ANCIENT_SPELLS[s].tier == OSRS_ANCIENT_BARRAGE;
}

/** The highest spell of element that Magic level magic casts, the rush below its level. */
static inline OsrsAncientSpell osrs_ancient_best(OsrsAncientElement element, int magic) {
    for (int tier = OSRS_ANCIENT_BARRAGE; tier > OSRS_ANCIENT_RUSH; tier--)
        if (magic >= OSRS_ANCIENT_SPELLS[osrs_ancient_spell(element, (OsrsAncientTier)tier)].level)
            return osrs_ancient_spell(element, (OsrsAncientTier)tier);
    return osrs_ancient_spell(element, OSRS_ANCIENT_RUSH);
}

/** Hitpoints a blood spell heals for the damage it rolled on one target (before the target's hitpoints cap it). */
static inline int osrs_ancient_blood_heal(OsrsAncientSpell s, int damage) { return damage * OSRS_ANCIENT_SPELLS[s].effect / 100; }

/** Attack levels a shadow spell drains from a target of base Attack base whose current Attack is current, 0 when already drained. */
static inline int osrs_ancient_shadow_drain(OsrsAncientSpell s, int base, int current) {
    return current < base ? 0 : base * OSRS_ANCIENT_SPELLS[s].effect / 100;
}

#endif
