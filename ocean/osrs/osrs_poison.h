#ifndef OSRS_POISON_H
#define OSRS_POISON_H

/* https://oldschool.runescape.wiki/w/Poison: severity loses one per 30 ticks. */
enum { OSRS_POISON_PERIOD = 30 };

/** Damage of a poison pulse at severity (wiki Poison: floor((severity + 4) / 5)). */
static inline int osrs_poison_damage(int severity) { return (severity + 4) / 5; }

/** The severity whose first pulse deals damage (OpenRune PlayerPoison.severityForInitialDamage). */
static inline int osrs_poison_severity(int damage) { return 5 * damage - 4; }

/** A new poison of severity replaces a running one of current only when it hits harder (OpenRune PlayerPoison.applyPoison). */
static inline int osrs_poison_overrides(int current, int severity) {
    int a = osrs_poison_damage(current), b = osrs_poison_damage(severity);
    return b > a || (b == a && severity > current);
}

/** Damage of the venom pulse after strikes earlier ones (wiki Venom: 6, 2 more each pulse, at most 20). */
static inline int osrs_venom_damage(int strikes) { return 6 + 2 * strikes < 20 ? 6 + 2 * strikes : 20; }

/** Severity of the poison venom turns into after strikes pulses: the damage of its last pulse, 6 before the first (OpenRune
    PlayerVenom.reduceToPoison; wiki Poison: venom converted to poison on a venom-immune monster, severity 26). */
static inline int osrs_venom_poison_severity(int strikes) { return osrs_poison_severity(osrs_venom_damage(strikes > 0 ? strikes - 1 : 0)); }

#endif
