#ifndef OSRS_ITEMS_H
#define OSRS_ITEMS_H

#include <assert.h>
#include <stdint.h>
#include <stddef.h>

typedef enum {
    SLOT_HEAD = 0,
    SLOT_CAPE = 1,
    SLOT_NECK = 2,
    SLOT_WEAPON = 3,
    SLOT_BODY = 4,
    SLOT_SHIELD = 5,
    SLOT_LEGS = 6,
    SLOT_HANDS = 7,
    SLOT_FEET = 8,
    SLOT_RING = 9,
    SLOT_AMMO = 10,
    NUM_EQUIPMENT_SLOTS = 11
} EquipmentSlot;

typedef enum {
    OSRS_ITEM_EFFECT_NONE = 0,
    OSRS_ITEM_EFFECT_TWISTED_BOW = 1u << 0,
    OSRS_ITEM_EFFECT_VIRTUS_PIECE = 1u << 1,
    OSRS_ITEM_EFFECT_CONFLICTION = 1u << 2,
    OSRS_ITEM_EFFECT_SANG_HEAL = 1u << 3,
    OSRS_ITEM_EFFECT_RECOIL_RING = 1u << 4,
    OSRS_ITEM_EFFECT_LIGHTBEARER = 1u << 5,
    OSRS_ITEM_EFFECT_DHAROK_PIECE = 1u << 6,
    OSRS_ITEM_EFFECT_ELYSIAN = 1u << 7,
    OSRS_ITEM_EFFECT_CRYSTAL_ARMOUR = 1u << 8,
    OSRS_ITEM_EFFECT_DRAGON_HUNTER_WAND = 1u << 9,
    OSRS_ITEM_EFFECT_ECHO_BOOTS = 1u << 10,
    OSRS_ITEM_EFFECT_BLOOD_FURY = 1u << 11,
    OSRS_ITEM_EFFECT_VENOM_IMMUNE = 1u << 12,
    OSRS_ITEM_EFFECT_FANG = 1u << 13,
    OSRS_ITEM_EFFECT_TUMEKENS_SHADOW = 1u << 14,
    OSRS_ITEM_EFFECT_VENATOR_BOUNCE = 1u << 15,
} OsrsItemEffectMask;

typedef struct {
    uint16_t item_id;
    char name[32];
    uint8_t slot;
    uint8_t two_handed;
    uint8_t attack_speed;
    uint8_t attack_range;
    int16_t attack_stab;
    int16_t attack_slash;
    int16_t attack_crush;
    int16_t attack_magic;
    int16_t attack_ranged;
    int16_t defence_stab;
    int16_t defence_slash;
    int16_t defence_crush;
    int16_t defence_magic;
    int16_t defence_ranged;
    int16_t melee_strength;
    int16_t ranged_strength;
    int16_t magic_damage;
    int16_t prayer;
    uint32_t effect_mask;
} Item;

#include "osrs_items_generated.h"

/* The world also resolves specials for weapons outside the fixed encounter
 * gear table. These keys name combat effects, not extra ITEM_DATABASE rows. */
enum {
    ITEM_ABYSSAL_DAGGER_BH = NUM_ITEMS,
    ITEM_ABYSSAL_DAGGER_BH_P_PLUS_PLUS,
    ITEM_DRAGON_MACE_BH,
    ITEM_GRANITE_MAUL_ORNATE,
    ITEM_VESTAS_BLIGHTED,
    ITEM_DRAGON_WARHAMMER,
    ITEM_SARADOMIN_SWORD,
    ITEM_TONALZTICS_OF_RALOS,
    OSRS_COMBAT_ITEM_COUNT,
};
static_assert((int)OSRS_COMBAT_ITEM_COUNT <= (int)ITEM_NONE, "combat key overlaps ITEM_NONE");

static inline const Item* get_item(uint8_t item_index) {
    if (item_index >= NUM_ITEMS) return NULL;
    return &ITEM_DATABASE[item_index];
}

static inline int item_supports_ancient_autocast(uint8_t item_index) {
    return item_index == ITEM_KODAI_WAND || item_index == ITEM_DRAGON_HUNTER_WAND;
}

static inline int get_item_attack_style(uint8_t item_index) {
    switch (item_index) {
        case ITEM_WHIP:
        case ITEM_DRAGON_DAGGER:
        case ITEM_GHRAZI_RAPIER:
        case ITEM_INQUISITORS_MACE:
        case ITEM_DRAGON_CLAWS:
        case ITEM_AGS:
        case ITEM_ANCIENT_GS:
        case ITEM_GRANITE_MAUL:
        case ITEM_ELDER_MAUL:
        case ITEM_SGS:
        case ITEM_SCYTHE_OF_VITUR:
        case ITEM_OSMUMTENS_FANG:
        case ITEM_ABYSSAL_TENTACLE:
        case ITEM_VESTAS:
        case ITEM_VOIDWAKER:
        case ITEM_STATIUS_WARHAMMER:
            return 1;
        case ITEM_RUNE_CROSSBOW:
        case ITEM_ARMADYL_CROSSBOW:
        case ITEM_ZARYTE_CROSSBOW:
        case ITEM_DARK_BOW:
        case ITEM_HEAVY_BALLISTA:
        case ITEM_MORRIGANS_JAVELIN:
        case ITEM_MAGIC_SHORTBOW_I:
        case ITEM_BOW_OF_FAERDHINEN:
        case ITEM_TWISTED_BOW:
        case ITEM_TOXIC_BLOWPIPE:
        case ITEM_VENATOR_BOW:
            return 2;
        case ITEM_AHRIM_STAFF:
        case ITEM_STAFF_OF_DEAD:
        case ITEM_KODAI_WAND:
        case ITEM_DRAGON_HUNTER_WAND:
        case ITEM_VOLATILE_STAFF:
        case ITEM_ZURIELS_STAFF:
        case ITEM_TRIDENT_OF_SWAMP:
        case ITEM_SANGUINESTI_STAFF:
        case ITEM_EYE_OF_AYAK:
        case ITEM_TUMEKENS_SHADOW:
            return 3;
        default:
            return 0;
    }
}

static inline int item_is_two_handed(uint8_t item_index) {
    if (item_index >= NUM_ITEMS) return 0;
    return ITEM_DATABASE[item_index].slot == SLOT_WEAPON &&
           ITEM_DATABASE[item_index].two_handed;
}

static inline uint8_t osrs_suppress_shield_for_two_handed_weapon(
    uint8_t weapon_item,
    uint8_t shield_item
) {
    return item_is_two_handed(weapon_item) ? ITEM_NONE : shield_item;
}

#define STAT_NORM_ATTACK 150.0f
#define STAT_NORM_DEFENCE 100.0f
#define STAT_NORM_STRENGTH 150.0f
#define STAT_NORM_MAGIC_DMG 30.0f
#define STAT_NORM_PRAYER 10.0f
#define STAT_NORM_SPEED 10.0f
#define STAT_NORM_RANGE 15.0f

/* Cache objs that autocast the Ancient Magicks (wiki Autocast, Ancient Magicks; OpenRune AutocastWeapons.AncientAutocastWeapons, osrs-dumps
   symbols/obj.sym): Ancient staff, the ancient sceptres, Thammaron's and Accursed sceptre (a), Blue Moon spear, master, dragon hunter and
   kodai wands, the nightmare staves, their beta, bounty and deadman variants. Ahrim's staff is left out (wiki: only with the full Ahrim's set
   and the amulet of the damned). Sorted. */
static const uint16_t OSRS_ANCIENT_AUTOCAST_OBJS[] = {
    4675, 6914, 20560, 21006, 22555, 23626, 24422, 24424, 24425, 25489, 25490, 25491, 25492, 25517, 27624, 27626, 27665, 27679, 27788,
    28260, 28262, 28264, 28266, 28473, 28474, 28475, 28476, 28988, 29602, 29609, 29849, 30070,
};

static inline int osrs_obj_ancient_autocast(uint16_t obj) {
    for (size_t k = 0; k < sizeof(OSRS_ANCIENT_AUTOCAST_OBJS) / sizeof(OSRS_ANCIENT_AUTOCAST_OBJS[0]); k++)
        if (OSRS_ANCIENT_AUTOCAST_OBJS[k] == obj) return 1;
    return 0;
}

#endif
