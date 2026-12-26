#ifndef OSRS_OBJ_TABLE_H
#define OSRS_OBJ_TABLE_H

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "osrs_items.h"

#define OSRS_OBJ_NONE 0xFFFFu

typedef enum {
    OSRS_OBJ_STACKABLE = 1u << 0,
    OSRS_OBJ_MEMBERS = 1u << 1,
    OSRS_OBJ_TRADEABLE = 1u << 2,
    OSRS_OBJ_GE_TRADEABLE = 1u << 3,
    OSRS_OBJ_NO_BANK = 1u << 4,
    OSRS_OBJ_STACK_NEVER = 1u << 5,
} OsrsObjFlag;

typedef enum {
    OSRS_OBJ_FORM_ABSENT = 0,
    OSRS_OBJ_FORM_NORMAL,
    OSRS_OBJ_FORM_CERT,
    OSRS_OBJ_FORM_PLACEHOLDER,
} OsrsObjForm;

typedef enum {
    OSRS_WEARPOS_HAT = 0,
    OSRS_WEARPOS_BACK = 1,
    OSRS_WEARPOS_FRONT = 2,
    OSRS_WEARPOS_RIGHT_HAND = 3,
    OSRS_WEARPOS_TORSO = 4,
    OSRS_WEARPOS_LEFT_HAND = 5,
    OSRS_WEARPOS_ARMS = 6,
    OSRS_WEARPOS_LEGS = 7,
    OSRS_WEARPOS_HEAD = 8,
    OSRS_WEARPOS_HANDS = 9,
    OSRS_WEARPOS_FEET = 10,
    OSRS_WEARPOS_JAW = 11,
    OSRS_WEARPOS_RING = 12,
    OSRS_WEARPOS_QUIVER = 13,
    OSRS_WEARPOS_NONE = 0xFF,
} OsrsWearpos;

typedef enum {
    OSRS_OBJ_BONUS_ATTACK_STAB = 0,
    OSRS_OBJ_BONUS_ATTACK_SLASH,
    OSRS_OBJ_BONUS_ATTACK_CRUSH,
    OSRS_OBJ_BONUS_ATTACK_MAGIC,
    OSRS_OBJ_BONUS_ATTACK_RANGED,
    OSRS_OBJ_BONUS_DEFENCE_STAB,
    OSRS_OBJ_BONUS_DEFENCE_SLASH,
    OSRS_OBJ_BONUS_DEFENCE_CRUSH,
    OSRS_OBJ_BONUS_DEFENCE_MAGIC,
    OSRS_OBJ_BONUS_DEFENCE_RANGED,
    OSRS_OBJ_BONUS_MELEE_STRENGTH,
    OSRS_OBJ_BONUS_PRAYER,
    OSRS_OBJ_BONUS_RANGED_STRENGTH,
    OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS,
    OSRS_OBJ_BONUS_COUNT,
} OsrsObjBonus;

/** One wearable obj. bonus: cache params 0-12 then param 299 in tenths of a percent. req_skill: cache stat id or 0xFF. */
typedef struct {
    int16_t bonus[OSRS_OBJ_BONUS_COUNT];
    int16_t worn_weight_g;
    uint8_t wearpos[3];
    uint8_t attack_speed;
    uint8_t req_skill[2];
    uint8_t req_level[2];
} OsrsObjEquip;

#include "osrs_obj_table_generated.h"

static inline void osrs_obj_check(uint32_t id) {
    if (id >= OSRS_OBJ_COUNT || OSRS_OBJ_FORM[id] == OSRS_OBJ_FORM_ABSENT) {
        fprintf(stderr, "osrs obj table: no obj %u\n", id);
        abort();
    }
}

static inline OsrsObjForm osrs_obj_form(uint32_t id) {
    osrs_obj_check(id);
    return (OsrsObjForm)OSRS_OBJ_FORM[id];
}

static inline int osrs_obj_has(uint32_t id, OsrsObjFlag flag) {
    osrs_obj_check(id);
    return (OSRS_OBJ_FLAGS[id] & flag) != 0;
}

static inline int32_t osrs_obj_value(uint32_t id) {
    osrs_obj_check(id);
    return OSRS_OBJ_VALUE[id];
}

static inline int32_t osrs_obj_high_alch(uint32_t id) {
    osrs_obj_check(id);
    return OSRS_OBJ_HIGH_ALCH[id];
}

static inline int32_t osrs_obj_low_alch(uint32_t id) {
    osrs_obj_check(id);
    return OSRS_OBJ_LOW_ALCH[id];
}

/** Weight in grams while held in the inventory: 0 for stackables. */
static inline int16_t osrs_obj_held_weight_g(uint32_t id) {
    osrs_obj_check(id);
    return OSRS_OBJ_HELD_WEIGHT_G[id];
}

/** The other form of a noted pair: the note of an item, the item of a note, OSRS_OBJ_NONE if the obj has no note. */
static inline uint16_t osrs_obj_cert_link(uint32_t id) {
    osrs_obj_check(id);
    return OSRS_OBJ_CERT_LINK[id];
}

/** The other side of a placeholder pair, OSRS_OBJ_NONE if the obj leaves no placeholder. */
static inline uint16_t osrs_obj_placeholder_link(uint32_t id) {
    osrs_obj_check(id);
    return OSRS_OBJ_PLACEHOLDER_LINK[id];
}

/** The unnoted obj: a note's item, any other obj itself. */
static inline uint16_t osrs_obj_uncert(uint32_t id) {
    return osrs_obj_form(id) == OSRS_OBJ_FORM_CERT ? OSRS_OBJ_CERT_LINK[id] : (uint16_t)id;
}

static inline const OsrsObjEquip* osrs_obj_equip(uint32_t id) {
    osrs_obj_check(id);
    uint16_t row = OSRS_OBJ_EQUIP_ROW[id];
    return row == OSRS_OBJ_NONE ? NULL : &OSRS_OBJ_EQUIP[row];
}

static inline EquipmentSlot osrs_wearpos_equipment_slot(uint8_t wearpos) {
    switch (wearpos) {
        case OSRS_WEARPOS_HAT: return SLOT_HEAD;
        case OSRS_WEARPOS_BACK: return SLOT_CAPE;
        case OSRS_WEARPOS_FRONT: return SLOT_NECK;
        case OSRS_WEARPOS_RIGHT_HAND: return SLOT_WEAPON;
        case OSRS_WEARPOS_TORSO: return SLOT_BODY;
        case OSRS_WEARPOS_LEFT_HAND: return SLOT_SHIELD;
        case OSRS_WEARPOS_LEGS: return SLOT_LEGS;
        case OSRS_WEARPOS_HANDS: return SLOT_HANDS;
        case OSRS_WEARPOS_FEET: return SLOT_FEET;
        case OSRS_WEARPOS_RING: return SLOT_RING;
        case OSRS_WEARPOS_QUIVER: return SLOT_AMMO;
    }
    fprintf(stderr, "osrs obj table: wearpos %u is not an equipment slot\n", wearpos);
    abort();
}

/** A weapon that also occupies the shield slot. */
static inline int osrs_obj_equip_two_handed(const OsrsObjEquip* e) {
    return e->wearpos[0] == OSRS_WEARPOS_RIGHT_HAND &&
        (e->wearpos[1] == OSRS_WEARPOS_LEFT_HAND || e->wearpos[2] == OSRS_WEARPOS_LEFT_HAND);
}

/** Canonical cache build 241 obj for a combat key. The v22 encounters use
 * 13867 for Zuriel's staff; in this cache that is a mushroom placeholder. */
static inline uint16_t osrs_item_index_obj(int key) {
    switch (key) {
        case ITEM_ZURIELS_STAFF: return 22647;
        case ITEM_ABYSSAL_DAGGER_BH: return 27861;
        case ITEM_ABYSSAL_DAGGER_BH_P_PLUS_PLUS: return 27867;
        case ITEM_DRAGON_MACE_BH: return 27857;
        case ITEM_GRANITE_MAUL_ORNATE: return 24225;
        case ITEM_VESTAS_BLIGHTED: return 24617;
        case ITEM_DRAGON_WARHAMMER: return 13576;
        case ITEM_SARADOMIN_SWORD: return 11838;
        case ITEM_TONALZTICS_OF_RALOS: return 28922;
    }
    if (key < 0 || key >= NUM_ITEMS) abort();
    return ITEM_DATABASE[key].item_id;
}

/** Observation of an obj id as two bf16-exact floats in [0, 1): high byte / 256, low byte / 256. OSRS_OBJ_NONE encodes as 255/256 twice. */
static inline void osrs_obj_obs_encode(uint16_t id, float out[2]) {
    out[0] = (float)(id >> 8) / 256.0f;
    out[1] = (float)(id & 0xFFu) / 256.0f;
}

static inline uint16_t osrs_obj_obs_decode(const float in[2]) {
    long hi = lrintf(in[0] * 256.0f);
    long lo = lrintf(in[1] * 256.0f);
    assert(hi >= 0 && hi < 256 && lo >= 0 && lo < 256);
    return (uint16_t)(hi << 8 | lo);
}

#endif
