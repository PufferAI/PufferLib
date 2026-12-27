#ifndef OSRS_INVENTORY_OBJ_H
#define OSRS_INVENTORY_OBJ_H

#include <assert.h>
#include <stdint.h>

#include "osrs_obj_table.h"
#include "osrs_types.h"

#define OSRS_OBJ_STACK_LIMIT 2147483647u
#define OSRS_WORN_SLOTS 14

static inline uint32_t osrs_rev_next(uint32_t rev) { return rev + 1u ? rev + 1u : 1u; }
static inline uint16_t osrs_rev16_next(uint16_t rev) { return (uint16_t)(rev + 1u) ? (uint16_t)(rev + 1u) : 1u; }

/** 28-slot inventory over raw cache obj ids. Empty slot: obj OSRS_OBJ_NONE, count 0. vars: the obj's 32 bits of varobj state
    (rsmod InvObj.vars: charges), written with every obj placed in a slot and read only while the slot holds that obj. An obj with
    vars is never stacked (rsmod Transaction insertIndividual). */
typedef struct {
    uint16_t obj[OSRS_INVENTORY_SIZE];
    uint32_t count[OSRS_INVENTORY_SIZE];
    uint32_t vars[OSRS_INVENTORY_SIZE];
    uint32_t rev;
} OsrsObjInventory;

/** Worn equipment over raw cache obj ids, indexed by OsrsWearpos. Empty slot: obj OSRS_OBJ_NONE, count 0. vars as OsrsObjInventory. */
typedef struct {
    uint16_t obj[OSRS_WORN_SLOTS];
    uint32_t count[OSRS_WORN_SLOTS];
    uint32_t vars[OSRS_WORN_SLOTS];
    uint32_t rev;
} OsrsObjWorn;

static inline void osrs_obj_worn_clear(OsrsObjWorn* worn) {
    for (int i = 0; i < OSRS_WORN_SLOTS; i++) worn->obj[i] = OSRS_OBJ_NONE, worn->count[i] = 0, worn->vars[i] = 0;
    worn->rev = osrs_rev_next(worn->rev);
}

static inline void osrs_obj_inv_clear(OsrsObjInventory* inv) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) inv->obj[i] = OSRS_OBJ_NONE, inv->count[i] = 0, inv->vars[i] = 0;
    inv->rev = osrs_rev_next(inv->rev);
}

static inline int osrs_obj_inv_free_slots(const OsrsObjInventory* inv) {
    int n = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) n += inv->obj[i] == OSRS_OBJ_NONE;
    return n;
}

static inline uint32_t osrs_obj_inv_count(const OsrsObjInventory* inv, uint16_t obj) {
    uint32_t n = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) n += inv->obj[i] == obj ? inv->count[i] : 0;
    return n;
}

/** Adds all of count or nothing: stackables join their stack up to the stack limit, others take one free slot each.
    Returns 1 if added. */
static inline int osrs_obj_inv_add(OsrsObjInventory* inv, uint16_t obj, uint32_t count) {
    if (osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
        int empty = -1;
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
            if (inv->obj[i] == obj) {
                if (count > OSRS_OBJ_STACK_LIMIT - inv->count[i]) return 0;
                inv->count[i] += count;
                inv->rev = osrs_rev_next(inv->rev);
                return 1;
            }
            if (empty < 0 && inv->obj[i] == OSRS_OBJ_NONE) empty = i;
        }
        if (empty < 0) return 0;
        inv->obj[empty] = obj, inv->count[empty] = count, inv->vars[empty] = 0;
        inv->rev = osrs_rev_next(inv->rev);
        return 1;
    }
    if ((uint32_t)osrs_obj_inv_free_slots(inv) < count) return 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE && count; i++)
        if (inv->obj[i] == OSRS_OBJ_NONE) inv->obj[i] = obj, inv->count[i] = 1, inv->vars[i] = 0, count--;
    inv->rev = osrs_rev_next(inv->rev);
    return 1;
}

/** One non-stackable obj with vars into the lowest free slot. Returns the slot, -1 when the inventory is full. */
static inline int osrs_obj_inv_put(OsrsObjInventory* inv, uint16_t obj, uint32_t vars) {
    assert(!osrs_obj_has(obj, OSRS_OBJ_STACKABLE));
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (inv->obj[i] == OSRS_OBJ_NONE) {
            inv->obj[i] = obj, inv->count[i] = 1, inv->vars[i] = vars;
            inv->rev = osrs_rev_next(inv->rev);
            return i;
        }
    return -1;
}

typedef enum { OSRS_EQUIP_DONE, OSRS_EQUIP_LEVEL, OSRS_EQUIP_INV_FULL } OsrsEquipResult;

/** Arms, hair and jaw: wearpos the client draws but the server never fills (rsmod Wearpos.isClientOnly). */
static inline int osrs_wearpos_client_only(uint8_t wearpos) {
    return wearpos == OSRS_WEARPOS_ARMS || wearpos == OSRS_WEARPOS_HEAD || wearpos == OSRS_WEARPOS_JAW;
}

/** Moves worn wearpos into the inventory, into slot first when it is empty. 0 when there is no room. */
static inline int osrs_obj_worn_take_off(OsrsObjInventory* inv, OsrsObjWorn* worn, uint8_t wearpos, int slot) {
    uint16_t obj = worn->obj[wearpos];
    if (obj == OSRS_OBJ_NONE) return 1;
    if (slot >= 0 && inv->obj[slot] == OSRS_OBJ_NONE && !(osrs_obj_has(obj, OSRS_OBJ_STACKABLE) && osrs_obj_inv_count(inv, obj))) {
        inv->obj[slot] = obj, inv->count[slot] = worn->count[wearpos], inv->vars[slot] = worn->vars[wearpos];
        inv->rev = osrs_rev_next(inv->rev);
    } else if (worn->vars[wearpos] ? osrs_obj_inv_put(inv, obj, worn->vars[wearpos]) < 0 : !osrs_obj_inv_add(inv, obj, worn->count[wearpos]))
        return 0;
    worn->obj[wearpos] = OSRS_OBJ_NONE, worn->count[wearpos] = 0, worn->vars[wearpos] = 0;
    worn->rev = osrs_rev_next(worn->rev);
    return 1;
}

/** rsmod HeldEquipOp: stat requirements on base levels, then inventory slot into its primary wearpos (the worn obj there
    swaps into the slot, a stackable joins its worn stack), then wearpos 2 and 3 (not client-only) and a two-handed weapon
    for a shield come off into the inventory. All or nothing. */
static inline OsrsEquipResult osrs_obj_equip_slot(OsrsObjInventory* inv, OsrsObjWorn* worn, int slot, const int16_t* base) {
    uint16_t obj = inv->obj[slot];
    const OsrsObjEquip* e = osrs_obj_equip(obj);
    for (int r = 0; r < 2; r++)
        if (e->req_skill[r] != 0xFF && base[e->req_skill[r]] < e->req_level[r]) return OSRS_EQUIP_LEVEL;
    uint8_t primary = e->wearpos[0], off[3];
    int n_off = 0;
    for (int k = 1; k < 3; k++)
        if (e->wearpos[k] != OSRS_WEARPOS_NONE && e->wearpos[k] != primary && !osrs_wearpos_client_only(e->wearpos[k])) off[n_off++] = e->wearpos[k];
    uint16_t right = worn->obj[OSRS_WEARPOS_RIGHT_HAND];
    if (primary == OSRS_WEARPOS_LEFT_HAND && right != OSRS_OBJ_NONE && osrs_obj_equip_two_handed(osrs_obj_equip(right)))
        off[n_off++] = OSRS_WEARPOS_RIGHT_HAND;
    OsrsObjInventory i2 = *inv;
    OsrsObjWorn w2 = *worn;
    int primary_empty = w2.obj[primary] == OSRS_OBJ_NONE;
    if (w2.obj[primary] == obj && osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
        if (i2.count[slot] > OSRS_OBJ_STACK_LIMIT - w2.count[primary]) return OSRS_EQUIP_INV_FULL;
        w2.count[primary] += i2.count[slot];
        i2.obj[slot] = OSRS_OBJ_NONE, i2.count[slot] = 0, i2.vars[slot] = 0;
    } else {
        uint16_t old = w2.obj[primary];
        uint32_t old_count = w2.count[primary], old_vars = w2.vars[primary];
        w2.obj[primary] = obj, w2.count[primary] = i2.count[slot], w2.vars[primary] = i2.vars[slot];
        i2.obj[slot] = old, i2.count[slot] = old_count, i2.vars[slot] = old_vars;
    }
    for (int k = 0; k < n_off; k++)
        if (!osrs_obj_worn_take_off(&i2, &w2, off[k], primary_empty ? slot : -1)) return OSRS_EQUIP_INV_FULL;
    i2.rev = osrs_rev_next(i2.rev), w2.rev = osrs_rev_next(w2.rev);
    *inv = i2, *worn = w2;
    return OSRS_EQUIP_DONE;
}

/** Removes up to count of obj, lowest slots first. Returns the number removed. */
static inline uint32_t osrs_obj_inv_del(OsrsObjInventory* inv, uint16_t obj, uint32_t count) {
    uint32_t removed = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE && removed < count; i++) {
        if (inv->obj[i] != obj) continue;
        uint32_t take = inv->count[i] < count - removed ? inv->count[i] : count - removed;
        inv->count[i] -= take;
        removed += take;
        if (!inv->count[i]) inv->obj[i] = OSRS_OBJ_NONE, inv->vars[i] = 0;
    }
    if (removed) inv->rev = osrs_rev_next(inv->rev);
    return removed;
}

#endif
