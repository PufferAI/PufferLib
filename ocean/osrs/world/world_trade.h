#ifndef OSRS_WORLD_TRADE_H
#define OSRS_WORLD_TRADE_H

#include <assert.h>
#include <stdint.h>
#include <string.h>

#include "ocean/osrs/osrs_inventory_obj.h"

#define WT_INV_SLOTS OSRS_INVENTORY_SIZE

typedef enum { WT_CLOSED = 0, WT_SCREEN1, WT_SCREEN2 } WtStage;
typedef enum { WT_WAIT = 0, WT_TO_SCREEN2, WT_COMPLETE, WT_NO_SPACE } WtAccept;

typedef struct {
    uint32_t qty;
    uint16_t obj;
    uint16_t pad;
} WtStack;

/** One trade between sides 0 and 1. Offered items live here, out of both inventories, until the swap or a decline returns them. */
typedef struct {
    WtStack offer[2][OSRS_INVENTORY_SIZE];
    uint8_t n[2];
    uint8_t stage;
    uint8_t accepted;
} WtSession;

static void wt_open(WtSession* t) {
    memset(t, 0, sizeof(*t));
    t->stage = WT_SCREEN1;
}

/** The caller has removed qty from this side's inventory. Merge stackables, keep one line per other unit and clear both accepts. */
static void wt_offer(WtSession* t, int side, uint16_t obj, uint32_t qty) {
    assert(t->stage == WT_SCREEN1 && qty > 0 && osrs_obj_has(obj, OSRS_OBJ_TRADEABLE));
    t->accepted = 0;
    WtStack* o = t->offer[side];
    if (osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
        for (int i = 0; i < t->n[side]; i++)
            if (o[i].obj == obj) {
                assert((uint64_t)o[i].qty + qty <= OSRS_OBJ_STACK_LIMIT);
                o[i].qty += qty;
                return;
            }
        assert(t->n[side] < OSRS_INVENTORY_SIZE);
        o[t->n[side]++] = (WtStack){qty, obj, 0};
        return;
    }
    assert(t->n[side] + qty <= OSRS_INVENTORY_SIZE);
    for (uint32_t u = 0; u < qty; u++) o[t->n[side]++] = (WtStack){1, obj, 0};
}

/** Return up to qty from line idx and clear both accepts. Save its obj first: removing the line shifts later lines down. */
static uint32_t wt_remove(WtSession* t, int side, int idx, uint32_t qty) {
    assert(t->stage == WT_SCREEN1 && idx < t->n[side]);
    t->accepted = 0;
    WtStack* o = t->offer[side];
    uint32_t take = qty < o[idx].qty ? qty : o[idx].qty;
    o[idx].qty -= take;
    if (o[idx].qty == 0) {
        memmove(&o[idx], &o[idx + 1], sizeof(WtStack) * (size_t)(t->n[side] - idx - 1));
        t->n[side]--;
    }
    return take;
}

/** Whether inv can take every stack of offer: stackables merge into a held stack (capped at 2^31-1), the rest need a free slot. */
static int wt_fits(const OsrsObjInventory* inv, const WtStack* offer, int n) {
    int free_slots = osrs_obj_inv_free_slots(inv);
    for (int i = 0; i < n; i++) {
        uint16_t obj = offer[i].obj;
        if (osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
            uint32_t held = osrs_obj_inv_count(inv, obj);
            if (offer[i].qty > OSRS_OBJ_STACK_LIMIT - held) return 0;
            if (held) continue;
        }
        if (!free_slots--) return 0;
    }
    return 1;
}

/** side presses accept. Screen 1 with both accepted moves to screen 2 if each side has room for the other's offer. Screen 2 with both
 * accepted re-checks room and completes: the caller moves offer[0] into side 1's inventory and offer[1] into side 0's. */
static WtAccept wt_accept(WtSession* t, int side, const OsrsObjInventory* inv0, const OsrsObjInventory* inv1) {
    assert(t->stage != WT_CLOSED);
    t->accepted |= (uint8_t)(1u << side);
    if (t->accepted != 3) return WT_WAIT;
    t->accepted = 0;
    if (!wt_fits(inv0, t->offer[1], t->n[1]) || !wt_fits(inv1, t->offer[0], t->n[0])) return WT_NO_SPACE;
    if (t->stage == WT_SCREEN2) {
        t->stage = WT_CLOSED;
        return WT_COMPLETE;
    }
    t->stage = WT_SCREEN2;
    return WT_TO_SCREEN2;
}

/** Either side declines or walks away: the caller returns offer[0] to side 0 and offer[1] to side 1. */
static void wt_decline(WtSession* t) {
    assert(t->stage != WT_CLOSED);
    t->stage = WT_CLOSED;
    t->accepted = 0;
}

#endif
