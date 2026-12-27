#ifndef OSRS_WORLD_BANK_H
#define OSRS_WORLD_BANK_H

#include <stdint.h>
#include <string.h>

#include "ocean/osrs/osrs_inventory_obj.h"

typedef enum { WE_ROLE_BANK = 1, WE_ROLE_COLLECT, WE_ROLE_EXCHANGE, WE_ROLE_SHOP, WE_ROLE_DEATH_OFFICE } WeRole;

/** One content binding: loc def or npc id, its op 1..5, the WeRole it opens, the shop for WE_ROLE_SHOP and the ap range an npc serves
    the op across its counter from (0: op reach only). */
typedef struct {
    uint16_t key;
    uint8_t op;
    uint8_t role;
    uint16_t shop;
    uint8_t ap_range;
} WeBinding;

#include "ocean/osrs/world/gen/world_econ_generated.h"
#include "ocean/osrs/world/world_market.h"
#include "ocean/osrs/world/world_charges.h"

#define WB_CAPACITY WE_BANK_CAPACITY
#define WB_TABS WE_BANK_TABS
#define WB_MAIN_TAB 0

typedef enum {
    WB_OK = 0,
    WB_NOTHING,
    WB_BANK_FULL,
    WB_STACK_FULL,
    WB_NO_BANK,
    WB_INV_FULL,
    WB_NOT_NOTEABLE,
} WbResult;

/** One account's bank. Slots are laid out tab 1..9 then the main tab (rsmod BankTab.kt), tab_size holds tabs 1..9 and the
    main tab is the rest of used. A placeholder slot holds the placeholder obj with count 0. vars: a charged obj's charges (one obj
    per slot, never stacked). value: sum of count x V. */
typedef struct {
    uint64_t value;
    uint32_t coins_count;
    uint32_t plat_count;
    uint32_t rev;
    uint16_t tab_size[WB_TABS - 1];
    uint16_t used;
    uint8_t view_tab;
    uint8_t withdraw_note;
    uint8_t always_placeholder;
    uint8_t pad[3];
    uint16_t obj[WB_CAPACITY];
    uint32_t count[WB_CAPACITY];
    uint32_t vars[WB_CAPACITY];
} WorldBank;

static inline void wb_clear(WorldBank* b) {
    b->value = 0;
    b->coins_count = 0;
    b->plat_count = 0;
    b->rev++;
    memset(b->tab_size, 0, sizeof(b->tab_size));
    b->used = 0;
    b->view_tab = 0;
    b->withdraw_note = 0;
    b->always_placeholder = 0;
}

static inline uint32_t wb_tab_first(const WorldBank* b, int tab) {
    uint32_t first = 0, end = tab == WB_MAIN_TAB ? WB_TABS - 1 : (uint32_t)tab - 1;
    for (uint32_t t = 0; t < end; t++) first += b->tab_size[t];
    return first;
}

/** Slot a deposit of obj with vars goes to, or -1 (rsmod BankInvScript.kt invDeposit: indexOfFirst id == obj or placeholder; an obj
    with vars only fills its placeholder, rsmod Transaction insertIndividual). */
static inline int wb_find_for(const WorldBank* b, uint16_t obj, uint32_t vars) {
    uint16_t ph = osrs_obj_placeholder_link(obj);
    for (int i = 0; i < b->used; i++)
        if ((b->obj[i] == obj && !vars && !b->vars[i]) || (ph != OSRS_OBJ_NONE && b->obj[i] == ph)) return i;
    return -1;
}

/** Slot holding obj without vars or its placeholder, or -1. */
static inline int wb_find(const WorldBank* b, uint16_t obj) { return wb_find_for(b, obj, 0); }

static inline uint32_t wb_count(const WorldBank* b, uint16_t obj) {
    if (obj == WE_OBJ_COINS) return b->coins_count;
    if (obj == WE_OBJ_PLATINUM) return b->plat_count;
    int i = wb_find(b, obj);
    return i < 0 || b->obj[i] != obj ? 0 : b->count[i];
}

/** Resolve the destination once. On WB_STACK_FULL, count becomes the number that fits. */
static inline WbResult wb_fit_deposit(const WorldBank* b, uint16_t base, uint32_t vars, int* slot, uint32_t* count) {
    if (!*count) return WB_NOTHING;
    if (osrs_obj_has(base, OSRS_OBJ_NO_BANK)) return WB_NO_BANK;
    *slot = wb_find_for(b, base, vars);
    if (*slot < 0 && b->used == WB_CAPACITY) return WB_BANK_FULL;
    uint32_t room = OSRS_OBJ_STACK_LIMIT - (*slot < 0 ? 0 : b->count[*slot]);
    if (vars) room = 1;
    if (*count <= room) return WB_OK;
    *count = room;
    return WB_STACK_FULL;
}

/** Whether the entire deposit fits, including when it would create a new stack. */
static inline WbResult wb_can_deposit_vars(const WorldBank* b, uint16_t obj, uint32_t count, uint32_t vars) {
    int slot;
    return wb_fit_deposit(b, osrs_obj_uncert(obj), vars, &slot, &count);
}

static inline WbResult wb_can_deposit(const WorldBank* b, uint16_t obj, uint32_t count) { return wb_can_deposit_vars(b, obj, count, 0); }

/** Count in, units banked out. Only player deposits may top up a stack on WB_STACK_FULL. */
static inline WbResult wb_store(WorldBank* b, uint16_t obj, uint32_t* count, uint32_t vars, int partial) {
    uint16_t base = osrs_obj_uncert(obj);
    int i;
    WbResult r = wb_fit_deposit(b, base, vars, &i, count);
    if (r != WB_OK && !(partial && r == WB_STACK_FULL && !vars)) *count = 0;
    if (!*count) return r;
    if (i < 0) {
        uint32_t at = b->view_tab == WB_MAIN_TAB ? b->used : wb_tab_first(b, b->view_tab) + b->tab_size[b->view_tab - 1];
        memmove(&b->obj[at + 1], &b->obj[at], sizeof(b->obj[0]) * (b->used - at));
        memmove(&b->count[at + 1], &b->count[at], sizeof(b->count[0]) * (b->used - at));
        memmove(&b->vars[at + 1], &b->vars[at], sizeof(b->vars[0]) * (b->used - at));
        b->count[at] = 0;
        if (b->view_tab != WB_MAIN_TAB) b->tab_size[b->view_tab - 1]++;
        b->used++;
        i = (int)at;
    }
    b->obj[i] = base;
    b->count[i] += *count;
    b->vars[i] = vars;
    b->value += world_obj_value(base, vars) * *count;
    if (!vars) {
        if (base == WE_OBJ_COINS) b->coins_count += *count;
        else if (base == WE_OBJ_PLATINUM) b->plat_count += *count;
    }
    b->rev++;
    return r;
}

/** All or nothing: unnote into the existing stack or placeholder, else append to the viewed tab. */
static inline WbResult wb_put_vars(WorldBank* b, uint16_t obj, uint32_t count, uint32_t vars) {
    return wb_store(b, obj, &count, vars, 0);
}

static inline WbResult wb_put(WorldBank* b, uint16_t obj, uint32_t count) { return wb_put_vars(b, obj, count, 0); }

static inline int wb_tab_of(const WorldBank* b, int slot) {
    uint32_t first = 0;
    for (int t = 0; t < WB_TABS - 1; t++) {
        first += b->tab_size[t];
        if ((uint32_t)slot < first) return t + 1;
    }
    return WB_MAIN_TAB;
}

/** Remove an empty slot only. wb_take accounts for its contents before a tab can collapse. */
static inline void wb_remove_slot(WorldBank* b, int slot) {
    int tab = wb_tab_of(b, slot);
    memmove(&b->obj[slot], &b->obj[slot + 1], sizeof(b->obj[0]) * (size_t)(b->used - slot - 1));
    memmove(&b->count[slot], &b->count[slot + 1], sizeof(b->count[0]) * (size_t)(b->used - slot - 1));
    memmove(&b->vars[slot], &b->vars[slot + 1], sizeof(b->vars[0]) * (size_t)(b->used - slot - 1));
    b->used--;
    b->obj[b->used] = OSRS_OBJ_NONE, b->count[b->used] = 0, b->vars[b->used] = 0;
    b->rev++;
    if (tab == WB_MAIN_TAB || --b->tab_size[tab - 1]) return;
    memmove(&b->tab_size[tab - 1], &b->tab_size[tab], sizeof(b->tab_size[0]) * (size_t)(WB_TABS - 1 - tab));
    b->tab_size[WB_TABS - 2] = 0;
    if (b->view_tab == tab) b->view_tab = WB_MAIN_TAB;
    else if (b->view_tab > tab) b->view_tab--;
}

/** Takes n (<= count) out of slot. leave_placeholder keeps a placeholder when the stack empties and the obj has one. */
static inline void wb_take(WorldBank* b, int slot, uint32_t n, int leave_placeholder) {
    if (!b->vars[slot]) {
        if (b->obj[slot] == WE_OBJ_COINS) b->coins_count -= n;
        else if (b->obj[slot] == WE_OBJ_PLATINUM) b->plat_count -= n;
    }
    b->count[slot] -= n;
    b->value -= world_obj_value(b->obj[slot], b->vars[slot]) * n;
    b->rev++;
    if (b->count[slot]) return;
    uint16_t ph = osrs_obj_placeholder_link(b->obj[slot]);
    if (leave_placeholder && ph != OSRS_OBJ_NONE) b->obj[slot] = ph, b->vars[slot] = 0;
    else wb_remove_slot(b, slot);
}

typedef struct {
    uint16_t obj;
    uint32_t count;
    WbResult result;
} WbWithdrawal;

/** The modal supplies its free-slot count once per page. A partial withdrawal moves count but reports WB_INV_FULL. */
static inline WbWithdrawal wb_fit_withdraw(const WorldBank* b, const OsrsObjInventory* inv, int slot, uint32_t n, int note,
                                           const int* free_slots) {
    if (n > b->count[slot]) n = b->count[slot];
    uint16_t obj = b->obj[slot];
    if (!n) return (WbWithdrawal){obj, 0, WB_NOTHING};
    WbResult result = WB_OK;
    if (note) {
        uint16_t cert = osrs_obj_cert_link(obj);
        if (!b->vars[slot] && cert != OSRS_OBJ_NONE && !osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) obj = cert;
        else result = WB_NOT_NOTEABLE;
    }
    int stackable = osrs_obj_has(obj, OSRS_OBJ_STACKABLE);
    if (stackable) {
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
            if (inv->obj[i] != obj) continue;
            uint32_t room = OSRS_OBJ_STACK_LIMIT - inv->count[i];
            if (n > room) return (WbWithdrawal){obj, room, WB_INV_FULL};
            return (WbWithdrawal){obj, n, result};
        }
    }
    uint32_t room = (uint32_t)(free_slots ? *free_slots : osrs_obj_inv_free_slots(inv));
    if (stackable && room) room = OSRS_OBJ_STACK_LIMIT;
    if (n > room) return (WbWithdrawal){obj, room, WB_INV_FULL};
    return (WbWithdrawal){obj, n, result};
}

/** A placeholder click releases the slot even when the inventory is full (rsmod BankInvScript.kt mainInvWithdraw). */
static inline WbResult wb_withdraw(WorldBank* b, OsrsObjInventory* inv, int slot, uint32_t n, int note, int leave_placeholder) {
    if (!b->count[slot]) {
        wb_remove_slot(b, slot);
        return WB_NOTHING;
    }
    WbWithdrawal fit = wb_fit_withdraw(b, inv, slot, n, note, NULL);
    if (!fit.count) return fit.result;
    if (b->vars[slot]) {
        if (osrs_obj_inv_put(inv, fit.obj, b->vars[slot]) < 0) return WB_INV_FULL;
    } else if (!osrs_obj_inv_add(inv, fit.obj, fit.count)) return WB_INV_FULL;
    wb_take(b, slot, fit.count, leave_placeholder || b->always_placeholder);
    return fit.result;
}

/** Group only the clicked form, excluding charged items. A charged item is its own source. */
static inline uint32_t we_bank_deposit_count(const OsrsObjInventory* inv, int slot) {
    uint16_t obj = inv->obj[slot];
    if (inv->vars[slot] || osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) return inv->count[slot];
    uint32_t n = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (inv->obj[i] == obj && !inv->vars[i]) n += inv->count[i];
    return n;
}

/** Deposit up to n, lowest slots first. A partial top-up leaves the excess in inventory. */
static inline WbResult wb_deposit(WorldBank* b, OsrsObjInventory* inv, int slot, uint32_t n) {
    uint16_t obj = inv->obj[slot];
    if (obj == OSRS_OBJ_NONE || !n) return WB_NOTHING;
    if (inv->vars[slot]) {
        WbResult r = wb_put_vars(b, obj, 1, inv->vars[slot]);
        if (r == WB_OK) inv->obj[slot] = OSRS_OBJ_NONE, inv->count[slot] = 0, inv->vars[slot] = 0, inv->rev = osrs_rev_next(inv->rev);
        return r;
    }
    uint32_t held = we_bank_deposit_count(inv, slot);
    uint32_t rem = n < held ? n : held;
    WbResult r = wb_store(b, obj, &rem, 0, 1);
    if (!rem) return r;
    for (int i = 0; i < OSRS_INVENTORY_SIZE && rem; i++) {
        if (inv->obj[i] != obj || inv->vars[i]) continue;
        uint32_t take = inv->count[i] < rem ? inv->count[i] : rem;
        inv->count[i] -= take;
        rem -= take;
        if (!inv->count[i]) inv->obj[i] = OSRS_OBJ_NONE, inv->vars[i] = 0;
    }
    inv->rev = osrs_rev_next(inv->rev);
    return r;
}

/** Deposits every slot of a container in order, topping up near-full stacks; refused objs stay. Returns the first refusal or WB_OK. */
static inline WbResult wb_deposit_container(WorldBank* b, uint16_t* obj, uint32_t* count, uint32_t* vars, int n, uint32_t* rev) {
    WbResult first = WB_OK;
    int moved = 0;
    for (int s = 0; s < n; s++) {
        if (obj[s] == OSRS_OBJ_NONE) continue;
        uint32_t units = count[s];
        WbResult r = wb_store(b, obj[s], &units, vars[s], 1);
        if (first == WB_OK) first = r;
        if (!units) continue;
        count[s] -= units;
        if (!count[s]) obj[s] = OSRS_OBJ_NONE, vars[s] = 0;
        moved = 1;
    }
    if (moved) *rev = osrs_rev_next(*rev);
    return first;
}

/** Deposit inventory: every slot in order, refused objs stay. Returns the first refusal or WB_OK. */
static inline WbResult wb_deposit_inventory(WorldBank* b, OsrsObjInventory* inv) {
    return wb_deposit_container(b, inv->obj, inv->count, inv->vars, OSRS_INVENTORY_SIZE, &inv->rev);
}

/** Deposit worn items: every worn slot in wearpos order, refused objs stay worn. */
static inline WbResult wb_deposit_worn(WorldBank* b, OsrsObjWorn* worn) {
    return wb_deposit_container(b, worn->obj, worn->count, worn->vars, OSRS_WORN_SLOTS, &worn->rev);
}


#endif
