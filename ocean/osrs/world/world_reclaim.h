#ifndef OSRS_WORLD_RECLAIM_H
#define OSRS_WORLD_RECLAIM_H

/* Included by world_death.h after the store and valuation rules. */
typedef enum { WORLD_RECLAIM_OK, WORLD_RECLAIM_NOTHING, WORLD_RECLAIM_OUT_OF_REACH, WORLD_RECLAIM_CANNOT_PAY } WorldReclaim;

typedef struct {
    uint32_t credit, bag, bank;
    uint64_t shortfall;
} WorldDeathPayment;

/** All collection paths use the same debit order, including when spending the last held coin frees a slot. */
static inline WorldDeathPayment world_death_payment(const World* w, uint32_t agent, uint64_t fee) {
    WorldDeathPayment p;
    uint32_t coffer = w->combat.offices[agent].coffer;
    p.credit = fee < coffer ? (uint32_t)fee : coffer;
    fee -= p.credit;
    p.bag = fee ? w_inv_count(w, agent, WORLD_OBJ_COINS) : 0;
    if (p.bag > fee) p.bag = (uint32_t)fee;
    fee -= p.bag;
    p.bank = fee && w->banks ? wb_count(&w->banks[agent], WORLD_OBJ_COINS) : 0;
    if (p.bank > fee) p.bank = (uint32_t)fee;
    p.shortfall = fee - p.bank;
    return p;
}

static inline int world_death_can_pay(const World* w, uint32_t agent, uint64_t fee) {
    return !world_death_payment(w, agent, fee).shortfall;
}

static inline void world_reclaim_spend(OsrsObjInventory* inv, uint32_t coins) {
    if (coins && osrs_obj_inv_del(inv, WORLD_OBJ_COINS, coins) != coins) world_abort("world_death_pay: inventory coins invariant violated");
}

/** Retrieval commits its already-debited inventory copy. Only bank and coffer are external to that transaction. */
static inline void world_death_debit_balances(World* w, uint32_t agent, WorldDeathPayment p) {
    if (p.bank) {
        WorldBank* bank = &w->banks[agent];
        int slot = wb_find(bank, WORLD_OBJ_COINS);
        if (slot < 0 || bank->obj[slot] != WORLD_OBJ_COINS || bank->count[slot] < p.bank)
            world_abort("world_death_pay: bank coins invariant violated");
        wb_take(bank, slot, p.bank, bank->always_placeholder);
    }
    w->combat.offices[agent].coffer -= p.credit;
    w->tally[agent].coffer_spent += p.credit;
}

static inline int world_death_pay(World* w, uint32_t agent, uint64_t fee) {
    WorldDeathPayment p = world_death_payment(w, agent, fee);
    if (p.shortfall) return 0;
    world_death_debit_balances(w, agent, p);
    world_reclaim_spend(&w->agents[agent].inv, p.bag);
    return 1;
}

#define WORLD_RECLAIM_SLOTS (WORLD_GRAVE_SLOTS > WORLD_OFFICE_SLOTS ? WORLD_GRAVE_SLOTS : WORLD_OFFICE_SLOTS)

static inline int world_reclaim_insert(OsrsObjInventory* inv, uint16_t obj, uint32_t count, uint32_t vars) {
    return vars ? osrs_obj_inv_put(inv, obj, vars) >= 0 : osrs_obj_inv_add(inv, obj, count);
}

/** Select whole entries in store order. A single selection uses the real store index. */
static inline WorldReclaim world_reclaim_plan(const World* w, uint32_t agent, int grave, int slot, uint8_t* moved, uint64_t* fee) {
    const WorldGrave* g = &w->combat.graves[agent];
    const WorldOffice* o = &w->combat.offices[agent];
    int n = grave ? g->n : o->n;
    if (!n || slot >= n || slot < -1) return WORLD_RECLAIM_NOTHING;
    const uint16_t* obj = grave ? g->obj : o->obj;
    const uint32_t* count = grave ? g->count : o->count;
    const uint32_t* vars = grave ? g->vars : o->vars;
    OsrsObjInventory sim = w->agents[agent].inv;
    if (slot >= 0) {
        memset(moved, 0, (size_t)n);
        moved[slot] = 1;
        *fee = grave ? world_grave_fee(g, moved) : world_office_fee_entry(obj[slot], count[slot], vars[slot]);
        if (!world_reclaim_insert(&sim, obj[slot], count[slot], vars[slot])) {
            uint32_t coins = w_inv_count(w, agent, WORLD_OBJ_COINS);
            if (!coins || *fee < (uint64_t)o->coffer + coins) return WORLD_RECLAIM_NOTHING;
            world_reclaim_spend(&sim, coins);
            if (!world_reclaim_insert(&sim, obj[slot], count[slot], vars[slot])) return WORLD_RECLAIM_NOTHING;
        }
        return world_death_can_pay(w, agent, *fee) ? WORLD_RECLAIM_OK : WORLD_RECLAIM_CANNOT_PAY;
    }
    int taken = 0;
    for (int i = 0; i < n; i++) {
        moved[i] = (uint8_t)world_reclaim_insert(&sim, obj[i], count[i], vars[i]);
        taken += moved[i];
    }
    *fee = grave ? world_grave_fee(g, moved) : world_office_fee(o, moved);
    /* Spending every held coin can make another entry fit, even when the bank covers the balance. */
    uint32_t coins = taken < n ? w_inv_count(w, agent, WORLD_OBJ_COINS) : 0;
    if (coins) {
        sim = w->agents[agent].inv;
        world_reclaim_spend(&sim, coins);
        uint8_t extra[WORLD_RECLAIM_SLOTS];
        for (int i = 0; i < n; i++) extra[i] = (uint8_t)world_reclaim_insert(&sim, obj[i], count[i], vars[i]);
        uint64_t price = grave ? world_grave_fee(g, extra) : world_office_fee(o, extra);
        if (price >= (uint64_t)o->coffer + coins) {
            if (world_death_can_pay(w, agent, price)) {
                memcpy(moved, extra, (size_t)n);
                *fee = price;
                return WORLD_RECLAIM_OK;
            }
            if (!taken) return WORLD_RECLAIM_CANNOT_PAY;
        }
    }
    if (!taken) return WORLD_RECLAIM_NOTHING;
    return world_death_can_pay(w, agent, *fee) ? WORLD_RECLAIM_OK : WORLD_RECLAIM_CANNOT_PAY;
}

static inline int world_office_can_reclaim(const World* w, uint32_t agent, int slot) {
    uint8_t moved[WORLD_OFFICE_SLOTS];
    uint64_t fee;
    return world_reclaim_plan(w, agent, 0, slot, moved, &fee) == WORLD_RECLAIM_OK;
}

static inline WorldReclaim world_reclaim(World* w, uint32_t agent, int grave, int slot) {
    uint8_t moved[WORLD_RECLAIM_SLOTS];
    uint64_t fee;
    WorldReclaim result = world_reclaim_plan(w, agent, grave, slot, moved, &fee);
    if (result != WORLD_RECLAIM_OK) return result;
    if (!world_death_pay(w, agent, fee)) return WORLD_RECLAIM_CANNOT_PAY;
    WorldGrave* g = &w->combat.graves[agent];
    WorldOffice* o = &w->combat.offices[agent];
    uint16_t* n = grave ? &g->n : &o->n;
    uint16_t* obj = grave ? g->obj : o->obj;
    uint32_t* count = grave ? g->count : o->count;
    uint32_t* vars = grave ? g->vars : o->vars;
    OsrsObjInventory* inv = &w->agents[agent].inv;
    /* Reserve original positions before any displaced items take the first free slot. */
    if (grave) {
        for (int i = 0; i < *n; i++) {
            if (!moved[i] || !g->inv_slot[i]) continue;
            int at = g->inv_slot[i] - 1;
            if (at >= OSRS_INVENTORY_SIZE) world_abort("world_reclaim: invalid inventory position");
            if (inv->obj[at] != OSRS_OBJ_NONE) continue;
            if (osrs_obj_has(obj[i], OSRS_OBJ_STACKABLE)) {
                if (osrs_obj_inv_count(inv, obj[i])) continue;
            } else if (count[i] != 1) continue;
            inv->obj[at] = obj[i], inv->count[at] = count[i], inv->vars[at] = vars[i];
            inv->rev = osrs_rev_next(inv->rev);
            moved[i] = 2;
        }
    }
    uint16_t kept = 0;
    for (int i = 0; i < *n; i++) {
        if (moved[i]) {
            if (moved[i] == 1 && !world_reclaim_insert(inv, obj[i], count[i], vars[i])) world_abort("world_reclaim: planned item no longer fits");
            continue;
        }
        if (grave) world_grave_retain(g, kept, i);
        else if (kept != i) obj[kept] = obj[i], count[kept] = count[i], vars[kept] = vars[i];
        kept++;
    }
    *n = kept;
    if (grave) {
        g->paid = kept ? g->paid + (uint32_t)fee : 0;
        if (!kept) {
            g->discounted_cap = 0;
            if (w->agents[agent].modal == WORLD_MODAL_GRAVE) w_close_modal(w, agent);
        }
        w->tally[agent].grave_fees += fee;
    } else {
        w->tally[agent].office_fees += fee;
    }
    if (!kept) w->tally[agent].reclaims++;
    world_store_revalue(w, agent);
    return WORLD_RECLAIM_OK;
}

static inline int world_grave_in_reach(const World* w, uint32_t agent) {
    if (!world_grave_active(w, agent)) return 0;
    const WorldAgent* a = &w->agents[agent];
    const WorldTarget t = {.tile = w->combat.graves[agent].tile, .kind = WORLD_TARGET_GRAVE, .ap_range = WORLD_GRAVE_AP_RANGE};
    return osrs_world_tile_plane(t.tile) == a->plane && world_target_ap_reach(w, a, &t);
}

static inline WorldReclaim world_grave_access(World* w, uint32_t agent) {
    int inspecting = w->agents[agent].modal == WORLD_MODAL_GRAVE;
    /* Modal buttons run before the agent turn which pauses this tick's countdown. */
    if (!inspecting) world_grave_expire(w, agent);
    if (world_grave_in_reach(w, agent)) return WORLD_RECLAIM_OK;
    if (inspecting) w_close_modal(w, agent);
    return world_grave_active(w, agent) ? WORLD_RECLAIM_OUT_OF_REACH : WORLD_RECLAIM_NOTHING;
}

static inline void w_grave_check(World* w, uint32_t agent) {
    if (world_grave_access(w, agent) == WORLD_RECLAIM_OK) w_open_modal(w, agent, WORLD_MODAL_GRAVE);
}

static inline WorldReclaim world_grave_reclaim(World* w, uint32_t agent, int slot) {
    WorldReclaim access = world_grave_access(w, agent);
    return access == WORLD_RECLAIM_OK ? world_reclaim(w, agent, 1, slot) : access;
}

static inline WorldReclaim w_grave_loot_slot(World* w, uint32_t agent, uint16_t slot) {
    return world_grave_reclaim(w, agent, slot);
}

static inline WorldReclaim w_grave_loot(World* w, uint32_t agent) {
    return world_grave_reclaim(w, agent, -1);
}

/** Expiry precedes payment. A modal click authorizes only the entries shown before this tick. */
static inline WorldReclaim w_office_reclaim(World* w, uint32_t agent) {
    if (world_grave_expire(w, agent) && w->agents[agent].modal == WORLD_MODAL_OFFICE) return WORLD_RECLAIM_NOTHING;
    return world_reclaim(w, agent, 0, -1);
}

static inline WorldReclaim w_office_reclaim_slot(World* w, uint32_t agent, uint16_t slot) {
    const WorldOffice* o = &w->combat.offices[agent];
    uint32_t count = slot < o->n ? o->count[slot] : 0;
    if (world_grave_expire(w, agent) && w->agents[agent].modal == WORLD_MODAL_OFFICE && slot < o->n && o->count[slot] != count)
        return WORLD_RECLAIM_NOTHING;
    return world_reclaim(w, agent, 0, slot);
}

/** The entire fee unlocks the service once. Stored coins can cover a shortfall, but spending them is not itself a collection. */
static inline int world_retrieval_reclaim(World* w, uint32_t agent, uint8_t service) {
    WorldRetrieval* r = w->combat.retrieval ? &w->combat.retrieval[agent] : NULL;
    if (!r || !r->n || r->service != service) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return 0;
    }
    WorldDeathPayment p = world_death_payment(w, agent, r->fee);
    OsrsObjInventory inv = w->agents[agent].inv;
    world_reclaim_spend(&inv, p.bag);
    uint32_t due = (uint32_t)p.shortfall, remaining[WORLD_RETRIEVAL_SLOTS];
    int taken = 0;
    for (int i = 0; i < r->n; i++) {
        uint32_t count = r->count[i];
        if (due && r->obj[i] == WORLD_OBJ_COINS) {
            uint32_t paid = count < due ? count : due;
            count -= paid;
            due -= paid;
        }
        if (count && world_reclaim_insert(&inv, r->obj[i], count, r->vars[i])) {
            count = 0;
            taken = 1;
        }
        remaining[i] = count;
    }
    if (due || !taken) {
        w_message(w, agent, due ? WORLD_MSG_CANT_NOW : WORLD_MSG_INVENTORY_FULL);
        return 0;
    }
    world_death_debit_balances(w, agent, p);
    w->agents[agent].inv = inv;
    w->tally[agent].retrieval_fees += r->fee;
    uint8_t kept = 0;
    for (int i = 0; i < r->n; i++) {
        if (!remaining[i]) continue;
        r->obj[kept] = r->obj[i];
        r->count[kept] = remaining[i];
        r->vars[kept++] = r->vars[i];
    }
    if (kept) {
        r->n = kept;
        r->fee = 0;
        r->value = world_store_value(r->obj, r->count, r->vars, r->n, 0);
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
    } else world_retrieval_clear(w, agent);
    return 1;
}

#endif
