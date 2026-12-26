#ifndef OSRS_WORLD_MARKET_H
#define OSRS_WORLD_MARKET_H

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WM_SLOTS 8
#define WM_TAX_CAP 5000000u
#define WM_LIMIT_WINDOW_TICKS 24000u
#define WM_LIMIT_ENTRIES 128
#define WM_MAX_PRICE 2147483647u
#define WM_MAX_QTY 2147483647u
#define WM_NO_ITEM 0xFFFFu
#define WM_NIL 0xFFFFFFFFu

typedef enum {
    WM_ITEM_MEMBERS = 1u << 0,
    WM_ITEM_TAX_EXEMPT = 1u << 1,
    WM_ITEM_NO_ASK = 1u << 2,
    WM_ITEM_NO_BID = 1u << 3,
    WM_ITEM_LIMIT_UNKNOWN = 1u << 4,
    WM_ITEM_NO_ALCH = 1u << 5,
} WmItemFlag;

/** One GE-tradeable item. ask/bid are snapshot references only. liquidation: V for the reward.
    limit_key: the item whose buy-limit window this item's buys count against (itself unless connected); limit: units per window, the snapshot's
    most common limit when the item's own is unknown (WM_ITEM_LIMIT_UNKNOWN). */
typedef struct {
    uint16_t obj;
    uint16_t flags;
    uint16_t limit_key;
    uint16_t pad;
    uint32_t ask;
    uint32_t bid;
    uint32_t limit;
    uint32_t high_alch;
    uint32_t liquidation;
} WmItem;

/** GE tax on one item sold at price: 2% floored, capped at 5M, 0 for exempt items. floor(2p/100) == p/50 with no overflow. */
static inline uint32_t wm_tax(uint32_t price, uint16_t flags) {
    if (flags & WM_ITEM_TAX_EXEMPT) return 0;
    uint32_t t = price / 50;
    return t < WM_TAX_CAP ? t : WM_TAX_CAP;
}

#ifndef WORLD_ECONOMY_TYPES_ONLY

#include "ocean/osrs/world/gen/world_market_generated.h"
#include "ocean/osrs/world/world_shop.h"

typedef enum { WM_BUY = 0, WM_SELL = 1 } WmSide;
typedef enum { WM_SLOT_EMPTY = 0, WM_SLOT_BUY, WM_SLOT_SELL } WmSlotState;
typedef enum { WM_OP_NONE = 0, WM_OP_NEW, WM_OP_ABORT, WM_OP_RESET_LIMITS } WmOpKind;

/** Paid units and their total GP cost. No basis is inferred for items without an observed purchase. */
typedef struct {
    uint64_t units, cost;
} WmBasis;

/** One GE slot of one agent, world-owned. Open while done < qty. Aborting sets qty = done.
    basis follows items in escrow or awaiting collection, not the cash retained in the slot. */
typedef struct {
    uint64_t collect_coins;
    uint32_t price;
    uint32_t qty;
    uint32_t done;
    uint32_t collect_items;
    uint32_t serial;
    uint16_t item;
    uint8_t state;
    uint8_t pad;
    WmBasis basis;
} WmSlot;

typedef struct {
    uint32_t price;
    uint32_t qty;
    uint32_t serial;
    uint16_t item;
    uint16_t agent;
    uint8_t kind;
    uint8_t slot;
    uint8_t side;
    uint8_t pad;
} WmOp;

/** One slot's fills in a clearing. coins: net sale proceeds or buy price improvement. Sum tax at each execution price. */
typedef struct {
    uint64_t coins, tax;
    uint32_t units;
    uint32_t serial;
    uint16_t agent;
    uint8_t slot;
    uint8_t pad;
} WmFill;

/** Per-world GE state. Only the world's thread writes it, except inbox, which the clearer writes while no world steps. */
typedef struct {
    WmSlot* slots;
    WmOp* outbox;
    WmFill* inbox;
    uint32_t n_out;
    uint32_t cap_out;
    uint32_t n_in;
    uint32_t index;
    uint32_t agents;
    uint32_t next_serial;
} WmWorld;

/** One offer per global GE slot. The item/side list links global slots; zero remaining means inactive.
 * age: insertion order across the book (the older of two crossing offers sets the fill price). */
typedef struct {
    uint32_t price;
    uint32_t remaining;
    uint32_t next;
    uint32_t serial;
    uint32_t age;
} WmOffer;

typedef struct {
    uint32_t bought;
    uint32_t start;
    uint16_t item;
    uint16_t pad;
} WmLimit;

typedef struct {
    uint64_t key;
    uint32_t world;
    uint32_t op;
} WmOrder;

typedef struct {
    uint32_t last_price; /* Last player-to-player execution. Zero until the first trade. */
} WmFlow;

/** One book per trainer buffer: every world of the buffer submits into it, the last world to finish a tick clears it. */
typedef struct {
    WmWorld** worlds;
    WmOffer* pool;
    uint32_t* head;
    uint32_t* slot_stamp;
    uint32_t* slot_event;
    WmLimit* limits;
    uint16_t* retry;
    uint8_t* in_retry;
    WmOrder* order;
    WmFlow* flow;
    uint64_t seed;
    uint32_t n_worlds;
    uint32_t agents;
    uint32_t n_retry;
    uint32_t epoch;
    uint32_t arrived;
    uint32_t inserted;
    uint32_t active_offers;
} WorldMarket;

static inline uint32_t wm_active_offer_count(const WorldMarket* m) { return m->active_offers; }

typedef struct {
    uint64_t coins;
    uint32_t items;
    uint16_t item;
} WmCollected;

/** Market index of an obj (its note maps to the same row), WM_NO_ITEM if not GE-tradeable. */
static inline uint16_t wm_item_of_obj(uint32_t obj) {
    assert(obj < WM_OBJ_COUNT);
    return WM_OBJ_ITEM[obj];
}

/** Snapshot midpoint or sole quoted side; falls back to cache obj value (at least 1). */
static inline uint32_t wm_guide_price(uint16_t item) {
    assert(item < WM_ITEM_COUNT);
    const WmItem* it = &WM_ITEMS[item];
    int ask = !(it->flags & WM_ITEM_NO_ASK), bid = !(it->flags & WM_ITEM_NO_BID);
    if (ask && bid) return (uint32_t)(((uint64_t)it->ask + it->bid) / 2);
    if (ask) return it->ask;
    if (bid) return it->bid;
    int32_t v = osrs_obj_value(it->obj);
    return v > 0 ? (uint32_t)v : 1u;
}

static inline int wm_is_bogus_price(const WmItem* it) {
    return it->bid >= 50u && it->ask >= (uint64_t)it->bid * 50u && osrs_obj_value(it->obj) <= 1;
}

static uint32_t wm_liq_capped[WM_OBJ_COUNT];
static int wm_liq_state = 0;

/** Liquidation table capped at the cheapest stocked GP shop buy price so shop purchases never mint wealth. */
static inline const uint32_t* wm_liquidation_table(void) {
    if (__builtin_expect(__atomic_load_n(&wm_liq_state, __ATOMIC_ACQUIRE) == 2, 1)) return wm_liq_capped;
    int expected = 0;
    if (__atomic_compare_exchange_n(&wm_liq_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        memcpy(wm_liq_capped, WM_LIQUIDATION_VALUE, sizeof(wm_liq_capped));
        for (uint32_t i = 0; i < WM_OBJ_COUNT; i++)
            if (!osrs_obj_has(i, OSRS_OBJ_TRADEABLE)) wm_liq_capped[i] = 0;
        for (uint32_t i = 0; i < WM_ITEM_COUNT; i++) {
            if (!wm_is_bogus_price(&WM_ITEMS[i])) continue;
            uint16_t obj = WM_ITEMS[i].obj;
            wm_liq_capped[obj] = 0;
            uint16_t cert = osrs_obj_cert_link(obj);
            if (cert != OSRS_OBJ_NONE) wm_liq_capped[cert] = 0;
        }
        for (uint16_t s = 0; s < WS_SHOP_COUNT; s++) {
            if (ws_shop_currency(s) != WS_OBJ_COINS) continue;
            const WsShop* sh = &WS_SHOPS[s];
            for (uint32_t i = sh->first_row; i < sh->first_row + sh->n_rows; i++) {
                const WsStockRow* r = &WS_ROWS[i];
                if (r->stock <= 0 && !(r->flags & WS_ROW_INFINITE)) continue;
                uint32_t buy = (r->flags & (WS_ROW_INFINITE | WS_ROW_NO_BUY))
                    ? ws_row_buy_price(r, r->stock)
                    : ws_row_buy_price(r, r->stock + 1);
                if (wm_liq_capped[r->obj] > buy) wm_liq_capped[r->obj] = buy;
                uint16_t cert = osrs_obj_cert_link(r->obj);
                if (cert != OSRS_OBJ_NONE && wm_liq_capped[cert] > buy) wm_liq_capped[cert] = buy;
            }
        }
        __atomic_store_n(&wm_liq_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&wm_liq_state, __ATOMIC_ACQUIRE) != 2) {}
    }
    return wm_liq_capped;
}

/** Liquidation value V of one obj for the wealth reward: instant-sell after tax capped at stocked shop buy price, 0 when untradeable or illiquid. */
static inline uint32_t wm_liquidation_value(uint32_t obj) {
    assert(obj < WM_OBJ_COUNT);
    return wm_liquidation_table()[obj];
}

static inline uint64_t wm_buy_escrow(uint32_t price, uint32_t qty) { return (uint64_t)price * qty; }

static inline uint64_t wm_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint32_t wm_gslot(const WorldMarket* m, uint32_t world, uint32_t agent, uint32_t slot) {
    return (world * m->agents + agent) * WM_SLOTS + slot;
}

static void wm_empty_book(WorldMarket* m) {
    uint32_t slots = m->n_worlds * m->agents * WM_SLOTS;
    memset(m->pool, 0, sizeof(WmOffer) * slots);
    memset(m->head, 0xff, sizeof(uint32_t) * WM_ITEM_COUNT * 2);
    m->inserted = 0;
    m->active_offers = 0;
}

static WorldMarket* wm_market_create(uint32_t n_worlds, uint32_t agents, uint64_t seed) {
    if (!n_worlds || !agents || agents > 2048 || (uint64_t)n_worlds * agents * WM_SLOTS >= WM_NIL) {
        fprintf(stderr, "world_market: invalid dimensions %u worlds, %u agents\n", n_worlds, agents);
        abort();
    }
    WorldMarket* m = (WorldMarket*)calloc(1, sizeof(WorldMarket));
    if (!m) abort();
    uint32_t slots = n_worlds * agents * WM_SLOTS;
    m->n_worlds = n_worlds;
    m->agents = agents;
    m->seed = seed;
    m->worlds = (WmWorld**)calloc(n_worlds, sizeof(WmWorld*));
    m->pool = (WmOffer*)malloc(sizeof(WmOffer) * slots);
    m->head = (uint32_t*)malloc(sizeof(uint32_t) * WM_ITEM_COUNT * 2);
    m->slot_stamp = (uint32_t*)calloc(slots, sizeof(uint32_t));
    m->slot_event = (uint32_t*)calloc(slots, sizeof(uint32_t));
    m->limits = (WmLimit*)calloc((size_t)n_worlds * agents * WM_LIMIT_ENTRIES, sizeof(WmLimit));
    m->retry = (uint16_t*)malloc(sizeof(uint16_t) * WM_ITEM_COUNT);
    m->in_retry = (uint8_t*)calloc(WM_ITEM_COUNT, 1);
    m->order = (WmOrder*)malloc(sizeof(WmOrder) * slots);
    m->flow = (WmFlow*)calloc(WM_ITEM_COUNT, sizeof(WmFlow));
    if (!m->worlds || !m->pool || !m->head || !m->slot_stamp || !m->slot_event ||
        !m->limits || !m->retry || !m->in_retry || !m->order || !m->flow) abort();
    wm_empty_book(m);
    return m;
}

/** Eval restart: empty book, no limit windows or price history. Worlds reset their own slots. */
static void wm_market_reset(WorldMarket* m) {
    wm_empty_book(m);
    memset(m->limits, 0, sizeof(WmLimit) * (size_t)m->n_worlds * m->agents * WM_LIMIT_ENTRIES);
    memset(m->in_retry, 0, WM_ITEM_COUNT);
    m->n_retry = 0;
    memset(m->flow, 0, sizeof(WmFlow) * WM_ITEM_COUNT);
    m->arrived = 0;
}

static void wm_world_reset(WmWorld* w) {
    memset(w->slots, 0, sizeof(WmSlot) * w->agents * WM_SLOTS);
    w->n_out = 0;
    w->n_in = 0;
}

static void wm_world_init(WmWorld* w, WorldMarket* m, uint32_t index) {
    assert(index < m->n_worlds && !m->worlds[index]);
    memset(w, 0, sizeof(*w));
    w->index = index;
    w->agents = m->agents;
    w->slots = (WmSlot*)calloc((size_t)m->agents * WM_SLOTS, sizeof(WmSlot));
    w->cap_out = m->agents * (2 * WM_SLOTS + 1);
    w->outbox = (WmOp*)calloc(w->cap_out, sizeof(WmOp));
    w->inbox = (WmFill*)calloc((size_t)m->agents * WM_SLOTS, sizeof(WmFill));
    m->worlds[index] = w;
}

static void wm_world_free(WmWorld* w) {
    free(w->slots);
    free(w->outbox);
    free(w->inbox);
}

static void wm_market_free(WorldMarket* m) {
    free(m->worlds);
    free(m->pool);
    free(m->head);
    free(m->slot_stamp);
    free(m->slot_event);
    free(m->limits);
    free(m->retry);
    free(m->in_retry);
    free(m->order);
    free(m->flow);
    free(m);
}

static inline WmSlot* wm_slot(WmWorld* w, uint32_t agent, uint32_t slot) {
    assert(agent < w->agents && slot < WM_SLOTS);
    return &w->slots[agent * WM_SLOTS + slot];
}

static inline void wm_push(WmWorld* w, WmOp op) {
    if (w->n_out == w->cap_out) {
        fprintf(stderr, "world_market: world %u outbox full (%u ops in one tick)\n", w->index, w->cap_out);
        abort();
    }
    w->outbox[w->n_out++] = op;
}

/** Open an offer. The caller has already taken the escrow: wm_buy_escrow(price, qty) coins for a buy, qty items for a sell. */
static void wm_place(WmWorld* w, uint32_t agent, uint32_t slot, WmSide side, uint16_t item, uint32_t price, uint32_t qty) {
    WmSlot* s = wm_slot(w, agent, slot);
    assert(s->state == WM_SLOT_EMPTY);
    assert(item < WM_ITEM_COUNT && price >= 1 && price <= WM_MAX_PRICE && qty >= 1 && qty <= WM_MAX_QTY);
    *s = (WmSlot){.price = price, .qty = qty, .serial = ++w->next_serial, .item = item,
        .state = (uint8_t)(side == WM_BUY ? WM_SLOT_BUY : WM_SLOT_SELL)};
    wm_push(w, (WmOp){.price = price, .qty = qty, .serial = s->serial, .item = item, .agent = (uint16_t)agent, .kind = WM_OP_NEW,
        .slot = (uint8_t)slot, .side = (uint8_t)side});
}

/** Abort an open offer: the unfilled escrow moves to collect now, the book drops the offer at this tick's clearing. */
static void wm_abort(WmWorld* w, uint32_t agent, uint32_t slot) {
    WmSlot* s = wm_slot(w, agent, slot);
    assert(s->state != WM_SLOT_EMPTY && s->done < s->qty);
    uint32_t remaining = s->qty - s->done;
    if (s->state == WM_SLOT_BUY) s->collect_coins += wm_buy_escrow(s->price, remaining);
    else s->collect_items += remaining;
    s->qty = s->done;
    for (uint32_t i = 0; i < w->n_out; i++) {
        WmOp* op = &w->outbox[i];
        if (op->kind == WM_OP_NEW && op->agent == agent && op->slot == slot && op->serial == s->serial) {
            op->kind = WM_OP_NONE;
            return;
        }
    }
    wm_push(w, (WmOp){.serial = s->serial, .item = s->item, .agent = (uint16_t)agent, .kind = WM_OP_ABORT, .slot = (uint8_t)slot,
        .side = (uint8_t)(s->state == WM_SLOT_BUY ? WM_BUY : WM_SELL)});
}

/** Take part of what waits in a slot (coins <= collect_coins, items <= collect_items). A slot with nothing left open becomes empty. */
static void wm_take(WmWorld* w, uint32_t agent, uint32_t slot, uint64_t coins, uint32_t items) {
    WmSlot* s = wm_slot(w, agent, slot);
    if (s->state == WM_SLOT_EMPTY || coins > s->collect_coins || items > s->collect_items) {
        fprintf(stderr, "world_market: wm_take of %llu coins, %u items past what slot %u of agent %u holds\n", (unsigned long long)coins, items, slot, agent);
        abort();
    }
    s->collect_coins -= coins;
    s->collect_items -= items;
    if (s->done == s->qty && !s->collect_coins && !s->collect_items) memset(s, 0, sizeof(*s));
}

/** Take everything waiting in a slot. */
static WmCollected wm_collect(WmWorld* w, uint32_t agent, uint32_t slot) {
    const WmSlot* s = wm_slot(w, agent, slot);
    WmCollected c = {s->collect_coins, s->collect_items, s->item};
    wm_take(w, agent, slot, c.coins, c.items);
    return c;
}

/** A new account takes the agent's seat: its buy-limit windows restart at this tick's clearing. Abort and collect every slot first. */
static void wm_reset_limits(WmWorld* w, uint32_t agent) {
    for (uint32_t s = 0; s < WM_SLOTS; s++) assert(wm_slot(w, agent, s)->state == WM_SLOT_EMPTY);
    wm_push(w, (WmOp){.agent = (uint16_t)agent, .kind = WM_OP_RESET_LIMITS});
}

static inline WmSlot* wm_apply_fill(WmWorld* w, const WmFill* f) {
    WmSlot* s = wm_slot(w, f->agent, f->slot);
    assert(s->state != WM_SLOT_EMPTY && s->serial == f->serial && s->done + f->units <= s->qty);
    s->done += f->units;
    if (s->state == WM_SLOT_BUY) s->collect_items += f->units;
    s->collect_coins += f->coins;
    return s;
}

/** Apply the fills of the previous tick's clearing. Call at the start of the world's tick, before any agent acts. */
static inline void wm_world_apply_inbox(WmWorld* w) {
    for (uint32_t i = 0; i < w->n_in; i++) wm_apply_fill(w, &w->inbox[i]);
    w->n_in = 0;
}

static inline int wm_limit_live(const WmLimit* e, uint32_t tick) {
    return e->bought > 0 && tick - e->start < WM_LIMIT_WINDOW_TICKS;
}

/** Used windows form a prefix: fills reuse the first expired or unused entry, and resets clear the entire row.
 * Expired windows retain their bought count, so zero ends the search even after many windows expire. */
static inline WmLimit* wm_limits(const WorldMarket* m, uint32_t gagent) { return &m->limits[(size_t)gagent * WM_LIMIT_ENTRIES]; }

/** Find the live window or the first reusable entry in the same pass. Only a fill starts a window. */
static inline uint32_t wm_limit_lookup(const WorldMarket* m, uint32_t gagent, uint16_t key, uint32_t tick, WmLimit** window) {
    uint32_t lim = WM_ITEMS[key].limit ? WM_ITEMS[key].limit : WM_UNKNOWN_LIMIT;
    WmLimit* e = wm_limits(m, gagent);
    *window = NULL;
    for (int i = 0; i < WM_LIMIT_ENTRIES; i++) {
        if (wm_limit_live(&e[i], tick)) {
            if (e[i].item != key) continue;
            *window = &e[i];
            return e[i].bought >= lim ? 0 : lim - e[i].bought;
        }
        if (!*window) *window = &e[i];
        if (!e[i].bought) break;
    }
    return lim;
}

/** Units the agent may still buy of an item in its current 4-hour window (the window of its limit key). */
static inline uint32_t wm_limit_allowance(const WorldMarket* m, uint32_t gagent, uint16_t item, uint32_t tick) {
    WmLimit* window;
    return wm_limit_lookup(m, gagent, WM_ITEMS[item].limit_key, tick, &window);
}

/** Whether a new buy offer for item keeps the agent's live limit windows plus open buys of unwindowed limit keys within WM_LIMIT_ENTRIES.
 * Reads the market between clearings, so call it from the world's step only. */
static int wm_buy_admissible(const WorldMarket* m, WmWorld* w, uint32_t agent, uint16_t item, uint32_t tick) {
    item = WM_ITEMS[item].limit_key;
    const WmLimit* e = wm_limits(m, w->index * m->agents + agent);
    /* Even if every open slot needs a distinct window, there's still room for this buy. */
    if (!e[WM_LIMIT_ENTRIES - WM_SLOTS - 1].bought) return 1;
    uint32_t live = 0;
    for (int i = 0; i < WM_LIMIT_ENTRIES; i++) {
        if (!wm_limit_live(&e[i], tick)) continue;
        if (e[i].item == item) return 1;
        live++;
    }
    uint16_t pending[WM_SLOTS];
    uint32_t n_pending = 0;
    for (uint32_t s = 0; s < WM_SLOTS; s++) {
        const WmSlot* sl = wm_slot(w, agent, s);
        if (sl->state != WM_SLOT_BUY || sl->done == sl->qty) continue;
        uint16_t key = WM_ITEMS[sl->item].limit_key;
        int windowed = 0, seen = 0;
        for (int i = 0; i < WM_LIMIT_ENTRIES; i++) windowed |= e[i].item == key && wm_limit_live(&e[i], tick);
        for (uint32_t p = 0; p < n_pending; p++) seen |= pending[p] == key;
        if (key == item) return 1;
        if (!windowed && !seen) pending[n_pending++] = key;
    }
    return live + n_pending < WM_LIMIT_ENTRIES;
}

static void wm_event(WorldMarket* m, uint32_t gslot, uint32_t serial, uint32_t units, uint64_t coins, uint64_t tax) {
    uint32_t per_world = m->agents * WM_SLOTS;
    WmWorld* w = m->worlds[gslot / per_world];
    uint32_t local = gslot % per_world;
    if (m->slot_stamp[gslot] != m->epoch) {
        if (w->n_in == per_world) {
            fprintf(stderr, "world_market: world %u inbox full (%u fills), apply it with wm_world_apply_inbox every tick\n", w->index, per_world);
            abort();
        }
        m->slot_stamp[gslot] = m->epoch;
        m->slot_event[gslot] = w->n_in;
        w->inbox[w->n_in++] = (WmFill){.serial = serial, .agent = (uint16_t)(local / WM_SLOTS), .slot = (uint8_t)(local % WM_SLOTS)};
    }
    WmFill* f = &w->inbox[m->slot_event[gslot]];
    assert(f->serial == serial);
    f->units += units;
    f->coins += coins;
    f->tax += tax;
}

/** Only crossings between distinct owners can resume when a buy limit expires. */
static int wm_needs_retry(const WorldMarket* m, uint16_t item) {
    uint32_t b = m->head[item * 2 + WM_BUY], s = m->head[item * 2 + WM_SELL];
    if (b == WM_NIL || s == WM_NIL) return 0;
    uint32_t owner = b / WM_SLOTS;
    for (uint32_t i = s; i != WM_NIL && m->pool[i].price <= m->pool[b].price; i = m->pool[i].next)
        if (i / WM_SLOTS != owner) return 1;
    for (uint32_t i = m->pool[b].next; i != WM_NIL && m->pool[i].price >= m->pool[s].price; i = m->pool[i].next)
        if (i / WM_SLOTS != owner) return 1;
    return 0;
}

static void wm_retry_add(WorldMarket* m, uint16_t item) {
    if (m->in_retry[item] || !wm_needs_retry(m, item)) return;
    m->in_retry[item] = 1;
    m->retry[m->n_retry++] = item;
}

static void wm_unlink(WorldMarket* m, uint32_t* link) {
    *link = m->pool[*link].next;
    assert(m->active_offers > 0);
    m->active_offers--;
}

/** Refund the bid improvement from escrow and pay the seller net of per-unit tax. */
static void wm_fill(WorldMarket* m, uint16_t item, uint32_t bid_slot, uint32_t ask_slot, uint32_t price, uint32_t tick) {
    WmOffer* bid = &m->pool[bid_slot];
    WmOffer* ask = &m->pool[ask_slot];
    uint16_t key = WM_ITEMS[item].limit_key;
    uint32_t buyer = bid_slot / WM_SLOTS;
    WmLimit* window;
    uint32_t allow = wm_limit_lookup(m, buyer, key, tick, &window);
    if (!allow) return;
    if (!window) {
        fprintf(stderr, "world_market: agent %u holds %d live buy-limit windows, mask new buys with wm_buy_admissible\n", buyer, WM_LIMIT_ENTRIES);
        abort();
    }
    uint32_t n = bid->remaining < ask->remaining ? bid->remaining : ask->remaining;
    if (n > allow) n = allow;
    uint64_t gross = (uint64_t)price * n;
    uint64_t tax = (uint64_t)wm_tax(price, WM_ITEMS[item].flags) * n;
    wm_event(m, bid_slot, bid->serial, n, (uint64_t)(bid->price - price) * n, 0);
    if (wm_limit_live(window, tick)) window->bought += n;
    else *window = (WmLimit){.bought = n, .start = tick, .item = key};
    wm_event(m, ask_slot, ask->serial, n, gross - tax, tax);
    m->flow[item].last_price = price;
    bid->remaining -= n;
    ask->remaining -= n;
}

/** Walk the opposite book in price/FIFO order. On retry the order is a resting ask, so the older
 * side sets the price. Return whether we skipped this owner's offers: another seller can still fill those. */
static inline int wm_match(WorldMarket* m, uint32_t gslot, uint16_t item, uint8_t side, int resting, uint32_t tick) {
    WmOffer* order = &m->pool[gslot];
    int buying = side == WM_BUY, skipped_self = 0;
    uint32_t* link = &m->head[item * 2 + (buying ? WM_SELL : WM_BUY)];
    while (order->remaining && *link != WM_NIL) {
        uint32_t idx = *link;
        WmOffer* o = &m->pool[idx];
        if (buying ? o->price > order->price : o->price < order->price) break;
        if (idx / WM_SLOTS == gslot / WM_SLOTS) {
            skipped_self = 1;
            link = &o->next;
            continue;
        }
        uint32_t price = resting && order->age <= o->age ? order->price : o->price;
        wm_fill(m, item, buying ? gslot : idx, buying ? idx : gslot, price, tick);
        /* If both have units left, this buyer has hit the limit. A seller can try the next bid. */
        if (!o->remaining) wm_unlink(m, link);
        else if (buying) break;
        else link = &o->next;
    }
    return skipped_self;
}

static void wm_match_new(WorldMarket* m, uint32_t gslot, const WmOp* op, uint32_t tick) {
    /* Same-tick cancellations suppress the new op; aborts of older offers have already unlinked them. */
    WmOffer* order = &m->pool[gslot];
    assert(!order->remaining);
    *order = (WmOffer){.price = op->price, .remaining = op->qty, .serial = op->serial};
    wm_match(m, gslot, op->item, op->side, 0, tick);
    if (!order->remaining) return;

    uint32_t* link = &m->head[op->item * 2 + op->side];
    while (*link != WM_NIL && (op->side == WM_BUY ? m->pool[*link].price >= order->price : m->pool[*link].price <= order->price))
        link = &m->pool[*link].next;
    order->next = *link;
    order->age = m->inserted++;
    *link = gslot;
    m->active_offers++;
    wm_retry_add(m, op->item);
}

/** Resting crossings resume in price priority at the older offer's price. */
static void wm_retry_item(WorldMarket* m, uint16_t item, uint32_t tick) {
    for (uint32_t* sell = &m->head[item * 2 + WM_SELL]; *sell != WM_NIL;) {
        WmOffer* s = &m->pool[*sell];
        int skipped_self = wm_match(m, *sell, item, WM_SELL, 1, tick);
        if (!s->remaining) wm_unlink(m, sell);
        else if (skipped_self) sell = &s->next;
        else break;
    }
}

static int wm_order_cmp(const void* a, const void* b) {
    const WmOrder *x = (const WmOrder*)a, *y = (const WmOrder*)b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    if (x->world != y->world) return x->world < y->world ? -1 : 1;
    return x->op < y->op ? -1 : x->op > y->op;
}

static int wm_u16_cmp(const void* a, const void* b) { return (int)*(const uint16_t*)a - (int)*(const uint16_t*)b; }

/** Clear every world's submissions of one tick. Aborts and limit resets first, then resting crossings, then new
 * offers in an order hashed from (seed, tick, slot), so neither thread schedule nor world index decides priority. */
static void wm_clear(WorldMarket* m, uint32_t tick) {
    m->epoch++;
    uint32_t n_new = 0;
    for (uint32_t wi = 0; wi < m->n_worlds; wi++) {
        WmWorld* w = m->worlds[wi];
        if (!w->n_out) continue;
        uint32_t count = w->n_out;
        w->n_out = 0;
        for (uint32_t i = 0; i < count; i++) {
            const WmOp* op = &w->outbox[i];
            uint32_t gslot = wm_gslot(m, wi, op->agent, op->slot);
            if (op->kind == WM_OP_ABORT) {
                WmOffer* order = &m->pool[gslot];
                assert(order->remaining && order->serial == op->serial);
                uint32_t* link = &m->head[op->item * 2 + op->side];
                while (*link != gslot) link = &m->pool[*link].next;
                order->remaining = 0;
                wm_unlink(m, link);
            } else if (op->kind == WM_OP_RESET_LIMITS) {
                memset(wm_limits(m, wi * m->agents + op->agent), 0, sizeof(WmLimit) * WM_LIMIT_ENTRIES);
            } else if (op->kind == WM_OP_NEW) {
                m->order[n_new++] = (WmOrder){wm_mix(m->seed ^ wm_mix(((uint64_t)tick << 32) | gslot)), wi, i};
            }
        }
    }
    uint32_t kept = 0;
    for (uint32_t i = 0; i < m->n_retry; i++) {
        uint16_t item = m->retry[i];
        wm_retry_item(m, item, tick);
        if (wm_needs_retry(m, item)) m->retry[kept++] = item;
        else m->in_retry[item] = 0;
    }
    m->n_retry = kept;
    if (n_new > 1) qsort(m->order, n_new, sizeof(WmOrder), wm_order_cmp);
    for (uint32_t i = 0; i < n_new; i++) {
        WmWorld* w = m->worlds[m->order[i].world];
        const WmOp* op = &w->outbox[m->order[i].op];
        wm_match_new(m, wm_gslot(m, w->index, op->agent, op->slot), op, tick);
    }
    if (m->n_retry > kept && m->n_retry > 1) qsort(m->retry, m->n_retry, sizeof(uint16_t), wm_u16_cmp);
}

/** A world finished its tick. The last of the buffer's worlds to arrive clears the market; returns 1 on that thread.
 * Every world calls it exactly once per tick, and the next tick starts after the buffer's barrier. */
static int wm_world_done(WorldMarket* m, uint32_t tick) {
    uint32_t prev = __atomic_fetch_add(&m->arrived, 1, __ATOMIC_ACQ_REL);
    if (prev + 1 < m->n_worlds) return 0;
    __atomic_store_n(&m->arrived, 0, __ATOMIC_RELAXED);
    wm_clear(m, tick);
    return 1;
}

#endif
#endif
