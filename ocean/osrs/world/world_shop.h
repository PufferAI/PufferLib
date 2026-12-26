#ifndef OSRS_WORLD_SHOP_H
#define OSRS_WORLD_SHOP_H

#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { WS_SHOP_GENERAL = 1u << 0 } WsShopFlag;
typedef enum { WS_ROW_INFINITE = 1u << 0, WS_ROW_NO_BUY = 1u << 1, WS_ROW_FIXED_PRICE = 1u << 2 } WsRowFlag;

/** One shop. Multipliers in 1/10000 (wiki per mille x 10); a general store prices items outside its stock rows with them.
 * currency_obj: inventory obj paid/received (995 = Coins). */
typedef struct {
    uint32_t first_row;
    uint16_t n_rows;
    uint8_t flags;
    uint8_t pad;
    uint32_t sell_mul;
    uint32_t buy_mul;
    uint32_t delta;
    uint16_t currency_obj;
    uint16_t pad2;
} WsShop;

/** One default stock line. value: cache obj value. stock: default count. fixed_price: the wiki's listed price of a delta-0 line whose
 * price the formula does not give (dialogue and quest sellers), used when WS_ROW_FIXED_PRICE is set. */
typedef struct {
    uint16_t obj;
    uint32_t restock_ticks;
    int32_t stock;
    uint32_t value;
    uint32_t sell_mul;
    uint32_t buy_mul;
    uint32_t delta;
    uint32_t fixed_price;
    uint8_t flags;
} WsStockRow;

/** Unit price when the player buys at current stock cur, wiki Module:Shop calculator buy(). Integer truncation equals its truncate(). */
static inline uint32_t ws_price_player_buys(uint32_t value, uint32_t sell_mul, uint32_t delta, int32_t base, int32_t cur) {
    int64_t v = value, s = sell_mul, d = delta;
    int64_t price = v * (s + (int64_t)(base - cur) * d) / 10000;
    int64_t upper = v * (s + 50000) / 10000, lower = v * (s - 10000) / 10000, lowerer = v / 10;
    if (price > upper) return (uint32_t)upper;
    int64_t floor = lower > lowerer ? lower : lowerer;
    if (floor < 1) floor = 1;
    if (price < floor) return (uint32_t)floor;
    return (uint32_t)price;
}

/** Unit price when the player sells at current stock cur, wiki Module:Shop calculator sell(). */
static inline uint32_t ws_price_player_sells(uint32_t value, uint32_t buy_mul, uint32_t delta, int32_t base, int32_t cur) {
    int64_t v = value, b = buy_mul, d = delta, price;
    if (cur < base) price = v * (b + (int64_t)(base - cur) * d) / 10000;
    else price = v * (b - (int64_t)(cur - base) * d) / 10000;
    int64_t upper = v + v * b / 10000, lower = v / 10;
    if (price > upper) return (uint32_t)upper;
    if (price <= lower) return (uint32_t)lower;
    return (uint32_t)price;
}

#ifndef WORLD_ECONOMY_TYPES_ONLY

#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/world/gen/world_shop_generated.h"

#define WS_NIL 0xFFFFu
#define WS_MAX_BATCH 50
#define WS_OBJ_COINS 995u

static inline uint16_t ws_shop_currency(uint16_t shop) { return WS_SHOPS[shop].currency_obj; }

/** An off-default stock count of one shop line, valid at tick. row: index into WS_ROWS, WS_NIL for an item sold in that the shop does not stock. */
typedef struct {
    uint16_t obj;
    uint16_t row;
    uint16_t next;
    uint16_t pad;
    int32_t count;
    uint32_t tick;
} WsLive;

/** Per-world shop stock, copy-on-write: a line has a WsLive only while its count is off its default. */
typedef struct {
    WsLive* live;
    uint16_t* head;
    uint16_t free_head;
    uint16_t cap;
} WsWorld;

typedef struct {
    uint32_t units;
    uint64_t coins;
} WsDeal;

/** One line as the shop interface shows it. */
typedef struct {
    uint16_t obj;
    int32_t count;
    uint32_t buy_price;
    uint32_t sell_price;
} WsView;

static inline void ws_world_reset(WsWorld* w) {
    for (uint16_t i = 0; i < w->cap; i++) w->live[i].next = (uint16_t)(i + 1 < w->cap ? i + 1 : WS_NIL);
    w->free_head = 0;
    for (int i = 0; i < WS_SHOP_COUNT; i++) w->head[i] = WS_NIL;
}

static inline void ws_world_init(WsWorld* w, uint16_t cap) {
    assert(cap > 0 && cap < WS_NIL);
    w->cap = cap;
    w->live = (WsLive*)calloc(cap, sizeof(WsLive));
    w->head = (uint16_t*)malloc(sizeof(uint16_t) * WS_SHOP_COUNT);
    if (!w->live || !w->head) abort();
    ws_world_reset(w);
}

static inline void ws_world_free(WsWorld* w) {
    free(w->live);
    free(w->head);
}

static inline int32_t ws_target(uint16_t row) { return row == WS_NIL ? 0 : WS_ROWS[row].stock; }

static inline uint32_t ws_period(uint16_t row) { return row == WS_NIL ? WS_NON_STOCK_DECAY_TICKS : WS_ROWS[row].restock_ticks; }

/** Count after the global-clock restock steps between t0 and t: one unit toward the target every tick % period == 0 (rsmod ShopRestockProcess). */
static inline int32_t ws_restocked(int32_t count, int32_t target, uint32_t period, uint32_t t0, uint32_t t) {
    int64_t steps = (int64_t)(t / period) - (int64_t)(t0 / period);
    if (count < target) return (int32_t)(count + steps < target ? count + steps : target);
    return (int32_t)(count - steps > target ? count - steps : target);
}

static inline int32_t ws_count_at(const WsLive* l, uint32_t tick) {
    if (l->tick == tick) return l->count;
    return ws_restocked(l->count, ws_target(l->row), ws_period(l->row), l->tick, tick);
}

static inline void ws_unlink(WsWorld* w, uint16_t* link) {
    uint16_t i = *link;
    *link = w->live[i].next;
    w->live[i].next = w->free_head;
    w->free_head = i;
}

/** All live lines of a shop share one tick. Trades release a line immediately on returning to default. */
static inline void ws_settle(WsWorld* w, uint16_t shop, uint32_t tick) {
    uint16_t* link = &w->head[shop];
    if (*link != WS_NIL && w->live[*link].tick == tick) return;
    while (*link != WS_NIL) {
        WsLive* l = &w->live[*link];
        l->count = ws_count_at(l, tick);
        l->tick = tick;
        if (l->count == ws_target(l->row)) ws_unlink(w, link);
        else link = &l->next;
    }
}

static inline uint32_t ws_row_sell_price(const WsStockRow* r, int32_t count) {
    return ws_price_player_sells(r->value, r->buy_mul, r->delta, r->stock, count);
}

static inline uint32_t ws_extra_sell_price(const WsShop* s, uint32_t value, int32_t count) {
    return ws_price_player_sells(value, s->buy_mul, s->delta, 0, count);
}

/** Player's unit price at stock count: the wiki formula, or the listed price of a fixed line, raised to what the shop pays for that unit
 * back at count - 1. The wiki formula lets a buy-then-sell-back profit wherever buy_mul * (sell_mul + delta) > 1 (fur traders, equal
 * multiplier shops); the floor closes that until a recording settles the live overstock formula (economy spec R1). */
static inline uint32_t ws_row_buy_price(const WsStockRow* r, int32_t count) {
    uint32_t p = (r->flags & WS_ROW_FIXED_PRICE) ? r->fixed_price : ws_price_player_buys(r->value, r->sell_mul, r->delta, r->stock, count);
    if (r->flags & WS_ROW_NO_BUY) return p;
    uint32_t back = ws_row_sell_price(r, count - 1);
    return p > back ? p : back;
}

static inline uint32_t ws_extra_buy_price(const WsShop* s, uint32_t value, int32_t count) {
    uint32_t p = ws_price_player_buys(value, s->sell_mul, s->delta, 0, count);
    uint32_t back = ws_extra_sell_price(s, value, count - 1);
    return p > back ? p : back;
}

static inline uint16_t ws_row_of(uint16_t shop, uint16_t obj) {
    const WsShop* s = &WS_SHOPS[shop];
    for (uint32_t r = s->first_row; r < s->first_row + s->n_rows; r++)
        if (WS_ROWS[r].obj == obj) return (uint16_t)r;
    return WS_NIL;
}

static inline uint16_t* ws_link(const WsWorld* w, uint16_t shop, uint16_t obj) {
    uint16_t* link = &w->head[shop];
    while (*link != WS_NIL && w->live[*link].obj != obj) link = &w->live[*link].next;
    return link;
}

static inline WsLive* ws_find(const WsWorld* w, uint16_t shop, uint16_t obj) {
    uint16_t i = *ws_link(w, shop, obj);
    return i == WS_NIL ? NULL : &w->live[i];
}

/** Commit a nonzero stock change at the link found before pricing the batch. */
static inline void ws_set_stock(WsWorld* w, uint16_t* link, uint16_t shop, uint16_t obj, uint16_t row, uint32_t tick, int32_t count) {
    if (*link != WS_NIL) {
        WsLive* l = &w->live[*link];
        l->count = count;
        if (count == ws_target(l->row)) ws_unlink(w, link);
        return;
    }
    if (w->free_head == WS_NIL)
        for (uint16_t s = 0; s < WS_SHOP_COUNT; s++) ws_settle(w, s, tick);
    if (w->free_head == WS_NIL) {
        fprintf(stderr, "world_shop: %u off-default shop lines in one world\n", w->cap);
        abort();
    }
    uint16_t i = w->free_head;
    WsLive* l = &w->live[i];
    w->free_head = l->next;
    *l = (WsLive){.obj = obj, .row = row, .next = w->head[shop], .count = count, .tick = tick};
    w->head[shop] = i;
}

static inline int32_t ws_row_count_at(const WsWorld* w, uint16_t shop, const WsStockRow* row, uint32_t tick) {
    if (row->flags & WS_ROW_INFINITE) return row->stock;
    const WsLive* l = ws_find(w, shop, row->obj);
    return l ? ws_count_at(l, tick) : row->stock;
}

/** Project stock rows in order, then surviving sold-in items, without settling the shop. */
static inline uint32_t ws_lines_at(const WsWorld* w, uint16_t shop, uint32_t tick, WsView* out, uint32_t cap) {
    const WsShop* s = &WS_SHOPS[shop];
    uint32_t n = 0;
    for (uint32_t r = s->first_row; r < s->first_row + s->n_rows; r++) {
        const WsStockRow* row = &WS_ROWS[r];
        int32_t count = ws_row_count_at(w, shop, row, tick);
        int32_t view_count = (row->flags & WS_ROW_INFINITE) ? WS_INFINITE_PURCHASE_CAP : count;
        assert(n < cap);
        out[n++] = (WsView){row->obj, view_count, ws_row_buy_price(row, count),
            ((row->flags & WS_ROW_NO_BUY) || !osrs_obj_has(row->obj, OSRS_OBJ_TRADEABLE)) ? 0
                : ws_row_sell_price(row, count)};
    }
    for (uint16_t i = w->head[shop]; i != WS_NIL; i = w->live[i].next) {
        const WsLive* l = &w->live[i];
        if (l->row != WS_NIL) continue;
        int32_t count = ws_count_at(l, tick);
        if (!count) continue;
        uint32_t v = (uint32_t)osrs_obj_value(l->obj);
        assert(n < cap);
        out[n++] = (WsView){l->obj, count, ws_extra_buy_price(s, v, count), ws_extra_sell_price(s, v, count)};
    }
    return n;
}

/** Every mutation settles all live lines together. With no live lines the tick is immaterial. */
static inline uint32_t ws_lines(const WsWorld* w, uint16_t shop, WsView* out, uint32_t cap) {
    uint16_t head = w->head[shop];
    return ws_lines_at(w, shop, head == WS_NIL ? 0 : w->live[head].tick, out, cap);
}

/** ws_lines of the shop settled at tick. */
static inline uint32_t ws_view(WsWorld* w, uint16_t shop, uint32_t tick, WsView* out, uint32_t cap) {
    ws_settle(w, shop, tick);
    return ws_lines_at(w, shop, tick, out, cap);
}

/** Player buys up to qty (a batch of 1, 5, 10 or 50) of obj, stopping at empty stock or when coins run out. Infinite lines sell at most WS_INFINITE_PURCHASE_CAP per purchase. */
static inline WsDeal ws_buy(WsWorld* w, uint16_t shop, uint16_t obj, uint32_t qty, uint64_t coins, uint32_t tick) {
    assert(qty >= 1 && qty <= WS_MAX_BATCH);
    ws_settle(w, shop, tick);
    const WsShop* s = &WS_SHOPS[shop];
    uint16_t row = ws_row_of(shop, obj);
    WsDeal d = {0, 0};
    if (row != WS_NIL && (WS_ROWS[row].flags & WS_ROW_INFINITE)) {
        const WsStockRow* r = &WS_ROWS[row];
        uint32_t price = ws_row_buy_price(r, r->stock);
        uint32_t cap = qty < WS_INFINITE_PURCHASE_CAP ? qty : WS_INFINITE_PURCHASE_CAP;
        if ((uint64_t)cap * price > coins) cap = (uint32_t)(coins / price);
        return (WsDeal){cap, (uint64_t)cap * price};
    }
    uint16_t* link = ws_link(w, shop, obj);
    int32_t count = *link == WS_NIL ? ws_target(row) : w->live[*link].count;
    uint32_t value = row != WS_NIL ? WS_ROWS[row].value : (uint32_t)osrs_obj_value(obj);
    while (d.units < qty && count > 0) {
        uint32_t price = row != WS_NIL ? ws_row_buy_price(&WS_ROWS[row], count) : ws_extra_buy_price(s, value, count);
        if (d.coins + price > coins) break;
        d.units++;
        d.coins += price;
        count--;
    }
    if (d.units) ws_set_stock(w, link, shop, obj, row, tick, count);
    return d;
}

/** Read-only acceptance of an unnoted item at tick. On acceptance the optional unit price can be zero. */
static inline int ws_quote_sale(const WsWorld* w, uint16_t shop, uint16_t obj, uint32_t tick, uint32_t* price) {
    assert(osrs_obj_form(obj) == OSRS_OBJ_FORM_NORMAL);
    if (!osrs_obj_has(obj, OSRS_OBJ_TRADEABLE)) return 0;
    uint16_t row = ws_row_of(shop, obj);
    if (row != WS_NIL) {
        const WsStockRow* r = &WS_ROWS[row];
        if (r->flags & WS_ROW_NO_BUY) return 0;
        if (price) *price = ws_row_sell_price(r, ws_row_count_at(w, shop, r, tick));
        return 1;
    }
    const WsShop* s = &WS_SHOPS[shop];
    if (!(s->flags & WS_SHOP_GENERAL)) return 0;
    uint32_t held = s->n_rows;
    int32_t count = 0;
    for (uint16_t i = w->head[shop]; i != WS_NIL; i = w->live[i].next) {
        const WsLive* l = &w->live[i];
        if (l->row != WS_NIL) continue;
        if (l->obj == obj) {
            /* Even if this line expires, its own slot is available. */
            if (!price) return 1;
            count = ws_count_at(l, tick);
            break;
        }
        held += ws_count_at(l, tick) != 0;
    }
    if (held >= WS_INV_SIZE) return 0;
    if (price) *price = ws_extra_sell_price(s, (uint32_t)osrs_obj_value(obj), count);
    return 1;
}

/** A general store asked about an item off its stock rows is settled first. */
static inline int ws_accepts(WsWorld* w, uint16_t shop, uint16_t obj, uint32_t tick) {
    if (!osrs_obj_has(obj, OSRS_OBJ_TRADEABLE)) return 0;
    if ((WS_SHOPS[shop].flags & WS_SHOP_GENERAL) && ws_row_of(shop, obj) == WS_NIL) ws_settle(w, shop, tick);
    return ws_quote_sale(w, shop, obj, tick, NULL);
}

/** Price successive units at their stock levels, stopping before either stack would overflow. */
static inline WsDeal ws_sale_batch(uint16_t shop, uint16_t obj, uint16_t row, int32_t count, uint32_t qty, uint64_t room) {
    const WsStockRow* r = row == WS_NIL ? NULL : &WS_ROWS[row];
    uint32_t value = r ? r->value : (uint32_t)osrs_obj_value(obj);
    int infinite = r && (r->flags & WS_ROW_INFINITE);
    WsDeal d = {0, 0};
    while (d.units < qty && (infinite || count < INT32_MAX)) {
        uint32_t price = r ? ws_row_sell_price(r, count) : ws_extra_sell_price(&WS_SHOPS[shop], value, count);
        if (d.coins + price > room) break;
        d.coins += price;
        d.units++;
        if (!infinite) count++;
    }
    return d;
}

/** Player sells a batch of qty of obj (unnoted). The caller checks ws_accepts first. */
static inline WsDeal ws_sell(WsWorld* w, uint16_t shop, uint16_t obj, uint32_t qty, uint32_t tick) {
    assert(qty >= 1 && qty <= WS_MAX_BATCH && ws_accepts(w, shop, obj, tick));
    ws_settle(w, shop, tick);
    uint16_t row = ws_row_of(shop, obj);
    uint16_t* link = ws_link(w, shop, obj);
    int32_t count = *link == WS_NIL ? ws_target(row) : w->live[*link].count;
    WsDeal d = ws_sale_batch(shop, obj, row, count, qty, UINT64_MAX);
    if (d.units && (row == WS_NIL || !(WS_ROWS[row].flags & WS_ROW_INFINITE)))
        ws_set_stock(w, link, shop, obj, row, tick, count + (int32_t)d.units);
    return d;
}
#endif
#endif
