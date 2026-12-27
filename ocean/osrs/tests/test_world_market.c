/* GE library laws: wiki tax examples, reference table laws, u64 headroom, resting-price FIFO matching, buy limits
 * (wiki Grand Exchange/Buying limits: reset 4 hours after the first buy, then a crossed resting pair trades),
 * player-only clearing, coin and item conservation over random order streams, and identical results under any world finish order or
 * thread schedule. Prints ns per cleared op (shared box, contended: an order of magnitude, not a benchmark). */

#include <pthread.h>
#include <time.h>

#ifdef __APPLE__
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    unsigned count, cur, gen;
} pthread_barrier_t;
static int pthread_barrier_init(pthread_barrier_t* b, const void* attr, unsigned count) {
    (void)attr;
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count; b->cur = 0; b->gen = 0;
    return 0;
}
static int pthread_barrier_wait(pthread_barrier_t* b) {
    pthread_mutex_lock(&b->mu);
    unsigned g = b->gen;
    if (++b->cur == b->count) { b->cur = 0; b->gen++; pthread_cond_broadcast(&b->cv); }
    else while (b->gen == g) pthread_cond_wait(&b->cv, &b->mu);
    pthread_mutex_unlock(&b->mu);
    return 0;
}
static int pthread_barrier_destroy(pthread_barrier_t* b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
    return 0;
}
#endif

#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/world/world_market.h"

static uint16_t obj_named(const char* gameval) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (strcmp(osrs_obj_gameval_name((uint16_t)id), gameval) == 0) return (uint16_t)id;
    fprintf(stderr, "no obj %s\n", gameval);
    abort();
}

static uint16_t item_named(const char* gameval) {
    uint16_t item = wm_item_of_obj(obj_named(gameval));
    assert(item != WM_NO_ITEM);
    return item;
}

static uint16_t item_where(uint16_t want, uint16_t unwanted, int skip) {
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++)
        if ((WM_ITEMS[i].flags & want) == want && !(WM_ITEMS[i].flags & unwanted) && skip-- == 0) return i;
    abort();
}

static void test_tax(void) {
    printf("tax (wiki Grand Exchange == Convenience fee and item sink ==)\n");
    CHECK("49 pays no tax", wm_tax(49, 0) == 0);
    CHECK("50: seller receives 49", 50 - wm_tax(50, 0) == 49);
    CHECK("99: seller receives 98", 99 - wm_tax(99, 0) == 98);
    CHECK("100: seller receives 98", 100 - wm_tax(100, 0) == 98);
    CHECK("cap 5M per item at 250M", wm_tax(250000000, 0) == 5000000);
    CHECK("cap 5M per item at max price", wm_tax(WM_MAX_PRICE, 0) == 5000000);
    CHECK("just under the cap", wm_tax(249999999, 0) == 4999999);
    uint16_t lobster = item_named("lobster");
    CHECK("lobster is tax exempt (wiki Exempt from tax)", (WM_ITEMS[lobster].flags & WM_ITEM_TAX_EXEMPT) != 0);
    CHECK("exempt item pays no tax", wm_tax(1000000, WM_ITEMS[lobster].flags) == 0);
    int exempt = 0;
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++) exempt += (WM_ITEMS[i].flags & WM_ITEM_TAX_EXEMPT) != 0;
    ASSERT_INT_EQ("48 exempt rows: 45 wiki entries, energy potion as 4 doses", exempt, 48);
}

static void test_table(void) {
    printf("reference table\n");
    CHECK("market table built from this obj table", WM_OBJ_SOURCE_HASH == OSRS_OBJ_SOURCE_HASH && WM_OBJ_COUNT == OSRS_OBJ_COUNT);
    int inverted = 0, printer = 0, value_over_bid = 0, dead_value = 0, map_broken = 0;
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++) {
        const WmItem* it = &WM_ITEMS[i];
        inverted += it->ask < it->bid;
        if (!(it->flags & (WM_ITEM_NO_ASK | WM_ITEM_NO_BID | WM_ITEM_LIMIT_UNKNOWN)))
            printer += (uint64_t)it->bid - wm_tax(it->bid, it->flags) > it->ask;
        value_over_bid += it->liquidation > it->bid;
        dead_value += (it->flags & WM_ITEM_NO_BID) && it->liquidation != 0;
        map_broken += wm_item_of_obj(it->obj) != i;
        uint16_t note = osrs_obj_cert_link(it->obj);
        if (note != OSRS_OBJ_NONE) map_broken += wm_item_of_obj(note) != i || wm_liquidation_value(note) != wm_liquidation_value(it->obj);
        value_over_bid += wm_liquidation_value(it->obj) > it->liquidation;
    }
    int shop_exploit = 0;
    for (uint16_t s = 0; s < WS_SHOP_COUNT; s++) {
        if (ws_shop_currency(s) != WS_OBJ_COINS) continue;
        const WsShop* sh = &WS_SHOPS[s];
        for (uint32_t i = sh->first_row; i < sh->first_row + sh->n_rows; i++) {
            const WsStockRow* r = &WS_ROWS[i];
            if (r->stock <= 0 && !(r->flags & WS_ROW_INFINITE)) continue;
            uint32_t buy = ws_row_buy_price(r, r->stock);
            shop_exploit += wm_liquidation_value(r->obj) > buy;
            uint16_t note = osrs_obj_cert_link(r->obj);
            if (note != OSRS_OBJ_NONE) shop_exploit += wm_liquidation_value(note) > buy;
        }
    }
    ASSERT_INT_EQ("no stocked GP shop item has liquidation value above shop buy price", shop_exploit, 0);
    ASSERT_INT_EQ("ask >= bid on every row (economy review B1)", inverted, 0);
    ASSERT_INT_EQ("reference bid net of tax never exceeds the ask", printer, 0);
    ASSERT_INT_EQ("liquidation value never above the reference bid", value_over_bid, 0);
    ASSERT_INT_EQ("no reference bid, no liquidation value", dead_value, 0);
    ASSERT_INT_EQ("obj and note map to their row", map_broken, 0);
    CHECK("coins are worth 1 each", wm_liquidation_value(obj_named("coins")) == 1);
    CHECK("platinum token is worth 1000", wm_liquidation_value(obj_named("platinum")) == 1000);
    CHECK("untradeable obj is worth 0", wm_item_of_obj(obj_named("coins")) == WM_NO_ITEM);
    CHECK("lobster buy limit 6000 (mapping API, economy spec 1.1)", WM_ITEMS[item_named("lobster")].limit == 6000);
    CHECK("iron ore buy limit 13000", WM_ITEMS[item_named("iron_ore")].limit == 13000);
    uint32_t max_limit = 0;
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++) max_limit = WM_ITEMS[i].limit > max_limit ? WM_ITEMS[i].limit : max_limit;
    CHECK("limits above u16 survive (Ancient essence 300000, review B3)", max_limit >= 300000);
}

typedef struct {
    WorldMarket* m;
    WmWorld* w;
    uint32_t n;
} Market;

static Market market_new(uint32_t worlds, uint32_t agents, uint64_t seed) {
    Market mk = {wm_market_create(worlds, agents, seed), calloc(worlds, sizeof(WmWorld)), worlds};
    for (uint32_t i = 0; i < worlds; i++) wm_world_init(&mk.w[i], mk.m, i);
    return mk;
}

static void market_free(Market* mk) {
    for (uint32_t i = 0; i < mk->n; i++) wm_world_free(&mk->w[i]);
    free(mk->w);
    wm_market_free(mk->m);
}

static void market_tick(Market* mk, uint32_t tick) {
    for (uint32_t i = 0; i < mk->n; i++) wm_world_done(mk->m, tick);
    for (uint32_t i = 0; i < mk->n; i++) wm_world_apply_inbox(&mk->w[i]);
}

static void test_no_counterparty(void) {
    printf("no counterparty\n");
    Market mk = market_new(1, 1, 7);
    uint16_t item = item_named("mcannonball");
    wm_place(&mk.w[0], 0, 0, WM_BUY, item, WM_MAX_PRICE, 2);
    market_tick(&mk, 1);
    WmSlot* buy = wm_slot(&mk.w[0], 0, 0);
    CHECK("a lone max-price bid stays in escrow", !buy->done && !buy->collect_items && !buy->collect_coins && wm_active_offer_count(mk.m) == 1);
    wm_place(&mk.w[0], 0, 1, WM_SELL, item, 1, 2);
    market_tick(&mk, 2);
    market_tick(&mk, 2 + WM_LIMIT_WINDOW_TICKS);
    WmSlot* sell = wm_slot(&mk.w[0], 0, 1);
    CHECK("a player cannot cross their own offers or set a price",
        !buy->done && !sell->done && wm_active_offer_count(mk.m) == 2 && mk.m->flow[item].last_price == 0);
    wm_abort(&mk.w[0], 0, 0);
    market_tick(&mk, 3 + WM_LIMIT_WINDOW_TICKS);
    CHECK("the unmatched ask stays open and the entire bid is refundable",
        !sell->done && !sell->collect_coins && buy->collect_coins == wm_buy_escrow(WM_MAX_PRICE, 2) && wm_active_offer_count(mk.m) == 1);
    market_free(&mk);
}

static void test_matching(void) {
    printf("matching\n");
    uint16_t item = item_named("iron_ore");
    Market mk = market_new(2, 4, 1);
    wm_place(&mk.w[0], 0, 0, WM_SELL, item, 1000, 10);
    market_tick(&mk, 1);
    wm_place(&mk.w[1], 0, 0, WM_SELL, item, 1000, 10);
    wm_place(&mk.w[1], 1, 0, WM_SELL, item, 1100, 10);
    market_tick(&mk, 2);
    wm_place(&mk.w[0], 1, 3, WM_BUY, item, 1200, 15);
    market_tick(&mk, 3);
    WmSlot* first = wm_slot(&mk.w[0], 0, 0);
    WmSlot* second = wm_slot(&mk.w[1], 0, 0);
    WmSlot* dear = wm_slot(&mk.w[1], 1, 0);
    WmSlot* buy = wm_slot(&mk.w[0], 1, 3);
    CHECK("older offer at the same price fills first (FIFO)", first->done == 10 && second->done == 5 && dear->done == 0);
    CHECK("fills at the resting price, seller pays 2% per item", first->collect_coins == 10ull * (1000 - 20));
    CHECK("buyer gets the price difference back", buy->done == 15 && buy->collect_items == 15 && buy->collect_coins == 15ull * 200);
    wm_place(&mk.w[1], 2, 0, WM_BUY, item, 1150, 4);
    market_tick(&mk, 4);
    CHECK("new buy fills the best remaining ask", second->done == 9 && dear->done == 0);
    wm_place(&mk.w[0], 2, 0, WM_SELL, item, 900, 3);
    wm_place(&mk.w[0], 3, 0, WM_BUY, item, 950, 5);
    market_tick(&mk, 5);
    WmSlot* low_sell = wm_slot(&mk.w[0], 2, 0);
    WmSlot* low_buy = wm_slot(&mk.w[0], 3, 0);
    uint32_t fill = mk.m->flow[item].last_price;
    CHECK("same-tick crossing offers execute at the first side's price",
        low_sell->done == 3 && low_buy->done == 3 && (fill == 900 || fill == 950) &&
        low_sell->collect_coins == 3ull * (fill - wm_tax(fill, WM_ITEMS[item].flags)) && low_buy->collect_coins == 3ull * (950 - fill));
    wm_place(&mk.w[0], 3, 1, WM_BUY, item, 2000, 2);
    wm_abort(&mk.w[1], 1, 0);
    CHECK("abort returns the unfilled items at once", dear->collect_items == 10 && dear->qty == dear->done);
    market_tick(&mk, 6);
    CHECK("a same-tick abort precedes the new bid, leaving just one unit to buy",
        wm_slot(&mk.w[0], 3, 1)->done == 1 && second->done == 10 && dear->done == 0 && mk.m->flow[item].last_price == 1000);
    WmCollected c = wm_collect(&mk.w[0], 0, 0);
    CHECK("collect empties a filled slot", c.coins == 9800 && c.items == 0 && first->state == WM_SLOT_EMPTY);
    market_free(&mk);
}

static void test_slot_reuse(void) {
    Market mk = market_new(1, 3, 5);
    WmWorld* w = &mk.w[0];
    uint16_t ore = item_named("iron_ore"), lobster = item_named("lobster");
    wm_place(w, 0, 0, WM_SELL, ore, 100, 3);
    wm_place(w, 1, 0, WM_SELL, lobster, 50, 2);
    market_tick(&mk, 1);
    wm_place(w, 2, 0, WM_BUY, ore, 120, 1);
    market_tick(&mk, 2);

    wm_abort(w, 0, 0);
    WmCollected old = wm_collect(w, 0, 0);
    CHECK("partial seller recovers the unfilled ore and net proceeds", old.item == ore && old.items == 2 && old.coins == 98);
    wm_place(w, 0, 0, WM_BUY, ore, 110, 1);
    wm_abort(w, 0, 0);
    CHECK("a same-tick replacement can itself be cancelled", wm_collect(w, 0, 0).coins == 110);
    wm_place(w, 0, 0, WM_BUY, lobster, 80, 2);
    wm_place(w, 2, 1, WM_BUY, ore, 150, 2);
    market_tick(&mk, 3);
    WmCollected replacement = wm_collect(w, 0, 0);
    CHECK("only the final replacement trades and the old ask is gone",
        replacement.item == lobster && replacement.items == 2 && replacement.coins == 60 &&
        !wm_slot(w, 2, 1)->done && wm_active_offer_count(mk.m) == 1);

    wm_place(w, 0, 0, WM_SELL, ore, 130, 2);
    market_tick(&mk, 4);
    CHECK("a fully filled slot can sell again at the resting bid",
        wm_slot(w, 0, 0)->collect_coins == 294 && wm_slot(w, 2, 1)->collect_items == 2 && !wm_active_offer_count(mk.m));
    market_free(&mk);
}

static void test_limits(void) {
    printf("buy limits\n");
    uint16_t item = item_named("mcannonball");
    uint32_t limit = WM_ITEMS[item].limit;
    Market mk = market_new(1, 2, 8);
    wm_place(&mk.w[0], 1, 0, WM_SELL, item, 150, limit + 5);
    market_tick(&mk, 1);
    wm_place(&mk.w[0], 0, 0, WM_BUY, item, 200, limit + 5);
    market_tick(&mk, 10);
    WmSlot* buy = wm_slot(&mk.w[0], 0, 0);
    WmSlot* sell = wm_slot(&mk.w[0], 1, 0);
    CHECK("a crossing order fills only up to the buy limit", buy->done == limit && sell->done == limit && buy->collect_coins == 50ull * limit);
    market_tick(&mk, 10 + WM_LIMIT_WINDOW_TICKS - 1);
    CHECK("the window starts on the first purchase, not the original listing", buy->done == limit && sell->done == limit);
    market_tick(&mk, 10 + WM_LIMIT_WINDOW_TICKS);
    CHECK("the balance fills at the older ask when the window resets",
        buy->done == limit + 5 && sell->done == limit + 5 && buy->collect_coins == 50ull * (limit + 5) && sell->collect_coins == 147ull * (limit + 5));
    market_free(&mk);

    Market c = market_new(1, 2, 8);
    wm_place(&c.w[0], 1, 0, WM_SELL, item, 100, limit);
    wm_place(&c.w[0], 0, 0, WM_BUY, item, 100, limit);
    market_tick(&c, 1);
    CHECK("the first buys fill the limit", wm_slot(&c.w[0], 0, 0)->done == limit);
    wm_place(&c.w[0], 0, 1, WM_BUY, item, 200, 5);
    market_tick(&c, 3);
    wm_place(&c.w[0], 1, 1, WM_SELL, item, 150, 5);
    market_tick(&c, 4);
    WmSlot* blocked = wm_slot(&c.w[0], 0, 1);
    WmSlot* under = wm_slot(&c.w[0], 1, 1);
    CHECK("a new buy shares the exhausted limit and cannot take a cheaper sell", blocked->done == 0 && under->done == 0);
    market_tick(&c, WM_LIMIT_WINDOW_TICKS);
    CHECK("still crossed while the window runs", blocked->done == 0 && under->done == 0);
    market_tick(&c, 1 + WM_LIMIT_WINDOW_TICKS);
    CHECK("window over: the crossed pair fills at the older buy's price",
        blocked->done == 5 && under->done == 5 && blocked->collect_coins == 0 && under->collect_coins == 5ull * 196 && c.m->flow[item].last_price == 200);
    market_free(&c);

    uint16_t unknown = item_where(WM_ITEM_LIMIT_UNKNOWN, WM_ITEM_TAX_EXEMPT, 0);
    Market u = market_new(1, 2, 9);
    wm_place(&u.w[0], 1, 0, WM_SELL, unknown, 100, WM_UNKNOWN_LIMIT + 1);
    wm_place(&u.w[0], 0, 0, WM_BUY, unknown, 100, WM_UNKNOWN_LIMIT + 1);
    market_tick(&u, 1);
    CHECK("unknown limit: player buys stop at the snapshot's most common limit",
        WM_UNKNOWN_LIMIT > 0 && WM_ITEMS[unknown].limit == WM_UNKNOWN_LIMIT && wm_slot(&u.w[0], 0, 0)->done == WM_UNKNOWN_LIMIT);
    market_free(&u);

    uint16_t p4 = item_named("4doseprayerrestore"), p3 = item_named("3doseprayerrestore"), p1 = item_named("1doseprayerrestore");
    CHECK("prayer potion doses share the 4-dose window", WM_ITEMS[p3].limit_key == p4 && WM_ITEMS[p1].limit_key == p4 && WM_ITEMS[p4].limit_key == p4);
    CHECK("an unconnected item is its own key", WM_ITEMS[item_named("lobster")].limit_key == item_named("lobster"));
    Market l = market_new(1, 2, 10);
    uint32_t pcap = WM_ITEMS[p4].limit;
    wm_place(&l.w[0], 1, 0, WM_SELL, p4, 100, pcap - 10);
    wm_place(&l.w[0], 0, 0, WM_BUY, p4, 100, pcap - 10);
    market_tick(&l, 1);
    wm_place(&l.w[0], 1, 1, WM_SELL, p3, 75, 100);
    wm_place(&l.w[0], 0, 1, WM_BUY, p3, 75, 100);
    market_tick(&l, 2);
    CHECK("connected limit: 10 units of (3) left after cap - 10 of (4) (wiki Grand Exchange/Buying limits)",
        wm_slot(&l.w[0], 0, 0)->done == pcap - 10 && wm_slot(&l.w[0], 0, 1)->done == 10 && wm_slot(&l.w[0], 1, 1)->done == 10);
    market_free(&l);
}

static void test_overflow(void) {
    printf("u64 headroom\n");
    uint16_t item = 0;
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++)
        if (WM_ITEMS[i].limit_key == i && !(WM_ITEMS[i].flags & WM_ITEM_TAX_EXEMPT) && WM_ITEMS[i].limit > WM_ITEMS[item].limit)
            item = i;
    uint32_t n = WM_ITEMS[item].limit;
    Market mk = market_new(1, 2, 3);
    wm_place(&mk.w[0], 0, 0, WM_SELL, item, WM_MAX_PRICE, WM_MAX_QTY);
    wm_place(&mk.w[0], 1, 0, WM_BUY, item, WM_MAX_PRICE, WM_MAX_QTY);
    wm_world_done(mk.m, 1);
    uint64_t tax = 0;
    for (uint32_t i = 0; i < mk.w[0].n_in; i++) tax += mk.w[0].inbox[i].tax;
    wm_world_apply_inbox(&mk.w[0]);
    CHECK("max escrow fits", wm_buy_escrow(WM_MAX_PRICE, WM_MAX_QTY) == (uint64_t)WM_MAX_PRICE * WM_MAX_QTY);
    CHECK("the largest buy limit at max price pays the seller gross minus capped tax",
        wm_slot(&mk.w[0], 0, 0)->collect_coins == ((uint64_t)WM_MAX_PRICE - 5000000ull) * n);
    CHECK("the fills report the full capped tax", tax == 5000000ull * n);
    market_free(&mk);
}

/* Random order streams. Every decision is a hash of (seed, tick, world, agent), so it does not depend on the finish order. */

#define N_TRADED 6
#define WORLDS 6
#define AGENTS 8
#define START_COINS 50000000ull
#define START_ITEMS 2000ull

typedef struct {
    uint64_t coins[WORLDS][AGENTS];
    uint64_t items[WORLDS][AGENTS][N_TRADED];
} Wallets;

static uint16_t g_traded[N_TRADED];

static int traded_index(uint16_t item) {
    for (int i = 0; i < N_TRADED; i++)
        if (g_traded[i] == item) return i;
    abort();
}

static void take(Wallets* wl, uint32_t w, uint32_t a, WmCollected c) {
    wl->coins[w][a] += c.coins;
    wl->items[w][a][traded_index(c.item)] += c.items;
}

static void agent_act(Market* mk, Wallets* wl, uint32_t w, uint32_t a, uint32_t tick, uint64_t seed) {
    WmWorld* world = &mk->w[w];
    uint64_t r = wm_mix(seed ^ wm_mix(((uint64_t)tick << 24) ^ (w << 8) ^ a));
    uint32_t pick = (uint32_t)(r & 0xFF);
    uint32_t slot = (uint32_t)((r >> 8) % WM_SLOTS);
    WmSlot* s = wm_slot(world, a, slot);
    if (pick < 6) {
        for (uint32_t k = 0; k < WM_SLOTS; k++) {
            WmSlot* x = wm_slot(world, a, k);
            if (x->state == WM_SLOT_EMPTY) continue;
            if (x->done < x->qty) wm_abort(world, a, k);
            take(wl, w, a, wm_collect(world, a, k));
        }
        wm_reset_limits(world, a);
        return;
    }
    if (s->state != WM_SLOT_EMPTY) {
        if (pick < 60 && s->done < s->qty) wm_abort(world, a, slot);
        if (pick < 160) take(wl, w, a, wm_collect(world, a, slot));
        return;
    }
    if (pick < 120) return;
    int t = (int)((r >> 16) % N_TRADED);
    uint16_t item = g_traded[t];
    uint32_t price = 1 + (uint32_t)((r >> 24) % 1500);
    uint32_t qty = 1 + (uint32_t)((r >> 40) % 300);
    if (pick & 1) {
        if (!wm_buy_admissible(mk->m, world, a, item, tick) || wm_buy_escrow(price, qty) > wl->coins[w][a]) return;
        wl->coins[w][a] -= wm_buy_escrow(price, qty);
        wm_place(world, a, slot, WM_BUY, item, price, qty);
    } else {
        if (wl->items[w][a][t] < qty) return;
        wl->items[w][a][t] -= qty;
        wm_place(world, a, slot, WM_SELL, item, price, qty);
    }
}

static void world_step(Market* mk, Wallets* wl, uint32_t w, uint32_t tick, uint64_t seed) {
    wm_world_apply_inbox(&mk->w[w]);
    for (uint32_t a = 0; a < AGENTS; a++) agent_act(mk, wl, w, a, tick, seed);
    wm_world_done(mk->m, tick);
}

static int g_conservation_fail;

static void check_conservation(const Market* mk, const Wallets* wl, uint64_t tax) {
    const WorldMarket* m = mk->m;
    uint64_t coins = 0, items[N_TRADED] = {0};
    int book_broken = 0;
    for (uint32_t w = 0; w < WORLDS; w++)
        for (uint32_t a = 0; a < AGENTS; a++) {
            coins += wl->coins[w][a];
            for (int t = 0; t < N_TRADED; t++) items[t] += wl->items[w][a][t];
            for (uint32_t k = 0; k < WM_SLOTS; k++) {
                const WmSlot* s = &mk->w[w].slots[a * WM_SLOTS + k];
                const WmOffer* offer = &m->pool[wm_gslot(m, w, a, k)];
                uint32_t open = s->qty - s->done;
                book_broken += offer->remaining != open || (open && offer->serial != s->serial);
                if (s->state == WM_SLOT_EMPTY) continue;
                int t = traded_index(s->item);
                coins += s->collect_coins;
                items[t] += s->collect_items;
                if (s->state == WM_SLOT_BUY) coins += wm_buy_escrow(s->price, open);
                else items[t] += open;
            }
        }
    int bad = coins + tax != START_COINS * WORLDS * AGENTS || book_broken;
    for (int t = 0; t < N_TRADED; t++) bad |= items[t] != START_ITEMS * WORLDS * AGENTS;
    g_conservation_fail += bad;
}

static uint64_t state_hash(const Market* mk, const Wallets* wl) {
    const WorldMarket* m = mk->m;
    uint64_t h = 0;
#define MIX(x) h = wm_mix(h ^ (uint64_t)(x))
    for (uint32_t i = 0; i < WM_ITEM_COUNT * 2; i++)
        for (uint32_t o = m->head[i]; o != WM_NIL; o = m->pool[o].next) MIX(i), MIX(m->pool[o].price), MIX(m->pool[o].remaining), MIX(o);
    for (uint32_t i = 0; i < WORLDS * AGENTS * WM_LIMIT_ENTRIES; i++) MIX(m->limits[i].item), MIX(m->limits[i].bought), MIX(m->limits[i].start);
    for (int t = 0; t < N_TRADED; t++) MIX(m->flow[g_traded[t]].last_price);
    for (uint32_t w = 0; w < WORLDS; w++) {
        for (uint32_t i = 0; i < AGENTS * WM_SLOTS; i++) {
            const WmSlot* s = &mk->w[w].slots[i];
            MIX(s->state), MIX(s->done), MIX(s->qty), MIX(s->collect_coins), MIX(s->collect_items), MIX(s->serial);
        }
        for (uint32_t i = 0; i < mk->w[w].n_in; i++) MIX(mk->w[w].inbox[i].units), MIX(mk->w[w].inbox[i].coins), MIX(mk->w[w].inbox[i].slot);
        for (uint32_t a = 0; a < AGENTS; a++) {
            MIX(wl->coins[w][a]);
            for (int t = 0; t < N_TRADED; t++) MIX(wl->items[w][a][t]);
        }
    }
#undef MIX
    return h;
}

typedef enum { ORDER_FORWARD, ORDER_REVERSE, ORDER_SHUFFLED } FinishOrder;

static uint64_t run_stream(FinishOrder order, uint32_t ticks, uint64_t seed, int check, double* ns_per_op, uint64_t* ops) {
    Market mk = market_new(WORLDS, AGENTS, 0xC0FFEE);
    Wallets* wl = calloc(1, sizeof(Wallets));
    for (uint32_t w = 0; w < WORLDS; w++)
        for (uint32_t a = 0; a < AGENTS; a++) {
            wl->coins[w][a] = START_COINS;
            for (int t = 0; t < N_TRADED; t++) wl->items[w][a][t] = START_ITEMS;
        }
    uint32_t perm[WORLDS];
    double clear_ns = 0;
    uint64_t n_ops = 0, tax = 0;
    for (uint32_t tick = 1; tick <= ticks; tick++) {
        for (uint32_t i = 0; i < WORLDS; i++) perm[i] = order == ORDER_REVERSE ? WORLDS - 1 - i : i;
        if (order == ORDER_SHUFFLED)
            for (uint32_t i = WORLDS - 1; i > 0; i--) {
                uint32_t j = (uint32_t)(wm_mix(tick * 7919ull + i) % (i + 1)), x = perm[i];
                perm[i] = perm[j], perm[j] = x;
            }
        for (uint32_t i = 0; i < WORLDS; i++) {
            uint32_t w = perm[i];
            wm_world_apply_inbox(&mk.w[w]);
            for (uint32_t a = 0; a < AGENTS; a++) agent_act(&mk, wl, w, a, tick, seed);
            if (i + 1 < WORLDS) {
                wm_world_done(mk.m, tick);
                continue;
            }
            for (uint32_t k = 0; k < WORLDS; k++) n_ops += mk.w[k].n_out;
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            int cleared = wm_world_done(mk.m, tick);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            assert(cleared);
            clear_ns += (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);
        }
        if (check) {
            for (uint32_t w = 0; w < WORLDS; w++) {
                for (uint32_t i = 0; i < mk.w[w].n_in; i++) tax += mk.w[w].inbox[i].tax;
                wm_world_apply_inbox(&mk.w[w]);
            }
            check_conservation(&mk, wl, tax);
        }
    }
    for (uint32_t w = 0; w < WORLDS; w++) wm_world_apply_inbox(&mk.w[w]);
    if (ns_per_op) *ns_per_op = clear_ns / (double)(n_ops ? n_ops : 1);
    if (ops) *ops = n_ops;
    uint64_t h = state_hash(&mk, wl);
    free(wl);
    market_free(&mk);
    return h;
}

typedef struct {
    Market* mk;
    Wallets* wl;
    pthread_barrier_t* barrier;
    uint32_t thread, threads, ticks;
    uint64_t seed;
} ThreadArgs;

static void* thread_main(void* p) {
    ThreadArgs* t = (ThreadArgs*)p;
    for (uint32_t tick = 1; tick <= t->ticks; tick++) {
        for (uint32_t w = t->thread; w < WORLDS; w += t->threads) world_step(t->mk, t->wl, w, tick, t->seed);
        pthread_barrier_wait(t->barrier);
    }
    return NULL;
}

static uint64_t run_threads(uint32_t threads, uint32_t ticks, uint64_t seed) {
    Market mk = market_new(WORLDS, AGENTS, 0xC0FFEE);
    Wallets* wl = calloc(1, sizeof(Wallets));
    for (uint32_t w = 0; w < WORLDS; w++)
        for (uint32_t a = 0; a < AGENTS; a++) {
            wl->coins[w][a] = START_COINS;
            for (int t = 0; t < N_TRADED; t++) wl->items[w][a][t] = START_ITEMS;
        }
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, threads);
    pthread_t tid[8];
    ThreadArgs args[8];
    for (uint32_t i = 0; i < threads; i++) {
        args[i] = (ThreadArgs){&mk, wl, &barrier, i, threads, ticks, seed};
        pthread_create(&tid[i], NULL, thread_main, &args[i]);
    }
    for (uint32_t i = 0; i < threads; i++) pthread_join(tid[i], NULL);
    pthread_barrier_destroy(&barrier);
    for (uint32_t w = 0; w < WORLDS; w++) wm_world_apply_inbox(&mk.w[w]);
    uint64_t h = state_hash(&mk, wl);
    free(wl);
    market_free(&mk);
    return h;
}

static void test_streams(void) {
    printf("random order streams\n");
    g_traded[0] = item_named("mcannonball");
    g_traded[1] = item_named("lobster");
    g_traded[2] = item_where(WM_ITEM_NO_ASK | WM_ITEM_NO_BID, WM_ITEM_TAX_EXEMPT, 2);
    g_traded[3] = item_where(WM_ITEM_LIMIT_UNKNOWN, WM_ITEM_NO_BID, 0);
    g_traded[4] = item_named("iron_ore");
    g_traded[5] = item_named("naturerune");
    const uint32_t ticks = 3000;
    double ns;
    uint64_t ops;
    for (uint64_t seed = 1; seed <= 4; seed++) {
        g_conservation_fail = 0;
        uint64_t forward = run_stream(ORDER_FORWARD, ticks, seed, 1, &ns, &ops);
        ASSERT_INT_EQ("items and coins including tax conserved every tick", g_conservation_fail, 0);
        uint64_t reverse = run_stream(ORDER_REVERSE, ticks, seed, 0, NULL, NULL);
        uint64_t shuffled = run_stream(ORDER_SHUFFLED, ticks, seed, 0, NULL, NULL);
        CHECK("same state for forward, reverse and shuffled world finish order", forward == reverse && forward == shuffled);
        CHECK("same state with 3 threads racing to the last-arriver clear", run_threads(3, ticks, seed) == forward);
        CHECK("seed changes the outcome", seed == 1 || forward != run_stream(ORDER_FORWARD, ticks, seed - 1, 0, NULL, NULL));
        if (seed == 1) printf("  clear: %.0f ns per submitted op (%llu ops, %u worlds x %u agents, shared contended box)\n", ns,
            (unsigned long long)ops, WORLDS, AGENTS);
    }
}

static void bench_idle(void) {
    Market mk = market_new(64, 32, 5);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t tick = 1; tick <= 20000; tick++)
        for (uint32_t w = 0; w < 64; w++) {
            wm_world_apply_inbox(&mk.w[w]);
            wm_world_done(mk.m, tick);
        }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);
    printf("  idle market: %.1f ns per world-tick, %.2f ns per agent-step (64 worlds x 32 agents, shared contended box)\n", ns / (20000.0 * 64),
        ns / (20000.0 * 64 * 32));
    market_free(&mk);
}

int main(void) {
    bench_idle();
    test_tax();
    test_table();
    test_no_counterparty();
    test_matching();
    test_slot_reuse();
    test_limits();
    test_overflow();
    test_streams();
    printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_failed ? 1 : 0;
}
