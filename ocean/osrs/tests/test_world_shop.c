/* Shop pricing against the wiki's worked examples (Shop == Pricing ==, Module:Shop calculator debug block), the generated rows behind
 * those examples, lazy restock equal to the per-tick global-clock rule (rsmod ShopRestockProcess), copy-on-write release, general
 * store sold-in decay and capacity, and the buy-then-sell-back round trip over every generated line. */

#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/world/world_shop.h"

static uint16_t obj_named(const char* gameval) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (strcmp(osrs_obj_gameval_name((uint16_t)id), gameval) == 0) return (uint16_t)id;
    fprintf(stderr, "no obj %s\n", gameval);
    abort();
}

static uint16_t shop_named(const char* name) {
    for (uint16_t s = 0; s < WS_SHOP_COUNT; s++)
        if (strcmp(WS_SHOP_NAMES[s], name) == 0) return s;
    fprintf(stderr, "no shop %s\n", name);
    abort();
}

static uint64_t buy_total(uint32_t v, uint32_t mul, uint32_t delta, int32_t base, int32_t cur, int n) {
    uint64_t t = 0;
    for (int i = 0; i < n; i++, cur--) t += ws_price_player_buys(v, mul, delta, base, cur);
    return t;
}

static uint64_t sell_total(uint32_t v, uint32_t mul, uint32_t delta, int32_t base, int32_t cur, int n) {
    uint64_t t = 0;
    for (int i = 0; i < n; i++, cur++) t += ws_price_player_sells(v, mul, delta, base, cur);
    return t;
}

static void test_wiki_examples(void) {
    printf("wiki pricing examples\n");
    CHECK("steel axe at Bob, default stock 3: buy 200", ws_price_player_buys(200, 10000, 200, 3, 3) == 200);
    CHECK("steel axe at Bob, stock 4: buy 196", ws_price_player_buys(200, 10000, 200, 3, 4) == 196);
    CHECK("steel axe to Bob at stock 3: sell 120", ws_price_player_sells(200, 6000, 200, 3, 3) == 120);
    CHECK("steel axe to Bob at stock 4: sell 116", ws_price_player_sells(200, 6000, 200, 3, 4) == 116);
    CHECK("steel axe to a general store with none in stock: 80", ws_price_player_sells(200, 4000, 300, 0, 0) == 80);
    CHECK("module debug: buy 50 at 601/600, 1% delta: 4920", buy_total(80, 10000, 100, 600, 601, 50) == 4920);
    CHECK("module debug: buy 1 at 5/10, 3% delta: 57", buy_total(50, 10000, 300, 10, 5, 1) == 57);
    CHECK("module debug: sell 50 at 600/600, 100%: 3000", sell_total(80, 10000, 100, 600, 600, 50) == 3000);
    CHECK("module debug: sell 50 at 600/600, 55%: 1210", sell_total(80, 5500, 100, 600, 600, 50) == 1210);
    CHECK("module debug: sell 1 at 300 over 0, 60%, 2%: 6 (10% floor)", sell_total(60, 6000, 200, 0, 300, 1) == 6);
    CHECK("buy price never below 1", ws_price_player_buys(1, 10000, 300, 0, 500) == 1);

    uint16_t bob = shop_named("Bob's Brilliant Axes."), axe = obj_named("steel_axe");
    uint16_t row = ws_row_of(bob, axe);
    CHECK("generated Bob row carries the wiki example", row != WS_NIL && WS_ROWS[row].value == 200 && WS_ROWS[row].stock == 3 &&
        WS_ROWS[row].sell_mul == 10000 && WS_ROWS[row].buy_mul == 6000 && WS_ROWS[row].delta == 200);
    uint16_t lumby = shop_named("Lumbridge General Store");
    CHECK("Lumbridge General Store is a general store at 130%/40%/3% (economy spec 1.3)", (WS_SHOPS[lumby].flags & WS_SHOP_GENERAL) &&
        WS_SHOPS[lumby].sell_mul == 13000 && WS_SHOPS[lumby].buy_mul == 4000 && WS_SHOPS[lumby].delta == 300);
    uint16_t pot = ws_row_of(lumby, obj_named("pot_empty"));
    CHECK("Lumbridge pot: stock 5, restock 10 ticks", pot != WS_NIL && WS_ROWS[pot].stock == 5 && WS_ROWS[pot].restock_ticks == 10);
    uint16_t chest = shop_named("Culinaromancer's Chest");
    uint16_t barrows = ws_row_of(chest, obj_named("hundred_gauntlets_level_10"));
    CHECK("Culinaromancer's Chest sells the RFD barrows gloves at the wiki 130000, not the LMS obj",
        barrows != WS_NIL && ws_price_player_buys(WS_ROWS[barrows].value, WS_ROWS[barrows].sell_mul, WS_ROWS[barrows].delta, WS_ROWS[barrows].stock,
            WS_ROWS[barrows].stock) == 130000 && ws_row_of(chest, obj_named("br_hundred_gauntlets_level_10")) == WS_NIL);
}

static int32_t eager_step(int32_t count, int32_t target, uint32_t period, uint32_t tick) {
    if (tick % period != 0 || count == target) return count;
    return count < target ? count + 1 : count - 1;
}

static void test_restock(void) {
    printf("restock\n");
    WsWorld w;
    ws_world_init(&w, 64);
    uint16_t lumby = shop_named("Lumbridge General Store"), pot = obj_named("pot_empty");
    WsDeal d = ws_buy(&w, lumby, pot, 5, 1000, 1003);
    CHECK("buy the whole pot stock", d.units == 5 && d.coins == 5);
    WsDeal none = ws_buy(&w, lumby, pot, 1, 1000, 1004);
    CHECK("empty stock sells nothing", none.units == 0);
    WsView v[64];
    uint32_t n = ws_view(&w, lumby, 1029, v, 64);
    int32_t count = -1;
    for (uint32_t i = 0; i < n; i++)
        if (v[i].obj == pot) count = v[i].count;
    ASSERT_INT_EQ("two restock ticks (1010, 1020) by 1029", count, 2);
    ws_view(&w, lumby, 1050, v, 64);
    CHECK("back at default frees the copy-on-write line", w.head[lumby] == WS_NIL);

    uint16_t junk = obj_named("bronze_dagger");
    CHECK("general store takes any tradeable", ws_accepts(&w, lumby, junk, 2000));
    WsDeal sold = ws_sell(&w, lumby, junk, 3, 2000);
    CHECK("sold-in items pay the 40% then decaying price", sold.units == 3 && sold.coins == sell_total((uint32_t)osrs_obj_value(junk), 4000, 300, 0, 0, 3));
    n = ws_view(&w, lumby, 2099, v, 64);
    CHECK("sold-in item is shown", v[n - 1].obj == junk && v[n - 1].count == 3);
    n = ws_view(&w, lumby, 2100, v, 64);
    CHECK("sold-in item decays 1 per 100 ticks", v[n - 1].obj == junk && v[n - 1].count == 2);
    ws_view(&w, lumby, 2300, v, 64);
    CHECK("sold-in item gone after decay", w.head[lumby] == WS_NIL);
    uint16_t bob = shop_named("Bob's Brilliant Axes.");
    CHECK("specialty shop refuses items it does not stock", !ws_accepts(&w, bob, obj_named("pot_empty"), 2300));

    int mismatches = 0;
    uint64_t rng = 12345;
    for (int trial = 0; trial < 200; trial++) {
        ws_world_reset(&w);
        uint16_t shop = (uint16_t)((rng = rng * 6364136223846793005ULL + 1442695040888963407ULL) >> 33) % WS_SHOP_COUNT;
        const WsShop* s = &WS_SHOPS[shop];
        uint16_t r = (uint16_t)(s->first_row + (uint32_t)(rng >> 40) % s->n_rows);
        const WsStockRow* row = &WS_ROWS[r];
        if (row->flags & WS_ROW_INFINITE) continue;
        int32_t eager = row->stock;
        uint32_t tick = 5000 + (uint32_t)(rng >> 50);
        for (int step = 0; step < 4000; step++, tick++) {
            eager = eager_step(eager, row->stock, row->restock_ticks, tick);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            uint32_t op = (uint32_t)(rng >> 58);
            if (op == 0 && eager > 0) {
                WsDeal b = ws_buy(&w, shop, row->obj, 1 + (uint32_t)(rng >> 40) % 5, UINT64_MAX, tick);
                eager -= (int32_t)b.units;
            } else if (op == 1 && !(row->flags & WS_ROW_NO_BUY)) {
                WsDeal x = ws_sell(&w, shop, row->obj, 1 + (uint32_t)(rng >> 40) % 5, tick);
                eager += (int32_t)x.units;
            } else if (op == 2) {
                n = ws_view(&w, shop, tick, v, 64);
                for (uint32_t i = 0; i < n; i++)
                    if (v[i].obj == row->obj && v[i].count != eager && mismatches++ < 5)
                        printf("  restock mismatch: shop %u row %u stock %d period %u tick %u lazy %d eager %d\n", shop, r, row->stock,
                            row->restock_ticks, tick, v[i].count, eager);
            }
        }
    }
    ASSERT_INT_EQ("lazy closed-form restock equals the per-tick global clock", mismatches, 0);
    ws_world_free(&w);
}

static void test_graceful_hood(void) {
    WsWorld w;
    ws_world_init(&w, 1);
    uint16_t shop = shop_named("Grace's Graceful Clothing"), hood = obj_named("graceful_hood");
    uint16_t row = ws_row_of(shop, hood);
    WsDeal d = ws_buy(&w, shop, hood, 5, 69, 10);
    CHECK("69 marks of grace buy one inventory hood for 35",
        ws_shop_currency(shop) == obj_named("grace") && d.units == 1 && d.coins == 35);
    CHECK("Grace replaces the purchased hood on the next tick", row != WS_NIL &&
        ws_row_count_at(&w, shop, &WS_ROWS[row], 10) == 99 && ws_row_count_at(&w, shop, &WS_ROWS[row], 11) == 100);
    ws_world_free(&w);
}

static void test_round_trip(void) {
    printf("shop round trip\n");
    int raw = 0, printers = 0;
    for (uint32_t r = 0; r < WS_ROW_COUNT; r++) {
        const WsStockRow* row = &WS_ROWS[r];
        if (row->flags & (WS_ROW_INFINITE | WS_ROW_NO_BUY)) continue;
        int raw_hit = 0, hit = 0;
        for (int32_t c = 1; c <= row->stock + 60; c++) {
            uint32_t back = ws_price_player_sells(row->value, row->buy_mul, row->delta, row->stock, c - 1);
            uint32_t formula = (row->flags & WS_ROW_FIXED_PRICE) ? row->fixed_price :
                ws_price_player_buys(row->value, row->sell_mul, row->delta, row->stock, c);
            raw_hit |= back > formula;
            hit |= back > ws_row_buy_price(row, c);
        }
        if (raw_hit && raw < 6)
            printf("  raw wiki formula profits on a round trip: %s (mul %u/%u delta %u)\n", osrs_obj_gameval_name(row->obj), row->sell_mul,
                row->buy_mul, row->delta);
        raw += raw_hit;
        printers += hit;
    }
    int extras = 0;
    for (uint16_t s = 0; s < WS_SHOP_COUNT; s++) {
        if (!(WS_SHOPS[s].flags & WS_SHOP_GENERAL)) continue;
        for (int32_t c = 1; c <= 60; c++)
            extras += ws_price_player_sells(1000, WS_SHOPS[s].buy_mul, WS_SHOPS[s].delta, 0, c - 1) > ws_extra_buy_price(&WS_SHOPS[s], 1000, c);
    }
    printf("  %d of %d finite lines profit on a buy-then-sell-back under the raw wiki formula\n", raw, WS_ROW_COUNT);
    ASSERT_INT_EQ("no shop line prints coins on a buy-then-sell-back", printers, 0);
    ASSERT_INT_EQ("no general store prints coins on sold-in items", extras, 0);
}

int main(void) {
    test_wiki_examples();
    test_restock();
    test_graceful_hood();
    test_round_trip();
    printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_failed ? 1 : 0;
}
