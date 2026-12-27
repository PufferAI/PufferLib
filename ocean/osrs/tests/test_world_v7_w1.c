/* Regression tests for v7 Worker 1:
   - Make-X 16-bit count clamp (wsk_makeable > 65535 with WE_AMT_100K does not abort)
   - Make-X modal does not open when a->c.in_n > 0 (same-tick combat hit queued)
   - ws_price_player_buys linear overstock formula (no cliff at base+1, respects floor)
   - wm_liquidation_table caps stocked GP shop items at base and base+1
   - world_account_login initializes a->c.aggr_npc to WORLD_NONE32
   - Direct sequential wm_clear matches wm_world_done and leaves m->arrived == 0 */
#include "world_env_fixture.h"

static int fails, checks;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        checks++;                                               \
        if (!(cond)) {                                          \
            fails++;                                            \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                       \
            fputc('\n', stderr);                                \
        }                                                       \
    } while (0)

static uint16_t find_obj(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("test_world_v7_w1: missing obj");
    return OSRS_OBJ_NONE;
}

static void test_makex_16bit_clamp(void) {
    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    World* w = v.envs[0].world;
    WorldAgent* a = &w->agents[0];
    osrs_obj_inv_clear(&a->inv);

    /* Find any stackable held production row so wsk_makeable can exceed 65535. */
    int pick = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_PRODUCE || row->facility_mask != 0 || row->in_count < 1) continue;
        int ok = 1;
        for (int i = 0; i < row->in_count; i++) {
            uint16_t obj = SKILL_IO[row->io_first + i].obj;
            if (!osrs_obj_has(obj, OSRS_OBJ_STACKABLE) || SKILL_IO[row->io_first + i].qty_min == 0) ok = 0;
        }
        if (ok) {
            pick = r;
            break;
        }
    }
    CHECK(pick >= 0, "found stackable held SKILL_ROW_PRODUCE");
    if (pick >= 0) {
        const SkillRow* row = &SKILL_ROWS[pick];
        world_skill_set_level(&a->p, (OsrsSkill)row->skill, 99);
        for (int i = 0; i < row->in_count; i++) {
            const SkillIo* io = &SKILL_IO[row->io_first + i];
            osrs_obj_inv_add(&a->inv, io->obj, io->qty_min * 70000u);
        }
        uint32_t cover = wsk_makeable(w, 0, row);
        CHECK(cover >= 70000u, "wsk_makeable=%u >= 70000", cover);
        wsk_job_start(w, 0, pick, 100000u, &WORLD_NO_TARGET, 1, 0);
        CHECK(a->queue_n == 1, "weak job queued after 16-bit clamp (queue_n=%d)", a->queue_n);
        if (a->queue_n == 1) {
            uint32_t queued_count = (uint32_t)a->cold->queue[0].arg >> 16;
            CHECK(queued_count == 0xFFFFu, "queued count clamped to 65535 (got %u)", queued_count);
        }
    }
    wenv_free(&v);
}

static void test_makex_blocked_under_combat_hit(void) {
    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    World* w = v.envs[0].world;
    WorldAgent* a = &w->agents[0];
    osrs_obj_inv_clear(&a->inv);
    uint16_t knife = find_obj("knife");
    uint16_t logs = find_obj("logs");
    osrs_obj_inv_add(&a->inv, knife, 1);
    osrs_obj_inv_add(&a->inv, logs, 5);

    /* Queue an incoming combat hit, then try to open Make-X via knife on logs. */
    world_npc_hit_in(a, 0, w->tick + 1, 1, ATTACK_STYLE_MELEE, 0);
    uint32_t opens_before = w->tally[0].opens[WORLD_MODAL_MAKE];
    WorldTarget use = {.handle = 0, .type = knife, .kind = WORLD_TARGET_HELD, .op = WORLD_OP_USE, .use_obj = logs, .use_slot = 1};
    wsk_held(w, 0, &use);
    CHECK(a->modal == WORLD_MODAL_NONE, "WORLD_MODAL_MAKE not opened while in_n > 0 (modal=%d)", a->modal);
    CHECK(w->tally[0].opens[WORLD_MODAL_MAKE] == opens_before, "opens[WORLD_MODAL_MAKE] not incremented under in_n > 0");
    CHECK(w->skill->agents[0].menu_n == 0, "menu_n cleared when blocked by in_n > 0");

    /* Without incoming hit, Make-X opens normally. */
    a->c.in_n = 0;
    wsk_held(w, 0, &use);
    CHECK(a->modal == WORLD_MODAL_MAKE, "WORLD_MODAL_MAKE opens normally when in_n == 0 (modal=%d)", a->modal);
    CHECK(w->tally[0].opens[WORLD_MODAL_MAKE] == opens_before + 1, "opens[WORLD_MODAL_MAKE] incremented when in_n == 0");
    wenv_free(&v);
}

static void test_shop_overstock_and_liquidation(void) {
    /* General store (130% sell, 3% delta): smooth linear drop at base+1, no cliff, respects floor. */
    CHECK(ws_price_player_buys(200, 13000, 300, 0, 0) == 260, "general store base=0: 260");
    CHECK(ws_price_player_buys(200, 13000, 300, 0, 1) == 254, "general store base+1=1: 254 (linear, no cliff)");
    CHECK(ws_price_player_buys(1000, 13000, 300, 0, 50) == 300, "general store deeply overstocked respects 30%% lower floor (not 1)");
    CHECK(ws_price_player_buys(1000, 10000, 300, 0, 50) == 100, "100%% shop deeply overstocked respects 10%% lowerer floor (not 1)");
    CHECK(ws_price_player_buys(1, 10000, 300, 0, 500) == 1, "1 gp item buy price floor is 1");

    int distinct_currency_value = 0;
    for (uint16_t s = 0; s < WS_SHOP_COUNT; s++) {
        const WsShop* shop = &WS_SHOPS[s];
        uint16_t currency = ws_shop_currency(s);
        for (uint32_t i = shop->first_row; i < shop->first_row + shop->n_rows; i++) {
            const WsStockRow* r = &WS_ROWS[i];
            uint32_t b0 = ws_row_buy_price(r, r->stock);
            uint32_t b1 = ws_row_buy_price(r, r->stock + 1);
            CHECK(b0 <= 10 || (uint64_t)b1 * 100 >= (uint64_t)b0 * 85,
                  "shop %u row %u currency %u: >15%% cliff at base+1 (%u -> %u)", s, i, currency, b0, b1);
            if (r->stock <= 0 && !(r->flags & WS_ROW_INFINITE)) continue;
            if (currency != WS_OBJ_COINS) {
                /* A price in tokens must not cap the item's GP value. */
                if (wm_liquidation_value(r->obj) > b0) distinct_currency_value = 1;
                continue;
            }
            uint16_t forms[] = {r->obj, osrs_obj_cert_link(r->obj)};
            for (int j = 0; j < 2; j++) {
                if (forms[j] == OSRS_OBJ_NONE) continue;
                uint32_t liq = wm_liquidation_value(forms[j]);
                CHECK(liq <= b0, "shop %u row %u obj %u: liquidation %u GP > base %u GP", s, i, forms[j], liq, b0);
                if (!(r->flags & (WS_ROW_INFINITE | WS_ROW_NO_BUY)))
                    CHECK(liq <= b1, "shop %u row %u obj %u: liquidation %u GP > base+1 %u GP", s, i, forms[j], liq, b1);
            }
        }
    }
    CHECK(distinct_currency_value, "stocked non-GP items retain GP values above their numeric token prices");
}

static void test_aggr_npc_init(void) {
    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    World* w = v.envs[0].world;
    CHECK(w->agents[0].c.aggr_npc == WORLD_NONE32, "fresh spawn aggr_npc == WORLD_NONE32 (got %u)", w->agents[0].c.aggr_npc);
    w->agents[0].c.aggr_npc = 0;
    WorldAccount acct = world_account_fresh();
    WorldBank bank;
    wb_clear(&bank);
    world_account_login(w, 0, &acct, &bank);
    CHECK(w->agents[0].c.aggr_npc == WORLD_NONE32, "re-login aggr_npc == WORLD_NONE32 (got %u)", w->agents[0].c.aggr_npc);
    wenv_free(&v);
}

static void test_wm_clear_post_loop(void) {
    uint16_t item = wm_item_of_obj(find_obj("logs"));
    CHECK(item != WM_NO_ITEM, "logs is a GE item");
    WorldMarket* m1 = wm_market_create(2, 1, 99);
    WorldMarket* m2 = wm_market_create(2, 1, 99);
    WmWorld w1[2], w2[2];
    for (uint32_t i = 0; i < 2; i++) {
        wm_world_init(&w1[i], m1, i);
        wm_world_init(&w2[i], m2, i);
    }
    wm_place(&w1[0], 0, 0, WM_BUY, item, 100, 10);
    wm_place(&w1[1], 0, 0, WM_SELL, item, 95, 10);
    wm_place(&w2[0], 0, 0, WM_BUY, item, 100, 10);
    wm_place(&w2[1], 0, 0, WM_SELL, item, 95, 10);

    /* m1 uses wm_world_done; m2 skips wm_world_done and calls wm_clear directly after loop. */
    CHECK(wm_world_done(m1, 1) == 0, "first world does not clear");
    CHECK(wm_world_done(m1, 1) == 1, "last world clears");
    wm_clear(m2, 1);
    CHECK(m2->arrived == 0, "m2->arrived remains 0 after direct wm_clear");
    CHECK(m1->epoch == m2->epoch, "epoch matches");
    for (uint32_t i = 0; i < 2; i++) {
        wm_world_apply_inbox(&w1[i]);
        wm_world_apply_inbox(&w2[i]);
        const WmSlot* s1 = wm_slot(&w1[i], 0, 0);
        const WmSlot* s2 = wm_slot(&w2[i], 0, 0);
        CHECK(memcmp(s1, s2, sizeof(WmSlot)) == 0 && s1->done == 10 && w1[i].n_out == 0 && w2[i].n_out == 0,
              "world %u GE clear matches between wm_world_done and direct wm_clear", i);
        wm_world_free(&w1[i]);
        wm_world_free(&w2[i]);
    }
    wm_market_free(m1);
    wm_market_free(m2);
}

int main(void) {
    test_makex_16bit_clamp();
    test_makex_blocked_under_combat_hit();
    test_shop_overstock_and_liquidation();
    test_aggr_npc_init();
    test_wm_clear_post_loop();
    printf("test_world_v7_w1: %d checks, %d fails\n", checks, fails);
    return fails != 0;
}
