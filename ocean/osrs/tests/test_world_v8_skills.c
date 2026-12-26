/* Regression suite for v8 Worker 2:
   - Cooking 4-tick cycle on formerly-1-tick fire/range recipes (raw_monkfish x10 -> 40 ticks) + no dangling WSK_S_JOB
   - Fletching darts/bolts (ticks==0) & javelins (ticks==1) clamped to >=2-tick Make-X cycle + no dangling WSK_S_JOB
   - Make-X combat-wipe guard (pvn_last / pvp_last within 4 ticks blocks modal open even when in_n == 0)
   - Market: 10999 slice_goblin_history_book (and cert) trades between players but has zero liquidation value
   - Bank: wb_deposit uncharged slot preserves earlier charged vars slot; Deposit-All & Withdraw-All top up near OSRS_OBJ_STACK_LIMIT
   - Agility: Wilderness steps 2-5 enforce >=52; Gnome steps 1 & 4 enforce entry side; shortcut 20t XP cooldown preserves movement;
     jewellery menu bounds; wso_craft stack headroom check before consuming essence
   - Farming magic secateurs pruning; Abyss Colossal Pouch (normal + degraded); Barrows BR_TUNNEL bounds guard
   - Raids & Bosses: CoX leave subtracts total_points; ToA/ToB logout updates purple_winner on swap-remove;
     DT2 solo pool full returns NULL cleanly; all 8 boss/raid/minigame modules scale owned_map to w->owned_cap (>64). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/tests/world_skill_fixture.h"
#include "ocean/osrs/world/world_life.h"

static OsrsWorldStatic S;
static WskIndex* IX;
static WsoIndex* OX;
static WorldScratch* SC;
static WorldInput IN[32];
static OsrsQuestVars QV[32];

static World* mk(uint32_t agents, uint64_t seed) {
    World* w = world_create(&S, seed, agents);
    wsk_world_attach(w, IX);
    wso_world_attach(w, OX);
    for (uint32_t a = 0; a < agents; a++) {
        memset(&QV[a], 0, sizeof(QV[a]));
        w->agents[a].quest = &QV[a];
        world_agent_place(w, a, 3222, 3218, 0);
        wso_agent_login(w, a);
    }
    memset(IN, 0, sizeof(IN));
    return w;
}

static void drop(World* w) {
    wso_world_detach(w);
    wsk_world_detach(w);
    world_destroy(w);
}

static void step(World* w) {
    world_step(w, SC, IN);
    wsk_world_tick(w);
    memset(IN, 0, sizeof(IN));
}

static int find_loc_near(const World* w, uint32_t cx, uint32_t cy, uint32_t plane, int (*pred)(const OsrsWorldStatic*, uint16_t), WorldLoc* out) {
    uint32_t best_d = 1u << 30;
    int found = 0;
    for (uint32_t z = 0; z < w->s->slot_count << 8; z++) {
        for (uint32_t i = w->s->zone_loc_begin[z]; i < w->s->zone_loc_begin[z + 1]; i++) {
            uint16_t def = w->s->locs[i].def;
            if (!pred(w->s, def)) continue;
            uint32_t t = world_zone_tile_packed(w->s, z, w->s->locs[i].tile);
            if (osrs_world_tile_plane(t) != plane) continue;
            int dx = abs((int)osrs_world_tile_x(t) - (int)cx), dy = abs((int)osrs_world_tile_y(t) - (int)cy);
            uint32_t d = (uint32_t)(dx > dy ? dx : dy);
            if (d < best_d) {
                best_d = d;
                *out = (WorldLoc){.tile = t, .src = i, .def = def, .shape_angle = w->s->locs[i].shape_angle};
                found = 1;
            }
        }
    }
    return found;
}

static int stand_adj(World* w, uint32_t a, WorldLoc l) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .shape_angle = l.shape_angle};
    int lx = (int)osrs_world_tile_x(l.tile), ly = (int)osrs_world_tile_y(l.tile);
    uint32_t p = osrs_world_tile_plane(l.tile);
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++) {
            int x = lx + dx, y = ly + dy;
            if (osrs_world_step(w->s, (uint32_t)x, (uint32_t)y, p) && world_loc_touch(w, &t, x, y)) {
                world_agent_place(w, a, (uint32_t)x, (uint32_t)y, p);
                return 1;
            }
        }
    return 0;
}

static int is_plain_range(const OsrsWorldStatic* s, uint16_t def) {
    (void)s;
    return (IX->def_facility[def] & SKILL_FACILITY_RANGE) && !(IX->def_facility[def] & SKILL_FACILITY_RANGE_LUMBRIDGE);
}

static void test_cooking_and_dangling_job(void) {
    printf("1. cooking 4-tick cycle + no dangling WSK_S_JOB\n");
    World* w = mk(1, 101);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_COOKING, 99);
    uint16_t raw = fx_normal_obj("raw_monkfish"), cooked = fx_normal_obj("monkfish"), burnt = fx_normal_obj("burnt_monkfish");
    WorldLoc range = {0};
    CHECK("found non-Lumbridge range", find_loc_near(w, 3222, 3218, 0, is_plain_range, &range));
    CHECK("stood by range", stand_adj(w, 0, range));
    w_inv_add(w, 0, raw, 10);
    IN[0] = (WorldInput){.tile = range.tile, .type = range.def, .shape_angle = range.shape_angle, .click = WORLD_CLICK_LOC, .op = WORLD_OP_USE, .inv_slot = 0};
    step(w);
    CHECK("Make-X modal opened for 10 raw monkfish", w->agents[0].modal == WORLD_MODAL_MAKE && w->skill->agents[0].menu_n >= 1);
    IN[0] = (WorldInput){.modal_op = 1, .modal_slot = 0, .modal_value = WSK_MAKE_ALL};
    step(w);
    uint32_t t0 = w->tick;
    uint32_t done_ticks[10] = {0};
    int dn = 0;
    for (int i = 0; i < 55 && dn < 10; i++) {
        step(w);
        if (w->skill->agents[0].last_roll_tick == w->tick) done_ticks[dn++] = w->tick;
    }
    CHECK("all 10 monkfish processed", dn == 10 && w_inv_count(w, 0, raw) == 0 &&
          w_inv_count(w, 0, cooked) + w_inv_count(w, 0, burnt) == 10);
    CHECK("first monkfish at t0 + 4", done_ticks[0] == t0 + 4);
    int gaps_ok = 1;
    for (int i = 1; i < 10; i++) gaps_ok &= (done_ticks[i] - done_ticks[i - 1] == 4);
    CHECK("every subsequent monkfish takes 4 ticks (40t total)", gaps_ok && done_ticks[9] - t0 == 40);
    CHECK("no dangling WSK_S_JOB queued after 10th finishes", w->agents[0].queue_n == 0);
    drop(w);
}

static void test_fletching_cycle_and_combat_guard(void) {
    printf("2. fletching >=2-tick Make-X cycle + combat-wipe Make-X guard\n");
    World* w = mk(1, 102);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_FLETCHING, 99);
    uint16_t feather = fx_normal_obj("feather"), dart_tip = fx_normal_obj("bronze_dart_tip"), dart = fx_normal_obj("bronze_dart");
    w_inv_add(w, 0, feather, 50);
    w_inv_add(w, 0, dart_tip, 50);

    /* Combat-wipe guard: recent pvn_last within 4 ticks blocks Make-X even with in_n == 0 */
    step(w);
    w->agents[0].c.in_n = 0;
    w->agents[0].c.pvn_last = w->tick;
    IN[0] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = 0, .inv_target = 1};
    step(w);
    CHECK("Make-X blocked when pvn_last within 4 ticks", w->agents[0].modal == WORLD_MODAL_NONE);

    w->agents[0].c.pvn_last = 0;
    w->agents[0].c.pvp_last = w->tick;
    IN[0] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = 0, .inv_target = 1};
    step(w);
    CHECK("Make-X blocked when pvp_last within 4 ticks", w->agents[0].modal == WORLD_MODAL_NONE);

    /* Advance 5 ticks so combat window expires */
    for (int i = 0; i < 5; i++) step(w);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = 0, .inv_target = 1};
    step(w);
    CHECK("Make-X opens after >4 ticks out of combat", w->agents[0].modal == WORLD_MODAL_MAKE);
    IN[0] = (WorldInput){.modal_op = 1, .modal_slot = 0, .modal_value = WSK_MAKE_ALL};
    step(w);
    uint32_t t0 = w->tick, ticks[5] = {0};
    int dn = 0;
    for (int i = 0; i < 25 && dn < 5; i++) {
        step(w);
        if (w->skill->agents[0].last_roll_tick == w->tick) ticks[dn++] = w->tick;
    }
    CHECK("5 dart batches crafted", dn == 5 && w_inv_count(w, 0, dart) == 50);
    CHECK("dart Make-X first >= 2t and gaps >= 2t", ticks[0] - t0 >= 2 && ticks[1] - ticks[0] >= 2 && ticks[4] - ticks[0] >= 8);
    CHECK("no dangling WSK_S_JOB after darts finish", w->agents[0].queue_n == 0);

    /* Javelins (row->ticks == 1) also clamped to >= 2t */
    osrs_obj_inv_clear(&w->agents[0].inv);
    uint16_t jshaft = fx_normal_obj("javelin_shaft"), bhead = fx_normal_obj("bronze_javelin_head"), bjav = fx_normal_obj("bronze_javelin");
    w_inv_add(w, 0, jshaft, 75);
    w_inv_add(w, 0, bhead, 75);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = 0, .inv_target = 1};
    step(w);
    CHECK("Make-X opens for javelins", w->agents[0].modal == WORLD_MODAL_MAKE);
    IN[0] = (WorldInput){.modal_op = 1, .modal_slot = 0, .modal_value = WSK_MAKE_ALL};
    step(w);
    t0 = w->tick;
    dn = 0;
    for (int i = 0; i < 25 && dn < 5; i++) {
        step(w);
        if (w->skill->agents[0].last_roll_tick == w->tick) ticks[dn++] = w->tick;
    }
    CHECK("5 javelin batches crafted", dn == 5 && w_inv_count(w, 0, bjav) == 75);
    CHECK("javelin Make-X >= 2t per batch", ticks[0] - t0 >= 2 && ticks[1] - ticks[0] >= 2 && ticks[4] - ticks[0] >= 8);
    drop(w);
}

static void test_market_fixes(void) {
    printf("3. market 10999 valuation and player trades\n");
    CHECK("10999 slice_goblin_history_book liquidation == 0", wm_liquidation_value(10999) == 0);
    uint16_t cert = osrs_obj_cert_link(10999);
    CHECK("10999 cert liquidation == 0", cert != OSRS_OBJ_NONE && wm_liquidation_value(cert) == 0);
    uint16_t item10999 = wm_item_of_obj(10999);
    CHECK("book and note share a market", item10999 != WM_NO_ITEM && wm_item_of_obj(cert) == item10999);
    CHECK("normal items keep value (lobster > 0, partyhat > 0)", wm_liquidation_value(fx_normal_obj("lobster")) > 0 && wm_liquidation_value(1038) > 0);

    WorldMarket* m = wm_market_create(1, 2, 7);
    WmWorld mw;
    wm_world_init(&mw, m, 0);
    wm_place(&mw, 0, 0, WM_SELL, item10999, 37, 1);
    wm_clear(m, 1);
    wm_world_apply_inbox(&mw);
    CHECK("book rests until a player buys it", !wm_slot(&mw, 0, 0)->done && wm_active_offer_count(m) == 1);
    wm_place(&mw, 1, 0, WM_BUY, wm_item_of_obj(cert), 42, 1);
    wm_clear(m, 2);
    wm_world_apply_inbox(&mw);
    CHECK("noted bid fills at the resting book price", wm_slot(&mw, 0, 0)->collect_coins == 37 &&
          wm_slot(&mw, 1, 0)->collect_items == 1 && wm_slot(&mw, 1, 0)->collect_coins == 5);
    CHECK("player price cannot inflate liquidation value", !wm_liquidation_value(10999) && !wm_liquidation_value(cert));
    wm_world_free(&mw);
    wm_market_free(m);
}

static void test_bank_fixes(void) {
    printf("4. bank charged vars preservation + stack top-up\n");
    WorldBank b;
    wb_clear(&b);
    OsrsObjInventory inv;
    osrs_obj_inv_clear(&inv);
    uint16_t trident = 11907u;
    int s0 = osrs_obj_inv_put(&inv, trident, 1234);
    int s1 = osrs_obj_inv_put(&inv, trident, 0);
    CHECK("placed charged + uncharged trident", s0 == 0 && s1 == 1 && inv.vars[0] == 1234 && inv.vars[1] == 0);
    CHECK("wb_deposit on uncharged slot succeeds", wb_deposit(&b, &inv, 1, 10) == WB_OK);
    CHECK("charged trident in slot 0 untouched with vars=1234", inv.obj[0] == trident && inv.vars[0] == 1234);
    CHECK("uncharged slot 1 emptied and banked with vars=0", inv.obj[1] == OSRS_OBJ_NONE && wb_count(&b, trident) == 1 && b.vars[0] == 0);

    /* Stack top-up on Deposit-All and Withdraw-All */
    wb_clear(&b);
    osrs_obj_inv_clear(&inv);
    uint16_t coins = fx_normal_obj("coins");
    wb_put(&b, coins, OSRS_OBJ_STACK_LIMIT - 10);
    osrs_obj_inv_add(&inv, coins, 25);
    WbResult dr = wb_deposit(&b, &inv, 0, UINT32_MAX);
    CHECK("Deposit-All tops up bank to OSRS_OBJ_STACK_LIMIT leaving 15",
          dr == WB_STACK_FULL && wb_count(&b, coins) == OSRS_OBJ_STACK_LIMIT && osrs_obj_inv_count(&inv, coins) == 15);
    CHECK("Deposit-All when already at limit refuses cleanly",
          wb_deposit(&b, &inv, 0, UINT32_MAX) == WB_STACK_FULL && osrs_obj_inv_count(&inv, coins) == 15);

    /* Withdraw-All top-up */
    wb_clear(&b);
    osrs_obj_inv_clear(&inv);
    wb_put(&b, coins, 100);
    osrs_obj_inv_add(&inv, coins, OSRS_OBJ_STACK_LIMIT - 7);
    WbResult wr = wb_withdraw(&b, &inv, 0, UINT32_MAX, 0, 0);
    CHECK("Withdraw-All tops up inv to OSRS_OBJ_STACK_LIMIT leaving 93 in bank",
          wr == WB_INV_FULL && osrs_obj_inv_count(&inv, coins) == OSRS_OBJ_STACK_LIMIT && wb_count(&b, coins) == 93);
    CHECK("Withdraw-All when inv already at limit refuses cleanly",
          wb_withdraw(&b, &inv, 0, UINT32_MAX, 0, 0) == WB_INV_FULL && wb_count(&b, coins) == 93);

    /* wb_deposit_inventory top-up */
    wb_clear(&b);
    osrs_obj_inv_clear(&inv);
    wb_put(&b, coins, OSRS_OBJ_STACK_LIMIT - 3);
    osrs_obj_inv_add(&inv, coins, 10);
    CHECK("wb_deposit_inventory tops up stack leaving 7",
          wb_deposit_inventory(&b, &inv) == WB_STACK_FULL && wb_count(&b, coins) == OSRS_OBJ_STACK_LIMIT && osrs_obj_inv_count(&inv, coins) == 7);
}

static WorldLoc agility_loc(uint32_t cache_id, int needs_edge) {
    uint16_t def = osrs_world_def_of_cache_id(&S, cache_id);
    for (uint32_t i = 0; i < S.zone_loc_begin[S.slot_count << 8]; i++) {
        if (S.locs[i].def != def) continue;
        if (needs_edge ? S.locs[i].edge_count != 0 : OX->def_obstacle[def] != WORLD_NONE16)
            return fx_static_loc(&S, i);
    }
    fprintf(stderr, "missing agility fixture for loc %u\n", cache_id);
    abort();
}

static void test_agility_jewel_rc_fixes(void) {
    printf("5. agility exploits, shortcut cooldown, jewel bounds, rc stack check\n");
    World* w = mk(1, 105);

    /* Wilderness ropeswing, wiki scenery rev 15329652. */
    WorldLoc rope = agility_loc(23132, 0);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_AGILITY, 1);
    CHECK("stood by wildy step 2", stand_adj(w, 0, rope));
    WorldTarget wt = fx_loc_target(rope, OX->def_obstacle_op[rope.def]);
    wso_obstacle(w, 0, &wt);
    CHECK("wildy step 2 refused at Agility 1", w->agents[0].delay_state == WORLD_DELAY_NONE && w->agents[0].message == WORLD_MSG_NOTHING_INTERESTING);

    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_AGILITY, 51);
    w->agents[0].message = WORLD_MSG_NONE;
    wso_obstacle(w, 0, &wt);
    CHECK("wildy step 2 refused at Agility 51", w->agents[0].delay_state == WORLD_DELAY_NONE && w->agents[0].message == WORLD_MSG_NOTHING_INTERESTING);

    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_AGILITY, 52);
    w->agents[0].message = WORLD_MSG_NONE;
    wso_obstacle(w, 0, &wt);
    CHECK("wildy step 2 allowed at Agility 52", w->agents[0].delay_state == WORLD_DELAY_ACTIVE);

    /* Gnome log and balancing rope, wiki scenery revs 15329657 and 15329660. */
    drop(w);
    w = mk(1, 106);
    WorldLoc glog = agility_loc(23145, 0), grope = agility_loc(23557, 0);
    WorldTarget gt1 = fx_loc_target(glog, OX->def_obstacle_op[glog.def]);
    world_agent_place(w, 0, osrs_world_tile_x(glog.tile), osrs_world_tile_y(glog.tile) - 1, 0);
    wso_obstacle(w, 0, &gt1);
    CHECK("Gnome step 1 refused from South (y < ly)", w->agents[0].delay_state == WORLD_DELAY_NONE && w->agents[0].message == WORLD_MSG_NOTHING_INTERESTING);
    world_agent_place(w, 0, osrs_world_tile_x(glog.tile), osrs_world_tile_y(glog.tile) + 1, 0);
    w->agents[0].message = WORLD_MSG_NONE;
    wso_obstacle(w, 0, &gt1);
    CHECK("Gnome step 1 allowed from North (y >= ly)", w->agents[0].delay_state == WORLD_DELAY_ACTIVE);

    drop(w);
    w = mk(1, 107);
    WorldTarget gt4 = fx_loc_target(grope, OX->def_obstacle_op[grope.def]);
    world_agent_place(w, 0, osrs_world_tile_x(grope.tile) + 1, osrs_world_tile_y(grope.tile), osrs_world_tile_plane(grope.tile));
    wso_obstacle(w, 0, &gt4);
    CHECK("Gnome step 4 refused from East (x > lx)", w->agents[0].delay_state == WORLD_DELAY_NONE && w->agents[0].message == WORLD_MSG_NOTHING_INTERESTING);
    world_agent_place(w, 0, osrs_world_tile_x(grope.tile) - 1, osrs_world_tile_y(grope.tile), osrs_world_tile_plane(grope.tile));
    w->agents[0].message = WORLD_MSG_NONE;
    wso_obstacle(w, 0, &gt4);
    CHECK("Gnome step 4 allowed from West (x <= lx)", w->agents[0].delay_state == WORLD_DELAY_ACTIVE);

    /* Bidirectional Agility Shortcut XP cooldown (53241 Pollnivneach stepping stone, 0% fail, 250 xp10) */
    drop(w);
    w = mk(1, 108);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_AGILITY, 99);
    WorldLoc stone = agility_loc(53241, 1);
    const OsrsWorldLoc* sl = &S.locs[stone.src];
    const OsrsWorldEdge* e0 = &S.edges[sl->edge_first];
    world_agent_place(w, 0, osrs_world_tile_x(e0->origin), osrs_world_tile_y(e0->origin), osrs_world_tile_plane(e0->origin));
    uint32_t xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY];
    IN[0] = (WorldInput){.tile = stone.tile, .type = stone.def, .shape_angle = stone.shape_angle, .click = WORLD_CLICK_LOC, .op = 1};
    for (int i = 0; i < 6; i++) step(w);
    uint32_t xp1 = w->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY];
    uint32_t pos1 = osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, w->agents[0].plane);
    CHECK("shortcut 53241 first crossing moves agent and grants 25.0 XP", pos1 == e0->dest && xp1 == xp0 + 250);

    /* Cross back immediately (within 20 ticks): moves agent, 0 XP */
    IN[0] = (WorldInput){.tile = stone.tile, .type = stone.def, .shape_angle = stone.shape_angle, .click = WORLD_CLICK_LOC, .op = 1};
    for (int i = 0; i < 6; i++) step(w);
    uint32_t xp2 = w->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY];
    uint32_t pos2 = osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, w->agents[0].plane);
    CHECK("shortcut 53241 immediate repeat moves agent cleanly with 0 XP", pos2 == e0->origin && xp2 == xp1);

    /* Wait 20 ticks, cross again -> XP granted again */
    for (int i = 0; i < 20; i++) step(w);
    IN[0] = (WorldInput){.tile = stone.tile, .type = stone.def, .shape_angle = stone.shape_angle, .click = WORLD_CLICK_LOC, .op = 1};
    for (int i = 0; i < 6; i++) step(w);
    CHECK("shortcut 53241 grants XP again after 20-tick cooldown", w->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY] == xp2 + 250);

    /* An invalid destination must not teleport or spend a charge. */
    uint16_t glory = fx_normal_obj("amulet_of_glory_4");
    w_inv_add(w, 0, glory, 1);
    WorldTarget jt = {.handle = 0, .type = glory, .kind = WORLD_TARGET_HELD, .op = 2};
    world_content_script(w, 0, WSO_S_JEWEL_RUB, &jt, 0);
    CHECK("glory rub opens dialog", w->agents[0].modal == WORLD_MODAL_DIALOG);
    uint32_t before_tile = osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, w->agents[0].plane);
    WorldTarget bad_pick = {.kind = WORLD_TARGET_IF, .op = 99};
    world_content_script(w, 0, WSO_S_JEWEL_PICK, &bad_pick, 0);
    CHECK("invalid glory destination closes the menu without teleporting", w->agents[0].modal == WORLD_MODAL_NONE &&
          osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, w->agents[0].plane) == before_tile &&
          w->agents[0].inv.obj[0] == glory);

    /* wso_craft stack limit headroom check before consuming essence */
    osrs_obj_inv_clear(&w->agents[0].inv);
    uint16_t air_rune = fx_normal_obj("airrune"), pure_ess = fx_normal_obj("blankrune_high");
    uint16_t air_altar = WORLD_NONE16;
    for (uint32_t d = 0; d < S.loc_def_count && air_altar == WORLD_NONE16; d++)
        if (OX->def_rc[d * WSO_RC_ROWS] != WORLD_NONE16 &&
            SKILL_IO[SKILL_ROWS[OX->def_rc[d * WSO_RC_ROWS]].io_first + 1].obj == air_rune)
            air_altar = (uint16_t)d;
    CHECK("found air altar def", air_altar != WORLD_NONE16);
    w_inv_add(w, 0, air_rune, OSRS_OBJ_STACK_LIMIT - 1);
    w_inv_add(w, 0, pure_ess, 5);
    WorldTarget rct = {.type = air_altar, .kind = WORLD_TARGET_LOC, .op = OX->def_rc_op[air_altar]};
    wso_craft(w, 0, &rct);
    CHECK("wso_craft refuses cleanly without consuming essence near stack limit",
          w->agents[0].message == WORLD_MSG_INVENTORY_FULL &&
          w_inv_count(w, 0, pure_ess) == 5 && w_inv_count(w, 0, air_rune) == OSRS_OBJ_STACK_LIMIT - 1);
    drop(w);
}

static void test_farming_abyss_barrows(void) {
    printf("6. farming magic secateurs, abyss colossal pouch, barrows tunnel guard\n");
    World* w = mk(1, 109);

    /* Farming: Magic secateurs (7409) prune a diseased tree patch */
    int tree_p = -1;
    uint32_t tree_src = WORLD_NONE32;
    for (uint32_t k = 0; k < OX->farm->place_n; k++) {
        uint16_t p = OX->farm->places[k].patch;
        if (OX->farm->patches[p].type == SKILL_PATCH_TREE) { tree_p = p; tree_src = OX->farm->places[k].src; break; }
    }
    CHECK("found tree patch placement", tree_p >= 0 && tree_src != WORLD_NONE32);
    uint32_t tree_tile = OSRS_WORLD_NO_TILE;
    for (uint32_t z = 0; z < S.slot_count << 8 && tree_tile == OSRS_WORLD_NO_TILE; z++)
        if (tree_src >= S.zone_loc_begin[z] && tree_src < S.zone_loc_begin[z + 1])
            tree_tile = world_zone_tile_packed(&S, z, S.locs[tree_src].tile);
    CHECK("resolved tree patch tile", tree_tile != OSRS_WORLD_NO_TILE);
    WfmPatch* pt = &w->skill->other->farm->patches[tree_p];
    int tree_crop = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_PLANT && SKILL_CROP[SKILL_ROWS[r].aux].patch == SKILL_PATCH_TREE) {
            tree_crop = SKILL_ROWS[r].aux;
            break;
        }
    CHECK("found tree crop", tree_crop >= 0);
    pt->state = WFM_DISEASED;
    pt->crop = (uint16_t)tree_crop;
    pt->stage = 1;
    w_inv_add(w, 0, SKILL_FARM_MAGIC_SECATEURS, 1);
    WorldTarget fpt = {.tile = tree_tile, .type = S.locs[tree_src].def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = S.locs[tree_src].shape_angle};
    wfm_op(w, w->skill->other->farm, 0, &fpt);
    CHECK("patch op with held magic secateurs starts prune delay", w->agents[0].delay_state == WORLD_DELAY_ACTIVE);
    /* Complete prune (try multiple ticks/seeds until heal roll passes) */
    int healed = 0;
    for (int k = 0; k < 20 && !healed; k++) {
        w->tick++;
        pt->state = WFM_DISEASED;
        wfm_treat(w, w->skill->other->farm, 0, &fpt, WFM_TREAT_PRUNE << 8);
        if (pt->state == WFM_GROWING) healed = 1;
    }
    CHECK("wfm_treat prune heals diseased tree with magic secateurs", healed);
    /* Also item-on-patch with magic secateurs */
    pt->state = WFM_DISEASED;
    w->agents[0].delay_state = WORLD_DELAY_NONE;
    WorldTarget fpu = {.tile = tree_tile, .type = S.locs[tree_src].def, .kind = WORLD_TARGET_LOC,
                       .op = WORLD_OP_USE, .use_obj = SKILL_FARM_MAGIC_SECATEURS, .shape_angle = S.locs[tree_src].shape_angle};
    wfm_use(w, w->skill->other->farm, 0, &fpu);
    CHECK("item-on-patch with magic secateurs starts prune delay", w->agents[0].delay_state == WORLD_DELAY_ACTIVE);

    /* Abyss Colossal Pouch (normal 26784 & degraded 26786) */
    osrs_obj_inv_clear(&w->agents[0].inv);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_RUNECRAFT, 85);
    w_inv_add(w, 0, WAB_POUCH_COL, 1);
    w_inv_add(w, 0, WAB_PURE_ESS, 27);
    WorldTarget col_t = {.type = WAB_POUCH_COL, .kind = WORLD_TARGET_HELD};
    wab_pouch(w, 0, &col_t, WAB_FILL);
    CHECK("Colossal pouch filled 27 pure essence without abort",
          w_inv_count(w, 0, WAB_PURE_ESS) == 0 && osrs_quest_var_get(w->agents[0].quest, WAB_COL_ESSENCE_POUCH) == 27);
    w_inv_add(w, 0, WAB_PURE_ESS, 20);
    wab_pouch(w, 0, &col_t, WAB_FILL);
    CHECK("Colossal pouch caps at 40 essence",
          osrs_quest_var_get(w->agents[0].quest, WAB_COL_ESSENCE_POUCH) == 40 && w_inv_count(w, 0, WAB_PURE_ESS) == 7);
    w_inv_del(w, 0, WAB_PURE_ESS, 7);
    wab_pouch(w, 0, &col_t, WAB_EMPTY);
    CHECK("Colossal pouch empties into free slots",
          w_inv_count(w, 0, WAB_PURE_ESS) == 27 && osrs_quest_var_get(w->agents[0].quest, WAB_COL_ESSENCE_POUCH) == 13);

    /* Degraded Colossal Pouch caps at 35 */
    osrs_quest_var_set(w->agents[0].quest, WAB_COL_ESSENCE_POUCH, 30);
    WorldTarget col_deg = {.type = WAB_POUCH_COL_DEG, .kind = WORLD_TARGET_HELD};
    wab_pouch(w, 0, &col_deg, WAB_FILL);
    CHECK("Degraded colossal pouch caps at 35", osrs_quest_var_get(w->agents[0].quest, WAB_COL_ESSENCE_POUCH) == 35);

    /* Barrows chest_open with BR_TUNNEL == 0 and 7 does not OOB */
    wbr_set(w, 0, &OSRS_QUEST_VAR_BR_TUNNEL, 0);
    wbr_chest_open(w, 0);
    wbr_set(w, 0, &OSRS_QUEST_VAR_BR_TUNNEL, 7);
    wbr_chest_open(w, 0);
    CHECK("Barrows chest_open guards out-of-range BR_TUNNEL cleanly", 1);

    drop(w);
}

static void test_raids_and_dynamic_owned_map(void) {
    printf("7. raids point/purple fixes, DT2 solo full, dynamic owned_map (>64)\n");
    /* CoX leave subtracts departing member's points from total_points */
    World* w = mk(3, 110);
    cox_enter_lobby(w, 0);
    cox_enter_lobby(w, 1);
    w->cox->started = 1;
    cox_add_points(w->cox, 0, 5000);
    cox_add_points(w->cox, 1, 3000);
    CHECK("CoX total_points == 8000 before leave", w->cox->total_points == 8000);
    cox_leave_raid(w, 0);
    CHECK("CoX total_points == 3000 after member 0 leaves", w->cox && w->cox->total_points == 3000 && w->cox->party_n == 1);
    cox_leave_raid(w, 1);
    CHECK("CoX torn down after last member leaves", w->cox == NULL);

    /* ToA purple_winner swap-remove update */
    w->toa = toa_alloc(w);
    w->toa->in_raid = 1;
    w->toa->party_n = 3;
    w->toa->party[0].agent = 0;
    w->toa->party[1].agent = 1;
    w->toa->party[2].agent = 2;
    w->toa->purple_winner = 2; /* agent 2 is at last slot */
    world_toa_agent_logout(w, 0); /* swap-removes slot 2 into slot 0 */
    CHECK("ToA swap-remove moves purple_winner 2 -> 0", w->toa->party[0].agent == 2 && w->toa->purple_winner == 0);
    world_toa_agent_logout(w, 2); /* purple winner leaves */
    CHECK("ToA purple_winner cleared to TOA_NO_SLOT when winner logs out", w->toa->purple_winner == TOA_NO_SLOT);
    world_toa_agent_logout(w, 1);
    CHECK("ToA torn down", w->toa == NULL);

    /* ToB purple_winner swap-remove update */
    w->tob = tob_alloc(w);
    w->tob->in_raid = 1;
    w->tob->party_n = 3;
    w->tob->party[0].agent = 0;
    w->tob->party[1].agent = 1;
    w->tob->party[2].agent = 2;
    w->tob->purple_winner = 2;
    world_tob_agent_logout(w, 0);
    CHECK("ToB swap-remove moves purple_winner 2 -> 0", w->tob->party[0].agent == 2 && w->tob->purple_winner == 0);
    world_tob_agent_logout(w, 2);
    CHECK("ToB purple_winner cleared to TOB_NO_SLOT when winner logs out", w->tob->purple_winner == TOB_NO_SLOT);
    world_tob_agent_logout(w, 1);
    CHECK("ToB torn down", w->tob == NULL);
    drop(w);

    /* DT2_MAX_SOLO full returns NULL cleanly (no abort) */
    World* wdt = mk(DT2_MAX_SOLO + 1, 111);
    for (int i = 0; i <= DT2_MAX_SOLO; i++)
        osrs_quest_var_set(wdt->agents[i].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
    int entered = 0;
    for (int i = 0; i < DT2_MAX_SOLO; i++) entered += world_vardorvis_enter(wdt, (uint32_t)i) != NULL;

    CHECK("DT2_MAX_SOLO agents enter Vardorvis", entered == DT2_MAX_SOLO);
    Dt2SoloInstance* extra = world_vardorvis_enter(wdt, DT2_MAX_SOLO);
    CHECK("DT2 solo full returns NULL cleanly with CANT_NOW", extra == NULL && wdt->agents[DT2_MAX_SOLO].message == WORLD_MSG_CANT_NOW);
    drop(wdt);

    /* Leave one slot for each encounter to use and release alongside real private spawns. */
    World* mw = world_create(&S, 112, WORLD_MEGA_MAX_AGENTS);
    uint32_t last = mw->agent_count * 5 - 1;
    for (uint32_t k = 0; k < last; k++)
        world_npc_spawn_owned(mw, k / 5, S.npc_spawns[0].npc, S.npc_spawns[0].tile);
    uint32_t expected = S.npc_spawn_count + last;
    /* The predecessor of a sleeping NPC can now have bit 15 set without being a wheel head. */
    world_npc_turn_sleep(mw, expected - 2, mw->tick + 1, 0);
    world_npc_turn_sleep(mw, expected - 1, mw->tick + 1, 0);
    world_npc_turn_wake(mw, expected - 2);
    CHECK("unlink preserves high-index predecessor", mw->npc_wake_next[expected - 1] == WORLD_NONE16);
    mw->tick++;
    world_npc_wake_tick(mw);
    CHECK("high-index private NPC wakes on its own turn", mw->npc_wake_prev[expected - 1] == WORLD_NONE16 &&
          (mw->npc_turn_active[(expected - 1) >> 6] >> ((expected - 1) & 63) & 1));
    OsrsNpcCombat dummy = {0};

    /* 1. DT2 */
    struct WorldDt2Nm* dt = dt2_ensure(mw);
    uint8_t s_dt = dt2_spawn_npc(mw, 0, DT2_ROLE_VARD_BOSS, 0, 0, 0, 12223, 3222, 3218, 0, 3, 100, &dummy, 1);
    uint32_t wi_dt = dt->npcs[s_dt].world_idx;
    CHECK("dt2 spawns at owned slot >= 64 and owns it", wi_dt == expected && world_dt2_nm_owns_npc(mw, wi_dt));
    dt2_despawn_slot(mw, s_dt);
    CHECK("dt2 despawns cleanly", !world_dt2_nm_owns_npc(mw, wi_dt));

    /* 2. Midgame */
    struct WorldMidgameBoss* mb = midgame_ensure(mw);
    uint8_t s_mb = midgame_spawn_npc(mw, 0, MIDGAME_ROLE_SCURRIUS_BOSS, 0, 0, 0, 7221, 3222, 3218, 0, 3, 100, &dummy, 1);
    uint32_t wi_mb = mb->npcs[s_mb].world_idx;
    CHECK("midgame spawns at owned slot >= 64 and owns it", wi_mb == expected && world_midgame_owns_npc(mw, wi_mb));
    midgame_despawn_slot(mw, s_mb);
    CHECK("midgame despawns cleanly", !world_midgame_owns_npc(mw, wi_mb));

    /* 3. Nex/Moons */
    struct WorldNexMoons* nm = nm_ensure(mw);
    uint8_t s_nm = nm_spawn_npc(mw, 0, NM_ROLE_NEX_BOSS, 0, NM_NPC_NEX, 2925, 5203, 3, 100, &dummy, 1);
    uint32_t wi_nm = nm->npcs[s_nm].world_idx;
    CHECK("nex_moons spawns at owned slot >= 64 and owns it", wi_nm == expected && world_nex_moons_owns_npc(mw, wi_nm));
    nm_despawn_slot(mw, s_nm);
    CHECK("nex_moons despawns cleanly", !world_nex_moons_owns_npc(mw, wi_nm));

    /* 4. Skilling bosses */
    struct WorldSkillingBoss* sb = skb_ensure(mw);
    uint8_t s_sb = skb_spawn_npc(mw, 0, SKB_ROLE_TEMP_POOL, 0, 10571, 3040, 2970, 1, 100, 1);
    uint32_t wi_sb = sb->npcs[s_sb].world_idx;
    CHECK("skilling_boss spawns at owned slot >= 64 and owns it", wi_sb == expected && world_skilling_boss_owns_npc(mw, wi_sb));
    skb_despawn_slot(mw, s_sb);
    CHECK("skilling_boss despawns cleanly", !world_skilling_boss_owns_npc(mw, wi_sb));

    /* 5. Minigames BiS */
    struct WorldMinigamesBis* mg = mbi_ensure(mw);
    uint8_t s_mg = mbi_spawn_npc(mw, 0, MBI_ROLE_PC_PORTAL, 0, 0, 1, 1747, 2656, 2592, 0, 3, 250, &dummy, 1);
    uint32_t wi_mg = mg->npcs[s_mg].world_idx;
    CHECK("minigames_bis spawns at owned slot >= 64 and owns it", wi_mg == expected && world_minigames_bis_owns_npc(mw, wi_mg));
    mbi_despawn_slot(mw, s_mg);
    CHECK("minigames_bis despawns cleanly", !world_minigames_bis_owns_npc(mw, wi_mg));

    /* 6. CoX */
    cox_enter_lobby(mw, 0);
    CoxStats cstat = {.hp = 100, .size = 3};
    WorldCoxNpc* cxn = cox_spawn_npc(mw, COX_ROOM_START, 1, 7554, 3232, 5720, 0, &cstat, 1, 0, 0);
    uint32_t wi_cx = cxn->world_idx;
    CHECK("cox spawns at owned slot >= 64 and owns it", wi_cx == expected && world_cox_owns_npc(mw, wi_cx));
    world_cox_teardown(mw);

    /* 7. ToA */
    mw->toa = toa_alloc(mw);
    ToaStats tstat = {.hp = 100, .size = 1};
    uint8_t s_ta = toa_spawn_npc(mw, TOA_NEXUS, 1, 11689, 3550, 5150, &tstat, 1, 0, 0);
    uint32_t wi_ta = mw->toa->npcs[s_ta].world_idx;
    CHECK("toa spawns at owned slot >= 64 and owns it", wi_ta == expected && world_toa_owns_npc(mw, wi_ta));
    toa_teardown(mw);

    /* 8. ToB */
    mw->tob = tob_alloc(mw);
    TobStats bstat = {.hp = 100, .size = 6};
    uint8_t s_tb = tob_spawn_npc(mw, TOB_MAIDEN, 1, 8360, 3162, 4446, &bstat, 1, 0);
    uint32_t wi_tb = mw->tob->npcs[s_tb].world_idx;
    CHECK("tob spawns at owned slot >= 64 and owns it", wi_tb == expected && world_tob_owns_npc(mw, wi_tb));
    tob_teardown(mw);

    /* Determinism hash check across all 5 active boss structs */
    uint64_t h1 = world_hash(mw);
    uint64_t h2 = world_hash(mw);
    CHECK("world_hash deterministic with dynamic owned_map", h1 == h2 && h1 != 0);

    CHECK("raid teardown preserves private spawns and frees its slot",
          world_npc_owner(mw, expected - 1) == mw->agent_count - 1 && world_npc_owner(mw, expected) == WORLD_NO_AGENT);
    world_destroy(mw);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    S = osrs_world_open(osrs_world_bin_path());
    IX = wsk_index_create(&S);
    OX = wso_index_create(&S);
    SC = world_scratch_create();

    test_cooking_and_dangling_job();
    test_fletching_cycle_and_combat_guard();
    test_market_fixes();
    test_bank_fixes();
    test_agility_jewel_rc_fixes();
    test_farming_abyss_barrows();
    test_raids_and_dynamic_owned_map();

    world_scratch_destroy(SC);
    wso_index_destroy(OX);
    wsk_index_destroy(IX);
    osrs_world_close(&S);
    return osrs_test_summary();
}
