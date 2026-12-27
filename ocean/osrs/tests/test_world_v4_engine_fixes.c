/* Regression suite for v4 engine, combat, economy, death, skill-parity, and telemetry fixes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/tests/world_content_fixture.h"

static void test_infinite_shop_stock(void) {
    printf("1. infinite shop stock\n");
    Sim* s = sim_new(1, 101);
    int inf_seen = 0, bad_count = 0, bad_price = 0;
    uint16_t sample_shop = WS_NIL, sample_obj = OSRS_OBJ_NONE;
    uint32_t sample_price = 0;
    for (uint16_t sh = 0; sh < WS_SHOP_COUNT; sh++) {
        WsView v[WE_SHOP_LINES];
        uint32_t n = ws_lines(&s->e.shops, sh, v, WE_SHOP_LINES);
        for (uint32_t i = 0; i < WS_SHOPS[sh].n_rows; i++) {
            const WsStockRow* r = &WS_ROWS[WS_SHOPS[sh].first_row + i];
            if (!(r->flags & WS_ROW_INFINITE)) continue;
            inf_seen++;
            if (i >= n || v[i].count != WS_INFINITE_PURCHASE_CAP) bad_count++;
            uint32_t p = ws_row_buy_price(r, r->stock);
            if (v[i].buy_price != p) bad_price++;
            if (sample_shop == WS_NIL && p > 0 && ws_shop_currency(sh) == WS_OBJ_COINS)
                sample_shop = sh, sample_obj = r->obj, sample_price = p;
        }
    }
    CHECK("all infinite shop rows report positive stock WS_INFINITE_PURCHASE_CAP", inf_seen >= 669 && bad_count == 0 && bad_price == 0);
    world_agent_place(s->w, 0, 3222, 3218, 0);
    s->e.agents[0].shop = sample_shop;
    w_open_modal(s->w, 0, WORLD_MODAL_SHOP);
    WeButton b = {WE_SHOP_BUY, sample_obj, WE_AMT_1};
    world_econ_modal(&s->e, s->w, 0, &b);
    CHECK("buying infinite shop row with 0 coins says NO_COINS (not SHOP_EMPTY)", s->e.agents[0].message == WE_MSG_NO_COINS);
    osrs_obj_inv_add(&s->w->agents[0].inv, WE_OBJ_COINS, sample_price * 5);
    world_econ_modal(&s->e, s->w, 0, &b);
    CHECK("buying infinite shop row with coins succeeds", s->w->tally[0].shop_buys == 1 && osrs_obj_inv_count(&s->w->agents[0].inv, WE_OBJ_COINS) == sample_price * 4);
    sim_free(s);
}

static void test_bank_ghost_slot(void) {
    printf("2. bank ghost-slot guard\n");
    Sim* s = sim_new(1, 102);
    world_agent_place(s->w, 0, 3222, 3218, 0);
    uint16_t hammer = fx_normal_obj("hammer");
    osrs_obj_inv_add(&s->w->agents[0].inv, hammer, 1);
    w_open_modal(s->w, 0, WORLD_MODAL_BANK);
    WeButton b = {WE_BANK_DEPOSIT, 0, WE_AMT_ALL_BUT_ONE};
    world_econ_modal(&s->e, s->w, 0, &b);
    CHECK("DEPOSIT(ALL_BUT_ONE) on 1-count uncharged creates no ghost slot and no bank_move",
          s->e.banks[0].used == 0 && s->w->tally[0].bank_moves == 0 && osrs_obj_inv_count(&s->w->agents[0].inv, hammer) == 1);
    uint16_t charged_obj = WORLD_CHARGE_ROWS[0].stage[0];
    osrs_obj_inv_clear(&s->w->agents[0].inv);
    osrs_obj_inv_put(&s->w->agents[0].inv, charged_obj, 5);
    world_econ_modal(&s->e, s->w, 0, &b);
    CHECK("DEPOSIT(ALL_BUT_ONE) on 1-count charged item returns WB_NOTHING",
          s->e.banks[0].used == 0 && s->w->tally[0].bank_moves == 0 && s->w->agents[0].inv.obj[0] == charged_obj);
    sim_free(s);
}

static void test_ge_default_price_and_collect_tally(void) {
    printf("3. GE default price & collect tally\n");
    Sim* s = sim_new(2, 103);
    uint16_t lobster = fx_normal_obj("lobster");
    WorldTarget none = WORLD_NO_TARGET;
    for (uint32_t a = 0; a < 2; a++) {
        world_agent_place(s->w, a, 3164, 3487, 0);
        world_econ_script(&s->e, s->w, a, WE_SCRIPT_EXCHANGE, &none);
    }
    CHECK("fund buyer", osrs_obj_inv_add(&s->w->agents[0].inv, WE_OBJ_COINS, 1000));
    CHECK("stock seller", osrs_obj_inv_add(&s->w->agents[1].inv, lobster, 1));
    WorldInput in[2] = {{.modal_op = WE_GE_OPEN_BUY}, {.modal_op = WE_GE_OPEN_SELL}};
    sim_step(s, in);
    CHECK("undiscovered sell has no default", s->e.agents[1].setup_price == 0);
    in[0] = (WorldInput){.modal_op = WE_GE_SEARCH, .modal_value = lobster};
    in[1] = (WorldInput){.modal_op = WE_GE_PRICE, .modal_value = 137};
    sim_step(s, in);
    CHECK("undiscovered buy has no default", s->e.agents[0].setup_price == 0);
    in[0] = in[1] = (WorldInput){.modal_op = WE_GE_CONFIRM};
    sim_step(s, in);
    CHECK("unpriced buy cannot take the resting sale", wm_slot(&s->e.ge, 0, 0)->state == WM_SLOT_EMPTY && wm_active_offer_count(s->m) == 1);
    in[0] = (WorldInput){.modal_op = WE_GE_PRICE, .modal_value = 137};
    in[1] = (WorldInput){0};
    sim_step(s, in);
    in[0] = (WorldInput){.modal_op = WE_GE_CONFIRM};
    sim_step(s, in);
    in[0] = (WorldInput){0};
    sim_step(s, in);
    CHECK("priced buy fills against another player", wm_slot(&s->e.ge, 0, 0)->done == 1 && wm_slot(&s->e.ge, 1, 0)->done == 1);

    /* Fill remaining 27 inv slots with hammers so collect fails (inv full, 0 coins to collect) */
    uint16_t hammer = fx_normal_obj("hammer");
    while (osrs_obj_inv_free_slots(&s->w->agents[0].inv) > 0) osrs_obj_inv_add(&s->w->agents[0].inv, hammer, 1);
    in[0] = (WorldInput){.modal_op = WE_GE_COLLECT, .modal_slot = 0, .modal_value = WE_COLLECT_ITEMS};
    sim_step(s, in);
    CHECK("failed GE collect (inv full, nothing moved) does not increment ge_collects",
          s->w->tally[0].ge_collects == 0 && s->e.agents[0].message == WE_MSG_INV_FULL);

    osrs_obj_inv_del(&s->w->agents[0].inv, hammer, 1);
    in[0] = (WorldInput){.modal_op = WE_GE_COLLECT, .modal_slot = 0, .modal_value = WE_COLLECT_ITEMS};
    sim_step(s, in);
    CHECK("successful GE collect increments ge_collects", s->w->tally[0].ge_collects == 1 && osrs_obj_inv_count(&s->w->agents[0].inv, lobster) == 1);

    /* Reverse the trade using only the price learned from the first fill. */
    int slot = -1;
    for (int k = 0; k < OSRS_INVENTORY_SIZE; k++) if (s->w->agents[0].inv.obj[k] == lobster) slot = k;
    in[0] = (WorldInput){.modal_op = WE_GE_OPEN_SELL, .modal_slot = (uint16_t)slot};
    in[1] = (WorldInput){.modal_op = WE_GE_COLLECT, .modal_value = WE_COLLECT_ITEMS};
    sim_step(s, in);
    CHECK("default sell uses last fill", s->e.agents[0].setup_price == 137);
    in[0] = (WorldInput){.modal_op = WE_GE_CONFIRM};
    in[1] = (WorldInput){.modal_op = WE_GE_OPEN_BUY};
    sim_step(s, in);
    in[0] = (WorldInput){0};
    in[1] = (WorldInput){.modal_op = WE_GE_SEARCH, .modal_value = lobster};
    sim_step(s, in);
    CHECK("default buy uses last fill", s->e.agents[1].setup_price == 137);
    in[1] = (WorldInput){.modal_op = WE_GE_CONFIRM};
    sim_step(s, in);
    in[1] = (WorldInput){0};
    sim_step(s, in);
    CHECK("default offers trade at the discovered price", s->w->tally[1].ge_spent == 137 && wm_slot(&s->e.ge, 0, 0)->done == 1);
    sim_free(s);
}

static void test_shop_wealth_exploit_closed(void) {
    printf("4. shop-to-liquidation wealth exploit closed\n");
    uint16_t cake_tin = fx_normal_obj("cake_tin");
    uint16_t hammer = fx_normal_obj("hammer");
    CHECK("cake_tin liquidation capped <= 13", wm_liquidation_value(cake_tin) <= 13);
    CHECK("hammer liquidation capped <= 1", wm_liquidation_value(hammer) <= 1);
    Sim* s = sim_new(1, 104);
    world_agent_place(s->w, 0, 3212, 3246, 0);
    osrs_obj_inv_add(&s->w->agents[0].inv, WE_OBJ_COINS, 1000);
    /* Find a shop stocking cake_tin or hammer */
    uint16_t shop = WS_NIL;
    for (uint16_t sh = 0; sh < WS_SHOP_COUNT && shop == WS_NIL; sh++)
        for (uint32_t i = 0; i < WS_SHOPS[sh].n_rows; i++) {
            const WsStockRow* r = &WS_ROWS[WS_SHOPS[sh].first_row + i];
            if (r->obj == cake_tin && r->stock > 0) { shop = sh; break; }
        }
    CHECK("found stocked cake_tin shop", shop != WS_NIL);
    uint64_t w0 = world_econ_wealth(&s->e, s->w, 0);
    s->e.agents[0].shop = shop;
    w_open_modal(s->w, 0, WORLD_MODAL_SHOP);
    WeButton b = {WE_SHOP_BUY, cake_tin, WE_AMT_1};
    world_econ_modal(&s->e, s->w, 0, &b);
    uint64_t w1 = world_econ_wealth(&s->e, s->w, 0);
    CHECK("buying cake_tin from shop never increases wealth", w1 <= w0 && osrs_obj_inv_count(&s->w->agents[0].inv, cake_tin) == 1);
    wb_deposit_inventory(&s->e.banks[0], &s->w->agents[0].inv);
    uint64_t w2 = world_econ_wealth(&s->e, s->w, 0);
    CHECK("banking bought shop item preserves wealth", w2 == w1);
    sim_free(s);
}

static void test_fang_slash_accuracy(void) {
    printf("5. Fang slash gm.min_hit not force_hit\n");
    Sim* s = sim_new(2, 105);
    World* w = s->w;
    uint16_t fang = 26219; /* Osmumten's fang */
    /* Find an Adamant dragon spawn (npc_id 8030), else any high-def dragon */
    uint32_t npc = WORLD_NONE32;
    for (uint32_t i = 0; i < S.npc_spawn_count; i++) {
        uint16_t d = w->combat.npc[i].def;
        if (d != WORLD_NONE16 && OSRS_NPC_DEFS[d].npc_id == 8030) { npc = i; break; }
    }
    if (npc == WORLD_NONE32) {
        for (uint32_t i = 0; i < S.npc_spawn_count; i++) {
            uint16_t d = w->combat.npc[i].def;
            if (d != WORLD_NONE16 && OSRS_NPC_COMBAT[d].def_level >= 200 && OSRS_NPC_COMBAT[d].def_slash >= 100) { npc = i; break; }
        }
    }
    CHECK("found high-def dragon NPC", npc != WORLD_NONE32);
    WorldAgent* a = &w->agents[0];
    world_skill_set_level(&a->p, OSRS_SKILL_ATTACK, 99);
    world_skill_set_level(&a->p, OSRS_SKILL_STRENGTH, 99);
    world_skill_set_level(&a->p, OSRS_SKILL_DEFENCE, 99);
    world_skill_set_level(&a->p, OSRS_SKILL_HITPOINTS, 99);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = fang;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->c.stances = 2ull << (2 * world_weapon_category(a)); /* Slash (not Stab -> double_acc == 0, min_hit > 0) */
    WorldWorn worn = world_worn(a);
    WorldStyle style = world_style(a);
    WorldGearRollMod gm = world_gear_melee_mod(w, a, worn.b, style.stance, style.type, w->combat.npc[npc].def, w->npcs[npc].size, 0, 1, npc);
    CHECK("Fang on Slash has double_acc==0 and min_hit>0", gm.double_acc == 0 && gm.min_hit > 0 && gm.max_hit > gm.min_hit);
    /* Run 1000 melee swings via world_melee_npc */
    world_agent_place(w, 0, w->npcs[npc].x, w->npcs[npc].y, w->npcs[npc].plane);
    int hits = 0, out_of_range = 0;
    for (int k = 0; k < 1000; k++) {
        w->tick = 100u + (uint32_t)k * 10u;
        w->combat.npc[npc].hp = OSRS_NPC_DEFS[w->combat.npc[npc].def].hp;
        a->c.out_n = 0;
        w->combat.out_npc_hits = 0;
        w->combat_event_n = 0;
        WorldTarget t = {.handle = npc, .type = S.npc_spawns[npc].npc, .kind = WORLD_TARGET_NPC, .op = 2};
        world_attack_npc(w, 0, &t);
        if (a->c.out_n > 0) {
            int d = a->c.q->out[0].damage;
            if (d > 0) {
                hits++;
                if (d < gm.min_hit || d > gm.max_hit) out_of_range++;
            }
        }
    }
    printf("  Fang Slash vs npc %u: %d/1000 hits (min=%d max=%d, bad_range=%d)\n",
           OSRS_NPC_DEFS[w->combat.npc[npc].def].npc_id, hits, gm.min_hit, gm.max_hit, out_of_range);
    CHECK("Fang Slash does NOT hit 1000/1000 and all hits lie in [min_hit, max_hit]", hits > 100 && hits < 900 && out_of_range == 0);
    sim_free(s);
}

static void test_self_hit_immediate_death_and_saves(void) {
    printf("6. w_self_hit immediate death & low-HP triggers\n");
    Sim* s = sim_new(1, 106);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);
    world_skill_set_level(&a->p, OSRS_SKILL_HITPOINTS, 50);
    a->p.current[OSRS_SKILL_HITPOINTS] = 5;
    w_self_hit(w, 0, 5);
    CHECK("w_self_hit to 0 HP enters WORLD_LIFE_DYING immediately (no 0-HP alive tick)",
          a->p.current[OSRS_SKILL_HITPOINTS] == 0 && a->c.life == WORLD_LIFE_DYING && w->tally[0].deaths == 1);

    /* Phoenix necklace save when left alive at <= 20% HP */
    a->c.life = WORLD_LIFE_ALIVE;
    a->p.current[OSRS_SKILL_HITPOINTS] = 15;
    a->worn.obj[OSRS_WEARPOS_FRONT] = WORLD_PHOENIX_NECKLACE_OBJ;
    a->worn.count[OSRS_WEARPOS_FRONT] = 1;
    w_self_hit(w, 0, 5); /* drops to 10 = 20% of 50 -> Phoenix procs and heals +15 */
    CHECK("w_self_hit leaving alive at <=20% HP procs Phoenix necklace",
          a->c.life == WORLD_LIFE_ALIVE && a->p.current[OSRS_SKILL_HITPOINTS] > 10 && a->worn.obj[OSRS_WEARPOS_FRONT] == OSRS_OBJ_NONE);

    /* Redemption save when left alive at < 10% HP */
    world_skill_set_level(&a->p, OSRS_SKILL_PRAYER, 40);
    a->p.current[OSRS_SKILL_HITPOINTS] = 6;
    a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_REDEMPTION);
    w_self_hit(w, 0, 2); /* drops to 4 < 5 (10% of 50) -> Redemption heals +10, drains prayer */
    CHECK("w_self_hit leaving alive <10% HP procs Redemption",
          a->c.life == WORLD_LIFE_ALIVE && a->p.current[OSRS_SKILL_HITPOINTS] == 14 && a->p.current[OSRS_SKILL_PRAYER] == 0);
    sim_free(s);
}

static void test_same_slot_equip_drop_guard(void) {
    printf("7. same-slot EQUIP + DROP guard\n");
    Sim* s = sim_new(1, 107);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);
    uint16_t sword_a = fx_normal_obj("bronze_sword");
    uint16_t sword_b = fx_normal_obj("iron_sword");
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = sword_a;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    osrs_obj_inv_add(&a->inv, sword_b, 1);
    uint8_t eq_iop = 0;
    for (uint8_t op = 1; op <= 5; op++) if (world_iop_equips(sword_b, op)) { eq_iop = op; break; }
    CHECK("found equip iop for iron_sword", eq_iop != 0);
    WorldInput in[1] = {{0}};
    in[0].held_iop[0] = eq_iop;
    in[0].held_slot[0] = 0;
    in[0].inv_op = WORLD_INV_DROP;
    in[0].inv_slot = 0;
    sim_step(s, in);
    CHECK("EQUIP(slot 0) + DROP(slot 0) equips iron_sword and does NOT drop swapped bronze_sword",
          a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == sword_b && a->inv.obj[0] == sword_a && w->tally[0].drops == 0);
    sim_free(s);
}

static void test_cross_life_skill_leaks(void) {
    printf("8. cross-life skill state leaks\n");
    Sim* s = sim_new(1, 108);
    World* w = s->w;
    WskAgent* sa = &w->skill->agents[0];
    WsoAgent* oa = &w->skill->other->agents[0];
    sa->menu_n = 3;
    sa->gather_count = 7;
    sa->last_op_tick = 999;
    sa->node_src = 42;
    oa->course = 5;
    oa->course_step = 4;
    oa->home_cast = 1234;
    oa->lap_untagged = 1;
    WorldAccount fresh = world_account_fresh();
    world_account_login(w, 0, &fresh, &s->e.banks[0]);
    CHECK("world_account_login zeroes both WskAgent and WsoAgent cleanly",
          sa->menu_n == 0 && sa->gather_count == 0 && sa->last_op_tick == 0 && sa->node_src == WORLD_NONE32 &&
          sa->fac.kind == WORLD_TARGET_NONE && oa->course == 0 && oa->course_step == 0 && oa->home_cast == 0 && oa->lap_untagged == 0);
    sim_free(s);
}

/* Run the real death delays: a skull valid for only one more tick must still affect this death. */
static void grave_death(Sim* s, int skulled) {
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    a->c.skull_until = w->tick + skulled;
    w_self_hit(w, 0, a->p.current[OSRS_SKILL_HITPOINTS]);
    WorldInput idle = {0};
    for (int i = 0; i < 6; i++) sim_step(s, &idle);
    CHECK("death delays end with a living, unskulled player", a->c.life == WORLD_LIFE_ALIVE && !a->c.skull_until);
}

static void test_death_protection(void) {
    Sim* s = sim_new(1, 142);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    world_agent_place(w, 0, 3200, 3240, 0);
    uint16_t logs = fx_normal_obj("logs");
    CHECK("ordinary valuables, bond, clue box and open bag", osrs_obj_inv_add(&a->inv, logs, 4) &&
          osrs_obj_inv_add(&a->inv, 13190, 1) && osrs_obj_inv_add(&a->inv, 12789, 1) && osrs_obj_inv_add(&a->inv, 22586, 1));
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 10148;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_FRONT] = 30638;
    a->worn.count[OSRS_WEARPOS_FRONT] = 1;
    grave_death(s, 0);
    CHECK("automatic keepers and destroyed items use none of the three slots", osrs_obj_inv_count(&a->inv, logs) == 3 &&
          osrs_obj_inv_count(&a->inv, 13190) == 1 && osrs_obj_inv_free_slots(&a->inv) == OSRS_INVENTORY_SIZE - 4 &&
          a->worn.obj[OSRS_WEARPOS_FRONT] == 30638 && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
    CHECK("only the fourth log reaches the grave", g->n == 1 && g->obj[0] == logs && g->count[0] == 1);
    world_skill_set_level(&a->p, OSRS_SKILL_PRAYER, 25);
    WorldInput prayer = {.if_op = WORLD_IF_BUTTON, .button = WORLD_BUTTON_PRAYER + OSRS_PRAYER_PROTECT_ITEM};
    sim_step(s, &prayer);
    CHECK("clue box outranks ordinary logs", osrs_obj_inv_add(&a->inv, 12789, 1));
    grave_death(s, 1);
    CHECK("Protect Item skips the box and bond even when skulled", osrs_obj_inv_count(&a->inv, logs) == 1 &&
          osrs_obj_inv_count(&a->inv, 13190) == 1 && !osrs_obj_inv_count(&a->inv, 12789) &&
          a->worn.obj[OSRS_WEARPOS_FRONT] == 30638);
    sim_free(s);

    s = sim_new(1, 143);
    w = s->w;
    a = &w->agents[0];
    world_agent_place(w, 0, 3200, 3240, 0);
    CHECK("PvM exemptions and forced losses", osrs_obj_inv_add(&a->inv, 13116, 1) && osrs_obj_inv_add(&a->inv, 25781, 1) &&
          osrs_obj_inv_add(&a->inv, 13192, 1) && osrs_obj_inv_add(&a->inv, 13660, 1) && osrs_obj_inv_add(&a->inv, 11941, 1));
    grave_death(s, 1);
    CHECK("skull leaves only automatic protections and no recovery credit", osrs_obj_inv_count(&a->inv, 13116) &&
          osrs_obj_inv_count(&a->inv, 25781) && osrs_obj_inv_count(&a->inv, 13192) &&
          osrs_obj_inv_free_slots(&a->inv) == OSRS_INVENTORY_SIZE - 3 && !w->combat.graves[0].n &&
          !w->combat.graves[0].value && !w->combat.offices[0].n && !w->tally[0].grave_chargeable);
    CHECK("clue box before service death", osrs_obj_inv_add(&a->inv, 12789, 1));
    a->c.skull_until = w->tick + 1;
    world_retrieval_store(w, 0, WORLD_RETRIEVAL_ZULRAH, 0);
    CHECK("service gives no automatic extras and does not store destroyed items",
          osrs_obj_inv_free_slots(&a->inv) == OSRS_INVENTORY_SIZE && w->combat.retrieval && w->combat.retrieval[0].n == 3 &&
          w->combat.retrieval[0].obj[2] == 13192);
    sim_free(s);

    s = sim_new(2, 144);
    w = s->w;
    a = &w->agents[0];
    uint32_t tile = osrs_world_pack_tile(3093, 3540, 0);
    world_agent_place(w, 0, 3093, 3540, 0);
    WorldInput idle[2] = {0};
    sim_step(s, idle);
    CHECK("PvP exceptions and a real killer drop", osrs_obj_inv_put(&a->inv, 13116, 37) == 0 &&
          osrs_obj_inv_add(&a->inv, 12791, 1) && osrs_obj_inv_add(&a->inv, 12789, 1) &&
          osrs_obj_inv_add(&a->inv, 13190, 1) && osrs_obj_inv_add(&a->inv, logs, 1));
    a->c.last_pvp_hit = w->tick;
    world_pvp_damage_add(w, 0, 1, 10);
    a->c.skull_until = w->tick + 1;
    w_self_hit(w, 0, a->p.current[OSRS_SKILL_HITPOINTS]);
    for (int i = 0; i < 6; i++) sim_step(s, idle);
    g = &w->combat.graves[0];
    CHECK("only the bonecrusher goes to the grave with charges intact", g->n == 1 && g->obj[0] == 13116 && g->vars[0] == 37);
    CHECK("only bond survives; destroyed items give the killer neither loot nor coins",
          osrs_obj_inv_count(&a->inv, 13190) && osrs_obj_inv_free_slots(&a->inv) == OSRS_INVENTORY_SIZE - 1 &&
          world_obj_find(w, tile, logs, 1) != WORLD_NONE16 && world_obj_find(w, tile, 12789, 1) == WORLD_NONE16 &&
          world_obj_find(w, tile, 12791, 1) == WORLD_NONE16 && world_obj_find(w, tile, WORLD_OBJ_COINS, 1) == WORLD_NONE16);
    sim_free(s);
}

static void test_repeated_graves(void) {
    Sim* s = sim_new(1, 110);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    WorldOffice* o = &w->combat.offices[0];
    uint32_t tile = osrs_world_pack_tile(3200, 3240, 0);
    world_agent_place(w, 0, 3200, 3240, 0);
    uint16_t resources[] = {fx_normal_obj("stafforb"), fx_normal_obj("blankrune_high"), fx_normal_obj("dragon_bones"),
                            fx_normal_obj("iron_ore"), fx_normal_obj("plank_mahogany")};
    uint16_t shark = fx_normal_obj("shark"), potion = fx_normal_obj("4doseprayerrestore");
    uint16_t note = osrs_obj_cert_link(resources[2]), sword = fx_normal_obj("bronze_sword");
    for (int i = 0; i < 5; i++) CHECK("resource added", osrs_obj_inv_add(&a->inv, resources[i], 1));
    CHECK("supplies and notes added", osrs_obj_inv_add(&a->inv, shark, 1) && osrs_obj_inv_add(&a->inv, potion, 1) &&
          osrs_obj_inv_add(&a->inv, note, 60));
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = sword;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    grave_death(s, 1);
    CHECK("first grave includes supplies and resources; nothing protected by a skull expiring during the animation",
          g->tile == tile && g->n == 9 && !o->n && osrs_obj_inv_free_slots(&a->inv) == OSRS_INVENTORY_SIZE);
    CHECK("second inventory of resources", osrs_obj_inv_add(&a->inv, resources[2], 2));
    grave_death(s, 1);
    CHECK("only old unnoted resources moved to the Office", o->n == 5 && !memcmp(o->obj, resources, sizeof(resources)) &&
          g->tile == tile && g->n == 4 && g->obj[2] == resources[2] && g->obj[3] == resources[2]);
    CHECK("settlement preserves old inventory positions, unknown worn position and incoming positions",
          g->obj[0] == note && g->count[0] == 60 && g->inv_slot[0] == 8 && g->obj[1] == sword && !g->inv_slot[1] &&
          g->inv_slot[2] == 1 && g->inv_slot[3] == 2);
    uint16_t food = world_obj_find(w, tile, shark, 0), drink = world_obj_find(w, tile, potion, 0);
    CHECK("settled food and potions drop privately for one hour at the original grave",
          food != WORLD_NONE16 && drink != WORLD_NONE16 && w->objs[food].public_tick == WORLD_NONE32 &&
          w->objs[drink].public_tick == WORLD_NONE32 && w->objs[food].despawn_tick == w->tick + 6000 &&
          w->objs[drink].despawn_tick == w->tick + 6000);
    grave_death(s, 0);
    CHECK("removals alone refresh the remaining grave", g->n == 2 && o->n == 7 && g->started_tick == w->tick &&
          g->expire_tick == w->tick + WORLD_GRAVE_TICKS);
    uint32_t start = g->started_tick, end = g->expire_tick;
    world_agent_place(w, 0, 3093, 3540, 0);
    CHECK("Wilderness supplies", osrs_obj_inv_add(&a->inv, shark, 1) && osrs_obj_inv_add(&a->inv, potion, 1) &&
          osrs_obj_inv_add(&a->inv, OSRS_OBJ_PHOENIX_NECKLACE, 1));
    grave_death(s, 1);
    CHECK("deleted Wilderness supplies neither move nor renew the grave", g->n == 2 && g->tile == tile &&
          g->started_tick == start && g->expire_tick == end && osrs_obj_inv_free_slots(&a->inv) == OSRS_INVENTORY_SIZE);
    world_agent_place(w, 0, 3093, 3540, 0);
    CHECK("another stack of notes", osrs_obj_inv_add(&a->inv, note, 12));
    grave_death(s, 1);
    CHECK("a PvM Wilderness stack merge moves and renews the grave even though its slot count is unchanged",
          g->tile == osrs_world_pack_tile(3093, 3540, 0) && g->n == 2 && g->count[0] == 72 && g->inv_slot[0] == 1 &&
          g->started_tick == w->tick && g->expire_tick == w->tick + WORLD_GRAVE_TICKS);
    sim_free(s);

    s = sim_new(1, 111);
    w = s->w;
    a = &w->agents[0];
    g = &w->combat.graves[0];
    o = &w->combat.offices[0];
    uint16_t logs = fx_normal_obj("logs");
    world_agent_place(w, 0, 2834, 3335, 0);
    CHECK("first inventory", osrs_obj_inv_add(&a->inv, logs, 28));
    grave_death(s, 0);
    CHECK("an expired skull protects three units", g->n == 25 && osrs_obj_inv_count(&a->inv, logs) == 3);
    world_agent_place(w, 0, 3200, 3240, 0);
    CHECK("second inventory", osrs_obj_inv_add(&a->inv, logs, 10));
    grave_death(s, 0);
    CHECK("Entrana grave moves to the new death; incoming copies not culled", g->tile == tile && g->n == 35 && !o->n);
    CHECK("third inventory", osrs_obj_inv_add(&a->inv, logs, 2));
    grave_death(s, 0);
    CHECK("35 prior logs become 28 plus 2 new logs; the Office has 7", g->tile == tile && g->n == 30 && o->n == 7 &&
          o->obj[6] == logs && g->inv_slot[28] == 4 && g->inv_slot[29] == 5);
    sim_free(s);
}

static void test_grave_capacity(void) {
    Sim* s = sim_new(1, 113);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    WorldOffice* o = &w->combat.offices[0];
    world_agent_place(w, 0, 3200, 3240, 0);
    uint16_t stock[] = {fx_normal_obj("logs"), fx_normal_obj("hammer"), fx_normal_obj("iron_sword"),
                        fx_normal_obj("tinderbox"), fx_normal_obj("steel_sword")};
    for (int i = 0; i < 5; i++) {
        CHECK("load distinct ordinary items", osrs_obj_inv_add(&a->inv, stock[i], i == 4 ? 8 : 28));
        grave_death(s, 1);
    }
    uint32_t start = g->started_tick, end = g->expire_tick;
    uint16_t whip = fx_normal_obj("abyssal_whip");
    CHECK("next loss overflows the grave", g->n == 120 && !o->n && osrs_obj_inv_add(&a->inv, whip, 1));
    grave_death(s, 1);
    CHECK("Office-only loss cannot refresh or count as a chargeable grave", g->n == 120 && g->started_tick == start &&
          g->expire_tick == end && !w->tally[0].grave_chargeable && o->n == 1 && o->obj[0] == whip &&
          o->value == wm_liquidation_value(whip) - world_death_value(whip) / 20);
    g->expire_tick = w->tick + 1;
    WorldInput idle = {0};
    sim_step(s, &idle);
    sim_step(s, &idle);
    CHECK("natural expiry transfers once and discards entries beyond Office capacity",
          !g->n && !g->value && o->n == 120 && o->obj[119] == stock[4] && w->tally[0].grave_expiries == 1);
    sim_free(s);
}

static void test_mixed_grave_rates(void) {
    Sim* s = sim_new(1, 114);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    uint16_t bow = fx_normal_obj("dragonhunter_xbow"), note = osrs_obj_cert_link(bow);
    /* Existing learning-death grave. A subsequent ordinary death must not inherit that rate,
       nor should collecting the regular item first lower the cap on what is left. */
    world_agent_place(w, 0, 3200, 3240, 0);
    w->combat.has_grave = 1;
    g->n = 2;
    g->tile = osrs_world_pack_tile(3200, 3240, 0);
    g->started_tick = w->tick;
    g->expire_tick = w->tick + WORLD_GRAVE_TICKS;
    g->discounted_cap = 1;
    g->discount_quarter[0] = g->discount_quarter[1] = 1;
    g->obj[0] = bow, g->count[0] = 1;
    g->obj[1] = note, g->count[1] = 6;
    world_store_revalue(w, 0);
    CHECK("discounted combined cap", world_grave_fee(g, NULL) == 125000);
    CHECK("matching note at regular price", osrs_obj_inv_add(&a->inv, note, 1));
    grave_death(s, 1);
    CHECK("notes acquired at two rates do not merge", g->n == 3 && g->obj[2] == note && !g->discount_quarter[2] &&
          g->discount_quarter[1] && world_grave_fee(g, NULL) == 275000);
    world_agent_place(w, 0, 3200, 3240, 0);
    CHECK("only notes fit", osrs_obj_inv_add(&a->inv, note, 1) && osrs_obj_inv_add(&a->inv, fx_normal_obj("logs"), 27));
    w->combat.offices[0].coffer = 275000;
    WorldInput loot = {.click = WORLD_CLICK_GRAVE};
    sim_step(s, &loot);
    CHECK("taking both stacks keeps the mixed cap on the discounted bow", osrs_obj_inv_count(&a->inv, note) == 8 &&
          g->n == 1 && g->obj[0] == bow && g->paid == 250000 && world_grave_fee(g, NULL) == 25000);
    CHECK("make room for the bow", osrs_obj_inv_del(&a->inv, fx_normal_obj("logs"), 1) == 1);
    sim_step(s, &loot);
    CHECK("same total paid as collecting all together", !g->n && !w->combat.offices[0].coffer &&
          osrs_obj_inv_count(&a->inv, bow) == 1);
    sim_free(s);
}

static void test_grave_value_and_cap(void) {
    Sim* s = sim_new(1, 112);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    WorldOffice* o = &w->combat.offices[0];
    uint16_t bow = fx_normal_obj("dragonhunter_xbow"), note = osrs_obj_cert_link(bow);
    uint16_t whip = fx_normal_obj("abyssal_whip"), logs = fx_normal_obj("logs");
    uint32_t vars = world_bp_vars(0, 0, 50);
    world_agent_place(w, 0, 3200, 3240, 0);
    world_skill_set_level(&a->p, OSRS_SKILL_PRAYER, 25);
    WorldInput prayer = {.if_op = WORLD_IF_BUTTON, .button = WORLD_BUTTON_PRAYER + OSRS_PRAYER_PROTECT_ITEM};
    sim_step(s, &prayer);
    CHECK("fee-bearing inventory", osrs_obj_inv_add(&a->inv, note, 9) && osrs_obj_inv_put(&a->inv, WORLD_BLOWPIPE_OBJ, vars) == 1 &&
          osrs_obj_inv_add(&a->inv, whip, 1));
    grave_death(s, 1);
    CHECK("Protect Item keeps one unit, not the entire most valuable stack", osrs_obj_inv_count(&a->inv, note) == 1 &&
          g->n == 3 && g->obj[0] == note && g->count[0] == 8 && w->tally[0].grave_chargeable == 1);
    uint64_t gear = world_obj_value(WORLD_BLOWPIPE_OBJ, vars) + wm_liquidation_value(whip);
    CHECK("store wealth uses liquidation values, not protection prices, less the single cap",
          g->value == (uint64_t)8 * wm_liquidation_value(note) + gear - 500000);
    world_agent_place(w, 0, 3200, 3240, 0);
    o->coffer = 500000;
    CHECK("only the notes fit", osrs_obj_inv_add(&a->inv, logs, 27));
    WorldInput loot = {.click = WORLD_CLICK_GRAVE};
    sim_step(s, &loot);
    CHECK("partial loot pays the cap and leaves charged gear worth its full liquidation value",
          !o->coffer && osrs_obj_inv_count(&a->inv, note) == 9 && g->n == 2 && g->paid == 500000 && g->value == gear &&
          g->inv_slot[0] == 2 && g->vars[0] == vars && world_grave_fee(g, NULL) == 0);
    osrs_obj_inv_clear(&a->inv);
    uint32_t end = g->expire_tick;
    grave_death(s, 0);
    CHECK("unladen death cannot renew or re-bill the old gear", g->expire_tick == end && g->paid == 500000 &&
          g->value == gear && w->tally[0].grave_chargeable == 1);
    CHECK("new noted losses", osrs_obj_inv_add(&a->inv, note, 2));
    grave_death(s, 1);
    CHECK("a new loss resets the cap and charges per noted unit", g->n == 3 && !g->paid && g->started_tick == w->tick &&
          world_grave_fee(g, NULL) == 211000 && w->tally[0].grave_chargeable == 2);

    /* A last free Office slot takes the blowpipe. A later note still merges into its existing stack. */
    world_office_add(w, 0, note, 1, 0);
    for (int i = 1; i < WORLD_OFFICE_SLOTS - 1; i++) world_office_add(w, 0, logs, 1, 0);
    uint64_t unit_fee = world_death_value(bow) / 20;
    uint64_t blowpipe_fee = world_death_value_vars(WORLD_BLOWPIPE_OBJ, vars) / 20;
    CHECK("early transfer preview excludes deleted gear and old Office items", world_grave_transfer_fee(w, 0) == blowpipe_fee + 2 * unit_fee);
    world_grave_transfer(w, 0);
    CHECK("early transfer preserves surviving charges and merged notes, not the overflow or an expiry event",
          !g->n && !g->value && !g->paid && !w->tally[0].grave_expiries && o->n == WORLD_OFFICE_SLOTS &&
          o->obj[WORLD_OFFICE_SLOTS - 1] == WORLD_BLOWPIPE_OBJ && o->vars[WORLD_OFFICE_SLOTS - 1] == vars &&
          o->obj[0] == note && o->count[0] == 3 && world_office_fee(o, NULL) == blowpipe_fee + 3 * unit_fee);
    CHECK("Office wealth is net of fees on surviving units", o->value == (uint64_t)3 * wm_liquidation_value(note) +
          (WORLD_OFFICE_SLOTS - 2) * (uint64_t)wm_liquidation_value(logs) + world_obj_value(WORLD_BLOWPIPE_OBJ, vars) -
          blowpipe_fee - 3 * unit_fee);
    sim_free(s);
}

static void test_parity_fixes(void) {
    printf("9. combat, death & skill parity\n");
    Sim* s = sim_new(1, 109);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);

    /* 9b: death respawn restores special_energy=100, clears frozen_until=0, zeroes prayer_drain_counter=0 */
    a->p.special_energy = 25;
    a->frozen_until = w->tick + 20;
    a->p.prayer_drain_counter = 55;
    world_death_respawn(w, 0);
    CHECK("9b. death respawn restores spec=100, frozen_until=0, prayer_drain_counter=0",
          a->p.special_energy == 100 && a->frozen_until == 0 && a->p.prayer_drain_counter == 0);

    /* 9c: Eclipse Atlatl uses str prayer (Piety) not rng prayer (Rigour) for max hit */
    world_skill_set_level(&a->p, OSRS_SKILL_RANGED, 99);
    world_skill_set_level(&a->p, OSRS_SKILL_STRENGTH, 99);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 29000; /* Eclipse atlatl */
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    WorldWorn worn = world_worn(a);
    a->c.prayers_on = 0;
    WorldGearRollMod base_m = world_gear_ranged_mod(w, a, worn.b, FIGHT_STYLE_RAPID, 0, 0, 0, 0);
    a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_RIGOUR);
    WorldGearRollMod rng_m = world_gear_ranged_mod(w, a, worn.b, FIGHT_STYLE_RAPID, 0, 0, 0, 0);
    a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PIETY);
    WorldGearRollMod str_m = world_gear_ranged_mod(w, a, worn.b, FIGHT_STYLE_RAPID, 0, 0, 0, 0);
    CHECK("9c. Eclipse Atlatl max_hit scales with Piety (str) and NOT Rigour (rng)",
          rng_m.max_hit == base_m.max_hit && str_m.max_hit > base_m.max_hit);
    a->c.prayers_on = 0;

    /* 9d: Aggression tolerance rotates tol_r2 = tol_r1 */
    uint32_t t1 = osrs_world_pack_tile(3200, 3200, 0);
    uint32_t t2 = osrs_world_pack_tile(3250, 3200, 0);
    a->c.tol_r1 = a->c.tol_r2 = t1;
    a->c.tol_start = 10;
    w->tick = 50;
    a->p.x = 3250; a->p.y = 3200; a->plane = 0;
    world_tolerance_update(w, a);
    CHECK("9d. leaving both regions rotates tol_r2 = old tol_r1 and sets tol_r1 = new tile",
          a->c.tol_r1 == t2 && a->c.tol_r2 == t1 && a->c.tol_start == 50);
    w->tick = 80;
    a->p.x = 3200; a->p.y = 3200;
    world_tolerance_update(w, a);
    CHECK("9d. returning to tol_r2 keeps tol_start unchanged", a->c.tol_start == 50);

    /* 9e: Ranged arrow pickup auto-equips into quiver even with full inventory, and overflows past INT32_MAX */
    uint16_t arrow = fx_normal_obj("bronze_arrow");
    uint16_t hammer = fx_normal_obj("hammer");
    osrs_obj_inv_clear(&a->inv);
    while (osrs_obj_inv_free_slots(&a->inv) > 0) osrs_obj_inv_add(&a->inv, hammer, 1);
    a->worn.obj[OSRS_WEARPOS_QUIVER] = arrow;
    a->worn.count[OSRS_WEARPOS_QUIVER] = 10;
    uint32_t ptile = osrs_world_pack_tile(3222, 3218, 0);
    uint16_t oid = world_obj_add(w, arrow, 5, ptile, 0, 100, 300);
    WorldTarget take_t = {.tile = ptile, .handle = oid, .type = arrow, .kind = WORLD_TARGET_OBJ, .op = 3};
    world_script_obj_take(w, 0, &take_t);
    CHECK("9e. arrow pickup auto-equips into quiver with full inventory",
          a->worn.count[OSRS_WEARPOS_QUIVER] == 15 && w->objs[oid].obj == OSRS_OBJ_NONE);
    osrs_obj_inv_del(&a->inv, hammer, 1);
    a->worn.count[OSRS_WEARPOS_QUIVER] = OSRS_OBJ_STACK_LIMIT - 2;
    oid = world_obj_add(w, arrow, 5, ptile, 0, 100, 300);
    take_t.handle = oid;
    world_script_obj_take(w, 0, &take_t);
    CHECK("9e. arrow pickup respects INT32_MAX and overflows remainder into inv",
          a->worn.count[OSRS_WEARPOS_QUIVER] == OSRS_OBJ_STACK_LIMIT && osrs_obj_inv_count(&a->inv, arrow) == 3);

    /* 9f: Runecraft tiaras enable op==1 on Mysterious Ruins */
    uint16_t air_ruins_def = osrs_world_def_of_cache_id(&S, SKILL_RUINS[0].ruins_loc);
    WorldTarget ru_t = {.type = air_ruins_def, .kind = WORLD_TARGET_LOC, .op = 1};
    CHECK("9f. Mysterious Ruins op==1 binds WSO_S_RUINS", world_skill_other_target_script(w, &ru_t, WORLD_TRIGGER_OP) == WSO_S_RUINS);
    world_agent_place(w, 0, 3129, 3405, 0);
    a->worn.obj[OSRS_WEARPOS_HAT] = OSRS_OBJ_NONE;
    wso_ruins(w, 0, &ru_t);
    CHECK("9f. op==1 without tiara stays outside", a->p.x == 3129 && a->p.y == 3405);
    a->worn.obj[OSRS_WEARPOS_HAT] = 5527; /* tiara_air */
    wso_ruins(w, 0, &ru_t);
    CHECK("9f. op==1 wearing Air tiara enters Air Altar",
          osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane) == SKILL_RUINS[0].enter);
    world_agent_place(w, 0, 3129, 3405, 0);
    a->worn.obj[OSRS_WEARPOS_HAT] = 26804; /* tiara_elemental */
    wso_ruins(w, 0, &ru_t);
    CHECK("9f. op==1 wearing Elemental tiara enters Air Altar",
          osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane) == SKILL_RUINS[0].enter);

    /* 9g: 7 Farming patches with op2 only (patch 52 + CoX herb patches) bind op==2 */
    uint16_t p52_def = sim_content.other->farm->patches[52].def;
    uint16_t cox_def = osrs_world_def_of_cache_id(&S, 29765);
    uint16_t norm_def = sim_content.other->farm->patches[0].def;
    WorldTarget ft52 = {.type = p52_def, .kind = WORLD_TARGET_LOC, .op = 2};
    WorldTarget ftcox = {.type = cox_def, .kind = WORLD_TARGET_LOC, .op = 2};
    WorldTarget ftnorm = {.type = norm_def, .kind = WORLD_TARGET_LOC, .op = 2};
    CHECK("9g. patch 52 and CoX herb patch bind op==2 to WSO_S_FARM_OP",
          world_skill_other_target_script(w, &ft52, WORLD_TRIGGER_OP) == WSO_S_FARM_OP &&
          world_skill_other_target_script(w, &ftcox, WORLD_TRIGGER_OP) == WSO_S_FARM_OP);
    CHECK("9g. normal farming patch with op1=Rake does not duplicate onto op==2",
          world_skill_other_target_script(w, &ftnorm, WORLD_TRIGGER_OP) == WORLD_SCRIPT_NONE);
    sim_free(s);
}

static void test_telemetry_fixes(void) {
    printf("10. telemetry fixes\n");
    Sim* s = sim_new(1, 110);
    World* w = s->w;
    w->tally[0].teleports = 0;
    world_agent_place(w, 0, 3222, 3218, 0);
    world_death_respawn(w, 0);
    /* Force walk step */
    w->agents[0].cold->force_dest = osrs_world_pack_tile((uint32_t)(w->agents[0].p.x - 1), (uint32_t)w->agents[0].p.y, 0);
    w->agents[0].cold->force_script = WORLD_SCRIPT_NONE;
    world_script_force_walk(w, 0, &WORLD_NO_TARGET, 0);
    CHECK("10a. place, death respawn, and force_walk do NOT increment teleports", w->tally[0].teleports == 0);
    /* Real teleport (wso_jump) */
    wso_jump(w, 0, osrs_world_pack_tile(3222, 3218, 0));
    CHECK("10a. real teleport (wso_jump) increments teleports", w->tally[0].teleports == 1);

    /* 10b: dropped_gp uses wm_liquidation_value */
    uint16_t item = 0;
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++) {
        uint16_t o = WM_ITEMS[i].obj;
        if (wm_liquidation_value(o) > 0 && wm_liquidation_value(o) != (uint32_t)osrs_obj_value(o)) {
            item = o;
            break;
        }
    }
    CHECK("found item where wm_liquidation_value != osrs_obj_value", item != 0);
    osrs_obj_inv_clear(&w->agents[0].inv);
    osrs_obj_inv_add(&w->agents[0].inv, item, 1);
    w->agents[0].delay_state = WORLD_DELAY_NONE;
    w->tally[0].dropped_gp = 0;
    WorldInput in[1] = {{.inv_op = WORLD_INV_DROP, .inv_slot = 0}};
    sim_step(s, in);
    CHECK("10b. dropped_gp uses wm_liquidation_value", w->tally[0].dropped_gp == wm_liquidation_value(item));
    sim_free(s);
}

int main(void) {
    sim_open(osrs_world_bin_path());

    test_infinite_shop_stock();
    test_bank_ghost_slot();
    test_ge_default_price_and_collect_tally();
    test_shop_wealth_exploit_closed();
    test_fang_slash_accuracy();
    test_self_hit_immediate_death_and_saves();
    test_same_slot_equip_drop_guard();
    test_cross_life_skill_leaks();
    test_death_protection();
    test_repeated_graves();
    test_grave_capacity();
    test_grave_value_and_cap();
    test_mixed_grave_rates();
    test_parity_fixes();
    test_telemetry_fixes();

    sim_close();
    return osrs_test_summary();
}
