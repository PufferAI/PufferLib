/* Regression suite for v7 obs, action-space, mask, and compass fixes in world_obs.h. */
#include "ocean/osrs/tests/world_heads_fixture.h"

static void reset_agent(int x, int y, int plane) {
    osrs_obj_inv_clear(&AG->inv);
    for (int k = 0; k < OSRS_WORN_SLOTS; k++) AG->worn.obj[k] = OSRS_OBJ_NONE, AG->worn.count[k] = 0;
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    AG->modal = WORLD_MODAL_NONE;
    AG->c.prayers = 0;
    AG->c.spec_obj = OSRS_OBJ_NONE;
    AG->c.pvn_last = 0;
    AG->c.pvp_last = 0;
    AG->c.in_n = 0;
    AG->ix = WORLD_NO_TARGET;
    AG->delay_state = WORLD_DELAY_NONE;
    AG->queue_n = 0;
    memset(&AG->slayer, 0, sizeof(AG->slayer));
    memset(&W->combat.graves[0], 0, sizeof(WorldGrave));
    for (int s = 0; s < OSRS_SKILL_COUNT; s++)
        world_skill_set_level(&AG->p, (OsrsSkill)s, s == OSRS_SKILL_HITPOINTS ? 10 : 1);
    AG->p.run_energy = OSRS_RUN_ENERGY_FULL;
    AG->move_speed = WORLD_MOVE_WALK;
    wobs_invalidate(E->obs, 0);
    place_at(x, y, plane);
}

static uint32_t find_npc_id(uint16_t id, int near_x, int near_y) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        if (W->s->npc_spawns[i].npc != id || W->npcs[i].plane != 0) continue;
        int d = world_cheb(W->npcs[i].x, W->npcs[i].y, near_x, near_y);
        if (d < best_d) best_d = d, best = i;
    }
    return best;
}

static uint16_t want_loc_def;
static int is_want_loc(uint32_t i, uint16_t def) {
    (void)i;
    return def == want_loc_def;
}

static void test_layout_invariants(void) {
    CHECK(WOBS_EXT_SKILL_JOB == WOBS_EXT_COMPASS + 24, "WOBS_EXT_SKILL_JOB right after compasses");
    CHECK(WOBS_EXT_GRAVE_COMPASS == WOBS_EXT_SKILL_JOB + 1, "WOBS_EXT_GRAVE_COMPASS right after skill job");
    CHECK(WOBS_EXT_END <= WOBS_QUEST_AT + WOBS_QUESTS, "WOBS_EXT fits in spare quest bytes (%d <= %d)", WOBS_EXT_END, WOBS_QUEST_AT + WOBS_QUESTS);
}

static void test_prayer_symmetric_cd_and_combat_window(void) {
    reset_agent(3221, 3218, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_PRAYER, 10);
    tick();

    /* Ambient Lumbridge NPCs do not trigger npc_threat or prayer_combat_ok */
    CHECK(OA->npc_threat == 0, "no npc_threat from ambient Lumbridge Men/Goblins");
    CHECK(obs()[WOBS_EXT_FLAGS + 3] == 0, "prayer_combat_ok 0 out of combat in Lumbridge");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "Thick Skin masked out of combat");

    /* Shortened combat window: pvn_last + 12 (not + 32) */
    uint32_t hit_t = W->tick;
    AG->c.pvn_last = hit_t;
    tick();
    CHECK(obs()[WOBS_EXT_FLAGS + 3] == 255, "prayer_combat_ok 255 right after pvn_last");
    while (W->tick < hit_t + 12u) tick();
    CHECK(obs()[WOBS_EXT_FLAGS + 3] == 255, "prayer_combat_ok still 255 at pvn_last + 12");
    tick();
    CHECK(obs()[WOBS_EXT_FLAGS + 3] == 0, "prayer_combat_ok drops to 0 at pvn_last + 13");

    /* Early-game (< 37 Prayer): symmetric 16t cooldown on BOTH ON and OFF kills 1-tick flick */
    AG->c.pvn_last = W->tick;
    tick();
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "Thick Skin ON unmasked in combat");
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    tick();
    CHECK(AG->c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_THICK_SKIN), "Thick Skin active");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "1-tick OFF masked during WOBS_PRAYER_CD");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_BURST_OF_STRENGTH], "other prayer ON masked during WOBS_PRAYER_CD");
    ticks(WOBS_PRAYER_CD - 2);
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "OFF still masked before WOBS_PRAYER_CD expires");
    ticks(2);
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "OFF unmasked once WOBS_PRAYER_CD expires");
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    tick();
    CHECK(!(AG->c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_THICK_SKIN)), "Thick Skin turned OFF");
    AG->c.pvn_last = W->tick;
    tick();
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "ON masked after OFF during symmetric WOBS_PRAYER_CD");
    ticks(WOBS_PRAYER_CD);
    AG->c.pvn_last = W->tick;
    tick();
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "ON unmasked after OFF cooldown expires");

    /* Protection prayers (>= 37 Prayer): still blocks 1-tick flick, allows 4-tick boss/PvP switches */
    world_skill_set_level(&AG->p, OSRS_SKILL_PRAYER, 43);
    AG->c.pvn_last = W->tick;
    tick();
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE;
    tick();
    CHECK(AG->c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE), "Protect from Melee ON");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE], "1-tick OFF blocked even at 43 Prayer");
    ticks(4);
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE], "Protect from Melee OFF allowed after 4 ticks");
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE;
    tick();
    CHECK(!(AG->c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE)), "Protect from Melee OFF");

    /* Owned non-targeting NPC does not set npc_threat */
    reset_agent(3221, 3218, 0);
    uint32_t own = world_npc_spawn_owned(W, 0, 2805, osrs_world_pack_tile(3222, 3218, 0)); /* Cow */
    tick();
    CHECK(OA->npc_threat == 0, "owned non-combat NPC does not set npc_threat");
    world_npc_owned_leave(W, own);
    tick();
}

static void test_makex_count_mask_and_skill_job(void) {
    reset_agent(3221, 3218, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_FLETCHING, 10);
    uint16_t knife = obj_named("knife"), logs = obj_named("logs"), shaft = obj_named("arrow_shaft");
    osrs_obj_inv_add(&AG->inv, knife, 1);
    osrs_obj_inv_add(&AG->inv, logs, 4);
    tick();
    CHECK(obs()[WOBS_EXT_SKILL_JOB] == 0, "WOBS_EXT_SKILL_JOB 0 when idle");

    int ks = inv_slot(knife), ls = inv_slot(logs);
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks], "knife Use unmasked when idle");
    act[WHEAD_INV] = WACT_INV_USE + ks;
    tick();
    act[WHEAD_INV] = WACT_INV_USE + ls;
    tick();
    CHECK(AG->modal == WORLD_MODAL_MAKE, "Make-X opened for knife on logs");

    CHECK(mask()[WMASK_COUNT] && mask()[WMASK_COUNT + WE_AMT_ALL + 1], "Make-X default and explicit All allowed");
    CHECK(mask()[WMASK_COUNT + WE_AMT_1 + 1] && !mask()[WMASK_COUNT + WE_AMT_5 + 1],
          "four logs allow one action but not five, even though they produce 60 shafts");
    CHECK(!mask()[WMASK_COUNT + WE_AMT_ALL_BUT_ONE + 1], "a bank-only count cannot decode to Make-All");

    /* Click with COUNT=0 (noop -> WE_AMT_ALL) and verify WOBS_EXT_SKILL_JOB + WACT_INV_USE mask */
    int wk = -1;
    for (int k = 0; k < WOBS_WIN; k++) {
        const uint8_t* r = obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
        if (r[0] + 256 * r[1] == shaft + 1) { wk = k; break; }
    }
    CHECK(wk >= 0 && mask()[WMASK_IFACE + WIF_WIN + wk], "arrow shaft slot legal in Make-X");
    act[WHEAD_IFACE] = WIF_WIN + wk;
    act[WHEAD_COUNT] = 0;
    tick();
    CHECK(AG->modal == WORLD_MODAL_NONE, "Make-X closed after start");
    CHECK(obs()[WOBS_EXT_SKILL_JOB] == 255, "WOBS_EXT_SKILL_JOB == 255 while WSK_S_JOB running");
    int any_use = 0;
    for (int i = 0; i < WOBS_INV; i++) any_use |= mask()[WMASK_INV + WACT_INV_USE + i];
    CHECK(!any_use, "all WACT_INV_USE masked while WSK_S_JOB active");

    /* Wait until all 4 logs are fletched */
    UNTIL(!osrs_obj_inv_count(&AG->inv, logs), 40);
    CHECK(!osrs_obj_inv_count(&AG->inv, logs) && osrs_obj_inv_count(&AG->inv, shaft) == 60, "all 4 logs fletched into 60 shafts via COUNT=0 default");
    CHECK(obs()[WOBS_EXT_SKILL_JOB] == 0, "WOBS_EXT_SKILL_JOB == 0 immediately when last log consumed");
    ticks(4);
    osrs_obj_inv_add(&AG->inv, logs, 1);
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + inv_slot(knife)], "WACT_INV_USE unmasked again after job finishes");
}

static void test_v6_mask_regression_fixes(void) {
    /* 1. Quest-overridden specialty-shop NPC ops must NOT be masked at 0 gp */
    int quest_shop_checked = 0;
    for (int k = 0; k < WE_NPC_BINDING_COUNT; k++) {
        if (WE_NPC_BINDINGS[k].role != WE_ROLE_SHOP) continue;
        uint16_t npc = WE_NPC_BINDINGS[k].key;
        uint8_t op = WE_NPC_BINDINGS[k].op;
        if (op < 1 || op > WOBS_OPS) continue;
        /* Find a spawned instance of this NPC */
        uint32_t sp = WORLD_NONE32;
        for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
            if (W->s->npc_spawns[i].npc == npc) { sp = i; break; }
        }
        if (sp == WORLD_NONE32) continue;
        WorldTarget nt = {.handle = sp, .type = npc, .kind = WORLD_TARGET_NPC, .op = op};
        uint16_t s_op = world_target_script(W, &nt, WORLD_TRIGGER_OP);
        if (s_op == WE_SCRIPT_SHOP || s_op == WORLD_SCRIPT_NONE) continue;
        /* This shop-bound (npc, op) is overridden by a quest or other non-shop script! */
        reset_agent(W->npcs[sp].x, W->npcs[sp].y, W->npcs[sp].plane);
        int cls = npc_class(sp, op);
        CHECK(cls != 0, "quest/non-shop override on shop NPC %u op %u (script %u) unmasked at 0 gp", npc, op, s_op);
        quest_shop_checked++;
    }
    printf("  verified %d quest/non-shop overrides on shop-bound NPCs unmasked at 0 gp\n", quest_shop_checked);
    CHECK(quest_shop_checked >= 15, "checked at least 15 quest overrides on shop NPCs (got %d)", quest_shop_checked);

    /* 2. Dual-shop NPC 1290: ops 3 (shop 375) and 4 (shop 374) checked independently */
    reset_agent(3221, 3218, 0);
    uint32_t n1290 = world_npc_spawn_owned(W, 0, 1290, osrs_world_pack_tile(3222, 3218, 0));
    tick();
    {
        WorldTarget t3 = {.handle = n1290, .type = 1290, .kind = WORLD_TARGET_NPC, .op = 3};
        WorldTarget t4 = {.handle = n1290, .type = 1290, .kind = WORLD_TARGET_NPC, .op = 4};
        const WeBinding* b3 = we_target_binding(&t3);
        const WeBinding* b4 = we_target_binding(&t4);
        CHECK(b3 && b4 && b3->shop != b4->shop, "NPC 1290 op 3 (shop %u) and op 4 (shop %u) have distinct shops",
              b3 ? b3->shop : 0, b4 ? b4->shop : 0);
        if (b3 && b4 && world_target_script(W, &t3, WORLD_TRIGGER_OP) == WE_SCRIPT_SHOP &&
            world_target_script(W, &t4, WORLD_TRIGGER_OP) == WE_SCRIPT_SHOP) {
            uint16_t only3 = OSRS_OBJ_NONE, only4 = OSRS_OBJ_NONE;
            const WsShop* s3 = &WS_SHOPS[b3->shop];
            for (uint32_t r = s3->first_row; r < s3->first_row + s3->n_rows; r++) {
                uint16_t o = WS_ROWS[r].obj;
                uint32_t price;
                if (ws_quote_sale(&W->econ->shops, b3->shop, o, W->tick, &price) && price > 0 &&
                    !ws_quote_sale(&W->econ->shops, b4->shop, o, W->tick, NULL)) { only3 = o; break; }
            }
            const WsShop* s4 = &WS_SHOPS[b4->shop];
            for (uint32_t r = s4->first_row; r < s4->first_row + s4->n_rows; r++) {
                uint16_t o = WS_ROWS[r].obj;
                uint32_t price;
                if (ws_quote_sale(&W->econ->shops, b4->shop, o, W->tick, &price) && price > 0 &&
                    !ws_quote_sale(&W->econ->shops, b3->shop, o, W->tick, NULL)) { only4 = o; break; }
            }
            CHECK(!npc_class(n1290, 3) && !npc_class(n1290, 4), "NPC 1290 both specialty shops masked at 0 gp + empty inv");
            if (only3 != OSRS_OBJ_NONE) {
                osrs_obj_inv_add(&AG->inv, only3, 1);
                tick();
                CHECK(npc_class(n1290, 3) != 0 && !npc_class(n1290, 4),
                      "NPC 1290 op 3 unmasked for shop-%u item %u while op 4 stays masked", b3->shop, only3);
                osrs_obj_inv_clear(&AG->inv);
                tick();
            }
            if (only4 != OSRS_OBJ_NONE) {
                osrs_obj_inv_add(&AG->inv, only4, 1);
                tick();
                CHECK(!npc_class(n1290, 3) && npc_class(n1290, 4) != 0,
                      "NPC 1290 op 4 unmasked for shop-%u item %u while op 3 stays masked", b4->shop, only4);
            }
        }
    }
    world_npc_owned_leave(W, n1290);
    tick();

    /* 3. Prayer Altar full-Prayer mask: loc 3863 (tai_bwo_wannai_trio) unmasked, Lumbridge altar 409 masked */
    uint16_t def_3863 = osrs_world_def_of_cache_id(W->s, 3863);
    CHECK(def_3863 != WORLD_NONE16, "found loc cache id 3863");
    if (def_3863 != WORLD_NONE16) {
        want_loc_def = def_3863;
        WorldLoc l3863 = nearest_loc(2800, 3080, 0, is_want_loc);
        CHECK(l3863.src != WORLD_NONE32, "found placed loc 3863");
        if (l3863.src != WORLD_NONE32) {
            reset_agent((int)osrs_world_tile_x(l3863.tile), (int)osrs_world_tile_y(l3863.tile), (int)osrs_world_tile_plane(l3863.tile));
            place_by_loc(l3863, 2);
            CHECK(loc_class(l3863, 1) != 0, "Tai Bwo Wannai altar loc 3863 op 1 unmasked at full Prayer");
        }
    }
    uint16_t def_409 = osrs_world_def_of_cache_id(W->s, 409);
    want_loc_def = def_409;
    WorldLoc l409 = nearest_loc(3243, 3207, 0, is_want_loc);
    reset_agent(3243, 3207, 0);
    place_by_loc(l409, 2);
    CHECK(!loc_class(l409, 1), "Lumbridge altar loc 409 op 1 still masked at full Prayer");

    /* 4. Slayer Rewards 0-point mask: allow free unlock & free unblock, mask only when no entry is ok */
    uint32_t turael = find_npc_id(WORLD_SLAYER_MASTERS[0].npc[0], 2931, 3536);
    CHECK(turael != WORLD_NONE32, "found Turael");
    reset_agent(W->npcs[turael].x, W->npcs[turael].y - 1, 0);
    CHECK(npc_class(turael, 5) != 0, "Slayer Rewards unmasked at 0 points when free unlock available");
    AG->slayer.unlocks = 1ull << 14; /* I Wildy More Slayer unlocked */
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!npc_class(turael, 5), "Slayer Rewards masked at 0 points with free unlock owned & 0 blocked tasks");
    AG->slayer.blocked[0] = 1;
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(npc_class(turael, 5) != 0, "Slayer Rewards unmasked at 0 points when a blocked task can be unblocked for free");

    /* 5. Zero-GP shop sell trap at specialty shop (Bob's Brilliant Axes, shop 65): bronze_pickaxe (0 gp sell) masked, steel_axe (>0 gp) unmasked */
    uint32_t bob = WORLD_NONE32;
    int bob_op = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && bob == WORLD_NONE32; i++) {
        uint16_t npc = W->s->npc_spawns[i].npc;
        for (int op = 1; op <= WOBS_OPS; op++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, npc, (uint8_t)op);
            if (b && b->role == WE_ROLE_SHOP && strcmp(WS_SHOP_NAMES[b->shop], "Bob's Brilliant Axes.") == 0 && W->npcs[i].plane == 0) {
                bob = i;
                bob_op = op;
                break;
            }
        }
    }
    CHECK(bob != WORLD_NONE32, "found Bob's Brilliant Axes (shop 65)");
    if (bob != WORLD_NONE32) {
        uint16_t pick = obj_named("bronze_pickaxe"), saxe = obj_named("steel_axe");
        reset_agent(W->npcs[bob].x, W->npcs[bob].y, 0);
        osrs_obj_inv_add(&AG->inv, pick, 1);
        tick();
        CHECK(!npc_class(bob, bob_op), "Bob specialty shop op masked at 0 gp with only 0-gp-sell bronze pickaxe");
        osrs_obj_inv_add(&AG->inv, saxe, 1);
        tick();
        CHECK(npc_class(bob, bob_op) != 0, "Bob specialty shop op unmasked when holding >0-gp-sell steel axe");
        act[WHEAD_PRIMARY] = npc_class(bob, bob_op);
        tick();
        UNTIL(AG->modal == WORLD_MODAL_SHOP, 15);
        CHECK(AG->modal == WORLD_MODAL_SHOP, "Bob's Brilliant Axes opened");
        CHECK(!mask()[WMASK_IFACE + WIF_INV + inv_slot(pick)], "0-gp bronze pickaxe sell masked in specialty shop modal");
        CHECK(mask()[WMASK_IFACE + WIF_INV + inv_slot(saxe)], ">0-gp steel axe sell unmasked in specialty shop modal");
    }
}

static void test_compasses_pos_and_grave(void) {
    /* 1. Lumbridge fresh spawn (3221, 3218, 0) with starter small_fishing_net */
    reset_agent(3221, 3218, 0);
    uint16_t net = obj_named("net"), fly_rod = obj_named("fly_fishing_rod"), feather = obj_named("feather");
    osrs_obj_inv_add(&AG->inv, net, 1);
    tick();
    const uint8_t* fc = obs() + WOBS_EXT_COMPASS + 4 * 3;
    printf("  Lumbridge Lv1+net Fishing compass: dx=%u dy=%u dist_log8=%u\n", fc[0], fc[1], fc[2]);
    CHECK(fc[1] < 128 && fc[2] > 0, "Lumbridge Lv1+net Fishing compass points SOUTH to Lumbridge Swamp shrimp spot (dy=%u)", fc[1]);

    /* Switch to Lv20 + fly fishing rod + feathers -> should point to river fly spot (NE/N, dy > 128) */
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_add(&AG->inv, fly_rod, 1);
    osrs_obj_inv_add(&AG->inv, feather, 10);
    world_skill_set_level(&AG->p, OSRS_SKILL_FISHING, 20);
    tick();
    fc = obs() + WOBS_EXT_COMPASS + 4 * 3;
    printf("  Lumbridge Lv20+flyrod Fishing compass: dx=%u dy=%u dist_log8=%u\n", fc[0], fc[1], fc[2]);
    CHECK(fc[1] > 128 && fc[2] > 0, "Lumbridge Lv20+flyrod Fishing compass points NORTH/NE to river spot (dy=%u)", fc[1]);

    /* 2. Quest compass at Lumbridge fresh spawn with NO active quests falls back to startable Lumbridge quest NPC */
    const uint8_t* qc = obs() + WOBS_EXT_COMPASS + 7 * 3;
    printf("  Lumbridge fresh spawn Quest compass (startable fallback): dx=%u dy=%u dist_log8=%u\n", qc[0], qc[1], qc[2]);
    CHECK(qc[0] != 0 || qc[1] != 0 || qc[2] != 0, "Quest compass populated at fresh spawn via startable fallback");
    CHECK(qc[2] < wobs_log8_u64(E->obs->st, 128), "Quest compass points to nearby Lumbridge startable quest (dist_log8=%u)", qc[2]);

    /* 3. Underground compass at Edgeville Dungeon (3110, 9840, 0) and a cold Bank lookup at (3200, 9800, 0) */
    {
        uint8_t out_ug[3] = {0};
        WobsCompassCache cache = {0};
        const WobsNavSoA* banks = &E->obs->st->nav_soa[0];
        wobs_write_compass_soa_cached(E->obs->st, &cache, 3200, 9800, 0, 0, banks, 0, (uint16_t)banks->n, out_ug);
        CHECK(out_ug[2] < wobs_log8_u64(E->obs->st, 4000), "Bank at (3200,9800,p0) stays underground (dist_log8=%u)", out_ug[2]);
    }
    reset_agent(3110, 9840, 0);
    osrs_obj_inv_add(&AG->inv, net, 1);
    tick();
    const char* cnames[8] = {"Bank", "GE", "Furnace", "Anvil", "Fishing", "Shop", "Slayer", "Quest"};
    uint8_t dist_4000 = wobs_log8_u64(E->obs->st, 4000);
    for (int c = 0; c < 8; c++) {
        const uint8_t* cp = obs() + WOBS_EXT_COMPASS + c * 3;
        printf("  Underground (3110,9840) compass %d (%s): dx=%u dy=%u dist_log8=%u\n", c, cnames[c], cp[0], cp[1], cp[2]);
    }
    /* Categories that have underground anchors (Bank, Furnace, Anvil, Shop, Quest) must pick underground (< 4000 tiles), not surface 6312 tiles south */
    CHECK(obs()[WOBS_EXT_COMPASS + 0 * 3 + 2] < dist_4000, "Underground Bank compass stays underground (dist_log8=%u < %u)",
          obs()[WOBS_EXT_COMPASS + 0 * 3 + 2], dist_4000);
    CHECK(obs()[WOBS_EXT_COMPASS + 2 * 3 + 2] < dist_4000, "Underground Furnace compass stays underground (dist_log8=%u < %u)",
          obs()[WOBS_EXT_COMPASS + 2 * 3 + 2], dist_4000);
    CHECK(obs()[WOBS_EXT_COMPASS + 3 * 3 + 2] < dist_4000, "Underground Anvil compass stays underground (dist_log8=%u < %u)",
          obs()[WOBS_EXT_COMPASS + 3 * 3 + 2], dist_4000);
    CHECK(obs()[WOBS_EXT_COMPASS + 5 * 3 + 2] < dist_4000, "Underground Shop compass stays underground (dist_log8=%u < %u)",
          obs()[WOBS_EXT_COMPASS + 5 * 3 + 2], dist_4000);

    /* 4. WOBS_EXT_POS Y fix: (p->y & 63) * 4 matching X */
    int ys[3] = {3218, 3240, 3263};
    for (int i = 0; i < 3; i++) {
        place_at(3221, ys[i], 0);
        CHECK(obs()[WOBS_EXT_POS + 5] == (uint8_t)((3221 & 63) * 4), "WOBS_EXT_POS[5] X == (x&63)*4");
        CHECK(obs()[WOBS_EXT_POS + 6] == (uint8_t)((ys[i] & 63) * 4), "WOBS_EXT_POS[6] Y == (y&63)*4 for y=%d (got %u expected %u)",
              ys[i], obs()[WOBS_EXT_POS + 6], (uint8_t)((ys[i] & 63) * 4));
    }

    /* 5. Grave compass (3 bytes in WOBS_EXT_GRAVE_COMPASS) works beyond 127 tiles */
    reset_agent(3221, 3218, 0);
    const uint8_t* gc = obs() + WOBS_EXT_GRAVE_COMPASS;
    CHECK(gc[0] == 0 && gc[1] == 0 && gc[2] == 0, "grave compass zero when no grave");
    W->combat.graves[0].n = 1;
    W->combat.graves[0].tile = osrs_world_pack_tile(3521, 3218, 0); /* 300 tiles East */
    W->combat.graves[0].expire_tick = W->tick + 1000;
    W->combat.graves[0].value = 1000;
    tick();
    CHECK(obs()[WOBS_SELF_GRAVE_DX] == 255, "WOBS_SELF_GRAVE_DX clamped at +127");
    CHECK(gc[0] == 248 && gc[1] == 128 && gc[2] == wobs_log8_u64(E->obs->st, 300),
          "grave compass East 300 tiles: got (%u,%u,%u) expected (248,128,%u)", gc[0], gc[1], gc[2], wobs_log8_u64(E->obs->st, 300));
    W->combat.graves[0].tile = osrs_world_pack_tile(2921, 3068, 0); /* -300 X, -150 Y */
    tick();
    CHECK(gc[0] == 8 && gc[1] == 68 && gc[2] == wobs_log8_u64(E->obs->st, 300),
          "grave compass WSW (-300,-150): got (%u,%u,%u) expected (8,68,%u)", gc[0], gc[1], gc[2], wobs_log8_u64(E->obs->st, 300));
    memset(&W->combat.graves[0], 0, sizeof(WorldGrave));
    tick();
    CHECK(gc[0] == 0 && gc[1] == 0 && gc[2] == 0, "grave compass clears when grave cleared");
}

static void test_grave_check(void) {
    reset_agent(3221, 3218, 0);
    const uint16_t whip = 4151;
    const int loot_all = WIF_BTN + WOBS_BTN_GE_COLLECT_INV;
    WorldGrave* g = &W->combat.graves[0];
    WorldGraveLoss loss = {0};
    world_grave_add(W, 0, &loss, whip, 1, 0, 0);
    world_grave_add(W, 0, &loss, WORLD_OBJ_COINS, 5, 0, 0);
    g->tile = osrs_world_pack_tile(3222, 3218, 0);
    g->started_tick = W->tick;
    g->expire_tick = W->tick + WORLD_GRAVE_TICKS;
    g->paid = WORLD_GRAVE_FEE_CAP - 500;
    world_store_revalue(W, 0);
    tick();
    CHECK(mask()[WMASK_PRIMARY + WACT_GRAVE] && mask()[WMASK_COUNT + 1], "visible grave offers Loot and Check");
    act[WHEAD_PRIMARY] = WACT_GRAVE;
    act[WHEAD_COUNT] = 1;
    tick();
    CHECK(AG->modal == WORLD_MODAL_GRAVE && g->n == 2 && !W->tally[0].grave_fees, "Check opens without reclaiming");
    CHECK(!mask()[WMASK_PRIMARY + WACT_GRAVE] && !mask()[WMASK_COUNT + 1], "Check modifier cleared inside grave");
    const uint8_t* r = obs() + WOBS_MREC_AT;
    CHECK(r[0] + 256 * r[1] == whip + 1 && r[3] == wobs_log8_u64(E->obs->st, 500) &&
          obs()[WOBS_MH_AT + WOBS_OFFICE_GRAVE_FEE] == r[3], "row and total quote only the remaining 500 GP");
    r += WOBS_MREC_BYTES;
    CHECK(r[0] + 256 * r[1] == WORLD_OBJ_COINS + 1 && r[2] == wobs_qty8_fast(E->obs->st, 5) && !r[3], "free stack and quantity");
    CHECK(!mask()[WMASK_IFACE + WIF_WIN] && mask()[WMASK_IFACE + WIF_WIN + 1] && !mask()[WMASK_IFACE + loot_all],
          "only free row available when broke");
    uint32_t remaining = g->expire_tick - W->tick;
    act[WHEAD_IFACE] = WIF_WIN + 1;
    tick();
    ticks(3);
    CHECK(AG->modal == WORLD_MODAL_GRAVE && held(WORLD_OBJ_COINS) == 5 && !held(whip) && g->n == 1 &&
          !W->tally[0].grave_fees && g->expire_tick - W->tick == remaining, "selective free loot keeps timer paused");
    act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
    tick();
    tick();
    CHECK(AG->modal == WORLD_MODAL_NONE && g->expire_tick - W->tick < remaining, "closing resumes grave countdown");
    CHECK(w_inv_add(W, 0, WORLD_OBJ_COINS, 495), "fund remaining quote");
    act[WHEAD_PRIMARY] = WACT_GRAVE;
    act[WHEAD_COUNT] = 1;
    tick();
    CHECK(mask()[WMASK_IFACE + WIF_WIN] && mask()[WMASK_IFACE + loot_all] && held(WORLD_OBJ_COINS) == 500,
          "funded Check offers either action without charging");
    act[WHEAD_IFACE] = loot_all;
    tick();
    CHECK(!g->n && held(whip) == 1 && !held(WORLD_OBJ_COINS) && W->tally[0].grave_fees == 500, "Loot-all charges displayed fee once");
    world_grave_add(W, 0, &loss, WORLD_OBJ_COINS, 3, 0, 0);
    g->tile = osrs_world_pack_tile(3222, 3218, 0);
    g->expire_tick = W->tick + WORLD_GRAVE_TICKS;
    world_store_revalue(W, 0);
    tick();
    act[WHEAD_PRIMARY] = WACT_GRAVE;
    tick();
    CHECK(!g->n && held(WORLD_OBJ_COINS) == 3 && AG->modal == WORLD_MODAL_NONE, "zero modifier loots directly");
    CHECK(!mask()[WMASK_PRIMARY + WACT_GRAVE] && !mask()[WMASK_COUNT + 1], "modifier clears on direct loot without modal transition");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = &v.envs[0], W = E->world, AG = &W->agents[0], OA = &E->obs->agents[0];
    test_layout_invariants();
    test_prayer_symmetric_cd_and_combat_window();
    test_makex_count_mask_and_skill_job();
    test_v6_mask_regression_fixes();
    test_compasses_pos_and_grave();
    test_grave_check();
    CHECK(illegal == 0, "0 illegal masked actions sent (got %d)", illegal);
    printf("test_world_v7_obs: %d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails ? 1 : 0;
}
