/* Regression suite for v8 obs compasses and Make-X / Select / Drink / Shop action masks in world_obs.h. */
#include "ocean/osrs/tests/world_heads_fixture.h"

static void reset_agent(int x, int y, int plane) {
    w_close_modal(W, 0);
    wsk_agent_login(W, 0);
    osrs_obj_inv_clear(&AG->inv);
    for (int k = 0; k < OSRS_WORN_SLOTS; k++) AG->worn.obj[k] = OSRS_OBJ_NONE, AG->worn.count[k] = 0;
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    AG->c.prayers = 0;
    AG->c.spec_obj = OSRS_OBJ_NONE;
    AG->c.pvn_last = 0;
    AG->c.pvp_last = 0;
    AG->c.in_n = 0;
    AG->c.toxin = WORLD_TOXIN_NONE;
    AG->c.toxin_level = 0;
    AG->c.disease_level = 0;
    AG->ix = WORLD_NO_TARGET;
    AG->delay_state = WORLD_DELAY_NONE;
    AG->queue_n = 0;
    memset(&AG->slayer, 0, sizeof(AG->slayer));
    memset(&W->combat.graves[0], 0, sizeof(WorldGrave));
    for (int s = 0; s < OSRS_SKILL_COUNT; s++)
        world_skill_set_level(&AG->p, (OsrsSkill)s, s == OSRS_SKILL_HITPOINTS ? 10 : 1);
    AG->p.run_energy = OSRS_RUN_ENERGY_FULL;
    AG->p.food_timer = 0;
    AG->p.karambwan_timer = 0;
    AG->p.potion_timer = 0;
    AG->move_speed = WORLD_MOVE_WALK;
    wobs_invalidate(E->obs, 0);
    place_at(x, y, plane);
}

static void test_layout_invariants(void) {
    CHECK(WOBS_EXT_END <= WOBS_GRID_AT && WOBS_GRID_AT - WOBS_EXT_END < 8 && !(WOBS_QUESTS & 7),
          "extension bytes fit before the grid with only alignment padding (%d <= %d)", WOBS_EXT_END, WOBS_GRID_AT);
}

static int has_nav_near(const WobsNavSoA* pts, uint32_t off, uint16_t n, int x, int y, uint8_t pl, int rad) {
    for (uint32_t i = off; i < off + n; i++) {
        int dx = pts->x[i] - x, dy = pts->y[i] - y;
        if (pts->plane[i] == pl && dx >= -rad && dx <= rad && dy >= -rad && dy <= rad) return 1;
    }
    return 0;
}

static void test_slayer_and_quest_no_truncation(void) {
    const WobsStatic* st = E->obs->st;
    const OsrsWorldStatic* s = W->s;
    int slayer_dropped = 0, quest_dropped = 0;
    uint8_t slayer_bad[256] = {0}, quest_bad[256] = {0};

    for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &s->npc_spawns[i];
        int x = (int)osrs_world_tile_x(sp->tile), y = (int)osrs_world_tile_y(sp->tile);
        uint8_t pl = (uint8_t)osrs_world_tile_plane(sp->tile);
        if (pl != 0 || x < 2850 || x > 3320 || y < 3100 || y > 3525) continue;
        if (osrs_npc_has_def(sp->npc)) {
            uint16_t def = (uint16_t)osrs_npc_def_index(sp->npc);
            for (int t = 0; t < 2; t++) {
                uint8_t tid = WORLD_SLAYER_DEF_TASK[def][t];
                if (!tid) continue;
                if (!has_nav_near(&st->slayer_soa, st->slayer_off[tid], st->slayer_n[tid], x, y, pl, 16) && !slayer_bad[tid]) {
                    slayer_bad[tid] = 1;
                    slayer_dropped++;
                }
            }
        }
        uint16_t row = sp->npc < WORLD_ENV_NPC_ID_LIMIT ? WORLD_ENV_NPC_ROW_OF_ID[sp->npc] : 0;
        if (row) {
            for (uint16_t qk = st->npc_q_first[row]; qk < st->npc_q_first[row + 1]; qk++) {
                uint8_t ci = st->npc_q_list[qk];
                if (!has_nav_near(&st->quest_soa, st->quest_off[ci], st->quest_n[ci], x, y, pl, 16) && !quest_bad[ci]) {
                    quest_bad[ci] = 1;
                    quest_dropped++;
                }
            }
        }
    }
    for (uint32_t z = 0; z < s->slot_count << 8; z++) {
        uint32_t cnt = 0;
        const OsrsWorldLoc* locs = osrs_world_zone_locs(s, z, &cnt);
        for (uint32_t i = 0; i < cnt; i++) {
            uint16_t def = locs[i].def;
            if (st->loc_q_first[def] >= st->loc_q_first[def + 1]) continue;
            uint32_t lt = world_zone_tile_packed(s, z, locs[i].tile);
            int x = (int)osrs_world_tile_x(lt), y = (int)osrs_world_tile_y(lt);
            uint8_t pl = (uint8_t)osrs_world_tile_plane(lt);
            if (pl != 0 || x < 2850 || x > 3320 || y < 3100 || y > 3525) continue;
            for (uint32_t qk = st->loc_q_first[def]; qk < st->loc_q_first[def + 1]; qk++) {
                uint8_t ci = st->loc_q_list[qk];
                if (!has_nav_near(&st->quest_soa, st->quest_off[ci], st->quest_n[ci], x, y, pl, 16) && !quest_bad[ci]) {
                    quest_bad[ci] = 1;
                    quest_dropped++;
                }
            }
        }
    }
    uint32_t stot = 0, qtot = 0;
    for (int i = 0; i < 256; i++) stot += st->slayer_n[i], qtot += st->quest_n[i];
    printf("  dynamic nav totals: slayer_pts=%u quest_pts=%u (dropped: slayer=%d quest=%d)\n", stot, qtot, slayer_dropped, quest_dropped);
    CHECK(slayer_dropped == 0, "0 Slayer tasks drop Misthalin/Asgarnia surface spawns (got %d)", slayer_dropped);
    CHECK(quest_dropped == 0, "0 Quests drop Misthalin/Asgarnia surface spawns (got %d)", quest_dropped);

    /* Witch's Potion active quest points to Hetty in Rimmington (~2968, 3205), NOT Kourend rats */
    reset_agent(2955, 3214, 0); /* Rimmington */
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_WITCHSPOTION].progress, 1);
    wobs_invalidate(E->obs, 0);
    tick();
    const uint8_t* qc = obs() + WOBS_EXT_COMPASS + 7 * 3;
    printf("  WitchsPotion from Rimmington (2955,3214): dx=%u dy=%u dist_log8=%u\n", qc[0], qc[1], qc[2]);
    CHECK(qc[0] > 128 && qc[2] > 0 && qc[2] <= wobs_log8_u64(st, 32),
          "WitchsPotion points EAST to Hetty in Rimmington within 32 tiles (dx=%u dy=%u d=%u)", qc[0], qc[1], qc[2]);

    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_WITCHSPOTION].progress, 0);
    /* Slayer tid=1 from Lumbridge points to Misthalin, NOT Kourend (x~1600, dist>1400) */
    reset_agent(3221, 3218, 0);
    AG->slayer.task = 1;
    AG->slayer.count = 15;
    tick();
    const uint8_t* sc = obs() + WOBS_EXT_COMPASS + 6 * 3;
    printf("  Slayer tid=1 from Lumbridge (3221,3218): dx=%u dy=%u dist_log8=%u\n", sc[0], sc[1], sc[2]);
    CHECK(sc[2] > 0 && sc[2] <= wobs_log8_u64(st, 300),
          "Slayer tid=1 points to Misthalin within 300 tiles, not Kourend (dx=%u dy=%u d=%u)", sc[0], sc[1], sc[2]);
}

static void test_compasses_15_locations(void) {
    const WobsStatic* st = E->obs->st;
    uint16_t net = obj_named("net"), fly_rod = obj_named("fly_fishing_rod"), feather = obj_named("feather");

    /* 1. Lumbridge p0 (3221, 3218, 0) with 0 gp: Castle Bank (W, ~13t), Swamp Fishing (S, ~72t), General Store (N, ~28t) */
    reset_agent(3221, 3218, 0);
    osrs_obj_inv_add(&AG->inv, net, 1);
    tick();
    const uint8_t* bk = obs() + WOBS_EXT_COMPASS + 0 * 3;
    const uint8_t* fi = obs() + WOBS_EXT_COMPASS + 4 * 3;
    const uint8_t* sh = obs() + WOBS_EXT_COMPASS + 5 * 3;
    printf("  Lumbridge p0 (0gp): Bank=(%u,%u,%u) Fish=(%u,%u,%u) Shop=(%u,%u,%u)\n", bk[0], bk[1], bk[2], fi[0], fi[1], fi[2], sh[0], sh[1], sh[2]);
    CHECK(bk[0] < 128 && bk[2] <= wobs_log8_u64(st, 24), "Lumbridge p0 0gp Bank points WEST to Castle Bank (dx=%u d=%u)", bk[0], bk[2]);
    CHECK(fi[1] < 128 && fi[2] <= wobs_log8_u64(st, 96), "Lumbridge p0 0gp Fishing points SOUTH to Lumbridge Swamp (dy=%u d=%u)", fi[1], fi[2]);
    CHECK(sh[2] > 0 && sh[2] <= wobs_log8_u64(st, 24), "Lumbridge p0 Shop points to nearby Lumbridge shop (dx=%u dy=%u d=%u)", sh[0], sh[1], sh[2]);

    /* 2 & 3. Lumbridge Castle p1 (3208, 3220, 1) and p2 (3208, 3220, 2): local Bank & local General Store (not Falador p2 225t away!) */
    for (int pl = 1; pl <= 2; pl++) {
        reset_agent(3208, 3220, pl);
        tick();
        bk = obs() + WOBS_EXT_COMPASS + 0 * 3;
        sh = obs() + WOBS_EXT_COMPASS + 5 * 3;
        printf("  Lumbridge Castle p%d: Bank=(%u,%u,%u) Shop=(%u,%u,%u)\n", pl, bk[0], bk[1], bk[2], sh[0], sh[1], sh[2]);
        CHECK(bk[2] <= wobs_log8_u64(st, 16), "Lumbridge Castle p%d Bank local (d=%u)", pl, bk[2]);
        CHECK(sh[1] > 128 && sh[2] <= wobs_log8_u64(st, 40),
              "Lumbridge Castle p%d Shop points NORTH to Lumbridge General Store, not Falador p2 (dx=%u dy=%u d=%u)", pl, sh[0], sh[1], sh[2]);
    }

    /* 4. Al Kharid 10gp toll gate west side (3262, 3227, 0): 0 gp -> Lumbridge Bank (W), 10 gp (standing still) -> Al Kharid Bank (SE) */
    reset_agent(3262, 3227, 0);
    tick();
    bk = obs() + WOBS_EXT_COMPASS + 0 * 3;
    printf("  West of Al Kharid gate (0gp): Bank=(%u,%u,%u)\n", bk[0], bk[1], bk[2]);
    CHECK(bk[0] < 128 && bk[2] <= wobs_log8_u64(st, 64), "0gp west of Al Kharid gate Bank points WEST to Lumbridge (dx=%u d=%u)", bk[0], bk[2]);
    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 10);
    tick();
    bk = obs() + WOBS_EXT_COMPASS + 0 * 3;
    printf("  West of Al Kharid gate (10gp): Bank=(%u,%u,%u)\n", bk[0], bk[1], bk[2]);
    CHECK(bk[0] > 128 && bk[1] < 128 && bk[2] <= wobs_log8_u64(st, 72),
          "10gp west of Al Kharid gate Bank flips SE to Al Kharid Bank without moving (dx=%u dy=%u d=%u)", bk[0], bk[1], bk[2]);

    /* 5. Edgeville (3094, 3493, 0): Fishing NEVER points North into Wilderness (3050, 3704) */
    reset_agent(3094, 3493, 0);
    osrs_obj_inv_add(&AG->inv, net, 1);
    tick();
    fi = obs() + WOBS_EXT_COMPASS + 4 * 3;
    bk = obs() + WOBS_EXT_COMPASS + 0 * 3;
    printf("  Edgeville (3094,3493) Lv1+net: Bank=(%u,%u,%u) Fish=(%u,%u,%u)\n", bk[0], bk[1], bk[2], fi[0], fi[1], fi[2]);
    CHECK(bk[2] <= wobs_log8_u64(st, 20), "Edgeville Bank local (d=%u)", bk[2]);
    CHECK(fi[1] < 128 && fi[2] > 0, "Edgeville Fishing points SOUTH (safe), NEVER North into Wilderness (dx=%u dy=%u d=%u)", fi[0], fi[1], fi[2]);
    /* Inside Wilderness (3050, 3700, 0), Wilderness fishing spot IS allowed */
    reset_agent(3050, 3700, 0);
    osrs_obj_inv_add(&AG->inv, net, 1);
    tick();
    fi = obs() + WOBS_EXT_COMPASS + 4 * 3;
    printf("  Wilderness (3050,3700) Lv1+net: Fish=(%u,%u,%u)\n", fi[0], fi[1], fi[2]);
    CHECK(fi[2] > 0 && fi[2] <= wobs_log8_u64(st, 64), "Inside Wilderness, nearby Wilderness fishing spot is allowed (d=%u)", fi[2]);

    /* 6-11. Surface hubs: Draynor, Varrock, Falador, Al Kharid, Barbarian Village, Taverley */
    static const struct { const char* name; int x, y, max_bk, max_sh; } HUBS[] = {
        {"Draynor", 3093, 3244, 16, 40},
        {"Varrock", 3212, 3428, 64, 48},
        {"Falador", 2965, 3379, 48, 48},
        {"Al Kharid", 3293, 3180, 40, 40},
        {"Barbarian Village", 3082, 3420, 80, 80},
        {"Taverley", 2895, 3455, 160, 48},
    };
    for (int i = 0; i < 6; i++) {
        reset_agent(HUBS[i].x, HUBS[i].y, 0);
        world_skill_set_level(&AG->p, OSRS_SKILL_FISHING, 20);
        osrs_obj_inv_add(&AG->inv, fly_rod, 1);
        osrs_obj_inv_add(&AG->inv, feather, 10);
        tick();
        bk = obs() + WOBS_EXT_COMPASS + 0 * 3;
        sh = obs() + WOBS_EXT_COMPASS + 5 * 3;
        fi = obs() + WOBS_EXT_COMPASS + 4 * 3;
        printf("  %s (%d,%d): Bank=(%u,%u,%u) Shop=(%u,%u,%u) Fish=(%u,%u,%u)\n",
               HUBS[i].name, HUBS[i].x, HUBS[i].y, bk[0], bk[1], bk[2], sh[0], sh[1], sh[2], fi[0], fi[1], fi[2]);
        CHECK(bk[2] <= wobs_log8_u64(st, (uint64_t)HUBS[i].max_bk), "%s Bank within %d (d=%u)", HUBS[i].name, HUBS[i].max_bk, bk[2]);
        CHECK(sh[2] <= wobs_log8_u64(st, (uint64_t)HUBS[i].max_sh), "%s Shop within %d (d=%u)", HUBS[i].name, HUBS[i].max_sh, sh[2]);
        CHECK(fi[2] > 0 && fi[2] < wobs_log8_u64(st, 512), "%s Fishing sane (d=%u)", HUBS[i].name, fi[2]);
    }

    /* 12-15. Underground dungeons: Varrock Sewer, Taverley Dungeon, Edgeville Dungeon, Lumbridge Swamp Caves */
    static const struct { const char* name; int x, y; } DUNGS[] = {
        {"Varrock Sewer", 3237, 9858},
        {"Taverley Dungeon", 2884, 9798},
        {"Edgeville Dungeon", 3110, 9840},
        {"Lumbridge Swamp Caves", 3168, 9572},
    };
    uint8_t d256 = wobs_log8_u64(st, 256);
    for (int i = 0; i < 4; i++) {
        reset_agent(DUNGS[i].x, DUNGS[i].y, 0);
        osrs_obj_inv_add(&AG->inv, net, 1);
        AG->slayer.task = 1;
        AG->slayer.count = 10;
        tick();
        const uint8_t* ge = obs() + WOBS_EXT_COMPASS + 1 * 3;
        CHECK(ge[0] == 0 && ge[1] == 0 && ge[2] == 0, "%s GE compass is (0,0,0) underground (got %u,%u,%u)", DUNGS[i].name, ge[0], ge[1], ge[2]);
        for (int c = 0; c < 8; c++) {
            const uint8_t* cp = obs() + WOBS_EXT_COMPASS + c * 3;
            CHECK(cp[2] <= d256, "%s compass %d stays within 256t underground or zero (dx=%u dy=%u d=%u <= %u)",
                  DUNGS[i].name, c, cp[0], cp[1], cp[2], d256);
        }
    }
}

static void test_makex_combat_and_sel_self_cancel(void) {
    uint16_t knife = obj_named("knife"), logs = obj_named("logs");
    reset_agent(3221, 3218, 0);
    osrs_obj_inv_add(&AG->inv, knife, 1);
    osrs_obj_inv_add(&AG->inv, logs, 2);
    tick();
    int ks = inv_slot(knife), ls = inv_slot(logs);

    /* Out of combat: Make-X pair unmasked */
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] == 1 && mask()[WMASK_INV + WACT_INV_USE + ls] == 1,
          "knife+logs unmasked out of combat");

    /* A click submitted at +4 reaches the engine at +5. */
    uint32_t t0 = W->tick;
    AG->c.pvn_last = t0;
    while (W->tick < t0 + 3u) tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] == 0 && mask()[WMASK_INV + WACT_INV_USE + ls] == 0,
          "knife+logs masked at pvn_last+3");
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] == 1 && mask()[WMASK_INV + WACT_INV_USE + ls] == 1,
          "knife+logs unmasked at pvn_last+4");

    AG->c.in_n = 1;
    AG->c.q->in[0] = (WorldHitIn){W->tick + 10u, WORLD_NONE32, 1, 0, 0};
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] == 0, "knife+logs masked when in_n > 0");
    AG->c.in_n = 0;
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] == 1, "knife+logs unmasked when in_n == 0");

    /* Cancelling and reselecting are client clicks, not Make-X actions. */
    act[WHEAD_INV] = WACT_INV_USE + ks;
    tick();
    CHECK(OA->sel == WOBS_SEL_ITEM && OA->sel_slot == (uint8_t)ks, "knife selected");
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] && mask()[WMASK_INV + WACT_INV_USE + ls], "can cancel or use knife immediately");
    act[WHEAD_INV] = WACT_INV_USE + ks;
    tick();
    CHECK(OA->sel == WOBS_SEL_NONE && mask()[WMASK_INV + WACT_INV_USE + ks], "cancelled knife immediately selectable");
    act[WHEAD_INV] = WACT_INV_USE + ks;
    tick();
    CHECK(OA->sel == WOBS_SEL_ITEM && mask()[WMASK_INV + WACT_INV_USE + ls], "reselected knife can target logs");
    /* If combat starts while knife is selected, logs Make-X target becomes masked */
    AG->c.in_n = 1;
    AG->c.q->in[0] = (WorldHitIn){W->tick + 10u, WORLD_NONE32, 1, 0, 0};
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ls] == 0, "selected knife->logs Make-X target masked once combat starts");
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] == 1, "combat does not block deselect");
    act[WHEAD_INV] = WACT_INV_USE + ks;
    tick();
    CHECK(OA->sel == WOBS_SEL_NONE, "deselected knife cleanly after 1 tick");
    AG->c.in_n = 0;
}

static void test_makex_pvp_timing(void) {
    reset_agent(3221, 3218, 0);
    uint16_t knife = obj_named("knife"), logs = obj_named("logs");
    world_skill_set_level(&AG->p, OSRS_SKILL_FLETCHING, 10);
    if (!osrs_obj_inv_add(&AG->inv, knife, 1) || !osrs_obj_inv_add(&AG->inv, logs, 1))
        world_abort("Make-X fixture: cannot add knife and logs");
    world_env_observe(E, 0);
    int ls = inv_slot(logs);
    CHECK(select_item(knife), "knife selected before PvP combat");
    uint32_t tp = W->tick;
    AG->c.pvp_last = tp;
    while (W->tick < tp + 3u) tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ls] == 0, "knife->logs masked at pvp_last+3");
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ls] == 1, "knife->logs unmasked at pvp_last+4");
    act[WHEAD_INV] = WACT_INV_USE + ls;
    tick();
    CHECK(W->tick == tp + 5u && AG->modal == WORLD_MODAL_MAKE, "knife->logs opens Make-X at pvp_last+5");
    int shafts = window_slot(obj_named("arrow_shaft")), bow = window_slot(obj_named("unstrung_shortbow"));
    CHECK(shafts >= 0 && bow >= 0 && mask()[WMASK_IFACE + WIF_WIN + shafts] && mask()[WMASK_IFACE + WIF_WIN + bow],
          "one log offers both arrow shafts and an unstrung shortbow");
}

static void test_drink_head_gating(void) {
    uint16_t wine = 1993; /* jug_wine */
    uint16_t pray = obj_named("4doseprayerrestore");
    uint16_t antip = obj_named("4doseantipoison");
    uint16_t antiv = obj_named("antivenom4");
    uint16_t atk = obj_named("4dose1attack");
    uint16_t str = obj_named("4dose2strength");
    uint16_t rest = obj_named("4dose2restore");
    uint16_t ener = obj_named("4dose1energy");

    reset_agent(3221, 3218, 0);
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&AG->p, (OsrsSkill)s, 40);
    osrs_obj_inv_add(&AG->inv, wine, 1);
    osrs_obj_inv_add(&AG->inv, pray, 1);
    osrs_obj_inv_add(&AG->inv, antip, 1);
    osrs_obj_inv_add(&AG->inv, antiv, 1);
    osrs_obj_inv_add(&AG->inv, atk, 1);
    osrs_obj_inv_add(&AG->inv, str, 1);
    osrs_obj_inv_add(&AG->inv, rest, 1);
    osrs_obj_inv_add(&AG->inv, ener, 1);
    tick();

    /* At full HP, full Prayer, healthy, 100% run, out of combat: ALL 8 drinks masked! */
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(wine)] == 0, "jug_wine masked at full HP");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(pray)] == 0, "prayer potion masked at full Prayer");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(antip)] == 0, "antipoison masked when unpoisoned");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(antiv)] == 0, "antivenom masked when unpoisoned");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(atk)] == 0, "attack potion masked out of combat");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(str)] == 0, "super strength potion masked out of combat");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(rest)] == 0, "super restore masked with full stats");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(ener)] == 0, "energy potion masked at 100%% run energy");

    /* HP < base unmasks jug_wine only */
    AG->p.current[OSRS_SKILL_HITPOINTS] = 30;
    tick();
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(wine)] == 1, "jug_wine unmasked when HP < base");
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(pray)] == 0 && mask()[WMASK_DRINK + 1 + inv_slot(atk)] == 0,
          "prayer & attack potions still masked when only HP is low");
    AG->p.current[OSRS_SKILL_HITPOINTS] = 40;

    /* Prayer < base unmasks prayer potion & super restore */
    AG->p.current[OSRS_SKILL_PRAYER] = 20;
    tick();
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(pray)] == 1 && mask()[WMASK_DRINK + 1 + inv_slot(rest)] == 1,
          "prayer potion and super restore unmasked when Prayer < base");
    AG->p.current[OSRS_SKILL_PRAYER] = 40;

    /* Poisoned unmasks antipoison & antivenom */
    AG->c.toxin = WORLD_TOXIN_POISON;
    AG->c.toxin_level = 20;
    tick();
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(antip)] == 1 && mask()[WMASK_DRINK + 1 + inv_slot(antiv)] == 1,
          "antipoison & antivenom unmasked when poisoned");
    AG->c.toxin = WORLD_TOXIN_NONE;

    /* Run energy < 100% unmasks energy potion */
    AG->p.run_energy = 50 * OSRS_RUN_ENERGY_UNITS_PER_PERCENT;
    tick();
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(ener)] == 1, "energy potion unmasked when run energy < 100%%");
    AG->p.run_energy = OSRS_RUN_ENERGY_FULL;

    /* Active combat unmasks attack & super strength when not boosted; masks once boosted */
    AG->c.pvn_last = W->tick;
    tick();
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(atk)] == 1 && mask()[WMASK_DRINK + 1 + inv_slot(str)] == 1,
          "attack & super strength unmasked in combat when not boosted");
    AG->p.current[OSRS_SKILL_ATTACK] = 45;
    tick();
    CHECK(mask()[WMASK_DRINK + 1 + inv_slot(atk)] == 0 && mask()[WMASK_DRINK + 1 + inv_slot(str)] == 1,
          "attack potion masked once Attack is boosted while unboosted strength stays unmasked");
    AG->p.current[OSRS_SKILL_ATTACK] = 40;
}

static int shop_row_of(uint16_t obj) {
    for (int k = 0; k < WOBS_WIN; k++) {
        const uint8_t* r = obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
        if (r[0] + 256 * r[1] == obj + 1) return k;
    }
    return -1;
}

static void test_shop_duplicate_tool_mask(void) {
    /* 1. Bob's Brilliant Axes (shop 65): holding bronze_axe (inv or worn) masks bronze_axe buy, keeps iron_axe buy */
    uint32_t bob = WORLD_NONE32;
    int bob_op = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && bob == WORLD_NONE32; i++) {
        uint16_t npc = W->s->npc_spawns[i].npc;
        for (int op = 1; op <= WOBS_OPS; op++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, npc, (uint8_t)op);
            if (b && b->role == WE_ROLE_SHOP && strcmp(WS_SHOP_NAMES[b->shop], "Bob's Brilliant Axes.") == 0 && W->npcs[i].plane == 0) {
                bob = i, bob_op = op;
                break;
            }
        }
    }
    CHECK(bob != WORLD_NONE32, "found Bob's Brilliant Axes");
    if (bob != WORLD_NONE32) {
        uint16_t baxe = obj_named("bronze_axe"), iaxe = obj_named("iron_axe"), bpick = obj_named("bronze_pickaxe");
        reset_agent(W->npcs[bob].x, W->npcs[bob].y, 0);
        osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 10000);
        tick();
        act[WHEAD_PRIMARY] = npc_class(bob, bob_op);
        tick();
        UNTIL(AG->modal == WORLD_MODAL_SHOP, 15);
        CHECK(AG->modal == WORLD_MODAL_SHOP, "opened Bob's Brilliant Axes");
        int kb = shop_row_of(baxe), ki = shop_row_of(iaxe), kp = shop_row_of(bpick);
        CHECK(kb >= 0 && ki >= 0 && kp >= 0, "found bronze_axe, iron_axe, bronze_pickaxe rows (%d,%d,%d)", kb, ki, kp);
        CHECK(mask()[WMASK_IFACE + WIF_WIN + kb] == 1 && mask()[WMASK_IFACE + WIF_WIN + ki] == 1 && mask()[WMASK_IFACE + WIF_WIN + kp] == 1,
              "unheld axes and pickaxe buyable");
        osrs_obj_inv_add(&AG->inv, baxe, 1);
        osrs_obj_inv_add(&AG->inv, bpick, 1);
        tick();
        CHECK(mask()[WMASK_IFACE + WIF_WIN + kb] == 0 && mask()[WMASK_IFACE + WIF_WIN + kp] == 0,
              "already-held bronze_axe and bronze_pickaxe masked in shop buy");
        CHECK(mask()[WMASK_IFACE + WIF_WIN + ki] == 1, "higher-tier iron_axe upgrade remains unmasked when holding bronze_axe");
        /* Move bronze_axe from inv to worn: still masked! */
        osrs_obj_inv_del(&AG->inv, baxe, 1);
        AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = baxe;
        AG->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
        AG->worn.rev = osrs_rev_next(AG->worn.rev);
        tick();
        CHECK(mask()[WMASK_IFACE + WIF_WIN + kb] == 0 && mask()[WMASK_IFACE + WIF_WIN + ki] == 1,
              "worn bronze_axe still masks duplicate buy while iron_axe upgrade stays unmasked");
    }

    /* 2. Lumbridge General Store (shop 0): tools masked when held, non-tool non-stackables (pot, bucket) stay buyable */
    uint32_t keeper = WORLD_NONE32;
    int kop = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && keeper == WORLD_NONE32; i++) {
        if (W->npcs[i].plane != 0 || world_cheb(W->npcs[i].x, W->npcs[i].y, 3212, 3246) > 15) continue;
        uint16_t npc = W->s->npc_spawns[i].npc;
        for (int op = 1; op <= WOBS_OPS; op++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, npc, (uint8_t)op);
            if (b && b->role == WE_ROLE_SHOP && (WS_SHOPS[b->shop].flags & WS_SHOP_GENERAL)) {
                keeper = i, kop = op;
                break;
            }
        }
    }
    CHECK(keeper != WORLD_NONE32, "found Lumbridge General Store keeper");
    if (keeper != WORLD_NONE32) {
        uint16_t tinder = obj_named("tinderbox"), hammer = obj_named("hammer"), shears = obj_named("shears");
        uint16_t pot = obj_named("pot_empty"), bucket = obj_named("bucket_empty");
        reset_agent(W->npcs[keeper].x, W->npcs[keeper].y, 0);
        osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 10000);
        tick();
        act[WHEAD_PRIMARY] = npc_class(keeper, kop);
        tick();
        UNTIL(AG->modal == WORLD_MODAL_SHOP, 15);
        CHECK(AG->modal == WORLD_MODAL_SHOP, "opened Lumbridge General Store");
        int kt = shop_row_of(tinder), kh = shop_row_of(hammer), ks = shop_row_of(shears);
        int kpot = shop_row_of(pot), kbkt = shop_row_of(bucket);
        CHECK(kt >= 0 && kh >= 0 && ks >= 0 && kpot >= 0 && kbkt >= 0,
              "found tinderbox/hammer/shears/pot/bucket rows (%d,%d,%d,%d,%d)", kt, kh, ks, kpot, kbkt);
        CHECK(mask()[WMASK_IFACE + WIF_WIN + kt] == 1 && mask()[WMASK_IFACE + WIF_WIN + kh] == 1 && mask()[WMASK_IFACE + WIF_WIN + ks] == 1,
              "unheld general-store tools buyable");
        osrs_obj_inv_add(&AG->inv, tinder, 1);
        osrs_obj_inv_add(&AG->inv, hammer, 1);
        osrs_obj_inv_add(&AG->inv, shears, 1);
        osrs_obj_inv_add(&AG->inv, pot, 1);
        osrs_obj_inv_add(&AG->inv, bucket, 1);
        tick();
        CHECK(mask()[WMASK_IFACE + WIF_WIN + kt] == 0 && mask()[WMASK_IFACE + WIF_WIN + kh] == 0 && mask()[WMASK_IFACE + WIF_WIN + ks] == 0,
              "duplicate tinderbox, hammer, shears masked in general store");
        CHECK(mask()[WMASK_IFACE + WIF_WIN + kpot] == 1 && mask()[WMASK_IFACE + WIF_WIN + kbkt] == 1,
              "non-tool items (pot, bucket) remain buyable when already held");
    }
}

static void test_trade_modal_masks(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v2 = wenv_make(1, 2, 1, over, 2);
    Env* e2 = &v2.envs[0];
    World* w2 = e2->world;
    world_agent_place(w2, 0, 3222, 3218, 0);
    world_agent_place(w2, 1, 3223, 3218, 0);
    for (uint32_t i = 0; i < 2; i++) {
        w2->agents[i].modal = WORLD_MODAL_NONE;
        w2->agents[i].delay_state = WORLD_DELAY_NONE;
        w2->agents[i].c.life = WORLD_LIFE_ALIVE;
        wobs_invalidate(e2->obs, i);
    }
    osrs_obj_inv_add(&w2->agents[0].inv, WE_OBJ_COINS, 100);
    we_trade_open(&e2->econ, w2, 0, 1);
    wobs_index(w2, e2->obs);
    world_env_observe(e2, 0);
    const uint8_t* m0 = e2->agents[0].action_mask;
    CHECK(m0[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_ACCEPT] == 1, "trade screen 1 accept unmasked before accepting");
    CHECK(m0[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_DECLINE] == 1, "trade screen 1 decline unmasked");
    CHECK(m0[WMASK_COUNT + 1] == 1, "trade screen 1 non-zero count class unmasked");

    /* Once agent 0 accepts on screen 1, ACCEPT is masked off */
    WeButton acc = {.op = WE_TRADE_ACCEPT};
    we_trade_op(&e2->econ, w2, 0, &acc);
    world_env_observe(e2, 0);
    CHECK(m0[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_ACCEPT] == 0, "trade screen 1 accept masked after agent accepted");
    CHECK(m0[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_DECLINE] == 1, "trade screen 1 decline stays unmasked after agent accepted");

    /* Agent 1 accepts -> trade advances to screen 2: ACCEPT re-opens, non-zero WHEAD_COUNT classes are masked off */
    we_trade_op(&e2->econ, w2, 1, &acc);
    world_env_observe(e2, 0);
    CHECK(we_session(&e2->econ, 0)->stage == WT_SCREEN2, "trade advanced to screen 2");
    CHECK(m0[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_ACCEPT] == 1, "trade screen 2 accept unmasked before accepting");
    CHECK(m0[WMASK_COUNT] == 1, "trade screen 2 count noop stays unmasked");
    int nonzero_count_unmasked = 0;
    for (int c = 1; c < WACT_COUNT; c++) nonzero_count_unmasked += m0[WMASK_COUNT + c] != 0;
    CHECK(nonzero_count_unmasked == 0, "trade screen 2 masks all non-zero WHEAD_COUNT classes (got %d unmasked)", nonzero_count_unmasked);

    /* Once agent 0 accepts on screen 2, ACCEPT is masked off again */
    we_trade_op(&e2->econ, w2, 0, &acc);
    world_env_observe(e2, 0);
    CHECK(m0[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_ACCEPT] == 0, "trade screen 2 accept masked after agent accepted");
    wenv_free(&v2);
}

static void test_shop_non_gp_currency_mask(void) {
    uint16_t shop = WS_NIL;
    int row = -1;
    uint32_t buy_price = 0;
    for (uint16_t s = 0; s < WS_SHOP_COUNT && shop == WS_NIL; s++) {
        if (ws_shop_currency(s) == WE_OBJ_COINS) continue;
        WsView lines[WE_SHOP_LINES];
        uint32_t n = ws_lines_at(&E->econ.shops, s, W->tick, lines, WE_SHOP_LINES);
        for (uint32_t k = 0; k < n && k < WOBS_WIN; k++) {
            if (lines[k].count > 0 && lines[k].buy_price > 0) {
                shop = s;
                row = (int)k;
                buy_price = lines[k].buy_price;
                break;
            }
        }
    }
    CHECK(shop != WS_NIL && row >= 0, "found non-GP shop with buyable row");
    if (shop == WS_NIL || row < 0) return;

    uint16_t currency = ws_shop_currency(shop);
    reset_agent(3222, 3218, 0);
    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 1000000);
    E->econ.agents[0].shop = shop;
    w_open_modal(W, 0, WORLD_MODAL_SHOP);
    E->obs->agents[0].page = 0;
    world_env_observe(E, 0);
    CHECK(E->agents[0].action_mask[WMASK_IFACE + WIF_WIN + row] == 0,
          "non-GP shop %u (currency %u) row %d masked with 1M GP and 0 currency", shop, currency, row);

    osrs_obj_inv_add(&AG->inv, currency, buy_price);
    world_env_observe(E, 0);
    CHECK(E->agents[0].action_mask[WMASK_IFACE + WIF_WIN + row] == 1,
          "non-GP shop %u (currency %u) row %d unmasked once holding %u currency", shop, currency, row, buy_price);
}

static void test_quest_compass_multiloc_altar(void) {
    /* Restless Ghost progress 3: searchable altar is multiloc base 2146 (variants 15050/15051) at Wizard's Tower basement. */
    uint16_t base_def = osrs_world_def_of_cache_id(W->s, 2146);
    CHECK(base_def != WORLD_NONE16, "altar base loc 2146 exists in world.bin");
    if (base_def == WORLD_NONE16) return;
    int rg_ci = -1;
    for (int c = 0; c < OSRS_QUEST_CONTENT_COUNT; c++)
        if (OSRS_QUEST_CONTENT_QUESTS[c] == OSRS_QUEST_RESTLESSGHOST) { rg_ci = c; break; }
    CHECK(rg_ci >= 0, "Restless Ghost present in content quests");
    if (rg_ci < 0) return;
    const WobsStatic* st = E->obs->st;
    int has_altar = 0;
    for (uint32_t j = st->loc_q_first[base_def]; j < st->loc_q_first[base_def + 1]; j++)
        if (st->loc_q_list[j] == rg_ci) has_altar = 1;
    CHECK(has_altar, "Restless Ghost quest map indexes multiloc base altar 2146");

    /* Stand near Wizard's Tower basement at progress 3: compass must point south-east toward altar. */
    reset_agent(3115, 9568, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, 3);
    world_env_observe(E, 0);
    uint8_t d_before[3] = {E->agents[0].observations[WOBS_EXT_COMPASS + 7 * 3],
                           E->agents[0].observations[WOBS_EXT_COMPASS + 7 * 3 + 1],
                           E->agents[0].observations[WOBS_EXT_COMPASS + 7 * 3 + 2]};
    CHECK(d_before[2] > 0 && d_before[2] < 120,
          "Restless Ghost progress 3 compass resolves nearby altar (logd=%u)", d_before[2]);

    /* The journal stays active, but neither a later stage nor holding the skull should reveal the next objective. */
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, 4);
    CHECK(osrs_obj_inv_add(&AG->inv, 553u, 1u), "carry the ghost's skull");
    wobs_invalidate(E->obs, 0);
    world_env_observe(E, 0);
    CHECK(!memcmp(d_before, obs() + WOBS_EXT_COMPASS + 7 * 3, sizeof(d_before)),
          "Restless Ghost compass still points to the same nearby contact after collecting the skull");

    reset_agent(3221, 3218, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, 3);
    world_env_observe(E, 0);
    const uint8_t* qc_surf = obs() + WOBS_EXT_COMPASS + 7 * 3;
    CHECK(qc_surf[2] > 0 && qc_surf[2] <= wobs_log8_u64(st, 48),
          "Restless Ghost points to a Lumbridge contact rather than a distant projected destination (logd=%u)", qc_surf[2]);

    /* Surface-only active quest (Sheep Shearer alone, has_under==0) while underground in Wizards' Tower basement (3120,9565):
       must point to basement exit ladder (3104,9576), NOT fall through to startable Rune Mysteries (Sedridor 3103,9571)! */
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress, 0);
    reset_agent(3120, 9565, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER].progress, 1);
    world_env_observe(E, 0);
    const uint8_t* qc_ss_u = E->agents[0].observations + WOBS_EXT_COMPASS + 7 * 3;
    CHECK(OA->quest_cache.valid && OA->quest_cache.tx == 3104 && OA->quest_cache.ty == 9576 &&
          qc_ss_u[0] < 100 && qc_ss_u[1] > 180 && qc_ss_u[2] > 0 && qc_ss_u[2] <= 128,
          "Surface-only Sheep Shearer underground points to exit ladder (3104,9576), not startable Sedridor (got tx=%d ty=%d dx=%u dy=%u logd=%u)",
          OA->quest_cache.tx, OA->quest_cache.ty, qc_ss_u[0], qc_ss_u[1], qc_ss_u[2]);

    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER].progress, 0);
    reset_agent(3120, 9565, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress, 1);
    world_env_observe(E, 0);
    uint8_t cook[3];
    memcpy(cook, obs() + WOBS_EXT_COMPASS + 7 * 3, sizeof(cook));
    CHECK(osrs_obj_inv_add(&AG->inv, 1944u, 1u), "carry an egg");
    wobs_invalidate(E->obs, 0);
    world_env_observe(E, 0);
    CHECK(cook[2] && !memcmp(cook, obs() + WOBS_EXT_COMPASS + 7 * 3, sizeof(cook)),
          "Cook's Assistant contact is independent of whether the agent can hand in an egg");

    /* Clean up quest vars for subsequent tests. */
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER].progress, 0);
}

static void test_npc_tie_order(World* w, WobsWorld* ow) {
    enum { OBSERVERS = 16 };
    for (uint32_t i = 0; i < OBSERVERS; i++) world_agent_place(w, i, 3222, 3218, 0);
    wobs_index(w, ow);
    WobsAgent base = {0};
    wobs_slots_npcs(w, ow, &base, &w->agents[0]);
    uint16_t order[OBSERVERS][WOBS_NPCS] = {0};
    int different = 0, decoded = 0;
    for (uint32_t i = 0; i < OBSERVERS; i++) {
        uint8_t ob[WOBS_SIZE] = {0}, legal[WMASK_SIZE] = {0};
        wobs_write(w, ow, i, 0, ob, legal);
        WobsAgent* oa = &ow->agents[i];
        CHECK(oa->n_npc == base.n_npc && oa->npc_overflow == base.npc_overflow, "NPC visibility count and overflow unchanged");
        unsigned seen = 0;
        for (int k = 0; k < oa->n_npc; k++) {
            const WobsNpcRec* n = &oa->npc[k];
            order[i][k] = n->idx;
            different |= order[i][k] != order[0][k];
            int j = 0;
            while (j < base.n_npc && base.npc[j].idx != n->idx) j++;
            CHECK(j < base.n_npc && !(seen & (1u << j)), "visible NPC handles are a permutation");
            seen |= 1u << j;
            WorldTarget before = {.handle = base.npc[k].idx, .kind = WORLD_TARGET_NPC};
            WorldTarget after = {.handle = n->idx, .kind = WORLD_TARGET_NPC};
            CHECK(world_target_range(w, &w->agents[i], &before) == world_target_range(w, &w->agents[i], &after), "NPC slot keeps its distance");
#ifndef OSRS_WORLD_NPC_TIE_SHUFFLE
            CHECK(j == k, "default NPC slot order matches the native gather");
#endif
            const uint8_t* rec = ob + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
            CHECK(rec[0] + 256 * rec[1] == n->row, "observed NPC type follows its slot");
            for (int op = 0; op < WOBS_OPS; op++) {
                int c = WACT_NPC + k * WOBS_OPS + op;
                if (!legal[WMASK_PRIMARY + c]) continue;
                int heads[WHEAD_N] = {[WHEAD_PRIMARY] = c};
                WorldInput in;
                wobs_decode(w, ow, i, heads, legal, &in);
                CHECK(in.click == WORLD_CLICK_NPC && in.handle == n->idx && in.op == op + 1 && (n->ops & (1u << op)),
                      "legal NPC click targets the displayed NPC and verb");
                decoded++;
            }
        }
    }
#ifdef OSRS_WORLD_NPC_TIE_SHUFFLE
    CHECK(different, "co-located observers see different tie orders");
#else
    CHECK(!different, "co-located observers share the native tie order");
#endif
    CHECK(decoded > 0, "observed legal NPC clicks");
    w->tick++;
    wobs_index(w, ow);
    for (uint32_t i = 0; i < OBSERVERS; i++) {
        uint8_t ob[WOBS_SIZE] = {0}, legal[WMASK_SIZE] = {0};
        wobs_invalidate(ow, i);
        wobs_write(w, ow, i, 0, ob, legal);
        for (int k = 0; k < ow->agents[i].n_npc; k++)
            CHECK(ow->agents[i].npc[k].idx == order[i][k], "a tick change alone does not reorder NPCs");
    }
}

static void test_mega_2048_obs_spatial_grid(void) {
    const uint32_t N = WORLD_MEGA_MAX_AGENTS;
    World* w = world_create(E->world->s, 0x2048CAFEull, N);
    WorldMarket* mk = wm_market_create(1, N, 0x2048);
    WorldEcon ec;
    world_econ_init(&ec, w, mk, 0, 1024);
    w->econ = &ec;
    world_content_attach(w, &world_env_content);

    /* Scatter 2,048 agents across 4 dense clusters + planes 0 & 1 so cells straddle 16-tile boundaries & test tie-breaks. */
    static const uint32_t CX[4] = {3222, 3164, 3092, 3293};
    static const uint32_t CY[4] = {3218, 3487, 3243, 3174};
    for (uint32_t a = 0; a < N; a++) {
        uint32_t cl = a & 3u;
        uint32_t h = (uint32_t)world_mix64(0x5555ull + a);
        int dx = (int)(h % 41u) - 20;
        int dy = (int)((h >> 8) % 41u) - 20;
        uint8_t pl = (a % 17u == 0u) ? 1u : 0u;
        world_agent_place(w, a, (uint32_t)((int)CX[cl] + dx), (uint32_t)((int)CY[cl] + dy), pl);
    }
    /* High-ID trade request to verify WorldAgentSet + trade-visibility obs bit for agent >= 256. */
    world_agent_place(w, 1000, 3222, 3218, 0);
    world_agent_place(w, 1999, 3223, 3218, 0);
    world_set_add(&ec.agents[1999].trade_requests, 1000);

    WobsWorld ow;
    wobs_world_init(&ow, w->s, E->obs->st, N);
    wobs_index(w, &ow);

    int mismatch = 0, tested = 0;
    for (uint32_t a = 0; a < N; a++) {
        WobsAgent* oa = &ow.agents[a];
        wobs_slots_players(w, &ow, oa, a);
        /* Brute-force exact reference: top WOBS_PLAYERS sorted ascending by ((cheb << 16) | id). */
        uint32_t best[WOBS_PLAYERS];
        int bn = 0, visible = 0;
        int px = ow.agent_x[a], py = ow.agent_y[a], pp = ow.agent_p[a];
        for (uint32_t b = 0; b < N; b++) {
            if (b == a || ow.agent_p[b] != pp) continue;
            int dx = ow.agent_x[b] - px; if (dx < 0) dx = -dx;
            int dy = ow.agent_y[b] - py; if (dy < 0) dy = -dy;
            int d = dx > dy ? dx : dy;
            if (d > WOBS_VIEW) continue;
            visible++;
            uint32_t key = ((uint32_t)d << 16) | b;
            int pos = bn;
            while (pos > 0 && key < best[pos - 1]) {
                if (pos < WOBS_PLAYERS) best[pos] = best[pos - 1];
                pos--;
            }
            if (pos < WOBS_PLAYERS) {
                best[pos] = key;
                if (bn < WOBS_PLAYERS) bn++;
            }
        }
        if (oa->n_player != bn || oa->player_overflow != visible - bn) mismatch++;
        else {
            for (int k = 0; k < bn; k++)
                if (oa->player[k] != (uint16_t)(best[k] & 0xFFFFu)) mismatch++;
        }
        tested++;
    }
    CHECK(mismatch == 0 && tested == N, "2048-agent player slots and overflow match brute force (mismatches=%d)", mismatch);

    /* Full wobs_write on agent 1999: must observe agent 1000 with trade-request byte = 255. */
    uint8_t ob[WOBS_SIZE] = {0}, mk_buf[WMASK_SIZE] = {0};
    wobs_write(w, &ow, 1999, 0, ob, mk_buf);
    int saw_trade_1000 = 0;
    for (int k = 0; k < ow.agents[1999].n_player; k++) {
        if (ow.agents[1999].player[k] == 1000 && ob[WOBS_PLAYER_AT + k * WOBS_PLAYER_BYTES + 7] == 255)
            saw_trade_1000 = 1;
    }
    CHECK(saw_trade_1000 == 1, "agent 1999 wobs_write observes agent 1000 with trade_request flag=255");
    test_npc_tie_order(w, &ow);

    wobs_world_free(&ow);
    world_content_detach(w);
    world_econ_free(&ec);
    world_destroy(w);
    wm_market_free(mk);
}

static void test_semantic_combat_cues_and_fairness(void) {
    const WobsStatic* st = E->obs->st;
    reset_agent(3221, 3218, 0);
    tick();
    CHECK(OA->n_npc > 0, "Lumbridge has at least 1 observed NPC for cue test");
    uint32_t npc_idx = OA->npc[0].idx;
    int ax = AG->p.x, ay = AG->p.y;
    uint8_t pl = AG->plane;

    /* 1. Hit == Miss pre-landing cue invariance (WORLD_SWING_NPC vs WORLD_SWING_SPLASH, damage=25 vs 0) */
    uint8_t ob_hit[WOBS_SIZE] = {0}, ob_miss[WOBS_SIZE] = {0}, mk_buf[WMASK_SIZE] = {0};
    W->combat_event_n = 1;
    W->combat_events[0] = (WorldCombatEvent){WORLD_ENTITY_NPC | npc_idx, 0, 25, 0, WORLD_EVENT_ATTACK, WORLD_SWING_NPC, 0, WORLD_CUE_GENERIC, 3, 0};
    AG->c.in_n = 1;
    AG->c.q->in[0] = (WorldHitIn){W->tick + 3, npc_idx, 25, ATTACK_STYLE_RANGED, 0, 0, WORLD_CUE_RANGED, 0, 0};
    wobs_index(W, E->obs);
    wobs_invalidate(E->obs, 0);
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);

    W->combat_event_n = 1;
    W->combat_events[0] = (WorldCombatEvent){WORLD_ENTITY_NPC | npc_idx, 0, 0, 0, WORLD_EVENT_ATTACK, WORLD_SWING_SPLASH, 0, WORLD_CUE_GENERIC, 3, 0};
    AG->c.in_n = 1;
    AG->c.q->in[0] = (WorldHitIn){W->tick + 3, npc_idx, 0, ATTACK_STYLE_RANGED, 0, 0, WORLD_CUE_RANGED, 0, 0};
    wobs_index(W, E->obs);
    wobs_invalidate(E->obs, 0);
    wobs_write(W, E->obs, 0, 0, ob_miss, mk_buf);

    CHECK(memcmp(ob_hit + WOBS_EXT_NPC_CUE, ob_miss + WOBS_EXT_NPC_CUE, WOBS_NPCS) == 0,
          "WOBS_EXT_NPC_CUE is bit-for-bit identical for hit vs miss");
    CHECK(memcmp(ob_hit + WOBS_EXT_PROJECTILE, ob_miss + WOBS_EXT_PROJECTILE, 8) == 0,
          "WOBS_EXT_PROJECTILE is bit-for-bit identical for damage=25 vs damage=0");
    CHECK(ob_hit[WOBS_EXT_NPC_CUE + 0] == world_cue_u8(WORLD_CUE_GENERIC),
          "WOBS_EXT_NPC_CUE[0] encodes WORLD_CUE_GENERIC (%u)", ob_hit[WOBS_EXT_NPC_CUE + 0]);
    CHECK(ob_hit[WOBS_EXT_PROJECTILE + 0] == world_cue_u8(WORLD_CUE_RANGED) && ob_hit[WOBS_EXT_PROJECTILE + 1] == 3 * 16,
          "WOBS_EXT_PROJECTILE[0] encodes ranged cue and dt=3 (%u, %u)", ob_hit[WOBS_EXT_PROJECTILE + 0], ob_hit[WOBS_EXT_PROJECTILE + 1]);

    /* WORLD_CUE_NONE on WorldHitIn must NOT be exposed in WOBS_EXT_PROJECTILE */
    W->combat_event_n = 0;
    AG->c.in_n = 1;
    AG->c.q->in[0] = (WorldHitIn){W->tick + 2, npc_idx, 18, ATTACK_STYLE_MELEE, 0, 0, WORLD_CUE_NONE, 0, 0};
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    uint8_t zero8[8] = {0};
    CHECK(memcmp(ob_hit + WOBS_EXT_PROJECTILE, zero8, 8) == 0,
          "WorldHitIn with vis_cue==WORLD_CUE_NONE is not exposed in WOBS_EXT_PROJECTILE");

    /* 2. 3x3 Hazards: telegraphed blast (128) + active hazard (255), cleared when expired */
    AG->c.in_n = 0;
    W->combat.boss_blast_n = 1;
    W->combat.boss_blasts[0] = (WorldBossBlast){W->tick + 2, 0, osrs_world_pack_tile((uint32_t)(ax + 1), (uint32_t)(ay - 1), pl), 0, 20, 0};
    W->combat.boss_hazards_n = 1;
    W->combat.boss_hazards[0] = (WorldBossHazard){W->tick + 5, (uint16_t)(ax - 1), (uint16_t)(ay + 1), 0, pl, WORLD_HAZARD_BEAR_TRAP, 0, 0, {0, 0}};
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    int hz_ok = (ob_hit[WOBS_EXT_HAZARD + 2] == 128 && ob_hit[WOBS_EXT_HAZARD + 6] == 255);
    for (int c = 0; c < 9; c++)
        if (c != 2 && c != 6 && ob_hit[WOBS_EXT_HAZARD + c] != 0) hz_ok = 0;
    CHECK(hz_ok, "3x3 hazard grid sets blast=128 at (+1,-1) and hazard=255 at (-1,+1), 0 elsewhere");
    W->combat.boss_blast_n = 0;
    W->combat.boss_hazards_n = 0;
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    uint8_t zero9[9] = {0};
    CHECK(memcmp(ob_hit + WOBS_EXT_HAZARD, zero9, 9) == 0, "3x3 hazard grid clears to 0 when expired");

    /* 3. Hitsplats: normal taken + max dealt, 0-splat, cleared on quiet tick */
    W->combat_event_n = 2;
    W->combat_events[0] = (WorldCombatEvent){WORLD_ENTITY_NPC | npc_idx, 0, 12, 0, WORLD_EVENT_HIT, WORLD_SWING_NPC, 0, 0, 0, 0};
    W->combat_events[1] = (WorldCombatEvent){0, WORLD_ENTITY_NPC | npc_idx, 20, 0, WORLD_EVENT_HIT, WORLD_SWING_WEAPON, 0, 0, 0, 1};
    wobs_index(W, E->obs);
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    CHECK(ob_hit[WOBS_EXT_HITS + 0] == wobs_log8_u64(st, 12) && ob_hit[WOBS_EXT_HITS + 1] == 170 &&
          ob_hit[WOBS_EXT_HITS + 2] == wobs_log8_u64(st, 20) && ob_hit[WOBS_EXT_HITS + 3] == 255,
          "WOBS_EXT_HITS encodes normal taken (12, 170) and max dealt (20, 255)");
    W->combat_event_n = 1;
    W->combat_events[0] = (WorldCombatEvent){WORLD_ENTITY_NPC | npc_idx, 0, 0, 0, WORLD_EVENT_HIT, WORLD_SWING_NPC, 0, 0, 0, 0};
    wobs_index(W, E->obs);
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    CHECK(ob_hit[WOBS_EXT_HITS + 0] == 0 && ob_hit[WOBS_EXT_HITS + 1] == 85,
          "WOBS_EXT_HITS encodes 0-splat (0, 85)");
    W->combat_event_n = 0;
    wobs_index(W, E->obs);
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    uint8_t zero4[4] = {0};
    CHECK(memcmp(ob_hit + WOBS_EXT_HITS, zero4, 4) == 0, "WOBS_EXT_HITS clears to 0 on quiet tick");

    /* 4. GE qty: active offer writes wobs_qty8_fast and clears when empty */
    W->econ->ge_mask[0] = 1u;
    WmSlot* sl = wm_slot(&W->econ->ge, 0, 0);
    memset(sl, 0, sizeof(*sl));
    sl->state = WM_SLOT_BUY;
    sl->item = 0;
    sl->qty = 500;
    sl->price = 100;
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    CHECK(ob_hit[WOBS_EXT_GE_QTY + 0] == wobs_qty8_fast(st, 500),
          "WOBS_EXT_GE_QTY[0] matches wobs_qty8_fast(500) (%u)", ob_hit[WOBS_EXT_GE_QTY + 0]);
    W->econ->ge_mask[0] = 0u;
    wobs_write(W, E->obs, 0, 0, ob_hit, mk_buf);
    CHECK(memcmp(ob_hit + WOBS_EXT_GE_QTY, zero8, 8) == 0, "WOBS_EXT_GE_QTY clears to 0 when empty");
}

static void test_semantic_social_projectiles_and_overflow(void) {
    const WobsStatic* st = E->obs->st;
    const uint32_t N = 12;
    World* w = world_create(W->s, 777ull, N);
    WorldMarket* mk = wm_market_create(1, N, 777ull);
    WorldEcon ec;
    world_econ_init(&ec, w, mk, 0, 128);
    w->econ = &ec;
    world_content_attach(w, &world_env_content);
    w->tick = 100;

    uint16_t sword = obj_named("bronze_sword");
    uint16_t bow = obj_named("shortbow");
    uint16_t staff = obj_named("staff_of_air");
    for (uint32_t i = 0; i < N; i++) {
        for (int k = 0; k < OSRS_WORN_SLOTS; k++) w->agents[i].worn.obj[k] = OSRS_OBJ_NONE;
    }
    world_agent_place(w, 0, 3221, 3218, 0);
    w->agents[0].c.skull_until = w->tick + 50;

    /* 10 nearby peers (1..10) -> overflow = 2; agent 11 far away */
    for (uint32_t i = 1; i <= 10; i++) world_agent_place(w, i, 3221 + (int)i, 3218, 0);
    world_agent_place(w, 11, 3250, 3250, 0);

    /* Agent 1 (slot 0): unarmed, Protect Melee, attacking agent 0 */
    w->agents[1].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    w->agents[1].ix = (WorldTarget){.handle = 0, .kind = WORLD_TARGET_PLAYER, .op = WORLD_PLAYER_ATTACK_OP};
    /* Agent 2 (slot 1): melee weapon, Protect Missiles, following agent 0 */
    w->agents[2].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = sword;
    w->agents[2].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES);
    w->agents[2].ix = (WorldTarget){.handle = 0, .kind = WORLD_TARGET_PLAYER, .op = WORLD_PLAYER_FOLLOW_OP};
    /* Agent 3 (slot 2): ranged weapon, Protect Magic */
    w->agents[3].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = bow;
    w->agents[3].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    /* Agent 4 (slot 3): magic staff, Smite */
    w->agents[4].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = staff;
    w->agents[4].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE);
    /* Agent 5 (slot 4): Redemption */
    w->agents[5].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_REDEMPTION);

    /* In-flight projectiles: NPC at dt=5, NPC at dt=2, PvP from agent 2 at dt=3 */
    w->agents[0].c.in_n = 2;
    w->agents[0].c.q->in[0] = (WorldHitIn){w->tick + 5, 0, 10, ATTACK_STYLE_RANGED, 0, 0, WORLD_CUE_RANGED, 0, 0};
    w->agents[0].c.q->in[1] = (WorldHitIn){w->tick + 2, 0, 10, ATTACK_STYLE_NONE, 0, 0, WORLD_CUE_SPECIAL, 0, 0};
    w->agents[2].c.out_n = 1;
    w->agents[2].c.q->out[0] = (WorldHitOut){w->tick + 3, 0, 14, WORLD_HIT_PLAYER, 0, OSRS_OBJ_NONE, 0, 0, 0, 0, 0, 0, 0, WORLD_CUE_MAGIC, 0};
    w->agents[0].c.pvp_in_count = 1;
    world_aset_add(&w->agents[0].c.q->pvp_from, 2);

    WobsWorld ow;
    wobs_world_init(&ow, w->s, st, N);
    wobs_index(w, &ow);
    uint8_t ob[WOBS_SIZE] = {0}, mk_buf[WMASK_SIZE] = {0};
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    uint32_t base_objs = ow.agents[0].n_obj + ow.agents[0].obj_overflow;

    /* Add 11 ground objs spread across nearby tiles -> exact overflow = base_objs + 11 - WOBS_OBJS */
    for (int g = 0; g < 11; g++) {
        uint32_t gtile = osrs_world_pack_tile(3221u + (uint32_t)(g % 4), 3218u + (uint32_t)(g / 4), 0);
        world_obj_add(w, sword, 1, gtile, WORLD_NO_OWNER, 0, 500);
    }

    /* In-slot trade request only (agent 1) -> social_self[3] == 0 */
    world_set_add(&ec.agents[0].trade_requests, 1);

    wobs_index(w, &ow);
    wobs_write(w, &ow, 0, 0, ob, mk_buf);

    CHECK(ob[WOBS_EXT_PLAYER_GEAR + 0] == 0 && ob[WOBS_EXT_PLAYER_GEAR + 1] == 85 &&
          ob[WOBS_EXT_PLAYER_GEAR + 2] == 170 && ob[WOBS_EXT_PLAYER_GEAR + 3] == 255,
          "WOBS_EXT_PLAYER_GEAR encodes unarmed/melee/ranged/magic (%u,%u,%u,%u)",
          ob[WOBS_EXT_PLAYER_GEAR + 0], ob[WOBS_EXT_PLAYER_GEAR + 1], ob[WOBS_EXT_PLAYER_GEAR + 2], ob[WOBS_EXT_PLAYER_GEAR + 3]);
    CHECK(ob[WOBS_EXT_PLAYER_OVERHEAD + 0] == 51 && ob[WOBS_EXT_PLAYER_OVERHEAD + 1] == 102 &&
          ob[WOBS_EXT_PLAYER_OVERHEAD + 2] == 153 && ob[WOBS_EXT_PLAYER_OVERHEAD + 3] == 204 &&
          ob[WOBS_EXT_PLAYER_OVERHEAD + 4] == 255,
          "WOBS_EXT_PLAYER_OVERHEAD encodes melee/missiles/magic/smite/redemption");
    CHECK(ob[WOBS_EXT_SOCIAL_SELF + 0] == 255 && ob[WOBS_EXT_SOCIAL_SELF + 1] == 255 &&
          ob[WOBS_EXT_SOCIAL_SELF + 2] == 255 && ob[WOBS_EXT_SOCIAL_SELF + 3] == 0,
          "WOBS_EXT_SOCIAL_SELF encodes skull=255, peer_atk=255, peer_fol=255, in-slot trade off_slot=0");
    CHECK(ob[WOBS_EXT_OVERFLOW + 1] == wobs_log8_u64(st, 2),
          "WOBS_EXT_OVERFLOW[1] reports player overflow=2 (%u vs %u)", ob[WOBS_EXT_OVERFLOW + 1], wobs_log8_u64(st, 2));
    uint32_t exp_obj_ov = base_objs + 11u - WOBS_OBJS;
    CHECK(ob[WOBS_EXT_OVERFLOW + 3] == wobs_log8_u64(st, exp_obj_ov),
          "WOBS_EXT_OVERFLOW[3] reports ground obj overflow=%u (%u vs %u)", exp_obj_ov, ob[WOBS_EXT_OVERFLOW + 3], wobs_log8_u64(st, exp_obj_ov));
    CHECK(ob[WOBS_EXT_PROJECTILE + 0] == world_cue_u8(WORLD_CUE_SPECIAL) && ob[WOBS_EXT_PROJECTILE + 1] == 2 * 16 &&
          ob[WOBS_EXT_PROJECTILE + 4] == world_cue_u8(WORLD_CUE_MAGIC) && ob[WOBS_EXT_PROJECTILE + 5] == 3 * 16 &&
          ob[WOBS_EXT_PROJECTILE + 6] == wobs_off(2) && ob[WOBS_EXT_PROJECTILE + 7] == wobs_off(0),
          "WOBS_EXT_PROJECTILE sorts 2 soonest (NPC dt=2 special, PvP dt=3 magic at dx=+2,dy=0)");

    /* Add off-slot trade request from distant agent 11 -> social_self[3] == 255 */
    world_set_add(&ec.agents[0].trade_requests, 11);
    /* Clear projectiles -> verify clearing on next tick */
    w->agents[0].c.in_n = 0;
    w->agents[0].c.pvp_in_count = 0;
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    CHECK(ob[WOBS_EXT_SOCIAL_SELF + 3] == 255, "off-slot trade request from agent 11 sets WOBS_EXT_SOCIAL_SELF[3]==255");
    uint8_t zero8[8] = {0};
    CHECK(memcmp(ob + WOBS_EXT_PROJECTILE, zero8, 8) == 0, "WOBS_EXT_PROJECTILE clears to 0 when empty");

    /* Live world_spinolyp_attack fairness check: both WORLD_SWING_NPC and WORLD_SWING_SPLASH emit identical WORLD_CUE_GENERIC. */
    uint32_t sp_i = WORLD_NONE32;
    for (uint32_t si = 0; si < w->s->npc_spawn_count; si++) {
        if (world_npc_is_spinolyp(world_npc_def_id(w, si))) { sp_i = si; break; }
    }
    CHECK(sp_i != WORLD_NONE32, "found live Spinolyp spawn in world.bin");
    if (sp_i != WORLD_NONE32) {
        const WorldNpc* sn = &w->npcs[sp_i];
        world_agent_place(w, 0, (uint32_t)sn->x + 3u, (uint32_t)sn->y, sn->plane);
        w->agents[0].p.base[OSRS_SKILL_DEFENCE] = w->agents[0].p.current[OSRS_SKILL_DEFENCE] = 99;
        w->agents[0].p.base[OSRS_SKILL_HITPOINTS] = w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        int saw_npc = 0, saw_splash = 0, all_generic = 1;
        for (uint32_t t = 0; t < 200 && (!saw_npc || !saw_splash); t++) {
            w->tick = 1000u + t;
            w->combat_event_n = 0;
            w->agents[0].c.in_n = 0;
            world_spinolyp_attack(w, sp_i, 0);
            if (w->combat_event_n > 0) {
                const WorldCombatEvent* ev = &w->combat_events[w->combat_event_n - 1];
                if (ev->swing == WORLD_SWING_NPC) saw_npc = 1;
                if (ev->swing == WORLD_SWING_SPLASH) saw_splash = 1;
                if (ev->cue != WORLD_CUE_GENERIC) all_generic = 0;
            }
            if (w->agents[0].c.in_n > 0 && w->agents[0].c.q->in[0].vis_cue != WORLD_CUE_GENERIC) all_generic = 0;
        }
        CHECK(saw_npc && saw_splash && all_generic,
              "live world_spinolyp_attack emits identical WORLD_CUE_GENERIC on both hit and splash (npc=%d splash=%d ok=%d)",
              saw_npc, saw_splash, all_generic);
    }

    /* Live PvP Karil's + Amulet of the Damned leak test: all 8 WOBS_EXT_PROJECTILE bytes must be bit-for-bit identical
       between a Karil double-hit proc (out_n==2) and a single miss (out_n==1, damage==0); meanwhile a true 2-arrow Dark Bow
       attack MUST populate both projectile slots. */
    {
        world_agent_place(w, 0, 3220, 3600, 0); /* Wilderness target */
        world_agent_place(w, 1, 3224, 3600, 0); /* Wilderness attacker at dist=4 */
        WorldAgent* tgt = &w->agents[0];
        WorldAgent* atk = &w->agents[1];
        for (int s_i = 0; s_i < OSRS_SKILL_COUNT; s_i++) {
            tgt->p.base[s_i] = tgt->p.current[s_i] = 99;
            atk->p.base[s_i] = atk->p.current[s_i] = 99;
        }
        for (int k = 0; k < OSRS_WORN_SLOTS; k++) {
            tgt->worn.obj[k] = OSRS_OBJ_NONE;
            atk->worn.obj[k] = OSRS_OBJ_NONE;
        }
        atk->worn.obj[OSRS_WEARPOS_HAT] = 4732;        /* Karil's coif */
        atk->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 4734; /* Karil's crossbow */
        atk->worn.obj[OSRS_WEARPOS_TORSO] = 4736;      /* Karil's leathertop */
        atk->worn.obj[OSRS_WEARPOS_LEGS] = 4738;       /* Karil's leatherskirt */
        atk->worn.obj[OSRS_WEARPOS_FRONT] = 12851;     /* Amulet of the Damned */
        atk->worn.obj[OSRS_WEARPOS_QUIVER] = obj_named("barrows_karil_ammo");
        atk->worn.count[OSRS_WEARPOS_QUIVER] = 500;
        atk->worn.rev++;
        tgt->worn.rev++;
        WorldTarget pt = {.handle = 0, .kind = WORLD_TARGET_PLAYER, .op = WORLD_PLAYER_ATTACK_OP};
        uint8_t proj_proc[8] = {0}, proj_miss[8] = {0};
        int got_proc = 0, got_miss = 0;
        for (uint32_t t = 0; t < 200 && (!got_proc || !got_miss); t++) {
            w->tick = 2000u + t;
            w->combat_event_n = 0;
            atk->c.out_n = 0;
            tgt->c.in_n = 0;
            tgt->c.pvp_in_count = 0;
            world_aset_clear(&tgt->c.q->pvp_from);
            tgt->c.pvp_from_overflow = 0;
            tgt->p.current[OSRS_SKILL_HITPOINTS] = 99;
            atk->action_delay = 0;
            atk->c.spec_obj = OSRS_OBJ_NONE;
            world_attack_player(w, 1, &pt);
            if (atk->c.out_n == 2 && !got_proc) {
                wobs_index(w, &ow);
                wobs_write(w, &ow, 0, 0, ob, mk_buf);
                memcpy(proj_proc, ob + WOBS_EXT_PROJECTILE, 8);
                got_proc = 1;
            } else if (atk->c.out_n == 1 && atk->c.q->out[0].damage == 0 && !got_miss) {
                wobs_index(w, &ow);
                wobs_write(w, &ow, 0, 0, ob, mk_buf);
                memcpy(proj_miss, ob + WOBS_EXT_PROJECTILE, 8);
                got_miss = 1;
            }
        }
        CHECK(got_proc && got_miss && proj_proc[0] == world_cue_u8(WORLD_CUE_RANGED) && proj_proc[4] == 0 &&
              memcmp(proj_proc, proj_miss, 8) == 0,
              "Karil Damned proc vs miss emits bit-identical 8 projectile bytes (proc=%d miss=%d p0=%u p4=%u)",
              got_proc, got_miss, proj_proc[0], proj_proc[4]);

        /* True 2-arrow launch (Dark Bow): both projectile slots must be visibly populated. */
        atk->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 11235; /* Dark bow */
        atk->worn.obj[OSRS_WEARPOS_QUIVER] = 892;       /* Rune arrow */
        atk->worn.count[OSRS_WEARPOS_QUIVER] = 500;
        atk->worn.rev++;
        w->tick = 2500u;
        w->combat_event_n = 0;
        atk->c.out_n = 0;
        tgt->c.in_n = 0;
        tgt->c.pvp_in_count = 0;
        world_aset_clear(&tgt->c.q->pvp_from);
        tgt->c.pvp_from_overflow = 0;
        atk->action_delay = 0;
        world_attack_player(w, 1, &pt);
        wobs_index(w, &ow);
        wobs_write(w, &ow, 0, 0, ob, mk_buf);
        CHECK(atk->c.out_n == 2 && ob[WOBS_EXT_PROJECTILE + 0] == world_cue_u8(WORLD_CUE_RANGED) &&
              ob[WOBS_EXT_PROJECTILE + 4] == world_cue_u8(WORLD_CUE_RANGED),
              "Dark Bow 2-arrow launch populates both WOBS_EXT_PROJECTILE slots (%u, %u)",
              ob[WOBS_EXT_PROJECTILE + 0], ob[WOBS_EXT_PROJECTILE + 4]);
    }

    wobs_world_free(&ow);
    world_content_detach(w);
    world_econ_free(&ec);
    world_destroy(w);
    wm_market_free(mk);
}

static void test_farming_hunter_slayer_mask_parity(void) {
    World* w = world_create(W->s, 0xFA4100ull, 2);
    WorldMarket* mk = wm_market_create(1, 2, 0xFA4100ull);
    WorldEcon ec;
    world_econ_init(&ec, w, mk, 0, 128);
    w->econ = &ec;
    world_content_attach(w, &world_env_content);
    WobsWorld ow;
    wobs_world_init(&ow, W->s, E->obs->st, 2);
    uint8_t ob[OBS_SIZE], mk_buf[WMASK_SIZE];

    /* 1. Hunter trap lay mask + ownership mask across 2 agents */
    WorldAgent* a0 = &w->agents[0];
    WorldAgent* a1 = &w->agents[1];
    world_agent_place(w, 0, 3222, 3218, 0);
    world_agent_place(w, 1, 3223, 3218, 0);
    osrs_obj_inv_clear(&a0->inv);
    osrs_obj_inv_clear(&a1->inv);
    osrs_obj_inv_add(&a0->inv, 10006u, 2); /* slot 0: stackable bird snares */
    osrs_obj_inv_add(&a0->inv, 10008u, 1); /* slot 1: box trap (needs Hunter 27 + Eagles' Peak) */
    a0->inv.rev++;
    wobs_index(w, &ow);
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    CHECK(a0->inv.obj[0] == 10006u && a0->inv.obj[1] == 10008u &&
          mk_buf[WMASK_INV + 1 + 0 * WOBS_OPS] == 1 && mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS] == 0,
          "Hunter lvl 1 allows bird snare lay (slot 0=%u) and masks box trap (slot 1=%u)",
          mk_buf[WMASK_INV + 1 + 0 * WOBS_OPS], mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS]);

    /* Hunter lvl 27: box trap still masked before Eagles' Peak, unmasked once unlocked, and masked on void slot */
    world_skill_set_level(&a0->p, OSRS_SKILL_HUNTER, 27);
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    CHECK(mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS] == 0, "Box trap masked at Hunter 27 before Eagles' Peak (%u)",
          mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS]);
    osrs_quest_var_set(a0->quest, OSRS_QUEST_DEFS[OSRS_QUEST_EAGLESPEAK].progress, 40);
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    CHECK(mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS] == 1, "Box trap unmasked at Hunter 27 after Eagles' Peak (%u)",
          mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS]);
    world_agent_place(w, 0, 1024, 1280, 0); /* in-bounds OSRS_WORLD_VOID_SLOT */
    wobs_index(w, &ow);
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    CHECK(mk_buf[WMASK_INV + 1 + 0 * WOBS_OPS] == 0 && mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS] == 0,
          "Void slot masks both bird snare (%u) and box trap (%u)",
          mk_buf[WMASK_INV + 1 + 0 * WOBS_OPS], mk_buf[WMASK_INV + 1 + 1 * WOBS_OPS]);
    world_skill_set_level(&a0->p, OSRS_SKILL_HUNTER, 1);
    world_agent_place(w, 0, 3222, 3218, 0);

    /* Lay trap on (3222,3218,0) via WHT: at lvl 1 cap (1 trap), second snare must be masked off, and agent 1 cannot click agent 0's trap */
    WhtWorld* hw = w->skill->other->hunt;
    uint32_t ttile = osrs_world_pack_tile(3222, 3218, 0);
    hw->traps[0] = (WhtTrap){.tile = ttile, .due = w->tick + 100u, .owner = 0, .kind = 0, .state = WHT_SET,
                             .src = world_loc_add(w, hw->ix->def[0][WHT_LOC_SET], ttile, WHT_SHAPE_ANGLE, 0)};
    hw->n = 1;
    world_agent_place(w, 0, 3221, 3218, 0);
    wobs_index(w, &ow);
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    wobs_write(w, &ow, 1, 0, ob, mk_buf);
    int a1_trap_ops = 0;
    for (int k = 0; k < ow.agents[1].n_loc; k++)
        if (ow.agents[1].loc[k].tile == ttile)
            for (int j = 0; j < WOBS_OPS; j++) a1_trap_ops |= mk_buf[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + j];
    wobs_write(w, &ow, 0, 0, ob, mk_buf);
    int a0_trap_op1 = 0, a0_trap_op2 = 0;
    for (int k = 0; k < ow.agents[0].n_loc; k++)
        if (ow.agents[0].loc[k].tile == ttile) {
            a0_trap_op1 = mk_buf[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS];
            a0_trap_op2 = mk_buf[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + 1];
        }
    CHECK(mk_buf[WMASK_INV + 1 + 0 * WOBS_OPS] == 0 && a0_trap_op1 == 1 && a0_trap_op2 == 0 && a1_trap_ops == 0,
          "At trap cap: lay masked (%u), owner op1=%u op2=%u, non-owner ops=%d",
          mk_buf[WMASK_INV + 1 + 0 * WOBS_OPS], a0_trap_op1, a0_trap_op2, a1_trap_ops);

    /* 2. Farming: WOBS_EXT_SKILL_JOB=255 during rake, Magic Secateurs on diseased tree patch, full inv masks harvest */
    WfmWorld* fm = w->skill->other->farm;
    uint32_t tree_p = WORLD_NONE32, tree_src = 0, allot_p = WORLD_NONE32, allot_src = 0;
    for (uint32_t i = 0; i < fm->ix->place_n; i++) {
        uint32_t p = fm->ix->places[i].patch;
        if (tree_p == WORLD_NONE32 && wfm_tree_like(fm->ix->patches[p].type)) { tree_p = p; tree_src = fm->ix->places[i].src; }
        if (allot_p == WORLD_NONE32 && fm->ix->patches[p].type == SKILL_PATCH_ALLOTMENT) { allot_p = p; allot_src = fm->ix->places[i].src; }
    }
    CHECK(tree_p != WORLD_NONE32 && allot_p != WORLD_NONE32, "Found tree and allotment patches");
    if (tree_p != WORLD_NONE32 && allot_p != WORLD_NONE32) {
        uint8_t tree_crop = 0;
        for (uint32_t ci = 0; ci < sizeof(SKILL_CROP) / sizeof(SKILL_CROP[0]); ci++)
            if (SKILL_CROP[ci].patch == fm->ix->patches[tree_p].type) { tree_crop = (uint8_t)(ci + 1u); break; }
        CHECK(tree_crop != 0, "Found tree crop index (%u)", tree_crop);
        WfmPatch* tp = wfm_touch(w, fm, 0, tree_p);
        tp->state = WFM_DISEASED;
        tp->crop = tree_crop;
        tp->since = w->tick;
        WobsLoc tl = {.src = tree_src};
        osrs_obj_inv_clear(&a0->inv);
        osrs_obj_inv_add(&a0->inv, SKILL_FARM_MAGIC_SECATEURS, 1);
        a0->inv.rev++;
        CHECK(wobs_farm_op_ok(w, 0, &tl) == 1 && wobs_farm_use_ok(w, 0, &tl, SKILL_FARM_MAGIC_SECATEURS) == 1,
              "Magic Secateurs allowed on diseased tree patch in op & use masks");

        uint8_t pot_crop = 0;
        for (uint32_t ci = 0; ci < sizeof(SKILL_CROP) / sizeof(SKILL_CROP[0]); ci++)
            if (SKILL_CROP[ci].crop_obj == 1942u) { pot_crop = (uint8_t)(ci + 1u); break; }
        CHECK(pot_crop != 0, "Found potato crop index (%u)", pot_crop);
        WfmPatch* ap = wfm_touch(w, fm, 0, allot_p);
        ap->state = WFM_GROWN;
        ap->crop = pot_crop;
        ap->count = 3;
        WobsLoc al = {.src = allot_src};
        osrs_obj_inv_clear(&a0->inv);
        osrs_obj_inv_add(&a0->inv, SKILL_FARM_SPADE, 1);
        while (osrs_obj_inv_free_slots(&a0->inv) > 0) osrs_obj_inv_add(&a0->inv, 1511u, 1);
        a0->inv.rev++;
        CHECK(wobs_farm_op_ok(w, 0, &al) == 0, "Full inventory masks out allotment harvest");

        /* Queued WSO_S_FARM_RAKE sets WOBS_EXT_SKILL_JOB = 255 */
        w_queue_at(w, 0, WORLD_QUEUE_WEAK, WSO_S_FARM_RAKE, w->tick + 2u, (int32_t)allot_p);
        wobs_write(w, &ow, 0, 0, ob, mk_buf);
        CHECK(ob[WOBS_EXT_SKILL_JOB] == 255, "WOBS_EXT_SKILL_JOB == 255 while WSO_S_FARM_RAKE queued (got %u)", ob[WOBS_EXT_SKILL_JOB]);
    }

    wobs_world_free(&ow);
    world_content_detach(w);
    world_econ_free(&ec);
    world_destroy(w);
    wm_market_free(mk);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = &v.envs[0], W = E->world, AG = &W->agents[0], OA = &E->obs->agents[0];
    test_layout_invariants();
    test_slayer_and_quest_no_truncation();
    test_compasses_15_locations();
    test_makex_combat_and_sel_self_cancel();
    test_makex_pvp_timing();
    test_drink_head_gating();
    test_shop_duplicate_tool_mask();
    test_trade_modal_masks();
    test_shop_non_gp_currency_mask();
    test_quest_compass_multiloc_altar();
    test_mega_2048_obs_spatial_grid();
    test_semantic_combat_cues_and_fairness();
    test_semantic_social_projectiles_and_overflow();
    test_farming_hunter_slayer_mask_parity();
    CHECK(illegal == 0, "0 illegal masked actions sent (got %d)", illegal);
    printf("test_world_v8_obs: %d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails ? 1 : 0;
}
