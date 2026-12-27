/* Regression tests for v8 Worker 1:
   1. Standing under combat NPC (1x1, 2x2, 3x3) steps out & attacks; frozen NPC stays put.
   2. Same-tick Karambwan+Potion, Shark+Potion, and Shark+Brew+Karambwan triple-eat via held_slot.
   3. Same-tick DROP+TAKE ping-pong blocked (0-on-ground & 1-on-ground); drop-junk+take-loot works.
   4. Tears of Guthix cross-life cleanup via world_content_agent_logout (no world_abort in fresh world).
   5. Generic climbs & non-generic transports never land on blocked / 0-step tiles (incl. Gatehouse 16683).
   6. Cross-life hygiene (heroes, ix, retal_source, private drops, acct.house), pvp_hitter/aggr_npc init,
      28/28 exact-fee grave & Death's Office reclaim, and TzHaar safe-death combat clear.
   7. Dense-world player slots, overflow, action masks and decoded targets. */
#include "ocean/osrs/tests/world_env_fixture.h"

static int checks, fails;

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
    world_abort("test_world_v8_core: missing obj");
    return OSRS_OBJ_NONE;
}

static uint32_t find_melee_npc_of_size(World* w, int sz) {
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &w->s->npc_spawns[i];
        if (sp->move != OSRS_WORLD_MOVE_NORMAL || osrs_world_tile_plane(sp->tile) != 0) continue;
        WorldNpc* n = &w->npcs[i];
        if (n->size != sz) continue;
        WorldNpcCombat* nc = &w->combat.npc[i];
        if (nc->def == WORLD_NONE16 || !(nc->flags & WORLD_NPC_CAN_ATTACK)) continue;
        const OsrsNpcDef* d = &OSRS_NPC_DEFS[nc->def];
        if (world_npc_style(d->styles) != ATTACK_STYLE_MELEE || d->max_hit < 1 || d->max_range < 4) continue;
        if (world_gwd_npc_room(d->npc_id) != WORLD_GWD_NONE) continue;
        if (d->npc_id == WORLD_NPC_TREUS_DAYTH || d->npc_id == WORLD_NPC_AGRITH_NAAR || d->npc_id == WORLD_NPC_DESSOUS ||
            d->npc_id == WORLD_NPC_CORPOREAL_BEAST || d->npc_id == WORLD_NPC_GIANT_MOLE)
            continue;
        int open = 0;
        static const int DX[4] = {0, 1, 0, -1}, DY[4] = {1, 0, -1, 0};
        for (int k = 0; k < 4; k++)
            if (world_npc_can_step(w, n, sp->move, DX[k], DY[k]) > 0) open++;
        if (open >= 2) return i;
    }
    world_abort("test_world_v8_core: no melee npc of requested size");
    return WORLD_NONE32;
}

static void step_world_noop(World* w, WorldScratch* sc, WorldInput* in) {
    memset(in, 0, w->agent_count * sizeof(*in));
    world_step(w, sc, in);
}

/* 1. Under-NPC step-out for 1x1, 2x2, 3x3 melee NPCs + frozen hold. */
static void test_under_npc_step_out(void) {
    printf("1. under-NPC step-out (1x1, 2x2, 3x3 + frozen)\n");
    const int sizes[3] = {1, 2, 3};
    for (int si = 0; si < 3; si++) {
        int sz = sizes[si];
        WenvVec v = wenv_make(1, 1, 1, NULL, 0);
        World* w = v.envs[0].world;
        WorldScratch* sc = world_scratch_create();
        WorldInput in[1];
        WorldAgent* a = &w->agents[0];
        world_skill_set_level(&a->p, OSRS_SKILL_HITPOINTS, 99);
        world_skill_set_level(&a->p, OSRS_SKILL_DEFENCE, 1);
        a->c.auto_retaliate = 0;

        uint32_t ni = find_melee_npc_of_size(w, sz);
        WorldNpc* n = &w->npcs[ni];
        WorldNpcCombat* nc = &w->combat.npc[ni];
        uint32_t ux = (uint32_t)(n->x + sz / 2), uy = (uint32_t)(n->y + sz / 2);
        world_agent_place(w, 0, ux, uy, n->plane);
        n->mode = WORLD_NPC_COMBAT;
        nc->target = 0;
        nc->action_clock = w->tick;
        world_npc_combat_activate(w, ni);
        world_npc_turn_wake(w, ni);

        int stepped_off = 0, attacks = 0;
        uint32_t prev_clock = nc->action_clock;
        for (int t = 0; t < 40; t++) {
            step_world_noop(w, sc, in);
            if (!encounter_entity_footprints_overlap(a->p.x, a->p.y, 1, n->x, n->y, n->size)) stepped_off = 1;
            if (nc->action_clock > prev_clock) attacks++, prev_clock = nc->action_clock;
            a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        }
        CHECK(stepped_off, "size %dx%d melee npc %u never stepped off player", sz, sz, ni);
        CHECK(attacks > 0, "size %dx%d melee npc %u never attacked after stepping out (attacks=%d)", sz, sz, ni, attacks);
        world_scratch_destroy(sc);
        wenv_free(&v);
    }

    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    World* w = v.envs[0].world;
    WorldScratch* sc = world_scratch_create();
    WorldInput in[1];
    WorldAgent* a = &w->agents[0];
    world_skill_set_level(&a->p, OSRS_SKILL_HITPOINTS, 99);
    a->c.auto_retaliate = 0;
    uint32_t ni = find_melee_npc_of_size(w, 1);
    WorldNpc* n = &w->npcs[ni];
    WorldNpcCombat* nc = &w->combat.npc[ni];
    uint16_t nx0 = n->x, ny0 = n->y;
    world_agent_place(w, 0, nx0, ny0, n->plane);
    n->mode = WORLD_NPC_COMBAT;
    n->flags |= WORLD_NPC_FROZEN;
    nc->frozen_until = w->tick + 8;
    nc->target = 0;
    nc->action_clock = w->tick;
    world_npc_combat_activate(w, ni);
    world_npc_turn_wake(w, ni);
    int moved_while_frozen = 0;
    for (int t = 0; t < 6; t++) {
        step_world_noop(w, sc, in);
        if (n->x != nx0 || n->y != ny0) moved_while_frozen = 1;
    }
    CHECK(!moved_while_frozen, "frozen 1x1 npc stepped out while frozen");
    int stepped_after = 0;
    for (int t = 0; t < 10; t++) {
        step_world_noop(w, sc, in);
        if (!encounter_entity_footprints_overlap(a->p.x, a->p.y, 1, n->x, n->y, n->size)) stepped_after = 1;
    }
    CHECK(stepped_after, "npc failed to step out after freeze expired");
    world_scratch_destroy(sc);
    wenv_free(&v);
}

/* 2. Same-tick Karambwan+Potion, Shark+Potion, and triple-eat. */
static void test_combo_eat_same_tick(void) {
    printf("2. same-tick Karambwan+Potion, Shark+Potion, triple-eat\n");
    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    World* w = v.envs[0].world;
    WorldScratch* sc = world_scratch_create();
    WorldAgent* a = &w->agents[0];
    uint16_t shark = find_obj("shark");
    uint16_t kbw = find_obj("tbwt_cooked_karambwan");
    uint16_t brew4 = find_obj("4dosepotionofsaradomin");
    uint16_t brew3 = find_obj("3dosepotionofsaradomin");
    uint8_t shark_iop = (uint8_t)wobs_iop_with(shark, WORLD_ENV_OBJ_VERB_EAT);
    uint8_t kbw_iop = (uint8_t)wobs_iop_with(kbw, WORLD_ENV_OBJ_VERB_EAT);
    uint8_t brew_iop = (uint8_t)wobs_iop_with(brew4, WORLD_ENV_OBJ_VERB_DRINK);

    world_skill_set_level(&a->p, OSRS_SKILL_HITPOINTS, 99);

    /* Case A: Karambwan (held[1]) + Brew (held[2]) on the same tick. */
    osrs_obj_inv_clear(&a->inv);
    a->inv.obj[0] = kbw, a->inv.count[0] = 1;
    a->inv.obj[1] = brew4, a->inv.count[1] = 1;
    a->p.current[OSRS_SKILL_HITPOINTS] = 40;
    a->p.food_timer = a->p.potion_timer = a->p.karambwan_timer = 0;
    WorldInput in[1] = {{0}};
    in[0].held_slot[1] = 0, in[0].held_iop[1] = kbw_iop;
    in[0].held_slot[2] = 1, in[0].held_iop[2] = brew_iop;
    world_step(w, sc, in);
    CHECK(a->inv.obj[0] == OSRS_OBJ_NONE, "Karambwan not consumed in Karambwan+Brew combo");
    CHECK(a->inv.obj[1] == brew3, "Brew not consumed in Karambwan+Brew combo (got obj %u)", a->inv.obj[1]);
    CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 40 + 16 + 18,
          "Karambwan+Brew HP expected 74, got %d", a->p.current[OSRS_SKILL_HITPOINTS]);

    for (int t = 0; t < 4; t++) step_world_noop(w, sc, in);

    /* Case B: Shark (held[1]) + Brew (held[2]) at 90/99 HP: Shark 90->99, Brew 99->115! */
    osrs_obj_inv_clear(&a->inv);
    a->inv.obj[0] = shark, a->inv.count[0] = 1;
    a->inv.obj[1] = brew4, a->inv.count[1] = 1;
    a->p.current[OSRS_SKILL_HITPOINTS] = 90;
    memset(in, 0, sizeof(in));
    in[0].held_slot[1] = 0, in[0].held_iop[1] = shark_iop;
    in[0].held_slot[2] = 1, in[0].held_iop[2] = brew_iop;
    world_step(w, sc, in);
    CHECK(a->inv.obj[0] == OSRS_OBJ_NONE, "Shark not consumed in Shark+Brew combo");
    CHECK(a->inv.obj[1] == brew3, "Brew not consumed in Shark+Brew combo");
    CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 115,
          "Shark+Brew at 90/99 HP expected 115 overheal, got %d", a->p.current[OSRS_SKILL_HITPOINTS]);

    for (int t = 0; t < 4; t++) step_world_noop(w, sc, in);

    /* Case C: Triple-eat Shark (held[1]) + Brew (held[2]) + Karambwan (inv_op). */
    osrs_obj_inv_clear(&a->inv);
    a->inv.obj[0] = shark, a->inv.count[0] = 1;
    a->inv.obj[1] = brew4, a->inv.count[1] = 1;
    a->inv.obj[2] = kbw, a->inv.count[2] = 1;
    a->p.current[OSRS_SKILL_HITPOINTS] = 40;
    memset(in, 0, sizeof(in));
    in[0].held_slot[1] = 0, in[0].held_iop[1] = shark_iop;
    in[0].held_slot[2] = 1, in[0].held_iop[2] = brew_iop;
    in[0].inv_op = WORLD_INV_OP, in[0].inv_slot = 2, in[0].inv_iop = kbw_iop;
    world_step(w, sc, in);
    CHECK(a->inv.obj[0] == OSRS_OBJ_NONE && a->inv.obj[1] == brew3 && a->inv.obj[2] == OSRS_OBJ_NONE,
          "Triple-eat did not consume all 3 items");
    CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 40 + 20 + 16 + 18,
          "Triple-eat HP expected 94, got %d", a->p.current[OSRS_SKILL_HITPOINTS]);

    world_scratch_destroy(sc);
    wenv_free(&v);
}

/* 3. Same-tick DROP + TAKE ping-pong prevention. */
static void test_drop_take_ping_pong(void) {
    printf("3. same-tick DROP+TAKE ping-pong\n");
    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    World* w = v.envs[0].world;
    WorldScratch* sc = world_scratch_create();
    WorldAgent* a = &w->agents[0];
    uint16_t ranarr = 207;
    uint16_t bones = find_obj("bones");
    uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);

    osrs_obj_inv_clear(&a->inv);
    a->inv.obj[0] = ranarr, a->inv.count[0] = 1;
    a->inv.obj[1] = bones, a->inv.count[1] = 1;
    w->tally[0].drops = w->tally[0].takes = 0;

    /* Case A: 0 on ground, drop ranarr + click take ranarr same tick. */
    WorldInput in[1] = {{0}};
    in[0].inv_op = WORLD_INV_DROP, in[0].inv_slot = 0;
    in[0].click = WORLD_CLICK_OBJ, in[0].tile = tile, in[0].type = ranarr, in[0].op = 3;
    world_step(w, sc, in);
    CHECK(w->tally[0].drops == 1 && w->tally[0].takes == 0,
          "Case A: expected drops=1 takes=0, got drops=%u takes=%u", w->tally[0].drops, w->tally[0].takes);
    CHECK(a->inv.obj[0] == OSRS_OBJ_NONE, "Case A: ranarr should not be back in inv");
    CHECK(world_obj_find(w, tile, ranarr, 0) != WORLD_NONE16, "Case A: ranarr should remain on ground");

    /* Case B: 1 ranarr already on ground + 1 in inv -> still cannot drop+take same tick! */
    a->inv.obj[0] = ranarr, a->inv.count[0] = 1;
    memset(in, 0, sizeof(in));
    in[0].inv_op = WORLD_INV_DROP, in[0].inv_slot = 0;
    in[0].click = WORLD_CLICK_OBJ, in[0].tile = tile, in[0].type = ranarr, in[0].op = 3;
    world_step(w, sc, in);
    CHECK(w->tally[0].drops == 2 && w->tally[0].takes == 0,
          "Case B: expected drops=2 takes=0, got drops=%u takes=%u", w->tally[0].drops, w->tally[0].takes);
    CHECK(a->inv.obj[0] == OSRS_OBJ_NONE, "Case B: ranarr should not be taken back same tick");

    /* Case C: Legitimate drop-junk (bones) + take different loot (ranarr already on ground). */
    memset(in, 0, sizeof(in));
    in[0].inv_op = WORLD_INV_DROP, in[0].inv_slot = 1;
    in[0].click = WORLD_CLICK_OBJ, in[0].tile = tile, in[0].type = ranarr, in[0].op = 3;
    world_step(w, sc, in);
    CHECK(w->tally[0].drops == 3 && w->tally[0].takes == 1,
          "Case C: drop-bones+take-ranarr expected drops=3 takes=1, got drops=%u takes=%u",
          w->tally[0].drops, w->tally[0].takes);
    CHECK(osrs_obj_inv_count(&a->inv, ranarr) == 1 && osrs_obj_inv_count(&a->inv, bones) == 0,
          "Case C: agent should hold ranarr and not bones");

    world_scratch_destroy(sc);
    wenv_free(&v);
}

/* 4. Tears of Guthix cross-life cleanup. */
static void test_tog_cross_life(void) {
    printf("4. Tears of Guthix cross-life cleanup\n");
    WenvVec v1 = wenv_make(1, 1, 1, NULL, 0);
    WenvVec v2 = wenv_make(1, 1, 1, NULL, 0);
    World* w1 = v1.envs[0].world;
    World* w2 = v2.envs[0].world;
    WorldScratch* sc = world_scratch_create();
    WorldInput in[1];

    wtog_start(w1, 0);
    CHECK(w1->tog.active == 1 && w1->tog.init == 1, "ToG did not start cleanly");
    CHECK(wtog_get(w1, 0, OSRS_QUEST_VAR_TOG_COLLECTING) == 1, "TOG_COLLECTING not set");
    CHECK(w1->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WTOG_BOWL, "WTOG_BOWL not equipped");
    CHECK(wtog_in_cavern(&w1->agents[0]), "agent not inside cavern");

    WorldAccount acct = world_account_snapshot(w1, 0, &w1->banks[0]);
    CHECK(w1->tog.active == 0, "w1->tog.active leaked (%u)", w1->tog.active);
    CHECK(osrs_quest_var_get(&acct.quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 0, "acct kept TOG_COLLECTING");
    CHECK(acct.worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE, "acct kept WTOG_BOWL worn");
    CHECK(osrs_obj_inv_count(&acct.inv, WTOG_BOWL) == 0, "acct kept WTOG_BOWL in inv");
    uint32_t ax = osrs_world_tile_x(acct.tile), ay = osrs_world_tile_y(acct.tile), ap = osrs_world_tile_plane(acct.tile);
    CHECK(!(ap == 2 && ax >= 3253 && ax <= 3260 && ay >= 9515 && ay <= 9519),
          "acct tile (%u,%u,%u) still inside cavern", ax, ay, ap);
    CHECK(world_tile_landing_ok(w1->s, ax, ay, ap), "acct exit tile (%u,%u,%u) not walkable", ax, ay, ap);

    CHECK(w2->tog.init == 0 && w2->tog.active == 0, "w2 tog not fresh");
    world_account_login(w2, 0, &acct, &w2->banks[0]);
    for (int t = 0; t < 50; t++) step_world_noop(w2, sc, in);
    CHECK(w2->tog.active == 0 && w2->tog.init == 0, "w2 tog corrupted after respawn");

    wtog_set(w2, 0, OSRS_QUEST_VAR_TOG_COLLECTING, 1);
    world_tog_agent_logout(w2, 0);
    CHECK(w2->tog.active == 0, "w2->tog.active underflowed (%u)", w2->tog.active);

    world_scratch_destroy(sc);
    wenv_free(&v1);
    wenv_free(&v2);
}

/* 5. Transport & generic climb landing safety. */
static void test_transport_landing_safety(void) {
    printf("5. transport & generic climb landing safety\n");
    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    World* w = v.envs[0].world;
    const OsrsWorldStatic* s = w->s;
    WorldAgent* a = &w->agents[0];

    uint32_t gh_trap = osrs_world_pack_tile(3229, 3212, 1);
    CHECK(!world_tile_landing_ok(s, 3229, 3212, 1), "Gatehouse (3229,3212,1) expected blocked/0-step");
    uint32_t gh_resolved = world_resolve_landing(s, gh_trap);
    CHECK(gh_resolved != OSRS_WORLD_NO_TILE, "Gatehouse (3229,3212,1) should resolve within r=1..2");
    CHECK(world_tile_landing_ok(s, osrs_world_tile_x(gh_resolved), osrs_world_tile_y(gh_resolved), osrs_world_tile_plane(gh_resolved)),
          "Gatehouse resolved tile not walkable");

    int checked_edges = 0, resolved_bad = 0, refused_caged = 0, bad_landing = 0;
    for (uint32_t i = 0; i < s->edge_count; i++) {
        const OsrsWorldEdge* e = &s->edges[i];
        if (e->dest == OSRS_WORLD_NO_TILE) continue;
        if (e->source == OSRS_WORLD_EDGE_GENERIC_CLIMB_UP || e->source == OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN ||
            e->source == OSRS_WORLD_EDGE_AGILITY_SHORTCUTS)
            continue;
        checked_edges++;
        uint32_t land = world_resolve_landing(s, e->dest);
        if (land == OSRS_WORLD_NO_TILE) {
            refused_caged++;
        } else {
            if (!world_transport_landing_ok(s, osrs_world_tile_x(land), osrs_world_tile_y(land), osrs_world_tile_plane(land))) bad_landing++;
            if (land != e->dest) resolved_bad++;
        }
    }
    CHECK(checked_edges > 5000, "too few non-generic edges checked (%d)", checked_edges);
    CHECK(bad_landing == 0, "%d non-generic edges still land on blocked/0-step tiles", bad_landing);
    CHECK(resolved_bad > 0 && refused_caged > 0, "expected both resolved (%d) and refused (%d) bad edges", resolved_bad, refused_caged);

    /* Traverse Lumbridge Gatehouse ladder 16683 from (3229,3212,0) via world_script_traverse. */
    WorldLoc gh_loc = {0};
    int found_gh = 0;
    uint32_t gh_z = osrs_world_zone(s, 3229, 3212, 0), gh_n = 0;
    const OsrsWorldLoc* zlocs = osrs_world_zone_locs(s, gh_z, &gh_n);
    for (uint32_t i = 0; i < gh_n; i++) {
        if (s->loc_def_cache_id[zlocs[i].def] == 16683) {
            uint32_t zx = 3229 & ~7u, zy = 3212 & ~7u;
            gh_loc = (WorldLoc){.tile = osrs_world_pack_tile(zx + (zlocs[i].tile >> 3 & 7), zy + (zlocs[i].tile & 7), 0),
                                .def = zlocs[i].def, .shape_angle = zlocs[i].shape_angle};
            found_gh = 1;
            break;
        }
    }
    CHECK(found_gh, "Lumbridge Gatehouse loc 16683 not found in zone");
    if (found_gh) {
        WorldScratch* sc = world_scratch_create();
        WorldInput in[1] = {{0}};
        world_agent_place(w, 0, 3229, 3212, 0);
        in[0].click = WORLD_CLICK_LOC, in[0].tile = gh_loc.tile, in[0].type = gh_loc.def, in[0].op = 1, in[0].shape_angle = gh_loc.shape_angle;
        world_step(w, sc, in);
        for (int t = 0; t < 4 && a->plane == 0; t++) step_world_noop(w, sc, in);
        CHECK(a->plane == 1 && world_tile_landing_ok(s, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane),
              "Gatehouse 16683 landed at blocked/trapped (%d,%d,%u)", a->p.x, a->p.y, a->plane);
        world_scratch_destroy(sc);
    }

    wenv_free(&v);
}

static void test_retrieval_ownership(Env* env, uint16_t whip) {
    World* w = env->world;
    WorldEcon* e = &env->econ;
    WeBook* book = &e->books[0];
    WorldAgent* a = &w->agents[0];
    WorldBank* bank = &w->banks[0];
    uint16_t note = osrs_obj_cert_link(whip);
    const uint32_t fee = 100000;
    wb_clear(bank);
    osrs_obj_inv_clear(&a->inv);
    CHECK(w_inv_add(w, 0, whip, 5) && w_inv_add(w, 0, note, 2), "retrieval gear setup");
    uint64_t gear = world_econ_available_wealth(e, w, 0);
    uint64_t other = world_econ_wealth(e, w, 1);
    we_book_add(book, whip, (WmBasis){7, gear});

    world_retrieval_store(w, 0, WORLD_RETRIEVAL_VORKATH, fee);
    we_book_reconcile(e, 0);
    CHECK(w_inv_count(w, 0, whip) == 3 && !w_inv_count(w, 0, note) &&
              world_econ_available_wealth(e, w, 0) == 3 * world_obj_value(whip, 0) &&
              world_econ_wealth(e, w, 0) + fee == gear && world_econ_wealth(e, w, 1) == other,
          "retrieval did not separate protected gear from the owner's net stored wealth");
    CHECK(book->n == 1 && book->rows[0].paid.units == 7 && book->rows[0].paid.cost == gear,
          "storage lost the cost basis of loose or noted gear");
    CHECK(!world_retrieval_reclaim(w, 0, WORLD_RETRIEVAL_VORKATH) && !w->tally[0].retrieval_fees &&
              world_econ_wealth(e, w, 0) + fee == gear, "broke retrieval charged or lost stored gear");
    CHECK(wb_put(bank, WORLD_OBJ_COINS, fee) == WB_OK, "retrieval payment setup");
    CHECK(!world_retrieval_reclaim(w, 0, WORLD_RETRIEVAL_ZULRAH) && wb_count(bank, WORLD_OBJ_COINS) == fee,
          "another service claimed the gear or took payment");
    CHECK(world_retrieval_reclaim(w, 0, WORLD_RETRIEVAL_VORKATH) && !wb_count(bank, WORLD_OBJ_COINS) &&
              w->tally[0].retrieval_fees == fee && w_inv_count(w, 0, whip) == 5 && w_inv_count(w, 0, note) == 2 &&
              world_econ_wealth(e, w, 0) == gear && world_econ_available_wealth(e, w, 0) == gear,
          "paid retrieval did not settle the fee and return the entire holding exactly once");

    /* A second death with empty pockets changes only the stored holdings. */
    a->c.skull_until = w->tick + 1;
    world_retrieval_store(w, 0, WORLD_RETRIEVAL_ZULRAH, 0);
    we_book_reconcile(e, 0);
    CHECK(!world_econ_available_wealth(e, w, 0) && world_econ_wealth(e, w, 0) == gear &&
              book->n == 1 && book->rows[0].paid.units == 7, "skulled storage lost ownership or protected gear");
    a->c.life = WORLD_LIFE_DYING;
    world_death_respawn(w, 0);
    we_book_reconcile(e, 0);
    CHECK(!book->n && !world_econ_wealth(e, w, 0) && !world_retrieval_reclaim(w, 0, WORLD_RETRIEVAL_ZULRAH),
          "unsafe death left recoverable gear, wealth or cost basis");
}

/* 6. Cross-life hygiene, pvp_hitter init, grave/office exact-fee 28/28 reclaim, TzHaar safe-death. */
static void test_cross_life_and_death_hygiene(void) {
    printf("6. cross-life hygiene, pvp_hitter init, 28/28 exact-fee reclaim, TzHaar safe-death\n");
    WenvVec v = wenv_make(1, 2, 1, NULL, 0);
    World* w = v.envs[0].world;
    WorldAgent* a0 = &w->agents[0];
    WorldAgent* a1 = &w->agents[1];

    /* 6a. Fresh init sets pvp_hitter = WORLD_NO_AGENT and aggr_npc = WORLD_NONE32. */
    CHECK(a0->c.pvp_hitter == WORLD_NO_AGENT, "fresh agent pvp_hitter=%u (expected WORLD_NO_AGENT)", a0->c.pvp_hitter);
    CHECK(a0->c.aggr_npc == WORLD_NONE32, "fresh agent aggr_npc=%u (expected WORLD_NONE32)", a0->c.aggr_npc);

    /* 6b. world_death_clear_combat resets pvp_hitter and aggr_npc. */
    a0->c.pvp_hitter = 1;
    a0->c.aggr_npc = 42;
    world_death_clear_combat(w, 0);
    CHECK(a0->c.pvp_hitter == WORLD_NO_AGENT && a0->c.aggr_npc == WORLD_NONE32,
          "world_death_clear_combat did not clear pvp_hitter/aggr_npc");

    /* 6c. world_account_snapshot zeroes acct.house (or copies w->con->houses[agent]). */
    WorldAccount snap = world_account_snapshot(w, 0, &w->banks[0]);
    CHECK(snap.house.n == 0, "snapshot house.n uninitialized (%u)", snap.house.n);
    if (w->con) {
        wcn_new_house(w->con->ix, &w->con->houses[0]);
        WorldAccount snap2 = world_account_snapshot(w, 0, &w->banks[0]);
        CHECK(snap2.house.n == 2, "snapshot did not copy w->con->houses[0] (got n=%u)", snap2.house.n);
    }

    /* 6d. world_account_login scrubs heroes, other agents' ix/retal_source, and private drops. */
    uint32_t npc_a = find_melee_npc_of_size(w, 1);
    uint32_t npc_b = find_melee_npc_of_size(w, 2);
    world_hero_add(w, npc_a, 0, 50);
    world_hero_add(w, npc_a, 1, 20);
    world_hero_add(w, npc_b, 0, 30);
    CHECK(world_hero(w, npc_a) == 0 && world_hero(w, npc_b) == 0, "hero setup failed");

    a1->ix = (WorldTarget){.handle = 0, .kind = WORLD_TARGET_PLAYER, .op = 2};
    a1->c.retal_tick = w->tick + 1;
    a1->c.retal_kind = WORLD_HIT_PLAYER;
    a1->c.retal_source = 0;

    uint16_t whip = find_obj("abyssal_whip");
    uint16_t bones = find_obj("bones");
    uint32_t drop_tile = osrs_world_pack_tile((uint32_t)a0->p.x, (uint32_t)a0->p.y, a0->plane);
    osrs_obj_inv_clear(&a0->inv);
    a0->inv.obj[0] = whip, a0->inv.count[0] = 1;
    w_obj_drop(w, 0, 0);
    CHECK(world_obj_find(w, drop_tile, whip, 0) != WORLD_NONE16, "dropped whip not on ground before login");

    WorldAccount fresh = world_account_fresh();
    world_account_login(w, 0, &fresh, &w->banks[0]);
    CHECK(world_hero(w, npc_a) == 1, "npc_a hero expected 1 after scrubbing agent 0, got %u", world_hero(w, npc_a));
    CHECK(world_hero(w, npc_b) == WORLD_NO_AGENT && !(w->combat.npc[npc_b].flags & WORLD_NPC_HERO),
          "npc_b sole hero not released after scrubbing agent 0");
    CHECK(a1->ix.kind == WORLD_TARGET_NONE, "other agent ix targeting logged-out agent not cleared");
    CHECK(a1->c.retal_tick == 0, "other agent retal_tick targeting logged-out agent not cleared");
    CHECK(world_obj_find(w, drop_tile, whip, 0) == WORLD_NONE16,
          "private ground drop leaked to new account in same slot");

    test_retrieval_ownership(&v.envs[0], whip);

    /* 6e. Grave 28/28 full-inv exact-fee reclaim (100k..999k item -> 1000 gp fee). */
    uint16_t item100k = OSRS_OBJ_NONE;
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++) {
        if (osrs_obj_form(id) != OSRS_OBJ_FORM_NORMAL || osrs_obj_has((uint16_t)id, OSRS_OBJ_STACKABLE)) continue;
        uint64_t val = world_death_value_vars((uint16_t)id, 0);
        if (val >= 100000u && val < 1000000u) {
            item100k = (uint16_t)id;
            break;
        }
    }
    CHECK(item100k != OSRS_OBJ_NONE, "no non-stackable 100k-999k item found");
    osrs_obj_inv_clear(&a0->inv);
    for (int s = 0; s < 27; s++) a0->inv.obj[s] = bones, a0->inv.count[s] = 1;
    a0->inv.obj[27] = WORLD_OBJ_COINS, a0->inv.count[27] = 1000;
    WorldGrave* g = &w->combat.graves[0];
    memset(g, 0, sizeof(*g));
    w->combat.has_grave = 1;
    g->tile = osrs_world_pack_tile((uint32_t)a0->p.x, (uint32_t)a0->p.y, a0->plane);
    g->expire_tick = w->tick + 1000;
    g->obj[0] = item100k, g->count[0] = 1, g->n = 1;
    WorldReclaim gr = w_grave_loot(w, 0);
    CHECK(gr == WORLD_RECLAIM_OK, "28/28 exact-fee grave reclaim failed (%d)", (int)gr);
    CHECK(g->n == 0, "28/28 exact-fee grave not emptied (g->n=%u)", g->n);
    CHECK(w_inv_count(w, 0, WORLD_OBJ_COINS) == 0 && w_inv_count(w, 0, item100k) == 1,
          "28/28 exact-fee grave item not in inv or coins not spent");

    /* 6f. Death's Office 28/28 full-inv exact-fee reclaim. */
    uint64_t off_fee = world_office_fee_item(world_death_value_vars(item100k, 0));
    CHECK(off_fee > 0, "expected nonzero office fee");
    osrs_obj_inv_clear(&a0->inv);
    for (int s = 0; s < 27; s++) a0->inv.obj[s] = bones, a0->inv.count[s] = 1;
    a0->inv.obj[27] = WORLD_OBJ_COINS, a0->inv.count[27] = (uint32_t)off_fee;
    WorldOffice* o = &w->combat.offices[0];
    memset(o, 0, sizeof(*o));
    w->combat.has_office = 1;
    o->obj[0] = item100k, o->count[0] = 1, o->n = 1;
    WorldReclaim or_res = w_office_reclaim(w, 0);
    CHECK(or_res == WORLD_RECLAIM_OK && o->n == 0 && w_inv_count(w, 0, WORLD_OBJ_COINS) == 0 && w_inv_count(w, 0, item100k) == 1,
          "28/28 exact-fee Death's Office reclaim failed (res=%d o->n=%u)", (int)or_res, o->n);

    /* A bank payment can complete a full-bag reclaim only when the held stack is spent. */
    WorldBank* bank = &w->banks[0];
    wb_clear(bank);
    osrs_obj_inv_clear(&a0->inv);
    CHECK(w_inv_add(w, 0, bones, 27) && w_inv_add(w, 0, WORLD_OBJ_COINS, 200), "full bag setup");
    o->coffer = 300;
    o->obj[0] = bones, o->count[0] = 1;
    o->obj[1] = item100k, o->count[1] = 1, o->n = 2;
    CHECK(wb_put(bank, WORLD_OBJ_COINS, (uint32_t)off_fee - 501) == WB_OK, "one short bank setup");
    uint64_t before_office = w->tally[0].office_fees, before_credit = w->tally[0].coffer_spent;
    uint32_t bank_rev = bank->rev, inv_rev = a0->inv.rev;
    CHECK(!world_office_can_reclaim(w, 0, 1) && w_office_reclaim_slot(w, 0, 1) == WORLD_RECLAIM_CANNOT_PAY &&
              bank->rev == bank_rev && a0->inv.rev == inv_rev && o->coffer == 300 && o->n == 2 && o->obj[1] == item100k &&
              w->tally[0].office_fees == before_office && w->tally[0].coffer_spent == before_credit,
          "one short Office retrieval changed balances, store or fees");
    CHECK(wb_put(bank, WORLD_OBJ_COINS, 1) == WB_OK, "exact bank setup");
    CHECK(world_office_can_reclaim(w, 0, 1) && w_office_reclaim_slot(w, 0, 1) == WORLD_RECLAIM_OK &&
              o->n == 1 && o->obj[0] == bones && !o->coffer && !wb_count(bank, WORLD_OBJ_COINS) &&
              !w_inv_count(w, 0, WORLD_OBJ_COINS) && w_inv_count(w, 0, item100k) == 1 &&
              w->tally[0].office_fees == before_office + off_fee && w->tally[0].coffer_spent == before_credit + 300,
          "mixed payment did not free the held slot and take only the requested item");
    CHECK(w_office_reclaim_slot(w, 0, 1) == WORLD_RECLAIM_NOTHING && w_office_reclaim(w, 0) == WORLD_RECLAIM_NOTHING &&
              o->n == 1, "invalid slot or full bag reported success");
    osrs_obj_inv_clear(&a0->inv);
    CHECK(w_office_reclaim(w, 0) == WORLD_RECLAIM_OK && !o->n, "free Office entry left behind");

    /* Six expensive items over two claims must not cost six fees. */
    uint16_t costly = OSRS_OBJ_NONE;
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++) {
        if (osrs_obj_form(id) != OSRS_OBJ_FORM_NORMAL || osrs_obj_has((uint16_t)id, OSRS_OBJ_STACKABLE)) continue;
        if (osrs_obj_cert_link((uint16_t)id) != OSRS_OBJ_NONE && world_death_value_vars((uint16_t)id, 0) >= 10000000u) {
            costly = (uint16_t)id;
            break;
        }
    }
    if (costly == OSRS_OBJ_NONE) world_abort("no noteable 10m item for fee tests");
    CHECK(w_inv_add(w, 0, bones, 23), "leave four empty slots");
    g->n = 6;
    for (int i = 0; i < g->n; i++) g->obj[i] = costly, g->count[i] = 1;
    uint64_t before_grave = w->tally[0].grave_fees;
    CHECK(w_grave_loot(w, 0) == WORLD_RECLAIM_CANNOT_PAY && g->n == 6 && !g->paid &&
              w->tally[0].grave_fees == before_grave && !w_inv_count(w, 0, costly), "broke grave claim changed state");
    o->coffer = 400000;
    CHECK(w_grave_loot(w, 0) == WORLD_RECLAIM_OK && g->n == 2 && g->paid == 400000 && !o->coffer &&
              w_inv_count(w, 0, costly) == 4 && world_grave_fee(g, NULL) == 100000, "partial grave cap accounting");
    CHECK(w_inv_del(w, 0, bones, 2) == 2 && wb_put(bank, WORLD_OBJ_COINS, 100000) == WB_OK, "bank-only setup");
    CHECK(w_grave_loot(w, 0) == WORLD_RECLAIM_OK && !g->n && !g->paid && !wb_count(bank, WORLD_OBJ_COINS) &&
              w_inv_count(w, 0, costly) == 6 && w->tally[0].grave_fees == before_grave + WORLD_GRAVE_FEE_CAP,
          "multiple grave claims exceeded the cap or did not clear it");

    osrs_obj_inv_clear(&a0->inv);
    o->n = 1, o->obj[0] = osrs_obj_cert_link(costly), o->count[0] = 10000;
    uint64_t high = world_office_fee(o, NULL);
    CHECK(high > UINT32_MAX && w_office_reclaim(w, 0) == WORLD_RECLAIM_CANNOT_PAY && o->n == 1 &&
              o->count[0] == 10000 && !w_inv_count(w, 0, o->obj[0]), "large noted stack bypassed the Office fee");
    CHECK(w_inv_add(w, 0, WORLD_OBJ_COINS, OSRS_OBJ_STACK_LIMIT) &&
              wb_put(bank, WORLD_OBJ_COINS, OSRS_OBJ_STACK_LIMIT) == WB_OK, "large balance setup");
    o->coffer = 2;
    CHECK(world_death_pay(w, 0, (uint64_t)UINT32_MAX + 1) && !o->coffer && !w_inv_count(w, 0, WORLD_OBJ_COINS) &&
              !wb_count(bank, WORLD_OBJ_COINS), "64-bit debit wrapped");

    o->coffer = 350;
    before_credit = w->tally[0].coffer_spent;
    CHECK(w_inv_add(w, 0, WORLD_OBJ_COINS, 200) && wb_put(bank, WORLD_OBJ_COINS, 100) == WB_OK, "boss fee setup");
    CHECK(!world_death_pay(w, 0, 651) && o->coffer == 350 && w_inv_count(w, 0, WORLD_OBJ_COINS) == 200 &&
              wb_count(bank, WORLD_OBJ_COINS) == 100 && w->tally[0].coffer_spent == before_credit, "unpaid boss fee changed balances");
    CHECK(world_death_pay(w, 0, 400) && !o->coffer && w_inv_count(w, 0, WORLD_OBJ_COINS) == 150 &&
              wb_count(bank, WORLD_OBJ_COINS) == 100 && w->tally[0].coffer_spent == before_credit + 350 &&
              w->tally[0].office_fees == before_office + off_fee, "boss fee ignored credit priority or charged Office fees");

    /* 6g. TzHaar safe-death clears toxin, freeze, divine, spec energy, and death anim. */
    world_tzhaar_enter_fight_cave(w, 0);
    a0->c.toxin = 1;
    a0->c.toxin_level = 6;
    a0->frozen_until = w->tick + 20;
    a0->c.divine_until = w->tick + 100;
    a0->p.special_energy = 25;
    a0->c.spec_obj = whip;
    a0->cold->anim = 836;
    a0->c.life = WORLD_LIFE_DYING;
    int safe = world_tzhaar_on_agent_death(w, 0);
    CHECK(safe == 1, "world_tzhaar_on_agent_death returned 0");
    CHECK(a0->c.toxin == 0 && a0->c.toxin_level == 0, "TzHaar safe-death did not clear toxin");
    CHECK(a0->frozen_until == 0, "TzHaar safe-death did not clear freeze");
    CHECK(a0->c.divine_until == 0, "TzHaar safe-death did not clear divine");
    CHECK(a0->p.special_energy == 100 && a0->c.spec_obj == OSRS_OBJ_NONE, "TzHaar safe-death did not reset spec energy/obj");
    CHECK(a0->cold->anim == WORLD_ANIM_RESET, "TzHaar safe-death did not reset death anim (got %u)", a0->cold->anim);
    CHECK(a0->c.life == WORLD_LIFE_ALIVE, "TzHaar safe-death did not restore WORLD_LIFE_ALIVE");

    wenv_free(&v);
}

static void test_office_glory_stack(void) {
    WenvVec v = wenv_make(1, 1, 1, NULL, 0);
    Env* env = &v.envs[0];
    World* w = env->world;
    WorldOffice* o = &w->combat.offices[0];
    WorldGrave* g = &w->combat.graves[0];
    uint16_t note = osrs_obj_cert_link(11978);
    osrs_obj_inv_clear(&w->agents[0].inv);
    wb_clear(&w->banks[0]);
    w->combat.has_grave = 1;

    /* The 10,575 gp high alch beats the guide price. Round after multiplying the stack. */
    CHECK(world_office_fee_entry(note, 9, 0) == 0 && world_office_fee_entry(note, 10, 0) == 10575 &&
              world_office_fee_entry(note, 11, 0) == 11632, "glory note threshold or rounding");
    CHECK(world_office_fee_entry(WORLD_OBJ_COINS, 200000, 0) == 0, "ordinary cheap stack taxed as a whole");
    CHECK(world_office_fee_entry(note, OSRS_OBJ_STACK_LIMIT, 0) == UINT64_C(10575) * OSRS_OBJ_STACK_LIMIT / 10,
          "maximum glory stack fee overflowed");

    for (int early = 0; early < 2; early++) {
        world_office_add(w, 0, note, 6, 0);
        g->n = 1, g->obj[0] = note, g->count[0] = 4, g->expire_tick = w->tick + early;
        CHECK(world_grave_transfer_fee(w, 0) == 10575 && o->count[0] == 6 && g->count[0] == 4,
              "transfer quote missed a threshold crossing or mutated storage");
        if (early) we_office_op(&env->econ, w, 0, &(WeButton){.op = WE_OFFICE_TRANSFER});
        else world_grave_expire(w, 0);
        CHECK(!g->n && o->n == 1 && o->count[0] == 10 && world_office_fee(o, NULL) == 10575,
              "merged Office charge differs from quote (early=%d)", early);

        g->n = 1, g->count[0] = 1;
        CHECK(world_grave_transfer_fee(w, 0) == 1057, "transfer charged the existing stack twice");
        world_grave_transfer(w, 0);
        uint64_t paid = w->tally[0].office_fees;
        o->coffer = 11631;
        CHECK(!world_office_can_reclaim(w, 0, 0) && w_office_reclaim(w, 0) == WORLD_RECLAIM_CANNOT_PAY &&
                  o->coffer == 11631 && o->n == 1 && o->count[0] == 11 && w->tally[0].office_fees == paid &&
                  !w_inv_count(w, 0, note), "one short glory reclaim changed storage or funds");
        o->coffer++;
        CHECK(world_office_can_reclaim(w, 0, 0) &&
                  (early ? w_office_reclaim_slot(w, 0, 0) : w_office_reclaim(w, 0)) == WORLD_RECLAIM_OK &&
                  !o->n && !o->coffer && w->tally[0].office_fees == paid + 11632 && w_inv_count(w, 0, note) == 11,
              "exact glory reclaim failed (early=%d)", early);
        osrs_obj_inv_clear(&w->agents[0].inv);
    }
    wenv_free(&v);
}

static void test_dense_player_slots(void) {
    printf("7. dense player slots, overflow and target masks\n");
    enum { N = WORLD_MEGA_MAX_AGENTS, ME = N - 1 };
    WenvVec v = wenv_make(1, N, 1, NULL, 0);
    Env* env = &v.envs[0];
    World* w = env->world;
    WobsWorld* o = env->obs;

    /* Every spawn peer must have an actionable reply and appear at most once. */
    for (int a = 0; a < N; a++) {
        const WobsAgent* oa = &o->agents[a];
        CHECK(oa->n_player == WOBS_PLAYERS && oa->player_overflow == N - 1 - WOBS_PLAYERS,
              "spawn observer %d: slots=%u overflow=%u", a, oa->n_player, oa->player_overflow);
        for (int k = 0; k < WOBS_PLAYERS; k++) {
            uint16_t b = oa->player[k];
            int reply = 0;
            for (int j = 0; j < WOBS_PLAYERS; j++)
                reply += o->agents[b].player[j] == a && env->agents[b].action_mask[WMASK_PRIMARY + WACT_PLAYER + j * WOBS_PLAYER_OPS + 1];
            CHECK(b != a && reply == 1, "spawn observer %d slot %d: peer %u has %d replies", a, k, b, reply);
        }
    }

    /* Split off a group across four grid cells. Ties at Chebyshev distance
       one interleave occupants of different tiles, including handles >255. */
    world_agent_place(w, ME, 3200, 3200, 0);
    world_agent_place(w, 2046, 3200, 3200, 0);
    world_agent_place(w, 1, 3200, 3200, 1);
    world_agent_place(w, 2, 3216, 3200, 0);
    world_agent_place(w, 3, 3185, 3185, 0);
    world_agent_place(w, 4, 3184, 3200, 0);
    world_agent_place(w, 260, 3199, 3200, 0);
    world_agent_place(w, 261, 3201, 3200, 0);
    world_agent_place(w, 262, 3199, 3200, 0);
    world_agent_place(w, 532, 3199, 3200, 0);
    world_agent_place(w, 606, 3199, 3201, 0);
    world_agent_place(w, 607, 3201, 3199, 0);
    world_agent_place(w, 1000, 3201, 3200, 0);
    world_agent_place(w, 1024, 3201, 3200, 0);
    world_agent_place(w, 2034, 3200, 3202, 0);
    w->agents[260].ix = (WorldTarget){.kind = WORLD_TARGET_PLAYER, .handle = ME, .op = WORLD_PLAYER_FOLLOW_OP};
    wobs_index(w, o);
    world_env_observe(env, ME);
    const WobsAgent* oa = &o->agents[ME];
    const uint16_t tied[] = {2046, 260, 261, 262, 532, 606, 607, 1000};
    CHECK(oa->n_player == WOBS_PLAYERS && oa->player_overflow == 3 && !memcmp(oa->player, tied, sizeof(tied)),
          "distance/handle order or overflow changed: slots=%u overflow=%u", oa->n_player, oa->player_overflow);
    const uint8_t* obs = env->agents[ME].observations;
    const uint8_t* mask = env->agents[ME].action_mask;
    int follow = WACT_PLAYER + 2;
    CHECK(obs[WOBS_PLAYER_AT + WOBS_PLAYER_BYTES + 6] == 255 && !mask[WMASK_PRIMARY + follow + WOBS_PLAYER_OPS],
          "slot 1 should show agent 260 targeting us and block mutual follow");
    int act[WHEAD_N] = {0};
    act[WHEAD_PRIMARY] = follow + 2 * WOBS_PLAYER_OPS;
    CHECK(mask[WMASK_PRIMARY + act[WHEAD_PRIMARY]], "slot 2 should allow follow");
    WorldInput in;
    wobs_decode(w, o, ME, act, mask, &in);
    CHECK(in.click == WORLD_CLICK_PLAYER && in.op == WORLD_PLAYER_FOLLOW_OP && in.handle == 261,
          "slot 2 follow decoded to handle %u", in.handle);

    /* Re-index after moving: the diagonal at distance 15 is visible, 16 is not.
       The old tail must disappear from both the observation and the mask. */
    world_agent_place(w, ME, 3185, 3185, 0);
    wobs_index(w, o);
    world_env_observe(env, ME);
    const uint16_t edge[] = {3, 4, 260, 262, 532, 2046};
    CHECK(oa->n_player == 6 && !oa->player_overflow && !memcmp(oa->player, edge, sizeof(edge)),
          "view edge or stale slots after move: slots=%u overflow=%u", oa->n_player, oa->player_overflow);
    for (int k = 6; k < WOBS_PLAYERS; k++) {
        CHECK(!obs[WOBS_PLAYER_AT + k * WOBS_PLAYER_BYTES], "stale player record at slot %d", k);
        for (int j = 0; j < WOBS_PLAYER_OPS; j++)
            CHECK(!mask[WMASK_PRIMARY + WACT_PLAYER + k * WOBS_PLAYER_OPS + j], "stale slot %d op %d", k, j);
    }
    wenv_free(&v);
}

static void test_crowded_trade(int n) {
    WenvVec v = wenv_make(1, n, 1, NULL, 0);
    Env* env = v.envs;
    World* w = env->world;
    WobsWorld* o = env->obs;
    int sender = n - 1;
    for (int i = 0; i < n; i++) world_agent_place(w, i, 3222 + (i == sender), 3218, 0);
    wenv_step(&v);
    const WobsAgent* receiver = &o->agents[0];
    const uint8_t* obs = env->agents[0].observations;
    const uint8_t* mask = env->agents[0].action_mask;
    int trade = WACT_PLAYER + 1;
    CHECK(o->agents[sender].player[0] == 0 && env->agents[sender].action_mask[WMASK_PRIMARY + trade], "sender %d can request trade", sender);
    for (int k = 0; k < WOBS_PLAYERS; k++) CHECK(receiver->player[k] != sender, "adjacent sender should initially be off-slot");
    env->agents[sender].actions[WHEAD_PRIMARY] = trade;
    wenv_step(&v);
    env->agents[sender].actions[WHEAD_PRIMARY] = 0;
    CHECK(world_set_has(&env->econ.agents[0].trade_requests, sender), "off-slot request delivered from %d", sender);
    int reply = 0;
    for (int k = 0; k < WOBS_PLAYERS; k++)
        if (receiver->player[k] == sender && obs[WOBS_PLAYER_AT + k * WOBS_PLAYER_BYTES + 7] == 255) reply = trade + k * WOBS_PLAYER_OPS;
    CHECK(reply && mask[WMASK_PRIMARY + reply] && !obs[WOBS_EXT_SOCIAL_SELF + 3], "recipient can see and answer %d", sender);
    env->agents[0].actions[WHEAD_PRIMARY] = reply;
    wenv_step(&v);
    CHECK(w->agents[0].modal == WORLD_MODAL_TRADE && w->agents[sender].modal == WORLD_MODAL_TRADE &&
          env->econ.agents[0].trade_partner == (uint32_t)sender && !world_set_any_n(&env->econ.agents[0].trade_requests, n),
          "reply opens the intended session with %d and clears its request", sender);
    wenv_free(&v);
}

static void test_request_rotation(void) {
    WenvVec v = wenv_make(1, 24, 1, NULL, 0);
    Env* e = v.envs;
    World* w = e->world;
    /* Eight nearer players, nine possible replies and three ineligible senders. */
    for (int i = 0; i < 24; i++) world_agent_place(w, i, 3222, 3218, 0);
    for (int i = 12; i < 24; i++) {
        world_agent_place(w, i, 3222 + WOBS_VIEW + (i == 21), 3218, i == 22);
        we_trade_with(w->econ, w, i, 0);
    }
    w->agents[23].modal = WORLD_MODAL_BANK;
    uint32_t seen = 0;
    for (int t = 0; t < 9; t++) {
        wobs_index(w, e->obs);
        world_env_observe(e, 0);
        const WobsAgent* oa = &e->obs->agents[0];
        int replies = 0;
        for (int k = 0; k < oa->n_player; k++) {
            uint32_t b = oa->player[k];
            if (b < 12) continue;
            CHECK(b < 21 && v.obs[WOBS_PLAYER_AT + k * WOBS_PLAYER_BYTES + 7] &&
                  v.mask[WMASK_PRIMARY + WACT_PLAYER + k * WOBS_PLAYER_OPS + 1], "actionable request from %u", b);
            seen |= 1u << b;
            replies++;
        }
        CHECK(replies == 1, "one reply slot, got %d", replies);
        w->tick++;
    }
    CHECK(seen == (0x1ffu << 12), "all nine eligible senders rotate through, got %x", seen);
    wenv_free(&v);
}

int main(void) {
    test_under_npc_step_out();
    test_combo_eat_same_tick();
    test_drop_take_ping_pong();
    test_tog_cross_life();
    test_transport_landing_safety();
    test_cross_life_and_death_hygiene();
    test_office_glory_stack();
    test_dense_player_slots();
    test_crowded_trade(12);
    test_crowded_trade(WORLD_MEGA_MAX_AGENTS);
    test_request_rotation();
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
