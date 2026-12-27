/* Construction end to end through the osrs_world env's action heads (each class checked against the mask, decoded by wobs_decode,
   stepped by puf_step), one fresh account. Setup only moves the agent next to an NPC or loc and adds what the account would have
   earned or carried (coins, logs, a hammer); every Construction step is a PRIMARY or IFACE class chosen from the observation:
   - buys the starter house from an estate agent (dialogue), planks at the sawmill (Buy-plank), a saw and nails there (Trade)
   - enters the house in building mode through the Rimmington portal, builds a crude wooden chair on a chair space (xp, planks and nails
     used), removes it (confirm), builds it again
   - builds a second parlour through a door hotspot (room menu, placement, coins), leaves by the exit portal (the house unloads: no
     overlay, delta or zone of it stays) and comes back without building mode (the chair stands, no hotspot shows) */
#include "ocean/osrs/tests/world_heads_fixture.h"

static void give(uint16_t obj, uint32_t n) {
    if (!osrs_obj_inv_add(&AG->inv, obj, n)) world_abort("construction e2e: kit does not fit");
}

/** Setup: banks the kit, keeping coins. */
static void bank_kit(void) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (AG->inv.obj[i] != WCN_OBJ_COINS) AG->inv.obj[i] = OSRS_OBJ_NONE, AG->inv.count[i] = 0;
    AG->inv.rev = osrs_rev_next(AG->inv.rev);
}

static void place_near(uint32_t tile) {
    int x = (int)osrs_world_tile_x(tile), y = (int)osrs_world_tile_y(tile), plane = (int)osrs_world_tile_plane(tile);
    for (int d = 1; d < 6; d++)
        for (int dx = -d; dx <= d; dx++)
            for (int dy = -d; dy <= d; dy++)
                if (world_step_mask(W, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane)) {
                    world_agent_place(W, 0, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane);
                    tick();
                    return;
                }
    world_abort("construction e2e: no walkable tile near the target");
}

/** Check the current observation without waiting for delays: construction steps have explicit tick limits. */
static int loc_class_where(int (*pred)(uint16_t def), int op) {
    for (int k = 0; k < OA->n_loc; k++) {
        int c = WACT_LOC + k * WOBS_OPS + op - 1;
        if (pred(OA->loc[k].def) && mask_now()[WMASK_PRIMARY + c]) return c;
    }
    return 0;
}

static uint32_t cache_of(uint16_t def) { return W->s->loc_def_cache_id[def]; }
static int is_portal(uint16_t def) { return cache_of(def) == WCN_LOC_PORTAL_RIMMINGTON; }
static int is_exit(uint16_t def) { return cache_of(def) == WCN_LOC_EXIT_PORTAL; }
/* poh_parlour_1: the parlour's first chair space (template gameval, cache id 4515). */
static int is_chair_space(uint16_t def) { return cache_of(def) == 4515; }
/* poh_chair1: the crude wooden chair (wiki Crude wooden chair, Infobox id 6752). */
static int is_crude_chair(uint16_t def) { return cache_of(def) == 6752; }
static int is_door(uint16_t def) { return cache_of(def) == WCN_LOC_DOOR_L || cache_of(def) == WCN_LOC_DOOR_R; }
static int is_hotspot(uint16_t def) { return W->con->ix->role[def] == WCN_ROLE_HOTSPOT; }

/** A door hotspot leading to a room index, or -1 for empty space. */
static int door_class(int target) {
    for (int k = 0; k < OA->n_loc; k++) {
        int c = WACT_LOC + k * WOBS_OPS + 4;
        if (!is_door(OA->loc[k].def) || !mask_now()[WMASK_PRIMARY + c]) continue;
        uint32_t x = osrs_world_tile_x(OA->loc[k].tile) - wcn_origin_x(0), y = osrs_world_tile_y(OA->loc[k].tile) - wcn_origin_y(0);
        int side = wcn_side((int)(x & 7), (int)(y & 7));
        if (wcn_room_at(&W->con->houses[0], (int)(x >> 3) + WCN_SIDE_DX[side], (int)(y >> 3) + WCN_SIDE_DY[side]) == target) return c;
    }
    return 0;
}
static void iface(int c, int amt) {
    act[WHEAD_IFACE] = c;
    act[WHEAD_COUNT] = amt + 1;
    tick();
}

/** Clicks the dialogue options with these texts as their menus come. */
static int dialog_choose(const char* const* options, int n) {
    for (int t = 0; t < 80; t++) {
        uint16_t node = world_quest_dialog_node(W, 0);
        if (node == OSRS_QUEST_NODE_END && AG->modal == WORLD_MODAL_NONE) return 1;
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            int pick = -1;
            for (int k = 0; k < m->a && pick < 0; k++)
                for (int o = 0; o < n; o++)
                    if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], options[o])) pick = k;
            if (pick < 0) return 0;
            iface(WIF_WIN + pick, -1);
            continue;
        }
        tick();
    }
    return 0;
}

static int click_npc(uint32_t spawn, int op, WorldModal want) {
    place_near(W->s->npc_spawns[spawn].tile);
    for (int attempt = 0; attempt < 4 && AG->modal != want; attempt++) {
        int c = npc_class_in(mask_now(), spawn, op);
        if (!c) {
            tick();
            continue;
        }
        act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(AG->modal == want || AG->ix.kind == WORLD_TARGET_NONE, 40);
    }
    return AG->modal == want;
}

static int click_loc(int (*pred)(uint16_t), int op) {
    int c = loc_class_where(pred, op);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    return 1;
}

static int shop_buy(uint16_t obj, int amt) {
    WsView lines[WE_SHOP_LINES];
    uint32_t n = ws_view(&E->econ.shops, E->econ.agents[0].shop, W->tick, lines, WE_SHOP_LINES);
    for (uint32_t i = 0; i < n && i < WOBS_WIN; i++)
        if (lines[i].obj == obj && mask_now()[WMASK_IFACE + WIF_WIN + (int)i]) {
            iface(WIF_WIN + (int)i, amt);
            return 1;
        }
    return 0;
}

static void close_modal(void) {
    if (AG->modal != WORLD_MODAL_NONE && mask_now()[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]) act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
    tick();
    tick();
}

static WorldLoc loc_of_def(uint16_t def) {
    for (uint32_t i = 0; i < W->s->loc_count; i++)
        if (W->s->locs[i].def == def) return static_loc(i);
    world_abort("construction e2e: no placement of the def");
    return (WorldLoc){0};
}

static int in_house(void) { return wcn_house_of(W->s, (uint32_t)AG->p.x, (uint32_t)AG->p.y) == 0 && AG->plane == WCN_PLANE; }

/** Setup: next to the house loc of cache id (a delta of the agent's loaded house). */
static void place_by_house_loc(uint32_t cache) {
    for (uint32_t d = 0; d < W->loc_delta_used; d++)
        if (W->loc_deltas[d].tile != WORLD_NONE32 && wcn_house_of(W->s, osrs_world_tile_x(W->loc_deltas[d].tile), osrs_world_tile_y(W->loc_deltas[d].tile)) == 0 &&
            cache_of(W->loc_deltas[d].def) == cache) {
            place_near(W->loc_deltas[d].tile);
            return;
        }
    world_abort("construction e2e: no such loc in the house");
}

/** The furniture menu of the chair space the agent clicks, crude wooden chair (window 0). */
static int build_chair(void) {
    place_by_house_loc(4515);
    uint32_t xp0 = AG->p.xp_tenths[OSRS_SKILL_CONSTRUCTION], planks0 = held(WCN_PLANKS[0].plank);
    if (!click_loc(is_chair_space, 5)) return 0;
    UNTIL(AG->modal == WORLD_MODAL_BUILD, 30);
    if (AG->modal != WORLD_MODAL_BUILD || !mask_now()[WMASK_IFACE + WIF_WIN + 0]) return 0;
    iface(WIF_WIN + 0, -1);
    UNTIL(AG->delay_state == WORLD_DELAY_NONE, 10);
    tick();
    printf("  chair: xp %.1f -> %.1f, planks %u -> %u, anim %u\n", xp0 / 10.0, AG->p.xp_tenths[OSRS_SKILL_CONSTRUCTION] / 10.0, planks0, held(WCN_PLANKS[0].plank), AG->cold->anim);
    return AG->p.xp_tenths[OSRS_SKILL_CONSTRUCTION] - xp0 == 580 && planks0 - held(WCN_PLANKS[0].plank) == 2 && loc_class_where(is_crude_chair, 5);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec v = heads_solo();
    uint16_t coins = WCN_OBJ_COINS, logs = WCN_PLANKS[0].logs, plank = WCN_PLANKS[0].plank, steel_nails = WCN_NAILS[3].obj;
    tick();

    printf("estate agent\n");
    give(coins, 20000);
    CHECK(!wcn_owns_house(W, 0), "a fresh account owns no house");
    CHECK(click_npc(spawn_of(WCN_NPC_ESTATE_AGENT), 1, WORLD_MODAL_DIALOG), "estate agent dialogue opens");
    const char* buy[] = {"How can I get a house?", "Yes please!"};
    CHECK(dialog_choose(buy, 2), "dialogue reaches its end");
    CHECK(wcn_owns_house(W, 0) && held(coins) == 19000 && held(WCN_OBJ_GUIDE) == 1, "house bought for 1000 coins with a guide book (coins %u)", held(coins));

    printf("sawmill\n");
    bank_kit();
    give(logs, 8);
    uint32_t sawmill = spawn_of(WCN_NPC_SAWMILL);
    CHECK(click_npc(sawmill, 3, WORLD_MODAL_BUILD) && W->con->agents[0].menu == WCN_MENU_PLANKS, "Buy-plank opens the plank menu");
    iface(WIF_WIN + 0, WE_AMT_ALL);
    CHECK(held(plank) == 8 && !held(logs) && held(coins) == 19000 - 8 * WCN_PLANKS[0].price, "8 planks for 8 logs and %u coins each (planks %u coins %u)",
          WCN_PLANKS[0].price, held(plank), held(coins));
    CHECK(click_npc(sawmill, 4, WORLD_MODAL_SHOP), "Trade opens Construction supplies");
    CHECK(shop_buy(WCN_OBJ_SAW, WE_AMT_1) && held(WCN_OBJ_SAW) == 1, "bought a saw");
    CHECK(shop_buy(steel_nails, WE_AMT_50) && held(steel_nails) == 50, "bought 50 steel nails (%u)", held(steel_nails));
    close_modal();
    give(WCN_OBJ_HAMMER, 1);

    printf("portal, building mode\n");
    place_near(loc_of_def(W->con->ix->portal_def).tile);
    CHECK(click_loc(is_portal, 3), "Build mode op on the Rimmington portal");
    UNTIL(in_house(), 40);
    CHECK(in_house() && W->con->agents[0].build && W->con->houses[0].n == 2, "in a fresh house (garden, parlour) in building mode at %d,%d,%d", AG->p.x, AG->p.y,
          AG->plane);
    tick();

    CHECK(click_loc(is_exit, 5), "Remove on the only exit portal");
    UNTIL(AG->modal == WORLD_MODAL_BUILD, 30);
    CHECK(W->con->agents[0].menu == WCN_MENU_REMOVE && !mask_now()[WMASK_IFACE + WIF_WIN + WCN_CONFIRM_YES],
          "cannot confirm removing the last exit portal");
    iface(WIF_WIN + WCN_CONFIRM_NO, -1);
    tick();
    int garden = door_class(0);
    CHECK(garden, "door leads to starter garden");
    act[WHEAD_PRIMARY] = garden;
    tick();
    UNTIL(AG->modal == WORLD_MODAL_BUILD, 30);
    CHECK(W->con->agents[0].menu == WCN_MENU_REMOVE_ROOM && !mask_now()[WMASK_IFACE + WIF_WIN + WCN_CONFIRM_YES],
          "cannot confirm removing the garden with the last exit portal");
    iface(WIF_WIN + WCN_CONFIRM_NO, -1);
    tick();
    printf("furniture\n");
    CHECK(build_chair(), "crude wooden chair built: 58 xp, 2 planks");
    uint32_t nails_used = 50 - held(steel_nails);
    CHECK(nails_used >= 2, "at least 2 nails used (%u)", nails_used);
    CHECK(click_loc(is_crude_chair, 5), "Remove on the chair");
    UNTIL(AG->modal == WORLD_MODAL_BUILD, 30);
    CHECK(W->con->agents[0].menu == WCN_MENU_REMOVE, "removal asks to confirm");
    iface(WIF_WIN + WCN_CONFIRM_YES, -1);
    tick();
    tick();
    CHECK(!loc_class_where(is_crude_chair, 5) && loc_class_where(is_chair_space, 5), "the chair is gone, its space back");
    CHECK(build_chair(), "the chair builds again");

    printf("room\n");
    uint32_t coins0 = held(coins);
    int door = door_class(-1);
    CHECK(door, "a door hotspot leads out of the house");
    act[WHEAD_PRIMARY] = door;
    tick();
    UNTIL(AG->modal == WORLD_MODAL_BUILD, 30);
    CHECK(W->con->agents[0].menu == WCN_MENU_ROOM && mask_now()[WMASK_IFACE + WIF_WIN + WCN_ROOM_PARLOUR], "room menu with the parlour buildable");
    iface(WIF_WIN + WCN_ROOM_PARLOUR, -1);
    CHECK(W->con->agents[0].menu == WCN_MENU_PLACE, "placement preview");
    iface(WIF_WIN + WCN_PLACE_CW, -1);
    iface(WIF_WIN + WCN_PLACE_BUILD, -1);
    tick();
    CHECK(W->con->houses[0].n == 3 && coins0 - held(coins) == WCN_ROOMS[WCN_ROOM_PARLOUR].cost, "a parlour added for %u coins (rooms %u)",
          WCN_ROOMS[WCN_ROOM_PARLOUR].cost, W->con->houses[0].n);

    int parlour = door_class(2);
    CHECK(parlour, "door leads to new parlour");
    act[WHEAD_PRIMARY] = parlour;
    tick();
    UNTIL(AG->modal == WORLD_MODAL_BUILD, 30);
    CHECK(W->con->agents[0].menu == WCN_MENU_REMOVE_ROOM && mask_now()[WMASK_IFACE + WIF_WIN + WCN_CONFIRM_YES],
          "can confirm removing the new parlour");
    iface(WIF_WIN + WCN_CONFIRM_YES, -1);
    tick();
    CHECK(W->con->houses[0].n == 2, "removed the new parlour");

    printf("exit and home\n");
    uint64_t zones = W->con->agents[0].zones;
    place_by_house_loc(WCN_LOC_EXIT_PORTAL);
    CHECK(click_loc(is_exit, 1), "Enter on the exit portal");
    UNTIL(!in_house(), 60);
    CHECK(!in_house() && AG->p.x == WCN_EXIT_X && AG->p.y == WCN_EXIT_Y && !W->con->agents[0].zones, "out at the Rimmington portal, house unloaded");
    int leftovers = 0;
    for (uint64_t m = zones; m; m &= m - 1) {
        int b = __builtin_ctzll(m);
        leftovers += world_zone_find(W, wcn_zone(W, 0, b >> 3, b & 7)) != NULL;
    }
    CHECK(!leftovers, "%d zones of the unloaded house remain", leftovers);
    tick();
    CHECK(click_loc(is_portal, 2), "Home op on the portal");
    UNTIL(in_house(), 40);
    tick();
    CHECK(in_house() && !W->con->agents[0].build, "home without building mode");
    CHECK(loc_class_where(is_crude_chair, 5), "the chair stands");
    int hotspots = 0;
    for (int k = 0; k < OA->n_loc; k++) hotspots += is_hotspot(OA->loc[k].def) || is_door(OA->loc[k].def);
    CHECK(!hotspots, "no hotspot shows outside building mode (%d)", hotspots);

    /* Regression for 0005 SIGSEGV: laying a Hunter trap inside a POH must be refused so wcn_unload cannot orphan its loc delta. */
    uint16_t snare = SKILL_TRAPS[0].obj;
    osrs_obj_inv_add(&AG->inv, snare, 1);
    AG->inv.rev = osrs_rev_next(AG->inv.rev);
    tick();
    int snare_slot = inv_slot(snare);
    CHECK(snare_slot >= 0, "bird snare added to inventory inside POH");
    WorldTarget stgt = {.kind = WORLD_TARGET_HELD, .handle = (uint32_t)snare_slot, .type = snare, .op = 1};
    wht_lay(W, W->skill->other->hunt, 0, &stgt);
    CHECK(AG->message == WORLD_MSG_NOTHING_INTERESTING && W->skill->other->hunt->n == 0 && held(snare) == 1,
          "wht_lay refuses bird snare inside POH");
    wht_laid(W, W->skill->other->hunt, 0, wht_trap_kind(snare));
    CHECK(W->skill->other->hunt->n == 0 && held(snare) == 1,
          "wht_laid refuses bird snare if teleported into POH during lay delay");
    place_by_house_loc(WCN_LOC_EXIT_PORTAL);
    CHECK(click_loc(is_exit, 1), "exit POH cleanly after refused trap lay");
    UNTIL(!in_house(), 60);
    for (int k = 0; k < WHT_LIFE_TICKS + 10; k++) tick();
    CHECK(W->skill->other->hunt->n == 0, "no dangling hunter trap crashes after POH unload");

    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
