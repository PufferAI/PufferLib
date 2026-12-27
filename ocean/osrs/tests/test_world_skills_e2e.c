/* Every non-combat skill (and ranged and Bind) end to end through the osrs_world env's action heads (each class checked against the mask, decoded by
   wobs_decode, stepped by puf_step). One fresh account (Learning the Ropes template). Setup between skills only moves the agent next to
   the resource and adds what a player would have bought or carried there; every skilling action is a PRIMARY, INV or IFACE class
   chosen from the observation:
   - woodcutting at the nearest Lumbridge tree (log, xp, first roll on the axe clock, the tree falls and grows back)
   - firemaking from the inventory (fire loc, ashes later, the step off the fire tile)
   - selling at the Lumbridge general store, buying a hammer and a knife there, replacing a lost axe and pickaxe at the nearest shop that
     stocks them and a lost small fishing net likewise
   - fishing shrimps at the nearest small net spot (catches on the 5-tick clock), cooking them on a fire through the Use selection
   - mining copper and tin (ore, xp, rock depleted then respawned), smelting bronze at the nearest furnace and smithing a dagger at the
     nearest anvil through make-X
   - fletching arrow shafts (knife on logs, make-X), crafting a ball of wool on the Lumbridge castle spinning wheel
   - prayer: kills a chicken, takes its bones, buries them; thieving: pickpockets a man until a success
   - Pray-at: Thick Skin drained to 0 Prayer, the Lumbridge church altar recharges it (human_pray), refuses at full; the Edgeville
     Monastery altar boosts 2 above the level and resets the drain clock with no kneel; the Nature Grotto altar refuses before Nature Spirit
   - magic: Lvl-1 Enchant on a sapphire ring through the SPELL head
   - herblore: cleans a grimy guam and makes a guam potion (unf); runecraft: air talisman on the Falador ruins, craft, portal out
   - agility: one lap of the Gnome Stronghold course; farming: rakes, plants and harvests potatoes at the Falador allotment
   - Agility dispenser (Agility 99 seeded): Tag before a lap fills run energy and gives no ticket, a Wilderness Agility Course lap (a
     failed obstacle is tried again from beside it), Tag gives one ticket and a second Tag none, Redeem trades it for 200 xp, Redeem
     with none refused
   - hunter: lays a bird snare by the crimson swifts and checks the catch
   - the fresh account's bank holds the Learning the Ropes 25 coins
   - Sheep Shearer: Fred's dialogue gives shears, 20 sheep sheared through Shear (one through Use shears), each turns sheared and
     regrows after 50 ticks, 20 balls spun on the castle wheel, handed in: quest done
   - Rune Mysteries from Duke Horacio, Sedridor, Aubury and back, Aubury's Teleport refused before and taking the agent into the essence
     mine after, rune essence mined (pure essence at 30 Mining), an exit portal back to Aubury
   - ranged from the starting kit: shortbow and bronze arrows wielded, chickens killed from range (accurate, longrange), arrows spent and
     dropped, Ranged and Defence xp, an oak shortbow refused at Ranged 1, an empty quiver refused; Bind holds a cow for 8 ticks
   - after the rest: a dark bow looses two arrows per attack; a Zaryte crossbow's Evoke through the SIDE special button with ruby
     bolts (e) costs the agent 10% of its hitpoints when it lands; a chinchompa thrown in multi-way combat hits the NPC beside its target
   - Mage Arena I start (Magic 60 seeded): the arena's enter lever refused before, Kolodion's dialogue through the IFACE classes starts
     the miniquest, the enter lever into the arena and the exit lever back out
   - Lumbridge Home Teleport: a walk cancels the cast, a full cast plays its stage seqs and spotanims, lands 24 ticks after the cast
     within 1 of Lumbridge and starts the 3,000 tick cooldown */
#include "ocean/osrs/tests/world_heads_fixture.h"
#include "ocean/osrs/world/world_view.h"

/** Setup: drops kit objs the remaining skills never use until need slots are free. */
static void make_room(uint32_t need) {
    static const char* const spare[] = {"bronze_arrow", "wooden_shield", "bread",          "shrimp",       "burnt_shrimp", "bucket_empty", "pot_empty",
                                        "bronze_dagger", "waterrune",    "earthrune",      "bodyrune",     "mindrune",     "arrow_shaft",  "ball_of_wool",
                                        "copper_ore",    "tin_ore",      "ashes",          "ring_of_recoil", "guamvial",   "air_talisman", "hammer",
                                        "knife",         "net",          "bronze_pickaxe", "tinderbox",    "logs"};
    for (size_t i = 0; i < sizeof(spare) / sizeof(spare[0]) && (uint32_t)osrs_obj_inv_free_slots(&AG->inv) < need; i++)
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
            if (AG->inv.obj[s] == obj_named(spare[i])) AG->inv.obj[s] = OSRS_OBJ_NONE, AG->inv.count[s] = 0;
}

/** Setup: adds n of obj, making room first. */
static void give(uint16_t obj, uint32_t n) {
    make_room(osrs_obj_has(obj, OSRS_OBJ_STACKABLE) ? 1 : n);
    if (!osrs_obj_inv_add(&AG->inv, obj, n)) world_abort("skills e2e: kit does not fit");
}

/* ---- woodcutting, firemaking ---- */

static int is_tree(uint32_t i, uint16_t def) {
    if (world_loc_find(W, loc_tile(i), def, W->s->locs[i].shape_angle).src == WORLD_NONE32) return 0;
    uint16_t r = W->skill->ix->def_gather[def];
    return r != WORLD_NONE16 && SKILL_ROWS[r].skill == OSRS_SKILL_WOODCUTTING && SKILL_ROWS[r].level == 1 &&
           SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == obj_named("logs") && !strcmp(osrs_world_op_name(W->s, W->s->loc_defs[def].op[0]), "Chop down");
}

/** Chops one log at the nearest regular tree to (x, y); the tree falls after it and grows back. */
static int chop(int x, int y, int check_respawn) {
    uint16_t logs = obj_named("logs");
    WorldLoc tree = nearest_loc(x, y, 0, is_tree);
    if (tree.src == WORLD_NONE32 || !place_by_loc(tree, 3)) return 0;
    uint16_t r = W->skill->ix->def_gather[tree.def];
    int c = loc_class(tree, W->skill->ix->def_gather_op[tree.def]);
    CHECK(c, "tree at %u,%u in a loc slot with its Chop down op allowed", osrs_world_tile_x(tree.tile), osrs_world_tile_y(tree.tile));
    if (!c) return 0;
    uint32_t logs0 = held(logs), xp0 = xp(OSRS_SKILL_WOODCUTTING), t0 = W->tick, clock_seen = 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    for (int t = 0; t < 200 && held(logs) == logs0; t++) {
        clock_seen |= obs()[WOBS_SELF_ACTION_CLOCK] == 255;
        tick();
    }
    uint32_t got = W->tick - t0;
    WorldLoc now = world_loc_find(W, tree.tile, tree.def, tree.shape_angle);
    printf("  log after %u ticks at %u,%u, wc xp +%.1f, tree gone %d, anim %u\n", got, osrs_world_tile_x(tree.tile), osrs_world_tile_y(tree.tile),
           (xp(OSRS_SKILL_WOODCUTTING) - xp0) / 10.0, now.src == WORLD_NONE32, anim_since(t0));
    CHECK(held(logs) == logs0 + 1 && xp(OSRS_SKILL_WOODCUTTING) - xp0 == SKILL_ROWS[r].xp_tenths, "one log, %u xp tenths", SKILL_ROWS[r].xp_tenths);
    CHECK(got >= SKILL_ROWS[r].first_ticks + 1u && clock_seen, "first roll waits the skilling clock (log after %u ticks)", got);
    CHECK(now.src == WORLD_NONE32 && AG->ix.kind == WORLD_TARGET_NONE, "the tree fell after one log and the chop stopped");
    if (!check_respawn) return 1;
    WorldViewLoc locs[2];
    uint64_t before = world_hash(W);
    int n = world_view_locs(W, locs, 2);
    uint32_t tree_id = W->s->loc_def_cache_id[tree.def];
    CHECK(n == 2 && locs[0].kind == WORLD_VIEW_LOC_HIDE && locs[0].loc_id == tree_id &&
              locs[1].kind == WORLD_VIEW_LOC_ADD && locs[1].loc_id == wsk_depleted_cache_id(tree_id) &&
              locs[1].x == osrs_world_tile_x(tree.tile) && locs[1].y == osrs_world_tile_y(tree.tile),
          "the viewer replaces the felled tree with its stump, not the collision stand-in");
    CHECK(world_hash(W) == before, "reading the stump leaves the world unchanged");
    const SkillGather* g = &SKILL_GATHER[SKILL_ROWS[r].aux];
    UNTIL(world_loc_find(W, tree.tile, tree.def, tree.shape_angle).src != WORLD_NONE32, g->respawn_hi + 2);
    CHECK(world_loc_find(W, tree.tile, tree.def, tree.shape_angle).src != WORLD_NONE32, "the tree grew back within %u ticks", g->respawn_hi);
    CHECK(world_view_locs(W, locs, 2) == 0, "the viewer restores the original tree on regrowth");
    printf("  tree back at tick %u (respawn %u..%u)\n", W->tick, g->respawn_lo, g->respawn_hi);
    return 1;
}

static int woodcutting(void) {
    uint16_t logs = obj_named("logs");
    uint32_t xp0 = xp(OSRS_SKILL_WOODCUTTING);
    int ok = chop(AG->p.x, AG->p.y, 1);
    for (int i = 0; i < 6 && ok; i++) ok = chop(AG->p.x, AG->p.y, 0);
    report("woodcutting", ok && held(logs) == 7, "%u logs, xp +%.1f, Tree falls after one log and regrows (bronze axe from the kit)", held(logs),
           (xp(OSRS_SKILL_WOODCUTTING) - xp0) / 10.0);
    return ok;
}

static int firemaking(void) {
    uint16_t logs = obj_named("logs"), tinderbox = obj_named("tinderbox"), ashes = obj_named("ashes");
    uint32_t xp0 = xp(OSRS_SKILL_FIREMAKING), logs0 = held(logs), t0 = W->tick;
    int x0 = AG->p.x, y0 = AG->p.y;
    int used = use_on_item(tinderbox, logs);
    UNTIL(xp(OSRS_SKILL_FIREMAKING) != xp0, 60);
    uint32_t fire_tile = osrs_world_pack_tile((uint32_t)x0, (uint32_t)y0, 0);
    int lit = world_tile_has_loc(W, fire_tile);
    printf("  fire at %d,%d after %u ticks, agent at %d,%d, fm xp +%.1f, anim %u\n", x0, y0, W->tick - t0, AG->p.x, AG->p.y,
           (xp(OSRS_SKILL_FIREMAKING) - xp0) / 10.0, anim_since(t0));
    CHECK(used && lit && held(logs) == logs0 - 1 && (AG->p.x != x0 || AG->p.y != y0), "tinderbox on logs lit a fire on the tile and stepped off it");
    UNTIL(!world_tile_has_loc(W, fire_tile), 260);
    int ashed = world_obj_find(W, fire_tile, ashes, WORLD_NO_OWNER) != WORLD_NONE16;
    report("firemaking", used && lit && xp(OSRS_SKILL_FIREMAKING) - xp0 == 400 && ashed, "Use tinderbox on logs: fire loc, +40 xp, step off; ashes when it burns out (%d)",
           ashed);
    return lit;
}

/* ---- shops ---- */

/** Spawn and op of the shop keeper nearest (x, y) on plane 0 whose shop stocks obj (WORLD_NONE32 for none). */
static uint32_t shop_with(uint16_t obj, int x, int y, uint8_t* op) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
        int d = cheb((int)osrs_world_tile_x(sp->tile), (int)osrs_world_tile_y(sp->tile), x, y);
        if (osrs_world_tile_plane(sp->tile) || d >= best_d) continue;
        for (uint8_t k = 1; k <= 5; k++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, sp->npc, k);
            if (!b || b->role != WE_ROLE_SHOP) continue;
            const WsShop* s = &WS_SHOPS[b->shop];
            for (uint32_t r = s->first_row; r < s->first_row + s->n_rows; r++)
                if (WS_ROWS[r].obj == obj) best = i, best_d = d, *op = k;
        }
    }
    return best;
}

static int open_shop(uint32_t keeper, uint8_t op) {
    uint32_t t = W->s->npc_spawns[keeper].tile;
    place_at((int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), (int)osrs_world_tile_plane(t));
    for (int attempt = 0; attempt < 4 && AG->modal != WORLD_MODAL_SHOP; attempt++) {
        int c = npc_class(keeper, op);
        if (!c) {
            ticks(2);
            continue;
        }
        act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(AG->modal == WORLD_MODAL_SHOP || AG->ix.kind == WORLD_TARGET_NONE, 30);
    }
    if (AG->modal != WORLD_MODAL_SHOP)
        printf("  shop keeper %u (npc %u) at %d,%d op %u never opened: agent at %d,%d, message %u, class %d\n", keeper, W->s->npc_spawns[keeper].npc,
               W->npcs[keeper].x, W->npcs[keeper].y, op, AG->p.x, AG->p.y, AG->message, npc_class(keeper, op));
    return AG->modal == WORLD_MODAL_SHOP;
}

static int shop_line(uint16_t obj) {
    WsView lines[WE_SHOP_LINES];
    uint32_t n = ws_view(&E->econ.shops, E->econ.agents[0].shop, W->tick, lines, WE_SHOP_LINES);
    for (uint32_t i = 0; i < n && i < WOBS_WIN; i++)
        if (lines[i].obj == obj) return (int)i;
    return -1;
}

/** Buys one obj in the open shop through its window slot. */
static int shop_buy(uint16_t obj) {
    int k = shop_line(obj);
    uint32_t before = held(obj);
    if (k < 0 || !mask()[WMASK_IFACE + WIF_WIN + k]) return 0;
    act[WHEAD_IFACE] = WIF_WIN + k;
    act[WHEAD_COUNT] = WE_AMT_1 + 1;
    tick();
    return held(obj) == before + 1;
}

/** Sells one obj in the open shop through its inventory-side slot (shops sell 1, 5, 10 or 50). */
static int shop_sell(uint16_t obj) {
    int s = inv_slot(obj);
    uint32_t before = held(obj);
    if (s < 0 || !mask()[WMASK_IFACE + WIF_INV + s]) return 0;
    act[WHEAD_IFACE] = WIF_INV + s;
    act[WHEAD_COUNT] = WE_AMT_1 + 1;
    tick();
    return held(obj) == before - 1;
}

static void close_modal(void) {
    if (AG->modal == WORLD_MODAL_NONE) return;
    if (mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]) act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
    tick();
    ticks(2);
}

/** Buys obj at the nearest shop that stocks it. */
static int buy_at_nearest(uint16_t obj) {
    uint8_t op = 0;
    uint32_t keeper = shop_with(obj, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y, &op);
    if (keeper == WORLD_NONE32 || !open_shop(keeper, op)) {
        printf("  no shop opened for %s (keeper %u npc %u at %d,%d,%d op %u, agent at %d,%d, modal %u msg %u, slot class %d)\n", osrs_obj_gameval_name(obj),
               keeper, keeper == WORLD_NONE32 ? 0 : W->s->npc_spawns[keeper].npc, W->npcs[keeper].x, W->npcs[keeper].y, W->npcs[keeper].plane, op, AG->p.x,
               AG->p.y, AG->modal, AG->message, npc_class(keeper, op));
        return 0;
    }
    uint32_t coins = held(WE_OBJ_COINS);
    int ok = shop_buy(obj);
    printf("  %s at %s (npc %u at %d,%d) for %u coins: %d\n", osrs_obj_gameval_name(obj), WS_SHOP_NAMES[E->econ.agents[0].shop], W->s->npc_spawns[keeper].npc,
           W->npcs[keeper].x, W->npcs[keeper].y, coins - held(WE_OBJ_COINS), ok);
    close_modal();
    return ok;
}

static int shopping(void) {
    uint16_t logs = obj_named("logs"), bow = obj_named("shortbow"), sword = obj_named("bronze_sword"), hammer = obj_named("hammer");
    uint16_t knife = obj_named("knife"), axe = obj_named("bronze_axe"), pick = obj_named("bronze_pickaxe"), net = obj_named("net");
    uint8_t op = 0;
    uint32_t keeper = shop_with(hammer, 3212, 3247, &op);
    int opened = keeper != WORLD_NONE32 && open_shop(keeper, op);
    uint32_t c0 = held(WE_OBJ_COINS), logs0 = held(logs);
    int sold = opened && shop_sell(bow) && shop_sell(sword);
    uint32_t c1 = held(WE_OBJ_COINS);
    int bought = sold && shop_buy(hammer) && shop_buy(knife);
    printf("  %s: sold a shortbow and a bronze sword for %u coins, hammer and knife for %u\n", opened ? WS_SHOP_NAMES[E->econ.agents[0].shop] : "-", c1 - c0,
           c1 - held(WE_OBJ_COINS));
    report("shop sell", sold && c1 > c0, "general store near Lumbridge: shortbow and bronze sword sold through IFACE inventory slots for %u coins", c1 - c0);
    CHECK(held(logs) == logs0, "logs kept for fletching and fires");
    close_modal();
    take_all(axe), take_all(pick), take_all(net);
    WorldLoc tree = nearest_loc(AG->p.x, AG->p.y, 0, is_tree);
    uint8_t chop_op = tree.src != WORLD_NONE32 ? W->skill->ix->def_gather_op[tree.def] : 0;
    int no_axe = tree.src != WORLD_NONE32 && place_by_loc(tree, 3) && loc_class(tree, chop_op) == 0;
    int msg_no_axe = 0;
    if (no_axe) {
        WorldInput direct = {.click = WORLD_CLICK_LOC, .tile = tree.tile, .type = tree.def, .op = chop_op, .shape_angle = tree.shape_angle};
        for (int k = 0; k < 10 && msg_no_axe != WORLD_MSG_TOOL_REQUIRED; k++) {
            world_step(W, E->scratch[0], &direct);
            direct = (WorldInput){0};
            if (AG->message == WORLD_MSG_TOOL_REQUIRED) msg_no_axe = AG->message;
        }
        wobs_index(W, E->obs);
        wobs_invalidate(E->obs, 0);
        tick();
    }
    report("tool message", no_axe && msg_no_axe == WORLD_MSG_TOOL_REQUIRED, "Chop down without an axe: masked and TOOL_REQUIRED (OR Woodcutting.kt \"You need an axe to chop down this tree.\")");
    int axe_ok = buy_at_nearest(axe), pick_ok = buy_at_nearest(pick), net_ok = buy_at_nearest(net);
    report("shop buy", bought && axe_ok && pick_ok && net_ok, "hammer %d knife %d; lost tools replaced: bronze axe %d, bronze pickaxe %d, small fishing net %d",
           held(hammer) > 0, held(knife) > 0, axe_ok, pick_ok, net_ok);
    return bought;
}

/* ---- fishing, cooking ---- */

/** The nearest active fishing spot spawn to (x, y) with an op whose cascade catches out, *op its slot. */
static uint32_t spot_with(uint16_t out, int x, int y, uint8_t* op) {
    const WskIndex* ix = W->skill->ix;
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t s = 0; s < ix->spot_n; s++) {
        uint32_t i = ix->spot_spawn[s];
        const WorldNpc* n = &W->npcs[i];
        int d = cheb(n->x, n->y, x, y);
        if (n->plane || d >= best_d) continue;
        for (uint8_t k = 1; k <= 5; k++) {
            const SkillNpcOp* e = wsk_npc_op(W->s->npc_spawns[i].npc, k);
            if (!e) continue;
            for (int j = 0; j < e->count; j++) {
                const SkillRow* r = &SKILL_ROWS[e->row + j];
                if (r->level == 1 && SKILL_IO[r->io_first + r->in_count].obj == out) best = i, best_d = d, *op = k;
            }
        }
    }
    return best;
}

static int fishing(int want) {
    uint16_t shrimp = obj_named("raw_shrimp");
    uint8_t op = 0;
    uint32_t spot = spot_with(shrimp, AG->p.x, AG->p.y, &op);
    printf("  spot %u (npc %u) at %d,%d op %u\n", spot, spot == WORLD_NONE32 ? 0 : W->s->npc_spawns[spot].npc, spot == WORLD_NONE32 ? 0 : W->npcs[spot].x,
           spot == WORLD_NONE32 ? 0 : W->npcs[spot].y, op);
    if (spot == WORLD_NONE32) return 0;
    place_at(W->npcs[spot].x - 1, W->npcs[spot].y, 0);
    uint32_t xp0 = xp(OSRS_SKILL_FISHING), t0 = W->tick, s0 = held(shrimp), last = 0, gaps_ok = 1, catches = 0;
    int c = npc_class(spot, op);
    CHECK(c, "fishing spot %u at %d,%d in an NPC slot with op %u allowed", W->s->npc_spawns[spot].npc, W->npcs[spot].x, W->npcs[spot].y, op);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    uint32_t moved_at = 0;
    for (int t = 0; t < 400 && (int)held(shrimp) - (int)s0 < want; t++) {
        uint32_t before = osrs_obj_inv_free_slots(&AG->inv);
        tick();
        if (osrs_obj_inv_free_slots(&AG->inv) < before) {
            if (last && (W->tick - last) % 5) gaps_ok = 0;
            last = W->tick, catches++;
        }
        if (AG->ix.kind != WORLD_TARGET_NPC) {
            moved_at = W->tick;
            spot = spot_with(shrimp, AG->p.x, AG->p.y, &op);
            c = npc_class(spot, op);
            if (!c) place_at(W->npcs[spot].x - 1, W->npcs[spot].y, 0), c = npc_class(spot, op);
            act[WHEAD_PRIMARY] = c;
        }
    }
    uint32_t got = held(shrimp) - s0;
    printf("  %u raw shrimps (%u catches, %u anchovies) in %u ticks, fishing xp +%.1f, gaps on the 5-tick clock %d, spot moved at tick %u, anim %u\n", got,
           catches, held(obj_named("raw_anchovies")), W->tick - t0, (xp(OSRS_SKILL_FISHING) - xp0) / 10.0, gaps_ok, moved_at, anim_since(t0));
    report("fishing", (int)got >= want && xp(OSRS_SKILL_FISHING) - xp0 == got * 100 && gaps_ok, "small net on shrimps: %u raw shrimps, +10 xp each, catches on 5-tick multiples",
           got);
    return (int)got >= want;
}

static int cooking_on_fire(void) {
    uint16_t logs = obj_named("logs"), tinderbox = obj_named("tinderbox"), raw = obj_named("raw_shrimp"), cooked = obj_named("shrimp");
    uint16_t burnt = obj_named("burnt_shrimp");
    int x0 = AG->p.x, y0 = AG->p.y;
    uint32_t fm0 = xp(OSRS_SKILL_FIREMAKING);
    use_on_item(tinderbox, logs);
    UNTIL(xp(OSRS_SKILL_FIREMAKING) != fm0, 60);
    uint32_t fire_tile = osrs_world_pack_tile((uint32_t)x0, (uint32_t)y0, 0);
    WorldLoc fire = {.src = WORLD_NONE32};
    for (int k = 0; k < OA->n_loc; k++)
        if (OA->loc[k].tile == fire_tile) fire = (WorldLoc){OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
    loc_debug("fire", (WorldLoc){0, fire_tile, W->skill->ix->fire_def, W->skill->ix->fire_shape_angle});
    CHECK(fire.src != WORLD_NONE32, "the lit fire shows in a loc slot");
    if (fire.src == WORLD_NONE32) return 0;
    uint32_t raw0 = held(raw), ok0 = held(cooked), burnt0 = held(burnt), xp0 = xp(OSRS_SKILL_COOKING), t0 = W->tick;
    int used = use_on_loc(raw, fire);
    int made = used && make(cooked, WE_AMT_ALL);
    UNTIL(!held(raw), 6 * (int)raw0 + 10);
    uint32_t ok_n = held(cooked) - ok0, burnt_n = held(burnt) - burnt0;
    printf("  fire def %u: %u raw -> %u cooked + %u burnt in %u ticks, cooking xp +%.1f, anim %u\n", fire.def, raw0, ok_n, burnt_n, W->tick - t0,
           (xp(OSRS_SKILL_COOKING) - xp0) / 10.0, anim_since(t0));
    report("cooking", made && !held(raw) && ok_n + burnt_n == raw0 && xp(OSRS_SKILL_COOKING) - xp0 == ok_n * 300,
           "raw shrimps used on a lit fire, make-X All: %u cooked (+30 xp each), %u burnt", ok_n, burnt_n);
    return made;
}

/* ---- mining, smithing ---- */

static uint16_t want_ore;

static int is_rock(uint32_t i, uint16_t def) {
    if (world_loc_find(W, loc_tile(i), def, W->s->locs[i].shape_angle).src == WORLD_NONE32) return 0;
    uint16_t r = W->skill->ix->def_gather[def];
    return r != WORLD_NONE16 && SKILL_ROWS[r].skill == OSRS_SKILL_MINING && SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == want_ore;
}

static int mine(uint16_t ore, int x, int y) {
    want_ore = ore;
    WorldLoc rock = nearest_loc(x, y, 0, is_rock);
    if (rock.src == WORLD_NONE32 || !place_by_loc(rock, 2)) return 0;
    uint16_t r = W->skill->ix->def_gather[rock.def];
    int c = loc_class(rock, W->skill->ix->def_gather_op[rock.def]);
    CHECK(c, "rock at %u,%u in a loc slot with Mine allowed", osrs_world_tile_x(rock.tile), osrs_world_tile_y(rock.tile));
    if (!c) return 0;
    uint32_t n0 = held(ore), xp0 = xp(OSRS_SKILL_MINING), t0 = W->tick;
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(held(ore) != n0, 300);
    WorldLoc gone = world_loc_find(W, rock.tile, rock.def, rock.shape_angle);
    printf("  %s at %u,%u after %u ticks, mining xp +%.1f, depleted %d, anim %u\n", osrs_obj_gameval_name(ore), osrs_world_tile_x(rock.tile), osrs_world_tile_y(rock.tile),
           W->tick - t0, (xp(OSRS_SKILL_MINING) - xp0) / 10.0, gone.src == WORLD_NONE32, anim_since(t0));
    CHECK(held(ore) == n0 + 1 && xp(OSRS_SKILL_MINING) - xp0 == SKILL_ROWS[r].xp_tenths && gone.src == WORLD_NONE32, "one ore, xp, the rock depleted");
    const SkillGather* g = &SKILL_GATHER[SKILL_ROWS[r].aux];
    UNTIL(world_loc_find(W, rock.tile, rock.def, rock.shape_angle).src != WORLD_NONE32, g->respawn_hi + 2);
    int back = world_loc_find(W, rock.tile, rock.def, rock.shape_angle).src != WORLD_NONE32;
    CHECK(back, "the rock respawned within %u ticks", g->respawn_hi);
    return held(ore) == n0 + 1 && back;
}

static int mining(void) {
    uint16_t copper = obj_named("copper_ore"), tin = obj_named("tin_ore");
    uint32_t xp0 = xp(OSRS_SKILL_MINING);
    int ok = mine(copper, 3229, 3148) && mine(tin, AG->p.x, AG->p.y);
    report("mining", ok, "copper and tin at the nearest rocks to the Lumbridge swamp mine: +%.1f xp, rocks depleted after one ore and respawned",
           (xp(OSRS_SKILL_MINING) - xp0) / 10.0);
    return ok;
}

static uint16_t want_fac;

static int is_fac(uint32_t i, uint16_t def) {
    (void)i;
    return (W->skill->ix->def_facility[def] & want_fac) != 0;
}

static int smithing(void) {
    uint16_t bar = obj_named("bronze_bar"), dagger = obj_named("bronze_dagger");
    want_fac = SKILL_FACILITY_FURNACE;
    WorldLoc furnace = nearest_loc(3222, 3218, 0, is_fac);
    if (furnace.src == WORLD_NONE32 || !place_by_loc(furnace, 3)) return 0;
    give(bar, 1);
    int bs = inv_slot(bar), os = inv_slot(obj_named("copper_ore"));
    if (bs > os) {
        OsrsObjInventory* inv = &AG->inv;
        uint16_t o = inv->obj[os];
        uint32_t n = inv->count[os];
        inv->obj[os] = inv->obj[bs], inv->count[os] = inv->count[bs], inv->obj[bs] = o, inv->count[bs] = n;
    }
    tick();
    uint32_t xp0 = xp(OSRS_SKILL_SMITHING), t0 = W->tick;
    int c = loc_any_class(furnace);
    CHECK(c, "furnace at %u,%u in a loc slot", osrs_world_tile_x(furnace.tile), osrs_world_tile_y(furnace.tile));
    act[WHEAD_PRIMARY] = c;
    tick();
    int smelted = make(bar, WE_AMT_ALL);
    UNTIL(held(bar) == 2, 20);
    CHECK(smelted && held(bar) == 2, "Smelt with a bronze bar ahead of the ores in the inventory still offers the bronze bar (smelted %d)", smelted);
    uint32_t smelt = xp(OSRS_SKILL_SMITHING) - xp0;
    printf("  furnace def %u at %u,%u: bar %u after %u ticks, smithing xp +%.1f, anim %u\n", furnace.def, osrs_world_tile_x(furnace.tile),
           osrs_world_tile_y(furnace.tile), held(bar), W->tick - t0, smelt / 10.0, anim_since(t0));
    want_fac = SKILL_FACILITY_ANVIL;
    WorldLoc anvil = nearest_loc(3222, 3218, 0, is_fac);
    if (anvil.src == WORLD_NONE32 || !place_by_loc(anvil, 3)) return 0;
    t0 = W->tick;
    uint32_t d0 = held(dagger);
    loc_debug("anvil", anvil);
    int used = use_on_loc(bar, anvil);
    int made = used && make(dagger, WE_AMT_ALL);
    UNTIL(!held(bar), 30);
    printf("  anvil def %u at %u,%u: dagger %u after %u ticks, smithing xp +%.1f, anim %u\n", anvil.def, osrs_world_tile_x(anvil.tile), osrs_world_tile_y(anvil.tile),
           held(dagger) - d0, W->tick - t0, (xp(OSRS_SKILL_SMITHING) - xp0 - smelt) / 10.0, anim_since(t0));
    report("smithing", smelt == 62 && made && held(dagger) == d0 + 2 && !held(bar) && xp(OSRS_SKILL_SMITHING) - xp0 == 62 + 250,
           "Smelt op at the nearest furnace with a bar ahead of the ores, make-X bronze bar (+6.2 xp), bronze daggers at the nearest anvil through Use bar + make-X All with the shop hammer (+25.0 xp)");
    return made;
}

static int is_roots(uint32_t i, uint16_t def) {
    (void)i;
    return W->s->loc_def_cache_id[def] == WT_LOC_ROOTS;
}

static void chop_roots(WorldLoc roots) {
    act[WHEAD_PRIMARY] = loc_class(roots, 1);
    CHECK(act[WHEAD_PRIMARY], "Chop missing at bruma roots");
    tick();
}

static void wintertodt(void) {
    WenvVec v = heads_solo();
    world_skill_set_level(&AG->p, OSRS_SKILL_FIREMAKING, WT_FM_REQ);
    world_skill_set_level(&AG->p, OSRS_SKILL_WOODCUTTING, 60);
    osrs_obj_inv_clear(&AG->inv);
    CHECK(world_wt_enter(W, 0), "Wintertodt entry");
    WorldLoc roots = nearest_loc(1621, 3988, 0, is_roots);
    CHECK(roots.src != WORLD_NONE32 && place_by_loc(roots, 3), "bruma roots placement");
    uint32_t before = xp(OSRS_SKILL_WOODCUTTING);
    chop_roots(roots);
    CHECK(AG->message == WORLD_MSG_TOOL_REQUIRED && !held(WT_OBJ_ROOT), "chopped without an axe");
    w_give(W, 0, WT_OBJ_DRAGON_AXE, 1);
    tick();
    chop_roots(roots);
    CHECK(AG->message == WORLD_MSG_LEVEL_TOO_LOW && !held(WT_OBJ_ROOT) && xp(OSRS_SKILL_WOODCUTTING) == before,
          "dragon axe at 60: message %u, roots %u, xp gain %u", AG->message, held(WT_OBJ_ROOT), xp(OSRS_SKILL_WOODCUTTING) - before);
    world_skill_set_level(&AG->p, OSRS_SKILL_WOODCUTTING, 61);
    before = xp(OSRS_SKILL_WOODCUTTING);
    const WorldInput cast = {.tile = roots.tile, .type = roots.def, .click = WORLD_CLICK_LOC, .op = WORLD_OP_SPELL,
                             .shape_angle = roots.shape_angle, .spell = SKILL_BOOKS[SKILL_BOOK_STANDARD][0] + 1};
    world_step(W, E->scratch[0], &cast);
    CHECK(!held(WT_OBJ_ROOT) && xp(OSRS_SKILL_WOODCUTTING) == before, "a spell on bruma roots must not chop them");
    chop_roots(roots);
    CHECK(held(WT_OBJ_ROOT) == 1 && xp(OSRS_SKILL_WOODCUTTING) > before, "dragon axe did not work at 61");
    world_skill_set_level(&AG->p, OSRS_SKILL_WOODCUTTING, 41);
    w_give(W, 0, obj_named("trail_gilded_axe"), 1);
    ticks(3);
    chop_roots(roots);
    CHECK(held(WT_OBJ_ROOT) == 2, "gilded axe at 41 ignored alongside unusable dragon axe");
    wenv_free(&v);
}

/* Wiki recipes: Bone mace 15192239, Bone shortbow 15351012, Bone staff 15192241. */
static void bone_weapons(void) {
    WenvVec v = heads_solo();
    const uint16_t spine = MIDGAME_OBJ_SCURRIUS_SPINE, mace = obj_named("rune_mace"), bow = obj_named("yew_shortbow");
    const uint16_t staff = obj_named("battlestaff"), chaos = obj_named("chaosrune"), chisel = obj_named("chisel");
    const uint16_t hammer = obj_named("hammer"), knife = obj_named("knife");
    osrs_obj_inv_clear(&AG->inv);
    give(spine, 1);
    give(mace, 1);
    give(hammer, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_SMITHING, 35);
    tick();
    CHECK(!select_item(spine), "spine + rune mace cannot bypass the anvil");
    want_fac = SKILL_FACILITY_ANVIL;
    WorldLoc anvil = nearest_loc(3222, 3218, 0, is_fac);
    uint32_t before = xp(OSRS_SKILL_SMITHING);
    CHECK(anvil.src != WORLD_NONE32 && place_by_loc(anvil, 3) && use_on_loc(mace, anvil), "smith bone mace on anvil");
    UNTIL(held(MIDGAME_OBJ_BONE_MACE), 16);
    CHECK(held(MIDGAME_OBJ_BONE_MACE) && held(hammer) && !held(spine) && !held(mace) && xp(OSRS_SKILL_SMITHING) == before + 3000,
          "anvil consumes both inputs and pays 300 Smithing XP");

    osrs_obj_inv_clear(&AG->inv);
    give(spine, 1);
    give(bow, 1);
    give(knife, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_FLETCHING, 34);
    tick();
    CHECK(!select_item(spine), "bone shortbow requires level 35");
    world_skill_set_level(&AG->p, OSRS_SKILL_FLETCHING, 35);
    before = xp(OSRS_SKILL_FLETCHING);
    tick();
    CHECK(use_on_item(bow, spine), "use bow on spine");
    UNTIL(held(28794), 4);
    CHECK(held(28794) && held(knife) && !held(spine) && !held(bow) && xp(OSRS_SKILL_FLETCHING) == before + 3000,
          "fletch bone shortbow, keep knife");

    osrs_obj_inv_clear(&AG->inv);
    give(spine, 1);
    give(staff, 1);
    give(chaos, 999);
    give(chisel, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_CRAFTING, 35);
    before = xp(OSRS_SKILL_CRAFTING);
    tick();
    CHECK(!select_item(spine), "999 chaos runes are not enough");
    give(chaos, 1);
    CHECK(osrs_obj_inv_del(&AG->inv, chisel, 1), "remove chisel");
    tick();
    CHECK(!select_item(spine), "bone staff requires a chisel");
    give(chisel, 1);
    tick();
    CHECK(use_on_item(spine, staff), "use spine on battlestaff");
    UNTIL(held(28796), 4);
    CHECK(held(28796) && held(chisel) && !held(spine) && !held(staff) && !held(chaos) && xp(OSRS_SKILL_CRAFTING) == before + 3000,
          "craft bone staff with 1000 chaos runes, keep chisel");
    wenv_free(&v);
}

/* ---- fletching, crafting ---- */

static int fletching(void) {
    uint16_t knife = obj_named("knife"), logs = obj_named("logs"), shaft = obj_named("arrow_shaft");
    uint32_t xp0 = xp(OSRS_SKILL_FLETCHING), logs0 = held(logs), t0 = W->tick;
    int used = use_on_item(knife, logs), made = used && make(shaft, WE_AMT_ALL);
    UNTIL(!held(logs), 60);
    printf("  %u arrow shafts after %u ticks, fletching xp +%.1f, anim %u\n", held(shaft), W->tick - t0, (xp(OSRS_SKILL_FLETCHING) - xp0) / 10.0, anim_since(t0));
    report("fletching", made && held(shaft) == 15 * logs0 && !held(logs) && xp(OSRS_SKILL_FLETCHING) - xp0 == 50 * logs0,
           "knife on logs, make-X All arrow shafts: %u shafts, +%.1f xp, all logs used", 15 * logs0, 5.0 * logs0);
    return made;
}

static int crafting(void) {
    uint16_t wool = obj_named("wool"), ball = obj_named("ball_of_wool");
    want_fac = SKILL_FACILITY_SPINNING_WHEEL;
    WorldLoc wheel = nearest_loc(3209, 3213, 1, is_fac);
    if (wheel.src == WORLD_NONE32) return 0;
    give(wool, 2);
    if (!place_by_loc(wheel, 3)) return 0;
    uint32_t xp0 = xp(OSRS_SKILL_CRAFTING), t0 = W->tick;
    loc_debug("wheel", wheel);
    int c = loc_any_class(wheel);
    CHECK(c, "spinning wheel at %u,%u,%u in a loc slot", osrs_world_tile_x(wheel.tile), osrs_world_tile_y(wheel.tile), osrs_world_tile_plane(wheel.tile));
    act[WHEAD_PRIMARY] = c;
    tick();
    int made = make(ball, WE_AMT_ALL);
    UNTIL(held(ball) == 2, 30);
    printf("  spinning wheel def %u: %u balls of wool after %u ticks, crafting xp +%.1f, anim %u\n", wheel.def, held(ball), W->tick - t0,
           (xp(OSRS_SKILL_CRAFTING) - xp0) / 10.0, anim_since(t0));
    report("crafting", made && held(ball) == 2 && !held(wool) && xp(OSRS_SKILL_CRAFTING) - xp0 == 50,
           "2 wool (seeded) spun on the Lumbridge castle wheel, make-X All: 2 balls, +2.5 xp each");
    return made;
}

/* ---- prayer, thieving ---- */

static int prayer(void) {
    uint16_t bones = obj_named("bones");
    make_room(4);
    uint32_t chicken = nearest_npc_named(3230, 3298, "Chicken", NULL);
    printf("  chicken spawn %u\n", chicken);
    if (chicken == WORLD_NONE32) return 0;
    place_at(W->npcs[chicken].x - 1, W->npcs[chicken].y, 0);
    uint32_t kills = W->tally[0].kills, t0 = W->tick;
    for (int t = 0; t < 200 && W->tally[0].kills == kills; t++) {
        if (AG->ix.kind == WORLD_TARGET_NONE) act[WHEAD_PRIMARY] = npc_class(chicken, OSRS_NPC_DEFS[W->combat.npc[chicken].def].attack_op);
        tick();
    }
    CHECK(W->tally[0].kills == kills + 1, "the chicken died to the agent's attacks (%u ticks)", W->tick - t0);
    int take = 0;
    for (int t = 0; t < 10 && !take; t++) take = obj_take_class(bones), tick();
    act[WHEAD_PRIMARY] = take;
    tick();
    UNTIL(held(bones), 20);
    CHECK(held(bones) == 1, "bones taken from the ground through an obj class");
    uint32_t xp0 = xp(OSRS_SKILL_PRAYER);
    int c = inv_class(bones, 1);
    act[WHEAD_INV] = c;
    t0 = W->tick;
    tick();
    UNTIL(xp(OSRS_SKILL_PRAYER) != xp0, 10);
    printf("  buried after %u ticks: prayer xp +%.1f, anim %u\n", W->tick - t0, (xp(OSRS_SKILL_PRAYER) - xp0) / 10.0, anim_since(t0));
    report("prayer", c && !held(bones) && xp(OSRS_SKILL_PRAYER) - xp0 == 45, "chicken killed, bones taken, Bury (INV iop 1): +4.5 xp");
    return c != 0;
}

static uint16_t want_altar;

static int is_altar(uint32_t i, uint16_t def) {
    (void)i;
    return def == want_altar;
}

/** Pray-at on the altar of cache id loc nearest (x, y, plane) through its PRIMARY class; the message it left. */
static int pray_at_altar(uint32_t loc, int x, int y, int plane) {
    want_altar = osrs_world_def_of_cache_id(W->s, loc);
    WorldLoc l = nearest_loc(x, y, plane, is_altar);
    CHECK(l.src != WORLD_NONE32 && place_by_loc(l, 2), "stood by altar %u", loc);
    tick();
    int c = loc_class(l, W->skill->other->ix->def_pray_op[l.def]);
    CHECK(c, "Pray-at class of altar %u allowed", loc);
    act[WHEAD_PRIMARY] = c;
    tick();
    int m = AG->message;
    for (int k = 0; k < 3 && !m; k++) tick(), m = AG->message;
    return m;
}

static int pray_at(void) {
    WorldPlayer* p = &AG->p;
    int base = p->base[OSRS_SKILL_PRAYER];
    AG->c.pvn_last = W->tick;
    tick();
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    tick();
    UNTIL(!p->current[OSRS_SKILL_PRAYER], 400);
    CHECK(!p->current[OSRS_SKILL_PRAYER] && !AG->c.prayers, "Thick Skin drained Prayer to 0 and switched off");
    uint32_t t0 = W->tick;
    pray_at_altar(409, 3243, 3207, 0);
    int lumbridge = p->current[OSRS_SKILL_PRAYER] == base && anim_since(t0) == SKILL_SEQ_HUMAN_PRAY;
    CHECK(lumbridge, "Lumbridge altar: Prayer %d of %d, anim %u", p->current[OSRS_SKILL_PRAYER], base, anim_since(t0));
    want_altar = osrs_world_def_of_cache_id(W->s, 409);
    WorldLoc l_lumb = nearest_loc(3243, 3207, 0, is_altar);
    int full = !loc_class(l_lumb, 1) && p->current[OSRS_SKILL_PRAYER] == base;
    CHECK(full, "Lumbridge altar at full Prayer masked");
    AG->c.pvn_last = W->tick;
    tick();
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    tick();
    UNTIL(p->prayer_drain_counter >= 40, 60);
    int drained = p->prayer_drain_counter;
    CHECK(drained >= 40 && p->current[OSRS_SKILL_PRAYER] == base, "Thick Skin on, the drain clock at %d", drained);
    t0 = W->tick;
    pray_at_altar(2640, 3051, 3498, 1);
    int monastery = p->current[OSRS_SKILL_PRAYER] == base + 2 && p->prayer_drain_counter + 30 < drained && !anim_since(t0);
    CHECK(monastery, "Monastery altar: Prayer %d (level %d), drain clock %d, anim %u", p->current[OSRS_SKILL_PRAYER], base, p->prayer_drain_counter, anim_since(t0));
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    tick();
    p->current[OSRS_SKILL_PRAYER] = (uint8_t)base;
    int now = p->current[OSRS_SKILL_PRAYER];
    int grotto = pray_at_altar(3521, 3441, 9740, 1) == WORLD_MSG_QUEST_REQUIRED && p->current[OSRS_SKILL_PRAYER] == now;
    CHECK(grotto, "Nature Grotto altar refused before Nature Spirit");
    report("pray-at", lumbridge && full && monastery && grotto, "Lumbridge recharge with human_pray, masked at full; Monastery +2 and drain clock reset; Nature Grotto quest-gated");
    return lumbridge;
}

static int pickpocketable(uint32_t spawn) {
    for (uint8_t k = 1; k <= 5; k++) {
        const SkillNpcOp* e = wsk_npc_op(W->s->npc_spawns[spawn].npc, k);
        if (e && SKILL_ROWS[e->row].kind == SKILL_ROW_PICKPOCKET && SKILL_ROWS[e->row].level == 1) return k;
    }
    return 0;
}

/* Three fresh accounts in singles. The first fights the adjacent Man. Both others succeed on tick 3;
   on tick 5 their rolls straddle the level-1 threshold (180 succeeds, 181 stuns). */
static void shared_pickpocket(void) {
    const char* over[] = {"env.seed=753408", "env.score_world_every=0", "env.life_ticks=500000"};
    WenvVec v = heads_world(3, over, 3);
    uint32_t man = nearest_npc_named(AG->p.x, AG->p.y, "", pickpocketable);
    if (man == WORLD_NONE32) world_abort("missing Lumbridge pickpocket target");
    int pick = pickpocketable(man), attack = world_npc_attack_op(W, man);
    act[WHEAD_PRIMARY] = npc_class(man, attack);
    CHECK(act[WHEAD_PRIMARY] && !world_in_multi(W, AG), "attack available in singles");
    tick();
    for (uint32_t attempt = 1; attempt <= 2; attempt++) {
        for (int a = 1; a <= 2; a++) {
            drive(a);
            int c = npc_class_in(mask_now(), man, pick);
            CHECK(c && !npc_class_in(mask_now(), man, attack), "agent %d can pickpocket but not attack the occupied Man", a);
            E->agents[a].actions[WHEAD_PRIMARY] = c;
        }
        puf_step(E);
        for (int a = 1; a <= 2; a++) {
            E->agents[a].actions[WHEAD_PRIMARY] = 0;
            CHECK(W->tally[a].pick_rolls == attempt - 1, "agent %d has not rolled on the click tick", a);
        }
        tick();
        for (int a = 1; a <= 2; a++) {
            drive(a);
            uint32_t won = a == 2 ? 1 : attempt;
            CHECK(W->tally[a].pick_rolls == attempt && held(22521) == won && xp(OSRS_SKILL_THIEVING) == 80 * won,
                  "agent %d roll %u: independent XP and pouches", a, attempt);
        }
    }
    ticks(2);
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] == 9 && W->agents[1].p.current[OSRS_SKILL_HITPOINTS] == 10, "only the failed thief took damage");
    /* Eating the starter shrimp extends the shared clock from +8 to +11. Re-op on that due tick, not one tick later. */
    act[WHEAD_EAT] = 1 + inv_action_slot(315, mask_now() + WMASK_EAT + 1, 1);
    act[WHEAD_PRIMARY] = npc_class_in(mask_now(), man, pick);
    tick();
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] == 10 && !held(315), "ate during stun");
    ticks(8);
    CHECK(W->tally[2].pick_rolls == 2 && AG->delay_state == WORLD_DELAY_ACTIVE, "food-delayed pickpocket starts at +11");
    tick();
    CHECK(W->tally[2].pick_rolls == 3, "food-delayed roll at +12");
    wenv_free(&v);
}

static int thieving(void) {
    make_room(2);
    uint32_t man = nearest_npc_named(3222, 3218, "", pickpocketable);
    printf("  pickpocket spawn %u\n", man);
    if (man == WORLD_NONE32) return 0;
    int op = pickpocketable(man);
    place_at(W->npcs[man].x - 1, W->npcs[man].y, 0);
    uint32_t xp0 = xp(OSRS_SKILL_THIEVING), c0 = held(WE_OBJ_COINS), t0 = W->tick;
    int stuns = 0, hp0 = AG->p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 300 && xp(OSRS_SKILL_THIEVING) == xp0; t++) {
        if (AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state != WORLD_DELAY_ACTIVE && W->tick >= AG->frozen_until) act[WHEAD_PRIMARY] = npc_class(man, op);
        stuns += AG->frozen_until == W->tick + SKILL_PICKPOCKET_STUN_MOVE_TICKS;
        tick();
    }
    CHECK(held(22521) == 1 && held(WE_OBJ_COINS) == c0, "pickpocket should yield an unopened pouch");
    act[WHEAD_INV] = inv_class(22521, 1);
    tick();
    CHECK(!held(22521), "Open-all should consume the pouch");
    printf("  pickpocket after %u ticks: coins +%u, thieving xp +%.1f, stuns %d, hp %d -> %d\n", W->tick - t0, held(WE_OBJ_COINS) - c0,
           (xp(OSRS_SKILL_THIEVING) - xp0) / 10.0, stuns, hp0, AG->p.current[OSRS_SKILL_HITPOINTS]);
    report("thieving", xp(OSRS_SKILL_THIEVING) - xp0 == 80 && held(WE_OBJ_COINS) - c0 == 3, "pickpocket a Man (NPC op %d): 3 coins, +8 xp", op);
    return 1;
}

/* ---- herblore, runecraft ---- */

/** The PRODUCE row of skill making out, -1 for none. */
static int produce_row(OsrsSkill skill, uint16_t out) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_PRODUCE && SKILL_ROWS[r].skill == skill && SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == out) return r;
    return -1;
}

static int herblore(void) {
    uint16_t grimy = obj_named("unidentified_guam"), guam = obj_named("guam_leaf"), vial = obj_named("vial_water"), unf = obj_named("guamvial");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].var, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].min);
    world_skill_set_level(&AG->p, OSRS_SKILL_HERBLORE, 3);
    give(grimy, 1), give(vial, 1);
    tick();
    uint32_t xp0 = xp(OSRS_SKILL_HERBLORE), t0 = W->tick;
    int c = inv_class(grimy, 1);
    act[WHEAD_INV] = c;
    tick();
    UNTIL(held(guam), 10);
    uint32_t clean = xp(OSRS_SKILL_HERBLORE) - xp0;
    int r_clean = produce_row(OSRS_SKILL_HERBLORE, guam), r_unf = produce_row(OSRS_SKILL_HERBLORE, unf);
    printf("  cleaned after %u ticks: guam %u, herblore xp +%.1f (row %d xp %.1f)\n", W->tick - t0, held(guam), clean / 10.0, r_clean,
           r_clean >= 0 ? SKILL_ROWS[r_clean].xp_tenths / 10.0 : 0.0);
    t0 = W->tick;
    int used = use_on_item(guam, vial);
    UNTIL(held(unf), 10);
    printf("  guam on vial after %u ticks: unf %u, herblore xp +%.1f, anim %u\n", W->tick - t0, held(unf), (xp(OSRS_SKILL_HERBLORE) - xp0 - clean) / 10.0,
           anim_since(t0));
    report("herblore", c && used && held(unf) == 1 && !held(grimy) && !held(vial) && r_clean >= 0 && r_unf >= 0 && clean == SKILL_ROWS[r_clean].xp_tenths &&
                           xp(OSRS_SKILL_HERBLORE) - xp0 == clean + SKILL_ROWS[r_unf].xp_tenths,
           "Druidic Ritual unlock and level 3 seeded: Clean grimy guam (INV iop 1, no make-X), guam on vial of water: guam potion (unf)");
    return used;
}

static uint16_t want_def;

static int is_def(uint32_t i, uint16_t def) {
    (void)i;
    return def == want_def;
}

static int near_tile(uint32_t tile, int r) { return AG->plane == (int)osrs_world_tile_plane(tile) && cheb(AG->p.x, AG->p.y, (int)osrs_world_tile_x(tile), (int)osrs_world_tile_y(tile)) <= r; }

static int runecraft(void) {
    const WsoIndex* ox = W->skill->other->ix;
    uint16_t tali = obj_named("air_talisman"), ess = obj_named("blankrune"), air = obj_named("airrune");
    const SkillRuins* ru = NULL;
    for (size_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++)
        if (SKILL_RUINS[i].talisman == tali) ru = &SKILL_RUINS[i];
    if (!ru) return 0;
    want_def = osrs_world_def_of_cache_id(W->s, ru->ruins_loc);
    WorldLoc ruins = nearest_loc(2985, 3292, 0, is_def);
    give(tali, 1), give(ess, 5);
    if (ruins.src == WORLD_NONE32 || !place_by_loc(ruins, 3)) return 0;
    loc_debug("ruins", ruins);
    int entered = use_on_loc(tali, ruins);
    UNTIL(near_tile(ru->enter, 2), 20);
    int inside = near_tile(ru->enter, 2);
    printf("  talisman on the ruins: %d, inside %d at %d,%d,%d\n", entered, inside, AG->p.x, AG->p.y, AG->plane);
    WorldLoc altar = {.src = WORLD_NONE32}, portal = {.src = WORLD_NONE32};
    for (int k = 0; k < OA->n_loc; k++) {
        WorldLoc l = {OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
        if (ox->def_rc[l.def * WSO_RC_ROWS] != WORLD_NONE16) altar = l;
        if (ox->def_portal[l.def] != 0xFF) portal = l;
    }
    CHECK(altar.src != WORLD_NONE32 && portal.src != WORLD_NONE32, "the air altar and the exit portal in loc slots");
    if (altar.src == WORLD_NONE32 || portal.src == WORLD_NONE32) return 0;
    uint32_t xp0 = xp(OSRS_SKILL_RUNECRAFT), air0 = held(air), t0 = W->tick;
    int c = loc_class(altar, ox->def_rc_op[altar.def]);
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(held(air) >= air0 + 5, 20);
    uint16_t r = ox->def_rc[altar.def * WSO_RC_ROWS];
    printf("  craft-rune after %u ticks: air runes %u -> %u, essence %u, runecraft xp +%.1f, anim %u\n", W->tick - t0, air0, held(air), held(ess),
           (xp(OSRS_SKILL_RUNECRAFT) - xp0) / 10.0, anim_since(t0));
    int crafted = c && !held(ess) && held(air) == air0 + 5 && xp(OSRS_SKILL_RUNECRAFT) - xp0 == 5 * SKILL_ROWS[r].xp_tenths;
    c = loc_class(portal, ox->def_portal_op[portal.def]);
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(near_tile(ru->exit, 2), 20);
    int out = near_tile(ru->exit, 2);
    report("runecraft", entered && inside && crafted && out, "air talisman used on the Falador ruins, Craft-rune at the altar: 5 essence -> 5 air runes, +%.1f xp, portal out (%d)",
           (xp(OSRS_SKILL_RUNECRAFT) - xp0) / 10.0, out);
    return crafted;
}

/* ---- agility ---- */

/** Static placement of obstacle row r nearest the agent (other planes count far, and one the agent stands on the wrong side of), src
    WORLD_NONE32 for none. */
static WorldLoc obstacle_loc(int r) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        if (SKILL_NODES[i].row != r) continue;
        WorldLoc l = static_loc(SKILL_NODES[i].placement);
        int lx = (int)osrs_world_tile_x(l.tile), ly = (int)osrs_world_tile_y(l.tile);
        int d = cheb(lx, ly, AG->p.x, AG->p.y) + ((int)osrs_world_tile_plane(l.tile) != AG->plane) * 1000 +
                !wso_side_ok(SKILL_OBSTACLE[SKILL_ROWS[r].aux].side, AG->p.x, AG->p.y, lx, ly) * 500;
        if (d < best_d) best = l, best_d = d;
    }
    return best;
}

/** A lap of course from where the agent stands, through the heads: each obstacle's xp, the last one's lap bonus in Agility and Strength. */
static int agility_lap(const char* what, const SkillCourse* course) {
    const WsoIndex* ox = W->skill->other->ix;
    uint32_t xp0 = xp(OSRS_SKILL_AGILITY), xp2 = xp(course->bonus2_skill), t0 = W->tick, steps = 0, step_xp = 0;
    for (int r = course->row_first; r < course->row_first + course->row_count; r++) {
        WorldLoc l = obstacle_loc(r);
        int c = loc_class(l, ox->def_obstacle_op[l.def]);
        if (!c) {
            loc_debug("obstacle", l);
            break;
        }
        const WsoAgent* oa = &W->skill->other->agents[0];
        uint32_t before = xp(OSRS_SKILL_AGILITY), ts = W->tick;
        uint8_t step0 = oa->course_step;
        act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(oa->course_step != step0 && AG->delay_state != WORLD_DELAY_ACTIVE, 60);
        uint32_t gain = xp(OSRS_SKILL_AGILITY) - before;
        printf("  step %u (row %d) at %u,%u,%u: +%.1f xp in %u ticks, now at %d,%d,%d, hp %d, anim %u\n", SKILL_OBSTACLE[SKILL_ROWS[r].aux].step, r,
               osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), osrs_world_tile_plane(l.tile), gain / 10.0, W->tick - ts, AG->p.x, AG->p.y, AG->plane,
               AG->p.current[OSRS_SKILL_HITPOINTS], anim_since(ts));
        if (oa->course_step == step0) break;
        steps++, step_xp += SKILL_ROWS[r].xp_tenths;
        ticks(1);
    }
    uint32_t gained = xp(OSRS_SKILL_AGILITY) - xp0, gained2 = xp(course->bonus2_skill) - xp2;
    int ok = steps == course->row_count && gained == step_xp + course->bonus_xp_tenths && gained2 == course->bonus2_xp_tenths;
    report(what, ok, "lap: %u/%u obstacles, +%.1f xp (lap bonus %.1f), +%.1f %s in %u ticks", steps, course->row_count, gained / 10.0,
           course->bonus_xp_tenths / 10.0, gained2 / 10.0, WTEL_SKILL_NAME[course->bonus2_skill], W->tick - t0);
    return ok;
}

static const SkillCourse* course_at(int level) {
    for (size_t c = 0; c < sizeof(SKILL_COURSES) / sizeof(SKILL_COURSES[0]); c++)
        if (SKILL_COURSES[c].level == level) return &SKILL_COURSES[c];
    return NULL;
}

/** Out of course order (course step 0), obstacle row r's placement at (lx, ly) clicked from (x, y): 1 when it moved the agent. */
static int obstacle_moves_from(int r, int lx, int ly, int x, int y) {
    W->skill->other->agents[0].course_step = 0;
    world_agent_place(W, 0, (uint32_t)x, (uint32_t)y, 0);
    tick();
    WorldLoc l = {.src = WORLD_NONE32};
    for (uint32_t i = 0; i < SKILL_NODE_COUNT && l.src == WORLD_NONE32; i++)
        if (SKILL_NODES[i].row == r && static_loc(SKILL_NODES[i].placement).tile == osrs_world_pack_tile((uint32_t)lx, (uint32_t)ly, 0))
            l = static_loc(SKILL_NODES[i].placement);
    act[WHEAD_PRIMARY] = loc_class(l, W->skill->other->ix->def_obstacle_op[l.def]);
    tick();
    UNTIL(AG->p.x != x || AG->p.y != y || AG->plane, 15);
    return AG->p.x != x || AG->p.y != y || AG->plane;
}

/** The level-1 course from beside its first obstacle; the Gnome course's second net and pipe out of course order from each side (lostcity
    obstical_net3 from the south only, the pipe from the south only; the wiki gives both nets one id set); the Barbarian Outpost course
    (level 35) at Agility 99, where no lostcity roll fails, from the tile north-east of the rope swing (wiki: eight obstacles, 46.3 Agility
    and 41.3 Strength on the lap). */
static int agility(void) {
    const SkillCourse* gnome = course_at(1);
    WorldLoc first = obstacle_loc(gnome->row_first);
    if (first.src == WORLD_NONE32 || !place_by_loc(first, 4)) return 0;
    int ok = agility_lap("agility", gnome);
    int net_s = obstacle_moves_from(gnome->row_first + 5, 2483, 3426, 2483, 3425), net_n = obstacle_moves_from(gnome->row_first + 5, 2483, 3426, 2483, 3427);
    int pipe_s = obstacle_moves_from(gnome->row_first + 6, 2487, 3431, 2487, 3430), pipe_n = obstacle_moves_from(gnome->row_first + 6, 2487, 3431, 2487, 3432);
    int sides = net_s && !net_n && pipe_s && !pipe_n;
    report("agility gnome sides", sides, "second net from the south %d, north %d; pipe from the south %d, north %d", net_s, net_n, pipe_s, pipe_n);
    ok &= sides;
    AG->p.base[OSRS_SKILL_AGILITY] = AG->p.current[OSRS_SKILL_AGILITY] = 99;
    AG->p.xp_tenths[OSRS_SKILL_AGILITY] = 130344310;
    world_agent_place(W, 0, 2552, 3555, 0);
    tick();
    return agility_lap("agility barbarian outpost", course_at(35)) && ok;
}

/** Places the agent on the side obstacle row r starts from (SkillObstacle.side), beside the loc's middle; any side: beside it. */
static void place_for_obstacle(WorldLoc l, int r) {
    const SkillObstacle* ob = &SKILL_OBSTACLE[SKILL_ROWS[r].aux];
    const OsrsWorldLocDef* d = &W->s->loc_defs[l.def];
    int swap = l.shape_angle & 1, sx = swap ? d->size_y : d->size_x, sy = swap ? d->size_x : d->size_y;
    int x = (int)osrs_world_tile_x(l.tile), y = (int)osrs_world_tile_y(l.tile), plane = (int)osrs_world_tile_plane(l.tile);
    if (ob->side == SKILL_SIDE_NORTH) place_at(x + sx / 2, y + sy, plane);
    else if (ob->side == SKILL_SIDE_SOUTH || ob->side == SKILL_SIDE_AT_SOUTH) place_at(x + sx / 2, y - 1, plane);
    else if (ob->side == SKILL_SIDE_EAST) place_at(x + sx, y + sy / 2, plane);
    else if (ob->side == SKILL_SIDE_WEST) place_at(x - 1, y + sy / 2, plane);
    else place_by_loc(l, 3);
}

static int is_dispenser(uint32_t i, uint16_t def) {
    (void)i;
    return def == W->skill->other->ix->dispenser_def;
}

static uint32_t tickets(void) { return held(WSO_AGILITY_TICKET_OBJ); }

static int dispenser(void) {
    const WsoIndex* ox = W->skill->other->ix;
    const SkillCourse* course = &SKILL_COURSES[ox->wildy_course];
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 99);
    WorldLoc disp = nearest_loc(3005, 3936, 0, is_dispenser);
    CHECK(disp.src != WORLD_NONE32 && place_by_loc(disp, 2), "stood by the Agility dispenser");
    AG->p.run_energy = 0;
    tick();
    act[WHEAD_PRIMARY] = loc_class(disp, 1);
    tick();
    ticks(2);
    int fresh_tag = AG->p.run_energy == OSRS_RUN_ENERGY_FULL && !tickets();
    CHECK(fresh_tag, "Tag before a lap: run energy %d, tickets %u", AG->p.run_energy, tickets());
    uint32_t xp0 = xp(OSRS_SKILL_AGILITY), fails = 0;
    int done = 1;
    for (int r = course->row_first; r < course->row_first + course->row_count && done; r++) {
        int passed = 0;
        for (int k = 0; k < 6 && !passed; k++) {
            WorldLoc l = obstacle_loc(r);
            if (k || r == course->row_first) place_for_obstacle(l, r), tick();
            uint32_t before = xp(OSRS_SKILL_AGILITY);
            act[WHEAD_PRIMARY] = loc_class(l, ox->def_obstacle_op[l.def]);
            tick();
            UNTIL(AG->delay_state != WORLD_DELAY_ACTIVE && AG->route_i >= AG->route_n && AG->ix.kind == WORLD_TARGET_NONE, 40);
            passed = xp(OSRS_SKILL_AGILITY) != before;
            fails += !passed;
        }
        done &= passed;
    }
    CHECK(done && xp(OSRS_SKILL_AGILITY) - xp0 >= course->bonus_xp_tenths, "Wilderness course lap: +%.1f xp, %u failed tries", (xp(OSRS_SKILL_AGILITY) - xp0) / 10.0, fails);
    place_by_loc(disp, 2);
    tick();
    act[WHEAD_PRIMARY] = loc_class(disp, 1);
    tick();
    ticks(2);
    int one = tickets() == 1;
    act[WHEAD_PRIMARY] = loc_class(disp, 1);
    tick();
    ticks(2);
    one &= tickets() == 1;
    CHECK(one, "Tag after the lap: %u tickets, a second Tag none", tickets());
    xp0 = xp(OSRS_SKILL_AGILITY);
    act[WHEAD_PRIMARY] = loc_class(disp, 3);
    tick();
    ticks(2);
    int redeemed = !tickets() && xp(OSRS_SKILL_AGILITY) - xp0 == 2000;
    CHECK(redeemed, "Redeem one ticket: +%.1f xp", (xp(OSRS_SKILL_AGILITY) - xp0) / 10.0);
    act[WHEAD_PRIMARY] = loc_class(disp, 3);
    tick();
    int m = AG->message;
    for (int k = 0; k < 3 && !m; k++) tick(), m = AG->message;
    CHECK(m == WORLD_MSG_CANT_NOW, "Redeem with no ticket refused (message %d)", m);
    report("agility dispenser", fresh_tag && done && one && redeemed && m == WORLD_MSG_CANT_NOW,
           "Tag fills run energy; a Wilderness course lap (%u failed tries) then Tag: 1 ticket, once; Redeem: +200 xp; none: refused", fails);
    return redeemed;
}

/* ---- farming ---- */

static int is_allotment(uint32_t i, uint16_t def) {
    (void)i;
    return W->skill->other->ix->farm->def_type[def] == SKILL_PATCH_ALLOTMENT;
}

static const WfmPatch* patch_state(WorldLoc l) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .shape_angle = l.shape_angle};
    WfmWorld* f = W->skill->other->farm;
    return wfm_touch(W, f, 0, wfm_patch_of(W, f->ix, &t));
}

static int farming(void) {
    uint16_t seed = obj_named("potato_seed"), potato = obj_named("potato"), weeds = obj_named("weeds");
    WorldLoc patch = nearest_loc(3055, 3307, 0, is_allotment);
    if (patch.src == WORLD_NONE32) return 0;
    make_room(12);
    give(SKILL_FARM_RAKE, 1), give(SKILL_FARM_DIBBER, 1), give(SKILL_FARM_SPADE, 1), give(seed, 3);
    if (!place_by_loc(patch, 3)) return 0;
    loc_debug("allotment", patch);
    uint32_t xp0 = xp(OSRS_SKILL_FARMING), t0 = W->tick;
    int c = loc_class(patch, 1);
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(patch_state(patch)->weeds == 0, 200);
    uint32_t rake = xp(OSRS_SKILL_FARMING) - xp0;
    printf("  raked %u weeds in %u ticks: farming xp +%.1f\n", held(weeds), W->tick - t0, rake / 10.0);
    int r = wfm_plant_row(SKILL_PATCH_ALLOTMENT, seed);
    t0 = W->tick;
    int used = use_on_loc(seed, patch);
    UNTIL(patch_state(patch)->state == WFM_GROWING, 10);
    uint32_t plant = xp(OSRS_SKILL_FARMING) - xp0 - rake;
    const SkillCrop* crop = &SKILL_CROP[SKILL_ROWS[r].aux];
    printf("  planted after %u ticks: seeds %u, farming xp +%.1f; %u stages of %u minutes\n", W->tick - t0, held(seed), plant / 10.0, crop->stages, crop->cycle_minutes);
    const WfmIndex* fx = W->skill->other->ix->farm;
    WorldTarget pt_t = {.tile = patch.tile, .type = patch.def, .kind = WORLD_TARGET_LOC, .shape_angle = patch.shape_angle};
    uint32_t pidx = wfm_patch_of(W, fx, &pt_t);
    const WfmPay* pay = NULL;
    for (uint32_t i = 0; i < fx->pay_n && !pay; i++)
        if (fx->pays[i].patch == pidx) pay = &fx->pays[i];
    int paid = 0;
    if (pay) {
        give(crop->pay_obj, crop->pay_qty);
        act[WHEAD_PRIMARY] = npc_class(pay->spawn, pay->slot);
        tick();
        UNTIL(patch_state(patch)->flags & WFM_F_PROTECTED, 30);
        paid = (patch_state(patch)->flags & WFM_F_PROTECTED) && !held(crop->pay_obj);
        printf("  paid the gardener (npc %u, op %u) %u x %s: protected %d\n", W->s->npc_spawns[pay->spawn].npc, pay->slot, crop->pay_qty,
               osrs_obj_gameval_name(crop->pay_obj), paid);
    }
    t0 = W->tick;
    UNTIL(patch_state(patch)->state != WFM_GROWING, (int)(crop->stages + 1) * (int)crop->cycle_minutes * 100 + 3300);
    const WfmPatch* pt = patch_state(patch);
    printf("  patch state %u after %u ticks (stage %u)\n", pt->state, W->tick - t0, pt->stage);
    place_by_loc(patch, 3);
    uint32_t pre = xp(OSRS_SKILL_FARMING);
    c = loc_class(patch, 1);
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(patch_state(patch)->state == WFM_WEEDS, 60);
    uint32_t n = held(potato), harvest = xp(OSRS_SKILL_FARMING) - pre;
    printf("  harvested %u potatoes: farming xp +%.1f\n", n, harvest / 10.0);
    report("farming", paid && c && used && rake == 3 * WFM_RAKE_XP_TENTHS && plant == SKILL_ROWS[r].xp_tenths && n >= 3 && harvest == n * crop->harvest_xp_tenths,
           "Falador allotment: rake 3 weeds (op 1), 3 potato seeds used on it with a dibber (+%.1f), the gardener paid (NPC Pay op), grown, harvested %u potatoes with a spade (+%.1f each)",
           plant / 10.0, n, crop->harvest_xp_tenths / 10.0);
    return n > 0;
}

/* ---- hunter ---- */

static int hunter(void) {
    const WhtIndex* hx = W->skill->other->ix->hunt;
    int k = -1, row = -1;
    for (int r = 0; r < SKILL_ROW_COUNT && row < 0; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_TRAP && SKILL_ROWS[r].level == 1 && W->skill->other->ix->row_on[r]) row = r, k = wht_trap_kind(SKILL_HUNT[SKILL_ROWS[r].aux].trap_obj);
    if (k < 0 || !hx->creature_n[k]) return 0;
    uint32_t best = WORLD_NONE32;
    for (uint32_t c = 0; c < hx->creature_n[k] && best == WORLD_NONE32; c++)
        if (hx->creatures[k][c].row == row) best = hx->creatures[k][c].spawn;
    uint32_t st = W->s->npc_spawns[best].tile;
    uint16_t snare = SKILL_TRAPS[k].obj;
    give(snare, 1);
    place_at((int)osrs_world_tile_x(st) + 2, (int)osrs_world_tile_y(st), (int)osrs_world_tile_plane(st));
    uint32_t xp0 = xp(OSRS_SKILL_HUNTER), t0 = W->tick, tile = osrs_world_pack_tile((uint32_t)AG->p.x, (uint32_t)AG->p.y, AG->plane);
    int c = inv_class(snare, 1);
    act[WHEAD_INV] = c;
    tick();
    UNTIL(!held(snare), 10);
    WhtWorld* h = W->skill->other->hunt;
    printf("  snare laid %d at %u,%u after %u ticks (creature spawn %u at %u,%u), agent stepped to %d,%d\n", wht_find(h, tile) >= 0, osrs_world_tile_x(tile),
           osrs_world_tile_y(tile), W->tick - t0, best, osrs_world_tile_x(st), osrs_world_tile_y(st), AG->p.x, AG->p.y);
    int caught = 0, relaid = 0;
    for (int t = 0; t < 600 && !caught; t++) {
        int i = wht_find(h, tile);
        if (i >= 0 && h->traps[i].state == WHT_CAUGHT) {
            caught = 1;
            break;
        }
        if (i >= 0 && h->traps[i].state == WHT_FAILED) {
            act[WHEAD_PRIMARY] = loc_class((WorldLoc){h->traps[i].src, tile, hx->def[k][WHT_LOC_FAILED], WHT_SHAPE_ANGLE}, 1);
            tick();
            UNTIL(held(snare), 10);
            continue;
        }
        if (i < 0 && !held(snare)) {
            act[WHEAD_PRIMARY] = obj_take_class(snare);
            tick();
            UNTIL(held(snare), 20);
            continue;
        }
        if (i < 0) {
            tile = osrs_world_pack_tile((uint32_t)AG->p.x, (uint32_t)AG->p.y, AG->plane);
            act[WHEAD_INV] = inv_class(snare, 1);
            relaid++;
            tick();
            UNTIL(!held(snare), 10);
            continue;
        }
        tick();
    }
    printf("  caught %d at tick %u (%u ticks, %d relays)\n", caught, W->tick, W->tick - t0, relaid);
    if (!caught) {
        report("hunter", 0, "no catch in 600 ticks");
        return 0;
    }
    WorldLoc trap = {h->traps[wht_find(h, tile)].src, tile, hx->def[k][WHT_LOC_CAUGHT], WHT_SHAPE_ANGLE};
    loc_debug("caught trap", trap);
    c = loc_class(trap, 1);
    uint32_t free0 = osrs_obj_inv_free_slots(&AG->inv);
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(xp(OSRS_SKILL_HUNTER) != xp0, 10);
    printf("  checked: hunter xp +%.1f, snare back %u, %u slots filled\n", (xp(OSRS_SKILL_HUNTER) - xp0) / 10.0, held(snare), free0 - osrs_obj_inv_free_slots(&AG->inv));
    report("hunter", c && xp(OSRS_SKILL_HUNTER) - xp0 == SKILL_ROWS[row].xp_tenths && held(snare) == 1,
           "bird snare laid by the level-1 birds (INV iop 1), the bird caught, Check op: +%.1f xp, loot, snare back", SKILL_ROWS[row].xp_tenths / 10.0);
    return 1;
}

/* ---- magic (non-combat) ---- */

/** Lvl-1 Enchant on a sapphire ring through the SPELL head and the INV Use class of the ring (seeded Magic 7 and the runes). */
static int magic(void) {
    uint16_t ring = obj_named("sapphire_ring"), recoil = obj_named("ring_of_recoil"), cosmic = obj_named("cosmicrune"), water = obj_named("waterrune");
    int home = -1, k = -1;
    for (int b = 0; b < WOBS_SPELLS; b++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][b];
        if (r == SKILL_NONE16) continue;
        if (SKILL_ROWS[r].level == 7 && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_ITEM) k = b;
        if (SKILL_ROWS[r].level == 0) home = b;
    }
    tick();
    printf("  fresh account: Magic %d, castable book classes:", AG->p.current[OSRS_SKILL_MAGIC]);
    for (int b = 0; b < WOBS_SPELLS; b++)
        if (mask()[WMASK_SPELL + 1 + b]) printf(" %d", b);
    printf(" (home teleport class %d allowed %d)\n", home, home >= 0 && mask()[WMASK_SPELL + 1 + home]);
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 7);
    give(ring, 1), give(cosmic, 1), give(water, 1);
    tick();
    uint32_t xp0 = xp(OSRS_SKILL_MAGIC), cos0 = held(cosmic), t0 = W->tick;
    int allowed = k >= 0 && mask()[WMASK_SPELL + 1 + k];
    if (!allowed) {
        report("magic", 0, "Lvl-1 Enchant class %d not castable", k);
        return 0;
    }
    act[WHEAD_SPELL] = k + 1;
    tick();
    int s = inv_slot(ring), on = s >= 0 && mask()[WMASK_INV + WACT_INV_USE + s];
    act[WHEAD_INV] = on ? WACT_INV_USE + s : 0;
    tick();
    UNTIL(held(recoil), 10);
    printf("  Lvl-1 Enchant after %u ticks: recoil %u, cosmic %u -> %u, magic xp +%.1f, anim %u\n", W->tick - t0, held(recoil), cos0, held(cosmic),
           (xp(OSRS_SKILL_MAGIC) - xp0) / 10.0, anim_since(t0));
    report("magic", on && held(recoil) == 1 && !held(ring) && held(cosmic) == cos0 - 1 && xp(OSRS_SKILL_MAGIC) - xp0 == SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].xp_tenths,
           "Magic 7 seeded: Lvl-1 Enchant (SPELL head) on a sapphire ring (INV Use): ring of recoil, runes used, +%.1f xp",
           SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].xp_tenths / 10.0);
    return on;
}

/* ---- ranged and binding spells (combat through the heads) ---- */

/** Count of obj on the ground owned by the agent (fired ammo). */
static uint32_t dropped(uint16_t obj) {
    uint32_t n = 0;
    for (uint32_t k = 0; k < W->obj_used; k++)
        if (W->objs[k].obj == obj && W->objs[k].owner == 0 && W->objs[k].spawn == WORLD_NONE16) n += W->objs[k].count;
    return n;
}

static void combat_tab(void) {
    WenvVec v = heads_solo();
    uint64_t before = world_hash(W);
    WorldViewCombatTab tab = world_view_combat_tab(AG);
    CHECK(world_hash(W) == before, "reading combat options leaves the world unchanged");
    CHECK(tab.count == 3 && !strcmp(tab.buttons[0]->label, "Punch") && !strcmp(tab.buttons[0]->icon, "combaticons_14") &&
          !strcmp(tab.buttons[1]->label, "Kick") && !strcmp(tab.buttons[1]->icon, "combaticons_15") &&
          !strcmp(tab.buttons[2]->label, "Block") && !strcmp(tab.buttons[2]->icon, "combaticons_16"),
          "unarmed combat shows fist, foot and block in order");
    CHECK(!tab.special && !mask()[WMASK_SIDE + WACT_SIDE_SPECIAL], "no special bar or special action unarmed");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_STYLE + 2] && mask()[WMASK_SIDE + WACT_SIDE_STYLE + 3], "Block uses slot 3, not slot 2");
    act[WHEAD_SIDE] = WACT_SIDE_STYLE + 3;
    tick();
    tab = world_view_combat_tab(AG);
    CHECK(tab.selected == 2 && world_style(AG).stance == FIGHT_STYLE_DEFENSIVE, "Block highlights the third visible button");
    CHECK(equip(obj_named("bronze_axe")), "wield the starter axe");
    tab = world_view_combat_tab(AG);
    CHECK(tab.count == 4 && !tab.special && !strcmp(tab.buttons[1]->label, "Hack") && !strcmp(tab.buttons[2]->label, "Smash") &&
          strcmp(tab.buttons[1]->icon, tab.buttons[2]->icon), "two aggressive axe styles have distinct buttons and no special");
    wenv_free(&v);
}

static int chicken_alive(uint32_t spawn) {
    uint16_t def = W->combat.npc[spawn].def;
    return def != WORLD_NONE16 && W->npcs[spawn].mode == WORLD_NPC_WANDER && !strcmp(OSRS_NPC_DEF_NAMES[def][0], "Chicken");
}

/** The fresh account's shortbow and 25 bronze arrows through the EQUIP head, two chickens killed through their Attack class from range
    (accurate, then longrange through the SIDE head), ammo spent and dropped, Ranged (and Defence on longrange) xp; an oak shortbow refused
    at Ranged 1; no ammo refused with TOOL_REQUIRED. */
static int ranged(void) {
    uint16_t bow = obj_named("shortbow"), arrow = obj_named("bronze_arrow"), oak = obj_named("oak_shortbow");
    int b = inv_slot(bow), q = inv_slot(arrow);
    uint32_t kit = held(arrow);
    printf("  kit: shortbow slot %d, %u bronze arrows slot %d, Ranged %d\n", b, kit, q, AG->p.current[OSRS_SKILL_RANGED]);
    act[WHEAD_EQUIP] = b >= 0 && mask()[WMASK_EQUIP + 1 + b] ? 1 + b : 0;
    tick();
    q = inv_slot(arrow);
    act[WHEAD_EQUIP] = q >= 0 && mask()[WMASK_EQUIP + 1 + q] ? 1 + q : 0;
    tick();
    int wielded = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == bow && AG->worn.obj[OSRS_WEARPOS_QUIVER] == arrow && AG->worn.count[OSRS_WEARPOS_QUIVER] == kit;
    give(oak, 1);
    tick();
    int o = inv_slot(oak);
    if (mask()[WMASK_EQUIP + 1 + o]) act[WHEAD_EQUIP] = 1 + o;
    tick();
    int refused = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == bow && held(oak) == 1;
    take_all(oak);
    report("ranged wield", wielded && refused, "shortbow and %u bronze arrows wielded through the EQUIP head; an oak shortbow (Ranged 5) refused at Ranged 1", kit);

    uint32_t xr = xp(OSRS_SKILL_RANGED), xd = xp(OSRS_SKILL_DEFENCE), xh = xp(OSRS_SKILL_HITPOINTS), t0 = W->tick;
    uint32_t c1 = nearest_npc_named(3230, 3298, "Chicken", NULL);
    place_at(W->npcs[c1].x - 4, W->npcs[c1].y, 0);
    int k1 = kill_npc(c1, 200);
    uint32_t hp = OSRS_NPC_DEFS[W->combat.npc[c1].def].hp, left = AG->worn.count[OSRS_WEARPOS_QUIVER];
    int shots1 = shots, far1 = far_shots;
    UNTIL(0, 4);
    uint32_t ground = dropped(arrow);
    printf("  chicken 1 (spawn %u, %u hp) killed %d after %u ticks: %d shots (%d from range), quiver %u -> %u, %u on the ground, xp ranged +%.1f "
           "defence +%.1f hp +%.1f\n", c1, hp, k1, W->tick - t0, shots1, far1, kit, left, ground, (xp(OSRS_SKILL_RANGED) - xr) / 10.0,
           (xp(OSRS_SKILL_DEFENCE) - xd) / 10.0, (xp(OSRS_SKILL_HITPOINTS) - xh) / 10.0);
    int accurate = k1 && far1 > 0 && left == kit - (uint32_t)shots1 && ground <= (uint32_t)shots1 && xp(OSRS_SKILL_RANGED) - xr == 40 * hp &&
                   xp(OSRS_SKILL_DEFENCE) == xd && xp(OSRS_SKILL_HITPOINTS) - xh == 133 * hp / 10;
    report("ranged", accurate, "chicken killed from range with the shortbow (accurate): %d shots, %d arrows spent, %u dropped under it, +%.1f Ranged xp "
           "(4 per damage)", shots1, kit - left, ground, 4.0 * hp);

    int lr = mask()[WMASK_SIDE + WACT_SIDE_STYLE + 3];
    act[WHEAD_SIDE] = lr ? WACT_SIDE_STYLE + 3 : 0;
    tick();
    WorldViewCombatTab tab = world_view_combat_tab(AG);
    CHECK(tab.count == 3 && tab.selected == 2 && !strcmp(tab.buttons[2]->label, "Longrange") && !tab.special, "shortbow Longrange, no special bar");
    xr = xp(OSRS_SKILL_RANGED), xd = xp(OSRS_SKILL_DEFENCE);
    AG->worn.count[OSRS_WEARPOS_QUIVER] += kit;
    uint32_t c2 = nearest_npc_named(AG->p.x, AG->p.y, "", chicken_alive);
    shots = far_shots = 0;
    int k2 = kill_npc(c2, 200);
    printf("  longrange %d (stance %d): chicken 2 (spawn %u) killed %d, %d shots (%d from range), xp ranged +%.1f defence +%.1f\n", lr,
           world_stance_slot(AG), c2, k2, shots, far_shots, (xp(OSRS_SKILL_RANGED) - xr) / 10.0, (xp(OSRS_SKILL_DEFENCE) - xd) / 10.0);
    report("ranged longrange", lr && k2 && xp(OSRS_SKILL_RANGED) - xr == 20 * hp && xp(OSRS_SKILL_DEFENCE) - xd == 20 * hp,
           "longrange (SIDE stance 3): chicken killed, xp split 2 Ranged and 2 Defence per damage");

    AG->worn.obj[OSRS_WEARPOS_QUIVER] = OSRS_OBJ_NONE, AG->worn.count[OSRS_WEARPOS_QUIVER] = 0;
    UNTIL(0, 6);
    uint32_t c3 = nearest_npc_named(AG->p.x, AG->p.y, "", chicken_alive);
    uint8_t c3_op = OSRS_NPC_DEFS[W->combat.npc[c3].def].attack_op;
    int masked_empty = npc_class(c3, c3_op) == 0;
    int msg_empty = 0;
    {
        WorldInput direct = {.click = WORLD_CLICK_NPC, .handle = c3, .op = c3_op};
        for (int k = 0; k < 10 && msg_empty != WORLD_MSG_TOOL_REQUIRED; k++) {
            world_step(W, E->scratch[0], &direct);
            direct = (WorldInput){0};
            if (AG->message == WORLD_MSG_TOOL_REQUIRED) msg_empty = AG->message;
        }
        wobs_index(W, E->obs);
        wobs_invalidate(E->obs, 0);
        tick();
    }
    int empty = masked_empty && msg_empty == WORLD_MSG_TOOL_REQUIRED && AG->ix.kind == WORLD_TARGET_NONE;
    report("ranged no ammo", empty, "Attack with an empty quiver: masked, no shot, the interaction ends, TOOL_REQUIRED (OpenRune \"There is no ammo left in your quiver.\")");
    return accurate;
}

/** Bind through the SPELL head on a cow (seeded Magic 20 and runes): the cow cannot step for the 8 freeze ticks after the spell lands
    (it would walk to the agent to retaliate), a recast while held or immune is refused with nothing spent, Magic xp 31 on a hit. */
static int bind(void) {
    uint16_t nature = obj_named("naturerune"), earth = obj_named("earthrune"), water = obj_named("waterrune");
    int k = -1;
    for (int c = 0; c < WOBS_SPELLS; c++)
        if (SKILL_BOOKS[SKILL_BOOK_STANDARD][c] != SKILL_NONE16 && SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][c]].aux].freeze == 8) k = c;
    osrs_obj_worn_take_off(&AG->inv, &AG->worn, OSRS_WEARPOS_RIGHT_HAND, -1);
    AG->c.auto_retaliate = 0;
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 60);
    give(nature, 20), give(earth, 30), give(water, 30);
    uint32_t cow = nearest_npc_named(3256, 3266, "Cow", NULL);
    place_at(W->npcs[cow].x - 5, W->npcs[cow].y, 0);
    int cast = 0, frozen_still = 1, refused = 0;
    uint32_t xp0 = 0, xp1 = 0, nat0 = 0, nat1 = 0, land = 0;
    for (int t = 0; t < 60 && !land; t++) {
        if (k >= 0 && AG->action_delay <= W->tick && mask()[WMASK_SPELL + 1 + k]) {
            act[WHEAD_SPELL] = k + 1;
            tick();
            xp0 = xp(OSRS_SKILL_MAGIC), nat0 = held(nature);
            act[WHEAD_PRIMARY] = npc_class(cow, 1);
            cast += act[WHEAD_PRIMARY] != 0;
            tick();
            xp1 = xp(OSRS_SKILL_MAGIC), nat1 = held(nature);
        } else {
            tick();
        }
        if (W->combat.npc[cow].frozen_until > W->tick) land = W->tick;
    }
    int x = W->npcs[cow].x, y = W->npcs[cow].y;
    if (land) {
        act[WHEAD_SPELL] = k + 1;
        tick();
        act[WHEAD_PRIMARY] = npc_class(cow, 1);
        tick();
        refused = AG->message == WORLD_MSG_CANT_NOW && held(nature) == nat1;
        while (W->tick < W->combat.npc[cow].frozen_until) {
            frozen_still &= W->npcs[cow].x == x && W->npcs[cow].y == y;
            tick();
        }
    }
    int moved = 0;
    for (int t = 0; t < 6 && !moved; t++) tick(), moved = W->npcs[cow].x != x || W->npcs[cow].y != y;
    printf("  Bind class %d on cow %u: casts %d, landed at %u, held until %u (immune until %u), still %d, moved after %d, recast refused %d, "
           "nature %u -> %u, magic xp +%.1f\n", k, cow, cast, land, W->combat.npc[cow].frozen_until, W->combat.npc[cow].immune_until, frozen_still, moved,
           refused, nat0, held(nature), (xp1 - xp0) / 10.0);
    int works = cast && land && frozen_still && moved && refused && nat0 - nat1 == 2 && xp1 - xp0 == 310;
    report("bind", works, "Bind (SPELL head, then the cow's PRIMARY class): held 8 ticks after it lands, walks after, recast refused (CANT_NOW) with "
           "nothing spent, +31 Magic xp");
    return works;
}

/** Setup: worn objs back to nothing, so later skills start from the kit. */
static void unwear(void) {
    for (int k = 0; k < OSRS_WORN_SLOTS; k++) AG->worn.obj[k] = OSRS_OBJ_NONE, AG->worn.count[k] = 0;
    AG->c.spec_obj = OSRS_OBJ_NONE;
    AG->ix.kind = WORLD_TARGET_NONE;
}

/** Ranged hits the agent rolled on the tick just stepped (one ATTACK event per attack, its hits in the outbound queue). */
static int shot_now(void) {
    for (int e = 0; e < W->combat_event_n; e++)
        if (W->combat_events[e].kind == WORLD_EVENT_ATTACK && W->combat_events[e].src == 0 && W->combat_events[e].swing == WORLD_SWING_RANGED) return 1;
    return 0;
}

/** Ranged specials and enchanted bolts through the heads (seeded Ranged and Hitpoints 99, a full bar): a dark bow and dragon arrows
    equipped through EQUIP loose two arrows per attack on a cow; a Zaryte crossbow with ruby bolts (e): the SIDE special button, then the
    cow's Attack class fires Evoke (75%), whose landed shots cost 10% of the agent's hitpoints (the bolt effect, certain on a landed Evoke). */
static int ranged_specials(void) {
    uint16_t dbow = obj_named("darkbow"), dragon = obj_named("dragon_arrow"), zcb = obj_named("zaryte_xbow"),
             ruby = obj_named("xbows_crossbow_bolts_adamantite_tipped_ruby_enchanted");
    world_skill_set_level(&AG->p, OSRS_SKILL_RANGED, 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_HITPOINTS, 99);
    AG->c.auto_retaliate = 0;
    give(dbow, 1), give(dragon, 50);
    make_room(2);
    int worn = equip(dbow) && equip(dragon);
    uint32_t cow = nearest_npc_named(3256, 3266, "Cow", NULL);
    place_at(W->npcs[cow].x - 4, W->npcs[cow].y, 0);
    act[WHEAD_PRIMARY] = npc_class(cow, OSRS_NPC_DEFS[W->combat.npc[cow].def].attack_op);
    uint32_t q = AG->worn.count[OSRS_WEARPOS_QUIVER];
    int two = 0;
    for (int t = 0; t < 10 && !two; t++) {
        tick();
        two = shot_now() && AG->c.out_n == 2 && AG->worn.count[OSRS_WEARPOS_QUIVER] == q - 2;
    }
    printf("  dark bow worn %d: two arrows in one attack %d, quiver %u -> %u\n", worn, two, q, AG->worn.count[OSRS_WEARPOS_QUIVER]);
    report("dark bow", worn && two, "dark bow and dragon arrows through EQUIP, the cow's Attack class: two arrows and two hits per attack");
    unwear();
    take_all(dragon);

    give(zcb, 1), give(ruby, 40);
    worn = equip(zcb) && equip(ruby);
    int evokes = 0, landed = 0, priced = 1, spent = 1;
    for (int k = 0; k < 16 && landed < 2; k++) {
        cow = nearest_npc_named(3256, 3266, "Cow", NULL);
        place_at(W->npcs[cow].x - 4, W->npcs[cow].y, 0);
        AG->p.special_energy = 100;
        AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
        act[WHEAD_SIDE] = !world_spec_on(AG) && mask()[WMASK_SIDE + WACT_SIDE_SPECIAL] ? WACT_SIDE_SPECIAL : 0;
        tick();
        act[WHEAD_PRIMARY] = npc_class(cow, OSRS_NPC_DEFS[W->combat.npc[cow].def].attack_op);
        uint32_t bolts = AG->worn.count[OSRS_WEARPOS_QUIVER];
        for (int t = 0; t < 10 && AG->p.special_energy == 100; t++) {
            bolts = AG->worn.count[OSRS_WEARPOS_QUIVER];
            tick();
        }
        int evoke = AG->p.special_energy == 25;
        CHECK(!evoke || (world_view_combat_tab(AG).special && !world_spec_clickable(AG)), "Evoke leaves the bar visible below its 75%% cost");
        evokes += evoke;
        spent &= !evoke || AG->worn.count[OSRS_WEARPOS_QUIVER] == bolts - 1;
        landed += evoke && AG->p.current[OSRS_SKILL_HITPOINTS] == 90;
        priced &= !evoke || AG->p.current[OSRS_SKILL_HITPOINTS] == 90 || AG->p.current[OSRS_SKILL_HITPOINTS] == 99;
        act[WHEAD_PRIMARY] = 0;
        UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 30);
    }
    printf("  zaryte crossbow worn %d: %d Evokes, %d landed with the 9 hitpoint ruby price, bolts one each %d\n", worn, evokes, landed, spent);
    int works = worn && evokes >= 2 && landed && priced && spent;
    report("ranged specials", works, "SIDE special then the cow's Attack class with a Zaryte crossbow: Evoke spends 75%% and one ruby bolt (e); "
           "%d of %d landed and cost 10%% of 99 hitpoints (Blood Forfeit, certain on a landed Evoke)", landed, evokes);
    unwear();
    take_all(ruby);
    return works;
}

/** Spawn i is an attackable size-1 NPC on plane 0 in multi-way combat in the Wilderness. */
static int multi_spawn(uint32_t i) {
    const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
    uint16_t def = W->combat.npc[i].def;
    return !osrs_world_tile_plane(sp->tile) && (osrs_world_area(W->s, osrs_world_tile_x(sp->tile), osrs_world_tile_y(sp->tile), 0) & OSRS_WORLD_AREA_WILDERNESS) &&
           def != WORLD_NONE16 && OSRS_NPC_DEFS[def].attack_op && OSRS_NPC_DEFS[def].size == 1 &&
           (osrs_world_area(W->s, osrs_world_tile_x(sp->tile), osrs_world_tile_y(sp->tile), 0) & OSRS_WORLD_AREA_MULTI);
}

/** Chinchompas through EQUIP and an NPC's Attack class (seeded Ranged and Hitpoints 99) in multi-way combat; setup puts a second
    attackable NPC spawned within 6 tiles beside the target and holds both: one throw hits both, one chinchompa spent, none dropped. */
static int chinchompas(void) {
    uint16_t chin = obj_named("chinchompa_captured");
    uint32_t pi = WORLD_NONE32, pj = WORLD_NONE32;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && pj == WORLD_NONE32; i++) {
        if (!multi_spawn(i)) continue;
        int ax = (int)osrs_world_tile_x(W->s->npc_spawns[i].tile), ay = (int)osrs_world_tile_y(W->s->npc_spawns[i].tile);
        for (uint32_t j = 0; j < W->s->npc_spawn_count && pj == WORLD_NONE32; j++)
            if (j != i && multi_spawn(j) &&
                cheb(ax, ay, (int)osrs_world_tile_x(W->s->npc_spawns[j].tile), (int)osrs_world_tile_y(W->s->npc_spawns[j].tile)) <= 6)
                pi = i, pj = j;
    }
    world_skill_set_level(&AG->p, OSRS_SKILL_RANGED, 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_HITPOINTS, 99);
    AG->c.auto_retaliate = 0;
    give(chin, 20);
    int worn = equip(chin);
    const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[pi];
    place_at((int)osrs_world_tile_x(sp->tile) + 4, (int)osrs_world_tile_y(sp->tile), 0);
    WorldNpc* n = &W->npcs[pi];
    int moved = 0;
    for (int k = 0; k < 8 && !moved; k++) {
        int x = n->x + (k % 3) - 1, y = n->y + (k / 3) - 1;
        if ((x == n->x && y == n->y) || !world_step_mask(W, (uint32_t)x, (uint32_t)y, 0) || world_occupied(W, (uint32_t)x, (uint32_t)y, 0) ||
            !(osrs_world_area(W->s, (uint32_t)x, (uint32_t)y, 0) & OSRS_WORLD_AREA_MULTI))
            continue;
        world_npc_move_to(W, &W->npcs[pj], (uint32_t)x, (uint32_t)y, 0);
        moved = 1;
    }
    uint32_t pair[2] = {pi, pj};
    for (int k = 0; k < 2; k++) {
        W->combat.npc[pair[k]].frozen_until = WORLD_NONE32 - 1;
        W->npcs[pair[k]].flags |= WORLD_NPC_FROZEN;
    }
    tick();
    act[WHEAD_PRIMARY] = npc_class(pi, OSRS_NPC_DEFS[W->combat.npc[pi].def].attack_op);
    printf("  multi pair: %s (spawn %u) at %d,%d, %s (spawn %u) moved %d beside it, agent at %d,%d, attack class %d\n", OSRS_NPC_DEF_NAMES[W->combat.npc[pi].def][0],
           pi, n->x, n->y, OSRS_NPC_DEF_NAMES[W->combat.npc[pj].def][0], pj, moved, AG->p.x, AG->p.y, act[WHEAD_PRIMARY]);
    int thrown = 0, on_i = 0, on_j = 0;
    for (int t = 0; t < 15 && !thrown; t++) {
        tick();
        thrown = shot_now();
    }
    for (int h = 0; h < AG->c.out_n; h++) on_i += AG->c.q->out[h].target == pi, on_j += AG->c.q->out[h].target == pj;
    uint32_t left = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == chin ? AG->worn.count[OSRS_WEARPOS_RIGHT_HAND] : 0;
    printf("  chinchompa worn %d: thrown %d, hits on the target %d and its neighbour %d, %u left\n", worn, thrown, on_i, on_j, left);
    int works = worn && moved && thrown && on_i == 1 && on_j == 1 && left == 19 && !dropped(chin);
    report("chinchompas", works, "chinchompas through EQUIP, the Attack class of an NPC in multi-way combat with another a tile away: one throw hits "
           "both, one chinchompa spent, none on the floor");
    unwear();
    return works;
}

/* ---- quests and content gaps ---- */

static int starting_coins(void) {
    uint32_t bank = wb_count(&E->econ.banks[0], WE_OBJ_COINS);
    report("starting coins", bank == 25 && !held(WE_OBJ_COINS), "fresh account: %u coins in the bank, none held (wiki Learning the Ropes Rewards)", bank);
    return bank == 25;
}

static int shear_slot(void) {
    for (int k = 0; k < OA->n_npc; k++) {
        uint32_t i = OA->npc[k].idx;
        if (i < W->s->npc_spawn_count && wso_shear_row(world_npc_type(W, i)) >= 0 && mask()[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS]) return k;
    }
    return -1;
}

static int sheep_shearer(void) {
    static const char* const start[] = {"I'm looking for a quest.", "Yes."};
    uint16_t shears = obj_named("shears"), wool = obj_named("wool"), ball = obj_named("ball_of_wool");
    uint32_t fred = spawn_of(732);
    osrs_obj_inv_clear(&AG->inv);
    place_at(3200, 3266, 0);
    int k0 = shear_slot();
    int refused = k0 < 0 && !held(wool);
    printf("  Shear without shears: masked %d\n", refused);
    int started = talk(fred, 1) && dialog(start, 2);
    CHECK(started && osrs_quest_status(AG->quest, OSRS_QUEST_SHEEPSHEARER) == OSRS_QUEST_IN_PROGRESS && held(shears) == 1, "Fred started Sheep Shearer and gave shears");
    if (!started) return 0;
    place_at(3200, 3266, 0);
    uint32_t sheared = WORLD_NONE32, sheared_at = 0, t0 = W->tick, used = 0;
    uint16_t sheared_type = 0;
    int masked_after = 0, regrew = 0;
    for (int t = 0; t < 4000 && held(wool) < 20; t++) {
        if (AG->ix.kind != WORLD_TARGET_NONE || AG->delay_state == WORLD_DELAY_ACTIVE) {
            tick();
            continue;
        }
        int k = shear_slot();
        if (k < 0) {
            act[WHEAD_PRIMARY] = WACT_WALK + (WOBS_GRID_R + (int)(W->tick % 5) - 2) * WOBS_GRID + WOBS_GRID_R + (int)(W->tick / 5 % 5) - 2;
            if (!mask()[WMASK_PRIMARY + act[WHEAD_PRIMARY]]) act[WHEAD_PRIMARY] = 0;
            tick();
            continue;
        }
        uint32_t i = OA->npc[k].idx, w0 = held(wool);
        uint16_t type = world_npc_type(W, i);
        if (used != 1 && held(wool) >= 1) {
            used = select_item(shears) && (k = shear_slot()) >= 0 && OA->npc[k].idx == i;
            if (used) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS;
            used = used ? 1 : 2;
        } else {
            act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS;
        }
        tick();
        UNTIL(held(wool) > w0 || (AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state != WORLD_DELAY_ACTIVE), 30);
        if (held(wool) > w0 && sheared == WORLD_NONE32) {
            sheared = i, sheared_at = W->npc_revert[i] - SKILL_SHEAR[wso_shear_row(type)].regrow_ticks, sheared_type = world_npc_type(W, i);
            tick();
            for (int j = 0; j < OA->n_npc; j++)
                if (OA->npc[j].idx == i) masked_after = !mask()[WMASK_PRIMARY + WACT_NPC + j * WOBS_OPS] && OA->npc[j].row == wobs_npc_row(sheared_type);
            printf("  first wool after %u ticks: sheep spawn %u type %u -> %u, Shear masked %d, anim %u\n", W->tick - t0, i, type, sheared_type, masked_after, AG->cold->anim);
            UNTIL(world_npc_type(W, i) == W->s->npc_spawns[i].npc, 60);
            regrew = (int)(W->tick - sheared_at);
            printf("  sheep spawn %u regrew after %d ticks\n", i, regrew);
        }
    }
    report("shearing", refused && held(wool) == 20 && masked_after && regrew == 50 && used == 1,
           "Shear without shears refused (TOOL_REQUIRED); 20 wool through the sheep Shear op (one through Use shears): the sheep shows its sheared type (obs row, op masked) and regrows after %d ticks", regrew);
    want_fac = SKILL_FACILITY_SPINNING_WHEEL;
    WorldLoc wheel = nearest_loc(3209, 3213, 1, is_fac);
    if (wheel.src == WORLD_NONE32 || !place_by_loc(wheel, 3)) return 0;
    act[WHEAD_PRIMARY] = loc_any_class(wheel);
    tick();
    make(ball, WE_AMT_ALL);
    UNTIL(held(ball) == 20, 200);
    uint32_t coins0 = held(WE_OBJ_COINS), craft0 = xp(OSRS_SKILL_CRAFTING), qp0 = osrs_quest_points(AG->quest);
    static const char* const handin[] = {"I need to talk to you about shearing these sheep!"};
    int done = talk(fred, 1) && dialog(handin, 1);
    printf("  spun %u balls, hand-in: quest status %d, coins +%u, crafting xp +%.1f, QP %u -> %u\n", held(ball), osrs_quest_status(AG->quest, OSRS_QUEST_SHEEPSHEARER),
           held(WE_OBJ_COINS) - coins0, (xp(OSRS_SKILL_CRAFTING) - craft0) / 10.0, qp0, osrs_quest_points(AG->quest));
    report("Sheep Shearer", done && osrs_quest_status(AG->quest, OSRS_QUEST_SHEEPSHEARER) == OSRS_QUEST_DONE && !held(ball) && held(WE_OBJ_COINS) == coins0 + 60 &&
                                osrs_quest_points(AG->quest) == qp0 + 1,
           "started at Fred, 20 balls spun from shorn wool on the castle wheel, handed in: done, 60 coins, +1 QP");
    return done;
}

static int rune_mysteries(void) {
    static const char* const duke[] = {"Have you any quests for me?", "Yes."};
    static const char* const sed[] = {"Okay, here you are.", "Actually, I'm not interested.", "Yes, certainly."};
    static const char* const aub[] = {"I've been sent here with a package for you.", "No, thank you."};
    static const char* const none[] = {"-"};
    uint32_t duke_i = spawn_of(815), sed_i = spawn_of(5034), aub_i = spawn_of(2886);
    int tp = wso_teleporter(2886);
    make_room(4);
    if (tp < 0) return 0;
    place_at(W->npcs[aub_i].x, W->npcs[aub_i].y, 0);
    int c = npc_class(aub_i, (int)SKILL_ESS_TELEPORTERS[tp].op);
    int refused = !c;
    int ok = talk(duke_i, 1) && dialog(duke, 2);
    ok = ok && talk(sed_i, 1) && dialog(sed, 3);
    ok = ok && talk(aub_i, 1) && dialog(aub, 2);
    ok = ok && talk(sed_i, 1) && dialog(none, 0);
    printf("  Rune Mysteries: teleport refused before %d (class %d), dialogues %d, status %d\n", refused, c, ok, osrs_quest_status(AG->quest, OSRS_QUEST_RUNEMYSTERIES));
    report("Rune Mysteries", refused && ok && osrs_quest_status(AG->quest, OSRS_QUEST_RUNEMYSTERIES) == OSRS_QUEST_DONE && held(obj_named("air_talisman")),
           "Aubury's Teleport refused before; Duke, Sedridor, Aubury, Sedridor through Talk-to and dialogue classes: done, air talisman");
    return ok;
}

static int pull_lever(uint32_t cache, int x, int y) {
    want_altar = osrs_world_def_of_cache_id(W->s, cache);
    WorldLoc l = nearest_loc(x, y, 0, is_altar);
    CHECK(l.src != WORLD_NONE32 && place_by_loc(l, 1), "stood by lever %u", cache);
    tick();
    act[WHEAD_PRIMARY] = loc_class(l, 1);
    tick();
    int m = AG->message;
    for (int k = 0; k < 6; k++) tick(), m = m ? m : AG->message;
    return m;
}

static int mage_arena(void) {
    static const char* const kolodion[] = {"Can I fight here?", "Yes indeedy.", "Ok, let's fight."};
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 60);
    want_altar = osrs_world_def_of_cache_id(W->s, 9706);
    WorldLoc l = nearest_loc(3104, 3956, 0, is_altar);
    CHECK(l.src != WORLD_NONE32 && place_by_loc(l, 1), "stood by lever 9706");
    tick();
    int masked = !loc_class(l, 1);
    WorldInput direct = {.click = WORLD_CLICK_LOC, .tile = l.tile, .type = l.def, .shape_angle = l.shape_angle, .op = 1};
    int m = 0;
    for (int k = 0; k < 7; k++) {
        world_step(W, E->scratch[0], &direct);
        direct = (WorldInput){0};
        if (!m) m = AG->message;
    }
    wobs_index(W, E->obs);
    wobs_invalidate(E->obs, 0);
    tick();
    int refused = masked && m == WORLD_MSG_QUEST_REQUIRED && !near_xy(3105, 3951, 0, 0);
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    int started = talk(spawn_of(MA_NPC_KOLODION), 1) && dialog(kolodion, 3) && near_xy(MA_ARENA_X, MA_ARENA_Y, 0, 0) &&
                  osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_MINIQUEST_MAGEARENA1].progress) == 1;
    pull_lever(9706, 3104, 3956);
    int in = near_xy(3105, 3951, 0, 0);
    pull_lever(9707, 3105, 3952);
    int out = near_xy(3105, 3956, 0, 0);
    printf("  lever masked %d refused %d, started %d (progress %d), in %d, out %d at %d,%d\n", masked, refused, started, (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_MINIQUEST_MAGEARENA1].progress), in, out, AG->p.x, AG->p.y);
    report("Mage Arena start", refused && started && in && out, "enter lever masked and refused before; Kolodion's dialogue: Mage Arena I started; Pull in to 3105,3951 and out to 3105,3956");
    return started;
}

static int essence_mine(void) {
    uint16_t pick = obj_named("bronze_pickaxe"), rune = obj_named("blankrune"), pure = obj_named("blankrune_high");
    uint32_t aub_i = spawn_of(2886);
    int tp = wso_teleporter(2886);
    if (!held(pick)) give(pick, 1);
    make_room(10);
    place_at(W->npcs[aub_i].x, W->npcs[aub_i].y, 0);
    int c = npc_class(aub_i, (int)SKILL_ESS_TELEPORTERS[tp].op);
    act[WHEAD_PRIMARY] = c;
    uint32_t t0 = W->tick;
    tick();
    UNTIL(near_xy(SKILL_ESSENCE_MINE_X, SKILL_ESSENCE_MINE_Y, 0, SKILL_ESSENCE_MINE_RADIUS), 20);
    int in = near_xy(SKILL_ESSENCE_MINE_X, SKILL_ESSENCE_MINE_Y, 0, SKILL_ESSENCE_MINE_RADIUS);
    printf("  Aubury Teleport (op %u): in the mine %d at %d,%d after %u ticks, impact spot %u\n", SKILL_ESS_TELEPORTERS[tp].op, in, AG->p.x, AG->p.y, W->tick - t0,
           AG->cold->spot[0].spot - 1);
    if (!in) {
        report("essence mine", 0, "Aubury's Teleport did not reach the mine");
        return 0;
    }
    want_def = osrs_world_def_of_cache_id(W->s, 34773);
    WorldLoc rock = nearest_loc(AG->p.x, AG->p.y, 0, is_def);
    if (rock.src == WORLD_NONE32 || !place_by_loc(rock, 4)) return 0;
    loc_debug("essence rock", rock);
    uint32_t xp0 = xp(OSRS_SKILL_MINING);
    t0 = W->tick;
    act[WHEAD_PRIMARY] = loc_class(rock, W->skill->ix->def_gather_op[rock.def]);
    tick();
    UNTIL(held(rune) >= 3, 60);
    printf("  3 rune essence after %u ticks (bronze pickaxe), mining xp +%.1f, anim %u\n", W->tick - t0, (xp(OSRS_SKILL_MINING) - xp0) / 10.0, anim_since(t0));
    int mined = held(rune) >= 3 && xp(OSRS_SKILL_MINING) - xp0 == held(rune) * 50 && world_loc_find(W, rock.tile, rock.def, rock.shape_angle).src != WORLD_NONE32;
    act[WHEAD_PRIMARY] = WACT_WALK + WOBS_GRID_R * WOBS_GRID + WOBS_GRID_R + 1;
    if (!mask()[WMASK_PRIMARY + act[WHEAD_PRIMARY]]) act[WHEAD_PRIMARY] = WACT_WALK + (WOBS_GRID_R + 1) * WOBS_GRID + WOBS_GRID_R;
    tick();
    ticks(2);
    world_skill_set_level(&AG->p, OSRS_SKILL_MINING, 30);
    place_by_loc(rock, 4);
    act[WHEAD_PRIMARY] = loc_class(rock, W->skill->ix->def_gather_op[rock.def]);
    tick();
    UNTIL(held(pure), 30);
    printf("  Mining 30 seeded: pure essence %u\n", held(pure));
    WorldLoc portal = {.src = WORLD_NONE32};
    for (int k = 0; k < OA->n_loc; k++)
        if (wso_ess_portal(W->s->loc_def_cache_id[OA->loc[k].def])) portal = (WorldLoc){OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
    if (portal.src == WORLD_NONE32) {
        want_def = 0;
        for (uint32_t d = 0; d < W->s->loc_def_count && portal.src == WORLD_NONE32; d++)
            if (wso_ess_portal(W->s->loc_def_cache_id[d])) want_def = (uint16_t)d, portal = nearest_loc(AG->p.x, AG->p.y, 0, is_def);
        if (portal.src == WORLD_NONE32 || !place_by_loc(portal, 3)) return 0;
    }
    uint32_t exit = SKILL_ESS_TELEPORTERS[tp].exit;
    t0 = W->tick;
    act[WHEAD_PRIMARY] = loc_class(portal, 1);
    tick();
    UNTIL(near_tile(exit, 1), 30);
    printf("  exit portal: at %d,%d,%d after %u ticks (exit %u,%u)\n", AG->p.x, AG->p.y, AG->plane, W->tick - t0, osrs_world_tile_x(exit), osrs_world_tile_y(exit));
    report("essence mine", mined && held(pure) >= 1 && near_tile(exit, 1),
           "Aubury Teleport op after Rune Mysteries, rune essence mined (+5 xp each, the rock never depletes), pure essence at 30 Mining, the portal back to Aubury");
    return 1;
}

static int home_teleport(void) {
    int k = -1;
    for (int b = 0; b < WOBS_SPELLS; b++)
        if (SKILL_BOOKS[SKILL_BOOK_STANDARD][b] != SKILL_NONE16 && SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][b]].aux].type == SKILL_SPELL_HOME) k = b;
    const WsoAgent* oa = &W->skill->other->agents[0];
    const WorldAgent* ha = AG;
    place_at(3164, 3487, 0);
    ticks(10);
    if (k < 0 || !mask()[WMASK_SPELL + 1 + k]) {
        report("home teleport", 0, "Lumbridge Home Teleport class %d not castable", k);
        return 0;
    }
    uint32_t starts = W->tally[0].home_starts, landings = W->tally[0].home_landings;
    act[WHEAD_SPELL] = k + 1;
    tick();
    uint32_t cast = oa->home_cast;
    ticks(4);
    for (int c = WACT_WALK; c < WACT_WALK + WOBS_GRID * WOBS_GRID && !act[WHEAD_PRIMARY]; c++)
        if (c != WACT_WALK + WOBS_GRID_R * WOBS_GRID + WOBS_GRID_R && mask()[WMASK_PRIMARY + c]) act[WHEAD_PRIMARY] = c;
    tick();
    ticks(30);
    int cancelled = ha->home_landed == WORLD_NONE32 && cheb(AG->p.x, AG->p.y, 3221, 3218) > 8;
    printf("  cast at %u, walked at +5: landed %u, at %d,%d\n", cast, ha->home_landed, AG->p.x, AG->p.y);
    UNTIL(mask()[WMASK_SPELL + 1 + k], 20);
    act[WHEAD_SPELL] = k + 1;
    for (int c = WACT_WALK; c < WACT_WALK + WOBS_GRID * WOBS_GRID && !act[WHEAD_PRIMARY]; c++)
        if (c != WACT_WALK + WOBS_GRID_R * WOBS_GRID + WOBS_GRID_R && mask()[WMASK_PRIMARY + c]) act[WHEAD_PRIMARY] = c;
    tick();
    int same_tick = oa->home_cast == W->tick && wso_queued(AG, WSO_S_HOME_STAGE) && !mask()[WMASK_SPELL + 1 + k];
    printf("  cast with a walk click the same tick: cast %d, home stage kept %d, masked %d\n", oa->home_cast == W->tick, wso_queued(AG, WSO_S_HOME_STAGE),
           !mask()[WMASK_SPELL + 1 + k]);
    for (int c = WACT_WALK; c < WACT_WALK + WOBS_GRID * WOBS_GRID && !act[WHEAD_PRIMARY]; c++)
        if (c != WACT_WALK + WOBS_GRID_R * WOBS_GRID + WOBS_GRID_R && mask()[WMASK_PRIMARY + c]) act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(mask()[WMASK_SPELL + 1 + k], 20);
    act[WHEAD_SPELL] = k + 1;
    tick();
    uint32_t giant = nearest_npc_named(3110, 9840, "Hill Giant", NULL);
    place_by_npc(giant);
    UNTIL(AG->c.pvn_last > cast, 30);
    int struck = AG->c.pvn_last > cast, weak_left = AG->queue_n;
    printf("  agent at %d,%d, giant %u at %u,%u mode %u, tick %u\n", AG->p.x, AG->p.y, giant, W->npcs[giant].x, W->npcs[giant].y, W->npcs[giant].mode, W->tick);
    place_at(3164, 3487, 0);
    ticks(30);
    int hit_cancelled = struck && !weak_left && ha->home_landed == WORLD_NONE32 &&
                        W->tally[0].home_starts == starts + 3 && W->tally[0].home_landings == landings;
    printf("  cast, then a hill giant's attack: attacked %d, weak queue left %d, landed %u\n", struck, weak_left, ha->home_landed);
    UNTIL(mask()[WMASK_SPELL + 1 + k], 40);
    act[WHEAD_SPELL] = k + 1;
    tick();
    cast = oa->home_cast;
    int stages = 0;
    const int n_stage = (int)(sizeof(SKILL_HOME_STAGES) / sizeof(SKILL_HOME_STAGES[0]));
    for (int t = 0; t < 40 && ha->home_landed == WORLD_NONE32; t++) {
        for (int s = 0; s < n_stage; s++)
            if (AG->cold->anim_tick == cast + SKILL_HOME_STAGES[s].tick && AG->cold->anim == SKILL_HOME_STAGES[s].seq &&
                (SKILL_HOME_STAGES[s].spot == SKILL_NONE16 || (AG->cold->spot[0].spot == SKILL_HOME_STAGES[s].spot + 1 && AG->cold->spot[0].tick == AG->cold->anim_tick)))
                stages |= 1 << s;
        tick();
    }
    uint32_t landed = ha->home_landed;
    report("Home Teleport telemetry", W->tally[0].home_starts == starts + 4 && W->tally[0].home_landings == landings + 1,
           "three interrupted channels and one successful landing");
    int home = near_xy(3221, 3218, 0, SKILL_HOME_TELEPORT_RADIUS), cooled = !mask()[WMASK_SPELL + 1 + k];
    printf("  cast at %u, landed at %u (+%u) on %d,%d,%d, stages 0x%x, anim after %u, class masked %d\n", cast, landed, landed - cast, AG->p.x, AG->p.y, AG->plane, stages,
           AG->cold->anim, cooled);
    WorldAccount acct = world_account_snapshot(W, 0, &E->econ.banks[0]);
    world_account_login(W, 0, &acct, &E->econ.banks[0]);
    tick();
    int kept = ha->home_landed == landed && !mask()[WMASK_SPELL + 1 + k] && ha->cold->ess_teleporter == wso_teleporter(2886) + 1;
    printf("  after a logout and login: landed %u, class masked %d, essence teleporter %u\n", ha->home_landed, !mask()[WMASK_SPELL + 1 + k], ha->cold->ess_teleporter);
    place_at(3164, 3487, 0);
    UNTIL(mask()[WMASK_SPELL + 1 + k], SKILL_HOME_TELEPORT_COOLDOWN + 10);
    uint32_t back = W->tick;
    printf("  castable again %u ticks after the landing\n", back - landed);
    report("home teleport", cancelled && same_tick && hit_cancelled && kept && landed - cast == SKILL_HOME_TELEPORT_LAND && home && stages == (1 << n_stage) - 1 && cooled &&
                                back - landed >= SKILL_HOME_TELEPORT_COOLDOWN - 1 && back - landed <= SKILL_HOME_TELEPORT_COOLDOWN + 1,
           "SPELL head: a walk click (later or the same tick: the spell runs before the click) and a hill giant's queued hit cancel the cast; a full cast plays %d stage seqs/spotanims, lands 24 ticks after the cast "
           "within 1 of 3221,3218 and is masked for the 3,000 tick cooldown, which a logout and login keep (with the essence mine teleporter)",
           n_stage);
    return home;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    shared_pickpocket();
    combat_tab();
    bone_weapons();
    wintertodt();
    WenvVec v = heads_solo();
    CHECK(AG->p.x == WORLD_ENV_SPAWN_X && AG->p.y == WORLD_ENV_SPAWN_Y && osrs_quest_points(AG->quest) == 1, "fresh account in Lumbridge");
    starting_coins();
    tick();

    printf("ranged\n");
    ranged();
    printf("bind\n");
    bind();
    printf("woodcutting\n");
    woodcutting();
    printf("firemaking\n");
    firemaking();
    printf("shops\n");
    shopping();
    printf("fishing\n");
    fishing(3);
    printf("cooking on a fire\n");
    cooking_on_fire();
    printf("mining\n");
    mining();
    printf("smithing\n");
    smithing();
    printf("fletching\n");
    fletching();
    printf("crafting\n");
    crafting();
    printf("prayer\n");
    prayer();
    printf("pray-at\n");
    pray_at();
    printf("thieving\n");
    thieving();
    printf("magic\n");
    magic();
    printf("herblore\n");
    herblore();
    printf("runecraft\n");
    runecraft();
    printf("agility\n");
    agility();
    printf("agility dispenser\n");
    dispenser();
    printf("hunter\n");
    hunter();
    printf("farming\n");
    farming();
    printf("sheep shearer\n");
    sheep_shearer();
    printf("rune mysteries\n");
    rune_mysteries();
    printf("mage arena\n");
    mage_arena();
    printf("essence mine\n");
    essence_mine();
    printf("home teleport\n");
    home_teleport();
    printf("ranged specials\n");
    ranged_specials();
    printf("chinchompas\n");
    chinchompas();

    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-14s %-5s evidence\n", "skill", "works");
    for (int i = 0; i < n_rows; i++) printf("%-14s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
