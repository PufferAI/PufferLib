/* End-to-end scenario through the osrs_world env's action heads only (every class the mask allows, decoded by wobs_decode, stepped by
   puf_step). Two fresh accounts (Learning the Ropes template) spawn in Lumbridge. Agent 0:
   - trades its bread to agent 1 (request, accept, both confirmation screens)
   - chops 5 logs at the nearest trees, walks to the Grand Exchange, banks them and withdraws them as notes
   - sells them on the GE to agent 1, buys 2 raw shrimps, an egg and grain from its seeded offers through the item search
   - buys an item at the nearest shop
   - starts Cook's Assistant, buys a pot and a bucket at the Lumbridge general store, mills the grain at the Lumbridge mill (door,
     ladders, hopper, lever, flour bin), milks a dairy cow, completes the quest, then cooks the shrimps on the Lumbridge castle range
     (the quest unlocks it) through make-X.
   - starts Sheep Shearer with Fred behind his farm gates and farmhouse door, then climbs the Lumbridge castle staircase and
     starts Rune Mysteries with Duke Horacio on plane 1 (opening the doors on the way through their loc classes).
   - acknowledges the first loss, loots a grave, pays for expired items at Death's Domain, then requests early transfer and uses coffer credit.
   Agent 1 (seeded kit): fletches and strings a shortbow, lights a fire from the inventory and makes an attack potion through the Use
   selection, high alchs the bow, casts Wind Strike on an NPC in Lumbridge and teleports to Varrock through the spellbook head.
   A scripted policy plans walks over the step masks (costly near aggressive spawns that would hunt a level-3 account) and picks the
   reachable walk class nearest the goal. */
#include "ocean/osrs/tests/world_ge_fixture.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_text_generated.h"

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

#define NPC_COOK 4626
#define NPC_FRED 732
#define NPC_DUKE 815
#define GE_X 3165
#define GE_Y 3490
#define SHOP_X 3212
#define SHOP_Y 3247
#define BOX 640
#define FAR_COST 25

static Env* E;
static World* W;
static WorldAgent* AG;
static const WobsAgent* OA;
static int act[2][WHEAD_N];
static int illegal, out_of_clamp;
static double paid[2];

static uint16_t obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("scenario: no obj of that name");
    return OSRS_OBJ_NONE;
}

static const unsigned char* mask_of(int agent) { return E->agents[agent].action_mask; }
static const unsigned char* mask(void) { return mask_of(0); }
static const uint8_t* obs(void) { return E->agents[0].observations; }

/** One tick: both agents' heads (each checked against its mask) through puf_step. */
static void tick(void) {
    for (int a = 0; a < 2; a++)
        for (int h = 0; h < WHEAD_N; h++) {
            if (!mask_of(a)[WMASK_AT[h] + act[a][h]]) {
                illegal++;
                fprintf(stderr, "agent %d head %d class %d is masked\n", a, h, act[a][h]);
                act[a][h] = 0;
            }
            E->agents[a].actions[h] = (float)act[a][h];
        }
    puf_step(E);
    for (int a = 0; a < 2; a++) {
        float r = E->agents[a].rewards[0];
        paid[a] += r;
        out_of_clamp += !(fabsf(r) < 1.0f);
    }
    memset(act, 0, sizeof(act));
}

/** IFACE class c of agent with WeAmount amt (COUNT class amt + 1, -1 for the noop default). */
static void iface_by(int agent, int c, int amt) {
    act[agent][WHEAD_IFACE] = c;
    act[agent][WHEAD_COUNT] = amt + 1;
    tick();
}

static void iface(int c, int amt) { iface_by(0, c, amt); }
static void button(WobsButton b) { iface(WIF_BTN + b, -1); }

static int inv_slot(uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (AG->inv.obj[i] == obj) return i;
    return -1;
}

/** Window slot whose modal record shows obj, -1 when none on this page. */
static int window_slot(uint16_t obj) {
    for (int k = 0; k < WOBS_WIN; k++) {
        const uint8_t* r = obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
        if (r[0] + 256 * r[1] == obj + 1) return k;
    }
    return -1;
}

static int cheb(int ax, int ay, int bx, int by) {
    int dx = abs(ax - bx), dy = abs(ay - by);
    return dx > dy ? dx : dy;
}

/* ---- walk planner: Dial's algorithm from the goal over plane 0 step masks in a BOX x BOX window ---- */

static uint32_t* DIST;
static uint8_t* DANGER;
static uint32_t* BUCKET[FAR_COST + 1];
static uint32_t BN[FAR_COST + 1];
static int BX, BY;

static int in_box(int x, int y) { return x >= BX && y >= BY && x < BX + BOX && y < BY + BOX; }
static uint32_t dist_at(int x, int y) { return in_box(x, y) ? DIST[(x - BX) * BOX + (y - BY)] : UINT32_MAX; }

/** Spawns that would hunt a combat-3 account (wiki Aggressiveness: up to twice their level) make the tiles near them cost FAR_COST. */
static void mark_danger(void) {
    memset(DANGER, 0, (size_t)BOX * BOX);
    int cl = world_combat_level(&AG->p);
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const WorldNpcCombat* c = &W->combat.npc[i];
        if (!(c->flags & WORLD_NPC_HUNTS) || OSRS_NPC_DEFS[c->def].combat_level * 2 < cl) continue;
        uint32_t t = W->s->npc_spawns[i].tile;
        if (osrs_world_tile_plane(t)) continue;
        int r = OSRS_NPC_DEFS[c->def].hunt_range + 4 + W->s->npc_spawns[i].wander;
        for (int x = (int)osrs_world_tile_x(t) - r; x <= (int)osrs_world_tile_x(t) + r; x++)
            for (int y = (int)osrs_world_tile_y(t) - r; y <= (int)osrs_world_tile_y(t) + r; y++)
                if (in_box(x, y)) DANGER[(x - BX) * BOX + (y - BY)] = 1;
    }
}

/* When set, plan() seeds only the tiles that reach this loc by op (engine reach), so a field fence cannot pass for a goal. */
static const WorldTarget* SEED;

static int seed_ok(int x, int y) {
    if (!SEED) return 1;
    WorldAgent probe = *AG;
    probe.p.x = x, probe.p.y = y, probe.plane = 0;
    return world_target_op_reach(W, &probe, SEED);
}

/** Walk cost to any walkable tile within r of the goal from every tile of the window: a neighbour joins when its own step
    mask lets it step onto the tile. */
static void plan(int gx, int gy, int r) {
    BX = (AG->p.x + gx) / 2 - BOX / 2, BY = (AG->p.y + gy) / 2 - BOX / 2;
    mark_danger();
    for (size_t i = 0; i < (size_t)BOX * BOX; i++) DIST[i] = UINT32_MAX;
    memset(BN, 0, sizeof(BN));
    for (int x = gx - r; x <= gx + r; x++)
        for (int y = gy - r; y <= gy + r; y++)
            if (world_step_mask(W, (uint32_t)x, (uint32_t)y, 0) && seed_ok(x, y)) {
                DIST[(x - BX) * BOX + (y - BY)] = 0;
                BUCKET[0][BN[0]++] = (uint32_t)((x - BX) * BOX + (y - BY));
            }
    uint32_t d = 0;
    for (int empty = 0; empty <= FAR_COST; d++) {
        uint32_t* q = BUCKET[d % (FAR_COST + 1)];
        uint32_t n = BN[d % (FAR_COST + 1)];
        BN[d % (FAR_COST + 1)] = 0;
        empty = n ? 0 : empty + 1;
        for (uint32_t k = 0; k < n; k++) {
            uint32_t i = q[k];
            if (DIST[i] != d) continue;
            int x = BX + (int)(i / BOX), y = BY + (int)(i % BOX);
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++) {
                    int sx = x + dx, sy = y + dy;
                    if ((!dx && !dy) || !in_box(sx, sy)) continue;
                    if (!(world_step_mask(W, (uint32_t)sx, (uint32_t)sy, 0) & world_step_bit(-dx, -dy))) continue;
                    uint32_t j = (uint32_t)((sx - BX) * BOX + (sy - BY)), nd = d + (DANGER[j] ? FAR_COST : 1);
                    if (nd >= DIST[j]) continue;
                    DIST[j] = nd;
                    uint32_t b = nd % (FAR_COST + 1);
                    BUCKET[b][BN[b]++] = j;
                }
        }
    }
}

/** The allowed fine or far walk class whose tile is nearest the goal by the planned field, 0 when none improves on here. */
static int best_walk(void) {
    const unsigned char* m = mask() + WMASK_PRIMARY;
    uint32_t best = dist_at(AG->p.x, AG->p.y);
    int pick = 0;
    for (int dx = -WOBS_GRID_R; dx <= WOBS_GRID_R; dx++)
        for (int dy = -WOBS_GRID_R; dy <= WOBS_GRID_R; dy++) {
            int c = WACT_WALK + (dx + WOBS_GRID_R) * WOBS_GRID + dy + WOBS_GRID_R;
            uint32_t d = dist_at(AG->p.x + dx, AG->p.y + dy);
            if (m[c] && d < best) best = d, pick = c;
        }
    for (int k = 0; k < WOBS_FAR; k++) {
        uint32_t d = dist_at(AG->p.x + WORLD_ENV_FAR[k][0], AG->p.y + WORLD_ENV_FAR[k][1]);
        if (m[WACT_FAR + k] && d < best) best = d, pick = WACT_FAR + k;
    }
    return pick;
}

/** Walks to within r of (gx, gy) on plane 0, run on while there is energy. */
static int go(int gx, int gy, int r, const char* what) {
    if (AG->modal != WORLD_MODAL_NONE && mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]) {
        act[0][WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
        tick();
    }
    plan(gx, gy, r);
    uint32_t t0 = W->tick;
    while (cheb(AG->p.x, AG->p.y, gx, gy) > r) {
        if (W->tick - t0 > 3000) {
            printf("  %s: stuck at %d,%d\n", what, AG->p.x, AG->p.y);
            return 0;
        }
        if (AG->move_speed != WORLD_MOVE_RUN && osrs_run_energy_percent(AG->p.run_energy) > 20) act[0][WHEAD_SIDE] = WACT_SIDE_RUN;
        if (AG->route_i == AG->route_n) {
            act[0][WHEAD_PRIMARY] = best_walk();
            if (!act[0][WHEAD_PRIMARY]) {
                printf("  %s: no walk class improves at %d,%d (dist %u)\n", what, AG->p.x, AG->p.y, dist_at(AG->p.x, AG->p.y));
                return 0;
            }
        }
        tick();
    }
    printf("  %s: at %d,%d tick %u (%u ticks, hp %d)\n", what, AG->p.x, AG->p.y, W->tick, W->tick - t0, AG->p.current[OSRS_SKILL_HITPOINTS]);
    return 1;
}

/* ---- targets through the entity slots of the last obs ---- */

static int npc_class(uint32_t spawn, uint8_t op) {
    for (int k = 0; k < OA->n_npc; k++)
        if (OA->npc[k].idx == spawn) {
            int c = WACT_NPC + k * WOBS_OPS + op - 1;
            return mask()[WMASK_PRIMARY + c] ? c : 0;
        }
    return 0;
}

static uint32_t nearest_npc(int x, int y, uint8_t role, uint16_t npc_id, uint8_t* op) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
        if (osrs_world_tile_plane(sp->tile)) continue;
        int d = cheb((int)osrs_world_tile_x(sp->tile), (int)osrs_world_tile_y(sp->tile), x, y);
        if (d >= best_d) continue;
        if (npc_id) {
            if (sp->npc == npc_id) best = i, best_d = d, *op = 1;
            continue;
        }
        for (uint8_t k = 1; k <= 5; k++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, sp->npc, k);
            if (b && b->role == role) best = i, best_d = d, *op = k;
        }
    }
    return best;
}

/** Walks next to npc spawn i and clicks op until modal opens. */
static int open_npc(uint32_t i, uint8_t op, WorldModal modal, const char* what) {
    for (int attempt = 0; attempt < 4; attempt++) {
        if (!go(W->npcs[i].x, W->npcs[i].y, 3, what)) return 0;
        int c = npc_class(i, op);
        if (!c) {
            printf("  %s: npc %u not in an allowed slot\n", what, i);
            return 0;
        }
        act[0][WHEAD_PRIMARY] = c;
        tick();
        for (int t = 0; t < 30 && AG->modal != modal; t++) tick();
        if (AG->modal == modal) return 1;
    }
    printf("  %s: modal never opened\n", what);
    return 0;
}

/* ---- the scenario ---- */

/** Agent 0 offers its bread to agent 1 (both standing at the spawn), both accept both screens. */
static int trade_bread(uint16_t bread) {
    const WobsAgent* oa1 = &E->obs->agents[1];
    for (int t = 0; t < 20 && !(world_set_has(&E->econ.agents[1].trade_requests, 0)); t++) {
        for (int k = 0; k < OA->n_player && !t; k++)
            if (OA->player[k] == 1) act[0][WHEAD_PRIMARY] = WACT_PLAYER + k * WOBS_PLAYER_OPS + 1;
        tick();
    }
    CHECK(world_set_has(&E->econ.agents[1].trade_requests, 0), "agent 0's trade request reached agent 1");
    for (int t = 0; t < 20 && AG->modal != WORLD_MODAL_TRADE; t++) {
        for (int k = 0; k < oa1->n_player && !t; k++)
            if (oa1->player[k] == 0) {
                CHECK(E->agents[1].observations[WOBS_PLAYER_AT + k * WOBS_PLAYER_BYTES + 7] == 255, "agent 1 sees the request");
                act[1][WHEAD_PRIMARY] = WACT_PLAYER + k * WOBS_PLAYER_OPS + 1;
            }
        tick();
    }
    if (AG->modal != WORLD_MODAL_TRADE || W->agents[1].modal != WORLD_MODAL_TRADE) return 0;
    iface(WIF_INV + inv_slot(bread), WE_AMT_1);
    const uint8_t* r = E->agents[1].observations + WOBS_MREC_AT + WT_INV_SLOTS * WOBS_MREC_BYTES;
    CHECK(r[0] + 256 * r[1] == bread + 1, "agent 1 sees the bread on the other side of the trade");
    for (int screen = 0; screen < 2; screen++) {
        act[1][WHEAD_IFACE] = WIF_BTN + WOBS_BTN_TRADE_ACCEPT;
        button(WOBS_BTN_TRADE_ACCEPT);
    }
    printf("  traded at tick %u: agent 1 holds %u bread, agent 0 %u\n", W->tick, osrs_obj_inv_count(&W->agents[1].inv, bread),
           osrs_obj_inv_count(&AG->inv, bread));
    return AG->modal == WORLD_MODAL_NONE && osrs_obj_inv_count(&W->agents[1].inv, bread) == 2 && !osrs_obj_inv_count(&AG->inv, bread);
}

static int chop_logs(uint16_t logs, int want) {
    const WskIndex* ix = W->skill->ix;
    for (int round = 0; round < 12 && (int)osrs_obj_inv_count(&AG->inv, logs) < want; round++) {
        int best = -1;
        for (int k = 0; k < OA->n_loc; k++) {
            uint16_t def = OA->loc[k].def, r = ix->def_gather[def];
            if (r == WORLD_NONE16 || SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj != logs) continue;
            if (mask()[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + ix->def_gather_op[def] - 1]) best = k;
        }
        if (best < 0) {
            uint64_t bd = UINT64_MAX;
            uint32_t bt = 0;
            for (uint32_t i = 0; i < W->s->loc_count; i++) {
                uint16_t def = W->s->locs[i].def, r = ix->def_gather[def];
                if (r == WORLD_NONE16 || SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj != logs) continue;
                uint32_t t = world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile);
                if (osrs_world_tile_plane(t)) continue;
                int64_t dx = (int64_t)osrs_world_tile_x(t) - AG->p.x, dy = (int64_t)osrs_world_tile_y(t) - AG->p.y;
                if ((uint64_t)(dx * dx + dy * dy) < bd && (dx * dx + dy * dy) > 4) bd = (uint64_t)(dx * dx + dy * dy), bt = t;
            }
            if (!go((int)osrs_world_tile_x(bt), (int)osrs_world_tile_y(bt), 3, "to a tree")) return 0;
            continue;
        }
        act[0][WHEAD_PRIMARY] = WACT_LOC + best * WOBS_OPS + ix->def_gather_op[OA->loc[best].def] - 1;
        tick();
        for (int t = 0; t < 400 && AG->ix.kind == WORLD_TARGET_LOC && (int)osrs_obj_inv_count(&AG->inv, logs) < want; t++) tick();
    }
    printf("  chopped %u logs by tick %u, woodcutting xp %.1f\n", osrs_obj_inv_count(&AG->inv, logs), W->tick, AG->p.xp_tenths[OSRS_SKILL_WOODCUTTING] / 10.0);
    return (int)osrs_obj_inv_count(&AG->inv, logs) >= want;
}

/** Bid above each of agent 1's standing asks without seeing them in the guide. */
static int ge_buy(uint16_t obj, int qty, int seller_slot) {
    const WmSlot* ask = wm_slot(&E->econ.ge, 1, seller_slot);
    uint64_t cash = we_inv_cash(&AG->inv);
    iface(WIF_GE + 0 * WOBS_GE_OPS + WOBS_GE_BUY, -1);
    button((WobsButton)(WOBS_BTN_LETTER + wobs_letter(obj)));
    int k = window_slot(obj);
    for (int page = 0; k < 0 && mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_DOWN] && page < 64; page++) {
        button(WOBS_BTN_PAGE_DOWN);
        k = window_slot(obj);
    }
    if (k < 0) return 0;
    iface(WIF_WIN + k, -1);
    CHECK(!E->econ.agents[0].setup_price, "unfilled asks are private");
    iface(WIF_BTN + WOBS_BTN_GE_PRICE, WE_AMT_50);
    iface(WIF_BTN + WOBS_BTN_GE_QTY, WE_AMT_1);
    for (int i = 1; i < qty; i++) iface(WIF_BTN + WOBS_BTN_GE_QTY_ADD, WE_AMT_1);
    const WeAgent* ea = &E->econ.agents[0];
    printf("  buy offer: %u x obj %u at %u\n", ea->setup_qty, ea->setup_obj, ea->setup_price);
    button(WOBS_BTN_GE_CONFIRM);
    for (int t = 0; t < 3; t++) tick();
    const WmSlot* sl = wm_slot(&E->econ.ge, 0, 0);
    CHECK(sl->done == (uint32_t)qty && ask->done == sl->done, "buy filled against agent 1 (%u/%d)", sl->done, qty);
    iface(WIF_GE + 0 * WOBS_GE_OPS + WOBS_GE_COLLECT_ITEMS, -1);
    CHECK(cash == we_inv_cash(&AG->inv) + ask->collect_coins, "agent 1 receives the purchase price after the bid refund");
    return (int)osrs_obj_inv_count(&AG->inv, obj) == qty;
}

/** Buys one of the cheapest in-stock line the coins cover at the nearest shop to (x, y). */
static int shop_buy(int x, int y) {
    uint8_t op = 0;
    uint32_t keeper = nearest_npc(x, y, WE_ROLE_SHOP, 0, &op);
    if (keeper == WORLD_NONE32 || !open_npc(keeper, op, WORLD_MODAL_SHOP, "to a shop")) return 0;
    WsView lines[WE_SHOP_LINES];
    uint32_t n = ws_view(&E->econ.shops, E->econ.agents[0].shop, W->tick, lines, WE_SHOP_LINES);
    uint32_t coins = osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS);
    int pick = -1;
    for (uint32_t i = 0; i < n && i < WOBS_WIN; i++)
        if (lines[i].count > 0 && lines[i].buy_price <= coins && (pick < 0 || lines[i].buy_price < lines[pick].buy_price)) pick = (int)i;
    if (pick < 0) return 0;
    uint16_t obj = lines[pick].obj;
    uint32_t before = osrs_obj_inv_count(&AG->inv, obj);
    iface(WIF_WIN + pick, WE_AMT_1);
    printf("  bought obj %u (%s) for %u coins at tick %u\n", obj, osrs_obj_gameval_name(obj), coins - osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS), W->tick);
    return osrs_obj_inv_count(&AG->inv, obj) == before + 1;
}

/** Clicks the nearest cooking facility in view (its first allowed op) and makes everything through the make-X window. */
static int cook_all(uint16_t raw) {
    const WskIndex* ix = W->skill->ix;
    int best = -1;
    for (int k = 0; k < OA->n_loc && best < 0; k++)
        for (int op = 0; op < WOBS_OPS && best < 0; op++)
            if (ix->def_facility[OA->loc[k].def] && mask()[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + op]) best = WACT_LOC + k * WOBS_OPS + op;
    if (best < 0) {
        printf("  no cooking facility in view at %d,%d\n", AG->p.x, AG->p.y);
        return 0;
    }
    const WobsLoc* l = &OA->loc[(best - WACT_LOC) / WOBS_OPS];
    printf("  facility def %u (facility mask %u) at %u,%u op %d\n", l->def, ix->def_facility[l->def], osrs_world_tile_x(l->tile), osrs_world_tile_y(l->tile),
           (best - WACT_LOC) % WOBS_OPS + 1);
    act[0][WHEAD_PRIMARY] = best;
    tick();
    for (int t = 0; t < 30 && AG->modal != WORLD_MODAL_MAKE; t++) tick();
    if (AG->modal != WORLD_MODAL_MAKE) {
        printf("  make-X never opened: modal %u message %u at %d,%d\n", AG->modal, AG->message, AG->p.x, AG->p.y);
        return 0;
    }
    CHECK(window_slot(obj_named("shrimp")) == 0, "make-X shows the cooked shrimp");
    iface(WIF_WIN + 0, WE_AMT_ALL);
    for (int t = 0; t < 60 && osrs_obj_inv_count(&AG->inv, raw); t++) tick();
    printf("  cooked at tick %u: cooking xp %.1f\n", W->tick, AG->p.xp_tenths[OSRS_SKILL_COOKING] / 10.0);
    return !osrs_obj_inv_count(&AG->inv, raw);
}

static int dialog_choose(const char* const* options, int n) {
    for (int t = 0; t < 60; t++) {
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

static int talk_cook(uint32_t cook, const char* const* options, int n, const char* what) {
    if (!open_npc(cook, 1, WORLD_MODAL_DIALOG, what)) return 0;
    return dialog_choose(options, n);
}

/* ---- the ingredients through the heads ---- */

/** Ticks with the PRIMARY class c, then until the agent holds want (or 40 ticks pass). */
static int click_until(int c, uint16_t want, const char* what) {
    if (!c) {
        printf("  %s: no allowed class at %d,%d,%d\n", what, AG->p.x, AG->p.y, AG->plane);
        return 0;
    }
    act[0][WHEAD_PRIMARY] = c;
    tick();
    for (int t = 0; t < 40 && !osrs_obj_inv_count(&AG->inv, want); t++) tick();
    printf("  %s at tick %u\n", what, W->tick);
    return osrs_obj_inv_count(&AG->inv, want) > 0;
}

/** The allowed loc class of the first slot whose loc carries a SKILL_FORAGE row of kind making out (SKILL_NONE16: any), its op. */
static int forage_class(SkillForageKind kind, uint16_t out) {
    for (int k = 0; k < OA->n_loc; k++)
        for (uint32_t r = 0; r < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); r++) {
            const SkillForage* f = &SKILL_FORAGE[r];
            if (f->kind != kind || f->op == SKILL_FORAGE_USE || (out != SKILL_NONE16 && f->out_obj != out) || W->s->loc_def_cache_id[OA->loc[k].def] != f->loc) continue;
            int c = WACT_LOC + k * WOBS_OPS + f->op - 1;
            if (mask()[WMASK_PRIMARY + c]) return c;
        }
    return 0;
}

/** The static placement on plane 0 carrying a SKILL_FORAGE row of kind making out (SKILL_NONE16: any) nearest (x, y) and
    farther than `beyond`, 0 for none. */
static WorldLoc forage_loc_beyond(SkillForageKind kind, uint16_t out, int x, int y, int beyond) {
    WorldLoc pick = {.src = WORLD_NONE32};
    int pick_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->loc_count; i++)
        for (uint32_t r = 0; r < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); r++) {
            if (SKILL_FORAGE[r].kind != kind || (out != SKILL_NONE16 && SKILL_FORAGE[r].out_obj != out) ||
                W->s->loc_def_cache_id[W->s->locs[i].def] != SKILL_FORAGE[r].loc)
                continue;
            uint32_t t = world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile);
            int d = cheb((int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), x, y);
            if (!osrs_world_tile_plane(t) && d > beyond && d < pick_d) pick = (WorldLoc){i, t, W->s->locs[i].def, W->s->locs[i].shape_angle}, pick_d = d;
        }
    return pick;
}

static uint32_t forage_tile(SkillForageKind kind, uint16_t out, int x, int y) { return forage_loc_beyond(kind, out, x, y, -1).tile; }

static int open_door_near(int x, int y);

/** Walks next to the nearest such placement the agent can reach by op (nearest first, up to 32 tried). */
static int go_forage(SkillForageKind kind, uint16_t out, const char* what) {
    int x = AG->p.x, y = AG->p.y;
    for (int beyond = -1, round = 0; round < 32; round++) {
        WorldLoc l = forage_loc_beyond(kind, out, x, y, beyond);
        if (l.src == WORLD_NONE32 || cheb((int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile), x, y) > BOX / 2 - 16) return 0;
        const WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .shape_angle = l.shape_angle};
        SEED = &t;
        plan((int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile), 1);
        if (dist_at(AG->p.x, AG->p.y) == UINT32_MAX) {
            SEED = NULL;
            open_door_near((int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile));
            SEED = &t;
            plan((int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile), 1);
        }
        int ok = dist_at(AG->p.x, AG->p.y) != UINT32_MAX && go((int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile), 1, what);
        SEED = NULL;
        if (ok) return 1;
        beyond = cheb((int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile), x, y);
    }
    return 0;
}

/** Climbs one plane (dplane +1 or -1) through the nearest allowed loc class whose traversal edge lands there. */
static int climb(int dplane) {
    int plane = AG->plane, pick = 0, pick_d = 1 << 30;
    for (int k = 0; k < OA->n_loc; k++)
        for (uint8_t op = 1; op <= WOBS_OPS; op++) {
            int c = WACT_LOC + k * WOBS_OPS + op - 1, d = cheb((int)osrs_world_tile_x(OA->loc[k].tile), (int)osrs_world_tile_y(OA->loc[k].tile), AG->p.x, AG->p.y);
            if (!mask()[WMASK_PRIMARY + c] || d >= pick_d) continue;
            const WorldTarget u = {.tile = OA->loc[k].tile, .type = OA->loc[k].def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = OA->loc[k].shape_angle};
            const OsrsWorldEdge* e = world_traverse_edge(W, &u, world_loc_view(W, AG, u.type), AG->p.x, AG->p.y, AG->plane);
            if (e && (int)osrs_world_tile_plane(e->dest) == plane + dplane) pick = c, pick_d = d;
        }
    if (!pick) {
        printf("  no climb class to plane %d at %d,%d,%d\n", plane + dplane, AG->p.x, AG->p.y, plane);
        return 0;
    }
    act[0][WHEAD_PRIMARY] = pick;
    tick();
    for (int t = 0; t < 120 && AG->plane == plane; t++) tick();
    printf("  climbed to plane %d at %d,%d tick %u\n", AG->plane, AG->p.x, AG->p.y, W->tick);
    return AG->plane == plane + dplane;
}

/** Walks to the closed door or gate (SKILL_DOORS) nearest (x, y) on plane 0 and opens it through its loc class. */
static int open_door_near(int x, int y) {
    uint32_t best = 0;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->loc_count; i++)
        for (uint32_t d = 0; d < sizeof(SKILL_DOORS) / sizeof(SKILL_DOORS[0]); d++) {
            if (SKILL_DOORS[d].state != SKILL_DOOR_CLOSED || W->s->loc_def_cache_id[W->s->locs[i].def] != SKILL_DOORS[d].loc) continue;
            uint32_t t = world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile);
            int dist = cheb((int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), x, y);
            if (!osrs_world_tile_plane(t) && dist < best_d) best = t, best_d = dist;
        }
    if (!go((int)osrs_world_tile_x(best), (int)osrs_world_tile_y(best), 1, "to a door")) return 0;
    for (int k = 0; k < OA->n_loc; k++) {
        int c = WACT_LOC + k * WOBS_OPS;
        if (OA->loc[k].tile != best || !mask()[WMASK_PRIMARY + c]) continue;
        const WobsLoc l = OA->loc[k];
        act[0][WHEAD_PRIMARY] = c;
        tick();
        for (int t = 0; t < 10 && world_loc_find(W, l.tile, l.def, l.shape_angle).src != WORLD_NONE32; t++) tick();
        printf("  opened the door at %u,%u tick %u\n", osrs_world_tile_x(best), osrs_world_tile_y(best), W->tick);
        return 1;
    }
    printf("  door at %u,%u not in an allowed slot\n", osrs_world_tile_x(best), osrs_world_tile_y(best));
    return 0;
}

/** Spawn of npc id nearest (x, y, plane), any plane counted far. */
static uint32_t npc_spawn_of(uint16_t npc_id, int x, int y, int plane) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
        int d = cheb((int)osrs_world_tile_x(sp->tile), (int)osrs_world_tile_y(sp->tile), x, y) + ((int)osrs_world_tile_plane(sp->tile) != plane) * 100000;
        if (sp->npc == npc_id && d < best_d) best = i, best_d = d;
    }
    return best;
}

/** Opens the closed door or gate in view nearest (x, y) whose tile is not in tried[0..*n) through its loc class (the engine walks
    there). A door the walk cannot reach joins tried, an opened one clears it (it may open the way to the others). Returns 1 when one
    opened, 0 when none is left. */
static int open_door_toward(int x, int y, uint32_t* tried, int* n) {
    for (;;) {
        int pick = -1, pick_d = 1 << 30;
        for (int k = 0; k < OA->n_loc; k++) {
            uint16_t e = W->skill->other->ix->def_door[OA->loc[k].def];
            int d = cheb((int)osrs_world_tile_x(OA->loc[k].tile), (int)osrs_world_tile_y(OA->loc[k].tile), x, y), seen = 0;
            for (int j = 0; j < *n; j++) seen |= tried[j] == OA->loc[k].tile;
            if (e == WORLD_NONE16 || SKILL_DOORS[e].state != SKILL_DOOR_CLOSED || seen || !mask()[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS] || d >= pick_d)
                continue;
            pick = k, pick_d = d;
        }
        if (pick < 0 || *n == 16) return 0;
        const WobsLoc l = OA->loc[pick];
        tried[(*n)++] = l.tile;
        act[0][WHEAD_PRIMARY] = WACT_LOC + pick * WOBS_OPS;
        tick();
        for (int t = 0; t < 40 && world_loc_find(W, l.tile, l.def, l.shape_angle).src != WORLD_NONE32 && AG->ix.kind == WORLD_TARGET_LOC; t++) tick();
        if (world_loc_find(W, l.tile, l.def, l.shape_angle).src == WORLD_NONE32) {
            printf("  opened the door at %u,%u,%u tick %u\n", osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), osrs_world_tile_plane(l.tile), W->tick);
            *n = 0;
            return 1;
        }
    }
}

/** Talk-to npc spawn i through its class until the dialogue opens; whenever the walk stops short, the closed door in view nearest
    the npc that the agent can open gets opened. */
static int talk_through_doors(uint32_t i, const char* what) {
    uint32_t tried[16];
    int n = 0;
    for (;;) {
        int c = npc_class(i, 1);
        if (!c) {
            printf("  %s: npc %u not in an allowed slot at %d,%d,%d\n", what, i, AG->p.x, AG->p.y, AG->plane);
            return 0;
        }
        act[0][WHEAD_PRIMARY] = c;
        tick();
        for (int t = 0; t < 60 && AG->modal != WORLD_MODAL_DIALOG && AG->ix.kind == WORLD_TARGET_NPC; t++) tick();
        if (AG->modal == WORLD_MODAL_DIALOG) {
            printf("  %s: dialogue at %d,%d,%d tick %u\n", what, AG->p.x, AG->p.y, AG->plane, W->tick);
            return 1;
        }
        if (!open_door_toward(W->npcs[i].x, W->npcs[i].y, tried, &n)) break;
    }
    printf("  %s: never reached at %d,%d,%d, npc at %d,%d\n", what, AG->p.x, AG->p.y, AG->plane, W->npcs[i].x, W->npcs[i].y);
    return 0;
}

/** Sheep Shearer from Fred inside his farmhouse, then Rune Mysteries from Duke Horacio upstairs in Lumbridge castle. */
static int quest_starts_behind_doors(void) {
    uint32_t fred = npc_spawn_of(NPC_FRED, 3189, 3273, 0);
    static const char* const fred_start[] = {"I'm looking for a quest.", "Yes."};
    if (!go(W->npcs[fred].x, W->npcs[fred].y, 6, "to Fred's farmhouse") || !talk_through_doors(fred, "to Fred") || !dialog_choose(fred_start, 2)) return 0;
    CHECK(osrs_quest_status(AG->quest, OSRS_QUEST_SHEEPSHEARER) == OSRS_QUEST_IN_PROGRESS, "Sheep Shearer started");
    uint32_t duke = npc_spawn_of(NPC_DUKE, 3210, 3220, 1);
    WorldLoc stairs = {.src = WORLD_NONE32};
    int stairs_d = 1 << 30, stairs_source = -1;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        WorldLoc l = {i, world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile), W->s->locs[i].def, W->s->locs[i].shape_angle};
        int d = cheb((int)osrs_world_tile_x(l.tile), (int)osrs_world_tile_y(l.tile), W->npcs[duke].x, W->npcs[duke].y);
        if (osrs_world_tile_plane(l.tile) || d >= stairs_d) continue;
        for (uint32_t e = 0; e < W->s->locs[i].edge_count; e++) {
            const OsrsWorldEdge* edge = &W->s->edges[W->s->locs[i].edge_first + e];
            if ((edge->source == OSRS_WORLD_EDGE_TRANSPORTS || edge->source == OSRS_WORLD_EDGE_GENERIC_CLIMB_UP) && osrs_world_tile_plane(edge->dest) == 1 && !edge->req)
                stairs = l, stairs_d = d, stairs_source = edge->source;
        }
    }
    printf("  stairs at %u,%u, edge source %d (%s)\n", osrs_world_tile_x(stairs.tile), osrs_world_tile_y(stairs.tile), stairs_source,
           stairs_source == OSRS_WORLD_EDGE_TRANSPORTS ? "transports.tsv" : "generic climb");
    if (stairs.src == WORLD_NONE32 || !go((int)osrs_world_tile_x(stairs.tile), (int)osrs_world_tile_y(stairs.tile), 2, "to the castle stairs") || !climb(1)) return 0;
    static const char* const duke_start[] = {"Have you any quests for me?", "Yes."};
    if (!talk_through_doors(duke, "to Duke Horacio") || !dialog_choose(duke_start, 2)) return 0;
    CHECK(osrs_quest_status(AG->quest, OSRS_QUEST_RUNEMYSTERIES) == OSRS_QUEST_IN_PROGRESS, "Rune Mysteries started");
    return 1;
}

static int buy(uint16_t obj) {
    WsView lines[WE_SHOP_LINES];
    uint32_t n = ws_view(&E->econ.shops, E->econ.agents[0].shop, W->tick, lines, WE_SHOP_LINES);
    for (uint32_t i = 0; i < n && i < WOBS_WIN; i++)
        if (lines[i].obj == obj) {
            iface(WIF_WIN + (int)i, WE_AMT_1);
            return osrs_obj_inv_count(&AG->inv, obj) > 0;
        }
    return 0;
}

/** The egg and grain bought on the GE earlier (the Lumbridge coops and wheat fields sit behind coop doors and field fences no
    door owner opens yet), a pot and a bucket from the Lumbridge general store, the grain milled at the Lumbridge mill (its double
    door, two ladders, hopper, lever, flour bin), milk from a dairy cow. */
static int gather_ingredients(void) {
    uint16_t egg = obj_named("egg"), pot = obj_named("pot_empty"), bucket = obj_named("bucket_empty");
    uint8_t op = 0;
    uint32_t keeper = nearest_npc(3212, 3246, WE_ROLE_SHOP, 0, &op);
    if (keeper == WORLD_NONE32 || !open_npc(keeper, op, WORLD_MODAL_SHOP, "to the general store") || !buy(pot) || !buy(bucket)) return 0;
    printf("  bought a pot and a bucket at tick %u\n", W->tick);
    if (!osrs_obj_inv_count(&AG->inv, egg)) return 0;
    uint32_t bin = forage_tile(SKILL_FORAGE_BIN, SKILL_NONE16, 3166, 3306);
    if (!open_door_near((int)osrs_world_tile_x(bin), (int)osrs_world_tile_y(bin)) || !go((int)osrs_world_tile_x(bin), (int)osrs_world_tile_y(bin), 2, "into the mill") ||
        !climb(1) || !climb(1))
        return 0;
    int fill = forage_class(SKILL_FORAGE_HOPPER, SKILL_NONE16);
    act[0][WHEAD_PRIMARY] = fill;
    for (int t = 0; t < 12 && (osrs_obj_inv_count(&AG->inv, obj_named("grain")) || AG->delay_state == WORLD_DELAY_ACTIVE); t++) tick();
    int operate = forage_class(SKILL_FORAGE_LEVER, SKILL_NONE16);
    act[0][WHEAD_PRIMARY] = operate;
    for (int t = 0; t < 12 && !AG->cold->mill_flour; t++) tick();
    printf("  hopper (class %d) filled and lever (class %d) operated at tick %u: hopper %u flour %u, %d locs in view at %d,%d,%d\n", fill, operate,
           W->tick, AG->cold->mill_hopper, AG->cold->mill_flour, OA->n_loc, AG->p.x, AG->p.y, AG->plane);
    if (!AG->cold->mill_flour || !climb(-1) || !climb(-1)) return 0;
    if (!click_until(forage_class(SKILL_FORAGE_BIN, SKILL_NONE16), obj_named("pot_flour"), "filled the pot with flour")) return 0;
    if (!go_forage(SKILL_FORAGE_MILK, SKILL_NONE16, "to a dairy cow")) return 0;
    return click_until(forage_class(SKILL_FORAGE_MILK, SKILL_NONE16), obj_named("bucket_milk"), "milked the cow");
}

/* ---- agent 1: the Use selection and the spellbook (state seeded, every action through the heads) ---- */

static int slot_of(int b, uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (W->agents[b].inv.obj[i] == obj) return i;
    return -1;
}

/** INV Use on slot of agent b: selects with no selection, uses or casts with one. 0 when the class is masked or the slot empty. */
static int inv_use(int b, int slot) {
    if (slot < 0 || !mask_of(b)[WMASK_INV + WACT_INV_USE + slot]) return 0;
    act[b][WHEAD_INV] = WACT_INV_USE + slot;
    tick();
    return 1;
}

/** Agent b selects from (one tick, the obs shows the selection), then uses it on to. */
static int use_on_item(int b, uint16_t from, uint16_t to, const char* what) {
    int s = slot_of(b, from);
    if (!inv_use(b, s)) {
        printf("  %s: %s cannot be selected\n", what, osrs_obj_gameval_name(from));
        return 0;
    }
    const uint8_t* o = E->agents[b].observations;
    CHECK(o[WOBS_SEL_AT] == 128 && o[WOBS_INV_AT + s * WOBS_INV_BYTES + 3] == 255, "%s: the obs shows %s selected", what, osrs_obj_gameval_name(from));
    CHECK(mask_of(b)[WMASK_INV + WACT_INV_USE + s] && !mask_of(b)[WMASK_EQUIP + 1 + s] && !mask_of(b)[WMASK_INV + 1 + s * WOBS_OPS],
          "%s: selection allows deselect but not equip or ordinary inventory verbs", what);
    if (!inv_use(b, slot_of(b, to))) {
        printf("  %s: Use on %s is masked\n", what, osrs_obj_gameval_name(to));
        return 0;
    }
    return 1;
}

/** Waits for agent b to hold want; a make-X window that opens meanwhile makes it (COUNT 1). */
static int wait_for(int b, uint16_t want, int ticks) {
    for (int t = 0; t < ticks && !osrs_obj_inv_count(&W->agents[b].inv, want); t++) {
        if (W->agents[b].modal == WORLD_MODAL_MAKE) {
            const uint8_t* o = E->agents[b].observations;
            for (int k = 0; k < WOBS_WIN; k++) {
                const uint8_t* r = o + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
                if (r[0] + 256 * r[1] == want + 1) act[b][WHEAD_IFACE] = WIF_WIN + k, act[b][WHEAD_COUNT] = WE_AMT_ALL + 1;
            }
        }
        tick();
    }
    return osrs_obj_inv_count(&W->agents[b].inv, want) > 0;
}

static int book_class(SkillSpellType type) {
    for (int k = 0; k < WOBS_SPELLS; k++)
        if (SKILL_BOOKS[SKILL_BOOK_STANDARD][k] != SKILL_NONE16 && SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].aux].type == type) return k;
    return -1;
}

/** Agent b selects Wind Strike, casts it on the weakest NPC its mask allows, and the cast lands once: runes, base xp, the NPC engaged
    (or killed). */
static int combat_spell(int b) {
    WorldAgent* a = &W->agents[b];
    const WobsAgent* oa = &E->obs->agents[b];
    int ws = -1;
    for (int k = 0; k < WOBS_SPELLS; k++)
        if (W->skill->other->ix->book[SKILL_BOOK_STANDARD][k] == WSO_BOOK_ON_TARGET && SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].level == 1) ws = k;
    for (int t = 0; t < 10 && ws >= 0 && !mask_of(b)[WMASK_SPELL + 1 + ws]; t++) tick();
    CHECK(ws >= 0 && mask_of(b)[WMASK_SPELL + 1 + ws], "Wind Strike castable");
    if (ws < 0) return 0;
    const OsrsSpellGfx* gfx = osrs_spell_gfx(SKILL_BOOKS[SKILL_BOOK_STANDARD][ws]);
    CHECK(gfx && gfx->launch == 90 && gfx->travel == 91 && gfx->impact == 92, "Wind Strike uses its own launch, projectile and impact");
    int primary = WACT_NPC;
    while (primary < WACT_PLAYER && !mask_of(b)[WMASK_PRIMARY + primary]) primary++;
    CHECK(primary < WACT_PLAYER, "NPC click available when selecting a spell");
    if (primary == WACT_PLAYER) return 0;
    act[b][WHEAD_PRIMARY] = primary;
    act[b][WHEAD_SPELL] = ws + 1;
    tick();
    CHECK(!E->tel[b].npc.votes, "selecting a spell cancels the concurrent NPC click, not a vote for NPC zero");
    const uint8_t* o = E->agents[b].observations;
    int inv_shut = 1;
    for (int i = 0; i < WOBS_INV; i++) inv_shut &= !mask_of(b)[WMASK_INV + WACT_INV_USE + i];
    CHECK(o[WOBS_SEL_AT] == 255 && o[WOBS_SEL_AT + 1 + ws] == 255 && inv_shut, "Wind Strike selected, no inventory slot takes it");
    int pick = -1, best = 1 << 30;
    for (int k = 0; k < oa->n_npc; k++) {
        if (!mask_of(b)[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS]) continue;
        int cl = OSRS_NPC_DEFS[W->combat.npc[oa->npc[k].idx].def].combat_level;
        if (cl < best) pick = k, best = cl;
    }
    CHECK(pick >= 0, "some NPC in view takes Wind Strike (%u NPCs in view)", oa->n_npc);
    if (pick < 0) return 0;
    uint32_t i = oa->npc[pick].idx, casts = W->tally[b].casts, kills = W->tally[b].kills, mx0 = a->p.xp_tenths[OSRS_SKILL_MAGIC];
    uint16_t npc_type = world_npc_type(W, i);
    uint16_t mind = obj_named("mindrune");
    uint32_t mind0 = osrs_obj_inv_count(&a->inv, mind);
    act[b][WHEAD_PRIMARY] = WACT_NPC + pick * WOBS_OPS;
    tick();
    CHECK(E->agents[b].observations[WOBS_SEL_AT] == 0, "the cast click ends the selection");
    WtelVote npc = E->tel[b].npc;
    CHECK(npc.votes == 1 && wtel_id(npc) == npc_type && wtel_op(npc) == WORLD_OP_SPELL, "Wind Strike attributed to NPC %u", npc_type);
    for (int t = 0; t < 30 && W->tally[b].casts == casts; t++) tick();
    for (int t = 0; t < 10; t++) tick();
    uint32_t gained = a->p.xp_tenths[OSRS_SKILL_MAGIC] - mx0;
    CHECK(W->tally[b].casts == casts + 1 && osrs_obj_inv_count(&a->inv, mind) == mind0 - 1 && gained >= SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][ws]].xp_tenths &&
              (W->combat.npc[i].aggr_agent == b || W->tally[b].kills == kills + 1),
          "one Wind Strike on npc %u (combat %d): casts %u, mind runes %u -> %u, magic xp +%.1f, engaged %d, kills %u", W->s->npc_spawns[i].npc, best,
          W->tally[b].casts - casts, mind0, osrs_obj_inv_count(&a->inv, mind), gained / 10.0, W->combat.npc[i].aggr_agent == b, W->tally[b].kills - kills);
    printf("  wind strike on npc %u (combat %d): magic xp +%.1f, kills %u at tick %u\n", W->s->npc_spawns[i].npc, best, gained / 10.0,
           W->tally[b].kills - kills, W->tick);
    return 1;
}

/** Agent b by the water obelisk north of Catherby selects Charge Water Orb through the spell head: the mask allows the obelisk and no
    other loc in view, and the click charges an unpowered orb (30 water, 3 cosmic). */
static int charge_orb(int b) {
    WorldAgent* a = &W->agents[b];
    const WobsAgent* oa = &E->obs->agents[b];
    uint16_t water = obj_named("water_orb"), unpowered = obj_named("stafforb");
    int ks = -1;
    for (int k = 0; k < WOBS_SPELLS; k++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][k];
        if (W->skill->other->ix->book[SKILL_BOOK_STANDARD][k] == WSO_BOOK_ON_LOC && SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == water) ks = k;
    }
    CHECK(ks >= 0, "Charge Water Orb in the standard book");
    if (ks < 0) return 0;
    const SkillRow* row = &SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][ks]];
    uint16_t def = osrs_world_def_of_cache_id(W->s, SKILL_TARGET_IDS[SKILL_TARGET_OFF[row->target]]);
    WorldLoc locs[512], ob = {.def = WORLD_NONE16};
    for (int zx = -2; zx <= 2 && ob.def == WORLD_NONE16; zx++)
        for (int zy = -2; zy <= 2 && ob.def == WORLD_NONE16; zy++) {
            int n = world_zone_locs(W, osrs_world_zone(W->s, (uint32_t)(2844 + zx * 8), (uint32_t)(3422 + zy * 8), 0), locs, 512);
            for (int i = 0; i < n; i++)
                if (locs[i].def == def) ob = locs[i];
        }
    CHECK(ob.def == def, "the water obelisk placed near 2844,3422");
    if (ob.def != def) return 0;
    uint32_t ox = osrs_world_tile_x(ob.tile), oy = osrs_world_tile_y(ob.tile);
    for (int d = 2; d < 6 && cheb(a->p.x, a->p.y, (int)ox, (int)oy) > 5; d++)
        for (int k = 0; k < 4; k++) {
            uint32_t tx = ox + (uint32_t)(k == 0 ? d : k == 1 ? -d : 0), ty = oy + (uint32_t)(k == 2 ? d : k == 3 ? -d : 0);
            if (world_flags(W, tx, ty, 0) & OSRS_WORLD_FLOOR_BLOCKED || !world_step_mask(W, tx, ty, 0)) continue;
            world_agent_place(W, (uint32_t)b, tx, ty, 0);
            break;
        }
    world_skill_set_level(&a->p, OSRS_SKILL_MAGIC, 99);
    osrs_obj_inv_add(&a->inv, unpowered, 1), osrs_obj_inv_add(&a->inv, obj_named("waterrune"), 30), osrs_obj_inv_add(&a->inv, obj_named("cosmicrune"), 3);
    for (int t = 0; t < 10 && !mask_of(b)[WMASK_SPELL + 1 + ks]; t++) tick();
    CHECK(mask_of(b)[WMASK_SPELL + 1 + ks], "Charge Water Orb castable by the obelisk");
    act[b][WHEAD_SPELL] = ks + 1;
    tick();
    int slot = -1, others = 0;
    for (int k = 0; k < oa->n_loc; k++) {
        int on = mask_of(b)[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS];
        if (oa->loc[k].def == def) slot = on ? k : slot;
        else others += on;
    }
    CHECK(slot >= 0 && !others, "the mask allows the obelisk (slot %d) and no other of %u locs in view (%d allowed)", slot, oa->n_loc, others);
    if (slot < 0) return 0;
    uint32_t mx0 = a->p.xp_tenths[OSRS_SKILL_MAGIC];
    act[b][WHEAD_PRIMARY] = WACT_LOC + slot * WOBS_OPS;
    tick();
    WtelVote loc = E->tel[b].loc;
    CHECK(loc.votes == 1 && wtel_id(loc) == def && wtel_op(loc) == WORLD_OP_SPELL, "Charge Water Orb attributed to obelisk %u", def);
    for (int t = 0; t < 20 && !osrs_obj_inv_count(&a->inv, water); t++) tick();
    CHECK(osrs_obj_inv_count(&a->inv, water) == 1 && !osrs_obj_inv_count(&a->inv, unpowered) && a->p.xp_tenths[OSRS_SKILL_MAGIC] == mx0 + row->xp_tenths,
          "Charge Water Orb on the obelisk: a water orb, magic xp +%.1f", (a->p.xp_tenths[OSRS_SKILL_MAGIC] - mx0) / 10.0);
    printf("  charge water orb through the heads at tick %u\n", W->tick);
    return 1;
}

static int use_and_spells(void) {
    const int b = 1;
    WorldAgent* a = &W->agents[b];
    uint16_t knife = obj_named("knife"), logs = obj_named("logs"), tinderbox = obj_named("tinderbox"), string = obj_named("bow_string");
    uint16_t unstrung = obj_named("unstrung_shortbow"), bow = obj_named("shortbow"), guam = obj_named("guam_leaf"), vial = obj_named("vial_water");
    uint16_t unf = obj_named("guamvial"), newt = obj_named("eye_of_newt"), attack = obj_named("3dose1attack"), coins = WE_OBJ_COINS;
    osrs_obj_inv_clear(&a->inv);
    const struct {
        const char* name;
        uint32_t n;
    } kit[] = {{"knife", 1}, {"logs", 1}, {"tinderbox", 1}, {"bow_string", 1}, {"guam_leaf", 1}, {"vial_water", 1}, {"eye_of_newt", 1},
               {"airrune", 5}, {"firerune", 6}, {"lawrune", 1}, {"naturerune", 1}, {"mindrune", 2}};
    for (size_t i = 0; i < sizeof(kit) / sizeof(kit[0]); i++) osrs_obj_inv_add(&a->inv, obj_named(kit[i].name), kit[i].n);
    world_skill_set_level(&a->p, OSRS_SKILL_FLETCHING, 10);
    world_skill_set_level(&a->p, OSRS_SKILL_HERBLORE, 3);
    world_skill_set_level(&a->p, OSRS_SKILL_MAGIC, 55);
    osrs_quest_var_set(a->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].var, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].min);
    memcpy(E->life[b].marks.xp_tenths, a->p.xp_tenths, sizeof(a->p.xp_tenths));
    tick();
    CHECK(E->obs->st->use_src[obj_named("rope")], "rope (Waterfall Quest use steps) can be selected");
    CHECK(!E->obs->st->use_src[obj_named("bronze_med_helm")], "a bronze med helm has no use owner");
    CHECK(E->obs->st->use_src[coins] == 1u << WORLD_TARGET_HELD, "coins are used only on held objs (wiki Trident of the Seas: they charge it)");

    CHECK(use_on_item(b, knife, logs, "fletching") && wait_for(b, unstrung, 20), "knife on logs: make-X made an unstrung shortbow");
    CHECK(use_on_item(b, string, unstrung, "stringing") && wait_for(b, bow, 20), "bow string on the unstrung shortbow strung it");
    printf("  fletching xp %.1f at tick %u\n", a->p.xp_tenths[OSRS_SKILL_FLETCHING] / 10.0, W->tick);

    osrs_obj_inv_add(&a->inv, logs, 1);
    tick();
    uint32_t fm0 = a->p.xp_tenths[OSRS_SKILL_FIREMAKING];
    CHECK(use_on_item(b, tinderbox, logs, "firemaking"), "tinderbox used on the logs");
    for (int t = 0; t < 120 && a->p.xp_tenths[OSRS_SKILL_FIREMAKING] == fm0; t++) tick();
    CHECK(a->p.xp_tenths[OSRS_SKILL_FIREMAKING] > fm0 && !osrs_obj_inv_count(&a->inv, logs), "a fire lit from the inventory (firemaking xp %.1f)",
          a->p.xp_tenths[OSRS_SKILL_FIREMAKING] / 10.0);
    while (a->delay_state == WORLD_DELAY_ACTIVE) tick();

    CHECK(use_on_item(b, guam, vial, "unfinished potion") && wait_for(b, unf, 20), "guam leaf on a vial of water: guam potion (unf)");
    CHECK(use_on_item(b, newt, unf, "attack potion") && wait_for(b, attack, 20), "eye of newt on the unfinished potion: attack potion(3)");
    printf("  herblore xp %.1f at tick %u\n", a->p.xp_tenths[OSRS_SKILL_HERBLORE] / 10.0, W->tick);

    int ha = book_class(SKILL_SPELL_HIGH_ALCH);
    for (int t = 0; t < 10 && !mask_of(b)[WMASK_SPELL + 1 + ha]; t++) tick();
    CHECK(ha >= 0 && mask_of(b)[WMASK_SPELL + 1 + ha], "High Level Alchemy castable");
    act[b][WHEAD_SPELL] = ha + 1;
    tick();
    const uint8_t* o = E->agents[b].observations;
    CHECK(o[WOBS_SEL_AT] == 255 && o[WOBS_SEL_AT + 1 + ha] == 255, "the obs shows High Level Alchemy selected");
    int book_shut = 1;
    for (int k = 0; k < WOBS_SPELLS; k++) book_shut &= mask_of(b)[WMASK_SPELL + 1 + k] == (k == ha);
    CHECK(book_shut, "only the selected spell stays unmasked as in-place deselect");
    act[b][WHEAD_SPELL] = ha + 1;
    tick();
    CHECK(o[WOBS_SEL_AT] == 0 && E->obs->agents[b].sel == WOBS_SEL_NONE, "clicking the selected spell deselects in place");
    act[b][WHEAD_SPELL] = ha + 1;
    tick();
    CHECK(o[WOBS_SEL_AT] == 255 && o[WOBS_SEL_AT + 1 + ha] == 255, "re-selecting High Level Alchemy works");
    uint32_t c0 = osrs_obj_inv_count(&a->inv, coins), mx0 = a->p.xp_tenths[OSRS_SKILL_MAGIC];
    CHECK(inv_use(b, slot_of(b, bow)), "alchemy on the shortbow allowed");
    CHECK(!osrs_obj_inv_count(&a->inv, bow) && osrs_obj_inv_count(&a->inv, coins) == c0 + (uint32_t)osrs_obj_high_alch(bow) &&
              a->p.xp_tenths[OSRS_SKILL_MAGIC] == mx0 + SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][ha]].xp_tenths,
          "high alchemy: %u coins, magic xp +%.1f", osrs_obj_inv_count(&a->inv, coins) - c0, (a->p.xp_tenths[OSRS_SKILL_MAGIC] - mx0) / 10.0);

    int varrock = -1;
    for (int k = 0; k < WOBS_SPELLS; k++)
        if (W->skill->other->ix->book[SKILL_BOOK_STANDARD][k] == WSO_BOOK_CAST && SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].level == 25) varrock = k;
    uint32_t dest = SKILL_DEST[SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][varrock]].aux].dest_first];
    CHECK(!mask_of(b)[WMASK_SPELL + 1 + varrock], "no teleport while the alchemy clock runs");
    if (!combat_spell(b)) return 0;
    for (int t = 0; t < 10 && !mask_of(b)[WMASK_SPELL + 1 + varrock]; t++) tick();
    act[b][WHEAD_SPELL] = varrock + 1;
    tick();
    for (int t = 0; t < 6 && cheb(a->p.x, a->p.y, (int)osrs_world_tile_x(dest), (int)osrs_world_tile_y(dest)) > SKILL_TELEPORT_RADIUS; t++) tick();
    CHECK(cheb(a->p.x, a->p.y, (int)osrs_world_tile_x(dest), (int)osrs_world_tile_y(dest)) <= SKILL_TELEPORT_RADIUS && !osrs_obj_inv_count(&a->inv, obj_named("lawrune")),
          "Varrock Teleport landed at %d,%d (dest %u,%u)", a->p.x, a->p.y, osrs_world_tile_x(dest), osrs_world_tile_y(dest));
    printf("  magic xp %.1f at tick %u, at %d,%d\n", a->p.xp_tenths[OSRS_SKILL_MAGIC] / 10.0, W->tick, a->p.x, a->p.y);
    const WorldTel* tl = &E->tel[b];
    CHECK(tl->act[WTEL_SELECT] == 5 && tl->act[WTEL_USE] == 5 && tl->act[WTEL_SPELL] == 5 && tl->act[WTEL_CAST] == 3 && W->tally[b].uses == 5 &&
              W->tally[b].casts == 3,
          "telemetry: select %u use %u spell %u cast %u, uses %u casts %u", tl->act[WTEL_SELECT], tl->act[WTEL_USE], tl->act[WTEL_SPELL],
          tl->act[WTEL_CAST], W->tally[b].uses, W->tally[b].casts);
    return charge_orb(b);
}

/** Kills agent 0 where it stands (a hit of its hitpoints) and steps until it respawns. */
static void die(void) {
    WorldCombatAgent* c = &AG->c;
    c->q->in[c->in_n++] = (WorldHitIn){W->tick + 1, 0, AG->p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0};
    tick();
    for (int t = 0; t < 10 && AG->c.life != WORLD_LIFE_ALIVE; t++) tick();
}

/** The allowed class of the first loc slot bound to the Death's Domain entrance. */
static int death_domain_class(void) {
    for (int k = 0; k < OA->n_loc; k++)
        for (uint8_t op = 1; op <= WOBS_OPS; op++) {
            const WeBinding* b = we_binding(WE_LOC_BINDINGS, WE_LOC_BINDING_COUNT, OA->loc[k].def, op);
            int c = WACT_LOC + k * WOBS_OPS + op - 1;
            if (b && b->role == WE_ROLE_DEATH_OFFICE && mask()[WMASK_PRIMARY + c]) return c;
        }
    return 0;
}

static int enter_office(void) {
    if (!go(3238, 3194, 3, "to the Lumbridge Death's Domain")) return 0;
    int c = death_domain_class();
    if (!c) return 0;
    act[0][WHEAD_PRIMARY] = c;
    for (int t = 0; t < 40 && AG->modal != WORLD_MODAL_OFFICE; t++) tick();
    return AG->modal == WORLD_MODAL_OFFICE;
}

/** No other head or Office operation can bypass the first loss, even with eligible items in inventory. */
static void check_intro(int fee, int duration, int protection, int leave) {
    const uint8_t choices[] = {fee, duration, protection, leave};
    uint8_t expected[WMASK_SIZE] = {0};
    for (int h = 0; h < WHEAD_N; h++) expected[WMASK_AT[h]] = 1;
    for (int k = 0; k < 4; k++) {
        expected[WMASK_IFACE + WIF_WIN + k] = choices[k];
        CHECK(obs()[WOBS_MH_AT + WOBS_OFFICE_INTRO_FEE + k] == 255 * choices[k], "first-loss choice %d visible at tick %u", k, W->tick);
    }
    CHECK(AG->modal == WORLD_MODAL_OFFICE && !memcmp(mask(), expected, sizeof(expected)), "only remaining first-loss choices at tick %u", W->tick);
    CHECK(W->combat.graves[0].expire_tick - W->tick == WORLD_GRAVE_TICKS && obs()[WOBS_SELF_GRAVE_TICKS] == 255,
          "grave clock full during first loss at tick %u", W->tick);
}

/** Show the current Office for one tick before the next button lands on the grave deadline. */
static void office_deadline(uint16_t obj, uint32_t count) {
    WorldGraveLoss loss = {0};
    world_grave_add(W, 0, &loss, obj, count, 0, 0);
    WorldGrave* g = &W->combat.graves[0];
    g->tile = osrs_world_pack_tile(AG->p.x, AG->p.y, AG->plane);
    g->started_tick = W->tick;
    g->expire_tick = W->tick + 2;
    world_store_revalue(W, 0);
    tick();
    CHECK(g->n && g->expire_tick == W->tick + 1 && obs()[WOBS_MH_AT + WOBS_OFFICE_GRAVE], "live grave on last Office observation");
}

static int check_office_expiry(uint16_t sword, uint16_t whip) {
    const WorldOffice* o = &W->combat.offices[0];
    const int all = WIF_BTN + WOBS_BTN_GE_COLLECT_INV;
    const uint16_t note = osrs_obj_cert_link(11978); /* Glory(6) notes cross the Office fee threshold as a stack. */
    for (int take = 0; take < 2; take++) {
        int click = take ? WIF_WIN : all;
        uint32_t credit = o->coffer, held = w_inv_count(W, 0, note);
        uint64_t paid_before = W->tally[0].office_fees;
        world_office_add(W, 0, note, 6, 0);
        office_deadline(note, 4);
        CHECK(window_slot(note) == 0 && !obs()[WOBS_MH_AT + WOBS_OFFICE_FEE] && mask()[WMASK_IFACE + click],
              "free Office stack offered before expiry (take=%d)", take);
        iface(click, -1);
        uint64_t fee = world_office_fee(o, NULL);
        CHECK(!W->combat.graves[0].n && o->n == 1 && o->count[0] == 10 && fee && o->coffer == credit &&
              W->tally[0].office_fees == paid_before && w_inv_count(W, 0, note) == held &&
              obs()[WOBS_MH_AT + WOBS_OFFICE_FEE] == wobs_log8((double)fee) && mask()[WMASK_IFACE + click],
              "expiry requotes the merged stack without charging (take=%d)", take);
        iface(click, -1);
        CHECK(!o->n && w_inv_count(W, 0, note) == held + 10 && o->coffer == credit - fee && W->tally[0].office_fees == paid_before + fee,
              "second click pays the new quote once (take=%d)", take);
    }

    world_office_add(W, 0, sword, 1, 0);
    office_deadline(sword, 1);
    uint32_t held = w_inv_count(W, 0, sword);
    iface(WIF_WIN, -1);
    CHECK(o->n == 1 && w_inv_count(W, 0, sword) == held + 1, "an appended row does not invalidate the selected sword");
    for (int i = o->n; i < WORLD_OFFICE_SLOTS; i++) world_office_add(W, 0, sword, 1, 0);
    office_deadline(whip, 1);
    int room = osrs_obj_inv_free_slots(&AG->inv);
    iface(all, -1);
    CHECK(!W->combat.graves[0].n && o->n == WORLD_OFFICE_SLOTS - room && w_inv_count(W, 0, sword) == held + 1 + room &&
          !mask()[WMASK_IFACE + all] && !mask()[WMASK_IFACE + WIF_WIN], "discarded overflow leaves partial Collect valid until the bag fills");
    int offer = inv_slot(whip);
    if (offer < 0 || !mask()[WMASK_IFACE + WIF_INV + offer]) return 0;
    iface(WIF_INV + offer, -1);
    return osrs_obj_inv_free_slots(&AG->inv) == 1 && mask()[WMASK_IFACE + all] && mask()[WMASK_IFACE + WIF_WIN];
}

/** Three protected whips, one chargeable whip and cheap swords. Compare the grave, expiry and voluntary
    transfer paths, paying from bank GP and then from a sacrificed item's credit. */
static int death_and_reclaim(void) {
    uint16_t sword = obj_named("bronze_sword"), whip = obj_named("abyssal_whip");
    if (!go(WORLD_RESPAWN_X + 9, WORLD_RESPAWN_Y, 1, "east of the respawn square")) return 0;
    osrs_obj_inv_clear(&AG->inv);
    if (!osrs_obj_inv_add(&AG->inv, sword, 6) || !osrs_obj_inv_add(&AG->inv, whip, 4)) return 0;
    WorldBank* bank = &W->banks[0];
    if (wb_put(bank, WE_OBJ_COINS, 100000) != WB_OK) return 0;
    uint32_t cash = bank->coins_count;
    const WorldOffice* o = &W->combat.offices[0];
    uint64_t w0 = world_econ_wealth(&E->econ, W, 0);
    int dx = AG->p.x, dy = AG->p.y;
    die();
    const WorldGrave* g = &W->combat.graves[0];
    CHECK(AG->c.life == WORLD_LIFE_ALIVE && g->n && g->tile == osrs_world_pack_tile((uint32_t)dx, (uint32_t)dy, 0), "respawned with a grave at %d,%d", dx, dy);
    uint64_t w1 = world_econ_wealth(&E->econ, W, 0);
    uint64_t grave_fee = world_grave_fee(g, NULL);
    CHECK(grave_fee && w1 + grave_fee == w0, "death costs only the grave fee in wealth (%llu -> %llu)", (unsigned long long)w0, (unsigned long long)w1);
    CHECK(obs()[WOBS_SELF_GRAVE] == 255 && obs()[WOBS_SELF_GRAVE_DX] == dx - AG->p.x + 128, "the grave in the self block");
    check_intro(1, 1, 1, 0);
    for (int t = 0; t < 24; t++) tick();
    check_intro(1, 1, 1, 0);
    CHECK(obs()[WOBS_MH_AT + WOBS_OFFICE_GRAVE_FEE] == wobs_log8((double)grave_fee), "first-loss fee visible");
    iface(WIF_WIN + 2, -1);
    check_intro(1, 1, 0, 0);
    iface(WIF_WIN, -1);
    check_intro(0, 1, 0, 0);
    iface(WIF_WIN + 1, -1);
    check_intro(0, 0, 0, 1);
    iface(WIF_WIN + 3, -1);
    CHECK(AG->modal == WORLD_MODAL_NONE && g->n && g->expire_tick - W->tick == WORLD_GRAVE_TICKS &&
          obs()[WOBS_SELF_GRAVE_TICKS] == 255 && mask()[WMASK_PRIMARY + WACT_GRAVE], "leaving starts a full grave clock and enables Loot");
    CHECK(bank->coins_count == cash && world_econ_wealth(&E->econ, W, 0) == w1 && !W->tally[0].reclaims, "orientation charged nothing");
    act[0][WHEAD_PRIMARY] = WACT_GRAVE;
    tick();
    for (int t = 0; t < 40 && g->n; t++) tick();
    CHECK(!g->n && osrs_obj_inv_count(&AG->inv, sword) == 6 && osrs_obj_inv_count(&AG->inv, whip) == 4, "grave looted through the head at tick %u", W->tick);
    CHECK(W->tally[0].reclaims == 1 && W->tally[0].grave_fees == grave_fee && cash - bank->coins_count == grave_fee, "one grave fee paid from bank");
    cash = bank->coins_count;

    die();
    CHECK(g->n && AG->modal == WORLD_MODAL_NONE && !obs()[WOBS_SELF_MODAL], "no first-loss prompt on the second death");
    for (int t = 0; t < 24; t++) tick();
    uint32_t remaining = g->expire_tick - W->tick;
    tick();
    CHECK(g->n && g->expire_tick - W->tick == remaining, "idle account's grave clock paused");
    /* Pace beside the spawn every six seconds. Bound the loop in case activity no longer resumes the clock. */
    int here = WACT_WALK + WOBS_GRID_R * WOBS_GRID + WOBS_GRID_R;
    const int steps[] = {WOBS_GRID, -WOBS_GRID, 1, -1};
    int step = 0;
    for (int k = 0; k < 4 && !step; k++)
        if (mask()[WMASK_PRIMARY + here + steps[k]]) step = steps[k];
    if (!step) return 0;
    for (uint32_t t = 0; t <= WORLD_GRAVE_TICKS && g->n && W->tick + 1 < g->expire_tick; t++) {
        if (t % 10 == 0) {
            act[0][WHEAD_PRIMARY] = here + step;
            step = -step;
        }
        tick();
    }
    CHECK(g->n && W->tick + 1 == g->expire_tick && !o->n && !W->tally[0].grave_expiries, "live grave until last active tick");
    uint64_t before = world_econ_wealth(&E->econ, W, 0), grave_value = g->value;
    tick();
    uint64_t after = world_econ_wealth(&E->econ, W, 0), fee = world_office_fee(o, NULL);
    CHECK(!g->n && o->n && fee > grave_fee && before - after == grave_value - o->value && before - after == fee - grave_fee,
          "grave expired into Death's Office, wealth %llu -> %llu on the tick", (unsigned long long)before, (unsigned long long)after);
    CHECK(W->tally[0].grave_expiries == 1 && !W->tally[0].grave_transfers, "only expiry counted");
    if (!enter_office()) return 0;
    CHECK(o->n && bank->coins_count == cash && !W->tally[0].office_fees && osrs_obj_inv_count(&AG->inv, whip) == 3, "entrance made no purchase");
    CHECK(mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_INV] && !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM] &&
          obs()[WOBS_MH_AT + WOBS_OFFICE_FEE] == wobs_log8((double)fee), "stored fee visible, collect but no transfer");
    button(WOBS_BTN_GE_COLLECT_INV);
    CHECK(!o->n && !o->value && osrs_obj_inv_count(&AG->inv, sword) == 6 && osrs_obj_inv_count(&AG->inv, whip) == 4, "stored items collected");
    CHECK(W->tally[0].reclaims == 2 && W->tally[0].office_fees == fee && cash - bank->coins_count == fee, "Office fee charged once to bank");
    cash = bank->coins_count;
    button(WOBS_BTN_CLOSE);
    CHECK(AG->modal == WORLD_MODAL_NONE && !obs()[WOBS_SELF_MODAL], "Office closed");

    die();
    if (!enter_office()) return 0;
    CHECK(g->n && !o->n && !o->coffer && bank->coins_count == cash && W->tally[0].office_fees == fee && !W->tally[0].grave_transfers,
          "entering with a live grave neither transfers nor charges");
    CHECK(obs()[WOBS_MH_AT + WOBS_OFFICE_GRAVE] && obs()[WOBS_MH_AT + WOBS_OFFICE_GRAVE_FEE] == wobs_log8((double)grave_fee) &&
          obs()[WOBS_MH_AT + WOBS_OFFICE_TRANSFER_FEE] == wobs_log8((double)fee) && mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM] &&
          !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_INV], "live grave and both fee quotes visible before transfer");
    button(WOBS_BTN_GE_CONFIRM);
    CHECK(!g->n && o->n && bank->coins_count == cash && W->tally[0].office_fees == fee && !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM],
          "voluntary transfer moves items without collecting them");
    int offer = inv_slot(whip);
    if (offer < 0 || !mask()[WMASK_IFACE + WIF_INV + offer]) return 0;
    uint32_t credit = we_office_offer_value(W, 0, (uint16_t)offer);
    iface(WIF_INV + offer, -1);
    CHECK(credit > fee && o->coffer == credit && obs()[WOBS_MH_AT + WOBS_OFFICE_COFFER] == wobs_log8((double)credit) &&
          osrs_obj_inv_count(&AG->inv, whip) == 2 && !we_inv_cash(&AG->inv) && bank->coins_count == cash, "one whip sacrificed for noncash credit");
    int take = window_slot(whip);
    if (take < 0 || !mask()[WMASK_IFACE + WIF_WIN + take]) return 0;
    CHECK(obs()[WOBS_MREC_AT + take * WOBS_MREC_BYTES + 3] == wobs_log8((double)fee), "selected entry's charge visible");
    iface(WIF_WIN + take, -1);
    CHECK(osrs_obj_inv_count(&AG->inv, whip) == 3 && !osrs_obj_inv_count(&AG->inv, sword) && o->n && o->coffer == credit - fee &&
          bank->coins_count == cash && W->tally[0].coffer_spent == fee, "one entry reclaimed from credit before bank");
    button(WOBS_BTN_GE_COLLECT_INV);
    CHECK(!o->n && osrs_obj_inv_count(&AG->inv, sword) == 6 && W->tally[0].reclaims == 3, "remaining free entries collected");
    CHECK(W->tally[0].grave_expiries == 1 && W->tally[0].grave_transfers == 1 && W->tally[0].grave_fees == grave_fee &&
          W->tally[0].office_fees == 2 * fee && W->tally[0].coffer_spent == fee && bank->coins_count == cash, "no double counting transfers or fees");
    CHECK(check_office_expiry(sword, whip), "offering a whip after a partial collection enables both claim buttons again");
    button(WOBS_BTN_CLOSE);
    return AG->modal == WORLD_MODAL_NONE && !obs()[WOBS_SELF_MODAL];
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0", "env.life_report=1"};
    WenvVec v = wenv_make(1, 2, 1, over, 3);
    E = &v.envs[0], W = E->world, AG = &W->agents[0], OA = &E->obs->agents[0];
    DIST = (uint32_t*)malloc(sizeof(uint32_t) * BOX * BOX), DANGER = (uint8_t*)malloc((size_t)BOX * BOX);
    for (int k = 0; k <= FAR_COST; k++) BUCKET[k] = (uint32_t*)malloc(sizeof(uint32_t) * BOX * BOX);
    uint16_t logs = obj_named("logs"), raw_shrimp = obj_named("raw_shrimp"), bread = obj_named("bread");
    CHECK(AG->p.x == WORLD_ENV_SPAWN_X && AG->p.y == WORLD_ENV_SPAWN_Y && osrs_quest_points(AG->quest) == 1, "fresh account in Lumbridge");
    seed_ge_offer(E, 0, WM_BUY, logs, 5, 25);
    seed_ge_offer(E, 1, WM_SELL, raw_shrimp, 2, 10);
    seed_ge_offer(E, 2, WM_SELL, obj_named("egg"), 1, 20);
    seed_ge_offer(E, 3, WM_SELL, obj_named("grain"), 1, 5);

    printf("trade\n");
    CHECK(trade_bread(bread), "bread traded from agent 0 to agent 1");

    printf("woodcutting\n");
    CHECK(chop_logs(logs, 5), "5 logs chopped");

    printf("bank\n");
    uint8_t op = 0;
    uint32_t banker = nearest_npc(GE_X, GE_Y, WE_ROLE_BANK, 0, &op);
    CHECK(banker != WORLD_NONE32 && open_npc(banker, op, WORLD_MODAL_BANK, "to a GE banker"), "bank opened at the GE");
    iface(WIF_INV + inv_slot(logs), WE_AMT_ALL);
    const WorldBank* b = &E->econ.banks[0];
    CHECK(wb_count(b, logs) == 5 && !osrs_obj_inv_count(&AG->inv, logs), "5 logs banked (bank %u)", wb_count(b, logs));
    button(WOBS_BTN_NOTE);
    CHECK(b->withdraw_note, "withdraw as notes");
    int k = window_slot(logs);
    CHECK(k == wb_find(b, logs), "bank window slot %d shows the logs", k);
    iface(WIF_WIN + k, WE_AMT_ALL);
    uint16_t noted = osrs_obj_cert_link(logs);
    CHECK(osrs_obj_inv_count(&AG->inv, noted) == 5, "5 noted logs withdrawn");

    printf("grand exchange\n");
    uint32_t clerk = nearest_npc(GE_X, GE_Y, WE_ROLE_EXCHANGE, 0, &op);
    CHECK(clerk != WORLD_NONE32 && open_npc(clerk, op, WORLD_MODAL_GE, "to a GE clerk"), "GE opened");
    uint32_t coins0 = osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS);
    const WmSlot* bid = wm_slot(&E->econ.ge, 1, 0);
    iface(WIF_INV + inv_slot(noted), -1);
    CHECK(!E->econ.agents[0].setup_price, "unfilled bids are private");
    iface(WIF_BTN + WOBS_BTN_GE_QTY, WE_AMT_ALL);
    iface(WIF_BTN + WOBS_BTN_GE_PRICE, WE_AMT_10);
    button(WOBS_BTN_GE_PRICE_DOWN);
    button(WOBS_BTN_GE_CONFIRM);
    CHECK(!osrs_obj_inv_count(&AG->inv, noted) && wm_slot(&E->econ.ge, 0, 0)->state == WM_SLOT_SELL, "sell offer placed with the notes in escrow");
    for (int t = 0; t < 3; t++) tick();
    const WmSlot* sl = wm_slot(&E->econ.ge, 0, 0);
    CHECK(sl->done == 5 && bid->collect_items == 5, "agent 1 bought the logs (%u/5)", bid->collect_items);
    CHECK(obs()[WOBS_GE_AT + 5] == 255, "GE block shows something to collect");
    iface(WIF_GE + 0 * WOBS_GE_OPS + WOBS_GE_COLLECT_ITEMS, -1);
    uint32_t coins1 = osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS);
    CHECK(coins1 == coins0 + 5 * bid->price && sl->state == WM_SLOT_EMPTY, "coins collected: %u -> %u", coins0, coins1);
    printf("  sold 5 logs for %u coins at tick %u\n", coins1 - coins0, W->tick);
    CHECK(ge_buy(raw_shrimp, 2, 1), "2 raw shrimps bought through the GE search (one alone cooks without make-X)");
    CHECK(ge_buy(obj_named("egg"), 1, 2), "an egg bought through the GE search");
    CHECK(ge_buy(obj_named("grain"), 1, 3), "grain bought through the GE search");
    printf("  %u coins left at tick %u\n", osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS), W->tick);

    printf("shop\n");
    CHECK(shop_buy(SHOP_X, SHOP_Y), "an item bought at the nearest shop");

    printf("cook's assistant and cooking\n");
    uint32_t cook = nearest_npc(3208, 3214, 0, NPC_COOK, &op);
    static const char* const start[] = {"What's wrong?", "Yes.", "Actually, I know where to find this stuff."};
    CHECK(cook != WORLD_NONE32 && talk_cook(cook, start, 3, "to the cook"), "cook dialogue ran");
    CHECK(osrs_quest_status(AG->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_IN_PROGRESS, "quest started");
    CHECK(gather_ingredients(), "egg, milk and flour gathered");
    CHECK(talk_cook(cook, start, 0, "hand the ingredients in"), "hand-in dialogue ran");
    CHECK(osrs_quest_status(AG->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_DONE && osrs_quest_points(AG->quest) == 2, "Cook's Assistant done, 2 QP");
    uint32_t cooking0 = AG->p.xp_tenths[OSRS_SKILL_COOKING];
    CHECK(cook_all(raw_shrimp), "2 shrimps cooked through make-X on the Lumbridge range (Cook's Assistant unlocks it)");
    CHECK(AG->p.xp_tenths[OSRS_SKILL_COOKING] > cooking0 || osrs_obj_inv_count(&AG->inv, obj_named("burnt_shrimp")) == 2, "cooking xp or 2 burnt shrimps");
    for (int t = 0; t < 2; t++) tick();
    double ret = E->life[0].ret;
    printf("  done at tick %u, cooking xp %.1f, return %.4f, wealth %llu\n", W->tick, AG->p.xp_tenths[OSRS_SKILL_COOKING] / 10.0, ret,
           (unsigned long long)world_econ_wealth(&E->econ, W, 0));
    CHECK(ret > 0, "positive return over the scenario");

    printf("death, grave and Death's Office\n");
    CHECK(death_and_reclaim(), "grave and Death's Office reclaimed through the heads");

    printf("quest starts behind a door and up the castle stairs\n");
    CHECK(quest_starts_behind_doors(), "Fred and Duke Horacio reached through doors and stairs");

    printf("use selection and spellbook (agent 1)\n");
    CHECK(use_and_spells(), "fletching, stringing, firemaking, herblore, high alchemy, a teleport and a combat spell through the heads");
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    CHECK(!out_of_clamp, "%d rewards reached the trainer clamp or were nonfinite", out_of_clamp);
    for (int a = 0; a < 2; a++)
        CHECK(fabs(paid[a] - E->life[a].ret) < 1e-4 * fmax(1.0, fabs(E->life[a].ret)), "agent %d paid %.6f != return %.6f", a,
              paid[a], E->life[a].ret);

    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
