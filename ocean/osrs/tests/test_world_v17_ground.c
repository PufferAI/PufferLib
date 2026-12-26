/* Ground telemetry and policy visibility on world.bin. */
#include "world_env_fixture.h"
#include "osrs_test_check.h"

enum { LOGS = 1511, BRONZE_ARROW = 882, TRIDENT = 11907 };

static uint32_t here(const World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    return osrs_world_pack_tile(a->p.x, a->p.y, a->plane);
}

static WorldTarget ground(const World* w, uint32_t agent, uint16_t obj) {
    uint32_t tile = here(w, agent);
    uint16_t i = world_obj_find(w, tile, obj, agent);
    if (i == WORLD_NONE16) world_abort("test: expected ground pile missing");
    return (WorldTarget){.tile = tile, .handle = i, .type = obj, .kind = WORLD_TARGET_OBJ, .op = 3, .gen = w->objs[i].gen};
}

static void take(World* w, uint32_t agent, uint16_t obj) {
    WorldTarget t = ground(w, agent, obj);
    world_script_obj_take(w, agent, &t);
}

static void drop(Env* e, uint32_t agent, uint8_t slot) {
    WorldInput in = {.inv_op = WORLD_INV_DROP, .inv_slot = slot};
    world_agent_input(e->world, e->scratch[0], agent, &in);
}

static void give(World* w, uint32_t agent, uint16_t obj, uint32_t count) {
    if (!w_inv_add(w, agent, obj, count)) world_abort("test: inventory setup failed");
}

static void test_cash(Env* e) {
    World* w = e->world;
    const WorldTally* y = &w->tally[0];
    uint32_t tile = here(w, 0);
    give(w, 0, WORLD_OBJ_COINS, 40);
    WorldInput discard[2] = {{.inv_op = WORLD_INV_DROP, .inv_slot = 0}};
    WorldInput pick[2] = {{.click = WORLD_CLICK_OBJ, .tile = tile, .type = WORLD_OBJ_COINS, .op = 3}};
    world_step(w, e->scratch[0], discard);
    CHECK("actual coins dropped", y->drops == 1 && y->dropped_gp == 40 && y->dropped_cash == 40);
    CHECK("private drop stays private", world_obj_find(w, tile, WORLD_OBJ_COINS, 1) == WORLD_NONE16);
    world_obj_add(w, WORLD_OBJ_COINS, 7, tile, 0, WORLD_LOOT_REVEAL_TICKS, WORLD_LOOT_DESPAWN_TICKS);
    give(w, 0, WORLD_OBJ_COINS, 5);
    world_step(w, e->scratch[0], pick);
    CHECK("take merges into carried cash, not all of it is recovery", w_inv_count(w, 0, WORLD_OBJ_COINS) == 52 && y->takes == 1 &&
          y->own_pickups == 1 && !y->peer_pickups && y->recovered_gp == 40);
    world_step(w, e->scratch[0], discard);
    CHECK("redrop is gross, not net of recovery", y->rapid_redrops == 1 && y->dropped_gp == 92 && y->dropped_cash == 92);
    w->tick += 100;
    take(w, 1, WORLD_OBJ_COINS);
    drop(e, 1, 0);
    CHECK("public pickup is a peer's, not a rapid self-redrop", w->tally[1].peer_pickups == 1 && !w->tally[1].own_pickups &&
          !w->tally[1].recovered_gp && !w->tally[1].rapid_redrops && w->tally[1].dropped_cash == 52);
}

static void test_slots(Env* e) {
    World* w = e->world;
    const WorldTally* y = &w->tally[0];
    give(w, 0, LOGS, 2);
    drop(e, 0, 1);
    take(w, 0, LOGS);
    drop(e, 0, 0);
    CHECK("the other log is not the recovered log", !y->rapid_redrops);
    w->tick += 10;
    drop(e, 0, 1);
    CHECK("the actual recovered log counts at +10", y->rapid_redrops == 1);
    take(w, 0, LOGS);
    w->tick += 11;
    drop(e, 0, 0);
    CHECK("+11 is no longer rapid", y->rapid_redrops == 1);
    take(w, 0, LOGS);
    if (w_inv_del(w, 0, LOGS, 1) != 1) world_abort("test: missing recovered log");
    give(w, 0, LOGS, 1);
    drop(e, 0, 0);
    CHECK("same id and slot after consuming and replacing is not a redrop", y->rapid_redrops == 1);
    give(w, 0, LOGS, 1);
    w_obj_drop(w, 0, 0);
    take(w, 0, LOGS);
    CHECK("script-placed log is neither an explicit discard nor a recovery", y->drops == 5 && y->takes == 4 && y->own_pickups == 3 && !y->peer_pickups);
}

static void test_public_merge(Env* e) {
    World* w = e->world;
    for (int a = 0; a < 2; a++) world_agent_place(w, a, 3093, 3600, 0); /* Wilderness: public at once */
    uint32_t tile = here(w, 0);
    give(w, 0, WORLD_OBJ_COINS, 31);
    drop(e, 0, 0);
    give(w, 1, WORLD_OBJ_COINS, 17);
    drop(e, 1, 0);
    world_obj_add(w, WORLD_OBJ_COINS, 20, tile, WORLD_NO_OWNER, 0, 200);
    take(w, 1, WORLD_OBJ_COINS);
    const WorldTally* y = &w->tally[1];
    CHECK("one mixed public pile, exact shares without neutral loot", w_inv_count(w, 1, WORLD_OBJ_COINS) == 68 &&
          y->takes == 1 && y->own_pickups == 1 && y->peer_pickups == 1 && y->recovered_gp == 17);
    drop(e, 1, 0);
    give(w, 0, WORLD_OBJ_COINS, 11);
    drop(e, 0, 0);
    WorldAccount fresh = world_account_fresh();
    fresh.tile = tile;
    osrs_obj_inv_clear(&fresh.inv);
    world_account_login(w, 0, &fresh, &e->econ.banks[0]);
    world_env_tel_spawn(e, 0);
    give(w, 0, WORLD_OBJ_COINS, 3);
    drop(e, 0, 0);
    take(w, 0, WORLD_OBJ_COINS);
    CHECK("new life cannot recover the previous non-owner's share", w_inv_count(w, 0, WORLD_OBJ_COINS) == 82 &&
          w->tally[0].own_pickups == 1 && w->tally[0].peer_pickups == 1 && w->tally[0].recovered_gp == 3);
    drop(e, 0, 0);
    world_account_login(w, 0, &fresh, &e->econ.banks[0]);
    world_env_tel_spawn(e, 0);
    take(w, 0, WORLD_OBJ_COINS);
    CHECK("retired sole owner's public coins stay peer loot", w->tally[0].peer_pickups == 1 && !w->tally[0].own_pickups && !w->tally[0].recovered_gp);
}

static void test_reuse(Env* e) {
    World* w = e->world;
    const WorldTally* y = &w->tally[0];
    give(w, 0, WORLD_OBJ_COINS, 5);
    drop(e, 0, 0);
    WorldTarget t = ground(w, 0, WORLD_OBJ_COINS);
    uint32_t expiry = w->objs[t.handle].despawn_tick;
    w->tick++;
    give(w, 0, WORLD_OBJ_COINS, 6);
    drop(e, 0, 0);
    w->tick = expiry;
    world_events_fire(w);
    CHECK("old expiry does not remove a refreshed pile", w->objs[t.handle].count == 11 && world_target_valid(w, 0, &t));
    w->tick++;
    world_events_fire(w);
    uint16_t i = world_obj_add(w, WORLD_OBJ_COINS, 11, t.tile, 0, 100, 300);
    CHECK("same pool slot, different instance", i == t.handle && !world_target_valid(w, 0, &t));
    take(w, 0, WORLD_OBJ_COINS);
    drop(e, 0, 0);
    CHECK("loot replacing an expired drop cannot be its recovery or redrop", y->takes == 1 && !y->own_pickups && !y->peer_pickups &&
          !y->recovered_gp && !y->rapid_redrops);
    WorldTarget current = ground(w, 0, WORLD_OBJ_COINS);
    int r = 0;
    while (r < SKILL_ROW_COUNT && !(SKILL_ROWS[r].kind == SKILL_ROW_SPELL && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_OBJ)) r++;
    if (r == SKILL_ROW_COUNT) world_abort("test: missing Telekinetic Grab");
    current.use_obj = (uint16_t)r;
    wso_obj_spell_land(w, 0, &current, t.gen);
    CHECK("stale Telekinetic Grab leaves the replacement and counters untouched", y->takes == 1 && world_target_valid(w, 0, &current));
    wso_obj_spell_land(w, 0, &current, current.gen);
    CHECK("successful Telekinetic Grab commits once", y->takes == 2 && y->own_pickups == 1 && y->recovered_gp == 11 && w_inv_count(w, 0, WORLD_OBJ_COINS) == 11);
}

/* Reuse a middle slot on a different tile before pool growth. Neither the old tile's
   search order nor the new tile's visibility may depend on the slot number. */
static void test_pile_order(Env* e) {
    World* w = e->world;
    uint32_t tile = here(w, 0), other = osrs_world_pack_tile(3224, 3218, 0);
    uint16_t full = world_obj_add(w, WORLD_OBJ_COINS, OSRS_OBJ_STACK_LIMIT, tile, 0, 100, 300);
    uint16_t mid = world_obj_add(w, WORLD_OBJ_COINS, 3, tile, 1, 100, 300);
    uint16_t top = world_obj_add(w, WORLD_OBJ_COINS, 4, tile, 0, 100, 300);
    CHECK("full stacks split without crossing owners", top != full && world_obj_find(w, tile, WORLD_OBJ_COINS, 1) == mid);
    world_obj_remove(w, mid);
    uint16_t moved = world_obj_add(w, WORLD_OBJ_COINS, 5, other, 1, 100, 300);
    CHECK("reused slot no longer visible on the old tile", moved == mid && world_obj_find(w, tile, WORLD_OBJ_COINS, 1) == WORLD_NONE16);
    for (int k = 0; k < 600; k++) world_obj_add(w, LOGS, 1, other, 1, 100, 300);
    CHECK("stack on new tile survives growth", world_obj_find(w, other, WORLD_OBJ_COINS, 1) == moved);
    w->tick += 100;
    CHECK("newest stack reveals first", world_obj_find(w, tile, WORLD_OBJ_COINS, 1) == top);
    CHECK("public addition merges into revealed stack", world_obj_add(w, WORLD_OBJ_COINS, 7, tile, WORLD_NO_OWNER, 0, 300) == top &&
          w->objs[top].count == 11);
    world_obj_remove(w, top);
    CHECK("removing newest exposes full stack", world_obj_find(w, tile, WORLD_OBJ_COINS, 1) == full &&
          w->objs[full].count == OSRS_OBJ_STACK_LIMIT);
}

static void test_quiver(Env* e) {
    World* w = e->world;
    WorldAgent* a = &w->agents[0];
    const WorldTally* y = &w->tally[0];
    give(w, 0, BRONZE_ARROW, 5);
    drop(e, 0, 0);
    a->worn.obj[OSRS_WEARPOS_QUIVER] = BRONZE_ARROW;
    a->worn.count[OSRS_WEARPOS_QUIVER] = OSRS_OBJ_STACK_LIMIT - 2;
    give(w, 0, LOGS, OSRS_INVENTORY_SIZE);
    take(w, 0, BRONZE_ARROW);
    CHECK("failed overflow is atomic", !y->takes && !y->own_pickups && !y->recovered_gp && a->worn.count[OSRS_WEARPOS_QUIVER] == OSRS_OBJ_STACK_LIMIT - 2);
    if (w_inv_del(w, 0, LOGS, 1) != 1) world_abort("test: could not free a slot");
    take(w, 0, BRONZE_ARROW);
    CHECK("quiver and inventory count as one pickup", a->worn.count[OSRS_WEARPOS_QUIVER] == OSRS_OBJ_STACK_LIMIT &&
          w_inv_count(w, 0, BRONZE_ARROW) == 3 && y->takes == 1 && y->own_pickups == 1 && y->recovered_gp == y->dropped_gp);
}

static void test_quest_discard(Env* e) {
    World* w = e->world;
    const WorldTally* y = &w->tally[0];
    if (osrs_obj_inv_put(&w->agents[0].inv, TRIDENT, 500) != 0) world_abort("test: charged trident setup failed");
    const OsrsQuestNode discard = {.a = OSRS_QE_DISCARD};
    const WorldTarget held = {.handle = 0, .type = TRIDENT, .kind = WORLD_TARGET_HELD};
    world_quest_effect(w, 0, &discard, &held);
    CHECK("quest discard uses charged liquidation value", y->drops == 1 && y->dropped_gp == world_obj_value(TRIDENT, 500) && !y->dropped_cash);
    WorldChargeParts p = world_charge_parts(world_charge_obj(TRIDENT), 500);
    uint64_t recovered = 0;
    for (int k = 0; k < p.n; k++) {
        take(w, 0, p.obj[k]);
        recovered += (uint64_t)wm_liquidation_value(p.obj[k]) * p.count[k];
        CHECK("recover only the uncharged parts actually picked up", y->own_pickups == (uint32_t)k + 1 && y->recovered_gp == recovered);
    }
}

/* Each owner dropped a consecutive run at their feet. Check the actual handles as well as the policy rows:
   another owner's logs would otherwise look identical. */
static int sees_run(Env* e, uint32_t agent, uint16_t first, int is_private) {
    world_env_observe(e, agent);
    const WobsAgent* oa = &e->obs->agents[agent];
    const uint8_t* obs = e->agents[agent].observations;
    const uint8_t* mask = e->agents[agent].action_mask;
    if (oa->n_obj != WOBS_OBJS) return 0;
    for (int k = 0; k < WOBS_OBJS; k++) {
        if (first == WORLD_NONE16 || oa->obj[k].pool != first) return 0;
        const WorldObj* g = &e->world->objs[first];
        const uint8_t* r = obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES;
        if ((r[0] | r[1] << 8) != g->obj + 1 || r[2] != wobs_qty8(g->count) || r[3] != wobs_off(0) || r[4] != wobs_off(0) ||
            r[5] != (is_private ? 255 : 0) || !mask[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 2]) return 0;
        first = g->next;
    }
    return 1;
}

static void test_dense_ground(Env* e) {
    World* w = e->world;
    WobsWorld* o = e->obs;
    enum { AGENTS = 2048, EXTRA_ZONES = 8193 };
    uint16_t top[AGENTS];

    /* Two adjacent Lumbridge zones, each with 9,216 private drops. Whichever is indexed second
       forces the pool to move more than 8,192 live references from the first. */
    for (uint32_t a = 0; a < AGENTS; a++) {
        world_agent_place(w, a, a & 1 ? 3224 : 3221, 3218, 0);
        uint32_t tile = here(w, a);
        for (int k = 0; k < 9; k++) top[a] = world_obj_drop_at(w, LOGS, 1, tile, a);
    }
    wobs_index(w, o);
    for (uint32_t a = 0; a < AGENTS; a++)
        CHECK("private drops retain their owner and newest-first order", o->priv_count[a] == 9 && sees_run(e, a, top[a], 1));

    /* Rebuild just one zone with the other still live. The new head belongs to the last owner on this tile. */
    uint32_t owner = AGENTS - 2;
    uint16_t coins = world_obj_drop_at(w, WORLD_OBJ_COINS, 40, here(w, owner), owner);
    wobs_index(w, o);
    CHECK("only the owner sees the new stack", sees_run(e, owner, coins, 1) && sees_run(e, 0, top[0], 1));

    /* Overflow the change log with one pile per previously empty, enterable map zone. The full rebuild
       and the subsequent timed reveal both have more dirty zones than a small world has objects. */
    uint32_t before = o->oz_n, added = 0;
    for (uint32_t z = 256; z < w->s->house_slot * 256 && added < EXTRA_ZONES; z++) {
        uint64_t tiles = w->reach->baked.enterable[z];
        if (!tiles || world_zone_find(w, z)) continue;
        uint32_t tile = world_zone_tile_packed(w->s, z, (uint32_t)__builtin_ctzll(tiles));
        world_obj_add(w, LOGS, 1, tile, added % AGENTS, WORLD_LOOT_REVEAL_TICKS, WORLD_LOOT_DESPAWN_TICKS);
        added++;
    }
    if (added != EXTRA_ZONES) world_abort("test: insufficient enterable map zones");
    wobs_index(w, o);
    CHECK("full index keeps every zone and the local private piles", o->oz_n == before + EXTRA_ZONES &&
          sees_run(e, owner, coins, 1) && sees_run(e, 0, top[0], 1));
    w->tick = w->objs[coins].public_tick - 1;
    wobs_index(w, o);
    CHECK("unchanged private slots stay cached until reveal", !wobs_slots_objs(w, o, &o->agents[0], 0, here(w, 0)) &&
          sees_run(e, 0, top[0], 1));
    w->tick++;
    wobs_index(w, o);
    CHECK("all zones reveal without new drops", o->oz_pub_n == before + EXTRA_ZONES);
    CHECK("peers see the public piles in order on both tiles", sees_run(e, 0, coins, 0) && sees_run(e, 1, top[AGENTS - 1], 0));
    CHECK("the original owner's cached rows become public too", sees_run(e, owner, coins, 0));
}

/* Eight public records at our feet fix the cutoff at zero. Overflow still counts
   public piles out to the view edge and only our own unrevealed drops. */
static void test_visible_overflow(Env* e) {
    World* w = e->world;
    world_agent_place(w, 0, 3221, 3218, 0);
    for (uint16_t i = 0; i < w->obj_used; i++)
        if (w->objs[i].obj != OSRS_OBJ_NONE) world_obj_remove(w, i);
    uint32_t edge = osrs_world_pack_tile(3221 + WOBS_VIEW, 3218, 0);
    uint32_t outside = osrs_world_pack_tile(3222 + WOBS_VIEW, 3218, 0);
    for (int k = 0; k < WOBS_OBJS + 1; k++) world_obj_add(w, LOGS, 1, here(w, 0), WORLD_NO_OWNER, 0, 300);
    for (int k = 0; k < 5; k++) world_obj_add(w, LOGS, 1, edge, WORLD_NO_OWNER, 0, 300);
    uint16_t last = world_obj_add(w, LOGS, 1, edge, WORLD_NO_OWNER, 0, 300);
    world_obj_add(w, LOGS, 1, outside, WORLD_NO_OWNER, 0, 300);
    world_obj_add(w, LOGS, 1, edge, 0, 100, 300);
    world_obj_add(w, LOGS, 1, edge, 1, 100, 300);
    wobs_index(w, e->obs);
    world_env_observe(e, 0);
    CHECK("visible overflow clips a partial zone and caps public records per tile",
          e->obs->agents[0].obj_overflow == 7 && e->agents[0].observations[WOBS_EXT_OVERFLOW + 3] == wobs_log8(7));
    world_obj_remove(w, last);
    for (int k = 0; k < 8; k++)
        world_obj_add(w, LOGS, 1, osrs_world_pack_tile(3221 + 32 + 8 * k, 3218, 0), WORLD_NO_OWNER, 0, 300);
    wobs_index(w, e->obs);
    world_env_observe(e, 0);
    CHECK("removing a distant visible item updates overflow without changing nearest slots",
          e->obs->agents[0].obj_overflow == 6 && e->agents[0].observations[WOBS_EXT_OVERFLOW + 3] == wobs_log8(6));
}

int main(void) {
    const char* opts[] = {"env.score_world_every=0"};
    WenvVec v = wenv_make(8, 2, 1, opts, 1);
    for (int i = 0; i < v.n_envs; i++)
        for (int a = 0; a < 2; a++) osrs_obj_inv_clear(&v.envs[i].world->agents[a].inv);
    test_cash(&v.envs[0]);
    test_slots(&v.envs[1]);
    test_public_merge(&v.envs[2]);
    test_reuse(&v.envs[3]);
    test_quiver(&v.envs[4]);
    test_quest_discard(&v.envs[5]);
    test_pile_order(&v.envs[6]);
    test_visible_overflow(&v.envs[7]);
    wenv_free(&v);
    v = wenv_make(1, 2048, 1, opts, 1);
    test_dense_ground(&v.envs[0]);
    wenv_free(&v);
    return osrs_test_summary();
}
