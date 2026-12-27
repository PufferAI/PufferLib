/* Headless E2E tests for all 5 OSRS Slayer Bosses (Kraken, Abyssal Sire, Cerberus,
   Thermonuclear Smoke Devil, Alchemical Hydra) against world.bin (OSRS_WORLD_BIN). */
#include "ocean/osrs/tests/world_boss_fixture.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"

_Static_assert(sizeof(WorldAgent) == 1088, "WorldAgent size must remain 1088 bytes");

static void set_slayer_stats(World* w, uint32_t agent, int slayer_lvl) {
    max_combat_stats(w, agent);
    world_skill_set_level(&w->agents[agent].p, OSRS_SKILL_SLAYER, slayer_lvl);
}

static uint8_t find_task_by_cid(uint16_t cid) {
    for (uint8_t t = 1; t < WORLD_SLAYER_TASK_COUNT; t++)
        if (WORLD_SLAYER_TASKS[t].cache_id == cid) return t;
    fprintf(stderr, "missing slayer task cache_id %u\n", cid);
    abort();
}

static void give_slayer_task(World* w, uint32_t agent, uint8_t task, uint16_t count) {
    w->agents[agent].slayer.task = task;
    w->agents[agent].slayer.count = count;
    w->agents[agent].slayer.master = 6; /* Duradel */
    w->agents[agent].slayer.area = 0;
}

static uint32_t find_static_npc_near(uint16_t npc_id, uint32_t tx, uint32_t ty) {
    uint32_t best = WORLD_NONE32, best_d = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        if (S->npc_spawns[i].npc != npc_id) continue;
        uint32_t x = osrs_world_tile_x(S->npc_spawns[i].tile);
        uint32_t y = osrs_world_tile_y(S->npc_spawns[i].tile);
        uint32_t d = (uint32_t)(abs((int)x - (int)tx) + abs((int)y - (int)ty));
        if (d < best_d) best_d = d, best = i;
    }
    if (best == WORLD_NONE32) {
        fprintf(stderr, "missing static npc %u near (%u,%u)\n", npc_id, tx, ty);
        abort();
    }
    return best;
}

static uint16_t find_ancient_shadow_row(void) {
    for (uint16_t r = 0; r < SKILL_ROW_COUNT; r++) {
        if (SKILL_ROWS[r].kind != SKILL_ROW_SPELL) continue;
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
        if (sp->ancient != SKILL_NONE8 && OSRS_ANCIENT_SPELLS[sp->ancient].element == OSRS_ANCIENT_SHADOW)
            return r;
    }
    fprintf(stderr, "missing ancient shadow spell\n");
    abort();
}

static int count_all_ground_obj(const World* w, uint16_t obj) {
    int n = 0;
    for (uint16_t k = 0; k < w->obj_used; k++)
        if (w->objs[k].obj == obj) n += (int)w->objs[k].count;
    return n;
}

static int any_ground_loot(const World* w, uint32_t owner) {
    int n = 0;
    for (uint16_t k = 0; k < w->obj_used; k++)
        if (w->objs[k].obj != OSRS_OBJ_NONE && w->objs[k].owner == owner && w->objs[k].spawn == WORLD_NONE16) n++;
    return n;
}

/* ---- 1. Kraken ---- */
static void test_kraken(void) {
    printf("1. Kraken (87 Slayer + Cave Kraken task, 4 tentacles + fishing explosive, melee immune, magic-def typeless, loot)\n");
    World* w = world_create(S, 1001, 1);
    set_slayer_stats(w, 0, 86);
    world_agent_place(w, 0, 2280, 10016, 0);

    /* Level gate (< 87) */
    IN[0] = click_loc_cid(w, 2280, 10017, 0, WORLD_LOC_KRAKEN_CREVICE_IN, 1);
    step(w);
    CHECK("Kraken crevice refuses below 87 Slayer", w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW && w->agents[0].p.y == 10016);

    /* Task gate (87 Slayer, no task) */
    set_slayer_stats(w, 0, 87);
    IN[0] = click_loc_cid(w, 2280, 10017, 0, WORLD_LOC_KRAKEN_CREVICE_IN, 1);
    step(w);
    CHECK("Kraken crevice refuses off-task", w->agents[0].message == WORLD_MSG_CANT_NOW && w->agents[0].p.y == 10016);

    /* Enter with Cave Kraken task */
    give_slayer_task(w, 0, WORLD_SLAYER_TASK_CAVE_KRAKEN, 10);
    IN[0] = click_loc_cid(w, 2280, 10017, 0, WORLD_LOC_KRAKEN_CREVICE_IN, 1);
    step(w);
    CHECK("Kraken crevice enters on-task", w->agents[0].p.x == 2280 && w->agents[0].p.y == 10022);

    /* Move to shoreline, try disturbing Kraken before 4 tentacles -> refused */
    world_agent_place(w, 0, 2280, 10031, 0);
    uint32_t boss = find_static_npc_near(WORLD_NPC_KRAKEN_WHIRLPOOL, 2278, 10034);
    IN[0] = (WorldInput){.handle = boss, .click = WORLD_CLICK_NPC, .op = 1};
    step(w);
    CHECK("Kraken whirlpool refuses before 4 tentacles disturbed", w->agents[0].message == WORLD_MSG_CANT_NOW && world_npc_type(w, boss) == WORLD_NPC_KRAKEN_WHIRLPOOL);

    /* Disturb all 4 tentacles one by one */
    uint32_t tents[4] = {
        find_static_npc_near(WORLD_NPC_KRAKEN_TENT_WHIRL, 2275, 10034),
        find_static_npc_near(WORLD_NPC_KRAKEN_TENT_WHIRL, 2275, 10038),
        find_static_npc_near(WORLD_NPC_KRAKEN_TENT_WHIRL, 2284, 10034),
        find_static_npc_near(WORLD_NPC_KRAKEN_TENT_WHIRL, 2284, 10038),
    };
    for (int k = 0; k < 4; k++) {
        IN[0] = (WorldInput){.handle = tents[k], .click = WORLD_CLICK_NPC, .op = 1};
        step(w);
        CHECK("Tentacle woke to 5535", world_npc_type(w, tents[k]) == WORLD_NPC_KRAKEN_TENTACLE);
    }

    /* Now disturb Kraken -> wakes to 494 with 255 HP */
    IN[0] = (WorldInput){.handle = boss, .click = WORLD_CLICK_NPC, .op = 1};
    step(w);
    CHECK("Kraken wakes to 494 with 255 HP", world_npc_type(w, boss) == WORLD_NPC_KRAKEN_AWAKE && w->combat.npc[boss].hp == 255);

    /* Melee immunity test */
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_ABYSSAL_WHIP;
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    int mod_melee = world_slayer_boss_modify_hit(w, 0, boss, ATTACK_STYLE_MELEE, 40);
    CHECK("Kraken is immune to melee", mod_melee == 0 && w->agents[0].message == WORLD_MSG_CANT_NOW);

    /* Typeless magic attack ignores Protect from Magic and hits up to 28 */
    set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MAGIC);
    int took_dmg = 0;
    for (int t = 0; t < 30; t++) {
        int pre = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
        step(w);
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < pre) took_dmg = 1;
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    }
    CHECK("Kraken typeless attack hits through Protect from Magic", took_dmg);

    /* Kill Kraken with Trident of the seas (charged) */
    set_slayer_stats(w, 0, 99);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 11907; /* tots_charged */
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    w->agents[0].worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 2500;
    w->agents[0].worn.obj[OSRS_WEARPOS_HAT] = 11865; /* slayer_helm_i */
    w->agents[0].worn.count[OSRS_WEARPOS_HAT] = 1;
    uint32_t sxp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER];
    uint16_t cnt0 = w->agents[0].slayer.count;
    IN[0] = (WorldInput){.handle = boss, .click = WORLD_CLICK_NPC, .op = 2};
    for (int t = 0; t < 300 && w->npcs[boss].mode != WORLD_NPC_DEAD; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
    }
    CHECK("Kraken killed with Trident", w->npcs[boss].mode == WORLD_NPC_DEAD);
    CHECK("Kraken awarded 255 Slayer XP and decremented task",
          w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER] == sxp0 + 2550u && w->agents[0].slayer.count == cnt0 - 1);
    CHECK("Kraken dropped loot at reachable tile", any_ground_loot(w, 0) > 0);
    CHECK("Tentacles submerged on Kraken death", world_npc_type(w, tents[0]) == WORLD_NPC_KRAKEN_TENT_WHIRL);

    /* Wait for respawn, test Fishing Explosive (6664) instant wake */
    for (int t = 0; t < 20; t++) step(w);
    CHECK("Kraken respawned as whirlpool 496", world_npc_type(w, boss) == WORLD_NPC_KRAKEN_WHIRLPOOL);
    osrs_obj_inv_add(&w->agents[0].inv, WORLD_OBJ_FISHING_EXPLOSIVE, 2);
    uint8_t fslot = 0;
    while (fslot < OSRS_INVENTORY_SIZE && w->agents[0].inv.obj[fslot] != WORLD_OBJ_FISHING_EXPLOSIVE) fslot++;
    IN[0] = (WorldInput){.handle = boss, .click = WORLD_CLICK_NPC, .op = WORLD_OP_USE, .inv_slot = fslot};
    step(w);
    CHECK("Fishing explosive woke Kraken + all 4 tentacles and spent 1 explosive",
          world_npc_type(w, boss) == WORLD_NPC_KRAKEN_AWAKE &&
          world_npc_type(w, tents[0]) == WORLD_NPC_KRAKEN_TENTACLE &&
          world_npc_type(w, tents[3]) == WORLD_NPC_KRAKEN_TENTACLE &&
          osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_FISHING_EXPLOSIVE) == 1);

    /* Verify Kraken drop table rolls produce Trident (full), Tentacle, Jar, Pet over sweep */
    int got_trident = 0, got_tent = 0, got_jar = 0, got_pet = 0;
    for (int trial = 0; trial < 12000; trial++) {
        WorldDrop drops[4];
        int n = world_sb_kraken_roll_loot(w->seed, (uint32_t)trial, boss, drops);
        for (int k = 0; k < n; k++) {
            uint16_t o = drops[k].obj;
            if (o == WORLD_OBJ_TRIDENT_FULL) got_trident++;
            else if (o == WORLD_OBJ_KRAKEN_TENTACLE) got_tent++;
            else if (o == WORLD_OBJ_JAR_OF_DIRT) got_jar++;
            else if (o == WORLD_OBJ_PET_KRAKEN) got_pet++;
        }
    }
    CHECK("Kraken drop table yields Trident, Tentacle, Jar, Pet", got_trident > 0 && got_tent > 0 && got_jar > 0 && got_pet > 0);
    world_destroy(w);
}

/* ---- 2. Abyssal Sire ---- */
static void test_abyssal_sire(void) {
    printf("2. Abyssal Sire (85 Slayer + Abyssal task, Shadow stun -> 5887, 4 vents, P2 miasma, P3 spawns + 35%% explosion, Unsired Font)\n");
    World* w = world_create(S, 2002, 1);
    uint8_t abby_task = find_task_by_cid(WORLD_SLAYER_TASK_CID_ABYSSAL);
    uint32_t sire = find_static_npc_near(WORLD_NPC_SIRE_SLEEPING, 2977, 4855);
    uint32_t resps[4] = {
        find_static_npc_near(WORLD_NPC_SIRE_RESP, 2967, 4834),
        find_static_npc_near(WORLD_NPC_SIRE_RESP, 2964, 4844),
        find_static_npc_near(WORLD_NPC_SIRE_RESP, 2995, 4833),
        find_static_npc_near(WORLD_NPC_SIRE_RESP, 2992, 4843),
    };

    /* Level gate (< 85) & task gate */
    set_slayer_stats(w, 0, 84);
    world_agent_place(w, 0, 2979, 4854, 0);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_ABYSSAL_WHIP;
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    IN[0] = (WorldInput){.handle = sire, .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    CHECK("Sire refuses below 85 Slayer", w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW);

    set_slayer_stats(w, 0, 85);
    IN[0] = (WorldInput){.handle = sire, .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    CHECK("Sire refuses off-task", w->agents[0].message == WORLD_MSG_CANT_NOW);

    /* Give Abyssal Demons task */
    give_slayer_task(w, 0, abby_task, 10);

    /* Respiratory system unattackable before Sire is stunned */
    world_agent_place(w, 0, 2966, 4844, 0);
    IN[0] = (WorldInput){.handle = resps[1], .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    CHECK("Respiratory system protected before Sire stun", w->agents[0].message == WORLD_MSG_CANT_NOW);

    /* Cast Shadow spell on Sire -> stuns for 50 ticks -> morphs to 5887 */
    uint16_t shadow_row = find_ancient_shadow_row();
    world_agent_place(w, 0, 2979, 4850, 0);
    osrs_obj_inv_add(&w->agents[0].inv, 556, 100); /* air */
    osrs_obj_inv_add(&w->agents[0].inv, 560, 100); /* death */
    osrs_obj_inv_add(&w->agents[0].inv, 562, 100); /* chaos */
    osrs_obj_inv_add(&w->agents[0].inv, 565, 100); /* blood */
    osrs_obj_inv_add(&w->agents[0].inv, 566, 100); /* soul */
    const WorldTarget sh_t = {.handle = sire, .type = WORLD_NPC_SIRE_SLEEPING, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_SPELL, .use_obj = shadow_row};
    world_cast(w, 0, &sh_t, shadow_row, WORLD_CAST_MANUAL);
    for (int t = 0; t < 8 && world_npc_type(w, sire) != WORLD_NPC_SIRE_STUNNED; t++) step(w);
    CHECK("Shadow spell stuns Sire to 5887 for 50 ticks",
          world_npc_type(w, sire) == WORLD_NPC_SIRE_STUNNED && w->combat.slayer_boss->sire[0].phase == 1 &&
          w->combat.slayer_boss->sire[0].stun_until > w->tick + 40);
    CHECK("Sire takes 0 direct HP damage in Phase 1", w->combat.npc[sire].hp == 425);

    /* Destroy all 4 Respiratory Systems (50 HP each) -> transitions to Phase 2 (5889) */
    for (int k = 0; k < 4; k++) {
        uint32_t ri = resps[k];
        CHECK("Respiratory system attackable while Sire stunned", world_npc_attackable(w, 0, ri));
        w->combat.npc[ri].hp = 1;
        world_out_hit(w, 0, WORLD_HIT_NPC, ri, w->tick + 1, 5);
        step(w);
    }
    CHECK("Destroying all 4 Respiratory Systems wakes Phase 2 (5889)",
          world_npc_type(w, sire) == WORLD_NPC_SIRE_P2 && w->combat.slayer_boss->sire[0].phase == 2);

    /* Phase 2: Sire attacks + Miasma poison pools */
    WorldSbSire* sr = &w->combat.slayer_boss->sire[0];
    world_agent_place(w, 0, w->npcs[sire].x + 2, w->npcs[sire].y - 1, 0);
    int saw_pool = 0;
    for (int t = 0; t < 40 && !saw_pool; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        if (sr->pool_n > 0) saw_pool = 1;
    }
    CHECK("Phase 2 Sire spawns Miasma poison pool", saw_pool);
    /* Stand in miasma pool -> takes damage + poison without letting Sire+pool kill the test agent */
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].c.prayers = w->agents[0].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    w->agents[0].c.in_n = 0;
    int hp_pre_pool = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    world_agent_place(w, 0, sr->pools[0].x, sr->pools[0].y, 0);
    for (int t = 0; t < 5 && !(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < hp_pre_pool && w->agents[0].c.toxin == WORLD_TOXIN_POISON); t++) {
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 50) w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
    }
    CHECK("Miasma pool damages & poisons player on tile",
          w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < hp_pre_pool && w->agents[0].c.toxin == WORLD_TOXIN_POISON);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].c.toxin = 0;
    world_agent_place(w, 0, w->npcs[sire].x + 2, w->npcs[sire].y - 5, 0);

    /* Phase 3 (<= 212 HP): morphs to 5890 & spawns Abyssal Spawns (5916) -> mature into Scions (5918) */

    w->combat.npc[sire].hp = 220;
    world_out_hit(w, 0, WORLD_HIT_NPC, sire, w->tick + 1, 20);
    step(w);
    CHECK("Sire <= 50%% HP enters Phase 3 (5890) and spawns Abyssal Spawns",
          world_npc_type(w, sire) == WORLD_NPC_SIRE_P3 && sr->phase == 3 && sr->spawn_n >= 2);
    uint32_t sp0 = sr->spawn_idx[0];
    CHECK("Initial minion is Abyssal Spawn (5916)", world_npc_type(w, sp0) == WORLD_NPC_SIRE_SPAWN);
    for (int t = 0; t < 22; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
    }
    CHECK("Abyssal Spawn matured into Scion (5918)", world_npc_type(w, sp0) == WORLD_NPC_SIRE_SCION);

    /* Phase 3b (<= 148 HP): teleports player + arms 72-max explosion */
    world_agent_place(w, 0, w->npcs[sire].x + 2, w->npcs[sire].y - 8, 0);
    w->combat.npc[sire].hp = 155;
    world_out_hit(w, 0, WORLD_HIT_NPC, sire, w->tick + 1, 15);
    step(w);
    CHECK("Sire <= 35%% HP enters Phase 3b (5891), teleports player, arms explosion",
          world_npc_type(w, sire) == WORLD_NPC_SIRE_P3B && sr->phase == 4 && sr->explode_armed &&
          w->agents[0].p.y == w->npcs[sire].y - 1);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].c.toxin = 0;
    for (int t = 0; t < 5; t++) step(w);
    CHECK("Staying in Sire explosion deals heavy typeless damage", w->agents[0].p.current[OSRS_SKILL_HITPOINTS] <= 79);

    /* Kill Sire -> drops Abyssal ashes + Slayer XP + task decrement + clears spawns */
    uint32_t sxp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER];
    uint16_t cnt0 = w->agents[0].slayer.count;
    w->combat.npc[sire].hp = 5;
    world_hero_add(w, sire, 0, 400);
    world_out_hit(w, 0, WORLD_HIT_NPC, sire, w->tick + 1, 10);
    for (int t = 0; t < 15 && w->npcs[sire].mode != WORLD_NPC_DEAD; t++) step(w);
    CHECK("Sire killed, spawns cleared, Slayer XP & task updated, Abyssal ashes dropped",
          w->npcs[sire].mode == WORLD_NPC_DEAD && sr->spawn_n == 0 &&
          w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER] == sxp0 + 4780u &&
          w->agents[0].slayer.count == cnt0 - 1 && count_all_ground_obj(w, 25775) >= 1);

    /* Verify Sire drop table 607 drops Unsired (13273) */
    int got_unsired = 0;
    uint16_t dt = OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_SIRE_SLEEPING)].drop_table;
    for (int trial = 0; trial < 2000; trial++) {
        WorldDrop drops[WORLD_DROP_CAP];
        WorldDropWhere wh = {0, 0, 0, 0, 0};
        WorldDropRng rng = {w->seed, (uint32_t)trial, 1, WORLD_RNG_DROP, 0};
        int k = world_drop_table(dt, wh, &rng, drops, 0, WORLD_DROP_CAP, 0);
        for (int j = 0; j < k; j++) if (drops[j].obj == WORLD_OBJ_UNSIRED) got_unsired++;
    }
    CHECK("Sire drop table drops Unsired (13273)", got_unsired > 0);

    /* Font of Consumption: offer Unsired (13273) -> smart bludgeon pieces + dagger/whip/head/jar/orphan */
    world_agent_place(w, 0, 3038, 4776, 0);
    osrs_obj_inv_clear(&w->agents[0].inv);
    int b1 = 0, b2 = 0, b3 = 0, dag = 0, whip = 0, head = 0, jar = 0, pet = 0;
    for (int trial = 0; trial < 600; trial++) {
        osrs_obj_inv_add(&w->agents[0].inv, WORLD_OBJ_UNSIRED, 1);
        uint8_t uslot = 0;
        while (uslot < OSRS_INVENTORY_SIZE && w->agents[0].inv.obj[uslot] != WORLD_OBJ_UNSIRED) uslot++;
        WorldInput ci = click_loc_cid(w, 3038, 4777, 0, WORLD_LOC_SIRE_FONT_1, WORLD_OP_USE);
        ci.inv_slot = uslot;
        IN[0] = ci;
        step(w);
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_CLAW)) b1 = 1;
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_SPINE)) b2 = 1;
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_AXON)) b3 = 1;
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_DAGGER)) { dag++; osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_DAGGER, 1); }
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_WHIP)) { whip++; osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_WHIP, 1); }
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_HEAD)) { head++; osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_HEAD, 1); }
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_JAR_OF_MIASMA)) { jar++; osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_JAR_OF_MIASMA, 1); }
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_ORPHAN)) { pet++; osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_ABYSSAL_ORPHAN, 1); }
        /* Clear excess bludgeon pieces after collecting 1 of each so inventory never fills */
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_CLAW) > 1) osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_CLAW, 1);
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_SPINE) > 1) osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_SPINE, 1);
        if (osrs_obj_inv_count(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_AXON) > 1) osrs_obj_inv_del(&w->agents[0].inv, WORLD_OBJ_BLUDGEON_AXON, 1);
    }
    CHECK("Font of Consumption yields all 3 Bludgeon pieces in order + Dagger/Whip/Head/Jar/Orphan",
          b1 && b2 && b3 && dag > 0 && whip > 0 && head > 0 && jar > 0 && pet > 0);
    world_destroy(w);
}

/* ---- 3. Cerberus ---- */
static void test_cerberus(void) {
    printf("3. Cerberus (91 Slayer + Hellhounds task, 3-attack combo, Summoned Souls + Spectral halving, Lava pools, crystals)\n");
    World* w = world_create(S, 3003, 1);
    uint8_t hh_task = find_task_by_cid(WORLD_SLAYER_TASK_CID_HELLHOUNDS);
    uint32_t cerb = find_static_npc_near(WORLD_NPC_CERB_SLEEPING, 1238, 1250);

    /* Level gate (< 91) & task gate */
    set_slayer_stats(w, 0, 90);
    world_agent_place(w, 0, 1240, 1249, 0);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_ABYSSAL_WHIP;
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    IN[0] = (WorldInput){.handle = cerb, .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    CHECK("Cerberus refuses below 91 Slayer", w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW);

    set_slayer_stats(w, 0, 91);
    IN[0] = (WorldInput){.handle = cerb, .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    CHECK("Cerberus refuses off-task", w->agents[0].message == WORLD_MSG_CANT_NOW);

    /* Give Hellhounds task, wake Cerberus -> 5862, 600 HP, triggers 3-attack combo on attack 1 */
    give_slayer_task(w, 0, hh_task, 10);
    world_agent_place(w, 0, 1240, 1249, 0);
    IN[0] = (WorldInput){.handle = cerb, .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    WorldSbCerb* cb = &w->combat.slayer_boss->cerb[0];
    CHECK("Cerberus wakes to 5862", world_npc_type(w, cerb) == WORLD_NPC_CERB_AWAKE && cb->awake);
    step(w); /* Attack 1 triggers Magic + arms Ranged (+2t) & Melee (+4t) */
    CHECK("Cerberus Attack 1 fires 3-attack combo", cb->attack_count == 1 && cb->combo_pending == 3);

    /* Summoned Souls below 400 HP: verify unprayed = 30 HP dmg, prayed = 30 prayer drain, Spectral = 15 prayer drain */
    w->combat.npc[cerb].hp = 350;
    cb->attack_count = 6; /* next attack is #7 -> Summoned Souls */
    cb->atk_tick = w->tick + 1;
    cb->combo_pending = 0;
    w->agents[0].ix.kind = WORLD_TARGET_NONE;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
    step(w);
    CHECK("Cerberus below 400 HP summons 3 Souls", cb->souls_active && cb->soul_idx[0] != WORLD_NONE32 && cb->soul_idx[2] != WORLD_NONE32);

    /* Test 1: Unprayed on soul 0 (30 dmg), correctly prayed on soul 1 (30 pray drain), correctly prayed + Spectral on soul 2 (15 pray drain) */
    set_prayer(w, 0, OSRS_PRAYER_COUNT); /* no overhead */
    cb->last_soul_dmg = cb->last_soul_drain = 0;
    while (w->tick < cb->soul_tick[0]) step(w);
    CHECK("Unprayed soul dealt 30 typeless HP damage", cb->last_soul_dmg == 30u);

    /* Pray matching soul 1 without Spectral -> 30 prayer drain */
    uint8_t s1 = cb->soul_style[1];
    OsrsPrayer p1 = s1 == ATTACK_STYLE_RANGED ? OSRS_PRAYER_PROTECT_FROM_MISSILES
                  : s1 == ATTACK_STYLE_MAGIC ? OSRS_PRAYER_PROTECT_FROM_MAGIC : OSRS_PRAYER_PROTECT_FROM_MELEE;
    set_prayer(w, 0, p1);
    uint32_t d_before = cb->last_soul_drain;
    while (w->tick < cb->soul_tick[1]) step(w);
    CHECK("Prayed soul without Spectral drained 30 Prayer (0 HP dmg)", cb->last_soul_drain - d_before == 30u && cb->last_soul_dmg == 30u);

    /* Equip Spectral spirit shield (12821) + pray matching soul 2 -> 15 prayer drain */
    w->agents[0].worn.obj[OSRS_WEARPOS_LEFT_HAND] = WORLD_OBJ_SPECTRAL_SHIELD;
    w->agents[0].worn.count[OSRS_WEARPOS_LEFT_HAND] = 1;
    uint8_t s2 = cb->soul_style[2];
    OsrsPrayer p2 = s2 == ATTACK_STYLE_RANGED ? OSRS_PRAYER_PROTECT_FROM_MISSILES
                  : s2 == ATTACK_STYLE_MAGIC ? OSRS_PRAYER_PROTECT_FROM_MAGIC : OSRS_PRAYER_PROTECT_FROM_MELEE;
    set_prayer(w, 0, p2);
    d_before = cb->last_soul_drain;
    while (w->tick < cb->soul_tick[2]) step(w);
    CHECK("Prayed soul with Spectral shield halved drain to 15 Prayer", cb->last_soul_drain - d_before == 15u);
    CHECK("Souls despawn after all 3 attack", !cb->souls_active);

    /* Lava Pools below 200 HP: standing takes 10-15 dmg/tick, moving >= 2 tiles takes 0 */
    w->combat.npc[cerb].hp = 150;
    cb->attack_count = 4; /* next attack is #5 -> Lava Pools */
    cb->atk_tick = w->tick + 1;
    step(w);
    CHECK("Cerberus below 200 HP spawns 3 Lava pools", cb->pool_n == 3);
    world_agent_place(w, 0, cb->pools[0].x, cb->pools[0].y, 0);
    step(w); /* telegraph */
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    step(w); /* active tick */
    int lava_dmg = 99 - w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    CHECK("Standing on Cerberus Lava pool deals 10-15 dmg/tick", lava_dmg >= 10 && lava_dmg <= 15);
    /* Move 3 tiles away from all pools */
    world_agent_place(w, 0, 1236, 1235, 0);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    cb->atk_tick = w->tick + 100;
    step(w);
    CHECK("Moving >= 2 tiles from Lava pools avoids all damage", w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);

    /* Kill Cerberus -> Infernal ashes + 690 Slayer XP + Hellhounds task decrement */
    uint32_t sxp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER];
    uint16_t cnt0 = w->agents[0].slayer.count;
    w->combat.npc[cerb].hp = 5;
    world_hero_add(w, cerb, 0, 500);
    world_out_hit(w, 0, WORLD_HIT_NPC, cerb, w->tick + 1, 20);
    step(w);
    CHECK("Cerberus killed, Infernal ashes dropped, 690 Slayer XP & task updated",
          w->npcs[cerb].mode == WORLD_NPC_DEAD && count_all_ground_obj(w, WORLD_OBJ_INFERNAL_ASHES) >= 1 &&
          w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER] == sxp0 + 6900u && w->agents[0].slayer.count == cnt0 - 1);

    /* Verify Cerberus crystal/jar/pet drop table */
    int prim = 0, peg = 0, eter = 0, smoul = 0, jar = 0, pet = 0;
    for (int trial = 0; trial < 12000; trial++) {
        WorldDrop drops[5];
        int n = world_sb_cerb_roll_loot(w->seed, (uint32_t)trial, cerb, drops);
        for (int k = 0; k < n; k++) {
            uint16_t o = drops[k].obj;
            if (o == WORLD_OBJ_PRIMORDIAL_CRYSTAL) prim++;
            else if (o == WORLD_OBJ_PEGASIAN_CRYSTAL) peg++;
            else if (o == WORLD_OBJ_ETERNAL_CRYSTAL) eter++;
            else if (o == WORLD_OBJ_SMOULDERING_STONE) smoul++;
            else if (o == WORLD_OBJ_JAR_OF_SOULS) jar++;
            else if (o == WORLD_OBJ_HELLPUPPY) pet++;
        }
    }
    CHECK("Cerberus drop table yields Primordial, Pegasian, Eternal, Smouldering, Jar, Hellpuppy",
          prim > 0 && peg > 0 && eter > 0 && smoul > 0 && jar > 0 && pet > 0);
    world_destroy(w);
}

/* ---- 4. Thermonuclear Smoke Devil ---- */
static void test_thermy(void) {
    printf("4. Thermonuclear Smoke Devil (93 Slayer + Smoke Devils task, Facemask check, 2-tick max-8 attack, Occult/Smoke/Dchain)\n");
    World* w = world_create(S, 4004, 1);
    uint8_t sd_task = find_task_by_cid(WORLD_SLAYER_TASK_CID_SMOKE);
    uint32_t thermy = find_static_npc_near(WORLD_NPC_THERMY, 2360, 9452);

    /* Level gate (< 93) & task gate */
    set_slayer_stats(w, 0, 92);
    world_agent_place(w, 0, 2364, 9452, 0);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_ABYSSAL_WHIP;
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    IN[0] = (WorldInput){.handle = thermy, .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    CHECK("Thermy refuses below 93 Slayer", w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW);

    set_slayer_stats(w, 0, 93);
    IN[0] = (WorldInput){.handle = thermy, .click = WORLD_CLICK_NPC, .op = 2};
    step(w);
    CHECK("Thermy refuses off-task", w->agents[0].message == WORLD_MSG_CANT_NOW);

    /* On-task WITHOUT Facemask -> massive stat drain + smoke damage */
    give_slayer_task(w, 0, sd_task, 10);
    w->combat.npc[thermy].target = 0;
    w->npcs[thermy].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, thermy);
    w->combat.npc[thermy].action_clock = w->tick + 1;
    for (int t = 0; t < 6; t++) step(w);
    CHECK("Thermy without Facemask massively drains stats & deals smoke damage",
          w->agents[0].p.current[OSRS_SKILL_ATTACK] < 30 && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99);

    /* Equip Facemask (4164) -> NO stat drain, rapid 2-tick max-8 attacks */
    set_slayer_stats(w, 0, 99);
    w->agents[0].worn.obj[OSRS_WEARPOS_HAT] = WORLD_OBJ_FACEMASK;
    w->agents[0].worn.count[OSRS_WEARPOS_HAT] = 1;
    int max_seen = 0, hits_seen = 0;
    for (int t = 0; t < 30; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        for (uint32_t e = 0; e < w->combat_event_n; e++) {
            if (w->combat_events[e].kind == WORLD_EVENT_HIT && w->combat_events[e].src == (WORLD_ENTITY_NPC | thermy)) {
                hits_seen++;
                if (w->combat_events[e].damage > max_seen) max_seen = w->combat_events[e].damage;
            }
        }
    }
    CHECK("Thermy with Facemask does not drain stats, attacks rapidly (2-tick), max hit <= 8",
          w->agents[0].p.current[OSRS_SKILL_ATTACK] == 99 && hits_seen >= 10 && max_seen <= 8);

    /* Kill Thermy -> Slayer XP + Smoke devils task decrement + loot */
    uint32_t sxp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER];
    uint16_t cnt0 = w->agents[0].slayer.count;
    w->combat.npc[thermy].hp = 5;
    world_hero_add(w, thermy, 0, 200);
    world_out_hit(w, 0, WORLD_HIT_NPC, thermy, w->tick + 1, 20);
    for (int t = 0; t < 15 && w->npcs[thermy].mode != WORLD_NPC_DEAD; t++) step(w);
    CHECK("Thermy killed, 240 Slayer XP & task decremented, loot dropped",
          w->npcs[thermy].mode == WORLD_NPC_DEAD && w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER] == sxp0 + 2400u &&
          w->agents[0].slayer.count == cnt0 - 1 && any_ground_loot(w, 0) > 0);

    /* Verify Thermy drop table yields Occult, Smoke battlestaff, Dragon chainbody (3140), Jar, Pet */
    int occ = 0, staff = 0, dchain = 0, jar = 0, pet = 0;
    uint16_t dt = OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_THERMY)].drop_table;
    for (int trial = 0; trial < 15000; trial++) {
        WorldDrop drops[WORLD_DROP_CAP];
        WorldDropWhere wh = {0, 0, 0, 0, 0};
        WorldDropRng rng = {w->seed, (uint32_t)trial, 1, WORLD_RNG_DROP, 0};
        int k = world_drop_table(dt, wh, &rng, drops, 0, WORLD_DROP_CAP, 0);
        for (int j = 0; j < k; j++) {
            uint16_t o = drops[j].obj == WORLD_OBJ_THERMY_DCHAIN_BUG ? WORLD_OBJ_DRAGON_CHAINBODY : drops[j].obj;
            if (o == 12002) occ++;
            else if (o == 11998) staff++;
            else if (o == WORLD_OBJ_DRAGON_CHAINBODY) dchain++;
            else if (o == 25524) jar++;
            else if (o == 12648) pet++;
        }
    }
    CHECK("Thermy drop table yields Occult, Smoke battlestaff, Dragon chainbody (3140), Jar, Pet",
          occ > 0 && staff > 0 && dchain > 0 && jar > 0 && pet > 0);
    world_destroy(w);
}

/* ---- 5. Alchemical Hydra ---- */
static void test_alchemical_hydra(void) {
    printf("5. Alchemical Hydra (95 Slayer + Hydras task, solo instance, 4 phases, vents DR/empower, 3-switch/1-switch, specials, drops)\n");
    World* w = world_create(S, 5005, 2);
    uint8_t hy_task = find_task_by_cid(WORLD_SLAYER_TASK_CID_HYDRAS);

    /* Level gate (< 95) & task gate on Alchemical Door */
    set_slayer_stats(w, 0, 94);
    world_agent_place(w, 0, 1355, 10259, 0);
    IN[0] = click_loc_cid(w, 1355, 10259, 0, WORLD_LOC_HYDRA_DOOR_1, 1);
    step(w);
    CHECK("Hydra door refuses below 95 Slayer", w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW && w->agents[0].p.x == 1355);

    set_slayer_stats(w, 0, 95);
    IN[0] = click_loc_cid(w, 1355, 10259, 0, WORLD_LOC_HYDRA_DOOR_1, 1);
    step(w);
    CHECK("Hydra door refuses off-task", w->agents[0].message == WORLD_MSG_CANT_NOW && w->agents[0].p.x == 1355);

    /* Multi-agent solo instance isolation */
    give_slayer_task(w, 0, hy_task, 10);
    set_slayer_stats(w, 1, 99);
    give_slayer_task(w, 1, hy_task, 10);
    world_agent_place(w, 1, 1355, 10259, 0);
    IN[0] = click_loc_cid(w, 1355, 10259, 0, WORLD_LOC_HYDRA_DOOR_1, 1);
    IN[1] = click_loc_cid(w, 1355, 10259, 0, WORLD_LOC_HYDRA_DOOR_1, 1);
    step(w);
    WorldSbHydra* h0 = &world_sb_hydras(w->combat.slayer_boss)[0];
    WorldSbHydra* h1 = &world_sb_hydras(w->combat.slayer_boss)[1];
    CHECK("Two agents enter solo Hydra instances with distinct owned Hydra NPCs (1100 HP)",
          h0->active && h1->active && h0->boss_npc != h1->boss_npc &&
          w->combat.npc[h0->boss_npc].hp == 1100 && w->combat.npc[h1->boss_npc].hp == 1100);
    /* Agent 1 exits cleanly */
    world_agent_place(w, 1, 1356, 10259, 0);
    IN[1] = click_loc_cid(w, 1355, 10259, 0, WORLD_LOC_HYDRA_DOOR_1, 1);
    step(w);
    CHECK("Agent 1 exits cleanly without disturbing Agent 0's Hydra", !h1->active && h0->active);

    uint32_t hy = h0->boss_npc;
    /* Starts with 75% damage reduction */
    CHECK("Phase 0 Hydra starts with 75%% DR", h0->dr_active && world_slayer_boss_modify_hit(w, 0, hy, ATTACK_STYLE_RANGED, 40) == 10);

    /* Wrong vent (Green NE 1371,10272) empowers Phase 0 Hydra */
    world_npc_move_to(w, &w->npcs[hy], 1368, 10269, 0); /* covers (1371,10272) */
    h0->vent_tick = w->tick + 1;
    step(w);
    CHECK("Wrong vent empowers Phase 0 Hydra and keeps DR", h0->empowered == 1 && h0->dr_active == 1);

    /* Matching Red vent (SE 1371,10263) strips 75% DR and clears empower */
    world_npc_move_to(w, &w->npcs[hy], 1368, 10260, 0); /* covers (1371,10263) */
    h0->vent_tick = w->tick + 1;
    step(w);
    CHECK("Matching Red vent removes 75%% DR and empower",
          h0->dr_active == 0 && h0->empowered == 0 && world_slayer_boss_modify_hit(w, 0, hy, ATTACK_STYLE_RANGED, 40) == 40);

    /* 3-attack style switch + Phase 0 Poison Globules special on attack 3 */
    uint8_t init_style = h0->cur_style;
    h0->phase_attacks = 0;
    h0->style_count = 0;
    int saw_poison = 0;
    for (int t = 0; t < 35; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        if (h0->last_special == 1 && h0->pool_n > 0) saw_poison = 1;
    }
    CHECK("Phase 0 fires Poison Globules special and switches style after 3 attacks", saw_poison && h0->cur_style != init_style);

    /* Phase 1 (<= 825 HP -> 8619 Blue/Lightning): regains DR, fires Chasing Lightning */
    w->combat.npc[hy].hp = 830;
    world_out_hit(w, 0, WORLD_HIT_NPC, hy, w->tick + 1, 20);
    step(w);
    CHECK("Hydra <= 75%% HP enters Phase 1 (8619) and regains DR",
          h0->phase == 1 && world_npc_type(w, hy) == WORLD_NPC_HYDRA_LIGHTNING && h0->dr_active == 1);
    /* Green vent clears Phase 1 DR */
    world_npc_move_to(w, &w->npcs[hy], 1368, 10269, 0);
    h0->vent_tick = w->tick + 1;
    step(w);
    CHECK("Green vent clears Phase 1 DR", h0->dr_active == 0);
    int saw_lightning = 0;
    for (int t = 0; t < 30; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        if (h0->last_special == 2) saw_lightning = 1;
    }
    CHECK("Phase 1 fires Chasing Lightning special", saw_lightning);

    /* Phase 2 (<= 550 HP -> 8620 Red/Flame): regains DR, Blue vent clears, fires Flame Wall corridor */
    w->combat.npc[hy].hp = 560;
    world_out_hit(w, 0, WORLD_HIT_NPC, hy, w->tick + 1, 20);
    step(w);
    CHECK("Hydra <= 50%% HP enters Phase 2 (8620) and regains DR",
          h0->phase == 2 && world_npc_type(w, hy) == WORLD_NPC_HYDRA_FLAME && h0->dr_active == 1);
    world_npc_move_to(w, &w->npcs[hy], 1360, 10269, 0); /* covers Blue Vent (1362, 10272) */
    h0->vent_tick = w->tick + 1;
    step(w);
    CHECK("Blue vent clears Phase 2 DR", h0->dr_active == 0);
    int saw_flame = 0;
    for (int t = 0; t < 30; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        if (h0->last_special == 3 && h0->flame_n > 0) saw_flame = 1;
    }
    CHECK("Phase 2 fires Flame Wall corridor special", saw_flame);

    /* Phase 3 (<= 275 HP -> 8621 Grey/Enraged): 0% DR, strict 1-for-1 alternation */
    uint8_t pre_enrage_style = h0->cur_style;
    w->combat.npc[hy].hp = 280;
    world_out_hit(w, 0, WORLD_HIT_NPC, hy, w->tick + 1, 20);
    step(w);
    CHECK("Hydra <= 25%% HP enters Enraged (8621), 0%% DR, flips style",
          h0->phase == 3 && world_npc_type(w, hy) == WORLD_NPC_HYDRA_ENRAGED && h0->dr_active == 0 && h0->cur_style != pre_enrage_style);
    uint8_t s_after_enrage = h0->cur_style;
    w->combat.npc[hy].action_clock = w->tick + 1;
    step(w); /* 1st enraged attack flips immediately */
    CHECK("Enraged Hydra switches style every single attack (1-for-1)", h0->cur_style != s_after_enrage);

    /* Kill Hydra -> 2x Hydra bones + 2 main rolls + 1320 Slayer XP + Hydras task decrement + auto respawn */
    uint32_t sxp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER];
    uint16_t cnt0 = w->agents[0].slayer.count;
    w->combat.npc[hy].hp = 5;
    world_hero_add(w, hy, 0, 1000);
    world_out_hit(w, 0, WORLD_HIT_NPC, hy, w->tick + 1, 20);
    for (int t = 0; t < 15 && h0->boss_npc != WORLD_NONE32; t++) step(w);
    CHECK("Hydra killed, 2x Hydra bones dropped, 1320 Slayer XP & task decremented",
          h0->boss_npc == WORLD_NONE32 && count_all_ground_obj(w, 22786) == 2 && any_ground_loot(w, 0) >= 3 &&
          w->agents[0].p.xp_tenths[OSRS_SKILL_SLAYER] == sxp0 + 13200u && w->agents[0].slayer.count == cnt0 - 1);
    for (int t = 0; t < 20 && h0->boss_npc == WORLD_NONE32; t++) step(w);
    CHECK("Hydra auto-respawns in solo instance", h0->boss_npc != WORLD_NONE32 && w->combat.npc[h0->boss_npc].hp == 1100);

    /* Verify Hydra drop table yields Claw, Leather, Brimstone ring pieces (Eye/Fang/Heart), Tail, Thrownaxes, Knives, Jar, Pet */
    int claw = 0, leather = 0, eye = 0, fang = 0, heart = 0, tail = 0, axe = 0, knife = 0, jar = 0, pet = 0;
    uint16_t dt = OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_HYDRA_POISON)].drop_table;
    for (int trial = 0; trial < 20000; trial++) {
        WorldDrop drops[WORLD_DROP_CAP];
        WorldDropWhere wh = {0, 0, 0, 0, 0};
        WorldDropRng rng = {w->seed, (uint32_t)trial, 1, WORLD_RNG_DROP, 0};
        int k = world_drop_table(dt, wh, &rng, drops, 0, WORLD_DROP_CAP, 0);
        for (int j = 0; j < k; j++) {
            uint16_t o = drops[j].obj;
            if (o == 22966) claw++;
            else if (o == 22983) leather++;
            else if (o == 22973) eye++;
            else if (o == 22971) fang++;
            else if (o == 22969) heart++;
            else if (o == 22988) tail++;
            else if (o == 20849) axe++;
            else if (o == 22804) knife++;
            else if (o == 23064) jar++;
            else if (o == 22746) pet++;
        }
    }
    CHECK("Hydra drop table yields Claw, Leather, Eye, Fang, Heart, Tail, Thrownaxes, Knives, Jar, Ikkle Hydra",
          claw > 0 && leather > 0 && eye > 0 && fang > 0 && heart > 0 && tail > 0 && axe > 0 && knife > 0 && jar > 0 && pet > 0);
    world_destroy(w);
}

static void test_hydra_retrieval(void) {
    World* w = world_create(S, 4721, 1);
    WorldAgent* a = &w->agents[0];
    set_slayer_stats(w, 0, 99);
    give_slayer_task(w, 0, find_task_by_cid(WORLD_SLAYER_TASK_CID_HYDRAS), 5);
    world_agent_place(w, 0, 1355, 10259, 0);
    osrs_obj_inv_add(&a->inv, 560, 10);
    IN[0] = click_loc_cid(w, 1355, 10259, 0, WORLD_LOC_HYDRA_DOOR_1, 1);
    step(w);
    world_death_begin(w, 0);
    for (int t = 0; t < 20 && a->c.life == WORLD_LIFE_DYING; t++) step(w);
    CHECK("Hydra death respawns outside the instance", a->c.life == WORLD_LIFE_ALIVE &&
          !world_sb_hydras(w->combat.slayer_boss)[0].active && !world_sb_hydra_in_arena(a));
    CHECK("Hydra service stores the seven unprotected runes instead of a grave",
          w->combat.retrieval && w->combat.retrieval[0].service == WORLD_RETRIEVAL_HYDRA &&
          !w->combat.graves[0].n && w_inv_count(w, 0, 560) == 3);

    uint32_t npc = find_static_npc_near(8608, 1348, 10243);
    world_agent_place(w, 0, 1347, 10243, 0);
    WorldTarget collect = {.kind = WORLD_TARGET_NPC, .handle = npc, .type = 8608, .op = 3,
                           .tile = osrs_world_pack_tile(1348, 10243, 0)};
    uint16_t script = world_target_script(w, &collect, WORLD_TRIGGER_OP);
    CHECK("Collect routes to the Hydra service", script == WORLD_SCRIPT_SLAYER_BOSS);
    osrs_obj_inv_add(&a->inv, WORLD_OBJ_COINS, 99999);
    world_run_script(w, 0, script, &collect, 0);
    CHECK("Underpayment leaves coins and items untouched",
          w_inv_count(w, 0, WORLD_OBJ_COINS) == 99999 && w_inv_count(w, 0, 560) == 3);
    osrs_obj_inv_add(&a->inv, WORLD_OBJ_COINS, 100001);
    world_run_script(w, 0, script, &collect, 0);
    CHECK("Collect costs 100000 GP", w_inv_count(w, 0, WORLD_OBJ_COINS) == 100000 && w_inv_count(w, 0, 560) == 10);
    world_run_script(w, 0, script, &collect, 0);
    CHECK("Repeat Collect cannot charge or return items again",
          w_inv_count(w, 0, WORLD_OBJ_COINS) == 100000 && w_inv_count(w, 0, 560) == 10);

    world_agent_place(w, 0, 1356, 10259, 0);
    world_sb_hydra_enter(w, 0);
    world_slayer_boss_agent_logout(w, 0);
    CHECK("Hydra logout retains items", !w->combat.retrieval[0].n && w_inv_count(w, 0, 560) == 10);
    world_agent_place(w, 0, 1356, 10259, 0);
    world_sb_hydra_enter(w, 0);
    w_teleport(w, 0, osrs_world_pack_tile(1347, 10243, 0));
    CHECK("Carry bones that a subsequent ordinary death would send to the office", w_inv_add(w, 0, 526, 4));
    world_death_respawn(w, 0);
    CHECK("Death after teleport uses the ordinary grave", !w->combat.retrieval[0].n && w->combat.graves[0].n);
    const WorldGrave* grave = &w->combat.graves[0];
    uint32_t items = grave->n, expiry = grave->expire_tick;
    world_agent_place(w, 0, 1356, 10259, 0);
    world_sb_hydra_enter(w, 0);
    world_death_begin(w, 0);
    for (int t = 0; t < 20 && a->c.life == WORLD_LIFE_DYING; t++) step(w);
    CHECK("An all-protected Hydra death leaves the old grave alone", a->c.life == WORLD_LIFE_ALIVE &&
          !w->combat.retrieval[0].n && !w->combat.offices[0].n && grave->n == items && grave->expire_tick == expiry);
    world_destroy(w);
}

/* ---- 6. Determinism ---- */
static uint64_t run_determinism_trace(void) {
    World* w = world_create(S, 7777, 1);
    set_slayer_stats(w, 0, 99);
    give_slayer_task(w, 0, find_task_by_cid(WORLD_SLAYER_TASK_CID_HYDRAS), 5);
    world_agent_place(w, 0, 1355, 10259, 0);
    IN[0] = click_loc_cid(w, 1355, 10259, 0, WORLD_LOC_HYDRA_DOOR_1, 1);
    step(w);
    uint32_t hy = world_sb_hydras(w->combat.slayer_boss)[0].boss_npc;
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_ABYSSAL_WHIP;
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    IN[0] = (WorldInput){.handle = hy, .click = WORLD_CLICK_NPC, .op = 2};
    for (int t = 0; t < 40; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
    }
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_determinism(void) {
    printf("6. Determinism check\n");
    uint64_t h1 = run_determinism_trace();
    uint64_t h2 = run_determinism_trace();
    CHECK("Identical Slayer Boss encounters produce identical world_hash", h1 == h2 && h1 != 0);
}

int main(void) {
    boss_fixture_open();

    test_kraken();
    test_abyssal_sire();
    test_cerberus();
    test_thermy();
    test_alchemical_hydra();
    test_hydra_retrieval();
    test_determinism();

    boss_fixture_close();
    return osrs_test_summary();
}
