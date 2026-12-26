/* Headless E2E verification for the Midgame & Modern PvM Bosses Pack:
   Scurrius (solo/group), Obor, Bryophyta, Skotizo, Phantom Muspah, Amoxliatl,
   Demonic Gorillas, and Tormented Demons. */
#include "ocean/osrs/tests/world_boss_fixture.h"

static void run_loc(World* w, uint32_t agent, WorldLoc l, uint8_t op) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_MIDGAME_BOSS);
    world_run_script(w, agent, sc, &t, 0);
}

static void test_invariants_and_world_bin(void) {
    printf("-- Invariants, lazy alloc, and world.bin coverage (8 arenas)\n");
    C(sizeof(WorldAgent) == 1088);
    C(sizeof(WorldPlayer) == 232);
    World* w = world_create(S, 202, 2);
    C(w->midgame_boss == NULL);

    /* Entry, boss, and exit tiles open in world-ld4.bin for all 8 encounters */
    C(world_boss_tile_open(w, MIDGAME_SCURR_ENTRY_X, MIDGAME_SCURR_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_SCURR_BOSS_X, MIDGAME_SCURR_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_SCURR_EXIT_X, MIDGAME_SCURR_EXIT_Y, 0));

    C(world_boss_tile_open(w, MIDGAME_OBOR_ENTRY_X, MIDGAME_OBOR_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_OBOR_BOSS_X, MIDGAME_OBOR_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_OBOR_EXIT_X, MIDGAME_OBOR_EXIT_Y, 0));

    C(world_boss_tile_open(w, MIDGAME_BRYO_ENTRY_X, MIDGAME_BRYO_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_BRYO_BOSS_X, MIDGAME_BRYO_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_BRYO_EXIT_X, MIDGAME_BRYO_EXIT_Y, 0));

    C(world_boss_tile_open(w, MIDGAME_SKOT_ENTRY_X, MIDGAME_SKOT_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_SKOT_BOSS_X, MIDGAME_SKOT_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_SKOT_EXIT_X, MIDGAME_SKOT_EXIT_Y, 0));

    C(world_boss_tile_open(w, MIDGAME_MUSPAH_ENTRY_X, MIDGAME_MUSPAH_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_MUSPAH_BOSS_X, MIDGAME_MUSPAH_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_MUSPAH_EXIT_X, MIDGAME_MUSPAH_EXIT_Y, 0));

    C(world_boss_tile_open(w, MIDGAME_AMOX_ENTRY_X, MIDGAME_AMOX_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_AMOX_BOSS_X, MIDGAME_AMOX_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_AMOX_EXIT_X, MIDGAME_AMOX_EXIT_Y, 0));

    C(world_boss_tile_open(w, MIDGAME_DG_ENTRY_X, MIDGAME_DG_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_DG_BOSS_X, MIDGAME_DG_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_DG_EXIT_X, MIDGAME_DG_EXIT_Y, 0));

    C(world_boss_tile_open(w, MIDGAME_TD_ENTRY_X, MIDGAME_TD_ENTRY_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_TD_BOSS_X, MIDGAME_TD_BOSS_Y, 0));
    C(world_boss_tile_open(w, MIDGAME_TD_EXIT_X, MIDGAME_TD_EXIT_Y, 0));

    /* Static entry/exit locs verified in world-ld4.bin */
    C(find_loc_plane(w, MIDGAME_LOC_SCURRIUS_BARS, 3278, 9863, 3286, 9871, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_SCURRIUS_EXIT, 3284, 9863, 3292, 9871, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_SCURRIUS_FOOD_1, 3294, 9855, 3304, 9880, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_OBOR_GATE_R, 3090, 9828, 3100, 9838, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_OBOR_EXIT_R, 3088, 9810, 3096, 9820, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_BRYO_GATE, 3170, 9896, 3180, 9906, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_BRYO_EXIT, 3208, 9932, 3218, 9942, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_BRYO_LOGS, 3224, 9928, 3232, 9936, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_SKOTIZO_ALTAR, 1658, 10042, 1668, 10052, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_SKOTIZO_PORTAL, 2255, 5648, 2290, 5680, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_MUSPAH_ENTRY, 2896, 10332, 2908, 10344, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_MUSPAH_EXIT, 2856, 4254, 2864, 4262, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_DG_ROPE, 2124, 5642, 2134, 5652, 0).src != WORLD_NONE32);
    C(find_loc_plane(w, MIDGAME_LOC_TD_HOLE, 4056, 4462, 4066, 4470, 0).src != WORLD_NONE32);

    world_destroy(w);
}

static void test_scurrius(void) {
    printf("-- Scurrius (solo/group, prayers, falling rocks, giant rats, food piles, bone weapons)\n");
    World* w = world_create(S, 301, 2);
    world_spawn(w, 0, osrs_world_pack_tile(MIDGAME_SCURR_EXIT_X, MIDGAME_SCURR_EXIT_Y, 0));
    world_spawn(w, 1, osrs_world_pack_tile(MIDGAME_SCURR_EXIT_X, MIDGAME_SCURR_EXIT_Y, 0));
    max_agent(w, 0);
    max_agent(w, 1);

    /* Group entry via Broken bars op1 */
    WorldLoc bars = find_loc_plane(w, MIDGAME_LOC_SCURRIUS_BARS, 3278, 9863, 3286, 9871, 0);
    run_loc(w, 0, bars, 1);
    run_loc(w, 1, bars, 1);
    C(w->midgame_boss != NULL);
    C(w->midgame_boss->scurr_pub.active == 1);
    uint32_t pub_bi = w->midgame_boss->npcs[w->midgame_boss->scurr_pub.boss_slot].world_idx;
    C(world_npc_type(w, pub_bi) == MIDGAME_NPC_SCURRIUS_PUB);
    C(world_midgame_can_target(w, 0, pub_bi) && world_midgame_can_target(w, 1, pub_bi));

    /* Food pile heal via loc op1 */
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 50;
    WorldLoc food = find_loc_plane(w, MIDGAME_LOC_SCURRIUS_FOOD_1, 3294, 9855, 3304, 9880, 0);
    run_loc(w, 0, food, 1);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 70);
    C(w->midgame_boss->scurr_pub.food_heals == 1);

    /* Exit public lair via Sewage water */
    WorldLoc ex = find_loc_plane(w, MIDGAME_LOC_SCURRIUS_EXIT, 3284, 9863, 3292, 9871, 0);
    run_loc(w, 0, ex, 1);
    run_loc(w, 1, ex, 1);
    C(w->midgame_boss->scurr_pub.active == 0);

    /* Private solo instance via Broken bars op2 */
    run_loc(w, 0, bars, 2);
    uint8_t s0 = w->midgame_boss->solo_of[0];
    C(s0 != MIDGAME_NO_SLOT);
    MidgameSoloInstance* si = &w->midgame_boss->solo[s0];
    uint32_t bi = w->midgame_boss->npcs[si->boss_slot].world_idx;
    C(world_npc_type(w, bi) == MIDGAME_NPC_SCURRIUS_PRIV);
    C(w->combat.npc[bi].hp == MIDGAME_SCURR_MAX_HP);

    /* Test telegraphed projectiles (prayed vs unprayed) and Falling Ceiling Rocks (dodge vs hit) */
    equip_gear(w, 0, MIDGAME_OBJ_BONE_MACE, OSRS_OBJ_NONE, 0);
    w_teleport(w, 0, osrs_world_pack_tile(3297, 9867, 0));
    for (int t = 0; t < 40; t++) {
        heal_agent(w, 0);
        /* Match incoming projectile prayer on impact! */
        OsrsPrayer pr = OSRS_PRAYER_PROTECT_FROM_MELEE;
        for (int k = 0; k < 4; k++)
            if (si->scurr.proj[k].active && si->scurr.proj[k].land_tick == w->tick + 1u)
                pr = si->scurr.proj[k].style == ATTACK_STYLE_RANGED ? OSRS_PRAYER_PROTECT_FROM_MISSILES : OSRS_PRAYER_PROTECT_FROM_MAGIC;
        set_prayer(w, 0, pr);
        /* Dodge first falling rock, stand in second */
        if (si->scurr.rock_n && si->scurr.rock_tick == w->tick + 1u && si->scurr.rocks_dodged == 0)
            w_teleport(w, 0, osrs_world_pack_tile(3296, 9867, 0));
        step(w);
    }
    C(si->scurr.proj_blocked > 0);
    C(si->scurr.rocks_fired >= 2);
    C(si->scurr.rocks_dodged >= 1);
    C(si->scurr.rocks_hit >= 1);

    /* Verify Bone mace +10 ratbane bonus & Giant Rat 1-shot */
    int boosted = world_midgame_modify_hit(w, 0, bi, ATTACK_STYLE_MELEE, 20, 30);
    C(boosted == 30);

    /* Fight to kill Scurrius and verify Giant Rat adds + Big Bones drop */
    w_teleport(w, 0, osrs_world_pack_tile(3297, 9867, 0));
    int killed = 0, rat_oneshot = 0;
    for (int t = 0; t < 250; t++) {
        heal_agent(w, 0);
        if (si->scurr.boss_slot == MIDGAME_NO_SLOT) { killed = 1; break; }
        uint32_t target_idx = w->midgame_boss->npcs[si->scurr.boss_slot].world_idx;
        if (!rat_oneshot) {
            for (int r = 0; r < 4; r++) {
                if (si->scurr.rat_slot[r] != MIDGAME_NO_SLOT) {
                    uint32_t ri = w->midgame_boss->npcs[si->scurr.rat_slot[r]].world_idx;
                    C(world_midgame_modify_hit(w, 0, ri, ATTACK_STYLE_MELEE, 1, 20) == 15);
                    WorldHitOut rhit = {.damage = 15};
                    world_midgame_land_hit(w, 0, ri, &rhit);
                    rat_oneshot = 1;
                    break;
                }
            }
        }
        w_teleport(w, 0, osrs_world_pack_tile(3297, 9867, 0));
        if ((t % 4) == 0) attack_npc(0, target_idx);
        step(w);
    }
    C(killed == 1);
    C(si->scurr.rats_spawned >= 3);
    C(rat_oneshot == 1);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_BIG_BONES) >= 1);

    /* Roll 200 kills for Scurrius' spine drop table check */
    uint32_t spines = 0;
    uint32_t tile = osrs_world_pack_tile(3297, 9867, 0);
    for (int k = 0; k < 200; k++) {
        clear_ground_objs(w);
        w->event_used = 0;
        w->tick++;
        midgame_scurr_roll_loot(w, &si->scurr, 0, tile);
        spines += count_ground_obj(w, 0, MIDGAME_OBJ_SCURRIUS_SPINE);
    }
    C(spines >= 1);
    world_destroy(w);
}

static void test_obor_and_bryophyta(void) {
    printf("-- Obor (Giant key, knockback stomp, ranged slam) & Bryophyta (Mossy key, 3 Growthlings, immunity)\n");
    World* w = world_create(S, 302, 2);
    world_spawn(w, 0, osrs_world_pack_tile(MIDGAME_OBOR_EXIT_X, MIDGAME_OBOR_EXIT_Y, 0));
    world_spawn(w, 1, osrs_world_pack_tile(MIDGAME_BRYO_EXIT_X, MIDGAME_BRYO_EXIT_Y, 0));
    max_agent(w, 0);
    max_agent(w, 1);

    /* Obor refuses without Giant key */
    WorldLoc ogate = find_loc_plane(w, MIDGAME_LOC_OBOR_GATE_R, 3090, 9828, 3100, 9838, 0);
    run_loc(w, 0, ogate, 1);
    C(w->midgame_boss == NULL || w->midgame_boss->solo_of[0] == MIDGAME_NO_SLOT);

    /* Give Giant key -> enters and consumes key */
    osrs_obj_inv_add(&w->agents[0].inv, MIDGAME_OBJ_GIANT_KEY, 1);
    run_loc(w, 0, ogate, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MIDGAME_OBJ_GIANT_KEY) == 0);
    MidgameSoloInstance* osi = &w->midgame_boss->solo[w->midgame_boss->solo_of[0]];
    uint32_t obi = w->midgame_boss->npcs[osi->boss_slot].world_idx;
    C(w->combat.npc[obi].hp == MIDGAME_OBOR_MAX_HP);

    /* Adjacent for knockback stomp & ranged slam */
    w_teleport(w, 0, osrs_world_pack_tile(MIDGAME_OBOR_BOSS_X - 1, MIDGAME_OBOR_BOSS_Y, 0));
    for (int t = 0; t < 25; t++) {
        heal_agent(w, 0);
        if (w->agents[0].p.x != MIDGAME_OBOR_BOSS_X - 1 && t < 20)
            w_teleport(w, 0, osrs_world_pack_tile(MIDGAME_OBOR_BOSS_X - 1, MIDGAME_OBOR_BOSS_Y, 0));
        step(w);
    }
    C(osi->obor_knockbacks >= 1);
    C(osi->obor_ranged_slams >= 1);

    /* Kill Obor */
    equip_gear(w, 0, 4151, OSRS_OBJ_NONE, 0);
    for (int t = 0; t < 80 && osi->boss_slot != MIDGAME_NO_SLOT; t++) {
        heal_agent(w, 0);
        w_teleport(w, 0, osrs_world_pack_tile(MIDGAME_OBOR_BOSS_X - 1, MIDGAME_OBOR_BOSS_Y, 0));
        attack_npc(0, w->midgame_boss->npcs[osi->boss_slot].world_idx);
        step(w);
    }
    C(osi->boss_slot == MIDGAME_NO_SLOT);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_BIG_BONES) >= 1);

    /* Bryophyta refuses without Mossy key */
    WorldLoc bgate = find_loc_plane(w, MIDGAME_LOC_BRYO_GATE, 3170, 9896, 3180, 9906, 0);
    run_loc(w, 1, bgate, 1);
    C(w->midgame_boss->solo_of[1] == MIDGAME_NO_SLOT);

    osrs_obj_inv_add(&w->agents[1].inv, MIDGAME_OBJ_MOSSY_KEY, 1);
    run_loc(w, 1, bgate, 1);
    C(osrs_obj_inv_count(&w->agents[1].inv, MIDGAME_OBJ_MOSSY_KEY) == 0);
    MidgameSoloInstance* bsi = &w->midgame_boss->solo[w->midgame_boss->solo_of[1]];
    uint32_t bbi = w->midgame_boss->npcs[bsi->boss_slot].world_idx;
    C(w->combat.npc[bbi].hp == MIDGAME_BRYO_MAX_HP);

    /* Drop Bryophyta below 70% HP -> spawns 3 Growthlings and becomes IMMUNE */
    w->combat.npc[bbi].hp = 70;
    step(w);
    C(bsi->bryo_growth_alive == 3);
    C(world_midgame_modify_hit(w, 1, bbi, ATTACK_STYLE_MELEE, 25, 30) == 0);
    C(bsi->bryo_immune_hits == 1);

    /* Without axe/secateurs, Growthling stays at 1 HP */
    uint32_t g0 = w->midgame_boss->npcs[bsi->helper_slot[0]].world_idx;
    WorldHitOut big_hit = {.damage = 50};
    world_midgame_land_hit(w, 1, g0, &big_hit);
    C(w->combat.npc[g0].hp == 1);
    C(bsi->bryo_growth_alive == 3);

    /* Take Bronze axe from Bryophyta Logs loc -> now Growthlings die cleanly! */
    WorldLoc logs = find_loc_plane(w, MIDGAME_LOC_BRYO_LOGS, 3224, 9928, 3232, 9936, 0);
    run_loc(w, 1, logs, 1);
    C(osrs_obj_inv_count(&w->agents[1].inv, MIDGAME_OBJ_BRONZE_AXE) == 1);
    for (int g = 0; g < 3; g++) {
        uint32_t gi = w->midgame_boss->npcs[bsi->helper_slot[g]].world_idx;
        world_midgame_land_hit(w, 1, gi, &big_hit);
    }
    C(bsi->bryo_growth_alive == 0);
    C(world_midgame_modify_hit(w, 1, bbi, ATTACK_STYLE_MELEE, 25, 30) == 25);

    /* Kill Bryophyta */
    WorldHitOut lethal = {.damage = 200};
    world_midgame_land_hit(w, 1, bbi, &lethal);
    C(bsi->boss_slot == MIDGAME_NO_SLOT);
    C(count_ground_obj(w, 1, MIDGAME_OBJ_BIG_BONES) >= 1);

    /* Verify Hill giant club & Bryophyta's essence drop tables over 500 rolls */
    uint32_t clubs = 0, essences = 0;
    uint32_t t0 = osrs_world_pack_tile(MIDGAME_OBOR_ENTRY_X, MIDGAME_OBOR_ENTRY_Y, 0);
    uint32_t t1 = osrs_world_pack_tile(MIDGAME_BRYO_ENTRY_X, MIDGAME_BRYO_ENTRY_Y, 0);
    for (int k = 0; k < 500; k++) {
        clear_ground_objs(w);
        w->event_used = 0;
        w->tick++;
        midgame_roll_solo_loot(w, osi, t0);
        midgame_roll_solo_loot(w, bsi, t1);
        clubs += count_ground_obj(w, 0, MIDGAME_OBJ_HILL_GIANT_CLUB);
        essences += count_ground_obj(w, 1, MIDGAME_OBJ_BRYO_ESSENCE);
    }
    C(clubs >= 1);
    C(essences >= 1);
    world_destroy(w);
}

static void test_skotizo(void) {
    printf("-- Skotizo (Dark totem, 4 Awakened Altars, Arclight 1-shot, Demon Spawn/Ankou, 100%% shards+clue)\n");
    World* w = world_create(S, 303, 1);
    world_spawn(w, 0, osrs_world_pack_tile(MIDGAME_SKOT_EXIT_X, MIDGAME_SKOT_EXIT_Y, 0));
    max_agent(w, 0);

    WorldLoc altar = find_loc_plane(w, MIDGAME_LOC_SKOTIZO_ALTAR, 1658, 10042, 1668, 10052, 0);
    run_loc(w, 0, altar, 1);
    C(w->midgame_boss == NULL || w->midgame_boss->solo_of[0] == MIDGAME_NO_SLOT);

    osrs_obj_inv_add(&w->agents[0].inv, MIDGAME_OBJ_DARK_TOTEM, 1);
    run_loc(w, 0, altar, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MIDGAME_OBJ_DARK_TOTEM) == 0);
    MidgameSoloInstance* si = &w->midgame_boss->solo[w->midgame_boss->solo_of[0]];
    uint32_t bi = w->midgame_boss->npcs[si->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == MIDGAME_SKOT_MAX_HP);

    /* Wait for 2 Awakened Altars to awaken */
    for (int t = 0; t < 24; t++) { heal_agent(w, 0); step(w); }
    C(si->skot_altars_awakened >= 2);
    int active = midgame_skot_active_altars(si);
    C(active >= 2);

    /* Non-demonbane damage reduced by active altars */
    equip_gear(w, 0, 4151, OSRS_OBJ_NONE, 0);
    int d_whip = world_midgame_modify_hit(w, 0, bi, ATTACK_STYLE_MELEE, 20, 30);
    C(d_whip < 20);

    /* Arclight ONE-SHOTS Awakened Altar (100 dmg)! */
    equip_gear(w, 0, WORLD_OBJ_ARCLIGHT, OSRS_OBJ_NONE, 0);
    int a_idx = -1;
    for (int k = 0; k < 4; k++) if (si->helper_slot[k] != MIDGAME_NO_SLOT) { a_idx = k; break; }
    C(a_idx >= 0);
    uint32_t ai = w->midgame_boss->npcs[si->helper_slot[a_idx]].world_idx;
    int oneshot = world_midgame_modify_hit(w, 0, ai, ATTACK_STYLE_MELEE, 1, 30);
    C(oneshot == 100);
    WorldHitOut ahit = {.damage = 100};
    world_midgame_land_hit(w, 0, ai, &ahit);
    C(si->helper_slot[a_idx] == MIDGAME_NO_SLOT);
    C(si->skot_altars_oneshot == 1);

    /* Destroy remaining altars & verify full Arclight demonbane boost (+70%) */
    for (int k = 0; k < 4; k++)
        if (si->helper_slot[k] != MIDGAME_NO_SLOT)
            world_midgame_land_hit(w, 0, w->midgame_boss->npcs[si->helper_slot[k]].world_idx, &ahit);
    C(midgame_skot_active_altars(si) == 0);
    C(world_midgame_modify_hit(w, 0, bi, ATTACK_STYLE_MELEE, 20, 30) == 34);

    /* Below 50% HP summons Dark Ankou & Reanimated Demon Spawn */
    w->combat.npc[bi].hp = 200;
    step(w);
    C(si->skot_spawns_done == 1);
    C(si->skot_spawns_summoned >= 2);
    C(si->skot_ankou_slot != MIDGAME_NO_SLOT);

    /* Kill Skotizo -> guaranteed Infernal ashes, Ancient shards, Hard Clue */
    WorldHitOut lethal = {.damage = 500};
    world_midgame_land_hit(w, 0, bi, &lethal);
    C(si->boss_slot == MIDGAME_NO_SLOT);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_INFERNAL_ASHES) == 1);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_ANCIENT_SHARD) >= 1);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_CLUE_HARD) == 1);

    /* Roll 2000 kills -> verify Dark claw, Uncut onyx, Jar of darkness, Skotos */
    uint32_t claws = 0, onyx = 0, jars = 0, skotos = 0;
    uint32_t tile = osrs_world_pack_tile(MIDGAME_SKOT_ENTRY_X, MIDGAME_SKOT_ENTRY_Y, 0);
    for (int k = 0; k < 2000; k++) {
        clear_ground_objs(w);
        w->event_used = 0;
        w->tick++;
        midgame_roll_solo_loot(w, si, tile);
        claws += count_ground_obj(w, 0, MIDGAME_OBJ_DARK_CLAW);
        onyx += count_ground_obj(w, 0, MIDGAME_OBJ_UNCUT_ONYX);
        jars += count_ground_obj(w, 0, MIDGAME_OBJ_JAR_OF_DARKNESS);
        skotos += count_ground_obj(w, 0, MIDGAME_OBJ_PET_SKOTOS);
    }
    C(claws >= 1);
    C(onyx >= 1);
    C(jars >= 1);
    C(skotos >= 1);

    /* Exit via corner Portal */
    WorldLoc portal = find_loc_plane(w, MIDGAME_LOC_SKOTIZO_PORTAL, 2255, 5648, 2290, 5680, 0);
    run_loc(w, 0, portal, 1);
    C(w->midgame_boss->solo_of[0] == MIDGAME_NO_SLOT);
    C(w->agents[0].p.x == MIDGAME_SKOT_EXIT_X);
    world_destroy(w);
}

static void test_phantom_muspah(void) {
    printf("-- Phantom Muspah (Ranged/Melee switch, Spikes, Teleport, 75 HP Smite/Sapphire/Corruption Shield, Venator shard)\n");
    World* w = world_create(S, 304, 1);
    world_spawn(w, 0, osrs_world_pack_tile(MIDGAME_MUSPAH_EXIT_X, MIDGAME_MUSPAH_EXIT_Y, 0));
    max_agent(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SECRETSOFTHENORTH].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SECRETSOFTHENORTH].endstate);

    WorldLoc entry = find_loc_plane(w, MIDGAME_LOC_MUSPAH_ENTRY, 2896, 10332, 2908, 10344, 0);
    run_loc(w, 0, entry, 1);
    MidgameSoloInstance* si = &w->midgame_boss->solo[w->midgame_boss->solo_of[0]];
    uint32_t bi = w->midgame_boss->npcs[si->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == MIDGAME_MUSPAH_MAX_HP);
    C(si->muspah_phase == MUSPAH_PHASE_RANGED);

    /* 100 dmg triggers Ranged -> Melee form switch + spike */
    WorldHitOut h100 = {.damage = 100};
    world_midgame_land_hit(w, 0, bi, &h100);
    C(si->muspah_phase == MUSPAH_PHASE_MELEE);
    C(world_npc_type(w, bi) == MIDGAME_NPC_MUSPAH_MELEE);
    C(si->muspah_spike_n >= 1);
    C(si->muspah_switches == 1);

    /* Standing on spike deals damage */
    uint32_t hp_before = (uint32_t)w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    step(w);
    C((uint32_t)w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < hp_before);
    C(si->muspah_spikes_hit >= 1);
    /* Move off spike */
    w_teleport(w, 0, osrs_world_pack_tile(MIDGAME_MUSPAH_ENTRY_X - 2, MIDGAME_MUSPAH_ENTRY_Y, 0));

    /* Drop to <= 550 HP -> Teleport phase */
    WorldHitOut h200 = {.damage = 200};
    world_midgame_land_hit(w, 0, bi, &h200);
    C(si->muspah_phase == MUSPAH_PHASE_TELEPORT);
    C(world_npc_type(w, bi) == MIDGAME_NPC_MUSPAH_TELEPORT);
    for (int t = 0; t < 21; t++) { heal_agent(w, 0); step(w); }
    C(si->muspah_phase == MUSPAH_PHASE_RANGED);

    /* Drop to < 127 HP -> Prayer Shield phase (75 HP shield!) */
    WorldHitOut h474 = {.damage = 474};
    world_midgame_land_hit(w, 0, bi, &h474);
    C(w->combat.npc[bi].hp == 126);
    C(si->muspah_phase == MUSPAH_PHASE_SHIELD);
    C(si->muspah_shield == MIDGAME_MUSPAH_SHIELD_HP);
    C(world_npc_type(w, bi) == MIDGAME_NPC_MUSPAH_SHIELD);

    /* Normal hit without Smite/Sapphire deals 0 shield dmg & 0 HP dmg */
    set_prayer(w, 0, OSRS_PRAYER_COUNT);
    equip_gear(w, 0, 11785, 9144, 100);
    (void)world_midgame_modify_hit(w, 0, bi, ATTACK_STYLE_RANGED, 40, 50);
    WorldHitOut h40 = {.damage = 40};
    world_midgame_land_hit(w, 0, bi, &h40);
    C(si->muspah_shield == MIDGAME_MUSPAH_SHIELD_HP);
    C(w->combat.npc[bi].hp == 126);

    /* Smite damages Prayer Shield */
    set_prayer(w, 0, OSRS_PRAYER_SMITE);
    (void)world_midgame_modify_hit(w, 0, bi, ATTACK_STYLE_RANGED, 40, 50);
    world_midgame_land_hit(w, 0, bi, &h40);
    C(si->muspah_shield == 65);
    C(si->muspah_shield_smite_dmg == 10);

    /* Corruption DoT drains Prayer Shield */
    C(world_muspah_apply_corruption(w, 0) == 1);
    for (int t = 0; t < 10; t++) {
        heal_agent(w, 0);
        set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MISSILES);
        w_teleport(w, 0, osrs_world_pack_tile(MIDGAME_MUSPAH_ENTRY_X - 3, MIDGAME_MUSPAH_ENTRY_Y, 0));
        step(w);
    }
    C(si->muspah_shield_corrupt_dmg >= 10);

    /* Sapphire bolts (e) proc + Smite finishes Prayer Shield -> Post-Shield Final phase! */
    equip_gear(w, 0, 11785, 9240, 100);
    set_prayer(w, 0, OSRS_PRAYER_SMITE);
    for (int t = 0; t < 30 && si->muspah_phase == MUSPAH_PHASE_SHIELD; t++) {
        w->tick++;
        (void)world_midgame_modify_hit(w, 0, bi, ATTACK_STYLE_RANGED, 20, 40);
        WorldHitOut h20 = {.damage = 20};
        world_midgame_land_hit(w, 0, bi, &h20);
    }
    C(si->muspah_shield == 0);
    C(si->muspah_shield_sapphire_procs >= 1);
    C(si->muspah_phase == MUSPAH_PHASE_FINAL);
    C(world_npc_type(w, bi) == MIDGAME_NPC_MUSPAH_FINAL);

    /* Finish Muspah -> Ancient essence + Charged ice */
    WorldHitOut h200f = {.damage = 200};
    world_midgame_land_hit(w, 0, bi, &h200f);
    C(si->boss_slot == MIDGAME_NO_SLOT);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_ANCIENT_ESSENCE) >= 540);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_CHARGED_ICE) == 1);

    /* Roll 500 kills -> Venator shard & Ancient icon */
    uint32_t vshards = 0, icons = 0;
    uint32_t tile = osrs_world_pack_tile(MIDGAME_MUSPAH_ENTRY_X, MIDGAME_MUSPAH_ENTRY_Y, 0);
    for (int k = 0; k < 500; k++) {
        clear_ground_objs(w);
        w->event_used = 0;
        w->tick++;
        midgame_roll_solo_loot(w, si, tile);
        vshards += count_ground_obj(w, 0, MIDGAME_OBJ_VENATOR_SHARD);
        icons += count_ground_obj(w, 0, MIDGAME_OBJ_ANCIENT_ICON);
    }
    C(vshards >= 1);
    C(icons >= 1);

    /* Exit via inner crevice */
    WorldLoc ex = find_loc_plane(w, MIDGAME_LOC_MUSPAH_EXIT, 2856, 4254, 2864, 4262, 0);
    run_loc(w, 0, ex, 1);
    C(w->midgame_boss->solo_of[0] == MIDGAME_NO_SLOT);
    world_destroy(w);
}

static void test_amoxliatl(void) {
    printf("-- Amoxliatl (Unstable Ice Blocks shatter/detonate, Falling Icicles, Glacial temotli, Pendant of Ates)\n");
    World* w = world_create(S, 305, 1);
    world_spawn(w, 0, osrs_world_pack_tile(MIDGAME_AMOX_EXIT_X, MIDGAME_AMOX_EXIT_Y, 0));
    max_agent(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_HEARTOFDARKNESS].progress, OSRS_QUEST_DEFS[OSRS_QUEST_HEARTOFDARKNESS].endstate);

    C(world_amoxliatl_enter(w, 0) == 1);
    MidgameSoloInstance* si = &w->midgame_boss->solo[w->midgame_boss->solo_of[0]];
    uint32_t bi = w->midgame_boss->npcs[si->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == MIDGAME_AMOX_MAX_HP);

    /* Wait for Falling Icicle (dodge 1st, get hit by 2nd) and 1st wave of Unstable Ice Blocks */
    for (int t = 0; t < 45; t++) {
        heal_agent(w, 0);
        set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MAGIC);
        if (si->amox_icicle_active && si->amox_icicle_tick == w->tick + 1u && si->amox_icicles_dodged == 0)
            w_teleport(w, 0, osrs_world_pack_tile(MIDGAME_AMOX_ENTRY_X - 1, MIDGAME_AMOX_ENTRY_Y, 0));
        if (si->amox_ice_alive == 3 && si->amox_icicles_hit >= 1) break;
        step(w);
    }
    C(si->amox_icicles_fired >= 2);
    C(si->amox_icicles_dodged >= 1);
    C(si->amox_icicles_hit >= 1);
    C(si->amox_ice_alive == 3);

    /* Shatter 2 ice blocks with Melee (Glacial temotli) -> 1-shot! Let 3rd detonate & heal Amoxliatl! */
    equip_gear(w, 0, MIDGAME_OBJ_GLACIAL_TEMOTLI, OSRS_OBJ_NONE, 0);
    w->combat.npc[bi].hp = 400;
    for (int k = 0; k < 2; k++) {
        uint32_t ii = w->midgame_boss->npcs[si->helper_slot[k]].world_idx;
        int d = world_midgame_modify_hit(w, 0, ii, ATTACK_STYLE_MELEE, 0, 20);
        C(d == 10);
        WorldHitOut h10 = {.damage = 10};
        world_midgame_land_hit(w, 0, ii, &h10);
    }
    C(si->amox_blocks_shattered == 2);
    C(si->amox_ice_alive == 1);

    /* Let remaining ice block detonate -> damages player and heals Amoxliatl +15 HP */
    for (int t = 0; t < 12 && si->amox_ice_alive > 0; t++) step(w);
    C(si->amox_blocks_detonated == 1);
    C(w->combat.npc[bi].hp == 415);

    /* Kill Amoxliatl -> Frozen tear + drop table check */
    WorldHitOut lethal = {.damage = 600};
    world_midgame_land_hit(w, 0, bi, &lethal);
    C(si->boss_slot == MIDGAME_NO_SLOT);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_FROZEN_TEAR) >= 40);

    uint32_t temotli = 0, pendant = 0;
    uint32_t tile = osrs_world_pack_tile(MIDGAME_AMOX_ENTRY_X, MIDGAME_AMOX_ENTRY_Y, 0);
    for (int k = 0; k < 500; k++) {
        clear_ground_objs(w);
        w->event_used = 0;
        w->tick++;
        midgame_roll_solo_loot(w, si, tile);
        temotli += count_ground_obj(w, 0, MIDGAME_OBJ_GLACIAL_TEMOTLI);
        pendant += count_ground_obj(w, 0, MIDGAME_OBJ_PENDANT_OF_ATES);
    }
    C(temotli >= 1);
    C(pendant >= 1);
    world_destroy(w);
}

static void test_demonic_gorillas_and_tormented_demons(void) {
    printf("-- Demonic Gorillas (50-dmg overhead, 3-miss style switch, boulder, Zenyte) & Tormented Demons (Fire Shield, punish window, Synapse/Claw)\n");
    World* w = world_create(S, 306, 2);
    world_spawn(w, 0, osrs_world_pack_tile(MIDGAME_DG_EXIT_X, MIDGAME_DG_EXIT_Y, 0));
    world_spawn(w, 1, osrs_world_pack_tile(MIDGAME_TD_EXIT_X, MIDGAME_TD_EXIT_Y, 0));
    max_agent(w, 0);
    max_agent(w, 1);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_MONKEYMADNESS2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_MONKEYMADNESS2].endstate);
    osrs_quest_var_set(w->agents[1].quest, OSRS_QUEST_DEFS[OSRS_QUEST_WHILEGUTHIXSLEEPS].progress, OSRS_QUEST_DEFS[OSRS_QUEST_WHILEGUTHIXSLEEPS].endstate);

    /* --- Demonic Gorilla --- */
    WorldLoc rope = find_loc_plane(w, MIDGAME_LOC_DG_ROPE, 2124, 5642, 2134, 5652, 0);
    run_loc(w, 0, rope, 1);
    MidgameSoloInstance* dsi = &w->midgame_boss->solo[w->midgame_boss->solo_of[0]];
    uint32_t dbi = w->midgame_boss->npcs[dsi->boss_slot].world_idx;
    C(w->combat.npc[dbi].hp == MIDGAME_DG_MAX_HP);
    C(dsi->dg_protect_style == ATTACK_STYLE_MELEE);

    /* Melee blocked by Protect from Melee overhead */
    C(world_midgame_modify_hit(w, 0, dbi, ATTACK_STYLE_MELEE, 30, 40) == 0);

    /* 50 Ranged damage switches overhead to Ranged (NPC 7145) */
    int d_rng = world_midgame_modify_hit(w, 0, dbi, ATTACK_STYLE_RANGED, 50, 50);
    C(d_rng == 50);
    WorldHitOut h50 = {.damage = 50};
    world_midgame_land_hit(w, 0, dbi, &h50);
    C(dsi->dg_protect_style == ATTACK_STYLE_RANGED);
    C(dsi->dg_prayer_switches == 1);
    C(world_npc_type(w, dbi) == MIDGAME_NPC_DG_RANGED);
    C(world_midgame_modify_hit(w, 0, dbi, ATTACK_STYLE_RANGED, 30, 40) == 0);

    /* Pray correctly for 3 consecutive zero-damage attacks -> Gorilla switches attack style! */
    uint8_t first_style = dsi->dg_atk_style;
    for (int t = 0; t < 40; t++) {
        heal_agent(w, 0);
        OsrsPrayer pr = dsi->dg_atk_style == ATTACK_STYLE_MELEE ? OSRS_PRAYER_PROTECT_FROM_MELEE
                      : dsi->dg_atk_style == ATTACK_STYLE_RANGED ? OSRS_PRAYER_PROTECT_FROM_MISSILES
                                                                 : OSRS_PRAYER_PROTECT_FROM_MAGIC;
        set_prayer(w, 0, pr);
        /* Dodge boulder when fired */
        if (dsi->dg_boulder_active && dsi->dg_boulder_tick == w->tick + 1u)
            w_teleport(w, 0, osrs_world_pack_tile(MIDGAME_DG_ENTRY_X + 1, MIDGAME_DG_ENTRY_Y, 0));
        step(w);
    }
    C(dsi->dg_style_switches >= 1);
    C(dsi->dg_atk_style != first_style || dsi->dg_style_switches >= 2);
    /* Force a non-melee style and verify boulder fires and dodges */
    dsi->dg_atk_style = ATTACK_STYLE_RANGED;
    dsi->dg_nonmelee_count = 2;
    dsi->action_clock = w->tick;
    step(w);
    C(dsi->dg_boulder_active == 1);
    C(dsi->dg_boulders_fired >= 1);
    w_teleport(w, 0, osrs_world_pack_tile(dsi->dg_boulder_x + 1u, dsi->dg_boulder_y, 0));
    step_n(w, 4);
    C(dsi->dg_boulders_dodged >= 1);

    /* Kill Gorilla -> Malicious ashes */
    WorldHitOut lethal = {.damage = 500};
    world_midgame_land_hit(w, 0, dbi, &lethal);
    C(dsi->boss_slot == MIDGAME_NO_SLOT);
    C(count_ground_obj(w, 0, MIDGAME_OBJ_MALICIOUS_ASHES) == 1);

    /* --- Tormented Demon --- */
    WorldLoc hole = find_loc_plane(w, MIDGAME_LOC_TD_HOLE, 4056, 4462, 4066, 4470, 0);
    run_loc(w, 1, hole, 1);
    MidgameSoloInstance* tsi = &w->midgame_boss->solo[w->midgame_boss->solo_of[1]];
    uint32_t tbi = w->midgame_boss->npcs[tsi->boss_slot].world_idx;
    C(w->combat.npc[tbi].hp == MIDGAME_TD_MAX_HP);
    C(tsi->td_shield_active == 1);
    C(world_npc_type(w, tbi) == MIDGAME_NPC_TD_SHIELD);

    /* Fire Shield reduces non-demonbane (20 -> 16), demonbane pierces (+70%: 20 -> 34) */
    equip_gear(w, 1, 11785, 9144, 100);
    C(world_midgame_modify_hit(w, 1, tbi, ATTACK_STYLE_RANGED, 20, 40) == 16);
    equip_gear(w, 1, 29591, 892, 100); /* Scorching bow */
    C(world_midgame_modify_hit(w, 1, tbi, ATTACK_STYLE_RANGED, 20, 40) == 34);

    /* 150 damage in Ranged switches TD protection prayer to Ranged */
    WorldHitOut h150 = {.damage = 150};
    world_midgame_land_hit(w, 1, tbi, &h150);
    C(tsi->td_protect_style == ATTACK_STYLE_RANGED);
    C(tsi->td_prayer_switches == 1);
    C(world_midgame_modify_hit(w, 1, tbi, ATTACK_STYLE_RANGED, 30, 40) == 0);

    /* Wait 25 ticks -> Bind + Fire-Bomb AoE + Shield Drop (100% accuracy punish window!) + Style Switch */
    for (int t = 0; t < 30; t++) {
        heal_agent(w, 1);
        set_prayer(w, 1, OSRS_PRAYER_PROTECT_FROM_MELEE);
        if (!tsi->td_shield_active) break;
        step(w);
    }
    C(tsi->td_shield_active == 0);
    C(tsi->td_shield_drops >= 1);
    C(tsi->td_bombs_fired >= 1);
    C(tsi->td_style_switches >= 1);
    C(world_npc_type(w, tbi) == MIDGAME_NPC_TD_UNSHIELDED);

    /* 100% accuracy punish hit during shield-drop window turns a 0-roll into heavy punish damage! */
    equip_gear(w, 1, WORLD_OBJ_EMBERLIGHT, OSRS_OBJ_NONE, 0);
    int punish = world_midgame_modify_hit(w, 1, tbi, ATTACK_STYLE_MELEE, 0, 40);
    C(punish >= 25);
    C(tsi->td_punish_hits == 1);

    /* Dodge Fire-Bomb AoE */
    w_teleport(w, 1, osrs_world_pack_tile(MIDGAME_TD_ENTRY_X + 2, MIDGAME_TD_ENTRY_Y, 0));
    step_n(w, 4);
    C(tsi->td_bombs_dodged >= 1);

    /* Kill TD -> Infernal ashes */
    WorldHitOut lethal_td = {.damage = 700};
    world_midgame_land_hit(w, 1, tbi, &lethal_td);
    C(tsi->boss_slot == MIDGAME_NO_SLOT);
    C(count_ground_obj(w, 1, MIDGAME_OBJ_INFERNAL_ASHES) == 1);

    /* Roll 3000 kills -> Zenyte shard, Ballista parts, Tormented synapse, Burning claw */
    uint32_t zen = 0, limbs = 0, spring = 0, lframe = 0, syn = 0, bclaw = 0;
    uint32_t tdg = osrs_world_pack_tile(MIDGAME_DG_ENTRY_X, MIDGAME_DG_ENTRY_Y, 0);
    uint32_t ttd = osrs_world_pack_tile(MIDGAME_TD_ENTRY_X, MIDGAME_TD_ENTRY_Y, 0);
    for (int k = 0; k < 3000; k++) {
        clear_ground_objs(w);
        w->event_used = 0;
        w->tick++;
        midgame_roll_solo_loot(w, dsi, tdg);
        midgame_roll_solo_loot(w, tsi, ttd);
        zen += count_ground_obj(w, 0, MIDGAME_OBJ_ZENYTE_SHARD);
        limbs += count_ground_obj(w, 0, MIDGAME_OBJ_BALLISTA_LIMBS);
        spring += count_ground_obj(w, 0, MIDGAME_OBJ_BALLISTA_SPRING);
        lframe += count_ground_obj(w, 0, MIDGAME_OBJ_LIGHT_FRAME);
        syn += count_ground_obj(w, 1, MIDGAME_OBJ_TORMENTED_SYNAPSE);
        bclaw += count_ground_obj(w, 1, MIDGAME_OBJ_BURNING_CLAW);
    }
    C(zen >= 1);
    C(limbs >= 1);
    C(spring >= 1);
    C(lframe >= 1);
    C(syn >= 1);
    C(bclaw >= 1);
    world_destroy(w);
}

static uint64_t run_determinism(uint64_t seed) {
    World* w = world_create(S, seed, 8);
    for (uint32_t a = 0; a < 8; a++) {
        world_spawn(w, a, osrs_world_pack_tile(3222, 3222, 0));
        max_agent(w, a);
        equip_gear(w, a, 4151, OSRS_OBJ_NONE, 0);
    }
    osrs_obj_inv_add(&w->agents[1].inv, MIDGAME_OBJ_GIANT_KEY, 1);
    osrs_obj_inv_add(&w->agents[2].inv, MIDGAME_OBJ_MOSSY_KEY, 1);
    osrs_obj_inv_add(&w->agents[3].inv, MIDGAME_OBJ_DARK_TOTEM, 1);

    C(world_scurrius_enter(w, 0, 1) == 1);
    C(world_obor_enter(w, 1) == 1);
    C(world_bryophyta_enter(w, 2) == 1);
    C(world_skotizo_enter(w, 3) == 1);
    osrs_quest_var_set(w->agents[4].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SECRETSOFTHENORTH].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SECRETSOFTHENORTH].endstate);
    osrs_quest_var_set(w->agents[5].quest, OSRS_QUEST_DEFS[OSRS_QUEST_HEARTOFDARKNESS].progress, OSRS_QUEST_DEFS[OSRS_QUEST_HEARTOFDARKNESS].endstate);
    osrs_quest_var_set(w->agents[6].quest, OSRS_QUEST_DEFS[OSRS_QUEST_MONKEYMADNESS2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_MONKEYMADNESS2].endstate);
    osrs_quest_var_set(w->agents[7].quest, OSRS_QUEST_DEFS[OSRS_QUEST_WHILEGUTHIXSLEEPS].progress, OSRS_QUEST_DEFS[OSRS_QUEST_WHILEGUTHIXSLEEPS].endstate);
    C(world_muspah_enter(w, 4) == 1);
    C(world_amoxliatl_enter(w, 5) == 1);
    C(world_demonic_gorilla_enter(w, 6) == 1);
    C(world_tormented_demon_enter(w, 7) == 1);

    struct WorldMidgameBoss* mb = w->midgame_boss;
    for (int t = 0; t < 30; t++) {
        for (uint32_t a = 0; a < 8; a++) {
            heal_agent(w, a);
            if ((t % 4) == 0 && mb->solo_of[a] != MIDGAME_NO_SLOT) {
                uint8_t bs = mb->solo[mb->solo_of[a]].boss_slot;
                if (bs != MIDGAME_NO_SLOT) attack_npc(a, mb->npcs[bs].world_idx);
            }
        }
        step(w);
    }
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_determinism(void) {
    printf("-- Bit-exact determinism (all 8 encounters simultaneously)\n");
    uint64_t h1 = run_determinism(0xDEADBEEF1234ull);
    uint64_t h2 = run_determinism(0xDEADBEEF1234ull);
    uint64_t h3 = run_determinism(0xDEADBEEF1235ull);
    C(h1 == h2 && h1 != h3 && h1 != 0);
}

int main(void) {
    boss_fixture_open();

    test_invariants_and_world_bin();
    test_scurrius();
    test_obor_and_bryophyta();
    test_skotizo();
    test_phantom_muspah();
    test_amoxliatl();
    test_demonic_gorillas_and_tormented_demons();
    test_determinism();

    boss_fixture_close();
    return osrs_test_summary();
}
