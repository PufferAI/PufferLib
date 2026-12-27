/* Headless E2E verification for Theatre of Blood (world_raid_tob.h):
   Priest in Peril gate, solo full clear across all 6 rooms (Maiden crabs/blood, Bloat LOS/sleep/stomp,
   Nylocas waves/style-immunity/Vasilias reflect, Sotetseg prayer-disable/maze, Xarpus exhumeds/acid/screech,
   Verzik P1 Dawnbringer+pillars + P2 bounce/crabs/Athanatos/reds + P3 webs/yellows/green/tornadoes),
   Supply Chests, Monumental Reward Vault 10k purple/weight/pet distribution, 4-man & 5-man scaling,
   spectator cage revive, shared Red Death Ball, full party wipe, clean teardown, and byte-exact determinism. */
#include "ocean/osrs/tests/world_raid_fixture.h"

static void prepare_tob_agent(World* w, uint32_t agent) {
    max_agent(w, agent);
    unlock_quest(w, agent, OSRS_QUEST_PRIESTINPERIL);
    world_agent_place(w, agent, TOB_LOBBY_X, TOB_LOBBY_Y, 0);
}

static int count_tob_npcs(const World* w, int room, uint8_t role) {
    int n = 0;
    for (int i = 0; i < TOB_MAX_NPCS; i++)
        if (w->tob->npcs[i].active && w->tob->npcs[i].room == room && (role == 0 || w->tob->npcs[i].role == role)) n++;
    return n;
}

/* ---- 1. Priest in Peril Entry Gate & Agent Size ---- */

static void test_tob_entry_gate(void) {
    printf("== test_tob_entry_gate ==\n");
    C(sizeof(WorldAgent) == 1088);
    World* w = world_create(S, 101, 1);
    max_agent(w, 0);
    world_agent_place(w, 0, TOB_LOBBY_X, TOB_LOBBY_Y, 0);
    WorldLoc ent = find_loc_plane(w, TOB_LOC_ENTRANCE, 3670, 3210, 3685, 3225, 0);
    C(ent.src != WORLD_NONE32);

    /* Refused without Priest in Peril */
    C(osrs_quest_status(w->agents[0].quest, OSRS_QUEST_PRIESTINPERIL) != OSRS_QUEST_DONE);
    run_loc(w, 0, ent, 1);
    C(w->tob == NULL);
    C(w->agents[0].p.x == TOB_LOBBY_X && w->agents[0].p.y == TOB_LOBBY_Y);

    /* Allowed with Priest in Peril completed */
    unlock_quest(w, 0, OSRS_QUEST_PRIESTINPERIL);
    run_loc(w, 0, ent, 1);
    C(w->tob != NULL);
    C(w->tob->current_room == TOB_MAIDEN);
    C(w->agents[0].p.x == TOB_ROOMS[TOB_MAIDEN].land_x && w->agents[0].p.y == TOB_ROOMS[TOB_MAIDEN].land_y);

    tob_teardown(w);
    C(w->tob == NULL);
    C(w->agents[0].p.x == TOB_LOBBY_EXIT_X && w->agents[0].p.y == TOB_LOBBY_EXIT_Y);
    world_destroy(w);
}

/* ---- 2. Full Solo Raid Across ALL 6 Rooms + Supply Chests + Vault ---- */

static void test_tob_full_solo_raid(void) {
    printf("== test_tob_full_solo_raid ==\n");
    World* w = world_create(S, 202, 1);
    prepare_tob_agent(w, 0);
    WorldLoc ent = find_loc_plane(w, TOB_LOC_ENTRANCE, 3670, 3210, 3685, 3225, 0);
    run_loc(w, 0, ent, 1);
    C(w->tob != NULL);

    /* === ROOM 1: THE MAIDEN OF SUGADINTI === */
    printf("  [1/6] Maiden of Sugadinti...\n");
    WorldLoc m_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3184, 4444, 3186, 4449, 0);
    C(m_bar.src != WORLD_NONE32);
    run_loc(w, 0, m_bar, 1);
    C(w->tob->room_flags[TOB_MAIDEN] & TOB_ROOM_STARTED);
    WorldTobNpc* maiden = &w->tob->npcs[w->tob->maiden.boss_slot];
    C(maiden->active && maiden->max_hp == 2625); /* 75% of 3500 solo */

    /* Stand still on Maiden attack to trigger blood splat heal + prayer drain */
    world_agent_place(w, 0, 3172, 4446, 0);
    w->combat.npc[maiden->world_idx].hp = 2500;
    int pr_before = w->agents[0].p.current[OSRS_SKILL_PRAYER];
    for (int t = 0; t < 8; t++) {
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 50) w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
    }
    C(w->tob != NULL && w->tob->maiden.splat_heals > 0);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] < pr_before);

    /* Trigger 70% Nylocas Matomenos spawn, verify freeze & kill, then kill Maiden */
    equip_weapon(w, 0, 22324, OSRS_OBJ_NONE, 0); /* Ghrazi rapier */
    w->combat.npc[maiden->world_idx].hp = 1800;
    step(w);
    C(w->tob->maiden.phase == 1 && maiden->npc_id == TOB_NPC_MAIDEN_70);
    C(count_tob_npcs(w, TOB_MAIDEN, 2) >= 2);
    WorldTobNpc* crab = tob_find_npc(w, TOB_MAIDEN, 2);
    C(crab != NULL);
    /* Freeze crab via land_hit freeze parameter and verify it does not move */
    int cx0 = w->npcs[crab->world_idx].x, cy0 = w->npcs[crab->world_idx].y;
    world_tob_land_hit(w, 0, crab->world_idx, 10, 20, 0);
    C(crab->freeze_until > w->tick);
    step_n(w, 4);
    C(w->npcs[crab->world_idx].x == cx0 && w->npcs[crab->world_idx].y == cy0);
    /* Finish Maiden through 50% and 30% phases (dodging splats and clearing crabs) */
    for (int t = 0; t < 300 && !(w->tob->room_flags[TOB_MAIDEN] & TOB_ROOM_COMPLETE); t++) {
        restore_raid_vitals(w, 0);
        world_agent_place(w, 0, 3168, (uint32_t)(4444 + (t % 6)), 0);
        for (int i = 0; i < TOB_MAX_NPCS; i++)
            if (w->tob->npcs[i].active && w->tob->npcs[i].room == TOB_MAIDEN && w->tob->npcs[i].role >= 2)
                world_tob_land_hit(w, 0, w->tob->npcs[i].world_idx, w->combat.npc[w->tob->npcs[i].world_idx].hp, 0, 0);
        if (w->combat.npc[maiden->world_idx].hp > 40) w->combat.npc[maiden->world_idx].hp -= 35;
        attack_npc(0, maiden->world_idx);
        step(w);
    }
    C(w->tob->room_flags[TOB_MAIDEN] & TOB_ROOM_COMPLETE);
    C(w->tob->maiden.phase == 3);
    C(w->tob->party[0].points == 5); /* 3 base + 2 Maiden MVP */
    C(w->tob->party[0].supply_pts == 40);

    /* === ROOM 2: PESTILENT BLOAT + SUPPLY CHEST 1 === */
    printf("  [2/6] Pestilent Bloat + Supply Chest 1...\n");
    WorldLoc m_exit = find_loc_plane(w, TOB_LOC_WALKWAY_EXIT, 3174, 4420, 3179, 4424, 0);
    C(m_exit.src != WORLD_NONE32);
    run_loc(w, 0, m_exit, 1);
    C(w->tob->current_room == TOB_BLOAT);

    WorldLoc b_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3303, 4445, 3305, 4450, 0);
    C(b_bar.src != WORLD_NONE32);
    run_loc(w, 0, b_bar, 1);
    WorldTobNpc* bloat = &w->tob->npcs[w->tob->bloat.boss_slot];
    C(bloat->active && bloat->max_hp == 1500); /* 75% of 2000 */

    /* Stand in LOS of Bloat (west lane while Bloat walks north from SW) -> LOS flies hit */
    world_agent_place(w, 0, 3290, 4448, 0);
    step_n(w, 3);
    C(w->tob->bloat.los_hits > 0);

    /* Hide on opposite side of central pillar -> no LOS hit */
    uint32_t los_before = w->tob->bloat.los_hits;
    world_agent_place(w, 0, 3301, 4447, 0);
    step_n(w, 2);
    C(w->tob->bloat.los_hits == los_before);

    /* Verify awake damage reduction (50%) vs sleep vulnerable window (100%) */
    int awake_dmg = world_tob_modify_hit(w, 0, bloat->world_idx, ATTACK_STYLE_MELEE, 40, 40);
    C(awake_dmg == 20);
    for (int t = 0; t < 40 && !w->tob->bloat.sleeping; t++) { restore_raid_vitals(w, 0); step(w); }
    C(w->tob->bloat.sleeping == 1);
    int sleep_dmg = world_tob_modify_hit(w, 0, bloat->world_idx, ATTACK_STYLE_MELEE, 40, 40);
    C(sleep_dmg == 40);

    /* Stand adjacent to Bloat on wake-up -> triggers wake-up Stomp! */
    WorldNpc* bn = &w->npcs[bloat->world_idx];
    world_agent_place(w, 0, (uint32_t)(bn->x > 3288 ? bn->x - 1 : bn->x + 5), bn->y, 0);
    for (int t = 0; t < 20 && w->tob->bloat.sleeping; t++) { restore_raid_vitals(w, 0); step(w); }
    C(w->tob->bloat.stomp_hits > 0);

    /* Kill Bloat */
    world_tob_land_hit(w, 0, bloat->world_idx, w->combat.npc[bloat->world_idx].hp, 0, 0);
    C(w->tob->room_flags[TOB_BLOAT] & TOB_ROOM_COMPLETE);

    /* Cross west barrier and use Supply Chest 1 */
    WorldLoc b_west = find_loc_plane(w, TOB_LOC_BARRIER, 3286, 4445, 3288, 4450, 0);
    C(b_west.src != WORLD_NONE32);
    run_loc(w, 0, b_west, 1);
    C(w->agents[0].p.x == 3275 && w->agents[0].p.y == 4447);
    WorldLoc sup1 = find_loc_plane(w, TOB_LOC_REWARD_CHEST, 3272, 4447, 3276, 4451, 0);
    C(sup1.src != WORLD_NONE32);
    int pts_before = w->tob->party[0].supply_pts;
    run_loc(w, 0, sup1, 1);
    C(w->tob->party[0].supply_pts < pts_before);
    C(w_inv_count(w, 0, TOB_OBJ_BREW_4) >= 1 && w_inv_count(w, 0, TOB_OBJ_RESTORE_4) >= 1 &&
      w_inv_count(w, 0, TOB_OBJ_STAMINA_4) >= 1 && w_inv_count(w, 0, TOB_OBJ_MANTA_RAY) >= 1);
    C(world_tob_buy_supply(w, 0, 3) == 1 && w_inv_count(w, 0, TOB_OBJ_SEA_TURTLE) >= 1);

    /* === ROOM 3: NYLOCAS VASILIAS === */
    printf("  [3/6] Nylocas Vasilias...\n");
    WorldLoc b_exit = find_loc_plane(w, TOB_LOC_WALKWAY_EXIT, 3268, 4446, 3270, 4449, 0);
    C(b_exit.src != WORLD_NONE32);
    run_loc(w, 0, b_exit, 1);
    C(w->tob->current_room == TOB_NYLOCAS);
    C(count_tob_npcs(w, TOB_NYLOCAS, 3) == 4); /* 4 pillars up */

    WorldLoc n_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3294, 4254, 3297, 4256, 0);
    C(n_bar.src != WORLD_NONE32);
    run_loc(w, 0, n_bar, 1);

    /* Verify strict style immunity on wave Nylocas and clear all waves */
    step_n(w, 3);
    WorldTobNpc* nadd = tob_find_npc(w, TOB_NYLOCAS, 2);
    C(nadd != NULL);
    uint8_t nstyle = tob_nylo_style_of_id(nadd->npc_id);
    uint8_t wrong_style = (uint8_t)((nstyle + 1) % 3);
    C(world_tob_modify_hit(w, 0, nadd->world_idx, wrong_style, 20, 20) == 0);
    C(world_tob_modify_hit(w, 0, nadd->world_idx, nstyle, 20, 20) == 20);

    for (int t = 0; t < 150 && !w->tob->nylo.boss_spawned; t++) {
        restore_raid_vitals(w, 0);
        for (int i = 0; i < TOB_MAX_NPCS; i++) {
            WorldTobNpc* tn = &w->tob->npcs[i];
            if (tn->active && tn->room == TOB_NYLOCAS && tn->role == 2)
                world_tob_land_hit(w, 0, tn->world_idx, w->combat.npc[tn->world_idx].hp, 0, 0);
        }
        step(w);
    }
    C(w->tob->nylo.boss_spawned == 1);
    WorldTobNpc* vasilias = &w->tob->npcs[w->tob->nylo.boss_slot];
    C(vasilias->active && vasilias->max_hp == 1875); /* 75% of 2500 */

    /* Test style reflection on wrong style + 10-tick style switch */
    uint8_t st0 = w->tob->nylo.boss_style;
    int hp_before = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    int ref_d = world_tob_modify_hit(w, 0, vasilias->world_idx, (st0 + 1) % 3, 25, 25);
    C(ref_d == 0 && w->tob->nylo.reflect_hits > 0 && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < hp_before);
    step_n(w, 11);
    C(w->tob->nylo.boss_style != st0);

    /* Kill Vasilias */
    world_tob_land_hit(w, 0, vasilias->world_idx, w->combat.npc[vasilias->world_idx].hp, 0, 0);
    C(w->tob->room_flags[TOB_NYLOCAS] & TOB_ROOM_COMPLETE);

    /* === ROOM 4: SOTETSEG === */
    printf("  [4/6] Sotetseg...\n");
    WorldLoc n_exit = find_loc_plane(w, TOB_LOC_WALKWAY_EXIT, 3302, 4274, 3304, 4277, 0);
    C(n_exit.src != WORLD_NONE32);
    run_loc(w, 0, n_exit, 1);
    C(w->tob->current_room == TOB_SOTETSEG);

    WorldLoc s_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3277, 4306, 3282, 4308, 0);
    C(s_bar.src != WORLD_NONE32);
    run_loc(w, 0, s_bar, 1);
    WorldTobNpc* sote = &w->tob->npcs[w->tob->sote.boss_slot];
    C(sote->active && sote->max_hp == 3000); /* 75% of 4000 */

    /* Verify unprayed orb disables protection prayer */
    w->agents[0].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MAGIC;
    world_tob_on_npc_hit_agent(w, 0, sote->world_idx, 20);
    C(w->agents[0].c.prayers_on == 0 && w->tob->party[0].prayer_disable_until > w->tick);

    /* Trigger 66% Shadow Realm Maze -> verify plane 3 + safe tile API + off-path damage + clear */
    w->combat.npc[sote->world_idx].hp = 1900;
    step(w);
    C(w->tob->sote.maze_active == 1 && w->agents[0].plane == 3);
    C(world_tob_sotetseg_safe_tile(w, 3354 + w->tob->sote.maze_cols[0], 4310) == 1);
    /* Step off safe tile -> takes maze damage */
    int wrong_col = (w->tob->sote.maze_cols[1] + 2) % 14;
    restore_raid_vitals(w, 0);
    int mhp0 = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    world_agent_place(w, 0, (uint32_t)(3354 + wrong_col), 4311, 3);
    world_tob_moved(w, 0, 3354 + w->tob->sote.maze_cols[0], 4310);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < mhp0);
    /* Walk safe path to north end -> clears maze & returns to plane 0 */
    for (int r = 1; r < 15 && w->tob->sote.maze_active; r++) {
        world_agent_place(w, 0, (uint32_t)(3354 + w->tob->sote.maze_cols[r]), (uint32_t)(4310 + r), 3);
        world_tob_moved(w, 0, 3354 + w->tob->sote.maze_cols[r - 1], 4309 + r);
    }
    C(!w->tob->sote.maze_active && w->agents[0].plane == 0 && w->tob->sote.mazes_cleared == 1);

    /* Trigger 33% Maze and clear via Shadow Realm Exit portal 33037 */
    w->combat.npc[sote->world_idx].hp = 900;
    step(w);
    C(w->tob->sote.maze_active == 1 && w->agents[0].plane == 3);
    WorldLoc sh_exit = find_loc_plane(w, TOB_LOC_SHADOW_EXIT, 3355, 4328, 3360, 4331, 3);
    C(sh_exit.src != WORLD_NONE32);
    run_loc(w, 0, sh_exit, 1);
    C(!w->tob->sote.maze_active && w->agents[0].plane == 0 && w->tob->sote.mazes_cleared == 2);

    /* Kill Sotetseg */
    world_tob_land_hit(w, 0, sote->world_idx, w->combat.npc[sote->world_idx].hp, 0, 0);
    C(w->tob->room_flags[TOB_SOTETSEG] & TOB_ROOM_COMPLETE);

    /* === ROOM 5: XARPUS + SUPPLY CHEST 2 + DAWNBRINGER === */
    printf("  [5/6] Xarpus + Supply Chest 2 + Dawnbringer...\n");
    WorldLoc s_exit = find_loc_plane(w, TOB_LOC_WALKWAY_EXIT, 3278, 4292, 3281, 4295, 0);
    C(s_exit.src != WORLD_NONE32);
    run_loc(w, 0, s_exit, 1);
    C(w->tob->current_room == TOB_XARPUS && w->agents[0].plane == 1);

    /* Supply Chest 2 in Xarpus south vestibule */
    WorldLoc sup2 = find_loc_plane(w, TOB_LOC_REWARD_CHEST, 3169, 4375, 3173, 4379, 1);
    C(sup2.src != WORLD_NONE32);
    run_loc(w, 0, sup2, 1);

    WorldLoc x_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3168, 4378, 3172, 4380, 1);
    C(x_bar.src != WORLD_NONE32);
    run_loc(w, 0, x_bar, 1);
    WorldTobNpc* xarpus = &w->tob->npcs[w->tob->xarpus.boss_slot];
    C(xarpus->active && xarpus->max_hp == 3750); /* 75% of 5000 */
    C(w->tob->xarpus.phase == 1 && !xarpus->attackable);

    /* P1 Exhumeds: stand on active exhumed to block heal */
    for (int t = 0; t < 80 && w->tob->xarpus.phase == 1; t++) {
        restore_raid_vitals(w, 0);
        for (int e = 0; e < 4; e++)
            if (w->tob->xarpus.exhumed[e].active) {
                world_agent_place(w, 0, (uint32_t)w->tob->xarpus.exhumed[e].x, (uint32_t)w->tob->xarpus.exhumed[e].y, 1);
                break;
            }
        step(w);
    }
    C(w->tob->xarpus.phase == 2 && xarpus->attackable && w->tob->xarpus.exhumed_blocked > 0);

    /* P2 Acid Spit: verify acid tile spawns & poisons player */
    world_agent_place(w, 0, 3165, 4383, 1);
    step_n(w, 6);
    C(w->tob->xarpus.acid_tiles > 0 && w->agents[0].c.toxin == WORLD_TOXIN_POISON);

    /* P3 Screech: drop to <= 22.5% HP, verify stare retaliation from stared quadrant vs safe quadrant */
    w->combat.npc[xarpus->world_idx].hp = 700;
    step(w);
    C(w->tob->xarpus.phase == 3);
    static const int16_t QPOS[4][2] = {{3174, 4391}, {3174, 4382}, {3165, 4382}, {3165, 4391}};
    int q = w->tob->xarpus.stare_quad;
    restore_raid_vitals(w, 0);
    world_agent_place(w, 0, (uint32_t)QPOS[q][0], (uint32_t)QPOS[q][1], 1);
    int xhp0 = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    world_tob_modify_hit(w, 0, xarpus->world_idx, ATTACK_STYLE_MELEE, 30, 30);
    C(w->tob->xarpus.screech_counters == 1 && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < xhp0);
    /* Safe quadrant does NOT counter */
    int safe_q = (q + 2) & 3;
    world_agent_place(w, 0, (uint32_t)QPOS[safe_q][0], (uint32_t)QPOS[safe_q][1], 1);
    world_tob_modify_hit(w, 0, xarpus->world_idx, ATTACK_STYLE_MELEE, 30, 30);
    C(w->tob->xarpus.screech_counters == 1);

    /* Kill Xarpus, pass north barrier, grab Dawnbringer from Skeleton 32741 */
    world_tob_land_hit(w, 0, xarpus->world_idx, w->combat.npc[xarpus->world_idx].hp, 0, 0);
    C(w->tob->room_flags[TOB_XARPUS] & TOB_ROOM_COMPLETE);
    WorldLoc x_nbar = find_loc_plane(w, TOB_LOC_BARRIER, 3168, 4394, 3172, 4396, 1);
    C(x_nbar.src != WORLD_NONE32);
    run_loc(w, 0, x_nbar, 1);
    WorldLoc skel = find_loc_plane(w, TOB_LOC_SKELETON_WEAPON, 3169, 4395, 3173, 4399, 1);
    C(skel.src != WORLD_NONE32);
    run_loc(w, 0, skel, 1);
    C(w_inv_count(w, 0, TOB_OBJ_DAWNBRINGER) == 1);

    /* === ROOM 6: VERZIK VITUR (P1, P2, P3) === */
    printf("  [6/6] Verzik Vitur (P1 -> P2 -> P3)...\n");
    WorldLoc x_exit = find_loc_plane(w, TOB_LOC_XARPUS_EXIT, 3167, 4398, 3172, 4401, 1);
    C(x_exit.src != WORLD_NONE32);
    run_loc(w, 0, x_exit, 1);
    C(w->tob->current_room == TOB_VERZIK && w->agents[0].plane == 0);
    C(count_tob_npcs(w, TOB_VERZIK, 4) == 4); /* 4 P1 pillars */

    /* Talk to Verzik to start P1 */
    WorldTobNpc* verzik = &w->tob->npcs[w->tob->verzik.boss_slot];
    run_npc_op(w, 0, verzik->world_idx, verzik->npc_id, 1);
    C(w->tob->verzik.phase == 1 && verzik->npc_id == TOB_NPC_VERZIK_P1 && verzik->max_hp == 1500);

    /* Non-Dawnbringer hits capped at 10 melee / 3 ranged */
    equip_weapon(w, 0, 22325, OSRS_OBJ_NONE, 0);
    C(world_tob_modify_hit(w, 0, verzik->world_idx, ATTACK_STYLE_MELEE, 50, 50) == 10);
    C(world_tob_modify_hit(w, 0, verzik->world_idx, ATTACK_STYLE_RANGED, 50, 50) == 3);

    /* Dawnbringer Pulsate spec blasts 75..150 guaranteed! */
    equip_weapon(w, 0, TOB_OBJ_DAWNBRINGER, OSRS_OBJ_NONE, 0);
    w->agents[0].p.special_energy = 100;
    C(world_spec_clickable(&w->agents[0]) == 1);
    world_spec_click_w(w, 0);
    int spec_d = world_tob_modify_hit(w, 0, verzik->world_idx, ATTACK_STYLE_MAGIC, 10, 20);
    C(spec_d >= 75 && spec_d <= 150 && w->tob->verzik.dawnbringer_specs == 1 && w->agents[0].p.special_energy == 65);

    /* Hide behind SW pillar (3160..3162, 4307..4309) at (3161, 4305) -> shielded from 137 blast! */
    restore_raid_vitals(w, 0);
    world_agent_place(w, 0, 3161, 4305, 0);
    step_n(w, 15);
    C(w->tob->verzik.pillar_blocks >= 1 && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);

    /* Finish P1 -> transitions to P2 & strips Dawnbringer */
    world_tob_land_hit(w, 0, verzik->world_idx, w->combat.npc[verzik->world_idx].hp, 0, 0);
    C(w->tob->verzik.phase == 2 && w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
    verzik = &w->tob->npcs[w->tob->verzik.boss_slot];
    C(verzik->npc_id == TOB_NPC_VERZIK_P2 && verzik->max_hp == 2625);

    /* P2: Test Melee Bounce knockback, Athanatos poison instant kill, 35% Red Nylos */
    restore_raid_vitals(w, 0);
    world_agent_place(w, 0, 3168, 4310, 0); /* adjacent to Verzik P2 (3167..3169, 4311..4313) */
    step_n(w, 5);
    C(w->tob != NULL && w->tob->verzik.bounce_hits > 0 && w->agents[0].p.y < 4310);

    for (int t = 0; t < 16; t++) { restore_raid_vitals(w, 0); step(w); }
    WorldTobNpc* ath = tob_find_npc(w, TOB_VERZIK, 5);
    C(ath != NULL);
    equip_weapon(w, 0, 12899, OSRS_OBJ_NONE, 0); /* Trident of the swamp (venom) */
    world_tob_land_hit(w, 0, ath->world_idx, 1, 0, 0);
    C(!ath->active); /* Instantly killed by venom weapon! */

    /* Drop P2 to <= 35% -> Red Nylocas Matomenos spawn */
    w->combat.npc[verzik->world_idx].hp = 800;
    step(w);
    C(w->tob->verzik.reds_spawned == 1 && count_tob_npcs(w, TOB_VERZIK, 6) == 2);

    /* Finish P2 -> transitions to P3 */
    world_tob_land_hit(w, 0, verzik->world_idx, w->combat.npc[verzik->world_idx].hp, 0, 0);
    C(w->tob->verzik.phase == 3);
    verzik = &w->tob->npcs[w->tob->verzik.boss_slot];
    C(verzik->npc_id == TOB_NPC_VERZIK_P3 && verzik->max_hp == 2625);

    /* P3: Exercise special cycle (Crabs -> Webs -> Yellow Pools -> Green Ball) + 20% Enrage Tornadoes */
    for (int t = 0; t < 160; t++) {
        restore_raid_vitals(w, 0);
        if (w->tob->verzik.yellow_active && w->tob->verzik.yellow_n > 0)
            world_agent_place(w, 0, (uint32_t)w->tob->verzik.yellow_x[0], (uint32_t)w->tob->verzik.yellow_y[0], 0);
        step(w);
    }
    C(w->tob->verzik.web_roots > 0);
    C(w->tob->verzik.yellow_saves > 0);

    /* Trigger 20% Enrage Tornadoes and let tornado touch player to verify Verzik heal */
    w->combat.npc[verzik->world_idx].hp = 400;
    step(w);
    C(w->tob->verzik.enraged == 1 && w->tob->verzik.tornado_slots[0] != TOB_NO_SLOT);
    WorldTobNpc* tor = &w->tob->npcs[w->tob->verzik.tornado_slots[0]];
    world_agent_place(w, 0, w->npcs[tor->world_idx].x, w->npcs[tor->world_idx].y, 0);
    step_n(w, 2);
    C(w->tob->verzik.tornado_heals > 0);

    /* Kill Verzik P3! */
    world_tob_land_hit(w, 0, verzik->world_idx, w->combat.npc[verzik->world_idx].hp, 0, 0);
    C(w->tob->room_flags[TOB_VERZIK] & TOB_ROOM_COMPLETE);
    C(w->tob->rooms_cleared == 6);
    C(w->tob->party[0].points == 32); /* 18 base + 14 all MVPs solo */

    /* === MONUMENTAL TREASURE VAULT === */
    printf("  [Vault] Monumental Treasure Room...\n");
    WorldLoc v_exit = find_loc_plane(w, TOB_LOC_XARPUS_EXIT, 3166, 4320, 3170, 4323, 0);
    C(v_exit.src != WORLD_NONE32);
    run_loc(w, 0, v_exit, 1);
    C(w->tob->current_room == TOB_VAULT && w->tob->loot_rolled == 1);
    C(w->tob->party[0].loot_n >= 1);

    /* Claim reward chest 33016 */
    WorldLoc chest = find_loc_plane(w, TOB_LOC_REWARD_CHEST, 3224, 4310, 3246, 4332, 0);
    C(chest.src != WORLD_NONE32);
    run_loc(w, 0, chest, 1);
    C(w->tob->party[0].looted == 1);

    /* Exit via Teleport Crystal 32996 -> clean teardown */
    WorldLoc crys = find_loc_plane(w, TOB_LOC_VAULT_CRYSTAL, 3244, 4313, 3248, 4317, 0);
    C(crys.src != WORLD_NONE32);
    run_loc(w, 0, crys, 1);
    C(w->tob == NULL);
    C(w->agents[0].p.x == TOB_LOBBY_EXIT_X && w->agents[0].p.y == TOB_LOBBY_EXIT_Y);
    world_destroy(w);
}

/* ---- 3. 4-Man & 5-Man Scaling, Team Mechanics, Spectator Cage & Full Wipe ---- */

static void test_tob_4man_party_and_wipe(void) {
    printf("== test_tob_4man_party_and_wipe ==\n");
    /* First verify 5-man 100% scaling */
    World* w5 = world_create(S, 305, 5);
    WorldLoc ent = find_loc_plane(w5, TOB_LOC_ENTRANCE, 3670, 3210, 3685, 3225, 0);
    for (uint32_t a = 0; a < 5; a++) {
        prepare_tob_agent(w5, a);
        run_loc(w5, a, ent, 1);
    }
    WorldLoc m_bar5 = find_loc_plane(w5, TOB_LOC_BARRIER, 3184, 4444, 3186, 4449, 0);
    run_loc(w5, 0, m_bar5, 1);
    C(w5->tob->party_n == 5 && w5->tob->npcs[w5->tob->maiden.boss_slot].max_hp == 3500);
    tob_teardown(w5);
    world_destroy(w5);

    /* 4-man party run testing 87.5% HP scaling, spectator cage revive, shared Death Ball, team maze, wipe */
    World* w = world_create(S, 304, 4);
    for (uint32_t a = 0; a < 4; a++) {
        prepare_tob_agent(w, a);
        run_loc(w, a, ent, 1);
    }
    WorldLoc m_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3184, 4444, 3186, 4449, 0);
    run_loc(w, 0, m_bar, 1);
    WorldTobNpc* maiden = &w->tob->npcs[w->tob->maiden.boss_slot];
    C(w->tob->party_n == 4 && maiden->max_hp == 3062); /* 87.5% of 3500 */

    /* Agent 3 dies in Maiden -> spectator cage, raid continues! */
    enum { WHIP = 4151 };
    C(w_inv_add(w, 3, WHIP, 4));
    world_boss_damage_agent(w, 3, 200, WORLD_NONE32, 1);
    step_n(w, 10);
    C(w->tob != NULL && w->tob->party[3].dead == 1 && w->tob->party[3].deaths == 1);
    C(w_inv_count(w, 3, WHIP) == 4 && !w->combat.retrieval);
    C(w->agents[3].p.x == TOB_ROOMS[TOB_MAIDEN].cage_x && w->agents[3].p.y == TOB_ROOMS[TOB_MAIDEN].cage_y);

    /* Remaining 3 finish Maiden -> Agent 3 revived! */
    world_tob_land_hit(w, 0, maiden->world_idx, w->combat.npc[maiden->world_idx].hp, 0, 0);
    C(w->tob->party[3].dead == 0);

    /* Advance straight to Sotetseg to test 4-man shared Red Death Ball & multiplayer Maze */
    tob_land_party(w, TOB_SOTETSEG);
    WorldLoc s_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3277, 4306, 3282, 4308, 0);
    run_loc(w, 0, s_bar, 1);
    WorldTobNpc* sote = &w->tob->npcs[w->tob->sote.boss_slot];
    C(sote->max_hp == 3500); /* 87.5% of 4000 */

    /* Stack all 4 players together on (3279, 4315) and trigger Red Death Ball (10th attack) */
    for (uint32_t a = 0; a < 4; a++) {
        restore_raid_vitals(w, a);
        world_agent_place(w, a, 3279, 4315, 0);
    }
    w->tob->sote.attack_count = 9;
    w->tob->sote.next_attack = w->tick;
    step_n(w, 8);
    C(w->tob->sote.death_balls_shared == 1);
    /* Shared damage for 4-man = (70 + 15*4) / 4 = 32 each -> all 4 survive! */
    for (uint32_t a = 0; a < 4; a++) C(w->agents[a].p.current[OSRS_SKILL_HITPOINTS] < 99 && w->tob->party[a].dead == 0);

    /* 4-man Shadow Realm Maze: 1 player on plane 3, 3 players on plane 0 */
    w->combat.npc[sote->world_idx].hp = 2000;
    step(w);
    C(w->tob->sote.maze_active == 1);
    int on_p3 = 0, on_p0 = 0;
    for (uint32_t a = 0; a < 4; a++) {
        if (w->agents[a].plane == 3) on_p3++;
        else if (w->agents[a].plane == 0) on_p0++;
    }
    C(on_p3 == 1 && on_p0 == 3);

    /* Full 4-man party wipe -> clean teardown & return to Ver Sinhaza! */
    C(w_inv_add(w, 0, WHIP, 4) && w_inv_add(w, 0, TOB_OBJ_DAWNBRINGER, 1));
    C(wb_put(&w->banks[0], WORLD_OBJ_COINS, 100000) == WB_OK);
    for (uint32_t a = 0; a < 4 && w->tob != NULL; a++) {
        world_boss_damage_agent(w, a, 200, WORLD_NONE32, 1);
        step_n(w, 10);
    }
    C(w->tob == NULL);
    for (uint32_t a = 0; a < 4; a++)
        C(w->agents[a].p.x == TOB_LOBBY_EXIT_X && w->agents[a].p.y == TOB_LOBBY_EXIT_Y);
    C(wb_count(&w->banks[0], WORLD_OBJ_COINS) == 100000 && !w_inv_count(w, 0, TOB_OBJ_DAWNBRINGER));
    C(w->combat.retrieval && !w->combat.graves[0].n && !w->combat.graves[3].n);
    for (uint32_t a = 0; a < 4; a++) {
        WorldRetrieval* r = &w->combat.retrieval[a];
        if (a == 0 || a == 3) {
            C(w_inv_count(w, a, WHIP) == 3 && r->service == WORLD_RETRIEVAL_TOB);
            C(r->fee == 100000 && r->n == 1 && r->obj[0] == WHIP && r->count[0] == 1);
        } else {
            C(!r->n && !r->fee);
        }
    }
    WorldLoc south = find_loc_plane(w, TOB_LOC_GRAVESTONE, 3657, 3215, 3657, 3215, 0);
    WorldLoc north = find_loc_plane(w, TOB_LOC_GRAVESTONE, 3657, 3223, 3657, 3223, 0);
    C(south.src != WORLD_NONE32 && north.src != WORLD_NONE32);
    run_loc(w, 3, south, 1);
    C(w_inv_count(w, 3, WHIP) == 3 && w->combat.retrieval[3].fee == 100000);
    run_loc(w, 0, north, 1);
    C(w_inv_count(w, 0, WHIP) == 4 && !wb_count(&w->banks[0], WORLD_OBJ_COINS));
    C(w_inv_add(w, 3, WORLD_OBJ_COINS, 100000));
    run_loc(w, 3, south, 1);
    C(w_inv_count(w, 3, WHIP) == 4 && !w_inv_count(w, 3, WORLD_OBJ_COINS));
    world_destroy(w);
}

/* ---- 4. Monumental Chest 10,000-Trial Purple, Weight & Pet Distribution ---- */

static void test_tob_loot_distribution(void) {
    printf("== test_tob_loot_distribution ==\n");
    World* w = world_create(S, 404, 1);
    prepare_tob_agent(w, 0);
    WorldLoc ent = find_loc_plane(w, TOB_LOC_ENTRANCE, 3670, 3210, 3685, 3225, 0);
    run_loc(w, 0, ent, 1);

    const int N = 10000;
    int purples = 0, pets = 0;
    int u_avernic = 0, u_scythe = 0, u_rapier = 0, u_sang = 0, u_just = 0;
    for (int i = 0; i < N; i++) {
        w->tob->loot_rolled = 0;
        w->tob->party[0].points = 32; /* deathless solo max */
        w->tob->party[0].loot_n = 0;
        w->tob->party[0].received_unique = 0;
        w->tob->party[0].received_pet = 0;
        tob_roll_vault_loot(w);
        if (w->tob->party[0].received_unique) {
            purples++;
            uint16_t u = w->tob->party[0].loot_obj[0];
            if (u == TOB_OBJ_AVERNIC_HILT) u_avernic++;
            else if (u == TOB_OBJ_SCYTHE_UNCHARGED) u_scythe++;
            else if (u == TOB_OBJ_GHRAZI_RAPIER) u_rapier++;
            else if (u == TOB_OBJ_SANGUINESTI) u_sang++;
            else if (u == TOB_OBJ_JUSTICIAR_FACE || u == TOB_OBJ_JUSTICIAR_CHEST || u == TOB_OBJ_JUSTICIAR_LEGS) u_just++;
        } else {
            C(w->tob->party[0].loot_n >= 3);
        }
        if (w->tob->party[0].received_pet) pets++;
    }
    printf("  10k deathless: purples=%d (%.2f%%, exp 10.99%%) pets=%d avernic=%d just=%d rapier=%d sang=%d scythe=%d\n",
           purples, 100.0 * purples / N, pets, u_avernic, u_just, u_rapier, u_sang, u_scythe);
    C(purples >= 980 && purples <= 1220); /* 1/9.1 = 10.99% */
    C(u_avernic > u_just && u_just > u_scythe && u_scythe >= 25);
    C(u_rapier >= 60 && u_sang >= 60);
    C(pets >= 5 && pets <= 35);

    /* Death-penalized raid (50% points) halves purple rate */
    int pen_purples = 0;
    for (int i = 0; i < N; i++) {
        w->tob->loot_rolled = 0;
        w->tob->party[0].points = 16; /* 50% of max */
        w->tob->party[0].loot_n = 0;
        w->tob->party[0].received_unique = 0;
        w->tob->party[0].received_pet = 0;
        tob_roll_vault_loot(w);
        if (w->tob->party[0].received_unique) pen_purples++;
    }
    printf("  10k 50%%-pts: purples=%d (%.2f%%, exp ~5.49%%)\n", pen_purples, 100.0 * pen_purples / N);
    C(pen_purples >= 450 && pen_purples <= 650);

    tob_teardown(w);
    world_destroy(w);
}

/* ---- 5. Determinism ---- */

static uint64_t run_tob_det_trace(uint64_t seed) {
    World* w = world_create(S, seed, 2);
    WorldLoc ent = find_loc_plane(w, TOB_LOC_ENTRANCE, 3670, 3210, 3685, 3225, 0);
    for (uint32_t a = 0; a < 2; a++) {
        prepare_tob_agent(w, a);
        run_loc(w, a, ent, 1);
    }
    WorldLoc m_bar = find_loc_plane(w, TOB_LOC_BARRIER, 3184, 4444, 3186, 4449, 0);
    run_loc(w, 0, m_bar, 1);
    equip_weapon(w, 0, 22325, OSRS_OBJ_NONE, 0);
    equip_weapon(w, 1, 22324, OSRS_OBJ_NONE, 0);
    WorldTobNpc* maiden = &w->tob->npcs[w->tob->maiden.boss_slot];
    world_agent_place(w, 0, 3168, 4446, 0);
    world_agent_place(w, 1, 3168, 4447, 0);
    for (int t = 0; t < 40; t++) {
        attack_npc(0, maiden->world_idx);
        attack_npc(1, maiden->world_idx);
        step(w);
    }
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_tob_determinism(void) {
    printf("== test_tob_determinism ==\n");
    uint64_t h1 = run_tob_det_trace(2026);
    uint64_t h2 = run_tob_det_trace(2026);
    uint64_t h3 = run_tob_det_trace(2027);
    C(h1 == h2 && h1 != h3);
    printf("  det hash=0x%016llx\n", (unsigned long long)h1);
}

int main(void) {
    raid_fixture_open(WORLD_SCRIPT_TOB);
    test_tob_entry_gate();
    test_tob_full_solo_raid();
    test_tob_4man_party_and_wipe();
    test_tob_loot_distribution();
    test_tob_determinism();
    return raid_fixture_close();
}
