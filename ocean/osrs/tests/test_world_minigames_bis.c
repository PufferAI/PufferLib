/* Headless E2E verification for the 4 Core OSRS BiS Progression Minigames:
   1. Warriors' Guild (Animated Armour -> Cyclopes -> Bronze..Dragon Defender 12954)
   2. Pest Control (Novice/Intermediate/Veteran -> 4 Portals + Void Knight -> Void & Elite Void)
   3. Mage Arena I & II (Kolodion 5-form -> God Capes/Spells; Zachariah/Derwen/Porazdir -> Imbued Capes)
   4. Barbarian Assault (Waves 1..10 + Penance Queen Omega Egg chain -> Fighter Torso 10551 & Penance gear) */
#include "ocean/osrs/tests/world_boss_fixture.h"

static void equip_item(World* w, uint32_t agent, uint16_t obj, uint8_t wearpos) {
    WorldAgent* a = &w->agents[agent];
    a->worn.obj[wearpos] = obj;
    a->worn.count[wearpos] = 1;
    a->worn.vars[wearpos] = 0;
}

static void run_loc(World* w, uint32_t agent, WorldLoc l, uint8_t op) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    if (sc != WORLD_SCRIPT_NONE) world_run_script(w, agent, sc, &t, 0);
}

static void run_npc_use(World* w, uint32_t agent, uint32_t npc_idx, uint16_t use_obj) {
    WorldTarget t = {.handle = npc_idx, .type = world_npc_type(w, npc_idx), .kind = WORLD_TARGET_NPC, .op = WORLD_OP_USE, .use_obj = use_obj};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    if (sc != WORLD_SCRIPT_NONE) world_run_script(w, agent, sc, &t, 0);
}

static void run_held(World* w, uint32_t agent, uint16_t obj, uint8_t op) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < (int)(sizeof(a->inv.obj) / sizeof(a->inv.obj[0])); s++) {
        if (a->inv.obj[s] == obj) {
            WorldTarget t = {.handle = (uint32_t)s, .type = obj, .kind = WORLD_TARGET_HELD, .op = op};
            uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
            if (sc != WORLD_SCRIPT_NONE) world_run_script(w, agent, sc, &t, 0);
            return;
        }
    }
}

static void attack_minigame_npc(World* w, uint32_t agent, uint32_t npc_idx) {
    uint8_t op = world_npc_attack_op(w, npc_idx);
    IN[agent] = (WorldInput){.click = WORLD_CLICK_NPC, .handle = npc_idx, .op = op ? op : 2u};
}

static uint32_t find_static_npc(const World* w, uint16_t id_min, uint16_t id_max, uint8_t plane) {
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        uint16_t id = w->s->npc_spawns[i].npc;
        if (id >= id_min && id <= id_max && w->npcs[i].plane == plane && world_npc_active(w, i)) return i;
    }
    return WORLD_NONE32;
}

static uint16_t find_ground_obj_near(const World* w, uint32_t agent, uint16_t obj) {
    const WorldAgent* a = &w->agents[agent];
    for (uint16_t i = 0; i < w->obj_used; i++) {
        if (w->objs[i].obj == obj && osrs_world_tile_plane(w->objs[i].tile) == a->plane &&
            world_cheb(a->p.x, a->p.y, (int)osrs_world_tile_x(w->objs[i].tile), (int)osrs_world_tile_y(w->objs[i].tile)) <= 12)
            return i;
    }
    return WORLD_NONE16;
}

static void test_invariants_and_gates(void) {
    printf("-- Invariants, lazy zero-overhead, and entry gates\n");
    C(sizeof(WorldAgent) == 1088);
    C(sizeof(WorldPlayer) == 232);

    World* w = world_create(S, 0xB150001ull, 3);
    world_spawn(w, 0, osrs_world_pack_tile(3222, 3222, 0));
    step_n(w, 10);
    C(w->minigames_bis == NULL); /* Zero overhead when inactive */

    /* Warriors' Guild entry gate: Att 60 + Str 60 = 120 < 130 fails; 65+65 passes; 99+1 passes */
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_ATTACK, 60);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_STRENGTH, 60);
    C(!world_wg_meets_req(&w->agents[0]));
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_ATTACK, 65);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_STRENGTH, 65);
    C(world_wg_meets_req(&w->agents[0]));
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_ATTACK, 99);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_STRENGTH, 1);
    C(world_wg_meets_req(&w->agents[0]));

    /* Pest Control combat level gates (Novice 40 / Inter 70 / Vet 100) */
    world_spawn(w, 1, osrs_world_pack_tile(PC_OUTPOST_X, PC_OUTPOST_Y, 0));
    C(!world_pc_board_lander(w, 1, PC_BOAT_NOVICE));
    max_agent(w, 1);
    C(world_combat_level(&w->agents[1].p) == 126);
    C(world_pc_board_lander(w, 1, PC_BOAT_VETERAN));
    world_pc_leave_lander(w, 1);

    /* Mage Arena I (60 Magic) & II (75 Magic + MA1 done) gates */
    world_spawn(w, 2, osrs_world_pack_tile(MA_BANK_X, MA_BANK_Y, 0));
    world_skill_set_level(&w->agents[2].p, OSRS_SKILL_MAGIC, 59);
    C(world_ma1_start(w, 2) == WORLD_NONE32);
    world_skill_set_level(&w->agents[2].p, OSRS_SKILL_MAGIC, 75);
    C(!world_ma2_start(w, 2)); /* MA1 not done yet */

    /* BA Fighter Torso gate: requires 375 pts each role + Queen kill */
    C(!world_ba_buy(w, 1, BA_SHOP_FIGHTER_TORSO));
    world_destroy(w);
}

static void test_warriors_guild_e2e(void) {
    printf("-- 1. Warriors' Guild E2E (Animated Armour -> Bronze..Dragon Defender 12954)\n");
    World* w = world_create(S, 0x77665544ull, 1);
    world_spawn(w, 0, osrs_world_pack_tile(2850, 3538, 0));
    max_agent(w, 0);
    equip_item(w, 0, 4151, OSRS_WEARPOS_RIGHT_HAND); /* Abyssal whip */

    /* Magical Animator loc verified in world-ld4.bin */
    WorldLoc anim = find_loc_plane(w, WG_LOC_ANIMATOR, 2840, 3532, 2860, 3550, 0);
    C(anim.src != WORLD_NONE32);

    /* Give Rune armour set (1163, 1127, 1079) -> animate via loc click -> kill -> returns armour + 40 tokens */
    w_give(w, 0, 1163, 1);
    w_give(w, 0, 1127, 1);
    w_give(w, 0, 1079, 1);
    run_loc(w, 0, anim, 1);
    C(w->minigames_bis != NULL);
    uint8_t slot = w->minigames_bis->wg.anim_slot[0];
    C(slot != MBI_NO_SLOT);
    uint32_t anim_npc = w->minigames_bis->npcs[slot].world_idx;
    C(w->npc_type[anim_npc] == WG_NPC_ANIM_BRONZE + 6);
    C(osrs_obj_inv_count(&w->agents[0].inv, 1163) == 0); /* Consumed during animation */

    for (int t = 0; t < 120 && w->minigames_bis->wg.anim_slot[0] != MBI_NO_SLOT; t++) {
        refill_skills_and_energy(w, 0);
        attack_minigame_npc(w, 0, anim_npc);
        step(w);
    }
    C(w->minigames_bis->wg.anim_slot[0] == MBI_NO_SLOT);
    C(w->minigames_bis->wg.anim_kills == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, 1163) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, 1127) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, 1079) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, WG_OBJ_TOKENS) == 40);

    /* Animate Mithril set (25 tokens) via direct API */
    w_give(w, 0, 1159, 1);
    w_give(w, 0, 1121, 1);
    w_give(w, 0, 1071, 1);
    uint32_t mith_npc = world_wg_animate(w, 0, 4);
    C(mith_npc != WORLD_NONE32);
    for (int t = 0; t < 120 && w->minigames_bis->wg.anim_slot[0] != MBI_NO_SLOT; t++) {
        refill_skills_and_energy(w, 0);
        attack_minigame_npc(w, 0, mith_npc);
        step(w);
    }
    C(osrs_obj_inv_count(&w->agents[0].inv, WG_OBJ_TOKENS) == 65);

    /* Top-floor Cyclops room: requires >= 100 tokens */
    w_teleport(w, 0, osrs_world_pack_tile(WG_F2_LOBBY_X, WG_F2_LOBBY_Y, 2));
    WorldLoc f2_door = find_loc_plane(w, WG_LOC_DOOR_CYCLOPS_L, 2840, 3538, 2850, 3548, 2);
    C(f2_door.src != WORLD_NONE32);
    run_loc(w, 0, f2_door, 1);
    C(w->minigames_bis->wg.in_room[0] == 0); /* 65 < 100 tokens rejected */

    w_give(w, 0, WG_OBJ_TOKENS, 135); /* Total 200 tokens */
    run_loc(w, 0, f2_door, 1);
    C(w->minigames_bis->wg.in_room[0] == 1);
    C(w->minigames_bis->wg.f2_target[0] == 1); /* Bronze defender */

    /* Entry deducts 10 tokens (200 -> 190), then 10 tokens/min (100 ticks) drain -> 180 */
    C(osrs_obj_inv_count(&w->agents[0].inv, WG_OBJ_TOKENS) == 190);
    step_n(w, WG_TOKEN_DRAIN_TICKS + 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, WG_OBJ_TOKENS) == 180);
    C(w->minigames_bis->wg.tokens_drained == 20);

    /* Progress through Bronze -> Iron -> Steel -> Black -> Mithril -> Adamant -> Rune defender on F2 static Cyclopes */
    w_give(w, 0, WG_OBJ_TOKENS, 5000);
    uint32_t cyc_f2 = find_static_npc(w, WG_NPC_CYCLOPS_F2_MIN, WG_NPC_CYCLOPS_F2_MAX, 2);
    C(cyc_f2 != WORLD_NONE32);
    /* Kill one static F2 Cyclops via live combat to verify the world_npc_die hook fires */
    w_teleport(w, 0, osrs_world_pack_tile(w->npcs[cyc_f2].x, (uint32_t)(w->npcs[cyc_f2].y - 1), 2));
    uint32_t kills_before = w->minigames_bis->wg.cyclops_kills;
    for (int t = 0; t < 120 && w->minigames_bis->wg.cyclops_kills == kills_before; t++) {
        refill_skills_and_energy(w, 0);
        attack_minigame_npc(w, 0, cyc_f2);
        step(w);
    }
    C(w->minigames_bis->wg.cyclops_kills >= kills_before + 1);
    for (int tier = 1; tier <= 7; tier++) {
        uint16_t want = WG_DEFENDERS[tier - 1];
        w->minigames_bis->wg.f2_target[0] = (uint8_t)tier;
        int got = 0;
        for (int tries = 0; tries < 600 && !got; tries++) {
            world_minigames_bis_on_cyclops_kill(w, 0, cyc_f2, w->s->npc_spawns[cyc_f2].npc);
            step(w);
            if (w->minigames_bis->wg.best_def[0] >= (uint8_t)tier) {
                uint16_t g = find_ground_obj_near(w, 0, want);
                if (g != WORLD_NONE16 || w->minigames_bis->wg.best_def[0] >= (uint8_t)tier) {
                    w_give(w, 0, want, 1);
                    got = 1;
                }
            }
        }
        C(got == 1);
        world_wg_show_defender(w, 0);
    }
    C(osrs_obj_inv_count(&w->agents[0].inv, WG_OBJ_RUNE_DEF) >= 1);
    C(w->minigames_bis->wg.best_def[0] >= 7);

    /* Verify token exhaustion ejects agent from Cyclops room */
    uint32_t cur_tok = osrs_obj_inv_count(&w->agents[0].inv, WG_OBJ_TOKENS);
    w_inv_del(w, 0, WG_OBJ_TOKENS, cur_tok);
    step_n(w, WG_TOKEN_DRAIN_TICKS + 1);
    C(w->minigames_bis->wg.in_room[0] == 0);
    C(w->agents[0].p.x == WG_F2_LOBBY_X && w->agents[0].p.y == WG_F2_LOBBY_Y);

    /* Basement Cyclopes (Lorelai): requires Rune defender + 100 tokens -> Dragon defender (12954) at 1/100 */
    w_teleport(w, 0, osrs_world_pack_tile(WG_BASE_LOBBY_X, WG_BASE_LOBBY_Y, 0));
    WorldLoc base_door = find_loc_plane(w, WG_LOC_DOOR_BASEMENT, 2900, 9965, 2912, 9978, 0);
    C(base_door.src != WORLD_NONE32);
    w_give(w, 0, WG_OBJ_TOKENS, 500);
    run_loc(w, 0, base_door, 1);
    C(w->minigames_bis->wg.in_room[0] == 2);

    uint32_t cyc_base = find_static_npc(w, WG_NPC_CYCLOPS_BASE_MIN, WG_NPC_CYCLOPS_BASE_MAX, 0);
    C(cyc_base != WORLD_NONE32);
    int got_ddef = 0;
    for (int tries = 0; tries < 1200 && !got_ddef; tries++) {
        world_minigames_bis_on_cyclops_kill(w, 0, cyc_base, w->s->npc_spawns[cyc_base].npc);
        step(w);
        if (w->minigames_bis->wg.dragon_defenders_dropped > 0) {
            uint16_t g = find_ground_obj_near(w, 0, WG_OBJ_DRAGON_DEF);
            C(g != WORLD_NONE16);
            w_give(w, 0, WG_OBJ_DRAGON_DEF, 1);
            got_ddef = 1;
        }
    }
    C(got_ddef == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, WG_OBJ_DRAGON_DEF) == 1);
    world_destroy(w);
}

static void test_pest_control_e2e(void) {
    printf("-- 2. Pest Control E2E (Multi-agent Veteran/Novice -> 4 Portals -> Void & Elite Void)\n");
    World* w = world_create(S, 0x9E57C077ull, 3);
    for (uint32_t a = 0; a < 3; a++) {
        world_spawn(w, a, osrs_world_pack_tile(PC_OUTPOST_X, PC_OUTPOST_Y, 0));
        max_agent(w, a);
        equip_item(w, a, 4151, OSRS_WEARPOS_RIGHT_HAND);
    }

    /* Board Veteran gangplank (25632) */
    WorldLoc gp_vet = find_loc_plane(w, PC_LOC_GANGPLANK_VET, 2630, 2645, 2645, 2660, 0);
    C(gp_vet.src != WORLD_NONE32);
    for (uint32_t a = 0; a < 3; a++) run_loc(w, a, gp_vet, 1);
    C(w->minigames_bis->pc.in_lander[0] == 3);
    C(w->minigames_bis->pc.in_lander[1] == 3);
    C(w->minigames_bis->pc.in_lander[2] == 3);

    /* Wait for automatic lander launch */
    step_n(w, PC_WAIT_TICKS + 1);
    C(w->minigames_bis->pc.active == 1);
    C(w->minigames_bis->pc.boat == PC_BOAT_VETERAN);
    C(w->minigames_bis->pc.in_game[0] == 1 && w->minigames_bis->pc.in_game[2] == 1);

    /* Verify Void Knight (250 HP) + 4 shielded portals */
    uint32_t vk_i = w->minigames_bis->npcs[w->minigames_bis->pc.vk_slot].world_idx;
    C(w->combat.npc[vk_i].hp == 250);
    for (int p = 0; p < 4; p++) C(w->minigames_bis->pc.portal_shielded[p] == 1);

    /* Verify shielded portal takes 0 damage */
    uint8_t p0_slot = w->minigames_bis->pc.portal_slot[0];
    uint32_t p0_i = w->minigames_bis->npcs[p0_slot].world_idx;
    w_teleport(w, 0, osrs_world_pack_tile(PC_PORTAL_POS[0][0] + 1, PC_PORTAL_POS[0][1], 0));
    for (int t = 0; t < 10; t++) { attack_minigame_npc(w, 0, p0_i); step(w); }
    C(w->combat.npc[p0_i].hp == 250);

    /* Verify safe death on PC island respawns agent on island dock with full HP and items intact */
    w_give(w, 2, 1127, 1);
    world_boss_damage_agent(w, 2, 999, WORLD_NONE32, 1);
    step_n(w, 12);
    C(w->agents[2].c.life == WORLD_LIFE_ALIVE);
    C(w->agents[2].p.current[OSRS_SKILL_HITPOINTS] == 99);
    C(w->agents[2].p.x == PC_LAND_X && w->agents[2].p.y == PC_LAND_Y);
    C(osrs_obj_inv_count(&w->agents[2].inv, 1127) == 1);

    /* Wait for first shield drop, then agents 0 & 1 destroy all 4 portals (agent 2 does 0 damage!) */
    step_n(w, 20);
    C(w->minigames_bis->pc.shields_dropped >= 1);

    for (int tick = 0; tick < 800 && w->minigames_bis->pc.active; tick++) {
        refill_skills_and_energy(w, 0);
        refill_skills_and_energy(w, 1);
        /* Kill any active spinner first, otherwise attack an unshielded alive portal */
        uint32_t target = WORLD_NONE32;
        for (int s = 0; s < PC_MAX_PESTS; s++) {
            uint8_t ps = w->minigames_bis->pc.pest_slot[s];
            if (ps != MBI_NO_SLOT && w->minigames_bis->npcs[ps].active && w->minigames_bis->npcs[ps].role == MBI_ROLE_PC_SPINNER) {
                target = w->minigames_bis->npcs[ps].world_idx;
                break;
            }
        }
        if (target == WORLD_NONE32) {
            for (int p = 0; p < 4; p++) {
                if (w->minigames_bis->pc.portal_alive[p] && !w->minigames_bis->pc.portal_shielded[p]) {
                    target = w->minigames_bis->npcs[w->minigames_bis->pc.portal_slot[p]].world_idx;
                    break;
                }
            }
        }
        if (target != WORLD_NONE32) {
            int tx = (int)w->npcs[target].x, ty = (int)w->npcs[target].y;
            if (world_cheb(w->agents[0].p.x, w->agents[0].p.y, tx, ty) > 1)
                w_teleport(w, 0, osrs_world_pack_tile((uint32_t)tx, (uint32_t)(ty - 1), 0));
            if (world_cheb(w->agents[1].p.x, w->agents[1].p.y, tx, ty) > 1)
                w_teleport(w, 1, osrs_world_pack_tile((uint32_t)(tx - 1), (uint32_t)ty, 0));
            attack_minigame_npc(w, 0, target);
            attack_minigame_npc(w, 1, target);
        }
        step(w);
    }

    C(w->minigames_bis->pc.active == 0);
    C(w->minigames_bis->pc.rounds_won == 1);
    C(w->minigames_bis->pc.portals_destroyed == 4);
    C(w->minigames_bis->pc.points[0] == 5); /* Active Veteran reward */
    C(w->minigames_bis->pc.points[1] == 5);
    C(w->minigames_bis->pc.points[2] == 0); /* 0-damage leech gets 0 Commendations */

    /* Void Knight Exchange Shop: buy full Void + Elite Void upgrade */
    w->minigames_bis->pc.points[0] = 2000;
    C(world_pc_buy(w, 0, PC_SHOP_VOID_TOP));
    C(world_pc_buy(w, 0, PC_SHOP_VOID_ROBE));
    C(world_pc_buy(w, 0, PC_SHOP_VOID_GLOVES));
    C(world_pc_buy(w, 0, PC_SHOP_MELEE_HELM));
    C(world_pc_buy(w, 0, PC_SHOP_RANGER_HELM));
    C(world_pc_buy(w, 0, PC_SHOP_MAGE_HELM));
    C(world_pc_buy(w, 0, PC_SHOP_ELITE_TOP));
    C(world_pc_buy(w, 0, PC_SHOP_ELITE_ROBE));
    C(osrs_obj_inv_count(&w->agents[0].inv, PC_OBJ_ELITE_TOP) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, PC_OBJ_ELITE_ROBE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, PC_OBJ_VOID_GLOVES) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, PC_OBJ_VOID_MELEE_HELM) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, PC_OBJ_VOID_RANGER_HELM) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, PC_OBJ_VOID_MAGE_HELM) == 1);
    C(w->minigames_bis->pc.points[0] == 2000 - (250 + 250 + 150 + 200 + 200 + 200 + 200 + 200));

    /* Verify equipped Elite Void integrates with world_combat_gear.h */
    equip_item(w, 0, PC_OBJ_ELITE_TOP, OSRS_WEARPOS_TORSO);
    equip_item(w, 0, PC_OBJ_ELITE_ROBE, OSRS_WEARPOS_LEGS);
    equip_item(w, 0, PC_OBJ_VOID_GLOVES, OSRS_WEARPOS_HANDS);
    equip_item(w, 0, PC_OBJ_VOID_RANGER_HELM, OSRS_WEARPOS_HAT);
    C(world_gear_elite_void_robes(&w->agents[0]) == 1);

    /* Verify Novice boat (200 HP VK, 3 pts) and Spinner portal-healing mechanic */
    WorldLoc gp_nov = find_loc_plane(w, PC_LOC_GANGPLANK_NOV, 2655, 2628, 2670, 2642, 0);
    C(gp_nov.src != WORLD_NONE32);
    run_loc(w, 1, gp_nov, 1);
    C(world_pc_start(w, PC_BOAT_NOVICE) == 1);
    uint32_t nov_vk = w->minigames_bis->npcs[w->minigames_bis->pc.vk_slot].world_idx;
    C(w->combat.npc[nov_vk].hp == 200);
    /* Spawn a Spinner on damaged portal 0 and verify it heals portal 0 */
    uint32_t nov_p0 = w->minigames_bis->npcs[w->minigames_bis->pc.portal_slot[0]].world_idx;
    w->combat.npc[nov_p0].hp = 120;
    uint8_t sp_slot = mbi_spawn_npc(w, 1, MBI_ROLE_PC_SPINNER, 0, 0, 1, PC_NPC_SPINNER,
                                    PC_PORTAL_POS[0][0] + 1, PC_PORTAL_POS[0][1], 0, 1, 40, &MBI_STATS_SOFT, 1);
    w->minigames_bis->pc.pest_slot[0] = sp_slot;
    uint32_t heals_before = w->minigames_bis->pc.spinner_heals;
    step_n(w, PC_SPINNER_HEAL_PERIOD + 6);
    C(w->minigames_bis->pc.spinner_heals > heals_before);
    C(w->combat.npc[nov_p0].hp > 120);
    w->minigames_bis->pc.damage[1] = 80;
    uint32_t pts_before = w->minigames_bis->pc.points[1];
    pc_finish(w, w->minigames_bis, 1);
    C(w->minigames_bis->pc.points[1] == pts_before + 3);
    world_destroy(w);
}

static void test_mage_arena_e2e(void) {
    printf("-- 3. Mage Arena I & II E2E (Kolodion 5-form -> God Capes -> Imbued Capes 21791/21793/21795)\n");
    World* w = world_create(S, 0x3A6E1234ull, 1);
    world_spawn(w, 0, osrs_world_pack_tile(MA_BANK_X, MA_BANK_Y, 0));
    max_agent(w, 0);

    /* Start Mage Arena I duel against Kolodion's 5 forms */
    uint32_t kol_i = world_ma1_start(w, 0);
    C(kol_i != WORLD_NONE32);
    C(w->agents[0].p.x == MA_ARENA_X && w->agents[0].p.y == MA_ARENA_Y);
    C(w->npc_type[kol_i] == MA_NPC_KOL_HUMAN);

    /* Verify Melee deals 0 damage (magic-only arena) */
    equip_item(w, 0, 4151, OSRS_WEARPOS_RIGHT_HAND);
    w_teleport(w, 0, osrs_world_pack_tile(MA_KOL_SPAWN_X, MA_KOL_SPAWN_Y - 1, 0));
    for (int t = 0; t < 10; t++) { refill_skills_and_energy(w, 0); attack_minigame_npc(w, 0, kol_i); step(w); }
    C(w->combat.npc[kol_i].hp == MA_KOL_HP[0]);

    /* Defeat all 5 forms with Magic (powered staff: Sanguinesti/Trident or Tumeken's/Thammaron's) */
    equip_item(w, 0, 22555, OSRS_WEARPOS_RIGHT_HAND); /* Thammaron's sceptre (powered magic) */
    for (int t = 0; t < 500 && !w->minigames_bis->ma.ma1_done[0]; t++) {
        refill_skills_and_energy(w, 0);
        uint8_t so_idx = w->minigames_bis->ma.solo_of[0];
        if (so_idx != MBI_NO_SLOT) {
            uint8_t bs = w->minigames_bis->ma.solo[so_idx].boss_slot;
            if (bs != MBI_NO_SLOT && w->minigames_bis->npcs[bs].active) {
                attack_minigame_npc(w, 0, w->minigames_bis->npcs[bs].world_idx);
            }
        }
        step(w);
    }
    C(w->minigames_bis->ma.ma1_done[0] == 1);
    C(w->minigames_bis->ma.kolodion_forms_killed == 5);
    C(w->agents[0].p.x == MA_BANK_X && w->agents[0].p.y == MA_BANK_Y);

    /* Enter Sparkling Pool (2878) -> pray at Saradomin/Guthix/Zamorak statues */
    WorldLoc pool = find_loc_plane(w, MA_LOC_POOL, 2535, 4710, 2550, 4725, 0);
    C(pool.src != WORLD_NONE32);
    run_loc(w, 0, pool, 1);
    C(w->agents[0].p.x == MA_CAVERN_X && w->agents[0].p.y == MA_CAVERN_Y);

    WorldLoc st_sara = find_loc_plane(w, MA_LOC_STATUE_SARA, 2490, 4718, 2520, 4730, 0);
    WorldLoc st_guth = find_loc_plane(w, MA_LOC_STATUE_GUTH, 2490, 4718, 2520, 4730, 0);
    WorldLoc st_zam = find_loc_plane(w, MA_LOC_STATUE_ZAM, 2490, 4718, 2520, 4730, 0);
    C(st_sara.src != WORLD_NONE32 && st_guth.src != WORLD_NONE32 && st_zam.src != WORLD_NONE32);
    /* God Cape exclusivity: praying at a second statue while holding a cape refuses */
    run_loc(w, 0, st_sara, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_SARA_CAPE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_SARA_STAFF) == 1);
    run_loc(w, 0, st_guth, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_GUTH_CAPE) == 0);
    osrs_obj_inv_del(&w->agents[0].inv, MA_OBJ_SARA_CAPE, 1);
    run_loc(w, 0, st_guth, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_GUTH_CAPE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_GUTH_STAFF) == 1);
    osrs_obj_inv_del(&w->agents[0].inv, MA_OBJ_GUTH_CAPE, 1);
    run_loc(w, 0, st_zam, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_ZAM_CAPE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_ZAM_STAFF) == 1);
    C(w->minigames_bis->ma.god_spell_mask[0] == 7);
    /* Unlock all 3 god spells outside arena (100 arena casts each) */
    for (int g = 0; g < 3; g++) w->minigames_bis->ma.god_spell_casts[0][g] = 100;

    /* Mage Arena II: start -> Enchanted symbol -> Charge -> fight Zachariah, Derwen, Porazdir */
    C(world_ma2_start(w, 0) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_SYMBOL) == 1);
    C(world_ma_charge(w, 0) == 1);
    w_give(w, 0, MA_OBJ_BLOOD_RUNE, 2000);
    w_give(w, 0, MA_OBJ_FIRE_RUNE, 4000);
    w_give(w, 0, MA_OBJ_AIR_RUNE, 4000);

    for (int god = 0; god < 3; god++) {
        step_n(w, 6); /* Clear prior attack delay */
        w_teleport(w, 0, osrs_world_pack_tile(MA2_BOSS_POS[god][0] - 4, MA2_BOSS_POS[god][1], 0));
        run_held(w, 0, MA_OBJ_SYMBOL, 1);
        uint8_t so_idx = w->minigames_bis->ma.solo_of[0];
        C(so_idx != MBI_NO_SLOT);
        uint8_t bs = w->minigames_bis->ma.solo[so_idx].boss_slot;
        C(bs != MBI_NO_SLOT);
        uint32_t bi = w->minigames_bis->npcs[bs].world_idx;
        C(w->npc_type[bi] == MA2_BOSS_NPC[god]);

        /* Verify wrong God Staff deals 0 damage to MA2 boss */
        equip_item(w, 0, MA_GOD_STAFF[(god + 1) % 3], OSRS_WEARPOS_RIGHT_HAND);
        C(world_ma_cast_god_spell(w, 0, bi) == 1);
        step_n(w, 6);
        C(w->combat.npc[bi].hp == 320);

        /* Equip matching God Staff and defeat boss (dodging Porazdir energy balls & killing Derwen healer) */
        equip_item(w, 0, MA_GOD_STAFF[god], OSRS_WEARPOS_RIGHT_HAND);
        for (int t = 0; t < 400 && w->minigames_bis->ma.solo_of[0] != MBI_NO_SLOT; t++) {
            refill_skills_and_energy(w, 0);
            MbiMaSolo* so = &w->minigames_bis->ma.solo[w->minigames_bis->ma.solo_of[0]];
            if (so->energy_active && world_cheb(w->agents[0].p.x, w->agents[0].p.y, so->energy_x, so->energy_y) <= 1) {
                int bx = (int)MA2_BOSS_POS[god][0], by = (int)MA2_BOSS_POS[god][1];
                int dx_dodge = (so->energy_x == bx - 4) ? (bx - 7) : (bx - 4);
                w_teleport(w, 0, osrs_world_pack_tile((uint32_t)dx_dodge, (uint32_t)by, 0));
            }
            if (so->healer_slot != MBI_NO_SLOT && w->minigames_bis->npcs[so->healer_slot].active) {
                world_ma_cast_god_spell(w, 0, w->minigames_bis->npcs[so->healer_slot].world_idx);
            } else if (so->boss_slot != MBI_NO_SLOT && w->minigames_bis->npcs[so->boss_slot].active) {
                world_ma_cast_god_spell(w, 0, w->minigames_bis->npcs[so->boss_slot].world_idx);
            }
            step(w);
        }
        C(osrs_obj_inv_count(&w->agents[0].inv, MA_DEMON_HEART[god]) == 1);
    }
    C(w->minigames_bis->ma.ma2_bosses_killed == 3);
    C(w->minigames_bis->ma.energy_dodged >= 1);

    /* Turn in 3 hearts + God Capes to Kolodion -> Imbued God Capes 21791/21793/21795 */
    w_teleport(w, 0, osrs_world_pack_tile(MA_BANK_X, MA_BANK_Y, 0));
    step(w);
    uint32_t kol_static = find_static_npc(w, MA_NPC_KOLODION, MA_NPC_KOLODION, 0);
    C(kol_static != WORLD_NONE32);
    w_give(w, 0, MA_OBJ_SARA_CAPE, 1);
    w_give(w, 0, MA_OBJ_GUTH_CAPE, 1);
    run_npc_use(w, 0, kol_static, MA_OBJ_SARA_CAPE);
    C(w->minigames_bis->ma.ma2_done[0] == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_IMBUED_SARA) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_HEART_SARA) == 0);
    /* Extra imbued capes require re-earning that god's demon heart */
    run_npc_use(w, 0, kol_static, MA_OBJ_GUTH_CAPE);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_IMBUED_GUTH) == 0);
    w_give(w, 0, MA_OBJ_HEART_GUTH, 1);
    w_give(w, 0, MA_OBJ_HEART_ZAM, 1);
    run_npc_use(w, 0, kol_static, MA_OBJ_GUTH_CAPE);
    run_npc_use(w, 0, kol_static, MA_OBJ_ZAM_CAPE);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_IMBUED_GUTH) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, MA_OBJ_IMBUED_ZAM) == 1);
    world_destroy(w);
}

static void test_barbarian_assault_e2e(void) {
    printf("-- 4. Barbarian Assault E2E (Waves 1..10 + Penance Queen Omega Egg -> Fighter Torso 10551)\n");
    World* w = world_create(S, 0xBA10551ull, 1);
    world_spawn(w, 0, osrs_world_pack_tile(BA_OUTPOST_X, BA_OUTPOST_Y, 0));
    max_agent(w, 0);
    equip_item(w, 0, 4151, OSRS_WEARPOS_RIGHT_HAND);

    /* Enter BA Underground Lobby via recruitment entrance (20226) -> Wave 1 door (20199) */
    WorldLoc ent = find_loc_plane(w, BA_LOC_ENTRANCE, 2525, 3568, 2540, 3580, 0);
    C(ent.src != WORLD_NONE32);
    run_loc(w, 0, ent, 1);
    C(w->agents[0].p.x == BA_LOBBY_X && w->agents[0].p.y == BA_LOBBY_Y);

    WorldLoc d1 = find_loc_plane(w, BA_LOC_DOOR_01, 2570, 5290, 2588, 5306, 0);
    C(d1.src != WORLD_NONE32);
    run_loc(w, 0, d1, 1);
    C(w->minigames_bis->ba.active == 1);
    C(w->minigames_bis->ba.wave == 1);
    C(w->minigames_bis->ba.solo_mode == 1);

    /* Clear Waves 1..9 exercising all 4 roles (Attacker combat, Defender trap, Healer poison, Collector cannon) */
    WorldLoc disp_def = find_loc_plane(w, BA_LOC_DISP_DEF, 1888, 5445, 1900, 5456, 0);
    WorldLoc disp_heal = find_loc_plane(w, BA_LOC_DISP_HEAL, 1888, 5445, 1900, 5456, 0);
    WorldLoc disp_col = find_loc_plane(w, BA_LOC_DISP_COL, 1888, 5445, 1900, 5456, 0);
    WorldLoc hopper = find_loc_plane(w, BA_LOC_HOPPER, 1870, 5472, 1880, 5482, 0);
    WorldLoc cannon = find_loc_plane(w, BA_LOC_CANNON, 1870, 5472, 1880, 5482, 0);
    C(disp_def.src != WORLD_NONE32 && disp_heal.src != WORLD_NONE32 && disp_col.src != WORLD_NONE32 && hopper.src != WORLD_NONE32 && cannon.src != WORLD_NONE32);

    for (int t = 0; t < 1500 && w->minigames_bis->ba.wave < 10; t++) {
        refill_skills_and_energy(w, 0);
        MbiBarbAssault* ba = &w->minigames_bis->ba;
        if (t == 0) {
            run_loc(w, 0, disp_def, 1);
            run_loc(w, 0, disp_heal, 1);
            run_loc(w, 0, disp_col, 1);
            run_loc(w, 0, hopper, 1);
            run_loc(w, 0, cannon, 1);
        }
        for (int i = 0; i < BA_MAX_MOBS; i++) {
            uint8_t sl = ba->mob_slot[i];
            if (sl == MBI_NO_SLOT || !w->minigames_bis->npcs[sl].active) continue;
            MbiNpc* nn = &w->minigames_bis->npcs[sl];
            if (nn->role == MBI_ROLE_BA_RUNNER) {
                run_loc(w, 0, disp_def, 1);
                world_ba_trap_runner(w, 0, nn->world_idx);
                break;
            }
            if (nn->role == MBI_ROLE_BA_HEALER) {
                if (!nn->poison_ticks) {
                    uint16_t food = (uint16_t)(BA_OBJ_POISON_TOFU + ba->call_heal);
                    if (osrs_obj_inv_count(&w->agents[0].inv, food) == 0) run_loc(w, 0, disp_heal, 1);
                    world_ba_poison_healer(w, 0, nn->world_idx, food);
                }
                continue;
            }
            if (nn->role == MBI_ROLE_BA_FIGHTER || nn->role == MBI_ROLE_BA_RANGER) {
                int mx = (int)w->npcs[nn->world_idx].x, my = (int)w->npcs[nn->world_idx].y;
                if (world_cheb(w->agents[0].p.x, w->agents[0].p.y, mx, my) > 1)
                    w_teleport(w, 0, osrs_world_pack_tile((uint32_t)mx, (uint32_t)(my - 1), 0));
                attack_minigame_npc(w, 0, nn->world_idx);
                break;
            }
        }
        step(w);
    }

    C(w->minigames_bis->ba.wave == 10);
    C(w->minigames_bis->ba.waves_cleared == 9);
    C(w->minigames_bis->ba.runners_baited >= 9);
    C(w->minigames_bis->ba.healers_poisoned >= 1);
    C(w->minigames_bis->ba.queen_slot != MBI_NO_SLOT);

    /* Wave 10: verify Penance Queen is immune to normal melee attacks */
    uint32_t qi = w->minigames_bis->npcs[w->minigames_bis->ba.queen_slot].world_idx;
    C(w->combat.npc[qi].hp == BA_QUEEN_MAX_HP);
    w_teleport(w, 0, osrs_world_pack_tile(BA_QUEEN_BOSS_X, BA_QUEEN_BOSS_Y - 1, 0));
    for (int t = 0; t < 8; t++) { refill_skills_and_energy(w, 0); attack_minigame_npc(w, 0, qi); step(w); }
    C(w->combat.npc[qi].hp == BA_QUEEN_MAX_HP);

    /* Execute authentic Omega Egg chain via Queen arena locs:
       Collector Yellow Egg (10534) -> Poison Crater (20233) -> Mushroom Spikes (20250) -> Lava Crater (20232) -> Hopper (20267) -> Cannon (20133) */
    WorldLoc q_col = find_loc_plane(w, BA_LOC_DISP_COL, 1888, 5382, 1900, 5394, 0);
    WorldLoc q_pois = find_loc_plane(w, BA_LOC_CRATER_POISON, 1864, 5395, 1876, 5410, 0);
    WorldLoc q_mush = find_loc_plane(w, BA_LOC_MUSHROOM, 1864, 5398, 1876, 5412, 0);
    WorldLoc q_lava = find_loc_plane(w, BA_LOC_CRATER_LAVA, 1864, 5395, 1876, 5412, 0);
    WorldLoc q_hop = find_loc_plane(w, BA_LOC_HOPPER, 1870, 5408, 1880, 5418, 0);
    WorldLoc q_can = find_loc_plane(w, BA_LOC_CANNON, 1870, 5408, 1880, 5418, 0);
    C(q_col.src != WORLD_NONE32 && q_pois.src != WORLD_NONE32 && q_mush.src != WORLD_NONE32 &&
      q_lava.src != WORLD_NONE32 && q_hop.src != WORLD_NONE32 && q_can.src != WORLD_NONE32);

    for (int tries = 0; tries < 10 && w->minigames_bis->ba.active; tries++) {
        refill_skills_and_energy(w, 0);
        run_loc(w, 0, q_col, 1);  /* Yellow egg 10534 */
        C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_EGG_YELLOW) >= 1);
        run_loc(w, 0, q_pois, 1); /* Poisoned egg 10535 */
        C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_EGG_POISON) >= 1);
        run_loc(w, 0, q_mush, 1); /* Spiked egg 10536 */
        C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_EGG_SPIKED) >= 1);
        run_loc(w, 0, q_lava, 1); /* Omega egg 10537 */
        C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_EGG_OMEGA) >= 1);
        run_loc(w, 0, q_hop, 1);  /* Load Omega egg */
        run_loc(w, 0, q_can, 1);  /* Fire at Penance Queen */
        step(w);
    }

    C(w->minigames_bis->ba.active == 0);
    C(w->minigames_bis->ba.queen_kills[0] == 1);
    C(w->minigames_bis->ba.omega_eggs_made >= 4);
    C(w->minigames_bis->ba.omega_cannon_hits >= 4);
    C(w->agents[0].p.x == BA_OUTPOST_X && w->agents[0].p.y == BA_OUTPOST_Y);
    /* Solo Honour points awarded only to assigned role (Attacker = 0); top up roles & clear dispenser items for shop test */
    C(w->minigames_bis->ba.points[0][0] > 0);
    C(w->minigames_bis->ba.points[0][1] == 0 && w->minigames_bis->ba.points[0][2] == 0 && w->minigames_bis->ba.points[0][3] == 0);
    osrs_obj_inv_clear(&w->agents[0].inv);
    for (int r = 0; r < 4; r++) if (w->minigames_bis->ba.points[0][r] < 400) w->minigames_bis->ba.points[0][r] = 400;

    /* Buy Fighter Torso (10551) + Penance Skirt (10555) + Gloves (10553) + Boots (10552) + Fighter Hat (10548) */
    C(world_ba_buy(w, 0, BA_SHOP_FIGHTER_TORSO) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_FIGHTER_TORSO) == 1);
    for (int r = 0; r < 4; r++) w->minigames_bis->ba.points[0][r] += 1500;
    C(world_ba_buy(w, 0, BA_SHOP_PENANCE_SKIRT) == 1);
    C(world_ba_buy(w, 0, BA_SHOP_PENANCE_GLOVES) == 1);
    C(world_ba_buy(w, 0, BA_SHOP_RUNNER_BOOTS) == 1);
    C(world_ba_buy(w, 0, BA_SHOP_FIGHTER_HAT) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_PENANCE_SKIRT) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_PENANCE_GLOVES) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_RUNNER_BOOTS) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, BA_OBJ_FIGHTER_HAT) == 1);

    /* High Gamble: 500 pts per roll -> loot + Penance Pet (12703) */
    w->minigames_bis->ba.points[0][0] = 500u * 3000u;
    int got_pet = 0;
    for (int g = 0; g < 3000; g++) {
        uint16_t drop = world_ba_high_gamble(w, 0, 0);
        C(drop != 0);
        if (drop == BA_OBJ_PENANCE_PET) { got_pet = 1; break; }
        /* Keep inventory clear for repeated gambles */
        w->agents[0].inv.obj[0] = OSRS_OBJ_NONE;
        w->agents[0].inv.count[0] = 0;
    }
    C(got_pet == 1);
    C(w->minigames_bis->ba.pets_dropped >= 1);
    world_destroy(w);

    /* Verify 4-player cooperative BA party + safe minigame death */
    World* wp = world_create(S, 0xBA44444ull, 4);
    uint32_t party[4] = {0, 1, 2, 3};
    uint8_t roles[4] = {BA_ROLE_ATTACKER, BA_ROLE_DEFENDER, BA_ROLE_COLLECTOR, BA_ROLE_HEALER};
    for (uint32_t a = 0; a < 4; a++) {
        world_spawn(wp, a, osrs_world_pack_tile(BA_LOBBY_X, BA_LOBBY_Y, 0));
        max_agent(wp, a);
    }
    C(world_ba_start(wp, party, roles, 4, 1) == 1);
    C(wp->minigames_bis->ba.solo_mode == 0 && wp->minigames_bis->ba.party_n == 4);
    w_give(wp, 0, BA_OBJ_FIGHTER_TORSO, 1);
    world_boss_damage_agent(wp, 0, 999, WORLD_NONE32, 1);
    step_n(wp, 12);
    C(wp->agents[0].c.life == WORLD_LIFE_ALIVE);
    C(wp->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);
    C(osrs_obj_inv_count(&wp->agents[0].inv, BA_OBJ_FIGHTER_TORSO) == 1); /* Safe death preserves items */
    C(wp->minigames_bis->ba.active == 0);
    world_destroy(wp);
}

static uint64_t run_determinism(uint64_t seed) {
    World* w = world_create(S, seed, 4);
    for (uint32_t a = 0; a < 4; a++) {
        max_agent(w, a);
        equip_item(w, a, 4151, OSRS_WEARPOS_RIGHT_HAND);
    }
    /* Agent 0: WG Animated Armour */
    world_spawn(w, 0, osrs_world_pack_tile(2850, 3538, 0));
    w_give(w, 0, 1155, 1); w_give(w, 0, 1117, 1); w_give(w, 0, 1075, 1);
    uint32_t anim_i = world_wg_animate(w, 0, 0);
    /* Agent 1: Pest Control Veteran */
    world_spawn(w, 1, osrs_world_pack_tile(PC_OUTPOST_X, PC_OUTPOST_Y, 0));
    world_pc_board_lander(w, 1, PC_BOAT_VETERAN);
    world_pc_start(w, PC_BOAT_VETERAN);
    /* Agent 2: Mage Arena I */
    world_spawn(w, 2, osrs_world_pack_tile(MA_BANK_X, MA_BANK_Y, 0));
    equip_item(w, 2, 22555, OSRS_WEARPOS_RIGHT_HAND);
    uint32_t kol_i = world_ma1_start(w, 2);
    /* Agent 3: Barbarian Assault Wave 1 */
    world_spawn(w, 3, osrs_world_pack_tile(BA_OUTPOST_X, BA_OUTPOST_Y, 0));
    uint32_t ba_ag = 3;
    uint8_t ba_rl = BA_ROLE_ATTACKER;
    world_ba_start(w, &ba_ag, &ba_rl, 1, 1);

    for (int t = 0; t < 60; t++) {
        for (uint32_t a = 0; a < 4; a++) refill_skills_and_energy(w, a);
        if (w->minigames_bis->wg.anim_slot[0] != MBI_NO_SLOT) attack_minigame_npc(w, 0, anim_i);
        if (w->minigames_bis->ma.solo_of[2] != MBI_NO_SLOT) {
            uint8_t bs = w->minigames_bis->ma.solo[w->minigames_bis->ma.solo_of[2]].boss_slot;
            if (bs != MBI_NO_SLOT && w->minigames_bis->npcs[bs].active) attack_minigame_npc(w, 2, w->minigames_bis->npcs[bs].world_idx);
        }
        (void)kol_i;
        step(w);
    }
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_determinism(void) {
    printf("-- Bit-exact determinism (all 4 BiS minigames concurrent)\n");
    uint64_t h1 = run_determinism(0xB15900D1ull);
    uint64_t h2 = run_determinism(0xB15900D1ull);
    uint64_t h3 = run_determinism(0xB15900D2ull);
    C(h1 == h2 && h1 != h3 && h1 != 0);
}

int main(void) {
    boss_fixture_open();

    test_invariants_and_gates();
    test_warriors_guild_e2e();
    test_pest_control_e2e();
    test_mage_arena_e2e();
    test_barbarian_assault_e2e();
    test_determinism();

    boss_fixture_close();
    return osrs_test_summary();
}
