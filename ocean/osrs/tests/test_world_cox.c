/* Headless E2E verification for Instanced Raid layer + Chambers of Xeric (world_raid_cox.h):
   Mount Quidamortem entry -> Lobby -> Tightrope -> Jewelled Crabs -> Lizardman Shamans -> Muttadiles (+ Meat Tree)
   -> Tekton (+ Anvil/Sparks/Enrage/Crush/DWH) -> CoX Resources (Farming/Herblore/Potions/Storage) -> End -> Great Olm
   (P1-P3 + Final Head, turning, clench, weaknesses, crystal shower) -> Ancient Chest loot -> Exit & clean teardown,
   plus multi-agent party scaling (3-man & 8-man), shared storage, safe raid death penalty, drop table rates, and determinism. */
#include "ocean/osrs/tests/world_raid_fixture.h"

static void click_loc_wait(World* w, uint32_t agent, WorldLoc l, uint8_t op, int max_ticks) {
    IN[agent] = (WorldInput){.click = WORLD_CLICK_LOC, .tile = l.tile, .type = l.def, .op = op, .shape_angle = l.shape_angle};
    for (int t = 0; t < max_ticks; t++) {
        step(w);
        if (w->agents[agent].ix.kind == WORLD_TARGET_NONE) break;
    }
}

static void fight_npc_until_dead(World* w, uint32_t agent, uint32_t npc_idx, int max_ticks) {
    WorldNpc* n = &w->npcs[npc_idx];
    for (int t = 0; t < max_ticks; t++) {
        if (!world_npc_active(w, npc_idx) || n->mode == WORLD_NPC_DEAD) return;
        restore_raid_vitals(w, agent);
        attack_if_needed(w, agent, npc_idx);
        step(w);
    }
}

static void move_cox_npc(World* w, WorldCoxNpc* cn, int nx, int ny) {
    WorldNpc* n = &w->npcs[cn->world_idx];
    world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
    n->x = n->dest_x = (uint16_t)nx, n->y = n->dest_y = (uint16_t)ny;
    world_occupy(w, n->x, n->y, n->plane, n->size, 1, 1);
}

/* ---- 1. Full Solo Chambers of Xeric E2E ---- */

static void test_cox_full_solo_raid(void) {
    printf("== test_cox_full_solo_raid ==\n");
    World* w = world_create(S, 42, 1);
    C(w->cox == NULL);
    max_agent(w, 0);
    world_agent_place(w, 0, 1233, 3571, 0);
    equip_weapon(w, 0, 21003, 11212, 5000); /* Elder maul (blunt + crush) + Dragon arrows */
    w_give(w, 0, COX_OBJ_BRONZE_AXE, 1);
    w_give(w, 0, COX_OBJ_STINKHORN, 5);
    w_give(w, 0, COX_OBJ_JUICE, 5);
    w_give(w, 0, COX_OBJ_CICELY, 5);
    w_give(w, 0, COX_OBJ_PLANK, 2);

    /* Mount Quidamortem entrance -> Lobby */
    WorldLoc ent = find_loc_plane(w, COX_LOC_ENTRANCE, 1225, 3565, 1240, 3575, 0);
    C(ent.src != WORLD_NONE32);
    click_loc_wait(w, 0, ent, 1, 30);
    C(w->cox != NULL && w->cox->in_raid && !w->cox->started && w->cox->party_n == 1);
    C(w->agents[0].p.x == 3298 && w->agents[0].p.y == 5188 && w->agents[0].plane == 0);

    /* Lobby passage -> Start raid -> Tightrope */
    WorldLoc p_start = find_loc_plane(w, COX_LOC_PASSAGE, 3296, 5184, 3327, 5215, 0);
    C(p_start.src != WORLD_NONE32);
    run_loc(w, 0, p_start, 1);
    C(w->cox->started && w->cox->scale_combat == 126 && w->cox->scale_hp == 99);
    C(cox_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == COX_ROOM_TIGHTROPE);
    C(cox_find_npc(w, COX_ROOM_TIGHTROPE, 1) != NULL && cox_find_npc(w, COX_ROOM_TIGHTROPE, 4) != NULL);

    /* Tightrope: cross east, take keystone, cross west, dispel barrier */
    uint32_t agil_before = w->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY];
    world_agent_place(w, 0, 3313, 5367, 1);
    WorldLoc rope_w = find_loc_plane(w, COX_LOC_TIGHTROPE, 3314, 5367, 3314, 5367, 1);
    C(rope_w.src != WORLD_NONE32);
    run_loc(w, 0, rope_w, 1);
    for (int t = 0; t < 15; t++) { restore_raid_vitals(w, 0); step(w); }
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY] == agil_before + 200);
    C(w->agents[0].p.x == 3323 && w->agents[0].p.y == 5367);
    C(w->cox->rope.engaged[0] && w->cox->rope.engaged[3]);

    WorldLoc key_loc = find_loc_plane(w, COX_LOC_KEYSTONE, 3320, 5365, 3327, 5375, 1);
    C(key_loc.src != WORLD_NONE32);
    run_loc(w, 0, key_loc, 1);
    C(w_inv_count(w, 0, COX_OBJ_KEYSTONE) == 1);

    WorldLoc rope_e = find_loc_plane(w, COX_LOC_TIGHTROPE, 3322, 5367, 3322, 5367, 1);
    run_loc(w, 0, rope_e, 1);
    for (int t = 0; t < 15; t++) { restore_raid_vitals(w, 0); step(w); }
    C(w->agents[0].p.x == 3313 && w->agents[0].p.y == 5367);

    WorldLoc bar_loc = find_loc_plane(w, COX_LOC_BARRIER, 3308, 5367, 3311, 5370, 1);
    C(bar_loc.src != WORLD_NONE32);
    run_loc(w, 0, bar_loc, 1);
    C(w->cox->room_complete[COX_ROOM_TIGHTROPE]);
    C(w_inv_count(w, 0, COX_OBJ_KEYSTONE) == 0);
    C(cox_find_npc(w, COX_ROOM_TIGHTROPE, 1) == NULL);
    C(w->cox->party[0].points == 2000 && w->cox->total_points == 2000);

    /* Passage -> Jewelled Crabs */
    WorldLoc p_rope = find_loc_plane(w, COX_LOC_PASSAGE, 3296, 5344, 3327, 5375, 1);
    run_loc(w, 0, p_rope, 1);
    C(cox_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == COX_ROOM_CRABS);
    WorldCoxNpc* c0 = cox_find_npc(w, COX_ROOM_CRABS, 2);
    WorldCoxNpc* c1 = cox_find_npc(w, COX_ROOM_CRABS, 3);
    WorldCoxNpc* c2 = cox_find_npc(w, COX_ROOM_CRABS, 4);
    C(c0 && c1 && c2);

    /* Smash crab roots it and turns it Red; Melee/Ranged/Magic recolor with 0 damage */
    WorldTarget smash = {.handle = c0->world_idx, .type = c0->npc_id, .kind = WORLD_TARGET_NPC, .op = 3};
    C(world_target_script(w, &smash, WORLD_TRIGGER_OP) == WORLD_SCRIPT_COX);
    world_run_script(w, 0, WORLD_SCRIPT_COX, &smash, 0);
    C(w->cox->crabs.crab_rooted_until[0] > w->tick && w->cox->crabs.crab_colour[0] == COX_CLR_RED);
    C(world_cox_modify_hit(w, 0, c0->world_idx, ATTACK_STYLE_RANGED, 40) == 0);
    world_cox_land_hit(w, 0, c0->world_idx, 0);
    C(w->cox->crabs.crab_colour[0] == COX_CLR_GREEN && w->combat.npc[c0->world_idx].hp == c0->max_hp);
    C(world_cox_modify_hit(w, 0, c0->world_idx, ATTACK_STYLE_MAGIC, 40) == 0);
    world_cox_land_hit(w, 0, c0->world_idx, 0);
    C(w->cox->crabs.crab_colour[0] == COX_CLR_BLUE);

    /* Guide light orb into all 4 crystals (orb turns 90 deg CW on the tile BEFORE hitting a crab):
       1) Black crystal (3311, 5356): dim crab at (3317, 5355) -> bounces at (3317, 5356) West */
    world_agent_place(w, 0, 3311, 5346, 2);
    move_cox_npc(w, c0, 3317, 5355);
    move_cox_npc(w, c1, 3306, 5350);
    move_cox_npc(w, c2, 3307, 5350);
    w->cox->crabs.crab_rooted_until[0] = w->cox->crabs.crab_rooted_until[1] = w->cox->crabs.crab_rooted_until[2] = w->tick + 300;
    cox_crab_set_colour(w, 0, COX_CLR_NONE, 0);
    step_n(w, 30);
    C(w->cox->crabs.lit[0] == 1);

    /* 2) Magenta crystal (3306, 5361): green crab at (3317, 5360) -> bounces at (3317, 5361) West */
    move_cox_npc(w, c0, 3317, 5360);
    cox_crab_set_colour(w, 0, COX_CLR_GREEN, 60);
    step_n(w, 30);
    C(w->cox->crabs.lit[2] == 1);

    /* 3) Cyan crystal (3305, 5356): red crab at (3317, 5352) -> West on y=5353 -> dim crab at (3304, 5353) -> North on x=3305 */
    move_cox_npc(w, c0, 3317, 5352);
    cox_crab_set_colour(w, 0, COX_CLR_RED, 60);
    move_cox_npc(w, c1, 3304, 5353);
    cox_crab_set_colour(w, 1, COX_CLR_NONE, 0);
    step_n(w, 45);
    C(w->cox->crabs.lit[1] == 1);

    /* 4) Yellow crystal (3320, 5360): dim at (3317, 5357) -> West on y=5358 -> dim at (3313, 5358) -> North on x=3314 -> blue at (3314, 5361) -> East */
    move_cox_npc(w, c0, 3317, 5357);
    cox_crab_set_colour(w, 0, COX_CLR_NONE, 0);
    move_cox_npc(w, c1, 3313, 5358);
    cox_crab_set_colour(w, 1, COX_CLR_NONE, 0);
    move_cox_npc(w, c2, 3314, 5361);
    cox_crab_set_colour(w, 2, COX_CLR_BLUE, 60);
    step_n(w, 45);
    C(w->cox->crabs.lit[3] == 1 && w->cox->crabs.lit_count == 4);
    step_n(w, 10);
    C(w->cox->room_complete[COX_ROOM_CRABS] && w->cox->party[0].points == 4000);

    /* Passage -> Lizardman Shamans */
    WorldLoc p_crabs = find_loc_plane(w, COX_LOC_PASSAGE, 3296, 5344, 3327, 5375, 2);
    run_loc(w, 0, p_crabs, 1);
    C(cox_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == COX_ROOM_SHAMANS);
    equip_weapon(w, 0, 20997, 11212, 5000); /* Twisted bow + Dragon arrows */
    WorldCoxNpc* sh0 = cox_find_npc(w, COX_ROOM_SHAMANS, 1);
    WorldCoxNpc* sh1 = cox_find_npc(w, COX_ROOM_SHAMANS, 2);
    C(sh0 && sh1 && sh0->max_hp == 190);
    int32_t pts_before_shamans = w->cox->party[0].points;
    world_agent_place(w, 0, 3311, 5260, 0);
    fight_npc_until_dead(w, 0, sh0->world_idx, 300);
    fight_npc_until_dead(w, 0, sh1->world_idx, 300);
    step_n(w, 8);
    C(w->cox->room_complete[COX_ROOM_SHAMANS]);
    C(w->cox->party[0].points > pts_before_shamans + 1500);

    /* Passage -> Muttadiles */
    WorldLoc p_sham = find_loc_plane(w, COX_LOC_PASSAGE, 3296, 5248, 3327, 5279, 0);
    run_loc(w, 0, p_sham, 1);
    C(cox_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == COX_ROOM_MUTTADILES);
    WorldCoxNpc* mut_s = cox_find_npc(w, COX_ROOM_MUTTADILES, 1);
    WorldCoxNpc* mut_l = cox_find_npc(w, COX_ROOM_MUTTADILES, 2);
    C(mut_s && mut_l && mut_l->untargetable == 1 && !w->cox->mutt.tree_down);

    /* Chop Meat Tree until felled */
    world_agent_place(w, 0, 3303, 5320, 1);
    WorldLoc tree_loc = find_loc_plane(w, COX_LOC_SAPLING, 3300, 5319, 3303, 5322, 1);
    C(tree_loc.src != WORLD_NONE32);
    uint32_t wc_before = w->agents[0].p.xp_tenths[OSRS_SKILL_WOODCUTTING];
    run_loc(w, 0, tree_loc, 1);
    for (int t = 0; t < 250 && !w->cox->mutt.tree_down; t++) { restore_raid_vitals(w, 0); step(w); }
    C(w->cox->mutt.tree_down == 1 && w->agents[0].p.xp_tenths[OSRS_SKILL_WOODCUTTING] > wc_before);

    /* Kill small Muttadile (magic=1: use melee!) -> large emerges (magic=250: Twisted bow!) -> kill large Muttadile */
    equip_weapon(w, 0, 22324, 11212, 5000); /* Ghrazi rapier (stab: Small Muttadile is -5 stab!) */
    world_agent_place(w, 0, 3311, 5321, 1);
    fight_npc_until_dead(w, 0, mut_s->world_idx, 300);
    C(w->cox->mutt.phase == COX_MUTT_EMERGING);
    step_n(w, 10);
    C(w->cox->mutt.phase == COX_MUTT_LARGE && !mut_l->untargetable);
    equip_weapon(w, 0, 20997, 11212, 5000); /* Twisted bow shreds Large Muttadile (mag 250) */
    fight_npc_until_dead(w, 0, mut_l->world_idx, 400);
    C(w->cox->room_complete[COX_ROOM_MUTTADILES]);

    /* Passage -> Tekton */
    WorldLoc p_mutt = find_loc_plane(w, COX_LOC_PASSAGE, 3296, 5312, 3327, 5343, 1);
    run_loc(w, 0, p_mutt, 1);
    C(cox_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == COX_ROOM_TEKTON);
    WorldCoxNpc* tek = cox_find_npc(w, COX_ROOM_TEKTON, 1);
    C(tek && tek->max_hp == 300);
    C(world_cox_modify_hit(w, 0, tek->world_idx, ATTACK_STYLE_RANGED, 50) == 0); /* Ranged immune */
    C(world_cox_modify_hit(w, 0, tek->world_idx, ATTACK_STYLE_MAGIC, 50) == 10); /* 1/5 magic */

    /* Wake Tekton, let him fight, step back so he smiths at anvil -> enraged, then kill with Elder maul (crush) */
    world_agent_place(w, 0, 3311, 5294, 1);
    step_n(w, 12);
    C(w->cox->tekton.phase == COX_TEK_FIGHT);
    world_agent_place(w, 0, 3315, 5286, 1); /* step away so Tekton returns to anvil */
    int saw_anvil = 0, saw_enraged = 0;
    for (int t = 0; t < 80; t++) {
        restore_raid_vitals(w, 0);
        step(w);
        if (w->cox->tekton.phase == COX_TEK_ANVIL) {
            saw_anvil = 1;
            C(world_cox_modify_hit(w, 0, tek->world_idx, ATTACK_STYLE_MELEE, 50) == 0); /* immune while smithing */
        }
        if (w->cox->tekton.enraged) {
            saw_enraged = 1;
            C(tek->combat.def_crush == 180 && tek->combat.def_stab == 280);
            break;
        }
    }
    C(saw_anvil && saw_enraged);
    /* Drink an Overload (+) boost and fight Tekton with Elder maul (crush) */
    cox_overload_boost(&w->agents[0], 2);
    w->agents[0].worn.obj[OSRS_WEARPOS_FRONT] = 19553; /* Amulet of torture */
    w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = 22981; /* Ferocious gloves */
    w->agents[0].worn.obj[OSRS_WEARPOS_RING] = 11773;  /* Berserker ring (i) */
    equip_weapon(w, 0, 21003, 11212, 5000); /* Elder maul (crush) */
    world_agent_place(w, 0, 3311, 5294, 1);
    for (int t = 0; t < 800 && tek->active; t++) {
        restore_raid_vitals(w, 0);
        cox_overload_boost(&w->agents[0], 2);
        if (w->cox->tekton.phase == COX_TEK_FIGHT) attack_if_needed(w, 0, tek->world_idx);
        step(w);
    }
    C(w->cox->room_complete[COX_ROOM_TEKTON]);

    /* Passage -> CoX Farming / Resources */
    WorldLoc p_tek = find_loc_plane(w, COX_LOC_PASSAGE, 3296, 5280, 3327, 5311, 1);
    run_loc(w, 0, p_tek, 1);
    C(cox_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == COX_ROOM_FARMING);

    /* Reset stats & tidy inventory for clean farming/herblore/potion verification */
    max_agent(w, 0);
    osrs_obj_inv_clear(&w->agents[0].inv);
    w_give(w, 0, COX_OBJ_STINKHORN, 5);
    w_give(w, 0, COX_OBJ_JUICE, 5);
    w_give(w, 0, COX_OBJ_CICELY, 5);
    w_give(w, 0, COX_OBJ_PLANK, 2);

    /* Old tools, Gourd tree, Geyser, Plant & grow Golpar/Buchu/Noxifer, clean, brew Overload (+) & Xeric's Aid (+) */
    WorldLoc tools = find_loc_plane(w, COX_LOC_OLD_TOOLS, 3296, 5440, 3327, 5471, 0);
    run_loc(w, 0, tools, 1);
    C(w_inv_count(w, 0, COX_OBJ_RAKE) == 1 && w_inv_count(w, 0, COX_OBJ_DIBBER) == 1);

    WorldLoc gtree = find_loc_plane(w, COX_LOC_GOURD_TREE, 3296, 5440, 3327, 5471, 0);
    for (int i = 0; i < 4; i++) run_loc(w, 0, gtree, 1);
    C(w_inv_count(w, 0, COX_OBJ_GOURD_EMPTY) == 4);
    WorldLoc geyser = find_loc_plane(w, COX_LOC_GEYSER, 3296, 5440, 3327, 5471, 0);
    run_loc(w, 0, geyser, 1);
    C(w_inv_count(w, 0, COX_OBJ_GOURD_WATER) == 4 && w_inv_count(w, 0, COX_OBJ_GOURD_EMPTY) == 0);

    w_give(w, 0, COX_OBJ_SEED_GOLPAR, 2);
    w_give(w, 0, COX_OBJ_SEED_BUCHU, 2);
    w_give(w, 0, COX_OBJ_SEED_NOXIFER, 2);
    WorldLoc hp0 = find_loc_plane(w, COX_LOC_HERB_PATCH, 3316, 5449, 3316, 5449, 0);
    WorldLoc hp1 = find_loc_plane(w, COX_LOC_HERB_PATCH, 3317, 5449, 3317, 5449, 0);
    run_loc_direct(w, 0, hp0, WORLD_OP_USE, COX_OBJ_SEED_GOLPAR, (uint8_t)inv_slot_of(w, 0, COX_OBJ_SEED_GOLPAR));
    run_loc_direct(w, 0, hp1, WORLD_OP_USE, COX_OBJ_SEED_BUCHU, (uint8_t)inv_slot_of(w, 0, COX_OBJ_SEED_BUCHU));
    step_n(w, 55);
    C(w->cox->farm.stage[0] == 4 && w->cox->farm.stage[1] == 4);
    run_loc(w, 0, hp0, 1);
    step_n(w, 16);
    run_loc(w, 0, hp1, 1);
    step_n(w, 16);
    C(w_inv_count(w, 0, COX_OBJ_GRIMY_GOLPAR) >= 3 && w_inv_count(w, 0, COX_OBJ_GRIMY_BUCHU) >= 3);

    /* Clean herbs & brew Elder (+), Overload (+), Xeric's Aid (+), Revitalisation (+) */
    w_give(w, 0, COX_OBJ_GRIMY_NOXIFER, 1);
    for (int k = 0; k < 3; k++) {
        int sl = inv_slot_of(w, 0, COX_OBJ_GRIMY_GOLPAR);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)sl, .inv_iop = 1};
        step(w);
    }
    for (int k = 0; k < 2; k++) {
        int sl = inv_slot_of(w, 0, COX_OBJ_GRIMY_BUCHU);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)sl, .inv_iop = 1};
        step(w);
    }
    {
        int sl_n = inv_slot_of(w, 0, COX_OBJ_GRIMY_NOXIFER);
        C(sl_n >= 0);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)sl_n, .inv_iop = 1};
        step(w);
    }
    C(w_inv_count(w, 0, COX_OBJ_GOLPAR) == 3 && w_inv_count(w, 0, COX_OBJ_BUCHU) == 2 && w_inv_count(w, 0, COX_OBJ_NOXIFER) == 1);

    /* Mix Golpar + Water + Stinkhorn -> Elder (+), then Noxifer + Elder + Twisted + Kodai -> Overload (+) */
    {
        int ws = inv_slot_of(w, 0, COX_OBJ_GOURD_WATER), hs = inv_slot_of(w, 0, COX_OBJ_GOLPAR);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = (uint8_t)ws, .inv_target = (uint8_t)hs};
        step(w);
    }
    uint16_t elder_p = COX_OBJ_POTION_BASE + COX_LINE_ELDER * 12 + 2 * 4 + 3;
    uint16_t twist_p = COX_OBJ_POTION_BASE + COX_LINE_TWISTED * 12 + 2 * 4 + 3;
    uint16_t kodai_p = COX_OBJ_POTION_BASE + COX_LINE_KODAI * 12 + 2 * 4 + 3;
    uint16_t ovl_p = COX_OBJ_POTION_BASE + COX_LINE_OVERLOAD * 12 + 2 * 4 + 3;
    uint16_t rev_p = COX_OBJ_POTION_BASE + COX_LINE_REVITALISATION * 12 + 2 * 4 + 3;
    uint16_t aid_p = COX_OBJ_POTION_BASE + COX_LINE_XERICS_AID * 12 + 2 * 4 + 3;
    C(w_inv_count(w, 0, elder_p) == 1);
    w_give(w, 0, twist_p, 1);
    w_give(w, 0, kodai_p, 1);
    {
        int ws = inv_slot_of(w, 0, COX_OBJ_GOURD_WATER), ns = inv_slot_of(w, 0, COX_OBJ_NOXIFER);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = (uint8_t)ws, .inv_target = (uint8_t)ns};
        step(w);
    }
    C(w_inv_count(w, 0, ovl_p) == 1);

    /* Drink Overload (+): boosts combat stats to 120 and ticks 5x10 self-damage */
    w->agents[0].p.potion_timer = 0;
    {
        int os = inv_slot_of(w, 0, ovl_p);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)os, .inv_iop = 1};
        step(w);
    }
    C(w->agents[0].p.current[OSRS_SKILL_ATTACK] == 120 && w->agents[0].p.current[OSRS_SKILL_RANGED] == 120);
    step_n(w, 12);
    C(w->cox->party[0].overload_hits_left == 0 && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] >= 49 &&
      w->agents[0].p.current[OSRS_SKILL_HITPOINTS] <= 50);

    /* Drink Xeric's Aid (+) and Revitalisation (+) */
    w_give(w, 0, aid_p, 1);
    w_give(w, 0, rev_p, 1);
    w->agents[0].p.potion_timer = 0;
    {
        int as = inv_slot_of(w, 0, aid_p);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)as, .inv_iop = 1};
        step(w);
    }
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] > 49);
    w->agents[0].p.potion_timer = 0;
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 10;
    {
        int rs = inv_slot_of(w, 0, rev_p);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)rs, .inv_iop = 1};
        step(w);
    }
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] > 30);

    /* Storage upgrade & private deposit/withdraw */
    WorldLoc stor = find_loc_plane(w, COX_LOC_STORAGE_TINY, 3296, 5440, 3327, 5471, 0);
    run_loc(w, 0, stor, 2);
    C(w->cox->storage_tier == 1);
    C(world_cox_storage_deposit(w, 0, 0, COX_OBJ_STINKHORN, 1));
    C(world_cox_storage_withdraw(w, 0, 0, COX_OBJ_STINKHORN, 1));

    /* Farming north passage -> End room -> Hole to Great Olm */
    WorldLoc p_farm = find_loc_plane(w, COX_LOC_PASSAGE, 3310, 5469, 3312, 5471, 0);
    C(p_farm.src != WORLD_NONE32);
    run_loc(w, 0, p_farm, 1);
    C(cox_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == COX_ROOM_END);

    WorldLoc hole = find_loc_plane(w, COX_LOC_HOLE_OLM, 3296, 5152, 3327, 5183, 0);
    C(hole.src != WORLD_NONE32);
    run_loc(w, 0, hole, 1);
    C(w->cox->reached_olm && w->agents[0].p.x == 3232 && w->agents[0].p.y == 5721);

    /* Mystical barrier -> Great Olm arena -> Phase 1..3 + Final Head */
    WorldLoc barrier = find_loc_plane(w, COX_LOC_BARRIER, 3230, 5728, 3235, 5730, 0);
    C(barrier.src != WORLD_NONE32);
    run_loc(w, 0, barrier, 1);
    C(w->agents[0].p.y == 5730 && w->cox->olm.stage == COX_OLM_RISING && w->cox->olm.phase == 1 && w->cox->olm.claw_phases == 3);
    step_n(w, 6);
    C(w->cox->olm.stage == COX_OLM_ACTIVE);

    /* Verify Head turning (South -> North) */
    world_agent_place(w, 0, 3232, 5731, 0);
    step_n(w, 12);
    C(w->cox->olm.facing == COX_OLM_VIEW_SOUTH);
    world_agent_place(w, 0, 3232, 5747, 0);
    step_n(w, 12);
    C(w->cox->olm.facing == COX_OLM_VIEW_NORTH);

    /* Verify style weaknesses & Clench on Melee Hand */
    WorldCoxNpc* head = cox_find_npc(w, COX_ROOM_OLM, 1);
    WorldCoxNpc* melee = cox_find_npc(w, COX_ROOM_OLM, 2);
    WorldCoxNpc* mage = cox_find_npc(w, COX_ROOM_OLM, 3);
    C(head && melee && mage && head->untargetable == 1 && head->max_hp == 800 && melee->max_hp == 600 && mage->max_hp == 600);
    C(world_cox_modify_hit(w, 0, melee->world_idx, ATTACK_STYLE_RANGED, 30) == 10);
    C(world_cox_modify_hit(w, 0, mage->world_idx, ATTACK_STYLE_MELEE, 30) == 10);
    C(world_cox_modify_hit(w, 0, head->world_idx, ATTACK_STYLE_MELEE, 30) == 10);
    C(world_cox_modify_hit(w, 0, head->world_idx, ATTACK_STYLE_RANGED, 30) == 30);

    /* Trigger Clench between null_tick and special */
    w->cox->olm.null_tick = w->tick;
    world_cox_land_hit(w, 0, melee->world_idx, 35);
    C(w->cox->olm.clench_until > w->tick);
    C(world_cox_modify_hit(w, 0, melee->world_idx, ATTACK_STYLE_MELEE, 40) == 0);
    w->cox->olm.clench_until = 0;

    /* Clear Phases 1, 2, 3 (claws) + observe wall switch and all 3 powers used */
    uint8_t prev_west = w->cox->olm.west;
    for (int ph = 1; ph <= 3; ph++) {
        C(w->cox->olm.phase == ph && w->cox->olm.stage == COX_OLM_ACTIVE);
        melee = cox_find_npc(w, COX_ROOM_OLM, 2);
        mage = cox_find_npc(w, COX_ROOM_OLM, 3);
        C(melee && mage);
        cox_overload_boost(&w->agents[0], 2);
        /* On penultimate phase (ph == 3), prep Mage hand low first so both claws die inside the 50-tick window */
        w->agents[0].worn.obj[OSRS_WEARPOS_FRONT] = 12002; /* Occult necklace */
        w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = 19544; /* Tormented bracelet */
        equip_weapon(w, 0, 12899, OSRS_OBJ_NONE, 0);
        world_agent_place(w, 0, w->cox->olm.west ? 3228 : 3237, w->npcs[mage->world_idx].y + 1, 0);
        if (ph == 3) {
            for (int t = 0; t < 600 && mage->active && w->combat.npc[mage->world_idx].hp > 80; t++) {
                restore_raid_vitals(w, 0);
                cox_overload_boost(&w->agents[0], 2);
                attack_if_needed(w, 0, mage->world_idx);
                step(w);
            }
        } else {
            fight_npc_until_dead(w, 0, mage->world_idx, 600);
        }
        /* Kill Melee hand with Ghrazi rapier (22324) + melee jewelry */
        w->agents[0].worn.obj[OSRS_WEARPOS_FRONT] = 19553;
        w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = 22981;
        w->agents[0].worn.obj[OSRS_WEARPOS_RING] = 11773;
        equip_weapon(w, 0, 22324, 11212, 5000);
        world_agent_place(w, 0, w->cox->olm.west ? 3228 : 3237, w->npcs[melee->world_idx].y + 1, 0);
        cox_overload_boost(&w->agents[0], 2);
        for (int t = 0; t < 600 && melee->active; t++) {
            restore_raid_vitals(w, 0);
            cox_overload_boost(&w->agents[0], 2);
            if (w->tick < w->cox->olm.heal_until) {
                w->agents[0].ix.kind = WORLD_TARGET_NONE;
            } else {
                attack_if_needed(w, 0, melee->world_idx);
            }
            step(w);
        }
        mage = cox_find_npc(w, COX_ROOM_OLM, 3);
        if (ph == 3 && mage && mage->active) {
            w->agents[0].worn.obj[OSRS_WEARPOS_FRONT] = 12002;
            w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = 19544;
            equip_weapon(w, 0, 12899, OSRS_OBJ_NONE, 0);
            world_agent_place(w, 0, w->cox->olm.west ? 3228 : 3237, w->npcs[mage->world_idx].y + 1, 0);
            cox_overload_boost(&w->agents[0], 2);
            fight_npc_until_dead(w, 0, mage->world_idx, 48);
        }
        C(w->cox->olm.stage == COX_OLM_SINKING);
        for (int t = 0; t < 60 && w->cox->olm.stage != COX_OLM_ACTIVE; t++) { restore_raid_vitals(w, 0); step(w); }
        C(w->cox->olm.stage == COX_OLM_ACTIVE && w->cox->olm.phase == ph + 1);
        if (ph < 3) {
            C(w->cox->olm.west != prev_west);
            prev_west = w->cox->olm.west;
        }
    }
    C(w->cox->olm.powers_used == 7u); /* Acid, Flame, Crystal all appeared once */

    /* Final Head Phase (phase 4): Head is targetable; kill with Twisted bow! */
    head = cox_find_npc(w, COX_ROOM_OLM, 1);
    C(head && !head->untargetable);
    equip_weapon(w, 0, 20997, 11212, 5000);
    world_agent_place(w, 0, 3232, 5740, 0);
    cox_overload_boost(&w->agents[0], 2);
    fight_npc_until_dead(w, 0, head->world_idx, 1200);
    C(w->cox->olm_dead && w->cox->finish_tick > w->cox->start_tick);
    C(cox_tile_walkable(w, 3232, 5749, 0)); /* Exit crystal shattered! */
    C(w->cox->party[0].loot_n >= 1 && w->cox->party[0].points > 20000);

    /* Walk through shattered exit crystal and loot Ancient Chest */
    WorldLoc chest = find_loc_plane(w, COX_LOC_REWARD_CHEST, COX_OLM_CHEST_X, COX_OLM_CHEST_Y, COX_OLM_CHEST_X, COX_OLM_CHEST_Y, 0);
    C(chest.src != WORLD_NONE32);
    C(w->s->loc_defs[chest.def].op[0] && !strcmp(osrs_world_op_name(w->s, w->s->loc_defs[chest.def].op[0]), "Search"));
    /* Make space for chest loot */
    osrs_obj_inv_clear(&w->agents[0].inv);
    w_give(w, 0, COX_OBJ_GOURD_WATER, 2);
    uint16_t expected_loot = w->cox->party[0].loot_obj[0];
    uint32_t expected_qty = w->cox->party[0].loot_qty[0];
    world_agent_place(w, 0, 3232, 5751, 0);
    run_loc(w, 0, chest, 1);
    C(w->cox->party[0].looted == 1);
    C(w_inv_count(w, 0, expected_loot) == expected_qty);
    printf("  solo raid complete: pts=%d ticks=%u loot=%u x%u\n", w->cox->party[0].points, w->cox->finish_tick - w->cox->start_tick, expected_loot, expected_qty);

    /* Climb Exit Steps -> Mount Quidamortem, raid items purged, chest loot kept, clean teardown */
    WorldLoc exit_s = find_loc_plane(w, COX_LOC_EXIT_STEPS, 3225, 5750, 3238, 5758, 0);
    C(exit_s.src != WORLD_NONE32);
    run_loc(w, 0, exit_s, 1);
    C(w->cox == NULL);
    C(w->agents[0].p.x == COX_EXIT_X && w->agents[0].p.y == COX_EXIT_Y && w->agents[0].plane == 0);
    C(w_inv_count(w, 0, COX_OBJ_GOURD_WATER) == 0);
    C(w_inv_count(w, 0, expected_loot) == expected_qty);
    C(!cox_tile_walkable(w, 3232, 5749, 0)); /* Olm exit crystal restored! */
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++) C(w->owned_by[k] == WORLD_NO_AGENT);
    world_destroy(w);
}

/* ---- 2. Multi-Agent Party Scaling, Shared Storage & Raid Death ---- */

static void test_cox_multi_agent_and_death(void) {
    printf("== test_cox_multi_agent_and_death ==\n");
    World* w = world_create(S, 99, 8);
    for (uint32_t a = 0; a < 8; a++) {
        max_agent(w, a);
        world_agent_place(w, a, 1233, 3571, 0);
    }
    WorldLoc ent = find_loc_plane(w, COX_LOC_ENTRANCE, 1225, 3565, 1240, 3575, 0);
    for (uint32_t a = 0; a < 3; a++) run_loc(w, a, ent, 1);
    C(w->cox->party_n == 3);

    /* Start 3-man raid -> verify scaling */
    WorldLoc p_start = find_loc_plane(w, COX_LOC_PASSAGE, 3296, 5184, 3327, 5215, 0);
    run_loc(w, 0, p_start, 1);
    cox_enter_room(w, COX_ROOM_TEKTON);
    cox_enter_room(w, COX_ROOM_OLM);
    C(w->cox->olm.claw_phases == 3);
    w->cox->olm.phase = 1;
    cox_olm_rise(w);
    WorldCoxNpc* head = cox_find_npc(w, COX_ROOM_OLM, 1);
    WorldCoxNpc* melee = cox_find_npc(w, COX_ROOM_OLM, 2);
    WorldCoxNpc* tek = cox_find_npc(w, COX_ROOM_TEKTON, 1);
    C(head->max_hp == 1600 && melee->max_hp == 1200 && tek->max_hp == 600);

    /* Simultaneous multi-agent attacks on Tekton */
    for (uint32_t a = 0; a < 3; a++) {
        cox_overload_boost(&w->agents[a], 2);
        equip_weapon(w, a, 21003, OSRS_OBJ_NONE, 0);
        world_agent_place(w, a, 3311, 5294 + (uint32_t)a, 1);
    }
    step_n(w, 8);
    for (int t = 0; t < 40; t++) {
        for (uint32_t a = 0; a < 3; a++) {
            restore_raid_vitals(w, a);
            attack_if_needed(w, a, tek->world_idx);
        }
        step(w);
    }
    C(w->cox->party[0].points > 0 && w->cox->party[1].points > 0 && w->cox->party[2].points > 0);
    for (uint32_t a = 0; a < 3; a++) w->agents[a].ix.kind = WORLD_TARGET_NONE;
    step_n(w, 4);

    /* Shared storage transfer: agent 0 deposits Overload(+), agent 1 withdraws */
    uint16_t ovl_p = COX_OBJ_POTION_BASE + COX_LINE_OVERLOAD * 12 + 2 * 4 + 3;
    w_give(w, 0, ovl_p, 1);
    C(world_cox_storage_deposit(w, 0, 1, ovl_p, 1));
    C(w_inv_count(w, 0, ovl_p) == 0);
    C(world_cox_storage_withdraw(w, 1, 1, ovl_p, 1));
    C(w_inv_count(w, 1, ovl_p) == 1);

    /* Safe raid death: drops raid item, cuts 40% personal points, respawns in Lobby */
    w->cox->party[1].points = 10000;
    w->cox->total_points = 30000;
    w_give(w, 1, 20997, 1); /* non-raid item must be KEPT */
    w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 0;
    step_n(w, 10);
    C(w->cox->party[1].points == 6000 && w->cox->total_points == 26000);
    C(w_inv_count(w, 1, ovl_p) == 0 && w_inv_count(w, 1, 20997) == 1);
    C(w->agents[1].p.x == 3298 && w->agents[1].p.y == 5188 && w->agents[1].p.current[OSRS_SKILL_HITPOINTS] == 99);

    /* Leave all 3 -> teardown, then verify 8-man raid gets 4 claw phases + 2400 head HP */
    for (uint32_t a = 0; a < 3; a++) cox_leave_raid(w, a);
    C(w->cox == NULL);
    for (uint32_t a = 0; a < 8; a++) run_loc(w, a, ent, 1);
    C(w->cox->party_n == 8);
    run_loc(w, 0, p_start, 1);
    cox_enter_room(w, COX_ROOM_OLM);
    C(w->cox->olm.claw_phases == 4);
    w->cox->olm.phase = 1;
    cox_olm_rise(w);
    C(cox_find_npc(w, COX_ROOM_OLM, 1)->max_hp == 2400);

    /* Siphon hits exposed raiders, not a teammate still behind the barrier. */
    world_agent_place(w, 0, 3232, 5721, 0);
    world_agent_place(w, 1, 3232, COX_OLM_MIN_Y, 0);
    step_n(w, 6);
    int outside_hp = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    int inside_hp = w->agents[1].p.current[OSRS_SKILL_HITPOINTS];
    w->cox->olm.siphon_tick = w->tick + 1;
    step_n(w, 2);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == outside_hp);
    C(w->agents[1].p.current[OSRS_SKILL_HITPOINTS] < inside_hp);
    world_cox_teardown(w);
    C(w->cox == NULL);
    world_destroy(w);
}

/* ---- 3. Ancient Chest Drop Table Rates & Determinism ---- */

static void test_cox_drops_and_determinism(void) {
    printf("== test_cox_drops_and_determinism ==\n");
    World* w = world_create(S, 12345, 1);
    max_agent(w, 0);
    cox_enter_lobby(w, 0);
    cox_start_raid(w);
    int unique_hits = 0, tbow_hits = 0, std_ok = 1;
    uint32_t seen_uniques = 0;
    static const uint16_t u_ids[12] = {21034, 21079, 21000, 21012, 21015, 21018, 21021, 21024, 13652, 21003, 21043, 20997};
    for (int i = 0; i < 5000; i++) {
        w->cox->party[0].points = 570000;
        w->cox->total_points = 570000;
        cox_roll_ancient_chest(w);
        if (w->cox->party[0].received_unique) {
            unique_hits++;
            uint16_t obj = w->cox->party[0].loot_obj[0];
            if (obj == 20997) tbow_hits++;
            for (int u = 0; u < 12; u++)
                if (u_ids[u] == obj) seen_uniques |= 1u << u;
        } else {
            if (w->cox->party[0].loot_n != 2) std_ok = 0;
        }
    }
    double rate = (double)unique_hits / 5000.0;
    printf("  5000 rolls @ 570k pts: unique_rate=%.4f (want ~0.6570) tbows=%d all12=%d\n", rate, tbow_hits, seen_uniques == 0xFFFu);
    C(rate > 0.63 && rate < 0.685);
    C(seen_uniques == 0xFFFu && tbow_hits > 30 && std_ok);
    world_destroy(w);

    /* Determinism: two worlds with identical seed produce bit-identical world_hash */
    uint64_t h[2];
    for (int run = 0; run < 2; run++) {
        World* ww = world_create(S, 7777, 1);
        max_agent(ww, 0);
        world_agent_place(ww, 0, 1233, 3571, 0);
        equip_weapon(ww, 0, 21003, 11212, 1000);
        WorldLoc ent = find_loc_plane(ww, COX_LOC_ENTRANCE, 1225, 3565, 1240, 3575, 0);
        run_loc(ww, 0, ent, 1);
        WorldLoc p_start = find_loc_plane(ww, COX_LOC_PASSAGE, 3296, 5184, 3327, 5215, 0);
        run_loc(ww, 0, p_start, 1);
        cox_enter_room(ww, COX_ROOM_OLM);
        world_agent_place(ww, 0, 3232, 5730, 0);
        ww->cox->olm.phase = 1;
        ww->cox->olm.west = 1;
        cox_olm_rise(ww);
        step_n(ww, 40);
        h[run] = world_hash(ww);
        world_destroy(ww);
    }
    C(h[0] == h[1]);
    printf("  determinism hash: %016llx\n", (unsigned long long)h[0]);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    raid_fixture_open(WORLD_SCRIPT_COX);
    test_cox_full_solo_raid();
    test_cox_multi_agent_and_death();
    test_cox_drops_and_determinism();
    return raid_fixture_close();
}
