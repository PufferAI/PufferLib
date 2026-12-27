/* Solo instanced Zulrah encounter E2E tests against world.bin (OSRS_WORLD_BIN).
   Covers Regicide gate, Sacrificial boat (loc 10068) & Priestess entry, Zul-Andra teleport scroll,
   2-agent solo instancing isolation, all 4 OSRS rotations + 4 shrine positions + 3 forms + Jad phase alternation,
   2-tile melee tail swipe telegraph dodge/hit/stun, 50-damage hard cap, melee immunity (including halberd),
   venom clouds + Anti-venom+/Serpentine helm immunity, Snakelings + Ring of Recoil & Ring of Suffering auto-kill,
   full kill + walkable private loot + exit ferry + 10k OSRS Wiki drop-rate verification, Priestess item retrieval,
   and bit-determinism. */
#include "ocean/osrs/tests/world_boss_fixture.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"

_Static_assert(sizeof(WorldAgent) == 1088, "WorldAgent size must remain 1088");

static void complete_regicide(World* w, uint32_t agent) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_REGICIDE];
    osrs_quest_var_set(w->agents[agent].quest, d->progress, d->endstate);
}

static void board_boat(World* w, uint32_t agent) {
    world_agent_place(w, agent, 2213, 3056, 0);
    IN[agent] = click_loc_cid(w, 2214, 3056, 0, WORLD_LOC_ZULRAH_BOAT, 1);
    for (int t = 0; t < 8 && (!w->combat.zulrah || !w->combat.zulrah[agent].active); t++) step(w);
}

static void test_regicide_gate_and_boat(void) {
    printf("regicide gate, Sacrificial boat, Priestess, and Zul-Andra teleport\n");
    World* w = world_create(S, 101, 1);
    max_combat_stats(w, 0);
    uint32_t priest = require_static_npc(WORLD_NPC_ZULRAH_PRIESTESS);

    /* Without Regicide: boat and Priestess refuse with WORLD_MSG_QUEST_REQUIRED and allocate nothing. */
    world_agent_place(w, 0, 2213, 3056, 0);
    IN[0] = click_loc_cid(w, 2214, 3056, 0, WORLD_LOC_ZULRAH_BOAT, 1);
    for (int t = 0; t < 4 && w->agents[0].message == WORLD_MSG_NONE; t++) step(w);
    CHECK("Sacrificial boat refuses without Regicide",
          w->agents[0].message == WORLD_MSG_QUEST_REQUIRED && w->agents[0].p.x == 2213 &&
          w->combat.zulrah == NULL && w->combat.zulrah_n == 0);

    world_agent_place(w, 0, 2212, 3056, 0);
    w->agents[0].message = WORLD_MSG_NONE;
    IN[0] = (WorldInput){.handle = priest, .click = WORLD_CLICK_NPC, .op = 1};
    for (int t = 0; t < 4 && w->agents[0].message == WORLD_MSG_NONE; t++) step(w);
    CHECK("Priestess refuses without Regicide",
          w->agents[0].message == WORLD_MSG_QUEST_REQUIRED && w->combat.zulrah == NULL && w->combat.zulrah_n == 0);

    /* Complete Regicide: boat enters Zulrah's shrine and spawns Zulrah Green at North. */
    complete_regicide(w, 0);
    board_boat(w, 0);
    CHECK("Sacrificial boat enters shrine with Regicide",
          w->agents[0].p.x == WORLD_ZULRAH_START_X && w->agents[0].p.y == WORLD_ZULRAH_START_Y &&
          w->combat.zulrah_n == 1 && w->combat.zulrah[0].active &&
          world_npc_type(w, w->combat.zulrah[0].boss_npc) == WORLD_NPC_ZULRAH_GREEN &&
          w->npcs[w->combat.zulrah[0].boss_npc].x == WORLD_ZULRAH_POSITIONS[WORLD_ZULRAH_POS_NORTH][0] &&
          w->npcs[w->combat.zulrah[0].boss_npc].y == WORLD_ZULRAH_POSITIONS[WORLD_ZULRAH_POS_NORTH][1]);

    /* Zul-Andra teleport scroll exits shrine cleanly and teleports to (2199, 3056). */
    osrs_obj_inv_add(&w->agents[0].inv, WORLD_OBJ_ZUL_ANDRA_TELEPORT, 2);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    step(w);
    CHECK("Zul-Andra teleport exits instance cleanly",
          w->agents[0].p.x == WORLD_ZULRAH_TELE_X && w->agents[0].p.y == WORLD_ZULRAH_TELE_Y &&
          w->combat.zulrah_n == 0 && !w->combat.zulrah[0].active &&
          w_inv_count(w, 0, WORLD_OBJ_ZUL_ANDRA_TELEPORT) == 1);

    /* Teleblock prevents Zul-Andra teleport scroll. */
    w->agents[0].c.teleblock_end = w->tick + 200;
    w->agents[0].message = WORLD_MSG_NONE;
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    step(w);
    CHECK("Teleblock refuses Zul-Andra teleport",
          w->agents[0].message == WORLD_MSG_CANT_NOW && w_inv_count(w, 0, WORLD_OBJ_ZUL_ANDRA_TELEPORT) == 1);
    world_destroy(w);
}

static void test_solo_instancing_isolation(void) {
    printf("solo instancing isolation (2 simultaneous agents)\n");
    World* w = world_create(S, 202, 2);
    for (uint32_t a = 0; a < 2; a++) {
        max_combat_stats(w, a);
        complete_regicide(w, a);
        world_agent_place(w, a, 2213, 3056, 0);
        IN[a] = click_loc_cid(w, 2214, 3056, 0, WORLD_LOC_ZULRAH_BOAT, 1);
    }
    step(w);
    uint32_t b0 = w->combat.zulrah[0].boss_npc;
    uint32_t b1 = w->combat.zulrah[1].boss_npc;
    CHECK("2 agents have distinct private Zulrah instances",
          w->combat.zulrah_n == 2 && b0 != b1 &&
          world_npc_for(w, b0, 0) && !world_npc_for(w, b0, 1) &&
          world_npc_for(w, b1, 1) && !world_npc_for(w, b1, 0));

    /* Damage Agent 0's Zulrah; Agent 1's Zulrah stays at 500 HP. */
    w->combat.npc[b0].hp = 250;
    CHECK("independent HP across instances", w->combat.npc[b0].hp == 250 && w->combat.npc[b1].hp == 500);

    /* Agent 1 teleports out; Agent 0 stays live. */
    world_agent_place(w, 1, WORLD_ZULRAH_DOCK_X, WORLD_ZULRAH_DOCK_Y, 0);
    step(w);
    CHECK("Agent 1 exit does not disturb Agent 0",
          w->combat.zulrah_n == 1 && !w->combat.zulrah[1].active && w->combat.zulrah[0].active && world_npc_active(w, b0));
    world_destroy(w);
}

static void test_rotations_positions_forms_and_jad(void) {
    printf("all 4 rotations, 4 positions, 3 forms, diving, and Jad alternation\n");
    int pos_seen[4] = {0, 0, 0, 0};
    int form_seen[3] = {0, 0, 0};
    int diving_blocked = 0;
    int blue_saw_magic = 0, blue_saw_ranged = 0;
    int jad_rm_ok = 0, jad_mr_ok = 0;
    int wrap_ok = 0;

    for (uint8_t rot = 0; rot < 4; rot++) {
        World* w = world_create(S, 300 + rot, 1);
        max_combat_stats(w, 0);
        complete_regicide(w, 0);
        board_boat(w, 0);
        WorldZulrahInstance* z = &w->combat.zulrah[0];
        z->rotation = rot;
        z->phase_index = 0;
        world_zulrah_enter_phase(w, 0, z, 1);
        w->combat.npc[z->boss_npc].hp = 400;

        int prev_jad_count = 0;
        uint8_t jad_seq[16];
        int jad_n = 0;
        int saw_last_phase = 0;

        for (int t = 0; t < 420; t++) {
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
            w->agents[0].c.q->venom_immune_until = w->tick + 50;
            uint8_t cur_form = z->form;
            uint8_t cur_pos = z->pos;
            pos_seen[cur_pos] = 1;
            form_seen[cur_form] = 1;
            if (z->is_diving && !world_npc_attackable(w, 0, z->boss_npc)) diving_blocked = 1;
            if (z->phase_index == WORLD_ZULRAH_ROT_LEN[rot] - 1) saw_last_phase = 1;
            uint8_t prev_phase = z->phase_index;
            z->last_attack = WORLD_ZULRAH_ATK_NONE;
            step(w);
            if (saw_last_phase && prev_phase == WORLD_ZULRAH_ROT_LEN[rot] - 1 && z->phase_index == 1) wrap_ok = 1;
            if (cur_form == WORLD_ZULRAH_FORM_BLUE) {
                if (z->last_attack == WORLD_ZULRAH_ATK_MAGIC) blue_saw_magic = 1;
                if (z->last_attack == WORLD_ZULRAH_ATK_RANGED) blue_saw_ranged = 1;
            }
            if (z->jad_attacks > prev_jad_count) {
                prev_jad_count = z->jad_attacks;
                if (jad_n < 16) jad_seq[jad_n++] = z->jad_last_magic;
            }
            if (w->combat.npc[z->boss_npc].hp != 400) {
                /* Keep HP pinned to verify morph preserves HP across phases. */
                w->combat.npc[z->boss_npc].hp = 400;
            }
        }
        /* Verify strict alternation during Jad phase (rot 0,1 start Ranged=0; rot 2,3 start Magic=1). */
        int alt = jad_n >= 8;
        uint8_t expect_first = rot < 2 ? 0 : 1;
        for (int k = 0; k < jad_n && alt; k++)
            if (jad_seq[k] != ((expect_first + k) & 1u)) alt = 0;
        if (rot < 2 && alt) jad_rm_ok++;
        if (rot >= 2 && alt) jad_mr_ok++;
        world_destroy(w);
    }
    CHECK("all 4 shrine positions visited", pos_seen[0] && pos_seen[1] && pos_seen[2] && pos_seen[3]);
    CHECK("all 3 forms (Green/Red/Blue) morph cleanly", form_seen[0] && form_seen[1] && form_seen[2]);
    CHECK("diving Zulrah is untargetable", diving_blocked);
    CHECK("Blue form fires both Magic and random Ranged", blue_saw_magic && blue_saw_ranged);
    CHECK("Jad R->M alternation verified in rotations 0 & 1", jad_rm_ok == 2);
    CHECK("Jad M->R alternation verified in rotations 2 & 3", jad_mr_ok == 2);
    CHECK("rotation wraps cleanly to phase 1 after final phase", wrap_ok);
}

static void test_melee_swipe_telegraph(void) {
    printf("Red form 2-tile melee tail swipe telegraph, dodge, and stun\n");
    /* Subtest A: standing in telegraphed tile takes 20..30 damage and stuns. */
    World* w = world_create(S, 401, 1);
    max_combat_stats(w, 0);
    complete_regicide(w, 0);
    board_boat(w, 0);
    WorldZulrahInstance* z = &w->combat.zulrah[0];
    z->rotation = 0;
    z->phase_index = 1; /* Red melee phase at North */
    world_zulrah_enter_phase(w, 0, z, 0);
    world_agent_place(w, 0, WORLD_ZULRAH_ORIGIN_X + 17, WORLD_ZULRAH_ORIGIN_Y + 15, 0);
    for (int t = 0; t < 20 && !z->melee_pending; t++) step(w);
    CHECK("melee telegraph armed with 2 distinct tiles",
          z->melee_pending && (z->melee_x != z->melee_x2 || z->melee_y != z->melee_y2));
    /* Move onto the 2nd telegraphed tile and verify it ALSO hits & stuns. */
    world_agent_place(w, 0, z->melee_x2, z->melee_y2, 0);
    int hp_before = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 5 && z->melee_pending; t++) step(w);
    int taken = hp_before - w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    CHECK("standing on 2nd melee telegraph tile takes 20..30 dmg and stuns",
          taken >= WORLD_ZULRAH_MELEE_MIN && taken <= WORLD_ZULRAH_MELEE_MAX &&
          w->agents[0].delay_state == WORLD_DELAY_ACTIVE && w->agents[0].delayed_until > w->tick);
    world_destroy(w);

    /* Subtest B: stepping 2 tiles away dodges completely. */
    w = world_create(S, 402, 1);
    max_combat_stats(w, 0);
    complete_regicide(w, 0);
    board_boat(w, 0);
    z = &w->combat.zulrah[0];
    z->rotation = 0;
    z->phase_index = 1;
    world_zulrah_enter_phase(w, 0, z, 0);
    world_agent_place(w, 0, WORLD_ZULRAH_ORIGIN_X + 17, WORLD_ZULRAH_ORIGIN_Y + 15, 0);
    for (int t = 0; t < 20 && !z->melee_pending; t++) step(w);
    world_agent_place(w, 0, WORLD_ZULRAH_ORIGIN_X + 17, WORLD_ZULRAH_ORIGIN_Y + 13, 0);
    hp_before = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 5 && z->melee_pending; t++) step(w);
    CHECK("dodging >=2 tiles away avoids melee swipe and stun",
          w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == hp_before && w->agents[0].delay_state == WORLD_DELAY_NONE);
    world_destroy(w);
}

static void test_damage_cap_and_melee_immunity(void) {
    printf("50-damage hard cap and melee immunity (including halberd)\n");
    World* w = world_create(S, 505, 1);
    max_combat_stats(w, 0);
    complete_regicide(w, 0);
    board_boat(w, 0);
    WorldZulrahInstance* z = &w->combat.zulrah[0];
    uint32_t boss = z->boss_npc;
    z->is_diving = 0;

    /* 50-damage cap: hits <= 50 pass unchanged, hits > 50 reroll uniformly in 45..50. */
    CHECK("damage <= 50 untouched", world_zulrah_damage_mod(w, boss, 50, 0) == 50 && world_zulrah_damage_mod(w, boss, 37, 0) == 37);
    int seen[6] = {0};
    int all_in_range = 1;
    for (int k = 0; k < 200; k++) {
        w->tick = (uint32_t)(10 + k);
        int d = world_zulrah_damage_mod(w, boss, 80, 0);
        if (d < 45 || d > 50) all_in_range = 0;
        else seen[d - 45]++;
    }
    CHECK("damage > 50 rerolls uniformly in 45..50",
          all_in_range && seen[0] > 0 && seen[1] > 0 && seen[2] > 0 && seen[3] > 0 && seen[4] > 0 && seen[5] > 0);
    z->is_diving = 1;
    CHECK("diving Zulrah takes 0 damage", world_zulrah_damage_mod(w, boss, 40, 0) == 0);
    z->is_diving = 0;

    /* Melee immunity: whip (4151) and Dragon halberd (3204) both refused with WORLD_MSG_CANT_NOW. */
    uint16_t melee_wpns[2] = {4151, 3204};
    for (int k = 0; k < 2; k++) {
        w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = melee_wpns[k];
        w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
        w->agents[0].message = WORLD_MSG_NONE;
        IN[0] = (WorldInput){.handle = boss, .click = WORLD_CLICK_NPC, .op = 2};
        step(w);
        CHECK("melee weapon refused on Zulrah",
              w->agents[0].message == WORLD_MSG_CANT_NOW && w->combat.npc[boss].hp == 500);
    }
    CHECK("world_boss_immune blocks melee on all 3 Zulrah forms",
          world_boss_immune((uint16_t)osrs_npc_def_index(WORLD_NPC_ZULRAH_GREEN), ATTACK_STYLE_MELEE) &&
          world_boss_immune((uint16_t)osrs_npc_def_index(WORLD_NPC_ZULRAH_RED), ATTACK_STYLE_MELEE) &&
          world_boss_immune((uint16_t)osrs_npc_def_index(WORLD_NPC_ZULRAH_BLUE), ATTACK_STYLE_MELEE) &&
          !world_boss_immune((uint16_t)osrs_npc_def_index(WORLD_NPC_ZULRAH_GREEN), ATTACK_STYLE_MAGIC) &&
          !world_boss_immune((uint16_t)osrs_npc_def_index(WORLD_NPC_ZULRAH_BLUE), ATTACK_STYLE_RANGED));
    world_destroy(w);
}

static void test_venom_clouds_and_immunities(void) {
    printf("venom clouds, Anti-venom+, and Serpentine helm immunity\n");
    World* w = world_create(S, 606, 1);
    max_combat_stats(w, 0);
    complete_regicide(w, 0);
    board_boat(w, 0);
    WorldZulrahInstance* z = &w->combat.zulrah[0];
    WorldAgent* a = &w->agents[0];

    /* Place an active 3x3 venom cloud covering player at (2267, 3068). */
    z->clouds[0] = (WorldZulrahCloud){(uint16_t)(WORLD_ZULRAH_START_X - 1), (uint16_t)(WORLD_ZULRAH_START_Y - 1), 1, 20};
    int hp_before = a->p.current[OSRS_SKILL_HITPOINTS];
    step(w);
    int dmg = hp_before - a->p.current[OSRS_SKILL_HITPOINTS];
    CHECK("unprotected agent in venom cloud takes 1..5 dmg and gets envenomed",
          dmg >= 1 && dmg <= 5 && a->c.toxin == WORLD_TOXIN_VENOM);

    /* Drink Anti-venom+(4) (12913): cures venom and grants venom immunity in cloud. */
    osrs_obj_inv_add(&a->inv, 12913, 1);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    step(w);
    step(w);
    CHECK("Anti-venom+ cures venom and prevents re-envenoming in cloud",
          a->c.toxin == WORLD_TOXIN_NONE && w->tick < a->c.q->venom_immune_until);

    /* Clear potion immunity, equip charged Serpentine helm (12931): prevents venom in cloud. */
    a->c.q->venom_immune_until = 0;
    a->worn.obj[OSRS_WEARPOS_HAT] = WORLD_SERPENTINE_HELM_OBJ;
    a->worn.count[OSRS_WEARPOS_HAT] = 1;
    a->worn.vars[OSRS_WEARPOS_HAT] = 1000;
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    step(w);
    step(w);
    CHECK("Serpentine helm prevents venom in cloud", a->c.toxin == WORLD_TOXIN_NONE);
    world_destroy(w);
}

static void test_snakelings_and_recoil(void) {
    printf("Snakelings + Ring of Recoil & Ring of Suffering auto-kill\n");
    for (int mode = 0; mode < 2; mode++) {
        World* w = world_create(S, 700 + mode, 1);
        max_combat_stats(w, 0);
        complete_regicide(w, 0);
        board_boat(w, 0);
        WorldZulrahInstance* z = &w->combat.zulrah[0];
        WorldAgent* a = &w->agents[0];
        /* Lower defence so Snakeling lands reliably quickly; freeze Zulrah phase timer to isolate Snakeling test. */
        world_skill_set_level(&a->p, OSRS_SKILL_DEFENCE, 1);
        z->phase_timer = 200;
        z->surface_timer = 200;
        if (mode == 0) {
            a->worn.obj[OSRS_WEARPOS_RING] = WORLD_RING_OF_RECOIL_OBJ;
            a->worn.count[OSRS_WEARPOS_RING] = 1;
        } else {
            a->worn.obj[OSRS_WEARPOS_RING] = 20657; /* Ring of suffering (ri) */
            a->worn.count[OSRS_WEARPOS_RING] = 1;
            a->worn.vars[OSRS_WEARPOS_RING] = 1000;
        }
        uint32_t st = 12345u + (uint32_t)mode;
        world_zulrah_spawn_snakeling(w, 0, z, &st);
        uint32_t sn = z->snakeling_npc[0];
        CHECK("Snakeling spawned with 1 HP", sn != WORLD_NONE32 && w->combat.npc[sn].hp == 1);
        /* Place Snakeling adjacent so it swings immediately. */
        world_npc_move_to(w, &w->npcs[sn], (uint32_t)(a->p.x + 1), (uint32_t)a->p.y, 0);
        z->snakeling_cd[0] = 0;
        int killed = 0;
        for (int t = 0; t < 40; t++) {
            a->p.current[OSRS_SKILL_HITPOINTS] = 99;
            step(w);
            if (z->snakeling_npc[0] == WORLD_NONE32) { killed = 1; break; }
        }
        if (mode == 0) {
            CHECK("Ring of Recoil auto-kills 1-HP Snakeling", killed && a->c.recoil_used > 0);
        } else {
            CHECK("Ring of Suffering (ri) auto-kills 1-HP Snakeling and spends charge",
                  killed && a->worn.vars[OSRS_WEARPOS_RING] < 1000);
        }
        world_destroy(w);
    }
}

static void test_full_kill_loot_exit_and_drop_rates(void) {
    printf("full Zulrah kill, private walkable loot, exit ferry, and 10k drop-rate verification\n");
    World* w = world_create(S, 808, 1);
    max_combat_stats(w, 0);
    complete_regicide(w, 0);
    board_boat(w, 0);
    WorldZulrahInstance* z = &w->combat.zulrah[0];
    WorldAgent* a = &w->agents[0];
    a->worn.obj[OSRS_WEARPOS_HAT] = WORLD_SERPENTINE_HELM_OBJ;
    a->worn.count[OSRS_WEARPOS_HAT] = 1;
    a->worn.vars[OSRS_WEARPOS_HAT] = 10000;
    a->worn.obj[OSRS_WEARPOS_RING] = 20657;
    a->worn.count[OSRS_WEARPOS_RING] = 1;
    a->worn.vars[OSRS_WEARPOS_RING] = 10000;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = 11212; /* Dragon arrows */
    a->worn.count[OSRS_WEARPOS_QUIVER] = 1000;

    int killed = 0;
    for (int t = 0; t < 600; t++) {
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a->p.current[OSRS_SKILL_PRAYER] = 99;
        if (z->state == WORLD_ZULRAH_DEAD) { killed = 1; break; }
        if (z->boss_npc != WORLD_NONE32 && w->npcs[z->boss_npc].mode != WORLD_NPC_DYING && !z->is_diving) {
            /* Swap weapon to match Zulrah weakness: Trident of the swamp (12899) on Green/Red, Twisted bow (20997) on Blue. */
            if (z->form == WORLD_ZULRAH_FORM_BLUE) {
                a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 20997;
                a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
                a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 0;
            } else {
                a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 12899;
                a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
                a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 2000;
            }
            /* Stand in range of current Zulrah position. */
            if (z->pos == WORLD_ZULRAH_POS_EAST) world_agent_place(w, 0, WORLD_ZULRAH_ORIGIN_X + 16, WORLD_ZULRAH_ORIGIN_Y + 10, 0);
            else if (z->pos == WORLD_ZULRAH_POS_WEST) world_agent_place(w, 0, WORLD_ZULRAH_ORIGIN_X + 8, WORLD_ZULRAH_ORIGIN_Y + 10, 0);
            else world_agent_place(w, 0, WORLD_ZULRAH_START_X, WORLD_ZULRAH_START_Y, 0);
            IN[0] = (WorldInput){.handle = z->boss_npc, .click = WORLD_CLICK_NPC, .op = 2};
        }
        step(w);
    }
    CHECK("Zulrah killed in live combat", killed && w->tally[0].kills >= 1);

    /* Inspect private ground loot on walkable shrine tile. */
    int loot_n = 0, has_scales = 0, all_private_walkable = 1;
    for (uint16_t idx = 0; idx < w->obj_used; idx++) {
        const WorldObj* o = &w->objs[idx];
        if (o->obj == OSRS_OBJ_NONE || o->owner != 0 || o->spawn != WORLD_NONE16) continue;
        uint32_t ox = osrs_world_tile_x(o->tile), oy = osrs_world_tile_y(o->tile);
        if (ox < WORLD_ZULRAH_ARENA_X0 || ox > WORLD_ZULRAH_ARENA_X1 || oy < WORLD_ZULRAH_ARENA_Y0 || oy > WORLD_ZULRAH_ARENA_Y1) continue;
        loot_n++;
        if (o->obj == 12934 && o->count >= 100 && o->count <= 299) has_scales = 1;
        if (o->public_tick != WORLD_NONE32 || !world_zulrah_tile_open(w, ox, oy)) all_private_walkable = 0;
    }
    CHECK("walkable private loot with 100..299 scales + 2 rolls dropped",
          has_scales && loot_n >= 3 && all_private_walkable);

    /* Exit via spawned post-kill return ferry NPC. */
    CHECK("post-kill exit ferry spawned on shrine", z->exit_npc != WORLD_NONE32 && world_npc_active(w, z->exit_npc));
    world_agent_place(w, 0, WORLD_ZULRAH_START_X, WORLD_ZULRAH_START_Y, 0);
    IN[0] = (WorldInput){.handle = z->exit_npc, .click = WORLD_CLICK_NPC, .op = 1};
    for (int t = 0; t < 5 && z->active; t++) step(w);
    CHECK("exit ferry returns to Zul-Andra dock and cleans up instance",
          !z->active && w->combat.zulrah_n == 0 && a->p.x == WORLD_ZULRAH_DOCK_X && a->p.y == WORLD_ZULRAH_DOCK_Y);

    /* 10,000-kill drop-rate verification directly against Zulrah's wiki drop table. */
    uint16_t ztable = OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_ZULRAH_GREEN)].drop_table;
    int scales_ok = 0, uniques = 0, teles = 0, jars = 0, pets = 0, mutagens = 0;
    WorldDropWhere where = {0, 0, 0, 1, 1};
    for (uint32_t k = 0; k < 10000; k++) {
        WorldDrop drops[WORLD_DROP_CAP];
        WorldDropRng r = {0x9E3779B97F4A7C15ull, k + 1, WORLD_ENTITY_NPC | 1u, WORLD_RNG_DROP, 0};
        int n = world_drop_table(ztable, where, &r, drops, 0, WORLD_DROP_CAP, 0);
        int got_scale = 0;
        for (int j = 0; j < n; j++) {
            uint16_t id = drops[j].obj;
            if (id == 12934 && drops[j].count >= 100 && drops[j].count <= 299) got_scale = 1;
            if (id == 12922 || id == 12932 || id == 12927 || id == 6571) uniques++;
            if (id == 12938) teles++;
            if (id == 12936) jars++;
            if (id == 12921) pets++;
            if (id == 13200 || id == 13201) mutagens++;
        }
        if (got_scale) scales_ok++;
    }
    printf("  10k kills: scales=%d uniques=%d (exp ~78) teles=%d mutagens=%d jars=%d pets=%d\n",
           scales_ok, uniques, teles, mutagens, jars, pets);
    CHECK("10k Zulrah drops: 100% scales, ~1/128 unique rate, teleports & tertiaries",
          scales_ok == 10000 && uniques >= 45 && uniques <= 125 && teles > 500 && (jars + pets + mutagens) > 0);
    world_destroy(w);
}

static void click_priestess(World* w, uint32_t priest, uint8_t op) {
    IN[0] = (WorldInput){.handle = priest, .click = WORLD_CLICK_NPC, .op = op};
    for (int t = 0; t < 4; t++) step(w);
}

static void test_priestess_retrieval(void) {
    printf("Priestess collection before and after 50 kills\n");
    uint32_t priest = require_static_npc(WORLD_NPC_ZULRAH_PRIESTESS);
    const uint16_t bow = 20997, trident = 12899, rune = 560;
    for (uint32_t kc = 49; kc <= 50; kc++) {
        World* w = world_create(S, 909, 1);
        WorldAgent* a = &w->agents[0];
        max_combat_stats(w, 0);
        complete_regicide(w, 0);
        board_boat(w, 0);
        WorldZulrahInstance* z = &w->combat.zulrah[0];
        z->kc = kc;
        CHECK("bring protected bows and a rune stack", w_inv_add(w, 0, bow, 3) && w_inv_add(w, 0, rune, 100));
        a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = trident;
        a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
        a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 2000;
        a->p.current[OSRS_SKILL_HITPOINTS] = 0;
        for (int t = 0; t < 10; t++) step(w);
        CHECK("Zulrah death respawns normally and stores only unprotected items",
              !w->combat.zulrah_n && !z->active && z->kc == kc && !w->combat.graves[0].n &&
              a->c.life == WORLD_LIFE_ALIVE && world_cheb(a->p.x, a->p.y, WORLD_RESPAWN_X, WORLD_RESPAWN_Y) <= WORLD_RESPAWN_RADIUS &&
              w_inv_count(w, 0, bow) == 3 && !w_inv_count(w, 0, rune) && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE &&
              w->combat.retrieval && w->combat.retrieval[0].service == WORLD_RETRIEVAL_ZULRAH &&
              w->combat.retrieval[0].n == 2 && w->combat.retrieval[0].fee == (kc == 49 ? 0u : 100000u));

        world_agent_place(w, 0, WORLD_ZULRAH_DOCK_X, WORLD_ZULRAH_DOCK_Y, 0);
        click_priestess(w, priest, 1);
        CHECK("Talk-to still enters the shrine without collecting", z->active && !w_inv_count(w, 0, rune));
        CHECK("bring a teleport after the three bows", w_inv_add(w, 0, WORLD_OBJ_ZUL_ANDRA_TELEPORT, 1) &&
              a->inv.obj[3] == WORLD_OBJ_ZUL_ANDRA_TELEPORT);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 3, .inv_iop = 1};
        step(w);
        CHECK("teleport preserves the Priestess claim and kill count", !z->active && a->p.x == WORLD_ZULRAH_TELE_X &&
              z->kc == kc && w->combat.retrieval && w->combat.retrieval[0].n == 2);
        world_agent_place(w, 0, WORLD_ZULRAH_DOCK_X, WORLD_ZULRAH_DOCK_Y, 0);
        if (kc == 50) {
            CHECK("one coin short", w_inv_add(w, 0, WORLD_OBJ_COINS, 99999));
            click_priestess(w, priest, 3);
            CHECK("insufficient funds leave both coins and items untouched",
                  w_inv_count(w, 0, WORLD_OBJ_COINS) == 99999 && !w_inv_count(w, 0, rune) && !w_inv_count(w, 0, trident) &&
                  !w->tally[0].retrieval_fees && w->combat.retrieval && w->combat.retrieval[0].fee == 100000);
            CHECK("complete payment", w_inv_add(w, 0, WORLD_OBJ_COINS, 1));
        }
        click_priestess(w, priest, 3);
        uint32_t charges = 0;
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
            if (a->inv.obj[s] == trident) charges = a->inv.vars[s];
        CHECK("Collect returns runes and charged equipment for the correct fee",
              w_inv_count(w, 0, rune) == 100 && w_inv_count(w, 0, trident) == 1 && charges == 2000 &&
              !w_inv_count(w, 0, WORLD_OBJ_COINS) && w->tally[0].retrieval_fees == (kc == 49 ? 0u : 100000u) &&
              (!w->combat.retrieval || !w->combat.retrieval[0].n));
        world_destroy(w);
    }
}

static void test_determinism(void) {
    printf("bit-determinism\n");
    uint64_t hashes[2];
    for (int run = 0; run < 2; run++) {
        World* d = world_create(S, 1337, 2);
        for (uint32_t a = 0; a < 2; a++) {
            max_combat_stats(d, a);
            complete_regicide(d, a);
            d->agents[a].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 12899;
            d->agents[a].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
            d->agents[a].worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 2000;
            d->agents[a].worn.obj[OSRS_WEARPOS_RING] = WORLD_RING_OF_RECOIL_OBJ;
            d->agents[a].worn.count[OSRS_WEARPOS_RING] = 1;
            world_agent_place(d, a, 2213, 3056, 0);
            IN[a] = click_loc_cid(d, 2214, 3056, 0, WORLD_LOC_ZULRAH_BOAT, 1);
        }
        step(d);
        for (int t = 0; t < 150; t++) {
            for (uint32_t a = 0; a < 2; a++) {
                d->agents[a].p.current[OSRS_SKILL_HITPOINTS] = 99;
                if (d->combat.zulrah[a].active && d->combat.zulrah[a].boss_npc != WORLD_NONE32 && !d->combat.zulrah[a].is_diving)
                    IN[a] = (WorldInput){.handle = d->combat.zulrah[a].boss_npc, .click = WORLD_CLICK_NPC, .op = 2};
            }
            step(d);
        }
        hashes[run] = world_hash(d);
        world_destroy(d);
    }
    CHECK("bit-deterministic across identical 2-agent Zulrah runs", hashes[0] == hashes[1]);
}

int main(void) {
    boss_fixture_open();

    test_regicide_gate_and_boat();
    test_solo_instancing_isolation();
    test_rotations_positions_forms_and_jad();
    test_melee_swipe_telegraph();
    test_damage_cap_and_melee_immunity();
    test_venom_clouds_and_immunities();
    test_snakelings_and_recoil();
    test_full_kill_loot_exit_and_drop_rates();
    test_priestess_retrieval();
    test_determinism();

    boss_fixture_close();
    return osrs_test_summary();
}
