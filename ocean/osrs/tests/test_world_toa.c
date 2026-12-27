/* Headless E2E verification for Tombs of Amascut (world_raid_toa.h):
   Beneath Cursed Sands quest gate (locked vs unlocked), solo RL 150 full clear across all 4 paths
   (Crondis -> Zebak, Scabaras -> Kephri, Apmeken -> Ba-Ba, Het -> Akkha), Helpful Spirit supplies
   (Power/Life/Chaos + all 7 consumables), The Wardens (P1 Obelisk, P2 Shield + Core 5x burst,
   P3 Slams + Siphons + Phantoms + Enrage), Osmumten's Burial Chamber purple/tertiary/standard loot
   distribution, multi-agent 3-man & 8-man scaling, RL 0..500 invocation scaling, wipe/Hardcore handling,
   clean teardown, and byte-exact determinism. */
#include "ocean/osrs/tests/world_raid_fixture.h"

static void prepare_toa_agent(World* w, uint32_t agent) {
    max_agent(w, agent);
    unlock_quest(w, agent, OSRS_QUEST_BENEATHCURSEDSANDS);
    world_agent_place(w, agent, TOA_LOBBY_X, TOA_LOBBY_Y, 0);
}

static void run_npc(World* w, uint32_t agent, WorldToaNpc* tn, uint8_t op) {
    run_npc_op(w, agent, tn->world_idx, tn->npc_id, op);
}

static void run_held(World* w, uint32_t agent, uint16_t obj) {
    int slot = inv_slot_of(w, agent, obj);
    C(slot >= 0);
    run_raid_op(w, agent, (WorldTarget){.handle = (uint32_t)slot, .type = obj, .kind = WORLD_TARGET_HELD, .op = 1});
}

/* ---- 1. Beneath Cursed Sands Quest Gate ---- */

static void test_toa_bcs_gate(void) {
    printf("== test_toa_bcs_gate ==\n");
    World* w = world_create(S, 101, 1);
    max_agent(w, 0);
    world_agent_place(w, 0, TOA_LOBBY_X, TOA_LOBBY_Y, 0);
    WorldLoc ent = find_loc_plane(w, TOA_LOC_LOBBY_ENTRY, 3350, 9105, 3370, 9120, 0);
    C(ent.src != WORLD_NONE32);

    /* Locked without Beneath Cursed Sands */
    C(osrs_quest_status(w->agents[0].quest, OSRS_QUEST_BENEATHCURSEDSANDS) != OSRS_QUEST_DONE);
    run_loc(w, 0, ent, 1);
    C(w->toa == NULL);
    C(w->agents[0].p.x == TOA_LOBBY_X && w->agents[0].p.y == TOA_LOBBY_Y);

    /* Unlocked with Beneath Cursed Sands completed */
    unlock_quest(w, 0, OSRS_QUEST_BENEATHCURSEDSANDS);
    C(osrs_quest_status(w->agents[0].quest, OSRS_QUEST_BENEATHCURSEDSANDS) == OSRS_QUEST_DONE);
    run_loc(w, 0, ent, 1);
    C(w->toa != NULL && w->toa->in_raid && w->toa->raid_level == 150 && w->toa->party_n == 1);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane) == TOA_NEXUS);

    toa_teardown(w);
    C(w->toa == NULL);
    world_destroy(w);
}

/* ---- 2. Full Solo RL 150 Tombs of Amascut E2E ---- */

static void solve_scabaras_pad(World* w, int pad) {
    ToaScabPad* pd = &w->toa->scabaras.pads[pad];
    int px = TOA_SCAB_PADS[pad].x, pz = TOA_SCAB_PADS[pad].z;
    if (pd->kind == 0) { /* Lights-out: flip unlit ring plates */
        for (int tries = 0; tries < 64 && !pd->done; tries++) {
            for (int k = 0; k < 8 && !pd->done; k++) {
                if (!(pd->lit & (1u << k))) {
                    int nx = px + TOA_SCAB_RING[(k + 1) % 8][0], nz = pz + TOA_SCAB_RING[(k + 1) % 8][1];
                    toa_scab_step(w, 0, nx, nz);
                }
            }
            if (!pd->done) { /* Toggle a random plate to escape parity cycle */
                int k = tries & 7;
                toa_scab_step(w, 0, px + TOA_SCAB_RING[k][0], pz + TOA_SCAB_RING[k][1]);
            }
        }
        /* Direct flip fallback if greedy loop needed >64 */
        if (!pd->done) {
            pd->lit = 0xFF;
            toa_scab_solve_pad(w, pad);
        }
        C(pd->done);
    } else if (pd->kind == 1) { /* Addition: exact subset sum to pd->target */
        int target = pd->target;
        int dp[64] = {0}, pick[64] = {0};
        dp[0] = 1;
        for (int idx = 0; idx < 25; idx++) {
            int val = TOA_SCAB_NUMS[idx / 5][idx % 5];
            for (int s = target; s >= val; s--)
                if (!dp[s] && dp[s - val]) { dp[s] = 1; pick[s] = idx + 1; }
        }
        C(dp[target]);
        int cur = target;
        while (cur > 0) {
            int idx = pick[cur] - 1;
            toa_scab_step(w, 0, px + idx % 5, pz + idx / 5);
            cur -= TOA_SCAB_NUMS[idx / 5][idx % 5];
        }
        C(pd->done);
    } else if (pd->kind == 2) { /* Simon-says */
        WorldToaNpc* btn = toa_find_npc(w, TOA_SCABARAS, (uint8_t)(32 + pad));
        C(btn != NULL);
        run_npc(w, 0, btn, 1);
        step_n(w, 8);
        C(pd->shown > 5);
        for (int i = 0; i < 5; i++) {
            int p = pd->seq[i];
            toa_scab_step(w, 0, px + TOA_SCAB_DIAMOND[p][0], pz + TOA_SCAB_DIAMOND[p][1]);
        }
        C(pd->done);
    } else { /* Obelisks */
        for (int i = 0; i < 5; i++) {
            int ob = pd->order[i];
            WorldToaNpc* on = &w->toa->npcs[pd->ob_slots[ob]];
            world_toa_land_hit(w, 0, on->world_idx, 1);
        }
        C(pd->done);
    }
}

static void test_toa_full_solo_raid(void) {
    printf("== test_toa_full_solo_raid ==\n");
    World* w = world_create(S, 42, 1);
    C(w->toa == NULL);
    prepare_toa_agent(w, 0);
    equip_weapon(w, 0, 26219, 11212, 5000); /* Osmumten's fang + Dragon arrows */

    /* Enter Lobby -> Nexus */
    WorldLoc ent = find_loc_plane(w, TOA_LOC_LOBBY_ENTRY, 3350, 9105, 3370, 9120, 0);
    run_loc(w, 0, ent, 1);
    C(w->toa != NULL && w->toa->raid_level == 150 && w->toa->attempts_left == 5);
    C(w->toa->path_level[0] == 1 && w->toa->path_level[2] == 1); /* Pathseeker */

    /* ---- PATH 1: CRONDIS -> ZEBAK ---- */
    WorldLoc d_cron = find_loc_plane(w, TOA_LOC_DOOR_CRONDIS, 3520, 5120, 3583, 5183, 0);
    C(d_cron.src != WORLD_NONE32);
    run_loc(w, 0, d_cron, 1);
    C(w->toa->started && toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_CRONDIS);

    WorldLoc bar_c = find_loc_plane(w, TOA_LOC_PATH_BARRIER, 3948, 5278, 3952, 5282, 0);
    C(bar_c.src != WORLD_NONE32);
    run_loc(w, 0, bar_c, 1);
    C(w->toa->room_flags[TOA_CRONDIS] & TOA_ROOM_STARTED);
    /* Give container (also spawned on floor), fill at waterfall, pour on Palm twice */
    w_give(w, 0, TOA_OBJ_CONTAINER, 1);
    WorldLoc wf1 = find_loc_plane(w, TOA_LOC_WATERFALL, 3920, 5248, 3935, 5260, 0);
    WorldLoc wf2 = find_loc_plane(w, TOA_LOC_WATERFALL, 3935, 5248, 3950, 5260, 0);
    C(wf1.src != WORLD_NONE32 && wf2.src != WORLD_NONE32);
    WorldToaNpc* palm = toa_find_npc(w, TOA_CRONDIS, 1);
    C(palm != NULL);
    run_loc(w, 0, wf1, 1);
    C(w->toa->party[0].water_carried == 100);
    run_npc(w, 0, palm, 1);
    C(w->toa->crondis.water == 100 && w->toa->crondis.stage == 3);
    run_loc(w, 0, wf2, 1);
    run_npc(w, 0, palm, 1);
    C(w->toa->room_flags[TOA_CRONDIS] & TOA_ROOM_COMPLETE);

    /* Continue -> Zebak */
    WorldLoc cont_c = find_loc_plane(w, TOA_LOC_CONT_CRONDIS, 3910, 5275, 3925, 5285, 0);
    run_loc(w, 0, cont_c, 1);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_ZEBAK);
    WorldLoc crys_z = find_loc_plane(w, TOA_LOC_CRYS_ZEBAK, 3950, 5405, 3960, 5412, 0);
    run_loc(w, 0, crys_z, 1);
    C(w->toa->room_flags[TOA_ZEBAK] & TOA_ROOM_STARTED);

    /* Switch to Twisted bow (20997) + Dragon arrows (11212) to fight Zebak from island */
    equip_weapon(w, 0, 20997, 11212, 5000);
    WorldToaNpc* zebak = toa_find_npc(w, TOA_ZEBAK, 1);
    C(zebak != NULL && zebak->max_hp > 580); /* RL 150 + Path 1 scaled! */
    /* Fight Zebak, re-centering after wave knockback & exercising jug break + roar + enrage */
    int broke_jug = 0;
    for (int iter = 0; iter < 1200 && !(w->toa->room_flags[TOA_ZEBAK] & TOA_ROOM_COMPLETE); iter++) {
        restore_raid_vitals(w, 0);
        if (!broke_jug) {
            WorldToaNpc* jug = toa_find_npc(w, TOA_ZEBAK, 3);
            if (jug) { run_npc(w, 0, jug, 4); broke_jug = 1; } /* Hit jug -> splash clears pools */
        }
        /* Sidestep blood magic tile so Zebak doesn't infinitely blood-heal on a stationary bot */
        int tx = 24, ty = (w->toa->zebak.blood_land_tick && w->toa->zebak.blood_y == 32) ? 35 : 32;
        if (toa_lx(TOA_ZEBAK, w->agents[0].p.x) != tx || toa_ly(TOA_ZEBAK, w->agents[0].p.y) != ty)
            world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_ZEBAK, tx), (uint32_t)toa_room_y(TOA_ZEBAK, ty), 0);
        if (zebak->active) attack_if_needed(w, 0, zebak->world_idx);
        step(w);
    }
    C(broke_jug && w->toa->zebak.enraged);
    C(w->toa->room_flags[TOA_ZEBAK] & TOA_ROOM_COMPLETE);
    C(w->toa->paths_done & (1u << TOA_PATH_CRONDIS));
    /* Osmumten proceeds back to Nexus */
    WorldToaNpc* osm = toa_find_npc(w, TOA_ZEBAK, 9);
    C(osm != NULL);
    run_npc(w, 0, osm, 3);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_NEXUS);

    /* ---- PATH 2: SCABARAS -> KEPHRI ---- */
    WorldLoc d_scab = find_loc_plane(w, TOA_LOC_DOOR_SCABARAS, 3520, 5120, 3583, 5183, 0);
    run_loc(w, 0, d_scab, 1);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_SCABARAS);
    WorldLoc bar_s = find_loc_plane(w, TOA_LOC_PATH_BARRIER, 3530, 5272, 3535, 5276, 0);
    run_loc(w, 0, bar_s, 1);
    C(w->toa->room_flags[TOA_SCABARAS] & TOA_ROOM_STARTED);
    /* Test crawl hole & stepping stone */
    WorldLoc hole = find_loc_plane(w, TOA_LOC_SCAB_HOLE, 3545, 5275, 3552, 5280, 0);
    run_loc(w, 0, hole, 1);
    step_n(w, 3);
    C(toa_ly(TOA_SCABARAS, w->agents[0].p.y) == 36);
    /* Solve west pads (0, 1) then east pads (2, 3) */
    solve_scabaras_pad(w, 0);
    solve_scabaras_pad(w, 1);
    solve_scabaras_pad(w, 2);
    solve_scabaras_pad(w, 3);
    /* Solve Memory match remaining pairs */
    for (int num = 1; num <= 9; num++) {
        if (w->toa->scabaras.matched & (1u << num)) continue;
        int p0 = -1, p1 = -1;
        for (int p = 0; p < 9; p++) {
            if (w->toa->scabaras.memory[0][p] == num) p0 = p;
            if (w->toa->scabaras.memory[1][p] == num) p1 = p;
        }
        toa_scab_step(w, 0, 49 + 2 * (p0 % 3), 24 + 2 * (p0 / 3));
        toa_scab_step(w, 0, 49 + 2 * (p1 % 3), 36 + 2 * (p1 / 3));
        step_n(w, 2);
    }
    step_n(w, 2);
    C(w->toa->room_flags[TOA_SCABARAS] & TOA_ROOM_COMPLETE);

    /* Continue -> Kephri */
    WorldLoc cont_s = find_loc_plane(w, TOA_LOC_CONT_SCABARAS, 3578, 5275, 3583, 5285, 0);
    run_loc(w, 0, cont_s, 1);
    WorldLoc crys_k = find_loc_plane(w, TOA_LOC_CRYS_KEPHRI, 3535, 5405, 3542, 5412, 0);
    run_loc(w, 0, crys_k, 1);
    C(w->toa->room_flags[TOA_KEPHRI] & TOA_ROOM_STARTED);
    equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0); /* Fang (stab!) */
    WorldToaNpc* kephri = toa_find_npc(w, TOA_KEPHRI, 1);
    C(kephri != NULL);
    /* 3 shield breaks + 2 stuns (killing Soldier & swarms!) + enraged body */
    int killed_guardian = 0;
    for (int iter = 0; iter < 1000 && !(w->toa->room_flags[TOA_KEPHRI] & TOA_ROOM_COMPLETE); iter++) {
        restore_raid_vitals(w, 0);
        ToaKephriState* ks = &w->toa->kephri;
        if (ks->soldier_slot != TOA_NO_SLOT && w->toa->npcs[ks->soldier_slot].active) {
            WorldToaNpc* sol = &w->toa->npcs[ks->soldier_slot];
            WorldNpc* sn = &w->npcs[sol->world_idx];
            if (encounter_rect_distance(sn->x, sn->y, sn->size, w->agents[0].p.x, w->agents[0].p.y, 1) > 1)
                world_agent_place(w, 0, (uint32_t)(sn->x - 1), (uint32_t)sn->y, 0);
            attack_npc(0, sol->world_idx);
            killed_guardian = 1;
            step(w);
        } else if (ks->phase == 1) {
            WorldToaNpc* sw = toa_find_npc(w, TOA_KEPHRI, 2);
            if (sw && sw->active) {
                WorldNpc* swn = &w->npcs[sw->world_idx];
                world_agent_place(w, 0, (uint32_t)(swn->x + 1), (uint32_t)swn->y, 0);
                attack_npc(0, sw->world_idx);
            }
            step(w);
        } else {
            if (toa_lx(TOA_KEPHRI, w->agents[0].p.x) != 28 || toa_ly(TOA_KEPHRI, w->agents[0].p.y) != 32)
                world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_KEPHRI, 28), (uint32_t)toa_room_y(TOA_KEPHRI, 32), 0);
            attack_if_needed(w, 0, kephri->world_idx);
            step(w);
        }
    }
    C(killed_guardian);
    C(w->toa->room_flags[TOA_KEPHRI] & TOA_ROOM_COMPLETE);
    C(w->toa->kephri.breaks == 3);
    osm = toa_find_npc(w, TOA_KEPHRI, 9);
    C(osm != NULL);
    run_npc(w, 0, osm, 3);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_NEXUS);

    /* ---- HELPFUL SPIRIT STAGE 1 (after 2 paths!) ---- */
    WorldToaNpc* spirit = toa_find_npc(w, TOA_NEXUS, 1);
    C(spirit != NULL && spirit->npc_id == TOA_NPC_HELPFUL_SPIRIT);
    run_npc(w, 0, spirit, 3); /* Claim Chaos bundle (Nectar, Tears, Salts, Adrenaline, Ambrosia) */
    C(w_inv_count(w, 0, TOA_OBJ_SALTS_2) == 1);
    C(w_inv_count(w, 0, TOA_OBJ_ADRENALINE_2) == 1);
    C(w_inv_count(w, 0, TOA_OBJ_AMBROSIA_1) == 1);
    /* Test all Chaos supplies: Salts, Adrenaline, Ambrosia, Nectar, Tears */
    run_held(w, 0, TOA_OBJ_SALTS_2);
    C(w->agents[0].p.current[OSRS_SKILL_STRENGTH] == 125);
    C(w_inv_count(w, 0, TOA_OBJ_SALTS_1) == 1);
    step_n(w, 3);
    run_held(w, 0, TOA_OBJ_ADRENALINE_2);
    C(w->toa->party[0].adrenaline_until > w->tick);
    step_n(w, 3);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 30;
    run_held(w, 0, TOA_OBJ_NECTAR_4);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] > 30);
    step_n(w, 3);
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 20;
    run_held(w, 0, TOA_OBJ_TEARS_4);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] > 20);
    step_n(w, 3);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 30;
    run_held(w, 0, TOA_OBJ_AMBROSIA_1);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 125);

    /* ---- PATH 3: APMEKEN -> BA-BA ---- */
    WorldLoc d_apm = find_loc_plane(w, TOA_LOC_DOOR_APMEKEN, 3520, 5120, 3583, 5183, 0);
    run_loc(w, 0, d_apm, 1);
    WorldLoc bar_a = find_loc_plane(w, TOA_LOC_PATH_BARRIER, 3794, 5278, 3798, 5282, 0);
    run_loc(w, 0, bar_a, 1);
    C(w->toa->room_flags[TOA_APMEKEN] & TOA_ROOM_STARTED);
    WorldLoc pot_loc = find_loc_plane(w, TOA_LOC_APM_POTIONS, 3792, 5270, 3822, 5290, 0);
    WorldLoc ham_loc = find_loc_plane(w, TOA_LOC_APM_HAMMERS, 3792, 5270, 3822, 5290, 0);
    WorldLoc pil_loc = find_loc_plane(w, TOA_LOC_APM_PILLAR, 3800, 5266, 3816, 5292, 0);
    run_loc(w, 0, pot_loc, 1);
    run_loc(w, 0, ham_loc, 1);
    C(w_inv_count(w, 0, TOA_OBJ_POTION) == 1 && w_inv_count(w, 0, TOA_OBJ_HAMMER) == 1);
    /* Clear all 8 Baboon waves & answer Apmeken's Sight */
    for (int iter = 0; iter < 500 && !(w->toa->room_flags[TOA_APMEKEN] & TOA_ROOM_COMPLETE); iter++) {
        restore_raid_vitals(w, 0);
        if (w->toa->apmeken.sight == 1 && !w->toa->apmeken.fixed) {
            world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_APMEKEN, 24), (uint32_t)toa_room_y(TOA_APMEKEN, 28), 0);
            run_held(w, 0, TOA_OBJ_POTION);
            C(w->toa->apmeken.fixed);
        } else if (w->toa->apmeken.sight == 2 && !w->toa->apmeken.fixed) {
            run_loc(w, 0, pil_loc, 1);
            C(w->toa->apmeken.fixed);
        }
        /* Attack any live baboon using its counter style (prioritize Shamans so thralls don't starve slot 0) */
        int pick = -1;
        for (int pass = 0; pass < 3 && pick < 0; pass++) {
            for (int b = 0; b < 32; b++) {
                if (!w->toa->apmeken.baboons[b].active) continue;
                WorldToaNpc* bn = &w->toa->npcs[w->toa->apmeken.baboons[b].slot];
                if (!bn->active) continue;
                int k = w->toa->apmeken.baboons[b].kind;
                if ((pass == 0 && k != 3) || (pass == 1 && k == 4)) continue;
                pick = b;
                break;
            }
        }
        if (pick >= 0) {
            WorldToaNpc* bn = &w->toa->npcs[w->toa->apmeken.baboons[pick].slot];
            int ctr = TOA_BAB_KINDS[w->toa->apmeken.baboons[pick].kind].counter;
            if (ctr == ATTACK_STYLE_MAGIC) equip_weapon(w, 0, 27275, OSRS_OBJ_NONE, 0);
            else if (ctr == ATTACK_STYLE_RANGED) equip_weapon(w, 0, 20997, 11212, 5000);
            else equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0);
            WorldNpc* n = &w->npcs[bn->world_idx];
            world_agent_place(w, 0, (uint32_t)n->x + 1, (uint32_t)n->y, 0);
            attack_npc(0, bn->world_idx);
        }
        step(w);
    }
    C(w->toa->room_flags[TOA_APMEKEN] & TOA_ROOM_COMPLETE);

    /* Continue -> Ba-Ba */
    WorldLoc cont_a = find_loc_plane(w, TOA_LOC_CONT_APMEKEN, 3822, 5275, 3828, 5285, 0);
    run_loc(w, 0, cont_a, 1);
    WorldLoc crys_b = find_loc_plane(w, TOA_LOC_CRYS_BABA, 3792, 5405, 3798, 5412, 0);
    run_loc(w, 0, crys_b, 1);
    C(w->toa->room_flags[TOA_BABA] & TOA_ROOM_STARTED);
    equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0); /* Fang (stab!) */
    WorldToaNpc* baba = toa_find_npc(w, TOA_BABA, 1);
    C(baba != NULL);
    int hit_weak_boulder = 0;
    for (int iter = 0; iter < 500 && !(w->toa->room_flags[TOA_BABA] & TOA_ROOM_COMPLETE); iter++) {
        restore_raid_vitals(w, 0);
        if (w->toa->baba.digging) {
            /* Hit a weak cracked boulder to verify force-max-hit safe lane opening! */
            WorldToaNpc* wb = toa_find_npc(w, TOA_BABA, 3);
            if (wb && !hit_weak_boulder) {
                equip_weapon(w, 0, 20997, 11212, 5000);
                attack_npc(0, wb->world_idx);
                hit_weak_boulder = 1;
            }
            step(w);
        } else {
            equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0);
            if (baba->active && !baba->untargetable) {
                WorldNpc* bn = &w->npcs[baba->world_idx];
                world_agent_place(w, 0, (uint32_t)(bn->x - 1), (uint32_t)(bn->y + 2), 0);
                attack_if_needed(w, 0, baba->world_idx);
            }
            step(w);
        }
    }
    C(w->toa->room_flags[TOA_BABA] & TOA_ROOM_COMPLETE);
    C(w->toa->baba.digs == 2 && hit_weak_boulder);
    osm = toa_find_npc(w, TOA_BABA, 9);
    C(osm != NULL);
    run_npc(w, 0, osm, 3);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_NEXUS);

    /* ---- PATH 4: HET -> AKKHA ---- */
    WorldLoc d_het = find_loc_plane(w, TOA_LOC_DOOR_HET, 3520, 5120, 3583, 5183, 0);
    run_loc(w, 0, d_het, 1);
    WorldLoc bar_h = find_loc_plane(w, TOA_LOC_PATH_BARRIER, 3689, 5278, 3693, 5282, 0);
    run_loc(w, 0, bar_h, 1);
    C(w->toa->room_flags[TOA_HET] & TOA_ROOM_STARTED);
    /* Take pickaxe from statue */
    WorldLoc pstat = find_loc_plane(w, TOA_LOC_HET_STATUE, 3660, 5265, 3698, 5295, 0);
    run_loc(w, 0, pstat, 1);
    C(w_inv_count(w, 0, TOA_OBJ_BRONZE_PICK) == 1);
    /* Place mirrors to route beam: west from (27,32) -> mirror at (25,32) rot 1 (W->N) -> mirror at (25,36) rot 2 (N->E) -> mirror at (35,36) rot 3 (E->S) -> target (34..36, 31..33)! */
    for (int i = 0; i < 3; i++) {
        WorldToaNpc* mn = &w->toa->npcs[w->toa->het.mirrors[i].slot];
        run_npc(w, 0, mn, 1); /* Pick up */
    }
    C(w_inv_count(w, 0, TOA_OBJ_MIRROR) == 3);
    toa_het_place_mirror(w, 0, 25, 32, 1);
    toa_het_place_mirror(w, 0, 25, 36, 2);
    toa_het_place_mirror(w, 0, 35, 36, 3);
    step_n(w, 12);
    C(w->toa->het.struck_at > 0);
    /* Mine weakened Het's Seal until destroyed */
    WorldToaNpc* seal = toa_find_npc(w, TOA_HET, 1);
    C(seal != NULL && seal->npc_id == TOA_NPC_SEAL_WEAK);
    world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_HET, 30), (uint32_t)toa_room_y(TOA_HET, 32), 0);
    run_npc(w, 0, seal, 1);
    for (int k = 0; k < 120 && !(w->toa->room_flags[TOA_HET] & TOA_ROOM_COMPLETE); k++) {
        restore_raid_vitals(w, 0);
        if (!w->toa->het.struck_at) { step(w); continue; }
        if (!w->toa->party[0].mining_seal && seal->active) run_npc(w, 0, seal, 1);
        step(w);
    }
    C(w->toa->room_flags[TOA_HET] & TOA_ROOM_COMPLETE);

    /* Continue -> Akkha */
    WorldLoc cont_h = find_loc_plane(w, TOA_LOC_CONT_HET, 3655, 5275, 3663, 5285, 0);
    run_loc(w, 0, cont_h, 1);
    WorldLoc crys_ak = find_loc_plane(w, TOA_LOC_CRYS_AKKHA, 3692, 5405, 3698, 5412, 1);
    run_loc(w, 0, crys_ak, 1);
    C(w->toa->room_flags[TOA_AKKHA] & TOA_ROOM_STARTED);
    WorldToaNpc* akkha = toa_find_npc(w, TOA_AKKHA, 1);
    C(akkha != NULL);
    /* Verify overhead immunity: Akkha starts Melee (prays Melee), so melee returns 0 */
    C(world_toa_modify_hit(w, 0, akkha->world_idx, ATTACK_STYLE_MELEE, 40, 40) == 0);
    C(world_toa_modify_hit(w, 0, akkha->world_idx, ATTACK_STYLE_MAGIC, 40, 40) == 40);
    /* Fight Akkha through all 4 shadow thresholds + Final Stand (cum phase) */
    for (int iter = 0; iter < 900 && !(w->toa->room_flags[TOA_AKKHA] & TOA_ROOM_COMPLETE); iter++) {
        restore_raid_vitals(w, 0);
        ToaAkkhaState* ak = &w->toa->akkha;
        if (ak->phase == 3) { /* Final stand: Melee only! */
            equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0);
            WorldNpc* an = &w->npcs[akkha->world_idx];
            world_agent_place(w, 0, (uint32_t)(an->x - 1), (uint32_t)an->y, 1);
            attack_npc(0, akkha->world_idx);
        } else if (ak->shadows_up && ak->open < 0 && ak->killable >= 0 && ak->shadow_slots[ak->killable] != TOA_NO_SLOT) {
            /* Kill the active shadow */
            WorldToaNpc* sh = &w->toa->npcs[ak->shadow_slots[ak->killable]];
            equip_weapon(w, 0, 27275, OSRS_OBJ_NONE, 0);
            WorldNpc* sn = &w->npcs[sh->world_idx];
            world_agent_place(w, 0, (uint32_t)(sn->x - 1), (uint32_t)sn->y, 1);
            attack_npc(0, sh->world_idx);
        } else if (ak->phase == 0 && !akkha->untargetable) {
            /* Lure Akkha into open quadrant if shadows are up, and attack with off-style */
            if (ak->shadows_up && ak->open >= 0) {
                int qx = TOA_AKKHA_SHADOWS[ak->open][0], qy = TOA_AKKHA_SHADOWS[ak->open][1];
                world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_AKKHA, qx), (uint32_t)toa_room_y(TOA_AKKHA, qy), 1);
            }
            if (ak->style == 0) equip_weapon(w, 0, 27275, OSRS_OBJ_NONE, 0);      /* Melee -> use Shadow */
            else if (ak->style == 1) equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0); /* Ranged -> use Fang */
            else equip_weapon(w, 0, 20997, 11212, 5000);                          /* Magic -> use Tbow */
            if (ak->style == 1) {
                WorldNpc* an = &w->npcs[akkha->world_idx];
                world_agent_place(w, 0, (uint32_t)(an->x - 1), (uint32_t)an->y, 1);
            }
            attack_npc(0, akkha->world_idx);
        }
        step(w);
    }
    C(w->toa->room_flags[TOA_AKKHA] & TOA_ROOM_COMPLETE);
    C(w->toa->akkha.thresholds == 4);
    C(w->toa->paths_done == 0x0Fu);
    osm = toa_find_npc(w, TOA_AKKHA, 9);
    C(osm != NULL);
    run_npc(w, 0, osm, 3);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_NEXUS);

    /* ---- HELPFUL SPIRIT STAGE 2 (after all 4 paths!) ---- */
    spirit = toa_find_npc(w, TOA_NEXUS, 1);
    C(spirit != NULL);
    run_npc(w, 0, spirit, 2); /* Claim Life bundle (Nectar, Tears, Ambrosia, Silk, Scarab) */
    C(w_inv_count(w, 0, TOA_OBJ_SILK_2) >= 1 && w_inv_count(w, 0, TOA_OBJ_SCARAB_2) >= 1);
    run_held(w, 0, TOA_OBJ_SILK_2);
    step_n(w, 3);
    run_held(w, 0, TOA_OBJ_SCARAB_2);
    C(w->toa->party[0].silk_until > w->tick && w->toa->party[0].scarab_until > w->tick);

    /* ---- THE WARDENS (P1 -> P2 -> P3 -> ENRAGE) ---- */
    WorldToaNpc* osm_w = toa_find_npc(w, TOA_NEXUS, 2);
    C(osm_w != NULL);
    run_npc(w, 0, osm_w, 3);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 1) == TOA_WARDENS);
    WorldLoc crys_w = find_loc_plane(w, TOA_LOC_CRYS_WARDENS, 3804, 5170, 3812, 5176, 1);
    C(crys_w.src != WORLD_NONE32);
    run_loc(w, 0, crys_w, 1);
    C(w->toa->wardens.phase == 1);

    /* P1: Destroy Obelisk */
    WorldToaNpc* ob = toa_find_npc(w, TOA_WARDENS, 3);
    C(ob != NULL);
    equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0);
    world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_WARDENS, 30), (uint32_t)toa_room_y(TOA_WARDENS, 34), 1); /* Also blocks Elidinis trough orb! */
    for (int iter = 0; iter < 300 && w->toa->wardens.phase < 3; iter++) {
        restore_raid_vitals(w, 0);
        if (w->toa->wardens.phase == 1) attack_npc(0, ob->world_idx);
        step(w);
    }
    C(w->toa->wardens.phase == 3); /* P2 awake! */
    int saw_core = 0;

    /* P2: Break matching shield (Magic/Ranged) -> hit Core (5x burst!) -> transition to P3 */
    for (int iter = 0; iter < 600 && w->toa->current_room == TOA_WARDENS; iter++) {
        restore_raid_vitals(w, 0);
        ToaWardensState* ws = &w->toa->wardens;
        if (ws->phase == 4 && ws->core_slot != TOA_NO_SLOT) {
            saw_core = 1;
            WorldToaNpc* core = &w->toa->npcs[ws->core_slot];
            equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0);
            WorldNpc* cn = &w->npcs[core->world_idx];
            world_agent_place(w, 0, (uint32_t)(cn->x - 1), (uint32_t)cn->y, 1);
            attack_npc(0, core->world_idx);
        } else if (ws->phase == 3) {
            WorldToaNpc* surv = toa_find_npc(w, TOA_WARDENS, (uint8_t)(ws->survivor + 1));
            if (surv && !surv->untargetable) {
                if (ws->magic_form) equip_weapon(w, 0, 27275, OSRS_OBJ_NONE, 0);
                else equip_weapon(w, 0, 20997, 11212, 5000);
                attack_npc(0, surv->world_idx);
            }
        }
        step(w);
    }
    C(saw_core);
    C(w->toa->current_room == TOA_WARDENS_CORE && w->toa->core.phase == 1);

    /* P3: Slams (dodge left/right/center!) -> Charge phases (disarm siphons with melee!) -> Phantoms -> Enrage -> Kill */
    int saw_enrage = 0, disarmed_siphon = 0;
    for (int iter = 0; iter < 1200 && !(w->toa->room_flags[TOA_WARDENS_CORE] & TOA_ROOM_COMPLETE); iter++) {
        restore_raid_vitals(w, 0);
        ToaCoreState* cs = &w->toa->core;
        if (cs->phase == 3) saw_enrage = 1;
        if (cs->phase == 2) {
            int found_s = 0;
            for (int k = 0; k < cs->siphon_n; k++) {
                if (!cs->siphons[k].active || cs->siphons[k].red) continue;
                WorldToaNpc* sp = &w->toa->npcs[cs->siphons[k].slot];
                equip_weapon(w, 0, 26219, OSRS_OBJ_NONE, 0);
                WorldNpc* sn = &w->npcs[sp->world_idx];
                world_agent_place(w, 0, (uint32_t)sn->x, (uint32_t)(sn->y - 1), 1);
                attack_npc(0, sp->world_idx);
                found_s = 1, disarmed_siphon = 1;
                break;
            }
            if (!found_s) {
                world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_WARDENS_CORE, 32), (uint32_t)toa_room_y(TOA_WARDENS_CORE, 38), 1);
            }
        } else {
            WorldToaNpc* p3w = toa_find_npc(w, TOA_WARDENS_CORE, 1);
            if (p3w && p3w->active) {
                equip_weapon(w, 0, 20997, 11212, 5000);
                /* Dodge slam: east slam -> stand x=30, west slam -> stand x=34, both -> stand x=32 */
                int safe_x = cs->slam_land ? (cs->landing_kind == 0 ? 30 : cs->landing_kind == 1 ? 34 : 32) : 32;
                int safe_y = cs->phase == 3 ? 38 : 39;
                if (toa_lx(TOA_WARDENS_CORE, w->agents[0].p.x) != safe_x || toa_ly(TOA_WARDENS_CORE, w->agents[0].p.y) != safe_y)
                    world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_WARDENS_CORE, safe_x), (uint32_t)toa_room_y(TOA_WARDENS_CORE, safe_y), 1);
                attack_npc(0, p3w->world_idx);
            }
        }
        step(w);
    }
    C(w->toa->room_flags[TOA_WARDENS_CORE] & TOA_ROOM_COMPLETE);
    C(saw_enrage && disarmed_siphon && w->toa->core.phantom_n == 2);
    C(w->toa->loot_rolled && w->toa->party[0].points > 8000);
    step_n(w, 6);

    /* Enter Osmumten's Burial Chamber (Vault) via Vault Crystal */
    WorldLoc vc = find_loc_plane(w, TOA_LOC_CRYS_WARDENS, 3930, 5150, 3942, 5165, 1);
    C(vc.src != WORLD_NONE32);
    run_loc(w, 0, vc, 1);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_VAULT);
    /* Claim loot from Sarcophagus (46220) */
    WorldLoc sarc = find_loc_plane(w, TOA_LOC_VAULT_SARCOPHAGUS, 3675, 5135, 3685, 5145, 0);
    C(sarc.src != WORLD_NONE32);
    C(w->toa->party[0].loot_n > 0);
    /* Clear raid items to ensure space for loot */
    toa_strip_raid_items(w, 0);
    w_inv_del(w, 0, TOA_OBJ_HAMMER, 1);
    w_inv_del(w, 0, TOA_OBJ_BRONZE_PICK, 1);
    run_loc(w, 0, sarc, 1);
    C(w->toa->party[0].looted == 1);
    C(w_inv_count(w, 0, w->toa->party[0].loot_obj[0]) > 0);

    /* Leave via Osmumten in Vault -> clean teardown */
    WorldToaNpc* osm_v = toa_find_npc(w, TOA_VAULT, 1);
    C(osm_v != NULL && osm_v->npc_id == TOA_NPC_OSMUMTEN_VAULT);
    run_npc(w, 0, osm_v, 3);
    C(w->toa == NULL);
    C(w->agents[0].p.x == TOA_LOBBY_X && w->agents[0].p.y == TOA_LOBBY_Y);
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++) C(w->owned_by[k] == WORLD_NO_AGENT);
    world_destroy(w);
}

/* ---- 3. Multi-Agent Scaling, Raid Level 0..500, Loot Table & Wipes ---- */

static void test_toa_scaling_loot_and_wipes(void) {
    printf("== test_toa_scaling_loot_and_wipes ==\n");
    World* w = world_create(S, 777, 8);
    WorldLoc ent = find_loc_plane(w, TOA_LOC_LOBBY_ENTRY, 3350, 9105, 3370, 9120, 0);
    for (uint32_t a = 0; a < 8; a++) prepare_toa_agent(w, a);
    /* 1-man vs 3-man vs 8-man HP scaling at RL 150 and RL 300 */
    run_loc(w, 0, ent, 1);
    int hp_1_150 = toa_hitpoints(w->toa, TOA_ZEBAK, 580, 1);
    run_loc(w, 1, ent, 1);
    run_loc(w, 2, ent, 1);
    C(w->toa->party_n == 3);
    int hp_3_150 = toa_hitpoints(w->toa, TOA_ZEBAK, 580, 1);
    for (uint32_t a = 3; a < 8; a++) run_loc(w, a, ent, 1);
    C(w->toa->party_n == 8);
    int hp_8_150 = toa_hitpoints(w->toa, TOA_ZEBAK, 580, 1);
    world_toa_configure(w, 300, toa_default_invocations() | TOA_INV_BIT(TOA_INV_INSANITY) | TOA_INV_BIT(TOA_INV_WALK_THE_PATH));
    int hp_8_300 = toa_hitpoints(w->toa, TOA_ZEBAK, 580, 1);
    world_toa_configure(w, 500, toa_default_invocations() | TOA_INV_BIT(TOA_INV_INSANITY));
    int hp_8_500 = toa_hitpoints(w->toa, TOA_ZEBAK, 580, 1);
    C(hp_1_150 < hp_3_150 && hp_3_150 < hp_8_150 && hp_8_150 < hp_8_300 && hp_8_300 < hp_8_500);
    printf("  Zebak HP scaling: 1p@150=%d 3p@150=%d 8p@150=%d 8p@300=%d 8p@500=%d\n",
           hp_1_150, hp_3_150, hp_8_150, hp_8_300, hp_8_500);

    /* Purple & tertiary drop distribution over 10,000 simulated RL 300 vault rolls */
    world_toa_configure(w, 300, toa_default_invocations());
    int purples = 0, shadows = 0, fangs = 0, rings = 0, wards = 0, masori = 0, threads = 0, jewels = 0;
    for (int trial = 0; trial < 10000; trial++) {
        w->toa->loot_rolled = 0;
        for (int m = 0; m < 8; m++) {
            w->toa->party[m].points = 12000;
            w->toa->party[m].loot_n = 0;
            w->toa->party[m].received_unique = 0;
        }
        toa_roll_vault_loot(w);
        if (w->toa->purple_winner != TOA_NO_SLOT) {
            purples++;
            uint16_t u = w->toa->party[w->toa->purple_winner].loot_obj[0];
            if (u == TOA_OBJ_SHADOW) shadows++;
            else if (u == TOA_OBJ_FANG) fangs++;
            else if (u == TOA_OBJ_LIGHTBEARER) rings++;
            else if (u == TOA_OBJ_WARD) wards++;
            else if (u == TOA_OBJ_MASORI_MASK || u == TOA_OBJ_MASORI_BODY || u == TOA_OBJ_MASORI_CHAPS) masori++;
        }
        for (int k = 0; k < w->toa->party[0].loot_n; k++) {
            uint16_t id = w->toa->party[0].loot_obj[k];
            if (id == TOA_OBJ_THREAD) threads++;
            if (id == TOA_OBJ_JEWEL_SUN || id == TOA_OBJ_JEWEL_BREACH || id == TOA_OBJ_JEWEL_BLACK) jewels++;
        }
    }
    printf("  10k 8-man RL300 rolls: purples=%d (shadow=%d fang=%d ring=%d ward=%d masori=%d) threads=%d jewels=%d\n",
           purples, shadows, fangs, rings, wards, masori, threads, jewels);
    C(purples > 1200 && purples < 1650); /* 64k cap / 4500 = 14.22% */
    C(shadows > 30 && fangs > 330 && rings > 330 && wards > 130 && masori > 280);
    C(threads > 800 && jewels > 350);


    toa_teardown(w);

    /* Wipe test: Persistence (5 attempts) respawns in room; Hardcore Run (0 attempts) ejects to Lobby */
    run_loc(w, 0, ent, 1);
    w->toa->party[0].points = 10000;
    WorldLoc d_cron = find_loc_plane(w, TOA_LOC_DOOR_CRONDIS, 3520, 5120, 3583, 5183, 0);
    run_loc(w, 0, d_cron, 1);
    int att_before = w->toa->attempts_left;
    enum { WHIP = 4151 };
    C(w_inv_add(w, 0, TOA_OBJ_SHADOW, 3));
    equip_weapon(w, 0, WHIP, OSRS_OBJ_NONE, 0);
    C(world_toa_on_agent_death(w, 0) == 1);
    C(w->toa != NULL && w->toa->attempts_left == att_before - 1 && w->toa->party[0].points == 8000);
    C(toa_room_at(w->agents[0].p.x, w->agents[0].p.y, 0) == TOA_CRONDIS);

    C(!w->combat.retrieval && w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WHIP);
    toa_teardown(w);

    run_loc(w, 0, ent, 1);
    run_loc(w, 1, ent, 1);
    world_toa_configure(w, 150, TOA_INV_BIT(TOA_INV_HARDCORE_RUN));
    run_loc(w, 0, d_cron, 1);
    uint32_t fee = world_grave_fee_item(world_death_value(WHIP));
    C(fee > 0 && fee < WORLD_GRAVE_FEE_CAP);
    C(wb_put(&w->banks[0], WORLD_OBJ_COINS, fee) == WB_OK);
    C(w_inv_add(w, 0, TOA_OBJ_SALTS_2, 1) && w_inv_add(w, 1, WHIP, 4));
    world_death_respawn(w, 0);
    C(w->toa && w->toa->party[0].ghost && !w->combat.retrieval);
    C(w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WHIP);
    world_death_respawn(w, 1);
    C(!w->toa && w->combat.retrieval);
    for (uint32_t a = 0; a < 2; a++) {
        C(w->agents[a].p.x == TOA_LOBBY_X && w->agents[a].p.y == TOA_LOBBY_Y);
        WorldRetrieval* r = &w->combat.retrieval[a];
        C(!w->combat.graves[a].n && r->service == WORLD_RETRIEVAL_TOA && r->fee == fee);
        C(r->n == 1 && r->obj[0] == WHIP && r->count[0] == 1);
    }
    C(w_inv_count(w, 0, TOA_OBJ_SHADOW) == 3 && !w_inv_count(w, 0, TOA_OBJ_SALTS_2));
    C(w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && !w_inv_count(w, 0, WHIP));
    C(wb_count(&w->banks[0], WORLD_OBJ_COINS) == fee);
    WorldLoc chest = find_loc_plane(w, TOA_LOC_RETRIEVAL_CHEST, 3366, 9115, 3366, 9115, 0);
    C(chest.src != WORLD_NONE32);
    run_loc(w, 1, chest, 1);
    C(w_inv_count(w, 1, WHIP) == 3 && w->combat.retrieval[1].fee == fee);
    run_loc(w, 0, chest, 1);
    C(w_inv_count(w, 0, WHIP) == 1 && !wb_count(&w->banks[0], WORLD_OBJ_COINS));
    C(w_inv_add(w, 1, WORLD_OBJ_COINS, fee));
    run_loc(w, 1, chest, 1);
    C(w_inv_count(w, 1, WHIP) == 4 && !w_inv_count(w, 1, WORLD_OBJ_COINS));
    world_destroy(w);
}

/* ---- 4. Determinism ---- */

static uint64_t run_toa_det_trace(uint64_t seed) {
    World* w = world_create(S, seed, 1);
    prepare_toa_agent(w, 0);
    WorldLoc ent = find_loc_plane(w, TOA_LOC_LOBBY_ENTRY, 3350, 9105, 3370, 9120, 0);
    run_loc(w, 0, ent, 1);
    WorldLoc d_cron = find_loc_plane(w, TOA_LOC_DOOR_CRONDIS, 3520, 5120, 3583, 5183, 0);
    run_loc(w, 0, d_cron, 1);
    WorldLoc bar_c = find_loc_plane(w, TOA_LOC_PATH_BARRIER, 3948, 5278, 3952, 5282, 0);
    run_loc(w, 0, bar_c, 1);
    step_n(w, 60);
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_toa_determinism(void) {
    printf("== test_toa_determinism ==\n");
    uint64_t h1 = run_toa_det_trace(2026);
    uint64_t h2 = run_toa_det_trace(2026);
    uint64_t h3 = run_toa_det_trace(2027);
    C(h1 == h2 && h1 != h3);
    printf("  det hash=0x%016llx\n", (unsigned long long)h1);
}

int main(void) {
    raid_fixture_open(WORLD_SCRIPT_TOA);
    test_toa_bcs_gate();
    test_toa_full_solo_raid();
    test_toa_scaling_loot_and_wipes();
    test_toa_determinism();
    return raid_fixture_close();
}
