/* Headless E2E verification for the 3 OSRS Skilling Bosses:
   Wintertodt (50+ FM), Tempoross (35+ Fishing), and Zalcano (70+ Mining/Smithing/RC). */
#include "ocean/osrs/tests/world_boss_fixture.h"

static void run_loc(World* w, uint32_t agent, WorldLoc l, uint8_t op) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_SKILLING_BOSS);
    world_run_script(w, agent, sc, &t, 0);
}

static void run_npc(World* w, uint32_t agent, uint32_t npc_idx, uint8_t op) {
    WorldTarget t = {.handle = npc_idx, .type = world_npc_type(w, npc_idx), .kind = WORLD_TARGET_NPC, .op = op};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_SKILLING_BOSS);
    world_run_script(w, agent, sc, &t, 0);
}

static void run_held_use(World* w, uint32_t agent, uint16_t a_obj, uint16_t b_obj) {
    WorldTarget t = {.type = a_obj, .kind = WORLD_TARGET_HELD, .op = WORLD_OP_USE, .use_obj = b_obj};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_SKILLING_BOSS);
    world_run_script(w, agent, sc, &t, 0);
}

static void run_held_op1(World* w, uint32_t agent, uint16_t obj) {
    WorldTarget t = {.type = obj, .kind = WORLD_TARGET_HELD, .op = 1};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_SKILLING_BOSS);
    world_run_script(w, agent, sc, &t, 0);
}

static uint32_t count_owned_or_ground(const World* w, uint32_t agent, uint16_t obj) {
    uint32_t tot = osrs_obj_inv_count(&w->agents[agent].inv, obj);
    uint16_t cert = osrs_obj_cert_link(obj);
    if (cert != OSRS_OBJ_NONE) tot += osrs_obj_inv_count(&w->agents[agent].inv, cert);
    for (uint16_t i = 0; i < w->obj_used; i++) {
        if (w->objs[i].owner != agent) continue;
        if (w->objs[i].obj == obj || (cert != OSRS_OBJ_NONE && w->objs[i].obj == cert)) tot += w->objs[i].count;
    }
    return tot;
}

/* ---- 1. Invariants & Entry Level Gates ---- */

static void test_invariants_and_gates(void) {
    printf("-- Invariants, lazy alloc & skill level gates\n");
    C(sizeof(WorldAgent) == 1088);
    C(sizeof(WorldPlayer) == 232);

    World* w = world_create(S, 1001, 2);
    C(w->skilling_boss == NULL);
    world_agent_place(w, 0, WT_EXIT_X, WT_EXIT_Y, 0);
    world_agent_place(w, 1, WT_EXIT_X, WT_EXIT_Y, 0);
    max_agent(w, 1);

    /* Agent 0 starts at level 1 -> rejected by all 3 bosses */
    WorldLoc doors = find_loc(w, WT_LOC_DOORS, 1620, 3960, 1638, 3972);
    C(doors.src != WORLD_NONE32);
    run_loc(w, 0, doors, 1);
    C(w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW);
    C(w->skilling_boss == NULL);

    WorldLoc ferry = find_loc(w, TEMP_LOC_FERRY, 3130, 2835, 3145, 2845);
    C(ferry.src != WORLD_NONE32);
    world_agent_place(w, 0, TEMP_COVE_X, TEMP_COVE_Y, 0);
    run_loc(w, 0, ferry, 1);
    C(w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW);
    C(w->skilling_boss == NULL);

    WorldLoc barrier = find_loc(w, ZALC_LOC_BARRIER, 3028, 6058, 3040, 6066);
    C(barrier.src != WORLD_NONE32);
    world_agent_place(w, 0, ZALC_LOBBY_X, ZALC_LOBBY_Y, 0);
    run_loc(w, 0, barrier, 1);
    C(w->agents[0].message == WORLD_MSG_LEVEL_TOO_LOW);
    C(w->skilling_boss == NULL);

    /* Qualifying agent 1 enters Wintertodt -> lazy allocation succeeds */
    run_loc(w, 1, doors, 1);
    C(w->skilling_boss != NULL);
    C(w->skilling_boss->wt.active == 1 && w->skilling_boss->wt.in_wt[1] == 1);
    C(w->agents[1].p.y >= WT_Y0);
    world_destroy(w);
}

/* ---- 2. Wintertodt Multi-Agent Cooperative E2E ---- */

static void test_wintertodt_e2e(void) {
    printf("-- Wintertodt (50+ FM, warm gear, braziers, snowfall, pyros, supply crates)\n");
    World* w = world_create(S, 2002, 3);
    for (uint32_t a = 0; a < 3; a++) {
        max_agent(w, a);
        world_agent_place(w, a, WT_EXIT_X, WT_EXIT_Y, 0);
    }

    /* Warm clothing check: agent 0 wears 0 warm, agent 1 wears 4 warm pieces */
    w->agents[1].worn.obj[OSRS_WEARPOS_HAT] = WT_OBJ_PYRO_HOOD;
    w->agents[1].worn.obj[OSRS_WEARPOS_TORSO] = WT_OBJ_PYRO_GARB;
    w->agents[1].worn.obj[OSRS_WEARPOS_LEGS] = WT_OBJ_PYRO_ROBE;
    w->agents[1].worn.obj[OSRS_WEARPOS_FEET] = WT_OBJ_PYRO_BOOTS;
    C(world_wt_warm_count(&w->agents[0]) == 0);
    C(world_wt_warm_count(&w->agents[1]) == 4);
    C(wt_cold_damage(&w->agents[1], 1, 1) < wt_cold_damage(&w->agents[0], 1, 1));

    WorldLoc doors = find_loc(w, WT_LOC_DOORS, 1620, 3960, 1638, 3972);
    WorldLoc roots = find_loc(w, WT_LOC_ROOTS, 1618, 3985, 1625, 3992);
    WorldLoc brazier = find_loc(w, WT_LOC_BRAZIER, 1618, 3995, 1625, 4002);
    WorldLoc herb_roots = find_loc(w, WT_LOC_HERB_ROOTS, 1622, 3975, 1628, 3981);
    WorldLoc cr_ham = find_loc(w, WT_LOC_CRATE_HAMMER, 1624, 3978, 1628, 3982);
    WorldLoc cr_kni = find_loc(w, WT_LOC_CRATE_KNIFE, 1632, 3978, 1636, 3982);
    WorldLoc cr_axe = find_loc(w, WT_LOC_CRATE_AXE, 1624, 3982, 1628, 3986);
    WorldLoc cr_tin = find_loc(w, WT_LOC_CRATE_TINDER, 1632, 3982, 1636, 3986);
    WorldLoc cr_via = find_loc(w, WT_LOC_CRATE_VIAL, 1624, 3980, 1628, 3984);
    C(roots.src != WORLD_NONE32 && brazier.src != WORLD_NONE32 && herb_roots.src != WORLD_NONE32);
    C(cr_ham.src != WORLD_NONE32 && cr_kni.src != WORLD_NONE32 && cr_axe.src != WORLD_NONE32 && cr_tin.src != WORLD_NONE32 && cr_via.src != WORLD_NONE32);

    for (uint32_t a = 0; a < 3; a++) {
        run_loc(w, a, doors, 1);
        run_loc(w, a, cr_ham, 1);
        run_loc(w, a, cr_kni, 1);
        run_loc(w, a, cr_axe, 1);
        run_loc(w, a, cr_tin, 1);
        world_agent_place(w, a, 1621, 3995, 0);
    }

    /* Make Rejuvenation potion (4) from Sprouting Roots + Crate vial */
    uint32_t herb_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_HERBLORE];
    run_loc(w, 0, herb_roots, 1);
    step_n(w, 3);
    run_loc(w, 0, cr_via, 1);
    step_n(w, 3);
    run_held_use(w, 0, WT_OBJ_HERB, WT_OBJ_REJUV_UNF);
    C(osrs_obj_inv_count(&w->agents[0].inv, WT_OBJ_REJUV_4) == 1);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_HERBLORE] > herb_xp0);

    SkbWintertodt* wt = &w->skilling_boss->wt;
    C(wt->pyro_static_idx[0] != WORLD_NONE32);

    /* Damage Pyromancer 0 to 0 HP then heal/revive with Rejuvenation potion */
    step_n(w, 3);
    wt->pyro_hp[0] = 0;
    run_npc(w, 0, wt->pyro_static_idx[0], 1);
    C(wt->pyro_hp[0] == 8 && wt->pyros_healed == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, WT_OBJ_REJUV_3) == 1);

    /* Break brazier 0 -> repair (Construction XP) -> light (Firemaking XP) */
    uint32_t con_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_CONSTRUCTION];
    uint32_t fm_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_FIREMAKING];
    uint32_t wc_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_WOODCUTTING];
    uint32_t fl_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_FLETCHING];
    step_n(w, 3);
    wt->brazier[0] = WT_BRAZIER_BROKEN;
    run_loc(w, 0, brazier, 1);
    C(wt->brazier[0] == WT_BRAZIER_UNLIT && wt->braziers_repaired == 1);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_CONSTRUCTION] > con_xp0);
    step_n(w, 3);
    run_loc(w, 0, brazier, 1);
    C(wt->brazier[0] == WT_BRAZIER_LIT && wt->braziers_lit == 1);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_FIREMAKING] > fm_xp0);

    /* Drive full cooperative round: chop -> fletch -> burn + dodge snowfalls + repair breaks */
    int dodged_once = 0, took_snow_once = 0;
    for (int t = 0; t < 500 && wt->rounds_won == 0; t++) {
        for (uint32_t a = 0; a < 3 && wt->rounds_won == 0; a++) {
            refill_skills_and_energy(w, a);
            /* Test both dodging and getting hit by snowfalls */
            if (wt->snow_n > 0) {
                if (!dodged_once) {
                    world_agent_place(w, 0, 1630, 3972, 0);
                    world_agent_place(w, 1, 1630, 3972, 0);
                    world_agent_place(w, 2, 1630, 3972, 0);
                    dodged_once = 1;
                } else if (!took_snow_once && wt->snowfalls_dodged > 0) {
                    world_agent_place(w, 0, wt->snow_x[0], wt->snow_y[0], 0);
                    took_snow_once = 1;
                }
            }
            if (wt->pyro_hp[0] == 0) {
                w_give(w, a, WT_OBJ_REJUV_4, 1);
                run_npc(w, a, wt->pyro_static_idx[0], 1);
            }
            if (wt->brazier[0] != WT_BRAZIER_LIT) {
                run_loc(w, a, brazier, 1);
            } else if (osrs_obj_inv_count(&w->agents[a].inv, WT_OBJ_KINDLING) > 0) {
                run_loc(w, a, brazier, 1);
            } else if (osrs_obj_inv_count(&w->agents[a].inv, WT_OBJ_ROOT) > 0) {
                if ((a & 1u) == 0) run_held_use(w, a, WT_OBJ_ROOT, SKB_OBJ_KNIFE);
                else run_loc(w, a, brazier, 1);
            } else {
                run_loc(w, a, roots, 1);
            }
        }
        step(w);
    }

    C(wt->rounds_won == 1);
    C(wt->roots_chopped > 0 && wt->kindling_fletched > 0 && wt->kindling_fed > 0 && wt->roots_fed > 0);
    C(wt->snowfalls_dodged > 0 && wt->snowfalls_hit > 0);
    C(wt->crates_awarded >= 2);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_WOODCUTTING] > wc_xp0);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_FLETCHING] > fl_xp0);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_FIREMAKING] >= fm_xp0 + 99000u);

    /* Open Supply Crate via held op 1 */
    C(osrs_obj_inv_count(&w->agents[0].inv, WT_OBJ_CRATE) == 1);
    run_held_op1(w, 0, WT_OBJ_CRATE);
    C(wt->crates_opened == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, WT_OBJ_CRATE) == 0);

    /* Statistical check across 1200 crates (5 rolls each = 6000 rolls) for signature uniques */
    uint32_t saw_pyro = 0, saw_gloves = 0, saw_torch = 0, saw_pages = 0, saw_tome = 0;
    for (int i = 0; i < 1200; i++) {
        w->tick++;
        osrs_obj_inv_clear(&w->agents[2].inv);
        w_give(w, 2, WT_OBJ_CRATE, 1);
        wt->crate_rolls[2] = 5;
        world_wt_open_crate(w, 2);
        for (int p = 0; p < 4; p++) saw_pyro += osrs_obj_inv_count(&w->agents[2].inv, WT_PYRO_SET[p]);
        saw_gloves += osrs_obj_inv_count(&w->agents[2].inv, WT_OBJ_WARM_GLOVES);
        saw_torch += osrs_obj_inv_count(&w->agents[2].inv, WT_OBJ_BRUMA_TORCH);
        saw_pages += osrs_obj_inv_count(&w->agents[2].inv, WT_OBJ_BURNT_PAGE);
        saw_tome += osrs_obj_inv_count(&w->agents[2].inv, WT_OBJ_TOME_FIRE_EMPTY);
    }
    C(saw_pyro > 0 && saw_gloves > 0 && saw_torch > 0 && saw_pages > 0 && saw_tome > 0);
    world_destroy(w);
}

/* ---- 3. Tempoross Multi-Agent Cooperative E2E ---- */

static void test_tempoross_e2e(void) {
    printf("-- Tempoross (35+ Fishing, double-fish, cook, cannons, spirit pool, wave, fires, reward pool)\n");
    World* w = world_create(S, 3003, 2);
    for (uint32_t a = 0; a < 2; a++) {
        max_agent(w, a);
        world_agent_place(w, a, TEMP_COVE_X, TEMP_COVE_Y, 0);
    }

    WorldLoc ferry = find_loc(w, TEMP_LOC_FERRY, 3130, 2835, 3145, 2845);
    WorldLoc rpool = find_loc(w, TEMP_LOC_REWARD_POOL, 3146, 2828, 3155, 2838);
    WorldLoc shrine = find_loc(w, TEMP_LOC_SHRINE, 3032, 2824, 3039, 2831);
    WorldLoc totem_s = find_loc(w, TEMP_LOC_TOTEM_S, 3040, 2830, 3046, 2836);
    WorldLoc cr_rope = find_loc(w, TEMP_LOC_ROPES, 3031, 2844, 3036, 2849);
    WorldLoc cr_buck = find_loc(w, TEMP_LOC_BUCKETS, 3031, 2849, 3036, 2853);
    WorldLoc cr_harp = find_loc(w, TEMP_LOC_HARPOONS, 3032, 2843, 3036, 2847);
    WorldLoc pump = find_loc(w, TEMP_LOC_PUMP, 3031, 2848, 3036, 2852);
    C(ferry.src != WORLD_NONE32 && rpool.src != WORLD_NONE32 && shrine.src != WORLD_NONE32 && totem_s.src != WORLD_NONE32);
    C(cr_rope.src != WORLD_NONE32 && cr_buck.src != WORLD_NONE32 && cr_harp.src != WORLD_NONE32 && pump.src != WORLD_NONE32);

    /* Board ferry */
    run_loc(w, 0, ferry, 1);
    run_loc(w, 1, ferry, 1);
    SkbTempoross* tp = &w->skilling_boss->temp;
    C(tp->active == 1 && tp->phase == TEMP_PHASE_ACTIVE);
    C(tp->in_temp[0] && tp->in_temp[1]);

    /* Grab tools & fill water buckets */
    for (uint32_t a = 0; a < 2; a++) {
        run_loc(w, a, cr_rope, 1);
        run_loc(w, a, cr_harp, 1);
        run_loc(w, a, cr_buck, 2); /* 5 buckets */
        run_loc(w, a, pump, 1);
        C(osrs_obj_inv_count(&w->agents[a].inv, SKB_OBJ_BUCKET_WATER) == 5);
    }

    uint32_t fish_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_FISHING];
    uint32_t cook_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_COOKING];

    /* Run multi-agent Tempoross round: fish double spot -> cook -> load cannons -> tether waves -> douse fires -> harpoon spirit pool */
    for (int t = 0; t < 600 && tp->rounds_won == 0; t++) {
        /* Keep storm controlled for win test; wipe tested separately */
        if (tp->wave_warn) {
            /* Agent 0 tethers, Agent 1 stays untethered once so we test both paths */
            run_loc(w, 0, totem_s, 1);
            if (tp->waves_swept > 0) run_loc(w, 1, totem_s, 1);
            step(w);
            continue;
        }
        /* Douse any active fire cloud */
        int doused = 0;
        for (int f = 0; f < TEMP_MAX_FIRES; f++) {
            if (tp->fire_slot[f] != SKB_NO_SLOT) {
                uint32_t fi = w->skilling_boss->npcs[tp->fire_slot[f]].world_idx;
                if (osrs_obj_inv_count(&w->agents[0].inv, SKB_OBJ_BUCKET_WATER) == 0) run_loc(w, 0, pump, 1);
                run_npc(w, 0, fi, 1);
                doused = 1;
                break;
            }
        }
        if (!doused) {
            for (uint32_t a = 0; a < 2 && tp->active; a++) {
                if (tp->phase == TEMP_PHASE_VULNERABLE) {
                    uint32_t pi = w->skilling_boss->npcs[tp->pool_slot].world_idx;
                    run_npc(w, a, pi, 1);
                } else {
                    uint32_t cooked = osrs_obj_inv_count(&w->agents[a].inv, TEMP_OBJ_COOKED_FISH);
                    uint32_t raw = osrs_obj_inv_count(&w->agents[a].inv, TEMP_OBJ_RAW_FISH);
                    if (cooked >= 8) {
                        uint32_t ai = w->skilling_boss->npcs[tp->ammo_slot[a]].world_idx;
                        run_npc(w, a, ai, 1);
                    } else if (raw >= 8) {
                        run_loc(w, a, shrine, 1);
                    } else {
                        /* Prefer double-fish spot */
                        uint32_t si = w->skilling_boss->npcs[tp->spot_slot[tp->double_spot]].world_idx;
                        run_npc(w, a, si, 1);
                    }
                }
            }
        }
        step(w);
    }

    C(tp->rounds_won == 1 && tp->active == 0);
    C(tp->double_catches > 0 && tp->fish_cooked > 0 && tp->cannon_shots > 0 && tp->pool_hits > 0);
    C(tp->waves_survived > 0 && tp->waves_swept > 0);
    C(tp->fires_doused > 0);
    C(tp->permits_awarded > 0 && (tp->permits[0] > 0 || tp->permits[1] > 0));
    C(w->agents[0].p.x == TEMP_COVE_X && w->agents[0].p.y == TEMP_COVE_Y);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_FISHING] >= fish_xp0 + 99000u);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_COOKING] > cook_xp0);

    /* Claim at Reward Pool loc 41356 */
    uint16_t before_p = tp->permits[0];
    if (before_p > 0) {
        run_loc(w, 0, rpool, 1);
        C(tp->permits[0] == before_p - 1 && tp->rewards_claimed == 1);
    }

    /* Statistical check across 8000 permits for Reward Pool uniques */
    uint32_t saw_barrel = 0, saw_tackle = 0, saw_tome = 0, saw_pages = 0, saw_flakes = 0, saw_casket = 0;
    tp->permits[1] = 8000;
    for (int i = 0; i < 8000; i++) {
        w->tick++;
        osrs_obj_inv_clear(&w->agents[1].inv);
        world_temp_claim_reward(w, 1);
        saw_barrel += osrs_obj_inv_count(&w->agents[1].inv, TEMP_OBJ_FISH_BARREL);
        saw_tackle += osrs_obj_inv_count(&w->agents[1].inv, TEMP_OBJ_TACKLE_BOX);
        saw_tome += osrs_obj_inv_count(&w->agents[1].inv, TEMP_OBJ_TOME_WATER_EMPTY);
        saw_pages += osrs_obj_inv_count(&w->agents[1].inv, TEMP_OBJ_SOAKED_PAGE);
        saw_flakes += osrs_obj_inv_count(&w->agents[1].inv, TEMP_OBJ_SPIRIT_FLAKES);
        saw_casket += osrs_obj_inv_count(&w->agents[1].inv, TEMP_OBJ_CASKET);
    }
    C(saw_barrel > 0 && saw_tackle > 0 && saw_tome > 0 && saw_pages > 0 && saw_flakes > 0 && saw_casket > 0);

    /* Open Casket via held op 1 */
    osrs_obj_inv_clear(&w->agents[1].inv);
    w_give(w, 1, TEMP_OBJ_CASKET, 1);
    run_held_op1(w, 1, TEMP_OBJ_CASKET);
    C(osrs_obj_inv_count(&w->agents[1].inv, TEMP_OBJ_CASKET) == 0);
    C(osrs_obj_inv_count(&w->agents[1].inv, WORLD_OBJ_COINS) >= 3000);
    world_destroy(w);

    /* Storm Intensity 100% wipe test */
    World* ww = world_create(S, 3004, 1);
    max_agent(ww, 0);
    world_agent_place(ww, 0, TEMP_COVE_X, TEMP_COVE_Y, 0);
    run_loc(ww, 0, ferry, 1);
    C(ww->skilling_boss->temp.active == 1);
    step_n(ww, 250);
    C(ww->skilling_boss->temp.wipes == 1 && ww->skilling_boss->temp.active == 0);
    C(ww->skilling_boss->temp.permits[0] == 0);
    C(ww->agents[0].p.x == TEMP_COVE_X && ww->agents[0].p.y == TEMP_COVE_Y);
    world_destroy(ww);
}

/* ---- 4. Zalcano Multi-Agent Cooperative E2E ---- */

static void test_zalcano_e2e(void) {
    printf("-- Zalcano (70+ Mining/Smithing/RC, tephra cycle, symbols, boulders, golem, MVP & loot)\n");
    World* w = world_create(S, 4004, 3);
    for (uint32_t a = 0; a < 3; a++) {
        max_agent(w, a);
        osrs_quest_var_set(w->agents[a].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].endstate);
        world_agent_place(w, a, ZALC_LOBBY_X, ZALC_LOBBY_Y, 0);
        w_give(w, a, 11920 /* Dragon pickaxe */, 1);
    }

    WorldLoc barrier = find_loc(w, ZALC_LOC_BARRIER, 3028, 6058, 3040, 6066);
    WorldLoc furnace = find_loc(w, ZALC_LOC_FURNACE, 3042, 6044, 3052, 6054);
    WorldLoc altar = find_loc(w, ZALC_LOC_ALTAR, 3014, 6044, 3024, 6054);
    C(barrier.src != WORLD_NONE32 && furnace.src != WORLD_NONE32 && altar.src != WORLD_NONE32);

    for (uint32_t a = 0; a < 3; a++) run_loc(w, a, barrier, 1);
    SkbZalcano* z = &w->skilling_boss->zalc;
    C(z->active == 1 && z->phase == ZALC_PHASE_SHIELDED);
    C(z->boss_static_idx != WORLD_NONE32);
    C(z->hp == ZALC_MAX_HP && z->shield == ZALC_SHIELD_BASE + 200);

    uint32_t min_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_MINING];
    uint32_t smi_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_SMITHING];
    uint32_t rc_xp0 = w->agents[0].p.xp_tenths[OSRS_SKILL_RUNECRAFT];

    /* Test Orange symbol damage + run energy drain */
    world_agent_place(w, 2, z->orange_x[0], z->orange_y[0], 0);
    int hp_before = w->agents[2].p.current[OSRS_SKILL_HITPOINTS];
    int re_before = w->agents[2].p.run_energy;
    step_n(w, 3);
    C(z->orange_ticks_hit > 0);
    C(w->agents[2].p.current[OSRS_SKILL_HITPOINTS] < hp_before);
    C(w->agents[2].p.run_energy < re_before);

    /* Full cooperative kill: mine glowing rock -> refine -> imbue -> throw on blue symbol -> smash golem -> dodge boulders -> mine downed Zalcano */
    int dodged_boulder = 0, hit_boulder = 0;
    for (int t = 0; t < 600 && z->kills == 0; t++) {
        for (uint32_t a = 0; a < 3; a++) refill_skills_and_energy(w, a);

        if (z->boulder_n > 0) {
            if (!dodged_boulder) {
                for (uint32_t a = 0; a < 3; a++) world_agent_place(w, a, 3033, 6060, 0);
                dodged_boulder = 1;
            } else if (!hit_boulder && z->boulders_dodged > 0) {
                world_agent_place(w, 2, z->boulder_x[0], z->boulder_y[0], 0);
                hit_boulder = 1;
            }
        }

        /* Smash Tephra Golem when spawned (using Imbued Tephra on agent 0) */
        if (z->golem_slot != SKB_NO_SLOT && osrs_obj_inv_count(&w->agents[0].inv, ZALC_OBJ_IMBUED) > 0) {
            uint32_t gi = w->skilling_boss->npcs[z->golem_slot].world_idx;
            WorldTarget gt = {.handle = gi, .type = ZALC_NPC_GOLEM, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_USE, .use_obj = ZALC_OBJ_IMBUED};
            uint16_t sc = world_target_script(w, &gt, WORLD_TRIGGER_OP);
            C(sc == WORLD_SCRIPT_SKILLING_BOSS);
            world_run_script(w, 0, sc, &gt, 0);
        }

        for (uint32_t a = 0; a < 3 && z->kills == 0; a++) {
            if (z->phase == ZALC_PHASE_DOWNED) {
                world_agent_place(w, a, 3030, 6050, 0);
                run_npc(w, a, z->boss_static_idx, 1);
            } else if (z->phase == ZALC_PHASE_SHIELDED) {
                if (osrs_obj_inv_count(&w->agents[a].inv, ZALC_OBJ_IMBUED) > 0) {
                    /* Stand on Blue Symbol for +50% throw damage */
                    world_agent_place(w, a, z->blue_x[0], z->blue_y[0], 0);
                    run_npc(w, a, z->boss_static_idx, 1);
                } else if (osrs_obj_inv_count(&w->agents[a].inv, ZALC_OBJ_REFINED) >= 4) {
                    run_loc(w, a, altar, 1);
                } else if (osrs_obj_inv_count(&w->agents[a].inv, ZALC_OBJ_TEPHRA) >= 4) {
                    run_loc(w, a, furnace, 1);
                } else {
                    uint32_t ri = w->skilling_boss->npcs[z->rock_slot[z->glowing_rock]].world_idx;
                    run_npc(w, a, ri, 1);
                }
            }
        }
        step(w);
    }

    C(z->kills == 1 && z->phase == ZALC_PHASE_RESPAWN);
    C(z->mvp_last < 3);
    C(z->tephra_mined > 0 && z->tephra_refined > 0 && z->tephra_imbued > 0 && z->tephra_thrown > 0);
    C(z->blue_boosted_throws > 0 && z->boss_mines > 0 && z->golems_smashed > 0);
    C(z->boulders_dodged > 0 && z->boulders_hit > 0);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_MINING] > min_xp0);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_SMITHING] > smi_xp0);
    C(w->agents[0].p.xp_tenths[OSRS_SKILL_RUNECRAFT] > rc_xp0);
    C(count_owned_or_ground(w, 0, ZALC_OBJ_CRYSTAL_SHARD) > 0);

    /* Verify Crystal tool seed (23953), Zalcano shard (23908), Smolcano (23760) drop across 4000 kills */
    uint32_t saw_seed = 0, saw_shard = 0, saw_pet = 0, saw_tips = 0;
    for (int k = 0; k < 4000; k++) {
        w->tick++;
        osrs_obj_inv_clear(&w->agents[0].inv);
        z->in_zalc[0] = 1;
        z->in_zalc[1] = z->in_zalc[2] = 0;
        z->shield_dmg[0] = 200;
        z->hp_dmg[0] = 500;
        zalc_on_kill(w, w->skilling_boss);
        saw_seed += osrs_obj_inv_count(&w->agents[0].inv, ZALC_OBJ_TOOL_SEED);
        saw_shard += osrs_obj_inv_count(&w->agents[0].inv, ZALC_OBJ_SHARD);
        saw_pet += osrs_obj_inv_count(&w->agents[0].inv, ZALC_OBJ_SMOLCANO);
        saw_tips += osrs_obj_inv_count(&w->agents[0].inv, ZALC_OBJ_ONYX_TIPS);
    }
    C(saw_seed > 0 && saw_shard > 0 && saw_pet > 0 && saw_tips > 0);

    /* Test normal melee combat path against Zalcano Tephra Golem via world_combat.h */
    World* wg = world_create(S, 4005, 1);
    max_agent(wg, 0);
    osrs_quest_var_set(wg->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].endstate);
    world_zalc_enter(wg, 0);

    wg->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 4151; /* Abyssal whip */
    wg->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    step_n(wg, 18);
    SkbZalcano* zg = &wg->skilling_boss->zalc;
    C(zg->golem_slot != SKB_NO_SLOT);
    uint32_t gi = wg->skilling_boss->npcs[zg->golem_slot].world_idx;
    for (int t = 0; t < 30 && zg->golems_smashed == 0; t++) {
        refill_skills_and_energy(wg, 0);
        if (zg->golem_slot != SKB_NO_SLOT) {
            gi = wg->skilling_boss->npcs[zg->golem_slot].world_idx;
            world_agent_place(wg, 0, wg->npcs[gi].x + 1, wg->npcs[gi].y, 0);
            IN[0] = (WorldInput){.click = WORLD_CLICK_NPC, .handle = gi, .op = 1};
        }
        step(wg);
    }
    C(zg->golems_smashed == 1);
    C(osrs_obj_inv_count(&wg->agents[0].inv, ZALC_OBJ_TEPHRA) >= 3);
    world_destroy(wg);
    world_destroy(w);
}

/* ---- 5. Bit-Exact Determinism ---- */

static uint64_t run_determinism(uint64_t seed) {
    World* w = world_create(S, seed, 6);
    for (uint32_t a = 0; a < 6; a++) max_agent(w, a);
    world_wt_enter(w, 0);
    world_wt_enter(w, 1);
    world_temp_enter(w, 2);
    world_temp_enter(w, 3);
    osrs_quest_var_set(w->agents[4].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].endstate);
    osrs_quest_var_set(w->agents[5].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].endstate);
    world_zalc_enter(w, 4);
    world_zalc_enter(w, 5);
    for (uint32_t a = 0; a < 2; a++) {
        w_give(w, a, SKB_OBJ_BRONZE_AXE, 1);
        w_give(w, a, SKB_OBJ_KNIFE, 1);
        w_give(w, a, SKB_OBJ_TINDERBOX, 1);
        w_give(w, a, SKB_OBJ_HAMMER, 1);
    }
    for (uint32_t a = 2; a < 4; a++) {
        w_give(w, a, SKB_OBJ_HARPOON, 1);
        w_give(w, a, SKB_OBJ_ROPE, 1);
        w_give(w, a, SKB_OBJ_BUCKET_WATER, 3);
    }
    for (uint32_t a = 4; a < 6; a++) w_give(w, a, 11920, 1);

    WorldLoc roots = find_loc(w, WT_LOC_ROOTS, 1618, 3985, 1625, 3992);
    WorldLoc brazier = find_loc(w, WT_LOC_BRAZIER, 1618, 3995, 1625, 4002);
    WorldLoc shrine = find_loc(w, TEMP_LOC_SHRINE, 3032, 2824, 3039, 2831);
    WorldLoc furnace = find_loc(w, ZALC_LOC_FURNACE, 3042, 6044, 3052, 6054);
    WorldLoc altar = find_loc(w, ZALC_LOC_ALTAR, 3014, 6044, 3024, 6054);

    for (int t = 0; t < 60; t++) {
        for (uint32_t a = 0; a < 6; a++) refill_skills_and_energy(w, a);
        run_loc(w, 0, roots, 1);
        run_loc(w, 1, brazier, 1);
        if (w->skilling_boss->temp.active) {
            uint32_t si = w->skilling_boss->npcs[w->skilling_boss->temp.spot_slot[0]].world_idx;
            run_npc(w, 2, si, 1);
            run_loc(w, 3, shrine, 1);
        }
        if (w->skilling_boss->zalc.active) {
            uint32_t ri = w->skilling_boss->npcs[w->skilling_boss->zalc.rock_slot[w->skilling_boss->zalc.glowing_rock]].world_idx;
            run_npc(w, 4, ri, 1);
            run_loc(w, 4, furnace, 1);
            run_loc(w, 5, altar, 1);
        }
        step(w);
    }
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_determinism(void) {
    printf("-- Bit-exact determinism (all 3 skilling bosses concurrent)\n");
    uint64_t h1 = run_determinism(0x5C111B055ull);
    uint64_t h2 = run_determinism(0x5C111B055ull);
    uint64_t h3 = run_determinism(0x5C111B056ull);
    C(h1 == h2 && h1 != h3 && h1 != 0);
}

int main(void) {
    boss_fixture_open();

    test_invariants_and_gates();
    test_wintertodt_e2e();
    test_tempoross_e2e();
    test_zalcano_e2e();
    test_determinism();

    boss_fixture_close();
    return osrs_test_summary();
}
