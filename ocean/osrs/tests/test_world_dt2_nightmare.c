/* Headless E2E verification for The Nightmare (multi-agent), Phosani's Nightmare (solo instanced),
   and the 4 Desert Treasure II Bosses (Vardorvis, Duke Sucellus, The Leviathan, The Whisperer). */
#include "ocean/osrs/tests/world_boss_fixture.h"

static void run_loc(World* w, uint32_t agent, WorldLoc l, uint8_t op) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_DT2_NIGHTMARE);
    world_run_script(w, agent, sc, &t, 0);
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

static void test_invariants_and_world_bin(void) {
    printf("-- Invariants, lazy alloc, and world.bin coverage (5 arenas)\n");
    C(sizeof(WorldAgent) == 1088);
    C(sizeof(WorldPlayer) == 232);
    World* w = world_create(S, 101, 2);
    C(w->dt2_nm == NULL);

    /* Verify walkable arena tiles & static locs in world.bin for all 5 arenas */
    C(world_boss_tile_open(w, DT2_NM_ENTRY_X, DT2_NM_ENTRY_Y, DT2_NM_PLANE));
    C(world_boss_tile_open(w, DT2_VARD_ENTRY_X, DT2_VARD_ENTRY_Y, 0));
    C(world_boss_tile_open(w, DT2_DUKE_ENTRY_X, DT2_DUKE_ENTRY_Y, 0));
    C(world_boss_tile_open(w, DT2_LEV_ENTRY_X, DT2_LEV_ENTRY_Y, 0));
    C(world_boss_tile_open(w, DT2_WHISP_ENTRY_X, DT2_WHISP_ENTRY_Y, 0));

    WorldLoc nm_bar = find_loc_plane(w, DT2_LOC_NM_BARRIER, 3865, 9938, 3876, 9945, 3);
    WorldLoc pho_port = find_loc_plane(w, DT2_LOC_PHOSANI_PORTAL, 3800, 9770, 3816, 9784, 1);
    WorldLoc vard_ent = find_loc_plane(w, DT2_LOC_VARDORVIS_ENTRY, 1110, 3420, 1125, 3435, 0);
    WorldLoc duke_gate = find_loc_plane(w, DT2_LOC_DUKE_GATE, 3035, 6430, 3045, 6438, 0);
    WorldLoc lev_boat = find_loc_plane(w, DT2_LOC_LEVIATHAN_BOAT, 2060, 6365, 2075, 6376, 0);
    WorldLoc whisp_ent = find_loc_plane(w, DT2_LOC_WHISPERER_ENTRY, 2650, 6415, 2660, 6430, 0);
    C(nm_bar.src != WORLD_NONE32);
    C(pho_port.src != WORLD_NONE32);
    C(vard_ent.src != WORLD_NONE32);
    C(duke_gate.src != WORLD_NONE32);
    C(lev_boat.src != WORLD_NONE32);
    C(whisp_ent.src != WORLD_NONE32);
    C(w->dt2_nm == NULL);

    /* Enter & leave via locs (refused without DT2 quest, succeeds once complete) */
    world_agent_place(w, 0, 1117, 3428, 0);
    run_loc(w, 0, vard_ent, 1);
    C(w->dt2_nm == NULL || w->dt2_nm->solo_of[0] == DT2_NO_SLOT);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
    run_loc(w, 0, vard_ent, 1);
    C(w->dt2_nm != NULL);

    C(w->dt2_nm->solo_of[0] != DT2_NO_SLOT);
    C(w->agents[0].p.x == DT2_VARD_ENTRY_X && w->agents[0].p.y == DT2_VARD_ENTRY_Y);
    run_loc(w, 0, vard_ent, 1);
    C(w->dt2_nm->solo_of[0] == DT2_NO_SLOT);
    C(w->agents[0].p.x == DT2_VARD_EXIT_X && w->agents[0].p.y == DT2_VARD_EXIT_Y);

    world_destroy(w);
}

static void charge_all_totems(World* w, Dt2NightmareState* ns, uint32_t agent) {
    struct WorldDt2Nm* dt = w->dt2_nm;
    /* Equip Sanguinesti staff (22323, powered magic -> 2x totem charge!) */
    equip_gear(w, agent, 22323, OSRS_OBJ_NONE, 0);
    for (int t = 0; t < 4; t++) {
        uint8_t ts = ns->totem_slot[t];
        uint32_t ti = dt->npcs[ts].world_idx;
        int tx = (int)DT2_TOTEM_POS[t][0] + (t & 1 ? -1 : 3);
        int ty = (int)DT2_TOTEM_POS[t][1] + (t & 2 ? -1 : 3);
        world_agent_place(w, agent, tx, ty, DT2_NM_PLANE);
        for (int k = 0; k < 100 && ns->stage == DT2_NM_STAGE_TOTEMS && ns->totem_charge[t] < ns->totem_max; k++) {
            heal_agent(w, agent);
            attack_npc(agent, ti);
            step(w);
        }
    }
    if (ns->stage == DT2_NM_STAGE_TOTEMS) step_n(w, 4);
}

static void test_nightmare_multi_agent(void) {
    printf("-- The Nightmare (multi-agent: 3 phases, totems, sleepwalkers, curse, parasite, spores, loot)\n");
    World* w = world_create(S, 202, 2);
    max_agent(w, 0);
    max_agent(w, 1);
    world_agent_place(w, 0, 3806, 9756, 1);
    world_agent_place(w, 1, 3807, 9756, 1);

    /* Enter multi-agent Nightmare with 2 agents */
    C(world_nightmare_enter(w, 0) == 1);
    C(world_nightmare_enter(w, 1) == 1);
    struct WorldDt2Nm* dt = w->dt2_nm;
    Dt2NightmareState* ns = &dt->nm;
    C(ns->active && !ns->is_phosani && ns->max_phases == 3);
    C(ns->stage == DT2_NM_STAGE_SHIELD && ns->shield == DT2_NM_PHASE_SHIELD);
    uint32_t bi = dt->npcs[ns->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == DT2_NM_MAX_HP);
    C(world_dt2_nm_can_target(w, 0, bi) && world_dt2_nm_can_target(w, 1, bi));

    /* Equip Inquisitor's mace (24417, crush) on agent 0 (MVP) and agent 1 */
    equip_gear(w, 0, DT2_OBJ_INQ_MACE, OSRS_OBJ_NONE, 0);
    equip_gear(w, 1, DT2_OBJ_INQ_MACE, OSRS_OBJ_NONE, 0);
    world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
    world_agent_place(w, 1, 3873, 9948, DT2_NM_PLANE);

    /* Run Phase 1 until Claws, Husks, and Flower Power fire, then kill Husks & break Shield */
    int saw_husk_freeze = 0;
    for (int t = 0; t < 180 && ns->stage == DT2_NM_STAGE_SHIELD; t++) {
        if (ns->husk_agent != WORLD_NO_AGENT && w->agents[ns->husk_agent].frozen_until > w->tick) saw_husk_freeze = 1;
        heal_agent(w, 0);
        heal_agent(w, 1);
        if (ns->husk_slot[0] != DT2_NO_SLOT || ns->husk_slot[1] != DT2_NO_SLOT) {
            uint8_t hs = ns->husk_slot[0] != DT2_NO_SLOT ? ns->husk_slot[0] : ns->husk_slot[1];
            uint32_t hi = dt->npcs[hs].world_idx;
            attack_npc(0, hi);
            attack_npc(1, hi);
        } else {
            attack_npc(0, bi);
            if ((t & 3) == 0) attack_npc(1, bi); /* Agent 0 deals majority dmg -> MVP */
        }
        step(w);
        if (t == 120 && ns->shield > 20) ns->shield = 20;
    }
    C(ns->claws_fired > 0);
    C(ns->husks_spawned > 0 && saw_husk_freeze);
    C(ns->flowers_fired > 0);
    C(ns->stage == DT2_NM_STAGE_TOTEMS);
    C(!dt->npcs[ns->boss_slot].attackable);

    /* Charge all 4 totems with Magic -> blasts Nightmare 2400 -> 1600 & spawns Sleepwalkers */
    charge_all_totems(w, ns, 0);
    C(ns->totems_blasted == 1);
    C(w->combat.npc[bi].hp == 1600);
    C(ns->stage == DT2_NM_STAGE_SLEEPWALKERS && ns->walkers_alive > 0);

    /* Kill first Sleepwalker, let remaining converge & trigger Power Blast -> Phase 2 */
    uint32_t wi0 = dt->npcs[ns->walker_slot[0]].world_idx;
    world_agent_place(w, 0, w->npcs[wi0].x + 1, w->npcs[wi0].y, DT2_NM_PLANE);
    equip_gear(w, 0, DT2_OBJ_INQ_MACE, OSRS_OBJ_NONE, 0);
    for (int t = 0; t < 25 && ns->stage == DT2_NM_STAGE_SLEEPWALKERS; t++) {
        heal_agent(w, 0);
        heal_agent(w, 1);
        if (ns->walker_slot[0] != DT2_NO_SLOT) attack_npc(0, dt->npcs[ns->walker_slot[0]].world_idx);
        step(w);
    }
    C(ns->sleepwalkers_killed >= 1);
    C(ns->blasts_fired == 1);
    C(ns->phase == 1 && ns->stage == DT2_NM_STAGE_SHIELD);

    /* Phase 2: verify Curse prayer shuffle + Parasite cured by Sanfew serum (10925) */
    osrs_obj_inv_add(&w->agents[0].inv, DT2_OBJ_SANFEW_4, 1);
    int curse_verified = 0, drank_sanfew = 0, saw_weak_parasite = 0;
    world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
    for (int t = 0; t < 180 && ns->stage == DT2_NM_STAGE_SHIELD; t++) {
        heal_agent(w, 0);
        heal_agent(w, 1);
        if (ns->curse_attacks > 0 && !curse_verified) {
            set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MAGIC);
            C(dt2_nm_effective_overhead(ns, &w->agents[0]) == PRAYER_PROTECT_RANGED);
            set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MISSILES);
            C(dt2_nm_effective_overhead(ns, &w->agents[0]) == PRAYER_PROTECT_MELEE);
            set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MELEE);
            C(dt2_nm_effective_overhead(ns, &w->agents[0]) == PRAYER_PROTECT_MAGIC);
            curse_verified = 1;
        }
        if (ns->parasite_pending && !drank_sanfew) {
            int slot = -1;
            for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
                if (w->agents[0].inv.obj[s] == DT2_OBJ_SANFEW_4) { slot = s; break; }
            C(slot >= 0);
            IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)slot, .inv_iop = 1};
            drank_sanfew = 1;
            step(w);
            continue;
        }
        if (ns->parasite_slot != DT2_NO_SLOT) {
            if (dt->npcs[ns->parasite_slot].npc_id == DT2_NPC_NM_PARASITE_WEAK) saw_weak_parasite = 1;
            attack_npc(0, dt->npcs[ns->parasite_slot].world_idx);
        } else {
            world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
            attack_npc(0, bi);
        }
        step(w);
        if (t >= 110 && ns->parasite_slot == DT2_NO_SLOT && ns->shield > 1) ns->shield = 1;
    }
    C(ns->curses_fired > 0 && curse_verified);
    C(ns->parasites_spawned > 0 && ns->parasites_cured > 0 && saw_weak_parasite);
    C(ns->stage == DT2_NM_STAGE_TOTEMS);

    /* Charge Phase 2 totems -> 800 HP -> Sleepwalkers -> Phase 3 */
    charge_all_totems(w, ns, 0);
    C(w->combat.npc[bi].hp == 800);
    for (int t = 0; t < 25 && ns->stage == DT2_NM_STAGE_SLEEPWALKERS; t++) heal_agent(w, 0), heal_agent(w, 1), step(w);
    C(ns->phase == 2 && ns->stage == DT2_NM_STAGE_SHIELD);

    /* Phase 3: verify Infectious Spores (+1t attack delay) & Surge, then finish Phase 3 totems -> kill! */
    equip_gear(w, 0, DT2_OBJ_INQ_MACE, OSRS_OBJ_NONE, 0);
    world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
    int saw_spore_delay = 0;
    for (int t = 0; t < 150 && ns->stage == DT2_NM_STAGE_SHIELD; t++) {
        heal_agent(w, 0);
        heal_agent(w, 1);
        if (world_dt2_nm_attack_delay_extra(w, 0) == 1u) saw_spore_delay = 1;
        attack_npc(0, bi);
        step(w);
        if (t == 100 && ns->shield > 20) ns->shield = 20;
    }
    C(ns->spores_hit > 0 && saw_spore_delay);
    C(ns->surges_fired > 0);
    C(ns->stage == DT2_NM_STAGE_TOTEMS);

    charge_all_totems(w, ns, 0);
    C(ns->kills == 1);
    C(ns->mvp_last == 0);
    C(dt->nm_kc[0] == 1 && dt->nm_kc[1] == 1);
    C(count_ground_obj(w, 0, 526) == 1); /* Bones to MVP */

    /* Loot table coverage over 1500 simulated Nightmare kills */
    uint32_t seen_inq = 0, seen_staff = 0, seen_orb = 0;
    uint32_t tile = osrs_world_pack_tile(DT2_NM_CX, DT2_NM_CY - 3, DT2_NM_PLANE);
    for (int k = 0; k < 1500; k++) {
        clear_ground_objs(w);
        w->event_used = 0;
        memset(w->wheel, 0xFF, sizeof(w->wheel));
        ns->dmg[0] = 2000;
        ns->dmg[1] = 400;
        ns->kills++;
        dt2_nm_roll_loot(w, ns, WORLD_NO_AGENT, tile);
        if (count_ground_obj(w, 0, DT2_OBJ_INQ_HELM) || count_ground_obj(w, 0, DT2_OBJ_INQ_BODY) ||
            count_ground_obj(w, 0, DT2_OBJ_INQ_SKIRT) || count_ground_obj(w, 0, DT2_OBJ_INQ_MACE))
            seen_inq++;
        if (count_ground_obj(w, 0, DT2_OBJ_NM_STAFF)) seen_staff++;
        if (count_ground_obj(w, 0, DT2_OBJ_HARM_ORB) || count_ground_obj(w, 0, DT2_OBJ_VOL_ORB) ||
            count_ground_obj(w, 0, DT2_OBJ_ELD_ORB))
            seen_orb++;
    }
    C(seen_inq > 0 && seen_staff > 0 && seen_orb > 0);
    world_nightmare_leave(w, 0);
    world_nightmare_leave(w, 1);
    world_destroy(w);
}

static void test_phosani_solo_5_phases(void) {
    printf("-- Phosani's Nightmare (solo instanced 5-phase + isolation + Slepey tablet)\n");
    World* w = world_create(S, 303, 2);
    max_agent(w, 0);
    max_agent(w, 1);

    WorldLoc portal = find_loc_plane(w, DT2_LOC_PHOSANI_PORTAL, 3800, 9770, 3816, 9784, 1);
    world_agent_place(w, 0, 3808, 9779, 1);
    run_loc(w, 0, portal, 1);

    struct WorldDt2Nm* dt = w->dt2_nm;
    Dt2SoloInstance* si = &dt->solo[dt->solo_of[0]];
    Dt2NightmareState* ps = &si->phosani;
    C(si->active && si->boss_kind == DT2_BOSS_PHOSANI);
    C(ps->active && ps->is_phosani && ps->max_phases == 5);
    uint32_t bi = dt->npcs[ps->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == DT2_PHOSANI_MAX_HP);
    /* Solo isolation: agent 1 cannot target agent 0's Phosani boss */
    C(world_dt2_nm_can_target(w, 0, bi) && !world_dt2_nm_can_target(w, 1, bi));

    /* Drive through Phases 1..4 (shield -> 4 totems -> kill sleepwalkers -> next phase) */
    for (int ph = 0; ph < 4; ph++) {
        C(ps->phase == (uint8_t)ph && ps->stage == DT2_NM_STAGE_SHIELD);
        ps->shield = 1;
        equip_gear(w, 0, DT2_OBJ_INQ_MACE, OSRS_OBJ_NONE, 0);
        world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
        for (int t = 0; t < 20 && ps->stage == DT2_NM_STAGE_SHIELD; t++) heal_agent(w, 0), attack_npc(0, bi), step(w);
        C(ps->stage == DT2_NM_STAGE_TOTEMS);
        charge_all_totems(w, ps, 0);
        C(ps->stage == DT2_NM_STAGE_SLEEPWALKERS);
        /* Kill Sleepwalkers from arena center with Sanguinesti staff so Power Blast doesn't one-shot (>99 dmg when 4 absorbed!) */
        world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
        for (int t = 0; t < 25 && ps->stage == DT2_NM_STAGE_SLEEPWALKERS; t++) {
            heal_agent(w, 0);
            for (int s = 0; s < 4; s++) {
                if (ps->walker_slot[s] != DT2_NO_SLOT) {
                    attack_npc(0, dt->npcs[ps->walker_slot[s]].world_idx);
                    break;
                }
            }
            step(w);
        }
    }
    C(si->active && ps->active);

    /* Phase 5: final 200 HP direct burn (dodge Grasping Claws + pray Melee) */
    C(ps->phase == 4 && ps->stage == DT2_NM_STAGE_FINAL_BURN);
    C(w->combat.npc[bi].hp == 200);
    equip_gear(w, 0, DT2_OBJ_INQ_MACE, OSRS_OBJ_NONE, 0);
    set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MELEE);
    world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
    for (int t = 0; t < 240 && ps->kills == 0; t++) {
        heal_agent(w, 0);
        if (ps->claw_n) world_agent_place(w, 0, 3871, 9948, DT2_NM_PLANE);
        else world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
        attack_npc(0, bi);
        step(w);
    }
    C(ps->kills == 1 && dt->phosani_kc[0] == 1);

    /* Verify guaranteed Slepey tablet at 100 KC */
    clear_ground_objs(w);
    dt->phosani_kc[0] = 99;
    ps->dmg[0] = 3200;
    dt2_nm_roll_loot(w, ps, 0, osrs_world_pack_tile(DT2_NM_CX, DT2_NM_CY - 3, DT2_NM_PLANE));
    C(dt->phosani_kc[0] == 100);
    C(count_ground_obj(w, 0, DT2_OBJ_SLEPEY_TAB) >= 1);

    world_dt2_solo_leave(w, 0, 1);
    world_destroy(w);
}

static void test_vardorvis(void) {
    printf("-- Vardorvis (700 HP, axes, bleed, head gaze prayer-disable, tendrils, speed escalation)\n");
    World* w = world_create(S, 404, 1);
    max_agent(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
    Dt2SoloInstance* si = world_vardorvis_enter(w, 0);
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == 700);
    C(dt->npcs[si->boss_slot].stats.def_slash == 65);

    /* Equip Bandos/Torva melee kit + Soulreaper axe (slash!) + Protect from Melee + Piety */
    equip_gear(w, 0, 28338, OSRS_OBJ_NONE, 0);
    w->agents[0].worn.obj[OSRS_WEARPOS_TORSO] = 11832; w->agents[0].worn.count[OSRS_WEARPOS_TORSO] = 1;
    w->agents[0].worn.obj[OSRS_WEARPOS_LEGS] = 11834; w->agents[0].worn.count[OSRS_WEARPOS_LEGS] = 1;
    w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = 22981; w->agents[0].worn.count[OSRS_WEARPOS_HANDS] = 1;
    w->agents[0].worn.obj[OSRS_WEARPOS_BACK] = 21295; w->agents[0].worn.count[OSRS_WEARPOS_BACK] = 1;
    world_agent_place(w, 0, 1129, 3416, 0);
    uint32_t melee_piety = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE) | OSRS_PRAYER_BIT(OSRS_PRAYER_PIETY);
    world_prayers_set(&w->agents[0], melee_piety);
    w->agents[0].c.prayers_on = melee_piety;

    int saw_tendril_pop = 0, saw_3_axes = 0, saw_dynamic_def = 0;
    for (int t = 0; t < 700 && dt->dt2_kills[DT2_BOSS_VARDORVIS] == 0; t++) {
        if (si->boss_slot != DT2_NO_SLOT && si->vard_tendril_active) {
            if (!saw_tendril_pop) C(w->agents[0].frozen_until > w->tick);
            world_vardorvis_pop_tendril(w, 0);
            if (!saw_tendril_pop) C(w->agents[0].frozen_until == 0);
            saw_tendril_pop = 1;
        }
        heal_agent(w, 0);
        if (si->boss_slot != DT2_NO_SLOT) {
            uint16_t hp = w->combat.npc[bi].hp;
            if (hp <= 466 && si->vard_axe_n == 3) saw_3_axes = 1;
            if (hp <= 300 && dt->npcs[si->boss_slot].stats.def_level < 190) saw_dynamic_def = 1;
            /* Step to a safe adjacent melee tile around Vardorvis (1128..1129, 3417..3418) once an axe hit + bleed is verified */
            if (si->vard_axes_hit >= 1) {
                static const int ADJ[8][2] = {{1128,3416},{1129,3416},{1127,3417},{1127,3418},{1130,3417},{1130,3418},{1128,3419},{1129,3419}};
                for (int c = 0; c < 8; c++) {
                    int safe = 1;
                    for (int k = 0; k < 3; k++) {
                        if (!si->vard_axes[k].active) continue;
                        int nx = si->vard_axes[k].tele_ticks ? si->vard_axes[k].x : si->vard_axes[k].x + si->vard_axes[k].dx;
                        int ny = si->vard_axes[k].tele_ticks ? si->vard_axes[k].y : si->vard_axes[k].y + si->vard_axes[k].dy;
                        if (world_cheb(ADJ[c][0], ADJ[c][1], nx, ny) <= 1) { safe = 0; break; }
                    }
                    if (safe) { world_agent_place(w, 0, ADJ[c][0], ADJ[c][1], 0); break; }
                }
            }
            /* Pray head gaze after verifying at least one prayer-disable */
            if (si->vard_prayers_disabled >= 1 && si->vard_head_active && si->vard_head_tick == w->tick + 1u) {
                set_prayer(w, 0, si->vard_head_style == ATTACK_STYLE_RANGED ? OSRS_PRAYER_PROTECT_FROM_MISSILES : OSRS_PRAYER_PROTECT_FROM_MAGIC);
            } else if (!w->agents[0].c.prayers_on || osrs_prayer_overhead(w->agents[0].c.prayers_on) != PRAYER_PROTECT_MELEE) {
                world_prayers_set(&w->agents[0], melee_piety);
                w->agents[0].c.prayers_on = melee_piety;
            }
            attack_npc(0, bi);
        }
        step(w);
    }
    C(si->vard_axes_spawned >= 4);
    C(si->vard_heads_fired >= 2 && si->vard_prayers_disabled >= 1);
    C(si->vard_tendrils_triggered >= 1 && saw_tendril_pop);
    C(saw_3_axes && saw_dynamic_def);
    C(dt->dt2_kills[DT2_BOSS_VARDORVIS] == 1);
    world_destroy(w);
}

static void test_duke_sucellus(void) {
    printf("-- Duke Sucellus (prep phase mushrooms/salt/potions, wake, pillar gaze dodge, vents, enrage)\n");
    World* w = world_create(S, 505, 1);
    max_agent(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
    WorldLoc gate = find_loc_plane(w, DT2_LOC_DUKE_GATE, 3035, 6430, 3045, 6438, 0);
    world_agent_place(w, 0, 3039, 6432, 0);
    run_loc(w, 0, gate, 1);

    struct WorldDt2Nm* dt = w->dt2_nm;
    Dt2SoloInstance* si = &dt->solo[dt->solo_of[0]];
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    C(!si->duke_awake && !dt->npcs[si->boss_slot].attackable);
    C(w->combat.npc[bi].hp == 485);

    /* Prep phase: gather Arder + Musca + Salt -> brew 2 potions -> feed Duke (one via WORLD_OP_USE!) */
    for (int p = 0; p < 2; p++) {
        C(world_duke_prep_action(w, 0, DT2_DUKE_PREP_ARDER) == 1);
        C(world_duke_prep_action(w, 0, DT2_DUKE_PREP_MUSCA) == 1);
        C(world_duke_prep_action(w, 0, DT2_DUKE_PREP_SALT) == 1);
        C(world_duke_prep_action(w, 0, DT2_DUKE_PREP_BREW) == 1);
    }
    C(osrs_obj_inv_count(&w->agents[0].inv, DT2_OBJ_DUKE_POTION) == 2);
    C(world_duke_prep_action(w, 0, DT2_DUKE_PREP_FEED) == 1);
    C(!si->duke_awake);
    WorldTarget use_t = {.handle = bi, .type = DT2_NPC_DUKE_ASLEEP, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_USE, .use_obj = DT2_OBJ_DUKE_POTION};
    C(world_target_script(w, &use_t, WORLD_TRIGGER_OP) == WORLD_SCRIPT_DT2_NIGHTMARE);
    world_run_script(w, 0, WORLD_SCRIPT_DT2_NIGHTMARE, &use_t, 0);
    C(si->duke_awake && dt->npcs[si->boss_slot].attackable && dt->npcs[si->boss_slot].npc_id == DT2_NPC_DUKE_AWAKE);

    /* Verify pillar Eye Gaze dodge vs unguarded Eye Gaze hit + Enrage below 25% HP + kill */
    equip_gear(w, 0, 28338, OSRS_OBJ_NONE, 0);
    set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MELEE);
    for (int t = 0; t < 600 && dt->dt2_kills[DT2_BOSS_DUKE] == 0; t++) {
        heal_agent(w, 0);
        if (si->duke_gaze_active) {
            if (si->duke_gaze_dodged == 0) {
                world_agent_place(w, 0, 3035, 6447, 0); /* Behind west pillar! */
            } else {
                world_agent_place(w, 0, 3039, 6450, 0); /* Exposed in center hall -> gaze hit! */
            }
        } else {
            world_agent_place(w, 0, 3039, 6451, 0);
            attack_npc(0, bi);
        }
        step(w);
    }
    C(si->duke_slams > 0);
    C(si->duke_gazes >= 2 && si->duke_gaze_dodged >= 1 && si->duke_gaze_hits >= 1);
    C(si->duke_enraged == 1);
    C(dt->dt2_kills[DT2_BOSS_DUKE] == 1);
    world_destroy(w);
}

static void test_leviathan(void) {
    printf("-- The Leviathan (3-style impact orbs, Shadow spell stun + weakspot, lightning/boulder, Pathfinder enrage)\n");
    World* w = world_create(S, 606, 1);
    max_agent(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
    Dt2SoloInstance* si = world_leviathan_enter(w, 0);
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == 900);

    /* 1) Verify 3-style orbs pray-on-impact + volley tier escalation */
    for (int t = 0; t < 35; t++) {
        heal_agent(w, 0);
        /* Match incoming orb landing next tick on first half, intentionally miss on second half */
        for (int k = 0; k < 8; k++) {
            if (si->lev_orbs[k].active && si->lev_orbs[k].land_tick == w->tick + 1u) {
                if (t < 20) {
                    uint8_t sty = si->lev_orbs[k].style;
                    set_prayer(w, 0, sty == ATTACK_STYLE_RANGED ? OSRS_PRAYER_PROTECT_FROM_MISSILES
                                   : sty == ATTACK_STYLE_MAGIC ? OSRS_PRAYER_PROTECT_FROM_MAGIC
                                                               : OSRS_PRAYER_PROTECT_FROM_MELEE);
                } else {
                    set_prayer(w, 0, OSRS_PRAYER_COUNT);
                }
            }
        }
        step(w);
    }
    C(si->lev_orbs_fired >= 6 && si->lev_orbs_blocked >= 3 && si->lev_orbs_hit >= 1);
    C(si->lev_volley_tier >= 1);

    /* 2) Cast real Ancient Shadow spell -> stuns Leviathan & resets volley tier! */
    uint16_t shadow_row = find_ancient_shadow_row();
    osrs_obj_inv_add(&w->agents[0].inv, 556, 100);
    osrs_obj_inv_add(&w->agents[0].inv, 560, 100);
    osrs_obj_inv_add(&w->agents[0].inv, 562, 100);
    osrs_obj_inv_add(&w->agents[0].inv, 565, 100);
    osrs_obj_inv_add(&w->agents[0].inv, 566, 100);
    WorldTarget sh_t = {.handle = bi, .type = DT2_NPC_LEVIATHAN, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_SPELL, .use_obj = shadow_row};
    world_cast(w, 0, &sh_t, shadow_row, WORLD_CAST_MANUAL);
    for (int t = 0; t < 8 && !si->lev_stunned; t++) step(w);
    C(si->lev_stunned == 1 && si->lev_stuns == 1 && si->lev_volley_tier == 0);

    /* 3) Move to exposed back weakspot & shoot with Bowfa/Tbow -> weakspot bonus hit! */
    equip_gear(w, 0, 20997, 11212, 1000); /* Twisted bow + Dragon arrows */
    int wx = si->lev_weak_side == 0 ? 2074 : si->lev_weak_side == 1 ? 2088 : 2081;
    int wy = si->lev_weak_side == 2 ? 6365 : si->lev_weak_side == 3 ? 6379 : 6372;
    world_agent_place(w, 0, wx, wy, 0);
    for (int t = 0; t < 15 && si->lev_stunned; t++) {
        heal_agent(w, 0);
        attack_npc(0, bi);
        step(w);
    }
    C(si->lev_weakspot_hits >= 1);

    /* Let Lightning Chase fire after stun ends */
    for (int t = 0; t < 6; t++) heal_agent(w, 0), step(w);
    C(si->lev_lightning_hits >= 1);

    /* 4) Trigger 20% HP Enrage (<= 180 HP) -> Abyssal Pathfinder spawns & moves! */
    w->combat.npc[bi].hp = 180;
    heal_agent(w, 0);
    step(w);
    C(si->lev_enraged == 1 && si->helper_slot[0] != DT2_NO_SLOT);
    uint32_t pi = dt->npcs[si->helper_slot[0]].world_idx;
    uint16_t px0 = w->npcs[pi].x, py0 = w->npcs[pi].y;

    /* Stand outside Pathfinder briefly -> prayer-piercing hit, then follow Pathfinder -> buffed hits + kill! */
    world_agent_place(w, 0, 2088, 6365, 0);
    set_prayer(w, 0, OSRS_PRAYER_PROTECT_FROM_MISSILES);
    for (int t = 0; t < 10; t++) heal_agent(w, 0), step(w);
    C(si->lev_pf_pierce_hits >= 1);
    C(w->npcs[pi].x != px0 || w->npcs[pi].y != py0); /* Pathfinder moved! */

    for (int t = 0; t < 160 && dt->dt2_kills[DT2_BOSS_LEVIATHAN] == 0; t++) {
        heal_agent(w, 0);
        world_agent_place(w, 0, w->npcs[pi].x, w->npcs[pi].y, 0);
        attack_npc(0, bi);
        step(w);
    }
    C(si->lev_pf_buff_hits >= 1);
    C(dt->dt2_kills[DT2_BOSS_LEVIATHAN] == 1);
    world_destroy(w);
}

static void test_whisperer(void) {
    printf("-- The Whisperer (Sanity meter, Blackstone Shadow Realm, tentacles, Pillars/Orbs/Ghosts, 15%% Enrage)\n");
    World* w = world_create(S, 707, 1);
    max_agent(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
    Dt2SoloInstance* si = world_whisperer_enter(w, 0);
    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t bi = dt->npcs[si->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == 900 && si->whisp_sanity == 100);
    C(osrs_obj_inv_count(&w->agents[0].inv, DT2_OBJ_BLACKSTONE_FRAG) == 1);

    /* Activate Blackstone fragment via engine held op -> Shadow Realm toggles & drains Sanity */
    WorldTarget frag_t = {.handle = 0, .type = DT2_OBJ_BLACKSTONE_FRAG, .kind = WORLD_TARGET_HELD, .op = 1};
    C(world_target_script(w, &frag_t, WORLD_TRIGGER_OP) == WORLD_SCRIPT_DT2_NIGHTMARE);
    world_run_script(w, 0, WORLD_SCRIPT_DT2_NIGHTMARE, &frag_t, 0);
    C(si->whisp_shadow_realm == 1);
    step_n(w, 3);
    C(si->whisp_sanity < 100);
    world_run_script(w, 0, WORLD_SCRIPT_DT2_NIGHTMARE, &frag_t, 0);
    C(si->whisp_shadow_realm == 0);

    /* Let volley + tentacles hit -> sanity drops & tentacle hit recorded (keep sanity > 20 so agent stays alive!) */
    for (int t = 0; t < 12; t++) {
        heal_agent(w, 0);
        if (si->whisp_sanity < 40) si->whisp_sanity = 80;
        step(w);
    }
    C(si->whisp_volleys >= 1 && si->whisp_tent_hits >= 1);

    /* Test 0% Sanity Insanity burst (clear queued orbs first so agent survives 45 dmg!) */
    memset(si->whisp_orbs, 0, sizeof(si->whisp_orbs));
    si->whisp_tent_n = 0;
    heal_agent(w, 0);
    si->whisp_sanity = 2;
    si->whisp_shadow_realm = 1;
    step(w);
    C(si->whisp_insanity_hits >= 1);
    si->whisp_shadow_realm = 0;
    si->whisp_sanity = 100;
    heal_agent(w, 0);

    /* Special 1 (720 HP): Green/Blue Orb tiles in Shadow Realm */
    memset(si->whisp_orbs, 0, sizeof(si->whisp_orbs));
    si->whisp_tent_n = 0;
    w->combat.npc[bi].hp = 720;
    step(w);
    C(si->whisp_special == DT2_WHISP_SP_ORBS);
    si->whisp_shadow_realm = 1;
    si->whisp_sanity = 80;
    world_agent_place(w, 0, si->whisp_orb_x[0], si->whisp_orb_y[0], 0);
    step(w);
    C(si->whisp_orbs_collected >= 1 && si->whisp_sanity > 80);
    si->whisp_shadow_realm = 0;
    for (int t = 0; t < 10; t++) {
        heal_agent(w, 0);
        if (si->whisp_sanity < 50) si->whisp_sanity = 90;
        step(w);
    }

    /* Special 2 (495 HP): Vita/Sanitas Ghosts */
    memset(si->whisp_orbs, 0, sizeof(si->whisp_orbs));
    si->whisp_tent_n = 0;
    w->combat.npc[bi].hp = 495;
    step(w);
    C(si->whisp_special == DT2_WHISP_SP_GHOSTS && si->whisp_ghost_alive == 4);
    equip_gear(w, 0, 22323, OSRS_OBJ_NONE, 0); /* Sanguinesti staff */
    for (int g = 0; g < 4; g++) {
        uint8_t gs = si->helper_slot[g];
        if (gs == DT2_NO_SLOT) continue;
        uint32_t gi = dt->npcs[gs].world_idx;
        world_agent_place(w, 0, w->npcs[gi].x, w->npcs[gi].y + 2, 0);
        for (int t = 0; t < 8 && si->helper_slot[g] != DT2_NO_SLOT; t++) heal_agent(w, 0), attack_npc(0, gi), step(w);
    }
    C(si->whisp_ghosts_killed >= 2);
    for (int t = 0; t < 12; t++) {
        heal_agent(w, 0);
        if (si->whisp_sanity < 50) si->whisp_sanity = 90;
        step(w);
    }

    /* Special 3 (270 HP): Soul Pillar Screech safespot */
    memset(si->whisp_orbs, 0, sizeof(si->whisp_orbs));
    si->whisp_tent_n = 0;
    w->combat.npc[bi].hp = 270;
    step(w);
    C(si->whisp_special == DT2_WHISP_SP_PILLARS);
    world_agent_place(w, 0, si->whisp_pillar_x[si->whisp_pillar_best], si->whisp_pillar_y[si->whisp_pillar_best], 0);
    for (int t = 0; t < 7; t++) heal_agent(w, 0), step(w);
    C(si->whisp_pillars_passed == 1);

    /* Enrage (<= 140 HP) -> forced Shadow Realm + rapid Ranged/Magic + tentacles -> kill! */
    memset(si->whisp_orbs, 0, sizeof(si->whisp_orbs));
    si->whisp_tent_n = 0;
    w->combat.npc[bi].hp = 140;
    si->whisp_sanity = 100;
    world_agent_place(w, 0, 2656, 6372, 0);
    step(w);
    C(si->whisp_enraged == 1 && si->whisp_shadow_realm == 1);
    for (int t = 0; t < 200 && dt->dt2_kills[DT2_BOSS_WHISPERER] == 0; t++) {
        heal_agent(w, 0);
        if (si->whisp_sanity < 40) si->whisp_sanity = 100;
        /* Dodge enrage tentacle by stepping 1 tile back/forth */
        world_agent_place(w, 0, (t & 1) ? 2656 : 2658, 6372, 0);
        /* Match incoming enrage orb prayer */
        for (int k = 0; k < 6; k++) {
            if (si->whisp_orbs[k].active && si->whisp_orbs[k].land_tick == w->tick + 1u)
                set_prayer(w, 0, si->whisp_orbs[k].style == ATTACK_STYLE_RANGED ? OSRS_PRAYER_PROTECT_FROM_MISSILES : OSRS_PRAYER_PROTECT_FROM_MAGIC);
        }
        attack_npc(0, bi);
        step(w);
    }
    C(dt->dt2_kills[DT2_BOSS_WHISPERER] == 1);
    C(si->whisp_sanity == 100 && si->whisp_shadow_realm == 0);
    world_destroy(w);
}

static void collect_nightmare(World* w, uint32_t agent, uint16_t npc, uint32_t tile) {
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        if (S->npc_spawns[i].npc != npc || S->npc_spawns[i].tile != tile) continue;
        const WorldNpc* n = &w->npcs[i];
        WorldTarget t = {.kind = WORLD_TARGET_NPC, .handle = i, .type = world_npc_type(w, i), .op = 3};
        const int dirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (int d = 0; d < 4; d++) {
            int x = n->x + dirs[d][0], y = n->y + dirs[d][1];
            if (!world_boss_tile_open(w, x, y, n->plane)) continue;
            world_agent_place(w, agent, x, y, n->plane);
            if (!world_target_op_reach(w, &w->agents[agent], &t)) continue;
            IN[agent] = (WorldInput){.click = WORLD_CLICK_NPC, .handle = i, .op = 3};
            step(w);
            return;
        }
    }
    world_abort("Nightmare collector missing or unreachable");
}

static void test_nightmare_retrieval(void) {
    World* w = world_create(S, 806, 3);
    C(world_nightmare_enter(w, 0));
    C(world_phosani_enter(w, 1) != NULL);
    /* Same coordinates without room membership: ordinary death, not a service or lobby grave. */
    world_agent_place(w, 2, DT2_NM_ENTRY_X, DT2_NM_ENTRY_Y, DT2_NM_PLANE);
    for (uint32_t a = 0; a < 3; a++) {
        C(w_inv_add(w, a, 20997, 4));
        w->agents[a].p.current[OSRS_SKILL_HITPOINTS] = 0;
    }
    step_n(w, 8);
    C(!w->dt2_nm->nm.in_nm[0] && !w->dt2_nm->nm.active && w->dt2_nm->solo_of[1] == DT2_NO_SLOT);
    C(w->combat.graves[2].n == 1 && w->combat.graves[2].tile == osrs_world_pack_tile(DT2_NM_ENTRY_X, DT2_NM_ENTRY_Y, DT2_NM_PLANE));

    const uint16_t npc[] = {9459, 9473};
    const uint32_t tile[] = {osrs_world_pack_tile(3806, 9746, 1), osrs_world_pack_tile(3811, 9777, 1)};
    const uint8_t service[] = {WORLD_RETRIEVAL_NIGHTMARE, WORLD_RETRIEVAL_PHOSANI};
    for (uint32_t a = 0; a < 2; a++) {
        const OsrsObjInventory* inv = &w->agents[a].inv;
        C(!w->combat.graves[a].n && osrs_obj_inv_count(inv, 20997) == 3);
        C(w->combat.retrieval && w->combat.retrieval[a].service == service[a] && w->combat.retrieval[a].fee == 60000);
        C(w_inv_add(w, a, WORLD_OBJ_COINS, 59999));
        collect_nightmare(w, a, npc[a], tile[a]);
        C(osrs_obj_inv_count(inv, WORLD_OBJ_COINS) == 59999 && osrs_obj_inv_count(inv, 20997) == 3);
        C(w_inv_add(w, a, WORLD_OBJ_COINS, 1));
        collect_nightmare(w, a, npc[1 - a], tile[1 - a]);
        C(osrs_obj_inv_count(inv, WORLD_OBJ_COINS) == 60000 && osrs_obj_inv_count(inv, 20997) == 3);
        C(w->dt2_nm->solo_of[a] == DT2_NO_SLOT);
        collect_nightmare(w, a, npc[a], tile[a]);
        C(!osrs_obj_inv_count(inv, WORLD_OBJ_COINS) && osrs_obj_inv_count(inv, 20997) == 4);
        C(w->combat.retrieval && !w->combat.retrieval[a].n && w->dt2_nm->solo_of[a] == DT2_NO_SLOT);
    }
    world_destroy(w);
}

static void test_dt2_grave_discount(void) {
    World* w = world_create(S, 807, 2);
    struct WorldDt2Nm* dt = dt2_ensure(w);
    for (uint32_t a = 0; a < 2; a++) {
        max_agent(w, a);
        osrs_quest_var_set(w->agents[a].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress,
                           OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
        dt->dt2_kc[DT2_BOSS_VARDORVIS][a] = 4 + a;
        C(world_vardorvis_enter(w, a) != NULL);
        C(world_dt2_grave_discount(w, a) == !a);
        C(w_inv_add(w, a, 20997, 4)); /* Four twisted bows, one at risk. */
        w->agents[a].p.current[OSRS_SKILL_HITPOINTS] = 0;
    }
    step_n(w, 8);
    C(world_grave_fee(&w->combat.graves[0], NULL) == 25000);
    C(world_grave_fee(&w->combat.graves[1], NULL) == 100000);
    C(dt->solo_of[0] == DT2_NO_SLOT && dt->solo_of[1] == DT2_NO_SLOT);

    C(world_duke_enter(w, 1) != NULL && world_dt2_grave_discount(w, 1));
    w_teleport(w, 1, osrs_world_pack_tile(DT2_VARD_ENTRY_X, DT2_VARD_ENTRY_Y, 0));
    C(!world_dt2_grave_discount(w, 1));
    step(w);
    C(world_vardorvis_enter(w, 1) != NULL && !world_dt2_grave_discount(w, 1));
    world_dt2_solo_leave(w, 1, 1);
    C(world_phosani_enter(w, 1) != NULL && !world_dt2_grave_discount(w, 1));
    world_content_agent_logout(w, 1);
    C(dt->dt2_kc[DT2_BOSS_VARDORVIS][1] == 5);
    world_destroy(w);
}

static void test_dt2_vestige_3_roll_and_loot(void) {
    printf("-- DT2 3-invisible-roll Vestige mechanic & full unique loot table (rev 241 IDs)\n");
    uint32_t tile = osrs_world_pack_tile(1129, 3410, 0);
    static const uint16_t VEST[4] = {DT2_OBJ_ULTOR_VESTIGE, DT2_OBJ_MAGUS_VESTIGE, DT2_OBJ_VENATOR_VESTIGE, DT2_OBJ_BELLATOR_VESTIGE};
    static const uint16_t AXE[4] = {DT2_OBJ_AXE_HEAD, DT2_OBJ_EYE_OF_DUKE, DT2_OBJ_LEVIATHAN_LURE, DT2_OBJ_SIRENS_STAFF};
    uint32_t tot_virtus = 0, tot_ingots = 0, tot_orbs = 0;

    for (uint8_t b = 0; b < 4; b++) {
        World* w = world_create(S, 808 + b, 1);
        struct WorldDt2Nm* dt = dt2_ensure(w);
        int saw_roll1 = 0, saw_roll2 = 0, dropped_vestige = 0, dropped_axe = 0;
        for (int k = 0; k < 5000; k++) {
            clear_ground_objs(w);
            w->event_used = 0;
            memset(w->wheel, 0xFF, sizeof(w->wheel));
            uint8_t before = dt->vestige_rolls[b][0];
            dt2_roll_boss_loot(w, b, 0, tile);
            uint8_t after = dt->vestige_rolls[b][0];
            uint32_t got_v = count_ground_obj(w, 0, VEST[b]);
            if (before == 0 && after == 1) {
                C(got_v == 0); /* 1st hidden roll MUST NOT drop vestige! */
                saw_roll1 = 1;
            }
            if (before == 1 && after == 2) {
                C(got_v == 0); /* 2nd hidden roll MUST NOT drop vestige! */
                saw_roll2 = 1;
            }
            if (before == 2 && after == 0) {
                C(got_v == 1); /* 3rd roll drops exact Vestige and resets to 0! */
                dropped_vestige++;
            }
            if (count_ground_obj(w, 0, AXE[b])) dropped_axe++;
        }
        C(saw_roll1 && saw_roll2 && dropped_vestige > 0);
        C(dropped_axe > 0);
        tot_virtus += dt->dt2_virtus_dropped;
        tot_ingots += dt->dt2_ingots_dropped;
        tot_orbs += dt->dt2_orbs_dropped;
        world_destroy(w);
    }
    C(tot_virtus > 0 && tot_ingots > 0 && tot_orbs > 0);
}

static uint64_t run_determinism(uint64_t seed) {
    World* w = world_create(S, seed, 5);
    for (uint32_t a = 0; a < 5; a++) {
        max_agent(w, a);
        osrs_quest_var_set(w->agents[a].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].progress, OSRS_QUEST_DEFS[OSRS_QUEST_DESERTTREASURE2].endstate);
    }
    world_nightmare_enter(w, 0);
    world_vardorvis_enter(w, 1);
    world_duke_enter(w, 2);
    world_leviathan_enter(w, 3);
    world_whisperer_enter(w, 4);
    for (int p = 0; p < 2; p++) {
        world_duke_prep_action(w, 2, DT2_DUKE_PREP_ARDER);
        world_duke_prep_action(w, 2, DT2_DUKE_PREP_MUSCA);
        world_duke_prep_action(w, 2, DT2_DUKE_PREP_SALT);
        world_duke_prep_action(w, 2, DT2_DUKE_PREP_BREW);
        world_duke_prep_action(w, 2, DT2_DUKE_PREP_FEED);
    }
    equip_gear(w, 0, DT2_OBJ_INQ_MACE, OSRS_OBJ_NONE, 0);
    equip_gear(w, 1, 28338, OSRS_OBJ_NONE, 0);
    equip_gear(w, 2, 28338, OSRS_OBJ_NONE, 0);
    equip_gear(w, 3, 20997, 11212, 1000);
    equip_gear(w, 4, 22323, OSRS_OBJ_NONE, 0);
    world_agent_place(w, 0, 3872, 9948, DT2_NM_PLANE);
    world_agent_place(w, 1, 1129, 3416, 0);
    world_agent_place(w, 2, 3039, 6451, 0);
    world_agent_place(w, 3, 2073, 6372, 0);
    world_agent_place(w, 4, 2656, 6372, 0);

    struct WorldDt2Nm* dt = w->dt2_nm;
    uint32_t b0 = dt->npcs[dt->nm.boss_slot].world_idx;
    uint32_t b1 = dt->npcs[dt->solo[dt->solo_of[1]].boss_slot].world_idx;
    uint32_t b2 = dt->npcs[dt->solo[dt->solo_of[2]].boss_slot].world_idx;
    uint32_t b3 = dt->npcs[dt->solo[dt->solo_of[3]].boss_slot].world_idx;
    uint32_t b4 = dt->npcs[dt->solo[dt->solo_of[4]].boss_slot].world_idx;
    for (int t = 0; t < 30; t++) {
        for (uint32_t a = 0; a < 5; a++) heal_agent(w, a);
        if ((t % 4) == 0) {
            attack_npc(0, b0);
            attack_npc(1, b1);
            attack_npc(2, b2);
            attack_npc(3, b3);
            attack_npc(4, b4);
        }
        step(w);
    }
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_determinism(void) {
    printf("-- Bit-exact determinism (Nightmare + Vardorvis + Duke + Leviathan + Whisperer)\n");
    uint64_t h1 = run_determinism(0xCAFEBABE1234ull);
    uint64_t h2 = run_determinism(0xCAFEBABE1234ull);
    uint64_t h3 = run_determinism(0xCAFEBABE1235ull);
    C(h1 == h2 && h1 != h3 && h1 != 0);
}

int main(void) {
    boss_fixture_open();

    test_invariants_and_world_bin();
    test_nightmare_multi_agent();
    test_phosani_solo_5_phases();
    test_vardorvis();
    test_duke_sucellus();
    test_leviathan();
    test_whisperer();
    test_nightmare_retrieval();
    test_dt2_grave_discount();
    test_dt2_vestige_3_roll_and_loot();
    test_determinism();

    boss_fixture_close();
    return osrs_test_summary();
}
