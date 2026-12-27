/* Headless E2E verification for Nex (Ancient Prison) and Perilous Moons
   (Blood Moon, Blue Moon, Eclipse Moon + Lunar Chest). */
#include "ocean/osrs/tests/world_boss_fixture.h"

static void equip_uncharged_gear(World* w, uint32_t agent, uint16_t weapon, uint16_t ammo, uint32_t ammo_n) {
    WorldAgent* a = &w->agents[agent];
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = weapon;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = weapon == OSRS_OBJ_NONE ? 0 : 1;
    a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 0;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = ammo;
    a->worn.count[OSRS_WEARPOS_QUIVER] = ammo == OSRS_OBJ_NONE ? 0 : ammo_n;
    a->worn.vars[OSRS_WEARPOS_QUIVER] = 0;
    a->c.stances = 0;
    world_spec_bar_check(a);
}

static void equip_ceremonial(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->worn.obj[OSRS_WEARPOS_HAT] = NM_OBJ_CEREM_MASK;
    a->worn.count[OSRS_WEARPOS_HAT] = 1;
    a->worn.obj[OSRS_WEARPOS_TORSO] = NM_OBJ_CEREM_TOP;
    a->worn.count[OSRS_WEARPOS_TORSO] = 1;
    a->worn.obj[OSRS_WEARPOS_LEGS] = NM_OBJ_CEREM_LEGS;
    a->worn.count[OSRS_WEARPOS_LEGS] = 1;
    a->worn.obj[OSRS_WEARPOS_HANDS] = NM_OBJ_CEREM_GLOVES;
    a->worn.count[OSRS_WEARPOS_HANDS] = 1;
    a->worn.obj[OSRS_WEARPOS_FEET] = NM_OBJ_CEREM_BOOTS;
    a->worn.count[OSRS_WEARPOS_FEET] = 1;
}

static void run_loc(World* w, uint32_t agent, WorldLoc l, uint8_t op) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_NEX_MOONS);
    world_run_script(w, agent, sc, &t, 0);
}

static uint32_t count_ground_any(const World* w, uint32_t owner) {
    uint32_t n = 0;
    for (uint16_t i = 0; i < w->obj_used; i++)
        if (w->objs[i].obj != OSRS_OBJ_NONE && w->objs[i].owner == owner) n++;
    return n;
}

static void test_invariants_and_gate(void) {
    printf("-- Invariants & Nex Ancient Prison entry gate\n");
    C(sizeof(WorldAgent) == 1088);
    World* w = world_create(S, 1001, 3);
    C(w->nex_moons == NULL);
    for (uint32_t a = 0; a < 3; a++) max_agent(w, a);
    world_agent_place(w, 0, 2908, 5203, 0);
    world_agent_place(w, 1, 2908, 5202, 0);
    world_agent_place(w, 2, 2908, 5204, 0);

    WorldLoc barrier = find_loc(w, NM_LOC_NEX_BARRIER_MULTI, 2905, 5198, 2915, 5208);
    C(barrier.src != WORLD_NONE32);
    WorldLoc altar = find_loc(w, NM_LOC_NEX_ALTAR, 2935, 5198, 2943, 5208);
    C(altar.src != WORLD_NONE32);

    /* Agent 0 has 0 KC and no robes: barrier refuses */
    run_loc(w, 0, barrier, 1);
    C(w->agents[0].p.x == 2908);
    C(w->nex_moons->nex.active == 0);

    /* Zaros KC credit (+3 for Blood Reaver, +2 for Warrior) */
    world_nex_moons_on_zaros_kill(w, 0, NM_NPC_ZAROS_REAVER);
    world_nex_moons_on_zaros_kill(w, 0, NM_NPC_ZAROS_WARRIOR);
    C(w->nex_moons->nex.zaros_kc[0] == 5);
    world_nex_add_kc(w, 0, 35);
    C(w->nex_moons->nex.zaros_kc[0] == 40);

    /* Enter with 40 KC via barrier -> spends 40 KC, spawns Nex + 4 Mages */
    run_loc(w, 0, barrier, 1);
    C(w->agents[0].p.x == NM_NEX_ENTRY_X && w->agents[0].p.y == NM_NEX_ENTRY_Y);
    C(w->nex_moons->nex.zaros_kc[0] == 0);
    C(w->nex_moons->nex.active == 1);
    C(w->nex_moons->nex.boss_slot != NM_NO_SLOT);
    for (int m = 0; m < 4; m++) C(w->nex_moons->nex.mage_slot[m] != NM_NO_SLOT);

    /* Agent 1 enters with 0 KC using Ancient Ceremonial robes */
    equip_ceremonial(w, 1);
    run_loc(w, 1, barrier, 1);
    C(w->agents[1].p.x == NM_NEX_ENTRY_X && w->nex_moons->nex.in_nex[1] == 1);

    /* Zaros Altar prayer restore + cooldown + teleport out */
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 10;
    run_loc(w, 0, altar, 1);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] == 99);
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 10;
    run_loc(w, 0, altar, 1);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] == 10); /* still on cooldown */
    run_loc(w, 0, altar, 2);
    C(w->agents[0].p.x == NM_NEX_EXIT_X);
    world_destroy(w);
}

static void test_nex_full_5_phases_and_loot(void) {
    printf("-- Nex all 5 phases, 4 mages, signature specials & multi-agent MVP loot\n");
    World* w = world_create(S, 2026, 3);
    for (uint32_t a = 0; a < 3; a++) {
        max_agent(w, a);
        equip_ceremonial(w, a);
        C(world_nex_enter(w, a) == 1);
    }
    struct WorldNexMoons* nm = w->nex_moons;
    NmNex* nx = &nm->nex;
    uint32_t bi = nm->npcs[nx->boss_slot].world_idx;
    C(w->combat.npc[bi].hp == NM_NEX_MAX_HP);

    /* Place agents adjacent to Nex (2924..2926, 5202..5204) and equip Zaryte crossbow / Fang / Whip */
    equip_uncharged_gear(w, 0, 20997, 11212, 5000); /* Twisted bow (MVP candidate) */
    equip_uncharged_gear(w, 1, 4151, OSRS_OBJ_NONE, 0); /* Abyssal whip (melee) */
    equip_uncharged_gear(w, 2, 26374, 9245, 5000); /* Zaryte crossbow */
    world_agent_place(w, 0, 2923, 5203, 0);
    world_agent_place(w, 1, 2923, 5202, 0); /* adjacent to agent 0 for cough spread */
    world_agent_place(w, 2, 2927, 5203, 0);

    /* ---- PHASE 1: SMOKE (Fumus) ---- */
    C(nx->phase == NM_NEX_SMOKE);
    uint32_t fumus_i = nm->npcs[nx->mage_slot[0]].world_idx;
    C(!world_nex_moons_npc_attackable(w, 0, fumus_i)); /* invulnerable above 80% */

    /* Drive through Choke (cough spread + stat drain) and Smoke Dash */
    int saw_choke = 0, saw_dash = 0;
    for (int t = 0; t < 45 && (!saw_choke || !saw_dash); t++) {
        step(w);
        if (nx->chokes > 0) saw_choke = 1;
        if (nx->dashes > 0) saw_dash = 1;
        for (uint32_t a = 0; a < 3; a++)
            if (w->agents[a].p.current[OSRS_SKILL_HITPOINTS] < 40) heal_agent(w, a);
    }
    C(saw_choke && saw_dash);
    /* Put agent 1 adjacent to agent 0 with active cough to verify spread + drain */
    nx->cough_until[0] = w->tick + 12;
    nx->cough_next[0] = w->tick + 1;
    nx->cough_until[1] = 0;
    world_agent_place(w, 0, 2923, 5203, 0);
    world_agent_place(w, 1, 2923, 5202, 0);
    int att_before = w->agents[0].p.current[OSRS_SKILL_ATTACK];
    step_n(w, 3);
    C(w->agents[0].p.current[OSRS_SKILL_ATTACK] < att_before);
    C(nx->cough_spreads > 0 && nx->cough_until[1] > w->tick);

    /* Damage Nex past 2720 threshold -> verify HP clamps at 2720 until Fumus dies */
    world_nex_moons_land_hit(w, 0, bi, 1000);
    C(w->combat.npc[bi].hp == 2720);
    C(nx->mage_vuln == 1);
    C(world_nex_moons_npc_attackable(w, 0, fumus_i));
    world_nex_moons_land_hit(w, 0, bi, 500);
    C(w->combat.npc[bi].hp == 2720); /* still clamped while Fumus alive! */
    /* Kill Fumus */
    world_nex_moons_land_hit(w, 0, fumus_i, 500);
    C(nx->phase == NM_NEX_SHADOW && (nx->mage_dead & 1));

    /* ---- PHASE 2: SHADOW (Umbra) ---- */
    for (uint32_t a = 0; a < 3; a++) heal_agent(w, a);
    world_agent_place(w, 0, 2923, 5203, 0);
    world_agent_place(w, 1, 2927, 5203, 0);
    int pray_before = w->agents[0].p.current[OSRS_SKILL_PRAYER];
    /* Step until Shadow Smash triggers */
    int saw_smash = 0;
    for (int t = 0; t < 35 && !saw_smash; t++) {
        step(w);
        if (nx->smash_n > 0) saw_smash = 1;
    }
    C(saw_smash);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] < pray_before); /* Shadow prayer drain aura */
    /* Agent 0 stays on shadow tile; Agent 1 steps off! */
    heal_agent(w, 0);
    heal_agent(w, 1);
    world_agent_place(w, 1, 2929, 5203, 0);
    uint32_t wait_s = nx->smash_tick - w->tick + 1;
    step_n(w, (int)wait_s);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99); /* took Shadow Smash */
    /* Clamp at 2040 & kill Umbra */
    world_nex_moons_land_hit(w, 0, bi, 1000);
    C(w->combat.npc[bi].hp == 2040 && nx->mage_vuln == 1);
    world_nex_moons_land_hit(w, 1, nm->npcs[nx->mage_slot[1]].world_idx, 500);
    C(nx->phase == NM_NEX_BLOOD && (nx->mage_dead & 2));

    /* ---- PHASE 3: BLOOD (Cruor) ---- */
    for (uint32_t a = 0; a < 3; a++) heal_agent(w, a);
    /* Wait for Blood Siphon */
    int saw_siphon = 0;
    for (int t = 0; t < 35 && !saw_siphon; t++) {
        step(w);
        if (nx->siphon_end_tick > w->tick) saw_siphon = 1;
    }
    C(saw_siphon);
    C(nx->reaver_slot[0] != NM_NO_SLOT); /* Blood Reavers spawned */
    uint16_t hp_pre_siphon = w->combat.npc[bi].hp;
    world_nex_moons_land_hit(w, 0, bi, 50); /* Attacking during siphon HEALS Nex! */
    C(w->combat.npc[bi].hp == hp_pre_siphon + 50 && nx->siphon_healed >= 50);

    /* Wait for Blood Sacrifice */
    int saw_sac = 0;
    for (int t = 0; t < 40 && !saw_sac; t++) {
        step(w);
        if (nx->sac_active) saw_sac = 1;
        for (uint32_t a = 0; a < 3; a++)
            if (w->agents[a].p.current[OSRS_SKILL_HITPOINTS] < 45) heal_agent(w, a);
    }
    C(saw_sac);
    /* Test Blood Sacrifice dodge: move marked target >= 7 tiles away from Nex */
    uint32_t sa = nx->sac_agent;
    heal_agent(w, sa);
    world_agent_place(w, sa, 2911, 5203, 0); /* 13 tiles west of Nex */
    uint16_t hp_before_dodge = w->combat.npc[bi].hp;
    step_n(w, 5);
    C(w->combat.npc[bi].hp <= hp_before_dodge); /* dodged sacrifice, no heal */

    /* Test Blood Sacrifice hit when staying close */
    nx->sac_active = 1;
    nx->sac_agent = 0;
    nx->sac_tick = w->tick + 2;
    heal_agent(w, 0);
    world_agent_place(w, 0, 2923, 5203, 0);
    uint16_t hp_before_sac = w->combat.npc[bi].hp;
    step_n(w, 3);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99);
    C(w->combat.npc[bi].hp > hp_before_sac); /* Nex healed from Blood Sacrifice! */

    /* Clamp at 1360 & kill Cruor */
    world_nex_moons_land_hit(w, 0, bi, 2000);
    C(w->combat.npc[bi].hp == 1360 && nx->mage_vuln == 1);
    world_nex_moons_land_hit(w, 2, nm->npcs[nx->mage_slot[2]].world_idx, 500);
    C(nx->phase == NM_NEX_ICE && (nx->mage_dead & 4));

    /* ---- PHASE 4: ICE (Glacies) ---- */
    for (uint32_t a = 0; a < 3; a++) heal_agent(w, a);
    world_agent_place(w, 0, 2923, 5203, 0);
    world_agent_place(w, 1, 2927, 5203, 0);
    world_agent_place(w, 2, 2912, 5203, 0);
    /* Drive Containment + Ice Prison */
    int saw_contain = 0, saw_prison = 0;
    for (int t = 0; t < 60 && (!saw_contain || !saw_prison); t++) {
        step(w);
        if (nx->contain_active) saw_contain = 1;
        if (nx->prison_active) {
            saw_prison = 1;
            /* Teammate smashes the stalagmite to free target! */
            C(nx->stalagmite_slot != NM_NO_SLOT);
            uint32_t si = nm->npcs[nx->stalagmite_slot].world_idx;
            world_nex_moons_land_hit(w, 1, si, 15);
            C(!nx->prison_active && nx->prisons_broken >= 1);
        }
        for (uint32_t a = 0; a < 3; a++)
            if (w->agents[a].p.current[OSRS_SKILL_HITPOINTS] < 45) heal_agent(w, a);
    }
    C(saw_contain && saw_prison && nx->prisons_broken >= 1);

    /* Unbroken Ice Prison: Protect from Magic mitigates to <= 37 */
    nx->prison_active = 1;
    nx->prison_agent = 0;
    nx->prison_tick = w->tick + 2;
    heal_agent(w, 0);
    world_prayers_set(&w->agents[0], 1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
    w->agents[0].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MAGIC;
    step_n(w, 3);
    int pris_dmg = 99 - w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    C(pris_dmg >= 1 && pris_dmg <= 37);

    /* Clamp at 680 & kill Glacies -> Zaros Phase */
    world_nex_moons_land_hit(w, 0, bi, 1000);
    C(w->combat.npc[bi].hp == 680 && nx->mage_vuln == 1);
    world_nex_moons_land_hit(w, 0, nm->npcs[nx->mage_slot[3]].world_idx, 500);
    C(nx->phase == NM_NEX_ZAROS && (nx->mage_dead & 8));
    C(nx->overhead == NM_NEX_OH_SOULSPLIT);
    C(world_npc_type(w, bi) == NM_NPC_NEX_SOULSPLIT);

    /* ---- PHASE 5: ZAROS (Soul Split, Deflect Melee, Turmoil, Wrath) ---- */
    heal_agent(w, 0);
    heal_agent(w, 1);
    /* Soul Split heal + Turmoil drain when Nex hits agent */
    w->combat.npc[bi].hp = 500;
    int att_pre_turm = w->agents[0].p.current[OSRS_SKILL_ATTACK];
    world_nex_moons_on_npc_hit_agent(w, 0, bi, 24);
    C(w->combat.npc[bi].hp == 524 && nx->soulsplit_healed >= 24);
    C(w->agents[0].p.current[OSRS_SKILL_ATTACK] == att_pre_turm - 2);

    /* Step until overhead alternates to Deflect Melee */
    int saw_deflect = 0;
    for (int t = 0; t < 35 && !saw_deflect; t++) {
        step(w);
        if (nx->overhead == NM_NEX_OH_DEFLECT_MELEE) saw_deflect = 1;
        for (uint32_t a = 0; a < 3; a++)
            if (w->agents[a].p.current[OSRS_SKILL_HITPOINTS] < 45) heal_agent(w, a);
    }
    C(saw_deflect && world_npc_type(w, bi) == NM_NPC_NEX_DEFLECT);
    /* Deflect Melee reflects melee damage back onto attacker */
    heal_agent(w, 1);
    int mod_melee = world_nex_moons_modify_hit(w, 1, bi, ATTACK_STYLE_MELEE, 40, 50);
    C(mod_melee == 24);
    C(nx->deflect_reflected >= 20 && w->agents[1].p.current[OSRS_SKILL_HITPOINTS] == 79);

    /* Finish Nex -> Wrath explosion after 4 ticks + Multi-agent MVP loot! */
    heal_agent(w, 0);
    heal_agent(w, 1);
    world_agent_place(w, 0, 2923, 5203, 0); /* inside 5x5 Wrath blast */
    world_agent_place(w, 1, 2912, 5203, 0); /* safe outside Wrath blast */
    world_nex_moons_land_hit(w, 0, bi, 900);
    C(nx->phase == NM_NEX_WRATH && world_npc_type(w, bi) == NM_NPC_NEX_DYING);
    step_n(w, NM_NEX_WRATH_TICKS + 1);
    C(nx->wraths == 1 && nx->kills == 1 && nx->phase == NM_NEX_RESPAWN);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99); /* hit by Wrath */
    C(w->agents[1].p.current[OSRS_SKILL_HITPOINTS] == 99); /* dodged Wrath */
    /* Agent 0 dealt most damage -> MVP gets Big bones + drops, Agent 1 & 2 also get contribution loot */
    C(nx->mvp_last == 0);
    C(count_ground_obj(w, 0, NM_OBJ_BIG_BONES) == 1);
    C(count_ground_any(w, 0) >= 2);
    C(count_ground_any(w, 1) >= 1);
    C(count_ground_any(w, 2) >= 1);

    /* Statistical check across 1,500 simulated Nex kills: all 6 uniques + Nihil shards + Nexling pet */
    int seen_helm = 0, seen_body = 0, seen_legs = 0, seen_vamb = 0, seen_horn = 0, seen_hilt = 0, seen_shards = 0;
    for (int k = 0; k < 1500; k++) {
        for (uint16_t oi = 0; oi < w->obj_used; oi++)
            if (w->objs[oi].obj != OSRS_OBJ_NONE) world_obj_remove(w, oi);
        nx->dmg[0] = 2500;
        nx->dmg[1] = 900;
        nx->dmg[2] = 0;
        nx->kills++;
        w->tick++;
        nm_nex_roll_loot(w, nx, osrs_world_pack_tile(NM_NEX_SPAWN_X, NM_NEX_SPAWN_Y, 0));
        for (uint16_t oi = 0; oi < w->obj_used; oi++) {
            uint16_t o = w->objs[oi].obj;
            if (o == NM_OBJ_TORVA_HELM_DMG) seen_helm++;
            else if (o == NM_OBJ_TORVA_BODY_DMG) seen_body++;
            else if (o == NM_OBJ_TORVA_LEGS_DMG) seen_legs++;
            else if (o == NM_OBJ_ZARYTE_VAMBS) seen_vamb++;
            else if (o == NM_OBJ_NIHIL_HORN) seen_horn++;
            else if (o == NM_OBJ_ANCIENT_HILT) seen_hilt++;
            else if (o == NM_OBJ_NIHIL_SHARD) seen_shards++;
        }
    }
    C(seen_helm > 0 && seen_body > 0 && seen_legs > 0 && seen_vamb > 0 && seen_horn > 0 && seen_hilt > 0 && seen_shards > 0);
    C(w_inv_count(w, 0, NM_OBJ_NEXLING) + w_inv_count(w, 1, NM_OBJ_NEXLING) > 0);
    world_destroy(w);
}

static void test_perilous_moons_and_lunar_chest(void) {
    printf("-- Perilous Moons (Blood, Blue, Eclipse + Highlighted Circle + Lunar Chest)\n");
    World* w = world_create(S, 3030, 2);
    max_agent(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_PERILOUSMOONS].progress, OSRS_QUEST_DEFS[OSRS_QUEST_PERILOUSMOONS].endstate);
    equip_uncharged_gear(w, 0, 28997, OSRS_OBJ_NONE, 0); /* Dual macuahuitl */

    WorldLoc blood_st = find_loc(w, NM_LOC_MOON_BLOOD_STATUE, 1405, 9626, 1416, 9636);
    WorldLoc blue_st = find_loc(w, NM_LOC_MOON_BLUE_STATUE, 1434, 9655, 1445, 9665);
    WorldLoc eclipse_st = find_loc(w, NM_LOC_MOON_ECLIPSE_STATUE, 1462, 9626, 1473, 9636);
    WorldLoc chest_loc = find_loc(w, NM_LOC_LUNAR_CHEST_CLOSED, 1508, 9575, 1518, 9585);
    C(blood_st.src != WORLD_NONE32 && blue_st.src != WORLD_NONE32 && eclipse_st.src != WORLD_NONE32 && chest_loc.src != WORLD_NONE32);

    /* ---- 1. BLOOD MOON ---- */
    run_loc(w, 0, blood_st, 1);
    struct WorldNexMoons* nm = w->nex_moons;
    NmMoon* bm = &nm->moons[NM_MOON_BLOOD];
    C(bm->active && bm->boss_is_static && bm->boss_npc != WORLD_NONE32);
    C(w->combat.npc[bm->boss_npc].hp == 500);

    /* Highlighted Circle check: inside boosts damage (+20% + flat armour -2), outside halves + chips */
    world_agent_place(w, 0, bm->circle_x, bm->circle_y, 0);
    int dmg_in = world_nex_moons_modify_hit(w, 0, bm->boss_npc, ATTACK_STYLE_MELEE, 20, 40);
    world_agent_place(w, 0, 1404, 9632, 0); /* outside circle */
    int dmg_out = world_nex_moons_modify_hit(w, 0, bm->boss_npc, ATTACK_STYLE_MELEE, 20, 40);
    C(dmg_in > dmg_out && bm->circle_hits == 1 && bm->outside_hits == 1);
    /* Verify Curse of the Moon chip damage outside circle */
    heal_agent(w, 0);
    step_n(w, 4);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99);

    /* Stand inside circle, let Blood Moon attack (curselife heal) and enter Blood Rain + Blood Jaguars */
    w->combat.npc[bm->boss_npc].hp = 300;
    int saw_rain = 0, saw_jag = 0;
    for (int t = 0; t < 160 && (!saw_rain || !saw_jag); t++) {
        heal_agent(w, 0);
        if (bm->phase == NM_MOON_NORMAL) world_agent_place(w, 0, bm->circle_x, bm->circle_y, 0);
        step(w);
        if (bm->phase == NM_MOON_SP1) saw_rain = 1;
        if (bm->phase == NM_MOON_SP2 && bm->helper_slot != NM_NO_SLOT) {
            saw_jag = 1;
            /* Attack Blood Jaguar -> heals player and kills jaguar */
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 60;
            uint32_t ji = nm->npcs[bm->helper_slot].world_idx;
            world_nex_moons_land_hit(w, 0, ji, 20);
            C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 80);
            world_nex_moons_land_hit(w, 0, ji, 100);
            C(bm->jaguars_killed == 1);
        }
    }
    C(saw_rain && saw_jag && bm->boss_healed > 0);
    /* Step until Blood Moon returns to normal phase, then finish Blood Moon */
    while (bm->phase != NM_MOON_NORMAL) {
        heal_agent(w, 0);
        step(w);
    }
    world_nex_moons_land_hit(w, 0, bm->boss_npc, 600);
    C(bm->kills == 1 && (nm->moons_killed_mask[0] & (1u << NM_MOON_BLOOD)));
    world_moons_leave(w, 0);

    /* ---- 2. BLUE MOON ---- */
    heal_agent(w, 0);
    equip_uncharged_gear(w, 0, 28997, OSRS_OBJ_NONE, 0);
    run_loc(w, 0, blue_st, 1);
    NmMoon* bl = &nm->moons[NM_MOON_BLUE];
    C(bl->active && bl->boss_is_static);
    /* Chill stacks slow attacks */
    nm->moon_chill[0] = 6;
    C(world_nex_moons_attack_delay_extra(w, 0) == 2);
    /* Drive Weapon Freeze (icicle shatter) + Frost Storm (braziers relight) */
    int saw_freeze = 0, saw_storm = 0;
    for (int t = 0; t < 160 && (!saw_freeze || !saw_storm); t++) {
        heal_agent(w, 0);
        if (bl->phase == NM_MOON_NORMAL) world_agent_place(w, 0, bl->circle_x, bl->circle_y, 0);
        step(w);
        if (bl->phase == NM_MOON_SP1 && bl->helper_slot != NM_NO_SLOT) {
            saw_freeze = 1;
            C(w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
            C(bl->frozen_weapon == 28997);
            /* Shatter Frozen Weapons icicle -> weapon immediately restored! */
            uint32_t ii = nm->npcs[bl->helper_slot].world_idx;
            world_nex_moons_land_hit(w, 0, ii, 30);
            C(bl->icicles_shattered == 1);
            C(w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 28997);
        }
        if (bl->phase == NM_MOON_SP2) {
            saw_storm = 1;
            nm->moon_chill[0] = 8;
            /* Walk to both braziers to relight them -> ends Frost Storm & halves Chill */
            world_agent_place(w, 0, NM_BLUE_BRAZIER[0][0], NM_BLUE_BRAZIER[0][1], 0);
            step(w);
            C(bl->brazier_lit[0] == 1);
            world_agent_place(w, 0, NM_BLUE_BRAZIER[1][0], NM_BLUE_BRAZIER[1][1], 0);
            step(w);
            C(bl->braziers_cleared == 1 && bl->phase == NM_MOON_NORMAL && nm->moon_chill[0] == 4);
        }
    }
    C(saw_freeze && saw_storm);
    world_nex_moons_land_hit(w, 0, bl->boss_npc, 600);
    C(bl->kills == 1 && (nm->moons_killed_mask[0] & (1u << NM_MOON_BLUE)));

    /* Verify death while weapon is frozen restores weapon safely (never lost) */
    world_moons_leave(w, 0);
    run_loc(w, 0, blue_st, 1);
    bl->frozen_agent = 0;
    bl->frozen_weapon = 28997;
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
    world_nex_moons_on_agent_death(w, 0);
    C(w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 28997 && bl->frozen_weapon == OSRS_OBJ_NONE);

    /* ---- 3. ECLIPSE MOON ---- */
    heal_agent(w, 0);
    run_loc(w, 0, eclipse_st, 1);
    NmMoon* ec = &nm->moons[NM_MOON_ECLIPSE];
    C(ec->active && ec->boss_is_static);
    int saw_clone = 0, saw_orb = 0;
    for (int t = 0; t < 180 && (!saw_clone || !saw_orb); t++) {
        heal_agent(w, 0);
        if (ec->phase == NM_MOON_NORMAL) world_agent_place(w, 0, ec->circle_x, ec->circle_y, 0);
        else if (ec->phase == NM_MOON_SP2) world_agent_place(w, 0, ec->shield_x, ec->shield_y, 0);
        step(w);
        if (ec->phase == NM_MOON_SP1 && ec->helper_slot != NM_NO_SLOT && !ec->clone_parried) {
            saw_clone = 1;
            uint16_t hp_pre = w->combat.npc[ec->boss_npc].hp;
            C(world_moons_parry_clone(w, 0, ec->clone_dir) == 1);
            C(w->combat.npc[ec->boss_npc].hp < hp_pre); /* immediate melee counterattack! */
        }
        if (ec->phase == NM_MOON_SP2) {
            saw_orb = 1;
            /* Follow Moon Shield for 6 ticks -> blocks rays & reflects damage onto Eclipse Moon */
            for (int r = 0; r < 6; r++) {
                world_agent_place(w, 0, ec->shield_x, ec->shield_y, 0);
                step(w);
            }
            /* Step away from Moon Shield for 3 ticks -> takes Searing Sun Ray hit + Curse stacks */
            world_agent_place(w, 0, 1476, 9632, 0);
            step_n(w, 3);
        }
    }
    C(saw_clone && saw_orb && ec->clones_parried >= 5 && ec->rays_reflected >= 2 && ec->rays_hit >= 1);
    while (ec->phase != NM_MOON_NORMAL) {
        heal_agent(w, 0);
        step(w);
    }
    world_nex_moons_land_hit(w, 0, ec->boss_npc, 600);
    C(ec->kills == 1 && nm->moons_killed_mask[0] == 0x7); /* all 3 Moons defeated! */
    world_moons_leave(w, 0);

    /* ---- 4. LUNAR CHEST + DUPLICATE PROTECTION ---- */
    /* Claim via real Lunar Chest loc 51346 */
    world_agent_place(w, 0, 1513, 9578, 0);
    run_loc(w, 0, chest_loc, 1);
    C(nm->moons_killed_mask[0] == 0 && nm->lunar_chests_opened == 1);

    /* Verify per-set duplicate protection across all 3 sets (12 unique pieces):
       Before any set has 4/4 pieces, NO duplicate piece within that set may drop! */
    nm->moons_log_mask[0] = 0;
    int set_got[3][4] = {{0}};
    int dup_before_complete = 0;
    int got_darts = 0, got_bones = 0, got_shards = 0;
    for (int c = 0; c < 1500 && nm->moons_log_mask[0] != 0x0FFFu; c++) {
        memset(&w->agents[0].inv, 0, sizeof(w->agents[0].inv));
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) w->agents[0].inv.obj[s] = OSRS_OBJ_NONE;
        nm->moons_killed_mask[0] = 0x7;
        w->tick++;
        C(world_moons_claim_chest(w, 0) == 1);
        if (w_inv_count(w, 0, 28991) > 0) got_darts++;
        if (w_inv_count(w, 0, osrs_obj_cert_link(29378)) > 0) got_bones++;
        if (w_inv_count(w, 0, 29381) > 0) got_shards++;
        for (int m = 0; m < 3; m++) {
            int had_all = set_got[m][0] && set_got[m][1] && set_got[m][2] && set_got[m][3];
            for (int p = 0; p < 4; p++) {
                if (w_inv_count(w, 0, NM_LUNAR_UNIQUES[m][p]) > 0) {
                    if (!had_all && set_got[m][p]) dup_before_complete++;
                    set_got[m][p]++;
                }
            }
        }
    }
    C(nm->moons_log_mask[0] == 0x0FFFu);
    C(dup_before_complete == 0);
    C(got_darts > 0 && got_bones > 0 && got_shards > 0);
    world_destroy(w);
}

static uint64_t run_determinism_scenario(uint64_t seed) {
    World* w = world_create(S, seed, 2);
    for (uint32_t a = 0; a < 2; a++) {
        max_agent(w, a);
        equip_ceremonial(w, a);
    }
    osrs_quest_var_set(w->agents[1].quest, OSRS_QUEST_DEFS[OSRS_QUEST_PERILOUSMOONS].progress, OSRS_QUEST_DEFS[OSRS_QUEST_PERILOUSMOONS].endstate);
    world_nex_enter(w, 0);
    world_moons_enter(w, 1, NM_MOON_BLOOD);
    equip_uncharged_gear(w, 0, 20997, 11212, 1000);
    equip_uncharged_gear(w, 1, 28997, OSRS_OBJ_NONE, 0);
    world_agent_place(w, 0, 2923, 5203, 0);
    uint32_t bi = w->nex_moons->npcs[w->nex_moons->nex.boss_slot].world_idx;
    uint32_t mi = w->nex_moons->moons[NM_MOON_BLOOD].boss_npc;
    for (int t = 0; t < 40; t++) {
        world_agent_place(w, 1, w->nex_moons->moons[NM_MOON_BLOOD].circle_x, w->nex_moons->moons[NM_MOON_BLOOD].circle_y, 0);
        if ((t % 4) == 0) {
            attack_npc(0, bi);
            attack_npc(1, mi);
        }
        step(w);
    }
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_determinism(void) {
    printf("-- Bit-exact determinism (Nex + Perilous Moons)\n");
    uint64_t h1 = run_determinism_scenario(0xDEADBEEF42ull);
    uint64_t h2 = run_determinism_scenario(0xDEADBEEF42ull);
    uint64_t h3 = run_determinism_scenario(0xDEADBEEF43ull);
    C(h1 == h2 && h1 != h3 && h1 != 0);
}

static void test_nex_retrieval(void) {
    const int lobby[][2] = {{2858, 5216}, {2901, 5200}};
    for (int i = 0; i < 2; i++) {
        World* w = world_create(S, 4720, 1);
        WorldAgent* a = &w->agents[0];
        max_agent(w, 0);
        world_agent_place(w, 0, 2908, 5203, 0);
        osrs_obj_inv_add(&a->inv, 560, 10);
        world_nex_add_kc(w, 0, 40);
        C(world_nex_enter(w, 0));
        world_death_begin(w, 0);
        for (int t = 0; t < 20 && a->c.life == WORLD_LIFE_DYING; t++) step(w);
        C(a->c.life == WORLD_LIFE_ALIVE && !w->nex_moons->nex.in_nex[0]);
        C(w->combat.retrieval && w->combat.retrieval[0].service == WORLD_RETRIEVAL_NEX);
        C(!w->combat.graves[0].n && w_inv_count(w, 0, 560) == 3);

        int x = lobby[i][0], y = lobby[i][1];
        WorldLoc chest = find_loc(w, 42854, x, y, x, y);
        C(chest.src != WORLD_NONE32);
        world_agent_place(w, 0, x - 1, y, 0);
        osrs_obj_inv_add(&a->inv, WORLD_OBJ_COINS, 99999);
        run_loc(w, 0, chest, 1);
        C(w_inv_count(w, 0, WORLD_OBJ_COINS) == 99999 && w_inv_count(w, 0, 560) == 3);
        osrs_obj_inv_add(&a->inv, WORLD_OBJ_COINS, 100001);
        run_loc(w, 0, chest, 1);
        C(w_inv_count(w, 0, WORLD_OBJ_COINS) == 100000 && w_inv_count(w, 0, 560) == 10);
        run_loc(w, 0, chest, 1);
        C(w_inv_count(w, 0, WORLD_OBJ_COINS) == 100000 && w_inv_count(w, 0, 560) == 10);

        world_nex_add_kc(w, 0, 40);
        C(world_nex_enter(w, 0));
        world_nex_moons_agent_logout(w, 0);
        C(!w->combat.retrieval[0].n && w_inv_count(w, 0, 560) == 10);
        world_nex_add_kc(w, 0, 40);
        C(world_nex_enter(w, 0));
        w_teleport(w, 0, osrs_world_pack_tile(2908, 5203, 0));
        world_death_respawn(w, 0);
        C(!w->combat.retrieval[0].n && w->combat.graves[0].n);
        world_destroy(w);
    }
}

int main(void) {
    boss_fixture_open();

    test_invariants_and_gate();
    test_nex_full_5_phases_and_loot();
    test_nex_retrieval();
    test_perilous_moons_and_lunar_chest();
    test_determinism();

    boss_fixture_close();
    return osrs_test_summary();
}
