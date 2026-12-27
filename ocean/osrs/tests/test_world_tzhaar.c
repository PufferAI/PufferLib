/* Headless E2E verification for TzHaar Fight Cave (63 waves -> Fire Cape + 8,064 Tokkul)
   and The Inferno (69 waves -> Infernal Cape + 16,440 Tokkul) in world_boss_tzhaar.h:
   all 6 Fight Cave wave mobs, Tz-Kih prayer drain, Tz-Kek melee recoil & split, Yt-MejKot heal,
   TzTok-Jad 3t telegraphed attacks & 4 Yt-HurKot healers, Fire Cape + 8,064 Tokkul win, safe death & exit,
   Fire Cape sacrifice gate to TzHaar-Ket-Keh, Inferno 3 destructible pillars & collapse damage,
   Jal-Nib nibblers, Jal-MejRah run/stat drain, Jal-Ak 3t prayer scan & 3 bloblet split, Jal-ImKot dig,
   Jal-Zek dead mob revival, Wave 67 Single Jad (5 healers), Wave 68 Triple Jads, Wave 69 TzKal-Zuk
   (moving Ancestral Glyph shield, safespot vs 251 unshielded hit, Ranger+Mage sets, Jad at <480 HP,
   4 Jal-MejJak healers + sparks + enrage at <240 HP, Infernal Cape + 16,440 Tokkul win),
   multi-agent independent solo instances, and byte-exact determinism. */
#include "ocean/osrs/tests/world_boss_fixture.h"

static void restore_hp_prayer_energy(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->p.current[OSRS_SKILL_HITPOINTS] = a->p.base[OSRS_SKILL_HITPOINTS];
    a->p.current[OSRS_SKILL_PRAYER] = a->p.base[OSRS_SKILL_PRAYER];
    a->p.run_energy = OSRS_RUN_ENERGY_FULL;
}

static void set_prayer_mask(World* w, uint32_t agent, uint32_t mask) {
    WorldAgent* a = &w->agents[agent];
    a->c.prayers = a->c.prayers_on = mask;
    world_prayers_set(a, mask);
}

static void equip_tbow(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 20997; /* Twisted bow */
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = 11212; /* Dragon arrow */
    a->worn.count[OSRS_WEARPOS_QUIVER] = 5000;
    a->worn.obj[OSRS_WEARPOS_FRONT] = 19547; /* Necklace of anguish */
    a->worn.count[OSRS_WEARPOS_FRONT] = 1;
    a->worn.obj[OSRS_WEARPOS_TORSO] = 11828; /* Armadyl chestplate */
    a->worn.count[OSRS_WEARPOS_TORSO] = 1;
    a->worn.obj[OSRS_WEARPOS_LEGS] = 11830; /* Armadyl chainskirt */
    a->worn.count[OSRS_WEARPOS_LEGS] = 1;
    a->worn.obj[OSRS_WEARPOS_BACK] = 22109; /* Ava's assembler */
    a->worn.count[OSRS_WEARPOS_BACK] = 1;
    a->c.stances = 0;
    world_spec_bar_check(a);
}

static void equip_melee(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 4151; /* Abyssal whip */
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = OSRS_OBJ_NONE;
    a->worn.count[OSRS_WEARPOS_QUIVER] = 0;
    a->c.stances = 0;
    world_spec_bar_check(a);
}

static uint32_t find_static_npc(const World* w, uint16_t npc_id) {
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++)
        if (w->s->npc_spawns[i].npc == npc_id) return i;
    return WORLD_NONE32;
}

static void run_loc(World* w, uint32_t agent, WorldLoc l, uint8_t op) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle};
    uint16_t sc = world_target_script(w, &t, WORLD_TRIGGER_OP);
    C(sc == WORLD_SCRIPT_TZHAAR);
    world_run_script(w, agent, sc, &t, 0);
}

static int count_mobs(const World* w, uint32_t agent, int kind) {
    const WorldTzhaarInst* inst = world_tzhaar_inst(w, agent);
    if (!inst) return 0;
    int n = 0;
    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && (kind < 0 || inst->npcs[s].kind == kind)) n++;
    return n;
}

static int find_mob_slot(const World* w, uint32_t agent, int kind) {
    const WorldTzhaarInst* inst = world_tzhaar_inst(w, agent);
    if (!inst) return -1;
    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && (kind < 0 || inst->npcs[s].kind == kind)) return s;
    return -1;
}

static void attack_slot(World* w, uint32_t agent, int slot) {
    const WorldTzhaarNpc* tn = &w->tzhaar->inst[agent].npcs[slot];
    IN[agent] = (WorldInput){.click = WORLD_CLICK_NPC, .handle = tn->world_idx, .op = 2};
}

static void pray_for_jads(World* w, uint32_t agent) {
    const WorldTzhaarInst* inst = world_tzhaar_inst(w, agent);
    if (!inst) return;
    int best = -1;
    uint32_t best_t = WORLD_NONE32;
    for (int j = 0; j < TZ_MAX_JAD_HITS; j++) {
        if (inst->jad_hits[j].active && inst->jad_hits[j].check_tick < best_t) {
            best_t = inst->jad_hits[j].check_tick;
            best = j;
        }
    }
    if (best >= 0 && best_t <= w->tick + 2u) {
        set_prayer_mask(w, agent, inst->jad_hits[best].style == ATTACK_STYLE_MAGIC
                                 ? OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC)
                                 : OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES));
    }
}

static int tz_near_any_jad(const World* w, const WorldTzhaarInst* inst, int x, int y) {
    for (int s = 0; s < TZ_MAX_NPCS; s++) {
        if (!inst->npcs[s].active) continue;
        if (inst->npcs[s].kind != TZ_MOB_FC_JAD && inst->npcs[s].kind != TZ_MOB_INF_JAD) continue;
        const WorldNpc* jn = &w->npcs[inst->npcs[s].world_idx];
        if (encounter_rect_distance(x, y, 1, jn->x, jn->y, jn->size) <= 2) return 1;
    }
    return 0;
}

static void kill_slot_with_tbow(World* w, uint32_t agent, int slot, int max_ticks) {
    equip_tbow(w, agent);
    const WorldTzhaarInst* init = world_tzhaar_inst(w, agent);
    if (!init || slot < 0 || !init->npcs[slot].active) return;
    uint8_t orig_kind = init->npcs[slot].kind;
    for (int t = 0; t < max_ticks; t++) {
        const WorldTzhaarInst* inst = world_tzhaar_inst(w, agent);
        if (!inst || inst->mode == TZ_MODE_NONE || !inst->npcs[slot].active || inst->npcs[slot].kind != orig_kind) return;
        const WorldNpc* n = &w->npcs[inst->npcs[slot].world_idx];
        int need_move = encounter_rect_distance(w->agents[agent].p.x, w->agents[agent].p.y, 1, n->x, n->y, n->size) > 9 ||
                        !world_tzhaar_player_los(w, &w->agents[agent], inst->npcs[slot].world_idx);
        if (need_move) {
            int placed = 0;
            for (int r = 3; r <= 8 && !placed; r++) {
                int cand[4][2] = {{(int)n->x - r, (int)n->y}, {(int)n->x + n->size + r - 1, (int)n->y},
                                  {(int)n->x, (int)n->y - r}, {(int)n->x, (int)n->y + n->size + r - 1}};
                for (int c = 0; c < 4; c++) {
                    if (tz_tile_walkable(w, inst, cand[c][0], cand[c][1], 1) && !tz_near_any_jad(w, inst, cand[c][0], cand[c][1])) {
                        world_agent_place(w, agent, (uint32_t)cand[c][0], (uint32_t)cand[c][1], 0);
                        if (world_tzhaar_player_los(w, &w->agents[agent], inst->npcs[slot].world_idx)) {
                            placed = 1;
                            break;
                        }
                    }
                }
            }
        }
        pray_for_jads(w, agent);
        restore_hp_prayer_energy(w, agent);
        attack_slot(w, agent, slot);
        step(w);
    }
}

static void test_invariants(void) {
    printf("tzhaar invariants\n");
    C(sizeof(WorldAgent) == 1088);
    C(WORLD_SCRIPT_TZHAAR != WORLD_SCRIPT_COX);
    C(WORLD_SCRIPT_TZHAAR != WORLD_SCRIPT_TOA);
    C(WORLD_SCRIPT_TZHAAR != WORLD_SCRIPT_OPEN_BANK);

    World* w = world_create(S, 42, 1);
    C(w->tzhaar == NULL);

    /* Verify exact 63-wave Fight Cave decomposition */
    uint8_t mobs[8];
    C(tz_fc_wave_mobs(1, mobs) == 1 && mobs[0] == TZ_MOB_FC_KIH);
    C(tz_fc_wave_mobs(2, mobs) == 2 && mobs[0] == TZ_MOB_FC_KIH && mobs[1] == TZ_MOB_FC_KIH);
    C(tz_fc_wave_mobs(3, mobs) == 1 && mobs[0] == TZ_MOB_FC_KEK);
    C(tz_fc_wave_mobs(6, mobs) == 2 && mobs[0] == TZ_MOB_FC_KEK && mobs[1] == TZ_MOB_FC_KEK);
    C(tz_fc_wave_mobs(7, mobs) == 1 && mobs[0] == TZ_MOB_FC_XIL);
    C(tz_fc_wave_mobs(15, mobs) == 1 && mobs[0] == TZ_MOB_FC_MEJKOT);
    C(tz_fc_wave_mobs(31, mobs) == 1 && mobs[0] == TZ_MOB_FC_ZEK);
    C(tz_fc_wave_mobs(60, mobs) == 4 && mobs[0] == TZ_MOB_FC_ZEK && mobs[1] == TZ_MOB_FC_MEJKOT && mobs[2] == TZ_MOB_FC_XIL && mobs[3] == TZ_MOB_FC_XIL);
    C(tz_fc_wave_mobs(62, mobs) == 2 && mobs[0] == TZ_MOB_FC_ZEK && mobs[1] == TZ_MOB_FC_ZEK);
    C(tz_fc_wave_mobs(63, mobs) == 1 && mobs[0] == TZ_MOB_FC_JAD);

    /* Verify canonical 69-wave Inferno definitions */
    C(INF_CORE_WAVES[0].count == 4);
    C(INF_CORE_WAVES[61].count == 9);
    C(INF_CORE_WAVES[66].count == 1 && INF_CORE_WAVES[66].types[0] == INF_CORE_NPC_JAD);
    C(INF_CORE_WAVES[67].count == 3 && INF_CORE_WAVES[67].types[2] == INF_CORE_NPC_JAD);
    C(INF_CORE_WAVES[68].count == 1 && INF_CORE_WAVES[68].types[0] == INF_CORE_NPC_ZUK);

    world_destroy(w);
}

static void test_fight_cave_full(void) {
    printf("fight cave waves, mechanics, jad & fire cape\n");
    World* w = world_create(S, 101, 1);
    max_agent(w, 0);
    world_agent_place(w, 0, TZ_FC_OUT_X, TZ_FC_OUT_Y, 0);

    WorldLoc ent = find_loc(w, TZ_LOC_FC_ENTRANCE, 2435, 5164, 2442, 5170);
    C(ent.src != WORLD_NONE32);
    run_loc(w, 0, ent, 1);

    const WorldTzhaarInst* inst = world_tzhaar_inst(w, 0);
    C(inst != NULL && inst->mode == TZ_MODE_FIGHT_CAVE && inst->wave == 1);
    C(w->agents[0].p.x == TZ_FC_IN_X && w->agents[0].p.y == TZ_FC_IN_Y);
    C(count_mobs(w, 0, TZ_MOB_FC_KIH) == 1);

    /* Wave 1: Tz-Kih drains prayer even with Protect from Melee */
    int kih_slot = find_mob_slot(w, 0, TZ_MOB_FC_KIH);
    C(kih_slot >= 0);
    WorldNpc* kn = &w->npcs[inst->npcs[kih_slot].world_idx];
    world_agent_place(w, 0, (uint32_t)(kn->x + 1), kn->y, 0);
    set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    int pray_before = w->agents[0].p.current[OSRS_SKILL_PRAYER];
    step_n(w, 6);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] < pray_before);
    set_prayer_mask(w, 0, 0);

    /* Kill Wave 1 -> auto-advances to Wave 2 (2x Tz-Kih) */
    kill_slot_with_tbow(w, 0, kih_slot, 60);
    step_n(w, TZ_FC_WAVE_DELAY + 2);
    C(inst->wave == 2 && count_mobs(w, 0, TZ_MOB_FC_KIH) == 2);

    /* Kill Wave 2 -> auto-advances to Wave 3 (1x Tz-Kek level 45) */
    for (int k = 0; k < 2; k++) {
        int s = find_mob_slot(w, 0, TZ_MOB_FC_KIH);
        if (s >= 0) kill_slot_with_tbow(w, 0, s, 60);
    }
    step_n(w, TZ_FC_WAVE_DELAY + 2);
    C(inst->wave == 3 && count_mobs(w, 0, TZ_MOB_FC_KEK) == 1);

    /* Wave 3: Tz-Kek melee recoil (1 dmg) + splits into 2x level 22 on death */
    int kek_slot = find_mob_slot(w, 0, TZ_MOB_FC_KEK);
    WorldNpc* kkn = &w->npcs[inst->npcs[kek_slot].world_idx];
    world_agent_place(w, 0, (uint32_t)(kkn->x - 1), kkn->y, 0);
    equip_melee(w, 0);
    set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    restore_hp_prayer_energy(w, 0);
    int recoil_seen = 0;
    for (int t = 0; t < 40 && inst->npcs[kek_slot].active && inst->npcs[kek_slot].kind == TZ_MOB_FC_KEK; t++) {
        int hp_before = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
        attack_slot(w, 0, kek_slot);
        step(w);
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < hp_before) recoil_seen = 1;
    }
    C(recoil_seen);
    if (inst->npcs[kek_slot].active && inst->npcs[kek_slot].kind == TZ_MOB_FC_KEK) kill_slot_with_tbow(w, 0, kek_slot, 60);
    C(count_mobs(w, 0, TZ_MOB_FC_KEK_SPLIT) == 2);
    C(inst->wave == 3); /* Must kill splits before Wave 4 */
    for (int k = 0; k < 2; k++) {
        int s = find_mob_slot(w, 0, TZ_MOB_FC_KEK_SPLIT);
        if (s >= 0) kill_slot_with_tbow(w, 0, s, 60);
    }
    step_n(w, TZ_FC_WAVE_DELAY + 2);
    C(inst->wave == 4);

    /* Wave 7: Tok-Xil (ranged/melee) */
    world_tzhaar_start_wave(w, 0, 7);
    C(count_mobs(w, 0, TZ_MOB_FC_XIL) == 1);
    int xil_slot = find_mob_slot(w, 0, TZ_MOB_FC_XIL);
    kill_slot_with_tbow(w, 0, xil_slot, 80);
    step_n(w, TZ_FC_WAVE_DELAY + 2);
    C(inst->wave == 8);

    /* Wave 15: Yt-MejKot heals below 50% HP */
    world_tzhaar_start_wave(w, 0, 15);
    int mej_slot = find_mob_slot(w, 0, TZ_MOB_FC_MEJKOT);
    C(mej_slot >= 0);
    WorldNpc* mn = &w->npcs[inst->npcs[mej_slot].world_idx];
    world_agent_place(w, 0, (uint32_t)(mn->x - 1), mn->y, 0);
    w->combat.npc[inst->npcs[mej_slot].world_idx].hp = 30;
    set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    step_n(w, 6);
    C(w->combat.npc[inst->npcs[mej_slot].world_idx].hp > 30);

    /* Wave 31: Ket-Zek magic attack */
    world_tzhaar_start_wave(w, 0, 31);
    int zek_slot = find_mob_slot(w, 0, TZ_MOB_FC_ZEK);
    C(zek_slot >= 0);
    C(w->combat.npc[inst->npcs[zek_slot].world_idx].hp == 160);
    WorldNpc* zn = &w->npcs[inst->npcs[zek_slot].world_idx];
    world_agent_place(w, 0, (uint32_t)(zn->x - 4), zn->y, 0);
    set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    restore_hp_prayer_energy(w, 0);
    step_n(w, 10);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99); /* Protect Magic blocks Ket-Zek */

    /* Wave 63: TzTok-Jad (3t telegraphed prayer check + 4 Yt-HurKot healers at <=50% HP + Fire Cape + 8,064 Tokkul) */
    world_tzhaar_start_wave(w, 0, 63);
    int jad_slot = find_mob_slot(w, 0, TZ_MOB_FC_JAD);
    C(jad_slot >= 0);
    WorldNpc* jn = &w->npcs[inst->npcs[jad_slot].world_idx];
    world_agent_place(w, 0, (uint32_t)(jn->x - 5), jn->y, 0);
    restore_hp_prayer_energy(w, 0);
    set_prayer_mask(w, 0, 0);

    /* Wait for Jad telegraph, then react before t+3 -> 0 damage! */
    int telegraphed = 0;
    for (int t = 0; t < 20; t++) {
        step(w);
        uint8_t ts = inst->npcs[jad_slot].telegraph_style;
        if (ts == ATTACK_STYLE_RANGED || ts == ATTACK_STYLE_MAGIC) {
            telegraphed = 1;
            set_prayer_mask(w, 0, ts == ATTACK_STYLE_MAGIC ? OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC)
                                                      : OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES));
            step_n(w, 6);
            break;
        }
    }
    C(telegraphed);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);

    /* Damage Jad <= 50% HP (125) -> 4 Yt-HurKot healers spawn */
    w->combat.npc[inst->npcs[jad_slot].world_idx].hp = 128;
    equip_tbow(w, 0);
    for (int t = 0; t < 60 && count_mobs(w, 0, TZ_MOB_FC_HURKOT) == 0; t++) {
        restore_hp_prayer_energy(w, 0);
        set_prayer_mask(w, 0, inst->npcs[jad_slot].telegraph_style == ATTACK_STYLE_MAGIC
                             ? OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC)
                             : OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES));
        attack_slot(w, 0, jad_slot);
        step(w);
    }
    C(count_mobs(w, 0, TZ_MOB_FC_HURKOT) == 4);

    /* Tag one healer -> aggro switches off Jad, then tag/clear healers & finish Jad */
    int hslot = find_mob_slot(w, 0, TZ_MOB_FC_HURKOT);
    C(hslot >= 0 && inst->npcs[hslot].aggro_slot == (uint8_t)jad_slot);
    attack_slot(w, 0, hslot);
    step_n(w, 3);
    C(!inst->npcs[hslot].active || inst->npcs[hslot].aggro_slot == TZ_NO_SLOT);

    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_FC_HURKOT)
            w->tzhaar->inst[0].npcs[s].aggro_slot = TZ_NO_SLOT, w->tzhaar->inst[0].npcs[s].heal_timer = 0;
    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_FC_HURKOT) {
            w->combat.npc[inst->npcs[s].world_idx].hp = 1;
            kill_slot_with_tbow(w, 0, s, 40);
        }

    /* Finish Jad -> Fire Cape + 8,064 Tokkul + teleported outside */
    w->combat.npc[inst->npcs[jad_slot].world_idx].hp = 1;
    kill_slot_with_tbow(w, 0, jad_slot, 200);
    C(inst->mode == TZ_MODE_NONE);
    C(inst->fc_clears == 1);
    C(w->agents[0].p.x == TZ_FC_OUT_X && w->agents[0].p.y == TZ_FC_OUT_Y);
    C(w_inv_count(w, 0, TZ_OBJ_FIRE_CAPE) == 1);
    C(w_inv_count(w, 0, TZ_OBJ_TOKKUL) == TZ_FC_TOKKUL_WIN);
    C(count_mobs(w, 0, -1) == 0);

    /* Safe death on Wave 31 -> keeps Fire Cape, gets 30*31=930 proportional Tokkul */
    run_loc(w, 0, ent, 1);
    world_tzhaar_start_wave(w, 0, 31);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 1;
    world_npc_hit_in(&w->agents[0], inst->npcs[find_mob_slot(w, 0, TZ_MOB_FC_ZEK)].world_idx, w->tick + 1, 1, ATTACK_STYLE_NONE, 0);
    step_n(w, 8);
    C(inst->mode == TZ_MODE_NONE);
    C(w->agents[0].c.life == WORLD_LIFE_ALIVE);
    C(w->agents[0].p.x == TZ_FC_OUT_X && w->agents[0].p.y == TZ_FC_OUT_Y);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);
    C(w_inv_count(w, 0, TZ_OBJ_FIRE_CAPE) == 1);
    C(w_inv_count(w, 0, TZ_OBJ_TOKKUL) == TZ_FC_TOKKUL_WIN + 30u * 31u);

    /* Early exit via real loc 11834 */
    run_loc(w, 0, ent, 1);
    C(inst->mode == TZ_MODE_FIGHT_CAVE);
    WorldLoc ex = find_loc(w, TZ_LOC_FC_EXIT, 2410, 5115, 2416, 5119);
    C(ex.src != WORLD_NONE32);
    run_loc(w, 0, ex, 1);
    C(inst->mode == TZ_MODE_NONE);
    C(w->agents[0].p.x == TZ_FC_OUT_X && w->agents[0].p.y == TZ_FC_OUT_Y);

    world_destroy(w);
}

static void test_inferno_gate_and_full(void) {
    printf("inferno fire cape gate, pillars, waves, triple jads & zuk\n");
    World* w = world_create(S, 202, 1);
    max_agent(w, 0);
    world_agent_place(w, 0, TZ_INF_OUT_X, TZ_INF_OUT_Y, 0);

    WorldLoc inf_ent = find_loc(w, TZ_LOC_INF_ENTRANCE, 2490, 5120, 2500, 5130);
    C(inf_ent.src != WORLD_NONE32);

    /* Locked before sacrificing Fire Cape */
    run_loc(w, 0, inf_ent, 1);
    const WorldTzhaarInst* inst = world_tzhaar_inst(w, 0);
    C(inst != NULL && !inst->inferno_unlocked && inst->mode == TZ_MODE_NONE);
    C(w->agents[0].p.x == TZ_INF_OUT_X && w->agents[0].p.y == TZ_INF_OUT_Y);

    /* Sacrifice Fire Cape (6570) to TzHaar-Ket-Keh (7690) */
    uint32_t ket = find_static_npc(w, TZ_NPC_KET_KEH);
    C(ket != WORLD_NONE32);
    w_give(w, 0, TZ_OBJ_FIRE_CAPE, 1);
    WorldTarget kt = {.handle = ket, .type = TZ_NPC_KET_KEH, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_USE, .use_obj = TZ_OBJ_FIRE_CAPE};
    C(world_target_script(w, &kt, WORLD_TRIGGER_OP) == WORLD_SCRIPT_TZHAAR);
    world_run_script(w, 0, WORLD_SCRIPT_TZHAAR, &kt, 0);
    C(inst->inferno_unlocked == 1);
    C(w_inv_count(w, 0, TZ_OBJ_FIRE_CAPE) == 0);

    /* Enter Inferno -> Wave 1, 3 pillars at 255 HP, 3 Nibblers + 1 Bat */
    run_loc(w, 0, inf_ent, 1);
    C(inst->mode == TZ_MODE_INFERNO && inst->wave == 1);
    C(w->agents[0].p.x == TZ_INF_START_X && w->agents[0].p.y == TZ_INF_START_Y);
    C(inst->pillars[0].active && inst->pillars[1].active && inst->pillars[2].active);
    C(inst->pillars[0].hp == TZ_INF_PILLAR_HP);
    C(count_mobs(w, 0, TZ_MOB_INF_NIBBLER) == 3 && count_mobs(w, 0, TZ_MOB_INF_BAT) == 1);

    /* Nibblers damage target pillar & collapse deals 49 to adjacent player */
    uint8_t tp = inst->nibbler_target_pillar;
    C(tp < TZ_INF_PILLARS);
    int px = inst->pillars[tp].x, py = inst->pillars[tp].y;
    for (int s = 0; s < TZ_MAX_NPCS; s++) {
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_INF_NIBBLER) {
            w->npcs[inst->npcs[s].world_idx].x = (uint16_t)(px - 1);
            w->npcs[inst->npcs[s].world_idx].y = (uint16_t)py;
        }
    }
    w->tzhaar->inst[0].pillars[tp].hp = 1;
    world_agent_place(w, 0, (uint32_t)(px + 3), (uint32_t)py, 0);
    restore_hp_prayer_energy(w, 0);
    for (int t = 0; t < 20 && inst->pillars[tp].active; t++) step(w);
    C(!inst->pillars[tp].active);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] <= 50);

    /* Jal-MejRah (Bat) drains run energy */
    int bat_slot = find_mob_slot(w, 0, TZ_MOB_INF_BAT);
    C(bat_slot >= 0);
    WorldNpc* bn = &w->npcs[inst->npcs[bat_slot].world_idx];
    world_agent_place(w, 0, (uint32_t)(bn->x > TZ_INF_MIN_X + 2 ? bn->x - 2 : bn->x + 2), bn->y, 0);
    restore_hp_prayer_energy(w, 0);
    set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES));
    step_n(w, 8);
    C(w->agents[0].p.run_energy < OSRS_RUN_ENERGY_FULL);

    /* Wave 4: Jal-Ak (Blob) scans overhead prayer 3t early & splits into 3 bloblets on death */
    world_tzhaar_start_wave(w, 0, 4);
    int blob_slot = find_mob_slot(w, 0, TZ_MOB_INF_BLOB);
    C(blob_slot >= 0);
    WorldNpc* bln = &w->npcs[inst->npcs[blob_slot].world_idx];
    world_agent_place(w, 0, (uint32_t)(bln->x > TZ_INF_MIN_X + 4 ? bln->x - 4 : bln->x + 4), bln->y, 0);
    set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    step_n(w, 4);
    C(inst->npcs[blob_slot].style == ATTACK_STYLE_RANGED); /* Scanned Protect Magic -> chose Ranged */
    kill_slot_with_tbow(w, 0, blob_slot, 80);
    C(count_mobs(w, 0, TZ_MOB_INF_BLOB_MELEE) == 1);
    C(count_mobs(w, 0, TZ_MOB_INF_BLOB_RANGE) == 1);
    C(count_mobs(w, 0, TZ_MOB_INF_BLOB_MAGE) == 1);

    /* Wave 9: Jal-ImKot (Meleer) digs when stuck/far */
    world_tzhaar_start_wave(w, 0, 9);
    int mel_slot = find_mob_slot(w, 0, TZ_MOB_INF_MELEER);
    C(mel_slot >= 0);
    w->npcs[inst->npcs[mel_slot].world_idx].x = TZ_INF_MIN_X;
    w->npcs[inst->npcs[mel_slot].world_idx].y = TZ_INF_MIN_Y;
    w->tzhaar->inst[0].npcs[mel_slot].frozen_until = w->tick + 100;
    w->tzhaar->inst[0].npcs[mel_slot].no_los_ticks = 49;
    world_agent_place(w, 0, TZ_INF_MAX_X - 3, TZ_INF_MAX_Y - 3, 0);
    step_n(w, 8);
    C(encounter_rect_distance(w->npcs[inst->npcs[mel_slot].world_idx].x, w->npcs[inst->npcs[mel_slot].world_idx].y, 4,
                              w->agents[0].p.x, w->agents[0].p.y, 1) <= 2);

    /* Wave 36: Jal-Zek (Mager) revives dead Bat at 50% HP */
    world_tzhaar_start_wave(w, 0, 36);
    C(count_mobs(w, 0, TZ_MOB_INF_MAGER) == 1 && count_mobs(w, 0, TZ_MOB_INF_BAT) == 1);
    int b36 = find_mob_slot(w, 0, TZ_MOB_INF_BAT);
    kill_slot_with_tbow(w, 0, b36, 80);
    C(inst->dead_mob_n == 1 && count_mobs(w, 0, TZ_MOB_INF_BAT) == 0);
    int revived = 0;
    for (int t = 0; t < 200; t++) {
        restore_hp_prayer_energy(w, 0);
        set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
        step(w);
        if (count_mobs(w, 0, TZ_MOB_INF_BAT) > 0) {
            revived = 1;
            break;
        }
    }
    C(revived);
    int rbat = find_mob_slot(w, 0, TZ_MOB_INF_BAT);
    C(rbat >= 0 && inst->npcs[rbat].resurrected == 1 && w->combat.npc[inst->npcs[rbat].world_idx].hp <= 13);

    /* Wave 67: Single JalTok-Jad -> 5 healers at <=50% HP -> kill -> Wave 68 Triple Jads */
    world_tzhaar_start_wave(w, 0, 67);
    int j67 = find_mob_slot(w, 0, TZ_MOB_INF_JAD);
    C(j67 >= 0 && w->combat.npc[inst->npcs[j67].world_idx].hp == 350);
    w->combat.npc[inst->npcs[j67].world_idx].hp = 176;
    for (int t = 0; t < 60 && count_mobs(w, 0, TZ_MOB_INF_HEALER_JAD) == 0; t++) {
        pray_for_jads(w, 0);
        restore_hp_prayer_energy(w, 0);
        attack_slot(w, 0, j67);
        step(w);
    }
    C(count_mobs(w, 0, TZ_MOB_INF_HEALER_JAD) == 5);
    /* Tag all healers first, then kill healers & finish Jad -> advances to Wave 68 Triple Jads */
    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_INF_HEALER_JAD)
            w->tzhaar->inst[0].npcs[s].aggro_slot = TZ_NO_SLOT, w->tzhaar->inst[0].npcs[s].heal_timer = 0;
    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_INF_HEALER_JAD) {
            w->combat.npc[inst->npcs[s].world_idx].hp = 1;
            kill_slot_with_tbow(w, 0, s, 40);
        }
    w->combat.npc[inst->npcs[j67].world_idx].hp = 5;
    kill_slot_with_tbow(w, 0, j67, 60);
    step_n(w, TZ_INF_WAVE_DELAY + 2);

    /* Wave 68: Triple JalTok-Jads (3 Jads, speed 9) */
    C(inst->wave == 68 && count_mobs(w, 0, TZ_MOB_INF_JAD) == 3);
    for (int s = 0; s < TZ_MAX_NPCS; s++) {
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_INF_JAD) {
            C(inst->npcs[s].speed == 9);
            w->combat.npc[inst->npcs[s].world_idx].hp = 1;
            kill_slot_with_tbow(w, 0, s, 200);
        }
    }
    step_n(w, TZ_INF_WAVE_DELAY + 2);

    /* Wave 69: TzKal-Zuk */
    C(inst->wave == 69);
    int zuk_slot = find_mob_slot(w, 0, TZ_MOB_INF_ZUK);
    C(zuk_slot >= 0 && inst->shield_slot != TZ_NO_SLOT);
    C(w->combat.npc[inst->npcs[zuk_slot].world_idx].hp == 1200);
    C(w->combat.npc[inst->npcs[inst->shield_slot].world_idx].hp == 600);

    /* Shield moves & safespot protects player from Zuk attack */
    int sh_x0 = w->npcs[inst->npcs[inst->shield_slot].world_idx].x;
    step_n(w, 5);
    int sh_x1 = w->npcs[inst->npcs[inst->shield_slot].world_idx].x;
    C(sh_x1 != sh_x0);

    /* Stand behind shield while Zuk fires -> 0 damage */
    restore_hp_prayer_energy(w, 0);
    w->tzhaar->inst[0].npcs[zuk_slot].stun_timer = 0;
    w->tzhaar->inst[0].npcs[zuk_slot].attack_timer = 1;
    world_agent_place(w, 0, (uint32_t)(w->npcs[inst->npcs[inst->shield_slot].world_idx].x + 2), TZ_INF_ZUK_PLAYER_Y, 0);
    step_n(w, 8);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);

    /* Stand outside shield -> Zuk hits unshielded player (typeless up to 251) */
    int hit_unshielded = 0;
    for (int tries = 0; tries < 5 && !hit_unshielded; tries++) {
        restore_hp_prayer_energy(w, 0);
        set_prayer_mask(w, 0, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
        world_agent_place(w, 0, TZ_INF_MIN_X, TZ_INF_MIN_Y, 0);
        w->tzhaar->inst[0].npcs[zuk_slot].attack_timer = 1;
        step_n(w, 8);
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99 || inst->mode == TZ_MODE_NONE) hit_unshielded = 1;
    }
    C(hit_unshielded);
    if (w->agents[0].c.life != WORLD_LIFE_ALIVE) step_n(w, 10);
    if (inst->mode == TZ_MODE_NONE) {
        /* If Zuk 1-shot player (>99 dmg), re-enter & jump back to Wave 69! */
        run_loc(w, 0, inf_ent, 1);
        world_tzhaar_start_wave(w, 0, 69);
        zuk_slot = find_mob_slot(w, 0, TZ_MOB_INF_ZUK);
    }
    world_agent_place(w, 0, TZ_INF_ZUK_PLAYER_X, TZ_INF_ZUK_PLAYER_Y, 0);
    restore_hp_prayer_energy(w, 0);

    /* Ranger + Mage set spawns when set_timer hits 0 */
    w->tzhaar->inst[0].set_timer = 2;
    w->tzhaar->inst[0].npcs[zuk_slot].attack_timer = 50;
    step_n(w, 3);
    C(count_mobs(w, 0, TZ_MOB_INF_MAGER) == 1 && count_mobs(w, 0, TZ_MOB_INF_RANGER) == 1);

    /* <600 HP pauses set timer; <480 HP spawns Jad + adds +175 set timer */
    w->combat.npc[inst->npcs[zuk_slot].world_idx].hp = 590;
    step(w);
    C(inst->has_paused == 1 && inst->timer_paused == 1);
    uint16_t st_before = inst->set_timer;
    w->combat.npc[inst->npcs[zuk_slot].world_idx].hp = 470;
    step(w);
    C(inst->jad_spawned == 1 && inst->timer_paused == 0);
    C(inst->set_timer >= st_before + 170);
    C(count_mobs(w, 0, TZ_MOB_INF_JAD) == 1);

    /* <240 HP enrages Zuk (speed 7) and spawns 4 Jal-MejJak healers */
    w->combat.npc[inst->npcs[zuk_slot].world_idx].hp = 230;
    step(w);
    C(inst->enraged == 1 && inst->npcs[zuk_slot].speed == 7);
    C(inst->healers_spawned == 1 && count_mobs(w, 0, TZ_MOB_INF_HEALER_ZUK) == 4);

    /* Tag healers -> they stop healing Zuk and throw 3-tick sparks */
    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_INF_HEALER_ZUK) {
            w->tzhaar->inst[0].npcs[s].aggro_slot = TZ_NO_SLOT;
            w->tzhaar->inst[0].npcs[s].heal_timer = 0;
            w->tzhaar->inst[0].npcs[s].stun_timer = 0;
            w->tzhaar->inst[0].npcs[s].attack_timer = 1;
        }
    /* Keep player behind shield & healthy so healer spark queue fires cleanly */
    if (inst->shield_slot != TZ_NO_SLOT && inst->npcs[inst->shield_slot].active)
        world_agent_place(w, 0, (uint32_t)(w->npcs[inst->npcs[inst->shield_slot].world_idx].x + 2), TZ_INF_ZUK_PLAYER_Y, 0);
    restore_hp_prayer_energy(w, 0);
    step(w);
    int sparks_queued = 0;
    for (int i = 0; i < TZ_MAX_SPARKS; i++)
        if (inst->sparks[i].active) sparks_queued++;
    C(sparks_queued >= 3);

    /* Clear Wave 69 adds and finish Zuk behind shield -> Infernal Cape + 16,440 Tokkul */
    for (int s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind != TZ_MOB_INF_ZUK && inst->npcs[s].kind != TZ_MOB_INF_SHIELD)
            tz_despawn_slot(w, 0, (uint8_t)s);
    memset(w->tzhaar->inst[0].sparks, 0, sizeof(w->tzhaar->inst[0].sparks));
    memset(w->tzhaar->inst[0].jad_hits, 0, sizeof(w->tzhaar->inst[0].jad_hits));
    w->combat.npc[inst->npcs[zuk_slot].world_idx].hp = 1;
    equip_tbow(w, 0);
    for (int t = 0; t < 200 && inst->mode == TZ_MODE_INFERNO; t++) {
        if (inst->shield_slot != TZ_NO_SLOT && inst->npcs[inst->shield_slot].active) {
            int sx = w->npcs[inst->npcs[inst->shield_slot].world_idx].x + 2;
            world_agent_place(w, 0, (uint32_t)sx, TZ_INF_ZUK_PLAYER_Y, 0);
        }
        restore_hp_prayer_energy(w, 0);
        attack_slot(w, 0, zuk_slot);
        step(w);
    }
    C(inst->mode == TZ_MODE_NONE);
    C(inst->inf_clears == 1);
    C(w->agents[0].p.x == TZ_INF_OUT_X && w->agents[0].p.y == TZ_INF_OUT_Y);
    C(w_inv_count(w, 0, TZ_OBJ_INFERNAL_CAPE) == 1);
    C(w_inv_count(w, 0, TZ_OBJ_TOKKUL) >= TZ_INF_TOKKUL_WIN);
    C(count_mobs(w, 0, -1) == 0);

    /* Re-entry stays unlocked forever without sacrificing another Fire Cape, safe death awards proportional Tokkul */
    uint32_t tok_before = w_inv_count(w, 0, TZ_OBJ_TOKKUL);
    run_loc(w, 0, inf_ent, 1);
    C(inst->mode == TZ_MODE_INFERNO && inst->wave == 1);
    world_tzhaar_start_wave(w, 0, 35);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 1;
    world_npc_hit_in(&w->agents[0], inst->npcs[find_mob_slot(w, 0, TZ_MOB_INF_MAGER)].world_idx, w->tick + 1, 1, ATTACK_STYLE_NONE, 0);
    step_n(w, 8);
    C(inst->mode == TZ_MODE_NONE && w->agents[0].c.life == WORLD_LIFE_ALIVE);
    C(w->agents[0].p.x == TZ_INF_OUT_X && w->agents[0].p.y == TZ_INF_OUT_Y);
    C(w_inv_count(w, 0, TZ_OBJ_TOKKUL) == tok_before + 34u * TZ_INF_TOKKUL_PARTIAL_MAX / 68u);

    /* Early exit via real loc 30283 */
    run_loc(w, 0, inf_ent, 1);
    C(inst->mode == TZ_MODE_INFERNO);
    WorldLoc inf_ex = find_loc(w, TZ_LOC_INF_EXIT, 2265, 5320, 2278, 5332);
    C(inf_ex.src != WORLD_NONE32);
    run_loc(w, 0, inf_ex, 1);
    C(inst->mode == TZ_MODE_NONE && w->agents[0].p.x == TZ_INF_OUT_X && w->agents[0].p.y == TZ_INF_OUT_Y);

    world_destroy(w);
}

static uint64_t run_multi_agent_scenario(uint64_t seed) {
    World* w = world_create(S, seed, 3);
    for (uint32_t a = 0; a < 3; a++) max_agent(w, a);

    /* Agent 0: Fight Cave Wave 63; Agent 1: Fight Cave Wave 3; Agent 2: Inferno Wave 69 */
    world_tzhaar_enter_fight_cave(w, 0);
    world_tzhaar_start_wave(w, 0, 63);
    world_tzhaar_enter_fight_cave(w, 1);
    world_tzhaar_start_wave(w, 1, 3);
    w->tzhaar->inst[2].inferno_unlocked = 1;
    world_tzhaar_enter_inferno(w, 2);
    world_tzhaar_start_wave(w, 2, 69);

    C(w->tzhaar->active_n == 3);
    int j0 = find_mob_slot(w, 0, TZ_MOB_FC_JAD);
    int k1 = find_mob_slot(w, 1, TZ_MOB_FC_KEK);
    int z2 = find_mob_slot(w, 2, TZ_MOB_INF_ZUK);
    C(j0 >= 0 && k1 >= 0 && z2 >= 0);

    /* Strict solo instance isolation: Agent 0 cannot attack Agent 1's Tz-Kek or Agent 2's Zuk */
    C(world_npc_attackable(w, 0, w->tzhaar->inst[0].npcs[j0].world_idx) == 1);
    C(world_npc_attackable(w, 0, w->tzhaar->inst[1].npcs[k1].world_idx) == 0);
    C(world_npc_attackable(w, 0, w->tzhaar->inst[2].npcs[z2].world_idx) == 0);
    C(world_npc_attackable(w, 1, w->tzhaar->inst[0].npcs[j0].world_idx) == 0);

    /* Agent 0 kills Jad -> Fire Cape, while Agent 1 (praying Melee) & Agent 2 (behind shield) keep running independently */
    set_prayer_mask(w, 1, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    w->combat.npc[w->tzhaar->inst[0].npcs[j0].world_idx].hp = 1;
    equip_tbow(w, 0);
    for (int t = 0; t < 60 && w->tzhaar->inst[0].mode == TZ_MODE_FIGHT_CAVE; t++) {
        const WorldNpc* jn = &w->npcs[w->tzhaar->inst[0].npcs[j0].world_idx];
        if (encounter_rect_distance(w->agents[0].p.x, w->agents[0].p.y, 1, jn->x, jn->y, jn->size) > 9)
            world_agent_place(w, 0, (uint32_t)(jn->x - 4), jn->y, 0);
        uint8_t sh2 = w->tzhaar->inst[2].shield_slot;
        if (sh2 != TZ_NO_SLOT && w->tzhaar->inst[2].npcs[sh2].active)
            world_agent_place(w, 2, (uint32_t)(w->npcs[w->tzhaar->inst[2].npcs[sh2].world_idx].x + 2), TZ_INF_ZUK_PLAYER_Y, 0);
        pray_for_jads(w, 0);
        restore_hp_prayer_energy(w, 0);
        restore_hp_prayer_energy(w, 1);
        restore_hp_prayer_energy(w, 2);
        attack_slot(w, 0, j0);
        step(w);
    }
    C(w->tzhaar->inst[0].mode == TZ_MODE_NONE && w_inv_count(w, 0, TZ_OBJ_FIRE_CAPE) == 1);
    C(w->tzhaar->inst[1].mode == TZ_MODE_FIGHT_CAVE && w->tzhaar->inst[2].mode == TZ_MODE_INFERNO);
    C(w->tzhaar->active_n == 2);

    /* Agent 2 kills Zuk behind moving shield -> Infernal Cape */
    w->tzhaar->inst[2].has_paused = 1;
    w->tzhaar->inst[2].jad_spawned = 1;
    w->tzhaar->inst[2].healers_spawned = 1;
    w->combat.npc[w->tzhaar->inst[2].npcs[z2].world_idx].hp = 1;
    equip_tbow(w, 2);
    for (int t = 0; t < 200 && w->tzhaar->inst[2].mode == TZ_MODE_INFERNO; t++) {
        uint8_t sh = w->tzhaar->inst[2].shield_slot;
        if (sh != TZ_NO_SLOT && w->tzhaar->inst[2].npcs[sh].active)
            world_agent_place(w, 2, (uint32_t)(w->npcs[w->tzhaar->inst[2].npcs[sh].world_idx].x + 2), TZ_INF_ZUK_PLAYER_Y, 0);
        pray_for_jads(w, 2);
        restore_hp_prayer_energy(w, 1);
        restore_hp_prayer_energy(w, 2);
        attack_slot(w, 2, z2);
        step(w);
    }
    C(w->tzhaar->inst[2].mode == TZ_MODE_NONE && w_inv_count(w, 2, TZ_OBJ_INFERNAL_CAPE) == 1);
    C(w->tzhaar->active_n == 1);

    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_multi_agent_and_determinism(void) {
    printf("multi-agent isolation & bit-determinism\n");
    uint64_t h1 = run_multi_agent_scenario(777);
    uint64_t h2 = run_multi_agent_scenario(777);
    C(h1 == h2);
}

int main(void) {
    boss_fixture_open();

    test_invariants();
    test_fight_cave_full();
    test_inferno_gate_and_full();
    test_multi_agent_and_determinism();

    boss_fixture_close();
    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
