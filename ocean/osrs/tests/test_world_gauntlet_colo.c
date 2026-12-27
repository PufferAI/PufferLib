/* Headless E2E verification for Fortis Colosseum (12 waves -> Sol Heredit -> Dizana's Quiver)
   and The Gauntlet / Corrupted Gauntlet (timed prep + crafting + Crystalline/Corrupted Hunllef ->
   Enhanced crystal weapon seed / Crystal armour seed) in world_boss_gauntlet_colo.h. */
#include "ocean/osrs/tests/world_boss_fixture.h"

static void set_max_stats(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) {
        a->p.base[s] = 99;
        a->p.current[s] = 99;
    }
    a->p.run_energy = OSRS_RUN_ENERGY_FULL;
}

static void equip_item(World* w, uint32_t agent, uint16_t obj) {
    WorldAgent* a = &w->agents[agent];
    const OsrsObjEquip* eq = osrs_obj_equip(obj);
    uint8_t wp = eq->wearpos[0];
    C(wp < OSRS_WORN_SLOTS);
    a->worn.obj[wp] = obj;
    a->worn.count[wp] = 1;
    if (eq->wearpos[1] == OSRS_WEARPOS_LEFT_HAND) {
        a->worn.obj[OSRS_WEARPOS_LEFT_HAND] = OSRS_OBJ_NONE;
        a->worn.count[OSRS_WEARPOS_LEFT_HAND] = 0;
    }
}

static void clear_gear_and_inv(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a->inv.obj[i] = OSRS_OBJ_NONE, a->inv.count[i] = 0;
    for (int i = 0; i < OSRS_WORN_SLOTS; i++) a->worn.obj[i] = OSRS_OBJ_NONE, a->worn.count[i] = 0;
}

static int find_loc_near(uint32_t cache_id, int cx, int cy, uint8_t plane, int radius,
                         uint32_t* out_tile, uint16_t* out_def, uint8_t* out_sa) {
    int best = 1 << 30;
    for (int x = cx - radius; x <= cx + radius; x++) {
        for (int y = cy - radius; y <= cy + radius; y++) {
            if (x < 0 || y < 0) continue;
            uint32_t z = osrs_world_zone(S, (uint32_t)x, (uint32_t)y, plane);
            if (z == 0) continue;
            uint32_t b = S->zone_loc_begin[z], e = S->zone_loc_begin[z + 1];
            for (uint32_t i = b; i < e; i++) {
                const OsrsWorldLoc* l = &S->locs[i];
                int lx = (x & ~7) + (l->tile >> 3), ly = (y & ~7) + (l->tile & 7);
                if (lx != x || ly != y) continue;
                if (S->loc_def_cache_id[l->def] != cache_id) continue;
                int d = abs(lx - cx) + abs(ly - cy);
                if (d < best) {
                    best = d;
                    *out_tile = osrs_world_pack_tile((uint32_t)lx, (uint32_t)ly, plane);
                    *out_def = l->def;
                    *out_sa = l->shape_angle;
                }
            }
        }
    }
    return best < (1 << 30);
}

static void click_loc_by_cid(World* w, uint32_t agent, uint32_t cid, int cx, int cy, uint8_t plane, int radius, uint8_t op) {
    uint32_t tile = 0;
    uint16_t def = 0;
    uint8_t sa = 0;
    C(find_loc_near(cid, cx, cy, plane, radius, &tile, &def, &sa));
    IN[agent].click = WORLD_CLICK_LOC;
    IN[agent].tile = tile;
    IN[agent].type = def;
    IN[agent].shape_angle = sa;
    IN[agent].op = op;
    step(w);
}

static void click_modal(World* w, uint32_t agent, uint8_t op) {
    IN[agent].modal_op = op;
    step(w);
}

static void click_npc(World* w, uint32_t agent, uint32_t npc_idx, uint8_t op) {
    IN[agent].click = WORLD_CLICK_NPC;
    IN[agent].handle = npc_idx;
    IN[agent].op = op;
    step(w);
}

static uint8_t find_inv_slot(const WorldAgent* a, uint16_t obj) {
    for (uint8_t s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (a->inv.obj[s] == obj) return s;
    return 0xFFu;
}

static void use_inv_on_inv(World* w, uint32_t agent, uint16_t a_obj, uint16_t b_obj) {
    uint8_t sa = find_inv_slot(&w->agents[agent], a_obj);
    uint8_t sb = find_inv_slot(&w->agents[agent], b_obj);
    C(sa != 0xFFu && sb != 0xFFu);
    IN[agent].inv_op = WORLD_INV_USE;
    IN[agent].inv_slot = sa;
    IN[agent].inv_target = sb;
    step(w);
}

static void inv_op_obj(World* w, uint32_t agent, uint16_t obj, uint8_t iop) {
    uint8_t s = find_inv_slot(&w->agents[agent], obj);
    C(s != 0xFFu);
    IN[agent].inv_op = WORLD_INV_OP;
    IN[agent].inv_slot = s;
    IN[agent].inv_iop = iop;
    step(w);
}

static int find_gc_npc_by_kind(const World* w, uint32_t agent, uint8_t kind) {
    const WorldGcInst* inst = world_gc_inst(w, agent);
    if (!inst) return -1;
    for (int s = 0; s < GC_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind == kind) return s;
    return -1;
}

static int count_gc_npcs(const World* w, uint32_t agent, int combat_only) {
    const WorldGcInst* inst = world_gc_inst(w, agent);
    if (!inst) return 0;
    int n = 0;
    for (int s = 0; s < GC_MAX_NPCS; s++) {
        if (!inst->npcs[s].active) continue;
        if (combat_only && (!inst->npcs[s].attackable || inst->npcs[s].kind == GC_MOB_TOTEM || inst->npcs[s].kind == GC_MOB_BEES)) continue;
        n++;
    }
    return n;
}

static void kill_all_colo_wave_mobs(World* w, uint32_t agent) {
    WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
    for (int s = 0; s < GC_MAX_NPCS; s++) {
        if (!inst->npcs[s].active) continue;
        uint8_t k = inst->npcs[s].kind;
        if (k == GC_MOB_TOTEM || k == GC_MOB_BEES) continue;
        WorldHitOut h = {.damage = (int16_t)w->combat.npc[inst->npcs[s].world_idx].hp};
        world_gc_land_hit(w, agent, inst->npcs[s].world_idx, &h);
        if (inst->modal_kind != GC_MODAL_NONE) break;
    }
}

/* ---- 1. Invariants & world-ld4.bin placement checks ---- */

static void test_invariants(void) {
    printf("invariants & world-ld4.bin placements\n");
    C(sizeof(WorldAgent) == 1088);
    C(sizeof(WorldPlayer) == 232);
    C(WORLD_SCRIPT_GAUNTLET_COLO == 0x4F4u);

    World* w = world_create(S, 100, 1);
    C(w->gauntlet_colo == NULL);
    step_n(w, 5);
    C(w->gauntlet_colo == NULL);

    /* Verify Fortis Colosseum & Gauntlet static placements exist in world-ld4.bin */
    uint32_t tile = 0; uint16_t def = 0; uint8_t sa = 0;
    C(find_loc_near(GC_LOC_COLO_OUTSIDE, 1796, 3106, 0, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_COLO_LOBBY_EXIT, 1796, 9506, 0, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_COLO_ENTER, 1810, 9506, 0, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_GAUNTLET_ENTER, 3032, 6128, 1, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_GAUNTLET_CHEST, 3027, 6123, 1, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_G_BOWL, 1907, 5676, 1, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_G_RANGE, 1915, 5666, 1, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_G_PUMP, 1917, 5668, 1, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_G_BARRIER, 1911, 5681, 1, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_CG_BOWL, 1971, 5676, 1, 4, &tile, &def, &sa));
    C(find_loc_near(GC_LOC_CG_BARRIER, 1975, 5681, 1, 4, &tile, &def, &sa));

    /* Verify all 4 Colosseum 3x3 pillars block LoS in world-ld4.bin */
    for (int p = 0; p < 4; p++) {
        uint32_t f = osrs_world_flags(S, (uint32_t)GC_COLO_PILLAR_XY[p][0], (uint32_t)GC_COLO_PILLAR_XY[p][1], 0);
        C((f & OSRS_WORLD_LOC_PROJ_BLOCKER) != 0);
    }

    world_destroy(w);
}

/* ---- 2. Fortis Colosseum full E2E: lobby, waves, modifiers, claim-or-risk, Sol Heredit -> Dizana's Quiver ---- */

static void test_colosseum_full(void) {
    printf("fortis colosseum: lobby, 12 waves, modifiers, chest claim-or-risk & sol heredit\n");
    World* w = world_create(S, 2026, 1);
    set_max_stats(w, 0);
    equip_item(w, 0, 22325); /* Scythe of vitur */
    equip_item(w, 0, 26382); /* Torva full helm */
    equip_item(w, 0, 26384); /* Torva platebody */
    equip_item(w, 0, 26386); /* Torva platelegs */
    equip_item(w, 0, 22981); /* Ferocious gloves */
    equip_item(w, 0, 13239); /* Primordial boots */
    equip_item(w, 0, 21295); /* Infernal cape */

    /* Lobby enter & exit via real locs */
    world_agent_place(w, 0, 1795, 3106, 0);
    click_loc_by_cid(w, 0, GC_LOC_COLO_OUTSIDE, 1796, 3106, 0, 4, 1);
    step_n(w, 4);
    C(w->agents[0].p.x == GC_COLO_LOBBY_IN_X && w->agents[0].p.y == GC_COLO_LOBBY_IN_Y);

    click_loc_by_cid(w, 0, GC_LOC_COLO_LOBBY_EXIT, 1796, 9506, 0, 4, 1);
    step_n(w, 4);
    C(w->agents[0].p.x == GC_COLO_OUT_X && w->agents[0].p.y == GC_COLO_OUT_Y);

    /* Re-enter lobby -> enter Colosseum via lift 50751 */
    click_loc_by_cid(w, 0, GC_LOC_COLO_OUTSIDE, 1796, 3106, 0, 4, 1);
    step_n(w, 4);
    world_agent_place(w, 0, 1809, 9506, 0);
    click_loc_by_cid(w, 0, GC_LOC_COLO_ENTER, 1810, 9506, 0, 4, 1);
    step_n(w, 4);
    C(w->gauntlet_colo != NULL);
    WorldGcInst* inst = &w->gauntlet_colo->inst[0];
    C(inst->mode == GC_MODE_COLO);
    C(inst->modal_kind == GC_MODAL_COLO_DRAFT);
    C(w->agents[0].p.x == GC_COLO_START_X && w->agents[0].p.y == GC_COLO_START_Y);

    /* First draft MUST offer Relentless, Blasphemy, Frailty in some order */
    uint32_t offered_mask = (1u << (uint8_t)inst->draft_opt[0]) | (1u << (uint8_t)inst->draft_opt[1]) | (1u << (uint8_t)inst->draft_opt[2]);
    C(offered_mask == ((1u << GC_MOD_RELENTLESS) | (1u << GC_MOD_BLASPHEMY) | (1u << GC_MOD_FRAILTY)));

    /* Pick Frailty -> verify HP clamped to 90 (99 - floor(99*10/100)) */
    uint8_t frail_opt = inst->draft_opt[0] == GC_MOD_FRAILTY ? 1 : inst->draft_opt[1] == GC_MOD_FRAILTY ? 2 : 3;
    click_modal(w, 0, frail_opt);
    C(gc_mod_tier(inst, GC_MOD_FRAILTY) == 1);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 90);

    /* Wait 5t wave delay -> Wave 1 spawns (Berserker, Archer, Seer, Shaman) */
    step_n(w, 6);
    C(inst->wave == 1);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_BERSERKER) >= 0);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_ARCHER) >= 0);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_SEER) >= 0);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_SHAMAN) >= 0);

    /* Verify Fremennik Warband counter-style max-hit mechanic */
    int bz = find_gc_npc_by_kind(w, 0, GC_MOB_BERSERKER);
    int ar = find_gc_npc_by_kind(w, 0, GC_MOB_ARCHER);
    int se = find_gc_npc_by_kind(w, 0, GC_MOB_SEER);
    C(world_gc_modify_hit(w, 0, inst->npcs[bz].world_idx, ATTACK_STYLE_MAGIC, 3, 42) == 42);
    C(world_gc_modify_hit(w, 0, inst->npcs[ar].world_idx, ATTACK_STYLE_MELEE, 5, 50) == 50);
    C(world_gc_modify_hit(w, 0, inst->npcs[se].world_idx, ATTACK_STYLE_RANGED, 2, 48) == 48);

    /* Verify Wave 1 reinforcement (Jaguar Warrior) spawns at tick 66 */
    for (int t = 0; t < 67; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 90;
        step(w);
    }
    C(inst->reinf_spawned == 1);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_JAGUAR) >= 0);

    /* Clear Wave 1 -> escalating chest populated, Wave 2 draft opens */
    kill_all_colo_wave_mobs(w, 0);
    C(inst->modal_kind == GC_MODAL_COLO_DRAFT);
    C(inst->chest_n >= 2);

    /* Test Early Claim (modal_op = 4) -> takes Sunfire splinters and exits safely to lobby */
    click_modal(w, 0, 4);
    C(inst->mode == GC_MODE_NONE);
    C(w->agents[0].p.x == GC_COLO_LOBBY_EXIT_X && w->agents[0].p.y == GC_COLO_LOBBY_EXIT_Y);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_SUNFIRE_SPLINTERS) > 0);
    clear_gear_and_inv(w, 0);
    equip_item(w, 0, 22325);
    equip_item(w, 0, 26384);
    equip_item(w, 0, 26386);
    equip_item(w, 0, 22981);
    equip_item(w, 0, 13239);
    equip_item(w, 0, 21295);

    /* Test Death forfeits unclaimed chest & dangerous respawn with gravestone at lobby */
    world_gc_enter_colosseum(w, 0);
    click_modal(w, 0, 1);
    step_n(w, 6);
    kill_all_colo_wave_mobs(w, 0);
    C(inst->chest_n >= 2);
    click_modal(w, 0, 1);
    step_n(w, 6);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 0;
    step_n(w, 8);
    C(inst->mode == GC_MODE_NONE);
    C(inst->chest_n == 0);
    C(w->combat.has_grave && w->combat.graves[0].n > 0);
    C(osrs_world_tile_x(w->combat.graves[0].tile) == GC_COLO_LOBBY_EXIT_X &&
      osrs_world_tile_y(w->combat.graves[0].tile) == GC_COLO_LOBBY_EXIT_Y);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_SUNFIRE_SPLINTERS) == 0);

    /* Test specific Handicap Modifiers: Myopia, Blasphemy, Doom, Mantimayhem, Volatility, Bees, Totemic, Solarflare */
    world_gc_enter_colosseum(w, 0);
    inst->mod_mask |= (1u << GC_MOD_MYOPIA) | (1u << GC_MOD_BLASPHEMY) | (1u << GC_MOD_DOOM) |
                      (1u << GC_MOD_MANTIMAYHEM) | (1u << GC_MOD_VOLATILITY) | (1u << GC_MOD_BEES) |
                      (1u << GC_MOD_TOTEMIC) | (1u << GC_MOD_SOLARFLARE) | (1u << GC_MOD_REENTRY);
    inst->mod_tier[GC_MOD_MYOPIA] = 2;      /* -4 range */
    inst->mod_tier[GC_MOD_BLASPHEMY] = 2;   /* 40% prayer drain */
    inst->mod_tier[GC_MOD_DOOM] = 3;        /* 5 stacks lethal */
    inst->mod_tier[GC_MOD_MANTIMAYHEM] = 2; /* Melee orb + Venom */
    inst->mod_tier[GC_MOD_VOLATILITY] = 2;  /* 5x5 blast + molten pool */
    inst->mod_tier[GC_MOD_BEES] = 1;
    inst->mod_tier[GC_MOD_TOTEMIC] = 1;
    inst->mod_tier[GC_MOD_SOLARFLARE] = 2;
    inst->mod_tier[GC_MOD_REENTRY] = 1;

    C(world_gc_attack_range(w, 0, 10) == 6);
    C(world_gc_attack_range(w, 0, 3) == 1);

    /* Spawn Wave 4 (includes Manticore) under all those modifiers */
    w_close_modal(w, 0);
    inst->modal_kind = GC_MODAL_NONE;
    gc_colo_spawn_wave(w, 0, inst, 4);
    int mant = find_gc_npc_by_kind(w, 0, GC_MOB_MANTICORE);
    C(mant >= 0);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_BEES) >= 0);
    /* Totemic spawns on <= 50% HP */
    WorldHitOut h_tot = {.damage = (uint16_t)(inst->npcs[mant].max_hp / 2 + 1)};
    world_gc_land_hit(w, 0, inst->npcs[mant].world_idx, &h_tot);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_TOTEM) >= 0);

    /* Verify Blasphemy + Doom stacks */
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    inst->doom_stacks = 0;
    gc_colo_deal_typeless(w, 0, inst, 20);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] == 91); /* 40% of 20 = 8 drained */
    C(inst->doom_stacks == 1);
    for (int k = 0; k < 4; k++) gc_colo_deal_typeless(w, 0, inst, 1);
    C(inst->doom_stacks == 5);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 0); /* Doom T3 lethal at 5 */
    step_n(w, 8);
    C(inst->mode == GC_MODE_NONE);

    /* ---- Full 12-Wave Run -> Sol Heredit -> Dizana's Quiver ---- */
    world_gc_enter_colosseum(w, 0);
    for (int wv = 1; wv <= 11; wv++) {
        C(inst->modal_kind == GC_MODAL_COLO_DRAFT);
        click_modal(w, 0, 1);
        step_n(w, 6);
        C(inst->wave == wv);
        C(count_gc_npcs(w, 0, 1) >= 4);
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        kill_all_colo_wave_mobs(w, 0);
    }
    /* Now drafting for Wave 12 (Sol Heredit) */
    C(inst->modal_kind == GC_MODAL_COLO_DRAFT);
    click_modal(w, 0, 1);
    step_n(w, 12); /* 11t boss spawn delay */
    C(inst->wave == 12);
    C(inst->sol.active == 1);
    C(inst->sol.boss_slot != GC_NO_SLOT);
    WorldGcNpc* soln = &inst->npcs[inst->sol.boss_slot];
    C(soln->kind == GC_MOB_SOL && soln->max_hp == 1500 && soln->size == 5);
    C(w->agents[0].p.x == GC_COLO_BOSS_PLAYER_X && w->agents[0].p.y == GC_COLO_BOSS_PLAYER_Y);

    /* Verify Sol Spear/Shield geometry */
    WorldGcSol tmp_sol = {0};
    tmp_sol.aoe_kind = GC_SOL_AOE_SHIELD1;
    tmp_sol.aoe_x = GC_COLO_SOL_X;
    tmp_sol.aoe_y = GC_COLO_SOL_Y;
    C(gc_sol_aoe_hazard(&tmp_sol, GC_COLO_SOL_X + 2 + 4, GC_COLO_SOL_Y + 2) == 0); /* cheb ring 4 safe */
    C(gc_sol_aoe_hazard(&tmp_sol, GC_COLO_SOL_X + 2 + 3, GC_COLO_SOL_Y + 2) == 1); /* ring 3 hazard */
    tmp_sol.aoe_kind = GC_SOL_AOE_SPEAR1;
    tmp_sol.aoe_dx = 0;
    tmp_sol.aoe_dy = -1;
    C(gc_sol_aoe_hazard(&tmp_sol, GC_COLO_SOL_X + 2, GC_COLO_SOL_Y + 2 - 4) == 0); /* center line safe on Spear 1 */
    C(gc_sol_aoe_hazard(&tmp_sol, GC_COLO_SOL_X + 2 + 1, GC_COLO_SOL_Y + 2 - 4) == 1); /* lateral +/-1 hazard */

    /* Verify Sol Phase transitions (P0 -> P1..P4 Golden Beam Crystals -> P5 Enrage) */
    w->combat.npc[soln->world_idx].hp = 1200; /* P1 */
    step(w);
    C(inst->sol.phase == 1 && inst->sol.crystal_count == 1);

    /* Verify empty slot does NOT auto-parry Grapple */
    inst->sol.grapple_active = 1;
    inst->sol.grapple_slot = 0; /* TORSO */
    inst->sol.grapple_had_item = 0;
    inst->sol.grapple_timer = 1;
    w->agents[0].worn.obj[OSRS_WEARPOS_TORSO] = OSRS_OBJ_NONE;
    step(w);
    C(inst->sol.grapple_active == 0 && inst->sol.grapple_outcome != 2 && inst->sol.next_max_hit == 0);

    /* Verify Grapple Perfect Parry -> guaranteed max hit */
    inst->sol.grapple_active = 1;
    inst->sol.grapple_slot = 0; /* TORSO */
    inst->sol.grapple_had_item = 1;
    inst->sol.grapple_timer = 1;
    w->agents[0].worn.obj[OSRS_WEARPOS_TORSO] = OSRS_OBJ_NONE;
    step(w);
    C(inst->sol.grapple_active == 0 && inst->sol.grapple_outcome == 2 && inst->sol.next_max_hit == 1);
    C(world_gc_modify_hit(w, 0, soln->world_idx, ATTACK_STYLE_MELEE, 1, 58) == 58);
    C(inst->sol.next_max_hit == 0);

    /* Drop Sol to Enrage (<= 150 HP) -> Phase 5 + 4 crystals + laser_cd == 12 */
    w->combat.npc[soln->world_idx].hp = 100;
    step(w);
    C(inst->sol.phase == 5 && inst->sol.crystal_count == 4 && inst->sol.laser_cd <= 12);

    /* Kill Sol Heredit -> Victory Claim modal -> Dizana's Quiver (28947) + Sunfire splinters */
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    WorldHitOut kill_sol = {.damage = 200};
    world_gc_land_hit(w, 0, soln->world_idx, &kill_sol);
    C(inst->colo_clears == 1 && inst->colo_waves == 2 + GC_COLO_WAVES);
    C(inst->modal_kind == GC_MODAL_COLO_CLAIM);
    click_modal(w, 0, 1);
    C(inst->mode == GC_MODE_NONE);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_DIZANAS_QUIVER) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_SUNFIRE_SPLINTERS) >= 1500);
    C(w->agents[0].p.x == GC_COLO_LOBBY_EXIT_X && w->agents[0].p.y == GC_COLO_LOBBY_EXIT_Y);

    /* Verify Colosseum unique table reaches Echo crystal, Sunfire fanatic, Tonalztics, Smol Heredit */
    int got_echo = 0, got_sunfire = 0, got_tonal = 0, got_pet = 0;
    for (int trial = 0; trial < 800; trial++) {
        inst->chest_n = 0;
        gc_colo_roll_wave_loot(w, 0, inst, 12);
        for (uint8_t k = 0; k < inst->chest_n; k++) {
            uint16_t o = inst->chest[k].obj;
            if (o == GC_OBJ_ECHO_CRYSTAL) got_echo = 1;
            if (o == GC_OBJ_SUNFIRE_HELM || o == GC_OBJ_SUNFIRE_BODY || o == GC_OBJ_SUNFIRE_LEGS) got_sunfire = 1;
            if (o == GC_OBJ_TONALZTICS) got_tonal = 1;
            if (o == GC_OBJ_SMOL_HEREDIT) got_pet = 1;
        }
    }
    C(got_echo && got_sunfire && got_tonal && got_pet);

    world_destroy(w);
}

static void test_colosseum_grave_discount(void) {
    World* w = world_create(S, 2027, 1);
    set_max_stats(w, 0);
    const uint16_t bow = 20997;
    C(w_inv_add(w, 0, bow, 9));
    world_gc_enter_colosseum(w, 0);
    WorldGcInst* inst = &w->gauntlet_colo->inst[0];
    inst->colo_waves = 98;
    for (int run = 0; run < 2; run++) {
        click_modal(w, 0, 1);
        step_n(w, 6);
        kill_all_colo_wave_mobs(w, 0);
        C(inst->colo_waves == 99u + run && world_gc_grave_discount(w, 0) == !run);
        click_modal(w, 0, 1);
        step_n(w, 6);
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 0;
        step_n(w, 8);
        C(inst->mode == GC_MODE_NONE && inst->colo_waves == 99u + run && !world_gc_grave_discount(w, 0));
        WorldGrave* g = &w->combat.graves[0];
        uint32_t fee = run ? 500000u : 125000u;
        C(g->n == 6 && world_grave_fee(g, NULL) == fee);
        world_agent_place(w, 0, GC_COLO_LOBBY_EXIT_X, GC_COLO_LOBBY_EXIT_Y, 0);
        C(w_grave_loot(w, 0) == WORLD_RECLAIM_CANNOT_PAY && w_inv_count(w, 0, bow) == 3);
        C(w_inv_add(w, 0, WORLD_OBJ_COINS, fee));
        C(w_grave_loot(w, 0) == WORLD_RECLAIM_OK && w_inv_count(w, 0, bow) == 9 && !w_inv_count(w, 0, WORLD_OBJ_COINS));
        if (!run) world_gc_enter_colosseum(w, 0);
    }
    world_gc_enter_colosseum(w, 0);
    w_teleport(w, 0, osrs_world_pack_tile(GC_COLO_OUT_X, GC_COLO_OUT_Y, 0));
    C(inst->mode == GC_MODE_NONE && inst->colo_waves == 100);
    uint64_t hash = world_gc_hash(w, 0);
    inst->colo_waves = 99;
    C(world_gc_hash(w, 0) != hash);
    world_destroy(w);
}

/* ---- 3. The Gauntlet & Corrupted Gauntlet full E2E ---- */

static void test_gauntlet_full(void) {
    printf("the gauntlet & corrupted gauntlet: prep, crafting, demi-bosses, hunllef & seeds\n");
    World* w = world_create(S, 9021, 1);
    set_max_stats(w, 0);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].endstate);
    world_agent_place(w, 0, GC_G_LOBBY_X, GC_G_LOBBY_Y, GC_G_PLANE);

    /* Non-empty inventory must be refused */
    osrs_obj_inv_add(&w->agents[0].inv, GC_OBJ_COINS, 100);
    click_loc_by_cid(w, 0, GC_LOC_GAUNTLET_ENTER, 3032, 6128, 1, 4, 1);
    step_n(w, 4);
    C(w->gauntlet_colo->inst[0].mode == GC_MODE_NONE);

    /* Non-empty equipment must also be refused */
    clear_gear_and_inv(w, 0);
    equip_item(w, 0, 21295);
    click_loc_by_cid(w, 0, GC_LOC_GAUNTLET_ENTER, 3032, 6128, 1, 4, 1);
    step_n(w, 4);
    C(w->gauntlet_colo->inst[0].mode == GC_MODE_NONE);

    /* Corrupted Gauntlet locked until 1 Normal Gauntlet clear */
    clear_gear_and_inv(w, 0);
    click_loc_by_cid(w, 0, GC_LOC_GAUNTLET_ENTER, 3032, 6128, 1, 4, 2);
    step_n(w, 4);
    C(w->gauntlet_colo->inst[0].mode == GC_MODE_NONE);

    /* Enter Normal Gauntlet with empty inv & worn */
    click_loc_by_cid(w, 0, GC_LOC_GAUNTLET_ENTER, 3032, 6128, 1, 4, 1);
    step_n(w, 4);
    WorldGcInst* inst = &w->gauntlet_colo->inst[0];
    C(inst->mode == GC_MODE_GAUNTLET);
    C(!world_gc_grave_discount(w, 0));
    C(inst->gauntlet.prep_ticks_left <= GC_G_PREP_TICKS_NORM && inst->gauntlet.prep_ticks_left >= GC_G_PREP_TICKS_NORM - 6);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_SCEPTRE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_AXE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_PICKAXE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_HARPOON) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_PESTLE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_TELE) == 1);

    /* Discover inner rooms R(2,2) & R(3,1) by lighting Node locs / walking */
    world_agent_place(w, 0, 1905, 5671, 1);
    click_loc_by_cid(w, 0, GC_LOC_G_NODE2, 1904, 5670, 1, 4, 1);
    step_n(w, 2);
    C(w->agents[0].p.x < 1904);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_RES_ORE) >= 0);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_RES_BARK) >= 0);
    C(find_gc_npc_by_kind(w, 0, GC_MOB_RES_LINUM) >= 0);

    /* Gather Ore, Bark, Linum via owned NPC interaction */
    int ore_s = find_gc_npc_by_kind(w, 0, GC_MOB_RES_ORE);
    int bark_s = find_gc_npc_by_kind(w, 0, GC_MOB_RES_BARK);
    int lin_s = find_gc_npc_by_kind(w, 0, GC_MOB_RES_LINUM);
    uint32_t ore_wi = inst->npcs[ore_s].world_idx;
    world_agent_place(w, 0, w->npcs[ore_wi].x, w->npcs[ore_wi].y, 1);
    for (int k = 0; k < 3; k++) { click_npc(w, 0, ore_wi, 1); step(w); }
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_ORE) == 3);
    C(!inst->npcs[ore_s].active); /* Depleted after 3 gathers */

    uint32_t bark_wi = inst->npcs[bark_s].world_idx;
    world_agent_place(w, 0, w->npcs[bark_wi].x, w->npcs[bark_wi].y, 1);
    for (int k = 0; k < 3; k++) { click_npc(w, 0, bark_wi, 1); step(w); }
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_BARK) == 3);

    uint32_t lin_wi = inst->npcs[lin_s].world_idx;
    world_agent_place(w, 0, w->npcs[lin_wi].x, w->npcs[lin_wi].y, 1);
    for (int k = 0; k < 3; k++) { click_npc(w, 0, lin_wi, 1); step(w); }
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_LINUM) == 3);

    /* Discover R(3,1) for Grym leaf & Raw paddlefish */
    world_agent_place(w, 0, 1911, 5655, 1);
    step(w);
    int grym_s = find_gc_npc_by_kind(w, 0, GC_MOB_RES_GRYM);
    int fish_s = find_gc_npc_by_kind(w, 0, GC_MOB_RES_FISH);
    C(grym_s >= 0 && fish_s >= 0);
    world_agent_place(w, 0, w->npcs[inst->npcs[grym_s].world_idx].x, w->npcs[inst->npcs[grym_s].world_idx].y, 1);
    click_npc(w, 0, inst->npcs[grym_s].world_idx, 1); step(w);
    world_agent_place(w, 0, w->npcs[inst->npcs[fish_s].world_idx].x, w->npcs[inst->npcs[fish_s].world_idx].y, 1);
    click_npc(w, 0, inst->npcs[fish_s].world_idx, 1); step(w);
    click_npc(w, 0, inst->npcs[fish_s].world_idx, 1); step(w);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_GRYM) >= 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_RAW_FISH) >= 2);

    /* Discover 3 outer rooms to spawn & kill Bear, Dragon, Dark Beast for Spike, Orb, Bowstring */
    gc_clear_npcs(w, 0);
    inst->gauntlet.room_discovered_mask = 0;
    inst->gauntlet.demi_placed_mask = 0;
    gc_gauntlet_discover_room(w, 0, inst, 0, 0);
    gc_gauntlet_discover_room(w, 0, inst, 0, 1);
    gc_gauntlet_discover_room(w, 0, inst, 0, 2);
    int bear_s = find_gc_npc_by_kind(w, 0, GC_MOB_G_BEAR);
    int drag_s = find_gc_npc_by_kind(w, 0, GC_MOB_G_DRAGON);
    int beast_s = find_gc_npc_by_kind(w, 0, GC_MOB_G_DARK_BEAST);
    C(bear_s >= 0 && drag_s >= 0 && beast_s >= 0);
    WorldHitOut demi_kill = {.damage = 120};
    world_gc_land_hit(w, 0, inst->npcs[bear_s].world_idx, &demi_kill);
    world_gc_land_hit(w, 0, inst->npcs[drag_s].world_idx, &demi_kill);
    world_gc_land_hit(w, 0, inst->npcs[beast_s].world_idx, &demi_kill);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_SPIKE) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_ORB) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_BOWSTRING) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_FRAME) >= 3);

    /* Teleport crystal back to starting room */
    inv_op_obj(w, 0, GC_OBJ_G_TELE, 1);
    C(w->agents[0].p.x >= 1904 && w->agents[0].p.x <= 1919 && w->agents[0].p.y >= 5664 && w->agents[0].p.y <= 5679);

    /* Top up extra shards & resources for full T3 Armour + T3 Bow/Staff/Halberd crafting test */
    osrs_obj_inv_add(&w->agents[0].inv, GC_OBJ_G_SHARDS, 800);
    osrs_obj_inv_add(&w->agents[0].inv, GC_OBJ_G_ORE, 10);
    osrs_obj_inv_add(&w->agents[0].inv, GC_OBJ_G_BARK, 10);
    osrs_obj_inv_add(&w->agents[0].inv, GC_OBJ_G_LINUM, 10);

    /* Singing Bowl crafting: Vial, T1->T2->T3 Helm/Body/Legs, T1->T2->T3 Bow/Staff/Halberd */
    world_agent_place(w, 0, 1908, 5676, 1);
    uint8_t recipes[] = {
        GC_BOWL_VIAL,
        GC_BOWL_HELM_T1, GC_BOWL_HELM_T2, GC_BOWL_HELM_T3,
        GC_BOWL_BODY_T1, GC_BOWL_BODY_T2, GC_BOWL_BODY_T3,
        GC_BOWL_LEGS_T1, GC_BOWL_LEGS_T2, GC_BOWL_LEGS_T3,
        GC_BOWL_BOW_T1, GC_BOWL_BOW_T2, GC_BOWL_BOW_T3,
        GC_BOWL_STAFF_T1, GC_BOWL_STAFF_T2, GC_BOWL_STAFF_T3,
        GC_BOWL_HALB_T1, GC_BOWL_HALB_T2, GC_BOWL_HALB_T3,
    };
    for (size_t r = 0; r < sizeof(recipes); r++) {
        click_loc_by_cid(w, 0, GC_LOC_G_BOWL, 1907, 5676, 1, 4, 1);
        C(inst->modal_kind == GC_MODAL_SINGING_BOWL);
        click_modal(w, 0, recipes[r]);
    }
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_HELM_T3) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_BODY_T3) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_LEGS_T3) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_BOW_T3) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_STAFF_T3) == 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_HALB_T3) == 1);

    /* Water Pump + Grym leaf + Crystal dust -> Egniol potion (3) + drink */
    world_agent_place(w, 0, 1916, 5668, 1);
    click_loc_by_cid(w, 0, GC_LOC_G_PUMP, 1917, 5668, 1, 4, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_WATER_VIAL) == 1);
    use_inv_on_inv(w, 0, GC_OBJ_G_PESTLE, GC_OBJ_G_SHARDS);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_DUST) == 10);
    use_inv_on_inv(w, 0, GC_OBJ_G_GRYM, GC_OBJ_G_WATER_VIAL);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_GRYM_UNF) == 1);
    use_inv_on_inv(w, 0, GC_OBJ_G_DUST, GC_OBJ_G_GRYM_UNF);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_EGNIOL_3) == 1);

    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 20;
    w->agents[0].p.run_energy = 2000;
    inv_op_obj(w, 0, GC_OBJ_G_EGNIOL_3, 1);
    C(w->agents[0].p.current[OSRS_SKILL_PRAYER] == 51); /* 20 + 7 + floor(99*0.25)=24 -> 51 */
    C(w->agents[0].p.run_energy >= 6000 && w->agents[0].p.run_energy <= 6100);
    C(w->agents[0].stamina_until > w->tick);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_EGNIOL_2) == 1);

    /* Range cooking: Raw paddlefish -> Paddlefish (23874) & eat */
    world_agent_place(w, 0, 1915, 5667, 1);
    click_loc_by_cid(w, 0, GC_LOC_G_RANGE, 1915, 5666, 1, 4, 1);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_FISH) >= 2);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 70;
    inv_op_obj(w, 0, GC_OBJ_G_FISH, 1);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 90);

    /* Equip T3 Crystal Armour + Perfected Crystal Bow (verify ammo-free range 10) */
    equip_item(w, 0, GC_OBJ_G_HELM_T3);
    equip_item(w, 0, GC_OBJ_G_BODY_T3);
    equip_item(w, 0, GC_OBJ_G_LEGS_T3);
    equip_item(w, 0, GC_OBJ_G_BOW_T3);
    C(gc_gauntlet_armour_tier(&w->agents[0]) == 3);
    C(world_ranged_row(GC_OBJ_G_BOW_T3) != NULL && world_ranged_row(GC_OBJ_G_BOW_T3)->range == 10);
    int sr = 0;
    C(world_gear_extra_powered_base(GC_OBJ_G_STAFF_T3, 99, &sr) == 39 && sr == 10);

    /* Pass Barrier 37339 -> Crystalline Hunllef (600 HP) */
    world_agent_place(w, 0, 1911, 5680, 1);
    click_loc_by_cid(w, 0, GC_LOC_G_BARRIER, 1911, 5681, 1, 4, 1);
    step_n(w, 2);
    C(inst->gauntlet.started == 1);
    C(inst->gauntlet.boss_slot != GC_NO_SLOT);
    WorldGcNpc* hn = &inst->npcs[inst->gauntlet.boss_slot];
    C(hn->kind == GC_MOB_G_HUNLLEF && hn->max_hp == 600 && hn->size == 5);

    /* Verify protection overhead blocks matching style & switches every 6 off-prayer player hits */
    gc_hunllef_set_overhead(w, inst, ATTACK_STYLE_MELEE);
    C(world_gc_modify_hit(w, 0, hn->world_idx, ATTACK_STYLE_MELEE, 30, 40) == 0);
    for (int k = 0; k < 5; k++) {
        C(world_gc_modify_hit(w, 0, hn->world_idx, ATTACK_STYLE_RANGED, 20, 40) == 20);
        C(inst->gauntlet.prot_style == ATTACK_STYLE_MELEE);
    }
    C(world_gc_modify_hit(w, 0, hn->world_idx, ATTACK_STYLE_RANGED, 20, 40) == 20);
    C(inst->gauntlet.prot_style == ATTACK_STYLE_RANGED); /* Switched after 6th hit! */
    C(w->npc_type[hn->world_idx] == 9022);
    C(world_gc_modify_hit(w, 0, hn->world_idx, ATTACK_STYLE_RANGED, 25, 40) == 0);

    /* Verify real combat swing with Perfected Crystal Staff (built-in magic, 0 runes!) damages Hunllef */
    equip_item(w, 0, GC_OBJ_G_STAFF_T3);
    uint16_t hp_before = w->combat.npc[hn->world_idx].hp;
    click_npc(w, 0, hn->world_idx, 2);
    step_n(w, 12);
    C(w->combat.npc[hn->world_idx].hp < hp_before);

    /* Verify 4-attack Ranged -> Magic switch, Prayer-Disable purple attack, Floor Lava, and Tornadoes */
    int saw_magic = 0, saw_pray_disable = 0, saw_lava = 0, saw_tornado = 0;
    for (int t = 0; t < 160; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
        if (t % 5 == 0) world_prayers_set(&w->agents[0], 1u << OSRS_PRAYER_PROTECT_FROM_MAGIC);
        uint32_t pb = w->agents[0].c.prayers;
        step(w);
        if (inst->gauntlet.attack_style == ATTACK_STYLE_MAGIC) saw_magic = 1;
        if (pb && w->agents[0].c.prayers == 0) saw_pray_disable = 1;
        if (inst->gauntlet.lava_active_ticks > 0) saw_lava = 1;
        if (inst->gauntlet.tornadoes[0].active && inst->gauntlet.tornadoes[1].active) saw_tornado = 1;
    }
    C(saw_magic && saw_pray_disable && saw_lava && saw_tornado);

    /* Kill Crystalline Hunllef -> lobby, items stripped, clear count == 1, reward chest ready */
    WorldHitOut kill_h = {.damage = 700};
    world_gc_land_hit(w, 0, hn->world_idx, &kill_h);
    C(inst->mode == GC_MODE_NONE);
    C(inst->gauntlet_clears == 1);
    C(inst->gauntlet_reward_ready == 1 && inst->gauntlet_reward_cg == 0);
    C(w->agents[0].p.x == GC_G_LOBBY_X && w->agents[0].p.y == GC_G_LOBBY_Y);
    C(w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_BOW_T3) == 0);

    /* Open Reward Chest 37341 -> Crystal shards + loot */
    world_agent_place(w, 0, 3029, 6123, 1);
    click_loc_by_cid(w, 0, GC_LOC_GAUNTLET_CHEST, 3027, 6123, 1, 4, 1);
    step_n(w, 2);
    C(inst->gauntlet_reward_ready == 0);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_CRYSTAL_SHARD) >= 3);

    /* ---- Corrupted Gauntlet (unlocked now!) ---- */
    clear_gear_and_inv(w, 0);
    world_agent_place(w, 0, GC_G_LOBBY_X, GC_G_LOBBY_Y, GC_G_PLANE);
    click_loc_by_cid(w, 0, GC_LOC_GAUNTLET_ENTER, 3032, 6128, 1, 4, 2);
    step_n(w, 4);
    C(inst->mode == GC_MODE_CG);
    C(inst->gauntlet.prep_ticks_left <= GC_G_PREP_TICKS_CG && inst->gauntlet.prep_ticks_left >= GC_G_PREP_TICKS_CG - 6);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_CG_SCEPTRE) == 1);

    /* Test Prep Timer Expiry -> auto-teleports into Corrupted Hunllef (1,000 HP)! */
    inst->gauntlet.prep_ticks_left = 2;
    step_n(w, 3);
    C(inst->gauntlet.started == 1);
    WorldGcNpc* chn = &inst->npcs[inst->gauntlet.boss_slot];
    C(chn->kind == GC_MOB_G_HUNLLEF && chn->max_hp == 1000 && chn->npc_id >= 9035 && chn->npc_id <= 9037);

    /* Phase 3 (<=333 HP) spawns 4 chasing Tornadoes in Corrupted Gauntlet! */
    w->combat.npc[chn->world_idx].hp = 200;
    step(w);
    C(inst->gauntlet.phase == 3);
    gc_hunllef_spawn_tornadoes(inst);
    C(inst->gauntlet.tornadoes[0].active && inst->gauntlet.tornadoes[1].active &&
      inst->gauntlet.tornadoes[2].active && inst->gauntlet.tornadoes[3].active);

    /* Kill Corrupted Hunllef -> cg_clears == 1, reward chest ready */
    WorldHitOut kill_cg = {.damage = 1000};
    world_gc_land_hit(w, 0, chn->world_idx, &kill_cg);
    C(inst->mode == GC_MODE_NONE && inst->cg_clears == 1 && inst->gauntlet_reward_ready == 1 && inst->gauntlet_reward_cg == 1);

    /* Test Safe Death inside Gauntlet -> Consolation chest (ready == 2), full stats restored */
    clear_gear_and_inv(w, 0);
    inst->gauntlet_reward_ready = 0;
    world_gc_enter_gauntlet(w, 0, 1);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 0;
    step_n(w, 8);
    C(inst->mode == GC_MODE_NONE && inst->gauntlet_reward_ready == 2);
    C(w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);
    C(osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_CG_SCEPTRE) == 0);

    /* Verify CG Reward Chest unique drops: Enhanced crystal weapon seed (25859), Armour seed (23956), Weapon seed (4207), Youngllef (23757) */
    int got_enh = 0, got_arm = 0, got_wep = 0, got_pet = 0;
    for (int trial = 0; trial < 3000; trial++) {
        clear_gear_and_inv(w, 0);
        inst->gauntlet_reward_ready = 1;
        inst->gauntlet_reward_cg = 1;
        gc_gauntlet_open_chest(w, 0, inst);
        if (osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_ENH_WEAPON_SEED) > 0) got_enh = 1;
        if (osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_ARMOUR_SEED) > 0) got_arm = 1;
        if (osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_WEAPON_SEED) > 0) got_wep = 1;
        if (osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_YOUNGLLEF) > 0) got_pet = 1;
        if (got_enh && got_arm && got_wep && got_pet) break;
    }
    C(got_enh && got_arm && got_wep && got_pet);

    world_destroy(w);
}

/* ---- 4. Multi-agent isolation & bit-exact determinism ---- */

static uint64_t run_multi_agent_scenario(uint64_t seed) {
    World* w = world_create(S, seed, 2);
    set_max_stats(w, 0);
    set_max_stats(w, 1);

    /* Agent 0 enters Fortis Colosseum, Agent 1 enters Corrupted Gauntlet */
    osrs_quest_var_set(w->agents[1].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].endstate);
    world_gc_enter_colosseum(w, 0);
    w->gauntlet_colo->inst[1].gauntlet_clears = 1;
    world_gc_enter_gauntlet(w, 1, 1);
    C(w->gauntlet_colo->active_n == 2);

    /* Agent 0 picks modifier & spawns Wave 1; Agent 1 enters Hunllef */
    click_modal(w, 0, 1);
    gc_hunllef_start_boss(w, 1, &w->gauntlet_colo->inst[1]);
    step_n(w, 15);

    /* Cross-instance isolation: Agent 0 cannot attack Agent 1's Hunllef and vice versa */
    uint32_t hunllef_wi = w->gauntlet_colo->inst[1].npcs[w->gauntlet_colo->inst[1].gauntlet.boss_slot].world_idx;
    C(world_gc_npc_attackable(w, 1, hunllef_wi) == 1);
    C(world_gc_npc_attackable(w, 0, hunllef_wi) == 0);

    int bz = find_gc_npc_by_kind(w, 0, GC_MOB_BERSERKER);
    C(bz >= 0);
    uint32_t bz_wi = w->gauntlet_colo->inst[0].npcs[bz].world_idx;
    C(world_gc_npc_attackable(w, 0, bz_wi) == 1);
    C(world_gc_npc_attackable(w, 1, bz_wi) == 0);

    step_n(w, 25);
    uint64_t h = world_hash(w);
    world_destroy(w);
    return h;
}

static void test_multi_agent_and_determinism(void) {
    printf("multi-agent isolation & bit-exact determinism\n");
    uint64_t h1 = run_multi_agent_scenario(424242);
    uint64_t h2 = run_multi_agent_scenario(424242);
    C(h1 == h2);
}

int main(void) {
    boss_fixture_open();

    test_invariants();
    test_colosseum_full();
    test_colosseum_grave_discount();
    test_gauntlet_full();
    test_multi_agent_and_determinism();

    boss_fixture_close();
    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
