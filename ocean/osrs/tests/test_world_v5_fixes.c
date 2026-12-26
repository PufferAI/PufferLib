/* Regression suite for v5 deep sim, GE, cross-life cleanup, safe-death, skill, and memory/perf invariants. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/tests/world_content_fixture.h"

static void sim_step_noop(Sim* s, int ticks) {
    WorldInput in[8] = {0};
    for (int t = 0; t < ticks; t++) sim_step(s, in);
}

/* 1. GE price priority, buy limits, held-count overflow and full-bank retirement. */
static void test_ge_fixes(void) {
    printf("1. GE OSRS fidelity\n");
    uint16_t lob_obj = fx_normal_obj("lobster");
    uint16_t lob = wm_item_of_obj(lob_obj);
    assert(lob != WM_NO_ITEM);

    /* 1a. Even aggressive offers rest until another player trades the same item. */
    WorldMarket* m = wm_market_create(1, 2, 11);
    WmWorld mw;
    wm_world_init(&mw, m, 0);
    uint32_t limit = wm_limit_allowance(m, 0, lob, 1);
    uint32_t qty = limit + 1;
    wm_place(&mw, 0, 0, WM_BUY, wm_item_of_obj(fx_normal_obj("shark")), 100000, 1);
    wm_place(&mw, 1, 0, WM_SELL, lob, 1, qty);
    wm_clear(m, 1);
    wm_world_apply_inbox(&mw);
    CHECK("unrelated orders rest without retrying", !wm_slot(&mw, 0, 0)->done && !wm_slot(&mw, 1, 0)->done &&
          wm_active_offer_count(m) == 2 && !m->n_retry);
    wm_abort(&mw, 0, 0);
    CHECK("unmatched buyer gets escrow back", wm_collect(&mw, 0, 0).coins == 100000);

    /* 1b. The last unit crosses after the buyer's window expires, at the older seller's price. */
    wm_place(&mw, 0, 0, WM_BUY, lob, 5, qty);
    wm_clear(m, 2);
    wm_world_apply_inbox(&mw);
    const WmSlot* buy = wm_slot(&mw, 0, 0);
    const WmSlot* sell = wm_slot(&mw, 1, 0);
    CHECK("buyer stops at the limit", buy->done == limit && sell->done == limit && m->n_retry == 1);
    wm_clear(m, WM_LIMIT_WINDOW_TICKS + 1);
    wm_world_apply_inbox(&mw);
    CHECK("window is still active one tick before expiry", buy->done == limit && sell->done == limit);
    wm_clear(m, WM_LIMIT_WINDOW_TICKS + 2);
    wm_world_apply_inbox(&mw);
    CHECK("retry preserves the resting price and refunds the difference", buy->collect_items == qty && buy->collect_coins == 4ull * qty &&
          sell->done == qty && sell->collect_coins == qty && !wm_active_offer_count(m) && !m->n_retry);
    wm_world_free(&mw);
    wm_market_free(m);

    /* 1c. Unknown buy limits still constrain player trades. */
    CHECK("WM_LIMIT_ENTRIES expanded to 128", WM_LIMIT_ENTRIES == 128);
    uint16_t zero_lim = WM_NO_ITEM;
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++)
        if (WM_ITEMS[i].limit == 0) {
            zero_lim = i;
            break;
        }
    if (zero_lim != WM_NO_ITEM) {
        WorldMarket* mz = wm_market_create(1, 2, 13);
        WmWorld mwz;
        wm_world_init(&mwz, mz, 0);
        wm_place(&mwz, 0, 0, WM_SELL, zero_lim, 100, 20);
        wm_place(&mwz, 1, 0, WM_BUY, zero_lim, 100, 20);
        wm_clear(mz, 1);
        wm_world_apply_inbox(&mwz);
        CHECK("limit==0 item trades up to WM_UNKNOWN_LIMIT", wm_slot(&mwz, 1, 0)->done == WM_UNKNOWN_LIMIT);
        wm_world_free(&mwz);
        wm_market_free(mz);
    }

    /* 1d. we_held_both clamps unnoted + noted sum to WM_MAX_QTY */
    OsrsObjInventory inv;
    osrs_obj_inv_clear(&inv);
    uint16_t cert_lob = osrs_obj_cert_link(lob_obj);
    assert(cert_lob != OSRS_OBJ_NONE);
    inv.obj[0] = lob_obj, inv.count[0] = 20;
    inv.obj[1] = cert_lob, inv.count[1] = WM_MAX_QTY;
    CHECK("we_held_both clamps overflow to WM_MAX_QTY", we_held_both(&inv, lob_obj) == WM_MAX_QTY);

    /* 1e. world_econ_agent_retire with FULL bank (900/900) and FULL inventory (28/28) does NOT abort */
    Sim* s = sim_new(1, 14);
    World* w = s->w;
    world_econ_agent_init(&s->e, 0);
    WorldBank* b = &s->e.banks[0];
    uint16_t filled = 0;
    for (uint16_t obj = 0; obj < OSRS_OBJ_COUNT && b->used < WB_CAPACITY; obj++) {
        if (osrs_obj_form(obj) != OSRS_OBJ_FORM_NORMAL || osrs_obj_has(obj, OSRS_OBJ_NO_BANK) || obj == lob_obj || obj == WE_OBJ_COINS) continue;
        if (wb_put(b, obj, 1) == WB_OK) filled++;
    }
    CHECK("bank filled to 900/900", b->used == WB_CAPACITY);
    for (int slot = 0; slot < OSRS_INVENTORY_SIZE; slot++)
        w->agents[0].inv.obj[slot] = fx_normal_obj("bronze_sword"), w->agents[0].inv.count[slot] = 1;
    wm_place(&s->e.ge, 0, 0, WM_SELL, lob, 137, 5);
    s->e.ge_mask[0] |= 1;
    wm_clear(s->m, 1);
    CHECK("sale rests before retirement", wm_active_offer_count(s->m) == 1);
    world_econ_agent_retire(&s->e, w, 0);
    wm_clear(s->m, 2);
    CHECK("full-bank + full-inv retirement removes the offer and its claim",
          wm_slot(&s->e.ge, 0, 0)->state == WM_SLOT_EMPTY && !s->e.ge_mask[0] && !wm_active_offer_count(s->m));
    sim_free(s);
}

/* 2. All 5 cross-life boss leaks FIXED (TzHaar, Zulrah, Colosseum, Gauntlet, Blue Moon weapon steal) */
static void test_cross_life_boss_cleanup(void) {
    printf("2. cross-life boss cleanup (all 5 leaks + raids)\n");
    Sim* s = sim_new(2, 21);
    World* w = s->w;
    WorldAccount fresh = world_account_fresh();
    WorldBank bank;
    wb_clear(&bank);

    /* 2a. TzHaar Fight Cave / Inferno leak */
    world_account_login(w, 0, &fresh, &bank);
    world_tzhaar_enter_fight_cave(w, 0);
    w->tzhaar->inst[0].inferno_unlocked = 1;
    w->tzhaar->inst[0].fc_clears = 3;
    CHECK("tzhaar active before login", w->tzhaar->inst[0].mode == TZ_MODE_FIGHT_CAVE && w->tzhaar->active_n == 1);
    world_account_login(w, 0, &fresh, &bank);
    CHECK("tzhaar cleaned on login", w->tzhaar->inst[0].mode == TZ_MODE_NONE && w->tzhaar->active_n == 0 &&
          w->tzhaar->inst[0].inferno_unlocked == 0 && w->tzhaar->inst[0].fc_clears == 0);

    /* 2b. Zulrah leak */
    world_agent_place(w, 0, WORLD_ZULRAH_START_X, WORLD_ZULRAH_START_Y, 0);
    world_zulrah_enter(w, 0);
    CHECK("zulrah active before login", w->combat.zulrah && w->combat.zulrah[0].active && w->combat.zulrah_n == 1);
    w->combat.zulrah[0].kc = WORLD_ZULRAH_FEE_KC;
    w->combat.zulrah[1].kc = 7;
    dt2_ensure(w);
    for (int b = DT2_BOSS_VARDORVIS; b <= DT2_BOSS_WHISPERER; b++) w->dt2_nm->dt2_kc[b][0] = 5;
    w->dt2_nm->dt2_kc[DT2_BOSS_DUKE][1] = 6;
    WorldAccount snap_z = world_account_snapshot(w, 0, &bank);
    CHECK("zulrah cleaned on snapshot + exited to dock",
          !w->combat.zulrah[0].active && w->combat.zulrah_n == 0 &&
          osrs_world_tile_x(snap_z.tile) == WORLD_ZULRAH_DOCK_X && osrs_world_tile_y(snap_z.tile) == WORLD_ZULRAH_DOCK_Y);
    CHECK("closing the room preserves account kill counts",
          w->combat.zulrah[0].kc == WORLD_ZULRAH_FEE_KC && w->dt2_nm->dt2_kc[DT2_BOSS_DUKE][0] == 5);

    world_account_login(w, 0, &fresh, &bank);
    CHECK("fresh account does not inherit inactive Zulrah fees", !w->combat.zulrah[0].kc && w->combat.zulrah[1].kc == 7);
    for (int b = DT2_BOSS_VARDORVIS; b <= DT2_BOSS_WHISPERER; b++)
        CHECK("fresh account starts with a discount at every DT2 boss", !w->dt2_nm->dt2_kc[b][0]);
    CHECK("another account retains its DT2 progress", w->dt2_nm->dt2_kc[DT2_BOSS_DUKE][1] == 6);

    /* 2c. Colosseum leak */
    world_gc_enter_colosseum(w, 0);
    w->gauntlet_colo->inst[0].colo_clears = 2;
    w->gauntlet_colo->inst[0].colo_waves = 100;
    w->gauntlet_colo->inst[1].colo_waves = 99;
    CHECK("colosseum active before login", w->gauntlet_colo->inst[0].mode == GC_MODE_COLO && w->gauntlet_colo->active_n == 1);
    world_account_login(w, 0, &fresh, &bank);
    CHECK("colosseum cleaned on login", w->gauntlet_colo->inst[0].mode == GC_MODE_NONE && w->gauntlet_colo->active_n == 0 &&
          w->gauntlet_colo->inst[0].colo_clears == 0);
    CHECK("only the new account starts with zero waves",
          w->gauntlet_colo->inst[0].colo_waves == 0 && w->gauntlet_colo->inst[1].colo_waves == 99);

    /* 2d. Gauntlet leak */
    osrs_obj_inv_clear(&w->agents[0].inv);
    osrs_obj_worn_clear(&w->agents[0].worn);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_SONGOFTHEELVES].endstate);
    world_gc_enter_gauntlet(w, 0, 0);
    w->gauntlet_colo->inst[0].gauntlet_reward_ready = 1;
    CHECK("gauntlet active before snapshot", w->gauntlet_colo->inst[0].mode == GC_MODE_GAUNTLET && w->gauntlet_colo->active_n == 1 &&
          osrs_obj_inv_count(&w->agents[0].inv, GC_OBJ_G_SCEPTRE) > 0);
    WorldAccount snap_g = world_account_snapshot(w, 0, &bank);
    CHECK("gauntlet cleaned on snapshot + items stripped + exited to lobby",
          w->gauntlet_colo->inst[0].mode == GC_MODE_NONE && w->gauntlet_colo->active_n == 0 &&
          w->gauntlet_colo->inst[0].gauntlet_reward_ready == 0 &&
          osrs_obj_inv_count(&snap_g.inv, GC_OBJ_G_SCEPTRE) == 0 &&
          osrs_world_tile_x(snap_g.tile) == GC_G_LOBBY_X && osrs_world_tile_y(snap_g.tile) == GC_G_LOBBY_Y);

    /* 2e. Blue Moon weapon steal: frozen weapon MUST be restored BEFORE world_account_snapshot! */
    world_account_login(w, 0, &fresh, &bank);
    uint16_t whip = fx_normal_obj("abyssal_whip");
    struct WorldNexMoons* nm = nm_ensure(w);
    NmMoon* bm = &nm->moons[NM_MOON_BLUE];
    bm->active = 1;
    bm->frozen_agent = 0;
    bm->frozen_weapon = whip;
    bm->frozen_vars = 0;
    nm->in_moon[0] = 1;
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 0;
    WorldAccount snap_bm = world_account_snapshot(w, 0, &bank);
    CHECK("blue moon frozen weapon restored to retiring account BEFORE snapshot",
          snap_bm.worn.obj[OSRS_WEARPOS_RIGHT_HAND] == whip && bm->frozen_agent == WORLD_NO_AGENT && bm->frozen_weapon == OSRS_OBJ_NONE);
    CHECK("blue moon per-agent state cleared", nm->in_moon[0] == 0);

    sim_free(s);
}

/* 3. Safe-death combat clear (venom/poison/freeze/pending hits + WORLD_ANIM_RESET) on PC, BA, ToA, ToB */
static void test_safe_death_combat_clear(void) {
    printf("3. safe-death combat clear (PC, BA, ToA, ToB)\n");
    Sim* s = sim_new(2, 31);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);
    a->p.base[OSRS_SKILL_HITPOINTS] = a->p.current[OSRS_SKILL_HITPOINTS] = 99;

    /* 3a. Pest Control */
    struct WorldMinigamesBis* m = mbi_ensure(w);
    world_agent_place(w, 0, PC_LAND_X, PC_LAND_Y, 0);
    m->pc.in_game[0] = 1;
    a->c.toxin = WORLD_TOXIN_VENOM, a->c.toxin_level = 3;
    a->frozen_until = w->tick + 20;
    a->c.in_n = 1;
    a->cold->anim = OSRS_SEQ_HUMAN_DEATH;
    CHECK("PC safe death handled", world_minigames_bis_on_agent_death(w, 0) == 1);
    CHECK("PC safe death clears venom, freeze, pending hits, anim",
          a->c.toxin == WORLD_TOXIN_NONE && a->frozen_until == 0 && a->c.in_n == 0 && a->cold->anim == WORLD_ANIM_RESET);
    m->pc.in_game[0] = 0;

    /* 3b. Barbarian Assault */
    world_agent_place(w, 0, BA_WAVE_SPAWN_X, BA_WAVE_SPAWN_Y, 0);
    m->ba.active = 1;
    m->ba.in_game[0] = 1;
    m->ba.party_n = 1;
    m->ba.party[0] = 0;
    a->c.toxin = WORLD_TOXIN_VENOM, a->c.toxin_level = 4;
    a->frozen_until = w->tick + 15;
    a->c.in_n = 1;
    a->cold->anim = OSRS_SEQ_HUMAN_DEATH;
    CHECK("BA safe death handled", world_minigames_bis_on_agent_death(w, 0) == 1);
    CHECK("BA safe death clears venom, freeze, pending hits, anim",
          a->c.toxin == WORLD_TOXIN_NONE && a->frozen_until == 0 && a->c.in_n == 0 && a->cold->anim == WORLD_ANIM_RESET);

    /* 3c. ToA */
    w->toa = toa_alloc(w);
    w->toa->in_raid = 1;
    w->toa->party_n = 2;
    w->toa->party[0].agent = 0;
    w->toa->party[1].agent = 1;
    w->toa->current_room = TOA_NEXUS;
    world_agent_place(w, 0, (uint32_t)toa_room_x(TOA_NEXUS, TOA_ROOMS[TOA_NEXUS].land_x0),
                      (uint32_t)toa_room_y(TOA_NEXUS, TOA_ROOMS[TOA_NEXUS].land_y0), TOA_ROOMS[TOA_NEXUS].plane);
    world_agent_place(w, 1, (uint32_t)toa_room_x(TOA_NEXUS, TOA_ROOMS[TOA_NEXUS].land_x0),
                      (uint32_t)toa_room_y(TOA_NEXUS, TOA_ROOMS[TOA_NEXUS].land_y0), TOA_ROOMS[TOA_NEXUS].plane);
    a->c.toxin = WORLD_TOXIN_VENOM, a->c.toxin_level = 5;
    a->frozen_until = w->tick + 15;
    a->c.in_n = 1;
    a->cold->anim = OSRS_SEQ_HUMAN_DEATH;
    CHECK("ToA safe death handled", world_toa_on_agent_death(w, 0) == 1);
    CHECK("ToA safe death clears venom, freeze, pending hits, anim",
          a->c.toxin == WORLD_TOXIN_NONE && a->frozen_until == 0 && a->c.in_n == 0 && a->cold->anim == WORLD_ANIM_RESET);
    world_toa_agent_logout(w, 0);
    world_toa_agent_logout(w, 1);

    /* 3d. ToB */
    w->tob = tob_alloc(w);
    w->tob->in_raid = 1;
    w->tob->party_n = 2;
    w->tob->party[0].agent = 0;
    w->tob->party[1].agent = 1;
    w->tob->current_room = TOB_MAIDEN;
    world_agent_place(w, 0, (uint32_t)TOB_ROOMS[TOB_MAIDEN].land_x, (uint32_t)TOB_ROOMS[TOB_MAIDEN].land_y, TOB_ROOMS[TOB_MAIDEN].plane);
    world_agent_place(w, 1, (uint32_t)TOB_ROOMS[TOB_MAIDEN].land_x, (uint32_t)TOB_ROOMS[TOB_MAIDEN].land_y, TOB_ROOMS[TOB_MAIDEN].plane);
    a->c.toxin = WORLD_TOXIN_VENOM, a->c.toxin_level = 5;

    a->frozen_until = w->tick + 15;
    a->c.in_n = 1;
    a->cold->anim = OSRS_SEQ_HUMAN_DEATH;
    CHECK("ToB safe death handled", world_tob_on_agent_death(w, 0) == 1);
    CHECK("ToB safe death clears venom, freeze, pending hits, anim",
          a->c.toxin == WORLD_TOXIN_NONE && a->frozen_until == 0 && a->c.in_n == 0 && a->cold->anim == WORLD_ANIM_RESET);
    world_tob_agent_logout(w, 0);
    world_tob_agent_logout(w, 1);

    sim_free(s);
}

/* 4. Construction Sawmill Buy-All */
static void test_sawmill_buy_all(void) {
    printf("4. construction sawmill buy-all\n");
    Sim* s = sim_new(1, 41);
    World* w = s->w;
    world_agent_place(w, 0, 3302, 3491, 0);
    uint32_t price = WCN_PLANKS[0].price;
    w_inv_add(w, 0, WCN_PLANKS[0].logs, 10);
    w_inv_add(w, 0, WCN_OBJ_COINS, price * 3 + price / 2);
    wcn_buy_planks(w, 0, 0, 0);
    CHECK("sawmill buy-all buys 3 affordable planks out of 10 logs",
          w_inv_count(w, 0, WCN_PLANKS[0].plank) == 3 && w_inv_count(w, 0, WCN_PLANKS[0].logs) == 7 &&
          w_inv_count(w, 0, WCN_OBJ_COINS) == price / 2);
    sim_free(s);
}

/* 5. Slayer 3 bugs: Konar/Krystilia boost, owned_superior flag, cancel/block zero count */
static void test_slayer_fixes(void) {
    printf("5. slayer fixes (Konar/Krystilia boost, owned_superior, cancel/block count)\n");
    Sim* s = sim_new(1, 51);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);
    a->worn.obj[OSRS_WEARPOS_HAT] = WORLD_SLAYER_HELM_OBJ;
    a->worn.count[OSRS_WEARPOS_HAT] = 1;

    /* Find a Konar master & a Krystilia master */
    int m_konar = -1, m_wild = -1;
    for (int m = 0; m < WORLD_SLAYER_MASTER_COUNT; m++) {
        if (WORLD_SLAYER_MASTERS[m].kind == WORLD_SLAYER_KONAR) m_konar = m;
        if (WORLD_SLAYER_MASTERS[m].kind == WORLD_SLAYER_WILDERNESS) m_wild = m;
    }
    assert(m_konar >= 0 && m_wild >= 0);

    /* Find a static NPC in Lumbridge (outside Wilderness) with a slayer task */
    uint32_t lum_npc = WORLD_NONE32;
    uint8_t task = 0;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
        uint16_t def = w->combat.npc[i].def;
        if (def == WORLD_NONE16 || !WORLD_SLAYER_DEF_TASK[def][0]) continue;
        const WorldNpc* n = &w->npcs[i];
        if (!(osrs_world_area(w->s, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDERNESS)) {
            lum_npc = i;
            task = WORLD_SLAYER_DEF_TASK[def][0];
            break;
        }
    }
    assert(lum_npc != WORLD_NONE32);

    /* Krystilia task: NPC outside Wilderness gets 0 boost; same NPC moved into Wilderness gets boost */
    a->slayer.task = task;
    a->slayer.master = (uint8_t)(m_wild + 1);
    a->slayer.count = 10;
    a->slayer.area = 0;
    CHECK("Krystilia task outside Wilderness has 0 boost", world_slayer_boost_npc(w, a, lum_npc, w->combat.npc[lum_npc].def) == 0);
    uint32_t wild_npc = world_npc_spawn_owned(w, 0, w->npc_type[lum_npc], osrs_world_pack_tile(3100, 3600, 0));
    CHECK("Krystilia task inside Wilderness has boost", world_slayer_boost_npc(w, a, wild_npc, w->combat.npc[wild_npc].def) >= 1);

    /* Konar area: pick an area not containing lum_npc */
    uint8_t bad_area = 0;
    for (uint8_t ar = 1; ar < WORLD_SLAYER_AREA_COUNT; ar++) {
        a->slayer.area = ar;
        if (!world_slayer_in_area(w, &a->slayer, lum_npc)) {
            bad_area = ar;
            break;
        }
    }
    assert(bad_area != 0);
    a->slayer.master = (uint8_t)(m_konar + 1);
    a->slayer.area = bad_area;
    CHECK("Konar task outside assigned area has 0 boost", world_slayer_boost_npc(w, a, lum_npc, w->combat.npc[lum_npc].def) == 0);

    /* Timed quest owned_until does NOT set owned_superior and does NOT award off-task superior Slayer XP */
    uint32_t q_npc = world_npc_spawn_owned(w, 0, w->npc_type[lum_npc], osrs_world_pack_tile(3223, 3218, 0));
    uint32_t qk = q_npc - w->s->npc_spawn_count;
    w->owned_until[qk] = w->tick + 100;
    CHECK("timed quest owned_until has owned_superior == 0", w->owned_superior[qk] == 0);
    a->slayer.task = 0;
    uint32_t xp0 = a->p.xp_tenths[OSRS_SKILL_SLAYER];
    world_slayer_kill(w, 0, q_npc, w->combat.npc[q_npc].def);
    CHECK("timed quest owned_until does not grant off-task superior XP", a->p.xp_tenths[OSRS_SKILL_SLAYER] == xp0);

    /* Cancel & Block zero s->count */
    a->slayer.task = task;
    a->slayer.master = 1;
    a->slayer.count = 42;
    a->slayer.points = 500;
    WorldTarget bt = {.kind = WORLD_TARGET_IF, .type = WORLD_MODAL_SLAYER, .handle = WORLD_SLAYER_E_CANCEL};
    world_slayer_button(w, 0, &bt);
    CHECK("cancel zeroes s->count", a->slayer.task == 0 && a->slayer.count == 0);

    a->slayer.task = task;
    a->slayer.master = 1;
    a->slayer.count = 37;
    a->quest->v[OSRS_QUEST_VARP_QP] = 200;
    bt.handle = WORLD_SLAYER_E_BLOCK;
    world_slayer_button(w, 0, &bt);
    CHECK("block zeroes s->count", a->slayer.task == 0 && a->slayer.count == 0 && a->slayer.blocked[0] == task);

    sim_free(s);
}

/* 6. Hunter dead-NPC catch + trap max */
static void test_hunter_fixes(void) {
    printf("6. hunter fixes (trap max + dead NPC catch)\n");
    Sim* s = sim_new(1, 61);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);
    a->p.current[OSRS_SKILL_HUNTER] = 1;
    CHECK("hunter lv 1 -> 1 trap", wht_trap_max(w, a) == 1);
    a->p.current[OSRS_SKILL_HUNTER] = 19;
    CHECK("hunter lv 19 -> 1 trap", wht_trap_max(w, a) == 1);
    a->p.current[OSRS_SKILL_HUNTER] = 20;
    CHECK("hunter lv 20 -> 2 traps", wht_trap_max(w, a) == 2);
    a->p.current[OSRS_SKILL_HUNTER] = 40;
    CHECK("hunter lv 40 -> 3 traps", wht_trap_max(w, a) == 3);
    a->p.current[OSRS_SKILL_HUNTER] = 80;
    CHECK("hunter lv 80 -> 5 traps", wht_trap_max(w, a) == 5);

    /* Dead NPC in WHT_CATCHING fails trap cleanly instead of catching/double-despawning */
    WhtWorld* h = w->skill->other->hunt;
    uint32_t sp = h->ix->creatures[0][0].spawn;
    uint16_t row = h->ix->creatures[0][0].row;
    uint32_t tile = osrs_world_pack_tile(3222, 3219, 0);
    h->traps[0] = (WhtTrap){
        .src = world_loc_add(w, h->ix->def[0][WHT_LOC_SET], tile, WHT_SHAPE_ANGLE, 0),
        .tile = tile, .due = w->tick, .npc = sp, .row = row, .owner = 0, .kind = 0, .state = WHT_CATCHING
    };
    h->n = 1;
    w->npcs[sp].mode = WORLD_NPC_DEAD;
    a->p.current[OSRS_SKILL_HUNTER] = 99;
    wht_world_tick(w, h);
    CHECK("dead NPC in WHT_CATCHING fails trap instead of catching", h->traps[0].state == WHT_FAILED);

    sim_free(s);
}

/* 7. Stale vars, full Trident, Tanzanite/Magma helm, Farming note/spade, Death partial reclaim, fresh login */
static void test_misc_sim_fixes(void) {
    printf("7. vars, full trident, helms, farming, reclaims, fresh login\n");
    Sim* s = sim_new(1, 71);
    World* w = s->w;
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);

    /* 7a. Stale vars zeroed on bank deposit & worn takeoff & inv del */
    uint16_t bp = WORLD_BLOWPIPE_OBJ;
    uint32_t bp_v = world_bp_vars(1, 100, 1000);
    int sl = osrs_obj_inv_put(&a->inv, bp, bp_v);
    WorldBank* b = &s->e.banks[0];
    CHECK("wb_deposit clears inv vars", wb_deposit(b, &a->inv, sl, 1) == WB_OK && a->inv.vars[sl] == 0);
    osrs_obj_inv_put(&a->inv, bp, bp_v);
    CHECK("wb_deposit_inventory clears inv vars", wb_deposit_inventory(b, &a->inv) == WB_OK && a->inv.vars[0] == 0);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = bp, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1, a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = bp_v;
    CHECK("osrs_obj_worn_take_off clears worn vars", osrs_obj_worn_take_off(&a->inv, &a->worn, OSRS_WEARPOS_RIGHT_HAND, -1) && a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] == 0);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = bp, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1, a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = bp_v;
    CHECK("wb_deposit_worn clears worn vars", wb_deposit_worn(b, &a->worn) == WB_OK && a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] == 0);

    /* 7b. world_charge_form_obj emits r->full (11905) at max charges for Trident of the seas */
    const WorldChargeObj* tc = world_charge_obj(11907);
    assert(tc != NULL);
    const WorldChargeRow* tr = world_charge_row(tc);
    CHECK("trident_of_the_seas at max charges emits full obj 11905", world_charge_form_obj(tr, tr->max) == 11905);
    CHECK("trident_of_the_seas below max emits charged obj 11907", world_charge_form_obj(tr, tr->max - 1) == 11907);
    CHECK("trident_of_the_seas at 0 emits uncharged obj 11908", world_charge_form_obj(tr, 0) == 11908);

    /* 7c. world_toxin_helm includes Tanzanite (13197) and Magma (13199) */
    a->worn.obj[OSRS_WEARPOS_HAT] = WORLD_SERPENTINE_HELM_OBJ;
    CHECK("serpentine helm immune", world_toxin_helm(a) == 1);
    a->worn.obj[OSRS_WEARPOS_HAT] = 13197;
    CHECK("tanzanite helm immune", world_toxin_helm(a) == 1);
    world_toxin_venom_agent(w, 0);
    CHECK("tanzanite helm blocks venom", a->c.toxin == WORLD_TOXIN_NONE);
    a->worn.obj[OSRS_WEARPOS_HAT] = 13199;
    CHECK("magma helm immune", world_toxin_helm(a) == 1);
    world_toxin_poison_agent(w, 0, 20);
    CHECK("magma helm blocks poison", a->c.toxin == WORLD_TOXIN_NONE);
    a->worn.obj[OSRS_WEARPOS_HAT] = OSRS_OBJ_NONE;

    /* 7d. Farming wfm_note checks stack overflow before deleting produce */
    osrs_obj_inv_clear(&a->inv);
    uint16_t potato = fx_normal_obj("potato");
    uint16_t potato_note = osrs_obj_cert_link(potato);
    w_inv_add(w, 0, potato_note, OSRS_OBJ_STACK_LIMIT - 1);
    w_inv_add(w, 0, potato, 3);
    WorldTarget nt = {.use_obj = potato};
    wfm_note(w, 0, &nt);
    CHECK("wfm_note refuses overflow without deleting produce",
          w_inv_count(w, 0, potato) == 3 && w_inv_count(w, 0, potato_note) == OSRS_OBJ_STACK_LIMIT - 1 && a->message == WORLD_MSG_INVENTORY_FULL);

    /* 7e. Death partial reclaim does not double-count reclaims */
    osrs_obj_inv_clear(&a->inv);
    uint16_t sw = fx_normal_obj("bronze_sword");
    for (int k = 0; k < 27; k++) w_inv_add(w, 0, sw, 1); /* 1 free slot */
    w->combat.has_grave = 1;
    WorldGrave* g = &w->combat.graves[0];
    g->tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    g->expire_tick = w->tick + 1000;
    g->n = 2;
    g->obj[0] = sw, g->count[0] = 1;
    g->obj[1] = bp, g->count[1] = 1, g->vars[1] = bp_v;
    g->inv_slot[0] = 1, g->inv_slot[1] = 12;
    w->combat.offices[0].coffer = WORLD_GRAVE_FEE_CAP;
    w->tally[0].reclaims = 0;
    CHECK("partial grave loot succeeds", w_grave_loot(w, 0) == WORLD_RECLAIM_OK);
    CHECK("partial grave loot does NOT increment reclaims", g->n == 1 && w->tally[0].reclaims == 0);
    CHECK("partial loot keeps the displaced item's position and charges",
          g->obj[0] == bp && g->vars[0] == bp_v && g->inv_slot[0] == 12 && a->inv.obj[27] == sw);
    CHECK("full bag cannot claim success or spend credit",
          w_grave_loot(w, 0) == WORLD_RECLAIM_NOTHING && w->combat.offices[0].coffer == WORLD_GRAVE_FEE_CAP && g->n == 1);
    osrs_obj_inv_clear(&a->inv);
    CHECK("final grave loot empties grave and increments reclaims once",
          w_grave_loot(w, 0) == WORLD_RECLAIM_OK && g->n == 0 && w->tally[0].reclaims == 1);
    CHECK("charged item returns to the original slot", a->inv.obj[11] == bp && a->inv.vars[11] == bp_v && a->inv.count[11] == 1);

    osrs_obj_inv_clear(&a->inv);
    CHECK("occupy an original position", w_inv_add(w, 0, sw, 1));
    g->n = 2;
    g->obj[0] = potato, g->count[0] = 1, g->vars[0] = 0, g->inv_slot[0] = 1;
    g->obj[1] = potato_note, g->count[1] = 3, g->vars[1] = 0, g->inv_slot[1] = 2;
    CHECK("displaced loot does not clobber held items or steal the next item's original slot",
          w_grave_loot(w, 0) == WORLD_RECLAIM_OK && a->inv.obj[0] == sw && a->inv.obj[1] == potato_note &&
              a->inv.count[1] == 3 && a->inv.obj[2] == potato);

    /* 7f. Fresh login returns to the walkable post-tutorial spawn. */
    WorldAccount fresh = world_account_fresh();
    WorldBank bk;
    wb_clear(&bk);
    world_account_login(w, 0, &fresh, &bk);
    CHECK("fresh login starts in Lumbridge", a->p.x == WORLD_ENV_SPAWN_X && a->p.y == WORLD_ENV_SPAWN_Y && a->plane == WORLD_ENV_SPAWN_PLANE);
    CHECK("fresh spawn is walkable", !(osrs_world_flags(&S, a->p.x, a->p.y, a->plane) & OSRS_WORLD_FLOOR_BLOCKED));
    CHECK("fresh login defaults to WORLD_MOVE_RUN", w->agents[0].move_speed == WORLD_MOVE_RUN);

    sim_free(s);
}

/* 8. Part B invariants: grow-on-demand pools, active_npc_list == npc_active, npc_damaged */
static void test_part_b_invariants(void) {
    printf("8. Part B invariants (grow pools, active_npc_list, npc_damaged)\n");
    /* 8a. Grow-on-demand pools grow cleanly past initial small cap */
    Sim* s = sim_new(1, 81);
    World* w = s->w;
    CHECK("pools start small", w->overlay_cap == 16 && w->obj_cap == 256 && w->loc_delta_cap == 256 &&
          w->event_cap == 256 && w->combat.hero_cap == 64 && w->combat_event_cap == 64 && w->zone_bits == 8);
    uint32_t tile = osrs_world_pack_tile(3222, 3218, 0);
    uint16_t sw = fx_normal_obj("bronze_sword");
    for (int k = 0; k < 400; k++) world_obj_add(w, sw, 1, tile, 0, WORLD_NONE32, 100);
    CHECK("objs + events pools grew cleanly past 256", w->obj_cap >= 512 && w->event_cap >= 512 && w->obj_used == 400);
    for (int k = 0; k < 100; k++) world_combat_event(w, WORLD_EVENT_HIT, 0, 1, 1, WORLD_SWING_WEAPON, 0, 0);
    CHECK("combat_events pool grew cleanly past 64", w->combat_event_cap >= 128 && w->combat_event_n == 100);

    /* 8b. active_npc_list strictly sorted and bit-identical to npc_active */
    world_agent_place(w, 0, 3222, 3218, 0);
    sim_step_noop(s, 5);
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < w->npc_count; i++) {
        if (!world_npc_active(w, i)) continue;
        CHECK("active_npc_list matches npc_active bit-for-bit in ascending order",
              cnt < w->active_npc_count && w->active_npc_list[cnt] == i);
        cnt++;
    }
    CHECK("active_npc_count exact match", cnt == w->active_npc_count && cnt > 0);

    /* 8c. npc_damaged tracks HP < max vs full HP */
    uint32_t target = WORLD_NONE32;
    for (uint32_t idx = 0; idx < w->active_npc_count; idx++) {
        uint32_t i = w->active_npc_list[idx];
        if (w->combat.npc[i].def != WORLD_NONE16 && OSRS_NPC_DEFS[w->combat.npc[i].def].hp >= 5) {
            target = i;
            break;
        }
    }
    assert(target != WORLD_NONE32);
    CHECK("full-HP NPC has npc_damaged == 0", world_npc_damaged(w, target) == 0);
    w->combat.npc[target].hp = 1;
    world_npc_damaged_sync(w, target);
    CHECK("damaged NPC has npc_damaged == 1", world_npc_damaged(w, target) == 1);
    w->combat.npc[target].hp = OSRS_NPC_DEFS[w->combat.npc[target].def].hp;
    world_npc_damaged_sync(w, target);
    CHECK("healed NPC clears npc_damaged == 0", world_npc_damaged(w, target) == 0);

    sim_free(s);
}

int main(int argc, char** argv) {
    sim_open(argc > 1 ? argv[1] : osrs_world_bin_path());

    test_ge_fixes();
    test_cross_life_boss_cleanup();
    test_safe_death_combat_clear();
    test_sawmill_buy_all();
    test_slayer_fixes();
    test_hunter_fixes();
    test_misc_sim_fixes();
    test_part_b_invariants();

    sim_close();
    return osrs_test_summary();
}
