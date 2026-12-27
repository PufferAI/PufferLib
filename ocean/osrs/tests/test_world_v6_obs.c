/* Regression suite for v6 obs, action-space, and mask invariants in world_obs.h. */
#include "ocean/osrs/tests/world_heads_fixture.h"

static void reset_agent(int x, int y, int plane) {
    osrs_obj_inv_clear(&AG->inv);
    for (int k = 0; k < OSRS_WORN_SLOTS; k++) AG->worn.obj[k] = OSRS_OBJ_NONE, AG->worn.count[k] = 0;
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    AG->modal = WORLD_MODAL_NONE;
    AG->c.prayers = 0;
    AG->c.spec_obj = OSRS_OBJ_NONE;
    AG->c.pvn_last = 0;
    AG->c.pvp_last = 0;
    AG->c.in_n = 0;
    AG->ix = WORLD_NO_TARGET;
    AG->delay_state = WORLD_DELAY_NONE;
    AG->slayer.task = 0;
    AG->slayer.count = 0;
    AG->slayer.points = 0;
    AG->slayer.master = 0;
    AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
    AG->p.current[OSRS_SKILL_PRAYER] = AG->p.base[OSRS_SKILL_PRAYER];
    AG->p.run_energy = OSRS_RUN_ENERGY_FULL;
    AG->move_speed = WORLD_MOVE_WALK;
    wobs_invalidate(E->obs, 0);
    place_at(x, y, plane);
}

static uint16_t want_loc_def;
static int is_want_loc(uint32_t i, uint16_t def) {
    (void)i;
    return def == want_loc_def;
}

static int is_allotment_loc(uint32_t i, uint16_t def) {
    (void)i;
    return W->skill->other->ix->farm->def_type[def] == SKILL_PATCH_ALLOTMENT;
}

static int is_anvil_loc(uint32_t i, uint16_t def) {
    (void)i;
    return (W->skill->ix->def_facility[def] & SKILL_FACILITY_ANVIL) != 0;
}

static int is_tree_loc(uint32_t i, uint16_t def) {
    (void)i;
    uint8_t gid = E->obs->st->def_gather_id[def];
    return gid && SKILL_ROWS[E->obs->st->gather_rows[gid - 1]].skill == OSRS_SKILL_WOODCUTTING && SKILL_ROWS[E->obs->st->gather_rows[gid - 1]].level == 1;
}

static int is_closed_door_loc(uint32_t i, uint16_t def) {
    (void)i;
    return W->skill->other->ix->def_door[def] != 0xFFFF && !E->obs->st->loc_open_door[def];
}

static int is_poh_portal(uint32_t i, uint16_t def) {
    (void)i;
    return def == W->con->ix->portal_def;
}

static uint32_t find_npc_id(uint16_t npc_id, int near_x, int near_y) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        if (W->s->npc_spawns[i].npc != npc_id || W->npcs[i].plane != 0) continue;
        int d = cheb(W->npcs[i].x, W->npcs[i].y, near_x, near_y);
        if (d < best_d) best = i, best_d = d;
    }
    return best;
}

static uint32_t find_npc_role(uint8_t role, int near_x, int near_y) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        if (W->npcs[i].plane != 0) continue;
        uint16_t npc = W->s->npc_spawns[i].npc;
        int ok = 0;
        for (int op = 1; op <= WOBS_OPS; op++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, npc, (uint8_t)op);
            if (b && b->role == role) ok = 1;
        }
        if (!ok) continue;
        int d = cheb(W->npcs[i].x, W->npcs[i].y, near_x, near_y);
        if (d < best_d) best = i, best_d = d;
    }
    return best;
}

/* ---- Task 1: WHEAD_SIDE entropy dump ---- */

static void test_side_masks_and_cds(void) {
    reset_agent(3222, 3218, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_PRAYER, 10);
    tick();

    /* Prayer masked out of combat */
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "prayer ON masked out of combat");
    CHECK(obs()[WOBS_EXT_FLAGS + 3] == 0, "prayer_combat_ok flag 0 out of combat");

    /* Prayer unmasked in combat, symmetric WOBS_PRAYER_CD (16t) on both ON and OFF */
    AG->c.pvn_last = W->tick;
    tick();
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "prayer ON unmasked in combat");
    CHECK(obs()[WOBS_EXT_FLAGS + 3] == 255, "prayer_combat_ok flag 255 in combat");
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    tick();
    CHECK(AG->c.prayers & (1u << OSRS_PRAYER_THICK_SKIN), "Thick Skin turned ON");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "active prayer OFF blocked during symmetric prayer cooldown");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_BURST_OF_STRENGTH], "other prayer ON blocked by 16t prayer cooldown");
    ticks(WOBS_PRAYER_CD);
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "active prayer OFF unmasked after WOBS_PRAYER_CD");
    act[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    tick();
    CHECK(!(AG->c.prayers & (1u << OSRS_PRAYER_THICK_SKIN)), "Thick Skin turned OFF after cooldown");
    AG->c.pvn_last = W->tick;
    tick();
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "re-enabling prayer blocked during 16t OFF cooldown");
    ticks(WOBS_PRAYER_CD);
    AG->c.pvn_last = W->tick;
    tick();
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN], "prayer ON unmasked after WOBS_PRAYER_CD");

    /* Run OFF masked, Run ON requires >= 20%% energy and respects WOBS_SIDE_CD (64t) */
    AG->move_speed = WORLD_MOVE_WALK;
    AG->p.run_energy = 1500;
    tick();
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_RUN], "run ON masked below 20%% energy");
    AG->p.run_energy = 2000;
    tick();
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_RUN], "run ON unmasked at >= 20%% energy");
    act[WHEAD_SIDE] = WACT_SIDE_RUN;
    tick();
    CHECK(AG->move_speed == WORLD_MOVE_RUN, "run toggled ON");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_RUN], "turning run OFF is masked");
    AG->move_speed = WORLD_MOVE_WALK;
    tick();
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_RUN], "run ON masked during 64t WOBS_SIDE_CD");
    ticks(WOBS_SIDE_CD);
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_RUN], "run ON unmasked after 64t WOBS_SIDE_CD");

    /* RETALIATE & STYLE 64t cooldown */
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_RETALIATE], "retaliate initially unmasked");
    act[WHEAD_SIDE] = WACT_SIDE_RETALIATE;
    tick();
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_RETALIATE], "retaliate masked during 64t WOBS_SIDE_CD");
    ticks(WOBS_SIDE_CD - 2);
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_RETALIATE], "retaliate still masked at 63t");
    ticks(2);
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_RETALIATE], "retaliate unmasked after 64t");

    int alt_style = mask()[WMASK_SIDE + WACT_SIDE_STYLE + 1] ? 1 : 0;
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_STYLE + alt_style], "alternate style unmasked");
    act[WHEAD_SIDE] = WACT_SIDE_STYLE + alt_style;
    tick();
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_STYLE + 0] && !mask()[WMASK_SIDE + WACT_SIDE_STYLE + 1], "all styles masked during 64t WOBS_SIDE_CD");
    ticks(WOBS_SIDE_CD);
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_STYLE + (alt_style ? 0 : 1)], "style unmasked after 64t");

    /* Modal and delay mask ALL WHEAD_SIDE (1..WACT_SIDE-1) */
    AG->c.pvn_last = W->tick;
    AG->modal = WORLD_MODAL_BANK;
    tick();
    int any_side_modal = 0;
    for (int k = 1; k < WACT_SIDE; k++) any_side_modal |= E->agents[0].action_mask[WMASK_SIDE + k];
    CHECK(!any_side_modal, "modal_open masks all non-noop WHEAD_SIDE classes");
    AG->modal = WORLD_MODAL_NONE;
    w_delay(W, 0, 5, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
    wobs_write(W, E->obs, 0, 0, E->agents[0].observations, E->agents[0].action_mask);
    int any_side_delay = 0;
    for (int k = 1; k < WACT_SIDE; k++) any_side_delay |= E->agents[0].action_mask[WMASK_SIDE + k];
    CHECK(!any_side_delay, "delay_drawn masks all non-noop WHEAD_SIDE classes");
    ticks(8);
}

/* ---- Task 2: WACT_INV_USE spam & delay leak ---- */

static void test_inv_use_fixes(void) {
    reset_agent(3222, 3218, 0);
    uint16_t logs = obj_named("logs"), tinder = obj_named("tinderbox"), knife = obj_named("knife");
    uint16_t guam = obj_named("guam_leaf"), vial = obj_named("vial_water");

    /* Canonical first slot only for duplicate inv items */
    osrs_obj_inv_add(&AG->inv, logs, 1);
    osrs_obj_inv_add(&AG->inv, logs, 1);
    osrs_obj_inv_add(&AG->inv, logs, 1);
    osrs_obj_inv_add(&AG->inv, tinder, 1);
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + 0], "canonical first log slot 0 unmasked in WACT_INV_USE");
    CHECK(!mask()[WMASK_INV + WACT_INV_USE + 1] && !mask()[WMASK_INV + WACT_INV_USE + 2], "duplicate log slots 1,2 masked in WACT_INV_USE");
    CHECK(mask()[WMASK_INV + WACT_INV_USE + 3], "tinderbox unmasked in WACT_INV_USE");

    /* delay_drawn clears WACT_INV_USE (keeps only deselect when sel == WOBS_SEL_ITEM) */
    w_delay(W, 0, 3, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
    wobs_write(W, E->obs, 0, 0, E->agents[0].observations, E->agents[0].action_mask);
    int any_use_delay = 0;
    for (int i = 0; i < WOBS_INV; i++) any_use_delay |= E->agents[0].action_mask[WMASK_INV + WACT_INV_USE + i];
    CHECK(!any_use_delay, "delay_drawn clears all WACT_INV_USE when nothing selected");
    ticks(5);

    act[WHEAD_INV] = WACT_INV_USE + 3;
    tick();
    CHECK(OA->sel == WOBS_SEL_ITEM && OA->sel_slot == 3, "tinderbox selected");
    w_delay(W, 0, 3, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
    wobs_write(W, E->obs, 0, 0, E->agents[0].observations, E->agents[0].action_mask);
    CHECK(E->agents[0].action_mask[WMASK_INV + WACT_INV_USE + 3], "delay_drawn keeps deselect for selected item");
    CHECK(!E->agents[0].action_mask[WMASK_INV + WACT_INV_USE + 0], "delay_drawn clears non-selected WACT_INV_USE targets");
    ticks(5);
    act[WHEAD_INV] = WACT_INV_USE + 3;
    tick();

    /* Walking cancels a client selection, not the item's availability. */
    osrs_obj_inv_add(&AG->inv, knife, 1);
    tick();
    int ks = inv_slot(knife);
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks], "knife initially usable on logs");
    act[WHEAD_INV] = WACT_INV_USE + ks;
    tick();
    CHECK(OA->sel == WOBS_SEL_ITEM, "knife selected");
    int walk_c = 0;
    for (int c = WACT_WALK; c < WACT_WALK + WOBS_GRID * WOBS_GRID && !walk_c; c++)
        if (mask()[WMASK_PRIMARY + c]) walk_c = c;
    act[WHEAD_PRIMARY] = walk_c;
    tick();
    CHECK(OA->sel == WOBS_SEL_NONE, "walk cancelled item selection");
    CHECK(mask()[WMASK_INV + WACT_INV_USE + ks] && mask()[WMASK_INV + WACT_INV_USE + 3], "knife and tinderbox usable immediately after walking");
    act[WHEAD_INV] = WACT_INV_USE + ks;
    tick();
    CHECK(OA->sel == WOBS_SEL_ITEM && mask()[WMASK_INV + WACT_INV_USE], "reselected knife can target logs");

    /* wsk_refusal on WSK_S_HELD (Herblore quest unlock + level) */
    reset_agent(3222, 3218, 0);
    osrs_obj_inv_add(&AG->inv, guam, 1);
    osrs_obj_inv_add(&AG->inv, vial, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_HERBLORE, 3);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].var, 0);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!mask()[WMASK_INV + WACT_INV_USE + inv_slot(guam)], "guam_leaf masked before Druidic Ritual unlock");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].var,
                       OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE].min);
    world_skill_set_level(&AG->p, OSRS_SKILL_HERBLORE, 1);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!mask()[WMASK_INV + WACT_INV_USE + inv_slot(guam)], "guam_leaf masked at Herblore 1 (needs 3)");
    world_skill_set_level(&AG->p, OSRS_SKILL_HERBLORE, 3);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + inv_slot(guam)], "guam_leaf unmasked with Druidic Ritual + Herblore 3");

    /* Ruins exact talisman only (no ~0ull bloom) */
    want_loc_def = osrs_world_def_of_cache_id(W->s, SKILL_RUINS[0].ruins_loc);
    WorldLoc ruins = nearest_loc(2985, 3292, 0, is_want_loc);
    CHECK(ruins.src != WORLD_NONE32, "found Air Ruins");
    reset_agent(2985, 3292, 0);
    place_by_loc(ruins, 3);
    uint16_t air_tal = SKILL_RUINS[0].talisman, water_tal = SKILL_RUINS[1].talisman;
    osrs_obj_inv_add(&AG->inv, water_tal, 1);
    osrs_obj_inv_add(&AG->inv, logs, WOBS_INV - 2);
    osrs_obj_inv_add(&AG->inv, air_tal, 1);
    take_all(logs);
    osrs_obj_inv_add(&AG->inv, logs, 1);
    tick();
    CHECK(inv_slot(air_tal) == WOBS_INV - 1 && mask()[WMASK_INV + WACT_INV_USE + WOBS_INV - 1],
          "air talisman in the last slot of a sparse inventory unmasked by Air Ruins");
    CHECK(!mask()[WMASK_INV + WACT_INV_USE + inv_slot(water_tal)], "water talisman masked by Air Ruins (exact entry)");
    CHECK(!mask()[WMASK_INV + WACT_INV_USE + inv_slot(logs)], "logs masked by Air Ruins (no ~0ull bloom)");
    CHECK(select_item(air_tal) && loc_class(ruins, 1), "selecting the last slot exposes Use on Air Ruins");
    take_all(air_tal);
    tick();
    CHECK(!obs()[WOBS_SEL_AT] && !mask()[WMASK_INV + WACT_INV_USE + WOBS_INV - 1],
          "removing the selected talisman clears its slot and selection");
}

/* ---- Task 3: Skill, entity & modal masks ---- */

static void test_magic_autocast_and_home_tele(void) {
    reset_agent(3222, 3218, 0);
    uint16_t staff = obj_named("staff_of_air"), mind = obj_named("mindrune"), fire = obj_named("firerune");
    int home_k = -1, wind_k = -1, fire_k = -1, enchant_k = -1;
    for (int k = 0; k < WOBS_SPELLS; k++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][k];
        if (r == SKILL_NONE16) continue;
        if (SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_HOME) home_k = k;
        if (SKILL_ROWS[r].level == 1 && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_COMBAT) wind_k = k;
        if (SKILL_ROWS[r].level == 13 && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_COMBAT) fire_k = k;
        if (SKILL_ROWS[r].level == 7 && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_ITEM) enchant_k = k;
    }
    CHECK(home_k >= 0 && wind_k >= 0 && fire_k >= 0, "found Home Tele, Wind Strike, Fire Strike classes");

    int home = WMASK_SPELL + 1 + home_k;
    CHECK(mask()[home], "Home Teleport legal at Lumbridge");
    AG->action_delay = W->tick + 3;
    tick();
    CHECK(!mask()[home], "skilling clock still pending on receipt");
    tick();
    CHECK(mask()[home] && w_action_clock(W, 0) == WORLD_ACTION_PENDING, "skilling clock due on receipt");

    place_at(3087, 3530, 0); /* Low Wilderness: leaving clears Tele Block. */
    AG->c.teleblock_end = W->tick + 3 + WORLD_TELE_BLOCK_IMMUNE;
    tick();
    CHECK(!mask()[home], "teleblock still active on receipt");
    tick();
    CHECK(mask()[home] && world_teleblocked(AG, W->tick), "teleblock ends on receipt");
    place_at(3222, 3218, 0);

    AG->c.pvn_last = W->tick;
    ticks(SKILL_COMBAT_ACTIVE_TICKS - 1);
    CHECK(!mask()[home], "last inclusive combat tick still blocks Home Teleport on receipt");
    tick();
    CHECK(mask()[home] && wso_home_refusal(W, 0) == WORLD_MSG_CANT_NOW, "combat lock expires on receipt");

    /* Backdate the landing so its uint32_t deadline falls three ticks ahead. */
    AG->home_landed = W->tick + 3 - SKILL_HOME_TELEPORT_COOLDOWN;
    tick();
    CHECK(!mask()[home], "home cooldown still active on receipt");
    tick();
    CHECK(mask()[home] && wso_home_refusal(W, 0) == WORLD_MSG_COOLDOWN, "home cooldown ends on receipt");
    act[WHEAD_SPELL] = 1 + home_k;
    tick();
    CHECK(wso_queued(AG, WSO_S_HOME_STAGE), "Home Teleport starts in Lumbridge on first legal tick");
    ticks(SKILL_HOME_TELEPORT_LAND);
    CHECK(AG->home_landed == W->tick, "Home Teleport landed on the scheduled tick");
    AG->home_landed = WORLD_NONE32;
    place_at(3164, 3487, 0);
    CHECK(mask()[home], "Home Teleport legal at GE");

    /* Autocast gated on >= 1 held autocastable spell, and spells gated on wso_book_held */
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 1);
    osrs_obj_inv_add(&AG->inv, staff, 1);
    tick();
    act[WHEAD_EQUIP] = 1 + inv_slot(staff);
    tick();
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_AUTOCAST], "WACT_SIDE_AUTOCAST masked with staff but 0 castable runes");
    CHECK(!mask()[WMASK_SIDE + WACT_SIDE_AUTOCAST_DEFENSIVE], "WACT_SIDE_AUTOCAST_DEFENSIVE masked with 0 castable runes");

    osrs_obj_inv_add(&AG->inv, mind, 10);
    tick();
    CHECK(mask()[WMASK_SIDE + WACT_SIDE_AUTOCAST], "WACT_SIDE_AUTOCAST unmasked once Wind Strike runes held");
    act[WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
    tick();
    CHECK(mask()[WMASK_SPELL + 1 + wind_k], "Wind Strike unmasked in autocast picker");
    CHECK(!mask()[WMASK_SPELL + 1 + fire_k], "Fire Strike masked in autocast picker at Magic 1 / no fire runes");
    act[WHEAD_SPELL] = 1 + wind_k;
    tick();

    /* Level change marks oa->book_stale = 1 (test with Varrock Teleport: castable anywhere without NPC) */
    int vtele_k = -1;
    for (int k = 0; k < WOBS_SPELLS; k++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][k];
        if (r != SKILL_NONE16 && SKILL_ROWS[r].level == 25 && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_TELEPORT) vtele_k = k;
    }
    CHECK(vtele_k >= 0, "found Varrock Teleport");
    osrs_obj_inv_add(&AG->inv, fire, 10);
    osrs_obj_inv_add(&AG->inv, obj_named("lawrune"), 5);
    tick();
    CHECK(!mask()[WMASK_SPELL + 1 + vtele_k], "Varrock Teleport masked at Magic 1");
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 25);
    tick();
    CHECK(mask()[WMASK_SPELL + 1 + vtele_k], "Varrock Teleport immediately unmasked after Magic level change (book_stale=1)");

    /* Losing the last target prevents a new selection, but an existing selection can still be cancelled. */
    uint16_t ring = obj_named("sapphire_ring");
    osrs_obj_inv_add(&AG->inv, obj_named("cosmicrune"), 1);
    osrs_obj_inv_add(&AG->inv, obj_named("waterrune"), 1);
    tick();
    int enchant = WMASK_SPELL + 1 + enchant_k;
    CHECK(enchant_k >= 0 && !mask()[enchant], "Lvl-1 Enchant needs an item as well as runes");
    osrs_obj_inv_add(&AG->inv, ring, 1);
    tick();
    CHECK(mask()[enchant], "adding a sapphire ring enables Lvl-1 Enchant");
    act[WHEAD_SPELL] = 1 + enchant_k;
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + inv_slot(ring)] && !mask()[WMASK_SPELL + 1 + vtele_k],
          "selecting Enchant exposes the ring and hides other spells");
    take_all(ring);
    tick();
    CHECK(mask()[enchant] && obs()[WOBS_SEL_AT] == 255, "Enchant still offers Cancel after losing the target");
    act[WHEAD_SPELL] = 1 + enchant_k;
    tick();
    CHECK(!mask()[enchant] && mask()[WMASK_SPELL + 1 + vtele_k] && !obs()[WOBS_SEL_AT],
          "cancelling restores the spellbook without the targetless spell");
}

static void test_farming_and_facilities(void) {
    /* Farming WOBS_LF_FARM + WSO_USE_FARM */
    WorldLoc patch = nearest_loc(3055, 3307, 0, is_allotment_loc);
    CHECK(patch.src != WORLD_NONE32, "found Falador allotment");
    reset_agent(3055, 3307, 0);
    place_by_loc(patch, 3);
    WorldTarget pt_t = {.tile = patch.tile, .type = patch.def, .kind = WORLD_TARGET_LOC, .shape_angle = patch.shape_angle};
    WfmWorld* fm = W->skill->other->farm;
    uint32_t pidx = wfm_patch_of(W, fm->ix, &pt_t);
    WfmPatch* pt = wfm_touch(W, fm, 0, pidx);
    pt->state = WFM_WEEDS; pt->weeds = 3;
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!loc_class(patch, 1), "weedy patch op 1 masked without rake");
    osrs_obj_inv_add(&AG->inv, SKILL_FARM_RAKE, 1);
    tick();
    CHECK(loc_class(patch, 1) != 0, "weedy patch op 1 unmasked with rake");

    pt->state = WFM_WEEDS; pt->weeds = 0;
    uint16_t seed = obj_named("potato_seed");
    osrs_obj_inv_add(&AG->inv, seed, 3);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!loc_class(patch, 1), "empty weeded patch op 1 masked");
    CHECK(!mask()[WMASK_INV + WACT_INV_USE + inv_slot(seed)], "potato_seed use masked without dibber");
    osrs_obj_inv_add(&AG->inv, SKILL_FARM_DIBBER, 1);
    tick();
    CHECK(mask()[WMASK_INV + WACT_INV_USE + inv_slot(seed)], "potato_seed use unmasked with dibber");

    pt->state = WFM_GROWN; pt->weeds = 0; pt->crop = (uint8_t)(SKILL_ROWS[wfm_plant_row(SKILL_PATCH_ALLOTMENT, seed)].aux + 1); pt->count = 3;
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!loc_class(patch, 1), "grown allotment harvest op 1 masked without spade");
    osrs_obj_inv_add(&AG->inv, SKILL_FARM_SPADE, 1);
    tick();
    CHECK(loc_class(patch, 1) != 0, "grown allotment harvest op 1 unmasked with spade");

    /* Facilities wsk_refusal (anvil requires hammer + bronze bar) */
    WorldLoc anvil = nearest_loc(3188, 3426, 0, is_anvil_loc);
    CHECK(anvil.src != WORLD_NONE32, "found Varrock anvil");
    reset_agent(3188, 3426, 0);
    place_by_loc(anvil, 3);
    uint16_t bar = obj_named("bronze_bar"), hammer = obj_named("hammer");
    osrs_obj_inv_add(&AG->inv, bar, 1);
    tick();
    CHECK(!loc_any_class(anvil), "anvil op masked with bronze bar but no hammer");
    CHECK(!mask()[WMASK_INV + WACT_INV_USE + inv_slot(bar)], "use bronze bar on anvil masked without hammer");
    osrs_obj_inv_add(&AG->inv, hammer, 1);
    tick();
    CHECK(loc_any_class(anvil) != 0, "anvil op unmasked with bronze bar + hammer");
    CHECK(mask()[WMASK_INV + WACT_INV_USE + inv_slot(bar)], "use bronze bar on anvil unmasked with hammer");
}

static void test_ge_shops_slayer_poh_misc(void) {
    /* GE: search is independent of historical prices. Only confirmation requires sufficient escrow. */
    uint32_t banker = find_npc_role(WE_ROLE_COLLECT, 3165, 3489);
    CHECK(banker != WORLD_NONE32, "found GE banker with Collect op");
    reset_agent(3165, 3489, 0);
    place_at(W->npcs[banker].x, W->npcs[banker].y - 1, 0);
    int collect_op = 0;
    for (int op = 1; op <= WOBS_OPS; op++) {
        const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, W->s->npc_spawns[banker].npc, (uint8_t)op);
        if (b && b->role == WE_ROLE_COLLECT) collect_op = op;
    }
    CHECK(collect_op > 0, "banker has Collect op");
    CHECK(!npc_class(banker, collect_op), "GE Collect masked when ge_mask == 0");

    uint32_t clerk = find_npc_role(WE_ROLE_EXCHANGE, 3165, 3489);
    CHECK(clerk != WORLD_NONE32, "found GE clerk");
    place_at(W->npcs[clerk].x, W->npcs[clerk].y - 1, 0);
    memset(&E->econ.banks[0], 0, sizeof(E->econ.banks[0]));
    int ge_op = 0;
    for (int op = 1; op <= WOBS_OPS; op++) {
        const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, W->s->npc_spawns[clerk].npc, (uint8_t)op);
        if (b && b->role == WE_ROLE_EXCHANGE) ge_op = op;
    }
    CHECK(ge_op > 0, "GE clerk has Exchange op");
    act[WHEAD_PRIMARY] = npc_class(clerk, ge_op);
    UNTIL(AG->modal == WORLD_MODAL_GE, 15);
    CHECK(AG->modal == WORLD_MODAL_GE, "opened GE modal");
    CHECK(!mask()[WMASK_IFACE + WIF_GE + WOBS_GE_BUY], "WOBS_GE_BUY masked with 0 inv + 0 bank coins");

    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 5);
    tick();
    CHECK(mask()[WMASK_IFACE + WIF_GE + WOBS_GE_BUY], "WOBS_GE_BUY unmasked with 5 coins");
    act[WHEAD_IFACE] = WIF_GE + WOBS_GE_BUY;
    tick();
    act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_LETTER + 0;
    tick();
    CHECK(mask()[WMASK_IFACE + WIF_WIN] && !obs()[WOBS_MREC_AT + 2], "untraded item is searchable without a historical quote");
    act[WHEAD_IFACE] = WIF_WIN;
    tick();
    CHECK(!mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM] && !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_PRICE_GUIDE],
          "no implicit bid or guide before a first trade");
    act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_GE_PRICE;
    act[WHEAD_COUNT] = 1 + WE_AMT_10;
    tick();
    CHECK(E->econ.agents[0].setup_price == 10 && !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM], "cannot escrow more than 5 gp");
    act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_GE_PRICE;
    act[WHEAD_COUNT] = 1 + WE_AMT_5;
    tick();
    CHECK(mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM], "can bid the entire 5 gp balance");
    act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_GE_BACK;
    tick();

    /* Specialty shop vs General store */
    uint32_t bob = find_npc_id(10619, 3230, 3203);
    CHECK(bob != WORLD_NONE32, "found Bob's Brilliant Axes");
    reset_agent(3230, 3203, 0);
    place_at(W->npcs[bob].x, W->npcs[bob].y + 1, 0);
    int bob_trade = 0;
    for (int op = 1; op <= WOBS_OPS; op++)
        { const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, W->s->npc_spawns[bob].npc, (uint8_t)op); if (b && b->role == WE_ROLE_SHOP) bob_trade = op; }
    CHECK(bob_trade > 0, "Bob has shop op");
    CHECK(!npc_class(bob, bob_trade), "specialty shop Trade masked with 0 coins and 0 sellables");
    osrs_obj_inv_add(&AG->inv, obj_named("bronze_axe"), 1);
    tick();
    CHECK(npc_class(bob, bob_trade) != 0, "specialty shop Trade unmasked when holding item shop buys");
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 1);
    tick();
    CHECK(npc_class(bob, bob_trade) != 0, "specialty shop Trade unmasked when holding coins");

    /* Slayer Rewards & Assign masks */
    uint32_t turael = find_npc_id(WORLD_SLAYER_MASTERS[0].npc[0], 2931, 3536);
    CHECK(turael != WORLD_NONE32, "found Turael");
    reset_agent(2931, 3536, 0);
    AG->slayer.unlocks = 1ull << 14; /* I Wildy More Slayer (0-cost) already unlocked */
    place_at(W->npcs[turael].x, W->npcs[turael].y - 1, 0);
    CHECK(!npc_class(turael, 5), "Slayer Rewards masked at 0 points with no free unlocks or blocked tasks");
    CHECK(npc_class(turael, 3) != 0, "Slayer Assign unmasked with no task");
    AG->slayer.points = 10;
    AG->slayer.task = 1;
    AG->slayer.count = 15;
    AG->slayer.master = 1;
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(npc_class(turael, 5) != 0, "Slayer Rewards unmasked with points > 0");
    CHECK(!npc_class(turael, 3), "Turael Assign masked when already on a Turael task");
    AG->slayer.master = 2; /* non-Turael master -> Turael skip allowed */
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(npc_class(turael, 3) != 0, "Turael Assign unmasked on non-Turael task (Turael skip)");

    /* POH portal ops 2/3 before vs after owning house */
    WorldLoc portal = nearest_loc(2953, 3222, 0, is_poh_portal);
    CHECK(portal.src != WORLD_NONE32, "found Rimmington POH portal");
    reset_agent(2953, 3222, 0);
    place_by_loc(portal, 3);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_POH_OWNED].var, 0);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!loc_class(portal, 2) && !loc_class(portal, 3), "POH portal ops 2/3 masked when !wcn_owns_house");
    CHECK(obs()[WOBS_EXT_FLAGS + 0] == 0, "owns_house obs flag 0");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_POH_OWNED].var,
                       OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_POH_OWNED].min);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(loc_class(portal, 2) != 0 && loc_class(portal, 3) != 0, "POH portal ops 2/3 unmasked when wcn_owns_house");
    CHECK(obs()[WOBS_EXT_FLAGS + 0] == 255, "owns_house obs flag 255");

    /* Aubury Teleport before/after Rune Mysteries */
    uint32_t aubury = find_npc_id(2886, 3253, 3401);
    CHECK(aubury != WORLD_NONE32, "found Aubury");
    int tp_i = wso_teleporter(2886);
    reset_agent(3253, 3401, 0);
    place_at(W->npcs[aubury].x, W->npcs[aubury].y, 0);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_ESSENCE_MINE].var, 0);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(!npc_class(aubury, (int)SKILL_ESS_TELEPORTERS[tp_i].op), "Aubury Teleport masked before Rune Mysteries");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_ESSENCE_MINE].var,
                       OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_ESSENCE_MINE].min);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(npc_class(aubury, (int)SKILL_ESS_TELEPORTERS[tp_i].op) != 0, "Aubury Teleport unmasked after Rune Mysteries");

    /* Sheep Shear without/with shears */
    uint32_t sheep = WORLD_NONE32;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (W->npcs[i].plane == 0 && wso_shear_row(world_npc_type(W, i)) >= 0) { sheep = i; break; }
    CHECK(sheep != WORLD_NONE32, "found shearable sheep");
    reset_agent(W->npcs[sheep].x, W->npcs[sheep].y, 0);
    CHECK(!npc_class(sheep, 1), "Sheep Shear masked without shears");
    osrs_obj_inv_add(&AG->inv, SKILL_SHEARS_OBJ, 1);
    tick();
    CHECK(npc_class(sheep, 1) != 0, "Sheep Shear unmasked with shears");
}

static void test_eat_altar_fullinv_light_coins_door_equip(void) {
    /* WHEAD_EAT pure-heal gated on HP < base */
    reset_agent(3222, 3218, 0);
    uint16_t shrimps = obj_named("shrimp"), angler = obj_named("anglerfish");
    osrs_obj_inv_add(&AG->inv, shrimps, 1);
    osrs_obj_inv_add(&AG->inv, angler, 1);
    tick();
    CHECK(!mask()[WMASK_EAT + 1 + inv_slot(shrimps)], "pure-heal shrimps masked at full HP");
    CHECK(mask()[WMASK_EAT + 1 + inv_slot(angler)], "overheal anglerfish unmasked at full HP");
    AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS] - 1;
    tick();
    CHECK(mask()[WMASK_EAT + 1 + inv_slot(shrimps)], "pure-heal shrimps unmasked below full HP");

    /* Pray-at altar masked at full Prayer (+boost) */
    want_loc_def = osrs_world_def_of_cache_id(W->s, 409);
    WorldLoc altar = nearest_loc(3243, 3207, 0, is_want_loc);
    reset_agent(3243, 3207, 0);
    place_by_loc(altar, 3);
    CHECK(!loc_class(altar, 1), "Lumbridge altar masked at full Prayer");
    AG->p.current[OSRS_SKILL_PRAYER] = 0;
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(loc_class(altar, 1) != 0, "Lumbridge altar unmasked below full Prayer");

    /* Gather & Take at free_slots == 0 + Ground logs Light + Drop coins masked */
    WorldLoc tree = nearest_loc(3225, 3225, 0, is_tree_loc);
    CHECK(tree.src != WORLD_NONE32, "found normal tree");
    reset_agent(3225, 3225, 0);
    place_by_loc(tree, 3);
    uint16_t axe = obj_named("bronze_axe"), bones = obj_named("bones"), logs = obj_named("logs"), oak = obj_named("oak_logs");
    uint16_t tinder = obj_named("tinderbox");
    osrs_obj_inv_add(&AG->inv, axe, 1);
    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 100);
    tick();
    /* Drop coins masked */
    int coins_slot = inv_slot(WE_OBJ_COINS);
    int coins_drop_op = 0;
    for (int iop = 1; iop <= WOBS_OPS; iop++)
        if (wtab_kind(WORLD_ENV_OBJ_OPS[WE_OBJ_COINS], iop - 1) == WORLD_ENV_OBJ_VERB_DROP) coins_drop_op = iop;
    CHECK(coins_drop_op > 0 && !mask()[WMASK_INV + 1 + coins_slot * WOBS_OPS + coins_drop_op - 1], "Drop on coins (995) is masked");

    CHECK(loc_class(tree, 1) != 0, "tree Chop unmasked with free slots");
    while (osrs_obj_inv_free_slots(&AG->inv) > 0) osrs_obj_inv_add(&AG->inv, bones, 1);
    uint32_t here = osrs_world_pack_tile((uint32_t)AG->p.x, (uint32_t)AG->p.y, AG->plane);
    w_obj_add(W, bones, 1, here, 0, 0, 200);
    w_obj_add(W, WE_OBJ_COINS, 50, here, 0, 0, 200);
    w_obj_add(W, logs, 1, here, 0, 0, 200);
    w_obj_add(W, oak, 1, here, 0, 0, 200);
    tick();
    CHECK(!loc_class(tree, 1), "non-stackable Gather (tree Chop) masked when free_slots == 0");
    int take_bones = 0, take_coins = 0, light_logs = 0, light_oak = 0;
    for (int k = 0; k < OA->n_obj; k++) {
        if (OA->obj[k].obj == bones) take_bones = mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 2];
        if (OA->obj[k].obj == WE_OBJ_COINS) take_coins = mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 2];
        if (OA->obj[k].obj == logs) light_logs = mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 3];
        if (OA->obj[k].obj == oak) light_oak = mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 3];
    }
    CHECK(!take_bones, "Take non-stackable ground item masked when free_slots == 0");
    CHECK(take_coins, "Take stackable already-held ground coins unmasked when free_slots == 0");
    CHECK(!light_logs, "ground logs Light masked without tinderbox");

    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_add(&AG->inv, tinder, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_FIREMAKING, 1);
    tick();
    light_logs = light_oak = 0;
    for (int k = 0; k < OA->n_obj; k++) {
        if (OA->obj[k].obj == logs) light_logs = mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 3];
        if (OA->obj[k].obj == oak) light_oak = mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 3];
    }
    CHECK(light_logs, "ground logs Light unmasked with tinderbox + FM 1");
    CHECK(!light_oak, "ground oak logs Light masked at FM 1 (needs 15)");

    /* Open door Close masked */
    WorldLoc door = nearest_loc(3233, 3203, 0, is_closed_door_loc);
    CHECK(door.src != WORLD_NONE32, "found closed door near Lumbridge");
    reset_agent(3233, 3203, 0);
    place_by_loc(door, 2);
    int open_c = loc_class(door, 1);
    CHECK(open_c != 0, "closed door Open op 1 unmasked");
    act[WHEAD_PRIMARY] = open_c;
    ticks(4);
    int open_door_close_on = 0, saw_open_door = 0;
    for (int k = 0; k < OA->n_loc; k++) {
        if (E->obs->st->loc_open_door[OA->loc[k].def]) {
            saw_open_door = 1;
            open_door_close_on |= mask()[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS];
        }
    }
    CHECK(saw_open_door && !open_door_close_on, "open door Close op 1 is masked");

    /* WHEAD_EQUIP unequip cooldown (8t) + same-tick equip+drop collision suppressed */
    reset_agent(3222, 3218, 0);
    uint16_t sword = obj_named("bronze_sword");
    osrs_obj_inv_add(&AG->inv, sword, 1);
    tick();
    int sw_slot = inv_slot(sword);
    int sw_drop_op = 0;
    for (int iop = 1; iop <= WOBS_OPS; iop++)
        if (wtab_kind(WORLD_ENV_OBJ_OPS[sword], iop - 1) == WORLD_ENV_OBJ_VERB_DROP) sw_drop_op = iop;
    CHECK(sw_drop_op > 0, "sword has drop op");
    WtelVote before = E->tel[AI].inv;
    uint32_t choices = E->tel[AI].act[WTEL_DROP], drops = W->tally[AI].drops;
    act[WHEAD_EQUIP] = 1 + sw_slot;
    act[WHEAD_INV] = 1 + sw_slot * WOBS_OPS + sw_drop_op - 1;
    tick();
    CHECK(E->tel[AI].inv.votes == before.votes && E->tel[AI].inv.key == before.key, "suppressed drop attributed to an inventory slot");
    CHECK(E->tel[AI].act[WTEL_DROP] == choices + 1 && W->tally[AI].drops == drops, "drop chosen, not executed");
    CHECK(AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == sword && !osrs_obj_inv_count(&AG->inv, sword),
          "same-tick EQUIP + INV drop equips weapon instead of dropping it");
    int wep_gs = -1;
    for (int gs = 0; gs < WOBS_WORN; gs++)
        if (WORLD_GEAR_WEARPOS[gs] == OSRS_WEARPOS_RIGHT_HAND) wep_gs = gs;
    CHECK(wep_gs >= 0, "found weapon worn slot");
    CHECK(!mask()[WMASK_EQUIP + WACT_SLOT + wep_gs], "unequip masked during 8t WOBS_UNEQUIP_CD");
    ticks(WOBS_UNEQUIP_CD);
    CHECK(mask()[WMASK_EQUIP + WACT_SLOT + wep_gs], "unequip unmasked after WOBS_UNEQUIP_CD");
}

/* ---- Obs representation ---- */

static void test_looting_bag(void) {
    reset_agent(3222, 3218, 0);
    uint32_t tile = osrs_world_pack_tile(AG->p.x, AG->p.y, AG->plane);
    WorldBank* bank = &W->banks[AI];
    const uint16_t bag = WORLD_OBJ_LOOTING_BAG, open = WORLD_OBJ_LOOTING_BAG_OPEN;
    for (int i = 0; i < 2; i++) world_obj_add(W, bag, 1, tile, AI, WORLD_NONE32, WORLD_LOOT_DESPAWN_TICKS);
    tick();
    int take = WACT_OBJ + 2;
    CHECK(OA->n_obj >= 2 && OA->obj[0].obj == bag && OA->obj[1].obj == bag && mask()[WMASK_PRIMARY + take],
          "two unclaimed drops do not prevent taking the first bag");
    act[WHEAD_PRIMARY] = take;
    tick();
    CHECK(held(bag) == 1 && OA->n_obj && OA->obj[0].obj == bag && !mask()[WMASK_PRIMARY + take],
          "taking one bag locks the remaining drop");
    take_all(bag);
    tick();
    CHECK(mask()[WMASK_PRIMARY + take], "losing the bag restores Take");
    uint16_t pile = world_obj_find(W, tile, bag, AI);
    if (pile == WORLD_NONE16) world_abort("test: second bag missing");
    WorldTarget target = {.kind = WORLD_TARGET_OBJ, .handle = pile, .tile = tile, .type = bag, .op = 3, .gen = W->objs[pile].gen};
    if (wb_put(bank, open, 1) != WB_OK) world_abort("test: cannot bank open bag");
    world_script_obj_take(W, AI, &target);
    tick();
    CHECK(!held(bag) && world_target_valid(W, AI, &target) && !mask()[WMASK_PRIMARY + take],
          "bank-only change blocks a stale Take and refreshes the cached mask");
    wb_take(bank, wb_find(bank, open), 1, 1);
    tick();
    CHECK(mask()[WMASK_PRIMARY + take], "bank placeholder does not reserve a bag");

    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 33);
    CHECK(w_inv_add(W, AI, obj_named("airrune"), 2) && w_inv_add(W, AI, obj_named("lawrune"), 2), "Telekinetic Grab runes");
    int k = 0;
    while (k < WOBS_SPELLS && W->skill->other->ix->book[SKILL_BOOK_STANDARD][k] != WSO_BOOK_ON_OBJ) k++;
    if (k == WOBS_SPELLS) world_abort("test: missing Telekinetic Grab");
    tick();
    act[WHEAD_SPELL] = k + 1;
    tick();
    CHECK(OA->sel == WOBS_SEL_SPELL && mask()[WMASK_PRIMARY + WACT_OBJ], "unowned bag can be grabbed");
    CHECK(w_inv_add(W, AI, open, 1), "carry an open bag");
    tick();
    CHECK(!mask()[WMASK_PRIMARY + WACT_OBJ], "opening a bag does not permit grabbing another");
    take_all(open);
    tick();
    act[WHEAD_PRIMARY] = WACT_OBJ;
    tick();
    CHECK(held(obj_named("lawrune")) == 1, "grab in flight");
    if (wb_put(bank, bag, 1) != WB_OK) world_abort("test: cannot bank closed bag");
    ticks(4);
    CHECK(!held(bag) && world_target_valid(W, AI, &target), "Telekinetic Grab rechecks ownership at landing");
    wb_take(bank, wb_find(bank, bag), 1, 0);
    tick();
    act[WHEAD_PRIMARY] = take;
    tick();
    CHECK(held(bag) == 1 && world_obj_find(W, tile, bag, AI) == WORLD_NONE16, "replacement bag still obtainable after loss");
}

static void test_office_pages(void) {
    reset_agent(3222, 3218, 0);
    uint16_t sword = obj_named("bronze_sword"), bow = obj_named("shortbow");
    for (int k = 0; k < WOBS_WIN; k++) world_office_add(W, 0, sword, 1, 0);
    world_office_add(W, 0, bow, 1, 0);
    world_store_revalue(W, 0);
    w_open_modal(W, 0, WORLD_MODAL_OFFICE);
    tick();
    const uint8_t* h = obs() + WOBS_MH_AT;
    CHECK(WOBS_SIZE == 2024 && WMASK_SIZE == 1188 && WOBS_EXT_POS == WOBS_EXT_MODAL + 9, "checkpoint layout preserved");
    CHECK(obs()[WOBS_SELF_MODAL] == 255, "Office has a distinct scalar");
    for (int i = WOBS_EXT_MODAL; i < WOBS_EXT_POS; i++) CHECK(!obs()[i], "no legacy one-hot for Office");
    CHECK(h[WOBS_MH_PAGES] == 2 && !h[WOBS_MH_PAGE] && h[WOBS_MH_COUNT_LO] == WOBS_WIN + 1 &&
          window_slot(sword) == 0 && window_slot(bow) < 0, "first Office page");
    CHECK(mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_DOWN] && !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_UP] &&
          !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM], "only next page, no live grave");
    act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_PAGE_DOWN;
    tick();
    CHECK(h[WOBS_MH_PAGE] == 1 && window_slot(bow) == 0 && window_slot(sword) < 0 && mask()[WMASK_IFACE + WIF_WIN] &&
          !mask()[WMASK_IFACE + WIF_WIN + 1] && mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_UP] &&
          !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_DOWN], "last page clears unused rows and actions");
    act[WHEAD_IFACE] = WIF_WIN;
    tick();
    CHECK(held(bow) == 1 && !held(sword) && !h[WOBS_MH_PAGE] && h[WOBS_MH_PAGES] == 1 && window_slot(sword) == 0,
          "window index resolves to absolute slot, empty last page removed");
    CHECK(!mask()[WMASK_IFACE + WIF_INV + inv_slot(bow)] && !mask()[WMASK_COUNT + 1], "cheap item cannot be offered and COUNT is unused");
    act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
    tick();
    CHECK(AG->modal == WORLD_MODAL_NONE && !h[WOBS_MH_COUNT_LO] && window_slot(sword) < 0 && !mask()[WMASK_IFACE + WIF_WIN],
          "closing clears Office data and mask");
}

static void test_obs_representation(void) {
    CHECK(WOBS_EXT_AT == WOBS_QUEST_AT + 129, "WOBS_EXT_AT starts at trailing spare bytes of WOBS_QUEST_AT");
    CHECK(WOBS_EXT_NPC_CUE == WOBS_EXT_GRAVE_COMPASS + 3, "NPC cues follow the grave compass");
    CHECK(WOBS_EXT_END <= WOBS_GRID_AT && WOBS_GRID_AT - WOBS_EXT_END < 8 && WOBS_QUESTS % 8 == 0,
          "quest and extension bytes use only alignment padding before the grid");
    for (int d = -15; d <= 15; d++)
        CHECK(wobs_off_decode(wobs_off(d)) == d, "wobs_off_decode(wobs_off(%d)) == %d", d, d);

    /* Modal one-hot + legacy WOBS_SELF_MODAL */
    reset_agent(3222, 3218, 0);
    AG->modal = WORLD_MODAL_BANK;
    tick();
    CHECK(obs()[WOBS_SELF_MODAL] == (uint8_t)(WORLD_MODAL_BANK * 28), "legacy WOBS_SELF_MODAL preserved");
    CHECK(obs()[WOBS_EXT_MODAL + WORLD_MODAL_BANK - 1] == 255, "WOBS_EXT_MODAL one-hot set for BANK");
    int sum_oh = 0;
    for (int m = WOBS_EXT_MODAL; m < WOBS_EXT_POS; m++) sum_oh += obs()[m] != 0;
    CHECK(sum_oh == 1, "WOBS_EXT_MODAL has exactly 1 hot bit");
    AG->modal = WORLD_MODAL_NONE;
    tick();

    /* Missing ranged ammo flag */
    uint16_t bow = obj_named("shortbow"), arrows = obj_named("bronze_arrow");
    osrs_obj_inv_add(&AG->inv, bow, 1);
    tick();
    act[WHEAD_EQUIP] = 1 + inv_slot(bow);
    tick();
    CHECK(obs()[WOBS_EXT_FLAGS + 2] == 255, "missing_ranged_ammo flag 255 with shortbow and empty quiver");
    osrs_obj_inv_add(&AG->inv, arrows, 10);
    tick();
    act[WHEAD_EQUIP] = 1 + inv_slot(arrows);
    tick();
    CHECK(obs()[WOBS_EXT_FLAGS + 2] == 0, "missing_ranged_ammo flag 0 once arrows equipped");

    /* Multi-scale pos + underground bit */
    CHECK(obs()[WOBS_EXT_POS + 4] == 0, "surface underground bit 0");
    place_at(3110, 9840, 0);
    CHECK(obs()[WOBS_EXT_POS + 4] == 255, "underground bit 255 at y=9840");

    /* Compasses: 6 static (Bank, GE, Furnace, Anvil, Fishing, Shop) + Slayer + Active Quest */
    reset_agent(3222, 3218, 0);
    for (int c = 0; c < 6; c++) {
        const uint8_t* cp = obs() + WOBS_EXT_COMPASS + c * 3;
        CHECK(cp[0] != 0 || cp[1] != 0 || cp[2] != 0, "static compass %d populated in Lumbridge", c);
    }
    CHECK(obs()[WOBS_EXT_COMPASS + 6 * 3 + 2] == 0 && obs()[WOBS_EXT_COMPASS + 6 * 3] == 0, "Slayer compass zero without task");
    AG->slayer.task = 1;
    AG->slayer.count = 10;
    tick();
    CHECK(obs()[WOBS_EXT_COMPASS + 6 * 3] != 0 || obs()[WOBS_EXT_COMPASS + 6 * 3 + 1] != 0 || obs()[WOBS_EXT_COMPASS + 6 * 3 + 2] != 0,
          "Slayer compass populated with active task");

    /* Dynamic per-NPC quest relevance byte 6: Cook before & during Cook's Assistant */
    uint32_t cook = find_npc_id(4626, 3208, 3214);
    CHECK(cook != WORLD_NONE32, "found Lumbridge Cook");
    reset_agent(3208, 3214, 0);
    place_at(W->npcs[cook].x + 1, W->npcs[cook].y, 0);
    int ck = -1;
    for (int k = 0; k < OA->n_npc; k++)
        if (OA->npc[k].idx == cook) ck = k;
    CHECK(ck >= 0, "Cook in NPC obs slots");
    if (ck >= 0) {
        CHECK(obs()[WOBS_NPC_AT + ck * WOBS_NPC_BYTES + 6] == 96, "Cook NPC byte 6 == 96 (startable quest)");
    }
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress, 1);
    wobs_invalidate(E->obs, 0);
    tick();
    CHECK(obs()[WOBS_EXT_COMPASS + 7 * 3] != 0 || obs()[WOBS_EXT_COMPASS + 7 * 3 + 1] != 0 || obs()[WOBS_EXT_COMPASS + 7 * 3 + 2] != 0,
          "Active Quest compass populated when Cook's Assistant is in progress");
    ck = -1;
    for (int k = 0; k < OA->n_npc; k++)
        if (OA->npc[k].idx == cook) ck = k;
    if (ck >= 0) {
        CHECK(obs()[WOBS_NPC_AT + ck * WOBS_NPC_BYTES + 6] == 192, "Cook NPC byte 6 == 192 (active quest)");
    }

    /* Static tables: Construction NPCs & POH / Hunter locs tagged without changing table width */
    float* ntab = (float*)calloc((size_t)WTAB_NPC_ROWS * WTAB_NPC_COLS, sizeof(float));
    float* ltab = (float*)calloc((size_t)WTAB_LOC_ROWS * WTAB_LOC_COLS, sizeof(float));
    wtab_npcs(ntab);
    wtab_locs(ltab);
    CHECK(ntab[(size_t)WORLD_ENV_NPC_ROW_OF_ID[WCN_NPC_SAWMILL] * WTAB_NPC_COLS + WTAB_NPC_SEM + 8] == 1.0f, "Sawmill operator tagged in wtab_npcs");
    CHECK(ntab[(size_t)WORLD_ENV_NPC_ROW_OF_ID[WCN_NPC_ESTATE_AGENT] * WTAB_NPC_COLS + WTAB_NPC_SEM + 8] == 1.0f, "Estate agent tagged in wtab_npcs");
    uint16_t pshown = osrs_world_loc_shown(W->s, W->con->ix->portal_def);
    CHECK(pshown != WORLD_NONE16 && ltab[(size_t)(pshown + 1) * WTAB_LOC_COLS + WTAB_LOC_SEM + 10] == 1.0f && ltab[(size_t)(pshown + 1) * WTAB_LOC_COLS + WTAB_LOC_SEM + 19] == 1.0f, "POH portal tagged in wtab_locs");
    uint16_t hshown = osrs_world_loc_shown(W->s, W->skill->other->ix->hunt->def[0][WHT_LOC_CAUGHT]);
    CHECK(hshown != WORLD_NONE16 && ltab[(size_t)(hshown + 1) * WTAB_LOC_COLS + WTAB_LOC_SEM + 5] == 1.0f && ltab[(size_t)(hshown + 1) * WTAB_LOC_COLS + WTAB_LOC_SEM + 13] == 0.5f, "Hunter caught trap tagged in wtab_locs");
    free(ntab);
    free(ltab);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0", "env.life_report=1"};
    WenvVec v = wenv_make(1, 1, 1, over, 3);
    E = &v.envs[0], W = E->world, AG = &W->agents[0], OA = &E->obs->agents[0];
    test_side_masks_and_cds();
    test_inv_use_fixes();
    test_magic_autocast_and_home_tele();
    test_farming_and_facilities();
    test_ge_shops_slayer_poh_misc();
    test_eat_altar_fullinv_light_coins_door_equip();
    test_obs_representation();
    test_office_pages();
    test_looting_bag();
    CHECK(illegal == 0, "0 illegal masked actions sent (got %d)", illegal);
    printf("%d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails ? 1 : 0;
}
