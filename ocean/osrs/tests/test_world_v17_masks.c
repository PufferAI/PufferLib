#include <limits.h>

#include "ocean/osrs/tests/world_heads_fixture.h"

/* Change a live requirement without advancing the simulation or discarding the previous mask. */
static void redraw(void) {
    wobs_index(W, E->obs);
    wobs_write(W, E->obs, 0, 0, E->agents[0].observations, E->agents[0].action_mask);
}

static void give(uint16_t obj, uint32_t count) {
    CHECK(osrs_obj_inv_add(&AG->inv, obj, count), "give %u x %u", count, obj);
}

static int can_use(uint16_t obj) {
    int slot = inv_slot(obj);
    return slot >= 0 && mask()[WMASK_INV + WACT_INV_USE + slot];
}

static void test_selection_and_fire(void) {
    uint16_t log = 32904; /* Camphor logs: bit 15 must not become the low bit of the selected slot. */
    uint16_t tinder = obj_named("tinderbox");
    osrs_obj_inv_clear(&AG->inv);
    give(log, 1);
    give(tinder, 1);
    place_at(3222, 3218, 0);
    CHECK(!can_use(log) && !can_use(tinder), "cannot light camphor logs at level 1");
    world_skill_set_level(&AG->p, OSRS_SKILL_FIREMAKING, 66);
    tick();
    CHECK(inv_slot(log) == 0 && select_item(log), "select camphor logs in slot zero");
    CHECK(obs()[WOBS_INV_AT + 3] == 255 && !obs()[WOBS_INV_AT + WOBS_INV_BYTES + 3], "only the log is selected");
    for (int c = WACT_WALK; c < WACT_FAR; c++)
        if (mask()[WMASK_PRIMARY + c]) { act[WHEAD_PRIMARY] = c; break; }
    CHECK(act[WHEAD_PRIMARY], "walk available with an item selected");
    tick();
    CHECK(!obs()[WOBS_SEL_AT] && !obs()[WOBS_INV_AT + 3], "walking clears both the selection and the high-id slot flag");

    place_at(3222, 3218, 0);
    AG->c.pvn_last = W->tick;
    redraw();
    CHECK(select_item(tinder) && can_use(log), "combat does not block firemaking");
    place_at(3127, 3400, 0);
    CHECK(!can_use(log), "moving into a no-fire area invalidates a selected tinderbox target");
    place_at(3222, 3218, 0);
    CHECK(can_use(log), "leaving the no-fire area restores the same target");
    act[WHEAD_INV] = WACT_INV_USE + inv_slot(log);
    tick();
    CHECK(!held(log) && AG->modal == WORLD_MODAL_NONE, "lighting drops the log without a make-X menu");
}

/* Find the nearest spot offering a particular catch, regardless of which row in the cascade produces it. */
static uint32_t by_spot(uint16_t catch_obj, uint8_t op) {
    const WskIndex* ix = W->skill->ix;
    int dist = INT_MAX;
    uint32_t spot = WORLD_NONE32;
    for (uint32_t s = 0; s < ix->spot_n; s++) {
        uint32_t i = ix->spot_spawn[s];
        const WorldNpc* n = &W->npcs[i];
        int d = cheb(n->x, n->y, 3222, 3218);
        if (n->plane || d >= dist) continue;
        const SkillNpcOp* e = wsk_npc_op(world_npc_type(W, i), op);
        if (!e) continue;
        for (int j = 0; j < e->count; j++) {
            const SkillRow* row = &SKILL_ROWS[e->row + j];
            if (SKILL_IO[row->io_first + row->in_count].obj == catch_obj) spot = i, dist = d;
        }
    }
    if (spot == WORLD_NONE32) world_abort("missing fishing spot");
    place_by_npc(spot);
    return spot;
}

static void test_fishing(void) {
    uint16_t net = obj_named("net"), rod = obj_named("fishing_rod"), bait = obj_named("fishing_bait"), logs = obj_named("logs");
    osrs_obj_inv_clear(&AG->inv);
    uint32_t spot = by_spot(obj_named("raw_shrimp"), 1);
    CHECK(!npc_class(spot, 1), "no level-one net op without the net");
    give(net, 1);
    give(rod, 1);
    give(bait, 1);
    tick();
    CHECK(npc_class(spot, 1) && !npc_class(spot, 3), "shrimp row usable below anchovy level, bait below level");
    world_skill_set_level(&AG->p, OSRS_SKILL_FISHING, 5);
    tick();
    CHECK(npc_class(spot, 1) && npc_class(spot, 3), "both methods usable once sardines unlock");
    take_all(bait);
    tick();
    CHECK(npc_class(spot, 1) && !npc_class(spot, 3), "missing bait suppresses only the rod op");
    give(bait, 1);
    take_all(rod);
    tick();
    CHECK(npc_class(spot, 1) && !npc_class(spot, 3), "bait is not enough without a rod");
    give(rod, 1);
    give(logs, osrs_obj_inv_free_slots(&AG->inv));
    tick();
    CHECK(npc_class(spot, 1) && npc_class(spot, 3), "a full bag permits either method with a same-tick drop");
    act[WHEAD_PRIMARY] = npc_class(spot, 1);
    tick();
    CHECK(AG->message == WORLD_MSG_INVENTORY_FULL && !osrs_obj_inv_free_slots(&AG->inv), "without a drop, fishing still needs room");
    act[WHEAD_INV] = inv_class(logs, world_obj_drop_iop(logs));
    act[WHEAD_PRIMARY] = npc_class(spot, 3);
    tick();
    CHECK(osrs_obj_inv_free_slots(&AG->inv) == 1 && W->skill->agents[0].last_op_tick == W->tick &&
              AG->ix.kind == WORLD_TARGET_NPC && AG->ix.handle == spot && AG->ix.op == WSK_OP_CONTINUE,
          "the dropped log frees a slot before the same tick's fishing click");

    osrs_obj_inv_clear(&AG->inv);
    uint32_t tuna = by_spot(obj_named("raw_tuna"), 3);
    int hand = OSRS_WEARPOS_RIGHT_HAND;
    AG->worn.obj[hand] = obj_named("dragon_harpoon"), AG->worn.count[hand] = 1;
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    world_skill_set_level(&AG->p, OSRS_SKILL_FISHING, 60);
    tick();
    CHECK(!npc_class(tuna, 3), "worn harpoon above the usable tool tier");
    world_skill_set_level(&AG->p, OSRS_SKILL_FISHING, 61);
    tick();
    CHECK(npc_class(tuna, 3), "worn harpoon at its fishing level");
    AG->worn.obj[hand] = OSRS_OBJ_NONE, AG->worn.count[hand] = 0;
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    tick();
    CHECK(!npc_class(tuna, 3), "removing the equipped tool invalidates the fishing op");
}

static void test_singles(void) {
    osrs_obj_inv_clear(&AG->inv);
    give(obj_named("airrune"), 5);
    give(obj_named("mindrune"), 5);
    place_at(3258, 3275, 0);
    int strike = 0;
    for (int k = 0; k < WOBS_SPELLS; k++)
        if (W->skill->other->ix->book[SKILL_BOOK_STANDARD][k] == WSO_BOOK_ON_TARGET && SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].level == 1)
            strike = 1 + k;
    uint32_t first = WORLD_NONE32, other = WORLD_NONE32;
    int attack = 0;
    for (int k = 0; k < OA->n_npc; k++) {
        uint32_t i = OA->npc[k].idx;
        uint16_t def = W->combat.npc[i].def;
        if (def == WORLD_NONE16 || strcmp(OSRS_NPC_DEF_NAMES[def][0], "Cow")) continue;
        attack = OSRS_NPC_DEFS[def].attack_op;
        if (!npc_class(i, attack)) continue;
        if (first == WORLD_NONE32) first = i;
        else { other = i; break; }
    }
    if (!strike || other == WORLD_NONE32 || world_in_multi(W, AG)) world_abort("expected two attackable cows in singles and Wind Strike");
    AG->c.pvn_last = W->tick, AG->c.aggr_npc = first;
    redraw();
    CHECK(npc_class(first, attack) && !npc_class(other, attack), "only the current opponent can be attacked in singles");
    W->combat.npc[first].aggr_agent = 1, W->combat.npc[first].last_combat = W->tick;
    redraw();
    CHECK(!npc_class(first, attack) && !mask()[WMASK_SPELL + strike], "no attack or spell selection when the sole opponent is taken");
    W->combat.npc[first].last_combat = W->tick + 2u - OSRS_PJ_TICKS_NPC;
    redraw();
    CHECK(mask()[WMASK_SPELL + strike], "Wind Strike can be selected one tick before the target click unlocks");
    act[WHEAD_SPELL] = strike;
    tick();
    CHECK(OA->sel == WOBS_SEL_SPELL && !world_can_attack_npc(W, 0, first) && npc_class(first, 1) && !npc_class(other, 1),
          "the selected cast reaches the server exactly when the target's lock expires");
    W->combat.npc[first].last_combat = 0;
    AG->c.aggr_npc = other;
    redraw();
    CHECK(!npc_class(first, 1) && npc_class(other, 1), "same-type targets switch while the spell stays selected");
    AG->c.pvn_last = 0;
    AG->c.last_pvp_hit = W->tick, AG->c.pvp_hitter = 1;
    redraw();
    CHECK(!npc_class(first, 1) && !npc_class(other, 1), "player hit also prevents targeting NPCs in singles");
    wobs_invalidate(E->obs, 0);
    place_at(2965, 3380, 0);
    uint32_t cow = world_npc_spawn_owned(W, 0, world_npc_type(W, first), osrs_world_pack_tile(2966, 3380, 0));
    redraw();
    CHECK(world_in_multi(W, AG) && npc_class(cow, attack), "multicombat bypasses the singles lock");
    W->combat.npc[cow].lock_until = W->tick + 1;
    redraw();
    CHECK(!world_can_attack_npc(W, 0, cow) && npc_class(cow, attack),
          "an NPC locked through this tick is available for next tick's attack");
    world_npc_owned_leave(W, cow);
    AG->c.last_pvp_hit = 0;
}

/* Four consecutive open tiles in single-way Wilderness, outside singles-plus. */
static void place_wild_pair(void) {
    for (uint32_t y = 3530; y < 3560; y++)
        for (uint32_t x = 3070; x < 3110; x++) {
            int d = 0;
            for (; d <= 3; d++) {
                uint32_t area = osrs_world_area(W->s, x + d, y, 0);
                if (!(area & OSRS_WORLD_AREA_WILDERNESS) || (area & (OSRS_WORLD_AREA_MULTI | OSRS_WORLD_AREA_SINGLES_PLUS)) ||
                    !(world_step_mask(W, x + d, y, 0) & world_step_bit(1, 0))) break;
            }
            if (d != 4) continue;
            world_agent_place(W, 0, x, y, 0);
            world_agent_place(W, 1, x + 3, y, 0);
            return;
        }
    world_abort("missing open single-way Wilderness row");
}

static void test_pvp_lock_approach(void) {
    /* Keep the world clock, but start both players free of earlier selections and combat locks. */
    for (uint32_t i = 0; i < W->agent_count; i++) {
        world_env_retire(E, i);
        world_env_spawn(E, i);
    }
    place_wild_pair();
    CHECK(world_can_attack_player(W, 0, 1), "the pair can fight before applying the target's protection");
    WorldAgent* target = &W->agents[1];
    target->c.auto_retaliate = 0;
    target->c.pvp_last = W->tick + 2u - OSRS_WILDY_PJ_TICKS_PVP;
    target->c.pvp_with = WORLD_NO_AGENT; /* Previous opponent has died. */
    AG->move_speed = WORLD_MOVE_RUN;
    redraw();
    CHECK(OA->n_player == 1 && OA->player[0] == 1 && !mask()[WMASK_PRIMARY + WACT_PLAYER],
          "running into melee range on the first tick is too soon");
    AG->move_speed = WORLD_MOVE_WALK;
    redraw();
    CHECK(!world_can_attack_player(W, 0, 1) && mask()[WMASK_PRIMARY + WACT_PLAYER],
          "walking to the same target reaches it when protection expires");
    act[WHEAD_PRIMARY] = WACT_PLAYER;
    tick();
    CHECK(AG->ix.kind == WORLD_TARGET_PLAYER && AG->ix.handle == 1 && AG->p.x == target->p.x - 2 &&
              !world_can_attack_player(W, 0, 1) && mask()[WMASK_PRIMARY + WACT_PLAYER],
          "approach persists while the final protected tick elapses");
    tick();
    CHECK(AG->c.pvp_last == W->tick && AG->c.pvp_with == 1 && target->c.pvp_with == 0,
          "the queued attack starts combat on the first unprotected tick");
}

static void test_production(void) {
    uint16_t knife = obj_named("knife"), logs = obj_named("logs"), chisel = obj_named("chisel"), gem = obj_named("uncut_sapphire");
    osrs_obj_inv_clear(&AG->inv);
    give(knife, 1);
    give(logs, 1);
    give(chisel, 1);
    give(gem, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_CRAFTING, 20);
    place_at(3222, 3218, 0);
    CHECK(can_use(knife) && can_use(chisel), "both recipes offered outside combat");
    WorldCombatAgent* c = &W->agents[1].c;
    c->q->out[c->out_n++] = (WorldHitOut){.tick = W->tick + 5, .target = 0, .damage = 1, .kind = WORLD_HIT_PLAYER};
    W->combat.pvp_hits++, AG->c.pvp_in_count++;
    redraw();
    CHECK(!can_use(knife) && can_use(chisel), "pending PvP hit blocks the multi-recipe knife menu even with only one log");
    c->out_n--, W->combat.pvp_hits--, AG->c.pvp_in_count--;
    redraw();
    CHECK(can_use(knife), "removing the pending hit restores make-X");
    AG->c.pvn_last = W->tick;
    redraw();
    CHECK(!can_use(knife) && select_item(chisel) && can_use(gem), "a single gem skips make-X during combat");
    give(gem, 1);
    redraw();
    CHECK(!can_use(gem), "second gem now requires make-X while the same chisel is selected");
    CHECK(w_inv_del(W, 0, gem, 1), "restore a single gem");
    redraw();
    CHECK(can_use(gem), "single gem can be targeted again");
    act[WHEAD_INV] = WACT_INV_USE + inv_slot(gem);
    tick();
    ticks(4);
    CHECK(held(obj_named("sapphire")) == 1 && AG->modal == WORLD_MODAL_NONE, "direct recipe produced a sapphire");

    osrs_obj_inv_clear(&AG->inv);
    uint16_t pestle = obj_named("pestle_and_mortar"), nest = obj_named("bird_nest_empty");
    give(pestle, 1);
    give(nest, 2);
    AG->c.pvn_last = W->tick;
    redraw();
    CHECK(use_on_item(pestle, nest), "grinding all held nests skips make-X in combat");
    ticks(7);
    CHECK(held(obj_named("crushed_bird_nest")) == 2, "both nests ground without a modal");

    osrs_obj_inv_clear(&AG->inv);
    uint16_t heads = obj_named("slayer_broad_arrowhead");
    give(heads, 15);
    give(obj_named("headless_arrow"), 15);
    world_skill_set_level(&AG->p, OSRS_SKILL_FLETCHING, 76);
    AG->c.pvn_last = W->tick;
    redraw();
    CHECK(!can_use(heads), "locked recipe cannot start");
    AG->slayer.unlocks |= 1ull << WORLD_SLAYER_UNLOCK_BROADER;
    redraw();
    CHECK(can_use(heads), "unlock alone restores the single action");
}

static int allotment(uint32_t src, uint16_t def) {
    (void)src;
    return W->skill->other->farm->ix->def_type[def] == SKILL_PATCH_ALLOTMENT;
}

static void test_compost(void) {
    osrs_obj_inv_clear(&AG->inv);
    uint16_t regular = SKILL_COMPOSTS[0].obj, super = SKILL_COMPOSTS[1].obj, ultra = SKILL_COMPOSTS[2].obj;
    give(regular, 1);
    give(super, 1);
    give(ultra, 1);
    WorldLoc patch = nearest_loc(3055, 3307, 0, allotment);
    if (patch.src == WORLD_NONE32 || !place_by_loc(patch, 3)) world_abort("missing reachable allotment");
    WfmWorld* fm = W->skill->other->farm;
    WfmPatch* pt = wfm_touch(W, fm, 0, wfm_patch_of_src(fm->ix, patch.src));
    int k = loc_k(patch.tile, patch.def);
    if (k < 0) world_abort("missing allotment slot");
    CHECK(!wobs_farm_use_ok(W, 0, &OA->loc[k], regular), "weedy patch rejects compost");
    wfm_clear(pt, W->tick, fm->agents[0].offset);
    pt->compost = 1;
    redraw();
    CHECK(!wobs_farm_use_ok(W, 0, &OA->loc[k], regular) && use_on_loc(super, patch), "cleared patch accepts only a higher tier");
    UNTIL(pt->compost == 2, 5);
    CHECK(pt->compost == 2 && !held(super) && held(SKILL_FARM_BUCKET), "supercompost upgrade committed");
    int r = wfm_plant_row(SKILL_PATCH_ALLOTMENT, obj_named("potato_seed"));
    pt->crop = (uint8_t)(SKILL_ROWS[r].aux + 1);
    wfm_heal(pt, W->tick, fm->agents[0].offset);
    redraw();
    CHECK(!wobs_farm_use_ok(W, 0, &OA->loc[k], regular) && select_item(ultra) && loc_class(patch, 1), "freshly planted patch accepts an upgrade, not a downgrade");
    pt->stage = 1, pt->compost = 0;
    redraw();
    CHECK(!loc_class(patch, 1), "later growth blocks compost even on an untreated crop");
    pt->stage = 0;
    redraw();
    CHECK(loc_class(patch, 1), "patch state alone refreshes the selected compost target");
    act[WHEAD_PRIMARY] = loc_class(patch, 1);
    tick();
    pt->stage = 1;
    ticks(3);
    CHECK(!pt->compost && held(ultra), "growth during treatment prevents a stale application");

    give(SKILL_FARM_WATERING_CAN_1, 1);
    give(SKILL_FARM_WATERING_CAN_8, 1);
    redraw();
    int slot = inv_slot(SKILL_FARM_WATERING_CAN_8);
    CHECK(use_on_loc(SKILL_FARM_WATERING_CAN_8, patch), "water with the full can");
    UNTIL(pt->flags & WFM_F_WATERED, 5);
    CHECK((pt->flags & WFM_F_WATERED) && held(SKILL_FARM_WATERING_CAN_1) && slot >= 0 &&
              AG->inv.obj[slot] == SKILL_FARM_WATERING_CAN_8 - 1,
          "only the selected can loses a charge");
    CHECK(!can_use(SKILL_FARM_WATERING_CAN_1), "already watered patch rejects another can");
}

static int observed_slots(uint16_t obj) {
    int n = 0;
    for (int i = 0; i < WOBS_INV; i++) {
        const uint8_t* r = obs() + WOBS_INV_AT + i * WOBS_INV_BYTES;
        n += r[0] + 256 * r[1] == obj + 1;
    }
    return n;
}

/* High Level Alchemy, wiki rev 15362543: 1 nature, 5 fire, 65 Magic XP. */
static void test_alchemy_target(void) {
    world_env_retire(E, 0);
    world_env_spawn(E, 0);
    uint16_t nature = obj_named("naturerune"), fire = obj_named("firerune");
    int high = 0;
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++)
        if (SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].aux].type == SKILL_SPELL_HIGH_ALCH) high = k + 1;
    if (!high) world_abort("missing High Level Alchemy");
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 55);
    osrs_obj_inv_clear(&AG->inv);
    give(nature, 1);
    give(fire, 5);
    place_at(3222, 3218, 0);
    CHECK(!mask()[WMASK_SPELL + high], "neither stack survives paying for High Level Alchemy");

    int hand = OSRS_WEARPOS_RIGHT_HAND;
    AG->worn.obj[hand] = obj_named("staff_of_fire"), AG->worn.count[hand] = 1;
    AG->worn.rev = osrs_rev_next(AG->worn.rev);
    tick();
    CHECK(mask()[WMASK_SPELL + high], "the staff frees the fire runes for alchemy");
    act[WHEAD_SPELL] = high;
    tick();
    CHECK(obs()[WOBS_SEL_AT + high] == 255 && can_use(fire) && !can_use(nature),
          "only the fire stack can be targeted while the staff pays for fire");
    uint32_t before = xp(OSRS_SKILL_MAGIC);
    act[WHEAD_INV] = WACT_INV_USE + inv_slot(fire);
    tick();
    CHECK(held(fire) == 4 && !held(nature) && held(WORLD_OBJ_COINS) == (uint32_t)osrs_obj_high_alch(fire) &&
              xp(OSRS_SKILL_MAGIC) == before + 650, "one target and one nature rune consumed for coins and 65 Magic XP");
    CHECK(!obs()[WOBS_SEL_AT] && !observed_slots(nature) && !mask()[WMASK_SPELL + high],
          "no selection or recast after spending the last nature rune");
}

/* Nature Spirit's mirror is revealed only after taking the washing bowl. */
static void test_quest_pickup(void) {
    uint16_t bowl = obj_named("bowl_empty_filliman"), mirror = obj_named("mirror"), dagger = obj_named("bronze_dagger");
    uint32_t tile = osrs_world_pack_tile(3437, 3337, 0);
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    give(dagger, 1);
    give(obj_named("logs"), WOBS_INV - 1);
    place_at(3437, 3338, 0);
    CHECK(equip(dagger), "leave one slot for the bowl");
    ticks(WOBS_UNEQUIP_CD);
    act[WHEAD_EQUIP] = WACT_SLOT + GEAR_SLOT_WEAPON;
    act[WHEAD_PRIMARY] = obj_take_class(bowl);
    CHECK(act[WHEAD_PRIMARY], "Take offered before removing the dagger");
    tick();
    UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 10);
    CHECK(AG->message == WORLD_MSG_INVENTORY_FULL && held(dagger) && !held(bowl) && !obj_take_class(bowl) &&
              world_obj_find(W, tile, bowl, AI) != WORLD_NONE16 && world_obj_find(W, tile, mirror, AI) == WORLD_NONE16,
          "unequipping fills the last slot; failed Take must leave the bowl and not spawn a mirror");

    CHECK(equip(dagger), "free the last slot again");
    act[WHEAD_PRIMARY] = obj_take_class(bowl);
    tick();
    UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 10);
    CHECK(held(bowl) == 1 && world_obj_find(W, tile, bowl, AI) == WORLD_NONE16 && world_obj_find(W, tile, mirror, AI) != WORLD_NONE16,
          "successful Take removes the bowl and reveals the mirror");
}

/* Superheat Item (wiki rev 15252270), Bronze bar (15315107), Gold bar (15315117). */
static void test_superheat_targets(void) {
    world_env_retire(E, 0);
    world_env_spawn(E, 0);
    uint16_t copper = obj_named("copper_ore"), tin = obj_named("tin_ore"), gold = obj_named("gold_ore");
    uint16_t staff = obj_named("staff_of_fire"), nature = obj_named("naturerune"), fire = obj_named("firerune");
    int heat = 0;
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++) {
        const SkillRow* row = &SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]];
        if (row->level == 43 && SKILL_SPELL[row->aux].type == SKILL_SPELL_ITEM) heat = k + 1;
    }
    if (!heat) world_abort("missing Superheat Item");
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 43);
    world_skill_set_level(&AG->p, OSRS_SKILL_SMITHING, 39);
    osrs_obj_inv_clear(&AG->inv);
    give(staff, 1);
    give(nature, 1);
    give(fire, 1);
    give(copper, 1);
    give(gold, 1);
    place_at(3222, 3218, 0);
    act[WHEAD_EQUIP] = 1 + inv_slot(staff);
    tick();
    CHECK(!mask()[WMASK_SPELL + heat], "fire staff cannot replace missing tin or a Smithing level");
    world_skill_set_level(&AG->p, OSRS_SKILL_SMITHING, 40);
    tick();
    CHECK(mask()[WMASK_SPELL + heat], "Smithing alone unlocks a Superheat target");
    act[WHEAD_SPELL] = heat;
    tick();
    CHECK(can_use(gold) && !can_use(copper), "only gold can be smelted without tin");
    give(tin, 1);
    tick();
    CHECK(can_use(copper), "adding tin enables copper while Superheat is selected");
    uint32_t before = xp(OSRS_SKILL_MAGIC);
    act[WHEAD_INV] = WACT_INV_USE + inv_slot(copper);
    tick();
    CHECK(held(obj_named("bronze_bar")) == 1 && !held(copper) && !held(tin) && held(gold) == 1 &&
              !held(nature) && held(fire) == 1 && xp(OSRS_SKILL_MAGIC) == before + 530 && !mask()[WMASK_SPELL + heat],
          "bronze costs both ores and the last nature rune, preserves fire, and awards 53 Magic XP");
}

static void test_minigame_spell(void) {
    WenvVec v = heads_solo();
    MbiBarbAssault* ba = &mbi_ensure(W)->ba;
    for (int r = 0; r < 4; r++) ba->points[0][r] = 150;
    osrs_obj_inv_clear(&AG->inv);
    CHECK(w_inv_add(W, 0, obj_named("airrune"), 1) && w_inv_add(W, 0, obj_named("mindrune"), 1), "Wind Strike runes");
    uint32_t connad = spawn_of(BA_NPC_CONNAD);
    place_by_npc(connad);
    int strike = 0;
    for (int k = 0; k < WOBS_SPELLS; k++)
        if (W->skill->other->ix->book[SKILL_BOOK_STANDARD][k] == WSO_BOOK_ON_TARGET && SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]].level == 1)
            strike = 1 + k;
    if (!strike || !mask()[WMASK_SPELL + strike]) world_abort("expected a Wind Strike target near Connad");
    act[WHEAD_SPELL] = strike;
    tick();
    CHECK(OA->sel == WOBS_SEL_SPELL && !npc_class(connad, 1), "Connad is not a spell target");
    act[WHEAD_SPELL] = strike;
    tick();

    /* A direct engine click must not spend points even without the policy mask. */
    WorldInput cast = {.click = WORLD_CLICK_NPC, .handle = connad, .op = WORLD_OP_SPELL, .spell = SKILL_BOOKS[SKILL_BOOK_STANDARD][strike - 1] + 1};
    world_step(W, E->scratch[0], &cast);
    CHECK(!held(BA_OBJ_PENANCE_GLOVES) && !ba->shop_buys, "casting cannot buy gloves");
    for (int r = 0; r < 4; r++) CHECK(ba->points[0][r] == 150, "cast spent role %d points", r);

    place_by_npc(connad);
    act[WHEAD_PRIMARY] = npc_class(connad, 1);
    tick();
    CHECK(held(BA_OBJ_PENANCE_GLOVES) == 1 && ba->shop_buys == 1, "ordinary reward click buys gloves once");
    for (int r = 0; r < 4; r++) CHECK(!ba->points[0][r], "purchase costs 150 points in role %d", r);
    wenv_free(&v);
}

static void test_kolodion_talk(void) {
    static const char* const yes[] = {"Can I fight here?", "Yes indeedy.", "Ok, let's fight."};
    static const char* const no[] = {"Can I fight here?", "Yes indeedy.", "No thanks."};
    WenvVec v = heads_solo();
    MbiMageArena* ma = &mbi_ensure(W)->ma;
    uint32_t kol = spawn_of(MA_NPC_KOLODION);
    OsrsQuestVarRef progress = OSRS_QUEST_DEFS[OSRS_QUEST_MINIQUEST_MAGEARENA1].progress;
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, MA1_MAGIC_REQ);
    osrs_obj_inv_clear(&AG->inv);
    give(SKILL_SHEARS_OBJ, 1);
    place_by_npc(kol);
    CHECK(!can_use(SKILL_SHEARS_OBJ), "shears do not start a duel");
    WorldInput use = {.click = WORLD_CLICK_NPC, .handle = kol, .op = WORLD_OP_USE, .inv_slot = inv_slot(SKILL_SHEARS_OBJ)};
    world_step(W, E->scratch[0], &use);
    CHECK(ma->solo_of[0] == MBI_NO_SLOT && !osrs_quest_var_get(AG->quest, progress), "unmasked item Use cannot bypass Talk");
    CHECK(talk(kol, 1) && dialog(no, 3) && ma->solo_of[0] == MBI_NO_SLOT && !osrs_quest_var_get(AG->quest, progress),
          "declining does not start the duel or unlock the lever");
    uint16_t dagger = obj_named("bronze_dagger");
    give(dagger, 1);
    CHECK(talk(kol, 1) && dialog(yes, 3) && ma->solo_of[0] == MBI_NO_SLOT && !osrs_quest_var_get(AG->quest, progress),
          "forbidden gear blocks the first acceptance before the lever unlocks");
    take_all(dagger);
    CHECK(talk(kol, 1) && dialog(yes, 3) && osrs_quest_var_get(AG->quest, progress) == 1 && ma->solo_of[0] != MBI_NO_SLOT &&
              near_xy(MA_ARENA_X, MA_ARENA_Y, 0, 0), "accepting starts the duel and unlocks the lever");
    place_by_npc(kol);
    CHECK(ma->solo_of[0] == MBI_NO_SLOT, "leaving clears the duel");
    CHECK(talk(kol, 1) && dialog(NULL, 0) && ma->solo_of[0] != MBI_NO_SLOT && near_xy(MA_ARENA_X, MA_ARENA_Y, 0, 0),
          "repeat Talk restarts an unfinished duel");
    place_by_npc(kol);
    ma->ma1_done[0] = 1;
    CHECK(talk(kol, 1) && dialog(NULL, 0) && ma->solo_of[0] == MBI_NO_SLOT && !ma->ma2_started[0],
          "after completion Talk neither restarts the duel nor starts Mage Arena II");
    wenv_free(&v);
}

static void offer(uint16_t obj, uint32_t npc) {
    CHECK(use_on_npc(obj, npc), "offer %u to NPC %u", obj, world_npc_type(W, npc));
    UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 5);
}

static void test_minigame_turn_ins(void) {
    WenvVec v = heads_solo();
    struct WorldMinigamesBis* m = mbi_ensure(W);
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&AG->p, (OsrsSkill)s, 99);
    osrs_obj_inv_clear(&AG->inv);
    give(PC_OBJ_VOID_TOP, 1);
    give(PC_OBJ_VOID_ROBE, 1);
    give(SKILL_SHEARS_OBJ, 1);
    uint16_t knife = obj_named("knife");
    give(knife, 1);
    give(obj_named("logs"), 1);
    m->ma.ma1_done[0] = 1;
    place_at(MA_CAVERN_X, MA_CAVERN_Y, 0);
    WorldLoc statue = world_quest_loc_near(W, AG, MA_LOC_STATUE_SARA, 12);
    if (statue.src == WORLD_NONE32 || !place_by_loc(statue, 3)) world_abort("missing reachable Saradomin statue");
    CHECK(select_item(knife) && !loc_class(statue, 1) && clear_item_selection(), "the statue is not an item Use target");
    WorldInput use = {.click = WORLD_CLICK_LOC, .type = statue.def, .tile = statue.tile, .shape_angle = statue.shape_angle,
                      .op = WORLD_OP_USE, .inv_slot = inv_slot(knife)};
    world_step(W, E->scratch[0], &use);
    CHECK(!held(MA_OBJ_SARA_CAPE) && !held(MA_OBJ_SARA_STAFF) && !m->ma.god_spell_mask[0], "item Use cannot pray at the statue");
    tick();
    act[WHEAD_PRIMARY] = loc_class(statue, 1);
    tick();
    CHECK(held(MA_OBJ_SARA_CAPE) == 1 && held(MA_OBJ_SARA_STAFF) == 1 && m->ma.god_spell_mask[0] == 1, "Pray grants the cape, staff and spell");

    uint32_t elite = spawn_of(PC_NPC_VK_ELITE), shop = spawn_of(PC_NPC_VK_SHOP_MIN);
    place_by_npc(elite);
    CHECK(!can_use(MA_OBJ_SARA_CAPE) && !can_use(SKILL_SHEARS_OBJ), "only upgrade items bind to the elite knight");
    m->pc.points[0] = 199;
    offer(PC_OBJ_VOID_ROBE, elite);
    CHECK(held(PC_OBJ_VOID_ROBE) && !held(PC_OBJ_ELITE_ROBE) && m->pc.points[0] == 199, "insufficient points preserve the robe and balance");
    m->pc.points[0] = 400;
    offer(PC_OBJ_VOID_ROBE, elite);
    CHECK(!held(PC_OBJ_VOID_ROBE) && held(PC_OBJ_ELITE_ROBE) && held(PC_OBJ_VOID_TOP) && m->pc.points[0] == 200, "upgrade just the robe");
    place_by_npc(shop);
    CHECK(!can_use(SKILL_SHEARS_OBJ), "exchange knight refuses shears");
    offer(PC_OBJ_VOID_TOP, shop);
    CHECK(!held(PC_OBJ_VOID_TOP) && held(PC_OBJ_ELITE_TOP) && !m->pc.points[0] && m->pc.shop_buys == 2, "upgrade top rather than auto-buying gear");

    uint32_t kol = spawn_of(MA_NPC_KOLODION);
    give(PC_OBJ_VOID_TOP, 1);
    place_by_npc(kol);
    CHECK(!can_use(PC_OBJ_VOID_TOP) && npc_class(kol, 1), "Kolodion offers Talk and refuses Void");
    offer(MA_OBJ_SARA_CAPE, kol);
    CHECK(m->ma.ma2_started[0] && held(MA_OBJ_SYMBOL) && held(MA_OBJ_SARA_CAPE), "starting Mage Arena II preserves the cape");
    give(MA_OBJ_HEART_SARA, 1);
    give(MA_OBJ_HEART_GUTH, 1);
    tick();
    offer(MA_OBJ_HEART_SARA, kol);
    CHECK(held(MA_OBJ_HEART_SARA) && held(MA_OBJ_HEART_GUTH) && held(MA_OBJ_SARA_CAPE) && !m->ma.ma2_done[0], "incomplete turn-in consumes nothing");
    give(MA_OBJ_HEART_ZAM, 1);
    tick();
    CHECK(can_use(MA_OBJ_HEART_GUTH) && can_use(MA_OBJ_HEART_ZAM), "each heart is selectable");
    offer(MA_OBJ_SARA_CAPE, kol);
    CHECK(held(MA_OBJ_IMBUED_SARA) == 1 && !held(MA_OBJ_SARA_CAPE) && !held(MA_OBJ_HEART_SARA) && !held(MA_OBJ_HEART_GUTH) &&
              !held(MA_OBJ_HEART_ZAM) && m->ma.ma2_done[0], "imbuing consumes all three hearts and the selected cape");
    give(MA_OBJ_GUTH_CAPE, 1);
    give(MA_OBJ_HEART_ZAM, 1);
    tick();
    offer(MA_OBJ_HEART_ZAM, kol);
    CHECK(held(MA_OBJ_GUTH_CAPE) && held(MA_OBJ_HEART_ZAM) && !held(MA_OBJ_IMBUED_GUTH), "a different god's heart cannot imbue the cape");
    give(MA_OBJ_HEART_GUTH, 1);
    tick();
    offer(MA_OBJ_HEART_GUTH, kol);
    CHECK(held(MA_OBJ_IMBUED_GUTH) && !held(MA_OBJ_GUTH_CAPE) && !held(MA_OBJ_HEART_GUTH) && held(MA_OBJ_HEART_ZAM),
          "repeat imbue consumes only the matching cape and heart");
    wenv_free(&v);
}

static void test_paid_retrieval(void) {
    enum { WHIP = 4151 };
    static const struct {
        uint8_t service;
        uint16_t id;
        uint8_t op;
        uint32_t fee;
        uint16_t x, y; /* Chest tile; NPCs use their live spawn. */
    } cases[] = {
        {WORLD_RETRIEVAL_VORKATH, WORLD_NPC_TORFINN_RELLEKKA, 4, WORLD_VORKATH_RECLAIM_FEE, 0, 0},
        {WORLD_RETRIEVAL_VORKATH, WORLD_NPC_TORFINN_UNGAEL, 4, WORLD_VORKATH_RECLAIM_FEE, 0, 0},
        {WORLD_RETRIEVAL_ZULRAH, WORLD_NPC_ZULRAH_PRIESTESS, 3, WORLD_ZULRAH_RETRIEVAL_FEE, 0, 0},
        {WORLD_RETRIEVAL_HYDRA, WORLD_NPC_HYDRA_RETRIEVAL, 3, 100000, 0, 0},
        {WORLD_RETRIEVAL_NIGHTMARE, DT2_NPC_NM_SHURA, 3, DT2_NM_RETRIEVAL_FEE, 0, 0},
        {WORLD_RETRIEVAL_PHOSANI, DT2_NPC_PHOSANI_SISTER, 3, DT2_NM_RETRIEVAL_FEE, 0, 0},
        {WORLD_RETRIEVAL_TOB, TOB_LOC_GRAVESTONE, 1, TOB_WIPE_RETRIEVAL_FEE_GP, 3657, 3215},
        {WORLD_RETRIEVAL_TOB, TOB_LOC_GRAVESTONE, 1, TOB_WIPE_RETRIEVAL_FEE_GP, 3657, 3223},
        {WORLD_RETRIEVAL_TOA, TOA_LOC_RETRIEVAL_CHEST, 1, 0, 3366, 9115},
        {WORLD_RETRIEVAL_NEX, NM_LOC_NEX_RETRIEVAL, 1, 100000, 2858, 5216},
        {WORLD_RETRIEVAL_NEX, NM_LOC_NEX_RETRIEVAL, 1, 100000, 2901, 5200},
    };
    world_env_retire(E, 0);
    world_env_spawn(E, 0);
    const OsrsQuestDef* ds2 = &OSRS_QUEST_DEFS[OSRS_QUEST_DRAGONSLAYER2];
    osrs_quest_var_set(AG->quest, ds2->progress, ds2->endstate);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint16_t id = cases[i].id;
        uint32_t fee = cases[i].fee;
        osrs_obj_inv_clear(&AG->inv);
        give(WHIP, 4);
        world_retrieval_store(W, 0, cases[i].service, fee);
        if (cases[i].service == WORLD_RETRIEVAL_TOA) fee = world_grave_fee_item(world_death_value(WHIP));
        give(WORLD_OBJ_COINS, fee);
        int c;
        if (cases[i].x) {
            place_at(cases[i].x, cases[i].y, 0);
            WorldLoc chest = world_quest_loc_near(W, AG, id, 5);
            if (chest.src == WORLD_NONE32 || !place_by_loc(chest, 3)) world_abort("missing reachable retrieval chest");
            c = loc_class(chest, cases[i].op);
        } else {
            uint32_t spawn = spawn_of(id);
            place_by_npc(spawn);
            if (cases[i].service == WORLD_RETRIEVAL_VORKATH)
                CHECK(npc_class(spawn, 3), "Torfinn %u still offers travel alongside retrieval", id);
            c = npc_class(spawn, cases[i].op);
        }
        CHECK(c && !W->econ->ge_mask[0], "%u op %u available with an empty GE at %d,%d,%u", id, cases[i].op, AG->p.x, AG->p.y, AG->plane);
        CHECK(fee && observed_slots(WHIP) == 3 && observed_slots(WORLD_OBJ_COINS) == 1, "%u shows protected items and payment", id);
        uint64_t paid = W->tally[0].retrieval_fees;
        act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 5);
        CHECK(held(WHIP) == 4 && !held(WORLD_OBJ_COINS) && W->tally[0].retrieval_fees == paid + fee &&
                  observed_slots(WHIP) == 4 && !observed_slots(WORLD_OBJ_COINS),
              "%u op %u returns the lost whip and removes %u coins from the visible inventory", id, cases[i].op, fee);
    }
}

int main(void) {
    test_minigame_spell();
    test_kolodion_talk();
    test_minigame_turn_ins();
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 2, 1, over, 2);
    E = &v.envs[0], W = E->world;
    drive(0);
    test_fishing();
    test_singles();
    test_production();
    test_compost();
    test_selection_and_fire();
    test_pvp_lock_approach();
    test_paid_retrieval();
    test_alchemy_target();
    test_quest_pickup();
    test_superheat_targets();
    CHECK(!illegal, "no masked actions submitted");
    printf("test_world_v17_masks: %d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails ? 1 : 0;
}
