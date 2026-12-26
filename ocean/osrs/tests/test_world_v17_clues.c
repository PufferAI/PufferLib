/* Quest items through the real masks, including a complete X Marks the Spot. Travel and losses are staged. */
#include "ocean/osrs/tests/world_heads_fixture.h"

enum { VEOS_LUMBRIDGE = 8632, VEOS_SARIM = 1063, GHOST_ALTAR = 2146, VYVIN_CUPBOARD = 2271 };

static uint32_t progress(int quest) {
    return osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[quest].progress);
}

static void no_clue(void) {
    const uint8_t blank[8] = {0};
    CHECK(!memcmp(obs() + WOBS_CLUE_AT, blank, sizeof(blank)), "stale or unsolicited clue feedback at tick %u", W->tick);
}

static void held_op(uint16_t obj) {
    int c = inv_class(obj, 1);
    CHECK(c, "missing first op for %s", osrs_obj_gameval_name(obj));
    act[WHEAD_INV] = c;
    tick();
}

static void read_clue(int kind, const char* text, int heat, int comparison) {
    uint16_t obj = world_quest_xm_item((uint32_t)kind + 2);
    no_clue();
    held_op(obj);
    const uint8_t* h = obs() + WOBS_MH_AT + WOBS_MH_A;
    unsigned id = h[3] + 256u * h[4];
    CHECK(id && id <= sizeof(OSRS_QUEST_STRINGS) / sizeof(OSRS_QUEST_STRINGS[0]) && strstr(OSRS_QUEST_STRINGS[id - 1], text),
          "expected %s on clue page (text %u)", text, id);
    const uint8_t* clue = obs() + WOBS_CLUE_AT;
    for (int i = 0; i < 4; i++) CHECK(clue[i] == (i == kind ? 255 : 0), "wrong clue kind %d byte %d", kind, i);
    CHECK(clue[4] == 31 * heat, "expected heat %d, got %u", heat, clue[4]);
    for (int i = 1; i <= 3; i++) CHECK(clue[4 + i] == (i == comparison ? 255 : 0), "wrong orb comparison %d byte %d", comparison, i);
    CHECK(!inv_class(obj, 1), "open clue still offers inventory ops");
    CHECK(dialog(NULL, 0) && held(obj) == 1 && progress(OSRS_QUEST_XMARKSTHESPOT) == (uint32_t)kind + 2,
          "reading changed the clue or quest stage");
    no_clue();
}

static void dig(int x, int y, uint16_t spade) {
    world_agent_place(W, 0, (uint32_t)x, (uint32_t)y, 0);
    tick();
    no_clue();
    held_op(spade);
    CHECK(dialog(NULL, 0), "dig at %d,%d did not finish", x, y);
    no_clue();
}

static void bank_one(uint16_t obj) {
    int slot = inv_slot(obj);
    CHECK(slot >= 0 && wb_deposit(&W->banks[0], &AG->inv, slot, 1) == WB_OK, "deposit %s", osrs_obj_gameval_name(obj));
}

static void withdraw_one(uint16_t obj) {
    int slot = wb_find(&W->banks[0], obj);
    CHECK(!held(obj) && slot >= 0 && wb_withdraw(&W->banks[0], &AG->inv, slot, 1, 0, 0) == WB_OK,
          "banked %s was duplicated or lost", osrs_obj_gameval_name(obj));
}

static void x_marks_the_spot(void) {
    const char* accept[] = {"I'm looking for a quest.", "Can I help?", "Yes."};
    const int spots[][2] = {{3230, 3209}, {3203, 3212}, {3109, 3264}, {3078, 3259}};
    const char* pages[] = {"Bob", "castle", "warm", "ESBZOPS QJH QFO"};
    uint32_t lum = spawn_of(VEOS_LUMBRIDGE), sarim = spawn_of(VEOS_SARIM);
    uint16_t spade = obj_named("spade");
    CHECK(osrs_obj_inv_add(&AG->inv, spade, 1), "spade setup");
    CHECK(talk(lum, 1) && dialog(accept, 3) && held(WORLD_XM_BOB), "Veos did not issue the first clue");
    for (int k = 0; k < 4; k++) {
        uint32_t stage = (uint32_t)k + 2;
        uint16_t clue = world_quest_xm_item(stage), next = world_quest_xm_item(stage + 1);
        bank_one(clue);
        CHECK(talk(lum, 1) && dialog(NULL, 0), "banked clue check-in at stage %u", stage);
        withdraw_one(clue);
        take_all(clue);
        CHECK(talk(k % 2 ? sarim : lum, 1) && dialog(NULL, 0) && held(clue) == 1 && progress(OSRS_QUEST_XMARKSTHESPOT) == stage,
              "Veos failed to replace lost clue at stage %u", stage);
        place_at(3221, 3218, 0);
        read_clue(k, pages[k], k == 2 ? 4 : 0, 0);
        if (k == 2) {
            /* Being on another plane is ice cold; feeling compares samples, not the intervening walk. */
            world_agent_place(W, 0, 3109, 3264, 1);
            tick();
            read_clue(k, "ice cold", 1, 2);
            world_agent_place(W, 0, 3113, 3264, 0);
            tick();
            read_clue(k, "incredibly hot", 7, 1);
            read_clue(k, "incredibly hot", 7, 3);
            world_agent_place(W, 0, 3112, 3267, 0);
            tick();
            read_clue(k, "visibly shaking", 8, 0);
        }
        if (k == 2) dig(3113, 3264, spade);
        else dig(3221, 3218, spade);
        CHECK(progress(OSRS_QUEST_XMARKSTHESPOT) == stage && held(clue) == 1 && !held(next), "wrong dig advanced stage %u", stage);
        if (!k) {
            bank_one(clue);
            world_env_observe(E, 0);
            CHECK(obs()[WOBS_REQUIRE_AT + 6] == WOBS_REQ_BANKED &&
                  wobs_quest_requirement(AG, OSRS_QUEST_XMARKSTHESPOT) == WOBS_REQ_INTERACT, "a banked clue does not block digging");
        }
        dig(spots[k][0], spots[k][1], spade);
        CHECK(progress(OSRS_QUEST_XMARKSTHESPOT) == stage + 1 && !held(clue) && held(next) == 1, "right dig failed at stage %u", stage);
    }
    bank_one(WORLD_XM_CASKET);
    dig(3078, 3259, spade);
    withdraw_one(WORLD_XM_CASKET);
    take_all(WORLD_XM_CASKET);
    dig(3078, 3259, spade);
    CHECK(held(WORLD_XM_CASKET) == 1 && progress(OSRS_QUEST_XMARKSTHESPOT) == 6, "lost casket not replaced");
    held_op(WORLD_XM_CASKET);
    CHECK(AG->modal == WORLD_MODAL_DIALOG && dialog(NULL, 0) && held(WORLD_XM_CASKET), "opening Veos's casket lost the treasure");
    CHECK(talk(sarim, 1) && dialog(NULL, 0) && !held(WORLD_XM_CASKET) && osrs_quest_status(AG->quest, OSRS_QUEST_XMARKSTHESPOT) == OSRS_QUEST_DONE,
          "casket hand-in failed");
}

static WorldLoc by_loc(uint16_t cache_id) {
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        if (W->s->loc_def_cache_id[W->s->locs[i].def] != cache_id) continue;
        WorldLoc loc = static_loc(i);
        CHECK(place_by_loc(loc, 3), "cannot stand by loc %u", cache_id);
        return loc;
    }
    fprintf(stderr, "missing loc %u\n", cache_id);
    abort();
}

static void search(uint16_t cache_id) {
    int c = loc_class(by_loc(cache_id), 1);
    CHECK(c, "first op masked on loc %u", cache_id);
    act[WHEAD_PRIMARY] = c;
    tick();
    CHECK(dialog(NULL, 0), "interaction did not finish on loc %u", cache_id);
}

static void drain_key(void) {
    uint16_t water = obj_named("bucket_water"), key = obj_named("silverlight_key_3");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_DEMONSLAYER].progress, 2);
    CHECK(osrs_obj_inv_add(&AG->inv, water, 2), "water setup");
    for (int pass = 0; pass < 2; pass++) {
        WorldLoc drain = by_loc(2843);
        CHECK(use_on_loc(water, drain) && dialog(NULL, 0), "pour through drain, pass %d", pass);
        place_at(3226, 9897, 0);
        int take = obj_take_class(key);
        CHECK(take, "no key in sewer on pass %d", pass);
        act[WHEAD_PRIMARY] = take;
        tick();
        UNTIL(held(key), 10);
        CHECK(held(key) == 1, "key pickup failed on pass %d", pass);
        take_all(key);
    }
}

static void recover_items(void) {
    uint16_t skull = obj_named("ghostskull"), portrait = obj_named("knights_portrait"), key = obj_named("princeskey");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress, 3);
    search(GHOST_ALTAR);
    CHECK(held(skull) && progress(OSRS_QUEST_RESTLESSGHOST) == 4, "initial skull search");
    bank_one(skull);
    search(GHOST_ALTAR);
    CHECK(obs()[WOBS_REQUIRE_AT + 4] == WOBS_REQ_BANKED, "banked skull shown as lost despite no replacement");
    withdraw_one(skull);
    take_all(skull);
    search(GHOST_ALTAR);
    CHECK(held(skull) == 1 && progress(OSRS_QUEST_RESTLESSGHOST) == 4, "empty altar did not replace lost skull");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_KNIGHTSSWORD].progress, 5);
    search(VYVIN_CUPBOARD);
    CHECK(held(portrait) == 1 && progress(OSRS_QUEST_KNIGHTSSWORD) == 5, "lost portrait at stage 5");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRINCEALIRESCUE].progress, 50);
    uint32_t cash = held(WE_OBJ_COINS);
    CHECK(talk(spawn_of(4274), 1) && dialog(NULL, 0) && held(key) == 1 && held(WE_OBJ_COINS) + 15 == cash &&
          progress(OSRS_QUEST_PRINCEALIRESCUE) == 50, "Leela's replacement after tying Keli");

    uint16_t note = obj_named("piratemessage");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PIRATESTREASURE].progress, 2);
    CHECK(osrs_obj_inv_add(&AG->inv, note, 1), "pirate note setup");
    tick();
    held_op(note);
    CHECK(dialog(NULL, 0) && progress(OSRS_QUEST_PIRATESTREASURE) == 3, "read the note after losing the chest key");
    take_all(note);
    search(2079);
    CHECK(held(note) == 1, "reopen the chest for a lost note");

    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress, 1);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_VAR_COOK_EGG, 1);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_VAR_COOK_FLOUR, 1);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_VAR_COOK_MILK, 1);
    CHECK(talk(spawn_of(4626), 1) && dialog(NULL, 0) && osrs_quest_status(AG->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_DONE,
          "Cook's interrupted final hand-in");
    drain_key();
}

static void transformed_npcs(void) {
    uint16_t cake = obj_named("cake"), beef = obj_named("raw_beef");
    uint32_t child = spawn_of(1968), croc = spawn_of(11512);
    osrs_obj_inv_clear(&AG->inv);
    CHECK(osrs_obj_inv_add(&AG->inv, cake, 2), "cake setup");
    place_by_npc(child);
    CHECK(select_item(cake) && npc_class(child, 1), "cannot give cake to the crying child");
    act[WHEAD_PRIMARY] = npc_class(child, 1);
    tick();
    CHECK(dialog(NULL, 0) && held(cake) == 1 && npc_class(child, 1), "child did not accept cake or lost Talk-to");
    int slot = inv_slot(cake);
    CHECK(slot >= 0 && !mask()[WMASK_INV + WACT_INV_USE + slot], "calmed child still offers Use cake");

    CHECK(osrs_obj_inv_add(&AG->inv, beef, 1), "beef setup");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_BENEATHCURSEDSANDS].progress, 72);
    place_by_npc(croc);
    CHECK(select_item(beef) && npc_class(croc, 1), "cannot feed the visible crocodile");
    act[WHEAD_PRIMARY] = npc_class(croc, 1);
    tick();
    CHECK(!held(beef) && progress(OSRS_QUEST_BENEATHCURSEDSANDS) == 76, "feeding failed to clear the stepping stones");
    for (int k = 0; k < OA->n_npc; k++) CHECK(OA->npc[k].idx != croc, "crocodile still visible after feeding");
}

int main(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = v.envs;
    W = E->world;
    drive(0);
    osrs_obj_inv_clear(&AG->inv);
    x_marks_the_spot();
    recover_items();
    transformed_npcs();
    CHECK(!illegal, "%d masked actions", illegal);
    printf("test_world_v17_clues: %d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails != 0;
}
