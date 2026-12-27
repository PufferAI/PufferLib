/* Quest dialogue through live IFACE choices, current journal hints and map contacts. */
#include "ocean/osrs/tests/world_heads_fixture.h"

enum { COOK = 4626, FRED = 732, VEOS_LUMBRIDGE = 8632, VEOS_SARIM = 1063 };

static void stage(int quest, uint32_t value) {
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[quest].progress, value);
}

static const char* displayed_text(void) {
    const uint8_t* h = obs() + WOBS_MH_AT + WOBS_MH_A;
    unsigned text = h[3] + 256u * h[4];
    if (text > sizeof(OSRS_QUEST_STRINGS) / sizeof(OSRS_QUEST_STRINGS[0])) world_abort("invalid dialogue text");
    return text ? OSRS_QUEST_STRINGS[text - 1] : "";
}

static void check_menu(const char* const* options, int n) {
    UNTIL(obs()[WOBS_MH_AT + WOBS_MH_A + 1] == 255, 20);
    const uint8_t* h = obs() + WOBS_MH_AT + WOBS_MH_A;
    CHECK(AG->modal == WORLD_MODAL_DIALOG && h[0] == n && h[1] == 255, "expected %d dialogue options", n);
    CHECK(!(h[7] | h[8] | h[9]), "menu exposed a future quest or effect");
    const uint8_t* choices = mask() + WMASK_IFACE + WIF_WIN;
    for (int k = 0; k < WOBS_WIN; k++) {
        CHECK(choices[k] == (k < n), "wrong menu mask at slot %d", k);
        if (k >= n) continue;
        const uint8_t* r = obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
        unsigned text = r[4] + 256u * r[5];
        CHECK(text && text <= sizeof(OSRS_QUEST_STRINGS) / sizeof(OSRS_QUEST_STRINGS[0]) &&
              !strcmp(OSRS_QUEST_STRINGS[text - 1], options[k]), "slot %d did not show %s", k, options[k]);
        CHECK(!(r[0] | r[1] | r[2] | r[3]), "option %d exposed an item or effect", k);
    }
}

static void check_contact(uint32_t spawn) {
    uint32_t tile = W->s->npc_spawns[spawn].tile;
    uint8_t expected[3];
    wobs_compass_encode(E->obs->st, AG->p.x, AG->p.y, osrs_world_tile_x(tile), osrs_world_tile_y(tile), expected);
    CHECK(!memcmp(obs() + WOBS_EXT_COMPASS + 7 * 3, expected, 3), "wrong compass contact for npc %u", W->s->npc_spawns[spawn].npc);
}

static void cook(void) {
    uint16_t milk = obj_named("bucket_milk"), egg = obj_named("egg"), flour = obj_named("pot_flour");
    const uint8_t* req = obs() + WOBS_REQUIRE_AT;
    const char* opening[] = {"What's wrong?", "You're a cook, why don't you bake me a cake?", "You don't look very happy.", "Nice hat!"};
    const char* accept[] = {"Yes.", "Actually, I know where to find this stuff."};
    CHECK(talk(spawn_of(COOK), 1), "talk to Cook");
    CHECK(!strcmp(displayed_text(), "What am I to do?"), "Cook's opening page");
    check_menu(opening, 4);
    CHECK(!*displayed_text(), "stale text on untitled menu");
    uint32_t before = W->tick;
    CHECK(!talk(spawn_of(FRED), 1) && W->tick == before, "Cook's menu is not a successful Talk-to Fred");
    CHECK(!pick_option(accept, 2) && !act[WHEAD_IFACE], "cannot answer a future question");
    const char* preferred[] = {opening[3], opening[0]};
    CHECK(pick_option(preferred, 2) && act[WHEAD_IFACE] == WIF_WIN + 3, "menu order overrode the requested preference");
    CHECK(pick_option(opening, 1) && act[WHEAD_IFACE] == WIF_WIN, "pick the visible opening question");
    tick();
    const char* yes_no[] = {"Yes.", "No."};
    check_menu(yes_no, 2);
    CHECK(!strcmp(displayed_text(), "Start the Cook's Assistant quest?"), "unknown question behind Yes/No");
    CHECK(dialog(accept, 2) && osrs_quest_status(AG->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_IN_PROGRESS,
          "Cook's Assistant not startable through visible choices");
    CHECK(osrs_obj_inv_add(&AG->inv, milk, 1) && talk(spawn_of(COOK), 1), "start partial hand-in");
    CHECK(req[0] == WOBS_REQ_INTERACT && req[1] == WOBS_REQ_MISSING, "missing ingredients not in journal");
    CHECK(wb_put(&W->banks[0], egg, 1) == WB_OK, "bank egg");
    world_env_observe(E, 0);
    CHECK(req[1] == WOBS_REQ_BANKED, "banked egg shown as lost");

    /* The Cook asks the same question whether this visit can finish the quest or not. */
    uint8_t page[WOBS_SIDE_AT - WOBS_MH_AT], records[WOBS_MREC * WOBS_MREC_BYTES];
    memcpy(page, obs() + WOBS_MH_AT, sizeof(page));
    memcpy(records, obs() + WOBS_MREC_AT, sizeof(records));
    CHECK(page[WOBS_MH_A + 1] == 128 && !mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE], "expected an auto-continued page");
    CHECK(osrs_obj_inv_add(&AG->inv, egg, 1) && osrs_obj_inv_add(&AG->inv, flour, 1), "all ingredients");
    world_env_observe(E, 0);
    CHECK(!memcmp(page, obs() + WOBS_MH_AT, sizeof(page)) && !memcmp(records, obs() + WOBS_MREC_AT, sizeof(records)),
          "completion leaked into the current page");
    CHECK(req[1] == WOBS_REQ_INTERACT && req[2] == WOBS_REQ_INTERACT && held(milk) && held(egg) && held(flour),
          "journal must update without consuming items");
    take_all(egg);
    take_all(flour);
    CHECK(dialog(NULL, 0) && !held(milk) && req[0] == WOBS_REQ_GIVEN, "handed milk not reflected in the journal");
    CHECK(osrs_obj_inv_add(&AG->inv, milk, 1) && talk(spawn_of(COOK), 1), "return with duplicate milk");
    const char* followup[] = {"I'll get right on it.", "Can you remind me how to find these things again?"};
    check_menu(followup, 2);
    const char* reminder[] = {followup[1], "I've got all the information I need. Thanks."};
    CHECK(dialog(reminder, 2) && held(milk) && req[0] == WOBS_REQ_GIVEN, "reminder consumed previously delivered milk");
    CHECK(osrs_obj_inv_add(&AG->inv, egg, 1) && osrs_obj_inv_add(&AG->inv, flour, 1), "remaining ingredients");
    CHECK(talk(spawn_of(COOK), 1) && dialog(NULL, 0) && held(milk) && !held(egg) && !held(flour) &&
          osrs_quest_status(AG->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_DONE, "remaining hand-in consumed a duplicate or failed to finish");
    CHECK(!(req[0] | req[1] | req[2]), "stale ingredients after completion");
    osrs_obj_inv_clear(&AG->inv);
}

static void stages(void) {
    uint16_t wool = obj_named("ball_of_wool"), shears = obj_named("shears");
    uint32_t fred = spawn_of(FRED);
    stage(OSRS_QUEST_SHEEPSHEARER, 17);
    CHECK(talk(fred, 1), "ask Fred for help");
    const char* help[] = {"How do I shear sheep, again?", "Remind me how to spin wool.", "Yeah, I think so."};
    check_menu(help, 3);
    uint8_t menu[WOBS_SIDE_AT - WOBS_MH_AT], records[WOBS_MREC * WOBS_MREC_BYTES];
    memcpy(menu, obs() + WOBS_MH_AT, sizeof(menu));
    memcpy(records, obs() + WOBS_MREC_AT, sizeof(records));
    CHECK(osrs_obj_inv_add(&AG->inv, shears, 1), "already have shears");
    world_env_observe(E, 0);
    CHECK(!memcmp(menu, obs() + WOBS_MH_AT, sizeof(menu)) && !memcmp(records, obs() + WOBS_MREC_AT, sizeof(records)),
          "Fred's conditional gift changed the visible menu");
    take_all(shears);
    act[WHEAD_IFACE] = WIF_WIN;
    tick();
    UNTIL(obs()[WOBS_MH_AT + WOBS_MH_A + 2] == OSRS_QN_PAGE_OBJBOX * 32, 10);
    CHECK(held(shears) && window_slot(shears) == 0, "Fred's gift must appear on the object page");
    const char* spin[] = {"Yes, I know how to spin wool."};
    CHECK(dialog(spin, 1), "finish Fred's help dialogue");
    CHECK(osrs_obj_inv_add(&AG->inv, wool, 3), "wool setup");
    world_env_observe(E, 0);
    CHECK(obs()[WOBS_REQUIRE_AT + 3] == 245, "partial delivery should leave one ball outstanding");
    CHECK(talk(fred, 1) && dialog(NULL, 0) && !held(wool) && obs()[WOBS_REQUIRE_AT + 3] == 245, "partial wool hand-in");
    CHECK(osrs_obj_inv_add(&AG->inv, wool, 2), "surplus wool");
    world_env_observe(E, 0);
    CHECK(obs()[WOBS_REQUIRE_AT + 3] == 255, "journal still missing wool");
    CHECK(talk(fred, 1) && dialog(NULL, 0) && held(wool) == 1 && osrs_quest_status(AG->quest, OSRS_QUEST_SHEEPSHEARER) == OSRS_QUEST_DONE,
          "delivery must take only the outstanding ball");
    osrs_obj_inv_clear(&AG->inv);
    stage(OSRS_QUEST_RESTLESSGHOST, 4);
    stage(OSRS_QUEST_RUNEMYSTERIES, 3);
    world_env_observe(E, 0);
    CHECK(obs()[WOBS_REQUIRE_AT + 4] == WOBS_REQ_MISSING && obs()[WOBS_REQUIRE_AT + 5] == WOBS_REQ_MISSING, "missing skull and package");
    CHECK(wb_put(&W->banks[0], WOBS_RESEARCH_PACKAGE, 1) == WB_OK, "bank package");
    world_env_observe(E, 0);
    CHECK(obs()[WOBS_REQUIRE_AT + 5] == WOBS_REQ_BANKED, "banked package shown as lost");
    CHECK(osrs_obj_inv_add(&AG->inv, obj_named("ghostskull"), 1) && osrs_obj_inv_add(&AG->inv, obj_named("research_package"), 1), "courier setup");
    world_env_observe(E, 0);
    CHECK(obs()[WOBS_REQUIRE_AT + 4] == WOBS_REQ_INTERACT && obs()[WOBS_REQUIRE_AT + 5] == WOBS_REQ_INTERACT, "held skull and package");
    stage(OSRS_QUEST_RESTLESSGHOST, 0);
    stage(OSRS_QUEST_RUNEMYSTERIES, 0);
    osrs_obj_inv_clear(&AG->inv);
}

static void x_marks(void) {
    const char* accept[] = {"I'm looking for a quest.", "Can I help?", "Yes."};
    uint32_t lum = spawn_of(VEOS_LUMBRIDGE), sarim = spawn_of(VEOS_SARIM);
    place_by_npc(sarim);
    for (int k = 0; k < OA->n_npc; k++) CHECK(OA->npc[k].idx != sarim, "Veos on the pier before accepting");
    CHECK(talk(lum, 1) && dialog(accept, 3), "accept X Marks");
    const uint8_t* req = obs() + WOBS_REQUIRE_AT;
    CHECK(req[6] == WOBS_REQ_INTERACT && req[7] == WOBS_REQ_MISSING, "journal missing clue or spade state");
    check_contact(lum);
    take_all(WORLD_XM_BOB);
    CHECK(osrs_obj_inv_add(&AG->inv, SKILL_FARM_SPADE, 1), "spade setup");
    for (uint32_t s = 2; s <= 5; s++) {
        uint16_t clue = world_quest_xm_item(s);
        stage(OSRS_QUEST_XMARKSTHESPOT, s);
        world_env_observe(E, 0);
        CHECK(req[6] == WOBS_REQ_MISSING && req[7] == WOBS_REQ_INTERACT, "missing clue at stage %u", s);
        check_contact(lum);
        CHECK(wb_put(&W->banks[0], clue, 1) == WB_OK, "bank clue");
        world_env_observe(E, 0);
        CHECK(req[6] == WOBS_REQ_BANKED, "bank-only change not in journal at stage %u", s);
        check_contact(lum);
        int slot = wb_find(&W->banks[0], clue);
        if (slot < 0) world_abort("banked clue missing");
        wb_take(&W->banks[0], slot, 1, 0);
        world_env_observe(E, 0);
        check_contact(lum);
        CHECK(osrs_obj_inv_add(&AG->inv, clue, 1), "restore clue");
        world_env_observe(E, 0);
        CHECK(req[6] == WOBS_REQ_INTERACT, "held clue missing at stage %u", s);
        check_contact(lum);
        take_all(clue);
    }
    stage(OSRS_QUEST_XMARKSTHESPOT, 6);
    world_env_observe(E, 0);
    CHECK(req[6] == WOBS_REQ_MISSING, "cannot deliver a lost casket");
    CHECK(osrs_obj_inv_add(&AG->inv, WORLD_XM_CASKET, 1), "casket setup");
    world_env_observe(E, 0);
    check_contact(lum);
    place_by_npc(sarim);
    check_contact(sarim);
    uint16_t egg = obj_named("egg");
    CHECK(osrs_obj_inv_add(&AG->inv, egg, 25), "one free slot");
    world_env_observe(E, 0);
    CHECK(npc_class(sarim, 1) && !npc_class(sarim, 3) && !npc_class(sarim, 4), "voyages before hand-in");
    CHECK(req[6] == WOBS_REQ_SPACE && talk(sarim, 1) && dialog(NULL, 0) && held(WORLD_XM_CASKET), "blocked casket hand-in");
    CHECK(osrs_obj_inv_del(&AG->inv, egg, 1) == 1, "two free slots");
    world_env_observe(E, 0);
    CHECK(req[6] == WOBS_REQ_INTERACT && talk(sarim, 1) && dialog(NULL, 0) && !held(WORLD_XM_CASKET) &&
          osrs_quest_status(AG->quest, OSRS_QUEST_XMARKSTHESPOT) == OSRS_QUEST_DONE, "casket hand-in with exactly two slots");
    CHECK(npc_class(sarim, 3) && npc_class(sarim, 4), "voyages missing after hand-in");
    place_by_npc(lum);
    for (int k = 0; k < OA->n_npc; k++) CHECK(OA->npc[k].idx != lum, "Veos still at Lumbridge after hand-in");
    osrs_obj_inv_clear(&AG->inv);
}

static void held_message(void) {
    stage(OSRS_QUEST_PIRATESTREASURE, 2);
    CHECK(osrs_obj_inv_add(&AG->inv, obj_named("chest_key"), 1), "pirate key");
    world_env_observe(E, 0);
    uint8_t before[3];
    memcpy(before, obs() + WOBS_EXT_COMPASS + 7 * 3, sizeof(before));
    CHECK(before[0] | before[1] | before[2], "missing Pirate's Treasure contacts");
    CHECK(osrs_obj_inv_add(&AG->inv, obj_named("piratemessage"), 1), "pirate message");
    world_env_observe(E, 0);
    CHECK(!memcmp(before, obs() + WOBS_EXT_COMPASS + 7 * 3, sizeof(before)), "compass disclosed a held Read step");
    stage(OSRS_QUEST_PIRATESTREASURE, 3);
    world_env_observe(E, 0);
    CHECK(!memcmp(before, obs() + WOBS_EXT_COMPASS + 7 * 3, sizeof(before)), "compass disclosed a future dig step");
    const uint8_t blank[8] = {0};
    CHECK(!memcmp(obs() + WOBS_REQUIRE_AT, blank, sizeof(blank)), "stale requirements from a different quest");
}

int main(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = v.envs;
    W = E->world;
    drive(0);
    osrs_obj_inv_clear(&AG->inv);
    cook();
    stages();
    x_marks();
    held_message();
    CHECK(!illegal, "%d masked actions", illegal);
    printf("test_world_v17_dialog: %d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails != 0;
}
