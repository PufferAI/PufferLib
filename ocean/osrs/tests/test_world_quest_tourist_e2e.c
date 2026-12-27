/* Desert heat and The Tourist Trap through the osrs_world env's action heads (world_heads_fixture.h: every class checked against the mask).
   Setup only places the agent next to the next target, seeds levels (every skill 99, so the stat_random steps rarely fail and are retried)
   and adds what a player would have bought (Shantay pass, desert clothes, waterskins, bronze bars, hammer, feathers, coins).
   - desert heat: entering starts the timer from the worn gear (150 ticks bare, +20 a desert robe, -40 an adamant platebody), a due tick evaporates a
     jug of water and takes a dose from the emptiest waterskin, with no water it hits 1..10, the Shantay gate out of the desert clears it
   - the quest from Irena to Irena: the Shantay gate, the captain's duel, the camp gate, the slave's clothes, the mine, the guard's pineapple,
     Al Shabim's plans from Captain Siad's chest, the prototype dart on the experimental anvil, the mine carts, the winch, the flatback cart;
     caught once on the way (a camp guard) and out of the cell through the window, the rocks and the cliff; done with the cache QP, the two
     4,650 xp picks, 6 bronze darts, the wrought iron key and the slave robes */
#include "ocean/osrs/tests/world_heads_fixture.h"

enum {
    LOC_SHANTAY_GATE = 4031, LOC_CAMP_GATE_L = 2673, LOC_CURTAIN = 1533, LOC_LADDER = 18903, LOC_LADDER_TOP = 18904, LOC_SIAD_BOOKCASE = 2678,
    LOC_SIAD_CHEST = 2677, LOC_MINE_DOOR = 2675, LOC_MINE_EXIT = 2690, LOC_CAVE_L = 2699, LOC_CAVE_R = 2698, LOC_BARREL_EMPTY = 2681,
    LOC_MINECART = 2684, LOC_WINCH_BUCKET = 18951, LOC_WINCH = 18888, LOC_FLATBACK = 2682, LOC_TENT_DOOR = 2700,
    LOC_ANVIL = 2672, LOC_CELL_BARS = 2679, LOC_ROCK = 18871, LOC_CLIFF_UP = 18923, LOC_CLIFF_DOWN = 18924,
};
enum {
    NPC_IRENA = 6233, NPC_CAPTAIN = 4635, NPC_SLAVE = 6232, NPC_GUARD_STILL_2 = 4667, NPC_GUARD_1 = 4660,
    NPC_SHABIM = 4637, NPC_BGUARD = 4639, NPC_SIAD = 15049, NPC_ANA = 4629, NPC_DRIVER = 4653,
};

static uint32_t prog(void) { return osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_TOURISTTRAP].progress); }

static void add(const char* name, uint32_t n) {
    if (!osrs_obj_inv_add(&AG->inv, obj_named(name), n)) world_abort("tourist e2e: inventory full");
}

/** The static placement of loc cache id at exactly x, y, plane. */
static WorldLoc loc_at(uint32_t cache_id, int x, int y, int plane) {
    uint32_t tile = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane);
    for (uint32_t i = 0; i < W->s->loc_count; i++)
        if (W->s->loc_def_cache_id[W->s->locs[i].def] == cache_id && loc_tile(i) == tile) return static_loc(i);
    fprintf(stderr, "no loc %u at %d,%d,%d\n", cache_id, x, y, plane);
    world_abort("tourist e2e: loc not placed");
    return (WorldLoc){0};
}

/** The static spawn of npc nearest x, y. */
static uint32_t spawn_near(uint16_t npc, int x, int y) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint32_t t = W->s->npc_spawns[i].tile;
        int d = cheb((int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), x, y);
        if (W->s->npc_spawns[i].npc == npc && d < best_d) best = i, best_d = d;
    }
    if (best == WORLD_NONE32) world_abort("tourist e2e: npc not spawned");
    return best;
}

static int settled(void) {
    return AG->modal == WORLD_MODAL_NONE && AG->delay_state == WORLD_DELAY_NONE && AG->ix.kind == WORLD_TARGET_NONE && AG->route_i >= AG->route_n;
}

/** Steps until the agent is idle, picking at every menu the first of opts it shows (IFACE window class). 0 at a menu without one. */
static int converse(const char* const* opts, int n) {
    for (int t = 0; t < 800; t++) {
        uint16_t node = world_quest_dialog_node(W, 0);
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            int pick = -1;
            for (int o = 0; o < n && pick < 0; o++)
                for (int k = 0; k < m->a && pick < 0; k++)
                    if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], opts[o])) pick = k;
            if (pick < 0 || !mask()[WMASK_IFACE + WIF_WIN + pick]) {
                printf("  menu without a listed option:");
                for (int k = 0; k < m->a; k++) printf(" [%s]", OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text]);
                printf("\n");
                return 0;
            }
            act[WHEAD_IFACE] = WIF_WIN + pick;
        } else if (t && settled()) {
            return 1;
        }
        tick();
    }
    return 0;
}

#define SAY(...) converse((const char* const[]){__VA_ARGS__}, sizeof((const char* const[]){__VA_ARGS__}) / sizeof(const char*))

/** op on loc l through its PRIMARY class from where the agent stands. */
static int op_loc(WorldLoc l, int op) {
    for (int attempt = 0; attempt < 3; attempt++) {
        int c = loc_class(l, op);
        if (c) {
            act[WHEAD_PRIMARY] = c;
            return 1;
        }
        tick();
    }
    loc_debug("op_loc", l);
    return 0;
}

static int click_loc(WorldLoc l, int op, const char* const* opts, int n) { return op_loc(l, op) && converse(opts, n); }

#define CLICK(l, op, ...) click_loc(l, op, (const char* const[]){"-", ##__VA_ARGS__}, sizeof((const char* const[]){"-", ##__VA_ARGS__}) / sizeof(const char*))

static int use_loc(const char* obj, WorldLoc l, const char* const* opts, int n) { return use_on_loc(obj_named(obj), l) && converse(opts, n); }

#define USE_LOC(obj, l, ...) use_loc(obj, l, (const char* const[]){"-", ##__VA_ARGS__}, sizeof((const char* const[]){"-", ##__VA_ARGS__}) / sizeof(const char*))

static int talk_to(uint32_t i, const char* const* opts, int n) {
    place_by_npc(i);
    for (int attempt = 0; attempt < 4 && AG->modal != WORLD_MODAL_DIALOG; attempt++) {
        int c = npc_class(i, 1);
        if (!c) {
            tick();
            continue;
        }
        act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(AG->modal == WORLD_MODAL_DIALOG || settled(), 40);
    }
    return AG->modal == WORLD_MODAL_DIALOG && converse(opts, n);
}

#define TALK(i, ...) talk_to(i, (const char* const[]){"-", ##__VA_ARGS__}, sizeof((const char* const[]){"-", ##__VA_ARGS__}) / sizeof(const char*))

static int use_npc(const char* obj, uint32_t i, const char* const* opts, int n) {
    place_by_npc(i);
    return use_on_npc(obj_named(obj), i) && converse(opts, n);
}

#define USE_NPC(obj, i, ...) use_npc(obj, i, (const char* const[]){"-", ##__VA_ARGS__}, sizeof((const char* const[]){"-", ##__VA_ARGS__}) / sizeof(const char*))

/** Removes worn obj through its EQUIP head slot class. */
static int unequip(const char* name) {
    uint16_t o = obj_named(name);
    tick();
    for (int k = 0; k < NUM_GEAR_SLOTS; k++)
        if (AG->worn.obj[WORLD_GEAR_WEARPOS[k]] == o && mask()[WMASK_EQUIP + WACT_SLOT + k]) {
            act[WHEAD_EQUIP] = WACT_SLOT + k;
            tick();
            return held(o) == 1;
        }
    return 0;
}

static int wear_slave(int on) {
    static const char* const robes[] = {"slave_shirt", "slave_robe", "slave_boots"};
    int ok = 1;
    for (int k = 0; k < 3; k++) ok &= on ? equip(obj_named(robes[k])) : unequip(robes[k]);
    return ok;
}

/* ---- desert heat ---- */

static void heat(void) {
    osrs_obj_inv_clear(&AG->inv);
    add("water_skin4", 1), add("jug_water", 1), add("desert_robe", 1), add("adamant_platebody", 1);
    uint16_t skin4 = obj_named("water_skin4"), skin3 = obj_named("water_skin3"), jug = obj_named("jug_water"), empty_jug = obj_named("jug_empty");
    place_at(3304, 3100, 0);
    tick();
    uint32_t due = AG->heat_at, start = W->tick;
    CHECK(due && due - start <= WORLD_ENV_HEAT_BASE && due - start + 2 >= WORLD_ENV_HEAT_BASE, "entering the desert starts a %d tick timer: due %u at tick %u", WORLD_ENV_HEAT_BASE, due,
          start);
    UNTIL(held(skin3), 300);
    uint32_t drank = W->tick, next = AG->heat_at;
    CHECK(held(skin3) && !held(skin4) && held(empty_jug) && !held(jug) && next - drank <= WORLD_ENV_HEAT_BASE && next - drank + 1 >= WORLD_ENV_HEAT_BASE,
          "due tick: the jug evaporates, a dose from the waterskin, next due in %u", next - drank);
    report("desert heat drink", held(skin3) && held(empty_jug), "waterskin 4 -> 3 and a jug of water emptied on the heat tick (wiki Desert heat)");
    int robe = equip(obj_named("desert_robe"));
    UNTIL(AG->heat_at != next, 300);
    uint32_t robe_gap = AG->heat_at - W->tick;
    int plate = equip(obj_named("adamant_platebody"));
    uint32_t at = AG->heat_at;
    UNTIL(AG->heat_at != at, 300);
    uint32_t both_gap = AG->heat_at - W->tick;
    printf("  intervals: robe %u, robe + platebody %u\n", robe_gap, both_gap);
    report("desert heat gear", robe && plate && robe_gap + 1 >= 170 && robe_gap <= 170 && both_gap + 1 >= 130 && both_gap <= 130,
           "desert robe +20 ticks (170), an adamant platebody -40 on top (130): wiki Desert heat, Mod Ash 150 base");
    take_all(skin3), take_all(obj_named("water_skin2")), take_all(obj_named("water_skin1"));
    int hp = AG->p.current[OSRS_SKILL_HITPOINTS];
    at = AG->heat_at;
    UNTIL(AG->heat_at != at, 300);
    int lost = hp - AG->p.current[OSRS_SKILL_HITPOINTS];
    report("desert heat thirst", lost >= 1 && lost <= 10, "no water: %d thirst damage (1..10)", lost);
    WorldLoc gate = loc_at(LOC_SHANTAY_GATE, 3302, 3116, 0);
    place_at(3304, 3115, 0);
    int out = CLICK(gate, 1);
    UNTIL(AG->heat_at == 0, 5);
    report("desert heat leave", out && AG->p.y > 3116 && AG->heat_at == 0, "the Shantay gate from the desert side: north of the gate at %d,%d, timer cleared", AG->p.x,
           AG->p.y);
    unequip("desert_robe"), unequip("adamant_platebody");
}

/* ---- The Tourist Trap ---- */

static int stage(const char* what, uint32_t want) {
    printf("  %-34s progress %u (want %u) at %d,%d,%d\n", what, prog(), want, AG->p.x, AG->p.y, AG->plane);
    CHECK(prog() == want, "%s: progress %u, want %u", what, prog(), want);
    return prog() == want;
}

static int camp_gate(int in) {
    WorldLoc gate = loc_at(LOC_CAMP_GATE_L, 3273, 3029, 0);
    place_at(in ? 3272 : 3274, 3029, 0);
    return CLICK(gate, 1) && (in ? AG->p.x >= 3274 : AG->p.x <= 3273);
}

static int caught_and_escape(void) {
    int caught = TALK(spawn_near(NPC_GUARD_1, 3280, 3026)) && AG->p.x == 3285 && AG->p.y == 3034;
    WorldLoc bars = loc_at(LOC_CELL_BARS, 3283, 3034, 0);
    int clicks = 0;
    for (; clicks < 8 && AG->p.x != 3283; clicks++) CLICK(bars, 1);
    int out = AG->p.x == 3283, bent = clicks >= 2;
    WorldLoc rock = loc_at(LOC_ROCK, 3281, 3037, 0);
    int climbed = 0;
    for (int k = 0; k < 4 && !climbed; k++) climbed = CLICK(rock, 2) && AG->p.x == 3279;
    int up = CLICK(loc_at(LOC_CLIFF_UP, 3278, 3037, 0), 1) && AG->p.x == 3276;
    int down = CLICK(loc_at(LOC_CLIFF_DOWN, 3273, 3039, 0), 1) && AG->p.x == 3269;
    WorldLoc gate = loc_at(LOC_CAMP_GATE_L, 3273, 3029, 0);
    EncounterRouteInput r = {.target_x = 3273, .target_y = 3029, .target_size = 1, .target_kind = ENCOUNTER_ROUTE_TARGET_LOC_REACH};
    r.loc = (OsrsLocReach){(int8_t)(gate.shape_angle >> 2), (uint8_t)(gate.shape_angle & 3), 1, 1, W->s->loc_defs[gate.def].block_access};
    int free = world_route(W, E->scratch[0], AG, r).outcome == 0;
    printf("  caught %d bent %d out %d rock %d cliff up %d down %d, route to the gate %d at %d,%d\n", caught, bent, out, climbed, up, down, free, AG->p.x, AG->p.y);
    report("cell escape", caught && out && climbed && up && down && free,
           "a camp guard without the slave robes: the cell; window bent, out, the rocks, up and down the cliff, the camp gate routable");
    return caught && out && climbed && up && down;
}

static int tourist_trap(void) {
    osrs_obj_inv_clear(&AG->inv);
    add("shantay_pass", 1), add("desert_shirt", 1), add("desert_robe", 1), add("desert_boots", 1), add("water_skin4", 4), add("bronze_bar", 3);
    add("hammer", 1), add("feather", 40), add("coins", 300);
    int ok = 1;

    place_at(3304, 3118, 0);
    ok &= CLICK(loc_at(LOC_SHANTAY_GATE, 3302, 3116, 0), 1, "Yeah, that poster doesn't scare me!") && AG->p.y == 3115 && !held(obj_named("shantay_pass"));
    report("Shantay gate", ok, "Go-through with a pass: the poster, the pass handed over, a disclaimer, through to %d,%d", AG->p.x, AG->p.y);

    ok &= TALK(spawn_near(NPC_IRENA, 3303, 3113), "What's the matter?", "Is there a reward if I get her back?",
               "Okay Irena, calm down. I'll get your daughter back for you.") && stage("Irena", 1);
    uint32_t captain = spawn_near(NPC_CAPTAIN, 3270, 3029);
    ok &= TALK(captain, "Wow! A real captain!", "I'd love to work for a tough guy like you!", "Can't I do something for a strong Captain like you?",
               "Sorry Sir, I don't think I can do that.", "It's a funny captain who can't fight his own battles!") && stage("captain challenged", 3);
    ok &= kill_npc(captain, 600) && SAY("-") && stage("captain killed", 4) && held(obj_named("metal_key"));
    report("captain duel", ok, "the duel dialogue then the captain killed through his Attack class: stage 4, metal key");

    ok &= camp_gate(1) && stage("camp gate", 5);
    ok &= caught_and_escape();
    if (!held(obj_named("metal_key"))) ok &= kill_npc(captain, 600) && SAY("-") && held(obj_named("metal_key"));
    ok &= camp_gate(1);
    ok &= TALK(spawn_near(NPC_SLAVE, 3303, 3025), "I've just arrived.", "Oh yes, that sounds interesting.", "What's that then?", "I can try to undo them for you.",
               "It's funny you should say that...", "Yeah, okay, let's give it a go.", "Yeah I'll give it another go.", "Yes, I'll trade.") &&
          stage("slave clothes", 8);
    ok &= wear_slave(1);
    place_at(3301, 3035, 0);
    ok &= CLICK(loc_at(LOC_MINE_DOOR, 3301, 3036, 0), 1) && stage("mine", 9);
    uint32_t cave_guard = spawn_near(NPC_GUARD_STILL_2, 3279, 9416);
    ok &= TALK(cave_guard, "I'd like to mine in a different area.", "Yes sir, you're quite right sir.", "Yes sir, we understand each other perfectly.") &&
          stage("pineapple wanted", 10);
    place_at(3278, 9427, 0);
    ok &= CLICK(loc_at(LOC_MINE_EXIT, 3278, 9426, 0), 1) && wear_slave(0) && camp_gate(0);
    report("into the mine", ok, "the slave freed and his robes traded, the mine doors in the robes, the cave guard wants a pineapple, out again");

    uint32_t shabim = spawn_near(NPC_SHABIM, 3171, 3025);
    ok &= TALK(shabim, "I am looking for a pineapple.", "Yes, I'm interested.") && stage("Bedabin key", 11);
    ok &= camp_gate(1);
    place_at(3291, 3030, 0);
    ok &= CLICK(loc_at(LOC_CURTAIN, 3291, 3030, 0), 1) && AG->p.y == 3031;
    ok &= CLICK(loc_at(LOC_LADDER, 3290, 3036, 0), 1) && AG->plane == 1;
    ok &= (place_by_loc(loc_at(LOC_SIAD_BOOKCASE, 3284, 3032, 1), 3), CLICK(loc_at(LOC_SIAD_BOOKCASE, 3284, 3032, 1), 2));
    ok &= TALK(spawn_near(NPC_SIAD, 3291, 3033), "I wanted to have a chat?", "You seem to have a lot of books!", "So, you're interested in sailing?",
               "I could tell by the cut of your jib.");
    WorldLoc chest = loc_at(LOC_SIAD_CHEST, 3292, 3033, 1);
    ok &= place_by_loc(chest, 3) && CLICK(chest, 1) && stage("plans", 12) && held(obj_named("thcaptplans"));
    ok &= (place_by_loc(loc_at(LOC_LADDER_TOP, 3290, 3036, 1), 3), CLICK(loc_at(LOC_LADDER_TOP, 3290, 3036, 1), 1)) && AG->plane == 0;
    place_at(3291, 3031, 0);
    ok &= CLICK(loc_at(LOC_CURTAIN, 3291, 3030, 0), 1) && AG->p.y == 3030 && camp_gate(0);
    report("Siad's plans", ok, "the bookcase, Captain Siad distracted by his sailing days, the chest opened with the Bedabin key: technical plans");

    ok &= TALK(shabim, "Yes, I'm very interested.", "Yes, I'm kind of curious.") && stage("shown plans", 13);
    ok &= TALK(spawn_near(NPC_BGUARD, 3170, 3045)) && AG->p.y >= 3046;
    WorldLoc anvil = loc_at(LOC_ANVIL, 3171, 3048, 0);
    for (int k = 0; k < 3 && !held(obj_named("thprotodarttip")); k++) ok &= place_by_loc(anvil, 2) && USE_LOC("bronze_bar", anvil, "Yes, I'd like to try.");
    ok &= stage("dart tip", 14);
    for (int k = 0; k < 3 && !held(obj_named("thprotodart")); k++) ok &= use_on_item(obj_named("feather"), obj_named("thprotodarttip")) && SAY("-");
    ok &= stage("prototype dart", 15);
    place_at(3169, 3046, 0);
    ok &= CLICK(loc_at(LOC_TENT_DOOR, 3169, 3046, 0), 1) && AG->p.y == 3045;
    ok &= TALK(shabim) && stage("learned darts", 16) && held(obj_named("bronze_dart")) == 6 && held(obj_named("tentipineapple"));
    report("prototype dart", ok, "the guard lets the plans in, the tip forged on the experimental anvil, feathers attached, Al Shabim's 6 darts and pineapple");

    ok &= camp_gate(1) && wear_slave(1);
    place_at(3301, 3035, 0);
    ok &= CLICK(loc_at(LOC_MINE_DOOR, 3301, 3036, 0), 1) && TALK(cave_guard) && stage("pineapple given", 17);
    place_at(3280, 9415, 0);
    ok &= CLICK(loc_at(LOC_CAVE_L, 3281, 9415, 0), 1) && AG->p.x == 3286;
    WorldLoc barrels = loc_at(LOC_BARREL_EMPTY, 3290, 9422, 0);
    ok &= place_by_loc(barrels, 2) && CLICK(barrels, 2, "Yeah, cool!") && held(obj_named("thminebarrel_empty"));
    WorldLoc lower = loc_at(LOC_MINECART, 3303, 9417, 0), upper = loc_at(LOC_MINECART, 3318, 9430, 0);
    for (int k = 0; k < 3 && AG->p.x != 3319; k++) ok &= place_by_loc(lower, 2) && CLICK(lower, 2, "Yes, of course.");
    ok &= stage("mine cart", 18);
    ok &= USE_NPC("thminebarrel_empty", spawn_near(NPC_ANA, 3302, 9466)) && stage("Ana in a barrel", 19);
    ok &= place_by_loc(upper, 2) && USE_LOC("thanainabarrel", upper) && stage("Ana on the mine cart", 20);
    for (int k = 0; k < 3 && AG->p.x != 3302; k++) ok &= place_by_loc(upper, 2) && CLICK(upper, 2, "Yes, of course.");
    WorldLoc ana_barrel = loc_at(LOC_BARREL_EMPTY, 3303, 9418, 0);
    ok &= place_by_loc(ana_barrel, 2) && CLICK(ana_barrel, 2) && stage("Ana retrieved", 21);
    WorldLoc bucket = loc_at(LOC_WINCH_BUCKET, 3292, 9423, 0);
    ok &= place_by_loc(bucket, 2) && USE_LOC("thanainabarrel", bucket, "Yes please.", "I said you were very gregarious!") && stage("Ana on the lift", 22);
    place_at(3284, 9415, 0);
    ok &= CLICK(loc_at(LOC_CAVE_R, 3283, 9415, 0), 1) && AG->p.x == 3278;
    place_at(3278, 9427, 0);
    ok &= CLICK(loc_at(LOC_MINE_EXIT, 3278, 9426, 0), 1) && AG->plane == 0 && AG->p.y < 9000;
    WorldLoc winch = loc_at(LOC_WINCH, 3279, 3017, 0);
    ok &= place_by_loc(winch, 2) && CLICK(winch, 2) && stage("Ana winched up", 24) && held(obj_named("thanainabarrel"));
    WorldLoc cart = loc_at(LOC_FLATBACK, 3287, 3023, 0);
    ok &= place_by_loc(cart, 2) && USE_LOC("thanainabarrel", cart) && stage("Ana on the cart", 25);
    ok &= TALK(spawn_near(NPC_DRIVER, 3287, 3022), "Nice cart.", "One wagon wheel says to the other, 'I'll see you around'.", "'One good turn deserves another'",
               "Fired... no, shot perhaps!", "In for a penny in for a pound.", "Well, you see, it's like this...",
               "Prison riot in ten minutes, get your cart out of here!", "You can't leave me here, I'll get killed!");
    ok &= place_by_loc(cart, 2) && CLICK(cart, 2, "Yes, I'll get on.") && stage("escaped", 26) && held(obj_named("thanainabarrel"));
    report("Ana out", ok, "barrel, mine carts both ways, the winch bucket guard flattered, the winch, the cart driver's jokes, out on the cart with Ana");

    ok &= wear_slave(0);
    uint32_t qp0 = osrs_quest_points(AG->quest), agility0 = xp(OSRS_SKILL_AGILITY);
    ok &= TALK(spawn_near(NPC_IRENA, 3303, 3113), "Agility.");
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_TOURISTTRAP];
    int done = osrs_quest_status(AG->quest, OSRS_QUEST_TOURISTTRAP) == OSRS_QUEST_DONE && osrs_quest_points(AG->quest) == qp0 + d->qp && d->qp == 2 &&
               xp(OSRS_SKILL_AGILITY) == agility0 + 2 * 46500 && held(obj_named("thgoodminekey")) &&
               held(obj_named("bronze_dart")) == 6 && held(obj_named("slave_shirt")) && !held(obj_named("thanainabarrel"));
    printf("  done: status %d, QP %u -> %u, agility +%u\n", osrs_quest_status(AG->quest, OSRS_QUEST_TOURISTTRAP), qp0, osrs_quest_points(AG->quest),
           xp(OSRS_SKILL_AGILITY) - agility0);
    report("The Tourist Trap", ok && done, "Irena: done, +%u QP (cache row), Agility picked twice (4,650 xp each, wiki: the same skill may be picked twice), wrought iron key, 6 bronze darts, slave robes", d->qp);
    return ok && done;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec v = heads_solo();
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&AG->p, (OsrsSkill)s, 99);
    tick();
    printf("desert heat\n");
    heat();
    printf("the tourist trap\n");
    tourist_trap();
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-20s %-5s evidence\n", "step", "works");
    for (int i = 0; i < n_rows; i++) printf("%-20s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
