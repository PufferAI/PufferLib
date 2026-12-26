/* The Dig Site end to end through the osrs_world env's action heads, one fresh account with Agility 10, Herblore 10, Thieving 25 and
   the melee stats of a fighter seeded (the tablet cavern's skeletons). Setup only places the agent next to the next target and adds what
   a player buys (cup of tea, rope, vial, pestle and mortar, tinderbox, charcoal, an opal); every quest action is a PRIMARY, INV or IFACE
   class legal in the mask: the examiner's letter, the curator's stamp, a failed first exam, the three students' lost items (teddy from the
   bush, special cup from panning after the panning guide's tea, animal skull from a workman's pocket), three exams, the specimen jar
   cupboard, level 3 digging until the talisman, Terry's letter to a workman, the west winch with a rope, Doug Deeping's chest key and an
   arcenia root, the chest powder and the barrel liquid identified by Terry, the compound mixed and blown on the bricks, the stone tablet
   handed to Terry: done with the cache row's 2 QP, 15,300 Mining and 2,000 Herblore XP and 2 gold bars. */
#include "ocean/osrs/tests/world_heads_fixture.h"

enum {
    NPC_STUDENT1 = 3632, NPC_STUDENT3 = 3633, NPC_STUDENT2 = 3634, NPC_EXAMINER = 3635, NPC_EXPERT = 3639, NPC_PANNING_GUIDE = 3640,
    NPC_WORKMAN = 3628, NPC_DOUG = 3629, NPC_CURATOR = 5214,
    LOC_WINCH1 = 2350, LOC_WINCH2 = 2351, LOC_ROPE1 = 2352, LOC_BUSH = 2358, LOC_BARREL = 2359, LOC_CHEST = 2361, LOC_BRICK = 2362,
    LOC_PANNING = 2363, LOC_POSHDOOR = 17316, LOC_CUPBOARD_JAR = 17302, LOC_TABLET = 17369, LOC_SOIL1 = 2376, LOC_SOIL3 = 2378,
};

static uint32_t want_cache_lo, want_cache_hi;
static int want_x0, want_y0, want_x1, want_y1;

static int is_wanted(uint32_t i, uint16_t def) {
    uint32_t c = W->s->loc_def_cache_id[def], t = loc_tile(i);
    int x = (int)osrs_world_tile_x(t), y = (int)osrs_world_tile_y(t);
    return c >= want_cache_lo && c <= want_cache_hi && x >= want_x0 && x <= want_x1 && y >= want_y0 && y <= want_y1;
}

/** The static placement of loc cache ids lo..hi inside the box nearest (x, y). */
static WorldLoc loc_in(uint32_t lo, uint32_t hi, int x0, int y0, int x1, int y1, int plane) {
    want_cache_lo = lo, want_cache_hi = hi, want_x0 = x0, want_y0 = y0, want_x1 = x1, want_y1 = y1;
    WorldLoc l = nearest_loc((x0 + x1) / 2, (y0 + y1) / 2, plane, is_wanted);
    if (l.src == WORLD_NONE32) world_abort("dig site e2e: no such loc placement");
    return l;
}

static WorldLoc loc_near(uint32_t cache, int x, int y, int plane) { return loc_in(cache, cache, x - 4, y - 4, x + 4, y + 4, plane); }

static int idle(void) { return AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state != WORLD_DELAY_ACTIVE && AG->modal == WORLD_MODAL_NONE; }

static int progress(void) { return (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_DIGSITE].progress); }

/** Steps until the agent is idle again, through any dialogue (options: the menu picks). */
static int settle(const char* const* options, int n) {
    for (int t = 0; t < 60 && idle(); t++) tick();
    for (int t = 0; t < 400; t++) {
        if (AG->modal == WORLD_MODAL_DIALOG) return dialog(options, n);
        if (idle()) return 1;
        tick();
    }
    return 0;
}

static int click_loc(WorldLoc l, int op, const char* const* options, int n) {
    if (!place_by_loc(l, 3)) return 0;
    int c = loc_class(l, op);
    if (!c) {
        loc_debug("click", l);
        return 0;
    }
    act[WHEAD_PRIMARY] = c;
    tick();
    return settle(options, n);
}

static int use_loc(uint16_t obj, WorldLoc l, const char* const* options, int n) {
    if (!place_by_loc(l, 3) || !use_on_loc(obj, l)) {
        loc_debug("use", l);
        return 0;
    }
    return settle(options, n);
}

static int iop(uint16_t obj, int op) {
    return inv_click(obj, op) && settle(NULL, 0);
}

static int use_held(uint16_t a, uint16_t b) {
    if (!use_on_item(a, b)) return 0;
    return settle(NULL, 0);
}

/** The live spawn of npc nearest the agent. */
static uint32_t npc_near(uint16_t npc) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const WorldNpc* n = &W->npcs[i];
        int d = cheb(n->x, n->y, AG->p.x, AG->p.y) + (n->plane != AG->plane ? 1 << 20 : 0);
        if (W->s->npc_spawns[i].npc == npc && world_npc_targetable(n) && d < best_d) best = i, best_d = d;
    }
    return best;
}

/** Opens the Exam Centre's closed doors through their Open class (the shared door owner; an opened one shows another def). */
static int doors_opened;

static void open_doors(void) {
    static const int at[2][2] = {{3352, 3337}, {3357, 3344}};
    for (int d = 0; d < 2; d++) {
        WorldLoc l = loc_near(LOC_POSHDOOR, at[d][0], at[d][1], 0);
        if (!place_by_loc(l, 3) || !loc_class(l, 1)) continue;
        act[WHEAD_PRIMARY] = loc_class(l, 1);
        tick();
        settle(NULL, 0);
        doors_opened++;
    }
}

static int chat(uint16_t npc, const char* const* options, int n) {
    if (npc == NPC_EXAMINER || npc == NPC_EXPERT) open_doors();
    for (int k = 0; k < 5; k++) {
        if (talk(npc_near(npc), 1)) return dialog(options, n);
        printf("  talk to npc %u failed: message %u, agent at %d,%d\n", npc, AG->message, AG->p.x, AG->p.y);
        ticks(8);
    }
    return 0;
}

static int use_npc(uint16_t obj, uint16_t npc, const char* const* options, int n) {
    if (npc == NPC_EXPERT) open_doors();
    uint32_t i = npc_near(npc);
    place_by_npc(i);
    return use_on_npc(obj, i) && settle(options, n);
}

/** Steal-from (op 3) on the workman until have(obj). */
static int steal_until(uint16_t obj, int tries) {
    uint32_t i = npc_near(NPC_WORKMAN);
    for (int k = 0; k < tries && !held(obj); k++) {
        if (cheb(AG->p.x, AG->p.y, W->npcs[i].x, W->npcs[i].y) > 1) place_by_npc(i);
        UNTIL(idle() && npc_class(i, 3), 30);
        act[WHEAD_PRIMARY] = npc_class(i, 3);
        tick();
        settle(NULL, 0);
    }
    return held(obj) > 0;
}

/** Setup: drops every held obj but the n kept ones (the digs' finds fill the pack). */
static void clear_finds(const uint16_t* keep, int n) {
    for (int k = 0; k < OSRS_INVENTORY_SIZE; k++) {
        int kept = 0;
        for (int j = 0; j < n; j++) kept |= AG->inv.obj[k] == keep[j];
        if (!kept) AG->inv.obj[k] = OSRS_OBJ_NONE, AG->inv.count[k] = 0;
    }
}

static int quest(void) {
    static const char* const start[] = {"Can I take an exam?", "Yes."};
    static const char* const wrong1[] = {"The study of planets and the history of the worlds.", "Professors, students and workmen only.",
                                         "Rubber chickens to be worn on the head at all times."};
    static const char* const exam1[] = {"Yes, I certainly am.", "The study of the earth, its contents and history.",
                                        "All that have passed the appropriate Earth Sciences exam.",
                                        "Gloves and boots to be worn at all times; proper tools must be used."};
    static const char* const exam2[] = {"I am ready for the next exam.", "Samples taken in rough form; kept only in sealed containers.",
                                        "Finds must be carefully handled, and gloves worn.", "Always handle with care; strike cleanly on its cleaving point."};
    static const char* const exam3[] = {"I am ready for the last exam...", "Samples cleaned, and carried only in specimen jars.",
                                        "Brush carefully and slowly using short strokes.",
                                        "Handle bones very carefully and keep them away from other samples."};
    static const char* const rocks[] = {"How could I move a large pile of rocks?"};
    uint16_t plain = obj_named("digplainletter"), stamped = obj_named("recommendedletter"), teddy = obj_named("rock_sample3"),
             cup = obj_named("rock_sample2"), skull = obj_named("rock_sample1"), tray = obj_named("tray_empty"), mud = obj_named("tray_mud"),
             brush = obj_named("specimen_brush"), jar = obj_named("specimen_jar"), trowel = obj_named("trowel"), talisman = obj_named("digtalisman"),
             scroll = obj_named("digexpertscroll"), rope = obj_named("rope"), key = obj_named("digchestkey"), root = obj_named("arcenia_root"),
             powder = obj_named("unidentified_powder"), liquid = obj_named("unidentified_liquid"), vial = obj_named("vial_empty"),
             nitrate = obj_named("ammonium_nitrate"), nitro = obj_named("nitroglycerin"), charcoal = obj_named("charcoal"),
             ground = obj_named("ground_charcoal"), pestle = obj_named("pestle_and_mortar"), mix1 = obj_named("precharcoalmixture"),
             mix2 = obj_named("postcharcoalmixture"), compound = obj_named("digcompound"), tinder = obj_named("tinderbox"),
             tablet = obj_named("zarosstonetablet"), gold = obj_named("gold_bar");

    int ok = chat(NPC_EXAMINER, start, 2) && progress() == 1 && held(plain);
    report("letter", ok, "examiner's Can I take an exam? and Yes.: progress %d, unstamped letter %u", progress(), held(plain));
    ok = ok && chat(NPC_CURATOR, NULL, 0) && held(stamped) && !held(plain);
    report("stamp", ok, "the curator stamps the letter on Talk-to: sealed letter %u", held(stamped));
    ok = ok && chat(NPC_EXAMINER, wrong1, 3) && progress() == 2 && !held(stamped);
    report("first exam failed", ok, "letter handed in, exam 1 taken without the students' answers: progress %d", progress());
    if (!ok) return 0;

    ok = chat(NPC_STUDENT1, NULL, 0) && chat(NPC_STUDENT2, NULL, 0) && chat(NPC_STUDENT3, NULL, 0);
    ok = ok && click_loc(loc_near(LOC_BUSH, 3357, 3372, 0), 1, NULL, 0) && held(teddy);
    report("teddy", ok, "three students asked, the bush north of the exam centre gives the teddy: %u", held(teddy));
    w_inv_add(W, 0, obj_named("cup_of_tea"), 1);
    tick();
    ok = ok && chat(NPC_PANNING_GUIDE, NULL, 0);
    place_at(3369, 3378, 0);
    tick();
    int c = obj_take_class(tray);
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(held(tray), 20);
    int pans = 0;
    WorldLoc point = loc_near(LOC_PANNING, 3378, 3374, 0);
    for (; pans < 120 && ok && !held(cup); pans++) {
        ok = click_loc(point, 1, NULL, 0) && held(mud) && iop(mud, 2) && held(tray);
    }
    report("special cup", ok && held(cup), "tea given, the tent's panning tray taken, %d pans and searches until the special cup", pans);
    ok = ok && steal_until(skull, 200) && steal_until(brush, 200);
    report("animal skull", ok, "Steal-from the workman until the animal skull and a specimen brush (thieving xp %u)", xp(OSRS_SKILL_THIEVING));
    ok = ok && chat(NPC_STUDENT1, NULL, 0) && chat(NPC_STUDENT2, NULL, 0) && chat(NPC_STUDENT3, NULL, 0) && !held(skull) && !held(teddy) && !held(cup);
    ok = ok && chat(NPC_EXAMINER, exam1, 4) && progress() == 3 && held(trowel);
    report("exam 1", ok, "the three finds returned, exam 1 passed: progress %d, trowel %u", progress(), held(trowel));
    ok = ok && chat(NPC_STUDENT1, NULL, 0) && chat(NPC_STUDENT2, NULL, 0) && chat(NPC_STUDENT3, NULL, 0) && chat(NPC_EXAMINER, exam2, 4) && progress() == 4;
    report("exam 2", ok, "students' notes, exam 2 passed: progress %d", progress());
    w_inv_add(W, 0, obj_named("opal"), 1);
    tick();
    ok = ok && chat(NPC_STUDENT1, NULL, 0) && chat(NPC_STUDENT2, NULL, 0) && chat(NPC_STUDENT2, NULL, 0) && chat(NPC_STUDENT3, NULL, 0) &&
         chat(NPC_EXAMINER, exam3, 4) && progress() == 5;
    report("exam 3", ok, "the purple student's opal, exam 3 passed: progress %d", progress());
    if (!ok) return 0;

    open_doors();
    ok = click_loc(loc_near(LOC_CUPBOARD_JAR, 3354, 3332, 0), 1, NULL, 0) && held(jar);
    WorldLoc soil = loc_in(LOC_SOIL1, LOC_SOIL3, 3350, 3404, 3357, 3412, 0);
    int digs = 0;
    const uint16_t digging[] = {trowel, jar, brush, talisman};
    for (; digs < 200 && ok && !held(talisman); digs++) {
        if (osrs_obj_inv_free_slots(&AG->inv) < 2) clear_finds(digging, 4), tick();
        ok = use_loc(trowel, soil, NULL, 0);
    }
    report("talisman", ok && held(talisman), "specimen jar from the cupboard, %d level 3 digs at soil %u,%u until the talisman (mining xp %u)", digs,
           osrs_world_tile_x(soil.tile), osrs_world_tile_y(soil.tile), xp(OSRS_SKILL_MINING));
    clear_finds(digging, 4);
    ok = ok && use_npc(talisman, NPC_EXPERT, NULL, 0) && held(scroll) && use_npc(scroll, NPC_WORKMAN, NULL, 0) && progress() == 6;
    report("permit", ok, "talisman shown to Terry, his letter given to a workman: progress %d", progress());
    if (!ok) return 0;

    w_inv_add(W, 0, rope, 1);
    tick();
    WorldLoc winch1 = loc_near(LOC_WINCH1, 3352, 3417, 0);
    ok = use_loc(rope, winch1, NULL, 0) && click_loc(winch1, 1, NULL, 0) && AG->p.y > 9700;
    report("west winch", ok, "rope tied (kept %u), Operate: down to %d,%d", held(rope), AG->p.x, AG->p.y);
    ok = ok && click_loc(loc_near(LOC_ROPE1 + 1, 3369, 9826, 0), 1, NULL, 0) && AG->p.y < 9000;
    ok = ok && click_loc(loc_near(LOC_WINCH2, 3370, 3428, 0), 1, NULL, 0) && AG->p.y > 9700 && chat(NPC_DOUG, rocks, 1) && held(key);
    tick();
    act[WHEAD_PRIMARY] = obj_take_class(root);
    tick();
    UNTIL(held(root), 40);
    report("doug", ok && held(root), "north-east winch to Doug Deeping: chest key %u, arcenia root %u", held(key), held(root));
    ok = ok && held(root) && click_loc(loc_near(LOC_ROPE1, 3352, 9752, 0), 1, NULL, 0) && AG->p.y < 9000;
    ok = ok && use_loc(key, loc_near(LOC_CHEST, 3374, 3378, 0), NULL, 0) && held(powder);
    w_inv_add(W, 0, vial, 1);
    tick();
    WorldLoc barrel = loc_near(LOC_BARREL, 3364, 3378, 0);
    ok = ok && use_loc(trowel, barrel, NULL, 0) && use_loc(vial, barrel, NULL, 0) && held(liquid);
    ok = ok && use_npc(powder, NPC_EXPERT, NULL, 0) && use_npc(liquid, NPC_EXPERT, NULL, 0) && held(nitrate) && held(nitro);
    report("chemicals", ok, "chest key on the chest, trowel then a vial on the barrel, both identified by Terry: nitrate %u, nitroglycerin %u", held(nitrate),
           held(nitro));
    w_inv_add(W, 0, charcoal, 1), w_inv_add(W, 0, pestle, 1), w_inv_add(W, 0, tinder, 1);
    tick();
    ok = ok && use_held(pestle, charcoal) && held(ground) && use_held(nitrate, nitro) && held(mix1) && use_held(ground, mix1) && held(mix2) &&
         use_held(root, mix2) && held(compound);
    report("compound", ok, "charcoal ground, nitrate into nitroglycerin, charcoal, arcenia root: compound %u (herblore xp %u)", held(compound),
           xp(OSRS_SKILL_HERBLORE));
    ok = ok && click_loc(winch1, 1, NULL, 0) && AG->p.y > 9800;
    WorldLoc brick = loc_near(LOC_BRICK, 3378, 9824, 0);
    ok = ok && use_loc(compound, brick, NULL, 0) && progress() == 7 && use_loc(tinder, brick, NULL, 0);
    UNTIL(progress() == 8 && idle(), 40);
    report("explosion", ok && progress() == 8, "compound poured and lit: progress %d at %d,%d", progress(), AG->p.x, AG->p.y);
    ok = ok && progress() == 8 && click_loc(loc_near(LOC_TABLET, 3373, 9746, 0), 1, NULL, 0) && held(tablet);
    report("tablet", ok, "the stone tablet taken in the opened chamber: %u", held(tablet));
    if (!ok) return 0;

    uint32_t qp0 = osrs_quest_points(AG->quest), mining0 = xp(OSRS_SKILL_MINING), herb0 = xp(OSRS_SKILL_HERBLORE), gold0 = held(gold);
    ok = use_npc(tablet, NPC_EXPERT, NULL, 0);
    int done = osrs_quest_status(AG->quest, OSRS_QUEST_DIGSITE) == OSRS_QUEST_DONE && osrs_quest_points(AG->quest) == qp0 + 2 &&
               xp(OSRS_SKILL_MINING) == mining0 + 153000 && xp(OSRS_SKILL_HERBLORE) == herb0 + 20000 && held(gold) == gold0 + 2 && !held(tablet);
    report("The Dig Site", ok && done, "tablet to Terry: done, +%u QP, +%.1f Mining, +%.1f Herblore, +%u gold bars", osrs_quest_points(AG->quest) - qp0,
           (xp(OSRS_SKILL_MINING) - mining0) / 10.0, (xp(OSRS_SKILL_HERBLORE) - herb0) / 10.0, held(gold) - gold0);
    return done;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec v = heads_solo();
    osrs_obj_inv_clear(&AG->inv);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 10);
    world_skill_set_level(&AG->p, OSRS_SKILL_HERBLORE, 10);
    world_skill_set_level(&AG->p, OSRS_SKILL_THIEVING, 25);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_HITPOINTS; k++) world_skill_set_level(&AG->p, (OsrsSkill)k, 70);
    tick();
    uint32_t t0 = W->tick;
    quest();
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-18s %-5s evidence\n", "step", "works");
    for (int i = 0; i < n_rows; i++) printf("%-18s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    printf("%u ticks, %d Exam Centre door opens\n", W->tick - t0, doors_opened);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
