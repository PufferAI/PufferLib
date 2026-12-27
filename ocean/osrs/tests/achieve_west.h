/* Achievability goals: the chain west of Ardougne (Plague City, Biohazard, Underground Pass, Regicide) from a fresh account through
   world_drive.h, each goal replaying the quests before it. Steps follow the .qst sources; every item comes from the world. */

#define PC_STAGE(n, what) \
    if (qvar(OSRS_QUEST_PLAGUECITY) != (n)) return dv_fail("Plague City: %s (stage %d)", what, qvar(OSRS_QUEST_PLAGUECITY))

/* ---- Plague City ---- */

static int west_plague_city(void) {
    retaliate(0);
    enum { EDMOND = 4256, ALRENA = 4249, JETHICK = 8974, TED = 4263, MILLI = 4266, CLERK = 4255, BRAVEK = 4252, ELENA = 4257, MUD = 2532,
           GRILL = 11422, PIPE = 2542, REHNISON_DOOR = 2537, HOUSE_DOOR = 37321, BRAVEK_DOOR = 2528, BARREL = 2530, CELL = 2526, MANHOLE = 2543,
           MUD_PILE = 2533 };
    uint16_t water = obj_named("bucket_water"), spade = obj_named("spade"), rope = obj_named("rope"), mask = obj_named("gasmask");
    keep("dwellberries");
    DV_TRY(STASH());
    DV_TRY(prepare(20, "lobster", 6));
    DV_TRY(get(water, 4));
    DV_TRY(get(spade, 1));
    DV_TRY(get(rope, 1));
    DV_TRY(get(obj_named("chocolate_dust"), 1));
    DV_TRY(get(obj_named("bucket_milk"), 1));
    DV_TRY(get(obj_named("snape_grass"), 1));
    DV_TRY(QTALK(EDMOND, "What's happened to her?", "Can I help find her?"));
    PC_STAGE(1, "Edmond did not start the quest");
    DV_TRY(get(obj_named("dwellberries"), 1));
    DV_TRY(QTALK(ALRENA));
    PC_STAGE(2, "no gas mask from Alrena");
    DV_TRY(get(obj_named("elena_picture"), 1));
    DV_TRY(QTALK(EDMOND));
    PC_STAGE(3, "Edmond did not explain the digging");
    for (int k = 0; k < 4; k++) DV_TRY(QUSE_LOC(water, MUD, 2566, 3332, 0));
    PC_STAGE(7, "soil not softened");
    DV_TRY(QUSE_LOC(spade, MUD, 2566, 3332, 0));
    UNTIL(AG->p.y > 9000, 10);
    PC_STAGE(8, "no tunnel");
    DV_TRY(QLOC(GRILL, 2514, 9739, 0, 1));
    DV_TRY(QUSE_LOC(rope, GRILL, 2514, 9739, 0));
    PC_STAGE(9, "rope not tied");
    DV_TRY(QTALK(EDMOND));
    PC_STAGE(10, "grill not pulled off");
    DV_TRY(wear(mask));
    DV_TRY(QLOC(PIPE, 2514, 9737, 0, 1));
    UNTIL(AG->p.y < 4000, 10);
    if (AG->p.y > 4000) return dv_fail("the sewer pipe kept the agent below");
    DV_TRY(QTALK(JETHICK, "I'm looking for a woman from East Ardougne."));
    PC_STAGE(20, "Jethick not shown the picture");
    DV_TRY(QLOC(REHNISON_DOOR, 2531, 3328, 0, 1));
    PC_STAGE(21, "Ted kept the door");
    DV_TRY(QTALK(TED));
    PC_STAGE(22, "Ted told nothing");
    DV_TRY(QTALK(MILLI));
    PC_STAGE(23, "Milli told nothing");
    DV_TRY(QLOC(HOUSE_DOOR, 2533, 3272, 0, 1, "I fear not a mere plague."));
    PC_STAGE(24, "the mourner gave no clearance hint");
    DV_TRY(QTALK(CLERK, "Who is through that door?", "This is urgent though!"));
    PC_STAGE(25, "the clerk did not call Bravek");
    DV_TRY(QLOC(BRAVEK_DOOR, 2530, 3314, 0, 1));
    DV_TRY(QTALK(BRAVEK, "This is really important though!", "Do you know what is in the cure?"));
    PC_STAGE(26, "no recipe from Bravek");
    if (!use_on_item(obj_named("chocolate_dust"), obj_named("bucket_milk"))) return dv_fail("chocolate dust on the milk masked");
    DV_TRY(qafter(QSEQ()));
    if (!use_on_item(obj_named("snape_grass"), obj_named("chocolaty_milk"))) return dv_fail("snape grass on the chocolatey milk masked");
    DV_TRY(qafter(QSEQ()));
    if (!held(obj_named("hangover_cure"))) return dv_fail("no hangover cure");
    DV_TRY(QTALK(BRAVEK, "They won't listen to me!"));
    PC_STAGE(27, "Bravek not cured");
    if (!held(obj_named("warrant"))) return dv_fail("no warrant");
    DV_TRY(QLOC(HOUSE_DOOR, 2533, 3272, 0, 1));
    UNTIL(AG->p.y <= 3271, 10);
    if (AG->p.y > 3271) return dv_fail("the warrant did not get the agent into the plague house");
    DV_TRY(QLOC(BARREL, 2534, 3268, 0, 1));
    if (!held(obj_named("elenakey"))) return dv_fail("no key in the barrel");
    DV_TRY(QLOC(CELL, 2539, 9672, 0, 1));
    UNTIL(AG->p.x >= 2540, 10);
    DV_TRY(QTALK(ELENA));
    PC_STAGE(28, "Elena not freed");
    DV_TRY(QLOC(CELL, 2539, 9672, 0, 1));
    DV_TRY(go(2537, 3271, 0, 0));
    DV_TRY(QLOC(HOUSE_DOOR, 2533, 3272, 0, 1));
    UNTIL(AG->p.y >= 3272, 10);
    DV_TRY(QLOC(MANHOLE, 2529, 3303, 0, 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(QLOC(MUD_PILE, 2519, 9759, 0, 1));
    UNTIL(AG->p.y < 4000, 10);
    DV_TRY(QTALK(EDMOND));
    return qdone(OSRS_QUEST_PLAGUECITY) ? 1 : dv_fail("Plague City stage %d", qvar(OSRS_QUEST_PLAGUECITY));
}

static int q_plague_city(void) { return west_plague_city(); }

/* ---- Biohazard ---- */

#define BIO_STAGE(n, what) \
    if (qvar(OSRS_QUEST_BIOHAZARD) != (n)) return dv_fail("Biohazard: %s (stage %d)", what, qvar(OSRS_QUEST_BIOHAZARD))

static int west_biohazard(void) {
    DV_TRY(west_plague_city());
    retaliate(0);
    enum { ELENA = 1102, JERICO = 1145, OMART = 9002, KILRON = 9001, CHEMIST = 1146, HOPS = 1107, HOPS2 = 1108, CHANCY = 1105, CHANCY2 = 1106,
           DAVINCI = 1103, DAVINCI2 = 1104, GUIDOR = 1110, LATHAS = 9005, MOURNER = 9008, JERICO_CUPBOARD = 2056, TOWER = 37328, CAULDRON = 37327,
           NURSE_CUPBOARD = 2062, HQ_DOOR = 2036, UP_DOOR = 2034, GATE = 2058, CRATE = 2064, GUIDOR_DOOR = 2032 };
    uint16_t feed = obj_named("birdfeed"), cage = obj_named("pigeons"), apple = obj_named("rottenapples"), gown = obj_named("doctor_gown");
    keep("rottenapples");
    DV_TRY(STASH());
    DV_TRY(prepare(30, "lobster", 10));
    DV_TRY(QTALK(ELENA, "I'll try to retrieve it for you."));
    BIO_STAGE(1, "Elena did not start the quest");
    DV_TRY(QTALK(JERICO));
    BIO_STAGE(2, "Jerico did not explain the ladder");
    DV_TRY(QLOC(JERICO_CUPBOARD, 2611, 3326, 0, 1));
    if (!held(feed)) return dv_fail("no bird feed from Jerico's cupboard");
    DV_TRY(get(cage, 1));
    DV_TRY(QUSE_LOC(feed, TOWER, 2562, 3301, 0));
    BIO_STAGE(3, "bird feed not thrown");
    DV_TRY(go(2564, 3300, 0, 0));
    DV_TRY(inv_op(cage, 1));
    DV_TRY(qafter(QSEQ()));
    BIO_STAGE(4, "pigeons not released");
    DV_TRY(QTALK(OMART, "Ok, lets do it."));
    UNTIL(AG->p.x <= 2556, 10);
    BIO_STAGE(5, "the rope ladder did not cross the wall");
    DV_TRY(get(apple, 1));
    DV_TRY(QUSE_LOC(apple, CAULDRON, 2543, 3332, 0));
    BIO_STAGE(6, "stew not poisoned");
    DV_TRY(go(2518, 3275, 0, 0));
    DV_TRY(QLOC(NURSE_CUPBOARD, 2517, 3276, 0, 1));
    if (!held(gown)) return dv_fail("no medical gown in the nurse's cupboard");
    DV_TRY(wear(gown));
    DV_TRY(QLOC(HQ_DOOR, 2551, 3320, 0, 1));
    UNTIL(AG->p.y >= 3321, 10);
    DV_TRY(QLOC(UP_DOOR, 2547, 3325, 1, 1));
    UNTIL(AG->p.x >= 2547, 10);
    DV_TRY(fight(spawn_near(MOURNER, AG->p.x, AG->p.y, AG->plane), 3000));
    UNTIL(held(obj_named("mournerkeytw")), 10);
    if (!held(obj_named("mournerkeytw"))) return dv_fail("no key from the mourner");
    DV_TRY(QLOC(GATE, 2551, 3326, 1, 1));
    UNTIL(AG->p.x >= 2552, 10);
    DV_TRY(QLOC(CRATE, 2554, 3327, 1, 1));
    UNTIL(held(obj_named("distillator")), 10);
    BIO_STAGE(7, "no distillator in the crate");
    DV_TRY(QTALK(KILRON, "Yes I do."));
    UNTIL(AG->p.x >= 2559, 10);
    if (AG->p.x < 2559) return dv_fail("Kilron's ladder did not cross back");
    DV_TRY(QTALK(ELENA));
    BIO_STAGE(10, "Elena did not take the distillator");
    DV_TRY(QTALK(CHEMIST, "It's ok, I'm Elena's friend.", "I just need some touch paper for a guy called Guidor."));
    BIO_STAGE(12, "no touch paper from the chemist");
    DV_TRY(QTALK(CHANCY, "You give him the vial of liquid honey..."));
    DV_TRY(QTALK(DAVINCI, "You give him the vial of ethenea..."));
    DV_TRY(QTALK(HOPS, "You give him the vial of sulphuric broline..."));
    DV_TRY(get(obj_named("priest_gown"), 1));
    DV_TRY(get(obj_named("priest_robe"), 1));
    DV_TRY(wear(obj_named("priest_gown")));
    DV_TRY(wear(obj_named("priest_robe")));
    DV_TRY(QTALK(CHANCY2));
    DV_TRY(QTALK(DAVINCI2));
    DV_TRY(QTALK(HOPS2));
    const char* vial[3] = {"liquid_honey", "ethenea", "sulphuric_broline"};
    for (int k = 0; k < 3; k++)
        if (!held(obj_named(vial[k]))) return dv_fail("no %s back at the Dancing Donkey", vial[k]);
    DV_TRY(QLOC(GUIDOR_DOOR, 3282, 3382, 0, 1));
    UNTIL(AG->p.x >= 3283, 10);
    DV_TRY(QTALK(GUIDOR, "I've come to ask your assistance in stopping a plague.", "I've been sent by your old pupil Elena.", "That's why Elena wanted you to do it."));
    BIO_STAGE(14, "Guidor found nothing");
    DV_TRY(QTALK(ELENA));
    BIO_STAGE(15, "Elena did not send the agent to the king");
    DV_TRY(QTALK(LATHAS, "I don't understand..."));
    return qdone(OSRS_QUEST_BIOHAZARD) ? 1 : dv_fail("Biohazard stage %d", qvar(OSRS_QUEST_BIOHAZARD));
}

static int q_biohazard(void) { return west_biohazard(); }

/* ---- Underground Pass ---- */

enum { WEST_LATHAS = 9005, WEST_WALL_DOOR = 8739, WEST_CAVE = 3213 };

/** Biohazard, 25 Ranged, the quest started at King Lathas, through the Ardougne Wall Doors into West Ardougne. */
static int west_upass_start(void) {
    DV_TRY(west_biohazard());
    DV_TRY(train(OSRS_SKILL_RANGED, 25));
    DV_TRY(QTALK(WEST_LATHAS));
    if (qvar(OSRS_QUEST_UNDERGROUNDPASS) != 1) return dv_fail("King Lathas did not start Underground Pass (stage %d)", qvar(OSRS_QUEST_UNDERGROUNDPASS));
    DV_TRY(QLOC(WEST_WALL_DOOR, 2558, 3300, 0, 1));
    UNTIL(AG->p.x <= 2556, 10);
    return AG->p.x <= 2556 ? 1 : dv_fail("the Ardougne Wall Doors stayed shut after Biohazard");
}

/** The Underground Pass: Koftik met at the cave entrance west of Ardougne, the entrance entered. */
static int goal_underground_pass(void) {
    DV_TRY(west_upass_start());
    DV_TRY(q_npc(spawn_near(8976, 2436, 3315, 0), 1, OSRS_OBJ_NONE, QSEQ("I'll take my chances.")));
    DV_TRY(LOC_OP(loc_near(WEST_CAVE, 2433, 3313, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    return AG->p.y > 9000 ? 1 : dv_fail("the cave entrance refused (message %u)", AG->message);
}

#define UP_STAGE(n, what) \
    if (qvar(OSRS_QUEST_UNDERGROUNDPASS) != (n)) return dv_fail("Underground Pass: %s (stage %d)", what, qvar(OSRS_QUEST_UNDERGROUNDPASS))

/** The grid's safe row of column band k (1..3) as the agent's server var holds it. */
static int up_row(int k) {
    const OsrsQuestVarRef r = k == 1 ? OSRS_QUEST_VAR_UP_GRID1 : k == 2 ? OSRS_QUEST_VAR_UP_GRID2 : OSRS_QUEST_VAR_UP_GRID3;
    return 9673 + 2 * ((int)osrs_quest_var_get(AG->quest, r) - 1);
}

/** One tile at a time along the grid's safe band, east to west (lostcity upass_grid.rs2 bands: x 2475..2476 row 1, 2473..2474 rows 1
    and 2, 2471..2472 row 2, 2469..2470 rows 2 and 3, 2467..2468 row 3). */
static int up_grid_walk(void) {
    int y1 = up_row(1), y2 = up_row(2), y3 = up_row(3);
    int path[32][2], n = 0;
    path[n][0] = 2477, path[n++][1] = y1;
    for (int x = 2476; x >= 2474; x--) path[n][0] = x, path[n++][1] = y1;
    for (int y = y1; y != y2;) y += y2 > y1 ? 1 : -1, path[n][0] = 2474, path[n++][1] = y;
    for (int x = 2473; x >= 2470; x--) path[n][0] = x, path[n++][1] = y2;
    for (int y = y2; y != y3;) y += y3 > y2 ? 1 : -1, path[n][0] = 2470, path[n++][1] = y;
    for (int x = 2469; x >= 2466; x--) path[n][0] = x, path[n++][1] = y3;
    for (int k = 0; k < n; k++) {
        DV_TRY(go(path[k][0], path[k][1], 0, 0));
        if (AG->p.y < 9600) return dv_fail("fell through the grid at step %d (%d,%d)", k, path[k][0], path[k][1]);
    }
    return 1;
}

static int west_upass(void) {
    DV_TRY(west_upass_start());
    retaliate(0);
    enum { KOFTIK = 8976, ROPE = 3340, SWING = 23125, HANDHOLDS = 3365 };
    uint16_t rope = obj_named("rope"), bow = obj_named("shortbow"), arrow = obj_named("bronze_arrow"), cloth = obj_named("damp_cloth");
    DV_TRY(train(OSRS_SKILL_AGILITY, 30));
    DV_TRY(STASH());
    DV_TRY(prepare(70, "lobster", 0));
    DV_TRY(get(obj_named("bucket_empty"), 1));
    DV_TRY(get(bow, 1));
    DV_TRY(get(arrow, 5));
    DV_TRY(get(obj_named("spade"), 1));
    DV_TRY(get(rope, 4));
    DV_TRY(get(obj_named("tinderbox"), 1));
    DV_TRY(get(obj_named("shark"), 13));
    DV_TRY(q_npc(spawn_near(KOFTIK, 2436, 3315, 0), 1, OSRS_OBJ_NONE, QSEQ("I'll take my chances.")));
    UP_STAGE(2, "Koftik not met");
    DV_TRY(LOC_OP(loc_near(WEST_CAVE, 2433, 3313, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    if (AG->p.y < 9000) return dv_fail("the cave entrance refused after Koftik");
    DV_TRY(q_npc(spawn_near(KOFTIK, 2449, 9716, 0), 1, OSRS_OBJ_NONE, QSEQ("Not to worry, probably just litter.")));
    if (!held(cloth)) return dv_fail("no damp cloth from Koftik");
    if (!use_on_item(cloth, arrow)) return dv_fail("cloth on the arrow masked");
    if (!use_on_item(obj_named("tinderbox"), obj_named("unlitarrow"))) return dv_fail("tinderbox on the fire arrow masked");
    UNTIL(held(obj_named("litarrow")), 5);
    DV_TRY(wear(bow));
    DV_TRY(wear(obj_named("litarrow")));
    for (int k = 0; k < 10 && qvar(OSRS_QUEST_UNDERGROUNDPASS) == 2; k++) {
        DV_TRY(go(2448, 9722, 0, 0));
        DV_TRY(QLOC(ROPE, 2443, 9718, 0, 1));
        ticks(6);
    }
    UP_STAGE(3, "the bridge did not fall");
    DV_TRY(go(2435, 9726, 0, 1));
    DV_TRY(take(obj_named("woodplank"), 120));
    for (int k = 0; k < 24 && cheb(AG->p.x, AG->p.y, 2466, 9699) > 3; k++) {
        if (AG->p.y < 9690) {
            WorldLoc pile = loc_near(3265, AG->p.x, AG->p.y, 0);
            DV_TRY(QLOC(3265, tx(pile.tile), ty(pile.tile), 0, 1));
            UNTIL(AG->p.y > 9690, 10);
        } else if (AG->p.x >= 2444) {
            DV_TRY(go(2448, 9722, 0, 0));
            DV_TRY(QLOC(ROPE, 2443, 9718, 0, 1));
            UNTIL(AG->p.x < 2444, 10);
        } else {
            if (!held(rope)) return dv_fail("out of rope at the swing");
            DV_TRY(QUSE_LOC(rope, SWING, 2460, 9699, 0));
            ticks(3);
        }
    }
    if (cheb(AG->p.x, AG->p.y, 2466, 9699) > 3) return dv_fail("the rope swing never crossed the pit (at %d,%d)", AG->p.x, AG->p.y);
    while (held(rope)) DV_TRY(drop(rope));
    DV_TRY(gear_up());
    if (held(bow)) DV_TRY(drop(bow));
    if (held(arrow)) DV_TRY(drop(arrow));
    DV_TRY(up_grid_walk());
    DV_TRY(go(2464, 9674, 0, 0));
    const int orb[4][2] = {{2416, 9698}, {2386, 9677}, {2385, 9685}, {0, 0}};
    const char* orb_obj[4] = {"caveorb4", "caveorb2", "caveorb3", "caveorb1"};
    for (int k = 0; k < 3; k++) {
        DV_TRY(QLOC(37326 - (k == 0 ? 0 : k == 1 ? 2 : 1), orb[k][0], orb[k][1], 0, 1));
        if (!held(obj_named(orb_obj[k]))) return dv_fail("no %s", orb_obj[k]);
    }
    for (int k = 0; k < 20 && !held(obj_named("caveorb1")); k++) {
        rest();
        DV_TRY(QLOC(3339, 2382, 9668, 0, 1, "Yes, I'll give it a go."));
    }
    if (!held(obj_named("caveorb1"))) return dv_fail("the log trap never gave its orb");
    for (int k = 0; k < 4; k++) DV_TRY(QUSE_LOC(obj_named(orb_obj[k]), 3294, 2454, 9683, 0));
    DV_TRY(QLOC(3264, 2416, 9674, 0, 1));
    UNTIL(AG->p.y < 9665, 10);
    UP_STAGE(4, "the well kept the agent out");
    for (int k = 0; k < 20 && AG->p.y > 9654; k++) {
        rest();
        DV_TRY(QLOC(3266, 2393, 9655, 0, 1));
    }
    if (AG->p.y > 9654) return dv_fail("the slave cage stayed locked");
    DV_TRY(QUSE_LOC(obj_named("spade"), 3216, 2393, 9650, 0));
    UNTIL(AG->p.y <= 9646, 10);
    if (AG->p.y > 9646) return dv_fail("the loose mud led nowhere");
    for (int t = 0; t < 12 && AG->p.x > 2373; t++) {
        rest();
        DV_TRY(go(2375, 9644, 0, 0));
        DV_TRY(QLOC(3238, 2374, 9644, 0, 1));
        ticks(3);
    }
    for (int t = 0; t < 12 && AG->p.y > 9638; t++) {
        rest();
        DV_TRY(go(2373, 9640, 0, 0));
        DV_TRY(QLOC(3238, 2374, 9639, 0, 1));
        ticks(3);
    }
    if (AG->p.y > 9638) return dv_fail("the ledges were never crossed (at %d,%d)", AG->p.x, AG->p.y);
    DV_TRY(QLOC(3267, 2397, 9605, 0, 2));
    if (!held(obj_named("caverailing"))) return dv_fail("no railing from the unicorn cage");
    uint32_t boulder = spawn_near(4543, 2396, 9595, 0);
    DV_TRY(go(2396, 9594, 0, 0));
    for (int t = 0; t < 10 && qvar(OSRS_QUEST_UNDERGROUNDPASS) == 4; t++) {
        if (!select_item(obj_named("caverailing")) || !click(npc_class(boulder, 1))) {
            ticks(5);
            continue;
        }
        UNTIL(qvar(OSRS_QUEST_UNDERGROUNDPASS) != 4 || (!busy() && AG->modal == WORLD_MODAL_NONE), 20);
    }
    UP_STAGE(5, "the boulder did not fall");
    DV_TRY(QLOC(3308, 2371, 9603, 0, 1));
    if (!held(obj_named("cave_unicorn_horn"))) return dv_fail("no unicorn horn");
    DV_TRY(QLOC(3219, 2375, 9611, 0, 1));
    UNTIL(AG->p.y > 9660, 10);
    DV_TRY(gear_up());
    const char* badge[3] = {"paladinbadge1", "paladinbadge2", "paladinbadge3"};
    for (int k = 0; k < 3; k++) {
        uint32_t knight = spawn_near(8987 + (uint32_t)k, 2424, 9720, 0);
        for (int t = 0; t < 4 && !held(obj_named(badge[k])); t++) {
            rest();
            fight(knight, 3000);
            take(obj_named(badge[k]), 20);
        }
        if (!held(obj_named(badge[k]))) return dv_fail("no %s", badge[k]);
    }
    for (int k = 0; k < 3; k++) DV_TRY(QUSE_LOC(obj_named(badge[k]), 3305, 2373, 9718, 0));
    DV_TRY(QUSE_LOC(obj_named("cave_unicorn_horn"), 3305, 2373, 9718, 0));
    DV_TRY(QLOC(3220, 2368, 9717, 0, 1));
    UNTIL(AG->plane == 1, 10);
    UP_STAGE(6, "the cavern door stayed locked");
    enum { DESCEND = 3222, ASCEND = 3223, NILOOF = 4551, KLANK = 4552, CAT = 8992, WITCH_DOOR = 3270, WITCH_CHEST = 3272, SHADOW_CHEST = 3274,
           BREW = 3344, TOMB = 3353, KALRAG = 9216, CAGE = 3351, DISCIPLE = 8997, TEMPLE_DOOR = 3333, ALTAR = 3359, LAST_OUT = 3224, CAVE_EXIT = 3214 };
    uint16_t doll = obj_named("ibandoll");
    DV_TRY(QLOC(DESCEND, 2150, 4545, 1, 1));
    UNTIL(AG->plane == 0, 10);
    DV_TRY(QTALK(NILOOF));
    UP_STAGE(7, "Niloof told nothing");
    DV_TRY(QLOC(ASCEND, 2336, 9793, 0, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(NPC_OP(spawn_near(CAT, 2131, 4602, 1), 1));
    UNTIL(held(obj_named("cavewitchcat")), 20);
    if (!held(obj_named("cavewitchcat"))) return dv_fail("the witch's cat was not picked up");
    DV_TRY(QUSE_LOC(obj_named("cavewitchcat"), WITCH_DOOR, 2158, 4566, 1));
    DV_TRY(QLOC(WITCH_DOOR, 2158, 4566, 1, 1));
    DV_TRY(QLOC(WITCH_CHEST, 2157, 4564, 1, 1));
    UP_STAGE(8, "no doll in the witch's chest");
    DV_TRY(QLOC(WITCH_DOOR, 2158, 4566, 1, 1));
    DV_TRY(QLOC(DESCEND, 2150, 4545, 1, 1));
    UNTIL(AG->plane == 0, 10);
    DV_TRY(QTALK(KLANK));
    if (!held(obj_named("klanks_gauntlets"))) return dv_fail("no gauntlets from Klank");
    DV_TRY(go(2326, 9799, 0, 0));
    DV_TRY(QUSE_LOC(obj_named("bucket_empty"), BREW, 2327, 9799, 0));
    UNTIL(held(obj_named("upassdwarfbrew")), 10);
    if (!held(obj_named("upassdwarfbrew"))) return dv_fail("no dwarf brew from the barrel (message %u)", AG->message);
    DV_TRY(QUSE_LOC(obj_named("upassdwarfbrew"), TOMB, 2356, 9800, 0));
    DV_TRY(QUSE_LOC(obj_named("tinderbox"), TOMB, 2356, 9800, 0));
    if (!use_on_item(obj_named("ibans_ashes"), doll)) return dv_fail("Iban's ashes on the doll masked");
    DV_TRY(qafter(QSEQ()));
    uint32_t kalrag = spawn_near(KALRAG, 2356, 9911, 0);
    for (int t = 0; t < 6 && !osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_UP_VENOM); t++) {
        rest();
        fight(kalrag, 3000);
    }
    if (!osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_UP_VENOM)) return dv_fail("no venom on the doll from Kalrag");
    DV_TRY(QLOC(ASCEND, 2304, 9915, 0, 1));
    UNTIL(AG->plane == 1, 10);
    const uint32_t demon[3] = {8994, 8995, 8996};
    const char* amulet[3] = {"othainian_amulet", "doomion_amulet", "holthion_amulet"};
    for (int k = 0; k < 3; k++)
        for (int t = 0; t < 6 && !held(obj_named(amulet[k])); t++) {
            rest();
            fight(spawn_near(demon[k], 2130, 4560, 1), 3000);
            take(obj_named(amulet[k]), 20);
        }
    for (int k = 0; k < 3; k++)
        if (!held(obj_named(amulet[k]))) return dv_fail("no %s", amulet[k]);
    DV_TRY(QLOC(SHADOW_CHEST, 2136, 4578, 1, 1));
    if (!use_on_item(obj_named("ibansshadow"), doll)) return dv_fail("Iban's shadow on the doll masked");
    DV_TRY(qafter(QSEQ()));
    DV_TRY(wear(obj_named("klanks_gauntlets")));
    DV_TRY(QLOC(CAGE, 2134, 4702, 1, 1));
    uint16_t top = obj_named("zamrobetop"), bottom = obj_named("zamrobebottom");
    for (int t = 0; t < 6 && !(held(top) && held(bottom)); t++) {
        rest();
        fight(spawn_near(DISCIPLE, 2155, 4650, 1), 3000);
        take(top, 20);
        take(bottom, 20);
    }
    if (!held(top) || !held(bottom)) return dv_fail("no Zamorak robes from a disciple");
    DV_TRY(wear(top));
    DV_TRY(wear(bottom));
    DV_TRY(QLOC(TEMPLE_DOOR, 2143, 4648, 1, 1));
    UP_STAGE(9, "the doll was incomplete at the temple door");
    DV_TRY(QUSE_LOC(doll, ALTAR, 2136, 4647, 1));
    UP_STAGE(10, "Iban stands");
    DV_TRY(QLOC(LAST_OUT, 2438, 9607, 0, 1));
    UNTIL(AG->p.x > 2470, 10);
    DV_TRY(QLOC(CAVE_EXIT, 2496, 9713, 0, 1));
    UNTIL(AG->p.y < 4000, 10);
    DV_TRY(QLOC(WEST_WALL_DOOR, 2557, 3300, 0, 1));
    DV_TRY(QTALK(WEST_LATHAS));
    return qdone(OSRS_QUEST_UNDERGROUNDPASS) ? 1 : dv_fail("Underground Pass stage %d", qvar(OSRS_QUEST_UNDERGROUNDPASS));
}

static int q_upass(void) { return west_upass(); }

/** Agility 56 from fresh (Regicide's requirement), on whatever course the level allows. */
static int goal_agility_56(void) { return train(OSRS_SKILL_AGILITY, 56); }

#define REG_STAGE(n, what) \
    if (qvar(OSRS_QUEST_REGICIDE) != (n)) return dv_fail("Regicide: %s (stage %d)", what, qvar(OSRS_QUEST_REGICIDE))

/** Answers whatever dialogue a queued or entered quest script opens within wait ticks. */
static int reg_listen(int wait) {
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, wait);
    return AG->modal == WORLD_MODAL_DIALOG ? qconv(QSEQ()) : 1;
}

/** From the surface through the finished Underground Pass (bow, bronze arrows, ropes, a spade and a tinderbox held) to Iban's temple
    doors, which open on the voyage temple once King Lathas has sent the agent, down the Well of Voyage and out of its cave into Isafdar. */
static int reg_to_isafdar(void) {
    enum { KOFTIK = 8976, ROPE = 3340, SWING = 23125, TUNNEL = 3219, CAVERN_DOOR = 3220, TEMPLE_DOOR = 3333, WELL = 4004, CAVE_EXIT = 4007 };
    uint16_t rope = obj_named("rope"), bow = obj_named("shortbow"), arrow = obj_named("bronze_arrow"), cloth = obj_named("damp_cloth");
    DV_TRY(LOC_OP(loc_near(WEST_CAVE, 2433, 3313, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    if (AG->p.y < 9000) return dv_fail("the cave entrance refused");
    if (!held(cloth)) DV_TRY(q_npc(spawn_near(KOFTIK, 2449, 9716, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    if (!held(cloth)) return dv_fail("no damp cloth from Koftik");
    if (!use_on_item(cloth, arrow)) return dv_fail("cloth on the arrow masked");
    if (!use_on_item(obj_named("tinderbox"), obj_named("unlitarrow"))) return dv_fail("tinderbox on the fire arrow masked");
    UNTIL(held(obj_named("litarrow")), 5);
    DV_TRY(wear(bow));
    DV_TRY(wear(obj_named("litarrow")));
    for (int k = 0; k < 10 && AG->p.x >= 2444; k++) {
        DV_TRY(go(2448, 9722, 0, 0));
        DV_TRY(QLOC(ROPE, 2443, 9718, 0, 1));
        ticks(6);
    }
    if (AG->p.x >= 2444) return dv_fail("the bridge never fell");
    for (int k = 0; k < 12 && cheb(AG->p.x, AG->p.y, 2466, 9699) > 3; k++) {
        if (AG->p.y < 9690) {
            WorldLoc pile = loc_near(3265, AG->p.x, AG->p.y, 0);
            DV_TRY(QLOC(3265, tx(pile.tile), ty(pile.tile), 0, 1));
            UNTIL(AG->p.y > 9690, 10);
        } else if (AG->p.x >= 2444) {
            DV_TRY(go(2448, 9722, 0, 0));
            DV_TRY(QLOC(ROPE, 2443, 9718, 0, 1));
            UNTIL(AG->p.x < 2444, 10);
        } else {
            if (!held(rope)) return dv_fail("out of rope at the swing");
            DV_TRY(QUSE_LOC(rope, SWING, 2460, 9699, 0));
            ticks(3);
        }
    }
    if (cheb(AG->p.x, AG->p.y, 2466, 9699) > 3) return dv_fail("the rope swing never crossed the pit (at %d,%d)", AG->p.x, AG->p.y);
    while (held(rope)) DV_TRY(drop(rope));
    if (held(bow)) DV_TRY(drop(bow));
    if (held(arrow)) DV_TRY(drop(arrow));
    DV_TRY(gear_up());
    DV_TRY(up_grid_walk());
    DV_TRY(go(2464, 9674, 0, 0));
    DV_TRY(QLOC(3264, 2416, 9674, 0, 1));
    UNTIL(AG->p.y < 9665, 10);
    if (AG->p.y >= 9665) return dv_fail("the well kept the agent out");
    for (int k = 0; k < 20 && AG->p.y > 9654; k++) {
        rest();
        DV_TRY(QLOC(3266, 2393, 9655, 0, 1));
    }
    if (AG->p.y > 9654) return dv_fail("the slave cage stayed locked");
    DV_TRY(QUSE_LOC(obj_named("spade"), 3216, 2393, 9650, 0));
    UNTIL(AG->p.y <= 9646, 10);
    for (int t = 0; t < 12 && AG->p.x > 2373; t++) {
        rest();
        DV_TRY(go(2375, 9644, 0, 0));
        DV_TRY(QLOC(3238, 2374, 9644, 0, 1));
        ticks(3);
    }
    for (int t = 0; t < 12 && AG->p.y > 9638; t++) {
        rest();
        DV_TRY(go(2373, 9640, 0, 0));
        DV_TRY(QLOC(3238, 2374, 9639, 0, 1));
        ticks(3);
    }
    if (AG->p.y > 9638) return dv_fail("the ledges were never crossed (at %d,%d)", AG->p.x, AG->p.y);
    DV_TRY(QLOC(TUNNEL, 2375, 9611, 0, 1));
    UNTIL(AG->p.y > 9660, 10);
    DV_TRY(QLOC(CAVERN_DOOR, 2368, 9717, 0, 1));
    UNTIL(AG->plane == 1, 10);
    if (AG->plane != 1) return dv_fail("the cavern door stayed shut");
    DV_TRY(go(2145, 4648, 1, 0));
    DV_TRY(QLOC(TEMPLE_DOOR, 2143, 4648, 1, 1));
    UNTIL(AG->p.x < 2100, 10);
    if (AG->p.x >= 2100) return dv_fail("Iban's temple doors did not open on the voyage temple");
    DV_TRY(QLOC(WELL, 2008, 4711, 1, 1));
    UNTIL(AG->plane == 0, 10);
    DV_TRY(go(2314, 9624, 0, 0));
    DV_TRY(QLOC(CAVE_EXIT, 2312, 9623, 0, 1));
    UNTIL(AG->p.y < 4000, 10);
    return AG->p.y < 4000 ? 1 : dv_fail("the well cave kept the agent in");
}

/** Melee gear worn, the pass kit and food for one trip west, everything else but keep banked. */
static int reg_pack(const char* const* keep, int n) {
    DV_TRY(gear_up());
    DV_TRY(stash_only(keep, n));
    DV_TRY(get(obj_named("shortbow"), 1));
    DV_TRY(get(obj_named("bronze_arrow"), 5));
    DV_TRY(get(obj_named("spade"), 1));
    DV_TRY(get(obj_named("rope"), 3));
    DV_TRY(get(obj_named("tinderbox"), 1));
    return get(obj_named("shark"), 10);
}

/** The still's menu, as the chemist and the wiki run it: the tar regulator to afterburner, the pressure valve to controlled once the
    needle reaches 4, a coal whenever heat is at most 6 with little temperature left, else wait; until the naphtha comes. */
static int reg_still(void) {
    uint16_t naphtha = obj_named("regicide_barrel_naphtha");
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 30);
    for (int t = 0; t < 3000 && !held(naphtha); t++) {
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node == OSRS_QUEST_NODE_END || OSRS_QUEST_NODES[node].kind != OSRS_QN_MENU) {
            if (AG->modal != WORLD_MODAL_DIALOG && AG->delay_state == WORLD_DELAY_NONE && AG->queue_n == 0) return dv_fail("the still closed early");
            tick();
            continue;
        }
        int p = (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_STILL_P), h = (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_STILL_H);
        int v = (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_STILL_V), r = (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_STILL_R);
        int temp = (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_STILL_TEMP);
        const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
        const char* want = strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b].text], "Turn it left") == 0 ? "Turn it right"
                         : r < 2                                                                         ? "Tar regulator"
                         : v == 0 && p >= 4                                                              ? "Pressure valve"
                         : h <= 6 && temp <= 20                                                          ? "Add coal"
                                                                                                         : "Wait";
        int pick = -1;
        for (int k = 0; k < m->a && pick < 0; k++)
            if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], want)) pick = k;
        if (pick < 0) return dv_fail("the still menu has no %s", want);
        act[WHEAD_IFACE] = WIF_WIN + pick;
        tick();
    }
    return held(naphtha) ? 1 : dv_fail("no naphtha from the still");
}

enum { REG_IORWERTH = 8758, REG_TRACKER = 8761, REG_TRACKS = 2004, REG_LAZY_GUARD = 8762, REG_CHEMIST = 1146, REG_STILL = 4026,
       REG_TAR = 3975, REG_SULPHUR = 3962, REG_CATAPULT = 3976, REG_FOREST_WEST = 3937, REG_CAMP_FOREST = 3998, REG_OLD_GUARD = 639 };

/** Regicide from fresh: Underground Pass, Agility 56, King Lathas, two trips west through the pass (the tracker and the camp, then the
    catapult), the bomb made in between (limestone burnt to quicklime at a furnace in gloves, ground with a pot; sulphur ground; the coal
    tar distilled at the Rimmington chemist's still; a strip of cloth for the fuse), Arianwyn at the castle, King Lathas. */
static int q_regicide(void) {
    keep("cooked_rabbit");
    DV_TRY(train(OSRS_SKILL_AGILITY, 56));
    DV_TRY(west_upass());
    uint16_t barrel = obj_named("regicide_barrel_empty"), tar = obj_named("regicide_barrel_tar"), sulphur = obj_named("regicide_sulphar");
    uint16_t book = obj_named("regicide_alchemy"), pendant = obj_named("regicide_crystal_pendant"), limestone = obj_named("limestone");
    uint16_t pestle = obj_named("pestle_and_mortar"), quicklime = obj_named("regicide_quicklime"), cloth = obj_named("regicide_cloth");
    uint16_t lime_dust = obj_named("regicide_quicklime_dust"), sulphur_dust = obj_named("regicide_sulphar_dust");
    uint16_t naphtha = obj_named("regicide_barrel_naphtha"), mix = obj_named("regicide_barrel_naphtha_quicklime_mix");
    uint16_t bomb = obj_named("regicide_barrel_lid"), fused = obj_named("regicide_barrel_lid_fused"), rabbit = obj_named("cooked_rabbit");
    DV_TRY(QTALK(WEST_LATHAS, "I assume you have a plan?", "Yes."));
    REG_STAGE(2, "King Lathas did not send the agent");
    DV_TRY(reg_pack(QSEQ()));
    DV_TRY(reg_to_isafdar());
    DV_TRY(reg_listen(40));
    REG_STAGE(3, "no scouts met in Isafdar");
    DV_TRY(QTALK(REG_IORWERTH));
    REG_STAGE(4, "Lord Iorwerth sent no tracker");
    DV_TRY(QTALK(REG_TRACKER));
    REG_STAGE(5, "the tracker asked no proof");
    DV_TRY(QTALK(REG_IORWERTH));
    if (!held(pendant)) return dv_fail("no crystal pendant from Iorwerth");
    DV_TRY(QTALK(REG_TRACKER));
    REG_STAGE(6, "the pendant was not shown");
    DV_TRY(QLOC(REG_TRACKS, 2240, 3150, 0, 1));
    REG_STAGE(7, "the tracks were not followed");
    DV_TRY(QTALK(REG_TRACKER));
    REG_STAGE(8, "the tracker taught nothing");
    for (int k = 0; k < 6 && qvar(OSRS_QUEST_REGICIDE) == 8; k++) {
        if (AG->p.x > 2300 || held(obj_named("shark")) < 4) {
            DV_TRY(reg_pack(QSEQ()));
            DV_TRY(reg_to_isafdar());
        }
        rest();
        if (owned(REG_OLD_GUARD) == WORLD_NONE32) {
            DV_TRY(go(2234, 3149, 0, 0));
            DV_TRY(QLOC(REG_FOREST_WEST, 2232, 3148, 0, 1));
            UNTIL(owned(REG_OLD_GUARD) != WORLD_NONE32, 10);
        }
        if (owned(REG_OLD_GUARD) != WORLD_NONE32) fight(owned(REG_OLD_GUARD), 3000);
    }
    REG_STAGE(9, "no Tyras guard killed");
    DV_TRY(go(2188, 3172, 0, 0));
    DV_TRY(QLOC(REG_CAMP_FOREST, 2187, 3169, 0, 1));
    REG_STAGE(10, "the camp was not entered");
    DV_TRY(QTALK(REG_IORWERTH));
    REG_STAGE(11, "no book from Iorwerth");
    for (int trip = 0; !held(book) || held(tar) < 2 || !held(sulphur); trip++) {
        if (trip == 3) return dv_fail("the book, tar and sulphur lost on three trips out of Isafdar");
        if (trip) {
            DV_TRY(reg_pack(QSEQ("regicide_alchemy", "regicide_barrel_tar", "regicide_sulphar")));
            DV_TRY(reg_to_isafdar());
        }
        if (!held(book)) DV_TRY(QTALK(REG_IORWERTH));
        if (!held(book)) return dv_fail("no Big Book of Bangs");
        uint32_t tars = held(tar);
        for (uint32_t k = tars; k < 2; k++) DV_TRY(take(barrel, 200));
        for (uint32_t k = tars; k < 2; k++) DV_TRY(QUSE_LOC(barrel, REG_TAR, 2223, 3123, 0));
        if (held(tar) < 2) return dv_fail("%u barrels of coal tar", held(tar));
        if (!held(sulphur)) {
            DV_TRY(QLOC(REG_SULPHUR, 2222, 3125, 0, 1));
            UNTIL(held(sulphur), 20);
            if (!held(sulphur)) return dv_fail("no sulphur (message %u)", AG->message);
        }
        DV_TRY(STASH("regicide_alchemy", "regicide_barrel_tar", "regicide_sulphar"));
    }
    DV_TRY(train(OSRS_SKILL_CRAFTING, 10));
    DV_TRY(get(obj_named("ball_of_wool"), 4));
    DV_TRY(sk_make_at(sk_facility(SKILL_FACILITY_LOOM, 0), OSRS_OBJ_NONE, cloth));
    if (!held(cloth)) return dv_fail("no strip of cloth from the loom");
    DV_TRY(get(book, 1));
    DV_TRY(get(tar, 2));
    DV_TRY(get(sulphur, 1));
    DV_TRY(get(pestle, 1));
    DV_TRY(get(obj_named("pot_empty"), 1));
    DV_TRY(get(limestone, 1));
    DV_TRY(get(obj_named("leather_gloves"), 1));
    DV_TRY(wear(obj_named("leather_gloves")));
    DV_TRY(QUSE_LOC(limestone, 24009, 2974, 3369, 0));
    if (!held(quicklime)) return dv_fail("no quicklime from the furnace");
    if (!use_on_item(pestle, quicklime)) return dv_fail("pestle on the quicklime masked");
    UNTIL(held(lime_dust), 5);
    if (!use_on_item(pestle, sulphur)) return dv_fail("pestle on the sulphur masked");
    UNTIL(held(sulphur_dust), 5);
    if (!held(lime_dust) || !held(sulphur_dust)) return dv_fail("the bomb's powders were not ground");
    DV_TRY(get(obj_named("coal"), 14));
    DV_TRY(QTALK(REG_CHEMIST));
    WorldLoc still = loc_near(REG_STILL, 2927, 3212, 0);
    if (!loc_any_class(still)) DV_TRY(go(2927, 3212, 0, 1));
    if (!use_on_loc(tar, still)) return dv_fail("coal tar on the still masked");
    DV_TRY(reg_still());
    if (!use_on_item(lime_dust, naphtha)) return dv_fail("quicklime on the naphtha masked");
    UNTIL(held(mix), 5);
    if (!use_on_item(sulphur_dust, mix)) return dv_fail("sulphur on the mix masked");
    UNTIL(held(bomb), 5);
    if (!use_on_item(cloth, bomb)) return dv_fail("cloth on the bomb masked");
    UNTIL(held(fused), 5);
    if (!held(fused)) return dv_fail("no barrel bomb");
    DV_TRY(get(rabbit, 1));
    DV_TRY(reg_pack(QSEQ("regicide_barrel_lid_fused", "cooked_rabbit")));
    DV_TRY(reg_to_isafdar());
    DV_TRY(QTALK(REG_LAZY_GUARD));
    if (osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_REGICIDE_GIVEN_RABBIT) != 1) return dv_fail("the catapult guard kept watching");
    DV_TRY(QUSE_LOC(fused, REG_CATAPULT, 2185, 3183, 0));
    UNTIL(qvar(OSRS_QUEST_REGICIDE) == 12, 40);
    REG_STAGE(12, "the catapult never fired");
    DV_TRY(QTALK(REG_IORWERTH));
    REG_STAGE(13, "no letter from Iorwerth");
    DV_TRY(go(2587, 3299, 0, 0));
    DV_TRY(reg_listen(10));
    REG_STAGE(14, "Arianwyn never spoke");
    DV_TRY(QTALK(WEST_LATHAS));
    return qdone(OSRS_QUEST_REGICIDE) ? 1 : dv_fail("Regicide stage %d", qvar(OSRS_QUEST_REGICIDE));
}

static void re_cure(void) {
    if (AG->c.toxin == WORLD_TOXIN_NONE) return;
    static const char* const pots[4] = {"4doseantipoison", "3doseantipoison", "2doseantipoison", "1doseantipoison"};
    for (int k = 0; k < 4; k++) {
        uint16_t p = obj_named(pots[k]);
        if (held(p)) {
            inv_op(p, 1);
            tick();
            return;
        }
    }
}

static int re_clear(void) {
    re_cure();
    for (int k = 0; k < 4 && attacker() != WORLD_NONE32; k++) {
        DV_TRY(fight(attacker(), 600));
        re_cure();
    }
    return 1;
}

static int re_to_isafdar(void) {
    if (AG->p.x <= 2386 && AG->p.y <= 3333 && AG->plane == 0) return 1;
    DV_TRY(go(2386, 3336, 0, 1));
    DV_TRY(QLOC(3945, 2386, 3334, 0, 1));
    UNTIL(AG->p.y <= 3333, 10);
    return AG->p.y <= 3333 ? 1 : dv_fail("Arandar pass gate stayed shut (at %d,%d)", AG->p.x, AG->p.y);
}

static int q_roving_elves(void) {
    const int Q = OSRS_QUEST_ROVINGELVES;
    if (qdone(Q)) return 1;
    enum { ISLWYN = 890, MOSS_GUARDIAN = 891, ELUNED = 1116, WF_EXIT_DOOR = 2000, WF_BARREL = 2022 };
    uint16_t pebble = obj_named("glarials_pebble_waterfall_quest"), old_seed = obj_named("roving_old_consecration_seed"),
             new_seed = obj_named("roving_new_consecration_seed"), spade = obj_named("spade"), rope = obj_named("rope"),
             bow = obj_named("crystal_bow_2500"), shark = obj_named("shark"), recoil = obj_named("ring_of_recoil"),
             ammy = obj_named("amulet_of_power"), anti = obj_named("4doseantipoison");
    DV_TRY(q_waterfall());
    DV_TRY(q_regicide());
    DV_TRY(melee_ready(60, 0));

    /* Start with Islwyn and get instructions from Eluned via Arandar. */
    DV_TRY(gear_up());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(anti, 2) && ge_get(shark, 10));
    DV_TRY(re_to_isafdar());
    for (int k = 0; k < 6 && qvar(Q) < 1; k++) {
        DV_TRY(re_clear());
        DV_TRY(QTALK(ISLWYN, "Yes."));
    }
    STEP("RE: started", qvar(Q) == 1);
    for (int k = 0; k < 6 && qvar(Q) < 2; k++) {
        DV_TRY(re_clear());
        DV_TRY(QTALK(ELUNED));
    }
    STEP("RE: Eluned explained consecration", qvar(Q) == 2);

    /* Unarmed + Glarial-safe gear into Glarial's Tomb to kill a level-84 Moss Guardian. */
    DV_TRY(bank_except(NULL));
    for (int k = 0; k < OSRS_WORN_SLOTS; k++)
        if (AG->worn.obj[k] != OSRS_OBJ_NONE && osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, AG->worn.obj[k]))
            DV_TRY(unwear(AG->worn.obj[k]));
    DV_TRY(bank_except(NULL));
    DV_TRY(get(pebble, 1) && get(ammy, 1) && wear(ammy) && get(recoil, 2) && wear(recoil) && ge_get(shark, 20));
    DV_TRY(USE_LOC(pebble, loc_near(WF_TOMBSTONE, 2558, 3445, 0)));
    UNTIL(AG->p.y > 9000, 10);
    STEP("RE: inside Glarial's Tomb", AG->p.y > 9000);
    for (int tries = 0; tries < 4 && !held(old_seed); tries++) {
        uint32_t mg = spawn_near(MOSS_GUARDIAN, 2541, 9845, 0);
        if (!world_npc_targetable(&W->npcs[mg])) {
            ticks(15);
            continue;
        }
        if (held(recoil) && !wearing(recoil)) wear(recoil);
        DV_TRY(fight(mg, 4000));
        if (qvar(Q) >= 3) DV_TRY(take(old_seed, 40));
    }
    STEP("RE: consecration seed obtained", qvar(Q) == 3 && held(old_seed));

    /* Return to Eluned to enchant the consecration seed. */
    const uint16_t keep_old[] = {old_seed, 0};
    DV_TRY(gear_up());
    DV_TRY(bank_except(keep_old));
    DV_TRY(get(anti, 2) && ge_get(shark, 10));
    DV_TRY(re_to_isafdar());
    for (int k = 0; k < 6 && qvar(Q) < 4; k++) {
        DV_TRY(re_clear());
        DV_TRY(QTALK(ELUNED));
    }
    STEP("RE: enchanted seed received", qvar(Q) == 4 && held(new_seed));

    /* Plant the enchanted consecration seed in the Waterfall Dungeon raised chalice room. */
    const uint16_t keep_new[] = {new_seed, 0};
    DV_TRY(bank_except(keep_new));
    DV_TRY(get(rope, 1) && get(spade, 1) && ge_get(shark, 8));
    DV_TRY(wf_ledge());
    DV_TRY(LOC_OP(loc_near(WF_LEDGE_DOOR, 2511, 3464, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(LOC_OP(loc_near(WF_FALLS_CRATE, 2589, 9888, 0), 1));
    DV_TRY(LOC_OP(loc_near(WF_BAX_DOOR_2, 2566, 9901, 0), 1));
    UNTIL(AG->p.x >= 2599, 10);
    STEP("RE: inside raised chalice room", AG->p.x >= 2599 && AG->p.y >= 9900);
    DV_TRY(go(2602, 9910, 0, 1));
    DV_TRY(inv_op(new_seed, 1));
    UNTIL(qvar(Q) == 5, 20);
    STEP("RE: consecration seed planted", qvar(Q) == 5);
    DV_TRY(LOC_OP(loc_near(WF_BAX_DOOR_2, 2604, 9900, 0), 1));
    UNTIL(AG->p.x < 2580, 10);
    DV_TRY(LOC_OP(loc_near(WF_BAX_DOOR_2, 2566, 9901, 0), 1));
    DV_TRY(LOC_OP(loc_near(WF_EXIT_DOOR, 2575, 9861, 0), 1));
    UNTIL(AG->p.y < 9000, 10);
    DV_TRY(LOC_OP(loc_near(WF_BARREL, 2512, 3463, 0), 1));
    UNTIL(AG->p.y < 3440, 20);

    /* Return to Islwyn for Crystal bow reward and quest completion. */
    DV_TRY(gear_up());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(anti, 2) && ge_get(shark, 10));
    DV_TRY(re_to_isafdar());
    for (int k = 0; k < 6 && !qdone(Q); k++) {
        DV_TRY(re_clear());
        DV_TRY(QTALK(ISLWYN, "Shields are for wimps! Give me the bow!"));
    }
    return qdone(Q) && held(bow) ? 1 : dv_fail("Roving Elves not done (stage %d, bow %u)", qvar(Q), held(bow));
}

/** Tribal Totem from fresh: Kangai Mau in Brimhaven, the address label off the horn crate in the Ardougne depot onto Cromperty's
    teleport block, the depot clerk sends it, Cromperty's teleport lands inside Handelmort Mansion, KURT on the combination door, the
    stairs searched at Thieving 21 then climbed, the totem from the chest upstairs back to Kangai Mau. */
static int q_tribal_totem(void) {
    if (qdone(OSRS_QUEST_TRIBALTOTEM)) return 1;
    enum { KANGAI = 5316, CLERK = 5313, CROMPERTY = 5314, HORN_CRATE = 2707, TELEPORT_CRATE = 2708, COMBO_DOOR = 2705, STAIRS = 2711,
           CHEST_SHUT = 2709, CHEST_OPEN = 2710 };
    DV_TRY(train(OSRS_SKILL_THIEVING, 21));
    DV_TRY(QTALK(KANGAI, "I'm in search of adventure!", "Ok, I will get it back."));
    DV_TRY(OPLOC(HORN_CRATE, 2));
    DV_TRY(FUSE_LOC("tribal_totem_label", TELEPORT_CRATE));
    DV_TRY(QTALK(CLERK, "So, when are you going to deliver this crate?"));
    DV_TRY(QTALK(CROMPERTY, "So what have you invented?", "Can I be teleported please?", "Yes, that sounds good. Teleport me!"));
    UNTIL(qvar(OSRS_QUEST_TRIBALTOTEM) == 4 && AG->delay_state == WORLD_DELAY_NONE, 20);
    DV_TRY(expect(qvar(OSRS_QUEST_TRIBALTOTEM) == 4, "Cromperty's teleport did not land in the mansion"));
    DV_TRY(OPLOC(COMBO_DOOR, 1));
    DV_TRY(lock_enter("KURT"));
    DV_TRY(OPLOC(COMBO_DOOR, 1));
    DV_TRY(OPLOC(STAIRS, 2));
    DV_TRY(OPLOC(STAIRS, 1));
    DV_TRY(expect(AG->plane == 1, "the stairs did not take the agent up"));
    DV_TRY(OPLOC(CHEST_SHUT, 1));
    DV_TRY(loc_op(loc_as(qloc(CHEST_SHUT), CHEST_OPEN), 1, OPTS()));
    DV_TRY(expect(held(O("tribal_totem")), "no totem from the chest"));
    DV_TRY(QTALK(KANGAI));
    return expect(qdone(OSRS_QUEST_TRIBALTOTEM), "Tribal Totem not done");
}

enum { SH_X0 = 2540, SH_Y0 = 3325, SH_W = 100, SH_H = 80, SH_GATE = 167, SH_INCINERATOR = 165, SH_HALGRIVE = 1115, SH_ORBON = 3984 };

static const int SH_DIR[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

static int sh_open(int x, int y, int dx, int dy) { return world_step_mask(W, (uint32_t)x, (uint32_t)y, 0) & world_step_bit(dx, dy); }

static int sh_in_gate(int x, int y) { return x >= 2592 && x <= 2594 && y >= 3360 && y <= 3363; }

static int sh_cell(int x, int y) { return x < SH_X0 || y < SH_Y0 || x >= SH_X0 + SH_W || y >= SH_Y0 + SH_H ? -1 : (x - SH_X0) * SH_H + y - SH_Y0; }

/** Where a prod from the tile behind (x, y) in direction s leaves the sheep: four tiles on, short of the first closed step. */
static int sh_land(int x, int y, int s) {
    for (int t = 0; t < 4 && sh_open(x, y, SH_DIR[s][0], SH_DIR[s][1]); t++) x += SH_DIR[s][0], y += SH_DIR[s][1];
    return sh_cell(x, y);
}

/** The first prod direction of the fewest prods that leave the sheep at (x, y) in lostcity's gate zone (sheepherder_pen_gate), each prod
    from an open tile behind it and not banned (ban[cell] bit s); -1 for none. */
static int sh_plan(int x, int y, const uint8_t* ban) {
    static OSRS_THREAD_LOCAL int8_t first[SH_W * SH_H];
    static OSRS_THREAD_LOCAL int q[SH_W * SH_H];
    int start = sh_cell(x, y), qh = 0, qt = 0;
    if (start < 0) return -1;
    memset(first, -2, sizeof(first));
    first[start] = -1, q[qt++] = start;
    while (qh < qt) {
        int c = q[qh++], cx = SH_X0 + c / SH_H, cy = SH_Y0 + c % SH_H;
        for (int s = 0; s < 4; s++) {
            int bx = cx - SH_DIR[s][0], by = cy - SH_DIR[s][1], to = sh_land(cx, cy, s);
            if (to < 0 || to == c || first[to] != -2 || ban[c] >> s & 1 || !sh_open(bx, by, SH_DIR[s][0], SH_DIR[s][1])) continue;
            first[to] = (int8_t)(c == start ? s : first[c]);
            if (sh_in_gate(SH_X0 + to / SH_H, SH_Y0 + to % SH_H)) return first[to];
            q[qt++] = to;
        }
    }
    return -1;
}

/** Herds a sheep of base npc into the pen: the agent stands behind it for the first prod of the plan and prods (in the gate zone any
    prod), until the sheep's varbit reads 1 (it jumped the gate); a prod whose standing tile the agent could not reach is banned there. */
static int sh_herd(uint16_t base, OsrsQuestVarRef var) {
    static OSRS_THREAD_LOCAL uint8_t ban[SH_W * SH_H];
    memset(ban, 0, sizeof(ban));
    for (int k = 0; k < 400 && osrs_quest_var_get(AG->quest, var) != 1; k++) {
        uint32_t i = spawn_near(base, 2593, 3361, 0);
        const WorldNpc* n = &W->npcs[i];
        int at = sh_cell(n->x, n->y);
        if (at < 0) return dv_fail("sheep %u at %u,%u is off the herding box", base, n->x, n->y);
        int s = sh_in_gate(n->x, n->y) ? -1 : sh_plan(n->x, n->y, ban);
        if (s < 0 && !sh_in_gate(n->x, n->y)) {
            memset(ban, 0, sizeof(ban));
            tick();
            continue;
        }
        int went = s < 0 ? go_npc(i) : go(n->x - SH_DIR[s][0], n->y - SH_DIR[s][1], 0, 0);
        dv_note("herd %u at %u,%u prod %d went %d", base, n->x, n->y, s, went);
        if (!went) {
            if (s >= 0) ban[at] |= (uint8_t)(1 << s);
            tick();
            continue;
        }
        if (!click(npc_class(i, 1))) return dv_fail("sheep %u at %u,%u: Prod masked", base, n->x, n->y);
        UNTIL(!busy(), 12);
        UNTIL(n->x == n->dest_x && n->y == n->dest_y, 8);
        if (s >= 0 && sh_cell(n->x, n->y) == at) ban[at] |= (uint8_t)(1 << s);
    }
    return osrs_quest_var_get(AG->quest, var) == 1 ? 1 : dv_fail("sheep %u never jumped the gate", base);
}

/** Sheep Herder from fresh: Councillor Halgrive, Doctor Orbon's suit for 100 coins, the cattleprod from the pen, then each sheep herded
    through the west gate, fed the poison in the pen, its bones burnt in the incinerator; Halgrive again. */
static int q_sheep_herder(void) {
    if (qdone(OSRS_QUEST_SHEEPHERDER)) return 1;
    static const char* const bones[4] = {"sheepbonesa", "sheepbonesb", "sheepbonesc", "sheepbonesd"};
    const OsrsQuestVarRef var[4] = {OSRS_QUEST_VAR_SHEEP_A, OSRS_QUEST_VAR_SHEEP_B, OSRS_QUEST_VAR_SHEEP_C, OSRS_QUEST_VAR_SHEEP_D};
    DV_TRY(prepare(30, NULL, 0));
    DV_TRY(need("coins", 100));
    DV_TRY(QTALK(SH_HALGRIVE, "What's wrong?", "I can do that for you."));
    DV_TRY(QTALK(SH_ORBON, "Ok, I'll take it."));
    DV_TRY(wear(O("plague_jacket")) && wear(O("plague_trousers")));
    DV_TRY(go(2593, 3361, 0, 0));
    DV_TRY(OPLOC(SH_GATE, 1));
    DV_TRY(pickup("cattleprod") && wear(O("cattleprod")));
    for (int c = 0; c < 4; c++) {
        DV_TRY(OPLOC(SH_GATE, 1));
        DV_TRY(sh_herd((uint16_t)(6179 + c), var[c]));
        DV_TRY(OPLOC(SH_GATE, 1));
        DV_TRY(FUSE_NPC("poisoned_feed", 3990 + c));
        DV_TRY(take(O(bones[c]), 40));
        DV_TRY(FUSE_LOC(bones[c], SH_INCINERATOR));
        UNTIL(osrs_quest_var_get(AG->quest, var[c]) == 6, 10);
        DV_TRY(expect(osrs_quest_var_get(AG->quest, var[c]) == 6, "the bones did not burn"));
    }
    DV_TRY(OPLOC(SH_GATE, 1));
    DV_TRY(QTALK(SH_HALGRIVE));
    return expect(qdone(OSRS_QUEST_SHEEPHERDER), "Sheep Herder not done");
}

/** The answer to the dome professor's sign menu for the agent's observatory_starsign: the pages before the sign's, then its name. */
static int ob_name_sign(void) {
    static const char* const name[13] = {"", "Capricorn", "Virgo", "Libra", "Aquarius", "Scorpio", "Leo", "Aries", "Sagittarius", "Gemini",
                                         "Pisces", "Taurus", "Cancer"};
    static const int page[13] = {0, 1, 2, 2, 1, 1, 2, 4, 1, 3, 4, 3, 3};
    int sign = (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_OB_STARSIGN);
    if (sign < 1 || sign > 12) return dv_fail("no star sign seen (%d)", sign);
    const char* seq[6] = {"-"};
    int n = 1;
    for (int p = 1; p < page[sign]; p++) seq[n++] = "~ next ~";
    seq[n++] = name[sign];
    return q_npc(spawn_near(6404, AG->p.x, AG->p.y, AG->plane), 1, OSRS_OBJ_NONE, seq, n);
}

/** Observatory Quest from fresh: the professor's three planks, bronze bar and molten glass; the kitchen key from the south-eastern chests of
    the dungeon, the sleeping guard prodded awake and killed, the kitchen gate unlocked, the lens mould out of the goblin stove; the lens
    made from the glass he gives back; up the dungeon's south stairs into the Observatory, the telescope, the sign named. */
static int q_observatory(void) {
    if (qdone(OSRS_QUEST_OBSERVATORY)) return 1;
    enum { PROF = 6403, GUARD = 5368, GATE = 2199, STOVE = 25442, SOUTH_STAIRS = 25429, DOME_UP = 25431, SCOPE = 25591 };
    static const int chest[3][4] = {{25385, 25386, 2364, 9355}, {25387, 25388, 2360, 9366}, {25389, 25390, 2351, 9361}};
    DV_TRY(prepare(40, NULL, 0));
    DV_TRY(need("trout", 10) && need("woodplank", 3) && need("bronze_bar", 1) && need("molten_glass", 1));
    DV_TRY(QTALK(PROF, "An Observatory?", "Yes."));
    for (int k = 0; k < 3; k++) DV_TRY(QTALK(PROF));
    DV_TRY(expect(qvar(OSRS_QUEST_OBSERVATORY) == 4, "the professor did not take the planks, bar and glass"));
    for (int c = 0; c < 3 && !held(O("keep_key")); c++) {
        WorldLoc closed = loc_near((uint32_t)chest[c][0], chest[c][2], chest[c][3], 0);
        WorldLoc opened = loc_as(closed, (uint32_t)chest[c][1]);
        for (int k = 0; k < 4 && !loc_class(opened, 1); k++) DV_TRY(LOC_OP(closed, 1));
        DV_TRY(LOC_OP(opened, 1));
    }
    DV_TRY(expect(held(O("keep_key")), "no kitchen key in the south-eastern chests"));
    uint32_t guard = spawn_near(GUARD, 2327, 9394, 0);
    static const int side[4][2] = {{0, 1}, {1, 0}, {-1, 0}, {0, -1}};
    for (int k = 0; k < 16 && owned_spawn(5369) == WORLD_NONE32; k++) {
        const WorldNpc* g = &W->npcs[guard];
        int gx = g->x + side[k & 3][0], gy = g->y + side[k & 3][1];
        if (gy <= 9393 || !go(gx, gy, 0, 0)) {
            dv_why[0] = 0;
            continue;
        }
        int c = npc_class(guard, 1);
        if (!c || !click(c)) {
            dv_why[0] = 0;
            continue;
        }
        UNTIL(owned_spawn(5369) != WORLD_NONE32 || AG->message == WORLD_MSG_CANT_REACH, 6);
    }
    DV_TRY(kill_owned(5369));
    DV_TRY(QLOC(GATE, 2327, 9393, 0, 1));
    DV_TRY(QLOC(STOVE, 2326, 9389, 0, 1));
    DV_TRY(expect(held(O("lens_mould")), "no lens mould from the stove"));
    DV_TRY(QLOC(GATE, 2327, 9393, 0, 1));
    DV_TRY(QTALK(PROF));
    DV_TRY(use_held("molten_glass", "lens_mould"));
    DV_TRY(QTALK(PROF));
    DV_TRY(expect(qvar(OSRS_QUEST_OBSERVATORY) == 6, "the professor did not take the lens"));
    DV_TRY(QLOC(SOUTH_STAIRS, 2335, 9351, 0, 1));
    DV_TRY(QLOC(DOME_UP, 2444, 3159, 0, 1));
    DV_TRY(QTALK(6404));
    DV_TRY(QLOC(SCOPE, 2440, 3159, 1, 1));
    DV_TRY(ob_name_sign());
    return expect(qdone(OSRS_QUEST_OBSERVATORY), "Observatory Quest not done");
}

/** Holds a bloated toad: the bellows filled at the swamp bubbles when empty, a live swamp toad inflated (three at a time). */
static int bc_toads(void) {
    static const char* const full[3] = {"filled_ogre_bellow3", "filled_ogre_bellow2", "filled_ogre_bellow1"};
    if (held(O("bloated_toad"))) return 1;
    while (held(O("bloated_toad")) < 3) {
        if (held(O("empty_ogre_bellows"))) DV_TRY(OPLOC(684, 1));
        int f = held(O(full[0])) ? 0 : held(O(full[1])) ? 1 : 2;
        DV_TRY(fuse_npc(full[f], spawn_reach(1473, NULL, 0), OPTS()));
    }
    return 1;
}

/** Big Chompy Bird Hunting from fresh: Rantz's six ogre arrows, the bellows from the ogre chest in the cave, three bloated toads from
    the swamp, the bait dropped in Rantz's clearing until a chompy lands and Rantz misses it, his bow lent, the chompy shot and plucked,
    Bugs' and Fycie's seasonings with Rantz's, the spit roast, the seasoned chompy to Rantz. */
static int q_big_chompy(void) {
    if (qdone(OSRS_QUEST_BIGCHOMPYBIRDHUNTING)) return 1;
    enum { RANTZ = 1470, BUGS = 1472, FYCIE = 1471, CHOMPY = 1475, CHOMPY_DEAD = 1476, CAVE = 3379, CAVE_EXIT = 3380,
           CHEST = 3377, CHEST_OPEN = 3378, SPIT = 6895 };
    static const char* const flavour[3][3] = {{"", "potato", "onion"}, {"", "equa_leaves", "cabbage"}, {"", "tomato", "doogleleaves"}};
    const OsrsQuestVarRef var[3] = {OSRS_QUEST_VAR_BC_RANTZ_FLAVOUR, OSRS_QUEST_VAR_BC_BUGS_FLAVOUR, OSRS_QUEST_VAR_BC_FYCIE_FLAVOUR};
    DV_TRY(train(OSRS_SKILL_COOKING, 30) && train(OSRS_SKILL_RANGED, 30) && train(OSRS_SKILL_FLETCHING, 5));
    DV_TRY(need("ogre_arrow", 40) && need("trout", 5));
    DV_TRY(QTALK(RANTZ, "Yes."));
    DV_TRY(QTALK(RANTZ, "How do we make the chompys come?", "Ok, thanks."));
    DV_TRY(OPLOC(CAVE, 1));
    for (int k = 0; k < 40 && !held(O("empty_ogre_bellows")); k++) {
        WorldLoc chest = qloc(CHEST), open = world_loc_find(W, chest.tile, osrs_world_def_of_cache_id(W->s, CHEST_OPEN), chest.shape_angle);
        if (open.src != WORLD_NONE32) DV_TRY(loc_op(open, 1, OPTS()));
        else DV_TRY(OPLOC(CHEST, 1));
    }
    DV_TRY(expect(held(O("empty_ogre_bellows")), "no bellows from the ogre chest"));
    DV_TRY(OPLOC(CAVE_EXIT, 1));
    DV_TRY(bc_toads());
    DV_TRY(QTALK(RANTZ));
    for (int k = 0; k < 20 && qvar(OSRS_QUEST_BIGCHOMPYBIRDHUNTING) < 40; k++) {
        DV_TRY(bc_toads());
        DV_TRY(go(2635, 2966, 0, 0));
        DV_TRY(drop(O("bloated_toad")));
        UNTIL(qvar(OSRS_QUEST_BIGCHOMPYBIRDHUNTING) >= 40, 130);
        dv_note("bait %d: progress %u, toad rolls %u", k, qvar(OSRS_QUEST_BIGCHOMPYBIRDHUNTING), osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_BC_TOAD));
    }
    DV_TRY(expect(qvar(OSRS_QUEST_BIGCHOMPYBIRDHUNTING) >= 40, "Rantz never shot at a chompy"));
    for (int k = 0; k < 4 && !held(O("ogre_bow")); k++)
        defend() || QTALK(RANTZ, "Come on, let me have a go...", "I'm actually quite strong... please let me try.");
    DV_TRY(wear(O("ogre_bow")) && wear(O("ogre_arrow")));
    for (int k = 0; k < 20 && owned_spawn(CHOMPY) == WORLD_NONE32; k++) {
        DV_TRY(bc_toads());
        DV_TRY(go(2635, 2966, 0, 0));
        DV_TRY(drop(O("bloated_toad")));
        UNTIL(owned_spawn(CHOMPY) != WORLD_NONE32, 130);
    }
    DV_TRY(kill_owned(CHOMPY));
    UNTIL(owned_spawn(CHOMPY_DEAD) != WORLD_NONE32, 10);
    DV_TRY(q_npc(owned_spawn(CHOMPY_DEAD), 4, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(take(O("raw_chompy"), 20));
    DV_TRY(QTALK(RANTZ));
    DV_TRY(OPLOC(CAVE, 1));
    DV_TRY(QTALK(BUGS) && QTALK(FYCIE));
    DV_TRY(OPLOC(CAVE_EXIT, 1));
    for (int tries = 0; tries < 5 && !held(O("cooked_s_chompy")); tries++) {
        if (held(O("ruined_chompy"))) DV_TRY(drop(O("ruined_chompy")));
        if (!held(O("raw_chompy"))) {
            for (int k = 0; k < 20 && owned_spawn(CHOMPY) == WORLD_NONE32; k++) {
                DV_TRY(bc_toads());
                DV_TRY(go(2635, 2966, 0, 0));
                DV_TRY(drop(O("bloated_toad")));
                UNTIL(owned_spawn(CHOMPY) != WORLD_NONE32, 130);
            }
            DV_TRY(kill_owned(CHOMPY));
            UNTIL(owned_spawn(CHOMPY_DEAD) != WORLD_NONE32, 10);
            DV_TRY(q_npc(owned_spawn(CHOMPY_DEAD), 4, OSRS_OBJ_NONE, QSEQ()));
            DV_TRY(take(O("raw_chompy"), 20));
        }
        for (int o = 0; o < 3; o++) DV_TRY(need(flavour[o][osrs_quest_var_get(AG->quest, var[o])], 1));
        DV_TRY(FUSE_LOC("raw_chompy", SPIT));
    }
    DV_TRY(expect(held(O("cooked_s_chompy")), "the chompy did not cook"));
    DV_TRY(QTALK(RANTZ));
    return expect(qdone(OSRS_QUEST_BIGCHOMPYBIRDHUNTING), "Big Chompy Bird Hunting not done");
}

/** Uses held item on visible ground obj (travelling to tile first), then waits for dialogue or idle. */
static int fuse_ground_obj(const char* item, const char* ground, int gx, int gy, int gp) {
    uint16_t go_id = O(ground);
    DV_TRY(go(gx, gy, gp, 0));
    if (!select_item(O(item))) return dv_fail("cannot select %s", item);
    int c = 0;
    for (int t = 0; t < 10 && !c; t++) {
        for (int k = 0; k < OA->n_obj; k++)
            if (OA->obj[k].obj == go_id && mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS]) {
                c = WACT_OBJ + k * WOBS_OPS;
                break;
            }
        if (!c) tick();
    }
    if (!c) return dv_fail("%s on ground %s masked", item, ground);
    DV_TRY(click(c));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 80);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(OPTS()) : 1;
}

/** Zogre Flesh Eaters from fresh: Jungle Potion + Big Chompy Bird Hunting prerequisites, Grish, Ogre Guard, Jiggig tomb clues
    (torn page, Brentle Vahn zombie + backpack, special coffin black prism), Dragon Inn bartender, Zavistic Rarve bell, Sithik Ints
    snooping + portrait + strange potion on tea + ogre confession, Grish comp ogre bow + gate key, Slash Bash with brutal arrows. */
static int q_zogre_flesh_eaters(void) {
    if (qdone(OSRS_QUEST_ZOGREFLESHEATERS)) return 1;
    enum {
        Q = OSRS_QUEST_ZOGREFLESHEATERS,
        GRISH = 860, GUARD = 864, BRENTLE = 880, SLASH_BASH = 882, BARTENDER = 1320,
        BARRICADE = 6878, STAIRS_DOWN = 6841, STAIRS_UP = 6842, COFFIN_SPEC = 6843, LECTERN = 6846,
        BELL = 6847, CAVEDOOR_L = 6872, DRAWERS = 6875, CUPBOARD = 6876, WARDROBE = 6877,
        SITHIK_BED = 6887, SKELETON = 6893, STAND = 6897, LADDER = 16683,
    };
    DV_TRY(train(OSRS_SKILL_SMITHING, 4) && train(OSRS_SKILL_FLETCHING, 30) &&
           train(OSRS_SKILL_ATTACK, 30) && train(OSRS_SKILL_STRENGTH, 20) && train(OSRS_SKILL_DEFENCE, 30) &&
           train(OSRS_SKILL_RANGED, 30));
    DV_TRY(q_jungle_potion());
    DV_TRY(train(OSRS_SKILL_HERBLORE, 8));
    DV_TRY(q_big_chompy());
    if (held(O("bloated_toad"))) DV_TRY(inv_op(O("bloated_toad"), 4));
    static const char* const bc_drop[] = {"filled_ogre_bellow3", "filled_ogre_bellow2", "filled_ogre_bellow1", "empty_ogre_bellows"};
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4 && held(O(bc_drop[i])); k++) DV_TRY(drop(O(bc_drop[i])));
    DV_TRY(go(3164, 3485, 0, 2));
    DV_TRY(bank_all_but(NULL));
    DV_TRY(need("shark", 8) && need("sanfew_salve_4_dose", 1));
    DV_TRY(gear_up());

    /* Start quest with Grish, have Ogre Guard smash barricade, climb over into Jiggig. */
    DV_TRY(QTALK(GRISH, "What do you mean sickies?", "Can I help in any way?",
                 "Ok, I'll check things out then and report back.", "Yes, I'm really sure!"));
    DV_TRY(expect(qvar(Q) == 2, "ZFE not started"));
    for (int k = 0; k < 3 && held(O("cooked_chompy")); k++) DV_TRY(drop(O("cooked_chompy")));
    for (int k = 0; k < 2 && held(O("3dose2restore")); k++) DV_TRY(drop(O("3dose2restore")));
    DV_TRY(QTALK(GUARD));
    DV_TRY(expect(qvar(Q) == 3, "guard did not smash barricade"));
    DV_TRY(go(2455, 3048, 0, 1));
    DV_TRY(OPLOC(BARRICADE, 1));
    DV_TRY(expect(AG->p.x > 2456, "did not cross Jiggig barricade"));

    /* Enter Jiggig tomb plane 2: lectern -> Brentle Vahn -> backpack -> special coffin -> black prism. */
    DV_TRY(go(2485, 3045, 0, 2));
    DV_TRY(LOC_OP(loc_near(STAIRS_DOWN, 2485, 3042, 0), 1));
    DV_TRY(expect(AG->plane == 2, "did not descend into Jiggig tomb"));
    DV_TRY(OPLOC(LECTERN, 1));
    DV_TRY(expect(held(O("zogre_necromantic_page")), "no torn page from lectern"));
    {
        int s = inv_slot(O("sanfew_salve_4_dose"));
        if (s >= 0 && mask()[WMASK_DRINK + 1 + s]) act[WHEAD_DRINK] = 1 + s, tick();
    }
    DV_TRY(OPLOC(SKELETON, 1));
    DV_TRY(kill_owned(BRENTLE));
    DV_TRY(take(O("zogre_brentle_vahn_backpack"), 25));
    DV_TRY(inv_op(O("zogre_brentle_vahn_backpack"), 1));
    DV_TRY(converse(OPTS()));
    if (held(O("rotten_food"))) DV_TRY(drop(O("rotten_food")));
    DV_TRY(expect(held(O("zogre_dragon_tankard")) && held(O("knife")), "backpack did not give tankard and knife"));
    DV_TRY(OPLOC(COFFIN_SPEC, 1));
    DV_TRY(FUSE_LOC("knife", COFFIN_SPEC));
    for (int k = 0; k < 20 && !held(O("zogre_black_prism")); k++) DV_TRY(OPLOC(COFFIN_SPEC, 1));
    DV_TRY(expect(held(O("zogre_black_prism")), "no black prism from special coffin"));
    DV_TRY(LOC_OP(loc_near(STAIRS_UP, 2478, 9437, 2), 1));
    DV_TRY(expect(AG->plane == 0, "did not exit Jiggig tomb"));
    DV_TRY(go(2457, 3048, 0, 1));
    DV_TRY(OPLOC(BARRICADE, 1));

    /* Dragon Inn bartender + Zavistic Rarve bell -> Sithik Ints upstairs. */
    DV_TRY(FUSE_NPC("zogre_dragon_tankard", BARTENDER));
    DV_TRY(OPLOC(BELL, 1));
    DV_TRY(go(2597, 3106, 0, 1));
    DV_TRY(LOC_OP(loc_near(LADDER, 2597, 3107, 0), 1));
    DV_TRY(expect(AG->plane == 1, "did not climb to Sithik's room"));
    DV_TRY(go_loc(qloc(SITHIK_BED), 1));
    DV_TRY(click(loc_class(qloc(SITHIK_BED), 1)));
    DV_TRY(MENU_SEQ("Do you know anything about the undead ogres at Jiggig?", "Ok, thanks."));
    for (int k = 0; k < 3; k++) DV_TRY(OPLOC(DRAWERS, 1));
    DV_TRY(OPLOC(CUPBOARD, 1));
    DV_TRY(OPLOC(WARDROBE, 1));
    DV_TRY(use_held("zogre_necrobook", "zogre_necromantic_page"));
    DV_TRY(converse(OPTS()));
    for (int k = 0; k < 25 && !held(O("zogre_sithik_portrait_good")); k++) {
        if (held(O("zogre_sithik_portrait_bad"))) DV_TRY(drop(O("zogre_sithik_portrait_bad")));
        if (!held(O("papyrus"))) DV_TRY(OPLOC(DRAWERS, 1));
        DV_TRY(FUSE_LOC("papyrus", SITHIK_BED));
    }
    DV_TRY(expect(held(O("zogre_sithik_portrait_good")), "no good portrait sketched"));
    DV_TRY(FUSE_NPC("zogre_sithik_portrait_good", BARTENDER));
    DV_TRY(expect(held(O("zogre_sithik_portrait_signed")), "bartender did not sign portrait"));

    /* Hand over evidence to Zavistic -> strange potion -> pour in Sithik's tea -> climb ladder -> Sithik confession. */
    DV_TRY(OPLOC(BELL, 1, "I have some items that I'd like you to look at."));
    DV_TRY(expect(qvar(Q) == 4 && held(O("zogre_ogre_trans_potion")), "Zavistic did not give strange potion"));
    DV_TRY(go(2597, 3106, 0, 1));
    DV_TRY(LOC_OP(loc_near(LADDER, 2597, 3107, 0), 1));
    DV_TRY(fuse_ground_obj("zogre_ogre_trans_potion", "zogre_cup_of_tea_sithix", 2592, 3103, 1));
    DV_TRY(expect(qvar(Q) == 6, "strange potion not poured into tea"));
    DV_TRY(go(2597, 3106, 0, 1));
    DV_TRY(LOC_OP(loc_near(LADDER, 2597, 3107, 0), 1));
    DV_TRY(go_loc(qloc(SITHIK_BED), 1));
    DV_TRY(click(loc_class(qloc(SITHIK_BED), 1)));
    DV_TRY(MENU_SEQ("How do I get rid of the disease?", "How do I get rid of the undead ogres?",
                    "How do I remove the effects of the spell from the area?", "Sorry, I have to go."));
    DV_TRY(expect(qvar(Q) == 8, "Sithik did not confess"));
    if (held(O("zogre_portrait_book"))) DV_TRY(drop(O("zogre_portrait_book")));
    if (held(O("papyrus"))) DV_TRY(drop(O("papyrus")));
    if (held(O("charcoal"))) DV_TRY(drop(O("charcoal")));
    if (held(O("knife"))) DV_TRY(drop(O("knife")));

    /* Report to Grish -> learn comp ogre bow + gate key; gear up with comp ogre bow + rune brutal arrows. */
    DV_TRY(QTALK(GRISH, "I've got some information on how to kill the zogres from a distance.",
                 "I found who's responsible for the Zogres being here."));
    DV_TRY(expect(qvar(Q) == 10 && held(O("zogre_tomb_artefact_key")), "Grish did not give ogre gate key"));
    DV_TRY(need("zogre_bow", 1) && need("zogre_brutal_adamant", 150) && need("shark", 16));
    DV_TRY(wear(O("zogre_bow")) && wear(O("zogre_brutal_adamant")));

    /* Return to Jiggig tomb -> unlock stone doors -> descend to Slash Bash lair -> kill Slash Bash -> return artefact. */
    DV_TRY(go(2455, 3048, 0, 1));
    DV_TRY(OPLOC(BARRICADE, 1));
    DV_TRY(go(2485, 3045, 0, 2));
    DV_TRY(LOC_OP(loc_near(STAIRS_DOWN, 2485, 3042, 0), 1));
    DV_TRY(go(2442, 9434, 2, 1));
    DV_TRY(LOC_OP(loc_near(CAVEDOOR_L, 2442, 9433, 2), 1));
    DV_TRY(go(2441, 9427, 2, 1));
    DV_TRY(LOC_OP(loc_near(CAVEDOOR_L, 2441, 9426, 2), 1));
    DV_TRY(LOC_OP(loc_near(STAIRS_DOWN, 2443, 9417, 2), 1));
    DV_TRY(expect(AG->plane == 0, "did not descend into Slash Bash lair"));
    {
        int s = inv_slot(O("sanfew_salve_3_dose"));
        if (s >= 0 && mask()[WMASK_DRINK + 1 + s]) act[WHEAD_DRINK] = 1 + s, tick();
    }
    DV_TRY(OPLOC(STAND, 1));
    DV_TRY(kill_owned(SLASH_BASH));
    DV_TRY(expect(qvar(Q) == 12, "Slash Bash kill did not advance quest"));
    DV_TRY(take(O("zogre_artifacts"), 25));
    DV_TRY(LOC_OP(loc_near(STAIRS_UP, 2443, 9417, 0), 1));
    DV_TRY(LOC_OP(loc_near(CAVEDOOR_L, 2441, 9426, 2), 1));
    DV_TRY(LOC_OP(loc_near(CAVEDOOR_L, 2442, 9433, 2), 1));
    DV_TRY(LOC_OP(loc_near(STAIRS_UP, 2478, 9437, 2), 1));
    DV_TRY(go(2457, 3048, 0, 1));
    DV_TRY(OPLOC(BARRICADE, 1));
    DV_TRY(QTALK(GRISH, "Yeah, I have them here!"));
    return expect(qdone(Q), "Zogre Flesh Eaters not done");
}

static const Goal ACHIEVE_WEST[] = {
    {"quest: Plague City", q_plague_city, 600000, 1, NULL},
    {"quest: Biohazard", q_biohazard, 1500000, 1, NULL},
    {"travel: Underground Pass", goal_underground_pass, 2000000, 1, NULL},
    {"quest: Underground Pass", q_upass, 8000000, 1, NULL},
    {"train: Agility 56", goal_agility_56, 4000000, 1, NULL},
    {"quest: Regicide", q_regicide, 20000000, 1, NULL},
    {"quest: Roving Elves", q_roving_elves, 25000000, 1, NULL},
    {"quest: Tribal Totem", q_tribal_totem, 1500000, 1, NULL},
    {"quest: Sheep Herder", q_sheep_herder, 1500000, 1, NULL},
    {"quest: Observatory Quest", q_observatory, 2000000, 1, NULL},
    {"quest: Big Chompy Bird Hunting", q_big_chompy, 3000000, 1, NULL},
    {"quest: Zogre Flesh Eaters", q_zogre_flesh_eaters, 6000000, 1, NULL},
};
