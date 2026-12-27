/* Achievability goals: the members quests outside the Desert Treasure I chain (Witch's House, Merlin's Crystal, The Grand Tree, Fishing
   Contest, Dwarf Cannon, Tree Gnome Village, Monk's Friend), each from a fresh account through world_drive.h. Steps follow the engine
   playthroughs of test_world_quest.c and the .qst sources; the world items they mark come from get(). */


/** Runs the open dialogue: at each menu the first option of seq, from the cursor on, that is offered (the cursor moves past it). */
static int qconv(const char* const* seq, int n) {
    int cur = 0;
    for (int t = 0; t < 600; t++) {
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node == OSRS_QUEST_NODE_END && AG->modal != WORLD_MODAL_DIALOG) {
            UNTIL(AG->modal == WORLD_MODAL_DIALOG || (AG->delay_state == WORLD_DELAY_NONE && AG->queue_n == 0), 30);
            if (AG->modal != WORLD_MODAL_DIALOG) return 1;
            continue;
        }
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            int pick = -1;
            for (int o = cur; o < n && pick < 0; o++)
                for (int k = 0; k < m->a && pick < 0; k++)
                    if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], seq[o]) && mask()[WMASK_IFACE + WIF_WIN + k]) pick = k, cur = o + 1;
            if (pick < 0) {
                char buf[220] = "";
                for (int k = 0; k < m->a && strlen(buf) < 170; k++)
                    snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), "[%s]", OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text]);
                return dv_fail("dialogue menu without the next option: %s", buf);
            }
            act[WHEAD_IFACE] = WIF_WIN + pick;
        }
        tick();
    }
    return dv_fail("dialogue never closed");
}

#define QSEQ(...) (const char* const[]){"-", ##__VA_ARGS__}, (int)(sizeof((const char* const[]){"-", ##__VA_ARGS__}) / sizeof(const char*))

/** Waits for a dialogue the last click opens, then runs it through seq. */
static int qafter(const char* const* seq, int n) {
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 80);
    return AG->modal == WORLD_MODAL_DIALOG ? qconv(seq, n) : 1;
}

/** op on npc spawn i (travelling to it), or held obj use on it (travelling first) unless OSRS_OBJ_NONE, again from each side, one tile out then two
    (across a counter), while the engine cannot reach it, then its dialogue through seq. */
static int q_npc(uint32_t i, int op, uint16_t use, const char* const* seq, int n) {
    dv_note("op %d on npc %u (spawn %u, shown %u) at %d,%d,%d", op, world_npc_spawn(W, i)->npc, i, world_npc_type(W, i), W->npcs[i].x, W->npcs[i].y,
            W->npcs[i].plane);
    if (use != OSRS_OBJ_NONE || !npc_class(i, op)) DV_TRY(go_npc(i));
    static const int8_t side[8][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}, {0, 2}, {2, 0}, {0, -2}, {-2, 0}};
    for (int s = 0; s < 9; s++) {
        if (use != OSRS_OBJ_NONE && !select_item(use)) return dv_fail("cannot select %s", osrs_obj_gameval_name(use));
        int c = npc_class(i, op);
        for (int k = 0; k < 12 && !c; k++) tick(), c = npc_class(i, op);
        if (!click(c)) return dv_fail("npc %u op %d: class masked or not in view", world_npc_spawn(W, i)->npc, op);
        UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 80);
        if (AG->message != WORLD_MSG_CANT_REACH || s == 8) break;
        const WorldNpc* m = &W->npcs[i];
        uint32_t t = tile_of(m->x + side[s][0], m->y + side[s][1], m->plane);
        if (comp(t)) go(tx(t), ty(t), tp(t), 0);
    }
    if (AG->modal != WORLD_MODAL_DIALOG && op == 1 && use == OSRS_OBJ_NONE)
        return dv_fail("npc %u Talk-to opened no dialogue (message %u)", world_npc_spawn(W, i)->npc, AG->message);
    return qafter(seq, n);
}

#define QTALK(npc, ...) q_npc(spawn_near(npc, AG->p.x, AG->p.y, AG->plane), 1, OSRS_OBJ_NONE, QSEQ(__VA_ARGS__))

/** op on the placement of loc cache id nearest (x, y, plane) (travelling next to it), then its dialogue through seq. */
static int q_loc(uint32_t cache, int x, int y, int plane, int op, const char* const* seq, int n) {
    WorldLoc l = loc_near(cache, x, y, plane);
    int c = loc_class(l, op);
    if (!c) {
        DV_TRY(go(tx(l.tile), ty(l.tile), tp(l.tile), 1));
        for (int k = 0; k < 6 && !(c = loc_class(l, op)); k++) tick();
    }
    if (!click(c)) {
        if (dv_trace) loc_debug("q_loc", l);
        return dv_fail("loc %u op %d at %d,%d,%d: class masked or not in view", cache, op, tx(l.tile), ty(l.tile), tp(l.tile));
    }
    return qafter(seq, n);
}

#define QLOC(cache, x, y, plane, op, ...) q_loc(cache, x, y, plane, op, QSEQ(__VA_ARGS__))

/** Uses obj (fetched first when an errand banked it) on the loc cache id nearest (x, y, plane), then its dialogue through seq. */
static int q_use_loc(uint16_t obj, uint32_t cache, int x, int y, int plane, const char* const* seq, int n) {
    WorldLoc l = loc_near(cache, x, y, plane);
    if (!loc_class(l, 1) && !loc_any_class(l)) DV_TRY(go(tx(l.tile), ty(l.tile), tp(l.tile), 1));
    if (!held(obj)) DV_TRY(get(obj, 1) && go(tx(l.tile), ty(l.tile), tp(l.tile), 1));
    if (!use_on_loc(obj, l)) {
        if (dv_trace) loc_debug("q_use_loc", l);
        return dv_fail("%s on loc %u: Use class masked (slot %d, modal %u, busy %d, selected %u)", osrs_obj_gameval_name(obj), cache, inv_slot(obj), AG->modal,
                       busy(), obs()[WOBS_SEL_AT]);
    }
    return qafter(seq, n);
}

#define QUSE_LOC(obj, cache, x, y, plane, ...) q_use_loc(obj, cache, x, y, plane, QSEQ(__VA_ARGS__))

/** The agent's live owned spawn of npc, WORLD_NONE32 for none. */
static uint32_t owned_spawn(uint16_t npc) {
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k] == (uint8_t)AI && W->owned[k].npc == npc) return W->s->npc_spawn_count + k;
    return WORLD_NONE32;
}

/** Kills the agent's owned spawn of npc (waiting for it to appear). */
static int kill_owned(uint16_t npc) {
    uint32_t i = WORLD_NONE32;
    for (int t = 0; t < 20 && (i = owned_spawn(npc)) == WORLD_NONE32; t++) tick();
    if (i == WORLD_NONE32) return dv_fail("owned npc %u never appeared", npc);
    return fight(i, 3000);
}

/** Drops held obj where the agent stands. */
static int drop_here(uint16_t obj) {
    DV_TRY(drop(obj));
    ticks(2);
    return 1;
}

/** Kills prey named name until obj drops, then takes it. */
static int hunt(const char* name, uint16_t obj) {
    for (int k = 0; k < 20 && !held(obj); k++) {
        rest();
        uint32_t prey = WORLD_NONE32;
        int best_d = 1 << 30;
        for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
            uint16_t def = W->combat.npc[i].def;
            const WorldNpc* n = &W->npcs[i];
            if (def == WORLD_NONE16 || !world_npc_targetable(n) || strcmp(OSRS_NPC_DEF_NAMES[def][0], name) ||
                (osrs_world_area(W->s, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDERNESS))
                continue;
            int d = cheb(n->x, n->y, AG->p.x, AG->p.y) + (n->plane != AG->plane) * 4096;
            if (d < best_d) best_d = d, prey = i;
        }
        if (prey == WORLD_NONE32) return dv_fail("no %s to hunt", name);
        if (!fight(prey, 1500)) continue;
        take(obj, 15);
    }
    return held(obj) ? 1 : dv_fail("no %s from %s", osrs_obj_gameval_name(obj), name);
}

static OSRS_THREAD_LOCAL const char* const* stash_keep;
static OSRS_THREAD_LOCAL int stash_n;

static int stash_kept(uint16_t obj) {
    for (int k = 0; k < stash_n; k++)
        if (!strcmp(osrs_obj_gameval_name(obj), stash_keep[k])) return 1;
    return obj == COINS;
}

/** Banks every held obj but coins and those named in keep. */
static int stash_only(const char* const* keep, int n) {
    stash_keep = keep, stash_n = n;
    DV_TRY(bank_all_but(stash_kept));
    close_modal();
    return 1;
}

#define STASH(...) stash_only(QSEQ(__VA_ARGS__))

/* ---- Jungle Potion ---- */

/** Jungle Potion from Druidic Ritual: Trufitus's five herbs, each searched for at its stage and cleaned, the Rogues Purse in the cave
    under the northern cliffs, its jogres met with 10 trout. */
static int q_jungle_potion(void) {
    if (qdone(OSRS_QUEST_JUNGLEPOTION)) return 1;
    enum { TRUFITUS = 4625, POTHOLE = 2584, HANDHOLDS = 2585 };
    static const uint32_t spot[5] = {2575, 2577, 2579, 2581, 2583};
    static const char* const herb[5][2] = {{"unidentified_snake_weed", "snake_weed"}, {"unidentified_ardrigal", "ardrigal"},
                                           {"unidentified_sito_foil", "sito_foil"}, {"unidentified_volencia_moss", "volencia_moss"},
                                           {"unidentified_rogues_purse", "rogues_purse"}};
    DV_TRY(q_druidic_ritual());
    DV_TRY(earn(200));
    for (int k = 0; k < 4 && !qvar(OSRS_QUEST_JUNGLEPOTION); k++)
        defend() || QTALK(TRUFITUS, "It's a nice village, where is everyone?", "Me? How can I help?", "It sounds like just the challenge for me.");
    DV_TRY(expect(qvar(OSRS_QUEST_JUNGLEPOTION) == 1, "Trufitus never asked for the snake weed"));
    for (int k = 0; k < 5; k++) {
        if (k == 4) DV_TRY(need("trout", 10) && LOC_OP(qloc(POTHOLE), 2, "Yes, I'll enter the cave."));
        DV_TRY(LOC_OP(qloc(spot[k]), 2));
        uint16_t grimy = obj_named(herb[k][0]), clean = obj_named(herb[k][1]);
        DV_TRY(expect(held(grimy), "the search found no herb"));
        for (int t = 0; t < 16 && !held(clean); t++) {
            int c = inv_class(grimy, 1);
            if (c) act[WHEAD_INV] = c;
            tick();
        }
        DV_TRY(expect(held(clean), "the herb was not cleaned"));
        if (k == 4) DV_TRY(LOC_OP(qloc(HANDHOLDS), 1));
        for (int t = 0; t < 4 && qvar(OSRS_QUEST_JUNGLEPOTION) < 2 * k + 3; t++) defend() || QTALK(TRUFITUS, "Of course!");
        DV_TRY(expect(qvar(OSRS_QUEST_JUNGLEPOTION) >= 2 * k + 3, "Trufitus kept asking for the herb"));
    }
    return expect(qdone(OSRS_QUEST_JUNGLEPOTION), "Jungle Potion not done");
}

/* ---- Gertrude's Cat ---- */

/** Gertrude's Cat: Gertrude, the brothers' 100 coins, milk and a doogle sardine for Fluffs up the lumber mill, the kitten from its crate. */
static int q_gertrudes_cat(void) {
    if (qdone(OSRS_QUEST_GERTRUDESCAT)) return 1;
    enum { GERTRUDE = 3500, SHILOP = 3501, FLUFFS = 3497, CRATE = 3499 };
    DV_TRY(earn(300));
    DV_TRY(QTALK(GERTRUDE, "Well, I suppose I could."));
    DV_TRY(QTALK(SHILOP, "What will make you tell me?", "Okay then, I'll pay."));
    DV_TRY(expect(qvar(OSRS_QUEST_GERTRUDESCAT) == 2, "the brothers were not paid"));
    DV_TRY(get(obj_named("bucket_milk"), 1) && get(obj_named("raw_sardine"), 1) && get(obj_named("doogleleaves"), 1));
    DV_TRY(use_held("doogleleaves", "raw_sardine"));
    wait_idle(10);
    DV_TRY(FUSE_NPC("bucket_milk", FLUFFS));
    DV_TRY(FUSE_NPC("seasoned_sardine", FLUFFS));
    DV_TRY(expect(qvar(OSRS_QUEST_GERTRUDESCAT) == 4, "Fluffs was not fed"));
    uint16_t kitten = obj_named("gertrudekittens");
    for (uint32_t i = 0; i < W->s->npc_spawn_count && !held(kitten); i++)
        if (W->s->npc_spawns[i].npc == CRATE) {
            DV_TRY(NPC_OP(i, 1));
            wait_idle(10);
        }
    DV_TRY(expect(held(kitten), "no crate held the kitten"));
    DV_TRY(FUSE_NPC("gertrudekittens", FLUFFS));
    DV_TRY(QTALK(GERTRUDE));
    return expect(qdone(OSRS_QUEST_GERTRUDESCAT), "Gertrude's Cat not done");
}

/* ---- Clock Tower ---- */

/** Walks onto the ground spawn of obj and uses held item on it (the obj's slot class under the selection). */
static int use_on_ground(const char* item, uint16_t obj) {
    uint32_t t = W->s->obj_spawns[ground_spawn(obj)].tile;
    DV_TRY(go(tx(t), ty(t), tp(t), 1));
    if (!select_item(O(item))) return dv_fail("cannot select %s", item);
    DV_TRY(expect(click(obj_take_class(obj)), "use on the ground obj masked"));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 40);
    return converse(OPTS());
}

/** Clock Tower: Brother Kojo, then each cog from the cellar onto its spindle, one at a time: the red by the ogres, the blue past the
    pushed wall, the black cooled with a bucket of water, the white past the rats the trough's poison killed (the north lever opens the
    cage to the trough). */
static int q_clock_tower(void) {
    if (qdone(OSRS_QUEST_CLOCKTOWER)) return 1;
    enum { KOJO = 3606, TROUGH = 40, RAT_GATE = 39, LEVER = 33 };
    static const char* const cog[4] = {"redcog", "bluecog", "blackcog", "whitecog"};
    static const uint32_t spindle[4] = {29, 32, 30, 31};
    DV_TRY(prepare(30, NULL, 0));
    DV_TRY(stash());
    DV_TRY(need("bucket_water", 1) && need("trout", 10));
    DV_TRY(QTALK(KOJO, "OK old monk, what can I do?"));
    for (int k = 0; k < 4; k++) {
        uint16_t c = O(cog[k]);
        if (k == 2) DV_TRY(use_on_ground("bucket_water", c));
        if (k == 3) {
            DV_TRY(get(O("rat_poison"), 1));
            DV_TRY(OPLOC(LEVER, 1));
            DV_TRY(FUSE_LOC("rat_poison", TROUGH));
            DV_TRY(OPLOC(RAT_GATE, 1));
        }
        DV_TRY(get(c, 1));
        if (k == 3) DV_TRY(OPLOC(RAT_GATE, 1));
        DV_TRY(FUSE_LOC(cog[k], spindle[k]));
        DV_TRY(expect(qvar(OSRS_QUEST_CLOCKTOWER) == k + 2, "the cog did not go on its spindle"));
    }
    DV_TRY(QTALK(KOJO));
    return expect(qdone(OSRS_QUEST_CLOCKTOWER), "Clock Tower not done");
}

/* ---- Fight Arena ---- */

/** Fight Arena: Lady Servil, the Khazard armour from the off-duty guard's chest worn into the prison, the Head Guard's Khali brew from
    the barman for his keys, Sammy freed into the arena, the ogre, the jail, the scorpion and Bouncer as the agent's own spawns, then out
    of the arena door past General Khazard to Lady Servil. */
static int q_fight_arena(void) {
    if (qdone(OSRS_QUEST_FIGHTARENA)) return 1;
    retaliate(0);
    enum { LADY = 1203, CHEST = 75, DOOR = 81, HEAD = 1209, BARMAN = 1214, SAMMY = 1204, HENGRAD = 1218, ARENA_DOOR = 82, OGRE = 1225, SCORPION = 1226,
           BOUNCER = 1224 };
    DV_TRY(prepare(60, "shark", 20));
    DV_TRY(stash_but((const char* const[]){"shark", NULL}));
    DV_TRY(need("coins", 5));
    DV_TRY(QTALK(LADY, "Yes."));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 1, "Lady Servil did not start the quest"));
    DV_TRY(go(2613, 3190, 0, 0) && QLOC(CHEST, 2613, 3189, 0, 1));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 2, "no armour from the chest"));
    DV_TRY(wear(O("khazard_helmet")) && wear(O("khazard_platemail")));
    DV_TRY(QLOC(DOOR, 2617, 3171, 0, 1));
    DV_TRY(QTALK(HEAD));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 3, "the Head Guard did not mention Khali brew"));
    DV_TRY(QLOC(DOOR, 2585, 3141, 0, 1));
    DV_TRY(QTALK(BARMAN, "I'd like a Khali brew please."));
    DV_TRY(expect(held(O("khali_brew")), "no Khali brew from the barman"));
    DV_TRY(QLOC(DOOR, 2585, 3141, 0, 1));
    DV_TRY(QTALK(HEAD));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 5, "no keys from the Head Guard"));
    DV_TRY(QTALK(SAMMY));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 6, "Sammy not freed"));
    DV_TRY(kill_owned(OGRE) && qafter(QSEQ()));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 9, "not jailed after the ogre"));
    DV_TRY(QTALK(HENGRAD));
    DV_TRY(kill_owned(SCORPION) && qafter(QSEQ()));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 10, "the scorpion fight did not end"));
    DV_TRY(kill_owned(BOUNCER) && qafter(QSEQ()));
    DV_TRY(expect(qvar(OSRS_QUEST_FIGHTARENA) == 12, "the Bouncer fight did not end"));
    DV_TRY(QLOC(ARENA_DOOR, 2606, 3152, 0, 1, "Yes."));
    DV_TRY(QLOC(DOOR, 2585, 3141, 0, 1));
    DV_TRY(QTALK(LADY));
    return expect(qdone(OSRS_QUEST_FIGHTARENA), "Fight Arena not done");
}

/* ---- Elemental Workshop I ---- */

/** Elemental Workshop I: Mining, Smithing and Crafting 20, the battered book from the Seers' bookcase read and slashed for its key,
    through the odd wall and down the stairs, the crates' bowl, needle and leather, the water controls right then left and the wheel's
    lever, the bellows stitched and the air lever, lava from the trough into the furnace, an elemental rock's earth elemental killed
    for its ore, the ore and four coal smelted, the bar worked at the workbench. */
static int q_elemental_workshop_i(void) {
    if (qdone(OSRS_QUEST_ELEMENTALWORKSHOP1)) return 1;
    enum { BOOKCASE = 26113, ODD_WALL = 26115, STAIRS = 3415, BOX_BOWL = 3394, BOX_NEEDLE = 3395, BOX_LEATHER = 3397, VALVE_RIGHT = 3403,
           VALVE_LEFT = 3404, WATER_LEVER = 3406, BELLOWS = 3407, AIR_LEVER = 3409, FURNACE = 3410, TROUGH = 18519, WORKBENCH = 3402,
           ROCK = 1368, ELEMENTAL = 1367 };
    DV_TRY(train(OSRS_SKILL_MINING, 20));
    DV_TRY(train(OSRS_SKILL_SMITHING, 20));
    DV_TRY(train(OSRS_SKILL_CRAFTING, 20));
    DV_TRY(prepare(30, "lobster", 5));
    DV_TRY(stash_but((const char* const[]){"lobster", NULL}));
    DV_TRY(need("knife", 1) && need("thread", 1) && need("hammer", 1) && need("coal", 4) && need("bronze_pickaxe", 1));
    DV_TRY(go(2715, 3481, 0, 0) && QLOC(BOOKCASE, 2716, 3481, 0, 1));
    DV_TRY(expect(held(O("elemental_workshop_shield_book")), "no battered book from the bookcase"));
    DV_TRY(inv_op(O("elemental_workshop_shield_book"), 1) && qafter(QSEQ("Yes.")));
    DV_TRY(expect(qvar(OSRS_QUEST_ELEMENTALWORKSHOP1) == 1, "reading the book did not start the quest"));
    DV_TRY(use_held("knife", "elemental_workshop_shield_book"));
    DV_TRY(expect(held(O("elemental_workshop_key")), "no key from the book's spine"));
    DV_TRY(QUSE_LOC(O("elemental_workshop_key"), ODD_WALL, 2709, 3495, 0));
    DV_TRY(QLOC(STAIRS, 2710, 3497, 0, 1));
    DV_TRY(expect(AG->p.y > 9000, "the staircase did not lead down"));
    DV_TRY(QLOC(BOX_BOWL, 2717, 9894, 0, 1) && QLOC(BOX_NEEDLE, 2700, 9887, 0, 1) && QLOC(BOX_LEATHER, 2724, 9894, 0, 1));
    DV_TRY(expect(held(O("elemental_workshop_lava_bowl")) && held(O("needle")) && held(O("leather")), "the crates gave no bowl, needle or leather"));
    DV_TRY(QLOC(VALVE_RIGHT, 2726, 9908, 0, 1) && QLOC(VALVE_LEFT, 2713, 9908, 0, 1) && QLOC(WATER_LEVER, 2722, 9906, 0, 1));
    DV_TRY(QLOC(BELLOWS, 2734, 9882, 0, 1) && QLOC(AIR_LEVER, 2734, 9887, 0, 1));
    DV_TRY(QUSE_LOC(O("elemental_workshop_lava_bowl"), TROUGH, 2706, 9876, 0));
    DV_TRY(QUSE_LOC(O("elemental_workshop_lava_bowl_full"), FURNACE, 2725, 9874, 0));
    ticks(6);
    uint32_t rock = spawn_near(ROCK, 2695, 9873, 0);
    DV_TRY(go_npc(rock));
    DV_TRY(click(npc_class(rock, 1)) || dv_fail("the elemental rock's Mine masked"));
    DV_TRY(kill_owned(ELEMENTAL) && take(O("elemental_workshop_ore"), 30));
    DV_TRY(QUSE_LOC(O("elemental_workshop_ore"), FURNACE, 2725, 9874, 0));
    ticks(5);
    DV_TRY(expect(held(O("elemental_workshop_bar")), "no elemental bar from the furnace"));
    DV_TRY(QUSE_LOC(O("elemental_workshop_bar"), WORKBENCH, 2717, 9887, 0));
    ticks(5);
    return expect(qdone(OSRS_QUEST_ELEMENTALWORKSHOP1), "Elemental Workshop I not done");
}

/* ---- Murder Mystery ---- */

/** op on the loc cache id at (x, y, plane), waiting for the dialogue its content opens once the agent has walked round to it. */
static int mm_loc(uint32_t cache, const int* at, int op) {
    DV_TRY(q_loc(cache, at[0], at[1], at[2], op, QSEQ()));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 40);
    return AG->modal == WORLD_MODAL_DIALOG ? qafter(QSEQ()) : 1;
}

/** Flour from the kitchen barrel on held obj, then a fresh flypaper from the sacks lifting its print. */
static int mm_lift(const char* obj, const char* dust) {
    enum { FLOUR = 26122, SACKS = 2663 };
    DV_TRY(go(2733, 3581, 0, 0) && QLOC(FLOUR, 2733, 3582, 0, 2));
    UNTIL(held(O("pot_flour")), 10);
    DV_TRY(expect(held(O("pot_flour")), "no flour from the kitchen barrel"));
    DV_TRY(use_held("pot_flour", obj));
    DV_TRY(go(2731, 3581, 0, 0) && QLOC(SACKS, 2731, 3582, 0, 2, "Yes, it might be useful."));
    DV_TRY(expect(held(O("murderpaper")), "no flypaper from the sacks"));
    return use_held("murderpaper", dust);
}

/** Murder Mystery: the guard's case, the dagger and the pungent pot from the study, the window's thread, the poison salesman in
    Seers', then the murderer the guard's roll picked: why they bought poison, their unpoisoned place, their barrel's silver item, its
    print and the dagger's lifted with flour and flypaper and matched, the conclusive proof to the guard. */
static int q_murder_mystery(void) {
    if (qdone(OSRS_QUEST_MURDERMYSTERY)) return 1;
    enum { GUARD = 4218, SALESMAN = 4227, WINDOW = 26123 };
    static const uint32_t family[6] = {4220, 4221, 4222, 4223, 4224, 4225}, place[6] = {26120, 26121, 2652, 26109, 2654, 2655};
    static const int place_at[6][3] = {{2730, 3572, 0}, {2730, 3559, 0}, {2736, 3573, 0}, {2740, 3574, 1}, {2747, 3563, 0}, {2746, 3573, 0}};
    static const uint32_t barrel[6] = {2656, 2657, 2658, 2659, 2660, 2661};
    static const int barrel_at[6][3] = {{2733, 3575, 0}, {2735, 3579, 0}, {2733, 3580, 1}, {2733, 3577, 1}, {2747, 3581, 1}, {2747, 3577, 1}};
    static const int room_at[6][2] = {{2734, 3575}, {2734, 3579}, {2734, 3580}, {2734, 3577}, {2746, 3581}, {2746, 3577}};
    static const char* const item[6][3] = {{"murdernecklace", "murdernecklacedust", "murderfingerprinta"}, {"murdercup", "murdercupdust", "murderfingerprintb"},
                                           {"murderbottle", "murderbottledust", "murderfingerprintc"}, {"murderbook", "murderbookdust", "murderfingerprintd"},
                                           {"murderneedle", "murderneedledust", "murderfingerprinte"}, {"murderpot", "murderpotdust", "murderfingerprintf"}};
    DV_TRY(stash());
    DV_TRY(need("pot_empty", 1));
    DV_TRY(QTALK(GUARD, "Sure, I'll help."));
    DV_TRY(expect(qvar(OSRS_QUEST_MURDERMYSTERY) == 1, "the guard did not take the agent on"));
    int m = (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_MURDERSUS) - 1;
    DV_TRY(expect(m >= 0 && m < 6, "no murderer rolled"));
    DV_TRY(go(2746, 3577, 0, 0) && take(O("murderweapon"), 10));
    DV_TRY(mm_loc(WINDOW, (const int[]){2748, 3577, 0}, 2));
    DV_TRY(QTALK(SALESMAN, "Who did you sell Poison to at the house?"));
    DV_TRY(QTALK(family[m], "Why'd you buy poison the other day?"));
    DV_TRY(mm_loc(place[m], place_at[m], 2));
    DV_TRY(go(room_at[m][0], room_at[m][1], barrel_at[m][2], 0) && mm_loc(barrel[m], barrel_at[m], 2));
    DV_TRY(expect(held(O(item[m][0])), "no silver item from the murderer's barrel"));
    DV_TRY(mm_lift("murderweapon", "murderweapondust") && mm_lift(item[m][0], item[m][1]));
    DV_TRY(use_held(item[m][2], "murderfingerprint1"));
    DV_TRY(expect(held(O("murderfingerprint")), "the prints did not match"));
    DV_TRY(QTALK(GUARD, "I know who did it!"));
    return expect(qdone(OSRS_QUEST_MURDERMYSTERY), "Murder Mystery not done");
}

/* ---- Sea Slug ---- */

/** Sea Slug: Firemaking 30, Caroline, Holgart's swamp paste (Lumbridge swamp tar and flour, warmed over a fire), the platform's
    Kennith behind his crates, Kent on the island, Bailey's torch lit with the platform's damp sticks dried by broken glass, the ladder
    past the fishermen, the wall kicked open, the crane lowering Kennith, Holgart back to shore, Caroline. */
static int q_sea_slug(void) {
    if (qdone(OSRS_QUEST_SEASLUG)) return 1;
    enum { Q = OSRS_QUEST_SEASLUG, CAROLINE = 5067, HOLGART_LAND = 5071, HOLGART_PLATFORM = 6241, HOLGART_ISLAND = 5069, KENT = 5074,
           BAILEY = 5066, KENNITH = 5065, LADDER = 18324, WALL = 18251, CRANE = 18327 };
    DV_TRY(train(OSRS_SKILL_FIREMAKING, 30));
    DV_TRY(stash());
    DV_TRY(need("pot_flour", 1) && need("swamp_tar", 1));
    DV_TRY(QTALK(CAROLINE, "I suppose so, how do I get there?"));
    DV_TRY(QTALK(HOLGART_LAND));
    DV_TRY(expect(qvar(Q) == 2, "Holgart asked for no swamp paste"));
    DV_TRY(use_held("pot_flour", "swamp_tar"));
    DV_TRY(sk_make_at(sk_facility(SKILL_FACILITY_FIRE, 0), O("rawswamppaste"), O("swamppaste")));
    DV_TRY(expect(held(O("swamppaste")), "the raw swamp paste did not warm into swamp paste"));
    DV_TRY(QTALK(HOLGART_LAND, "Okay, lets do it."));
    DV_TRY(expect(qvar(Q) == 3 && AG->p.x > 2760, "Holgart did not row to the platform"));
    DV_TRY(QLOC(LADDER, 2784, 3286, 0, 1));
    DV_TRY(go(2766, 3286, 1, 0) && QTALK(KENNITH));
    DV_TRY(expect(qvar(Q) == 4, "Kennith not found"));
    DV_TRY(QTALK(HOLGART_PLATFORM));
    DV_TRY(QTALK(KENT));
    DV_TRY(expect(qvar(Q) == 6, "Kent not heard"));
    DV_TRY(QTALK(HOLGART_ISLAND));
    DV_TRY(QTALK(BAILEY));
    DV_TRY(expect(held(O("torch_unlit")), "no torch from Bailey"));
    DV_TRY(go(2784, 3289, 0, 1) && take(O("damp_sticks"), 30) && go(2766, 3277, 0, 1) && take(O("broken_glass"), 30));
    DV_TRY(use_held("broken_glass", "damp_sticks"));
    UNTIL(held(O("dry_sticks")), 5);
    for (int k = 0; k < 40 && !held(O("torch_lit")); k++) {
        DV_TRY(inv_op(O("dry_sticks"), 1));
        ticks(2);
    }
    DV_TRY(expect(held(O("torch_lit")) && qvar(Q) == 7, "the torch never lit"));
    DV_TRY(QLOC(LADDER, 2784, 3286, 0, 1));
    DV_TRY(go(2766, 3286, 1, 0) && QTALK(KENNITH));
    DV_TRY(QLOC(WALL, 2768, 3289, 1, 1));
    ticks(6);
    DV_TRY(QTALK(KENNITH));
    DV_TRY(QLOC(CRANE, 2770, 3287, 1, 1));
    ticks(6);
    DV_TRY(expect(qvar(Q) == 11, "Kennith was not lowered to the boat"));
    DV_TRY(QTALK(HOLGART_PLATFORM));
    DV_TRY(QTALK(CAROLINE));
    return expect(qdone(Q), "Sea Slug not done");
}

/* ---- Scorpion Catcher ---- */

static int q_barcrawl(void);

/** Held cage on the wandering scorpion npc until it becomes cage next, up to five tries. */
static int sc_catch(const char* cage, uint32_t npc, const char* next) {
    for (int k = 0; k < 5 && !held(O(next)); k++) {
        DV_TRY(FUSE_NPC(cage, npc));
        UNTIL(held(O(next)), 20);
    }
    return expect(held(O(next)), "the scorpion was not caught");
}

/** Scorpion Catcher: Alfred Grimhand's Barcrawl and Prayer 31 (also the monastery's upstairs), Thormac's cage at the top of the Sorcerer's Tower, the Seers' seer, the
    Taverley Dungeon scorpion behind its secret wall (the jailer's key into Velrak's cell for his dusty key, the deep dungeon gate), the seer again, the Barbarian
    Outpost's scorpion, Prayer recharged at Lumbridge's altar for the monastery's ladder, the Edgeville monastery's scorpion, Thormac. */
static int q_scorpion_catcher(void) {
    enum { Q = OSRS_QUEST_SCORPIONCATCHER, THORMAC = 5232, SEER = 5231, SCORPION_A = 5228, SCORPION_B = 5229, SCORPION_C = 5230, WALL = 2117,
           JAILER = 300, VELRAK = 4925, CELL_DOOR = 2631 };
    if (qdone(Q)) return 1;
    DV_TRY(prepare(45, "lobster", 0) && train(OSRS_SKILL_PRAYER, 31) && get(O("lobster"), 10));
    DV_TRY(q_barcrawl());
    DV_TRY(QTALK(THORMAC, "What do you need assistance with?", "So how would I go about catching them then?", "Ok, I will do it then"));
    DV_TRY(expect(qvar(Q) == 1 && held(O("scorpioncageempty")), "Thormac gave no cage"));
    DV_TRY(QTALK(SEER, "I need to locate some scorpions."));
    DV_TRY(expect(qvar(Q) == 2, "the seer saw no scorpion"));
    DV_TRY(fight(spawn_near(JAILER, 2933, 9693, 0), 1500) && take(O("jail_key"), 30));
    DV_TRY(QUSE_LOC(O("jail_key"), CELL_DOOR, 2931, 9690, 0) && AG->p.y < 9690);
    DV_TRY(QTALK(VELRAK, "So... do you know anywhere good to explore?", "Yes please!") && expect(held(O("dusty_key")), "no dusty key from Velrak"));
    DV_TRY(QLOC(CELL_DOOR, 2931, 9690, 0, 1) && AG->p.y >= 9690);
    DV_TRY(QLOC(WALL, 2875, 9799, 0, 1));
    DV_TRY(sc_catch("scorpioncageempty", SCORPION_A, "scorpioncagea"));
    DV_TRY(QTALK(SEER));
    DV_TRY(expect(qvar(Q) == 3, "the seer saw the others not"));
    DV_TRY(sc_catch("scorpioncagea", SCORPION_B, "scorpioncageab"));
    if (AG->p.current[OSRS_SKILL_PRAYER] < 31) {
        DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
        UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= 31, 10);
    }
    DV_TRY(sc_catch("scorpioncageab", SCORPION_C, "scorpioncagefull"));
    DV_TRY(QTALK(THORMAC));
    return expect(qdone(Q), "Scorpion Catcher not done");
}

/* ---- Holy Grail ---- */

static int q_merlins_crystal(void);

static int hg_keep_unarmed(uint16_t obj) { return !world_armed_obj(obj); }

/** The magic whistle blown, the agent teleported off its tile. */
static int hg_blow(void) {
    int x = AG->p.x, y = AG->p.y;
    DV_TRY(inv_op(O("magic_whistle"), 1));
    UNTIL(AG->p.x != x || AG->p.y != y, 5);
    return expect(AG->p.x != x || AG->p.y != y, "the whistle did not work");
}

/** Excalibur from the inventory or bank, else bought back from the Lady of the Lake (Merlin's Crystal bound it: 500 coins). */
static int hg_excalibur(void) {
    if (held(O("excalibur")) || banked(O("excalibur"))) return get(O("excalibur"), 1);
    DV_TRY(earn(600));
    return q_npc(spawn_near(3530, 2924, 3405, 0), 1, OSRS_OBJ_NONE, QSEQ("I seek the sword Excalibur.")) && held(O("excalibur"));
}

/** Holy Grail: Merlin's Crystal, Arthur, Merlin in his workshop, Entrana's high priest and the crone (weapons and armour banked for the
    monks), Galahad's napkin, the Draynor Manor whistles, Karamja's realm crossing, the Black Knight Titan beaten with Excalibur, the
    fisherman's bell rung by the castle's maidens, the Fisher King, Arthur's feather, Percival in the Goblin Village sacks given a whistle,
    the restored realm's Grail, Arthur. */
static int q_holy_grail(void) {
    enum { Q = OSRS_QUEST_HOLYGRAIL, ARTHUR = 3531, MERLIN = 4059, PRIEST = 4062, GALAHAD = 4064, TITAN = 4067, FISHERMAN = 4065,
           FISHER_KING = 4066, WORKSHOP = 24, WHISTLEDOOR = 22, SACKS = 23, MONK = 1165 };
    if (qdone(Q)) return 1;
    if (!qdone(OSRS_QUEST_MERLINSCRYSTAL)) DV_TRY(q_merlins_crystal());
    DV_TRY(prepare(60, "shark", 18));
    DV_TRY(QTALK(ARTHUR, "Tell me of this quest.", "I'd enjoy trying that."));
    DV_TRY(expect(qvar(Q) == 2, "Arthur gave no quest"));
    DV_TRY(QLOC(WORKSHOP, 2764, 3503, 1, 1));
    uint32_t merlin = WORLD_NONE32;
    for (int t = 0; t < 10 && (merlin = owned_spawn(MERLIN)) == WORLD_NONE32; t++) tick();
    DV_TRY(q_npc(merlin, 1, OSRS_OBJ_NONE, QSEQ("Thank you for the advice.")));
    DV_TRY(expect(qvar(Q) == 3, "Merlin gave no clue"));
    DV_TRY(bank_all_but(hg_keep_unarmed));
    if (!ge_btn(WOBS_BTN_DEPOSIT_WORN, -1)) return dv_fail("deposit worn masked");
    close_modal();
    DV_TRY(NPC_OP(spawn_near(MONK, 3047, 3235, 0), trigger_op(OSRS_QT_OPNPC, MONK, 1)));
    UNTIL(AG->p.x < 2900, 20);
    DV_TRY(expect(AG->p.x < 2900, "the Entrana ferry did not sail"));
    DV_TRY(QTALK(PRIEST, "Ok, I will go searching."));
    DV_TRY(expect(qvar(Q) == 4, "the crone gave no clue"));
    DV_TRY(QTALK(GALAHAD, "I seek an item from the realm of the Fisher King."));
    DV_TRY(expect(held(O("holy_table_napkin")), "no napkin from Galahad"));
    DV_TRY(hg_excalibur() && gear_up() && wear(O("excalibur")));
    uint16_t hg_keep[] = {O("holy_table_napkin"), 0};
    DV_TRY(bank_except(hg_keep) && get(O("shark"), 22));
    DV_TRY(QLOC(WHISTLEDOOR, 3106, 3361, 2, 1));
    DV_TRY(take(O("magic_whistle"), 30) && take(O("magic_whistle"), 30));
    DV_TRY(go(2741, 3235, 0, 0) && hg_blow());
    DV_TRY(fight(spawn_near(TITAN, 2791, 4722, 0), 3000));
    UNTIL(AG->p.x < 2791, 10);
    DV_TRY(expect(AG->p.x < 2791, "not past the titan"));
    DV_TRY(QTALK(FISHERMAN, "Any idea how to get into the castle?"));
    DV_TRY(go(2762, 4694, 0, 1) && take(O("grail_bell"), 30));
    for (int k = 0; k < 20 && AG->p.y > 4692; k++) {
        DV_TRY(go(2762, 4694, 0, 0) && inv_op(O("grail_bell"), 1));
        UNTIL(AG->p.y <= 4692, 4);
    }
    DV_TRY(expect(AG->p.y <= 4692, "never let into the castle"));
    DV_TRY(QTALK(FISHER_KING, "You don't look too well."));
    DV_TRY(expect(qvar(Q) == 8, "the Fisher King asked nothing"));
    DV_TRY(hg_blow());
    DV_TRY(QTALK(ARTHUR));
    DV_TRY(expect(held(O("magic_golden_feather")), "no feather from Arthur"));
    DV_TRY(QLOC(SACKS, 2962, 3506, 0, 2, "Your father wishes to speak to you."));
    DV_TRY(expect(qvar(Q) == 9, "Percival has no whistle"));
    DV_TRY(go(2741, 3235, 0, 0) && hg_blow());
    DV_TRY(go(2650, 4684, 2, 1) && take(O("holy_grail"), 30));
    DV_TRY(hg_blow());
    DV_TRY(QTALK(ARTHUR));
    return expect(qdone(Q), "Holy Grail not done");
}

/* ---- Hazeel Cult ---- */

enum { HC_CERIL = 11972, HC_CLIVET = 11977, HC_ALOMONE = 11976, HC_RAFT = 2849 };

/** Ceril's quest, Clivet's story, and the side the agent tells Clivet. */
static int hc_choose(const char* side, const char* how) {
    DV_TRY(QTALK(HC_CERIL, "What's wrong?", "Yes."));
    DV_TRY(expect(qvar(OSRS_QUEST_HAZEELCULT) == 2, "Ceril gave no quest"));
    DV_TRY(how ? QTALK(HC_CLIVET, "Alright, I've made my decision.", side, how) : QTALK(HC_CLIVET, "Alright, I've made my decision.", side));
    return expect(qvar(OSRS_QUEST_HAZEELCULT) == 4, "no side chosen");
}

/** The five sewer valves set west to east (wiki Hazeel Cult: the one north of the cave left, the others right), the raft to the hideout. */
static int hc_valves_raft(void) {
    static const struct { uint32_t loc; int x, y; const char* turn; } v[5] = {
        {2844, 2562, 3247, "Turn it to the right."}, {2845, 2572, 3263, "Turn it to the right."}, {2846, 2585, 3245, "Turn it to the left."},
        {2847, 2597, 3263, "Turn it to the right."}, {2848, 2611, 3242, "Turn it to the right."}};
    for (int k = 0; k < 5; k++) DV_TRY(QLOC(v[k].loc, v[k].x, v[k].y, 0, 1, v[k].turn));
    DV_TRY(QLOC(HC_RAFT, 2567, 9679, 0, 1));
    UNTIL(AG->p.x > 2590, 10);
    return expect(AG->p.x > 2590, "the raft did not reach the hideout");
}

/** Hazeel Cult on Ceril's side: Clivet refused, the valves and raft, Alomone killed, his chest's armour back to Ceril, the cupboard's
    poison and amulet. */
static int q_hazeel_cult_ceril(void) {
    enum { Q = OSRS_QUEST_HAZEELCULT, ARMOUR_CHEST = 46713, CUPBOARD = 2850 };
    if (qdone(Q)) return 1;
    DV_TRY(prepare(20, "lobster", 8));
    DV_TRY(hc_choose("I won't help you.", NULL));
    DV_TRY(hc_valves_raft());
    DV_TRY(QTALK(HC_ALOMONE));
    DV_TRY(fight(spawn_near(HC_ALOMONE, 2608, 9671, 0), 1500));
    DV_TRY(expect(qvar(Q) == 6, "Alomone stands"));
    DV_TRY(QLOC(ARMOUR_CHEST, 2611, 9674, 0, 1));
    DV_TRY(expect(held(O("carnillean_armour")), "no armour from the chest"));
    DV_TRY(QLOC(HC_RAFT, 2606, 9693, 0, 1));
    DV_TRY(QTALK(HC_CERIL));
    DV_TRY(expect(qvar(Q) == 7, "Ceril took no armour"));
    DV_TRY(QLOC(CUPBOARD, 2573, 3267, 1, 1));
    return expect(qdone(Q), "Hazeel Cult not done");
}

/** Hazeel Cult on Hazeel's side: Clivet's poison in Claus' soup, Ceril's grief, Clivet's amulet, the valves and raft, Alomone, the
    basement crate's key, the knocked wall and the hidden chest's scroll, Alomone again. */
static int q_hazeel_cult_hazeel(void) {
    enum { Q = OSRS_QUEST_HAZEELCULT, RANGE = 2859, CRATE = 2858, WALL = 46902, CHEST = 46903 };
    if (qdone(Q)) return 1;
    DV_TRY(hc_choose("I'll help you.", "Alright, how do I do it?"));
    DV_TRY(QUSE_LOC(O("poison"), RANGE, 2538, 9699, 0));
    DV_TRY(expect(qvar(Q) == 5, "the soup is not poisoned"));
    DV_TRY(QTALK(HC_CERIL));
    DV_TRY(QTALK(HC_CLIVET));
    DV_TRY(expect(held(O("mark_of_hazeel")), "no amulet from Clivet"));
    DV_TRY(hc_valves_raft());
    DV_TRY(QTALK(HC_ALOMONE));
    DV_TRY(expect(qvar(Q) == 6, "Alomone gave no task"));
    DV_TRY(QLOC(HC_RAFT, 2606, 9693, 0, 1));
    DV_TRY(QLOC(CRATE, 2545, 9696, 0, 1));
    DV_TRY(expect(held(O("carnilleanchestkey")), "no key in the crate"));
    DV_TRY(go(2572, 3270, 1, 0) && QLOC(WALL, 2572, 3270, 1, 1, "Yes."));
    UNTIL(AG->p.y == 3271, 30);
    DV_TRY(expect(AG->p.y == 3271, "the wall did not give"));
    DV_TRY(QLOC(CHEST, 2571, 3269, 2, 1));
    DV_TRY(expect(held(O("hazeel_scroll")), "no scroll in the chest"));
    DV_TRY(QLOC(HC_RAFT, 2567, 9679, 0, 1));
    UNTIL(AG->p.x > 2590, 10);
    DV_TRY(QTALK(HC_ALOMONE));
    return expect(qdone(Q), "Hazeel Cult not done");
}

/* ---- The Hand in the Sand ---- */

/** The Hand in the Sand: Thieving 17 and Crafting 49, Bert's hand soaked by the Guard Captain, the Wizards' Guild bell, Bert's rota, Sandy's
    desk and pocket, the scroll, Zavistic's orb, Betty's bottle, the rose-tinted lens, the serum on her counter and its sand, Sandy
    distracted, the serum in his coffee, the orb's recording, the earth runes and sand, the Entrana sandpit's head. */
static int q_hand_in_the_sand(void) {
    enum { Q = OSRS_QUEST_HANDINTHESAND, BERT = 5382, CAPTAIN = 5383, SANDY = 6405, BETTY = 5905, MAZION = 5386, BELL = 6847, DESK = 10805,
           COFFEE = 10806, COUNTER = 10812, MONK = 1165 };
    if (qdone(Q)) return 1;
    DV_TRY(train(OSRS_SKILL_THIEVING, 17));
    DV_TRY(train(OSRS_SKILL_CRAFTING, 49));
    DV_TRY(STASH());
    DV_TRY(get(O("beer"), 1));
    DV_TRY(QTALK(BERT, "Eww a hand, in the sand! Why haven't you told the authorities?", "Yes."));
    DV_TRY(expect(held(O("handsand_sandyhand")), "no hand from Bert"));
    DV_TRY(QTALK(CAPTAIN));
    DV_TRY(expect(held(O("handsand_beerhand")), "the captain kept the hand dry"));
    DV_TRY(QLOC(BELL, 2598, 3085, 0, 1));
    DV_TRY(QTALK(BERT));
    DV_TRY(expect(held(O("handsand_rota_bert")), "no rota from Bert"));
    DV_TRY(QLOC(DESK, 2788, 3174, 0, 1));
    DV_TRY(q_npc(spawn_near(SANDY, 2788, 3176, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(held(O("handsand_sand")), 10);
    DV_TRY(expect(held(O("handsand_rota_sandy")) && held(O("handsand_sand")), "no rota or sand from Sandy's office"));
    DV_TRY(QTALK(BERT));
    DV_TRY(expect(held(O("handsand_scroll_magic")), "no scroll from Bert"));
    DV_TRY(QLOC(BELL, 2598, 3085, 0, 1));
    DV_TRY(expect(held(O("handsand_orb_storage")), "no orb from Zavistic"));
    DV_TRY(get(O("vial_empty"), 1) && get(O("redberries"), 1) && get(O("white_berries"), 1) && get(O("bullseye_lantern_lens"), 1));
    DV_TRY(QTALK(BETTY));
    DV_TRY(expect(held(O("handsand_bottle_water")), "no bottle from Betty"));
    DV_TRY(use_on_item(O("redberries"), O("handsand_bottle_water")) && use_on_item(O("white_berries"), O("handsand_redberry_juice")) &&
           use_on_item(O("handsand_pink_dye"), O("bullseye_lantern_lens")));
    DV_TRY(expect(held(O("handsand_rose_lens")), "no rose-tinted lens"));
    DV_TRY(QTALK(BETTY));
    DV_TRY(QUSE_LOC(O("handsand_rose_lens"), COUNTER, 3013, 3258, 0));
    DV_TRY(expect(held(O("handsand_truthserum")), "no serum from the counter"));
    DV_TRY(QTALK(BETTY));
    DV_TRY(get(O("earthrune"), 5) && get(O("bucket_sand"), 1));
    DV_TRY(QTALK(SANDY, "There's a herd of huge mutant herring about to drop from the sky!"));
    DV_TRY(QUSE_LOC(O("handsand_truthserum"), COFFEE, 2789, 3176, 0));
    UNTIL(!held(O("handsand_truthserum")), 20);
    DV_TRY(expect(!held(O("handsand_truthserum")), "the serum is not in the coffee"));
    DV_TRY(inv_op(O("handsand_orb_storage"), 1) && qafter(QSEQ()));
    DV_TRY(QTALK(SANDY, "Why is Bert's rota different from the original?", "Why doesn't Bert remember the change in his hours?", "What happened to the wizard?"));
    DV_TRY(expect(held(O("handsand_orb_recording")), "Sandy recorded nothing"));
    DV_TRY(QLOC(BELL, 2598, 3085, 0, 1));
    DV_TRY(QLOC(BELL, 2598, 3085, 0, 1));
    for (int k = 0; k < NUM_GEAR_SLOTS; k++)
        if (world_armed_obj(AG->worn.obj[WORLD_GEAR_WEARPOS[k]])) DV_TRY(remove_worn(WORLD_GEAR_WEARPOS[k]));
    DV_TRY(bank_all_but(hg_keep_unarmed));
    close_modal();
    DV_TRY(NPC_OP(spawn_near(MONK, 3047, 3235, 0), trigger_op(OSRS_QT_OPNPC, MONK, 1)));
    UNTIL(AG->p.x < 2900, 20);
    DV_TRY(QTALK(MAZION));
    DV_TRY(expect(held(O("handsand_wizhead")), "no head from Mazion"));
    DV_TRY(QLOC(BELL, 2598, 3085, 0, 1));
    return expect(qdone(Q), "The Hand in the Sand not done");
}

/* ---- Monk's Friend ---- */

static int q_monks_friend(void) {
    retaliate(0);
    enum { OMAD = 4244, CEDRIC = 4245 };
    DV_TRY(QTALK(OMAD, "Why can't you sleep, what's wrong?", "Can I help at all?"));
    if (qvar(OSRS_QUEST_MONKSFRIEND) != 10) return dv_fail("Omad did not start the quest");
    DV_TRY(prepare(20, "lobster", 3));
    DV_TRY(go(2561, 3222, 0, 1));
    WorldLoc ladder = {0, tile_of(2561, 3222, 0), osrs_world_def_of_cache_id(W->s, 18987), 10 << 2 | 1};
    UNTIL(loc_class(ladder, 1), 5);
    if (!click(loc_class(ladder, 1))) return dv_fail("no ladder in the stone circle");
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(go(2570, 9604, 0, 1));
    DV_TRY(take(obj_named("childs_blanket"), 60));
    DV_TRY(QTALK(OMAD));
    DV_TRY(QTALK(OMAD, "Who's Brother Cedric?", "Where should I look?"));
    if (qvar(OSRS_QUEST_MONKSFRIEND) != 30) return dv_fail("blanket not taken (stage %d)", qvar(OSRS_QUEST_MONKSFRIEND));
    DV_TRY(QTALK(CEDRIC));
    DV_TRY(get(obj_named("jug_water"), 1));
    DV_TRY(QTALK(CEDRIC, "Yes, I'd be happy to!"));
    DV_TRY(get(obj_named("logs"), 1));
    DV_TRY(QTALK(CEDRIC));
    if (qvar(OSRS_QUEST_MONKSFRIEND) != 70) return dv_fail("cart not fixed (stage %d)", qvar(OSRS_QUEST_MONKSFRIEND));
    DV_TRY(QTALK(OMAD));
    return qdone(OSRS_QUEST_MONKSFRIEND) ? 1 : dv_fail("Monk's Friend stage %d", qvar(OSRS_QUEST_MONKSFRIEND));
}

/* ---- Witch's House ---- */

static int q_witchs_house(void) {
    retaliate(0);
    enum { BOY = 3994, MOUSE = 4000, FRONT = 2861, BACK = 2862, SHED = 2863, FOUNTAIN = 2864, GATE = 2865, POT = 2867, CUPBOARD = 2868,
           HOLE = 2870 };
    uint16_t gloves = obj_named("leather_gloves"), cheese = obj_named("cheese"), magnet = obj_named("magnet"), ball = obj_named("ball");
    DV_TRY(STASH());
    DV_TRY(prepare(40, "lobster", 12));
    DV_TRY(get(gloves, 1));
    DV_TRY(get(cheese, 1));
    DV_TRY(QTALK(BOY, "What's the matter?", "Ok, I'll see what I can do."));
    if (qvar(OSRS_QUEST_WITCHSHOUSE) != 1) return dv_fail("the boy did not start the quest");
    DV_TRY(QLOC(POT, 2900, 3474, 0, 1));
    DV_TRY(go(2899, 3473, 0, 0));
    DV_TRY(QLOC(FRONT, 2900, 3473, 0, 1));
    UNTIL(AG->p.x >= 2901, 10);
    if (AG->p.x < 2901) return dv_fail("front door kept the agent out");
    DV_TRY(wear(gloves));
    DV_TRY(QLOC(GATE, 2903, 9873, 0, 1));
    DV_TRY(QLOC(CUPBOARD, 2898, 9874, 0, 1));
    if (!held(magnet)) return dv_fail("no magnet from the cupboard (stage %d)", qvar(OSRS_QUEST_WITCHSHOUSE));
    DV_TRY(QLOC(GATE, 2902, 9874, 0, 1));
    DV_TRY(QUSE_LOC(cheese, HOLE, 2903, 3466, 0));
    uint32_t mouse = WORLD_NONE32;
    for (int t = 0; t < 20 && (mouse = owned_spawn(MOUSE)) == WORLD_NONE32; t++) tick();
    if (mouse == WORLD_NONE32) return dv_fail("no mouse came out");
    DV_TRY(q_npc(mouse, 1, magnet, QSEQ()));
    if (qvar(OSRS_QUEST_WITCHSHOUSE) != 3) return dv_fail("mouse door still locked (stage %d)", qvar(OSRS_QUEST_WITCHSHOUSE));
    DV_TRY(QLOC(BACK, 2902, 3466, 0, 1));
    DV_TRY(QLOC(FOUNTAIN, 2910, 3471, 0, 2));
    DV_TRY(QUSE_LOC(obj_named("witches_shedkey"), SHED, 2934, 3463, 0));
    const uint16_t forms[4] = {3996, 3997, 3998, 3999};
    for (int f = 0; f < 4; f++) DV_TRY(kill_owned(forms[f]));
    if (qvar(OSRS_QUEST_WITCHSHOUSE) != 6) return dv_fail("experiment not defeated (stage %d)", qvar(OSRS_QUEST_WITCHSHOUSE));
    DV_TRY(take(ball, 30));
    DV_TRY(QLOC(SHED, 2934, 3463, 0, 1));
    DV_TRY(QTALK(BOY));
    return qdone(OSRS_QUEST_WITCHSHOUSE) ? 1 : dv_fail("Witch's House stage %d", qvar(OSRS_QUEST_WITCHSHOUSE));
}

/* ---- Merlin's Crystal ---- */

static int q_merlins_crystal(void) {
    retaliate(0);
    enum { ARTHUR = 3531, GAWAIN = 3520, LANCELOT = 3519, MORDRED = 3527, CANDLE_MAKER = 3199, LADY = 3530, THRANTAX = 3518, ALTAR = 61,
           CRYSTAL = 62, CRATE = 63, BEEHIVE = 68, JEWELLERS_DOOR = 59 };
    uint16_t bucket = obj_named("bucket_empty"), repellent = obj_named("insect_repellent"), bones = obj_named("bat_bones");
    DV_TRY(STASH("bucket_empty", "tinderbox", "bread"));
    DV_TRY(prepare(45, "lobster", 14));
    DV_TRY(get(bucket, 1));
    DV_TRY(get(repellent, 1));
    DV_TRY(get(obj_named("bread"), 1));
    DV_TRY(get(obj_named("tinderbox"), 1));
    DV_TRY(QTALK(ARTHUR, "I want to become a Knight of the Round Table!"));
    DV_TRY(QTALK(GAWAIN, "Do you know how Merlin got trapped?", "Thank you for the information."));
    DV_TRY(QTALK(LANCELOT, "Any ideas on how to get into Morgan Le Faye's stronghold?"));
    if (qvar(OSRS_QUEST_MERLINSCRYSTAL) != 3) return dv_fail("Lancelot did not point to the crate (stage %d)", qvar(OSRS_QUEST_MERLINSCRYSTAL));
    DV_TRY(QLOC(CRATE, 2801, 3442, 0, 2, "Yes.", "Yes."));
    UNTIL(cheb(AG->p.x, AG->p.y, 2778, 3401) <= 2, 30);
    if (cheb(AG->p.x, AG->p.y, 2778, 3401) > 2) return dv_fail("the crate did not reach Keep Le Faye");
    uint32_t mordred = spawn_near(MORDRED, AG->p.x, AG->p.y, AG->plane);
    for (int k = 0; k < 8 && AG->modal != WORLD_MODAL_DIALOG && qvar(OSRS_QUEST_MERLINSCRYSTAL) == 3; k++) {
        rest();
        fight(mordred, 3000);
        UNTIL(AG->modal == WORLD_MODAL_DIALOG, 6);
    }
    DV_TRY(qafter(QSEQ("Tell me how to untrap Merlin and I might.", "OK I will go do all that.")));
    if (qvar(OSRS_QUEST_MERLINSCRYSTAL) != 4) return dv_fail("Morgan Le Faye not heard (stage %d)", qvar(OSRS_QUEST_MERLINSCRYSTAL));
    for (int k = 0; k < 6 && AG->p.x < 2790; k++) {
        uint32_t aggr = AG->c.aggr_npc;
        if (AG->c.pvn_last && AG->c.pvn_last + OSRS_PJ_TICKS_NPC > W->tick && aggr < W->s->npc_spawn_count + WORLD_OWNED_NPCS &&
            world_npc_targetable(&W->npcs[aggr]))
            fight(aggr, 1500);
        DV_TRY(QLOC(64, 2778, 3401, 0, trigger_op(OSRS_QT_OPLOC, 64, 0), "Yes.", "Yes."));
        UNTIL(AG->p.x > 2790, 30);
    }
    DV_TRY(QLOC(ALTAR, 2780, 3515, 0, 2));
    DV_TRY(QTALK(CANDLE_MAKER, "Have you got any black candles?"));
    DV_TRY(QUSE_LOC(repellent, BEEHIVE, 2763, 3443, 0));
    DV_TRY(QLOC(BEEHIVE, 2763, 3443, 0, 1));
    if (!held(obj_named("bucket_wax"))) return dv_fail("no bucket of wax");
    DV_TRY(QTALK(CANDLE_MAKER));
    if (!use_on_item(obj_named("tinderbox"), obj_named("unlit_black_candle"))) return dv_fail("tinderbox on the black candle masked");
    if (!held(obj_named("lit_black_candle"))) return dv_fail("black candle not lit");
    DV_TRY(QTALK(LADY, "I seek the sword Excalibur."));
    DV_TRY(go(3016, 3246, 0, 0));
    DV_TRY(QLOC(JEWELLERS_DOOR, 3016, 3246, 0, 1, "Yes certainly."));
    UNTIL(held(obj_named("excalibur")), 40);
    if (!held(obj_named("excalibur"))) return dv_fail("no Excalibur");
    DV_TRY(hunt("Bat", bones) || hunt("Giant bat", bones));
    DV_TRY(go(2780, 3515, 0, 0));
    DV_TRY(drop_here(bones));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 20);
    DV_TRY(qconv(QSEQ("Snarthon Candtrick Termanto")));
    if (qvar(OSRS_QUEST_MERLINSCRYSTAL) != 5) return dv_fail("Thrantax not bound (stage %d)", qvar(OSRS_QUEST_MERLINSCRYSTAL));
    DV_TRY(QUSE_LOC(obj_named("excalibur"), CRYSTAL, 2767, 3493, 2));
    DV_TRY(QTALK(ARTHUR));
    return qdone(OSRS_QUEST_MERLINSCRYSTAL) ? 1 : dv_fail("Merlin's Crystal stage %d", qvar(OSRS_QUEST_MERLINSCRYSTAL));
}

/* ---- Fishing Contest ---- */

static int q_fishing_contest(void) {
    retaliate(0);
    enum { AUSTRI = 4077, BONZO = 4069, SPOT = 4080, GATE = 47, PIPE = 41, VINE = 2013 };
    DV_TRY(prepare(20, "lobster", 0));
    DV_TRY(train(OSRS_SKILL_FISHING, 10));
    DV_TRY(STASH());
    DV_TRY(QTALK(AUSTRI, "I was just wondering what was down those stairs?", "Why not?", "If you were my friend I wouldn't mind.", "Well, let's be friends!",
                 "And how am I meant to do that?", "Fortunately I'm alright at fishing!"));
    if (qvar(OSRS_QUEST_FISHINGCONTEST) != 1) return dv_fail("Austri did not start the quest");
    DV_TRY(get(obj_named("garlic"), 1));
    DV_TRY(get(obj_named("spade"), 1));
    DV_TRY(get(obj_named("fishing_rod"), 1));
    DV_TRY(earn(5));
    DV_TRY(go(2643, 3442, 0, 0));
    DV_TRY(QLOC(GATE, 2642, 3441, 0, 1));
    UNTIL(AG->p.x <= 2642, 10);
    if (AG->p.x > 2642) return dv_fail("Hemenster gate kept the agent out");
    DV_TRY(QUSE_LOC(obj_named("garlic"), PIPE, 2637, 3446, 0));
    UNTIL(!held(obj_named("garlic")), 10);
    if (held(obj_named("garlic"))) return dv_fail("the garlic is not in the pipe (message %u)", AG->message);
    DV_TRY(QTALK(BONZO, "I'll enter the competition please."));
    if (qvar(OSRS_QUEST_FISHINGCONTEST) != 3) return dv_fail("not in the competition (stage %d, coins %u)", qvar(OSRS_QUEST_FISHINGCONTEST), coins());
    for (int k = 0; k < 3; k++) DV_TRY(QLOC(VINE, 2633, 3491, 0, 1));
    if (held(obj_named("red_vine_worm")) < 3) return dv_fail("%u red vine worms", held(obj_named("red_vine_worm")));
    uint32_t spot = spawn_near(SPOT, 2637, 3444, 0);
    DV_TRY(go(2639, 3444, 0, 1));
    for (int k = 0; k < 40 && qvar(OSRS_QUEST_FISHINGCONTEST) == 3; k++) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
        else if (!busy() && npc_class(spot, 1)) click(npc_class(spot, 1));
        else tick();
    }
    if (qvar(OSRS_QUEST_FISHINGCONTEST) != 4) return dv_fail("contest not won (stage %d)", qvar(OSRS_QUEST_FISHINGCONTEST));
    DV_TRY(QTALK(AUSTRI));
    return qdone(OSRS_QUEST_FISHINGCONTEST) ? 1 : dv_fail("Fishing Contest stage %d", qvar(OSRS_QUEST_FISHINGCONTEST));
}

/* ---- Tree Gnome Village ---- */

static int q_tree_gnome_village(void) {
    retaliate(0);
    enum { BOLREN = 4963, MONTAI = 4964, WARLORD = 4971, WARLORD_FIGHT = 7622, TRACKER_1 = 4975, BALLISTA = 2181, CHEST = 2183, WALL = 2185 };
    DV_TRY(QTALK(BOLREN, "Can I help at all?", "I would be glad to help."));
    if (qvar(OSRS_QUEST_TREEGNOMEVILLAGE) != 1) return dv_fail("Bolren did not start the quest");
    DV_TRY(QTALK(MONTAI, "Ok, I'll gather some wood."));
    for (int k = 0; k < 4 && qvar(OSRS_QUEST_TREEGNOMEVILLAGE) < 3; k++) {
        DV_TRY(get(obj_named("logs"), 6));
        DV_TRY(QTALK(MONTAI));
    }
    DV_TRY(QTALK(MONTAI, "I'll try my best."));
    if (qvar(OSRS_QUEST_TREEGNOMEVILLAGE) != 4) return dv_fail("Montai stage %d", qvar(OSRS_QUEST_TREEGNOMEVILLAGE));
    for (int k = 0; k < 3; k++) DV_TRY(QTALK(TRACKER_1 + k));
    DV_TRY(QLOC(BALLISTA, 2509, 3211, 0, 2, "0004", "0003", "0005"));
    if (qvar(OSRS_QUEST_TREEGNOMEVILLAGE) != 5) return dv_fail("ballista missed (stage %d)", qvar(OSRS_QUEST_TREEGNOMEVILLAGE));
    DV_TRY(go(2509, 3252, 0, 0));
    DV_TRY(QLOC(WALL, 2509, 3253, 0, 1));
    UNTIL(AG->p.y >= 3255, 10);
    DV_TRY(QLOC(CHEST, 2506, 3259, 1, 1));
    if (qvar(OSRS_QUEST_TREEGNOMEVILLAGE) != 6) return dv_fail("no orb from the chest (stage %d)", qvar(OSRS_QUEST_TREEGNOMEVILLAGE));
    DV_TRY(QTALK(BOLREN, "I will find the warlord and bring back the orbs."));
    DV_TRY(STASH());
    DV_TRY(prepare(55, "lobster", 18));
    DV_TRY(QTALK(WARLORD));
    DV_TRY(kill_owned(WARLORD_FIGHT));
    if (qvar(OSRS_QUEST_TREEGNOMEVILLAGE) != 8) return dv_fail("warlord not defeated (stage %d)", qvar(OSRS_QUEST_TREEGNOMEVILLAGE));
    DV_TRY(QTALK(BOLREN));
    return qdone(OSRS_QUEST_TREEGNOMEVILLAGE) ? 1 : dv_fail("Tree Gnome Village stage %d", qvar(OSRS_QUEST_TREEGNOMEVILLAGE));
}

/* ---- The Grand Tree ---- */

static int q_grand_tree(void) {
    DV_TRY(train(OSRS_SKILL_AGILITY, 25));
    retaliate(0);
    enum { HAZELMERE = 1422, NARNODE = 1423, GLOUGH = 1424, CHARLIE = 1428, FOREMAN = 1429, BLACK_DEMON = 1432, PILOT = 6091, ANITA = 7180,
           CUPBOARD = 2434, CHEST = 2436, SHIPYARD_GATE = 2438, TRAPDOOR = 2444 };
    DV_TRY(QTALK(NARNODE, "You seem worried, what's up?", "I'd be happy to help!"));
    if (qvar(OSRS_QUEST_GRANDTREE) != 10) return dv_fail("Narnode did not start the quest");
    DV_TRY(QTALK(HAZELMERE));
    if (qvar(OSRS_QUEST_GRANDTREE) != 20) return dv_fail("Hazelmere stage %d", qvar(OSRS_QUEST_GRANDTREE));
    DV_TRY(QTALK(NARNODE, "I think so!", "None of the above.", "None of the above.", "A man came to me with the King's seal.", "I gave the man Daconia rocks.",
                 "And Daconia rocks will kill the tree!"));
    if (qvar(OSRS_QUEST_GRANDTREE) != 30) return dv_fail("message not relayed (stage %d)", qvar(OSRS_QUEST_GRANDTREE));
    DV_TRY(QTALK(GLOUGH));
    DV_TRY(QTALK(NARNODE));
    DV_TRY(QTALK(CHARLIE));
    if (qvar(OSRS_QUEST_GRANDTREE) != 60) return dv_fail("prisoner not heard (stage %d)", qvar(OSRS_QUEST_GRANDTREE));
    DV_TRY(QLOC(CUPBOARD, 2476, 3463, 1, 1));
    DV_TRY(QTALK(GLOUGH));
    if (qvar(OSRS_QUEST_GRANDTREE) != 80) return dv_fail("Glough not accused (stage %d)", qvar(OSRS_QUEST_GRANDTREE));
    DV_TRY(STASH());
    DV_TRY(prepare(45, "lobster", 10));
    DV_TRY(q_npc(spawn_near(PILOT, 2464, 3501, 3), 3, OSRS_OBJ_NONE, QSEQ("Take me to Karamja please!")));
    UNTIL(AG->p.x > 2900, 30);
    if (AG->p.x < 2900) return dv_fail("the glider did not fly to Karamja");
    DV_TRY(go(2944, 3041, 0, 0));
    DV_TRY(QLOC(SHIPYARD_GATE, 2945, 3041, 0, 1, "Glough sent me.", "Ka.", "Lu.", "Min."));
    DV_TRY(QTALK(FOREMAN, "Sadly his wife is no longer with us!", "He loves worm holes.", "Anita."));
    if (qvar(OSRS_QUEST_GRANDTREE) != 90) return dv_fail("no lumber order (stage %d)", qvar(OSRS_QUEST_GRANDTREE));
    DV_TRY(earn(30));
    uint32_t customs = WORLD_NONE32;
    int travel = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && customs == WORLD_NONE32; i++) {
        if (cheb(W->npcs[i].x, W->npcs[i].y, 2954, 3147) > 8) continue;
        const OsrsQuestMulti* m = world_quest_multi(OSRS_QUEST_MULTI_NPC, W->s->npc_spawns[i].npc);
        for (int j = -1; j < (m ? m->count : 0) && !travel; j++)
            travel = trigger_op(OSRS_QT_OPNPC, j < 0 ? W->s->npc_spawns[i].npc : OSRS_QUEST_MULTI_TYPES[m->first + j], 1);
        if (travel) customs = i;
    }
    if (customs == WORLD_NONE32) return dv_fail("no ship at Musa Point (no npc there with a quest travel op)");
    DV_TRY(q_npc(customs, travel, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x > 3000, 20);
    if (AG->p.x < 3000) return dv_fail("the Musa Point ship did not sail");
    DV_TRY(QTALK(CHARLIE));
    DV_TRY(QTALK(ANITA));
    if (qvar(OSRS_QUEST_GRANDTREE) != 100) return dv_fail("no key from Anita (stage %d)", qvar(OSRS_QUEST_GRANDTREE));
    DV_TRY(QUSE_LOC(obj_named("grandtree_gloughskey"), CHEST, 2482, 3462, 1));
    DV_TRY(QTALK(NARNODE));
    if (qvar(OSRS_QUEST_GRANDTREE) != 120) return dv_fail("plans not shown (stage %d)", qvar(OSRS_QUEST_GRANDTREE));
    const char* twig[4] = {"grandtree_twigt", "grandtree_twigu", "grandtree_twigz", "grandtree_twigo"};
    for (int k = 0; k < 4; k++) {
        DV_TRY(go(2485 + k, 3466, 2, 0));
        DV_TRY(drop_here(obj_named(twig[k])));
    }
    if (qvar(OSRS_QUEST_GRANDTREE) != 130) return dv_fail("trapdoor still locked (stage %d)", qvar(OSRS_QUEST_GRANDTREE));
    DV_TRY(STASH());
    DV_TRY(prepare(70, "shark", 22));
    DV_TRY(QLOC(TRAPDOOR, 2487, 3464, 2, 1));
    DV_TRY(kill_owned(BLACK_DEMON));
    DV_TRY(QTALK(NARNODE));
    static const uint32_t root[15][3] = {{1985, 2456, 9886}, {1986, 2457, 9881}, {1986, 2455, 9874}, {1985, 2443, 9878}, {1986, 2439, 9881},
                                         {1986, 2444, 9893}, {1985, 2452, 9893}, {1986, 2465, 9891}, {1986, 2468, 9890}, {1985, 2467, 9896},
                                         {1985, 2473, 9897}, {1986, 2481, 9904}, {1985, 2485, 9885}, {1985, 2490, 9889}, {1986, 2467, 9872}};
    uint16_t rock = obj_named("grandtree_daconiarock");
    for (int k = 0; k < 15 && !held(rock); k++) {
        DV_TRY(QLOC(root[k][0], (int)root[k][1], (int)root[k][2], 0, 1));
        ticks(10);
    }
    if (!held(rock)) return dv_fail("no Daconia rock in the roots");
    DV_TRY(QTALK(NARNODE));
    return qdone(OSRS_QUEST_GRANDTREE) ? 1 : dv_fail("The Grand Tree stage %d", qvar(OSRS_QUEST_GRANDTREE));
}

/* ---- Dwarf Cannon ---- */

static int q_dwarf_cannon(void) {
    retaliate(0);
    enum { LAWGOF = 5191, NULODION = 1400, CAVE = 2, CRATE = 1, CANNON = 15597, RAILING_1 = 15590 };
    uint16_t railing = obj_named("mcannonrailing1_obj");
    DV_TRY(QTALK(LAWGOF, "Yeah, I'd love to help."));
    if (qvar(OSRS_QUEST_DWARFCANNON) != 1) return dv_fail("Lawgof did not start the quest");
    for (int r = 0; r < 6; r++) {
        uint32_t before = held(railing);
        for (int t = 0; t < 80 && held(railing) == before; t++) {
            rest();
            WorldLoc l = loc_near(RAILING_1 + (uint32_t)r, 2560, 3460, 0);
            DV_TRY(QLOC(RAILING_1 + (uint32_t)r, tx(l.tile), ty(l.tile), 0, 1, "Try to replace the railing."));
        }
        if (held(railing) == before) return dv_fail("railing %d never replaced", r);
    }
    DV_TRY(QTALK(LAWGOF));
    if (qvar(OSRS_QUEST_DWARFCANNON) != 2) return dv_fail("railings not reported (stage %d)", qvar(OSRS_QUEST_DWARFCANNON));
    DV_TRY(go(2567, 3444, 2, 2));
    DV_TRY(take(obj_named("mcannonremains"), 30));
    DV_TRY(QTALK(LAWGOF));
    DV_TRY(QLOC(CAVE, 2624, 3393, 0, 1));
    DV_TRY(QLOC(CRATE, 2620, 9797, 0, 1));
    if (qvar(OSRS_QUEST_DWARFCANNON) != 5) return dv_fail("Lollk not freed (stage %d)", qvar(OSRS_QUEST_DWARFCANNON));
    DV_TRY(QTALK(LAWGOF, "Ok, I'll see what I can do."));
    DV_TRY(QLOC(CANNON, 2563, 3462, 0, 1));
    const char* part[4] = {"Pipe", "Barrel", "Axle", "Shaft"};
    for (int k = 0; k < 4; k++) {
        uint32_t xp0 = AG->p.xp_tenths[OSRS_SKILL_CRAFTING];
        for (int t = 0; t < 80 && AG->p.xp_tenths[OSRS_SKILL_CRAFTING] == xp0; t++) {
            rest();
            DV_TRY(q_loc(CANNON, 2563, 3462, 0, 1, (const char* const[]){part[k]}, 1));
        }
        if (AG->p.xp_tenths[OSRS_SKILL_CRAFTING] == xp0) return dv_fail("cannon %s never fixed", part[k]);
    }
    DV_TRY(QLOC(CANNON, 2563, 3462, 0, 1));
    if (qvar(OSRS_QUEST_DWARFCANNON) != 8) return dv_fail("cannon not repaired (stage %d)", qvar(OSRS_QUEST_DWARFCANNON));
    DV_TRY(QTALK(LAWGOF, "Ok then, just for you!"));
    DV_TRY(QTALK(NULODION));
    DV_TRY(QTALK(LAWGOF));
    return qdone(OSRS_QUEST_DWARFCANNON) ? 1 : dv_fail("Dwarf Cannon stage %d", qvar(OSRS_QUEST_DWARFCANNON));
}

/* ---- Lost City ---- */

static int stash_lost_city(uint16_t obj) {
    const char* n = osrs_obj_gameval_name(obj);
    return obj == COINS || !strcmp(n, "knife") || !strcmp(n, "lobster");
}

/** Crafting 31 and Woodcutting 36 trained, Shamus found, the tree spirit beaten unarmed on Entrana (weapons and armour banked: the monks
    search for them), the axe for the Dramen tree from the Entrana Dungeon zombies (wiki Lost City), the staff carved, worn, through the
    Lumbridge swamp shed. */
static int q_lost_city(void) {
    retaliate(0);
    enum { WARRIOR = 1158, SHAMUS = 1162, SPIRIT = 1163, LEP_TREE = 2409, DRAMEN = 1292, SHED = 2406, MONK = 1165, LADDER = 2408 };
    DV_TRY(train(OSRS_SKILL_CRAFTING, 31));
    DV_TRY(train(OSRS_SKILL_WOODCUTTING, 36));
    DV_TRY(prepare(65, "lobster", 0));
    DV_TRY(QTALK(WARRIOR, "What are you camped here for?", "What makes you think it's out here?", "If it's hidden how are you planning to find it?",
                 "Looks like you don't know either."));
    if (qvar(OSRS_QUEST_LOSTCITY) != 1) return dv_fail("the warrior did not start the quest");
    DV_TRY(get(obj_named("bronze_axe"), 1));
    DV_TRY(QLOC(LEP_TREE, 3139, 3211, 0, 1));
    uint32_t shamus = WORLD_NONE32;
    for (int t = 0; t < 20 && (shamus = owned_spawn(SHAMUS)) == WORLD_NONE32; t++) tick();
    if (shamus == WORLD_NONE32) return dv_fail("Shamus never appeared");
    DV_TRY(q_npc(shamus, 1, OSRS_OBJ_NONE, QSEQ("How does it fit in a shed then?")));
    if (qvar(OSRS_QUEST_LOSTCITY) != 2) return dv_fail("Shamus told nothing (stage %d)", qvar(OSRS_QUEST_LOSTCITY));
    DV_TRY(get(obj_named("lobster"), 18));
    DV_TRY(get(obj_named("knife"), 1));
    DV_TRY(bank_all_but(stash_lost_city));
    if (!ge_btn(WOBS_BTN_DEPOSIT_WORN, -1)) return dv_fail("deposit worn masked");
    close_modal();
    DV_TRY(NPC_OP(spawn_near(MONK, 3047, 3235, 0), trigger_op(OSRS_QT_OPNPC, MONK, 1)));
    UNTIL(AG->p.x < 2900, 20);
    if (AG->p.x > 2900) return dv_fail("the Entrana ferry did not sail");
    DV_TRY(QLOC(LADDER, 2820, 3374, 0, 1, "Well that is a risk I will have to take."));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(hunt("Zombie", obj_named("bronze_axe")));
    DV_TRY(QLOC(DRAMEN, 2860, 9737, 0, 1));
    DV_TRY(kill_owned(SPIRIT));
    if (qvar(OSRS_QUEST_LOSTCITY) != 3) return dv_fail("the tree spirit stands (stage %d)", qvar(OSRS_QUEST_LOSTCITY));
    DV_TRY(QLOC(DRAMEN, 2860, 9737, 0, 1));
    if (!use_on_item(obj_named("knife"), obj_named("dramen_branch"))) return dv_fail("knife on the dramen branch masked");
    UNTIL(held(obj_named("dramen_staff")), 10);
    DV_TRY(wear(obj_named("dramen_staff")));
    wait_idle(30);
    int home = spell_class(SKILL_SPELL_HOME);
    if (!home || !mask()[WMASK_SPELL + home]) return dv_fail("Home Teleport masked in the Entrana Dungeon");
    act[WHEAD_SPELL] = home;
    tick();
    UNTIL(AG->p.y < 9000, 40);
    DV_TRY(QLOC(SHED, 3202, 3169, 0, 1));
    return qdone(OSRS_QUEST_LOSTCITY) ? 1 : dv_fail("Lost City stage %d", qvar(OSRS_QUEST_LOSTCITY));
}

/* ---- Warriors' Guild ---- */

/** The front door refuses a fresh account, then lets it in at 65 Attack and 65 Strength (combined 130, wiki Warriors' Guild). */
static int goal_warriors_guild(void) {
    enum { DOOR = 24318 };
    DV_TRY(go(2878, 3546, 0, 0));
    DV_TRY(QLOC(DOOR, 2877, 3546, 0, 1));
    ticks(3);
    if (AG->p.x <= 2876) return dv_fail("the Warriors' Guild let a fresh account in");
    for (int step = 5; step <= 65; step += 5) {
        DV_TRY(train(OSRS_SKILL_ATTACK, step));
        DV_TRY(train(OSRS_SKILL_STRENGTH, step));
        DV_TRY(gear_up());
    }
    DV_TRY(go(2878, 3546, 0, 0));
    DV_TRY(QLOC(DOOR, 2877, 3546, 0, 1));
    UNTIL(AG->p.x <= 2876, 10);
    return AG->p.x <= 2876 ? 1 : dv_fail("the Warriors' Guild refused %d Attack and %d Strength", AG->p.base[OSRS_SKILL_ATTACK], AG->p.base[OSRS_SKILL_STRENGTH]);
}

enum { BC_GUARD = 7285, BC_CARD = 455 };

/** Alfred Grimhand's Barcrawl from fresh: the outpost guard's card, the card used on each bar's bartender from Varrock round to Seers' (fetched
    back when an errand banked it, each bar charging for its drink), then the guard again. */
static int q_barcrawl(void) {
    static const int bars[10][4] = {{1312, 3226, 3399, 0}, {1310, 3279, 3488, 0}, {1315, 2955, 3370, 0}, {1313, 3045, 3257, 0}, {13655, 2925, 3144, 0},
                                    {1314, 2796, 3157, 0}, {1319, 2573, 3323, 0}, {1320, 2551, 3082, 0}, {6531, 2482, 3490, 1}, {1318, 2691, 3494, 0}};
    DV_TRY(QTALK(BC_GUARD, "I want to come through this gate.", "Looks can be deceiving, I am in fact a barbarian."));
    if (qvar(OSRS_QUEST_MINIQUEST_BARCRAWL) != 1) return dv_fail("the guard gave no barcrawl card");
    for (int b = 0; b < 10; b++) {
        if (!held(BC_CARD)) DV_TRY(get(BC_CARD, 1));
        DV_TRY(earn(150));
        uint32_t c0 = coins();
        DV_TRY(q_npc(spawn_near((uint32_t)bars[b][0], bars[b][1], bars[b][2], bars[b][3]), 1, BC_CARD, QSEQ()));
        if (coins() >= c0) return dv_fail("bar %d (npc %d) served no barcrawl drink", b, bars[b][0]);
    }
    if (!held(BC_CARD)) DV_TRY(get(BC_CARD, 1));
    DV_TRY(QTALK(BC_GUARD));
    return qdone(OSRS_QUEST_MINIQUEST_BARCRAWL) ? 1 : dv_fail("the guard kept the gate shut (stage %d)", qvar(OSRS_QUEST_MINIQUEST_BARCRAWL));
}

/** The Barbarian Outpost Agility Course from fresh: the Barcrawl opens the outpost gate, Agility 35, then one paid lap. */
static int goal_barbarian_lap(void) {
    DV_TRY(q_barcrawl());
    DV_TRY(train(OSRS_SKILL_AGILITY, 35));
    return sk_lap_paid(sk_course_at(35));
}

/* ---- Tai Bwo Wannai Trio ---- */

static int tb_karambwanji_20(void) { return held(O("tbwt_raw_karambwanji")) >= 20 || sk_full(); }
static int tb_shrimp(uint16_t o) { return o == O("raw_shrimp"); }

/** Tai Bwo Wannai Trio's Lubufu: Jungle Potion, Timfraku's start, Lubufu talked into wanting help, 20 karambwanji netted at the Holy Lake
    and handed over (the shrimp caught with them dropped), three questions to the apprentice offer, the karambwan vessel. */
static int q_tbwt_lubufu(void) {
    enum { Q = OSRS_QUEST_TAIBWOWANNAITRIO, TIMFRAKU = 4698, LUBUFU = 4707 };
    DV_TRY(q_jungle_potion());
    DV_TRY(QTALK(TIMFRAKU, "I am a roving adventurer.", "Trufitus sent me.", "So far??", "Yes"));
    DV_TRY(expect(qvar(Q) == 3, "Timfraku gave no quest"));
    DV_TRY(QTALK(LUBUFU, "Who are you?"));
    DV_TRY(QTALK(LUBUFU, "Talk about him...", "What do you do?", "What do you use for bait?", "Leave..."));
    DV_TRY(QTALK(LUBUFU, "Talk about him...", "What do you do?", "I could help collect the bait.", "You sound like you could do with the help."));
    DV_TRY(train(OSRS_SKILL_FISHING, 5));
    while (held(O("tbwt_raw_karambwanji")) < 20) {
        drop_all(tb_shrimp);
        if (sk_full() && held(O("trout"))) drop(O("trout"));
        if (sk_full()) return dv_fail("no room to net karambwanji");
        DV_TRY(sk_fish(O("tbwt_raw_karambwanji"), tb_karambwanji_20, 1));
    }
    drop_all(tb_shrimp);
    DV_TRY(QTALK(LUBUFU));
    DV_TRY(QTALK(LUBUFU, "What is a Karambwan?") && QTALK(LUBUFU, "What does Karambwan taste like?"));
    DV_TRY(QTALK(LUBUFU, "What do you use to catch Karambwan?", "Yes!"));
    return expect(held(O("tbwt_karambwan_vessel")), "no karambwan vessel from Lubufu");
}

static int tb_karambwanji_1(void) { return held(O("tbwt_raw_karambwanji")) >= 1 || sk_full(); }

/** Tai Bwo Wannai Trio's Tiadeche: Lubufu's vessel loaded with a karambwanji, Tiadeche told the good news, the loaded vessel handed to him,
    his first catch taken, his errand to Tinsay. */
static int q_tbwt_tiadeche(void) {
    enum { TIADECHE = 4699 };
    DV_TRY(q_tbwt_lubufu());
    while (!held(O("tbwt_raw_karambwanji"))) {
        drop_all(tb_shrimp);
        if (sk_full() && held(O("trout"))) drop(O("trout"));
        if (sk_full()) return dv_fail("no room to net karambwanji");
        DV_TRY(sk_fish(O("tbwt_raw_karambwanji"), tb_karambwanji_1, 1));
    }
    drop_all(tb_shrimp);
    DV_TRY(use_on_item(O("tbwt_raw_karambwanji"), O("tbwt_karambwan_vessel")));
    UNTIL(held(O("tbwt_karambwan_vessel_loaded_with_karambwanji")), 4);
    DV_TRY(expect(held(O("tbwt_karambwan_vessel_loaded_with_karambwanji")), "the vessel did not load"));
    DV_TRY(QTALK(TIADECHE, "What is a Karambwan?"));
    DV_TRY(q_npc(spawn_near(TIADECHE, AG->p.x, AG->p.y, AG->plane), 1, O("tbwt_karambwan_vessel_loaded_with_karambwanji"), QSEQ("Yes")));
    return expect(held(O("tbwt_raw_karambwan")) && !held(O("tbwt_karambwan_vessel_loaded_with_karambwanji")), "Tiadeche caught nothing");
}

/** Tai Bwo Wannai Trio's Tamayu (his spawn south of Tai Bwo Wannai throughout: the one by the hunting ground is out of reach): Tiadeche's,
    Tamayu told, one hunt watched, raw karambwan from the GE cooked at a range until one comes out
    poison karambwan, ground into poisonous paste, smeared on an adamant spear (a GE line that fills: iron spears sell 18 a day), the spear and a 4-dose agility potion handed to Tamayu, the
    next hunt slaying the Shaikahan. */
static int q_tbwt_tamayu(void) {
    enum { TAMAYU = 4703 };
    uint16_t raw = O("tbwt_raw_karambwan"), poison = O("tbwt_poorly_cooked_karambwan"), paste = O("tbwt_poisonous_karambwan_paste"),
             spear = O("adamant_spear"), kp = O("tbwt_adamant_spear_kp");
    DV_TRY(prepare(40, "lobster", 0));
    DV_TRY(q_tbwt_tiadeche());
    uint32_t tamayu = spawn_near(TAMAYU, 2847, 3038, 0);
    DV_TRY(q_npc(tamayu, 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(q_npc(tamayu, 1, OSRS_OBJ_NONE, QSEQ("When will you succeed?", "Yes")));
    for (int k = 0; k < 8 && !held(poison); k++) {
        DV_TRY(get(raw, 4));
        WorldLoc range = sk_facility(SKILL_FACILITY_RANGE | SKILL_FACILITY_FIRE, SKILL_FACILITY_RANGE_LUMBRIDGE);
        DV_TRY(sk_make_at(range, raw, poison));
    }
    DV_TRY(expect(held(poison), "every karambwan burnt"));
    DV_TRY(get(O("pestle_and_mortar"), 1) && sk_use_make(O("pestle_and_mortar"), poison, paste));
    DV_TRY(get(spear, 1) && use_on_item(paste, spear));
    UNTIL(held(kp), 4);
    DV_TRY(expect(held(kp), "no karambwan-poisoned spear"));
    DV_TRY(get(O("4dose1agility"), 1));
    DV_TRY(q_npc(tamayu, 1, kp, QSEQ()) && q_npc(tamayu, 1, O("4dose1agility"), QSEQ()));
    DV_TRY(q_npc(tamayu, 1, OSRS_OBJ_NONE, QSEQ("Take me on your next hunt for the Shaikahan")));
    UNTIL(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TB_TAMAYU) == 4, 40);
    return expect(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TB_TAMAYU) == 4, "Tamayu did not slay the Shaikahan");
}

/** Tai Bwo Wannai Trio from fresh: Tamayu's, Agility 15 for the climb to Tinsay's island, then Tinsay's three errands (a sliced banana in Karamjan rum; a monkey shot with a shortbow, its
    corpse skinned by Tamayu, the skin round seaweed; jogre bones burnt in a furnace, smothered in ground raw karambwanji and cooked at
    Cooking 30), a vessel from Lubufu studied by Tinsay into the manual for Tiadeche, Timfraku's reward, the brothers' rewards in the
    village. */
/** obj handed to Tinsay with no attacker on the agent (a hit closes his dialogue between its delays, world_agent_struck), then talked to
    until his state reaches n: a hand-in cut by a hit resumes from his next talk, as in lostcity (his state after the hand-in has its own
    talk). */
static int tb_tinsay_hand(uint32_t tinsay, uint16_t obj, uint32_t n) {
    for (int f = 0; f < 12 && defend(); f++) ticks(2);
    DV_TRY(q_npc(tinsay, 1, obj, QSEQ()));
    for (int k = 0; k < 6 && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TB_TINSAY) < n; k++) {
        for (int f = 0; f < 12 && defend(); f++) ticks(2);
        DV_TRY(q_npc(tinsay, 1, OSRS_OBJ_NONE, QSEQ()));
    }
    return osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TB_TINSAY) >= n ? 1 : dv_fail("Tinsay at %u, not %u", osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TB_TINSAY), n);
}

static int q_tbwt(void) {
    enum { Q = OSRS_QUEST_TAIBWOWANNAITRIO, TIMFRAKU = 4698, LUBUFU = 4707, TIADECHE = 4699, TINSAY = 4701, TAMAYU = 4703, MONKEY = 2848,
           TIADECHE_HOME = 4700, TINSAY_HOME = 4702 };
    uint16_t corpse = O("tbwt_monkey_corpse"), bones = O("tbwt_jogre_bones"), burnt = O("tbwt_burnt_jogre_bones"), paste = O("tbwt_raw_karambwanji_paste"),
             pasty = O("tbwt_burnt_jogre_bones_in_raw_karambwanji_paste"), marinated = O("tbwt_burnt_jogre_bones_marinated_in_karambwanji"),
             vessel = O("tbwt_karambwan_vessel");
    if (qdone(Q)) return 1;
    DV_TRY(q_tbwt_tamayu() && train(OSRS_SKILL_AGILITY, 15));
    uint32_t tinsay = spawn_near(TINSAY, AG->p.x, AG->p.y, AG->plane), tamayu = spawn_near(TAMAYU, 2847, 3038, 0);
    DV_TRY(q_npc(tinsay, 1, OSRS_OBJ_NONE, QSEQ()));
    if (osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TB_TINSAY) != 2)
        return dv_fail("Tinsay at %u after the good news, not 2", osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TB_TINSAY));
    DV_TRY(get(O("banana"), 1) && get(O("knife"), 1) && get(O("karamja_rum"), 1));
    DV_TRY(use_on_item(O("knife"), O("banana")));
    UNTIL(held(O("tbwt_sliced_banana")), 4);
    DV_TRY(use_on_item(O("tbwt_sliced_banana"), O("karamja_rum")));
    UNTIL(held(O("tbwt_sliced_banana_in_karamja_rum")), 4);
    DV_TRY(tb_tinsay_hand(tinsay, O("tbwt_sliced_banana_in_karamja_rum"), 4));
    DV_TRY(get(O("shortbow"), 1) && wear(O("shortbow")) && get(O("bronze_arrow"), 50) && wear(O("bronze_arrow")));
    for (int k = 0; k < 6 && !held(corpse); k++) {
        DV_TRY(fight(spawn_near(MONKEY, 2800, 3040, 0), 600));
        take(corpse, 15);
    }
    DV_TRY(expect(held(corpse), "no monkey corpse"));
    DV_TRY(gear_up() && q_npc(tamayu, 1, corpse, QSEQ()) && get(O("seaweed"), 1));
    DV_TRY(use_on_item(O("tbwt_monkey_skin"), O("seaweed")));
    UNTIL(held(O("tbwt_seaweed_in_monkey_skin_sandwich")), 4);
    DV_TRY(tb_tinsay_hand(tinsay, O("tbwt_seaweed_in_monkey_skin_sandwich"), 6));
    DV_TRY(train(OSRS_SKILL_COOKING, 30) && get(bones, 1));
    DV_TRY(sk_make_at(sk_facility(SKILL_FACILITY_FURNACE, 0), bones, burnt));
    while (!held(O("tbwt_raw_karambwanji"))) {
        drop_all(tb_shrimp);
        if (sk_full() && held(O("trout"))) drop(O("trout"));
        if (sk_full()) return dv_fail("no room to net karambwanji");
        DV_TRY(sk_fish(O("tbwt_raw_karambwanji"), tb_karambwanji_1, 1));
    }
    drop_all(tb_shrimp);
    DV_TRY(get(O("pestle_and_mortar"), 1) && sk_use_make(O("pestle_and_mortar"), O("tbwt_raw_karambwanji"), paste));
    DV_TRY(use_on_item(paste, burnt));
    UNTIL(held(pasty), 4);
    DV_TRY(sk_make_at(sk_facility(SKILL_FACILITY_RANGE | SKILL_FACILITY_FIRE, SKILL_FACILITY_RANGE_LUMBRIDGE), pasty, marinated));
    DV_TRY(expect(held(marinated), "no marinated burnt jogre bones"));
    DV_TRY(tb_tinsay_hand(tinsay, marinated, 7));
    if (!held(vessel)) DV_TRY(QTALK(LUBUFU, "Actually, I've lost my Karambwan vessel.", "... a shark ate it!"));
    DV_TRY(expect(held(vessel), "no vessel from Lubufu") && q_npc(tinsay, 1, vessel, QSEQ()));
    DV_TRY(expect(held(O("tbwt_crafting_manual")), "no manual from Tinsay"));
    DV_TRY(q_npc(spawn_near(TIADECHE, 2912, 3118, 0), 1, O("tbwt_crafting_manual"), QSEQ()));
    if (qvar(Q) != 4) return dv_fail("the brothers are not all back (progress %d)", qvar(Q));
    DV_TRY(QTALK(TIMFRAKU, "Eternal gratitude accepted.", "Ok, thanks."));
    DV_TRY(expect(qdone(Q), "Timfraku gave no reward"));
    DV_TRY(QTALK(TINSAY_HOME) && QTALK(TIADECHE_HOME) && q_npc(spawn_near(TAMAYU, 2800, 3057, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    return expect(held(O("tbwt_rune_spear_kp")) && world_quest_unlock_open(W, AI, OSRS_QUEST_UNLOCK_KARAMBWAN_COOKING), "no reward from the brothers");
}

/** The Lost Tribe from a fresh account: Rune Mysteries, Goblin Diplomacy, Mining 17, Agility 13, Thieving 13, lit candle & pickaxe;
    Sigmund -> Lumbridge witnesses -> Duke -> cellar rubble -> brooch -> Duke -> Reldo & bookcase -> Goblin Generals -> Dorgeshuun
    tunnel safe path -> Mistag (Goblin Bow) -> Duke -> pickpocket Sigmund -> chest (HAM robes) -> HAM Hideout crate (silverware) ->
    Duke (Sigmund fired, peace treaty) -> Kazgar -> Mistag Peace Summit -> Ring of Life & 3,000 Mining XP. */
static int q_the_lost_tribe(void) {
    enum {
        Q = OSRS_QUEST_LOSTTRIBE,
        SIGMUND = 6288,
        DUKE = 815,
        COOK = 4626,
        HANS = 3105,
        BOB = 10619,
        AERECK = 2812,
        RELDO = 6203,
        BENTNOZE = 669,
        MISTAG = 5324,
        KAZGAR = 5325,
        TRAPDOOR = 14880,
        CELLAR_LADDER = 17385,
        CELLAR_WALL = 6898,
        CELLAR_BACK = 6899,
        BOOKCASE = 6916,
        SIG_CHEST = 6910,
        HAM_CRATE = 6911,
        HAM_LADDER = 5493,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_rune_mysteries() && q_goblin_diplomacy());
    DV_TRY(train(OSRS_SKILL_MINING, 17) && train(OSRS_SKILL_AGILITY, 13) && train(OSRS_SKILL_THIEVING, 13));
    DV_TRY(stash());
    DV_TRY(get(O("bronze_pickaxe"), 1) && get(O("tinderbox"), 1) && get(O("unlit_candle"), 1));
    DV_TRY(use_on_item(O("tinderbox"), O("unlit_candle")));
    UNTIL(held(O("lit_candle")), 4);
    DV_TRY(expect(held(O("lit_candle")), "candle not lit"));

    /* Start quest with Sigmund in Lumbridge Castle F1. */
    DV_TRY(go(3210, 3222, 1, 3));
    DV_TRY(QTALK(SIGMUND, "Do you have any quests for me?", "Yes."));
    DV_TRY(expect(qvar(Q) == 1, "Lost Tribe not started"));

    /* Ask all four Lumbridge witnesses until the rolled witness advances stage to 2. */
    const uint16_t witnesses[4] = {COOK, HANS, BOB, AERECK};
    const int wx[4] = {3208, 3212, 3231, 3243}, wy[4] = {3215, 3222, 3203, 3206};
    const char* wopt[4] = {
        "Do you know what happened in the castle cellar?",
        "Do you know what happened in the cellar?",
        "Do you know what happened in the castle cellar?",
        "Do you know what happened in the castle cellar?",
    };
    for (int i = 0; i < 4 && qvar(Q) == 1; i++) {
        DV_TRY(go(wx[i], wy[i], 0, 5));
        DV_TRY(QTALK(witnesses[i], wopt[i]));
    }
    DV_TRY(expect(qvar(Q) == 2, "no witness advanced Lost Tribe to 2"));

    /* Tell Duke Horacio -> stage 3. */
    DV_TRY(go(3210, 3222, 1, 3));
    DV_TRY(QTALK(DUKE, "I know what happened in the cellar."));
    DV_TRY(expect(qvar(Q) == 3, "Duke did not advance Lost Tribe to 3"));

    /* Climb down to cellar, mine rubble -> stage 4, squeeze through, take brooch, return. */
    DV_TRY(go(3209, 3216, 0, 2));
    DV_TRY(LOC_OP(loc_near(TRAPDOOR, 3209, 3216, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(go(3218, 9618, 0, 2));
    DV_TRY(QUSE_LOC(O("bronze_pickaxe"), CELLAR_WALL, 3219, 9618, 0));
    DV_TRY(expect(qvar(Q) == 4, "rubble not mined"));
    DV_TRY(LOC_OP(loc_near(CELLAR_WALL, 3219, 9618, 0), 1));
    UNTIL(AG->p.x >= 3221, 15);
    DV_TRY(go(3229, 9611, 0, 1));
    DV_TRY(take(O("lost_tribe_brooch"), 20));
    DV_TRY(expect(held(O("lost_tribe_brooch")), "brooch not taken"));
    DV_TRY(go(3221, 9618, 0, 1));
    DV_TRY(LOC_OP(loc_near(CELLAR_BACK, 3221, 9618, 0), 1));
    UNTIL(AG->p.x <= 3219, 15);
    DV_TRY(LOC_OP(loc_near(CELLAR_LADDER, 3209, 9616, 0), 1));
    UNTIL(AG->p.y < 4000, 15);

    /* Show brooch to Duke -> stage 5. */
    DV_TRY(go(3210, 3222, 1, 3));
    DV_TRY(QTALK(DUKE, "I dug through the rubble..."));
    DV_TRY(expect(qvar(Q) == 5, "Duke did not advance Lost Tribe to 5"));

    /* Reldo & bookcase in Varrock Palace Library -> read Goblin symbol book -> stage 6. */
    DV_TRY(go(3209, 3495, 0, 1));
    DV_TRY(TALK(RELDO, "What can you tell me about this brooch?"));
    DV_TRY(QLOC(BOOKCASE, 3207, 3496, 0, 1));
    DV_TRY(expect(held(O("lost_tribe_book")), "book not obtained"));
    DV_TRY(inv_op(O("lost_tribe_book"), 1) && qafter(QSEQ()));
    DV_TRY(expect(qvar(Q) == 6, "reading book did not advance Lost Tribe to 6"));

    /* Goblin Village Generals -> learn Goblin Bow & Salute -> stage 7. */
    DV_TRY(go(2957, 3512, 0, 1));
    DV_TRY(TALK(BENTNOZE, "Have you ever heard of the Dorgeshuun?", "It doesn't really matter.",
                "Well either way they refused to fight.", "Well I found a brooch underground...",
                "Well why not show me both greetings?", "Thanks."));
    DV_TRY(expect(qvar(Q) == 7, "Generals did not advance Lost Tribe to 7"));

    /* Return to Lumbridge cellar, squeeze through, walk trap-free S-curve to Mistag. */
    DV_TRY(go(3209, 3216, 0, 2));
    DV_TRY(LOC_OP(loc_near(TRAPDOOR, 3209, 3216, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(go(3218, 9618, 0, 2));
    DV_TRY(LOC_OP(loc_near(CELLAR_WALL, 3219, 9618, 0), 1));
    UNTIL(AG->p.x >= 3221, 15);
    static const int wp[][2] = {
        {3226, 9617}, {3230, 9614}, {3234, 9611}, {3241, 9611}, {3247, 9612},
        {3251, 9615}, {3252, 9621}, {3252, 9628}, {3247, 9630}, {3240, 9630},
        {3233, 9630}, {3231, 9635}, {3232, 9641}, {3235, 9645}, {3240, 9647},
        {3243, 9645}, {3242, 9639}, {3249, 9639}, {3254, 9641}, {3255, 9647},
        {3256, 9653}, {3261, 9655}, {3268, 9655}, {3275, 9655}, {3276, 9649},
        {3272, 9646}, {3268, 9643}, {3271, 9639}, {3278, 9639}, {3285, 9639},
        {3288, 9643}, {3294, 9644}, {3300, 9643}, {3303, 9639}, {3304, 9633},
        {3300, 9630}, {3295, 9628}, {3293, 9623}, {3293, 9616}, {3295, 9611},
        {3298, 9607}, {3305, 9607}, {3309, 9610}, {3315, 9611}, {3318, 9615},
    };
    for (int i = 0; i < (int)(sizeof(wp) / sizeof(wp[0])); i++) DV_TRY(go(wp[i][0], wp[i][1], 0, 1));

    /* Greet Mistag with Goblin Bow -> stage 8, ask Mistag to show way out. */
    DV_TRY(QTALK(MISTAG, "Perform the Goblin Bow."));
    DV_TRY(expect(qvar(Q) == 8, "Mistag did not advance Lost Tribe to 8"));
    DV_TRY(QTALK(MISTAG, "Can you show me the way out of the mines?"));
    UNTIL(AG->p.x <= 3240, 20);
    DV_TRY(go(3221, 9618, 0, 1));
    DV_TRY(LOC_OP(loc_near(CELLAR_BACK, 3221, 9618, 0), 1));
    UNTIL(AG->p.x <= 3219, 15);
    DV_TRY(LOC_OP(loc_near(CELLAR_LADDER, 3209, 9616, 0), 1));
    UNTIL(AG->p.y < 4000, 15);

    /* Tell Duke -> stage 9, pickpocket Sigmund -> key, open Sigmund's chest -> HAM robes. */
    DV_TRY(go(3210, 3222, 1, 3));
    DV_TRY(QTALK(DUKE, "I've made contact with the cave goblins..."));
    DV_TRY(expect(qvar(Q) == 9, "Duke did not advance Lost Tribe to 9"));
    DV_TRY(q_npc(spawn_near(SIGMUND, 3211, 3219, 1), 3, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(held(O("lost_tribe_chest_key")), "did not pickpocket Sigmund's key"));
    DV_TRY(go(3209, 3216, 1, 1));
    DV_TRY(QLOC(SIG_CHEST, 3209, 3217, 1, 1));
    DV_TRY(expect(held(O("ham_shirt")) && held(O("ham_robe")) && held(O("ham_hood")), "no HAM robes from chest"));

    /* Enter H.A.M. Hideout, search crate -> silverware, exit back to Duke -> stage 10 + peace treaty. */
    DV_TRY(goal_ham_hideout());
    DV_TRY(go(3152, 9646, 0, 1));
    DV_TRY(QLOC(HAM_CRATE, 3152, 9645, 0, 1));
    DV_TRY(expect(held(O("lost_tribe_silverware")), "no silverware in HAM crate"));
    DV_TRY(go(3149, 9652, 0, 2));
    DV_TRY(LOC_OP(loc_near(HAM_LADDER, 3149, 9653, 0), 1));
    UNTIL(AG->p.y < 4000, 15);
    DV_TRY(go(3210, 3222, 1, 3));
    DV_TRY(QTALK(DUKE, "I found the missing silverware in the HAM cave!"));
    DV_TRY(expect(qvar(Q) == 10 && held(O("lost_tribe_treaty")), "Duke did not give peace treaty"));

    /* Return to cellar tunnel, follow Kazgar -> Mistag -> Peace Summit -> quest complete! */
    DV_TRY(go(3209, 3216, 0, 2));
    DV_TRY(LOC_OP(loc_near(TRAPDOOR, 3209, 3216, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(go(3218, 9618, 0, 2));
    DV_TRY(LOC_OP(loc_near(CELLAR_WALL, 3219, 9618, 0), 1));
    UNTIL(AG->p.x >= 3221, 15);
    DV_TRY(go(3231, 9610, 0, 2));
    DV_TRY(q_npc(spawn_near(KAZGAR, 3231, 9610, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x >= 3310, 20);
    DV_TRY(QTALK(MISTAG));
    return qdone(Q) && held(O("ring_of_life")) ? 1 : dv_fail("The Lost Tribe not done (progress %d, ring %u)", qvar(Q), held(O("ring_of_life")));
}

/* ---- What Lies Below ---- */

/** What Lies Below from a fresh account: Rune Mysteries, 35 Runecraft, combat prep, Rat Burgiss, 5 Outlaws for papers, Surok Magis,
    Chaos Altar wand infusion via Wilderness Chaos Ruins, bowl + infused wand to Surok, Surok's letter to Rat, Zaff's Beacon ring,
    weaken possessed King Roald and operate Beacon ring, finish at Rat Burgiss. */
static int q_what_lies_below(void) {
    enum {
        Q = OSRS_QUEST_WHATLIESBELOW,
        RAT = 4158, SUROK = 6186, KING_BOSS = 4163, ZAFF = 2880,
        CHAOS_RUINS = 34822, CHAOS_ALTAR = 34769, CHAOS_EXIT = 34757,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_rune_mysteries());
    DV_TRY(train(OSRS_SKILL_RUNECRAFT, 35));
    DV_TRY(prepare(35, NULL, 0));
    DV_TRY(stash());
    DV_TRY(get(O("chaos_talisman"), 1) && get(O("chaosrune"), 15) && get(O("bowl_empty"), 1) && need("trout", 10));

    /* Start quest with Rat Burgiss south of Varrock -> empty folder. */
    DV_TRY(QTALK(RAT, "Shall I get them back for you?", "Yes."));
    DV_TRY(expect(qvar(Q) == 10 && held(O("surok_rat_emptyfolder")), "Rat did not give empty folder"));

    /* Kill 5 Outlaws west of GE for 5 Rat's papers, fill folder. */
    DV_TRY(go(3120, 3474, 0, 3));
    uint16_t paper = O("surok_paper");
    for (int k = 0; k < 20 && held(paper) < 5; k++) {
        rest();
        uint32_t prey = WORLD_NONE32;
        int best_d = 1 << 30;
        for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
            uint16_t id = W->s->npc_spawns[i].npc;
            const WorldNpc* n = &W->npcs[i];
            if (id < 4167 || id > 4176 || !world_npc_targetable(n)) continue;
            int d = cheb(n->x, n->y, AG->p.x, AG->p.y);
            if (d < best_d) best_d = d, prey = i;
        }
        if (prey == WORLD_NONE32) {
            ticks(4);
            continue;
        }
        if (!fight(prey, 1500)) continue;
        take(paper, 15);
    }
    DV_TRY(expect(held(paper) >= 5, "did not collect 5 rat's papers"));
    DV_TRY(use_on_item(paper, O("surok_rat_emptyfolder")));
    UNTIL(held(O("surok_rat_halffolder")), 6);
    for (int k = 0; k < 4; k++) {
        DV_TRY(use_on_item(paper, O("surok_rat_halffolder")));
        ticks(2);
    }
    DV_TRY(expect(held(O("surok_rat_fullfolder")), "folder did not fill"));

    /* Return full folder to Rat -> Rat's letter; deliver to Surok -> metal wand + diary. */
    DV_TRY(QTALK(RAT));
    DV_TRY(expect(qvar(Q) == 25 && held(O("surok_letter1")), "Rat did not give letter to Surok"));
    DV_TRY(QTALK(SUROK, "Go on, then!"));
    DV_TRY(expect(qvar(Q) == 50 && held(O("surok_metalwand")), "Surok did not give metal wand"));

    /* Infuse metal wand at Chaos Altar (via Wilderness Chaos Ruins). */
    nv_wilderness = 1;
    DV_TRY(QUSE_LOC(O("chaos_talisman"), CHAOS_RUINS, 3059, 3590, 0));
    UNTIL(AG->p.x < 2400 && AG->p.y > 4700, 15);
    DV_TRY(expect(AG->p.x < 2400 && AG->p.y > 4700, "did not enter Chaos Temple"));
    DV_TRY(QUSE_LOC(O("surok_metalwand"), CHAOS_ALTAR, 2270, 4841, 0));
    UNTIL(held(O("surok_glowingwand")), 15);
    DV_TRY(expect(qvar(Q) == 55 && held(O("surok_glowingwand")), "wand did not infuse at Chaos Altar"));
    DV_TRY(QLOC(CHAOS_EXIT, 2282, 4837, 0, 1));
    UNTIL(AG->p.x > 3000 && AG->p.y < 3700, 15);
    DV_TRY(go(3088, 3516, 0, 2));
    nv_wilderness = 0;

    /* Deliver infused wand + empty bowl to Surok -> Surok's letter -> Rat -> Zaff. */
    DV_TRY(QTALK(SUROK, "I have the things you wanted!"));
    DV_TRY(expect(qvar(Q) == 60 && held(O("surok_letter2")), "Surok did not give letter to Rat"));
    DV_TRY(QTALK(RAT, "Yes! I have a letter for you."));
    DV_TRY(expect(qvar(Q) == 80, "Rat did not advance to Zaff"));
    DV_TRY(QTALK(ZAFF, "Rat Burgiss sent me!"));
    DV_TRY(expect(qvar(Q) == 110 && held(O("surok_ring")), "Zaff did not give Beacon ring"));

    /* Restock food if low, confront Surok, weaken possessed King Roald until dienpc npcheal, operate Beacon ring. */
    DV_TRY(need("trout", 10));
    DV_TRY(QTALK(SUROK, "Bring it on!"));
    DV_TRY(expect(qvar(Q) == 120, "Surok fight did not start"));
    uint32_t king = WORLD_NONE32;
    for (int t = 0; t < 20 && (king = owned_spawn(KING_BOSS)) == WORLD_NONE32; t++) tick();
    if (king == WORLD_NONE32) return dv_fail("possessed King Roald never appeared");
    uint16_t prev_hp = W->combat.npc[king].hp;
    int weakened = 0;
    for (int t = 0; t < 1500; t++) {
        uint16_t hp = W->combat.npc[king].hp;
        if (prev_hp < 74 && hp == 75) {
            weakened = 1;
            break;
        }
        prev_hp = hp;
        upkeep();
        if (AG->ix.kind != WORLD_TARGET_NPC || AG->ix.handle != king) {
            int c = npc_class(king, 2);
            if (c) act[WHEAD_PRIMARY] = c;
        }
        tick();
    }
    DV_TRY(expect(weakened, "possessed King Roald was not weakened"));
    DV_TRY(inv_op(O("surok_ring"), 3));
    DV_TRY(qafter(QSEQ()));
    DV_TRY(expect(qvar(Q) == 140, "Beacon ring did not finish King Roald fight"));

    /* Report back to Rat Burgiss and accept rewards. */
    DV_TRY(QTALK(RAT, "Yes, give me the experience."));
    return qdone(Q) && held(O("surok_ring")) ? 1 : dv_fail("What Lies Below not done (progress %d, ring %u)", qvar(Q), held(O("surok_ring")));
}

/** Tears of Guthix + post-quest minigame: 43 QP, Firemaking 49, Crafting 20, Mining 20; craft & light sapphire lantern, rope Lumbridge
    Swamp Caves dark hole, start quest with Juna, attract Light creature across chasm, mine magic stone, chisel stone bowl, return to Juna
    -> complete, then play the Tears of Guthix minigame and collect blue tears for lowest-skill XP. */
static int q_tears_of_guthix(void) {
    enum {
        Q = OSRS_QUEST_TEARSOFGUTHIX,
        HOLE = 5947,
        TUNNEL_DOWN = 6659,
        ROCKS_DOWN = 6672,
        ROCKS_UP = 6673,
        JUNA = 3193,
        LC = 401,
        MAGIC_ROCK = 6669,
        WEEPING = 6660,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_qp(32));
    int (*const extra[])(void) = {q_druidic_ritual, q_murder_mystery, q_monks_friend, q_gertrudes_cat, q_dwarf_cannon, q_fishing_contest,
                                  q_hazeel_cult_ceril, q_sea_slug};
    for (size_t i = 0; i < sizeof(extra) / sizeof(extra[0]) && osrs_quest_points(AG->quest) < 43; i++)
        if (!extra[i]()) extra[i]();
    DV_TRY(expect(osrs_quest_points(AG->quest) >= 43, "fewer than 43 QP before Tears of Guthix"));
    DV_TRY(earn(30000) && train(OSRS_SKILL_FIREMAKING, 49) && train(OSRS_SKILL_CRAFTING, 20) && train(OSRS_SKILL_MINING, 20));
    DV_TRY(stash());
    DV_TRY(get(O("bullseye_lantern_unlit"), 1) && get(O("sapphire"), 1) && get(O("tinderbox"), 1) && get(O("rope"), 1) &&
           get(O("bronze_pickaxe"), 1) && get(O("chisel"), 1));

    /* Swap cut sapphire into bullseye lantern and light it. */
    DV_TRY(use_on_item(O("sapphire"), O("bullseye_lantern_unlit")));
    UNTIL(held(O("tog_sapphire_lantern_unlit")), 6);
    DV_TRY(expect(held(O("tog_sapphire_lantern_unlit")), "sapphire lantern not crafted"));
    DV_TRY(use_on_item(O("tinderbox"), O("tog_sapphire_lantern_unlit")));
    UNTIL(held(O("tog_sapphire_lantern_lit")), 6);
    DV_TRY(expect(held(O("tog_sapphire_lantern_lit")), "sapphire lantern not lit"));

    /* Enter Lumbridge Swamp Caves via roped Dark hole, jump stepping stone 5949, and reach Juna in Chasm of Tears. */
    DV_TRY(go(3169, 3171, 0, 1));
    DV_TRY(QUSE_LOC(O("rope"), HOLE, 3169, 3172, 0));
    DV_TRY(QLOC(HOLE, 3169, 3172, 0, 1));
    UNTIL(AG->p.y > 9500, 15);
    DV_TRY(expect(AG->p.y > 9500, "did not enter Lumbridge Swamp Caves"));
    DV_TRY(go(3221, 9556, 0, 0));
    for (int k = 0; k < 40 && AG->p.y > 9553; k++) {
        upkeep();
        WorldLoc st = loc_near(5949, 3221, 9554, 0);
        int c = loc_class(st, 1);
        if (c) click(c);
        UNTIL(AG->p.y <= 9553 || (!busy() && AG->delay_state == WORLD_DELAY_NONE), 10);
        ticks(2);
    }
    DV_TRY(expect(AG->p.y <= 9553, "did not cross Lumbridge Swamp Caves stepping stone"));
    DV_TRY(go(3226, 9542, 0, 1));
    DV_TRY(LOC_OP(loc_near(TUNNEL_DOWN, 3225, 9539, 0), 1));
    UNTIL(AG->plane == 2, 15);
    DV_TRY(go(3239, 9525, 2, 0));
    DV_TRY(QLOC(ROCKS_UP, 3240, 9525, 2, 1));
    UNTIL(AG->p.x >= 3241, 15);
    DV_TRY(go(3251, 9516, 2, 1));
    DV_TRY(QLOC(JUNA, 3252, 9516, 2, 1, "Okay...", "Yes."));
    DV_TRY(expect(qvar(Q) == 1, "Tears of Guthix not started"));

    /* Climb back up rocks, attract Light creature across chasm, mine magic stone, carve bowl, climb down to Juna. */
    DV_TRY(go(3241, 9525, 2, 0));
    DV_TRY(QLOC(ROCKS_UP, 3240, 9525, 2, 1));
    UNTIL(AG->p.x <= 3239, 15);
    DV_TRY(go(3227, 9526, 2, 0));
    uint32_t lc = spawn_near(LC, 3226, 9518, 2);
    DV_TRY(expect(click(npc_class(lc, 1)), "Light creature Attract class masked"));
    UNTIL(AG->p.y <= 9506, 20);
    DV_TRY(expect(AG->p.y <= 9506, "Light creature did not cross chasm"));
    DV_TRY(QLOC(MAGIC_ROCK, 3221, 9499, 2, 1));
    UNTIL(held(O("tog_stone")), 15);
    DV_TRY(expect(held(O("tog_stone")), "magic stone not mined"));
    DV_TRY(use_on_item(O("chisel"), O("tog_stone")));
    UNTIL(held(O("tog_bowl")), 10);
    DV_TRY(expect(held(O("tog_bowl")), "stone bowl not carved"));
    DV_TRY(go(3238, 9498, 2, 0));
    DV_TRY(QLOC(ROCKS_DOWN, 3239, 9498, 2, 1));
    UNTIL(AG->p.x >= 3240, 15);
    DV_TRY(go(3251, 9516, 2, 1));
    DV_TRY(QLOC(JUNA, 3252, 9516, 2, 1));
    DV_TRY(expect(qdone(Q), "Tears of Guthix quest not done"));

    /* Post-quest minigame: empty hands, tell Juna a Story, collect blue tears until exit, verify XP gain. */
    if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_RIGHT_HAND));
    if (AG->worn.obj[OSRS_WEARPOS_LEFT_HAND] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_LEFT_HAND));
    uint64_t xp_before = 0;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) xp_before += AG->p.xp_tenths[s];
    DV_TRY(QLOC(JUNA, 3252, 9516, 2, 2));
    DV_TRY(expect(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 1, "did not enter ToG minigame"));
    for (int guard = 0; guard < 250 && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TOG_COLLECTING); guard++) {
        uint32_t w_cur = osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TOG_WALL);
        if (!busy() && (!w_cur || W->tog.wall_kind[w_cur - 1] != 1)) {
            for (int i = 0; i < 9; i++)
                if (W->tog.wall_kind[i] == 1) {
                    WorldLoc wl = loc_near(WEEPING, WTOG_WALLS[i].x, WTOG_WALLS[i].y, 2);
                    int c = loc_class(wl, 1);
                    if (c) click(c);
                    break;
                }
        }
        tick();
    }
    uint64_t xp_after = 0;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) xp_after += AG->p.xp_tenths[s];
    return expect(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_TOG_COLLECTING) == 0 && xp_after > xp_before,
                  "ToG minigame did not award lowest-skill XP");
}

/** Death to the Dorgeshuun from a fresh account: The Lost Tribe -> Thieving 23, Agility 23, melee prep -> pickpocket 2 full sets of
    H.A.M. robes -> Mistag -> Zanik -> Lumbridge tour -> H.A.M. Hideout & Storerooms stealth -> Jail -> Zanik's corpse -> Lumbridge
    Swamp Caves -> Juna & 20 Tears of Guthix -> Watermill crate infiltration -> 3 Guards & Sigmund -> smash drilling machine ->
    unblock tunnel -> Dorgesh-Kaan unlocked. */
static int q_death_to_the_dorgeshuun(void) {
    enum {
        Q = OSRS_QUEST_DEATHTOTHEDORGESHUUN,
        MISTAG = 5324,
        KAZGAR = 5325,
        ZANIK_CELLAR = 4507,
        DUKE = 815,
        COOK = 4626,
        BOB = 10619,
        AERECK = 2812,
        HAM_GUARD = 2536,
        JOHANHUS = 2535,
        JIMMY = 1361,
        SR_G1 = 4522,
        SR_G2 = 4523,
        SR_G3 = 4524,
        SR_G4 = 4525,
        SR_G5 = 4526,
        SIG_VS_ZANIK = 994,
        MILL_GUARD = 995,
        TRAPDOOR = 14880,
        CELLAR_LADDER = 17385,
        CELLAR_WALL = 6898,
        CELLAR_BACK = 6899,
        HAM_LADDER = 5493,
        HAM_TRAPDOOR = 15766,
        SR_CRACK = 15731,
        MEETING_DOOR = 13094,
        JAIL_DOOR = 5501,
        ZANIK_CORPSE = 15712,
        SWAMP_HOLE = 5947,
        STEP_STONE = 5949,
        TOG_DOWN = 6659,
        TOG_ROCKS = 6673,
        JUNA = 3193,
        WEEPING_WALL = 6660,
        MILL_OPEN_CRATE = 15701,
        MILL_TRAPDOOR = 15765,
        DRILL_MACHINE = 15713,
        TUNNEL_MILL = 15764,
        CITY_DOOR = 6919,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_the_lost_tribe());
    DV_TRY(train(OSRS_SKILL_THIEVING, 23) && train(OSRS_SKILL_AGILITY, 23));
    DV_TRY(prepare(35, "lobster", 0));

    /* Gather 2 full sets of H.A.M. robes (1 worn + 1 held) by pickpocketing H.A.M. Members in H.A.M. Hideout. */
    const uint16_t ham[7] = {
        O("ham_shirt"), O("ham_robe"), O("ham_hood"), O("ham_cloak"), O("ham_badge"), O("ham_gloves"), O("ham_boots"),
    };
    DV_TRY(stash());
    DV_TRY(get(O("lobster"), 14));
    DV_TRY(goal_ham_hideout());
    DV_TRY(go(3164, 9632, 0, 3));
    uint32_t ham_mark = WORLD_NONE32, ham_last_t = W->tick, ham_xp = AG->p.xp_tenths[OSRS_SKILL_THIEVING];
    uint32_t ham_bad[8] = {0};
    int n_ham_bad = 0;
    for (int iter = 0; iter < 60000; iter++) {
        int have_all = 1;
        for (int i = 0; i < 7; i++) {
            int pos = osrs_obj_equip(ham[i])->wearpos[0];
            if (AG->worn.obj[pos] != ham[i] && held(ham[i]) > 0) DV_TRY(wear(ham[i]));
            if (AG->worn.obj[pos] != ham[i] || held(ham[i]) < 1) have_all = 0;
        }
        if (have_all) break;
        if (AG->p.y < 9000) {
            DV_TRY(get(O("lobster"), 14) && goal_ham_hideout() && go(3164, 9632, 0, 3));
            ham_mark = WORLD_NONE32;
            ham_last_t = W->tick;
        }
        if (AG->p.xp_tenths[OSRS_SKILL_THIEVING] != ham_xp) {
            ham_xp = AG->p.xp_tenths[OSRS_SKILL_THIEVING];
            ham_last_t = W->tick;
        }
        if (osrs_obj_inv_free_slots(&AG->inv) < 4) {
            for (int sl = 0; sl < OSRS_INVENTORY_SIZE; sl++) {
                uint16_t o = AG->inv.obj[sl];
                if (o == OSRS_OBJ_NONE || o == O("lobster") || o == COINS) continue;
                int keep_ham = 0;
                for (int i = 0; i < 7; i++)
                    if (o == ham[i]) keep_ham = 1;
                if (keep_ham) {
                    if (held(o) > 1) {
                        DV_TRY(drop(o));
                        ticks(1);
                    }
                    continue;
                }
                DV_TRY(drop(o));
                ticks(1);
            }
        }
        if (AG->p.current[OSRS_SKILL_HITPOINTS] <= 10) {
            int food = edible_slot();
            if (food >= 0) {
                act[WHEAD_EAT] = 1 + food;
                upkeep();
                tick();
                continue;
            }
            UNTIL(AG->p.current[OSRS_SKILL_HITPOINTS] >= AG->p.base[OSRS_SKILL_HITPOINTS], 4000);
            ham_last_t = W->tick;
            continue;
        }
        if (ham_mark != WORLD_NONE32 && (W->tick - ham_last_t > 60 || !world_npc_targetable(&W->npcs[ham_mark]))) {
            ham_bad[n_ham_bad++ & 7] = ham_mark;
            ham_mark = WORLD_NONE32;
            ham_last_t = W->tick;
        }
        if (ham_mark == WORLD_NONE32) {
            uint32_t best = WORLD_NONE32, best_d = UINT32_MAX;
            for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
                uint16_t id = W->s->npc_spawns[i].npc;
                if ((id != 2540 && id != 2541) || !world_npc_targetable(&W->npcs[i]) || W->npcs[i].y < 9000) continue;
                int bad = 0;
                for (int b = 0; b < n_ham_bad && b < 8; b++)
                    if (ham_bad[b] == i) bad = 1;
                if (bad) continue;
                uint32_t d = (uint32_t)cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y);
                if (d < best_d) best_d = d, best = i;
            }
            if (best == WORLD_NONE32) {
                n_ham_bad = 0;
                continue;
            }
            ham_mark = best;
            ham_last_t = W->tick;
        }
        if (cheb(W->npcs[ham_mark].x, W->npcs[ham_mark].y, AG->p.x, AG->p.y) > 4) DV_TRY(go_npc(ham_mark));
        if (AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state != WORLD_DELAY_ACTIVE && W->tick >= AG->frozen_until) {
            int c = npc_class(ham_mark, 1);
            if (c) act[WHEAD_PRIMARY] = c;
            else DV_TRY(go_npc(ham_mark));
        }
        upkeep();
        tick();
    }
    for (int i = 0; i < 7; i++) {
        int pos = osrs_obj_equip(ham[i])->wearpos[0];
        if (AG->worn.obj[pos] != ham[i] || held(ham[i]) < 1) return dv_fail("missing HAM piece %d", i);
    }

    /* Exit H.A.M. Hideout, grab a lit candle, start Death to the Dorgeshuun with Mistag -> stage 1. */
    DV_TRY(go(3149, 9652, 0, 2) && LOC_OP(loc_near(HAM_LADDER, 3149, 9653, 0), 1));
    UNTIL(AG->p.y < 4000, 15);
    DV_TRY(get(O("tinderbox"), 1) && get(O("unlit_candle"), 1) && get(O("rope"), 1));
    DV_TRY(use_on_item(O("tinderbox"), O("unlit_candle")));
    UNTIL(held(O("lit_candle")), 4);
    DV_TRY(go(3209, 3216, 0, 2) && LOC_OP(loc_near(TRAPDOOR, 3209, 3216, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(go(3218, 9618, 0, 2) && LOC_OP(loc_near(CELLAR_WALL, 3219, 9618, 0), 1));
    UNTIL(AG->p.x >= 3221, 15);
    DV_TRY(go(3231, 9610, 0, 2) && q_npc(spawn_near(KAZGAR, 3231, 9610, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x >= 3310, 20);
    DV_TRY(QTALK(MISTAG, "What is this favour?", "Yes."));
    DV_TRY(expect(qvar(Q) == 1, "DTTD not started"));

    /* Return to Lumbridge Castle cellar, give Zanik her set of H.A.M. robes -> stage 2. */
    DV_TRY(q_npc(spawn_near(MISTAG, 3319, 9615, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x <= 3240, 20);
    DV_TRY(go(3221, 9618, 0, 1) && LOC_OP(loc_near(CELLAR_BACK, 3221, 9618, 0), 1));
    UNTIL(AG->p.x <= 3219, 15);
    DV_TRY(go(3210, 9622, 0, 2) && QTALK(ZANIK_CELLAR));
    DV_TRY(expect(qvar(Q) == 2, "Zanik did not advance DTTD to 2"));

    /* Tour of Lumbridge: sunshine, Cook, Duke, Bob, Father Aereck, surface goblins -> Zanik mark story -> stage 3. */
    DV_TRY(LOC_OP(loc_near(CELLAR_LADDER, 3209, 9616, 0), 1));
    UNTIL(AG->p.y < 4000, 15);
    DV_TRY(go(3222, 3218, 0, 2) && qafter(QSEQ()));
    DV_TRY(go(3208, 3215, 0, 3) && QTALK(COOK));
    DV_TRY(go(3210, 3222, 1, 3) && QTALK(DUKE));
    DV_TRY(go(3231, 3203, 0, 3) && QTALK(BOB));
    DV_TRY(go(3243, 3206, 0, 1) && QTALK(AERECK));
    DV_TRY(go(3250, 3235, 0, 2) && qafter(QSEQ()));
    DV_TRY(go(3209, 3216, 0, 2) && LOC_OP(loc_near(TRAPDOOR, 3209, 3216, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(go(3210, 9622, 0, 2) && QTALK(ZANIK_CELLAR, "Have you seen enough of Lumbridge yet?", "Yes please!"));
    DV_TRY(expect(qvar(Q) == 3, "Zanik did not advance DTTD to 3"));
    DV_TRY(LOC_OP(loc_near(CELLAR_LADDER, 3209, 9616, 0), 1));
    UNTIL(AG->p.y < 4000, 15);

    /* Infiltrate H.A.M. Hideout in full H.A.M. robes -> guard, Deacon, Johanhus -> spot hidden trapdoor -> stage 4. */
    DV_TRY(goal_ham_hideout());
    DV_TRY(go(3163, 9628, 0, 3) && QTALK(HAM_GUARD));
    DV_TRY(go(3165, 9628, 0, 1) && qafter(QSEQ()));
    DV_TRY(go(3171, 9620, 0, 3) && QTALK(JOHANHUS, "Are you planning to do anything about the cave goblins?"));
    DV_TRY(go(3166, 9623, 0, 0) && qafter(QSEQ()));
    DV_TRY(expect(qvar(Q) == 4, "hidden trapdoor not discovered"));

    /* Pick-lock hidden trapdoor -> climb down -> H.A.M. Storerooms stealth (5 guards + cracks) -> listen at doors -> stage 5. */
    DV_TRY(QLOC(HAM_TRAPDOOR, 3166, 9622, 0, 2));
    DV_TRY(QLOC(HAM_TRAPDOOR, 3166, 9622, 0, 1));
    DV_TRY(expect(AG->p.x == 2568 && AG->p.y == 5185, "did not enter HAM Storerooms"));
    DV_TRY(go(2566, 5189, 0, 2) && q_npc(spawn_near(SR_G1, 2566, 5189, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(q_npc(spawn_near(SR_G1, 2566, 5189, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(go(2569, 5189, 0, 0) && QLOC(SR_CRACK, 2569, 5190, 0, 1));
    DV_TRY(go(2569, 5194, 0, 0) && QLOC(SR_CRACK, 2569, 5194, 0, 1));
    DV_TRY(go(2567, 5195, 0, 2) && q_npc(spawn_near(SR_G3, 2567, 5195, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(go(2566, 5201, 0, 2) && q_npc(spawn_near(SR_G2, 2566, 5201, 0), 3, OSRS_OBJ_NONE, QSEQ("Now!")));
    DV_TRY(go(2577, 5201, 0, 2) && q_npc(spawn_near(SR_G4, 2577, 5201, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(go(2567, 5202, 0, 2) && q_npc(spawn_near(SR_G5, 2567, 5202, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(go(2571, 5203, 0, 1) && QLOC(MEETING_DOOR, 2571, 5204, 0, 1));
    DV_TRY(expect(qvar(Q) == 5 && AG->p.x == 3184 && AG->p.y == 9611, "not jailed at stage 5"));

    /* Talk to Jimmy, pick-lock jail door, climb out, inspect Zanik's corpse -> stage 6. */
    DV_TRY(QTALK(JIMMY));
    for (int i = 0; i < 30 && AG->p.x >= 3183; i++) DV_TRY(QLOC(JAIL_DOOR, 3183, 9611, 0, 5));
    DV_TRY(expect(AG->p.x <= 3182, "did not escape HAM jail"));
    DV_TRY(go(3149, 9652, 0, 2) && LOC_OP(loc_near(HAM_LADDER, 3149, 9653, 0), 1));
    UNTIL(AG->p.y < 4000, 15);
    DV_TRY(go(3161, 3246, 0, 1) && QLOC(ZANIK_CORPSE, 3161, 3245, 0, 1));
    DV_TRY(expect(qvar(Q) == 6 && held(O("dttd_dead_zanik")), "did not pick up Zanik body"));

    /* Take Zanik's body through Lumbridge Swamp Caves to Juna -> collect 20 tears -> revive Zanik -> stage 8. */
    DV_TRY(go(3169, 3171, 0, 1) && QUSE_LOC(O("rope"), SWAMP_HOLE, 3169, 3172, 0) && QLOC(SWAMP_HOLE, 3169, 3172, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(3221, 9556, 0, 0));
    for (int i = 0; i < 30 && AG->p.y > 9552; i++) {
        DV_TRY(LOC_OP(loc_near(STEP_STONE, 3221, 9554, 0), 1));
        UNTIL(AG->p.y <= 9552 || !busy(), 15);
    }
    DV_TRY(expect(AG->p.y <= 9552, "did not cross swamp stepping stone"));
    DV_TRY(go(3226, 9542, 0, 2) && LOC_OP(loc_near(TOG_DOWN, 3225, 9539, 0), 1));
    UNTIL(AG->plane == 2, 15);
    DV_TRY(go(3239, 9525, 2, 0) && QLOC(TOG_ROCKS, 3240, 9525, 2, 1));
    UNTIL(AG->p.x >= 3241, 15);
    DV_TRY(go(3251, 9517, 2, 0) && QLOC(JUNA, 3252, 9516, 2, 1, "Yes."));
    DV_TRY(expect(qvar(Q) == 7 && AG->p.x == 3256, "did not enter Tears cavern"));
    DV_TRY(go(3258, 9515, 2, 0) && QLOC(WEEPING_WALL, 3258, 9514, 2, 1));
    DV_TRY(QLOC(WEEPING_WALL, 3258, 9514, 2, 1));
    DV_TRY(expect(qvar(Q) == 8, "Zanik not revived to stage 8"));

    /* Home teleport to Lumbridge, grab adamant scimitar + lobsters (hands empty, wearing full HAM robes), infiltrate Watermill. */
    DV_TRY(home_teleport());
    DV_TRY(stash());
    DV_TRY(get(O("adamant_scimitar"), 1) && get(O("lobster"), 12));
    DV_TRY(go(3224, 3286, 0, 1) && QLOC(MILL_OPEN_CRATE, 3223, 3286, 0, 1, "I don't know, what are you thinking?", "Good idea."));
    DV_TRY(expect(qvar(Q) == 9 && held(O("dttd_zanik_crate")), "did not get crate with Zanik"));
    DV_TRY(go(3230, 3285, 0, 0) && QLOC(MILL_TRAPDOOR, 3230, 3286, 0, 1));
    DV_TRY(expect(qvar(Q) == 10 && AG->p.x == 2023 && AG->p.y == 5087, "did not enter quest watermill cellar"));

    /* Equip weapon, enter west room, kill 3 H.A.M. Guards, defeat Sigmund, smash drilling machine, unblock tunnel -> complete! */
    DV_TRY(wear(O("adamant_scimitar")));
    DV_TRY(go(2008, 5087, 0, 1) && qafter(QSEQ()));
    for (int g = 0; g < 3 && owned_spawn(MILL_GUARD) != WORLD_NONE32; g++) DV_TRY(kill_owned(MILL_GUARD));
    DV_TRY(qafter(QSEQ()));
    DV_TRY(kill_owned(SIG_VS_ZANIK) && qafter(QSEQ()));
    DV_TRY(expect(qvar(Q) == 11, "Sigmund defeat did not advance to 11"));
    DV_TRY(go(2000, 5087, 0, 1) && QLOC(DRILL_MACHINE, 1997, 5087, 0, 1));
    DV_TRY(expect(qvar(Q) == 12 && AG->p.x == 3217 && AG->p.y == 9695, "drilling machine not smashed"));
    DV_TRY(go(3245, 9662, 0, 0) && QLOC(TUNNEL_MILL, 3245, 9661, 0, 1));
    if (!qdone(Q)) return dv_fail("Death to the Dorgeshuun not complete (progress %d)", qvar(Q));

    /* Enter Dorgesh-Kaan through the newly unlocked city door. */
    DV_TRY(go(3317, 9602, 0, 1) && QLOC(CITY_DOOR, 3317, 9601, 0, 1));
    return AG->p.x == 2747 && AG->p.y == 5374 ? 1 : dv_fail("did not enter Dorgesh-Kaan (%d,%d)", AG->p.x, AG->p.y);
}

static int q_nature_spirit(void);
static int to_morytania(void);
static int bank_except(const uint16_t* keep);
static int dt_prayer(int level);
static int ld_train_crafting(int level);

static int ft1_get_item(int idx) {
    static const char* const NS_ITEMS[31] = {
        "white_berries", "mortmyrepear", "mortmyrebuddingstem", "mortmyremushroom", "nature_talisman",
        "avantoe", "irit_leaf", "blue_dragon_scale", "mosquito_proboscis", "jangerberries",
        "cactus_potato", "crushed_gemstone", "snapdragon", "bucket_supercompost", "volencia_moss",
        "babydragon_bones", "uncut_diamond", "raw_cave_eel", "edible_seaweed", "oystershell",
        "charcoal", "red_vine_worm", "snail_corpse3", "red_spiders_eggs", "mort_slimey_eel",
        "grapes", "uncut_ruby", "tbwt_jogre_bones", "king_worm", "snape_grass", "lime",
    };
    uint16_t item = O(NS_ITEMS[idx - 1]);
    if (held(item)) return 1;
    if (idx == 2 || idx == 3) {
        uint16_t sickle = O("silver_sickle_blessed");
        DV_TRY(get(sickle, 1));
        if (AG->p.current[OSRS_SKILL_PRAYER] < 5) {
            DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
            UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);
        }
        DV_TRY(to_morytania());
        int sx = idx == 2 ? 3426 : 3425, sy = idx == 2 ? 3341 : 3338;
        int lx = idx == 2 ? 3426 : 3425, ly = idx == 2 ? 3340 : 3339;
        uint32_t bloom = idx == 2 ? 3513u : 3511u;
        uint8_t sa = idx == 2 ? 41u : 40u;
        DV_TRY(go(sx, sy, 0, 0));
        DV_TRY(inv_op(sickle, 1));
        ticks(2);
        WorldLoc l = world_loc_find(W, tile_of(lx, ly, 0), osrs_world_def_of_cache_id(W->s, bloom), sa);
        if (l.src == WORLD_NONE32) return dv_fail("ft1 Mort Myre %s did not bloom", NS_ITEMS[idx - 1]);
        DV_TRY(LOC_OP(l, 2));
        return expect(held(item), "ft1 Mort Myre bloom pick failed");
    }
    if (idx == 12) {
        uint16_t chisel = O("chisel"), opal = O("uncut_opal");
        DV_TRY(get(chisel, 1) && get(opal, 1));
        DV_TRY(sk_use_make(chisel, opal, item));
        drop(chisel);
        return expect(held(item), "ft1 crushed gemstone not made");
    }
    if (idx == 15) {
        DV_TRY(q_jungle_potion());
        DV_TRY(LOC_OP(qloc(2581), 2));
        uint16_t grimy = O("unidentified_volencia_moss");
        DV_TRY(expect(held(grimy), "ft1 volencia moss not found"));
        act[WHEAD_INV] = inv_class(grimy, 1);
        tick();
        return expect(held(item), "ft1 volencia moss not cleaned");
    }
    if (idx == 22) {
        DV_TRY(get(O("spade"), 1));
        DV_TRY(LOC_OP(qloc(2013), 1));
        return expect(held(item), "ft1 red vine worm not dug");
    }
    if (idx == 23) {
        DV_TRY(gear_up() && get(O("lobster"), 3));
        DV_TRY(to_morytania());
        DV_TRY(go(3439, 3354, 0, 3));
        DV_TRY(fight(spawn_near(2648, 3439, 3354, 0), 500));
        DV_TRY(take(item, 20));
        return expect(held(item), "ft1 snail corpse not dropped");
    }
    return get(item, 1);
}

/** Fairytale I - Growing Pains from a fresh account: Lost City, Nature Spirit, Martin and 5 G.A.G. gardeners, Zanaris (Godfather + Fairy
    Nuff), Zandar Horfyre in Dark Wizards' Tower, Draynor Manor grave skull, Malignius Mortifer's 3-item roll, Nature Spirit secateurs
    enchantment, Shady Grove Tanglefoot kill with Magic secateurs, Queen's secateurs back to Fairy Godfather. */
static int q_fairytale_i(void) {
    enum {
        Q = OSRS_QUEST_FAIRYTALE1,
        MARTIN = 5832, FRIZZY = 2684, ELSTAN = 2663, HESKEL = 2679, FAYETH = 2681, DREVEN = 2674,
        GODFATHER = 5850, NUFF = 2968, ZANDAR = 5841, MORTIFER = 1783, NATURE_SPIRIT = 944, TANGLEFOOT = 5848,
        SHED = 2406, GROTTO_DOOR = 3516, GROVE_IN = 11999, GROVE_OUT = 12004,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_lost_city());
    DV_TRY(home_teleport());
    DV_TRY(q_nature_spirit());

    /* Start with Martin, question 5 G.A.G. gardeners, report back to Martin -> stage 20. */
    DV_TRY(go(3078, 3258, 0, 2));
    DV_TRY(QTALK(MARTIN, "Ask about the quest.", "Anything I can help with?", "Yes."));
    DV_TRY(expect(qvar(Q) == 10, "Martin did not start Fairytale I"));
    static const struct { uint16_t npc; int x, y; } g[5] = {
        {FRIZZY, 3060, 3256}, {ELSTAN, 3053, 3308}, {HESKEL, 3001, 3373}, {FAYETH, 3193, 3233}, {DREVEN, 3181, 3359},
    };
    for (int k = 0; k < 5; k++) {
        DV_TRY(go(g[k].x, g[k].y, 0, 2));
        DV_TRY(QTALK(g[k].npc, "Are you a member of the Group of Advanced Gardeners?"));
    }
    DV_TRY(go(3078, 3258, 0, 2));
    DV_TRY(QTALK(MARTIN, "Ask about the quest."));
    DV_TRY(expect(qvar(Q) == 20, "Martin did not advance Fairytale I to 20"));

    /* Enter Zanaris -> Fairy Godfather (stage 30) -> Fairy Nuff (stage 40, symptoms list). */
    if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != O("dramen_staff")) DV_TRY(get(O("dramen_staff"), 1) && wear(O("dramen_staff")));
    DV_TRY(QLOC(SHED, 3202, 3169, 0, 1));
    UNTIL(AG->p.y > 4400, 15);
    DV_TRY(go(2446, 4429, 0, 2));
    DV_TRY(QTALK(GODFATHER, "Where's the Fairy Queen?"));
    DV_TRY(expect(qvar(Q) == 30, "Godfather did not advance Fairytale I to 30"));
    DV_TRY(go(2388, 4470, 0, 2));
    DV_TRY(QTALK(NUFF));
    DV_TRY(expect(qvar(Q) == 40 && held(O("fairy_symptoms_list")), "Fairy Nuff did not give symptoms list"));
    DV_TRY(home_teleport());

    /* Dark Wizards' Tower top floor -> Zandar Horfyre (stage 50). */
    DV_TRY(go(2905, 3334, 2, 2));
    DV_TRY(QTALK(ZANDAR));
    DV_TRY(expect(qvar(Q) == 50, "Zandar did not advance Fairytale I to 50"));

    /* Dig Draynor Manor grave -> Draynor skull -> Malignius Mortifer (stage 60 + 3-item roll). */
    DV_TRY(get(O("spade"), 1));
    DV_TRY(go(3105, 3384, 0, 0));
    DV_TRY(inv_op(O("spade"), 1) && qafter(QSEQ()));
    DV_TRY(expect(held(O("fairy_skull")), "Draynor skull not dug"));
    DV_TRY(go(2991, 3269, 0, 2));
    DV_TRY(QTALK(MORTIFER, "I need help with fighting a Tanglefoot."));
    OsrsQuestVarRef item1_ref = {OSRS_QUEST_DEFS[Q].progress.varp, 7, 11};
    int i1 = (int)osrs_quest_var_get(AG->quest, item1_ref);
    DV_TRY(expect(qvar(Q) == 60 && i1 >= 1 && i1 <= 29, "Malignius did not roll 3 items"));

    /* Gather the 3 rolled items + secateurs + Ghostspeak amulet -> Nature Spirit -> Magic secateurs (stage 70). */
    DV_TRY(bank_except(NULL));
    DV_TRY(ft1_get_item(i1) && ft1_get_item(i1 + 1) && ft1_get_item(i1 + 2));
    DV_TRY(get(O("secateurs"), 1));
    uint16_t amulet = O("amulet_of_ghostspeak");
    if (AG->worn.obj[osrs_obj_equip(amulet)->wearpos[0]] != amulet) {
        if (!held(amulet) && !banked(amulet)) DV_TRY(TALK(QN_FATHER_URHNEY, "I've lost the Amulet of Ghostspeak."));
        DV_TRY(get(amulet, 1) && wear(amulet));
    }
    DV_TRY(to_morytania());
    DV_TRY(QLOC(GROTTO_DOOR, 3440, 3337, 0, 1));
    UNTIL(AG->p.y > 9000 && AG->plane == 1, 20);
    uint32_t ns = WORLD_NONE32;
    for (int t = 0; t < 20 && (ns = owned_spawn(NATURE_SPIRIT)) == WORLD_NONE32; t++) tick();
    DV_TRY(expect(ns != WORLD_NONE32, "Nature Spirit did not appear in grotto"));
    DV_TRY(q_npc(ns, 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(qvar(Q) == 70 && held(O("fairy_enchanted_secateurs")), "Nature Spirit did not enchant secateurs"));
    DV_TRY(home_teleport());

    /* Gear up for Tanglefoot, enter Zanaris -> Shady Grove -> wield Magic secateurs -> kill Tanglefoot -> Queen's secateurs. */
    DV_TRY(bank_except(NULL));
    if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != O("dramen_staff")) DV_TRY(get(O("dramen_staff"), 1) && wear(O("dramen_staff")));
    DV_TRY(get(O("fairy_enchanted_secateurs"), 1));
    DV_TRY(get(O("shark"), 22));
    DV_TRY(QLOC(SHED, 3202, 3169, 0, 1));
    UNTIL(AG->p.y > 4400, 15);
    DV_TRY(wear(O("fairy_enchanted_secateurs")));
    DV_TRY(go(2400, 4379, 0, 1));
    DV_TRY(QLOC(GROVE_IN, 2399, 4379, 0, 1));
    UNTIL(AG->p.x <= 2396, 20);
    DV_TRY(go(2375, 4388, 0, 2));
    DV_TRY(kill_owned(TANGLEFOOT));
    DV_TRY(expect(qvar(Q) == 80, "Tanglefoot kill did not advance Fairytale I to 80"));
    DV_TRY(take(O("fairy_queen_secateurs"), 10));
    DV_TRY(expect(held(O("fairy_queen_secateurs")), "Queen's secateurs not picked up"));
    DV_TRY(go(2396, 4379, 0, 1));
    DV_TRY(QLOC(GROVE_OUT, 2397, 4379, 0, 1));
    UNTIL(AG->p.x >= 2400, 20);

    /* Return Queen's secateurs to Fairy Godfather -> quest complete! */
    DV_TRY(go(2446, 4429, 0, 2));
    DV_TRY(QTALK(GODFATHER));
    return qdone(Q) && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == O("fairy_enchanted_secateurs")
               ? 1
               : dv_fail("Fairytale I not done (progress %d)", qvar(Q));
}

/** Enter the Abyss from fresh: Rune Mysteries, Wilderness Mage of Zamorak -> Varrock Chaos Temple Mage (Scrying orb),
    real Rune Essence Mine teleports from 3 distinct mages (Aubury, Archmage Sedridor, Wizard Cromperty), return filled
    orb for 1,000 Runecraft XP + Abyssal book + Small pouch + Abyss unlock, then Abyss teleport -> outer-ring Passage ->
    Air rift -> craft Air runes from Small pouch essence. */
static int q_enter_the_abyss(void) {
    enum {
        Q = OSRS_QUEST_MINIQUEST_ENTERTHEABYSS,
        WILDY_MAGE = 3228,
        VARROCK_MAGE = 3229,
        AUBURY = 2886,
        SEDRIDOR = 5034,
        CROMPERTY = 5314,
        AIR_RIFT = 25378,
    };
    static const uint32_t MULTIS[12] = {26187, 26188, 26189, 26190, 26191, 26192, 26208, 26250, 26251, 26252, 26253, 26574};
    if (qdone(Q)) return 1;
    DV_TRY(q_rune_mysteries());

    /* Meet Wilderness Mage of Zamorak north of Edgeville (level 5 Wilderness). */
    nv_wilderness = 1;
    DV_TRY(QTALK(WILDY_MAGE, "Alright, I'll go."));
    DV_TRY(expect(qvar(Q) == 1, "Enter the Abyss did not start at Wilderness Mage"));
    DV_TRY(go(3088, 3516, 0, 2));
    nv_wilderness = 0;

    /* Meet Mage of Zamorak in Varrock Chaos Temple and accept the Scrying orb. */
    DV_TRY(QTALK(VARROCK_MAGE, "Where do you get your runes from?", "Maybe I could make it worth your while?",
                 "I did it so that I could then steal their secrets.", "Deal."));
    DV_TRY(expect(qvar(Q) == 2 && held(O("scrying_orb_empty")), "Varrock Mage did not give Scrying orb"));

    /* Charge Scrying orb by teleporting to the Rune Essence Mine from 3 distinct mages. */
    static const struct {
        uint16_t npc;
        int x, y;
    } mages[3] = {
        {AUBURY, 3253, 3401},
        {SEDRIDOR, 3105, 9572},
        {CROMPERTY, 2683, 3326},
    };
    for (int i = 0; i < 3; i++) {
        uint32_t s = spawn_near(mages[i].npc, mages[i].x, mages[i].y, 0);
        int tp = wso_teleporter(mages[i].npc);
        DV_TRY(go_npc(s));
        DV_TRY(click(npc_class(s, (int)SKILL_ESS_TELEPORTERS[tp].op)) || dv_fail("essence teleporter %u Teleport masked", mages[i].npc));
        UNTIL(cheb(AG->p.x, AG->p.y, SKILL_ESSENCE_MINE_X, SKILL_ESSENCE_MINE_Y) <= SKILL_ESSENCE_MINE_RADIUS, 25);
        DV_TRY(expect(cheb(AG->p.x, AG->p.y, SKILL_ESSENCE_MINE_X, SKILL_ESSENCE_MINE_Y) <= SKILL_ESSENCE_MINE_RADIUS,
                      "did not reach Rune Essence Mine"));
        WorldLoc portal = loc_near(SKILL_ESS_PORTALS[0], AG->p.x, AG->p.y, 0);
        DV_TRY(go_loc(portal, 1));
        DV_TRY(click(loc_class(portal, 1)) || dv_fail("essence mine portal masked"));
        UNTIL(cheb(AG->p.x, AG->p.y, mages[i].x, mages[i].y) < 30, 40);
    }
    DV_TRY(expect(held(O("scrying_orb_full")), "Scrying orb not full after 3 distinct teleports"));

    /* Hand filled orb to Varrock Mage -> complete miniquest. */
    uint32_t rc_before = AG->p.xp_tenths[OSRS_SKILL_RUNECRAFT];
    DV_TRY(QTALK(VARROCK_MAGE, "I'd better be off."));
    DV_TRY(expect(qdone(Q) && AG->p.xp_tenths[OSRS_SKILL_RUNECRAFT] >= rc_before + 10000 &&
                  held(O("rcu_instruction_book")) && held(O("rcu_pouch_small")) &&
                  world_quest_unlock_open(W, 0, OSRS_QUEST_UNLOCK_ABYSS),
                  "Enter the Abyss completion rewards or unlock missing"));

    /* Post-miniquest: prep combat HP + trout + pure essence, fill Small pouch, teleport to Abyss, take Passage -> Air rift -> craft Air runes. */
    DV_TRY(bank_all_but(NULL));
    close_modal();
    DV_TRY(train(OSRS_SKILL_DEFENCE, 25) && earn(2000));
    if (!held(O("rcu_pouch_small"))) DV_TRY(bank_withdraw_n(O("rcu_pouch_small"), 1));
    close_modal();
    DV_TRY(get(O("trout"), 12) && get(O("blankrune_high"), 5));
    DV_TRY(inv_op(O("rcu_pouch_small"), 1));
    UNTIL(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SMALL_ESSENCE_POUCH) == 3, 5);
    DV_TRY(expect(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SMALL_ESSENCE_POUCH) == 3, "Small pouch did not fill"));

    retaliate(0);
    nv_wilderness = 1;
    uint32_t wm = spawn_near(WILDY_MAGE, 3106, 3558, 0);
    DV_TRY(go_npc(wm));
    DV_TRY(click(npc_class(wm, 4)) || dv_fail("Wilderness Mage Teleport masked"));
    UNTIL(AG->p.x >= 3010 && AG->p.x <= 3070 && AG->p.y >= 4805 && AG->p.y <= 4860, 20);
    nv_wilderness = 0;
    DV_TRY(expect(AG->p.x >= 3010 && AG->p.x <= 3070 && AG->p.y >= 4805 && AG->p.y <= 4860 &&
                  AG->c.skull_until > W->tick && AG->p.current[OSRS_SKILL_PRAYER] == 0,
                  "did not enter Abyss skulled with 0 prayer"));

    uint32_t gen = osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_RCU_ABYSSAL_GENERATOR);
    uint32_t p_idx = (gen + 6) % 12;
    WorldLoc passage = loc_near(MULTIS[p_idx], WAB_OBS[p_idx].ox, WAB_OBS[p_idx].oy, 0);
    for (int tries = 0; tries < 6 && !(AG->p.x >= 3024 && AG->p.x <= 3054 && AG->p.y >= 4818 && AG->p.y <= 4846); tries++) {
        DV_TRY(go(WAB_OBS[p_idx].sx, WAB_OBS[p_idx].sy, 0, 2));
        DV_TRY(LOC_OP(passage, 1));
        UNTIL(AG->p.x >= 3024 && AG->p.x <= 3054 && AG->p.y >= 4818 && AG->p.y <= 4846, 20);
    }
    DV_TRY(expect(AG->p.x >= 3024 && AG->p.x <= 3054 && AG->p.y >= 4818 && AG->p.y <= 4846, "did not enter Abyss inner ring"));

    WorldLoc air_rift = loc_near(AIR_RIFT, 3041, 4831, 0);
    DV_TRY(go(3041, 4831, 0, 2));
    DV_TRY(LOC_OP(air_rift, 1));
    UNTIL(AG->p.x == 2841 && AG->p.y == 4830, 20);
    DV_TRY(expect(AG->p.x == 2841 && AG->p.y == 4830, "Air rift did not land at Air Altar"));

    DV_TRY(inv_op(O("rcu_pouch_small"), 3));
    UNTIL(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SMALL_ESSENCE_POUCH) == 0, 5);
    const WsoIndex* ox = W->skill->other->ix;
    WorldLoc altar = {.src = WORLD_NONE32};
    for (int k = 0; k < OA->n_loc; k++) {
        WorldLoc l = {OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
        if (ox->def_rc[l.def * WSO_RC_ROWS] != WORLD_NONE16) altar = l;
    }
    if (altar.src == WORLD_NONE32) return dv_fail("no air altar in view");
    DV_TRY(click(loc_class(altar, ox->def_rc_op[altar.def])) || dv_fail("Air altar Craft-rune masked"));
    UNTIL(!held(O("blankrune_high")), 30);
    return expect(held(O("airrune")) >= 5, "Air runes not crafted via Abyss");
}

static int ft2_hideout_trip(void) {
    enum { HOMEHUB = 29560, MINORHUB = 29495 };
    DV_TRY(QLOC(HOMEHUB, 2412, 4434, 0, 2, "A", "I", "R"));
    UNTIL(AG->p.x == 2700 && AG->p.y == 3247, 15);
    DV_TRY(QLOC(MINORHUB, 2700, 3247, 0, 2, "D", "L", "R"));
    UNTIL(AG->p.x == 2213 && AG->p.y == 3099, 15);
    DV_TRY(QLOC(MINORHUB, 2213, 3099, 0, 2, "D", "J", "Q"));
    DV_TRY(QLOC(MINORHUB, 2213, 3099, 0, 2, "A", "J", "S"));
    UNTIL(AG->p.x == 2328 && AG->p.y == 4426, 15);
    return AG->p.x == 2328 && AG->p.y == 4426 ? 1 : dv_fail("Hideout trip missed (%d,%d)", AG->p.x, AG->p.y);
}

/** Fairytale II - Cure a Queen from a fresh account: Fairytale I, Martin crop wait, ransacked grotto + Nuff's certificate + Cosmic Altar
    sign, Godfather Fairy Ring unlock (BEFORE 40/49/57 skill training!), Hideout via AIR->DLR->DJQ->AJS, train Thieving 40 / Farming 49 /
    Herblore 57 / melee 55, pickpocket Godfather for Queen's secateurs, Cosmic Plane (CKP) Star flower, Gorak Plane (DIR) Gorak claws,
    grind + brew Magic essence(3), cure Fairy Queen -> quest complete + Antique lamp. */
static int q_fairytale_ii(void) {
    enum {
        Q = OSRS_QUEST_FAIRYTALE2,
        MARTIN = 5832, GODFATHER = 5850, COORD = 5835, FIXIT = 1860, NUFF_HIDEOUT = 2969,
        COSMIC = 1835, STARFLOWER = 1857, GORAK = 1834,
        SHED = 2406, CERT_FLOOR = 16315, SIGN = 16307, HOMEHUB = 29560, MINORHUB = 29495, QUEEN_BED = 16316,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_fairytale_i());
    DV_TRY(home_teleport());

    /* Talk to Martin -> stage 10, wait 500 ticks, re-talk & start -> stage 20. */
    DV_TRY(go(3078, 3258, 0, 2));
    DV_TRY(QTALK(MARTIN, "Ask about the quest."));
    DV_TRY(expect(qvar(Q) == 10, "Martin did not set Fairytale II stage 10"));
    ticks(505);
    DV_TRY(QTALK(MARTIN, "Ask about the quest.", "Yes."));
    DV_TRY(expect(qvar(Q) == 20, "Martin did not start Fairytale II"));

    /* Enter Zanaris -> take + study Nuff's certificate -> read Cosmic Altar sign -> Godfather unlocks Fairy Rings (stage 40). */
    if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != O("dramen_staff")) DV_TRY(get(O("dramen_staff"), 1) && wear(O("dramen_staff")));
    DV_TRY(QLOC(SHED, 3202, 3169, 0, 1));
    UNTIL(AG->p.y > 4400, 15);
    DV_TRY(go(2388, 4471, 0, 1));
    DV_TRY(QLOC(CERT_FLOOR, 2389, 4471, 0, 1));
    DV_TRY(expect(qvar(Q) == 30 && held(O("fairytale2_nuffs_certificate")), "Nuff's certificate not taken"));
    DV_TRY(inv_op(O("fairytale2_nuffs_certificate"), 2) && qafter(QSEQ()));
    DV_TRY(go(2409, 4370, 0, 1));
    DV_TRY(QLOC(SIGN, 2409, 4369, 0, 1));
    DV_TRY(go(2446, 4429, 0, 2));
    DV_TRY(QTALK(GODFATHER, "Where is the Fairy Queen?", "Where could she have been taken to?", "Oh, okay then."));
    DV_TRY(expect(qvar(Q) == 40 && world_quest_unlock_open(W, (uint32_t)AI, OSRS_QUEST_UNLOCK_FAIRY_RINGS), "Godfather did not unlock Fairy Rings"));
    DV_TRY(go(2452, 4451, 0, 2) && QTALK(COORD, "The fairy rings."));
    DV_TRY(go(2410, 4434, 0, 2) && QTALK(FIXIT, "Why are you carrying that toolbox?"));

    /* Visit Fairy Resistance Hideout BEFORE training 40/49/57 skills (Fairy Rings unlocked early!). */
    DV_TRY(ft2_hideout_trip());
    DV_TRY(go(2355, 4455, 0, 2));
    DV_TRY(QTALK(NUFF_HIDEOUT));
    DV_TRY(expect(qvar(Q) == 45, "Fairy Nuff did not advance Fairytale II to 45"));
    DV_TRY(go(2328, 4426, 0, 1) && QLOC(MINORHUB, 2328, 4426, 0, 1));
    UNTIL(AG->p.x == 2412 && AG->p.y == 4434, 15);
    DV_TRY(home_teleport());

    /* Train quest skill reqs (Thieving 40, Farming 49, Herblore 57) and melee 55 for Gorak. */
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_THIEVING, 40));
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_FARMING, 49));
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_HERBLORE, 57));
    DV_TRY(bank_except(NULL));
    DV_TRY(prepare(55, "shark", 0));

    /* Load kit for pickpocketing Godfather, Star flower, Gorak, and brewing Magic essence. */
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    uint16_t wep = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    DV_TRY(get(O("dramen_staff"), 1) && wear(O("dramen_staff")));
    DV_TRY(get(O("fairytale2_nuffs_certificate"), 1));
    DV_TRY(get(O("vial_water"), 1) && get(O("pestle_and_mortar"), 1));
    DV_TRY(get(O("4dose2restore"), 2));
    while (held(O("4dose2restore")) > 2) DV_TRY(drop(O("4dose2restore")));
    DV_TRY(get(O("shark"), 15));
    while (held(O("shark")) > 15) DV_TRY(drop(O("shark")));

    /* Zanaris -> pickpocket Fairy Godfather -> Hideout -> hand Queen's secateurs to Fairy Nuff (stage 70). */
    DV_TRY(QLOC(SHED, 3202, 3169, 0, 1));
    UNTIL(AG->p.y > 4400, 15);
    DV_TRY(go(2446, 4429, 0, 2));
    uint32_t gf = spawn_near(GODFATHER, 2446, 4427, 0);
    for (int tries = 0; tries < 5 && qvar(Q) < 50; tries++) {
        DV_TRY(go_npc(gf));
        DV_TRY(q_npc(gf, 3, OSRS_OBJ_NONE, QSEQ()));
    }
    if (qvar(Q) != 50 || !held(O("fairy_queen_secateurs2")))
        return dv_fail("Godfather pickpocket failed (var %d msg %u free %d at %d,%d gf %d,%d)",
                       qvar(Q), AG->message, osrs_obj_inv_free_slots(&AG->inv), AG->p.x, AG->p.y, W->npcs[gf].x, W->npcs[gf].y);
    DV_TRY(ft2_hideout_trip());
    DV_TRY(go(2355, 4455, 0, 2));
    DV_TRY(QTALK(NUFF_HIDEOUT));
    DV_TRY(expect(qvar(Q) == 70, "Fairy Nuff did not advance Fairytale II to 70"));

    /* Cosmic Entity's Plane (CKP): pick Star flower. */
    DV_TRY(go(2328, 4426, 0, 1) && QLOC(MINORHUB, 2328, 4426, 0, 2, "C", "K", "P"));
    UNTIL(AG->p.x == 2075 && AG->p.y == 4848, 15);
    DV_TRY(go(2090, 4830, 0, 2) && QTALK(COSMIC, "I'm looking for a Star Flower."));
    uint32_t sf = owned_spawn(STARFLOWER);
    DV_TRY(expect(sf != WORLD_NONE32, "Starflower not spawned on Cosmic Plane"));
    DV_TRY(go(2080, 4844, 0, 1));
    int sfc = npc_class(sf, 1);
    for (int k = 0; k < 10 && !sfc; k++) tick(), sfc = npc_class(sf, 1);
    DV_TRY(expect(click(sfc), "Starflower Pick class masked"));
    UNTIL(held(O("fairytale2_flower_herbs")), 15);
    DV_TRY(expect(held(O("fairytale2_flower_herbs")), "Star flower not picked"));

    /* Gorak Plane (DIR): wield weapon, kill Gorak, loot Gorak claws, return to Zanaris immediately. */
    DV_TRY(go(2075, 4848, 0, 1) && QLOC(MINORHUB, 2075, 4848, 0, 2, "D", "I", "R"));
    UNTIL(AG->p.x == 3038 && AG->p.y == 5348, 15);
    if (wep != OSRS_OBJ_NONE && held(wep)) DV_TRY(wear(wep));
    DV_TRY(fight(spawn_near(GORAK, 3038, 5344, 0), 3000));
    DV_TRY(take(O("fairytale2_gorak_claws"), 20));
    DV_TRY(expect(held(O("fairytale2_gorak_claws")), "Gorak claws not looted"));
    DV_TRY(wear(O("dramen_staff")));
    DV_TRY(go(3038, 5348, 0, 1) && QLOC(MINORHUB, 3038, 5348, 0, 1));
    UNTIL(AG->p.x == 2412 && AG->p.y == 4434, 15);

    /* Restore Herblore/Cooking if Gorak drained them, then grind claws, mix Magic essence (unf), finish Magic essence(3). */
    while (AG->p.current[OSRS_SKILL_HERBLORE] < 57 || AG->p.current[OSRS_SKILL_COOKING] < 1) {
        static const char* const REST[4] = {"1dose2restore", "2dose2restore", "3dose2restore", "4dose2restore"};
        int s = -1;
        for (int k = 0; k < 4 && s < 0; k++) {
            int i = inv_slot(O(REST[k]));
            if (i >= 0 && mask()[WMASK_DRINK + 1 + i]) s = i;
        }
        if (s < 0) return dv_fail("Herblore drained to %u and no restore", AG->p.current[OSRS_SKILL_HERBLORE]);
        act[WHEAD_DRINK] = 1 + s;
        tick();
        ticks(3);
    }
    DV_TRY(sk_use_make(O("pestle_and_mortar"), O("fairytale2_gorak_claws"), O("fairytale2_ground_gorak_claws")));
    DV_TRY(sk_use_make(O("fairytale2_flower_herbs"), O("vial_water"), O("fairytale2_starflowervial")));
    DV_TRY(sk_use_make(O("fairytale2_ground_gorak_claws"), O("fairytale2_starflowervial"), O("3dosemagicess")));

    /* Hideout -> cure Fairy Queen -> quest complete! */
    DV_TRY(ft2_hideout_trip());
    DV_TRY(go(2351, 4456, 0, 1));
    DV_TRY(QUSE_LOC(O("3dosemagicess"), QUEEN_BED, 2351, 4457, 0));
    return qdone(Q) && held(O("twocats_rewardlamp")) ? 1 : dv_fail("Fairytale II not done (progress %d)", qvar(Q));
}

/* ---- Client of Kourend ---- */

/** Client of Kourend: X Marks the Spot for Veos's voyage to Port Piscarilius, start with Veos, attune feather to enchanted scroll,
    interview all five Kourend general store owners (Leenz, Regath, Munty, Jennifer, Horace), return to Veos for the mysterious orb,
    activate it at the Dark Altar, return to Veos for Kharedst's memoirs and two 500 XP antique lamps. */
static int q_client_of_kourend(void) {
    if (qdone(OSRS_QUEST_CLIENTOFKOUREND)) return 1;
    enum {
        Q = OSRS_QUEST_CLIENTOFKOUREND,
        LEENZ = 6986, HORACE = 6943, JENNIFER = 305, MUNTY = 7088, REGATH = 7056,
    };
    DV_TRY(q_x_marks_the_spot());
    DV_TRY(need("feather", 1));
    DV_TRY(NPC_OP(spawn_near(QN_VEOS_SARIM, 3054, 3245, 0), 3));
    UNTIL(cheb(AG->p.x, AG->p.y, 1824, 3691) <= 1, 20);
    DV_TRY(expect(cheb(AG->p.x, AG->p.y, 1824, 3691) <= 1, "Veos did not sail to Port Piscarilius"));

    DV_TRY(QTALK(QN_VEOS_PISCARILIUS, "Have you got any quests for me?", "Yes."));
    DV_TRY(expect(qvar(Q) == 1 && held(O("veos_scroll")), "Veos did not start Client of Kourend"));
    DV_TRY(use_held("feather", "veos_scroll"));
    DV_TRY(qafter(QSEQ()));
    DV_TRY(expect(held(O("veos_quill")), "feather did not attune to enchanted scroll"));

    DV_TRY(QTALK(LEENZ, "Can I ask you about Port Piscarilius?", "What is there to do in Port Piscarilius?"));
    DV_TRY(go(1717, 3727, 0, 0) && QLOC(28459, 1718, 3727, 0, 1));
    DV_TRY(QTALK(REGATH, "Can I ask you about Arceuus?", "What is there to do in Arceuus?"));
    DV_TRY(go(1718, 3727, 0, 0) && QLOC(28459, 1718, 3727, 0, 1));
    DV_TRY(go(1551, 3755, 0, 0) && QLOC(28479, 1551, 3754, 0, 1));
    DV_TRY(QTALK(MUNTY, "Can I ask you about Lovakengj?", "What is there to do in Lovakengj?"));
    DV_TRY(go(1551, 3754, 0, 0) && QLOC(28479, 1551, 3754, 0, 1));
    DV_TRY(QTALK(JENNIFER, "Can I ask you about Shayzien?", "What is there to do in Shayzien?"));
    DV_TRY(QTALK(HORACE, "Can I ask you about Hosidius?", "What is there to do in Hosidius?"));
    DV_TRY(expect(qvar(Q) == 2, "Client of Kourend did not advance to stage 2 after all 5 shopkeepers"));

    DV_TRY(QTALK(QN_VEOS_PISCARILIUS, "Let's talk about your client..."));
    DV_TRY(expect(qvar(Q) == 5 && held(O("veos_orb")), "Veos did not hand over the mysterious orb"));

    DV_TRY(go(1715, 3880, 0, 1));
    DV_TRY(inv_op(O("veos_orb"), 1) && qafter(QSEQ()));
    DV_TRY(expect(qvar(Q) == 6, "mysterious orb did not activate at the Dark Altar"));

    DV_TRY(QTALK(QN_VEOS_PISCARILIUS, "Let's talk about your client..."));
    return qdone(Q) && held(O("veos_kharedsts_memoirs")) && held(O("veos_lamp")) == 2
               ? 1
               : dv_fail("Client of Kourend not done (progress %d, memoirs %u, lamps %u)",
                         qvar(Q), held(O("veos_kharedsts_memoirs")), held(O("veos_lamp")));
}

/* ---- Bone Voyage ---- */

static int q_dig_site(void);

/** Bone Voyage: The Dig Site and X Marks the Spot (for Hosidius voyage), Curator Haig Halen, Barge foreman, Varrock Sawmill proposal
    signed by Berry at the Woodcutting Guild gate, agreement back to Sawmill and Foreman, Lead Navigator on barge, Jack Seagull at
    Rusty Anchor Inn, Odd Old Man bone charm and Apothecary Potion of Sealegs (2 vodka + marrentill potion unf), steer barge to Fossil
    Island, then verify Fossil Island camp <-> Digsite Barge round-trip transport. */
static int q_bone_voyage(void) {
    if (qdone(OSRS_QUEST_BONEVOYAGE)) return 1;
    enum {
        Q = OSRS_QUEST_BONEVOYAGE,
        CURATOR = 5214, FOREMAN = 1938, SAWMILL = 3101,
        BARGE_GUARD_PORT = 7767, BARGE_GUARD_BARGE = 7768,
        LEAD_NAV = 7819, JR_NAV = 7820,
        JACK_SEAGULL = 1335, ODD_OLD_MAN = 1259,
        LOC_WC_GATEL = 28851, LOC_ROWBOAT_CAMP = 30914,
    };
    DV_TRY(q_x_marks_the_spot());
    DV_TRY(q_dig_site());
    DV_TRY(stash());
    DV_TRY(need("vodka", 2) && need("vial_water", 1) && need("marentill", 1));
    DV_TRY(sk_use_make(O("marentill"), O("vial_water"), O("marrentillvial")));

    DV_TRY(go(3257, 3449, 0, 1) && QTALK(CURATOR, "Have you any interesting news?", "Yes."));
    DV_TRY(expect(qvar(Q) == 10, "Curator did not start Bone Voyage"));

    DV_TRY(QTALK(FOREMAN));
    DV_TRY(expect(qvar(Q) == 15, "Barge foreman did not send player to sawmill"));

    DV_TRY(go(3302, 3491, 0, 1));
    DV_TRY(q_npc(spawn_near(SAWMILL, 3302, 3492, 0), 1, OSRS_OBJ_NONE, QSEQ("I'm here on behalf of the museum archaeological team.")));
    DV_TRY(expect(held(O("fossilquest_sawmill_proposal")), "Varrock sawmill operator did not give proposal"));

    /* Sail to Kourend via Veos, get proposal signed by Berry at the Woodcutting Guild gate, sail back to Port Sarim. */
    DV_TRY(NPC_OP(spawn_near(QN_VEOS_SARIM, 3054, 3245, 0), 3));
    UNTIL(cheb(AG->p.x, AG->p.y, 1824, 3691) <= 1, 20);
    DV_TRY(go(1658, 3505, 0, 0) && QLOC(LOC_WC_GATEL, 1657, 3505, 0, 1));
    DV_TRY(expect(qvar(Q) == 20 && held(O("fossilquest_sawmill_agreement")), "Berry did not sign sawmill proposal"));

    DV_TRY(NPC_OP(spawn_near(QN_VEOS_PISCARILIUS, 1825, 3691, 0), 3));
    UNTIL(cheb(AG->p.x, AG->p.y, 3055, 3245) <= 1, 20);
    DV_TRY(go(3302, 3491, 0, 1));
    DV_TRY(q_npc(spawn_near(SAWMILL, 3302, 3492, 0), 1, OSRS_OBJ_NONE, QSEQ("I'm here on behalf of the museum archaeological team.")));
    DV_TRY(expect(qvar(Q) == 22, "Varrock sawmill did not accept signed agreement"));

    DV_TRY(QTALK(FOREMAN));
    DV_TRY(expect(qvar(Q) == 23, "Barge foreman did not ready the barge"));

    uint32_t port_guard = spawn_near(BARGE_GUARD_PORT, 3362, 3446, 0);
    uint32_t barge_guard = spawn_near(BARGE_GUARD_BARGE, 3362, 3451, 1);
    uint32_t lead_dig = spawn_near(LEAD_NAV, 3363, 3454, 1);
    uint32_t jr_dig = spawn_near(JR_NAV, 3363, 3453, 1);
    uint32_t jr_sea = spawn_near(JR_NAV, 1820, 4762, 1);
    uint32_t jr_fossil = spawn_near(JR_NAV, 3723, 3785, 1);

    DV_TRY(go(3362, 3445, 0, 0) && q_npc(port_guard, 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->plane == 1, 15);
    DV_TRY(expect(AG->plane == 1, "failed to embark Digsite barge"));

    DV_TRY(q_npc(lead_dig, 1, OSRS_OBJ_NONE, QSEQ("Yep, that would be me.", "I'm aware, no need to tell me about them.")));
    DV_TRY(expect(qvar(Q) == 25, "Lead Navigator did not mention curse"));

    DV_TRY(q_npc(barge_guard, 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->plane == 0, 15);

    DV_TRY(QTALK(JACK_SEAGULL, "Ever made any cursed voyages?"));
    DV_TRY(expect(qvar(Q) == 30, "Jack Seagull did not advance Bone Voyage to 30"));

    DV_TRY(go(3362, 3445, 0, 0) && q_npc(port_guard, 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->plane == 1, 15);
    DV_TRY(q_npc(lead_dig, 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(qvar(Q) == 35, "Lead Navigator did not ask for potion and bone charm"));

    DV_TRY(q_npc(barge_guard, 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->plane == 0, 15);

    DV_TRY(QTALK(ODD_OLD_MAN, "Talk about lucky charms.", "I'm making a cursed voyage."));
    DV_TRY(expect(held(O("fossilquest_bone_charm")), "Odd Old Man did not give Bone charm"));

    DV_TRY(QTALK(QN_APOTHECARY, "Talk about something else.", "Talk about Bone Voyage."));
    DV_TRY(expect(held(O("fossilquest_potion")), "Apothecary did not brew Potion of Sealegs"));

    DV_TRY(go(3362, 3445, 0, 0) && q_npc(port_guard, 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->plane == 1, 15);
    DV_TRY(q_npc(lead_dig, 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(q_npc(jr_dig, 1, OSRS_OBJ_NONE, QSEQ("I'm ready, let's go.")));
    UNTIL(AG->p.x == 1821 && AG->p.y == 4762 && AG->plane == 1, 20);
    DV_TRY(expect(qvar(Q) == 45, "did not set sail onto sea barge"));

    DV_TRY(q_npc(jr_sea, 1, OSRS_OBJ_NONE, QSEQ("Steer right to bring the bow back North.", "Steer left to bring the bow back North.", "Hoist full sails and hold steady!")));
    UNTIL(qdone(Q), 20);
    DV_TRY(expect(qdone(Q) && held(O("fossil_note_book")), "Bone Voyage did not complete on arrival"));

    /* Verify post-quest Digsite Barge <-> Fossil Island transport works end-to-end. */
    DV_TRY(q_npc(jr_fossil, 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x == 3724 && AG->p.y == 3807 && AG->plane == 0, 20);
    DV_TRY(expect(AG->p.x == 3724 && AG->p.y == 3807 && AG->plane == 0, "did not land at Fossil Island camp"));

    DV_TRY(QLOC(LOC_ROWBOAT_CAMP, 3723, 3805, 0, 1, "Row to the Digsite"));
    UNTIL(AG->p.x == 3362 && AG->p.y == 3445 && AG->plane == 0, 20);
    DV_TRY(expect(AG->p.x == 3362 && AG->p.y == 3445 && AG->plane == 0, "rowboat did not return to Digsite"));

    DV_TRY(q_npc(port_guard, 4, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x == 3724 && AG->p.y == 3807 && AG->plane == 0, 20);
    return AG->p.x == 3724 && AG->p.y == 3807 && AG->plane == 0 ? 1 : dv_fail("Quick-Travel did not reach Fossil Island");
}

/* ---- Desert chain: Icthlarin's Little Helper -> Contact! -> Beneath Cursed Sands ---- */

/** Enters the Kharidian Desert south through Shantay Pass (needs shantay_pass held). */
static int desert_pass_south(void) {
    if (AG->p.y <= 3115) return 1;
    DV_TRY(go(3304, 3117, 0, 1));
    DV_TRY(QLOC(4031, 3304, 3116, 0, 1, "Yeah, that poster doesn't scare me!"));
    UNTIL(AG->p.y <= 3115, 20);
    return expect(AG->p.y <= 3115, "Shantay Pass did not cross south");
}

/** Talks to npc spawn i from the current tile (for AP-range NPCs across obstacles, e.g. Maisa across the chasm). */
static int q_talk_from_here(uint32_t i, const char* const* seq, int n) {
    int c = npc_class(i, 1);
    for (int k = 0; k < 10 && !c; k++) tick(), c = npc_class(i, 1);
    if (!click(c)) return dv_fail("npc spawn %u Talk-to masked from here", i);
    return qafter(seq, n);
}

/** Drops surplus copies of unstackable obj above max (dv_get uses WE_AMT_ALL when withdrawing > 1 from bank). */
static int cap_held(uint16_t o, uint32_t max) {
    while (held(o) > max) DV_TRY(drop(o));
    return 1;
}

/** Drinks a dose of superantipoison if poisoned. */
static void cure_superanti(void) {
    if (AG->c.toxin == WORLD_TOXIN_NONE) return;
    static const char* const pots[4] = {"4dose2antipoison", "3dose2antipoison", "2dose2antipoison", "1dose2antipoison"};
    for (int k = 0; k < 4; k++) {
        int s = inv_slot(O(pots[k]));
        if (s >= 0) {
            UNTIL(mask()[WMASK_DRINK + 1 + s], 10);
            if (mask()[WMASK_DRINK + 1 + s]) act[WHEAD_DRINK] = 1 + s, tick();
            return;
        }
    }
}

/** Kills owned npc with prayer pray (-1 for none), restoring prayer automatically via world_drive upkeep. */
static int kill_owned_pray(uint16_t npc, int pray) {
    uint32_t i = WORLD_NONE32;
    for (int t = 0; t < 20 && (i = owned_spawn(npc)) == WORLD_NONE32; t++) tick();
    if (i == WORLD_NONE32) return dv_fail("owned npc %u never appeared", npc);
    dv_prayer = pray;
    int ok = fight(i, 6000);
    dv_prayer = -1;
    return ok;
}

static uint16_t owned_kitten(void) {
    static const char* const names[] = {"kittenobject", "kittenobject_light", "kittenobject_brown",
                                        "kittenobject_black", "kittenobject_browngrey", "kittenobject_bluegrey"};
    uint16_t bank = OSRS_OBJ_NONE;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        uint16_t obj = O(names[i]);
        if (held(obj)) return obj;
        if (bank == OSRS_OBJ_NONE && banked(obj)) bank = obj;
    }
    return bank;
}

static int q_icthlarins_little_helper(void) {
    const int Q = OSRS_QUEST_ICTHLARINSLITTLEHELPER;
    if (qdone(Q)) return 1;
    enum {
        WANDERER = 6187, SPHINX = 4209, HIPRIEST = 6192, EMBALMER = 4202, RAETUL = 4204, CARPENTER = 4203,
        HET = 4195, POSSESSED_PRIEST = 4210, CEREMONY_PRIEST = 11603,
        LOC_PYR_DOOR = 6614, LOC_LADDER = 6645, LOC_PIT_N = 6632, LOC_PIT_S = 6633,
        LOC_WEST_DOOR = 44059, LOC_EAST_DOOR = 44060, LOC_POT_LIVER = 6634, LOC_SARC = 44600,
    };

    DV_TRY(q_gertrudes_cat());
    DV_TRY(bank_except(NULL));
    DV_TRY(prepare(45, "shark", 0));

    /* Load complete ILH kit: kitten, supplies, combat gear, waterskins, sharks. */
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    uint16_t cat = owned_kitten();
    DV_TRY(expect(cat != OSRS_OBJ_NONE, "no kitten from Gertrude's Cat") && get(cat, 1));
    DV_TRY(get(O("shantay_pass"), 1));
    DV_TRY(get(O("tinderbox"), 1));
    DV_TRY(get(O("water_skin4"), 4));
    DV_TRY(get(O("willow_logs"), 1));
    DV_TRY(get(O("ics_little_sap_bucket"), 1));
    DV_TRY(get(O("slayer_bag_of_salt"), 1));
    DV_TRY(earn(200));
    DV_TRY(get(O("shark"), 12));

    /* Shantay Pass -> Wanderer -> wake up inside Sophanem. */
    DV_TRY(desert_pass_south());
    DV_TRY(go(3315, 2849, 0, 2));
    DV_TRY(QTALK(WANDERER, "Why? What's your problem with it?", "Ok I'll get your supplies."));
    DV_TRY(expect(qvar(Q) == 1, "Wanderer did not start ILH"));
    DV_TRY(QTALK(WANDERER, "Yes. I have them all here."));
    DV_TRY(expect(qvar(Q) == 2 && AG->p.y < 2805, "Wanderer did not move agent into Sophanem"));

    /* 1st flashback: Pyramid -> Pit -> West Door puzzle -> Exit -> Sphinx -> High Priest. */
    DV_TRY(QLOC(LOC_PYR_DOOR, 3294, 2778, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(3292, 9193, 0, 1) && QLOC(LOC_PIT_N, 3292, 9194, 0, 2));
    DV_TRY(go(3280, 9200, 0, 1) && QLOC(LOC_WEST_DOOR, 3280, 9199, 0, 1, "Align the tiles to unlock the door."));
    DV_TRY(expect(qvar(Q) == 6, "ILH west puzzle did not advance to 6"));
    DV_TRY(QLOC(LOC_WEST_DOOR, 3280, 9199, 0, 1));
    DV_TRY(go(3292, 9198, 0, 1) && QLOC(LOC_PIT_S, 3292, 9196, 0, 2));
    DV_TRY(go(3277, 9173, 0, 1) && QLOC(LOC_LADDER, 3277, 9172, 0, 1));
    UNTIL(AG->p.y < 3000, 15);

    DV_TRY(go(3300, 2784, 0, 2) && QTALK(SPHINX, "I need help.", "Okay, that sounds fair.", "9.", "Totally positive."));
    DV_TRY(expect(qvar(Q) == 8 && held(O("ics_little_sphinxstatue")), "Sphinx riddle did not give token"));
    DV_TRY(go(3281, 2772, 0, 2) && QTALK(HIPRIEST));
    DV_TRY(expect(qvar(Q) == 10, "High Priest did not advance ILH to 10"));

    /* 2nd flashback: Pyramid -> Pit -> West room -> Take Het jar -> Kill Apparition -> Pit S & N -> Return jar -> Exit. */
    DV_TRY(go(3294, 2780, 0, 1) && QLOC(LOC_PYR_DOOR, 3294, 2778, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(3292, 9193, 0, 1) && QLOC(LOC_PIT_N, 3292, 9194, 0, 2));
    DV_TRY(expect(qvar(Q) == 11, "ILH 2nd flashback did not advance to 11"));
    DV_TRY(go(3280, 9200, 0, 1) && QLOC(LOC_WEST_DOOR, 3280, 9199, 0, 1));
    DV_TRY(go(3285, 9194, 0, 1) && QLOC(LOC_POT_LIVER, 3286, 9194, 0, 1));
    DV_TRY(kill_owned_pray(HET, -1));
    DV_TRY(expect(qvar(Q) == 12, "Apparition kill did not advance ILH to 12"));
    DV_TRY(go(3280, 9198, 0, 1) && QLOC(LOC_WEST_DOOR, 3280, 9199, 0, 1));
    DV_TRY(go(3292, 9198, 0, 1) && QLOC(LOC_PIT_S, 3292, 9196, 0, 2));
    DV_TRY(QLOC(LOC_PIT_N, 3292, 9194, 0, 2));
    DV_TRY(expect(qvar(Q) == 14, "ILH pit bounce did not advance to 14"));
    DV_TRY(go(3280, 9200, 0, 1) && QLOC(LOC_WEST_DOOR, 3280, 9199, 0, 1));
    DV_TRY(go(3280, 9192, 0, 1) && QUSE_LOC(O("ics_little_canopic_jar_liver"), LOC_SARC, 3280, 9191, 0));
    DV_TRY(expect(qvar(Q) == 15, "ILH jar return did not advance to 15"));
    DV_TRY(go(3280, 9198, 0, 1) && QLOC(LOC_WEST_DOOR, 3280, 9199, 0, 1));
    DV_TRY(go(3292, 9198, 0, 1) && QLOC(LOC_PIT_S, 3292, 9196, 0, 2));
    DV_TRY(go(3277, 9173, 0, 1) && QLOC(LOC_LADDER, 3277, 9172, 0, 1));
    UNTIL(AG->p.y < 3000, 15);

    /* Ceremony prep: High Priest -> Embalmer -> Raetul -> Embalmer -> Carpenter. */
    DV_TRY(go(3281, 2772, 0, 2) && QTALK(HIPRIEST, "Sure, no problem."));
    DV_TRY(expect(qvar(Q) == 16, "High Priest did not start ceremony prep"));
    DV_TRY(go(3287, 2755, 0, 2) && QTALK(EMBALMER));
    DV_TRY(go(3311, 2787, 0, 2) && QTALK(RAETUL, "Buy linen for 30 coins."));
    DV_TRY(expect(held(O("ics_little_linen")), "Raetul did not sell linen"));
    DV_TRY(go(3287, 2755, 0, 2) && QTALK(EMBALMER));
    DV_TRY(go(3313, 2771, 0, 2) && QTALK(CARPENTER));
    DV_TRY(expect(qvar(Q) == 18 && held(O("ics_little_holy_symbol")), "Carpenter did not advance ILH to 18"));

    /* 3rd flashback: Pyramid -> Pit -> East room -> Symbol on sarcophagus -> Pit S & N -> Possessed Priest -> Ceremony Priest -> Finish! */
    DV_TRY(go(3294, 2780, 0, 1) && QLOC(LOC_PYR_DOOR, 3294, 2778, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(3292, 9193, 0, 1) && QLOC(LOC_PIT_N, 3292, 9194, 0, 2));
    DV_TRY(go(3306, 9200, 0, 1) && QLOC(LOC_EAST_DOOR, 3306, 9199, 0, 1));
    DV_TRY(go(3305, 9192, 0, 1) && QUSE_LOC(O("ics_little_holy_symbol"), LOC_SARC, 3305, 9191, 0));
    DV_TRY(expect(qvar(Q) == 20, "ILH symbol placement did not advance to 20"));
    DV_TRY(go(3306, 9198, 0, 1) && QLOC(LOC_EAST_DOOR, 3306, 9199, 0, 1));
    DV_TRY(go(3292, 9198, 0, 1) && QLOC(LOC_PIT_S, 3292, 9196, 0, 2));
    DV_TRY(QLOC(LOC_PIT_N, 3292, 9194, 0, 2));
    DV_TRY(expect(qvar(Q) == 22, "ILH 3rd pit bounce did not advance to 22"));
    DV_TRY(go(3306, 9200, 0, 1) && QLOC(LOC_EAST_DOOR, 3306, 9199, 0, 1));
    DV_TRY(kill_owned_pray(POSSESSED_PRIEST, -1));
    DV_TRY(expect(qvar(Q) == 23, "Possessed Priest kill did not advance ILH to 23"));
    uint32_t cp = owned_spawn(CEREMONY_PRIEST);
    DV_TRY(expect(cp != WORLD_NONE32, "Ceremony High Priest did not spawn"));
    DV_TRY(q_talk_from_here(cp, QSEQ()));
    DV_TRY(expect(qvar(Q) == 25, "Ceremony High Priest did not advance ILH to 25"));
    DV_TRY(go(3306, 9198, 0, 1) && QLOC(LOC_EAST_DOOR, 3306, 9199, 0, 1));
    DV_TRY(go(3292, 9198, 0, 1) && QLOC(LOC_PIT_S, 3292, 9196, 0, 2));
    DV_TRY(go(3277, 9173, 0, 1) && QLOC(LOC_LADDER, 3277, 9172, 0, 1));
    UNTIL(AG->p.y < 3000, 15);

    DV_TRY(go(3281, 2772, 0, 2) && QTALK(HIPRIEST));
    return qdone(Q) && held(O("ics_little_amulet_of_catspeak")) ? 1 : dv_fail("ILH not done (progress %d)", qvar(Q));
}

/** Enters Sophanem through the northern gate from outside (retries if a jackal or desert heat interrupts). */
static int sophanem_enter_north(void) {
    if (AG->p.x >= 3272 && AG->p.x <= 3322 && AG->p.y >= 2750 && AG->p.y <= 2809) return 1;
    DV_TRY(desert_pass_south());
    for (int k = 0; k < 5 && AG->p.y > 2809; k++) {
        DV_TRY(go(3283, 2810, 0, 0));
        DV_TRY(QLOC(44036, 3283, 2809, 0, 1));
        UNTIL(AG->p.y <= 2809, 20);
    }
    return expect(AG->p.y <= 2809, "Sophanem north gate did not let agent in");
}

/** Passes through Sophanem SE gate (out=1: west->east; out=0: east->west). */
static int sophanem_gate_se(int out) {
    for (int k = 0; k < 4; k++) {
        if (out ? AG->p.x >= 3323 : AG->p.x <= 3322) return 1;
        DV_TRY(go(out ? 3321 : 3324, 2761, 0, 1));
        DV_TRY(QLOC(44040, 3322, 2761, 0, 1));
        UNTIL(out ? AG->p.x >= 3323 : AG->p.x <= 3322, 15);
    }
    return expect(out ? AG->p.x >= 3323 : AG->p.x <= 3322, "Sophanem SE gate did not pass");
}

static int q_contact(void) {
    const int Q = OSRS_QUEST_CONTACT;
    if (qdone(Q)) return 1;
    enum {
        HIPRIEST = 6192, JEX = 3875, MAISA = 6164, OSMAN_AK = 4286, OSMAN_DESERT = 6166, OSMAN_CAVE = 11567,
        GIANT_SCARAB = 797,
        LOC_ARCH = 6588, LOC_TRAPDOOR = 20275, LOC_BANK_UP = 20277, LOC_BANK_DOWN = 20278,
        LOC_MAZE_UP = 20281, LOC_BOSS_DOWN = 20287, LOC_BOSS_UP = 20286, LOC_KALEEF = 44597,
    };

    DV_TRY(q_prince_ali_rescue());
    DV_TRY(q_icthlarins_little_helper());
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(dt_prayer(43));
    DV_TRY(bank_except(NULL));
    DV_TRY(prepare(60, "shark", 0));

    /* Trip 1: High Priest -> Jex -> Dungeon -> Kaleef -> Parchment -> Maisa. */
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    DV_TRY(get(O("shantay_pass"), 1));
    DV_TRY(get(O("water_skin4"), 3));
    DV_TRY(get(O("4doseprayerrestore"), 3));
    DV_TRY(get(O("shark"), 12));

    DV_TRY(sophanem_enter_north());
    DV_TRY(go(3281, 2772, 0, 2) && QTALK(HIPRIEST, "Sounds like a quest for me; I can't turn that down!", "Is there any way into Menaphos from below?"));
    DV_TRY(expect(qvar(Q) == 20, "High Priest did not start Contact!"));
    DV_TRY(go(3306, 2800, 0, 2) && QTALK(JEX, "Better get down there."));
    DV_TRY(expect(qvar(Q) == 30, "Jex did not advance Contact! to 30"));

    DV_TRY(go(3307, 2799, 0, 1) && QLOC(LOC_ARCH, 3308, 2799, 0, 1));
    DV_TRY(go(3315, 2796, 0, 1) && QLOC(LOC_TRAPDOOR, 3315, 2797, 0, 1));
    UNTIL(AG->p.y > 5000, 15);
    DV_TRY(go(2800, 5160, 0, 1) && QLOC(LOC_BANK_DOWN, 2800, 5159, 0, 1));
    UNTIL(AG->plane == 2, 15);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(2116, 4364, 2, 1) && QLOC(LOC_BOSS_DOWN, 2116, 4365, 2, 1));
    dv_prayer = -1;
    UNTIL(AG->plane == 0 && AG->p.x > 2240, 15);

    DV_TRY(go(2284, 4314, 0, 1) && QLOC(LOC_KALEEF, 2284, 4315, 0, 1));
    DV_TRY(expect(qvar(Q) == 40 && held(O("contact_kaleef_scroll")), "Kaleef did not give parchment"));
    DV_TRY(inv_op(O("contact_kaleef_scroll"), 1) && qafter(QSEQ()));
    DV_TRY(expect(qvar(Q) == 50, "Reading parchment did not advance Contact! to 50"));

    DV_TRY(go(2264, 4317, 0, 0));
    DV_TRY(q_talk_from_here(spawn_near(MAISA, 2258, 4317, 0), QSEQ("Draynor Village", "Leela")));
    DV_TRY(expect(qvar(Q) == 60, "Maisa quiz did not advance Contact! to 60"));

    /* Trip 2: Osman in Al Kharid -> Osman outside Sophanem -> Giant Scarab -> Osman in cave -> High Priest! */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    DV_TRY(get(O("shantay_pass"), 1));
    DV_TRY(get(O("water_skin4"), 3));
    DV_TRY(get(O("4dose2antipoison"), 1));
    DV_TRY(get(O("4doseprayerrestore"), 4));
    DV_TRY(get(O("shark"), 15));

    DV_TRY(go(3293, 3180, 0, 2) && QTALK(OSMAN_AK, "I want to talk to you about Sophanem", "It would drive a wedge between the Menaphite cities."));
    DV_TRY(expect(qvar(Q) == 70, "Osman in Al Kharid did not advance Contact! to 70"));

    DV_TRY(desert_pass_south());
    DV_TRY(go(3289, 2818, 0, 2) && QTALK(OSMAN_DESERT, "I know of a secret entrance to the north."));
    DV_TRY(expect(qvar(Q) == 90, "Osman outside Sophanem did not advance Contact! to 90"));

    DV_TRY(sophanem_enter_north());
    DV_TRY(go(3307, 2799, 0, 1) && QLOC(LOC_ARCH, 3308, 2799, 0, 1));
    DV_TRY(go(3315, 2796, 0, 1) && QLOC(LOC_TRAPDOOR, 3315, 2797, 0, 1));
    UNTIL(AG->p.y > 5000, 15);
    DV_TRY(go(2800, 5160, 0, 1) && QLOC(LOC_BANK_DOWN, 2800, 5159, 0, 1));
    UNTIL(AG->plane == 2, 15);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(2116, 4364, 2, 1) && QLOC(LOC_BOSS_DOWN, 2116, 4365, 2, 1));
    UNTIL(AG->plane == 0 && AG->p.x > 2240, 15);

    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MISSILES;
    {
        int s = inv_slot(O("4dose2antipoison"));
        if (s >= 0) {
            UNTIL(mask()[WMASK_DRINK + 1 + s], 10);
            if (mask()[WMASK_DRINK + 1 + s]) act[WHEAD_DRINK] = 1 + s, tick();
        }
    }
    DV_TRY(go(2284, 4314, 0, 1));
    DV_TRY(kill_owned_pray(GIANT_SCARAB, OSRS_PRAYER_PROTECT_FROM_MISSILES));
    cure_superanti();
    DV_TRY(expect(qvar(Q) == 110, "Giant Scarab kill did not advance Contact! to 110"));

    DV_TRY(go(2272, 4319, 0, 2) && QTALK(OSMAN_CAVE));
    DV_TRY(expect(qvar(Q) == 120 && held(O("contact_keris")), "Osman in cave did not give Keris"));

    DV_TRY(go(2296, 4297, 0, 1) && QLOC(LOC_BOSS_UP, 2297, 4297, 0, 1));
    UNTIL(AG->plane == 2, 15);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(2166, 4409, 2, 1) && QLOC(LOC_MAZE_UP, 2166, 4410, 2, 1));
    dv_prayer = -1;
    UNTIL(AG->plane == 0 && AG->p.y > 5000, 15);
    DV_TRY(go(2799, 5160, 0, 1) && QLOC(LOC_BANK_UP, 2799, 5159, 0, 1));
    UNTIL(AG->p.y < 3000, 15);
    DV_TRY(go(3309, 2799, 0, 1) && QLOC(LOC_ARCH, 3308, 2799, 0, 1));

    DV_TRY(go(3281, 2772, 0, 2) && QTALK(HIPRIEST));
    cure_superanti();
    return qdone(Q) && held(O("contact_lantern")) ? 1 : dv_fail("Contact! not done (progress %d)", qvar(Q));
}

static int q_beneath_cursed_sands(void) {
    const int Q = OSRS_QUEST_BENEATHCURSEDSANDS;
    if (qdone(Q)) return 1;
    enum {
        JAMILA = 3892, MAISA_CAMP = 3885, MAISA_NECRO = 3886, MAISA_SOPH = 4191,
        GUARD1 = 4281, HEAD_GUARD = 11529, SCARAB_MAGE = 11508, MEHHAR = 4200,
        CHAMPION = 11483, SCABARAS_PRIEST = 11480, ZAHUR = 4753, HIPRIEST = 6192, AKH = 11492,
        LOC_GATE_SE = 44040, LOC_RUBBLE = 44595, LOC_TOA = 44596,
        LOC_ULLEK_UP = 44113, LOC_ULLEK_DOWN = 44111,
        LOC_FURNACE = 2883, LOC_WELL = 6630, LOC_PILLAR = 6579, LOC_TOMB_IN = 6643, LOC_TOMB_OUT = 43955,
        LOC_STAIRS_DOWN = 43959, LOC_STAIRS_UP = 43957,
        LOC_DOOR_LO_OUT = 43961, LOC_DOOR_LO_IN = 43962,
        LOC_EMBLEM_PLQ = 20392, LOC_RIDDLE_PLQ = 20391,
        LOC_URN1 = 44587, LOC_URN2 = 44588, LOC_URN3 = 44589, LOC_URN4 = 44590,
        LOC_WALL_LEVER = 20288, LOC_KEY_URN = 44591,
        LOC_UPPER_DOOR = 43960, LOC_PRIEST_DOOR = 43963,
        LOC_STEP_STONE = 43988, LOC_LILY = 44593, LOC_CHEM = 44594,
    };

    DV_TRY(q_contact());
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(dt_prayer(60));
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_AGILITY, 62));
    DV_TRY(bank_except(NULL) && earn(60000));
    DV_TRY(train(OSRS_SKILL_FIREMAKING, 55));
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_CRAFTING, 27));
    DV_TRY(ld_train_crafting(55));
    DV_TRY(bank_except(NULL));
    DV_TRY(prepare(65, "shark", 0));

    /* Part 1 & 2: Jamila -> Necropolis (Head Guard) -> Ruins of Ullek -> Scabaras Dungeon (Champion + Scabaras High Priest). */
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    DV_TRY(get(O("shantay_pass"), 1) && cap_held(O("shantay_pass"), 1));
    DV_TRY(get(O("water_skin4"), 2) && cap_held(O("water_skin4"), 2));
    DV_TRY(get(O("coal"), 1) && cap_held(O("coal"), 1));
    DV_TRY(get(O("tinderbox"), 1));
    DV_TRY(get(O("spade"), 1));
    DV_TRY(get(O("iron_bar"), 1) && cap_held(O("iron_bar"), 1));
    DV_TRY(get(O("4doseprayerrestore"), 14) && cap_held(O("4doseprayerrestore"), 14));
    DV_TRY(get(O("shark"), 4) && cap_held(O("shark"), 4));

    DV_TRY(sophanem_enter_north());
    DV_TRY(go(3311, 2780, 0, 2) && QTALK(JAMILA, "What's this special item?", "Yes."));
    DV_TRY(expect(qvar(Q) == 2 && held(O("bcs_maisa_message")), "Jamila did not start BCS"));
    DV_TRY(inv_op(O("bcs_maisa_message"), 1) && qafter(QSEQ()));
    DV_TRY(expect(qvar(Q) == 4, "Reading message did not advance BCS to 4"));

    DV_TRY(sophanem_gate_se(1));
    DV_TRY(go(3378, 2792, 0, 2) && QTALK(MAISA_CAMP, "Let's go."));
    DV_TRY(expect(qvar(Q) == 12, "Maisa did not move agent to Necropolis"));

    DV_TRY(go(3357, 2713, 0, 2) && QLOC(LOC_TOA, 3357, 2711, 0, 1));
    DV_TRY(expect(qvar(Q) == 14, "Blocked entry inspect did not advance BCS to 14"));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    DV_TRY(go(3342, 2729, 0, 2) && QTALK(GUARD1));
    DV_TRY(expect(qvar(Q) == 16, "Menaphite Guard did not spawn Head Guard"));
    DV_TRY(kill_owned_pray(HEAD_GUARD, OSRS_PRAYER_PROTECT_FROM_MELEE));
    DV_TRY(expect(qvar(Q) == 20, "Head Guard kill did not advance BCS to 20"));

    DV_TRY(go(3325, 2742, 0, 2) && QTALK(MAISA_NECRO));
    DV_TRY(expect(qvar(Q) == 22, "Maisa outer did not advance BCS to 22"));
    DV_TRY(go(3349, 2759, 0, 1) && QLOC(LOC_RUBBLE, 3348, 2759, 0, 1));
    UNTIL(AG->p.x <= 3347, 15);
    DV_TRY(go(3378, 2792, 0, 2) && QTALK(MAISA_CAMP));
    DV_TRY(expect(qvar(Q) == 26, "Maisa camp did not advance BCS to 26"));

    /* Ruins of Ullek: furnace, well, tablet, dig chest, mould, iron emblem, pillar, enter tomb. */
    DV_TRY(go(3419, 2802, 0, 1) && QLOC(LOC_ULLEK_UP, 3419, 2803, 0, 1));
    UNTIL(AG->p.y >= 2805, 15);
    DV_TRY(go(3404, 2826, 0, 2));
    DV_TRY(QLOC(LOC_FURNACE, 3404, 2823, 0, 1));
    DV_TRY(QLOC(LOC_FURNACE, 3404, 2823, 0, 1));
    DV_TRY(QLOC(LOC_FURNACE, 3404, 2823, 0, 1));
    DV_TRY(expect(qvar(Q) == 32, "Ullek furnace not lit"));
    DV_TRY(drop(O("tinderbox")));
    DV_TRY(go(3402, 2828, 0, 1) && QLOC(LOC_WELL, 3400, 2828, 0, 1));
    DV_TRY(expect(held(O("bcs_tablet")), "Well did not give tablet"));
    DV_TRY(inv_op(O("bcs_tablet"), 1) && qafter(QSEQ()));

    DV_TRY(go(3416, 2806, 0, 1) && QLOC(LOC_ULLEK_DOWN, 3417, 2805, 0, 1));
    UNTIL(AG->p.y <= 2803, 15);
    DV_TRY(go(3414, 2788, 0, 1));
    DV_TRY(inv_op(O("spade"), 1) && qafter(QSEQ()));
    DV_TRY(drop(O("spade")));
    DV_TRY(expect(held(O("bcs_chest")), "Digging did not yield Akhem's chest"));
    DV_TRY(inv_op(O("bcs_chest"), 1) && qafter(QSEQ("1118513")));
    DV_TRY(expect(held(O("bcs_emblem_mould")), "Chest did not yield scarab mould"));

    DV_TRY(go(3419, 2802, 0, 1) && QLOC(LOC_ULLEK_UP, 3419, 2803, 0, 1));
    UNTIL(AG->p.y >= 2805, 15);
    DV_TRY(go(3404, 2826, 0, 2) && QLOC(LOC_FURNACE, 3404, 2823, 0, 2));
    DV_TRY(expect(qvar(Q) == 34 && held(O("bcs_emblem")), "Furnace did not cast iron scarab emblem"));
    DV_TRY(go(3417, 2846, 0, 2) && QLOC(LOC_PILLAR, 3417, 2847, 0, 1));
    DV_TRY(expect(qvar(Q) == 38, "Pillar did not accept scarab emblem"));
    DV_TRY(QLOC(LOC_PILLAR, 3417, 2847, 0, 1, "Rotate so the scarab faces downward."));
    DV_TRY(expect(qvar(Q) == 40, "Pillar rotation did not open tomb"));

    /* Scabaras Dungeon: 2 Scarab Mages, 2 levers, 4 urns, Mehhar, Rusty key, Champion of Scabaras, Scabaras High Priest. */
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(3412, 2848, 0, 1) && QLOC(LOC_TOMB_IN, 3408, 2847, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(3442, 9248, 2, 1));
    DV_TRY(kill_owned_pray(SCARAB_MAGE, OSRS_PRAYER_PROTECT_FROM_MAGIC));
    DV_TRY(kill_owned_pray(SCARAB_MAGE, OSRS_PRAYER_PROTECT_FROM_MAGIC));
    DV_TRY(expect(qvar(Q) == 42, "Scarab Mages did not advance BCS to 42"));

    DV_TRY(go(3437, 9245, 2, 1) && QLOC(LOC_STAIRS_DOWN, 3437, 9242, 2, 1));
    UNTIL(AG->plane == 0, 15);
    retaliate(0);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(3437, 9223, 0, 0));
    DV_TRY(expect(qvar(Q) == 44, "South corridor lever did not trigger"));
    DV_TRY(go(3437, 9273, 0, 0));
    DV_TRY(expect(qvar(Q) == 46, "North corridor lever did not trigger"));
    DV_TRY(go(3406, 9248, 0, 1) && QLOC(LOC_DOOR_LO_OUT, 3405, 9248, 0, 1));
    UNTIL(AG->p.x <= 3405, 15);
    dv_prayer = -1;
    retaliate(1);
    DV_TRY(go(3392, 9245, 0, 1) && QLOC(LOC_EMBLEM_PLQ, 3391, 9245, 0, 1));
    DV_TRY(go(3392, 9251, 0, 1) && QLOC(LOC_RIDDLE_PLQ, 3391, 9251, 0, 1));
    DV_TRY(go(3393, 9245, 0, 1) && QLOC(LOC_URN1, 3394, 9245, 0, 1));
    DV_TRY(go(3393, 9247, 0, 1) && QLOC(LOC_URN2, 3394, 9247, 0, 1));
    DV_TRY(go(3393, 9249, 0, 1) && QLOC(LOC_URN3, 3394, 9249, 0, 1));
    DV_TRY(go(3393, 9251, 0, 1) && QLOC(LOC_URN4, 3394, 9251, 0, 1));
    DV_TRY(go(3391, 9247, 0, 1) && QLOC(LOC_WALL_LEVER, 3390, 9247, 0, 1));
    DV_TRY(expect(qvar(Q) == 48, "Urn wall lever did not advance BCS to 48"));

    DV_TRY(go(3390, 9248, 0, 1) && QLOC(LOC_DOOR_LO_IN, 3389, 9248, 0, 1));
    UNTIL(AG->p.x <= 3389, 15);
    DV_TRY(go(3377, 9248, 0, 2) && QTALK(MEHHAR));
    DV_TRY(expect(qvar(Q) == 54, "Mehhar did not advance BCS to 54"));
    DV_TRY(go(3369, 9248, 0, 1) && QLOC(LOC_KEY_URN, 3368, 9248, 0, 1));
    DV_TRY(expect(qvar(Q) == 58 && held(O("bcs_tomb_key")), "Key urn did not give rusty key"));

    DV_TRY(go(3389, 9248, 0, 1) && QLOC(LOC_DOOR_LO_IN, 3389, 9248, 0, 1));
    UNTIL(AG->p.x >= 3390, 15);
    retaliate(0);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(3405, 9248, 0, 1) && QLOC(LOC_DOOR_LO_OUT, 3405, 9248, 0, 1));
    UNTIL(AG->p.x >= 3406, 15);
    DV_TRY(go(3438, 9242, 0, 1) && QLOC(LOC_STAIRS_UP, 3438, 9243, 0, 1));
    UNTIL(AG->plane == 2, 15);
    dv_prayer = -1;
    retaliate(1);

    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(3433, 9248, 2, 1) && QLOC(LOC_UPPER_DOOR, 3432, 9248, 2, 1));
    DV_TRY(expect(qvar(Q) == 60, "Champion door did not advance BCS to 60"));
    DV_TRY(kill_owned_pray(CHAMPION, OSRS_PRAYER_PROTECT_FROM_MAGIC));
    DV_TRY(expect(qvar(Q) == 62, "Champion kill did not advance BCS to 62"));

    DV_TRY(go(3422, 9248, 2, 1) && QLOC(LOC_PRIEST_DOOR, 3421, 9248, 2, 1));
    UNTIL(AG->p.x <= 3420, 15);
    DV_TRY(go(3410, 9248, 2, 2) && QTALK(SCABARAS_PRIEST));
    DV_TRY(expect(qvar(Q) == 68, "High Priest of Scabaras did not advance BCS to 68"));

    /* Part 4 & 5: Restock -> Nardah (Zahur, crocodile, Lily, chemistry, cure crate) -> Sophanem -> Menaphite Akh -> Complete! */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    DV_TRY(get(O("shantay_pass"), 1) && cap_held(O("shantay_pass"), 1));
    DV_TRY(get(O("water_skin4"), 8) && cap_held(O("water_skin4"), 8));
    DV_TRY(get(O("raw_beef"), 1) && cap_held(O("raw_beef"), 1));
    keep("raw_beef");
    DV_TRY(get(O("4doseprayerrestore"), 8) && cap_held(O("4doseprayerrestore"), 8));
    DV_TRY(get(O("shark"), 6) && cap_held(O("shark"), 6));

    DV_TRY(desert_pass_south());
    DV_TRY(go(3424, 2906, 0, 2) && QTALK(ZAHUR));
    DV_TRY(expect(qvar(Q) == 72, "Zahur did not advance BCS to 72"));

    DV_TRY(go(3353, 2921, 0, 0) && QLOC(LOC_STEP_STONE, 3353, 2923, 0, 1));
    DV_TRY(expect(qvar(Q) == 76, "Stepping stone did not feed crocodile"));
    DV_TRY(QLOC(LOC_STEP_STONE, 3353, 2923, 0, 1));
    UNTIL(AG->p.y >= 2925, 20);
    DV_TRY(go(3353, 2926, 0, 1) && QLOC(LOC_LILY, 3353, 2927, 0, 1));
    DV_TRY(expect(qvar(Q) == 78 && held(O("bcs_lily")), "Lily of the Elid not picked"));
    DV_TRY(go(3353, 2925, 0, 0) && QLOC(LOC_STEP_STONE, 3353, 2923, 0, 1));
    UNTIL(AG->p.y <= 2921, 20);

    DV_TRY(go(3424, 2906, 0, 2) && QTALK(ZAHUR));
    DV_TRY(expect(qvar(Q) == 82, "Zahur did not activate chemistry table"));
    DV_TRY(go(3423, 2906, 0, 1) && QLOC(LOC_CHEM, 3423, 2905, 0, 1, "Raise middle and right to max, lower right to half, then tune middle to the mark."));
    DV_TRY(expect(qvar(Q) == 84, "Chemistry table did not advance BCS to 84"));
    DV_TRY(QTALK(ZAHUR));
    DV_TRY(expect(qvar(Q) == 86 && held(O("bcs_cure_crate")), "Zahur did not give cure crate"));

    DV_TRY(sophanem_enter_north());
    DV_TRY(go(3281, 2772, 0, 2) && QTALK(HIPRIEST));
    DV_TRY(expect(qvar(Q) == 92, "High Priest did not advance BCS to 92"));

    DV_TRY(sophanem_gate_se(1));
    DV_TRY(go(3347, 2759, 0, 1) && QLOC(LOC_RUBBLE, 3348, 2759, 0, 1));
    UNTIL(AG->p.x >= 3349, 15);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    DV_TRY(go(3325, 2742, 0, 2) && QTALK(MAISA_NECRO));
    DV_TRY(expect(qvar(Q) == 98, "Maisa did not spawn Menaphite Akh"));
    DV_TRY(kill_owned_pray(AKH, OSRS_PRAYER_PROTECT_FROM_MELEE));
    DV_TRY(expect(qvar(Q) == 102, "Menaphite Akh kill did not advance BCS to 102"));

    DV_TRY(go(3349, 2759, 0, 1) && QLOC(LOC_RUBBLE, 3348, 2759, 0, 1));
    UNTIL(AG->p.x <= 3347, 15);
    DV_TRY(sophanem_gate_se(0));
    DV_TRY(go(3280, 2771, 0, 2) && QTALK(MAISA_SOPH));
    (void)LOC_TOMB_OUT; (void)LOC_GATE_SE;
    return qdone(Q) && held(O("keris_partisan")) && held(O("water_circlet")) ? 1 : dv_fail("BCS not done (progress %d)", qvar(Q));
}

/* ---- Dream Mentor ---- */

static int goal_eadgars_ruse(void);
static int goal_lunar_diplomacy(void);
static int ld_sail_to_lunar(void);
static int use_loc(uint16_t obj, WorldLoc l, const char* const* opts, int n);

static int dm_set_fire_blast_autocast(void) {
    int fire_blast = -1;
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++) {
        const SkillRow* r = &SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]];
        const SkillSpell* sp = &SKILL_SPELL[r->aux];
        if (sp->type == SKILL_SPELL_COMBAT && r->level == 59 && sp->element == SKILL_ELEMENT_FIRE) {
            fire_blast = k;
            break;
        }
    }
    if (fire_blast < 0) return dv_fail("Fire Blast spell not found");
    if (!mask()[WMASK_SIDE + WACT_SIDE_AUTOCAST]) return dv_fail("autocast button masked");
    act[WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
    tick();
    if (!mask()[WMASK_SPELL + 1 + fire_blast]) return dv_fail("Fire Blast autocast class masked");
    act[WHEAD_SPELL] = fire_blast + 1;
    tick();
    return 1;
}

static int dm_use_food_on_cyrisus(uint32_t sp, uint16_t food) {
    DV_TRY(go_npc(sp));
    if (!select_item(food)) return dv_fail("cannot select food %s", osrs_obj_gameval_name(food));
    int c = npc_class(sp, 1);
    for (int k = 0; k < 10 && !c; k++) tick(), c = npc_class(sp, 1);
    if (!click(c)) return dv_fail("use food on Cyrisus masked");
    return qafter(QSEQ());
}

static int q_dream_mentor_body(void) {
    enum {
        Q = OSRS_QUEST_DREAMMENTOR,
        CYRISUS_CAVE = 3465, JACK_MULTI = 6126, ONEIROMANCER = 3835, CYRISUS_BRAZIER = 6125,
        INADEQUACY = 3473, EVERLASTING = 3474, UNTOUCHABLE = 3475, ILLUSIVE = 3476,
        LOC_MINE_DOWN = 14996, LOC_MINE_UP = 14995, LOC_CAVE_WALL = 11399,
        LOC_LUNAR_WELL = 14998, LOC_BRAZIER = 17025,
    };
    /* Load Seal of Passage + 3 alternating food types (7 each) and sail to Lunar Isle. */
    DV_TRY(STASH());
    DV_TRY(earn(20000));
    if (AG->worn.obj[OSRS_WEARPOS_FRONT] != O("lunar_seal_of_passage")) {
        if (!held(O("lunar_seal_of_passage"))) DV_TRY(get(O("lunar_seal_of_passage"), 1));
        DV_TRY(wear(O("lunar_seal_of_passage")));
    }
    DV_TRY(get(O("shark"), 7) && get(O("lobster"), 7) && get(O("cake"), 7));
    if (held(O("shark")) < 7) DV_TRY(get(O("shark"), 7));
    if (held(O("lobster")) < 7) DV_TRY(get(O("lobster"), 7));
    if (held(O("cake")) < 7) DV_TRY(get(O("cake"), 7));
    DV_TRY(ld_sail_to_lunar());

    /* Enter Lunar mine -> crawl into Cyrisus cave -> start Dream Mentor -> phases 1-3 feeding + encouragement. */
    DV_TRY(QLOC(LOC_MINE_DOWN, 2142, 3944, 0, 1));
    UNTIL(AG->plane == 2 && AG->p.y > 10000, 15);
    DV_TRY(go(2335, 10345, 2, 1) && QLOC(LOC_CAVE_WALL, 2335, 10346, 2, 1));
    UNTIL(AG->p.x == 2341 && AG->p.y == 10356, 15);
    uint32_t cyr = spawn_near(CYRISUS_CAVE, 2348, 10362, 2);
    DV_TRY(q_npc(cyr, 1, OSRS_OBJ_NONE, QSEQ("Yes.")));
    DV_TRY(expect(qvar(Q) == 2, "Dream Mentor did not start"));

    const char* p1[4] = {"shark", "lobster", "cake", "shark"};
    for (int k = 0; k < 4; k++) DV_TRY(dm_use_food_on_cyrisus(cyr, O(p1[k])));
    DV_TRY(q_npc(cyr, 1, OSRS_OBJ_NONE, QSEQ("Just don't worry.", "Of course.")));
    DV_TRY(expect(qvar(Q) == 4, "Dream Mentor phase 1 did not advance"));

    const char* p2[4] = {"lobster", "cake", "shark", "lobster"};
    for (int k = 0; k < 4; k++) DV_TRY(dm_use_food_on_cyrisus(cyr, O(p2[k])));
    DV_TRY(q_npc(cyr, 1, OSRS_OBJ_NONE, QSEQ("You're doing great, Cyrisus.", "Everyone gets scared sometimes.")));
    DV_TRY(expect(qvar(Q) == 6, "Dream Mentor phase 2 did not advance"));

    const char* p3[6] = {"cake", "shark", "lobster", "cake", "shark", "lobster"};
    for (int k = 0; k < 6; k++) DV_TRY(dm_use_food_on_cyrisus(cyr, O(p3[k])));
    DV_TRY(q_npc(cyr, 1, OSRS_OBJ_NONE, QSEQ("You can do this!", "I'll help you get your gear back.")));
    DV_TRY(expect(qvar(Q) == 16, "Dream Mentor phase 3 did not advance to 16"));

    /* Exit cave & mine -> talk to 'Bird's-Eye' Jack across bank counter -> pick Melee set -> return to Cyrisus. */
    DV_TRY(go(2341, 10356, 2, 1) && QLOC(LOC_CAVE_WALL, 2341, 10355, 2, 1));
    UNTIL(AG->p.x == 2335 && AG->p.y == 10345, 15);
    DV_TRY(QLOC(LOC_MINE_UP, 2329, 10353, 2, 1));
    UNTIL(AG->plane == 0 && AG->p.y < 4000, 15);
    DV_TRY(go(2099, 3919, 0, 0));
    uint32_t jack = spawn_near(JACK_MULTI, 2099, 3921, 0);
    DV_TRY(q_npc(jack, 1, OSRS_OBJ_NONE, QSEQ("Cyrisus in the mine", "Melee set (Dragon med helm, Ahrim's robes, Ranger boots, Abyssal whip)")));
    DV_TRY(expect(qvar(Q) == 18 && held(O("dream_chest")), "Bird's-Eye Jack did not give Cyrisus's chest"));

    DV_TRY(QLOC(LOC_MINE_DOWN, 2142, 3944, 0, 1));
    UNTIL(AG->plane == 2 && AG->p.y > 10000, 15);
    DV_TRY(go(2335, 10345, 2, 1) && QLOC(LOC_CAVE_WALL, 2335, 10346, 2, 1));
    UNTIL(AG->p.x == 2341 && AG->p.y == 10356, 15);
    DV_TRY(q_npc(cyr, 1, OSRS_OBJ_NONE, QSEQ("Talk about the Armament")));
    DV_TRY(expect(qvar(Q) == 20, "Cyrisus did not equip chest"));

    const char* p4[6] = {"cake", "shark", "lobster", "cake", "shark", "lobster"};
    for (int k = 0; k < 6; k++) DV_TRY(dm_use_food_on_cyrisus(cyr, O(p4[k])));
    DV_TRY(q_npc(cyr, 1, OSRS_OBJ_NONE, QSEQ("You're ready to face your fears.")));
    DV_TRY(expect(qvar(Q) == 22, "Cyrisus did not reach stage 22"));

    /* Exit cave & mine -> Oneiromancer -> Dream vial -> brew ground astral & gear up on mainland -> Lunar Isle. */
    DV_TRY(go(2341, 10356, 2, 1) && QLOC(LOC_CAVE_WALL, 2341, 10355, 2, 1));
    UNTIL(AG->p.x == 2335 && AG->p.y == 10345, 15);
    DV_TRY(QLOC(LOC_MINE_UP, 2329, 10353, 2, 1));
    UNTIL(AG->plane == 0 && AG->p.y < 4000, 15);
    DV_TRY(go(2151, 3868, 0, 2) && QTALK(ONEIROMANCER, "Cyrisus."));
    DV_TRY(expect(qvar(Q) == 24 && held(O("dream_vial_empty")), "Oneiromancer did not give Dream vial"));

    DV_TRY(home_teleport());
    DV_TRY(STASH("dream_vial_empty"));
    DV_TRY(earn(200000));
    DV_TRY(get(O("pestle_and_mortar"), 1) && get(O("hammer"), 1) && get(O("astralrune"), 1));
    DV_TRY(use_held("hammer", "astralrune") && use_held("pestle_and_mortar", "dream_astral_shards"));
    DV_TRY(expect(held(O("dream_groundastral")), "ground astral rune not crafted"));
    DV_TRY(STASH("dream_vial_empty", "dream_groundastral"));
    DV_TRY(gear_up());
    if (AG->worn.obj[OSRS_WEARPOS_FRONT] != O("lunar_seal_of_passage")) {
        if (!held(O("lunar_seal_of_passage"))) DV_TRY(get(O("lunar_seal_of_passage"), 1));
        DV_TRY(wear(O("lunar_seal_of_passage")));
    }
    DV_TRY(get(O("viking_helmet_magic"), 1) && wear(O("viking_helmet_magic")));
    DV_TRY(get(O("mystic_robe_top"), 1) && wear(O("mystic_robe_top")));
    DV_TRY(get(O("staff_of_fire"), 1) && wear(O("staff_of_fire")));
    DV_TRY(STASH("dream_vial_empty", "dream_groundastral"));
    DV_TRY(get(O("tinderbox"), 1) && get(O("airrune"), 800) && get(O("deathrune"), 250) &&
           get(O("eadgar_goutweed_herb"), 1) && get(O("dream_vial_empty"), 1) && get(O("dream_groundastral"), 1));
    if (!held(O("tinderbox"))) DV_TRY(get(O("tinderbox"), 1));
    if (held(O("airrune")) < 500) DV_TRY(get(O("airrune"), 800));
    if (held(O("deathrune")) < 150) DV_TRY(get(O("deathrune"), 250));
    if (!held(O("eadgar_goutweed_herb"))) DV_TRY(get(O("eadgar_goutweed_herb"), 1));
    if (!held(O("dream_vial_empty"))) DV_TRY(get(O("dream_vial_empty"), 1));
    if (!held(O("dream_groundastral"))) DV_TRY(get(O("dream_groundastral"), 1));
    DV_TRY(get(O("4dose2defense"), 1) && get(O("dark_crab"), 20));
    DV_TRY(ld_sail_to_lunar());

    /* Fill Dream vial at Lunar well, finish Dream potion, light brazier, set Fire Blast autocast, defeat all 4 bosses! */
    DV_TRY(use_loc(O("dream_vial_empty"), loc_near(LOC_LUNAR_WELL, 2086, 3895, 0), OPTS()));
    DV_TRY(use_held("eadgar_goutweed_herb", "dream_vial_water") && use_held("dream_groundastral", "dream_vial_weed"));
    DV_TRY(expect(held(O("dream_vial_full")), "Dream potion not brewed"));
    DV_TRY(use_loc(O("tinderbox"), loc_near(LOC_BRAZIER, 2072, 3911, 0), OPTS()));
    {
        int s = inv_slot(O("4dose2defense"));
        if (s >= 0) {
            UNTIL(mask()[WMASK_DRINK + 1 + s], 10);
            if (mask()[WMASK_DRINK + 1 + s]) act[WHEAD_DRINK] = 1 + s, tick();
        }
    }
    DV_TRY(dm_set_fire_blast_autocast());
    DV_TRY(go(2074, 3911, 0, 2) && QTALK(CYRISUS_BRAZIER, "Yes, let's go!"));
    UNTIL(AG->plane == 2 && AG->p.y > 5100, 15);
    DV_TRY(expect(AG->plane == 2 && AG->p.y > 5100, "did not enter Dreamland arena"));

    DV_TRY(fight(spawn_near(INADEQUACY, 1823, 5149, 2), 3000));
    DV_TRY(kill_owned(EVERLASTING));
    DV_TRY(kill_owned(UNTOUCHABLE));
    DV_TRY(kill_owned(ILLUSIVE));
    DV_TRY(qafter(QSEQ()));
    UNTIL(AG->plane == 0 && AG->p.y < 4000, 20);
    DV_TRY(expect(qvar(Q) == 26 && AG->plane == 0, "Dreamland bosses did not advance Dream Mentor to 26"));

    /* Return to Oneiromancer -> complete Dream Mentor -> rub Dreamy lamp for 15k Strength XP! */
    uint32_t hp_before = AG->p.xp_tenths[OSRS_SKILL_HITPOINTS], mag_before = AG->p.xp_tenths[OSRS_SKILL_MAGIC];
    DV_TRY(go(2151, 3868, 0, 2) && QTALK(ONEIROMANCER, "Cyrisus."));
    DV_TRY(expect(qdone(Q) && held(O("dream_lantern")) &&
                  AG->p.xp_tenths[OSRS_SKILL_HITPOINTS] >= hp_before + 150000u &&
                  AG->p.xp_tenths[OSRS_SKILL_MAGIC] >= mag_before + 100000u &&
                  world_quest_unlock_open(W, (uint32_t)AI, OSRS_QUEST_UNLOCK_DREAM_MENTOR_SPELLS),
                  "Dream Mentor completion rewards or unlock missing"));
    uint32_t str_before = AG->p.xp_tenths[OSRS_SKILL_STRENGTH];
    DV_TRY(inv_op(O("dream_lantern"), 1) && qafter(QSEQ("Strength")));
    return expect(!held(O("dream_lantern")) && AG->p.xp_tenths[OSRS_SKILL_STRENGTH] >= str_before + 150000u,
                  "Dreamy lamp did not award 15k Strength XP");
}

/** Dream Mentor from a fresh account: Eadgar's Ruse (+ spare goutweed), Lunar Diplomacy, Combat 85+, Cyrisus cave feeding &
    encouragement (3 alternating food types), 'Bird's-Eye' Jack gear chest, Oneiromancer Dream potion, Ceremonial Brazier,
    Dreamland boss gauntlet (The Inadequacy -> The Everlasting -> The Untouchable -> The Illusive) with Fire Blast autocast,
    Oneiromancer completion (15k HP + 10k Magic XP + additional Lunar spells + Dreamy lamp rubbed for 15k Strength XP). */
static int q_dream_mentor(void) {
    enum {
        Q = OSRS_QUEST_DREAMMENTOR,
        LOC_ASTRAL_ALTAR = 34771, STOREROOM = 3810, CRATE = 3822,
    };
    if (qdone(Q)) return 1;
    DV_TRY(goal_eadgars_ruse());
    /* Loot a spare goutweed from Troll Stronghold storeroom while Eadgar's Ruse is fresh and bank it. */
    DV_TRY(LOC_OP(loc_near(STOREROOM, 2869, 10085, 0), 1));
    DV_TRY(LOC_OP(loc_near(CRATE, 2856, 10074, 0), 1));
    UNTIL(held(O("eadgar_goutweed_herb")), 15);
    DV_TRY(expect(held(O("eadgar_goutweed_herb")), "spare goutweed not looted"));
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));

    DV_TRY(goal_lunar_diplomacy());
    /* Switch back from Lunar spellbook to Standard spellbook for Fire Blast in Dreamland. */
    if (osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SPELLBOOK) != 0)
        DV_TRY(QLOC(LOC_ASTRAL_ALTAR, 2157, 3863, 0, 2));
    DV_TRY(expect(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SPELLBOOK) == 0, "still on Lunar spellbook"));

    /* Train to Combat 85+ on mainland, then run Dream Mentor body. */
    DV_TRY(home_teleport());
    DV_TRY(STASH());
    if (world_combat_level(&AG->p) < 85) DV_TRY(prepare(76, NULL, 0));
    DV_TRY(expect(world_combat_level(&AG->p) >= 85, "combat level below 85"));
    return q_dream_mentor_body();
}

/* ---- A Tail of Two Cats ---- */

static int tc_talk_bob(void) {
    uint32_t bob = spawn_near(4113, AG->p.x, AG->p.y, AG->plane);
    for (int k = 0; k < 8 && !npc_class(bob, 1); k++) DV_TRY(go_npc(bob));
    return q_npc(bob, 1, OSRS_OBJ_NONE, QSEQ());
}

/** The standalone test supplies the ILH prerequisite; the fresh-account goal earns it. Both use the same gate. */
static int q_tail_of_two_cats_body(void) {
    enum {
        Q = OSRS_QUEST_TAILOFTWOCATS,
        UNFERTH = 6202, HILD = 4112, GERTRUDE = 3500, RELDO = 6203, SPHINX = 4209, APOTHECARY = 5036,
        LOC_BED = 9438, LOC_FIREPLACE = 9442, LOC_TABLE = 9435, LOC_PATCH = 9399,
    };
    if (qdone(Q)) return 1;
    /* Bank kitten + Catspeak amulet safely while earning GP and pre-buying quest supplies. */
    uint16_t cat = owned_kitten();
    DV_TRY(expect(cat != OSRS_OBJ_NONE, "no kitten from Gertrude's Cat"));
    DV_TRY(STASH());
    if (AG->p.base[OSRS_SKILL_HITPOINTS] < 25) DV_TRY(prepare(30, NULL, 0));
    DV_TRY(STASH());
    DV_TRY(earn(10000));
    DV_TRY(get(O("deathrune"), 5) && get(O("water_skin4"), 2) && get(O("shantay_pass"), 1));
    if (AG->worn.obj[OSRS_WEARPOS_FRONT] != O("ics_little_amulet_of_catspeak") &&
        AG->worn.obj[OSRS_WEARPOS_FRONT] != O("twocats_amuletofcatspeak"))
        DV_TRY(get(O("ics_little_amulet_of_catspeak"), 1) && wear(O("ics_little_amulet_of_catspeak")));
    DV_TRY(get(cat, 1));
    if (held(O("deathrune")) < 5) DV_TRY(get(O("deathrune"), 5));

    /* Burthorpe: Unferth -> Hild (Catspeak amulet(e)) -> Bob. */
    DV_TRY(go(2918, 3558, 0, 2) && QTALK(UNFERTH, "I'll help you."));
    DV_TRY(expect(qvar(Q) == 5, "Unferth did not start A Tail of Two Cats"));
    DV_TRY(go(2930, 3566, 0, 2) && QTALK(HILD, "Enchant my Catspeak amulet."));
    DV_TRY(expect(qvar(Q) == 10 && held(O("twocats_amuletofcatspeak")), "Hild did not enchant Catspeak amulet"));
    DV_TRY(inv_op(O("twocats_amuletofcatspeak"), 3) && qafter(QSEQ()));
    DV_TRY(wear(O("twocats_amuletofcatspeak")));
    DV_TRY(tc_talk_bob());
    DV_TRY(expect(qvar(Q) == 15, "Bob did not advance A Tail of Two Cats to 15"));

    /* Varrock: Gertrude -> Reldo -> back to Bob. */
    DV_TRY(go(3151, 3413, 0, 2) && QTALK(GERTRUDE, "Ask about Bob's parents."));
    DV_TRY(expect(qvar(Q) == 20, "Gertrude did not advance A Tail of Two Cats to 20"));
    DV_TRY(go(3209, 3495, 0, 2) && QTALK(RELDO, "Ask about Robert the Strong."));
    DV_TRY(expect(qvar(Q) == 25, "Reldo did not advance A Tail of Two Cats to 25"));
    DV_TRY(tc_talk_bob());
    DV_TRY(expect(qvar(Q) == 30, "Bob did not advance A Tail of Two Cats to 30"));

    /* Sophanem: Sphinx flashback + Burthorpe teleport. */
    if (!held(O("water_skin4"))) DV_TRY(get(O("water_skin4"), 2));
    if (!held(O("shantay_pass"))) DV_TRY(get(O("shantay_pass"), 1));
    if (!held(cat)) DV_TRY(get(cat, 1));
    DV_TRY(sophanem_enter_north());
    DV_TRY(go(3300, 2784, 0, 2) && QTALK(SPHINX, "Ask the Sphinx for help for Bob.", "Show me the full vision.",
                                         "Yes, teleport me to Burthorpe."));
    UNTIL(AG->p.x == 2921 && AG->p.y == 3558, 15);
    DV_TRY(expect(qvar(Q) == 35 && held(O("twocats_chores")), "Sphinx did not advance A Tail of Two Cats to 35"));

    /* Gather supplies for Bob's 5 chores, keeping coins in inventory and cat safely banked during shopping. */
    DV_TRY(STASH());
    DV_TRY(get(O("logs"), 1) && get(O("tinderbox"), 1) && get(O("bucket_milk"), 1) && get(O("chocolate_cake"), 1) &&
           get(O("shears"), 1) && get(O("rake"), 1) && get(O("dibber"), 1) && get(O("potato_seed"), 4));
    if (!held(O("logs"))) DV_TRY(get(O("logs"), 1));
    if (!held(O("tinderbox"))) DV_TRY(get(O("tinderbox"), 1));
    if (!held(O("bucket_milk"))) DV_TRY(get(O("bucket_milk"), 1));
    if (!held(O("chocolate_cake"))) DV_TRY(get(O("chocolate_cake"), 1));
    if (!held(O("shears"))) DV_TRY(get(O("shears"), 1));
    if (!held(O("rake"))) DV_TRY(get(O("rake"), 1));
    if (!held(O("dibber"))) DV_TRY(get(O("dibber"), 1));
    if (held(O("potato_seed")) < 4) DV_TRY(get(O("potato_seed"), 4));

    /* Burthorpe: Bob's 5 chores (bed, fireplace logs+light, table milk+chocolate cake, shear Unferth, rake+plant+grow potatoes). */
    DV_TRY(QLOC(LOC_BED, 2917, 3556, 0, 1));
    DV_TRY(QUSE_LOC(O("logs"), LOC_FIREPLACE, 2919, 3557, 0));
    DV_TRY(QUSE_LOC(O("tinderbox"), LOC_FIREPLACE, 2919, 3557, 0));
    DV_TRY(QUSE_LOC(O("bucket_milk"), LOC_TABLE, 2920, 3556, 0));
    DV_TRY(QUSE_LOC(O("chocolate_cake"), LOC_TABLE, 2920, 3556, 0));
    DV_TRY(q_npc(spawn_near(UNFERTH, 2918, 3558, 0), 1, O("shears"), QSEQ()));
    DV_TRY(QUSE_LOC(O("rake"), LOC_PATCH, 2919, 3563, 0));
    DV_TRY(QUSE_LOC(O("potato_seed"), LOC_PATCH, 2919, 3563, 0));
    ticks(105);
    DV_TRY(go(2918, 3558, 0, 2) && QTALK(UNFERTH));
    DV_TRY(expect(qvar(Q) == 40, "Unferth did not recognize completed chores"));

    /* Varrock Apothecary -> Doctor's hat -> gather white robes + vial of water + cat -> cure Unferth. */
    DV_TRY(go(3195, 3404, 0, 2) && QTALK(APOTHECARY, "Talk about A Tail of Two Cats.", "Doctor's hat"));
    DV_TRY(expect(qvar(Q) == 45 && held(O("twocats_doctors_hat")), "Apothecary did not give Doctor's hat"));
    DV_TRY(STASH());
    DV_TRY(get(O("desert_shirt"), 1) && get(O("desert_robe"), 1) && get(O("vial_water"), 1) &&
           get(O("twocats_doctors_hat"), 1) && get(cat, 1));
    if (AG->worn.obj[OSRS_WEARPOS_FRONT] != O("twocats_amuletofcatspeak"))
        DV_TRY(get(O("twocats_amuletofcatspeak"), 1) && wear(O("twocats_amuletofcatspeak")));
    if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_RIGHT_HAND));
    if (AG->worn.obj[OSRS_WEARPOS_LEFT_HAND] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_LEFT_HAND));
    DV_TRY(wear(O("twocats_doctors_hat")) && wear(O("desert_shirt")) && wear(O("desert_robe")));
    if (!held(O("vial_water"))) DV_TRY(get(O("vial_water"), 1));
    if (!held(cat)) DV_TRY(get(cat, 1));
    DV_TRY(go(2918, 3558, 0, 2) && QTALK(UNFERTH));
    DV_TRY(expect(qvar(Q) == 50, "Unferth was not cured"));

    /* Bob holiday cutscene -> return to Unferth -> quest complete -> Open Present -> 2 Antique lamps + Mouse toy! */
    DV_TRY(tc_talk_bob());
    UNTIL(AG->p.x == 2921 && AG->p.y == 3558, 15);
    DV_TRY(expect(qvar(Q) == 60, "Bob holiday cutscene did not advance to 60"));
    DV_TRY(go(2918, 3558, 0, 2) && QTALK(UNFERTH));
    DV_TRY(expect(qdone(Q) && held(O("twocats_present")), "A Tail of Two Cats not completed"));
    DV_TRY(inv_op(O("twocats_present"), 1));
    UNTIL(held(O("twocats_rewardlamp")) == 2 && held(O("twocats_mouse_toy")), 10);
    return expect(qdone(Q) && held(O("twocats_rewardlamp")) == 2 && held(O("twocats_mouse_toy")),
                  "A Tail of Two Cats present did not yield 2 lamps + Mouse toy");
}

static int q_tail_of_two_cats(void) {
    if (qdone(OSRS_QUEST_TAILOFTWOCATS)) return 1;
    DV_TRY(q_icthlarins_little_helper());
    DV_TRY(home_teleport());
    return q_tail_of_two_cats_body();
}

static int q_dyn_loc(uint32_t cache, int op, const char* const* seq, int n) {
    for (int t = 0; t < 10; t++) {
        for (int k = 0; k < OA->n_loc; k++) {
            if (W->s->loc_def_cache_id[OA->loc[k].def] != cache) continue;
            int c = WACT_LOC + k * WOBS_OPS + op - 1;
            if (!mask()[WMASK_PRIMARY + c]) continue;
            DV_TRY(click(c));
            return qafter(seq, n);
        }
        tick();
    }
    return dv_fail("dynamic loc %u op %d not in view or masked", cache, op);
}

static int md_enter_camp(void) {
    enum { ROCKSLIDE = 5847, BOULDER = 5842 };
    DV_TRY(go(2760, 3657, 0, 1));
    DV_TRY(QLOC(ROCKSLIDE, 2760, 3658, 0, 1));
    UNTIL(AG->p.y >= 3660, 15);
    DV_TRY(expect(AG->p.y >= 3660, "did not climb rockslide"));
    DV_TRY(go(2764, 3666, 0, 0));
    DV_TRY(QUSE_LOC(O("rope"), BOULDER, 2765, 3666, 0));
    UNTIL(AG->p.x >= 2766, 15);
    return expect(AG->p.x >= 2766, "did not swing past boulder");
}

static int md_leave_camp(void) {
    enum { ROCKSLIDE = 5847, BOULDER = 5842 };
    DV_TRY(go(2766, 3665, 0, 1));
    DV_TRY(QUSE_LOC(O("rope"), BOULDER, 2765, 3666, 0));
    UNTIL(AG->p.x <= 2764, 15);
    DV_TRY(expect(AG->p.x <= 2764, "did not leave past boulder"));
    DV_TRY(go(2760, 3660, 0, 1));
    DV_TRY(QLOC(ROCKSLIDE, 2760, 3658, 0, 1));
    UNTIL(AG->p.y <= 3657, 15);
    return expect(AG->p.y <= 3657, "did not climb back over rockslide");
}

static int md_to_island(void) {
    enum { TREE = 5848, POLEROCKS = 5849, FLAT1 = 5850 };
    DV_TRY(go(2772, 3678, 0, 1));
    DV_TRY(QLOC(TREE, 2772, 3679, 0, 3));
    UNTIL(AG->p.y >= 3685, 15);
    DV_TRY(expect(AG->p.y >= 3685, "did not climb tall tree"));
    DV_TRY(go(2773, 3686, 0, 1));
    DV_TRY(QUSE_LOC(O("mdaughter_stick"), POLEROCKS, 2773, 3688, 0));
    UNTIL(AG->p.y >= 3691, 15);
    DV_TRY(expect(AG->p.y >= 3691, "did not pole vault"));
    DV_TRY(go(2774, 3691, 0, 1));
    DV_TRY(QUSE_LOC(O("woodplank"), FLAT1, 2775, 3691, 0));
    UNTIL(AG->p.x >= 2778, 15);
    return expect(AG->p.x >= 2778, "did not cross plank to island");
}

static int md_from_island(void) {
    enum { POLEROCKS = 5849, FLAT2 = 5851 };
    DV_TRY(go(2778, 3691, 0, 1));
    DV_TRY(QUSE_LOC(O("woodplank"), FLAT2, 2777, 3691, 0));
    UNTIL(AG->p.x <= 2774, 15);
    DV_TRY(expect(AG->p.x <= 2774, "did not cross plank back to shore"));
    DV_TRY(go(2773, 3691, 0, 1));
    DV_TRY(QUSE_LOC(O("mdaughter_stick"), POLEROCKS, 2773, 3688, 0));
    UNTIL(AG->p.y <= 3686, 15);
    return expect(AG->p.y <= 3686, "did not pole vault back south");
}

static int q_mountain_daughter(void) {
    enum {
        Q = OSRS_QUEST_MOUNTAINDAUGHTER,
        HAMAL = 1373, RAGNAR = 1374, SVIDI = 1375, JOKUL = 1376, KENDAL = 2019, BRUNDT = 3926,
        TREE = 5848, POOL = 5897, BUSH = 5856, CAVE_IN = 5857, CAVE_OUT = 5858, MOUND = 5861,
        MUD_LOC = 5883, ROCK_TENT = 5891, ANCIENT_ROCK = 5895, PASS_TREE = 5904, STUMP = 5905,
        HAMAL_DOOR = 5887, FLAT2 = 5851,
    };
    if (qdone(Q)) return 1;
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_AGILITY, 20));
    DV_TRY(bank_except(NULL));
    DV_TRY(prepare(55, "shark", 0));
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    DV_TRY(need("rope", 1) && need("spade", 1) && need("woodplank", 1) && need("leather_gloves", 1) &&
           need("bronze_pickaxe", 1) && need("bronze_axe", 1));
    DV_TRY(get(O("shark"), 10));
    while (held(O("shark")) > 10) DV_TRY(drop(O("shark")));

    DV_TRY(md_enter_camp());
    DV_TRY(go(2813, 3685, 0, 1));
    DV_TRY(take(O("mdaughter_stick"), 40));

    /* Talk to Hamal inside his tent to start. */
    DV_TRY(go(2804, 3672, 0, 1));
    DV_TRY(QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));
    DV_TRY(go(2810, 3673, 0, 2));
    DV_TRY(QTALK(HAMAL, "Why is everyone so hostile?", "So what are you doing up here?", "I will search for her!"));
    DV_TRY(expect(qvar(Q) == 10, "Hamal did not start Mountain Daughter"));

    /* Dig mud, pack on tall tree, reach island, speak to Asleif at Shining Pool. */
    DV_TRY(go(2806, 3672, 0, 1) && QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));
    DV_TRY(go(2805, 3662, 0, 1) && QLOC(MUD_LOC, 2806, 3662, 0, 1));
    DV_TRY(expect(held(O("mdaughter_mud")), "mud not dug"));
    DV_TRY(go(2772, 3678, 0, 1) && QUSE_LOC(O("mdaughter_mud"), TREE, 2772, 3679, 0));
    DV_TRY(md_to_island());
    DV_TRY(go(2781, 3691, 0, 1));
    DV_TRY(QLOC(POOL, 2782, 3691, 0, 1, "Hello! Who are you?", "So what exactly do you want from me?", "That sounds like something I can do."));
    DV_TRY(expect(qvar(Q) == 20, "Asleif did not advance Mountain Daughter to 20"));
    DV_TRY(md_from_island());
    DV_TRY(go(2772, 3685, 0, 1) && QLOC(TREE, 2772, 3679, 0, 3));
    UNTIL(AG->p.y <= 3680, 15);

    /* Peace treaty: Hamal -> Jokul -> Ancient rock half -> leave camp -> Svidi -> Brundt -> Svidi -> White pearl bush -> return to camp. */
    DV_TRY(go(2804, 3673, 0, 1) && QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));
    DV_TRY(go(2810, 3673, 0, 2) && QTALK(HAMAL, "About the people of Rellekka..."));
    DV_TRY(go(2806, 3673, 0, 1) && QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));
    DV_TRY(go(2811, 3681, 0, 2) && QTALK(JOKUL));
    DV_TRY(md_leave_camp());

    DV_TRY(go(2710, 3692, 0, 2) && QTALK(SVIDI, "Can't I persuade you to go in there somehow?"));
    DV_TRY(go(2658, 3669, 0, 2) && QTALK(BRUNDT, "Ask about the mountain camp.", "Did it contain vast magical powers?"));

    DV_TRY(md_enter_camp());
    DV_TRY(go(2799, 3666, 0, 1) && QLOC(ROCK_TENT, 2799, 3665, 0, 1));
    DV_TRY(go(2799, 3661, 0, 1) && QUSE_LOC(O("bronze_pickaxe"), ANCIENT_ROCK, 2799, 3660, 0));
    DV_TRY(expect(held(O("mdaughter_half_rock")), "half rock not mined"));
    DV_TRY(go(2799, 3664, 0, 1) && QLOC(ROCK_TENT, 2799, 3665, 0, 1));
    DV_TRY(md_leave_camp());

    DV_TRY(go(2658, 3669, 0, 2) && QTALK(BRUNDT, "Ask about the mountain camp."));
    DV_TRY(expect(held(O("mdaughter_safety_guarantee")), "safety guarantee not given"));
    DV_TRY(go(2710, 3692, 0, 2) && QTALK(SVIDI));

    /* Pick white pearl fruit on White Wolf Mountain and eat it for the seed. */
    uint16_t old_gloves = AG->worn.obj[OSRS_WEARPOS_HANDS];
    DV_TRY(wear(O("leather_gloves")));
    DV_TRY(go(2849, 3498, 0, 1) && QLOC(BUSH, 2849, 3497, 0, 3));
    DV_TRY(expect(held(O("mdaughter_white_pearl_fruit")), "white pearl fruit not picked"));
    int ps = inv_slot(O("mdaughter_white_pearl_fruit"));
    DV_TRY(expect(ps >= 0 && mask()[WMASK_EAT + 1 + ps], "white pearl eat masked"));
    act[WHEAD_EAT] = 1 + ps;
    tick();
    UNTIL(held(O("mdaughter_white_pearl_seed")), 10);
    DV_TRY(expect(held(O("mdaughter_white_pearl_seed")), "white pearl seed not obtained"));
    if (old_gloves != OSRS_OBJ_NONE && held(old_gloves)) DV_TRY(wear(old_gloves));

    /* Return to camp: report peace + food to Hamal, then Shining Pool reveals The Kendal. */
    DV_TRY(md_enter_camp());
    DV_TRY(go(2804, 3673, 0, 1) && QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));
    DV_TRY(go(2810, 3673, 0, 2));
    DV_TRY(QTALK(HAMAL, "About the people of Rellekka..."));
    DV_TRY(QTALK(HAMAL, "About your food supplies..."));
    DV_TRY(go(2806, 3673, 0, 1) && QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));

    DV_TRY(md_to_island());
    DV_TRY(go(2781, 3691, 0, 1) && QLOC(POOL, 2782, 3691, 0, 1));
    DV_TRY(expect(qvar(Q) == 30, "Asleif did not reveal Kendal"));

    /* Cross to north shore, chop both passable trees, enter Kendal cave, confront and defeat The Kendal. */
    DV_TRY(go(2778, 3691, 0, 1) && QUSE_LOC(O("woodplank"), FLAT2, 2777, 3691, 0));
    UNTIL(AG->p.x <= 2774, 15);
    DV_TRY(go(2801, 3703, 0, 1) && QLOC(PASS_TREE, 2802, 3703, 0, 1));
    DV_TRY(q_dyn_loc(STUMP, 1, QSEQ()));
    UNTIL(AG->p.x >= 2803, 15);
    DV_TRY(go(2806, 3703, 0, 1) && QLOC(PASS_TREE, 2807, 3703, 0, 1));
    DV_TRY(q_dyn_loc(STUMP, 1, QSEQ()));
    UNTIL(AG->p.x >= 2808, 15);
    DV_TRY(QLOC(CAVE_IN, 2809, 3703, 0, 1));
    UNTIL(AG->p.y > 10000, 15);
    DV_TRY(expect(AG->p.y > 10000, "did not enter Kendal cave"));

    DV_TRY(go(2786, 10081, 0, 2));
    uint32_t kendal = spawn_near(KENDAL, 2786, 10081, 0);
    DV_TRY(q_npc(kendal, 1, OSRS_OBJ_NONE,
                 QSEQ("You look like a man in a bearsuit! Give me Asleif's remains!")));
    DV_TRY(fight(kendal, 3000));
    UNTIL(qvar(Q) == 50, 20);
    DV_TRY(expect(qvar(Q) == 50 && held(O("mdaughter_daughter_corpse")) && held(O("mdaughter_bear_helmet")), "Kendal defeat did not give corpse and bearhead"));

    DV_TRY(go(2807, 10104, 0, 1) && QLOC(CAVE_OUT, 2805, 10104, 0, 1));
    UNTIL(AG->p.y < 4000, 15);
    DV_TRY(go(2808, 3703, 0, 1));
    if (loc_class(loc_near(PASS_TREE, 2807, 3703, 0), 1)) DV_TRY(QLOC(PASS_TREE, 2807, 3703, 0, 1));
    DV_TRY(q_dyn_loc(STUMP, 1, QSEQ()));
    UNTIL(AG->p.x <= 2806, 15);
    DV_TRY(go(2803, 3703, 0, 1));
    if (loc_class(loc_near(PASS_TREE, 2802, 3703, 0), 1)) DV_TRY(QLOC(PASS_TREE, 2802, 3703, 0, 1));
    DV_TRY(q_dyn_loc(STUMP, 1, QSEQ()));
    UNTIL(AG->p.x <= 2801, 15);
    DV_TRY(go(2773, 3691, 0, 1) && QUSE_LOC(O("mdaughter_stick"), 5849, 2773, 3688, 0));
    UNTIL(AG->p.y <= 3686, 15);
    DV_TRY(go(2772, 3685, 0, 1) && QLOC(TREE, 2772, 3679, 0, 3));
    UNTIL(AG->p.y <= 3680, 15);

    /* Tell Hamal, get necklace from Ragnar, gather 5 muddy rocks, return to island, bury Asleif and build cairn. */
    DV_TRY(go(2804, 3673, 0, 1) && QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));
    DV_TRY(go(2810, 3673, 0, 2) && QTALK(HAMAL, "But he's not a god!", "I will."));
    DV_TRY(expect(qvar(Q) == 60, "Hamal did not advance Mountain Daughter to 60"));
    DV_TRY(go(2806, 3673, 0, 1) && QLOC(HAMAL_DOOR, 2805, 3672, 0, 1));
    DV_TRY(go(2765, 3676, 0, 2) && QTALK(RAGNAR));
    DV_TRY(expect(held(O("mdaughter_necklace")), "Ragnar did not give necklace"));

    while (held(O("shark")) > 0 && osrs_obj_inv_free_slots(&AG->inv) < 5) DV_TRY(drop(O("shark")));
    while (held(O("mdaughter_rock")) < 5) {
        int picked = 0;
        for (uint32_t i = 0; i < W->s->obj_spawn_count && held(O("mdaughter_rock")) < 5; i++) {
            if (W->s->obj_spawns[i].obj != O("mdaughter_rock")) continue;
            uint32_t t = W->s->obj_spawns[i].tile;
            DV_TRY(go(tx(t), ty(t), tp(t), 1));
            DV_TRY(take(O("mdaughter_rock"), (int)W->s->obj_spawns[i].respawn_ticks + 20));
            picked = 1;
        }
        DV_TRY(expect(picked, "no mdaughter_rock spawns in world"));
    }
    DV_TRY(md_to_island());
    DV_TRY(go(2782, 3694, 0, 1));
    DV_TRY(inv_op(O("mdaughter_daughter_corpse"), 3) && qafter(QSEQ()));
    DV_TRY(QUSE_LOC(O("mdaughter_rock"), MOUND, 2783, 3694, 0));
    return qdone(Q) ? 1 : dv_fail("Mountain Daughter not done (progress %d)", qvar(Q));
}

static int q_tower_of_life(void) {
    enum {
        Q = OSRS_QUEST_TOWEROFLIFE,
        EFFIGY = 6154, BONAFIDO = 3587, BLACKEYE = 3596, NOFINGERS = 3597, THEGUNS = 3599,
        HOM_TOP = 6155, HOM_BASE = 3588,
        PLANT = 21924, DOOR = 21814, STAIR_UP = 21871, STAIR_DN = 21872, LAD_UP = 17974, LAD_DN = 17975,
        TRAPDOOR = 21944, PRES = 21873, PIPE = 21943, CAGE = 21941,
        CR_WHEEL = 21908, CR_SHEET = 21909, CR_BALL = 21910, CR_PIPE = 21911, CR_RING = 21912,
        CR_RIVETS = 21913, CR_BAR = 21914, CR_GLUE = 21915,
    };
    if (qdone(Q)) return 1;
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_CONSTRUCTION, 10));
    DV_TRY(bank_except(NULL));
    DV_TRY(need("beer", 1));

    DV_TRY(go(2639, 3219, 0, 2) && QTALK(EFFIGY, "Sure, why not."));
    DV_TRY(expect(qvar(Q) == 2, "Effigy did not start Tower of Life"));

    DV_TRY(go(2650, 3227, 0, 2) && QTALK(BONAFIDO));
    DV_TRY(expect(qvar(Q) == 4, "Bonafido did not advance to 4"));

    DV_TRY(go(2645, 3229, 0, 2) && QTALK(BLACKEYE, "Three", "Torn curtains", "10 clay pieces"));
    DV_TRY(expect(held(O("tol_player_construction_hardhat")), "hard hat not received"));
    DV_TRY(go(2643, 3226, 0, 2) && QTALK(THEGUNS));
    DV_TRY(expect(held(O("tol_player_construction_shirt")), "shirt not received"));
    DV_TRY(go(2651, 3212, 0, 2) && QLOC(PLANT, 2651, 3212, 0, 1));
    DV_TRY(expect(held(O("tol_player_construction_trousers")), "trousers not received"));
    DV_TRY(go(2645, 3224, 0, 2));
    uint32_t nf = spawn_near(NOFINGERS, 2645, 3224, 0);
    DV_TRY(q_npc(nf, 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(q_npc(nf, 3, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(held(O("tol_player_construction_boots")), "boots not received"));

    DV_TRY(wear(O("tol_player_construction_hardhat")) && wear(O("tol_player_construction_shirt")) &&
           wear(O("tol_player_construction_trousers")) && wear(O("tol_player_construction_boots")));
    DV_TRY(go(2650, 3227, 0, 2) &&
           QTALK(BONAFIDO, "Tea", "Whistle for attention", "Your legs are getting a bit cold", "Carry on, it'll fix itself"));
    DV_TRY(expect(qvar(Q) == 6, "Bonafido builder test failed"));

    /* Enter tower and repair pressure machine (plane 1), pipe machine (plane 2), and cage (plane 3). */
    DV_TRY(go(2649, 3225, 0, 1) && QLOC(DOOR, 2649, 3225, 0, 1));
    UNTIL(AG->p.y <= 3224, 10);

    for (int i = 0; i < 4; i++) DV_TRY(QLOC(CR_WHEEL, 2649, 3218, 0, 1));
    for (int i = 0; i < 3; i++) DV_TRY(QLOC(CR_SHEET, 2649, 3218, 0, 1));
    for (int i = 0; i < 4; i++) DV_TRY(QLOC(CR_BALL, 2649, 3218, 0, 1));
    DV_TRY(QLOC(STAIR_UP, 2644, 3219, 0, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(PRES, 2648, 3222, 1, 1, "Plug all four leaks and balance the pressure valves"));

    DV_TRY(QLOC(STAIR_DN, 2644, 3219, 1, 1));
    UNTIL(AG->plane == 0, 10);
    for (int i = 0; i < 4; i++) DV_TRY(QLOC(CR_PIPE, 2649, 3218, 0, 1));
    for (int i = 0; i < 5; i++) DV_TRY(QLOC(CR_RING, 2649, 3218, 0, 1));
    for (int i = 0; i < 6; i++) DV_TRY(QLOC(CR_RIVETS, 2649, 3218, 0, 1));
    DV_TRY(QLOC(STAIR_UP, 2644, 3219, 0, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_UP, 2652, 3219, 1, 1));
    UNTIL(AG->plane == 2, 10);
    DV_TRY(QLOC(PIPE, 2649, 3214, 2, 1, "Fit and rivet all four pipe sections into place"));

    DV_TRY(QLOC(STAIR_DN, 2652, 3219, 2, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_DN, 2644, 3219, 1, 1));
    UNTIL(AG->plane == 0, 10);
    for (int i = 0; i < 5; i++) DV_TRY(QLOC(CR_BAR, 2649, 3218, 0, 1));
    for (int i = 0; i < 4; i++) DV_TRY(QLOC(CR_GLUE, 2649, 3218, 0, 1));
    DV_TRY(QLOC(STAIR_UP, 2644, 3219, 0, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_UP, 2652, 3219, 1, 1));
    UNTIL(AG->plane == 2, 10);
    DV_TRY(QLOC(LAD_UP, 2647, 3221, 2, 1));
    UNTIL(AG->plane == 3, 10);
    DV_TRY(QLOC(CAGE, 2648, 3217, 3, 1, "Weld all four sides of the cage frame"));
    DV_TRY(expect(qvar(Q) == 8, "machines not all fixed"));

    /* Report to Effigy -> climb to plane 3 cutscene -> Effigy -> guide Homunculus -> Effigy -> basement Homunculus. */
    DV_TRY(QLOC(LAD_DN, 2647, 3221, 3, 1));
    UNTIL(AG->plane == 2, 10);
    DV_TRY(QLOC(STAIR_DN, 2652, 3219, 2, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_DN, 2644, 3219, 1, 1));
    UNTIL(AG->plane == 0, 10);
    DV_TRY(go(2649, 3224, 0, 1) && QLOC(DOOR, 2649, 3225, 0, 1));
    UNTIL(AG->p.y >= 3225, 10);
    DV_TRY(go(2639, 3219, 0, 2) && QTALK(EFFIGY));
    DV_TRY(expect(qvar(Q) == 11, "Effigy did not advance to 11"));

    DV_TRY(go(2649, 3225, 0, 1) && QLOC(DOOR, 2649, 3225, 0, 1));
    UNTIL(AG->p.y <= 3224, 10);
    DV_TRY(QLOC(STAIR_UP, 2644, 3219, 0, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_UP, 2652, 3219, 1, 1));
    UNTIL(AG->plane == 2, 10);
    DV_TRY(QLOC(LAD_UP, 2647, 3221, 2, 1));
    UNTIL(AG->plane == 3, 10);
    DV_TRY(expect(qvar(Q) == 12, "Homunculus cutscene did not fire"));

    DV_TRY(QLOC(LAD_DN, 2647, 3221, 3, 1));
    UNTIL(AG->plane == 2, 10);
    DV_TRY(QLOC(STAIR_DN, 2652, 3219, 2, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_DN, 2644, 3219, 1, 1));
    UNTIL(AG->plane == 0, 10);
    DV_TRY(go(2649, 3224, 0, 1) && QLOC(DOOR, 2649, 3225, 0, 1));
    UNTIL(AG->p.y >= 3225, 10);
    DV_TRY(go(2639, 3219, 0, 2) && QTALK(EFFIGY));
    DV_TRY(expect(qvar(Q) == 14, "Effigy did not advance to 14"));

    DV_TRY(go(2649, 3225, 0, 1) && QLOC(DOOR, 2649, 3225, 0, 1));
    UNTIL(AG->p.y <= 3224, 10);
    DV_TRY(QLOC(STAIR_UP, 2644, 3219, 0, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_UP, 2652, 3219, 1, 1));
    UNTIL(AG->plane == 2, 10);
    DV_TRY(QLOC(LAD_UP, 2647, 3221, 2, 1));
    UNTIL(AG->plane == 3, 10);
    DV_TRY(QTALK(HOM_TOP, "Guide the Homunculus toward Logic"));
    DV_TRY(expect(qvar(Q) == 16, "Homunculus top did not advance to 16"));

    DV_TRY(QLOC(LAD_DN, 2647, 3221, 3, 1));
    UNTIL(AG->plane == 2, 10);
    DV_TRY(QLOC(STAIR_DN, 2652, 3219, 2, 1));
    UNTIL(AG->plane == 1, 10);
    DV_TRY(QLOC(STAIR_DN, 2644, 3219, 1, 1));
    UNTIL(AG->plane == 0, 10);
    DV_TRY(go(2649, 3224, 0, 1) && QLOC(DOOR, 2649, 3225, 0, 1));
    UNTIL(AG->p.y >= 3225, 10);
    DV_TRY(go(2639, 3219, 0, 2) && QTALK(EFFIGY));

    DV_TRY(go(2649, 3225, 0, 1) && QLOC(DOOR, 2649, 3225, 0, 1));
    UNTIL(AG->p.y <= 3224, 10);
    DV_TRY(QLOC(TRAPDOOR, 2648, 3212, 0, 1));
    UNTIL(AG->p.y > 4300, 15);
    DV_TRY(go(3038, 4395, 0, 2) && QTALK(HOM_BASE));
    return qdone(Q) ? 1 : dv_fail("Tower of Life not done (progress %d)", qvar(Q));
}

static int q_eagles_peak(void) {
    enum {
        Q = OSRS_QUEST_EAGLESPEAK,
        CHARLIE = 1495, NICK_NEST = 2023, NICK_CAMP = 2024, GUARD = 1490, ASYFF = 2887, KEBBIT = 1494,
        BOOKS = 19787, OUTCROP = 19790, CAVE_EXIT = 19891, FEATHERS = 19922,
        P3_IN = 19909, P3_OUT = 19906, W1 = 19976, W2 = 19977, W3 = 19978, W4 = 19979, PED3 = 19984,
        P2_IN = 19903, P2_OUT = 19900, PED2 = 19473, TR1 = 19458, TR2 = 19461, OPENING = 19456,
        P1_IN = 19897, P1_OUT = 19894, SEED_DISP = 19919, L1 = 19946, L3 = 19948, L4 = 19949,
        F4A = 19944, F4 = 19939, F3A = 19943, F3 = 19938, F2B = 19942, PED1 = 19950,
        EAGLE_GATE = 19843,
    };
    if (qdone(Q)) return 1;
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_HUNTER, 27));
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("shark"), 6));
    while (held(O("shark")) > 6) DV_TRY(drop(O("shark")));

    DV_TRY(go(2607, 3264, 0, 2) &&
           QTALK(CHARLIE, "Ah, you sound like someone who needs a quest doing!", "Sure. Any idea where I should start looking?"));
    DV_TRY(expect(qvar(Q) == 5, "Charlie did not start Eagles' Peak"));

    DV_TRY(go(2319, 3505, 0, 1) && QLOC(BOOKS, 2319, 3506, 0, 1));
    DV_TRY(expect(qvar(Q) == 10 && held(O("hunting_book_of_birds")), "Bird book not taken"));
    DV_TRY(inv_op(O("hunting_book_of_birds"), 1) && qafter(QSEQ()));
    DV_TRY(expect(held(O("eaglepeak_metal_feather")), "Metal feather not obtained"));

    DV_TRY(go(2328, 3495, 0, 1) && QUSE_LOC(O("eaglepeak_metal_feather"), OUTCROP, 2328, 3494, 0));
    DV_TRY(expect(qvar(Q) == 15, "cave did not open"));
    DV_TRY(QLOC(OUTCROP, 2328, 3494, 0, 1));
    UNTIL(AG->plane == 3 && AG->p.y > 4900, 15);

    /* Shout across to Nickolaus, grab 10 giant eagle feathers, leave cave, have Asyff craft disguises. */
    DV_TRY(go(2005, 4967, 3, 1));
    DV_TRY(q_npc(spawn_near(NICK_NEST, 2006, 4959, 3), 1, OSRS_OBJ_NONE,
                 QSEQ("The Ardougne zookeeper sent me to find you.", "Well if you gave me a ferret I could take it back for you.",
                      "Could I help at all?")));
    DV_TRY(expect(qvar(Q) == 20, "Nickolaus did not advance Eagles' Peak to 20"));
    for (int i = 0; i < 10; i++) DV_TRY(QLOC(FEATHERS, 2003, 4969, 3, 1));
    DV_TRY(go(1994, 4983, 3, 1) && QLOC(CAVE_EXIT, 1993, 4983, 3, 1));
    UNTIL(AG->plane == 0 && AG->p.y < 3600, 15);

    DV_TRY(need("yellowdye", 1) && need("swamp_tar", 1) && earn(100));
    DV_TRY(go(3280, 3397, 0, 2) &&
           QTALK(ASYFF, "I've got the feathers and materials you requested.", "Okay, here are the materials. Eagle me up."));
    DV_TRY(expect(held(O("hunting_eagle_cape")) >= 2 && held(O("hunting_fake_beak")) >= 2, "Asyff did not craft disguises"));

    /* Return to Eagles' Peak cavern for all three feather puzzles. */
    DV_TRY(go(2328, 3495, 0, 1) && QLOC(OUTCROP, 2328, 3494, 0, 1));
    UNTIL(AG->plane == 3 && AG->p.y > 4900, 15);

    /* Puzzle 3: Bronze feather */
    DV_TRY(go(1986, 4949, 3, 1) && QLOC(P3_IN, 1986, 4949, 3, 1));
    UNTIL(AG->plane == 2, 15);
    DV_TRY(QLOC(W1, 1974, 4914, 2, 1) && QLOC(W2, 1974, 4914, 2, 1) && QLOC(W3, 1974, 4914, 2, 1) && QLOC(W4, 1974, 4914, 2, 1));
    DV_TRY(go(1974, 4913, 2, 1) && q_dyn_loc(PED3, 1, QSEQ()));
    DV_TRY(expect(held(O("eaglepeak_crystal_feather3")), "Bronze feather not taken"));
    DV_TRY(QLOC(P3_OUT, 1974, 4907, 2, 1));
    UNTIL(AG->plane == 3, 15);

    /* Puzzle 2: Silver feather */
    DV_TRY(go(1986, 4972, 3, 1) && QLOC(P2_IN, 1986, 4972, 3, 1));
    UNTIL(AG->plane == 2, 15);
    DV_TRY(QLOC(PED2, 1947, 4873, 2, 1) && QLOC(TR1, 1961, 4875, 2, 1) && QLOC(TR2, 1967, 4879, 2, 1) && QLOC(OPENING, 1971, 4886, 2, 1));
    uint32_t kb = owned_spawn(KEBBIT);
    DV_TRY(expect(kb != WORLD_NONE32, "kebbit did not spawn"));
    DV_TRY(q_npc(kb, 3, OSRS_OBJ_NONE, QSEQ("Taunt the kebbit.")));
    DV_TRY(expect(held(O("eaglepeak_crystal_feather2")), "Silver feather not taken"));
    DV_TRY(QLOC(P2_OUT, 1947, 4868, 2, 1));
    UNTIL(AG->plane == 3, 15);

    /* Puzzle 1: Golden feather */
    DV_TRY(go(2023, 4982, 3, 1) && QLOC(P1_IN, 2023, 4982, 3, 1));
    UNTIL(AG->plane == 2, 15);
    for (int i = 0; i < 5; i++) DV_TRY(QLOC(SEED_DISP, 1958, 4906, 2, 1));
    DV_TRY(QLOC(L4, 1978, 4891, 2, 1) && QUSE_LOC(O("eaglepeak_bird_seed"), F4A, 1972, 4892, 2) &&
           QUSE_LOC(O("eaglepeak_bird_seed"), F4, 1966, 4890, 2));
    DV_TRY(QLOC(L3, 1943, 4911, 2, 1) && QUSE_LOC(O("eaglepeak_bird_seed"), F3A, 1962, 4901, 2) &&
           QUSE_LOC(O("eaglepeak_bird_seed"), F3, 1962, 4894, 2));
    DV_TRY(QLOC(L1, 1935, 4902, 2, 1) && QUSE_LOC(O("eaglepeak_bird_seed"), F2B, 1947, 4907, 2));
    DV_TRY(QLOC(PED1, 1928, 4907, 2, 1));
    DV_TRY(expect(held(O("eaglepeak_crystal_feather1")), "Golden feather not taken"));
    DV_TRY(QLOC(P1_OUT, 1957, 4908, 2, 1));
    UNTIL(AG->plane == 3, 15);

    /* Don disguise, open Eagle gate past eagle guard, free Nickolaus, exit via guard + gate, catch ferret at camp, deliver to Charlie. */
    DV_TRY(wear(O("hunting_eagle_cape")) && wear(O("hunting_fake_beak")));
    DV_TRY(go(2002, 4947, 3, 1));
    DV_TRY(QUSE_LOC(O("eaglepeak_crystal_feather1"), EAGLE_GATE, 2003, 4947, 3));
    DV_TRY(QUSE_LOC(O("eaglepeak_crystal_feather2"), EAGLE_GATE, 2003, 4947, 3));
    DV_TRY(QUSE_LOC(O("eaglepeak_crystal_feather3"), EAGLE_GATE, 2003, 4947, 3));
    DV_TRY(QLOC(EAGLE_GATE, 2003, 4947, 3, 1));
    UNTIL(AG->p.y >= 4956, 15);
    DV_TRY(expect(AG->p.y >= 4956, "did not enter eagle nest"));

    DV_TRY(go(2006, 4958, 3, 2) && QTALK(NICK_NEST));
    DV_TRY(expect(qvar(Q) == 25, "Nickolaus was not freed"));

    DV_TRY(go(2007, 4958, 3, 0));
    uint32_t gd = spawn_near(GUARD, 2007, 4954, 3);
    int gc = npc_class(gd, 1);
    for (int k = 0; k < 10 && !gc; k++) tick(), gc = npc_class(gd, 1);
    DV_TRY(expect(click(gc), "eagle guard Walk-past class masked"));
    UNTIL(AG->p.y <= 4953, 15);
    DV_TRY(go(2004, 4947, 3, 1) && QLOC(EAGLE_GATE, 2003, 4947, 3, 1));
    UNTIL(AG->p.x <= 2002, 15);
    DV_TRY(go(1994, 4983, 3, 1) && QLOC(CAVE_EXIT, 1993, 4983, 3, 1));
    UNTIL(AG->plane == 0 && AG->p.y < 3600, 15);

    DV_TRY(go(2318, 3503, 0, 2) &&
           QTALK(NICK_CAMP, "Well I was originally sent to find you because of a ferret.", "That sounds good to me."));
    DV_TRY(expect(qvar(Q) == 35 && held(O("hunting_ferret")), "ferret not received"));

    DV_TRY(go(2607, 3264, 0, 2) && QTALK(CHARLIE));
    return qdone(Q) && world_quest_unlock_open(W, (uint32_t)AI, OSRS_QUEST_UNLOCK_BOX_TRAPS)
               ? 1
               : dv_fail("Eagles' Peak not done or box traps still locked (progress %d)", qvar(Q));
}

static int q_spirits_of_the_elid(void) {
    enum {
        Q = OSRS_QUEST_SPIRITSOFTHEELID,
        AWUSAH = 4756, GHASLOR = 4745, SHIRATTI = 4760, SPIRIT = 4739, GENIE = 4738, TARGET = 4765,
        WHITE_G = 4743, GREY_G = 4744, BLACK_G = 4742,
        CUP_CLOSED = 10384, CUP_OPEN = 10385, ROOT = 6382, CAVE_EXIT = 10417,
        ROBE_DOOR = 10427, LAKE_DOOR = 10423, W_DOOR = 10420, G_DOOR = 10421, B_DOOR = 10419,
        CH_THIEVE = 10399, CH_MINE = 10396, CREVICE = 10416, ROPE_UP = 10434, GENIE_DOOR = 10431, STATUETTE = 10389,
    };
    if (qdone(Q)) return 1;
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_MAGIC, 33));
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_RANGED, 37));
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_MINING, 37));
    DV_TRY(bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_THIEVING, 37));
    DV_TRY(bank_except(NULL));
    DV_TRY(prepare(60, "shark", 0));

    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    uint16_t scim = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    DV_TRY(need("rune_sword", 1) && need("rune_mace", 1) && need("needle", 1) && need("thread", 2) && need("rope", 1) &&
           need("knife", 1) && need("bronze_pickaxe", 1) && need("unlit_candle", 1) && need("tinderbox", 1) &&
           need("airrune", 5) && need("lawrune", 2) && need("shantay_pass", 2) && need("water_skin4", 2));
    DV_TRY(use_on_item(O("tinderbox"), O("unlit_candle")));
    UNTIL(held(O("lit_candle")), 10);
    DV_TRY(expect(held(O("lit_candle")), "candle not lit"));
    DV_TRY(drop(O("tinderbox")));
    DV_TRY(get(O("shark"), 9));
    while (held(O("shark")) > 9) DV_TRY(drop(O("shark")));

    /* Nardah: Awusah -> Ghaslor -> Shiratti -> cupboard torn robes -> sew robes -> telegrab Ancestral key. */
    DV_TRY(go(3442, 2912, 0, 2) &&
           QTALK(AWUSAH, "What happened to the fountain?", "I'll help you find out what caused the curse."));
    DV_TRY(expect(qvar(Q) == 10, "Awusah did not start Spirits of the Elid"));
    DV_TRY(go(3441, 2933, 0, 2) &&
           QTALK(GHASLOR, "I am trying to find out the cause of this town's curse.", "River spirits, what are they?"));
    DV_TRY(expect(qvar(Q) == 20, "Ghaslor did not advance to 20"));
    DV_TRY(go(3424, 2929, 0, 2) && QTALK(SHIRATTI));

    DV_TRY(go(3421, 2930, 0, 1) && QLOC(CUP_CLOSED, 3420, 2930, 0, 1));
    DV_TRY(q_dyn_loc(CUP_OPEN, 2, QSEQ()));
    DV_TRY(expect(held(O("elid_robetop_torn")) && held(O("elid_robebottoms_torn")), "torn robes not found"));
    DV_TRY(use_on_item(O("needle"), O("elid_robetop_torn")));
    UNTIL(held(O("elid_robetop")), 10);
    DV_TRY(use_on_item(O("needle"), O("elid_robebottoms_torn")));
    UNTIL(held(O("elid_robebottoms")), 10);
    DV_TRY(expect(held(O("elid_robetop")) && held(O("elid_robebottoms")), "robes not sewn"));

    /* Telekinetic Grab the Ancestral key from behind the railing. */
    DV_TRY(go(3430, 2928, 0, 0));
    int tg = book_class(SKILL_SPELL_OBJ, 33);
    DV_TRY(expect(tg && mask()[WMASK_SPELL + tg], "Telekinetic Grab spell masked"));
    act[WHEAD_SPELL] = tg;
    tick();
    int kc = obj_take_class(O("elid_key"));
    for (int t = 0; t < 15 && !kc; t++) tick(), kc = obj_take_class(O("elid_key"));
    DV_TRY(expect(click(kc), "elid_key telegrab class masked"));
    UNTIL(held(O("elid_key")), 20);
    DV_TRY(expect(held(O("elid_key")), "Telekinetic Grab did not take Ancestral key"));
    if (held(O("needle"))) DV_TRY(drop(O("needle")));
    if (held(O("airrune"))) DV_TRY(drop(O("airrune")));
    if (held(O("lawrune"))) DV_TRY(drop(O("lawrune")));

    /* River Elid waterfall -> wear Robes of Elidinis -> unlock door -> defeat White (stab), Grey (slash), Black (crush) golems. */
    uint16_t old_body = AG->worn.obj[OSRS_WEARPOS_TORSO], old_legs = AG->worn.obj[OSRS_WEARPOS_LEGS];
    DV_TRY(go(3372, 3129, 0, 1) && use_on_loc(O("rope"), loc_near(ROOT, 3369, 3132, 0)));
    UNTIL(AG->p.y > 9500, 20);
    DV_TRY(expect(AG->p.y > 9500, "did not enter waterfall cave"));
    DV_TRY(wear(O("elid_robetop")) && wear(O("elid_robebottoms")));
    DV_TRY(go(3353, 9543, 0, 1) && QUSE_LOC(O("elid_key"), ROBE_DOOR, 3353, 9544, 0));
    UNTIL(AG->p.y >= 9545, 15);
    if (old_body != OSRS_OBJ_NONE && held(old_body)) DV_TRY(wear(old_body));
    if (old_legs != OSRS_OBJ_NONE && held(old_legs)) DV_TRY(wear(old_legs));

    /* White golem (weak to stab: rune sword) + Thieving channel */
    DV_TRY(wear(O("rune_sword")));
    DV_TRY(stance(0));
    DV_TRY(go(3365, 9543, 0, 1) && QLOC(W_DOOR, 3365, 9542, 0, 1));
    DV_TRY(kill_owned(WHITE_G));
    DV_TRY(go(3365, 9543, 0, 1) && QLOC(W_DOOR, 3365, 9542, 0, 1));
    UNTIL(AG->p.y <= 9541, 15);
    DV_TRY(go(3365, 9539, 0, 1) && QLOC(CH_THIEVE, 3365, 9538, 0, 1));
    DV_TRY(go(3365, 9541, 0, 1) && QLOC(W_DOOR, 3365, 9542, 0, 1));
    UNTIL(AG->p.y >= 9543, 15);

    /* Grey golem (weak to slash: scimitar) + Mining channel */
    if (scim != OSRS_OBJ_NONE && held(scim)) DV_TRY(wear(scim));
    DV_TRY(stance(0));
    DV_TRY(go(3373, 9547, 0, 1) && QLOC(G_DOOR, 3374, 9547, 0, 1));
    DV_TRY(kill_owned(GREY_G));
    DV_TRY(go(3373, 9547, 0, 1) && QLOC(G_DOOR, 3374, 9547, 0, 1));
    UNTIL(AG->p.x >= 3375, 15);
    DV_TRY(go(3377, 9547, 0, 1) && QLOC(CH_MINE, 3378, 9547, 0, 1));
    DV_TRY(go(3375, 9547, 0, 1) && QLOC(G_DOOR, 3374, 9547, 0, 1));
    UNTIL(AG->p.x <= 3373, 15);

    /* Black golem (weak to crush: rune mace) + Ranged target */
    DV_TRY(wear(O("rune_mace")));
    DV_TRY(stance(0));
    DV_TRY(go(3371, 9556, 0, 1) && QLOC(B_DOOR, 3372, 9556, 0, 1));
    DV_TRY(kill_owned(BLACK_G));
    if (scim != OSRS_OBJ_NONE && held(scim)) DV_TRY(wear(scim));
    DV_TRY(go(3371, 9556, 0, 1) && QLOC(B_DOOR, 3372, 9556, 0, 1));
    UNTIL(AG->p.x >= 3373, 15);
    uint32_t tg_npc = spawn_near(TARGET, 3379, 9556, 0);
    DV_TRY(go(3375, 9556, 0, 0));
    for (int t = 0; t < 200 && world_quest_view(AG, OSRS_QUEST_MULTI_NPC, TARGET) == 4763; t++) {
        WorldTarget wt = {.handle = tg_npc, .type = TARGET, .kind = WORLD_TARGET_NPC, .op = 2, .ap_range = 10};
        if (world_target_ap_reach(W, AG, &wt)) {
            int c = npc_class(tg_npc, 2);
            if (c) click(c);
        }
        tick();
    }
    DV_TRY(expect(world_quest_view(AG, OSRS_QUEST_MULTI_NPC, TARGET) != 4763, "ranging target not cleared"));
    DV_TRY(go(3373, 9556, 0, 1) && QLOC(B_DOOR, 3372, 9556, 0, 1));
    UNTIL(AG->p.x <= 3371, 15);

    /* Lake door -> Water spirits -> exit cave -> confront Awusah -> shoes -> sole -> Genie -> Statuette on plinth. */
    DV_TRY(go(3354, 9557, 0, 1) && QLOC(LAKE_DOOR, 3354, 9558, 0, 1));
    UNTIL(AG->p.y >= 9559, 15);
    DV_TRY(go(3367, 9586, 0, 2) &&
           QTALK(SPIRIT, "I come as an emissary from the people of Nardah.",
                 "Is there anything they can do to get their fountain working again?"));
    DV_TRY(expect(qvar(Q) == 30, "Water spirit did not advance to 30"));
    DV_TRY(go(3354, 9559, 0, 1) && QLOC(LAKE_DOOR, 3354, 9558, 0, 1));
    UNTIL(AG->p.y <= 9557, 15);
    DV_TRY(go(3353, 9545, 0, 1) && QUSE_LOC(O("elid_key"), ROBE_DOOR, 3353, 9544, 0));
    UNTIL(AG->p.y <= 9543, 15);
    DV_TRY(go(3348, 9536, 0, 1) && QLOC(CAVE_EXIT, 3347, 9533, 0, 1));
    UNTIL(AG->p.y < 3200, 15);

    DV_TRY(go(3442, 2912, 0, 2) && QTALK(AWUSAH));
    DV_TRY(expect(qvar(Q) == 35, "Awusah did not advance to 35"));
    DV_TRY(go(3439, 2913, 0, 1) && take(O("elid_shoes"), 20));
    DV_TRY(use_on_item(O("knife"), O("elid_shoes")));
    UNTIL(held(O("elid_sole")), 10);
    DV_TRY(expect(held(O("elid_sole")), "sole not cut from shoes"));

    DV_TRY(go(3373, 2905, 0, 1) && QUSE_LOC(O("rope"), CREVICE, 3373, 2906, 0));
    UNTIL(AG->p.y > 9200 && AG->p.y < 9400, 15);
    DV_TRY(go(3371, 9311, 0, 1) && QLOC(GENIE_DOOR, 3371, 9312, 0, 1));
    DV_TRY(go(3371, 9320, 0, 2) &&
           QTALK(GENIE, "I'm after a statue that was thrown down here.", "Maybe I can make a deal for it?", "Ok I agree to the deal."));
    DV_TRY(expect(qvar(Q) == 50 && held(O("elid_statuette")), "Genie did not give statuette"));
    DV_TRY(go(3371, 9313, 0, 1) && QLOC(GENIE_DOOR, 3371, 9312, 0, 1));
    DV_TRY(go(3373, 9306, 0, 1) && QLOC(ROPE_UP, 3373, 9305, 0, 1));
    UNTIL(AG->p.y < 3000, 15);

    DV_TRY(go(3426, 2929, 0, 1) && QUSE_LOC(O("elid_statuette"), STATUETTE, 3426, 2930, 0));
    return qdone(Q) ? 1 : dv_fail("Spirits of the Elid not done (progress %d)", qvar(Q));
}

/* ---- Making History ---- */

static int q_priest_in_peril(void);
static int ecto_tokens(uint32_t want, uint32_t sets, uint32_t spare);
static int ga_barrier(int in);

static int q_making_history(void) {
    enum { Q = OSRS_QUEST_MAKINGHISTORY, JORRAL = 3490, ERIN = 8722, DROALAK = 6128, MELINA = 6127, BLANIN = 3496, DRON = 3495, LATHAS = 9005 };
    if (qdone(Q)) return 1;
    DV_TRY(q_priest_in_peril());
    DV_TRY(q_restless_ghost());
    DV_TRY(ecto_tokens(5, 1, 0));
    DV_TRY(STASH("amulet_of_ghostspeak", "ectotoken"));
    DV_TRY(get(O("spade"), 1) && get(O("strung_sapphire_amulet"), 1) && get(O("ectotoken"), 2));
    if (AG->worn.obj[OSRS_WEARPOS_FRONT] != O("amulet_of_ghostspeak")) {
        if (!held(O("amulet_of_ghostspeak"))) DV_TRY(get(O("amulet_of_ghostspeak"), 1));
        DV_TRY(wear(O("amulet_of_ghostspeak")));
    }

    /* Outpost -> Jorral -> start quest. */
    DV_TRY(go(2437, 3347, 0, 2) && QTALK(JORRAL, "Tell me more.", "Ok, I'll make a stand for history!"));
    DV_TRY(expect(qvar(Q) == 1, "Jorral did not start Making History"));

    /* Erin the Silver Merchant -> Enchanted key -> dig chest north of Castle Wars -> open for journal. */
    DV_TRY(QTALK(ERIN, "Ask about the outpost."));
    DV_TRY(expect(held(O("makinghistory_key")), "Erin gave no enchanted key"));
    DV_TRY(go(2442, 3139, 0, 0) && inv_op(O("spade"), 1));
    UNTIL(held(O("makinghistory_chest")), 12);
    DV_TRY(expect(held(O("makinghistory_chest")), "spade dug up no chest"));
    DV_TRY(use_on_item(O("makinghistory_key"), O("makinghistory_chest")));
    UNTIL(held(O("makinghistory_journal")), 6);
    DV_TRY(expect(held(O("makinghistory_journal")), "key did not open chest"));

    /* Port Phasmatys -> Droalak -> Melina (strung sapphire amulet) -> Droalak (scroll). */
    DV_TRY(to_morytania() && ga_barrier(1));
    DV_TRY(QTALK(DROALAK));
    DV_TRY(QTALK(MELINA));
    DV_TRY(QTALK(DROALAK));
    DV_TRY(expect(held(O("makinghistory_scroll1")), "Droalak gave no scroll"));
    DV_TRY(ga_barrier(0));

    /* Rellekka -> Blanin -> Dron quiz. */
    DV_TRY(QTALK(BLANIN));
    DV_TRY(QTALK(DRON, "I'm after important answers.", "Why, you're the famous warrior Dron!", "An iron mace", "Breakfast", "Lunch", "Bunnies",
                 "Red", "36", "8", "Fifth and Fourth", "North East side of town", "Blanin", "Fluffy",
                 "12, but what does that have to do with anything?"));

    /* Outpost -> Jorral -> King Lathas -> Jorral completion! */
    DV_TRY(go(2437, 3347, 0, 2) && QTALK(JORRAL));
    DV_TRY(expect(qvar(Q) == 2 && held(O("makinghistory_letter1")), "Jorral gave no letter to King Lathas"));
    DV_TRY(QTALK(LATHAS));
    DV_TRY(expect(qvar(Q) == 3 && held(O("makinghistory_letter2")), "King Lathas gave no letter to Jorral"));
    DV_TRY(go(2437, 3347, 0, 2) && QTALK(JORRAL));
    return qdone(Q) && held(O("makinghistory_key")) ? 1 : dv_fail("Making History not done (progress %d)", qvar(Q));
}

/* ---- Monkey Madness I ---- */

static int q_monkey_madness_i(void) {
    enum {
        Q = OSRS_QUEST_MONKEYMADNESS1,
        NARNODE = 1423, CARANOCK = 1460, DAERO = 2020, WAYDAR = 2021, LUMDO = 2022,
        GARKOR = 7181, ZOOKNOCK = 7193, CHILD = 5268, MINDER = 5235, ZOO_MONKEY = 5279,
        KRUK = 7175, ELDER1 = 5277, ELDER2 = 5278, DEMON = 1443,
        SHIPYARD_GATE = 2438, PANEL = 4871, MARIM_GATE = 4787, JAIL_DOOR = 4799,
        U_DOOR = 4710, DENT_CRATE = 4715, HOLE_CRATE = 4714, MOULD_CRATE = 4724, CRATE_ROPE = 4728,
        DUNG_DOWN = 4780, DUNG_UP = 4781, TEMPLE_TRAP = 4879, TEMPLE_ROPE = 4881,
        BANANA_TREE = 4749, THRONE = 4771,
        WT_WEST_UP = 4775, WT_WEST_DN = 4777, WT_EAST_UP = 4774, WT_EAST_DN = 4776,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_tree_gnome_village());
    DV_TRY(q_grand_tree());
    DV_TRY(dt_prayer(43));
    DV_TRY(prepare(70, "shark", 0));
    DV_TRY(STASH());
    keep("banana");
    DV_TRY(get(O("gold_bar"), 1) && get(O("ball_of_wool"), 1) && get(O("mm_normal_monkey_bones"), 1));
    DV_TRY(get(O("4doseprayerrestore"), 6));
    while (held(O("4doseprayerrestore")) > 6) DV_TRY(drop(O("4doseprayerrestore")));
    DV_TRY(get(O("shark"), 10));
    while (held(O("shark")) > 10) DV_TRY(drop(O("shark")));
    DV_TRY(earn(200));
    uint16_t wep = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND];

    /* King Narnode -> G.L.O. Caranock (Shipyard) -> King Narnode -> Daero -> Hangar -> Panel -> Waydar -> Crash Island -> Lumdo -> Ape Atoll. */
    DV_TRY(QTALK(NARNODE, "Yes."));
    DV_TRY(expect(qvar(Q) == 1 && held(O("mm_gnome_royal_seal")), "Narnode did not start Monkey Madness I"));
    DV_TRY(go(2944, 3041, 0, 0) && QLOC(SHIPYARD_GATE, 2945, 3041, 0, 1));
    DV_TRY(QTALK(CARANOCK));
    DV_TRY(expect(qvar(Q) == 2, "Caranock did not advance Monkey Madness I"));
    DV_TRY(go(2946, 3041, 0, 0) && QLOC(SHIPYARD_GATE, 2945, 3041, 0, 1));
    DV_TRY(QTALK(NARNODE));
    DV_TRY(expect(qvar(Q) == 3 && held(O("mm_narnode_orders")), "Narnode gave no orders"));

    DV_TRY(go(2484, 3486, 1, 2));
    DV_TRY(q_npc(spawn_near(DAERO, 2484, 3486, 1), 1, OSRS_OBJ_NONE, QSEQ("Leave...", "Who is it?")));
    DV_TRY(expect(AG->p.y > 9800, "Daero did not take agent to Hangar"));
    DV_TRY(QLOC(PANEL, 2394, 9883, 0, 1, "Align Left Wing (North-West)", "Calibrate Rudder (Centre)", "Engage Thruster (Full)"));
    DV_TRY(q_npc(spawn_near(DAERO, 2392, 9890, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(q_npc(spawn_near(WAYDAR, 2392, 9895, 0), 1, OSRS_OBJ_NONE, QSEQ("Yes.")));
    DV_TRY(expect(AG->p.x >= 2880 && AG->p.y < 2760, "Waydar did not fly to Crash Island"));
    DV_TRY(q_npc(spawn_near(LUMDO, 2891, 2724, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(q_npc(spawn_near(WAYDAR, 2897, 2727, 0), 1, OSRS_OBJ_NONE, QSEQ("I cannot convince Lumdo to take us to the island.")));
    DV_TRY(q_npc(spawn_near(LUMDO, 2891, 2724, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(AG->p.x <= 2815 && AG->p.y <= 2720, "Lumdo did not row to Ape Atoll"));

    /* Ape Atoll: Marim gate arrest -> Jail escape -> Garkor -> Dentures & M'amulet mould -> Zooknock -> Temple basement -> M'speak amulet. */
    retaliate(0);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    DV_TRY(go(2720, 2765, 0, 0) && QLOC(MARIM_GATE, 2719, 2766, 0, 1));
    DV_TRY(expect(AG->p.x == 2772 && AG->p.y == 2797, "not arrested into Ape Atoll jail"));
    DV_TRY(QLOC(JAIL_DOOR, 2771, 2795, 0, 1));
    DV_TRY(expect(AG->p.y <= 2794, "did not escape Ape Atoll jail"));
    DV_TRY(QTALK(GARKOR));
    DV_TRY(expect(qvar(Q) == 4, "Garkor did not advance to stage 4"));

    DV_TRY(go(2764, 2763, 0, 0) && QLOC(U_DOOR, 2764, 2764, 0, 1));
    DV_TRY(QLOC(DENT_CRATE, 2767, 2769, 0, 1, "Yes."));
    DV_TRY(expect(held(O("mm_monkey_dentures")), "no monkey dentures"));
    DV_TRY(QLOC(HOLE_CRATE, 2769, 2765, 0, 1, "Yes, I'm sure."));
    DV_TRY(expect(AG->p.y > 9150, "did not drop into crate basement"));
    DV_TRY(QLOC(MOULD_CRATE, 2782, 9172, 0, 1, "Yes."));
    DV_TRY(expect(held(O("mm_monkey_amulet_mould")), "no M'amulet mould"));
    DV_TRY(QLOC(CRATE_ROPE, 2798, 9169, 0, 1));
    UNTIL(AG->p.y < 3000, 15);

    /* Ape Atoll Dungeon -> Zooknock -> Enchanted bar -> Temple of Marimbo basement -> M'speak amulet. */
    DV_TRY(go(2764, 2703, 0, 1) && QLOC(DUNG_DOWN, 2763, 2703, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(2804, 9145, 0, 2) && QTALK(ZOOKNOCK, "Give amulet ingredients to Zooknock."));
    DV_TRY(expect(held(O("mm_enchanted_gold_bar")) && held(O("mm_monkey_amulet_mould")), "Zooknock gave no enchanted bar"));
    DV_TRY(go(2764, 9103, 0, 1) && QLOC(DUNG_UP, 2763, 9103, 0, 1));
    UNTIL(AG->p.y < 3000, 15);
    DV_TRY(go(2807, 2785, 0, 1) && QLOC(TEMPLE_TRAP, 2807, 2785, 0, 1));
    DV_TRY(expect(AG->p.y > 9180, "did not enter Temple of Marimbo basement"));
    DV_TRY(use_on_item(O("mm_monkey_amulet_mould"), O("mm_enchanted_gold_bar")));
    DV_TRY(use_on_item(O("ball_of_wool"), O("mm_amulet_of_monkey_speak_without_string")));
    DV_TRY(expect(held(O("mm_amulet_of_monkey_speak")), "M'speak amulet not crafted"));
    DV_TRY(QLOC(TEMPLE_ROPE, 2808, 9201, 0, 1));
    UNTIL(AG->p.y < 3000, 15);

    /* Monkey Child (5 bananas -> Monkey talisman) -> Zooknock (Karamjan monkey greegree). */
    DV_TRY(wear(O("mm_amulet_of_monkey_speak")));
    for (int k = 0; k < 5; k++) DV_TRY(QLOC(BANANA_TREE, 2744, 2796, 0, 1));
    DV_TRY(QTALK(CHILD, "Well I'll be a monkey's uncle!", "How many bananas did Aunty want?"));
    DV_TRY(QTALK(CHILD));
    DV_TRY(expect(held(O("mm_monkey_talisman")), "Monkey Child gave no talisman"));
    DV_TRY(go(2764, 2703, 0, 1) && QLOC(DUNG_DOWN, 2763, 2703, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(2804, 9145, 0, 2) && QTALK(ZOOKNOCK));
    DV_TRY(expect(qvar(Q) == 5 && held(O("mm_monkey_greegree_for_normal_monkey")), "Zooknock crafted no greegree"));
    DV_TRY(go(2764, 9103, 0, 1) && QLOC(DUNG_UP, 2763, 9103, 0, 1));
    UNTIL(AG->p.y < 3000, 15);
    dv_prayer = -1;

    /* Leave Ape Atoll -> Ardougne Zoo monkey rescue -> return to Ape Atoll. */
    DV_TRY(q_npc(spawn_near(LUMDO, 2803, 2707, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x >= 2880, 15);
    DV_TRY(q_npc(spawn_near(WAYDAR, 2897, 2727, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.y > 3400, 15);
    DV_TRY(go(2595, 3277, 0, 1) && wear(O("mm_monkey_greegree_for_normal_monkey")));
    DV_TRY(q_npc(spawn_near(MINDER, 2595, 3277, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(AG->p.x == 2602 && AG->p.y == 3278, "not placed in Ardougne Zoo monkey cage"));
    DV_TRY(q_npc(spawn_near(ZOO_MONKEY, 2602, 3279, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(held(O("mm_monkey_in_backpack")), "zoo monkey did not enter backpack"));
    DV_TRY(remove_worn(OSRS_WEARPOS_RIGHT_HAND));
    DV_TRY(q_npc(spawn_near(MINDER, 2595, 3277, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    DV_TRY(expect(AG->p.x == 2595 && AG->p.y == 3277, "Monkey Minder did not release agent from cage"));
    if (held(O("4doseprayerrestore")) < 2) DV_TRY(get(O("4doseprayerrestore"), 3));

    /* Return to Ape Atoll via Daero -> Waydar -> Lumdo. */
    DV_TRY(go(2484, 3486, 1, 2) && q_npc(spawn_near(DAERO, 2484, 3486, 1), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.y > 9800, 15);
    DV_TRY(q_npc(spawn_near(WAYDAR, 2392, 9895, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x >= 2880, 15);
    DV_TRY(q_npc(spawn_near(LUMDO, 2891, 2724, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x <= 2815, 15);

    /* Marim gate (greegree) -> Garkor -> Kruk -> Elder Guard -> Awowogei -> Garkor (10th squad sigil). */
    DV_TRY(wear(O("mm_monkey_greegree_for_normal_monkey")));
    DV_TRY(go(2720, 2765, 0, 0) && QLOC(MARIM_GATE, 2719, 2766, 0, 1));
    DV_TRY(expect(AG->p.y >= 2767, "Marim gate did not open with greegree"));
    DV_TRY(QTALK(GARKOR));
    DV_TRY(expect(qvar(Q) == 6, "Garkor did not advance to stage 6"));
    DV_TRY(go(2720, 2767, 0, 0) && QLOC(MARIM_GATE, 2719, 2766, 0, 1));
    DV_TRY(go(2714, 2766, 0, 0) && QLOC(WT_WEST_UP, 2713, 2766, 0, 1));
    DV_TRY(expect(AG->plane == 2, "did not climb west watchtower ladder"));
    DV_TRY(go(2728, 2766, 2, 0) && QLOC(WT_EAST_DN, 2729, 2766, 2, 1));
    DV_TRY(expect(AG->plane == 0 && AG->p.x == 2728, "did not climb down to Kruk hill"));
    DV_TRY(QTALK(KRUK));
    DV_TRY(go(2728, 2766, 0, 0) && QLOC(WT_EAST_UP, 2729, 2766, 0, 1));
    DV_TRY(expect(AG->plane == 2, "did not climb back up from Kruk hill"));
    DV_TRY(go(2714, 2766, 2, 0) && QLOC(WT_WEST_DN, 2713, 2766, 2, 1));
    DV_TRY(expect(AG->plane == 0 && AG->p.x == 2714, "did not climb down west watchtower ladder"));
    DV_TRY(go(2720, 2765, 0, 0) && QLOC(MARIM_GATE, 2719, 2766, 0, 1));
    DV_TRY(go(2801, 2756, 0, 0) &&
           q_npc(spawn_near(ELDER2, 2801, 2757, 0), 1, OSRS_OBJ_NONE, QSEQ("I must speak with Awowogei on a subject of great import.")));
    DV_TRY(expect(AG->p.y >= 2759, "Elder Guard did not admit to throne room"));
    DV_TRY(QLOC(THRONE, 2802, 2765, 0, 1));
    DV_TRY(expect(!held(O("mm_monkey_in_backpack")), "Awowogei did not take monkey"));
    {
        uint32_t e1 = spawn_near(ELDER1, 2798, 2760, 0);
        for (int t = 0; t < 120 && (W->npcs[e1].x < 2796 || W->npcs[e1].y < 2759); t++) tick();
        DV_TRY(go(2799, 2760, 0, 1));
        DV_TRY(q_talk_from_here(e1, QSEQ("I would like to leave now.")));
    }
    DV_TRY(QTALK(GARKOR));
    DV_TRY(expect(qvar(Q) == 7 && held(O("mm_sigil")), "Garkor gave no 10th squad sigil"));

    /* Final battle: re-equip combat gear, Protect from Magic, wear 10th squad sigil, slay Jungle Demon! */
    if (wep != OSRS_OBJ_NONE && held(wep)) DV_TRY(wear(wep));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    ticks(3);
    int sig_slot = inv_slot(O("mm_sigil"));
    UNTIL(sig_slot >= 0 && mask()[WMASK_EQUIP + 1 + sig_slot], 10);
    DV_TRY(expect(sig_slot >= 0 && mask()[WMASK_EQUIP + 1 + sig_slot], "mm_sigil equip masked"));
    act[WHEAD_EQUIP] = 1 + sig_slot;
    tick();
    UNTIL(AG->plane == 1 && owned_spawn(DEMON) != WORLD_NONE32, 10);
    DV_TRY(expect(AG->plane == 1 && owned_spawn(DEMON) != WORLD_NONE32, "10th squad sigil did not enter Jungle Demon arena"));
    DV_TRY(kill_owned(DEMON) && qafter(QSEQ()));
    dv_prayer = -1;
    DV_TRY(expect(qvar(Q) == 8 && AG->plane == 0, "Jungle Demon not defeated"));

    /* Clear 4 slots for 10k coins + 3 diamonds, complete with King Narnode, claim Daero combat training. */
    while (osrs_obj_inv_free_slots(&AG->inv) < 4 && held(O("shark"))) DV_TRY(drop(O("shark")));
    while (osrs_obj_inv_free_slots(&AG->inv) < 4 && held(O("mm_monkey_amulet_mould"))) DV_TRY(drop(O("mm_monkey_amulet_mould")));
    DV_TRY(QTALK(NARNODE));
    DV_TRY(expect(qdone(Q), "Monkey Madness I not done"));
    DV_TRY(go(2484, 3486, 1, 2) &&
           q_npc(spawn_near(DAERO, 2484, 3486, 1), 1, OSRS_OBJ_NONE,
                 QSEQ("I'm ready for my 10th Squad training.", "Attack and Defence (35k Attack/Defence, 20k Strength/Hitpoints)")));
    return expect(qdone(Q) && world_quest_unlock_open(W, (uint32_t)AI, OSRS_QUEST_UNLOCK_DRAGON_SCIMITAR),
                  "Monkey Madness I / Dragon scimitar unlock missing");
}

/* ---- Dragon Slayer II ---- */

static int ds2_fossil_quick_travel(void) {
    if (AG->p.x >= 3600 && AG->p.y >= 3700) return 1;
    DV_TRY(go(3362, 3445, 0, 2));
    uint32_t guard = spawn_near(7767, 3362, 3446, 0);
    DV_TRY(q_npc(guard, 4, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x == 3724 && AG->p.y == 3807 && AG->plane == 0, 20);
    return expect(AG->p.x == 3724 && AG->p.y == 3807, "Barge guard Quick-Travel did not reach Fossil Island");
}

static int ds2_to_lithkren_dungeon(void) {
    enum {
        LOC_ROWBOAT = 29916, LOC_LITH_S1 = 32081, LOC_LITH_TRAP = 32084, LOC_LITH_SDOWN = 32080, LOC_LITH_LOWER = 32113,
    };
    DV_TRY(ds2_fossil_quick_travel());
    DV_TRY(go(3661, 3848, 0, 2) && QLOC(LOC_ROWBOAT, 3658, 3848, 0, 1));
    UNTIL(AG->p.x == 3582 && AG->p.y == 3973, 20);
    DV_TRY(go(3559, 4003, 0, 1) && QLOC(LOC_LITH_S1, 3558, 4003, 0, 1));
    UNTIL(AG->plane == 1, 15);
    DV_TRY(go(3554, 4000, 1, 1) && QLOC(LOC_LITH_TRAP, 3554, 3998, 1, 1));
    UNTIL(AG->plane == 0, 15);
    DV_TRY(go(3554, 4002, 0, 1) && QLOC(LOC_LITH_SDOWN, 3554, 4003, 0, 1));
    UNTIL(AG->p.y > 10000, 15);
    DV_TRY(go(3549, 10408, 0, 1) && QLOC(LOC_LITH_LOWER, 3549, 10410, 0, 1));
    UNTIL(AG->p.y >= 10412, 15);
    return expect(AG->p.y >= 10412, "did not reach Lithkren dungeon");
}

static int ds2_drink_any(const char* const* names, int n) {
    for (int k = 0; k < n; k++) {
        int s = inv_slot(O(names[k]));
        if (s >= 0) {
            UNTIL(mask()[WMASK_DRINK + 1 + s], 10);
            if (mask()[WMASK_DRINK + 1 + s]) {
                act[WHEAD_DRINK] = 1 + s;
                tick();
                return 1;
            }
        }
    }
    return 0;
}

static void ds2_sip_buffs(int antivenom) {
    static const char* const COMBAT[4] = {"1dose2combat", "2dose2combat", "3dose2combat", "4dose2combat"};
    static const char* const VENOM[4] = {"antivenom+1", "antivenom+2", "antivenom+3", "antivenom+4"};
    if (AG->p.current[OSRS_SKILL_STRENGTH] <= AG->p.base[OSRS_SKILL_STRENGTH] + 5) ds2_drink_any(COMBAT, 4);
    if (antivenom && (AG->c.toxin != WORLD_TOXIN_NONE || W->tick + 20 >= AG->c.q->venom_immune_until)) ds2_drink_any(VENOM, 4);
}

static int ds2_kill_boss(uint16_t npc, int pray, int antivenom) {
    uint32_t i = WORLD_NONE32;
    for (int t = 0; t < 20 && (i = owned_spawn(npc)) == WORLD_NONE32; t++) tick();
    if (i == WORLD_NONE32) return dv_fail("owned npc %u never appeared", npc);
    dv_prayer = pray;
    upkeep();
    tick();
    ds2_sip_buffs(antivenom);
    uint32_t kills = W->tally[AI].kills, deaths = W->tally[AI].deaths;
    int gone = 0, no_class = 0, prev_hp = AG->p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 6000; t++) {
        if (W->tally[AI].kills != kills && (!world_npc_targetable(&W->npcs[i]) || !world_npc_active(W, i))) {
            dv_prayer = -1;
            return 1;
        }
        kills = W->tally[AI].kills;
        if (W->tally[AI].deaths != deaths) {
            dv_prayer = -1;
            return dv_fail("died fighting npc %u spawn %u", npc, i);
        }
        if (AG->p.current[OSRS_SKILL_HITPOINTS] < prev_hp && dv_trace) {
            dv_note("DS2 boss %u hit: hp %d->%d pray %d prayers_on 0x%x toxin %u v_imm %u/%u npc_hp %d", npc, prev_hp,
                    AG->p.current[OSRS_SKILL_HITPOINTS], AG->p.current[OSRS_SKILL_PRAYER], AG->c.prayers_on, AG->c.toxin,
                    W->tick, AG->c.q->venom_immune_until, W->combat.npc[i].hp);
        }
        prev_hp = AG->p.current[OSRS_SKILL_HITPOINTS];
        if (!world_npc_targetable(&W->npcs[i])) {
            if (++gone > 12) {
                dv_prayer = -1;
                return dv_fail("target %u gone", npc);
            }
            upkeep();
            tick();
            continue;
        }
        if (antivenom && (AG->c.toxin != WORLD_TOXIN_NONE || W->tick + 15 >= AG->c.q->venom_immune_until)) ds2_sip_buffs(1);
        else if (AG->p.current[OSRS_SKILL_STRENGTH] <= AG->p.base[OSRS_SKILL_STRENGTH] + 5) ds2_sip_buffs(0);
        if (AG->ix.kind == WORLD_TARGET_NONE && W->combat.npc[i].def != WORLD_NONE16) {
            int c = npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op);
            if (c) act[WHEAD_PRIMARY] = c, no_class = 0;
            else if (++no_class > 8 && !go_npc(i)) {
                dv_prayer = -1;
                return 0;
            }
        }
        upkeep();
        tick();
    }
    dv_prayer = -1;
    return dv_fail("boss %u timed out (npc_hp=%d)", npc, W->combat.npc[i].hp);
}

static int ds2_stock_dragon_kit(int galvek) {
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    if (coins() < (galvek ? 300000 : 180000)) DV_TRY(earn(galvek ? 350000 : 280000));
    DV_TRY(gear_up());
    if (qdone(OSRS_QUEST_MONKEYMADNESS1) && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != O("dragon_scimitar")) {
        DV_TRY(get(O("dragon_scimitar"), 1) && wear(O("dragon_scimitar")));
    }
    if (AG->worn.obj[OSRS_WEARPOS_LEFT_HAND] != O("antidragonbreathshield")) {
        if (!held(O("antidragonbreathshield"))) DV_TRY(get(O("antidragonbreathshield"), 1));
        DV_TRY(wear(O("antidragonbreathshield")));
    }
    DV_TRY(get(O("4dose2combat"), galvek ? 3 : 2) && cap_held(O("4dose2combat"), galvek ? 3 : 2));
    if (!galvek) DV_TRY(get(O("antivenom+4"), 1) && cap_held(O("antivenom+4"), 1));
    DV_TRY(get(O("4doseprayerrestore"), galvek ? 21 : 12) && cap_held(O("4doseprayerrestore"), galvek ? 21 : 12));
    DV_TRY(get(O("dark_crab"), galvek ? 2 : 6) && cap_held(O("dark_crab"), galvek ? 2 : 6));
    return 1;
}

/** Full Dragon Slayer II playthrough through world_drive.h action heads (shared by achieve goal & standalone E2E). */
static int q_dragon_slayer_ii_body(void) {
    enum {
        Q = OSRS_QUEST_DRAGONSLAYER2,
        ALEC = 7950, ELLEN = 8038,
        DALLAS_MUSA = 7325, DALLAS_LAIR = 7326, DALLAS_LAB = 7492, DALLAS_FOSSIL = 7493,
        DALLAS_LITHKREN = 7495, DALLAS_DUNG = 7496,
        JARDRIC_CAMP = 7497, BOB_LUNAR = 7501, BOB_VARROCK = 7503,
        SPHINX = 4209, ONEIROMANCER = 3835, RELDO = 6203, SARAH = 8134, AVA = 4408, BRUNDT = 3926,
        TORFINN_REL = 7504, TORFINN_UNG = 7505, ROALD = 5215, AMIK = 4771, LATHAS = 9005,
        SPAWN = 8056, ROBERT = 8057, VORKATH = 8060,
        BLACK_DRAG = 8085, BRUT_RED = 8087, MITH_DRAG = 8089, ADDY_DRAG = 8090, RUNE_DRAG = 8091,
        GALVEK_FIRE = 8095, GALVEK_WATER = 8096, GALVEK_WIND = 8097, GALVEK_EARTH = 8098,
        LOC_VOLCANO = 18969, LOC_SECRET_WALL = 2606, LOC_TUNNEL = 29873, LOC_MURAL = 32203, LOC_LAB_EXIT = 32198,
        LOC_MAP = 29910, LOC_CHEST1 = 29911, LOC_CHEST2 = 29912, LOC_FUNGI = 29913, LOC_BUSH = 29914, LOC_TREE = 29915,
        LOC_ROWBOAT = 29916, LOC_SKEL = 29871, LOC_VAULT_DOOR = 29872,
        LOC_LUNAR_WELL = 14998, LOC_BRAZIER = 17025, LOC_DREAM_BARRIER = 32457,
        LOC_MAZE_IN = 32479, LOC_MAZE_MID = 30730, LOC_MAZE_OUT = 32480,
        LOC_BOOKCASE = 32462,
        LOC_CRATER_IN = 31990, LOC_CRATER_OUT = 25337, LOC_LAB_IN = 31999, LOC_LEVER = 32056, LOC_UNG_CHEST = 32053,
        LOC_TOMB_IN = 32403, LOC_TOMB = 29901, LOC_TOMB_DOOR = 32405,
        LOC_TOMB_LAD_R_TOP = 32397, LOC_TOMB_LAD_W_TOP = 32395,
        LOC_BUST_AIVAS = 29905, LOC_BUST_CAM = 29903, LOC_BUST_ROB = 29902, LOC_BUST_TRIS = 29904,
        LOC_PLINTH_N = 29906, LOC_PLINTH_S = 29907, LOC_PLINTH_E = 29908, LOC_PLINTH_W = 29909,
        LOC_WHIRLPOOL = 25274, LOC_MITH_DOOR = 25341, LOC_MITH_EXIT = 32208, LOC_ORB = 29899,
        LOC_AC_LRG_TOP = 25338, LOC_AC_CAVE_UP = 25339, LOC_AC_CAVE_DN = 25340, LOC_FORGE_UP = 32212, LOC_ANVIL = 32215,
        LOC_BATTLE = 29900, LOC_GUILD_BARRIER = 31616,
    };
    if (qdone(Q)) return 1;
    DV_TRY(bank_except(NULL));
    DV_TRY(earn(300000));

    /* Act 1: Alec Kincade -> Musa Point -> Crandor Lair -> Dragonkin Lab -> Spawn -> Fossil Island Map -> Rowboat -> Lithkren -> Aivas' diary. */
    DV_TRY(go(2458, 2868, 0, 2) && QTALK(ALEC, "How can I gain access to the Guild?", "Yes."));
    DV_TRY(expect(qvar(Q) == 5, "Alec Kincade did not start DS2"));

    DV_TRY(gear_up());
    DV_TRY(get(O("antidragonbreathshield"), 1) && wear(O("antidragonbreathshield")));
    DV_TRY(get(O("rune_pickaxe"), 1) && get(O("dark_crab"), 10) && cap_held(O("dark_crab"), 10));
    DV_TRY(go(2920, 3143, 0, 2) && QTALK(DALLAS_MUSA, "Yes I know it well."));
    DV_TRY(expect(qvar(Q) == 10, "Dallas at Musa Point did not advance to 10"));

    DV_TRY(go(2856, 3167, 0, 1) && QLOC(LOC_VOLCANO, 2856, 3168, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(2836, 9599, 0, 1) && QLOC(LOC_SECRET_WALL, 2836, 9600, 0, 1));
    UNTIL(AG->p.y >= 9601, 15);
    for (int k = 0; k < 6 && qvar(Q) < 15; k++) {
        defend();
        DV_TRY(go(2857, 9645, 0, 2) && QTALK(DALLAS_LAIR));
    }
    DV_TRY(expect(qvar(Q) == 15, "Dallas in Crandor lair did not advance to 15"));
    DV_TRY(go(2860, 9647, 0, 1) && QLOC(LOC_TUNNEL, 2860, 9648, 0, 1));
    DV_TRY(QLOC(LOC_TUNNEL, 2860, 9648, 0, 1));
    DV_TRY(QLOC(LOC_TUNNEL, 2860, 9648, 0, 1));
    UNTIL(AG->p.y >= 9670, 15);
    DV_TRY(go(2866, 9679, 0, 1) && QLOC(LOC_MURAL, 2866, 9680, 0, 1));
    DV_TRY(kill_owned_pray(SPAWN, OSRS_PRAYER_PROTECT_FROM_MELEE));
    DV_TRY(expect(qvar(Q) == 25, "Spawn kill did not advance to 25"));
    DV_TRY(go(2866, 9679, 0, 1) && QLOC(LOC_MURAL, 2866, 9680, 0, 1));
    DV_TRY(go(2866, 9675, 0, 2) && QTALK(DALLAS_LAB));
    DV_TRY(expect(qvar(Q) == 35, "Dallas in Crandor lab did not advance to 35"));

    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("plank_oak"), 8) && get(O("swamppaste"), 10) && get(O("nails"), 12) && get(O("hammer"), 1) && get(O("poh_saw"), 1));
    DV_TRY(ds2_fossil_quick_travel());
    DV_TRY(go(3761, 3869, 0, 2) && QTALK(DALLAS_FOSSIL));
    DV_TRY(expect(qvar(Q) == 40, "Dallas at House on the Hill did not advance to 40"));
    DV_TRY(go(3764, 3871, 0, 1) && QLOC(LOC_CHEST1, 3764, 3872, 0, 1));
    DV_TRY(go(3766, 3872, 1, 1) && QLOC(LOC_CHEST2, 3766, 3873, 1, 1));
    DV_TRY(go(3755, 3872, 0, 1) && QLOC(LOC_FUNGI, 3755, 3873, 0, 1));
    DV_TRY(go(3764, 3862, 0, 1) && QLOC(LOC_BUSH, 3764, 3861, 0, 1));
    DV_TRY(go(3789, 3876, 0, 1) && QLOC(LOC_TREE, 3790, 3876, 0, 1));
    DV_TRY(expect(qvar(Q) == 45, "all 24 map pieces not collected"));
    DV_TRY(go(3763, 3868, 0, 2) && QLOC(LOC_MAP, 3763, 3868, 0, 1));
    DV_TRY(go(3761, 3869, 0, 2) && QTALK(DALLAS_FOSSIL));
    DV_TRY(go(3720, 3812, 0, 2) && QTALK(JARDRIC_CAMP));
    DV_TRY(expect(qvar(Q) == 60, "Jardric did not advance to 60"));
    DV_TRY(go(3661, 3848, 0, 2) && QLOC(LOC_ROWBOAT, 3658, 3848, 0, 1));
    DV_TRY(expect(qvar(Q) == 65, "rowboat not built"));
    DV_TRY(QLOC(LOC_ROWBOAT, 3658, 3848, 0, 1));
    UNTIL(AG->p.x == 3582 && AG->p.y == 3973, 20);
    DV_TRY(QTALK(DALLAS_LITHKREN));
    DV_TRY(go(3559, 4003, 0, 1) && QLOC(32081, 3558, 4003, 0, 1));
    UNTIL(AG->plane == 1, 15);
    DV_TRY(go(3554, 4000, 1, 1) && QLOC(32084, 3554, 3998, 1, 1));
    UNTIL(AG->plane == 0, 15);
    DV_TRY(go(3554, 4002, 0, 1) && QLOC(32080, 3554, 4003, 0, 1));
    UNTIL(AG->p.y > 10000, 15);
    DV_TRY(go(3549, 10408, 0, 1) && QLOC(32113, 3549, 10410, 0, 1));
    UNTIL(AG->p.y >= 10412, 15);
    DV_TRY(go(3551, 10421, 0, 2) && QTALK(DALLAS_DUNG));
    DV_TRY(go(3554, 10419, 0, 1) && QLOC(LOC_SKEL, 3555, 10419, 0, 1));
    DV_TRY(go(3551, 10421, 0, 2) && QTALK(DALLAS_DUNG));
    DV_TRY(expect(qvar(Q) == 90, "Dallas did not advance to 90"));

    /* Act 2: Bob -> Sphinx -> Oneiromancer -> Dream potion -> Brazier -> Robert the Strong. */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("twocats_amuletofcatspeak"), 1) && wear(O("twocats_amuletofcatspeak")));
    DV_TRY(get(O("water_skin4"), 2) && get(O("shantay_pass"), 1));
    DV_TRY(tc_talk_bob());
    DV_TRY(expect(qvar(Q) == 95, "Bob did not advance DS2 to 95"));
    DV_TRY(sophanem_enter_north());
    DV_TRY(go(3300, 2784, 0, 2) && QTALK(SPHINX));
    DV_TRY(expect(qvar(Q) == 100, "Sphinx did not advance DS2 to 100"));

    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    DV_TRY(get(O("lunar_seal_of_passage"), 1) && wear(O("lunar_seal_of_passage")));
    DV_TRY(get(O("pestle_and_mortar"), 1) && get(O("hammer"), 1) && get(O("astralrune"), 1));
    DV_TRY(use_held("hammer", "astralrune") && use_held("pestle_and_mortar", "dream_astral_shards"));
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("tinderbox"), 1) && get(O("eadgar_goutweed_herb"), 1) && get(O("dream_groundastral"), 1));
    DV_TRY(get(O("4doseprayerrestore"), 4) && cap_held(O("4doseprayerrestore"), 4) && get(O("dark_crab"), 14));
    DV_TRY(cap_held(O("dark_crab"), 14));
    DV_TRY(ld_sail_to_lunar());
    for (int k = 0; k < 6 && qvar(Q) == 100; k++) {
        if (attacker() != WORLD_NONE32) DV_TRY(fight(attacker(), 600));
        DV_TRY(go(2151, 3868, 0, 2) && QTALK(ONEIROMANCER));
    }
    DV_TRY(expect(qvar(Q) == 105 && held(O("dream_vial_empty")), "Oneiromancer gave no Dream vial"));
    DV_TRY(use_loc(O("dream_vial_empty"), loc_near(LOC_LUNAR_WELL, 2086, 3895, 0), OPTS()));
    DV_TRY(use_held("eadgar_goutweed_herb", "dream_vial_water") && use_held("dream_groundastral", "dream_vial_weed"));
    DV_TRY(use_loc(O("tinderbox"), loc_near(LOC_BRAZIER, 2072, 3911, 0), OPTS()));
    DV_TRY(use_loc(O("dream_vial_full"), loc_near(LOC_BRAZIER, 2072, 3911, 0), OPTS()));
    UNTIL(AG->plane == 2 && AG->p.y > 5150, 15);
    DV_TRY(go(1823, 5212, 2, 1) && QLOC(LOC_DREAM_BARRIER, 1823, 5213, 2, 1));
    DV_TRY(kill_owned_pray(ROBERT, OSRS_PRAYER_PROTECT_FROM_MISSILES));
    DV_TRY(qafter(QSEQ()));
    UNTIL(AG->plane == 0 && AG->p.y < 4000, 20);
    DV_TRY(go(2073, 3913, 0, 2) && QTALK(BOB_LUNAR));
    DV_TRY(expect(qvar(Q) == 125, "Bob did not advance DS2 to 125"));

    /* Act 3B: Morytania key piece (Reldo -> Bookcase -> Reldo -> Sarah -> Ava -> Orb -> Mort Myre dig). */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("amulet_of_ghostspeak"), 1) && wear(O("amulet_of_ghostspeak")));
    if (coins() < 50000) DV_TRY(earn(150000));
    DV_TRY(ge_offer(O("glassblowingpipe"), 1, 0, 0));
    close_modal();
    DV_TRY(get(O("dragonstone"), 1) && get(O("molten_glass"), 2) &&
           get(O("chisel"), 1) && get(O("spade"), 1) && get(O("dark_crab"), 6) && cap_held(O("dark_crab"), 6));
    DV_TRY(go(3209, 3495, 0, 2) && QTALK(RELDO, "Ask about Tristan."));
    DV_TRY(go(3210, 3495, 0, 1) && QLOC(LOC_BOOKCASE, 3211, 3495, 0, 1));
    DV_TRY(go(3209, 3495, 0, 2) && QTALK(RELDO));
    DV_TRY(to_morytania() && ga_barrier(1));
    DV_TRY(go(3674, 3468, 0, 2) && QTALK(SARAH));
    DV_TRY(home_teleport());
    DV_TRY(go(3093, 3357, 0, 2) && QTALK(AVA));
    DV_TRY(use_held("glassblowingpipe", "dragonstone"));
    DV_TRY(expect(held(O("ds2_orb_inert")), "Inert locator orb not crafted"));
    DV_TRY(q_npc(spawn_near(AVA, 3093, 3357, 0), 1, O("ds2_orb_inert"), QSEQ()));
    DV_TRY(expect(held(O("ds2_orb")), "Ava did not enchant Locator orb"));
    DV_TRY(to_morytania());
    DV_TRY(go(3485, 3425, 0, 0) && inv_op(O("ds2_orb"), 1));
    DV_TRY(inv_op(O("spade"), 1));
    UNTIL(held(O("dragonkin_key_mory")), 12);
    DV_TRY(expect(held(O("dragonkin_key_mory")), "Morytania key piece not dug"));

    /* Act 3C: Ungael key piece & Quest Vorkath. */
    DV_TRY(ds2_stock_dragon_kit(0));
    DV_TRY(go(2658, 3660, 0, 2) && QTALK(BRUNDT, "Ask about the dragonkin fortress."));
    DV_TRY(go(2640, 3697, 0, 2) && QTALK(TORFINN_REL, "Yes please."));
    UNTIL(AG->p.x == 2277 && AG->p.y == 4035, 20);
    DV_TRY(go(2272, 4052, 0, 1) && QLOC(LOC_CRATER_IN, 2272, 4053, 0, 1));
    DV_TRY(ds2_kill_boss(VORKATH, OSRS_PRAYER_PROTECT_FROM_MAGIC, 1));
    DV_TRY(qafter(QSEQ()));
    DV_TRY(QLOC(LOC_CRATER_OUT, 2272, 4077, 0, 1));
    DV_TRY(QLOC(LOC_LAB_IN, 2248, 4077, 0, 1));
    UNTIL(AG->p.y > 10000, 15);
    DV_TRY(QLOC(LOC_LEVER, 2260, 10464, 0, 1));
    while (osrs_obj_inv_free_slots(&AG->inv) < 2 && held(O("dark_crab"))) DV_TRY(drop(O("dark_crab")));
    DV_TRY(QLOC(LOC_UNG_CHEST, 2292, 10466, 0, 1));
    DV_TRY(expect(held(O("dragonkin_key_frem")) && held(O("ancient_cavern_key")), "Ungael chest loot missing"));

    /* Act 3D: Kourend key piece (Veos -> Graveyard of Heroes -> Crypt -> 4 busts -> 4 plinths -> Tomb). */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up() && get(O("4doseprayerrestore"), 3) && cap_held(O("4doseprayerrestore"), 3) &&
           get(O("dark_crab"), 10) && cap_held(O("dark_crab"), 10));
    DV_TRY(NPC_OP(spawn_near(QN_VEOS_SARIM, 3054, 3245, 0), 3));
    UNTIL(cheb(AG->p.x, AG->p.y, 1824, 3691) <= 1, 20);
    DV_TRY(expect(cheb(AG->p.x, AG->p.y, 1824, 3691) <= 1, "Veos did not sail to Kourend"));
    DV_TRY(QLOC(LOC_TOMB_IN, 1483, 3548, 0, 1));
    UNTIL(AG->plane == 3 && AG->p.y > 9000, 15);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    DV_TRY(QLOC(LOC_TOMB_LAD_R_TOP, 1524, 9967, 3, 1));
    UNTIL(AG->plane == 2, 15);
    DV_TRY(QLOC(LOC_TOMB_LAD_W_TOP, 1479, 9950, 2, 1));
    UNTIL(AG->plane == 1, 15);
    DV_TRY(QLOC(LOC_TOMB_DOOR, 1503, 9944, 1, 1));
    UNTIL(AG->p.y <= 9943, 15);
    dv_prayer = -1;
    DV_TRY(QLOC(LOC_TOMB, 1503, 9938, 1, 1));
    DV_TRY(QLOC(LOC_BUST_AIVAS, 1500, 9941, 1, 1));
    DV_TRY(QLOC(LOC_BUST_CAM, 1507, 9936, 1, 1));
    DV_TRY(QLOC(LOC_BUST_ROB, 1500, 9936, 1, 1));
    DV_TRY(QLOC(LOC_BUST_TRIS, 1507, 9941, 1, 1));
    DV_TRY(QUSE_LOC(O("ds2_bust_aivas"), LOC_PLINTH_N, 1503, 9941, 1));
    DV_TRY(QUSE_LOC(O("ds2_bust_camorra"), LOC_PLINTH_S, 1503, 9936, 1));
    DV_TRY(QUSE_LOC(O("ds2_bust_robert"), LOC_PLINTH_W, 1501, 9938, 1));
    DV_TRY(QUSE_LOC(O("ds2_bust_tristan"), LOC_PLINTH_E, 1506, 9938, 1));
    DV_TRY(QLOC(LOC_TOMB, 1503, 9938, 1, 1));
    DV_TRY(expect(held(O("dragonkin_key_zeah")), "Kourend key piece not taken"));

    /* Act 3A: Karamja key piece (Kharazi Jungle -> Temple Maze -> Plinth). */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up() && get(O("coins"), 1000) && get(O("rune_axe"), 1) && get(O("machette"), 1) && get(O("dark_crab"), 10) && cap_held(O("dark_crab"), 10));
    DV_TRY(go(2816, 2940, 0, 0));
    for (int k = 0; k < 10 && AG->p.y > 2938; k++) {
        int c = loc_class(loc_near(2893, 2816, 2939, 0), 1);
        if (c) click(c);
        wait_idle(25);
    }
    for (int k = 0; k < 10 && AG->p.y > 2936; k++) {
        int c = loc_class(loc_near(2892, 2816, 2937, 0), 1);
        if (c) click(c);
        wait_idle(25);
    }
    DV_TRY(expect(AG->p.y <= 2936, "did not chop into Kharazi Jungle"));
    DV_TRY(walk_to(2943, 2897, 0, 2));
    DV_TRY(QLOC(LOC_MAZE_IN, 2943, 2894, 0, 1));
    UNTIL(AG->p.y > 9000, 15);
    static const struct { uint32_t loc; int ax, ay, lx, ly; } maze[] = {
        {32481, 2835, 9272, 2835, 9273}, {32482, 2828, 9263, 2829, 9263}, {32482, 2832, 9255, 2833, 9255},
        {32482, 2842, 9235, 2843, 9235}, {32482, 2856, 9227, 2857, 9227}, {32481, 2867, 9222, 2867, 9221},
        {32481, 2871, 9231, 2871, 9232}, {32482, 2872, 9239, 2873, 9239}, {32482, 2869, 9251, 2868, 9251},
        {32482, 2864, 9267, 2865, 9267}, {32481, 2855, 9262, 2855, 9261},
    };
    for (size_t k = 0; k < sizeof(maze) / sizeof(maze[0]); k++) {
        DV_TRY(walk_to(maze[k].ax, maze[k].ay, 0, 0));
        int c = loc_class(loc_near(maze[k].loc, maze[k].lx, maze[k].ly, 0), 1);
        DV_TRY(expect(c != 0, "maze trap class masked"));
        click(c);
        UNTIL(AG->p.x != maze[k].ax || AG->p.y != maze[k].ay, 15);
    }
    DV_TRY(walk_to(2847, 9249, 0, 1) && QLOC(LOC_MAZE_MID, 2847, 9247, 0, 1));
    DV_TRY(expect(held(O("dragonkin_key_karam")), "Karamja key piece not taken"));

    /* Act 4: Ancient Cavern Dragon Forge -> Dragon Key -> Lithkren Vault -> Zorgoth. */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up());
    DV_TRY(get(O("antidragonbreathshield"), 1) && wear(O("antidragonbreathshield")));
    DV_TRY(get(O("dragonkin_key_karam"), 1) && get(O("dragonkin_key_mory"), 1) &&
           get(O("dragonkin_key_frem"), 1) && get(O("dragonkin_key_zeah"), 1) &&
           get(O("ancient_cavern_key"), 1) && get(O("hammer"), 1) &&
           get(O("firerune"), 21) && get(O("airrune"), 15) && get(O("bloodrune"), 3) &&
           get(O("4doseprayerrestore"), 2) && cap_held(O("4doseprayerrestore"), 2) &&
           get(O("dark_crab"), 8) && cap_held(O("dark_crab"), 8));
    DV_TRY(go(2511, 3511, 0, 0) && QLOC(LOC_WHIRLPOOL, 2510, 3506, 0, 1));
    UNTIL(AG->p.y > 5200, 15);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(1768, 5366, 1, 1) && QLOC(LOC_AC_LRG_TOP, 1769, 5365, 1, 1));
    UNTIL(AG->plane == 0, 15);
    DV_TRY(go(1778, 5346, 0, 1) && QLOC(LOC_AC_CAVE_UP, 1778, 5344, 0, 1));
    UNTIL(AG->plane == 1, 15);
    DV_TRY(go(1759, 5342, 1, 1) && QLOC(LOC_MITH_DOOR, 1759, 5343, 1, 1));
    UNTIL(AG->p.y < 5000, 15);
    dv_prayer = -1;
    DV_TRY(QUSE_LOC(O("bloodrune"), LOC_ORB, 1553, 4880, 0));
    DV_TRY(go(1555, 4876, 0, 1) && QLOC(LOC_MITH_EXIT, 1555, 4875, 0, 1));
    UNTIL(AG->p.y > 5200, 15);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    DV_TRY(go(1778, 5343, 1, 1) && QLOC(LOC_AC_CAVE_DN, 1778, 5344, 1, 1));
    UNTIL(AG->plane == 0, 15);
    DV_TRY(go(1744, 5325, 0, 1) && QLOC(LOC_FORGE_UP, 1744, 5323, 0, 1));
    UNTIL(AG->plane == 1, 15);
    dv_prayer = -1;
    DV_TRY(go(1746, 5286, 1, 1) && QLOC(LOC_ANVIL, 1747, 5286, 1, 1));
    DV_TRY(expect(qvar(Q) == 135 && held(O("dragonkin_key")), "Dragon key not reforged"));

    DV_TRY(home_teleport());
    DV_TRY(ds2_to_lithkren_dungeon());
    DV_TRY(go(3549, 10423, 0, 1) && QLOC(LOC_VAULT_DOOR, 3547, 10424, 0, 1));
    DV_TRY(QLOC(LOC_VAULT_DOOR, 3547, 10424, 0, 1));
    DV_TRY(expect(qvar(Q) == 150, "Lithkren Vault Zorgoth cutscene did not advance to 150"));

    /* Act 5: World United -> Wave 1 -> Wave 2 -> Galvek 4 Phases -> Alec Kincade -> Rewards! */
    DV_TRY(home_teleport());
    DV_TRY(go(3222, 3474, 0, 2) && QTALK(ROALD, "Talk about the dragon threat."));
    DV_TRY(go(2962, 3338, 2, 2) && QTALK(AMIK, "Talk about the dragon threat."));
    DV_TRY(go(2578, 3293, 1, 2) && QTALK(LATHAS, "Talk about the dragon threat."));
    DV_TRY(go(2658, 3660, 0, 2) && QTALK(BRUNDT, "Talk about the dragon threat."));
    DV_TRY(go(3222, 3474, 0, 2) && QTALK(ROALD, "It's a good plan."));
    DV_TRY(go(3224, 3477, 0, 2) && QTALK(BOB_VARROCK));
    DV_TRY(expect(qvar(Q) == 175, "Bob did not advance DS2 to 175"));

    /* Wave 1: Black dragon -> Brutal red dragon. */
    DV_TRY(ds2_stock_dragon_kit(0));
    DV_TRY(go(2640, 3697, 0, 2) && QTALK(TORFINN_REL, "Board the assault fleet."));
    UNTIL(AG->plane == 2 && AG->p.y > 5600, 20);
    DV_TRY(go(1635, 5709, 2, 1) && QLOC(LOC_BATTLE, 1635, 5710, 2, 1));
    DV_TRY(ds2_kill_boss(BLACK_DRAG, OSRS_PRAYER_PROTECT_FROM_MELEE, 0));
    DV_TRY(ds2_kill_boss(BRUT_RED, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(expect(qvar(Q) == 180, "Wave 1 did not advance to 180"));

    /* Wave 2: Mithril -> Adamant -> Rune dragon. */
    DV_TRY(ds2_stock_dragon_kit(0));
    DV_TRY(go(2640, 3697, 0, 2) && QTALK(TORFINN_REL, "Board the assault fleet."));
    UNTIL(AG->plane == 2 && AG->p.y > 5600, 20);
    DV_TRY(go(1635, 5709, 2, 1) && QLOC(LOC_BATTLE, 1635, 5710, 2, 1));
    DV_TRY(ds2_kill_boss(MITH_DRAG, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(ds2_kill_boss(ADDY_DRAG, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(ds2_kill_boss(RUNE_DRAG, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(expect(qvar(Q) == 185, "Wave 2 did not advance to 185"));

    /* Final Battle: Galvek (Fire -> Water -> Wind -> Earth + Bob's sacrifice!). */
    DV_TRY(ds2_stock_dragon_kit(1));
    DV_TRY(go(2640, 3697, 0, 2) && QTALK(TORFINN_REL, "Board the assault fleet."));
    UNTIL(AG->plane == 2 && AG->p.y > 5600, 20);
    DV_TRY(go(1635, 5709, 2, 1) && QLOC(LOC_BATTLE, 1635, 5710, 2, 1));
    DV_TRY(ds2_kill_boss(GALVEK_FIRE, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(ds2_kill_boss(GALVEK_WATER, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(ds2_kill_boss(GALVEK_WIND, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(ds2_kill_boss(GALVEK_EARTH, OSRS_PRAYER_PROTECT_FROM_MAGIC, 0));
    DV_TRY(qafter(QSEQ()));
    UNTIL(AG->plane == 0 && AG->p.x == 2640, 25);
    DV_TRY(expect(qvar(Q) == 210, "Galvek defeat did not advance to 210"));

    /* Complete at Alec Kincade -> wear Mythical cape -> enter Myths' Guild -> Ellen 4x 25k XP -> Ava's assembler! */
    DV_TRY(home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(go(2458, 2868, 0, 2) && QTALK(ALEC));
    DV_TRY(expect(qdone(Q) && held(O("mythical_cape")) &&
                  world_quest_unlock_open(W, (uint32_t)AI, OSRS_QUEST_UNLOCK_MYTHS_GUILD) &&
                  world_quest_unlock_open(W, (uint32_t)AI, OSRS_QUEST_UNLOCK_AVAS_ASSEMBLER),
                  "Dragon Slayer II completion rewards/unlocks missing"));
    DV_TRY(wear(O("mythical_cape")));
    DV_TRY(go(2457, 2862, 0, 1) && QLOC(LOC_GUILD_BARRIER, 2457, 2861, 0, 1));
    UNTIL(AG->p.y <= 2859, 15);
    uint32_t rng0 = AG->p.xp_tenths[OSRS_SKILL_RANGED];
    for (int k = 0; k < 4; k++) DV_TRY(go(2466, 2850, 0, 2) && QTALK(ELLEN, "Ranged or Magic", "Ranged"));
    DV_TRY(expect(AG->p.xp_tenths[OSRS_SKILL_RANGED] >= rng0 + 1000000u, "Ellen did not grant 4x 25k Ranged XP"));
    DV_TRY(home_teleport());
    DV_TRY(get(O("anma_50_reward"), 1) && get(O("vorkath_head"), 1) && get(O("mithril_arrow"), 75));
    DV_TRY(go(3093, 3357, 0, 2) && QTALK(AVA, "Upgrade to Ava's assembler."));
    return expect(held(O("avas_assembler")), "Ava's assembler not crafted");
}

static int q_dragon_slayer_ii(void) {
    if (qdone(OSRS_QUEST_DRAGONSLAYER2)) return 1;
    if (!qdone(OSRS_QUEST_LEGENDS))
        return dv_fail("q_legends_quest achieve driver not yet written");
    return q_dragon_slayer_ii_body();
}

static int q_fremennik_exiles(void) {
    if (qdone(OSRS_QUEST_FREMENNIKEXILES)) return 1;
    if (!qdone(OSRS_QUEST_FREMENNIKISLES) || !qdone(OSRS_QUEST_LUNARDIPLOMACY) || !qdone(OSRS_QUEST_HEROES))
        return dv_fail("q_fremennik_isles / q_lunar_diplomacy / q_heroes achieve drivers not yet written");
    return dv_fail("q_fremennik_exiles achieve driver requires prereqs");
}

static int q_recipe_for_disaster(void) {
    if (qdone(OSRS_QUEST_RECIPEFORDISASTER)) return 1;
    if (!qdone(OSRS_QUEST_LEGENDS))
        return dv_fail("q_legends_quest achieve driver not yet written");
    return dv_fail("q_recipe_for_disaster achieve driver requires prereqs");
}

static int q_mournings_end_part_i(void) {
    if (qdone(OSRS_QUEST_MOURNINGSENDPART1)) return 1;
    if (!qdone(OSRS_QUEST_ROVINGELVES))
        return dv_fail("q_roving_elves achieve driver not yet written");
    return dv_fail("q_mournings_end_part_i achieve driver requires prereqs");
}

static int q_mournings_end_part_ii(void) {
    if (qdone(OSRS_QUEST_MOURNINGSENDPART2)) return 1;
    if (!qdone(OSRS_QUEST_MOURNINGSENDPART1))
        return dv_fail("q_mournings_end_part_i achieve driver requires prereqs");
    return dv_fail("q_mournings_end_part_ii achieve driver requires prereqs");
}

static int q_song_of_the_elves(void) {
    if (qdone(OSRS_QUEST_SONGOFTHEELVES)) return 1;
    if (!qdone(OSRS_QUEST_MOURNINGSENDPART2))
        return dv_fail("q_mournings_end_part_ii achieve driver requires prereqs");
    return dv_fail("q_song_of_the_elves achieve driver requires prereqs");
}

static int q_darkness_of_hallowvale(void) {
    if (qdone(OSRS_QUEST_DARKNESSOFHALLOWVALE)) return 1;
    if (!qdone(OSRS_QUEST_INAIDOFTHEMYREQUE))
        return dv_fail("q_in_aid_of_the_myreque achieve driver not yet written");
    return dv_fail("q_darkness_of_hallowvale achieve driver requires prereqs");
}

static int q_a_taste_of_hope(void) {
    if (qdone(OSRS_QUEST_TASTEOFHOPE)) return 1;
    if (!qdone(OSRS_QUEST_DARKNESSOFHALLOWVALE))
        return dv_fail("q_darkness_of_hallowvale achieve driver requires prereqs");
    return dv_fail("q_a_taste_of_hope achieve driver requires prereqs");
}

static int q_sins_of_the_father(void) {
    if (qdone(OSRS_QUEST_SINSOFTHEFATHER)) return 1;
    if (!qdone(OSRS_QUEST_TASTEOFHOPE))
        return dv_fail("q_a_taste_of_hope achieve driver requires prereqs");
    return dv_fail("q_sins_of_the_father achieve driver requires prereqs");
}

static int q_eyes_of_glouphrie(void) {
    if (qdone(OSRS_QUEST_EYESOFGLOUPHRIE)) return 1;
    if (!qdone(OSRS_QUEST_GRANDTREE))
        return dv_fail("q_eyes_of_glouphrie achieve driver requires prereqs");
    return dv_fail("q_eyes_of_glouphrie achieve driver requires prereqs");
}

static int q_enlightened_journey(void) {
    if (qdone(OSRS_QUEST_ENLIGHTENEDJOURNEY)) return 1;
    return dv_fail("q_enlightened_journey achieve driver requires prereqs");
}

static int q_monkey_madness_ii(void) {
    if (qdone(OSRS_QUEST_MONKEYMADNESS2)) return 1;
    if (!qdone(OSRS_QUEST_EYESOFGLOUPHRIE) || !qdone(OSRS_QUEST_ENLIGHTENEDJOURNEY) || !qdone(OSRS_QUEST_MONKEYMADNESS1))
        return dv_fail("q_monkey_madness_ii achieve driver requires prereqs");
    return dv_fail("q_monkey_madness_ii achieve driver requires prereqs");
}

static const Goal ACHIEVE_QUESTS_MEMBERS[] = {
    {"quest: The Eyes of Glouphrie", q_eyes_of_glouphrie, 10000000, 1, "q_eyes_of_glouphrie achieve driver requires prereqs"},
    {"quest: Enlightened Journey", q_enlightened_journey, 10000000, 1, "q_enlightened_journey achieve driver requires prereqs"},
    {"quest: Monkey Madness II (Demonic Gorillas)", q_monkey_madness_ii, 40000000, 1, "q_monkey_madness_ii achieve driver requires prereqs"},
    {"quest: Darkness of Hallowvale", q_darkness_of_hallowvale, 20000000, 1, "q_in_aid_of_the_myreque achieve driver not yet written"},
    {"quest: A Taste of Hope", q_a_taste_of_hope, 24000000, 1, "q_darkness_of_hallowvale achieve driver requires prereqs"},
    {"quest: Sins of the Father (Darkmeyer)", q_sins_of_the_father, 40000000, 1, "q_a_taste_of_hope achieve driver requires prereqs"},
    {"quest: Mourning's End Part I", q_mournings_end_part_i, 20000000, 1, "q_roving_elves achieve driver not yet written"},
    {"quest: Mourning's End Part II", q_mournings_end_part_ii, 20000000, 1, "q_mournings_end_part_i achieve driver requires prereqs"},
    {"quest: Song of the Elves (Prifddinas)", q_song_of_the_elves, 40000000, 1, "q_mournings_end_part_ii achieve driver requires prereqs"},
    {"quest: The Fremennik Exiles", q_fremennik_exiles, 20000000, 1, "q_fremennik_isles / q_lunar_diplomacy / q_heroes achieve drivers not yet written"},
    {"quest: Recipe for Disaster (Barrows Gloves)", q_recipe_for_disaster, 40000000, 1, "q_legends_quest achieve driver not yet written"},
    {"quest: Dragon Slayer II", q_dragon_slayer_ii, 40000000, 1, "q_legends_quest achieve driver not yet written"},
    {"quest: Making History", q_making_history, 6000000, 1, NULL},
    {"quest: Monkey Madness I", q_monkey_madness_i, 12000000, 1, NULL},
    {"quest: Mountain Daughter", q_mountain_daughter, 4000000, 1, NULL},
    {"quest: Tower of Life", q_tower_of_life, 2000000, 1, NULL},
    {"quest: Eagles' Peak", q_eagles_peak, 3000000, 1, NULL},
    {"quest: Spirits of the Elid", q_spirits_of_the_elid, 8000000, 1, NULL},
    {"quest: Dream Mentor", q_dream_mentor, 24000000, 1, NULL},
    {"quest: A Tail of Two Cats", q_tail_of_two_cats, 8000000, 1, NULL},
    {"quest: Beneath Cursed Sands", q_beneath_cursed_sands, 20000000, 1, NULL},
    {"quest: Contact!", q_contact, 6000000, 1, NULL},
    {"quest: Icthlarin's Little Helper", q_icthlarins_little_helper, 4000000, 1, NULL},
    {"quest: Bone Voyage", q_bone_voyage, 4000000, 1, NULL},
    {"quest: Client of Kourend", q_client_of_kourend, 1000000, 1, NULL},
    {"quest: Fairytale II - Cure a Queen", q_fairytale_ii, 12000000, 1, NULL},
    {"miniquest: Enter the Abyss", q_enter_the_abyss, 2000000, 1, NULL},
    {"quest: Fairytale I - Growing Pains", q_fairytale_i, 8000000, 1, NULL},
    {"quest: Tears of Guthix", q_tears_of_guthix, 6000000, 1, NULL},
    {"quest: What Lies Below", q_what_lies_below, 1000000, 1, NULL},
    {"quest: The Lost Tribe", q_the_lost_tribe, 1200000, 1, NULL},
    {"quest: Death to the Dorgeshuun", q_death_to_the_dorgeshuun, 2400000, 1, NULL},
    {"travel: Warriors' Guild (130 Attack + Strength)", goal_warriors_guild, 4000000, 1, NULL},
    {"quest: Monk's Friend", q_monks_friend, 600000, 1, NULL},
    {"quest: Witch's House", q_witchs_house, 1500000, 1, NULL},
    {"quest: Merlin's Crystal", q_merlins_crystal, 1500000, 1, NULL},
    {"quest: Fishing Contest", q_fishing_contest, 600000, 1, NULL},
    {"quest: Tree Gnome Village", q_tree_gnome_village, 3000000, 1, NULL},
    {"quest: The Grand Tree", q_grand_tree, 5000000, 1, NULL},
    {"quest: Dwarf Cannon", q_dwarf_cannon, 200000, 1, NULL},
    {"quest: Jungle Potion (from Druidic Ritual)", q_jungle_potion, 3000000, 1, NULL},
    {"quest: Tai Bwo Wannai Trio, Lubufu's karambwan vessel", q_tbwt_lubufu, 4000000, 1, NULL},
    {"quest: Tai Bwo Wannai Trio, Tiadeche's first karambwan", q_tbwt_tiadeche, 4000000, 1, NULL},
    {"quest: Tai Bwo Wannai Trio, Tamayu slays the Shaikahan", q_tbwt_tamayu, 4000000, 1, NULL},
    {"quest: Tai Bwo Wannai Trio", q_tbwt, 6000000, 1, NULL},
    {"quest: Gertrude's Cat", q_gertrudes_cat, 300000, 1, NULL},
    {"quest: Clock Tower", q_clock_tower, 600000, 1, NULL},
    {"quest: Fight Arena", q_fight_arena, 3000000, 1, NULL},
    {"quest: Elemental Workshop I", q_elemental_workshop_i, 600000, 1, NULL},
    {"quest: Murder Mystery", q_murder_mystery, 600000, 1, NULL},
    {"quest: Sea Slug", q_sea_slug, 600000, 1, NULL},
    {"quest: Scorpion Catcher", q_scorpion_catcher, 1600000, 1, NULL},
    {"quest: Holy Grail", q_holy_grail, 1200000, 1, NULL},
    {"quest: Hazeel Cult (Ceril's side)", q_hazeel_cult_ceril, 600000, 1, NULL},
    {"quest: Hazeel Cult (Hazeel's side)", q_hazeel_cult_hazeel, 600000, 1, NULL},
    {"quest: The Hand in the Sand", q_hand_in_the_sand, 1600000, 1, NULL},
    {"miniquest: Alfred Grimhand's Barcrawl", q_barcrawl, 1000000, 1, NULL},
    {"agility: Barbarian Outpost lap", goal_barbarian_lap, 3000000, 1, NULL},
};
